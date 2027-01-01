// RAII, OOM, FatalScope, JoinGuard, and sidecar FD-binding tests for flashnext/model.h and flashnext/vision.h.
// On a GPU host, HIP interposers forward to real libamdhip64 via dlsym(RTLD_NEXT) with fault injection.
// On a CPU-only host without a GPU device, the interposers fall back to tracked host memory so every
// allocation, cleanup, and exception-safety invariant runs deterministically offline.
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "../engine/gfx1151/runtime_memory_policy.h"
#include "../engine/model/flashnext/model.h"
#include "../engine/model/flashnext/vision.h"

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
#define CRUCIBLE_SANITIZER_BUILD 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
#define CRUCIBLE_SANITIZER_BUILD 1
#endif
#endif

namespace {

std::mutex g_hip_mu;
std::unordered_map<void*, size_t> g_dev_allocs;
std::unordered_map<void*, size_t> g_host_allocs;
std::unordered_map<void*, bool> g_streams;
std::atomic<int> g_double_frees{0};
std::atomic<int> g_fail_dev_malloc_after{-1};
std::atomic<int> g_fail_host_malloc_after{-1};
std::atomic<int> g_fail_stream_create_after{-1};
std::atomic<int> g_fail_memcpy_after{-1};
std::atomic<int> g_thread_budget{-1};
std::atomic<uintptr_t> g_next_stream_id{0x1000};

bool UseRealHip() {
  static const bool real = [] {
    using CountFn = hipError_t (*)(int*);
    auto fn = reinterpret_cast<CountFn>(dlsym(RTLD_NEXT, "hipGetDeviceCount"));
    if (!fn) return false;
    int count = 0;
    return fn(&count) == hipSuccess && count > 0;
  }();
  return real;
}

bool ShouldFail(std::atomic<int>& counter) {
  int cur = counter.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return true;
    if (counter.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) return false;
  }
  return false;
}

void ResetFaults() {
  g_fail_dev_malloc_after.store(-1, std::memory_order_relaxed);
  g_fail_host_malloc_after.store(-1, std::memory_order_relaxed);
  g_fail_stream_create_after.store(-1, std::memory_order_relaxed);
  g_fail_memcpy_after.store(-1, std::memory_order_relaxed);
  g_thread_budget.store(-1, std::memory_order_relaxed);
}

size_t LiveDevAllocs() {
  std::lock_guard<std::mutex> lk(g_hip_mu);
  return g_dev_allocs.size();
}
size_t LiveHostAllocs() {
  std::lock_guard<std::mutex> lk(g_hip_mu);
  return g_host_allocs.size();
}
size_t LiveStreams() {
  std::lock_guard<std::mutex> lk(g_hip_mu);
  return g_streams.size();
}

void AssertLiveDevSpan(const void* ptr, size_t bytes, const char* op) {
  if (bytes == 0) return;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard<std::mutex> lk(g_hip_mu);
  for (const auto& [base_ptr, cap] : g_dev_allocs) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(base_ptr);
    if (addr >= base && addr - base <= cap && bytes <= cap - (addr - base)) return;
  }
  std::fprintf(stderr, "%s: device span %p (+%zu) is not inside any live hipMalloc allocation\n", op, ptr, bytes);
  std::abort();
}

}  // namespace

extern "C" {

#ifndef CRUCIBLE_SANITIZER_BUILD
int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) noexcept {
  using CreateFn = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
  static const CreateFn next = reinterpret_cast<CreateFn>(dlsym(RTLD_NEXT, "pthread_create"));
  int cur = g_thread_budget.load(std::memory_order_relaxed);
  while (cur >= 0) {
    if (cur == 0) return EAGAIN;
    if (g_thread_budget.compare_exchange_weak(cur, cur - 1, std::memory_order_relaxed)) break;
  }
  return next(thread, attr, start, arg);
}
#endif

hipError_t hipMalloc(void** ptr, size_t size) {
  if (!ptr) return hipErrorInvalidValue;
  if (ShouldFail(g_fail_dev_malloc_after)) {
    *ptr = nullptr;
    return hipErrorOutOfMemory;
  }
  hipError_t err = hipSuccess;
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void**, size_t);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMalloc"));
    err = next(ptr, size);
  } else {
    *ptr = std::malloc(size ? size : 1);
    if (!*ptr) err = hipErrorOutOfMemory;
  }
  if (err == hipSuccess && *ptr) {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    g_dev_allocs[*ptr] = size;
  }
  return err;
}

hipError_t hipFree(void* ptr) {
  if (!ptr) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    auto it = g_dev_allocs.find(ptr);
    if (it == g_dev_allocs.end()) {
      g_double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidDevicePointer;
    }
    g_dev_allocs.erase(it);
  }
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void*);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipFree"));
    return next(ptr);
  }
  std::free(ptr);
  return hipSuccess;
}

hipError_t hipHostMalloc(void** ptr, size_t size, unsigned int flags) {
  if (!ptr) return hipErrorInvalidValue;
  if (ShouldFail(g_fail_host_malloc_after)) {
    *ptr = nullptr;
    return hipErrorOutOfMemory;
  }
  hipError_t err = hipSuccess;
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void**, size_t, unsigned int);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipHostMalloc"));
    err = next(ptr, size, flags);
  } else {
    (void)flags;
    *ptr = std::malloc(size ? size : 1);
    if (!*ptr) err = hipErrorOutOfMemory;
  }
  if (err == hipSuccess && *ptr) {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    g_host_allocs[*ptr] = size;
  }
  return err;
}

hipError_t hipHostFree(void* ptr) {
  if (!ptr) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    auto it = g_host_allocs.find(ptr);
    if (it == g_host_allocs.end()) {
      g_double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidDevicePointer;
    }
    g_host_allocs.erase(it);
  }
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void*);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipHostFree"));
    return next(ptr);
  }
  std::free(ptr);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int flags) {
  if (!stream) return hipErrorInvalidValue;
  if (ShouldFail(g_fail_stream_create_after)) {
    *stream = nullptr;
    return hipErrorOutOfMemory;
  }
  hipError_t err = hipSuccess;
  if (UseRealHip()) {
    using Fn = hipError_t (*)(hipStream_t*, unsigned int);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipStreamCreateWithFlags"));
    err = next(stream, flags);
  } else {
    (void)flags;
    *stream = reinterpret_cast<hipStream_t>(g_next_stream_id.fetch_add(16, std::memory_order_relaxed));
  }
  if (err == hipSuccess && *stream) {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    g_streams[*stream] = true;
  }
  return err;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  if (!stream) return hipSuccess;
  {
    std::lock_guard<std::mutex> lk(g_hip_mu);
    auto it = g_streams.find(stream);
    if (it == g_streams.end()) {
      g_double_frees.fetch_add(1, std::memory_order_relaxed);
      return hipErrorInvalidHandle;
    }
    g_streams.erase(it);
  }
  if (UseRealHip()) {
    using Fn = hipError_t (*)(hipStream_t);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipStreamDestroy"));
    return next(stream);
  }
  return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind) {
  if (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToDevice)
    AssertLiveDevSpan(dst, sizeBytes, "hipMemcpy(dst)");
  if (kind == hipMemcpyDeviceToHost || kind == hipMemcpyDeviceToDevice)
    AssertLiveDevSpan(src, sizeBytes, "hipMemcpy(src)");
  if (ShouldFail(g_fail_memcpy_after)) return hipErrorOutOfMemory;
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void*, const void*, size_t, hipMemcpyKind);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMemcpy"));
    return next(dst, src, sizeBytes, kind);
  }
  if (sizeBytes) std::memcpy(dst, src, sizeBytes);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind, hipStream_t stream) {
  if (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToDevice)
    AssertLiveDevSpan(dst, sizeBytes, "hipMemcpyAsync(dst)");
  if (kind == hipMemcpyDeviceToHost || kind == hipMemcpyDeviceToDevice)
    AssertLiveDevSpan(src, sizeBytes, "hipMemcpyAsync(src)");
  if (ShouldFail(g_fail_memcpy_after)) return hipErrorOutOfMemory;
  if (UseRealHip()) {
    using Fn = hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipMemcpyAsync"));
    return next(dst, src, sizeBytes, kind, stream);
  }
  (void)stream;
  if (sizeBytes) std::memcpy(dst, src, sizeBytes);
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t stream) {
  if (UseRealHip()) {
    using Fn = hipError_t (*)(hipStream_t);
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipStreamSynchronize"));
    return next(stream);
  }
  (void)stream;
  return hipSuccess;
}

hipError_t hipDeviceSynchronize(void) {
  if (UseRealHip()) {
    using Fn = hipError_t (*)();
    static const Fn next = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, "hipDeviceSynchronize"));
    return next();
  }
  return hipSuccess;
}

}  // extern "C"

#define CHECK(x)                                                                   \
  do {                                                                             \
    if (!(x)) {                                                                    \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);   \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

namespace {

using namespace crucible;
namespace fs = std::filesystem;

bool EndsCleanly(const std::function<void()>& fn, unsigned timeout_sec = 60) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
#ifdef CRUCIBLE_SANITIZER_BUILD
    alarm(timeout_sec * 4);
#else
    alarm(timeout_sec);
#endif
    fn();
    _exit(0);
  }
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid);
  if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return true;
  if (WIFSIGNALED(status))
    std::fprintf(stderr, "child terminated by signal %d\n", WTERMSIG(status));
  else if (WIFEXITED(status))
    std::fprintf(stderr, "child exited with status %d\n", WEXITSTATUS(status));
  return false;
}

// Builds a sparse synthetic EXL3 checkpoint (with valid vision tower) whose payload tensors overlap a
// shared zero region so disk usage stays tiny while passing ValidateCheckpoint and ValidateVision.
// native_fp8 (Qwen4 build only) stores the text as BF16 linears and FP8 experts, and adds the BF16 tower linears of the
// native release. The EXL3 tower is in the same file here, not in vision_k6.safetensors.
struct SyntheticPack {
  fs::path root;
  explicit SyntheticPack(bool native_fp8 = false) {
    const char* tmp_env = std::getenv("TMPDIR");
    std::string tmpl = std::string(tmp_env && *tmp_env ? tmp_env : "/tmp") + "/crucible-raii-pack-XXXXXX";
    CHECK(mkdtemp(tmpl.data()) != nullptr);
    root = tmpl;

    std::ostringstream hdr;
    hdr << "{";
    bool first = true;
    uint64_t max_end = 4096;
    std::vector<std::string> names;

    auto elem_bytes = [](const std::string& dt) -> uint64_t {
      if (dt == "F8_E4M3") return 1;
      if (dt == "F16" || dt == "BF16" || dt == "I16") return 2;
      if (dt == "F32" || dt == "I32") return 4;
      if (dt == "I64") return 8;
      std::abort();
    };
    auto add_at = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape,
                      uint64_t begin) {
      uint64_t elems = 1;
      for (int64_t d : shape) elems *= uint64_t(d);
      const uint64_t end = begin + elems * elem_bytes(dtype);
      if (end > max_end) max_end = end;
      if (!first) hdr << ",";
      first = false;
      hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
      for (size_t i = 0; i < shape.size(); ++i) hdr << (i ? "," : "") << shape[i];
      hdr << "],\"data_offsets\":[" << begin << "," << end << "]}";
      names.push_back(name);
    };
    auto add = [&](const std::string& name, const std::string& dtype, const std::vector<int64_t>& shape) {
      add_at(name, dtype, shape, 4096);
    };
    auto add_exl3 = [&](const std::string& p, int I, int O, int K) {
      add(p + ".trellis", "I16", {I / 16, O / 16, K * 16});
      add(p + ".suh", "F16", {I});
      add(p + ".svh", "F16", {O});
      add_at(p + ".mul1", "I32", {}, 0);
    };
    auto add_text = [&](const std::string& p, int I, int O, int K) {
      if (native_fp8) add(p + ".weight", "BF16", {O, I});
      else add_exl3(p, I, O, K);
    };
    auto add_expert = [&](const std::string& p, int I, int O) {
      if (!native_fp8) return add_exl3(p, I, O, 3);
      add(p + ".weight", "F8_E4M3", {O, I});
      add(p + ".weight_scale_inv", "F32", {(O + 127) / 128, (I + 127) / 128});
    };
    auto add_hc = [&](const std::string& p, bool inject) {
      add(p + ".hc_norm.weight", "F16", {kWide});
      add(p + ".input_mix_weight_down.weight", "F16", {kRank, kWide});
      add(p + ".input_mix_weight_up.weight", "F16", {kWide, kRank});
      if (inject) add(p + ".block_inject_weight.weight", "F16", {kStreams, kWide});
    };
    auto add_layer = [&](const std::string& p, bool qsa) {
      add_hc(p + ".attn_hyper_connection", true);
      if (qsa) {
        add_text(p + ".self_attn.q_proj", kHidden, kQsaQWidth, 5);
        add_text(p + ".self_attn.k_proj", kHidden, kQsaKvWidth, 5);
        add_text(p + ".self_attn.v_proj", kHidden, kQsaKvWidth, 5);
        add_text(p + ".self_attn.indexer.index_qk_proj", kHidden, kQsaIdxWidth, 4);
        add_text(p + ".self_attn.o_proj", kQsaOutWidth, kHidden, 5);
        add(p + ".self_attn.q_norm.weight", "BF16", {kHeadDim});
        add(p + ".self_attn.k_norm.weight", "BF16", {kHeadDim});
        add(p + ".self_attn.indexer.q_layernorm.weight", "BF16", {kIdxDim});
        add(p + ".self_attn.indexer.k_layernorm.weight", "BF16", {kIdxDim});
      } else {
        add_text(p + ".linear_attn.in_proj_qkv", kHidden, kGdnQkvWidth, 5);
        add_text(p + ".linear_attn.in_proj_z", kHidden, kGdnValueWidth, 5);
        add_text(p + ".linear_attn.out_proj", kGdnValueWidth, kHidden, 5);
        add(p + ".linear_attn.in_proj_a.weight", "F16", {kGdnHeads, kHidden});
        add(p + ".linear_attn.in_proj_b.weight", "F16", {kGdnHeads, kHidden});
        add(p + ".linear_attn.conv1d.weight", "F16", {kGdnQkvWidth, 1, 4});
        add(p + ".linear_attn.A_log", "F32", {kGdnHeads});
        add(p + ".linear_attn.dt_bias", "F32", {kGdnHeads});
        add(p + ".linear_attn.norm.weight", "F32", {kGdnDim});
      }
      add_hc(p + ".mlp_hyper_connection", true);
      add(p + ".mlp.gate.weight", "F16", {kExperts, kHidden});
      add(p + ".mlp.shared_expert_gate.weight", "F16", {1, kHidden});
      add_text(p + ".mlp.shared_expert.gate_proj", kHidden, kMoeInter, 5);
      add_text(p + ".mlp.shared_expert.up_proj", kHidden, kMoeInter, 5);
      add_text(p + ".mlp.shared_expert.down_proj", kMoeInter, kHidden, 5);
      for (int e = 0; e < kExperts; ++e) {
        const std::string ep = p + ".mlp.experts." + std::to_string(e);
        add_expert(ep + ".gate_proj", kHidden, kMoeInter);
        add_expert(ep + ".up_proj", kHidden, kMoeInter);
        add_expert(ep + ".down_proj", kMoeInter, kHidden);
      }
    };

    add("model.language_model.embed_tokens.weight", "BF16", {kVocab, kHidden});
    add_text("lm_head", kHidden, kVocab, 5);
    add_hc("model.language_model.hyper_connection_mixer", false);
    for (int l = 0; l < kLayers; ++l)
      add_layer("model.language_model.layers." + std::to_string(l), IsQsa(l));

    const std::string ple = "model.language_model.layers.1.ple";
    add_at(ple + ".ple_embedding.ngram_embedding.layer_multipliers", "I64", {3}, 32);
    add_at(ple + ".ple_embedding.ngram_embedding.head_vocab_sizes", "I64", {kPleHeads}, 64);
    add_at(ple + ".ple_embedding.ngram_embedding.head_offsets", "I64", {kPleHeads}, 256);
    add(ple + ".ple_embedding.ngram_embedding.head_bias", "F16", {kPleHeads, kPleRowDim});
    add(ple + ".ple_embedding.ngram_embedding.trellis", "I16", {2048, (kPleRowDim / 16) * 4 + 1});
    add(ple + ".key_proj.weight", "F16", {kWide, kHidden});
    add(ple + ".value_proj.weight", "F16", {kHidden, kHidden});
    add(ple + ".norm_key.weight", "F16", {kWide});
    add(ple + ".norm_query.weight", "F16", {kWide});
    add(ple + ".norm_conv.weight", "F16", {kWide});
    add(ple + ".conv1d.weight", "F16", {kWide, 1, 4});

    add("mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden});
    add("mtp.pre_fc_norm_hidden.weight", "F16", {kWide});
    add_text("mtp.fc_embedding", kHidden, kHidden, 5);
    add_text("mtp.fc_hidden", kHidden, kHidden, 5);
    add_hc("mtp.hyper_connection_mixer", false);
    add_layer("mtp.layers.0", true);

    // Vision tower (EXL3 K=3 so memory stays small).
    const std::string V = "model.visual.";
    add(V + "patch_embed.proj.weight", "F16", {1152, 3, 2, 16, 16});
    add(V + "patch_embed.proj.bias", "F16", {1152});
    add(V + "pos_embed.weight", "F16", {2304, 1152});
    auto add_vlin = [&](const std::string& p, int I, int O) {
      add_exl3(p, I, O, 3);
      add(p + ".bias", "F16", {O});
      // The release stores q, k and v as one attn.qkv.weight. The other linears share their names with the EXL3 tower.
      const bool qkv = p.ends_with("q_proj") || p.ends_with("k_proj") || p.ends_with("v_proj");
      if (native_fp8 && !qkv) add(p + ".weight", "BF16", {O, I});
    };
    for (int i = 0; i < 27; ++i) {
      const std::string B = V + "blocks." + std::to_string(i) + ".";
      for (const char* n : {"attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj"}) add_vlin(B + n, 1152, 1152);
      add_vlin(B + "mlp.linear_fc1", 1152, 4352);
      add_vlin(B + "mlp.linear_fc2", 4352, 1152);
      for (const char* n : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"}) add(B + n, "F16", {1152});
    }
    add_vlin(V + "merger.linear_fc1", 4608, 4608);
    add_vlin(V + "merger.linear_fc2", 4608, kHidden);
    add(V + "merger.norm.weight", "F16", {1152});
    add(V + "merger.norm.bias", "F16", {1152});

    hdr << "}";
    const std::string header = hdr.str();
    const uint64_t hlen = header.size();
    const fs::path sf = root / "model.safetensors";
    const int fd = open(sf.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(fd >= 0);
    CHECK(write(fd, &hlen, 8) == 8);
    size_t done = 0;
    while (done < header.size()) {
      const ssize_t n = write(fd, header.data() + done, header.size() - done);
      CHECK(n > 0);
      done += size_t(n);
    }
    const uint64_t p0 = 8 + hlen;
    CHECK(ftruncate(fd, off_t(p0 + max_end)) == 0);
    const uint32_t mul1 = 0x83DCD12Du;
    CHECK(pwrite(fd, &mul1, sizeof(mul1), off_t(p0 + 0)) == ssize_t(sizeof(mul1)));
    int64_t vs[kPleHeads], offs[kPleHeads];
    for (int i = 0; i < kPleHeads; ++i) { vs[i] = 128; offs[i] = i * 128; }
    CHECK(pwrite(fd, vs, sizeof(vs), off_t(p0 + 64)) == ssize_t(sizeof(vs)));
    CHECK(pwrite(fd, offs, sizeof(offs), off_t(p0 + 256)) == ssize_t(sizeof(offs)));
    close(fd);

    std::ofstream idx(root / "model.safetensors.index.json", std::ios::binary);
    idx << "{\"weight_map\":{";
    for (size_t i = 0; i < names.size(); ++i) {
      if (i) idx << ",";
      idx << "\"" << names[i] << "\":\"model.safetensors\"";
    }
    idx << "}}";
    idx.close();
    CHECK(idx);
  }
  ~SyntheticPack() { fs::remove_all(root); }
};

void WriteSidecar(const fs::path& path, const std::string& extra_meta, uint8_t fill) {
  struct Spec { std::string name, dtype; std::vector<int64_t> shape; };
  std::vector<Spec> specs = {
      {"mtp.pre_fc_norm_embedding.weight", "BF16", {kHidden}},
      {"mtp.pre_fc_norm_hidden.weight", "F16", {kWide}},
      {"mtp.layers.0.self_attn.q_norm.weight", "BF16", {kHeadDim}},
      {"mtp.layers.0.self_attn.k_norm.weight", "BF16", {kHeadDim}},
      {"mtp.layers.0.mlp.gate.weight", "F16", {kExperts, kHidden}},
      {"mtp.layers.0.mlp.shared_expert_gate.weight", "F16", {1, kHidden}},
  };
  for (const char* m : {"mtp.layers.0.attn_hyper_connection.", "mtp.layers.0.mlp_hyper_connection.",
                        "mtp.hyper_connection_mixer."}) {
    specs.push_back({std::string(m) + "hc_norm.weight", "F16", {kWide}});
    specs.push_back({std::string(m) + "input_mix_weight_down.weight", "F16", {kRank, kWide}});
    specs.push_back({std::string(m) + "input_mix_weight_up.weight", "F16", {kWide, kRank}});
    if (std::string_view(m).find("layers") != std::string_view::npos)
      specs.push_back({std::string(m) + "block_inject_weight.weight", "F16", {kStreams, kWide}});
  }
  std::ostringstream hdr;
  hdr << "{\"__metadata__\":{\"tag\":\"" << extra_meta << "\"}";
  uint64_t off = 0;
  for (const auto& s : specs) {
    uint64_t bytes = 2;
    for (int64_t d : s.shape) bytes *= uint64_t(d);
    hdr << ",\"" << s.name << "\":{\"dtype\":\"" << s.dtype << "\",\"shape\":[";
    for (size_t i = 0; i < s.shape.size(); ++i) hdr << (i ? "," : "") << s.shape[i];
    hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
    off += bytes;
  }
  hdr << "}";
  const std::string h = hdr.str();
  const uint64_t hlen = h.size();
  const int fd = open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
  CHECK(fd >= 0);
  CHECK(write(fd, &hlen, 8) == 8);
  CHECK(write(fd, h.data(), h.size()) == ssize_t(h.size()));
  const std::vector<uint8_t> payload(off, fill);
  size_t done = 0;
  while (done < payload.size()) {
    const ssize_t n = write(fd, payload.data() + done, payload.size() - done);
    CHECK(n > 0);
    done += size_t(n);
  }
  close(fd);
}

// 1. Static Arena overflow throws FatalError(kLoad, 1) under FatalScope(kThrow) and frees prior chunks on unwind.
void TestArenaOverflowAndOomRaii() {
  CHECK(EndsCleanly([] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    bool threw_load = false;
    {
      Arena arena(4096, /*single=*/true);
      CHECK(arena.Alloc(2048) != nullptr);
      CHECK(LiveDevAllocs() == 1);
      try {
        (void)arena.Alloc(4096);
      } catch (const FatalError& e) {
        threw_load = (e.Kind() == FatalKind::kLoad && e.ExitCode() == 1);
      }
    }
    CHECK(threw_load);
    CHECK(LiveDevAllocs() == 0);
    CHECK(g_double_frees.load() == 0);

    // Dynamic Arena OOM on second chunk must free chunk 1 via ~Arena().
    bool threw_oom = false;
    {
      Arena arena(4096, /*single=*/false);
      CHECK(arena.Alloc(2048) != nullptr);
      CHECK(LiveDevAllocs() == 1);
      g_fail_dev_malloc_after.store(0, std::memory_order_relaxed);
      try {
        (void)arena.Alloc(4096);
      } catch (const FatalError& e) {
        threw_oom = (e.Kind() == FatalKind::kDevice);
      }
      ResetFaults();
    }
    CHECK(threw_oom);
    CHECK(LiveDevAllocs() == 0);
    CHECK(g_double_frees.load() == 0);
  }));
}

// 2. Loader::Upload(Moe&) frees dev allocation on hipMemcpy failure without leaking.
void TestUploadMoeOomCleanup() {
  CHECK(EndsCleanly([] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    for (const bool fp8 : {false, true}) {
      Moe mo;
      mo.is_fp8 = fp8;
      if (fp8) mo.fp8_experts.resize(kExperts);
      else mo.experts.resize(kExperts);
      g_fail_memcpy_after.store(0, std::memory_order_relaxed);
      bool threw = false;
      try {
        (void)Loader::Upload(mo);
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
      ResetFaults();
      CHECK(threw);
      CHECK(LiveDevAllocs() == 0);
      CHECK(fp8 ? mo.d_fp8_experts == nullptr : mo.d_experts == nullptr);
      CHECK(g_double_frees.load() == 0);
    }
  }));
}

// 3. Loader::LoadVision RAII + ArenaScope + QueueGuard + Run JoinGuard / WorkerResources cleanup under fault injection.
void TestLoaderVisionAndRunRaii(const SyntheticPack& pack) {
  // 3a: LoadVision mid-load hipMalloc OOM clears stale tasks_, frees chunks, and restores active_ via ArenaScope.
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    Loader loader(pack.root.string(), /*vision=*/true);
    {
      VisionW bad;
      g_fail_dev_malloc_after.store(2, std::memory_order_relaxed);
      bool threw = false;
      try {
        loader.LoadVision(bad);
      } catch (const FatalError& e) {
        threw = (e.Kind() == FatalKind::kDevice);
      }
      ResetFaults();
      CHECK(threw);
    }
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0);

    // Hold an intervening 64 MiB allocation live across retry so freed chunks cannot silently match.
    void* pad = nullptr;
    HIP_OK(hipMalloc(&pad, size_t(64) << 20));
    {
      VisionW ok;
      loader.LoadVision(ok);
      CHECK(ok.bytes > 0);
      CHECK(LiveDevAllocs() > 1);
      CHECK(LiveHostAllocs() == 0 && LiveStreams() == 0);
    }
    HIP_OK(hipFree(pad));
    CHECK(LiveDevAllocs() == 0 && g_double_frees.load() == 0);
  }));

  // 3a2: Failed LoadVision followed by mid-Load OOM and subsequent Load/LoadVision retries leave zero stale tasks/jobs.
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    {
      Loader loader(pack.root.string(), /*vision=*/true);
      {
        VisionW bad;
        g_fail_dev_malloc_after.store(2, std::memory_order_relaxed);
        bool threw = false;
        try {
          loader.LoadVision(bad);
        } catch (const FatalError& e) {
          threw = (e.Kind() == FatalKind::kDevice);
        }
        ResetFaults();
        CHECK(threw);
      }
      CHECK(LiveDevAllocs() == 0);

      void* pad = nullptr;
      HIP_OK(hipMalloc(&pad, size_t(64) << 20));
      // Fail Loader::Load mid-queueing (after embed_tokens + first layer queue tasks_ and huff_jobs_).
      {
        Model m_bad;
        g_fail_dev_malloc_after.store(2, std::memory_order_relaxed);
        bool threw = false;
        try {
          loader.Load(m_bad, /*streaming=*/false);
        } catch (const FatalError& e) {
          threw = (e.Kind() == FatalKind::kDevice);
        }
        ResetFaults();
        CHECK(threw);
      }
      // Retry Loader::Load (OOM on 2nd alloc) and then LoadVision(ok) (executes Run()) with pad still live:
      // any stale task from bad LoadVision or bad Load would hit AssertLiveDevSpan / ASan UAF.
      {
        Model m_retry;
        g_fail_dev_malloc_after.store(1, std::memory_order_relaxed);
        bool threw = false;
        try {
          loader.Load(m_retry, /*streaming=*/false);
        } catch (const FatalError& e) {
          threw = (e.Kind() == FatalKind::kDevice);
        }
        ResetFaults();
        CHECK(threw);
      }
      {
        VisionW ok;
        loader.LoadVision(ok);
        CHECK(ok.bytes > 0);
      }
      HIP_OK(hipFree(pad));
    }
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }, 120));

#ifndef CRUCIBLE_SANITIZER_BUILD
  // 3b: Loader::Run with pthread_create EAGAIN on worker 3 joins workers 0..2 via JoinGuard (zero std::terminate).
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    Loader loader(pack.root.string(), /*vision=*/true);
    VisionW v;
    g_thread_budget.store(3, std::memory_order_relaxed);
    bool threw_sys = false;
    try {
      loader.LoadVision(v);
    } catch (const std::system_error&) {
      threw_sys = true;
    }
    ResetFaults();
    CHECK(threw_sys);
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));
#endif

  // 3c: Loader::Run with hipStreamCreateWithFlags failure frees all pinned buffers and streams.
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    Loader loader(pack.root.string(), /*vision=*/true);
    VisionW v;
    g_fail_stream_create_after.store(1, std::memory_order_relaxed);
    bool threw = false;
    try {
      loader.LoadVision(v);
    } catch (const FatalError& e) {
      threw = (e.Kind() == FatalKind::kDevice);
    }
    ResetFaults();
    CHECK(threw);
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));

  // 3d: Loader::Run with hipHostMalloc failure on worker 2 frees all streams and pinned stages.
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    Loader loader(pack.root.string(), /*vision=*/true);
    VisionW v;
    g_fail_host_malloc_after.store(2, std::memory_order_relaxed);
    bool threw = false;
    try {
      loader.LoadVision(v);
    } catch (const FatalError& e) {
      threw = (e.Kind() == FatalKind::kDevice);
    }
    ResetFaults();
    CHECK(threw);
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));
}

// 4. VisionEncoder destructor frees plans_, scratch, and w_.buffers, and Reserve OOM never double-frees or leaks.
void TestVisionEncoderDestructorAndReserveOom(const SyntheticPack& pack) {
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    std::vector<float> partial(1 << 20);
    std::vector<__half> xh(1 << 20);
    ImageInput small{};
    small.height = 32;
    small.width = 32;
    ImageInput bigger{};
    bigger.height = 64;
    bigger.width = 64;
    {
      VisionEncoder enc(pack.root.string(), partial.data(), partial.size(), xh.data(), xh.size());
      CHECK(enc.WeightBytes() > 0 && LiveDevAllocs() > 0);

      // Reserve(small) + PlansFor(small) then throw on rgb == nullptr before any kernel launch.
      bool threw_rgb = false;
      try {
        enc.EncodeSlice(small, nullptr, nullptr, 0, nullptr);
      } catch (const std::logic_error&) {
        threw_rgb = true;
      }
      CHECK(threw_rgb);
      CHECK(enc.ScratchBytes() == VisionEncoder::ScratchBytesFor(VisionEncoder::Patches(small), small.Bytes()));
      CHECK(enc.PlanCount() == 2);
      const size_t weight_allocs = LiveDevAllocs();
      CHECK(weight_allocs > 10);

      // Inject hipMalloc OOM on 5th scratch allocation inside Reserve(bigger):
      // Reserve must free partial allocs 1..4, null all 10 pointers, and reset capacity_ == 0.
      g_fail_dev_malloc_after.store(4, std::memory_order_relaxed);
      bool threw_oom = false;
      try {
        enc.EncodeSlice(bigger, nullptr, nullptr, 0, nullptr);
      } catch (const FatalError& e) {
        threw_oom = (e.Kind() == FatalKind::kDevice);
      }
      ResetFaults();
      CHECK(threw_oom);
      CHECK(enc.ScratchBytes() == 0 && enc.PlanCount() == 0);
      CHECK(g_double_frees.load() == 0);

      // Retry Reserve(bigger): must reallocate cleanly (not return early on a stale capacity_).
      threw_rgb = false;
      try {
        enc.EncodeSlice(bigger, nullptr, nullptr, 0, nullptr);
      } catch (const std::logic_error&) {
        threw_rgb = true;
      }
      CHECK(threw_rgb);
      CHECK(enc.ScratchBytes() == VisionEncoder::ScratchBytesFor(VisionEncoder::Patches(bigger), bigger.Bytes()));
      CHECK(enc.PlanCount() == 2);
      CHECK(g_double_frees.load() == 0);

      // Inject hipMalloc OOM partway through PlansFor/BuildGroup on a new image size:
      // partial BuildGroup uploads must be freed by ~Plans() with zero leaks.
      ImageInput mid{};
      mid.height = 32;
      mid.width = 64;
      const size_t before_plan_oom = LiveDevAllocs();
      g_fail_dev_malloc_after.store(5, std::memory_order_relaxed);
      threw_oom = false;
      try {
        enc.EncodeSlice(mid, nullptr, nullptr, 0, nullptr);
      } catch (const FatalError& e) {
        threw_oom = (e.Kind() == FatalKind::kDevice);
      }
      ResetFaults();
      CHECK(threw_oom);
      CHECK(LiveDevAllocs() == before_plan_oom);
      CHECK(g_double_frees.load() == 0);
    }
    // ~VisionEncoder() + ~VisionW() must free all plans, scratch, and vision weights with zero double-frees.
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));
}

// 5. Loader ctor binds CRUCIBLE_MTP_SIDECAR to one open FD under concurrent atomic rename swaps.
void TestLoaderSidecarSingleOpenRace(const SyntheticPack& pack) {
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const fs::path side_a = pack.root / "side_a.safetensors";
    const fs::path side_b = pack.root / "side_b.safetensors";
    const fs::path side_live = pack.root / "side_live.safetensors";
    const fs::path side_tmp = pack.root / "side_tmp.safetensors";
    // Different metadata lengths give side_a and side_b distinct byte sizes and SHA-256 digests.
    WriteSidecar(side_a, "A", 1);
    WriteSidecar(side_b, "BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB", 2);
    const std::string id_a = SidecarId(side_a.string());
    const std::string id_b = SidecarId(side_b.string());
    const uint64_t bytes_a = fs::file_size(side_a);
    const uint64_t bytes_b = fs::file_size(side_b);
    CHECK(bytes_a != bytes_b && id_a != id_b);
    fs::copy_file(side_a, side_live, fs::copy_options::overwrite_existing);

    std::atomic<bool> stop{false};
    std::thread swapper([&] {
      for (int i = 0; !stop.load(std::memory_order_relaxed); ++i) {
        std::error_code ec;
        fs::remove(side_tmp, ec);
        fs::create_hard_link((i % 2 == 0) ? side_a : side_b, side_tmp, ec);
        if (!ec) fs::rename(side_tmp, side_live, ec);
        std::this_thread::yield();
      }
    });

    setenv("CRUCIBLE_MTP_SIDECAR", side_live.c_str(), 1);
    const fs::path log_file = pack.root / "loader_stderr.log";
    const int saved_err = dup(STDERR_FILENO);
    CHECK(saved_err >= 0);

#ifdef CRUCIBLE_SANITIZER_BUILD
    constexpr int kRounds = 4;
#else
    constexpr int kRounds = 12;
#endif
    for (int round = 0; round < kRounds; ++round) {
      const int log_fd = open(log_file.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
      CHECK(log_fd >= 0);
      CHECK(dup2(log_fd, STDERR_FILENO) >= 0);
      close(log_fd);
      {
        const FatalScope scope(FatalMode::kThrow);
        Loader loader(pack.root.string(), /*vision=*/false);
      }
      std::fflush(stderr);
      CHECK(dup2(saved_err, STDERR_FILENO) >= 0);

      std::ifstream in(log_file);
      const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      const bool logged_a = text.find("CRUCIBLE_MTP_SIDECAR=" + id_a) != std::string::npos;
      const bool logged_b = text.find("CRUCIBLE_MTP_SIDECAR=" + id_b) != std::string::npos;
      const bool loaded_a = text.find("mtp sidecar: 17 tensors from side_live.safetensors (" +
                                      std::to_string(bytes_a) + " bytes)") != std::string::npos;
      const bool loaded_b = text.find("mtp sidecar: 17 tensors from side_live.safetensors (" +
                                      std::to_string(bytes_b) + " bytes)") != std::string::npos;
      CHECK((logged_a && loaded_a && !logged_b && !loaded_b) || (logged_b && loaded_b && !logged_a && !loaded_a));
    }
    close(saved_err);
    unsetenv("CRUCIBLE_MTP_SIDECAR");
    stop.store(true, std::memory_order_relaxed);
    swapper.join();
  }, 180));
}

// 6. Loader rejects an oversized regular sidecar where OpenMtpSidecar succeeds but SidecarIdFd returns unreadable.
void TestLoaderRejectsUnreadableSidecarId(const SyntheticPack& pack) {
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const fs::path big_side = pack.root / "oversized_sidecar.safetensors";
    const uint64_t tbytes = uint64_t(kHidden) * 2;
    const std::string hdr = "{\"mtp.pre_fc_norm_embedding.weight\":{\"dtype\":\"BF16\",\"shape\":[" +
                            std::to_string(kHidden) + "],\"data_offsets\":[0," + std::to_string(tbytes) + "]}}";
    const uint64_t hlen = hdr.size();
    const int fd = open(big_side.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    CHECK(fd >= 0);
    CHECK(write(fd, &hlen, 8) == 8);
    CHECK(write(fd, hdr.data(), hdr.size()) == ssize_t(hdr.size()));
    CHECK(ftruncate(fd, off_t((uint64_t(4) << 30) + 4096)) == 0);
    close(fd);

    std::string reason;
    const MtpSidecarFd opened = OpenMtpSidecar(big_side.string(), &reason);
    CHECK(opened.Get() >= 0 && opened.Bytes() > kMaxSidecarIdBytes);
    std::optional<uint64_t> hashed_bytes;
    CHECK(SidecarIdFd(opened.Get(), &hashed_bytes) == "unreadable" && !hashed_bytes.has_value());

    setenv("CRUCIBLE_MTP_SIDECAR", big_side.c_str(), 1);
    const FatalScope scope(FatalMode::kThrow);
    bool threw_switch = false;
    std::string msg;
    try {
      Loader loader(pack.root.string(), /*vision=*/false);
    } catch (const FatalError& e) {
      threw_switch = (e.Kind() == FatalKind::kSwitch && e.ExitCode() == 2);
      msg = e.what();
    }
    unsetenv("CRUCIBLE_MTP_SIDECAR");
    CHECK(threw_switch);
    CHECK(msg.find("oversized_sidecar.safetensors") != std::string::npos);
    CHECK(msg.find("is not a readable file") != std::string::npos);
    CHECK(msg.find(pack.root.filename().string()) == std::string::npos);
  }));
}

#ifdef QWEN4_MODEL_TARGET
// 7. The encoder of a native FP8 checkpoint runs the EXL3 tower: every tower linear keeps its EXL3 view, and the
// GEMM plans build. BF16 copies of the tower linears in the same checkpoint are not used.
void TestNativeFp8CheckpointKeepsExl3Tower() {
  const SyntheticPack pack(/*native_fp8=*/true);
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    std::vector<float> partial(1 << 20);
    std::vector<__half> xh(1 << 20);
    ImageInput image{};
    image.height = 32;
    image.width = 32;
    {
      VisionEncoder enc(pack.root.string(), partial.data(), partial.size(), xh.data(), xh.size());
      // EncodeSlice builds the plans, then throws on rgb == nullptr before any kernel launch.
      bool threw_rgb = false;
      try {
        enc.EncodeSlice(image, nullptr, nullptr, 0, nullptr);
      } catch (const std::logic_error&) {
        threw_rgb = true;
      }
      CHECK(threw_rgb && enc.PlanCount() == 2);
    }
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));
  CHECK(EndsCleanly([&] {
    ResetFaults();
    const FatalScope scope(FatalMode::kThrow);
    {
      Loader loader(pack.root.string(), /*vision=*/true);
      VisionW v;
      loader.LoadVision(v);
      const auto exl3 = [](const Lin& L) { return L.tiles && L.suh && L.svh && !L.bf16 && PrefillWidthSupported(L.K); };
      for (const auto& b : v.blocks) {
        CHECK(exl3(b.q) && exl3(b.k) && exl3(b.v));
        CHECK(exl3(b.o) && exl3(b.fc1) && exl3(b.fc2));
      }
      CHECK(exl3(v.m1) && exl3(v.m2));
    }
    CHECK(LiveDevAllocs() == 0 && LiveHostAllocs() == 0 && LiveStreams() == 0 && g_double_frees.load() == 0);
  }));
}
#endif

}  // namespace

int main() {
  // Strix Halo memory policy defaults (never overwrite caller values); set before any child initializes HIP.
  CHECK(crucible::SetRuntimeMemoryDefaults());

  TestArenaOverflowAndOomRaii();
  TestUploadMoeOomCleanup();
  const SyntheticPack pack;
  TestLoaderVisionAndRunRaii(pack);
  TestVisionEncoderDestructorAndReserveOom(pack);
  TestLoaderSidecarSingleOpenRace(pack);
  TestLoaderRejectsUnreadableSidecarId(pack);
#ifdef QWEN4_MODEL_TARGET
  TestNativeFp8CheckpointKeepsExl3Tower();
  std::puts("PASS: qwen4_loader_raii_gpu_test");
#else
  std::puts("PASS: flashnext_loader_raii_gpu_test");
#endif
  return 0;
}
