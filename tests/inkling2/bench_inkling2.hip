// Build this TU twice, once with the original headers. See README.md.
#include <engine/model/inkling2/gpu_mtp_kernels.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <random>

using namespace crucible::inkling2;

// Only host callbacks cross the boundary between builds. The two workspaces can differ in layout.
struct BenchArm {
  std::function<void()> run;
  std::function<std::vector<float>()> read;
};
BenchArm Before(const std::string& name);

namespace {
constexpr auto mini = kInkling2Mini;
constexpr int D = mini.hidden, I = mini.moe_inter, K = mini.top_k;

std::vector<float> Download(const float* src, size_t n) {
  std::vector<float> v(n);
  HIP_OK(hipMemcpy(v.data(), src, n * sizeof(float), hipMemcpyDeviceToHost));
  return v;
}

struct Fixture {
  std::mt19937 rng{1977};
  DeviceArena mem;
  explicit Fixture(size_t bytes) : mem(bytes) {}
  std::vector<float> Values(size_t n) {
    std::vector<float> v(n);
    for (auto& x : v) x = float(int(rng() & 1023) - 512) / 8192;
    return v;
  }
  float* Floats(size_t n) {
    return mem.UploadVector(Values(n));
  }
};

BenchArm Prep() {
  auto f = std::make_shared<Fixture>(12 << 20);
  InklingAttnPrepParams p{};
  p.n_tokens = 1;
  p.hidden = D;
  p.rank = mini.loop_gate_rank;
  p.phys = 17;
  p.n_blocks = 3;
  p.n_prev_blocks = 1;
  p.has_msg = p.is_full = 1;
  p.eps = mini.rms_norm_eps;
  p.h_in = f->Floats(D);
  p.blocks = f->Floats(3 * D);
  p.prev_h = f->Floats(D);
  p.prev_blocks = f->Floats(D);
  p.attn_query = f->Floats(3 * D);
  p.msg_queries = f->Floats(4 * D);
  float* y = f->Floats(4 * D);
  p.msg_mlp_out = y + 3 * D;
#ifndef INKLING_BASELINE
  // Scratch allocation must not advance the reference random sequence.
  p.scratch = reinterpret_cast<float*>(f->mem.AllocBytes(PrepScratchElements(mini, 1) * sizeof(float)));
#endif
  for (int b = 0; b < 3; ++b) {
    p.norm[b] = f->Floats(D);
    p.out[b] = y + b * D;
#ifdef INKLING_BASELINE
    p.ctrl[b] = {f->Floats(2 * D * p.rank), f->Floats(D * p.rank), f->Floats(D * p.rank)};
#else
    p.ctrl[b].down = {f->Floats(2 * D * p.rank)};
    p.ctrl[b].gain = UploadPrepMatrix(f->mem, nullptr, "", f->Values(D * p.rank), p.rank);
    p.ctrl[b].forget = UploadPrepMatrix(f->mem, nullptr, "", f->Values(D * p.rank), p.rank);
#endif
  }
#ifdef INKLING_BASELINE
  auto* slot = reinterpret_cast<InklingAttnPrepParams*>(f->mem.AllocBytes(sizeof(p)));
  auto run = [f, slot, p] {
    HIP_OK(hipMemcpyAsync(slot, &p, sizeof(p), hipMemcpyHostToDevice));
    InklingAttnPrepKernel<<<1, 256, (2 * D + p.rank) * sizeof(float)>>>(slot);
  };
#else
  auto run = [f, p] { LaunchInklingAttnPrep(p, nullptr); };
#endif
  return {run, [f, y] { return Download(y, 4 * D); }};
}

BenchArm Exl3() {
  auto f = std::make_shared<Fixture>(32 << 20);
  std::vector<DeviceExl3Expert> refs(K);
  const float* x = f->Floats(D);
  float* y = f->Floats(K * 2 * I);
  for (auto& expert : refs) {
    for (auto* lin : {&expert.gate, &expert.up}) {
      const int k = 4;
      std::vector<uint8_t> w(D * I * k / 8);
      for (auto& b : w) b = uint8_t(f->rng());
      std::vector<uint16_t> scales(D, 0x3400);
      *lin = UploadExl3LinearToArena(f->mem, w.data(), scales.data(), scales.data(), D, I, k);
    }
  }
  const int* idx = f->mem.UploadVector(std::vector<int>{4, 0, 7, 2, 6, 3, 1, 5});
#ifdef INKLING_BASELINE
  auto ws = std::make_shared<Inkling2DeviceWorkspace>(mini, 1);
  auto run = [=] {
    int ids[K];
    HIP_OK(hipMemcpy(ids, idx, sizeof(ids), hipMemcpyDeviceToHost));
    for (int slot = 0; slot < K; ++slot) {
      const auto& expert = refs[ids[slot]];
      LaunchInkling2Exl3Linear(expert.gate, x, 1, I, y + slot * 2 * I, *ws);
      LaunchInkling2Exl3Linear(expert.up, x, 1, I, y + slot * 2 * I + I, *ws);
    }
  };
#else
  auto* experts = f->mem.UploadVector(refs);
  auto run = [=] { LaunchRoutedExl3(experts, idx, x, y, K, K, D, I, false, nullptr); };
#endif
  return {run, [f, y] { return Download(y, K * 2 * I); }};
}

BenchArm BlockFp(bool nv, bool down) {
  auto f = std::make_shared<Fixture>(200 << 20);
  const int in = down ? I : D, out = down ? D : 2 * I;
  const size_t n = size_t(K) * in * out;
  std::vector<uint8_t> w(n / (nv ? 2 : 1)), scales(n / (nv ? 16 : 32));
  for (auto& b : w) {
    b = uint8_t(f->rng());
    if (!nv && (b & 127) == 127) b ^= 1;
  }
  for (auto& s : scales) s = nv ? uint8_t(f->rng() % 127) : uint8_t(120 + f->rng() % 12);
  std::vector<float> outer(K);
  for (int e = 0; e < K; ++e) outer[e] = float(e + 1) / 137.0f;
  auto* x = f->Floats(in * (down ? K : 1));
  auto* y = f->Floats(K * out);
  auto* idx = f->mem.UploadVector(std::vector<int>{4, 0, 7, 2, 6, 3, 1, 5});
#ifdef INKLING_BASELINE
  // The old plugin had no packed path. Give it pre-dequantized weights outside the timer.
  std::vector<float> dense(n);
  for (int e = 0; e < K; ++e) {
    const size_t off = size_t(e) * in * out;
    if (nv) DequantizeNvfp4Expert(w.data() + off / 2, scales.data() + off / 16, outer[e], 1, out, in, dense.data() + off);
    else DequantizeMxfp8Expert(w.data() + off, scales.data() + off / 32, out, in, dense.data() + off);
  }
  if (!down) {
    std::vector<float> split(n);
    DeinterleaveGateUp(dense.data(), K, out, in, split.data());
    dense.swap(split);
  }
  auto* weights = f->mem.UploadVector(dense);
  auto run = [=] {
    InklingDenseMoeLinearKernel<<<dim3(out / 8, K), 256>>>(x, weights, idx, 1, K, in, out, down, y);
  };
#else
  DeviceBlockFp weights{f->mem.UploadVector(w), f->mem.UploadVector(scales), nv ? f->mem.UploadVector(outer) : nullptr};
  auto run = [=] { LaunchBlockFp(weights, x, idx, K, K, in, out, down, y, nullptr); };
#endif
  return {run, [=] { (void)f; return Download(y, K * out); }};
}

// Generate nonzero Mini weights on the device so setup does not need a second model in host RAM.
#ifdef INKLING_BASELINE
#define InitMatrix InitMatrixBefore
#endif
__global__ void InitMatrix(float* x, size_t n, unsigned seed, bool head = false) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned h = unsigned(i) ^ seed;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  const float v = float(int(h >> 20) - 2048) / 131072.0f;
  if (!head) x[i] = v;
#ifdef INKLING_BASELINE
  else x[i] = DevRoundBf16(v);
#else
  else reinterpret_cast<uint16_t*>(x)[i] = uint16_t(__float_as_uint(DevRoundBf16(v)) >> 16);
#endif
}

struct DraftFixture {
  const Inkling2MtpGeometry g = kInkling2MiniMtp;
  Inkling2MtpDeviceWeights dw;
  Inkling2MtpDeviceState st{g, 2048};
  Inkling2MtpDeviceWorkspace ws{g, 1024};
  Inkling2LinearRef head;
  const float* anchor;
  MtpProposal result;
  unsigned seed = 11;

  float* Random(size_t n) {
    float* p = reinterpret_cast<float*>(dw.arena.AllocBytes(n * sizeof(float)));
    InitMatrix<<<(n + 255) / 256, 256>>>(p, n, ++seed);
    HIP_OK(hipGetLastError());
    return p;
  }
  Inkling2LinearRef Matrix(int in, int out) {
    return {in, out, 0, nullptr, nullptr, nullptr, Random(size_t(in) * out)};
  }
  DraftFixture() {
    dw.geom = g;
    dw.arena = DeviceArena(size_t(4) << 30);
    const int q = g.q_heads * g.head_dim, kv = g.kv_heads * g.head_dim, r = g.markov_rank;
    auto* norm = dw.arena.UploadVector(std::vector<float>(D, 1.0f));
    dw.fuse_weight = Random((g.layers + 1) * g.num_taps);
    dw.final_norm = dw.markov_dflare_norm = norm;
    dw.mask_embed = Random(D);
    dw.markov_w1 = Random(g.vocab * r);
    dw.rnn_proj_w = Random(g.RnnProjOutDim() * g.RnnProjInDim());
    dw.rnn_proj_b = Random(g.RnnProjOutDim());
    dw.hidden_out_w = Random(D * r);
    dw.hidden_out_b = Random(D);
    for (int l = 0; l < g.layers; ++l) {
      auto& w = dw.layers.emplace_back();
      w.is_local = g.IsLocalLayer(l);
      w.input_layernorm = w.dflare_norm = w.post_attention_layernorm = norm;
      w.q_norm = w.k_norm = w.k_norm_ctx = norm;
      w.q_proj = Matrix(D, q);
      w.k_proj = Matrix(D, kv);
      w.v_proj = Matrix(D, kv);
      w.o_proj = Matrix(q, D);
      w.k_proj_ctx = Matrix(D, kv);
      w.v_proj_ctx = Matrix(D, kv);
      w.gate_proj = Matrix(D, g.intermediate);
      w.up_proj = Matrix(D, g.intermediate);
      w.down_proj = Matrix(g.intermediate, D);
    }
    // Both arms start from the same BF16 checkpoint values. The baseline
    // expands the head to FP32, as in its checkpoint loader.
    head.in_dim = D;
    head.out_dim = g.unpadded_vocab;
    const size_t count = size_t(D) * g.unpadded_vocab;
#ifdef INKLING_BASELINE
    auto* ptr = dw.arena.AllocBytes(count * sizeof(float));
    head.dense_w = reinterpret_cast<float*>(ptr);
#else
    auto* ptr = dw.arena.AllocBytes(count * sizeof(uint16_t));
    head.bf16_w = reinterpret_cast<uint16_t*>(ptr);
#endif
    InitMatrix<<<(count + 255) / 256, 256>>>(reinterpret_cast<float*>(ptr), count, ++seed, true);
    HIP_OK(hipGetLastError());
    anchor = Random(D);
    const size_t n = 1024 * g.num_taps * D;
    auto taps = Download(Random(n), n);
    WarmMtpContextGpu(dw, taps.data(), 1024, st, ws);
  }
};

BenchArm Draft(bool one) {
  auto f = std::make_shared<DraftFixture>();
  auto run = [=] {
    f->result = ProposeMtpBlockGpu(f->dw, f->st, 123, f->anchor, f->head, 30.0f, f->ws, nullptr, false, nullptr
#ifndef INKLING_BASELINE
        , one ? 1 : 7
#endif
    );
  };
  return {run, [=] {
    const auto& r = f->result;
    if (one) return std::vector<float>{float(r.draft_tokens.at(0))};
    auto data = r.final_rnn_state;
    data.insert(data.end(), r.draft_tokens.begin(), r.draft_tokens.end());
    auto logits = Download(f->ws.logits, f->g.unpadded_vocab);
    data.insert(data.end(), logits.begin(), logits.end());
    return data;
  }};
}

// Force a ring wrap. The timed interval includes only capture and restore.
BenchArm Rollback() {
  constexpr int rows = 8;
  auto st = std::make_shared<Inkling2DeviceState>(mini, mini.sliding_window + rows);
  auto log = std::make_shared<Inkling2DeviceRollbackBuffer>(mini, rows);
  st->pos = mini.sliding_window - 3;
  HIP_OK(hipMemset(st->kv_arena.base, 0x3c, st->kv_pool_bytes));
  HIP_OK(hipMemset(st->conv_arena.base, 0x35, st->conv_pool_bytes));
  auto run = [=] {
    log->Capture(*st, rows);
    st->pos += rows;
    log->RestorePreVerify(*st);
  };
  auto read = [=] {
    // Dirty the pools outside the timer, then compare only the saved locations.
    log->Capture(*st, rows);
    HIP_OK(hipMemset(st->kv_arena.base, 0, st->kv_pool_bytes));
    HIP_OK(hipMemset(st->conv_arena.base, 0, st->conv_pool_bytes));
    st->pos += rows;
    log->RestorePreVerify(*st);
    if (st->pos != mini.sliding_window - 3) throw std::runtime_error("rollback position mismatch");
    auto result = Download(reinterpret_cast<float*>(st->conv_arena.base), st->conv_pool_bytes / sizeof(float));
    constexpr int width = mini.kv_heads * mini.head_dim;
    for (const auto& slot : st->kv) {
      if (!slot.is_sliding) continue;
#ifdef INKLING_BASELINE
      const float* rows_of[] = {reinterpret_cast<const float*>(slot.k), reinterpret_cast<const float*>(slot.v)};
#else
      const float* rows_of[] = {slot.K<float>(), slot.V<float>()};
#endif
      for (const float* base : rows_of) {
        for (int i = 0; i < rows; ++i) {
          const auto row = Download(base + ((st->pos + i) % slot.capacity) * width, width);
          result.insert(result.end(), row.begin(), row.end());
        }
      }
    }
    return result;
  };
  return {run, read};
}

BenchArm Make(const std::string& name) {
  if (name == "rollback8") return Rollback();
  if (name == "attn") return Prep();
  if (name == "exl3") return Exl3();
  if (name.starts_with("draft")) return Draft(name == "draft1");
  return BlockFp(name.starts_with("nv"), name.ends_with("down"));
}
}  // namespace

#ifdef INKLING_BASELINE
BenchArm Before(const std::string& name) { return Make(name); }
#else
static double Time(const BenchArm& arm, int reps) {
  const auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) arm.run();
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / reps;
}

// A single active expert set can fit in the 32 MiB cache. Read a disjoint
// 96 MiB buffer before each cold call, outside the timed interval.
__global__ void FlushCache(const volatile unsigned* data, unsigned* sink) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned value = data[i];
  if ((i & 31) == 0) sink[i >> 5] = value;
}

static double TimeCold(const BenchArm& arm, const DeviceArena& buffer) {
  constexpr unsigned words = (96 << 20) / sizeof(unsigned);
  auto* p = reinterpret_cast<unsigned*>(buffer.base);
  FlushCache<<<words / 256, 256>>>(p, p + words);
  HIP_OK(hipGetLastError());
  HIP_OK(hipDeviceSynchronize());
  return Time(arm, 1);
}

static void Check(const std::string& name, const BenchArm& a, const BenchArm& b) {
  const auto x = a.read(), y = b.read();
  if (x.empty() || x.size() != y.size()) throw std::runtime_error("output size mismatch");
  for (size_t i = 0; i < x.size(); ++i) {
    if (!std::isfinite(x[i]) || std::memcmp(&x[i], &y[i], sizeof(float))) {
      std::fprintf(stderr, "%s[%zu] %a != %a\n", name.c_str(), i, x[i], y[i]);
      throw std::runtime_error("output parity failed");
    }
  }
  std::printf("exact %s %zu\n", name.c_str(), x.size());
}

int main(int argc, char** argv) {
  hipDeviceProp_t props{};
  HIP_OK(hipGetDeviceProperties(&props, 0));
  std::printf("device %s wave %d multiprocessors %d\n", props.gcnArchName, props.warpSize, props.multiProcessorCount);
  if (props.warpSize != 32) return 2;
  const bool cold = argc > 2 && std::string(argv[2]) == "cold";
  DeviceArena buffer(cold ? 100 << 20 : 0);
  if (cold) HIP_OK(hipMemset(buffer.base, 0x53, buffer.capacity));
  bool selected = false;
  for (std::string name : {"attn", "exl3", "nv-gu", "nv-down", "mx-gu", "mx-down", "draft7", "draft1", "rollback8"}) {
    if (cold && !name.starts_with("nv") && !name.starts_with("mx")) continue;
    if (!cold && argc > 2 && name != argv[2]) continue;
    selected = true;
    const auto a = Before(name), b = Make(name);
    Time(a, 2);
    Time(b, 2);
    Check(name, a, b);
    const int reps = name.starts_with("draft") ? 1 : (name == "attn" ? 50 : 12);
    for (int cycle = 0; cycle < 4; ++cycle) {
      for (char arm : std::string("ABBA")) {
        const auto& current = arm == 'A' ? a : b;
        const double us = cold ? TimeCold(current, buffer) : Time(current, reps);
        std::string clk = "unknown";
        if (argc > 1) {
          std::ifstream f(argv[1]);
          for (std::string line; std::getline(f, line);) if (line.find('*') != line.npos) clk = line;
        }
        std::printf("timing %s %d %c %.3f us %s\n", name.c_str(), cycle, arm, us, clk.c_str());
      }
    }
    Check(name, a, b);
  }
  return selected ? 0 : 2;
}
#endif
