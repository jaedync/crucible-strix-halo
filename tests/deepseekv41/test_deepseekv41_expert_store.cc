// Host-only unit tests for Dsv41ExpertStore (engine/model/deepseekv41/expert_store.h).
// Covers standalone header compilation, manifest validation, payload digests, cache-sized
// routing passes, eviction, compaction, and exception-safe rollback when a HIP copy fails
// mid-compaction.
#include "../../engine/model/deepseekv41/expert_store.h"
#include "../../engine/model/deepseekv41/pinned_host_buf.h"

#include <sys/resource.h>
#include <sys/stat.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

namespace {

int g_fail_memcpy_call = 0;
int g_memcpy_calls = 0;
int g_async_copies = 0;
int g_fail_async_call = 0;
bool g_arm_oom_on_async_fail = false;
bool g_fail_host_malloc = false;
bool g_fail_host_get_device_pointer = false;
bool g_missing_alias = false;
bool g_fail_arena_register = false;
int g_arena_registrations = 0;
void* g_registered_arena = nullptr;
int g_host_register_calls = 0;
int g_fail_host_register_from = -1;
bool g_integrated = true;
hipError_t g_last_error = hipSuccess;

}  // namespace

static thread_local int g_fail_alloc_countdown = 0;
static thread_local bool g_fail_all_allocs = false;
static thread_local int g_alloc_events = 0;
static thread_local bool g_count_allocs = false;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_count_allocs) ++g_alloc_events;
  if (g_fail_all_allocs) throw std::bad_alloc();
  if (g_fail_alloc_countdown > 0 && --g_fail_alloc_countdown == 0) {
    throw std::bad_alloc();
  }
  if (void* p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(size_t bytes, const std::nothrow_t&) noexcept {
  return std::malloc(bytes ? bytes : 1);
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { ::operator delete(p); }

const char* hipGetErrorString(hipError_t error) { return error == hipSuccess ? "hipSuccess" : "hipError"; }

hipError_t hipMalloc(void** ptr, size_t bytes) {
  *ptr = std::malloc(bytes ? bytes : 1);
  return *ptr ? hipSuccess : 1;
}

hipError_t hipFree(void* ptr) {
  std::free(ptr);
  return hipSuccess;
}

hipError_t hipHostRegister(void* ptr, size_t bytes, unsigned int) {
  if (bytes >= (2u << 20)) {
    CHECK(reinterpret_cast<uintptr_t>(ptr) % (2u << 20) == 0);
    if (g_fail_arena_register) return g_last_error = 1;
    CHECK(g_registered_arena == nullptr);
    g_registered_arena = ptr;
    ++g_arena_registrations;
  }
  const int call = g_host_register_calls++;
  if (g_fail_host_register_from >= 0 && call >= g_fail_host_register_from) {
    g_last_error = 1;
    return 1;
  }
  return hipSuccess;
}
hipError_t hipHostUnregister(void* p) {
  if (p == g_registered_arena) g_registered_arena = nullptr;
  return hipSuccess;
}

hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int) {
  if (g_fail_host_malloc) {
    g_last_error = 1;
    return 1;
  }
  void* p = nullptr;
  if (posix_memalign(&p, 4096, bytes ? bytes : 1) != 0) {
    g_last_error = 1;
    return 1;
  }
  *ptr = p;
  return hipSuccess;
}

hipError_t hipHostFree(void* ptr) {
  std::free(ptr);
  return hipSuccess;
}

hipError_t hipGetDevice(int* device) {
  *device = 0;
  return hipSuccess;
}

hipError_t hipDeviceGetAttribute(int* value, int attribute, int) {
  if (attribute != hipDeviceAttributeIntegrated) return 1;
  *value = g_integrated ? 1 : 0;
  return hipSuccess;
}

hipError_t hipHostGetDevicePointer(void** ptr, void* host_ptr, unsigned int) {
  if (g_fail_host_get_device_pointer) {
    g_last_error = 1;
    return 1;
  }
  *ptr = g_missing_alias ? nullptr : host_ptr;
  return hipSuccess;
}

hipError_t hipGetLastError(void) {
  const hipError_t err = g_last_error;
  g_last_error = hipSuccess;
  return err;
}

hipError_t hipMemset(void* ptr, int value, size_t bytes) {
  std::memset(ptr, value, bytes);
  return hipSuccess;
}

hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind) {
  ++g_memcpy_calls;
  if (g_fail_memcpy_call > 0 && g_memcpy_calls == g_fail_memcpy_call) return 1;
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind, hipStream_t) {
  ++g_async_copies;
  if (g_fail_async_call > 0 && g_async_copies == g_fail_async_call) {
    if (g_arm_oom_on_async_fail) g_fail_all_allocs = true;
    return 1;
  }
  std::memcpy(dst, src, bytes);
  return hipSuccess;
}

hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
  *stream = reinterpret_cast<hipStream_t>(new int(0));
  return hipSuccess;
}

hipError_t hipStreamDestroy(hipStream_t stream) {
  delete reinterpret_cast<int*>(stream);
  return hipSuccess;
}

hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }

hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned int) {
  *event = reinterpret_cast<hipEvent_t>(new int(0));
  return hipSuccess;
}

hipError_t hipEventDestroy(hipEvent_t event) {
  delete reinterpret_cast<int*>(event);
  return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }

namespace {

struct TempDir {
  fs::path path;
  explicit TempDir(const char* name) {
    static std::atomic<int> counter{0};
    path = fs::temp_directory_path() /
           ("crucible-dsv41-expert-" + std::string(name) + "-" + std::to_string(::getpid()) + "-" +
            std::to_string(counter.fetch_add(1)));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

uint8_t PatternByte(size_t record, uint64_t pos) {
  return static_cast<uint8_t>(((record + 1u) * 73u + pos * 29u + (pos >> 8) * 11u + (pos >> 16) * 5u) & 0xffu);
}

struct SidecarData {
  std::string header;
  std::vector<std::vector<std::string>> rows;
  std::vector<uint8_t> bin;
};

struct ProjLayout {
  int k = 0;
  uint64_t tiles_off = 0;
  uint64_t tiles_bytes = 0;
  uint64_t in_off = 0;
  uint64_t in_bytes = 0;
  uint64_t out_off = 0;
  uint64_t out_bytes = 0;
};

struct RecLayout {
  ProjLayout p[3];
  uint64_t length = 0;
};

RecLayout LayoutRecord(int hidden, int inter, int k) {
  const int in_dims[3] = {hidden, inter, hidden};
  const int out_dims[3] = {inter, hidden, inter};
  RecLayout out;
  uint64_t off = 0;
  for (int p = 0; p < 3; ++p) {
    auto& lp = out.p[p];
    lp.k = k;
    off = AlignUp256(off);
    lp.tiles_off = off;
    lp.tiles_bytes = static_cast<uint64_t>(out_dims[p] / 16) * static_cast<uint64_t>(in_dims[p] / 16) *
                     static_cast<uint64_t>(crucible::TileDwords(k)) * 4ull;
    off += lp.tiles_bytes;
    off = AlignUp256(off);
    lp.in_off = off;
    lp.in_bytes = static_cast<uint64_t>(in_dims[p]) * 2ull;
    off += lp.in_bytes;
    off = AlignUp256(off);
    lp.out_off = off;
    lp.out_bytes = static_cast<uint64_t>(out_dims[p]) * 2ull;
    off += lp.out_bytes;
  }
  out.length = (off + 4095ull) & ~4095ull;
  return out;
}

SidecarData MakeSidecar(const fs::path& ckpt, int layers, int experts, int hidden, int inter,
                        const std::vector<int>& ks) {
  SidecarData d;
  d.header = "# format=crucible-dsv41-expert-sidecar\n# version=3\n# layers=" + std::to_string(layers) +
             "\n# experts=" + std::to_string(experts) + "\n# hidden=" + std::to_string(hidden) +
             "\n# inter=" + std::to_string(inter) +
             "\n# checkpoint_fingerprint=" + Dsv41CheckpointFingerprint(ckpt.string()) + "\n" +
             "layer\texpert\toffset\tlength\t"
             "w1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\tw1_in_bytes\tw1_out_off\tw1_out_bytes\t"
             "w2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\tw2_in_bytes\tw2_out_off\tw2_out_bytes\t"
             "w3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\tw3_in_bytes\tw3_out_off\tw3_out_bytes\tsha256\n";
  uint64_t offset = 0;
  for (int layer = 0; layer < layers; ++layer) {
    for (int expert = 0; expert < experts; ++expert) {
      const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(experts) + static_cast<size_t>(expert);
      const int k = ks.empty() ? 1 : ks[idx];
      const auto rec = LayoutRecord(hidden, inter, k);
      std::vector<std::string> row = {
          std::to_string(layer), std::to_string(expert), std::to_string(offset), std::to_string(rec.length)};
      for (int p = 0; p < 3; ++p) {
        const auto& lp = rec.p[p];
        row.push_back(std::to_string(lp.k));
        row.push_back(std::to_string(lp.tiles_off));
        row.push_back(std::to_string(lp.tiles_bytes));
        row.push_back(std::to_string(lp.in_off));
        row.push_back(std::to_string(lp.in_bytes));
        row.push_back(std::to_string(lp.out_off));
        row.push_back(std::to_string(lp.out_bytes));
      }
      std::vector<uint8_t> payload(static_cast<size_t>(rec.length));
      for (size_t i = 0; i < payload.size(); ++i) payload[i] = PatternByte(idx, static_cast<uint64_t>(i));
      crucible::Sha256 hash;
      hash.Update(payload.data(), payload.size());
      row.push_back(hash.HexDigest());
      d.rows.push_back(std::move(row));
      d.bin.insert(d.bin.end(), payload.begin(), payload.end());
      offset += rec.length;
    }
  }
  return d;
}

void WriteCheckpoint(const fs::path& ckpt) {
  fs::create_directories(ckpt);
  const auto write = [](const fs::path& p, const char* text) {
    std::ofstream out(p, std::ios::binary);
    out << text;
  };
  write(ckpt / "config.json", "{\"model_type\":\"deepseek_v41\"}");
  write(ckpt / "quantization_config.json", "{}");
  write(ckpt / "model.safetensors.index.json", "{\"weight_map\":{}}");
}

void WriteSidecar(const fs::path& store, const SidecarData& d) {
  fs::create_directories(store);
  {
    std::ofstream out(store / "manifest.tsv", std::ios::binary);
    out << d.header;
    for (const auto& row : d.rows) {
      for (size_t i = 0; i < row.size(); ++i) {
        if (i) out << '\t';
        out << row[i];
      }
      out << '\n';
    }
  }
  {
    std::ofstream out(store / "experts.bin", std::ios::binary);
    out.write(reinterpret_cast<const char*>(d.bin.data()), static_cast<std::streamsize>(d.bin.size()));
  }
}

void CheckResidentDescriptorPattern(const Dsv41ExpertStore& store, const SidecarData& data, int layer, int expert,
                                    int experts) {
  const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(experts) + static_cast<size_t>(expert);
  const auto& row = data.rows[idx];
  const auto col = [&](size_t c) { return std::stoull(row[c]); };
  const Dsv41DeviceExpert& ex = store.DeviceTable(layer)[expert];
  if (ex.w1.tiles == nullptr) {
    CHECK(ex.w1.in_scale == nullptr && ex.w1.out_scale == nullptr);
    CHECK(ex.w2.tiles == nullptr && ex.w3.tiles == nullptr);
    return;
  }
  const auto check_span = [&](const void* p, size_t off_col, size_t bytes_col) {
    const auto* b = static_cast<const uint8_t*>(p);
    const uint64_t off = col(off_col);
    const uint64_t bytes = col(bytes_col);
    CHECK(b != nullptr && bytes > 0);
    if (!b || bytes == 0) return;
    CHECK(b[0] == PatternByte(idx, off));
    CHECK(b[bytes - 1] == PatternByte(idx, off + bytes - 1));
  };
  check_span(ex.w1.tiles, 5, 6);
  check_span(ex.w1.in_scale, 7, 8);
  check_span(ex.w1.out_scale, 9, 10);
  check_span(ex.w2.tiles, 12, 13);
  check_span(ex.w2.in_scale, 14, 15);
  check_span(ex.w2.out_scale, 16, 17);
  check_span(ex.w3.tiles, 19, 20);
  check_span(ex.w3.in_scale, 21, 22);
  check_span(ex.w3.out_scale, 23, 24);
}

Dsv41ExpertStreamSettings Settings(const TempDir& dir, uint64_t cache_bytes) {
  Dsv41ExpertStreamSettings settings;
  settings.enabled = true;
  settings.cache_bytes = static_cast<size_t>(cache_bytes);
  settings.checkpoint_dir = (dir.path / "ckpt").string();
  settings.store_dir = (dir.path / "sidecar").string();
  return settings;
}

bool ThrowsContaining(const std::function<void()>& fn, const char* text) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (std::strstr(e.what(), text) != nullptr) return true;
    std::fprintf(stderr, "unexpected error '%s' (wanted '%s')\n", e.what(), text);
    return false;
  }
  return false;
}

void TestStandaloneHeaderAndBasicMetadata() {
  TempDir dir("basic");
  WriteCheckpoint(dir.path / "ckpt");
  const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
  WriteSidecar(dir.path / "sidecar", data);
  Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128);
  CHECK(store.DeviceTable() != nullptr);
  std::vector<Dsv41DeviceExpert> experts;
  store.FillMetadata(0, experts);
  CHECK(experts.size() == 1);
  CHECK(experts[0].w1.exl3_k == 1 && experts[0].w2.exl3_k == 1 && experts[0].w3.exl3_k == 1);
  CHECK(experts[0].w1.tiles == nullptr);
}

void TestManifestValidationRejectsBadSidecars() {
  const auto expect_rejected = [](const char* name, const std::function<void(SidecarData&)>& mutate,
                                  const char* expected) {
    TempDir dir(name);
    WriteCheckpoint(dir.path / "ckpt");
    auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    mutate(data);
    WriteSidecar(dir.path / "sidecar", data);
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128); }, expected));
  };

  expect_rejected(
      "bad-k",
      [](SidecarData& d) {
        d.rows[0][4] = "9";
        for (int p = 0; p < 3; ++p) d.rows[0][4 + p * 7] = "9";
      },
      "invalid EXL3 k");
  expect_rejected(
      "unaligned",
      [](SidecarData& d) { d.rows[0][5] = "1"; },
      "unaligned manifest section");
  expect_rejected(
      "section-size",
      [](SidecarData& d) { d.rows[0][6] = "2049"; },
      "section size does not match");
  expect_rejected(
      "fingerprint",
      [](SidecarData& d) {
        const size_t pos = d.header.find("# checkpoint_fingerprint=");
        const size_t end = d.header.find('\n', pos);
        d.header.replace(pos + 25, end - pos - 25, "deadbeef");
      },
      "does not match the checkpoint");
  expect_rejected(
      "record-bounds",
      [](SidecarData& d) { d.rows[0][2] = "4096"; },
      "outside experts.bin");
  expect_rejected(
      "duplicate",
      [](SidecarData& d) { d.rows.push_back(d.rows[0]); },
      "duplicate manifest entry");
  expect_rejected(
      "bad-digest-format",
      [](SidecarData& d) { d.rows[0][25] = "not-a-sha256"; },
      "invalid record digest");

  // Aliased record ranges are rejected instead of serving one expert's bytes for another.
  {
    TempDir dir("record-overlap");
    WriteCheckpoint(dir.path / "ckpt");
    auto data = MakeSidecar(dir.path / "ckpt", 1, 2, 128, 128, {1, 1});
    data.rows[1][2] = "0";
    WriteSidecar(dir.path / "sidecar", data);
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 8192), 1, 2, 128, 128); }, "overlapping manifest records"));
  }

  // A source weight change must invalidate the manifest fingerprint.
  {
    TempDir dir("source-change");
    WriteCheckpoint(dir.path / "ckpt");
    std::ofstream(dir.path / "ckpt" / "model.safetensors", std::ios::binary) << "weights-one";
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    std::ofstream(dir.path / "ckpt" / "model.safetensors", std::ios::binary | std::ios::trunc) << "weights-two";
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128); }, "does not match the checkpoint"));
  }

  // Hidden source-weight files are ignored consistently by builder and C++.
  {
    TempDir dir("hidden-source");
    WriteCheckpoint(dir.path / "ckpt");
    std::ofstream(dir.path / "ckpt" / ".tmp.safetensors", std::ios::binary) << "hidden-a";
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    std::ofstream(dir.path / "ckpt" / ".tmp.safetensors", std::ios::binary | std::ios::trunc) << "hidden-b";
    Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128);
    CHECK(store.DeviceTable() != nullptr);
  }

  // A parent-verified expected fingerprint is accepted only when it matches the manifest.
  {
    TempDir dir("expected-fp");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    auto ok = Settings(dir, 8192);
    ok.expected_fingerprint = Dsv41CheckpointFingerprint((dir.path / "ckpt").string());
    Dsv41ExpertStore store(ok, 1, 1, 128, 128);
    CHECK(store.DeviceTable() != nullptr);
    auto bad = Settings(dir, 8192);
    bad.expected_fingerprint = std::string(64, 'a');
    CHECK(ThrowsContaining([&] { Dsv41ExpertStore store(bad, 1, 1, 128, 128); },
                           "does not match the checkpoint"));
  }

  // O_NOFOLLOW rejects a symlinked manifest and binary.
  {
    TempDir dir("manifest-symlink");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    fs::rename(dir.path / "sidecar" / "manifest.tsv", dir.path / "sidecar" / "manifest.real");
    fs::create_symlink("manifest.real", dir.path / "sidecar" / "manifest.tsv");
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128); }, "cannot open"));
  }
  {
    TempDir dir("bin-symlink");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    fs::rename(dir.path / "sidecar" / "experts.bin", dir.path / "sidecar" / "experts.real");
    fs::create_symlink("experts.real", dir.path / "sidecar" / "experts.bin");
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 8192), 1, 1, 128, 128); }, "cannot open"));
  }
  {
    TempDir dir("cache-small");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
    WriteSidecar(dir.path / "sidecar", data);
    CHECK(ThrowsContaining(
        [&] { Dsv41ExpertStore store(Settings(dir, 4096), 1, 1, 128, 128); }, "cache is smaller"));
  }
}

void DriveCompactionSequence(Dsv41ExpertStore& store, hipStream_t stream) {
  store.PrepareLayer(0, {0, 1, 2, 3, 4, 5}, stream);
  store.PrepareLayer(1, {4}, stream);
  store.PrepareLayer(0, {1, 0, 2, 3, 4, 5}, stream);
  store.PrepareLayer(1, {4, 0}, stream);
  store.PrepareLayer(0, {3, 0, 2, 4, 5}, stream);
  store.PrepareLayer(1, {4, 0, 1}, stream);
  store.PrepareLayer(0, {4, 0, 2, 5}, stream);
  store.PrepareLayer(1, {4, 0, 1, 2}, stream);
}

void TestEvictionCompactionAndRollback() {
  TempDir dir("compact");
  WriteCheckpoint(dir.path / "ckpt");
  // Two layers: layer 0 has six 8 KiB records; layer 1 has five 8 KiB records and one 16 KiB
  // record. Cache = 56 KiB (one full layer working set). Evicting alternating layer-0 records
  // leaves fragmented 8 KiB holes around protected layer-1 records, forcing compaction.
  const auto data = MakeSidecar(dir.path / "ckpt", 2, 6, 128, 128,
                                {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2});
  WriteSidecar(dir.path / "sidecar", data);
  const auto settings = Settings(dir, 57344);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

  {
    Dsv41ExpertStore store(settings, 2, 6, 128, 128);
    DriveCompactionSequence(store, stream);
    store.PrepareLayer(1, {4, 0, 1, 2, 5}, stream);
    store.PrepareLayer(1, {4, 0, 1, 2, 5}, stream);
    CHECK(store.DeviceTable() != nullptr);
    // The integrated path compacts with host memmove; descriptor pointers must follow the moved
    // records and still address each projection's exact payload bytes.
    for (int layer = 0; layer < 2; ++layer) {
      for (int expert = 0; expert < 6; ++expert) {
        CheckResidentDescriptorPattern(store, data, layer, expert, 6);
      }
    }
  }

  g_fail_arena_register = true;
  {
    Dsv41ExpertStore store(settings, 2, 6, 128, 128);
    DriveCompactionSequence(store, stream);
    // Fail the second compaction move's H2D copy after one resident has already moved.
    // Force the legacy device-arena fallback so compaction still runs through HIP copies.
    g_memcpy_calls = 0;
    g_fail_memcpy_call = 4;
    CHECK(ThrowsContaining([&] { store.PrepareLayer(1, {4, 0, 1, 2, 5}, stream); }, "HIP error"));
    g_fail_memcpy_call = 0;
    // The store must remain usable after partial compaction rollback.
    store.PrepareLayer(0, {0, 2}, stream);
    store.PrepareLayer(1, {4, 0, 1, 2}, stream);
    store.PrepareLayer(1, {4, 0, 1, 2, 5}, stream);
  }
  g_fail_arena_register = false;

  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

void TestPayloadDigestVerification() {
  TempDir dir("digest");
  WriteCheckpoint(dir.path / "ckpt");
  const auto data = MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1});
  WriteSidecar(dir.path / "sidecar", data);
  {
    std::fstream bin(dir.path / "sidecar" / "experts.bin", std::ios::binary | std::ios::in | std::ios::out);
    char byte = 1;
    bin.seekg(0);
    bin.read(&byte, 1);
    byte ^= 0x5a;
    bin.seekp(0);
    bin.write(&byte, 1);
  }
  Dsv41ExpertStore store(Settings(dir, 16384), 1, 1, 128, 128);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {0}, stream); }, "record digest mismatch"));
  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

void TestDeviceTableClearingAndFallbackArena() {
  TempDir dir("device-table");
  WriteCheckpoint(dir.path / "ckpt");
  const auto data = MakeSidecar(dir.path / "ckpt", 2, 2, 128, 128, {1, 1, 1, 1});
  WriteSidecar(dir.path / "sidecar", data);
  const uint64_t record_len = std::stoull(data.rows[0][3]);
  const auto settings = Settings(dir, 2ull * record_len);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  {
    Dsv41ExpertStore store(settings, 2, 2, 128, 128);
    CHECK(store.DeviceTable(0) != store.DeviceTable(1));
    store.PrepareLayer(0, {0, 1}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
    CHECK(store.DeviceTable(1)[0].w1.tiles == nullptr);
    // Loading layer 1 evicts layer 0 from the one-layer cache and clears its device slots.
    store.PrepareLayer(1, {0, 1}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
    CHECK(store.DeviceTable(0)[0].w1.in_scale == nullptr);
    CHECK(store.DeviceTable(1)[0].w1.tiles != nullptr);
    store.PrepareLayer(0, {0}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
  }
  // A discrete (non-integrated) device must skip the host-pinned arena and use the staged path.
  g_integrated = false;
  {
    Dsv41ExpertStore store(settings, 2, 2, 128, 128);
    store.PrepareLayer(0, {0}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
  }
  g_integrated = true;

  // Failed optional host-arena probes must consume their sticky HIP error before the fallback
  // allocation/registration path or a later hipGetLastError() check would see a stale failure.
  (void)hipGetLastError();
  g_fail_arena_register = true;
  {
    Dsv41ExpertStore store(settings, 2, 2, 128, 128);
    CHECK(hipGetLastError() == hipSuccess);
    store.PrepareLayer(0, {0}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
  }
  g_fail_arena_register = false;

  (void)hipGetLastError();
  g_fail_host_get_device_pointer = true;
  g_host_register_calls = 0;
  g_fail_host_register_from = 2;  // arena and table staging succeeds; both optional staging registrations fail.
  {
    Dsv41ExpertStore store(settings, 2, 2, 128, 128);
    CHECK(hipGetLastError() == hipSuccess);
    store.PrepareLayer(0, {0}, stream);
    CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
  }
  g_fail_host_get_device_pointer = false;
  g_fail_host_register_from = -1;
  g_host_register_calls = 0;

  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

void TestWorkerPoolDigestFailure() {
  TempDir dir("pool-digest");
  WriteCheckpoint(dir.path / "ckpt");
  const auto data = MakeSidecar(dir.path / "ckpt", 1, 4, 128, 128, {1, 1, 1, 1});
  WriteSidecar(dir.path / "sidecar", data);
  {
    std::fstream bin(dir.path / "sidecar" / "experts.bin", std::ios::binary | std::ios::in | std::ios::out);
    const uint64_t off = std::stoull(data.rows[2][2]);
    char byte = 0;
    bin.seekg(static_cast<std::streamoff>(off));
    bin.read(&byte, 1);
    byte ^= 0x5a;
    bin.seekp(static_cast<std::streamoff>(off));
    bin.write(&byte, 1);
  }
  const uint64_t record_len = std::stoull(data.rows[0][3]);
  Dsv41ExpertStore store(Settings(dir, 4ull * record_len), 1, 4, 128, 128);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  // Four distinct misses exercise the parallel worker pool; one corrupted record must fail the
  // whole pass and release every reserved arena block.
  CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {0, 1, 2, 3}, stream); },
                         "record digest mismatch"));
  bool recovered = true;
  try {
    store.PrepareLayer(0, {0, 3}, stream);
  } catch (...) {
    recovered = false;
  }
  CHECK(recovered);
  CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
  CHECK(store.DeviceTable(0)[3].w1.tiles != nullptr);
  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

void TestStagedPairVerification() {
  TempDir dir("staged-pair");
  WriteCheckpoint(dir.path / "ckpt");
  auto data = MakeSidecar(dir.path / "ckpt", 1, 5, 128, 128, {1, 2, 1, 2, 1});
  const auto path = dir.path / "sidecar" / "experts.bin";
  const size_t flip = std::stoull(data.rows[1][2]) + 1;
  data.bin[flip] ^= 1;
  WriteSidecar(dir.path / "sidecar", data);
  g_integrated = false;
  Dsv41ExpertStore store(Settings(dir, data.bin.size()), 1, 5, 128, 128);
  g_integrated = true;
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  // Neither staging buffer may be uploaded until both workers verify the pair.
  g_async_copies = 0;
  CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {0, 1, 2}, nullptr); }, "digest mismatch for layer 0 expert 1"));
  CHECK(g_async_copies == 0);
  CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
  data.bin[flip] ^= 1;
  WriteSidecar(dir.path / "sidecar", data);
  fs::resize_file(path, data.bin.size() - 4096);
  CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {3, 4}, nullptr); }, "unexpected EOF"));
  WriteSidecar(dir.path / "sidecar", data);
  store.PrepareLayer(0, {0, 1, 2, 3, 4}, nullptr);
  for (int id = 0; id < 5; ++id) {
    CHECK(store.DeviceTable(0)[id].w1.tiles != nullptr);
    CheckResidentDescriptorPattern(store, data, 0, id, 5);
  }
}

void TestLayerWorkingSetAdmission() {
  TempDir dir("working-set");
  WriteCheckpoint(dir.path / "ckpt");
  // 200 x 8 KiB records in one layer; a 120-record cache cannot hold a full layer pass.
  const auto data = MakeSidecar(dir.path / "ckpt", 1, 200, 128, 128, {});
  WriteSidecar(dir.path / "sidecar", data);
  const auto too_small = Settings(dir, 120ull * 8192ull);
  CHECK(ThrowsContaining([&] { Dsv41ExpertStore store(too_small, 1, 200, 128, 128); },
                         "one layer's routed-expert working set"));

  const auto settings = Settings(dir, 200ull * 8192ull);
  Dsv41ExpertStore store(settings, 1, 200, 128, 128);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
  std::vector<int> ids(126);
  for (int i = 0; i < 126; ++i) ids[static_cast<size_t>(i)] = i;
  store.PrepareLayer(0, ids, stream);
  for (int id : ids) CheckResidentDescriptorPattern(store, data, 0, id, 200);
  store.PrepareLayer(0, {0, 1, 2, 3, 4, 5}, stream);
  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

}  // namespace

// DSV41-01: a failed hipHostMalloc leaves a sticky error. The pageable fallback handles the failure, so the next
// hipGetLastError() check (after a kernel launch) must see a clean state. The fallback logs one line for the process.
void TestPinnedHostBufFallbackConsumesHipError() {
  (void)hipGetLastError();
  std::FILE* captured = std::tmpfile();
  CHECK(captured != nullptr);
  std::fflush(stderr);
  const int saved = ::dup(STDERR_FILENO);
  ::dup2(::fileno(captured), STDERR_FILENO);
  g_fail_host_malloc = true;
  Dsv41PinnedHostBuf first(4096);
  const hipError_t after_first = g_last_error;
  Dsv41PinnedHostBuf second;
  second.Resize(8192);
  const hipError_t after_second = g_last_error;
  g_fail_host_malloc = false;
  std::fflush(stderr);
  ::dup2(saved, STDERR_FILENO);
  ::close(saved);
  std::rewind(captured);
  std::string log(4096, '\0');
  log.resize(std::fread(log.data(), 1, log.size(), captured));
  std::fclose(captured);

  CHECK(after_first == hipSuccess && after_second == hipSuccess);
  CHECK(hipGetLastError() == hipSuccess);
  CHECK(!first.pinned && first.ptr == first.fallback.data() && first.bytes == 4096);
  CHECK(!second.pinned && second.ptr == second.fallback.data() && second.bytes == 8192);
  const size_t line = log.find("staging buffers use pageable memory");
  CHECK(line != std::string::npos && log.find("staging buffers", line + 1) == std::string::npos);

  first.ptr[4095] = 7;
  Dsv41PinnedHostBuf moved(std::move(first));
  CHECK(moved.ptr == moved.fallback.data() && moved.ptr[4095] == 7 && first.ptr == nullptr);
  second.Resize(16384);  // the allocator works again
  CHECK(second.pinned && second.bytes == 16384);
}

// EXPERT-IO-04: only a missing file has the placeholder digest. Every other read error stops the fingerprint.
void TestFingerprintReadErrors() {
  TempDir dir("fingerprint-io");
  const fs::path file = dir.path / "quantization_config.json";
  const auto digest_throws = [&] { return ThrowsContaining([&] { (void)Dsv41FileSha256(file.string()); }, "expert_store"); };
  CHECK(Dsv41FileSha256(file.string()) == "-");
  std::ofstream(dir.path / "blob", std::ios::binary) << "{}";
  fs::create_symlink("blob", file);  // a Hugging Face snapshot links into ../../blobs
  CHECK(Dsv41FileSha256(file.string()) == Dsv41FileSha256((dir.path / "blob").string()));
  CHECK(Dsv41FileSha256(file.string()).size() == 64);
  if (::geteuid() != 0) {
    fs::permissions(dir.path / "blob", fs::perms::none);
    CHECK(digest_throws());
  }
  fs::remove(file);
  fs::create_directory(file);
  CHECK(digest_throws());
  fs::remove(file);
  CHECK(::mkfifo(file.c_str(), 0600) == 0);
  CHECK(digest_throws());

  const fs::path ckpt = dir.path / "ckpt", weight = ckpt / "model.safetensors";
  const auto fingerprint = [&] { return Dsv41CheckpointFingerprint(ckpt.string()); };
  CHECK(ThrowsContaining([&] { (void)fingerprint(); }, "cannot list"));
  WriteCheckpoint(ckpt);
  const std::string bare = fingerprint();
  fs::create_directory(weight);  // the builder also skips a directory with this name
  CHECK(fingerprint() == bare);
  fs::remove(weight);
  std::ofstream(weight, std::ios::binary) << "weights";
  CHECK(fingerprint() != bare);
  fs::remove(weight);
  CHECK(::mkfifo(weight.c_str(), 0600) == 0);
  CHECK(ThrowsContaining([&] { (void)fingerprint(); }, "not a regular file"));
}

// The threads give the text that one loop over the sorted names gives, and the error of the first bad name.
void TestFingerprintParallelShards() {
  TempDir dir("fingerprint-parallel");
  const fs::path ckpt = dir.path / "ckpt";
  WriteCheckpoint(ckpt);
  const auto shard = [&](int i) {
    char name[32];
    std::snprintf(name, sizeof(name), "model-%05d.safetensors", i);
    return ckpt / name;
  };
  for (int i = 0; i < 21; ++i)
    std::ofstream(shard(i), std::ios::binary) << std::string(size_t(i) * 98765, char('a' + i));
  const auto serial = [&] {
    std::string text;
    const std::string base = ckpt.string() + "/";
    for (const char* name : {"config.json", "quantization_config.json", "model.safetensors.index.json"})
      text += std::string(name) + ":" + Dsv41FileSha256(base + name) + "\n";
    for (const auto& name : Dsv41SourceWeightNames(base)) text += name + ":" + Dsv41FileSha256(base + name) + "\n";
    crucible::Sha256 hash;
    hash.Update(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    return hash.HexDigest();
  };
  for (int round = 0; round < 8; ++round) CHECK(Dsv41CheckpointFingerprint(ckpt.string()) == serial());
  CHECK(Dsv41FileSha256All({}).empty());
  if (::geteuid() == 0) return;
  for (const int bad : {17, 9, 4}) fs::permissions(shard(bad), fs::perms::none);
  for (int round = 0; round < 32; ++round)
    CHECK(ThrowsContaining([&] { (void)Dsv41CheckpointFingerprint(ckpt.string()); }, "model-00004.safetensors"));
  // A missing file before a bad one: the caller gets the "-" and names it.
  const auto digests = Dsv41FileSha256All({shard(1).string(), (ckpt / "gone").string(), shard(4).string()});
  CHECK(digests[0] == Dsv41FileSha256(shard(1).string()) && digests[1] == "-");
}

// EXPERT-OVF-05: geometry is checked before the first allocation, and the arena size does not wrap to zero.
void TestGeometryAndSizeOverflow() {
  TempDir dir("geometry");
  WriteCheckpoint(dir.path / "ckpt");
  WriteSidecar(dir.path / "sidecar", MakeSidecar(dir.path / "ckpt", 1, 1, 128, 128, {1}));
  const auto rejects = [&](uint64_t cache, int layers, int experts, const char* text) {
    return ThrowsContaining([&] { Dsv41ExpertStore store(Settings(dir, cache), layers, experts, 128, 128); }, text);
  };
  CHECK(rejects(8192, -1, 1, "invalid settings or geometry"));
  CHECK(rejects(8192, 1, -1, "invalid settings or geometry"));
  CHECK(rejects(8192, 0, 1, "invalid settings or geometry"));
  CHECK(rejects(8192, 65536, 65536, "invalid settings or geometry"));
  CHECK(rejects(std::numeric_limits<uint64_t>::max(), 1, 1, "overflow"));
}

// CRU-H12: Touch(idx) must not leave a dangling LRU iterator on bad_alloc; partial miss commit or
// mid-pass failure must roll back misses and keep host/device tables synchronized; LoadVerified
// must honor O_DIRECT buffered fallback ahead of fatal with acquire/release ordering.
void TestCruH12LruUafPartialCommitAndDirectFallback() {
  // 1. Dangling LRU iterator UAF on std::bad_alloc inside Touch(idx) on a resident hit.
  {
    TempDir dir("cru-h12-touch-oom");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 2, 2, 128, 128, {1, 1, 1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 2, 2, 128, 128);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

    store.PrepareLayer(0, {0, 1}, stream);
    g_alloc_events = 0;
    g_count_allocs = true;
    store.PrepareLayer(0, {0, 1}, stream);
    g_count_allocs = false;
    const int hit_allocs = g_alloc_events;

    for (int k = 1; k <= hit_allocs + 2; ++k) {
      g_fail_alloc_countdown = k;
      try {
        store.PrepareLayer(0, {0, 1}, stream);
      } catch (const std::bad_alloc&) {
      }
      g_fail_alloc_countdown = 0;
      // Immediately re-touching and evicting layer 0 must not UAF a dangling LRU iterator.
      store.PrepareLayer(0, {0, 1}, stream);
      CheckResidentDescriptorPattern(store, data, 0, 0, 2);
      CheckResidentDescriptorPattern(store, data, 0, 1, 2);
      store.PrepareLayer(1, {0, 1}, stream);
      store.PrepareLayer(0, {0, 1}, stream);
    }
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }

  // 2. Partial commit / eviction rollback must keep host and device tables synchronized on bad_alloc,
  //    digest failure after eviction, and UploadDirtyTables HIP failure.
  {
    TempDir dir("cru-h12-partial-commit");
    WriteCheckpoint(dir.path / "ckpt");
    auto data = MakeSidecar(dir.path / "ckpt", 2, 2, 128, 128, {1, 1, 1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

    // 2a. Inject bad_alloc across every allocation in PrepareLayer(1, {0, 1}) while layer 0 is
    //     resident (forcing eviction + multi-miss commit).
    {
      Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 2, 2, 128, 128);
      store.PrepareLayer(0, {0, 1}, stream);
      g_alloc_events = 0;
      g_count_allocs = true;
      store.PrepareLayer(1, {0, 1}, stream);
      g_count_allocs = false;
      const int miss_allocs = g_alloc_events;

      for (int k = 1; k <= miss_allocs + 4; ++k) {
        store.PrepareLayer(0, {0, 1}, stream);
        bool threw = false;
        g_fail_alloc_countdown = k;
        try {
          store.PrepareLayer(1, {0, 1}, stream);
        } catch (const std::bad_alloc&) {
          threw = true;
        }
        g_fail_alloc_countdown = 0;
        if (threw) {
          // Neither layer 1 miss may remain half-committed in DeviceTable(1), and every non-null
          // device descriptor across both layers must still match valid resident bytes.
          CHECK(store.DeviceTable(1)[0].w1.tiles == nullptr);
          CHECK(store.DeviceTable(1)[1].w1.tiles == nullptr);
          for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < 2; ++e) CheckResidentDescriptorPattern(store, data, l, e, 2);
          }
        }
        store.PrepareLayer(1, {0, 1}, stream);
        CHECK(store.DeviceTable(1)[0].w1.tiles != nullptr);
        CHECK(store.DeviceTable(1)[1].w1.tiles != nullptr);
        CheckResidentDescriptorPattern(store, data, 1, 0, 2);
        CheckResidentDescriptorPattern(store, data, 1, 1, 2);
      }
    }

    // 2b. Digest failure after evicting layer 0 must clear stale layer 0 pointers in DeviceTable(0).
    {
      auto bad = data;
      const size_t flip = std::stoull(bad.rows[3][2]) + 1;
      bad.bin[flip] ^= 0x3cu;
      WriteSidecar(dir.path / "sidecar", bad);
      Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 2, 2, 128, 128);
      store.PrepareLayer(0, {0, 1}, stream);
      CHECK(store.DeviceTable(0)[0].w1.tiles != nullptr);
      CHECK(ThrowsContaining([&] { store.PrepareLayer(1, {0, 1}, stream); }, "record digest mismatch"));
      // Layer 0 was evicted to allocate layer 1's misses; DeviceTable(0) must not keep stale pointers.
      CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
      CHECK(store.DeviceTable(0)[1].w1.tiles == nullptr);
      CHECK(store.DeviceTable(1)[0].w1.tiles == nullptr);
      CHECK(store.DeviceTable(1)[1].w1.tiles == nullptr);
      WriteSidecar(dir.path / "sidecar", data);
    }

    // 2c. HIP failure on the 2nd dirty-table upload rolls back layer 1's newly committed misses
    //     and keeps host/device tables synchronized cleanly.
    {
      Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 2, 2, 128, 128);
      store.PrepareLayer(0, {0, 1}, stream);
      g_async_copies = 0;
      g_fail_async_call = 2;  // 1st copy uploads cleared layer 0; 2nd copy fails uploading layer 1.
      CHECK(ThrowsContaining([&] { store.PrepareLayer(1, {0, 1}, stream); }, "HIP error"));
      g_fail_async_call = 0;
      CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
      CHECK(store.DeviceTable(1)[0].w1.tiles == nullptr);
      CHECK(store.DeviceTable(1)[1].w1.tiles == nullptr);
      // Recover cleanly on the next call (verifying misses were rolled back and blocks freed).
      store.PrepareLayer(1, {0, 1}, stream);
      CHECK(store.DeviceTable(1)[0].w1.tiles != nullptr);
      CHECK(store.DeviceTable(1)[1].w1.tiles != nullptr);
      CheckResidentDescriptorPattern(store, data, 1, 0, 2);
      CheckResidentDescriptorPattern(store, data, 1, 1, 2);
    }
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }

  // 3. LoadVerified must prefer O_DIRECT buffered fallback when one worker sets retry_buffered
  //    concurrently with another worker reporting fatal on the direct pass.
  {
    TempDir dir("cru-h12-direct-fallback");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 2, 128, 128, {1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    g_integrated = false;
    Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 1, 2, 128, 128);
    g_integrated = true;

    std::atomic<int> direct_arrivals{0};
    std::atomic<int> buffered_reads{0};
    store.SetRawReadHookForTest(
        [&](bool direct, uint8_t* dst, size_t n, uint64_t off, std::string& err) -> Dsv41ExpertStore::RawRead {
          if (direct) {
            const int ticket = direct_arrivals.fetch_add(1, std::memory_order_acq_rel);
            while (direct_arrivals.load(std::memory_order_acquire) < 2) {
              std::this_thread::yield();
            }
            if (ticket == 0) return Dsv41ExpertStore::RawRead::kRetryBuffered;
            err = "simulated transient O_DIRECT failure";
            return Dsv41ExpertStore::RawRead::kFailed;
          }
          buffered_reads.fetch_add(1, std::memory_order_relaxed);
          std::memcpy(dst, data.bin.data() + off, n);
          return Dsv41ExpertStore::RawRead::kOk;
        },
        /*force_direct=*/true);

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
    store.PrepareLayer(0, {0, 1}, stream);
    CHECK(!store.IsDirectForTest());
    CHECK(buffered_reads.load(std::memory_order_acquire) == 2);
    CheckResidentDescriptorPattern(store, data, 0, 0, 2);
    CheckResidentDescriptorPattern(store, data, 0, 1, 2);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }

  // 4. R1-H2: Multi-worker LoadVerified must fail closed if a worker returns kRetryBuffered
  //    while direct_ is false, committing zero residents.
  {
    TempDir dir("cru-h12-r1-h2-unexpected-retry");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 2, 128, 128, {1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    g_integrated = false;
    Dsv41ExpertStore store(Settings(dir, 2ull * rec_len), 1, 2, 128, 128);
    g_integrated = true;

    store.SetRawReadHookForTest(
        [](bool, uint8_t*, size_t, uint64_t, std::string&) -> Dsv41ExpertStore::RawRead {
          return Dsv41ExpertStore::RawRead::kRetryBuffered;
        },
        /*force_direct=*/false);

    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);
    CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {0, 1}, stream); }, "unexpected buffered retry"));
    CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
    CHECK(store.DeviceTable(0)[1].w1.tiles == nullptr);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }

  // 5. R1-H3: PrepareLayer rollback under sustained host OOM when free_ is empty must free
  //    all non-adjacent miss blocks without allocating and still run UploadDirtyTablesCleanup.
  {
    TempDir dir("cru-h12-r1-h3-oom-rollback");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 2, 3, 128, 128, {1, 1, 1, 1, 1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    Dsv41ExpertStore store(Settings(dir, 3ull * rec_len), 2, 3, 128, 128);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

    // Fill the entire 3 * rec_len arena (free_ is empty), then touch (0, 1) so eviction picks
    // non-adjacent blocks (0, 0) at offset 0 and (0, 2) at offset 2 * rec_len.
    store.PrepareLayer(0, {0, 1, 2}, stream);
    store.PrepareLayer(0, {1}, stream);

    // Fail the 1st dirty-table async copy (layer 0, while DeviceTable(0)[0] and [2] still hold
    // stale pointers to evicted blocks) and engage sustained operator new failure so catch (...)
    // runs with zero heap allocation available.
    g_async_copies = 0;
    g_fail_async_call = 1;
    g_arm_oom_on_async_fail = true;
    bool threw = false;
    try {
      store.PrepareLayer(1, {0, 1}, stream);
    } catch (const std::exception&) {
      threw = true;
    }
    const int copies_after = g_async_copies;
    g_fail_all_allocs = false;
    g_arm_oom_on_async_fail = false;
    g_fail_async_call = 0;

    CHECK(threw);
    CHECK(copies_after >= 2);  // UploadDirtyTablesCleanup ran under sustained OOM.
    CHECK(store.DeviceTable(0)[0].w1.tiles == nullptr);
    CHECK(store.DeviceTable(0)[1].w1.tiles != nullptr);
    CHECK(store.DeviceTable(0)[2].w1.tiles == nullptr);
    CHECK(store.DeviceTable(1)[0].w1.tiles == nullptr);
    CHECK(store.DeviceTable(1)[1].w1.tiles == nullptr);
    CheckResidentDescriptorPattern(store, data, 0, 1, 3);

    // Both freed non-adjacent blocks must be reusable without evicting (0, 1).
    store.PrepareLayer(1, {0, 1}, stream);
    CHECK(store.DeviceTable(0)[1].w1.tiles != nullptr);
    CHECK(store.DeviceTable(1)[0].w1.tiles != nullptr);
    CHECK(store.DeviceTable(1)[1].w1.tiles != nullptr);
    CheckResidentDescriptorPattern(store, data, 0, 1, 3);
    CheckResidentDescriptorPattern(store, data, 1, 0, 3);
    CheckResidentDescriptorPattern(store, data, 1, 1, 3);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }

  // 6. R1-M1: std::bad_alloc during split AllocBlock must lose zero free space.
  {
    TempDir dir("cru-h12-r1-m1-split-alloc-oom");
    WriteCheckpoint(dir.path / "ckpt");
    const auto data = MakeSidecar(dir.path / "ckpt", 1, 3, 128, 128, {1, 1, 1});
    WriteSidecar(dir.path / "sidecar", data);
    const uint64_t rec_len = std::stoull(data.rows[0][3]);
    hipStream_t stream = nullptr;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
    const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

    int split_allocs = 0;
    {
      Dsv41ExpertStore probe(Settings(dir, 3ull * rec_len), 1, 3, 128, 128);
      probe.PrepareLayer(0, {0}, stream);
      g_alloc_events = 0;
      g_count_allocs = true;
      probe.PrepareLayer(0, {1}, stream);
      g_count_allocs = false;
      split_allocs = g_alloc_events;
    }

    bool saw_m1_oom_failure = false;
    for (int k = 1; k <= split_allocs + 4; ++k) {
      Dsv41ExpertStore store(Settings(dir, 3ull * rec_len), 1, 3, 128, 128);
      // (0, 0) occupies [0, rec_len); free_ holds [rec_len, 3 * rec_len).
      store.PrepareLayer(0, {0}, stream);
      g_fail_alloc_countdown = k;
      try {
        store.PrepareLayer(0, {1}, stream);
      } catch (const std::bad_alloc&) {
      }
      g_fail_alloc_countdown = 0;
      // Loading {1, 2} must fit in the remaining 2 * rec_len free space with ZERO eviction of (0, 0).
      store.PrepareLayer(0, {1, 2}, stream);
      if (store.DeviceTable(0)[0].w1.tiles == nullptr) {
        saw_m1_oom_failure = true;
      }
      CheckResidentDescriptorPattern(store, data, 0, 1, 3);
      CheckResidentDescriptorPattern(store, data, 0, 2, 3);
    }
    CHECK(!saw_m1_oom_failure);
    CHECK(hipStreamDestroy(stream) == hipSuccess);
  }
}

// An independent full-cache oracle. Production only needs the first eligible entry per layer.
void TestLeastStale() {
  TempDir dir("least-stale");
  WriteCheckpoint(dir.path / "ckpt");
  constexpr int layers = 4, width = 3, capacity = 6;
  const auto data = MakeSidecar(dir.path / "ckpt", layers, width, 128, 128, std::vector<int>(12, 1));
  WriteSidecar(dir.path / "sidecar", data);
  const auto settings = Settings(dir, capacity * std::stoull(data.rows[0][3]));
  const int before = g_arena_registrations;
  Dsv41ExpertStore store(settings, layers, width, 128, 128);
  rlimit budget{};
  CHECK(::getrlimit(RLIMIT_MEMLOCK, &budget) == 0);
  if (budget.rlim_cur >= (2u << 20)) CHECK(g_arena_registrations == before + 1);
  std::vector<int> age(layers * width, -1);
  int pass = 0, previous = -1, count = 0, order = 0;
  unsigned seed = 737;
  for (int step = 0; step < 160; ++step) {
    seed = seed * 1664525u + 1013904223u;
    const int layer = (seed >> 24) % layers;
    if (layer <= previous) ++pass;
    previous = layer;
    const int first = (seed >> 12) % width;
    std::vector<int> ids{first, first, (seed & 1) ? (first + 1) % width : first};
    store.PrepareLayer(layer, ids, nullptr);
    ids.erase(ids.begin());
    if (ids[0] == ids[1]) ids.pop_back();
    const int now = pass * layers + layer;
    for (int id : ids) {
      int& stamp = age[layer * width + id];
      if (stamp < 0 && count == capacity) {
        int victim = -1;
        auto key = [&](int i) {
          const int then = age[i] / 1024;
          const int distance = (i / width - layer + layers) % layers;
          return std::tuple{then / layers < pass, (now - then) / layers, distance, -age[i]};
        };
        for (int i = 0; i < layers * width; ++i) {
          if (age[i] < 0) continue;
          if (i / width == layer && std::find(ids.begin(), ids.end(), i % width) != ids.end()) continue;
          if (victim == -1 || key(i) > key(victim)) victim = i;
        }
        CHECK(victim >= 0);
        age.at(victim) = -1;
        --count;
      }
      if (stamp < 0) ++count;
      stamp = now * 1024 + order++;
    }
    for (int i = 0; i < layers * width; ++i) {
      const bool resident = store.DeviceTable(i / width)[i % width].w1.tiles != nullptr;
      CHECK(resident == (age[i] >= 0));
      if (resident != (age[i] >= 0)) return;
    }
  }
}

void TestNullAliasDiagnostic() {
  std::FILE* log = std::tmpfile();
  CHECK(log != nullptr);
  std::fflush(stderr);
  const int saved = ::dup(STDERR_FILENO);
  CHECK(::dup2(::fileno(log), STDERR_FILENO) == STDERR_FILENO);
  const int before = g_arena_registrations;
  g_missing_alias = true;
  crucible::uma::RegisteredArena arena;
  CHECK(!arena.Allocate(4096));
  g_missing_alias = false;
  CHECK(!g_registered_arena && !arena.Data() && !arena.Device());
  std::fflush(stderr);
  CHECK(::dup2(saved, STDERR_FILENO) == STDERR_FILENO);
  ::close(saved);
  std::rewind(log);
  std::string line(1024, 0);
  line.resize(std::fread(line.data(), 1, line.size(), log));
  std::fclose(log);
  if (g_arena_registrations != before) CHECK(line.find("null device pointer") != std::string::npos);
}

int main() {
  TestNullAliasDiagnostic();
  TestLeastStale();
  CHECK(g_registered_arena == nullptr);
  TestFingerprintReadErrors();
  TestFingerprintParallelShards();
  TestGeometryAndSizeOverflow();
  TestPinnedHostBufFallbackConsumesHipError();
  TestStandaloneHeaderAndBasicMetadata();
  TestManifestValidationRejectsBadSidecars();
  TestEvictionCompactionAndRollback();
  TestPayloadDigestVerification();
  TestDeviceTableClearingAndFallbackArena();
  TestWorkerPoolDigestFailure();
  TestStagedPairVerification();
  TestLayerWorkingSetAdmission();
  TestCruH12LruUafPartialCommitAndDirectFallback();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d expert_store test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_expert_store_test: all checks passed\n");
  return 0;
}
