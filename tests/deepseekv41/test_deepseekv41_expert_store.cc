// Host-only unit tests for Dsv41ExpertStore (engine/model/deepseekv41/expert_store.h).
// Covers standalone header compilation, manifest validation, eviction, compaction, and
// exception-safe rollback when a HIP copy fails mid-compaction.
#include "../../engine/model/deepseekv41/expert_store.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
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

}  // namespace

const char* hipGetErrorString(hipError_t error) { return error == hipSuccess ? "hipSuccess" : "hipError"; }

hipError_t hipMalloc(void** ptr, size_t bytes) {
  *ptr = std::malloc(bytes ? bytes : 1);
  return *ptr ? hipSuccess : 1;
}

hipError_t hipFree(void* ptr) {
  std::free(ptr);
  return hipSuccess;
}

hipError_t hipHostRegister(void*, size_t, unsigned int) { return hipSuccess; }
hipError_t hipHostUnregister(void*) { return hipSuccess; }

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

struct SidecarData {
  std::string header;
  std::vector<std::vector<std::string>> rows;
  uint64_t bin_bytes = 0;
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
  d.header = "# format=crucible-dsv41-expert-sidecar\n# version=2\n# layers=" + std::to_string(layers) +
             "\n# experts=" + std::to_string(experts) + "\n# hidden=" + std::to_string(hidden) +
             "\n# inter=" + std::to_string(inter) +
             "\n# checkpoint_fingerprint=" + Dsv41CheckpointFingerprint(ckpt.string()) + "\n" +
             "layer\texpert\toffset\tlength\t"
             "w1_k\tw1_tiles_off\tw1_tiles_bytes\tw1_in_off\tw1_in_bytes\tw1_out_off\tw1_out_bytes\t"
             "w2_k\tw2_tiles_off\tw2_tiles_bytes\tw2_in_off\tw2_in_bytes\tw2_out_off\tw2_out_bytes\t"
             "w3_k\tw3_tiles_off\tw3_tiles_bytes\tw3_in_off\tw3_in_bytes\tw3_out_off\tw3_out_bytes\n";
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
      d.rows.push_back(std::move(row));
      offset += rec.length;
    }
  }
  d.bin_bytes = offset;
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
    std::vector<char> zeros(static_cast<size_t>(d.bin_bytes), 0);
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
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

void TestEvictionCompactionAndRollback() {
  TempDir dir("compact");
  WriteCheckpoint(dir.path / "ckpt");
  // Experts 0..3 and 5 are 8 KiB records; expert 4 is 16 KiB. Cache = 40 KiB.
  const auto data = MakeSidecar(dir.path / "ckpt", 1, 6, 128, 128, {1, 1, 1, 1, 2, 1});
  WriteSidecar(dir.path / "sidecar", data);
  const auto settings = Settings(dir, 40960);
  hipStream_t stream = nullptr;
  CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) == hipSuccess);
  const crucible::FatalScope fatal_scope(crucible::FatalMode::kThrow);

  {
    Dsv41ExpertStore store(settings, 1, 6, 128, 128);
    store.PrepareLayer(0, {0, 1, 2, 3}, stream);
    // Free tail is one 8 KiB block. Requesting 16 KiB evicts expert 2, then compacts the
    // surviving protected entries 0, 1, 3 to make one 16 KiB tail block for expert 4.
    store.PrepareLayer(0, {0, 1, 3, 4}, stream);
    store.PrepareLayer(0, {0, 1, 3, 4}, stream);
    CHECK(store.DeviceTable() != nullptr);
  }

  {
    Dsv41ExpertStore store(settings, 1, 6, 128, 128);
    store.PrepareLayer(0, {0, 1, 2, 3}, stream);
    // Expert 5 claims the tail first, then expert 4 needs 16 KiB: eviction frees only an 8 KiB
    // hole and compaction must move expert 3. Fail the H2D copy mid-compaction.
    g_memcpy_calls = 0;
    g_fail_memcpy_call = 2;
    CHECK(ThrowsContaining([&] { store.PrepareLayer(0, {0, 1, 3, 5, 4}, stream); }, "HIP error"));
    g_fail_memcpy_call = 0;
    // The store must remain usable: existing residents still hit, and new allocations rebuild
    // from a consistent free map instead of double-freeing the aborted miss.
    store.PrepareLayer(0, {0, 1, 3}, stream);
    store.PrepareLayer(0, {4}, stream);
    store.PrepareLayer(0, {0, 1, 3, 4}, stream);
  }

  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

}  // namespace

int main() {
  TestStandaloneHeaderAndBasicMetadata();
  TestManifestValidationRejectsBadSidecars();
  TestEvictionCompactionAndRollback();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d expert_store test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_expert_store_test: all checks passed\n");
  return 0;
}
