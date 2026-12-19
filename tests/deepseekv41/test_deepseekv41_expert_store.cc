// Host-only unit tests for Dsv41ExpertStore (engine/model/deepseekv41/expert_store.h).
// Covers standalone header compilation, manifest validation, payload digests, cache-sized
// routing passes, eviction, compaction, and exception-safe rollback when a HIP copy fails
// mid-compaction.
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
bool g_fail_host_malloc = false;
bool g_integrated = true;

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

hipError_t hipHostMalloc(void** ptr, size_t bytes, unsigned int) {
  if (g_fail_host_malloc) return 1;
  void* p = nullptr;
  if (posix_memalign(&p, 4096, bytes ? bytes : 1) != 0) return 1;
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
  *ptr = host_ptr;
  return hipSuccess;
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

std::string Sha256ZerosHex(uint64_t bytes) {
  crucible::Sha256 hash;
  std::vector<uint8_t> chunk(static_cast<size_t>(std::min<uint64_t>(bytes, 65536)), 0);
  while (bytes > 0) {
    const size_t take = static_cast<size_t>(std::min<uint64_t>(bytes, chunk.size()));
    hash.Update(chunk.data(), take);
    bytes -= take;
  }
  return hash.HexDigest();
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
      row.push_back(Sha256ZerosHex(rec.length));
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
  }

  g_fail_host_malloc = true;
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
  g_fail_host_malloc = false;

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
  CHECK(hipStreamDestroy(stream) == hipSuccess);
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
  store.PrepareLayer(0, {0, 1, 2, 3, 4, 5}, stream);
  CHECK(hipStreamDestroy(stream) == hipSuccess);
}

}  // namespace

int main() {
  TestStandaloneHeaderAndBasicMetadata();
  TestManifestValidationRejectsBadSidecars();
  TestEvictionCompactionAndRollback();
  TestPayloadDigestVerification();
  TestDeviceTableClearingAndFallbackArena();
  TestLayerWorkingSetAdmission();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d expert_store test(s) failed\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_expert_store_test: all checks passed\n");
  return 0;
}
