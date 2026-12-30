// Pure-host C++20 unit tests for DeepSeek-V4.1 math operators (Sinkhorn HC, adjacent RoPE, candidate blocks),
// Engram PCG64 multipliers / prime bucket layout / SSD pread table, and EXL3 mul1 K=1..8 bit-exact decoding.
#include "../../engine/exl3/host_exl3.h"
#include "../../engine/model/deepseekv41/cpu_ref.h"
#include "../../engine/model/deepseekv41/engram_reader.h"
#include "../../engine/model/deepseekv41/engram_prefetch.h"
#include "../../engine/model/deepseekv41/pack_reader.h"
#include "gfx11_dot_reference.h"
#include "synthetic_ckpt.h"

#include <sys/stat.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <random>
#include <string>
#include <thread>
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

// Bit-by-bit reference EXL3 trellis state reader (matching tests/lane_window_test.cpp & exllamav3).
static uint32_t RefExl3State(const std::vector<uint32_t>& words, int k, int pos) {
  if (crucible::IsHalfK(k)) {
    const int ka = k / 10;
    const int bpb = 16 * ka + 8;
    int s = (pos >> 4) * bpb;
    for (int j = 0; j <= (pos & 15); ++j) s += ka + ((0xAAAAu >> j) & 1u);
    const int total_bits = static_cast<int>(words.size()) * 32;
    int start = (s - 16) % total_bits;
    if (start < 0) start += total_bits;
    const int wi = start >> 5;
    const int o = start & 31;
    const uint64_t v = (static_cast<uint64_t>(words[static_cast<size_t>(wi)]) << 32) |
                       words[static_cast<size_t>((wi + 1) % words.size())];
    return static_cast<uint32_t>((v >> (48 - o)) & 0xFFFFu);
  }
  const int bits = 256 * k;
  uint32_t st = 0;
  for (int m = 0; m < 16; ++m) {
    const int x = (((pos + 1) * k - 16 + m) % bits + bits) % bits;
    st = (st << 1) | ((words[static_cast<size_t>(x / 32)] >> (31 - (x % 32))) & 1u);
  }
  return st;
}

static void CheckExl3WidthBitExact(int k, std::mt19937& rng) {
  constexpr int I = 128;
  constexpr int O = 128;
  const int A = I / 16;
  const int B = O / 16;
  const int T = crucible::TileDwords(k);
  const size_t total_dwords = static_cast<size_t>(A) * static_cast<size_t>(B) * static_cast<size_t>(T);

  // Build row-major [A, B, T] safetensors bytes.
  std::vector<uint32_t> row_major(total_dwords);
  for (uint32_t& w : row_major) w = rng();
  std::vector<uint32_t> crucible_tiles(total_dwords);
  crucible::exl3_host::RepackTrellisToCrucible(reinterpret_cast<const uint8_t*>(row_major.data()), I, O, k,
                                               crucible_tiles.data());

  std::vector<uint16_t> suh(I), svh(O);
  std::vector<float> x(I);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int i = 0; i < I; ++i) {
    suh[static_cast<size_t>(i)] = crucible::exl3_host::F32ToHalfBits(0.5f + 0.5f * dist(rng));
    svh[static_cast<size_t>(i)] = crucible::exl3_host::F32ToHalfBits(0.5f + 0.5f * dist(rng));
    x[static_cast<size_t>(i)] = dist(rng);
  }

  std::vector<float> got(O, 0.0f);
  crucible::exl3_host::HostMul1MatVec(crucible_tiles.data(), suh.data(), svh.data(), nullptr, x.data(), I, O, k,
                                      got.data(), /*match_device_f16_rounding=*/true);

  // Reference matvec using bit-by-bit RefExl3State + explicit TilePos.
  std::vector<float> xh(I);
  for (int i = 0; i < I; ++i) {
    xh[static_cast<size_t>(i)] = crucible::exl3_host::RoundF32ToHalf(
        crucible::exl3_host::RoundF32ToHalf(x[static_cast<size_t>(i)]) *
        crucible::exl3_host::HalfBitsToF32(suh[static_cast<size_t>(i)]));
  }
  crucible::exl3_host::HostWht128Norm(xh.data());
  for (int i = 0; i < I; ++i) xh[static_cast<size_t>(i)] = crucible::exl3_host::RoundF32ToHalf(xh[static_cast<size_t>(i)]);

  std::vector<float> partial(O, 0.0f);
  for (int b = 0; b < B; ++b) {
    float col_acc[16] = {};
    for (int a = 0; a < A; ++a) {
      const size_t src_tile = static_cast<size_t>(a) * static_cast<size_t>(B) + static_cast<size_t>(b);
      std::vector<uint32_t> tw(row_major.begin() + static_cast<ptrdiff_t>(src_tile * static_cast<size_t>(T)),
                               row_major.begin() + static_cast<ptrdiff_t>((src_tile + 1) * static_cast<size_t>(T)));
      for (int lane = 0; lane < 32; ++lane) {
        for (int e = 0; e < 4; ++e) {
          const int r0 = 2 * (lane & 3);
          const int c0 = lane >> 2;
          const int rows[4] = {r0, r0 + 1, r0 + 8, r0 + 9};
          const float xv = xh[static_cast<size_t>(a * 16 + rows[e])];
          const uint32_t s_lo = RefExl3State(tw, k, 8 * lane + e);
          const uint32_t s_hi = RefExl3State(tw, k, 8 * lane + e + 4);
          col_acc[c0] += crucible::exl3_host::DecodeMul1State(s_lo) * xv;
          col_acc[c0 + 8] += crucible::exl3_host::DecodeMul1State(s_hi) * xv;
        }
      }
    }
    for (int c = 0; c < 16; ++c) partial[static_cast<size_t>(b * 16 + c)] = col_acc[c];
  }
  crucible::exl3_host::HostWht128Norm(partial.data());
  int bit_diffs = 0;
  for (int i = 0; i < O; ++i) {
    const float want = partial[static_cast<size_t>(i)] * crucible::exl3_host::HalfBitsToF32(svh[static_cast<size_t>(i)]);
    uint32_t b_got = 0, b_want = 0;
    std::memcpy(&b_got, &got[static_cast<size_t>(i)], 4);
    std::memcpy(&b_want, &want, 4);
    if (b_got != b_want) ++bit_diffs;
  }
  CHECK(bit_diffs == 0);
}

struct HostBuffer {
  bool pinned = false;
  std::vector<float> data;
  uint8_t* ptr = nullptr;
  void Resize(size_t bytes) {
    data.resize(bytes / sizeof(float));
    ptr = reinterpret_cast<uint8_t*>(data.data());
  }
};

// A pass can fail or end early. The next producer must never reuse storage
// until all outstanding reads from that generation have finished.
static void CheckPrefetch(const EngramSsdTable& table) {
  constexpr int cols = 12, width = 32, fail_rows = 257;
  struct TestBuffer : HostBuffer {
    void Resize(size_t bytes) {
      if (bytes == fail_rows * cols * width * sizeof(float)) {
        ptr = nullptr;  // The pinned buffer releases the previous allocation before it grows.
        throw std::bad_alloc();
      }
      HostBuffer::Resize(bytes);
    }
  };
  EngramPrefetchPool<TestBuffer> pool;
  pool.Start(&table, 1, cols, width);
  // The hint must not turn an out-of-range row into an unchecked file offset.
  CHECK(!table.AdviseRow(0, -1));
  CHECK(!table.AdviseRow(0, 1024));
  CHECK(!table.AdviseRow(1, 0));
  CHECK(!table.AdviseRow(-1, 0));
  for (int rows : {127, 128, 129, 2048, 4096}) {
    std::vector<int64_t> ids(rows * cols, 42);
    for (size_t i = 0; i < ids.size(); i += 5) ids[i] = 0;
    pool.EnqueuePass(ids, rows);
    const float* dst = pool.WaitSlot(0);
    for (size_t i = 0; i < ids.size(); ++i) CHECK(dst[i * width] == (ids[i] ? 8.0f : 1.0f));
  }
  pool.EnqueuePass(std::vector<int64_t>(cols, 42), 1);
  CHECK(pool.WaitSlot(0)[0] == 8.0f);
  bool resize_failed = false, stale_slot_rejected = false;
  try {
    pool.EnqueuePass(std::vector<int64_t>(fail_rows * cols, 0), fail_rows);
  } catch (const std::bad_alloc&) {
    resize_failed = true;
  }
  CHECK(resize_failed);
  try {
    (void)pool.WaitSlot(0);
  } catch (const std::out_of_range&) {
    stale_slot_rejected = true;
  }
  CHECK(stale_slot_rejected);
  // A new pass must succeed without a restart.
  pool.EnqueuePass(std::vector<int64_t>(cols, 0), 1);
  CHECK(pool.WaitSlot(0)[0] == 1.0f);

  // Publish a short pass as workers return to the generation wait. A missed wake blocks the next drain.
  for (int pass = 0; pass < 2048; ++pass) {
    const int64_t id = (pass & 1) ? 42 : 0;
    pool.EnqueuePass(std::vector<int64_t>(cols, id), 1);
    pool.DrainAll();
    CHECK(pool.WaitSlot(0)[0] == (id == 42 ? 8.0f : 1.0f));
  }

  std::mt19937 rng(41787);
  for (int pass = 0; pass < 256; ++pass) {
    if (pass % 31 == 0) pool.Start(&table, 1, cols, width);
    const int rows = (pass % 17 == 0) ? 256 : 1 + int(rng() % 6);
    std::vector<int64_t> hashes(rows * cols);
    for (auto& id : hashes) id = rng() % 3 ? 42 : 0;
    const bool bad = pass % 13 == 1;
    if (bad) hashes[rng() % hashes.size()] = 1024;
    pool.EnqueuePass(hashes, rows);
    if (pass % 7 == 2) continue;
    bool failed = false;
    try {
      const float* result = pool.WaitSlot(0);
      for (size_t i = 0; i < hashes.size(); ++i) {
        CHECK(result[i * width] == (hashes[i] == 42 ? 8.0f : 1.0f));
      }
    } catch (const std::out_of_range&) {
      failed = true;
    }
    CHECK(failed == bad);
  }
  pool.DrainAll();
  pool.Stop();
  CHECK(!pool.Active());
}

static void WriteSyntheticEngramFile(const fs::path& path, int64_t rows, int dim, const std::vector<uint8_t>& wbytes,
                                     const std::vector<uint8_t>& sbytes) {
  const uint64_t w_sz = wbytes.size();
  const uint64_t s_sz = sbytes.size();
  const std::string hdr =
      "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" + std::to_string(rows) + "," +
      std::to_string(dim) + "],\"data_offsets\":[0," + std::to_string(w_sz) +
      "]},\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[" + std::to_string(rows) + "," +
      std::to_string(dim / 32) + "],\"data_offsets\":[" + std::to_string(w_sz) + "," + std::to_string(w_sz + s_sz) +
      "]}}";
  const uint64_t hlen = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hlen));
  out.write(reinterpret_cast<const char*>(wbytes.data()), static_cast<std::streamsize>(wbytes.size()));
  out.write(reinterpret_cast<const char*>(sbytes.data()), static_cast<std::streamsize>(sbytes.size()));
}

// Fault injection: a hit must not read either tensor. A short scale read must
// not publish the weights. Each successful Open binds a new, immutable table.
static void CheckCachedRowBinding() {
  constexpr int width = 256, rows = 2;
  const fs::path path = fs::temp_directory_path() / ("crucible_eng_bind_" + std::to_string(::getpid()));
  DeepseekV41Config cfg;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {rows};
  std::vector<uint8_t> weights(rows * width), scales(rows * 8);
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint8_t>(i);
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(120 + i);
  WriteSyntheticEngramFile(path, rows, width, weights, scales);
  EngramSsdTable original;
  original.Open(path.string(), cfg);
  std::array<float, width> cold{}, warm{};
  original.LookupSingleRow(0, 1, cold.data());
  EngramSsdTable moved(std::move(original));
  CHECK(!original.IsOpen());
  fs::resize_file(path, moved.Layers()[0].scale_file_offset + 4);
  bool served = true;
  try {
    moved.LookupSingleRow(0, 1, warm.data());
  } catch (const std::runtime_error&) {
    served = false;
  }
  CHECK(served && std::memcmp(cold.data(), warm.data(), sizeof(cold)) == 0);
  CHECK(moved.Stats().hits == 1 && moved.Stats().pread_calls == 2 && moved.Stats().pread_bytes == 264);
  for (int retry = 0; retry < 2; ++retry) {
    bool failed = false;
    try {
      moved.LookupSingleRow(0, 0, warm.data());
    } catch (const std::runtime_error&) {
      failed = true;
    }
    CHECK(failed);
  }

  CHECK(moved.Stats().hits == 1 && moved.Stats().pread_calls == 8 && moved.Stats().pread_bytes == 264 + 2 * 260);
  fs::remove(path);
  std::fill(weights.begin(), weights.end(), 0x38u);
  WriteSyntheticEngramFile(path, rows, width, weights, scales);
  original.Open(path.string(), cfg);
  original.LookupSingleRow(0, 1, warm.data());
  CHECK(warm[0] == 2.0f);
  original = std::move(moved);
  CHECK(!moved.IsOpen() && original.Stats().hits == 1);
  original.Open(path.string(), cfg);
  original.LookupSingleRow(0, 1, warm.data());
  CHECK(warm[0] == 2.0f && original.Stats().hits == 0 && original.Stats().pread_bytes == 264);
  original.Close();
  CHECK(original.Stats().cache_bytes == 0);
  fs::remove(path);
}

static void CheckCachedPasses() {
  constexpr int layers = 2, width = 256, cols = 24, rows = 128, count = rows * cols;
  const fs::path path = fs::temp_directory_path() / ("crucible_eng_pass_" + std::to_string(::getpid()));
  DeepseekV41Config cfg;
  cfg.engram_layer_ids = {1, 14};
  cfg.engram_num_embeddings = {count, count};
  std::vector<test_util::RawTensor> tensors;
  for (int layer : cfg.engram_layer_ids) {
    const auto base = "layers." + std::to_string(layer) + ".engram.embed.";
    std::vector<uint8_t> weights(count * width), scales(count * 8);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint8_t>(i + i / width + layer);
    for (size_t i = 0; i < scales.size(); ++i) scales[i] = static_cast<uint8_t>(120 + (i + layer) % 16);
    tensors.push_back({base + "weight", "F8_E4M3", {count, width}, std::move(weights)});
    tensors.push_back({base + "scale", "F8_E8M0", {count, 8}, std::move(scales)});
  }
  test_util::WriteSafetensorsFile(path, tensors);
  EngramSsdTable table;
  table.Open(path.string(), cfg);
  CHECK(table.Stats().cache_bytes > 0 && table.Stats().cache_bytes <= (256u << 20));
  CHECK(table.Stats().pread_calls == 0 && table.Stats().pread_bytes == 0);
  EngramPrefetchPool<HostBuffer> pool;
  pool.Start(&table, layers, cols, width);
  auto pass = [&](int n) {
    std::vector<int64_t> ids(n * cols * layers);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = i / (cols * layers) * cols + i % cols;
    pool.EnqueuePass(std::move(ids), n);
    pool.DrainAll();
  };
  pass(6);  // DSpark verify. No hints, even on a cold miss.
  CHECK(table.Stats().advice_calls == 0 && table.Stats().hits == 0);
  CHECK(table.Stats().pread_calls + table.Stats().fixed_calls == 6 * cols * layers * 2);
  pass(rows);
  const auto cold = table.Stats();
  CHECK(cold.hits == 6 * cols * layers);
  CHECK(cold.pread_calls + cold.fixed_calls == count * layers * 2);
  CHECK(cold.pread_bytes + cold.fixed_bytes == count * layers * 264);
  if (cold.fixed_calls && !cold.pread_calls) CHECK(cold.advice_calls == 0);
  std::array<std::vector<float>, layers> reference;
  for (int l = 0; l < layers; ++l) {
    const float* src = pool.WaitSlot(l);
    reference[l].assign(src, src + count * width);
  }
  CHECK(reference[0][0] != reference[1][0]);
  pass(rows);
  const auto warm = table.Stats();
  CHECK(warm.hits - cold.hits == count * layers);
  CHECK(warm.pread_calls == cold.pread_calls && warm.pread_bytes == cold.pread_bytes);
  CHECK(warm.fixed_calls == cold.fixed_calls && warm.fixed_bytes == cold.fixed_bytes);
  CHECK(warm.advice_calls == cold.advice_calls);
  for (int l = 0; l < layers; ++l) {
    CHECK(std::memcmp(reference[l].data(), pool.WaitSlot(l), count * width * sizeof(float)) == 0);
  }
  pool.Stop();
  fs::remove(path);
}

static int CountOpenFds() {
  return static_cast<int>(std::distance(fs::directory_iterator("/proc/self/fd"), fs::directory_iterator{}));
}

static void CheckSplitRows() {
  using test_util::RawTensor;
  using test_util::WriteSafetensorsFile;
  const auto dir = fs::temp_directory_path() / ("crucible_eng_split_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string a = "engram-00001-of-00002.safetensors", b = "ngram_embedding-00002-of-00002.safetensors";
  const RawTensor w1{"layers.1.engram.embed.weight", "F8_E4M3", {2, 256}, std::vector<uint8_t>(512, 0x38)};
  const RawTensor w14{"layers.14.engram.embed.weight", "F8_E4M3", {2, 256}, std::vector<uint8_t>(512, 0xc0)};
  const RawTensor s1{"layers.1.engram.embed.scale", "F8_E8M0", {2, 8}, std::vector<uint8_t>(16, 128)};
  const RawTensor s14{"layers.14.engram.embed.scale", "F8_E8M0", {2, 8}, std::vector<uint8_t>(16, 125)};
  WriteSafetensorsFile(dir / a, {w1, s14});
  WriteSafetensorsFile(dir / b, {s1, w14});
  const auto index = [&](bool complete) {
    std::ofstream out(dir / "model.safetensors.index.json");
    out << "{\"weight_map\":{\"" << w1.name << "\":\"" << a << "\",\"" << w14.name << "\":\"" << b
        << "\",\"" << s1.name << "\":\"" << b << "\"";
    if (complete) out << ",\"" << s14.name << "\":\"" << a << "\"";
    out << "}}";
  };
  index(true);
  DeepseekV41Config cfg;
  cfg.engram_num_embeddings = {2, 2};
  const int before = CountOpenFds();
  st::Checkpoint ck(dir.string());
  EngramSsdTable table;
  table.Open(ck, cfg);
  CHECK(ck.MappedShardCount() == 0 && CountOpenFds() == before + 2);
  CHECK(table.Stats().cache_bytes > 0 && table.Stats().cache_bytes <= (256u << 20));
  CHECK(table.AdviseRow(0, 1) && table.AdviseRow(1, 1) && table.Stats().advice_calls == 4);
  std::array<float, 256> row{};
  for (int pass = 0; pass < 2; ++pass) {
    table.LookupSingleRow(0, 1, row.data());
    CHECK(row.front() == 2.0f && row.back() == 2.0f);
    table.LookupSingleRow(1, 1, row.data());
    CHECK(row.front() == -0.5f && row.back() == -0.5f);
  }
  CHECK(table.Stats().hits == 2 && table.Stats().pread_calls == 4 && table.Stats().pread_bytes == 528);
  EngramSsdTable moved(std::move(table));
  CHECK(!table.IsOpen() && moved.IsOpen());
  fs::resize_file(dir / b, moved.Layers()[0].scale_file_offset + 4);
  bool short_scale = false;
  try {
    moved.LookupSingleRow(0, 0, row.data());
  } catch (const std::runtime_error&) {
    short_scale = true;
  }
  CHECK(short_scale);
  moved.Close();
  CHECK(CountOpenFds() == before);
  const auto rejects = [&] {
    st::Checkpoint bad(dir.string());
    bool failed = false;
    try {
      table.Open(bad, cfg);
    } catch (const std::runtime_error&) {
      failed = true;
    }
    CHECK(failed && !table.IsOpen() && CountOpenFds() == before && bad.MappedShardCount() == 0);
  };
  rejects();  // Truncated second shard.
  WriteSafetensorsFile(dir / b, {s1, w14, s1});
  rejects();  // Duplicate tensor.
  WriteSafetensorsFile(dir / b, {s14, w14});
  rejects();  // Wrong shard for s1.
  WriteSafetensorsFile(dir / b, {s1, w14});
  WriteSafetensorsFile(dir / "ngram_embedding.safetensors", {w1, s1, w14, s14});
  index(false);
  rejects();  // A partial index must not fall back to a stale 1017 file.
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{}})";
  st::Checkpoint legacy(dir.string());
  table.Open(legacy, cfg);
  CHECK(CountOpenFds() == before + 1 && legacy.MappedShardCount() == 0);
  table.LookupSingleRow(1, 0, row.data());
  CHECK(row.front() == -0.5f);
  table.Close();
  // A separate manifest must override a stale monolithic file, but never a partial main index.
  const std::string f1 = "model-00047-of-00048.safetensors", f14 = "model-00048-of-00048.safetensors";
  WriteSafetensorsFile(dir / f1, {w1, s1});
  WriteSafetensorsFile(dir / f14, {w14, s14});
  auto external = [&](const std::string& file, bool complete = true) {
    std::ofstream out(dir / "external_engram.json");
    out << R"({"source":"DeepSeek-V4.1-Flash-1214","weight_map":{)"
        << '"' << w1.name << "\":\"" << file << "\",\"" << s1.name << "\":\"" << f1 << "\",\""
        << w14.name << "\":\"" << f14 << '"';
    if (complete) out << ",\"" << s14.name << "\":\"" << f14 << '"';
    out << "}}";
  };
  external(f1);
  table.Open(legacy, cfg);
  CHECK(CountOpenFds() == before + 2 && legacy.MappedShardCount() == 0);
  table.LookupSingleRow(0, 1, row.data());
  CHECK(row.front() == 2.0f);
  table.LookupSingleRow(1, 0, row.data());
  CHECK(row.back() == -0.5f);
  table.Close();
  // Mia's One-DGX-Spark pack keeps the external shards under external_engram/.
  fs::create_directories(dir / "external_engram");
  fs::rename(dir / f1, dir / "external_engram" / f1);
  fs::rename(dir / f14, dir / "external_engram" / f14);
  table.Open(legacy, cfg);
  CHECK(CountOpenFds() == before + 2 && legacy.MappedShardCount() == 0);
  table.LookupSingleRow(0, 1, row.data());
  CHECK(row.front() == 2.0f);
  table.LookupSingleRow(1, 0, row.data());
  CHECK(row.back() == -0.5f);
  table.Close();
  fs::rename(dir / "external_engram" / f1, dir / f1);
  fs::rename(dir / "external_engram" / f14, dir / f14);
  fs::remove(dir / "external_engram");
  index(false);
  rejects();
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{}})";
  external(f1, false);
  rejects();
  fs::create_symlink(f1, dir / "linked.safetensors");
  for (const auto& file : {"../" + dir.filename().string() + "/" + f1, (dir / f1).string(),
                           std::string("linked.safetensors"), std::string("..\\outside.safetensors")}) {
    external(file);
    rejects();
  }
  std::ofstream(dir / "external_engram.json") << R"({"weight_map":{},"weight_map":{}})";
  rejects();
  index(true);
  table.Open(ck, cfg);
  CHECK(CountOpenFds() == before + 2);
  table.Close();
  fs::remove_all(dir);
}

// Force eight writers into one set. A hit must never mix old and new bytes.
static void CheckCacheConflicts() {
  using Cache = engram_detail::RawRowCache;
  auto cache = std::make_unique_for_overwrite<Cache>();
  Cache::Row raw{};
  constexpr int64_t stride = Cache::kSets;
  for (int i = 0; i < 5; ++i) cache->Insert(0, i * stride, raw);
  CHECK(!cache->Find(0, 0, &raw));
  for (int i = 1; i < 5; ++i) CHECK(cache->Find(0, i * stride, &raw));
  CHECK(!cache->Find(0, (1LL << 32) * stride + stride, &raw));
  std::atomic<bool> mixed{false};
  std::vector<std::jthread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&, i] {
      Cache::Row payload, result;
      std::memset(&payload, i + 1, sizeof(payload));
      const int64_t key = (i + 8) * stride;
      for (int n = 0; n < 4096; ++n) {
        cache->Insert(0, key, payload);
        if (cache->Find(0, key, &result) && std::memcmp(&payload, &result, sizeof(result)) != 0) mixed = true;
      }
    });
  }
  threads.clear();
  CHECK(!mixed.load());
}

// Non-Flash wide geometries (> 256 cols) must bypass the fixed-width row cache even when a cache is active.
static void CheckWideGeometryBypassCache() {
  constexpr int width = 512, scale_cols = width / 32, rows = 3;
  const fs::path path = fs::temp_directory_path() / ("crucible_eng_wide_" + std::to_string(::getpid()));
  DeepseekV41Config cfg;
  cfg.geom.engram_head_dim = width;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {rows};

  // Fill every element of row 1 with distinct verifiable values across both halves [0..255] and [256..511].
  std::vector<uint8_t> weights(rows * width, 0x38u);  // 1.0 in E4M3FN
  std::vector<uint8_t> scales(rows * scale_cols, 127u);  // 2^0 = 1.0 in UE8M0
  for (int j = 0; j < width; ++j) {
    weights[width + j] = (j < 256) ? 0x38u : 0x40u;  // 1.0 in first half, 2.0 in second half
  }
  for (int b = 0; b < scale_cols; ++b) {
    scales[scale_cols + b] = static_cast<uint8_t>(b < 8 ? 128u : 129u);  // 2.0 in first half, 4.0 in second half
  }
  WriteSyntheticEngramFile(path, rows, width, weights, scales);

  EngramSsdTable table;
  table.Open(path.string(), cfg);
  CHECK(table.IsOpen() && table.Stats().cache_bytes == 0);
  table.EnableRowCacheForTesting();
  CHECK(table.Stats().cache_bytes > 0);
  CHECK(table.AdviseRow(0, 1) && table.Stats().advice_calls == 2);

  std::array<float, width> first{}, second{};
  table.LookupSingleRow(0, 1, first.data());
  table.LookupSingleRow(0, 1, second.data());
  for (int j = 0; j < width; ++j) {
    const float want = (j < 256) ? 2.0f : 8.0f;
    CHECK(first[static_cast<size_t>(j)] == want);
    CHECK(second[static_cast<size_t>(j)] == want);
  }
  CHECK(table.Stats().hits == 0);
  CHECK(table.Stats().pread_calls == 4);
  CHECK(table.Stats().pread_bytes == 2u * static_cast<uint64_t>(width + scale_cols));
  table.Close();
  fs::remove(path);
}

// DSV41-03: without a token map, the old state hashed `id % compressed_vocab` and read wrong Engram rows with no error.
static void TestEngramHashNeedsTokenMap() {
  DeepseekV41Config tiny;
  tiny.geom = kDeepseekV41Tiny;
  tiny.engram_layer_ids = {1};
  tiny.engram_num_embeddings = {1024};
  EngramHashState hash;
  hash.Init(tiny, {});  // a session creates its slots before the server sends the map
  bool threw = false;
  try {
    (void)hash.ComputeHashes({5, 11, 23}, 0);
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find("no compressed token map") != std::string::npos;
  }
  CHECK(threw);
  std::vector<int> map(size_t(tiny.geom.vocab_size));
  for (size_t i = 0; i < map.size(); ++i) map[i] = int(i * 5 + 3) % tiny.geom.engram_compressed_vocab_size;
  hash.Init(tiny, map);
  const auto mapped = hash.ComputeHashes({5, 11, 23}, 0);
  CHECK(!mapped.empty());

  EngramHashState no_layers;
  auto plain = tiny;
  plain.engram_layer_ids.clear();
  plain.engram_num_embeddings.clear();
  no_layers.Init(plain, {});
  CHECK(no_layers.ComputeHashes({5, 11, 23}, 0).empty());
}

// SEC-21: only regular files inside the checkpoint directory can supply sidecar rows. A symlink at any level of the
// sidecar layout is an error, and only a missing root file moves the lookup to external_engram/.
static void CheckSidecarContainment() {
  using test_util::RawTensor;
  using test_util::WriteSafetensorsFile;
  const auto base = fs::temp_directory_path() / ("crucible_eng_contain_" + std::to_string(::getpid()));
  const auto dir = base / "ckpt", nested = dir / "external_engram", outside = base / "outside";
  fs::create_directories(dir);
  fs::create_directories(outside);
  const RawTensor w{"layers.1.engram.embed.weight", "F8_E4M3", {2, 256}, std::vector<uint8_t>(512, 0x38)};
  const RawTensor s{"layers.1.engram.embed.scale", "F8_E8M0", {2, 8}, std::vector<uint8_t>(16, 128)};
  const std::string leaf = "rows.safetensors";
  const std::string map = "{\"weight_map\":{\"" + w.name + "\":\"" + leaf + "\",\"" + s.name + "\":\"" + leaf + "\"}}";
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{}})";
  std::ofstream(dir / "external_engram.json") << map;
  DeepseekV41Config cfg;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {2};
  EngramSsdTable table;
  const int before = CountOpenFds();
  const auto opens = [&] {
    st::Checkpoint ck(dir.string());
    bool ok = true;
    try {
      table.Open(ck, cfg);
    } catch (const std::runtime_error&) {
      ok = false;
    }
    CHECK(table.IsOpen() == ok && CountOpenFds() == before + (ok ? 1 : 0));
    table.Close();
    return ok;
  };
  WriteSafetensorsFile(outside / leaf, {w, s});
  CHECK(!opens());  // no shard at either location
  fs::create_directories(nested);
  WriteSafetensorsFile(nested / leaf, {w, s});
  CHECK(opens());
  fs::create_symlink("missing", dir / leaf);
  CHECK(!opens());  // a dangling root symlink is not a missing file
  fs::remove(dir / leaf);
  fs::create_symlink(outside / leaf, dir / leaf);
  CHECK(!opens());
  fs::remove(dir / leaf);
  CHECK(::mkfifo((dir / leaf).c_str(), 0600) == 0);
  CHECK(!opens());
  fs::remove(dir / leaf);
  fs::remove(nested / leaf);
  fs::create_symlink(outside / leaf, nested / leaf);
  CHECK(!opens());
  fs::remove_all(nested);
  fs::create_directory_symlink(outside, nested);
  CHECK(!opens());  // the directory itself leaves the checkpoint
  fs::remove(nested);
  fs::rename(dir / "external_engram.json", outside / "map.json");
  WriteSafetensorsFile(dir / leaf, {w, s});
  fs::create_symlink(outside / "map.json", dir / "external_engram.json");
  CHECK(!opens());
  fs::remove(dir / "external_engram.json");

  // An indexed shard is a normal checkpoint file: a Hugging Face snapshot links it, and a FIFO must not block.
  std::ofstream(dir / "model.safetensors.index.json") << map;
  CHECK(opens());
  fs::remove(dir / leaf);
  fs::create_symlink(outside / leaf, dir / leaf);
  CHECK(opens());
  fs::remove(dir / leaf);
  CHECK(::mkfifo((dir / leaf).c_str(), 0600) == 0);
  CHECK(!opens());
  fs::remove_all(base);
}

// API-OVF-08: positions, token maps and bucket layouts outside the model limits stop before the arithmetic wraps.
static void TestEngramHashBounds() {
  DeepseekV41Config tiny;
  tiny.geom = kDeepseekV41Tiny;
  tiny.engram_layer_ids = {1};
  tiny.engram_num_embeddings = {1024};
  const auto throws = [](auto fn) {
    try {
      fn();
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  const std::vector<int> map(size_t(tiny.geom.vocab_size), 3);
  EngramHashState hash;
  hash.Init(tiny, map);
  CHECK(throws([&] { (void)hash.ComputeHashes({5, 11}, (1 << 24) - 1); }));
  CHECK(hash.Cache().empty());
  CHECK(throws([&] { (void)hash.ComputeHashes({5, 11}, std::numeric_limits<int>::max()); }));
  CHECK(hash.Cache().empty());
  CHECK(!hash.ComputeHashes({5, 11}, 4000).empty() && hash.Cache().size() == 4002);

  for (const int bad : {-1, tiny.geom.engram_compressed_vocab_size, std::numeric_limits<int>::max()}) {
    auto bad_map = map;
    bad_map.back() = bad;
    CHECK(throws([&] { EngramHashState().Init(tiny, bad_map); }));
  }
  auto missing_rows = tiny;
  missing_rows.engram_layer_ids = {1, 2};
  CHECK(throws([&] { (void)BuildEngramBucketLayout(missing_rows); }));
  auto wide = tiny;
  wide.geom.engram_max_ngram_size = 1 << 16;
  wide.geom.engram_n_heads = 1 << 16;
  CHECK(throws([&] { (void)BuildEngramBucketLayout(wide); }));
}

static void CheckDirectRowRanges() {
  constexpr int width = 256, rows = 517;
  const auto path = fs::temp_directory_path() / ("engram-ranges-" + std::to_string(::getpid()));
  DeepseekV41Config cfg;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {rows};
  std::vector<uint8_t> weights(rows * width), scales(rows * 8, 127);
  for (size_t i = 0; i < weights.size(); ++i) weights[i] = static_cast<uint8_t>(i % 120);
  WriteSyntheticEngramFile(path, rows, width, weights, scales);
  EngramSsdTable table;
  table.Open(path.string(), cfg);
  fs::remove(path);
  CHECK(table.AdviseRow(0, rows - 1));
  CHECK(table.Stats().advice_calls == 2);
  std::array<float, width> got{};
  for (int row = rows - 1; row >= 0; --row) {
    table.LookupSingleRow(0, row, got.data());
    if (row == rows - 1) {
      const auto first = table.Stats();
      CHECK(table.AdviseRow(0, row - 1));  // This row is not in the cache yet.
      CHECK(table.Stats().advice_calls == (first.fixed_calls ? 2u : 4u));
    }
    for (int j = 0; j < width; ++j) CHECK(got[j] == F8E4M3FnToF32(weights[row * width + j]));
  }
  const auto stats = table.Stats();
  CHECK(table.AdviseRow(0, 0));
  CHECK(table.Stats().advice_calls == stats.advice_calls);
  std::printf("Engram: fixed=%llu buffered=%llu\n", static_cast<unsigned long long>(stats.fixed_calls),
              static_cast<unsigned long long>(stats.pread_calls));
  CHECK(stats.fixed_calls + stats.pread_calls == 2 * rows);
  CHECK(stats.fixed_bytes + stats.pread_bytes == 264 * rows);
}

int main() {
  CheckDirectRowRanges();
  TestEngramHashNeedsTokenMap();
  TestEngramHashBounds();
  CheckSidecarContainment();
  EngramIdentityMapForTest() = true;  // the synthetic cases below have no tokenizer.json
  // Values from the routed projections where a second rounding changes the result.
  CHECK(test_util::Gfx11NormToHalf(0x1.1b48ep-5f) == 0x1.90cp-9f);
  CHECK(test_util::Gfx11NormToHalf(-0x1.1fe18p-6f) == -0x1.974p-10f);
  CHECK(test_util::Gfx11NormToHalf(0x1.9b5cp-7f) == 0x1.22cp-10f);
  // The first two examples use the same real operands, but only the second
  // has a product whose sign opposes the accumulator. See ROCm/rocm-systems#12056.
  using test_util::Gfx11Dot2;
  CHECK(Gfx11Dot2(0, 1, 0, 1, 1) == 1);
  CHECK(Gfx11Dot2(0, -1, 0, 1, 1) == 0x1.fffffep-1f);
  CHECK(Gfx11Dot2(-0.f, 1, 0, 1, 1) == 0x1.000002p0f);
  CHECK(Gfx11Dot2(-2, 1, 1, 1, 1) == 0x1p-23f);
  CHECK(Gfx11Dot2(1, -8, 8, 8, 8) == 0x1.ffff8p-1f);
  CHECK(Gfx11Dot2(0, -0x1.384p-4f, 0x1.6ap+1f, -1, 0) == -0x1.b98a82p-3f);

  CheckCachedRowBinding();
  CheckCachedPasses();
  CheckSplitRows();
  CheckCacheConflicts();
  CheckWideGeometryBypassCache();

  // 1. Sinkhorn doubly-stochastic check + HcPost transpose contraction check.
  {
    float mixes[24];
    for (int i = 0; i < 24; ++i) mixes[i] = 0.1f * static_cast<float>(i - 10);
    const float hc_scale[3] = {0.2f, 0.3f, 0.5f};
    float hc_base[24] = {};
    for (int i = 0; i < 24; ++i) hc_base[i] = -0.05f * static_cast<float>(i % 5);
    float pre[4], post[4], comb[16];
    HcSplitSinkhorn(mixes, hc_scale, hc_base, 4, 20, 1e-6f, pre, post, comb);
    for (int j = 0; j < 4; ++j) {
      float rsum = 0.0f, csum = 0.0f;
      for (int k = 0; k < 4; ++k) {
        rsum += comb[j * 4 + k];
        csum += comb[k * 4 + j];
      }
      CHECK(std::fabs(rsum - 1.0f) < 1e-4f);
      CHECK(std::fabs(csum - 1.0f) < 1e-4f);
    }
    // Check HcPost contracts comb[j, k] * residual[j, d] (non-symmetric comb!).
    const float sub[2] = {1.0f, 2.0f};
    const float res[4] = {10.0f, 20.0f, 30.0f, 40.0f};  // hc=2, dim=2: stream0=[10,20], stream1=[30,40]
    const float post2[2] = {0.5f, 1.5f};
    const float comb2[4] = {0.2f, 0.8f, 0.7f, 0.3f};  // comb[0,0]=0.2, comb[0,1]=0.8, comb[1,0]=0.7, comb[1,1]=0.3
    float out_s[4] = {};
    HcPost(sub, res, post2, comb2, 2, 2, out_s);
    // k=0: 0.5*1 + 0.2*10 + 0.7*30 = 23.5
    // k=1: 1.5*1 + 0.8*10 + 0.3*30 = 18.5
    CHECK(std::fabs(out_s[0] - 23.5f) < 0.2f);
    CHECK(std::fabs(out_s[2] - 18.5f) < 0.2f);
  }

  // 2. Adjacent-pair RoPE forward + inverse round-trip (YaRN & plain).
  {
    const RopeTable tbl = PrecomputeRopeTable(64, 32, 65536, 160000.0f, 16.0f, 32.0f, 1.0f);
    std::vector<float> orig(64), rot(64);
    for (int i = 0; i < 64; ++i) orig[static_cast<size_t>(i)] = rot[static_cast<size_t>(i)] = 0.25f * (i - 32);
    ApplyRopeAdjacentInplace(rot.data(), 64, tbl, 19, /*inverse=*/false, /*round_bf16=*/false);
    ApplyRopeAdjacentInplace(rot.data(), 64, tbl, 19, /*inverse=*/true, /*round_bf16=*/false);
    for (int i = 0; i < 64; ++i) {
      CHECK(std::fabs(rot[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]) < 1e-5f);
    }
  }

  // 3. Level-1 SelectCandidateBlocks newest-block pinning & -inf exclusion.
  {
    // 10 positions, block_size=4 => 3 blocks ([0..3], [4..7], [8..9]).
    // Block 0 max=10, Block 1 max=20, Block 2 (newest, compress_len=9 -> last=2) max=-5.
    // topk_blocks=2 MUST keep Block 2 (pinned +inf!) and Block 1 (max=20), dropping Block 0.
    const std::vector<float> logits = {1.0f, 10.0f, 2.0f, 3.0f, 20.0f, 0.0f, 0.0f, 0.0f, -5.0f,
                                       -std::numeric_limits<float>::infinity()};
    const std::vector<uint8_t> keep = SelectCandidateBlocks(logits, /*compress_len=*/9, /*topk_blocks=*/2, /*block_size=*/4);
    CHECK(keep.size() == 10);
    CHECK(keep[0] == 0 && keep[3] == 0);
    CHECK(keep[4] == 1 && keep[7] == 1);
    CHECK(keep[8] == 1 && keep[9] == 1);
  }

  // 4. Official DeepSeek-V4.1 Engram PCG64 multipliers & primes (bit-exact vs ds1214/inference/engram.py).
  {
    DeepseekV41Config flash_cfg;
    const EngramBucketLayout layout = BuildEngramBucketLayout(flash_cfg);
    CHECK(layout.NumLayers() == 2);
    CHECK(layout.NumHashCols() == 24);
    CHECK(layout.primes[0][0] == 16000057LL);
    CHECK(layout.primes[0][1] == 16000079LL);
    CHECK(layout.primes[0][2] == 16000081LL);
    CHECK(layout.primes[0][3] == 16000097LL);
    CHECK(layout.multipliers[0] ==
          std::vector<int64_t>({76632096046245LL, 4839876093313LL, 35959672319349LL, 73987337458391LL}));
    CHECK(layout.multipliers[1] ==
          std::vector<int64_t>({67716810739261LL, 51510806800915LL, 30921347202721LL, 82619226485591LL}));
  }

  // 5. EngramHashState prefill + decode invariance & DEAD image-span blocking + SSD pread lookup.
  {
    DeepseekV41Config tiny;
    tiny.geom = kDeepseekV41Tiny;
    tiny.compress_ratios = {0, 0, 2, 2, 1, 1};
    tiny.kv_source_layer_ids = {2, 4};
    tiny.index_source_layer_ids = {2, 4, 5};
    tiny.engram_layer_ids = {1};
    tiny.engram_num_embeddings = {1024};

    EngramHashState h_full, h_split;
    h_full.Init(tiny, {});
    h_split.Init(tiny, {});
    const std::vector<int> ids = {5, 11, 23, 7, 19, 31};
    const std::vector<uint8_t> mask = {1, 1, 0, 1, 1, 1};  // token 2 is DEAD (image span)
    const auto full_out = h_full.ComputeHashes(ids, 0, &mask);

    const std::vector<int> pf(ids.begin(), ids.begin() + 4);
    const std::vector<uint8_t> pf_m(mask.begin(), mask.begin() + 4);
    const auto pf_out = h_split.ComputeHashes(pf, 0, &pf_m);
    const std::vector<int> d1 = {ids[4]};
    const std::vector<uint8_t> d1_m = {mask[4]};
    const auto d1_out = h_split.ComputeHashes(d1, 4, &d1_m);
    const std::vector<int> d2 = {ids[5]};
    const std::vector<uint8_t> d2_m = {mask[5]};
    const auto d2_out = h_split.ComputeHashes(d2, 5, &d2_m);

    std::vector<int64_t> cat = pf_out;
    cat.insert(cat.end(), d1_out.begin(), d1_out.end());
    cat.insert(cat.end(), d2_out.begin(), d2_out.end());
    CHECK(cat == full_out);

    // SSD pread round-trip check.
    const fs::path tmp = fs::temp_directory_path() / ("crucible_dsv41_eng_" + std::to_string(::getpid()) + ".safetensors");
    const int64_t rows = 1024;
    const int dim = 32;
    std::vector<uint8_t> wb(static_cast<size_t>(rows * dim), 0x38u);  // 0x38 in E4M3FN == 1.0
    std::vector<uint8_t> sb(static_cast<size_t>(rows), 127u);         // 127 in UE8M0 == 2^0 == 1.0
    // Set row 42 to value 2.0 (E4M3 0x40) * scale 4.0 (UE8M0 129) == 8.0.
    std::fill(wb.begin() + 42 * dim, wb.begin() + 43 * dim, 0x40u);
    sb[42] = 129u;
    WriteSyntheticEngramFile(tmp, rows, dim, wb, sb);

    EngramSsdTable tbl;
    tbl.Open(tmp.string(), tiny);
    CHECK(tbl.IsOpen());
    CheckPrefetch(tbl);
    const int64_t qrows[2] = {0, 42};
    std::vector<float> fetched(2 * dim, 0.0f);
    tbl.LookupTokenRows(0, qrows, 2, fetched.data());
    CHECK(std::fabs(fetched[0] - 1.0f) < 1e-6f);
    CHECK(std::fabs(fetched[dim] - 8.0f) < 1e-6f);
    tbl.Close();
    fs::remove(tmp);
  }

  // 6. Bit-exact 0-ULP EXL3 mul1 host decode across K=1, 1.5 (15), 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8!
  {
    // Mul1Pair uses a half-precision fused multiply-add, not a float output.
    for (uint32_t state = 0; state < 65536; ++state) {
      const uint32_t p = state * 0x83dcd12du;
      const int sum = (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
      const float want = crucible::exl3_host::RoundF32ToHalf((1024 + sum) * 0x1.bb8p-8f - 0x1.4c4p+3f);
      if (crucible::exl3_host::DecodeMul1State(state) != want) {
        CHECK(false);
        break;
      }
    }
    std::mt19937 rng(20261214u);
    for (int k : {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8}) {
      CheckExl3WidthBitExact(k, rng);
    }
  }

  // 7. Regression tests for EngramSsdTable FD leak on bad JSON and uint64 overflow bypass (High #2).
  {
    DeepseekV41Config tiny;
    tiny.geom = kDeepseekV41Tiny;
    tiny.compress_ratios = {0, 0, 2, 2, 1, 1};
    tiny.kv_source_layer_ids = {2, 4};
    tiny.index_source_layer_ids = {2, 4, 5};
    tiny.engram_layer_ids = {1};
    tiny.engram_num_embeddings = {1024};

    const fs::path bad_json =
        fs::temp_directory_path() / ("crucible_dsv41_badeng_" + std::to_string(::getpid()) + ".safetensors");
    {
      std::ofstream out(bad_json, std::ios::binary);
      const uint64_t hlen = 5;
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write("{bad!", 5);
    }
    const int fds_before = CountOpenFds();
    for (int i = 0; i < 8; ++i) {
      EngramSsdTable tbl;
      bool threw = false;
      try {
        tbl.Open(bad_json.string(), tiny);
      } catch (...) {
        threw = true;
      }
      CHECK(threw && !tbl.IsOpen());
    }
    const int fds_after = CountOpenFds();
    CHECK(fds_after == fds_before);
    fs::remove(bad_json);

    // Crafted uint64 overflow: rows = 2^61, dim = 256 -> rows * dim == 0 (mod 2^64).
    tiny.geom.engram_head_dim = 256;
    const int64_t huge_rows = (1LL << 61);
    tiny.engram_num_embeddings = {huge_rows};
    const fs::path ovf_file =
        fs::temp_directory_path() / ("crucible_dsv41_ovfeng_" + std::to_string(::getpid()) + ".safetensors");
    {
      const std::string hdr =
          "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[" + std::to_string(huge_rows) +
          ",256],\"data_offsets\":[0,0]},\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[" +
          std::to_string(huge_rows) + ",8],\"data_offsets\":[0,0]}}";
      const uint64_t hlen = hdr.size();
      std::ofstream out(ovf_file, std::ios::binary);
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write(hdr.data(), static_cast<std::streamsize>(hlen));
    }
    {
      EngramSsdTable tbl;
      bool threw = false;
      try {
        tbl.Open(ovf_file.string(), tiny);
      } catch (...) {
        threw = true;
      }
      CHECK(threw && !tbl.IsOpen());
    }
    fs::remove(ovf_file);
  }

  // 8. Regression test for 0-byte I32 .mul1 tensor OOB guard in pack_reader.h (High #3).
  {
    const fs::path dir = fs::temp_directory_path() / ("crucible_dsv41_badmul1_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string hdr =
        "{\"head.trellis\":{\"dtype\":\"I16\",\"shape\":[8,8,24],\"data_offsets\":[0,3072]},"
        "\"head.mul1\":{\"dtype\":\"I32\",\"shape\":[0],\"data_offsets\":[3072,3072]}}";
    {
      const uint64_t hlen = hdr.size();
      std::ofstream out(dir / "shard.safetensors", std::ios::binary);
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write(hdr.data(), static_cast<std::streamsize>(hlen));
      std::vector<uint8_t> zeros(3072, 0);
      out.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    }
    {
      std::ofstream idx(dir / "model.safetensors.index.json");
      idx << "{\"weight_map\":{\"head.trellis\":\"shard.safetensors\",\"head.mul1\":\"shard.safetensors\"}}";
    }
    st::Checkpoint ck(dir.string());
    bool threw = false;
    try {
      (void)pack_detail::LoadLinear(ck, "head", 128, 128);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw);
    fs::remove_all(dir);
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_math_engram_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_math_engram_test: ALL PASS (including K=1..8 0-ULP + official Engram PCG64)\n");
  return 0;
}
