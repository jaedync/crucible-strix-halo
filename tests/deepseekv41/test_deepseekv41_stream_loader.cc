// Pure-host C++20 unit tests for DeepSeek-V4.1 bounded-staging streaming loader (stream_loader.h).
// Verifies multi-shard streaming parity (EXL3 K=1.5/2/4/5/6 + wo_a.slice + dense BF16/F16/F32),
// 2D A-strip repacking under tight stage_bytes, max_open_shard_fds == 1, POSIX_FADV_DONTNEED eviction,
// st::Checkpoint::EvictAndReleaseAll(), and fail-closed rejection on truncated/missing/bad-dtype tensors.
#include "../../engine/exl3/host_exl3.h"
#include "../../engine/model/deepseekv41/pack_reader.h"
#include "../../engine/model/deepseekv41/stream_loader.h"
#include "../../engine/runtime/fatal.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "synthetic_ckpt.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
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

struct HostDeviceSink {
  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int) { std::memcpy(dst, src, bytes); }
  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height, int) {
    for (size_t r = 0; r < height; ++r) {
      std::memcpy(dst + r * dpitch, src + r * spitch, width);
    }
  }
};

struct RawTensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

static void WriteShard(const fs::path& path, const std::vector<RawTensorSpec>& tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (i > 0) hdr += ",";
    const auto& t = tensors[i];
    hdr += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t s = 0; s < t.shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(t.shape[s]);
    }
    const uint64_t end = off + t.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  const uint64_t hlen = hdr.size();
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hlen));
  for (const auto& t : tensors) {
    if (!t.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    }
  }
}

static std::vector<uint8_t> MakeRandomBytes(std::mt19937& rng, size_t n) {
  std::vector<uint8_t> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(rng() & 0xFFu);
  return out;
}

static std::vector<uint8_t> MakeF16Bytes(std::mt19937& rng, size_t n) {
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<uint8_t> out(n * 2u);
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits(dist(rng));
    std::memcpy(out.data() + i * 2u, &h, 2u);
  }
  return out;
}

static std::vector<uint8_t> MakeBf16Bytes(std::mt19937& rng, size_t n) {
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<uint8_t> out(n * 2u);
  for (size_t i = 0; i < n; ++i) {
    const uint16_t b = crucible::exl3_host::F32ToBf16Bits(dist(rng));
    std::memcpy(out.data() + i * 2u, &b, 2u);
  }
  return out;
}

static std::vector<uint8_t> MakeF32Bytes(std::mt19937& rng, size_t n) {
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<uint8_t> out(n * 4u);
  for (size_t i = 0; i < n; ++i) {
    const float v = dist(rng);
    std::memcpy(out.data() + i * 4u, &v, 4u);
  }
  return out;
}

// A scale file need not share a descriptor with the weight it scales.
static void CheckProjectionBounds(const fs::path& dir) {
  fs::create_directories(dir);
  DeepseekV41Config cfg;
  cfg.geom = kDeepseekV41Tiny;
  cfg.geom.hidden_size = 32;
  cfg.geom.hc_mult = 1;
  cfg.geom.engram_n_heads = 1;
  cfg.engram_layer_ids = {1};
  cfg.engram_num_embeddings = {2};
  const std::string ep = "layers.1.engram.";
  const std::string a = "engram-00001-of-00002.safetensors", b = "engram-00002-of-00002.safetensors";
  const RawTensorSpec emb{ep + "embed.weight", "F8_E4M3", {2, 32}, std::vector<uint8_t>(64)};
  const RawTensorSpec esc{ep + "embed.scale", "F8_E8M0", {2, 1}, {127, 127}};
  RawTensorSpec w{ep + "wkv.weight", "F8_E4M3", {64, 96}, std::vector<uint8_t>(64 * 96, 0x38)};
  RawTensorSpec s{ep + "wkv.scale", "F8_E8M0", {2, 3}, {127, 126, 128, 103, 102, 101}};
  const RawTensorSpec q{ep + "q_weight", "BF16", {1, 32}, test_util::PackBf16(std::vector<float>(32, 1.0f))};
  const RawTensorSpec k{ep + "k_weight", "BF16", {1, 32}, test_util::PackBf16(std::vector<float>(32, -1.0f))};
  WriteShard(dir / a, {emb, q, w});
  WriteShard(dir / b, {esc, k, s});
  {
    std::ofstream out(dir / "model.safetensors.index.json");
    out << "{\"weight_map\":{\"" << emb.name << "\":\"" << a << "\",\"" << esc.name << "\":\"" << b
        << "\",\"" << q.name << "\":\"" << a << "\",\"" << k.name << "\":\"" << b << "\",\"" << w.name
        << "\":\"" << a << "\",\"" << s.name << "\":\"" << b << "\"}}";
  }
  st::Checkpoint ck(dir.string());
  EngramSsdTable table;
  std::vector<uint8_t> stage(6144);
  std::vector<uint16_t> weights(64 * 96);
  std::vector<float> qf(32), kf(32);
  HostDeviceSink sink;
  const auto upload = [&] {
    UploadDsv41EngramProjection(table, 0, reinterpret_cast<uint8_t*>(weights.data()),
                                reinterpret_cast<uint8_t*>(qf.data()), reinterpret_cast<uint8_t*>(kf.data()),
                                stage.data(), stage.size(), sink);
  };
  table.Open(ck, cfg);
  upload();
  CHECK(qf.back() == 1.0f && kf.back() == -1.0f);
  CHECK(weights[0] == 0x3c00 && weights[32] == 0x3800 && weights[64] == 0x4000);
  // Round 2^-24 to the least F16 subnormal and the 2^-25 tie to even zero.
  CHECK(weights[32 * 96] == 1 && weights[32 * 96 + 32] == 0 && weights.back() == 0);
  auto rejects = [&](bool reopen) {
    bool failed = false;
    try {
      if (reopen) table.Open(ck, cfg);
      upload();
    } catch (const std::runtime_error&) {
      failed = true;
    }
    CHECK(failed && ck.MappedShardCount() == 0);
  };
  fs::resize_file(dir / b, fs::file_size(dir / b) - 1);
  rejects(false);  // Scale EOF after successful validation.
  rejects(true);   // Scale extends beyond EOF at open.
  auto bad = s;
  bad.shape = {3, 2};
  WriteShard(dir / b, {esc, k, bad});
  rejects(true);
  bad = s;
  bad.dtype = "F8_E4M3";
  WriteShard(dir / b, {esc, k, bad});
  rejects(true);
  WriteShard(dir / b, {esc, s});  // Missing k_weight.
  rejects(true);
  bad = s;
  bad.bytes[2] = 255;  // E8M0 NaN.
  WriteShard(dir / b, {esc, k, bad});
  rejects(true);
  WriteShard(dir / b, {esc, k, s});
  w.bytes[0] = 0x7f;  // E4M3 NaN.
  WriteShard(dir / a, {emb, q, w});
  rejects(true);
}

// Walk the output in physical order. This oracle uses neither the device
// descriptor nor its address formula and checks the short last stripe.
static void CheckExpertStripes(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{"w.trellis":"model.safetensors"}})";
  std::mt19937 rng(8008);
  HostDeviceSink sink;
  for (auto [in, out] : {std::pair{5120, 2304}, std::pair{2304, 5120}, std::pair{384, 128}}) {
    const int A = in / 16, B = out / 16;
    for (int k : {1, 15, 2}) {
      const size_t tile = crucible::TileDwords(k) * sizeof(uint32_t);
      const size_t bytes = size_t(A) * B * tile;
      RawTensorSpec tensor{"w.trellis", "I16", {A, B, int64_t(tile / 2)}, MakeRandomBytes(rng, bytes)};
      WriteShard(dir / "model.safetensors", {tensor});
      st::Checkpoint ck(dir.string());
      std::vector<uint8_t> dst(bytes);
      auto op = MakeDsv41Exl3TrellisOp(ck, tensor.name, dst.data(), in, out, k);
      CHECK(!op.striped);
      CHECK(!op.StripeIfFits(4096));
      CHECK(op.StripeIfFits(Dsv41StreamConfig{}.stage_bytes));
      ck.EvictAndReleaseAll();
      Dsv41StreamConfig cfg;
      cfg.num_workers = 1;
      const auto stats = ExecuteDsv41StreamPlan(dir.string(), {op}, cfg, sink);
      CHECK(stats.bytes_read == bytes);
      size_t cursor = 0;
      for (int group = 0; group < B; group += 32) {
        for (int start = 0; start < A; start += 8) {
          for (int b = group; b < std::min(group + 32, B); ++b) {
            const Dsv41ExpertColumn col(b, A, B, true), native(b, A, B, false);
            CHECK(col.base + col.Extent(A) <= size_t(A) * B);
            CHECK(col.Offset(A) >= col.Extent(A));
            CHECK(col.Extent(A) == (A - 8) * col.stride + 8);
            if (b % 2 == 0) CHECK(col.base + col.column_step == Dsv41ExpertColumn(b + 1, A, B, true).base);
            for (int a = start; a < start + 8; ++a) {
              CHECK(col.base + col.Offset(a) == cursor);
              CHECK(native.base + native.Offset(a) == size_t(b) * A + a);
              CHECK(std::memcmp(&dst[cursor * tile], &tensor.bytes[(size_t(a) * B + b) * tile], tile) == 0);
              ++cursor;
            }
          }
        }
      }
      CHECK(cursor * tile == bytes);
    }
  }
}

static void CheckSplitProjection(const fs::path& dir) {
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.split_engram = true;
  test_util::BuildSyntheticCheckpoint(dir, opt);
  const auto cfg = LoadDeepseekV41Config(dir.string());
  crucible::FatalScope scope(crucible::FatalMode::kThrow);
  try {
    st::Checkpoint ck(dir.string());
    const auto validated = ValidateDeepseekV41Pack(ck, cfg, true);
    CHECK(validated.has_dspark);
    CHECK(ck.MappedShardCount() == 5);  // Only model shards. The two Engram shards must not be mapped.
    const auto host = LoadDeepseekV41HostCheckpoint(dir.string());
    CHECK(host.engram_table.Stats().pread_calls == 0);
    for (int lid : cfg.engram_layer_ids) {
      const auto& e = host.layers[lid].engram;
      CHECK(e.wkv.IsValid() && e.wkv.exl3_k == 0 && e.wkv.in_dim == 128 && e.wkv.out_dim == 640);
      CHECK(e.q_weight == std::vector<float>(512, 0.125f));
      CHECK(e.k_weight == std::vector<float>(512, -0.25f));
      size_t diffs = 0;
      for (size_t i = 0; i < e.wkv.weight_f32.size(); ++i) {
        const int block = int(i / 128 / 32) * 4 + int(i % 128 / 32);
        const float ref = std::ldexp(i % 3 ? -0.5f : 1.0f, (block + lid) % 5 - 9);
        if (e.wkv.weight_f32[i] != ref) ++diffs;
      }
      CHECK(diffs == 0);
      // Test a partial row, a partial 32-row strip and several full strips, including a short tail.
      for (size_t cap : {96u, 4096u, 24576u}) {
        struct BoundedSink : HostDeviceSink {
          size_t limit = 0, written = 0;
          void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
            CHECK(bytes <= limit && worker == 0);
            written += bytes;
            HostDeviceSink::Copy1D(dst, src, bytes, worker);
          }
        } sink;
        sink.limit = cap;
        std::vector<uint8_t> stage(cap);
        std::vector<uint16_t> w(e.wkv.weight_f32.size());
        std::vector<float> q(e.q_weight.size()), k(e.k_weight.size());
        UploadDsv41EngramProjection(validated.engram_table, e.slot_idx, reinterpret_cast<uint8_t*>(w.data()),
                                    reinterpret_cast<uint8_t*>(q.data()), reinterpret_cast<uint8_t*>(k.data()),
                                    stage.data(), cap, sink);
        CHECK(q == e.q_weight && k == e.k_weight);
        CHECK(sink.written == w.size() * 2 + (q.size() + k.size()) * 4);
        CHECK(validated.engram_table.Stats().pread_calls == 0);
        CHECK(std::equal(w.begin(), w.end(), e.wkv.weight_f32.begin(), [](uint16_t bits, float value) {
          return crucible::exl3_host::HalfBitsToF32(bits) == value;
        }));
      }
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "1214 split Engram load failed: %s\n", ex.what());
    ++g_failures;
  }
}

static void CheckBlockScales(const fs::path& dir) {
  fs::create_directories(dir);
  const RawTensorSpec w{"proj.weight", "F8_E4M3", {64, 96}, std::vector<uint8_t>(64 * 96, 0x38)};
  const RawTensorSpec s{"proj.scale", "F8_E8M0", {2, 3}, {0, 126, 127, 128, 129, 130}};
  std::ofstream(dir / "model.safetensors.index.json")
      << R"({"weight_map":{"proj.weight":"a.safetensors","proj.scale":"b.safetensors"}})";
  auto check = [&](RawTensorSpec value, RawTensorSpec scale, bool valid) {
    WriteShard(dir / "a.safetensors", {value});
    WriteShard(dir / "b.safetensors", {scale});
    try {
      st::Checkpoint index(dir.string());
      Dsv41TensorReader ck(index);
      const auto meta = stream_detail::ValidateLinearAlt(ck, "missing", "proj", 96, 64);
      CHECK(meta.prefix == "proj" && meta.exl3_k == 0);
      std::vector<uint8_t> codes(w.bytes.size()), blocks(s.bytes.size());
      const std::vector<Dsv41UploadOp> ops = {
          MakeDsv41RawDirectOp(ck, w.name, codes.data(), codes.size()),
          MakeDsv41RawDirectOp(ck, s.name, blocks.data(), blocks.size())};
      HostDeviceSink sink;
      auto stats = ExecuteDsv41StreamPlan(dir.string(), ops, {2, 4096, 4096}, sink);
      CHECK(valid && stats.max_open_shard_fds == 1 && stats.bytes_read == 6150);
      CHECK(codes == w.bytes && blocks == s.bytes && index.MappedShardCount() == 0);
      auto lin = pack_detail::LoadLinearAlt(ck, "missing", "proj", 96, 64);
      CHECK(lin.weight_f32[0] == 0x1p-127f && lin.weight_f32[32] == 0.5f && lin.weight_f32.back() == 8.f);
    } catch (const std::runtime_error&) {
      CHECK(!valid);
    }
  };
  check(w, s, true);
  auto bad = s;
  bad.shape = {3, 2};
  check(w, bad, false);
  bad = s;
  bad.dtype = "U8";
  check(w, bad, false);
  bad = s;
  bad.name = "other.scale";
  check(w, bad, false);
  bad = s;
  bad.bytes[5] = 255;
  check(w, bad, false);
  auto bad_w = w;
  bad_w.bytes.back() = 0xff;
  check(bad_w, s, false);
  // An exponent alone cannot establish overflow. Only its own 32x32 tile matters.
  for (const auto [code, exponent, ok] : {std::tuple{0x7e, 246, true}, {0x7e, 247, false},
                                         {0x7e, 254, false}, {0x38, 254, true}}) {
    auto weight = w, scale = s;
    weight.bytes.back() = code;
    weight.bytes[0] = 0x7e;
    scale.bytes.back() = exponent;
    WriteShard(dir / "a.safetensors", {weight});
    WriteShard(dir / "b.safetensors", {scale});
    st::Checkpoint index(dir.string());
    Dsv41TensorReader reader(index);
    std::vector<uint8_t> data(w.bytes.size()), factors(s.bytes.size());
    auto ops = std::vector{MakeDsv41RawDirectOp(reader, w.name, data.data(), data.size()),
                           MakeDsv41RawDirectOp(reader, s.name, factors.data(), factors.size())};
    HostDeviceSink sink;
    try {
      (void)ExecuteDsv41StreamPlan(dir.string(), ops, {2, 4096, 4096}, sink);
      CHECK(ok);
    } catch (const std::runtime_error&) {
      CHECK(!ok);
    }
  }
  // Unsplit wo_a must not validate the dense shape and then plan a stray trellis instead.
  WriteShard(dir / "a.safetensors", {w, {"proj.trellis", "I16", {1}, {0, 0}}});
  WriteShard(dir / "b.safetensors", {s});
  std::ofstream(dir / "model.safetensors.index.json")
      << R"({"weight_map":{"proj.weight":"a.safetensors","proj.trellis":"a.safetensors","proj.scale":"b.safetensors"}})";
  st::Checkpoint index(dir.string());
  Dsv41TensorReader ck(index);
  bool rejected = false;
  try {
    stream_detail::ValidateWoA(ck, "proj", 96, 32, 2);
  } catch (const std::runtime_error&) {
    rejected = true;
  }
  CHECK(rejected);
}

static void CheckRexl3(const fs::path& dir, bool split) {
  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = opt.rexl3 = opt.split_engram = true;
  opt.split_fp8_wo_a = split;
  test_util::BuildSyntheticCheckpoint(dir, opt);
  crucible::FatalScope scope(crucible::FatalMode::kThrow);
  try {
    const auto cfg = LoadDeepseekV41Config(dir.string());
    st::Checkpoint ck(dir.string());
    const auto validated = ValidateDeepseekV41Pack(ck, cfg, true);
    CHECK(validated.has_dspark);
    const auto host = LoadDeepseekV41HostCheckpoint(dir.string());
    const auto draft = TryLoadHostDsparkWeights(ck, cfg);
    CHECK(draft.loaded && draft.layers.size() == 3);
    CHECK(draft.main_proj.IsValid() && draft.main_proj.exl3_k == 0);
    auto check = [&](const auto& layer) {
      CHECK(layer.wq_a.IsValid() && layer.wq_a.exl3_k == 0);
      CHECK(layer.wkv.IsValid() && layer.wkv.exl3_k == 0);
      CHECK(layer.wo_a_groups.size() == 2);
      for (size_t g = 0; g < 2; ++g) {
        const auto& w = layer.wo_a_groups[g];
        CHECK(w.IsValid() && w.exl3_k == 0);
        for (size_t i = 0; i < w.weight_f32.size(); ++i) {
          const size_t row = i / 128 + (split ? 0 : g * 128);
          const size_t block = (row / 32) * 4 + (i % 128) / 32;
          const float ref = std::ldexp((row * 128 + i % 128) % 3 ? -0.5f : 1.0f, int(block % 7) - 7);
          if (w.weight_f32[i] != ref) { CHECK(false); break; }
        }
      }
    };
    for (const auto& layer : host.layers) check(layer);
    for (const auto& layer : draft.layers) {
      check(layer);
      CHECK(layer.wo_b.IsValid() && layer.wo_b.exl3_k == 0);
      CHECK(layer.shared_expert.w2.IsValid() && layer.shared_expert.w2.exl3_k == 0);
    }
    CHECK(host.layers[2].indexer.wq_b.exl3_k == 0);
    CHECK(host.layers[0].experts[0].w1.exl3_k == 1 && host.layers[0].experts[6].w1.exl3_k == 4);
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "REXL3 load failed: %s\n", ex.what());
    ++g_failures;
  }
}

struct CountingSink : HostDeviceSink {
  std::atomic<int> copies{0};
  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
    copies.fetch_add(1);
    HostDeviceSink::Copy1D(dst, src, bytes, worker);
  }
};

template <class Fn>
static bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

// True when the plan uploads. A rejected plan must not have sent a single byte to the device.
static bool Uploads(const fs::path& dir, const std::vector<Dsv41UploadOp>& ops) {
  CountingSink sink;
  const bool threw = Throws([&] { (void)ExecuteDsv41StreamPlan(dir.string(), ops, {1, 4096, 4096}, sink); });
  CHECK(threw == (sink.copies == 0));
  return !threw;
}

// SEC-17: the offsets of a plan hold only for the shard files that validation read.
static void CheckShardIdentity(const fs::path& dir) {
  fs::create_directories(dir);
  const fs::path shard = dir / "a.safetensors", next = dir / "next";
  const RawTensorSpec one{"w", "F32", {16}, std::vector<uint8_t>(64, 0x11)};
  const RawTensorSpec two{"w", "F32", {16}, std::vector<uint8_t>(64, 0x22)};
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{"w":"a.safetensors"}})";
  std::vector<uint8_t> got(64);
  WriteShard(shard, {one});
  {
    st::Checkpoint index(dir.string());
    Dsv41TensorReader reader(index);
    (void)reader.Info("w");
    index.EvictAndReleaseAll();
    const auto plan = [&] { return std::vector{MakeDsv41RawDirectOp(reader, "w", got.data(), got.size())}; };
    CHECK(Uploads(dir, plan()) && got == one.bytes);
    WriteShard(next, {two});
    fs::rename(next, shard);  // after validation, before the plan: same name and size, another inode
    CHECK(!Uploads(dir, plan()));
  }
  {
    // The marker prefetch reads the shard headers before any other call, so it must take the identity too.
    const fs::path sub = dir / "prefetch";
    const RawTensorSpec marker{"w.mul1", "I32", {1}, std::vector<uint8_t>(4)};
    fs::create_directories(sub);
    std::ofstream(sub / "model.safetensors.index.json")
        << R"({"weight_map":{"w":"a.safetensors","w.mul1":"a.safetensors"}})";
    WriteShard(sub / "a.safetensors", {one, marker});
    st::Checkpoint index(sub.string());
    Dsv41TensorReader reader(index);
    reader.PrefetchMarkers();
    WriteShard(next, {two, marker});
    fs::rename(next, sub / "a.safetensors");
    CHECK(!Uploads(sub, {MakeDsv41RawDirectOp(reader, "w", got.data(), got.size())}));
  }
  {
    st::Checkpoint index(dir.string());
    Dsv41TensorReader reader(index);
    const std::vector ops{MakeDsv41RawDirectOp(reader, "w", got.data(), got.size())};
    index.EvictAndReleaseAll();
    fs::remove(shard);  // ext4 gives a free inode number to the next file
    WriteShard(shard, {two});
    CHECK(!Uploads(dir, ops));
  }
  const auto direct = [&] {
    st::Checkpoint index(dir.string());
    return std::vector{MakeDsv41RawDirectOp(index, "w", got.data(), got.size())};
  };
  auto ops = direct();
  CHECK(Uploads(dir, ops) && got == two.bytes);
  WriteShard(next, {one});
  fs::rename(next, shard);
  CHECK(!Uploads(dir, ops));
  auto mixed = direct();
  mixed.push_back(ops[0]);
  CHECK(!Uploads(dir, mixed));  // two identities for one shard
  ops = direct();
  fs::remove(shard);
  CHECK(::mkfifo(shard.c_str(), 0600) == 0);
  CHECK(!Uploads(dir, ops));
  // A Hugging Face snapshot links each shard to a blob. The blob is the identity.
  fs::remove(shard);
  WriteShard(dir / "blob_a", {one});
  WriteShard(dir / "blob_b", {two});
  fs::create_symlink("blob_a", shard);
  ops = direct();
  CHECK(Uploads(dir, ops) && got == one.bytes);
  fs::remove(shard);
  fs::create_symlink("blob_b", shard);
  CHECK(!Uploads(dir, ops));
}

// SEC-17: FP8 scale and weight shards. A tile that overflows FP32 must stop the load before the first upload.
static void CheckFp8BeforeUpload(const fs::path& dir) {
  fs::create_directories(dir);
  RawTensorSpec w{"proj.weight", "F8_E4M3", {64, 96}, std::vector<uint8_t>(64 * 96, 0x38)};
  RawTensorSpec s{"proj.scale", "F8_E8M0", {2, 3}, std::vector<uint8_t>(6, 127)};
  std::ofstream(dir / "model.safetensors.index.json")
      << R"({"weight_map":{"proj.weight":"a.safetensors","proj.scale":"b.safetensors"}})";
  std::vector<uint8_t> codes(w.bytes.size()), scales(s.bytes.size());
  const auto plan = [&](Dsv41TensorReader& reader) {
    return std::vector{MakeDsv41RawDirectOp(reader, w.name, codes.data(), codes.size()),
                       MakeDsv41RawDirectOp(reader, s.name, scales.data(), scales.size())};
  };
  const auto uploads = [&] {
    WriteShard(dir / "a.safetensors", {w});
    WriteShard(dir / "b.safetensors", {s});
    st::Checkpoint index(dir.string());
    Dsv41TensorReader reader(index);
    return Uploads(dir, plan(reader));
  };
  s.bytes.back() = 254;
  CHECK(uploads());  // 1.0 * 2^127
  w.bytes.back() = 0x7e;
  s.bytes.back() = 247;
  CHECK(!uploads());  // 448 * 2^120
  w.bytes.back() = 0x38;
  s.bytes.back() = 255;
  CHECK(!uploads());  // a NaN scale
  s.bytes.back() = 254;
  CHECK(uploads());

  // The large scale makes the check open the weight shard, also when the plan holds only the scale.
  for (const char* name : {"a.safetensors", "b.safetensors"}) {
    st::Checkpoint index(dir.string());
    Dsv41TensorReader reader(index);
    const auto ops = plan(reader);
    const auto& spec = name[0] == 'a' ? w : s;
    WriteShard(dir / "next", {spec});
    fs::rename(dir / "next", dir / name);
    CHECK(!Uploads(dir, ops));
    CHECK(!Uploads(dir, {ops[1]}));
    std::vector<uint8_t> bytes(spec.bytes.size());
    CHECK(Throws([&] { reader.ReadBytes(spec.name, bytes.data(), bytes.size()); }));
    fs::remove(dir / name);
    {
      WriteShard(dir / name, {spec});
      st::Checkpoint fresh(dir.string());
      Dsv41TensorReader fresh_reader(fresh);
      const auto fresh_ops = plan(fresh_reader);
      fs::remove(dir / name);
      WriteShard(dir / name, {spec});  // can have the same inode number, as above
      CHECK(!Uploads(dir, fresh_ops));
      fs::remove(dir / name);
    }
    CHECK(::mkfifo((dir / name).c_str(), 0600) == 0);
    CHECK(!Uploads(dir, ops));
    CHECK(Throws([&] { reader.ReadBytes(spec.name, bytes.data(), bytes.size()); }));
    fs::remove(dir / name);
    WriteShard(dir / name, {spec});
  }

  // A write in place keeps the identity of the file. The check after the upload finds the new overflow.
  w.bytes.back() = 0x7e;
  s.bytes.back() = 246;
  CHECK(uploads());
  struct RewritingSink : HostDeviceSink {
    fs::path scales;
    void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
      std::fstream file(scales, std::ios::in | std::ios::out | std::ios::binary);
      file.seekp(-1, std::ios::end).put(static_cast<char>(247));
      CHECK(file.good());
      HostDeviceSink::Copy1D(dst, src, bytes, worker);
    }
  } sink;
  sink.scales = dir / "b.safetensors";
  st::Checkpoint index(dir.string());
  Dsv41TensorReader reader(index);
  CHECK(Throws([&] { (void)ExecuteDsv41StreamPlan(dir.string(), plan(reader), {1, 4096, 4096}, sink); }));
}

// API-OVF-08: the stage size and every byte range are checked before the first upload.
static void CheckStreamRanges(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{"w":"a.safetensors"}})";
  WriteShard(dir / "a.safetensors", {{"w", "BF16", {8}, std::vector<uint8_t>(16)}});
  Dsv41UploadOp exl3;
  exl3.kind = Dsv41UploadOpKind::kExl3Trellis;
  const auto stage_rejects = [&](int out, int k) {
    exl3.p1 = out;
    exl3.p2 = k;
    return Throws([&] { (void)Dsv41StageBytes({exl3}, {}); });
  };
  CHECK(!stage_rejects(256, 4));
  for (const auto& [out, k] : {std::pair{0, 4}, {-256, 4}, {100, 4}, {256, 0}, {256, 9}, {256, -4}}) {
    CHECK(stage_rejects(out, k));
  }
  st::Checkpoint ck(dir.string());
  std::vector<uint8_t> dst(64);
  const auto good = MakeDsv41ToF32Op(ck, "w", dst.data(), 8);
  const auto rejects = [&](auto mutate) {
    std::vector ops{good, good};
    mutate(ops[1]);
    return !Uploads(dir, ops);
  };
  CHECK(!rejects([](auto&) {}));
  CHECK(rejects([](auto& op) { op.file_offset = std::numeric_limits<uint64_t>::max() - 8; }));
  CHECK(rejects([](auto& op) { op.elems = 1 << 20; }));
  CHECK(rejects([](auto& op) { op.dst_bytes = 8; }));
  CHECK(rejects([](auto& op) { op.kind = Dsv41UploadOpKind::kExl3Trellis, op.p0 = -128, op.p1 = 128, op.p2 = 4; }));
}

// GLM5-FATAL-06: a device fault on an upload worker must follow the fatal mode of the caller. The sink has no scope.
static void CheckWorkerFatalMode(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map":{"w":"a.safetensors"}})";
  WriteShard(dir / "a.safetensors", {{"w", "F32", {16}, std::vector<uint8_t>(64)}});
  struct FaultSink {
    std::atomic<int> faults{0};
    void Copy1D(uint8_t*, const uint8_t*, size_t, int worker) {
      if (worker == 0) {  // leave operations for a background worker
        faults.wait(0);
        return;
      }
      faults.fetch_add(1);
      faults.notify_all();
      crucible::Fatal(crucible::FatalKind::kDevice, 1, "simulated upload worker fault");
    }
    void Copy2D(uint8_t*, size_t, const uint8_t*, size_t, size_t, size_t, int w) { Copy1D(nullptr, nullptr, 0, w); }
  } sink;
  st::Checkpoint ck(dir.string());
  std::vector<uint8_t> dst(64);
  const std::vector<Dsv41UploadOp> ops(8, MakeDsv41RawDirectOp(ck, "w", dst.data(), dst.size()));
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  bool caught = false;
  try {
    (void)ExecuteDsv41StreamPlan(dir.string(), ops, {4, 4096, 4096}, sink);
  } catch (const crucible::FatalError& e) {
    caught = e.Kind() == crucible::FatalKind::kDevice;
  }
  CHECK(caught && sink.faults > 0);
}

// CFG-IO-07: config.json is a regular file of at most 4 MiB. The open must not block on a FIFO.
static void CheckConfigReadIsBounded(const fs::path& dir) {
  fs::create_directories(dir);
  const fs::path config = dir / "config.json";
  const std::string json = R"({"model_type":"deepseek_v41"})";
  constexpr size_t kLimit = size_t(4) << 20;
  const auto load_error = [&]() -> std::string {
    try {
      (void)LoadDeepseekV41Config(dir.string());
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  };
  const auto rejected = [&](const char* reason) {
    const bool ok = !IsDeepseekV41Checkpoint(dir.string()) && load_error().find(reason) != std::string::npos;
    fs::remove_all(config);
    return ok;
  };
  CHECK(rejected("cannot open"));
  std::ofstream(dir / "blob") << json;
  fs::create_symlink("blob", config);  // a Hugging Face snapshot links into ../../blobs
  CHECK(IsDeepseekV41Checkpoint(dir.string()) && load_error().empty());
  fs::remove(config);
  std::ofstream(config) << json << std::string(kLimit - json.size(), ' ');
  CHECK(IsDeepseekV41Checkpoint(dir.string()) && load_error().empty());
  std::ofstream(config, std::ios::app) << ' ';
  CHECK(rejected("4 MiB"));
  fs::create_directory(config);
  CHECK(rejected("not a regular file"));
  CHECK(::mkfifo(config.c_str(), 0600) == 0);
  CHECK(rejected("not a regular file"));
}

int main() {
  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_stream_" + std::to_string(::getpid()));
  fs::remove_all(base);
  fs::create_directories(base);
  CheckShardIdentity(base / "identity");
  CheckFp8BeforeUpload(base / "fp8-before-upload");
  CheckStreamRanges(base / "ranges");
  CheckWorkerFatalMode(base / "fatal-mode");
  CheckConfigReadIsBounded(base / "config-io");
  CheckBlockScales(base / "block-scales");
  CheckRexl3(base / "unsplit-fp8", false);
  CheckRexl3(base / "split-fp8", true);
  CheckSplitProjection(base / "split");
  CheckProjectionBounds(base / "projection");
  CheckExpertStripes(base / "stripes");

  std::mt19937 rng(20261214u);

  // Build 4 shards with EXL3 K=1.5 (15), K=2, K=6 (forcing 2D A-strip upload under stage_bytes=4096),
  // dense BF16, F16, F32, and a monolithic wo_a.weight to exercise MakeDsv41SliceToF32Op.
  constexpr int I = 128;
  constexpr int O = 256;
  const int A = I / 16;
  const int B = O / 16;

  auto make_trellis = [&](const std::string& name, int k) -> RawTensorSpec {
    const int td = crucible::TileDwords(k);
    const size_t bytes = static_cast<size_t>(A) * static_cast<size_t>(B) * static_cast<size_t>(td) * 4u;
    return {name, "I16", {A, B, td * 2}, MakeRandomBytes(rng, bytes)};
  };

  RawTensorSpec t_k15 = make_trellis("ex15.trellis", 15);  // 8*16*12*4 = 6,144 B (> 4096 -> 2D strip!)
  RawTensorSpec t_k2 = make_trellis("ex2.trellis", 2);     // 8*16*16*4 = 8,192 B (> 4096 -> 2D strip!)
  RawTensorSpec t_k6 = make_trellis("ex6.trellis", 6);     // 8*16*48*4 = 24,576 B (> 4096 -> 2D strip!)
  RawTensorSpec t_bf16 = {"embed.weight", "BF16", {64, 128}, MakeBf16Bytes(rng, 64u * 128u)};
  RawTensorSpec t_f16 = {"gate.weight", "F16", {64, 128}, MakeF16Bytes(rng, 64u * 128u)};
  RawTensorSpec t_f32 = {"wo_a.weight", "F32", {64, 128}, MakeF32Bytes(rng, 64u * 128u)};

  WriteShard(base / "shard-00001.safetensors", {t_k15, t_bf16});
  WriteShard(base / "shard-00002.safetensors", {t_k2});
  WriteShard(base / "shard-00003.safetensors", {t_k6, t_f16});
  WriteShard(base / "shard-00004.safetensors", {t_f32});
  {
    std::ofstream idx(base / "model.safetensors.index.json");
    idx << R"({"weight_map":{)"
        << R"("ex15.trellis":"shard-00001.safetensors",)"
        << R"("embed.weight":"shard-00001.safetensors",)"
        << R"("ex2.trellis":"shard-00002.safetensors",)"
        << R"("ex6.trellis":"shard-00003.safetensors",)"
        << R"("gate.weight":"shard-00003.safetensors",)"
        << R"("wo_a.weight":"shard-00004.safetensors"}})";
  }

  for (int workers : {1, 4}) {
    st::Checkpoint ck(base.string());
    // Touch Info() to populate headers, then evict mappings before streaming.
    (void)ck.Info("ex15.trellis");
    (void)ck.Info("ex2.trellis");
    (void)ck.Info("ex6.trellis");
    (void)ck.Info("wo_a.weight");
    CHECK(ck.MappedShardCount() == 4u);

    std::vector<uint32_t> dst_k15(t_k15.bytes.size() / 4u, 0);
    std::vector<uint32_t> dst_k2(t_k2.bytes.size() / 4u, 0);
    std::vector<uint32_t> dst_k6(t_k6.bytes.size() / 4u, 0);
    std::vector<uint16_t> dst_emb_bf16(64u * 128u, 0);
    std::vector<float> dst_gate_f32(64u * 128u, 0.0f);
    std::vector<float> dst_wo_s0(32u * 128u, 0.0f);
    std::vector<float> dst_wo_s1(32u * 128u, 0.0f);

    std::vector<Dsv41UploadOp> ops;
    // Deliberately scramble order across shards and offsets.
    ops.push_back(MakeDsv41SliceToF32Op(ck, "wo_a.weight", reinterpret_cast<uint8_t*>(dst_wo_s1.data()), 32u * 128u,
                                        32u * 128u));
    ops.push_back(MakeDsv41ToF32Op(ck, "gate.weight", reinterpret_cast<uint8_t*>(dst_gate_f32.data()), 64u * 128u));
    ops.push_back(MakeDsv41Exl3TrellisOp(ck, "ex6.trellis", reinterpret_cast<uint8_t*>(dst_k6.data()), I, O, 6));
    ops.push_back(MakeDsv41ToBf16Op(ck, "embed.weight", reinterpret_cast<uint8_t*>(dst_emb_bf16.data()), 64u * 128u));
    ops.push_back(MakeDsv41Exl3TrellisOp(ck, "ex2.trellis", reinterpret_cast<uint8_t*>(dst_k2.data()), I, O, 2));
    ops.push_back(MakeDsv41Exl3TrellisOp(ck, "ex15.trellis", reinterpret_cast<uint8_t*>(dst_k15.data()), I, O, 15));
    ops.push_back(MakeDsv41SliceToF32Op(ck, "wo_a.weight", reinterpret_cast<uint8_t*>(dst_wo_s0.data()), 32u * 128u, 0));

    CHECK(!ops[2].StripeIfFits(Dsv41StreamConfig{}.stage_bytes));
    ck.EvictAndReleaseAll();
    CHECK(ck.MappedShardCount() == 0u);

    Dsv41StreamConfig scfg;
    scfg.num_workers = workers;
    scfg.stage_bytes = 4096u;
    scfg.window_bytes = 8192u;
    HostDeviceSink sink;
    const Dsv41StreamStats st_res = ExecuteDsv41StreamPlan(base.string(), ops, scfg, sink);

    CHECK(st_res.staging_bytes == size_t(workers) * 2 * scfg.stage_bytes);
    CHECK(st_res.shards_loaded == 4u);
    CHECK(st_res.ops_completed == ops.size());
    CHECK(st_res.max_open_shard_fds == 1u);
    CHECK(st_res.fadvise_dontneed_calls >= st_res.windows_processed + st_res.shards_loaded);
    CHECK(st_res.bytes_evicted >= st_res.bytes_read);
    CHECK(st_res.large_exl3_strip_ops == 3u);
    CHECK(st_res.staging_bytes == size_t(workers) * 2 * scfg.stage_bytes);

    // Exact byte parity against host EXL3 repacker.
    auto check_repack = [&](const RawTensorSpec& spec, int k, const std::vector<uint32_t>& got) {
      std::vector<uint32_t> ref(spec.bytes.size() / 4u, 0);
      crucible::exl3_host::RepackTrellisToCrucible(spec.bytes.data(), I, O, k, ref.data());
      CHECK(std::memcmp(ref.data(), got.data(), spec.bytes.size()) == 0);
    };
    check_repack(t_k15, 15, dst_k15);
    check_repack(t_k2, 2, dst_k2);
    check_repack(t_k6, 6, dst_k6);

    // Raw BF16 direct copy parity.
    CHECK(std::memcmp(t_bf16.bytes.data(), dst_emb_bf16.data(), t_bf16.bytes.size()) == 0);

    // F16 -> F32 streaming conversion parity.
    for (size_t i = 0; i < 64u * 128u; ++i) {
      uint16_t bits = 0;
      std::memcpy(&bits, t_f16.bytes.data() + i * 2u, 2u);
      const float ref = crucible::exl3_host::HalfBitsToF32(bits);
      CHECK(std::memcmp(&ref, &dst_gate_f32[i], 4u) == 0);
    }

    // Monolithic wo_a.weight 2-slice split parity.
    CHECK(std::memcmp(t_f32.bytes.data(), dst_wo_s0.data(), 32u * 128u * 4u) == 0);
    CHECK(std::memcmp(t_f32.bytes.data() + 32u * 128u * 4u, dst_wo_s1.data(), 32u * 128u * 4u) == 0);
  }

  // Fail-closed checks: I16 rejected by float ops, truncated shard throws, missing shard throws.
  {
    st::Checkpoint ck(base.string());
    std::vector<uint8_t> dummy(64u * 128u * 4u);
    bool threw = false;
    try {
      (void)MakeDsv41ToF32Op(ck, "ex15.trellis", dummy.data(), 128u);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    threw = false;
    try {
      (void)MakeDsv41ToBf16Op(ck, "ex2.trellis", dummy.data(), 128u);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    Dsv41UploadOp bad_op = MakeDsv41ToF32Op(ck, "gate.weight", dummy.data(), 64u * 128u);
    bad_op.shard = "missing-shard.safetensors";
    HostDeviceSink sink;
    threw = false;
    try {
      (void)ExecuteDsv41StreamPlan(base.string(), {bad_op}, {}, sink);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);

    // The stage limit must apply before the first allocation or shard open.
    threw = false;
    try {
      (void)ExecuteDsv41StreamPlan(base.string(), {bad_op}, {4, size_t(32) << 20}, sink);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);

    // Regression H3: default combined host staging (raw + pinned across workers) must stay <= 64 MiB.
    {
      Dsv41UploadOp k5, k6;
      k5.kind = k6.kind = Dsv41UploadOpKind::kExl3Trellis;
      k5.p1 = 2304;
      k5.p2 = 5;
      k6.p1 = 5120;
      k6.p2 = 6;
      CHECK(Dsv41StageBytes({k5, k6}, {}) * 4 * 2 == (size_t(64) << 20));
      bool rejected = false;
      try {
        (void)Dsv41StageBytes({k5, k6}, {4, (size_t(8) << 20) + 1});
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      CHECK(rejected);
    }

    // Regression M6: checked size_t overflow in public op builders.
    {
      bool ovf = false;
      try {
        (void)MakeDsv41ToF32Op(ck, "gate.weight", dummy.data(), std::numeric_limits<size_t>::max() / 2u + 1u);
      } catch (const std::overflow_error&) {
        ovf = true;
      }
      CHECK(ovf);

      ovf = false;
      try {
        (void)MakeDsv41SliceToF32Op(ck, "gate.weight", dummy.data(), 4u, std::numeric_limits<size_t>::max() / 2u + 1u);
      } catch (const std::overflow_error&) {
        ovf = true;
      }
      CHECK(ovf);
    }

    // Regression C3 / M-R2-5: Worker-thread FatalScope propagation must throw FatalError instead of calling std::exit.
    {
      crucible::FatalScope throw_scope(crucible::FatalMode::kThrow);
      struct WorkerFatalSink {
        crucible::FatalMode mode = crucible::CurrentFatalMode();
        std::atomic<int> worker_hits{0};
        void Copy1D(uint8_t*, const uint8_t*, size_t, int worker) {
          crucible::FatalScope s(mode);
          // The caller can otherwise consume all eight operations before a
          // background worker starts. This test requires a fault off-thread.
          if (worker == 0) {
            worker_hits.wait(0);
            return;
          }
          worker_hits.fetch_add(1);
          worker_hits.notify_one();
          crucible::Fatal(crucible::FatalKind::kDevice, 1, "simulated worker device fault");
        }
        void Copy2D(uint8_t*, size_t, const uint8_t*, size_t, size_t, size_t, int worker) {
          Copy1D(nullptr, nullptr, 0, worker);
        }
      } fault_sink;
      std::vector<Dsv41UploadOp> multi_ops;
      for (int i = 0; i < 8; ++i) {
        multi_ops.push_back(MakeDsv41ToF32Op(ck, "gate.weight", dummy.data(), 64u * 128u));
      }
      Dsv41StreamConfig sc;
      sc.num_workers = 4;
      sc.window_bytes = size_t(64) << 20;
      bool caught_fatal = false;
      try {
        (void)ExecuteDsv41StreamPlan(base.string(), multi_ops, sc, fault_sink);
      } catch (const crucible::FatalError&) {
        caught_fatal = true;
      }
      CHECK(caught_fatal);
      CHECK(fault_sink.worker_hits.load() >= 1);
    }

    // Truncate shard-00002 to force fail-closed EOF error.
    fs::resize_file(base / "shard-00002.safetensors", 128);
    Dsv41UploadOp trunc_op = MakeDsv41Exl3TrellisOp(ck, "ex2.trellis", dummy.data(), I, O, 2);
    threw = false;
    try {
      (void)ExecuteDsv41StreamPlan(base.string(), {trunc_op}, {}, sink);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }

  fs::remove_all(base);
  if (g_failures != 0) {
    std::fprintf(stderr, "deepseekv41_stream_loader_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("deepseekv41_stream_loader_test: ALL PASS\n");
  return 0;
}
