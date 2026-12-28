// TDD unit tests for GitHub Issue #69: GLM-5.3-Flash streaming shard loader.
// Verifies:
// 1. st::Checkpoint::EvictAndReleaseAll() unmaps and closes all shards before upload.
// 2. Single-pass shard-then-file-offset streaming order across scrambled multi-shard ops.
// 3. Max open shard fd count <= 1 during upload, POSIX_FADV_DONTNEED eviction per window & shard.
// 4. 100% byte-for-byte parity vs legacy RepackExl3TrellisToCrucible / LoadTensorF32 / HostF32ToF16Bits
//    across K=2.5, K=3.5, K=6 (both fast <=stage path and 2D-strip >stage path), kRawDirect,
//    kToF32, kToF16, kToBf16, and kSplitKvF16, under both 1-worker and 4-worker execution.
// 5. Fail-closed errors on truncated or missing shard files without fd leaks.
// 6. A shard that changed after planning, a wrapped size or a worker fault stops the load before a wrong upload.
#include "../../engine/model/glm5next/stream_loader.h"
#include "../../engine/runtime/fatal.h"

#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace crucible::glm5next;

struct TensorSpec {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void WriteShard(const fs::path& path, const std::vector<TensorSpec>& specs) {
  std::string hdr = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& s = specs[i];
    if (i > 0) hdr += ",";
    hdr += "\"" + s.name + "\":{\"dtype\":\"" + s.dtype + "\",\"shape\":[";
    for (size_t j = 0; j < s.shape.size(); ++j) {
      if (j > 0) hdr += ",";
      hdr += std::to_string(s.shape[j]);
    }
    const uint64_t end = off + s.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  std::ofstream out(path, std::ios::binary);
  assert(out.good());
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& s : specs) {
    if (!s.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
    }
  }
  assert(out.good());
}

void WriteIndex(const fs::path& dir, const std::vector<std::pair<std::string, std::string>>& entries) {
  std::string json = "{\"weight_map\":{";
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i > 0) json += ",";
    json += "\"" + entries[i].first + "\":\"" + entries[i].second + "\"";
  }
  json += "}}";
  std::ofstream out(dir / "model.safetensors.index.json", std::ios::binary);
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  assert(out.good());
}

std::vector<uint8_t> RandBytes(std::mt19937& rng, size_t n) {
  std::vector<uint8_t> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>(rng() & 0xffu);
  return out;
}

std::vector<uint8_t> FloatVecBytes(std::mt19937& rng, size_t n, const std::string& dtype) {
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  if (dtype == "F32") {
    std::vector<uint8_t> out(n * 4);
    for (size_t i = 0; i < n; ++i) {
      float v = dist(rng);
      std::memcpy(out.data() + i * 4, &v, 4);
    }
    return out;
  }
  std::vector<uint8_t> out(n * 2);
  for (size_t i = 0; i < n; ++i) {
    float v = dist(rng);
    uint16_t bits = 0;
    if (dtype == "F16") {
      bits = detail::HostF32ToF16Bits(v);
    } else {
      bits = detail::HostF32ToBf16Bits(v);
    }
    std::memcpy(out.data() + i * 2, &bits, 2);
  }
  return out;
}

// Reference host device-memory sink supporting Copy1D and Copy2D.
struct HostDeviceSink {
  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int /*worker*/) {
    std::memcpy(dst, src, bytes);
  }
  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height,
              int /*worker*/) {
    for (size_t r = 0; r < height; ++r) {
      std::memcpy(dst + r * dpitch, src + r * spitch, width);
    }
  }
};

void TestStreamingParityAndInvariants() {
  const fs::path dir = fs::temp_directory_path() / "glm5next_stream_loader_test_1";
  fs::remove_all(dir);
  fs::create_directories(dir);

  std::mt19937 rng(20261212u);
  // Build 4 shards with diverse tensor types, including large EXL3 matrices (> stage) and small ones (<= stage).
  // K=6 matrix: I=256, O=256 -> A=16, B=16, T=48 dwords (192B) -> 49,152 B (will exceed 16 KiB test stage!)
  const int I6 = 256, O6 = 256;
  const auto tr_k6 = RandBytes(rng, size_t(I6 / 16) * (O6 / 16) * crucible::TileDwords(6) * 4u);
  // K=2.5 matrix: I=128, O=256 -> A=8, B=16, T=20 dwords (80B) -> 10,240 B (<= 16 KiB fast path)
  const int I25 = 128, O25 = 256;
  const auto tr_k25 = RandBytes(rng, size_t(I25 / 16) * (O25 / 16) * crucible::TileDwords(25) * 4u);
  // K=3.5 matrix: I=256, O=128 -> A=16, B=8, T=28 dwords (112B) -> 14,336 B (<= 16 KiB fast path)
  const int I35 = 256, O35 = 128;
  const auto tr_k35 = RandBytes(rng, size_t(I35 / 16) * (O35 / 16) * crucible::TileDwords(35) * 4u);
  // Large raw BF16 embed: 40,960 B (> 16 KiB stage -> tests chunked raw streaming + per-chunk eviction)
  const auto raw_emb = FloatVecBytes(rng, 20480, "BF16");
  // F16/BF16/F32 conversions
  const auto bf16_to_f32 = FloatVecBytes(rng, 5000, "BF16");
  const auto f16_to_f32 = FloatVecBytes(rng, 4096, "F16");
  const auto f32_to_f16 = FloatVecBytes(rng, 6000, "F32");
  const auto bf16_to_f16 = FloatVecBytes(rng, 3000, "BF16");
  const auto f32_to_bf16 = FloatVecBytes(rng, 5000, "F32");
  // SplitKvF16: H=4, Dk=8, Dv=12, R=16 -> [4*(8+12), 16] = [80, 16]
  const int H = 4, Dk = 8, Dv = 12, R = 16;
  const auto kv_f16 = FloatVecBytes(rng, size_t(H) * (Dk + Dv) * R, "F16");
  const auto kv_bf16 = FloatVecBytes(rng, size_t(H) * (Dk + Dv) * R, "BF16");

  WriteShard(dir / "s0.safetensors", {
      {"embed.weight", "BF16", {20480}, raw_emb},
      {"norm_bf16", "BF16", {5000}, bf16_to_f32},
  });
  WriteShard(dir / "s1.safetensors", {
      {"exp25.trellis", "I16", {I25 / 16, O25 / 16, 40}, tr_k25},
      {"kv_f16", "F16", {H * (Dk + Dv), R}, kv_f16},
      {"norm_f16", "F16", {4096}, f16_to_f32},
  });
  WriteShard(dir / "s2.safetensors", {
      {"exp35.trellis", "I16", {I35 / 16, O35 / 16, 56}, tr_k35},
      {"w_f32_to_f16", "F32", {6000}, f32_to_f16},
      {"w_bf16_to_f16", "BF16", {3000}, bf16_to_f16},
  });
  WriteShard(dir / "s3.safetensors", {
      {"w_f32_to_bf16", "F32", {5000}, f32_to_bf16},
      {"lm_head.trellis", "I16", {I6 / 16, O6 / 16, 96}, tr_k6},
      {"kv_bf16", "BF16", {H * (Dk + Dv), R}, kv_bf16},
  });
  WriteIndex(dir, {
      {"embed.weight", "s0.safetensors"}, {"norm_bf16", "s0.safetensors"},
      {"exp25.trellis", "s1.safetensors"}, {"kv_f16", "s1.safetensors"}, {"norm_f16", "s1.safetensors"},
      {"exp35.trellis", "s2.safetensors"}, {"w_f32_to_f16", "s2.safetensors"}, {"w_bf16_to_f16", "s2.safetensors"},
      {"w_f32_to_bf16", "s3.safetensors"}, {"lm_head.trellis", "s3.safetensors"}, {"kv_bf16", "s3.safetensors"},
  });

  // Compute exact legacy reference outputs while checkpoint is mapped.
  st::Checkpoint ck(dir.string());
  std::vector<uint32_t> ref_k6(tr_k6.size() / 4), ref_k25(tr_k25.size() / 4), ref_k35(tr_k35.size() / 4);
  RepackExl3TrellisToCrucible(ck.Data("lm_head.trellis"), I6, O6, 6, ref_k6.data());
  RepackExl3TrellisToCrucible(ck.Data("exp25.trellis"), I25, O25, 25, ref_k25.data());
  RepackExl3TrellisToCrucible(ck.Data("exp35.trellis"), I35, O35, 35, ref_k35.data());
  const auto ref_bf16_f32 = LoadTensorF32(ck, "norm_bf16", 5000);
  const auto ref_f16_f32 = LoadTensorF32(ck, "norm_f16", 4096);
  const auto tmp_f32_f16 = LoadTensorF32(ck, "w_f32_to_f16", 6000);
  std::vector<uint16_t> ref_f32_f16(6000);
  for (size_t i = 0; i < 6000; ++i) ref_f32_f16[i] = detail::HostF32ToF16Bits(tmp_f32_f16[i]);
  const auto tmp_bf16_f16 = LoadTensorF32(ck, "w_bf16_to_f16", 3000);
  std::vector<uint16_t> ref_bf16_f16(3000);
  for (size_t i = 0; i < 3000; ++i) ref_bf16_f16[i] = detail::HostF32ToF16Bits(tmp_bf16_f16[i]);
  const auto tmp_f32_bf16 = LoadTensorF32(ck, "w_f32_to_bf16", 5000);
  std::vector<uint16_t> ref_f32_bf16(5000);
  for (size_t i = 0; i < 5000; ++i) ref_f32_bf16[i] = detail::HostF32ToBf16Bits(tmp_f32_bf16[i]);

  // Verify EvictAndReleaseAll closes all 4 mapped shards BEFORE streaming starts!
  assert(ck.MappedShardCount() == 4);

  // Build intentionally scrambled ops (reverse shard & offset order) to verify shard+offset sorting.
  for (int workers : {1, 4}) {
    std::vector<uint8_t> got_emb(raw_emb.size()), got_k6(tr_k6.size()), got_k25(tr_k25.size()), got_k35(tr_k35.size());
    std::vector<uint8_t> got_bf16_f32(5000 * 4), got_f16_f32(4096 * 4);
    std::vector<uint8_t> got_f32_f16(6000 * 2), got_bf16_f16(3000 * 2), got_f32_bf16(5000 * 2);
    std::vector<uint8_t> got_uk1(size_t(H) * Dk * R * 2), got_uv1(size_t(H) * Dv * R * 2);
    std::vector<uint8_t> got_uk2(size_t(H) * Dk * R * 2), got_uv2(size_t(H) * Dv * R * 2);

    std::vector<Glm5NextUploadOp> ops;
    ops.push_back(MakeSplitKvF16Op(ck, "kv_bf16", got_uk2.data(), got_uv2.data(), H, Dk, Dv, R));
    ops.push_back(MakeExl3TrellisOp(ck, "lm_head.trellis", got_k6.data(), I6, O6, 6));
    ops.push_back(MakeToBf16Op(ck, "w_f32_to_bf16", got_f32_bf16.data(), 5000));
    ops.push_back(MakeToF16Op(ck, "w_bf16_to_f16", got_bf16_f16.data(), 3000));
    ops.push_back(MakeToF16Op(ck, "w_f32_to_f16", got_f32_f16.data(), 6000));
    ops.push_back(MakeExl3TrellisOp(ck, "exp35.trellis", got_k35.data(), I35, O35, 35));
    ops.push_back(MakeToF32Op(ck, "norm_f16", got_f16_f32.data(), 4096));
    ops.push_back(MakeSplitKvF16Op(ck, "kv_f16", got_uk1.data(), got_uv1.data(), H, Dk, Dv, R));
    ops.push_back(MakeExl3TrellisOp(ck, "exp25.trellis", got_k25.data(), I25, O25, 25));
    ops.push_back(MakeToF32Op(ck, "norm_bf16", got_bf16_f32.data(), 5000));
    ops.push_back(MakeRawDirectOp(ck, "embed.weight", got_emb.data(), raw_emb.size()));

    if (workers == 1) {
      ck.EvictAndReleaseAll();
      assert(ck.MappedShardCount() == 0);
    }

    Glm5NextStreamConfig scfg;
    scfg.num_workers = workers;
    scfg.stage_bytes = 16u * 1024u;   // Tiny 16 KiB stage forces chunked raw + 2D-strip EXL3!
    scfg.window_bytes = 32u * 1024u;  // Tiny 32 KiB window forces multi-window fadvise eviction!
    HostDeviceSink sink;
    const Glm5NextStreamStats stats = ExecuteGlm5NextStreamPlan(dir.string(), ops, scfg, sink);

    assert(stats.shards_loaded == 4);
    assert(stats.max_open_shard_fds == 1);
    assert(stats.fadvise_dontneed_calls >= stats.windows_processed + stats.shards_loaded);
    assert(stats.bytes_evicted >= stats.bytes_read);
    assert(stats.large_exl3_strip_ops >= 1);

    assert(got_emb == raw_emb);
    assert(std::memcmp(got_k6.data(), ref_k6.data(), got_k6.size()) == 0);
    assert(std::memcmp(got_k25.data(), ref_k25.data(), got_k25.size()) == 0);
    assert(std::memcmp(got_k35.data(), ref_k35.data(), got_k35.size()) == 0);
    assert(std::memcmp(got_bf16_f32.data(), ref_bf16_f32.data(), got_bf16_f32.size()) == 0);
    assert(std::memcmp(got_f16_f32.data(), ref_f16_f32.data(), got_f16_f32.size()) == 0);
    assert(std::memcmp(got_f32_f16.data(), ref_f32_f16.data(), got_f32_f16.size()) == 0);
    assert(std::memcmp(got_bf16_f16.data(), ref_bf16_f16.data(), got_bf16_f16.size()) == 0);
    assert(std::memcmp(got_f32_bf16.data(), ref_f32_bf16.data(), got_f32_bf16.size()) == 0);
    // Verify SplitKvF16 against direct split
    for (int h = 0; h < H; ++h) {
      const size_t src_off = size_t(h) * (Dk + Dv) * R * 2;
      assert(std::memcmp(got_uk1.data() + size_t(h) * Dk * R * 2, kv_f16.data() + src_off, size_t(Dk) * R * 2) == 0);
      assert(std::memcmp(got_uv1.data() + size_t(h) * Dv * R * 2, kv_f16.data() + src_off + size_t(Dk) * R * 2,
                         size_t(Dv) * R * 2) == 0);
    }
    // Check kv_bf16 conversion head-by-head
    for (int h = 0; h < H; ++h) {
      for (int i = 0; i < Dk * R; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, kv_bf16.data() + (size_t(h) * (Dk + Dv) * R + size_t(i)) * 2, 2);
        const uint16_t exp = detail::HostF32ToF16Bits(detail::Bf16BitsToF32(b));
        uint16_t got = 0;
        std::memcpy(&got, got_uk2.data() + (size_t(h) * Dk * R + size_t(i)) * 2, 2);
        assert(got == exp);
      }
      for (int i = 0; i < Dv * R; ++i) {
        uint16_t b = 0;
        std::memcpy(&b, kv_bf16.data() + (size_t(h) * (Dk + Dv) * R + size_t(Dk) * R + size_t(i)) * 2, 2);
        const uint16_t exp = detail::HostF32ToF16Bits(detail::Bf16BitsToF32(b));
        uint16_t got = 0;
        std::memcpy(&got, got_uv2.data() + (size_t(h) * Dv * R + size_t(i)) * 2, 2);
        assert(got == exp);
      }
    }
  }

  // Fail-closed test: truncated shard must throw std::runtime_error cleanly.
  {
    Glm5NextUploadOp bad;
    bad.shard = "s0.safetensors";
    bad.file_offset = 40960;
    bad.file_bytes = 32768;  // starts before EOF and extends past EOF!
    std::vector<uint8_t> dummy(bad.file_bytes);
    bad.dst = dummy.data();
    bad.dst_bytes = bad.file_bytes;
    bad.kind = Glm5NextUploadOpKind::kRawDirect;
    HostDeviceSink sink;
    bool threw = false;
    try {
      ExecuteGlm5NextStreamPlan(dir.string(), {bad}, Glm5NextStreamConfig{1, 16384, 32768}, sink);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // Fail-closed test: missing shard must throw std::runtime_error cleanly.
  {
    Glm5NextUploadOp bad;
    bad.shard = "missing.safetensors";
    bad.file_offset = 0;
    bad.file_bytes = 16;
    std::vector<uint8_t> dummy(16);
    bad.dst = dummy.data();
    bad.dst_bytes = 16;
    bad.kind = Glm5NextUploadOpKind::kRawDirect;
    HostDeviceSink sink;
    bool threw = false;
    try {
      ExecuteGlm5NextStreamPlan(dir.string(), {bad}, Glm5NextStreamConfig{1, 16384, 32768}, sink);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  fs::remove_all(dir);
}

void TestRejectI16InFloatOpsAndChunkedConvertEviction() {
  const fs::path dir = fs::temp_directory_path() / ("glm5_stream_hardening_" + std::to_string(getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);

  // Build shard with an I16 tensor and large BF16 / F32 tensors exceeding 4096 B min stage_bytes.
  std::vector<uint8_t> i16_bytes(64, 0);
  const size_t n_large = 8192;  // 16384 B in BF16, 32768 B in F32 (exceeds 4096 B min stage_bytes).
  std::vector<uint8_t> large_bf16(n_large * 2u);
  std::vector<uint8_t> large_f32(n_large * 4u);
  for (size_t i = 0; i < n_large; ++i) {
    const float v = static_cast<float>(i % 97) * 0.03125f - 1.5f;
    const uint16_t b = detail::HostF32ToBf16Bits(v);
    std::memcpy(large_bf16.data() + i * 2u, &b, 2u);
    std::memcpy(large_f32.data() + i * 4u, &v, 4u);
  }
  const int H = 8, Dk = 16, Dv = 16, R = 16;  // 2048 B/head -> 16384 B total (4 chunks at 4096 B stage).
  std::vector<uint8_t> large_kv_f32(size_t(H) * size_t(Dk + Dv) * size_t(R) * 4u);
  for (size_t i = 0; i < size_t(H) * size_t(Dk + Dv) * size_t(R); ++i) {
    const float v = static_cast<float>(i % 53) * 0.0625f - 1.25f;
    std::memcpy(large_kv_f32.data() + i * 4u, &v, 4u);
  }

  WriteShard(dir / "s0.safetensors", {
      {"bad.i16", "I16", {32}, i16_bytes},
      {"big.bf16", "BF16", {static_cast<int64_t>(n_large)}, large_bf16},
      {"big.f32", "F32", {static_cast<int64_t>(n_large)}, large_f32},
      {"big.kv_f32", "F32", {H, Dk + Dv, R}, large_kv_f32},
  });
  WriteIndex(dir, {
      {"bad.i16", "s0.safetensors"},
      {"big.bf16", "s0.safetensors"},
      {"big.f32", "s0.safetensors"},
      {"big.kv_f32", "s0.safetensors"},
  });

  st::Checkpoint ck(dir.string());
  std::vector<uint8_t> dummy(128);
  auto expect_reject_i16 = [&](auto fn) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  };
  expect_reject_i16([&] { return MakeToF32Op(ck, "bad.i16", dummy.data(), 32); });
  expect_reject_i16([&] { return MakeToF16Op(ck, "bad.i16", dummy.data(), 32); });
  expect_reject_i16([&] { return MakeToBf16Op(ck, "bad.i16", dummy.data(), 32); });
  expect_reject_i16([&] { return MakeSplitKvF16Op(ck, "bad.i16", dummy.data(), dummy.data(), 1, 2, 2, 8); });

  // Verify large dtype-converting ops emit per-chunk POSIX_FADV_DONTNEED and match byte-for-byte.
  std::vector<uint8_t> dst_f32(n_large * 4u, 0);
  std::vector<uint8_t> dst_f16(n_large * 2u, 0);
  std::vector<uint8_t> dst_bf16(n_large * 2u, 0);
  std::vector<uint8_t> dst_uk(size_t(H) * size_t(Dk) * size_t(R) * 2u, 0);
  std::vector<uint8_t> dst_uv(size_t(H) * size_t(Dv) * size_t(R) * 2u, 0);
  std::vector<Glm5NextUploadOp> ops;
  ops.push_back(MakeToF32Op(ck, "big.bf16", dst_f32.data(), n_large));
  ops.push_back(MakeToF16Op(ck, "big.bf16", dst_f16.data(), n_large));
  ops.push_back(MakeToBf16Op(ck, "big.f32", dst_bf16.data(), n_large));
  ops.push_back(MakeSplitKvF16Op(ck, "big.kv_f32", dst_uk.data(), dst_uv.data(), H, Dk, Dv, R));
  ck.EvictAndReleaseAll();

  HostDeviceSink sink;
  const auto stats = ExecuteGlm5NextStreamPlan(dir.string(), ops, Glm5NextStreamConfig{2, 4096, 8192}, sink);
  // Expect per-chunk fadvise evictions: kToF32 (8), kToF16 (4), kToBf16 (8), kSplitKvF16 (4) + windows + shard.
  assert(stats.fadvise_dontneed_calls >= 24u);
  assert(stats.bytes_evicted >= stats.bytes_read);
  for (size_t i = 0; i < n_large; ++i) {
    uint16_t b = 0;
    std::memcpy(&b, large_bf16.data() + i * 2u, 2u);
    const float exp_f = detail::Bf16BitsToF32(b);
    float got_f = 0.0f;
    std::memcpy(&got_f, dst_f32.data() + i * 4u, 4u);
    assert(got_f == exp_f);
    uint16_t got_h = 0;
    std::memcpy(&got_h, dst_f16.data() + i * 2u, 2u);
    assert(got_h == detail::HostF32ToF16Bits(exp_f));
    float src_f = 0.0f;
    std::memcpy(&src_f, large_f32.data() + i * 4u, 4u);
    uint16_t got_bf = 0;
    std::memcpy(&got_bf, dst_bf16.data() + i * 2u, 2u);
    assert(got_bf == detail::HostF32ToBf16Bits(src_f));
  }
  for (int h = 0; h < H; ++h) {
    for (int i = 0; i < Dk * R; ++i) {
      float v = 0.0f;
      std::memcpy(&v, large_kv_f32.data() + (size_t(h) * (Dk + Dv) * R + size_t(i)) * 4u, 4u);
      uint16_t got = 0;
      std::memcpy(&got, dst_uk.data() + (size_t(h) * Dk * R + size_t(i)) * 2u, 2u);
      assert(got == detail::HostF32ToF16Bits(v));
    }
    for (int i = 0; i < Dv * R; ++i) {
      float v = 0.0f;
      std::memcpy(&v, large_kv_f32.data() + (size_t(h) * (Dk + Dv) * R + size_t(Dk) * R + size_t(i)) * 4u, 4u);
      uint16_t got = 0;
      std::memcpy(&got, dst_uv.data() + (size_t(h) * Dv * R + size_t(i)) * 2u, 2u);
      assert(got == detail::HostF32ToF16Bits(v));
    }
  }

  fs::remove_all(dir);
}

struct CountingSink : HostDeviceSink {
  std::atomic<int> copies{0};
  void Copy1D(uint8_t* dst, const uint8_t* src, size_t bytes, int worker) {
    copies.fetch_add(1);
    HostDeviceSink::Copy1D(dst, src, bytes, worker);
  }
  void Copy2D(uint8_t* dst, size_t dpitch, const uint8_t* src, size_t spitch, size_t width, size_t height,
              int worker) {
    copies.fetch_add(1);
    HostDeviceSink::Copy2D(dst, dpitch, src, spitch, width, height, worker);
  }
};

template <class Fn>
bool Throws(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

fs::path FreshDir(const char* name) {
  const fs::path dir = fs::temp_directory_path() / (std::string(name) + "_" + std::to_string(getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  return dir;
}

// SEC-17: a plan is valid only for the shard files that supplied its offsets. No byte may reach the device from another
// inode, another size or a file that is not regular.
void TestShardIdentity() {
  const fs::path dir = FreshDir("glm5_stream_identity");
  const fs::path shard = dir / "s0.safetensors";
  constexpr size_t kBytes = 4096;
  const std::vector<uint8_t> a(kBytes, 0x11), b(kBytes, 0x22);
  const auto write = [&](const fs::path& path, const std::vector<uint8_t>& bytes) {
    WriteShard(path, {{"w", "F32", {int64_t(kBytes / 4)}, bytes}});
  };
  std::vector<uint8_t> got(kBytes);
  const auto plan = [&] {
    st::Checkpoint ck(dir.string());
    return std::vector<Glm5NextUploadOp>{MakeRawDirectOp(ck, "w", got.data(), kBytes)};
  };
  const auto accepts = [&](const std::vector<Glm5NextUploadOp>& ops) {
    CountingSink sink;
    const bool threw =
        Throws([&] { ExecuteGlm5NextStreamPlan(dir.string(), ops, Glm5NextStreamConfig{1, 4096, 4096}, sink); });
    assert(threw == (sink.copies == 0));
    return !threw;
  };
  WriteIndex(dir, {{"w", "s0.safetensors"}});

  write(shard, a);
  const auto first = plan();
  assert(accepts(first) && got == a);
  write(dir / "next", b);
  fs::rename(dir / "next", shard);  // same name and size, another inode
  assert(!accepts(first));

  auto mixed = plan();
  assert(accepts(mixed) && got == b);
  mixed.push_back(first[0]);
  assert(!accepts(mixed));  // two identities for one shard

  const auto second = plan();
  std::ofstream(shard, std::ios::app) << 'x';  // same inode, another size
  assert(!accepts(second));

  const auto third = plan();
  fs::remove(shard);
  assert(mkfifo(shard.c_str(), 0600) == 0);
  assert(!accepts(third));

  // A Hugging Face snapshot links each shard to a blob. The blob is the identity.
  fs::remove(shard);
  write(dir / "blob_a", a);
  write(dir / "blob_b", b);
  fs::create_symlink("blob_a", shard);
  const auto linked = plan();
  assert(accepts(linked) && got == a);
  fs::remove(shard);
  fs::create_symlink("blob_b", shard);
  assert(!accepts(linked));
  fs::remove_all(dir);
}

// SEC-17: the loader takes the shard identities before validation, compares them after it, and gives them to the
// executor. A swap in any of the intervals stops the load.
void TestValidatedShardMap() {
  const fs::path dir = FreshDir("glm5_stream_map");
  const fs::path shard = dir / "s0.safetensors";
  const auto write = [&](const fs::path& path, uint8_t value) {
    WriteShard(path, {{"w", "F32", {16}, std::vector<uint8_t>(64, value)}});
  };
  const auto swap = [&](uint8_t value) {
    write(dir / "next", value);
    fs::rename(dir / "next", shard);
  };
  WriteIndex(dir, {{"w", "s0.safetensors"}});
  write(shard, 1);
  const st::Checkpoint index(dir.string());
  const auto shards = CaptureGlm5NextShards(index);
  assert(shards.size() == 1 && shards.at("s0.safetensors").valid);
  RequireUnchangedGlm5NextShards(index, shards);

  std::vector<uint8_t> got(64);
  const auto execute = [&](const std::vector<Glm5NextUploadOp>& ops, const Glm5NextShardIdentityMap& expected) {
    CountingSink sink;
    stream_detail::DefaultStageProvider* const default_stages = nullptr;
    const bool threw = Throws([&] {
      ExecuteGlm5NextStreamPlan(dir.string(), ops, Glm5NextStreamConfig{1, 4096, 4096}, sink, default_stages, &expected);
    });
    assert(threw == (sink.copies == 0));
    return !threw;
  };
  const auto plan = [&] {
    st::Checkpoint ck(dir.string());
    return std::vector<Glm5NextUploadOp>{MakeRawDirectOp(ck, "w", got.data(), got.size())};
  };
  assert(execute(plan(), shards) && got[0] == 1);
  assert(!execute(plan(), {}));  // validation did not see this shard
  swap(2);
  assert(Throws([&] { RequireUnchangedGlm5NextShards(index, shards); }));
  assert(!execute(plan(), shards));  // the plan agrees with the new file, the validation does not

  fs::remove(shard);
  write(shard, 3);
  const auto deleted = CaptureGlm5NextShards(index);
  fs::remove(shard);  // ext4 gives the lowest free inode number to the next file
  write(shard, 4);
  assert(Throws([&] { RequireUnchangedGlm5NextShards(index, deleted); }));
  assert(!execute(plan(), deleted));

  fs::remove(shard);
  assert(!CaptureGlm5NextShards(index).at("s0.safetensors").valid);
  assert(Throws([&] { RequireUnchangedGlm5NextShards(index, shards); }));
  assert(mkfifo(shard.c_str(), 0600) == 0);
  assert(Throws([&] { CaptureGlm5NextShards(index); }));
  fs::remove_all(dir);
}

// GLM5-FATAL-06: a device fault on an upload worker must follow the fatal mode of the caller. The sink has no scope.
void TestWorkerFatalMode() {
  const fs::path dir = FreshDir("glm5_stream_fatal");
  WriteShard(dir / "s0.safetensors", {{"w", "F32", {16}, std::vector<uint8_t>(64)}});
  WriteIndex(dir, {{"w", "s0.safetensors"}});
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
    void Copy2D(uint8_t*, size_t, const uint8_t*, size_t, size_t, size_t, int worker) { Copy1D(nullptr, nullptr, 0, worker); }
  } sink;
  st::Checkpoint ck(dir.string());
  std::vector<uint8_t> dst(64);
  const std::vector<Glm5NextUploadOp> ops(8, MakeRawDirectOp(ck, "w", dst.data(), dst.size()));
  const crucible::FatalScope scope(crucible::FatalMode::kThrow);
  bool caught = false;
  try {
    ExecuteGlm5NextStreamPlan(dir.string(), ops, Glm5NextStreamConfig{4, 4096, 4096}, sink);
  } catch (const crucible::FatalError& e) {
    caught = e.Kind() == crucible::FatalKind::kDevice;
  }
  assert(caught && sink.faults > 0);
  fs::remove_all(dir);
}

// API-OVF-08: builders and the executor reject dimensions and byte ranges whose products wrap.
void TestCheckedUploadRanges() {
  const fs::path dir = FreshDir("glm5_stream_checked");
  constexpr size_t kWrap = std::numeric_limits<size_t>::max() / 2 + 1;  // times 2 bytes is 0
  WriteShard(dir / "s0.safetensors", {
      {"half", "BF16", {8}, std::vector<uint8_t>(16)},
      {"t4", "I16", {16, 16, 64}, std::vector<uint8_t>(256 * 128)},
      {"t9", "I16", {8, 8, 144}, std::vector<uint8_t>(64 * 288)},
      {"t_u8", "U8", {8, 8, 128}, std::vector<uint8_t>(64 * 128)},
      {"kv", "F16", {80}, std::vector<uint8_t>(160)},
  });
  WriteIndex(dir, {{"half", "s0.safetensors"}, {"t4", "s0.safetensors"}, {"t9", "s0.safetensors"},
                   {"t_u8", "s0.safetensors"}, {"kv", "s0.safetensors"}});
  st::Checkpoint ck(dir.string());
  std::vector<uint8_t> dst(1 << 16);
  uint8_t* const out = dst.data();
  assert(Throws([&] { MakeToF32Op(ck, "half", out, kWrap + 8); }));
  assert(Throws([&] { MakeToF16Op(ck, "half", out, kWrap + 8); }));
  assert(Throws([&] { MakeToBf16Op(ck, "half", out, kWrap + 8); }));
  assert(!Throws([&] { MakeExl3TrellisOp(ck, "t4", out, 256, 256, 4); }));
  assert(Throws([&] { MakeExl3TrellisOp(ck, "t4", out, -256, -256, 4); }));
  assert(Throws([&] { MakeExl3TrellisOp(ck, "t4", out, 128, 512, 4); }));  // same bytes, another shape
  assert(Throws([&] { MakeExl3TrellisOp(ck, "t9", out, 128, 128, 9); }));
  assert(Throws([&] { MakeExl3TrellisOp(ck, "t_u8", out, 128, 128, 4); }));
  assert(Throws([&] { MakeSplitKvF16Op(ck, "kv", out, out, -4, -10, -10, 1); }));
  assert(Throws([&] { MakeSplitKvF16Op(ck, "kv", out, out, 1, std::numeric_limits<int>::max(), 1, 1); }));

  // A valid first operation must not reach the device when a later one is invalid.
  const auto good = MakeToF32Op(ck, "half", out, 8);
  const auto rejects = [&](auto mutate) {
    std::vector<Glm5NextUploadOp> ops{good, good};
    mutate(ops[1]);
    CountingSink sink;
    const bool threw =
        Throws([&] { ExecuteGlm5NextStreamPlan(dir.string(), ops, Glm5NextStreamConfig{1, 4096, 4096}, sink); });
    return threw && sink.copies == 0;
  };
  assert(rejects([](auto& op) { op.file_offset = std::numeric_limits<uint64_t>::max() - 8; }));
  assert(rejects([](auto& op) { op.elems = 1 << 20; }));
  assert(rejects([](auto& op) { op.dst_bytes = 8; }));
  assert(rejects([](auto& op) { op.kind = Glm5NextUploadOpKind::kExl3Trellis, op.p0 = op.p1 = -128, op.p2 = 4; }));
  assert(rejects([](auto& op) { op.kind = Glm5NextUploadOpKind::kSplitKvF16, op.p0 = -1, op.p1 = -8, op.p3 = 1; }));
  fs::remove_all(dir);
}

}  // namespace

int main() {
  TestShardIdentity();
  TestValidatedShardMap();
  TestWorkerFatalMode();
  TestCheckedUploadRanges();
  TestStreamingParityAndInvariants();
  TestRejectI16InFloatOpsAndChunkedConvertEviction();
  std::puts("test_glm5next_stream_loader: ok");
  return 0;
}
