// Host C++20 TDD unit tests for Inkling 2 Mini DSpark MTP drafter:
// geometry & 1M KV sizing, config.json mtp_config parser, fail-closed 54-tensor pack validator
// (dense BF16/F16/F32 and EXL3 mul1), and exact CPU oracle (WarmMtpContext + ProposeMtpBlock).
#include "../../engine/model/inkling2/cpu_forward.h"
#include "../../engine/model/inkling2/mtp_cpu_forward.h"
#include "../../engine/model/inkling2/mtp_geometry.h"
#include "../../engine/model/inkling2/mtp_pack.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::inkling2;

static int g_failures = 0;

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

#define CHECK_THROWS(expr)                                                                       \
  do {                                                                                           \
    bool threw = false;                                                                          \
    try {                                                                                        \
      (void)(expr);                                                                              \
    } catch (const std::exception&) {                                                            \
      threw = true;                                                                              \
    }                                                                                            \
    if (!threw) {                                                                                \
      std::fprintf(stderr, "FAIL %s:%d: expected exception for %s\n", __FILE__, __LINE__, #expr); \
      ++g_failures;                                                                              \
    }                                                                                            \
  } while (0)

struct TensorBlob {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

static uint16_t F32ToBf16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return uint16_t(u >> 16);
}

static TensorBlob MakeF32Blob(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.05f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  std::vector<float> vals(n);
  uint32_t s = seed ? seed : 1u;
  for (size_t i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
    vals[i] = (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * scale;
  }
  TensorBlob b{"F32", shape, std::vector<uint8_t>(n * sizeof(float))};
  std::memcpy(b.bytes.data(), vals.data(), b.bytes.size());
  return b;
}

static TensorBlob MakeBf16Blob(const std::vector<int64_t>& shape, uint32_t seed, float scale = 0.05f) {
  const auto f32 = MakeF32Blob(shape, seed, scale);
  const size_t n = f32.bytes.size() / sizeof(float);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  for (size_t i = 0; i < n; ++i) {
    float v = 0.0f;
    std::memcpy(&v, f32.bytes.data() + i * 4, 4);
    uint16_t bf = F32ToBf16(v);
    std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  }
  return b;
}

static TensorBlob MakeConstBf16Blob(const std::vector<int64_t>& shape, float val) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  TensorBlob b{"BF16", shape, std::vector<uint8_t>(n * 2)};
  uint16_t bf = F32ToBf16(val);
  for (size_t i = 0; i < n; ++i) std::memcpy(b.bytes.data() + i * 2, &bf, 2);
  return b;
}

static void WriteSafetensors(const fs::path& path, const std::map<std::string, TensorBlob>& tensors,
                             bool write_index = true) {
  std::string hdr = "{";
  std::string wmap = "{\"weight_map\":{";
  const std::string fname = path.filename().string();
  size_t offset = 0;
  bool first = true;
  for (const auto& [name, blob] : tensors) {
    if (!first) {
      hdr += ",";
      wmap += ",";
    }
    first = false;
    const size_t end = offset + blob.bytes.size();
    hdr += "\"" + name + "\":{\"dtype\":\"" + blob.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < blob.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(blob.shape[i]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(end) + "]}";
    wmap += "\"" + name + "\":\"" + fname + "\"";
    offset = end;
  }
  hdr += "}";
  wmap += "}}";
  std::ofstream out(path, std::ios::binary);
  const uint64_t hdr_len = uint64_t(hdr.size());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, blob] : tensors) {
    if (!blob.bytes.empty()) {
      out.write(reinterpret_cast<const char*>(blob.bytes.data()), std::streamsize(blob.bytes.size()));
    }
  }
  if (write_index) {
    std::ofstream idx(path.parent_path() / "model.safetensors.index.json", std::ios::binary);
    idx << wmap;
  }
}

static void AddExl3Linear(std::map<std::string, TensorBlob>& t, const std::string& prefix, int in_dim, int out_dim,
                          int k, uint32_t marker = kExl3Mul1Marker) {
  const int64_t ti = in_dim / 16;
  const int64_t to = out_dim / 16;
  const int64_t tw = int64_t(k) * 16;
  t[prefix + ".trellis"] = TensorBlob{"I16", {ti, to, tw}, std::vector<uint8_t>(size_t(ti * to * tw * 2), 0)};
  t[prefix + ".suh"] = TensorBlob{"F16", {in_dim}, std::vector<uint8_t>(size_t(in_dim * 2), 0)};
  t[prefix + ".svh"] = TensorBlob{"F16", {out_dim}, std::vector<uint8_t>(size_t(out_dim * 2), 0)};
  TensorBlob m{"I32", {}, std::vector<uint8_t>(4)};
  std::memcpy(m.bytes.data(), &marker, 4);
  t[prefix + ".mul1"] = std::move(m);
}

static std::map<std::string, TensorBlob> BuildSyntheticDenseMtp(const Inkling2MtpGeometry& g, bool exl3 = false) {
  std::map<std::string, TensorBlob> t;
  const int d = g.hidden;
  const int qd = g.q_heads * g.head_dim;
  const int kvd = g.kv_heads * g.head_dim;
  const int inter = g.intermediate;
  const int r = g.markov_rank;

  t["fuse_weight"] = MakeBf16Blob({g.layers + 1, g.num_taps}, 11, 0.2f);
  t["mask_embed"] = MakeBf16Blob({d}, 12, 0.1f);
  t["norm.weight"] = MakeConstBf16Blob({d}, 1.0f);

  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = "layers." + std::to_string(l) + ".";
    const uint32_t seed = uint32_t(100 + l * 31);
    t[lp + "input_layernorm.weight"] = MakeConstBf16Blob({d}, 1.0f);
    t[lp + "dflare_norm.weight"] = MakeConstBf16Blob({d}, 1.0f);
    t[lp + "post_attention_layernorm.weight"] = MakeConstBf16Blob({d}, 1.0f);
    t[lp + "self_attn.q_norm.weight"] = MakeConstBf16Blob({g.head_dim}, 1.0f);
    t[lp + "self_attn.k_norm.weight"] = MakeConstBf16Blob({g.head_dim}, 1.0f);
    t[lp + "self_attn.k_norm_ctx.weight"] = MakeConstBf16Blob({g.head_dim}, 1.0f);
    if (exl3) {
      AddExl3Linear(t, lp + "self_attn.q_proj", d, qd, 8);
      AddExl3Linear(t, lp + "self_attn.k_proj", d, kvd, 8);
      AddExl3Linear(t, lp + "self_attn.v_proj", d, kvd, 8);
      AddExl3Linear(t, lp + "self_attn.o_proj", qd, d, 8);
      AddExl3Linear(t, lp + "self_attn.k_proj_ctx", d, kvd, 8);
      AddExl3Linear(t, lp + "self_attn.v_proj_ctx", d, kvd, 8);
      AddExl3Linear(t, lp + "mlp.gate_proj", d, inter, 6);
      AddExl3Linear(t, lp + "mlp.up_proj", d, inter, 6);
      AddExl3Linear(t, lp + "mlp.down_proj", inter, d, 6);
    } else {
      t[lp + "self_attn.q_proj.weight"] = MakeBf16Blob({qd, d}, seed + 1);
      t[lp + "self_attn.k_proj.weight"] = MakeBf16Blob({kvd, d}, seed + 2);
      t[lp + "self_attn.v_proj.weight"] = MakeBf16Blob({kvd, d}, seed + 3);
      t[lp + "self_attn.o_proj.weight"] = MakeBf16Blob({d, qd}, seed + 4);
      t[lp + "self_attn.k_proj_ctx.weight"] = MakeBf16Blob({kvd, d}, seed + 5);
      t[lp + "self_attn.v_proj_ctx.weight"] = MakeBf16Blob({kvd, d}, seed + 6);
      t[lp + "mlp.gate_proj.weight"] = MakeBf16Blob({inter, d}, seed + 7);
      t[lp + "mlp.up_proj.weight"] = MakeBf16Blob({inter, d}, seed + 8);
      t[lp + "mlp.down_proj.weight"] = MakeBf16Blob({d, inter}, seed + 9);
    }
  }

  t["markov_head.dflare_norm.weight"] = MakeConstBf16Blob({d}, 1.0f);
  t["markov_head.markov_w1.weight"] = MakeBf16Blob({g.vocab, r}, 501, 0.1f);
  t["markov_head.rnn_proj.weight"] = MakeBf16Blob({g.RnnProjOutDim(), g.RnnProjInDim()}, 502, 0.05f);
  t["markov_head.rnn_proj.bias"] = MakeBf16Blob({g.RnnProjOutDim()}, 503, 0.02f);
  t["markov_head.hidden_out.weight"] = MakeBf16Blob({d, r}, 504, 0.05f);
  t["markov_head.hidden_out.bias"] = MakeBf16Blob({d}, 505, 0.02f);
  return t;
}

static void TestMtpGeometryAndSizing() {
  CHECK(kInkling2MiniMtp.IsValid());
  CHECK(kInkling2TinyMtp.IsValid());
  CHECK(kInkling2MiniMtp.SlidingLayers() == 2);
  CHECK(kInkling2MiniMtp.FullLayers() == 1);
  CHECK(kInkling2MiniMtp.IsLocalLayer(0));
  CHECK(!kInkling2MiniMtp.IsLocalLayer(1));
  CHECK(kInkling2MiniMtp.IsLocalLayer(2));
  CHECK(kInkling2MiniMtp.RnnProjInDim() == 5120);
  CHECK(kInkling2MiniMtp.RnnProjOutDim() == 768);
  CHECK(MtpFixedSwaKvBytes(kInkling2MiniMtp) == (8ULL << 20));
  CHECK(MtpTokenFullKvBytes(kInkling2MiniMtp) == 4096ULL);
  // M1 regression: ctx < sliding_window clamps SWA capacity to ctx.
  CHECK(MtpTotalStreamBytes(kInkling2MiniMtp, 512) == (4ULL << 20) + (2ULL << 20));
  CHECK(MtpTotalStreamBytes(kInkling2MiniMtp, 32768) == (8ULL << 20) + (128ULL << 20));
  CHECK(MtpTotalStreamBytes(kInkling2MiniMtp, 1048576) == (8ULL << 20) + (4ULL << 30));
  CHECK(ValidateMtpAgainstTarget(kInkling2MiniMtp, kInkling2Mini));
  CHECK(ValidateMtpAgainstTarget(kInkling2TinyMtp, kInkling2Tiny));

  // H4 regression: extreme valid dimensions saturate instead of wrapping uint64_t to 0.
  Inkling2MtpGeometry huge = kInkling2MiniMtp;
  huge.layers = 8;
  huge.num_local_layers = 4;
  huge.local_layer_ids = {0, 1, 2, 3, 0, 0, 0, 0};
  huge.q_heads = 1 << 29;
  huge.kv_heads = 1 << 29;
  huge.head_dim = 2;
  huge.sliding_window = 1 << 30;
  CHECK(huge.IsValid());
  CHECK(MtpFixedSwaKvBytes(huge) == std::numeric_limits<uint64_t>::max());
  CHECK(MtpTotalStreamBytes(huge, 1 << 30) == std::numeric_limits<uint64_t>::max());

  auto bad = kInkling2MiniMtp;
  bad.block_size = 1;
  CHECK(!bad.IsValid());
  bad = kInkling2MiniMtp;
  bad.block_size = 65;
  CHECK(!bad.IsValid());
  bad = kInkling2MiniMtp;
  bad.head_dim = 127;
  CHECK(!bad.IsValid());
  bad = kInkling2MiniMtp;
  bad.rope_theta = 0.0f;
  CHECK(!bad.IsValid());
  bad = kInkling2MiniMtp;
  bad.target_layer_ids[3] = 49;  // > LogicalApps() = 48
  CHECK(!ValidateMtpAgainstTarget(bad, kInkling2Mini));
}

static void TestParseMtpConfigJson(const fs::path& tmp) {
  const fs::path good = tmp / "good_config.json";
  {
    std::ofstream out(good);
    out << R"({
      "model_type": "inkling2_loop",
      "text_config": {"vocab_size": 201024, "unpadded_vocab_size": 200058},
      "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]
      }
    })";
  }
  const Inkling2MtpGeometry parsed = ParseMtpConfigJson(good.string());
  CHECK(parsed == kInkling2MiniMtp);
  // A repeated object or field must not inherit settings from an earlier occurrence.
  std::ifstream input(good);
  const std::string config((std::istreambuf_iterator<char>(input)), {});
  for (const std::string key : {"mtp_config", "block_size"}) {
    std::string duplicate = config;
    const std::string field = "\"" + key + "\"";
    duplicate.insert(duplicate.find(field), field + (key == "mtp_config" ? ":{}," : ":2,"));
    const fs::path path = tmp / "duplicate.json";
    std::ofstream(path) << duplicate;
    CHECK_THROWS(ParseMtpConfigJson(path.string()));
  }

  const fs::path bad_type = tmp / "bad_markov.json";
  {
    std::ofstream out(bad_type);
    out << R"({"model_type":"inkling2_loop","mtp_config":{"markov_head_type":"linear"}})";
  }
  CHECK_THROWS(ParseMtpConfigJson(bad_type.string()));

  const fs::path missing = tmp / "no_mtp.json";
  {
    std::ofstream out(missing);
    out << R"({"model_type":"inkling2_loop"})";
  }
  CHECK_THROWS(ParseMtpConfigJson(missing.string()));

  // H4 regression: out-of-int32 JSON integers must fail closed rather than silently wrap modulo 2^32.
  const fs::path trunc = tmp / "trunc_mtp.json";
  {
    std::ofstream out(trunc);
    out << R"({
      "model_type": "inkling2_loop",
      "text_config": {"vocab_size": 201024, "unpadded_vocab_size": 200058},
      "mtp_config": {
        "hidden_size": 4294969600,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [4294967296, 2],
        "sliding_window_size": 1024,
        "block_size": 4294967304,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [4294967301, 23, 41, 48]
      }
    })";
  }
  CHECK_THROWS(ParseMtpConfigJson(trunc.string()));

  // IMH-07: explicit non-positive vocab sizes and duplicate top-level / text_config keys must fail closed.
  auto write_and_reject = [&](const std::string& name, const std::string& json) {
    const fs::path p = tmp / name;
    std::ofstream out(p, std::ios::binary);
    out << json;
    out.close();
    CHECK_THROWS(ParseMtpConfigJson(p.string()));
  };
  const std::string base_mtp = R"({
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]
      })";
  auto with_mtp_extra = [&](const std::string& extra) {
    std::string m = base_mtp;
    m.insert(1, extra + ",");
    return std::string(R"({"model_type":"inkling2_loop","text_config":{"vocab_size":201024,"unpadded_vocab_size":200058},"mtp_config":)") +
           m + "}";
  };
  write_and_reject("mtp_vocab_zero.json", with_mtp_extra(R"("vocab_size":0)"));
  write_and_reject("mtp_vocab_neg.json", with_mtp_extra(R"("vocab_size":-1)"));
  write_and_reject("mtp_unpadded_neg.json", with_mtp_extra(R"("unpadded_vocab_size":-5)"));
  write_and_reject("mtp_unpadded_zero.json", with_mtp_extra(R"("unpadded_vocab_size":0)"));
  write_and_reject(
      "text_unpadded_zero.json",
      std::string(R"({"model_type":"inkling2_loop","text_config":{"vocab_size":201024,"unpadded_vocab_size":0},"mtp_config":)") +
          base_mtp + "}");
  write_and_reject(
      "dup_text_config.json",
      std::string(
          R"({"model_type":"inkling2_loop","text_config":{"vocab_size":100},"text_config":{"vocab_size":201024,"unpadded_vocab_size":200058},"mtp_config":)") +
          base_mtp + "}");
  write_and_reject(
      "dup_top_vocab.json",
      std::string(R"({"model_type":"inkling2_loop","vocab_size":100,"vocab_size":201024,"unpadded_vocab_size":200058,"mtp_config":)") +
          base_mtp + "}");
  write_and_reject(
      "dup_text_vocab.json",
      std::string(
          R"({"model_type":"inkling2_loop","text_config":{"vocab_size":100,"vocab_size":201024,"unpadded_vocab_size":200058},"mtp_config":)") +
          base_mtp + "}");

  // IMH-04: oversized >1 MiB config fails, HF snapshot symlink succeeds, FIFO fails without blocking.
  {
    const fs::path big = tmp / "big_config.json";
    std::ofstream out(big, std::ios::binary);
    out << std::string((1ULL << 20) + 16, ' ');
    out.close();
    CHECK_THROWS(ParseMtpConfigJson(big.string()));
  }
  {
    const fs::path blobs = tmp / "blobs";
    const fs::path snap = tmp / "snapshots" / "rev1";
    fs::create_directories(blobs);
    fs::create_directories(snap);
    fs::copy_file(good, blobs / "cfg_blob", fs::copy_options::overwrite_existing);
    const fs::path sym_cfg = snap / "config.json";
    fs::create_symlink("../../blobs/cfg_blob", sym_cfg);
    CHECK(ParseMtpConfigJson(sym_cfg.string()) == kInkling2MiniMtp);
  }
  {
    const fs::path fifo = tmp / "fifo_config.json";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
    ::alarm(10);
    CHECK_THROWS(ParseMtpConfigJson(fifo.string()));
    ::alarm(0);
  }
}

static void TestValidateMtpPack(const fs::path& tmp) {
  const auto& g = kInkling2TinyMtp;
  // Dense 54-tensor mtp.safetensors
  const fs::path dense_dir = tmp / "mtp_dense";
  fs::create_directories(dense_dir);
  auto tensors = BuildSyntheticDenseMtp(g, /*exl3=*/false);
  CHECK(tensors.size() == 54u);
  WriteSafetensors(dense_dir / "mtp.safetensors", tensors);
  {
    st::Checkpoint ck(dense_dir.string());
    const MtpPackSummary sum = ValidateMtpPack(ck, g);
    CHECK(sum.format == PackFormat::kDenseBf16);
    CHECK(sum.tensor_count == 54);
  }

  // Standalone unindexed sidecar mtp.safetensors loaded via ck.AddFile("mtp.safetensors")
  {
    const fs::path sidecar_dir = tmp / "mtp_sidecar";
    fs::create_directories(sidecar_dir);
    WriteSafetensors(sidecar_dir / "mtp.safetensors", tensors, /*write_index=*/false);
    {
      std::ofstream idx(sidecar_dir / "model.safetensors.index.json", std::ios::binary);
      idx << "{\"weight_map\":{}}";
    }
    st::Checkpoint ck(sidecar_dir.string());
    ck.AddFile("mtp.safetensors");
    const MtpPackSummary sum = ValidateMtpPack(ck, g);
    CHECK(sum.format == PackFormat::kDenseBf16);
    CHECK(sum.tensor_count == 54);
  }

  // Missing required tensor fails closed
  {
    auto broken = tensors;
    broken.erase("markov_head.rnn_proj.bias");
    const fs::path bad_dir = tmp / "mtp_missing";
    fs::create_directories(bad_dir);
    WriteSafetensors(bad_dir / "mtp.safetensors", broken);
    st::Checkpoint ck(bad_dir.string());
    CHECK_THROWS(ValidateMtpPack(ck, g));
  }

  // Wrong shape fails closed
  {
    auto broken = tensors;
    broken["fuse_weight"] = MakeBf16Blob({g.layers, g.num_taps}, 7);
    const fs::path bad_dir = tmp / "mtp_shape";
    fs::create_directories(bad_dir);
    WriteSafetensors(bad_dir / "mtp.safetensors", broken);
    st::Checkpoint ck(bad_dir.string());
    CHECK_THROWS(ValidateMtpPack(ck, g));
  }

  // EXL3 mul1 MTP pack validates cleanly, and bad mul1 marker fails closed
  const fs::path exl3_dir = tmp / "mtp_exl3";
  fs::create_directories(exl3_dir);
  auto exl3_t = BuildSyntheticDenseMtp(g, /*exl3=*/true);
  WriteSafetensors(exl3_dir / "mtp.safetensors", exl3_t);
  {
    st::Checkpoint ck(exl3_dir.string());
    const MtpPackSummary sum = ValidateMtpPack(ck, g);
    CHECK(sum.format == PackFormat::kExl3Mul1);
    CHECK(sum.linears.size() == size_t(g.layers) * 9u);
  }
  {
    auto bad_exl3 = exl3_t;
    uint32_t wrong = 0xDEADBEEFu;
    std::memcpy(bad_exl3["layers.0.self_attn.q_proj.mul1"].bytes.data(), &wrong, 4);
    const fs::path bad_dir = tmp / "mtp_bad_mul1";
    fs::create_directories(bad_dir);
    WriteSafetensors(bad_dir / "mtp.safetensors", bad_exl3);
    st::Checkpoint ck(bad_dir.string());
    CHECK_THROWS(ValidateMtpPack(ck, g));
  }
}

static void TestMtpOracleBulkVsIncrementalAndMath(const fs::path& tmp) {
  const auto& g = kInkling2TinyMtp;
  const fs::path dir = tmp / "mtp_oracle";
  fs::create_directories(dir);
  WriteSafetensors(dir / "mtp.safetensors", BuildSyntheticDenseMtp(g, false));
  st::Checkpoint ck(dir.string());
  const Inkling2MtpWeights w = LoadDenseMtpWeights(ck, g);

  // Synthetic target embed and unembed matrices for tiny vocab=48, unpadded=40, hidden=32.
  std::vector<float> embed_w(size_t(g.vocab) * size_t(g.hidden));
  std::vector<float> unembed_w(size_t(g.unpadded_vocab) * size_t(g.hidden));
  uint32_t s = 777;
  auto next_f = [&]() {
    s = s * 1664525u + 1013904223u;
    return (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f) * 0.1f;
  };
  for (float& v : embed_w) v = next_f();
  for (float& v : unembed_w) v = next_f();

  auto embed_fn = [&](int tok) {
    std::vector<float> row(size_t(g.hidden));
    std::copy_n(embed_w.data() + size_t(tok) * size_t(g.hidden), size_t(g.hidden), row.data());
    return row;
  };
  auto unembed_fn = [&](const std::vector<float>& h) {
    std::vector<float> logits(size_t(g.unpadded_vocab), 0.0f);
    for (int v = 0; v < g.unpadded_vocab; ++v) {
      float acc = 0.0f;
      const float* row = unembed_w.data() + size_t(v) * size_t(g.hidden);
      for (int c = 0; c < g.hidden; ++c) acc += h[size_t(c)] * row[c];
      logits[size_t(v)] = 30.0f * std::tanh(acc / 30.0f);
    }
    return logits;
  };

  // Warm T = 10 tokens (> sliding_window = 6, testing SWA ring wraparound on layers 0 & 2 + full layer 1).
  const int n_tok = 10;
  std::vector<float> taps(size_t(n_tok) * size_t(g.num_taps) * size_t(g.hidden));
  for (float& v : taps) v = next_f();

  Inkling2MtpState bulk_st(g, /*max_ctx=*/32);
  WarmMtpContext(w, taps.data(), n_tok, &bulk_st);
  CHECK(bulk_st.pos == n_tok);

  Inkling2MtpState inc_st(g, /*max_ctx=*/32);
  const size_t tok_stride = size_t(g.num_taps) * size_t(g.hidden);
  for (int t = 0; t < n_tok; ++t) {
    WarmMtpContext(w, taps.data() + size_t(t) * tok_stride, 1, &inc_st);
  }
  CHECK(inc_st.pos == n_tok);

  const MtpProposal p_bulk = ProposeMtpBlock(w, bulk_st, /*anchor_token_id=*/5, embed_fn, unembed_fn);
  const MtpProposal p_inc = ProposeMtpBlock(w, inc_st, /*anchor_token_id=*/5, embed_fn, unembed_fn);
  CHECK(p_bulk.draft_tokens.size() == size_t(g.block_size - 1));
  CHECK(p_bulk.draft_tokens == p_inc.draft_tokens);
  CHECK(p_bulk.step_logits.size() == size_t(g.block_size - 1));
  float max_err = 0.0f;
  for (size_t step = 0; step < p_bulk.step_logits.size(); ++step) {
    for (size_t v = 0; v < p_bulk.step_logits[step].size(); ++v) {
      CHECK(std::isfinite(p_bulk.step_logits[step][v]));
      max_err = std::max(max_err, std::fabs(p_bulk.step_logits[step][v] - p_inc.step_logits[step][v]));
    }
  }
  CHECK(max_err <= 1e-6f);

  // Verify Markov sequential dependency: changing anchor_token_id changes step 1's markov_w1 lookup & RNN state.
  const MtpProposal p_alt = ProposeMtpBlock(w, bulk_st, /*anchor_token_id=*/9, embed_fn, unembed_fn);
  float state_diff = 0.0f;
  for (size_t i = 0; i < p_bulk.final_rnn_state.size(); ++i) {
    state_diff = std::max(state_diff, std::fabs(p_bulk.final_rnn_state[i] - p_alt.final_rnn_state[i]));
  }
  CHECK(state_diff > 1e-5f);

  // Fail-closed bounds checks and H3 regressions (no signed int overflow UB, no unchecked OOB deref).
  CHECK_THROWS(ProposeMtpBlock(w, bulk_st, /*anchor_token_id=*/-1, embed_fn, unembed_fn));
  CHECK_THROWS(ProposeMtpBlock(w, bulk_st, /*anchor_token_id=*/g.vocab, embed_fn, unembed_fn));
  Inkling2MtpState tiny_ctx(g, /*max_ctx=*/4);
  CHECK_THROWS(WarmMtpContext(w, taps.data(), 5, &tiny_ctx));
  // H3.1: WarmMtpContext with n_tokens = INT_MAX must throw cleanly without signed overflow UB.
  WarmMtpContext(w, taps.data(), 1, &tiny_ctx);
  CHECK_THROWS(WarmMtpContext(w, taps.data(), std::numeric_limits<int>::max(), &tiny_ctx));
  // H3.2: ProposeMtpBlock checks state.max_ctx (not just g.max_context).
  CHECK_THROWS(ProposeMtpBlock(w, tiny_ctx, /*anchor_token_id=*/5, embed_fn, unembed_fn));
  // H3.3: Uninitialized weights and corrupted state pos fail closed before any pointer dereference.
  Inkling2MtpWeights empty_w;
  empty_w.geom = g;
  CHECK_THROWS(WarmMtpContext(empty_w, taps.data(), 1, &tiny_ctx));
  CHECK_THROWS(ProposeMtpBlock(empty_w, bulk_st, 5, embed_fn, unembed_fn));
  Inkling2MtpState bad_pos = bulk_st;
  bad_pos.pos = bad_pos.max_ctx + 1;
  CHECK_THROWS(ProposeMtpBlock(w, bad_pos, 5, embed_fn, unembed_fn));
  // H3.4: unembed_fn returning wrong vocab length (e.g., padded vocab > unpadded_vocab) fails closed.
  auto bad_unembed = [&](const std::vector<float>&) { return std::vector<float>(size_t(g.vocab + 8), 1.0f); };
  CHECK_THROWS(ProposeMtpBlock(w, bulk_st, 5, embed_fn, bad_unembed));
}

int main() {
  const fs::path tmp = fs::temp_directory_path() / ("crucible_inkling2_mtp_" + std::to_string(::getpid()));
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  TestMtpGeometryAndSizing();
  TestParseMtpConfigJson(tmp);
  TestValidateMtpPack(tmp);
  TestMtpOracleBulkVsIncrementalAndMath(tmp);
  fs::remove_all(tmp);
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d assertions\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_inkling2_mtp\n");
  return 0;
}
