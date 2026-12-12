// Host C++20 unit tests for Inkling 2 Mini Phase 1:
// geometry, family detection, QuantEmbedding bit-exactness, fail-closed pack validation,
// F16->F32 strict upcast, +1 attn_queries offset, unembed slicing, and state sizing.
#include "../../engine/model/inkling2/cpu_forward.h"
#include "../../engine/model/inkling2/family.h"
#include "../../engine/model/inkling2/geometry.h"
#include "../../engine/model/inkling2/pack_reader.h"
#include "../../engine/model/inkling2/quant_embed.h"
#include "../../engine/model/inkling2/state.h"
#include "../../engine/model/inkling2/tensors.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ink = crucible::inkling2;

namespace {

uint16_t F32ToF16(float f) {
  _Float16 h = static_cast<_Float16>(f);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

uint16_t F32ToBf16(float f) { return crucible::EmbedF32ToBf16Rne(f); }

struct RawTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

template <typename T>
RawTensor MakeTensor(const std::string& dtype, std::vector<int64_t> shape, const std::vector<T>& data) {
  RawTensor t{dtype, std::move(shape), {}};
  t.bytes.resize(data.size() * sizeof(T));
  if (!data.empty()) std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
  return t;
}

RawTensor MakeZeros(const std::string& dtype, std::vector<int64_t> shape) {
  size_t elems = 1;
  for (int64_t d : shape) elems *= size_t(d);
  size_t bpe = 4;
  if (dtype == "F16" || dtype == "BF16" || dtype == "I16") bpe = 2;
  else if (dtype == "U8" || dtype == "F8_E4M3") bpe = 1;
  return RawTensor{dtype, std::move(shape), std::vector<uint8_t>(elems * bpe, 0)};
}

void WriteSafetensors(const fs::path& path, const std::map<std::string, RawTensor>& tensors) {
  std::string hdr = "{";
  uint64_t off = 0;
  bool first = true;
  for (const auto& [name, t] : tensors) {
    if (!first) hdr += ",";
    first = false;
    hdr += "\"" + name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i) hdr += ",";
      hdr += std::to_string(t.shape[i]);
    }
    const uint64_t end = off + t.bytes.size();
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(end) + "]}";
    off = end;
  }
  hdr += "}";
  std::ofstream out(path, std::ios::binary);
  const uint64_t hlen = hdr.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr.data(), std::streamsize(hdr.size()));
  for (const auto& [_, t] : tensors) {
    if (!t.bytes.empty()) out.write(reinterpret_cast<const char*>(t.bytes.data()), std::streamsize(t.bytes.size()));
  }
  assert(out.good());
}

void WriteIndex(const fs::path& dir, const std::string& shard, const std::map<std::string, RawTensor>& tensors) {
  std::string json = "{\"weight_map\":{";
  bool first = true;
  for (const auto& [name, _] : tensors) {
    if (!first) json += ",";
    first = false;
    json += "\"" + name + "\":\"" + shard + "\"";
  }
  json += "}}";
  std::ofstream out(dir / "model.safetensors.index.json", std::ios::binary);
  out << json;
  assert(out.good());
}

void AddExl3Linear(std::map<std::string, RawTensor>& m, const std::string& prefix, int in_dim, int out_dim, int k,
                   uint32_t marker = ink::kExl3Mul1Marker) {
  assert(in_dim % 16 == 0 && out_dim % 16 == 0);
  m[prefix + ".trellis"] = MakeZeros("I16", {in_dim / 16, out_dim / 16, 16 * k});
  m[prefix + ".suh"] = MakeZeros("F16", {in_dim});
  m[prefix + ".svh"] = MakeZeros("F16", {out_dim});
  int32_t mk = 0;
  std::memcpy(&mk, &marker, sizeof(mk));
  m[prefix + ".mul1"] = MakeTensor<int32_t>("I32", {}, {mk});
}

// Build a minimal valid kExl3Mul1 pack matching g (with quantized or BF16 embed, padded unembed, F16 strict tensors).
std::map<std::string, RawTensor> BuildSyntheticExl3Pack(const ink::Inkling2Geometry& g, bool quant_embed,
                                                        int unembed_out_dim, int exp_k = 4) {
  std::map<std::string, RawTensor> m;
  if (quant_embed) {
    const int groups = crucible::EmbedTrellisGroups(g.hidden);
    m["model.llm.embed.trellis"] = MakeZeros("I16", {g.vocab, crucible::EmbedTrellisRowWords(groups, 6)});
    m["model.llm.embed.signs"] = MakeZeros("F16", {groups, crucible::kEmbedGroupDim});
  } else {
    m["model.llm.embed.weight"] = MakeZeros("BF16", {g.vocab, g.hidden});
  }
  m["model.llm.embed_norm.weight"] = MakeTensor<uint16_t>("BF16", {g.hidden}, std::vector<uint16_t>(size_t(g.hidden), F32ToBf16(1.0f)));
  m["model.llm.norm.weight"] = MakeZeros("BF16", {g.hidden});
  AddExl3Linear(m, "model.llm.unembed", g.hidden, unembed_out_dim, 6);

  m["model.llm.attn_res.output_query"] = MakeZeros("F32", {g.hidden});
  for (int l = 0; l < g.layers; ++l) {
    m["model.llm.attn_res.mlp_queries." + std::to_string(l)] = MakeZeros("F32", {g.hidden});
    if (l > 0) {
      const int qi = ink::AttnQueryIndexForLayer(l);
      if (g.IsFullAttn(l)) {
        m["model.llm.attn_res.attn_queries." + std::to_string(qi)] = MakeZeros("F32", {3, g.hidden});
      } else {
        m["model.llm.attn_res.attn_queries." + std::to_string(qi)] = MakeZeros("F32", {g.hidden});
      }
    }
  }
  m["model.llm.middle_cycle_cross_pass_queries"] = MakeZeros("F32", {2 * g.LoopLen(), g.hidden});
  m["model.llm.middle_cycle_cross_pass_kv_queries"] = MakeZeros("F32", {2 * g.LoopLen(), g.hidden});

  const int q_dim = g.q_heads * g.head_dim;
  const int kv_dim = g.kv_heads * g.head_dim;
  const int r_dim = g.q_heads * g.d_rel;
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
    AddExl3Linear(m, lp + "attn.wq_du", g.hidden, q_dim, 8);
    AddExl3Linear(m, lp + "attn.wk_dv", g.hidden, kv_dim, 8);
    AddExl3Linear(m, lp + "attn.wv_dv", g.hidden, kv_dim, 8);
    AddExl3Linear(m, lp + "attn.wo_ud", q_dim, g.hidden, 8);
    AddExl3Linear(m, lp + "attn.gate_attn", g.hidden, q_dim, 8);
    AddExl3Linear(m, lp + "attn.wr_du", g.hidden, r_dim, 8);
    m[lp + "attn.attn_sink_proj.weight"] = MakeZeros("F16", {g.q_heads, g.hidden});
    m[lp + "attn.q_l2_clip.scale"] = MakeZeros("F16", {g.q_heads, g.head_dim});
    m[lp + "attn.rel_l2_clip.scale"] = MakeZeros("F16", {g.q_heads, g.d_rel});
    const int rel_ext = g.IsFullAttn(l) ? g.rel_extent : g.sliding_window;
    m[lp + "attn.rel_logits_proj.proj"] = MakeZeros("F16", {g.d_rel, rel_ext});
    if (g.IsFullAttn(l)) {
      m[lp + "attn.k_sconv.static_w"] = MakeZeros("F16", {g.sconv_kernel, kv_dim});
      m[lp + "attn.k_sconv.weight_proj"] = MakeZeros("F16", {g.kv_heads * g.sconv_kernel, g.hidden});
      m[lp + "attn.v_sconv.static_w"] = MakeZeros("F16", {g.sconv_kernel, kv_dim});
      m[lp + "attn.v_sconv.weight_proj"] = MakeZeros("F16", {g.kv_heads * g.sconv_kernel, g.hidden});
      m[lp + "q_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
      m[lp + "k_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
      m[lp + "v_input_norm.weight"] = MakeZeros("BF16", {g.hidden});
    } else {
      m[lp + "attn.k_sconv.weight"] = MakeZeros("F16", {kv_dim, 1, g.sconv_kernel});
      m[lp + "attn.v_sconv.weight"] = MakeZeros("F16", {kv_dim, 1, g.sconv_kernel});
      m[lp + "attn_norm.weight"] = MakeZeros("BF16", {g.hidden});
    }
    m[lp + "attn_sconv.weight"] = MakeZeros("F16", {g.hidden, 1, g.sconv_kernel});
    m[lp + "mlp_norm.weight"] = MakeZeros("BF16", {g.hidden});
    m[lp + "mlp_sconv.weight"] = MakeZeros("F16", {g.hidden, 1, g.sconv_kernel});
    // Use F16 for mlp.gate.bias / weight (as turboderp does) to verify F16->F32 upcast.
    std::vector<uint16_t> bias_f16(size_t(g.n_experts), F32ToF16(0.25f));
    m[lp + "mlp.gate.bias"] = MakeTensor<uint16_t>("F16", {g.n_experts}, bias_f16);
    m[lp + "mlp.gate.weight"] = MakeZeros("F16", {g.n_experts, g.hidden});
    for (int e = 0; e < g.n_experts; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      AddExl3Linear(m, ep + "gate_proj", g.hidden, g.moe_inter, exp_k);
      AddExl3Linear(m, ep + "up_proj", g.hidden, g.moe_inter, exp_k);
      AddExl3Linear(m, ep + "down_proj", g.moe_inter, g.hidden, exp_k);
    }
    if (g.IsLoopLayer(l)) {
      for (const char* tag : {"attn", "k", "v", "mlp"}) {
        const std::string cp = lp + "controllers." + tag + ".";
        m[cp + "down_weight"] = MakeZeros("F16", {g.loop_gate_rank, 2 * g.hidden});
        m[cp + "gain_weight"] = MakeZeros("F16", {g.hidden, g.loop_gate_rank});
        m[cp + "forget_weight"] = MakeZeros("F16", {g.hidden, g.loop_gate_rank});
      }
    }
  }
  return m;
}

void TestGeometryAndState() {
  const auto& mini = ink::kInkling2Mini;
  assert(mini.IsValid());
  assert(mini.LogicalApps() == 48);
  assert(mini.TotalFullApps() == 8);
  assert(mini.TotalSlidingApps() == 40);
  assert(mini.MaxBlockStates() == 4);
  assert(mini.PreLoopBlocks() == 1);
  assert(mini.PrevPassBlocks() == 1);
  assert(mini.CarrySlots() == 9);
  assert(mini.CarryWidth() == 9 * 2304);
  assert(mini.CacheSlot(0, 0) == 0);
  assert(mini.CacheSlot(5, 0) == 5);
  assert(mini.CacheSlot(6, 0) == 6);
  assert(mini.CacheSlot(6, 1) == 24);
  assert(mini.CacheSlot(17, 1) == 35);
  assert(mini.CacheSlot(6, 2) == 36);
  assert(mini.CacheSlot(17, 2) == 47);
  assert(mini.CacheSlot(23, 0) == 23);

  // Verify exact Phase 0 memory numbers for Inkling2Mini.
  assert(ink::FixedSwaKvBytes(mini) == 40ULL * 1024ULL * 2ULL * 8ULL * 128ULL * 2ULL);  // 160 MiB
  assert(ink::TokenFullKvBytes(mini) == 8ULL * 2ULL * 8ULL * 128ULL * 2ULL);            // 32 KiB
  assert(ink::FixedConvBytes(mini) == 48ULL * (2ULL * 1024ULL + 2ULL * 2304ULL) * 4ULL * 4ULL);

  const auto& tiny = ink::kInkling2Tiny;
  assert(tiny.IsValid());
  assert(tiny.LogicalApps() == 16);
  assert(tiny.CarrySlots() == 9);
  const auto sched = tiny.BuildSchedule();
  assert(sched.size() == 16);
  assert(sched[0].phys == 0 && sched[0].pass == 0 && !sched[0].is_full && sched[0].is_boundary);
  assert(sched[1].phys == 1 && sched[1].pass == 0 && sched[1].is_full && !sched[1].is_boundary);
  assert(sched[6].phys == 2 && sched[6].pass == 1 && sched[6].is_restart && sched[6].has_msg);
  assert(sched[10].phys == 2 && sched[10].pass == 2 && sched[10].is_restart && sched[10].has_msg);
  std::printf("PASS TestGeometryAndState\n");
}

void TestFamilyDetection() {
  const fs::path tmp = fs::temp_directory_path() / "inkling2_family_test";
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  assert(!ink::IsInkling2Checkpoint(tmp.string()));

  {
    std::ofstream f(tmp / "config.json");
    f << "{\"model_type\":\"inkling2_loop\",\"text_config\":{\"model_type\":\"inkling2_loop_text\"}}";
  }
  assert(ink::IsInkling2Checkpoint(tmp.string()));

  {
    std::ofstream f(tmp / "config.json");
    f << "{\"model_type\":\"qwen4_moe\",\"nested\":{\"model_type\":\"inkling2_loop\"}}";
  }
  assert(!ink::IsInkling2Checkpoint(tmp.string()));

  {
    std::ofstream f(tmp / "config.json");
    f << "{bad json";
  }
  assert(!ink::IsInkling2Checkpoint(tmp.string()));
  fs::remove_all(tmp);
  std::printf("PASS TestFamilyDetection\n");
}

// Independent bit-exact reference of ExLlamaV3 ngram_codec.py dequant_rows.
std::vector<float> RefQuantEmbedGroup(const uint16_t* ring, int k, const uint16_t* signs_f16) {
  constexpr int D = 256;
  const auto& cb = crucible::EmbedMul1Codebook();
  const float scale = crucible::EmbedF16ToF32(ring[0]);
  std::vector<float> x(D, 0.0f);
  for (int i = 0; i < D; ++i) {
    uint32_t state = 0;
    for (int m = 0; m < 16; ++m) {
      const int pos = ((i - m / k) % D + D) % D;
      const int bit = pos * k + (m % k);
      const uint32_t b = (ring[1 + bit / 16] >> (bit % 16)) & 1u;
      state |= b << m;
    }
    x[i] = cb[state] * scale;
  }
  for (int h = 1; h < D; h <<= 1) {
    for (int base = 0; base < D; base += 2 * h) {
      for (int j = 0; j < h; ++j) {
        const float a = x[base + j], b = x[base + h + j];
        x[base + j] = a + b;
        x[base + h + j] = a - b;
      }
    }
  }
  for (int i = 0; i < D; ++i) x[i] = x[i] * (1.0f / 16.0f) * crucible::EmbedF16ToF32(signs_f16[i]);
  return x;
}

void TestQuantEmbeddingBitExact() {
  // Verify exact Inkling 2 Mini embedding geometry (hidden=2304, groups=9, K=6 -> 873 I16 words).
  assert(crucible::EmbedTrellisGroups(2304) == 9);
  assert(crucible::EmbedTrellisRowWords(9, 6) == 873);
  assert(crucible::EmbedTrellisK(873, 2304) == 6);
  assert(crucible::EmbedTrellisK(872, 2304) == 0);

  std::mt19937 rng(42);
  for (int k : {1, 2, 4, 6, 8}) {
    const int vocab = 4;
    const int hidden = 2304;
    const int groups = crucible::EmbedTrellisGroups(hidden);
    const int gwords = 1 + 16 * k;
    std::vector<uint16_t> trellis(size_t(vocab) * groups * gwords);
    std::vector<uint16_t> signs(size_t(groups) * 256);
    for (int g = 0; g < groups * 256; ++g) signs[g] = F32ToF16((rng() & 1) ? 1.0f : -1.0f);
    for (int r = 0; r < vocab; ++r) {
      for (int g = 0; g < groups; ++g) {
        uint16_t* ring = trellis.data() + (size_t(r) * groups + g) * gwords;
        ring[0] = F32ToF16(0.05f + 0.01f * float((r + g) % 7));
        for (int w = 1; w < gwords; ++w) ring[w] = uint16_t(rng() & 0xFFFFu);
      }
    }
    ink::QuantEmbedView view = ink::MakeQuantEmbedView(
        reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * 2,
        reinterpret_cast<const uint8_t*>(signs.data()), signs.size() * 2, vocab, hidden, k);
    std::vector<float> got(hidden);
    for (int r = 0; r < vocab; ++r) {
      ink::DecodeQuantEmbedRowF32(view, r, got.data());
      for (int g = 0; g < groups; ++g) {
        const uint16_t* ring = trellis.data() + (size_t(r) * groups + g) * gwords;
        auto ref = RefQuantEmbedGroup(ring, k, signs.data() + size_t(g) * 256);
        for (int c = 0; c < 256; ++c) {
          assert(got[g * 256 + c] == ref[c]);
        }
      }
    }
    // Bounds check must fail closed.
    bool threw = false;
    try {
      ink::DecodeQuantEmbedRowF32(view, vocab, got.data());
    } catch (const std::out_of_range&) {
      threw = true;
    }
    assert(threw);
  }
  std::printf("PASS TestQuantEmbeddingBitExact\n");
}

void TestPackReaderFailClosedAndTransforms() {
  // Use a 16-aligned synthetic geometry so EXL3 16x16 tiles are valid (hidden=32, q_dim=32, kv_dim=16, r_dim=16).
  ink::Inkling2Geometry g = ink::kInkling2Tiny;
  const fs::path tmp = fs::temp_directory_path() / "inkling2_pack_reader_test";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // 1. Valid turboderp-style kExl3Mul1 pack (QuantEmbedding + padded unembed 48 > 40 + F16 strict tensors).
  {
    auto m = BuildSyntheticExl3Pack(g, /*quant_embed=*/true, /*unembed_out_dim=*/48, /*exp_k=*/4);
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    const ink::PackSummary s = ink::ValidatePack(ck, g);
    assert(s.format == ink::PackFormat::kExl3Mul1);
    assert(s.quantized_embed);
    assert(s.embed_k == 6);
    assert(s.unembed_out_dim == 48);
    assert(s.unembed_k == 6);
    assert(s.fp16_to_fp32_upcasts > 0);
    // Verify F16->F32 upcast reads exact 0.25f from mlp.gate.bias.
    auto bias = ink::LoadTensorF32(ck, "model.llm.layers.0.mlp.gate.bias", size_t(g.n_experts));
    for (float v : bias) assert(v == 0.25f);
  }

  // 2. Valid trjxter-style kExl3Mul1 pack (BF16 embed.weight).
  {
    auto m = BuildSyntheticExl3Pack(g, /*quant_embed=*/false, /*unembed_out_dim=*/48, /*exp_k=*/3);
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    const ink::PackSummary s = ink::ValidatePack(ck, g);
    assert(s.format == ink::PackFormat::kExl3Mul1);
    assert(!s.quantized_embed);
  }

  // 3. Fail closed on bad .mul1 marker (e.g. mcg 0xCBAC1FED).
  {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    int32_t bad_marker = 0;
    uint32_t mcg = 0xCBAC1FEDu;
    std::memcpy(&bad_marker, &mcg, sizeof(bad_marker));
    m["model.llm.layers.0.attn.wq_du.mul1"] = MakeTensor<int32_t>("I32", {}, {bad_marker});
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // 4. Fail closed when unembed_out_dim < unpadded_vocab.
  {
    auto m = BuildSyntheticExl3Pack(g, true, 32, 4);  // 32 < 40!
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // 5. Fail closed when attn_queries on a full-attention layer (L1 -> attn_queries.0) has shape [D] instead of [3, D].
  {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    m["model.llm.attn_res.attn_queries.0"] = MakeZeros("F32", {g.hidden});  // L1 is full-attn!
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // Linear dispatch starts at K=2. Only the embedding supports K=1.
  for (int k : {1, 9}) {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    m["model.llm.layers.0.attn.wq_du.trellis"] = MakeZeros("I16", {g.hidden / 16, (g.q_heads * g.head_dim) / 16, 16 * k});
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // 5c. Valid kUpstreamBlockFp pack (NVFP4 on layers 0..5, MXFP8 on layers 6..7 with 32-aligned moe_inter).
  {
    ink::Inkling2Geometry gb = g;
    gb.moe_inter = 32;  // 32-aligned for MXFP8 block size 32
    std::map<std::string, RawTensor> m;
    m["model.llm.embed.weight"] = MakeZeros("BF16", {gb.vocab, gb.hidden});
    m["model.llm.embed_norm.weight"] = MakeZeros("BF16", {gb.hidden});
    m["model.llm.norm.weight"] = MakeZeros("BF16", {gb.hidden});
    m["model.llm.unembed.weight"] = MakeZeros("BF16", {gb.vocab, gb.hidden});
    m["model.llm.attn_res.output_query"] = MakeZeros("F32", {gb.hidden});
    m["model.llm.middle_cycle_cross_pass_queries"] = MakeZeros("F32", {2 * gb.LoopLen(), gb.hidden});
    m["model.llm.middle_cycle_cross_pass_kv_queries"] = MakeZeros("F32", {2 * gb.LoopLen(), gb.hidden});
    const int q_dim = gb.q_heads * gb.head_dim, kv_dim = gb.kv_heads * gb.head_dim, r_dim = gb.q_heads * gb.d_rel;
    for (int l = 0; l < gb.layers; ++l) {
      const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
      m["model.llm.attn_res.mlp_queries." + std::to_string(l)] = MakeZeros("F32", {gb.hidden});
      if (l > 0) {
        m["model.llm.attn_res.attn_queries." + std::to_string(l - 1)] =
            gb.IsFullAttn(l) ? MakeZeros("F32", {3, gb.hidden}) : MakeZeros("F32", {gb.hidden});
      }
      m[lp + "attn.wq_du.weight"] = MakeZeros("BF16", {q_dim, gb.hidden});
      m[lp + "attn.wk_dv.weight"] = MakeZeros("BF16", {kv_dim, gb.hidden});
      m[lp + "attn.wv_dv.weight"] = MakeZeros("BF16", {kv_dim, gb.hidden});
      m[lp + "attn.wo_ud.weight"] = MakeZeros("BF16", {gb.hidden, q_dim});
      m[lp + "attn.gate_attn.weight"] = MakeZeros("BF16", {q_dim, gb.hidden});
      m[lp + "attn.wr_du.weight"] = MakeZeros("BF16", {r_dim, gb.hidden});
      m[lp + "attn.attn_sink_proj.weight"] = MakeZeros("BF16", {gb.q_heads, gb.hidden});
      m[lp + "attn.q_l2_clip.scale"] = MakeZeros("BF16", {gb.q_heads, gb.head_dim});
      m[lp + "attn.rel_l2_clip.scale"] = MakeZeros("BF16", {gb.q_heads, gb.d_rel});
      const int rel_ext = gb.IsFullAttn(l) ? gb.rel_extent : gb.sliding_window;
      m[lp + "attn.rel_logits_proj.proj"] = MakeZeros("BF16", {gb.d_rel, rel_ext});
      if (gb.IsFullAttn(l)) {
        m[lp + "attn.k_sconv.static_w"] = MakeZeros("BF16", {gb.sconv_kernel, kv_dim});
        m[lp + "attn.k_sconv.weight_proj"] = MakeZeros("BF16", {gb.kv_heads * gb.sconv_kernel, gb.hidden});
        m[lp + "attn.v_sconv.static_w"] = MakeZeros("BF16", {gb.sconv_kernel, kv_dim});
        m[lp + "attn.v_sconv.weight_proj"] = MakeZeros("BF16", {gb.kv_heads * gb.sconv_kernel, gb.hidden});
        m[lp + "q_input_norm.weight"] = MakeZeros("BF16", {gb.hidden});
        m[lp + "k_input_norm.weight"] = MakeZeros("BF16", {gb.hidden});
        m[lp + "v_input_norm.weight"] = MakeZeros("BF16", {gb.hidden});
      } else {
        m[lp + "attn.k_sconv.weight"] = MakeZeros("BF16", {kv_dim, 1, gb.sconv_kernel});
        m[lp + "attn.v_sconv.weight"] = MakeZeros("BF16", {kv_dim, 1, gb.sconv_kernel});
        m[lp + "attn_norm.weight"] = MakeZeros("BF16", {gb.hidden});
      }
      m[lp + "attn_sconv.weight"] = MakeZeros("BF16", {gb.hidden, 1, gb.sconv_kernel});
      m[lp + "mlp_norm.weight"] = MakeZeros("BF16", {gb.hidden});
      m[lp + "mlp_sconv.weight"] = MakeZeros("BF16", {gb.hidden, 1, gb.sconv_kernel});
      m[lp + "mlp.gate.weight"] = MakeZeros("BF16", {gb.n_experts, gb.hidden});
      m[lp + "mlp.gate.bias"] = MakeZeros("F32", {gb.n_experts});
      if (l < 6) {
        m[lp + "mlp.experts.w13_weight"] = MakeZeros("U8", {gb.n_experts, 2 * gb.moe_inter, gb.hidden / 2});
        m[lp + "mlp.experts.w13_weight_scale"] = MakeZeros("F8_E4M3", {gb.n_experts, 2 * gb.moe_inter, gb.hidden / 16});
        m[lp + "mlp.experts.w13_weight_amax"] = MakeZeros("F32", {gb.n_experts});
        m[lp + "mlp.experts.w13_weight_outer_scale_denominator"] = MakeZeros("F32", {1});
        m[lp + "mlp.experts.w2_weight"] = MakeZeros("U8", {gb.n_experts, gb.hidden, gb.moe_inter / 2});
        m[lp + "mlp.experts.w2_weight_scale"] = MakeZeros("F8_E4M3", {gb.n_experts, gb.hidden, gb.moe_inter / 16});
        m[lp + "mlp.experts.w2_weight_amax"] = MakeZeros("F32", {gb.n_experts});
        m[lp + "mlp.experts.w2_weight_outer_scale_denominator"] = MakeZeros("F32", {1});
      } else {
        m[lp + "mlp.experts.w13_weight"] = MakeZeros("F8_E4M3", {gb.n_experts, 2 * gb.moe_inter, gb.hidden});
        m[lp + "mlp.experts.w13_weight_scale"] = MakeZeros("U8", {gb.n_experts, 2 * gb.moe_inter, gb.hidden / 32});
        m[lp + "mlp.experts.w2_weight"] = MakeZeros("F8_E4M3", {gb.n_experts, gb.hidden, gb.moe_inter});
        m[lp + "mlp.experts.w2_weight_scale"] = MakeZeros("U8", {gb.n_experts, gb.hidden, gb.moe_inter / 32});
      }
      if (gb.IsLoopLayer(l)) {
        for (const char* tag : {"attn", "k", "v", "mlp"}) {
          const std::string cp = lp + "controllers." + tag + ".";
          m[cp + "down_weight"] = MakeZeros("BF16", {gb.loop_gate_rank, 2 * gb.hidden});
          m[cp + "gain_weight"] = MakeZeros("BF16", {gb.hidden, gb.loop_gate_rank});
          m[cp + "forget_weight"] = MakeZeros("BF16", {gb.hidden, gb.loop_gate_rank});
        }
      }
    }
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    const ink::PackSummary s = ink::ValidatePack(ck, gb);
    assert(s.format == ink::PackFormat::kUpstreamBlockFp);
    assert(!s.quantized_embed);
  }

  // 6. Verify DeinterleaveGateUp and MergeCrossPassQueries exact math.
  {
    // 1 expert, 4 rows (2 gate, 2 up), 2 cols: interleaved rows are [g0, u0, g1, u1].
    std::vector<float> src = {1, 2, 10, 20, 3, 4, 30, 40};
    std::vector<float> dst(8, 0.0f);
    ink::DeinterleaveGateUp(src.data(), 1, 4, 2, dst.data());
    std::vector<float> want = {1, 2, 3, 4, 10, 20, 30, 40};
    assert(dst == want);
  }
  {
    // 2 loop layers, hidden=2:
    // q_mlp: [q0, m0, q1, m1], kv: [k0, v0, k1, v1] -> merged [q0, k0, v0, m0, q1, k1, v1, m1].
    std::vector<float> q_mlp = {1, 2, 7, 8, 11, 12, 17, 18};
    std::vector<float> kv = {3, 4, 5, 6, 13, 14, 15, 16};
    std::vector<float> out(16, 0.0f);
    ink::MergeCrossPassQueries(q_mlp.data(), kv.data(), 2, 2, out.data());
    std::vector<float> want = {1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18};
    assert(out == want);
  }
  // 7. Verify NVFP4 and MXFP8 expert dequantization matches Inkling2LoopDequantizeExperts.
  {
    // NVFP4: 1 expert, 1 row, 16 cols (8 bytes). E2M1 codes: low nibble=2 (1.0), high nibble=4 (2.0) -> byte 0x42.
    std::vector<uint8_t> packed(8, 0x42);
    // F8_E4M3 1.0 is 0x38 (exp=7, mant=0 -> 2^(7-7)*1 = 1.0).
    std::vector<uint8_t> scale_e4m3(1, 0x38);
    float amax = 6.0f, denom = 3.0f;  // outer scale = 2.0
    std::vector<float> out(16, 0.0f);
    ink::DequantizeNvfp4Expert(packed.data(), scale_e4m3.data(), amax, denom, 1, 16, out.data());
    for (int c = 0; c < 16; ++c) {
      const float expected = ((c % 2) == 0 ? 1.0f : 2.0f) * 2.0f;
      assert(std::fabs(out[c] - expected) < 1e-6f);
    }
  }
  {
    // MXFP8: 1 expert, 1 row, 32 cols. F8_E4M3 1.5 is 0x3C; UE8M0 scale 128 -> 2^(128-127) = 2.0 -> 3.0.
    std::vector<uint8_t> w_e4m3(32, 0x3C);
    std::vector<uint8_t> scale_ue8m0(1, 128);
    std::vector<float> out(32, 0.0f);
    ink::DequantizeMxfp8Expert(w_e4m3.data(), scale_ue8m0.data(), 1, 32, out.data());
    for (int c = 0; c < 32; ++c) assert(std::fabs(out[c] - 3.0f) < 1e-6f);
  }

  fs::remove_all(tmp);
  std::printf("PASS TestPackReaderFailClosedAndTransforms\n");
}

void TestReviewRound1Regressions() {
  const auto& g = ink::kInkling2Tiny;
  const fs::path tmp = fs::temp_directory_path() / "inkling2_r1_regressions";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  // H1: crafted trellis shape [2, 1152921504606846979, 0] must throw without signed int64 overflow UB.
  {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    m["model.llm.layers.0.attn.wq_du.trellis"] =
        RawTensor{"I16", {2, 1152921504606846979LL, 0}, {}};
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // H2: hidden > INT_MAX - 256 (groups == 0) must throw without div-by-zero UB or fail-open view.
  {
    uint8_t dummy = 0;
    volatile int huge_hidden = std::numeric_limits<int>::max();
    bool threw = false;
    try {
      (void)ink::MakeQuantEmbedView(&dummy, 0, &dummy, 0, 1, huge_hidden, 6);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }

  // H3a: ValidatePack must pass under st::NoMappedReads (no mapped payload reads during validation).
  {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    st::NoMappedReads guard(ck);
    const ink::PackSummary s = ink::ValidatePack(ck, g);
    assert(s.format == ink::PackFormat::kExl3Mul1);
  }

  // H3b: ValidatePack must fail closed if .out_scales or .mcg is present alongside .mul1.
  for (const char* forbidden : {".out_scales", ".mcg"}) {
    auto m = BuildSyntheticExl3Pack(g, true, 48, 4);
    if (std::string(forbidden) == ".out_scales") {
      m["model.llm.layers.0.attn.wq_du.out_scales"] = MakeZeros("F16", {g.q_heads * g.head_dim});
    } else {
      m["model.llm.layers.0.attn.wq_du.mcg"] = MakeTensor<int32_t>("I32", {}, {0});
    }
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    bool threw = false;
    try {
      (void)ink::ValidatePack(ck, g);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }

  // H4: full_attn_stride == 1 (layer 0 is full-attention with empty attn_query) must not SEGV in ForwardTokens.
  {
    ink::Inkling2Geometry gf = g;
    gf.full_attn_stride = 1;
    assert(gf.IsValid() && gf.IsFullAttn(0));
    std::map<std::string, RawTensor> m;
    m["model.llm.embed.weight"] = MakeZeros("F32", {gf.vocab, gf.hidden});
    m["model.llm.embed_norm.weight"] = MakeZeros("F32", {gf.hidden});
    m["model.llm.norm.weight"] = MakeZeros("F32", {gf.hidden});
    m["model.llm.unembed.weight"] = MakeZeros("F32", {gf.vocab, gf.hidden});
    m["model.llm.attn_res.output_query"] = MakeZeros("F32", {gf.hidden});
    m["model.llm.middle_cycle_cross_pass_queries"] = MakeZeros("F32", {2 * gf.LoopLen(), gf.hidden});
    m["model.llm.middle_cycle_cross_pass_kv_queries"] = MakeZeros("F32", {2 * gf.LoopLen(), gf.hidden});
    const int q_dim = gf.q_heads * gf.head_dim, kv_dim = gf.kv_heads * gf.head_dim, r_dim = gf.q_heads * gf.d_rel;
    for (int l = 0; l < gf.layers; ++l) {
      const std::string lp = "model.llm.layers." + std::to_string(l) + ".";
      m["model.llm.attn_res.mlp_queries." + std::to_string(l)] = MakeZeros("F32", {gf.hidden});
      if (l > 0) m["model.llm.attn_res.attn_queries." + std::to_string(l - 1)] = MakeZeros("F32", {3, gf.hidden});
      m[lp + "attn.wq_du.weight"] = MakeZeros("F32", {q_dim, gf.hidden});
      m[lp + "attn.wk_dv.weight"] = MakeZeros("F32", {kv_dim, gf.hidden});
      m[lp + "attn.wv_dv.weight"] = MakeZeros("F32", {kv_dim, gf.hidden});
      m[lp + "attn.wo_ud.weight"] = MakeZeros("F32", {gf.hidden, q_dim});
      m[lp + "attn.gate_attn.weight"] = MakeZeros("F32", {q_dim, gf.hidden});
      m[lp + "attn.wr_du.weight"] = MakeZeros("F32", {r_dim, gf.hidden});
      m[lp + "attn.attn_sink_proj.weight"] = MakeZeros("F32", {gf.q_heads, gf.hidden});
      m[lp + "attn.q_l2_clip.scale"] = MakeZeros("F32", {gf.q_heads, gf.head_dim});
      m[lp + "attn.rel_l2_clip.scale"] = MakeZeros("F32", {gf.q_heads, gf.d_rel});
      m[lp + "attn.rel_logits_proj.proj"] = MakeZeros("F32", {gf.d_rel, gf.rel_extent});
      m[lp + "attn.k_sconv.static_w"] = MakeZeros("F32", {gf.sconv_kernel, kv_dim});
      m[lp + "attn.k_sconv.weight_proj"] = MakeZeros("F32", {gf.kv_heads * gf.sconv_kernel, gf.hidden});
      m[lp + "attn.v_sconv.static_w"] = MakeZeros("F32", {gf.sconv_kernel, kv_dim});
      m[lp + "attn.v_sconv.weight_proj"] = MakeZeros("F32", {gf.kv_heads * gf.sconv_kernel, gf.hidden});
      m[lp + "q_input_norm.weight"] = MakeZeros("F32", {gf.hidden});
      m[lp + "k_input_norm.weight"] = MakeZeros("F32", {gf.hidden});
      m[lp + "v_input_norm.weight"] = MakeZeros("F32", {gf.hidden});
      m[lp + "attn_sconv.weight"] = MakeZeros("F32", {gf.hidden, 1, gf.sconv_kernel});
      m[lp + "mlp_norm.weight"] = MakeZeros("F32", {gf.hidden});
      m[lp + "mlp_sconv.weight"] = MakeZeros("F32", {gf.hidden, 1, gf.sconv_kernel});
      m[lp + "mlp.gate.weight"] = MakeZeros("F32", {gf.n_experts, gf.hidden});
      m[lp + "mlp.gate.bias"] = MakeZeros("F32", {gf.n_experts});
      m[lp + "mlp.experts.w13_weight"] = MakeZeros("F32", {gf.n_experts, 2 * gf.moe_inter, gf.hidden});
      m[lp + "mlp.experts.w2_weight"] = MakeZeros("F32", {gf.n_experts, gf.hidden, gf.moe_inter});
      if (gf.IsLoopLayer(l)) {
        for (const char* tag : {"attn", "k", "v", "mlp"}) {
          const std::string cp = lp + "controllers." + tag + ".";
          m[cp + "down_weight"] = MakeZeros("F32", {gf.loop_gate_rank, 2 * gf.hidden});
          m[cp + "gain_weight"] = MakeZeros("F32", {gf.hidden, gf.loop_gate_rank});
          m[cp + "forget_weight"] = MakeZeros("F32", {gf.hidden, gf.loop_gate_rank});
        }
      }
    }
    WriteSafetensors(tmp / "model-00001-of-00001.safetensors", m);
    WriteIndex(tmp, "model-00001-of-00001.safetensors", m);
    st::Checkpoint ck(tmp.string());
    (void)ink::ValidatePack(ck, gf);
    const auto w = ink::LoadDenseWeights(ck, gf);
    ink::Inkling2State st(gf, 8);
    const auto logits = ink::ForwardTokens(w, {1, 2}, &st);
    assert(logits.size() == size_t(2 * gf.unpadded_vocab));
    assert(st.pos == 2);

    // L1a: OOB token later in batch must throw BEFORE mutating st.pos.
    bool threw_oob = false;
    try {
      (void)ink::ForwardTokens(w, {1, 99999}, &st);
    } catch (const std::out_of_range&) {
      threw_oob = true;
    }
    assert(threw_oob);
    assert(st.pos == 2);
  }

  // M2a: NVFP4 exact 1-rounding associativity (e2m1 * e4m3) * outer + reject bad denom/amax.
  {
    std::vector<uint8_t> packed(8, 0x73);  // low=3 (1.5f), high=7 (6.0f)
    std::vector<uint8_t> scale_e4m3(1, 0x3D);  // E4M3 1.625f
    std::vector<float> out(16, 0.0f);
    const float outer = 1.0f / 3.0f;
    ink::DequantizeNvfp4Expert(packed.data(), scale_e4m3.data(), 1.0f, 3.0f, 1, 16, out.data());
    const float e4m3 = ink::DecodeF8E4M3Fn(0x3D);
    assert(out[0] == (1.5f * e4m3) * outer);
    assert(out[1] == (6.0f * e4m3) * outer);

    for (float bad_denom : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
      bool threw = false;
      try {
        ink::DequantizeNvfp4Expert(packed.data(), scale_e4m3.data(), 1.0f, bad_denom, 1, 16, out.data());
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      assert(threw);
    }
    bool threw_amax = false;
    try {
      ink::DequantizeNvfp4Expert(packed.data(), scale_e4m3.data(), std::numeric_limits<float>::infinity(), 1.0f, 1, 16, out.data());
    } catch (const std::invalid_argument&) {
      threw_amax = true;
    }
    assert(threw_amax);
    for (float amax : {-1.0f, std::numeric_limits<float>::max()}) {
      bool rejected = false;
      try {
        ink::DequantizeNvfp4Expert(packed.data(), scale_e4m3.data(), amax, 0.5f, 1, 16, out.data());
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      assert(rejected);
    }
  }

  // M2b: MXFP8 OCP E8M0 0xFF must decode as NaN (not +inf).
  {
    std::vector<uint8_t> w_e4m3(32, 0x38);  // 1.0f
    std::vector<uint8_t> scale_ff(1, 0xFF);
    std::vector<float> out(32, 0.0f);
    ink::DequantizeMxfp8Expert(w_e4m3.data(), scale_ff.data(), 1, 32, out.data());
    for (float v : out) assert(std::isnan(v));
  }

  // L1b: DeinterleaveGateUp must reject in-place aliasing (src == dst).
  {
    std::vector<float> buf = {1, 2, 10, 20, 3, 4, 30, 40};
    bool threw = false;
    try {
      ink::DeinterleaveGateUp(buf.data(), 1, 4, 2, buf.data());
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }

  // L1c: IsValid() rejects bad log_scale_n_floor / rms_norm_eps / full_attn_stride / max_context;
  // CarryScratchBytes and TotalStreamBytes clamp negative inputs to 0.
  {
    ink::Inkling2Geometry bad = g;
    bad.hidden = std::numeric_limits<int>::max();  // 2 * hidden in controller inputs
    assert(!bad.IsValid());
    bad = g;
    bad.d_rel = 65536;
    bad.rel_extent = 65536;
    assert(!bad.IsValid());
    bad = g;
    bad.log_scale_n_floor = 0.0f;
    assert(!bad.IsValid());
    bad = g;
    bad.rms_norm_eps = -1e-6f;
    assert(!bad.IsValid());
    bad = g;
    bad.full_attn_stride = -1;
    assert(!bad.IsValid());
    bad = g;
    bad.max_context = 0;
    assert(!bad.IsValid());
    // L1-R2: NaN and Inf floats must be rejected by IsValid().
    bad = g;
    bad.rms_norm_eps = std::numeric_limits<float>::quiet_NaN();
    assert(!bad.IsValid());
    bad = g;
    bad.log_scale_n_floor = std::numeric_limits<float>::quiet_NaN();
    assert(!bad.IsValid());
    bad = g;
    bad.log_scale_n_floor = std::numeric_limits<float>::infinity();
    assert(!bad.IsValid());
    bad = g;
    bad.final_logit_softcap = std::numeric_limits<float>::quiet_NaN();
    assert(!bad.IsValid());
    assert(ink::CarryScratchBytes(g, -4, 2) == 0);
    assert(ink::CarryScratchBytes(g, 4, -2) == 0);
    assert(ink::TotalStreamBytes(g, -1, 2) == 0);
    assert(ink::TotalStreamBytes(g, 16, -2) == 0);
  }

  fs::remove_all(tmp);
  std::printf("PASS TestReviewRound1Regressions\n");
}

}  // namespace

int main() {
  TestGeometryAndState();
  TestFamilyDetection();
  TestQuantEmbeddingBitExact();
  TestPackReaderFailClosedAndTransforms();
  TestReviewRound1Regressions();
  std::printf("ALL INKLING2 PACK READER TESTS PASSED\n");
  return 0;
}
