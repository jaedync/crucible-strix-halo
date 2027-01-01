// SPDX-License-Identifier: Apache-2.0
// Pure-host C++20 unit tests for Meta Muse-Glimmer-1.5-30B:
//   - config.json parsing & geometry validation (including 3:1 SWA/NoPE schedule)
//   - dense BF16 & EXL3 mul1 (K=3, 3.5, 4, 5, 6, 8) pack validation + vision-tensor tolerance
//   - exact CPU math oracle: embed_norm vs raw embed, centered pre/post norms (1e-5 / 1e-8),
//     weightless QK norm + qk_scale_factor, SWA masking, global NoPE, sigmoid gate_proj,
//     output_multiplier + final_logit_softcapping, prefill == serial decode, 31-node tree == serial
//   - DFlash2 EXL3 & dense pack validation, context commit, block draft, candidate selector,
//     and tree speculative verification matching serial greedy target output.
#include "../../engine/ffi/muse_glimmer_backend.h"
#include "../../engine/model/muse_glimmer/cpu_forward.h"
#include "../../engine/model/muse_glimmer/dflash_cpu_forward.h"
#include "../../engine/model/muse_glimmer/forward_graph_cache.h"
#include "../../engine/model/muse_glimmer/dflash_geometry.h"
#include "../../engine/model/muse_glimmer/dflash_pack.h"
#include "../../engine/model/muse_glimmer/family.h"
#include "../../engine/model/muse_glimmer/geometry.h"
#include "../../engine/model/muse_glimmer/pack_reader.h"
#include "../../engine/model/muse_glimmer/state.h"
#include "../../engine/model/muse_glimmer/verify_plan.h"
#include "../../engine/runtime/kv_page_pool_types.h"

#include "vision_fixture.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <random>
#include <string>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible::muse_glimmer;

namespace {

struct TensorBlob {
  std::string name;
  std::string dtype;
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void WriteSafetensorsFile(const fs::path& path, const std::vector<TensorBlob>& blobs) {
  std::string header = "{";
  uint64_t off = 0;
  for (size_t i = 0; i < blobs.size(); ++i) {
    const auto& b = blobs[i];
    if (i > 0) header += ",";
    header += "\"" + b.name + "\":{\"dtype\":\"" + b.dtype + "\",\"shape\":[";
    for (size_t d = 0; d < b.shape.size(); ++d) {
      if (d > 0) header += ",";
      header += std::to_string(b.shape[d]);
    }
    header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + b.bytes.size()) + "]}";
    off += b.bytes.size();
  }
  header += "}";
  std::ofstream f(path, std::ios::binary);
  assert(bool(f));
  uint64_t hlen = header.size();
  uint8_t len8[8];
  for (int i = 0; i < 8; ++i) len8[i] = uint8_t((hlen >> (8 * i)) & 0xFFu);
  f.write(reinterpret_cast<const char*>(len8), 8);
  f.write(header.data(), std::streamsize(header.size()));
  for (const auto& b : blobs) {
    if (!b.bytes.empty()) f.write(reinterpret_cast<const char*>(b.bytes.data()), std::streamsize(b.bytes.size()));
  }
  assert(bool(f));
}

void WriteIndexJson(const fs::path& dir, const std::string& shard_name, const std::vector<TensorBlob>& blobs) {
  std::ofstream f(dir / "model.safetensors.index.json", std::ios::binary);
  f << "{\"metadata\":{},\"weight_map\":{";
  for (size_t i = 0; i < blobs.size(); ++i) {
    if (i > 0) f << ",";
    f << "\"" << blobs[i].name << "\":\"" << shard_name << "\"";
  }
  f << "}}\n";
}

TensorBlob MakeBf16Blob(const std::string& name, const std::vector<int64_t>& shape, std::mt19937& rng, float scale,
                        float bias = 0.0f) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<uint8_t> bytes(n * sizeof(uint16_t));
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToBf16Bits(bias + dist(rng));
    std::memcpy(bytes.data() + i * 2, &h, 2);
  }
  return {name, "BF16", shape, std::move(bytes)};
}

TensorBlob MakeF16Blob(const std::string& name, const std::vector<int64_t>& shape, std::mt19937& rng, float scale) {
  size_t n = 1;
  for (int64_t d : shape) n *= size_t(d);
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<uint8_t> bytes(n * sizeof(uint16_t));
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits(dist(rng));
    std::memcpy(bytes.data() + i * 2, &h, 2);
  }
  return {name, "F16", shape, std::move(bytes)};
}

void AppendExl3Blobs(std::vector<TensorBlob>& blobs, const std::string& prefix, int in_dim, int out_dim, int k,
                     std::mt19937& rng, float scale = 0.05f) {
  const int A = in_dim / 16;
  const int B = out_dim / 16;
  const int t_dwords = crucible::TileDwords(k);
  const int words_u16 = t_dwords * 2;
  std::vector<uint8_t> tr_bytes(size_t(A) * size_t(B) * size_t(words_u16) * 2);
  for (size_t i = 0; i < tr_bytes.size(); ++i) tr_bytes[i] = uint8_t(rng() & 0xFFu);
  blobs.push_back({prefix + ".trellis", "I16", {A, B, words_u16}, std::move(tr_bytes)});

  std::vector<uint8_t> suh_bytes(size_t(in_dim) * 2);
  std::vector<uint8_t> svh_bytes(size_t(out_dim) * 2);
  for (int i = 0; i < in_dim; ++i) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits((rng() & 1u) ? 1.0f : -1.0f);
    std::memcpy(suh_bytes.data() + size_t(i) * 2, &h, 2);
  }
  for (int o = 0; o < out_dim; ++o) {
    const uint16_t h = crucible::exl3_host::F32ToHalfBits(((rng() & 1u) ? scale : -scale));
    std::memcpy(svh_bytes.data() + size_t(o) * 2, &h, 2);
  }
  blobs.push_back({prefix + ".suh", "F16", {in_dim}, std::move(suh_bytes)});
  blobs.push_back({prefix + ".svh", "F16", {out_dim}, std::move(svh_bytes)});
  std::vector<uint8_t> m_bytes(4);
  const uint32_t marker = kExl3Mul1Marker;
  std::memcpy(m_bytes.data(), &marker, 4);
  blobs.push_back({prefix + ".mul1", "I32", {}, std::move(m_bytes)});
}

std::string MakeTinyTargetConfigJson(const MuseGlimmerGeometry& g) {
  std::string lt = "[";
  std::string lrt = "[";
  for (int l = 0; l < g.layers; ++l) {
    if (l > 0) {
      lt += ",";
      lrt += ",";
    }
    lt += g.IsFullAttn(l) ? "\"full_attention\"" : "\"sliding_attention\"";
    lrt += g.IsFullAttn(l) ? "0" : "500000.0";
  }
  lt += "]";
  lrt += "]";
  return "{\"architectures\":[\"MuseGlimmerForConditionalGeneration\"],\"model_type\":\"muse_glimmer\","
         "\"text_config\":{\"model_type\":\"muse_glimmer_text\",\"hidden_size\":" +
         std::to_string(g.hidden) + ",\"intermediate_size\":" + std::to_string(g.intermediate) +
         ",\"num_hidden_layers\":" + std::to_string(g.layers) +
         ",\"num_attention_heads\":" + std::to_string(g.q_heads) +
         ",\"num_key_value_heads\":" + std::to_string(g.kv_heads) +
         ",\"head_dim\":" + std::to_string(g.head_dim) + ",\"vocab_size\":" + std::to_string(g.vocab) +
         ",\"sliding_window\":" + std::to_string(g.sliding_window) +
         ",\"max_position_embeddings\":" + std::to_string(g.max_context) +
         ",\"bos_token_id\":" + std::to_string(g.bos) + ",\"eos_token_id\":" + std::to_string(g.eos) +
         ",\"pad_token_id\":" + std::to_string(g.pad) +
         ",\"rms_norm_eps\":1e-5,\"post_norm_eps\":1e-8,\"qk_scale_factor\":3.87,"
         "\"output_multiplier\":0.19611613513818404,\"final_logit_softcapping\":20.0,"
         "\"hidden_activation\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,"
         "\"rope_parameters\":{\"rope_theta\":500000.0,\"rope_type\":\"default\"},"
         "\"layer_types\":" +
         lt + ",\"layer_rope_theta\":" + lrt + "}}";
}

std::string MakeTinyDFlashConfigJson(const MuseGlimmerDFlashGeometry& d, int target_layers) {
  std::string lt = "[";
  for (int l = 0; l < d.layers; ++l) {
    if (l > 0) lt += ",";
    lt += "\"sliding_attention\"";
  }
  lt += "]";
  std::string tids = "[";
  for (int i = 0; i < d.num_taps; ++i) {
    if (i > 0) tids += ",";
    tids += std::to_string(d.target_layer_ids[size_t(i)]);
  }
  tids += "]";
  return "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\","
         "\"hidden_size\":" +
         std::to_string(d.hidden) + ",\"intermediate_size\":" + std::to_string(d.intermediate) +
         ",\"num_hidden_layers\":" + std::to_string(d.layers) +
         ",\"num_attention_heads\":" + std::to_string(d.q_heads) +
         ",\"num_key_value_heads\":" + std::to_string(d.kv_heads) +
         ",\"head_dim\":" + std::to_string(d.head_dim) + ",\"rms_norm_eps\":1e-5,"
         "\"rope_parameters\":{\"rope_theta\":500000.0,\"rope_type\":\"default\"},"
         "\"vocab_size\":" +
         std::to_string(d.vocab) + ",\"max_position_embeddings\":" + std::to_string(d.max_context) +
         ",\"hidden_act\":\"silu\",\"attention_bias\":false,\"tie_word_embeddings\":false,\"is_causal\":false,"
         "\"num_target_layers\":" +
         std::to_string(target_layers) + ",\"sliding_window\":" + std::to_string(d.sliding_window) +
         ",\"use_sliding_window\":true,\"layer_types\":" + lt +
         ",\"dflash_config\":{\"block_size\":" + std::to_string(d.block_size) +
         ",\"mask_token_id\":" + std::to_string(d.mask_token_id) + ",\"target_layer_ids\":" + tids +
         ",\"conv_kernel_size\":" + std::to_string(d.conv_taps) +
         ",\"conv_group_size\":" + std::to_string(d.conv_group_size) +
         ",\"selector_rank\":" + std::to_string(d.selector_rank) +
         ",\"selector_top_k\":" + std::to_string(d.selector_top_k) + "}}";
}

fs::path CreateSyntheticTargetPack(const fs::path& dir, const MuseGlimmerGeometry& g, bool exl3, uint32_t seed) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  {
    std::ofstream cf(dir / "config.json");
    cf << MakeTinyTargetConfigJson(g);
  }
  std::mt19937 rng(seed);
  std::vector<TensorBlob> blobs;
  const std::string kp = "model.language_model.";
  blobs.push_back(MakeBf16Blob(kp + "embed_tokens.weight", {g.vocab, g.hidden}, rng, 0.5f));
  blobs.push_back(MakeBf16Blob(kp + "norm.weight", {g.hidden}, rng, 0.05f, 1.0f));
  // Add an extra vision tensor to prove LM validator ignores vision_tower cleanly.
  blobs.push_back(MakeBf16Blob("model.vision_tower.ln_pre.weight", {16}, rng, 0.1f, 1.0f));

  const int ks[] = {35, 4, 5, 6, 3, 8, 25, 4};
  for (int l = 0; l < g.layers; ++l) {
    const std::string lp = kp + "layers." + std::to_string(l) + ".";
    blobs.push_back(MakeBf16Blob(lp + "input_layernorm.weight", {g.hidden}, rng, 0.05f, 0.0f));
    blobs.push_back(MakeBf16Blob(lp + "post_attention_layernorm.weight", {g.hidden}, rng, 0.05f, 0.0f));
    blobs.push_back(MakeBf16Blob(lp + "pre_feedforward_layernorm.weight", {g.hidden}, rng, 0.05f, 0.0f));
    blobs.push_back(MakeBf16Blob(lp + "post_feedforward_layernorm.weight", {g.hidden}, rng, 0.05f, 0.0f));
    const int kl = ks[l % 8];
    if (exl3) {
      AppendExl3Blobs(blobs, lp + "self_attn.q_proj", g.hidden, g.QDim(), kl, rng);
      AppendExl3Blobs(blobs, lp + "self_attn.k_proj", g.hidden, g.KvDim(), kl, rng);
      AppendExl3Blobs(blobs, lp + "self_attn.v_proj", g.hidden, g.KvDim(), kl, rng);
      AppendExl3Blobs(blobs, lp + "self_attn.gate_proj", g.hidden, g.QDim(), kl, rng);
      AppendExl3Blobs(blobs, lp + "self_attn.o_proj", g.QDim(), g.hidden, kl, rng);
      AppendExl3Blobs(blobs, lp + "mlp.gate_proj", g.hidden, g.intermediate, kl, rng);
      AppendExl3Blobs(blobs, lp + "mlp.up_proj", g.hidden, g.intermediate, kl, rng);
      AppendExl3Blobs(blobs, lp + "mlp.down_proj", g.intermediate, g.hidden, kl, rng);
    } else {
      blobs.push_back(MakeBf16Blob(lp + "self_attn.q_proj.weight", {g.QDim(), g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "self_attn.k_proj.weight", {g.KvDim(), g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "self_attn.v_proj.weight", {g.KvDim(), g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "self_attn.gate_proj.weight", {g.QDim(), g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "self_attn.o_proj.weight", {g.hidden, g.QDim()}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "mlp.gate_proj.weight", {g.intermediate, g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "mlp.up_proj.weight", {g.intermediate, g.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(lp + "mlp.down_proj.weight", {g.hidden, g.intermediate}, rng, 0.04f));
    }
  }
  if (exl3) {
    const int padded_vocab = ((g.vocab + 127) / 128) * 128;
    AppendExl3Blobs(blobs, "lm_head", g.hidden, padded_vocab, 6, rng, 0.4f);
  } else {
    blobs.push_back(MakeBf16Blob("lm_head.weight", {g.vocab, g.hidden}, rng, 0.4f));
  }
  WriteSafetensorsFile(dir / "model-00001-of-00001.safetensors", blobs);
  WriteIndexJson(dir, "model-00001-of-00001.safetensors", blobs);
  return dir;
}

fs::path CreateSyntheticDFlashPack(const fs::path& dir, const MuseGlimmerDFlashGeometry& d, int target_layers,
                                   bool exl3, uint32_t seed) {
  fs::remove_all(dir);
  fs::create_directories(dir);
  {
    std::ofstream cf(dir / "config.json");
    cf << MakeTinyDFlashConfigJson(d, target_layers);
  }
  std::mt19937 rng(seed);
  std::vector<TensorBlob> blobs;
  // Mirror Honkware assist6: F16 hidden_projection & conv kernel_projection, BF16 codebooks/base/norms.
  blobs.push_back(MakeF16Blob("candidate_selector.hidden_projection.weight", {d.selector_rank, d.hidden}, rng, 0.05f));
  blobs.push_back(MakeBf16Blob("candidate_selector.predecessor_codebook", {d.vocab, d.selector_rank}, rng, 0.1f));
  blobs.push_back(MakeBf16Blob("candidate_selector.successor_codebook", {d.vocab, d.selector_rank}, rng, 0.1f));
  blobs.push_back(MakeBf16Blob("hidden_norm.weight", {d.hidden}, rng, 0.05f, 1.0f));
  blobs.push_back(MakeBf16Blob("norm.weight", {d.hidden}, rng, 0.05f, 1.0f));
  if (exl3) {
    AppendExl3Blobs(blobs, "fc", d.FeatureWidth(), d.hidden, 6, rng);
  } else {
    blobs.push_back(MakeBf16Blob("fc.weight", {d.hidden, d.FeatureWidth()}, rng, 0.04f));
  }
  for (int l = 0; l < d.layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    blobs.push_back(MakeBf16Blob(p + "attention_conv.base_kernel", {2, d.conv_taps, d.hidden}, rng, 0.1f));
    blobs.push_back(MakeF16Blob(p + "attention_conv.kernel_projection.weight", {d.ConvProjOut(), d.hidden}, rng, 0.04f));
    blobs.push_back(MakeBf16Blob(p + "input_layernorm.weight", {d.hidden}, rng, 0.05f, 1.0f));
    blobs.push_back(MakeBf16Blob(p + "mlp_conv.base_kernel", {2, d.conv_taps, d.hidden}, rng, 0.1f));
    blobs.push_back(MakeF16Blob(p + "mlp_conv.kernel_projection.weight", {d.ConvProjOut(), d.hidden}, rng, 0.04f));
    blobs.push_back(MakeBf16Blob(p + "post_attention_layernorm.weight", {d.hidden}, rng, 0.05f, 1.0f));
    blobs.push_back(MakeBf16Blob(p + "self_attn.q_norm.weight", {d.head_dim}, rng, 0.05f, 1.0f));
    blobs.push_back(MakeBf16Blob(p + "self_attn.k_norm.weight", {d.head_dim}, rng, 0.05f, 1.0f));
    const int k = (l == 0) ? 35 : 6;
    if (exl3) {
      AppendExl3Blobs(blobs, p + "self_attn.q_proj", d.hidden, d.QDim(), k, rng);
      AppendExl3Blobs(blobs, p + "self_attn.k_proj", d.hidden, d.KvDim(), k, rng);
      AppendExl3Blobs(blobs, p + "self_attn.v_proj", d.hidden, d.KvDim(), k, rng);
      AppendExl3Blobs(blobs, p + "self_attn.o_proj", d.QDim(), d.hidden, k, rng);
      AppendExl3Blobs(blobs, p + "mlp.gate_proj", d.hidden, d.intermediate, k, rng);
      AppendExl3Blobs(blobs, p + "mlp.up_proj", d.hidden, d.intermediate, k, rng);
      AppendExl3Blobs(blobs, p + "mlp.down_proj", d.intermediate, d.hidden, k, rng);
    } else {
      blobs.push_back(MakeBf16Blob(p + "self_attn.q_proj.weight", {d.QDim(), d.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "self_attn.k_proj.weight", {d.KvDim(), d.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "self_attn.v_proj.weight", {d.KvDim(), d.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "self_attn.o_proj.weight", {d.hidden, d.QDim()}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "mlp.gate_proj.weight", {d.intermediate, d.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "mlp.up_proj.weight", {d.intermediate, d.hidden}, rng, 0.04f));
      blobs.push_back(MakeBf16Blob(p + "mlp.down_proj.weight", {d.hidden, d.intermediate}, rng, 0.04f));
    }
  }
  WriteSafetensorsFile(dir / "model.safetensors", blobs);
  return dir;
}

float MaxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

void TestGeometryAndConfig() {
  static_assert(kMuseGlimmer15_30B.IsValid());
  static_assert(kMuseGlimmer15_30B.TotalSlidingLayers() == 39);
  static_assert(kMuseGlimmer15_30B.TotalFullLayers() == 13);
  static_assert(!kMuseGlimmer15_30B.IsFullAttn(0) && kMuseGlimmer15_30B.UsesRope(0));
  static_assert(kMuseGlimmer15_30B.IsFullAttn(3) && !kMuseGlimmer15_30B.UsesRope(3));
  static_assert(kMuseGlimmer15DFlash.IsValid());
  static_assert(ValidateDFlashAgainstTarget(kMuseGlimmer15DFlash, kMuseGlimmer15_30B));
  static_assert(DFlashTapAfterLayer(kMuseGlimmer15DFlash, 1) == 0);
  static_assert(DFlashTapAfterLayer(kMuseGlimmer15DFlash, 49) == 4);
  static_assert(DFlashTapAfterLayer(kMuseGlimmer15DFlash, 50) == -1);
  static_assert(kMuseGlimmerTiny.IsValid());
  static_assert(kMuseGlimmerTinyDFlash.IsValid());
  static_assert(ValidateDFlashAgainstTarget(kMuseGlimmerTinyDFlash, kMuseGlimmerTiny));

  // Verify KV sizing on 30B: 39 SWA-2048 BF16 + 13 Full BF16 at 32K ctx.
  const uint64_t kv32k = TargetKvBytes(kMuseGlimmer15_30B, 32768, KvFormat::kBf16);
  const uint64_t want_swa = 39ULL * 2048ULL * 2ULL * 256ULL * 2ULL;
  const uint64_t want_full = 13ULL * 32768ULL * 2ULL * 256ULL * 2ULL;
  assert(kv32k == want_swa + want_full);
  assert(DFlashRingKvBytes(kMuseGlimmer15DFlash) == 5ULL * 2048ULL * 2ULL * 1024ULL * 2ULL);

  // Parse synthetic config and verify fail-closed checks on non-NoPE full layer.
  const auto parsed = ParseMuseGlimmerConfigText(MakeTinyTargetConfigJson(kMuseGlimmerTiny));
  assert(parsed == kMuseGlimmerTiny);
  std::string bad_nope = MakeTinyTargetConfigJson(kMuseGlimmerTiny);
  const size_t zero_pos = bad_nope.find(",0,");
  assert(zero_pos != std::string::npos);
  bad_nope.replace(zero_pos, 3, ",500000.0,");
  bool threw = false;
  try {
    (void)ParseMuseGlimmerConfigText(bad_nope);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw);

  // Verify DFlash config parser.
  const auto dp = ParseDFlashConfigText(MakeTinyDFlashConfigJson(kMuseGlimmerTinyDFlash, kMuseGlimmerTiny.layers),
                                        kMuseGlimmerTiny);
  assert(dp == kMuseGlimmerTinyDFlash);
}

void TestTargetMathAndPrefillVsDecode(const fs::path& root) {
  const auto g = kMuseGlimmerTiny;
  for (bool exl3 : {false, true}) {
    const fs::path dir = CreateSyntheticTargetPack(root / (exl3 ? "target_exl3" : "target_dense"), g, exl3, 100 + exl3);
    assert(IsMuseGlimmerCheckpoint(dir.string()));
    st::Checkpoint ck(dir.string());
    const PackSummary sum = ValidatePack(ck, g);
    assert(sum.format == (exl3 ? PackFormat::kExl3Mul1 : PackFormat::kDenseBf16));
    assert(sum.lm_head_out_dim == (exl3 ? 256 : g.vocab));
    HostModelWeights w = LoadHostModelWeights(ck, g);

    // 1. Prefill (12 tokens, exceeding sliding_window=8!) == 12 x single-token serial decode.
    const std::vector<int> prompt = {1, 5, 17, 42, 99, 123, 7, 19, 200, 15, 88, 240};
    MuseGlimmerCpuState st_prefill(g, 32), st_serial(g, 32);
    const auto logits_prefill = ForwardTokensCpu(w, prompt, st_prefill, /*all_rows=*/true, /*bf16_act=*/false);
    std::vector<float> logits_serial;
    for (int tok : prompt) {
      const int one[1] = {tok};
      const auto row = ForwardTokensCpu(w, one, st_serial, /*all_rows=*/false, /*bf16_act=*/false);
      logits_serial.insert(logits_serial.end(), row.begin(), row.end());
    }
    assert(st_prefill.pos == int(prompt.size()) && st_serial.pos == int(prompt.size()));
    assert(MaxAbsDiff(logits_prefill, logits_serial) == 0.0f);

    // 2. Verify softcap bounds: all logits strictly within [-20, 20].
    for (float lv : logits_prefill) {
      assert(std::isfinite(lv) && std::fabs(lv) <= g.final_logit_softcap + 1e-6f);
    }

    // 3. Verify SWA-8 window masking vs Global Full attention sensitivity!
    // At pos = 12, mutating KV at pos = 0 on a sliding layer (outside window [5..12]) MUST NOT change pos=12 logits,
    // while mutating KV at pos = 0 on a global layer (layer 3) MUST change pos=12 logits!
    const int probe[1] = {33};
    MuseGlimmerCpuState st_base = st_prefill;
    const auto base_out = ForwardTokensCpu(w, probe, st_base);

    MuseGlimmerCpuState st_swa_old = st_prefill;
    // Wait: at pos=12 with swa_cap=8, ring slot 0 holds pos=8 (inside window [5..12])!
    // Slot 4 holds pos=4 (the oldest entry, OUTSIDE window [5..12] since 12 - 8 + 1 = 5)!
    st_swa_old.KeyRow(0, 4)[0] += 100.0f;
    st_swa_old.ValRow(0, 4)[0] += 100.0f;
    const auto swa_old_out = ForwardTokensCpu(w, probe, st_swa_old);
    assert(MaxAbsDiff(base_out, swa_old_out) == 0.0f);

    MuseGlimmerCpuState st_full_old = st_prefill;
    st_full_old.KeyRow(3, 0)[0] += 5.0f;
    st_full_old.ValRow(3, 0)[0] += 5.0f;
    const auto full_old_out = ForwardTokensCpu(w, probe, st_full_old);
    assert(MaxAbsDiff(base_out, full_old_out) > 1e-4f);

    // 4. Verify output gate_proj and qk_scale_factor and output_multiplier actually influence output.
    HostModelWeights w_gate = w;
    if (!exl3) {
      for (float& x : w_gate.layers[0].gate_proj.dense) x += 2.0f;
      MuseGlimmerCpuState st_g = st_prefill;
      const auto gate_out = ForwardTokensCpu(w_gate, probe, st_g);
      assert(MaxAbsDiff(base_out, gate_out) > 1e-4f);
    }

    // 5. Verify 31-node rooted Tree verification matches independent serial decode on EVERY node!
    crucible::dflash::Tree tree;
    tree.tokens[0] = 55;
    for (int r = 1; r < 16; ++r) tree.Append(10 + r);
    for (int r = 16; r < 31; ++r) tree.Split((r - 16) % 15, 100 + r);
    assert(tree.Valid());
    const auto paths = crucible::dflash::Layout(tree);
    MuseGlimmerCpuState st_tree = st_prefill;
    const auto tree_logits = ForwardTokensCpu(w, tree.Inputs(), st_tree, /*all_rows=*/true, /*bf16_act=*/false,
                                              nullptr, &paths);
    assert(st_tree.pos == st_prefill.pos);  // tree forward must not mutate state
    for (int node : {0, 5, 15, 16, 23, 30}) {
      MuseGlimmerCpuState st_branch = st_prefill;
      std::vector<int> branch_toks;
      for (int j = 0; j <= paths.depth[node]; ++j) branch_toks.push_back(tree.tokens[size_t(paths.key[node][j])]);
      const auto branch_logits = ForwardTokensCpu(w, branch_toks, st_branch, /*all_rows=*/false, /*bf16_act=*/false);
      std::vector<float> node_row(tree_logits.begin() + size_t(node) * size_t(g.vocab),
                                  tree_logits.begin() + size_t(node + 1) * size_t(g.vocab));
      assert(MaxAbsDiff(branch_logits, node_row) == 0.0f);
    }
  }
}

void TestDFlash2AndSpecVerify(const fs::path& root) {
  const auto g = kMuseGlimmerTiny;
  const auto d = kMuseGlimmerTinyDFlash;
  const fs::path tdir = CreateSyntheticTargetPack(root / "df_target_exl3", g, /*exl3=*/true, 777);
  st::Checkpoint tck(tdir.string());
  const HostModelWeights tw = LoadHostModelWeights(tck, g);

  for (bool exl3 : {false, true}) {
    const fs::path ddir = CreateSyntheticDFlashPack(root / (exl3 ? "df_exl3" : "df_dense"), d, g.layers, exl3, 888 + exl3);
    const auto dsum = ValidateDFlashPack((ddir / "model.safetensors").string(), d);
    assert(dsum.format == (exl3 ? PackFormat::kExl3Mul1 : PackFormat::kDenseBf16));
    assert(dsum.tensor_count == (exl3 ? (5 + d.layers * 8 + (1 + d.layers * 7) * 4) : (5 + d.layers * 8 + 1 + d.layers * 7)));
    const MuseGlimmerDFlashWeights dw = LoadDFlashWeights((ddir / "model.safetensors").string(), d);

    // Run target prefill with feature tap capture, commit to DFlash2 context, draft block, build tree, verify!
    const std::vector<int> prompt = {1, 11, 22, 33, 44, 55, 66, 77, 88, 99};
    MuseGlimmerCpuState tst(g, 48);
    std::vector<float> taps(prompt.size() * size_t(d.FeatureWidth()));
    CpuTapCapture cap{d.target_layer_ids.data(), d.num_taps, taps.data(), int(prompt.size())};
    const auto prefill_logits = ForwardTokensCpu(tw, prompt, tst, /*all_rows=*/false, /*bf16_act=*/false, &cap);
    const int anchor = DFlashArgmax(prefill_logits.data(), g.vocab);

    MuseGlimmerDFlashState dst(d);
    CommitDFlashContext(dw, taps.data(), int(prompt.size()), 0, &dst);
    assert(dst.end == int(prompt.size()) && dst.valid == int(prompt.size()));

    // Raw embed_tokens (WITHOUT embed_norm) for [anchor, MASK x (B-1)].
    std::vector<float> embeds(size_t(d.block_size) * size_t(d.hidden));
    EmbedTokenRawCpu(tw, anchor, embeds.data());
    for (int i = 1; i < d.block_size; ++i) {
      EmbedTokenRawCpu(tw, d.mask_token_id, embeds.data() + size_t(i) * size_t(d.hidden));
    }
    const auto draft_h = DraftDFlashBlock(dw, dst, embeds.data(), tst.pos);
    assert(int(draft_h.size()) == d.Proposals() * d.hidden);

    std::vector<int> cand_ids(static_cast<size_t>(d.Proposals() * d.selector_top_k));
    std::vector<float> unary(cand_ids.size());
    DFlashCandidates(d, tw, draft_h.data(), d.Proposals(), cand_ids.data(), unary.data());
    for (int cid : cand_ids) assert(cid >= 0 && cid < g.vocab);  // padded head rows [250..255] excluded!

    const auto hproj = DFlashSelectorHidden(dw, draft_h.data(), d.Proposals());
    const auto lattice = BuildDFlashLattice(dw, hproj.data(), cand_ids.data(), unary.data(), d.Proposals(), anchor);
    std::vector<int> path(static_cast<size_t>(d.Proposals())), spine(static_cast<size_t>(d.Proposals()));
    DFlashGreedyWalk(d, lattice.data(), cand_ids.data(), d.Proposals(), path.data(), spine.data());

    // Build rooted verification tree via shared crucible::dflash::Plan and verify lossless greedy match vs serial!
    const auto tree = crucible::dflash::Plan(anchor, spine, cand_ids, d.selector_top_k);
    assert(tree.Valid());
    const auto paths = crucible::dflash::Layout(tree);
    const auto tree_logits = ForwardTokensCpu(tw, tree.Inputs(), tst, /*all_rows=*/true, /*bf16_act=*/false, nullptr,
                                              &paths);
    std::vector<int> spec_emitted;
    const int last = crucible::dflash::Walk(
        tree,
        [&](int row, int) {
          return DFlashArgmax(tree_logits.data() + size_t(row) * size_t(g.vocab), g.vocab);
        },
        [&](int tok, bool) {
          spec_emitted.push_back(tok);
          return false;
        });
    assert(last >= 0 && !spec_emitted.empty());

    // Compare against pure serial autoregressive decode starting from anchor!
    MuseGlimmerCpuState tst_serial = tst;
    int cur = anchor;
    for (int emitted : spec_emitted) {
      const int one[1] = {cur};
      const auto row = ForwardTokensCpu(tw, one, tst_serial);
      const int want = DFlashArgmax(row.data(), g.vocab);
      assert(emitted == want);
      cur = want;
    }

    // Also test sampled walk produces valid probabilities summing to 1.
    std::vector<float> uniforms(static_cast<size_t>(d.Proposals()), 0.37f);
    std::vector<int> spath(static_cast<size_t>(d.Proposals())), stoks(static_cast<size_t>(d.Proposals()));
    std::vector<float> q(static_cast<size_t>(d.Proposals() * d.selector_top_k));
    DFlashSampleWalk(d, lattice.data(), cand_ids.data(), d.Proposals(), uniforms.data(), 0.8f, spath.data(),
                     stoks.data(), q.data());
    for (int e = 0; e < d.Proposals(); ++e) {
      float s = 0.0f;
      for (int c = 0; c < d.selector_top_k; ++c) {
        assert(q[size_t(e * d.selector_top_k + c)] >= 0.0f);
        s += q[size_t(e * d.selector_top_k + c)];
      }
      assert(std::fabs(s - 1.0f) < 1e-5f);
    }
  }
}

void TestReviewRegressionsH6M3() {
  // H6: signed int32 overflow in MuseGlimmerDFlashGeometry::IsValid() must fail closed without UB.
  MuseGlimmerDFlashGeometry bad = kMuseGlimmerTinyDFlash;
  bad.q_heads = 20000000;
  bad.head_dim = 128;
  assert(!bad.IsValid());

  bool threw_overflow = false;
  try {
    const std::string bad_json = R"({
      "architectures": ["DFlash2DraftModel"],
      "is_causal": false,
      "use_sliding_window": true,
      "layer_types": ["sliding_attention", "sliding_attention"],
      "hidden_act": "silu",
      "attention_bias": false,
      "tie_word_embeddings": false,
      "num_target_layers": 8,
      "hidden_size": 128,
      "intermediate_size": 256,
      "num_hidden_layers": 2,
      "num_attention_heads": 20000000,
      "num_key_value_heads": 1,
      "head_dim": 128,
      "vocab_size": 250,
      "max_position_embeddings": 64,
      "sliding_window": 16,
      "rms_norm_eps": 1e-5,
      "rope_theta": 500000.0,
      "dflash_config": {
        "block_size": 8,
        "mask_token_id": 249,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 16,
        "selector_top_k": 4,
        "target_layer_ids": [1, 3, 6]
      }
    })";
    (void)ParseDFlashConfigText(bad_json, kMuseGlimmerTiny);
  } catch (const std::exception&) {
    threw_overflow = true;
  }
  assert(threw_overflow);

  // M3: nested rope_parameters.{sliding_attention,full_attention} must reject unsupported rope_type (e.g. yarn).
  const std::string yarn_cfg = R"({
    "model_type": "muse_glimmer",
    "text_config": {
      "model_type": "muse_glimmer_text",
      "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
      "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 250,
      "sliding_window": 8, "max_position_embeddings": 64,
      "rope_parameters": {
        "sliding_attention": {"rope_type": "yarn", "rope_theta": 500000.0},
        "full_attention": {"rope_theta": 0.0}
      }
    }
  })";
  bool threw_yarn = false;
  try {
    (void)ParseMuseGlimmerConfigText(yarn_cfg);
  } catch (const std::exception&) {
    threw_yarn = true;
  }
  assert(threw_yarn);

  const std::string bad_full_rope = R"({
    "model_type": "muse_glimmer",
    "text_config": {
      "model_type": "muse_glimmer_text",
      "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
      "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 250,
      "sliding_window": 8, "max_position_embeddings": 64,
      "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0},
        "full_attention": {"rope_theta": 10000.0}
      }
    }
  })";
  bool threw_full = false;
  try {
    (void)ParseMuseGlimmerConfigText(bad_full_rope);
  } catch (const std::exception&) {
    threw_full = true;
  }
  assert(threw_full);

  const std::string good_nested_rope = R"({
    "model_type": "muse_glimmer",
    "text_config": {
      "model_type": "muse_glimmer_text",
      "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
      "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 250,
      "sliding_window": 8, "max_position_embeddings": 64,
      "rope_parameters": {
        "sliding_attention": {"rope_type": "default", "rope_theta": 250000.0},
        "full_attention": {"rope_type": "default", "rope_theta": 0.0}
      }
    }
  })";
  const auto parsed = ParseMuseGlimmerConfigText(good_nested_rope);
  assert(std::fabs(parsed.rope_theta - 250000.0f) < 1.0f);
}

template <class Fn>
int CountOpens(const fs::path& path, Fn&& fn) {
  const int fd = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
  assert(fd >= 0 && ::inotify_add_watch(fd, path.c_str(), IN_OPEN | IN_ACCESS | IN_CLOSE_NOWRITE) >= 0);
  fn();
  int opens = 0;
  alignas(inotify_event) char buf[4096];
  for (ssize_t n; (n = ::read(fd, buf, sizeof(buf))) > 0;) {
    for (ssize_t i = 0; i < n;) {
      const auto* e = reinterpret_cast<const inotify_event*>(buf + i);
      assert((e->mask & IN_Q_OVERFLOW) == 0);
      opens += (e->mask & IN_OPEN) != 0;
      i += ssize_t(sizeof(inotify_event) + e->len);
    }
  }
  ::close(fd);
  return opens;
}

template <class Fn>
void ExpectThrows(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
}

void TestSecurityPr9(const fs::path& root) {
  // IMH-02 & L4: saturating DFlashRingKvBytes and sliding_window <= max_context guard.
  {
    auto bad_sw = kMuseGlimmerTinyDFlash;
    bad_sw.sliding_window = bad_sw.max_context + 1;
    assert(!bad_sw.IsValid());

    auto huge = kMuseGlimmerTinyDFlash;
    huge.layers = 1 << 20;
    huge.sliding_window = 1 << 28;
    huge.max_context = 1 << 28;
    huge.q_heads = 1 << 20;
    huge.kv_heads = 1 << 20;
    huge.head_dim = 2;
    assert(huge.IsValid());
    assert(DFlashRingKvBytes(huge) == std::numeric_limits<uint64_t>::max());

    // IMH-02: checked Align256, CheckedAlignUp, and CheckedIntSize throw std::overflow_error.
    auto expect_ovf = [](auto&& fn) {
      bool threw = false;
      try {
        (void)fn();
      } catch (const std::overflow_error&) {
        threw = true;
      }
      assert(threw);
    };
    assert(Align256(0) == 0 && Align256(1) == 256 && Align256(256) == 256);
    assert(CheckedAlignUp(202048, 128) == 202112);
    assert(CheckedIntSize(size_t(std::numeric_limits<int>::max())) == std::numeric_limits<int>::max());
    expect_ovf([] { return Align256(std::numeric_limits<size_t>::max() - 10); });
    expect_ovf([] { return CheckedAlignUp(std::numeric_limits<size_t>::max(), 128); });
    expect_ovf([] { return CheckedIntSize(size_t(std::numeric_limits<int>::max()) + 1); });
  }

  // IMH-07: fail-closed DFlash & target config parsers.
  {
    // rope_parameters.rope_type="yarn" + top-level rope_theta must throw.
    std::string df_yarn = MakeTinyDFlashConfigJson(kMuseGlimmerTinyDFlash, kMuseGlimmerTiny.layers);
    const size_t rp = df_yarn.find(R"("rope_type":"default")");
    assert(rp != std::string::npos);
    df_yarn.replace(rp, 21, R"("rope_type":"yarn")");
    df_yarn.insert(1, R"("rope_theta":500000.0,)");
    ExpectThrows([&] { (void)ParseDFlashConfigText(df_yarn, kMuseGlimmerTiny); });

    // rope_parameters missing rope_type + top-level rope_theta must throw.
    std::string df_no_type = MakeTinyDFlashConfigJson(kMuseGlimmerTinyDFlash, kMuseGlimmerTiny.layers);
    const size_t rt = df_no_type.find(R"(,"rope_type":"default")");
    assert(rt != std::string::npos);
    df_no_type.erase(rt, 22);
    df_no_type.insert(1, R"("rope_theta":500000.0,)");
    ExpectThrows([&] { (void)ParseDFlashConfigText(df_no_type, kMuseGlimmerTiny); });

    // Mismatched top-level and rope_parameters rope_theta must throw.
    std::string df_mismatch = MakeTinyDFlashConfigJson(kMuseGlimmerTinyDFlash, kMuseGlimmerTiny.layers);
    df_mismatch.insert(1, R"("rope_theta":10000.0,)");
    ExpectThrows([&] { (void)ParseDFlashConfigText(df_mismatch, kMuseGlimmerTiny); });

    // hidden_activation="gelu" + hidden_act="silu" must throw.
    const std::string base_target = MakeTinyTargetConfigJson(kMuseGlimmerTiny);
    {
      std::string s = base_target;
      const size_t p = s.find(R"("hidden_activation":"silu")");
      assert(p != std::string::npos);
      s.replace(p, 26, R"("hidden_activation":"gelu","hidden_act":"silu")");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    // Unknown RoPE key (factor) must throw (outer and leaf).
    {
      std::string s = base_target;
      const size_t p = s.find(R"("rope_type":"default")");
      assert(p != std::string::npos);
      s.replace(p, 21, R"("rope_type":"default","factor":2.0)");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    ExpectThrows([&] {
      (void)ParseMuseGlimmerConfigText(R"({
        "model_type": "muse_glimmer",
        "text_config": {
          "model_type": "muse_glimmer_text",
          "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
          "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 250,
          "sliding_window": 8, "max_position_embeddings": 64,
          "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 500000.0, "factor": 2.0},
            "full_attention": {"rope_theta": 0.0}
          }
        }
      })");
    });
    // Duplicate RoPE keys and duplicate top-level keys must throw.
    ExpectThrows([&] {
      (void)ParseMuseGlimmerConfigText(R"({
        "model_type": "muse_glimmer",
        "text_config": {
          "model_type": "muse_glimmer_text",
          "hidden_size": 128, "intermediate_size": 256, "num_hidden_layers": 8,
          "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 128, "vocab_size": 250,
          "sliding_window": 8, "max_position_embeddings": 64,
          "rope_parameters": {
            "sliding_attention": {"rope_type": "yarn", "rope_type": "default", "rope_theta": 500000.0},
            "full_attention": {"rope_theta": 0.0}
          }
        }
      })");
    });
    {
      std::string s = base_target;
      s.insert(1, R"("model_type":"muse_glimmer",)");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    // Invalid top-level model_type and non-object text_config must throw.
    {
      std::string s = base_target;
      const size_t p = s.find(R"("model_type":"muse_glimmer")");
      assert(p != std::string::npos);
      s.replace(p, 27, R"("model_type":"llama")");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(R"({"model_type":"muse_glimmer","text_config":null})"); });
    // eos_token_id: [4294967298] and [] must throw.
    for (const char* bad_eos : {"[4294967298]", "[]"}) {
      std::string s = base_target;
      const std::string want = R"("eos_token_id":)" + std::to_string(kMuseGlimmerTiny.eos);
      const size_t p = s.find(want);
      assert(p != std::string::npos);
      s.replace(p, want.size(), std::string(R"("eos_token_id":)") + bad_eos);
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    // Empty layer_types: [] and layer_rope_theta: [] must throw.
    {
      std::string s = base_target;
      const size_t p = s.find(R"("layer_types":[)");
      const size_t q = s.find(']', p);
      assert(p != std::string::npos && q != std::string::npos);
      s.replace(p, q - p + 1, R"("layer_types":[])");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
    {
      std::string s = base_target;
      const size_t p = s.find(R"("layer_rope_theta":[)");
      const size_t q = s.find(']', p);
      assert(p != std::string::npos && q != std::string::npos);
      s.replace(p, q - p + 1, R"("layer_rope_theta":[])");
      ExpectThrows([&] { (void)ParseMuseGlimmerConfigText(s); });
    }
  }

  // SEC-19 & IMH-04: bpe==0, malformed JSON, single-open load, HF symlinks, FIFO reject.
  {
    const std::string bad_dtype = R"({"x":{"dtype":"Q99","shape":[4096],"data_offsets":[0,0]}})";
    ExpectThrows([&] { (void)ParseDFlashSafetensorsHeader(bad_dtype, bad_dtype.size(), 8 + bad_dtype.size(), "bad"); });
    const std::string bad_json = "{bad";
    ExpectThrows([&] { (void)ParseDFlashSafetensorsHeader(bad_json, bad_json.size(), 8 + bad_json.size(), "bad"); });

    const fs::path sec_dir = root / "sec_pr9";
    fs::remove_all(sec_dir);
    const fs::path raw_df = CreateSyntheticDFlashPack(sec_dir / "raw_df", kMuseGlimmerTinyDFlash, kMuseGlimmerTiny.layers,
                                                      /*exl3=*/true, 901);
    const fs::path blobs = sec_dir / "blobs";
    const fs::path snap = sec_dir / "snapshots" / "rev1";
    fs::create_directories(blobs);
    fs::create_directories(snap);
    const fs::path blob_st = blobs / "df_st";
    const fs::path blob_cfg = blobs / "df_cfg";
    fs::copy_file(raw_df / "model.safetensors", blob_st);
    fs::copy_file(raw_df / "config.json", blob_cfg);
    const fs::path sym_st = snap / "model.safetensors";
    const fs::path sym_cfg = snap / "config.json";
    fs::create_symlink("../../blobs/df_st", sym_st);
    fs::create_symlink("../../blobs/df_cfg", sym_cfg);

    assert(ParseDFlashConfigJson(sym_cfg.string(), kMuseGlimmerTiny) == kMuseGlimmerTinyDFlash);
    assert(CountOpens(blob_st, [&] {
             const auto sum = ValidateDFlashPack(sym_st.string(), kMuseGlimmerTinyDFlash);
             assert(sum.format == PackFormat::kExl3Mul1);
           }) == 1);
    assert(CountOpens(blob_st, [&] {
             const auto w = LoadDFlashWeights(sym_st.string(), kMuseGlimmerTinyDFlash);
             assert(w.format == PackFormat::kExl3Mul1);
           }) == 1);

    // Shape mismatch in ReadFloatF32 / ReadFloatAsBf16 fails closed.
    {
      const dflash_detail::ScopedFd sfd(sym_st.string());
      const auto hdr = dflash_detail::ReadHeaderFromFd(sfd, sym_st.string());
      assert(dflash_detail::ReadFloatF32(hdr, sfd.fd, "norm.weight", {kMuseGlimmerTinyDFlash.hidden}).size() ==
             size_t(kMuseGlimmerTinyDFlash.hidden));
      ExpectThrows([&] {
        (void)dflash_detail::ReadFloatF32(hdr, sfd.fd, "norm.weight", {kMuseGlimmerTinyDFlash.hidden - 1});
      });
      ExpectThrows([&] {
        (void)dflash_detail::ReadFloatAsBf16(hdr, sfd.fd, "norm.weight", {kMuseGlimmerTinyDFlash.hidden + 1});
      });
    }

    // IsMuseGlimmerCheckpoint rejects malformed trailing JSON after valid model_type.
    {
      const fs::path bad_chk = sec_dir / "bad_chk";
      fs::create_directories(bad_chk);
      std::ofstream out(bad_chk / "config.json", std::ios::binary);
      out << R"({"model_type":"muse_glimmer", GARBAGE)";
      out.close();
      assert(!IsMuseGlimmerCheckpoint(bad_chk.string()));
    }

    // FIFO must fail immediately without blocking.
    const fs::path fifo_cfg = sec_dir / "fifo_config.json";
    const fs::path fifo_st = sec_dir / "fifo_model.safetensors";
    assert(::mkfifo(fifo_cfg.c_str(), 0600) == 0);
    assert(::mkfifo(fifo_st.c_str(), 0600) == 0);
    ::alarm(10);
    ExpectThrows([&] { (void)ReadConfigFileBounded(fifo_cfg.string()); });
    ExpectThrows([&] { (void)ParseDFlashConfigJson(fifo_cfg.string(), kMuseGlimmerTiny); });
    ExpectThrows([&] { (void)ReadDFlashSafetensorsHeader(fifo_st.string()); });
    ExpectThrows([&] { (void)ValidateDFlashPack(fifo_st.string(), kMuseGlimmerTinyDFlash); });
    ExpectThrows([&] { (void)LoadDFlashWeights(fifo_st.string(), kMuseGlimmerTinyDFlash); });
    ::alarm(0);
  }
}

void TestPackedPlan() {
  MuseDraftCalibration history;
  const float observations[] = {.9f, .5f, .1f};
  history.Observe(observations, 1);
  assert(history.Predict(.9f) > MuseDraftCalibration{}.Predict(.9f));
  assert(history.Predict(.5f) < MuseDraftCalibration{}.Predict(.5f));
  assert(history.Predict(.1f) == MuseDraftCalibration{}.Predict(.1f));  // censored

  std::array<float, kMaxSpecDrafts> high, low{};
  high.fill(1);
  MusePackedPlan plan;
  plan.Include(0, {}, high);
  assert(plan.Choose(1)[0] == 15);
  plan.Include(1, {}, low);
  plan.Include(2, {}, low);
  plan.Include(3, {}, low);
  // 12 high-confidence drafts and four anchors fit one tile. A thirteenth
  // draft needs another tile and cannot pay for it with these other lanes.
  assert((plan.Choose(4) == MusePackedPlan::Widths{12, 0, 0, 0}));

  MusePackedPlan mixed;
  mixed.Include(0, {}, {});
  mixed.Include(1, {}, std::span(high).first(1));
  mixed.Include(2, {}, std::span(high).first(3));
  mixed.Include(3, {}, std::span(high).first(7));
  assert((mixed.Choose(4) == MusePackedPlan::Widths{0, 1, 3, 7}));

  MusePackedPlan invalid;
  const float scores[] = {NAN, 1};
  invalid.Include(0, {}, scores);
  invalid.Include(1, {}, std::span(high).first(3));
  assert((invalid.Choose(2) == MusePackedPlan::Widths{0, 3}));

  MusePackedPlan wide;
  for (int b = 0; b < 4; ++b) wide.Include(b, {}, high);
  assert((wide.Choose(4) == MusePackedPlan::Widths{11, 11, 11, 11}));
}

void TestDraftWidth() {
  MuseDraftCosts costs;
  auto width = [&](std::initializer_list<const MuseDraftHistory*> histories, int limit = 15) {
    MuseDraftWidth plan;
    for (auto h : histories) plan.Include(*h, limit);
    return plan.Cap(costs);
  };
  assert(width({}) == crucible::ffi::muse_glimmer::kMuseMaxSpecDrafts);
  MuseDraftHistory low, code, high;
  for (int n : {10, 2, 6, 2}) {
    assert(width({&low}) == 15);
    low.Observe(1, 0);
    code.Observe(n, 0);
    high.Observe(12, 0);
  }

  // Learn each eligible width once. Don't probe through sustained full accepts.
  assert(width({&low}) == 15);
  costs.Observe(15, 0.108);
  assert(width({&high}) == 15);
  assert(width({&low}) == 7);
  costs.Observe(7, 0.101);
  assert(width({&low}) == 3);
  costs.Observe(3, 0.100);
  assert(width({&low}) == 15);  // An 8% gain is within the noise margin.
  assert(width({&code}) == 15);
  assert(width({&code, &code, &code, &code}) == 15);
  costs.Observe(15, 0.144);
  assert(width({&low}) == 3);
  assert(width({&code}) == 15);  // One slow pass does not replace the running estimate.

  // Same prefixes, different costs. Seven retains 21 of 24 tokens,
  // including one target token per pass. Three retains only 14.
  costs = {};
  costs.Observe(15, 0.207);
  costs.Observe(7, 0.155);
  costs.Observe(3, 0.132);
  assert(width({&code}) == 7);
  assert(width({&code, &code, &code, &code}) == 7);
  assert(width({&low, &low, &low, &high}) == 15);
  assert(width({&low}, 7) == 3);
  assert(width({&low}, 3) == 3);
  assert(width({&low}, -1) == 1);
  assert(width({&high}, 99) == kMaxSpecDrafts);
  MuseDraftHistory fresh;
  assert(width({&low, &fresh}) == 15);

  for (int i = 0; i < 8; ++i) {
    assert(width({&low}) == 3);
    low.Observe(0, 3);
  }
  assert(width({&low}) == 15);
  low.Observe(0, 0);
  assert(width({&low}) == 3);
  low.Observe(3, 3);
  low.Observe(3, 3);
  assert(width({&low}) == 7);
  low.Observe(7, 7);
  low.Observe(7, 7);
  assert(width({&low}) == 15);

  // One 15/15 probe amid three 7/7 samples used to send three copying
  // lanes and one prose lane straight back to 7 for eight more passes.
  MuseDraftHistory copy, prose, limited;
  for (int i = 0; i < 8; ++i) {
    copy.Observe(7, 7);
    prose.Observe(1, 7);
    limited.Observe(3, 0);
  }
  assert(width({&copy, &copy, &copy, &prose}) == 15);
  for (int i = 0; i < 4; ++i) {
    copy.Observe(15, 0);
    prose.Observe(1, 0);
    assert(width({&copy, &copy, &copy, &prose}) == 15);
  }

  // A slot at its own spec=3 limit must not prevent a peer from widening.
  for (int i = 0; i < 4; ++i) copy.Observe(7, 7);
  MuseDraftWidth mixed;
  mixed.Include(copy, 15);
  mixed.Include(limited, 3);
  assert(mixed.Cap(costs) == 15);

  costs = {};
  costs.Observe(-1, 1);
  costs.Observe(kMaxSpecDrafts + 1, 1);
  for (double dt : {0.0, -1.0, double(NAN), double(INFINITY)}) costs.Observe(7, dt);
  assert(costs.seconds[7] == 0);

  // A new short request warms only the wide graph. Re-probe both widths
  // even when neither wins with the old long-context timings.
  costs.Observe(15, 0.500);
  costs.Observe(7, 0.400);
  costs.Observe(3, 0.350);
  for (int i = 0; i < 4; ++i) costs.Observe(15, 0.207);
  assert(width({&prose}) == 15);
  for (int i = 0; i < 64; ++i) costs.Observe(15, 0.207);
  assert(width({&prose}) == 7);
  costs.Observe(7, 0.155);
  assert(width({&prose}) == 3);
  costs.Observe(3, 0.132);
  assert(width({&prose}) == 3);
}

void TestVerifyDispatch() {
  constexpr auto g = kMuseGlimmer15_30B;
  constexpr size_t cap = 32u * 2 * 2 * g.intermediate;
  static_assert(cap * sizeof(float) == 10223616);
  const auto check = [&](int in, int out, int front, bool split) {
    const int blocks = out / 128;
    assert(SelectMuseFrontSplits(in, out, 4) == front);
    auto plan = [&](size_t floats, size_t counters) {
      return MuseVerifySplitCount(64, blocks, front, floats, counters);
    };
    assert(plan(cap, blocks) == (split ? 2 : 0));
    const size_t need = size_t(out) * 64 * front;
    assert(plan(need - 1, blocks) == 0);
    assert(plan(need, blocks - 1) == 0);
    if (split) assert(plan(need, blocks) == 2);
    assert(MuseVerifySplitCount(65, blocks, front, cap, blocks) == 0);
  };
  check(g.hidden, 2 * (g.QDim() + g.KvDim()), 4, true);
  check(g.QDim(), g.hidden, 4, true);
  check(g.intermediate, g.hidden, 6, true);
  check(g.hidden, 2 * g.intermediate, 2, false);
  check(kMuseGlimmer15DFlash.FeatureWidth(), g.hidden, 10, false);
  assert(MuseVerifySplitCount(64, 1, 3, cap, 1) == 0);
  assert(MuseVerifySplitCount(64, 69, 2, cap, 69) == 0);
  for (int b = 1; b <= 8; ++b) {
    for (int r = 2; r <= 32; ++r) {
      assert(!UseMuseSpecGqa4(kMuseGlimmerTiny, b, r, false));
      assert(!UseMuseSpecGqa4(g, b, r, true));
      assert(UseMuseSpecGqa4(g, b, r, false) == (b >= 4 && (b >= 5 || r > 16)));
    }
  }
  auto ratio_two = g;
  ratio_two.kv_heads = 16;
  assert(!UseMuseSpecGqa4(ratio_two, 8, 32, false));
  assert(!UseMuseSpecGqa4(g, 8, 33, false));
}

template <class Kv>
void TestKvRemap() {
  static_assert(kMuseKvPageTokens == crucible::kKvPageTokens);
  static_assert(MuseKvTableEntries(64) == 2 && MuseKvTableEntries(65) == 3);
  constexpr int dim = kMuseGlimmer15_30B.KvDim();
  constexpr int visits = kMuseGlimmer15_30B.TotalFullLayers();
  constexpr int rows = 64;
  constexpr int page_size = visits * 2 * rows * dim;
  std::vector<Kv> pool(3 * page_size);
  uint8_t* pages[3]{};
  const MuseKvView<Kv> captured{nullptr, nullptr, pages, visits - 1};
  std::array<int, 3> physical{0, 1, 2};
  std::mt19937 rng(731);
  for (int turn = 0; turn < 32; ++turn) {
    std::shuffle(physical.begin(), physical.end(), rng);
    for (int p = 0; p < 3; ++p) pages[p] = reinterpret_cast<uint8_t*>(pool.data() + physical[p] * page_size);
    for (int pos = 0; pos < 3 * rows; ++pos) {
      const auto row = captured.At(pos, dim);
      const int base = physical[pos / rows] * page_size + (visits - 1) * 2 * rows * dim;
      assert(row.k == pool.data() + base + (pos % rows) * dim);
      assert(row.v == pool.data() + base + (rows + pos % rows) * dim);
      for (const int anchor : {pos / rows * rows, pos / rows * rows + rows - 1}) {
        const auto page = captured.Page(anchor, dim);
        assert(page.first == size_t(pos / rows * rows) && page.k == pool.data() + base);
        const auto same = page.At(pos, dim);
        assert(same.k == row.k && same.v == row.v);
      }
    }
    // A tree path can copy the last speculative row across a page boundary.
    const int channel = int(rng() % dim);
    const auto src = captured.At(93, dim);
    src.k[channel] = Kv(10 + turn);
    src.v[channel] = Kv(50 + turn);
    captured.CopyChannel(63, 93, dim, channel);
    const auto dst = captured.At(63, dim);
    assert(dst.k[channel] == Kv(10 + turn) && dst.v[channel] == Kv(50 + turn));
  }
  const MuseKvView<Kv> flat{pool.data(), pool.data() + page_size};
  assert(flat.Page(130, dim).At(64, dim).k == flat.At(64, dim).k);
  assert(flat.At(64, dim).k == pool.data() + 64 * dim);
  assert(flat.At(64, dim).v == pool.data() + page_size + 64 * dim);
  assert(flat.Current(63, 3, 8, dim, false, {}).k == flat.At(2, dim).k);
  const MuseKvView<Kv> stage{pool.data() + 2 * page_size, pool.data() + 2 * page_size + 8 * dim};
  assert(flat.Current(63, 3, 8, dim, false, stage).v == stage.At(3, dim).v);
  assert(captured.Current(63, 3, 8, dim, true, stage).v == captured.At(66, dim).v);
}

void TestFrontSplitsAndGraphCache() {
  // Verify deterministic FrontTile split selection across 30B target, DFlash2 drafter, and Tiny.
  assert(SelectMuseFrontSplits(6656, 4096 + 256 + 256 + 4096, 4) == 4);   // Q+K+V+Gate
  assert(SelectMuseFrontSplits(4096, 6656, 5) == 4);                      // o_proj
  assert(SelectMuseFrontSplits(6656, 19968 * 2, 35) == 2);                // mlp_gate + mlp_up
  assert(SelectMuseFrontSplits(19968, 6656, 4) == 6);                     // mlp_down
  assert(SelectMuseFrontSplits(6656, 202112, 6) == 1);                    // lm_head
  assert(SelectMuseFrontSplits(33280, 6656, 6) == 10);                    // dflash fc
  assert(SelectMuseFrontSplits(6656, 4096 + 1024 + 1024, 6) == 4);        // dflash qkv
  assert(SelectMuseFrontSplits(128, 256, 4) == 1);                        // tiny synthetic
  assert(SelectMuseFrontSplits(6656, 4096, 2) == 0);                      // K=2 uses Crucible fallback
  assert(SelectMuseFrontSplits(6656, 4096, 25) == 0);                     // K=2.5 uses Crucible fallback
  assert(SelectMuseFrontSplits(6656, 4096, 7) == 0);                      // K=7 uses Crucible fallback
  assert(SelectMuseFrontSplits(6656, 4096, 8) == 0);                      // K=8 uses Crucible fallback

  // Verify KV split quantization buckets for B=1 graph stability.
  assert(MuseGraphKvSplitBucket(0) == 0);
  assert(MuseGraphKvSplitBucket(1023) == 0);
  assert(MuseGraphKvSplitBucket(1024) == 4);
  assert(MuseGraphKvSplitBucket(2047) == 4);
  assert(MuseGraphKvSplitBucket(2048) == 8);
  assert(MuseGraphKvSplitBucket(4095) == 8);
  assert(MuseGraphKvSplitBucket(4096) == 16);
  assert(MuseGraphKvSplitBucket(65536) == 16);

  // Verify bounded LRU graph cache: hit, miss, LRU eviction, duplicate guard, and kv_base eviction.
  std::vector<int> destroyed;
  MuseBoundedGraphCache<MuseForwardGraphKey, int> cache(2, [&](int h) { destroyed.push_back(h); });
  MuseForwardGraphKey k1{}, k2{}, k3{}, k4{};
  k1.rows_per_slot = 1;
  k1.slot_kv[0] = 0x1000;
  k1.slot_stage_max_rows[0] = 16;
  k2.rows_per_slot = 16;
  k2.slot_kv[0] = 0x2000;
  k2.slot_stage_max_rows[0] = 16;
  k3.rows_per_slot = 32;
  k3.slot_kv[0] = 0x1000;
  k3.slot_stage_max_rows[0] = 32;
  k4 = k1;
  k4.slot_stage_max_rows[0] = 32;
  assert(!(k4 == k1));
  auto paged = k1;
  paged.slot_page_table[0] = 0x4000;
  assert(!(paged == k1));

  assert(cache.Find(k1) == nullptr);
  cache.Insert(k1, 101);
  cache.Insert(k2, 102);
  assert(cache.size() == 2);
  // Touch k1 so k2 becomes LRU.
  auto* hit = cache.Find(k1);
  assert(hit != nullptr && hit->handle == 101);
  // Inserting k3 evicts k2 (102).
  cache.Insert(k3, 103);
  assert(cache.size() == 2);
  assert(destroyed.size() == 1 && destroyed[0] == 102);
  assert(cache.Find(k2) == nullptr);
  // Duplicate insert destroys the incoming handle and throws.
  bool threw_dup = false;
  try {
    cache.Insert(k1, 999);
  } catch (const std::logic_error&) {
    threw_dup = true;
  }
  assert(threw_dup);
  assert(destroyed.size() == 2 && destroyed[1] == 999);
  // Evict all graphs referencing kv_base 0x1000 (both k1 and k3).
  const size_t evicted = cache.EvictIf([](const MuseForwardGraphKey& k) { return k.slot_kv[0] == 0x1000; });
  assert(evicted == 2 && cache.size() == 0);
  assert(destroyed.size() == 4);
  assert(cache.stats().captures == 3 && cache.stats().replays == 1 && cache.stats().evictions == 1 &&
         cache.stats().invalidations == 2);
}

// Keep the full cursor and turn count. One narrow sliding layer avoids quadratic global attention on the CPU.
void TestWarmLongPrefill(const fs::path& root) {
  auto g = kMuseGlimmerTiny;
  g.max_context = 262144;
  g.sliding_window = 160;
  g.layers = g.q_heads = 1;
  g.hidden = g.intermediate = g.head_dim = 2;
  const auto dir = CreateSyntheticTargetPack(root / "warm", g, false, 431);
  st::Checkpoint ck(dir.string());
  const auto weights = LoadHostModelWeights(ck, g);
  constexpr int rows = 2048, prefix = 148, length = 117290;
  assert(g.TotalFullLayers() == 0);
  crucible::ffi::muse_glimmer::MuseGlimmerHostSession session(weights, 1, g.max_context, rows, 64, nullptr);
  crucible::ffi::OpenRequest request;
  request.ids.assign(prefix + 1, 7);
  request.max_tokens = 1;
  request.default_stop = false;
  size_t cursor = 0;
  for (int id = 1; id <= 512; ++id) {
    request.ids.back() = 10 + id % 200;
    const auto opened = session.Open(id, request);
    assert(opened.front().cached_tokens == (id == 1 ? 0 : prefix));
    const auto events = session.PrefillChunk(id, cursor);
    assert(cursor == request.ids.size() && events.back().kind == CRUCIBLE_EVENT_DONE);
  }
  request.ids.resize(length, 8);
  request.ids[prefix] = 9;
  const auto opened = session.Open(513, request);
  cursor = opened.front().cached_tokens;
  assert(cursor == prefix);
  for (int start = prefix; start < length; start += rows) {
    const auto events = session.PrefillChunk(513, cursor);
    assert(cursor == size_t(std::min(start + rows, length)));
    if (cursor < length) assert(events.empty());
    else assert(events.size() == 2 && events.back().kind == CRUCIBLE_EVENT_DONE);
  }
  assert(!session.Poisoned());
}

void TestHostSessionTurnEndKvCache(const fs::path& root) {
  const auto g = kMuseGlimmerTiny;
  const fs::path dir = CreateSyntheticTargetPack(root / "session_turn_end_dense", g, /*exl3=*/false, 4242);
  crucible::ffi::LoadConfig lcfg{};
  lcfg.checkpoint = dir.string();
  lcfg.context = 64;
  lcfg.prefill_rows = 4;
  crucible::ffi::muse_glimmer::MuseGlimmerHostEngine eng(lcfg);
  crucible::ffi::SessionConfig scfg{};
  scfg.slots = 2;
  scfg.cache_mib = 64;
  auto sess = eng.CreateSession(scfg);
  auto& ms = dynamic_cast<crucible::ffi::muse_glimmer::MuseSessionBase&>(*sess);

  auto prefill_done = [&](uint64_t id, size_t len) {
    crucible::ffi::Events evs;
    size_t cursor = 0;
    while (cursor < len) {
      auto sub = ms.PrefillChunk(id, cursor);
      evs.insert(evs.end(), sub.begin(), sub.end());
    }
    return evs;
  };
  auto copy_last_logits = [&]() {
    assert(eng.LogitRows() == 1);
    std::vector<float> out(size_t(g.vocab));
    eng.CopyLogits(0, 1, out.data());
    return out;
  };

  // Turn 1: prompt len 6 + 5 generated tokens -> KV valid for 6 + 4 = 10 > sliding_window(8)!
  crucible::ffi::OpenRequest r1;
  r1.ids = {1, 7, 13, 19, 25, 31};
  r1.max_tokens = 5;
  r1.temperature = 0.0;
  r1.default_stop = false;
  auto o1 = sess->Open(1, r1);
  assert(o1.size() == 1 && o1[0].cached_tokens == 0);
  std::vector<int> gen1;
  for (const auto& ev : prefill_done(1, r1.ids.size())) {
    if (ev.kind == CRUCIBLE_EVENT_TOKEN) gen1.push_back(ev.token);
  }
  for (int s = 0; s < 4; ++s) {
    for (const auto& ev : sess->Step({1})) {
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) gen1.push_back(ev.token);
    }
  }
  assert(gen1.size() == 5);

  // Turn 2: P1 + R1 + U2 -> restores 10 KV-valid tokens (across SWA wrap-around) and matches cold logits 0.0f!
  crucible::ffi::OpenRequest r2;
  r2.ids = r1.ids;
  r2.ids.insert(r2.ids.end(), gen1.begin(), gen1.end());
  r2.ids.push_back(77);
  r2.ids.push_back(88);
  r2.max_tokens = 2;
  r2.temperature = 0.0;
  auto o2 = sess->Open(2, r2);
  assert(o2.size() == 1 && o2[0].cached_tokens == 10);
  (void)prefill_done(2, r2.ids.size());
  const auto cached_logits = copy_last_logits();
  sess->Close(2);

  crucible::ffi::OpenRequest r2_cold = r2;
  r2_cold.cache_control = "bypass";
  auto o2c = sess->Open(3, r2_cold);
  assert(o2c.size() == 1 && o2c[0].cached_tokens == 0);
  (void)prefill_done(3, r2_cold.ids.size());
  const auto cold_logits = copy_last_logits();
  sess->Close(3);
  assert(MaxAbsDiff(cached_logits, cold_logits) == 0.0f);

  // Tenant isolation check.
  crucible::ffi::OpenRequest r2_other = r2;
  r2_other.tenant[0] = 0xAB;
  auto o_iso = sess->Open(4, r2_other);
  assert(o_iso.size() == 1 && o_iso[0].cached_tokens == 0);
  sess->Close(4);

  // Partial prefill close must NOT capture into cache.
  crucible::ffi::OpenRequest r_part;
  r_part.ids = {2, 4, 6, 8, 10, 12};
  r_part.max_tokens = 2;
  (void)sess->Open(5, r_part);
  size_t c5 = 0;
  (void)ms.PrefillChunk(5, c5);
  assert(c5 == 4);
  sess->Close(5);

  crucible::ffi::OpenRequest r_part2 = r_part;
  r_part2.ids.push_back(14);
  auto o_p2 = sess->Open(6, r_part2);
  assert(o_p2.size() == 1 && o_p2[0].cached_tokens == 0);
  sess->Close(6);
}

// MG-C1 Regression: penalized requests (presence_penalty, frequency_penalty, repetition_penalty)
// must match sampling::RequestPenalties + sampling::Draw for both prompt and continuation tokens.
void TestHostSessionSamplingPenalties(const fs::path& root) {
  const auto g = kMuseGlimmerTiny;
  const fs::path ckpt = CreateSyntheticTargetPack(root / "penalties_target", g, /*exl3=*/false, 5150);
  st::Checkpoint ck(ckpt.string());
  const HostModelWeights w = LoadHostModelWeights(ck, g);
  crucible::ffi::LoadConfig lcfg{};
  lcfg.checkpoint = ckpt.string();
  lcfg.context = 64;
  lcfg.prefill_rows = 4;
  crucible::ffi::muse_glimmer::MuseGlimmerHostEngine eng(lcfg);
  crucible::ffi::SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 0;
  auto sess = eng.CreateSession(sc);
  auto& ms = dynamic_cast<crucible::ffi::muse_glimmer::MuseSessionBase&>(*sess);

  const std::vector<int> prompt = {3, 7, 11, 15, 7, 11};
  struct Case {
    double presence;
    double frequency;
    double repetition;
    int penalty_prompt;
  };
  const Case cases[] = {
      {1.5, 0.0, 1.0, -1},
      {0.0, 1.2, 1.0, -1},
      {0.0, 0.0, 1.8, -1},
      {1.0, 0.5, 1.5, 0},   // output-only penalties (prompt tokens excluded)
      {1.0, 0.5, 1.5, 3},   // continuation: first 3 prompt tokens are prompt, tail 3 are prior output
  };

  uint64_t rid = 1;
  for (const auto& c : cases) {
    crucible::ffi::OpenRequest req;
    req.ids = prompt;
    req.max_tokens = 4;
    req.temperature = 0.0;
    req.presence_penalty = c.presence;
    req.frequency_penalty = c.frequency;
    req.repetition_penalty = c.repetition;
    req.penalty_prompt = c.penalty_prompt;
    req.default_stop = false;
    req.cache_control = "bypass";

    (void)sess->Open(rid, req);
    std::vector<int> got;
    size_t cursor = 0;
    while (cursor < prompt.size()) {
      for (const auto& ev : ms.PrefillChunk(rid, cursor)) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) got.push_back(ev.token);
      }
    }
    for (int s = 0; s < 3; ++s) {
      for (const auto& ev : sess->Step({rid})) {
        if (ev.kind == CRUCIBLE_EVENT_TOKEN) got.push_back(ev.token);
      }
    }
    assert(got.size() == 4);

    // Independent reference using ForwardTokensCpu + RequestPenalties + sampling::Draw.
    crucible::sampling::Options opts;
    opts.temperature = 0.0;
    opts.presence_penalty = c.presence;
    opts.frequency_penalty = c.frequency;
    opts.repetition_penalty = c.repetition;
    opts.penalty_prompt = c.penalty_prompt;
    auto pen = crucible::sampling::RequestPenalties(prompt, opts, g.vocab);
    MuseGlimmerCpuState st(g, 64);
    std::vector<int> want;
    auto logits = ForwardTokensCpu(w, prompt, st);
    int tok = crucible::sampling::Draw(logits, opts, pen, prompt.size());
    want.push_back(tok);
    pen.Add(tok);
    for (int s = 0; s < 3; ++s) {
      const int one[1] = {tok};
      logits = ForwardTokensCpu(w, one, st);
      tok = crucible::sampling::Draw(logits, opts, pen, prompt.size() + size_t(s + 1));
      want.push_back(tok);
      pen.Add(tok);
    }
    assert(got == want);
    ++rid;
  }
}

template<class Fn>
void ExpectVisionError(Fn run) {
  try {
    run();
  } catch (const std::exception&) {
    return;
  }
  assert(false && "invalid vision input was accepted");
}

void TestGeneratedMediaIds(const fs::path& root, const HostVisionWeights& vision) {
  const auto& g = kMuseGlimmerTiny;
  st::Checkpoint ck(CreateSyntheticTargetPack(root / "reserved", g, false, 22).string());
  auto w = LoadHostModelWeights(ck, g);
  crucible::ffi::OpenRequest req;
  req.ids = {1, 11, 17};
  req.default_stop = false;
  req.max_tokens = 2;
  MuseGlimmerCpuState prefix(g, 64);
  auto logits = ForwardTokensCpu(w, req.ids, prefix);
  int winner = DFlashArgmax(logits.data(), g.vocab);
  for (int id : {vision.geom.image_id, vision.geom.video_id}) {
    // Force a reserved prediction without changing the input table or the cached prefix.
    auto* rows = w.lm_head.dense.data();
    if (id != winner) std::swap_ranges(rows + winner * g.hidden, rows + (winner + 1) * g.hidden, rows + id * g.hidden);
    winner = id;
    for (bool enabled : {false, true}) {
      auto state = prefix;
      const int token = enabled ? 0 : id;
      const auto expected = ForwardTokensCpu(w, {&token, 1}, state);
      std::vector<float> actual;
      crucible::ffi::muse_glimmer::MuseGlimmerHostSession session(w, 1, 64, 16, 0, &actual, enabled ? &vision : nullptr);
      session.Open(1, req);
      size_t cursor = 0;
      const auto events = session.PrefillChunk(1, cursor);
      assert(events.size() == 1 && events.front().token == id);
      session.Step({1});
      assert(actual == expected);
    }
  }
}

void TestVisionPack(const fs::path& root) {
  std::string config = MakeTinyTargetConfigJson(kMuseGlimmerTiny);
  config.insert(1, vision_fixture::kConfigFields);
  auto parse = [](const std::string& text) { return ParseVisionConfig(text, kMuseGlimmerTiny); };
  const auto v = parse(config);
  assert(v == kTinyVision);
  for (const auto* field : {"merge_size", "patch_size", "patch_temporal", "image_token_id", "projector_hidden_size",
                            "out_hidden_size", "rope_theta", "num_attention_heads", "layer_norm_eps", "pos_emb_width"}) {
    std::string bad = config;
    const auto value = bad.find(':', bad.find(std::string("\"") + field + "\"")) + 1;
    bad.replace(value, bad.find_first_of(",}", value) - value, "-1");
    ExpectVisionError([&] { parse(bad); });
  }
  for (const auto* field : {"vision_config", "layer_types", "use_ij_pos_encoding", "rope_parameters", "hidden_act",
                            "projector_hidden_act", "full_attention", "image_token_id"}) {
    std::string bad = config;
    bad.insert(bad.find(field), "unused_");
    ExpectVisionError([&] { parse(bad); });
  }
  ExpectVisionError([&] { parse("{\"image_token_id\":248," + config.substr(1)); });
  ExpectVisionError([&] { ParseVisionConfig(config, kMuseGlimmer15_30B); });
  for (int dim : {0, -28, 29, 42, 28 * 4097, 2147483647}) {
    ExpectVisionError([&] { VisionGrid(dim, 28); });
  }
  const fs::path dir = root / "vision";
  fs::create_directories(dir);
  for (bool quant : {false, true}) {
    std::mt19937 rng(832);
    std::vector<TensorBlob> blobs;
    vision_fixture::AddWeights([&](const std::string& name, std::vector<int64_t> shape, bool scale) {
      if (shape.size() == 2 && shape.back() == 1176) blobs.push_back(MakeF16Blob(name, shape, rng, 0.03f));
      else blobs.push_back(MakeBf16Blob(name, shape, rng, 0.03f, scale ? 1.0f : 0.0f));
    }, [&](const std::string& name, int in, int out) {
      if (quant) AppendExl3Blobs(blobs, name, in, out, 6, rng);
      else blobs.push_back(MakeBf16Blob(name + ".weight", {out, in}, rng, 0.04f));
    });
    auto pack = [&] {
      WriteSafetensorsFile(dir / "model.safetensors", blobs);
      WriteIndexJson(dir, "model.safetensors", blobs);
      st::Checkpoint ck(dir.string());
      return LoadVisionWeights(ck, v);
    };
    auto weights = pack();
    if (!quant) TestGeneratedMediaIds(root, weights);
    const auto rgb = vision_fixture::Pixels(56, 84, 11);
    const auto embedding = EncodeVisionCpu(weights, 56, 84, rgb);
    assert(embedding.size() == 6 * 128);
    assert(std::all_of(embedding.begin(), embedding.end(), [](float x) { return std::isfinite(x); }));
    assert(embedding != EncodeVisionCpu(weights, 84, 56, rgb));
    ExpectVisionError([&] { EncodeVisionCpu(weights, 28, 28, rgb); });
    std::swap(blobs[0].shape[0], blobs[0].shape[1]);
    ExpectVisionError(pack);
    std::swap(blobs[0].shape[0], blobs[0].shape[1]);
    if (quant) {
      blobs.back().bytes[0] ^= 1;
      ExpectVisionError(pack);
    }
    blobs.pop_back();
    ExpectVisionError(pack);
  }
}

void RunVisionReference(const fs::path& root) {
  const auto& g = kMuseGlimmerTiny;
  const auto& d = kMuseGlimmerTinyDFlash;
  st::Checkpoint ck((root / "target").string());
  auto w = LoadHostModelWeights(ck, g);
  const auto v = ParseVisionConfig(ReadConfigFileBounded((root / "target/config.json").string()), g);
  auto vision = LoadVisionWeights(ck, v);
  auto draft = LoadDFlashWeights((root / "draft/model.safetensors").string(), d);
  std::vector<uint8_t> rgb(56 * 84 * 3);
  std::ifstream input(root / "image.rgb", std::ios::binary);
  assert(input.read(reinterpret_cast<char*>(rgb.data()), rgb.size()));
  auto encoded = EncodeVisionCpu(vision, 56, 84, rgb);
  std::vector<int> tokens{1, 11, 248, 248, 248, 248, 248, 248, 22};
  std::vector<float> taps(tokens.size() * d.FeatureWidth());
  CpuTapCapture capture{d.target_layer_ids.data(), d.num_taps, taps.data(), int(tokens.size())};
  MuseGlimmerCpuState state(g, 64);
  const VisionSpan span{2, encoded};
  auto logits = ForwardTokensCpu(w, tokens, state, true, false, &capture, nullptr, {&span, 1});
  MuseGlimmerDFlashState context(d);
  CommitDFlashContext(draft, taps.data(), int(tokens.size()), 0, &context);
  std::vector<float> raw(d.block_size * d.hidden);
  for (int i = 0; i < d.block_size; ++i) EmbedTokenRawCpu(w, i ? d.mask_token_id : 33, raw.data() + i * d.hidden);
  auto proposed = DraftDFlashBlock(draft, context, raw.data(), state.pos);
  std::ofstream out(root / "result.f32", std::ios::binary);
  for (const auto* block : {&encoded, &logits, &taps, &proposed}) {
    out.write(reinterpret_cast<const char*>(block->data()), block->size() * sizeof(float));
  }
  out.close();
  assert(out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3 && std::string(argv[1]) == "--vision-reference") {
    RunVisionReference(argv[2]);
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--vision-headers") {
    st::Checkpoint ck(argv[2]);
    const auto config = ReadConfigFileBounded(std::string(argv[2]) + "/config.json");
    const auto v = ParseVisionConfig(config, ParseMuseGlimmerConfigText(config));
    ValidateVisionPack(ck, v);
    std::printf("Validated %d vision layers and projection to %d channels.\n", v.layers, v.text);
    return 0;
  }
  const fs::path root = fs::temp_directory_path() / "crucible_muse_glimmer_cpu_test";
  TestGeometryAndConfig();
  TestVisionPack(root);
  TestReviewRegressionsH6M3();
  TestSecurityPr9(root);
  TestDraftWidth();
  TestPackedPlan();
  TestVerifyDispatch();
  TestKvRemap<uint16_t>();
  TestKvRemap<float>();
  TestFrontSplitsAndGraphCache();
  TestTargetMathAndPrefillVsDecode(root);
  TestDFlash2AndSpecVerify(root);
  TestHostSessionTurnEndKvCache(root);
  TestWarmLongPrefill(root);
  TestHostSessionSamplingPenalties(root);
  fs::remove_all(root);
  std::puts("muse_glimmer CPU geometry, EXL3/dense pack, forward math, tree, and DFlash2 tests passed");
  return 0;
}
