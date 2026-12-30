// Pure-host C++20 unit, integration, protocol, security, and property/fuzz tests for
// GLM-5.3-Flash (glm5_next) image-aware prefix & conversation caching.
#include "../../engine/ffi/glm5next_backend.h"
#include "../../engine/model/glm5next/cpu_ref.h"
#include "../../engine/model/glm5next/vision_cache.h"
#include "../../engine/ffi/glm5next_reserved_frontiers.h"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace crucible;
using namespace crucible::glm5next;
using namespace crucible::ffi;
using namespace crucible::ffi::glm5next;

static thread_local size_t g_fail_alloc_min_bytes = 0;

[[gnu::noinline]] void* operator new(size_t bytes) {
  if (g_fail_alloc_min_bytes && bytes >= g_fail_alloc_min_bytes) {
    g_fail_alloc_min_bytes = 0;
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

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
      ++g_failures;                                                                      \
    }                                                                                    \
  } while (0)

Glm5NextConfig MakeTinyVisionConfig() {
  Glm5NextConfig cfg;
  cfg.geom = kGlm5NextTiny;
  cfg.geom.image_token_id = 60;
  cfg.geom.max_position_embeddings = 128;
  cfg.geom.index_share_for_mtp_iteration = true;
  cfg.layer_types = cfg.geom.DefaultLayerTypes();
  cfg.mlp_layer_types = cfg.geom.DefaultMlpTypes();
  cfg.has_vision = true;
  cfg.vision = kGlm5NextVisionTiny;  // patch_size=4, spatial_merge_size=2 -> unit=8, out_hidden_size=32
  cfg.eos_token_ids = {1, 2, 3};
  return cfg;
}

void WriteTinyVisionConfigJson(const fs::path& dir) {
  fs::create_directories(dir);
  std::ofstream cfg(dir / "config.json");
  cfg << R"({
    "architectures": ["Glm5NextForConditionalGeneration"],
    "model_type": "glm5_next",
    "image_token_id": 60,
    "text_config": {
      "model_type": "glm5_next_text",
      "hidden_size": 32,
      "num_hidden_layers": 4,
      "first_k_dense_replace": 1,
      "intermediate_size": 64,
      "vocab_size": 64,
      "max_position_embeddings": 128,
      "eos_token_id": [1, 2, 3],
      "pad_token_id": 0,
      "mhc": true,
      "hc_mult": 4,
      "hc_sinkhorn_iters": 20,
      "hc_eps": 1e-6,
      "layer_types": ["linear_attention","linear_attention","linear_attention","deepseek_sparse_attention"],
      "mlp_layer_types": ["dense","sparse","sparse","sparse"],
      "linear_attn_config": {
        "num_heads": 4,
        "head_dim": 8,
        "short_conv_kernel_size": 4,
        "gate_lower_bound": -5.0,
        "kda_layers": [0, 1, 2],
        "full_attn_layers": [3]
      },
      "num_attention_heads": 4,
      "num_key_value_heads": 4,
      "q_lora_rank": 16,
      "kv_lora_rank": 12,
      "qk_head_dim": 8,
      "qk_nope_head_dim": 8,
      "qk_rope_head_dim": 0,
      "v_head_dim": 8,
      "mla_use_nope": true,
      "index_n_heads": 2,
      "index_head_dim": 8,
      "index_kpool": 4,
      "index_kpool_compress": true,
      "index_kpool_always_select_tail": true,
      "index_topk": 16,
      "indexer_rope_interleave": true,
      "index_share_for_mtp_iteration": true,
      "n_routed_experts": 8,
      "num_experts_per_tok": 2,
      "n_shared_experts": 1,
      "moe_intermediate_size": 24,
      "n_group": 1,
      "topk_group": 1,
      "norm_topk_prob": true,
      "routed_scaling_factor": 2.5,
      "scoring_func": "sigmoid",
      "topk_method": "noaux_tc",
      "swiglu_limit": 10.0,
      "num_nextn_predict_layers": 1
    },
    "vision_config": {
      "model_type": "glm5_next_vision",
      "depth": 2,
      "hidden_size": 16,
      "intermediate_size": 32,
      "num_heads": 2,
      "image_size": 16,
      "in_channels": 3,
      "patch_size": 4,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "out_hidden_size": 32,
      "projection_intermediate_size": 48,
      "swiglu_limit": 10.0,
      "attention_bias": true,
      "rms_norm_eps": 1e-5
    }
  })";
}

struct ScopedDir {
  fs::path path;
  explicit ScopedDir(const std::string& tag) {
    path = fs::temp_directory_path() / ("glm5_vis_cache_" + tag + "_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~ScopedDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::vector<uint8_t> MakeDeterministicRgb(int h, int w, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> rgb(static_cast<size_t>(h) * static_cast<size_t>(w) * 3u);
  for (auto& b : rgb) b = static_cast<uint8_t>(rng() & 0xFFu);
  return rgb;
}

Glm5NextImageInput WriteImageFile(const fs::path& dir, const std::string& name, int offset, int h, int w,
                                  uint32_t seed, bool uppercase_digest = false) {
  const auto rgb = MakeDeterministicRgb(h, w, seed);
  const fs::path p = dir / name;
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
  assert(out.good());
  std::string dig = Glm5NextImageDigest(h, w, rgb.data(), rgb.size());
  if (uppercase_digest) {
    for (char& c : dig) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return Glm5NextImageInput{offset, h, w, dig, p.string()};
}

// Deterministic pure-host multimodal model runner whose recurrent KDA + MLA KV + last_hidden + logits depend
// non-linearly on EVERY token, EVERY pixel of EVERY image, MoE route, and MTP warmup state.
Glm5NextHostRunner MakeDeterministicHostRunner(const Glm5NextConfig& cfg) {
  Glm5NextHostRunner runner;
  runner.has_vision = cfg.has_vision;
  const int H = cfg.geom.hidden_size;
  const int V = cfg.geom.vocab_size;

  runner.encode_vision = [cfg, H](const float* cthw, int grid_h, int grid_w) -> std::vector<float> {
    const auto& v = cfg.vision;
    const int merge = v.spatial_merge_size;
    const int out_h = grid_h / merge;
    const int out_w = grid_w / merge;
    const int n_tok = out_h * out_w;
    const int H_px = grid_h * v.patch_size;
    const int W_px = grid_w * v.patch_size;
    const size_t total_px = size_t(v.in_channels) * size_t(v.temporal_patch_size) * size_t(H_px) * size_t(W_px);
    std::vector<float> embeds(static_cast<size_t>(n_tok) * static_cast<size_t>(H), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
      double acc0 = 0.0;
      double acc1 = 0.0;
      for (size_t i = 0; i < total_px; ++i) {
        const double val = static_cast<double>(cthw[i]);
        acc0 += val * std::sin(static_cast<double>((i + 1u) * static_cast<size_t>(t + 3)) * 0.07);
        acc1 += val * std::cos(static_cast<double>((i + 5u) * static_cast<size_t>(t + 7)) * 0.11);
      }
      for (int d = 0; d < H; ++d) {
        const double x =
            0.25 * std::sin(acc0 * 0.01 + static_cast<double>(d + 1) * 0.31 + static_cast<double>(t) * 0.73) +
            0.25 * std::cos(acc1 * 0.01 - static_cast<double>(d + 2) * 0.19 + static_cast<double>(t) * 0.41);
        embeds[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d)] = static_cast<float>(x);
      }
    }
    return embeds;
  };

  runner.forward = [cfg, H, V](const std::vector<int>& tokens, const std::vector<float>* image_embeds,
                               const std::vector<int>* image_slot_map, Glm5NextHostSlotState& st, bool warm_mtp,
                               const Glm5NextMoeRoute& route) -> std::vector<float> {
    const auto& g = cfg.geom;
    const size_t conv_len = static_cast<size_t>(g.kda_short_conv_kernel - 1) * 3u * static_cast<size_t>(g.KdaProjWidth());
    const size_t kda_s_len =
        static_cast<size_t>(g.kda_num_heads) * static_cast<size_t>(g.kda_head_dim) * static_cast<size_t>(g.kda_head_dim);
    const float route_bias = static_cast<float>(route.top_k) * 0.03125f + (route.alpha_norm ? 0.125f : 0.0f);

    for (size_t i = 0; i < tokens.size(); ++i) {
      const int pos = st.pos;
      assert(pos < st.max_ctx);
      std::vector<float> emb(static_cast<size_t>(H), 0.0f);
      const int img_slot = (image_slot_map && image_embeds) ? (*image_slot_map)[i] : -1;
      if (img_slot >= 0) {
        const float* src = image_embeds->data() + static_cast<size_t>(img_slot) * static_cast<size_t>(H);
        std::copy_n(src, H, emb.data());
      } else {
        const int tok = tokens[i];
        for (int d = 0; d < H; ++d) {
          emb[static_cast<size_t>(d)] =
              0.3f * std::sin(static_cast<float>(tok * 13 + d * 7 + 1) * 0.17f) +
              0.2f * std::cos(static_cast<float>(tok * 5 - d * 11 + 3) * 0.23f);
        }
      }

      // Update KDA recurrent + conv states from input embedding + previous state.
      double mix_sum = 0.0;
      for (size_t l = 0; l < st.kda.size(); ++l) {
        auto& k = st.kda[l];
        if (!k.conv_state) continue;
        for (size_t c = 0; c < conv_len; ++c) {
          const float prev = k.conv_state[c];
          const float e = emb[c % static_cast<size_t>(H)];
          const float next = std::tanh(prev * 0.75f + e * 0.5f + route_bias + static_cast<float>(pos % 17) * 0.01f);
          k.conv_state[c] = next;
          mix_sum += static_cast<double>(next) * 0.001;
        }
        for (size_t s = 0; s < kda_s_len; ++s) {
          const float prev = static_cast<float>(k.recurrent_state_bf16[s]) / 65535.0f;
          const float e = emb[(s + l) % static_cast<size_t>(H)];
          const float next = std::clamp(0.5f + 0.45f * std::tanh(prev + e + static_cast<float>(mix_sum)), 0.0f, 1.0f);
          k.recurrent_state_bf16[s] = static_cast<uint16_t>(next * 65535.0f);
        }
      }

      // Update MLA FP8 latent KV + pooled indexer + rolling tail from current step.
      for (size_t l = 0; l < st.mla.size(); ++l) {
        auto& m = st.mla[l];
        if (!m.latent_kv_fp8) continue;
        uint8_t* kv_row = m.latent_kv_fp8 + static_cast<size_t>(pos) * static_cast<size_t>(g.kv_lora_rank);
        for (int r = 0; r < g.kv_lora_rank; ++r) {
          const float v = emb[static_cast<size_t>(r % H)] + st.last_hidden[r % H] * 0.35f + route_bias;
          kv_row[r] = F32ToE4m3Fn(v * 2.0f);
        }
        m.latent_kv_scale[pos] = 1.0f + 0.05f * std::fabs(emb[0]);
        if (m.idx_kpool_bf16) {
          const int blk = pos / g.index_kpool;
          const int slot_in_blk = pos % g.index_kpool;
          for (int d = 0; d < g.index_head_dim; ++d) {
            const float kv_f = E4m3FnToF32(kv_row[d % g.kv_lora_rank]);
            m.idx_tail_k[slot_in_blk * g.index_head_dim + d] = kv_f;
            m.idx_tail_gate[slot_in_blk * g.index_head_dim + d] = kv_f * 0.5f;
            float avg = 0.0f;
            for (int b = 0; b <= slot_in_blk; ++b) avg += m.idx_tail_k[b * g.index_head_dim + d];
            avg /= static_cast<float>(slot_in_blk + 1);
            uint32_t bits = 0;
            std::memcpy(&bits, &avg, 4);
            m.idx_kpool_bf16[blk * g.index_head_dim + d] = static_cast<uint16_t>(bits >> 16);
          }
        }
      }

      // Optional MTP warmup state update at pos - 1.
      if (warm_mtp && pos > 0 && !st.mtp_mla.empty() && st.mtp_mla[0].latent_kv_fp8) {
        const int mp = pos - 1;
        uint8_t* mrow = st.mtp_mla[0].latent_kv_fp8 + static_cast<size_t>(mp) * static_cast<size_t>(g.kv_lora_rank);
        for (int r = 0; r < g.kv_lora_rank; ++r) {
          mrow[r] = F32ToE4m3Fn((st.last_hidden[r % H] + emb[r % H]) * 1.5f);
        }
        st.mtp_mla[0].latent_kv_scale[mp] = 1.0f + 0.02f * static_cast<float>(mp % 7);
        st.mtp_warmed_pos = pos;
      }

      // Compute updated last_hidden attending over ALL MLA KV rows [0..pos] + KDA state so ANY earlier KV difference
      // perturbs EVERY subsequent hidden state and output logit!
      std::vector<float> next_h(static_cast<size_t>(H), 0.0f);
      for (int d = 0; d < H; ++d) {
        double acc = static_cast<double>(emb[static_cast<size_t>(d)]) + static_cast<double>(st.last_hidden[d]) * 0.5 +
                     static_cast<double>(route_bias);
        for (size_t l = 0; l < st.mla.size(); ++l) {
          const auto& m = st.mla[l];
          if (!m.latent_kv_fp8) continue;
          for (int p = 0; p <= pos; ++p) {
            const uint8_t* row = m.latent_kv_fp8 + static_cast<size_t>(p) * static_cast<size_t>(g.kv_lora_rank);
            const double val = static_cast<double>(E4m3FnToF32(row[d % g.kv_lora_rank])) *
                               static_cast<double>(m.latent_kv_scale[p]);
            acc += val * (0.05 / static_cast<double>(pos + 1));
          }
        }
        for (size_t l = 0; l < st.kda.size(); ++l) {
          if (st.kda[l].conv_state) acc += static_cast<double>(st.kda[l].conv_state[static_cast<size_t>(d) % conv_len]) * 0.1;
        }
        next_h[static_cast<size_t>(d)] = static_cast<float>(std::tanh(acc));
      }
      std::copy_n(next_h.data(), H, st.last_hidden);
      ++st.pos;
    }

    // Project last_hidden + mtp_warmed_pos (kept independent of mtp_warmed_pos so AR & spec produce identical logits)
    // to vocab logits.
    std::vector<float> logits(static_cast<size_t>(V), 0.0f);
    for (int v = 0; v < V; ++v) {
      double acc = 0.0;
      for (int d = 0; d < H; ++d) {
        const double w = std::sin(static_cast<double>((v + 1) * (d + 3)) * 0.13);
        acc += static_cast<double>(st.last_hidden[d]) * w;
      }
      logits[static_cast<size_t>(v)] = static_cast<float>(acc);
    }
    return logits;
  };
  return runner;
}

struct RunResult {
  std::vector<int> tokens;
  std::vector<float> last_logits;
  std::vector<size_t> cursors;
  uint64_t opened_cached = 0;
  uint64_t done_cached = 0;
  uint64_t images_encoded = 0;
};

RunResult RunSessionTurn(Glm5NextCachedHostSession& sess, uint64_t req_id, const OpenRequest& req,
                         const std::vector<Glm5NextImageInput>& images, bool via_attach = false) {
  RunResult out;
  const uint64_t before_enc = sess.VisionImagesEncoded();
  Events open_evs;
  if (via_attach) {
    open_evs = sess.Open(req_id, req);
    sess.AttachImages(req_id, images);
  } else {
    open_evs = sess.OpenWithImages(req_id, req, images);
  }
  bool saw_opened = false;
  for (const auto& ev : open_evs) {
    if (ev.kind == CRUCIBLE_EVENT_OPENED) {
      saw_opened = true;
      out.opened_cached = ev.cached_tokens;
    }
  }
  CHECK(saw_opened);

  bool done = false;
  auto ingest = [&](const Events& evs) {
    for (const auto& ev : evs) {
      if (ev.kind == CRUCIBLE_EVENT_TOKEN) out.tokens.push_back(ev.token);
      if (ev.kind == CRUCIBLE_EVENT_DONE) {
        done = true;
        out.done_cached = ev.cached_tokens;
      }
    }
  };
  std::optional<size_t> cursor;
  int guard = 0;
  while ((!cursor || *cursor < req.ids.size()) && ++guard < 256) {
    ingest(sess.PrefillChunk(req_id, req.ids.size(), cursor));
    out.cursors.push_back(cursor.value());
  }
  CHECK(cursor.has_value() && *cursor == req.ids.size());
  guard = 0;
  while (!done && ++guard < 256) {
    ingest(req.spec > 0 ? sess.VerifyStep({req_id}) : sess.Step({req_id}));
  }
  CHECK(done);
  if (!via_attach) CHECK(out.opened_cached == out.done_cached);
  out.last_logits = sess.LastCompletedLogits();
  out.images_encoded = sess.VisionImagesEncoded() - before_enc;
  return out;
}

void AssertBitExact(const RunResult& a, const RunResult& b) {
  CHECK(a.tokens == b.tokens);
  CHECK(!a.last_logits.empty() && a.last_logits.size() == b.last_logits.size());
  if (a.last_logits.size() == b.last_logits.size() && !a.last_logits.empty()) {
    CHECK(std::memcmp(a.last_logits.data(), b.last_logits.data(), a.last_logits.size() * sizeof(float)) == 0);
  }
}

void TestCacheKeyAndHelpers() {
  ScopedDir tmp("helpers");
  const Glm5NextConfig cfg = MakeTinyVisionConfig();
  const auto& vg = cfg.vision;  // unit=8
  const int img_tok = cfg.geom.image_token_id;

  // 16x16 with unit=8 -> 2x2 = 4 image tokens.
  const auto imgA = WriteImageFile(tmp.path, "a.rgb", 2, 16, 16, 101u, false);
  const auto imgA_upper = WriteImageFile(tmp.path, "a_up.rgb", 2, 16, 16, 101u, true);
  const auto imgB = WriteImageFile(tmp.path, "b.rgb", 2, 16, 16, 202u, false);
  const auto imgC = WriteImageFile(tmp.path, "c.rgb", 10, 8, 16, 303u, false);  // 1x2 = 2 tokens
  CHECK(imgA.Tokens(vg) == 4 && imgA.End(vg) == 6);
  CHECK(imgC.Tokens(vg) == 2 && imgC.End(vg) == 12);

  std::vector<int> ids = {5, 6, img_tok, img_tok, img_tok, img_tok, 7, 8, 9, 10, img_tok, img_tok, 11, 12};

  // Text-only cache key equals raw ids.
  CHECK(BuildGlm5NextCacheKey(ids, {}, vg) == ids);

  using Imgs = std::vector<Glm5NextImageInput>;

  // Content-hashed negative keys at image spans; case-insensitive hex normalization.
  const auto kA = BuildGlm5NextCacheKey(ids, Imgs{imgA}, vg);
  const auto kA_up = BuildGlm5NextCacheKey(ids, Imgs{imgA_upper}, vg);
  const auto kB = BuildGlm5NextCacheKey(ids, Imgs{imgB}, vg);
  CHECK(kA == kA_up);
  CHECK(kA[0] == 5 && kA[1] == 6 && kA[6] == 7 && kA[7] == 8);
  for (size_t i = 2; i < 6; ++i) {
    CHECK(kA[i] < 0 && kB[i] < 0);
    CHECK(kA[i] != kB[i]);
  }

  // Blank or malformed digest must fail closed in BuildGlm5NextCacheKey.
  {
    Glm5NextImageInput bad = imgA;
    bad.digest.clear();
    bool threw = false;
    try { (void)BuildGlm5NextCacheKey(ids, Imgs{bad}, vg); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    bad.digest = std::string(64, 'g');
    threw = false;
    try { (void)BuildGlm5NextCacheKey(ids, Imgs{bad}, vg); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
  }

  // ClampGlm5NextCachedTokens never cuts inside an image span.
  const Imgs two = {imgA, imgC};  // [2, 6) and [10, 12)
  CHECK(ClampGlm5NextCachedTokens(0, two, vg) == 0);
  CHECK(ClampGlm5NextCachedTokens(2, two, vg) == 2);
  CHECK(ClampGlm5NextCachedTokens(3, two, vg) == 2);
  CHECK(ClampGlm5NextCachedTokens(5, two, vg) == 2);
  CHECK(ClampGlm5NextCachedTokens(6, two, vg) == 6);
  CHECK(ClampGlm5NextCachedTokens(10, two, vg) == 10);
  CHECK(ClampGlm5NextCachedTokens(11, two, vg) == 10);
  CHECK(ClampGlm5NextCachedTokens(12, two, vg) == 12);
  CHECK(ClampGlm5NextCachedTokens(14, two, vg) == 14);

  // Glm5NextCacheFrontiers clamps cascading mid-image grid points cleanly.
  {
    // Grid=8: img0 at [6, 10) and img1 at [10, 18), total len=22.
    // Raw frontier at 16 cuts inside img1 [10, 18) -> clamp to 10 -> align to 8 -> cuts inside img0 [6, 10) -> 0.
    Glm5NextImageInput i0 = imgA;
    i0.offset = 6;  // [6, 10)
    Glm5NextImageInput i1 = WriteImageFile(tmp.path, "i1.rgb", 10, 16, 32, 404u);  // 2x4 = 8 tokens -> [10, 18)
    const auto f_zero = Glm5NextCacheFrontiers(22, 21, 8, 0, Imgs{i0, i1}, vg);
    CHECK(f_zero.empty());

    // Grid=8: img at [12, 20), total len=22. Raw frontier 16 cuts mid-image -> clamps to 12 -> aligns to 8!
    Glm5NextImageInput i2 = i1;
    i2.offset = 12;  // [12, 20)
    const auto f_eight = Glm5NextCacheFrontiers(22, 21, 8, 0, Imgs{i2}, vg);
    CHECK(f_eight.size() == 1 && f_eight[0].position == 8);

    // Same prompt with shared_prefix_tokens=16 (mid-image) preserves Shared retention at position 8.
    const auto f_shared = Glm5NextCacheFrontiers(22, 21, 8, 16, Imgs{i2}, vg);
    CHECK(f_shared.size() == 1 && f_shared[0].position == 8 && f_shared[0].retention == CacheRetention::Shared);
  }

  // Glm5NextImagesPrefixMatch full 256-bit verification + boundary checks.
  const auto metaA = ExtractGlm5NextCachedImageMeta(Imgs{imgA}, vg, 8);
  CHECK(Glm5NextImagesPrefixMatch(metaA, Imgs{imgA}, vg, 8));
  CHECK(Glm5NextImagesPrefixMatch(metaA, Imgs{imgA_upper}, vg, 8));
  CHECK(Glm5NextImagesPrefixMatch(metaA, Imgs{imgA, imgC}, vg, 8));  // imgC starts at 10 >= 8 -> prefix still matches!
  CHECK(!Glm5NextImagesPrefixMatch(metaA, Imgs{imgB}, vg, 8));       // same geometry, different 256-bit digest!
  CHECK(!Glm5NextImagesPrefixMatch(metaA, Imgs{}, vg, 8));           // plain-text prompt must not hit image cache!
  CHECK(!Glm5NextImagesPrefixMatch({}, Imgs{imgA}, vg, 8));          // image prompt must not hit plain-text cache!
  CHECK(!Glm5NextImagesPrefixMatch(metaA, Imgs{imgA}, vg, 4));       // mid-image cut [2, 6) at 4 must be rejected!

  // Glm5NextImagesToEncode skips images strictly before cached_tokens.
  CHECK((Glm5NextImagesToEncode(two, vg, 0) == std::vector<size_t>{0, 1}));
  CHECK((Glm5NextImagesToEncode(two, vg, 6) == std::vector<size_t>{1}));
  CHECK((Glm5NextImagesToEncode(two, vg, 10) == std::vector<size_t>{1}));
  CHECK(Glm5NextImagesToEncode(two, vg, 12).empty());

  // Direct ReservedFrontiers collision safety: identical int keys with DIFFERENT 256-bit digests MUST NOT match!
  {
    Glm5NextHostPinnedBuffer dummy_buf;
    (void)dummy_buf;
    using Pool = ReservedFrontiers<Glm5NextHostSlotState, Glm5NextHostPinnedBuffer>;
    Pool pool(cfg, {64}, size_t(1) << 20, 0, UINT64_MAX);
    ConversationPolicy pol;
    pol.prefill_rows = 8;
    const std::vector<int> fake_colliding_key(16, -42);
    const std::vector<Glm5NextCachedImageMeta> meta_a = {{2, 6, 16, 16, LowercaseGlm5NextHex(imgA.digest)}};
    const std::vector<Glm5NextCachedImageMeta> meta_b = {{2, 6, 16, 16, LowercaseGlm5NextHex(imgB.digest)}};
    const std::vector<Glm5NextCachedImageMeta> meta_mid = {{6, 10, 16, 16, LowercaseGlm5NextHex(imgA.digest)}};

    auto lease = pool.Acquire(64, fake_colliding_key, pol, false, 0, meta_a);
    lease->state->pos = 8;
    // Saving mid-image cut [6, 10) at len=8 must fail closed.
    CHECK(!lease->Save(std::span<const int>(fake_colliding_key).first(8), pol, false, {}, meta_mid));
    // Saving clean cut [2, 6) at len=8 succeeds.
    CHECK(lease->Save(std::span<const int>(fake_colliding_key).first(8), pol, false, {}, meta_a));
    lease.reset();

    // Acquire with identical colliding int key but DIFFERENT 256-bit digest MUST miss (pos == 0)!
    auto miss_b = pool.Acquire(64, fake_colliding_key, pol, false, 0, meta_b);
    CHECK(miss_b->state->pos == 0);
    miss_b.reset();

    // Re-save meta_a and verify meta_a hits while empty (text-only) misses!
    auto l2 = pool.Acquire(64, fake_colliding_key, pol, false, 0, meta_a);
    l2->state->pos = 8;
    CHECK(l2->Save(std::span<const int>(fake_colliding_key).first(8), pol, false, {}, meta_a));
    l2.reset();

    auto hit_a = pool.Acquire(64, fake_colliding_key, pol, false, 0, meta_a);
    CHECK(hit_a->state->pos == 8);
    hit_a.reset();

    auto miss_text = pool.Acquire(64, fake_colliding_key, pol, false, 0, {});
    CHECK(miss_text->state->pos == 0);
  }
  std::printf("[PASS] TestCacheKeyAndHelpers\n");
}

void TestMultimodalSessionCases(bool slot_checkpoints) {
  ScopedDir tmp(slot_checkpoints ? "sess_reserved" : "sess_hostram");
  const Glm5NextConfig cfg = MakeTinyVisionConfig();
  const int img_tok = cfg.geom.image_token_id;
  auto runner = MakeDeterministicHostRunner(cfg);

  const auto imgA = WriteImageFile(tmp.path, "imgA.rgb", 2, 16, 16, 111u);  // [2, 6)
  const auto imgB = WriteImageFile(tmp.path, "imgB.rgb", 2, 16, 16, 222u);  // [2, 6), identical shape, diff pixels
  const auto imgC = WriteImageFile(tmp.path, "imgC.rgb", 18, 16, 16, 333u); // [18, 22)

  auto run_cold = [&](const OpenRequest& req, const std::vector<Glm5NextImageInput>& imgs) {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 0;
    sc.slot_checkpoints = false;
    Glm5NextCachedHostSession cold(cfg, 1, 128, /*prefill_rows=*/8, /*mtp_enabled=*/true, sc, runner);
    return RunSessionTurn(cold, 1, req, imgs);
  };

  SessionConfig sc;
  sc.slots = 2;
  sc.cache_mib = 16;
  sc.host_reserve_mib = 0;
  sc.cache_probation = false;
  sc.slot_checkpoints = slot_checkpoints;
  Glm5NextCachedHostSession sess(cfg, 2, 128, /*prefill_rows=*/8, /*mtp_enabled=*/true, sc, runner);

  auto make_prompt_imgA = [&](const std::vector<int>& tail) {
    std::vector<int> ids = {5, 6, img_tok, img_tok, img_tok, img_tok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    ids.insert(ids.end(), tail.begin(), tail.end());
    return ids;
  };

  // Separate chunks must share one encode even if cross-request reuse is off.
  {
    OpenRequest twice;
    twice.tenant[0] = 0xd1;
    twice.ids = make_prompt_imgA({});
    twice.max_tokens = 1;
    auto later = imgA;
    later.offset = 12;
    std::fill_n(twice.ids.begin() + later.offset, 4, img_tok);
    const auto first = RunSessionTurn(sess, 80, twice, {imgA, later});
    CHECK(first.images_encoded == 1);
    twice.ids.front() = 41;
    const auto hit = RunSessionTurn(sess, 81, twice, {imgA, later});
    CHECK(hit.opened_cached == 0 && hit.images_encoded == 0);
    AssertBitExact(hit, run_cold(twice, {imgA, later}));
    twice.cache_control = "bypass";
    CHECK(RunSessionTurn(sess, 82, twice, {imgA, later}).images_encoded == 1);
    twice.cache_control = "refresh";
    CHECK(RunSessionTurn(sess, 83, twice, {imgA, later}).images_encoded == 1);
  }

  // 1. Follow-up turn reuse past image A -> images_encoded == 0, 0-ULP logits vs cold!
  OpenRequest r1;
  r1.ids = make_prompt_imgA({});  // len=20 -> frontier at 16 (past imgA [2, 6))
  r1.max_tokens = 4;
  r1.default_stop = false;
  const auto t1 = RunSessionTurn(sess, 1, r1, {imgA});
  CHECK(t1.opened_cached == 0 && t1.done_cached == 0);
  CHECK(t1.images_encoded == 1);
  AssertBitExact(t1, run_cold(r1, {imgA}));

  OpenRequest r2 = r1;
  r2.ids = make_prompt_imgA({21, 22, 23, 24, 25, 26, 27, 28});  // len=28
  const auto t2 = RunSessionTurn(sess, 2, r2, {imgA});
  CHECK(t2.opened_cached == 16 && t2.done_cached == 16);
  CHECK(t2.images_encoded == 0);
  AssertBitExact(t2, run_cold(r2, {imgA}));

  // Exact prompt retry under slot_checkpoints hits full prompt (28 tokens, 0 images encoded, even with different seed!).
  if (slot_checkpoints) {
    OpenRequest r2_retry = r2;
    r2_retry.temperature = 0.9;
    r2_retry.top_k = 5;
    r2_retry.seed = 999u;
    const auto t2_retry = RunSessionTurn(sess, 3, r2_retry, {imgA});
    CHECK(t2_retry.opened_cached == 28 && t2_retry.done_cached == 28);
    CHECK(t2_retry.images_encoded == 0);
    AssertBitExact(t2_retry, run_cold(r2_retry, {imgA}));
  }

  // 2. Collision safety: identical (H, W, offset, token_count) image B NEVER false-hits image A!
  const auto t3 = RunSessionTurn(sess, 4, r2, {imgB});
  CHECK(t3.opened_cached == 0 && t3.done_cached == 0);
  CHECK(t3.images_encoded == 1);
  const auto cold_b = run_cold(r2, {imgB});
  AssertBitExact(t3, cold_b);
  CHECK(t3.last_logits != t2.last_logits);

  // Plain-text prompt with literal image_token_id at [2, 6) NEVER false-hits imgA or imgB!
  const auto t_plain = RunSessionTurn(sess, 5, r2, {});
  CHECK(t_plain.opened_cached == 0 && t_plain.done_cached == 0);
  CHECK(t_plain.images_encoded == 0);
  AssertBitExact(t_plain, run_cold(r2, {}));

  // Swapping an image AFTER a cached text prefix stops cleanly BEFORE the swapped image!
  {
    const auto img_off10_a = WriteImageFile(tmp.path, "off10_a.rgb", 10, 16, 16, 511u);  // [10, 14)
    const auto img_off10_b = WriteImageFile(tmp.path, "off10_b.rgb", 10, 16, 16, 522u);  // [10, 14), diff pixels
    OpenRequest rp;
    rp.ids = {30, 31, 32, 33, 34, 35, 36, 37, 38, 39, img_tok, img_tok, img_tok, img_tok, 40, 41, 42, 43, 44, 45};
    rp.shared_prefix_tokens = 8;  // Save grid frontier at 8 (cleanly before img at 10) AND frontier at 16 (after img)
    rp.max_tokens = 3;
    rp.default_stop = false;
    const auto ra = RunSessionTurn(sess, 6, rp, {img_off10_a});
    CHECK(ra.opened_cached == 0 && ra.images_encoded == 1);
    AssertBitExact(ra, run_cold(rp, {img_off10_a}));

    OpenRequest rp_b = rp;
    rp_b.shared_prefix_tokens = 0;
    const auto rb = RunSessionTurn(sess, 7, rp_b, {img_off10_b});
    CHECK(rb.opened_cached == 8 && rb.done_cached == 8);  // Stopped cleanly BEFORE swapped img at offset 10!
    CHECK(rb.images_encoded == 1);
    AssertBitExact(rb, run_cold(rp_b, {img_off10_b}));
  }

  // 3. Multi-image incremental turn: Turn 1 has imgA; Turn 2 keeps imgA and appends imgC -> ViT runs ONLY on imgC!
  {
    OpenRequest rm1 = r1;
    rm1.tenant[0] = 0x11;
    const auto m1 = RunSessionTurn(sess, 8, rm1, {imgA});
    CHECK(m1.opened_cached == 0 && m1.images_encoded == 1);
    AssertBitExact(m1, run_cold(rm1, {imgA}));

    OpenRequest rm2 = rm1;
    rm2.ids = {5, 6, img_tok, img_tok, img_tok, img_tok, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
               17, 18, img_tok, img_tok, img_tok, img_tok, 21, 22, 23, 24, 25, 26};  // imgC at [18, 22), len=28
    const auto m2 = RunSessionTurn(sess, 9, rm2, {imgA, imgC});
    CHECK(m2.opened_cached == 16 && m2.done_cached == 16);
    CHECK(m2.images_encoded == 1);  // ONLY imgC encoded! imgA skipped!
    AssertBitExact(m2, run_cold(rm2, {imgA, imgC}));

    // Turn 3 appends text after BOTH imgA and imgC -> hits at 24, encodes 0 images!
    OpenRequest rm3 = rm2;
    rm3.ids.insert(rm3.ids.end(), {27, 28, 29, 30});  // len=32
    const auto m3 = RunSessionTurn(sess, 10, rm3, {imgA, imgC});
    CHECK(m3.opened_cached == 24 && m3.done_cached == 24);
    CHECK(m3.images_encoded == 0);
    AssertBitExact(m3, run_cold(rm3, {imgA, imgC}));
  }

  // 4. cache_control="bypass" / "refresh", tenant isolation, phase isolation, MTP isolation!
  {
    OpenRequest iso = r2;
    iso.tenant[0] = 0x22;
    const auto p1 = RunSessionTurn(sess, 11, iso, {imgA});
    CHECK(p1.opened_cached == 0 && p1.images_encoded == 1);

    // bypass: cached=0, encodes imgA, does NOT poison existing entry.
    OpenRequest byp = iso;
    byp.cache_control = "bypass";
    const auto pb = RunSessionTurn(sess, 12, byp, {imgA});
    CHECK(pb.opened_cached == 0 && pb.done_cached == 0 && pb.images_encoded == 1);
    AssertBitExact(pb, run_cold(byp, {imgA}));

    // Different tenant: never hits tenant 0x22.
    OpenRequest other_t = iso;
    other_t.tenant[0] = 0x33;
    const auto pt = RunSessionTurn(sess, 13, other_t, {imgA});
    CHECK(pt.opened_cached == 0 && pt.images_encoded == 1);
    AssertBitExact(pt, run_cold(other_t, {imgA}));

    // Changing the text route invalidates the KV prefix but not the image rows.
    OpenRequest phased = iso;
    phased.phases.in_thinking = true;
    phased.phases.think_end_id = 5;
    phased.phases.think_moe_top_k = 4;
    const auto pp = RunSessionTurn(sess, 14, phased, {imgA});
    CHECK(pp.opened_cached == 0 && pp.images_encoded == 0);
    AssertBitExact(pp, run_cold(phased, {imgA}));
    // Follow-up on same phase DOES hit!
    phased.ids.push_back(49);
    const auto pp2 = RunSessionTurn(sess, 15, phased, {imgA});
    CHECK(pp2.opened_cached == 24 && pp2.images_encoded == 0);
    AssertBitExact(pp2, run_cold(phased, {imgA}));

    // MTP isolation: AR-only (spec=0) producer must not satisfy spec=2 consumer; spec=2 producer satisfies both!
    OpenRequest spec_req = iso;
    spec_req.tenant[0] = 0x44;
    spec_req.spec = 0;
    const auto s0 = RunSessionTurn(sess, 16, spec_req, {imgA});
    CHECK(s0.opened_cached == 0);
    spec_req.spec = 2;
    const auto s2_miss = RunSessionTurn(sess, 17, spec_req, {imgA});
    CHECK(s2_miss.opened_cached == 0 && s2_miss.images_encoded == 0);  // Only the text needs MTP state.
    spec_req.ids.push_back(50);
    const auto s2_hit = RunSessionTurn(sess, 18, spec_req, {imgA});
    CHECK(s2_hit.opened_cached == 24 && s2_hit.images_encoded == 0);
    AssertBitExact(s2_hit, run_cold(spec_req, {imgA}));
    spec_req.spec = 0;
    const auto s0_hit = RunSessionTurn(sess, 19, spec_req, {imgA});
    CHECK(s0_hit.opened_cached == (slot_checkpoints ? 29u : 24u) && s0_hit.images_encoded == 0);
    AssertBitExact(s0_hit, run_cold(spec_req, {imgA}));

    // Legacy two-step Open + AttachImages still reuses multimodal cache (never forces bypass).
    OpenRequest attach_req = spec_req;
    attach_req.ids.push_back(51);
    const auto att = RunSessionTurn(sess, 20, attach_req, {imgA}, /*via_attach=*/true);
    CHECK(att.done_cached == 24 && att.images_encoded == 0);
    AssertBitExact(att, run_cold(attach_req, {imgA}));
  }

  std::printf("[PASS] TestMultimodalSessionCases (slot_checkpoints=%d)\n", slot_checkpoints ? 1 : 0);
}

void TestImagePrefillYields() {
  ScopedDir tmp("yield");
  const auto cfg = MakeTinyVisionConfig();
  const auto runner = MakeDeterministicHostRunner(cfg);
  const auto image = WriteImageFile(tmp.path, "wide.rgb", 6, 16, 32, 606);
  OpenRequest req;
  req.ids.assign(95, 7);
  std::fill(req.ids.begin() + image.offset, req.ids.begin() + image.End(cfg.vision), cfg.geom.image_token_id);
  req.max_tokens = 1;
  req.cache_control = "bypass";
  SessionConfig sc;
  sc.slots = 1;
  sc.cache_mib = 0;
  Glm5NextCachedHostSession single(cfg, 1, 128, 128, false, sc, runner);
  const auto expected = RunSessionTurn(single, 1, req, {image});
  CHECK(expected.cursors == std::vector<size_t>{req.ids.size()});
  for (const size_t rows : {3, 8, 11, 16, 32}) {
    Glm5NextCachedHostSession sess(cfg, 1, 128, int(rows), false, sc, runner);
    // Cancel with live image data, then reuse the same slot.
    sess.OpenWithImages(1, req, {image});
    std::optional<size_t> cursor;
    CHECK(sess.PrefillChunk(1, req.ids.size(), cursor).empty());
    CHECK(cursor == rows);
    sess.Close(1);
    const auto retry = RunSessionTurn(sess, 2, req, {image});
    std::vector<size_t> positions;
    for (size_t pos = rows; pos < req.ids.size(); pos += rows) positions.push_back(pos);
    positions.push_back(req.ids.size());
    CHECK(retry.cursors == positions && retry.images_encoded == 1);
    AssertBitExact(retry, expected);
  }
}

void TestBoundaryMidImageClamping() {
  ScopedDir tmp("boundary");
  const Glm5NextConfig cfg = MakeTinyVisionConfig();
  const int img_tok = cfg.geom.image_token_id;
  auto runner = MakeDeterministicHostRunner(cfg);

  // Image spanning [12, 20) (16x32, unit=8 -> 2x4 = 8 tokens) straddles grid boundary 16 (prefill_rows=8)!
  const auto img_wide = WriteImageFile(tmp.path, "wide.rgb", 12, 16, 32, 606u);
  CHECK(img_wide.Tokens(cfg.vision) == 8 && img_wide.End(cfg.vision) == 20);

  auto run_cold = [&](const OpenRequest& req, const std::vector<Glm5NextImageInput>& imgs) {
    SessionConfig cold_sc;
    cold_sc.slots = 1;
    cold_sc.cache_mib = 0;
    Glm5NextCachedHostSession cold(cfg, 1, 128, 8, false, cold_sc, runner);
    return RunSessionTurn(cold, 1, req, imgs);
  };

  for (bool sc_flag : {false, true}) {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 16;
    sc.host_reserve_mib = 0;
    sc.cache_probation = false;
    sc.slot_checkpoints = sc_flag;
    Glm5NextCachedHostSession sess(cfg, 1, 128, 8, false, sc, runner);

    // Turn 1: len=22, image at [12, 20). Raw frontier 16 is mid-image -> snaps cleanly to 8!
    OpenRequest r1;
    r1.ids = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    r1.ids.insert(r1.ids.end(), 8, img_tok);
    r1.ids.insert(r1.ids.end(), {17, 18});
    r1.max_tokens = 3;
    r1.default_stop = false;
    r1.shared_prefix_tokens = 16;  // Also mid-image -> snaps to 8!
    const auto t1 = RunSessionTurn(sess, 1, r1, {img_wide});
    CHECK(t1.opened_cached == 0 && t1.images_encoded == 1);
    AssertBitExact(t1, run_cold(r1, {img_wide}));

    // Turn 2: len=28 with same wide image at [12, 20). Reuse text at 8, image rows at 12, and save at 24.
    OpenRequest r2 = r1;
    r2.shared_prefix_tokens = 0;
    r2.ids.insert(r2.ids.end(), {19, 20, 21, 22, 23, 24});
    const auto t2 = RunSessionTurn(sess, 2, r2, {img_wide});
    CHECK(t2.opened_cached == 8 && t2.done_cached == 8);
    const std::vector<Glm5NextImageInput> wide_vec = {img_wide};
    CHECK(ClampGlm5NextCachedTokens(t2.opened_cached, wide_vec, cfg.vision) == t2.opened_cached);
    CHECK(t2.images_encoded == 0);
    AssertBitExact(t2, run_cold(r2, {img_wide}));

    // Turn 3: len=32 with same wide image at [12, 20). Now hits at 24 (past image!), images_encoded == 0!
    OpenRequest r3 = r2;
    r3.ids.insert(r3.ids.end(), {25, 26, 27, 28});
    const auto t3 = RunSessionTurn(sess, 3, r3, {img_wide});
    CHECK(t3.opened_cached == 24 && t3.done_cached == 24);
    CHECK(t3.images_encoded == 0);
    AssertBitExact(t3, run_cold(r3, {img_wide}));
  }

  std::printf("[PASS] TestBoundaryMidImageClamping\n");
}

void TestServeJsonProtocolAndSecurity() {
  ScopedDir tmp("serve_proto");
  const fs::path ckpt_dir = tmp.path / "ckpt";
  WriteTinyVisionConfigJson(ckpt_dir);
  const Glm5NextConfig cfg = LoadGlm5NextConfig(ckpt_dir.string());
  auto runner = MakeDeterministicHostRunner(cfg);

  const auto imgA = WriteImageFile(tmp.path, "serveA.rgb", 2, 16, 16, 707u);
  const auto imgB = WriteImageFile(tmp.path, "serveB.rgb", 2, 16, 16, 808u);

  auto make_img_json = [](const Glm5NextImageInput& im) {
    return std::string(R"([{"offset":)") + std::to_string(im.offset) + R"(,"height":)" + std::to_string(im.height) +
           R"(,"width":)" + std::to_string(im.width) + R"(,"digest":")" + im.digest + R"(","path":")" + im.path +
           R"("}])";
  };

  class TestCachedEngine final : public EngineBackend {
   public:
    TestCachedEngine(const LoadConfig& lc, Glm5NextHostRunner runner)
        : cfg_(LoadValidatedConfig(lc.checkpoint)), runner_(std::move(runner)) {
      info_.vocab = cfg_.geom.vocab_size;
      info_.context = lc.context > 0 ? lc.context : cfg_.geom.max_position_embeddings;
      info_.prefill_rows = lc.prefill_rows > 0 ? lc.prefill_rows : 8;
      info_.eos = cfg_.PrimaryEos();
      info_.layers = cfg_.geom.num_hidden_layers;
      info_.hidden = cfg_.geom.hidden_size;
    }
    EngineInfo Info() const override { return info_; }
    std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& sc) override {
      auto s = std::make_unique<Glm5NextCachedHostSession>(cfg_, sc.slots, info_.context, info_.prefill_rows, true, sc,
                                                           runner_);
      last_session_ = s.get();
      return s;
    }
    void CopyLogits(int, int, float*) override {}
    int LogitRows() const override { return 0; }
    Glm5NextCachedHostSession* last_session_ = nullptr;

   private:
    Glm5NextConfig cfg_;
    Glm5NextHostRunner runner_;
    EngineInfo info_;
  };

  TestCachedEngine* eng_ptr = nullptr;
  std::vector<std::string> lines;
  ServeConfig sc{ckpt_dir.string(),
                 {"--ctx", "64", "--streams", "1", "--prefill", "8", "--vision", "1",
                  "--conversation-cache-mib", "16", "--host-reserve-mib", "1024", "--cache-probation", "0"}};
  Glm5NextHostServe srv(
      sc, [&](std::string_view l) { lines.emplace_back(l); },
      [&](const LoadConfig& lc) {
        auto e = std::make_unique<TestCachedEngine>(lc, runner);
        eng_ptr = e.get();
        return e;
      });
  CHECK(eng_ptr && eng_ptr->last_session_);
  CHECK(!lines.empty() && lines[0].find(R"("has_vision":true)") != std::string::npos);

  // Security 1: symlink image path rejected recoverably without leaking filename!
  {
    const fs::path sym = tmp.path / "secret_symlink.rgb";
    fs::create_symlink(imgA.path, sym);
    Glm5NextImageInput bad = imgA;
    bad.path = sym.string();
    const size_t b0 = lines.size();
    srv.Command(R"({"op":"open","request_id":91,"request":{"ids":[5,6,60,60,60,60,7,8,9,10],"max_tokens":1,"images":)" +
                make_img_json(bad) + "}}");
    bool saw_err = false;
    for (size_t i = b0; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos &&
          lines[i].find("secret_symlink") == std::string::npos) {
        saw_err = true;
      }
    }
    CHECK(saw_err);
  }

  // Security 2: FIFO (named pipe) rejected immediately without hanging!
  {
    const fs::path fifo = tmp.path / "img_pipe.fifo";
    CHECK(::mkfifo(fifo.c_str(), 0600) == 0);
    Glm5NextImageInput bad = imgA;
    bad.path = fifo.string();
    const size_t b0 = lines.size();
    srv.Command(R"({"op":"open","request_id":92,"request":{"ids":[5,6,60,60,60,60,7,8,9,10],"max_tokens":1,"images":)" +
                make_img_json(bad) + "}}");
    bool saw_err = false;
    for (size_t i = b0; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos) {
        saw_err = true;
      }
    }
    CHECK(saw_err);
  }

  // Security 3: Wrong SHA-256 digest rejected recoverably at open, leaving serve loop healthy!
  {
    Glm5NextImageInput bad = imgA;
    bad.digest = imgB.digest;  // valid hex64, wrong pixels!
    const size_t b0 = lines.size();
    srv.Command(R"({"op":"open","request_id":93,"request":{"ids":[5,6,60,60,60,60,7,8,9,10],"max_tokens":1,"images":)" +
                make_img_json(bad) + "}}");
    bool saw_err = false;
    for (size_t i = b0; i < lines.size(); ++i) {
      if (lines[i].find(R"("event":"error")") != std::string::npos &&
          lines[i].find(R"("recoverable":true)") != std::string::npos &&
          lines[i].find("digest") != std::string::npos) {
        saw_err = true;
      }
    }
    CHECK(saw_err);
  }

  // Turn 1: open + prefill with imgA (18 tokens -> caches frontier at 16).
  const size_t b1 = lines.size();
  srv.Command(
      R"({"op":"open","request_id":1,"request":{"ids":[5,6,60,60,60,60,7,8,9,10,11,12,13,14,15,16,17,18],"max_tokens":1,"stop_ids":[],"images":)" +
      make_img_json(imgA) + "}}");
  bool t1_open = false;
  for (size_t i = b1; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":0)") != std::string::npos) {
      t1_open = true;
    }
  }
  CHECK(t1_open);
  for (const int pos : {8, 16, 18}) {
    srv.Command(R"({"op":"prefill","request_id":1})");
    CHECK(lines.back().find(R"("cursor":)" + std::to_string(pos)) != std::string::npos);
  }
  CHECK(eng_ptr->last_session_->VisionImagesEncoded() == 1);

  // Turn 2: follow-up extending Turn 1 with imgA -> OPENED reports cached_tokens:16, DONE reports cached_tokens:16,
  // cache_hit:true, prefill_tokens:6, and VisionImagesEncoded stays 1!
  const size_t b2 = lines.size();
  srv.Command(
      R"({"op":"open","request_id":2,"request":{"ids":[5,6,60,60,60,60,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22],"max_tokens":1,"stop_ids":[],"images":)" +
      make_img_json(imgA) + "}}");
  srv.Command(R"({"op":"prefill","request_id":2})");
  bool t2_open = false, t2_done = false;
  for (size_t i = b2; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":16)") != std::string::npos) {
      t2_open = true;
    }
    if (lines[i].find(R"("event":"done")") != std::string::npos &&
        lines[i].find(R"("cache_hit":true,"cached_tokens":16,"prefill_tokens":6)") != std::string::npos) {
      t2_done = true;
    }
  }
  CHECK(t2_open && t2_done);
  CHECK(eng_ptr->last_session_->VisionImagesEncoded() == 1);

  // Turn 3: same tokens, swapped imgB -> OPENED cached_tokens:0, encodes imgB!
  const size_t b3 = lines.size();
  srv.Command(
      R"({"op":"open","request_id":3,"request":{"ids":[5,6,60,60,60,60,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22],"max_tokens":1,"stop_ids":[],"images":)" +
      make_img_json(imgB) + "}}");
  for (const int pos : {8, 16, 22}) {
    srv.Command(R"({"op":"prefill","request_id":3})");
    CHECK(lines.back().find(R"("cursor":)" + std::to_string(pos)) != std::string::npos);
  }
  bool t3_open = false;
  for (size_t i = b3; i < lines.size(); ++i) {
    if (lines[i].find(R"("event":"opened")") != std::string::npos &&
        lines[i].find(R"("cached_tokens":0)") != std::string::npos) {
      t3_open = true;
    }
  }
  CHECK(t3_open);
  CHECK(eng_ptr->last_session_->VisionImagesEncoded() == 2);

  srv.Command(R"({"op":"shutdown"})");
  CHECK(srv.Finish() == 0);
  std::printf("[PASS] TestServeJsonProtocolAndSecurity\n");
}

void TestRandomizedMultimodalPrefixFuzz() {
  ScopedDir tmp("fuzz");
  const Glm5NextConfig cfg = MakeTinyVisionConfig();
  const auto& vg = cfg.vision;
  const int img_tok = cfg.geom.image_token_id;
  auto runner = MakeDeterministicHostRunner(cfg);

  // Pool of 6 distinct images: two identical-shape 8x8 (1 tok), two 8x16 (2 tok), two 16x16 (4 tok).
  struct PoolImg {
    int h, w, toks;
    std::string digest, path;
  };
  std::vector<PoolImg> pool;
  const std::vector<std::pair<int, int>> dims = {{8, 8}, {8, 8}, {8, 16}, {8, 16}, {16, 16}, {16, 16}};
  for (size_t i = 0; i < dims.size(); ++i) {
    auto im = WriteImageFile(tmp.path, "pool_" + std::to_string(i) + ".rgb", 0, dims[i].first, dims[i].second,
                             1000u + static_cast<uint32_t>(i), (i % 2) == 1);
    pool.push_back({dims[i].first, dims[i].second, im.Tokens(vg), im.digest, im.path});
  }

  std::mt19937 rng(20261216u);
  int total_turns = 0;
  int total_hits = 0;
  int total_skipped_images = 0;

  for (int trial = 0; trial < 40; ++trial) {
    const int grid = (trial % 3 == 0) ? 4 : ((trial % 3 == 1) ? 6 : 8);
    const bool sc_flag = (trial % 2 == 0);
    const int slots = (trial % 4 < 2) ? 1 : 2;
    SessionConfig sc;
    sc.slots = slots;
    // Exercise both generous and eviction-pressured budgets.
    sc.cache_mib = (trial % 5 == 0) ? 1 : 16;
    sc.host_reserve_mib = 0;
    sc.cache_probation = (trial % 3 == 0);
    sc.slot_checkpoints = sc_flag;
    Glm5NextCachedHostSession sess(cfg, slots, 128, grid, true, sc, runner);

    auto run_cold = [&](const OpenRequest& req, const std::vector<Glm5NextImageInput>& imgs) {
      SessionConfig cold_sc;
      cold_sc.slots = 1;
      cold_sc.cache_mib = 0;
      Glm5NextCachedHostSession cold(cfg, 1, 128, grid, true, cold_sc, runner);
      return RunSessionTurn(cold, 1, req, imgs);
    };

    std::vector<int> conv_ids;
    std::set<std::pair<StateTenant, std::string>> resident;
    std::vector<Glm5NextImageInput> conv_imgs;
    uint64_t next_id = 1;

    auto append_text = [&](int n) {
      for (int i = 0; i < n; ++i) {
        // Occasionally inject literal image_token_id as plain text to stress key separation!
        if ((rng() % 13u) == 0u) conv_ids.push_back(img_tok);
        else conv_ids.push_back(static_cast<int>(4u + (rng() % 55u)));
      }
    };
    auto append_image = [&]() {
      if (conv_imgs.size() >= 3u) return;
      const auto& p = pool[rng() % pool.size()];
      if (conv_ids.size() + static_cast<size_t>(p.toks) + 8u >= 110u) return;
      Glm5NextImageInput im{static_cast<int>(conv_ids.size()), p.h, p.w, p.digest, p.path};
      conv_ids.insert(conv_ids.end(), static_cast<size_t>(p.toks), img_tok);
      conv_imgs.push_back(std::move(im));
    };

    append_text(2 + static_cast<int>(rng() % 5u));
    if (rng() % 2u) append_image();
    append_text(3 + static_cast<int>(rng() % 6u));

    for (int turn = 0; turn < 10; ++turn) {
      const uint32_t op = rng() % 10u;
      if (turn > 0) {
        if (op < 3u) {
          append_text(2 + static_cast<int>(rng() % 6u));
        } else if (op < 5u) {
          append_image();
          append_text(1 + static_cast<int>(rng() % 4u));
        } else if (op == 5u && !conv_imgs.empty()) {
          // Swap an existing image with an identical-shape different-pixel image!
          const size_t idx = rng() % conv_imgs.size();
          for (const auto& p : pool) {
            if (p.h == conv_imgs[idx].height && p.w == conv_imgs[idx].width &&
                !AsciiEqualIgnoreCase(p.digest, conv_imgs[idx].digest)) {
              conv_imgs[idx].digest = p.digest;
              conv_imgs[idx].path = p.path;
              break;
            }
          }
        } else if (op == 6u) {
          // Exact retry (keep conv_ids & conv_imgs unchanged).
        } else if (op == 7u && conv_ids.size() > 10u) {
          // Fork/truncate back to a safe non-mid-image cut + append different suffix.
          size_t cut = 4u + (rng() % (conv_ids.size() - 6u));
          cut = ClampGlm5NextCachedTokens(cut, conv_imgs, vg);
          if (cut == 0) cut = 2;
          conv_ids.resize(cut);
          conv_imgs.erase(
              std::remove_if(conv_imgs.begin(), conv_imgs.end(),
                             [&](const Glm5NextImageInput& im) { return static_cast<size_t>(im.End(vg)) > cut; }),
              conv_imgs.end());
          append_text(2 + static_cast<int>(rng() % 5u));
        } else {
          append_text(3 + static_cast<int>(rng() % 4u));
        }
      }
      if (conv_ids.size() > 108u) break;

      OpenRequest req;
      req.ids = conv_ids;
      req.max_tokens = 2;
      req.default_stop = false;
      req.spec = (rng() % 3u == 0u) ? 2 : 0;
      if (rng() % 7u == 0u) req.tenant[0] = 1;
      if (rng() % 9u == 0u) req.cache_control = "bypass";
      else if (rng() % 11u == 0u) req.cache_control = "refresh";
      if (rng() % 5u == 0u) {
        req.temperature = 0.8;
        req.top_k = 4;
        req.seed = rng();
      }
      if (rng() % 4u == 0u && req.ids.size() > 4u) {
        req.shared_prefix_tokens = static_cast<int>(1u + (rng() % (req.ids.size() - 2u)));
      }
      // Occasionally run as plain-text even with literal image_token_id present.
      const bool drop_images = (rng() % 12u == 0u);
      const std::vector<Glm5NextImageInput> turn_imgs = drop_images ? std::vector<Glm5NextImageInput>{} : conv_imgs;

      const auto res = RunSessionTurn(sess, next_id++, req, turn_imgs);
      const auto cold = run_cold(req, turn_imgs);
      AssertBitExact(res, cold);
      CHECK(ClampGlm5NextCachedTokens(res.opened_cached, turn_imgs, vg) == res.opened_cached);
      // This small pool fits in the LRU. Count unique misses independently of the implementation.
      std::set<std::string> seen;
      size_t expected_enc = 0;
      for (const auto& img : turn_imgs) {
        if (size_t(img.End(vg)) <= res.opened_cached || !seen.insert(img.digest).second) continue;
        const auto key = std::pair{req.tenant, img.digest};
        if (req.cache_control != "auto" || !resident.contains(key)) ++expected_enc;
        if (req.cache_control != "bypass") resident.insert(key);
      }
      CHECK(res.images_encoded == expected_enc);
      if (res.opened_cached > 0) ++total_hits;
      if (turn_imgs.size() > expected_enc) {
        total_skipped_images += static_cast<int>(turn_imgs.size() - expected_enc);
      }
      ++total_turns;
    }
  }
  CHECK(total_turns >= 200);
  CHECK(total_hits >= 50);
  CHECK(total_skipped_images >= 30);
  std::printf("[PASS] TestRandomizedMultimodalPrefixFuzz (turns=%d hits=%d skipped_images=%d)\n",
              total_turns, total_hits, total_skipped_images);
}

void TestReviewRegressions() {
  const auto cfg = MakeTinyVisionConfig();
  const auto& vg = cfg.vision;
  ScopedDir dir("regressions");
  auto make_prompt = [&](std::initializer_list<std::pair<int, int>> spans, int len) {
    std::vector<int> ids(static_cast<size_t>(len), 0);
    for (int i = 0; i < len; ++i) ids[static_cast<size_t>(i)] = 5 + (i % 40);
    for (auto [off, n] : spans) {
      for (int k = 0; k < n; ++k) ids[static_cast<size_t>(off + k)] = cfg.geom.image_token_id;
    }
    return ids;
  };

  // 1. L2: Standalone Tokens() / End() overflow guards on unvalidated dimensions and offsets.
  {
    Glm5NextImageInput huge{0, 1 << 20, 1 << 20, std::string(64, 'a'), "/tmp/x"};
    CHECK(huge.Tokens(vg) == 0);
    CHECK(huge.End(vg) == 0);
    Glm5NextImageInput neg_off{-5, 8, 8, std::string(64, 'a'), "/tmp/x"};
    CHECK(neg_off.End(vg) == -5);
    Glm5NextImageInput near_max{std::numeric_limits<int>::max() - 1, 16, 16, std::string(64, 'a'), "/tmp/x"};
    CHECK(near_max.Tokens(vg) == 4);
    CHECK(near_max.End(vg) == std::numeric_limits<int>::max());
  }

  // 2. H1: FatalError during Chunk-0 vision encoding MUST propagate and poison the session (never recoverable).
  {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 0;
    sc.slot_checkpoints = false;
    sc.cache_probation = false;
    auto runner = MakeDeterministicHostRunner(cfg);
    runner.encode_vision = [](const float*, int, int) -> std::vector<float> {
      throw crucible::FatalError(crucible::FatalKind::kDevice, 1, "simulated vision device fault");
    };
    Glm5NextCachedHostSession sess(cfg, 1, 64, 8, false, sc, runner);
    const auto imgA = WriteImageFile(dir.path, "h1_a.rgb", 2, 16, 16, 701);
    OpenRequest req;
    req.ids = make_prompt({{2, 4}}, 12);
    req.max_tokens = 1;
    req.default_stop = false;
    (void)sess.OpenWithImages(1, req, std::vector<Glm5NextImageInput>{imgA});
    bool threw_fatal = false;
    try {
      (void)sess.Prefill(1, {}, 0, nullptr);
    } catch (const crucible::FatalError&) {
      threw_fatal = true;
    }
    CHECK(threw_fatal);
    CHECK(sess.Poisoned());
  }

  // 3. M3: Chunk-1 pinned-fd tamper returns recoverable error for Request 1 without poisoning Slot 2.
  {
    SessionConfig sc;
    sc.slots = 2;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 0;
    sc.slot_checkpoints = true;
    sc.cache_probation = false;
    auto runner = MakeDeterministicHostRunner(cfg);
    Glm5NextCachedHostSession sess(cfg, 2, 64, 8, false, sc, runner);
    sess.SetStagedRgbBudgetForTest(0);  // force pinned-fd staging on all images
    const auto img0 = WriteImageFile(dir.path, "m3_0.rgb", 2, 16, 16, 801);
    const auto img1 = WriteImageFile(dir.path, "m3_1.rgb", 10, 16, 16, 802);
    OpenRequest req1;
    req1.ids = make_prompt({{2, 4}, {10, 4}}, 18);
    req1.cache_prefix_tokens = 8;
    req1.max_tokens = 2;
    req1.default_stop = false;
    OpenRequest req2;
    req2.ids = {11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
    req2.max_tokens = 2;
    req2.default_stop = false;

    (void)sess.OpenWithImages(1, req1, std::vector<Glm5NextImageInput>{img0, img1});
    (void)sess.OpenWithImages(2, req2, {});

    std::optional<size_t> first;
    CHECK(sess.PrefillChunk(1, req1.ids.size(), first).empty());
    CHECK(first == 8);
    // Tamper img1 in place after OpenWithImages verified it (same byte length, different pixels).
    {
      std::vector<uint8_t> bad(img1.Bytes(), 0xEEu);
      std::ofstream out(img1.path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(bad.data()), static_cast<std::streamsize>(bad.size()));
    }

    const Events evs1 = sess.Prefill(1, {}, 0, nullptr);
    CHECK(evs1.size() == 1u && evs1[0].kind == CRUCIBLE_EVENT_ERROR && evs1[0].request_id == 1);
    CHECK(!sess.Poisoned());

    // A failure after the yield must also discard the first pass's reserved cut.
    const auto restored = WriteImageFile(dir.path, "retry.rgb", 10, 16, 16, 802);
    const auto retry = RunSessionTurn(sess, 3, req1, {img0, restored});
    CHECK(retry.opened_cached == 0 && retry.images_encoded == 1);  // Only the second image needs a retry.

    // Request 2 on Slot 2 must still finish cleanly with exact cold-matched logits.
    std::optional<size_t> cursor;
    Events evs2;
    for (;;) {
      evs2 = sess.PrefillChunk(2, req2.ids.size(), cursor);
      if (cursor.has_value() && *cursor == req2.ids.size()) break;
    }
    CHECK(!evs2.empty() && evs2[0].kind == CRUCIBLE_EVENT_TOKEN);
    const Events step2 = sess.Step({2});
    CHECK(step2.size() == 2u && step2[1].kind == CRUCIBLE_EVENT_DONE);
    const std::vector<float> logits2 = sess.LastCompletedLogits();
    CHECK(!sess.Poisoned());

    SessionConfig cold_sc = sc;
    cold_sc.cache_mib = 0;
    cold_sc.slot_checkpoints = false;
    Glm5NextCachedHostSession cold(cfg, 1, 64, 8, false, cold_sc, runner);
    AssertBitExact(retry, RunSessionTurn(cold, 3, req1, {img0, restored}));
    const auto ref2 = RunSessionTurn(cold, 1, req2, {});
    CHECK(logits2.size() == ref2.last_logits.size());
    CHECK(std::memcmp(logits2.data(), ref2.last_logits.data(), logits2.size() * sizeof(float)) == 0);
  }

  // 4. Deterministic cache_control="refresh": misses lookup & re-encodes, then populates cache for next auto turn.
  {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 0;
    sc.slot_checkpoints = false;
    sc.cache_probation = false;
    auto runner = MakeDeterministicHostRunner(cfg);
    Glm5NextCachedHostSession sess(cfg, 1, 64, 8, false, sc, runner);
    const auto imgA = WriteImageFile(dir.path, "ref_a.rgb", 2, 16, 16, 901);
    const std::vector<Glm5NextImageInput> imgs{imgA};
    OpenRequest req;
    req.ids = make_prompt({{2, 4}}, 18);
    req.max_tokens = 1;
    req.default_stop = false;

    const auto t1 = RunSessionTurn(sess, 1, req, imgs);
    CHECK(t1.opened_cached == 0 && t1.images_encoded == 1);

    req.cache_control = "refresh";
    const auto t2 = RunSessionTurn(sess, 2, req, imgs);
    CHECK(t2.opened_cached == 0 && t2.done_cached == 0 && t2.images_encoded == 1);
    AssertBitExact(t2, t1);

    req.cache_control = "auto";
    req.ids.push_back(27);
    const auto t3 = RunSessionTurn(sess, 3, req, imgs);
    CHECK(t3.opened_cached == 16 && t3.done_cached == 16 && t3.images_encoded == 0);
  }

  // 5. M1: Reject AttachImages after text PrefillChunk starts and reject duplicate AttachImages.
  {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 0;
    sc.slot_checkpoints = false;
    sc.cache_probation = false;
    auto runner = MakeDeterministicHostRunner(cfg);
    Glm5NextCachedHostSession sess(cfg, 1, 64, 8, false, sc, runner);
    const auto imgA = WriteImageFile(dir.path, "m1_a.rgb", 2, 16, 16, 902);
    const std::vector<Glm5NextImageInput> imgs{imgA};
    OpenRequest req;
    req.ids = make_prompt({{2, 4}}, 18);
    req.max_tokens = 1;
    req.default_stop = false;

    (void)sess.Open(1, req);
    std::optional<size_t> cursor;
    (void)sess.PrefillChunk(1, req.ids.size(), cursor);
    CHECK(cursor.has_value());
    bool threw_mid = false;
    try {
      sess.AttachImages(1, imgs);
    } catch (const Failure& f) {
      threw_mid = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
    }
    CHECK(threw_mid);
    sess.Close(1);

    (void)sess.OpenWithImages(2, req, imgs);
    bool threw_dup = false;
    try {
      sess.AttachImages(2, imgs);
    } catch (const Failure& f) {
      threw_dup = (f.Status() == CRUCIBLE_E_INVALID_ARGUMENT);
    }
    CHECK(threw_dup);
    sess.Close(2);
  }

  // 6. CRU-H11: If reserved_.Acquire throws during AttachImages after r.slot.reset(), the request
  //    entry must be erased so no zombie request with a null slot lease remains in requests_.
  {
    SessionConfig sc;
    sc.slots = 1;
    sc.cache_mib = 32;
    sc.host_reserve_mib = 0;
    sc.slot_checkpoints = false;
    sc.cache_probation = false;
    auto runner = MakeDeterministicHostRunner(cfg);
    Glm5NextCachedHostSession sess(cfg, 1, 64, 8, false, sc, runner);
    const auto imgA = WriteImageFile(dir.path, "cru_h11_oom.rgb", 2, 16, 16, 903);
    const std::vector<Glm5NextImageInput> imgs{imgA};
    OpenRequest req;
    req.ids = make_prompt({{2, 4}}, 18);
    req.max_tokens = 1;
    req.default_stop = false;

    (void)sess.Open(1, req);
    CHECK(sess.ActiveRequestsForTest() == 1u);
    const size_t slot_alloc = ComputeGlm5NextDeviceStateAllocBytes(cfg, 64);
    CHECK(slot_alloc > 0u);

    bool threw_oom = false;
    g_fail_alloc_min_bytes = slot_alloc;
    try {
      sess.AttachImages(1, imgs);
    } catch (const std::bad_alloc&) {
      threw_oom = true;
    }
    g_fail_alloc_min_bytes = 0;
    CHECK(threw_oom);
    CHECK(sess.Poisoned());
    CHECK(sess.ActiveRequestsForTest() == 0u);
    CHECK(sess.DeviceBytesForTest() == 0u);
  }

  std::printf("[PASS] TestReviewRegressions\n");
}

}  // namespace

int main() {
  TestCacheKeyAndHelpers();
  TestMultimodalSessionCases(/*slot_checkpoints=*/false);
  TestMultimodalSessionCases(/*slot_checkpoints=*/true);
  TestImagePrefillYields();
  TestBoundaryMidImageClamping();
  TestServeJsonProtocolAndSecurity();
  TestRandomizedMultimodalPrefixFuzz();
  TestReviewRegressions();
  if (g_failures != 0) {
    std::fprintf(stderr, "glm5next_vision_cache_test: %d failures\n", g_failures);
    return 1;
  }
  std::printf("ALL glm5next_vision_cache_test PASSED\n");
  return 0;
}
