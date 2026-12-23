// Synthetic gfx1151 GPU parity test binary for DeepSeek-V4.1 cross-slot batched decode (C = 1..4)
// and batched DSpark verification / proposal / rollback / KV update.
//
// Proves 0-ULP bit-exact parity under CRUCIBLE_EXACT=1 (and tight finite agreement in default mode)
// between cross-slot batched C = 2..4 and sequential C = 1 across:
//   1. C = 1, 2, 3, 4 AR decode with mixed prompt positions (window wraps + compressor boundaries + Engram DEAD=-1).
//   2. C = 2, 4 DSpark verify with heterogeneous spec lengths, forced partial acceptances (0..5),
//      independent rollbacks, batched ProposeDsparkBatch, and batched UpdateDsparkKvBatched.
//   3. Mixed-route (think_moe_top_k + alpha_norm) + mixed AR/DSpark verify rows in a single batched pass.
//   4. Unquantized BF16-KV (native=false) AND native FP4-KV/FP4-Idx/FP8-Win (native=true) parity.
//   5. Uneven window banks (a multi-row slot before or after a decode slot) in the same bits as solo.
//   6. Optional live dlopen(libcrucible_deepseekv41.so) batch-v1 serve E2E mixed C = 4 test when argv[1] is supplied.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../../engine/ffi/crucible_plugin_v1.h"
#include "../../engine/layers/numerics.h"
#include "../../engine/model/deepseekv41/dspark.h"
#include "../../engine/model/deepseekv41/gpu_state.h"
#include "../../engine/model/deepseekv41/gpu_weights.h"
#include "synthetic_ckpt.h"

#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace crucible::deepseekv41 {
class DeepseekV41GpuModel;
struct Dsv41VisionGpuWorkspace;
DeepseekV41GpuModel* CreateDsv41GpuModelTu(const Dsv41DeviceWeights* weights, int max_batch_rows, int max_seq_len,
                                           bool simulate_act_quant);
void DestroyDsv41GpuModelTu(DeepseekV41GpuModel* model) noexcept;
std::vector<float> RunDsv41ForwardTu(DeepseekV41GpuModel& model, const std::vector<int>& input_ids,
                                     Dsv41DeviceState& st, bool full_logits, bool exact_mode, hipStream_t stream,
                                     const std::vector<uint8_t>* image_mask = nullptr,
                                     bool capture_dspark_taps = false, Dsv41VerifyRollback* rb = nullptr,
                                     bool compute_logits = true,
                                     crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact,
                                     int prompt_tokens = 0, Dsv41MoeRoute moe_route = {},
                                     Dsv41VisionGpuWorkspace* vision_ws = nullptr,
                                     const std::vector<int>* override_rows = nullptr,
                                     const std::vector<float>* override_embeds = nullptr);
void RunDsv41RestoreVerifyStepTu(const DeepseekV41GpuModel& model, Dsv41DeviceState& st, const Dsv41VerifyRollback& rb,
                                 int keep_steps, hipStream_t stream);
void RunDsv41UpdateDsparkKvTu(DeepseekV41GpuModel& model, Dsv41DeviceState& st, int n_rows, bool exact_mode,
                              hipStream_t stream);
DsparkProposal RunDsv41ProposeDsparkTu(DeepseekV41GpuModel& model, int seed_token, const Dsv41DeviceState& st,
                                       int max_drafts, float conf_threshold, bool exact_mode, hipStream_t stream,
                                       crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact);
std::vector<std::vector<float>> RunDsv41BatchedForwardTu(DeepseekV41GpuModel& model,
                                                         const std::vector<Dsv41GpuBatchSlot>& slots, bool full_logits,
                                                         bool exact_mode, hipStream_t stream,
                                                         crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact);
void RunDsv41UpdateDsparkKvBatchedTu(DeepseekV41GpuModel& model, const std::vector<Dsv41GpuDsparkUpdateSlot>& slots,
                                     bool exact_mode, hipStream_t stream);
std::vector<DsparkProposal> RunDsv41ProposeDsparkBatchTu(DeepseekV41GpuModel& model,
                                                         const std::vector<int>& seed_tokens,
                                                         const std::vector<const Dsv41DeviceState*>& states,
                                                         const std::vector<int>& max_drafts, float conf_threshold,
                                                         bool exact_mode, hipStream_t stream,
                                                         crucible::HeadScreenHint hint = crucible::HeadScreenHint::kExact);
const void* Dsv41KernelTableAnchor() noexcept;
}  // namespace crucible::deepseekv41

namespace fs = std::filesystem;
using namespace crucible::deepseekv41;

static int g_failures = 0;
static char g_ctx[128] = "";

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

struct GpuModelGuard {
  DeepseekV41GpuModel* p = nullptr;
  ~GpuModelGuard() { DestroyDsv41GpuModelTu(p); }
};

static std::vector<int> MakePrompt(int len, int vocab, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<int> out(static_cast<size_t>(len));
  for (int i = 0; i < len; ++i) {
    out[static_cast<size_t>(i)] = static_cast<int>(rng() % static_cast<uint32_t>(vocab - 4)) + 3;
  }
  return out;
}

static int ArgmaxRow(const float* p, int n) {
  int best = 0;
  float bv = p[0];
  for (int i = 1; i < n; ++i) {
    if (p[i] > bv) {
      bv = p[i];
      best = i;
    }
  }
  return best;
}

static void CheckLogitsParity(const std::vector<float>& got, const std::vector<float>& ref, bool exact_mode,
                              const char* tag, bool native_fp4 = false) {
  CHECK(got.size() == ref.size());
  if (got.size() != ref.size()) return;
  float max_diff = 0.0f;
  int bit_mismatches = 0;
  double dot = 0.0, n1 = 0.0, n2 = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      std::fprintf(stderr, "FAIL %s: nonfinite logit at idx=%zu\n", tag, i);
      ++g_failures;
      return;
    }
    max_diff = std::max(max_diff, std::fabs(got[i] - ref[i]));
    if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) ++bit_mismatches;
    dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
    n1 += static_cast<double>(got[i]) * static_cast<double>(got[i]);
    n2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
  }
  const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 1.0;
  if (exact_mode) {
    if (bit_mismatches != 0) {
      std::fprintf(stderr, "FAIL %s (exact): bit_mismatches=%d max_diff=%.3e cos=%.7f [%s]\n", tag, bit_mismatches, max_diff,
                   cos_sim, g_ctx);
      ++g_failures;
    }
  } else if (native_fp4) {
    // Fast-math GEMM vs solo GEMV 1-ULP differences before FP4 act/KV quant can flip E2M1 quantization buckets.
    if (max_diff > 3.5e-1f || cos_sim < 0.98) {
      std::fprintf(stderr, "FAIL %s (fast native): max_diff=%.3e cos=%.7f [%s]\n", tag, max_diff, cos_sim, g_ctx);
      ++g_failures;
    }
  } else {
    // Fast-math multi-row BF16 WMMA verify KV rows vs T=1 F32 GEMV oracle diverge slightly across AR steps.
    if (max_diff > 2.5e-1f || cos_sim < 0.985) {
      std::fprintf(stderr, "FAIL %s (fast): max_diff=%.3e cos=%.7f [%s]\n", tag, max_diff, cos_sim, g_ctx);
      ++g_failures;
    }
  }
}

// 1. C = 1, 2, 3, 4 AR decode parity with mixed prompt lengths and Engram DEAD=-1 prefix masks.
static void TestGpuArDecodeParity(DeepseekV41GpuModel& model, const Dsv41DeviceWeights& w, bool native, bool exact_mode,
                                  hipStream_t stream, const char* label) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  const int prompt_lens[4] = {3, 9, 12, 17};

  for (int C : {1, 2, 3, 4}) {
    std::vector<Dsv41DeviceState> ref_st(static_cast<size_t>(C));
    std::vector<Dsv41DeviceState> bat_st(static_cast<size_t>(C));
    std::vector<int> cur_tok(static_cast<size_t>(C), 0);

    for (int b = 0; b < C; ++b) {
      ref_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
      bat_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
      const std::vector<int> prompt = MakePrompt(prompt_lens[b], V, 100u + static_cast<uint32_t>(b * 37));
      std::vector<uint8_t> img_mask(prompt.size(), 0u);
      const std::vector<uint8_t>* mask_ptr = nullptr;
      if (b == 1 && prompt.size() >= 6) {
        img_mask[2] = 1u;
        img_mask[3] = 1u;
        mask_ptr = &img_mask;
      }
      const auto r_lg = RunDsv41ForwardTu(model, prompt, ref_st[static_cast<size_t>(b)], false, exact_mode, stream,
                                          mask_ptr, false, nullptr, true);
      const auto b_lg = RunDsv41ForwardTu(model, prompt, bat_st[static_cast<size_t>(b)], false, exact_mode, stream,
                                          mask_ptr, false, nullptr, true);
      CheckLogitsParity(b_lg, r_lg, exact_mode, "ar_prefill", native);
      cur_tok[static_cast<size_t>(b)] = ArgmaxRow(r_lg.data(), V);
    }

    for (int step = 0; step < 8; ++step) {
      std::vector<Dsv41GpuBatchSlot> bslots(static_cast<size_t>(C));
      for (int b = 0; b < C; ++b) {
        bslots[static_cast<size_t>(b)].state = &bat_st[static_cast<size_t>(b)];
        bslots[static_cast<size_t>(b)].input_ids = {cur_tok[static_cast<size_t>(b)]};
      }
      const auto bat_out = RunDsv41BatchedForwardTu(model, bslots, false, exact_mode, stream);
      CHECK(static_cast<int>(bat_out.size()) == C);
      for (int b = 0; b < C; ++b) {
        const auto ref_out = RunDsv41ForwardTu(model, {cur_tok[static_cast<size_t>(b)]}, ref_st[static_cast<size_t>(b)],
                                               false, exact_mode, stream);
        std::snprintf(g_ctx, sizeof(g_ctx), "ar C=%d b=%d step=%d", C, b, step);
        CheckLogitsParity(bat_out[static_cast<size_t>(b)], ref_out, exact_mode, label, native);
        CHECK(bat_st[static_cast<size_t>(b)].pos == ref_st[static_cast<size_t>(b)].pos);
        cur_tok[static_cast<size_t>(b)] = ArgmaxRow(ref_out.data(), V);
      }
    }
  }
  std::printf("  [OK] %s GPU AR decode parity C=1..4 (exact=%d)\n", label, exact_mode ? 1 : 0);
}

// 2. C = 2, 4 DSpark verify + heterogeneous spec + partial accept rollback + ProposeDsparkBatch + UpdateDsparkKvBatched.
static void TestGpuDsparkVerifyRollbackParity(DeepseekV41GpuModel& model, const Dsv41DeviceWeights& w, bool native,
                                              bool exact_mode, hipStream_t stream, const char* label) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  const int max_verify = std::max(1, cfg.geom.dspark_block_size) + 1;
  const int prompt_lens[4] = {7, 10, 13, 16};
  const int spec_lens[4] = {5, 3, 5, 4};
  const int forced_accepts[4] = {0, 3, 2, 4};

  for (int C : {2, 4}) {
    std::vector<Dsv41DeviceState> ref_st(static_cast<size_t>(C));
    std::vector<Dsv41DeviceState> bat_st(static_cast<size_t>(C));
    std::vector<Dsv41VerifyRollback> rbs(static_cast<size_t>(C));
    std::vector<std::vector<int>> ar_toks(static_cast<size_t>(C));
    std::vector<std::vector<std::vector<float>>> ar_logits(static_cast<size_t>(C));

    for (int b = 0; b < C; ++b) {
      ref_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
      bat_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
      rbs[static_cast<size_t>(b)].Init(cfg, max_verify, native);

      const std::vector<int> prompt = MakePrompt(prompt_lens[b], V, 500u + static_cast<uint32_t>(b * 41));
      const auto r_lg =
          RunDsv41ForwardTu(model, prompt, ref_st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, true);
      RunDsv41UpdateDsparkKvTu(model, ref_st[static_cast<size_t>(b)], prompt_lens[b], exact_mode, stream);
      const auto b_lg =
          RunDsv41ForwardTu(model, prompt, bat_st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, true);
      RunDsv41UpdateDsparkKvTu(model, bat_st[static_cast<size_t>(b)], prompt_lens[b], exact_mode, stream);
      CheckLogitsParity(b_lg, r_lg, exact_mode, "dspark_prefill", native);

      // Generate ground-truth solo AR sequence on a separate copy state.
      Dsv41DeviceState oracle;
      oracle.Init(cfg, 128, true, w.engram_token_map, native);
      const auto o_lg = RunDsv41ForwardTu(model, prompt, oracle, false, exact_mode, stream);
      int tok = ArgmaxRow(o_lg.data(), V);
      ar_toks[static_cast<size_t>(b)].push_back(tok);
      for (int s = 0; s < 12; ++s) {
        const auto lg = RunDsv41ForwardTu(model, {tok}, oracle, false, exact_mode, stream);
        ar_logits[static_cast<size_t>(b)].push_back(lg);
        tok = ArgmaxRow(lg.data(), V);
        ar_toks[static_cast<size_t>(b)].push_back(tok);
      }
    }

    // ProposeDsparkBatch vs solo ProposeDsparkBlock parity.
    std::vector<int> seeds(static_cast<size_t>(C));
    std::vector<const Dsv41DeviceState*> st_ptrs(static_cast<size_t>(C));
    std::vector<int> max_d(static_cast<size_t>(C));
    for (int b = 0; b < C; ++b) {
      seeds[static_cast<size_t>(b)] = ar_toks[static_cast<size_t>(b)][0];
      st_ptrs[static_cast<size_t>(b)] = &bat_st[static_cast<size_t>(b)];
      max_d[static_cast<size_t>(b)] = spec_lens[b];
    }
    const auto bat_props = RunDsv41ProposeDsparkBatchTu(model, seeds, st_ptrs, max_d, 0.0f, exact_mode, stream);
    CHECK(static_cast<int>(bat_props.size()) == C);
    for (int b = 0; b < C; ++b) {
      const auto ref_prop =
          RunDsv41ProposeDsparkTu(model, seeds[static_cast<size_t>(b)], ref_st[static_cast<size_t>(b)], max_d[static_cast<size_t>(b)],
                                  0.0f, exact_mode, stream);
      if (exact_mode) {
        CHECK(bat_props[static_cast<size_t>(b)].draft_tokens == ref_prop.draft_tokens);
        CheckLogitsParity(bat_props[static_cast<size_t>(b)].confidences, ref_prop.confidences, true,
                          "dspark_propose_conf");
      } else {
        CHECK(bat_props[static_cast<size_t>(b)].draft_tokens.size() == ref_prop.draft_tokens.size());
      }
    }

    // Heterogeneous batched verify with forced partial acceptances and independent rollbacks.
    std::vector<Dsv41GpuBatchSlot> vslots(static_cast<size_t>(C));
    std::vector<int> keep_steps(static_cast<size_t>(C));
    std::vector<int> tap_offs(static_cast<size_t>(C));
    int cur_off = 0;
    for (int b = 0; b < C; ++b) {
      const int kd = spec_lens[b];
      const int acc = std::min(forced_accepts[b], kd);
      keep_steps[static_cast<size_t>(b)] = acc + 1;
      tap_offs[static_cast<size_t>(b)] = cur_off;
      cur_off += kd + 1;
      vslots[static_cast<size_t>(b)].state = &bat_st[static_cast<size_t>(b)];
      vslots[static_cast<size_t>(b)].capture_dspark_taps = true;
      vslots[static_cast<size_t>(b)].rb = &rbs[static_cast<size_t>(b)];
      vslots[static_cast<size_t>(b)].input_ids.resize(static_cast<size_t>(kd + 1));
      for (int i = 0; i <= kd; ++i) {
        if (i <= acc) {
          vslots[static_cast<size_t>(b)].input_ids[static_cast<size_t>(i)] =
              ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)];
        } else {
          vslots[static_cast<size_t>(b)].input_ids[static_cast<size_t>(i)] =
              (ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)] + 19) % (V - 4) + 3;
        }
      }
    }

    const auto vlogits = RunDsv41BatchedForwardTu(model, vslots, /*full_logits=*/true, exact_mode, stream);
    std::vector<Dsv41GpuDsparkUpdateSlot> upd_slots(static_cast<size_t>(C));
    for (int b = 0; b < C; ++b) {
      const int keep = keep_steps[static_cast<size_t>(b)];
      for (int i = 0; i < keep; ++i) {
        std::vector<float> got(vlogits[static_cast<size_t>(b)].begin() + static_cast<ptrdiff_t>(i * V),
                               vlogits[static_cast<size_t>(b)].begin() + static_cast<ptrdiff_t>((i + 1) * V));
        std::snprintf(g_ctx, sizeof(g_ctx), "verify C=%d b=%d row=%d", C, b, i);
        CheckLogitsParity(got, ar_logits[static_cast<size_t>(b)][static_cast<size_t>(i)], exact_mode, "verify_row",
                          native);
      }
      RunDsv41RestoreVerifyStepTu(model, bat_st[static_cast<size_t>(b)], rbs[static_cast<size_t>(b)], keep, stream);
      CHECK(bat_st[static_cast<size_t>(b)].pos == prompt_lens[b] + keep);
      upd_slots[static_cast<size_t>(b)] = {&bat_st[static_cast<size_t>(b)], tap_offs[static_cast<size_t>(b)], keep};
    }
    RunDsv41UpdateDsparkKvBatchedTu(model, upd_slots, exact_mode, stream);

    // Advance solo ref_st + MTP sequentially by `keep` AR steps to verify post-rollback parity.
    for (int b = 0; b < C; ++b) {
      const int keep = keep_steps[static_cast<size_t>(b)];
      for (int i = 0; i < keep; ++i) {
        (void)RunDsv41ForwardTu(model, {ar_toks[static_cast<size_t>(b)][static_cast<size_t>(i)]},
                                ref_st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, true);
        RunDsv41UpdateDsparkKvTu(model, ref_st[static_cast<size_t>(b)], 1, exact_mode, stream);
      }
      CHECK(bat_st[static_cast<size_t>(b)].mtp_pos == ref_st[static_cast<size_t>(b)].mtp_pos);
      seeds[static_cast<size_t>(b)] = ar_toks[static_cast<size_t>(b)][static_cast<size_t>(keep)];
    }

    const auto post_props = RunDsv41ProposeDsparkBatchTu(model, seeds, st_ptrs, max_d, 0.0f, exact_mode, stream);
    for (int b = 0; b < C; ++b) {
      const auto ref_prop = RunDsv41ProposeDsparkTu(model, seeds[static_cast<size_t>(b)], ref_st[static_cast<size_t>(b)],
                                                    max_d[static_cast<size_t>(b)], 0.0f, exact_mode, stream);
      if (exact_mode) {
        CHECK(post_props[static_cast<size_t>(b)].draft_tokens == ref_prop.draft_tokens);
        CheckLogitsParity(post_props[static_cast<size_t>(b)].confidences, ref_prop.confidences, true,
                          "post_rollback_dspark_conf");
      }
    }

    // 6 post-rollback batched AR steps must still match oracle AR logits 0-ULP!
    for (int step = 0; step < 6; ++step) {
      std::vector<Dsv41GpuBatchSlot> aslots(static_cast<size_t>(C));
      for (int b = 0; b < C; ++b) {
        aslots[static_cast<size_t>(b)].state = &bat_st[static_cast<size_t>(b)];
        aslots[static_cast<size_t>(b)].input_ids = {
            ar_toks[static_cast<size_t>(b)][static_cast<size_t>(keep_steps[static_cast<size_t>(b)] + step)]};
      }
      const auto lg_b = RunDsv41BatchedForwardTu(model, aslots, false, exact_mode, stream);
      for (int b = 0; b < C; ++b) {
        const size_t idx = static_cast<size_t>(keep_steps[static_cast<size_t>(b)] + step);
        std::snprintf(g_ctx, sizeof(g_ctx), "post_ar C=%d b=%d step=%d", C, b, step);
        CheckLogitsParity(lg_b[static_cast<size_t>(b)], ar_logits[static_cast<size_t>(b)][idx], exact_mode,
                          "post_rollback_ar", native);
      }
    }
  }
  std::printf("  [OK] %s GPU DSpark verify/rollback/propose/update parity C=2,4 (exact=%d)\n", label,
              exact_mode ? 1 : 0);
}

// 3. Mixed-route (4 distinct (top_k, alpha_norm)) + mixed row counts (1, 6, 1, 4) in one batched GPU pass.
static void TestGpuMixedRouteAndLengthParity(DeepseekV41GpuModel& model, const Dsv41DeviceWeights& w, bool native,
                                             bool exact_mode, hipStream_t stream, const char* label) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  const Dsv41MoeRoute routes[4] = {{0, false}, {4, false}, {6, true}, {3, true}};
  const int row_counts[4] = {1, 6, 1, 4};
  const int prompt_lens[4] = {5, 10, 13, 18};

  std::vector<Dsv41DeviceState> ref_st(4);
  std::vector<Dsv41DeviceState> bat_st(4);
  std::vector<Dsv41GpuBatchSlot> slots(4);
  for (int b = 0; b < 4; ++b) {
    ref_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
    bat_st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
    const auto prompt = MakePrompt(prompt_lens[b], V, 900u + static_cast<uint32_t>(b * 29));
    (void)RunDsv41ForwardTu(model, prompt, ref_st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, false,
                            nullptr, true, crucible::HeadScreenHint::kExact, 0, routes[b]);
    (void)RunDsv41ForwardTu(model, prompt, bat_st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, false,
                            nullptr, true, crucible::HeadScreenHint::kExact, 0, routes[b]);
    slots[static_cast<size_t>(b)].state = &bat_st[static_cast<size_t>(b)];
    slots[static_cast<size_t>(b)].input_ids = MakePrompt(row_counts[b], V, 1100u + static_cast<uint32_t>(b * 17));
    slots[static_cast<size_t>(b)].moe_route = routes[b];
  }
  const auto bat_out = RunDsv41BatchedForwardTu(model, slots, /*full_logits=*/true, exact_mode, stream);
  for (int b = 0; b < 4; ++b) {
    const auto ref_out = RunDsv41ForwardTu(model, slots[static_cast<size_t>(b)].input_ids, ref_st[static_cast<size_t>(b)],
                                           /*full_logits=*/true, exact_mode, stream, nullptr, false, nullptr, true,
                                           crucible::HeadScreenHint::kExact, 0, routes[b]);
    std::snprintf(g_ctx, sizeof(g_ctx), "mixed b=%d", b);
    CheckLogitsParity(bat_out[static_cast<size_t>(b)], ref_out, exact_mode, label, native);
  }
  std::printf("  [OK] %s GPU mixed-route + mixed AR/DSpark batch parity (exact=%d)\n", label, exact_mode ? 1 : 0);
}

// 4. Uneven window banks: a slot with 2 or more rows shifts the bank offsets of the slots after it.
// Each slot must read its own per-slot arguments and give the same logits as a solo forward, in the same
// bits on every run.
static void TestGpuUnevenBankParity(DeepseekV41GpuModel& model, const Dsv41DeviceWeights& w, bool native,
                                    bool exact_mode, hipStream_t stream, const char* label) {
  const auto& cfg = w.cfg;
  const int V = cfg.geom.vocab_size;
  struct Shape {
    int prompt_len;
    int rows;
  };
  const std::vector<std::vector<Shape>> cases = {
      {{7, 2}, {10, 1}}, {{7, 1}, {10, 2}}, {{7, 2}, {10, 2}}, {{7, 6}, {10, 4}}, {{3, 1}, {9, 1}, {12, 3}, {17, 1}}};
  for (size_t ci = 0; ci < cases.size(); ++ci) {
    const auto& shapes = cases[ci];
    const int C = static_cast<int>(shapes.size());
    std::vector<std::vector<std::vector<float>>> runs;
    for (int trial = 0; trial < 2; ++trial) {
      std::vector<Dsv41DeviceState> st(static_cast<size_t>(C));
      std::vector<Dsv41GpuBatchSlot> slots(static_cast<size_t>(C));
      for (int b = 0; b < C; ++b) {
        const auto& s = shapes[static_cast<size_t>(b)];
        st[static_cast<size_t>(b)].Init(cfg, 128, true, w.engram_token_map, native);
        (void)RunDsv41ForwardTu(model, MakePrompt(s.prompt_len, V, 1500u + static_cast<uint32_t>(b * 13)),
                                st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, false, nullptr, true);
        slots[static_cast<size_t>(b)].state = &st[static_cast<size_t>(b)];
        slots[static_cast<size_t>(b)].input_ids = MakePrompt(s.rows, V, 1700u + static_cast<uint32_t>(b * 7));
      }
      runs.push_back(RunDsv41BatchedForwardTu(model, slots, /*full_logits=*/true, exact_mode, stream));
    }
    for (int b = 0; b < C; ++b) {
      const auto& s = shapes[static_cast<size_t>(b)];
      Dsv41DeviceState ref;
      ref.Init(cfg, 128, true, w.engram_token_map, native);
      (void)RunDsv41ForwardTu(model, MakePrompt(s.prompt_len, V, 1500u + static_cast<uint32_t>(b * 13)), ref, false,
                              exact_mode, stream, nullptr, false, nullptr, true);
      const auto ref_out = RunDsv41ForwardTu(model, MakePrompt(s.rows, V, 1700u + static_cast<uint32_t>(b * 7)), ref,
                                             /*full_logits=*/true, exact_mode, stream);
      std::snprintf(g_ctx, sizeof(g_ctx), "uneven case=%zu b=%d", ci, b);
      CHECK(runs[0][static_cast<size_t>(b)] == runs[1][static_cast<size_t>(b)]);
      CheckLogitsParity(runs[0][static_cast<size_t>(b)], ref_out, exact_mode, "uneven_bank", native);
    }
  }
  std::printf("  [OK] %s GPU uneven window bank parity (exact=%d)\n", label, exact_mode ? 1 : 0);
}

// 5. Optional live dlopen(libcrucible_deepseekv41.so) batch-v1 serve mixed C = 4 E2E test.
struct LineCapture {
  std::vector<std::string> lines;
};
static void CaptureLine(const char* line, size_t len, void* ud) {
  static_cast<LineCapture*>(ud)->lines.emplace_back(line, len);
}
static bool ExtractIntField(const std::string& json, const std::string& key, int& out) {
  const std::string pat = "\"" + key + "\":";
  const size_t pos = json.find(pat);
  if (pos == std::string::npos) return false;
  out = std::stoi(json.substr(pos + pat.size()));
  return true;
}

static void TestPluginServeMixedC4(const std::string& so_path, const fs::path& ckpt_dir, bool exact_mode) {
  void* dl = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    std::fprintf(stderr, "FAIL dlopen(%s): %s\n", so_path.c_str(), dlerror());
    ++g_failures;
    return;
  }
  auto entry = reinterpret_cast<crucible_plugin_v1_fn>(dlsym(dl, CRUCIBLE_PLUGIN_ENTRY_SYMBOL));
  CHECK(entry != nullptr);
  crucible_plugin_v1_t vt{};
  vt.struct_size = sizeof(vt);
  if (!entry || entry(&vt) != CRUCIBLE_OK) {
    ++g_failures;
    dlclose(dl);
    return;
  }

  const std::string reqs[4] = {
      R"({"ids":[7,13,19,29,37,41,43],"max_tokens":10,"spec":0,"default_stop":false,"temperature":0.0})",
      R"({"ids":[11,17,23,31,47,53,59,61,67,71],"max_tokens":12,"spec":5,"default_stop":false,"temperature":0.7,"top_k":16,"top_p":0.9,"seed":777})",
      R"({"ids":[5,9,15,21,27,33,39,45,51,57,63,69,75],"max_tokens":12,"spec":4,"default_stop":false,"temperature":0.0,"in_thinking":1,"think_end_id":3,"think_moe_top_k":6,"think_moe_alpha_norm":1})",
      R"({"ids":[6,12,18,24,30,36,42,48,54,60,66,72,78,84,90,96],"max_tokens":10,"spec":3,"default_stop":false,"temperature":0.6,"top_k":20,"repetition_penalty":1.1,"seed":999})",
  };

  auto run_session = [&](int streams, bool batched) -> std::vector<std::vector<int>> {
    LineCapture cap;
    const std::string s_str = std::to_string(streams);
    const char* args[] = {"--streams", s_str.c_str(), "--ctx", "128", "--prefill", "32"};
    crucible_serve_cfg_t scfg{};
    scfg.struct_size = sizeof(scfg);
    scfg.checkpoint = ckpt_dir.c_str();
    scfg.args = args;
    scfg.n_args = 6;
    crucible_serve_t* srv = nullptr;
    int32_t start_exit = -1;
    CHECK(vt.serve_start(&scfg, &CaptureLine, &cap, &srv, &start_exit) == CRUCIBLE_OK && srv != nullptr);
    std::vector<std::vector<int>> toks(4);
    if (!srv) return toks;

    auto send = [&](const std::string& cmd) -> std::vector<std::string> {
      const size_t before = cap.lines.size();
      CHECK(vt.serve_command(srv, cmd.data(), cmd.size()) == CRUCIBLE_OK);
      return std::vector<std::string>(cap.lines.begin() + static_cast<ptrdiff_t>(before), cap.lines.end());
    };

    (void)send(test_util::IdentityEngramMapCommand(LoadDeepseekV41Config(ckpt_dir.string())));

    if (!batched) {
      for (int b = 0; b < 4; ++b) {
        const std::string rid = std::to_string(b + 1);
        const auto open_lines = send(R"({"op":"open","request_id":)" + rid + R"(,"request":)" + reqs[b] + "}");
        CHECK(!open_lines.empty() && open_lines.front().find("\"event\":\"opened\"") != std::string::npos);
        bool done = false;
        auto eat = [&](const std::vector<std::string>& lines) {
          for (const auto& l : lines) {
            if (l.find("\"event\":\"token\"") != std::string::npos) {
              int tid = -1;
              if (ExtractIntField(l, "id", tid)) toks[static_cast<size_t>(b)].push_back(tid);
            } else if (l.find("\"event\":\"done\"") != std::string::npos) {
              done = true;
            }
          }
        };
        eat(send(R"({"op":"prefill","request_id":)" + rid + "}"));
        int guard = 0;
        while (!done && guard++ < 32) {
          eat(send((b == 0 ? R"({"op":"step","request_ids":[)" : R"({"op":"verify_step","request_ids":[)") + rid + "]}"));
        }
        CHECK(done);
      }
    } else {
      bool done[4] = {false, false, false, false};
      auto eat = [&](const std::vector<std::string>& lines) {
        for (const auto& l : lines) {
          int rid = 0;
          if (!ExtractIntField(l, "request_id", rid) || rid < 1 || rid > 4) continue;
          const size_t b = static_cast<size_t>(rid - 1);
          if (l.find("\"event\":\"token\"") != std::string::npos) {
            int tid = -1;
            if (ExtractIntField(l, "id", tid)) toks[b].push_back(tid);
          } else if (l.find("\"event\":\"done\"") != std::string::npos) {
            done[b] = true;
          }
        }
      };
      for (int b = 0; b < 4; ++b) {
        const std::string rid = std::to_string(b + 1);
        const auto open_lines = send(R"({"op":"open","request_id":)" + rid + R"(,"request":)" + reqs[b] + "}");
        CHECK(!open_lines.empty() && open_lines.front().find("\"event\":\"opened\"") != std::string::npos);
        eat(send(R"({"op":"prefill","request_id":)" + rid + "}"));
      }
      int guard = 0;
      while ((!done[0] || !done[1] || !done[2] || !done[3]) && guard++ < 48) {
        std::string list;
        for (int b = 0; b < 4; ++b) {
          if (!done[b]) {
            if (!list.empty()) list += ",";
            list += std::to_string(b + 1);
          }
        }
        const bool use_step = (guard % 3 == 0);
        eat(send(std::string(use_step ? R"({"op":"step","request_ids":[)" : R"({"op":"verify_step","request_ids":[)") +
                 list + "]}"));
      }
      for (int b = 0; b < 4; ++b) CHECK(done[b]);
    }
    (void)send(R"({"op":"shutdown"})");
    int32_t stop_exit = -1;
    CHECK(vt.serve_stop(srv, &stop_exit) == CRUCIBLE_OK && stop_exit == 0);
    return toks;
  };

  const auto ref_toks = run_session(1, false);
  const auto bat_toks = run_session(4, true);
  for (int b = 0; b < 4; ++b) {
    CHECK(!bat_toks[static_cast<size_t>(b)].empty());
    if (exact_mode) {
      CHECK(bat_toks[static_cast<size_t>(b)] == ref_toks[static_cast<size_t>(b)]);
    } else {
      CHECK(bat_toks[static_cast<size_t>(b)].size() == ref_toks[static_cast<size_t>(b)].size());
    }
  }
  dlclose(dl);
  std::printf("  [OK] Plugin dlopen batch-v1 mixed C=4 serve E2E (exact=%d)\n", exact_mode ? 1 : 0);
}

int main(int argc, char** argv) {
  crucible::deepseekv41::EngramIdentityMapForTest() = true;  // synthetic checkpoints have no tokenizer.json
  const bool exact_mode = crucible::NumericsExact();
  std::printf("test_deepseekv41_batched_gpu: exact_mode=%d\n", exact_mode ? 1 : 0);
  (void)Dsv41KernelTableAnchor();

  const fs::path base = fs::temp_directory_path() / ("crucible_dsv41_batched_gpu_" + std::to_string(::getpid()));
  fs::remove_all(base);

  test_util::SyntheticCkptOptions opt;
  opt.use_exl3 = true;
  opt.expert_k = 15;
  opt.shared_k = 2;
  opt.attn_k = 4;
  opt.wo_slice_k = 5;
  opt.head_k = 6;
  opt.include_dspark = true;
  opt.include_engram = true;
  opt.seed = 20261216u;
  test_util::BuildSyntheticCheckpoint(base, opt);

  Dsv41DeviceWeights gpu_w = LoadDeepseekV41GpuWeights(base.string(), true);
  hipStream_t stream = nullptr;
  HIP_OK(hipStreamCreate(&stream));

  for (bool native : {true, false}) {
    const char* lbl = native ? "exl3_native" : "exl3_bf16";
    GpuModelGuard gm{CreateDsv41GpuModelTu(&gpu_w, 32, 128, native)};
    TestGpuArDecodeParity(*gm.p, gpu_w, native, exact_mode, stream, lbl);
    TestGpuDsparkVerifyRollbackParity(*gm.p, gpu_w, native, exact_mode, stream, lbl);
    TestGpuMixedRouteAndLengthParity(*gm.p, gpu_w, native, exact_mode, stream, lbl);
    TestGpuUnevenBankParity(*gm.p, gpu_w, native, exact_mode, stream, lbl);
  }

  // Regression test for small workspace (max_batch_rows=6): exercises ProposeDsparkBatch sub-batch fallback
  // and BatchedForward coalesced/fallback bounds without OOB writes.
  {
    GpuModelGuard gm_small{CreateDsv41GpuModelTu(&gpu_w, 6, 128, true)};
    std::vector<Dsv41DeviceState> st(2);
    for (int b = 0; b < 2; ++b) {
      st[static_cast<size_t>(b)].Init(gpu_w.cfg, 128, true, gpu_w.engram_token_map, true);
      const int plen = 4 + b;
      const auto prompt = MakePrompt(plen, gpu_w.cfg.geom.vocab_size, 3300u + static_cast<uint32_t>(b));
      (void)RunDsv41ForwardTu(*gm_small.p, prompt, st[static_cast<size_t>(b)], false, exact_mode, stream, nullptr, true);
      RunDsv41UpdateDsparkKvTu(*gm_small.p, st[static_cast<size_t>(b)], plen, exact_mode, stream);
    }
    const std::vector<int> seeds = {7, 9};
    const std::vector<const Dsv41DeviceState*> ptrs = {&st[0], &st[1]};
    const std::vector<int> md = {5, 5};
    const auto bat_p = RunDsv41ProposeDsparkBatchTu(*gm_small.p, seeds, ptrs, md, 0.0f, exact_mode, stream);
    for (int b = 0; b < 2; ++b) {
      const auto ref_p = RunDsv41ProposeDsparkTu(*gm_small.p, seeds[static_cast<size_t>(b)],
                                                 st[static_cast<size_t>(b)], 5, 0.0f, exact_mode, stream);
      if (exact_mode) {
        CHECK(bat_p[static_cast<size_t>(b)].draft_tokens == ref_p.draft_tokens);
        CheckLogitsParity(bat_p[static_cast<size_t>(b)].confidences, ref_p.confidences, true,
                          "small_ws_propose_regression");
      }
    }
    std::printf("  [OK] Small workspace (max_rows=6) ProposeDsparkBatch regression (exact=%d)\n", exact_mode ? 1 : 0);
  }

  HIP_OK(hipStreamDestroy(stream));

  if (argc >= 2 && argv[1][0] != '\0') {
    TestPluginServeMixedC4(argv[1], base, exact_mode);
  }

  fs::remove_all(base);
  if (g_failures > 0) {
    std::fprintf(stderr, "test_deepseekv41_batched_gpu: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_deepseekv41_batched_gpu: PASS\n");
  return 0;
}
