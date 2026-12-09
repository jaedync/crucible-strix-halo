// CPU unit tests for Qwen4 DFlash2 helpers (layer tap mapping, BF16 rounding, 2-tap grouped conv, bigram selector,
// lossless sampled verification parity, and serve --dflash settings validation).
#include "../engine/runtime/qwen4_dflash2.h"
#include "../engine/runtime/sampling_generation.h"
#include "../engine/serve/serve_settings.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace crucible::qwen4;

namespace {

// Minimal mock engine for testing GenerateSampled with DFlash2 callbacks vs serial decode.
struct MockDFlashEngine {
  static constexpr int kV = 32;
  std::vector<int> hist;
  std::vector<float> last_logits;
  std::vector<float> h_buf;
  int ctx = 128;

  MockDFlashEngine() : h_buf(crucible::kWide * 16, 0.f) {}
  void Reset() { hist.clear(); }
  void ResetMtp() {}
  void ClearExpertCounts() {}
  void EnableProfile() {}
  void Synchronize() {}
  void ObserveDraft(const int*, int) {}
  int Vocabulary() const { return kV; }
  int Context() const { return ctx; }
  size_t Length() const { return hist.size(); }
  float* H() { return h_buf.data(); }
  void Truncate(size_t n) { hist.resize(n); }

  std::vector<int> Forward(const int* tokens, int R, int /*replay*/, int /*commit*/, const std::string& = "") {
    last_logits.assign(size_t(R) * kV, 0.f);
    std::vector<int> greedy(R, 0);
    for (int r = 0; r < R; ++r) {
      assert(tokens[r] >= 0 && tokens[r] < kV);  // Engine::Forward exits on an invalid id.
      hist.push_back(tokens[r]);
      // Deterministic position+history-dependent logits
      const uint32_t state = uint32_t(hist.size()) * 2654435761u ^ uint32_t(tokens[r]) * 2246822519u;
      int best = 0;
      float bv = -1e9f;
      for (int v = 0; v < kV; ++v) {
        const uint32_t h = (state ^ uint32_t(v * 374761393u)) >> 16;
        const float lv = float(int(h & 255u) - 128) * 0.04f;
        last_logits[size_t(r) * kV + v] = lv;
        if (lv > bv) { bv = lv; best = v; }
      }
      greedy[r] = best;
    }
    return greedy;
  }

  std::vector<float> CopyLogits(int rows, int first = 0) const {
    return std::vector<float>(last_logits.begin() + size_t(first) * kV,
                              last_logits.begin() + size_t(first + rows) * kV);
  }

  std::vector<int> Mtp(const float*, const int*, int, int, bool = true) { std::abort(); }
  std::pair<std::vector<float>, std::vector<int>> DraftLogits(int) { std::abort(); }
};

struct NoopMetrics {
  static constexpr int kVerify = 0, kMtpFirst = 1, kMtpChain = 2;
  void Begin() {}
  void End(int, int) {}
  void Margin(int, float) {}
  void Accepted(int, int) {}
  void StepDone() {}
};

void TestSampledDFlashParity() {
  using namespace crucible;
  std::vector<int> prompt{3, 7, 11, 5};
  std::vector<float> stk(kWide * 16, 0.f), carry(kWide, 0.f);
  auto copy = [](float* d, const float* s, size_t n) { std::copy(s, s + n, d); };

  SampledGenerationOptions base;
  base.sampling.temperature = 1.0;
  base.sampling.top_p = 0.95;
  base.sampling.top_k = 20;
  base.sampling.seed = 42;
  base.n = 24;

  // 1. Serial reference
  MockDFlashEngine ref_eng;
  NoopMetrics m0;
  std::vector<int> ref_emitted;
  SampledGenerationOptions serial_opt = base;
  serial_opt.spec = 0;
  auto r_serial = GenerateSampled(ref_eng, prompt, serial_opt, stk.data(), carry.data(), copy,
                                  [&](int t) { ref_emitted.push_back(t); }, m0);

  // 2. DFlash2 sampled verification (proposes a mix of matching and mismatching tokens!)
  MockDFlashEngine df_eng;
  NoopMetrics m1;
  std::vector<int> df_emitted;
  int committed_end = int(prompt.size());
  SampledGenerationOptions df_opt = base;
  df_opt.spec = 7;
  df_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
    // Propose up to 7 tokens (deliberately match some positions from ref_emitted to exercise partial & full accept)
    std::vector<int> out;
    const int k = std::min(limit, 7);
    const int gen_idx = cur_pos - int(prompt.size());
    for (int i = 0; i < k; ++i) {
      if (i < 3 && gen_idx + 1 + i < int(ref_emitted.size()))
        out.push_back(ref_emitted[size_t(gen_idx + 1 + i)]);
      else
        out.push_back((anchor + i + 1) % MockDFlashEngine::kV);
      if (margins) margins->push_back(i < 3 ? 4.5f : 0.4f);
    }
    return out;
  };
  df_opt.dflash_commit = [&](int pos0, int count) {
    assert(pos0 == committed_end);
    assert(count >= 1);
    committed_end = pos0 + count;
  };
  auto r_df = GenerateSampled(df_eng, prompt, df_opt, stk.data(), carry.data(), copy,
                              [&](int t) { df_emitted.push_back(t); }, m1);

  assert(r_df.ids == r_serial.ids);
  assert(df_emitted == ref_emitted);
  assert(committed_end == int(df_eng.Length()));
  assert(r_df.accepted > 0);
  assert(r_df.forwards < r_serial.forwards);

  // 3. A NaN drafter row cuts the proposals to zero on some steps. Each such step is a plain verify step
  // (the engine commits that one row itself), and the output stays equal to serial decode.
  MockDFlashEngine cut_eng;
  NoopMetrics m2;
  std::vector<int> cut_emitted;
  int calls = 0, empty_calls = 0, commit_calls = 0, last_draft_depth = -1;
  SampledGenerationOptions cut_opt = df_opt;
  cut_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* margins) {
    if (++calls % 2 == 0) {
      ++empty_calls;
      last_draft_depth = 0;
      return std::vector<int>{};
    }
    auto out = df_opt.dflash_draft(anchor, cur_pos, limit, margins);
    last_draft_depth = int(out.size());
    return out;
  };
  int cut_committed = int(prompt.size());
  cut_opt.dflash_commit = [&](int pos0, int count) {
    // Must not fire when depth == 0 (a plain verify step commits its single row inside Engine::Forward).
    assert(last_draft_depth > 0);
    assert(pos0 >= cut_committed);
    assert(count >= 1);
    ++commit_calls;
    cut_committed = pos0 + count;
  };
  auto r_cut = GenerateSampled(cut_eng, prompt, cut_opt, stk.data(), carry.data(), copy,
                               [&](int t) { cut_emitted.push_back(t); }, m2);
  assert(empty_calls > 0);
  assert(commit_calls == calls - empty_calls);
  assert(r_cut.ids == r_serial.ids);
  assert(cut_emitted == ref_emitted);

  // 4. Adaptive confidence trimming (variable depth 1..7) preserves exact sampled token stream and reduces verified rows.
  MockDFlashEngine adap_eng;
  NoopMetrics m3;
  std::vector<int> adap_emitted;
  int adap_committed = int(prompt.size());
  long fixed_attempted = 0, adap_attempted = 0;
  SampledGenerationOptions adap_opt = df_opt;
  adap_opt.dflash_draft = [&](int anchor, int cur_pos, int limit, std::vector<float>* out_margins) {
    auto full = df_opt.dflash_draft(anchor, cur_pos, limit, nullptr);
    fixed_attempted += int(full.size());
    std::array<int, kDFlashProposals> toks{};
    std::array<float, kDFlashProposals> margins{};
    for (int i = 0; i < kDFlashProposals; ++i) {
      toks[size_t(i)] = i < int(full.size()) ? full[size_t(i)] : -1;
      margins[size_t(i)] = (i < 3) ? 4.5f : 0.4f;  // high confidence on first 3, low confidence on tail
    }
    const int keep = std::min(limit, DFlashAdaptiveProposalCount(toks.data(), margins.data(), kDFlashProposals, 0.30f));
    adap_attempted += keep;
    if (out_margins) out_margins->assign(margins.begin(), margins.begin() + keep);
    return std::vector<int>(toks.begin(), toks.begin() + keep);
  };
  adap_opt.dflash_commit = [&](int pos0, int count) {
    assert(pos0 == adap_committed);
    assert(count >= 1);
    adap_committed = pos0 + count;
  };
  auto r_adap = GenerateSampled(adap_eng, prompt, adap_opt, stk.data(), carry.data(), copy,
                                [&](int t) { adap_emitted.push_back(t); }, m3);
  assert(r_adap.ids == r_serial.ids);
  assert(adap_emitted == ref_emitted);
  assert(adap_committed == int(adap_eng.Length()));
  assert(adap_attempted < fixed_attempted);
}

void TestServeDFlashSettings() {
  using namespace crucible;
  std::vector<std::string_view> ok_args{"--dflash", "/tmp/dflash2"};
  auto s = ParseServeSettings(ok_args);
  assert(s.dflash == "/tmp/dflash2");
  assert(!s.draft_q_set);
  assert(std::fabs(s.policy.draft_q - static_cast<double>(kDFlashDefaultDraftQ)) < 1e-6);

  // Explicit --draft-q 0 disables DFlash2 adaptive trimming.
  std::vector<std::string_view> opt_out{"--dflash", "/tmp/dflash2", "--draft-q", "0"};
  auto s0 = ParseServeSettings(opt_out);
  assert(s0.draft_q_set);
  assert(s0.policy.draft_q == 0.0);

  // Non-DFlash2 MTP keeps its existing 0.30 default.
  std::vector<std::string_view> mtp_args{};
  auto sm = ParseServeSettings(mtp_args);
  assert(sm.dflash.empty());
  assert(!sm.draft_q_set);
  assert(std::fabs(sm.policy.draft_q - 0.30) < 1e-6);

  bool threw_cache = false;
  try {
    std::vector<std::string_view> bad1{"--dflash", "/tmp/dflash2", "--conversation-cache-mib", "1024"};
    (void)ParseServeSettings(bad1);
  } catch (const std::runtime_error&) { threw_cache = true; }
  assert(threw_cache);

  bool threw_replay = false;
  try {
    std::vector<std::string_view> bad2{"--dflash", "/tmp/dflash2", "--session-replay", "1"};
    (void)ParseServeSettings(bad2);
  } catch (const std::runtime_error&) { threw_replay = true; }
  assert(threw_replay);
}

}  // namespace

int main() {
  // 1. Target layer tap mapping
  assert(DFlashAuxSlot(19) == 0);
  assert(DFlashAuxSlot(23) == 1);
  assert(DFlashAuxSlot(27) == 2);
  assert(DFlashAuxSlot(31) == 3);
  assert(DFlashAuxSlot(35) == 4);
  assert(DFlashAuxSlot(0) == -1);
  assert(DFlashAuxSlot(39) == -1);

  // 2. BF16 round-trip
  const float f = 1.5f;
  assert(DFlashBf16ToFloat(DFlashFloatToBf16(f)) == f);
  assert(DFlashRoundBf16(-2.25f) == -2.25f);

  // 3. 2-tap grouped dynamic conv (causal inside block: t=0 sees tap 0 only, t=1 sees tap 0 + tap 1)
  constexpr int B = 2;
  std::vector<float> proj(B * kDFlashConvProjOut, 0.f);
  std::vector<float> x(B * kDFlashHidden, 0.f);
  std::vector<uint16_t> base0(2 * kDFlashHidden, DFlashFloatToBf16(0.f));
  for (int c = 0; c < kDFlashHidden; ++c) base0[c] = DFlashFloatToBf16(1.f);  // tap 0 = 1.0
  base0[kDFlashHidden + 5] = DFlashFloatToBf16(0.5f);  // tap 1 channel 5 = 0.5
  x[0 * kDFlashHidden + 5] = 2.0f;
  x[1 * kDFlashHidden + 5] = 4.0f;
  // group 0 (channels 0..15): add delta0 tap0=+0.25 at t=0, tap1=+0.5 at t=1, and side-1 delta=+0.75
  proj[0 * kDFlashConvProjOut + 0] = 0.25f;
  proj[1 * kDFlashConvProjOut + kDFlashConvGroups + 0] = 0.5f;
  proj[1 * kDFlashConvProjOut + 2 * kDFlashConvGroups + 0] = 0.75f;
  std::vector<float> y(B * kDFlashHidden, 0.f);
  std::vector<float> d1(B * 2 * kDFlashConvGroups, 0.f);
  DFlashConvPrepareRef(proj.data(), x.data(), base0.data(), y.data(), d1.data(), B);
  // t=0, c=5: (1.0 + 0.25) * 2.0 = 2.5
  assert(std::fabs(y[0 * kDFlashHidden + 5] - 2.5f) < 1e-6f);
  // t=1, c=5: (1.0 + 0.0) * 4.0 + (0.5 + 0.5) * 2.0 = 6.0
  assert(std::fabs(y[1 * kDFlashHidden + 5] - 6.0f) < 1e-6f);
  assert(std::fabs(d1[(1 * 2 + 0) * kDFlashConvGroups + 0] - 0.75f) < 1e-6f);

  // 4. CandidateSelector left-to-right greedy Markov walk
  constexpr int P = 2, K = 3, R = 4, V = 10;
  int cand_ids[P * K] = {2, 3, 4, 5, 6, 7};
  float unary[P * K] = {1.0f, 0.9f, 0.5f, 1.0f, 0.8f, 0.2f};
  float hproj[P * R] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f};
  std::vector<uint16_t> pred_cb(V * R, DFlashFloatToBf16(0.f));
  std::vector<uint16_t> succ_cb(V * R, DFlashFloatToBf16(0.f));
  // Anchor=1 prefers successor 3 on dim 0 (+2.0 -> total 2.9 vs 1.0)
  pred_cb[1 * R + 0] = DFlashFloatToBf16(2.0f);
  succ_cb[3 * R + 0] = DFlashFloatToBf16(1.0f);
  // Token 3 prefers successor 6 on dim 1 (+3.0 -> total 3.8 vs 1.0)
  pred_cb[3 * R + 1] = DFlashFloatToBf16(3.0f);
  succ_cb[6 * R + 1] = DFlashFloatToBf16(1.0f);
  int out[P] = {};
  DFlashSelectorGreedyWalkRef(cand_ids, unary, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out);
  assert(out[0] == 3);
  assert(out[1] == 6);

  // 4b. A NaN drafter row gives no candidates (all ids -1). The walk must stop there and never propose -1.
  {
    std::vector<float> nan_row(4096, std::nanf(""));
    int nan_ids[kDFlashSelTopK] = {};
    float nan_vals[kDFlashSelTopK] = {};
    DFlashTopK16TwoStageRef(nan_row.data(), int(nan_row.size()), nullptr, nan_ids, nan_vals);
    for (int k = 0; k < kDFlashSelTopK; ++k) assert(nan_ids[k] == -1);
    // Slot 0 normal, slot 1 all -1 (NaN row), slot 2 normal: the walk proposes slot 0 only.
    constexpr int P3 = 3;
    int ids3[P3 * K] = {2, 3, 4, nan_ids[0], nan_ids[1], nan_ids[2], 5, 6, 7};
    float unary3[P3 * K] = {1.0f, 0.9f, 0.5f, -INFINITY, -INFINITY, -INFINITY, 1.0f, 0.8f, 0.2f};
    float hproj3[P3 * R] = {};
    int out3[P3] = {7, 7, 7};
    DFlashSelectorGreedyWalkRef(ids3, unary3, hproj3, pred_cb.data(), succ_cb.data(), 1, P3, K, R, out3);
    assert(out3[0] == 2);
    assert(out3[1] == -1 && out3[2] == -1);
    assert(DFlashProposalCount(out3, P3) == 1);
    // Slot 0 all -1: zero proposals, so the caller runs a plain verify step.
    int ids0[P * K] = {-1, -1, -1, 5, 6, 7};
    float unary0[P * K] = {-INFINITY, -INFINITY, -INFINITY, 1.0f, 0.8f, 0.2f};
    int out0[P] = {7, 7};
    DFlashSelectorGreedyWalkRef(ids0, unary0, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out0);
    assert(out0[0] == -1 && out0[1] == -1);
    assert(DFlashProposalCount(out0, P) == 0);
    // Rows with some -1 candidates (small V, partial NaN): skip the -1 entries even if their unary score is huge.
    // Pad succ_cb with one row before index 0 so reading cid == -1 stays inside valid storage if the guard were absent.
    // Place valid candidate first and -1 second so a higher score on -1 would overwrite best_id if cid < 0 were not skipped.
    std::vector<uint16_t> succ_padded((V + 1) * R, DFlashFloatToBf16(0.f));
    for (int r = 0; r < R; ++r) succ_padded[r] = DFlashFloatToBf16(100.f);  // poisoned row at index -1
    std::copy(succ_cb.begin(), succ_cb.end(), succ_padded.begin() + R);
    int idsp[P * K] = {3, -1, -1, 6, -1, -1};
    float unaryp[P * K] = {1.0f, 100.0f, -INFINITY, 0.8f, 100.0f, -INFINITY};
    int outp[P] = {};
    DFlashSelectorGreedyWalkRef(idsp, unaryp, hproj, pred_cb.data(), succ_padded.data() + R, 1, P, K, R, outp);
    assert(outp[0] == 3 && outp[1] == 6);
    assert(DFlashProposalCount(outp, P) == 2);
    // Also cover -1 in slot 0 followed by a valid candidate.
    int idsp2[P * K] = {-1, 3, -1, -1, 6, -1};
    float unaryp2[P * K] = {-INFINITY, 1.0f, -INFINITY, -INFINITY, 0.8f, -INFINITY};
    int outp2[P] = {};
    DFlashSelectorGreedyWalkRef(idsp2, unaryp2, hproj, pred_cb.data(), succ_padded.data() + R, 1, P, K, R, outp2);
    assert(outp2[0] == 3 && outp2[1] == 6);
    assert(DFlashProposalCount(outp2, P) == 2);
    // Normal rows: the count is the full list.
    assert(DFlashProposalCount(out, P) == P);
  }

  // 5. Two-stage parallel top-16 exact parity (including ties and block_ids mapping)
  {
    constexpr int kV = 4097;
    std::vector<float> logits(kV);
    for (int i = 0; i < kV; ++i) logits[i] = std::sin(float(i) * 0.137f) * 10.f;
    // Inject exact ties across different chunks to verify deterministic lowest-index tie-breaking
    logits[17] = 25.0f;
    logits[2049] = 25.0f;
    logits[4095] = 25.0f;
    int ids_two[kDFlashSelTopK] = {};
    float vals_two[kDFlashSelTopK] = {};
    DFlashTopK16TwoStageRef(logits.data(), kV, nullptr, ids_two, vals_two);
    std::vector<int> order(kV);
    for (int i = 0; i < kV; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < kDFlashSelTopK; ++k) {
      assert(ids_two[k] == order[k]);
      assert(vals_two[k] == logits[order[k]]);
    }
    assert(ids_two[0] == 17 && ids_two[1] == 2049 && ids_two[2] == 4095);
    // Verify non-null block_ids mapping and small V < 32 edge case
    const int blocks[2] = {10, 30};
    std::vector<float> small_logits(256, -1.f);
    small_logits[5] = 9.0f;
    small_logits[130] = 12.0f;
    DFlashTopK16TwoStageRef(small_logits.data(), 256, blocks, ids_two, vals_two);
    assert(ids_two[0] == 30 * 128 + 2 && vals_two[0] == 12.0f);
    assert(ids_two[1] == 10 * 128 + 5 && vals_two[1] == 9.0f);
    std::vector<float> tiny_logits(20, 0.f);
    tiny_logits[19] = 5.0f;
    DFlashTopK16TwoStageRef(tiny_logits.data(), 20, nullptr, ids_two, vals_two);
    assert(ids_two[0] == 19 && vals_two[0] == 5.0f);
  }

  // 6. Sampled DFlash2 keyed-sampling parity + Serve --dflash settings validation
  TestSampledDFlashParity();
  TestServeDFlashSettings();

  // 7. DFlash2 fixed-R=8 square q_proj and o_proj keep the single-pass fp16-R8 opt-in path (D-M1).
  {
    static_assert(kDFlashBlock == 8, "DFlash2 ForwardBlock must run fixed R=8 rows");
    static_assert(kDFlashSquareUseFp16R8, "DFlash2 q_proj/o_proj must opt into Bf16SquareSplit4R8Kernel");
    auto find_header = []() -> std::filesystem::path {
      namespace fs = std::filesystem;
      const fs::path rel("engine/runtime/qwen4_dflash2.h");
#ifdef CRUCIBLE_REPO_ROOT
      if (const fs::path p = fs::path(CRUCIBLE_REPO_ROOT) / rel; fs::exists(p)) return p;
#endif
      if (const fs::path p = fs::path(__FILE__).parent_path().parent_path() / rel; fs::exists(p)) return p;
      std::error_code ec;
      fs::path dir = fs::read_symlink("/proc/self/exe", ec).parent_path();
      for (int up = 0; !ec && up < 5 && !dir.empty(); ++up, dir = dir.parent_path()) {
        if (fs::exists(dir / rel)) return dir / rel;
      }
      return rel;
    };
    const auto hdr_path = find_header();
    std::ifstream in(hdr_path);
    assert(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    const auto has_opt_in = [&](const std::string& weight_expr) {
      const size_t pos = src.find("LaunchBf16Linear(" + weight_expr);
      assert(pos != std::string::npos);
      const size_t semi = src.find(';', pos);
      assert(semi != std::string::npos);
      const std::string call = src.substr(pos, semi - pos);
      return call.find("kDFlashBlock") != std::string::npos &&
             call.find("kDFlashSquareUseFp16R8") != std::string::npos;
    };
    assert(has_opt_in("L.q_proj"));
    assert(has_opt_in("L.o_proj"));

    // 8. Overhead removal structural checks:
    //    (a) Last layer writes directly to proposal_hidden_out (no 56 KB D2D hipMemcpyAsync).
    assert(src.find("hipMemcpyAsync(proposal_hidden_out") == std::string::npos);
    //    (b) DFlashCtxKvWriteKernel / DFlashBlockQkNormRopeKernel use precomputed rope_inv_freq + cosf/sinf, not FP64 pow/cos/sin.
    const size_t kv_pos = src.find("DFlashCtxKvWriteKernel(");
    const size_t attn_pos = src.find("DFlashSlidingAttnKernel(");
    assert(kv_pos != std::string::npos && attn_pos != std::string::npos && kv_pos < attn_pos);
    const std::string rope_kernels = src.substr(kv_pos, attn_pos - kv_pos);
    assert(rope_kernels.find("pow(") == std::string::npos);
    assert(rope_kernels.find("cos(ang)") == std::string::npos);
    assert(rope_kernels.find("sin(ang)") == std::string::npos);
    assert(rope_kernels.find("DFlashRopeCosSin(") != std::string::npos);
    //    (c) DFlashDraft passes nullptr for choice to skip unused DraftQChoiceKernel / Bf16DraftQChoiceKernel.
    const auto engine_path = hdr_path.parent_path().parent_path() / "engine.hip";
    std::ifstream ein(engine_path);
    assert(ein.good());
    std::ostringstream ess;
    ess << ein.rdbuf();
    const std::string esrc = ess.str();
    const size_t df_pos = esrc.find("DFlashDraft(");
    assert(df_pos != std::string::npos);
    const size_t df_end = esrc.find("Mark(\"dflash_head\")", df_pos);
    assert(df_end != std::string::npos);
    const std::string df_body = esrc.substr(df_pos, df_end - df_pos);
    assert(df_body.find("bf16_draft_q_->Score(x_, xh_, qwen4::kDFlashProposals, logits_, draft_blocks_, nullptr)") !=
           std::string::npos);
    assert(df_body.find("draft_q_->Score(hg.jobs[0].xh, qwen4::kDFlashProposals, logits_, draft_blocks_, nullptr)") !=
           std::string::npos);
  }

  // 9. Selector per-slot margins and adaptive verify depth trimming (lossless for greedy & sampled).
  {
    int out_m[P] = {};
    float margins_m[P] = {};
    DFlashSelectorGreedyWalkRef(cand_ids, unary, hproj, pred_cb.data(), succ_cb.data(), 1, P, K, R, out_m, margins_m);
    assert(out_m[0] == 3 && out_m[1] == 6);
    // Slot 0: scores are cand 2 -> 1.0, cand 3 -> 2.9, cand 4 -> 0.5 => margin = 2.9 - 1.0 = 1.9
    assert(std::fabs(margins_m[0] - 1.9f) < 1e-5f);
    // Slot 1: scores are cand 5 -> 1.0, cand 6 -> 3.8, cand 7 -> 0.2 => margin = 3.8 - 1.0 = 2.8
    assert(std::fabs(margins_m[1] - 2.8f) < 1e-5f);

    // Tie (best == second) gives 0.f margin; single valid candidate gives +INF; NaN candidate gives 0.f.
    int tie_id[1 * K] = {2, 4, -1};
    float tie_u[1 * K] = {2.0f, 2.0f, -INFINITY};
    int one_out[1] = {};
    float one_m[1] = {};
    DFlashSelectorGreedyWalkRef(tie_id, tie_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 2 && one_m[0] == 0.f);
    assert(DFlashComputeMargin(3.0f, 3.0f) == 0.f);
    assert(std::isinf(DFlashComputeMargin(3.0f, -INFINITY)) && DFlashComputeMargin(3.0f, -INFINITY) > 0.f);
    assert(DFlashComputeMargin(-INFINITY, -INFINITY) == 0.f);

    int one_id[1 * K] = {3, -1, -1};
    float one_u[1 * K] = {1.0f, -INFINITY, -INFINITY};
    DFlashSelectorGreedyWalkRef(one_id, one_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 3 && std::isinf(one_m[0]) && one_m[0] > 0.f);
    int nan_cid[1 * K] = {3, 4, -1};
    float nan_u[1 * K] = {1.0f, std::nanf(""), -INFINITY};
    DFlashSelectorGreedyWalkRef(nan_cid, nan_u, hproj, pred_cb.data(), succ_cb.data(), 1, 1, K, R, one_out, one_m);
    assert(one_out[0] == 3 && one_m[0] == 0.f);

    const std::array<int, kDFlashProposals> toks{10, 11, 12, 13, 14, 15, 16};
    const std::array<float, kDFlashProposals> hi_m{9.f, 9.f, 9.f, 9.f, 9.f, 9.f, 9.f};
    const std::array<float, kDFlashProposals> inf_m{INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    const std::array<float, kDFlashProposals> ninf_m{5.f, 4.f, -INFINITY, 5.f, 5.f, 5.f, 5.f};
    const std::array<float, kDFlashProposals> med_m{3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f, 3.5f};
    const std::array<float, kDFlashProposals> lo_m{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    // Explicit 0 disables cutoff (baseline R=8).
    assert(DFlashAdaptiveProposalCount(toks.data(), lo_m.data(), kDFlashProposals, 0.f, 0.f) == 7);
    // High confidence and +INFINITY (0.99f bucket) keep all 7 at draft_q=0.30.
    assert(DFlashAdaptiveProposalCount(toks.data(), hi_m.data(), kDFlashProposals, 0.30f, 0.f) == 7);
    assert(DFlashAdaptiveProposalCount(toks.data(), inf_m.data(), kDFlashProposals, 0.30f, 0.f) == 7);
    // -INFINITY fails closed under both draft_q and draft_margin.
    assert(DFlashAdaptiveProposalCount(toks.data(), ninf_m.data(), kDFlashProposals, 0.01f, 0.f) == 2);
    assert(DFlashAdaptiveProposalCount(toks.data(), ninf_m.data(), kDFlashProposals, 0.f, 2.0f) == 2);
    // Medium confidence (p=0.75): 0.75^4=0.316 >= 0.30, 0.75^5=0.237 < 0.30 -> trims to 4.
    assert(DFlashAdaptiveProposalCount(toks.data(), med_m.data(), kDFlashProposals, 0.30f, 0.f) == 4);
    // Low confidence (p=0.35): keeps slot 0 only (R=2 instead of R=8).
    assert(DFlashAdaptiveProposalCount(toks.data(), lo_m.data(), kDFlashProposals, 0.30f, 0.f) == 1);
    // Explicit margin threshold trims at first tail slot below threshold, keeps all when above, and NaN fails closed.
    const std::array<float, kDFlashProposals> mix_m{5.f, 4.f, 3.f, 1.5f, 5.f, 5.f, 5.f};
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 2.0f) == 3);
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 1.0f) == 7);
    assert(DFlashAdaptiveProposalCount(toks.data(), mix_m.data(), kDFlashProposals, 0.f, 4.5f) == 1);
    const std::array<float, kDFlashProposals> nan_m{5.f, 4.f, std::nanf(""), 5.f, 5.f, 5.f, 5.f};
    assert(DFlashAdaptiveProposalCount(toks.data(), nan_m.data(), kDFlashProposals, 0.f, 2.0f) == 2);
    assert(DFlashAdaptiveProposalCount(toks.data(), nan_m.data(), kDFlashProposals, 0.01f, 0.f) == 2);
    // NaN row (token[0] == -1) always returns 0.
    const std::array<int, kDFlashProposals> empty_t{-1, -1, -1, -1, -1, -1, -1};
    assert(DFlashAdaptiveProposalCount(empty_t.data(), hi_m.data(), kDFlashProposals, 0.30f, 0.f) == 0);
  }

  // 10. Precomputed DFlash2 RoPE inverse-frequency table parity against FP64 reference.
  {
    float rope_inv[kDFlashRopePairs] = {};
    DFlashFillRopeInvFreqHost(rope_inv);
    for (int pos : {0, 1, 17, 512, 2047, 4096}) {
      for (int i = 0; i < kDFlashRopePairs; ++i) {
        float cs = 0.f, sn = 0.f;
        DFlashRopeCosSin(rope_inv, pos, i, cs, sn);
        const double inv_ref = std::pow(kDFlashRopeTheta, -2.0 * double(i) / double(kDFlashHeadDim));
        const double ang_ref = double(pos) * inv_ref;
        const float cs_ref = static_cast<float>(std::cos(ang_ref));
        const float sn_ref = static_cast<float>(std::sin(ang_ref));
        assert(std::fabs(cs - cs_ref) < 2e-4f);
        assert(std::fabs(sn - sn_ref) < 2e-4f);
      }
    }
  }

  std::printf("qwen4_dflash2_test: OK\n");
  return 0;
}
