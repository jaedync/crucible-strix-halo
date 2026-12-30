#pragma once
#include <filesystem>
#include "../runtime/spec_steps.h"
#include "../switches.h"
#include "../runtime/sampling_generation.h"
#include "../runtime/decode_policy.h"
#include <functional>
#include "../runtime/conversation_resume.h"
#include "../runtime/draft_head_policy.h"
#include "../runtime/draft_vocab.h"
#include "../gfx1151/runtime_memory_policy.h"
#include "../runtime/draft_accept.h"
#include "../runtime/draft_value.h"
#include "../runtime/dflash_lookup_greedy.h"
#include "../exl3/safetensors.h"
#include "../exl3/head_screen_policy.h"
#include "../layers/moe_routing_config.h"
#include "../runtime/gen_options.h"
#include "version.h"

struct GenResult {
  std::vector<int> gen;
  double prefill_s = 0, decode_s = 0;
  long forwards = 0, accepted = 0, proposed = 0, lookup_steps = 0, lookup_accepted = 0;
  SpecSteps steps;
  bool stopped = false;
  DraftHeadPolicy head_policy;
};

// CLI numbers must consume the full field, including unsigned seeds.
template <class T> T GenNumber(const std::string& value) {
  T result{};
  const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
  if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
    throw std::invalid_argument("invalid generation number");
  return result;
}

// Parses option flags/pairs argv[first..argc) into o. Returns false on a bad flag or pair.
bool ParseGenOptions(int argc, char** argv, int first, GenOptions& o) {
  try {
  for (int i = first; i < argc; ) {
    const std::string k = argv[i];
    if (k == "--moe-alpha-norm") {
      o.moe_alpha_norm_set = true;
      if (i + 1 < argc && (std::string(argv[i + 1]) == "0" || std::string(argv[i + 1]) == "1")) {
        o.moe_alpha_norm = std::stoi(argv[i + 1]);
        i += 2;
      } else {
        o.moe_alpha_norm = 1;
        i += 1;
      }
      continue;
    }
    if (i + 1 >= argc) return false;
    const std::string v = argv[i + 1];
    i += 2;
    if (k == "--ids") o.ids = ParseIds(v);
    else if (k == "--stop-ids") o.stop_ids = ParseIds(v);  // the tree-draft spec_sweep had it; heads_ab.py passes it
    else if (k == "--ids-file") {
      std::ifstream f(v);
      if (!f) return false;
      std::stringstream ss;
      ss << f.rdbuf();
      o.ids = ParseIds(ss.str());
    } else if (k == "--n") o.n = std::stoi(v);
    else if (k == "--chunk") { o.chunk = std::stoi(v); o.chunk_set = true; }
    else if (k == "--spec") o.spec = std::stoi(v);
    else if (k == "--draft-head") { o.draft_head = v; ++o.selection_options; }
    else if (k == "--dflash") o.dflash = v;
    else if (k == "--lora") {
      if (v.empty()) return false;
      o.lora = v;
    }
    else if (k == "--draft-blocks") {
      if (v.empty()) return false;
      o.draft_blocks = v; ++o.selection_options;
    } else if (k == "--draft-tokens") {
      if (v.empty()) return false;
      o.draft_blocks = v; o.draft_dense = true; ++o.selection_options;
    }
    else if (k == "--draft-margin") o.draft_margin = std::stof(v);
    else if (k == "--draft-q") { o.draft_q = std::stof(v); o.draft_q_set = true; }
    else if (k == "--draft-adapt") { o.adapt = GenNumber<int>(v); o.adapt_set = true; }
    else if (k == "--draft-head-auto") o.head_auto = GenNumber<int>(v);
    else if (k == "--mtp-prefix") o.mtp_prefix = GenNumber<int>(v);
    else if (k == "--draft-last-head") o.last_head = std::stoi(v);
    else if (k == "--lookup") o.lookup = std::stoi(v);
    else if (k == "--lookup-min") o.lookup_min = std::stoi(v);
    else if (k == "--draft-overlap") { o.overlap = std::stoi(v); o.overlap_set = true; }
    else if (k == "--draft-value") { o.draft_value = std::stoi(v); o.draft_value_set = true; }
    else if (k == "--dump") o.dump = v;
    else if (k == "--dump-state") o.state_dump = v;
    else if (k == "--dump-logits") o.logits_dump = v;
    else if (k == "--debug-schedule") o.debug_schedule = v;
    else if (k == "--debug-restore-at") o.debug_restore_at = GenNumber<size_t>(v);
    else if (k == "--debug-state-at") o.debug_state_at = GenNumber<size_t>(v);
    else if (k == "--dump-step-logits") o.step_logits = v;
#if CRUCIBLE_DEBUG_NONFINITE & 4
    else if (k == "--inject") o.inject = v;
#endif
    else if (k == "--prefill") o.prefill_rows = std::stoi(v);
    else if (k == "--ctx") o.ctx = std::stoi(v);
    else if (k == "--steps") o.steps = std::stoi(v) != 0;
    else if (k == "--temperature") o.sampling.temperature = GenNumber<double>(v);
    else if (k == "--top-k") o.sampling.top_k = GenNumber<int>(v);
    else if (k == "--top-p") o.sampling.top_p = GenNumber<double>(v);
    else if (k == "--min-p") o.sampling.min_p = GenNumber<double>(v);
    else if (k == "--seed") o.sampling.seed = GenNumber<uint64_t>(v);
    else if (k == "--presence-penalty") o.sampling.presence_penalty = GenNumber<double>(v);
    else if (k == "--frequency-penalty") o.sampling.frequency_penalty = GenNumber<double>(v);
    else if (k == "--repetition-penalty") o.sampling.repetition_penalty = GenNumber<double>(v);
    else if (k == "--moe-top-k") { o.moe_top_k_set = true; o.moe_top_k = GenNumber<int>(v); }
    else return false;
  }
  } catch (const std::exception&) { return false; }
  if (o.prefill_rows == kPrefillAuto && o.chunk_set) o.prefill_rows = 0;
  // Calibrated default adaptive DFlash2 verify depth (0.15f); explicit --draft-q 0 disables trimming.
  if (!o.dflash.empty() && !o.draft_q_set) o.draft_q = crucible::kDFlashDefaultDraftQ;
  // Explicit --draft-q, --draft-margin, or --dflash takes precedence over default value-aware sizing unless
  // --draft-value was explicitly passed.
  if (!o.draft_value_set && (o.draft_q_set || !o.dflash.empty() || o.draft_margin > 0.f)) o.draft_value = 0;
  return true;
}

// Validates o and loads its draft selection. Returns 0 or a process exit code.
int CheckGenOptions(const GenOptions& o, std::vector<int>& blocks) {
  if (const std::string error = o.sampling.Error(kVocab); !error.empty()) {
    std::fprintf(stderr, "invalid sampling: %s\n", error.c_str());
    return 2;
  }
  if (!o.dflash.empty()) {
#if !defined(__HIPCC__) || !defined(QWEN4_MODEL_TARGET)
    std::fprintf(stderr, "--dflash is only supported on Qwen4 GPU builds\n");
    return 2;
#else
    if (o.spec <= 0) {
      std::fprintf(stderr, "--dflash requires --spec > 0\n");
      return 2;
    }
#endif
  }
  if (o.sampling.HostDraw() && o.overlap && o.overlap_set) {
    std::fprintf(stderr, "sampling does not support --draft-overlap; use --draft-overlap 0\n");
    return 2;
  }
  if (o.sampling.HostDraw() && o.head_auto) {
    std::fprintf(stderr, "sampling does not support the online draft head; use --draft-head-auto 0\n");
    return 2;
  }
  if (o.chunk < 1 || o.chunk > kMaxRows || o.spec < 0 || o.spec >= kMaxRows || o.selection_options > 1 ||
      o.lookup < 0 || o.lookup >= kMaxRows || o.lookup_min < 1 || o.lookup_min > 32 ||
      !std::isfinite(o.draft_margin) || o.draft_margin < 0.f ||
      !std::isfinite(o.draft_q) || o.draft_q < 0.f || o.draft_q > 1.f ||
      (o.draft_head != "full" && o.draft_head != "64k") ||
      o.adapt < 0 || o.adapt > 1 ||
      (AdaptiveDraft(o) && (o.draft_dense || (!BuiltinDraft(o) && o.draft_blocks.empty()))) ||
      o.head_auto < 0 || o.head_auto > 1 ||
      (o.head_auto && ((!BuiltinDraft(o) && o.draft_blocks.empty()) || o.spec == 0)) ||
      (o.last_head != 0 && o.last_head != 1) || (o.overlap != 0 && o.overlap != 1) ||
      (o.draft_value != 0 && o.draft_value != 1) ||
      o.prefill_rows < kPrefillAuto || o.prefill_rows > kMaxPrefillRows ||
      o.mtp_prefix < 0 || o.mtp_prefix > 262144 ||
      (o.moe_top_k_set && (o.moe_top_k < 1 || o.moe_top_k > crucible::kMaxRuntimeMoeTopK)) ||
      (o.moe_alpha_norm_set && o.moe_alpha_norm != 0 && o.moe_alpha_norm != 1)) {
    std::fprintf(stderr, "bad arguments\n");
    return 2;
  }
  if (!ValidTokenIds(o.ids, kVocab)) {
    std::fprintf(stderr, "token IDs must be in [0, %d)\n", kVocab);
    return 2;
  }
  if (!RequestFitsContext(o.ids.size(), o.n, o.ctx)) {
    std::fprintf(stderr, "the prompt and output must fit --ctx; --n and --ctx must be positive\n");
    return 2;
  }
  blocks.clear();
  if (BuiltinDraft(o)) {
    blocks = ResolveDraftBlocks(o, {});
    return 0;
  }
  if (o.draft_blocks.empty()) return 0;
  std::ifstream f(o.draft_blocks);
  if (!f) {
    std::fprintf(stderr, "cannot open draft selection: %s\n", std::filesystem::path(o.draft_blocks).filename().string().c_str());
    return 2;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  try {
    blocks = ParseDraftSelection(ss.str());
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "invalid draft selection %s: %s\n", o.draft_blocks.c_str(), error.what());
    return 2;
  }
  const int limit = o.draft_dense ? kVocab : kVocab / 128;
  if (!f || !ValidDraftSelection(blocks, limit)) {
    std::fprintf(stderr, "draft selection %s needs sorted unique IDs in [0, %d)\n", o.draft_blocks.c_str(), limit);
    return 2;
  }
  return 0;
}

// Returns true when <ckpt_dir>/config.json identifies a dense (non-MoE) model:
// top-level or nested text_config model_type "qwen4"/"qwen4_text", or explicit num_experts == 0.
inline bool CheckpointIsDenseConfig(const std::string& ckpt_dir) {
  const std::filesystem::path cfg_path = std::filesystem::path(ckpt_dir) / "config.json";
  std::ifstream f(cfg_path);
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();
  try {
    st::Scanner sc(text, cfg_path.string(), /*throw_on_error=*/true);
    std::string top_type, text_type;
    bool num_experts_zero = false;
    auto parse_obj = [&](auto& self, bool in_text) -> void {
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string key = sc.Str();
        sc.Expect(':');
        if (key == "model_type" && sc.Peek('"')) {
          const std::string val = sc.Str();
          if (in_text) text_type = val;
          else top_type = val;
        } else if (key == "num_experts") {
          if (sc.Peek('-') || (sc.Peek('0') || sc.Peek('1') || sc.Peek('2') || sc.Peek('3') || sc.Peek('4') ||
                              sc.Peek('5') || sc.Peek('6') || sc.Peek('7') || sc.Peek('8') || sc.Peek('9'))) {
            if (sc.Int() == 0) num_experts_zero = true;
          } else {
            sc.Skip();
          }
        } else if (!in_text && key == "text_config" && sc.Peek('{')) {
          self(self, true);
        } else {
          sc.Skip();
        }
        sc.Separator('}');
      }
      sc.Expect('}');
    };
    parse_obj(parse_obj, false);
    if (top_type == "qwen4" || top_type == "qwen4_text" ||
        text_type == "qwen4" || text_type == "qwen4_text") {
      return true;
    }
    return num_experts_zero;
  } catch (const std::exception&) {
    return false;
  }
}

// Validates checkpoint-dependent CLI flags before setting process env vars or loading weights.
inline int CheckGenCheckpointOptions(const std::string& ckpt_dir, const GenOptions& o) {
  if ((o.moe_top_k_set || o.moe_alpha_norm_set) && CheckpointIsDenseConfig(ckpt_dir)) {
    std::fprintf(stderr,
                 "--moe-top-k and --moe-alpha-norm apply only to MoE models; remove them for dense checkpoints\n");
    return 2;
  }
  return 0;
}

// Trunk stacks and the carry row of the current request; the first call allocates them as zeros.
// Greedy and sampled requests keep separate buffers. gen --jobs clears both between jobs.
struct GenScratch { float* stacks; float* carry; };
inline GenScratch& GreedyScratch() {
  static GenScratch scratch{Zeros<float>((size_t)(kMaxRows + 1) * kWide), Zeros<float>(kWide)};
  return scratch;
}
inline GenScratch& SampledScratch() {
  static GenScratch scratch{Zeros<float>(size_t(kMaxRows + 1) * kWide), Zeros<float>(kWide)};
  return scratch;
}

inline bool PublishGen(const GenOptions& o, GenResult& result, size_t first) {
  if (!o.emit && o.stop_ids.empty()) return false;
  const size_t end = std::min(result.gen.size(), size_t(o.n));
  for (size_t i = first; i < end; ++i) {
    const int token = result.gen[i];
    if (o.emit) o.emit(token);
    if (std::find(o.stop_ids.begin(), o.stop_ids.end(), token) != o.stop_ids.end()) {
      result.gen.resize(i + 1);
      result.stopped = true;
      return true;
    }
  }
  return false;
}

inline GenResult RunSampledGen(Engine& eng, const GenOptions& o, const std::vector<int>& blocks) {
  eng.DraftHead(blocks, o.last_head != 0 || o.draft_margin > 0 || o.draft_q > 0 || o.draft_value != 0,
                o.draft_dense, AdaptiveDraft(o));
  eng.ObserveDraft(o.ids.data(), int(o.ids.size()));
  float* const stacks = SampledScratch().stacks;
  float* const carry = SampledScratch().carry;
  SampledGenerationOptions options;
  options.sampling = o.sampling;
  options.n = o.n; options.chunk = o.chunk; options.spec = o.n == 1 ? 0 : o.spec;
  options.mtp_prefix = o.mtp_prefix;
  options.lookup = o.lookup; options.lookup_min = o.lookup_min;
  options.draft_margin = o.draft_margin; options.draft_q = o.draft_q;
  options.profile = crucible::SwitchText("CRUCIBLE_PROFILE") != nullptr;
  options.score_prefill = o.last_head == 0;
  options.stop_ids = o.stop_ids; options.dump = o.dump;
  options.conversation = o.conversation;
  options.target_trace = o.sampling_trace;
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
  if (eng.HasDFlash2()) {
    const bool full_head = (o.draft_head == "full");
    const float draft_q = o.draft_q_set ? o.draft_q : (o.draft_margin > 0.f ? 0.f : crucible::kDFlashDefaultDraftQ);
    const float draft_margin = o.draft_margin;
    options.dflash_block = crucible::qwen4::kDFlashBlock;
    options.dflash_draft = [&eng, full_head, draft_q, draft_margin](
                               int anchor, int cur_pos, int limit, std::vector<float>* margins) {
      const auto props = eng.DFlashDraft(anchor, cur_pos, full_head);
      // Cut at the first negative id (NaN drafter row) and apply calibrated adaptive verify depth.
      const int k = std::min(limit, crucible::DFlashAdaptiveProposalCount(
                                        props.tokens.data(), props.margins.data(), int(props.tokens.size()),
                                        draft_q, draft_margin));
      if (margins) margins->assign(props.margins.begin(), props.margins.begin() + k);
      return std::vector<int>(props.tokens.begin(), props.tokens.begin() + k);
    };
    options.dflash_commit = [&eng](int pos0, int count) { eng.DFlashCommit(pos0, count, 0); };
  }
#endif
  GenResult result;
  result.steps.Enable(o.steps);
  const auto copy = [](float* dst, const float* src, size_t count) {
    HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, 0));
  };
  const auto emit = [&](int token) { if (o.emit) o.emit(token); };
  const auto sampled = GenerateSampled(eng, o.ids, options, stacks, carry, copy, emit, result.steps);
  result.gen = sampled.ids;
  result.prefill_s = sampled.prefill_seconds; result.decode_s = sampled.decode_seconds;
  result.forwards = sampled.forwards; result.accepted = sampled.accepted; result.proposed = sampled.attempted;
  result.lookup_steps = sampled.lookup_steps; result.lookup_accepted = sampled.lookup_accepted;
  result.stopped = sampled.stopped;
  return result;
}

// The diagnostic needs the device engine (slot checkpoints); the CPU test of RunGen compiles without it.
#ifdef __HIPCC__
#include "gen_debug_schedule.h"
#endif

// RunPrompt picks the bulk prefill path at compile time; an engine without it would fall back to Forward silently.
static_assert(crucible::HasGemmPrefill<Engine>, "RunGen needs the GEMM prefill engine interface");

// Temperature zero keeps the original engine calls and greedy verification.
GenResult RunGen(Engine& eng, const GenOptions& o, const std::vector<int>& blocks) {
#if CRUCIBLE_DEBUG_NONFINITE & 4
  eng.SetInject(o.inject);
#endif
#ifdef __HIPCC__
  if (!o.debug_schedule.empty()) return RunDebugSchedule(eng, o);
#endif
  const std::vector<int> selected = ResolveDraftBlocks(o, blocks);
  // A penalized greedy request takes the host path too: its token comes from the penalized logits row.
  if (o.sampling.HostDraw()) return RunSampledGen(eng, o, selected);
  const std::vector<int>& ids = o.ids;
  const int n = o.n, ctx = o.ctx, spec = o.n == 1 ? 0 : o.spec, lookup = o.lookup, chunk = o.chunk;
  const int prefill_rows = eng.PrefillRows();
  const size_t mtp_start = DraftWarmupStart(ids.size(), o.mtp_prefix);
  GenResult res;
  eng.DraftHead(selected, o.last_head != 0 || o.draft_margin > 0.f || o.draft_q > 0.f || o.draft_value != 0,
                o.draft_dense, AdaptiveDraft(o));
  eng.ObserveDraft(ids.data(), (int)ids.size());
  const bool prof = crucible::SwitchText("CRUCIBLE_PROFILE") != nullptr;
  float* const stk = GreedyScratch().stacks;
  float* const carry = GreedyScratch().carry;
  double t0 = Now();
  ConversationResume resume;
  if (o.conversation && o.conversation->restore) resume = o.conversation->restore(stk, carry);
  else eng.Reset();
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
  if (eng.HasDFlash2()) eng.DFlashStart(eng.ActiveStream(), int(ids.size()));
#endif
  // A replayed tail inside the warm-up window keeps its gap-free MTP state. A tail without MTP state (a spec 0 turn)
  // restarts the warm-up at the restored length, as batch serve does. Otherwise a fresh window as usual.
  const bool from_tail = o.conversation && o.conversation->continue_tail;
  const bool continue_mtp = from_tail && resume.length > mtp_start && resume.mpos > 0;
  if (spec && o.mtp_prefix && resume.length && !continue_mtp) {
    if (resume.length > mtp_start && !from_tail) throw std::runtime_error("snapshot overlaps the new MTP warmup window");
    eng.ResetMtp();
    resume = ConversationTargetResume(resume);
  }
  int mpos = resume.mpos;
  float* next_logits = o.logits_dump.empty() ? nullptr : Zeros<float>(kVocab);
  if (prof && prefill_rows) eng.EnableProfile();
  const auto copy = [](float* dst, const float* src, size_t count) {
    HIP_OK(hipMemcpyAsync(dst, src, count * sizeof(float), hipMemcpyDeviceToDevice, 0));
  };
  const std::vector<int> last = [&] {
    crucible::ScopedHeadScreenHint prompt_hs(
        eng, next_logits ? crucible::HeadScreenHint::kExact : crucible::HeadScreenHint::kGreedy);
    return RunPrompt(eng, std::span<const int>(ids), chunk,
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
        spec > 0 && !eng.HasDFlash2(),
#else
        spec > 0,
#endif
        o.dump,
        stk, carry, mpos, copy,
        [&](float* s, const int* tokens, int count, int pos) { eng.Mtp(s, tokens, count, pos, o.last_head == 0); },
        [&](int row) { if (next_logits) copy(next_logits, eng.logits() + size_t(row) * kVocab, kVocab); },
        o.mtp_prefix, resume, o.conversation);
  }();
  const bool have_carry = spec && (resume.length < ids.size() || resume.have_carry);
  eng.Synchronize();
  res.prefill_s = Now() - t0;
  if (prof && prefill_rows) {
    std::fprintf(stderr, "prefill profile:\n");
    eng.Report(1);
    eng.EnableProfile(false);
  }
  eng.DumpState(o.state_dump, mpos, stk, carry);
  if (next_logits && resume.length == ids.size() && resume.logits.size() == kVocab)
    HIP_OK(hipMemcpyAsync(next_logits, eng.logits(), sizeof(float) * kVocab, hipMemcpyDeviceToDevice, 0));
  if (next_logits) QsaWriteCapture(o.logits_dump, next_logits, kVocab);
  if (next_logits) HIP_OK(hipFree(next_logits));
  eng.ClearExpertCounts();
  std::vector<int>& gen = res.gen;
  gen = {last.back()};
  eng.ObserveDraft(gen.data(), 1);
  PublishGen(o, res, 0);
  FlushDeferredPrompt(o.conversation, stk, carry);
  if (prof) eng.EnableProfile();
  if (prof && o.overlap)
    std::fprintf(stderr, "profile excludes the asynchronous verification head; use wall time for overlap\n");
  SpecSteps& st = res.steps;
  st.Enable(o.steps);
  t0 = Now();
  long& forwards = res.forwards;
  long& accepted = res.accepted;
  // Prompt lookup's history (fed only when lookup is on).
  LookupIndex history(o.lookup_min);
  if (lookup) {
    [&](auto& e) {
      if constexpr (requires { e.TokenClasses(); }) {
        history.AppendPrompt(ids, &e.TokenClasses());
      } else {
        history.Append(ids);
      }
    }(eng);
    history.Append(std::span<const int>(&gen.back(), 1));
  }
  ConversationResume tail = resume;
  tail.length = eng.Length(); tail.mpos = mpos; tail.replay = 0;
  tail.next_id = gen.back(); tail.have_carry = have_carry; tail.pending_tokens.clear();
  tail.prompt_only = false;
  bool save_tail = o.conversation && o.conversation->save && o.conversation->save_generated_tail &&
                   !(o.overlap && o.overlap_set);
  const bool overlap_enabled = o.overlap != 0 && !save_tail;
  crucible::ScopedHeadScreenHint gen_hs_scope(
      eng, save_tail ? crucible::HeadScreenHint::kExact : crucible::HeadScreenHint::kGreedy);
  if (spec == 0) {
    for (int i = 1; i < n && !res.stopped; ++i) {
      st.Begin();
      gen.push_back(eng.Forward(&gen.back(), 1, 0, 1, o.dump)[0]);
      if (save_tail) { tail.logits = eng.CopyLogits(1); CopyRows(eng, carry, 0, 0, 1); }
      st.End(SpecSteps::kVerify, 1);
      st.StepDone();
      PublishGen(o, res, gen.size() - 1);
    }
    forwards = long(gen.size()) - 1;
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
  } else if (eng.HasDFlash2()) {
    const int replay = crucible::RunGreedyDFlashLookupLoop(eng, o, res, st, history, ctx, spec, lookup,
                                        crucible::qwen4::kDFlashProposals, crucible::qwen4::kDFlashBlock,
                                        forwards, accepted,
                                        [](const GenOptions& oo, GenResult& rr, size_t first) {
                                          return PublishGen(oo, rr, first);
                                        }, resume.length == ids.size() ? resume.replay : 0);
    if (save_tail) {
      // A stop can cut a verified block before its bonus row. Save only the target rows
      // leading to published tokens. The next request rebuilds its own draft window.
      const auto kept = ConversationTailState(eng.Length(), ids.size(), gen.size(), replay);
      if (kept) {
        eng.Truncate(kept->length);
        tail = {kept->length, 0, kept->replay, gen.back(), false, {}, eng.CopyLogits(1, kept->replay)};
      } else save_tail = false;
    }
#endif
  } else {
    // Pending trunk stacks pair with the exact tokens that follow them.
    if (resume.length != ids.size() || resume.pending_tokens.empty())
      HIP_OK(hipMemcpyAsync(stk, carry, sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
    std::vector<int> ctoks = resume.length == ids.size() && !resume.pending_tokens.empty()
                            ? resume.pending_tokens : std::vector<int>{gen.back()};
    int replay = resume.length == ids.size() ? resume.replay : 0;
    tail.pending_tokens = ctoks;
    const crucible::DraftCosts draft_costs = crucible::DraftCosts::ForTarget();
    crucible::DraftCalibration draft_cal = crucible::DraftCalibration::ForTarget();
    std::vector<int> draft_buckets;
    crucible::CopySpan copy_rule = crucible::RunCopySpan(eng, lookup, !o.conversation);
    while ((int)gen.size() < n && !res.stopped) {
      const int copy_span = copy_rule.Depth();
      const int rc = (int)ctoks.size();
      const size_t base = eng.Length();
      const int limit = BoundedDraftDepth(std::max(spec, copy_span), ctx, (int)base, mpos, rc);
      if (limit == 0) {
        // Commit pending DeltaNet rows once before the serial fallback.
        gen.push_back(eng.Forward(&gen.back(), 1, replay, 1)[0]);
        if (save_tail) {
          tail.logits = eng.CopyLogits(1);
          CopyRows(eng, carry, 0, 0, 1);
          eng.Mtp(stk, ctoks.data(), rc, mpos, false);
          mpos += rc;
          HIP_OK(hipMemcpyAsync(stk, carry, sizeof(float) * kWide, hipMemcpyDeviceToDevice, 0));
          ctoks = {gen.back()};
          tail.mpos = mpos; tail.replay = 0; tail.pending_tokens = ctoks;
          tail.have_carry = false;
        }
        if (lookup) history.Append(std::span<const int>(&gen.back(), 1));
        eng.ObserveDraft(&gen.back(), 1);
        replay = 0;
        ++forwards;
        PublishGen(o, res, gen.size() - 1);
        continue;
      }
      const double head_step_start = Now();
      const bool full_head = o.head_auto && res.head_policy.UseFull();
      // No draft past the token limit or after a stop ID can commit a token (draft_stop.h).
      const int room = DraftRoom(size_t(n) - gen.size());
      const int max_chain = std::min({spec, limit, room});
      draft_buckets.clear();
      bool use_lookup = false;
      const int copy_depth = std::min({lookup, limit, room});
      std::vector<int> drafts = history.StackedDraft(std::min({copy_span, limit, room}));
      if (!drafts.empty()) {
        // Populate the MTP cache even when a long suffix makes the scored head redundant.
        st.Begin();
        eng.Mtp(stk, ctoks.data(), rc, mpos, false);
        st.End(SpecSteps::kMtpFirst, rc);
        mpos += rc;
        use_lookup = true;
        st.Margin(0, -1.f);
        ++res.lookup_steps;
      }
      // Fixed-depth GPU-resident MTP chain (single D2H sync) when no per-step margin stop or lookup applies.
      const bool fixed_gpu_chain =
          max_chain > 1 && o.draft_value == 0 && o.draft_q == 0.f && o.draft_margin == 0.f && lookup == 0 &&
          o.stop_ids.empty() && o.last_head != 0 && !o.steps;
      [&]<class E>(E& e) {
        if constexpr (requires { e.MtpChainGpu(stk, ctoks.data(), rc, mpos, max_chain, full_head); }) {
          if (fixed_gpu_chain) {
            const auto choices = e.MtpChainGpu(stk, ctoks.data(), rc, mpos, max_chain, full_head);
            mpos += rc;
            drafts.reserve(choices.size());
            for (const auto& ch : choices) drafts.push_back(ch.token);
          }
        }
      }(eng);
      if (drafts.empty()) {
        st.Begin();
        drafts.push_back(eng.Mtp(stk, ctoks.data(), rc, mpos, true, full_head)[rc - 1]);
        st.End(SpecSteps::kMtpFirst, rc);
        st.Margin(0, eng.DraftMargin());
        mpos += rc;
        std::vector<int> copied = history.Continue(copy_depth, drafts.front());
        use_lookup = copied.size() > 1;
        if (use_lookup) {
          st.Margin(0, -1.f);  // lookup drafts carry no MTP margin
          drafts = copied;
          ++res.lookup_steps;
        } else if (o.draft_value != 0) {
          crucible::DraftValue val;
          int tok = drafts.front();
          float margin = eng.DraftMargin();
          drafts.clear();
          for (int k = 0;;) {
            const int bucket = crucible::DraftMarginBucket(margin);
            const float pk = draft_cal.P(bucket, k);
            if (!val.Keep(draft_costs, pk)) break;
            val.Add(pk);
            drafts.push_back(tok);
            draft_buckets.push_back(bucket);
            if (++k >= max_chain || !ChainMayGrow(drafts, o.stop_ids, room) ||
                !val.Try(draft_costs, draft_cal.NextMean(k)))
              break;
            st.Begin();
            CopyRows(eng, stk, kMaxRows, k == 1 ? rc - 1 : 0, 1);
            tok = eng.Mtp(stk + (size_t)kMaxRows * kWide, &drafts.back(), 1, mpos + k - 1, true, full_head)[0];
            st.End(SpecSteps::kMtpChain, 1);
            margin = eng.DraftMargin();
            st.Margin(k, margin);
          }
        } else {
          // --draft-q: q is the estimated chance that every draft so far is
          // accepted. A draft row pays only while q stays above the threshold.
          float q = DraftAcceptProb(eng.DraftMargin());
          for (int k = 1; k < max_chain && ChainMayGrow(drafts, o.stop_ids, room); ++k) {
            if (o.draft_q > 0.f ? q * kDraftNextPrior < o.draft_q : eng.DraftMargin() < o.draft_margin) break;
            st.Begin();
            CopyRows(eng, stk, kMaxRows, k == 1 ? rc - 1 : 0, 1);
            const int next = eng.Mtp(stk + (size_t)kMaxRows * kWide, &drafts.back(), 1, mpos + k - 1,
                                     true, full_head)[0];
            st.End(SpecSteps::kMtpChain, 1);
            q *= DraftAcceptProb(eng.DraftMargin());
            // A dropped draft is the same as a rejected one: its MTP cache rows
            // are rewritten by the next catch-up call.
            if (o.draft_q > 0.f && q < o.draft_q) break;
            st.Margin(k, eng.DraftMargin());
            drafts.push_back(next);
          }
        }
      }
      TrimDrafts(drafts, o.stop_ids, room);
      if (draft_buckets.size() > drafts.size()) draft_buckets.resize(drafts.size());
      const int depth = (int)drafts.size();
      res.proposed += depth;
      std::vector<int> rows{gen.back()};
      rows.insert(rows.end(), drafts.begin(), drafts.end());
      bool can_overlap = overlap_enabled && depth > 0;
      [&]<class E>(const E& e) {
        if constexpr (requires { e.CanOverlapMtp(mpos, depth + 1); })
          can_overlap = can_overlap && e.CanOverlapMtp(mpos, depth + 1);
      }(eng);
      st.Begin();
      const std::vector<int> ys = eng.Forward(rows.data(), depth + 1, replay, 1, "",
                                               can_overlap ? mpos : -1);
      st.End(SpecSteps::kVerify, depth + 1);
      int a = 0;
      while (a < depth && drafts[a] == ys[a]) ++a;
      eng.Truncate(base + a + 1);
      if (o.draft_value != 0 && !use_lookup && depth > 0) draft_cal.Observe(draft_buckets, depth, a);
      if (can_overlap) {
        mpos += a;
        CopyRows(eng, stk, 0, a, 1);
        ctoks = {ys[a]};
      } else {
        const int prefix = crucible::HoldVerifiedPairs(eng, stk, std::span(ys).first(a + 1), mpos, copy);
        ctoks.assign(ys.begin() + prefix, ys.begin() + a + 1);
      }
      const size_t first = gen.size();
      gen.insert(gen.end(), ys.begin(), ys.begin() + a + 1);
      if (lookup) history.Append(std::span<const int>(ys.data(), a + 1));
      eng.ObserveDraft(ys.data(), a + 1);
      if (use_lookup) {
        res.lookup_accepted += a;
        copy_rule.Observe(history, depth, a);
      }
      replay = a;
      if (save_tail) {
        tail.mpos = mpos; tail.replay = replay; tail.next_id = ys[a];
        tail.pending_tokens = ctoks; tail.logits = eng.CopyLogits(1, a);
        tail.have_carry = false;
      }
      accepted += a;
      ++forwards;
      st.Accepted(depth, a);
      st.StepDone();
      PublishGen(o, res, first);
      if (o.head_auto) res.head_policy.Observe(a + 1, (Now() - head_step_start) * 1e3);
    }
    if (!res.stopped) gen.resize(n);
  }
  res.decode_s = Now() - t0;
  if (save_tail && res.forwards > 0) {
    const size_t logical = ids.size() + gen.size() - 1;
    if (eng.Length() > logical) {
      // Stop and length limits can cut an accepted window. Its first row is committed.
      const int keep = ConversationRetainedRows(eng.Length(), logical, tail.pending_tokens.size());
      if (!keep) save_tail = false;
      else {
        eng.Truncate(logical);
        tail.replay = keep - 1;
        tail.pending_tokens.resize(keep);
        tail.logits = eng.CopyLogits(1, keep - 1);
      }
    }
    if (save_tail) {
      tail.length = eng.Length(); tail.next_id = gen.back();
      o.conversation->save(tail, stk, carry);
    }
  }
  return res;
}

void PrintGen(const GenOptions& o, const GenResult& r) {
  std::printf("ids:");
  for (int g : r.gen) std::printf(" %d", g);
  std::printf("\nprefill %zu tok in %.3f s (%.1f tok/s), decode %d tok in %.3f s (%.2f tok/s)", o.ids.size(),
              r.prefill_s, o.ids.size() / r.prefill_s, o.n - 1, r.decode_s, (o.n - 1) / r.decode_s);
  if (o.spec > 0)
    std::printf(", %ld verify forwards, %.2f drafts accepted per forward (%.1f%%)", r.forwards,
                r.forwards ? (double)r.accepted / r.forwards : 0.,
                r.proposed ? 100.0 * r.accepted / r.proposed : 0.);
  if (o.lookup > 0)
    std::printf(", %ld lookup steps, %ld lookup drafts accepted", r.lookup_steps, r.lookup_accepted);
  std::printf("\n");
  if (o.head_auto)
    std::printf("head policy: restricted %ld steps, full %ld steps, final %s\n",
                r.head_policy.Steps(false), r.head_policy.Steps(true),
                r.head_policy.IncumbentFull() ? "full" : "restricted");
}

#include "../serve/serve.h"
#include "../serve/batched_serve.h"

inline int ServeCommand(int argc, char** argv) {
  ServeSettings settings;
  try {
    std::vector<std::string_view> args;
    for (int index = 3; index < argc; ++index) args.emplace_back(argv[index]);
    settings = ParseServeSettings(args);
  } catch (const std::runtime_error& error) {
    std::fprintf(stderr, "invalid serve options: %s\n", error.what());
    std::fprintf(stderr, "usage: crucible serve CKPT [--ctx N] [--spec D] [--draft-q Q] "
                         "[--draft-head full|64k] [--mtp-prefix N] [--draft-adapt 0|1] "
                         "[--conversation-cache-mib 0..131072] [--prefill 0..4096] "
                         "[--conversation-cache-exact-retry 0|1]\n");
    return 2;
  }
  return Serve(argv[2], settings);
}

#include "batch_cli.h"

// What one gen command prints after RunGen. gen --jobs prints the same into each job's files.
inline void FinishGen(Engine& eng, const GenOptions& o, const GenResult& r) {
  if (AdaptiveDraft(o) && o.spec > 0 && o.n > 1)
    std::fprintf(stderr, "final draft vocabulary %d tokens\n", eng.DraftVocabulary());
  eng.Report((int)r.forwards);
  PrintGen(o, r);
  if (o.steps) r.steps.Print(stderr);
}

#include "gen_jobs.h"

inline int GenJobsCommand(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: crucible gen CKPT --jobs FILE (the jobs carry all other options)\n");
    return 2;
  }
  std::ifstream file(argv[4]);
  if (!file) {
    std::fprintf(stderr, "cannot open job file: %s\n", std::filesystem::path(argv[4]).filename().string().c_str());
    return 2;
  }
  std::stringstream text;
  text << file.rdbuf();
  std::vector<GenJob> jobs;
  try {
    jobs = ParseGenJobs(text.str());
  } catch (const std::invalid_argument& error) {
    std::fprintf(stderr, "invalid job file %s: %s\n", argv[4], error.what());
    return 2;
  }
  if (const std::string issue = GenJobsIssue(jobs); !issue.empty()) {
    std::fprintf(stderr, "job file %s refused: %s\n", argv[4], issue.c_str());
    return 2;
  }
  const GenOptions& load = jobs.front().options;
  if (const int rc = CheckGenCheckpointOptions(argv[2], load)) return rc;
  if (load.moe_top_k_set) setenv("CRUCIBLE_MOE_TOP_K", std::to_string(load.moe_top_k).c_str(), 1);
  if (load.moe_alpha_norm_set) setenv("CRUCIBLE_MOE_ALPHA_NORM", load.moe_alpha_norm ? "1" : "0", 1);
  std::optional<crucible::PeftLoraHost> lora_host;
  if (!load.lora.empty()) {
    try {
      lora_host = crucible::LoadPeftLora(load.lora);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "gen jobs error: --lora: %s\n", error.what());
      return 2;
    }
  }
  std::fprintf(stderr, "gen jobs: %zu jobs after one load (--ctx %d --prefill %s)\n", jobs.size(), load.ctx,
               PrefillText(load.prefill_rows).c_str());
  Engine eng(argv[2], load.ctx, load.prefill_rows);
  if (lora_host) eng.LoadPeftLora(*lora_host);
  try {
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
    if (!load.dflash.empty()) eng.LoadDFlash2(load.dflash);
#endif
    RunGenJobs(eng, jobs, FinishGen);
  } catch (const std::runtime_error& error) {
    std::fprintf(stderr, "gen jobs stopped: %s\n", error.what());
    return 1;
  }
  return 0;
}

// The start of every engine command, before any HIP setup: the HIP host allocation defaults. Returns 0, or the exit
// status (the text is on stderr). The C ABI's serve line runs it too (engine/ffi/engine_ffi.hip), so its stderr is the CLI's.
inline int EngineStartDefaults() {
  if (!SetRuntimeMemoryDefaults()) {
    std::perror("cannot set HIP host allocation policy");
    return 1;
  }
  std::fprintf(stderr, "HSA_SVM_FOR_PAGED_MEM=%s HSA_USERPTR_FOR_PAGED_MEM=%s HSA_USE_SVM=%s "
                       "GPU_PINNED_MIN_XFER_SIZE=%s\n",
               crucible::SwitchText("HSA_SVM_FOR_PAGED_MEM"),
               crucible::SwitchText("HSA_USERPTR_FOR_PAGED_MEM"), crucible::SwitchText("HSA_USE_SVM"),
               crucible::SwitchText("GPU_PINNED_MIN_XFER_SIZE"));
  return 0;
}

// The numerics mode decides which switches apply; a bad value stops here, before any engine is
// built, so every command (serve, gen, gen --jobs, batch, pfbench) exits 2 and no request meets it. Returns 0 or 2;
// error (when not NULL) gets the text of a bad value.
inline int EngineStartNumerics(std::string* error = nullptr) {
  try {
    ValidateNumericsSwitches();
    std::fprintf(stderr, "numerics: %s\n", NumericsModeText());
  }
  catch (const std::invalid_argument& bad) {
    std::fprintf(stderr, "%s\n", bad.what());
    if (error) *error = bad.what();
    return 2;
  }
  return 0;
}

// A bench program that includes engine.hip defines ENGINE_LIBRARY, gets this CLI as CrucibleCliMain
// and writes its own main. The served binary leaves ENGINE_LIBRARY unset and keeps main.
#ifdef ENGINE_LIBRARY
#define ENGINE_CLI_ENTRY CrucibleCliMain
#else
#define ENGINE_CLI_ENTRY main
#endif
int ENGINE_CLI_ENTRY(int argc, char** argv) {
  // Before any HIP setup: the version needs no GPU and no checkpoint.
  if (crucible::IsVersionRequest(argc, argv)) {
    std::printf("%s\n", crucible::VersionLine().c_str());
    return 0;
  }
  // Apply before dispatch: serve and pfbench also initialize HIP below.
  if (const int status = EngineStartDefaults()) return status;
  if (const int status = EngineStartNumerics()) return status;
  if (argc >= 3 && std::string(argv[1]) == "serve") {
    if (const auto batch = TryBatchedServeCommand(argc, argv)) return *batch;
    return ServeCommand(argc, argv);
  }
  if (argc >= 3 && std::string(argv[1]) == "pfbench") return PrefillBench(argc, argv);
  if (argc < 3 || std::string(argv[1]) != "gen") {
    std::fprintf(stderr,
                 "usage: crucible gen CKPT --ids a,b,c [--n N] [--chunk C] [--spec D] [--dump DIR] "
                 "[--ctx N] [--draft-blocks F | --draft-tokens F] [--draft-margin M] [--lookup D] "
                 "[--draft-last-head 0|1] [--draft-overlap 0|1] [--draft-value 0|1] [--draft-q Q] [--steps 0|1] "
                 "[--temperature T] [--top-k K] [--top-p P] [--min-p P] [--seed S] "
                 "[--presence-penalty P] [--frequency-penalty F] [--repetition-penalty R] "
                 "[--draft-head-auto 0|1] [--draft-head full|64k] [--mtp-prefix N] "
                 "[--moe-top-k N] [--moe-alpha-norm [0|1]]\n"
#ifdef QWEN4_MODEL_TARGET
                 "       (default: --spec 7 --draft-q 0.3 --draft-head 64k --mtp-prefix 0;\n"
#else
                 "       (default: --spec 7 --draft-q 0.3 --draft-head 64k --mtp-prefix 4096;\n"
#endif
                 "       --spec 0 is serial, --draft-head full uses the full head, --mtp-prefix 0 is full warmup)\n"
                 "       [--prefill R|0] (default: automatic GEMM; --chunk C selects small rows)\n"
                 "       [--dump-state DIR] [--dump-logits FILE]\n"
                 "       [--debug-schedule 512!,f8,4096 [--debug-restore-at K] [--debug-state-at K] "
                 "[--dump-step-logits FILE]] (diagnostic, spec 0)\n"
                 "       crucible gen CKPT --jobs FILE   (one load, one job per line: "
                 "{\"args\":[gen options],\"stdout\":F,\"stderr\":F}; every job needs the same --ctx and --prefill)\n"
                 "       crucible serve CKPT [--ctx N] [--spec D] [--draft-q Q] "
                 "[--draft-head full|64k] [--mtp-prefix N] [--draft-adapt 0|1] "
                 "[--conversation-cache-mib 0..131072] [--prefill 0..4096] "
                 "[--conversation-cache-exact-retry 0|1]\n");
    return 2;
  }
  if (argc >= 4 && std::string(argv[3]) == "--jobs") return GenJobsCommand(argc, argv);
  if (HasBatchOptions(argc, argv)) return BatchCommand(argc, argv);
  GenOptions o = CliGenOptions();
  std::vector<int> blocks;
  if (!ParseGenOptions(argc, argv, 3, o)) {
    std::fprintf(stderr, "bad arguments\n");
    return 2;
  }
  if (const int rc = CheckGenOptions(o, blocks)) return rc;
  if (const int rc = CheckGenCheckpointOptions(argv[2], o)) return rc;
  if (o.moe_top_k_set) setenv("CRUCIBLE_MOE_TOP_K", std::to_string(o.moe_top_k).c_str(), 1);
  if (o.moe_alpha_norm_set) setenv("CRUCIBLE_MOE_ALPHA_NORM", o.moe_alpha_norm ? "1" : "0", 1);
  std::optional<crucible::PeftLoraHost> lora_host;
  if (!o.lora.empty()) {
    try {
      lora_host = crucible::LoadPeftLora(o.lora);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "gen error: --lora: %s\n", error.what());
      return 2;
    }
  }
  Engine eng(argv[2], o.ctx, o.prefill_rows);
  if (lora_host) eng.LoadPeftLora(*lora_host);
#if defined(__HIPCC__) && defined(QWEN4_MODEL_TARGET)
  if (!o.dflash.empty()) eng.LoadDFlash2(o.dflash);
#endif
  const GenResult r = RunGen(eng, o, blocks);
  FinishGen(eng, o, r);
  return 0;
}
