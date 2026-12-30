// Pure-host DeepSeek-V4.1-Flash (deepseek_v41) backend and batch-v1 serve loop for the Crucible C ABI
// (backend.h / crucible_plugin_v1.h). Validates config.json fail-closed through LoadDeepseekV41Config and runs
// exact DeepseekV41CpuModel inference on synthetic checkpoints (or deterministic ABI skeleton on config-only dirs).
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/deepseekv41/arena_plan.h"
#include "../model/deepseekv41/config.h"
#include "../model/deepseekv41/cpu_ref.h"
#include "../model/deepseekv41/draft_overlay.h"
#include "../model/deepseekv41/dspark.h"
#include "../model/deepseekv41/geometry.h"
#include "../model/deepseekv41/prefix_snapshot.h"
#include "../model/deepseekv41/vision_ref.h"
#include "../runtime/batch_admission.h"
#include "../runtime/constraint.h"
#include "../runtime/constraint_vocab.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../runtime/sha256.h"
#include "../serve/batch_conversation_cache.h"
#include "../serve/logprobs.h"
#include "backend.h"
#include "deepseekv41_paged_kv.h"
#include "plugin_batch_serve.h"

namespace crucible::ffi::deepseekv41 {

inline constexpr int kDsv41MaxServeStreams = 8;
inline constexpr int kDsv41MaxPrefillRows = 4096;
inline constexpr int kDsv41MaxHostSimLayers = 12;
inline constexpr int kDsv41MaxHostSimHidden = 512;
inline constexpr int kDsv41MaxThinkMoeTopK = crucible::deepseekv41::kDeepseekV41MaxThinkMoeTopK;

using crucible::SteadyNowSeconds;
using ffi::SamplingOptionsFromRequest;

inline crucible::deepseekv41::Dsv41MoeRoute Dsv41RouteForPhase(
    const crucible::deepseekv41::DeepseekV41Config& cfg, const sampling::Phases& phases,
    sampling::Phase phase) noexcept {
  const int native = cfg.geom.num_experts_per_tok;
  const int k = phases.RouteK(phase, native, native);
  const bool alpha = phases.RouteAlpha(phase, false);
  return cfg.geom.ResolveMoeRoute({k, alpha});
}

// Exact mode uses ascending GEMV at prefill widths. At 24 rows/s a 2K
// command exceeds the 50-second watchdog. Keep the advertised grid as a
// maximum and report the actual progress through the cursor.
inline size_t Dsv41ChunkLimit(size_t grid, bool exact_mode) {
  constexpr size_t exact_limit = 256;
  return exact_mode ? std::min(grid, exact_limit) : grid;
}

inline crucible::deepseekv41::DeepseekV41Config LoadValidatedConfig(const std::string& dir) {
  if (!crucible::deepseekv41::IsDeepseekV41Checkpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 plugin: checkpoint is not model_type \"deepseek_v41\": " + dir);
  }
  try {
    return crucible::deepseekv41::LoadDeepseekV41Config(dir);
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
}

inline bool IsDsv41Eos(const crucible::deepseekv41::DeepseekV41Config& cfg, int tok) noexcept {
  if (cfg.eos_token_ids.empty()) return tok == cfg.PrimaryEos();
  return std::find(cfg.eos_token_ids.begin(), cfg.eos_token_ids.end(), tok) != cfg.eos_token_ids.end();
}

inline sampling::Options ValidateSampling(const OpenRequest& req, int vocab, int max_route_k) {
  const auto base = ValidateOpenSampling(req, vocab, max_route_k, "deepseekv41 open: ", /*allow_multi_tool=*/true);
  if (req.top_logprobs < 0 || req.top_logprobs > crucible::kMaxTopLogprobs ||
      (req.top_logprobs > 0 && (req.max_tokens != 1 || req.temperature != 0))) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "top_logprobs must be 0 to 20 and needs max_tokens 1 and temperature 0");
  }
  if (req.top_logprobs > 0 && req.constraint) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "a constrained request has no top_logprobs");
  }
  if (req.top_logprobs > 0 && req.phases.HasSampling()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "top_logprobs is not supported with phase sampling");
  }
  if (req.constraint_from < -1 ||
      (req.constraint_from >= 0 && (!req.constraint || static_cast<size_t>(req.constraint_from) > req.ids.size()))) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "constraint_from needs a constraint and must be inside the prompt");
  }
  return base;
}

inline std::string Dsv41FindTokenizerJson(const std::string& checkpoint) {
  const std::filesystem::path root(checkpoint);
  for (const auto& candidate : {root / "tokenizer.json", root / "tokenizer-compat" / "tokenizer.json"}) {
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(candidate, ec);
    if (st.type() != std::filesystem::file_type::not_found) return candidate.string();
  }
  return {};
}

// Extracts </think> and ｜DSML｜ token IDs from tokenizer.json (added_tokens, with model.vocab fallback).
inline void Dsv41FindSpecialTokenIds(const std::string& tok_path, int vocab, int& think_end_out, int& dsml_out) {
  think_end_out = -1;
  dsml_out = -1;
  if (tok_path.empty() || tok_path.find('\0') != std::string::npos) return;
  static constexpr size_t kMaxTokenizerBytes = size_t{64} << 20;
  const auto loaded = st::ReadRegularFileBounded(tok_path, kMaxTokenizerBytes);
  if (!loaded || loaded->empty()) return;
  const std::string& text = *loaded;
  static constexpr std::string_view kThinkEnd = "</think>";
  static constexpr std::string_view kDsml = "\xef\xbd\x9c" "DSML" "\xef\xbd\x9c";
  int vocab_think_end = -1;
  int vocab_dsml = -1;
  try {
    st::Scanner s(text, "tokenizer.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "added_tokens" && s.Peek('[')) {
        s.Expect('[');
        while (!s.Peek(']')) {
          int64_t id = -1;
          std::string content;
          s.Expect('{');
          while (!s.Peek('}')) {
            const std::string fk = s.Str();
            s.Expect(':');
            if (fk == "id") id = s.Int();
            else if (fk == "content") content = s.Str();
            else s.Skip();
            s.Separator('}');
          }
          s.Expect('}');
          if (id >= 0 && id < vocab) {
            if (content == kThinkEnd) think_end_out = static_cast<int>(id);
            else if (content == kDsml) dsml_out = static_cast<int>(id);
          }
          s.Separator(']');
        }
        s.Expect(']');
      } else if (key == "model" && s.Peek('{')) {
        s.Expect('{');
        while (!s.Peek('}')) {
          const std::string mk = s.Str();
          s.Expect(':');
          if (mk == "vocab" && s.Peek('{')) {
            s.Expect('{');
            while (!s.Peek('}')) {
              const std::string tok = s.Str();
              s.Expect(':');
              const int64_t id = s.Int();
              if (id >= 0 && id < vocab) {
                if (tok == kThinkEnd) vocab_think_end = static_cast<int>(id);
                else if (tok == kDsml) vocab_dsml = static_cast<int>(id);
              }
              s.Separator('}');
            }
            s.Expect('}');
          } else {
            s.Skip();
          }
          s.Separator('}');
        }
        s.Expect('}');
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
  } catch (const std::exception&) {
    // Let xgrammar report any malformed tokenizer JSON cleanly on load.
  }
  if (think_end_out < 0) think_end_out = vocab_think_end;
  if (dsml_out < 0) dsml_out = vocab_dsml;
}

struct Dsv41ConstraintBundle {
  std::string checkpoint;
  int vocab = 0;
  std::shared_ptr<crucible::ConstraintService> service;
  std::shared_ptr<std::atomic<int>> default_think_end = std::make_shared<std::atomic<int>>(-2);

  int ResolveThinkEnd() const {
    int cached = default_think_end->load(std::memory_order_acquire);
    if (cached != -2) return cached;
    int think_end = -1;
    int dsml = -1;
    Dsv41FindSpecialTokenIds(Dsv41FindTokenizerJson(checkpoint), vocab, think_end, dsml);
    default_think_end->store(think_end, std::memory_order_release);
    return think_end;
  }
};

inline std::shared_ptr<Dsv41ConstraintBundle> MakeDsv41ConstraintBundle(
    const std::string& checkpoint, const crucible::deepseekv41::DeepseekV41Config& cfg) {
  auto bundle = std::make_shared<Dsv41ConstraintBundle>();
  bundle->checkpoint = checkpoint;
  bundle->vocab = cfg.geom.vocab_size;
  auto think_end_cell = bundle->default_think_end;
  bundle->service = crucible::StartConstraintService([checkpoint, cfg, think_end_cell]() {
    const std::string tok_path = Dsv41FindTokenizerJson(checkpoint);
    if (tok_path.empty()) {
      throw crucible::ConstraintError("constraint_vocab: the tokenizer file does not open");
    }
    int think_end = -1;
    int dsml = -1;
    Dsv41FindSpecialTokenIds(tok_path, cfg.geom.vocab_size, think_end, dsml);
    think_end_cell->store(think_end, std::memory_order_release);
    crucible::ConstraintFamily fam;
    fam.rows = cfg.geom.vocab_size;
    fam.stop = cfg.PrimaryEos();
    fam.think_end = think_end >= 0 ? think_end : -1;
    if (dsml >= 0) fam.text_tokens.push_back(dsml);
    return crucible::LoadConstraintVocab(tok_path, fam);
  });
  return bundle;
}

inline std::shared_ptr<crucible::Constraint> OpenDsv41Constraint(
    const OpenRequest& req, const crucible::deepseekv41::DeepseekV41Config& cfg,
    const std::shared_ptr<Dsv41ConstraintBundle>& bundle) {
  if (!req.constraint) return nullptr;
  if (!bundle || !bundle->service) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "constraint_unsupported: this engine has no structured output");
  }
  const int eff_think_end = (req.phases.think_end_id >= 0) ? req.phases.think_end_id : bundle->ResolveThinkEnd();
  std::shared_ptr<crucible::Constraint> grammar;
  try {
    if (req.constraint->reasoning && (eff_think_end < 0 || eff_think_end >= cfg.geom.vocab_size)) {
      throw crucible::ConstraintError("constraint_vocab: reasoning requires </think> token");
    }
    auto factory = crucible::ServeConstraintFactory(bundle->service, eff_think_end);
    grammar = factory(*req.constraint);
  } catch (const crucible::ConstraintError& e) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
  }
  const int stop_tok = grammar->StopToken();
  const bool has_stop = (req.default_stop && IsDsv41Eos(cfg, stop_tok)) ||
                        (std::find(req.stop_ids.begin(), req.stop_ids.end(), stop_tok) != req.stop_ids.end());
  if (!has_stop || !grammar->ExcludeOtherStops(req.stop_ids) ||
      (req.default_stop && !grammar->ExcludeOtherStops(cfg.eos_token_ids))) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                  "constraint_stop: a constrained request must stop on the grammar's stop token");
  }
  const size_t from = req.constraint_from < 0 ? req.ids.size() : static_cast<size_t>(req.constraint_from);
  if (from > req.ids.size()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "constraint_from: the output start is past the prompt");
  }
  for (size_t i = from; i < req.ids.size(); ++i) {
    if (!grammar->Accept(req.ids[i])) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "constraint_replay: the output so far breaks the constraint");
    }
  }
  if (grammar->Terminated()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "constraint_replay: the output so far is complete");
  }
  return grammar;
}

struct Dsv41Sampler {
  sampling::Options base;
  sampling::PhaseState state;
  sampling::PenaltyHistory history;

  Dsv41Sampler() = default;
  Dsv41Sampler(const OpenRequest& req, const sampling::Options& options, int vocab)
      : base(options), state(req.phases.InitialState()),
        history(sampling::RequestPenalties(req.ids, base, req.phases, vocab)) {}

  sampling::Phase Phase() const noexcept { return state.phase; }

  int Draw(const OpenRequest& req, std::span<float> logits, uint64_t emitted,
           crucible::Constraint* grammar = nullptr, std::vector<crucible::TokenLogprob>* out_logprobs = nullptr) const {
    // Score raw model logits BEFORE applying penalties, matching batch_session.h.
    if (out_logprobs && req.top_logprobs > 0 && emitted == 0) {
      *out_logprobs = crucible::TopLogprobs(logits, req.top_logprobs);
    }
    const auto& opt = req.phases.Active(base, state.phase);
    if (!grammar) {
      if (opt.Penalized()) history.Apply(logits, opt);
      if (opt.temperature > 0 && !opt.top_k && opt.top_p < 1 && crucible::HeadScreenFromEnv())
        return sampling::KeyedDraw(logits, opt, req.ids.size() + emitted, {});
      return sampling::FromLogits(logits, opt).KeyedSample(opt.seed, req.ids.size() + emitted);
    }
    if (opt.Penalized()) {
      return crucible::ChoosePenalized(*grammar, logits, opt, history, req.ids.size() + emitted);
    }
    if (opt.temperature > 0) {
      return crucible::ChooseKeyed(*grammar, logits, opt, opt.seed, req.ids.size() + emitted);
    }
    const int greedy = GreedyHostToken(logits);
    return crucible::ChooseGreedy(*grammar, greedy, [&]() {
      return std::vector<float>(logits.begin(), logits.end());
    });
  }

  void Commit(const sampling::Phases& phases, int token) {
    if (history.Active()) history.Add(token);
    state = phases.Step(state, token);
  }
};

// ---------------------------------------------------------------------------
// Shared prefix-cache policy, eligibility, charge, and capture helpers
// (used identically by DeepseekV41HostSession and DeepseekV41GpuSession)
// ---------------------------------------------------------------------------

struct Dsv41CacheEntry {
  std::vector<int> hist;
  std::vector<int> cache_key;
  std::vector<crucible::deepseekv41::Dsv41CachedImageMeta> images;
  crucible::ConversationResume resume;
  crucible::deepseekv41::Dsv41PrefixSnapshot snap;
};

using Dsv41ConversationCache = crucible::BatchConversationCache<Dsv41CacheEntry>;

// Deterministic 64-bit content digest of an Engram token map (0 when empty/unset).
// Distinct maps across restarts produce distinct digests so persisted --state-dir spill keys never collide.
inline uint64_t HashDsv41EngramTokenMap(std::span<const int> token_map) {
  if (token_map.empty()) return 0u;
  static constexpr char kTag[] = "crucible-dsv41-engram-map-digest-v1";
  crucible::Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  const uint64_t count = static_cast<uint64_t>(token_map.size());
  sha.Update(reinterpret_cast<const uint8_t*>(&count), sizeof(count));
  for (int cid : token_map) {
    const int32_t v = static_cast<int32_t>(cid);
    sha.Update(reinterpret_cast<const uint8_t*>(&v), sizeof(v));
  }
  const auto digest = sha.Digest();
  uint64_t h = 0;
  std::memcpy(&h, digest.data(), sizeof(h));
  // Reserve 0 exclusively for "no custom token map set".
  return h == 0 ? 1u : h;
}

// The key of the --state-dir folder: spilled pages are valid only for the same checkpoint, geometry, DSpark layout and
// tokenizer. The Engram rows, and so every KV row above them, depend on the token map that the server builds from
// tokenizer.json. The map itself is not known yet when the session opens the folder, so the key holds the file's hash.
// The map also enters the policy tenant of each page (Dsv41PolicyTenant).
inline std::string Dsv41SpillIdentity(const std::string& checkpoint, int layers, bool dspark,
                                      std::string_view draft_overlay_sha256 = {}) {
  const std::string tokenizer = Dsv41FindTokenizerJson(checkpoint);
  std::string sha = "none";
  if (!tokenizer.empty()) {
    static constexpr size_t kMaxTokenizerBytes = size_t{64} << 20;
    const auto text = st::ReadRegularFileBounded(tokenizer, kMaxTokenizerBytes);
    if (!text) throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41: --state-dir needs a readable tokenizer.json");
    crucible::Sha256 hash;
    if (!text->empty()) hash.Update(reinterpret_cast<const uint8_t*>(text->data()), text->size());
    sha = hash.HexDigest();
  }
  std::string key = "deepseekv41-kv-v3|ckpt=" + checkpoint + "|layers=" + std::to_string(layers) + "|mtp=" +
                    (dspark ? "1" : "0") + "|tokenizer_sha256=" + sha;
  if (dspark && !draft_overlay_sha256.empty()) key += "|draft_overlay_sha256=" + std::string(draft_overlay_sha256);
  return key;
}

// Refuses a request on a checkpoint with Engram layers before the server installs the token map: the forward would
// throw and poison the session.
inline void CheckDsv41EngramReady(const crucible::deepseekv41::EngramHashState& hash) {
  if (hash.Ready()) return;
  throw Failure(CRUCIBLE_E_CONFIG,
                "deepseekv41 open: no Engram token map is installed; the checkpoint needs a tokenizer.json");
}

inline crucible::StateTenant Dsv41PolicyTenant(const crucible::StateTenant& tenant,
                                               const crucible::sampling::Phases& phases, uint64_t engram_map_gen,
                                               std::string_view draft_overlay_sha256 = {}) {
  crucible::StateTenant out = crucible::PhaseTenant(tenant, phases);
  const auto fold = [&](std::string_view tag) {
    crucible::Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(tag.data()), tag.size());
    sha.Update(out.data(), out.size());
    out = sha.Digest();
  };
  if (engram_map_gen != 0) fold("dsv41-engram-map-v1:" + std::to_string(engram_map_gen));
  if (!draft_overlay_sha256.empty()) fold("dsv41-draft-overlay-v1:" + std::string(draft_overlay_sha256));
  return out;
}

inline crucible::ConversationPolicy Dsv41ConversationPolicy(const OpenRequest& req, bool exact_mode,
                                                            uint64_t engram_map_gen,
                                                            std::string_view draft_overlay_sha256 = {}) {
  crucible::ConversationPolicy p{}; p.prefill_rows = 1; p.dense = exact_mode;
  p.tenant = Dsv41PolicyTenant(req.tenant, req.phases, engram_map_gen, draft_overlay_sha256);
  return p;
}

inline bool Dsv41SnapshotEligible(const crucible::deepseekv41::DeepseekV41Config& cfg, size_t snap_len,
                                  bool snap_exact, bool snap_dec_valid, bool snap_mtp_valid, size_t prompt_len,
                                  bool req_exact, bool needs_mtp) noexcept {
  if (snap_len == 0 || snap_len >= prompt_len) return false;
  if (snap_exact != req_exact) return false;
  const size_t suffix = prompt_len - snap_len;
  if (!snap_dec_valid) {
    if (req_exact || suffix < static_cast<size_t>(crucible::deepseekv41::Dsv41PrefillPlan::kTail)) return false;
  }
  if (needs_mtp && !snap_mtp_valid) {
    if (suffix < static_cast<size_t>(std::max(1, cfg.geom.sliding_window))) return false;
  }
  return true;
}

struct Dsv41WindowContinuity {
  int decoder_rows = 0;
  int mtp_rows = 0;
  bool dec_valid = false;
  bool mtp_valid = false;
};

// Advance contiguous decoder/MTP sliding-window counts for one prefill sub-chunk [sub_off, sub_off + sub_n).
// Resets both counters when fast-prefill starts a fresh decoder window (skip > 0 or plan.begin == sub_off > 0).
inline Dsv41WindowContinuity Dsv41AdvanceWindowContinuity(const crucible::deepseekv41::Dsv41PrefillPlan& plan,
                                                          int sub_off, int sub_n, int W, int prev_dec_rows,
                                                          int prev_mtp_rows, bool state_dec_valid, bool use_dspark,
                                                          bool need_dspark_kv, int mtp_pos) noexcept {
  const int skip = plan.Skip(sub_off, sub_n);
  const int dec_n = sub_n - skip;
  const bool reset_window = (skip > 0) || (plan.begin > 0 && plan.begin == sub_off);
  const int pos = sub_off + sub_n;
  Dsv41WindowContinuity out;
  if (dec_n == 0) {
    out.decoder_rows = 0;
  } else if (!reset_window) {
    out.decoder_rows = std::min(W, prev_dec_rows + dec_n);
  } else {
    out.decoder_rows = std::min(W, dec_n);
  }
  if (need_dspark_kv && dec_n > 0) {
    out.mtp_rows = (!reset_window) ? std::min(W, prev_mtp_rows + dec_n) : std::min(W, dec_n);
  } else {
    out.mtp_rows = 0;
  }
  out.dec_valid = state_dec_valid && (out.decoder_rows >= std::min(pos, W));
  out.mtp_valid = out.dec_valid && use_dspark && (out.mtp_rows >= std::min(pos, W)) && (pos == 0 || mtp_pos == pos);
  return out;
}

inline size_t Dsv41CacheEntryCharge(size_t snapshot_bytes, size_t token_count, size_t image_count = 0) {
  using crucible::deepseekv41::CheckedAdd;
  using crucible::deepseekv41::CheckedMul;
  const uint64_t key_bytes =
      CheckedMul(3u, CheckedMul(static_cast<uint64_t>(token_count), sizeof(int), "dsv41_key_tok"), "dsv41_key_triple");
  const uint64_t img_bytes = CheckedMul(
      static_cast<uint64_t>(image_count),
      static_cast<uint64_t>(sizeof(crucible::deepseekv41::Dsv41CachedImageMeta)) + 64u, "dsv41_img_meta");
  const uint64_t meta = CheckedAdd(static_cast<uint64_t>(sizeof(Dsv41CacheEntry)) + crucible::kConversationPolicyBytes,
                                   img_bytes, "dsv41_meta_img");
  const uint64_t total = CheckedAdd(static_cast<uint64_t>(snapshot_bytes),
                                    CheckedAdd(key_bytes, meta, "dsv41_entry_meta"), "dsv41_entry_charge");
  if (total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error("deepseekv41 cache: entry charge exceeds size_t");
  }
  return static_cast<size_t>(total);
}

// The unified paged KV pool is on by default for DeepSeek-V4.1 GPU sessions (4096 pages = 222.50 MiB per
// segment, starting at 2 segments = 445.00 MiB). Only the internal C++ test toggle sc.kv_pool_enabled = false
// (with no explicit pool flags) selects flat fixed slots for bit-exact parity tests.
inline bool UseDsv41UnifiedKv(const SessionConfig& sc) noexcept {
  return sc.kv_pool_enabled || sc.kv_pages_per_segment > 0 || sc.kv_pool_pages > 0 ||
         sc.kv_min_segments > 0 || sc.kv_max_segments > 0;
}

// Pool shape for a paged session, with the same sizing rules as the GLM-5.3 Flash pool: an explicit
// kv_pool_pages alone is one fixed segment; otherwise the maximum segment count fits the host UMA and GPU
// GTT+VRAM headroom above the reserve, fixed per-slot state, rollback buffers, and optional expert arena.
// host_avail_bytes and gpu_counters are read once at session creation, never on decode.
inline Dsv41PagedKvOptions PlanDsv41PagedKvOptions(
    const SessionConfig& sc, const crucible::deepseekv41::Dsv41PagedKvGeometry& geom, int slots, bool mtp_enabled,
    crucible::deepseekv41::KvPrecisionTier tier, uint64_t host_avail_bytes, std::string spill_identity = {},
    std::optional<crucible::nemochonk::GpuMemCounters> gpu_counters = std::nullopt,
    uint64_t expert_arena_bytes = 0) {
  namespace dsv = crucible::deepseekv41;
  if (sc.kv_pool_pages > 0 && sc.kv_pages_per_segment > 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                  "deepseekv41: cannot specify both --kv-pool-pages and --kv-pages-per-segment");
  }
  if (sc.kv_pool_pages > 0 && (sc.kv_min_segments > 0 || sc.kv_max_segments > 0)) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                  "deepseekv41: --kv-min-segments/--kv-max-segments cannot be combined with --kv-pool-pages");
  }
  if (sc.kv_min_segments > 0 && sc.kv_max_segments > 0 && sc.kv_min_segments > sc.kv_max_segments) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                  "deepseekv41: --kv-min-segments cannot exceed --kv-max-segments");
  }
  const bool pool_pages_only = sc.kv_pool_pages > 0 && sc.kv_pages_per_segment == 0;
  uint32_t pps = dsv::kDsv41KvDefaultPagesPerSegment;
  if (sc.kv_pages_per_segment > 0) pps = sc.kv_pages_per_segment;
  else if (sc.kv_pool_pages > 0) pps = sc.kv_pool_pages;
  // Segment page IDs use bitshift addressing, so a segment holds a power-of-two page count.
  pps = std::bit_floor(std::clamp<uint32_t>(pps, 1u, dsv::kDsv41KvMaxPagesPerSeg));

  const uint64_t seg_bytes = std::max<uint64_t>(1u, geom.SegmentAllocBytes(pps));
  const uint64_t reserve_bytes = uint64_t(std::max(1024, sc.host_reserve_mib)) << 20;
  const uint64_t cache_budget_bytes = sc.cache_mib > 0 ? (uint64_t(sc.cache_mib) << 20) : 0u;
  const uint64_t n_slots = uint64_t(std::max(1, slots));
  const uint64_t fixed =
      n_slots * (uint64_t(geom.fixed_slot_bytes) + uint64_t(geom.rollback_bytes) + geom.page_payload_bytes) +
      geom.page_payload_bytes;
  // When DRM counters are present, gtt_used + vram_used (and bare-metal MemAvailable) already reflect any
  // hipMalloc'd expert arena, so deduct expert_arena_bytes from host_avail_bytes only when DRM counters are absent.
  const uint64_t host_fixed = (gpu_counters.has_value() ? fixed : (fixed + expert_arena_bytes)) + cache_budget_bytes;
  const uint64_t host_headroom =
      (host_avail_bytes > reserve_bytes && host_avail_bytes - reserve_bytes > host_fixed)
          ? (host_avail_bytes - reserve_bytes - host_fixed) : 0u;
  uint64_t headroom = host_headroom;
  if (gpu_counters.has_value()) {
    const uint64_t gpu_cap = gpu_counters->gtt_total + gpu_counters->vram_total;
    const uint64_t gpu_used = gpu_counters->gtt_used + gpu_counters->vram_used;
    const uint64_t gpu_avail = gpu_cap > gpu_used ? (gpu_cap - gpu_used) : 0u;
    const uint64_t gpu_headroom = gpu_avail > reserve_bytes + fixed ? gpu_avail - reserve_bytes - fixed : 0u;
    headroom = std::min(headroom, gpu_headroom);
  }
  const uint32_t fit_segs = uint32_t(std::min<uint64_t>(dsv::kDsv41KvMaxSegments, headroom / seg_bytes));
  if (sc.kv_min_segments > 0 && sc.kv_min_segments > fit_segs)
    throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41: --kv-min-segments exceeds available UMA/GTT headroom");
  if (!pool_pages_only && fit_segs == 0)
    throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41: insufficient UMA/GTT headroom for one KV segment");

  uint32_t max_segs = 1u;
  if (sc.kv_max_segments > 0) max_segs = std::clamp<uint32_t>(sc.kv_max_segments, 1u, dsv::kDsv41KvMaxSegments);
  else if (!pool_pages_only) max_segs = std::max<uint32_t>(1u, fit_segs);
  uint32_t min_segs = 1u;
  if (sc.kv_min_segments > 0) min_segs = std::clamp<uint32_t>(sc.kv_min_segments, 1u, max_segs);
  else if (!pool_pages_only) min_segs = std::min<uint32_t>(dsv::kDsv41KvDefaultMinSegments, std::min<uint32_t>(max_segs, fit_segs));

  Dsv41PagedKvOptions o;
  o.pages_per_segment = pps;
  o.min_segments = min_segs;
  o.initial_segments = min_segs;
  o.max_segments = max_segs;
  o.max_slots = uint32_t(n_slots);
  o.reserve_bytes = reserve_bytes;
  o.cache_budget_bytes = size_t(cache_budget_bytes);
  o.idle_shrink_seconds = sc.kv_idle_shrink_seconds;
  o.cold_max_idle_seconds = sc.kv_cold_max_idle_seconds;
  o.mtp_enabled = mtp_enabled;
  o.tier = tier;
  o.state_dir = sc.state_dir;
  o.state_disk_gib = sc.state_disk_gib;
  o.state_disk_write_gib_per_day = sc.state_disk_write_gib_per_day;
  o.state_disk_max_temp_c = sc.state_disk_max_temp_c;
  o.state_disk_write_delay_ms = sc.state_disk_write_delay_ms;
  o.spill_identity = std::move(spill_identity);
  return o;
}

inline std::unique_ptr<Dsv41ConversationCache> MakeDsv41HostCache(const SessionConfig& sc) {
  const size_t budget = sc.cache_mib > 0 ? (static_cast<size_t>(sc.cache_mib) << 20) : 0u;
  const uint64_t reserve = static_cast<uint64_t>(std::max(0, sc.host_reserve_mib)) << 20;
  return std::make_unique<Dsv41ConversationCache>(
      budget, nullptr, static_cast<size_t>(std::max(1, sc.slots)), reserve, sc.cache_probation,
      60.0 * static_cast<double>(sc.cache_idle_minutes));
}

struct Dsv41CapturePoint {
  size_t pos = 0;
  crucible::CacheRetention retention = crucible::CacheRetention::Session;
  bool speculative = false;
};

inline std::vector<Dsv41CapturePoint> Dsv41ChunkCapturePoints(
    size_t off, size_t end, size_t prompt_len, int shared_prefix, int cache_prefix,
    std::span<const int> cache_breakpoints = {}, int periodic_interval = 0,
    std::span<const ImageSpanDesc> images = {}, bool exact_mode = false,
    std::string_view cache_control = "auto") {
  std::vector<Dsv41CapturePoint> pts;
  if (cache_control == "bypass") return pts;
  const size_t shared_cut =
      (shared_prefix > 0 && static_cast<size_t>(shared_prefix) < prompt_len) ? static_cast<size_t>(shared_prefix) : 0u;
  const size_t prefix_cut =
      (cache_prefix > 0 && static_cast<size_t>(cache_prefix) < prompt_len) ? static_cast<size_t>(cache_prefix) : 0u;
  if (shared_cut > off && shared_cut <= end) {
    pts.push_back({shared_cut, crucible::CacheRetention::Shared, false});
  }
  if (prefix_cut > off && prefix_cut <= end && prefix_cut != shared_cut) {
    pts.push_back({prefix_cut, crucible::CacheRetention::Session, false});
  }
  // Exact prefill computes every decoder row. Only automatic periodic splits remain disabled.
  if (exact_mode) periodic_interval = 0;
  if (!cache_breakpoints.empty() || periodic_interval > 0) {
    PrefillCheckpointPlan plan;
    plan.range_start = off;
    plan.range_end = end;
    plan.prompt_len = prompt_len;
    plan.shared_prefix_tokens = 0;
    plan.cache_breakpoints = cache_breakpoints;
    plan.periodic_interval = periodic_interval;
    plan.images = images;
    plan.min_tail_rows = 0;
    plan.cache_control = cache_control;
    plan.allow_range_end = true;
    for (const size_t cut : CollectPrefillCheckpoints(plan)) {
      const bool exists =
          std::any_of(pts.begin(), pts.end(), [&](const Dsv41CapturePoint& p) { return p.pos == cut; });
      if (!exists) pts.push_back({cut, crucible::CacheRetention::Session, false});
    }
  }
  std::sort(pts.begin(), pts.end(), [](const Dsv41CapturePoint& a, const Dsv41CapturePoint& b) { return a.pos < b.pos; });
  if (end == prompt_len && prompt_len > off) {
    pts.push_back({prompt_len, crucible::CacheRetention::Session, prefix_cut > 0});
  }
  return pts;
}

template <class StateView>
inline void Dsv41CaptureFrontier(
    Dsv41ConversationCache& cache, const StateView& view, std::span<const int> full_ids,
    const crucible::ConversationPolicy& policy, const Dsv41CapturePoint& point, bool dec_valid, bool mtp_valid,
    bool exact_mode, double& capture_s, std::span<const int> full_cache_key = std::span<const int>(),
    std::span<const crucible::deepseekv41::Dsv41ImageInput> dsv_images =
        std::span<const crucible::deepseekv41::Dsv41ImageInput>(),
    const crucible::deepseekv41::DeepseekV41VisionGeometry* vg = nullptr) {
  if (cache.Budget() == 0 || point.pos == 0 || point.pos > full_ids.size()) return;
  if (static_cast<size_t>(view.Pos()) != point.pos) return;
  if (full_cache_key.empty()) full_cache_key = full_ids;
  if (full_cache_key.size() != full_ids.size()) return;
  const double t0 = SteadyNowSeconds();
  auto img_meta = (vg != nullptr && !dsv_images.empty())
                      ? crucible::deepseekv41::ExtractDsv41CachedImageMeta(dsv_images, *vg, point.pos)
                      : std::vector<crucible::deepseekv41::Dsv41CachedImageMeta>{};
  const size_t snap_bytes = crucible::deepseekv41::Dsv41PrefixSnapshot::EstimateBytes(view, dec_valid, mtp_valid);
  const size_t charge = Dsv41CacheEntryCharge(snap_bytes, point.pos, img_meta.size());
  const uint64_t avail = crucible::AvailableHostMemory().value_or(0);
  const auto prefix = full_ids.first(point.pos);
  const auto key_prefix = full_cache_key.first(point.pos);
  const crucible::CacheFrontier frontier{point.pos, point.retention, point.speculative};
  cache.Capture(
      full_cache_key, policy, frontier, charge, avail,
      [&] {
        auto snap = crucible::deepseekv41::Dsv41PrefixSnapshot::Capture(view, dec_valid, mtp_valid, exact_mode);
        auto resume = crucible::BatchFrontierResume(point.pos, 0);
        if (snap.mtp_window_valid) {
          resume.have_carry = true;
          resume.mpos = static_cast<int>(point.pos) - 1;
        }
        return std::make_shared<Dsv41CacheEntry>(Dsv41CacheEntry{{prefix.begin(), prefix.end()},
                                                                 {key_prefix.begin(), key_prefix.end()},
                                                                 std::move(img_meta),
                                                                 std::move(resume),
                                                                 std::move(snap)});
      },
      full_ids);
  capture_s += std::max(0.0, SteadyNowSeconds() - t0);
}

template <class StateView>
inline void Dsv41CaptureTail(
    Dsv41ConversationCache& cache, const StateView& view, std::span<const int> hist,
    const crucible::ConversationPolicy& policy, bool dec_valid, bool mtp_valid, bool exact_mode, bool trusted,
    size_t prompt_tokens, double& capture_s, std::span<const int> cache_key = std::span<const int>(),
    std::span<const crucible::deepseekv41::Dsv41ImageInput> dsv_images =
        std::span<const crucible::deepseekv41::Dsv41ImageInput>(),
    const crucible::deepseekv41::DeepseekV41VisionGeometry* vg = nullptr) {
  if (cache.Budget() == 0 || hist.empty()) return;
  if (static_cast<size_t>(view.Pos()) != hist.size()) return;
  if (cache_key.empty()) cache_key = hist;
  if (cache_key.size() != hist.size()) return;
  const double t0 = SteadyNowSeconds();
  auto img_meta = (vg != nullptr && !dsv_images.empty())
                      ? crucible::deepseekv41::ExtractDsv41CachedImageMeta(dsv_images, *vg, hist.size())
                      : std::vector<crucible::deepseekv41::Dsv41CachedImageMeta>{};
  const size_t snap_bytes = crucible::deepseekv41::Dsv41PrefixSnapshot::EstimateBytes(view, dec_valid, mtp_valid);
  const size_t charge = Dsv41CacheEntryCharge(snap_bytes, hist.size(), img_meta.size());
  const uint64_t avail = crucible::AvailableHostMemory().value_or(0);
  cache.CaptureTail(
      cache_key, policy, charge, avail,
      [&] {
        auto snap = crucible::deepseekv41::Dsv41PrefixSnapshot::Capture(view, dec_valid, mtp_valid, exact_mode);
        crucible::ConversationResume resume;
        resume.length = hist.size();
        resume.prompt_only = false;
        resume.replay = 0;
        if (snap.mtp_window_valid) {
          resume.have_carry = true;
          resume.mpos = static_cast<int>(hist.size()) - 1;
        }
        return std::make_shared<Dsv41CacheEntry>(Dsv41CacheEntry{{hist.begin(), hist.end()},
                                                                 {cache_key.begin(), cache_key.end()},
                                                                 std::move(img_meta),
                                                                 std::move(resume),
                                                                 std::move(snap)});
      },
      trusted, /*guarded=*/false, /*resident=*/false, hist, {}, prompt_tokens);
  capture_s += std::max(0.0, SteadyNowSeconds() - t0);
}

// The batch protocol needs the cursor even when the last token releases the slot.
// Keep this detail out of the cross-family C ABI.
class DeepseekV41Session : public SessionBackend {
 public:
  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) final {
    size_t cursor = 0;
    return PrefillChunk(id, cursor);
  }
  virtual Events OpenWithImages(uint64_t id, const OpenRequest& request,
                                std::vector<crucible::deepseekv41::Dsv41ImageInput> images) = 0;
  virtual Events PrefillChunk(uint64_t id, size_t& cursor) = 0;
  virtual void SetEngramTokenMap(std::vector<int> token_map) = 0;
  virtual bool HasVisionLoaded() const noexcept { return false; }
  virtual uint64_t VisionImagesEncoded() const noexcept { return 0; }
  // True when the session keeps its compressed and indexer rows in the unified paged KV pool.
  virtual bool UsesUnifiedKv() const noexcept { return false; }
  // Test hook: receives every logits row that the session samples a committed token from, in order.
  using LogitsTap = std::function<void(uint64_t request_id, std::span<const float> logits)>;
  void SetLogitsTapForTest(LogitsTap tap) { logits_tap_ = std::move(tap); }
  // Test hook: synthetic models have an untrained confidence head, so their tests choose the limit.
  void SetDraftConfidenceForTest(float limit) { draft_confidence_ = limit; }

 protected:
  void TapLogits(uint64_t request_id, std::span<const float> logits) const {
    if (logits_tap_) logits_tap_(request_id, logits);
  }
  LogitsTap logits_tap_;
  float draft_confidence_ = crucible::deepseekv41::kDsv41DraftConfidence;

  // Verify commits each target token through the first mismatch. Drafts and discarded rows never change the phase.
  template <class Slot>
  static Event CommitTarget(Slot& sl, int token) {
    sl.last_token = token;
    ++sl.emitted;
    sl.sampler.Commit(sl.req.phases, token);
    Event event;
    event.kind = CRUCIBLE_EVENT_TOKEN;
    event.request_id = sl.request_id;
    event.slot_generation = sl.generation;
    event.token = token;
    return event;
  }
};

class DeepseekV41HostSession final : public DeepseekV41Session {
 public:
  struct Slot {
    bool active = false;
    uint64_t request_id = 0;
    uint64_t generation = 0;
    uint64_t last_used_tick = 0;
    int capacity = 0;
    OpenRequest req;
    crucible::ConversationPolicy policy;
    bool exact_mode = false;
    size_t prefill_cursor = 0;
    size_t cached_tokens = 0;
    int decoder_contiguous_rows = 0;
    int mtp_contiguous_rows = 0;
    int last_token = -1;
    uint64_t emitted = 0;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    double restore_s = 0.0;
    double capture_s = 0.0;
    bool has_draft = false;
    int64_t draft_proposed = 0;
    int64_t draft_accepted = 0;
    int64_t draft_steps = 0;
    std::vector<int> history;
    std::vector<int> cache_key;
    std::vector<int> full_cache_key;
    std::vector<crucible::deepseekv41::Dsv41ImageInput> images;
    std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images;
    std::vector<crucible::deepseekv41::Dsv41EncodedImageSpan> encoded_spans;
    std::vector<uint8_t> encoded_image_flags;  // 0=unencoded, 1=encoded, 2=consumed+freed
    bool resident_valid = false;
    std::vector<int> resident_history;
    std::vector<int> resident_cache_key;
    std::vector<crucible::deepseekv41::Dsv41CachedImageMeta> resident_images;
    crucible::ConversationPolicy resident_policy;
    bool resident_exact = false;
    bool resident_decoder_valid = false;
    bool resident_mtp_valid = false;
    crucible::deepseekv41::DeepseekV41CpuState cpu_state;
    crucible::deepseekv41::DeepseekV41DsparkCpuState dspark_state;
    std::vector<float> pending_logits;
    Dsv41Sampler sampler;
    std::shared_ptr<crucible::Constraint> grammar;
  };

  DeepseekV41HostSession(const crucible::deepseekv41::DeepseekV41Config& cfg,
                         std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model,
                         std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark, int default_ctx,
                         const SessionConfig& sc, int prefill_rows,
                         std::shared_ptr<Dsv41ConstraintBundle> constraints = nullptr)
      : cfg_(cfg),
        model_(std::move(model)),
        dspark_(std::move(dspark)),
        constraints_(std::move(constraints)),
        session_cfg_(sc),
        prefill_rows_(std::max(1, prefill_rows)),
        slot_resume_(sc.slot_resume),
        cache_(MakeDsv41HostCache(sc)) {
    if (sc.slots <= 0 || sc.slots > kDsv41MaxServeStreams) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: invalid slot count");
    }
    if (!sc.slot_contexts.empty() && static_cast<int>(sc.slot_contexts.size()) != sc.slots) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: slot_contexts size must match slots");
    }
    info_.slots = sc.slots;
    info_.context = default_ctx;
    info_.pass_rows = 1;
    slots_.resize(static_cast<size_t>(sc.slots));
    for (int i = 0; i < sc.slots; ++i) {
      const int cap = sc.slot_contexts.empty() ? default_ctx : sc.slot_contexts[static_cast<size_t>(i)];
      if (cap <= 0 || cap > default_ctx || cap > cfg_.geom.max_position_embeddings) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: slot capacity out of range");
      }
      slots_[static_cast<size_t>(i)].capacity = cap;
      if (model_) slots_[static_cast<size_t>(i)].cpu_state = model_->CreateState();
      if (dspark_) slots_[static_cast<size_t>(i)].dspark_state = dspark_->CreateState();
    }
  }

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return false; }
  bool HasVisionLoaded() const noexcept override { return model_ != nullptr && model_->Weights().vision.loaded; }
  uint64_t VisionImagesEncoded() const noexcept override { return vision_images_encoded_; }
  const std::vector<float>& LastCompletedLogits() const noexcept { return last_completed_logits_; }

  void SetEngramTokenMap(std::vector<int> token_map) override {
    if (token_map.size() != static_cast<size_t>(cfg_.geom.vocab_size)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "deepseekv41 set_engram_token_map: map length must equal vocab_size");
    }
    const int cvocab = cfg_.geom.engram_compressed_vocab_size;
    for (int cid : token_map) {
      if (cid < 0 || cid >= cvocab) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 set_engram_token_map: compressed token id out of range");
      }
    }
    for (const Slot& sl : slots_) {
      if (sl.active) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "deepseekv41 set_engram_token_map: cannot update while requests are active");
      }
    }
    engram_token_map_ = std::move(token_map);
    engram_map_gen_ = HashDsv41EngramTokenMap(engram_token_map_);
    cache_ = MakeDsv41HostCache(session_cfg_);
    for (Slot& sl : slots_) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      if (model_) sl.cpu_state.engram_hash.Init(cfg_, engram_token_map_);
    }
  }

  Events Open(uint64_t id, const OpenRequest& request) override { return OpenWithImages(id, request, {}); }

  Events OpenWithImages(uint64_t id, const OpenRequest& request,
                        std::vector<crucible::deepseekv41::Dsv41ImageInput> images) override {
    if (request.ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: empty prompt ids");
    }
    if (request.max_tokens <= 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: max_tokens must be positive");
    }
    if (request.spec < 0 || request.spec > 16) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: spec must be in [0, 16]");
    }
    if (request.slot_context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: negative slot_context");
    }
    for (int tok : request.ids) {
      if (tok < 0 || tok >= cfg_.geom.vocab_size) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: prompt token id out of vocab range");
      }
    }
    for (int sid : request.stop_ids) {
      if (sid < 0 || sid >= cfg_.geom.vocab_size) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: stop_id out of vocab range");
      }
    }
    const auto opt = ValidateSampling(request, cfg_.geom.vocab_size, cfg_.geom.MaxRouteK());
    if (!images.empty()) {
      if (!HasVisionLoaded()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                      "this engine runs without the vision tower; start serve with --vision 1");
      }
      try {
        crucible::deepseekv41::CheckDsv41Images(images, request.ids, cfg_);
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }
    auto grammar = OpenDsv41Constraint(request, cfg_, constraints_);
    for (const Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 open: duplicate active request_id");
      }
    }
    const uint64_t prompt_len = static_cast<uint64_t>(request.ids.size());
    const uint64_t max_tok = static_cast<uint64_t>(request.max_tokens);
    const uint64_t extra_kv = max_tok > 0 ? (max_tok - 1u) : 0u;
    const uint64_t need_ctx = (extra_kv > std::numeric_limits<uint64_t>::max() - prompt_len)
                                  ? std::numeric_limits<uint64_t>::max()
                                  : (prompt_len + extra_kv);

    if (model_ && !slots_.empty()) CheckDsv41EngramReady(slots_.front().cpu_state.engram_hash);
    const bool exact_mode = crucible::NumericsExact();
    const bool needs_mtp = (dspark_ != nullptr && request.spec > 0);
    const auto policy = Dsv41ConversationPolicy(request, exact_mode, engram_map_gen_, dspark_ ? dspark_->Weights().draft_overlay_sha256 : std::string_view{});
    const bool reuse = (model_ != nullptr && cache_ && cache_->Budget() > 0 && request.cache_control == "auto" &&
                        request.ids.size() > 1);
    std::vector<int> req_cache_key = crucible::deepseekv41::BuildDsv41CacheKey(request.ids, images, cfg_.vision);

    Slot* in_slot_hit = nullptr;
    size_t in_slot_len = 0;
    Slot* fallback = nullptr;
    for (Slot& sl : slots_) {
      const uint64_t cap = static_cast<uint64_t>(sl.capacity);
      if (sl.active || (request.slot_context != 0 && sl.capacity != request.slot_context) || cap < need_ctx) continue;
      if (reuse && slot_resume_ && sl.resident_valid && sl.resident_policy == policy &&
          sl.resident_exact == exact_mode && sl.resident_cache_key.size() == sl.resident_history.size() &&
          sl.resident_cache_key.size() < req_cache_key.size() && sl.resident_cache_key.size() > in_slot_len &&
          Dsv41SnapshotEligible(cfg_, sl.resident_history.size(), sl.resident_exact, sl.resident_decoder_valid,
                                sl.resident_mtp_valid, request.ids.size(), exact_mode, needs_mtp) &&
          std::equal(sl.resident_cache_key.begin(), sl.resident_cache_key.end(), req_cache_key.begin()) &&
          crucible::deepseekv41::Dsv41ImagesPrefixMatch(sl.resident_images, images, cfg_.vision,
                                                        sl.resident_history.size())) {
        in_slot_hit = &sl;
        in_slot_len = sl.resident_history.size();
      }
      if (!fallback || sl.capacity < fallback->capacity ||
          (sl.capacity == fallback->capacity &&
           ((!sl.resident_valid && fallback->resident_valid) ||
            (sl.resident_valid == fallback->resident_valid && sl.last_used_tick < fallback->last_used_tick)))) {
        fallback = &sl;
      }
    }
    if (!in_slot_hit && !fallback) {
      throw Failure(CRUCIBLE_E_REFUSED, "deepseekv41 open: no free slot with sufficient capacity");
    }

    // Only consult (and update LRU/probation in) the host cache when a free slot exists and a host snapshot can
    // strictly beat any in-slot resident hit.
    std::shared_ptr<const Dsv41ConversationCache::Entry> host_hit;
    if (reuse) {
      host_hit = cache_->FindMatching(req_cache_key, policy, req_cache_key.size() - 1, [&](const auto& entry) {
        const auto& snap = entry.snapshot->snap;
        return entry.snapshot->hist.size() > in_slot_len &&
               Dsv41SnapshotEligible(cfg_, entry.snapshot->hist.size(), snap.exact_mode, snap.decoder_window_valid,
                                     snap.mtp_window_valid, request.ids.size(), exact_mode, needs_mtp) &&
               crucible::deepseekv41::Dsv41ImagesPrefixMatch(entry.snapshot->images, images, cfg_.vision,
                                                             entry.snapshot->hist.size());
      });
    }
    const bool use_host_hit = (host_hit != nullptr);
    const size_t planned_restored = use_host_hit ? host_hit->snapshot->hist.size() : (in_slot_hit ? in_slot_len : 0u);
    std::vector<crucible::deepseekv41::Dsv41StagedImage> staged_images(images.size());
    if (!images.empty()) {
      const auto need_encode = crucible::deepseekv41::Dsv41ImagesToEncode(images, cfg_.vision, planned_restored);
      try {
        size_t staged_bytes = 0;
        for (size_t idx : need_encode) {
          const size_t nbytes = images[idx].Bytes();
          const bool keep_rgb = (staged_bytes + nbytes <= crucible::deepseekv41::kDsv41StagedRgbBudgetBytes);
          staged_images[idx] = crucible::deepseekv41::VerifyAndStageDsv41Image(images[idx], keep_rgb);
          if (keep_rgb) staged_bytes += nbytes;
        }
      } catch (const std::exception& e) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what());
      }
    }
    Slot* chosen = use_host_hit ? (fallback ? fallback : in_slot_hit) : (in_slot_hit ? in_slot_hit : fallback);

    Dsv41Sampler sampler(request, opt, cfg_.geom.vocab_size);
    const int W = std::max(1, cfg_.geom.sliding_window);
    size_t restored_tokens = 0;
    double restore_s = 0.0;
    int dec_rows = 0;
    int mtp_rows = 0;
    std::vector<int> restored_hist;
    std::vector<int> restored_cache_key;
    if (!use_host_hit && in_slot_hit) {
      restored_tokens = in_slot_len;
      restored_hist = chosen->resident_history;
      restored_cache_key = chosen->resident_cache_key;
      dec_rows = chosen->resident_decoder_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
      mtp_rows = chosen->resident_mtp_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
      if (cache_) cache_->Touch(restored_cache_key, policy);
    } else if (use_host_hit && model_) {
      const double t0 = SteadyNowSeconds();
      crucible::deepseekv41::Dsv41CpuStateView view(cfg_, chosen->cpu_state, dspark_ ? &chosen->dspark_state : nullptr);
      host_hit->snapshot->snap.Restore(view);
      restore_s = std::max(0.0, SteadyNowSeconds() - t0);
      restored_tokens = host_hit->snapshot->hist.size();
      restored_hist = host_hit->snapshot->hist;
      restored_cache_key = host_hit->snapshot->cache_key;
      dec_rows = host_hit->snapshot->snap.decoder_window_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
      mtp_rows = host_hit->snapshot->snap.mtp_window_valid ? std::min<int>(static_cast<int>(restored_tokens), W) : 0;
    } else {
      if (model_) chosen->cpu_state.Reset();
      if (dspark_) chosen->dspark_state.Reset();
    }

    chosen->resident_valid = false;
    chosen->resident_history.clear();
    chosen->resident_cache_key.clear();
    chosen->resident_images.clear();
    chosen->active = true;
    chosen->request_id = id;
    chosen->generation = ++next_gen_;
    chosen->last_used_tick = ++slot_tick_;
    chosen->req = request;
    chosen->policy = policy;
    chosen->exact_mode = exact_mode;
    chosen->prefill_cursor = restored_tokens;
    chosen->cached_tokens = restored_tokens;
    chosen->decoder_contiguous_rows = dec_rows;
    chosen->mtp_contiguous_rows = mtp_rows;
    chosen->last_token = -1;
    chosen->emitted = 0;
    chosen->prefill_s = 0.0;
    chosen->decode_s = 0.0;
    chosen->restore_s = restore_s;
    chosen->capture_s = 0.0;
    chosen->has_draft = false;
    chosen->draft_proposed = 0;
    chosen->draft_accepted = 0;
    chosen->draft_steps = 0;
    chosen->history = std::move(restored_hist);
    chosen->cache_key = std::move(restored_cache_key);
    chosen->full_cache_key = std::move(req_cache_key);
    chosen->images = std::move(images);
    chosen->staged_images = std::move(staged_images);
    chosen->encoded_spans.assign(chosen->images.size(), crucible::deepseekv41::Dsv41EncodedImageSpan{});
    chosen->encoded_image_flags.assign(chosen->images.size(), 0u);
    chosen->pending_logits.clear();
    chosen->sampler = std::move(sampler);
    chosen->grammar = std::move(grammar);

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = chosen->generation;
    ev.slot_context = chosen->capacity;
    ev.cached_tokens = restored_tokens;
    return {ev};
  }

  Events PrefillChunk(uint64_t id, size_t& cursor) override {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor == sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 prefill: request already prefilled");
    }
    const double t0 = SteadyNowSeconds();
    const size_t total = sl.req.ids.size();
    const size_t limit = Dsv41ChunkLimit(prefill_rows_, sl.exact_mode);
    const size_t chunk_end = std::min(total, sl.prefill_cursor + limit);
    const bool use_dspark = (dspark_ != nullptr && sl.req.spec > 0);
    const bool can_cache = (model_ != nullptr && cache_ && cache_->Budget() > 0 && sl.req.cache_control != "bypass");
    const int W = std::max(1, cfg_.geom.sliding_window);

    std::vector<Dsv41CapturePoint> points;
    if (can_cache) {
      points = Dsv41ChunkCapturePoints(sl.prefill_cursor, chunk_end, total, sl.req.shared_prefix_tokens,
                                       sl.req.cache_prefix_tokens, sl.req.cache_breakpoints, 0, {},
                                       sl.exact_mode, sl.req.cache_control);
    }

    size_t sub_off = sl.prefill_cursor;
    size_t pt_idx = 0;
    const int64_t moe_end_i64 = sl.req.phases.think_moe_end;
    const size_t moe_split =
        (sl.req.phases.think_moe_top_k > 0 && moe_end_i64 > 0) ? static_cast<size_t>(moe_end_i64) : 0u;
    while (sub_off < chunk_end) {
      size_t sub_end = chunk_end;
      bool has_capture = false;
      Dsv41CapturePoint cap_pt;
      if (pt_idx < points.size() && points[pt_idx].pos <= chunk_end) {
        sub_end = points[pt_idx].pos;
        has_capture = true;
      }
      if (moe_split > sub_off && moe_split < sub_end) {
        sub_end = moe_split;
        has_capture = false;
      }
      if (has_capture) cap_pt = points[pt_idx++];
      const size_t sub_n = sub_end - sub_off;
      const sampling::Phase p_phase =
          (moe_end_i64 > static_cast<int64_t>(sub_off)) ? sampling::Phase::Thinking : sl.req.phases.Initial();
      const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, p_phase);
      if (model_) {
        std::vector<uint8_t> chunk_img_mask;
        std::vector<int> override_rows;
        std::vector<float> override_embeds;
        if (!sl.images.empty()) {
          EnsureChunkImagesEncoded(sl, sub_off, sub_end);
          chunk_img_mask = crucible::deepseekv41::BuildDsv41ChunkImageMask(sl.images, cfg_.vision, sub_off, sub_n);
          crucible::deepseekv41::CollectDsv41ChunkOverrides(sl.encoded_spans, sub_off, sub_n, cfg_.geom.hidden_size,
                                                            override_rows, override_embeds);
        }
        const auto first = sl.req.ids.begin() + static_cast<ptrdiff_t>(sub_off);
        std::vector<int> slice(first, first + static_cast<ptrdiff_t>(sub_n));
        std::vector<float> taps;
        sl.pending_logits =
            model_->Forward(slice, sl.cpu_state, /*full_logits=*/false,
                            chunk_img_mask.empty() ? nullptr : &chunk_img_mask, use_dspark ? &taps : nullptr, nullptr,
                            route, override_rows.empty() ? nullptr : &override_rows,
                            override_embeds.empty() ? nullptr : &override_embeds);
        if (use_dspark && !taps.empty()) {
          sl.dspark_state.pos = static_cast<int>(sub_off);
          dspark_->UpdateKvFromTarget(taps, static_cast<int>(sub_n), sl.dspark_state);
          sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + static_cast<int>(sub_n));
        } else {
          sl.mtp_contiguous_rows = 0;
        }
        sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + static_cast<int>(sub_n));
        sl.history.insert(sl.history.end(), slice.begin(), slice.end());
        sl.cache_key.insert(sl.cache_key.end(), sl.full_cache_key.begin() + static_cast<ptrdiff_t>(sub_off),
                            sl.full_cache_key.begin() + static_cast<ptrdiff_t>(sub_end));
        ReleaseConsumedImageSpans(sl, sub_end);
      }
      sub_off = sub_end;
      sl.prefill_cursor = sub_end;
      if (has_capture && can_cache) {
        const int pos = sl.cpu_state.pos;
        const bool dec_ok = sl.cpu_state.decoder_window_valid && (sl.decoder_contiguous_rows >= std::min(pos, W));
        const bool mtp_ok = dec_ok && use_dspark && (sl.mtp_contiguous_rows >= std::min(pos, W)) &&
                            (pos == 0 || sl.dspark_state.pos == pos);
        crucible::deepseekv41::Dsv41CpuStateView view(cfg_, sl.cpu_state, dspark_ ? &sl.dspark_state : nullptr);
        Dsv41CaptureFrontier(*cache_, view, sl.req.ids, sl.policy, cap_pt, dec_ok, mtp_ok, sl.exact_mode, sl.capture_s,
                             sl.full_cache_key, sl.images, cfg_.has_vision ? &cfg_.vision : nullptr);
      }
    }
    sl.prefill_s += SteadyNowSeconds() - t0;
    cursor = sl.prefill_cursor;
    if (cursor < total) return {};
    return EmitNextToken(sl, /*is_first=*/true);
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: empty request_ids");
    }
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: duplicate request_id in batch");
      }
      const Slot& sl = FindSlot(id);
      if (sl.prefill_cursor != sl.req.ids.size()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 step: request not prefilled");
      }
    }
    const int W = std::max(1, cfg_.geom.sliding_window);
    Events out;
    if (ids.size() == 1 || !model_) {
      for (uint64_t id : ids) {
        Slot& sl = FindSlot(id);
        const double t0 = SteadyNowSeconds();
        if (model_) {
          const bool use_dspark = (dspark_ != nullptr && sl.req.spec > 0);
          std::vector<float> taps;
          const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
          sl.pending_logits = model_->Forward({sl.last_token}, sl.cpu_state, /*full_logits=*/false, nullptr,
                                              use_dspark ? &taps : nullptr, nullptr, route);
          sl.history.push_back(sl.last_token);
          sl.cache_key.push_back(sl.last_token);
          sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
          if (use_dspark && !taps.empty()) {
            dspark_->UpdateKvFromTarget(taps, 1, sl.dspark_state);
            sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
          } else {
            sl.mtp_contiguous_rows = 0;
          }
        }
        sl.decode_s += (SteadyNowSeconds() - t0);
        Events evs = EmitNextToken(sl, /*is_first=*/false);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
      }
      return out;
    }

    const size_t B = ids.size();
    std::vector<Slot*> slot_ptrs(B, nullptr);
    std::vector<bool> use_dspark_flags(B, false);
    std::vector<std::vector<float>> taps_per_slot(B);
    std::vector<crucible::deepseekv41::Dsv41HostBatchSlot> bslots(B);
    for (size_t b = 0; b < B; ++b) {
      Slot& sl = FindSlot(ids[b]);
      slot_ptrs[b] = &sl;
      use_dspark_flags[b] = (dspark_ != nullptr && sl.req.spec > 0);
      bslots[b].state = &sl.cpu_state;
      bslots[b].input_ids = {sl.last_token};
      bslots[b].out_dspark_taps = use_dspark_flags[b] ? &taps_per_slot[b] : nullptr;
      bslots[b].moe_route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
    }

    const double t0 = SteadyNowSeconds();
    std::vector<std::vector<float>> all_logits = model_->BatchedForward(bslots, /*full_logits=*/false);
    std::vector<crucible::deepseekv41::Dsv41HostDsparkUpdateSlot> upd_slots;
    upd_slots.reserve(B);
    for (size_t b = 0; b < B; ++b) {
      if (use_dspark_flags[b] && !taps_per_slot[b].empty()) {
        upd_slots.push_back({&slot_ptrs[b]->dspark_state, &taps_per_slot[b], 1});
      }
    }
    if (!upd_slots.empty()) {
      dspark_->UpdateKvFromTargetBatched(upd_slots);
    }
    const double step_dt = SteadyNowSeconds() - t0;

    for (size_t b = 0; b < B; ++b) {
      Slot& sl = *slot_ptrs[b];
      sl.pending_logits = std::move(all_logits[b]);
      sl.history.push_back(sl.last_token);
      sl.cache_key.push_back(sl.last_token);
      sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
      if (use_dspark_flags[b] && !taps_per_slot[b].empty()) {
        sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
      } else {
        sl.mtp_contiguous_rows = 0;
      }
      sl.decode_s += step_dt;
      Events evs = EmitNextToken(sl, /*is_first=*/false);
      out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
    }
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (ids.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: empty request_ids");
    }
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: duplicate request_id in batch");
      }
      const Slot& sl = FindSlot(id);
      if (sl.prefill_cursor != sl.req.ids.size()) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 verify_step: request not prefilled");
      }
    }
    if (ids.size() == 1 || !model_) {
      Events out;
      for (uint64_t id : ids) {
        Events evs = SpecStep(id);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
      }
      return out;
    }

    const size_t B = ids.size();
    const int V = cfg_.geom.vocab_size;
    const int W = std::max(1, cfg_.geom.sliding_window);
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const double t0 = SteadyNowSeconds();

    std::vector<Slot*> slot_ptrs(B, nullptr);
    std::vector<int> k_max_per_slot(B, 0);
    std::vector<size_t> draft_indices_fast;
    std::vector<size_t> draft_indices_exact;
    for (size_t b = 0; b < B; ++b) {
      Slot& sl = FindSlot(ids[b]);
      slot_ptrs[b] = &sl;
      const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
      const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
      const int rem_ctx = sl.capacity - kv_used;
      const int rem = std::min(rem_tok, rem_ctx);
      if (dspark_ != nullptr && sl.req.spec > 0 && rem > 1) {
        const int req_cap = std::min(sl.req.spec, blk_cap);
        k_max_per_slot[b] = std::min(req_cap, rem - 1);
        if (k_max_per_slot[b] > 0) {
          if (sl.exact_mode) draft_indices_exact.push_back(b);
          else draft_indices_fast.push_back(b);
        }
      }
    }

    std::vector<std::vector<int>> drafts_per_slot(B);
    auto run_propose_group = [&](const std::vector<size_t>& group, bool exact_mode) {
      if (group.empty()) return;
      std::vector<int> seeds(group.size());
      std::vector<const crucible::deepseekv41::DeepseekV41DsparkCpuState*> states(group.size());
      std::vector<int> max_drafts(group.size());
      for (size_t i = 0; i < group.size(); ++i) {
        const size_t b = group[i];
        seeds[i] = slot_ptrs[b]->last_token;
        states[i] = &slot_ptrs[b]->dspark_state;
        max_drafts[i] = k_max_per_slot[b];
      }
      const auto props = dspark_->ProposeBlockBatch(seeds, states, max_drafts, draft_confidence_, exact_mode);
      std::vector<int> no_buckets;
      for (size_t i = 0; i < group.size(); ++i) {
        const size_t b = group[i];
        Slot& sl = *slot_ptrs[b];
        const int keep_d = std::min(k_max_per_slot[b], props[i].confidence_keep_len);
        std::vector<int> drafts(props[i].draft_tokens.begin(), props[i].draft_tokens.begin() + keep_d);
        sl.req.phases.LimitDrafts(drafts, sl.sampler.Phase(), cfg_.geom.num_experts_per_tok, no_buckets);
        if (sl.grammar) crucible::CutDrafts(*sl.grammar, drafts);
        drafts_per_slot[b] = std::move(drafts);
      }
    };
    run_propose_group(draft_indices_fast, false);
    run_propose_group(draft_indices_exact, true);

    std::vector<bool> is_spec(B, false);
    std::vector<bool> need_taps(B, false);
    std::vector<std::vector<float>> taps_per_slot(B);
    std::vector<crucible::deepseekv41::DeepseekV41CpuState::VerifyStepTrace> traces(B);
    std::vector<crucible::deepseekv41::Dsv41HostBatchSlot> bslots(B);
    for (size_t b = 0; b < B; ++b) {
      Slot& sl = *slot_ptrs[b];
      const int k_draft = static_cast<int>(drafts_per_slot[b].size());
      is_spec[b] = (k_draft > 0);
      need_taps[b] = (dspark_ != nullptr && sl.req.spec > 0);
      bslots[b].state = &sl.cpu_state;
      bslots[b].input_ids.reserve(static_cast<size_t>(k_draft + 1));
      bslots[b].input_ids.push_back(sl.last_token);
      for (int i = 0; i < k_draft; ++i) bslots[b].input_ids.push_back(drafts_per_slot[b][static_cast<size_t>(i)]);
      bslots[b].out_dspark_taps = need_taps[b] ? &taps_per_slot[b] : nullptr;
      bslots[b].out_trace = is_spec[b] ? &traces[b] : nullptr;
      bslots[b].moe_route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
    }

    std::vector<std::vector<float>> all_logits = model_->BatchedForward(bslots, /*full_logits=*/true);

    std::vector<Events> slot_events(B);
    std::vector<int> slot_accepted(B, 0);
    std::vector<int> slot_keep(B, 1);
    std::vector<bool> slot_finished(B, false);
    std::vector<bool> slot_finished_stop(B, false);
    std::vector<bool> slot_dead_end(B, false);
    std::vector<crucible::deepseekv41::Dsv41HostDsparkUpdateSlot> upd_slots;
    upd_slots.reserve(B);

    for (size_t b = 0; b < B; ++b) {
      Slot& sl = *slot_ptrs[b];
      if (!is_spec[b]) {
        if (need_taps[b] && !taps_per_slot[b].empty()) {
          upd_slots.push_back({&sl.dspark_state, &taps_per_slot[b], 1});
        }
        continue;
      }
      const int k_draft = static_cast<int>(drafts_per_slot[b].size());
      int accepted = 0;
      int keep_steps = 1;
      bool finished = false;
      bool finished_stop = false;
      bool dead_end = false;
      for (int i = 0; i <= k_draft; ++i) {
        std::vector<float> row_logits(all_logits[b].begin() + static_cast<ptrdiff_t>(i) * V,
                                      all_logits[b].begin() + static_cast<ptrdiff_t>(i + 1) * V);
        const int tok = sl.sampler.Draw(sl.req, row_logits, sl.emitted, sl.grammar.get(), nullptr);
        if (sl.grammar && sl.grammar->DeadEnd()) {
          dead_end = true;
          keep_steps = std::max(1, i);
          Event err;
          err.kind = CRUCIBLE_EVENT_ERROR;
          err.request_id = sl.request_id;
          err.slot_generation = sl.generation;
          err.message = crucible::kConstraintDeadEndMessage;
          slot_events[b].push_back(std::move(err));
          break;
        }
        slot_events[b].push_back(CommitTarget(sl, tok));

        const bool matched_draft = (i < k_draft && tok == drafts_per_slot[b][static_cast<size_t>(i)]);
        if (matched_draft) ++accepted;
        const bool is_stop =
            (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
            (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
            (sl.grammar && sl.grammar->Terminated());
        const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                               (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
        if (is_stop || hit_limit) {
          finished = true;
          finished_stop = is_stop;
          keep_steps = i + 1;
          break;
        }
        if (matched_draft) {
          keep_steps = accepted + 1;
        } else {
          keep_steps = accepted + 1;
          break;
        }
      }
      sl.cpu_state.RestoreVerifyStep(traces[b], keep_steps, cfg_);
      slot_accepted[b] = accepted;
      slot_keep[b] = keep_steps;
      slot_finished[b] = finished;
      slot_finished_stop[b] = finished_stop;
      slot_dead_end[b] = dead_end;
      if (!dead_end && !taps_per_slot[b].empty()) {
        upd_slots.push_back({&sl.dspark_state, &taps_per_slot[b], keep_steps});
      }
    }

    if (!upd_slots.empty()) {
      dspark_->UpdateKvFromTargetBatched(upd_slots);
    }
    const double step_dt = SteadyNowSeconds() - t0;

    Events out;
    for (size_t b = 0; b < B; ++b) {
      Slot& sl = *slot_ptrs[b];
      if (!is_spec[b]) {
        sl.pending_logits = std::move(all_logits[b]);
        sl.history.push_back(sl.last_token);
        sl.cache_key.push_back(sl.last_token);
        sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + 1);
        if (need_taps[b] && !taps_per_slot[b].empty()) {
          sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + 1);
        } else {
          sl.mtp_contiguous_rows = 0;
        }
        sl.decode_s += step_dt;
        Events evs = EmitNextToken(sl, /*is_first=*/false);
        out.insert(out.end(), std::make_move_iterator(evs.begin()), std::make_move_iterator(evs.end()));
        continue;
      }
      if (slot_dead_end[b]) {
        sl.resident_valid = false;
        sl.resident_history.clear();
        sl.resident_cache_key.clear();
        sl.resident_images.clear();
        sl.active = false;
        sl.request_id = 0;
        sl.pending_logits.clear();
        sl.grammar.reset();
        sl.images.clear();
        sl.staged_images.clear();
        sl.encoded_spans.clear();
        sl.encoded_image_flags.clear();
        sl.full_cache_key.clear();
        sl.cache_key.clear();
        out.insert(out.end(), std::make_move_iterator(slot_events[b].begin()),
                   std::make_move_iterator(slot_events[b].end()));
        continue;
      }
      const int keep_steps = slot_keep[b];
      sl.history.insert(sl.history.end(), bslots[b].input_ids.begin(), bslots[b].input_ids.begin() + keep_steps);
      sl.cache_key.insert(sl.cache_key.end(), bslots[b].input_ids.begin(), bslots[b].input_ids.begin() + keep_steps);
      sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + keep_steps);
      sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + keep_steps);
      sl.has_draft = true;
      sl.draft_proposed += static_cast<int64_t>(drafts_per_slot[b].size());
      sl.draft_accepted += slot_accepted[b];
      ++sl.draft_steps;
      sl.decode_s += step_dt;
      out.insert(out.end(), std::make_move_iterator(slot_events[b].begin()),
                 std::make_move_iterator(slot_events[b].end()));
      if (slot_finished[b]) {
        FinalizeCompletedSlot(sl);
        out.push_back(MakeDoneEvent(sl, slot_finished_stop[b]));
        sl.active = false;
        sl.grammar.reset();
      }
    }
    return out;
  }

  Events SpecStep(uint64_t id) override {
    Slot& sl = FindSlot(id);
    if (sl.prefill_cursor != sl.req.ids.size()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 spec_step: request not prefilled");
    }
    const int rem_tok = sl.req.max_tokens - static_cast<int>(sl.emitted);
    const int kv_used = static_cast<int>(sl.req.ids.size() + sl.emitted) - 1;
    const int rem_ctx = sl.capacity - kv_used;
    const int rem = std::min(rem_tok, rem_ctx);
    if (!model_ || !dspark_ || sl.req.spec <= 0 || rem <= 1) {
      return Step({id});
    }
    const double t0 = SteadyNowSeconds();
    const bool exact_mode = sl.exact_mode;
    const int blk_cap = std::max(1, cfg_.geom.dspark_block_size);
    const int req_cap = std::min(sl.req.spec, blk_cap);
    const int k_max = std::min(req_cap, rem - 1);
    const auto prop =
        dspark_->ProposeBlock(sl.last_token, sl.dspark_state, k_max, draft_confidence_, exact_mode);
    int k_draft = std::min(k_max, prop.confidence_keep_len);
    std::vector<int> drafts(prop.draft_tokens.begin(), prop.draft_tokens.begin() + k_draft);
    std::vector<int> no_buckets;
    sl.req.phases.LimitDrafts(drafts, sl.sampler.Phase(), cfg_.geom.num_experts_per_tok, no_buckets);
    if (sl.grammar) crucible::CutDrafts(*sl.grammar, drafts);
    k_draft = static_cast<int>(drafts.size());
    if (k_draft <= 0) {
      return Step({id});
    }
    std::vector<int> verify_ids;
    verify_ids.reserve(static_cast<size_t>(k_draft + 1));
    verify_ids.push_back(sl.last_token);
    for (int i = 0; i < k_draft; ++i) verify_ids.push_back(drafts[static_cast<size_t>(i)]);

    std::vector<float> taps;
    crucible::deepseekv41::DeepseekV41CpuState::VerifyStepTrace trace;
    const auto route = Dsv41RouteForPhase(cfg_, sl.req.phases, sl.sampler.Phase());
    const std::vector<float> all_logits =
        model_->Forward(verify_ids, sl.cpu_state, /*full_logits=*/true, nullptr, &taps, &trace, route);

    const int V = cfg_.geom.vocab_size;
    const int W = std::max(1, cfg_.geom.sliding_window);
    Events out;
    int accepted = 0;
    int keep_steps = 1;
    bool finished = false;
    bool finished_stop = false;
    bool dead_end = false;
    for (int i = 0; i <= k_draft; ++i) {
      std::vector<float> row_logits(all_logits.begin() + static_cast<ptrdiff_t>(i) * V,
                                    all_logits.begin() + static_cast<ptrdiff_t>(i + 1) * V);
      const int tok = sl.sampler.Draw(sl.req, row_logits, sl.emitted, sl.grammar.get(), nullptr);
      if (sl.grammar && sl.grammar->DeadEnd()) {
        dead_end = true;
        keep_steps = std::max(1, i);
        Event err;
        err.kind = CRUCIBLE_EVENT_ERROR;
        err.request_id = sl.request_id;
        err.slot_generation = sl.generation;
        err.message = crucible::kConstraintDeadEndMessage;
        out.push_back(std::move(err));
        break;
      }
      out.push_back(CommitTarget(sl, tok));

      const bool matched_draft = (i < k_draft && tok == drafts[static_cast<size_t>(i)]);
      if (matched_draft) ++accepted;
      const bool is_stop =
          (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
          (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
          (sl.grammar && sl.grammar->Terminated());
      const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                             (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
      if (is_stop || hit_limit) {
        finished = true;
        finished_stop = is_stop;
        keep_steps = i + 1;
        break;
      }
      if (matched_draft) {
        keep_steps = accepted + 1;
      } else {
        keep_steps = accepted + 1;
        break;
      }
    }
    sl.cpu_state.RestoreVerifyStep(trace, keep_steps, cfg_);
    if (dead_end) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.active = false;
      sl.request_id = 0;
      sl.pending_logits.clear();
      sl.grammar.reset();
      sl.images.clear();
      sl.staged_images.clear();
      sl.encoded_spans.clear();
      sl.encoded_image_flags.clear();
      sl.full_cache_key.clear();
      sl.cache_key.clear();
      return out;
    }
    if (!taps.empty()) dspark_->UpdateKvFromTarget(taps, keep_steps, sl.dspark_state);
    sl.history.insert(sl.history.end(), verify_ids.begin(), verify_ids.begin() + keep_steps);
    sl.cache_key.insert(sl.cache_key.end(), verify_ids.begin(), verify_ids.begin() + keep_steps);
    sl.decoder_contiguous_rows = std::min(W, sl.decoder_contiguous_rows + keep_steps);
    sl.mtp_contiguous_rows = std::min(W, sl.mtp_contiguous_rows + keep_steps);
    sl.has_draft = true;
    sl.draft_proposed += k_draft;
    sl.draft_accepted += accepted;
    ++sl.draft_steps;
    sl.decode_s += (SteadyNowSeconds() - t0);
    if (finished) {
      FinalizeCompletedSlot(sl);
      out.push_back(MakeDoneEvent(sl, finished_stop));
      sl.active = false;
      sl.grammar.reset();
    }
    return out;
  }

  void Settle() override {}

  void Close(uint64_t id) override {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) {
        if (sl.prefill_cursor == sl.req.ids.size() && sl.req.cache_control != "bypass") {
          FinalizeCompletedSlot(sl);
        } else {
          sl.resident_valid = false;
          sl.resident_history.clear();
          sl.resident_cache_key.clear();
          sl.resident_images.clear();
        }
        sl.active = false;
        sl.request_id = 0;
        sl.pending_logits.clear();
        sl.grammar.reset();
        sl.images.clear();
        sl.staged_images.clear();
        sl.encoded_spans.clear();
        sl.encoded_image_flags.clear();
        sl.full_cache_key.clear();
        sl.cache_key.clear();
        return;
      }
    }
  }

 private:
  void EnsureChunkImagesEncoded(Slot& sl, size_t sub_off, size_t sub_end) {
    for (size_t i = 0; i < sl.images.size(); ++i) {
      const auto& img = sl.images[i];
      const size_t img_s = static_cast<size_t>(img.offset);
      const size_t img_e = static_cast<size_t>(img.End(cfg_.vision));
      if (img_s < sub_end && img_e > sub_off && sl.encoded_image_flags[i] == 0u) {
        const std::vector<uint8_t> rgb =
            (i < sl.staged_images.size())
                ? crucible::deepseekv41::ConsumeDsv41StagedImage(sl.staged_images[i], img)
                : crucible::deepseekv41::ReadDsv41ImagePixels(img);
        crucible::deepseekv41::Dsv41EncodedImageSpan span;
        span.offset = img.offset;
        span.end = img.End(cfg_.vision);
        span.embeds = crucible::deepseekv41::BuildDsv41ImageSpanEmbedsHost(model_->Weights().vision, rgb.data(),
                                                                          img.height, img.width, /*round_bf16=*/true);
        sl.encoded_spans[i] = std::move(span);
        sl.encoded_image_flags[i] = 1u;
        ++vision_images_encoded_;
      }
    }
  }

  void ReleaseConsumedImageSpans(Slot& sl, size_t cursor_end) noexcept {
    for (size_t i = 0; i < sl.encoded_spans.size(); ++i) {
      if (sl.encoded_image_flags[i] == 1u && static_cast<size_t>(sl.encoded_spans[i].end) <= cursor_end) {
        sl.encoded_spans[i].embeds.clear();
        sl.encoded_spans[i].embeds.shrink_to_fit();
        sl.encoded_image_flags[i] = 2u;
      }
    }
  }

  void FinalizeCompletedSlot(Slot& sl) {
    last_completed_logits_ = sl.pending_logits;
    sl.staged_images.clear();
    sl.encoded_spans.clear();
    sl.encoded_image_flags.clear();
    // Routed thinking turns may cross </think> and switch expert widths mid-generation, so never save generated tails.
    if (!model_ || !cache_ || cache_->Budget() == 0 || sl.req.cache_control == "bypass" ||
        sl.req.phases.think_moe_top_k > 0) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.images.clear();
      return;
    }
    const int pos = sl.cpu_state.pos;
    if (pos <= 0 || sl.history.size() != static_cast<size_t>(pos) || sl.cache_key.size() != static_cast<size_t>(pos)) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      sl.images.clear();
      return;
    }
    const int W = std::max(1, cfg_.geom.sliding_window);
    const bool dec_ok = sl.cpu_state.decoder_window_valid && (sl.decoder_contiguous_rows >= std::min(pos, W));
    const bool mtp_ok = dec_ok && (dspark_ != nullptr && sl.req.spec > 0) &&
                        (sl.mtp_contiguous_rows >= std::min(pos, W)) && (sl.dspark_state.pos == pos);
    sl.resident_valid = true;
    sl.resident_history = sl.history;
    sl.resident_cache_key = sl.cache_key;
    sl.resident_images =
        cfg_.has_vision ? crucible::deepseekv41::ExtractDsv41CachedImageMeta(sl.images, cfg_.vision, sl.history.size())
                        : std::vector<crucible::deepseekv41::Dsv41CachedImageMeta>{};
    sl.resident_policy = sl.policy;
    sl.resident_exact = sl.exact_mode;
    sl.resident_decoder_valid = dec_ok;
    sl.resident_mtp_valid = mtp_ok;
    if (sl.history.size() > sl.req.ids.size()) {
      crucible::deepseekv41::Dsv41CpuStateView view(cfg_, sl.cpu_state, dspark_ ? &sl.dspark_state : nullptr);
      Dsv41CaptureTail(*cache_, view, sl.history, sl.policy, dec_ok, mtp_ok, sl.exact_mode,
                       /*trusted=*/sl.cached_tokens > 0, sl.req.ids.size(), sl.capture_s, sl.cache_key, sl.images,
                       cfg_.has_vision ? &cfg_.vision : nullptr);
    }
    sl.images.clear();
  }

  Slot& FindSlot(uint64_t id) {
    for (Slot& sl : slots_) {
      if (sl.active && sl.request_id == id) return sl;
    }
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 session: unknown request_id");
  }

  int PickToken(Slot& sl, std::vector<crucible::TokenLogprob>* out_logprobs) {
    if (model_ && !sl.pending_logits.empty()) {
      return sl.sampler.Draw(sl.req, sl.pending_logits, sl.emitted, sl.grammar.get(), out_logprobs);
    }
    // Config-only ABI smoke mode: deterministic token (or synthetic logits when logprobs/constraints are requested).
    const int vocab = std::max(1, cfg_.geom.vocab_size);
    const int base = sl.req.ids.empty() ? 3 : sl.req.ids.back();
    int next = (base + static_cast<int>(sl.emitted) + 1) % vocab;
    if (next == cfg_.PrimaryEos() && sl.emitted == 0 && vocab > 4) next = (next + 1) % vocab;
    if (sl.req.top_logprobs > 0 || sl.grammar) {
      std::vector<float> synth(static_cast<size_t>(vocab), -10.0f);
      for (int i = 0; i < vocab; ++i) {
        const int dist = (i - next + vocab) % vocab;
        synth[static_cast<size_t>(i)] = -0.05f * static_cast<float>(dist);
      }
      synth[static_cast<size_t>(next)] = 4.0f;
      return sl.sampler.Draw(sl.req, synth, sl.emitted, sl.grammar.get(), out_logprobs);
    }
    return next;
  }

  Events EmitNextToken(Slot& sl, bool) {
    Events out;
    if (sl.req.max_tokens <= 0) {
      FinalizeCompletedSlot(sl);
      out.push_back(MakeDoneEvent(sl, /*stopped=*/false));
      sl.active = false;
      sl.grammar.reset();
      return out;
    }
    std::vector<crucible::TokenLogprob> logprobs;
    const int tok = PickToken(sl, &logprobs);
    if (sl.grammar && sl.grammar->DeadEnd()) {
      sl.resident_valid = false;
      sl.resident_history.clear();
      sl.resident_cache_key.clear();
      sl.resident_images.clear();
      Event err;
      err.kind = CRUCIBLE_EVENT_ERROR;
      err.request_id = sl.request_id;
      err.slot_generation = sl.generation;
      err.message = crucible::kConstraintDeadEndMessage;
      out.push_back(std::move(err));
      sl.active = false;
      sl.request_id = 0;
      sl.pending_logits.clear();
      sl.grammar.reset();
      sl.images.clear();
      sl.staged_images.clear();
      sl.encoded_spans.clear();
      sl.encoded_image_flags.clear();
      sl.full_cache_key.clear();
      sl.cache_key.clear();
      return out;
    }
    Event tok_ev = CommitTarget(sl, tok);
    tok_ev.logprobs = std::move(logprobs);
    out.push_back(std::move(tok_ev));

    const bool is_stop =
        (sl.req.default_stop && IsDsv41Eos(cfg_, tok)) ||
        (std::find(sl.req.stop_ids.begin(), sl.req.stop_ids.end(), tok) != sl.req.stop_ids.end()) ||
        (sl.grammar && sl.grammar->Terminated());
    const bool hit_limit = (static_cast<int>(sl.emitted) >= sl.req.max_tokens) ||
                           (static_cast<int>(sl.req.ids.size() + sl.emitted) - 1 >= sl.capacity);
    if (is_stop || hit_limit) {
      FinalizeCompletedSlot(sl);
      out.push_back(MakeDoneEvent(sl, is_stop));
      sl.active = false;
      sl.grammar.reset();
    }
    return out;
  }

  Event MakeDoneEvent(const Slot& sl, bool stopped) const {
    Event ev;
    ev.kind = CRUCIBLE_EVENT_DONE;
    ev.request_id = sl.request_id;
    ev.slot_generation = sl.generation;
    ev.stopped = stopped;
    ev.prompt_tokens = sl.req.ids.size();
    ev.completion_tokens = sl.emitted;
    ev.cached_tokens = sl.cached_tokens;
    ev.slot_context = sl.capacity;
    ev.prefill_seconds = sl.prefill_s;
    ev.decode_seconds = sl.decode_s;
    ev.cache_bytes = cache_ ? cache_->Bytes() : 0u;
    ev.restore_seconds = sl.restore_s;
    ev.capture_seconds = sl.capture_s;
    ev.has_draft = sl.has_draft;
    ev.draft_proposed = sl.draft_proposed;
    ev.draft_accepted = sl.draft_accepted;
    ev.draft_steps = sl.draft_steps;
    if (sl.grammar) ev.constraint_counts = sl.grammar->counts;
    return ev;
  }

  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark_;
  std::shared_ptr<Dsv41ConstraintBundle> constraints_;
  SessionConfig session_cfg_;
  size_t prefill_rows_;
  bool slot_resume_ = true;
  std::unique_ptr<Dsv41ConversationCache> cache_;
  SessionInfo info_;
  std::vector<Slot> slots_;
  std::vector<int> engram_token_map_;
  uint64_t engram_map_gen_ = 0;
  uint64_t next_gen_ = 0;
  uint64_t slot_tick_ = 0;
  uint64_t vision_images_encoded_ = 0;
  std::vector<float> last_completed_logits_;
};

class DeepseekV41HostEngine final : public EngineBackend {
 public:
  explicit DeepseekV41HostEngine(const LoadConfig& config, bool enable_vision = false)
      : cfg_(LoadValidatedConfig(config.checkpoint)) {
    const int req_ctx = config.context > 0 ? config.context : std::min(262144, cfg_.geom.max_position_embeddings);
    if (req_ctx <= 0 || req_ctx > cfg_.geom.max_position_embeddings)
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 engine: context exceeds max_position_embeddings");
    if (enable_vision && (!cfg_.has_vision || !cfg_.vision.IsValid()))
      throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 engine: --vision 1 requested but checkpoint has no vision_config");
    if (config.dsv41_expert_cache_mib != 0)
      throw Failure(CRUCIBLE_E_CONFIG, "deepseekv41 expert streaming needs the GPU engine");
    info_.vocab = cfg_.geom.vocab_size;
    info_.context = req_ctx;
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows
                                                 : std::min(crucible::deepseekv41::kDsv41DefaultPrefillRows, req_ctx);
    info_.eos = cfg_.PrimaryEos();
    info_.layers = cfg_.geom.num_hidden_layers;
    info_.hidden = cfg_.geom.hidden_size;
    info_.fake = false;

    // Validate optional DSpark draft overlay fail-closed on every host engine load (even config-only dirs).
    crucible::deepseekv41::Dsv41DraftOverlay overlay;
    if (!config.draft_overlay.empty() || !config.draft_overlay_sha256.empty()) {
      try {
        overlay = crucible::deepseekv41::Dsv41DraftOverlay(cfg_, config.mtp_window != 0,
                                                           config.draft_overlay, config.draft_overlay_sha256);
      } catch (const std::invalid_argument& e) { throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, e.what()); }
      catch (const std::exception& e) { throw Failure(CRUCIBLE_E_CONFIG, e.what()); }
    }
    const std::filesystem::path root(config.checkpoint);
    const bool has_weights = std::filesystem::exists(root / "model.safetensors.index.json");
    if (has_weights && cfg_.geom.num_hidden_layers <= kDsv41MaxHostSimLayers &&
        cfg_.geom.hidden_size <= kDsv41MaxHostSimHidden) {
      try {
        auto weights = crucible::deepseekv41::LoadDeepseekV41HostCheckpoint(config.checkpoint, enable_vision);
        model_ = std::make_shared<crucible::deepseekv41::DeepseekV41CpuModel>(std::move(weights), req_ctx);
        if (config.mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0) {
          auto dspark_w = overlay.Loaded()
                              ? crucible::deepseekv41::LoadHostDsparkWeightsFromOverlay(overlay, cfg_)
                              : crucible::deepseekv41::LoadHostDsparkWeightsFromDir(config.checkpoint, cfg_);
          if (dspark_w.loaded) {
            dspark_ = std::make_shared<crucible::deepseekv41::DeepseekV41DsparkCpuModel>(*model_, std::move(dspark_w));
          }
        }
      } catch (const Failure&) { throw; } catch (const std::exception& e) { throw Failure(CRUCIBLE_E_CONFIG, e.what()); }
    }
    constraints_ = MakeDsv41ConstraintBundle(config.checkpoint, cfg_);
  }

  EngineInfo Info() const override { return info_; }

  void CopyLogits(int first_row, int rows, float* dst) override {
    if (first_row < 0 || rows < 0 || !dst || rows > 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "deepseekv41 engine: no cached logit rows available");
    }
  }

  int LogitRows() const override { return 0; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<DeepseekV41HostSession>(cfg_, model_, dspark_, info_.context, config, info_.prefill_rows,
                                                    constraints_);
  }

 private:
  crucible::deepseekv41::DeepseekV41Config cfg_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41CpuModel> model_;
  std::shared_ptr<const crucible::deepseekv41::DeepseekV41DsparkCpuModel> dspark_;
  std::shared_ptr<Dsv41ConstraintBundle> constraints_;
  EngineInfo info_;
};

inline constexpr std::string_view kDsv41UnsupportedFields[] = {"ablate",  "ablate_id", "loop_passes",
                                                               "loop_id", "lora_ids",  "steer_ids"};

// The session derives its cache tenant (Dsv41PolicyTenant), so the serve passes the tenant of the request on.
inline constexpr PluginServeCaps kDsv41ServeCaps{
    .family = "deepseekv41",
    .arch = "deepseek_v41",
    .request = {.label = "deepseekv41 serve: ", .labeled_faults = true, .unsupported = kDsv41UnsupportedFields},
    .oversized = "deepseekv41 serve: request exceeds serve JSON-line limit"};

// The parser reads the request in place, so a JSON error names its byte in the command line.
struct Dsv41Envelope : BatchEnvelope {
  OpenRequest request;
  std::vector<crucible::deepseekv41::Dsv41ImageInput> images;
  std::optional<std::vector<int>> token_map;
};

// Accepts an optional EngineFactory so both libcrucible_deepseekv41_host.so and libcrucible_deepseekv41.so share it.
class DeepseekV41HostServe final : public PluginBatchServe<DeepseekV41HostServe, Dsv41Envelope> {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, bool)>;
  using SlotBytesFn = std::function<uint64_t(const crucible::deepseekv41::DeepseekV41Config&, int, bool)>;
  static constexpr const PluginServeCaps& kCaps = kDsv41ServeCaps;

  DeepseekV41HostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = {},
                       SlotBytesFn slot_bytes_fn = {})
      : PluginBatchServe(std::move(sink)) {
    try {
      cfg_ = LoadValidatedConfig(config.checkpoint);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 1, f.what());
    }
    PluginServeStart start = ParseFlags(config, cfg_.geom.max_position_embeddings);
    auto& sc = start.session;
    sc.slot_contexts = SplitSlotContexts(start, start.load.context);
    StartEngine(
        [&]() -> std::unique_ptr<EngineBackend> {
          if (factory) return factory(start.load, start.vision);
          return std::make_unique<DeepseekV41HostEngine>(start.load, start.vision);
        },
        sc, [](const EngineInfo&) {});

    const SessionInfo si = session_->Info();
    const auto* session = dynamic_cast<const DeepseekV41Session*>(session_.get());
    const bool vision = session && session->HasVisionLoaded();
    const bool kv_pool = session && session->UsesUnifiedKv();
    if (sc.prefill_checkpoint_interval > 0 && !kv_pool) {
      RefuseServeStart(kCaps.family, "--prefill-checkpoint-interval requires unified paged KV");
    }
    const bool include_mtp = start.load.mtp_window != 0 && cfg_.geom.num_nextn_predict_layers > 0;
    const uint64_t slot_bytes =
        slot_bytes_fn ? slot_bytes_fn(cfg_, si.context, include_mtp)
                      : crucible::deepseekv41::PlanDeepseekV41SlotBytes(cfg_, si.context, include_mtp).total_bytes;
    const auto contexts = std::span<const int>(sc.slot_contexts).first(size_t(si.slots));
    Emit(FormatReadyHead(kCaps, info_, si.context, contexts) + R"(,"slot_bytes":)" + std::to_string(slot_bytes) +
         R"(,"output_sampling":1,"tool_sampling":1,"tool_sampling_multi":1,"tool_match_len":1,"thinking_dry":1)" +
         R"(,"thinking_tool_markers":1,"constraint":1)" +
         R"(,"think_moe_top_k_max":)" + std::to_string(cfg_.geom.MaxRouteK()) + R"(,"has_vision":)" +
         (vision ? "true" : "false") +
         (kv_pool ? R"(,"kv_pool":true,"kv_pool_release":true,"cache_breakpoints":true)" : "") +
         R"(,"ping":true,"engram_token_map":true,"cache_tail":false,"prefill_interleave":false)" +
         FormatReadyTail(kCaps, info_));
  }

  int Finish() override {
    ended_ = true;
    if (!session_->Poisoned()) {
      try {
        session_->Settle();
      } catch (...) {
        return 1;
      }
    }
    return ExitStatus();
  }

 private:
  using Base = PluginBatchServe<DeepseekV41HostServe, Dsv41Envelope>;
  friend Base;

  static int LoadExitStatus(const Failure& f) { return f.Status() == CRUCIBLE_E_INVALID_ARGUMENT ? 2 : 1; }

  static bool ParsePoolFlag(ServeArgs& args, SessionConfig& sc) {
    if (args.Is("--kv-pages-per-segment") || args.Is("--kv-pool-pages")) {
      const auto pages = uint32_t(args.Int(1, int(crucible::deepseekv41::kDsv41KvMaxPagesPerSeg)));
      if (!crucible::deepseekv41::IsValidDsv41PagesPerSegment(pages)) {
        args.Refuse(args.Flag() + " must be a power of two");
      }
      (args.Is("--kv-pool-pages") ? sc.kv_pool_pages : sc.kv_pages_per_segment) = pages;
      return true;
    }
    if (!args.Is("--kv-max-segments")) return false;
    sc.kv_max_segments = uint32_t(args.Int(1, int(crucible::deepseekv41::kDsv41KvMaxSegments)));
    return true;
  }

  static bool ParseExpertFlag(ServeArgs& args, LoadConfig& lc) {
    if (args.Is("--dsv41-expert-cache")) {
      lc.dsv41_expert_cache_mib = uint64_t(args.Int(0, 1048576));
      if (lc.dsv41_expert_cache_mib != 0 && lc.dsv41_expert_cache_mib < 512) {
        args.Refuse("--dsv41-expert-cache must be 0 or >= 512 MiB");
      }
    } else if (args.Is("--dsv41-expert-store")) {
      lc.dsv41_expert_store = std::string(args.Value());
      if (lc.dsv41_expert_store.empty()) args.Refuse("empty --dsv41-expert-store path");
    } else if (args.Is("--dsv41-expert-trace")) {
      lc.dsv41_expert_trace = true;
    } else if (args.Is("--dsv41-expert-fingerprint")) {
      auto& digest = lc.dsv41_expert_fingerprint = std::string(args.Value());
      if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != digest.npos)
        args.Refuse("--dsv41-expert-fingerprint must be 64 lowercase hex characters");
    } else if (args.Is("--draft-overlay")) {
      lc.draft_overlay = std::string(args.Value());
      if (lc.draft_overlay.empty()) args.Refuse("empty --draft-overlay path");
    } else if (args.Is("--draft-overlay-sha256")) {
      try { lc.draft_overlay_sha256 = crucible::deepseekv41::NormalizeDsv41OverlaySha256(args.Value()); }
      catch (const std::exception& e) { args.Refuse(e.what()); }
    } else { return false; }
    return true;
  }

  static void CheckPoolFlags(const PluginServeStart& start) {
    const auto& [lc, sc] = std::tie(start.load, start.session);
    const auto refuse = [](const char* text) { RefuseServeStart(kCaps.family, text); };
    if (lc.dsv41_expert_cache_mib == 0 &&
        (!lc.dsv41_expert_store.empty() || lc.dsv41_expert_trace || !lc.dsv41_expert_fingerprint.empty()))
      refuse("--dsv41-expert-store/--dsv41-expert-trace/--dsv41-expert-fingerprint need --dsv41-expert-cache > 0");
    if (!lc.draft_overlay_sha256.empty() && lc.draft_overlay.empty())
      refuse("--draft-overlay-sha256 requires --draft-overlay");
    if (!lc.draft_overlay.empty() && lc.mtp_window == 0)
      refuse("--draft-overlay cannot be combined with --mtp-window 0 or --no-mtp");
    CheckPagedServeStart(kCaps.family, sc);
    if (sc.kv_pool_pages > 0 && sc.kv_pages_per_segment > 0)
      refuse("cannot specify both --kv-pool-pages and --kv-pages-per-segment");
    if (sc.kv_pool_pages > 0 && (sc.kv_min_segments > 0 || sc.kv_max_segments > 0))
      refuse("--kv-min-segments/--kv-max-segments cannot be combined with --kv-pool-pages");
    if (sc.kv_max_segments > 0 && sc.kv_min_segments > sc.kv_max_segments)
      refuse("--kv-min-segments cannot exceed --kv-max-segments");
  }

  static PluginServeStart ParseFlags(const ServeConfig& config, int max_context) {
    const CommonServeLimits limits{.max_context = max_context,
                                   .max_streams = kDsv41MaxServeStreams,
                                   .max_short_streams = kDsv41MaxServeStreams - 1,
                                   .max_prefill = kDsv41MaxPrefillRows};
    PluginServeStart start;
    auto& lc = start.load;
    lc.checkpoint = config.checkpoint;
    lc.context = std::min(262144, max_context);
    lc.prefill_rows = 0;  // Resolve the omitted value after --ctx, as in UMA admission.
    bool no_mtp = false;
    ServeArgs args(kCaps.family, config.args);
    while (args.Next()) {
      if (ParseCommonServeFlag(args, limits, start) || ParsePagedServeFlag(args, start) ||
          ParsePoolFlag(args, start.session) || ParseExpertFlag(args, lc)) {
        if (args.Is("--state-dir") && start.session.state_dir.empty()) args.Refuse("--state-dir cannot be empty");
      } else if (args.Is("--fit")) { (void)args.Value(); }
      else if (args.Is("--no-mtp")) { no_mtp = true; }
      else if (!args.Is("--batch")) { args.Refuse("unsupported flag " + args.Flag()); }
    }
    if (no_mtp) lc.mtp_window = 0;
    CheckPoolFlags(start);
    CheckShortStreams(kCaps.family, start, "< --streams");
    CheckShortContext(kCaps.family, start, lc.context, "in 1..ctx-1");
    if (lc.prefill_rows <= 0) lc.prefill_rows = std::min(crucible::deepseekv41::kDsv41DefaultPrefillRows, lc.context);
    start.session.slots = start.streams;
    return start;
  }

  void ReadRequest(st::Scanner& s, Dsv41Envelope& cmd) const {
    constexpr const auto& kDialect = kCaps.request;
    const auto labeled = [](auto&& check) {
      try {
        return check();
      } catch (const std::exception& e) {
        RefuseOpen(kDialect.label, e.what());
      }
    };
    crucible::PhaseParser phases;
    bool explicit_default_stop = false;
    cmd.request.max_tokens = 32;
    ParseCommonOpenFields(s, kDialect, phases, cmd.request, [&](const std::string& key, st::Scanner&, OpenRequest& r) {
      if (key == "slot_context") r.slot_context = ReadFieldInt(s, kDialect, key);
      else if (key == "default_stop") {
        r.default_stop = ReadFieldBool(s, "deepseekv41 serve: default_stop");
        explicit_default_stop = true;
      } else if (key == "stop_ids" && explicit_default_stop) r.stop_ids = ReadFieldIntArray(s, kDialect, key);
      else if (key == "cache_breakpoints") r.cache_breakpoints = labeled([&] { return ParseCacheBreakpoints(s); });
      else if (key == "images") cmd.images = crucible::deepseekv41::ParseDsv41Images(s);
      else if (key == "top_logprobs") r.top_logprobs = ReadFieldInt(s, kDialect, key);
      else if (key == "constraint") r.constraint = ParseConstraintSpecObj(s);
      else if (key == "constraint_from") {
        r.constraint_from = ReadFieldInt(s, kDialect, key);
        if (r.constraint_from < 0) {
          throw std::runtime_error("constraint_from needs a constraint and must be inside the prompt");
        }
      } else return false;
      return true;
    });
    labeled([&] { ValidateCacheBreakpoints(cmd.request.cache_breakpoints, cmd.request.ids.size()); });
    phases.Apply(cmd.request.phases, SamplingOptionsFromRequest(cmd.request), cfg_.geom.vocab_size,
                 cfg_.geom.MaxRouteK(), /*allow_multi_tool=*/true);
  }

  void ParseCommand(std::string_view line, Dsv41Envelope& cmd) const {
    constexpr EnvelopeTexts kTexts{.duplicate = "duplicate batch command field"};
    ParseBatchEnvelope(line, kTexts, cmd, [&](const std::string& key, st::Scanner& s) {
      if (key == "target_segments") cmd.target_segments = ParseKvReleaseTarget(s.Uint());
      else if (key == "ids") cmd.token_map = ReadFieldIntArray(s, kCaps.request, key);
      else if (key == "request") {
        cmd.has_request = true;
        ReadRequest(s, cmd);
      } else return false;
      return true;
    });
    if (cmd.op == "kv_pool_release" && !cmd.HasOnly({"op", "target_segments"})) {
      RefuseOpen(kCaps.request.label, "kv_pool_release takes only target_segments");
    }
  }

  // The session owns the slots of this family, so these three pass the request ID on.
  Events Open(Dsv41Envelope& cmd) {
    if (!cmd.has_request || cmd.id == 0) RefuseOpen(kCaps.request.label, "invalid open");
    return dynamic_cast<DeepseekV41Session&>(*session_).OpenWithImages(cmd.id, cmd.request, std::move(cmd.images));
  }
  Events Prefill(Dsv41Envelope& cmd, std::optional<size_t>& cursor) {
    size_t position = 0;
    Events events = dynamic_cast<DeepseekV41Session&>(*session_).PrefillChunk(cmd.id, position);
    cursor = position;
    return events;
  }
  void Close(uint64_t id) { session_->Close(id); }

  Events RunFamilyOp(Dsv41Envelope& cmd) {
    if (cmd.op != "set_engram_token_map") return Base::RunFamilyOp(cmd);
    if (!cmd.token_map) RefuseOpen(kCaps.request.label, "set_engram_token_map requires ids");
    auto* session = dynamic_cast<DeepseekV41Session*>(session_.get());
    if (!session) RefuseOpen(kCaps.request.label, "session does not support set_engram_token_map");
    session->SetEngramTokenMap(std::move(*cmd.token_map));
    return {};
  }

  crucible::deepseekv41::DeepseekV41Config cfg_;
};

}  // namespace crucible::ffi::deepseekv41
