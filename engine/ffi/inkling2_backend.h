// Pure-host Inkling 2 Mini (inkling2_loop) backend for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json (IsInkling2Checkpoint) and checkpoint tensors (ValidatePack) fail-closed.
// Dense host checkpoints execute through cpu_forward.h so libcrucible_inkling2_host.so can be tested end-to-end
// through dlopen, crucible_plugin_v1, and the full batch-v1 serve protocol on CPU-only hosts without ROCm.
#pragma once

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../layers/numerics.h"
#include "../model/inkling2/cpu_forward.h"
#include "../model/inkling2/family.h"
#include "../model/inkling2/geometry.h"
#include "../model/inkling2/head_policy.h"
#include "../model/inkling2/mtp_cpu_forward.h"
#include "../model/inkling2/mtp_geometry.h"
#include "../model/inkling2/mtp_pack.h"
#include "../model/inkling2/pack_reader.h"
#include "../model/inkling2/prefix_cache.h"
#include "../model/inkling2/spec_verify.h"
#include "../model/inkling2/state.h"
#include "../runtime/ablate_request.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "backend.h"
#include "plugin_batch_serve.h"

namespace crucible::ffi::inkling2 {

inline constexpr int kInkling2MaxServeStreams = 8;
inline constexpr int kInkling2MaxPrefillRows = 4096;
// Keep the reported workspace grid for admission. Ten 128-row tiles limit the wait for a fast pass.
inline constexpr int kFastPrefillQuantum = 1280;

// The ABI uses -1 for omission. The CLI also accepts zero for the same grid.
inline constexpr int PrefillRows(int requested, bool exact) noexcept {
  return requested > 0 ? requested : (exact ? 256 : 2048);
}
inline constexpr std::string_view kInkling2SessionLabel = "inkling2 session: ";

using crucible::SteadyNowSeconds;

inline int ReadConfigInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("inkling2 plugin: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline crucible::inkling2::Inkling2Geometry SupportedGeometry(int hidden, int layers) {
  for (const auto& g : {crucible::inkling2::kInkling2Mini, crucible::inkling2::kInkling2Tiny}) {
    if (hidden == g.hidden && layers == g.layers) return g;
  }
  throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: unsupported Inkling 2 geometry (hidden=" +
                                       std::to_string(hidden) + ", layers=" + std::to_string(layers) + ")");
}

// Reads hidden_size and num_hidden_layers from DIR/config.json (preferring text_config) and maps to the supported
// compile-time Inkling 2 geometry (kInkling2Mini or kInkling2Tiny). Fails closed on unsupported geometries.
inline crucible::inkling2::Inkling2Geometry ResolveInkling2Geometry(const std::string& dir) {
  std::string text;
  try {
    text = crucible::inkling2::ReadConfigFileBounded(dir + "/config.json");
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
  if (!crucible::inkling2::IsInkling2ConfigText(text)) {
    throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: checkpoint is not model_type \"inkling2_loop\": " + dir);
  }

  int hidden = -1;
  int layers = -1;
  int max_ctx = -1;
  auto parse_dims = [&](st::Scanner& s, bool allow_override) {
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "hidden_size") {
        const int v = ReadConfigInt32(s, "hidden_size");
        if (allow_override || hidden < 0) hidden = v;
      } else if (key == "num_hidden_layers") {
        const int v = ReadConfigInt32(s, "num_hidden_layers");
        if (allow_override || layers < 0) layers = v;
      } else if (key == "model_max_length") {
        const int v = ReadConfigInt32(s, "model_max_length");
        if (allow_override || max_ctx < 0) max_ctx = v;
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
  };

  try {
    st::Scanner s(text, "config.json", /*recover=*/true);
    s.Expect('{');
    while (!s.Peek('}')) {
      const std::string key = s.Str();
      s.Expect(':');
      if (key == "text_config" && s.Peek('{')) {
        parse_dims(s, /*allow_override=*/true);
      } else if (key == "hidden_size") {
        const int v = ReadConfigInt32(s, "hidden_size");
        if (hidden < 0) hidden = v;
      } else if (key == "num_hidden_layers") {
        const int v = ReadConfigInt32(s, "num_hidden_layers");
        if (layers < 0) layers = v;
      } else if (key == "model_max_length") {
        const int v = ReadConfigInt32(s, "model_max_length");
        if (max_ctx < 0) max_ctx = v;
      } else {
        s.Skip();
      }
      s.Separator('}');
    }
    s.Expect('}');
    s.Finish();
  } catch (const Failure&) {
    throw;
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("inkling2 plugin: malformed config.json: ") + e.what());
  }

  auto g = SupportedGeometry(hidden, layers);
  if (max_ctx > 0) {
    if (max_ctx > g.max_context) {
      throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: model_max_length exceeds geometry maximum");
    }
    g.max_context = max_ctx;
  }
  return g;
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  return ffi::ResolveSlotContext(req, session_context, kInkling2SessionLabel);
}

inline void ValidateOpenRequest(const OpenRequest& req, int vocab, int slot_context, int max_route_k) {
  ValidateCommonOpenRequest(req, vocab, slot_context, crucible::inkling2::kInkling2MaxSpecDrafts, max_route_k,
                            kInkling2SessionLabel);
}

inline int SampleInkling2Token(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                               const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  return SampleHostToken("inkling2", row_logits, vocab, opts, penalties, position);
}

inline int ArgMaxLogits(const float* logits, int vocab) {
  crucible::sampling::Options greedy;
  crucible::sampling::PenaltyHistory none;
  return SampleInkling2Token(logits, vocab, greedy, none, 0);
}

// The sidecar is optional. A present sidecar must match the target.
inline std::optional<crucible::inkling2::Inkling2MtpGeometry> TryReadInkling2MtpGeometry(
    st::Checkpoint& ck, const std::string& checkpoint_dir, const crucible::inkling2::Inkling2Geometry& target_geom) {
  // Turbo packs index the draft in the target shards. Never fill a partial
  // indexed draft with tensors from an unrelated sidecar.
  const auto& index = ck.IndexMap();
  const bool indexed = std::any_of(index.begin(), index.end(), [](const auto& entry) {
    const auto& key = entry.first;
    return key == "fuse_weight" || key == "mask_embed" || key == "norm.weight" ||
           key.starts_with("markov_head.") || key.starts_with("layers.");
  });
  if (!indexed) {
    try {
      if (!crucible::inkling2::RegularFileExistsNonBlocking(checkpoint_dir + "/mtp.safetensors")) return std::nullopt;
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_CONFIG, e.what());
    }
    ck.AddFile("mtp.safetensors");
  }

  crucible::inkling2::Inkling2MtpGeometry mg;
  try {
    mg = crucible::inkling2::ParseMtpConfigJson(checkpoint_dir + "/config.json");
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
  if (!crucible::inkling2::ValidateMtpAgainstTarget(mg, target_geom)) {
    throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: mtp_config is incompatible with target geometry");
  }
  return mg;
}

// Both backends report invalid tensor layouts as configuration errors. Keep
// allocations and device uploads outside the validation error boundary.
inline crucible::inkling2::MtpPackSummary ValidateInkling2Draft(
    st::Checkpoint& ck, const crucible::inkling2::Inkling2MtpGeometry& mg) {
  try {
    return crucible::inkling2::ValidateMtpPack(ck, mg);
  } catch (const std::runtime_error& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
}

// Both backends own the phase, history and route per slot. Only Commit advances them.
template <class State>
struct Inkling2Request {
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  sampling::Options sampling_opts;
  sampling::Phase phase;
  sampling::PenaltyHistory penalties;
  State state;
  int generated = 0;
  int last_token = 0;
  bool prefilled = false;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;
  // The tokens and routes of the live KV rows. Empty when the request does not use the prefix cache.
  bool caching = false;
  std::vector<crucible::inkling2::Inkling2CacheRow> kv_rows;
  size_t captured_rows = 0;
  size_t cached_tokens = 0;
  size_t cache_bytes = 0;
  double restore_seconds = 0.0;
  double capture_seconds = 0.0;

  template <class... StateArgs>
  Inkling2Request(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g, int ctx,
                  StateArgs... state_args)
      : id(req_id), slot_generation(gen), req(std::move(r)), sampling_opts(SamplingOptionsFromRequest(req)),
        phase(req.phases.Initial()),
        penalties(sampling::RequestPenalties(req.ids, sampling_opts, req.phases, g.unpadded_vocab)),
        state(g, ctx, state_args...) {
    state.route = RouteFor(phase);
  }

  const sampling::Options& Active() const { return req.phases.Active(sampling_opts, phase); }

  bool AllSamplers(const auto& eligible) const {
    bool all = true;
    // Select one arithmetic path for the whole request. The device rounds the temperature to float,
    // so switching after the reasoning close could disagree with a window that straddles it.
    req.phases.Reachable(sampling_opts, req.phases.Initial(), [&](const auto& opts) { all = all && eligible(opts); });
    return all;
  }

  auto HeadMode(int rows, bool enabled) const {
    using Mode = crucible::inkling2::ForwardLogitsMode;
    auto mode = Mode::kScreenGreedy;
    const bool screen = AllSamplers([&](const sampling::Options& opts) {
      const auto needed = crucible::inkling2::DecodeHeadMode(opts, rows, enabled);
      if (needed == Mode::kScreenSampled) mode = needed;
      return needed != Mode::kAllRows;
    });
    return screen ? mode : Mode::kAllRows;
  }

  // Only matched drafts precede a verified draw. A rejected suffix never changes the live phase.
  auto DrawRows() const {
    return [this, p = phase](size_t row, const float* logits, int vocab) mutable {
      const auto& opts = req.phases.Active(sampling_opts, p);
      const int tok = SampleInkling2Token(logits, vocab, opts, penalties, req.ids.size() + generated + row);
      p = req.phases.Next(p, tok);
      return tok;
    };
  }

  // Device draws run in parallel. Predict each phase from the preceding drafts. Verification
  // discards all rows after the first mismatch, including any padding in a multi-slot pass.
  bool FillVerifyParams(std::span<const int> drafts, int rows, uint64_t* seeds, uint64_t* positions,
                        float* temps) const {
    bool sampled = false;
    auto p = phase;
    for (int i = 0; i < rows; ++i) {
      const auto& opts = req.phases.Active(sampling_opts, p);
      seeds[i] = opts.seed;
      positions[i] = req.ids.size() + generated + i;
      temps[i] = float(opts.temperature);
      sampled |= temps[i] > 0;
      if (size_t(i) < drafts.size()) p = req.phases.Next(p, drafts[size_t(i)]);
    }
    return sampled;
  }

  // One forward per scheduler turn. A restored prefix or a change of route can shorten the pass.
  void PrefillChunk(int max_rows, const auto& forward) {
    const double start = SteadyNowSeconds();
    if (!crucible::NumericsExact()) max_rows = std::min(max_rows, kFastPrefillQuantum);
    const int offset = state.pos;
    const int length = int(req.ids.size());
    const int split = RoutedPrefix();
    const bool prefix = offset < split;
    state.route = RouteFor(prefix ? sampling::Phase::Thinking : phase);
    const int k = state.route.top_k;
    const int limit = k == state.geom.top_k ? max_rows
                                             : crucible::inkling2::Inkling2MaxPrefillRowsForTopK(max_rows, k);
    const int n = std::min(std::max(1, limit), (prefix ? split : length) - offset);
    if (n == length) {
      forward(req.ids, true);
    } else {
      const auto first = req.ids.begin() + offset;
      forward(std::vector<int>(first, first + n), offset + n == length);
    }
    if (state.pos != offset + n) throw std::runtime_error("inkling2: unexpected prefill position");
    AppendRows(std::span<const int>(req.ids).subspan(size_t(offset), size_t(n)));
    state.route = RouteFor(phase);
    prefill_seconds += std::max(0.0, SteadyNowSeconds() - start);
  }

  // The KV rows that a cold prefill of the prompt computes.
  std::vector<crucible::inkling2::Inkling2CacheRow> PromptRows() const {
    const auto current = RouteFor(phase);
    const auto thinking = RouteFor(sampling::Phase::Thinking);
    const size_t split = size_t(std::max(0, RoutedPrefix()));
    std::vector<crucible::inkling2::Inkling2CacheRow> rows;
    rows.reserve(req.ids.size());
    for (const int token : req.ids) rows.push_back({token, rows.size() < split ? thinking : current});
    return rows;
  }

  // Records input tokens whose rows the last pass committed. Call it before Commit moves the route.
  void AppendRows(std::span<const int> tokens) {
    if (!caching) return;
    for (const int token : tokens) kv_rows.push_back({token, state.route});
  }
  void AppendLastToken() { AppendRows({&last_token, 1}); }

  // A finished request needs its verified rows only for the next turn.
  bool KeepsVerifiedRows(const crucible::inkling2::SpecVerifyResult& res) const { return !res.done || caching; }

  // Applies one verified pass. The last token was drawn from the final row and has no row of its own.
  void CommitVerified(const crucible::inkling2::SpecVerifyResult& res, Events& out) {
    AppendLastToken();
    AppendRows(std::span<const int>(res.verified_tokens).first(size_t(res.committed_rows) - 1));
    if (res.proposed > 0) {
      has_draft = true;
      draft_proposed += res.proposed;
      draft_accepted += res.accepted_drafts;
      draft_steps += 1;
    }
    for (const int tok : res.verified_tokens) {
      Commit(tok);
      out.push_back(TokenEvent(*this, tok, state.max_ctx));
    }
  }

  bool Stops(int tok, int eos) const {
    return (req.default_stop && tok == eos) ||
           std::find(req.stop_ids.begin(), req.stop_ids.end(), tok) != req.stop_ids.end();
  }

  Event Done(bool stopped) const {
    Event done = DoneEvent(*this, stopped, state.max_ctx);
    done.has_draft = has_draft;
    done.draft_proposed = draft_proposed;
    done.draft_accepted = draft_accepted;
    done.draft_steps = draft_steps;
    done.cached_tokens = cached_tokens;
    done.cache_bytes = cache_bytes;
    done.restore_seconds = restore_seconds;
    done.capture_seconds = capture_seconds;
    return done;
  }

  bool MaySwitchRoute() const {
    return phase == sampling::Phase::Thinking && req.phases.think_moe_top_k > 0 &&
           state.route.top_k != state.geom.NativeTopK();
  }

  void Commit(int tok) {
    if (penalties.Active()) penalties.Add(tok);
    last_token = tok;
    ++generated;
    phase = req.phases.Next(phase, tok);
    state.route = RouteFor(phase);
  }

 private:
  int RoutedPrefix() const {
    const bool same = RouteFor(sampling::Phase::Thinking).top_k == RouteFor(phase).top_k;
    return same ? 0 : req.phases.think_moe_end;
  }

  crucible::inkling2::Inkling2Route RouteFor(sampling::Phase p) const {
    const auto& g = state.geom;
    const int k = req.phases.RouteK(p, g.top_k, g.NativeTopK());
    // At native k, Eq. 4 and ordinary normalization use the same denominator.
    return {k, k != g.NativeTopK() && req.phases.RouteAlpha(p, g.moe_alpha_norm)};
  }
};

// The prefix cache of one session. The serve loop already gives routed and ablated requests their own tenant. The rows
// and the tenant below keep them apart for direct session callers too.
template <class Snapshot>
class Inkling2SessionCache {
 public:
  explicit Inkling2SessionCache(int cache_mib)
      : entries_(crucible::inkling2::CheckedMulBytes(size_t(std::max(0, cache_mib)), size_t(1) << 20)) {}

  size_t UsedBytes() const noexcept { return entries_.UsedBytes(); }

  // Another slot can publish a snapshot between open and the first pass. Never replace live rows.
  size_t TryRestore(auto& r, const auto& restore) {
    if (r.state.pos != 0) return 0;
    r.caching = entries_.MaxBytes() > 0 && r.req.cache_control != "bypass";
    if (!r.caching || r.req.cache_control != "auto" || !entries_.Size()) return 0;
    const double t0 = SteadyNowSeconds();
    const auto prompt = r.PromptRows();
    const Snapshot* snapshot = entries_.Find(Tenant(r), prompt);
    if (!snapshot) return 0;
    restore(*snapshot);
    r.cached_tokens = r.captured_rows = size_t(r.state.pos);
    r.kv_rows.assign(prompt.begin(), prompt.begin() + r.state.pos);
    r.cache_bytes = entries_.UsedBytes();
    r.restore_seconds = std::max(0.0, SteadyNowSeconds() - t0);
    return r.cached_tokens;
  }

  // True after a prefill or a decode pass added rows that no snapshot of this request holds.
  static bool Wants(const auto& r) {
    return r.caching && r.prefilled && r.kv_rows.size() == size_t(r.state.pos) && r.kv_rows.size() > r.captured_rows;
  }

  // save() returns the snapshot of the current state.
  void Capture(auto& r, size_t snapshot_bytes, int draft_rows, const auto& save) {
    const double t0 = SteadyNowSeconds();
    entries_.Put(Tenant(r), r.kv_rows, snapshot_bytes, draft_rows, r.req.cache_control == "refresh", save,
                 r.req.ids.size());
    r.captured_rows = r.kv_rows.size();
    r.cache_bytes = entries_.UsedBytes();
    r.capture_seconds += std::max(0.0, SteadyNowSeconds() - t0);
  }

 private:
  static StateTenant Tenant(const auto& r) { return r.req.ablate ? AblatedTenant(r.req.tenant) : r.req.tenant; }

  crucible::inkling2::Inkling2PrefixCache<Snapshot> entries_;
};

struct Inkling2HostRequest : Inkling2Request<crucible::inkling2::Inkling2State> {
  std::optional<crucible::inkling2::Inkling2MtpState> mtp_state;

  Inkling2HostRequest(uint64_t req_id, uint64_t gen, OpenRequest r, const crucible::inkling2::Inkling2Geometry& g,
                      int ctx, const crucible::inkling2::Inkling2MtpWeights* mtp_w)
      : Inkling2Request(req_id, gen, std::move(r), g, ctx) {
    if (mtp_w && req.spec > 0 && ctx <= mtp_w->geom.max_context) {
      mtp_state.emplace(mtp_w->geom, ctx);
    }
  }

  crucible::inkling2::Inkling2MtpState* Mtp() { return mtp_state ? &*mtp_state : nullptr; }
};

// The last draw can release the slot. Return its cursor with the events instead of looking up the request again.
class Inkling2Session : public SessionBackend {
 public:
  struct PrefillResult {
    size_t cursor;
    Events events;
    size_t restored = 0;
  };

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int, const PartCallback&) final {
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: interleaved prefill decoders are not supported");
    }
    return PrefillChunk(id).events;
  }

  virtual PrefillResult PrefillChunk(uint64_t id) = 0;
};

class Inkling2HostSession final : public Inkling2Session {
 public:
  Inkling2HostSession(const crucible::inkling2::Inkling2Weights& weights, int slots, int context,
                      std::vector<float>* last_logits,
                      const crucible::inkling2::Inkling2MtpWeights* mtp_weights = nullptr, int cache_mib = 0,
                      int prefill_rows = PrefillRows(0, true))
      : cache_(cache_mib),
        weights_(weights),
        mtp_weights_(mtp_weights),
        info_{slots, context, prefill_rows},
        last_logits_(last_logits) {}

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  size_t CacheBytes() const { return cache_.UsedBytes(); }

  int ActiveSlotMaxContext(uint64_t id) const {
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
    return it->second.state.max_ctx;
  }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "inkling2 host session: all slots are busy");
    }
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, weights_.geom.unpadded_vocab, slot_ctx, weights_.geom.MaxRouteK());
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: duplicate request id");
    }
    const uint64_t gen = next_generation_++;
    auto& r = requests_.try_emplace(id, id, gen, request, weights_.geom, slot_ctx, mtp_weights_).first->second;
    try {
      cache_.TryRestore(r, [&r](const auto& snapshot) { snapshot.Restore(r.state, r.Mtp()); });
    } catch (...) {
      requests_.erase(id);
      throw;
    }
    return {OpenedEvent(id, gen, slot_ctx, r.cached_tokens)};
  }

  PrefillResult PrefillChunk(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
    auto& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request already prefilled");
    }
    bool mutated = false;
    try {
      std::vector<float> logits;
      const size_t restored = cache_.TryRestore(r, [&](const auto& snapshot) {
        mutated = true;
        snapshot.Restore(r.state, r.Mtp());
      });
      r.PrefillChunk(info_.pass_rows, [&](const auto& slice, bool last) {
        const int rows = int(slice.size());
        std::optional<crucible::inkling2::Inkling2TapCollector> taps;
        std::function<void(int, const std::vector<float>&)> on_app_cb;
        if (r.mtp_state) {
          taps.emplace(mtp_weights_->geom, rows);
          on_app_cb = [&](int app, const std::vector<float>& h) { taps->RecordApp(app, h, 0, rows); };
        }
        mutated = true;
        auto output = crucible::inkling2::ForwardTokens(weights_, slice, &r.state, false, on_app_cb);
        if (taps) crucible::inkling2::WarmMtpContext(*mtp_weights_, taps->Data(), rows, r.Mtp());
        if (last) logits = std::move(output);
      });
      const size_t pos = size_t(r.state.pos);
      if (pos < r.req.ids.size()) {
        last_logits_->clear();
        return {pos, {}, restored};
      }
      const int vocab = weights_.geom.unpadded_vocab;
      const float* last_row = logits.data() + logits.size() - vocab;
      last_logits_->assign(last_row, last_row + vocab);
      r.prefilled = true;
      Capture(r);
      return {pos, EmitSampled(r, last_row, vocab), restored};
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    ValidateStepIds(ids);
    Events out;
    const int vocab = weights_.geom.unpadded_vocab;
    std::vector<float> step_logits;
    step_logits.reserve(ids.size() * size_t(vocab));
    bool mutated = false;
    try {
      for (uint64_t id : ids) {
        auto it = requests_.find(id);
        Inkling2HostRequest& r = it->second;
        const double t0 = SteadyNowSeconds();
        mutated = true;
        std::optional<crucible::inkling2::Inkling2TapCollector> taps;
        std::function<void(int, const std::vector<float>&)> on_app_cb;
        if (mtp_weights_ && r.mtp_state) {
          taps.emplace(mtp_weights_->geom, 1);
          on_app_cb = [&](int app_idx, const std::vector<float>& h) { taps->RecordApp(app_idx, h, 0, 1); };
        }
        const auto logits =
            crucible::inkling2::ForwardTokens(weights_, std::vector<int>{r.last_token}, &r.state, false, on_app_cb);
        if (mtp_weights_ && r.mtp_state && taps) {
          crucible::inkling2::WarmMtpContext(*mtp_weights_, taps->Data(), 1, &(*r.mtp_state));
        }
        r.AppendLastToken();
        r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        Events step_events = EmitSampled(r, logits.data(), vocab);
        out.insert(out.end(), step_events.begin(), step_events.end());
      }
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
    *last_logits_ = std::move(step_logits);
    return out;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    ValidateStepIds(ids);
    if (!mtp_weights_) return Step(ids);
    bool any_spec = false;
    for (uint64_t id : ids) {
      const auto& r = requests_.at(id);
      if (r.mtp_state && r.req.spec > 0) {
        any_spec = true;
        break;
      }
    }
    if (!any_spec) return Step(ids);
    Events out;
    std::vector<float> agg_logits;
    agg_logits.reserve(ids.size() * size_t(weights_.geom.unpadded_vocab));
    for (uint64_t id : ids) {
      auto it = requests_.find(id);
      if (it == requests_.end()) continue;
      Events sub = (it->second.mtp_state && it->second.req.spec > 0) ? SpecStep(id) : Step({id});
      agg_logits.insert(agg_logits.end(), last_logits_->begin(), last_logits_->end());
      out.insert(out.end(), sub.begin(), sub.end());
    }
    *last_logits_ = std::move(agg_logits);
    return out;
  }

  Events SpecStep(uint64_t id) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
    Inkling2HostRequest& r = it->second;
    if (!r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request not prefilled");
    }
    if (!mtp_weights_ || !r.mtp_state || r.req.spec <= 0 || r.MaySwitchRoute()) {
      return Step({id});
    }
    if (r.req.spec > crucible::inkling2::kInkling2MaxSpecDrafts) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: spec depth out of range");
    }
    const int remaining = r.req.max_tokens - r.generated;
    const int room_ctx = r.state.max_ctx - r.state.pos;
    if (remaining <= 1 || room_ctx <= 1 || mtp_weights_->geom.block_size > r.mtp_state->max_ctx - r.mtp_state->pos) {
      return Step({id});
    }

    const double t0 = SteadyNowSeconds();
    bool mutated = false;
    try {
      mutated = true;
      auto draw_row = r.DrawRows();
      auto add_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Add(tok);
      };
      auto rem_prov = [&](int tok) {
        if (r.penalties.Active()) r.penalties.Remove(tok);
      };
      auto is_stop = [&](int tok) { return r.Stops(tok, weights_.geom.eos); };
      std::vector<float> tail_logits;
      const crucible::inkling2::SpecVerifyResult res = crucible::inkling2::SpeculativeStepCpu(
          weights_, mtp_weights_, r.state, &(*r.mtp_state), r.last_token, r.req.spec, remaining,
          /*bf16_act_rounding=*/false, draw_row, add_prov, rem_prov, is_stop, &tail_logits);
      r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
      *last_logits_ = std::move(tail_logits);

      Events out;
      r.CommitVerified(res, out);
      if (res.done) Finish(r, res.stopped, out);
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override {}

  void Close(uint64_t id) override {
    // The node frees the slot also when the capture throws.
    auto node = requests_.extract(id);
    if (!node.empty()) Capture(node.mapped());
  }

 private:
  void ValidateStepIds(const std::vector<uint64_t>& ids) const {
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: empty step request_ids");
    std::set<uint64_t> seen;
    for (uint64_t id : ids) {
      if (!seen.insert(id).second) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: duplicate request id in step");
      }
      auto it = requests_.find(id);
      if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
      if (!it->second.prefilled) {
        throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request not prefilled");
      }
    }
  }

  void Capture(Inkling2HostRequest& r) {
    using Snapshot = crucible::inkling2::Inkling2HostSnapshot;
    if (poisoned_ || !cache_.Wants(r)) return;
    const auto* mtp = r.Mtp();
    cache_.Capture(r, Snapshot::Bytes(r.state, mtp), mtp ? mtp->pos : 0,
                   [&] { return std::optional(Snapshot::Save(r.state, mtp)); });
  }

  void Finish(Inkling2HostRequest& r, bool stopped, Events& out) {
    Capture(r);
    out.push_back(r.Done(stopped));
    requests_.erase(r.id);
  }

  Events EmitSampled(Inkling2HostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Finish(r, /*stopped=*/false, out);
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = SampleInkling2Token(row_logits, vocab, r.Active(), r.penalties, draw_pos);
    r.Commit(tok);
    out.push_back(TokenEvent(r, tok, r.state.max_ctx));
    const bool stopped = r.Stops(tok, weights_.geom.eos);
    if (stopped || r.generated >= r.req.max_tokens) Finish(r, stopped, out);
    return out;
  }

  Inkling2SessionCache<crucible::inkling2::Inkling2HostSnapshot> cache_;
  const crucible::inkling2::Inkling2Weights& weights_;
  const crucible::inkling2::Inkling2MtpWeights* mtp_weights_ = nullptr;
  SessionInfo info_;
  std::vector<float>* last_logits_ = nullptr;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  std::map<uint64_t, Inkling2HostRequest> requests_;
};

class Inkling2HostEngine final : public EngineBackend {
 public:
  explicit Inkling2HostEngine(const LoadConfig& config) {
    geom_ = ResolveInkling2Geometry(config.checkpoint);
    if (config.context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 plugin: requested context must be positive, got " + std::to_string(config.context));
    }
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 plugin: requested context " + std::to_string(ctx) + " exceeds maximum " +
                        std::to_string(geom_.max_context));
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      summary_ = crucible::inkling2::ValidatePack(ck, geom_);
      if (summary_.format == crucible::inkling2::PackFormat::kDenseBf16) {
        dense_weights_ = std::make_unique<crucible::inkling2::Inkling2Weights>(
            crucible::inkling2::LoadDenseWeights(ck, geom_));
      }
      if (auto mg = TryReadInkling2MtpGeometry(ck, config.checkpoint, geom_)) {
        const auto draft = ValidateInkling2Draft(ck, *mg);
        if (dense_weights_ && draft.format == crucible::inkling2::PackFormat::kDenseBf16) {
          mtp_weights_ = std::make_unique<crucible::inkling2::Inkling2MtpWeights>(
              crucible::inkling2::LoadMtpFloatWeights(ck, *mg, draft));
        }
      }
    } catch (const Failure&) {
      throw;
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& e) {
      throw Failure(CRUCIBLE_E_ENGINE, e.what());
    }
    info_.vocab = geom_.unpadded_vocab;
    info_.context = ctx;
    info_.prefill_rows = PrefillRows(config.prefill_rows, /*exact=*/true);
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (!dense_weights_) {
      throw Failure(CRUCIBLE_E_CONFIG,
                    "inkling2 host plugin: EXL3/block-FP checkpoints require the HIP GPU build of libcrucible_inkling2.so");
    }
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<Inkling2HostSession>(*dense_weights_, slots, info_.context, &last_logits_,
                                                 mtp_weights_.get(), config.cache_mib, info_.prefill_rows);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  crucible::inkling2::Inkling2Geometry geom_;
  crucible::inkling2::PackSummary summary_;
  std::unique_ptr<crucible::inkling2::Inkling2Weights> dense_weights_;
  std::unique_ptr<crucible::inkling2::Inkling2MtpWeights> mtp_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

inline constexpr std::string_view kInkling2UnsupportedFields[] = {
    "images", "constraint", "constraint_from", "top_logprobs", "ablate_id", "loop_passes", "loop_id", "lora_ids", "steer_ids"};

inline constexpr PluginServeCaps kInkling2ServeCaps{
    .family = "inkling2",
    .arch = "inkling2_loop",
    .request = {.label = "inkling2 serve: ", .max_spec = 16, .ablate = true, .unsupported = kInkling2UnsupportedFields},
    .derive_ablate_in_serve = true,
    .derive_phase_in_serve = true,
    .unnamed_op = ""};

inline OpenRequest ParseInkling2ServeRequest(std::string_view json_obj, int vocab,
                                             int max_route_k = crucible::inkling2::kInkling2Mini.MaxRouteK()) {
  return ParsePluginOpenRequest(kInkling2ServeCaps, json_obj, vocab, max_route_k,
                                [](const std::string&, st::Scanner&, auto&) { return false; });
}

class Inkling2HostServe final : public PluginBatchServe<Inkling2HostServe> {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, const std::string&, bool)>;
  static constexpr const PluginServeCaps& kCaps = kInkling2ServeCaps;

  Inkling2HostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : PluginBatchServe(std::move(sink)) {
    constexpr int kMaxContext = crucible::inkling2::kInkling2Mini.max_context;
    constexpr CommonServeLimits kLimits{.max_context = kMaxContext,
                                        .max_streams = kInkling2MaxServeStreams,
                                        .max_short_streams = kInkling2MaxServeStreams,
                                        .max_prefill = kInkling2MaxPrefillRows};
    PluginServeStart start;
    start.load.checkpoint = config.checkpoint;
    ServeArgs args(kCaps.family, config.args);
    while (args.Next()) {
      if (args.Is("--conversation-cache-mib") || args.Is("--cache-mib")) {
        start.session.cache_mib = args.Int(0, kServeMaxCacheMib);
      } else if (!ParseCommonServeFlag(args, kLimits, start)) {
        // This family ignores a flag that it does not know.
        ParseDraftServeFlag(args, kCaps.family, bool(factory), start);
      }
    }
    if (start.draft_tree && (start.draft_dir.empty() || start.streams != 1)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2: --dflash-tree requires --dflash and --streams 1");
    }
    CheckShortStreams(kCaps.family, start, "strictly less than --streams");
    start.session.slots = start.streams;
    StartEngine(
        [&]() -> std::unique_ptr<EngineBackend> {
          if (factory) return factory(start.load, start.draft_dir, start.draft_tree);
          return std::make_unique<Inkling2HostEngine>(start.load);
        },
        start.session, [](const EngineInfo&) {});
    max_route_k_ = SupportedGeometry(info_.hidden, info_.layers).MaxRouteK();
    CheckShortContext(kCaps.family, start, info_.context, "below --ctx");
    const auto contexts = SplitSlotContexts(start, info_.context);
    slots_ = SlotTable(contexts);
    Emit(FormatReadyHead(kCaps, info_, info_.context, contexts) + (info_.ablate_request ? R"(,"ablate_request":1)" : "") +
         R"(,"output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":)" + std::to_string(max_route_k_) +
         R"(,"ping":true,"cache_tail":false)" + FormatReadyTail(kCaps, info_));
  }

 private:
  friend class PluginBatchServe<Inkling2HostServe>;

  static void ParseCommand(std::string_view line, BatchEnvelope& cmd) {
    cmd = ParseStrictBatchEnvelope(line, {.label = kCaps.request.label,
                                          .max_ids = kInkling2MaxServeStreams,
                                          .max_every = 47,
                                          .every_text = "prefill interval must be 1 to 47 layers"});
  }
  PlainOpen ParseOpen(std::string_view json) const {
    return {ParseInkling2ServeRequest(json, info_.vocab, max_route_k_)};
  }
  void ValidateOpen(const OpenRequest& req) const {
    ValidateOpenRequest(req, info_.vocab, req.slot_context, max_route_k_);
  }

  Events PrefillSession(uint64_t id, size_t prompt, std::optional<size_t>& cursor) {
    // A factory can supply a generic backend that completes the prompt in one call.
    auto* session = dynamic_cast<Inkling2Session*>(session_.get());
    if (!session) return PluginBatchServe::PrefillSession(id, prompt, cursor);
    auto result = session->PrefillChunk(id);
    cursor = result.cursor;
    prefill_restored_ = result.restored;
    return std::move(result.events);
  }

  int max_route_k_ = 0;
};

}  // namespace crucible::ffi::inkling2
