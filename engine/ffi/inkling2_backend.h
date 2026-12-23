// Pure-host Inkling 2 Mini (inkling2_loop) backend for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json (IsInkling2Checkpoint) and checkpoint tensors (ValidatePack) fail-closed.
// Dense host checkpoints execute through cpu_forward.h so libcrucible_inkling2_host.so can be tested end-to-end
// through dlopen, crucible_plugin_v1, and the full batch-v1 serve protocol on CPU-only hosts without ROCm.
#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
#include "../model/inkling2/cpu_forward.h"
#include "../model/inkling2/family.h"
#include "../model/inkling2/geometry.h"
#include "../model/inkling2/head_policy.h"
#include "../model/inkling2/mtp_cpu_forward.h"
#include "../model/inkling2/mtp_geometry.h"
#include "../model/inkling2/mtp_pack.h"
#include "../model/inkling2/pack_reader.h"
#include "../model/inkling2/spec_verify.h"
#include "../model/inkling2/state.h"
#include "../runtime/ablate_request.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "../serve/phase_protocol.h"
#include "backend.h"

namespace crucible::ffi::inkling2 {

inline constexpr int kInkling2MaxServeStreams = 8;
inline constexpr int kInkling2MaxPrefillRows = 4096;
inline constexpr int kInkling2ServeLineBytes = 16 * 1024 * 1024;

inline double SteadyNowSeconds() noexcept {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

inline std::string JsonQuoteServe(std::string_view value) {
  std::string out = "\"";
  out.reserve(value.size() + 2);
  for (unsigned char c : value) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += char(c);
    } else if (c < 32) {
      char escaped[7];
      std::snprintf(escaped, sizeof(escaped), "\\u%04x", c);
      out += escaped;
    } else {
      out += char(c);
    }
  }
  out += '"';
  return out;
}

inline int ReadConfigInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("inkling2 plugin: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline int ReadServeInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("inkling2 serve: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline std::vector<int> ReadServeIntArray(st::Scanner& s, const char* field) {
  const auto wide = s.IntArray();
  std::vector<int> out;
  out.reserve(wide.size());
  for (int64_t v : wide) {
    if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("inkling2 serve: ") + field + " entry exceeds 32-bit integer range");
    }
    out.push_back(static_cast<int>(v));
  }
  return out;
}

inline int ParseStrictIntArg(std::string_view sv, int min_v, int max_v, const char* flag_name) {
  if (sv.empty()) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("inkling2 serve: empty value for ") + flag_name);
  }
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || value < min_v || value > max_v) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string("inkling2 serve: invalid ") + flag_name + " value (expected " +
                         std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return value;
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
  if (!crucible::inkling2::IsInkling2Checkpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: checkpoint is not model_type \"inkling2_loop\": " + dir);
  }
  std::ifstream f(dir + "/config.json", std::ios::binary);
  if (!f) throw Failure(CRUCIBLE_E_CONFIG, "inkling2 plugin: cannot open config.json in " + dir);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string text = ss.str();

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

inline crucible::sampling::Options SamplingOptionsFromRequest(const OpenRequest& req) {
  crucible::sampling::Options o;
  o.temperature = req.temperature;
  o.top_k = req.top_k;
  o.top_p = req.top_p;
  o.min_p = req.min_p;
  o.seed = req.seed;
  o.presence_penalty = req.presence_penalty;
  o.frequency_penalty = req.frequency_penalty;
  o.repetition_penalty = req.repetition_penalty;
  o.penalty_prompt = req.penalty_prompt;
  return o;
}

inline int ResolveSlotContext(const OpenRequest& req, int session_context) {
  if (req.slot_context == 0) return session_context;
  if (req.slot_context < 0 || req.slot_context > session_context) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                  "inkling2 session: requested slot_context out of range");
  }
  return req.slot_context;
}

inline void ValidateOpenRequest(const OpenRequest& req, int vocab, int slot_context, int max_route_k) {
  if (slot_context <= 0 || vocab <= 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: invalid session geometry");
  }
  if (req.ids.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: prompt ids must be non-empty");
  }
  if (req.max_tokens < 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: max_tokens must be nonnegative");
  }
  if (req.spec < 0 || req.spec > crucible::inkling2::kInkling2MaxSpecDrafts) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: spec depth out of range");
  }
  const uint64_t prompt_len = uint64_t(req.ids.size());
  const uint64_t need = req.max_tokens > 0 ? (prompt_len + uint64_t(req.max_tokens) - 1u) : prompt_len;
  if (prompt_len > uint64_t(slot_context) || need > uint64_t(slot_context)) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: prompt and max_tokens exceed slot context");
  }
  for (int tok : req.ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: prompt token id out of vocabulary range");
    }
  }
  for (int tok : req.stop_ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: stop token id out of vocabulary range");
    }
  }
  const crucible::sampling::Options opts = SamplingOptionsFromRequest(req);
  if (const std::string err = opts.Error(vocab); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: " + err);
  }
  if (const std::string err = req.phases.Error(vocab, max_route_k); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: " + err);
  }
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: think_moe_end exceeds prompt length");
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 session: penalty_prompt exceeds prompt length");
  }
}

// Exact Crucible sampling draw matching engine/runtime/sampling.h and sampling_penalty.h.
// Zero-allocation fast path for greedy unpenalized draws with identical NaN/+Inf rejection and lower-ID tie-break.
inline int SampleInkling2Token(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                               const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  if (!row_logits || vocab <= 0) {
    throw std::invalid_argument("inkling2 sampling: empty logits row");
  }
  if (!opts.HostDraw()) {
    bool found = false;
    int best_tok = 0;
    float best_val = 0.0f;
    for (int i = 0; i < vocab; ++i) {
      const float v = row_logits[i];
      if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("nonfinite model logits");
      }
      if (!std::isfinite(v)) continue;
      if (!found || v > best_val) {
        found = true;
        best_val = v;
        best_tok = i;
      }
    }
    if (!found) throw std::invalid_argument("model logits have no finite value");
    return best_tok;
  }
  return crucible::sampling::Draw(std::span<const float>(row_logits, size_t(vocab)), opts, penalties, position);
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
    if (!std::ifstream(checkpoint_dir + "/mtp.safetensors", std::ios::binary)) return std::nullopt;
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

  // A continuation can replay a routed prefix before the current (native) phase. The
  // closing delimiter itself belongs to the native pass. Keep the stock grid when k is native.
  void PrefillChunks(int max_rows, const auto& forward) {
    const auto current = RouteFor(phase);
    const auto thinking = RouteFor(sampling::Phase::Thinking);
    const int split = thinking.top_k == current.top_k ? 0 : req.phases.think_moe_end;
    const int length = int(req.ids.size());
    for (int offset = 0; offset < length;) {
      const bool prefix = offset < split;
      state.route = prefix ? thinking : current;
      const int k = state.route.top_k;
      const int limit = k == state.geom.top_k ? max_rows
                                               : crucible::inkling2::Inkling2MaxPrefillRowsForTopK(max_rows, k);
      const int n = std::min(std::max(1, limit), (prefix ? split : length) - offset);
      if (n == length) {
        forward(req.ids, 0, true);
      } else {
        const auto first = req.ids.begin() + offset;
        forward(std::vector<int>(first, first + n), offset, offset + n == length);
      }
      offset += n;
    }
    state.route = current;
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
  crucible::inkling2::Inkling2Route RouteFor(sampling::Phase p) const {
    const auto& g = state.geom;
    const int k = req.phases.RouteK(p, g.top_k, g.NativeTopK());
    // At native k, Eq. 4 and ordinary normalization use the same denominator.
    return {k, k != g.NativeTopK() && req.phases.RouteAlpha(p, g.moe_alpha_norm)};
  }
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
};

class Inkling2HostSession final : public SessionBackend {
 public:
  Inkling2HostSession(const crucible::inkling2::Inkling2Weights& weights, int slots, int context,
                      std::vector<float>* last_logits,
                      const crucible::inkling2::Inkling2MtpWeights* mtp_weights = nullptr)
      : weights_(weights),
        mtp_weights_(mtp_weights),
        info_{slots, context, /*pass_rows=*/1},
        last_logits_(last_logits) {}

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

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
    requests_.try_emplace(id, id, gen, request, weights_.geom, slot_ctx, mtp_weights_);
    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = 0;
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int /*every*/,
                 const PartCallback& /*part*/) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "inkling2 host session: session is poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "inkling2 host session: interleaved prefill decoders are not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: unknown request");
    Inkling2HostRequest& r = it->second;
    if (r.prefilled) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 host session: request already prefilled");
    }
    const double t0 = SteadyNowSeconds();
    bool mutated = false;
    try {
      mutated = true;
      std::optional<crucible::inkling2::Inkling2TapCollector> taps;
      if (mtp_weights_ && r.mtp_state) taps.emplace(mtp_weights_->geom, int(r.req.ids.size()));
      std::vector<float> logits;
      r.PrefillChunks(int(r.req.ids.size()), [&](const auto& slice, int offset, bool last) {
        std::function<void(int, const std::vector<float>&)> on_app_cb;
        if (taps) {
          on_app_cb = [&](int app_idx, const std::vector<float>& h) {
            taps->RecordApp(app_idx, h, offset, int(slice.size()));
          };
        }
        auto rows = crucible::inkling2::ForwardTokens(weights_, slice, &r.state, false, on_app_cb);
        if (last) logits = std::move(rows);
      });
      if (mtp_weights_ && r.mtp_state && taps) {
        crucible::inkling2::WarmMtpContext(*mtp_weights_, taps->Data(), int(r.req.ids.size()), &(*r.mtp_state));
      }
      r.prefill_seconds = std::max(0.0, SteadyNowSeconds() - t0);
      const int vocab = weights_.geom.unpadded_vocab;
      const float* last_row = logits.data() + logits.size() - vocab;
      last_logits_->assign(last_row, last_row + vocab);
      r.prefilled = true;
      return EmitSampled(r, last_row, vocab);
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
      auto is_stop = [&](int tok) -> bool {
        const bool hit_eos = r.req.default_stop && tok == weights_.geom.eos;
        const bool hit_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
        return hit_eos || hit_id;
      };
      std::vector<float> tail_logits;
      const crucible::inkling2::SpecVerifyResult res = crucible::inkling2::SpeculativeStepCpu(
          weights_, mtp_weights_, r.state, &(*r.mtp_state), r.last_token, r.req.spec, remaining,
          /*bf16_act_rounding=*/false, draw_row, add_prov, rem_prov, is_stop, &tail_logits);
      r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
      *last_logits_ = std::move(tail_logits);

      if (res.proposed > 0) {
        r.has_draft = true;
        r.draft_proposed += res.proposed;
        r.draft_accepted += res.accepted_drafts;
        r.draft_steps += 1;
      }

      Events out;
      out.reserve(res.verified_tokens.size() + (res.done ? 1 : 0));
      for (int tok : res.verified_tokens) {
        r.Commit(tok);
        Event tok_ev;
        tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
        tok_ev.request_id = r.id;
        tok_ev.slot_generation = r.slot_generation;
        tok_ev.token = tok;
        tok_ev.prompt_tokens = r.req.ids.size();
        tok_ev.completion_tokens = uint64_t(r.generated);
        tok_ev.slot_context = r.state.max_ctx;
        out.push_back(tok_ev);
      }
      if (res.done) {
        Event done;
        done.kind = CRUCIBLE_EVENT_DONE;
        done.request_id = r.id;
        done.slot_generation = r.slot_generation;
        done.stopped = res.stopped;
        done.prompt_tokens = r.req.ids.size();
        done.completion_tokens = uint64_t(r.generated);
        done.slot_context = r.state.max_ctx;
        done.prefill_seconds = r.prefill_seconds;
        done.decode_seconds = r.decode_seconds;
        done.has_draft = r.has_draft;
        done.draft_proposed = r.draft_proposed;
        done.draft_accepted = r.draft_accepted;
        done.draft_steps = r.draft_steps;
        out.push_back(done);
        requests_.erase(r.id);
      }
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  void Settle() override {}

  void Close(uint64_t id) override { requests_.erase(id); }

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

  Events EmitSampled(Inkling2HostRequest& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.stopped = false;
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = SampleInkling2Token(row_logits, vocab, r.Active(), r.penalties, draw_pos);
    r.Commit(tok);
    const bool hit_default_eos = r.req.default_stop && tok == weights_.geom.eos;
    const bool hit_stop_id = std::find(r.req.stop_ids.begin(), r.req.stop_ids.end(), tok) != r.req.stop_ids.end();
    const bool stopped = hit_default_eos || hit_stop_id;

    Event tok_ev;
    tok_ev.kind = CRUCIBLE_EVENT_TOKEN;
    tok_ev.request_id = r.id;
    tok_ev.slot_generation = r.slot_generation;
    tok_ev.token = tok;
    tok_ev.prompt_tokens = r.req.ids.size();
    tok_ev.completion_tokens = uint64_t(r.generated);
    tok_ev.slot_context = r.state.max_ctx;
    out.push_back(tok_ev);

    if (stopped || r.generated >= r.req.max_tokens) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.stopped = stopped;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = uint64_t(r.generated);
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.has_draft = r.has_draft;
      done.draft_proposed = r.draft_proposed;
      done.draft_accepted = r.draft_accepted;
      done.draft_steps = r.draft_steps;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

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
    info_.prefill_rows = config.prefill_rows >= 0 ? config.prefill_rows : 256;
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
                                                 mtp_weights_.get());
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

// Parsed batch-v1 serve command for Inkling2HostServe.
struct Inkling2ServeCommand {
  std::string op;
  uint64_t request_id = 0;
  std::vector<uint64_t> request_ids;
  int every = 0;
  std::optional<OpenRequest> open_req;
  std::optional<std::string> open_error;  // recoverable open refusal from request parsing
};

inline bool IsValidTenantHex64(std::string_view sv) noexcept {
  if (sv.size() != 64) return false;
  for (unsigned char c : sv) {
    const bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    if (!hex) return false;
  }
  return true;
}

inline OpenRequest ParseInkling2ServeRequest(std::string_view json_obj, int vocab,
                                             int max_route_k = crucible::inkling2::kInkling2Mini.MaxRouteK()) {
  st::Scanner s(json_obj, "inkling2-request", /*recover=*/true);
  crucible::PhaseParser phases;
  OpenRequest req;
  req.max_tokens = 32;
  req.default_stop = true;
  std::set<std::string> fields;
  bool saw_tenant = false;
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second && key != "tenant") {
      throw std::runtime_error("duplicate request field: " + key);
    }
    s.Expect(':');
    if (key == "ids") {
      req.ids = ReadServeIntArray(s, "ids");
    } else if (key == "max_tokens") {
      req.max_tokens = ReadServeInt32(s, "max_tokens");
    } else if (key == "spec") {
      req.spec = ReadServeInt32(s, "spec");
      if (req.spec < 0 || req.spec > 16) throw std::runtime_error("spec must be in [0, 16]");
    } else if (key == "stop_ids") {
      req.default_stop = false;
      req.stop_ids = ReadServeIntArray(s, "stop_ids");
    } else if (key == "temperature") {
      req.temperature = s.Real();
    } else if (key == "top_k") {
      req.top_k = ReadServeInt32(s, "top_k");
    } else if (key == "top_p") {
      req.top_p = s.Real();
    } else if (key == "min_p") {
      req.min_p = s.Real();
    } else if (key == "seed") {
      req.seed = s.Uint();
    } else if (key == "presence_penalty") {
      req.presence_penalty = s.Real();
    } else if (key == "frequency_penalty") {
      req.frequency_penalty = s.Real();
    } else if (key == "repetition_penalty") {
      req.repetition_penalty = s.Real();
    } else if (key == "penalty_prompt") {
      req.penalty_prompt = ReadServeInt32(s, "penalty_prompt");
    } else if (key == "cache_control") {
      const std::string v = s.Str();
      if (v != "auto" && v != "bypass" && v != "refresh") {
        throw std::runtime_error("cache_control must be auto, bypass, or refresh");
      }
    } else if (key == "cache_tail") {
      const std::string v = s.Str();
      if (v != "auto" && v != "guard") throw std::runtime_error("cache_tail must be auto or guard");
    } else if (key == "cache_prefix_tokens" || key == "shared_prefix_tokens") {
      const int v = ReadServeInt32(s, key.c_str());
      if (v < 0) throw std::runtime_error(key + " must be nonnegative");
    } else if (key == "draft_q") {
      (void)s.Real();
    } else if (key == "draft_head" || key == "rope") {
      (void)s.Str();
    } else if (key == "mtp_prefix" || key == "draft_adapt" || key == "lookup" || key == "lookup_min" ||
               key == "draft_detail") {
      (void)ReadServeInt32(s, key.c_str());
    } else if (key == "tenant") {
      if (saw_tenant || !s.Peek('"')) {
        s.Skip();
        throw std::runtime_error("tenant must be 64 hex characters");
      }
      saw_tenant = true;
      const auto parsed = crucible::ParseTenantHex(s.Str());
      if (!parsed) throw std::runtime_error("tenant must be 64 hex characters");
      req.tenant = *parsed;
    } else if (key == "ablate") {
      const int v = ReadServeInt32(s, "ablate");
      if (v != 0 && v != 1) throw std::runtime_error("ablate must be 0 or 1");
      if (v == 1 && !crucible::AblateRequestMode()) {
        throw std::runtime_error("ablate requires CRUCIBLE_ABLATE_MODE=request");
      }
      req.ablate = (v == 1);
    } else if (phases.Read(key, s)) {
    } else if (key == "images" || key == "constraint" || key == "constraint_from" || key == "top_logprobs" ||
               key == "ablate_id" || key == "loop_passes" || key == "loop_id" || key == "lora_ids" ||
               key == "steer_ids") {
      s.Skip();
      throw std::runtime_error("inkling2 serve: request feature \"" + key + "\" is not supported");
    } else {
      throw std::runtime_error("inkling2 serve: unknown request field \"" + key + "\"");
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (req.max_tokens <= 0) {
    throw std::runtime_error("inkling2 serve: max_tokens must be positive");
  }
  const auto base = SamplingOptionsFromRequest(req);
  if (const std::string err = base.Error(vocab); !err.empty()) throw std::runtime_error(err);
  phases.Apply(req.phases, base, vocab, max_route_k);
  if (req.phases.think_moe_end > int64_t(req.ids.size())) {
    throw std::runtime_error("think_moe_end exceeds prompt length");
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  }
  if (req.ablate) req.tenant = crucible::AblatedTenant(req.tenant);
  req.tenant = crucible::PhaseTenant(req.tenant, req.phases);
  return req;
}

inline Inkling2ServeCommand ParseInkling2BatchCommand(std::string_view line, int vocab,
                                                      int max_route_k = crucible::inkling2::kInkling2Mini.MaxRouteK()) {
  Inkling2ServeCommand cmd;
  std::set<std::string> fields;
  std::string raw_request;
  bool has_request = false;
  st::Scanner s(line, "batch-cmd", /*recover=*/true);
  s.Expect('{');
  while (!s.Peek('}')) {
    const std::string key = s.Str();
    if (!fields.insert(key).second) throw std::runtime_error("duplicate batch command field");
    s.Expect(':');
    if (key == "op") {
      cmd.op = s.Str();
    } else if (key == "cmd") {
      if (cmd.op.empty()) cmd.op = s.Str();
      else (void)s.Str();
    } else if (key == "request_id") {
      cmd.request_id = s.Uint();
    } else if (key == "every") {
      const uint64_t ev = s.Uint();
      if (ev < 1 || ev > 47) throw std::runtime_error("prefill interval must be 1 to 47 layers");
      cmd.every = int(ev);
    } else if (key == "request") {
      const size_t start = s.pos();
      s.Skip();
      raw_request = std::string(line.substr(start, s.pos() - start));
      has_request = true;
    } else if (key == "request_ids") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (cmd.request_ids.size() >= size_t(kInkling2MaxServeStreams)) {
          throw std::runtime_error("batch command exceeds maximum streams");
        }
        cmd.request_ids.push_back(s.Uint());
        s.Separator(']');
      }
      s.Expect(']');
    } else {
      throw std::runtime_error("unknown batch command field: " + key);
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();

  if (cmd.op == "open") {
    if (fields != std::set<std::string>{"op", "request_id", "request"} || cmd.request_id == 0 || !has_request) {
      throw std::runtime_error("open requires a positive request_id and request object");
    }
    try {
      cmd.open_req = ParseInkling2ServeRequest(raw_request, vocab, max_route_k);
    } catch (const std::exception& e) {
      cmd.open_error = e.what();
    }
  } else if (cmd.op == "step" || cmd.op == "verify_step") {
    const auto& ids = cmd.request_ids;
    if (fields != std::set<std::string>{"op", "request_ids"} || ids.empty() ||
        std::set<uint64_t>(ids.begin(), ids.end()).size() != ids.size() ||
        std::find(ids.begin(), ids.end(), 0) != ids.end()) {
      throw std::runtime_error("step and verify_step require unique positive request_ids");
    }
  } else if (cmd.op == "prefill" && fields.contains("request_ids")) {
    if (fields != std::set<std::string>{"op", "request_id", "request_ids", "every"} || cmd.request_id == 0 ||
        cmd.request_ids.empty()) {
      throw std::runtime_error("invalid interleaved prefill command");
    }
  } else if (cmd.op == "prefill" || cmd.op == "close" || cmd.op == "spec_step") {
    if (fields != std::set<std::string>{"op", "request_id"} || cmd.request_id == 0) {
      throw std::runtime_error(cmd.op + " requires a positive request_id");
    }
  } else if (cmd.op == "ping" || cmd.op == "shutdown") {
    if (fields.size() != 1) throw std::runtime_error(cmd.op + " takes no extra fields");
  } else {
    throw std::runtime_error("inkling2 serve: unsupported batch op \"" + cmd.op + "\"");
  }
  return cmd;
}

inline std::string FormatBatchEventJson(const Event& ev, int slot_context_override) {
  const auto id = static_cast<unsigned long long>(ev.request_id);
  const auto gen = static_cast<unsigned long long>(ev.slot_generation);
  const int ctx = slot_context_override > 0 ? slot_context_override : ev.slot_context;
  if (ev.kind == CRUCIBLE_EVENT_OPENED) {
    return "{\"event\":\"opened\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"slot_context\":" + std::to_string(ctx) +
           ",\"cached_tokens\":" + std::to_string(static_cast<unsigned long long>(ev.cached_tokens)) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_TOKEN) {
    return "{\"event\":\"token\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) + ",\"id\":" + std::to_string(ev.token) + "}";
  }
  if (ev.kind == CRUCIBLE_EVENT_DONE) {
    const unsigned long long pt = static_cast<unsigned long long>(ev.prompt_tokens);
    const unsigned long long ct = static_cast<unsigned long long>(ev.completion_tokens);
    const unsigned long long cached = static_cast<unsigned long long>(ev.cached_tokens);
    const unsigned long long prefill_toks = pt >= cached ? (pt - cached) : 0ull;
    char pf_s[64];
    char dc_s[64];
    std::snprintf(pf_s, sizeof(pf_s), "%.9f", std::isfinite(ev.prefill_seconds) ? std::max(0.0, ev.prefill_seconds) : 0.0);
    std::snprintf(dc_s, sizeof(dc_s), "%.9f", std::isfinite(ev.decode_seconds) ? std::max(0.0, ev.decode_seconds) : 0.0);
    std::string out;
    out.reserve(512);
    out += "{\"event\":\"done\",\"request_id\":";
    out += std::to_string(id);
    out += ",\"slot_generation\":";
    out += std::to_string(gen);
    out += ",\"prompt_tokens\":";
    out += std::to_string(pt);
    out += ",\"completion_tokens\":";
    out += std::to_string(ct);
    out += ",\"finish_reason\":\"";
    out += (ev.stopped ? "stop" : "length");
    out += "\",\"prefill_seconds\":";
    out += pf_s;
    out += ",\"decode_seconds\":";
    out += dc_s;
    out += ",\"cache_hit\":";
    out += (cached ? "true" : "false");
    out += ",\"cached_tokens\":";
    out += std::to_string(cached);
    out += ",\"prefill_tokens\":";
    out += std::to_string(prefill_toks);
    out += ",\"cache_bytes\":0,\"restore_seconds\":0.000000000,\"capture_seconds\":0.000000000,\"slot_context\":";
    out += std::to_string(ctx);
    if (ev.has_draft) {
      out += ",\"draft_proposed\":";
      out += std::to_string(ev.draft_proposed);
      out += ",\"draft_accepted\":";
      out += std::to_string(ev.draft_accepted);
      out += ",\"spec_steps\":";
      out += std::to_string(ev.draft_steps);
    }
    out += "}";
    return out;
  }
  return "{\"event\":\"error\",\"request_id\":" + std::to_string(id) + ",\"slot_generation\":" + std::to_string(gen) +
         ",\"error\":" + JsonQuoteServe(ev.message) + ",\"recoverable\":true}";
}

inline std::string FormatBatchEndJson(const std::string& op, std::optional<size_t> cursor, double engine_s) {
  char sec[64];
  std::snprintf(sec, sizeof(sec), "%.6f", std::max(0.0, engine_s));
  std::string out = "{\"event\":\"batch_end\",\"op\":" + JsonQuoteServe(op);
  if (cursor) out += ",\"cursor\":" + std::to_string(*cursor);
  out += ",\"engine_s\":";
  out += sec;
  out += "}";
  return out;
}

class Inkling2HostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, const std::string&, bool)>;

  Inkling2HostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : sink_(std::move(sink)) {
    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    std::string draft_path;
    bool tree = false;
    lc.prefill_rows = -1;
    int short_streams = 0;
    int short_ctx = 0;
    for (size_t i = 0; i < config.args.size(); ++i) {
      const std::string& flag = config.args[i];
      auto require_val = [&](const char* name) -> std::string_view {
        if (i + 1 >= config.args.size()) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("inkling2 serve: missing value for ") + name);
        }
        return config.args[++i];
      };
      if (flag == "--ctx") {
        lc.context = ParseStrictIntArg(require_val("--ctx"), 1, crucible::inkling2::kInkling2Mini.max_context, "--ctx");
      } else if (flag == "--streams") {
        streams_ = ParseStrictIntArg(require_val("--streams"), 1, kInkling2MaxServeStreams, "--streams");
      } else if (flag == "--dflash-tree") {
        tree = true;
      } else if (flag == "--dflash") {
        const auto path = require_val("--dflash");
        if (!factory || !draft_path.empty() || path.empty() || path.starts_with("--") || path.size() > 4096 ||
            std::any_of(path.begin(), path.end(), [](unsigned char c) { return c < 32 || c == 127; })) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                           "inkling2: --dflash requires one draft directory and the GPU plugin");
        }
        draft_path = path;
      } else if (flag == "--prefill") {
        lc.prefill_rows = ParseStrictIntArg(require_val("--prefill"), 0, kInkling2MaxPrefillRows, "--prefill");
      } else if (flag == "--short-streams") {
        short_streams = ParseStrictIntArg(require_val("--short-streams"), 0, kInkling2MaxServeStreams, "--short-streams");
      } else if (flag == "--short-ctx") {
        short_ctx =
            ParseStrictIntArg(require_val("--short-ctx"), 1, crucible::inkling2::kInkling2Mini.max_context, "--short-ctx");
      }
    }
    if (tree && (draft_path.empty() || streams_ != 1)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2: --dflash-tree requires --dflash and --streams 1");
    }
    if (short_streams > 0 && short_streams >= streams_) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                       "inkling2 serve: --short-streams must be strictly less than --streams");
    }
    if (short_streams == 0 && short_ctx > 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                       "inkling2 serve: --short-ctx requires --short-streams > 0");
    }
    try {
      engine_ = factory ? factory(lc, draft_path, tree) : std::make_unique<Inkling2HostEngine>(lc);
      SessionConfig sc;
      sc.slots = streams_;
      session_ = engine_->CreateSession(sc);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 2, f.what());
    }
    info_ = engine_->Info();
    max_route_k_ = SupportedGeometry(info_.hidden, info_.layers).MaxRouteK();
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= info_.context)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "inkling2 serve: --short-ctx must be below --ctx");
    }
    const int full_slots = streams_ - short_streams;
    slot_contexts_.resize(size_t(streams_));
    slot_busy_.assign(size_t(streams_), false);
    std::string slot_ctxs = "[";
    for (int s = 0; s < streams_; ++s) {
      slot_contexts_[size_t(s)] = s < full_slots ? info_.context : short_ctx;
      if (s > 0) slot_ctxs += ",";
      slot_ctxs += std::to_string(slot_contexts_[size_t(s)]);
    }
    slot_ctxs += "]";

    std::string ready = "{\"event\":\"ready\",\"protocol\":\"batch-v1\",\"family\":\"inkling2\",\"vocab\":";
    ready += std::to_string(info_.vocab) + ",\"context\":" + std::to_string(info_.context) +
             ",\"eos\":" + std::to_string(info_.eos) + ",\"layers\":" + std::to_string(info_.layers) +
             ",\"streams\":" + std::to_string(streams_) + ",\"prefill_rows\":" + std::to_string(info_.prefill_rows) +
             ",\"slot_contexts\":" + slot_ctxs + (info_.ablate_request ? ",\"ablate_request\":1" : "") +
             ",\"output_sampling\":1,\"tool_sampling\":1,\"thinking_dry\":1,\"think_moe_top_k_max\":" + std::to_string(max_route_k_) +
             ",\"ping\":true,\"cache_tail\":false,\"line_bytes\":" +
             std::to_string(kInkling2ServeLineBytes) + ",\"model\":{\"arch\":\"inkling2_loop\",\"vocab\":" +
             std::to_string(info_.vocab) + ",\"eos\":" + std::to_string(info_.eos) + ",\"layers\":" +
             std::to_string(info_.layers) + ",\"hidden\":" + std::to_string(info_.hidden) + "}}";
    sink_(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (ended_) return std::nullopt;
    const double start_s = SteadyNowSeconds();
    std::string op;
    std::optional<size_t> cursor;
    bool open_recoverable = false;
    try {
      if (line.size() > size_t(kInkling2ServeLineBytes)) {
        throw std::runtime_error("request exceeds the serve JSON-line limit");
      }
      const Inkling2ServeCommand cmd = ParseInkling2BatchCommand(line, info_.vocab, max_route_k_);
      op = cmd.op;
      if (op == "ping") {
        sink_(FormatBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }
      if (op == "shutdown") {
        ended_ = true;
        sink_(FormatBatchEndJson(op, std::nullopt, SteadyNowSeconds() - start_s));
        return std::nullopt;
      }

      Events events;
      if (op == "open") {
        open_recoverable = true;
        if (cmd.open_error) throw std::runtime_error(*cmd.open_error);
        OpenRequest req = *cmd.open_req;
        if (req.ablate && !info_.ablate_request) {
          throw Failure(CRUCIBLE_E_REFUSED,
                        "inkling2 serve: ablate=1 requires CRUCIBLE_ABLATE=FILE and CRUCIBLE_ABLATE_MODE=request");
        }
        if (active_.contains(cmd.request_id)) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 serve: duplicate active request_id");
        }
        const uint64_t need = req.max_tokens > 0 ? (uint64_t(req.ids.size()) + uint64_t(req.max_tokens) - 1u)
                                                 : uint64_t(req.ids.size());
        const int slot_idx = FindSmallestFreeSlot(need);
        if (slot_idx < 0) {
          throw Failure(CRUCIBLE_E_REFUSED, "inkling2 serve: no free slot fits the requested prompt and max_tokens");
        }
        const int slot_ctx = slot_contexts_[size_t(slot_idx)];
        req.slot_context = slot_ctx;
        ValidateOpenRequest(req, info_.vocab, slot_ctx, max_route_k_);
        events = session_->Open(cmd.request_id, req);
        slot_busy_[size_t(slot_idx)] = true;
        active_[cmd.request_id] = ActiveSlot{slot_idx, slot_ctx, req.ids.size()};
      } else if (op == "prefill") {
        if (!cmd.request_ids.empty()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 serve: interleaved prefill is not supported");
        }
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 serve: unknown request_id for prefill");
        }
        const size_t prompt_len = it->second.prompt_len;
        events = session_->Prefill(cmd.request_id, {}, 0, {});
        cursor = prompt_len;
      } else if (op == "step") {
        events = session_->Step(cmd.request_ids);
      } else if (op == "verify_step") {
        events = session_->VerifyStep(cmd.request_ids);
      } else if (op == "spec_step") {
        events = session_->SpecStep(cmd.request_id);
      } else if (op == "close") {
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "inkling2 serve: unknown request_id for close");
        }
        session_->Close(cmd.request_id);
        ReleaseSlot(cmd.request_id);
      }

      for (const Event& ev : events) {
        int slot_ctx = ev.slot_context;
        if (auto it = active_.find(ev.request_id); it != active_.end()) {
          slot_ctx = it->second.slot_ctx;
        }
        sink_(FormatBatchEventJson(ev, slot_ctx));
        if (ev.kind == CRUCIBLE_EVENT_DONE || ev.kind == CRUCIBLE_EVENT_ERROR) {
          ReleaseSlot(ev.request_id);
        }
      }
    } catch (const crucible::FatalError&) {
      throw;
    } catch (const std::exception& err) {
      const bool recoverable = open_recoverable && !session_->Poisoned();
      sink_("{\"event\":\"error\",\"error\":" + JsonQuoteServe(err.what()) + ",\"recoverable\":" +
            (recoverable ? "true" : "false") + "}");
    }
    sink_(FormatBatchEndJson(op, cursor, SteadyNowSeconds() - start_s));
    if (session_->Poisoned()) {
      ended_ = true;
      return 1;
    }
    return std::nullopt;
  }

  int Finish() override {
    ended_ = true;
    return session_ && session_->Poisoned() ? 1 : 0;
  }

 private:
  struct ActiveSlot {
    int slot_idx = -1;
    int slot_ctx = 0;
    size_t prompt_len = 0;
  };

  int FindSmallestFreeSlot(uint64_t need) const noexcept {
    int best_idx = -1;
    int best_ctx = std::numeric_limits<int>::max();
    for (int s = 0; s < int(slot_contexts_.size()); ++s) {
      if (slot_busy_[size_t(s)]) continue;
      const int c = slot_contexts_[size_t(s)];
      if (uint64_t(c) >= need && c < best_ctx) {
        best_ctx = c;
        best_idx = s;
      }
    }
    return best_idx;
  }

  void ReleaseSlot(uint64_t id) noexcept {
    auto it = active_.find(id);
    if (it == active_.end()) return;
    if (it->second.slot_idx >= 0 && size_t(it->second.slot_idx) < slot_busy_.size()) {
      slot_busy_[size_t(it->second.slot_idx)] = false;
    }
    active_.erase(it);
  }

  LineSink sink_;
  int streams_ = 1;
  int max_route_k_ = 0;
  bool ended_ = false;
  EngineInfo info_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  std::vector<int> slot_contexts_;
  std::vector<bool> slot_busy_;
  std::map<uint64_t, ActiveSlot> active_;
};

}  // namespace crucible::ffi::inkling2
