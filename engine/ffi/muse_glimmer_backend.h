// SPDX-License-Identifier: Apache-2.0
// Pure-host Meta Muse-Glimmer-1.5-30B backend for the Crucible C ABI (backend.h / crucible_plugin_v1.h).
// Validates config.json (IsMuseGlimmerCheckpoint) and checkpoint tensors (ValidatePack) fail-closed.
// Executes dense or EXL3 host checkpoints via cpu_forward.h and dflash_cpu_forward.h so
// libcrucible_muse_glimmer_host.so can be tested end-to-end through dlopen, crucible_plugin_v1,
// and the full batch-v1 serve protocol on CPU-only hosts without ROCm.
#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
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
#include "../model/muse_glimmer/cpu_forward.h"
#include "../model/muse_glimmer/dflash_cpu_forward.h"
#include "../model/muse_glimmer/dflash_geometry.h"
#include "../model/muse_glimmer/dflash_pack.h"
#include "../model/muse_glimmer/family.h"
#include "../model/muse_glimmer/geometry.h"
#include "../model/muse_glimmer/pack_reader.h"
#include "../model/muse_glimmer/state.h"
#include "../runtime/dflash_tree.h"
#include "../runtime/fatal.h"
#include "../runtime/sampling.h"
#include "../runtime/sampling_penalty.h"
#include "backend.h"

namespace crucible::ffi::muse_glimmer {

inline constexpr int kMuseMaxServeStreams = 8;
inline constexpr int kMuseMaxSpecDrafts = 15;  // DFlash2 block_size=16 -> up to 15 proposals
inline constexpr int kMuseMaxPrefillRows = 2048;
inline constexpr int kMuseServeLineBytes = 16 * 1024 * 1024;
inline constexpr int kMuseDefaultEotTokenId = 200008;  // <|eot|> in Muse-Glimmer-1.5-30B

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

inline int ReadServeInt32(st::Scanner& s, const char* field) {
  const int64_t v = s.Int();
  if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
    throw std::runtime_error(std::string("muse_glimmer serve: ") + field + " exceeds 32-bit integer range");
  }
  return static_cast<int>(v);
}

inline std::vector<int> ReadServeIntArray(st::Scanner& s, const char* field) {
  const auto wide = s.IntArray();
  std::vector<int> out;
  out.reserve(wide.size());
  for (int64_t v : wide) {
    if (v < int64_t(std::numeric_limits<int>::min()) || v > int64_t(std::numeric_limits<int>::max())) {
      throw std::runtime_error(std::string("muse_glimmer serve: ") + field + " entry exceeds 32-bit integer range");
    }
    out.push_back(static_cast<int>(v));
  }
  return out;
}

inline int ParseStrictIntArg(std::string_view sv, int min_v, int max_v, const char* flag_name) {
  if (sv.empty()) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("muse_glimmer serve: empty value for ") + flag_name);
  }
  int value = 0;
  const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), value);
  if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size() || value < min_v || value > max_v) {
    throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                     std::string("muse_glimmer serve: invalid ") + flag_name + " value (expected " +
                         std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
  }
  return value;
}

inline crucible::muse_glimmer::MuseGlimmerGeometry ResolveMuseGeometry(const std::string& dir) {
  if (!crucible::muse_glimmer::IsMuseGlimmerCheckpoint(dir)) {
    throw Failure(CRUCIBLE_E_CONFIG, "muse_glimmer plugin: checkpoint is not model_type \"muse_glimmer\": " + dir);
  }
  try {
    return crucible::muse_glimmer::ParseMuseGlimmerConfigJson(dir + "/config.json");
  } catch (const std::exception& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("muse_glimmer plugin: ") + e.what());
  }
}

inline bool IsDefaultStopToken(const crucible::muse_glimmer::MuseGlimmerGeometry& g, int tok) noexcept {
  if (tok == g.eos) return true;
  if (g.vocab > kMuseDefaultEotTokenId && tok == kMuseDefaultEotTokenId) return true;
  return false;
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
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: requested slot_context out of range");
  }
  return req.slot_context;
}

inline void ValidateOpenRequest(const OpenRequest& req, int vocab, int slot_context) {
  if (slot_context <= 0 || vocab <= 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: invalid session geometry");
  }
  if (req.ids.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: prompt ids must be non-empty");
  }
  if (req.max_tokens < 0) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: max_tokens must be nonnegative");
  }
  if (req.spec < 0 || req.spec > kMuseMaxSpecDrafts) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: spec depth out of range");
  }
  const uint64_t prompt_len = uint64_t(req.ids.size());
  const uint64_t need = req.max_tokens > 0 ? (prompt_len + uint64_t(req.max_tokens) - 1u) : prompt_len;
  if (prompt_len > uint64_t(slot_context) || need > uint64_t(slot_context)) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: prompt and max_tokens exceed slot context");
  }
  for (int tok : req.ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: prompt token id out of vocabulary range");
    }
  }
  for (int tok : req.stop_ids) {
    if (tok < 0 || tok >= vocab) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: stop token id out of vocabulary range");
    }
  }
  const crucible::sampling::Options opts = SamplingOptionsFromRequest(req);
  if (const std::string err = opts.Error(vocab); !err.empty()) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: " + err);
  }
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer session: penalty_prompt exceeds prompt length");
  }
}

inline int SampleMuseToken(const float* row_logits, int vocab, const crucible::sampling::Options& opts,
                           const crucible::sampling::PenaltyHistory& penalties, uint64_t position) {
  if (!row_logits || vocab <= 0) throw std::invalid_argument("muse_glimmer sampling: empty logits row");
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

// Trims draft proposals to valid vocab IDs, at most max_drafts, stopping before any stop token.
template <class StopFn>
inline std::vector<int> TrimSpecDrafts(const std::vector<int>& proposed, int max_drafts, int vocab, StopFn&& is_stop) {
  std::vector<int> out;
  const int lim = std::min(max_drafts, int(proposed.size()));
  out.reserve(size_t(std::max(0, lim)));
  for (int i = 0; i < lim; ++i) {
    const int tok = proposed[size_t(i)];
    if (tok < 0 || tok >= vocab) break;
    out.push_back(tok);
    if (is_stop(tok)) break;
  }
  return out;
}

struct SpecVerifyResult {
  std::vector<int> verified_tokens;
  int committed_rows = 0;
  int proposed = 0;
  int accepted_drafts = 0;
  bool done = false;
  bool stopped = false;
};

template <class DrawFn, class AddFn, class RemFn, class StopFn>
inline SpecVerifyResult VerifyDraftRows(const std::vector<int>& drafts, const float* verify_logits, int vocab,
                                        int remaining, DrawFn&& draw_row, AddFn&& add_prov, RemFn&& rem_prov,
                                        StopFn&& is_stop) {
  SpecVerifyResult res;
  res.proposed = int(drafts.size());
  std::vector<int> provisional;
  provisional.reserve(drafts.size());

  const int n_drafts = int(drafts.size());
  for (int k = 0; k < n_drafts; ++k) {
    const int target_tok = draw_row(size_t(k), verify_logits + size_t(k) * size_t(vocab), vocab);
    res.verified_tokens.push_back(target_tok);
    res.committed_rows = k + 1;
    const bool hit_stop = is_stop(target_tok);
    if (hit_stop || int(res.verified_tokens.size()) >= remaining) {
      res.done = true;
      res.stopped = hit_stop;
      for (int p : provisional) rem_prov(p);
      return res;
    }
    if (target_tok == drafts[size_t(k)]) {
      res.accepted_drafts += 1;
      add_prov(target_tok);
      provisional.push_back(target_tok);
    } else {
      for (int p : provisional) rem_prov(p);
      return res;
    }
  }

  // All drafts accepted: draw bonus token from row n_drafts.
  const int bonus_tok = draw_row(size_t(n_drafts), verify_logits + size_t(n_drafts) * size_t(vocab), vocab);
  res.verified_tokens.push_back(bonus_tok);
  res.committed_rows = n_drafts + 1;
  const bool hit_stop = is_stop(bonus_tok);
  if (hit_stop || int(res.verified_tokens.size()) >= remaining) {
    res.done = true;
    res.stopped = hit_stop;
  }
  for (int p : provisional) rem_prov(p);
  return res;
}

template <class State>
struct MuseRequest {
  uint64_t id = 0;
  uint64_t slot_generation = 0;
  OpenRequest req;
  sampling::Options sampling_opts;
  sampling::PenaltyHistory penalties;
  State state;
  bool prefilled = false;
  int last_token = 0;
  int generated = 0;
  int cached_tokens = 0;
  size_t cache_bytes = 0;
  double restore_seconds = 0.0;
  double capture_seconds = 0.0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  bool has_draft = false;
  int64_t draft_proposed = 0;
  int64_t draft_accepted = 0;
  int64_t draft_steps = 0;

  template <class... StateArgs>
  MuseRequest(uint64_t req_id, uint64_t gen, OpenRequest r, StateArgs&&... args)
      : id(req_id),
        slot_generation(gen),
        req(std::move(r)),
        sampling_opts(SamplingOptionsFromRequest(req)),
        state(std::forward<StateArgs>(args)...) {
    if (sampling_opts.Penalized()) {
      const size_t n_prompt = req.penalty_prompt >= 0
                                  ? std::min(size_t(req.penalty_prompt), req.ids.size())
                                  : req.ids.size();
      for (size_t i = 0; i < n_prompt; ++i) penalties.Add(req.ids[i]);
    }
  }

  void Commit(int tok) {
    last_token = tok;
    ++generated;
    if (sampling_opts.Penalized()) penalties.Add(tok);
  }

  bool IsStop(const crucible::muse_glimmer::MuseGlimmerGeometry& g, int tok) const noexcept {
    if (req.default_stop && IsDefaultStopToken(g, tok)) return true;
    return std::find(req.stop_ids.begin(), req.stop_ids.end(), tok) != req.stop_ids.end();
  }

  bool FillVerifyParams(int n_rows, uint64_t* seeds, uint64_t* positions, float* temps) const noexcept {
    const uint64_t base_pos = uint64_t(req.ids.size()) + uint64_t(generated);
    const float t = float(sampling_opts.temperature);
    for (int i = 0; i < n_rows; ++i) {
      seeds[i] = sampling_opts.seed;
      positions[i] = base_pos + uint64_t(i);
      temps[i] = t;
    }
    return t > 0.0f;
  }

  template <class Fn>
  void PrefillChunks(int chunk_rows, Fn&& fn) const {
    const size_t total = req.ids.size();
    const size_t start = size_t(std::min(cached_tokens, int(total) > 0 ? int(total) - 1 : 0));
    const size_t step = chunk_rows > 0 ? size_t(chunk_rows) : (total - start);
    for (size_t off = start; off < total; off += step) {
      const size_t n = std::min(step, total - off);
      const bool is_last = (off + n == total);
      std::vector<int> slice(req.ids.begin() + std::ptrdiff_t(off), req.ids.begin() + std::ptrdiff_t(off + n));
      fn(slice, int(off), is_last);
    }
  }
};

// Pure-host prefix cache for CPU tests.
struct HostPrefixSnapshot {
  std::array<uint8_t, 32> tenant{};
  std::vector<int> tokens;
  crucible::muse_glimmer::MuseGlimmerCpuState state;
};

class MuseGlimmerHostSession final : public SessionBackend {
 public:
  MuseGlimmerHostSession(const crucible::muse_glimmer::HostModelWeights& weights, int slots, int context,
                         int prefill_rows, int cache_mib, std::vector<float>* last_logits)
      : weights_(weights),
        info_{slots, context, prefill_rows, prefill_rows},
        cache_enabled_(cache_mib > 0),
        last_logits_(last_logits) {}

  SessionInfo Info() const override { return info_; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer host session: poisoned");
    if (int(requests_.size()) >= info_.slots) {
      throw Failure(CRUCIBLE_E_REFUSED, "muse_glimmer host session: all slots are busy");
    }
    const int slot_ctx = ResolveSlotContext(request, info_.context);
    ValidateOpenRequest(request, weights_.geom.vocab, slot_ctx);
    if (requests_.contains(id)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: duplicate request id");
    }
    const uint64_t gen = next_generation_++;
    auto it = requests_.try_emplace(id, id, gen, request, weights_.geom, slot_ctx).first;
    auto& r = it->second;

      if (cache_enabled_ && r.req.cache_control == "auto" && r.req.ids.size() >= 2) {
      const double t0 = SteadyNowSeconds();
      auto best = cache_.end();
      for (auto cit = cache_.begin(); cit != cache_.end(); ++cit) {
        if (cit->tenant != r.req.tenant) continue;
        if (cit->tokens.size() >= r.req.ids.size() || int(cit->tokens.size()) > slot_ctx - 1) continue;
        // Reject wrapped SWA snapshots when slot_ctx changes the ring modulus.
        if (cit->state.swa_cap != r.state.swa_cap &&
            cit->state.pos > std::min(cit->state.swa_cap, r.state.swa_cap)) {
          continue;
        }
        if (std::equal(cit->tokens.begin(), cit->tokens.end(), r.req.ids.begin())) {
          if (best == cache_.end() || cit->tokens.size() > best->tokens.size()) best = cit;
        }
      }
      if (best != cache_.end()) {
        const auto& g = weights_.geom;
        const size_t kv = size_t(g.KvDim());
        const int pos = best->state.pos;
        const int swa_rows = std::min(pos, best->state.swa_cap);
        for (int s = 0; s < g.TotalSlidingLayers(); ++s) {
          const size_t src_off = size_t(s) * size_t(best->state.swa_cap) * kv;
          const size_t dst_off = size_t(s) * size_t(r.state.swa_cap) * kv;
          std::copy_n(best->state.swa_k.data() + src_off, size_t(swa_rows) * kv, r.state.swa_k.data() + dst_off);
          std::copy_n(best->state.swa_v.data() + src_off, size_t(swa_rows) * kv, r.state.swa_v.data() + dst_off);
        }
        for (int f = 0; f < g.TotalFullLayers(); ++f) {
          const size_t src_off = size_t(f) * size_t(best->state.max_ctx) * kv;
          const size_t dst_off = size_t(f) * size_t(r.state.max_ctx) * kv;
          std::copy_n(best->state.full_k.data() + src_off, size_t(pos) * kv, r.state.full_k.data() + dst_off);
          std::copy_n(best->state.full_v.data() + src_off, size_t(pos) * kv, r.state.full_v.data() + dst_off);
        }
        r.state.pos = pos;
        r.cached_tokens = int(best->tokens.size());
        r.restore_seconds = std::max(0.0, SteadyNowSeconds() - t0);
      }
    }

    Event ev;
    ev.kind = CRUCIBLE_EVENT_OPENED;
    ev.request_id = id;
    ev.slot_generation = gen;
    ev.slot_context = slot_ctx;
    ev.cached_tokens = uint64_t(r.cached_tokens);
    return {ev};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int /*every*/,
                 const PartCallback& /*part*/) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer host session: poisoned");
    if (!decoders.empty()) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: interleaved prefill not supported");
    }
    auto it = requests_.find(id);
    if (it == requests_.end()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: unknown request");
    auto& r = it->second;
    if (r.prefilled) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: already prefilled");
    const double t0 = SteadyNowSeconds();
    std::vector<float> logits;
    bool mutated = false;
    try {
      r.PrefillChunks(std::max(1, info_.pass_rows), [&](const auto& slice, int, bool is_last) {
        mutated = true;
        logits = crucible::muse_glimmer::ForwardTokensCpu(weights_, slice, r.state, /*all_rows=*/false);
        if (!is_last) logits.clear();
      });
      r.prefill_seconds = std::max(0.0, SteadyNowSeconds() - t0);
      if (cache_enabled_ && r.req.cache_control != "bypass") {
        const double ct0 = SteadyNowSeconds();
        if (r.req.cache_control == "refresh") {
          for (auto cit = cache_.begin(); cit != cache_.end(); ++cit) {
            if (cit->tenant == r.req.tenant && cit->tokens == r.req.ids) {
              cache_.erase(cit);
              break;
            }
          }
        }
        cache_.push_front(HostPrefixSnapshot{r.req.tenant, r.req.ids, r.state});
        if (cache_.size() > 8) cache_.pop_back();
        r.capture_seconds = std::max(0.0, SteadyNowSeconds() - ct0);
      }
      if (last_logits_) *last_logits_ = logits;
      r.prefilled = true;
      return EmitSampled(r, logits.data(), weights_.geom.vocab);
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "muse_glimmer host session: poisoned");
    if (ids.empty()) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: empty step ids");
    Events out;
    std::vector<float> step_logits;
    bool mutated = false;
    try {
      for (uint64_t id : ids) {
        auto it = requests_.find(id);
        if (it == requests_.end() || !it->second.prefilled) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host session: invalid request in step");
        }
        auto& r = it->second;
        const double t0 = SteadyNowSeconds();
        mutated = true;
        const int tok_in[1] = {r.last_token};
        auto logits = crucible::muse_glimmer::ForwardTokensCpu(weights_, tok_in, r.state, false);
        r.decode_seconds += std::max(0.0, SteadyNowSeconds() - t0);
        step_logits.insert(step_logits.end(), logits.begin(), logits.end());
        auto evs = EmitSampled(r, logits.data(), weights_.geom.vocab);
        out.insert(out.end(), evs.begin(), evs.end());
      }
      if (last_logits_) *last_logits_ = std::move(step_logits);
      return out;
    } catch (...) {
      if (mutated) poisoned_ = true;
      throw;
    }
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  Events SpecStep(uint64_t id) override { return Step({id}); }
  void Settle() override {}
  void Close(uint64_t id) override { requests_.erase(id); }

 private:
  Events EmitSampled(MuseRequest<crucible::muse_glimmer::MuseGlimmerCpuState>& r, const float* row_logits, int vocab) {
    Events out;
    if (r.req.max_tokens <= 0) {
      Event done;
      done.kind = CRUCIBLE_EVENT_DONE;
      done.request_id = r.id;
      done.slot_generation = r.slot_generation;
      done.prompt_tokens = r.req.ids.size();
      done.completion_tokens = 0;
      done.cached_tokens = uint64_t(r.cached_tokens);
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.restore_seconds = r.restore_seconds;
      done.capture_seconds = r.capture_seconds;
      out.push_back(done);
      requests_.erase(r.id);
      return out;
    }
    const uint64_t draw_pos = uint64_t(r.req.ids.size()) + uint64_t(r.generated);
    const int tok = SampleMuseToken(row_logits, vocab, r.sampling_opts, r.penalties, draw_pos);
    r.Commit(tok);
    const bool stopped = r.IsStop(weights_.geom, tok);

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
      done.cached_tokens = uint64_t(r.cached_tokens);
      done.slot_context = r.state.max_ctx;
      done.prefill_seconds = r.prefill_seconds;
      done.decode_seconds = r.decode_seconds;
      done.restore_seconds = r.restore_seconds;
      done.capture_seconds = r.capture_seconds;
      out.push_back(done);
      requests_.erase(r.id);
    }
    return out;
  }

  const crucible::muse_glimmer::HostModelWeights& weights_;
  SessionInfo info_;
  bool cache_enabled_ = false;
  std::list<HostPrefixSnapshot> cache_;
  std::vector<float>* last_logits_ = nullptr;
  uint64_t next_generation_ = 1;
  bool poisoned_ = false;
  std::map<uint64_t, MuseRequest<crucible::muse_glimmer::MuseGlimmerCpuState>> requests_;
};

class MuseGlimmerHostEngine final : public EngineBackend {
 public:
  explicit MuseGlimmerHostEngine(const LoadConfig& config) {
    geom_ = ResolveMuseGeometry(config.checkpoint);
    if (config.context < 0) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: requested context must be positive, got " + std::to_string(config.context));
    }
    const int ctx = config.context > 0 ? config.context : geom_.max_context;
    if (ctx <= 0 || ctx > geom_.max_context) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer plugin: requested context exceeds maximum");
    }
    try {
      st::Checkpoint ck(config.checkpoint);
      summary_ = crucible::muse_glimmer::ValidatePack(ck, geom_);
      // Host CPU plugin loads tiny/dense checkpoints (and small EXL3 test checkpoints) cleanly.
      if (geom_.hidden <= 1024) {
        host_weights_ = std::make_unique<crucible::muse_glimmer::HostModelWeights>(
            crucible::muse_glimmer::LoadHostModelWeights(ck, geom_));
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
    if (config.prefill_rows < 0 || config.prefill_rows > kMuseMaxPrefillRows) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,
                    "muse_glimmer plugin: prefill_rows out of range [0, " + std::to_string(kMuseMaxPrefillRows) + "]");
    }
    info_.vocab = geom_.vocab;
    info_.context = ctx;
    info_.prefill_rows = config.prefill_rows > 0 ? config.prefill_rows : 256;
    info_.eos = geom_.eos;
    info_.layers = geom_.layers;
    info_.hidden = geom_.hidden;
    info_.fake = false;
  }

  EngineInfo Info() const override { return info_; }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (!host_weights_) {
      throw Failure(CRUCIBLE_E_CONFIG,
                    "muse_glimmer host plugin: 30B checkpoints require the HIP GPU build of libcrucible_muse_glimmer.so");
    }
    const int slots = config.slots > 0 ? config.slots : 1;
    return std::make_unique<MuseGlimmerHostSession>(*host_weights_, slots, info_.context, info_.prefill_rows,
                                                    config.cache_mib, &last_logits_);
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    const int avail = LogitRows();
    if (first_row < 0 || rows < 0 || first_row > avail || rows > avail - first_row || (rows > 0 && !dst)) {
      throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer host plugin: CopyLogits row range out of bounds");
    }
    const size_t vocab = size_t(info_.vocab);
    std::copy_n(last_logits_.data() + size_t(first_row) * vocab, size_t(rows) * vocab, dst);
  }

  int LogitRows() const override {
    return info_.vocab > 0 ? int(last_logits_.size() / size_t(info_.vocab)) : 0;
  }

 private:
  crucible::muse_glimmer::MuseGlimmerGeometry geom_;
  crucible::muse_glimmer::PackSummary summary_;
  std::unique_ptr<crucible::muse_glimmer::HostModelWeights> host_weights_;
  EngineInfo info_;
  std::vector<float> last_logits_;
};

// ---- batch-v1 Serve Loop ----------------------------------------------------------------------

struct MuseServeCommand {
  std::string op;
  uint64_t request_id = 0;
  std::vector<uint64_t> request_ids;
  int every = 0;
  std::optional<OpenRequest> open_req;
  std::optional<std::string> open_error;
};

inline OpenRequest ParseMuseServeRequest(std::string_view json_obj, int vocab) {
  st::Scanner s(json_obj, "muse-request", /*recover=*/true);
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
      if (req.spec < 0 || req.spec > kMuseMaxSpecDrafts) {
        throw std::runtime_error("spec must be in [0, 15]");
      }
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
      req.cache_control = v;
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
    } else if (key == "images") {
      s.Skip();
      throw std::runtime_error("muse_glimmer serve: image inputs are not supported in this text-only plugin");
    } else if (key == "constraint" || key == "constraint_from" || key == "top_logprobs" ||
               key == "ablate" || key == "ablate_id" || key == "lora_ids" || key == "steer_ids") {
      s.Skip();
      throw std::runtime_error("muse_glimmer serve: request feature \"" + key + "\" is not supported");
    } else {
      throw std::runtime_error("muse_glimmer serve: unknown request field \"" + key + "\"");
    }
    s.Separator('}');
  }
  s.Expect('}');
  s.Finish();
  if (req.max_tokens <= 0) throw std::runtime_error("muse_glimmer serve: max_tokens must be positive");
  const auto base = SamplingOptionsFromRequest(req);
  if (const std::string err = base.Error(vocab); !err.empty()) throw std::runtime_error(err);
  if (req.penalty_prompt > int64_t(req.ids.size())) {
    throw std::runtime_error("penalty_prompt must be -1 or a prompt length");
  }
  return req;
}

inline MuseServeCommand ParseMuseBatchCommand(std::string_view line, int vocab) {
  MuseServeCommand cmd;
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
      if (ev < 1 || ev > 51) throw std::runtime_error("prefill interval must be 1 to 51 layers");
      cmd.every = int(ev);
    } else if (key == "request") {
      const size_t start = s.pos();
      s.Skip();
      raw_request = std::string(line.substr(start, s.pos() - start));
      has_request = true;
    } else if (key == "request_ids") {
      s.Expect('[');
      while (!s.Peek(']')) {
        if (cmd.request_ids.size() >= size_t(kMuseMaxServeStreams)) {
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
      cmd.open_req = ParseMuseServeRequest(raw_request, vocab);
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
    throw std::runtime_error("muse_glimmer serve: unsupported batch op \"" + cmd.op + "\"");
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
    char pf_s[64], dc_s[64], rs_s[64], cp_s[64];
    std::snprintf(pf_s, sizeof(pf_s), "%.9f", std::isfinite(ev.prefill_seconds) ? std::max(0.0, ev.prefill_seconds) : 0.0);
    std::snprintf(dc_s, sizeof(dc_s), "%.9f", std::isfinite(ev.decode_seconds) ? std::max(0.0, ev.decode_seconds) : 0.0);
    std::snprintf(rs_s, sizeof(rs_s), "%.9f", std::isfinite(ev.restore_seconds) ? std::max(0.0, ev.restore_seconds) : 0.0);
    std::snprintf(cp_s, sizeof(cp_s), "%.9f", std::isfinite(ev.capture_seconds) ? std::max(0.0, ev.capture_seconds) : 0.0);
    std::string out;
    out.reserve(512);
    out += "{\"event\":\"done\",\"request_id\":" + std::to_string(id) +
           ",\"slot_generation\":" + std::to_string(gen) +
           ",\"prompt_tokens\":" + std::to_string(pt) +
           ",\"completion_tokens\":" + std::to_string(ct) +
           ",\"finish_reason\":\"" + (ev.stopped ? "stop" : "length") + "\"" +
           ",\"prefill_seconds\":" + pf_s +
           ",\"decode_seconds\":" + dc_s +
           ",\"cache_hit\":" + (cached ? "true" : "false") +
           ",\"cached_tokens\":" + std::to_string(cached) +
           ",\"prefill_tokens\":" + std::to_string(prefill_toks) +
           ",\"cache_bytes\":" + std::to_string(ev.cache_bytes) +
           ",\"restore_seconds\":" + rs_s +
           ",\"capture_seconds\":" + cp_s +
           ",\"slot_context\":" + std::to_string(ctx);
    if (ev.has_draft) {
      out += ",\"draft_proposed\":" + std::to_string(ev.draft_proposed) +
             ",\"draft_accepted\":" + std::to_string(ev.draft_accepted) +
             ",\"spec_steps\":" + std::to_string(ev.draft_steps);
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

class MuseGlimmerHostServe final : public ServeBackend {
 public:
  using EngineFactory = std::function<std::unique_ptr<EngineBackend>(const LoadConfig&, const std::string&, bool)>;

  MuseGlimmerHostServe(const ServeConfig& config, LineSink sink, EngineFactory factory = nullptr)
      : sink_(std::move(sink)) {
    LoadConfig lc;
    lc.checkpoint = config.checkpoint;
    lc.prefill_rows = 0;
    std::string draft_path;
    bool tree = false;
    int cache_mib = 2048;  // 2 GiB default GPU prefix cache (overridable via --cache-mib 0..65536)
    int short_streams = 0;
    int short_ctx = 0;

    for (size_t i = 0; i < config.args.size(); ++i) {
      const std::string& flag = config.args[i];
      auto require_val = [&](const char* name) -> std::string_view {
        if (i + 1 >= config.args.size()) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, std::string("muse_glimmer serve: missing value for ") + name);
        }
        return config.args[++i];
      };
      if (flag == "--ctx") {
        lc.context = ParseStrictIntArg(require_val("--ctx"), 1, crucible::muse_glimmer::kMuseGlimmer15_30B.max_context, "--ctx");
      } else if (flag == "--streams") {
        streams_ = ParseStrictIntArg(require_val("--streams"), 1, kMuseMaxServeStreams, "--streams");
      } else if (flag == "--dflash-tree") {
        tree = true;
      } else if (flag == "--dflash") {
        const auto path = require_val("--dflash");
        if (!factory || !draft_path.empty() || path.empty() || path.starts_with("--") || path.size() > 4096 ||
            std::any_of(path.begin(), path.end(), [](unsigned char c) { return c < 32 || c == 127; })) {
          throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                           "muse_glimmer: --dflash requires one draft directory and the GPU plugin");
        }
        draft_path = std::string(path);
      } else if (flag == "--prefill") {
        lc.prefill_rows = ParseStrictIntArg(require_val("--prefill"), 0, kMuseMaxPrefillRows, "--prefill");
      } else if (flag == "--cache-mib" || flag == "--conversation-cache-mib") {
        cache_mib = ParseStrictIntArg(require_val(flag.c_str()), 0, 65536, flag.c_str());
      } else if (flag == "--short-streams") {
        short_streams = ParseStrictIntArg(require_val("--short-streams"), 0, kMuseMaxServeStreams, "--short-streams");
      } else if (flag == "--short-ctx") {
        short_ctx = ParseStrictIntArg(require_val("--short-ctx"), 1,
                                      crucible::muse_glimmer::kMuseGlimmer15_30B.max_context, "--short-ctx");
      } else if (flag == "--profile") {
        (void)require_val("--profile");
      } else if (flag == "--host-reserve-mib") {
        lc.host_reserve_mib = ParseStrictIntArg(require_val("--host-reserve-mib"), 0, 131072, "--host-reserve-mib");
      } else if (flag == "--admission-reserve-mib" || flag == "--fit" || flag == "--cache-idle-minutes" ||
                 flag == "--session-replay" || flag == "--slot-resume" || flag == "--slot-checkpoints" ||
                 flag == "--cache-probation" || flag == "--mtp-window" || flag == "--state-dir" ||
                 flag == "--state-disk-gib" || flag == "--state-disk-write-gib-per-day" ||
                 flag == "--state-disk-max-temp-c" || flag == "--state-disk-write-delay-ms" ||
                 flag == "--kv-cache-dtype") {
        (void)require_val(flag.c_str());
      } else {
        throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "muse_glimmer serve: unknown argument: " + flag);
      }
    }
    if (tree && draft_path.empty()) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "muse_glimmer: --dflash-tree requires --dflash");
    }
    if (short_streams > 0 && short_streams >= streams_) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                       "muse_glimmer serve: --short-streams must be strictly less than --streams");
    }
    if (short_streams == 0 && short_ctx > 0) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2,
                       "muse_glimmer serve: --short-ctx requires --short-streams > 0");
    }
    try {
      engine_ = factory ? factory(lc, draft_path, tree) : std::make_unique<MuseGlimmerHostEngine>(lc);
      SessionConfig sc;
      sc.slots = streams_;
      sc.cache_mib = cache_mib;
      session_ = engine_->CreateSession(sc);
    } catch (const Failure& f) {
      throw ServeEnded(f.Status(), 2, f.what());
    }
    info_ = engine_->Info();
    if (short_streams > 0 && (short_ctx <= 0 || short_ctx >= info_.context)) {
      throw ServeEnded(CRUCIBLE_E_INVALID_ARGUMENT, 2, "muse_glimmer serve: --short-ctx must be below --ctx");
    }
    const int full_slots = streams_ - short_streams;
    slot_contexts_.resize(size_t(streams_));
    slot_busy_.assign(size_t(streams_), false);
    std::string slot_ctxs = "[";
    for (int s = 0; s < streams_; ++s) {
      slot_contexts_[size_t(s)] = (s < full_slots) ? info_.context : short_ctx;
      if (s > 0) slot_ctxs += ",";
      slot_ctxs += std::to_string(slot_contexts_[size_t(s)]);
    }
    slot_ctxs += "]";

    std::string ready = "{\"event\":\"ready\",\"protocol\":\"batch-v1\",\"family\":\"muse_glimmer\",\"vocab\":";
    ready += std::to_string(info_.vocab) + ",\"context\":" + std::to_string(info_.context) +
             ",\"eos\":" + std::to_string(info_.eos) + ",\"layers\":" + std::to_string(info_.layers) +
             ",\"streams\":" + std::to_string(streams_) + ",\"prefill_rows\":" + std::to_string(info_.prefill_rows) +
             ",\"slot_contexts\":" + slot_ctxs +
             ",\"ping\":true,\"cache_tail\":false,\"line_bytes\":" + std::to_string(kMuseServeLineBytes) +
             ",\"model\":{\"arch\":\"muse_glimmer\",\"vocab\":" + std::to_string(info_.vocab) +
             ",\"eos\":" + std::to_string(info_.eos) + ",\"layers\":" + std::to_string(info_.layers) +
             ",\"hidden\":" + std::to_string(info_.hidden) + "}}";
    sink_(ready);
  }

  std::optional<int> Command(std::string_view line) override {
    if (ended_) return std::nullopt;
    const double start_s = SteadyNowSeconds();
    std::string op;
    std::optional<size_t> cursor;
    bool open_recoverable = false;
    try {
      if (line.size() > size_t(kMuseServeLineBytes)) {
        throw std::runtime_error("request exceeds the serve JSON-line limit");
      }
      const MuseServeCommand cmd = ParseMuseBatchCommand(line, info_.vocab);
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
        if (active_.contains(cmd.request_id)) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer serve: duplicate active request_id");
        }
        const uint64_t need = req.max_tokens > 0 ? (uint64_t(req.ids.size()) + uint64_t(req.max_tokens) - 1u)
                                                 : uint64_t(req.ids.size());
        const int slot_idx = FindSmallestFreeSlot(need);
        if (slot_idx < 0) {
          throw Failure(CRUCIBLE_E_REFUSED, "muse_glimmer serve: no free slot fits the requested prompt and max_tokens");
        }
        const int slot_ctx = slot_contexts_[size_t(slot_idx)];
        req.slot_context = slot_ctx;
        ValidateOpenRequest(req, info_.vocab, slot_ctx);
        events = session_->Open(cmd.request_id, req);
        slot_busy_[size_t(slot_idx)] = true;
        active_[cmd.request_id] = ActiveSlot{slot_idx, slot_ctx, req.ids.size()};
      } else if (op == "prefill") {
        if (!cmd.request_ids.empty()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer serve: interleaved prefill is not supported");
        }
        auto it = active_.find(cmd.request_id);
        if (it == active_.end()) {
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer serve: unknown request_id for prefill");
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
          throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "muse_glimmer serve: unknown request_id for close");
        }
        session_->Close(cmd.request_id);
        ReleaseSlot(cmd.request_id);
      }

      for (const Event& ev : events) {
        int slot_ctx = ev.slot_context;
        if (auto it = active_.find(ev.request_id); it != active_.end()) slot_ctx = it->second.slot_ctx;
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
    if (session_) session_->Settle();
    return (session_ && session_->Poisoned()) ? 1 : 0;
  }

 private:
  struct ActiveSlot {
    int slot_idx = 0;
    int slot_ctx = 0;
    size_t prompt_len = 0;
  };

  int FindSmallestFreeSlot(uint64_t need) const {
    int best = -1;
    for (int s = 0; s < streams_; ++s) {
      if (slot_busy_[size_t(s)]) continue;
      if (uint64_t(slot_contexts_[size_t(s)]) < need) continue;
      if (best < 0 || slot_contexts_[size_t(s)] < slot_contexts_[size_t(best)]) best = s;
    }
    return best;
  }

  void ReleaseSlot(uint64_t id) {
    auto it = active_.find(id);
    if (it != active_.end()) {
      slot_busy_[size_t(it->second.slot_idx)] = false;
      active_.erase(it);
    }
  }

  LineSink sink_;
  int streams_ = 1;
  bool ended_ = false;
  EngineInfo info_;
  std::unique_ptr<EngineBackend> engine_;
  std::unique_ptr<SessionBackend> session_;
  std::vector<int> slot_contexts_;
  std::vector<bool> slot_busy_;
  std::map<uint64_t, ActiveSlot> active_;
};

}  // namespace crucible::ffi::muse_glimmer
