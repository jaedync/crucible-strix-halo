// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "full_kv_pool.h"

#include <algorithm>
#include <map>
#include <type_traits>

namespace crucible::ffi {

// The host reference keeps separate vectors; the HIP implementation packs the
// same matrices at a fixed pitch. Save only rows written before the cut.
inline std::vector<KvPlanes> FullKvPlanes(auto& state, size_t rows) {
  std::vector<KvPlanes> result;
  const auto& g = state.geom;
  const size_t live = std::min(rows, size_t(g.sliding_window));
  const auto add = [&](auto* ptr, size_t pitch, size_t width, size_t count = 1) {
    result.push_back({reinterpret_cast<uint8_t*>(ptr), pitch, width, count});
  };
  if constexpr (requires { state.conv_k; }) {
    const size_t width = live * g.kv_heads * g.head_dim * sizeof(float);
    for (auto& slot : state.kv) if (slot.is_sliding) {
      add(slot.k.data(), width, width);
      add(slot.v.data(), width, width);
    }
    for (auto* rings : {&state.conv_k, &state.conv_v, &state.conv_attn, &state.conv_mlp}) {
      for (auto& ring : *rings) {
        const auto bytes = ring.buf.size() * sizeof(float);
        add(ring.buf.data(), bytes, bytes);
      }
    }
  } else if constexpr (requires { state.conv_arena; }) {
    const size_t row = size_t(g.kv_heads) * g.head_dim * sizeof(uint16_t);
    add(state.kv_arena.base, std::min(state.max_ctx, g.sliding_window) * row, live * row, 2 * g.TotalSlidingApps());
    add(state.conv_arena.base, state.conv_pool_bytes, state.conv_pool_bytes);
  } else {
    const auto plane = [&](auto& storage) {
      if constexpr (requires { storage.data(); }) {
        const size_t row = size_t(g.KvDim()) * sizeof(float);
        add(storage.data(), state.swa_cap * row, live * row, g.TotalSlidingLayers());
      } else {
        const size_t row = size_t(g.KvDim()) * sizeof(uint16_t);
        add(storage, state.swa_cap * row, live * row, g.TotalSlidingLayers());
      }
    };
    plane(state.swa_k);
    plane(state.swa_v);
  }
  return result;
}

inline FullKvLayout FullKvShape(const auto& g, int context, size_t elem) {
  const size_t window = std::min(context, g.sliding_window);
  const size_t row = size_t(g.kv_heads) * g.head_dim * elem;
  if constexpr (requires { g.TotalFullApps(); }) {
    // The live ring holds only the preceding samples, not the current convolution input.
    const size_t channels = 2u * (g.kv_heads * g.head_dim + g.hidden);
    const size_t history = size_t(g.LogicalApps()) * (g.sconv_kernel - 1) * channels * sizeof(float);
    return {"inkling2", 128, 2u * g.TotalFullApps(), row, 2u * g.TotalSlidingApps(), window, history};
  } else {
    return {"muse_glimmer", 256, 2u * g.TotalFullLayers(), row, 2u * g.TotalSlidingLayers(), window, 0};
  }
}

// Draft rows are optional. A partial checkpoint keeps them when they fit
// beside the target. A disk checkpoint needs only the target: the draft
// can warm from the remaining input while the target verifies all draws.
template<class Request>
struct FullKvView {
  Request& r;
  auto operator()(size_t n) const { return FullKvPlanes(r.state, n); }

  int DraftRows() const {
    if constexpr (requires { r.dflash_state; }) {
      if (r.dflash_state) return r.dflash_state->RowsAt(r.state.pos);
    }
    if constexpr (requires { r.mtp_state; }) {
      if (r.mtp_state) return r.mtp_state->pos;
    }
    return 0;
  }
  std::vector<KvPlanes> Draft(size_t pos, int rows, bool restore) const {
    std::vector<KvPlanes> planes;
    if (rows <= 0) return planes;
    if constexpr (requires { r.dflash_state; }) {
      if (r.dflash_state) {
        auto& st = *r.dflash_state;
        const size_t row = size_t(st.geom.KvDim()) * sizeof(uint16_t);
        const size_t stride = size_t(st.geom.sliding_window) * row;
        for (auto* p : {st.k, st.v}) {
          planes.push_back({reinterpret_cast<uint8_t*>(p), stride, std::min(pos * row, stride), size_t(st.geom.layers)});
        }
        if (restore) {
          st.end = int(pos);
          st.valid = rows;
        }
      }
    }
    if constexpr (requires { r.mtp_state; }) {
      if (r.mtp_state) {
        auto& st = *r.mtp_state;
        const auto add = [&](auto& data, size_t count) {
          auto* base = [&] {
            if constexpr (requires { data.data(); }) return data.data();
            else return data;
          }();
          const size_t bytes = count * sizeof(float);
          planes.push_back({reinterpret_cast<uint8_t*>(base), bytes, bytes, 1});
        };
        for (auto& slot : st.kv) {
          const size_t live = size_t(std::min(rows, slot.capacity)) * st.geom.kv_heads * st.geom.head_dim;
          add(slot.k, live);
          add(slot.v, live);
        }
        add(st.f_rnn, st.geom.hidden);
        if (restore) st.pos = rows;
      }
    }
    return planes;
  }
};

// One batch-v1 request is one lease. The Rust scheduler parks client state
// across leases. A lease owns a table and a private ring, never a context slab.
template<class Base, class Request>
class FullKvSession : public Base {
  enum class Pass { Decode, Verify, Spec };
  using Ids = std::vector<uint64_t>;

 public:
  FullKvPool& Paged() { return *paged_; }
  bool Poisoned() const final { return poisoned_; }
  Events Step(const Ids& ids) final { return Decode(ids, Pass::Decode); }
  Events VerifyStep(const Ids& ids) final { return Decode(ids, Pass::Verify); }
  Events SpecStep(uint64_t id) final { return Decode({id}, Pass::Spec); }
  void Close(uint64_t id) final {
    auto it = requests_.find(id);
    if (it != requests_.end()) Release(it->second, false, nullptr);
  }
  void Settle() final { Mutate([&] { paged_->Settle(); }); }
  void TickMaintenance() final { Mutate([&] { paged_->TickMaintenance(); }); }
  std::string KvPoolReleaseJson(uint32_t target) final {
    return Mutate([&] { return paged_->ReleaseSegmentsJson(target); });
  }
  std::string KvPoolStatusJson() final {
    std::vector<KvSessionTelemetryItem> items;
    for (const auto& [id, r] : requests_) {
      items.push_back({.request_id = id, .pool_seq_id = r.slot_generation, .state = r.prefilled ? "decode" : "prefill",
                       .prompt_tokens = r.req.ids.size(), .generated_tokens = uint64_t(r.generated),
                       .age_s = SteadyNowSeconds() - r.lease.opened});
    }
    return paged_->StatusJson(paged_->Family(), items, items.size());
  }

 protected:
  std::map<uint64_t, Request> requests_;
  bool poisoned_ = false;
  std::unique_ptr<FullKvPool> paged_;

  void InitPool(FullKvLayout layout, SessionConfig sc, int width, int cache_mib, const std::string& identity,
                std::unique_ptr<FullKvMemory> memory = std::make_unique<FullKvMemory>()) {
    sc.slots = width;
    sc.cache_mib = cache_mib;
    interval_ = sc.prefill_checkpoint_interval;
    paged_ = std::make_unique<FullKvPool>(layout, sc, identity, std::move(memory));
  }

  template<class... Args>
  Request& Start(uint64_t id, uint64_t generation, const OpenRequest& req, int context, Args&&... args) {
    if (requests_.contains(id)) RefuseOpen(paged_->Family(), ": duplicate request id");
    paged_->CheckLane(context, req.spec > 0 ? DraftBytes(context) : 0);
    return requests_.try_emplace(id, id, generation, req, std::forward<Args>(args)...).first->second;
  }

  Events Admit(Request& r) {
    try {
      const auto& keys = r.PromptKeys();
      r.kv_tokens.reserve(keys.size());
      auto& table = r.state.page_table;
      auto* address = [&] {
        if constexpr (requires { table.get(); }) return table.get();
        else return table;
      }();
      const auto tenant = r.req.ablate ? AblatedTenant(r.req.tenant) : r.req.tenant;
      const auto hit = paged_->Open(r.lease, r.id, r.slot_generation, r.req, keys, tenant, address, r.state.max_ctx,
                                    FullKvView<Request>{r});
      if constexpr (requires { r.caching; }) r.caching = r.lease.cache;
      if (hit) Resume(r, keys, hit, r.lease.opened);
      return {OpenedEvent(r.id, r.slot_generation, r.state.max_ctx, hit)};
    } catch (const Failure& e) {
      if (e.Status() != CRUCIBLE_E_REFUSED) poisoned_ = true;
      requests_.erase(r.id);
      throw;
    } catch (...) {
      poisoned_ = true;
      requests_.erase(r.id);
      throw;
    }
  }

  size_t TryLateRestore(Request& r) {
    if (r.state.pos || r.lease.epoch == paged_->Epoch() || !paged_->CanRestore(r.req)) return 0;
    const auto start = SteadyNowSeconds();
    const auto& keys = r.PromptKeys();
    const auto n = paged_->LateRestore(r.lease, r.slot_generation, keys, FullKvView<Request>{r});
    if (n) Resume(r, keys, n, start);
    return n;
  }

  int PrefillLimit(Request& r, int rows) {
    const size_t start = r.state.pos;
    r.lease.cut = 0;
    if (!r.lease.cache) return rows;
    std::vector<ImageSpanDesc> images;
    if constexpr (requires { r.images; }) {
      for (const auto& img : r.images) images.push_back({img.offset, img.offset + img.tokens});
    }
    const auto cuts = CollectPrefillCheckpoints({.range_start = start, .range_end = start + rows,
        .prompt_len = r.req.ids.size(), .shared_prefix_tokens = r.req.shared_prefix_tokens,
        .cache_breakpoints = r.req.cache_breakpoints, .periodic_interval = interval_, .images = images,
        .exact_mode = NumericsExact(), .cache_control = r.req.cache_control, .allow_range_end = true});
    if (cuts.empty()) return rows;
    r.lease.cut = cuts.front();
    return int(cuts.front() - start);
  }
  void AfterPrefill(Request& r) {
    paged_->Written(r.lease, r.slot_generation, r.state.pos);
    if (r.kv_tokens.size() == r.req.ids.size() || r.kv_tokens.size() == r.lease.cut) CaptureState(r);
  }
  Events Complete(Events events) {
    for (auto& ev : events) {
      auto& r = requests_.at(ev.request_id);
      CopyDraftCounts(ev, r);
      if (ev.kind == CRUCIBLE_EVENT_DONE) Release(r, false, &ev);
    }
    return events;
  }
  virtual Events RunStep(const Ids& ids) = 0;
  virtual Events RunVerifyStep(const Ids& ids) { return RunStep(ids); }
  virtual Events RunSpecStep(uint64_t id) { return RunStep({id}); }
  virtual size_t DraftBytes(int) const { return 0; }
  virtual void FlushPendingDraft(Request&) {}
  virtual void DropGraphs(Request&) {}

 private:
  template<class Fn> decltype(auto) Mutate(Fn fn) {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "KV session failed, reload the engine");
    try { return fn(); }
    catch (...) { poisoned_ = true; throw; }
  }
  void Resume(Request& r, std::span<const int> keys, size_t n, double start) {
    r.state.pos = int(n);
    r.kv_tokens.assign(keys.begin(), keys.begin() + n);
    r.lease.captured = r.cached_tokens = n;
    r.cache_bytes = paged_->Checkpoints().TotalBytes();
    r.restore_seconds = SteadyNowSeconds() - start;
  }
  void CaptureState(Request& r) {
    if (!r.lease.cache || poisoned_ || r.kv_tokens.size() <= r.lease.captured ||
        r.kv_tokens.size() != size_t(r.state.pos)) return;
    const auto start = SteadyNowSeconds();
    if (r.kv_tokens.size() != paged_->WrittenTokens(r.slot_generation)) return;  // Private overflow row.
    if (r.kv_tokens.size() % kKvPageTokens) FlushPendingDraft(r);
    paged_->Save(r.slot_generation, r.lease, r.kv_tokens, r.req.cache_control == "refresh", FullKvView<Request>{r});
    r.lease.captured = r.kv_tokens.size();
    r.cache_bytes = paged_->Checkpoints().TotalBytes();
    r.capture_seconds += SteadyNowSeconds() - start;
  }
  void Release(Request& r, bool pause, Event* done) {
    const auto id = r.id;
    try {
      if (r.prefilled) CaptureState(r);
      if (pause) paged_->PauseSequence(r.lease.slot, r.slot_generation, r.lease.cache);
      else paged_->ReleaseSequence(r.lease.slot, r.slot_generation, r.lease.cache);
      if (done) {
        done->cached_tokens = r.cached_tokens;
        done->cache_bytes = paged_->Checkpoints().TotalBytes();
        done->restore_seconds = r.restore_seconds;
        done->capture_seconds = r.capture_seconds;
      }
      DropGraphs(r);
      requests_.erase(id);
    } catch (...) {
      poisoned_ = true;
      throw;
    }
  }
  void Pause(uint64_t seq, Events& events) {
    const auto it = std::ranges::find_if(requests_, [seq](const auto& item) { return item.second.slot_generation == seq; });
    if (it == requests_.end()) throw std::logic_error("inactive KV pause victim");
    auto& r = it->second;
    auto& ev = events.emplace_back(LeaseEvent(kEventPaused, r, r.state.max_ctx));
    CopyDraftCounts(ev, r);
    Release(r, true, &ev);
  }
  Ids Reserve(Ids& ids, Pass& pass, Events& events) {
    Ids limited;
    auto order = ids;
    std::ranges::sort(order, {}, [&](auto id) { return requests_.at(id).slot_generation; });
    uint32_t reserved = 0, desired = 0;
    for (auto id : order) {
      if (!requests_.contains(id)) continue;
      auto& r = requests_.at(id);
      const auto seq = r.slot_generation;
      const auto result = paged_->EnsureCapacityForStep(seq, 1, true, [&](auto victim) { Pause(victim, events); }, reserved);
      if (result == PagedCommitOutcome::SelfPaused) continue;
      if (result == PagedCommitOutcome::SingleSessionCeiling) {
        // Batch-v1 requires a token before done. The slot has a private overflow
        // page for this last row, but no pool page to commit it to.
        limited.push_back(id);
        pass = Pass::Decode;
        continue;
      }
      reserved += paged_->PagesNeededToAppend(seq, 1);
      desired += paged_->PagesNeededToAppend(seq, 1 + r.req.spec);
    }
    std::erase_if(ids, [&](auto id) { return !requests_.contains(id); });
    // Never preempt a peer for speculative guesses. The precise one-token pass always fits.
    if (pass != Pass::Decode && desired > reserved) {
      paged_->TryExpandForSpeculativePages(desired);
      if (desired > paged_->AllocatableAndEvictablePages()) pass = Pass::Decode;
    }
    return limited;
  }
  Events Decode(Ids ids, Pass pass) {
    if (poisoned_) throw Failure(CRUCIBLE_E_POISONED, "KV session failed, reload the engine");
    if (ids.empty()) RefuseOpen(paged_->Family(), ": empty step request_ids");
    std::set<uint64_t> seen;
    for (auto id : ids) {
      if (!seen.insert(id).second) RefuseOpen(paged_->Family(), ": duplicate request id in step");
      auto it = requests_.find(id);
      if (it == requests_.end()) RefuseOpen(paged_->Family(), ": unknown request");
      if (!it->second.prefilled) RefuseOpen(paged_->Family(), ": request not prefilled");
    }
    return Mutate([&] {
      Events events;
      const auto limited = Reserve(ids, pass, events);
      if (ids.empty()) return events;
      auto output = pass == Pass::Decode ? RunStep(ids) : pass == Pass::Verify ? RunVerifyStep(ids) : RunSpecStep(ids.front());
      // Commit every peer before any release can contract the pool or start a spill.
      for (auto id : ids) {
        auto& r = requests_.at(id);
        if (std::ranges::find(limited, id) != limited.end()) {
          // Preserve a natural stop or token limit, including its finish reason.
          if (std::ranges::none_of(output, [id](const Event& e) {
                return e.request_id == id && e.kind == CRUCIBLE_EVENT_DONE;
              })) {
            output.emplace_back(DoneEvent(r, false, r.state.max_ctx)).pool_limit = true;
          }
          continue;
        }
        const auto seq = r.slot_generation;
        const auto rows = std::span(r.kv_tokens).subspan(paged_->WrittenTokens(seq));
        const auto result = paged_->CommitDecodeTokens(r.lease.slot, seq, rows, r.lease.cache, false, [](auto) {});
        if (result != PagedCommitOutcome::Ok) throw std::logic_error("reserved KV page unavailable");
      }
      output = Complete(std::move(output));
      events.insert(events.end(), std::make_move_iterator(output.begin()), std::make_move_iterator(output.end()));
      return events;
    });
  }
  int interval_ = 0;
};

}  // namespace crucible::ffi
