// Strict FIFO admission controller with head-of-line reservation and LIFO preemption for KvPagePool.
#pragma once

#include "kv_page_pool.h"

namespace crucible {

// Strict FIFO admission controller with starvation-free head-of-line reservation and
// deadlock-free LIFO preemption when active sequences collectively grow to 100% of pool capacity.
class FifoAdmissionController {
 public:
  explicit FifoAdmissionController(KvPagePool& pool) : pool_(pool) {}

  size_t QueueSize() const noexcept { return queue_.size(); }
  uint64_t CompletionEpoch() const noexcept { return completion_epoch_; }

  std::optional<uint64_t> FrontRequestId() const noexcept {
    return queue_.empty() ? std::nullopt : std::optional<uint64_t>(queue_.front().request.request_id);
  }

  bool IsQueued(uint64_t request_id) const noexcept { return queued_ids_.contains(request_id); }

  // Enqueues an incoming request in strict FIFO order and attempts immediate head-of-line admission.
  AdmitResult Submit(SequenceRequest request, PoolClock clock) {
    AdmitResult res;
    if (request.prompt_tokens.empty()) {
      res.status = AdmitStatus::RejectedEmpty;
      return res;
    }
    if (request.request_id == 0 || pool_.HasSequence(request.request_id) ||
        queued_ids_.contains(request.request_id)) {
      res.status = AdmitStatus::RejectedDuplicate;
      return res;
    }
    if (request.prompt_tokens.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      res.status = AdmitStatus::RejectedExceedsPool;
      return res;
    }
    const size_t prompt_pages = KvPagePool::PagesForTokens(request.prompt_tokens.size());
    if (prompt_pages > pool_.MaxTotalPages()) {
      res.status = AdmitStatus::RejectedExceedsPool;
      return res;
    }

    const uint64_t id = request.request_id;
    const uint64_t order = ++next_arrival_order_;
    queued_ids_.insert(id);
    queue_.push_back(QueuedRequest{std::move(request), order, false, 0});

    // Only attempt admission if this request is at the FIFO head (strict head-of-line reservation).
    if (queue_.size() == 1) {
      if (TryAdmitSingleFront(clock, &res)) {
        return res;
      }
    }

    res.status = AdmitStatus::Queued;
    res.queue_position = queue_.size() - 1;
    return res;
  }

  // Admits waiting requests strictly from the front of the FIFO queue until the head cannot fit.
  std::vector<uint64_t> TryAdmitFront(PoolClock clock) {
    std::vector<uint64_t> admitted;
    while (!queue_.empty()) {
      AdmitResult single;
      if (!TryAdmitSingleFront(clock, &single)) break;
      admitted.push_back(last_admitted_id_);
    }
    return admitted;
  }

  // Grows an active sequence by `tokens`. When active sequences fill 100% of pool capacity with
  // zero evictable cold pages, preempts the newest active sequence (LIFO) back to the FIFO queue
  // in original arrival order to guarantee deadlock-free forward progress.
  GrowResult AppendTokens(uint64_t request_id, std::span<const int32_t> tokens, PoolClock clock,
                          bool canonicalize_completed = true) {
    if (!pool_.HasSequence(request_id)) {
      GrowResult res;
      res.status = GrowStatus::UnknownSequence;
      return res;
    }

    GrowResult res = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
    if (res.status == GrowStatus::Ok || res.status == GrowStatus::ExceedsPoolCapacity) {
      return res;
    }

    // Pool is at 100% active/spilling capacity with insufficient evictable cold pages.
    if (!pool_.PagesNeededToAppend(request_id, tokens.size()).has_value()) {
      res.status = GrowStatus::UnknownSequence;
      return res;
    }

    // Last-resort LIFO preemption only when multiple active sequences contend for 100% of the pool.
    std::vector<uint64_t> preempted;
    while (pool_.ActiveSequenceCount() > 1) {
      const auto newest = pool_.NewestActiveSequence(0);
      if (!newest.has_value()) break;

      if (*newest == request_id) {
        // The requester itself is the newest active sequence: preempt itself (LIFO) so older
        // active sequences never suffer priority inversion or livelock.
        PreemptActiveSequence(request_id);
        preempted.push_back(request_id);
        GrowResult out;
        out.status = GrowStatus::Preempted;
        out.preempted_request_ids = std::move(preempted);
        return out;
      }

      PreemptActiveSequence(*newest);
      preempted.push_back(*newest);

      // Recompute need after preemption: releasing a sibling can drop a CoW requirement to 0.
      const auto cur_need = pool_.PagesNeededToAppend(request_id, tokens.size());
      const PoolCounts counts = pool_.Counts();
      if (cur_need.has_value() &&
          uint64_t(pool_.AllocatableFreePages()) + uint64_t(counts.cold_cached_pages) >= uint64_t(*cur_need)) {
        GrowResult retry = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
        retry.preempted_request_ids = std::move(preempted);
        return retry;
      }
    }

    // Only one active sequence remains. Either it awaits in-flight SSD spills or exceeds total_pages.
    GrowResult final_try = pool_.AppendTokens(request_id, tokens, clock, canonicalize_completed);
    final_try.preempted_request_ids = std::move(preempted);
    return final_try;
  }

  // Zero-copy fork of an active sequence registered with the controller's arrival order.
  // Refuses forks while any request waits in the FIFO queue so forks cannot starve the FIFO head.
  bool ForkSequence(uint64_t src_request_id, uint64_t dst_request_id) {
    if (!queue_.empty()) return false;
    if (src_request_id == 0 || dst_request_id == 0 || pool_.HasSequence(dst_request_id) ||
        queued_ids_.contains(dst_request_id)) {
      return false;
    }
    const uint64_t order = ++next_arrival_order_;
    if (!pool_.ForkSequence(src_request_id, dst_request_id, order)) return false;
    arrival_orders_[dst_request_id] = order;
    if (const auto it = max_new_tokens_.find(src_request_id); it != max_new_tokens_.end()) {
      max_new_tokens_[dst_request_id] = it->second;
    }
    return true;
  }

  // Finishes an active sequence, advances the completion epoch, and admits ready FIFO heads.
  std::vector<uint64_t> CompleteSequence(uint64_t request_id, PoolClock clock) {
    if (!pool_.ReleaseSequence(request_id, /*keep_in_cache=*/true)) return {};
    max_new_tokens_.erase(request_id);
    arrival_orders_.erase(request_id);
    ++completion_epoch_;
    return TryAdmitFront(clock);
  }

  // Cancels a queued or active sequence, releases its pages, and admits ready FIFO heads.
  std::vector<uint64_t> CancelSequence(uint64_t request_id, PoolClock clock, bool keep_prefix = true) {
    if (queued_ids_.erase(request_id) > 0) {
      auto it = std::find_if(queue_.begin(), queue_.end(),
                             [request_id](const QueuedRequest& q) { return q.request.request_id == request_id; });
      if (it != queue_.end()) queue_.erase(it);
      return TryAdmitFront(clock);
    }
    if (!pool_.ReleaseSequence(request_id, keep_prefix)) return {};
    max_new_tokens_.erase(request_id);
    arrival_orders_.erase(request_id);
    ++completion_epoch_;
    return TryAdmitFront(clock);
  }

  // Completes an async SSD spill and immediately retries head-of-line FIFO admission.
  std::vector<uint64_t> CompleteSpill(int32_t page_id, bool succeeded, PoolClock clock) {
    if (!pool_.CompleteSpill(page_id, succeeded)) return {};
    return TryAdmitFront(clock);
  }

  // Verifies both KvPagePool invariants and FIFO controller invariants.
  void CheckInvariants() const {
    pool_.CheckInvariants();
    if (queue_.size() != queued_ids_.size()) {
      throw std::logic_error("FIFO queue size disagrees with queued_ids set");
    }
    uint64_t prev_order = 0;
    for (const auto& item : queue_) {
      if (!queued_ids_.contains(item.request.request_id)) {
        throw std::logic_error("queued request missing from queued_ids set");
      }
      if (pool_.HasSequence(item.request.request_id)) {
        throw std::logic_error("request is simultaneously active and queued");
      }
      if (item.arrival_order <= prev_order) {
        throw std::logic_error("FIFO queue is not strictly ordered by arrival_order");
      }
      prev_order = item.arrival_order;
    }
  }

 private:
  struct QueuedRequest {
    SequenceRequest request;
    uint64_t arrival_order = 0;
    bool preempted = false;
    uint64_t preempt_epoch = 0;
  };

  bool TryAdmitSingleFront(PoolClock clock, AdmitResult* out_result) {
    if (queue_.empty()) return false;
    const QueuedRequest& head = queue_.front();
    // Prevent immediate thrash re-admission of a preempted sequence until an active sequence completes.
    if (head.preempted && pool_.ActiveSequenceCount() > 0 && completion_epoch_ == head.preempt_epoch) {
      return false;
    }
    const PrefixPlan plan = pool_.PlanPrefix(head.request.tenant, head.request.prompt_tokens, head.request.images,
                                             std::numeric_limits<size_t>::max(), head.request.chain);
    if (!pool_.CanAdmitPlan(plan)) return false;

    const uint64_t id = head.request.request_id;
    const uint64_t order = head.arrival_order;
    const uint32_t max_new = head.request.max_new_tokens;
    const bool ok = pool_.OpenSequence(id, head.request.tenant, head.request.prompt_tokens, head.request.images, clock,
                                       order, out_result, std::numeric_limits<size_t>::max(),
                                       /*canonicalize_unmatched=*/true, head.request.chain);
    if (!ok) return false;

    queued_ids_.erase(id);
    queue_.pop_front();
    arrival_orders_[id] = order;
    max_new_tokens_[id] = max_new;
    last_admitted_id_ = id;
    return true;
  }

  void PreemptActiveSequence(uint64_t victim_id) {
    const uint32_t max_new = max_new_tokens_.contains(victim_id) ? max_new_tokens_[victim_id] : 0;
    auto snap = pool_.SnapshotSequenceRequest(victim_id, max_new);
    const uint64_t order = arrival_orders_.contains(victim_id) ? arrival_orders_[victim_id] : ++next_arrival_order_;
    pool_.ReleaseSequence(victim_id, /*keep_in_cache=*/true);
    pool_.RecordPreemption();
    max_new_tokens_.erase(victim_id);
    arrival_orders_.erase(victim_id);

    if (!snap.has_value()) return;
    QueuedRequest requeued{std::move(*snap), order, true, completion_epoch_};
    queued_ids_.insert(victim_id);
    auto pos = std::lower_bound(queue_.begin(), queue_.end(), order,
                                [](const QueuedRequest& q, uint64_t ord) { return q.arrival_order < ord; });
    queue_.insert(pos, std::move(requeued));
  }

  KvPagePool& pool_;
  std::deque<QueuedRequest> queue_;
  std::unordered_set<uint64_t> queued_ids_;
  std::unordered_map<uint64_t, uint64_t> arrival_orders_;
  std::unordered_map<uint64_t, uint32_t> max_new_tokens_;
  uint64_t next_arrival_order_ = 0;
  uint64_t completion_epoch_ = 0;
  uint64_t last_admitted_id_ = 0;
};

}  // namespace crucible
