// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../model/nemochonk/schema.h"
#include "../runtime/kv_page_pool.h"
#include <algorithm>
#include <cstdint>
#include <deque>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

struct NemoPagedOptions {
  uint32_t kv_pool_pages = 0;
  uint32_t kv_pages_per_segment = 0;
  uint32_t kv_min_segments = 0;
  uint32_t kv_max_segments = 0;
  uint64_t reserve_bytes = uint64_t(8192) << 20;
  double idle_shrink_seconds = 45.0;
  double cold_max_idle_seconds = 0.0;
  std::string state_dir;
  int state_disk_gib = 64;
  int state_disk_write_gib_per_day = 300;
  int state_disk_max_temp_c = 0;
  int state_disk_write_delay_ms = 0;
  int prefill_checkpoint_interval = 0;
};

// The general FifoAdmissionController publishes unmatched blocks at admission.
// Nemo must reserve the full prompt but keep unwritten pages private, including
// when a queued request wakes after its safe prefix has changed residency.
class NemoPromptFifo {
  struct Pending {
    SequenceRequest request;
    size_t match_limit;
    uint64_t order;
  };
  KvPagePool& pool_;
  std::deque<Pending> queue_;
  uint64_t order_ = 0;

  bool Admit(const Pending& p, PoolClock clock, AdmitResult* result) {
    const auto& r = p.request;
    return pool_.OpenSequence(r.request_id, r.tenant, r.prompt_tokens, r.images, clock, p.order,
                              result, p.match_limit, /*canonicalize_unmatched=*/false);
  }
 public:
  explicit NemoPromptFifo(KvPagePool& pool) : pool_(pool) {}
  size_t QueueSize() const noexcept { return queue_.size(); }
  bool IsQueued(uint64_t id) const {
    return std::any_of(queue_.begin(), queue_.end(), [id](const Pending& p) { return p.request.request_id == id; });
  }
  AdmitResult Submit(SequenceRequest request, size_t match_limit, PoolClock clock) {
    if (request.prompt_tokens.empty()) return {AdmitStatus::RejectedEmpty};
    const auto id = request.request_id;
    if (!id || pool_.HasSequence(id) || IsQueued(id)) return {AdmitStatus::RejectedDuplicate};
    if (request.prompt_tokens.size() > size_t(std::numeric_limits<int32_t>::max()) ||
        KvPagePool::PagesForTokens(request.prompt_tokens.size()) > pool_.MaxTotalPages())
      return {AdmitStatus::RejectedExceedsPool};
    Pending pending{std::move(request), match_limit, ++order_};
    AdmitResult result;
    if (queue_.empty() && Admit(pending, clock, &result)) return result;
    result.queue_position = queue_.size();
    queue_.push_back(std::move(pending));
    return result;
  }
  std::vector<uint64_t> TryAdmitFront(PoolClock clock) {
    std::vector<uint64_t> admitted;
    while (!queue_.empty() && Admit(queue_.front(), clock, nullptr)) {
      admitted.push_back(queue_.front().request.request_id);
      queue_.pop_front();
    }
    return admitted;
  }
  std::vector<uint64_t> CompleteSequence(uint64_t id, PoolClock clock) {
    if (!pool_.ReleaseSequence(id, /*keep_in_cache=*/true)) return {};
    return TryAdmitFront(clock);
  }
  std::vector<uint64_t> CancelSequence(uint64_t id, PoolClock clock, bool keep_prefix = true) {
    const auto removed = std::erase_if(queue_, [id](const Pending& p) { return p.request.request_id == id; });
    if (!removed && !pool_.ReleaseSequence(id, keep_prefix)) return {};
    return TryAdmitFront(clock);
  }
  std::vector<uint64_t> CompleteSpill(int32_t page, bool success, PoolClock clock) {
    if (!pool_.CompleteSpill(page, success)) return {};
    return TryAdmitFront(clock);
  }
  void CheckInvariants() const {
    pool_.CheckInvariants();
    for (const auto& p : queue_)
      if (pool_.HasSequence(p.request.request_id)) throw std::logic_error("active request in prompt queue");
  }
};

inline StateTenant NemoRoutedTenant(const StateTenant& tenant, MoeRoute route,
                                    std::string_view router_bias_sha256 = {}) {
  static constexpr char kTag[] = "crucible-nemochonk-route-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(tenant.data(), tenant.size());
  HashLittleEndian32(sha, uint32_t(route.top_k));
  HashLittleEndian32(sha, uint32_t(route.alpha_norm));
  if (route.bias && !router_bias_sha256.empty()) {
    static constexpr char kBiasTag[] = "|router_bias_v1:";
    sha.Update(reinterpret_cast<const uint8_t*>(kBiasTag), sizeof(kBiasTag) - 1);
    sha.Update(reinterpret_cast<const uint8_t*>(router_bias_sha256.data()), router_bias_sha256.size());
  }
  return sha.Digest();
}

// The rows where a sequence changed between native and routed experts. The first change starts routed rows.
// Equal tokens can have different histories: a follow-up reads part of an evicted reply again, or one prompt
// holds what another request generated. KV and recurrent state depend on every earlier row, so the tenant
// of each block covers every change before the end of that block.
struct NemoRouteHistory {
  StateTenant route{};  // from RoutedTenant
  std::vector<int> changes;

  bool operator==(const NemoRouteHistory& o) const {
    return changes == o.changes && (changes.empty() || route == o.route);
  }
  bool Routed() const { return !changes.empty(); }
  bool RoutedAt(int row) const {
    return (std::upper_bound(changes.begin(), changes.end(), row) - changes.begin()) % 2 == 1;
  }
  // Returns true when row starts a new span.
  bool Note(int row, bool routed) {
    if (routed == (changes.size() % 2 == 1)) return false;
    changes.push_back(row);
    return true;
  }
  size_t CountBefore(size_t rows) const {
    return size_t(std::lower_bound(changes.begin(), changes.end(), int(rows)) - changes.begin());
  }
  NemoRouteHistory Prefix(size_t rows) const {
    return {route, {changes.begin(), changes.begin() + std::ptrdiff_t(CountBefore(rows))}};
  }
  TenantChain Chain() const {
    TenantChain chain;
    StateTenant tenant = route;
    for (const int row : changes) {
      Sha256 sha;
      sha.Update(tenant.data(), tenant.size());
      HashLittleEndian32(sha, uint32_t(row));
      tenant = sha.Digest();
      const size_t block = size_t(row) / kKvPageTokens;
      if (chain.empty() || chain.back().first_block != block) chain.push_back({block, tenant});
      else chain.back().tenant = tenant;
    }
    return chain;
  }
};

// Keep an identity check, not a second copy of each parked million-token transcript.
struct NemoPausedRoutes {
  uint64_t id;
  size_t prefix_size;
  BlockDigest prefix_digest;
  bool explicit_only;  // A close may be a cancellation, not a yield.
  size_t start;
  NemoRouteHistory routes;

  static BlockDigest Digest(std::span<const int> ids) {
    Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(ids.data()), ids.size_bytes());
    return sha.Digest();
  }
  bool Matches(uint64_t pause_id, const StateTenant& tenant, size_t prompt, std::span<const int> ids) const {
    return (pause_id ? id == pause_id : !explicit_only) && routes.route == tenant && start == prompt &&
           prefix_size <= ids.size() && prefix_digest == Digest(ids.first(prefix_size));
  }
};

}  // namespace crucible::nemochonk
