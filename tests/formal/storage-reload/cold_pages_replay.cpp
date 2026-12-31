// Replays the traces of cold_pages.qnt against the real KvPagePool. The steps call the private operations of the pool that a
// request, a reload, an eviction and the idle timer use. After each step CheckInvariants reads the whole pool too.
#include "wire.h"

#include <algorithm>
#include <map>

#include <engine/runtime/kv_page_pool.h>

namespace {

using namespace crucible;

constexpr uint32_t kPages = 2, kSegments = 3;

class World {
 public:
  World() : pool_(Config()) {}

  void Do(const wire::Step& step) {
    const std::string& action = step.action;
    const PoolClock clock{double(now_), 1, 40.0};
    if (action == "load") {
      const int k = step.Int("k");
      std::vector<int32_t> tokens(kKvPageTokens, k);
      const PageKey key{kLocalTenant, ComputePrefixBlockHash(kLocalTenant, BlockDigest{}, tokens, BlockDigest{}), BlockDigest{}};
      uint32_t node = kInvalidTreeNode;
      if (!pool_.RestoreColdPageAfter(node, key, tokens, clock, [](int32_t) {})) wire::Fail("the reload has no page");
      nodes_[k] = node;
      pool_.nodes_[node].gdp_checkpoint = GdpCheckpointMeta{uint64_t(k), kKvPageTokens, 1};
      ++pool_.gdp_checkpoint_count_;
      ++pool_.gdp_checkpoint_bytes_;
    } else if (action == "open") {
      // The request that holds the page, for CheckInvariants.
      const int k = step.Int("k");
      KvPagePool::ActiveSequence request;
      request.request_id = uint64_t(k);
      request.tokens.assign(kKvPageTokens, k);
      request.page_ids = {PageOf(k)};
      request.block_hashes = {pool_.nodes_[nodes_.at(k)].key.prefix_block_hash};
      pool_.sequences_.emplace(uint64_t(k), std::move(request));
      pool_.PinTreeNodeActive(nodes_.at(k), /*promote=*/false);
    } else if (action == "release") {
      pool_.sequences_.erase(uint64_t(step.Int("k")));
      pool_.ReleaseActivePage(PageOf(step.Int("k")), /*keep_in_cache=*/true);
    } else if (action == "evict") {
      const int k = step.Int("k");
      pool_.EvictColdLeafOfSegment(nodes_.at(k), pool_.SegmentIndex(PageOf(k)), clock, step.Bool("spill"));
      nodes_.erase(k);
    } else if (action == "spillEnds") {
      if (!pool_.CompleteSpill(step.Int("pid"), true)) wire::Fail("no such spill");
    } else if (action == "ageScan") {
      pool_.ExpireColdPages(double(now_));
    } else if (action == "reachScan") {
      const std::string& kept = step.Str("kept");
      pool_.ExpireStrandedPages(double(now_), {}, [&](uint64_t id) { return kept.find(std::to_string(id)) != kept.npos; });
    } else if (action == "tick") {
      ++now_;
    } else if (action == "expand") {
      if (!pool_.ExpandSegment()) wire::Fail("no new segment");
    } else if (action == "shrink") {
      if (!pool_.BeginShrinkTailSegment(clock, /*allow_spill_cold=*/false).started) wire::Fail("no shrink");
      std::erase_if(nodes_, [&](const auto& entry) { return !pool_.nodes_[entry.second].alive; });
    } else if (action == "finalize") {
      if (!pool_.FinalizeShrinkTailSegment(pool_.TailSegmentId())) wire::Fail("the last segment does not leave");
    } else {
      wire::Fail("unknown action");
    }
    try {
      pool_.CheckInvariants();
    } catch (const std::exception& error) {
      wire::Fail(std::string("CheckInvariants: ") + error.what());
    }
  }

  std::string State() const {
    std::ostringstream out;
    out << "now=" << now_ << " expired=" << pool_.expired_cold_pages_;
    for (size_t s = 0; s < pool_.segments_.size(); ++s) {
      const auto& seg = pool_.segments_[s];
      out << " | " << (seg.state == SegmentState::Retiring ? "retiring " : "") << "cold=" << seg.pages_cold
          << " expired=" << seg.pages_expired << " free=";
      for (const int32_t pid : seg.free_list) out << pid << ",";
      for (size_t pid = s * kPages; pid < (s + 1) * kPages; ++pid) {
        const auto& page = pool_.pages_[pid];
        out << " " << Name(page.state);
        if (page.state == PageState::Active || page.state == PageState::ColdCached)
          out << KeyOf(page.tree_node) << ":" << page.cold_since_s << (page.expired ? "x" : "");
      }
    }
    return out.str();
  }

 private:
  static KvPagePoolConfig Config() {
    KvPagePoolConfig config;
    config.page_bytes = 1;
    config.pages_per_segment = kPages;
    config.min_segments = 1;
    config.initial_segments = 2;
    config.max_segments = kSegments;
    config.cold_max_idle_seconds = 2;  // IDLE_TICKS of the traces
    return config;
  }
  static const char* Name(PageState state) {
    return state == PageState::Free ? "free" : state == PageState::Active ? "active" : state == PageState::ColdCached ? "cold" : "spilling";
  }
  int32_t PageOf(int k) const { return pool_.nodes_[nodes_.at(k)].page_id; }
  int KeyOf(uint32_t node) const {
    for (const auto& [k, id] : nodes_) if (id == node) return k;
    return 0;
  }

  KvPagePool pool_;
  std::map<int, uint32_t> nodes_;  // conversation, tree node
  int now_ = 0;
};

}  // namespace

int main() {
  return wire::Main("cold_pages", [](const wire::Trace& trace) {
    World world;
    for (const wire::Step& step : trace) {
      wire::At(step);
      if (step.number) world.Do(step);
      wire::Compare(step, world.State());
    }
  });
}
