// Test-only forward results behind the same GLM command parser, leases and event serializer as the GPU plugin.
#include "../../../engine/ffi/glm5next_backend.h"
#include "../../../engine/serve/batch_conversation_cache.h"

namespace crucible::ffi {
namespace {
class FixtureSession final : public glm5next::Glm5NextHostSession {
 public:
  FixtureSession(const crucible::glm5next::Glm5NextConfig& cfg, const SessionConfig& session, const EngineInfo& info)
      : Glm5NextHostSession(cfg, session.slots, info.context, session), grid_(info.prefill_rows),
        cache_(size_t(session.cache_mib) << 20, {}, session.slots, 0) {}

  Events Open(uint64_t id, const OpenRequest& req) override {
    auto events = Glm5NextHostSession::Open(id, req);
    auto& r = requests_[id];
    r.req = req;
    r.generation = events.front().slot_generation;
    r.policy.prefill_rows = grid_;
    r.policy.tenant = req.tenant;
    if (req.cache_control == "auto") {
      auto hit = cache_.Find(req.ids, r.policy, 0, req.ids.size() - 1, grid_, req.spec > 0);
      if (hit) r.pos = r.cached = events.front().cached_tokens = hit->snapshot->hist.size();
    }
    return events;
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) override {
    auto& r = requests_.at(id);
    r.pos = std::min(r.req.ids.size(), r.pos + size_t(grid_));
    if (r.pos < r.req.ids.size()) {
      if (r.req.cache_control != "bypass") {
        const size_t boundary = r.req.cache_prefix_tokens ? size_t(r.req.cache_prefix_tokens) : r.req.ids.size() - 1;
        for (const auto& cut : BatchCacheFrontiers(r.req.ids.size(), boundary, grid_, r.req.shared_prefix_tokens)) {
          if (r.pos != cut.position) continue;
          cache_.Capture(r.req.ids, r.policy, cut, r.pos * sizeof(int), UINT64_MAX, [&] {
            auto resume = BatchFrontierResume(r.pos, 0);
            if (r.req.spec) {
              resume.have_carry = true;
              resume.mpos = int(r.pos - 1);
            }
            return std::make_shared<Snapshot>(Snapshot{{r.req.ids.begin(), r.req.ids.begin() + r.pos}, resume});
          });
        }
      }
      return YieldPrefill(r.pos);
    }
    return Step({id});
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    Events events;
    for (auto id : ids) {
      auto& r = requests_.at(id);
      Event e;
      e.request_id = id;
      e.slot_generation = r.generation;
      e.kind = CRUCIBLE_EVENT_TOKEN;
      e.token = r.req.ids.back();
      events.push_back(e);
      if (++r.generated == r.req.max_tokens) {
        e.cached_tokens = r.cached;
        e.kind = CRUCIBLE_EVENT_DONE;
        e.prompt_tokens = r.req.ids.size();
        e.completion_tokens = r.generated;
        events.push_back(e);
        Close(id);
      }
    }
    return events;
  }
  Events VerifyStep(const std::vector<uint64_t>& ids) override { return Step(ids); }
  void Close(uint64_t id) override {
    requests_.erase(id);
    Glm5NextHostSession::Close(id);
  }

 private:
  struct Request {
    OpenRequest req;
    uint64_t generation;
    int generated = 0;
    size_t pos = 0, cached = 0;
    ConversationPolicy policy;
  };
  struct Snapshot {
    std::vector<int> hist;
    ConversationResume resume;
  };
  int grid_;
  BatchConversationCache<Snapshot> cache_;
  std::map<uint64_t, Request> requests_;
};

class FixtureEngine final : public glm5next::Glm5NextHostEngine {
 public:
  using Glm5NextHostEngine::Glm5NextHostEngine;
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<FixtureSession>(cfg_, config, info_);
  }
};
}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  return std::make_unique<FixtureEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  return std::make_unique<glm5next::Glm5NextHostServe>(config, std::move(sink), LoadEngineBackend);
}
}  // namespace crucible::ffi
