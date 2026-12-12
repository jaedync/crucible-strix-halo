// Test-only forward results behind the same GLM command parser, leases and event serializer as the GPU plugin.
#include "../../../engine/ffi/glm5next_backend.h"

namespace crucible::ffi {
namespace {
class FixtureSession final : public glm5next::Glm5NextHostSession {
 public:
  FixtureSession(const crucible::glm5next::Glm5NextConfig& cfg, int slots, const EngineInfo& info)
      : Glm5NextHostSession(cfg, slots, info.context), grid_(info.prefill_rows) {}

  Events Open(uint64_t id, const OpenRequest& req) override {
    auto events = Glm5NextHostSession::Open(id, req);
    requests_[id] = {req, events.front().slot_generation};
    return events;
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>&, int, const PartCallback&) override {
    auto& r = requests_.at(id);
    r.pos = std::min(r.req.ids.size(), r.pos + grid_);
    if (r.pos < r.req.ids.size()) return YieldPrefill(r.pos);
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
    size_t pos = 0;
  };
  size_t grid_;
  std::map<uint64_t, Request> requests_;
};

class FixtureEngine final : public glm5next::Glm5NextHostEngine {
 public:
  using Glm5NextHostEngine::Glm5NextHostEngine;
  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    return std::make_unique<FixtureSession>(cfg_, config.slots, info_);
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
