// The CPU fake engine behind the C ABI (fake_backend.h has the rules). Single-threaded: the C layer admits only the
// owner thread. Every device command counts toward fail_op; argument checks run before the count.
#include "fake_backend.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../runtime/engine_start_switches.h"
#include "../runtime/fatal.h"
#include "backend.h"

namespace crucible::ffi {
namespace {

struct FakeOptions {
  bool load_error = false;
  long fail_op = 0;
  int error_token = -1;
  long hip_fail_op = 0;     // the Nth device command reports a HIP failure (crucible::HipFailed, as HIP_OK does)
  bool hip_fail_load = false;
  bool hip_fail_free = false;
  long hip_fail_cleanup_op = 0;
  long hip_fail_unwind_op = 0;
  bool hip_fail_logits = false;
  bool hip_fail_session = false;
  bool hip_fail_session_free = false;
  bool hip_count_session = false;
  bool hip_count_load = false;
  long hip_switch_op = 0;
};

long ParseNumber(const std::string& word, const std::string& text) {
  long value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < 0)
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "bad number in fake option: " + word);
  return value;
}

FakeOptions ParseOptions(const std::string& checkpoint) {
  if (checkpoint != "fake" && checkpoint.rfind("fake:", 0) != 0)
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "the fake engine library loads only \"fake\" checkpoints");
  FakeOptions options;
  size_t at = 4;
  while (at < checkpoint.size()) {
    const size_t end = std::min(checkpoint.find(':', at + 1), checkpoint.size());
    const std::string word = checkpoint.substr(at + 1, end - at - 1);
    if (word == "load_error") options.load_error = true;
    else if (word.rfind("fail_op=", 0) == 0) options.fail_op = ParseNumber(word, word.substr(8));
    else if (word.rfind("error_token=", 0) == 0) options.error_token = int(ParseNumber(word, word.substr(12)));
    else if (word.rfind("hip_fail_op=", 0) == 0) options.hip_fail_op = ParseNumber(word, word.substr(12));
    else if (word == "hip_fail_load") options.hip_fail_load = true;
    else if (word == "hip_fail_free") options.hip_fail_free = true;
    else if (word.rfind("hip_fail_cleanup_op=", 0) == 0)
      options.hip_fail_cleanup_op = ParseNumber(word, word.substr(20));
    else if (word.rfind("hip_fail_unwind_op=", 0) == 0) options.hip_fail_unwind_op = ParseNumber(word, word.substr(19));
    else if (word == "hip_fail_logits") options.hip_fail_logits = true;
    else if (word == "hip_fail_session") options.hip_fail_session = true;
    else if (word == "hip_fail_session_free") options.hip_fail_session_free = true;
    else if (word == "hip_count_session") options.hip_count_session = true;
    else if (word == "hip_count_load") options.hip_count_load = true;
    else if (word.rfind("hip_switch_op=", 0) == 0) options.hip_switch_op = ParseNumber(word, word.substr(14));
    else throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "unknown fake option: " + word);
    at = end;
  }
  return options;
}

// State that the engine and its sessions share: the device command count and the last pass's greedy rows.
// A destructor that frees device memory and sees a HIP error (an earlier asynchronous fault shows up at hipFree).
struct FakeCleanup {
  ~FakeCleanup() {
    crucible::HipCleanupFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "fake hipFree in a destructor");
  }
};

struct FakeDevice {
  FakeOptions options;
  long ops = 0;
  std::vector<int> last_rows;
};

struct FakeRequest {
  uint64_t id = 0, generation = 0;
  int slot = 0;
  OpenRequest request;
  uint64_t hash = 0;
  std::set<int> stops;
  size_t cursor = 0, count = 0;
  int last = -1;  // the last published token; -1 until the prompt ends
  bool spec = false, error = false;
  int64_t proposed = 0, accepted = 0, steps = 0;
};

class FakeSession final : public SessionBackend {
 public:
  FakeSession(FakeDevice& device, int context, int slots)
      : device_(device), context_(context), slots_(slots), generations_(size_t(slots), 0) {}
  ~FakeSession() override {
    if (device_.options.hip_fail_session_free) const FakeCleanup cleanup;
  }
  FakeSession(const FakeSession&) = delete;
  FakeSession& operator=(const FakeSession&) = delete;

  SessionInfo Info() const override { return {slots_, context_, fake::kLogitRows}; }
  bool Poisoned() const override { return poisoned_; }

  Events Open(uint64_t id, const OpenRequest& request) override {
    if (id == 0 || active_.contains(id)) throw std::invalid_argument("request ID must be unique and positive");
    if (active_.size() >= size_t(slots_)) throw std::invalid_argument("all sequence slots are in use");
    CheckRequest(request);
    auto state = std::make_unique<FakeRequest>();
    state->id = id;
    state->slot = FreeSlot();
    state->generation = ++generations_[size_t(state->slot)];
    state->request = request;
    state->hash = fake::PromptHash(request.ids);
    state->stops = request.default_stop ? std::set<int>{fake::kEos, fake::kEndOfTurn}
                                        : std::set<int>(request.stop_ids.begin(), request.stop_ids.end());
    state->spec = request.spec > 0 && request.max_tokens > 1;
    state->error = std::find(request.ids.begin(), request.ids.end(), device_.options.error_token) != request.ids.end();
    Event opened;
    opened.kind = CRUCIBLE_EVENT_OPENED;
    opened.request_id = id;
    opened.slot_generation = state->generation;
    opened.slot_context = context_;
    active_[id] = std::move(state);
    return {opened};
  }

  Events Prefill(uint64_t id, const std::vector<uint64_t>& decoders, int every, const PartCallback& part) override {
    if (!active_.contains(id) || active_.at(id)->last >= 0)
      throw std::invalid_argument("request is not waiting for prefill");
    if (!decoders.empty()) {
      if (every <= 0 || !part) throw std::invalid_argument("interleaved prefill needs a layer interval and a sink");
      CheckDecoding(decoders, false);
    }
    DeviceOp();
    FakeRequest& state = *active_.at(id);
    if (state.error) {
      Event failed = Base(state, CRUCIBLE_EVENT_ERROR);
      failed.message = "fake request error: the prompt holds token " + std::to_string(device_.options.error_token);
      active_.erase(id);
      return {failed};
    }
    state.cursor = std::min(state.cursor + size_t(fake::kPrefillChunk), state.request.ids.size());
    if (!decoders.empty()) part(Verify(decoders));
    if (state.cursor < state.request.ids.size()) return {};
    device_.last_rows.clear();
    return Emit(state, 1);
  }

  Events Step(const std::vector<uint64_t>& ids) override {
    CheckDecoding(ids, true);
    DeviceOp();
    device_.last_rows.clear();
    Events events;
    for (const uint64_t id : ids) Append(events, Emit(*active_.at(id), 1));
    return events;
  }

  Events VerifyStep(const std::vector<uint64_t>& ids) override {
    CheckDecoding(ids, false);
    DeviceOp();
    return Verify(ids);
  }

  Events SpecStep(uint64_t id) override {
    if (!active_.contains(id) || active_.at(id)->last < 0 || !active_.at(id)->spec)
      throw std::invalid_argument("spec_step needs an active speculative request after prefill");
    DeviceOp();
    device_.last_rows.clear();
    return Speculate(*active_.at(id));
  }

  void Settle() override {}

  // As BatchSession::Close, a close of an inactive request throws: the C layer must skip it.
  void Close(uint64_t id) override {
    if (active_.erase(id) == 0) throw std::invalid_argument("close of a request that is not active");
  }

 private:
  void CheckRequest(const OpenRequest& r) const {
    if (r.ids.empty() || r.max_tokens < 1 || r.ids.size() + size_t(r.max_tokens) > size_t(context_))
      throw std::invalid_argument("nonempty prompt and positive max_tokens must fit the configured context");
    if (r.temperature < 0 || r.top_k < 0 || r.top_k > fake::kVocab || r.top_p < 0 || r.top_p > 1 || r.min_p < 0 ||
        r.min_p > 1 || r.presence_penalty < -2 || r.presence_penalty > 2 || r.frequency_penalty < -2 ||
        r.frequency_penalty > 2 || r.repetition_penalty < 0.01 || r.repetition_penalty > 2)
      throw std::invalid_argument("invalid sampling values");
  }

  int FreeSlot() const {
    for (int slot = 0; slot < slots_; ++slot) {
      bool used = false;
      for (const auto& [id, state] : active_) used |= state->slot == slot;
      if (!used) return slot;
    }
    throw std::invalid_argument("all sequence slots are in use");
  }

  // Requests that decode: active, past their prompt, unique; a plain step takes no speculative request.
  void CheckDecoding(const std::vector<uint64_t>& ids, bool plain) const {
    if (ids.empty() || ids.size() > size_t(slots_)) throw std::invalid_argument("a step needs 1 to slots requests");
    std::set<uint64_t> unique;
    for (const uint64_t id : ids) {
      if (!unique.insert(id).second || !active_.contains(id) || active_.at(id)->last < 0)
        throw std::invalid_argument("batch step contains a duplicate or inactive request");
      if (plain && active_.at(id)->spec)
        throw std::invalid_argument("this worker decodes a speculative request only with spec_step");
    }
  }

  void DeviceOp() {
    ++device_.ops;
    if (device_.options.fail_op && device_.ops == device_.options.fail_op) {
      poisoned_ = true;
      throw std::runtime_error("fake device failure");
    }
    if (device_.options.hip_fail_op && device_.ops == device_.options.hip_fail_op)
      crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "fake device command");
    if (device_.options.hip_fail_cleanup_op && device_.ops == device_.options.hip_fail_cleanup_op) {
      const FakeCleanup cleanup;
    }
    if (device_.options.hip_fail_unwind_op && device_.ops == device_.options.hip_fail_unwind_op) {
      const FakeCleanup cleanup;
      throw std::runtime_error("fake device failure");
    }
    if (device_.options.hip_switch_op && device_.ops == device_.options.hip_switch_op) {
      const FakeCleanup cleanup;
      crucible::SwitchFatal("fake switch error: a bad value");
    }
  }

  Event Base(const FakeRequest& state, int kind) const {
    Event event;
    event.kind = kind;
    event.request_id = state.id;
    event.slot_generation = state.generation;
    event.prompt_tokens = state.request.ids.size();
    event.completion_tokens = state.count;
    return event;
  }

  // Publishes up to \`n\` tokens of the request; stops at a stop ID or max_tokens (then DONE, and the request ends).
  Events Emit(FakeRequest& state, int n) {
    Events events;
    const uint64_t id = state.id;
    for (int i = 0; i < n; ++i) {
      const int before = state.last >= 0 ? state.last : state.request.ids.back();
      const int token = fake::NextToken(state.hash, before, state.count, state.request.seed, state.request.temperature > 0);
      state.last = token;
      ++state.count;
      device_.last_rows.push_back(token);
      Event event = Base(state, CRUCIBLE_EVENT_TOKEN);
      event.token = token;
      events.push_back(event);
      const bool stopped = state.stops.contains(token);
      if (stopped || state.count >= size_t(state.request.max_tokens)) {
        Event done = Base(state, CRUCIBLE_EVENT_DONE);
        done.stopped = stopped;
        done.slot_context = context_;
        done.has_draft = state.spec;
        done.draft_proposed = state.proposed;
        done.draft_accepted = state.accepted;
        done.draft_steps = state.steps;
        events.push_back(done);
        active_.erase(id);
        break;
      }
    }
    return events;
  }

  // One draft-and-verify step: the fake accepts a varying number of drafts, so a step publishes 1..spec+1 tokens.
  Events Speculate(FakeRequest& state) {
    const int depth = state.request.spec;
    const int accepted = int((state.hash + uint64_t(state.steps)) % uint64_t(depth + 1));
    state.proposed += depth;
    state.accepted += accepted;
    ++state.steps;
    return Emit(state, accepted + 1);
  }

  Events Verify(const std::vector<uint64_t>& ids) {
    device_.last_rows.clear();
    Events events;
    for (const uint64_t id : ids) {
      FakeRequest& state = *active_.at(id);
      Append(events, state.spec ? Speculate(state) : Emit(state, 1));
    }
    return events;
  }

  static void Append(Events& to, const Events& from) { to.insert(to.end(), from.begin(), from.end()); }

  FakeDevice& device_;
  const int context_;
  const int slots_;
  std::vector<uint64_t> generations_;
  std::map<uint64_t, std::unique_ptr<FakeRequest>> active_;
  bool poisoned_ = false;
};

class FakeEngine final : public EngineBackend {
 public:
  FakeEngine(const LoadConfig& config, FakeOptions options) : config_(config) { device_.options = options; }
  ~FakeEngine() override {
    if (device_.options.hip_fail_free)
      crucible::HipCleanupFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "fake hipFree");
  }
  FakeEngine(const FakeEngine&) = delete;
  FakeEngine& operator=(const FakeEngine&) = delete;

  EngineInfo Info() const override {
    EngineInfo info;
    info.vocab = fake::kVocab;
    info.context = config_.context;
    info.prefill_rows = config_.prefill_rows < 0 ? 512 : config_.prefill_rows;
    info.eos = fake::kEos;
    info.layers = fake::kLayers;
    info.hidden = fake::kHidden;
    info.fake = true;
    return info;
  }

  std::unique_ptr<SessionBackend> CreateSession(const SessionConfig& config) override {
    if (config.slots < 1 || config.slots > fake::kMaxSlots) throw std::invalid_argument("slots must be in [1, 16]");
    // As the real engine: its serve slots are configured once per load.
    if (session_made_) throw Failure(CRUCIBLE_E_BUSY, "ABI version 1 allows one session per engine load");
    if (device_.options.hip_fail_session)
      crucible::HipFailed("hipErrorOutOfMemory", __FILE__, __LINE__, "fake session hipMalloc");
    session_made_ = true;
    auto session = std::make_unique<FakeSession>(device_, config_.context, config.slots);
    if (device_.options.hip_count_session) const FakeCleanup cleanup;
    return session;
  }

  void CopyLogits(int first_row, int rows, float* dst) override {
    if (device_.options.hip_fail_logits)
      crucible::HipFailed("hipErrorIllegalAddress", __FILE__, __LINE__, "fake logits hipMemcpy");
    for (int r = 0; r < rows; ++r) {
      const size_t row = size_t(first_row + r);
      const int token = row < device_.last_rows.size() ? device_.last_rows[row] : -1;
      for (int v = 0; v < fake::kVocab; ++v)
        dst[size_t(r) * fake::kVocab + size_t(v)] = token < 0 ? 0.0f : fake::Logit(token, v);
    }
  }

  int LogitRows() const override { return fake::kLogitRows; }

 private:
  LoadConfig config_;
  FakeDevice device_;
  bool session_made_ = false;
};

}  // namespace

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  const FakeOptions options = ParseOptions(config.checkpoint);
  if (options.load_error) throw Failure(CRUCIBLE_E_ENGINE, "fake load error");
  // The real load's switch checks (engine_ffi.hip LoadEngineBackend and Engine::Engine), before any device work.
  crucible::ValidateNumericsSwitchesOrFatal();
  const bool hc_wmma = crucible::NumericsDefaultInt("CRUCIBLE_HC_WMMA", 2, 1, 0, 2) != 0;
  (void)crucible::ReadEngineStartSwitches(hc_wmma, config.context);
  if (options.hip_fail_load) crucible::HipFailed("hipErrorNoDevice", __FILE__, __LINE__, "fake hipSetDevice");
  auto engine = std::make_unique<FakeEngine>(config, options);
  if (options.hip_count_load) const FakeCleanup cleanup;
  return engine;
}

}  // namespace crucible::ffi
