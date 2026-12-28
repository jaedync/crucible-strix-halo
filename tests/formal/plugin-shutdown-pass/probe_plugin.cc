// The serve backend of the probe plugin. crucible_c_api.cc, plugin_v1.cc, BatchCommandLoop, BatchSession and
// QsaUnifiedKvController are the engine's own code. The device is host memory (tests/mock_qsa_kv_slab.h).
// replay.py cuts two texts out of the engine and this file compiles them: trunk_text.inc is the layer loop with its
// abort checks (engine/runtime/prefill_engine.inc), and teardown_text.inc is the body of ~BatchedServeLoop.
#include <batch_mock_engine.h>
#include <mock_qsa_kv_slab.h>

#include "../../../engine/ffi/backend.h"
#include "../../../engine/runtime/pass_wait.h"
#include "../../../engine/serve/batch_serve_loop.h"
#include "probe_gate.h"

// The names that the text of the layer loop takes from the HIP headers, with no device behind them.
namespace crucible::runtime {
struct StreamEvent {
  void Record() {}
  bool Ready() const { return true; }
};
}  // namespace crucible::runtime
#define HIP_OK(call) (call)
inline void hipDeviceSynchronize() {}

namespace {
using namespace crucible;

constexpr size_t kPageBytes = 64 * 16, kStateBytes = 256;
constexpr int kProbeSlots = 4, kProbeLayers = 4;

struct SequenceStub {};
struct LayerStub {};

struct ProbeEngine : MockEngine {
  ProbeGate& gate;
  MockQsaKvSlab slab{kPageBytes, kStateBytes, kProbeSlots};
  std::map<int, int> slot_request;

  explicit ProbeEngine(ProbeGate& g) : gate(g) {
    context = 512;
    prefill_rows = 64;
    ++gate.live_engines;
  }
  ~ProbeEngine() { --gate.live_engines; }
  void EnableProfile(bool) {}
  void Report(int) {}
  void RestorePagedPrefixState(int, std::span<const int>) {}

  void Point(const std::string& name) {
    gate.Stop(name);
    if (gate.TakeThrow()) throw std::runtime_error("probe: the device call failed");
  }

  // One layer of the prompt: the pages are the ones that the launch bound, and each still holds this prompt's rows.
  void ReadLayer(int layer) {
    Point("layer:" + std::to_string(layer));
    if (layer == 0 && !gate.pixels) ++gate.pixel_misses;
    if (slab.BoundPages(launch_slot_) != launch_pages_ || launch_pages_.empty()) {
      gate.faults.push_back("layer " + std::to_string(layer) + " read pages that request " +
                            std::to_string(slot_request[launch_slot_]) + " lost");
      return;
    }
    for (const int32_t page : launch_pages_)
      if (InPool(page) && slab.ReadPage(page).front() != launch_tag_) gate.faults.push_back("a page holds the rows of another request");
  }

  std::vector<int> Prefill(const int* ids, int rows, const std::string&, bool predict,
                           const PrefillBetween* wrapped = nullptr, int = 0) {
    slot_request[selected] = ids[0];
    launch_slot_ = selected;
    launch_pages_ = slab.BoundPages(selected);
    launch_tag_ = uint8_t(100 + ids[0]);
    for (const int32_t page : launch_pages_)
      if (InPool(page)) slab.StampPage(page, launch_tag_);
    // The stop before each decode pass. The run and the abort flag stay the session's own.
    PrefillBetween gated;
    if (wrapped) gated = {wrapped->every, [&] { Point("between"); wrapped->run(); }, wrapped->abort};
    const PrefillBetween* const between = wrapped ? &gated : nullptr;
    const std::vector<int> aborted = RunLayers(rows, between);
    if (between && between->abort && *between->abort) {
      Point("return");
      return aborted;
    }
    Point("return");
    selected = launch_slot_;
    last = {TokenOf(ids[0])};
    (void)predict;
    return last;
  }

  std::vector<int> ForwardBatch(const std::vector<int>& ids, const std::vector<int>& slots) {
    last.clear();
    for (size_t row = 0; row < ids.size(); ++row) last.push_back(TokenOf(slot_request.at(slots[row])));
    return last;
  }
  std::vector<int> ForwardVerifySpans(const std::vector<VerifySpan>& spans) {
    last.clear();
    for (const auto& span : spans) {
      selected = span.stream;  // a decode pass selects its own streams
      for (size_t k = 0; k < span.tokens.size(); ++k) last.push_back(TokenOf(slot_request.at(span.stream)));
    }
    return last;
  }
  std::vector<float> CopyLogits(int, int row = 0) const {
    std::vector<float> scores(16, -1.0f);
    scores.at(size_t(last.at(size_t(row)))) = 1.0f;
    return scores;
  }

 private:
  // The last entry of a binding can be the overflow page of the slot, which is not in the pool.
  static bool InPool(int32_t page) { return uint32_t(page) >> kQsaSegShift != kQsaOverflowSegId; }
  int TokenOf(int request) const { return gate.ends.contains(request) ? ProbeGate::kStopToken : 5; }

  int launch_slot_ = 0;
  std::vector<int32_t> launch_pages_;
  uint8_t launch_tag_ = 0;

  // ---- the names of the extracted text
  static constexpr int kLayers = kProbeLayers;
  struct { std::vector<LayerStub> L = std::vector<LayerStub>(kProbeLayers); } m_;
  crucible::runtime::PassWait<crucible::runtime::StreamEvent> pass_wait_;
  using SequenceState = SequenceStub;
  SequenceStub sequence_slot_;
  SequenceState* sequence_ = &sequence_slot_;
  std::string profile_scope_;
  int loop_active_passes_ = 0, loop_pass_ = 0;
  int pf_cut_ = 0;
  std::vector<char> pf_cut_done_;
  void Ple(int, int, int*, int, int*) {}
  void PrefillCutPle(int) {}
  void Mark(const char*) {}
  void Dump(const std::string&, int, int, int*, int, int*) {}
  void SleepForDevice() {}
  void Collect() {}
  void FinishPleGather() {}
  void PrefillBlock(int layer, const LayerStub&, const LayerStub&, int, int, bool, int) { ReadLayer(layer); }
  template <class Before, class Block, class After>
  void RunActiveTrunk(int, int*, int, Before before, Block block, After after) {
    before(0);
    for (int l = 0; l < kLayers; ++l) {
      block(l);
      after(l);
    }
  }

  std::vector<int> RunLayers(int R, const PrefillBetween* between) {
    int unused = 0;
    int* const bulk_H = &unused;
    int* const h_fp16 = &unused;
    const int ldh = 0, pos0 = 0, first = 0;
    const bool prune = false;
    const std::string dump;
    struct { std::vector<LayerStub> layers = std::vector<LayerStub>(kProbeLayers); } plans;
#include "trunk_text.inc"
    return {};
  }
};

QsaKvPoolOptions PoolOptions() {
  QsaKvPoolOptions options;
  options.max_slots = kProbeSlots;
  options.pages_per_segment = 4;
  options.min_segments = 1;
  options.max_segments = 1;
  options.page_payload_bytes = kPageBytes;
  options.page_budget_bytes = kPageBytes;
  options.recurrent_checkpoint_bytes = kStateBytes;
  options.cache_budget_bytes = 16 * kStateBytes;
  return options;
}

// The engine with its pool: the pool goes with the engine, after the session.
struct PooledEngine {
  ProbeGate& gate;
  ProbeEngine engine;
  QsaUnifiedKvController pool;
  explicit PooledEngine(ProbeGate& g) : gate(g), engine(g), pool(engine.slab, PoolOptions()) {}
  ~PooledEngine() {
    gate.Stop("engine");
    if (gate.live_sessions) gate.faults.push_back("the engine went before its session");
  }
};

struct ProbeSession {
  ProbeGate& gate;
  BatchSession<ProbeEngine> session;
  explicit ProbeSession(PooledEngine& e) : gate(e.gate), session(e.engine, kProbeSlots) {
    session.SetUnifiedKvPool(&e.pool);
    ++gate.live_sessions;
  }
  ~ProbeSession() {
    gate.Stop("session");
    gate.active = nullptr;
    if (!gate.live_engines) gate.faults.push_back("the session outlived its engine");
    --gate.live_sessions;
  }
};

struct SinkOutput final : BatchServeOutput {
  ffi::LineSink sink;
  explicit SinkOutput(ffi::LineSink s) : sink(std::move(s)) {}
  void Line(std::string_view line) override { sink(line); }
  void Flush() override {}
};

// The parts of BatchedServeLoop (engine/serve/batched_serve.h), under its member names.
class ProbeLoop {
  struct TeardownState {
    bool scores_alive = false;
    bool spec_alive = false;
    bool cache_alive = false;
    bool paged_pd_alive = false;
  };
  struct ProbeScores {
    ProbeGate& gate;
    TeardownState& state;
    ProbeScores(ProbeGate& g, TeardownState& s) : gate(g), state(s) { state.scores_alive = true; }
    ~ProbeScores() {
      if (gate.live_engines) gate.faults.push_back("scores_ went before engine_");
      state.scores_alive = false;
    }
  };
  struct ProbeSpec {
    ProbeGate& gate;
    TeardownState& state;
    ProbeSpec(ProbeGate& g, TeardownState& s) : gate(g), state(s) { state.spec_alive = true; }
    ~ProbeSpec() {
      if (gate.live_sessions) gate.faults.push_back("spec_ went before session_");
      if (state.cache_alive) gate.faults.push_back("spec_ went before cache_");
      if (state.paged_pd_alive) gate.faults.push_back("spec_ went before paged_pd_");
      if (!gate.live_engines) gate.faults.push_back("spec_ outlived engine_");
      state.spec_alive = false;
    }
  };
  struct ProbeCache {
    ProbeGate& gate;
    TeardownState& state;
    ProbeCache(ProbeGate& g, TeardownState& s) : gate(g), state(s) { state.cache_alive = true; }
    ~ProbeCache() {
      if (gate.live_sessions) gate.faults.push_back("cache_ went before session_");
      if (!state.spec_alive) gate.faults.push_back("cache_ outlived spec_");
      if (!gate.live_engines) gate.faults.push_back("cache_ outlived engine_");
      state.cache_alive = false;
    }
  };
  struct ProbePagedPd {
    ProbeGate& gate;
    TeardownState& state;
    ProbePagedPd(ProbeGate& g, TeardownState& s) : gate(g), state(s) { state.paged_pd_alive = true; }
    ~ProbePagedPd() {
      if (gate.live_sessions) gate.faults.push_back("paged_pd_ went before session_");
      if (!state.spec_alive) gate.faults.push_back("paged_pd_ outlived spec_");
      if (!gate.live_engines) gate.faults.push_back("paged_pd_ outlived engine_");
      state.paged_pd_alive = false;
    }
  };

 public:
  ProbeLoop(ProbeGate& gate, ffi::LineSink sink) : gate_(gate), out_(std::move(sink)) {
    scores_ = std::make_unique<ProbeScores>(gate, teardown_);
    engine_ = std::make_unique<PooledEngine>(gate);
    spec_ = std::make_unique<ProbeSpec>(gate, teardown_);
    cache_ = std::make_unique<ProbeCache>(gate, teardown_);
    paged_pd_ = std::make_unique<ProbePagedPd>(gate, teardown_);
    session_ = std::make_unique<ProbeSession>(*engine_);
    commands_ = std::make_unique<BatchCommandLoop<ProbeEngine>>(engine_->engine, session_->session, 512, out_);
    gate_.active = [this] { return Active(); };
  }
  ~ProbeLoop() {
#include "teardown_text.inc"
  }
  bool Handle(const std::string& line) { return commands_->Handle(line, false); }
  void Finish() {
    ++gate_.finishes;
    engine_->pool.FlushSpills();
  }

 private:
  std::vector<std::pair<int, int>> Active() {
    std::vector<int> slots;
    for (int slot = 0; slot < kProbeSlots; ++slot) {
      const auto pages = engine_->pool.SlotPages(slot);
      const auto& bound = engine_->engine.slab.BoundPages(slot);
      if (!engine_->pool.SlotActive(slot)) {
        if (!bound.empty()) gate_.faults.push_back("a free slot is still bound to pages");
        continue;
      }
      if (bound.size() < pages.size() || !std::equal(pages.begin(), pages.end(), bound.begin()))
        gate_.faults.push_back("the binding of a slot is not its page table");
      slots.push_back(slot);
    }
    std::vector<std::pair<int, int>> out;
    for (const int slot : engine_->pool.ActiveSlotsByAdmitOrder(slots))
      out.emplace_back(slot, int(engine_->pool.SlotPages(slot).size()));
    return out;
  }

  ProbeGate& gate_;
  SinkOutput out_;
  TeardownState teardown_;
  std::unique_ptr<ProbeScores> scores_;
  std::unique_ptr<PooledEngine> engine_;
  std::unique_ptr<ProbeSpec> spec_;
  std::unique_ptr<ProbeCache> cache_;
  std::unique_ptr<ProbePagedPd> paged_pd_;
  std::unique_ptr<ProbeSession> session_;
  std::unique_ptr<BatchCommandLoop<ProbeEngine>> commands_;
};

// The shape of RealServe (engine/ffi/engine_ffi.hip:259-331): the claim is the first member, the loop is the last.
class ProbeServe final : public ffi::ServeBackend {
  struct Claim {
    ProbeGate& gate;
    explicit Claim(ProbeGate& g) : gate(g) { ++gate.live_backends; }
    ~Claim() {
      gate.Stop("handle");
      if (gate.live_engines) gate.faults.push_back("the claim went before the engine");
      --gate.live_backends;
    }
  };

 public:
  ProbeServe(ProbeGate& gate, ffi::LineSink sink) : claim_(gate), loop_(std::make_unique<ProbeLoop>(gate, sink)) {}
  std::optional<int> Command(std::string_view line) override {
    return loop_->Handle(std::string(line)) ? std::nullopt : std::optional<int>(1);
  }
  int Finish() override {
    loop_->Finish();
    return 0;
  }

 private:
  Claim claim_;
  std::unique_ptr<ProbeLoop> loop_;
};
}  // namespace

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig&) {
  throw Failure(CRUCIBLE_E_REFUSED, "the probe has only a serve line");
}
std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  ProbeGate* gate = nullptr;
  std::string mode;
  for (size_t i = 0; i + 1 < config.args.size(); ++i) {
    if (config.args[i] == "--gate") gate = reinterpret_cast<ProbeGate*>(std::stoull(config.args[i + 1]));
    if (config.args[i] == "--mode") mode = config.args[i + 1];
  }
  if (!gate) throw Failure(CRUCIBLE_E_INVALID_ARGUMENT, "--gate is missing");
  if (mode == "refuse") {
    sink(R"({"event":"error","error":"refused"})");
    throw ServeEnded(CRUCIBLE_E_REFUSED, 1, "probe: refused");
  }
  if (mode == "fail") throw ServeEnded(CRUCIBLE_E_DEVICE, 1, "probe: the start failed");
  auto serve = std::make_unique<ProbeServe>(*gate, sink);
  sink(R"({"event":"ready"})");
  return serve;
}
}  // namespace crucible::ffi
