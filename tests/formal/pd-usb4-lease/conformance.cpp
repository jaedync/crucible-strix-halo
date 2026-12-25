// Replays the traces of pdLease.qnt against the real pd::Receiver, wire::Send, HostStreams and BatchSession.
// CPU only: socket pairs stand in for the USB4 lanes, and loopback TCP carries the control link.
//
// Usage: conformance STEPS_FILE (replay.py writes it from the ITF traces and starts this program)
//
// wire_gate.h stops each engine thread before one step of the model. After each step the replay compares the real
// books (reservations, credit, staged snapshots, delta base, both fences, lane leftovers) with the model state.
#include "wire_gate.h"
#include "../../pd_loopback.h"
#include "../../batch_snapshot_fixture.h"
#include "../../batch_mock_engine.h"
#include "../../../engine/gfx1151/limits.h"
#include "../../../engine/serve/pd_native.h"
#include <fstream>
#include <future>
#include <iostream>
#include <numeric>
#include <sstream>

namespace {
constexpr int kRows = 64, kTickets = 2;
constexpr auto kPatience = std::chrono::seconds(20);

struct Ticket { int gen, charge, staged, seen; };
// One model state, as replay.py writes it.
struct Step {
  std::string action;
  int t, lane, damaged, sent;
  int receiver, producer, receiver_fence, producer_fence, generation, used, base;
  Ticket ticket[kTickets];
  int to_receiver[2][2], to_producer[2];          // [group][proof, payload]; proofs
  int receiver_alone, producer_alone, receiver_cut, producer_cut;
  int command, command_ticket, reserve, outcome, claim, sweep;
};
std::istream& operator>>(std::istream& in, Step& s) {
  in >> s.action >> s.t >> s.lane >> s.damaged >> s.sent >> s.receiver >> s.producer >> s.receiver_fence >>
      s.producer_fence >> s.generation >> s.used >> s.base;
  for (auto& x : s.ticket) in >> x.gen >> x.charge >> x.staged >> x.seen;
  for (auto& x : s.to_receiver) in >> x[0] >> x[1];
  return in >> s.to_producer[0] >> s.to_producer[1] >> s.receiver_alone >> s.producer_alone >> s.receiver_cut >>
         s.producer_cut >> s.command >> s.command_ticket >> s.reserve >> s.outcome >> s.claim >> s.sweep;
}
enum Reserved { kNoReserve, kGranted, kNoRoom, kKnown, kFencedReserve };
enum Outcome { kNoOutcome, kSentReady, kRefused, kFenced };

int64_t RealNow() { timespec t; ::syscall(SYS_clock_gettime, CLOCK_MONOTONIC, &t); return t.tv_sec * 1000000000LL + t.tv_nsec; }

// The prompt and its snapshot. All transfers of all traces send the same bytes.
struct Source {
  Engine engine;
  std::vector<float> stacks = std::vector<float>(size_t(kMaxRows + 1) * kWide, 31), carry = std::vector<float>(kWide, 32);
  std::vector<float> logits = std::vector<float>(kVocab);
  std::shared_ptr<const ConversationSnapshot> snapshot;
  std::vector<int> ids = std::vector<int>(kRows);
  Source() {
    for (int i = 0; i < 2; ++i) {
      auto& seq = *engine.sequences_.emplace_back(std::make_unique<SequenceState>(256));
      seq.compact_state = true;
      seq.qc.erase(kLayers);
      seq.qc.at(3).raw_slots = 16;
    }
    auto& a = Producer();
    for (size_t i = 0; i < a.g.size(); ++i) a.g[i] = float(i % 8191);
    std::iota(a.trunk_k.begin(), a.trunk_k.end(), 20);
    std::iota(a.trunk_v.begin(), a.trunk_v.end(), 100);
    std::iota(logits.begin(), logits.end(), 0.f);
    std::iota(ids.begin(), ids.end(), 1);
    a.hist = ids;
    assert(a.retained.Forward(kRows, 0, kRows).empty());
    ConversationResume resume;
    resume.length = kRows;
    resume.prompt_only = true;
    snapshot = ConversationStateIO::Save(engine, a, resume, stacks.data(), carry.data());
  }
  SequenceState& Producer() { return *engine.sequences_[0]; }
  SequenceState& Decoder() { return *engine.sequences_[1]; }
};

struct Lanes {
  std::array<int, 4> tx{}, rx{};
  Lanes() {
    for (int i = 0; i < 4; ++i) {
      int pair[2];
      if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, pair)) throw std::runtime_error("socketpair");
      int room = 4 << 20;                         // a full lane payload waits in the lane with no reader
      for (int fd : pair) setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &room, sizeof room);
      tx[i] = pair[0];
      rx[i] = pair[1];
    }
  }
  ~Lanes() { for (auto& side : {tx, rx}) for (int fd : side) ::close(fd); }
};

// Two hosts in one process.
class World {
  Source& source_;
  Lanes lanes_;
  std::shared_ptr<pd::wire::HostStreams> tx_ = std::make_shared<pd::wire::HostStreams>(lanes_.tx);
  std::shared_ptr<pd::wire::HostStreams> rx_ = std::make_shared<pd::wire::HostStreams>(lanes_.rx);
  pd::Config send_{}, receive_{};
  std::unique_ptr<pd::Receiver> receiver_;
  MockEngine engine_;
  std::unique_ptr<BatchSession<MockEngine>> session_;
  std::atomic<bool> exported_{false};
  std::future<std::string> prefill_;
  uint64_t id_ = 0;
  size_t cost_ = 0;
  int64_t now_ = RealNow();
  std::map<int, const pd::Ready*> allocations_;   // model number to real address
  std::shared_ptr<pd::Ready> reader_[kTickets];
  std::string problem_;

 public:
  pd::wire::Stats last{};

  explicit World(Source& source) : source_(source) {
    {
      std::lock_guard lock(gate::mutex);
      gate::receiver = gate::producer = {};
      gate::port = 0;
      gate::refusal = gate::open_all = gate::ending = gate::damage = gate::credit_armed = gate::commit_armed = false;
      gate::producer_late = false;
      gate::frozen_ns = now_;
      gate::receiver_leased = &rx_->busy;
      for (int i = 0; i < 4; ++i) { gate::lane_fd[0][i] = lanes_.tx[i]; gate::lane_fd[1][i] = lanes_.rx[i]; }
    }
    send_.bind = {"127.0.0.1", "127.0.0.5"};
    send_.peer = {"127.0.0.2", "127.0.0.6"};
    send_.key.fill(42);
    send_.timeout_ms = 300000;
    send_.identity = std::string(64, 'a');
    receive_ = send_;
    std::swap(receive_.bind, receive_.peer);
    send_.streams = tx_;
    receive_.streams = rx_;
    gate_logits_bytes = sizeof(float) * kVocab;
    // The callback runs on the loop thread after the second section of Prepare and before Get(5).
    pd::Receiver::BaseLookup ready = [](std::span<const int>, const StateTenant&) {
      gate::Hold(gate::kReady);
      return std::shared_ptr<const ConversationSnapshot>{};
    };
    const size_t one = pd::Ready::Charge(source_.snapshot->bytes.size(), kRows);
    receiver_ = ListenForTest<pd::Receiver>(receive_, source_.Decoder(), 4096, 2 * one + one / 2, size_t(256), ready);
    cost_ = receiver_->TicketCost(kRows, false);
    if (cost_ != one) problem_ = "the reservation and the snapshot have different charges";
    { std::lock_guard lock(gate::mutex); gate::port = receive_.port; }
    send_.port = receive_.port;

    engine_.context = 16384;
    engine_.prefill_rows = 4096;
    session_ = std::make_unique<BatchSession<MockEngine>>(engine_, 1);
    BatchCacheHooks hooks;
    hooks.pd_claim = [](const ServeRequest&) { return BatchCacheHooks::PdRestore{}; };
    pd::InstallExport(hooks, send_, [this](uint64_t, const ServeRequest& r, int, std::vector<float>) {
      exported_ = true;
      return std::function<void()>([this, request = r] {
        last = pd::Publish(send_, request, *source_.snapshot, ConversationStateIO::HeadBytes(source_.Producer()), 4096, 48,
                           source_.logits);
      });
    });
    session_->SetCacheHooks(std::move(hooks));
  }
  ~World() {
    { std::lock_guard lock(gate::mutex); gate::ending = true; }
    if (prefill_.valid()) prefill_.wait();
    receiver_.reset();
    session_.reset();
    std::lock_guard lock(gate::mutex);
    gate::receiver_leased = nullptr;
    std::fill(&gate::lane_fd[0][0], &gate::lane_fd[0][0] + 8, 0);
  }

  ServeRequest Request(int t) const {
    ServeRequest r;
    r.ids = source_.ids;
    r.spec = 0;
    r.max_tokens = 1;
    r.stop_ids.clear();
    r.pd_ticket = std::string(64, char('a' + t));
    return r;
  }
  pd::Receiver::Clock::time_point Now() const { return pd::Receiver::Clock::time_point(std::chrono::nanoseconds(now_)); }

  // Does one step of the model, waits until both hosts stop at the next gate, and compares. Empty text: equal.
  std::string Do(const Step& before, const Step& s, const std::array<long long, 4>& bytes) {
    if (!problem_.empty()) return problem_;
    now_ += 1000000;                                                  // each step has its own time, for the expiry order
    gate::frozen_ns = now_;
    Alone(before);
    if (auto text = Act(before, s, bytes); !text.empty()) return text;
    if (auto text = Settle(s); !text.empty()) return text;
    Alone(s);
    return Compare(s, bytes);
  }

 private:
  void Alone(const Step& s) {
    std::lock_guard lock(gate::mutex);
    gate::receiver.alone = s.receiver_alone;
    gate::producer.alone = s.producer_alone;
    gate::receiver.cut = s.receiver_cut;
    gate::producer.cut = s.producer_cut;
  }
  void Grant(gate::Side& side, int label) { std::lock_guard lock(gate::mutex); side.permit = label; side.at = gate::kRun; }
  void Inject(gate::Side& side, gate::Inject what) { std::lock_guard lock(gate::mutex); side.inject = what; }
  void Move(gate::Side& side, bool tx, int group, const std::array<long long, 4>& bytes) {
    std::lock_guard lock(gate::mutex);
    side.at = gate::kRun;
    for (int i = group ? 1 : 0; i < (group ? 4 : 1); ++i) (tx ? side.may_write : side.may_read)[i] += bytes[size_t(i)];
  }
  bool Running() const { return prefill_.valid(); }

  std::string Act(const Step& before, const Step& s, const std::array<long long, 4>& bytes) {
    using namespace gate;
    constexpr std::array<long long, 4> proof{32, 32, 32, 32};
    auto& r = gate::receiver;
    auto& p = gate::producer;
    const auto& a = s.action;
    if (a == "control") return Control(s);
    if (a == "open" || a == "reopen") return Open(before, s);
    if (a == "close") reader_[s.t].reset();
    if (a == "sweep") Sweep(s.sweep);
    if (a == "exchange" || a == "replay") {
      std::string text;
      try { session_->Open(++id_, Request(s.t), true); } catch (const RecoverableOpenError& error) { text = error.what(); }
      const bool fenced = a == "exchange" && s.outcome == kFenced;
      if (text != (fenced ? "USB4 group fenced" : "")) return "Open on the producer gave: " + (text.empty() ? "a slot" : text);
    }
    if (a == "pQuit") session_->Close(id_);
    if (a == "pSend") {
      { std::lock_guard lock(gate::mutex); p = {}; }
      producer_late = exported_ = false;
      prefill_ = std::async(std::launch::async, [this, id = id_] {
        producer_thread = true;
        std::vector<BatchEvent> events;
        while (!exported_) events = session_->Prefill(id);
        return events.empty() ? std::string() : events.at(0).error.value_or("an event with no error");
      });
    }
    if (a == "pLease") Grant(p, kGeo);
    if (a == "pProofW") Move(p, true, p.at == kBindW0 ? 0 : 1, proof);
    if (a == "pProofR") Move(p, false, p.at == kBindR0 ? 0 : 1, proof);
    if (a == "pData") Move(p, true, s.lane, bytes);
    if (a == "pDone") Grant(p, kAwait);
    if (a == "pSeesEnd") Inject(p, gate::Inject::PeerEnd);
    if (a == "pNoAccept") producer_late = true;
    if (a == "pFault") { if (before.producer == kRun) producer_late = true; else Inject(p, gate::Inject::Fault); }
    if (a == "rAccept") { { std::lock_guard lock(gate::mutex); gate::refusal = false; } { std::lock_guard lock(gate::mutex); r.NewLanes(); } Grant(r, kIdle); }
    if (a == "rLookup") Grant(r, kLookup);
    if (a == "rCredit") Grant(r, kCredit);
    if (a == "rLease") { if (!s.sent) Inject(r, gate::Inject::Fault); Grant(r, kReady); }
    if (a == "rProofW") Move(r, true, r.at == kBindW0 ? 0 : 1, proof);
    if (a == "rProofR") Move(r, false, r.at == kBindR0 ? 0 : 1, proof);
    if (a == "rData") { { std::lock_guard lock(gate::mutex); gate::damage = s.damaged; } Move(r, false, s.lane, bytes); }
    if (a == "rHash") Grant(r, kHash);
    if (a == "rCommit") { { std::lock_guard lock(gate::mutex); gate::refusal = s.receiver != kAck; } Grant(r, kCommit); }
    if (a == "rAck") { if (s.sent) Grant(r, kAck); else Inject(r, gate::Inject::Fault); }
    if (a == "rSeesEnd") Inject(r, gate::Inject::PeerEnd);
    if (a == "rFault") { Inject(r, gate::Inject::Fault); if (before.receiver == kReady) Grant(r, kReady); }
    return {};
  }
  std::string Control(const Step& s) {
    const std::string ticket(64, char('a' + s.command_ticket));
    if (s.command == 2) { receiver_->Cancel(ticket); return {}; }
    int got = kNoReserve;
    try {
      got = receiver_->ReserveTicket(ticket, kRows, false, Now()) ? kGranted : kNoRoom;
    } catch (const std::invalid_argument& error) {
      got = std::string_view(error.what()) == "USB4 group fenced" ? kFencedReserve : kKnown;
    }
    return got == s.reserve ? "" : "ReserveTicket gave " + std::to_string(got) + ", the model gives " + std::to_string(s.reserve);
  }
  std::string Open(const Step& before, const Step& s) {
    std::shared_ptr<pd::Ready> item;
    try { item = receiver_->Claim(Request(s.t), Now()); } catch (const RecoverableOpenError&) {}
    if (bool(item) != bool(s.claim)) return item ? "Claim gave a snapshot that the model does not have" : "Claim gave no snapshot";
    if (!item) return {};
    if (item.get() != allocations_[before.ticket[s.t].staged]) return "Claim gave the snapshot of another transfer";
    if (item->snapshot->bytes.Copy() != source_.snapshot->bytes.Copy() || *item->logits != source_.logits || item->greedy != 48)
      return "the claimed snapshot has wrong bytes";
    reader_[s.t] = std::move(item);
    return {};
  }
  // entry says whose expiry the time passes: 1 and 2 a reservation, 3 and 4 a staged snapshot, 5 and 6 seen_, 7 the base.
  void Sweep(int entry) {
    const std::string ticket(64, char('a' + (entry - 1) % 2));
    pd::Receiver::Clock::time_point now;
    {
      std::lock_guard lock(receiver_->mutex_);
      auto& e = *receiver_;
      now = entry <= 2 ? e.promised_.at(ticket).expiry : entry <= 4 ? e.staged_.at(ticket)->expiry : entry <= 6 ? e.seen_.at(ticket) : e.base_->expiry;
    }
    receiver_->Expire(now);
  }
  bool Settled(const Step& s) {
    std::lock_guard lock(gate::mutex);
    auto& r = gate::receiver;
    auto& p = gate::producer;
    // The accept can meet an old link that its producer left. The loop refuses it and waits again.
    if (s.action == "rAccept" && r.at == gate::kIdle && r.permit == gate::kRun) { r.permit = gate::kIdle; r.at = gate::kRun; }
    for (auto* side : {&r, &p})
      for (int i = 0; i < 4; ++i)
        if (side->did_read[i] < side->may_read[i] || side->did_write[i] < side->may_write[i]) return false;
    if (Running() && s.producer == gate::kRun && p.out.auth == 64) return false;     // its handshake time did not start
    return r.at == s.receiver && r.permit == gate::kRun && (s.producer <= gate::kRun || p.at == s.producer);
  }
  std::string Settle(const Step& s) {
    const bool ends = s.producer == gate::kRun && Running() && s.outcome != kNoOutcome;
    if (ends) {
      if (prefill_.wait_for(kPatience) != std::future_status::ready) return "the producer does not end: " + Where();
      const auto text = prefill_.get();
      const int got = text.empty() ? kSentReady : text == "USB4 group fenced" ? kFenced : text == "PD transfer failed" ? kRefused : -1;
      if (got == kSentReady) session_->Close(id_);
      if (session_->Active()) return "the producer keeps a slot";
      if (got != s.outcome) return "the producer reports \"" + text + "\", the model gives " + std::to_string(s.outcome);
    }
    const auto end = std::chrono::steady_clock::now() + kPatience;
    while (!Settled(s)) {
      if (Running() && prefill_.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        return "the producer ended too early: " + prefill_.get();
      if (std::chrono::steady_clock::now() > end) return "a host does not reach its next step: " + Where();
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    std::lock_guard lock(gate::mutex);
    gate::receiver.inject = gate::producer.inject = gate::Inject::None;
    return {};
  }
  static std::string Where() {
    std::lock_guard lock(gate::mutex);
    return "receiver at " + std::to_string(gate::receiver.at) + ", producer at " + std::to_string(gate::producer.at);
  }
  std::string Compare(const Step& s, const std::array<long long, 4>& bytes) {
    std::ostringstream wrong;
    const auto same = [&](const char* what, auto real, auto model) { if (real != model) wrong << what << " is " << real << ", the model has " << model << "; "; };
    {
      std::lock_guard lock(receiver_->mutex_);
      auto& e = *receiver_;
      same("generation_", e.generation_, uint64_t(s.generation));
      same("the used credit", e.Used(), size_t(s.used) * cost_);
      for (int t = 0; t < kTickets; ++t) {
        const std::string ticket(64, char('a' + t));
        const auto promise = e.promised_.find(ticket);
        const auto staged = e.staged_.find(ticket);
        const auto& x = s.ticket[t];
        same("the reservation", promise == e.promised_.end() ? 0 : promise->second.generation, uint64_t(x.gen));
        if (promise != e.promised_.end()) same("the charge", promise->second.charge, size_t(x.charge) * cost_);
        same("the staged entry", staged != e.staged_.end(), x.staged != 0);
        same("the seen entry", e.seen_.contains(ticket), x.seen != 0);
        if (staged == e.staged_.end() || !x.staged) continue;
        const auto known = allocations_.emplace(x.staged, staged->second.get()).first;
        same("the staged snapshot", static_cast<const void*>(staged->second.get()), static_cast<const void*>(known->second));
      }
      same("the delta base", static_cast<const void*>(e.base_.get()), static_cast<const void*>(s.base ? allocations_[s.base] : nullptr));
    }
    same("the fence of the receiver", rx_->poisoned.load(), s.receiver_fence != 0);
    same("the fence of the producer", tx_->poisoned.load(), s.producer_fence != 0);
    same("the lease of the receiver", rx_->busy.load(), s.receiver >= gate::kBindW0 && s.receiver <= gate::kAck);
    same("the lease of the producer", tx_->busy.load(), (s.producer >= gate::kBindW0 && s.producer <= gate::kMove) || s.producer == gate::kAwait);
    for (int i = 0; i < 4; ++i) {
      int r = 0, p = 0;
      ioctl(lanes_.rx[size_t(i)], FIONREAD, &r);
      ioctl(lanes_.tx[size_t(i)], FIONREAD, &p);
      const auto& units = s.to_receiver[i ? 1 : 0];
      same("the bytes to the receiver", (long long)r, units[0] * 32 + units[1] * bytes[size_t(i)]);
      same("the bytes to the producer", p, s.to_producer[i ? 1 : 0] * 32);
    }
    return wrong.str();
  }
};

// One free transfer gives the payload of each lane.
std::array<long long, 4> LaneBytes(Source& source) {
  World world(source);
  { std::lock_guard lock(gate::mutex); gate::open_all = true; }
  world.receiver_->ReserveTicket(std::string(64, 'a'), kRows, false, world.Now());
  world.session_->Open(++world.id_, world.Request(0), true);
  gate::receiver.permit = gate::kIdle;
  const auto send = std::async(std::launch::async, [&] {
    while (!world.exported_)
      if (const auto events = world.session_->Prefill(world.id_); !events.empty()) throw std::runtime_error(events.at(0).error.value_or("an event"));
  });
  send.wait();
  std::array<long long, 4> bytes{};
  for (size_t i = 0; i < 4; ++i) bytes[i] = (long long)world.last.rail_bytes[i];
  return bytes;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: conformance STEPS_FILE\n"; return 2; }
  Source source;
  const auto bytes = LaneBytes(source);
  std::cout << "lane payload bytes:";
  for (auto n : bytes) std::cout << ' ' << n;
  std::cout << std::endl;
  if (!bytes[0] || !(bytes[1] + bytes[2] + bytes[3])) { std::cout << "MISMATCH a lane group has no payload" << std::endl; return 1; }
  std::ifstream in(argv[1]);
  std::string word, name;
  int traces = 0, failed = 0;
  size_t steps = 0;
  std::map<std::string, size_t> actions;
  while (in >> word >> name) {                       // "trace NAME COUNT", then one line for each state
    size_t count = 0;
    in >> count;
    std::vector<Step> states(count);
    for (auto& s : states) if (!(in >> s)) { std::cout << "MISMATCH the steps file is damaged" << std::endl; return 2; }
    World world(source);
    ++traces;
    for (size_t i = 1; i < count; ++i) {
      const auto problem = world.Do(states[i - 1], states[i], bytes);
      ++steps;
      ++actions[states[i].action];
      if (problem.empty()) continue;
      std::cout << "MISMATCH " << name << " step " << i << " (" << states[i].action << "): " << problem << std::endl;
      ++failed;
      break;
    }
    if (failed) break;                               // one difference is enough, and the next traces can depend on it
  }
  std::cout << traces << " traces, " << steps << " steps, " << failed << " with a difference" << std::endl;
  for (const auto& [action, n] : actions) std::cout << "  " << action << ' ' << n;
  std::cout << std::endl;
  return failed || !traces;
}
