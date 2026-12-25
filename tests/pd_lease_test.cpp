// CPU only. Which endings of a USB4 transfer leave the four lanes open for the next transfer, and which fence them.
// Socket pairs stand in for the lanes. The control link is real loopback TCP.
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <functional>
#include <sys/socket.h>
#include <unistd.h>
// The transfer finds these wrappers before the system calls. Each fault then starts at an exact byte or frame, not at
// a time.
namespace crucible::pd::wire {
struct Faults {
  std::atomic<int> lane[4]{};                          // the lane descriptors of the receiver
  std::atomic<size_t> seen{0};                         // bytes that the receiver read from its lanes
  std::atomic<size_t> last{SIZE_MAX}, fail{SIZE_MAX};  // the byte that starts on_last, and the byte that fails
  std::function<void()> on_last;
  std::atomic<bool> lose_control{false};               // each send of the receiver fails
};
static Faults faults;
static thread_local bool producer_thread = false;
static ssize_t read(int fd, void* data, size_t count) {
  bool receiver = false;
  for (const auto& lane : faults.lane) receiver |= lane == fd;
  if (!receiver) return ::read(fd, data, count);
  if (faults.seen >= faults.fail) return errno = EIO, -1;
  const ssize_t n = ::read(fd, data, count);
  if (n <= 0) return n;
  const size_t before = faults.seen.fetch_add(size_t(n));
  if (before < faults.last && before + size_t(n) >= faults.last) faults.on_last();
  return n;
}
static ssize_t send(int fd, const uint8_t* data, size_t count, int flags) {
  if (faults.lose_control && !producer_thread) return errno = ECONNRESET, -1;
  return ::send(fd, data, count, flags);
}
}  // namespace crucible::pd::wire
#include "pd_loopback.h"
#include "batch_snapshot_fixture.h"
#include "batch_mock_engine.h"
#include "../engine/gfx1151/limits.h"
#include "../engine/serve/pd_native.h"
#include <csignal>
#include <future>
#include <iostream>
#include <numeric>
#include <random>
#include <sys/ioctl.h>

namespace {
namespace w = crucible::pd::wire;
constexpr size_t kProofs = 4 * 32;
constexpr const char* kRefused = "PD commit refused by the receiver";
int failures = 0;
void Expect(bool ok, const std::string& name, const char* what) {
  if (ok) return;
  ++failures;
  std::cout << "FAIL " << name << ": " << what << std::endl;
}

struct Lanes {
  std::array<int, 4> tx{}, rx{};
  Lanes() {
    for (size_t i = 0; i < 4; ++i) {
      int pair[2];
      assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, pair) == 0);
      tx[i] = pair[0];
      w::faults.lane[i] = rx[i] = pair[1];
    }
    Arm();
  }
  ~Lanes() {
    for (auto& lane : w::faults.lane) lane = -1;
    for (int fd : tx) close(fd);
    for (int fd : rx) close(fd);
  }
  // No fault, and a new byte count.
  static void Arm(size_t last = SIZE_MAX, std::function<void()> hook = {}, size_t fail = SIZE_MAX) {
    w::faults.lose_control = false;
    w::faults.seen = 0;
    w::faults.on_last = std::move(hook);
    w::faults.last = last;
    w::faults.fail = fail;
  }
  size_t Left() const {
    size_t left = 0;
    for (const auto& side : {tx, rx})
      for (int fd : side) {
        int n = 0;
        assert(ioctl(fd, FIONREAD, &n) == 0);
        left += size_t(n);
      }
    return left;
  }
};

w::Config Loopback() {
  w::Config c{};
  c.key.fill(42);
  c.bind = {"127.0.0.1", "127.0.0.5"};
  c.peer = {"127.0.0.2", "127.0.0.6"};
  c.timeout_ms = 10000;
  return c;
}

struct Outcome {
  std::string producer, receiver;  // the error of each side, empty for a good transfer
  bool committed = false;
  size_t reused = 0;
};
// The wire layer: one recurrent part and two blocks.
class Hosts {
  const size_t n_;
  w::Config tx_ = Loopback(), rx_ = tx_;
  std::unique_ptr<w::Listener> listener_;
  std::vector<char> dst_, old_;
  w::Snapshot base_;
  w::Snapshot View(std::vector<char>& bytes) const {
    const std::span<char> all(bytes);
    w::Snapshot s;
    s.header = {'h'};
    s.rest = {all.first(n_)};
    s.blocks = {{all.subspan(n_, n_)}, {all.subspan(2 * n_, n_)}};
    return s;
  }

 public:
  Lanes lanes;
  std::shared_ptr<w::HostStreams> a = std::make_shared<w::HostStreams>(lanes.tx);
  std::shared_ptr<w::HostStreams> b = std::make_shared<w::HostStreams>(lanes.rx);
  std::vector<char> src;
  explicit Hosts(size_t n) : n_(n), dst_(3 * n), old_(3 * n), src(3 * n) {
    for (size_t i = 0; i < src.size(); ++i) src[i] = char(i * 79 % 251);
    std::swap(rx_.bind, rx_.peer);
    tx_.streams = a;
    rx_.streams = b;
    listener_ = ListenForTest<w::Listener>(rx_);
    tx_.port = rx_.port;
  }
  Outcome Run(bool delta, const std::function<void()>& commit = {}) {
    Outcome out;
    base_.blocks = View(old_).blocks;
    auto receiver = std::async(std::launch::async, [&] {
      try {
        const auto stats = listener_->Receive([&](auto&, auto&) { return View(dst_); }, delta ? &base_ : nullptr,
                                              [&](const w::Stats&) {
                                                if (commit) commit();
                                                out.committed = true;
                                              });
        old_ = dst_;
        base_.hashes = stats.hashes;
        out.reused = stats.reused_blocks;
      } catch (const std::exception& error) {
        out.receiver = error.what();
      }
    });
    try {
      w::Send(tx_, "lease", View(src));
    } catch (const std::exception& error) {
      out.producer = error.what();
    }
    receiver.get();
    return out;
  }
  bool Same() const { return dst_ == src; }
  bool Open() const { return !a->poisoned && !b->poisoned; }
};
void Refuse() { throw std::runtime_error("PD credit cancelled"); }

void TestRefusedCommitKeepsLanes() {
  for (bool delta : {false, true}) {
    const std::string name = delta ? "refused commit after a delta" : "refused commit";
    Hosts h((2 << 20) + 99);
    assert(h.Run(false).receiver.empty());
    h.src.back() ^= 1;  // the last block changes, so a delta has a second move
    const auto refused = h.Run(delta, Refuse);
    Expect(!refused.committed && refused.receiver == "PD credit cancelled", name, "the receiver reports the reason");
    Expect(refused.producer == kRefused, name, "the refusal has its own status on the producer");
    Expect(h.lanes.Left() == 0, name, "the lanes are empty");
    Expect(!h.b->poisoned, name, "the receiver stays open");
    Expect(!h.a->poisoned, name, "the producer stays open");
    const auto next = h.Run(delta);
    Expect(next.committed && next.producer.empty() && h.Same() && next.reused == size_t(delta), name,
           "the next transfer uses the same lanes");
  }
}

// The control link fails before frame 7. The receiver knows that its lanes are empty. The producer cannot know.
void TestLostFinalFrame() {
  for (bool refuse : {false, true}) {
    const std::string name = refuse ? "lost refusal" : "lost acknowledgment";
    Hosts h(70001);
    const auto lost = h.Run(false, [&] {
      w::faults.lose_control = true;
      if (refuse) Refuse();
    });
    Expect(lost.committed == !refuse, name, "the commit result stays");
    Expect(lost.receiver == (refuse ? "PD credit cancelled" : "PD peer disconnected"), name, "the first error stays");
    Expect(h.lanes.Left() == 0, name, "the lanes are empty");
    Expect(!h.b->poisoned, name, "the receiver stays open");
    Expect(h.a->poisoned && !lost.producer.empty() && lost.producer != kRefused, name, "the producer fences");
  }
}

// Frame 10 starts a second move. The lanes can then hold bytes again.
void TestDeltaMoveFences() {
  constexpr size_t n = 70001;
  Hosts h(n);
  assert(h.Run(false).receiver.empty());
  h.src.back() ^= 1;
  Lanes::Arm(SIZE_MAX, {}, kProofs + n);  // the first byte of the second move
  const auto broken = h.Run(true);
  Expect(!broken.committed && !broken.producer.empty() && !broken.receiver.empty(), "delta move", "the transfer fails");
  Expect(h.a->poisoned && h.b->poisoned, "delta move", "a lane failure after frame 10 fences both sides");
}

// Only an authenticated frame 7 with a known value tells the producer that its lanes are empty.
void TestProducerVerdict() {
  using Buffer = w::detail::Buffer;
  struct Case { uint8_t frame; Buffer verdict; std::string error; bool fenced; };
  for (const auto& c : {Case{7, {1}, "", false}, Case{7, {0}, kRefused, false}, Case{7, {2}, "PD commit rejected", true},
                        Case{7, {}, "PD commit rejected", true},
                        Case{8, {0}, "PD authentication or payload mismatch", true}}) {
    const std::string name = "verdict " + (c.verdict.empty() ? "none" : std::to_string(c.verdict[0])) + " in frame " +
                             std::to_string(c.frame);
    Lanes lanes;
    auto tx = Loopback(), rx = tx;
    tx.port = rx.port = 1;
    tx.streams = std::make_shared<w::HostStreams>(lanes.tx);
    rx.streams = std::make_shared<w::HostStreams>(lanes.rx);
    w::detail::Link producer(tx), receiver(rx);
    int control[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, control) == 0);
    producer.fd[0] = control[0];
    receiver.fd[0] = control[1];
    producer.secret = receiver.secret = tx.key;
    char sent = 'x', got = 0;
    w::Snapshot source;
    source.rest = {{&sent, 1}};
    auto peer = std::async(std::launch::async, [&] {
      receiver.Get(5, 8);
      Buffer no_base{0}, verdict = c.verdict;
      receiver.Put(6, no_base);
      receiver.BindStreams(false);
      rx.streams->Move(0, receiver.fd[0], &got, 1, false, [&] { receiver.Check(); });
      receiver.Get(9, 32);
      receiver.Put(c.frame, verdict);
    });
    std::string error;
    try {
      w::detail::Transfer(producer, source, true, nullptr, {}, {});
    } catch (const std::exception& e) {
      error = e.what();
    }
    peer.get();
    Expect(got == sent && error == c.error, name, "the producer reports the verdict");
    Expect(tx.streams->poisoned == c.fenced, name, "the fence follows the verdict");
    Expect(!tx.streams->busy, name, "the lease ends");
  }
}

// Good and refused commits in any order, with and without a delta: the lanes stay open, and no byte stays in them.
void TestCommitSequences() {
  std::mt19937 rng(40961);
  Hosts h(4099);
  bool have_base = false;
  for (int step = 0; step < 200 && !failures; ++step) {
    const bool delta = have_base && rng() % 2, refuse = rng() % 2;
    ++h.src[rng() % h.src.size()];
    const auto out = h.Run(delta, refuse ? Refuse : std::function<void()>{});
    have_base |= !refuse;
    Expect(out.committed == !refuse && out.producer == (refuse ? kRefused : "") && (refuse || h.Same()),
           "sequence step " + std::to_string(step), "each transfer has its own result");
    Expect(h.Open() && !h.lanes.Left(), "sequence step " + std::to_string(step), "the lanes stay open and empty");
  }
}

// The real receiver and the real producer session, with the snapshot of a 64 token prompt.
class Service {
  static constexpr int kRows = 64;
  Engine engine_;
  std::vector<float> stacks_ = std::vector<float>(size_t(kMaxRows + 1) * kWide, 31), carry_ = std::vector<float>(kWide, 32);
  std::vector<float> logits_ = std::vector<float>(kVocab);
  std::shared_ptr<const ConversationSnapshot> snapshot_;
  pd::Config tx_{}, rx_{};
  MockEngine mock_;
  std::unique_ptr<BatchSession<MockEngine>> session_;
  bool exported_ = false;
  uint64_t id_ = 0;

 public:
  Lanes lanes;
  std::shared_ptr<w::HostStreams> a = std::make_shared<w::HostStreams>(lanes.tx);
  std::shared_ptr<w::HostStreams> b = std::make_shared<w::HostStreams>(lanes.rx);
  std::function<void()> on_credit;  // on the receiver, after Prepare takes the credit and before the lease
  std::unique_ptr<pd::Receiver> receiver;
  size_t payload = 0;

  Service() {
    for (int i = 0; i < 2; ++i) {
      auto& seq = *engine_.sequences_.emplace_back(std::make_unique<SequenceState>(256));
      seq.compact_state = true;
      seq.qc.erase(kLayers);
      seq.qc.at(3).raw_slots = 16;
    }
    auto& source = *engine_.sequences_[0];
    source.hist.resize(kRows);
    std::iota(source.hist.begin(), source.hist.end(), 1);
    assert(source.retained.Forward(kRows, 0, kRows).empty());
    ConversationResume resume;
    resume.length = kRows;
    resume.prompt_only = true;
    snapshot_ = ConversationStateIO::Save(engine_, source, resume, stacks_.data(), carry_.data());
    static_cast<w::Config&>(tx_) = Loopback();
    tx_.identity = std::string(64, 'a');
    rx_ = tx_;
    std::swap(rx_.bind, rx_.peer);
    tx_.streams = a;
    rx_.streams = b;
    receiver = ListenForTest<pd::Receiver>(rx_, *engine_.sequences_[1], 4096, size_t(64) << 20, size_t(256),
                                           pd::Receiver::BaseLookup([this](std::span<const int>, const StateTenant&) {
                                             if (on_credit) on_credit();
                                             return std::shared_ptr<const ConversationSnapshot>{};
                                           }));
    tx_.port = rx_.port;
    mock_.context = 16384;
    mock_.prefill_rows = 4096;
    session_ = std::make_unique<BatchSession<MockEngine>>(mock_, 1);
    BatchCacheHooks hooks;
    hooks.pd_claim = [](const ServeRequest&) { return BatchCacheHooks::PdRestore{}; };
    pd::InstallExport(hooks, tx_, [this](uint64_t, const ServeRequest& r, int, std::vector<float>) {
      exported_ = true;
      return std::function<void()>([this, r] {
        const auto stats = pd::Publish(tx_, r, *snapshot_, ConversationStateIO::HeadBytes(*engine_.sequences_[0]), 4096,
                                       48, logits_);
        payload = std::accumulate(stats.rail_bytes.begin(), stats.rail_bytes.end(), size_t(0));
      });
    });
    session_->SetCacheHooks(std::move(hooks));
  }
  ServeRequest Request(char ticket) const {
    ServeRequest r;
    r.ids = snapshot_->hist;
    r.spec = 0;
    r.max_tokens = 1;
    r.pd_ticket = std::string(64, ticket);
    return r;
  }
  // The reservation: "granted", "full" or the error.
  std::string Reserve(char ticket) {
    try {
      return receiver->ReserveTicket(std::string(64, ticket), kRows, false) ? "granted" : "full";
    } catch (const std::invalid_argument& error) {
      return error.what();
    }
  }
  // One prompt on the producer: the error that its session reports, or empty text.
  std::string Produce(char ticket) {
    exported_ = false;
    try {
      session_->Open(++id_, Request(ticket), true);
    } catch (const RecoverableOpenError& error) {
      return error.what();
    }
    std::vector<BatchEvent> events;
    while (!exported_) events = session_->Prefill(id_);
    const auto error = events.empty() ? std::string() : events.at(0).error.value_or("");
    if (error.empty()) session_->Close(id_);
    assert(!session_->Active());
    // The producer can return before the receiver ends its lease.
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (b->busy && std::chrono::steady_clock::now() < until) std::this_thread::yield();
    assert(!b->busy);
    return error;
  }
  void ExpectWork(char ticket, const std::string& name) {
    Lanes::Arm();
    on_credit = {};
    Expect(Reserve(ticket) == "granted", name, "the next reservation succeeds");
    Expect(Produce(ticket).empty(), name, "the next transfer succeeds");
    std::shared_ptr<pd::Ready> item = receiver->Claim(Request(ticket));
    Expect(item && item->greedy == 48 && item->snapshot->bytes.Copy() == snapshot_->bytes.Copy(), name,
           "the next claim has the bytes of the prompt");
  }
};

// Finding F1 (D2): the client leaves during the transfer, first before the lease and then after the last lane byte.
void TestCancelKeepsRemotePrefill() {
  for (bool drained : {false, true}) {
    const std::string name = drained ? "cancel after the last byte" : "cancel before the lease";
    constexpr char ticket = '2';
    Service s;
    s.ExpectWork('1', name);
    Lanes::Arm();
    bool cancelled = false;
    const auto cancel = [&] {
      s.receiver->Cancel(std::string(64, ticket));
      cancelled = true;
    };
    if (drained) Lanes::Arm(kProofs + s.payload, cancel);
    else s.on_credit = cancel;
    assert(s.Reserve(ticket) == "granted");
    const auto error = s.Produce(ticket);
    assert(cancelled);
    Expect(error == "PD transfer failed", name, "the producer reports a refused request, not a fence");
    Expect(s.lanes.Left() == 0, name, "the lanes are empty");
    Expect(!s.b->poisoned, name, "the receiver stays open");
    Expect(!s.a->poisoned, name, "the producer stays open");
    Expect(!s.receiver->Claim(s.Request(ticket)), name, "the cancelled ticket has no snapshot");
    s.ExpectWork('3', name);
  }
}

// Finding F2: the control link fails after the last lane byte. The receiver keeps its snapshot and its lanes.
void TestLostAckKeepsDecoder() {
  const std::string name = "lost frame 7";
  Service s;
  s.ExpectWork('1', name);
  Lanes::Arm(kProofs + s.payload, [] { w::faults.lose_control = true; });
  assert(s.Reserve('2') == "granted");
  const auto error = s.Produce('2');
  Lanes::Arm();
  Expect(s.lanes.Left() == 0, name, "the lanes are empty");
  Expect(!s.b->poisoned, name, "the receiver stays open");
  Expect(s.a->poisoned && error == "USB4 group fenced", name, "the producer cannot know the result, so it fences");
  Expect(s.receiver->Claim(s.Request('2')) != nullptr, name, "the committed snapshot stays");
  Expect(s.Reserve('3') == "granted", name, "the next reservation succeeds");
}
}  // namespace

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  w::producer_thread = true;  // the producer runs on this thread, and each receiver on its own
  TestRefusedCommitKeepsLanes();
  TestLostFinalFrame();
  TestDeltaMoveFences();
  TestProducerVerdict();
  TestCommitSequences();
  TestCancelKeepsRemotePrefill();
  TestLostAckKeepsDecoder();
  std::cout << (failures ? "failed" : "passed") << std::endl;
  return failures != 0;
}
