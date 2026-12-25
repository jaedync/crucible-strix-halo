// Runs the events of findings F1 and F3 of README.md on the real code, with no gate and no changed system call.
// Only public calls act: Cancel in F1, and a slow lookup of the delta base in F3.
// Exit 0: F1 is closed (both hosts stay open after a refused commit), and F3 still shows.
// F3 needs a network delay. The receiver sends frame 6 in three parts (pd_wire.h:329-337), and with no delay the reset
// of the closed link arrives between them. replay.py --repro gives 2 ms in a private network namespace.
//
// Build and run: python3 tests/formal/pd-usb4-lease/replay.py --repro
#include "../../pd_loopback.h"
#include "../../batch_snapshot_fixture.h"
#include "../../batch_mock_engine.h"
#include "../../../engine/gfx1151/limits.h"
#include "../../../engine/serve/pd_native.h"
#include <iostream>
#include <numeric>
#include <sys/ioctl.h>
#include <sys/socket.h>

namespace {
constexpr int kRows = 64;

struct Result { bool receiver_fence, producer_fence; size_t left; std::string producer, next; };

// One transfer. during runs on the receiver thread after the credit check and before the first lane byte.
Result Transfer(int timeout_ms, const std::function<void(pd::Receiver&, const std::string&)>& during) {
  Engine engine;
  for (int i = 0; i < 2; ++i) {
    auto& seq = *engine.sequences_.emplace_back(std::make_unique<SequenceState>(256));
    seq.compact_state = true;
    seq.qc.erase(kLayers);
    seq.qc.at(3).raw_slots = 16;
  }
  auto& source = *engine.sequences_[0];
  source.hist.resize(kRows);
  std::iota(source.hist.begin(), source.hist.end(), 1);
  assert(source.retained.Forward(kRows, 0, kRows).empty());
  ConversationResume resume;
  resume.length = kRows;
  resume.prompt_only = true;
  std::vector<float> stacks(size_t(kMaxRows + 1) * kWide, 31), carry(kWide, 32), logits(kVocab);
  const auto snapshot = ConversationStateIO::Save(engine, source, resume, stacks.data(), carry.data());

  std::array<int, 4> tx{}, rx{};
  for (size_t i = 0; i < 4; ++i) {
    int pair[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, pair)) throw std::runtime_error("socketpair");
    tx[i] = pair[0];
    rx[i] = pair[1];
  }
  pd::Config send{};
  send.bind = {"127.0.0.1", "127.0.0.5"};
  send.peer = {"127.0.0.2", "127.0.0.6"};
  send.key.fill(42);
  send.identity = std::string(64, 'a');
  send.timeout_ms = 5000;
  auto receive = send;
  std::swap(receive.bind, receive.peer);
  send.timeout_ms = timeout_ms;
  send.streams = std::make_shared<pd::wire::HostStreams>(tx);
  receive.streams = std::make_shared<pd::wire::HostStreams>(rx);

  ServeRequest request;
  request.ids = source.hist;
  request.spec = 0;
  request.max_tokens = 1;
  request.pd_ticket = std::string(64, 'a');
  pd::Receiver* self = nullptr;
  pd::Receiver::BaseLookup lookup = [&](std::span<const int>, const StateTenant&) {
    during(*self, request.pd_ticket);
    return std::shared_ptr<const ConversationSnapshot>{};
  };
  Result result{};
  {
    auto receiver = ListenForTest<pd::Receiver>(receive, *engine.sequences_[1], 4096, size_t(64) << 20, size_t(256), lookup);
    self = receiver.get();
    send.port = receive.port;
    if (!receiver->ReserveTicket(request.pd_ticket, kRows, false)) throw std::runtime_error("no credit");
    try {
      pd::Publish(send, request, *snapshot, ConversationStateIO::HeadBytes(source), 4096, 48, logits);
      result.producer = "sent";
    } catch (const std::exception& error) {
      result.producer = error.what();
    }
    for (int i = 0; i < 200 && !receive.streams->poisoned; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    try {
      receiver->ReserveTicket(std::string(64, 'b'), kRows, false);
      result.next = "accepted";
    } catch (const std::invalid_argument& error) {
      result.next = error.what();
    }
  }
  result.receiver_fence = receive.streams->poisoned;
  result.producer_fence = send.streams->poisoned;
  for (int fd : rx) { int n = 0; ioctl(fd, FIONREAD, &n); result.left += size_t(n); ::close(fd); }
  for (int fd : tx) { int n = 0; ioctl(fd, FIONREAD, &n); result.left += size_t(n); ::close(fd); }
  return result;
}
void Print(const char* name, const Result& r) {
  std::cout << name << "\n  receiver fenced: " << r.receiver_fence << ", producer fenced: " << r.producer_fence
            << ", bytes left in the lanes: " << r.left << "\n  the producer reports: " << r.producer
            << "\n  the next reservation: " << r.next << std::endl;
}
}  // namespace

int main() {
  const auto f1 = Transfer(5000, [](pd::Receiver& receiver, const std::string& ticket) { receiver.Cancel(ticket); });
  Print("F1: the client leaves while the bytes move", f1);
  const auto f3 = Transfer(1000, [](pd::Receiver&, const std::string&) { std::this_thread::sleep_for(std::chrono::milliseconds(1500)); });
  Print("F3: the producer reaches its deadline before frame 6", f3);
  const bool closed = !f1.receiver_fence && !f1.producer_fence && f1.left == 0 && f1.next == "accepted" &&
                      f1.producer == "PD commit refused by the receiver";
  const bool shown = f3.receiver_fence && !f3.producer_fence;
  std::cout << "F1 is " << (closed ? "closed" : "OPEN") << ", F3 " << (shown ? "shows" : "does not show") << std::endl;
  return !(closed && shown);
}
