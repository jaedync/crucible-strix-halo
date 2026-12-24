// CPU only. The four nonblocking socket pairs exercise the same byte loops as
// the devices. Production descriptor admission must reject those sockets.
#include <atomic>
#include <unistd.h>
// The stream loop finds these wrappers before the system calls. They stand
// in for a driver that reports more bytes than it was asked to move.
namespace crucible::pd::wire {
static std::atomic<bool> excess_count{false};
static ssize_t read(int fd, void* data, size_t count) {
  const ssize_t n = ::read(fd, data, count);
  return n > 0 && excess_count ? ssize_t(count + 1) : n;
}
static ssize_t write(int fd, const void* data, size_t count) {
  const ssize_t n = ::write(fd, data, count);
  return n > 0 && excess_count ? ssize_t(count + 1) : n;
}
}  // namespace crucible::pd::wire
#include "pd_loopback.h"
#include "../engine/serve/pd_options.h"
#include <cassert>
#include <csignal>
#include <future>
#include <numeric>

namespace w = crucible::pd::wire;

template<class F> bool Fails(F operation) {
  try { operation(); }
  catch (const std::exception&) { return true; }
  return false;
}

struct Lanes {
  std::array<int,4> tx{}, rx{};
  Lanes() {
    for (size_t i = 0; i < tx.size(); ++i) {
      int pair[2];
      assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, pair) == 0);
      int limit = 8192; // force short writes on every large leaf
      assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &limit, sizeof(limit)) == 0);
      tx[i] = pair[0];
      rx[i] = pair[1];
    }
  }
  ~Lanes() {
    for (int fd : tx) close(fd);
    for (int fd : rx) close(fd);
  }
};

void TestDescriptorAdmission() {
  crucible::pd::Options opts;
  assert(!opts.usb4);
  opts.Parse("--pd-usb4-fds", "20,21,22,23");
  assert(opts.usb4 && opts.usb4->at(3) == 23);
  for (auto invalid : {"", "1,2,3,4", "3,4,5", "3,4,5,6,7", "3,4,5,5", "-1,4,5,6", "3,4,a,5"})
    assert(Fails([&] { opts.Parse("--pd-usb4-fds", invalid); }));
  Lanes lanes;
  assert(Fails([&] { w::HostStreams::Adopt(lanes.tx); }));
  opts.role = "recv";
  opts.key_file = "key";
  opts.identity.assign(64, 'b');
  opts.port = 35420;
  opts.bind.fill("127.0.0.1");
  opts.peer.fill("127.0.0.2");
  opts.usb4 = lanes.tx;
  try { opts.Validate(); assert(false); }
  catch (const std::invalid_argument& e) {
    assert(std::string_view(e.what()).find("character") != std::string_view::npos);
  }
}

enum class Fault { None, Mode, WrongKey, Crossed, Lost, Timeout, Damage, Cancel };

void TestTransfer(Fault fault) {
  Lanes lanes, orphan;
  w::Config tx{};
  tx.key.fill(42);
  tx.bind.fill("127.0.0.1");
  tx.peer.fill("127.0.0.2");
  tx.timeout_ms = fault == Fault::Timeout ? 200 : 3000;
  auto rx = tx;
  std::swap(rx.bind, rx.peer);
  // Dependency injection is confined to this fixture. The config file
  // path always uses HostStreams::Adopt.
  auto a = std::make_shared<w::HostStreams>(lanes.tx);
  auto b = std::make_shared<w::HostStreams>(lanes.rx);
  if (fault != Fault::Mode) tx.streams = a;
  rx.streams = b;
  std::atomic<bool> cancel{false};
  if (fault == Fault::Cancel) rx.cancel = &cancel;
  if (fault == Fault::WrongKey) tx.key[0]++;
  if (fault == Fault::Crossed) std::swap(a->fd[0], a->fd[1]);
  if (fault == Fault::Lost) assert(shutdown(a->fd[3], SHUT_RDWR) == 0);
  if (fault == Fault::Timeout || fault == Fault::Cancel) b->fd[2] = orphan.rx[2];
  std::jthread stop;
  if (fault == Fault::Cancel) {
    stop = std::jthread([&](std::stop_token done) {
      while (!done.stop_requested() && !(a->busy && b->busy)) std::this_thread::yield();
      cancel = true;
    });
  }
  auto listener = ListenForTest<w::Listener>(rx);
  tx.port = rx.port;
  constexpr size_t n = (5 << 20) + 99;
  std::vector<char> src(2*n), dst(2*n), previous(2*n);
  for (size_t i = 0; i < src.size(); ++i) src[i] = char((i * 79 + i / 43) % 251);
  auto make = [&](auto& data, size_t split) {
    w::Snapshot s;
    s.header = {'x', 'y'};
    s.rest = {{data.data(), split}, {data.data() + split, n - split}};
    s.blocks = {{{data.data() + n, split}, {data.data() + n + split, n - split}}};
    return s;
  };
  auto source = make(src, 75099), target = make(dst, 62177), base = make(previous, 524500);
  auto run = [&](bool delta, bool reject) {
    bool committed = false;
    auto worker = std::async(std::launch::async, [&] {
      return listener->Receive([&](auto& id, auto& header) {
        assert(id == "usb4" && header == source.header);
        return target;
      }, delta ? &base : nullptr, [&](auto&) { committed = true; });
    });
    if (reject) {
      assert(Fails([&] { w::Send(tx, "usb4", source); }));
      assert(Fails([&] { worker.get(); }));
      assert(!committed);
      return;
    }
    auto sent = w::Send(tx, "usb4", source);
    auto got = worker.get();
    assert(committed && dst == src && got.reused_blocks == size_t(delta));
    assert(sent.hashes == got.hashes && sent.rail_bytes == got.rail_bytes);
    assert(std::accumulate(got.rail_bytes.begin(), got.rail_bytes.end(), size_t(0)) == (delta ? n : 2*n));
    for (auto bytes : got.rail_bytes) assert(bytes);
    std::copy(dst.begin(), dst.end(), previous.begin());
    base.hashes = got.hashes;
  };
  if (fault == Fault::None || fault == Fault::Damage) {
    run(false, false);
    src[57]++;
    if (fault == Fault::Damage) previous[n + 7] ^= 1;
    run(true, fault == Fault::Damage);
  } else {
    run(false, true);
  }
  if (fault == Fault::None || fault == Fault::WrongKey || fault == Fault::Mode) {
    assert(!a->poisoned && !b->poisoned);
  } else {
    assert(a->poisoned && b->poisoned);
    if (fault == Fault::Damage) run(false, true); // cannot reuse either side
  }
}

template<class Fn> void MustFail(Fn fn, std::string_view reason) {
  try { fn(); }
  catch (const std::exception& e) {
    assert(std::string_view(e.what()).find(reason) != std::string_view::npos);
    return;
  }
  assert(false);
}

void TestDescriptorChecks() {
  using Group = w::HostStreams;
  Lanes lanes;
  auto metadata = [](int fd) {
    return Group::Device{O_RDWR | O_NONBLOCK, S_IFCHR, makedev(10, fd), "/dev/tbstream" + std::to_string(fd)};
  };
  auto reject = [&](auto edit, std::string_view why) {
    MustFail([&] {
      Group::Checked(lanes.tx, [&](int fd) {
        auto info = metadata(fd);
        if (fd == lanes.tx[1]) edit(info);
        return info;
      });
    }, why);
  };
  reject([](auto& m) { m.flags = O_RDONLY | O_NONBLOCK; }, "read/write");
  reject([](auto& m) { m.flags = O_RDWR; }, "nonblocking");
  reject([](auto& m) { m.mode = S_IFREG; }, "character");
  reject([](auto& m) { m.device = makedev(11, 7); }, "misc");
  reject([](auto& m) { m.path = "/dev/tbstream1x"; }, "path");
  reject([&](auto& m) { m.device = metadata(lanes.tx[0]).device; }, "duplicate");
  for (int fd : lanes.tx) assert(fcntl(fd, F_SETFD, 0) == 0);
  auto group = Group::Checked(lanes.tx, metadata);
  for (int fd : lanes.tx) assert(fcntl(fd, F_GETFD) & FD_CLOEXEC);
  Group::Lease held(group.get());
  MustFail([&] { Group::Lease busy(group.get()); }, "busy");
  held.state = w::LaneLease::Committed;
}

void TestLaneProofAndControlLoss() {
  Lanes lanes, control;
  w::Config cfg{};
  cfg.port = 34000;
  cfg.key.fill(7);
  cfg.streams = std::make_shared<w::HostStreams>(lanes.tx);
  w::detail::Link link(cfg);
  link.fd[0] = dup(control.tx[0]);
  assert(link.fd[0] >= 0);
  link.secret = cfg.key;
  // Echoing our own role must fail even if every lane number is correct.
  for (int i = 0; i < 4; ++i) {
    auto tag = w::detail::Mac(link.secret, 33 + 2*i, {});
    assert(write(lanes.rx[i], tag.data(), tag.size()) == 32);
  }
  MustFail([&] { link.BindStreams(true); }, "lane 0 proof");
  for (int i = 0; i < 4; ++i) {
    w::Hash tag{};
    assert(read(lanes.rx[i], tag.data(), tag.size()) == 32);
    assert(tag == w::detail::Mac(link.secret, 33 + 2*i, {}));
  }
  MustFail([&] { link.BindStreams(true, std::chrono::milliseconds(15)); }, "proof timeout");
  // Earlier proof failures can leave bytes on other streams.
  Lanes fresh;
  cfg.streams = std::make_shared<w::HostStreams>(fresh.tx);
  assert(shutdown(fresh.rx[3], SHUT_RDWR) == 0);
  MustFail([&] { link.BindStreams(true); }, "lane 3 proof: USB4 stream disconnected");
  assert(shutdown(control.rx[0], SHUT_RDWR) == 0);
  char byte = 0;
  MustFail([&] { cfg.streams->Move(1, link.fd[0], &byte, 1, false, [&] { link.Check(); }); }, "control link");
}

void TestExcessByteCount() {
  Lanes lanes, control;
  const w::HostStreams sender(lanes.tx), receiver(lanes.rx);
  char bytes[8]{};
  sender.Move(0, control.tx[0], bytes, sizeof(bytes), true, [] {});
  w::excess_count = true;
  // One check per call. A wrapped remainder would start another pass.
  for (bool tx : {true, false}) {
    int passes = 0;
    MustFail([&] {
      (tx ? sender : receiver).Move(0, control.tx[0], bytes, sizeof(bytes), tx, [&] {
        if (++passes > 1) throw std::runtime_error("second pass");
      });
    }, "invalid byte count");
  }
  w::excess_count = false;
}

enum class Break { Stall, Close, Flip };
void TestBrokenPayload(Break fault) {
  Lanes lanes, bridge;
  w::Config tx{};
  tx.key.fill(42);
  tx.bind.fill("127.0.0.1");
  tx.peer.fill("127.0.0.2");
  tx.timeout_ms = 1500;
  auto rx = tx;
  std::swap(rx.bind, rx.peer);
  tx.streams = std::make_shared<w::HostStreams>(lanes.tx);
  rx.streams = std::make_shared<w::HostStreams>(lanes.rx);
  rx.streams->fd[3] = bridge.rx[3];
  auto listener = ListenForTest<w::Listener>(rx);
  tx.port = rx.port;
  const size_t size = 4 << 20;
  std::vector<char> src(size, 'x'), dst(size);
  w::Snapshot source, target;
  source.header = {'a'};
  source.rest = {src};
  target.rest = {dst};
  // Relay only lane 3. First relay both 32-byte proofs, then break after
  // 300 KiB of actual payload. The other three lanes remain direct.
  auto proxy = std::async(std::launch::async, [&] {
    auto end = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    auto copy = [&](int from, int to, size_t bytes, bool flip) {
      char buf[4096];
      while (bytes) {
        assert(std::chrono::steady_clock::now() < end);
        const ssize_t n = read(from, buf, std::min(bytes, sizeof(buf)));
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) { std::this_thread::yield(); continue; }
        assert(n > 0);
        if (flip) { buf[0] ^= 1; flip = false; }
        for (ssize_t at = 0; at < n;) {
          assert(std::chrono::steady_clock::now() < end);
          const ssize_t sent = write(to, buf + at, n - at);
          if (sent < 0 && (errno == EINTR || errno == EAGAIN)) { std::this_thread::yield(); continue; }
          assert(sent > 0);
          at += sent;
        }
        bytes -= n;
      }
    };
    copy(lanes.rx[3], bridge.tx[3], 32, false);
    copy(bridge.tx[3], lanes.rx[3], 32, false);
    constexpr size_t cut = 300 << 10;
    copy(lanes.rx[3], bridge.tx[3], cut, false);
    if (fault == Break::Flip) copy(lanes.rx[3], bridge.tx[3], (1 << 20) - cut, true);
    if (fault == Break::Close) {
      shutdown(bridge.tx[3], SHUT_RDWR);
      // Leave the producer blocked until the receiver reports the faulty lane.
    }
  });
  bool committed = false;
  auto transfer = [&] {
    return listener->Receive([&](auto&,auto&) { return target; }, nullptr, [&](auto&) { committed = true; });
  };
  auto receiver = std::async(std::launch::async, transfer);
  if (fault == Break::Close) {
    // Only the receiver sees the fault on its physical stream. The
    // producer sees control loss and must not blame an unrelated lane.
    try {
      w::Send(tx, "relay", source);
      assert(false);
    } catch (const std::exception& e) {
      assert(std::string_view(e.what()) == "USB4 control link lost");
    }
  } else {
    assert(Fails([&]{ w::Send(tx, "relay", source); }));
  }
  if (fault == Break::Flip) MustFail([&]{ receiver.get(); }, "checksum");
  else if (fault == Break::Close) MustFail([&]{ receiver.get(); }, "lane 3");
  else assert(Fails([&]{ receiver.get(); }));
  proxy.get();
  assert(!committed && tx.streams->poisoned && rx.streams->poisoned);
}

int main() {
  std::signal(SIGPIPE, SIG_IGN); // failed simulated writes must return EPIPE
  TestDescriptorAdmission();
  TestDescriptorChecks();
  TestLaneProofAndControlLoss();
  TestExcessByteCount();
  for (auto fault : {Break::Stall, Break::Close, Break::Flip}) TestBrokenPayload(fault);
  for (auto fault : {Fault::None, Fault::Mode, Fault::WrongKey, Fault::Crossed, Fault::Lost,
                     Fault::Timeout, Fault::Damage, Fault::Cancel}) TestTransfer(fault);
}
