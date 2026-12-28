#include "pd_loopback.h"
#include <cassert>
#include <future>
#include <iostream>
#include <random>
using namespace crucible::pd::wire;
using Buffer = std::vector<char>;
static WireBytes Split(Buffer &data, size_t stride) {
  WireBytes out;
  for (size_t i = 0; i < data.size(); i += stride)
    out.emplace_back(data.data() + i, std::min(stride, data.size() - i));
  return out;
}
struct Blob {
  Buffer rest, kv, tail;
  explicit Blob(size_t n, char c) : rest(n, c), kv(n, c + 1), tail(n, c + 2) {}
  Snapshot View(size_t stride) {
    return {Split(rest, stride),
            {Split(kv, stride), Split(tail, stride)},
            {},
            {'h', 'i'}};
  }
  bool operator==(const Blob &) const = default;
};
template <class F> bool Fails(F fn) {
  try {
    fn();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}
// Send through real sockets so EOF, length bounds and authentication all
// exercise the same decoder as a network transfer.
static void TestTransportFraming(const Config& config) {
  for (int cut : {0, 3, 15, 36, 38, 39, -1}) {
    detail::Link tx(config), rx(config);
    int sockets[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sockets) == 0);
    tx.fd[0] = sockets[0];
    rx.fd[0] = sockets[1];
    rx.secret = tx.secret = config.key;
    detail::Buffer payload{1, 2, 3};
    if (cut == 39) {
      tx.Put(8, payload);
      assert(rx.Get(8, payload.size()) == payload);
      tx.Put(8, payload);
      assert(Fails([&] { rx.Get(8, payload.size() - 1); }));
      continue;
    }
    detail::Buffer frame;
    detail::Write32(frame, payload.size());
    auto tag = detail::Mac(config.key, 8, payload);
    frame.insert(frame.end(), tag.begin(), tag.end());
    frame.insert(frame.end(), payload.begin(), payload.end());
    if (cut < 0) {
      frame[4] ^= 1;  // A complete frame with a corrupt authentication tag.
      tx.IO(0, frame.data(), frame.size(), true);
    } else {
      tx.IO(0, frame.data(), cut, true);
    }
    assert(shutdown(tx.fd[0], SHUT_WR) == 0);
    assert(Fails([&] { rx.Get(8, payload.size()); }));
  }
}

static void GeneratedFrames(Config config) {
  std::mt19937 rng(75281);
  std::atomic<bool> cancelled{false};
  config.cancel = &cancelled;
  for (int trial = 0; trial < 4096; ++trial) {
    detail::Link tx(config), rx(config);
    int sockets[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sockets) == 0);
    tx.fd[0] = sockets[0];
    rx.fd[0] = sockets[1];
    rx.secret = tx.secret = config.key;
    const uint8_t type = uint8_t(rng());
    detail::Buffer payload(rng() % 513);
    for (auto& byte : payload) byte = uint8_t(rng());
    tx.Put(type, payload);
    assert(rx.Get(type, payload.size()) == payload);
    // Reuse the stream to detect any unread bytes from the first frame.
    if (trial % 4 == 0) {
      detail::Buffer frame;
      detail::Write32(frame, payload.size());
      const auto tag = detail::Mac(tx.secret, type, payload);
      frame.insert(frame.end(), tag.begin(), tag.end());
      frame.insert(frame.end(), payload.begin(), payload.end());
      tx.IO(0, frame.data(), rng() % frame.size(), true);
      assert(shutdown(tx.fd[0], SHUT_WR) == 0);
      assert(Fails([&] { rx.Get(type, payload.size()); }));
    } else if (trial % 4 == 1) {
      tx.Put(type, payload);
      cancelled = true;
      assert(Fails([&] { rx.Get(type, payload.size()); }));
      cancelled = false;
      assert(rx.Get(type, payload.size()) == payload);
    } else if (trial % 4 == 2) {
      tx.Put(type, payload);
      assert(Fails([&] { rx.Get(type ^ 1, payload.size()); }));
    } else {
      payload.push_back(0);
      tx.Put(type, payload);
      assert(Fails([&] { rx.Get(type, payload.size() - 1); }));
    }
  }
}

static void TestInvalidBaseFlag(const Config& config) {
  detail::Link tx(config), rx(config);
  int sockets[2];
  assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sockets) == 0);
  tx.fd[0] = sockets[0];
  rx.fd[0] = sockets[1];
  rx.secret = tx.secret = config.key;
  detail::Buffer invalid{2};
  rx.Put(6, invalid);
  assert(shutdown(rx.fd[0], SHUT_WR) == 0);
  Buffer rest(1, 'x');
  Snapshot src;
  src.rest = Split(rest, 1);
  assert(Fails([&] { detail::Transfer(tx, src, true, nullptr, {}, {}); }));
  // Only geometry may precede reservation of the payload lanes.
  assert(rx.Get(5, 8).size() == 8);
  char byte;
  assert(recv(rx.fd[0], &byte, 1, MSG_DONTWAIT) == -1 && errno == EAGAIN);
}

static void TestHmacAuthentication(const Config& config) {
  detail::Link tx(config), rx(config);
  int sockets[2];
  assert(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sockets) == 0);
  tx.fd[0] = sockets[0];
  rx.fd[0] = sockets[1];
  tx.secret = rx.secret = config.key;
  detail::Buffer payload{1, 2, 3}, frame;
  detail::Write32(frame, payload.size());
  auto tag = detail::Mac(tx.secret, 8, payload);
  frame.insert(frame.end(), tag.begin(), tag.end());
  frame.insert(frame.end(), payload.begin(), payload.end());
  tx.IO(0, frame.data(), frame.size(), true);
  assert(rx.Get(8, payload.size()) == payload);
  frame.back() ^= 1;
  tx.IO(0, frame.data(), frame.size(), true);
  assert(Fails([&] { rx.Get(8, payload.size()); }));
  rx.secret[0] ^= 1;
  tx.Put(8, payload);
  assert(Fails([&] { rx.Get(8, payload.size()); }));

  // Replay the producer nonce and a proof valid for a previous receiver
  // challenge. Reject on the first rail, before accepting a secondary.
  Hash nonce{1}, previous{2}, fresh{};
  detail::Buffer context{'P', 'D', 'W', '3'};
  for (const auto& n : {nonce, previous}) context.insert(context.end(), n.begin(), n.end());
  auto old = detail::Mac(detail::Mac(config.key, 0, context), 2, {});
  tx.IO(0, nonce.data(), nonce.size(), true);
  tx.IO(0, old.data(), old.size(), true);
  try {
    rx.Authenticate(false);
    assert(false);
  } catch (const std::runtime_error& err) {
    assert(std::string_view(err.what()) == "PD authentication or payload mismatch");
  }
  tx.IO(0, fresh.data(), fresh.size(), false);
  assert(fresh != previous);
}

// Sockets that connect to one rail and send nothing. The kernel completes a loopback connection inside connect().
class IdlePeers {
  std::vector<int> fds_;

public:
  IdlePeers(const std::string& from, const std::string& to, int port, int count) {
    const auto target = detail::Address(to, uint16_t(port));
    for (int i = 0; i < count; ++i) {
      fds_.push_back(detail::Socket());
      detail::Bind(fds_.back(), from, 0);
      const int done = connect(fds_.back(), reinterpret_cast<const sockaddr*>(&target), sizeof target);
      assert(done == 0 || errno == EINPROGRESS);
    }
  }
  IdlePeers(const IdlePeers&) = delete;
  IdlePeers& operator=(const IdlePeers&) = delete;
  ~IdlePeers() {
    for (int fd : fds_) close(fd);
  }
};

// Silent connections wait on a rail in front of the producer. Its one Send must still pass. The receiver can lose
// one Receive for each silent socket on rail 0 that has the address of the producer, and its service then calls
// Receive again (as pd::Receiver::Loop does).
static void TestIdleConnections(const Config& a, const Config& b) {
  const std::string stranger = "127.0.0.9";
  std::string failures;
  struct Case { const char* name; int rail; bool own_address; int count, lost; };
  for (const Case& c : {Case{"another host on rail 0", 0, false, 16, 0}, Case{"another host on rail 1", 1, false, 16, 0},
                        Case{"the address of the producer on rail 0", 0, true, 1, 1},
                        Case{"the address of the producer on rail 1", 1, true, 2, 0}}) {
    Config sender = a, receiver = b;
    std::atomic<bool> cancelled{false};
    receiver.cancel = &cancelled;
    auto listener = ListenForTest<Listener>(receiver);
    sender.port = receiver.port;
    Blob source(70001, 5), dest(70001, 0);
    const IdlePeers idle(c.own_address ? a.bind[c.rail] : stranger, b.bind[c.rail], receiver.port + c.rail, c.count);
    auto service = std::async(std::launch::async, [&] {
      std::string errors;
      for (int lost = 0; lost <= c.lost; ++lost) {
        try {
          listener->Receive([&](auto&, auto&) { return dest.View(70001); });
          return std::string();
        } catch (const std::exception& error) {
          errors += std::string(" receiver: ") + error.what();
        }
      }
      return errors;
    });
    std::string failure;
    try {
      Send(sender, "idle", source.View(70001));
    } catch (const std::exception& error) {
      failure = std::string(" producer: ") + error.what();
    }
    cancelled = true;
    failure += service.get();
    if (!failure.empty() || !(source == dest)) failures += std::string("\n") + c.name + ":" + failure;
  }
  if (!failures.empty()) throw std::runtime_error("idle connections" + failures);
}

// The receiver side of a transfer with a chosen end.
class KeyedPeer {
  Config cfg_;
  std::array<int, 2> listeners_{-1, -1};

public:
  explicit KeyedPeer(const Config& c) : cfg_(c) {
    for (int i = 0; i < 2; ++i) {
      listeners_[i] = detail::Socket();
      detail::Bind(listeners_[i], c.bind[i], c.port + i);
      assert(listen(listeners_[i], 4) == 0);
    }
  }
  KeyedPeer(const KeyedPeer&) = delete;
  KeyedPeer& operator=(const KeyedPeer&) = delete;
  ~KeyedPeer() {
    for (int fd : listeners_)
      if (fd >= 0) close(fd);
  }
  void Handshake(detail::Link& link) {
    link.Accept(0, listeners_[0]);
    link.Authenticate(false, listeners_);
  }
  // Takes the metadata and the geometry, and then stops reading.
  void Stall(std::future<void> release) {
    detail::Link link(cfg_);
    Handshake(link);
    link.Get(8, 1 << 10);
    link.Get(5, 1 << 10);
    detail::Buffer full{0};
    link.Put(6, full);
    release.wait();
  }
};

// Other hosts can fill the backlog of rail 1 while the receiver is idle. The kernel then drops the connection of the
// producer, and tries again only after the handshake limit. So the receiver empties rail 1 when a handshake starts.
// A wrong nonce and silent connections from the address of the producer can still arrive after that, in front of the
// real one.
static void TestIdleConnectionsDuringHandshake(Config a, Config b) {
  auto peer = ListenForTest<KeyedPeer>(b);
  a.port = b.port;
  detail::Link tx(a), rx(b);
  const IdlePeers strangers("127.0.0.9", b.bind[1], b.port + 1, 80);
  auto received = std::async(std::launch::async, [&] { peer->Handshake(rx); });
  tx.Connect(0);
  tx.Wait(tx.fd[0], POLLIN);  // the handshake of the receiver started
  detail::Link stale(a);
  stale.Connect(1);
  Hash wrong{99};
  stale.IO(1, wrong.data(), 32, true);
  const IdlePeers idle(a.bind[1], b.bind[1], b.port + 1, 2);
  tx.Limit(400);
  tx.Connect(1);
  tx.Authenticate(true);
  received.get();
}

// The default limit must end the send while the engine watchdog of the producer still has time (pd.rs gives the engine
// 35 s after the prompt budget). A later end makes the producer loop return.
static void TestStalledReceiver(Config a, Config b) {
  a.timeout_ms = Config{}.timeout_ms;
  auto peer = ListenForTest<KeyedPeer>(b);
  a.port = b.port;
  std::promise<void> release;
  auto stalled = std::async(std::launch::async, [&] { peer->Stall(release.get_future()); });
  Buffer payload(64 << 20, 'x');  // more than the socket buffers of both rails
  auto sent = std::async(std::launch::async, [&]() -> std::string {
    try {
      Send(a, "stalled", Snapshot{Split(payload, 1 << 20), {}, {}, {'h'}});
    } catch (const std::runtime_error& error) {
      return error.what();
    }
    return "no error";
  });
  const bool in_time = sent.wait_for(std::chrono::seconds(20)) == std::future_status::ready;
  release.set_value();
  const auto error = sent.get();
  stalled.get();
  if (!in_time || error != "PD transfer timeout")
    throw std::runtime_error("stalled receiver: " + (in_time ? error : std::string("the send went on for 20 s")));
}

int main(int argc, char **) {
  size_t n = argc > 1 ? ((256ull << 20) / 3) : ((2ull << 20) + 253);
  Config a{{"127.0.0.1", "127.0.0.5"},
           {"127.0.0.2", "127.0.0.6"},
           1,
           {1},
           5000};
  GeneratedFrames(a);
  TestInvalidBaseFlag(a);
  TestTransportFraming(a);
  TestHmacAuthentication(a);
  Config b = a;
  std::swap(b.bind, b.peer);
  // The stalled send takes its full limit, so it runs beside the other tests.
  std::future<void> stall;
  if (argc == 1) {
    stall = std::async(std::launch::async, TestStalledReceiver, a, b);
    TestIdleConnections(a, b);
    TestIdleConnectionsDuringHandshake(a, b);
  }
  Blob source(n, 5), dest(n, 0), old(n, 0);
  auto src = source.View(90003), dst = dest.View(133173),
       base = old.View(234531);
  auto listener = ListenForTest<Listener>(b);
  a.port = b.port;
  auto run = [&](int reused, bool reject = false) {
    auto rx = std::async(std::launch::async, [&] {
      return listener->Receive(
          [&](const std::string &id, const std::vector<char> &header) {
            assert(header == src.header && id == "test");
            return dst;
          },
          &base,
          [&](const Stats &st) {
            if (reject)
              throw std::runtime_error("blocked commit");
            assert(st.reused_blocks == size_t(reused) && source == dest);
          });
    });
    if (reused < 0) {
      assert(Fails([&] { Send(a, "test", src); }));
      assert(Fails([&] { rx.get(); }));
      return;
    }
    Stats s = Send(a, "test", src), r = rx.get();
    assert(s.hashes == r.hashes && s.rail_bytes == r.rail_bytes);
    assert(s.wire_bytes == s.bytes - n * reused &&
           s.reused_blocks == size_t(reused));
    assert(s.rail_bytes[0] > 0 && s.rail_bytes[1] > 0 && source == dest);
    std::cout << "reuse=" << reused << " bytes=" << s.wire_bytes
              << " wire_ms=" << r.wire_ms << " elapsed_ms=" << r.elapsed_ms
              << " ack_ms=" << s.elapsed_ms << std::endl;
    std::copy(dest.kv.begin(), dest.kv.end(), old.kv.begin());
    std::copy(dest.tail.begin(), dest.tail.end(), old.tail.begin());
    base.hashes = r.hashes;
  };
  base.blocks.clear();
  run(0);
  base.blocks = old.View(234531).blocks;
  source.rest[0] = 9;
  source.tail[n - 1] = 42;
  run(1);
  run(2);
  if (argc > 1) {
    base.blocks.clear();
    base.hashes.clear();
    run(0);
    return 0;
  }
  // A wrong first prediction and a subsequent unpredicted hit exercise
  // overwrite and deferred reuse after draining the workers.
  base.predicted_blocks = 1;
  ++source.kv[17];
  run(1);
  run(2);
  base.predicted_blocks = 0;
  run(2);
  base.predicted_blocks = SIZE_MAX;
  old.kv[0] ^= 1;
  run(-1);
  old.kv[0] ^= 1;
  run(-1, true);
  a.key[0] = 3;
  run(-1);
  a.key[0] = 1;
  run(2);
  // A geometry mismatch or modified header aborts the handoff, never a partial
  // commit.
  dst.blocks.pop_back();
  run(-1);
  dst = dest.View(73113);
  run(2);
  // Authenticated peer with a damaged stream, abruptly closed second link,
  // or receiver cancellation during transfer. Exercise real receive and
  // verification pipeline. No staged snapshot may be published.
  for (int failure = 0; failure < 3; ++failure) {
    Config sender = a, receiver = b;
    std::atomic<bool> cancelled{false}, published{false};
    receiver.cancel = &cancelled;
    auto rx = ListenForTest<Listener>(receiver);
    sender.port = receiver.port;
    Buffer target((2 << 20) + 111);
    auto result = std::async(std::launch::async, [&] {
      return Fails([&] {
        rx->Receive(
            [&](auto &, auto &) {
              return Snapshot{Split(target, 14253), {}, {}, {}};
            },
            nullptr, [&](auto &) { published = true; });
      });
    });
    {
      detail::Link tx(sender);
      tx.Connect(0);
      tx.Authenticate(true);
      detail::Buffer header{0, 0, 0, 1, 'a'};
      tx.Put(8, header);
      detail::Buffer geom;
      detail::Write32(geom, 0);
      detail::Write32(geom, target.size());
      tx.Put(5, geom);
      auto decision = tx.Get(6, 1);
      assert(decision == detail::Buffer{0});
      Buffer payload(1 << 20, 'x');
      tx.IO(0, payload.data(), payload.size(), true);
      if (failure == 0) {
        tx.IO(1, payload.data(), payload.size(), true);
        tx.IO(0, payload.data(), 111, true);
        detail::Buffer corrupt(32, 0);
        tx.Put(9, corrupt);
      } else if (failure == 2) {
        cancelled = true;
        assert(result.wait_for(std::chrono::milliseconds(500)) ==
               std::future_status::ready);
      }
    }
    assert(result.get() && !published);
  }
  // A stalled peer must not own the listener for the payload timeout.
  // Cover both a silent primary and a valid primary missing its second rail.
  for (bool primary_ok : {false, true}) {
    auto result = std::async(std::launch::async, [&] {
      return Fails([&] { listener->Receive({}); });
    });
    detail::Link orphan(a);
    orphan.Connect(0);
    if (primary_ok) {
      Hash local{1}, remote{};
      orphan.IO(0, local.data(), 32, true);
      orphan.IO(0, remote.data(), 32, false);
      detail::Buffer ctx{'P', 'D', 'W', '3'};
      for (const auto &n : {local, remote})
        ctx.insert(ctx.end(), n.begin(), n.end());
      auto session = detail::Mac(a.key, 0, ctx);
      auto tag = detail::Mac(session, 2, {});
      orphan.IO(0, tag.data(), 32, true);
      orphan.IO(0, tag.data(), 32, false);
      detail::Verify(tag, detail::Mac(session, 1, {}));
    }
    if (result.wait_for(std::chrono::milliseconds(1200)) !=
        std::future_status::ready)
      throw std::runtime_error("unbounded handshake");
    assert(result.get());
  }
  // An earlier secondary has the expected IP but the wrong nonce. The
  // legitimate pair still completes on the same listener.
  {
    detail::Link stale(a);
    stale.Connect(1);
    Hash wrong{99};
    stale.IO(1, wrong.data(), 32, true);
    run(2);
  }
  // A cancellable service can idle past both its data and handshake limits.
  {
    std::atomic<bool> cancelled{false};
    Config idle = b;
    idle.timeout_ms = 1000;  // also the limit of the real transfer below, so a busy host needs a margin
    idle.cancel = &cancelled;
    auto service = ListenForTest<Listener>(idle);
    auto result = std::async(std::launch::async, [&] {
      return service->Receive([&](auto &, auto &) { return dst; });
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    Config client = a;
    client.port = idle.port;
    auto stats = Send(client, "idle", src);
    assert(stats.bytes == result.get().bytes && source == dest);
  }
  Config timed = b;
  timed.timeout_ms = 50;
  auto slow = ListenForTest<Listener>(timed);
  assert(Fails([&] { slow->Receive({}); }));
  std::atomic<bool> stop{false};
  timed.timeout_ms = 5000;
  timed.cancel = &stop;
  auto interrupted = ListenForTest<Listener>(timed);
  auto job = std::async(std::launch::async, [&] {
    return Fails([&] { interrupted->Receive({}); });
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(25));
  stop = true;
  assert(job.wait_for(std::chrono::seconds(1)) == std::future_status::ready &&
         job.get());
  stall.get();
}
