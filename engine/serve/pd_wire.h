// One authenticated snapshot over two dedicated Linux TCP links. No encryption.
// Only verified metadata reaches prepare. The caller must keep the exclusive
// destination alive and unpublished until commit. Sender and base are
// immutable.
#pragma once
#include "../runtime/sha256.h"
#include "pd_usb4.h"
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <future>
#include <mutex>
#include <netinet/tcp.h>
#include <poll.h>
#include <span>
#include <stdexcept>
#include <sys/random.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace crucible::pd::wire {
using WireBytes = std::vector<std::span<char>>;
using Hash = std::array<uint8_t, 32>;
struct Snapshot {
  WireBytes rest;
  std::vector<WireBytes> blocks;
  std::vector<Hash>
      hashes; // only for immutable receiver base, one per full KV block
  std::vector<char> header;
  // Prediction, not authorization. Native callers cap this to the identical
  // trunk token prefix. The sender still proves every block and every leaf
  // of the assembled destination is hashed again on this host.
  size_t predicted_blocks = SIZE_MAX;
};
// The producer sends one snapshot inside the 35 s that its engine watchdog leaves
// after the prompt budget (pd.rs). A send past the watchdog ends the producer.
// The decoder stops its wait after 12 s without progress, so a longer payload
// limit has no use. pd.rs checks the sum of these limits.
constexpr int kConnectMs = 2000;
constexpr int kHandshakeMs = 500;
constexpr int kPayloadMs = 12000;
// A connection with no complete proof keeps its turn for this time when another
// connection waits.
constexpr int kTurnMs = 50;
struct Config {
  std::array<std::string, 2> bind, peer;
  uint16_t port;
  Hash key;
  int timeout_ms = kPayloadMs;
  const std::atomic<bool> *cancel = nullptr;
  std::shared_ptr<HostStreams> streams{};
};
struct Stats {
  uint64_t bytes = 0, wire_bytes = 0, reused_blocks = 0;
  std::array<uint64_t, 4> rail_bytes{};
  double wire_ms = 0, elapsed_ms = 0;
  std::vector<Hash> hashes;
};
using Prepare =
    std::function<Snapshot(const std::string &, const std::vector<char> &)>;
using CommitTransfer = std::function<void(const Stats &)>;
// Connections from an address that is not the peer. Closing them needs no
// handshake. At most one line in five seconds shows them to the operator.
struct Strangers {
  std::chrono::steady_clock::time_point next{};
  uint64_t closed = 0;
  void Close(int fd, const sockaddr_in &from) {
    ::close(fd);
    ++closed;
    const auto now = std::chrono::steady_clock::now();
    if (now < next)
      return;
    char ip[INET_ADDRSTRLEN] = "unknown";
    inet_ntop(AF_INET, &from.sin_addr, ip, sizeof ip);
    std::fprintf(stderr, "pd_wire closed %llu connections that are not from the peer, last from %s\n",
                 (unsigned long long)closed, ip);
    closed = 0;
    next = now + std::chrono::seconds(5);
  }
};
class Listener {
public:
  explicit Listener(const Config &);
  Listener(const Listener &) = delete;
  Listener &operator=(const Listener &) = delete;
  ~Listener();
  Stats Receive(Prepare prepare, const Snapshot *base = nullptr,
                CommitTransfer commit = {});

private:
  Config cfg_;
  std::array<int, 2> listeners_{-1, -1};
  Strangers strangers_;
};
// The receiver has no use for the snapshot, for example because the client left.
// It sends this after the digest check, so the lanes are empty on both sides.
struct CommitRefused : std::runtime_error {
  CommitRefused() : std::runtime_error("PD commit refused by the receiver") {}
};
inline Stats Send(const Config &, const std::string &, const Snapshot &);
namespace detail {
using WireClock = std::chrono::steady_clock;
using Buffer = std::vector<uint8_t>;
constexpr size_t kHeader = 4u << 20, kBlocks = 1024;
constexpr int kBacklog = 64;
constexpr uint64_t kLimit = uint64_t(16) << 30;
inline void Require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
inline double Millis(WireClock::time_point from) {
  return std::chrono::duration<double, std::milli>(WireClock::now() - from).count();
}
inline void WireValidate(const Config &c) {
  Require(c.port && c.port < 65535 && c.timeout_ms > 0 && c.key != Hash{},
          "PD invalid wire config");
}
inline sockaddr_in Address(const std::string &ip, uint16_t port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  Require(inet_pton(AF_INET, ip.c_str(), &a.sin_addr) == 1 &&
              a.sin_addr.s_addr != INADDR_ANY,
          "PD invalid IPv4");
  return a;
}
inline int Socket() {
  int s = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
  Require(s >= 0, "PD socket");
  return s;
}
inline void Bind(int s, const std::string &ip, uint16_t port) {
  auto a = Address(ip, port);
  int on = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
  Require(::bind(s, reinterpret_cast<sockaddr *>(&a), sizeof a) == 0,
          "PD bind");
}
inline Hash Mac(const Hash &key, uint8_t type,
                std::span<const uint8_t> payload) {
  Sha256 inner, outer;
  uint8_t pad[64]{};
  std::memcpy(pad, key.data(), 32);
  for (auto &b : pad)
    b ^= 0x36;
  inner.Update(pad, 64);
  inner.Update(&type, 1);
  if (!payload.empty())
    inner.Update(payload.data(), payload.size());
  for (auto &b : pad)
    b ^= 0x36 ^ 0x5c;
  outer.Update(pad, 64);
  outer.Update(inner.Digest().data(), 32);
  return outer.Digest();
}
inline void Verify(const Hash &a, const Hash &b) {
  // volatile keeps every comparison. The time must not show where a tag differs.
  volatile uint8_t diff = 0;
  for (size_t i = 0; i < 32; ++i)
    diff = uint8_t(diff | (a[i] ^ b[i]));
  Require(diff == 0, "PD authentication or payload mismatch");
}
inline void Write32(Buffer &b, uint32_t n) {
  for (int i = 24; i >= 0; i -= 8)
    b.push_back(uint8_t(n >> i));
}
inline uint32_t Read32(const uint8_t *b) {
  uint32_t n = 0;
  for (int i = 0; i < 4; ++i)
    n = (n << 8) | b[i];
  return n;
}
struct Link {
  const Config &c;
  WireClock::time_point start = WireClock::now();
  std::atomic<bool> failed{false};
  int fd[2] = {-1, -1};
  Strangers unshared;
  Strangers *strangers = &unshared; // the listener keeps one for all its transfers
  Hash secret{};
  WireClock::time_point deadline = start + std::chrono::milliseconds(c.timeout_ms);
  void Limit(int ms) {
    deadline = WireClock::now() +
               std::chrono::milliseconds(std::min(ms, c.timeout_ms));
  }
  void BeginPayload() {
    start = WireClock::now();
    deadline = start + std::chrono::milliseconds(c.timeout_ms);
  }
  explicit Link(const Config &cfg) : c(cfg) { WireValidate(c); }
  ~Link() {
    for (int s : fd)
      if (s >= 0)
        ::close(s);
  }
  void Check() const {
    Require(!failed.load() && (!c.cancel || !c.cancel->load()),
            "PD transfer cancelled");
    Require(WireClock::now() < deadline, "PD transfer timeout");
  }
  template <class F> void Wait(int s, short mask, F check) const {
    pollfd p{s, mask, 0};
    for (;;) {
      check();
      int n = poll(&p, 1, 20);
      if (n > 0)
        return;
      if (n < 0 && errno != EINTR)
        throw std::runtime_error("PD poll");
    }
  }
  void Wait(int s, short mask) const {
    Wait(s, mask, [&] { Check(); });
  }
  void Connect(int i) {
    const auto peer = Address(c.peer[i], c.port + i);
    for (;;) {
      Check();
      fd[i] = Socket();
      Bind(fd[i], c.bind[i], 0);
      if (::connect(fd[i], reinterpret_cast<const sockaddr *>(&peer),
                    sizeof peer) == 0)
        return;
      int error = errno;
      if (error == EINPROGRESS) {
        Wait(fd[i], POLLOUT);
        socklen_t n = sizeof error;
        Require(getsockopt(fd[i], SOL_SOCKET, SO_ERROR, &error, &n) == 0,
                "PD connect status");
        if (!error)
          return;
      }
      Require(error == ECONNREFUSED, "PD connect");
      ::close(fd[i]);
      fd[i] = -1;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  // Another host on the link must not end this transfer or use its time, so a
  // wrong address costs one accept and one close.
  void Accept(int i, int listener) {
    const auto peer = Address(c.peer[i], 0).sin_addr.s_addr;
    for (;;) {
      // A service supplies a cancellation source and may idle between jobs
      // indefinitely. Only a connected peer starts the handshake clock.
      if (i == 0 && c.cancel) {
        pollfd p{listener, POLLIN, 0};
        Require(!c.cancel->load(), "PD listener cancelled");
        const int count = poll(&p, 1, 200);
        if (count == 0 || (count < 0 && errno == EINTR))
          continue;
        Require(count > 0, "PD listener poll");
      } else
        Wait(listener, POLLIN);
      sockaddr_in a{};
      socklen_t n = sizeof a;
      const int s = accept4(listener, reinterpret_cast<sockaddr *>(&a), &n,
                            SOCK_CLOEXEC | SOCK_NONBLOCK);
      if (s < 0) {
        Require(errno == EAGAIN || errno == EINTR, "PD accept");
        continue;
      }
      if (a.sin_addr.s_addr == peer) {
        fd[i] = s;
        return;
      }
      strangers->Close(s, a);
    }
  }
  static bool ConnectionWaits(int listener) {
    pollfd p{listener, POLLIN, 0};
    return listener >= 0 && poll(&p, 1, 0) > 0;
  }
  void IO(int i, void *data, size_t bytes, bool tx) const {
    IO(i, data, bytes, tx, [&] { Check(); });
  }
  // waiting runs only before a wait, so bytes that already arrived always count.
  template <class F> void IO(int i, void *data, size_t bytes, bool tx, F waiting) const {
    auto p = static_cast<uint8_t *>(data);
    while (bytes) {
      Check();
      ssize_t n =
          tx ? send(fd[i], p, bytes, MSG_NOSIGNAL) : recv(fd[i], p, bytes, 0);
      if (n < 0 && errno == EINTR)
        continue;
      if (n < 0 && errno == EAGAIN) {
        Wait(fd[i], tx ? POLLOUT : POLLIN, waiting);
        continue;
      }
      Require(n > 0, "PD peer disconnected");
      p += n;
      bytes -= n;
    }
  }
  // A full backlog drops the connection of the producer, and the kernel tries
  // again only after the handshake limit. One pass closes one full backlog.
  void Empty(int i, int listener) {
    for (int n = 0; n <= kBacklog && ConnectionWaits(listener); ++n) {
      sockaddr_in a{};
      socklen_t size = sizeof a;
      const int s = accept4(listener, reinterpret_cast<sockaddr *>(&a), &size,
                            SOCK_CLOEXEC | SOCK_NONBLOCK);
      if (s < 0)
        return;
      if (a.sin_addr.s_addr == Address(c.peer[i], 0).sin_addr.s_addr)
        ::close(s);
      else
        strangers->Close(s, a);
    }
  }
  // The producer opens rail 1 only after authenticating rail 0. So a connection
  // that waits on rail 1 before the handshake is stale or from another host, and
  // cannot claim the next transfer. Only the receiver has listeners.
  void Authenticate(bool tx, std::array<int, 2> listeners = {-1, -1}) {
    Limit(kHandshakeMs);
    Empty(1, listeners[1]);
    Hash local{}, remote{};
    Require(getrandom(local.data(), 32, 0) == 32, "PD entropy");
    auto prove = [&](int i) {
      const auto turn = WireClock::now() + std::chrono::milliseconds(kTurnMs);
      const auto waiting = [&] {
        Check();
        Require(WireClock::now() < turn || !ConnectionWaits(listeners[i]), "PD connection gave no proof in its turn");
      };
      int on = 1;
      setsockopt(fd[i], IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
      IO(i, local.data(), 32, true);
      Hash nonce{};
      IO(i, nonce.data(), 32, false, waiting);
      if (i == 0) {
        remote = nonce;
        Buffer context{'P', 'D', 'W', '3'};
        if (c.streams) context = {'P', 'D', 'U', '4', 4};
        for (const auto &n : {tx ? local : remote, tx ? remote : local})
          context.insert(context.end(), n.begin(), n.end());
        secret = Mac(c.key, 0, context);
      } else
        Verify(nonce, remote);
      Hash tag = Mac(secret, 1 + 2 * i + tx, {});
      IO(i, tag.data(), 32, true);
      IO(i, tag.data(), 32, false, waiting);
      Verify(tag, Mac(secret, 1 + 2 * i + !tx, {}));
    };
    prove(0);
    if (tx) {
      if (fd[1] < 0)
        Connect(1);
      prove(1);
    } else
      for (;;) {
        Check();
        try {
          Accept(1, listeners[1]);
          prove(1);
          break;
        } catch (const std::runtime_error &) {
          if (fd[1] < 0)
            throw;
          ::close(fd[1]);
          fd[1] = -1;
          // Reject mismatched nonces, stale sockets and unfinished pairs.
          // Retry only within the original deadline, never re-arm it.
        }
      }
    Check();
    BeginPayload();
  }
  void BindStreams(bool tx, std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
    Require(!c.streams->poisoned, "USB4 requires fresh stream endpoints");
    const auto end = WireClock::now() + timeout;
    const auto check = [&] {
      Check();
      Require(WireClock::now() < end, "USB4 lane proof timeout");
    };
    const auto move_proof = [&](int i, Hash &tag, bool write) {
      try {
        c.streams->Move(i, fd[0], reinterpret_cast<char *>(tag.data()), tag.size(), write, check);
      } catch (const HostStreams::ControlLost &) {
        throw;
      } catch (const std::runtime_error &e) {
        throw std::runtime_error("USB4 lane " + std::to_string(i) + " proof: " + e.what());
      }
    };
    // Both ends write every proof before checking replies. Crossed lanes
    // cannot stall the first read waiting for an unsent proof on another lane.
    for (int i = 0; i < 4; ++i) {
      auto tag = Mac(secret, 32 + 2 * i + tx, {});
      move_proof(i, tag, true);
    }
    for (int i = 0; i < 4; ++i) {
      Hash tag{};
      move_proof(i, tag, false);
      try {
        Verify(tag, Mac(secret, 32 + 2 * i + !tx, {}));
      } catch (const std::runtime_error &) {
        throw std::runtime_error("USB4 lane " + std::to_string(i) + " proof mismatch");
      }
    }
  }
  void Put(uint8_t type, Buffer &data) {
    Buffer size;
    Write32(size, data.size());
    Hash tag = Mac(secret, type, data);
    IO(0, size.data(), 4, true);
    IO(0, tag.data(), 32, true);
    IO(0, data.data(), data.size(), true);
  }
  Buffer Get(uint8_t type, size_t max) {
    uint8_t size[4];
    IO(0, size, 4, false);
    Require(Read32(size) <= max, "PD oversized control");
    Buffer data(Read32(size));
    Hash tag{};
    IO(0, tag.data(), 32, false);
    IO(0, data.data(), data.size(), false);
    Verify(tag, Mac(secret, type, data));
    return data;
  }
};
inline uint64_t Size(const WireBytes &parts) {
  uint64_t n = 0;
  for (auto p : parts) {
    Require(p.size() <= kLimit - n, "PD range overflow");
    n += p.size();
  }
  return n;
}
// Fixed boundaries make hashes independent of how the native chunk pool splits
// a span. Hash each 1 MiB leaf in parallel, then hash the ordered leaf digests
// per logical block.
struct WireLayout {
  struct Leaf {
    WireBytes parts;
    Hash hash{};
  };
  std::vector<Leaf> leaves;
  std::vector<size_t> bounds{0};
  std::vector<uint64_t> sizes;
  uint64_t total = 0;
  void Add(const WireBytes &parts) {
    const uint64_t size = Size(parts);
    Require(size && size <= kLimit - total, "PD bad block size");
    sizes.push_back(size);
    total += size;
    size_t left = 0;
    for (auto p : parts)
      while (!p.empty()) {
        if (!left) {
          leaves.emplace_back();
          left = 1 << 20;
        }
        size_t n = std::min(left, p.size());
        leaves.back().parts.push_back(p.first(n));
        left -= n;
        p = p.subspan(n);
      }
    bounds.push_back(leaves.size());
  }
  explicit WireLayout(const Snapshot &s) {
    Require(s.blocks.size() <= kBlocks, "PD too many blocks");
    Add(s.rest);
    for (auto &b : s.blocks)
      Add(b);
  }
  void HashLeaf(size_t i) {
    Sha256 sha;
    for (auto p : leaves[i].parts)
      sha.Update(reinterpret_cast<const uint8_t *>(p.data()), p.size());
    leaves[i].hash = sha.Digest();
  }
  std::vector<Hash> Digests(Link &link) {
    std::atomic<size_t> next{0};
    auto work = [&] {
      for (;;) {
        size_t i = next.fetch_add(1, std::memory_order_relaxed);
        if (i >= leaves.size() || link.failed)
          return;
        if ((link.c.cancel && *link.c.cancel) ||
            Millis(link.start) >= link.c.timeout_ms)
          return;
        HashLeaf(i);
      }
    };
    {
      std::vector<std::jthread> team;
      for (size_t i = 1; i < std::min<size_t>(8, leaves.size()); ++i)
        team.emplace_back(work);
      work();
    }
    link.Check();
    return Roots();
  }
  std::vector<Hash> Roots() const {
    std::vector<Hash> result;
    for (size_t i = 0; i < sizes.size(); ++i) {
      Sha256 sha;
      for (size_t j = bounds[i]; j < bounds[i + 1]; ++j)
        sha.Update(leaves[j].hash.data(), 32);
      result.push_back(sha.Digest());
    }
    return result;
  }
};
inline void WireCopy(Link &link, const WireBytes &src, const WireBytes &dst) {
  size_t i = 0, pos = 0;
  for (auto out : dst)
    while (!out.empty()) {
      link.Check();
      while (pos == src.at(i).size()) {
        ++i;
        pos = 0;
      }
      auto in = src[i].subspan(pos);
      const size_t n = std::min(in.size(), out.size());
      std::memcpy(out.data(), in.data(), n);
      out = out.subspan(n);
      pos += n;
    }
}

// Each complete leaf belongs to one rail or the verifier pool. Workers
// pick up only completed leaves, so hashing overlaps receive without reading
// an in-flight range. Preallocate one queue slot per leaf; no busy waiting.
class Verifier {
  WireLayout &layout_;
  Link &link_;
  struct Task {
    size_t leaf;
    WireBytes source;
  };
  std::exception_ptr error_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::vector<Task> ids_;
  size_t next_ = 0, ready_ = 0;
  bool closed_ = false;
  std::vector<std::jthread> team_;
  void Work() {
    for (;;) {
      std::unique_lock lock(mutex_);
      wake_.wait(lock, [&] { return closed_ || next_ < ready_; });
      if (next_ == ready_)
        return;
      const Task &task = ids_[next_++];
      lock.unlock();
      try {
        link_.Check();
        if (!task.source.empty())
          WireCopy(link_, task.source, layout_.leaves[task.leaf].parts);
        layout_.HashLeaf(task.leaf);
      } catch (...) {
        lock.lock();
        if (!error_)
          error_ = std::current_exception();
        link_.failed = true;
        return;
      }
    }
  }
  void Join(bool discard) {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
      if (discard)
        next_ = ready_;
    }
    wake_.notify_all();
    team_.clear();
  }

public:
  Verifier(WireLayout &layout, Link &link)
      : layout_(layout), link_(link), ids_(layout.leaves.size()) {}
  void Start() {
    try {
      const auto count = std::min<size_t>(6, ids_.size());
      team_.reserve(count);
      for (size_t i = 0; i < count; ++i)
        team_.emplace_back([this] { Work(); });
    } catch (...) {
      Join(true);
      throw;
    }
  }
  void Push(size_t leaf, WireBytes source = {}) {
    {
      std::lock_guard lock(mutex_);
      ids_.at(ready_) = Task{leaf, std::move(source)};
      ++ready_;
    }
    wake_.notify_one();
  }
  // Match by logical offsets rather than chunk number. A previous snapshot can
  // straddle different pinned chunks after a prompt extension. Each worker
  // copies and hashes its own destination leaf while the bytes are still
  // cache-hot.
  void Reuse(size_t block, const WireBytes &base) {
    size_t src = 0, offset = 0;
    for (size_t i = layout_.bounds[block]; i < layout_.bounds[block + 1]; ++i) {
      size_t remaining = Size(layout_.leaves[i].parts);
      WireBytes spans;
      while (remaining) {
        while (offset == base.at(src).size()) {
          ++src;
          offset = 0;
        }
        const auto n = std::min(remaining, base[src].size() - offset);
        spans.emplace_back(base[src].subspan(offset, n));
        offset += n;
        remaining -= n;
      }
      Push(i, std::move(spans));
    }
  }
  // If a predicted copy was wrong, finish all writers before network
  // receive can overwrite it. Only replaced leaves need new hashes.
  void Restart(size_t remaining) {
    Join(false);
    if (error_)
      std::rethrow_exception(error_);
    ids_.resize(remaining);
    next_ = ready_ = 0;
    closed_ = false;
    Start();
  }
  std::vector<Hash> Finish() {
    Require(ready_ == ids_.size(), "PD incomplete snapshot");
    Join(false);
    if (error_)
      std::rethrow_exception(error_);
    return layout_.Roots();
  }
  ~Verifier() { Join(true); }
};
// Frame 7 ends a transfer. An older producer reads the refusal as an unknown
// value and fences, which is safe.
constexpr uint8_t kCommitRefused = 0, kCommitAccepted = 1;
// The receiver calls this after every digest passed.
inline void Commit(Link &link, HostStreams::Lease &lease, Stats &stats,
                   const CommitTransfer &commit) {
  // The lanes are empty from here on, whatever the callback or the link does.
  lease.state = LaneLease::Drained;
  link.Check();
  stats.elapsed_ms = Millis(link.start);
  try {
    if (commit)
      commit(stats);
  } catch (...) {
    try {
      Buffer refusal{kCommitRefused};
      link.Put(7, refusal);
    } catch (const std::exception &error) {
      // The producer cannot tell this from a broken transfer, so it fences.
      std::fprintf(stderr, "pd_commit refusal not sent: %s\n", error.what());
    }
    throw;
  }
  Buffer ack{kCommitAccepted};
  link.Put(7, ack);
  lease.state = LaneLease::Committed;
}
// The producer knows that its lanes are empty only from an authenticated frame 7.
inline void AwaitCommit(Link &link, HostStreams::Lease &lease) {
  const auto verdict = link.Get(7, 1);
  if (verdict == Buffer{kCommitRefused}) {
    lease.state = LaneLease::Drained;
    throw CommitRefused();
  }
  Require(verdict == Buffer{kCommitAccepted}, "PD commit rejected");
  lease.state = LaneLease::Committed;
}
inline bool NegotiateGeometry(Link &link, const WireLayout &layout,
                              const Snapshot &s, bool tx, const Snapshot *base,
                              std::vector<Hash> &prior) {
  Buffer geometry;
  for (auto n : layout.sizes) {
    Write32(geometry, n >> 32);
    Write32(geometry, n);
  }
  // Geometry and base availability are authenticated before transfer.
  if (tx) {
    link.Put(5, geometry);
    auto response = link.Get(6, 1);
    Require(response.size() == 1, "PD missing base flag");
    Require(response[0] <= 1, "PD invalid base flag");
    return response[0] != 0;
  }
  Require(link.Get(5, geometry.size()) == geometry,
          "PD incompatible block geometry");
  bool delta = false;
  if (base && !base->blocks.empty() && !s.blocks.empty()) {
    prior = base->hashes;
    if (prior.empty()) {
      auto full = WireLayout(*base).Digests(link);
      prior.assign(full.begin() + 1, full.end());
    }
    delta = true;
  }
  Buffer response{uint8_t(delta)};
  link.Put(6, response);
  return delta;
}
inline void MoveRange(Link &link, const WireLayout &layout, Verifier &verifier,
                      const Snapshot *base, HostStreams *streams, int lanes,
                      bool tx, const Buffer &skip, size_t predicted,
                      size_t begin, size_t end, Stats &stats) {
  std::array<std::vector<size_t>, 4> rail;
  for (size_t i = begin; i < end; ++i) {
    if (i && skip[i - 1]) {
      Require(skip[i - 1] == 1, "PD invalid delta flag");
      if (!tx && i > predicted)
        verifier.Reuse(i, base->blocks[i - 1]);
      ++stats.reused_blocks;
      continue;
    }
    for (size_t j = layout.bounds[i]; j < layout.bounds[i + 1]; ++j) {
      auto first = stats.rail_bytes.begin();
      auto k = std::min_element(first, first + lanes) - first;
      rail[k].push_back(j);
      stats.rail_bytes[k] += Size(layout.leaves[j].parts);
    }
  }
  auto start = WireClock::now();
  std::exception_ptr errors[4]{};
  std::atomic<int> first_error{-1};
  auto work = [&](int k) {
    try {
      for (auto j : rail[k]) {
        for (auto p : layout.leaves[j].parts) {
          if (streams)
            streams->Move(k, link.fd[0], p.data(), p.size(), tx, [&] { link.Check(); });
          else
            link.IO(k, p.data(), p.size(), tx);
        }
        if (!tx)
          verifier.Push(j);
      }
    } catch (...) {
      errors[k] = std::current_exception();
      int none = -1;
      first_error.compare_exchange_strong(none, k);
      link.failed = true;
    }
  };
  {
    std::array<std::jthread, 3> others;
    try {
      for (int i = 1; i < lanes; ++i)
        others[i - 1] = std::jthread(work, i);
    } catch (...) {
      link.failed = true;
      throw;
    }
    work(0);
    for (int i = 1; i < lanes; ++i)
      others[i - 1].join();
    stats.wire_ms += Millis(start);
  }
  if (const int k = first_error.load(); k >= 0) {
    try {
      std::rethrow_exception(errors[k]);
    } catch (const HostStreams::ControlLost &) {
      throw;
    } catch (const std::exception &e) {
      if (!streams) throw;
      throw std::runtime_error("USB4 lane " + std::to_string(k) + ": " + e.what());
    }
  }
}
inline Stats Transfer(Link &link, const Snapshot &s, bool tx,
                      const Snapshot *base, Stats stats, CommitTransfer commit) {
  WireLayout layout(s);
  Verifier verifier(layout, link);
  std::future<std::vector<Hash>> sender;
  if (tx)
    sender =
        std::async(std::launch::async, [&] { return layout.Digests(link); });
  else
    verifier.Start();
  std::vector<Hash> prior;
  const bool delta = NegotiateGeometry(link, layout, s, tx, base, prior);
  // Admit the destination and confirm geometry before touching any lane.
  auto *streams = link.c.streams.get();
  HostStreams::Lease lease(streams);
  if (streams) link.BindStreams(tx);
  const int lanes = streams ? 4 : 2;
  stats.bytes += layout.total;
  Buffer skip(s.blocks.size(), 0);
  // Use spare verifier cycles during the mandatory recurrent-state transfer.
  // The engine provides an immutable same-tenant base, never the live slot.
  size_t predicted = 0;
  if (!tx && delta) {
    const auto count = std::min({base->predicted_blocks, skip.size(),
                                 prior.size(), base->blocks.size()});
    while (predicted < count &&
           Size(base->blocks[predicted]) == layout.sizes[predicted + 1]) {
      verifier.Reuse(predicted + 1, base->blocks[predicted]);
      ++predicted;
    }
  }
  // First send all compulsory bytes, including all KV on a cold miss.
  // SHA and payload transfer run concurrently on both hosts.
  MoveRange(link, layout, verifier, base, streams, lanes, tx, skip, predicted,
            0, delta ? 1 : layout.sizes.size(), stats);
  Buffer hashes;
  if (tx) {
    auto digests = sender.get();
    for (auto &h : digests)
      hashes.insert(hashes.end(), h.begin(), h.end());
    stats.hashes.assign(digests.begin() + 1, digests.end());
    link.Put(9, hashes);
  } else {
    hashes = link.Get(9, 32 * layout.sizes.size());
    Require(hashes.size() == 32 * layout.sizes.size(), "PD incomplete hashes");
  }
  if (delta) {
    // A second move follows frame 10, so the lanes are in use again.
    lease.state = LaneLease::Partial;
    if (tx) {
      skip = link.Get(10, s.blocks.size());
      Require(skip.size() == s.blocks.size(), "PD wrong delta count");
    } else {
      for (size_t i = 0;
           i < std::min({skip.size(), prior.size(), base->blocks.size()}); ++i)
        skip[i] = Size(base->blocks[i]) == layout.sizes[i + 1] &&
                  std::equal(prior[i].begin(), prior[i].end(),
                             hashes.begin() + 32 * (i + 1));
      if (std::find(skip.begin(), skip.begin() + predicted, 0) != skip.begin() + predicted) {
        size_t remaining = 0;
        for (size_t i = 0; i < skip.size(); ++i)
          if (i >= predicted || !skip[i])
            remaining += layout.bounds[i + 2] - layout.bounds[i + 1];
        verifier.Restart(remaining);
      }
      link.Put(10, skip);
    }
    MoveRange(link, layout, verifier, base, streams, lanes, tx, skip, predicted,
              1, layout.sizes.size(), stats);
  }
  for (auto bytes : stats.rail_bytes) stats.wire_bytes += bytes;
  if (tx) {
    AwaitCommit(link, lease);
  } else {
    auto digests = verifier.Finish();
    for (size_t i = 0; i < digests.size(); ++i)
      Require(std::equal(digests[i].begin(), digests[i].end(),
                         hashes.begin() + 32 * i),
              "PD payload checksum failure");
    stats.hashes.assign(digests.begin() + 1, digests.end());
    Commit(link, lease, stats, commit);
  }
  stats.elapsed_ms = Millis(link.start);
  if (streams)
    std::fprintf(stderr, "pd_usb4 tx=%d lanes=%llu,%llu,%llu,%llu\n", int(tx),
                 (unsigned long long)stats.rail_bytes[0], (unsigned long long)stats.rail_bytes[1],
                 (unsigned long long)stats.rail_bytes[2], (unsigned long long)stats.rail_bytes[3]);
  return stats;
}
} // namespace detail

inline Listener::Listener(const Config &c) : cfg_(c) {
  detail::WireValidate(c);
  try {
    for (int i = 0; i < 2; ++i) {
      listeners_[i] = detail::Socket();
      detail::Bind(listeners_[i], c.bind[i], c.port + i);
      detail::Require(listen(listeners_[i], detail::kBacklog) == 0, "PD listen");
    }
  } catch (...) {
    for (int fd : listeners_)
      if (fd >= 0)
        ::close(fd);
    throw;
  }
}
inline Listener::~Listener() {
  for (int fd : listeners_)
    if (fd >= 0)
      ::close(fd);
}
inline Stats Listener::Receive(Prepare prepare, const Snapshot *base,
                               CommitTransfer commit) {
  detail::Link link(cfg_);
  link.strangers = &strangers_;
  link.Accept(0, listeners_[0]);
  link.Authenticate(false, listeners_);
  auto meta = link.Get(8, detail::kHeader + 260);
  detail::Require(meta.size() >= 4, "PD short metadata");
  size_t len = detail::Read32(meta.data());
  detail::Require(len && len <= 256 && len + 4 <= meta.size() &&
                      meta.size() - len - 4 <= detail::kHeader,
                  "PD malformed metadata");
  std::string id(meta.begin() + 4, meta.begin() + 4 + len);
  std::vector<char> header(meta.begin() + 4 + len, meta.end());
  auto dst = prepare(id, header);
  Stats stats;
  stats.bytes = stats.wire_bytes = header.size();
  return detail::Transfer(link, dst, false, base, stats, commit);
}
inline Stats Send(const Config &c, const std::string &id, const Snapshot &src) {
  detail::Require(!id.empty() && id.size() <= 256 &&
                      src.header.size() <= detail::kHeader,
                  "PD invalid metadata size");
  detail::Link link(c);
  link.Limit(kConnectMs);
  link.Connect(0);
  link.Authenticate(true);
  detail::Buffer meta;
  detail::Write32(meta, id.size());
  meta.insert(meta.end(), id.begin(), id.end());
  meta.insert(meta.end(), src.header.begin(), src.header.end());
  link.Put(8, meta);
  Stats stats;
  stats.bytes = stats.wire_bytes = src.header.size();
  return detail::Transfer(link, src, true, nullptr, stats, {});
}
} // namespace crucible::pd::wire
