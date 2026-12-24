// Gates for the conformance replay. pd_usb4.h and pd_wire.h call read, write, poll, send, recv and accept4 with no
// namespace, so these wrappers in crucible::pd::wire come first in the name lookup (as in tests/pd_usb4_test.cpp:7-17).
// Each wrapper calls the real system call. A gate stops a thread before one step of the model, and the replay opens
// one gate at a time. Include this file before any engine header.
#pragma once
#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <netinet/in.h>
#include <new>
#include <poll.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

namespace gate {
// Where a side waits. bindW and bindR have one value for each lane group of the model.
enum At : int { kRun, kIdle, kLookup, kCredit, kReady, kBindW0, kBindW1, kBindR0, kBindR1, kMove, kHash, kCommit, kAck, kGeo, kAwait };
enum class Inject { None, Fault, PeerEnd };

// One direction of the first control link: 64 bytes of authentication, then frames of size, tag and payload.
struct Stream {
  size_t auth = 64, seen = 0, total = 0;
  uint8_t size[4]{};
  int frame = 0;
  bool Start() const { return !auth && !seen; }
  void Take(const uint8_t* data, size_t n) {
    for (size_t i = 0; i < n;) {
      if (auth) { const size_t k = std::min(auth, n - i); auth -= k; i += k; continue; }
      if (seen < 4) { size[seen++] = data[i++]; if (seen == 4) total = 36 + (size_t(size[0]) << 24 | size[1] << 16 | size[2] << 8 | size[3]); continue; }
      const size_t k = std::min(total - seen, n - i);
      seen += k; i += k;
      if (seen == total) { seen = 0; ++frame; }
    }
  }
};
struct Side {
  int at = kRun, permit = kRun;
  Inject inject = Inject::None;
  bool alone = false;      // the model says: the other host closed this link, or the network lost it
  bool cut = false;        // the network lost it
  Stream in, out;
  long long may_read[4]{}, may_write[4]{}, did_read[4]{}, did_write[4]{};
  void NewLanes() { for (int i = 0; i < 4; ++i) may_read[i] = may_write[i] = did_read[i] = did_write[i] = 0; }
};
inline std::mutex mutex;
inline Side receiver, producer;
inline int lane_fd[2][4];              // [0] producer, [1] receiver
inline int port = 0;                   // the first data port of the receiver
inline bool open_all = true;           // no gates: set-up and tear-down
inline bool ending = false;            // tear-down: every blocked call fails
inline bool damage = false;            // the next payload read of the receiver gets one wrong byte
inline bool refusal = false;           // the model refuses this commit: frame 7 passes with no gate
inline bool credit_armed = false, commit_armed = false;
inline std::atomic<bool>* receiver_leased = nullptr;   // HostStreams::busy of the receiver
inline std::atomic<pthread_t> loop{};  // the thread of Receiver::Loop
inline std::atomic<long long> frozen_ns{0};     // the time of the wire threads, 0 is the real time
inline std::atomic<bool> producer_late{false};  // the deadline of the producer passed
inline thread_local bool wire_thread = false, producer_thread = false;
constexpr long long kHour = 3600LL * 1000000000LL;

inline void Nap() { timespec t{0, 100000}; ::syscall(SYS_nanosleep, &t, nullptr); }
// The caller holds mutex.
inline bool Pass(Side& s, int label) {
  if (open_all) return true;
  if (s.permit == label) { s.permit = kRun; return true; }
  s.at = label;
  return false;
}
// Blocks in place: for the allocation, the callback and the clock.
inline bool Hold(int label) {
  for (;;) {
    {
      std::lock_guard lock(mutex);
      if (ending || Pass(receiver, label)) return true;
      if (receiver.inject == Inject::Fault && label == kCommit) { receiver.inject = Inject::None; receiver.at = kRun; return false; }
    }
    Nap();
  }
}
inline bool Lane(int fd, Side*& side, int& lane) {
  for (int s = 0; s < 2; ++s)
    for (int i = 0; i < 4; ++i)
      if (lane_fd[s][i] == fd && fd > 0) { side = s ? &receiver : &producer; lane = i; return true; }
  return false;
}
// The first control link of a side, or null. The receiver has the known local port.
inline Side* Control(int fd) {
  sockaddr_in a{};
  socklen_t n = sizeof a;
  if (getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n) || a.sin_family != AF_INET) return nullptr;
  if (ntohs(a.sin_port) == port) return &receiver;
  if (ntohs(a.sin_port) == port + 1) return nullptr;
  n = sizeof a;
  if (getpeername(fd, reinterpret_cast<sockaddr*>(&a), &n)) return producer_thread ? &producer : nullptr;
  return ntohs(a.sin_port) == port ? &producer : nullptr;
}
inline bool Listening(int fd) {
  int on = 0;
  socklen_t n = sizeof on;
  return getsockopt(fd, SOL_SOCKET, SO_ACCEPTCONN, &on, &n) == 0 && on;
}
inline int ReadLabel(const Side& s) {
  if (!s.in.Start()) return kRun;
  if (&s == &receiver) return s.in.frame == 0 ? kLookup : s.in.frame == 2 ? kHash : kRun;
  return s.in.frame == 0 ? kGeo : s.in.frame == 1 ? kAwait : kRun;
}
inline int LaneLabel(int lane, bool tx, long long done) {
  if (done >= 32) return kMove;
  return tx ? (lane ? kBindW1 : kBindW0) : (lane ? kBindR1 : kBindR0);
}
inline ssize_t Error(int code) { errno = code; return -1; }

inline ssize_t LaneIo(int fd, void* data, size_t n, bool tx) {
  Side* side = nullptr;
  int lane = 0;
  wire_thread = true;
  std::lock_guard lock(mutex);
  if (!Lane(fd, side, lane) || open_all) return tx ? ::write(fd, data, n) : ::read(fd, data, n);
  if (ending) return Error(EIO);
  auto& done = tx ? side->did_write[lane] : side->did_read[lane];
  const long long may = tx ? side->may_write[lane] : side->may_read[lane];
  if (may <= done) {
    if (side->inject == Inject::Fault) { side->inject = Inject::None; side->at = kRun; return Error(EIO); }
    side->at = LaneLabel(lane, tx, done);
    return Error(EAGAIN);
  }
  const size_t want = std::min<size_t>(n, size_t(may - done));
  const ssize_t got = tx ? ::write(fd, data, want) : ::read(fd, data, want);
  if (got > 0) {
    if (!tx && damage && side == &receiver && done >= 32) { static_cast<char*>(data)[0] ^= 1; damage = false; }
    done += got;
  }
  return got;
}
}  // namespace gate

namespace crucible::pd::wire {
inline ssize_t read(int fd, void* data, size_t n) { return gate::LaneIo(fd, data, n, false); }
inline ssize_t write(int fd, const void* data, size_t n) { return gate::LaneIo(fd, const_cast<void*>(data), n, true); }
inline ssize_t recv(int fd, void* data, size_t n, int flags) {
  using namespace gate;
  gate::wire_thread = true;
  Side* side = Control(fd);
  std::lock_guard lock(gate::mutex);
  if (ending) return Error(ECONNRESET);
  if (!side || open_all) return ::recv(fd, data, n, flags);
  if (const int label = ReadLabel(*side); label != kRun && !Pass(*side, label)) {
    if (side->inject == Inject::None) return Error(EAGAIN);
    const bool peer = side->inject == Inject::PeerEnd;
    side->inject = Inject::None;
    side->at = kRun;
    if (!peer) return Error(ETIMEDOUT);
    if (side->cut) return Error(ECONNRESET);
    const ssize_t got = ::recv(fd, data, n, flags);
    if (got > 0) { std::puts("MISMATCH a frame waits, but the model has none"); std::fflush(stdout); std::_Exit(1); }
    return got;
  }
  if (side->in.auth) n = std::min(n, side->in.auth);
  const ssize_t got = ::recv(fd, data, n, flags);
  if (got > 0) {
    side->in.Take(static_cast<const uint8_t*>(data), size_t(got));
    if (side == &gate::receiver && side->in.Start()) { credit_armed = side->in.frame == 1; commit_armed = side->in.frame == 3; }
  } else if (got < 0 && errno == EAGAIN && ReadLabel(*side) != kRun) {
    side->permit = ReadLabel(*side);   // the frame is still on its way
  }
  return got;
}
// The parameter types of send and poll fit the calls better than the system prototypes, which the lookup also finds.
inline ssize_t send(int fd, const uint8_t* data, size_t n, int flags) {
  using namespace gate;
  gate::wire_thread = true;
  Side* side = Control(fd);
  std::lock_guard lock(gate::mutex);
  if (ending) return Error(ECONNRESET);
  if (!side || open_all) return ::send(fd, data, n, flags);
  if (side == &gate::receiver && side->out.Start() && side->inject != Inject::Fault && side->out.frame == 1 && !gate::refusal && !Pass(*side, kAck))
    return Error(EAGAIN);
  if (side->inject == Inject::Fault && side->out.auth == 0) { side->inject = Inject::None; side->at = kRun; return Error(ECONNRESET); }
  if (side->out.auth) n = std::min(n, side->out.auth);
  // The other host left. The kernel can accept the bytes, and nobody reads them (platform_probe.py, P1).
  const ssize_t got = side->alone && !side->out.auth ? ssize_t(n) : ::send(fd, data, n, flags);
  if (got > 0) side->out.Take(data, size_t(got));
  return got;
}
inline int GateAccept4(int fd, sockaddr* a, socklen_t* n, int flags) {
  const int got = ::accept4(fd, a, n, flags);
  std::lock_guard lock(gate::mutex);
  if (got >= 0 && !gate::open_all) {
    sockaddr_in local{};
    socklen_t size = sizeof local;
    if (!getsockname(got, reinterpret_cast<sockaddr*>(&local), &size) && ntohs(local.sin_port) == gate::port)
      gate::receiver.in = gate::receiver.out = gate::Stream{};
  }
  return got;
}
inline int poll(pollfd* fds, int count, int timeout) {
  using namespace gate;
  gate::wire_thread = true;
  {
    std::unique_lock lock(gate::mutex);
    if (count == 2) {                                     // HostStreams::Move: the control link and one lane
      Side* side = nullptr;
      int lane = 0;
      if (!Lane(fds[1].fd, side, lane) || open_all) { lock.unlock(); return ::poll(fds, count, timeout); }
      if (ending) { fds[0].revents = POLLHUP; return 1; }
      if (side->inject == Inject::PeerEnd) {
        if (side->cut) fds[0].revents = POLLERR | POLLHUP;
        else if (::poll(fds, 1, 0) <= 0) { lock.unlock(); Nap(); return 0; }
        side->at = kRun;
        return 1;
      }
      lock.unlock();
      Nap();
      return 0;
    }
    if (Listening(fds[0].fd)) {
      sockaddr_in a{};
      socklen_t n = sizeof a;
      getsockname(fds[0].fd, reinterpret_cast<sockaddr*>(&a), &n);
      if (ntohs(a.sin_port) == port + 1) { lock.unlock(); return ::poll(fds, count, std::min(timeout, 5)); }
      loop = pthread_self();
      if (ending) { lock.unlock(); Nap(); return 0; }
      if (open_all) { lock.unlock(); return ::poll(fds, count, std::min(timeout, 5)); }
      credit_armed = commit_armed = false;
      if (gate::receiver.permit != kIdle) { gate::receiver.at = kIdle; lock.unlock(); Nap(); return 0; }
      const int got = ::poll(fds, count, 0);
      if (got > 0) gate::receiver.permit = kRun;
      else { lock.unlock(); Nap(); }
      return got;
    }
    Side* side = Control(fds[0].fd);
    if (ending) return 1;
    if (side && !open_all && (fds[0].events & POLLIN)) {
      const int label = ReadLabel(*side);
      if (label != kRun) {
        if (side->inject != Inject::None || side->permit == label) return 1;
        side->at = label;
        lock.unlock();
        Nap();
        return 0;
      }
    }
    if (side && !open_all && (fds[0].events & POLLOUT) && side == &gate::receiver && side->out.Start() && side->out.frame == 1) {
      if (side->inject != Inject::None || side->permit == kAck) return 1;
      side->at = kAck;
      lock.unlock();
      Nap();
      return 0;
    }
  }
  return ::poll(fds, count, std::min(timeout, 5));
}
}  // namespace crucible::pd::wire

#define accept4 GateAccept4
#include "../../../engine/serve/pd_wire.h"
#undef accept4

// steady_clock::now of the wire threads: a frozen time, so that no deadline passes by accident. The Check in Commit
// (pd_wire.h:574) is the first use of the clock on the loop thread after frame 9: that call is the commit gate.
extern "C" int clock_gettime(clockid_t id, timespec* out) noexcept {
  const auto real = int(::syscall(SYS_clock_gettime, id, out));
  if (real || id != CLOCK_MONOTONIC || !gate::wire_thread) return real;
  long long now = gate::frozen_ns;
  if (!now) return 0;
  if (gate::producer_thread && gate::producer_late) now += gate::kHour;
  bool stop = false;
  {
    std::lock_guard lock(gate::mutex);
    if (gate::commit_armed && !gate::open_all && pthread_equal(gate::loop, pthread_self())) {
      stop = gate::receiver_leased && *gate::receiver_leased;   // after a failed digest check the lease is gone
      gate::commit_armed = false;
    }
  }
  if (stop && !gate::Hold(gate::kCommit)) now += gate::kHour;
  if (stop) now = std::max(now, gate::frozen_ns.load());
  out->tv_sec = now / 1000000000LL;
  out->tv_nsec = now % 1000000000LL;
  return 0;
}
// The logits buffer is the only allocation between the two locked sections of Prepare (pd_native.h:314-315).
inline size_t gate_logits_bytes = 0;
[[gnu::noinline]] void* operator new(size_t n) {
  if (n == gate_logits_bytes && n) {
    bool stop = false;
    {
      std::lock_guard lock(gate::mutex);
      if (gate::credit_armed && !gate::open_all && pthread_equal(gate::loop, pthread_self())) { stop = true; gate::credit_armed = false; }
    }
    if (stop) gate::Hold(gate::kCredit);
  }
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, size_t) noexcept { std::free(p); }
