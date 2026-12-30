// The file ends inside a sector. Only the logical bytes belong to the caller.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <span>
#include <sys/wait.h>

// Supply a disconnected ring fd and synthetic CQ state without a kernel fault.
#define private public
#include "../engine/gfx1151/fixed_read.h"
#undef private
#include "support/memlock.h"
#include "../bench/uma_probe_io.h"

#include <sys/resource.h>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace crucible::uma;

static void CheckReads(int fd, int direct) {
  constexpr size_t page = 4096;
  LockedArena arena;
  assert(!arena.Allocate(0));
  assert(!arena.Allocate(SIZE_MAX));
  if (!arena.Allocate(kHugePage + 1)) {
    std::puts("fixed_read: the lock budget is below the test allocation");
    return;
  }
  assert(arena.Size() == 2 * kHugePage);
  assert(reinterpret_cast<uintptr_t>(arena.Data()) % kHugePage == 0);
  FixedReadRing ring;
  if (!ring.Register(arena.Data(), arena.Size(), kHugePage)) {
    std::puts("fixed_read: kernel denied fixed memory");
    return;
  }
  // Split one read across two registered regions. A second read ends at EOF.
  const ReadRange pair[] = {{0, kHugePage - page, page * 3}, {page * 8, 0, 71}};
  assert(ring.Read(direct, pair) == 0);
  std::vector<uint8_t> expected(page * 9);
  const auto size = ::pread(fd, expected.data(), expected.size(), 0);
  assert(size == page * 8 + 71);
  for (const auto& r : pair) {
    assert(!std::memcmp(expected.data() + r.offset, arena.Data() + r.dest, r.bytes));
  }
  // A bad range in the next batch must not change any destination.
  std::array<ReadRange, FixedReadRing::kDepth + 1> oversized{};
  for (size_t i = 0; i < oversized.size(); ++i) oversized[i] = {0, i * page, page};
  oversized.back().offset = 1;
  std::memset(arena.Data(), 0xcd, page * oversized.size());
  assert(ring.Read(direct, oversized) == EINVAL);
  assert(std::all_of(arena.Data(), arena.Data() + page * oversized.size(), [](uint8_t v) { return v == 0xcd; }));
  const ReadRange bad[] = {{0, 0, page}, {page * 8, page, 72}};
  assert(ring.Read(direct, bad) == ENODATA);
  assert(ring.Read(direct, pair) == 0);  // All earlier completions retired.
  for (const auto& r : {ReadRange{1, 0, page}, ReadRange{0, 1, page}, ReadRange{0, 0, SIZE_MAX},
                        ReadRange{0, arena.Size(), 1}, ReadRange{UINT64_MAX - page + 1, 0, page}}) {
    assert(ring.Read(direct, {&r, 1}) == EINVAL);
  }
  FixedWindow window;
  assert(window.Init(2 * page));
  std::mt19937 gen(20);
  for (int i = 0; i < 128; ++i) {
    const size_t start = gen() % size;
    const size_t len = 1 + gen() % (size - start);
    std::vector<uint8_t> got(len + 2, 0xad);
    assert(window.Copy(direct, start, got.data() + 1, len));
    assert(got.front() == 0xad && got.back() == 0xad);
    assert(!std::memcmp(expected.data() + start, got.data() + 1, len));
  }
  assert(!window.Copy(direct, size - 1, expected.data(), 2));
  std::puts("fixed_read: registered O_DIRECT batch, tail and 128 random ranges passed");
}

static void TerminalWait() {
  // A timeout kills only the child if the old poll loop spins.
  const auto child = ::fork();
  assert(child >= 0);
  if (!child) {
    ::alarm(2);
    alignas(64) std::array<uint8_t, 4096> page{};
    FixedReadRing ring;
    ring.fd_ = 1000000000;
    ring.map_ = page.data();
    ring.params_.cq_off.tail = 4;
    const int status = ring.Drain(1);
    if (status != EBADF || !ring.LostCompletions()) ::_exit(1);
    int pipefd[2];
    if (::pipe(pipefd)) ::_exit(2);
    ::close(pipefd[1]);
    ring.fd_ = pipefd[0];
    if (ring.Wait(1) != EIO) ::_exit(3);
    ::close(pipefd[0]);
    ring.Word(4).store(2);
    ::_exit(ring.Drain(1) == EIO ? 0 : 1);
  }
  int status = 0;
  assert(::waitpid(child, &status, 0) == child);
  assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void ShortCompletion() {
  // A short completion need not end at a sector boundary. The next read
  // must preserve the prefix and make progress or report a true EOF.
  FixedReadRing::Request r{{kBlock, kBlock, 3 * kBlock}, 0};
  assert(r.Advance(kBlock + 72) == 0);
  assert(r.range.dest == 2 * kBlock && r.range.offset == 2 * kBlock);
  assert(r.range.bytes == 2 * kBlock && r.prefix == 72);
  assert(r.Advance(72) == ENODATA);
  assert(r.Advance(kBlock) == 0 && r.range.bytes == kBlock && r.prefix == 0);
  assert(r.Advance(kBlock) == 0 && !r.range.bytes);
}

static void CheckReset() {
  LockedArena arena;
  if (arena.Allocate(4096, kBlock)) {
    arena.Reset();
    assert(!arena.mapping_ && !arena.Data() && arena.Size() == 0);
  }
}

static void CheckProbeTransfers() {
  size_t calls = 0;
  const auto partial = [&](size_t pos, size_t left) -> ssize_t {
    ++calls;
    if (calls == 2) {
      errno = EINTR;
      return -1;
    }
    assert(pos + left == 9);
    return std::min<size_t>(4, left);
  };
  assert(uma_probe::Transfer(9, partial) == 0 && calls == 4);
  assert(uma_probe::Transfer(1, [](size_t, size_t) { return 0; }) == EIO);
  assert(uma_probe::Transfer(1, [](size_t, size_t) { errno = ENOSPC; return -1; }) == ENOSPC);
}

int main() {
  CheckProbeTransfers();
  ShortCompletion();
  TerminalWait();
  CheckReset();
  std::FILE* file = std::tmpfile();
  assert(file);
  const int fd = ::fileno(file);
  std::mt19937 gen(45);
  std::vector<uint8_t> source(8 * 4096 + 71);
  for (auto& x : source) x = static_cast<uint8_t>(gen());
  assert(::write(fd, source.data(), source.size()) == ssize_t(source.size()));
  const int direct = OpenDirect(fd);
  if (direct >= 0) {
    assert((::fcntl(direct, F_GETFL) & O_DIRECT) && !(::fcntl(fd, F_GETFL) & O_DIRECT));
    CheckReads(fd, direct);
    assert(::close(direct) == 0);
  }
  assert(::fclose(file) == 0);
  // A directory is readable, but cannot back direct record reads.
  const int directory = ::open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  assert(directory >= 0 && OpenDirect(directory) < 0);
  assert(::close(directory) == 0);
  static_assert(BypassesMemlock(0, 0) && BypassesMemlock(1000, 1u << 14));
  static_assert(!BypassesMemlock(1000, 1u << 13));
  if (CanBypassMemlock()) return 0;
  const rlimit none{};
  assert(::setrlimit(RLIMIT_MEMLOCK, &none) == 0);
  alignas(kBlock) uint8_t unregistered[kBlock]{};
  FixedReadRing denied_ring;
  assert(!denied_ring.Register(unregistered, kBlock));
  assert(!denied_ring.Ready());
  FixedWindow denied;
  assert(!denied.Init(8192));
  assert(!denied.Copy(-1, 0, source.data(), 1));
}
