// The file ends inside a sector. Only the logical bytes belong to the caller.
#include "../engine/gfx1151/fixed_read.h"

#include <sys/resource.h>
#include <cassert>
#include <cstdio>
#include <cstring>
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

int main() {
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
