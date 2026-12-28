#include "../engine/model/flashnext/ple_host.h"
#include <dirent.h>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The number of threads that may still start; below 0 there is no limit. The pool test makes a later worker fail.
static std::atomic<int> thread_budget{-1};
extern "C" int pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) noexcept {
  using Create = int (*)(pthread_t*, const pthread_attr_t*, void* (*)(void*), void*);
  static const Create next = reinterpret_cast<Create>(dlsym(RTLD_NEXT, "pthread_create"));
  if (thread_budget >= 0 && thread_budget-- == 0) {
    thread_budget = 0;
    return EAGAIN;
  }
  return next(thread, attr, start, arg);
}

// Always on, also with NDEBUG: several checks have side effects.
#define CHECK(x)                                                        \
  do {                                                                  \
    if (!(x)) {                                                         \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

namespace {
// TMPDIR first (the test machine /tmp is a small shared tmpfs that is often full), then /tmp.
std::string TempDir() {
  const char* dir = std::getenv("TMPDIR");
  return dir && *dir ? dir : "/tmp";
}

std::string WriteFile(const std::vector<uint8_t>& bytes) {
  std::string path = TempDir() + "/ple_host_testXXXXXX";
  const int fd = mkstemp(path.data());
  if (fd < 0 || write(fd, bytes.data(), bytes.size()) != (ssize_t)bytes.size()) {
    std::perror("ple_host_test setup");
    std::exit(1);
  }
  close(fd);
  return path;
}

bool Throws(const std::function<void()>& f) {
  try { f(); } catch (const std::exception&) { return true; }
  return false;
}

// True when fn ends in a child process. A std::terminate, a lost wakeup or an open that blocks fails the check.
bool Ends(const std::function<void()>& fn) {
  std::fflush(nullptr);
  const pid_t pid = fork();
  CHECK(pid >= 0);
  if (pid == 0) {
    alarm(60);
    fn();
    _exit(0);
  }
  int status = 0;
  CHECK(waitpid(pid, &status, 0) == pid);
  return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

int OpenFds() {
  int count = 0;
  DIR* dir = opendir("/proc/self/fd");
  CHECK(dir);
  while (readdir(dir)) ++count;
  closedir(dir);
  return count;
}

// A job that throws, on the caller or on a worker: every part ends first, then the caller gets one error.
void PoolReturnsTheErrorOfAJob() {
  crucible::GatherPool pool(7);
  for (int bad = 0; bad < 8; ++bad) {
    std::atomic<int> ended{0};
    std::string error;
    try {
      pool.Run([&](int part) {
        if (part == bad) throw std::runtime_error("part " + std::to_string(part));
        ++ended;
      });
    } catch (const std::runtime_error& e) {
      error = e.what();
    }
    CHECK(error == "part " + std::to_string(bad) && ended == 7);
  }
  std::atomic<int> parts{0};
  pool.Run([&](int) { ++parts; });  // the error does not stay in the pool
  CHECK(parts == 8);
}

// Callers of one pool take turns: each one gets every part once.
void PoolRunsOneCallerAtATime() {
  crucible::GatherPool pool(7);
  std::vector<std::thread> callers;
  for (int c = 0; c < 4; ++c)
    callers.emplace_back([&pool] {
      for (int i = 0; i < 400; ++i) {
        std::vector<std::atomic<int>> seen(8);
        pool.Run([&](int part) { ++seen[size_t(part)]; });
        for (const auto& count : seen) CHECK(count == 1);
      }
    });
  for (auto& caller : callers) caller.join();
}

// A worker that cannot start stops the workers before it, and the caller gets the error.
void PoolStopsWhenAWorkerCannotStart() {
  for (const int budget : {0, 1, 5}) {
    thread_budget = budget;
    CHECK(Throws([] { crucible::GatherPool pool(7); }));
    thread_budget = -1;
  }
}

// The split of a gather over its parts: the exact n * k / parts, also where that product has no size_t value.
void PartsCoverTheRows() {
  using Table = crucible::PleHostTable;
  for (const size_t n : {size_t(0), size_t(1), size_t(15), size_t(160), size_t(4099)})
    for (const int parts : {1, 3, 16})
      for (int k = 0; k <= parts; ++k) CHECK(Table::PartBegin(n, k, parts) == n * size_t(k) / size_t(parts));
  constexpr size_t kTop = std::numeric_limits<size_t>::max();
  CHECK(Table::PartBegin(kTop, 0, 16) == 0 && Table::PartBegin(kTop, 16, 16) == kTop);
  for (int k = 0; k < 16; ++k) CHECK(Table::PartBegin(kTop, k + 1, 16) - Table::PartBegin(kTop, k, 16) >= kTop / 16);
}

// The first large gathers of two threads share the start of the pool.
void ConcurrentGathersShareOnePool(const std::string& path, size_t row, uint64_t header, int64_t rows,
                                   const std::vector<uint8_t>& file) {
  for (int round = 0; round < 20; ++round) {
    crucible::PleHostTable table(path, row, {{0, rows, header}});
    auto gather = [&](int64_t first) {
      std::vector<int64_t> ids(4096);
      for (size_t i = 0; i < ids.size(); ++i) ids[i] = (first + int64_t(i) * 37) % rows;
      std::vector<uint8_t> out(ids.size() * row);
      table.Gather(ids.data(), ids.size(), out.data());
      for (size_t i = 0; i < ids.size(); ++i)
        CHECK(!std::memcmp(out.data() + i * row, file.data() + header + size_t(ids[i]) * row, row));
    };
    std::thread other([&] { gather(5); });
    gather(1000);
    other.join();
  }
}

// The table takes over open files: it reads them after another file takes the path, and it closes them in every case.
void TableTakesOpenFiles(const std::string& path, size_t row, uint64_t header, const std::vector<uint8_t>& file) {
  using crucible::PleHostTable;
  using crucible::PleOwnedFd;
  static_assert(!std::is_copy_constructible_v<PleOwnedFd> && std::is_nothrow_move_constructible_v<PleOwnedFd>);
  const std::string copy = WriteFile(file);
  const int before = OpenFds();
  auto open_files = [](const std::string& name) {
    std::vector<PleOwnedFd> files;
    files.push_back(PleOwnedFd(open(name.c_str(), O_RDONLY | O_CLOEXEC), name));
    return files;
  };
  {
    std::vector<PleOwnedFd> files = open_files(copy);
    const std::string other = WriteFile(std::vector<uint8_t>(file.size(), 0));
    CHECK(rename(other.c_str(), copy.c_str()) == 0);
    PleHostTable table(std::move(files), row, {{0, 100, header}});
    const int64_t r = 99;
    std::vector<uint8_t> out(row);
    table.Gather(&r, 1, out.data());
    CHECK(!std::memcmp(out.data(), file.data() + header + 99 * row, row));
  }
  CHECK(Throws([&] { PleHostTable(open_files(path), row, {{0, 100, uint64_t(file.size())}}); }));
  CHECK(Throws([&] { PleHostTable(open_files(TempDir()), row, {{0, 100, header}}); }));  // a folder
  CHECK(Throws([&] { PleHostTable(open_files("/nonexistent/ple"), row, {{0, 100, header}}); }));
  CHECK(OpenFds() == before);
  unlink(copy.c_str());
}

void FifoDoesNotBlockTheOpen() {
  const std::string fifo = WriteFile({});
  unlink(fifo.c_str());
  CHECK(mkfifo(fifo.c_str(), 0600) == 0);
  const bool ends = Ends([&] { CHECK(Throws([&] { crucible::PleHostTable(fifo, 8, {{0, 1, 0}}); })); });
  unlink(fifo.c_str());
  CHECK(ends);
}
}  // namespace

int main() {
  using namespace crucible;
  constexpr size_t kRow = 102;
  constexpr uint64_t kHeader = 26736;  // not page aligned, like the 3.05 file
  constexpr int64_t kRows = 200000;    // spans many pages and both segment layouts
  std::vector<uint8_t> file(kHeader + kRows * kRow + 333);
  std::mt19937_64 rng(7);
  for (auto& b : file) b = uint8_t(rng());
  const std::string path = WriteFile(file);
  auto expect = [&](int64_t r) { return file.data() + kHeader + r * kRow; };

  CHECK(Ends(PoolReturnsTheErrorOfAJob));
  CHECK(Ends(PoolRunsOneCallerAtATime));
  CHECK(Ends(PoolStopsWhenAWorkerCannotStart));
  CHECK(Ends([&] { ConcurrentGathersShareOnePool(path, kRow, kHeader, kRows, file); }));
  PartsCoverTheRows();
  TableTakesOpenFiles(path, kRow, kHeader, file);
  FifoDoesNotBlockTheOpen();

  // Contiguous shards merge into one segment; a gap keeps two.
  {
    PleHostTable t(path, kRow, {{0, 120000, kHeader}, {120000, kRows - 120000, kHeader + 120000 * kRow}});
    CHECK(t.Rows() == kRows && t.Segments() == 1);
  }
  const uint64_t gap = kHeader + 1000 * kRow;  // segment 1 starts 1000 rows into the payload
  PleHostTable split(path, kRow, {{0, 1000, kHeader}, {1000, 5000, gap + 4000 * kRow}});
  CHECK(split.Segments() == 2 && split.Rows() == 6000);
  {
    std::vector<int64_t> rows = {0, 999, 1000, 5999};
    std::vector<uint8_t> out(rows.size() * kRow);
    split.Gather(rows.data(), rows.size(), out.data());
    CHECK(!std::memcmp(out.data(), expect(0), kRow));
    CHECK(!std::memcmp(out.data() + kRow, expect(999), kRow));
    CHECK(!std::memcmp(out.data() + 2 * kRow, expect(5000), kRow));
    CHECK(!std::memcmp(out.data() + 3 * kRow, expect(9999), kRow));
  }

  // Decode-sized and prefill-sized gathers (the pool path) are byte-identical.
  PleHostTable t(path, kRow, {{0, kRows, kHeader}});
  for (size_t n : {size_t(16), size_t(128), size_t(4096 * 16)}) {
    std::vector<int64_t> rows(n);
    for (auto& r : rows) r = int64_t(rng() % kRows);
    rows[0] = 0;
    rows[n - 1] = kRows - 1;
    std::vector<uint8_t> out(n * kRow, 0);
    for (int pass = 0; pass < 2; ++pass) {  // first touch, then resident pages
      t.Gather(rows.data(), n, out.data());
      for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
    }
  }

  // The background gather gives the same bytes, and the next Start reuses the thread.
  for (int pass = 0; pass < 3; ++pass) {
    const size_t n = pass == 1 ? 16 : 4096 * 16;
    std::vector<int64_t> rows(n);
    for (auto& r : rows) r = int64_t(rng() % kRows);
    std::vector<uint8_t> out(n * kRow, 0);
    t.Start(rows.data(), n, out.data());
    CHECK(Throws([&] { t.Start(rows.data(), n, out.data()); }));  // one gather at a time
    t.Wait();
    t.Wait();  // no gather: no-op
    for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
  }
  {
    const int64_t bad = kRows;
    uint8_t row[kRow];
    t.Start(&bad, 1, row);
    CHECK(Throws([&] { t.Wait(); }));  // the error reaches the waiter
    t.Wait();
  }

  // Drain waits without throwing, so an owner's destructor can free the rows
  // and the destination of a started gather (ASan and TSan check the frees).
  {
    CHECK(!t.Drain());  // no gather: no-op
    const size_t n = 4096 * 16;
    auto rows = std::make_unique<int64_t[]>(n);
    for (size_t i = 0; i < n; ++i) rows[i] = int64_t(rng() % kRows);
    auto out = std::make_unique<uint8_t[]>(n * kRow);
    t.Start(rows.get(), n, out.get());
    CHECK(!t.Drain());
    for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.get() + i * kRow, expect(rows[i]), kRow));
    out.reset();
    rows.reset();
    const int64_t bad = kRows;
    uint8_t row[kRow];
    t.Start(&bad, 1, row);
    CHECK(t.Drain() != nullptr);  // the error is returned, not thrown
    CHECK(!t.Drain());
    t.Wait();
  }
  {
    // The guard drains a started gather before the rows and destination go.
    auto shared = std::make_shared<PleHostTable>(path, kRow, std::vector<PleSegment>{{0, kRows, kHeader}});
    const size_t n = 4096 * 16;
    auto rows = std::make_unique<int64_t[]>(n);
    for (size_t i = 0; i < n; ++i) rows[i] = int64_t(rng() % kRows);
    auto out = std::make_unique<uint8_t[]>(n * kRow);
    {
      PleDrainGuard guard(&shared);
      shared->Start(rows.get(), n, out.get());
    }
    for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.get() + i * kRow, expect(rows[i]), kRow));
    out.reset();
    rows.reset();
    shared->Wait();  // drained: no-op
    std::shared_ptr<PleHostTable> none;
    { PleDrainGuard idle(&none); }  // no table: no-op
  }

  // Hints (including invalid rows) never change the gathered bytes, and a
  // gather started while hints are queued still completes.
  {
    std::vector<int64_t> later(3000);
    for (auto& r : later) r = int64_t(rng() % kRows);
    later.push_back(-5);
    later.push_back(kRows + 7);
    t.Hint(later);
    std::vector<int64_t> rows(later.begin(), later.begin() + 2000);
    std::vector<uint8_t> out(rows.size() * kRow, 0);
    t.Start(rows.data(), rows.size(), out.data());
    t.Wait();
    for (size_t i = 0; i < rows.size(); ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
    t.Hint({});
  }

  // Bad geometry and out-of-range rows fail closed.
  std::vector<uint8_t> one(kRow);
  for (int64_t bad : {int64_t(-1), kRows})
    CHECK(Throws([&] { t.Gather(&bad, 1, one.data()); }));
  CHECK(Throws([&] { PleHostTable(path, kRow, {{0, kRows + 10, kHeader}}); }));  // past end of file
  CHECK(Throws([&] { PleHostTable(path, kRow, {{0, 10, kHeader}, {11, 10, kHeader}}); }));  // row gap
  CHECK(Throws([&] { PleHostTable(path, kRow, {{0, 10, kHeader}, {9, 10, kHeader}}); }));   // row overlap
  CHECK(Throws([&] { PleHostTable(path, kRow, {{1, 10, kHeader}}); }));                     // no row 0
  CHECK(Throws([&] { PleHostTable(path, kRow, {{0, 10, kHeader, 1}}); }));                  // no such file
  CHECK(Throws([&] { PleHostTable(path, 0, {{0, 10, kHeader}}); }));
  CHECK(Throws([&] { PleHostTable("/nonexistent/ple", kRow, {{0, 10, 0}}); }));
  unlink(path.c_str());
  std::puts("ple_host_test: ok");
  return 0;
}
