// CRUCIBLE_PLE_FETCH (ple_host.h): the batched read of the PLE rows of a new prompt. The bytes must be those of the
// plain gather, the reads must be hinted before the copy (no synchronous major fault per page), and the reads in
// flight must stay under the stated bound. With inflight=N the bound is N, for a gather and for the background hints,
// and a gather stops the hints. The fault checks need a file system that can drop clean pages (not tmpfs):
// the file goes to $PLE_TEST_DIR or /var/tmp, and the checks say SKIP when the pages stay.
#include "../engine/model/flashnext/ple_host.h"

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CHECK(x)                                                                    \
  do {                                                                              \
    if (!(x)) {                                                                     \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x);    \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

namespace {
long MajorFaults() {
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  return ru.ru_majflt;
}

// How many pages of the file are in the page cache.
size_t ResidentPages(const std::string& path) {
  const int fd = open(path.c_str(), O_RDONLY);
  struct stat sb{};
  fstat(fd, &sb);
  void* p = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
  const size_t pages = (sb.st_size + 4095) / 4096;
  std::vector<unsigned char> v(pages);
  mincore(p, sb.st_size, v.data());
  munmap(p, sb.st_size);
  close(fd);
  size_t n = 0;
  for (auto c : v) n += c & 1;
  return n;
}
}  // namespace

int main() {
  using namespace crucible;
  constexpr size_t kRow = 122;  // the 4.05 pack: (10 * 6 + 1) * 2 bytes
  constexpr uint64_t kHeader = 6328;
  constexpr int64_t kRows = 400000;  // 48.8 MB: 11,900 pages, so 500 random rows hit 500 pages
  std::vector<uint8_t> file(kHeader + kRows * kRow);
  std::mt19937_64 rng(11);
  for (auto& b : file) b = uint8_t(rng());
  const char* dir = std::getenv("PLE_TEST_DIR");
  std::string path = std::string(dir ? dir : "/var/tmp") + "/ple_fetch_testXXXXXX";
  {
    const int fd = mkstemp(path.data());
    CHECK(fd >= 0);
    CHECK(write(fd, file.data(), file.size()) == (ssize_t)file.size());
    fsync(fd);
    close(fd);
  }
  auto expect = [&](int64_t r) { return file.data() + kHeader + r * kRow; };
  auto make_rows = [&](size_t n) {
    std::vector<int64_t> rows(n);
    for (auto& r : rows) r = int64_t(rng() % kRows);
    if (n > 3) {  // edges, a repeat, and a row that crosses a page edge
      rows[0] = 0;
      rows[1] = kRows - 1;
      rows[2] = rows[3];
      for (int64_t r = 100; r < 200; ++r)
        if ((kHeader + r * kRow) / 4096 != (kHeader + r * kRow + kRow - 1) / 4096) { rows[n - 1] = r; break; }
    }
    return rows;
  };

  // 1. Same bytes in every mode, at decode, short-prompt, pool and block-edge sizes.
  for (int mode : {0, 1, 2}) {
    PleHostTable t(path, kRow, {{0, 150000, kHeader}, {150000, kRows - 150000, kHeader + 150000 * kRow}});
    t.SetFetch(mode);
    CHECK(t.Fetch() == mode);
    const size_t block = PleHostTable::kFetchBlock;
    for (size_t n : {size_t(1), size_t(16), size_t(63), size_t(64), size_t(65), block, 2 * block, 2 * block + 1,
                     size_t(159), size_t(160), size_t(500), size_t(1023), size_t(1024), size_t(5000), size_t(40000)}) {
      const auto rows = make_rows(n);
      std::vector<uint8_t> out(n * kRow, 0xEE);
      for (int pass = 0; pass < 2; ++pass) {  // cold, then resident
        t.Gather(rows.data(), n, out.data());
        for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
      }
    }
    // The background gather and the hint path give the same bytes too.
    const auto rows = make_rows(800);
    std::vector<uint8_t> out(rows.size() * kRow, 0);
    t.Hint(rows);
    t.Start(rows.data(), rows.size(), out.data());
    t.Wait();
    for (size_t i = 0; i < rows.size(); ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
    t.Hint({});
    // Bad rows still fail closed.
    int64_t bad[2] = {kRows - 1, kRows};
    uint8_t two[2 * kRow];
    bool threw = false;
    try { t.Gather(bad, 2, two); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw);
  }

  // 2. The reads in flight (rows hinted and not yet copied) stay under kFetchAhead blocks per part.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    for (int mode : {1, 2}) {
      t.SetFetch(mode);
      t.stats().max_ahead_rows = 0;
      const auto rows = make_rows(40000);
      std::vector<uint8_t> out(rows.size() * kRow);
      t.Gather(rows.data(), rows.size(), out.data());
      CHECK(t.stats().max_ahead_rows.load() > 0);
      CHECK(t.stats().max_ahead_rows.load() <= PleHostTable::kFetchAhead * PleHostTable::kFetchBlock);
      // Pages in flight in the whole gather: at most parts x rows x 2 pages (a row can cross a page edge).
      CHECK(PleHostTable::kParts * PleHostTable::kFetchAhead * PleHostTable::kFetchBlock * 2 <= 4096);
    }
  }

  // 3. A stale gather (every page "seen", then evicted) faults once per page; the fetch modes do not.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    const auto rows = make_rows(500);  // one new short prompt of 31 tokens
    std::vector<uint8_t> out(rows.size() * kRow);
    t.SetFetch(0);
    t.Gather(rows.data(), rows.size(), out.data());  // sets the seen bits
    t.EvictForTest();
    if (ResidentPages(path) > 100) {
      std::puts("ple_fetch_test: SKIP fault checks (this file system keeps the pages)");
    } else {
      const long f0 = MajorFaults();
      t.Gather(rows.data(), rows.size(), out.data());  // seen, evicted: no hint, one fault per page
      const long legacy = MajorFaults() - f0;
      CHECK(legacy >= 400);
      for (int mode : {1, 2}) {
        t.SetFetch(mode);
        t.EvictForTest();
        CHECK(ResidentPages(path) <= 100);
        const long f1 = MajorFaults();
        t.Gather(rows.data(), rows.size(), out.data());
        const long fetch = MajorFaults() - f1;
        std::printf("ple_fetch_test: mode %d major faults %ld (plain gather of stale pages: %ld)\n", mode, fetch, legacy);
        CHECK(fetch * 10 <= legacy);
        for (size_t i = 0; i < rows.size(); ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
      }
    }
  }

  // 4. The mode is a per-table choice that can change between gathers.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    CHECK(t.Fetch() == 0);
    bool threw = false;
    try { t.SetFetch(3); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    try { t.SetFetch(-1); threw = false; } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    CHECK(t.Fetch() == 0);
  }

  // 5. The switch text: MODE or MODE,inflight=N. Anything else stops the start.
  {
    const auto is = [](const char* text, int mode, int inflight) {
      const PleFetchConfig c = ParsePleFetch(text);
      return c.mode == mode && c.inflight == inflight;
    };
    CHECK(is(nullptr, 0, 0) && is("0", 0, 0) && is("1", 1, 0) && is("2", 2, 0));
    CHECK(is("1,inflight=64", 1, 64) && is("2,inflight=1", 2, 1) && is("1,inflight=2048", 1, 2048));
    for (const char* bad : {"", "3", "-1", "x", "1,", "1,64", "1,inflight", "1,inflight=", "1,inflight=0", "1,inflight=-4",
                            "1,inflight=2049", "1,inflight=64,", "1,inflight=64x", "1, inflight=64", "inflight=64",
                            "0,inflight=64", ",inflight=64", "1,inflight=99999999999"}) {
      bool threw = false;
      try { ParsePleFetch(bad); } catch (const std::invalid_argument&) { threw = true; }
      if (!threw) std::fprintf(stderr, "accepted: '%s'\n", bad);
      CHECK(threw);
    }
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    bool threw = false;
    try { t.SetFetch(0, 64); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw && t.Fetch() == 0 && t.Inflight() == 0);
    t.SetFetch(ParsePleFetch("2,inflight=64"));
    CHECK(t.Fetch() == 2 && t.Inflight() == 64);
    t.SetFetch(1);
    CHECK(t.Fetch() == 1 && t.Inflight() == 0);
  }

  // 6. inflight=N: the same bytes, and at most N rows in flight in a whole gather. Without it the bound is 2,048.
  {
    PleHostTable t(path, kRow, {{0, 150000, kHeader}, {150000, kRows - 150000, kHeader + 150000 * kRow}});
    for (int mode : {1, 2})
      for (int limit : {0, 1, 2, 3, 15, 16, 17, 40, 64, 200, 2048}) {
        t.SetFetch(mode, limit);
        t.stats().gather_peak = 0;
        for (size_t n : {size_t(1), size_t(16), size_t(160), size_t(500), size_t(1024), size_t(5000)}) {
          const auto rows = make_rows(n);
          std::vector<uint8_t> out(n * kRow, 0xEE);
          if (limit == 3 || limit == 64) t.EvictForTest();  // cold; the other limits run on resident pages
          t.Gather(rows.data(), n, out.data());
          for (size_t i = 0; i < n; ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
        }
        const uint64_t peak = t.stats().gather_peak.load();
        CHECK(peak <= uint64_t(limit ? limit : 2048));
        // The limit is used: 16 parts take 64 as 16 x 4, and no limit reaches 16 x 128.
        if (limit == 64) CHECK(peak == 64);
        if (limit == 0) CHECK(peak == 2048);
      }
  }

  const auto wait_for = [](auto&& done) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!done() && std::chrono::steady_clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return bool(done());
  };

  // 7. The background hints with a limit: at most N rows sent and not yet waited for, every valid row is sent, and none
  // while the pause of a gather is on.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    t.SetFetch(1, 64);
    t.EvictForTest();
    auto rows = make_rows(5000);
    rows[10] = -1;
    rows[20] = kRows;  // invalid rows are skipped
    auto& stats = t.stats();
    {
      PleHostTable::HintPause pause(t);
      t.Hint(rows);
      CHECK(wait_for([&] { return stats.hint_waits.load() == 1; }));
      // A gather that ends inside another pause does not start the hints.
      const auto now = make_rows(5000);
      std::vector<uint8_t> out(now.size() * kRow);
      for (int i = 0; i < 20; ++i) t.Gather(now.data(), now.size(), out.data());
      CHECK(stats.hint_rows.load() == 0);
    }
    CHECK(wait_for([&] { return stats.hint_rows.load() == rows.size() - 2; }));
    CHECK(stats.hint_peak.load() == 64);
  }

  // 8. A real gather stops the hints: the hint thread meets it, waits, and then sends the rest. The bytes are right.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    t.SetFetch(2, 64);
    auto& stats = t.stats();
    const auto later = make_rows(200000), rows = make_rows(40000);
    std::vector<uint8_t> out(rows.size() * kRow);
    t.Hint(later);
    uint64_t queued = later.size();
    CHECK(wait_for([&] {
      if (stats.hint_rows.load() == queued) {  // the hints ended before a gather met them
        t.Hint(later);
        queued += later.size();
      }
      std::fill(out.begin(), out.end(), 0);
      t.Start(rows.data(), rows.size(), out.data());
      t.Wait();
      for (size_t i = 0; i < rows.size(); ++i) CHECK(!std::memcmp(out.data() + i * kRow, expect(rows[i]), kRow));
      return stats.hint_waits.load() > 0;
    }));
    CHECK(wait_for([&] { return stats.hint_rows.load() == queued; }));
    CHECK(stats.hint_peak.load() <= 64 && stats.gather_peak.load() <= 64);
  }
  // 9. The peak of a one-row batch counts earlier rows that still need a completion fence.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    auto& stats = t.stats();
    size_t sent = 0;
    uint64_t total = 0;
    std::mt19937 limits(19);
    auto batch = [&](int limit, size_t n) {
      t.SetFetch(1, limit);
      stats.hint_peak = 0;
      t.Hint(make_rows(n));
      total += n;
      // fresh_pages advances after the final peak update, including in unlimited mode.
      CHECK(wait_for([&] { return stats.fresh_pages == total; }));
      sent = std::min(sent + n, size_t(limit));
      if (stats.hint_peak != sent)
        std::fprintf(stderr, "limit=%d expected=%zu actual=%llu\n", limit, sent,
                     static_cast<unsigned long long>(stats.hint_peak.load()));
      return stats.hint_peak == sent;
    };
    CHECK(batch(8, 8));
    const bool retained = batch(8, 1);
    const bool lowered = batch(3, 1);
    CHECK(retained && lowered);
    CHECK(batch(0, 1));
    CHECK(batch(4, 1));
    for (int i = 0; i < 64; ++i) CHECK(batch(int(limits() % 9), 1));
  }

  // 10. An unlimited batch discards the old queue. A later limit must not fault those evicted rows.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    t.SetFetch(1, 64);
    auto& stats = t.stats();
    long faults = -1;
    auto hint = [&](std::vector<int64_t> rows) {
      const uint64_t pages = stats.fresh_pages.load() + rows.size();
      t.Hint(std::move(rows));
      CHECK(wait_for([&] { return stats.fresh_pages == pages; }));
    };
    // A read still in flight can keep a page resident.
    for (int i = 0; i < 5 && (faults < 0 || faults >= 16); ++i) {
      hint(make_rows(1000));
      t.SetFetch(1);
      hint({0});
      t.SetFetch(1, 64);
      const auto evicted = [&] {
        t.EvictForTest();
        return ResidentPages(path) <= 100;
      };
      if (!evicted()) std::this_thread::yield();  // a read in flight keeps its page
      if (!evicted()) continue;
      const long f0 = MajorFaults();
      hint(make_rows(64));
      faults = MajorFaults() - f0;
    }
    if (faults < 0) std::puts("ple_fetch_test: SKIP stale hint check (this file system keeps the pages)");
    else CHECK(faults < 16);
  }

  // Destroying a table with hints queued and a limit ends its threads.
  {
    PleHostTable t(path, kRow, {{0, kRows, kHeader}});
    t.SetFetch(1, 4);
    t.Hint(make_rows(200000));
  }
  unlink(path.c_str());
  std::puts("ple_fetch_test: ok");
  return 0;
}
