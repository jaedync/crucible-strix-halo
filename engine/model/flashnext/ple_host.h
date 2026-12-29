// PLE n-gram rows gathered on the CPU from the mmapped checkpoint instead of a
// device-resident copy (CRUCIBLE_PLE_HOST=1). The table is 32.6 GB (3.05),
// 39.0 GB (4.05) or 102.4 GB (the BF16 rows of CRUCIBLE_PLE_BF16, 320 B each),
// and each token reads only 16 rows, so the page cache holds the rows in use
// and the rest stays on disk. The rows are plain copies of the file bytes,
// which are the same bytes the resident path uploads. Nothing here depends on
// the row size: a row can cross a page edge, and the hints cover both pages.
// The file must stay unchanged while the engine runs: a truncated file makes a
// later row read fail with SIGBUS, and a rewritten file changes the rows.
//
// CRUCIBLE_PLE_FETCH (SetFetch, default 0): the batched read of a new prompt's rows
// A plain gather hints a page only the first time it
// sees it; a page that was hinted once and later evicted is then read by a
// synchronous fault, one at a time (62 us on the test machine NVMe, 110 us on the test machine), which is
// the 45 ms that a new 30 token prompt waits. Mode 1 hints every page of the gather
// (a hint on a resident page costs 0.4 us) in blocks, so the reads of the next block
// are in flight while the rows of this block are copied. Mode 2 also splits a gather
// of 160 rows or more over the 16 gather parts, so the reads and the copies run in
// parallel even when a hint does not queue a read. The copied bytes are the same.
//
// CRUCIBLE_PLE_FETCH=MODE,inflight=N (mode 1 or 2, N in 1..2048, default off): at most N reads in flight, for a drive
// that gets slower with a deep queue. One read is the hint of one row (1 or 2 adjacent pages). A gather shares N over
// its parts. The hint thread waits for the read N rows back before it sends the next one, and it sends none while a
// gather runs. At most N earlier hints can still finish during the gather. An empty queue does not mean that those
// reads finished. The next limited batch still counts them, even if it must fault a page back in after a long idle.
// The best N depends on the drive (bench/ple_cold_probe.cpp measures it: f1:N).
#pragma once
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace crucible {

struct PleSegment {
  int64_t first_row, rows;
  uint64_t file_offset;
  int file_idx = 0;
};

// The value of CRUCIBLE_PLE_FETCH: "MODE" or "MODE,inflight=N". inflight 0 is no limit.
struct PleFetchConfig {
  static constexpr int kMaxInflight = 2048;
  int mode = 0, inflight = 0;
  bool Valid() const {
    return mode >= 0 && mode <= 2 && inflight >= 0 && inflight <= kMaxInflight && (inflight == 0 || mode > 0);
  }
};
// text: the switch text, or nullptr when it is unset.
inline PleFetchConfig ParsePleFetch(const char* text) {
  PleFetchConfig out;
  if (!text) return out;
  const auto number = [](const std::string& s) {
    const bool digits = !s.empty() && s.size() <= 4 && s.find_first_not_of("0123456789") == std::string::npos;
    return digits ? std::atoi(s.c_str()) : -1;
  };
  const std::string value = text, key = "inflight=";
  const size_t comma = value.find(',');
  out.mode = number(value.substr(0, comma));
  if (comma != std::string::npos) {
    const std::string option = value.substr(comma + 1);
    out.inflight = option.starts_with(key) ? number(option.substr(key.size())) : -1;
    if (out.inflight == 0) out.inflight = -1;  // leave the option out for no limit
  }
  if (!out.Valid())
    throw std::invalid_argument("CRUCIBLE_PLE_FETCH needs 0, 1 or 2, or 1,inflight=N or 2,inflight=N with N within 1.." +
                                std::to_string(PleFetchConfig::kMaxInflight));
  return out;
}

// Persistent workers: thread creation would cost more than a hot gather.
class GatherPool {
 public:
  explicit GatherPool(int workers) {
    threads_.reserve(size_t(std::max(workers, 0)));
    try {
      for (int w = 0; w < workers; ++w) {
        threads_.emplace_back([this, w] { Loop(w + 1); });
        pthread_setname_np(threads_.back().native_handle(), "ple-gather");
      }
    } catch (...) {
      Stop();  // a thread that is still joinable in its destructor ends the process
      throw;
    }
  }
  ~GatherPool() { Stop(); }
  GatherPool(const GatherPool&) = delete;
  GatherPool& operator=(const GatherPool&) = delete;
  int Parts() const { return int(threads_.size()) + 1; }

  // Runs job(part) for every part, part 0 on the caller, and returns when all end. Callers take turns. When parts
  // throw, the caller gets the first error after the last part has ended, so no part still uses the job.
  void Run(const std::function<void(int)>& job) {
    std::lock_guard<std::mutex> turn(run_mu_);
    {
      std::lock_guard<std::mutex> lock(mu_);
      job_ = &job;
      pending_ = int(threads_.size());
      ++generation_;
    }
    wake_.notify_all();
    RunPart(job, 0);
    std::exception_ptr error;
    {
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [&] { return pending_ == 0; });
      job_ = nullptr;
      error = std::exchange(error_, nullptr);
    }
    if (error) std::rethrow_exception(error);
  }

 private:
  void Stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
  }

  void RunPart(const std::function<void(int)>& job, int part) noexcept {
    try {
      job(part);
    } catch (...) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!error_) error_ = std::current_exception();
    }
  }

  void Loop(int part) {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int)>* job;
      {
        std::unique_lock<std::mutex> lock(mu_);
        wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        job = job_;
      }
      RunPart(*job, part);
      std::lock_guard<std::mutex> lock(mu_);
      if (--pending_ == 0) done_.notify_one();
    }
  }
  std::vector<std::thread> threads_;
  std::mutex run_mu_;  // one Run at a time
  std::mutex mu_;      // the fields below
  std::condition_variable wake_, done_;
  const std::function<void(int)>* job_ = nullptr;
  std::exception_ptr error_;
  uint64_t generation_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

// An open table file that belongs to its holder, and the path for messages. fd -1 holds none.
class PleOwnedFd {
 public:
  // Takes fd in every case: an error in the copy of the path closes it.
  PleOwnedFd(int fd, const std::string& path) try : fd_(fd), path_(path) {
  } catch (...) {
    if (fd >= 0) close(fd);
  }
  ~PleOwnedFd() { if (fd_ >= 0) close(fd_); }
  PleOwnedFd(PleOwnedFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)), path_(std::move(other.path_)) {}
  PleOwnedFd& operator=(PleOwnedFd&& other) noexcept {
    std::swap(fd_, other.fd_);
    std::swap(path_, other.path_);
    return *this;
  }
  int Get() const { return fd_; }
  const std::string& Path() const { return path_; }

 private:
  int fd_;
  std::string path_;
};

class PleHostTable {
 public:
  // Measured on the test host (bench/ple_gather_bench.cpp): 16 parts gather a cold
  // 4096-row chunk in about 20 ms and a page-cache-hot one in about 0.3 ms.
  static constexpr int kParts = 16;
  static constexpr size_t kPoolRows = 1024;
  static constexpr size_t kPage = 4096;
  // Fetch modes: a part hints kFetchAhead blocks of kFetchBlock rows before it copies the first, then one block per
  // copied block. At most kParts x kFetchAhead x kFetchBlock = 2,048 rows (up to 2 pages each, for a row on a page
  // edge) are in flight at any time; an inflight limit lowers it. A plain gather has every page of its slice in flight.
  // Mode 2 splits gathers of kFetchParMin rows (10 tokens) or more; decode and verify gathers (up to 8 tokens) stay on
  // one thread.
#ifdef PLE_FETCH_BLOCK_FOR_BENCH  // bench/ple_cold_probe.cpp sweeps the block size at build time
  static constexpr size_t kFetchBlock = PLE_FETCH_BLOCK_FOR_BENCH;
#else
  static constexpr size_t kFetchBlock = 64;
#endif
  static constexpr size_t kFetchAhead = 2;
  static constexpr size_t kFetchParMin = 160;

  PleHostTable(const std::string& path, size_t row_bytes, std::vector<PleSegment> segments)
      : PleHostTable(std::vector<std::string>{path}, row_bytes, std::move(segments)) {}

  PleHostTable(const std::vector<std::string>& paths, size_t row_bytes, std::vector<PleSegment> segments)
      : PleHostTable(OpenAll(paths), row_bytes, std::move(segments)) {}

  // The rows come from these open files; no path is opened again, so a file that replaces one of them later is not read.
  PleHostTable(std::vector<PleOwnedFd> files, size_t row_bytes, std::vector<PleSegment> segments) : row_(row_bytes) {
    if (files.empty() || row_bytes == 0 || segments.empty())
      throw std::invalid_argument("PLE host table geometry is empty");
    size_t total_pages = 0;
    files_.reserve(files.size());
    for (const PleOwnedFd& file : files) {
      const std::string& path = file.Path();
      const std::string name = BaseName(path);
      struct stat sb{};
      if (fstat(file.Get(), &sb) != 0 || !S_ISREG(sb.st_mode))
        throw std::runtime_error("PLE table is not a regular file: " + name);
      if (sb.st_size <= 0)
        throw std::runtime_error("PLE table is empty: " + name);
      if (uint64_t(sb.st_size) > std::numeric_limits<size_t>::max())
        throw std::runtime_error("PLE table exceeds host address space: " + name);
      const size_t fsize = size_t(sb.st_size);
      const size_t pages = fsize / kPage + (fsize % kPage != 0);
      if (pages > std::numeric_limits<size_t>::max() - 63 - total_pages)
        throw std::invalid_argument("PLE host table has too many pages");
      std::string key = path;  // copy before mmap so a string allocation throw cannot leak the mapping
      // Read-only private pages are the page-cache pages; nothing is copied.
      void* p = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, file.Get(), 0);
      if (p == MAP_FAILED) {
        const int err = errno;
        throw std::runtime_error("cannot map PLE table " + name + ": " + std::strerror(err));
      }
      files_.emplace_back(std::move(key), static_cast<const uint8_t*>(p), fsize, total_pages);
      // Fault readahead (read_ahead_kb is 4096 on the test host) would read megabytes per row.
      madvise(p, fsize, MADV_RANDOM);
      total_pages += pages;
    }
    for (const auto& s : segments) {
      if (s.file_idx < 0 || size_t(s.file_idx) >= files_.size())
        throw std::invalid_argument("PLE host table segment file index out of range");
      const auto& f = files_[size_t(s.file_idx)];
      // rows_ is the sum of the segments so far: each one starts at the row after the last.
      if (s.first_row != rows_ || s.rows <= 0 || s.file_offset > f.size ||
          uint64_t(s.rows) > (f.size - s.file_offset) / row_)
        throw std::invalid_argument("PLE host table segment lies outside " + BaseName(f.path));
      if (s.rows > std::numeric_limits<int64_t>::max() - rows_)
        throw std::invalid_argument("PLE host table has too many rows");
      rows_ += s.rows;
      // Back-to-back shards in one file merge so lookup stays a multiply.
      if (!segs_.empty() && segs_.back().file_idx == s.file_idx &&
          segs_.back().file_offset + uint64_t(segs_.back().rows) * row_ == s.file_offset)
        segs_.back().rows += s.rows;
      else
        segs_.push_back(s);
    }
    seen_words_ = (total_pages + 63) / 64;
    seen_ = std::make_unique<std::atomic<uint64_t>[]>(seen_words_);
  }
  ~PleHostTable() {
    {
      std::lock_guard<std::mutex> lock(front_mu_);
      front_stop_ = true;
    }
    front_wake_.notify_all();
    if (front_.joinable()) front_.join();
    StopHints();
    if (hint_.joinable()) hint_.join();
  }
  PleHostTable(const PleHostTable&) = delete;
  PleHostTable& operator=(const PleHostTable&) = delete;

  // Diagnostic sums over all parts since construction (nanoseconds, pages).
  // max_ahead_rows: the most rows that a fetch part hinted and had not yet copied. major_faults: major faults of the
  // gather threads while they copy (a plain gather counts the copy phase only).
  // gather_peak: the most rows in flight in one fetch gather, as the sum of the peaks of its parts (an upper bound).
  // With an inflight limit: hint_peak is the most rows that the hint thread had sent and not yet waited for, hint_rows
  // are the rows that it sent, and hint_waits counts its pauses for a gather.
  struct Stats {
    std::atomic<uint64_t> hint_ns{0}, copy_ns{0}, fresh_pages{0}, major_faults{0}, max_ahead_rows{0};
    std::atomic<uint64_t> gather_peak{0}, hint_peak{0}, hint_rows{0}, hint_waits{0}, hint_oom{0};
  };
  Stats& stats() { return stats_; }

  // 0: plain gather (default); 1: hint every page in blocks; 2: also split gathers of kFetchParMin rows or more.
  // inflight: the most reads in flight (modes 1 and 2); 0 is no limit. Set it between gathers.
  void SetFetch(int mode, int inflight = 0) { SetFetch(PleFetchConfig{mode, inflight}); }
  void SetFetch(PleFetchConfig config) {
    if (!config.Valid())
      throw std::invalid_argument("PLE fetch mode must be 0, 1 or 2, and only 1 and 2 take a read limit");
    fetch_.store(config, std::memory_order_relaxed);
  }
  int Fetch() const { return fetch_.load(std::memory_order_relaxed).mode; }
  int Inflight() const { return fetch_.load(std::memory_order_relaxed).inflight; }

  // While one lives, the hint thread sends no read (only with an inflight limit). Each Gather holds one.
  class HintPause {
   public:
    explicit HintPause(PleHostTable& table) : table_(table) {
      std::lock_guard lock(table_.pause_mu_);
      table_.gathers_.fetch_add(1);
    }
    ~HintPause() {
      std::lock_guard lock(table_.pause_mu_);
      if (table_.gathers_.fetch_sub(1) == 1) table_.pause_cv_.notify_all();
    }
    HintPause(const HintPause&) = delete;
    HintPause& operator=(const HintPause&) = delete;

   private:
    PleHostTable& table_;
  };

  // Tests and benches only: unmaps the file's pages from this process and drops the clean page-cache pages of
  // this one file (POSIX_FADV_DONTNEED), so the next read is cold. The engine never calls it.
  void EvictForTest() {
    for (auto& f : files_) {
      madvise(const_cast<uint8_t*>(f.base), f.size, MADV_DONTNEED);
      const int fd = open(f.path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) continue;
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      close(fd);
    }
  }

  // The first item of part k when n items go to `parts` parts: n * k / parts, without a product that can wrap.
  static size_t PartBegin(size_t n, int k, int parts) {
    const size_t part = size_t(k), count = size_t(parts);
    return n / count * part + n % count * part / count;
  }

  int64_t Rows() const { return rows_; }
  size_t Segments() const { return segs_.size(); }
  size_t RowBytes() const { return row_; }

  // Starts Gather on a background thread, so the reads overlap the device work
  // queued before the rows are needed. rows and out must stay valid until Wait.
  // Optional coherent UMA signal_ptr/error_ptr lets the GPU poll completion directly.
  void Start(const int64_t* rows, size_t n, uint8_t* out, uint32_t* signal_ptr = nullptr,
             uint32_t signal_val = 0, uint32_t* error_ptr = nullptr) {
    std::lock_guard<std::mutex> lock(front_mu_);
    if (front_job_) throw std::logic_error("PLE gather started twice");
    StartFront();
    front_job_ = true;
    front_done_ = false;
    front_error_ = nullptr;
    front_args_ = {rows, n, out, signal_ptr, signal_val, error_ptr};
    front_wake_.notify_all();
  }

  // Queues read hints for rows that a later step needs (the next prefill
  // chunks). One thread at nice 19 sends them. A new call replaces the hints
  // not yet sent. Invalid rows are skipped: a hint changes no result.
  void Hint(std::vector<int64_t> rows) {
    std::lock_guard<std::mutex> lock(hint_mu_);
    if (!hint_.joinable()) {
      hint_ = std::thread([this] { HintLoop(); });
      pthread_setname_np(hint_.native_handle(), "ple-hint");
    }
    hints_ = std::move(rows);
    hint_pos_ = 0;
    ++hint_gen_;
    hint_wake_.notify_all();
  }

  // Waits for the started gather and rethrows its error. No-op without one.
  void Wait() {
    if (auto error = Drain()) std::rethrow_exception(error);
  }

  // Wait for destructors: returns the gather's error instead of throwing it.
  // After it returns, the gather no longer touches its rows or destination.
  std::exception_ptr Drain() noexcept {
    std::unique_lock<std::mutex> lock(front_mu_);
    if (!front_job_) return nullptr;
    front_finished_.wait(lock, [&] { return front_done_; });
    front_job_ = false;
    return std::exchange(front_error_, nullptr);
  }

  // out[i] = row rows[i], row_bytes each. A null out only sends the read hints.
  void Gather(const int64_t* rows, size_t n, uint8_t* out) {
    for (size_t i = 0; i < n; ++i)
      if (rows[i] < 0 || rows[i] >= rows_) throw std::out_of_range("PLE row index is out of range");
    const PleFetchConfig fetch = fetch_.load(std::memory_order_relaxed);
    if (fetch.mode > 0) {
      std::optional<HintPause> pause;
      if (fetch.inflight) pause.emplace(*this);
      GatherFetch(rows, n, out, fetch);
      return;
    }
    // A major fault means the kernel evicted a page that we had hinted once.
    // Forget all hints, so the next gathers queue their reads again.
    if (stale_.exchange(false, std::memory_order_relaxed))
      for (size_t w = 0; w < seen_words_; ++w) seen_[w].store(0, std::memory_order_relaxed);
    if (n < kPoolRows) {
      Part(rows, 0, n, out);
      return;
    }
    GatherPool& pool = EnsurePool();
    const int parts = pool.Parts();
    pool.Run([&](int k) { Part(rows, PartBegin(n, k, parts), PartBegin(n, k + 1, parts), out); });
  }

 private:
  static std::string BaseName(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
  }

  // The open of a FIFO must not wait for a writer, so the constructor above gets it and refuses it.
  static std::vector<PleOwnedFd> OpenAll(const std::vector<std::string>& paths) {
    std::vector<PleOwnedFd> files;
    files.reserve(paths.size());
    for (const std::string& path : paths) {
      const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
      if (fd < 0) {
        const int err = errno;
        throw std::runtime_error("cannot open PLE table " + BaseName(path) + ": " + std::strerror(err));
      }
      files.emplace_back(fd, path);
    }
    return files;
  }

  // Gathers of two threads can both be the first one that needs the workers.
  GatherPool& EnsurePool() {
    std::lock_guard<std::mutex> lock(pool_mu_);
    if (!pool_) pool_ = std::make_unique<GatherPool>(kParts - 1);
    return *pool_;
  }

  struct RowLoc {
    int file_idx;
    size_t offset;
  };
  RowLoc Locate(int64_t r) const {
    if (segs_.size() == 1) return {segs_[0].file_idx, segs_[0].file_offset + size_t(r) * row_};
    const auto it = std::upper_bound(segs_.begin(), segs_.end(), r,
                                     [](int64_t v, const PleSegment& s) { return v < s.first_row; }) - 1;
    return {it->file_idx, it->file_offset + size_t(r - it->first_row) * row_};
  }

  void GatherFetch(const int64_t* rows, size_t n, uint8_t* out, PleFetchConfig fetch) {
    const size_t limit = size_t(fetch.inflight);
    // One read at a time needs one part.
    const bool split = limit != 1 && (n >= kPoolRows || (fetch.mode >= 2 && n >= kFetchParMin));
    std::atomic<uint64_t> gather_ahead{0};
    if (!split) {
      FetchPart(rows, 0, n, out, limit, &gather_ahead);
    } else {
      GatherPool& pool = EnsurePool();
      // A limit below the part count uses fewer parts, so each has at least one read.
      const int parts = limit ? int(std::min(size_t(pool.Parts()), limit)) : pool.Parts();
      pool.Run([&](int k) {
        if (k < parts)
          FetchPart(rows, PartBegin(n, k, parts), PartBegin(n, k + 1, parts), out, limit / parts, &gather_ahead);
      });
    }
    RaiseTo(stats_.gather_peak, gather_ahead.load(std::memory_order_relaxed));
  }

  void HintRow(int64_t r) const {
    const RowLoc loc = Locate(r);
    const auto& f = files_[size_t(loc.file_idx)];
    const size_t p0 = loc.offset / kPage, p1 = (loc.offset + row_ - 1) / kPage;
    madvise(const_cast<uint8_t*>(f.base) + p0 * kPage, (p1 - p0 + 1) * kPage, MADV_WILLNEED);
  }

  // Rows [b, e): every page is hinted (no seen filter), kFetchAhead blocks ahead of the copy. A page that is
  // resident, or already queued, costs one cheap call; a page that was evicted is read again, in flight with the
  // others, so the copy takes minor faults on pages whose read is queued. Without out, only the hints are sent.
  // limit: the most rows that this part hints and has not yet copied (0: the kFetchAhead blocks).
  void FetchPart(const int64_t* rows, size_t b, size_t e, uint8_t* out, size_t limit = 0,
                 std::atomic<uint64_t>* gather_ahead = nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    const long major0 = out ? MajorFaults() : 0;
    std::chrono::steady_clock::duration hint_time{};
    size_t hinted = b;
    auto hint_to = [&](size_t upto) {
      const auto h0 = std::chrono::steady_clock::now();
      for (; hinted < upto; ++hinted) HintRow(rows[hinted]);
      hint_time += std::chrono::steady_clock::now() - h0;
    };
    if (!out) {
      hint_to(e);
      stats_.fresh_pages += e - b;
      return;
    }
    const size_t ahead = limit ? std::min(limit, kFetchAhead * kFetchBlock) : kFetchAhead * kFetchBlock;
    // With a limit the part refills after ahead / 8 rows, so a small limit stays close to full.
    const size_t block = limit ? std::max<size_t>(1, ahead / 8) : kFetchBlock;
    uint64_t max_ahead = 0;
    for (size_t s = b; s < e; s += block) {
      hint_to(std::min(e, s + ahead));
      max_ahead = std::max<uint64_t>(max_ahead, hinted - s);
      const size_t end = std::min(e, s + block);
      for (size_t i = s; i < end; ++i) {
        const RowLoc loc = Locate(rows[i]);
        std::memcpy(out + i * row_, files_[size_t(loc.file_idx)].base + loc.offset, row_);
      }
    }
    const auto t1 = std::chrono::steady_clock::now();
    stats_.major_faults += MajorFaults() - major0;
    stats_.hint_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(hint_time).count();
    stats_.copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0 - hint_time).count();
    stats_.fresh_pages += e - b;
    RaiseTo(stats_.max_ahead_rows, max_ahead);
    if (gather_ahead) gather_ahead->fetch_add(max_ahead, std::memory_order_relaxed);
  }
  static void RaiseTo(std::atomic<uint64_t>& peak, uint64_t value) {
    uint64_t seen = peak.load(std::memory_order_relaxed);
    while (value > seen && !peak.compare_exchange_weak(seen, value)) {}
  }

  void StopHints() {
    {
      std::lock_guard lock(pause_mu_);
      hint_stop_ = true;
    }
    pause_cv_.notify_all();
    // The idle waiter uses a different mutex. Close its check-to-wait gap without nesting locks.
    std::lock_guard lock(hint_mu_);
    hint_wake_.notify_all();
  }

  void DrainOneSent(std::deque<int64_t>& sent) const {
    const RowLoc loc = Locate(sent.front());
    const volatile uint8_t* p = files_[size_t(loc.file_idx)].base + loc.offset;
    // A row can cross a page boundary. Wait for both reads before freeing its place.
    (void)p[0];
    (void)p[row_ - 1];
    sent.pop_front();
  }

  void HintLimited(const std::vector<int64_t>& rows, size_t limit, std::deque<int64_t>& sent) {
    for (size_t i = 0; i < rows.size();) {
      // A gather can enter between rows, but not between the check and a fault or hint.
      std::unique_lock lock(pause_mu_);
      if (hint_stop_) return;
      if (gathers_.load()) {
        ++stats_.hint_waits;
        pause_cv_.wait(lock, [&] { return hint_stop_ || !gathers_.load(); });
      } else if (sent.size() >= limit) {
        DrainOneSent(sent);
      } else {
        sent.push_back(rows[i]);  // Allocate before issuing a read that we must track.
        HintRow(rows[i++]);
        ++stats_.hint_rows;
        RaiseTo(stats_.hint_peak, sent.size());
      }
    }
    stats_.fresh_pages += rows.size();
  }

  // The first touch of a page queues its read with MADV_WILLNEED, so one thread
  // keeps many reads in flight. A hint on a resident page costs about 0.3 us,
  // so later touches skip it. Exactness never depends on the hint.
  void Part(const int64_t* rows, size_t b, size_t e, uint8_t* out) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t fresh_pages = 0;
    for (size_t i = b; i < e; ++i) {
      const RowLoc loc = Locate(rows[i]);
      const auto& f = files_[size_t(loc.file_idx)];
      const size_t p0 = loc.offset / kPage, p1 = (loc.offset + row_ - 1) / kPage;
      bool fresh = false;
      for (size_t p = p0; p <= p1; ++p) {
        const size_t gp = f.page_offset + p;
        const uint64_t bit = uint64_t(1) << (gp & 63);
        fresh |= !(seen_[gp / 64].fetch_or(bit, std::memory_order_relaxed) & bit);
      }
      if (fresh) madvise(const_cast<uint8_t*>(f.base) + p0 * kPage, (p1 - p0 + 1) * kPage, MADV_WILLNEED);
      fresh_pages += fresh;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (!out) return;
    const long major = MajorFaults();
    for (size_t i = b; i < e; ++i) {
      const RowLoc loc = Locate(rows[i]);
      std::memcpy(out + i * row_, files_[size_t(loc.file_idx)].base + loc.offset, row_);
    }
    if (const long faults = MajorFaults() - major) {
      stale_.store(true, std::memory_order_relaxed);
      stats_.major_faults += faults;
    }
    const auto t2 = std::chrono::steady_clock::now();
    stats_.hint_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    stats_.copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
    stats_.fresh_pages += fresh_pages;
  }

  static long MajorFaults() {
    rusage ru{};
    getrusage(RUSAGE_THREAD, &ru);
    return ru.ru_majflt;
  }

  // Caller holds front_mu_.
  void StartFront() {
    if (front_.joinable()) return;
    front_ = std::thread([this] { FrontLoop(); });
    pthread_setname_np(front_.native_handle(), "ple-front");
  }

  void FrontLoop() {
    for (;;) {
      Args args;
      {
        std::unique_lock<std::mutex> lock(front_mu_);
        front_wake_.wait(lock, [&] { return front_stop_ || (front_job_ && !front_done_ && !front_running_); });
        if (front_stop_) return;
        front_running_ = true;
        args = front_args_;
      }
      std::exception_ptr error;
      try {
        Gather(args.rows, args.n, args.out);
      } catch (...) {
        error = std::current_exception();
        if (args.error_ptr) __atomic_store_n(args.error_ptr, 0xDEAD0011u, __ATOMIC_RELEASE);
      }
      if (args.signal_ptr) __atomic_store_n(args.signal_ptr, args.signal_val, __ATOMIC_RELEASE);
      std::lock_guard<std::mutex> lock(front_mu_);
      front_running_ = false;
      front_done_ = true;
      front_error_ = error;
      front_finished_.notify_all();
    }
  }

  void HintLoop() {
    setpriority(PRIO_PROCESS, 0, 19);  // this thread only (Linux thread id 0 = caller)
    std::deque<int64_t> sent;          // HintLimited
    std::vector<int64_t> piece;
    auto drop_hints = [&](uint64_t gen, const char* msg) {
      sent.clear();
      std::vector<int64_t>().swap(piece);
      {
        std::lock_guard<std::mutex> lock(hint_mu_);
        if (hint_gen_ == gen) {
          hints_.clear();
          hint_pos_ = 0;
        }
      }
      ++stats_.hint_oom;
      std::fprintf(stderr, "%s\n", msg);
    };
    for (;;) {
      uint64_t gen = 0;
      try {
        PleFetchConfig fetch;
        size_t limit = 0;
        {
          std::unique_lock<std::mutex> lock(hint_mu_);
          hint_wake_.wait(lock, [&] { return hint_stop_ || hint_pos_ < hints_.size(); });
          if (hint_stop_) return;
          gen = hint_gen_;
          fetch = fetch_.load(std::memory_order_relaxed);
          limit = size_t(fetch.inflight);
          if (!limit) sent.clear();
          // Small pieces let a newer Hint replace the rest soon.
          const size_t n = std::min(limit ? std::min(limit, kHintPiece) : kHintPiece, hints_.size() - hint_pos_);
          piece.assign(hints_.begin() + hint_pos_, hints_.begin() + hint_pos_ + n);
          hint_pos_ += n;
        }
        piece.erase(std::remove_if(piece.begin(), piece.end(), [&](int64_t r) { return r < 0 || r >= rows_; }),
                    piece.end());
        if (limit) HintLimited(piece, limit, sent);
        else if (fetch.mode > 0) FetchPart(piece.data(), 0, piece.size(), nullptr);
        else Part(piece.data(), 0, piece.size(), nullptr);
      } catch (const std::bad_alloc&) {
        drop_hints(gen, "PLE hint dropped on out-of-memory");
      } catch (const std::exception& e) {
        drop_hints(gen, e.what());
      }
    }
  }

  struct Args {
    const int64_t* rows = nullptr;
    size_t n = 0;
    uint8_t* out = nullptr;
    uint32_t* signal_ptr = nullptr;
    uint32_t signal_val = 0;
    uint32_t* error_ptr = nullptr;
  };

  // One mapped file; the destructor unmaps it.
  struct MappedFile {
    MappedFile(std::string file_path, const uint8_t* map, size_t bytes, size_t first_page) noexcept
        : path(std::move(file_path)), base(map), size(bytes), page_offset(first_page) {}
    ~MappedFile() { if (base) munmap(const_cast<uint8_t*>(base), size); }
    MappedFile(MappedFile&& other) noexcept
        : path(std::move(other.path)), base(std::exchange(other.base, nullptr)), size(other.size),
          page_offset(other.page_offset) {}
    MappedFile& operator=(MappedFile&&) = delete;
    std::string path;
    const uint8_t* base;
    size_t size, page_offset;
  };
  const size_t row_;
  std::vector<MappedFile> files_;
  std::atomic<PleFetchConfig> fetch_{PleFetchConfig{}};
  std::mutex pause_mu_;
  std::condition_variable pause_cv_;
  std::atomic<int> gathers_{0};  // HintPause objects alive
  int64_t rows_ = 0;
  std::vector<PleSegment> segs_;
  std::unique_ptr<std::atomic<uint64_t>[]> seen_;
  size_t seen_words_ = 0;
  std::atomic<bool> stale_{false};
  std::thread front_;
  std::mutex front_mu_;
  std::condition_variable front_wake_, front_finished_;
  Args front_args_;
  static constexpr size_t kHintPiece = 256;
  std::thread hint_;
  std::mutex hint_mu_;
  std::condition_variable hint_wake_;
  std::vector<int64_t> hints_;
  size_t hint_pos_ = 0;
  uint64_t hint_gen_ = 0;
  std::atomic<bool> hint_stop_{false};  // Shared by the pause_mu_ and hint_mu_ waiters.
  std::exception_ptr front_error_;
  bool front_job_ = false, front_done_ = false, front_running_ = false, front_stop_ = false;
  std::mutex pool_mu_;  // the start of pool_
  std::unique_ptr<GatherPool> pool_;
  Stats stats_;
};

// Drains the owner's started gather when the owner is destroyed. Declare it
// after the rows and the destination of the gather, so it is destroyed first:
// the table (and its thread) can outlive them.
class PleDrainGuard {
 public:
  explicit PleDrainGuard(const std::shared_ptr<PleHostTable>* table) : table_(table) {}
  ~PleDrainGuard() {
    if (!*table_) return;
    if (auto error = (*table_)->Drain()) {
      try {
        std::rethrow_exception(error);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "PLE host gather failed during shutdown: %s\n", e.what());
      }
    }
  }
  PleDrainGuard(const PleDrainGuard&) = delete;
  PleDrainGuard& operator=(const PleDrainGuard&) = delete;

 private:
  const std::shared_ptr<PleHostTable>* table_;
};

}  // namespace crucible
