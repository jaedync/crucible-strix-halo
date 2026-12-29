// Self-describing binary diagnostic route dump (CRUCIBLE_ROUTE_DUMP=FILE) for NemoChonk.
// Records per-layer, per-row selected expert IDs and routing metadata with magic header and version
// so offline tools never misread mixed top_k (e.g., 10 vs 14) or multi-slot passes.
#pragma once

#include "schema.h"
#include "../../switches.h"

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace crucible::nemochonk {

inline constexpr char kRouteDumpMagic[4] = {'C', 'R', 'T', 'D'};
inline constexpr uint32_t kRouteDumpVersion = 1u;
inline constexpr uint32_t kRouteDumpRecordMagic = 0x52434431u;  // "1DCR"
// The reader keeps every record in host memory.
inline constexpr uint64_t kRouteDumpMaxReadBytes = 1ULL << 30;

// Pass-level bit flags stored in RouteDumpRecordHeader::pass_flags.
inline constexpr uint32_t kRoutePassPrefill = 1u << 0;
inline constexpr uint32_t kRoutePassExact = 1u << 1;
inline constexpr uint32_t kRoutePassBatched = 1u << 2;
inline constexpr uint32_t kRoutePassBiasLoaded = 1u << 3;

// Row-level bit flags stored in RouteDumpRowMeta::flags.
inline constexpr uint8_t kRouteRowRouted = 1u << 0;
inline constexpr uint8_t kRouteRowAlphaNorm = 1u << 1;
inline constexpr uint8_t kRouteRowBiasApplied = 1u << 2;
inline constexpr uint8_t kRouteRowThinking = 1u << 3;

struct RouteDumpFileHeader {
  char magic[4] = {'C', 'R', 'T', 'D'};
  uint32_t version = kRouteDumpVersion;
  uint32_t num_layers = kMoe;
  uint32_t num_experts = kExperts;
};
static_assert(sizeof(RouteDumpFileHeader) == 16);

struct RouteDumpRecordHeader {
  uint32_t record_magic = kRouteDumpRecordMagic;
  uint16_t moe_layer = 0;
  uint16_t rows = 0;
  uint32_t pass_flags = 0;
  uint32_t total_slots = 0;
};
static_assert(sizeof(RouteDumpRecordHeader) == 16);

struct RouteDumpRowMeta {
  uint8_t top_k = kTop;
  uint8_t flags = 0;
  uint16_t slot_id = 0;
  int32_t token_id = -1;
};
static_assert(sizeof(RouteDumpRowMeta) == 8);

inline bool ValidRouteDumpHeader(const RouteDumpFileHeader& h) noexcept {
  return std::memcmp(h.magic, kRouteDumpMagic, sizeof(kRouteDumpMagic)) == 0 && h.version == kRouteDumpVersion &&
         h.num_layers == uint32_t(kMoe) && h.num_experts == uint32_t(kExperts);
}

// Owns one descriptor to a regular dump file. The path is an operator setting that can sit in a shared directory:
// O_NOFOLLOW refuses a planted symlink, and O_NONBLOCK with the type check refuses a FIFO without a hang.
class RouteDumpFile {
 public:
  RouteDumpFile() = default;
  RouteDumpFile(const std::string& path, int flags) {
    fd_ = open(path.c_str(), flags | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
    if (fd_ < 0) throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: cannot open " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
      Close();
      throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: not a regular file: " + path);
    }
    if (st.st_size < 0) {
      Close();
      throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: negative file size: " + path);
    }
    size_ = uint64_t(st.st_size);
  }
  RouteDumpFile(RouteDumpFile&& o) noexcept : fd_(std::exchange(o.fd_, -1)), size_(std::exchange(o.size_, 0)) {}
  RouteDumpFile& operator=(RouteDumpFile&& o) noexcept {
    std::swap(fd_, o.fd_);
    std::swap(size_, o.size_);
    return *this;
  }
  ~RouteDumpFile() { Close(); }

  bool IsOpen() const noexcept { return fd_ >= 0; }
  uint64_t Size() const noexcept { return size_; }

  // Reads exactly n bytes. Returns false when the file ends first.
  bool Read(uint64_t off, void* dst, size_t n) const {
    auto* p = static_cast<uint8_t*>(dst);
    while (n > 0) {
      const ssize_t got = pread(fd_, p, n, off_t(off));
      if (got < 0 && errno == EINTR) continue;
      if (got < 0) throw std::runtime_error(std::string("CRUCIBLE_ROUTE_DUMP: read failed: ") + std::strerror(errno));
      if (got == 0) return false;
      p += got;
      off += uint64_t(got);
      n -= size_t(got);
    }
    return true;
  }

  // Writes all n bytes at the end. A failed write removes its torn part, so the records before it stay readable.
  void Append(const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    for (size_t done = 0; done < n;) {
      const ssize_t put = pwrite(fd_, p + done, n - done, off_t(size_ + done));
      if (put < 0 && errno == EINTR) continue;
      if (put <= 0) {
        const std::string reason = std::strerror(errno);
        const bool clean = ftruncate(fd_, off_t(size_)) == 0;
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: write failed: " + reason +
                                 (clean ? "" : "; the file ends with a torn record"));
      }
      done += size_t(put);
    }
    size_ += n;
  }

  void Close() noexcept {
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
    size_ = 0;
  }

 private:
  int fd_ = -1;
  uint64_t size_ = 0;
};

struct RouteDumpRecord {
  uint16_t moe_layer = 0;
  uint32_t pass_flags = 0;
  std::vector<RouteDumpRowMeta> rows;
  std::vector<int32_t> ids;
};

class RouteDumpWriter {
 public:
  RouteDumpWriter() = default;
  explicit RouteDumpWriter(const std::string& path) { Open(path); }
  RouteDumpWriter(const RouteDumpWriter&) = delete;
  RouteDumpWriter& operator=(const RouteDumpWriter&) = delete;
  ~RouteDumpWriter() { Close(); }

  void OpenFromEnv() {
    const char* path = SwitchText("CRUCIBLE_ROUTE_DUMP");
    if (!path || !*path) return;
    Open(path);
  }

  void Open(const std::string& path) {
    std::lock_guard<std::mutex> lock(mu_);
    CloseLocked();
    // No O_TRUNC: a second run appends to a dump that has a matching header.
    RouteDumpFile f(path, O_RDWR | O_CREAT);
    if (f.Size() == 0) {
      const RouteDumpFileHeader hdr{};
      f.Append(&hdr, sizeof(hdr));
    } else {
      RouteDumpFileHeader hdr{};
      if (!f.Read(0, &hdr, sizeof(hdr))) {
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: existing file has truncated header: " + path);
      }
      if (!ValidRouteDumpHeader(hdr)) {
        throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: existing file header mismatch: " + path);
      }
    }
    file_ = std::move(f);
    enabled_.store(true, std::memory_order_release);
  }

  bool Enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }

  void WriteRecord(uint16_t moe_layer, uint32_t pass_flags, std::span<const RouteDumpRowMeta> meta,
                   std::span<const int32_t> ids) {
    if (!Enabled()) return;
    if (moe_layer >= uint16_t(kMoe) || meta.empty() || meta.size() > 65535u) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid record header");
    }
    uint32_t total_slots = 0;
    for (const RouteDumpRowMeta& r : meta) {
      if (r.top_k < 1 || r.top_k > kMaxRouteK) {
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid row top_k");
      }
      total_slots += r.top_k;
    }
    if (total_slots != ids.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: slot count mismatch");
    }
    RouteDumpRecordHeader hdr{};
    hdr.moe_layer = moe_layer;
    hdr.rows = uint16_t(meta.size());
    hdr.pass_flags = pass_flags;
    hdr.total_slots = total_slots;

    const size_t meta_bytes = meta.size() * sizeof(RouteDumpRowMeta);
    const size_t ids_bytes = ids.size() * sizeof(int32_t);
    std::lock_guard<std::mutex> lock(mu_);
    if (!file_.IsOpen()) return;
    staging_.resize(sizeof(hdr) + meta_bytes + ids_bytes);
    std::memcpy(staging_.data(), &hdr, sizeof(hdr));
    std::memcpy(staging_.data() + sizeof(hdr), meta.data(), meta_bytes);
    std::memcpy(staging_.data() + sizeof(hdr) + meta_bytes, ids.data(), ids_bytes);
    file_.Append(staging_.data(), staging_.size());
  }

  void Close() {
    std::lock_guard<std::mutex> lock(mu_);
    CloseLocked();
  }

 private:
  void CloseLocked() {
    enabled_.store(false, std::memory_order_release);
    file_.Close();
  }

  std::mutex mu_;
  std::atomic<bool> enabled_{false};
  RouteDumpFile file_;
  std::vector<uint8_t> staging_;
};

// Selects only committed row indices (in caller order) from a buffered record,
// preserving per-row variable top_k and metadata while discarding rejected drafts and off-path siblings.
inline RouteDumpRecord FilterRouteDumpRecord(const RouteDumpRecord& rec, std::span<const int> keep_rows) {
  std::vector<size_t> offsets(rec.rows.size(), 0);
  size_t off = 0;
  for (size_t r = 0; r < rec.rows.size(); ++r) {
    offsets[r] = off;
    off += size_t(rec.rows[r].top_k);
  }
  RouteDumpRecord out;
  out.moe_layer = rec.moe_layer;
  out.pass_flags = rec.pass_flags;
  out.rows.reserve(keep_rows.size());
  for (int idx : keep_rows) {
    if (idx < 0 || size_t(idx) >= rec.rows.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: committed row index out of range");
    }
    const RouteDumpRowMeta& meta = rec.rows[size_t(idx)];
    const size_t start = offsets[size_t(idx)];
    if (start + size_t(meta.top_k) > rec.ids.size()) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: buffered slot count mismatch");
    }
    out.rows.push_back(meta);
    out.ids.insert(out.ids.end(), rec.ids.begin() + ptrdiff_t(start),
                   rec.ids.begin() + ptrdiff_t(start + size_t(meta.top_k)));
  }
  return out;
}

// Reads and strictly validates all records from a CRTD v1 dump file.
inline std::vector<RouteDumpRecord> ReadRouteDump(const std::string& path) {
  const RouteDumpFile f(path, O_RDONLY);
  if (f.Size() > kRouteDumpMaxReadBytes) {
    throw std::runtime_error("CRUCIBLE_ROUTE_DUMP: file exceeds the 1 GiB read limit: " + path);
  }
  uint64_t off = 0;
  auto read = [&](void* dst, size_t bytes, const char* error) {
    if (bytes > f.Size() - off || !f.Read(off, dst, bytes)) {
      throw std::invalid_argument(std::string("CRUCIBLE_ROUTE_DUMP: ") + error);
    }
    off += bytes;
  };
  RouteDumpFileHeader fhdr{};
  read(&fhdr, sizeof(fhdr), "invalid file header");
  if (!ValidRouteDumpHeader(fhdr)) throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid file header");
  std::vector<RouteDumpRecord> out;
  while (off < f.Size()) {
    RouteDumpRecordHeader rhdr{};
    read(&rhdr, sizeof(rhdr), "corrupt or truncated record header");
    if (rhdr.record_magic != kRouteDumpRecordMagic || rhdr.moe_layer >= uint16_t(kMoe) || rhdr.rows == 0) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: corrupt or truncated record header");
    }
    RouteDumpRecord rec;
    rec.moe_layer = rhdr.moe_layer;
    rec.pass_flags = rhdr.pass_flags;
    rec.rows.resize(rhdr.rows);
    read(rec.rows.data(), rec.rows.size() * sizeof(RouteDumpRowMeta), "truncated row metadata");
    uint32_t expected_slots = 0;
    for (const RouteDumpRowMeta& m : rec.rows) {
      if (m.top_k < 1 || m.top_k > kMaxRouteK) {
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: invalid row top_k in record");
      }
      expected_slots += m.top_k;
    }
    if (expected_slots != rhdr.total_slots) {
      throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: total_slots mismatch");
    }
    rec.ids.resize(rhdr.total_slots);
    read(rec.ids.data(), rec.ids.size() * sizeof(int32_t), "truncated expert IDs");
    for (int32_t id : rec.ids) {
      if (id < 0 || id >= kExperts) {
        throw std::invalid_argument("CRUCIBLE_ROUTE_DUMP: expert ID out of range");
      }
    }
    out.push_back(std::move(rec));
  }
  return out;
}

}  // namespace crucible::nemochonk
