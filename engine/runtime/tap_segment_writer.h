// Crash-safe C++20 TSV2/TSI2 4 GiB contiguous tap segment writer, Castagnoli CRC32C,
// and public DCT3 spool codec matching tools/spec_train/{dct,segment,files}.py byte-for-byte.
// Pure host C++20 (zero HIP dependency).
#pragma once

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "sha256.h"

#if defined(__x86_64__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#define TSV2_CRC32C_X86_SSE42 1
#endif

namespace crucible::spec_train {

static_assert(std::endian::native == std::endian::little,
              "tap_segment_writer.h requires a little-endian host");

inline constexpr std::array<uint8_t, 8> kDct3Magic = {'D', 'C', 'T', '3', 'P', 'U', 'B', '1'};
inline constexpr std::array<uint8_t, 4> kTsv2Magic = {'T', 'S', 'V', '2'};
inline constexpr std::array<uint8_t, 4> kTsv2Pub1 = {'P', 'U', 'B', '1'};
inline constexpr std::array<uint8_t, 8> kTsi2Magic = {'T', 'S', 'I', '2', 'P', 'U', 'B', '1'};

inline constexpr uint32_t kMaxTokens = 1u << 20;
inline constexpr uint64_t kDefaultSegmentCapBytes = uint64_t{4} << 30;
inline constexpr uint64_t kMaxSpoolBytes = uint64_t{4} << 30;
inline constexpr size_t kMaxIndexBytes = size_t{64} << 20;
inline constexpr size_t kDct3HeaderBytes = 56;
inline constexpr size_t kTsv2HeaderBytes = 64;
inline constexpr size_t kTsi2RowBytes = 24;
inline constexpr size_t kTsv2AlignBytes = 64;
inline constexpr uint64_t kMinTsv2RecordBytes = 192;

// Thrown before writing when appending a record would exceed max_store_bytes.
class StoreBudgetExceededError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// ---- Little-endian byte helpers ----------------------------------------------------------------

inline void PutLe16(uint8_t* dst, uint16_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void PutLe32(uint8_t* dst, uint32_t v) noexcept {
  for (int i = 0; i < 4; ++i) dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline void PutLe64(uint8_t* dst, uint64_t v) noexcept {
  for (int i = 0; i < 8; ++i) dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

inline uint16_t GetLe16(const uint8_t* src) noexcept {
  return static_cast<uint16_t>(src[0]) | static_cast<uint16_t>(static_cast<uint16_t>(src[1]) << 8);
}

inline uint32_t GetLe32(const uint8_t* src) noexcept {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(src[i]) << (8 * i);
  return v;
}

inline uint64_t GetLe64(const uint8_t* src) noexcept {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(src[i]) << (8 * i);
  return v;
}

inline constexpr uint64_t Align64(uint64_t size) noexcept {
  return (size + (kTsv2AlignBytes - 1u)) & ~uint64_t{kTsv2AlignBytes - 1u};
}

inline uint16_t FloatToBf16Rne(float x) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) {
    if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>(u >> 16);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<uint16_t>(u >> 16);
}

// ---- Castagnoli CRC32C (0x1EDC6F41 / reflected 0x82F63B78) -------------------------------------

namespace detail {

inline constexpr std::array<uint32_t, 256> MakeCrc32cTable() noexcept {
  std::array<uint32_t, 256> tbl{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
    }
    tbl[i] = c;
  }
  return tbl;
}

inline constexpr std::array<uint32_t, 256> kCrc32cTable = MakeCrc32cTable();

inline uint32_t Crc32cTable(const uint8_t* p, size_t n, uint32_t init) noexcept {
  uint32_t crc = ~init;
  for (size_t i = 0; i < n; ++i) {
    crc = kCrc32cTable[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  }
  return ~crc;
}

#ifdef TSV2_CRC32C_X86_SSE42
struct Crc32cSse42Impl {
  [[gnu::target("sse4.2")]] static uint32_t Update(const uint8_t* p, size_t n, uint32_t init) noexcept {
    uint64_t crc = static_cast<uint64_t>(~init);
    while (n >= 8) {
      uint64_t word = 0;
      std::memcpy(&word, p, sizeof(word));
      crc = _mm_crc32_u64(crc, word);
      p += 8;
      n -= 8;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (n >= 4) {
      uint32_t word = 0;
      std::memcpy(&word, p, sizeof(word));
      crc32 = _mm_crc32_u32(crc32, word);
      p += 4;
      n -= 4;
    }
    while (n > 0) {
      crc32 = _mm_crc32_u8(crc32, *p++);
      --n;
    }
    return ~crc32;
  }
};
#endif

}  // namespace detail

// Toggle for tests to exercise both hardware SSE4.2 and table paths on the same host.
inline std::atomic<bool>& Crc32cUseHardware() noexcept {
  static std::atomic<bool> use{true};
  return use;
}

inline bool Crc32cHardwareActive() noexcept {
#ifdef TSV2_CRC32C_X86_SSE42
  static const bool supported = __builtin_cpu_supports("sse4.2") != 0;
  return supported && Crc32cUseHardware().load(std::memory_order_relaxed);
#else
  return false;
#endif
}

inline uint32_t Crc32c(const void* data, size_t size, uint32_t init = 0u) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  if (size == 0) return init;
#ifdef TSV2_CRC32C_X86_SSE42
  if (Crc32cHardwareActive()) return detail::Crc32cSse42Impl::Update(p, size, init);
#endif
  return detail::Crc32cTable(p, size, init);
}

// ---- Leak canary guard (computed from seed; matches tools/leak_canary.py) ----------------------

inline const std::string& CaptureCanary() {
  static const std::string value = [] {
    static constexpr std::string_view kSeed =
        "crucible draft-capture canary v1: a file with this marker holds recordings or data made from them";
    crucible::Sha256 sha;
    sha.Update(reinterpret_cast<const uint8_t*>(kSeed.data()), kSeed.size());
    return "CRUCIBLE-CAPTURE-CANARY-v1-" + sha.HexDigest().substr(0, 40);
  }();
  return value;
}

inline bool ContainsCanary(const uint8_t* data, size_t size) {
  const std::string& canary = CaptureCanary();
  if (size < canary.size()) return false;
  const std::string_view hay(reinterpret_cast<const char*>(data), size);
  return hay.find(canary) != std::string_view::npos;
}

inline void RejectCanary(const uint8_t* data, size_t size) {
  if (ContainsCanary(data, size)) {
    throw std::invalid_argument("Capture canary: private input");
  }
}

// ---- POSIX safe file and directory helpers -----------------------------------------------------

namespace io_detail {

struct ScopedFd {
  int fd = -1;
  ScopedFd() = default;
  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() { Close(); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
  ScopedFd(ScopedFd&& o) noexcept : fd(std::exchange(o.fd, -1)) {}
  ScopedFd& operator=(ScopedFd&& o) noexcept {
    if (this != &o) {
      Close();
      fd = std::exchange(o.fd, -1);
    }
    return *this;
  }
  void Close() noexcept {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
  explicit operator bool() const noexcept { return fd >= 0; }
};

struct ScopedFlock {
  int fd = -1;
  explicit ScopedFlock(int dir_fd) : fd(dir_fd) {
    while (::flock(fd, LOCK_EX) != 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(), "flock(LOCK_EX)");
    }
  }
  ~ScopedFlock() {
    if (fd >= 0) {
      while (::flock(fd, LOCK_UN) != 0 && errno == EINTR) {}
    }
  }
  ScopedFlock(const ScopedFlock&) = delete;
  ScopedFlock& operator=(const ScopedFlock&) = delete;
};

inline void ThrowErrno(const char* op) {
  throw std::system_error(errno, std::generic_category(), op);
}

// A read-only file system can hold the mount point of the store and have no fsync for folders (EINVAL).
inline void SyncParentFolder(int fd) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) continue;
    if (errno == EINVAL) return;
    ThrowErrno("fsync(parent)");
  }
}

inline ScopedFd OpenDirNoFollow(const std::filesystem::path& path, bool create) {
  const std::filesystem::path abs = std::filesystem::absolute(path).lexically_normal();
  constexpr int kDirFlags = O_DIRECTORY | O_NOFOLLOW | O_RDONLY | O_CLOEXEC;
  ScopedFd fd(::open("/", kDirFlags));
  if (!fd) ThrowErrno("open(/)");
  for (const auto& part : abs) {
    const std::string s = part.string();
    if (s.empty() || s == "/" || s == ".") continue;
    if (s == "..") throw std::invalid_argument("Invalid parent traversal in path");
    if (create && ::mkdirat(fd.fd, s.c_str(), 0700) != 0) {
      if (errno != EEXIST) ThrowErrno("mkdirat");
      struct stat st {};
      if (::fstatat(fd.fd, s.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) ThrowErrno("fstatat");
      if (!S_ISDIR(st.st_mode)) throw std::invalid_argument("Expected a directory");
    }
    // The name of a new folder survives a power loss only after an fsync of its parent. Another process can have made the
    // folder, with a kill before its fsync.
    if (create) SyncParentFolder(fd.fd);
    ScopedFd next(::openat(fd.fd, s.c_str(), kDirFlags));
    if (!next) ThrowErrno("openat(dir)");
    fd = std::move(next);
  }
  return fd;
}

inline ScopedFd OpenRegularAt(int dir_fd, const std::string& name, bool writable) {
  if (name.empty() || name.find('/') != std::string::npos || name == "." || name == "..") {
    throw std::invalid_argument("Invalid file name");
  }
  const int flags = (writable ? (O_RDWR | O_CREAT) : O_RDONLY) | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
  ScopedFd fd(::openat(dir_fd, name.c_str(), flags, 0600));
  if (!fd) ThrowErrno("openat(regular)");
  struct stat st {};
  if (::fstat(fd.fd, &st) != 0) ThrowErrno("fstat");
  if (!S_ISREG(st.st_mode) || (writable && st.st_nlink != 1)) {
    throw std::invalid_argument("Expected a regular file");
  }
  return fd;
}

inline uint64_t FileSize(int fd) {
  struct stat st {};
  if (::fstat(fd, &st) != 0) ThrowErrno("fstat");
  if (st.st_size < 0) throw std::runtime_error("Negative file size");
  return static_cast<uint64_t>(st.st_size);
}

inline void WriteAllAt(int fd, const uint8_t* data, size_t size, uint64_t offset) {
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::pwrite(fd, data + done, size - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      ThrowErrno("pwrite");
    }
    if (n == 0) throw std::runtime_error("Short pwrite");
    done += static_cast<size_t>(n);
  }
}

inline void ReadExactAt(int fd, uint8_t* dst, size_t size, uint64_t offset) {
  size_t done = 0;
  while (done < size) {
    const ssize_t n = ::pread(fd, dst + done, size - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      ThrowErrno("pread");
    }
    if (n == 0) throw std::runtime_error("Truncated input");
    done += static_cast<size_t>(n);
  }
}

inline void FdatasyncRetry(int fd) {
  while (::fdatasync(fd) != 0) {
    if (errno == EINTR) continue;
    ThrowErrno("fdatasync");
  }
}

inline void FsyncRetry(int fd) {
  while (::fsync(fd) != 0) {
    if (errno == EINTR) continue;
    ThrowErrno("fsync");
  }
}

inline void FtruncateRetry(int fd, uint64_t size) {
  while (::ftruncate(fd, static_cast<off_t>(size)) != 0) {
    if (errno == EINTR) continue;
    ThrowErrno("ftruncate");
  }
}

inline void AdviseDontNeed(int fd, uint64_t offset, uint64_t length) {
  if (length == 0) return;
  const int rc = ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(length), POSIX_FADV_DONTNEED);
  if (rc != 0 && rc != ENOSYS && rc != EINVAL && rc != EOPNOTSUPP) {
    throw std::system_error(rc, std::generic_category(), "posix_fadvise");
  }
}

inline std::string RandomPendingName() {
  std::array<uint8_t, 16> raw{};
  size_t got = 0;
  while (got < raw.size()) {
    const ssize_t n = ::getrandom(raw.data() + got, raw.size() - got, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      ThrowErrno("getrandom");
    }
    got += static_cast<size_t>(n);
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string name = ".pending-";
  name.reserve(9 + 32);
  for (uint8_t b : raw) {
    name.push_back(kHex[b >> 4]);
    name.push_back(kHex[b & 0x0Fu]);
  }
  return name;
}

inline void AtomicPublishAt(int dir_fd, const std::string& target_name, const uint8_t* data, size_t size,
                            const std::string& tmp = RandomPendingName()) {
  struct stat st {};
  if (::fstatat(dir_fd, target_name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument("Expected a regular destination");
  } else if (errno != ENOENT) {
    ThrowErrno("fstatat");
  }
  ScopedFd fd(::openat(dir_fd, tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600));
  if (!fd) ThrowErrno("openat(pending)");
  bool renamed = false;
  struct UnlinkGuard {
    int dir_fd;
    const std::string& name;
    bool& renamed;
    ~UnlinkGuard() {
      if (!renamed) ::unlinkat(dir_fd, name.c_str(), 0);
    }
  } guard{dir_fd, tmp, renamed};
  WriteAllAt(fd.fd, data, size, 0);
  FsyncRetry(fd.fd);
  fd.Close();
  if (::renameat(dir_fd, tmp.c_str(), dir_fd, target_name.c_str()) != 0) ThrowErrno("renameat");
  renamed = true;
  FsyncRetry(dir_fd);
}

inline uint64_t ScanRegularFileForCanary(int fd, uint64_t limit) {
  const uint64_t size = FileSize(fd);
  if (size > limit) throw std::invalid_argument("Input exceeds the size limit");
  const size_t overlap = CaptureCanary().size() - 1;
  constexpr size_t kChunk = size_t{4} << 20;
  std::vector<uint8_t> buf;
  std::vector<uint8_t> tail;
  uint64_t pos = 0;
  while (pos < size) {
    const size_t take = static_cast<size_t>(std::min<uint64_t>(size - pos, kChunk));
    buf.resize(tail.size() + take);
    if (!tail.empty()) std::memcpy(buf.data(), tail.data(), tail.size());
    ReadExactAt(fd, buf.data() + tail.size(), take, pos);
    RejectCanary(buf.data(), buf.size());
    const size_t keep = std::min(overlap, buf.size());
    tail.assign(buf.end() - static_cast<ptrdiff_t>(keep), buf.end());
    pos += take;
  }
  uint8_t probe = 0;
  ssize_t extra = 0;
  do {
    extra = ::pread(fd, &probe, 1, static_cast<off_t>(size));
  } while (extra < 0 && errno == EINTR);
  if (extra > 0) throw std::runtime_error("Input changed during the scan");
  if (extra < 0) ThrowErrno("pread(eof)");
  return size;
}

inline std::string SegmentFileName(uint32_t file_num) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%08u.tsv2", file_num);
  return std::string(buf);
}

inline uint64_t CheckedMulU64(uint64_t a, uint64_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
    throw std::overflow_error(std::string("Overflow computing ") + what);
  }
  return a * b;
}

inline uint64_t CheckedAddU64(uint64_t a, uint64_t b, const char* what) {
  if (b > std::numeric_limits<uint64_t>::max() - a) {
    throw std::overflow_error(std::string("Overflow computing ") + what);
  }
  return a + b;
}

}  // namespace io_detail

// ---- Public DCT3 trace codec (DCT3PUB1) --------------------------------------------------------

struct Dct3Trace {
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> completion;
  std::vector<uint8_t> mask;
  std::array<uint8_t, 16> model_fingerprint{};
  uint32_t vocab_size = 0;
  uint8_t kind = 0;
  uint8_t finish_reason = 0;
  uint16_t flags = 0;
  uint64_t session = 0;
  bool is_public = false;

  uint32_t TokenCount() const noexcept {
    return static_cast<uint32_t>(prompt.size() + completion.size());
  }

  static std::vector<uint8_t> DefaultMask(size_t prompt_len, size_t completion_len) {
    std::vector<uint8_t> out(prompt_len + completion_len, 0u);
    std::fill(out.begin() + static_cast<ptrdiff_t>(prompt_len), out.end(), uint8_t{1});
    return out;
  }

  std::vector<uint32_t> Tokens() const {
    std::vector<uint32_t> out;
    out.reserve(prompt.size() + completion.size());
    out.insert(out.end(), prompt.begin(), prompt.end());
    out.insert(out.end(), completion.begin(), completion.end());
    return out;
  }

  bool HasTargets() const noexcept {
    for (size_t i = 1; i < mask.size(); ++i) {
      if (mask[i] == 1) return true;
    }
    return false;
  }

  // First index with mask[i] == 1 (matches tools/spec_train/segment.py trace.mask.index(1)).
  uint32_t FirstSupervised() const {
    for (size_t i = 0; i < mask.size(); ++i) {
      if (mask[i] == 1) return static_cast<uint32_t>(i);
    }
    throw std::invalid_argument("TSV2 needs a supervised target after the seed");
  }

  bool operator==(const Dct3Trace&) const = default;
};

namespace dct_detail {

inline uint64_t DigestU32Ids(std::span<const uint32_t> ids) {
  std::vector<uint8_t> packed(ids.size() * 4u);
  for (size_t i = 0; i < ids.size(); ++i) PutLe32(packed.data() + i * 4u, ids[i]);
  crucible::Sha256 sha;
  sha.Update(packed.data(), packed.size());
  const auto digest = sha.Digest();
  return GetLe64(digest.data());
}

inline uint64_t DigestLeBytes(const uint8_t* data, size_t size) {
  crucible::Sha256 sha;
  sha.Update(data, size);
  const auto digest = sha.Digest();
  return GetLe64(digest.data());
}

inline void ValidateTrace(const Dct3Trace& t) {
  if (!t.is_public) throw std::invalid_argument("Refuse tainted or unknown trace provenance");
  if (t.kind >= 4) throw std::invalid_argument("Invalid class or token count");
  if (t.vocab_size == 0) throw std::invalid_argument("Invalid trace metadata");
  const uint64_t seq = static_cast<uint64_t>(t.prompt.size()) + static_cast<uint64_t>(t.completion.size());
  if (seq > kMaxTokens) throw std::invalid_argument("Invalid class or token count");
  for (uint32_t id : t.prompt) {
    if (id >= t.vocab_size) throw std::invalid_argument("Invalid token ID");
  }
  for (uint32_t id : t.completion) {
    if (id >= t.vocab_size) throw std::invalid_argument("Invalid token ID");
  }
  if (t.mask.size() != seq) throw std::invalid_argument("Invalid supervision mask");
  for (uint8_t m : t.mask) {
    if (m > 1) throw std::invalid_argument("Invalid supervision mask");
  }
}

inline Dct3Trace DecodeRecordBody(const uint8_t* data, size_t avail, size_t* consumed) {
  if (avail < kDct3HeaderBytes) throw std::runtime_error("Truncated input");
  Dct3Trace t;
  std::memcpy(t.model_fingerprint.data(), data, 16);
  t.vocab_size = GetLe32(data + 16);
  t.kind = data[20];
  t.finish_reason = data[21];
  t.flags = GetLe16(data + 22);
  const uint32_t n = GetLe32(data + 24);
  const uint32_t m = GetLe32(data + 28);
  const uint64_t ph = GetLe64(data + 32);
  const uint64_t fh = GetLe64(data + 40);
  t.session = GetLe64(data + 48);
  t.is_public = true;
  if (t.kind >= 4 || static_cast<uint64_t>(n) + static_cast<uint64_t>(m) > kMaxTokens) {
    throw std::invalid_argument("Invalid class or token count");
  }
  const size_t seq = static_cast<size_t>(n) + static_cast<size_t>(m);
  const size_t body_bytes = seq * 5u;
  if (avail - kDct3HeaderBytes < body_bytes) throw std::runtime_error("Truncated input");
  const uint8_t* ids_ptr = data + kDct3HeaderBytes;
  if (ph != DigestLeBytes(ids_ptr, static_cast<size_t>(n) * 4u) ||
      fh != DigestLeBytes(ids_ptr, seq * 4u)) {
    throw std::invalid_argument("Trace hash mismatch");
  }
  t.prompt.resize(n);
  t.completion.resize(m);
  for (size_t i = 0; i < n; ++i) t.prompt[i] = GetLe32(ids_ptr + i * 4u);
  for (size_t i = 0; i < m; ++i) t.completion[i] = GetLe32(ids_ptr + (n + i) * 4u);
  const uint8_t* mask_ptr = ids_ptr + seq * 4u;
  t.mask.assign(mask_ptr, mask_ptr + seq);
  ValidateTrace(t);
  *consumed = kDct3HeaderBytes + body_bytes;
  return t;
}

}  // namespace dct_detail

inline uint64_t PromptHash64(const Dct3Trace& trace) {
  return dct_detail::DigestU32Ids(trace.prompt);
}

inline uint64_t FullHash64(const Dct3Trace& trace) {
  const auto tokens = trace.Tokens();
  return dct_detail::DigestU32Ids(tokens);
}

inline std::vector<uint8_t> EncodeDct3Record(const Dct3Trace& trace) {
  dct_detail::ValidateTrace(trace);
  const uint32_t n = static_cast<uint32_t>(trace.prompt.size());
  const uint32_t m = static_cast<uint32_t>(trace.completion.size());
  const size_t seq = static_cast<size_t>(n) + static_cast<size_t>(m);
  std::vector<uint8_t> out(kDct3Magic.size() + kDct3HeaderBytes + seq * 5u);
  std::memcpy(out.data(), kDct3Magic.data(), kDct3Magic.size());
  uint8_t* ids_ptr = out.data() + kDct3Magic.size() + kDct3HeaderBytes;
  for (size_t i = 0; i < n; ++i) PutLe32(ids_ptr + i * 4u, trace.prompt[i]);
  for (size_t i = 0; i < m; ++i) PutLe32(ids_ptr + (n + i) * 4u, trace.completion[i]);
  std::memcpy(ids_ptr + seq * 4u, trace.mask.data(), seq);
  uint8_t* hdr = out.data() + kDct3Magic.size();
  std::memcpy(hdr, trace.model_fingerprint.data(), 16);
  PutLe32(hdr + 16, trace.vocab_size);
  hdr[20] = trace.kind;
  hdr[21] = trace.finish_reason;
  PutLe16(hdr + 22, trace.flags);
  PutLe32(hdr + 24, n);
  PutLe32(hdr + 28, m);
  PutLe64(hdr + 32, dct_detail::DigestLeBytes(ids_ptr, static_cast<size_t>(n) * 4u));
  PutLe64(hdr + 40, dct_detail::DigestLeBytes(ids_ptr, seq * 4u));
  PutLe64(hdr + 48, trace.session);
  RejectCanary(out.data(), out.size());
  return out;
}

inline Dct3Trace DecodeDct3Record(std::span<const uint8_t> data) {
  RejectCanary(data.data(), data.size());
  if (data.size() < kDct3Magic.size() ||
      std::memcmp(data.data(), kDct3Magic.data(), kDct3Magic.size()) != 0) {
    throw std::invalid_argument("Expected public DCT3");
  }
  size_t consumed = 0;
  Dct3Trace trace = dct_detail::DecodeRecordBody(data.data() + kDct3Magic.size(),
                                                 data.size() - kDct3Magic.size(), &consumed);
  if (kDct3Magic.size() + consumed != data.size()) {
    throw std::invalid_argument("Unexpected trailing data");
  }
  return trace;
}

inline std::vector<Dct3Trace> ReadDct3Spool(const std::filesystem::path& path) {
  const std::filesystem::path abs = std::filesystem::absolute(path).lexically_normal();
  auto dir = io_detail::OpenDirNoFollow(abs.parent_path(), /*create=*/false);
  auto fd = io_detail::OpenRegularAt(dir.fd, abs.filename().string(), /*writable=*/false);
  const uint64_t size = io_detail::ScanRegularFileForCanary(fd.fd, kMaxSpoolBytes);
  if (size <= kDct3Magic.size()) throw std::invalid_argument("Expected a public DCT3 spool");
  std::vector<uint8_t> raw(static_cast<size_t>(size));
  io_detail::ReadExactAt(fd.fd, raw.data(), raw.size(), 0);
  if (std::memcmp(raw.data(), kDct3Magic.data(), kDct3Magic.size()) != 0) {
    throw std::invalid_argument("Expected a public DCT3 spool");
  }
  std::vector<Dct3Trace> traces;
  size_t pos = kDct3Magic.size();
  while (pos < raw.size()) {
    size_t consumed = 0;
    traces.push_back(dct_detail::DecodeRecordBody(raw.data() + pos, raw.size() - pos, &consumed));
    pos += consumed;
  }
  return traces;
}

inline void WriteDct3Spool(const std::filesystem::path& path, std::span<const Dct3Trace> traces) {
  if (traces.empty()) throw std::invalid_argument("Empty spool");
  const std::filesystem::path abs = std::filesystem::absolute(path).lexically_normal();
  auto dir = io_detail::OpenDirNoFollow(abs.parent_path(), /*create=*/true);
  std::vector<uint8_t> out(kDct3Magic.begin(), kDct3Magic.end());
  for (const Dct3Trace& trace : traces) {
    const auto rec = EncodeDct3Record(trace);
    out.insert(out.end(), rec.begin() + static_cast<ptrdiff_t>(kDct3Magic.size()), rec.end());
    if (out.size() > kMaxSpoolBytes) throw std::invalid_argument("Spool exceeds size limit");
  }
  RejectCanary(out.data(), out.size());
  io_detail::AtomicPublishAt(dir.fd, abs.filename().string(), out.data(), out.size());
}

// ---- TSV2 record layout & TSI2 commit index ----------------------------------------------------

struct Tsv2Layout {
  uint64_t taps_bytes = 0;
  uint64_t dct_bytes = 0;
  uint64_t total_bytes = 0;
};

struct Tsv2Geometry {
  uint32_t layers = 0;    // L
  uint32_t batch = 1;     // B (must be 1)
  uint32_t streams = 1;   // H
  uint32_t length = 0;    // N (either seq - start, or full seq when caller supplies full taps)
  uint32_t channels = 0;  // C
};

struct Tsv2IndexEntry {
  uint32_t file_num = 0;
  uint64_t offset = 0;
  uint64_t size = 0;
  uint32_t crc32c = 0;
  bool operator==(const Tsv2IndexEntry&) const = default;
};

struct Tsv2RecordMeta {
  uint32_t layers = 0;
  uint32_t batch = 1;
  uint32_t streams = 0;
  uint32_t length = 0;
  uint32_t channels = 0;
  uint32_t start = 0;
  uint32_t window = 0;
  bool operator==(const Tsv2RecordMeta&) const = default;
};

struct Tsv2Frame {
  Dct3Trace trace;
  std::vector<uint16_t> taps_bf16;  // row-major [L, 1, H, N, C] LE BF16 bits
  uint32_t layers = 0;
  uint32_t batch = 1;
  uint32_t streams = 0;
  uint32_t length = 0;
  uint32_t channels = 0;
  uint32_t start = 0;
  uint32_t window = 0;
};

inline Tsv2Layout ComputeTsv2Layout(uint32_t seq, uint32_t first_sup, uint32_t start, uint32_t window,
                                    uint32_t L, uint32_t B, uint32_t H, uint32_t N, uint32_t C) {
  const uint32_t expected_start = first_sup > window ? (first_sup - window) : 0u;
  if (!(first_sup < seq && seq <= kMaxTokens && window >= 1 && window <= kMaxTokens &&
        start == expected_start && N == seq - start && B == 1 && L > 0 && H > 0 && C > 0)) {
    throw std::invalid_argument("Invalid TSV2 span or geometry");
  }
  uint64_t elems = io_detail::CheckedMulU64(L, H, "taps elements");
  elems = io_detail::CheckedMulU64(elems, N, "taps elements");
  elems = io_detail::CheckedMulU64(elems, C, "taps elements");
  const uint64_t taps_bytes = io_detail::CheckedMulU64(elems, 2u, "taps bytes");
  const uint64_t dct_bytes = kDct3Magic.size() + kDct3HeaderBytes + uint64_t{5} * seq;
  const uint64_t raw = io_detail::CheckedAddU64(kTsv2HeaderBytes, taps_bytes, "record size");
  const uint64_t unaligned = io_detail::CheckedAddU64(raw, dct_bytes, "record size");
  if (unaligned > kDefaultSegmentCapBytes) throw std::invalid_argument("TSV2 record exceeds 4 GiB");
  const uint64_t total = Align64(unaligned);
  if (total > kDefaultSegmentCapBytes) throw std::invalid_argument("TSV2 record exceeds 4 GiB");
  return {taps_bytes, dct_bytes, total};
}

inline std::vector<uint8_t> PackTsi2Index(std::span<const Tsv2IndexEntry> entries) {
  const size_t body_bytes = kTsi2Magic.size() + entries.size() * kTsi2RowBytes;
  if (body_bytes + 4u > kMaxIndexBytes) throw std::runtime_error("Full TSV2 index");
  std::vector<uint8_t> out(body_bytes + 4u);
  std::memcpy(out.data(), kTsi2Magic.data(), kTsi2Magic.size());
  for (size_t i = 0; i < entries.size(); ++i) {
    uint8_t* row = out.data() + kTsi2Magic.size() + i * kTsi2RowBytes;
    PutLe32(row + 0, entries[i].file_num);
    PutLe64(row + 4, entries[i].offset);
    PutLe64(row + 12, entries[i].size);
    PutLe32(row + 20, entries[i].crc32c);
  }
  const uint32_t crc = Crc32c(out.data(), body_bytes);
  PutLe32(out.data() + body_bytes, crc);
  return out;
}

inline std::vector<Tsv2IndexEntry> UnpackTsi2Index(std::span<const uint8_t> data) {
  if (data.size() > kMaxIndexBytes) throw std::invalid_argument("Oversized TSV2 index");
  RejectCanary(data.data(), data.size());
  if (data.size() < kTsi2Magic.size() + 4u ||
      std::memcmp(data.data(), kTsi2Magic.data(), kTsi2Magic.size()) != 0 ||
      ((data.size() - kTsi2Magic.size() - 4u) % kTsi2RowBytes) != 0) {
    throw std::invalid_argument("Invalid TSV2 index");
  }
  const size_t payload_len = data.size() - 4u;
  const uint32_t expected_crc = GetLe32(data.data() + payload_len);
  if (Crc32c(data.data(), payload_len) != expected_crc) {
    throw std::invalid_argument("Invalid TSV2 index");
  }
  const size_t nrows = (payload_len - kTsi2Magic.size()) / kTsi2RowBytes;
  std::vector<Tsv2IndexEntry> out;
  out.reserve(nrows);
  uint32_t number = 0;
  uint64_t end = 0;
  for (size_t i = 0; i < nrows; ++i) {
    const uint8_t* row = data.data() + kTsi2Magic.size() + i * kTsi2RowBytes;
    const Tsv2IndexEntry e{GetLe32(row + 0), GetLe64(row + 4), GetLe64(row + 12), GetLe32(row + 20)};
    if (e.file_num == number + 1u && end > 0) {
      ++number;
      end = 0;
    }
    const uint64_t next_end = io_detail::CheckedAddU64(end, e.size, "index end");
    const uint64_t entry_end = io_detail::CheckedAddU64(e.offset, e.size, "entry end");
    if (e.file_num != number || entry_end != next_end || next_end > kDefaultSegmentCapBytes ||
        e.size < kMinTsv2RecordBytes || (e.size % kTsv2AlignBytes) != 0) {
      throw std::invalid_argument("Invalid TSV2 index range");
    }
    end = next_end;
    out.push_back(e);
  }
  return out;
}

namespace tsv2_detail {

struct ParsedHeader {
  uint64_t total_bytes = 0;
  uint32_t seq = 0, first_sup = 0, start = 0, window = 0;
  uint32_t L = 0, B = 0, H = 0, N = 0, C = 0;
  uint32_t crc32c = 0;
  Tsv2Layout layout{};
};

inline ParsedHeader ParseAndCheckHeader(const std::array<uint8_t, kTsv2HeaderBytes>& head,
                                        const Tsv2IndexEntry& entry) {
  if (std::memcmp(head.data(), kTsv2Magic.data(), 4) != 0 ||
      std::memcmp(head.data() + 4, kTsv2Pub1.data(), 4) != 0) {
    throw std::invalid_argument("Invalid TSV2 header");
  }
  for (size_t i = 52; i < 60; ++i) {
    if (head[i] != 0) throw std::invalid_argument("Invalid TSV2 header");
  }
  ParsedHeader h;
  h.total_bytes = GetLe64(head.data() + 8);
  h.seq = GetLe32(head.data() + 16);
  h.first_sup = GetLe32(head.data() + 20);
  h.start = GetLe32(head.data() + 24);
  h.window = GetLe32(head.data() + 28);
  h.L = GetLe32(head.data() + 32);
  h.B = GetLe32(head.data() + 36);
  h.H = GetLe32(head.data() + 40);
  h.N = GetLe32(head.data() + 44);
  h.C = GetLe32(head.data() + 48);
  h.crc32c = GetLe32(head.data() + 60);
  h.layout = ComputeTsv2Layout(h.seq, h.first_sup, h.start, h.window, h.L, h.B, h.H, h.N, h.C);
  if (h.total_bytes != h.layout.total_bytes || h.total_bytes != entry.size || h.crc32c != entry.crc32c) {
    throw std::invalid_argument("Invalid TSV2 header");
  }
  return h;
}

inline std::vector<uint8_t> ReadIndexBytes(int dir_fd) {
  auto fd = io_detail::OpenRegularAt(dir_fd, "index.tsi2", /*writable=*/false);
  const uint64_t size = io_detail::FileSize(fd.fd);
  if (size > kMaxIndexBytes) throw std::invalid_argument("Oversized TSV2 index");
  std::vector<uint8_t> data(static_cast<size_t>(size));
  io_detail::ReadExactAt(fd.fd, data.data(), data.size(), 0);
  return data;
}

inline std::string Sha256BytesHex(std::span<const uint8_t> data) {
  crucible::Sha256 sha;
  sha.Update(data.data(), data.size());
  return sha.HexDigest();
}

inline bool HasAnyTsv2Segment(int dir_fd) {
  io_detail::ScopedFd scan_fd(::openat(dir_fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC));
  if (!scan_fd) io_detail::ThrowErrno("openat(.)");
  DIR* dir = ::fdopendir(scan_fd.fd);
  if (!dir) io_detail::ThrowErrno("fdopendir");
  scan_fd.fd = -1;  // ownership transferred to DIR*
  struct DirGuard {
    DIR* d;
    ~DirGuard() {
      if (d) ::closedir(d);
    }
  } guard{dir};
  for (;;) {
    errno = 0;
    const struct dirent* ent = ::readdir(dir);
    if (!ent) {
      if (errno != 0) io_detail::ThrowErrno("readdir");
      return false;
    }
    const std::string_view name(ent->d_name);
    if (name.size() > 5u && name.ends_with(".tsv2")) return true;
  }
}

inline bool ExistsAtNoFollow(int dir_fd, const std::string& name, struct stat* out_st = nullptr) {
  struct stat st {};
  if (::fstatat(dir_fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0) {
    if (out_st) *out_st = st;
    return true;
  }
  if (errno == ENOENT) return false;
  io_detail::ThrowErrno("fstatat");
  return false;
}

}  // namespace tsv2_detail

// ---- Read / verify helpers (for interop tests and --resume scanning) ---------------------------

inline std::vector<Tsv2IndexEntry> ReadTsi2Index(const std::filesystem::path& folder,
                                                 std::string* out_identity_sha256 = nullptr) {
  auto dir = io_detail::OpenDirNoFollow(folder, /*create=*/false);
  const auto data = tsv2_detail::ReadIndexBytes(dir.fd);
  if (out_identity_sha256) *out_identity_sha256 = tsv2_detail::Sha256BytesHex(data);
  return UnpackTsi2Index(data);
}

inline Dct3Trace ReadTsv2TraceOnly(const std::filesystem::path& folder, const Tsv2IndexEntry& entry,
                                   Tsv2RecordMeta* out_meta = nullptr) {
  auto dir = io_detail::OpenDirNoFollow(folder, /*create=*/false);
  auto fd = io_detail::OpenRegularAt(dir.fd, io_detail::SegmentFileName(entry.file_num), /*writable=*/false);
  if (io_detail::FileSize(fd.fd) < io_detail::CheckedAddU64(entry.offset, entry.size, "entry end")) {
    throw std::runtime_error("Truncated committed data");
  }
  std::array<uint8_t, kTsv2HeaderBytes> head{};
  io_detail::ReadExactAt(fd.fd, head.data(), head.size(), entry.offset);
  const auto h = tsv2_detail::ParseAndCheckHeader(head, entry);
  const size_t tail_bytes = static_cast<size_t>(h.total_bytes - kTsv2HeaderBytes - h.layout.taps_bytes);
  std::vector<uint8_t> tail(tail_bytes);
  io_detail::ReadExactAt(fd.fd, tail.data(), tail.size(), entry.offset + kTsv2HeaderBytes + h.layout.taps_bytes);
  RejectCanary(tail.data(), tail.size());
  for (size_t i = static_cast<size_t>(h.layout.dct_bytes); i < tail.size(); ++i) {
    if (tail[i] != 0) throw std::invalid_argument("Invalid TSV2 padding");
  }
  Dct3Trace trace = DecodeDct3Record(std::span<const uint8_t>(tail.data(), static_cast<size_t>(h.layout.dct_bytes)));
  if (trace.TokenCount() != h.seq || !trace.HasTargets() || trace.FirstSupervised() != h.first_sup) {
    throw std::invalid_argument("TSV2 span differs from trace");
  }
  if (out_meta) *out_meta = Tsv2RecordMeta{h.L, h.B, h.H, h.N, h.C, h.start, h.window};
  return trace;
}

inline Tsv2Frame ReadTsv2Record(const std::filesystem::path& folder, const Tsv2IndexEntry& entry,
                                bool advise_dontneed = true) {
  auto dir = io_detail::OpenDirNoFollow(folder, /*create=*/false);
  auto fd = io_detail::OpenRegularAt(dir.fd, io_detail::SegmentFileName(entry.file_num), /*writable=*/false);
  if (io_detail::FileSize(fd.fd) < io_detail::CheckedAddU64(entry.offset, entry.size, "entry end")) {
    throw std::runtime_error("Truncated committed data");
  }
  std::array<uint8_t, kTsv2HeaderBytes> head{};
  io_detail::ReadExactAt(fd.fd, head.data(), head.size(), entry.offset);
  const auto h = tsv2_detail::ParseAndCheckHeader(head, entry);
  std::vector<uint16_t> taps(static_cast<size_t>(h.layout.taps_bytes / 2u));
  const auto* taps_raw = reinterpret_cast<const uint8_t*>(taps.data());
  io_detail::ReadExactAt(fd.fd, reinterpret_cast<uint8_t*>(taps.data()), static_cast<size_t>(h.layout.taps_bytes),
                         entry.offset + kTsv2HeaderBytes);
  RejectCanary(taps_raw, static_cast<size_t>(h.layout.taps_bytes));
  const size_t tail_bytes = static_cast<size_t>(h.total_bytes - kTsv2HeaderBytes - h.layout.taps_bytes);
  std::vector<uint8_t> tail(tail_bytes);
  io_detail::ReadExactAt(fd.fd, tail.data(), tail.size(), entry.offset + kTsv2HeaderBytes + h.layout.taps_bytes);
  RejectCanary(tail.data(), tail.size());
  auto zero_head = head;
  PutLe32(zero_head.data() + 60, 0u);
  uint32_t crc = Crc32c(zero_head.data(), zero_head.size(), 0u);
  crc = Crc32c(taps_raw, static_cast<size_t>(h.layout.taps_bytes), crc);
  crc = Crc32c(tail.data(), tail.size(), crc);
  if (crc != h.crc32c) throw std::invalid_argument("Invalid TSV2 CRC32C");
  for (size_t i = static_cast<size_t>(h.layout.dct_bytes); i < tail.size(); ++i) {
    if (tail[i] != 0) throw std::invalid_argument("Invalid TSV2 padding");
  }
  Dct3Trace trace = DecodeDct3Record(std::span<const uint8_t>(tail.data(), static_cast<size_t>(h.layout.dct_bytes)));
  if (trace.TokenCount() != h.seq || !trace.HasTargets() || trace.FirstSupervised() != h.first_sup) {
    throw std::invalid_argument("TSV2 span differs from trace");
  }
  if (advise_dontneed) io_detail::AdviseDontNeed(fd.fd, entry.offset, entry.size);
  return Tsv2Frame{std::move(trace), std::move(taps), h.L, h.B, h.H, h.N, h.C, h.start, h.window};
}

// ---- TapSegmentWriter --------------------------------------------------------------------------

struct TapSegmentWriterOptions {
  uint64_t max_segment_bytes = kDefaultSegmentCapBytes;  // (0, 4 GiB]
  uint64_t max_store_bytes = 0;                          // 0 = unlimited
  size_t max_index_bytes = kMaxIndexBytes;               // [12, 64 MiB]
  size_t sync_group_records = 1;                         // >= 1 (1 = sync every record)
  uint64_t sync_group_bytes = uint64_t{64} << 20;        // flush when pending bytes reach threshold
  bool advise_dontneed = true;
};

struct TapSegmentWriterStats {
  uint64_t records_appended = 0;
  uint64_t records_committed = 0;
  uint64_t fdatasync_calls = 0;
  uint64_t index_publishes = 0;
  uint64_t committed_segment_bytes = 0;
  uint64_t pending_segment_bytes = 0;
};

class TapSegmentWriter {
 public:
  explicit TapSegmentWriter(std::filesystem::path folder, TapSegmentWriterOptions options = {})
      : folder_(std::filesystem::absolute(std::move(folder)).lexically_normal()), options_(options) {
    if (options_.max_segment_bytes == 0 || options_.max_segment_bytes > kDefaultSegmentCapBytes) {
      throw std::invalid_argument("Invalid segment size limit");
    }
    if (options_.max_index_bytes < kTsi2Magic.size() + 4u || options_.max_index_bytes > kMaxIndexBytes) {
      throw std::invalid_argument("Invalid TSV2 index size limit");
    }
    if (options_.sync_group_records == 0) {
      throw std::invalid_argument("sync_group_records must be >= 1");
    }
    dir_fd_ = io_detail::OpenDirNoFollow(folder_, /*create=*/true);
    io_detail::ScopedFlock lock(dir_fd_.fd);
    if (!tsv2_detail::ExistsAtNoFollow(dir_fd_.fd, "index.tsi2")) {
      if (tsv2_detail::HasAnyTsv2Segment(dir_fd_.fd)) {
        throw std::runtime_error("Missing TSV2 commit index");
      }
      PublishIndexLocked({});
    } else {
      // The process that renamed this index can be killed before its fsync of the folder.
      io_detail::FsyncRetry(dir_fd_.fd);
    }
    RefreshLocked();
  }

  ~TapSegmentWriter() { active_seg_fd_.Close(); }
  TapSegmentWriter(const TapSegmentWriter&) = delete;
  TapSegmentWriter& operator=(const TapSegmentWriter&) = delete;

  const std::filesystem::path& Folder() const noexcept { return folder_; }
  const std::vector<Tsv2IndexEntry>& CommittedEntries() const noexcept { return committed_; }
  size_t PendingCount() const noexcept { return pending_.size(); }
  const std::string& IndexIdentity() const noexcept { return committed_identity_; }
  TapSegmentWriterStats Stats() const noexcept { return stats_; }

  // Drops the buffered records, truncates uncommitted tail bytes on the final committed segment, and removes an orphan
  // uncommitted segment and the staging file of a killed index publish. Then each record in CommittedEntries() is durable.
  // A flush can throw after its index got its name. Its records are then committed: read CommittedEntries() before a retry.
  void Recover() {
    io_detail::ScopedFlock lock(dir_fd_.fd);
    active_seg_fd_.Close();
    pending_.clear();
    stats_.pending_segment_bytes = 0;
    RefreshLocked();
    uint32_t next_orphan = 0;
    if (!committed_.empty()) {
      SealCommittedSegmentLocked(committed_.back());
      next_orphan = committed_.back().file_num + 1u;
    }
    RemoveOrphanSegmentLocked(next_orphan);
    RemoveIndexStagingLocked();
    io_detail::FsyncRetry(dir_fd_.fd);
    needs_recover_ = false;
  }

  // Flushes buffered pending records in one grouped fdatasync + posix_fadvise + atomic index.tsi2 publish.
  // After a flush that throws, Append, Flush and Close throw until Recover() has read the store again.
  void Flush() {
    io_detail::ScopedFlock lock(dir_fd_.fd);
    RequireRecoveredLocked();
    if (pending_.empty()) return;
    FlushLocked();
  }

  // Flushes any buffered records and closes open segment descriptors.
  void Close() {
    Flush();
    active_seg_fd_.Close();
  }

  // Appends one public trace and LBHNC BF16 taps (length N == seq - start, or full seq which is sliced to [start, seq)).
  Tsv2IndexEntry Append(const Dct3Trace& trace, std::span<const uint16_t> taps_bf16,
                        const Tsv2Geometry& geom, uint32_t window = 2048) {
    PreparedRecord rec = PrepareRecord(trace, taps_bf16, geom, window);
    io_detail::ScopedFlock lock(dir_fd_.fd);
    RequireRecoveredLocked();
    if (pending_.empty()) {
      RefreshLocked();
    } else {
      VerifyUnchangedIndexLocked();
      VerifyBufferedEndLocked();
    }
    if (WouldExceedBudget(rec.total_bytes)) {
      if (!pending_.empty()) FlushLocked();
      throw StoreBudgetExceededError("TSV2 store exceeds max_store_bytes budget");
    }
    const size_t next_count = committed_.size() + pending_.size() + 1u;
    if (kTsi2Magic.size() + next_count * kTsi2RowBytes + 4u > options_.max_index_bytes) {
      if (!pending_.empty()) FlushLocked();
      throw std::runtime_error("Full TSV2 index");
    }
    const auto [seg_num, offset] = NextSlotLocked(rec.total_bytes);
    WritePreparedLocked(rec, seg_num, offset);
    const Tsv2IndexEntry entry{seg_num, offset, rec.total_bytes, rec.crc32c};
    pending_.push_back({entry, rec.head});
    ++stats_.records_appended;
    stats_.pending_segment_bytes += entry.size;
    if (pending_.size() >= options_.sync_group_records ||
        (options_.sync_group_bytes > 0 && stats_.pending_segment_bytes >= options_.sync_group_bytes)) {
      FlushLocked();
    }
    return entry;
  }

 private:
  struct PreparedRecord {
    std::array<uint8_t, kTsv2HeaderBytes> head{};
    std::vector<uint8_t> dct_tail;
    std::vector<uint8_t> pad_zeros;
    std::span<const uint16_t> taps_src;
    uint32_t L = 0, H = 0, N = 0, N_src = 0, C = 0, start = 0;
    uint64_t taps_bytes = 0;
    uint64_t total_bytes = 0;
    uint32_t crc32c = 0;
  };

  struct BufferedRecord {
    Tsv2IndexEntry entry;
    std::array<uint8_t, kTsv2HeaderBytes> head{};
  };

  PreparedRecord PrepareRecord(const Dct3Trace& trace, std::span<const uint16_t> taps_bf16,
                               const Tsv2Geometry& geom, uint32_t window) const {
    dct_detail::ValidateTrace(trace);
    if (!trace.HasTargets()) throw std::invalid_argument("TSV2 needs a supervised target after the seed");
    const uint32_t seq = trace.TokenCount();
    const uint32_t first_sup = trace.FirstSupervised();
    const uint32_t start = first_sup > window ? (first_sup - window) : 0u;
    const uint32_t N = seq - start;
    if (geom.length != N && geom.length != seq) {
      throw std::invalid_argument("Invalid TSV2 span or geometry");
    }
    const Tsv2Layout layout =
        ComputeTsv2Layout(seq, first_sup, start, window, geom.layers, geom.batch, geom.streams, N, geom.channels);
    if (layout.total_bytes > options_.max_segment_bytes) {
      throw std::invalid_argument("Record exceeds the segment cap");
    }
    const uint64_t expected_src_elems = io_detail::CheckedMulU64(
        io_detail::CheckedMulU64(geom.layers, geom.streams, "taps"),
        io_detail::CheckedMulU64(geom.length, geom.channels, "taps"), "taps");
    if (taps_bf16.size() != expected_src_elems) {
      throw std::invalid_argument("Tap buffer size differs from LBHNC geometry");
    }

    PreparedRecord rec;
    rec.L = geom.layers;
    rec.H = geom.streams;
    rec.N = N;
    rec.N_src = geom.length;
    rec.C = geom.channels;
    rec.start = (geom.length == seq) ? start : 0u;
    rec.taps_src = taps_bf16;
    rec.taps_bytes = layout.taps_bytes;
    rec.total_bytes = layout.total_bytes;
    rec.dct_tail = EncodeDct3Record(trace);
    const size_t pad = static_cast<size_t>(layout.total_bytes - kTsv2HeaderBytes - layout.taps_bytes - layout.dct_bytes);
    rec.pad_zeros.assign(pad, 0u);

    std::memcpy(rec.head.data(), kTsv2Magic.data(), 4);
    std::memcpy(rec.head.data() + 4, kTsv2Pub1.data(), 4);
    PutLe64(rec.head.data() + 8, layout.total_bytes);
    PutLe32(rec.head.data() + 16, seq);
    PutLe32(rec.head.data() + 20, first_sup);
    PutLe32(rec.head.data() + 24, start);
    PutLe32(rec.head.data() + 28, window);
    PutLe32(rec.head.data() + 32, geom.layers);
    PutLe32(rec.head.data() + 36, geom.batch);
    PutLe32(rec.head.data() + 40, geom.streams);
    PutLe32(rec.head.data() + 44, N);
    PutLe32(rec.head.data() + 48, geom.channels);
    std::memset(rec.head.data() + 52, 0, 12);  // 8 reserved bytes + zeroed CRC32C field

    rec.crc32c = ComputeAndScanTapsCrc(rec);
    PutLe32(rec.head.data() + 60, rec.crc32c);
    return rec;
  }

  static uint32_t ComputeAndScanTapsCrc(const PreparedRecord& rec) {
    uint32_t crc = Crc32c(rec.head.data(), rec.head.size(), 0u);
    const size_t overlap = CaptureCanary().size() - 1u;
    std::vector<uint8_t> boundary;
    const size_t slice_bytes = static_cast<size_t>(rec.N) * static_cast<size_t>(rec.C) * 2u;
    if (rec.start == 0 && rec.N_src == rec.N) {
      const auto* raw = reinterpret_cast<const uint8_t*>(rec.taps_src.data());
      RejectCanary(raw, static_cast<size_t>(rec.taps_bytes));
      crc = Crc32c(raw, static_cast<size_t>(rec.taps_bytes), crc);
    } else {
      const size_t slices = static_cast<size_t>(rec.L) * static_cast<size_t>(rec.H);
      for (size_t s = 0; s < slices; ++s) {
        const size_t elem_off = (s * static_cast<size_t>(rec.N_src) + rec.start) * static_cast<size_t>(rec.C);
        const auto* raw = reinterpret_cast<const uint8_t*>(rec.taps_src.data() + elem_off);
        if (slice_bytes >= overlap) {
          RejectCanary(raw, slice_bytes);
          if (!boundary.empty()) {
            std::vector<uint8_t> seam(boundary);
            seam.insert(seam.end(), raw, raw + overlap);
            RejectCanary(seam.data(), seam.size());
          }
          boundary.assign(raw + (slice_bytes - overlap), raw + slice_bytes);
        } else {
          boundary.insert(boundary.end(), raw, raw + slice_bytes);
          RejectCanary(boundary.data(), boundary.size());
          if (boundary.size() > overlap) {
            boundary.erase(boundary.begin(), boundary.end() - static_cast<ptrdiff_t>(overlap));
          }
        }
        crc = Crc32c(raw, slice_bytes, crc);
      }
    }
    crc = Crc32c(rec.dct_tail.data(), rec.dct_tail.size(), crc);
    crc = Crc32c(rec.pad_zeros.data(), rec.pad_zeros.size(), crc);
    return crc;
  }

  bool WouldExceedBudget(uint64_t next_record_bytes) const noexcept {
    if (options_.max_store_bytes == 0) return false;
    const uint64_t data_used = stats_.committed_segment_bytes + stats_.pending_segment_bytes;
    const uint64_t next_index = kTsi2Magic.size() + (committed_.size() + pending_.size() + 1u) * kTsi2RowBytes + 4u;
    if (next_record_bytes > options_.max_store_bytes || next_index > options_.max_store_bytes) return true;
    return data_used > options_.max_store_bytes - next_record_bytes ||
           data_used + next_record_bytes > options_.max_store_bytes - next_index;
  }

  std::pair<uint32_t, uint64_t> NextSlotLocked(uint64_t record_size) {
    uint32_t number = 0;
    uint64_t end = 0;
    if (!pending_.empty()) {
      const Tsv2IndexEntry& last = pending_.back().entry;
      number = last.file_num;
      end = last.offset + last.size;
    } else if (!committed_.empty()) {
      number = committed_.back().file_num;
      end = committed_.back().offset + committed_.back().size;
    }
    if (end + record_size > options_.max_segment_bytes) {
      if (!pending_.empty()) FlushLocked();
      return {number + 1u, 0u};
    }
    return {number, end};
  }

  // Recover() of another writer removes a segment without committed records, and a new file can take its name. The link count does
  // not show this when a backup has a hard link to the old file.
  bool ActiveSegmentIsInStoreLocked() const {
    struct stat open_file {}, named_file {};
    if (::fstat(active_seg_fd_.fd, &open_file) != 0) io_detail::ThrowErrno("fstat");
    return tsv2_detail::ExistsAtNoFollow(dir_fd_.fd, io_detail::SegmentFileName(active_seg_num_), &named_file) &&
           open_file.st_dev == named_file.st_dev && open_file.st_ino == named_file.st_ino;
  }

  void EnsureActiveSegmentLocked(uint32_t seg_num) {
    if (active_seg_fd_ && active_seg_num_ == seg_num && ActiveSegmentIsInStoreLocked()) return;
    active_seg_fd_.Close();
    active_seg_fd_ = io_detail::OpenRegularAt(dir_fd_.fd, io_detail::SegmentFileName(seg_num), /*writable=*/true);
    active_seg_num_ = seg_num;
  }

  void WritePreparedLocked(const PreparedRecord& rec, uint32_t seg_num, uint64_t offset) {
    EnsureActiveSegmentLocked(seg_num);
    const uint64_t cur_size = io_detail::FileSize(active_seg_fd_.fd);
    if (cur_size < offset) throw std::runtime_error("Truncated committed data");
    // Cut the old tail first. A kill in the write then leaves a short file, and never a new header in front of old bytes that
    // the other checks take for a complete record.
    if (cur_size > offset) io_detail::FtruncateRetry(active_seg_fd_.fd, offset);
    try {
      WriteRecordBytes(rec, offset);
    } catch (...) {
      // The buffered records in front stay good for a flush, so no part of this record can stay behind them. When this
      // truncate also fails, VerifyBufferedEndLocked refuses the group.
      while (::ftruncate(active_seg_fd_.fd, static_cast<off_t>(offset)) != 0 && errno == EINTR) {
      }
      throw;
    }
  }

  void WriteRecordBytes(const PreparedRecord& rec, uint64_t offset) const {
    uint64_t pos = offset;
    io_detail::WriteAllAt(active_seg_fd_.fd, rec.head.data(), rec.head.size(), pos);
    pos += rec.head.size();
    if (rec.start == 0 && rec.N_src == rec.N) {
      io_detail::WriteAllAt(active_seg_fd_.fd, reinterpret_cast<const uint8_t*>(rec.taps_src.data()),
                            static_cast<size_t>(rec.taps_bytes), pos);
      pos += rec.taps_bytes;
    } else {
      const size_t slices = static_cast<size_t>(rec.L) * static_cast<size_t>(rec.H);
      const size_t slice_bytes = static_cast<size_t>(rec.N) * static_cast<size_t>(rec.C) * 2u;
      for (size_t s = 0; s < slices; ++s) {
        const size_t elem_off = (s * static_cast<size_t>(rec.N_src) + rec.start) * static_cast<size_t>(rec.C);
        io_detail::WriteAllAt(active_seg_fd_.fd,
                              reinterpret_cast<const uint8_t*>(rec.taps_src.data() + elem_off), slice_bytes, pos);
        pos += slice_bytes;
      }
    }
    io_detail::WriteAllAt(active_seg_fd_.fd, rec.dct_tail.data(), rec.dct_tail.size(), pos);
    pos += rec.dct_tail.size();
    if (!rec.pad_zeros.empty()) {
      io_detail::WriteAllAt(active_seg_fd_.fd, rec.pad_zeros.data(), rec.pad_zeros.size(), pos);
    }
  }

  void FlushLocked() {
    if (pending_.empty()) return;
    // A failed fdatasync drops the data, and the next one gives no error. A failed publish can have renamed the index. So a
    // second try can commit lost data, or a record two times: only Recover() goes on from here.
    needs_recover_ = true;
    VerifyUnchangedIndexLocked();
    VerifyBufferedEndLocked();
    VerifyBufferedHeadersLocked();
    const uint64_t first_off = pending_.front().entry.offset;
    const uint64_t total_len = (pending_.back().entry.offset + pending_.back().entry.size) - first_off;
    // The first flush of a segment seals the one before it. An earlier seal is not sufficient: a smaller record of another
    // writer can still go to the end of that segment while this group waits.
    if (first_off == 0 && !committed_.empty()) SealCommittedSegmentLocked(committed_.back());
    io_detail::FdatasyncRetry(active_seg_fd_.fd);
    ++stats_.fdatasync_calls;
    if (options_.advise_dontneed) io_detail::AdviseDontNeed(active_seg_fd_.fd, first_off, total_len);
    if (first_off == 0) io_detail::FsyncRetry(dir_fd_.fd);
    std::vector<Tsv2IndexEntry> next_entries;
    next_entries.reserve(committed_.size() + pending_.size());
    next_entries.insert(next_entries.end(), committed_.begin(), committed_.end());
    for (const BufferedRecord& rec : pending_) next_entries.push_back(rec.entry);
    PublishIndexLocked(next_entries);
    stats_.records_committed += pending_.size();
    pending_.clear();
    stats_.pending_segment_bytes = 0;
    RefreshLocked();
    needs_recover_ = false;
  }

  // The lock covers each index publish, so one staging name is sufficient. A killed publish then leaves at most one file.
  void PublishIndexLocked(std::span<const Tsv2IndexEntry> entries) {
    const std::vector<uint8_t> raw = PackTsi2Index(entries);
    RemoveIndexStagingLocked();
    io_detail::AtomicPublishAt(dir_fd_.fd, "index.tsi2", raw.data(), raw.size(), kIndexStagingName);
    ++stats_.index_publishes;
  }

  void RemoveIndexStagingLocked() {
    if (::unlinkat(dir_fd_.fd, kIndexStagingName, 0) != 0 && errno != ENOENT) io_detail::ThrowErrno("unlinkat(staging)");
  }

  void RequireRecoveredLocked() const {
    if (needs_recover_) throw std::runtime_error("The last TSV2 flush failed: call Recover()");
  }

  void RefreshLocked() {
    const std::vector<uint8_t> data = tsv2_detail::ReadIndexBytes(dir_fd_.fd);
    committed_ = UnpackTsi2Index(data);
    committed_identity_ = tsv2_detail::Sha256BytesHex(data);
    uint64_t total = 0;
    for (const auto& e : committed_) total += e.size;
    stats_.committed_segment_bytes = total;
  }

  void VerifyUnchangedIndexLocked() const {
    const std::vector<uint8_t> data = tsv2_detail::ReadIndexBytes(dir_fd_.fd);
    if (tsv2_detail::Sha256BytesHex(data) != committed_identity_) {
      throw std::runtime_error("Changed TSV2 index during buffered write");
    }
  }

  // Another writer can take the lock between two calls. It writes from the start of the buffered group, or it removes their
  // segment. Each case changes the file behind the name, its end or a header of the group.
  void VerifyBufferedEndLocked() const {
    const Tsv2IndexEntry& last = pending_.back().entry;
    if (!ActiveSegmentIsInStoreLocked() ||
        io_detail::FileSize(active_seg_fd_.fd) != last.offset + last.size) {
      throw std::runtime_error("Buffered TSV2 records changed: another writer uses this store");
    }
  }

  void VerifyBufferedHeadersLocked() const {
    std::array<uint8_t, kTsv2HeaderBytes> head{};
    for (const BufferedRecord& rec : pending_) {
      io_detail::ReadExactAt(active_seg_fd_.fd, head.data(), head.size(), rec.entry.offset);
      if (head != rec.head) throw std::runtime_error("Buffered TSV2 records changed: another writer uses this store");
    }
  }

  void SealCommittedSegmentLocked(const Tsv2IndexEntry& last) {
    const uint64_t end = last.offset + last.size;
    auto fd = io_detail::OpenRegularAt(dir_fd_.fd, io_detail::SegmentFileName(last.file_num), /*writable=*/true);
    const uint64_t size = io_detail::FileSize(fd.fd);
    if (size < end) throw std::runtime_error("Truncated committed record");
    if (size > end) io_detail::FtruncateRetry(fd.fd, end);
    // An earlier cut of this tail can wait for its sync: a write cuts first and can fail, and a sync can fail. After a power loss
    // the tail would be there again, and nobody cuts a segment that is not the last one.
    io_detail::FdatasyncRetry(fd.fd);
    ++stats_.fdatasync_calls;
  }

  void RemoveOrphanSegmentLocked(uint32_t seg_num) {
    const std::string name = io_detail::SegmentFileName(seg_num);
    struct stat st {};
    if (!tsv2_detail::ExistsAtNoFollow(dir_fd_.fd, name, &st)) return;
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument("Expected a regular file");
    if (::unlinkat(dir_fd_.fd, name.c_str(), 0) != 0) io_detail::ThrowErrno("unlinkat(orphan)");
  }

  static constexpr const char* kIndexStagingName = ".pending-index.tsi2";

  std::filesystem::path folder_;
  TapSegmentWriterOptions options_{};
  io_detail::ScopedFd dir_fd_;
  io_detail::ScopedFd active_seg_fd_;
  uint32_t active_seg_num_ = 0;
  std::vector<Tsv2IndexEntry> committed_;
  std::vector<BufferedRecord> pending_;
  bool needs_recover_ = false;
  std::string committed_identity_;
  TapSegmentWriterStats stats_{};
};

}  // namespace crucible::spec_train
