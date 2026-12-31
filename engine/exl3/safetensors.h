// Bounded safetensors reader for sharded checkpoints (header parse + mmap).
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../runtime/fatal.h"
#include "run_on_threads.h"

namespace st {

// Limits of the index and of a shard header. They stop a damaged or hostile file before a large allocation.
inline constexpr size_t kMaxIndexBytes = size_t(64) << 20;
inline constexpr size_t kMaxHeaderBytes = size_t(100) << 20;
inline constexpr size_t kMaxNameBytes = 4096;
inline constexpr size_t kMaxDtypeBytes = 64;
inline constexpr size_t kMaxRank = 32;
inline constexpr size_t kMaxShardTensors = 1000000;

// The file name without its folder. A message never prints a folder: the file may be a draft sidecar in a
// private folder (leak guard, review item M5).
inline std::string BaseName(const std::string& path) { return path.substr(path.find_last_of('/') + 1); }

// A thread that reads headers ahead (Checkpoint::Prefetch) prints nothing and ends nothing: a refused shard is read again
// in its turn, and that read reports the error.
struct HeaderRefused : std::exception {};
inline thread_local bool reads_ahead = false;
class ReadsAheadScope {
 public:
  ReadsAheadScope() noexcept : before_(reads_ahead) { reads_ahead = true; }
  ~ReadsAheadScope() { reads_ahead = before_; }
  ReadsAheadScope(const ReadsAheadScope&) = delete;
  ReadsAheadScope& operator=(const ReadsAheadScope&) = delete;

 private:
  bool before_;
};

[[noreturn]] inline void Fail(const std::string& file, const std::string& tensor,
                             const std::string& reason) {
  if (reads_ahead) throw HeaderRefused{};
  // Exit 1 in the CLI, CRUCIBLE_E_ENGINE in a C ABI load (runtime/fatal.h).
  crucible::LoadFatal("checkpoint error: " + BaseName(file) + ", tensor " + (tensor.empty() ? "<header>" : tensor) +
                      ": " + reason + "; check or replace the checkpoint");
}

// The text of an errno value. Several threads can call this at the same time; strerror gives no such promise.
inline std::string ErrnoText(int error) { return std::system_category().message(error); }

// Owns one file descriptor.
class FdGuard {
 public:
  explicit FdGuard(int fd = -1) noexcept : fd_(fd) {}
  ~FdGuard() { if (fd_ >= 0) close(fd_); }
  FdGuard(FdGuard&& other) noexcept : fd_(other.Release()) {}
  FdGuard& operator=(FdGuard&& other) noexcept {
    FdGuard old(std::exchange(fd_, other.Release()));
    return *this;
  }
  int Get() const noexcept { return fd_; }
  int Release() noexcept { return std::exchange(fd_, -1); }

 private:
  int fd_;
};

// The content of a regular file of at most `limit` bytes, or nullopt with the cause in *reason (it never names the
// path). O_NONBLOCK: the open of a FIFO returns at once, and the type check refuses it. A link is followed, because a
// Hugging Face snapshot holds links.
inline std::optional<std::string> ReadRegularFileBounded(const std::string& path, size_t limit,
                                                         std::string* reason = nullptr) {
  const auto fail = [&](const std::string& why) -> std::optional<std::string> {
    if (reason) *reason = why;
    return std::nullopt;
  };
  const FdGuard fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
  struct stat sb{};
  if (fd.Get() < 0 || fstat(fd.Get(), &sb) != 0) return fail(ErrnoText(errno));
  if (!S_ISREG(sb.st_mode)) return fail("not a regular file");
  const std::string too_large = "larger than " + std::to_string(limit) + " bytes";
  if (sb.st_size < 0 || uint64_t(sb.st_size) > limit) return fail(too_large);
  std::string text(size_t(sb.st_size) + 1, '\0');  // the extra byte shows a file that grows during the read
  size_t at = 0;
  for (;;) {
    if (at > limit) return fail(too_large);
    if (at == text.size()) text.resize(std::min(limit + 1, 2 * text.size()));
    const ssize_t got = read(fd.Get(), text.data() + at, text.size() - at);
    if (got < 0 && errno == EINTR) continue;
    if (got < 0) return fail(ErrnoText(errno));
    if (got == 0) break;
    at += size_t(got);
  }
  text.resize(at);
  return text;
}

// One shard: a private read-only mapping, and a descriptor without readahead for the small reads. Both name one file.
class MappedShard {
 public:
  MappedShard(const uint8_t* base, size_t size, FdGuard read_fd) noexcept
      : base_(base), size_(size), read_fd_(std::move(read_fd)) {}
  MappedShard(MappedShard&& other) noexcept
      : base_(std::exchange(other.base_, nullptr)), size_(other.size_), read_fd_(std::move(other.read_fd_)) {}
  MappedShard& operator=(MappedShard&&) = delete;
  ~MappedShard() { if (base_) munmap(const_cast<uint8_t*>(base_), size_); }
  const uint8_t* base() const noexcept { return base_; }
  size_t size() const noexcept { return size_; }
  int read_fd() const noexcept { return read_fd_.Get(); }
  void DropPages() const noexcept {
    (void)madvise(const_cast<uint8_t*>(base_), size_, MADV_DONTNEED);
    (void)posix_fadvise(read_fd(), 0, 0, POSIX_FADV_DONTNEED);
  }

 private:
  const uint8_t* base_;
  size_t size_;
  FdGuard read_fd_;
};

struct TensorInfo {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;  // absolute file offsets
  std::string file;
};

class Scanner {
 public:
  explicit Scanner(std::string_view s, std::string file = "JSON", bool recover = false)
      : s_(s), file_(file), recover_(recover) {}
  void Tensor(const std::string& name) { tensor_ = name; }
  void Ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' ||
                            s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
  }
  bool Peek(char c) { Ws(); return i_ < s_.size() && s_[i_] == c; }
  void Expect(char c) {
    Ws();
    if (i_ == s_.size() || s_[i_] != c) Error(std::string("expected '") + c + "'");
    ++i_;
  }
  void Separator(char close) {
    if (Peek(close)) return;
    Expect(',');
    if (Peek(close)) Error("trailing comma");
  }
  void Finish() { Ws(); if (i_ != s_.size()) Error("trailing JSON data"); }
  std::string Str(size_t max_bytes = std::numeric_limits<size_t>::max()) {
    std::string out;
    ScanStr([&](std::string_view part) {
      if (part.size() > max_bytes - out.size()) Error("string exceeds " + std::to_string(max_bytes) + " bytes");
      out += part;
    });
    return out;
  }
  // Checks a string as Str does and allocates nothing.
  void SkipStr() { ScanStr([](std::string_view) {}); }
  int64_t Int() {
    Ws();
    const size_t start = i_;
    Number(false);
    int64_t value;
    const auto result = std::from_chars(s_.data() + start, s_.data() + i_, value);
    if (result.ec != std::errc{}) Error("integer overflow");
    return value;
  }
  uint64_t Uint() {
    Ws();
    const size_t start = i_;
    Number(false);
    uint64_t value;
    const auto result = std::from_chars(s_.data() + start, s_.data() + i_, value);
    if (result.ec != std::errc{}) Error("unsigned integer overflow or negative value");
    return value;
  }
  double Real() {
    Ws();
    const size_t start = i_;
    Number(true);
    double value;
    const auto result = std::from_chars(s_.data() + start, s_.data() + i_, value);
    if (result.ec != std::errc{}) Error("number overflow or invalid number");
    return value;
  }
  std::vector<int64_t> IntArray(size_t max_values = std::numeric_limits<size_t>::max()) {
    std::vector<int64_t> values;
    IntArray(values, max_values);
    return values;
  }
  // Puts the array in `values` in place of what it held.
  void IntArray(std::vector<int64_t>& values, size_t max_values) {
    values.clear();
    Expect('[');
    while (!Peek(']')) {
      if (values.size() == max_values) Error("array exceeds " + std::to_string(max_values) + " values");
      values.push_back(Int());
      Separator(']');
    }
    Expect(']');
  }
  void Skip(unsigned depth = 0) {
    if (depth > 64) Error("JSON nesting exceeds 64 levels");
    Ws();
    if (i_ == s_.size()) Error("missing JSON value");
    const char c = s_[i_];
    if (c == '"') { SkipStr(); return; }
    if (c == '{' || c == '[') {
      const char close = c == '{' ? '}' : ']';
      ++i_;
      while (!Peek(close)) {
        if (c == '{') { SkipStr(); Expect(':'); }
        Skip(depth + 1);
        Separator(close);
      }
      Expect(close);
    } else if (c == 't' || c == 'f' || c == 'n') {
      const std::string_view literal = c == 't' ? "true" : c == 'f' ? "false" : "null";
      if (s_.substr(i_, literal.size()) != literal) Error("invalid JSON literal");
      i_ += literal.size();
    } else Number(true);
  }
  size_t pos() const { return i_; }

 private:
  [[noreturn]] void Error(const std::string& reason) const {
    const std::string message = reason + " at JSON byte " + std::to_string(i_);
    if (recover_) throw std::runtime_error(message);
    Fail(file_, tensor_, message);
  }
  bool Digit() const { return i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9'; }
  void Digits() { if (!Digit()) Error("expected digit"); while (Digit()) ++i_; }
  void Number(bool fractional) {
    if (i_ < s_.size() && s_[i_] == '-') ++i_;
    if (!Digit()) Error("expected integer or number");
    if (s_[i_] == '0') ++i_; else Digits();
    if (Digit()) Error("leading zero in number");
    if (!fractional) return;
    if (i_ < s_.size() && s_[i_] == '.') { ++i_; Digits(); }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      ++i_;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
      Digits();
    }
  }
  // Gives the decoded text of a string to sink(std::string_view) in parts.
  template <class Sink>
  void ScanStr(Sink sink) {
    Expect('"');
    while (i_ < s_.size()) {
      const size_t plain = i_;
      while (i_ < s_.size() && uint8_t(s_[i_]) >= 32 && s_[i_] != '"' && s_[i_] != '\\') ++i_;
      if (i_ > plain) sink(s_.substr(plain, i_ - plain));
      if (i_ == s_.size()) break;
      const char c = s_[i_++];
      if (c == '"') return;
      if (c != '\\') Error("control character in string");
      if (i_ == s_.size()) Error("unterminated string escape");
      const char escape = s_[i_++];
      switch (escape) {
        case '"': case '\\': case '/': sink(std::string_view(&escape, 1)); break;
        case 'b': sink("\b"); break;
        case 'f': sink("\f"); break;
        case 'n': sink("\n"); break;
        case 'r': sink("\r"); break;
        case 't': sink("\t"); break;
        case 'u': {
          char bytes[4];
          sink(std::string_view(bytes, Unicode(bytes)));
          break;
        }
        default: Error("invalid string escape");
      }
    }
    Error("unterminated string");
  }
  uint32_t Hex4() {
    uint32_t value = 0;
    for (int n = 0; n < 4; ++n) {
      if (i_ == s_.size()) Error("short unicode escape");
      const char c = s_[i_++];
      const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 :
                    c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
      if (d < 0) Error("invalid unicode escape");
      value = value * 16 + d;
    }
    return value;
  }
  // Writes the UTF-8 bytes of the \u escape and returns their count.
  size_t Unicode(char (&out)[4]) {
    uint32_t u = Hex4();
    if (u >= 0xd800 && u <= 0xdbff) {
      if (s_.substr(i_, 2) != "\\u") Error("missing low surrogate");
      i_ += 2;
      const uint32_t low = Hex4();
      if (low < 0xdc00 || low > 0xdfff) Error("invalid low surrogate");
      u = 0x10000 + (u - 0xd800) * 1024 + low - 0xdc00;
    } else if (u >= 0xdc00 && u <= 0xdfff) Error("unpaired low surrogate");
    if (u < 128) {
      out[0] = char(u);
      return 1;
    }
    const int n = u < 0x800 ? 2 : u < 0x10000 ? 3 : 4;
    out[0] = char((n == 2 ? 0xc0 : n == 3 ? 0xe0 : 0xf0) | (u >> (6 * (n - 1))));
    for (int k = 1; k < n; ++k) out[k] = char(0x80 | ((u >> (6 * (n - 1 - k))) & 63));
    return size_t(n);
  }
  std::string_view s_;
  std::string file_, tensor_;
  size_t i_ = 0;
  bool recover_ = false;
};

inline size_t DtypeBytes(const std::string& dtype) {
  if (dtype == "BOOL" || dtype == "I8" || dtype == "U8" || dtype == "F8_E4M3") return 1;  // F8: Hy4 Engram codes
  if (dtype == "F16" || dtype == "BF16" || dtype == "I16" || dtype == "U16") return 2;
  if (dtype == "F32" || dtype == "I32" || dtype == "U32") return 4;
  if (dtype == "F64" || dtype == "I64" || dtype == "U64") return 8;
  return 0;
}

class Checkpoint {
 public:
  // Standalone sidecars can live outside an indexed pack. AddFile validates each plain shard name.
  struct Unindexed {};
  Checkpoint(const std::string& dir, Unindexed) : dir_(dir) {}

  // index: the index file name in dir (a plain name; a K4-MC view names its own, model.k8.safetensors.index.json).
  explicit Checkpoint(const std::string& dir, const std::string& index = "model.safetensors.index.json")
      : dir_(dir), index_(index) {
    CheckFile(index);
    const std::string path = dir + "/" + index;
    std::string reason;
    const std::optional<std::string> text = ReadRegularFileBounded(path, kMaxIndexBytes, &reason);
    if (!text) Fail(path, "", "cannot read index: " + reason);
    Scanner sc(*text, path);
    sc.Expect('{');
    bool have_map = false;
    std::string checked;  // the last shard name that passed CheckFile: an index repeats each name many times
    while (!sc.Peek('}')) {
      const std::string k = sc.Str(kMaxNameBytes);
      sc.Expect(':');
      if (k == "weight_map") {
        if (have_map) Fail(path, "", "duplicate weight_map");
        have_map = true;
        sc.Expect('{');
        while (!sc.Peek('}')) {
          std::string name = sc.Str(kMaxNameBytes);
          sc.Tensor(name);
          sc.Expect(':');
          if (shard_of_.size() == kMaxShardTensors)
            Fail(path, name, "index holds more than " + std::to_string(kMaxShardTensors) + " tensors");
          std::string file = sc.Str(kMaxNameBytes);
          if (file.empty() || file != checked) {
            CheckFile(file);
            checked = file;
          }
          // A name that the map holds already is not moved.
          if (!shard_of_.try_emplace(std::move(name), std::move(file)).second) Fail(path, name, "duplicate index tensor");
          sc.Separator('}');
        }
        sc.Expect('}');
        sc.Tensor("");
      } else {
        // A mixed pack links whole shards of several packs; its index picks the copy.
        if (k == "crucible_mixed_pack") mixed_ = true;
        sc.Skip();
      }
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
    if (!have_map) Fail(path, "", "missing weight_map");
  }
  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;
  // Maps the tensors of an extra file over the index. wins: the file owns its names, so a shard that the index lists
  // and that repeats them (a third-party checkpoint with an HF vision tower, plus vision_k6.safetensors) is not an
  // error when its header loads later; the file's tensor is the one that Info returns. Call before any other header loads.
  // allowed_prefix: every tensor name starts with it, or equals it with exact_name. A file with another name stops the
  // load before the checkpoint changes.
  void AddFile(const std::string& file, bool wins = false, std::string_view allowed_prefix = {},
               bool exact_name = false) {
    CheckFile(file);
    LoadHeader(file, /*index_shard=*/false, allowed_prefix, exact_name);
    if (wins) wins_.insert(file);
    TakeNames(file);
  }
  // Replaces every index entry under `prefix` with the tensors of `file` (for example, mtp4.safetensors
  // replacing stale EXL3 or BF16 mtp.* index entries). Call before any indexed shard header loads.
  // The file holds only names under `prefix`.
  void ReplacePrefixWithFile(const std::string& file, std::string_view prefix) {
    CheckFile(file);
    if (prefix.empty()) Fail(dir_ + "/" + file, "", "the prefix to replace is empty");
    LoadHeader(file, /*index_shard=*/false, prefix);
    wins_.insert(file);
    replaced_prefixes_.emplace_back(prefix);
    for (auto it = shard_of_.begin(); it != shard_of_.end();) {
      if (it->first.starts_with(prefix)) it = shard_of_.erase(it);
      else ++it;
    }
    for (auto it = tensors_.begin(); it != tensors_.end();) {
      if (it->second.file != file && it->first.starts_with(prefix)) it = tensors_.erase(it);
      else ++it;
    }
    std::erase_if(small_, [&](const auto& held) { return held.first.starts_with(prefix); });
    TakeNames(file);
  }
  bool Has(const std::string& name) const { return shard_of_.count(name) != 0; }
  const std::unordered_map<std::string, std::string>& IndexMap() const { return shard_of_; }
  // The index holds "crucible_mixed_pack": an index shard may hold copies of names that the index puts in another
  // file or does not list. LoadHeader skips them and counts them here (complete once every shard header has loaded).
  bool mixed() const { return mixed_; }
  size_t shadowed() const { return shadowed_; }
  // Index shards are plain names in dir_ (CheckFile); an override key is the sidecar's own path.
  std::string PathOf(const std::string& shard) const {
    return shard.find('/') == std::string::npos ? dir_ + "/" + shard : shard;
  }
  // An EXL3 trellis [in/16][out/16][16*K] may be requantized at another K; the engine's
  // linear kernels take K 2 to 6 (engine/exl3/decode_support.h).
  static bool SameOverrideShape(const std::string& name, const std::vector<int64_t>& a,
                                const std::vector<int64_t>& b) {
    if (a == b) return true;
    const std::string_view suffix = ".trellis";
    const bool trellis = name.size() > suffix.size() && name.ends_with(suffix);
    return trellis && a.size() == 3 && b.size() == 3 && a[0] == b[0] && a[1] == b[1] && b[2] % 16 == 0 &&
           b[2] >= 32 && b[2] <= 96;
  }
  // Replaces the data of existing tensors named prefix* with the tensors of an
  // external safetensors file (the MTP draft sidecar). Every tensor in the file
  // must replace one of the same dtype and shape (SameOverrideShape). Returns the replaced count, and the replaced
  // names in *replaced_names. A file with no tensors stops here, unless allow_empty: the caller then sees the count 0
  // and decides. The path comes from a switch, so it names the file itself: a link is refused.
  size_t Override(const std::string& path, const std::string& prefix, bool allow_empty = false,
                  std::vector<std::string>* replaced_names = nullptr) {
    // A key with a slash cannot collide with an index shard name (CheckFile).
    const std::string key = path.find('/') == std::string::npos ? "./" + path : path;
    if (maps_.count(key)) Fail(path, "", "override file is already loaded");
    const FdGuard fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW));
    if (fd.Get() < 0) {
      const int err = errno;
      Fail(path, "", "cannot open shard: " + ErrnoText(err));
    }
    return OverrideFd(fd.Get(), path, prefix, allow_empty, replaced_names);
  }
  // Same as Override, bound to an already-open descriptor so callers inspect, hash, and map one file with zero path
  // reopens. The caller keeps ownership of fd.
  size_t OverrideFd(int fd, const std::string& path, const std::string& prefix, bool allow_empty = false,
                    std::vector<std::string>* replaced_names = nullptr, size_t* mapped_bytes = nullptr) {
    const std::string key = path.find('/') == std::string::npos ? "./" + path : path;
    if (maps_.count(key)) Fail(path, "", "override file is already loaded");
    ParsedShard parsed = ParseShardFd(key, path, fd);
    const auto& found = parsed.order;
    if (found.empty() && !allow_empty) Fail(path, "", "override file has no tensors");
    for (const auto* entry : found) {
      const auto& [name, ti] = *entry;
      if (name.rfind(prefix, 0) != 0) Fail(path, name, "override tensor is outside " + prefix);
      if (!Has(name)) Fail(path, name, "override tensor is not in the checkpoint");
      const TensorInfo& old = Info(name);
      if (old.dtype != ti.dtype || !SameOverrideShape(name, old.shape, ti.shape))
        Fail(path, name, "override dtype or shape differs");
    }
    std::vector<std::string> names;
    for (const auto* entry : found) names.push_back(entry->first);
    std::vector<std::string> owners(found.size(), key);
    const size_t shard_size = parsed.shard.size();
    maps_.emplace(key, std::move(parsed.shard));
    // Every name exists (Has and Info above), so the swaps cannot fail and the file replaces all names or none.
    for (size_t i = 0; i < names.size(); ++i) {
      std::swap(tensors_.find(names[i])->second, found[i]->second);
      shard_of_.find(names[i])->second.swap(owners[i]);
      small_.erase(names[i]);
    }
    if (replaced_names) replaced_names->swap(names);
    if (mapped_bytes) *mapped_bytes = shard_size;
    return found.size();
  }
  // A new descriptor of the loaded shard `file` (TensorInfo::file): the file that the header check read, also when
  // another file has its path now. The caller closes it.
  int DupShardFd(const std::string& file) const {
    const auto it = maps_.find(file);
    if (it == maps_.end()) Fail(PathOf(file), "", "shard mapping was released");
    const int fd = fcntl(it->second.read_fd(), F_DUPFD_CLOEXEC, 0);
    if (fd < 0) Fail(PathOf(file), "", "cannot share the shard descriptor: " + ErrnoText(errno));
    return fd;
  }
  [[noreturn]] void Error(const std::string& name, const std::string& reason) const {
    const auto it = shard_of_.find(name);
    Fail(it == shard_of_.end() ? dir_ + "/" + index_ : PathOf(it->second), name, reason);
  }
  const TensorInfo& Info(const std::string& name) {
    const auto it = shard_of_.find(name);
    if (it == shard_of_.end()) Error(name, "required tensor is missing from index");
    if (const auto t = tensors_.find(name); t != tensors_.end() && t->second.file == it->second) return t->second;
    LoadHeader(it->second);
    const auto t = tensors_.find(name);
    if (t == tensors_.end() || t->second.file != it->second) Error(name, "tensor is missing from its shard");
    return t->second;
  }
  size_t MappedShardCount() const noexcept { return maps_.size(); }
  // Evicts page cache, unmaps every shard mapping, and closes every shard read_fd while retaining parsed
  // TensorInfo metadata. Lets streaming loaders (e.g. glm5_next) release all shard fds/mmaps before GPU pin.
  void EvictAndReleaseAll() noexcept {
    for (const auto& [file, shard] : maps_) shard.DropPages();
    maps_.clear();
    small_.clear();
  }
  const TensorInfo& Require(const std::string& name, std::initializer_list<std::string_view> dtypes,
                            const std::vector<int64_t>& shape) {
    const auto& ti = Info(name);
    bool dtype_ok = false;
    std::string expected;
    for (const auto d : dtypes) { dtype_ok |= ti.dtype == d; expected += (expected.empty() ? "" : "/") + std::string(d); }
    if (!dtype_ok) Error(name, "expected dtype " + expected + ", got " + ti.dtype);
    if (ti.shape != shape) Error(name, "shape does not match the engine geometry");
    return ti;
  }
  const uint8_t* Data(const std::string& name, size_t* bytes = nullptr) {
    // A fault on the mapping reads up to read_ahead_kb (4 MB on the test machine) per small value;
    // validation reads small values with ReadBytes instead.
    if (no_mapped_reads_) Error(name, "mapped payload read during validation; use ReadBytes");
    const auto& t = Info(name);
    if (bytes) *bytes = t.end - t.begin;
    const auto mit = maps_.find(t.file);
    if (mit == maps_.end()) Error(name, "shard mapping was released");
    return mit->second.base() + t.begin;
  }
  // Reads the first n bytes of a tensor with pread on a descriptor without readahead,
  // or from the values that Prefetch already read.
  void ReadBytes(const std::string& name, void* dst, size_t n) { ReadRange(name, 0, dst, n); }
  void ReadRange(const std::string& name, uint64_t offset, void* dst, size_t n) {
    const auto& t = Info(name);
    if (offset > t.end - t.begin || n > t.end - t.begin - offset) Error(name, "read past the end of the tensor");
    if (const auto held = small_.find(name); held != small_.end()) {
      if (held->second.size() != t.end - t.begin) Error(name, "the held value does not have the size of the tensor");
      if (n) std::memcpy(dst, held->second.data() + offset, n);  // a 0-byte value has no data pointer
      return;
    }
    const auto mit = maps_.find(t.file);
    if (mit == maps_.end()) Error(name, "shard mapping was released");
    if (const int error = PreadAll(mit->second.read_fd(), dst, n, t.begin + offset)) Error(name, ReadFailure(error));
  }
  std::vector<std::string> NamesEndingWith(std::string_view suffix) const {
    std::vector<std::string> names;
    for (const auto& [name, file] : shard_of_)
      if (name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0)
        names.push_back(name);
    std::sort(names.begin(), names.end());
    return names;
  }
  // Reads small tensors (at most max_bytes) on several threads for later ReadBytes calls.
  // Validation reads about 37,000 4-byte markers; one at a time on a cold NVMe this took ~5 s.
  // Returns how many values it read.
  size_t Prefetch(const std::vector<std::string>& names, int threads = 16, size_t max_bytes = 64) {
    struct Item { const std::string* name; int fd; uint64_t offset; size_t bytes; };
    std::vector<Item> items;
    ReadAhead ahead(*this, names, threads);
    for (const auto& name : names) {
      const auto& t = Info(name);  // adds the headers here, in the order of the names
      if (t.end - t.begin > max_bytes || small_.count(name)) continue;
      const auto mit = maps_.find(t.file);
      if (mit == maps_.end()) Error(name, "shard mapping was released");
      items.push_back({&name, mit->second.read_fd(), t.begin, size_t(t.end - t.begin)});
    }
    std::vector<std::vector<uint8_t>> values(items.size());
    std::vector<int> errors(items.size(), 0);
    std::atomic<size_t> next{0};
    auto work = [&] {
      for (size_t i; (i = next++) < items.size();) {
        try {
          values[i].resize(items[i].bytes);
          errors[i] = PreadAll(items[i].fd, values[i].data(), items[i].bytes, items[i].offset);
        } catch (const std::bad_alloc&) {
          errors[i] = kNoMemory;  // reported with the tensor name after the joins
        }
      }
    };
    std::vector<std::thread> pool;
    pool.reserve(size_t(std::max(1, threads)));
    // A thread that cannot start only makes the reads slower: the started threads and
    // this thread take its share.
    try {
      for (int i = 1; i < threads; ++i) pool.emplace_back(work);
    } catch (const std::exception&) {  // std::system_error, or std::bad_alloc for the thread state
    }
    work();
    for (auto& thread : pool) thread.join();
    for (size_t i = 0; i < items.size(); ++i) {
      if (errors[i]) Error(*items[i].name, ReadFailure(errors[i]));
      small_.emplace(*items[i].name, std::move(values[i]));
    }
    return items.size();
  }

 private:
  friend class NoMappedReads;
  // A shard that is not part of the checkpoint yet. An error before the commit unmaps and closes it.
  struct ParsedShard {
    MappedShard shard;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::pair<const std::string, TensorInfo>*> order;  // the nodes of tensors in header order
  };
  // Reads the headers of the shards that `names` needs on several threads. LoadHeader then takes them one by one, in the
  // same order and with the same checks as without this. What it did not take is closed at the end of this object.
  class ReadAhead {
   public:
    static constexpr size_t kMaxThreads = 8;
    ReadAhead(Checkpoint& ck, const std::vector<std::string>& names, int threads) : ck_(ck) {
      std::vector<const std::string*> files = Needed(names);
      const size_t workers = std::min({files.size(), kMaxThreads, size_t(std::max(1, threads))});
      if (workers < 2) return;
      std::vector<std::optional<ParsedShard>> parsed(files.size());
      std::atomic<size_t> next{0};
      const auto work = [&] {
        const ReadsAheadScope scope;
        for (size_t i; (i = next++) < files.size();) {
          try {
            parsed[i].emplace(ParseShard(*files[i], ck_.dir_ + "/" + *files[i], /*nofollow=*/false));
          } catch (...) {
            parsed[i].reset();  // LoadHeader reads this shard again and reports the error
          }
        }
      };
      crucible::RunOnThreads(workers, work);
      for (size_t i = 0; i < files.size(); ++i)
        if (parsed[i]) shards_.emplace(*files[i], std::move(*parsed[i]));
      ck_.ahead_ = &shards_;
    }
    ~ReadAhead() { ck_.ahead_ = nullptr; }
    ReadAhead(const ReadAhead&) = delete;
    ReadAhead& operator=(const ReadAhead&) = delete;

   private:
    // The shards without a loaded header, in the order of their first use. Info stops at a name without an entry.
    std::vector<const std::string*> Needed(const std::vector<std::string>& names) const {
      std::vector<const std::string*> files;
      std::unordered_set<std::string_view> seen;
      const std::string* last = nullptr;
      for (const auto& name : names) {
        const auto it = ck_.shard_of_.find(name);
        if (it == ck_.shard_of_.end()) break;
        if (last && *last == it->second) continue;
        last = &it->second;
        if (ck_.maps_.count(it->second)) continue;
        const auto known = ck_.tensors_.find(name);  // its shard was loaded and then released
        if (known != ck_.tensors_.end() && known->second.file == it->second) continue;
        if (seen.insert(it->second).second) files.push_back(last);
      }
      return files;
    }
    Checkpoint& ck_;
    std::unordered_map<std::string, ParsedShard> shards_;  // by shard name; closes what LoadHeader did not take
  };
  static constexpr int kShortRead = -1, kNoMemory = -2;
  static std::string ReadFailure(int error) {
    if (error == kShortRead) return "short read";
    if (error == kNoMemory) return "cannot allocate memory for the value";
    return "pread failed: " + ErrnoText(error);
  }
  // 0 on success, errno for a failed read, kShortRead for an early end of file.
  static int PreadAll(int fd, void* dst, size_t n, uint64_t offset) {
    auto* out = static_cast<uint8_t*>(dst);
    for (size_t done = 0; done < n;) {
      const ssize_t got = pread(fd, out + done, n - done, off_t(offset + done));
      if (got < 0 && errno == EINTR) continue;
      if (got < 0) return errno;
      if (got == 0) return kShortRead;
      done += size_t(got);
    }
    return 0;
  }
  void CheckFile(const std::string& file) const {
    if (file.empty() || file == "." || file == ".." || file.find('/') != std::string::npos ||
        file.find('\\') != std::string::npos || file.find('\0') != std::string::npos)
      Fail(dir_ + "/" + index_, "", "shard name must be a plain filename");
  }
  static void CheckTensor(const std::string& path, const std::string& name, const TensorInfo& ti,
                          const int64_t (&offsets)[2], uint64_t payload) {
    if (offsets[0] < 0 || offsets[1] < offsets[0] || uint64_t(offsets[1]) > payload)
      Fail(path, name, "data_offsets lie outside the mapped payload");
    uint64_t bytes = DtypeBytes(ti.dtype);
    if (!bytes) Fail(path, name, "unsupported dtype " + ti.dtype);
    for (const int64_t dim : ti.shape) {
      if (dim < 0) Fail(path, name, "negative shape dimension");
      if (dim && bytes > std::numeric_limits<uint64_t>::max() / uint64_t(dim))
        Fail(path, name, "shape byte product overflow");
      bytes *= uint64_t(dim);
    }
    if (bytes != uint64_t(offsets[1] - offsets[0])) Fail(path, name, "shape and dtype do not match payload size");
  }
  // The scope of an extra file (AddFile).
  static void CheckScope(const std::string& path, const std::string& name, std::string_view prefix, bool exact) {
    if (exact ? name != prefix : !name.starts_with(prefix)) Fail(path, name, "tensor is outside " + std::string(prefix));
  }
  // Points the index at `file` for every tensor that it holds.
  void TakeNames(const std::string& file) {
    for (const auto& [name, ti] : tensors_) {
      if (ti.file != file) continue;
      shard_of_[name] = file;
      small_.erase(name);
    }
  }
  bool Replaced(const std::string& name) const {
    for (const auto& prefix : replaced_prefixes_)
      if (name.starts_with(prefix)) return true;
    return false;
  }
  // The shard from ReadAhead when it has it, else read now.
  ParsedShard TakeShard(const std::string& file, const std::string& path) {
    if (ahead_)
      if (auto held = ahead_->extract(file)) return std::move(held.mapped());
    return ParseShard(file, path, /*nofollow=*/false);
  }
  // Reads and checks the header, then adds the shard and its tensors together: an error changes nothing.
  void LoadHeader(const std::string& file, bool index_shard = true, std::string_view allowed_prefix = {},
                  bool exact_name = false) {
    const std::string path = dir_ + "/" + file;
    if (maps_.count(file)) {
      for (const auto& [name, ti] : tensors_)
        if (ti.file == file) CheckScope(path, name, allowed_prefix, exact_name);
      return;
    }
    ParsedShard parsed = TakeShard(file, path);
    for (const auto* entry : parsed.order) CheckScope(path, entry->first, allowed_prefix, exact_name);
    const auto drop = [&](const std::string& name) { parsed.tensors.erase(parsed.tensors.find(name)); };
    size_t shadowed = 0;
    for (const auto* entry : parsed.order) {
      const std::string& name = entry->first;
      if (index_shard && Replaced(name)) {
        drop(name);
        continue;
      }
      // A mixed index is the only source of names: a shard gives only the names that the index maps to it. A name
      // that the index does not list could not be read anyway (Info needs the index), so its copies are skipped too
      // (two source packs both hold the vision tower in their shards).
      if (mixed_ && index_shard) {
        const auto owner = shard_of_.find(name);
        if (owner == shard_of_.end() || owner->second != file) {
          ++shadowed;
          drop(name);
          continue;
        }
      }
      if (const auto held = tensors_.find(name); held != tensors_.end() && !wins_.count(held->second.file))
        Fail(path, name, "duplicate tensor name across checkpoint shards");
    }
    // The merge then allocates nothing. It leaves a name that tensors_ holds. The index size saves a rehash for each shard.
    tensors_.reserve(std::max(tensors_.size() + parsed.tensors.size(), shard_of_.size()));
    maps_.emplace(file, std::move(parsed.shard));
    tensors_.merge(parsed.tensors);
    shadowed_ += shadowed;
  }
  // Maps an already-open descriptor. One open decides the file: the type and size checks, the mapping and the small
  // reads all use it. When /proc is absent, allow_path_fallback allows reopening path; FD-bound overrides dup fd.
  static MappedShard MapOpenShard(int fd, const std::string& path, bool allow_path_fallback, int fallback_flags) {
    if (fd < 0) Fail(path, "", "cannot open shard: invalid descriptor");
    struct stat sb{};
    if (fstat(fd, &sb) != 0) {
      const int err = errno;
      Fail(path, "", "fstat failed: " + ErrnoText(err));
    }
    if (!S_ISREG(sb.st_mode) || sb.st_size < 8)
      Fail(path, "", "shard is not a regular file or is shorter than 8 bytes");
    if (uint64_t(sb.st_size) > std::numeric_limits<size_t>::max()) Fail(path, "", "shard exceeds host address space");
    // A second open file for small reads: POSIX_FADV_RANDOM on it leaves the mapping's readahead as it is. The /proc
    // name always opens the file of fd. Without /proc, path fallback runs only for path-based opens.
    FdGuard read_fd(open(("/proc/self/fd/" + std::to_string(fd)).c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK));
    if (read_fd.Get() < 0)
      read_fd = FdGuard(allow_path_fallback ? open(path.c_str(), fallback_flags) : fcntl(fd, F_DUPFD_CLOEXEC, 0));
    if (read_fd.Get() < 0) {
      const int err = errno;
      Fail(path, "", "cannot open shard: " + ErrnoText(err));
    }
    struct stat again{};
    if (fstat(read_fd.Get(), &again) != 0 || !S_ISREG(again.st_mode) || again.st_dev != sb.st_dev ||
        again.st_ino != sb.st_ino || again.st_size != sb.st_size)
      Fail(path, "", "shard changed during the open");
    void* p = mmap(nullptr, size_t(sb.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) {
      const int err = errno;
      Fail(path, "", "mmap failed: " + ErrnoText(err));
    }
    MappedShard shard(static_cast<const uint8_t*>(p), size_t(sb.st_size), std::move(read_fd));
    posix_fadvise(shard.read_fd(), 0, 0, POSIX_FADV_RANDOM);
    return shard;
  }
  // Maps path. nofollow: path must not be a link.
  static MappedShard MapShard(const std::string& path, bool nofollow) {
    const int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK | (nofollow ? O_NOFOLLOW : 0);
    const FdGuard fd(open(path.c_str(), flags));
    if (fd.Get() < 0) {
      const int err = errno;
      Fail(path, "", "cannot open shard: " + ErrnoText(err));
    }
    return MapOpenShard(fd.Get(), path, /*allow_path_fallback=*/true, flags);
  }
  // The shard at path with its tensors, which carry the key `file`.
  static ParsedShard ParseShard(const std::string& file, const std::string& path, bool nofollow) {
    return ParseMappedShard(file, path, MapShard(path, nofollow));
  }
  static ParsedShard ParseShardFd(const std::string& file, const std::string& path, int fd) {
    return ParseMappedShard(file, path, MapOpenShard(fd, path, /*allow_path_fallback=*/false, 0));
  }
  static ParsedShard ParseMappedShard(const std::string& file, const std::string& path, MappedShard shard) {
    ParsedShard out{std::move(shard), {}, {}};
    const uint8_t* base = out.shard.base();
    const size_t size = out.shard.size();
    uint64_t hlen = 0;
    for (int b = 0; b < 8; ++b) hlen |= uint64_t(base[b]) << (8 * b);
    if (hlen > size - 8) Fail(path, "", "header length exceeds file size");
    if (hlen > kMaxHeaderBytes) Fail(path, "", "header length exceeds " + std::to_string(kMaxHeaderBytes) + " bytes");
    // One tensor takes 100 to 150 header bytes.
    const size_t expected = std::min(size_t(hlen) / 128 + 1, kMaxShardTensors);
    out.tensors.reserve(expected);
    out.order.reserve(expected);
    std::vector<int64_t> values;  // scratch
    const uint64_t data0 = 8 + hlen;
    Scanner sc(std::string_view(reinterpret_cast<const char*>(base + 8), size_t(hlen)), path);
    sc.Expect('{');
    while (!sc.Peek('}')) {
      std::string name = sc.Str(kMaxNameBytes);
      sc.Tensor(name);
      sc.Expect(':');
      if (name == "__metadata__") sc.Skip();
      else {
        if (out.order.size() == kMaxShardTensors)
          Fail(path, name, "shard holds more than " + std::to_string(kMaxShardTensors) + " tensors");
        const auto [entry, added] = out.tensors.try_emplace(std::move(name));
        // A name that the map holds already is not moved.
        if (!added) Fail(path, name, "duplicate tensor name in one file");
        out.order.push_back(&*entry);
        entry->second.file = file;
        ParseTensor(sc, path, entry->first, data0, size - data0, entry->second, values);
      }
      sc.Tensor("");
      sc.Separator('}');
    }
    sc.Expect('}');
    sc.Finish();
    return out;
  }
  // values: a buffer that the calls for one header share.
  static void ParseTensor(Scanner& sc, const std::string& path, const std::string& name, uint64_t data0,
                          uint64_t payload, TensorInfo& ti, std::vector<int64_t>& values) {
    int64_t offsets[2] = {};
    size_t offset_count = 0;
    unsigned fields = 0;
    sc.Expect('{');
    while (!sc.Peek('}')) {
      const std::string key = sc.Str(kMaxNameBytes);
      sc.Expect(':');
      const unsigned bit = key == "dtype" ? 1 : key == "shape" ? 2 : key == "data_offsets" ? 4 : 0;
      if (bit && (fields & bit)) Fail(path, name, "duplicate tensor field " + key);
      fields |= bit;
      if (key == "dtype") ti.dtype = sc.Str(kMaxDtypeBytes);
      else if (key == "shape") {
        sc.IntArray(values, kMaxRank);
        ti.shape.assign(values.begin(), values.end());
      } else if (key == "data_offsets") {
        sc.IntArray(values, kMaxRank);
        offset_count = values.size();
        std::copy_n(values.begin(), std::min<size_t>(offset_count, 2), offsets);
      } else sc.Skip();
      sc.Separator('}');
    }
    sc.Expect('}');
    if (fields != 7) Fail(path, name, "missing dtype, shape, or data_offsets");
    if (offset_count != 2) Fail(path, name, "data_offsets must contain two offsets");
    CheckTensor(path, name, ti, offsets, payload);
    ti.begin = data0 + uint64_t(offsets[0]);
    ti.end = data0 + uint64_t(offsets[1]);
  }
  std::string dir_;
  std::string index_ = "model.safetensors.index.json";
  std::unordered_map<std::string, std::string> shard_of_;
  std::unordered_map<std::string, TensorInfo> tensors_;
  std::map<std::string, MappedShard> maps_;
  std::unordered_map<std::string, ParsedShard>* ahead_ = nullptr;  // the headers of ReadAhead, while Prefetch adds them
  std::unordered_set<std::string> wins_;
  std::vector<std::string> replaced_prefixes_;
  bool mixed_ = false;
  size_t shadowed_ = 0;
  bool no_mapped_reads_ = false;
  std::unordered_map<std::string, std::vector<uint8_t>> small_;
};

// Validation reads small values only; while this guard lives, Data() fails.
class NoMappedReads {
 public:
  explicit NoMappedReads(Checkpoint& ck) : ck_(ck), before_(ck.no_mapped_reads_) { ck_.no_mapped_reads_ = true; }
  ~NoMappedReads() { ck_.no_mapped_reads_ = before_; }
  NoMappedReads(const NoMappedReads&) = delete;
  NoMappedReads& operator=(const NoMappedReads&) = delete;

 private:
  Checkpoint& ck_;
  bool before_;
};

}  // namespace st
