#pragma once

#include "schema.h"
#include "../../exl3/safetensors.h"
#include "../../runtime/sha256.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace crucible::nemochonk {
inline void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(std::string("NemoChonk: ") + message);
}
inline constexpr size_t kStage = 64 << 20;
inline constexpr size_t kHeaderLimit = 8 << 20;
inline std::string Shard(int i) {
  return "consolidated-0000" + std::to_string(i+1) + "-of-00004.safetensors";
}
class File {
 public:
  explicit File(const std::string& path) : fd_(open(path.c_str(), O_RDONLY|O_CLOEXEC|O_NONBLOCK)) {
    Require(fd_ >= 0, "cannot open checkpoint file");
    struct stat s{};
    if (fstat(fd_, &s) || !S_ISREG(s.st_mode) || s.st_size <= 0) {
      close(fd_);
      throw std::runtime_error("NemoChonk: expected nonempty regular file");
    }
    size = uint64_t(s.st_size);
    mtime_ = s.st_mtim;
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { close(fd_); }
  void Read(uint64_t off, void* buf, size_t n) const {
    Require(off <= size && n <= size - off, "truncated file");
    ReadAt(fd_,off,buf,n);
  }
  template<class Read = decltype(&pread)>
  static void ReadAt(int fd, uint64_t off, void* buf, size_t n, Read read_at = pread) {
    auto dst = static_cast<uint8_t*>(buf);
    while (n) {
      auto got = read_at(fd, dst, n, off);
      if (got < 0 && errno == EINTR) continue;
      Require(got > 0, "failed to read checkpoint");
      off += got;
      dst += got;
      n -= got;
    }
  }
  std::string Header() const {
    static_assert(std::endian::native == std::endian::little);
    uint64_t n;
    Read(0, &n, sizeof(n));
    Require(n && n <= kHeaderLimit && n <= size-8, "invalid safetensors header length");
    std::string header(n, '\0');
    Read(8, header.data(), n);
    return header;
  }
  // False after a rewrite of the open file, for example a download that writes in place. This finds accidents: a
  // process that may write the file can also restore the time. A rename or unlink of the path changes nothing here.
  bool Unmodified() const {
    struct stat s{};
    return !fstat(fd_, &s) && uint64_t(s.st_size) == size && s.st_mtim.tv_sec == mtime_.tv_sec &&
           s.st_mtim.tv_nsec == mtime_.tv_nsec;
  }
  uint64_t size;
 private:
  int fd_;
  timespec mtime_{};
};
// Hugging Face snapshots link each shard to ../../blobs/<sha256>, so the open follows symlinks.
using ShardFiles = std::array<File,4>;
inline ShardFiles OpenShards(const std::string& root) {
  return {File(root+"/"+Shard(0)), File(root+"/"+Shard(1)), File(root+"/"+Shard(2)), File(root+"/"+Shard(3))};
}
inline std::string ReadText(const std::string& path) {
  File file(path);
  Require(file.size <= kHeaderLimit, "oversized JSON");
  std::string s(file.size, '\0');
  file.Read(0, s.data(), s.size());
  return s;
}

// One open for each base checkpoint file. The header scan, the hash, the packers and the stream all use these
// descriptors, so a path that is replaced between two passes cannot change the loaded bytes.
struct BaseCheckpoint {
  explicit BaseCheckpoint(const std::string& dir)
      : root(dir), params(ReadText(dir+"/params.json")),
        index(ReadText(dir+"/consolidated.safetensors.index.json")), shards(OpenShards(dir)) {}
  std::string root, params, index;
  ShardFiles shards;
};

template<class F> void Object(st::Scanner& s, F field) {
  std::unordered_set<std::string> keys;
  s.Expect('{');
  while (!s.Peek('}')) {
    std::string name = s.Str();
    Require(name.size() <= 256 && keys.insert(name).second, "duplicate or oversized key");
    s.Expect(':');
    field(name);
    s.Separator('}');
  }
  s.Expect('}');
}

inline void ValidateParams(std::string_view text) {
  // Bind the direct ABI to the same revision as the Rust server. Several flags
  // change arithmetic without changing a single tensor shape (e.g. MTP norms).
  Sha256 hash;
  hash.Update(reinterpret_cast<const uint8_t*>(text.data()),text.size());
  Require(hash.HexDigest() == "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
          "incompatible params.json; use the original Nano Preview revision 9cd610c3");
}
using Index = std::unordered_map<std::string,int>;
inline Index ParseIndex(std::string_view json, const Layout& schema) {
  st::Scanner s(json, "index", true);
  Index index;
  Object(s, [&](const auto& field) {
    if (field == "metadata") return s.Skip();
    Require(field == "weight_map", "unexpected index field");
    Object(s, [&](const auto& key) {
      auto file = s.Str();
      int i = 0;
      while (i < 4 && file != Shard(i)) ++i;
      Require(i < 4 && schema.contains(key), "unexpected shard or tensor");
      index.emplace(key,i);
    });
  });
  s.Finish();
  Require(index.size() == schema.size(), "incomplete tensor index");
  return index;
}
struct Entry { std::string name; uint64_t start, end; };
inline std::vector<Entry> ParseNemoHeader(std::string_view text, const Layout& schema, uint64_t payload) {
  st::Scanner s(text, "shard", true);
  std::vector<Entry> entries;
  Object(s, [&](const std::string& key) {
    if (key == "__metadata__") return s.Skip();
    Require(schema.contains(key), "unknown tensor");
    const auto& t = schema.at(key);
    Entry e{key,0,0};
    int fields = 0;
    Object(s, [&](const auto& tag) {
      if (tag == "shape") Require(s.IntArray() == t.shape, "wrong shape");
      else if (tag == "dtype") Require(s.Str() == t.dtype, "wrong dtype");
      else if (tag == "data_offsets") {
        s.Expect('['); e.start = s.Uint(); s.Expect(','); e.end = s.Uint(); s.Expect(']');
      } else throw std::runtime_error("NemoChonk: unexpected tensor attribute");
      ++fields;
    });
    Require(fields == 3 && e.end <= payload && e.end >= e.start && e.end-e.start == t.Bytes(),
            "invalid tensor extent");
    entries.push_back(std::move(e));
  });
  s.Finish();
  std::sort(entries.begin(), entries.end(), [](auto& a, auto& b) { return a.start < b.start; });
  uint64_t next = 0;
  for (const auto& e : entries) {
    Require(e.start == next, "overlapping or missing payload");
    next = e.end;
  }
  Require(next == payload, "trailing payload");
  return entries;
}

// Copy is synchronous: the next chunk reuses the same host storage.
template<class Copy> void Stream(const ShardFiles& shards, const Layout& schema, const Index& index,
                                 Copy copy, size_t chunk = kStage) {
  Require(chunk && chunk <= kStage, "invalid staging size");
  std::vector<uint8_t> staging(chunk);
  size_t count = 0;
  for (int i = 0; i < 4; ++i) {
    const File& file = shards[i];
    auto header = file.Header();
    uint64_t base = 8 + header.size();
    auto entries = ParseNemoHeader(header, schema, file.size-base);
    for (const auto& e : entries) {
      Require(index.at(e.name) == i, "wrong shard");
      ++count;
      if (!schema.at(e.name).resident) continue;
      for (auto p = e.start; p < e.end;) {
        const auto bytes = std::min<uint64_t>(chunk,e.end-p);
        file.Read(base+p, staging.data(), bytes);
        copy(e.name, p-e.start, staging.data(), bytes);
        p += bytes;
      }
    }
  }
  Require(count == index.size(), "missing tensors");
  // Stream is the last pass, so this check covers the scan, the hash and the packers too.
  for (const File& file : shards) Require(file.Unmodified(), "checkpoint changed during load");
}
}  // namespace crucible::nemochonk
