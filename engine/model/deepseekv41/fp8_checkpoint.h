#pragma once

#include "engram_reader.h"

namespace crucible::deepseekv41 {

// stat follows the shard links of a Hugging Face snapshot and does not block on a FIFO. The result is not valid when
// the file is missing: the later open reports that with the shard name.
inline Dsv41ShardIdentity StatDsv41Shard(const std::string& path) {
  struct stat sb{};
  if (::stat(path.c_str(), &sb) != 0) return {};
  if (!S_ISREG(sb.st_mode)) throw std::runtime_error("deepseek_v41: not a regular shard file: " + st::BaseName(path));
  return Dsv41ShardIdentity::Of(sb);
}

inline Dsv41ShardIdentity PinDsv41Shard(const std::string& path) {
  auto pin = std::make_shared<const detail::ScopedFd>(::open(path.c_str(), O_PATH | O_CLOEXEC));
  if (pin->fd < 0 && errno == ENOENT) return {};
  struct stat sb{};
  if (pin->fd < 0 || ::fstat(pin->fd, &sb) != 0 || !S_ISREG(sb.st_mode)) {
    throw std::runtime_error("deepseek_v41: cannot open a regular shard file: " + st::BaseName(path));
  }
  auto id = Dsv41ShardIdentity::Of(sb);
  id.pin = std::move(pin);
  return id;
}

// A shard that is open for payload reads. It must be the file that supplied the offsets (expected, when valid).
class Dsv41ShardFile {
 public:
  Dsv41ShardFile(const std::string& path, const Dsv41ShardIdentity& expected)
      : file_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)), name_(st::BaseName(path)) {
    if (file_.fd < 0) throw std::runtime_error("deepseek_v41: cannot open shard " + name_ + ": " + std::strerror(errno));
    struct stat sb{};
    if (::fstat(file_.fd, &sb) != 0 || !S_ISREG(sb.st_mode) || sb.st_size < 0) {
      throw std::runtime_error("deepseek_v41: not a regular shard file: " + name_);
    }
    id_ = Dsv41ShardIdentity::Of(sb);
    Require(expected);
  }
  int Fd() const noexcept { return file_.fd; }
  void Require(const Dsv41ShardIdentity& expected) const {
    if (expected.valid && expected != id_) {
      throw std::runtime_error("deepseek_v41: shard changed after validation: " + name_);
    }
  }
  void RequireRange(uint64_t offset, uint64_t bytes) const {
    const auto size = static_cast<uint64_t>(id_.size);
    if (offset > size || bytes > size - offset) {
      throw std::runtime_error("deepseek_v41: read range lies outside shard " + name_);
    }
  }

 private:
  detail::ScopedFd file_;
  std::string name_;
  Dsv41ShardIdentity id_;
};

// The common safetensors parser rejects a whole shard if it contains UE8M0.
// Reuse the Engram parser for these packs, including the other tensors in the
// same shard. Keep only metadata and the four-byte codebook markers on host.
class Dsv41TensorReader {
 public:
  explicit Dsv41TensorReader(st::Checkpoint& index) : index_(index) {
    for (const auto& [name, file] : index.IndexMap()) {
      if (name.ends_with(".scale") && name.find(".engram.") == std::string::npos) {
        block_scaled_ = true;
        break;
      }
    }
  }

  st::Checkpoint& Index() { return index_; }
  bool Has(const std::string& name) const { return index_.Has(name); }
  void PrefetchMarkers() {
    if (block_scaled_) return;
    const auto names = index_.NamesEndingWith(".mul1");
    for (const auto& name : names) (void)Info(name);  // Prefetch maps the shards, so take their identities first.
    index_.Prefetch(names, 16, sizeof(uint32_t));
  }

  // The identity of a shard at its first header read. Not valid before that read.
  Dsv41ShardIdentity ShardIdentity(const std::string& file) const {
    const auto it = shard_ids_.find(file);
    return it == shard_ids_.end() ? Dsv41ShardIdentity{} : it->second;
  }

  const st::TensorInfo& Info(const std::string& name) {
    const auto& map = index_.IndexMap();
    const auto owner = map.find(name);
    if (!block_scaled_) {
      if (owner == map.end() || shard_ids_.contains(owner->second)) return index_.Info(name);
      const std::string path = index_.PathOf(owner->second);
      auto before = PinDsv41Shard(path);
      const auto& ti = index_.Info(name);
      if (StatDsv41Shard(path) != before) {
        throw std::runtime_error("deepseek_v41: shard changed during validation: " + owner->second);
      }
      if (before.valid) shard_ids_.emplace(owner->second, std::move(before));
      return ti;
    }
    if (owner == map.end()) throw std::runtime_error("deepseek_v41: missing index entry " + name);
    if (!loaded_.contains(owner->second)) LoadShard(owner->second);
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("deepseek_v41: missing tensor in indexed shard: " + name);
    return it->second;
  }

  void ReadBytes(const std::string& name, void* dst, size_t n) {
    if (!block_scaled_) return index_.ReadBytes(name, dst, n);
    const auto& ti = Info(name);
    if (ti.end - ti.begin != n) throw std::runtime_error("deepseek_v41: incorrect byte count for " + name);
    if (const auto marker = markers_.find(name); marker != markers_.end()) {
      std::memcpy(dst, &marker->second, n);
      return;
    }
    const Dsv41ShardFile shard(index_.PathOf(ti.file), shard_ids_.at(ti.file));
    shard.RequireRange(ti.begin, n);
    EngramSsdTable::PreadExact(shard.Fd(), static_cast<uint8_t*>(dst), n, ti.begin, name.c_str());
  }

  // Only the CPU reference needs payloads. The next Data call reuses this buffer.
  const uint8_t* Data(const std::string& name) {
    if (!block_scaled_) return index_.Data(name);
    const auto& ti = Info(name);
    scratch_.resize(ti.end - ti.begin);
    ReadBytes(name, scratch_.data(), scratch_.size());
    return scratch_.data();
  }

 private:
  void LoadShard(const std::string& file) {
    EngramSsdTable::Shard shard;
    auto id = PinDsv41Shard(index_.PathOf(file));
    EngramSsdTable::ReadHeader(index_.PathOf(file), shard);
    if (shard.id != id) throw std::runtime_error("deepseek_v41: shard changed during validation: " + file);
    const auto& map = index_.IndexMap();
    for (auto& [name, ti] : shard.tensors) {
      const auto owner = map.find(name);
      if (owner == map.end() || owner->second != file) {
        if (index_.mixed() || owner == map.end()) continue;
        throw std::runtime_error("deepseek_v41: tensor in wrong shard: " + name);
      }
      ti.file = file;
      if (name.ends_with(".mul1") && ti.end - ti.begin == sizeof(uint32_t)) {
        uint32_t marker;
        EngramSsdTable::PreadExact(shard.fd, reinterpret_cast<uint8_t*>(&marker), sizeof(marker), ti.begin, name.c_str());
        markers_.emplace(name, marker);
      }
      tensors_.emplace(name, std::move(ti));
    }
    shard_ids_.insert_or_assign(file, std::move(id));
    loaded_.insert(file);
  }

  st::Checkpoint& index_;
  bool block_scaled_ = false;
  std::unordered_set<std::string> loaded_;
  std::unordered_map<std::string, Dsv41ShardIdentity> shard_ids_;
  std::unordered_map<std::string, st::TensorInfo> tensors_;
  std::unordered_map<std::string, uint32_t> markers_;
  std::vector<uint8_t> scratch_;
};

inline bool Dsv41BlockFp8(Dsv41TensorReader& ck, const std::string& prefix, int in_dim, int out_dim) {
  const auto& weight = ck.Info(prefix + ".weight");
  if (weight.dtype != "F8_E4M3") {
    if (ck.Has(prefix + ".scale")) throw std::runtime_error("deepseek_v41: unexpected scale on " + prefix);
    return false;
  }
  if (ck.Has(prefix + ".trellis") || ck.Has(prefix + ".mcg") || ck.Has(prefix + ".out_scales"))
    throw std::runtime_error("deepseek_v41: conflicting FP8 projection format on " + prefix);
  const auto& scale = ck.Info(prefix + ".scale");
  if (in_dim <= 0 || out_dim <= 0 || in_dim % 32 || out_dim % 32 ||
      weight.shape != std::vector<int64_t>{out_dim, in_dim} || scale.dtype != "F8_E8M0" ||
      scale.shape != std::vector<int64_t>{out_dim / 32, in_dim / 32}) {
    throw std::runtime_error("deepseek_v41: invalid 32x32 FP8 weight or scale on " + prefix);
  }
  return true;
}

}  // namespace crucible::deepseekv41
