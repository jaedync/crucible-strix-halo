#pragma once

#include "engram_reader.h"

namespace crucible::deepseekv41 {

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
    if (!block_scaled_) index_.Prefetch(index_.NamesEndingWith(".mul1"), 16, sizeof(uint32_t));
  }

  const st::TensorInfo& Info(const std::string& name) {
    if (!block_scaled_) return index_.Info(name);
    const auto& map = index_.IndexMap();
    const auto owner = map.find(name);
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
    EngramSsdTable::Shard guard;
    guard.fd = ::open(index_.PathOf(ti.file).c_str(), O_RDONLY | O_CLOEXEC);
    if (guard.fd < 0) throw std::runtime_error("deepseek_v41: cannot open " + ti.file);
    EngramSsdTable::PreadExact(guard.fd, static_cast<uint8_t*>(dst), n, ti.begin, name.c_str());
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
    EngramSsdTable::ReadHeader(index_.PathOf(file), shard);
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
    loaded_.insert(file);
  }

  st::Checkpoint& index_;
  bool block_scaled_ = false;
  std::unordered_set<std::string> loaded_;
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
