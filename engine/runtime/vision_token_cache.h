// Immutable image rows. Only the index and eviction order share a lock, never pixel hashing or an encoder call.
#pragma once

#include "sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crucible {

struct VisionTokenKey {
  using Digest = std::array<uint8_t, 32>;
  Digest digest{}, tenant{};
  auto operator<=>(const VisionTokenKey&) const = default;

  // Use verified bytes, not a path or the digest supplied in the request. Offsets belong to the prompt, not the ViT.
  static VisionTokenKey FromRgb(std::string_view pack_digest, std::string_view preprocessing, int h, int w,
                                std::span<const uint8_t> rgb, const Digest& tenant = {}) {
    if (h <= 0 || w <= 0 || uint64_t(h) * uint64_t(w) * 3 != rgb.size())
      throw std::invalid_argument("invalid vision RGB shape");
    Sha256 hash;
    auto le32 = [&](uint32_t n) {
      const uint8_t bytes[] = {uint8_t(n), uint8_t(n >> 8), uint8_t(n >> 16), uint8_t(n >> 24)};
      hash.Update(bytes, sizeof(bytes));
    };
    for (auto field : {pack_digest, preprocessing}) {
      if (field.empty() || field.size() > UINT32_MAX) throw std::invalid_argument("invalid vision identity");
      le32(uint32_t(field.size()));
      hash.Update(reinterpret_cast<const uint8_t*>(field.data()), field.size());
    }
    le32(uint32_t(h));
    le32(uint32_t(w));
    hash.Update(rgb.data(), rgb.size());
    return {hash.Digest(), tenant};
  }
};

class VisionTokenRows {
 public:
  explicit VisionTokenRows(std::vector<uint16_t> words) : bf16_(std::move(words)) {}
  // DeepSeek expands BF16 into host floats. GLM can return unrounded FP32. Never round a cold result to cache it.
  explicit VisionTokenRows(std::vector<float> values) {
    // One pass over blocks that stay in the L1 cache: each block is tested and packed together.
    uint16_t words[kBlock];
    for (size_t at = 0; at < values.size(); at += kBlock) {
      const size_t count = std::min(kBlock, values.size() - at);
      uint32_t low = 0;
      for (size_t i = 0; i < count; ++i) {
        const uint32_t bits = std::bit_cast<uint32_t>(values[at + i]);
        low |= bits & 0xffff;
        words[i] = uint16_t(bits >> 16);
      }
      if (low) {
        bf16_ = std::vector<uint16_t>();  // {} would keep the storage, which Bytes() counts
        fp32_ = std::move(values);
        return;
      }
      if (!at) bf16_.reserve(values.size());
      bf16_.insert(bf16_.end(), words, words + count);
    }
  }
  size_t Size() const { return bf16_.size() + fp32_.size(); }
  size_t Bytes() const { return bf16_.capacity() * sizeof(uint16_t) + fp32_.capacity() * sizeof(float); }
  std::span<const uint16_t> Bf16() const { return bf16_; }
  void AppendTo(std::vector<float>& dst, size_t first, size_t count) const {
    if (first > Size() || count > Size() - first) throw std::invalid_argument("truncated vision token rows");
    if (!fp32_.empty()) {
      dst.insert(dst.end(), fp32_.data() + first, fp32_.data() + first + count);
    } else {
      for (uint16_t word : Bf16().subspan(first, count)) dst.push_back(std::bit_cast<float>(uint32_t(word) << 16));
    }
  }

 private:
  static constexpr size_t kBlock = 512;
  std::vector<uint16_t> bf16_;
  std::vector<float> fp32_;
};

using VisionTokenHandle = std::shared_ptr<const VisionTokenRows>;

// A pending duplicate can borrow an active span without extending its lifetime. A reservation also keeps
// the rows alive across chunks. The last copy releases its charge, including on cancellation.
struct VisionTokenPin {
  struct Reservation {
    VisionTokenHandle rows;
    std::shared_ptr<std::atomic<size_t>> used;
    Reservation(VisionTokenHandle value, std::shared_ptr<std::atomic<size_t>> counter)
        : rows(std::move(value)), used(std::move(counter)) { used->fetch_add(rows->Bytes()); }
    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;
    ~Reservation() { used->fetch_sub(rows->Bytes()); }
  };
  std::weak_ptr<const VisionTokenRows> view;
  std::shared_ptr<const Reservation> reservation;

  VisionTokenHandle Take() {
    auto rows = view.lock();
    *this = {};
    return rows;
  }
};

inline void ValidateVisionCacheControl(std::string_view control) {
  if (control != "auto" && control != "bypass" && control != "refresh")
    throw std::invalid_argument("cache_control must be auto, bypass, or refresh");
}

class VisionTokenCache {
 public:
  // Allocate on demand. Bound tiny-image metadata separately. Active spans can outlive LRU membership.
  static constexpr size_t kDefaultBytes = size_t{64} << 20;
  static constexpr size_t kMaxEntries = 4096;
  explicit VisionTokenCache(size_t budget = kDefaultBytes) : budget_(budget) {}

  size_t Bytes() const { std::lock_guard lock(mu_); return bytes_; }
  size_t Entries() const { std::lock_guard lock(mu_); return entries_.size(); }
  uint64_t Waits() const { std::lock_guard lock(mu_); return waits_; }

  // Share one duplicate budget across all slots, separate from LRU retention so bypass cannot evict other tenants.
  // If it fills, use a live span or a normal hit. Otherwise recompute rather than reject a valid request.
  VisionTokenPin Pin(const VisionTokenHandle& rows) {
    if (!rows || !rows->Size()) throw std::invalid_argument("empty vision token rows");
    std::lock_guard lock(mu_);
    if (!pinned_) pinned_ = std::make_shared<std::atomic<size_t>>(0);
    VisionTokenPin pin{rows, {}};
    if (rows->Bytes() <= budget_ - pinned_->load())
      pin.reservation = std::make_shared<const VisionTokenPin::Reservation>(rows, pinned_);
    return pin;
  }

  // Sliced encoders on a single event loop cannot wait on a future. They probe once and publish after the merger.
  VisionTokenHandle Lookup(const VisionTokenKey& key) {
    std::lock_guard lock(mu_);
    return Find(key);
  }
  void Insert(const VisionTokenKey& key, const VisionTokenHandle& rows) {
    if (!rows || !rows->Size()) throw std::invalid_argument("empty vision token rows");
    std::lock_guard lock(mu_);
    Admit(key, rows);
  }

  // One producer per key, even if the result exceeds the retention budget. A failure reaches every waiter.
  template <class Encode>
  VisionTokenHandle GetOrEncode(const VisionTokenKey& key, size_t elements, Encode&& encode,
                                std::string_view control = "auto") {
    ValidateVisionCacheControl(control);
    auto produce = [&] { return Checked(std::make_shared<const VisionTokenRows>(encode()), elements); };
    if (control == "bypass") return produce();
    std::shared_future<VisionTokenHandle> wait;
    std::optional<std::promise<VisionTokenHandle>> producer;
    {
      std::lock_guard lock(mu_);
      if (control == "auto") {
        if (auto rows = Find(key)) return Checked(rows, elements);
      }
      if (auto it = flights_.find(key); it != flights_.end()) {
        wait = it->second;
        ++waits_;
      } else {
        flights_.emplace(key, producer.emplace().get_future().share());
      }
    }
    if (!producer) return Checked(wait.get(), elements);
    try {
      auto rows = produce();
      std::lock_guard lock(mu_);
      Admit(key, rows);
      producer->set_value(rows);
      flights_.erase(key);
      return rows;
    } catch (...) {
      std::lock_guard lock(mu_);
      producer->set_exception(std::current_exception());
      flights_.erase(key);
      throw;
    }
  }

 private:
  struct Entry {
    VisionTokenHandle rows;
    std::list<VisionTokenKey>::iterator position;
  };
  static VisionTokenHandle Checked(const VisionTokenHandle& rows, size_t elements) {
    if (!elements || rows->Size() != elements) throw std::invalid_argument("vision token shape mismatch");
    return rows;
  }
  VisionTokenHandle Find(const VisionTokenKey& key) {
    const auto it = entries_.find(key);
    if (it == entries_.end()) return {};
    order_.splice(order_.begin(), order_, it->second.position);
    return it->second.rows;
  }
  void Admit(const VisionTokenKey& key, const VisionTokenHandle& rows) {
    const size_t charge = rows->Bytes();
    if (auto it = entries_.find(key); it != entries_.end()) {
      bytes_ -= it->second.rows->Bytes();
      order_.erase(it->second.position);
      entries_.erase(it);
    }
    // Even an oversized refresh invalidates the earlier result. Keep unrelated entries in that case.
    if (charge > budget_) return;
    while (bytes_ > budget_ - charge || entries_.size() >= kMaxEntries) {
      auto victim = entries_.find(order_.back());
      bytes_ -= victim->second.rows->Bytes();
      entries_.erase(victim);
      order_.pop_back();
    }
    order_.push_front(key);
    try {
      entries_.emplace(key, Entry{rows, order_.begin()});
    } catch (...) {
      order_.pop_front();
      throw;
    }
    bytes_ += charge;
  }

  const size_t budget_;
  mutable std::mutex mu_;
  std::shared_ptr<std::atomic<size_t>> pinned_;
  size_t bytes_ = 0;
  uint64_t waits_ = 0;
  std::list<VisionTokenKey> order_;
  std::map<VisionTokenKey, Entry> entries_;
  std::map<VisionTokenKey, std::shared_future<VisionTokenHandle>> flights_;
};

struct VisionTokenSpan {
  int offset = 0, end = 0;
  VisionTokenHandle rows;
  VisionTokenPin pending;
  VisionTokenKey key;

  VisionTokenSpan() = default;
  VisionTokenSpan(int start, int stop, std::vector<float> values)
      : offset(start), end(stop), rows(std::make_shared<const VisionTokenRows>(std::move(values))) {}
};

// Pin only the next duplicate, not every previous image. Its span stays empty until that file also passes
// verification. Bypassed images can also share rows across chunks within the duplicate budget.
template <class Images, class Encode>
void BindVisionSpan(VisionTokenCache& cache, const VisionTokenKey& key, std::string_view control,
                    const Images& images, std::vector<VisionTokenSpan>& spans, size_t i, int end, int hidden,
                    Encode&& encode) {
  ValidateVisionCacheControl(control);
  if (spans.size() != images.size() || i >= images.size() || hidden <= 0 || images[i].offset < 0 || end <= images[i].offset)
    throw std::invalid_argument("invalid vision token span");
  auto& current = spans[i];
  const auto& img = images[i];
  const size_t size = size_t(end - img.offset) * size_t(hidden);
  current.rows = current.pending.Take();
  if (!current.rows || current.key != key || current.rows->Size() != size)
    current.rows = cache.GetOrEncode(key, size, std::forward<Encode>(encode), control);
  current.key = key;
  current.offset = img.offset;
  current.end = end;
  const auto lower = [](unsigned char c) { return c >= 'A' && c <= 'Z' ? c + ('a' - 'A') : int(c); };
  for (size_t j = i + 1; j < images.size(); ++j) {
    const auto& next = images[j];
    if (next.height == img.height && next.width == img.width &&
        std::ranges::equal(next.digest, img.digest, {}, lower, lower)) {
      spans[j].pending = cache.Pin(current.rows);
      spans[j].key = key;
      break;
    }
  }
}

inline void ReleaseConsumedImageSpans(auto& request, size_t cursor_end) noexcept {
  for (size_t i = 0; i < request.encoded_spans.size(); ++i) {
    auto& span = request.encoded_spans[i];
    if (request.encoded_image_flags[i] == 1u && size_t(span.end) <= cursor_end) {
      span.rows.reset();
      request.encoded_image_flags[i] = 2u;
    }
  }
}

}  // namespace crucible
