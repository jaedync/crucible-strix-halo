// Host state layout and memory footprint helpers for inkling2_loop:
// 48 logical applications (40 sliding-window + 8 full-attention KV caches),
// 48 x 4 FP32 short-convolution ring buffers, and 9-slot AttnRes carry sizing.
#pragma once

#include "arena_plan.h"
#include "geometry.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace crucible::inkling2 {

inline constexpr int kSconvStatesPerApp = 4;  // 0: k_sconv, 1: v_sconv, 2: post_attn, 3: post_mlp

// Exact BF16 KV cache bytes per token across all full-attention logical applications (8 apps in Mini = 32 KiB).
constexpr uint64_t TokenFullKvBytes(const Inkling2Geometry& g, int elem_bytes = 2) noexcept {
  if (elem_bytes <= 0) return 0;
  return uint64_t(g.TotalFullApps()) * 2ULL * uint64_t(g.kv_heads) * uint64_t(g.head_dim) * uint64_t(elem_bytes);
}

// Fixed BF16 KV ring bytes across all sliding-window logical applications (40 apps x 1024 in Mini = 160 MiB).
constexpr uint64_t FixedSwaKvBytes(const Inkling2Geometry& g, int elem_bytes = 2) noexcept {
  if (elem_bytes <= 0) return 0;
  return uint64_t(g.TotalSlidingApps()) * uint64_t(g.sliding_window) * 2ULL * uint64_t(g.kv_heads) *
         uint64_t(g.head_dim) * uint64_t(elem_bytes);
}

// Fixed FP32 short-convolution state bytes across all logical applications (48 apps in Mini = 4.88 MiB).
constexpr uint64_t FixedConvBytes(const Inkling2Geometry& g) noexcept {
  const uint64_t kv_dim = uint64_t(g.kv_heads) * uint64_t(g.head_dim);
  const uint64_t channels_per_app = 2ULL * kv_dim + 2ULL * uint64_t(g.hidden);
  return uint64_t(g.LogicalApps()) * channels_per_app * uint64_t(g.sconv_kernel) * sizeof(float);
}

// Multi-slot AttnRes carry scratch bytes for a chunk of seq_len tokens.
constexpr uint64_t CarryScratchBytes(const Inkling2Geometry& g, int seq_len, int elem_bytes = 2) noexcept {
  if (seq_len <= 0 || elem_bytes <= 0) return 0;
  return uint64_t(seq_len) * uint64_t(g.CarryWidth()) * uint64_t(elem_bytes);
}

// Total per-stream target KV + short-conv state bytes at max_ctx.
constexpr uint64_t TotalStreamBytes(const Inkling2Geometry& g, int max_ctx, int kv_elem_bytes = 2) noexcept {
  if (max_ctx <= 0 || kv_elem_bytes <= 0) return 0;
  const uint64_t swa_cap = uint64_t(std::min(max_ctx, g.sliding_window));
  const uint64_t swa_bytes = uint64_t(g.TotalSlidingApps()) * swa_cap * 2ULL * uint64_t(g.kv_heads) *
                             uint64_t(g.head_dim) * uint64_t(kv_elem_bytes);
  return swa_bytes + uint64_t(max_ctx) * TokenFullKvBytes(g, kv_elem_bytes) + FixedConvBytes(g);
}

// Per-application causal short-conv history ring storing the previous (k - 1) vectors in FP32.
struct ConvRing {
  int channels = 0;
  int hist_len = 0;  // sconv_kernel - 1
  // Stored newest-last: index (hist_len - 1) is lag 1, index 0 is lag (k - 1).
  std::vector<float> buf;

  void Init(int ch, int kernel_size) {
    channels = ch;
    hist_len = kernel_size > 1 ? kernel_size - 1 : 0;
    buf.assign(size_t(hist_len) * size_t(channels), 0.0f);
  }

  void Reset() { std::fill(buf.begin(), buf.end(), 0.0f); }

  // Returns pointer to vector from `lag` steps back (1 <= lag <= hist_len).
  const float* AtLag(int lag) const noexcept {
    return buf.data() + size_t(hist_len - lag) * size_t(channels);
  }

  // Shifts history left by 1 and stores `cur` as lag 1 for the next token.
  void Push(const float* cur) {
    if (hist_len <= 0) return;
    const size_t ch = size_t(channels);
    for (int i = 0; i + 1 < hist_len; ++i) {
      std::copy_n(buf.data() + size_t(i + 1) * ch, ch, buf.data() + size_t(i) * ch);
    }
    std::copy_n(cur, ch, buf.data() + size_t(hist_len - 1) * ch);
  }
};

struct AppKvCache {
  bool is_sliding = false;
  int capacity = 0;
  int kv_dim = 0;
  std::vector<float> k;  // [capacity, kv_dim]
  std::vector<float> v;  // [capacity, kv_dim]

  std::shared_ptr<uint8_t*[]> pages;
  int visit = 0;

  void Init(bool sliding, int cap, int dim, std::shared_ptr<uint8_t*[]> table = {}, int full_visit = 0) {
    pages = std::move(table);
    visit = full_visit;
    is_sliding = sliding;
    capacity = cap;
    kv_dim = dim;
    if (pages) return;
    k.assign(size_t(cap) * size_t(dim), 0.0f);
    v.assign(size_t(cap) * size_t(dim), 0.0f);
  }

  void Reset() {
    std::fill(k.begin(), k.end(), 0.0f);
    std::fill(v.begin(), v.end(), 0.0f);
  }

  float* Row(int pos, bool value) noexcept {
    if (pages) {
      const auto pair = KvPages{pages.get(), visit}.Row<float>(nullptr, nullptr, pos, kv_dim);
      return value ? pair.v : pair.k;
    }
    return (value ? v : k).data() + size_t(is_sliding ? pos % capacity : pos) * kv_dim;
  }

  void Write(int pos, const float* k_vec, const float* v_vec) {
    const int idx = is_sliding ? (pos % capacity) : pos;
    if (idx < 0 || idx >= capacity) throw std::out_of_range("inkling2: KV cache capacity exceeded");
    std::copy_n(k_vec, size_t(kv_dim), Row(pos, false));
    std::copy_n(v_vec, size_t(kv_dim), Row(pos, true));
  }

  const float* KeyAt(int pos) const noexcept {
    return const_cast<AppKvCache*>(this)->Row(pos, false);
  }

  const float* ValAt(int pos) const noexcept {
    return const_cast<AppKvCache*>(this)->Row(pos, true);
  }
};

struct Inkling2State {
  Inkling2Geometry geom;
  Inkling2Route route;
  int max_ctx = 0;
  int pos = 0;
  std::vector<AppKvCache> kv;       // indexed by cache_slot 0..LogicalApps()-1
  std::vector<ConvRing> conv_k;     // state_idx 0
  std::vector<ConvRing> conv_v;     // state_idx 1
  std::vector<ConvRing> conv_attn;  // state_idx 2
  std::vector<ConvRing> conv_mlp;   // state_idx 3

  std::shared_ptr<uint8_t*[]> page_table;

  Inkling2State(const Inkling2Geometry& g, int max_context, bool paged = false)
      : geom(g), max_ctx(max_context), pos(0) {
    if (!g.IsValid() || max_context <= 0) throw std::invalid_argument("inkling2: invalid state geometry or context");
    const int apps = g.LogicalApps();
    const int kv_dim = g.kv_heads * g.head_dim;
    kv.resize(size_t(apps));
    conv_k.resize(size_t(apps));
    conv_v.resize(size_t(apps));
    conv_attn.resize(size_t(apps));
    conv_mlp.resize(size_t(apps));
    if (paged) page_table = std::make_shared<uint8_t*[]>((size_t(max_ctx) + KvPages::kRows - 1) / KvPages::kRows + 1);
    int visit = 0;
    for (const AppStep& s : g.BuildSchedule()) {
      const int slot = s.cache_slot;
      const int cap = s.is_full ? max_context : g.sliding_window;
      kv[size_t(slot)].Init(!s.is_full, cap, kv_dim, s.is_full ? page_table : nullptr, s.is_full ? visit++ : 0);
      conv_k[size_t(slot)].Init(kv_dim, g.sconv_kernel);
      conv_v[size_t(slot)].Init(kv_dim, g.sconv_kernel);
      conv_attn[size_t(slot)].Init(g.hidden, g.sconv_kernel);
      conv_mlp[size_t(slot)].Init(g.hidden, g.sconv_kernel);
    }
  }

  void Reset() {
    pos = 0;
    for (auto& c : kv) c.Reset();
    for (auto& c : conv_k) c.Reset();
    for (auto& c : conv_v) c.Reset();
    for (auto& c : conv_attn) c.Reset();
    for (auto& c : conv_mlp) c.Reset();
  }
};

}  // namespace crucible::inkling2
