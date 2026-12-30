// NemoChonk Nano: one causal NoPE MQA step, including the FP8 lightning indexer.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace crucible::nemochonk {

// Each row stores a single KV head followed by the corresponding index key.
// Both buffers require 4-byte alignment. Scratch is reusable across layers.
constexpr size_t dsa_row_bytes(bool mtp) { return (mtp ? 1024 : 528) + 132; }
constexpr size_t dsa_scratch_bytes(int capacity) { return 262144 + sizeof(uint32_t) * capacity; }

// q, y: [16, 256]; k, v: [256]; iq: [4, 128]; ik: [128] after LayerNorm;
// iw: [4] before scaling. The caller supplies space for at least pos + 1 rows.
// Only row pos changes. Rewind by replaying from the first rejected position.
// The HIP entry point takes device pointers and enqueues on the default stream.
void gpu_dsa(float* y, const float* q, const float* k, const float* v,
             const float* iq, const float* ik, const float* iw,
             void* cache, void* scratch, int pos, bool mtp);

namespace dsa_detail {

constexpr int topk = 2048;
constexpr int max_context = 1 << 20;
constexpr float index_scale = 0x1.6a09e6p-5f;  // 1 / sqrt(128 * 4)

struct IndexKey {
  uint8_t codes[128];
  float scale;
};

template <bool Mtp> struct Row;

template <> struct Row<false> {
  uint8_t kv[2][256];
  float scales[2][2];
  IndexKey index;
};

template <> struct Row<true> {
  uint16_t kv[2][256];
  IndexKey index;
};

static_assert(sizeof(Row<false>) == dsa_row_bytes(false));
static_assert(sizeof(Row<true>) == dsa_row_bytes(true));

struct Work {
  int selected[topk];  // Always in chronological order, not score order.
  float iq[8][128];
  float weights[8];
  float logits[16][topk];
};
static_assert(sizeof(Work) <= dsa_scratch_bytes(0));

inline uint32_t* score_keys(void* scratch) {
  return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + dsa_scratch_bytes(0));
}

inline void check_args(float* y, const float* q, const float* k, const float* v,
                       const float* iq, const float* ik, const float* iw,
                       void* cache, void* scratch, int pos) {
  if (pos < 0 || pos >= max_context) throw std::out_of_range("NemoChonk DSA position");
  if (!y || !q || !k || !v || !iq || !ik || !iw || !cache || !scratch)
    throw std::invalid_argument("NemoChonk DSA null buffer");
}

// The converted config sets all amax floors to zero. Round amax/448 up
// to a power of two. A zero group has both scale and reciprocal zero.
constexpr float scale_for(float amax) {
  const uint32_t bits = std::bit_cast<uint32_t>(amax / 448.0f);
  return std::bit_cast<float>((bits + 0x7fffffu) & 0x7f800000u);
}

// E4M3FN, nearest even. At 2^14 the FP32 ULP is the FP8 subnormal step.
constexpr uint8_t pack_fp8(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  const uint32_t sign = (bits >> 24) & 128u;
  const uint32_t mag = bits & 0x7fffffffu;
  if (mag > 0x7f800000u) return uint8_t(sign | 127u);
  if (mag >= std::bit_cast<uint32_t>(448.0f)) return uint8_t(sign | 126u);
  if (mag < std::bit_cast<uint32_t>(0x1p-6f)) {
    const float rounded = std::bit_cast<float>(mag) + 0x1p14f;
    return uint8_t(sign | (std::bit_cast<uint32_t>(rounded) - std::bit_cast<uint32_t>(0x1p14f)));
  }
  const uint32_t rounded = mag + 0x7ffffu + ((mag >> 20) & 1u);
  return uint8_t(sign | ((rounded - (120u << 23)) >> 20));
}

constexpr float unpack_fp8(uint8_t code) {
  const uint32_t mag = code & 127u;
  const uint32_t bits = mag < 8 ? std::bit_cast<uint32_t>(float(mag) * 0x1p-9f)
                        : mag == 127 ? 0x7fc00000u : (120u << 23) + (mag << 20);
  return std::bit_cast<float>(bits | (uint32_t(code & 128u) << 24));
}

constexpr uint16_t pack_bf16(float x) {
  const uint32_t bits = std::bit_cast<uint32_t>(x);
  if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x40u);
  return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

constexpr float unpack_bf16(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }

// Order-preserving radix representation: signed zeros tie, NaNs rank last.
constexpr uint32_t score_key(float score) {
  const uint32_t bits = std::bit_cast<uint32_t>(score);
  const uint32_t mag = bits & 0x7fffffffu;
  if (mag > 0x7f800000u) return 0;
  if (mag == 0) return 0x80000000u;
  return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
}

inline float quantize(const float* src, uint8_t* dst) {
  float amax = 0;
  for (int i = 0; i < 128; ++i) amax = std::max(amax, std::abs(src[i]));
  const float scale = scale_for(amax);
  const float inv = scale == 0 ? 0 : 1.0f / scale;
  for (int i = 0; i < 128; ++i) dst[i] = pack_fp8(src[i] * inv);
  return scale;
}

template <bool Mtp>
inline void store_row(Row<Mtp>& row, const float* k, const float* v, const float* ik) {
  row.index.scale = quantize(ik, row.index.codes);
  for (int part = 0; part < 2; ++part) {
    const float* src = part == 0 ? k : v;
    if constexpr (Mtp) {
      for (int i = 0; i < 256; ++i) row.kv[part][i] = pack_bf16(src[i]);
    } else {
      for (int group = 0; group < 2; ++group)
        row.scales[part][group] = quantize(src + group * 128, row.kv[part] + group * 128);
    }
  }
}

template <bool Mtp>
inline float read_kv(const Row<Mtp>& row, int part, int i) {
  if constexpr (Mtp) return unpack_bf16(row.kv[part][i]);
  else return unpack_fp8(row.kv[part][i]) * row.scales[part][i / 128];
}

// Match the wave32 dot order. The indexer reads four adjacent bytes per lane.
template <int Dim, int Pack, class Fetch>
inline float index_dot(const float* q, Fetch fetch) {
  float lane[32]{};
  for (int i = 0; i < Dim; ++i) {
    float& sum = lane[(i / Pack) % 32];
    sum = std::fma(q[i], fetch(i), sum);
  }
  for (int offset = 16; offset; offset /= 2)
    for (int i = 0; i < offset; ++i) lane[i] += lane[i + offset];
  return lane[0];
}

template <bool Mtp>
inline const Row<Mtp>& paged_row_const(const Row<Mtp>* rows, void* const* seg_ptrs, const int32_t* page_ids, int pos) {
  if (!page_ids) return rows[pos];
  const int sp = pos + (Mtp ? 1 : 0);
  const int phys = page_ids[sp >> 6];
  if (seg_ptrs) {
    const auto* seg = static_cast<const Row<Mtp>*>(seg_ptrs[phys >> 10]);
    return seg[size_t(phys & 1023) * 64 + size_t(sp & 63)];
  }
  return rows[size_t(phys) * 64 + size_t(sp & 63)];
}

template <bool Mtp>
inline Row<Mtp>& paged_row_mut(Row<Mtp>* rows, void* const* seg_ptrs, const int32_t* page_ids, int pos) {
  if (!page_ids) return rows[pos];
  const int sp = pos + (Mtp ? 1 : 0);
  const int phys = page_ids[sp >> 6];
  if (seg_ptrs) {
    auto* seg = static_cast<Row<Mtp>*>(seg_ptrs[phys >> 10]);
    return seg[size_t(phys & 1023) * 64 + size_t(sp & 63)];
  }
  return rows[size_t(phys) * 64 + size_t(sp & 63)];
}

template <bool Mtp, int Heads = 4>
inline void select(Work& w, uint32_t* keys, const Row<Mtp>* rows, void* const* seg_ptrs, const int32_t* page_ids, int n,
                   const float* iq, const float* iw) {
  for (int i = 0; i < std::min(n, topk); ++i) w.selected[i] = i;
  if (n <= topk) return;
  static_assert(Heads == 4 || Heads == 8);
  constexpr float factor = Heads == 4 ? index_scale : 1.f / 32;
  for (int h = 0; h < Heads; ++h) {
    IndexKey query;
    query.scale = quantize(iq + h * 128, query.codes);
    w.weights[h] = iw[h] * query.scale * factor;
    for (int i = 0; i < 128; ++i) w.iq[h][i] = unpack_fp8(query.codes[i]);
  }
  // Use a heap here, independent of the GPU radix selector. The root is
  // the worst retained candidate, including the tie break by earlier row.
  auto better = [keys](int a, int b) { return keys[a] == keys[b] ? a < b : keys[a] > keys[b]; };
  auto* ids = w.selected;
  for (int i = 0; i < n; ++i) {
    const auto& key = paged_row_const(rows, seg_ptrs, page_ids, i).index;
    float score = 0;
    for (int h = 0; h < Heads; ++h) {
      const float d = index_dot<128, 4>(w.iq[h], [&](int j) { return unpack_fp8(key.codes[j]); });
      // Round each product before the head reduction. Contracting the second
      // product with the sum breaks exact cancellation and changes top-k ties.
      const volatile float weighted = std::max(0.0f, d) * w.weights[h];
      score += weighted;
    }
    keys[i] = score_key(score * key.scale);
    if (i == topk - 1) std::make_heap(ids, ids + topk, better);
    if (i >= topk && better(i, ids[0])) {
      std::pop_heap(ids, ids + topk, better);
      ids[topk - 1] = i;
      std::push_heap(ids, ids + topk, better);
    }
  }
  std::sort(ids, ids + topk);
}

template <bool Mtp>
inline void attend(float* y, const float* q, const Row<Mtp>* rows, void* const* seg_ptrs, const int32_t* page_ids,
                   Work& w, int count) {
  for (int h = 0; h < 16; ++h) {
    auto* p = w.logits[h];
    float max_logit = -INFINITY;
    for (int i = 0; i < count; ++i) {
      const auto& row = paged_row_const(rows, seg_ptrs, page_ids, w.selected[i]);
      p[i] = index_dot<256, 1>(q + h * 256, [&](int d) { return read_kv(row, 0, d); }) / 16.0f;
      max_logit = std::max(max_logit, p[i]);
    }
    float denom[256]{};
    float partial[16][256]{};
    for (int i = 0; i < count; ++i) {
      const auto& row = paged_row_const(rows, seg_ptrs, page_ids, w.selected[i]);
      const float weight = std::exp(p[i] - max_logit);
      denom[i % 256] += weight;
      auto& sum = partial[i % 16];
      for (int d = 0; d < 256; ++d) sum[d] = std::fma(weight, read_kv(row, 1, d), sum[d]);
    }
    for (int stride = 128; stride; stride /= 2)
      for (int i = 0; i < stride; ++i) denom[i] += denom[i + stride];
    for (int d = 0; d < 256; ++d) {
      float acc = 0;
      for (int i = 0; i < 8; ++i) acc += partial[i][d] + partial[i + 8][d];
      y[h * 256 + d] = acc / denom[0];
    }
  }
}

template <bool Mtp>
inline void step(float* y, const float* q, const float* k, const float* v,
                 const float* iq, const float* ik, const float* iw, void* cache, void* const* seg_ptrs,
                 const int32_t* page_ids, void* scratch, int pos) {
  auto* rows = static_cast<Row<Mtp>*>(cache);
  auto& work = *static_cast<Work*>(scratch);
  store_row(paged_row_mut(rows, seg_ptrs, page_ids, pos), k, v, ik);
  select(work, score_keys(scratch), rows, seg_ptrs, page_ids, pos + 1, iq, iw);
  attend(y, q, rows, seg_ptrs, page_ids, work, std::min(pos + 1, topk));
}

}  // namespace dsa_detail

inline void cpu_dsa(float* y, const float* q, const float* k, const float* v,
                    const float* iq, const float* ik, const float* iw,
                    void* cache, void* scratch, int pos, bool mtp, const int32_t* page_ids = nullptr,
                    void* const* seg_ptrs = nullptr) {
  dsa_detail::check_args(y, q, k, v, iq, ik, iw, seg_ptrs ? const_cast<void*>(static_cast<const void*>(seg_ptrs)) : cache,
                         scratch, pos);
  if (mtp) dsa_detail::step<true>(y, q, k, v, iq, ik, iw, cache, seg_ptrs, page_ids, scratch, pos);
  else dsa_detail::step<false>(y, q, k, v, iq, ik, iw, cache, seg_ptrs, page_ids, scratch, pos);
}

}  // namespace crucible::nemochonk
