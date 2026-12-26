// SPDX-License-Identifier: Apache-2.0
// Native prefill DSA gather with loads ahead of their use. The panel is bitwise equal to the one that
// GatherAttentionFp8Compact gives.
//
// That kernel loads the values of each 16-row subtile after the sums of the subtile before it: eight
// dependent loads and 16 barriers for each 128 rows. Here, the keys and values of a block load during the
// sums of the block before it, and a register transpose replaces the LDS stage. Each rounded operation and its
// order stay the same.
#pragma once

#include "native_attend.h"

namespace crucible::nemochonk::kernels::native_gather {

using native_attend::CompactPartial;

namespace detail {

using dsa_detail::DsaU32x4;
using dsa_detail::F16x16;
using dsa_detail::F8;
using dsa_detail::inf;
using dsa_detail::panel_barrier;
using dsa_detail::panel_peer;

constexpr int kSplits = 2, kBlock = 128, kSubtiles = kBlock / 16;
constexpr uint32_t kHalfMask = 0xbf80bf80u;  // Sign, the four low exponent bits and three mantissa bits.

struct GatherStage {
  F16x16 query[16][16];
  float query_scale[16];
  const DsaKvRow* rows[2][kBlock];     // [block parity][row]
  float value_scale[2][2][kBlock];     // [block parity][scale group][row]
  float score[kBlock][20];
  float rescale[16];
  F16x16 weight[2][kSubtiles][16];     // [scale group][subtile][head]
  float peak[2][kSubtiles][20], down[2][kSubtiles];
};

extern "C" __device__ float MulZero(float, float) __asm__("llvm.amdgcn.fmul.legacy");  // 0 times anything is +0.

// expf for x <= 0: the library sequence without its range check for large x.
__device__ __forceinline__ float ExpDown(float x) {
#pragma clang fp contract(off)
  const float p = x * 0x1.715476p+0f, n = rintf(p);
  const float q = fmaf(x, 0x1.4ae0bep-26f, fmaf(x, 0x1.715476p+0f, -p));
  const float y = __builtin_amdgcn_ldexpf(__builtin_amdgcn_exp2f((p - n) + q), int(n));
  return x < -0x1.9d1da0p+6f ? 0.f : y;
}

// Two E4M3FN bytes, each in the high byte of a half, to exact FP16 halves. The product also makes the small bytes
// normal numbers: WMMA aligns its terms by their exponents, so subnormal halves change the last bit of some sums.
__device__ __forceinline__ uint32_t ToHalves(uint32_t high_bytes) {
  using Shorts = short __attribute__((ext_vector_type(2)));
  using Halves = _Float16 __attribute__((ext_vector_type(2)));
  const uint32_t bits = __builtin_bit_cast(uint32_t, Shorts(__builtin_bit_cast(Shorts, high_bytes) >> 1)) & kHalfMask;
  return __builtin_bit_cast(uint32_t, Halves(__builtin_bit_cast(Halves, bits) * _Float16(256.f)));
}
__device__ __forceinline__ F16x16 ToHalves(DsaU32x4 raw) {
  uint32_t words[8];
#pragma unroll
  for (int d = 0; d < 4; ++d) {
    words[2 * d] = ToHalves(__builtin_amdgcn_perm(0u, raw[d], 0x010c000cu));
    words[2 * d + 1] = ToHalves(__builtin_amdgcn_perm(0u, raw[d], 0x030c020cu));
  }
  return __builtin_bit_cast(F16x16, words);
}

template <int Mask>
__device__ __forceinline__ uint32_t Peer(uint32_t x) {
  return __builtin_amdgcn_mov_dpp(x, 0x160 | Mask, 15, 15, true);
}

// In the lanes of the mask: mine. In the others: the value of theirs in lane ^ Mask. One operation, which the
// compiler does not make from a select and a DPP move.
template <int Mask>
__device__ __forceinline__ uint32_t PeerUnless(uint32_t lanes, uint32_t theirs, uint32_t mine) {
  static_assert(Mask == 4 || Mask == 8);
  uint32_t out;
  if constexpr (Mask == 8) {
    asm("v_cndmask_b32_e64_dpp %0, %1, %2, %3 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=&v"(out) : "v"(theirs), "v"(mine), "s"(lanes));
  } else {
    asm("v_cndmask_b32_e64_dpp %0, %1, %2, %3 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
        : "=&v"(out) : "v"(theirs), "v"(mine), "s"(lanes));
  }
  return out;
}

// Transpose 16 x 16 bytes in one half-wave: lane l starts with row l and ends with column l, as FP16 halves.
__device__ __forceinline__ F16x16 TransposeToHalves(DsaU32x4 x, int l) {
  constexpr uint32_t b3 = 0xff00ff00u, b2 = 0xf0f0f0f0u;  // The lanes with bit 3 or bit 2.
  x = DsaU32x4{PeerUnless<8>(~b3, x[2], x[0]), PeerUnless<8>(~b3, x[3], x[1]), PeerUnless<8>(b3, x[0], x[2]),
               PeerUnless<8>(b3, x[1], x[3])};
  x = DsaU32x4{PeerUnless<4>(~b2, x[1], x[0]), PeerUnless<4>(b2, x[0], x[1]), PeerUnless<4>(~b2, x[3], x[2]),
               PeerUnless<4>(b2, x[2], x[3])};
  const uint32_t half = (l & 2) ? 0x03020706u : 0x05040100u;
  const uint32_t low = (l & 1) ? 0x010c050cu : 0x040c000cu, high = (l & 1) ? 0x030c070cu : 0x060c020cu;
  uint32_t words[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t y = __builtin_amdgcn_perm(Peer<2>(x[i]), x[i], half);
    words[2 * i] = ToHalves(__builtin_amdgcn_perm(Peer<1>(y), y, low));
    words[2 * i + 1] = ToHalves(__builtin_amdgcn_perm(Peer<1>(y), y, high));
  }
  return __builtin_bit_cast(F16x16, words);
}

// A global load. A flat load also waits for the LDS.
__device__ __forceinline__ DsaU32x4 LoadBytes(const uint8_t* p) {
  using Word4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
  return *(const __attribute__((address_space(1))) Word4*)p;
}

// The bytes and scales of one key row. An empty row reads idle bytes, and it gets the score -inf.
struct KeyBytes {
  DsaU32x4 raw[16];
  float s0, s1;
  bool live;

  // Two halves: all 16 loads at one place need too many registers.
  __device__ __forceinline__ void LoadHalf(const DsaKvRow* row, const uint8_t* idle, int half) {
    const uint8_t* bytes = row ? row->k : idle;
#pragma unroll
    for (int i = 8 * half; i < 8 * half + 8; ++i) raw[i] = LoadBytes(bytes + 16 * i);
  }
  __device__ __forceinline__ void LoadScale(const DsaKvRow* row) {
    live = row != nullptr;
    s0 = s1 = 0.f;
    if (live) s0 = row->scale[0], s1 = row->scale[1];
  }
};

// Pin P@V WMMA operands into distinct VGPR banks using VReg_1024 (during AccumulateSubtile, live VGPRs are
// ~116 << 192 so this adds zero peak VGPRs while eliminating all 16/16 3-way P@V bank conflicts).
using GatherU32x32 = unsigned __attribute__((ext_vector_type(32)));

// Same rounded operations as native_attend::detail::ScoreKeysBlock. query_scale has the factor 1/16.
__device__ __forceinline__ void ScoreRows(GatherStage& lds, const KeyBytes& row, int key, int l16, int half) {
  F8 acc[2] = {};
#pragma unroll
  for (int part = 0; part < 2; ++part)
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[part] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds.query[8 * part + j][l16],
                                                             ToHalves(row.raw[8 * part + j]), acc[part]);
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const int head = 2 * h + half;
    const float scale = lds.query_scale[head];
    const float d0 = MulZero(acc[0][h], row.s0 * scale), d1 = MulZero(acc[1][h], row.s1 * scale);
    lds.score[key][head] = row.live ? (d0 + d1) : -inf;
  }
}

// native_attend::detail::OnlineSoftmaxBlock with ExpDown.
__device__ __forceinline__ void Softmax(int t, float (&score)[kBlock][20], float (&rescale)[16], float& maximum,
                                        float& denominator) {
  const int head = t >> 4, lane = t & 15;
  float peak = maximum, s[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) s[j] = score[lane + 16 * j][head], peak = fmaxf(peak, s[j]);
  peak = fmaxf(peak, panel_peer<8>(peak));
  peak = fmaxf(peak, panel_peer<4>(peak));
  peak = fmaxf(peak, panel_peer<2>(peak));
  peak = fmaxf(peak, panel_peer<1>(peak));
  float local = 0.0f;
  const float origin = peak == -inf ? 0.0f : peak;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float p = ExpDown(s[j] - origin);
    local += p;
    score[lane + 16 * j][head] = p;
  }
  local += panel_peer<8>(local);
  local += panel_peer<4>(local);
  local += panel_peer<2>(local);
  local += panel_peer<1>(local);
  const float scale = ExpDown(maximum - origin);
  denominator = fmaf(denominator, scale, local);
  maximum = peak;
  if (!lane) rescale[head] = scale;
}

// The scaled FP16 weights of one head and subtile. All waves of a scale group share them.
__device__ __forceinline__ void StageWeights(GatherStage& lds, int parity, int group, int subtile, int head) {
  float scale[16], top = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    scale[i] = lds.value_scale[parity][group][16 * subtile + i];
    top = fmaxf(top, scale[i]);
  }
  const bool tiny = top > 0.0f && top < 0x1p-64f;
  const float scale_up = tiny ? 0x1p64f : 1.0f;
  float weight[16], peak = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    weight[i] = lds.score[16 * subtile + i][head] * (scale[i] * scale_up);
    peak = fmaxf(peak, weight[i]);
  }
  const float up = (peak > 0.0f && peak < 0x1p-120f) ? 0x1p64f : (peak > 0x1p120f ? 0x1p-64f : 1.0f);
  const float inverse = peak > 0.0f ? 1.0f / (peak * up) : 0.0f;
  F16x16 p;
#pragma unroll
  for (int i = 0; i < 16; ++i) p[i] = _Float16((weight[i] * up) * inverse);
  lds.weight[group][subtile][head] = p;
  lds.peak[group][subtile][head] = peak;
  if (!head) lds.down[group][subtile] = tiny ? 0x1p-64f : 1.0f;
}

// Same rounded operations as native_attend::detail::AccumulatePvSubtile.
__device__ __forceinline__ void AccumulateSubtile(const GatherStage& lds, const DsaU32x4& raw, int group, int subtile,
                                                  int l16, int half, const F8& zero, F8 (&acc)[2]) {
  const F16x16 p = lds.weight[group][subtile][l16];
  // One value for the wave, in an SGPR, so that two of the sums below issue together.
  const float down = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(lds.down[group][subtile])));
  const F16x16 values = TransposeToHalves(raw, l16);
  unsigned pw[8], own[8], first[8], second[8];
  __builtin_memcpy(pw, &p, 32);
  __builtin_memcpy(own, &values, 32);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t peer = __builtin_amdgcn_permlanex16(own[i], own[i], 0x76543210u, 0xfedcba98u, true, true);
    first[i] = half ? peer : own[i];
    second[i] = half ? own[i] : peer;
  }
  GatherU32x32 ops;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ops[2 + i] = pw[i];
    ops[11 + i] = first[i];
    ops[19 + i] = second[i];
  }
  asm volatile("" : "+v"(ops));
  const F16x16 p_b = __builtin_bit_cast(F16x16, __builtin_shufflevector(ops, ops, 2, 3, 4, 5, 6, 7, 8, 9));
  const F16x16 f_b = __builtin_bit_cast(F16x16, __builtin_shufflevector(ops, ops, 11, 12, 13, 14, 15, 16, 17, 18));
  const F16x16 s_b = __builtin_bit_cast(F16x16, __builtin_shufflevector(ops, ops, 19, 20, 21, 22, 23, 24, 25, 26));
  const F8 t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_b, f_b, zero);
  const F8 t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p_b, s_b, zero);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float top = lds.peak[group][subtile][2 * i + half];
    acc[0][i] = fmaf(t0[i] * top, down, acc[0][i]);
    acc[1][i] = fmaf(t1[i] * top, down, acc[1][i]);
  }
}

template <bool Pow2Scale>
static __global__ void __launch_bounds__(256)
    GatherRows(const float* __restrict__ query, const DsaKvRow* __restrict__ cache, const int* __restrict__ ids,
               DsaBatch batch, int k, CompactPartial* __restrict__ partials) {
  __shared__ GatherStage lds;
  const int t = threadIdx.x, wave = t >> 5, l16 = t & 15, half = (t >> 4) & 1, group = wave >> 2;
  const int r = blockIdx.y, split = blockIdx.x, visible = batch.visible(r), span = min(k, visible);
  const int* row_ids = ids ? ids + size_t(r) * k : nullptr;
  const auto* idle = reinterpret_cast<const uint8_t*>(query);  // Readable bytes for the loads of empty rows.
  const auto load_id = [&](int pos) { return pos >= span ? -1 : row_ids ? row_ids[pos] : pos; };

  native_attend::detail::NormalizeQueryHead<Pow2Scale>(query, r, t, lds.query, lds.query_scale);
  if (!l16) lds.query_scale[t >> 4] *= 0.0625f;
  const DsaKvRow* row = nullptr;
  float scale[2] = {};
  int id = -1;
  const bool owns_row = t < kBlock;
  const auto publish = [&](int parity) {
    lds.rows[parity][t] = row;
    lds.value_scale[parity][0][t] = scale[0];
    lds.value_scale[parity][1][t] = scale[1];
  };
  const auto advance = [&](int next) {
    row = dsa_detail::selected_row<false>(cache, batch.kv_segs, batch.page_ids, nullptr, id, visible, visible);
    scale[0] = row ? row->scale[2] : 0.0f;
    scale[1] = row ? row->scale[3] : 0.0f;
    id = load_id(next);
  };
  if (owns_row) {
    id = load_id(split * kBlock + t);
    advance((split + kSplits) * kBlock + t);
    publish(0);
  }
  panel_barrier();

  float maximum = -inf, denominator = 0.0f;
  F8 acc[2] = {}, zero;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float z = 0.f;
    asm("" : "+v"(z));  // Keep the zeros in registers: the compiler makes them again for each product otherwise.
    zero[i] = z;
  }
  const int key = wave * 16 + l16;
  KeyBytes keys;
  DsaU32x4 values[kSubtiles];
  int32_t live = 0, coming = 0;
  const auto load_value = [&](int parity, int s) {
    const DsaKvRow* source = lds.rows[parity][16 * s + l16];
    values[s] = LoadBytes((source ? source->v : idle) + wave * 32 + half * 16);
    coming |= int32_t(source != nullptr) << s;
  };
#pragma unroll
  for (int s = 0; s < kSubtiles; ++s) load_value(0, s);
  keys.LoadHalf(lds.rows[0][key], idle, 0);
  keys.LoadHalf(lds.rows[0][key], idle, 1);
  keys.LoadScale(lds.rows[0][key]);
  int parity = 0;
#pragma unroll 1
  for (int base = split * kBlock; base < span; base += kBlock * kSplits, parity ^= 1) {
    live = coming;
    coming = 0;
    if (owns_row) advance(base + 2 * kSplits * kBlock + t);
    ScoreRows(lds, keys, key, l16, half);
    if (owns_row) publish(parity ^ 1);
    panel_barrier();
    keys.LoadHalf(lds.rows[parity ^ 1][key], idle, 0);
    Softmax(t, lds.score, lds.rescale, maximum, denominator);
    panel_barrier();
    StageWeights(lds, parity, t >> 7, (t >> 4) & 7, l16);
    panel_barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float rescale = lds.rescale[2 * i + half];
      acc[0][i] *= rescale;
      acc[1][i] *= rescale;
    }
#pragma unroll
    for (int s = 0; s < kSubtiles; ++s) {
      if (base + 16 * s >= span) break;  // Then this block is the last one.
      // An empty row needs zero values: a zero weight times an idle value still changes the last bit of a WMMA sum.
      AccumulateSubtile(lds, values[s] & uint32_t(__builtin_amdgcn_sbfe(live, s, 1)), group, s, l16, half, zero, acc);
      load_value(parity ^ 1, s);
    }
    keys.LoadHalf(lds.rows[parity ^ 1][key], idle, 1);
    keys.LoadScale(lds.rows[parity ^ 1][key]);
    panel_barrier();
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    auto& partial = partials[(size_t(r) * 16u + size_t(2 * i + half)) * kSplits + split];
    partial.numerator[wave * 32 + l16] = acc[0][i];
    partial.numerator[wave * 32 + 16 + l16] = acc[1][i];
  }
  if (!l16) {
    auto& partial = partials[(size_t(r) * 16u + size_t(t >> 4)) * kSplits + split];
    partial.denominator = denominator;
    partial.maximum = maximum;
  }
}

}  // namespace detail

// Same contract and output bits as native_attend::LaunchGatherFp8Panel.
template <bool Pow2Scale = false>
inline hipError_t LaunchGatherPanel(const float* q, const DsaKvRow* cache, const int* ids, uint16_t* panel_out,
                                    int row_base, DsaBatch batch, int count, CompactPartial* scratch,
                                    hipStream_t stream) {
  if (!batch.valid() || count < 0 || count > kDsaTopK || row_base < 0) return hipErrorInvalidValue;
  if (!batch.queries) return hipSuccess;
  if (!q || !panel_out || !scratch || (batch.context && !cache && (!batch.kv_segs || !batch.page_ids)) ||
      (count && !ids))
    return hipErrorInvalidValue;
  detail::GatherRows<Pow2Scale><<<dim3(detail::kSplits, batch.queries), 256, 0, stream>>>(q, cache, ids, batch, count,
                                                                                        scratch);
  const auto status = hipGetLastError();
  if (status != hipSuccess) return status;
  return native_attend::LaunchMergeCompactPanel(scratch, panel_out, batch.queries, row_base, stream);
}

}  // namespace crucible::nemochonk::kernels::native_gather
