// SPDX-License-Identifier: Apache-2.0
// Native prefill DSA gather with loads ahead of their use. Bitwise equal to GatherAttentionFp8Compact.
//
// That kernel loads the values of each 16-row subtile after the sums of the subtile before it: eight
// dependent loads and 16 barriers for each 128 rows. Here, the values of all eight subtiles load during
// the scores, the row pointers and scales load one block ahead, and a register transpose replaces the
// LDS stage. Each operation and its order stay the same.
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
using dsa_detail::unpack_e4m3_16;

constexpr int kSplits = 2, kBlock = 128, kSubtiles = kBlock / 16;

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

template <int Mask>
__device__ __forceinline__ uint32_t Peer(uint32_t x) {
  return __builtin_amdgcn_mov_dpp(x, 0x160 | Mask, 15, 15, true);
}

// Transpose 16 x 16 bytes in one half-wave. Lane l starts with row l and ends with column l.
__device__ __forceinline__ DsaU32x4 TransposeBytes(DsaU32x4 x, int l) {
  const bool b3 = l & 8, b2 = l & 4;
  const uint32_t r0 = Peer<8>(b3 ? x[0] : x[2]), r1 = Peer<8>(b3 ? x[1] : x[3]);
  x = b3 ? DsaU32x4{r0, r1, x[2], x[3]} : DsaU32x4{x[0], x[1], r0, r1};
  const uint32_t s0 = Peer<4>(b2 ? x[0] : x[1]), s1 = Peer<4>(b2 ? x[2] : x[3]);
  x = b2 ? DsaU32x4{s0, x[1], s1, x[3]} : DsaU32x4{x[0], s0, x[2], s1};
  const uint32_t half = (l & 2) ? 0x03020706u : 0x05040100u, byte = (l & 1) ? 0x03070105u : 0x06020400u;
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __builtin_amdgcn_perm(Peer<2>(x[i]), x[i], half);
#pragma unroll
  for (int i = 0; i < 4; ++i) x[i] = __builtin_amdgcn_perm(Peer<1>(x[i]), x[i], byte);
  return x;
}

// Same operations as native_attend::detail::ScoreKeysBlock. The eight loads of a half start together.
// An empty row reads idle bytes: each byte is a finite number, and the row gets the score -inf.
__device__ __forceinline__ void ScoreRows(GatherStage& lds, const DsaKvRow* row, const uint8_t* idle, int key, int l16,
                                          int half) {
  const bool valid = row != nullptr;
  const uint8_t* bytes = valid ? row->k : idle;
  const float s0 = valid ? row->scale[0] : 0.0f, s1 = valid ? row->scale[1] : 0.0f;
  F8 acc[2] = {};
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    DsaU32x4 raw[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) __builtin_memcpy(&raw[j], bytes + (8 * part + j) * 16, 16);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[part] =
          __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(lds.query[8 * part + j][l16], unpack_e4m3_16(raw[j]), acc[part]);
  }
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const int head = 2 * h + half;
    const float scale = lds.query_scale[head];
    const float d0 = (acc[0][h] == 0.0f || s0 == 0.0f) ? 0.0f : (acc[0][h] * 0.0625f) * (s0 * scale);
    const float d1 = (acc[1][h] == 0.0f || s1 == 0.0f) ? 0.0f : (acc[1][h] * 0.0625f) * (s1 * scale);
    lds.score[key][head] = valid ? (d0 + d1) : -inf;
  }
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

// Same operations as native_attend::detail::AccumulatePvSubtile.
__device__ __forceinline__ void AccumulateSubtile(const GatherStage& lds, const DsaU32x4& raw, int group, int subtile,
                                                  int l16, int half, F8 (&acc)[2]) {
  const F16x16 p = lds.weight[group][subtile][l16];
  const float down = lds.down[group][subtile];
  const DsaU32x4 own = TransposeBytes(raw, l16);
  DsaU32x4 peer;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    peer[i] = __builtin_amdgcn_permlanex16(own[i], own[i], 0x76543210u, 0xfedcba98u, false, false);
  F8 t0 = {}, t1 = {};
  t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p, unpack_e4m3_16(half ? peer : own), t0);
  t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p, unpack_e4m3_16(half ? own : peer), t1);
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
  const auto resolve = [&](int id) {
    return dsa_detail::selected_row<false>(cache, batch.kv_segs, batch.page_ids, nullptr, id, visible, visible);
  };

  native_attend::detail::NormalizeQueryHead<Pow2Scale>(query, r, t, lds.query, lds.query_scale);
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
    row = resolve(id);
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
  F8 acc[2] = {};
  int parity = 0;
#pragma unroll 1
  for (int base = split * kBlock; base < span; base += kBlock * kSplits, parity ^= 1) {
    DsaU32x4 values[kSubtiles];
    int32_t live = 0;
#pragma unroll
    for (int s = 0; s < kSubtiles; ++s) {
      const DsaKvRow* source = lds.rows[parity][16 * s + l16];
      __builtin_memcpy(&values[s], (source ? source->v : idle) + wave * 32 + half * 16, 16);
      live |= int32_t(source != nullptr) << s;
    }
    if (owns_row) advance(base + 2 * kSplits * kBlock + t);
    const int key = wave * 16 + l16;
    ScoreRows(lds, lds.rows[parity][key], idle, key, l16, half);
    panel_barrier();
    native_attend::detail::OnlineSoftmaxBlock(t, lds.score, lds.rescale, maximum, denominator);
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
      if (base + 16 * s >= span) break;
      // An empty row needs zero values: a zero weight times an idle value still changes the last bit of a WMMA sum.
      AccumulateSubtile(lds, values[s] & uint32_t(__builtin_amdgcn_sbfe(live, s, 1)), group, s, l16, half, acc);
    }
    if (owns_row) publish(parity ^ 1);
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
