// Message projections preserve the serial wave and channel reduction orders.
#pragma once

#include "../../layers/numerics.h"
#include "gpu_state.h"

namespace crucible::inkling2 {

__device__ __forceinline__ float PrepValue(DevicePrepMatrix m, size_t i) {
  if (m.type == PrepType::kF32) return static_cast<const float*>(m.data)[i];
  const uint16_t bits = static_cast<const uint16_t*>(m.data)[i];
  return m.type == PrepType::kBf16 ? __uint_as_float(unsigned(bits) << 16) : __half2float(__ushort_as_half(bits));
}

// The three projections run concurrently. Each row holds m, inv_h, inv_m and z.
__device__ __forceinline__ float* GateRow(const InklingAttnPrepParams& p, int b, int t) {
  return p.scratch + (size_t(b) * p.n_tokens + t) * GateRowStride(p.hidden, p.rank);
}

__device__ __forceinline__ void StageGate(const InklingAttnPrepParams& p, int b, int t,
                                         const float* h, const float* m, float* red) {
  const int d = p.hidden;
  float* row = GateRow(p, b, t);
  float* out = p.out[b] + size_t(t) * d;
  float sq_h = 0, sq_m = 0;
  for (int i = threadIdx.x; i < d; i += 256) {
    const float hv = h[i], mv = m[i];
    sq_h += hv * hv;
    sq_m += mv * mv;
    out[i] = hv;
    row[i] = mv;
  }
  const float inv_h = rsqrtf(crucible::BlockSum<256>(sq_h, red) / float(d) + p.eps);
  const float inv_m = rsqrtf(crucible::BlockSum<256>(sq_m, red) / float(d) + p.eps);
  if (!threadIdx.x) {
    row[d] = inv_h;
    row[d + 1] = inv_m;
  }
}

__device__ __forceinline__ float UnpackBf16Half(uint32_t pair, int hi) {
  return __uint_as_float((hi ? (pair >> 16) : (pair & 0xFFFFu)) << 16);
}

// Coalesced 128-element BF16 wave load + __shfl restores the exact (i = lane; i += 32) FMA order.
template <int Rows>
__global__ void __launch_bounds__(64) InklingMsgGateDownKernel(InklingAttnPrepParams p) {
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * 2 + (threadIdx.x >> 5);
  if (r >= p.rank) return;
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  const auto down = p.ctrl[b].down;
  const int n_live = (first + Rows <= p.n_tokens) ? Rows : (p.n_tokens - first);
  const size_t row_stride = GateRowStride(d, p.rank);
  const float* const row0 = GateRow(p, b, first);
  const float* const h0 = p.out[b] + size_t(first) * d;
  float inv_h[Rows], inv_m[Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    const int aa = a < n_live ? a : 0;
    const float* rp = row0 + size_t(aa) * row_stride;
    inv_h[a] = rp[d];
    inv_m[a] = rp[d + 1];
  }
  float acc[Rows] = {};
  if (down.type == PrepType::kBf16 && (d & 127) == 0) {
    const uint16_t* w_base = static_cast<const uint16_t*>(down.data) + size_t(r) * 2 * d;
    const int src_lane = lane >> 2;
    const int sel_y = (lane >> 1) & 1;
    const int sel_hi = lane & 1;
    for (int i0 = 0; i0 < d; i0 += 128) {
      const uint2 wh2 = reinterpret_cast<const uint2*>(w_base + i0)[lane];
      const uint2 wm2 = reinterpret_cast<const uint2*>(w_base + d + i0)[lane];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = i0 + 32 * j + lane;
        const int sl = src_lane + j * 8;
        const uint32_t phx = __shfl(wh2.x, sl), phy = __shfl(wh2.y, sl);
        const uint32_t pmx = __shfl(wm2.x, sl), pmy = __shfl(wm2.y, sl);
        const uint32_t ph = sel_y ? phy : phx;
        const uint32_t pm = sel_y ? pmy : pmx;
        const float wh = UnpackBf16Half(ph, sel_hi);
        const float wm = UnpackBf16Half(pm, sel_hi);
#pragma unroll
        for (int a = 0; a < Rows; ++a) {
          if (a >= n_live) break;
          acc[a] += (h0[size_t(a) * d + idx] * inv_h[a]) * wh + (row0[size_t(a) * row_stride + idx] * inv_m[a]) * wm;
        }
      }
    }
  } else {
    for (int i = lane; i < d; i += 32) {
      const size_t j = size_t(r) * 2 * d + i;
      const float wh = PrepValue(down, j), wm = PrepValue(down, j + d);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        acc[a] += (h0[size_t(a) * d + i] * inv_h[a]) * wh + (row0[size_t(a) * row_stride + i] * inv_m[a]) * wm;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (a >= n_live) break;
    const float z = crucible::WaveSum(acc[a]);
    if (!lane) GateRow(p, b, first + a)[d + 2 + r] = z;
  }
}

// Each lane handles 2 adjacent BF16 columns (uint32_t = 128 B full cache line per wave) with z staged in LDS.
template <int Rows>
__global__ void __launch_bounds__(32) InklingMsgGateApplyBf16Kernel(InklingAttnPrepParams p) {
  const int tid = threadIdx.x;
  const int i2 = blockIdx.x * 32 + tid;  // pair index (columns 2*i2, 2*i2 + 1)
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  const int n_live = (first + Rows <= p.n_tokens) ? Rows : (p.n_tokens - first);
  const int rank = p.rank;

  __shared__ float s_z[Rows][64];
  if (rank <= 64) {
    for (int k = tid; k < n_live * rank; k += 32) {
      const int a = k / rank, rr = k - a * rank;
      s_z[a][rr] = GateRow(p, b, first + a)[d + 2 + rr];
    }
  }
  // Tail lanes can supply z values for other columns. Synchronize before they exit.
  __syncthreads();
  const int col = i2 * 2;
  if (col >= d) return;

  const auto ctrl = p.ctrl[b];
  const uint32_t* f_u32 = reinterpret_cast<const uint32_t*>(ctrl.forget.data);
  const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(ctrl.gain.data);
  const size_t d2 = size_t(d >> 1);
  float fg0[Rows] = {}, fg1[Rows] = {}, gm0[Rows] = {}, gm1[Rows] = {};
  if (rank <= 64) {
#pragma unroll 4
    for (int r = 0; r < rank; ++r) {
      const uint32_t pf = f_u32[size_t(r) * d2 + i2];
      const uint32_t pg = g_u32[size_t(r) * d2 + i2];
      const float wf0 = UnpackBf16Half(pf, 0), wf1 = UnpackBf16Half(pf, 1);
      const float wg0 = UnpackBf16Half(pg, 0), wg1 = UnpackBf16Half(pg, 1);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        const float z = s_z[a][r];
        fg0[a] += wf0 * z;
        fg1[a] += wf1 * z;
        gm0[a] += wg0 * z;
        gm1[a] += wg1 * z;
      }
    }
  } else {
    for (int r = 0; r < rank; ++r) {
      const uint32_t pf = f_u32[size_t(r) * d2 + i2];
      const uint32_t pg = g_u32[size_t(r) * d2 + i2];
      const float wf0 = UnpackBf16Half(pf, 0), wf1 = UnpackBf16Half(pf, 1);
      const float wg0 = UnpackBf16Half(pg, 0), wg1 = UnpackBf16Half(pg, 1);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        const float z = GateRow(p, b, first + a)[d + 2 + r];
        fg0[a] += wf0 * z;
        fg1[a] += wf1 * z;
        gm0[a] += wg0 * z;
        gm1[a] += wg1 * z;
      }
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (a >= n_live) break;
    const int t = first + a;
    float2* hp = reinterpret_cast<float2*>(p.out[b] + size_t(t) * d + col);
    const float2 hv = *hp;
    const float2 mv = *reinterpret_cast<const float2*>(GateRow(p, b, t) + col);
    *hp = make_float2((1.0f - tanhf(fg0[a])) * hv.x + tanhf(gm0[a]) * mv.x,
                      (1.0f - tanhf(fg1[a])) * hv.y + tanhf(gm1[a]) * mv.y);
  }
}

template <int Rows>
__global__ void __launch_bounds__(64) InklingMsgGateApplyKernel(InklingAttnPrepParams p) {
  const int i = blockIdx.x * 64 + threadIdx.x;
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  if (i >= d) return;
  const auto ctrl = p.ctrl[b];
  float fg[Rows] = {}, gm[Rows] = {};
  for (int r = 0; r < p.rank; ++r) {
    const size_t j = size_t(r) * d + i;
    const float wf = PrepValue(ctrl.forget, j), wg = PrepValue(ctrl.gain, j);
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (first + a >= p.n_tokens) break;
      const float z = GateRow(p, b, first + a)[d + 2 + r];
      fg[a] += wf * z;
      gm[a] += wg * z;
    }
  }
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    const int t = first + a;
    if (t >= p.n_tokens) break;
    float& h = p.out[b][size_t(t) * d + i];
    h = (1.0f - tanhf(fg[a])) * h + tanhf(gm[a]) * GateRow(p, b, t)[i];
  }
}

// High-occupancy 4-wave split-K BF16 message gate down (1 block/rank, zero __shfl, off under CRUCIBLE_EXACT=1).
template <int Rows, bool NT = true>
__global__ void __launch_bounds__(128) InklingMsgGateDownFastBf16Kernel(InklingAttnPrepParams p) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int r = blockIdx.x, b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  if (r >= p.rank) return;
  const int n_live = (first + Rows <= p.n_tokens) ? Rows : (p.n_tokens - first);
  const uint16_t* down_row = static_cast<const uint16_t*>(p.ctrl[b].down.data) + size_t(r) * 2 * d;
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  const __amdgpu_buffer_rsrc_t w_rsrc =
      __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(down_row), short(0), d * 4, 0x31004000);
  const int wm_byte_off = d * 2;
  float inv_h[Rows], inv_m[Rows];
  const float4* h_ptr[Rows];
  const float4* m_ptr[Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    const int t = first + (a < n_live ? a : 0);
    const float* rp = GateRow(p, b, t);
    inv_h[a] = rp[d];
    inv_m[a] = rp[d + 1];
    h_ptr[a] = reinterpret_cast<const float4*>(p.out[b] + size_t(t) * d);
    m_ptr[a] = reinterpret_cast<const float4*>(rp);
  }
  float acc[Rows] = {};
  const int n4 = d >> 2;
  for (int i = tid; i < n4; i += 128) {
    const uint32_t boff = uint32_t(i) * 8u;
    constexpr int kCache = NT ? 6 : 0;
    const U32x2 rwh = __builtin_amdgcn_raw_buffer_load_b64(w_rsrc, boff, 0, kCache);
    const U32x2 rwm = __builtin_amdgcn_raw_buffer_load_b64(w_rsrc, boff, wm_byte_off, kCache);
    const uint2 wh2 = make_uint2(rwh[0], rwh[1]);
    const uint2 wm2 = make_uint2(rwm[0], rwm[1]);
    const float wh0 = UnpackBf16Half(wh2.x, 0), wh1 = UnpackBf16Half(wh2.x, 1);
    const float wh2f = UnpackBf16Half(wh2.y, 0), wh3 = UnpackBf16Half(wh2.y, 1);
    const float wm0 = UnpackBf16Half(wm2.x, 0), wm1 = UnpackBf16Half(wm2.x, 1);
    const float wm2f = UnpackBf16Half(wm2.y, 0), wm3 = UnpackBf16Half(wm2.y, 1);
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (a >= n_live) break;
      const float4 hv = h_ptr[a][i];
      const float4 mv = m_ptr[a][i];
      const float sh = inv_h[a], sm = inv_m[a];
      acc[a] += (hv.x * sh) * wh0 + (mv.x * sm) * wm0 +
                (hv.y * sh) * wh1 + (mv.y * sm) * wm1 +
                (hv.z * sh) * wh2f + (mv.z * sm) * wm2f +
                (hv.w * sh) * wh3 + (mv.w * sm) * wm3;
    }
  }
  __shared__ float s_red[4][Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    if (a >= n_live) break;
    const float ws = crucible::WaveSum(acc[a]);
    if (lane == 0) s_red[wave][a] = ws;
  }
  __syncthreads();
  if (tid < n_live) {
    const float z = (s_red[0][tid] + s_red[1][tid]) + (s_red[2][tid] + s_red[3][tid]);
    GateRow(p, b, first + tid)[d + 2 + r] = z;
  }
}

// Four-rank activation-sharing BF16 message gate down projection: cuts h and m reads 4x on prefill
// while keeping the exact i-loop, expression order, WaveSum, and s_red tree per rank.
template <int Rows, int Ranks, bool NT = false>
__global__ void __launch_bounds__(128) InklingMsgGateDownMultiRankBf16Kernel(InklingAttnPrepParams p) {
  const int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
  const int r0 = int(blockIdx.x) * Ranks, b = int(blockIdx.y), first = int(blockIdx.z) * Rows, d = p.hidden;
  if (r0 >= p.rank) return;
  const int n_live = (first + Rows <= p.n_tokens) ? Rows : (p.n_tokens - first);
  const int n_ranks = min(Ranks, p.rank - r0);
  using U32x2 = uint32_t __attribute__((ext_vector_type(2)));
  __amdgpu_buffer_rsrc_t w_rsrc[Ranks];
#pragma unroll
  for (int rk = 0; rk < Ranks; ++rk) {
    const int rr = r0 + (rk < n_ranks ? rk : 0);
    const uint16_t* row = static_cast<const uint16_t*>(p.ctrl[b].down.data) + size_t(rr) * 2 * d;
    w_rsrc[rk] = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint16_t*>(row), short(0), d * 4, 0x31004000);
  }
  const int wm_byte_off = d * 2;
  float inv_h[Rows], inv_m[Rows];
  const float4* h_ptr[Rows];
  const float4* m_ptr[Rows];
#pragma unroll
  for (int a = 0; a < Rows; ++a) {
    const int t = first + (a < n_live ? a : 0);
    const float* rp = GateRow(p, b, t);
    inv_h[a] = rp[d];
    inv_m[a] = rp[d + 1];
    h_ptr[a] = reinterpret_cast<const float4*>(p.out[b] + size_t(t) * d);
    m_ptr[a] = reinterpret_cast<const float4*>(rp);
  }
  float acc[Ranks][Rows]{};
  const int n4 = d >> 2;
  constexpr int kCache = NT ? 6 : 0;
  for (int i = tid; i < n4; i += 128) {
    const uint32_t boff = uint32_t(i) * 8u;
    float4 hvs[Rows], mvs[Rows];
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (a >= n_live) break;
      hvs[a] = h_ptr[a][i];
      mvs[a] = m_ptr[a][i];
    }
#pragma unroll
    for (int rk = 0; rk < Ranks; ++rk) {
      if (rk >= n_ranks) break;
      const U32x2 rwh = __builtin_amdgcn_raw_buffer_load_b64(w_rsrc[rk], boff, 0, kCache);
      const U32x2 rwm = __builtin_amdgcn_raw_buffer_load_b64(w_rsrc[rk], boff, wm_byte_off, kCache);
      const float wh0 = UnpackBf16Half(rwh[0], 0), wh1 = UnpackBf16Half(rwh[0], 1);
      const float wh2f = UnpackBf16Half(rwh[1], 0), wh3 = UnpackBf16Half(rwh[1], 1);
      const float wm0 = UnpackBf16Half(rwm[0], 0), wm1 = UnpackBf16Half(rwm[0], 1);
      const float wm2f = UnpackBf16Half(rwm[1], 0), wm3 = UnpackBf16Half(rwm[1], 1);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        const float sh = inv_h[a], sm = inv_m[a];
        acc[rk][a] += (hvs[a].x * sh) * wh0 + (mvs[a].x * sm) * wm0 +
                      (hvs[a].y * sh) * wh1 + (mvs[a].y * sm) * wm1 +
                      (hvs[a].z * sh) * wh2f + (mvs[a].z * sm) * wm2f +
                      (hvs[a].w * sh) * wh3 + (mvs[a].w * sm) * wm3;
      }
    }
  }
  __shared__ float s_red[4][Ranks][Rows];
#pragma unroll
  for (int rk = 0; rk < Ranks; ++rk) {
    if (rk >= n_ranks) break;
#pragma unroll
    for (int a = 0; a < Rows; ++a) {
      if (a >= n_live) break;
      const float ws = crucible::WaveSum(acc[rk][a]);
      if (lane == 0) s_red[wave][rk][a] = ws;
    }
  }
  __syncthreads();
  if (tid < n_ranks * n_live) {
    const int rk = tid / n_live, a = tid - rk * n_live;
    const float z = (s_red[0][rk][a] + s_red[1][rk][a]) + (s_red[2][rk][a] + s_red[3][rk][a]);
    GateRow(p, b, first + a)[d + 2 + r0 + rk] = z;
  }
}

// High-occupancy 4-wave split-rank BF16 message gate apply (128 B coalesced wave loads, off under CRUCIBLE_EXACT=1).
template <int Rows, bool NT = true>
__global__ void __launch_bounds__(128) InklingMsgGateApplyFastBf16Kernel(InklingAttnPrepParams p) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5, lane = tid & 31;
  const int i2 = blockIdx.x * 32 + lane;  // pair index (columns 2*i2, 2*i2 + 1)
  const int b = blockIdx.y, first = blockIdx.z * Rows, d = p.hidden;
  const int n_live = (first + Rows <= p.n_tokens) ? Rows : (p.n_tokens - first);
  const int rank = p.rank;

  __shared__ float s_z[Rows][64];
  for (int k = tid; k < n_live * rank; k += 128) {
    const int a = k / rank, rr = k - a * rank;
    s_z[a][rr] = GateRow(p, b, first + a)[d + 2 + rr];
  }
  __syncthreads();

  const int col = i2 * 2;
  const auto ctrl = p.ctrl[b];
  const __amdgpu_buffer_rsrc_t f_rsrc = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<void*>(ctrl.forget.data), short(0), rank * d * 2, 0x31004000);
  const __amdgpu_buffer_rsrc_t g_rsrc = __builtin_amdgcn_make_buffer_rsrc(
      const_cast<void*>(ctrl.gain.data), short(0), rank * d * 2, 0x31004000);
  const uint32_t col_boff = uint32_t(i2) * 4u;
  const int row_bytes = d * 2;
  float fg0[Rows] = {}, fg1[Rows] = {}, gm0[Rows] = {}, gm1[Rows] = {};
  if (col < d) {
    constexpr int kCache = NT ? 6 : 0;
    const int r0 = min(wave, rank - 1);
    uint32_t next_f = __builtin_amdgcn_raw_buffer_load_b32(f_rsrc, col_boff, r0 * row_bytes, kCache);
    uint32_t next_g = __builtin_amdgcn_raw_buffer_load_b32(g_rsrc, col_boff, r0 * row_bytes, kCache);
    for (int r = wave; r < rank; r += 4) {
      const uint32_t pf = next_f, pg = next_g;
      // Start the read of the next rank row before the FMAs of this one. The last read repeats a valid row.
      const int roff = min(r + 4, rank - 1) * row_bytes;
      next_f = __builtin_amdgcn_raw_buffer_load_b32(f_rsrc, col_boff, roff, kCache);
      next_g = __builtin_amdgcn_raw_buffer_load_b32(g_rsrc, col_boff, roff, kCache);
      __builtin_amdgcn_sched_barrier(0);
      const float wf0 = UnpackBf16Half(pf, 0), wf1 = UnpackBf16Half(pf, 1);
      const float wg0 = UnpackBf16Half(pg, 0), wg1 = UnpackBf16Half(pg, 1);
#pragma unroll
      for (int a = 0; a < Rows; ++a) {
        if (a >= n_live) break;
        const float z = s_z[a][r];
        fg0[a] += wf0 * z;
        fg1[a] += wf1 * z;
        gm0[a] += wg0 * z;
        gm1[a] += wg1 * z;
      }
    }
  }
  // Reduce 4 rows in parallel across all 4 waves (1 barrier per 4 rows instead of 2 per row; bit-exact sum order).
  constexpr int kBatch = (Rows >= 4) ? 4 : Rows;
  __shared__ float s_fg0[kBatch][4][32], s_fg1[kBatch][4][32], s_gm0[kBatch][4][32], s_gm1[kBatch][4][32];
  for (int a0 = 0; a0 < n_live; a0 += kBatch) {
    if (a0 > 0) __syncthreads();
#pragma unroll
    for (int j = 0; j < kBatch; ++j) {
      const int a = a0 + j;
      if (a < n_live) {
        s_fg0[j][wave][lane] = fg0[a];
        s_fg1[j][wave][lane] = fg1[a];
        s_gm0[j][wave][lane] = gm0[a];
        s_gm1[j][wave][lane] = gm1[a];
      }
    }
    __syncthreads();
    const int a = a0 + wave;
    if (wave < kBatch && a < n_live && col < d) {
      const float f0 = (s_fg0[wave][0][lane] + s_fg0[wave][1][lane]) + (s_fg0[wave][2][lane] + s_fg0[wave][3][lane]);
      const float f1 = (s_fg1[wave][0][lane] + s_fg1[wave][1][lane]) + (s_fg1[wave][2][lane] + s_fg1[wave][3][lane]);
      const float g0 = (s_gm0[wave][0][lane] + s_gm0[wave][1][lane]) + (s_gm0[wave][2][lane] + s_gm0[wave][3][lane]);
      const float g1 = (s_gm1[wave][0][lane] + s_gm1[wave][1][lane]) + (s_gm1[wave][2][lane] + s_gm1[wave][3][lane]);
      const int t = first + a;
      float2* hp = reinterpret_cast<float2*>(p.out[b] + size_t(t) * d + col);
      const float2 hv = *hp;
      const float2 mv = *reinterpret_cast<const float2*>(GateRow(p, b, t) + col);
      *hp = make_float2((1.0f - tanhf(f0)) * hv.x + tanhf(g0) * mv.x,
                        (1.0f - tanhf(f1)) * hv.y + tanhf(g1) * mv.y);
    }
  }
}

template <int Rows>
inline void LaunchMessageGate(const InklingAttnPrepParams& p, int branches, hipStream_t stream) {
  const int tiles = (p.n_tokens + Rows - 1) / Rows;
  const bool fast = !crucible::NumericsExact();
  bool all_down_bf16 = fast && (p.hidden % 4 == 0);
  bool all_apply_bf16 = (p.hidden % 2 == 0);
  for (int b = 0; b < branches; ++b) {
    if (p.ctrl[b].down.type != PrepType::kBf16) all_down_bf16 = false;
    if (p.ctrl[b].forget.type != PrepType::kBf16 || p.ctrl[b].gain.type != PrepType::kBf16) all_apply_bf16 = false;
  }
  // Decode (tiles == 1) streams weights once (NT=true); prefill (tiles > 1) reuses them across tiles (NT=false).
  if (all_down_bf16) {
    if (tiles == 1) {
      InklingMsgGateDownFastBf16Kernel<Rows, true><<<dim3(p.rank, branches, tiles), 128, 0, stream>>>(p);
    } else if (p.rank >= 4) {
      InklingMsgGateDownMultiRankBf16Kernel<Rows, 4, false><<<dim3((p.rank + 3) / 4, branches, tiles), 128, 0, stream>>>(p);
    } else {
      InklingMsgGateDownFastBf16Kernel<Rows, false><<<dim3(p.rank, branches, tiles), 128, 0, stream>>>(p);
    }
  } else {
    InklingMsgGateDownKernel<Rows><<<dim3((p.rank + 1) / 2, branches, tiles), 64, 0, stream>>>(p);
  }
  HIP_OK(hipGetLastError());
  if (all_apply_bf16 && fast && p.rank <= 64) {
    if (tiles == 1) {
      InklingMsgGateApplyFastBf16Kernel<Rows, true><<<dim3(((p.hidden / 2) + 31) / 32, branches, tiles), 128, 0, stream>>>(p);
    } else {
      InklingMsgGateApplyFastBf16Kernel<Rows, false><<<dim3(((p.hidden / 2) + 31) / 32, branches, tiles), 128, 0, stream>>>(p);
    }
  } else if (all_apply_bf16) {
    InklingMsgGateApplyBf16Kernel<Rows><<<dim3(((p.hidden / 2) + 31) / 32, branches, tiles), 32, 0, stream>>>(p);
  } else {
    InklingMsgGateApplyKernel<Rows><<<dim3((p.hidden + 63) / 64, branches, tiles), 64, 0, stream>>>(p);
  }
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::inkling2
