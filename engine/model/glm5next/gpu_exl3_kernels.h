// Zero-sync Wave32 gfx1151 EXL3 mul1 linear, WMMA prefill GEMM, and fused device-routed MoE kernels for glm5_next.
// Reuses engine/exl3/exl3.h and engine/exl3/kernels/ (LaneWindow, DecodeLane, Wht128, Exl3GemmBody WMMA,
// LinInLane, LinOutBlock) with ZERO per-projection host syncs and SCRATCH=0 across all kernels.
#pragma once

#include "../../exl3/exl3.h"
#include "../../exl3/kernels/exl3_gemm.h"
#include "../../exl3/kernels/exl3_gemm_pair.h"
#include "../../exl3/prefill_half.h"
#include "../../gfx1151/channel_stagger.h"
#include "../../gfx1151/common.h"
#include "../../layers/numerics.h"
#include "arena_plan.h"
#include "gpu_moe_kernels.h"
#include "gpu_prefill_pack.h"
#include "gpu_state.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace crucible::glm5next {

// ---------------------------------------------------------------------------
// 1. Half-integer (K=25 => K2.5, K=35 => K3.5) EXL3 mul1 GEMV device body
// ---------------------------------------------------------------------------

// Wave-uniform pointer/int broadcast via readfirstlane: eliminates LLVM's 32-lane waterfall loop around
// raw_buffer_load_b32 when tiles pointer is loaded indirectly from experts[e] (2x MoE bandwidth win!).
template <typename T>
__device__ __forceinline__ const T* Glm5NextUniformPtr(const T* p) {
  const uint64_t v = reinterpret_cast<uint64_t>(p);
  const uint64_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v)));
  const uint64_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32)));
  return reinterpret_cast<const T*>(lo | (hi << 32));
}

template <int K, int R>
__device__ __forceinline__ void Glm5NextExl3HalfGemvBody(const crucible::LinJob& job, const crucible::GemvItem& item,
                                                         uint32_t* xs, uint32_t* s_wt_wave = nullptr) {
  static_assert(crucible::IsHalfK(K));
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  constexpr int T = crucible::TileDwords(K);
  const int A = __builtin_amdgcn_readfirstlane(job.I >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / job.S);
  const int a0 = item.s * span;

  const uint32_t* xg = Glm5NextUniformPtr(reinterpret_cast<const uint32_t*>(job.xh));
  for (int i = static_cast<int>(threadIdx.x); i < R * span * 8; i += static_cast<int>(blockDim.x)) {
    const int r = i / (span * 8);
    const int o = i - r * (span * 8);
    xs[i] = xg[static_cast<size_t>(r) * A * 8 + a0 * 8 + o];
  }
  __syncthreads();

  if (wave < item.nb) {
    const int b = item.b0 + wave;
    const uint32_t* tiles = Glm5NextUniformPtr(job.tiles);
    const __amdgpu_buffer_rsrc_t rs =
        crucible::StreamRsrc(tiles + (static_cast<size_t>(b) * A + a0) * T,
                             static_cast<uint32_t>(static_cast<size_t>(span) * T * 4));
    const int o0 = 4 * win.d0;
    const int o1 = 4 * ((win.d0 + 1) % T);
    const int o2 = 4 * ((win.d0 + 2) % T);

    float acc[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

    auto do_dots = [&](int a, const __half2 (&P)[4]) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* xr = xs + (r * span + a) * 8;
        const uint32_t xa = xr[q];
        const uint32_t xb = xr[4 + q];
        const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
        const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
        acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
        acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
        acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
        acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
      }
    };

    // Coalesced 16-tile b64 (256 B/instruction, 100% lane utilization, zero group barriers!) streaming path for K=25 & K=35.
    constexpr bool kNeedW2 = (K != 25);
    if (s_wt_wave != nullptr && (span & 15) == 0) {
      constexpr int kChunk = 16;
      constexpr int kVecs = (kChunk * T) / 64;  // 5 for K=25, 7 for K=35
      constexpr int kChunkBytes = kChunk * T * 4;
      using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
      B64u2 buf[kVecs];
      uint2* dst2 = reinterpret_cast<uint2*>(s_wt_wave);
      auto load_chunk = [&](int c_idx) {
        const int so = c_idx * kChunkBytes;
#pragma unroll
        for (int v = 0; v < kVecs; ++v) {
          buf[v] = __builtin_amdgcn_raw_buffer_load_b64(rs, (v * 32 + lane) * 8, so, 4);
        }
      };
      auto store_chunk = [&]() {
#pragma unroll
        for (int v = 0; v < kVecs; ++v) {
          dst2[v * 32 + lane] = make_uint2(buf[v][0], buf[v][1]);
        }
        crucible::GemmWaveSync();
      };

      const int d0 = win.d0;
      const int d1 = (win.d0 + 1) % T;
      const int d2 = (win.d0 + 2) % T;
      const int n_chunks = span >> 4;
      load_chunk(0);
      for (int c = 0; c < n_chunks; ++c) {
        store_chunk();
        if (c + 1 < n_chunks) load_chunk(c + 1);
        const int a_base = c << 4;
#pragma unroll
        for (int f = 0; f < kChunk; ++f) {
          const uint32_t* t_ptr = s_wt_wave + f * T;
          const uint32_t w0 = t_ptr[d0];
          const uint32_t w1 = t_ptr[d1];
          const uint32_t w2 = kNeedW2 ? t_ptr[d2] : 0u;
          __half2 P[4];
          crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
          do_dots(a_base + f, P);
        }
        crucible::GemmWaveSync();
      }
    } else if ((span & 7) == 0) {
      constexpr int PF = 8;
      constexpr int CACHE = 4;
      uint32_t ring[PF][kNeedW2 ? 3 : 2];
#pragma unroll
      for (int f = 0; f < PF; ++f) {
        const int so = f * T * 4;
        ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, CACHE);
        ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, CACHE);
        if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, CACHE);
        __builtin_amdgcn_sched_barrier(0);
      }
      for (int base = 0; base < span; base += PF) {
#pragma unroll
        for (int f = 0; f < PF; ++f) {
          __half2 P[4];
          uint32_t w2 = 0u;
          if constexpr (kNeedW2) w2 = ring[f][2];
          crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(ring[f][0], ring[f][1], w2, win.shift, P);
          const int so_next = (base + f + PF) * T * 4;
          ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, CACHE);
          ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, CACHE);
          if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, CACHE);
          __builtin_amdgcn_sched_barrier(0);
          do_dots(base + f, P);
        }
      }
    } else {
      for (int a = 0; a < span; ++a) {
        const int so = a * T * 4;
        const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
        const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
        const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
        __half2 P[4];
        crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
        do_dots(a, P);
      }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v = acc[r][c];
        v = v + __shfl_xor(v, 1);
        v = v + __shfl_xor(v, 2);
        acc[r][c] = v;
      }
    }
    if (q == 0) {
      const int col = 16 * b + (lane >> 2);
      float* out = job.partial + static_cast<size_t>(item.s) * R * job.O;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        out[static_cast<size_t>(r) * job.O + col] = acc[r][0];
        out[static_cast<size_t>(r) * job.O + col + 8] = acc[r][1];
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// 2. Zero-sync direct EXL3 linear kernels (kernargs by value, ZERO H2D copy / sync!)
// ---------------------------------------------------------------------------

// Direct input WHT128 + suh transform: src[R, in_dim] -> xh[R, in_dim].
// Grid: ceil((R * in_dim/128) / 8), Block: 256 (8 waves).
__global__ void __launch_bounds__(256) Glm5NextExl3InDirectKernel(
    const float* __restrict__ src, const __half* __restrict__ suh,
    __half* __restrict__ xh, int R, int in_dim) {
  const int blocks_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= R * blocks_per_row) return;
  const int r = w / blocks_per_row;
  const int blk = w - r * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* s = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  __half scale_in[4];
  crucible::LinScaleLane(suh, c0, scale_in);
  float v[4];
  crucible::LinInLane(s, scale_in, v);
  __half* d = xh + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
}

// Direct integer EXL3 GEMV (K=2..8, R=1, 2, or 4) with K-splitting S. Grid: (out_dim/128, S), Block: 256.
template <int R>
__global__ void __launch_bounds__(256) Glm5NextExl3GemvDirectKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, float* __restrict__ partial,
    int in_dim, int out_dim, int K, int S = 1) {
  extern __shared__ uint32_t xs[];
  const int g = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (g * 128 >= out_dim || s >= S) return;
  crucible::LinJob job{};
  job.tiles = tiles;
  job.xh = const_cast<__half*>(xh);
  job.partial = partial;
  job.I = in_dim;
  job.O = out_dim;
  job.K = K;
  job.S = S;
  job.R = R;
  job.cache_policy = 4;
  const crucible::GemvItem item{0, s, g * 8, 8};
  const int span = (in_dim >> 4) / S;
  if ((span & 7) == 0) {
    crucible::DispatchLinGemv<R, 0, crucible::kMaxWideDecodeK, false, true>(K, job, item, xs, false);
  } else {
    crucible::DispatchLinBaseline<R, 0, crucible::kMaxWideDecodeK>(K, job, item, xs);
  }
}

// Fused EXL3 GEMV (FusedIn=true: single-launch In+GEMV+Out for small O<=4096; FusedIn=false: GEMV+Out after
// shared InDirect for large O>4096 so WHT128 is computed once, not 192..1210x!).
// Requires ((in_dim / 16) / S) % 8 == 0. Grid: (out_dim/128, S), Block: 256. SCRATCH=0.
template <int R, bool FusedIn>
__global__ void __launch_bounds__(256) Glm5NextExl3FusedGemvKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ suh, const __half* __restrict__ svh,
    const float* __restrict__ bias, const float* __restrict__ src, const __half* __restrict__ xh,
    float* __restrict__ partial, unsigned* __restrict__ done, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int K, int S) {
  extern __shared__ uint32_t xs[];
  const int g = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (g * 128 >= out_dim || s >= S) return;
  crucible::LinJob job{};
  job.tiles = tiles;
  job.suh = suh;
  job.svh = svh;
  job.src = src;
  job.xh = const_cast<__half*>(xh);
  job.partial = partial;
  job.done = done;
  job.dst = dst;
  job.I = in_dim;
  job.O = out_dim;
  job.K = K;
  job.S = S;
  job.R = R;
  job.lds = in_dim;
  job.ldd = out_stride;
  job.cache_policy = 4;
  const crucible::GemvItem item{0, s, g * 8, 8};
  crucible::DispatchLinGemv<R, 0, crucible::kMaxWideDecodeK, false, true>(K, job, item, xs, FusedIn);

  bool is_last = true;
  if (S > 1) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const uint32_t last = (__hip_atomic_fetch_add(done + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                             static_cast<unsigned>(S - 1)) ? 1u : 0u;
      xs[0] = last;
      if (last) {
        __hip_atomic_store(done + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    __syncthreads();
    is_last = (xs[0] != 0u);
  } else {
    __syncthreads();
  }
  if (is_last) {
    if (S > 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < R; r += 8) {
      float v[4];
      crucible::LinOutBlock(job, r, g, v);
      float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = bias ? (v[i] + bias[c0 + i]) : v[i];
    }
  }
}

// Keep the R=1 DecodeLane, Dot2 and shuffle order across all valid rows. In the 16-row
// K6 body, share activation loads across waves instead of serializing them in the dot loop.
template <int K, int R>
__device__ __forceinline__ void Glm5NextExl3StreamGemvBody(
    const uint32_t* tiles, const __half* xh, float* partial,
    int in_dim, int out_dim, int g, int s, int S, int n_valid, uint32_t* slots_flat) {
  static_assert(R == 8 || R == 12 || R == 16);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  constexpr int T = 8 * K;
  constexpr int PF = 4;
  constexpr int CACHE = 4;
  constexpr bool kNeedW2 = (K >= 5);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int full_words = A * 8;

  const int b = g * 8 + wave;
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a0)) * static_cast<size_t>(T),
                           static_cast<uint32_t>(static_cast<size_t>(span) * static_cast<size_t>(T) * 4u));
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);
  const uint32_t* xg = Glm5NextUniformPtr(reinterpret_cast<const uint32_t*>(xh));

  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

  uint32_t ring[PF][kNeedW2 ? 3 : 2];
#pragma unroll
  for (int f = 0; f < PF; ++f) {
    const int so = f * T * 4;
    ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, CACHE);
    ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, CACHE);
    if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, CACHE);
    __builtin_amdgcn_sched_barrier(0);
  }

  constexpr bool stage_x = (K == 6 && R == 16);
  constexpr int width = PF * 8;  // Four tiles of 16 halves per row.
  auto slot_at = [&](int bank, int r, int c) -> uint32_t& {
    return slots_flat[((bank * R) + r) * width + c];
  };
  auto prefetch = [&](int bank, int base) {
    const int col = threadIdx.x & (width - 1);
    const int r0 = threadIdx.x >> 5;
#pragma unroll
    for (int r = r0; r < R; r += 8) {
      const int src = r < n_valid ? r : 0;
      slot_at(bank, r, col) = xg[static_cast<size_t>(src) * full_words + (a0 + base) * 8 + col];
    }
  };
  if constexpr (stage_x) prefetch(0, 0);
  for (int base = 0; base < span; base += PF) {
    const int bank = (base / PF) & 1;
    if constexpr (stage_x) {
      // One local fence publishes the new rows and retires readers of the other bank.
      crucible::GemmGroupSync();
      if (base + PF < span) prefetch(bank ^ 1, base + PF);
    }
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      __half2 P[4];
      uint32_t w2 = 0u;
      if constexpr (kNeedW2) w2 = ring[f][2];
      crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(ring[f][0], ring[f][1], w2, win.shift, P);
      const int so_next = (base + f + PF) * T * 4;
      ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, CACHE);
      ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, CACHE);
      if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, CACHE);
      __builtin_amdgcn_sched_barrier(0);
      const int x_col = (a0 + base + f) * 8 + q;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        uint32_t xa, xb;
        if constexpr (stage_x) {
          xa = slot_at(bank, r, f * 8 + q);
          xb = slot_at(bank, r, f * 8 + q + 4);
        } else {
          const int rr = (r < n_valid) ? r : 0;
          const size_t xoff = static_cast<size_t>(rr) * full_words + x_col;
          xa = xg[xoff];
          xb = xg[xoff + 4u];
        }
        const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
        const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
        acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
        acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
        acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
        acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float v = acc[r][c];
      v = v + __shfl_xor(v, 1);
      v = v + __shfl_xor(v, 2);
      acc[r][c] = v;
    }
  }
  if (q == 0) {
    const int col = 16 * b + (lane >> 2);
    float* out = partial + static_cast<size_t>(s) * static_cast<size_t>(n_valid) * static_cast<size_t>(out_dim);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < n_valid) {
        out[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + col] = acc[r][0];
        out[static_cast<size_t>(r) * static_cast<size_t>(out_dim) + col + 8] = acc[r][1];
      }
    }
  }
}

// Fused atomic output keeps all 5 to 16 rows on the same weight sweep.
// Grid: (out_dim/128, S), Block: 256.
template <int R>
__global__ void __launch_bounds__(256) Glm5NextExl3StreamGemvKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh, const float* __restrict__ bias,
    const __half* __restrict__ xh, float* __restrict__ partial, unsigned* __restrict__ done,
    float* __restrict__ dst, int in_dim, int out_dim, int out_stride, int K, int S, int n_valid) {
  __shared__ bool s_last;
  alignas(16) __shared__ uint32_t s_slots[2 * R * 32];
  const int g = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (g * 128 >= out_dim || s >= S || n_valid <= 0 || n_valid > R) return;

  if (K == 6) {
    Glm5NextExl3StreamGemvBody<6, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 4) {
    Glm5NextExl3StreamGemvBody<4, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 5) {
    Glm5NextExl3StreamGemvBody<5, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 3) {
    Glm5NextExl3StreamGemvBody<3, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 2) {
    Glm5NextExl3StreamGemvBody<2, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 7) {
    Glm5NextExl3StreamGemvBody<7, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  } else if (K == 8) {
    Glm5NextExl3StreamGemvBody<8, R>(tiles, xh, partial, in_dim, out_dim, g, s, S, n_valid, s_slots);
  }

  if (S > 1) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = __hip_atomic_fetch_add(done + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               static_cast<unsigned>(S - 1);
      if (s_last) {
        __hip_atomic_store(done + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    __syncthreads();
  } else {
    __syncthreads();
    if (threadIdx.x == 0) s_last = true;
    __syncthreads();
  }
  if (s_last) {
    if (S > 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    crucible::LinJob job{};
    job.svh = svh;
    job.partial = partial;
    job.O = out_dim;
    job.S = S;
    job.R = n_valid;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < n_valid; r += 8) {
      float v[4];
      crucible::LinOutBlock(job, r, g, v);
      float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = bias ? (v[i] + bias[c0 + i]) : v[i];
    }
  }
}

// Fused shared-expert gate (blockIdx.z=0) + up (blockIdx.z=1) EXL3 GEMV in ONE 128-block launch!
// Eliminates 40% wave-2 tail on 40 CUs for small-O (16 groups x S=4 = 64 -> 128 blocks) and saves 42 launches/token!
// Grid: (out_dim/128, S, 2), Block: 256. SCRATCH=0.
template <int R>
__global__ void __launch_bounds__(256) Glm5NextSharedGateUpFusedGemvKernel(
    const uint32_t* __restrict__ tiles_g, const __half* __restrict__ suh_g, const __half* __restrict__ svh_g,
    const uint32_t* __restrict__ tiles_u, const __half* __restrict__ suh_u, const __half* __restrict__ svh_u,
    const float* __restrict__ src, float* __restrict__ partial_g, float* __restrict__ partial_u,
    unsigned* __restrict__ done_base, float* __restrict__ dst_g, float* __restrict__ dst_u,
    int in_dim, int out_dim, int K_g, int K_u, int S) {
  extern __shared__ uint32_t xs[];
  __shared__ bool s_last;
  const int g = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int z = static_cast<int>(blockIdx.z);
  const int n_groups = out_dim >> 7;
  if (g >= n_groups || s >= S) return;
  const int K = (z == 0) ? K_g : K_u;
  unsigned* done = done_base + static_cast<size_t>(z) * static_cast<size_t>(n_groups);

  crucible::LinJob job{};
  job.tiles = (z == 0) ? tiles_g : tiles_u;
  job.suh = (z == 0) ? suh_g : suh_u;
  job.svh = (z == 0) ? svh_g : svh_u;
  job.src = src;
  job.xh = nullptr;
  job.partial = (z == 0) ? partial_g : partial_u;
  job.done = done;
  job.dst = (z == 0) ? dst_g : dst_u;
  job.I = in_dim;
  job.O = out_dim;
  job.K = K;
  job.S = S;
  job.R = R;
  job.lds = in_dim;
  job.ldd = out_dim;
  job.cache_policy = 4;
  const crucible::GemvItem item{0, s, g * 8, 8};
  crucible::DispatchLinGemv<R, 0, crucible::kMaxWideDecodeK, false, true>(K, job, item, xs, true);

  if (S > 1) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      s_last = __hip_atomic_fetch_add(done + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               static_cast<unsigned>(S - 1);
      if (s_last) {
        __hip_atomic_store(done + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) s_last = true;
    __syncthreads();
  }
  if (s_last) {
    if (S > 1) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < R; r += 8) {
      float v[4];
      crucible::LinOutBlock(job, r, g, v);
      float* d = job.dst + static_cast<size_t>(r) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = v[i];
    }
  }
}

// Direct half-integer EXL3 GEMV (K=25 or 35, R=1, 2, or 4) with K-splitting S. Grid: (out_dim/128, S), Block: 256.
template <int R>
__global__ void __launch_bounds__(256) Glm5NextExl3HalfGemvDirectKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, float* __restrict__ partial,
    int in_dim, int out_dim, int K, int S = 1) {
  extern __shared__ uint32_t xs[];
  const int g = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  if (g * 128 >= out_dim || s >= S) return;
  crucible::LinJob job{};
  job.tiles = tiles;
  job.xh = const_cast<__half*>(xh);
  job.partial = partial;
  job.I = in_dim;
  job.O = out_dim;
  job.K = K;
  job.S = S;
  job.R = R;
  const crucible::GemvItem item{0, s, g * 8, 8};
  if (K == 25) Glm5NextExl3HalfGemvBody<25, R>(job, item, xs);
  else if (K == 35) Glm5NextExl3HalfGemvBody<35, R>(job, item, xs);
}

// Direct packed input WHT128 + suh transform: src[R, I] FP32 -> xh_packed[I/16][R][16] FP16 in ONE launch!
// Eliminates the separate Glm5NextPrefillPackRowsKernel launch + intermediate DRAM round-trip. SCRATCH=0.
// Grid: ceil((R * I/128) / 8), Block: 256 (8 waves).
__global__ void __launch_bounds__(256) Glm5NextExl3InPackedKernel(
    const float* __restrict__ src, const __half* __restrict__ suh,
    __half* __restrict__ xh_packed, int R, int in_dim) {
  const int blocks_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= R * blocks_per_row) return;
  const int r = w / blocks_per_row;
  const int blk = w - r * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;
  const float* s = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
  __half scale_in[4];
  crucible::LinScaleLane(suh, c0, scale_in);
  float v[4];
  crucible::LinInLane(s, scale_in, v);
  const int a = (blk << 3) + (lane >> 2);
  const int o_in_a = (lane & 3) << 2;
  const size_t dst_off =
      (static_cast<size_t>(a) * static_cast<size_t>(R) + static_cast<size_t>(r)) * 16u + static_cast<size_t>(o_in_a);
  const __half2 h01 = __floats2half2_rn(v[0] * crucible::kHadNorm, v[1] * crucible::kHadNorm);
  const __half2 h23 = __floats2half2_rn(v[2] * crucible::kHadNorm, v[3] * crucible::kHadNorm);
  *reinterpret_cast<uint2*>(xh_packed + dst_off) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                              *reinterpret_cast<const uint32_t*>(&h23));
}

// Direct packed FP16-input WHT128 + suh transform: src_f16[R, I] FP16 -> xh_packed[I/16][R][16] FP16 in ONE launch!
// Reuses crucible::LinInHalfLane (bit-identical to FP32 LinInLane for FP16 inputs) and halves input DRAM traffic. SCRATCH=0.
// Grid: ceil((R * I/128) / 8), Block: 256 (8 waves).
__global__ void __launch_bounds__(256) Glm5NextExl3InPackedF16Kernel(
    const __half* __restrict__ src_f16, const __half* __restrict__ suh,
    __half* __restrict__ xh_packed, int R, int in_dim) {
  const int blocks_per_row = in_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= R * blocks_per_row) return;
  const int r = w / blocks_per_row;
  const int blk = w - r * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;
  const uint2 xv = *reinterpret_cast<const uint2*>(src_f16 + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0);
  const uint2 sv = *reinterpret_cast<const uint2*>(suh + c0);
  const uint2 out2 = crucible::LinInHalfLane(xv, sv, crucible::kHadNorm, lane);
  const int a = (blk << 3) + (lane >> 2);
  const int o_in_a = (lane & 3) << 2;
  const size_t dst_off =
      (static_cast<size_t>(a) * static_cast<size_t>(R) + static_cast<size_t>(r)) * 16u + static_cast<size_t>(o_in_a);
  *reinterpret_cast<uint2*>(xh_packed + dst_off) = out2;
}

// Clamped FP16-output 128x128 2x2 FP16 WMMA prefill GEMM + fused WHT128Dpp + svh (consumes 16 MiB MALL-resident strip!).
// Exact same DG=2, EP=1, PP=1 WMMA chain as crucible::HalfGemmOutKernel<1>, writing clamped FP16 via coalesced uint2 stores
// (halves ws.kda_qkv and ws.mla_q DRAM traffic; gated off under CRUCIBLE_EXACT=1!). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextHalfGemmOutF16Kernel(
    const crucible::LinJob* __restrict__ lin, const crucible::HalfGemmJob* __restrict__ jobs,
    const crucible::Exl3GemmItem* __restrict__ items, int n) {
#if defined(__HIP_DEVICE_COMPILE__)
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  constexpr int kStage = crucible::kHalfKBlock;
  static_assert(2 * kStage >= 2 * 16 * crucible::kHalfStagePad * 4);
  __shared__ __attribute__((aligned(16))) char lds[2 * kStage];
  if (static_cast<int>(blockIdx.x) >= n) return;
  const crucible::Exl3GemmItem it = items[blockIdx.x];
  const crucible::HalfGemmJob j = jobs[it.job];
  const crucible::LinJob& L = lin[it.job];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wr = wave >> 1;
  const int wc = wave & 1;
  const int A = j.I / 16;
  const int c0 = it.b0 * 16;
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(j.Xrows) * static_cast<size_t>(j.I) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(j.x), xbytes);
  const auto wrs =
      crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(j.w), static_cast<uint32_t>(static_cast<size_t>(j.O) * j.I * 2u));
  uint32_t xo[2], wo[2], lo[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int chunk = tid + q * 128;
    const int row = chunk >> 1;
    const int half = chunk & 1;
    xo[q] = (it.m0 + row < j.M) ? (static_cast<uint32_t>(it.m0 + row) * 32u + static_cast<uint32_t>(half * 16)) : xbytes;
    wo[q] = static_cast<uint32_t>(c0 + row) * 32u + static_cast<uint32_t>(half * 16);
    lo[q] = static_cast<uint32_t>(half * crucible::kHalfPlane + row * 16);
  }
  const uint32_t astep = static_cast<uint32_t>(j.Xrows) * 32u;
  const uint32_t bstep = static_cast<uint32_t>(j.O) * 32u;
  U4 g[2][4];
  auto fetch = [&](int t, auto S) {
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      g[S][q] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo[q] + static_cast<uint32_t>(t) * astep, 0, 0);
      g[S][2 + q] = __builtin_amdgcn_raw_buffer_load_b128(wrs, wo[q] + static_cast<uint32_t>(t) * bstep, 0, 0);
    }
  };
  auto put = [&](int t, auto S) {
    char* base = lds + (t & 1) * kStage;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      *reinterpret_cast<U4*>(base + lo[q]) = g[S][q];
      *reinterpret_cast<U4*>(base + 2 * crucible::kHalfPlane + lo[q]) = g[S][2 + q];
    }
  };
  using S0 = std::integral_constant<int, 0>;
  using S1 = std::integral_constant<int, 1>;
  crucible::GemmF8 acc[4][4];
#pragma unroll
  for (int n4 = 0; n4 < 4; ++n4)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[n4][r] = crucible::GemmF8{};
  const int ar = wr * 64 + (lane & 15);
  const int bc = wc * 64 + (lane & 15);
  fetch(0, S0{});
  put(0, S0{});
  fetch(1, S1{});
  crucible::GemmGroupSync();
  auto step = [&](int c, auto S) {
    constexpr int o = 1 - decltype(S)::value;
    fetch(c + 2, S);
    const char* base = lds + (c & 1) * kStage;
    crucible::GemmH16 af[4], bf[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      auto* p = reinterpret_cast<U4*>(&af[r]);
      p[0] = *reinterpret_cast<const U4*>(base + (ar + r * 16) * 16);
      p[1] = *reinterpret_cast<const U4*>(base + crucible::kHalfPlane + (ar + r * 16) * 16);
    }
#pragma unroll
    for (int n4 = 0; n4 < 4; ++n4) {
      auto* p = reinterpret_cast<U4*>(&bf[n4]);
      p[0] = *reinterpret_cast<const U4*>(base + 2 * crucible::kHalfPlane + (bc + n4 * 16) * 16);
      p[1] = *reinterpret_cast<const U4*>(base + 3 * crucible::kHalfPlane + (bc + n4 * 16) * 16);
    }
#pragma unroll
    for (int n4 = 0; n4 < 4; ++n4) {
      if (n4 == 2) {
        __builtin_amdgcn_sched_barrier(0);
        put(c + 1, std::integral_constant<int, o>{});
        __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        acc[n4][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[r], bf[n4], acc[n4][r]);
      }
    }
    asm volatile("" ::: "memory");
    crucible::GemmGroupSync();
  };
  for (int c = 0; c < A; c += 2) {
    step(c, S0{});
    if (c + 1 < A) step(c + 1, S1{});
  }
  __syncthreads();
  float* stage = reinterpret_cast<float*>(lds);
  __half* dst_h = reinterpret_cast<__half*>(L.dst);
  const int c = c0 + lane * 4;
  __half sh[4];
  crucible::LinScaleLane(L.svh, c, sh);
#pragma unroll
  for (int rt = 0; rt < 4; ++rt) {
    if (rt > 0) __syncthreads();
#pragma unroll
    for (int n4 = 0; n4 < 4; ++n4)
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        stage[(wr * 16 + 2 * z + (lane >> 4)) * crucible::kHalfStagePad + wc * 64 + n4 * 16 + (lane & 15)] =
            acc[n4][rt][z];
      }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const int lr = wave * 8 + h;
      const int row = it.m0 + (lr >> 4) * 64 + rt * 16 + (lr & 15);
      if (row >= j.M) continue;
      float v[4];
      crucible::LinOutLane<true>(stage + lr * crucible::kHalfStagePad + lane * 4, sh, v);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = crucible::ClampFp16Range(v[i]);
      const __half2 h01 = __floats2half2_rn(v[0], v[1]);
      const __half2 h23 = __floats2half2_rn(v[2], v[3]);
      __half* d = dst_h + static_cast<size_t>(row) * static_cast<size_t>(L.ldd) + c;
      *reinterpret_cast<uint2*>(d) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    }
  }
#endif
}

// Scheduled EXL3 mul1 pair decode (ported from engine/layers/prefill_moe_tile.h::TileMulPairsSched, 100% bit-exact!).
// Eliminates VALU RAW stalls across the 8 multiplies + 4 sad_u8/sad_hi_u8 + 4 pk_fma_f16 instructions per tile.
__device__ __forceinline__ void Glm5NextTileMulPairsSched(const uint32_t s[8], __half2 P[4]) {
#if defined(__HIP_DEVICE_COMPILE__)
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7, o[4];
  asm("v_pk_mul_lo_u16 %[t0], %[s0], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t1], %[s1], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t2], %[s2], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t3], %[s3], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t4], %[s4], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t5], %[s5], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t6], %[s6], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t7], %[s7], %[m] op_sel_hi:[0,1]\n\t"
      "v_mad_u32_u16 %[t0], %[s0].h, 0xd12d, %[t0]\n\t"
      "v_mad_u32_u16 %[t2], %[s2].l, 0xd12d, %[t2]\n\t"
      "v_mad_u32_u16 %[t4], %[s4].l, 0xd12d, %[t4]\n\t"
      "v_mad_u32_u16 %[t6], %[s6].l, 0xd12d, %[t6]\n\t"
      "v_mad_u32_u16 %[t1], %[s1].l, 0xd12d, %[t1]\n\t"
      "v_sad_u8 %[t0], %[t0], 0, 0x64006400\n\t"
      "v_mad_u32_u16 %[t3], %[s3].l, 0xd12d, %[t3]\n\t"
      "v_sad_u8 %[t2], %[t2], 0, 0x64006400\n\t"
      "v_mad_u32_u16 %[t5], %[s5].l, 0xd12d, %[t5]\n\t"
      "v_sad_u8 %[t4], %[t4], 0, 0x64006400\n\t"
      "v_mad_u32_u16 %[t7], %[s7].l, 0xd12d, %[t7]\n\t"
      "v_sad_u8 %[t6], %[t6], 0, 0x64006400\n\t"
      "v_sad_hi_u8 %[t1], %[t1], 0, %[t0]\n\t"
      "v_sad_hi_u8 %[t3], %[t3], 0, %[t2]\n\t"
      "v_sad_hi_u8 %[t5], %[t5], 0, %[t4]\n\t"
      "v_sad_hi_u8 %[t7], %[t7], 0, %[t6]\n\t"
      "v_pk_fma_f16 %[o0], %[t1], %[inv], 0xc931 op_sel_hi:[1,0,0]\n\t"
      "v_pk_fma_f16 %[o1], %[t3], %[inv], 0xc931 op_sel_hi:[1,0,0]\n\t"
      "v_pk_fma_f16 %[o2], %[t5], %[inv], 0xc931 op_sel_hi:[1,0,0]\n\t"
      "v_pk_fma_f16 %[o3], %[t7], %[inv], 0xc931 op_sel_hi:[1,0,0]"
      : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [t4] "=&v"(t4), [t5] "=&v"(t5),
        [t6] "=&v"(t6), [t7] "=&v"(t7), [o0] "=v"(o[0]), [o1] "=v"(o[1]), [o2] "=v"(o[2]), [o3] "=v"(o[3])
      : [s0] "v"(s[0]), [s1] "v"(s[1]), [s2] "v"(s[2]), [s3] "v"(s[3]), [s4] "v"(s[4]), [s5] "v"(s[5]),
        [s6] "v"(s[6]), [s7] "v"(s[7]), [m] "s"(0x83DC0000u), [inv] "s"(0x1eee1eeeu));
#pragma unroll
  for (int i = 0; i < 4; ++i) P[i] = *reinterpret_cast<const __half2*>(&o[i]);
#endif
}

// Fast bit-exact EXL3 lane state extraction + scheduled decode for K=2..8, K=25, K=35:
// - K=2: all 8 states span 30 <= 32 bits inside a0 -> 1 alignbit + 7 right shifts (zero w2, zero a1).
// - K=3: shift in {3,11,19,27}, span 37 bits -> shift + 37 <= 64 -> st[6,7] alignbit directly from w0:w1 (zero w2, zero a1).
// - K=4: shift is constant 20 across all 32 lanes, span 44 bits -> 1 alignbit + 5 shifts from a0/w1 (zero w2, zero a1).
// - K=25: shift is always in {2,6,10,14,18,22,26,30} <= 30, so state 7 ends at bit 34 <= 64 - shift and equals
//   alignbit(w0, w1, 30 - shift) directly! Drops BOTH the redundant alignbit(w0, w1, 32-shift) AND w2=0 a1 shift!
// - K=35: drops the redundant alignbit(w0, w1, 32-shift) after LaneStates<35> (st[0] = a0 directly!).
template <int K>
__device__ __forceinline__ void Glm5NextTileDecodeSched(uint32_t w0, uint32_t w1, uint32_t w2, int shift,
                                                        __half2 P[4]) {
  uint32_t st[8];
  if constexpr (K == 2) {
    (void)w2;
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
    st[0] = a0;
    st[1] = a0 >> 14;
    st[2] = a0 >> 12;
    st[3] = a0 >> 10;
    st[4] = a0 >> 8;
    st[5] = a0 >> 6;
    st[6] = a0 >> 4;
    st[7] = a0 >> 2;
  } else if constexpr (K == 3) {
    (void)w2;
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
    st[0] = a0;
    st[1] = a0 >> 13;
    st[2] = a0 >> 10;
    st[3] = a0 >> 7;
    st[4] = a0 >> 4;
    st[5] = a0 >> 1;
    st[6] = __builtin_amdgcn_alignbit(w0, w1, 30 - shift);
    st[7] = __builtin_amdgcn_alignbit(w0, w1, 27 - shift);
  } else if constexpr (K == 4) {
    (void)w2;
    (void)shift;  // LaneWindow<4> has constant shift == 20 for all 32 lanes.
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 12);
    st[0] = a0;
    st[1] = a0 >> 12;
    st[2] = a0 >> 8;
    st[3] = a0 >> 4;
    st[4] = a0;
    st[5] = w1 >> 8;
    st[6] = w1 >> 4;
    st[7] = w1;
  } else if constexpr (K == 25) {
    (void)w2;
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
    st[0] = a0;
    st[1] = a0 >> 13;
    st[2] = a0 >> 11;
    st[3] = a0 >> 8;
    st[4] = a0 >> 6;
    st[5] = a0 >> 3;
    st[6] = a0 >> 1;
    st[7] = __builtin_amdgcn_alignbit(w0, w1, 30 - shift);
  } else if constexpr (K == 35) {
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, 32 - shift);
    st[0] = a0;
    st[1] = a0 >> 12;
    st[2] = a0 >> 9;
    st[3] = a0 >> 5;
    st[4] = a0 >> 2;
    st[5] = __builtin_amdgcn_alignbit(a0, a1, 30);
    st[6] = __builtin_amdgcn_alignbit(a0, a1, 27);
    st[7] = __builtin_amdgcn_alignbit(a0, a1, 23);
  } else if constexpr (7 * K + 16 <= 64) {
    const uint32_t a0 = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
    const uint32_t a1 = __builtin_amdgcn_alignbit(w1, w2, 32 - shift);
    st[0] = a0;
#pragma unroll
    for (int j = 1; j < 8; ++j) {
      const int end = j * K + 16;
      st[j] = (end <= 32) ? (a0 >> (32 - end)) : __builtin_amdgcn_alignbit(a0, a1, 64 - end);
    }
  } else {
    crucible::LaneStates<K>(w0, w1, w2, shift, st);
    st[0] = __builtin_amdgcn_alignbit(w0, w1, 32 - shift);
  }
  Glm5NextTileMulPairsSched(st, P);
}

// Zero-sync device descriptor builder for engine/exl3/prefill_half.h::HalfGemmOutKernel<1> (L2-swizzled item order!).
// Populates LinJob[0], HalfGemmJob[0], and Exl3GemmItem[0..total-1] entirely on GPU with ZERO host syncs. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextBuildHalfGemmDescKernel(
    const __half* __restrict__ x_packed, const __half* __restrict__ w_copy,
    const __half* __restrict__ svh, float* __restrict__ dst,
    int I, int O, int M, int out_stride, int G,
    crucible::LinJob* __restrict__ out_lin, crucible::HalfGemmJob* __restrict__ out_job,
    crucible::Exl3GemmItem* __restrict__ out_items) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    crucible::LinJob L{};
    L.svh = svh;
    L.dst = dst;
    L.I = I;
    L.O = O;
    L.R = M;
    L.ldd = out_stride;
    L.epi = crucible::kEpiStore;
    out_lin[0] = L;

    crucible::HalfGemmJob J{};
    J.x = x_packed;
    J.w = w_copy;
    J.I = I;
    J.O = O;
    J.M = M;
    J.Xrows = M;
    out_job[0] = J;
  }
  const int n_b = O >> 7;
  const int n_m = (M + 127) >> 7;
  const int total = n_b * n_m;
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= total) return;
  const int full_group_items = n_b * G;
  const int g = idx / full_group_items;
  const int rem = idx - g * full_group_items;
  const int g_rows = min(G, n_m - g * G);
  const int cb = rem / g_rows;
  const int rm = rem - cb * g_rows;
  out_items[idx] = crucible::Exl3GemmItem{0, 0, (g * G + rm) * 128, cb * 8};
}

// NB-wide WMMA prefill body (NB=2 => 2 column tiles/wave = 128 cols/block, EARLY_A=true hides A behind trellis decode).
// Uses kNeedW2 = (K != 25 && K >= 5) so K=25 (95.3% of routed experts) skips 33% of trellis loads!
template <int K, int RM, int NB, bool PACKED_X, bool EARLY_A = true>
__device__ __forceinline__ void Glm5NextPrefillWideBody(
    const uint32_t* tiles, const __half* x, int I, int O, int M, int m0, int b0, uint32_t* ws,
    crucible::GemmF8* keep) {
  constexpr int T = crucible::IsHalfK(K) ? crucible::TileDwords(K) : (8 * K);
  constexpr bool kNeedW2 = (K != 25 && K >= 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const int b = b0 + wave * NB;
  if (b * 16 >= O) return;
  const int A = __builtin_amdgcn_readfirstlane(I >> 4);
  const crucible::LaneWindow<K> win(lane);
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __half* ux = Glm5NextUniformPtr(x);

  __amdgpu_buffer_rsrc_t rs[NB];
#pragma unroll
  for (int n = 0; n < NB; ++n) {
    rs[n] = crucible::StreamRsrc(ut + static_cast<size_t>(b + n) * static_cast<size_t>(A) * static_cast<size_t>(T),
                                 static_cast<uint32_t>(static_cast<size_t>(A) * static_cast<size_t>(T) * 4u));
  }
  crucible::GemmF8 acc[NB][RM] = {};
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(I) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(ux), xbytes);
  const int astep = PACKED_X ? (M * 32) : 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = m0 + r * 16 + (lane & 15);
    if constexpr (PACKED_X) {
      xo[r] = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
    } else {
      xo[r] = (row < M) ? static_cast<uint32_t>(static_cast<size_t>(row) * static_cast<size_t>(I) * 2u) : xbytes;
    }
  }
  uint32_t* w = ws + wave * crucible::kGemmWaveWords;
  const int o0 = win.d0 * 4;
  const int o1 = ((win.d0 + 1) % T) * 4;
  const int o2 = ((win.d0 + 2) % T) * 4;
  uint32_t raw[NB][kNeedW2 ? 3 : 2];
#pragma unroll
  for (int n = 0; n < NB; ++n) {
    raw[n][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o0, 0, 0);
    raw[n][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o1, 0, 0);
    if constexpr (kNeedW2) raw[n][2] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o2, 0, 0);
  }
  for (int a = 0; a < A; ++a) {
    crucible::GemmH16 afr[RM];
    auto load_a = [&] {
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        if (m0 + r * 16 >= M) break;
        afr[r] = crucible::GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
      }
      asm volatile("" ::: "memory");
    };
    if constexpr (EARLY_A) load_a();
    const int next = (a + 1) * T * 4;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
      const uint32_t w0 = raw[n][0];
      const uint32_t w1 = raw[n][1];
      uint32_t w2 = 0u;
      if constexpr (kNeedW2) w2 = raw[n][2];
      raw[n][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o0 + next, 0, 0);
      raw[n][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o1 + next, 0, 0);
      if constexpr (kNeedW2) raw[n][2] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o2 + next, 0, 0);
      __half2 p[4];
      Glm5NextTileDecodeSched<K>(w0, w1, w2, win.shift, p);
      const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
      if constexpr (!EARLY_A) {
        if (n == 0) load_a();
      }
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        if (m0 + r * 16 >= M) break;
        acc[n][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr[r], bf, acc[n][r]);
      }
    }
  }
#pragma unroll
  for (int n = 0; n < NB; ++n) {
#pragma unroll
    for (int r = 0; r < RM; ++r) keep[n * RM + r] = acc[n][r];
  }
}

// Shared fused Wht128 + svh + optional bias store from 128-col WMMA accumulators through 8 KiB LDS stage.
// Supports 4-wave NB=2 (WAVES=4) and 8-wave NB=1 (WAVES=8) without duplicating EXL3 transform sites!
template <int RM, bool HALF_OUT = false, int WAVES = 4, bool PIPELINED = false>
__device__ __forceinline__ void Glm5NextStoreFused128(
    const crucible::GemmF8* acc, const __half* svh_ptr, const float* bias_ptr, void* dst_base_v,
    int out_stride, int M, int m0, int b0, float* stage) {
  static_assert(WAVES == 4 || WAVES == 8);
  constexpr int kNb = (WAVES == 4) ? 2 : 1;
  constexpr int kRowsPerWave = 16 / WAVES;
  // Two rows share each WMMA store. Flip the 16-column bank group on odd
  // rows without splitting the four adjacent values that each WHT lane reads.
  auto offset = [](int row, int col) { return row * 128 + (col ^ ((row & 1) << 4)); };
  int tid = threadIdx.x;
  // Compute lane addresses after the long K loop, not across it.
  if constexpr (PIPELINED) asm volatile("" : "+v"(tid));
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int c = b0 * 16 + lane * 4;
  float svh[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) svh[i] = __half2float(svh_ptr[c + i]);
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row0 = m0 + r * 16;
    if constexpr (!PIPELINED) {
      if (row0 >= M) break;
    }
    if constexpr (PIPELINED) crucible::GemmGroupSync();
    else __syncthreads();
#pragma unroll
    for (int nb = 0; nb < kNb; ++nb) {
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        stage[offset(2 * z + (lane >> 4), (wave * kNb + nb) * 16 + (lane & 15))] = acc[nb * RM + r][z];
      }
    }
    if constexpr (PIPELINED) crucible::GemmGroupSync();
    else __syncthreads();
#pragma unroll
    for (int h = 0; h < kRowsPerWave; ++h) {
      const int lr = wave * kRowsPerWave + h;
      const int row = row0 + lr;
      if (row >= M) break;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = stage[offset(lr, lane * 4) + i];
      if constexpr (PIPELINED) crucible::Wht128Lane(v, lane);
      else crucible::Wht128(v);
      if constexpr (HALF_OUT) {
        float out4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float val = v[i] * crucible::kHadNorm * svh[i];
          const float bv = bias_ptr ? (val + bias_ptr[c + i]) : val;
          out4[i] = isnan(bv) ? bv : fminf(65504.0f, fmaxf(-65504.0f, bv));
        }
        const __half2 h01 = __floats2half2_rn(out4[0], out4[1]);
        const __half2 h23 = __floats2half2_rn(out4[2], out4[3]);
        __half* dh = reinterpret_cast<__half*>(dst_base_v) + static_cast<size_t>(row) * static_cast<size_t>(out_stride) + c;
        *reinterpret_cast<uint2*>(dh) = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                   *reinterpret_cast<const uint32_t*>(&h23));
      } else {
        float* d = reinterpret_cast<float*>(dst_base_v) + static_cast<size_t>(row) * static_cast<size_t>(out_stride) + c;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float val = v[i] * crucible::kHadNorm * svh[i];
          d[i] = bias_ptr ? (val + bias_ptr[c + i]) : val;
        }
      }
    }
  }
}

// 4-wave (128-thread) NB=2 RM=1..8 (up to 128x128 tile!) windowed PACKED_X WMMA EXL3 body (adapted from exl3_moe_window.h):
// Combines NB=2 (2x A-fragment reuse) + RM=8 (ZERO split up to 128 rows, 2x fewer EXL3 decodes!) + paired LDS publication
// (GemmNativeStore/GemmStoredFragment: 6 KiB LDS, half the wave fences!) + anti-hoist asm barrier + no-w2 for K=25. SCRATCH=0.
template <int K, int RM, int WINDOW>
__device__ __forceinline__ void Glm5NextMoeWindowBody(
    const uint32_t* tiles, const __half* x_packed, int in_dim, int out_dim, int M, int m0, int b0,
    uint32_t* ws, crucible::GemmF8* keep) {
  static_assert(RM >= 1 && RM <= 8 && WINDOW >= 1 && WINDOW <= 3 && WINDOW <= RM);
  static_assert(8 * crucible::kGemmWaveWords <= 16 * 128);
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int NB = 2;
  constexpr int T = crucible::IsHalfK(K) ? crucible::TileDwords(K) : (8 * K);
  constexpr bool kNeedW2 = (K != 25 && K >= 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const int b = b0 + wave * NB;
  if (b * 16 >= out_dim) return;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const crucible::LaneWindow<K> win(lane);
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __half* ux = Glm5NextUniformPtr(x_packed);

  __amdgpu_buffer_rsrc_t rs[NB];
#pragma unroll
  for (int n = 0; n < NB; ++n) {
    rs[n] = crucible::StreamRsrc(ut + static_cast<size_t>(b + n) * static_cast<size_t>(A) * static_cast<size_t>(T),
                                 static_cast<uint32_t>(static_cast<size_t>(A) * static_cast<size_t>(T) * 4u));
  }
  crucible::GemmF8 acc[NB][RM] = {};
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(in_dim) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(ux), xbytes);
  const int astep = M * 32;
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = m0 + r * 16 + (lane & 15);
    xo[r] = (row < M) ? static_cast<uint32_t>(row) * 32u : xbytes;
  }
  const int o0 = win.d0 * 4;
  const int o1 = ((win.d0 + 1) % T) * 4;
  const int o2 = ((win.d0 + 2) % T) * 4;
  uint32_t raw[NB][kNeedW2 ? 3 : 2];
#pragma unroll
  for (int n = 0; n < NB; ++n) {
    raw[n][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o0, 0, 0);
    raw[n][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o1, 0, 0);
    if constexpr (kNeedW2) raw[n][2] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o2, 0, 0);
  }
  uint32_t* w0_lds = ws + (wave * NB) * crucible::kGemmWaveWords;
  uint32_t* w1_lds = ws + (wave * NB + 1) * crucible::kGemmWaveWords;
  for (int a = 0; a < A; ++a) {
    crucible::GemmH16 afr[WINDOW];
#pragma unroll
    for (int r = 0; r < WINDOW; ++r) afr[r] = crucible::GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
    asm volatile("" ::: "memory");
    const int next = (a + 1) * T * 4;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
      const uint32_t w0 = raw[n][0];
      const uint32_t w1 = raw[n][1];
      uint32_t w2 = 0u;
      if constexpr (kNeedW2) w2 = raw[n][2];
      raw[n][0] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o0 + next, 0, 0);
      raw[n][1] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o1 + next, 0, 0);
      if constexpr (kNeedW2) raw[n][2] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], o2 + next, 0, 0);
      __half2 p[4];
      Glm5NextTileDecodeSched<K>(w0, w1, w2, win.shift, p);
      crucible::GemmNativeStore(p, (n == 0) ? w0_lds : w1_lds, lane);
    }
    crucible::GemmWaveSync();
    const crucible::GemmH16 bf0 = crucible::GemmStoredFragment(w0_lds, lane);
    const crucible::GemmH16 bf1 = crucible::GemmStoredFragment(w1_lds, lane);
#pragma unroll
    for (int r = 0; r < RM; ++r) {
      const crucible::GemmH16 af = afr[r % WINDOW];
      acc[0][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[0][r]);
      acc[1][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[1][r]);
      asm volatile("" : : "v"(acc[0][r]), "v"(acc[1][r]) : "memory");
      if (r + WINDOW < RM) {
        afr[r % WINDOW] = crucible::GemmAFragment<false>(xrs, xo[r + WINDOW], a, nullptr, 0, astep);
      }
    }
    crucible::GemmWaveSync();
  }
#pragma unroll
  for (int n = 0; n < NB; ++n) {
#pragma unroll
    for (int r = 0; r < RM; ++r) keep[n * RM + r] = acc[n][r];
  }
#endif
}

// Dedicated K=6 4-wave (128-thread) NB=2 RM=8 (128x128 tile!) fused Prefill GEMM + WHT128 + svh for M >= 128!
// Combines NB=2 (2x A-reuse) + RM=8 (2x fewer K=6 EXL3 decodes!) + MALL-friendly m0-inner grid! Bit-exact. SCRATCH=0.
template <bool HALF_OUT = false>
__global__ void __launch_bounds__(128) Glm5NextExl3PrefillK6Out128W4Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, void* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
  __shared__ float stage[16 * 128];
  const int m0 = static_cast<int>(blockIdx.x) * 128;
  const int b0 = static_cast<int>(blockIdx.y) * 8;
  if (b0 * 16 >= out_dim || m0 >= M) return;
  crucible::GemmF8 acc[2 * 8];
  Glm5NextMoeWindowBody<6, 8, 2>(tiles, xh_packed, in_dim, out_dim, M, m0, b0,
                                    reinterpret_cast<uint32_t*>(stage), acc);
  Glm5NextStoreFused128<8, HALF_OUT, 4>(acc, svh, bias, dst, out_stride, M, m0, b0, stage);
}

// Each wave computes a 16-column tile. Prefetch both WMMA operands so the dot product
// does not wait for an activation load issued in the same iteration.
template <int K, bool Stream = false>
__global__ void __launch_bounds__(256) Glm5NextExl3DecodeWmmaKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K >= 3 && K <= 6);
  __shared__ float stage[16 * 128];
  constexpr int kT = 8 * K;
  constexpr int kPf = 4;
  constexpr int kCache = Stream ? 6 : 0;
  constexpr bool kNeedW2 = (K >= 5);

  const int b0 = static_cast<int>(blockIdx.x) * 8;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const int b = b0 + wave;
  if (b * 16 >= out_dim) return;

  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const crucible::LaneWindow<K> win(lane);
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __half* ux = Glm5NextUniformPtr(xh_packed);
  const __amdgpu_buffer_rsrc_t rs = crucible::StreamRsrc(
      ut + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
      static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(in_dim) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(ux), xbytes);
  const int astep = M * 32;
  const int row = lane & 15;
  const uint32_t xo = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
  uint32_t* w = reinterpret_cast<uint32_t*>(stage) + wave * crucible::kGemmWaveWords;
  const int o0 = win.d0 * 4;
  const int o1 = ((win.d0 + 1) % kT) * 4;
  const int o2 = ((win.d0 + 2) % kT) * 4;

  crucible::GemmH16 activations[kPf];
  uint32_t ring[kPf][kNeedW2 ? 3 : 2];
#pragma unroll
  for (int f = 0; f < kPf; ++f) {
    activations[f] = crucible::GemmAFragment<false>(xrs, xo, f, nullptr, 0, astep);
    const int so = f * kT * 4;
    ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCache);
    ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCache);
    if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCache);
    __builtin_amdgcn_sched_barrier(0);
  }

  crucible::GemmF8 acc = {};
  for (int base = 0; base < A; base += kPf) {
#pragma unroll
    for (int f = 0; f < kPf; ++f) {
      const int a = base + f;
      __half2 p[4];
      const uint32_t w2 = kNeedW2 ? ring[f][2] : 0u;
      Glm5NextTileDecodeSched<K>(ring[f][0], ring[f][1], w2, win.shift, p);
      const auto afr = activations[f];
      // The bounded input descriptor zeroes refills past the last K tile.
      activations[f] = crucible::GemmAFragment<false>(xrs, xo, a + kPf, nullptr, 0, astep);
      const int so_next = (a + kPf) * kT * 4;
      ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, kCache);
      ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, kCache);
      if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, kCache);
      __builtin_amdgcn_sched_barrier(0);
      // LDS B-transpose is faster than register permlanex16 on gfx1151 (verified by rocprofv3).
      const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr, bf, acc);
    }
  }
  crucible::GemmF8 keep[1] = {acc};
  Glm5NextStoreFused128<1, false, 8>(keep, svh, bias, dst, out_stride, M, 0, b0, stage);
#endif
}

// Persistent staggered K=6 WMMA decode kernel (M in 5..16, I > 4096 or small A; off under CRUCIBLE_EXACT=1).
// Removes sched_barrier stalls and breaks 96/192 KiB column-stride DRAM camping via wave+group A-stagger.
// Grid: min(40, O/128), Block: 256. SCRATCH=0.
template <bool Stream>
__global__ void __launch_bounds__(256) Glm5NextExl3StagDecodeWmmaK6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
#if defined(__HIP_DEVICE_COMPILE__)
  __shared__ float stage[16 * 128];
  constexpr int kT = 48;
  constexpr int kPf = 4;
  constexpr int kCache = Stream ? 6 : 0;

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_steps = A >> 2;
  const crucible::LaneWindow<6> win(lane);
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __half* ux = Glm5NextUniformPtr(xh_packed);
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(in_dim) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(ux), xbytes);
  const int astep = M * 32;
  const int row = lane & 15;
  const uint32_t xo = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
  uint32_t* w = reinterpret_cast<uint32_t*>(stage) + wave * crucible::kGemmWaveWords;
  const int o0 = win.d0 * 4;
  const int o1 = ((win.d0 + 1) % kT) * 4;
  const int o2 = ((win.d0 + 2) % kT) * 4;

  for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += static_cast<int>(gridDim.x)) {
    const int b0 = g * 8;
    const int b = b0 + wave;
    const auto rs = crucible::StreamRsrc(
        ut + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    const ChannelStagger s_at{n_steps, DenseChannelOffset(n_steps, wave, g)};

    crucible::GemmH16 activations[kPf];
    uint32_t ring[kPf][3];
    const int a0 = s_at(0) << 2;
#pragma unroll
    for (int f = 0; f < kPf; ++f) {
      activations[f] = crucible::GemmAFragment<false>(xrs, xo, a0 + f, nullptr, 0, astep);
      const int so = (a0 + f) * kT * 4;
      ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCache);
      ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCache);
      ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCache);
    }

    crucible::GemmF8 acc = {};
    for (int s = 0; s < n_steps; ++s) {
      const int an = (s + 1 < n_steps) ? (s_at(s + 1) << 2) : -1;
#pragma unroll
      for (int f = 0; f < kPf; ++f) {
        __half2 p[4];
        Glm5NextTileDecodeSched<6>(ring[f][0], ring[f][1], ring[f][2], win.shift, p);
        const auto afr = activations[f];
        if (an >= 0) {
          activations[f] = crucible::GemmAFragment<false>(xrs, xo, an + f, nullptr, 0, astep);
          const int so_next = (an + f) * kT * 4;
          ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, kCache);
          ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, kCache);
          ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, kCache);
        }
        const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr, bf, acc);
      }
    }
    crucible::GemmF8 keep[1] = {acc};
    Glm5NextStoreFused128<1, false, 8>(keep, svh, bias, dst, out_stride, M, 0, b0, stage);
    __syncthreads();
  }
#endif
}

// Output transform of the columns c .. c + 3 of one row: one lane of the 128-point Hadamard, svh and bias.
__device__ __forceinline__ void Glm5NextCoopOutLane(const float* s, const __half* svh, const float* bias, int c, float* d) {
  float v[4] = {s[0], s[1], s[2], s[3]};
  crucible::Wht128(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float y = v[i] * crucible::kHadNorm * __half2float(svh[c + i]);
    d[i] = bias ? y + bias[c + i] : y;
  }
}

// Persistent cooperative 8-wave same-column K=6 WMMA decode kernel (M in 5..16, I <= 4096; off under CRUCIBLE_EXACT=1).
// All 8 waves stream one 16-column slab contiguously via b128, reaching 214-226 GB/s on large matrices and
// replacing 60-88 GB/s StreamGemv on small-O matrices (shared.gate/up, mla.q_a, mla.kv_a). Grid: min(40, O/128). SCRATCH=0.
template <bool Stream>
__global__ void __launch_bounds__(256) Glm5NextExl3CoopDecodeWmmaK6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = 48;
  constexpr int kChunk = 8;
  constexpr int kChunkBytes = kChunk * kT * 4;
  constexpr int kPad = 132;
  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  alignas(16) __shared__ uint32_t s_wt[8 * kChunk * kT];               // 12,288 B
  alignas(16) __shared__ uint32_t s_tr[8 * crucible::kGemmWaveWords];  // 6,144 B (8 * 192 * 4)
  alignas(16) __shared__ float s_red[8][16][16];                       // 8,192 B
  alignas(16) __shared__ float stage[16 * kPad];                       // 8,448 B

  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_chunks = A >> 3;
  const int c_begin = (wave * n_chunks) >> 3;
  const int c_end = ((wave + 1) * n_chunks) >> 3;
  const int w_chunks = c_end - c_begin;
  const int w_a0 = c_begin << 3;

  const crucible::LaneWindow<6> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __half* ux = Glm5NextUniformPtr(xh_packed);
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(in_dim) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(ux), xbytes);
  const int astep = M * 32;
  const int row = lane & 15;
  const uint32_t xo = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
  uint32_t* w = s_tr + wave * crucible::kGemmWaveWords;
  uint32_t* wt_wave = s_wt + wave * (kChunk * kT);
  B128u4* wt_dst = reinterpret_cast<B128u4*>(wt_wave);

  for (int g = static_cast<int>(blockIdx.x); g < n_groups; g += static_cast<int>(gridDim.x)) {
    const int col_rot = g & 7;
    for (int ci_step = 0; ci_step < 8; ++ci_step) {
      const int col_i = (ci_step + col_rot) & 7;
      const int b = g * 8 + col_i;
      const auto rs = crucible::StreamRsrc(
          ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(w_a0)) * kT,
          static_cast<uint32_t>(static_cast<size_t>(w_chunks * kChunk) * kT * 4u));
      B128u4 wbuf[3];
      auto load_wt = [&](int ci) {
        const int so = ci * kChunkBytes;
        wbuf[0] = crucible::LoadB128<Stream ? 6 : 0>(rs, lane * 16, so);
        wbuf[1] = crucible::LoadB128<Stream ? 6 : 0>(rs, (32 + lane) * 16, so);
        wbuf[2] = crucible::LoadB128<Stream ? 6 : 0>(rs, (64 + lane) * 16, so);
      };
      crucible::GemmF8 acc = {};
      if (w_chunks > 0) load_wt(0);
      for (int c = 0; c < w_chunks; ++c) {
        wt_dst[lane] = wbuf[0];
        wt_dst[32 + lane] = wbuf[1];
        wt_dst[64 + lane] = wbuf[2];
        crucible::GemmWaveSync();
        if (c + 1 < w_chunks) load_wt(c + 1);
        const int a_base = w_a0 + (c << 3);
#pragma unroll
        for (int f = 0; f < kChunk; ++f) {
          const uint32_t* tp = wt_wave + f * kT;
          __half2 p[4];
          Glm5NextTileDecodeSched<6>(tp[d0], tp[d1], tp[d2], win.shift, p);
          const auto afr = crucible::GemmAFragment<false>(xrs, xo, a_base + f, nullptr, 0, astep);
          const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(afr, bf, acc);
        }
        crucible::GemmWaveSync();
      }
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        s_red[wave][2 * z + (lane >> 4)][lane & 15] = acc[z];
      }
      __syncthreads();
      if (tid < M * 16) {
        const int r = tid >> 4;
        const int c16 = tid & 15;
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) sum += s_red[ww][r][c16];
        stage[r * kPad + col_i * 16 + c16] = sum;
      }
      __syncthreads();
    }
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < M; r += 8)
      Glm5NextCoopOutLane(stage + r * kPad + lane * 4, svh, bias, c0, dst + static_cast<size_t>(r) * out_stride + c0);
    __syncthreads();
  }
#endif
}

// Persistent staggered b128 K=6 GEMV (R=1..4) with optional K-split S (off under CRUCIBLE_EXACT=1).
// Eliminates 48/96/192 KiB power-of-two column-stride DRAM channel camping via wave+task chunk staggering
// and contiguous b128 loads staged through per-wave LDS. Grid: min(40, (O/128)*S), Block: 256. SCRATCH=0.
template <int R, bool Stream = false>
__global__ void __launch_bounds__(256) Glm5NextExl3StagB128K6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh, const float* __restrict__ bias,
    const __half* __restrict__ xh, float* __restrict__ partial, unsigned* __restrict__ done,
    float* __restrict__ dst, int in_dim, int out_dim, int out_stride, int S) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(R >= 1 && R <= 4);
  constexpr int kT = 48;
  constexpr int kChunk = 8;
  constexpr int kChunkBytes = kChunk * kT * 4;
  extern __shared__ uint32_t xs[];
  alignas(16) __shared__ uint32_t s_wt[8 * kChunk * kT];  // 12,288 B
  alignas(16) __shared__ float s_out[R][128];             // <= 2,048 B
  __shared__ bool s_last;

  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int n_chunks = span >> 3;
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int total_tasks = n_groups * S;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const crucible::LaneWindow<6> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const uint32_t* xg = reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr(xh));
  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  uint32_t* wt_wave = s_wt + wave * (kChunk * kT);
  B128u4* wt_dst = reinterpret_cast<B128u4*>(wt_wave);

  if (S == 1) {
    for (int i = tid; i < R * A * 8; i += 256) xs[i] = xg[i];
    __syncthreads();
  }

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int s = (S == 1) ? 0 : (task / n_groups);
    const int g = (S == 1) ? task : (task - s * n_groups);
    const int a_start = s * span;
    if (S > 1) {
      const int row_words = span * 8;
      for (int i = tid; i < R * row_words; i += 256) {
        const int r = i / row_words;
        const int o = i - r * row_words;
        xs[i] = xg[(static_cast<size_t>(r) * static_cast<size_t>(A) + static_cast<size_t>(a_start)) * 8u + o];
      }
      __syncthreads();
    }

    const int b = g * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a_start)) * kT,
        static_cast<uint32_t>(static_cast<size_t>(span) * kT * 4u));
    const ChannelStagger c_at{n_chunks, DenseChannelOffset(n_chunks, wave, task)};
    B128u4 wbuf[3];
    auto load_wt = [&](int ci) {
      const int so = c_at(ci) * kChunkBytes;
      wbuf[0] = crucible::LoadB128<Stream ? 6 : 0>(rs, lane * 16, so);
      wbuf[1] = crucible::LoadB128<Stream ? 6 : 0>(rs, (32 + lane) * 16, so);
      wbuf[2] = crucible::LoadB128<Stream ? 6 : 0>(rs, (64 + lane) * 16, so);
    };
    float acc[R][2] = {};
    load_wt(0);
    for (int c = 0; c < n_chunks; ++c) {
      wt_dst[lane] = wbuf[0];
      wt_dst[32 + lane] = wbuf[1];
      wt_dst[64 + lane] = wbuf[2];
      crucible::GemmWaveSync();
      if (c + 1 < n_chunks) load_wt(c + 1);
      const int a_loc = c_at(c) << 3;
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        Glm5NextTileDecodeSched<6>(tp[d0], tp[d1], tp[d2], win.shift, P);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint32_t* xr = xs + (r * span + a_loc + f) * 8;
          const uint32_t xa = xr[q], xb = xr[4 + q];
          acc[r][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[r][0]);
          acc[r][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), acc[r][0]);
          acc[r][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[r][1]);
          acc[r][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), acc[r][1]);
        }
      }
      crucible::GemmWaveSync();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v = acc[r][c];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        acc[r][c] = v;
      }
      if (q == 0) {
        if (S == 1) {
          s_out[r][wave * 16 + (lane >> 2)] = acc[r][0];
          s_out[r][wave * 16 + (lane >> 2) + 8] = acc[r][1];
        } else {
          const int col = 16 * b + (lane >> 2);
          // Match crucible::LinOutBlock layout: ((size_t)s * R + r) * out_dim + col.
          float* out = partial + (static_cast<size_t>(s) * R + static_cast<size_t>(r)) * static_cast<size_t>(out_dim);
          out[col] = acc[r][0];
          out[col + 8] = acc[r][1];
        }
      }
    }
    if (S == 1) {
      __syncthreads();
      const int c0 = g * 128 + lane * 4;
      for (int r = wave; r < R; r += 8) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = s_out[r][lane * 4 + i];
        crucible::Wht128(v);
        float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + c0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float y = v[i] * crucible::kHadNorm * __half2float(svh[c0 + i]);
          if (bias) y += bias[c0 + i];
          d[i] = y;
        }
      }
      __syncthreads();
    } else {
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        s_last = __hip_atomic_fetch_add(done + g, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                 static_cast<unsigned>(S - 1);
        if (s_last) __hip_atomic_store(done + g, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      __syncthreads();
      if (s_last) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        crucible::LinJob job{};
        job.svh = svh;
        job.partial = partial;
        job.O = out_dim;
        job.S = S;
        job.R = R;
        const int c0 = g * 128 + lane * 4;
        for (int r = wave; r < R; r += 8) {
          float v[4];
          crucible::LinOutBlock(job, r, g, v);
          float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + c0;
#pragma unroll
          for (int i = 0; i < 4; ++i) d[i] = bias ? (v[i] + bias[c0 + i]) : v[i];
        }
      }
      __syncthreads();
    }
  }
#endif
}

// Single-launch fused shared-expert gate+up K=6 staggered b128 GEMV (R=1..4, S=1, zero partial/atomics).
// Off under CRUCIBLE_EXACT=1. Grid: min(40, 2*(O/128)), Block: 256. SCRATCH=0.
template <int R>
__global__ void __launch_bounds__(256) Glm5NextSharedGateUpStagB128K6Kernel(
    const uint32_t* __restrict__ tiles_g, const __half* __restrict__ suh_g, const __half* __restrict__ svh_g,
    const uint32_t* __restrict__ tiles_u, const __half* __restrict__ suh_u, const __half* __restrict__ svh_u,
    const float* __restrict__ src, float* __restrict__ dst_g, float* __restrict__ dst_u,
    int in_dim, int out_dim) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(R >= 1 && R <= 4);
  constexpr int kT = 48;
  constexpr int kChunk = 8;
  constexpr int kChunkBytes = kChunk * kT * 4;
  extern __shared__ uint32_t xs[];
  alignas(16) __shared__ uint32_t s_wt[8 * kChunk * kT];  // 12,288 B
  alignas(16) __shared__ float s_out[R][128];             // <= 2,048 B

  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_in_blks = in_dim >> 7;
  const int n_chunks = A >> 3;
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int total_tasks = 2 * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const crucible::LaneWindow<6> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;
  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  uint32_t* wt_wave = s_wt + wave * (kChunk * kT);
  B128u4* wt_dst = reinterpret_cast<B128u4*>(wt_wave);
  __half* xs_h = reinterpret_cast<__half*>(xs);
  int loaded_z = -1;

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int z = (task >= n_groups) ? 1 : 0;
    const int g = z ? (task - n_groups) : task;
    if (z != loaded_z) {
      const __half* suh = z ? suh_u : suh_g;
      for (int w = wave; w < R * n_in_blks; w += 8) {
        const int r = w / n_in_blks;
        const int blk = w - r * n_in_blks;
        const int c0 = blk * 128 + lane * 4;
        const float* s = src + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
        __half scale_in[4];
        crucible::LinScaleLane(suh, c0, scale_in);
        float v[4];
        crucible::LinInLane(s, scale_in, v);
        __half* d = xs_h + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + c0;
#pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
      }
      loaded_z = z;
      __syncthreads();
    }

    const uint32_t* tiles = Glm5NextUniformPtr(z ? tiles_u : tiles_g);
    const __half* svh = z ? svh_u : svh_g;
    float* dst = z ? dst_u : dst_g;
    const int b = g * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        tiles + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    const ChannelStagger c_at{n_chunks, DenseChannelOffset(n_chunks, wave, g, z)};
    B128u4 wbuf[3];
    auto load_wt = [&](int ci) {
      const int so = c_at(ci) * kChunkBytes;
      wbuf[0] = crucible::LoadB128<6>(rs, lane * 16, so);
      wbuf[1] = crucible::LoadB128<6>(rs, (32 + lane) * 16, so);
      wbuf[2] = crucible::LoadB128<6>(rs, (64 + lane) * 16, so);
    };
    float acc[R][2] = {};
    load_wt(0);
    for (int c = 0; c < n_chunks; ++c) {
      wt_dst[lane] = wbuf[0];
      wt_dst[32 + lane] = wbuf[1];
      wt_dst[64 + lane] = wbuf[2];
      crucible::GemmWaveSync();
      if (c + 1 < n_chunks) load_wt(c + 1);
      const int a_loc = c_at(c) << 3;
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        Glm5NextTileDecodeSched<6>(tp[d0], tp[d1], tp[d2], win.shift, P);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const uint32_t* xr = xs + (r * A + a_loc + f) * 8;
          const uint32_t xa = xr[q], xb = xr[4 + q];
          acc[r][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[r][0]);
          acc[r][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), acc[r][0]);
          acc[r][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[r][1]);
          acc[r][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), acc[r][1]);
        }
      }
      crucible::GemmWaveSync();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        float v = acc[r][c];
        v += __shfl_xor(v, 1);
        v += __shfl_xor(v, 2);
        acc[r][c] = v;
      }
      if (q == 0) {
        s_out[r][wave * 16 + (lane >> 2)] = acc[r][0];
        s_out[r][wave * 16 + (lane >> 2) + 8] = acc[r][1];
      }
    }
    __syncthreads();
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < R; r += 8) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = s_out[r][lane * 4 + i];
      crucible::Wht128(v);
      float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_dim) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) d[i] = v[i] * crucible::kHadNorm * __half2float(svh[c0 + i]);
    }
    __syncthreads();
  }
#endif
}

// ---------------------------------------------------------------------------
// Shared Hadamard-domain Q2 table. The draft and the target rescore different numbers of K6 blocks.
// ---------------------------------------------------------------------------
inline constexpr int kGlm5DraftQ2TopBlocks = 8;

__global__ void __launch_bounds__(256) Glm5NextBuildDraftHeadQ2Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh,
    int vocab_size, uint4* __restrict__ out_words, __half* __restrict__ out_scales, bool front = false) {
  constexpr int kH = 4096;
  constexpr int kA = kH / 16;   // 256
  constexpr int kT = 48;        // K=6 dwords/tile
  constexpr int kGroups = 64;   // 64 groups of 64 contiguous cols = 4096
  __shared__ float s_mat[128][64];  // 32 KiB FP32 LDS

  const int g = static_cast<int>(blockIdx.x);
  if (g * 128 >= vocab_size) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int q = lane & 3;
  const int sub_row = lane >> 2;
  const crucible::LaneWindow<6> win(lane);
  const int d0 = win.d0;
  const int d1 = (win.d0 + 1) % kT;
  const int d2 = (win.d0 + 2) % kT;
  const int b = g * 8 + wave;

  float svh_lane[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    svh_lane[i] = crucible::kHadNorm * __half2float(svh[g * 128 + lane * 4 + i]);
  }

  for (int grp = 0; grp < kGroups; ++grp) {
    for (int da = 0; da < 4; ++da) {
      const int a = grp * 4 + da;
      const uint32_t* tp = tiles + (static_cast<size_t>(b) * static_cast<size_t>(kA) + static_cast<size_t>(a)) * kT;
      __half2 P[4];
      Glm5NextTileDecodeSched<6>(tp[d0], tp[d1], tp[d2], win.shift, P);
      const float2 f0 = __half22float2(P[0]);
      const float2 f1 = __half22float2(P[1]);
      const float2 f2 = __half22float2(P[2]);
      const float2 f3 = __half22float2(P[3]);
      const int r0 = wave * 16 + sub_row;
      const int c0 = da * 16 + q * 2;
      s_mat[r0][c0] = f0.x;
      s_mat[r0][c0 + 1] = f0.y;
      s_mat[r0][c0 + 8] = f1.x;
      s_mat[r0][c0 + 9] = f1.y;
      s_mat[r0 + 8][c0] = f2.x;
      s_mat[r0 + 8][c0 + 1] = f2.y;
      s_mat[r0 + 8][c0 + 8] = f3.x;
      s_mat[r0 + 8][c0 + 9] = f3.y;
    }
    __syncthreads();

    for (int ck = 0; ck < 8; ++ck) {
      const int col = wave * 8 + ck;
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = s_mat[lane * 4 + i][col];
      crucible::Wht128(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) s_mat[lane * 4 + i][col] = v[i] * svh_lane[i];
    }
    __syncthreads();

    if (tid < 128) {
      float amax = 0.0f;
      for (int c = 0; c < 64; ++c) amax = fmaxf(amax, fabsf(s_mat[tid][c]));
      float best_s = 0.0f;
      float best_err = INFINITY;
      if (amax > 0.0f && isfinite(amax)) {
        for (int k = 0; k < 16; ++k) {
          const float s = __half2float(__float2half(amax / 1.5f * (1.0f - 0.03f * k)));
          if (!(s > 0.0f)) continue;
          const float inv_s = 1.0f / s;
          float err = 0.0f;
          for (int c = 0; c < 64; ++c) {
            const float xv = s_mat[tid][c];
            const float qv = fminf(fmaxf(rintf(xv * inv_s + 1.5f), 0.0f), 3.0f);
            const float d = xv - (qv - 1.5f) * s;
            err = fmaf(d, d, err);
          }
          if (err < best_err) {
            best_err = err;
            best_s = s;
          }
        }
      }
      uint32_t w4[4] = {0u, 0u, 0u, 0u};
      const float inv_best = (best_s > 0.0f) ? (1.0f / best_s) : 0.0f;
      for (int c = 0; c < 64; ++c) {
        const uint32_t qv = (best_s > 0.0f)
                                ? static_cast<uint32_t>(fminf(fmaxf(rintf(s_mat[tid][c] * inv_best + 1.5f), 0.0f), 3.0f))
                                : 2u;
        const int pair = c >> 1;      // 0..31
        const int wi = pair >> 3;     // 0..3
        const int jj = pair & 7;      // 0..7
        const int sh = (c & 1) * 16 + jj * 2;
        w4[wi] |= qv << sh;
      }
      // The target reads two groups for each 16-token tile in one wave. Preserve the draft-only layout on rollback.
      const int row = g * 128 + tid;
      const size_t row_idx = front ? (size_t(grp >> 1) * (vocab_size >> 4) + (row >> 4)) * 32u +
                                         (grp & 1) * 16 + (row & 15)
                                   : size_t(row) * kGroups + grp;
      out_words[row_idx] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
      out_scales[row_idx] = __float2half(best_s);
    }
    __syncthreads();
  }
}

template <int NR>
__global__ void __launch_bounds__(256) Glm5NextDraftQ2GemvKernel(
    const uint4* __restrict__ words, const __half* __restrict__ scales, const __half* __restrict__ xh,
    int vocab_size, float* __restrict__ logits, float* __restrict__ maxima) {
  static_assert(NR >= 1 && NR <= 4);
  constexpr int kH2 = 2048;   // 4096 / 2 half2 words per row
  constexpr int kGroups = 64; // 64 groups of 32 half2 pairs
  extern __shared__ uint32_t xs_raw[];  // 0 B static LDS so NR=4 stays at exactly 32,768 B (2 WGs/CU!)

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int blk = static_cast<int>(blockIdx.x);
  if (blk * 128 >= vocab_size) return;

  // Transpose xh[r, grp * 32 + k] -> xs[r, k * 64 + grp] so lanes 0..31 read 32 consecutive LDS banks (ZERO conflicts!).
  const uint32_t* xh32 = reinterpret_cast<const uint32_t*>(xh);
  for (int i = tid; i < NR * kH2; i += 256) {
    const int r = i >> 11;
    const int h2 = i & 2047;
    const int grp = h2 >> 5;
    const int k = h2 & 31;
    xs_raw[r * kH2 + k * 64 + grp] = xh32[i];
  }
  __syncthreads();

  const __half2* xs = reinterpret_cast<const __half2*>(xs_raw);
  const __half2 bias = __float2half2_rn(1024.0f);
  const __half2 center = __float2half2_rn(1.5f);
  float best[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) best[r] = -INFINITY;

  using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
  const int row_base = blk * 128 + wave * 16;
  for (int rw = 0; rw < 16; ++rw) {
    const size_t row = static_cast<size_t>(row_base + rw);
    const size_t base_g = row * kGroups;
    float acc[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int grp = pass * 32 + lane;
      const u32x4 wv_raw = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(words + base_g + grp));
      const uint16_t sc_u = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(scales + base_g + grp));
      const uint32_t w4[4] = {wv_raw[0], wv_raw[1], wv_raw[2], wv_raw[3]};
      const float sc = __half2float(*reinterpret_cast<const __half*>(&sc_u));
      float part[NR];
#pragma unroll
      for (int r = 0; r < NR; ++r) part[r] = 0.0f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
          uint32_t h = ((w4[wi] >> (jj * 2)) & 0x00030003u) | 0x64006400u;
          const __half2 v = __hsub2(__hsub2(*reinterpret_cast<__half2*>(&h), bias), center);
          const int x_off = (wi * 8 + jj) * 64 + grp;
#pragma unroll
          for (int r = 0; r < NR; ++r) {
            part[r] = crucible::Dot2(v, xs[r * kH2 + x_off], part[r]);
          }
        }
        if constexpr (NR >= 2) {
#pragma unroll
          for (int r = 0; r < NR; ++r) asm volatile("" : "+v"(part[r]));
          __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (int r = 0; r < NR; ++r) acc[r] = fmaf(part[r], sc, acc[r]);
    }

#pragma unroll
    for (int r = 0; r < NR; ++r) {
      float v = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
      if (lane == 0) logits[static_cast<size_t>(r) * static_cast<size_t>(vocab_size) + row] = v;
      best[r] = fmaxf(best[r], v);
    }
  }

  // Reuse dead xs_raw for wave_max reduction (0 B static LDS!).
  __syncthreads();
  float* wave_max = reinterpret_cast<float*>(xs_raw);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; ++r) wave_max[wave * NR + r] = best[r];
  }
  __syncthreads();
  if (tid < NR) {
    float m = -INFINITY;
    for (int w = 0; w < 8; ++w) m = fmaxf(m, wave_max[w * NR + tid]);
    maxima[static_cast<size_t>(tid) * static_cast<size_t>(vocab_size >> 7) + static_cast<size_t>(blk)] = m;
  }
}

// Fast 1,024-token exact-block argmax + top-1 prob kernel for DraftHeadQ2 (~2 us vs 172-459 us full-vocab scan!).
// Grid: B blocks, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextDraftQ2ArgmaxKernel(
    const float* __restrict__ logits_bxv, const int* __restrict__ chosen, int B, int vocab,
    int* __restrict__ out_ids, float* __restrict__ out_prob) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B || vocab <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const float* row = logits_bxv + static_cast<size_t>(b) * static_cast<size_t>(vocab);
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  __shared__ float s_max;

  float bv = -INFINITY;
  int bi = -1;
  for (int i = tid; i < kGlm5DraftQ2TopBlocks * 128; i += 256) {
    const int slot = i >> 7;
    const int g = chosen[b * kGlm5DraftQ2TopBlocks + slot];
    if (g < 0) continue;
    const int tok = g * 128 + (i & 127);
    if (tok < vocab) {
      const float v = row[tok];
      if (isfinite(v) && (bi < 0 || v > bv || (v == bv && tok < bi))) {
        bv = v;
        bi = tok;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(bv, off, 32);
    const int oi = __shfl_xor(bi, off, 32);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) { s_val[wave] = bv; s_idx[wave] = bi; }
  __syncthreads();
  if (tid == 0) {
    float fv = -INFINITY;
    int fi = -1;
    for (int w = 0; w < 8; ++w) {
      if (s_idx[w] >= 0 && (fi < 0 || s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi))) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    out_ids[b] = fi;
    s_max = fv;
  }
  if (!out_prob) return;
  __syncthreads();
  const float mx = s_max;
  float sum_e = 0.0f;
  if (isfinite(mx)) {
    for (int i = tid; i < kGlm5DraftQ2TopBlocks * 128; i += 256) {
      const int slot = i >> 7;
      const int g = chosen[b * kGlm5DraftQ2TopBlocks + slot];
      if (g < 0) continue;
      const int tok = g * 128 + (i & 127);
      if (tok < vocab) {
        const float v = row[tok];
        if (isfinite(v)) sum_e += expf(v - mx);
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor(sum_e, off, 32);
  if (lane == 0) s_val[wave] = sum_e;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    for (int w = 0; w < 8; ++w) tot += s_val[w];
    out_prob[b] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
  }
}

__global__ void __launch_bounds__(32) Glm5NextDraftQ2TopKBlocksKernel(
    const float* __restrict__ maxima, int n_blocks, int* __restrict__ chosen, int blocks = kGlm5DraftQ2TopBlocks) {
  __shared__ float s_m[2048];
  __shared__ uint8_t s_used[2048];
  const int r = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int nb = (n_blocks < 2048) ? n_blocks : 2048;
  for (int j = lane; j < nb; j += 32) {
    const float v = maxima[static_cast<size_t>(r) * static_cast<size_t>(n_blocks) + static_cast<size_t>(j)];
    s_m[j] = isfinite(v) ? v : -INFINITY;
    s_used[j] = 0u;
  }
  __syncthreads();
  for (int slot = 0; slot < blocks; ++slot) {
    float bv = -INFINITY;
    int bi = -1;
    for (int j = lane; j < nb; j += 32) {
      if (!s_used[j]) {
        const float v = s_m[j];
        if (bi < 0 || v > bv || (v == bv && j < bi)) {
          bv = v;
          bi = j;
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int oi = __shfl_xor(bi, off, 32);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      chosen[r * blocks + slot] = bi;
      if (bi >= 0) s_used[bi] = 1u;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) Glm5NextDraftQ2RescoreK6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ svh, const __half* __restrict__ xh,
    const int* __restrict__ chosen, float* __restrict__ partial, unsigned* __restrict__ done,
    float* __restrict__ logits, int in_dim, int vocab_size) {
  extern __shared__ uint32_t xs[];
  const int slot = static_cast<int>(blockIdx.x);
  const int s = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.z);
  const int blocks = static_cast<int>(gridDim.x);
  const int g = chosen[r * blocks + slot];
  if (g < 0 || g * 128 >= vocab_size) return;

  constexpr int kS = 4;
  const int done_idx = r * blocks + slot;
  float* part_slot = partial + static_cast<size_t>(done_idx) * static_cast<size_t>(kS) * 128u;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const crucible::LaneWindow<6> win(lane);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / kS);
  const int a0 = s * span;
  const uint32_t* xg =
      reinterpret_cast<const uint32_t*>(xh + static_cast<size_t>(r) * static_cast<size_t>(in_dim)) + a0 * 8;
  for (int i = tid; i < span * 8; i += 256) xs[i] = xg[i];
  __syncthreads();

  const int b = g * 8 + wave;
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a0)) * 48u,
                           static_cast<uint32_t>(static_cast<size_t>(span) * 48u * 4u));
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % 48);
  const int o2 = 4 * ((win.d0 + 2) % 48);
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int a = 0; a < span; ++a) {
    const int so = a * 48 * 4;
    const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
    const uint32_t w2 = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4);
    __half2 P[4];
    Glm5NextTileDecodeSched<6>(w0, w1, w2, win.shift, P);
    const uint32_t xa = xs[a * 8 + q];
    const uint32_t xb = xs[a * 8 + 4 + q];
    const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
    const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
    acc0 = crucible::Dot2(P[0], ha, acc0);
    acc0 = crucible::Dot2(P[1], hb, acc0);
    acc1 = crucible::Dot2(P[2], ha, acc1);
    acc1 = crucible::Dot2(P[3], hb, acc1);
  }
  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);
  if (q == 0) {
    const int lcol = wave * 16 + (lane >> 2);
    part_slot[s * 128 + lcol] = acc0;
    part_slot[s * 128 + lcol + 8] = acc1;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const uint32_t last = (__hip_atomic_fetch_add(done + done_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                           static_cast<unsigned>(kS - 1)) ? 1u : 0u;
    xs[0] = last;
    if (last) __hip_atomic_store(done + done_idx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (xs[0] != 0u && wave == 0) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ss = 0; ss < kS; ++ss) {
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] += part_slot[ss * 128 + lane * 4 + i];
    }
    crucible::Wht128(v);
    const int c0 = g * 128 + lane * 4;
    float* dst_row = logits + static_cast<size_t>(r) * static_cast<size_t>(vocab_size) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst_row[i] = v[i] * crucible::kHadNorm * __half2float(svh[c0 + i]);
  }
}



// Native gfx1151 Wave32 WMMA prefill GEMM (RM=2 => 32 rows x 64 cols, PF=4, REGISTER_A=true) for K=2..6.
// Keeps 4 waves/SIMD high occupancy (~59 VGPRs) and overlaps weight prefetch with WMMA via REGISTER_A=true!
// Grid: (out_dim/64, ceil(M/32)), Block: 128 (4 waves). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextExl3PrefillGemmKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, float* __restrict__ partial,
    int in_dim, int out_dim, int M, int K) {
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  const int b0 = static_cast<int>(blockIdx.x) * 4;
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (b0 * 16 >= out_dim || m0 >= M) return;
  crucible::Exl3GemmJob j{};
  j.tiles = tiles;
  j.x = xh;
  j.partial = partial;
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = M;
  j.S = 1;
  j.K = K;
  j.Xrows = M;
  j.front_s = 0;
  const crucible::Exl3GemmItem it{0, 0, m0, b0};
  if (K == 2) crucible::Exl3GemmBody<2, 2, true, false, 4, true, false, true, true>(j, it, ws);
  else if (K == 3) crucible::Exl3GemmBody<3, 2, true, false, 4, true, false, true, true>(j, it, ws);
  else if (K == 4) crucible::Exl3GemmBody<4, 2, true, false, 4, true, false, true, true>(j, it, ws);
  else if (K == 5) crucible::Exl3GemmBody<5, 2, true, false, 4, true, false, true, true>(j, it, ws);
  else if (K == 6) crucible::Exl3GemmBody<6, 2, true, false, 4, true, false, true, true>(j, it, ws);
}

// Native gfx1151 Wave32 WMMA prefill GEMM for wide/half widths K=7, 8, 25, 35 (RM=2, PF=2). SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextExl3PrefillGemmWideKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh, float* __restrict__ partial,
    int in_dim, int out_dim, int M, int K) {
  __shared__ uint32_t ws[crucible::kGemmWeightWords];
  const int b0 = static_cast<int>(blockIdx.x) * 4;
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (b0 * 16 >= out_dim || m0 >= M) return;
  crucible::Exl3GemmJob j{};
  j.tiles = tiles;
  j.x = xh;
  j.partial = partial;
  j.row_ids = nullptr;
  j.I = in_dim;
  j.O = out_dim;
  j.M = M;
  j.S = 1;
  j.K = K;
  j.Xrows = M;
  j.front_s = 0;
  const crucible::Exl3GemmItem it{0, 0, m0, b0};
  if (K == 7) crucible::Exl3GemmBody<7, 2, true, false, 2, false, false, true, false>(j, it, ws);
  else if (K == 8) crucible::Exl3GemmBody<8, 2, true, false, 2, false, false, true, false>(j, it, ws);
  else if (K == 25) crucible::Exl3GemmBody<25, 2, true, false, 2, false, false, true, false>(j, it, ws);
  else if (K == 35) crucible::Exl3GemmBody<35, 2, true, false, 2, false, false, true, false>(j, it, ws);
}

// Direct output WHT128 + svh + optional bias with K-split reduction S: partial[S, R, out_dim] -> dst[R, out_stride].
// Grid: ceil((R * out_dim/128) / 8), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextExl3OutDirectKernel(
    const float* __restrict__ partial, const __half* __restrict__ svh, const float* __restrict__ bias,
    float* __restrict__ dst, int R, int out_dim, int out_stride, int S = 1) {
  const int blocks_per_row = out_dim >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= R * blocks_per_row) return;
  const int r = w / blocks_per_row;
  const int blk = w - r * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  crucible::LinJob j{};
  j.svh = svh;
  j.partial = const_cast<float*>(partial);
  j.dst = dst;
  j.O = out_dim;
  j.S = S;
  j.R = R;
  j.ldd = out_stride;
  float v[4];
  crucible::LinOutBlock(j, r, blk, v);
  const int c0 = blk * 128 + lane * 4;
  float* d = dst + static_cast<size_t>(r) * static_cast<size_t>(out_stride) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = bias ? (v[i] + bias[c0 + i]) : v[i];
}

// ---------------------------------------------------------------------------
// 3. Fused device-routed MoE EXL3 kernels (ZERO D2H router sync, SCRATCH=0)
// ---------------------------------------------------------------------------

// Stage 1a: Reads routed expert e = topk_ids[t * top_k + k] on device and transforms x[t] ONCE into both
// xh_gate[tk, H] (using experts[e].gate.suh) and xh_up[tk, H] (using experts[e].up.suh).
// Grid: (ceil((T * top_k * H/128) / 8)), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextMoeExl3InKernel(
    const float* __restrict__ x_txh, const Glm5NextDeviceExpert* __restrict__ experts,
    const int* __restrict__ topk_ids_txk, int T, int top_k, int H,
    __half* __restrict__ out_xh_gate, __half* __restrict__ out_xh_up) {
  const int blocks_per_row = H >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int total_w = T * top_k * blocks_per_row;
  if (w >= total_w) return;
  const int tk = w / blocks_per_row;
  const int blk = w - tk * blocks_per_row;
  const int t = tk / top_k;
  const int e = topk_ids_txk[tk];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;

  const float* src = x_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
  __half sg[4], su[4];
  crucible::LinScaleLane(experts[e].gate.suh, c0, sg);
  crucible::LinScaleLane(experts[e].up.suh, c0, su);
  float vg[4], vu[4];
  crucible::LinInLane(src, sg, vg);
  crucible::LinInLane(src, su, vu);

  const size_t dst_off = static_cast<size_t>(tk) * static_cast<size_t>(H) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out_xh_gate[dst_off + i] = __float2half(vg[i] * crucible::kHadNorm);
    out_xh_up[dst_off + i] = __float2half(vu[i] * crucible::kHadNorm);
  }
}

// Stage 1b/2a (half-integer K=25/35): device-routed EXL3 GEMV with zero-barrier coalesced 16-tile b64 streaming!
// Grid: (out_dim/128, T * top_k * S, is_down ? 1 : 2), Block: 256, Dynamic LDS: (in_dim/(16*S))*32 B. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeExl3HalfGemvKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ partial_a, float* __restrict__ partial_b,
    int in_dim, int out_dim, int is_down, int S = 1) {
  extern __shared__ uint32_t xs[];
  alignas(16) __shared__ uint32_t s_wt[8 * 16 * 28];  // 14 KiB coalesced weight tile buffer (zero group barriers!)
  const int g = static_cast<int>(blockIdx.x);
  const int tk = static_cast<int>(blockIdx.y) / S;
  const int s = static_cast<int>(blockIdx.y) - tk * S;
  const int z = static_cast<int>(blockIdx.z);
  if (g * 128 >= out_dim || s >= S) return;
  const int e = __builtin_amdgcn_readfirstlane(topk_ids_txk[tk]);
  const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk != 25 && lk != 35) return;

  crucible::LinJob job{};
  job.tiles = Glm5NextUniformPtr(lin.tiles);
  job.xh = const_cast<__half*>((z == 0 ? xh_a : xh_b) + static_cast<size_t>(tk) * static_cast<size_t>(in_dim));
  job.partial = (z == 0 ? partial_a : partial_b) +
                static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(out_dim);
  job.I = in_dim;
  job.O = out_dim;
  job.K = lk;
  job.S = S;
  job.R = 1;
  const crucible::GemvItem item{0, s, g * 8, 8};
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  if (lk == 25) Glm5NextExl3HalfGemvBody<25, 1>(job, item, xs, s_wt + wave * (16 * 20));
  else Glm5NextExl3HalfGemvBody<35, 1>(job, item, xs, s_wt + wave * (16 * 28));
}

// Stage 1b/2a (integer K=min_k..8): device-routed EXL3 GEMV with K-splitting S for gate+up (z=0/1) or down. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeExl3IntGemvKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ partial_a, float* __restrict__ partial_b,
    int in_dim, int out_dim, int is_down, int S = 1, int min_k = 2) {
  extern __shared__ uint32_t xs[];
  const int g = static_cast<int>(blockIdx.x);
  const int tk = static_cast<int>(blockIdx.y) / S;
  const int s = static_cast<int>(blockIdx.y) - tk * S;
  const int z = static_cast<int>(blockIdx.z);
  if (g * 128 >= out_dim || s >= S) return;
  const int e = __builtin_amdgcn_readfirstlane(topk_ids_txk[tk]);
  const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk < min_k || lk > 8) return;

  crucible::LinJob job{};
  job.tiles = Glm5NextUniformPtr(lin.tiles);
  job.xh = const_cast<__half*>((z == 0 ? xh_a : xh_b) + static_cast<size_t>(tk) * static_cast<size_t>(in_dim));
  job.partial = (z == 0 ? partial_a : partial_b) +
                static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(out_dim);
  job.I = in_dim;
  job.O = out_dim;
  job.K = lk;
  job.S = S;
  job.R = 1;
  job.cache_policy = 4;
  const crucible::GemvItem item{0, s, g * 8, 8};
  const int span = (in_dim >> 4) / S;
  if ((span & 7) == 0) {
    crucible::DispatchLinGemv<1, 0, crucible::kMaxWideDecodeK, false, true>(lk, job, item, xs, false);
  } else {
    crucible::DispatchLinBaseline<1, 0, crucible::kMaxWideDecodeK>(lk, job, item, xs);
  }
}

// ---------------------------------------------------------------------------
// 3a. Device-side deduplicated small-batch MoE EXL3 GEMV (T in 2..16: MTP1/MTP3/CONC_2/CONC_4/CONC_4+MTP3!)
//     Zero host sync! Reads each unique active expert's EXL3 weights ONCE across all tokens in the batch.
// ---------------------------------------------------------------------------

// Parallel 256-thread LDS bitset expert deduplicator for small-batch MoE (n_tk <= 128, E <= kMoeMaxExperts = 512).
// Eliminates 1-lane O(n_tk * n_uniq) serial stall across 42 MoE layers with 0 host syncs. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeDedupSmallBatchKernel(
    const int* __restrict__ topk_ids, int n_tk,
    Glm5NextMoeDedupBucket* __restrict__ out_buckets, int* __restrict__ out_count) {
  constexpr int kWords = (kMoeMaxExperts + 31) / 32;  // 16 uint32 words cover up to 512 experts
  __shared__ uint32_t s_present[kWords];
  __shared__ int s_word_base[kWords];
  __shared__ int s_slot[kMoeMaxExperts];
  __shared__ int s_cnt[kGlm5NextMoeDedupMaxBuckets];
  __shared__ int s_total;

  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  for (int w = tid; w < kWords; w += bdim) s_present[w] = 0u;
  __syncthreads();

  for (int i = tid; i < n_tk; i += bdim) {
    const int e = topk_ids[i];
    if (e >= 0 && e < kMoeMaxExperts) {
      atomicOr(&s_present[e >> 5], 1u << (e & 31));
    }
  }
  __syncthreads();

  // Wave-0 exclusive prefix sum across all kWords = 16 bitset words (uniform Wave32 execution).
  if (tid < 32) {
    const uint32_t mask = (tid < kWords) ? s_present[tid] : 0u;
    const int pc = __popc(mask);
    int incl = pc;
#pragma unroll
    for (int off = 1; off < kWords; off <<= 1) {
      const int up = __shfl_up(incl, off, 32);
      if (tid >= off) incl += up;
    }
    if (tid < kWords) {
      s_word_base[tid] = incl - pc;
      if (tid == kWords - 1) s_total = incl;
    }
  }
  __syncthreads();

  for (int e = tid; e < kMoeMaxExperts; e += bdim) {
    const uint32_t w = s_present[e >> 5];
    const uint32_t bit = 1u << (e & 31);
    if (w & bit) {
      const int u = s_word_base[e >> 5] + __popc(w & (bit - 1u));
      s_slot[e] = u;
      if (u < kGlm5NextMoeDedupMaxBuckets) {
        out_buckets[u].e = e;
        s_cnt[u] = 0;
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < n_tk; i += bdim) {
    const int e = topk_ids[i];
    if (e >= 0 && e < kMoeMaxExperts) {
      const int u = s_slot[e];
      if (u < kGlm5NextMoeDedupMaxBuckets) {
        const int c = atomicAdd(&s_cnt[u], 1);
        if (c < kGlm5NextMoeDedupMaxTokens) {
          out_buckets[u].tk_idx[c] = i;
        }
      }
    }
  }
  __syncthreads();

  const int n_uniq = (s_total < kGlm5NextMoeDedupMaxBuckets) ? s_total : kGlm5NextMoeDedupMaxBuckets;
  for (int u = tid; u < n_uniq; u += bdim) {
    const int c = s_cnt[u];
    out_buckets[u].cnt = (c < kGlm5NextMoeDedupMaxTokens) ? c : kGlm5NextMoeDedupMaxTokens;
  }
  if (tid == 0) *out_count = n_uniq;
}

// Device helper: reads one EXL3 matrix (half-integer K=25/35 or integer K=2..8) ONCE for R scattered tk rows
// with K-splitting S, preserving 100% bit-identical FP32 tile/Dot2/warp-reduce order vs R=1 with the same S!
template <int K, int R, bool Scheduled = false>
__device__ __forceinline__ void Glm5NextMoeDedupExl3Body(
    const uint32_t* tiles, const __half* xh_base, float* partial_base,
    int in_dim, int out_dim, int g, int s, int S, const int (&tk_rows)[R], int n_valid, uint32_t* xs,
    uint32_t* s_wt_wave = nullptr, uint32_t* s_xs_stream = nullptr) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  constexpr int T = crucible::IsHalfK(K) ? crucible::TileDwords(K) : (8 * K);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int span = __builtin_amdgcn_readfirstlane(A / S);
  const int a0 = s * span;
  const int span_words = span * 8;
  const int full_words = A * 8;

  const uint32_t* xg = reinterpret_cast<const uint32_t*>(xh_base);
  const bool use_stream_b64 = (crucible::IsHalfK(K) && s_wt_wave != nullptr && s_xs_stream != nullptr && (span & 15) == 0);
  if (!use_stream_b64) {
    for (int i = static_cast<int>(threadIdx.x); i < R * span_words; i += static_cast<int>(blockDim.x)) {
      const int r = i / span_words;
      const int o = i - r * span_words;
      const int tk = tk_rows[r];
      xs[i] = xg[static_cast<size_t>(tk) * static_cast<size_t>(full_words) + static_cast<size_t>(a0 * 8 + o)];
    }
    __syncthreads();
  }

  const int b = g * 8 + wave;
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(ut + (static_cast<size_t>(b) * static_cast<size_t>(A) + static_cast<size_t>(a0)) * static_cast<size_t>(T),
                           static_cast<uint32_t>(static_cast<size_t>(span) * static_cast<size_t>(T) * 4u));
  const int o0 = 4 * win.d0;
  const int o1 = 4 * ((win.d0 + 1) % T);
  const int o2 = 4 * ((win.d0 + 2) % T);

  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

  auto do_dots = [&](int a, const __half2 (&P)[4]) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t* xr = xs + (r * span + a) * 8;
      const uint32_t xa = xr[q];
      const uint32_t xb = xr[4 + q];
      const __half2 ha = *reinterpret_cast<const __half2*>(&xa);
      const __half2 hb = *reinterpret_cast<const __half2*>(&xb);
      acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
      acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
      acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
      acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
    }
  };

  constexpr bool kNeedW2 = (K != 25 && K >= 5);
  if constexpr (crucible::IsHalfK(K)) {
    if (use_stream_b64) {
      constexpr int kChunk = 16;
      constexpr int kVecs = (kChunk * T) / 64;
      constexpr int kChunkBytes = kChunk * T * 4;
      constexpr int kSlotWords = R * 128;
      using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
      B64u2 buf[kVecs];
      uint2* dst2 = reinterpret_cast<uint2*>(s_wt_wave);
      auto load_xs = [&](int c_idx, int slot) {
        uint32_t* dst_x = s_xs_stream + slot * kSlotWords;
        const int x_base = (a0 + (c_idx << 4)) * 8;
        for (int i = static_cast<int>(threadIdx.x); i < kSlotWords; i += 256) {
          const int r = i >> 7;
          const int o = i & 127;
          const int f = o >> 3;
          const int hi = (o >> 2) & 1;
          const int qq = o & 3;
          const int tk = tk_rows[r];
          dst_x[(r << 7) + (f << 3) + (qq << 1) + hi] =
              xg[static_cast<size_t>(tk) * static_cast<size_t>(full_words) + static_cast<size_t>(x_base + o)];
        }
      };
      auto load_chunk = [&](int c_idx) {
        const int so = c_idx * kChunkBytes;
#pragma unroll
        for (int v = 0; v < kVecs; ++v) {
          buf[v] = __builtin_amdgcn_raw_buffer_load_b64(rs, (v * 32 + lane) * 8, so, 4);
        }
      };
      auto store_chunk = [&]() {
#pragma unroll
        for (int v = 0; v < kVecs; ++v) {
          dst2[v * 32 + lane] = make_uint2(buf[v][0], buf[v][1]);
        }
      };
      const int d0 = win.d0;
      const int d1 = (win.d0 + 1) % T;
      const int d2 = (win.d0 + 2) % T;
      const int n_chunks = span >> 4;
      load_xs(0, 0);
      load_chunk(0);
      for (int c = 0; c < n_chunks; ++c) {
        const int cur = c & 1;
        store_chunk();
        crucible::GemmGroupSync();
        if (c + 1 < n_chunks) {
          load_chunk(c + 1);
          load_xs(c + 1, cur ^ 1);
        }
        const uint32_t* xs_cur = s_xs_stream + cur * kSlotWords;
#pragma unroll
        for (int f = 0; f < kChunk; ++f) {
          const uint32_t* t_ptr = s_wt_wave + f * T;
          const uint32_t w0 = t_ptr[d0];
          const uint32_t w1 = t_ptr[d1];
          const uint32_t w2 = kNeedW2 ? t_ptr[d2] : 0u;
          __half2 P[4];
          if constexpr (Scheduled) Glm5NextTileDecodeSched<K>(w0, w1, w2, win.shift, P);
          else crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const uint2 xp = *reinterpret_cast<const uint2*>(xs_cur + (r * 16 + f) * 8 + (q << 1));
            const __half2 ha = *reinterpret_cast<const __half2*>(&xp.x);
            const __half2 hb = *reinterpret_cast<const __half2*>(&xp.y);
            acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
            acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
            acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
            acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
          }
        }
        crucible::GemmWaveSync();
      }
      goto done_dots;
    }
  }
  if ((span & 7) == 0) {
    constexpr int PF = 8;
    constexpr int CACHE = 4;
    uint32_t ring[PF][kNeedW2 ? 3 : 2];
#pragma unroll
    for (int f = 0; f < PF; ++f) {
      const int so = f * T * 4;
      ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, CACHE);
      ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, CACHE);
      if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, CACHE);
      __builtin_amdgcn_sched_barrier(0);
    }
    for (int base = 0; base < span; base += PF) {
#pragma unroll
      for (int f = 0; f < PF; ++f) {
        __half2 P[4];
        uint32_t w2 = 0u;
        if constexpr (kNeedW2) w2 = ring[f][2];
        crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(ring[f][0], ring[f][1], w2, win.shift, P);
        const int so_next = (base + f + PF) * T * 4;
        ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, CACHE);
        ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, CACHE);
        if constexpr (kNeedW2) ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, CACHE);
        __builtin_amdgcn_sched_barrier(0);
        do_dots(base + f, P);
      }
    }
  } else {
    for (int a = 0; a < span; ++a) {
      const int so = a * T * 4;
      const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
      const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
      const uint32_t w2 = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 4) : 0u;
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
      do_dots(a, P);
    }
  }

done_dots:

#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float v = acc[r][c];
      v = v + __shfl_xor(v, 1);
      v = v + __shfl_xor(v, 2);
      acc[r][c] = v;
    }
  }
  if (q == 0) {
    const int col = 16 * b + (lane >> 2);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (r < n_valid) {
        float* out = partial_base +
                     (static_cast<size_t>(tk_rows[r]) * static_cast<size_t>(S) + static_cast<size_t>(s)) *
                         static_cast<size_t>(out_dim);
        out[col] = acc[r][0];
        out[col + 8] = acc[r][1];
      }
    }
  }
  __syncthreads();
}

// Deduplicated half-integer MoE EXL3 GEMV (K=25, K=35) with coalesced b64 + double-buffered streaming xs:
// MAX_R = 4 uses 14 KiB for K25Only and 18 KiB for mixed widths.
// MAX_R = 8 uses 18 KiB for K25Only and 22 KiB for mixed widths.
// Grid: (out_dim/128, max_buckets * S, is_down ? 1 : 2), Block: 256. SCRATCH=0.
template <int MAX_R = 8, bool K25Only = false>
__global__ void __launch_bounds__(256) Glm5NextMoeDedupHalfGemvKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeDedupBucket* __restrict__ buckets,
    const int* __restrict__ d_n_uniq, const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ partial_a, float* __restrict__ partial_b, int in_dim, int out_dim, int is_down, int S = 1) {
  static_assert(MAX_R == 4 || MAX_R == 8);
  extern __shared__ uint32_t xs[];
  // Homogeneous 2.5-bit layers need only 10 KiB for weights. Keep both activation slots.
  alignas(16) __shared__ uint32_t s_wt[8 * 16 * (K25Only ? 20 : 28)];
  alignas(16) __shared__ uint32_t s_xs[2 * MAX_R * 128];
  const int n_og = out_dim >> 7;
  const int raw_x = static_cast<int>(blockIdx.x);
  const int z = is_down ? 0 : (static_cast<int>(blockIdx.z) | (raw_x >= n_og ? 1 : 0));
  const int g = (raw_x >= n_og) ? (raw_x - n_og) : raw_x;
  const int u = static_cast<int>(blockIdx.y) / S;
  const int s = static_cast<int>(blockIdx.y) - u * S;
  if (g >= n_og || u >= *d_n_uniq || s >= S) return;
  const int e = __builtin_amdgcn_readfirstlane(buckets[u].e);
  const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk != 25 && (K25Only || lk != 35)) return;

  const __half* xh_base = (z == 0) ? xh_a : xh_b;
  float* part_base = (z == 0) ? partial_a : partial_b;
  const int cnt = __builtin_amdgcn_readfirstlane(buckets[u].cnt);
  const int* tks = buckets[u].tk_idx;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  uint32_t* wt_w = s_wt + wave * ((lk == 25) ? (16 * 20) : (16 * 28));
  const int span = __builtin_amdgcn_readfirstlane((in_dim >> 4) / S);
  const bool can_stream = ((span & 15) == 0);
  const int step_r = (can_stream && MAX_R == 8) ? 8 : 4;
  uint32_t* xs_st = can_stream ? s_xs : nullptr;

  for (int r0 = 0; r0 < cnt; r0 += step_r) {
    const int rem = cnt - r0;
    if (rem == 1) {
      const int rows1[1] = {__builtin_amdgcn_readfirstlane(tks[r0])};
      if (K25Only || lk == 25) Glm5NextMoeDedupExl3Body<25, 1, K25Only>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs, wt_w, xs_st);
      else Glm5NextMoeDedupExl3Body<35, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs, wt_w, xs_st);
    } else if (rem == 2) {
      const int rows2[2] = {__builtin_amdgcn_readfirstlane(tks[r0]), __builtin_amdgcn_readfirstlane(tks[r0 + 1])};
      if (K25Only || lk == 25) Glm5NextMoeDedupExl3Body<25, 2, K25Only>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs, wt_w, xs_st);
      else Glm5NextMoeDedupExl3Body<35, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs, wt_w, xs_st);
    } else if (rem <= 4 || step_r == 4) {
      const int nv = (rem < 4) ? rem : 4;
      const int r_a = __builtin_amdgcn_readfirstlane(tks[r0]);
      const int rows4[4] = {
          r_a,
          __builtin_amdgcn_readfirstlane(tks[r0 + 1]),
          __builtin_amdgcn_readfirstlane(tks[r0 + 2]),
          (nv > 3) ? __builtin_amdgcn_readfirstlane(tks[r0 + 3]) : r_a,
      };
      if (K25Only || lk == 25) Glm5NextMoeDedupExl3Body<25, 4, K25Only>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs, wt_w, xs_st);
      else Glm5NextMoeDedupExl3Body<35, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs, wt_w, xs_st);
    } else if constexpr (MAX_R == 8) {
      const int nv = (rem < 8) ? rem : 8;
      const int r_a = __builtin_amdgcn_readfirstlane(tks[r0]);
      const int rows8[8] = {
          r_a,
          __builtin_amdgcn_readfirstlane(tks[r0 + 1]),
          __builtin_amdgcn_readfirstlane(tks[r0 + 2]),
          __builtin_amdgcn_readfirstlane(tks[r0 + 3]),
          __builtin_amdgcn_readfirstlane(tks[r0 + 4]),
          (nv > 5) ? __builtin_amdgcn_readfirstlane(tks[r0 + 5]) : r_a,
          (nv > 6) ? __builtin_amdgcn_readfirstlane(tks[r0 + 6]) : r_a,
          (nv > 7) ? __builtin_amdgcn_readfirstlane(tks[r0 + 7]) : r_a,
      };
      if (K25Only || lk == 25) Glm5NextMoeDedupExl3Body<25, 8, K25Only>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows8, nv, xs, wt_w, xs_st);
      else Glm5NextMoeDedupExl3Body<35, 8>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows8, nv, xs, wt_w, xs_st);
    }
  }
}

// Persistent zero-barrier K=25 MoE AR GEMV (T=1, S=1, no dedup pass; off under CRUCIBLE_EXACT=1).
// Eliminates workgroup barriers, uses scheduled K=25 decode, and staggers chunks on gate/up (20 KiB stride)
// by (wave, grp, z, expert) so AR and dedup MTP-3 produce bit-identical FP32 sums. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeK25ArFastKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ ids, int tk,
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ part_a, float* __restrict__ part_b, int in_dim, int out_dim, int is_down, bool one_pass = false) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = 20;
  constexpr int kChunk = 16;
  constexpr int kChunkDwords = kChunk * kT;
  constexpr int kChunkBytes = kChunkDwords * 4;
  constexpr int kXChunkDwords = kChunk * 8;
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];   // 10,240 B
  alignas(16) __shared__ uint32_t s_xs[8 * kXChunkDwords];  // 4,096 B

  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int total_tasks = tk * n_mat * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 4;
  const crucible::LaneWindow<25> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;

  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  B64u2* wt_dst = reinterpret_cast<B64u2*>(wt_wave);
  uint32_t* xs_wave = s_xs + wave * kXChunkDwords;

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int mat_grp = n_mat * n_groups;
    const int row = task / mat_grp;
    const int rem_t = task - row * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;

    const int e = __builtin_amdgcn_readfirstlane(ids[row]);
    const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
    if (__builtin_amdgcn_readfirstlane(lin.k) != 25) continue;

    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr((z == 0) ? xh_a : xh_b));
    const uint32_t* xp0 = xh_u32 + static_cast<size_t>(row) * static_cast<size_t>(A) * 8u;
    float* part_base = (z == 0) ? part_a : part_b;
    const int b = grp * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        Glm5NextUniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    // Stagger by physical (wave, grp, z, e) so AR and dedup MTP-3 share exact FP32 accumulation order.
    const int phase = wave * kGroupedWaveStride + GroupedChannelPhase(grp, z, e);
    const ChannelStagger c_at{n_chunks, is_down ? 0 : phase % n_chunks};

    B64u2 wbuf[5];
    uint32_t xb0, xb1, xb2, xb3;
    auto load_c = [&](int ci) {
      const int cc = c_at(ci);
      const int so = cc * kChunkBytes;
#pragma unroll
      for (int p = 0; p < 5; ++p) {
        const int off = (p * 32 + lane) * 8;
        wbuf[p] = one_pass ? __builtin_amdgcn_raw_buffer_load_b64(rs, off, so, 6)
                           : __builtin_amdgcn_raw_buffer_load_b64(rs, off, so, 0);
      }
      const uint32_t* p0 = xp0 + cc * kXChunkDwords;
      xb0 = p0[lane]; xb1 = p0[32 + lane]; xb2 = p0[64 + lane]; xb3 = p0[96 + lane];
    };
    float a0 = 0.0f, a1 = 0.0f;
    load_c(0);
    for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
      for (int p = 0; p < 5; ++p) wt_dst[p * 32 + lane] = wbuf[p];
      xs_wave[lane] = xb0; xs_wave[32 + lane] = xb1; xs_wave[64 + lane] = xb2; xs_wave[96 + lane] = xb3;
      crucible::GemmWaveSync();
      if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        Glm5NextTileDecodeSched<25>(tp[d0], tp[d1], tp[d2], win.shift, P);
        const uint32_t* xr = xs_wave + f * 8;
        const uint32_t xa = xr[q], xb = xr[4 + q];
        a0 = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0);
        a0 = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), a0);
        a1 = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1);
        a1 = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), a1);
      }
      crucible::GemmWaveSync();
    }
    a0 += __shfl_xor(a0, 1); a0 += __shfl_xor(a0, 2);
    a1 += __shfl_xor(a1, 1); a1 += __shfl_xor(a1, 2);
    if (q == 0) {
      const int col = 16 * b + (lane >> 2);
      float* dst = part_base + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
      dst[col] = a0;
      dst[col + 8] = a1;
    }
  }
#endif
}

// Persistent zero-barrier K=25 dedup MoE GEMV (T in 2..16, S=1, 26,624 B LDS; 1 WG/CU at 208 VGPRs on gfx1151; off under CRUCIBLE_EXACT=1).
// Eliminates workgroup barrier stalls (340M -> 0 cycles) and breaks 20 KiB gate/up stride camping (183 -> 223 GB/s).
// Specializes cnt==1 (70-75% of buckets) and handles up to 4 rows/pass (looping for cnt>4, <2.2% of buckets). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeK25DedupFastKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeDedupBucket* __restrict__ buckets,
    const int* __restrict__ bucket_count, const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ part_a, float* __restrict__ part_b, int in_dim, int out_dim, int is_down) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = 20;
  constexpr int kChunk = 16;
  constexpr int kChunkDwords = kChunk * kT;
  constexpr int kChunkBytes = kChunkDwords * 4;
  constexpr int kXChunkDwords = kChunk * 8;
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];       // 10,240 B
  alignas(16) __shared__ uint32_t s_xs[8 * 4 * kXChunkDwords];  // 16,384 B (26,624 B LDS; 1 WG/CU at 208 VGPRs on gfx1151)

  const int u = __builtin_amdgcn_readfirstlane(*bucket_count);
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int total_tasks = u * n_mat * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 4;
  const crucible::LaneWindow<25> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;

  using B64u2 = uint32_t __attribute__((ext_vector_type(2)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  B64u2* wt_dst = reinterpret_cast<B64u2*>(wt_wave);
  uint32_t* xs_wave = s_xs + wave * (4 * kXChunkDwords);

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int mat_grp = n_mat * n_groups;
    const int bi = task / mat_grp;
    const int rem_t = task - bi * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;

    const int e = __builtin_amdgcn_readfirstlane(buckets[bi].e);
    const int cnt = __builtin_amdgcn_readfirstlane(buckets[bi].cnt);
    const int* tks = buckets[bi].tk_idx;
    const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
    if (__builtin_amdgcn_readfirstlane(lin.k) != 25) continue;

    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr((z == 0) ? xh_a : xh_b));
    float* part_base = (z == 0) ? part_a : part_b;
    const int b = grp * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        Glm5NextUniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    const int phase = wave * kGroupedWaveStride + GroupedChannelPhase(grp, z, e);
    const ChannelStagger c_at{n_chunks, is_down ? 0 : phase % n_chunks};

    for (int r0 = 0; r0 < cnt; r0 += 4) {
      const int rem = cnt - r0;
      const int rc = (rem < 4) ? rem : 4;
      const int row0 = __builtin_amdgcn_readfirstlane(tks[r0]);
      const int row1 = (rc > 1) ? __builtin_amdgcn_readfirstlane(tks[r0 + 1]) : row0;
      const int row2 = (rc > 2) ? __builtin_amdgcn_readfirstlane(tks[r0 + 2]) : row0;
      const int row3 = (rc > 3) ? __builtin_amdgcn_readfirstlane(tks[r0 + 3]) : row0;

      const uint32_t* xp0 = xh_u32 + static_cast<size_t>(row0) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp1 = xh_u32 + static_cast<size_t>(row1) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp2 = xh_u32 + static_cast<size_t>(row2) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp3 = xh_u32 + static_cast<size_t>(row3) * static_cast<size_t>(A) * 8u;

      if (rc == 1) {
        B64u2 wbuf[5];
        uint32_t xb0, xb1, xb2, xb3;
        auto load_c = [&](int ci) {
          const int cc = c_at(ci);
          const int so = cc * kChunkBytes;
#pragma unroll
          for (int p = 0; p < 5; ++p) wbuf[p] = __builtin_amdgcn_raw_buffer_load_b64(rs, (p * 32 + lane) * 8, so, 4);
          const uint32_t* p0 = xp0 + cc * kXChunkDwords;
          xb0 = p0[lane]; xb1 = p0[32 + lane]; xb2 = p0[64 + lane]; xb3 = p0[96 + lane];
        };
        float a0 = 0.0f, a1 = 0.0f;
        load_c(0);
        for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
          for (int p = 0; p < 5; ++p) wt_dst[p * 32 + lane] = wbuf[p];
          xs_wave[lane] = xb0; xs_wave[32 + lane] = xb1; xs_wave[64 + lane] = xb2; xs_wave[96 + lane] = xb3;
          crucible::GemmWaveSync();
          if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
          for (int f = 0; f < kChunk; ++f) {
            const uint32_t* tp = wt_wave + f * kT;
            __half2 P[4];
            Glm5NextTileDecodeSched<25>(tp[d0], tp[d1], tp[d2], win.shift, P);
            const uint32_t* xr = xs_wave + f * 8;
            const uint32_t xa = xr[q], xb = xr[4 + q];
            a0 = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0);
            a0 = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb), a0);
            a1 = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1);
            a1 = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb), a1);
          }
          crucible::GemmWaveSync();
        }
        a0 += __shfl_xor(a0, 1); a0 += __shfl_xor(a0, 2);
        a1 += __shfl_xor(a1, 1); a1 += __shfl_xor(a1, 2);
        if (q == 0) {
          const int col = 16 * b + (lane >> 2);
          float* dst = part_base + static_cast<size_t>(row0) * static_cast<size_t>(out_dim);
          dst[col] = a0;
          dst[col + 8] = a1;
        }
      } else {
        B64u2 wbuf[5];
        uint32_t xb[4][4];
        auto load_c = [&](int ci) {
          const int cc = c_at(ci);
          const int so = cc * kChunkBytes;
#pragma unroll
          for (int p = 0; p < 5; ++p) wbuf[p] = __builtin_amdgcn_raw_buffer_load_b64(rs, (p * 32 + lane) * 8, so, 4);
          const int xo = cc * kXChunkDwords;
          const uint32_t* p0 = xp0 + xo;
          xb[0][0] = p0[lane]; xb[0][1] = p0[32 + lane]; xb[0][2] = p0[64 + lane]; xb[0][3] = p0[96 + lane];
          const uint32_t* p1 = xp1 + xo;
          xb[1][0] = p1[lane]; xb[1][1] = p1[32 + lane]; xb[1][2] = p1[64 + lane]; xb[1][3] = p1[96 + lane];
          if (rc > 2) {
            const uint32_t* p2 = xp2 + xo;
            xb[2][0] = p2[lane]; xb[2][1] = p2[32 + lane]; xb[2][2] = p2[64 + lane]; xb[2][3] = p2[96 + lane];
          }
          if (rc > 3) {
            const uint32_t* p3 = xp3 + xo;
            xb[3][0] = p3[lane]; xb[3][1] = p3[32 + lane]; xb[3][2] = p3[64 + lane]; xb[3][3] = p3[96 + lane];
          }
        };
        float acc[4][2] = {};
        load_c(0);
        for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
          for (int p = 0; p < 5; ++p) wt_dst[p * 32 + lane] = wbuf[p];
          auto stx = [&](int r) {
            uint32_t* xd = xs_wave + r * kXChunkDwords;
            xd[lane] = xb[r][0]; xd[32 + lane] = xb[r][1]; xd[64 + lane] = xb[r][2]; xd[96 + lane] = xb[r][3];
          };
          stx(0); stx(1);
          if (rc > 2) stx(2);
          if (rc > 3) stx(3);
          crucible::GemmWaveSync();
          if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
          for (int f = 0; f < kChunk; ++f) {
            const uint32_t* tp = wt_wave + f * kT;
            __half2 P[4];
            Glm5NextTileDecodeSched<25>(tp[d0], tp[d1], tp[d2], win.shift, P);
            auto dot_r = [&](int r) {
              const uint32_t* xr = xs_wave + r * kXChunkDwords + f * 8;
              const uint32_t xa = xr[q], xb_v = xr[4 + q];
              acc[r][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[r][0]);
              acc[r][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb_v), acc[r][0]);
              acc[r][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[r][1]);
              acc[r][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb_v), acc[r][1]);
            };
            dot_r(0); dot_r(1);
            if (rc > 2) dot_r(2);
            if (rc > 3) dot_r(3);
          }
          crucible::GemmWaveSync();
        }
        const int col = 16 * b + (lane >> 2);
        auto flush_r = [&](int r, int row) {
          float v0 = acc[r][0], v1 = acc[r][1];
          v0 += __shfl_xor(v0, 1); v0 += __shfl_xor(v0, 2);
          v1 += __shfl_xor(v1, 1); v1 += __shfl_xor(v1, 2);
          if (q == 0) {
            float* dst = part_base + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
            dst[col] = v0;
            dst[col + 8] = v1;
          }
        };
        flush_r(0, row0); flush_r(1, row1);
        if (rc > 2) flush_r(2, row2);
        if (rc > 3) flush_r(3, row3);
      }
    }
  }
#endif
}

// Persistent zero-barrier integer K=2/3/4 MoE AR GEMV (T=1, S=1, no dedup pass; off under CRUCIBLE_EXACT=1).
// Eliminates workgroup barrier stalls, uses coalesced b128 streaming loads (K b128/chunk for 16 tiles) +
// scheduled zero-w2 decode, and staggers chunks on both gate/up (16/24/32 KiB stride) and down (8/12/16 KiB stride)
// by physical (wave, grp, z, expert) so AR and dedup MTP-3 produce bit-identical FP32 sums. SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(256) Glm5NextMoeIntArFastKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ ids, int tk,
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ part_a, float* __restrict__ part_b, int in_dim, int out_dim, int is_down, bool one_pass = false) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K >= 2 && K <= 4);
  constexpr int kT = 8 * K;
  constexpr int kChunk = 16;
  constexpr int kChunkDwords = kChunk * kT;         // 128 * K dwords
  constexpr int kChunkBytes = kChunkDwords * 4;     // 512 * K bytes
  constexpr int kVecs = K;                          // K * 32 * 4 = 128 * K dwords via b128
  constexpr int kXChunkDwords = kChunk * 8;         // 128 dwords = 32 * uint4
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];   // 8 / 12 / 16 KiB
  alignas(16) __shared__ uint32_t s_xs[8 * kXChunkDwords];  // 4 KiB

  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int total_tasks = tk * n_mat * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 4;
  if (n_chunks <= 0 || (A & 15) != 0) return;
  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT;

  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  B128u4* wt_dst = reinterpret_cast<B128u4*>(wt_wave);
  uint32_t* xs_wave = s_xs + wave * kXChunkDwords;
  B128u4* xs_dst = reinterpret_cast<B128u4*>(xs_wave);

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int mat_grp = n_mat * n_groups;
    const int row = task / mat_grp;
    const int rem_t = task - row * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;

    const int e = __builtin_amdgcn_readfirstlane(ids[row]);
    const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
    if (__builtin_amdgcn_readfirstlane(lin.k) != K) continue;

    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr((z == 0) ? xh_a : xh_b));
    const uint32_t* xp0 = xh_u32 + static_cast<size_t>(row) * static_cast<size_t>(A) * 8u;
    float* part_base = (z == 0) ? part_a : part_b;
    const int b = grp * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        Glm5NextUniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    // Stagger by physical (wave, grp, z, e) so AR and dedup MTP-3 share exact FP32 accumulation order.
    const int phase = wave * kGroupedWaveStride + GroupedChannelPhase(grp, z, e);
    const ChannelStagger c_at{n_chunks, __builtin_amdgcn_readfirstlane(phase % n_chunks)};

    B128u4 wbuf[kVecs];
    B128u4 xb;
    auto load_c = [&](int ci) {
      const int cc = c_at(ci);
      const int so = cc * kChunkBytes;
#pragma unroll
      for (int p = 0; p < kVecs; ++p) {
        const int off = (p * 32 + lane) * 16;
        wbuf[p] = one_pass ? crucible::LoadB128<6>(rs, off, so) : crucible::LoadB128<0>(rs, off, so);
      }
      xb = reinterpret_cast<const B128u4*>(xp0 + cc * kXChunkDwords)[lane];
    };
    float a0 = 0.0f, a1 = 0.0f;
    load_c(0);
    for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
      for (int p = 0; p < kVecs; ++p) wt_dst[p * 32 + lane] = wbuf[p];
      xs_dst[lane] = xb;
      crucible::GemmWaveSync();
      if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
      for (int f = 0; f < kChunk; ++f) {
        const uint32_t* tp = wt_wave + f * kT;
        __half2 P[4];
        Glm5NextTileDecodeSched<K>(tp[d0], tp[d1], 0u, win.shift, P);
        const uint32_t* xr = xs_wave + f * 8;
        const uint32_t xa = xr[q], xb_v = xr[4 + q];
        a0 = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0);
        a0 = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb_v), a0);
        a1 = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1);
        a1 = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb_v), a1);
      }
      crucible::GemmWaveSync();
    }
    a0 += __shfl_xor(a0, 1); a0 += __shfl_xor(a0, 2);
    a1 += __shfl_xor(a1, 1); a1 += __shfl_xor(a1, 2);
    if (q == 0) {
      const int col = 16 * b + (lane >> 2);
      float* dst = part_base + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
      dst[col] = a0;
      dst[col + 8] = a1;
    }
  }
#endif
}

// Persistent zero-barrier integer K=2/3/4 dedup MoE GEMV (T in 2..16, S=1, 24/28/32 KiB LDS; off under CRUCIBLE_EXACT=1).
// Eliminates workgroup barrier stalls and breaks 8/12/16/24/32 KiB power-of-two column-stride camping via
// physical (wave, grp, z, expert) chunk staggering + coalesced b128 loads. Bit-identical to Glm5NextMoeIntArFastKernel<K>.
// Specializes cnt==1 and handles up to 4 rows/pass (looping for cnt>4). SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(256) Glm5NextMoeIntDedupFastKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeDedupBucket* __restrict__ buckets,
    const int* __restrict__ bucket_count, const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ part_a, float* __restrict__ part_b, int in_dim, int out_dim, int is_down) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert(K >= 2 && K <= 4);
  constexpr int kT = 8 * K;
  constexpr int kChunk = 16;
  constexpr int kChunkDwords = kChunk * kT;         // 128 * K dwords
  constexpr int kChunkBytes = kChunkDwords * 4;     // 512 * K bytes
  constexpr int kVecs = K;                          // K * 32 * 4 = 128 * K dwords via b128
  constexpr int kXChunkDwords = kChunk * 8;         // 128 dwords = 32 * uint4
  alignas(16) __shared__ uint32_t s_wt[8 * kChunkDwords];       // 8 / 12 / 16 KiB
  alignas(16) __shared__ uint32_t s_xs[8 * 4 * kXChunkDwords];  // 16 KiB (total 24 / 28 / 32 KiB LDS)

  const int u = __builtin_amdgcn_readfirstlane(*bucket_count);
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int n_mat = is_down ? 1 : 2;
  const int total_tasks = u * n_mat * n_groups;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int q = lane & 3;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 4;
  if (n_chunks <= 0 || (A & 15) != 0) return;
  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT;

  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  uint32_t* wt_wave = s_wt + wave * kChunkDwords;
  B128u4* wt_dst = reinterpret_cast<B128u4*>(wt_wave);
  uint32_t* xs_wave = s_xs + wave * (4 * kXChunkDwords);

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int mat_grp = n_mat * n_groups;
    const int bi = task / mat_grp;
    const int rem_t = task - bi * mat_grp;
    const int z = (is_down || rem_t < n_groups) ? 0 : 1;
    const int grp = z ? (rem_t - n_groups) : rem_t;

    const int e = __builtin_amdgcn_readfirstlane(buckets[bi].e);
    const int cnt = __builtin_amdgcn_readfirstlane(buckets[bi].cnt);
    const int* tks = buckets[bi].tk_idx;
    const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
    if (__builtin_amdgcn_readfirstlane(lin.k) != K) continue;

    const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr((z == 0) ? xh_a : xh_b));
    float* part_base = (z == 0) ? part_a : part_b;
    const int b = grp * 8 + wave;
    const auto rs = crucible::StreamRsrc(
        Glm5NextUniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(static_cast<size_t>(A) * kT * 4u));
    const int phase = wave * kGroupedWaveStride + GroupedChannelPhase(grp, z, e);
    const ChannelStagger c_at{n_chunks, __builtin_amdgcn_readfirstlane(phase % n_chunks)};

    for (int r0 = 0; r0 < cnt; r0 += 4) {
      const int rem = cnt - r0;
      const int rc = (rem < 4) ? rem : 4;
      const int row0 = __builtin_amdgcn_readfirstlane(tks[r0]);
      const int row1 = (rc > 1) ? __builtin_amdgcn_readfirstlane(tks[r0 + 1]) : row0;
      const int row2 = (rc > 2) ? __builtin_amdgcn_readfirstlane(tks[r0 + 2]) : row0;
      const int row3 = (rc > 3) ? __builtin_amdgcn_readfirstlane(tks[r0 + 3]) : row0;

      const uint32_t* xp0 = xh_u32 + static_cast<size_t>(row0) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp1 = xh_u32 + static_cast<size_t>(row1) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp2 = xh_u32 + static_cast<size_t>(row2) * static_cast<size_t>(A) * 8u;
      const uint32_t* xp3 = xh_u32 + static_cast<size_t>(row3) * static_cast<size_t>(A) * 8u;

      if (rc == 1) {
        B128u4 wbuf[kVecs];
        B128u4 xb0;
        B128u4* xs_dst0 = reinterpret_cast<B128u4*>(xs_wave);
        auto load_c = [&](int ci) {
          const int cc = c_at(ci);
          const int so = cc * kChunkBytes;
#pragma unroll
          for (int p = 0; p < kVecs; ++p)
            wbuf[p] = crucible::LoadB128<crucible::kCacheDlc>(rs, (p * 32 + lane) * 16, so);
          xb0 = reinterpret_cast<const B128u4*>(xp0 + cc * kXChunkDwords)[lane];
        };
        float a0 = 0.0f, a1 = 0.0f;
        load_c(0);
        for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
          for (int p = 0; p < kVecs; ++p) wt_dst[p * 32 + lane] = wbuf[p];
          xs_dst0[lane] = xb0;
          crucible::GemmWaveSync();
          if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
          for (int f = 0; f < kChunk; ++f) {
            const uint32_t* tp = wt_wave + f * kT;
            __half2 P[4];
            Glm5NextTileDecodeSched<K>(tp[d0], tp[d1], 0u, win.shift, P);
            const uint32_t* xr = xs_wave + f * 8;
            const uint32_t xa = xr[q], xb_v = xr[4 + q];
            a0 = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), a0);
            a0 = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb_v), a0);
            a1 = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), a1);
            a1 = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb_v), a1);
          }
          crucible::GemmWaveSync();
        }
        a0 += __shfl_xor(a0, 1); a0 += __shfl_xor(a0, 2);
        a1 += __shfl_xor(a1, 1); a1 += __shfl_xor(a1, 2);
        if (q == 0) {
          const int col = 16 * b + (lane >> 2);
          float* dst = part_base + static_cast<size_t>(row0) * static_cast<size_t>(out_dim);
          dst[col] = a0;
          dst[col + 8] = a1;
        }
      } else {
        B128u4 wbuf[kVecs];
        B128u4 xb[4];
        auto load_c = [&](int ci) {
          const int cc = c_at(ci);
          const int so = cc * kChunkBytes;
#pragma unroll
          for (int p = 0; p < kVecs; ++p)
            wbuf[p] = crucible::LoadB128<crucible::kCacheDlc>(rs, (p * 32 + lane) * 16, so);
          const int xo = cc * kXChunkDwords;
          xb[0] = reinterpret_cast<const B128u4*>(xp0 + xo)[lane];
          xb[1] = reinterpret_cast<const B128u4*>(xp1 + xo)[lane];
          if (rc > 2) xb[2] = reinterpret_cast<const B128u4*>(xp2 + xo)[lane];
          if (rc > 3) xb[3] = reinterpret_cast<const B128u4*>(xp3 + xo)[lane];
        };
        float acc[4][2] = {};
        load_c(0);
        for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
          for (int p = 0; p < kVecs; ++p) wt_dst[p * 32 + lane] = wbuf[p];
          auto stx = [&](int r) {
            reinterpret_cast<B128u4*>(xs_wave + r * kXChunkDwords)[lane] = xb[r];
          };
          stx(0); stx(1);
          if (rc > 2) stx(2);
          if (rc > 3) stx(3);
          crucible::GemmWaveSync();
          if (c + 1 < n_chunks) load_c(c + 1);
#pragma unroll
          for (int f = 0; f < kChunk; ++f) {
            const uint32_t* tp = wt_wave + f * kT;
            __half2 P[4];
            Glm5NextTileDecodeSched<K>(tp[d0], tp[d1], 0u, win.shift, P);
            auto dot_r = [&](int r) {
              const uint32_t* xr = xs_wave + r * kXChunkDwords + f * 8;
              const uint32_t xa = xr[q], xb_v = xr[4 + q];
              acc[r][0] = crucible::Dot2(P[0], *reinterpret_cast<const __half2*>(&xa), acc[r][0]);
              acc[r][0] = crucible::Dot2(P[1], *reinterpret_cast<const __half2*>(&xb_v), acc[r][0]);
              acc[r][1] = crucible::Dot2(P[2], *reinterpret_cast<const __half2*>(&xa), acc[r][1]);
              acc[r][1] = crucible::Dot2(P[3], *reinterpret_cast<const __half2*>(&xb_v), acc[r][1]);
            };
            dot_r(0); dot_r(1);
            if (rc > 2) dot_r(2);
            if (rc > 3) dot_r(3);
          }
          crucible::GemmWaveSync();
        }
        const int col = 16 * b + (lane >> 2);
        auto flush_r = [&](int r, int row) {
          float v0 = acc[r][0], v1 = acc[r][1];
          v0 += __shfl_xor(v0, 1); v0 += __shfl_xor(v0, 2);
          v1 += __shfl_xor(v1, 1); v1 += __shfl_xor(v1, 2);
          if (q == 0) {
            float* dst = part_base + static_cast<size_t>(row) * static_cast<size_t>(out_dim);
            dst[col] = v0;
            dst[col + 8] = v1;
          }
        };
        flush_r(0, row0); flush_r(1, row1);
        if (rc > 2) flush_r(2, row2);
        if (rc > 3) flush_r(3, row3);
      }
    }
  }
#endif
}

// Deduplicated integer MoE EXL3 GEMV (K=min_k..8) with K-splitting S for T in 2..16 (0 B static LDS!). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeDedupIntGemvKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeDedupBucket* __restrict__ buckets,
    const int* __restrict__ d_n_uniq, const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    float* __restrict__ partial_a, float* __restrict__ partial_b, int in_dim, int out_dim, int is_down, int S = 1,
    int min_k = 2) {
  extern __shared__ uint32_t xs[];
  const int n_og = out_dim >> 7;
  const int raw_x = static_cast<int>(blockIdx.x);
  const int z = is_down ? 0 : (static_cast<int>(blockIdx.z) | (raw_x >= n_og ? 1 : 0));
  const int g = (raw_x >= n_og) ? (raw_x - n_og) : raw_x;
  const int u = static_cast<int>(blockIdx.y) / S;
  const int s = static_cast<int>(blockIdx.y) - u * S;
  if (g >= n_og || u >= *d_n_uniq || s >= S) return;
  const int e = __builtin_amdgcn_readfirstlane(buckets[u].e);
  const Glm5NextLinearRef lin = is_down ? experts[e].down : (z == 0 ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk < min_k || lk > 8) return;

  const __half* xh_base = (z == 0) ? xh_a : xh_b;
  float* part_base = (z == 0) ? partial_a : partial_b;
  const int cnt = __builtin_amdgcn_readfirstlane(buckets[u].cnt);
  const int* tks = buckets[u].tk_idx;

  auto run_int = [&](int r0, int rem) {
    if (rem == 1) {
      const int rows1[1] = {__builtin_amdgcn_readfirstlane(tks[r0])};
      if (lk == 2) Glm5NextMoeDedupExl3Body<2, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else if (lk == 3) Glm5NextMoeDedupExl3Body<3, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else if (lk == 4) Glm5NextMoeDedupExl3Body<4, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else if (lk == 5) Glm5NextMoeDedupExl3Body<5, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else if (lk == 6) Glm5NextMoeDedupExl3Body<6, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else if (lk == 7) Glm5NextMoeDedupExl3Body<7, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
      else Glm5NextMoeDedupExl3Body<8, 1>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows1, 1, xs);
    } else if (rem == 2) {
      const int rows2[2] = {__builtin_amdgcn_readfirstlane(tks[r0]), __builtin_amdgcn_readfirstlane(tks[r0 + 1])};
      if (lk == 2) Glm5NextMoeDedupExl3Body<2, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else if (lk == 3) Glm5NextMoeDedupExl3Body<3, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else if (lk == 4) Glm5NextMoeDedupExl3Body<4, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else if (lk == 5) Glm5NextMoeDedupExl3Body<5, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else if (lk == 6) Glm5NextMoeDedupExl3Body<6, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else if (lk == 7) Glm5NextMoeDedupExl3Body<7, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
      else Glm5NextMoeDedupExl3Body<8, 2>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows2, 2, xs);
    } else {
      const int nv = (rem < 4) ? rem : 4;
      const int r_a = __builtin_amdgcn_readfirstlane(tks[r0]);
      const int rows4[4] = {
          r_a,
          __builtin_amdgcn_readfirstlane(tks[r0 + 1]),
          __builtin_amdgcn_readfirstlane(tks[r0 + 2]),
          (nv > 3) ? __builtin_amdgcn_readfirstlane(tks[r0 + 3]) : r_a,
      };
      if (lk == 2) Glm5NextMoeDedupExl3Body<2, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else if (lk == 3) Glm5NextMoeDedupExl3Body<3, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else if (lk == 4) Glm5NextMoeDedupExl3Body<4, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else if (lk == 5) Glm5NextMoeDedupExl3Body<5, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else if (lk == 6) Glm5NextMoeDedupExl3Body<6, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else if (lk == 7) Glm5NextMoeDedupExl3Body<7, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
      else Glm5NextMoeDedupExl3Body<8, 4>(lin.tiles, xh_base, part_base, in_dim, out_dim, g, s, S, rows4, nv, xs);
    }
  };
  for (int r0 = 0; r0 < cnt; r0 += 4) run_int(r0, cnt - r0);
}

// Stage 1c: Fused gate_out (WHT128+svh, K-split S) + up_out + ClampedSwiGlu(limit) + down_in (suh+WHT128)! SCRATCH=0.
// Grid: ceil((T * top_k * I/128) / 8), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextMoeOutSwiGluDownInKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const float* __restrict__ part_gate, const float* __restrict__ part_up,
    int T, int top_k, int I, float swiglu_limit, __half* __restrict__ out_xh_down, int S = 1) {
  const int blocks_per_row = I >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= T * top_k * blocks_per_row) return;
  const int tk = w / blocks_per_row;
  const int blk = w - tk * blocks_per_row;
  const int e = topk_ids_txk[tk];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;

  crucible::LinJob jg{};
  jg.svh = experts[e].gate.svh;
  jg.partial = const_cast<float*>(part_gate + static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(I));
  jg.O = I;
  jg.S = S;
  jg.R = 1;
  float vg[4];
  crucible::LinOutBlock(jg, 0, blk, vg);

  crucible::LinJob ju{};
  ju.svh = experts[e].up.svh;
  ju.partial = const_cast<float*>(part_up + static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(I));
  ju.O = I;
  ju.S = S;
  ju.R = 1;
  float vu[4];
  crucible::LinOutBlock(ju, 0, blk, vu);

  __half sd[4];
  crucible::LinScaleLane(experts[e].down.suh, c0, sd);
  float vm[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g = vg[i];
    float u = vu[i];
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fmaxf(-swiglu_limit, fminf(swiglu_limit, u));
    }
    const float mid = (g / (1.0f + expf(-g))) * u;
    vm[i] = crucible::RoundH(crucible::RoundH(mid) * __half2float(sd[i]));
  }
  crucible::Wht128(vm);

  __half* dst = out_xh_down + static_cast<size_t>(tk) * static_cast<size_t>(I) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = __float2half(vm[i] * crucible::kHadNorm);
}

// Stage 2b: Fused down_out (WHT128+svh, K-split S) across k=0..top_k-1, weighted + shared_out -> out_txh. SCRATCH=0.
// Grid: ceil((T * H/128) / 8), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextMoeDownOutCombineKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const float* __restrict__ topk_weights_txk, const float* __restrict__ part_down,
    const float* __restrict__ shared_out_txh, int T, int top_k, int H, float* __restrict__ out_txh, int S = 1) {
  const int blocks_per_row = H >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= T * blocks_per_row) return;
  const int t = w / blocks_per_row;
  const int blk = w - t * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (shared_out_txh) {
    const float* sh = shared_out_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = sh[i];
  }
  for (int k = 0; k < top_k; ++k) {
    const int tk = t * top_k + k;
    const int e = topk_ids_txk[tk];
    const float wt = topk_weights_txk[tk];
    crucible::LinJob jd{};
    jd.svh = experts[e].down.svh;
    jd.partial = const_cast<float*>(part_down + static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(H));
    jd.O = H;
    jd.S = S;
    jd.R = 1;
    float vd[4];
    crucible::LinOutBlock(jd, 0, blk, vd);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = fmaf(wt, vd[i], acc[i]);
  }
  float* dst = out_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) dst[i] = acc[i];
}

// ---------------------------------------------------------------------------
// 3b. Token-grouped WMMA MoE prefill kernels (reads each active expert ONCE per chunk! SCRATCH=0)
// ---------------------------------------------------------------------------

// Gathers token inputs into expert-grouped compact rows, applies gate.suh + up.suh WHT128, AND writes DIRECTLY in
// per-expert packed [H/16][cnt][16] layout with 8-row LDS transpose for 100% coalesced 256-byte wave stores
// (eliminates 4x partial cache-line write amplification on 11.3 GB at 2K / 22.6 GB at 4K!). Bit-exact.
// Grid: (H/128, ceil(n_rows / 8)), Block: 256 (8 waves = 8 consecutive rows). SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedInKernel(
    const float* __restrict__ x_txh, const Glm5NextDeviceExpert* __restrict__ experts,
    const int* __restrict__ tok_of_row, const int* __restrict__ exp_of_row,
    const int* __restrict__ exp_starts, const int* __restrict__ exp_counts, int n_rows, int H,
    __half* __restrict__ out_xh_gate, __half* __restrict__ out_xh_up) {
  const int blk = static_cast<int>(blockIdx.x);
  const int row_base = static_cast<int>(blockIdx.y) * 8;
  if (blk * 128 >= H || row_base >= n_rows) return;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = row_base + wave;
  const bool valid = (row < n_rows);
  const int c0 = blk * 128 + lane * 4;

  __shared__ int s_e[8];
  __shared__ uint2 s_g[8][32];  // 2 KiB
  __shared__ uint2 s_u[8][32];  // 2 KiB (total 4 KiB LDS -> full occupancy)

  int e = -1;
  uint2 gp = make_uint2(0u, 0u);
  uint2 up = make_uint2(0u, 0u);
  if (valid) {
    const int t = tok_of_row[row];
    e = exp_of_row[row];
    const float* src = x_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
    __half sg[4], su[4];
    crucible::LinScaleLane(experts[e].gate.suh, c0, sg);
    crucible::LinScaleLane(experts[e].up.suh, c0, su);
    float vg[4], vu[4];
    crucible::LinInLane(src, sg, vg);
    crucible::LinInLane(src, su, vu);
    const __half2 g01 = __floats2half2_rn(vg[0] * crucible::kHadNorm, vg[1] * crucible::kHadNorm);
    const __half2 g23 = __floats2half2_rn(vg[2] * crucible::kHadNorm, vg[3] * crucible::kHadNorm);
    const __half2 u01 = __floats2half2_rn(vu[0] * crucible::kHadNorm, vu[1] * crucible::kHadNorm);
    const __half2 u23 = __floats2half2_rn(vu[2] * crucible::kHadNorm, vu[3] * crucible::kHadNorm);
    gp = make_uint2(*reinterpret_cast<const uint32_t*>(&g01), *reinterpret_cast<const uint32_t*>(&g23));
    up = make_uint2(*reinterpret_cast<const uint32_t*>(&u01), *reinterpret_cast<const uint32_t*>(&u23));
  }
  if (lane == 0) s_e[wave] = e;
  __syncthreads();

  const int e0 = s_e[0];
  const bool same_e = (e0 >= 0 && row_base + 7 < n_rows && s_e[1] == e0 && s_e[2] == e0 && s_e[3] == e0 &&
                       s_e[4] == e0 && s_e[5] == e0 && s_e[6] == e0 && s_e[7] == e0);
  if (same_e) {
    s_g[wave][lane] = gp;
    s_u[wave][lane] = up;
    __syncthreads();
    const int row0 = exp_starts[e0];
    const int cnt = exp_counts[e0];
    const int lr = (row_base - row0) + (lane >> 2);
    const int a = (blk << 3) + wave;
    const int o_in_a = (lane & 3) << 2;
    const int s_col = (wave << 2) + (lane & 3);
    const size_t dst_off = static_cast<size_t>(row0) * static_cast<size_t>(H) +
                           (static_cast<size_t>(a) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)) * 16u +
                           static_cast<size_t>(o_in_a);
    *reinterpret_cast<uint2*>(out_xh_gate + dst_off) = s_g[lane >> 2][s_col];
    *reinterpret_cast<uint2*>(out_xh_up + dst_off) = s_u[lane >> 2][s_col];
    return;
  }

  if (valid) {
    const int row0 = exp_starts[e];
    const int cnt = exp_counts[e];
    const int lr = row - row0;
    const int a = (blk << 3) + (lane >> 2);
    const int o_in_a = (lane & 3) << 2;
    const size_t dst_off = static_cast<size_t>(row0) * static_cast<size_t>(H) +
                           (static_cast<size_t>(a) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)) * 16u +
                           static_cast<size_t>(o_in_a);
    *reinterpret_cast<uint2*>(out_xh_gate + dst_off) = gp;
    *reinterpret_cast<uint2*>(out_xh_up + dst_off) = up;
  }
}

// Zero-sync device-side token-grouped WMMA task builder (eliminates ALL CopyHostToDeviceSync stalls per prefill!).
// Buckets topk_ids[0..tc*K-1] by expert_id in LDS, saves per-expert starts/counts into out_counts[6..6+2*E-1] for
// direct-packed GroupedIn/GroupedMid, and emits 256-row x 128-col WMMA tasks into 6 fixed slices:
//   [0:guh_lo, 1:guh_hi, 2:gui, 3:dnh_lo, 4:dnh_hi, 5:dni].
// Short groups use four waves. Long groups use eight waves to overlap K steps.
// Grid: 1 block, Block: 256 threads. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeBuildGroupedTasksKernel(
    const int* __restrict__ topk_ids, const Glm5NextDeviceExpert* __restrict__ experts,
    int tc, int K, int E, int H, int I, int cap_per_bucket,
    int* __restrict__ out_tok_of_row, int* __restrict__ out_exp_of_row, int* __restrict__ out_row_of_tk,
    Glm5NextMoeWmmaTask* __restrict__ out_tasks, int* __restrict__ out_counts) {
  if (E <= 0 || E > kMoeMaxExperts || tc <= 0 || K <= 0) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int tk = tc * K;
  __shared__ int s_counts[kMoeMaxExperts];
  __shared__ int s_starts[kMoeMaxExperts];
  __shared__ int s_cursor[kMoeMaxExperts];

  for (int e = tid; e < E; e += 256) s_counts[e] = 0;
  __syncthreads();

  for (int i = tid; i < tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int run = 0;
    for (int e = 0; e < E; ++e) {
      s_starts[e] = run;
      s_cursor[e] = run;
      run += s_counts[e];
    }
    for (int i = 0; i < kGlm5NextMoeTaskBuckets; ++i) out_counts[i] = 0;
  }
  __syncthreads();

  int* out_starts = out_counts + kGlm5NextMoeTaskBuckets;
  int* out_ecnt = out_counts + kGlm5NextMoeTaskBuckets + kMoeMaxExperts;
  for (int e = tid; e < E; e += 256) {
    out_starts[e] = s_starts[e];
    out_ecnt[e] = s_counts[e];
  }

  // Deterministic row assignment (single-pass scatter via atomicAdd; each row maps 1:1 back via row_of_tk).
  for (int i = tid; i < tk; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < E) {
      const int row = atomicAdd(&s_cursor[e], 1);
      out_tok_of_row[row] = i / K;
      out_exp_of_row[row] = e;
      out_row_of_tk[i] = row;
    }
  }
  __syncthreads();

  // Emit up to 256-row x 128-col WMMA tasks into 6 fixed slices:
  //   0:guh_lo, 1:guh_hi, 2:gui, 3:dnh_lo, 4:dnh_hi, 5:dni.
  const int n_b_gu = I / 16;
  const int n_b_dn = H / 16;
  const int gu_cols = n_b_gu / 8;
  const int dn_cols = n_b_dn / 8;
  const size_t cap_u = static_cast<size_t>(cap_per_bucket);
  Glm5NextMoeWmmaTask* t_guh_lo = out_tasks;
  Glm5NextMoeWmmaTask* t_guh_hi = out_tasks + cap_u;
  Glm5NextMoeWmmaTask* t_gui = out_tasks + 2u * cap_u;
  Glm5NextMoeWmmaTask* t_dnh_lo = out_tasks + 3u * cap_u;
  Glm5NextMoeWmmaTask* t_dnh_hi = out_tasks + 4u * cap_u;
  Glm5NextMoeWmmaTask* t_dni = out_tasks + 5u * cap_u;

  for (int e = tid; e < E; e += 256) {
    const int cnt = s_counts[e];
    if (cnt <= 0) continue;
    const int row0 = s_starts[e];
    const Glm5NextDeviceExpert ex = experts[e];
    auto is_split_k = [](int k) noexcept { return (k >= 2 && k <= 4) || k == 25 || k == 35; };
    const bool g_split = is_split_k(ex.gate.k);
    const bool u_split = is_split_k(ex.up.k);
    const bool d_split = is_split_k(ex.down.k);
    const bool g_int = (ex.gate.k >= 2 && ex.gate.k <= 8);
    const bool u_int = (ex.up.k >= 2 && ex.up.k <= 8);
    const bool d_int = (ex.down.k >= 2 && ex.down.k <= 8);
    const int n_m = (cnt + kGlm5NextMoeTaskRowSpan - 1) / kGlm5NextMoeTaskRowSpan;
    const int n_lo = (((cnt - 1) & (kGlm5NextMoeTaskRowSpan - 1)) < kGlm5NextMoeShortRows) ? 1 : 0;
    const int n_hi = n_m - n_lo;

    int pos_dnh_lo = (d_split && n_lo > 0) ? atomicAdd(&out_counts[3], n_lo * dn_cols) : 0;
    int pos_dnh_hi = (d_split && n_hi > 0) ? atomicAdd(&out_counts[4], n_hi * dn_cols) : 0;
    int pos_dni = d_int ? atomicAdd(&out_counts[5], n_m * dn_cols) : 0;
    for (int m0 = 0; m0 < cnt; m0 += kGlm5NextMoeTaskRowSpan) {
      const bool is_lo = (cnt - m0 <= kGlm5NextMoeShortRows);
      for (int b0 = 0; b0 < n_b_dn; b0 += 8) {
        const Glm5NextMoeWmmaTask task{e, row0, cnt, m0, b0};
        if (d_split) {
          if (is_lo && pos_dnh_lo < cap_per_bucket) t_dnh_lo[pos_dnh_lo++] = task;
          if (!is_lo && pos_dnh_hi < cap_per_bucket) t_dnh_hi[pos_dnh_hi++] = task;
        }
        if (d_int && pos_dni < cap_per_bucket) {
          t_dni[pos_dni++] = task;
        }
      }
    }

    const bool any_gu_split = (g_split || u_split);
    const bool any_gu_int = (g_int || u_int);
    int pos_guh_lo = (any_gu_split && n_lo > 0) ? atomicAdd(&out_counts[0], n_lo * gu_cols) : 0;
    int pos_guh_hi = (any_gu_split && n_hi > 0) ? atomicAdd(&out_counts[1], n_hi * gu_cols) : 0;
    int pos_gui = any_gu_int ? atomicAdd(&out_counts[2], n_m * gu_cols) : 0;
    for (int m0 = 0; m0 < cnt; m0 += kGlm5NextMoeTaskRowSpan) {
      const bool is_lo = (cnt - m0 <= kGlm5NextMoeShortRows);
      for (int b0 = 0; b0 < n_b_gu; b0 += 8) {
        const Glm5NextMoeWmmaTask task{e, row0, cnt, m0, b0};
        if (any_gu_split) {
          if (is_lo && pos_guh_lo < cap_per_bucket) t_guh_lo[pos_guh_lo++] = task;
          if (!is_lo && pos_guh_hi < cap_per_bucket) t_guh_hi[pos_guh_hi++] = task;
        }
        if (any_gu_int && pos_gui < cap_per_bucket) t_gui[pos_gui++] = task;
      }
    }
  }
}

inline constexpr int kGlm5NextMoeShortDepth = 4;

// A group of few rows gives each weight tile little work, so one tile in flight leaves the GPU idle.
// This body keeps Depth tiles in flight for each output column. WMMA gets the operands of
// Glm5NextMoeWindowBody in the same order, so the bits are the same.
template <int K, int RM, int Depth>
__device__ __forceinline__ void Glm5NextMoeShortBody(
    const uint32_t* tiles, const __half* x_packed, int in_dim, int out_dim, int M, int m0, int b0,
    uint32_t* ws, crucible::GemmF8* keep) {
  static_assert(RM >= 1 && RM <= 2 && Depth >= 2 && 8 % Depth == 0);
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int NB = 2, T = crucible::TileDwords(K), kWords = (K != 25 && K >= 5) ? 3 : 2;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
  const int b = b0 + wave * NB;
  if (b * 16 >= out_dim) return;
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const crucible::LaneWindow<K> win(lane);
  const uint32_t* ut = Glm5NextUniformPtr(tiles);
  __amdgpu_buffer_rsrc_t rs[NB];
#pragma unroll
  for (int n = 0; n < NB; ++n) {
    rs[n] = crucible::StreamRsrc(ut + static_cast<size_t>(b + n) * static_cast<size_t>(A) * T,
                                 static_cast<uint32_t>(A * T * 4));
  }
  const uint32_t xbytes = static_cast<uint32_t>(static_cast<size_t>(M) * static_cast<size_t>(in_dim) * 2u);
  const auto xrs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr(x_packed)), xbytes);
  const int astep = M * 32;
  uint32_t xo[RM], wo[kWords];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = m0 + r * 16 + (lane & 15);
    xo[r] = (row < M) ? static_cast<uint32_t>(row) * 32u : xbytes;
  }
#pragma unroll
  for (int i = 0; i < kWords; ++i) wo[i] = static_cast<uint32_t>((win.d0 + i) % T) * 4u;
  struct Raw {
    uint32_t w[NB][3];
    crucible::GemmH16 a[RM];
  };
  Raw ring[Depth];
  // Grouped inputs are a multiple of 128 wide. Raw-buffer bounds zero the reads past the last tile.
  auto read = [&](Raw& q, int a) {
#pragma unroll
    for (int n = 0; n < NB; ++n) {
      q.w[n][2] = 0u;
#pragma unroll
      for (int i = 0; i < kWords; ++i) q.w[n][i] = __builtin_amdgcn_raw_buffer_load_b32(rs[n], wo[i], a * T * 4, 0);
    }
#pragma unroll
    for (int r = 0; r < RM; ++r) q.a[r] = crucible::GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
  };
#pragma unroll
  for (int d = 0; d < Depth; ++d) read(ring[d], d);
  crucible::GemmF8 acc[NB][RM] = {};
  uint32_t* const lds = ws + (wave * NB) * crucible::kGemmWaveWords;
  for (int a = 0; a < A; a += Depth) {
#pragma unroll
    for (int d = 0; d < Depth; ++d) {
#pragma unroll
      for (int n = 0; n < NB; ++n) {
        __half2 p[4];
        Glm5NextTileDecodeSched<K>(ring[d].w[n][0], ring[d].w[n][1], ring[d].w[n][2], win.shift, p);
        crucible::GemmNativeStore(p, lds + n * crucible::kGemmWaveWords, lane);
      }
      crucible::GemmWaveSync();
#pragma unroll
      for (int n = 0; n < NB; ++n) {
        const crucible::GemmH16 bf = crucible::GemmStoredFragment(lds + n * crucible::kGemmWaveWords, lane);
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          acc[n][r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ring[d].a[r], bf, acc[n][r]);
        }
      }
      __builtin_amdgcn_sched_barrier(0);
      read(ring[d], a + d + Depth);
      __builtin_amdgcn_sched_barrier(0);
      crucible::GemmWaveSync();
    }
  }
#pragma unroll
  for (int n = 0; n < NB; ++n) {
#pragma unroll
    for (int r = 0; r < RM; ++r) keep[n * RM + r] = acc[n][r];
  }
#endif
}

// Low-VGPR RM=1..4 dispatch (<= 64 rows, ~96-112 VGPRs -> 2x+ occupancy on small/medium expert buckets!).
template <int K>
__device__ __forceinline__ void Glm5NextMoeHalf4W64Dispatch(
    const uint32_t* tiles, const __half* x_ptr, const __half* svh_u, __half* dst_ptr,
    int in_dim, int out_dim, int M, int m0, int b0, float* stage) {
  const int live = min(4, (M - m0 + 15) / 16);
  uint32_t* ws = reinterpret_cast<uint32_t*>(stage);
  switch (live) {
    case 1: {
      crucible::GemmF8 acc[2 * 1];
      Glm5NextMoeShortBody<K, 1, kGlm5NextMoeShortDepth>(tiles, x_ptr, in_dim, out_dim, M, m0, b0, ws, acc);
      Glm5NextStoreFused128<1, true, 4>(acc, svh_u, nullptr, dst_ptr, out_dim, M, m0, b0, stage);
      break;
    }
    case 2: {
      crucible::GemmF8 acc[2 * 2];
      Glm5NextMoeShortBody<K, 2, kGlm5NextMoeShortDepth>(tiles, x_ptr, in_dim, out_dim, M, m0, b0, ws, acc);
      Glm5NextStoreFused128<2, true, 4>(acc, svh_u, nullptr, dst_ptr, out_dim, M, m0, b0, stage);
      break;
    }
    case 3: {
      crucible::GemmF8 acc[2 * 3];
      Glm5NextMoeWindowBody<K, 3, 2>(tiles, x_ptr, in_dim, out_dim, M, m0, b0, ws, acc);
      Glm5NextStoreFused128<3, true, 4>(acc, svh_u, nullptr, dst_ptr, out_dim, M, m0, b0, stage);
      break;
    }
    default: {
      crucible::GemmF8 acc[2 * 4];
      Glm5NextMoeWindowBody<K, 4, 2>(tiles, x_ptr, in_dim, out_dim, M, m0, b0, ws, acc);
      Glm5NextStoreFused128<4, true, 4>(acc, svh_u, nullptr, dst_ptr, out_dim, M, m0, b0, stage);
      break;
    }
  }
}

// Eight waves each keep one 16-column fragment. This leaves space for the next packed
// activation and two weight windows without changing the WMMA accumulation order.
template <int K, int RM, bool HALF_OUT = true>
__device__ __forceinline__ void Glm5NextMoePipeline(
    const uint32_t* tiles, const __half* x, const __half* svh, void* y,
    int in_dim, int out_dim, int rows, int m0, int b0, float* stage, const float* bias = nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
  static_assert((crucible::IsHalfK(K) || (K >= 2 && K <= 4) || K == 6) && RM >= 1 && RM <= 8);
  static_assert(8 * crucible::kGemmWaveWords <= 16 * 128);
  constexpr int words = crucible::TileDwords(K);
  constexpr bool kNeedW2 = (K != 25 && K >= 5);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int steps = in_dim / 16;
  const crucible::LaneWindow<K> win(lane);
  const auto weights = crucible::StreamRsrc(
      Glm5NextUniformPtr(tiles) + size_t(b0 + wave) * steps * words, steps * words * 4);
  const uint32_t bytes = static_cast<uint32_t>(rows) * in_dim * sizeof(__half);
  const auto input = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr(x)), bytes);
  auto* scratch = reinterpret_cast<uint32_t*>(stage) + wave * crucible::kGemmWaveWords;
  auto fetch = [&](int a, uint32_t (&w)[3]) {
    const int off = a * words * 4;
    w[0] = __builtin_amdgcn_raw_buffer_load_b32(weights, win.d0 * 4, off, 0);
    w[1] = __builtin_amdgcn_raw_buffer_load_b32(weights, ((win.d0 + 1) % words) * 4, off, 0);
    w[2] = kNeedW2 ? __builtin_amdgcn_raw_buffer_load_b32(weights, ((win.d0 + 2) % words) * 4, off, 0) : 0u;
  };
  uint32_t raw[2][3], offsets[RM];
  fetch(0, raw[0]);
  fetch(1, raw[1]);
  crucible::GemmF8 acc[RM] = {};
  crucible::GemmH16 af[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = m0 + r * 16 + (lane & 15);
    offsets[r] = row < rows ? static_cast<uint32_t>(row) * 32u : bytes;
    af[r] = crucible::GemmAFragment<false>(input, offsets[r], 0, nullptr, 0, rows * 32);
  }
  // Grouped projections require in_dim % 128 == 0. Raw-buffer bounds zero the final
  // speculative refills. Refill each register after its last use to avoid a VMEM drain.
  for (int a = 0; a < steps; a += 2) {
#pragma unroll
    for (int d = 0; d < 2; ++d) {
      __half2 p[4];
      Glm5NextTileDecodeSched<K>(raw[d][0], raw[d][1], raw[d][2], win.shift, p);
      crucible::GemmNativeStore(p, scratch, lane);
      __builtin_amdgcn_sched_barrier(0);
      fetch(a + d + 2, raw[d]);
      __builtin_amdgcn_sched_barrier(0);
      crucible::GemmWaveSync();
      const auto bf = crucible::GemmStoredFragment(scratch, lane);
#pragma unroll
      for (int r = 0; r < RM; ++r) {
        acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[r], bf, acc[r]);
        __builtin_amdgcn_sched_barrier(0);
        af[r] = crucible::GemmAFragment<false>(input, offsets[r], a + d + 1, nullptr, 0, rows * 32);
        __builtin_amdgcn_sched_barrier(0);
      }
      crucible::GemmWaveSync();
    }
  }
  Glm5NextStoreFused128<RM, HALF_OUT, 8>(acc, svh, bias, y, out_dim, rows, m0, b0, stage);
#endif
}

// K=6 projection of 16 to 511 rows. The four-wave kernels wait for the activations of each step. The pipeline
// loads them one step ahead, in the same WMMA order, so the bits are those of Glm5NextExl3PrefillK6Out128W4Kernel.
// out_stride is the row stride of dst. The grid is (ceil(M / RowSpan), out_dim / 128).
template <int RowSpan, bool HALF_OUT>
__global__ void __launch_bounds__(256) Glm5NextExl3PrefillK6PipelineKernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, void* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
  static_assert(RowSpan == 64 || RowSpan == 128);
  __shared__ float stage[16 * 128];
  const int m0 = static_cast<int>(blockIdx.x) * RowSpan;
  const int b0 = static_cast<int>(blockIdx.y) * 8;
  if (b0 * 16 >= out_dim || m0 >= M) return;
  const int rem = M - m0;
  auto run = [&]<int RM>() {
    Glm5NextMoePipeline<6, RM, HALF_OUT>(tiles, xh_packed, svh, dst, in_dim, out_stride, M, m0, b0, stage, bias);
  };
  if (rem <= 16) run.template operator()<1>();
  else if (rem <= 32) run.template operator()<2>();
  else if (rem <= 64 || RowSpan == 64) run.template operator()<4>();
  else if constexpr (RowSpan == 128) run.template operator()<8>();
}

template <int K>
__device__ __forceinline__ void Glm5NextMoeHalf8W128Dispatch(
    const uint32_t* tiles, const __half* x, const __half* svh, __half* y,
    int in_dim, int out_dim, int rows, int m0, int b0, float* stage) {
  for (int m = m0; m < rows && m < m0 + kGlm5NextMoeTaskRowSpan; m += 128) {
    const int rem = rows - m;
    if (rem <= 16) Glm5NextMoePipeline<K, 1>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 32) Glm5NextMoePipeline<K, 2>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 48) Glm5NextMoePipeline<K, 3>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 64) Glm5NextMoePipeline<K, 4>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 80) Glm5NextMoePipeline<K, 5>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 96) Glm5NextMoePipeline<K, 6>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else if (rem <= 112) Glm5NextMoePipeline<K, 7>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    else Glm5NextMoePipeline<K, 8>(tiles, x, svh, y, in_dim, out_dim, rows, m, b0, stage);
    // All waves must finish reading the output transpose before the next weight exchange.
    __syncthreads();
  }
}

// Low-VGPR 4-wave (128-thread) NB=2 RM=1..4 (<= 64 rows!) grouped half-K (K=25,35) WMMA EXL3 GEMM + WHT128 + svh + FP16.
// Dedicated low-VGPR kernel (~96-112 VGPRs) gives 2x+ higher occupancy on live=1..4 tasks than RM=8! SCRATCH=0.
__global__ void __launch_bounds__(128) Glm5NextMoeGroupedWmmaHalf4W64Kernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeWmmaTask* __restrict__ tasks,
    const int* __restrict__ d_n_tasks, const __half* __restrict__ xh_packed, __half* __restrict__ out_dst,
    int in_dim, int out_dim, int z_mode) {
  __shared__ float stage[16 * 128];
  const int tidx = static_cast<int>(blockIdx.x);
  if (tidx >= *d_n_tasks) return;
  const Glm5NextMoeWmmaTask tk = tasks[tidx];
  const int e = __builtin_amdgcn_readfirstlane(tk.e);
  const Glm5NextLinearRef lin =
      (z_mode == 2) ? experts[e].down : ((z_mode == 0) ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk != 25 && lk != 35) return;

  const __half* x_ptr = xh_packed + static_cast<size_t>(tk.row0) * static_cast<size_t>(in_dim);
  __half* dst_ptr = out_dst + static_cast<size_t>(tk.row0) * static_cast<size_t>(out_dim);
  const int M = __builtin_amdgcn_readfirstlane(tk.count);
  const int m0 = __builtin_amdgcn_readfirstlane(tk.m0);
  const int b0 = __builtin_amdgcn_readfirstlane(tk.b0);
  const __half* svh_u = Glm5NextUniformPtr(lin.svh);
  if (lk == 25) {
    Glm5NextMoeHalf4W64Dispatch<25>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
  } else {
    Glm5NextMoeHalf4W64Dispatch<35>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
  }
}

// Each wave owns one column tile for long groups. The four-wave kernel handles short groups.
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedWmmaHalf8W128Kernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeWmmaTask* __restrict__ tasks,
    const int* __restrict__ d_n_tasks, const __half* __restrict__ xh_packed, __half* __restrict__ out_dst,
    int in_dim, int out_dim, int z_mode) {
  __shared__ float stage[16 * 128];
  const int tidx = static_cast<int>(blockIdx.x);
  if (tidx >= *d_n_tasks) return;
  const Glm5NextMoeWmmaTask tk = tasks[tidx];
  const int e = __builtin_amdgcn_readfirstlane(tk.e);
  const Glm5NextLinearRef lin =
      (z_mode == 2) ? experts[e].down : ((z_mode == 0) ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk != 25 && lk != 35) return;

  const __half* x_ptr = xh_packed + static_cast<size_t>(tk.row0) * static_cast<size_t>(in_dim);
  __half* dst_ptr = out_dst + static_cast<size_t>(tk.row0) * static_cast<size_t>(out_dim);
  const int M = __builtin_amdgcn_readfirstlane(tk.count);
  const int m0 = __builtin_amdgcn_readfirstlane(tk.m0);
  const int b0 = __builtin_amdgcn_readfirstlane(tk.b0);
  const __half* svh_u = Glm5NextUniformPtr(lin.svh);
  if (lk == 25) {
    Glm5NextMoeHalf8W128Dispatch<25>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
  } else {
    Glm5NextMoeHalf8W128Dispatch<35>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
  }
}

// Low-VGPR 4-wave (128-thread) NB=2 RM=1..4 (<= 64 rows) grouped integer K=2/3/4 WMMA EXL3 GEMM + WHT128 + svh + FP16.
// Dispatched on the compacted guh_lo/dnh_lo task buckets (and filters count - m0 <= kGlm5NextMoeShortRows for direct
// callers). SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(128) Glm5NextMoeGroupedWmmaInt4W64Kernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeWmmaTask* __restrict__ tasks,
    const int* __restrict__ d_n_tasks, const __half* __restrict__ xh_packed, __half* __restrict__ out_dst,
    int in_dim, int out_dim, int z_mode) {
  static_assert(K >= 2 && K <= 4);
  __shared__ float stage[16 * 128];
  const int tidx = static_cast<int>(blockIdx.x);
  if (tidx >= *d_n_tasks) return;
  const Glm5NextMoeWmmaTask tk = tasks[tidx];
  const int M = __builtin_amdgcn_readfirstlane(tk.count);
  const int m0 = __builtin_amdgcn_readfirstlane(tk.m0);
  if (M - m0 > kGlm5NextMoeShortRows) return;
  const int e = __builtin_amdgcn_readfirstlane(tk.e);
  const Glm5NextLinearRef lin =
      (z_mode == 2) ? experts[e].down : ((z_mode == 0) ? experts[e].gate : experts[e].up);
  if (__builtin_amdgcn_readfirstlane(lin.k) != K) return;

  const __half* x_ptr = xh_packed + static_cast<size_t>(tk.row0) * static_cast<size_t>(in_dim);
  __half* dst_ptr = out_dst + static_cast<size_t>(tk.row0) * static_cast<size_t>(out_dim);
  const int b0 = __builtin_amdgcn_readfirstlane(tk.b0);
  const __half* svh_u = Glm5NextUniformPtr(lin.svh);
  Glm5NextMoeHalf4W64Dispatch<K>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
}

// 8-wave (256-thread) pipelined RM=1..8 (65..256 rows) grouped integer K=2/3/4 WMMA EXL3 GEMM + WHT128 + svh + FP16.
// Dispatched on the compacted guh_hi/dnh_hi task buckets (and filters count - m0 > kGlm5NextMoeShortRows for direct
// callers). SCRATCH=0.
template <int K>
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedWmmaInt8W128Kernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeWmmaTask* __restrict__ tasks,
    const int* __restrict__ d_n_tasks, const __half* __restrict__ xh_packed, __half* __restrict__ out_dst,
    int in_dim, int out_dim, int z_mode) {
  static_assert(K >= 2 && K <= 4);
  __shared__ float stage[16 * 128];
  const int tidx = static_cast<int>(blockIdx.x);
  if (tidx >= *d_n_tasks) return;
  const Glm5NextMoeWmmaTask tk = tasks[tidx];
  const int M = __builtin_amdgcn_readfirstlane(tk.count);
  const int m0 = __builtin_amdgcn_readfirstlane(tk.m0);
  if (M - m0 <= kGlm5NextMoeShortRows) return;
  const int e = __builtin_amdgcn_readfirstlane(tk.e);
  const Glm5NextLinearRef lin =
      (z_mode == 2) ? experts[e].down : ((z_mode == 0) ? experts[e].gate : experts[e].up);
  if (__builtin_amdgcn_readfirstlane(lin.k) != K) return;

  const __half* x_ptr = xh_packed + static_cast<size_t>(tk.row0) * static_cast<size_t>(in_dim);
  __half* dst_ptr = out_dst + static_cast<size_t>(tk.row0) * static_cast<size_t>(out_dim);
  const int b0 = __builtin_amdgcn_readfirstlane(tk.b0);
  const __half* svh_u = Glm5NextUniformPtr(lin.svh);
  Glm5NextMoeHalf8W128Dispatch<K>(lin.tiles, x_ptr, svh_u, dst_ptr, in_dim, out_dim, M, m0, b0, stage);
}

// Grouped PACKED_X NB=2 (128-col) WMMA EXL3 GEMM + fused WHT128 + svh + FP16 output for integer K=min_k..8
// (handles up to 256-row task as 32-row RM=2 passes to keep VGPR <= 76 and SCRATCH=0 across K=2..8!).
__global__ void __launch_bounds__(128) Glm5NextMoeGroupedWmmaIntKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeWmmaTask* __restrict__ tasks,
    const int* __restrict__ d_n_tasks, const __half* __restrict__ xh_packed, __half* __restrict__ out_dst,
    int in_dim, int out_dim, int z_mode, int min_k = 2) {
  __shared__ float stage[16 * 128];
  const int tidx = static_cast<int>(blockIdx.x);
  if (tidx >= *d_n_tasks) return;
  const Glm5NextMoeWmmaTask tk = tasks[tidx];
  const int e = __builtin_amdgcn_readfirstlane(tk.e);
  const Glm5NextLinearRef lin =
      (z_mode == 2) ? experts[e].down : ((z_mode == 0) ? experts[e].gate : experts[e].up);
  const int lk = __builtin_amdgcn_readfirstlane(lin.k);
  if (lk < min_k || lk > 8) return;

  const __half* x_ptr = xh_packed + static_cast<size_t>(tk.row0) * static_cast<size_t>(in_dim);
  __half* dst_ptr = out_dst + static_cast<size_t>(tk.row0) * static_cast<size_t>(out_dim);
  const int M = __builtin_amdgcn_readfirstlane(tk.count);
  const int m0_base = __builtin_amdgcn_readfirstlane(tk.m0);
  const int b0 = __builtin_amdgcn_readfirstlane(tk.b0);
  const __half* svh_u = Glm5NextUniformPtr(lin.svh);
  for (int dm = 0; dm < kGlm5NextMoeTaskRowSpan && m0_base + dm < M; dm += 32) {
    const int m0 = m0_base + dm;
    crucible::GemmF8 acc[2 * 2];
    if (lk == 2) {
      Glm5NextPrefillWideBody<2, 2, 2, true, true>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                   reinterpret_cast<uint32_t*>(stage), acc);
    } else if (lk == 3) {
      Glm5NextPrefillWideBody<3, 2, 2, true, true>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                   reinterpret_cast<uint32_t*>(stage), acc);
    } else if (lk == 4) {
      Glm5NextPrefillWideBody<4, 2, 2, true, true>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                   reinterpret_cast<uint32_t*>(stage), acc);
    } else if (lk == 5) {
      Glm5NextPrefillWideBody<5, 2, 2, true, true>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                   reinterpret_cast<uint32_t*>(stage), acc);
    } else if (lk == 6) {
      Glm5NextPrefillWideBody<6, 2, 2, true, true>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                   reinterpret_cast<uint32_t*>(stage), acc);
    } else if (lk == 7) {
      Glm5NextPrefillWideBody<7, 2, 2, true, false>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                    reinterpret_cast<uint32_t*>(stage), acc);
    } else {
      Glm5NextPrefillWideBody<8, 2, 2, true, false>(lin.tiles, x_ptr, in_dim, out_dim, M, m0, b0,
                                                    reinterpret_cast<uint32_t*>(stage), acc);
    }
    Glm5NextStoreFused128<2, true>(acc, svh_u, nullptr, dst_ptr, out_dim, M, m0, b0, stage);
    __syncthreads();
  }
}

// Fused ClampedSwiGlu + down_in (suh + WHT128) + DIRECT per-expert packed [I/16][cnt][16] write with 8-row LDS transpose!
// Eliminates 4x partial 128B cache-line write amplification via 100% coalesced 256-byte wave stores. Bit-exact. SCRATCH=0.
// Grid: (I/128, ceil(n_rows / 8)), Block: 256 (8 waves = 8 consecutive rows).
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedMidKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ exp_of_row,
    const int* __restrict__ exp_starts, const int* __restrict__ exp_counts,
    const __half* __restrict__ out_gate, const __half* __restrict__ out_up,
    int n_rows, int I, float swiglu_limit, __half* __restrict__ out_xh_down) {
  const int blk = static_cast<int>(blockIdx.x);
  const int row_base = static_cast<int>(blockIdx.y) * 8;
  if (blk * 128 >= I || row_base >= n_rows) return;
  const int wave = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = row_base + wave;
  const bool valid = (row < n_rows);
  const int c0 = blk * 128 + lane * 4;

  __shared__ int s_e[8];
  __shared__ uint2 s_m[8][32];  // 2 KiB LDS -> full occupancy!

  int e = -1;
  uint2 mp = make_uint2(0u, 0u);
  if (valid) {
    e = exp_of_row[row];
    const size_t off = static_cast<size_t>(row) * static_cast<size_t>(I) + c0;
    const uint2 g2 = *reinterpret_cast<const uint2*>(out_gate + off);
    const uint2 u2 = *reinterpret_cast<const uint2*>(out_up + off);
    const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&g2.x));
    const float2 g23 = __half22float2(*reinterpret_cast<const __half2*>(&g2.y));
    const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&u2.x));
    const float2 u23 = __half22float2(*reinterpret_cast<const __half2*>(&u2.y));
    const float vg[4] = {g01.x, g01.y, g23.x, g23.y};
    const float vu[4] = {u01.x, u01.y, u23.x, u23.y};

    __half sd[4];
    crucible::LinScaleLane(experts[e].down.suh, c0, sd);
    float vm[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float g = vg[i];
      float u = vu[i];
      if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fmaxf(-swiglu_limit, fminf(swiglu_limit, u));
      }
      const float mid = (g / (1.0f + expf(-g))) * u;
      vm[i] = crucible::RoundH(crucible::RoundH(mid) * __half2float(sd[i]));
    }
    crucible::Wht128(vm);
    const __half2 m01 = __floats2half2_rn(vm[0] * crucible::kHadNorm, vm[1] * crucible::kHadNorm);
    const __half2 m23 = __floats2half2_rn(vm[2] * crucible::kHadNorm, vm[3] * crucible::kHadNorm);
    mp = make_uint2(*reinterpret_cast<const uint32_t*>(&m01), *reinterpret_cast<const uint32_t*>(&m23));
  }
  if (lane == 0) s_e[wave] = e;
  __syncthreads();

  const int e0 = s_e[0];
  const bool same_e = (e0 >= 0 && row_base + 7 < n_rows && s_e[1] == e0 && s_e[2] == e0 && s_e[3] == e0 &&
                       s_e[4] == e0 && s_e[5] == e0 && s_e[6] == e0 && s_e[7] == e0);
  if (same_e) {
    s_m[wave][lane] = mp;
    __syncthreads();
    const int row0 = exp_starts[e0];
    const int cnt = exp_counts[e0];
    const int lr = (row_base - row0) + (lane >> 2);
    const int a = (blk << 3) + wave;
    const int o_in_a = (lane & 3) << 2;
    const int s_col = (wave << 2) + (lane & 3);
    const size_t dst_off = static_cast<size_t>(row0) * static_cast<size_t>(I) +
                           (static_cast<size_t>(a) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)) * 16u +
                           static_cast<size_t>(o_in_a);
    *reinterpret_cast<uint2*>(out_xh_down + dst_off) = s_m[lane >> 2][s_col];
    return;
  }

  if (valid) {
    const int row0 = exp_starts[e];
    const int cnt = exp_counts[e];
    const int lr = row - row0;
    const int a = (blk << 3) + (lane >> 2);
    const int o_in_a = (lane & 3) << 2;
    const size_t dst_off = static_cast<size_t>(row0) * static_cast<size_t>(I) +
                           (static_cast<size_t>(a) * static_cast<size_t>(cnt) + static_cast<size_t>(lr)) * 16u +
                           static_cast<size_t>(o_in_a);
    *reinterpret_cast<uint2*>(out_xh_down + dst_off) = mp;
  }
}

// Accumulate in route order, starting with the shared expert, even when the consumer runs in the same kernel.
__device__ __forceinline__ float4 Glm5NextMoeGroupedCombine4(
    const float* topk_weights_txk, const int* row_of_tk, const __half* out_down, const float* shared_out_txh,
    int t, int top_k, int H, int c0) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (shared_out_txh) {
    const float4 sh4 = *reinterpret_cast<const float4*>(shared_out_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0);
    acc[0] = sh4.x;
    acc[1] = sh4.y;
    acc[2] = sh4.z;
    acc[3] = sh4.w;
  }
  for (int k = 0; k < top_k; ++k) {
    const int tk = t * top_k + k;
    const int row = row_of_tk[tk];
    const float wt = topk_weights_txk[tk];
    const uint2 d2 = *reinterpret_cast<const uint2*>(out_down + static_cast<size_t>(row) * static_cast<size_t>(H) + c0);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&d2.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&d2.y));
    acc[0] = fmaf(wt, d01.x, acc[0]);
    acc[1] = fmaf(wt, d01.y, acc[1]);
    acc[2] = fmaf(wt, d23.x, acc[2]);
    acc[3] = fmaf(wt, d23.y, acc[3]);
  }
  return make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// Deterministic weighted accumulate of FP16 already-transformed grouped down outputs + shared_out -> out_txh. SCRATCH=0.
// Grid: ceil((T * H/128) / 8), Block: 256.
__global__ void __launch_bounds__(256) Glm5NextMoeGroupedCombineKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const float* __restrict__ topk_weights_txk, const int* __restrict__ row_of_tk,
    const __half* __restrict__ out_down, const float* __restrict__ shared_out_txh,
    int T, int top_k, int H, float* __restrict__ out_txh) {
  (void)experts;
  (void)topk_ids_txk;
  const int blocks_per_row = H >> 7;
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= T * blocks_per_row) return;
  const int t = w / blocks_per_row;
  const int blk = w - t * blocks_per_row;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c0 = blk * 128 + lane * 4;

  const float4 acc = Glm5NextMoeGroupedCombine4(topk_weights_txk, row_of_tk, out_down, shared_out_txh, t, top_k, H, c0);
  float* dst = out_txh + static_cast<size_t>(t) * H + c0;
  dst[0] = acc.x;
  dst[1] = acc.y;
  dst[2] = acc.z;
  dst[3] = acc.w;
}

inline constexpr int kGlm5NextWideRows = 32;  // gpu_wide_rows.h
template <bool Stream>
void LaunchGlm5NextPackedRowsK6(const Glm5NextLinearRef&, const __half* xh_packed, float* dst, int out_stride, int rows, hipStream_t);

// ---------------------------------------------------------------------------
// 4. Unified zero-sync EXL3 / dense host launcher (WMMA prefill + direct GEMV)
// ---------------------------------------------------------------------------

// Extended zero-sync EXL3 / dense launcher with optional FP16 activation IO for K=6 prefill (gated off under CRUCIBLE_EXACT=1!).
inline void LaunchGlm5NextLinearEx(const Glm5NextLinearRef& lin, const void* d_src_v, int n_tokens, int out_stride,
                                   void* d_dst_v, Glm5NextExl3Scratch& sc, hipStream_t stream = nullptr,
                                   bool exact_decode = false, bool src_is_f16 = false, bool dst_is_f16 = false,
                                   Glm5NextGatePack gate_pack = {}) {
  if (gate_pack.gate && (!src_is_f16 || !lin.suh)) {
    throw std::invalid_argument("glm5_next: KDA gate packing requires FP16 input and EXL3 scales");
  }
  if (!lin.IsValid() || !d_src_v || !d_dst_v || n_tokens <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("glm5_next: invalid LaunchGlm5NextLinear arguments");
  }
  if ((src_is_f16 || dst_is_f16) &&
      (exact_decode || !lin.IsExl3() || lin.k != 6 || sc.exl3_r < 16 || sc.xh_packed == nullptr)) {
    throw std::invalid_argument("glm5_next: FP16 linear I/O requires non-exact K=6 EXL3 prefill with xh_packed");
  }
  const float* d_src = reinterpret_cast<const float*>(d_src_v);
  float* d_dst = reinterpret_cast<float*>(d_dst_v);
  if (!lin.IsExl3()) {
    if (lin.IsDenseF16()) {
      if (out_stride == lin.out_dim) {
        LaunchGlm5NextLinearF16Impl(lin.dense_w_f16, lin.bias, d_src, n_tokens, lin.out_dim, lin.in_dim, d_dst, stream,
                                    exact_decode || crucible::NumericsExact());
      } else {
        for (int t = 0; t < n_tokens; ++t) {
          LaunchGlm5NextLinearF16Impl(lin.dense_w_f16, lin.bias, d_src + static_cast<size_t>(t) * lin.in_dim, 1,
                                      lin.out_dim, lin.in_dim, d_dst + static_cast<size_t>(t) * out_stride, stream,
                                      true);
        }
      }
      HIP_OK(hipGetLastError());
      return;
    }
    const dim3 grid(static_cast<unsigned>((lin.out_dim + 7) / 8), static_cast<unsigned>(n_tokens));
    if (out_stride == lin.out_dim) {
      hipLaunchKernelGGL(Glm5NextLinearBiasKernel, grid, dim3(256), 0, stream,
                         lin.dense_w, lin.bias, d_src, n_tokens, lin.out_dim, lin.in_dim, d_dst);
    } else {
      for (int t = 0; t < n_tokens; ++t) {
        hipLaunchKernelGGL(Glm5NextLinearBiasKernel, dim3(static_cast<unsigned>((lin.out_dim + 7) / 8), 1), dim3(256), 0,
                           stream, lin.dense_w, lin.bias, d_src + static_cast<size_t>(t) * lin.in_dim, 1, lin.out_dim,
                           lin.in_dim, d_dst + static_cast<size_t>(t) * out_stride);
      }
    }
    HIP_OK(hipGetLastError());
    return;
  }

  if (!crucible::LoadableExpertK(lin.k) || !lin.suh || !lin.svh) {
    throw std::invalid_argument("glm5_next: EXL3 linear requires loadable K and non-null suh/svh");
  }
  if ((lin.in_dim % 128) != 0 || (lin.out_dim % 128) != 0) {
    throw std::invalid_argument("glm5_next: EXL3 linear requires I and O multiples of 128");
  }
  if (static_cast<size_t>(lin.in_dim) > sc.max_in_io || static_cast<size_t>(lin.out_dim) > sc.max_io ||
      sc.partial_elems < static_cast<size_t>(lin.out_dim) || sc.exl3_r < 1) {
    throw std::invalid_argument("glm5_next: EXL3 linear exceeds scratch capacity");
  }

  const int a_blocks = lin.in_dim / 16;
  const int n_in_blocks = lin.in_dim / 128;
  const int n_out_groups = lin.out_dim / 128;
  const bool is_half = crucible::HalfDecodeK(lin.k);
  const bool wmma_k_std = (lin.k >= 2 && lin.k <= 6);
  const bool wmma_k_wide = (lin.k == 7 || lin.k == 8 || lin.k == 25 || lin.k == 35);
  const int max_partial_rows = std::max(1, static_cast<int>(sc.partial_elems / static_cast<size_t>(lin.out_dim)));
  const int max_chunk = std::min(sc.exl3_r, max_partial_rows);

  // All chunks execute strictly in-order on the same HIP stream with ZERO host synchronization!
  for (int r0 = 0; r0 < n_tokens;) {
    const int rem = n_tokens - r0;
    const float* src_r = d_src + static_cast<size_t>(r0) * static_cast<size_t>(lin.in_dim);
    float* dst_r = d_dst + static_cast<size_t>(r0) * static_cast<size_t>(out_stride);

    // Choose K-split factor S in {1, 2, 4}: S=4 for small-O (<= 32 grps), S=2 for medium-O (<= 128 grps), S=1 for large-O.
    auto pick_split = [&](int rows) -> int {
      const size_t base_elems = CheckedMulBytes(static_cast<size_t>(rows), static_cast<size_t>(lin.out_dim));
      if (n_out_groups <= 32 && (a_blocks % 4) == 0 && (a_blocks / 4) >= 32 && ((a_blocks / 4) % 8) == 0 &&
          sc.partial_elems >= 4u * base_elems) {
        return 4;
      }
      if (n_out_groups <= 128 && (a_blocks % 2) == 0 && ((a_blocks / 2) % 8) == 0 &&
          sc.partial_elems >= 2u * base_elems) {
        return 2;
      }
      return 1;
    };
    const int s4 = pick_split(4);
    const int s3 = pick_split(3);
    const int s2 = pick_split(2);
    const size_t lds_4s = CheckedMulBytes(static_cast<size_t>(4) * static_cast<size_t>(a_blocks / s4) * 8u, sizeof(uint32_t));
    const size_t lds_3s = CheckedMulBytes(static_cast<size_t>(3) * static_cast<size_t>(a_blocks / s3) * 8u, sizeof(uint32_t));
    const size_t lds_2s = CheckedMulBytes(static_cast<size_t>(2) * static_cast<size_t>(a_blocks / s2) * 8u, sizeof(uint32_t));

    // MALL-resident 16 MiB strip FP16 WMMA prefill for ALL K=6 large prefill matrices (chunk >= 512, bias == nullptr):
    // Decodes each strip (<= 16 MiB FP16 < 32 MiB MALL!) ONCE via GemmDecodeCopyKernel<6, false> and immediately consumes
    // from MALL via HalfGemmOutKernel<1> (or Glm5NextHalfGemmOutF16Kernel when dst_is_f16). Zero DRAM copy spill!
    // Shorter chunks run Glm5NextExl3PrefillK6PipelineKernel. Glm5NextExl3PrefillK6Out128W4Kernel runs the longer
    // chunks of biased matrices.
    const bool f16_io = (src_is_f16 || dst_is_f16);
    if (!exact_decode && (rem >= 16 || f16_io) && sc.exl3_r >= 16 && lin.k == 6 && sc.xh_packed != nullptr) {
      const size_t xhp_elems =
          (sc.xh_packed_elems > 0u) ? sc.xh_packed_elems : (static_cast<size_t>(sc.exl3_r) * sc.max_in_io);
      const int k6_cap = std::max(sc.exl3_r, static_cast<int>(xhp_elems / static_cast<size_t>(lin.in_dim)));
      const int chunk = std::min(rem, k6_cap);
      const int in_waves = chunk * n_in_blocks;
      if (gate_pack.gate) {
        const size_t start = static_cast<size_t>(r0) * lin.in_dim;
        Glm5NextGatePack part = gate_pack;
        part.gate += start;
        hipLaunchKernelGGL(Glm5NextGatePackKernel, dim3(n_in_blocks, (chunk + 3) / 4), dim3(128), 0, stream,
                           static_cast<const __half*>(d_src_v) + start, lin.suh, sc.xh_packed, chunk, lin.in_dim, part);
      } else if (src_is_f16) {
        const __half* src_h =
            reinterpret_cast<const __half*>(d_src_v) + static_cast<size_t>(r0) * static_cast<size_t>(lin.in_dim);
        hipLaunchKernelGGL(Glm5NextExl3InPackedF16Kernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                           stream, src_h, lin.suh, sc.xh_packed, chunk, lin.in_dim);
      } else if (chunk >= 512 && lin.in_dim == 16384) {
        hipLaunchKernelGGL(Glm5NextFloatPackKernel, dim3(n_in_blocks, (chunk + 7) / 8), dim3(256), 0, stream,
                           src_r, lin.suh, sc.xh_packed, chunk, lin.in_dim);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                           stream, src_r, lin.suh, sc.xh_packed, chunk, lin.in_dim);
      }

      const size_t mat_elems = CheckedMulBytes(static_cast<size_t>(lin.in_dim), static_cast<size_t>(lin.out_dim));
      const bool half_amortized =
          !crucible::NumericsExact() || (mat_elems <= 68000000u && chunk >= 512) || (chunk >= 3072);
      const int o_strip = ComputeGlm5NextHalfCopyStripCols(lin.in_dim, lin.out_dim, sc.half_copy_elems);
      const int max_strip_items = (o_strip >= 128) ? ((o_strip / 128) * ((chunk + 127) / 128)) : 0;
      const bool use_half_path =
          (half_amortized && chunk >= 512 && lin.bias == nullptr && sc.half_copy != nullptr &&
           sc.half_desc != nullptr && o_strip >= 128 && max_strip_items > 0 &&
           max_strip_items <= sc.half_desc_max_items);
      void* dst_chunk_v = dst_is_f16
                              ? static_cast<void*>(reinterpret_cast<__half*>(d_dst_v) +
                                                   static_cast<size_t>(r0) * static_cast<size_t>(out_stride))
                              : static_cast<void*>(dst_r);
      if (use_half_path) {
        const int A_t = lin.in_dim / 16;
        auto* desc_base = reinterpret_cast<uint8_t*>(sc.half_desc);
        auto* d_lin = reinterpret_cast<crucible::LinJob*>(desc_base);
        auto* d_job = reinterpret_cast<crucible::HalfGemmJob*>(desc_base + 1024u);
        auto* d_items = reinterpret_cast<crucible::Exl3GemmItem*>(desc_base + 2048u);
        for (int o0 = 0; o0 < lin.out_dim; o0 += o_strip) {
          const int cur_o = std::min(o_strip, lin.out_dim - o0);
          const int NB_s = cur_o / 16;
          const uint32_t* strip_tiles =
              lin.tiles + static_cast<size_t>(o0 / 16) * static_cast<size_t>(A_t) * 48u;
          const unsigned dec_blocks =
              static_cast<unsigned>((static_cast<size_t>(A_t) * static_cast<size_t>(NB_s) + 7u) / 8u);
          hipLaunchKernelGGL((crucible::GemmDecodeCopyKernel<6, false>), dim3(dec_blocks), dim3(256), 0, stream,
                             strip_tiles, sc.half_copy, A_t, NB_s, 0);

          const int n_strip_items = (cur_o / 128) * ((chunk + 127) / 128);
          const int half_g = crucible::HalfGroupFor(cur_o);
          float* dst_strip_p = dst_is_f16
                                   ? reinterpret_cast<float*>(reinterpret_cast<__half*>(dst_chunk_v) + o0)
                                   : (dst_r + o0);
          hipLaunchKernelGGL(Glm5NextBuildHalfGemmDescKernel,
                             dim3(static_cast<unsigned>((n_strip_items + 255) / 256)), dim3(256), 0, stream,
                             sc.xh_packed, sc.half_copy, lin.svh + o0, dst_strip_p, lin.in_dim, cur_o, chunk,
                             out_stride, half_g, d_lin, d_job, d_items);
          if (dst_is_f16) {
            hipLaunchKernelGGL(Glm5NextHalfGemmOutF16Kernel, dim3(static_cast<unsigned>(n_strip_items)), dim3(128), 0,
                               stream, d_lin, d_job, d_items, n_strip_items);
          } else {
            hipLaunchKernelGGL((crucible::HalfGemmOutKernel<1>), dim3(static_cast<unsigned>(n_strip_items)), dim3(128),
                               0, stream, d_lin, d_job, d_items, n_strip_items);
          }
        }
      } else if (chunk < 512) {
        const int span = chunk <= 64 ? 64 : 128;
        const dim3 grid(static_cast<unsigned>((chunk + span - 1) / span), static_cast<unsigned>(lin.out_dim / 128));
        auto project = [&]<int RowSpan, bool HalfOut>() {
          hipLaunchKernelGGL((Glm5NextExl3PrefillK6PipelineKernel<RowSpan, HalfOut>), grid, dim3(256), 0, stream,
                             lin.tiles, sc.xh_packed, lin.svh, lin.bias, dst_chunk_v, lin.in_dim, lin.out_dim,
                             out_stride, chunk);
        };
        if (span == 64) dst_is_f16 ? project.template operator()<64, true>() : project.template operator()<64, false>();
        else dst_is_f16 ? project.template operator()<128, true>() : project.template operator()<128, false>();
      } else {
        const dim3 gemm_grid(static_cast<unsigned>((chunk + 127) / 128), static_cast<unsigned>(lin.out_dim / 128));
        if (dst_is_f16) {
          hipLaunchKernelGGL(Glm5NextExl3PrefillK6Out128W4Kernel<true>, gemm_grid, dim3(128), 0, stream,
                             lin.tiles, sc.xh_packed, lin.svh, lin.bias, dst_chunk_v, lin.in_dim, lin.out_dim,
                             out_stride, chunk);
        } else {
          hipLaunchKernelGGL(Glm5NextExl3PrefillK6Out128W4Kernel<false>, gemm_grid, dim3(128), 0, stream,
                             lin.tiles, sc.xh_packed, lin.svh, lin.bias, dst_chunk_v, lin.in_dim, lin.out_dim,
                             out_stride, chunk);
        }
      }
      HIP_OK(hipGetLastError());
      r0 += chunk;
      continue;
    }

    // Use Wave32 WMMA prefill/GEMM for:
    //   (a) T >= 16 prefill chunks when !exact_decode (full 16x16x16 tensor-core throughput), OR
    //   (b) multi-row decode whenever even K-split GEMV input LDS would exceed 48 KiB.
    const bool use_wmma_prefill = (!exact_decode && rem >= 16 && max_chunk >= 16 && (wmma_k_std || wmma_k_wide));
    const bool use_wmma_wide_decode =
        (rem >= 2 && max_chunk >= 2 && lds_2s > 49152 && (wmma_k_std || wmma_k_wide));
    if (use_wmma_prefill || use_wmma_wide_decode) {
      const int chunk = std::min(rem, max_chunk);
      const int in_waves = chunk * n_in_blocks;
      hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                         stream, src_r, lin.suh, sc.xh, chunk, lin.in_dim);

      const dim3 gemm_grid(static_cast<unsigned>(lin.out_dim / 64), static_cast<unsigned>((chunk + 31) / 32));
      if (wmma_k_std) {
        hipLaunchKernelGGL(Glm5NextExl3PrefillGemmKernel, gemm_grid, dim3(128), 0, stream,
                           lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, chunk, lin.k);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3PrefillGemmWideKernel, gemm_grid, dim3(128), 0, stream,
                           lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, chunk, lin.k);
      }

      const int out_waves = chunk * n_out_groups;
      hipLaunchKernelGGL(Glm5NextExl3OutDirectKernel, dim3(static_cast<unsigned>((out_waves + 7) / 8)), dim3(256), 0,
                         stream, sc.partial, lin.svh, lin.bias, dst_r, chunk, lin.out_dim, out_stride, 1);
      HIP_OK(hipGetLastError());
      r0 += chunk;
      continue;
    }

    // The streaming body processes four K tiles at a time. The split must match AR.
    // Enforces split_s == pick_split(1) so R=5..16 matches R=1 bit-for-bit while reading weights ONCE!
    const int s1 = pick_split(1);
    if (!is_half && rem >= 5 && sc.done != nullptr && ((a_blocks / s1) & 7) == 0 && max_chunk >= 5) {
      // One K=6 WMMA pass reads the weights once for up to 32 rows. The other kernels stop at 16 rows.
      const int wide_cap = std::min({rem, kGlm5NextWideRows, max_chunk});
      const bool wide = lin.k == 6 && n_out_groups >= 4 && pick_split(wide_cap) == s1 && !crucible::NumericsExact() &&
                        sc.xh_packed != nullptr && size_t(wide_cap) * size_t(lin.in_dim) <= sc.xh_packed_elems;
      const int stream_cap = wide ? wide_cap : std::min(wide_cap, 16);
      if (stream_cap >= 5 && pick_split(stream_cap) == s1) {
        const int in_waves = stream_cap * n_in_blocks;
        if ((lin.k == 4 || lin.k == 5 || lin.k == 6) && !crucible::NumericsExact() && sc.xh_packed != nullptr &&
            ((lin.k == 6 && n_out_groups >= 4) || n_out_groups >= 32) && ((a_blocks & 3) == 0) &&
            static_cast<size_t>(stream_cap) * static_cast<size_t>(lin.in_dim) <= sc.xh_packed_elems) {
          hipLaunchKernelGGL(Glm5NextExl3InPackedKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                             stream, src_r, lin.suh, sc.xh_packed, stream_cap, lin.in_dim);
          // A tail of a longer prefill reuses the full projection, even if
          // the final dispatch fits in a single wave tile.
          auto project = [&]<bool Stream>() {
            if (lin.k == 6) {
              LaunchGlm5NextPackedRowsK6<Stream>(lin, sc.xh_packed, dst_r, out_stride, stream_cap, stream);
            } else if (lin.k == 5) {
              hipLaunchKernelGGL((Glm5NextExl3DecodeWmmaKernel<5, Stream>), dim3(static_cast<unsigned>(n_out_groups)), dim3(256), 0,
                                 stream, lin.tiles, sc.xh_packed, lin.svh, lin.bias, dst_r,
                                 lin.in_dim, lin.out_dim, out_stride, stream_cap);
            } else {
              hipLaunchKernelGGL((Glm5NextExl3DecodeWmmaKernel<4, Stream>), dim3(static_cast<unsigned>(n_out_groups)), dim3(256), 0,
                                 stream, lin.tiles, sc.xh_packed, lin.svh, lin.bias, dst_r,
                                 lin.in_dim, lin.out_dim, out_stride, stream_cap);
            }
          };
          if (n_tokens == stream_cap) project.template operator()<true>();
          else project.template operator()<false>();
          HIP_OK(hipGetLastError());
          r0 += stream_cap;
          continue;
        }
        hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                           stream, src_r, lin.suh, sc.xh, stream_cap, lin.in_dim);
        const dim3 sgrid(static_cast<unsigned>(n_out_groups), static_cast<unsigned>(s1));
        if (stream_cap <= 8) {
          hipLaunchKernelGGL(Glm5NextExl3StreamGemvKernel<8>, sgrid, dim3(256), 0, stream,
                             lin.tiles, lin.svh, lin.bias, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, s1, stream_cap);
        } else if (stream_cap <= 12) {
          hipLaunchKernelGGL(Glm5NextExl3StreamGemvKernel<12>, sgrid, dim3(256), 0, stream,
                             lin.tiles, lin.svh, lin.bias, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, s1, stream_cap);
        } else {
          hipLaunchKernelGGL(Glm5NextExl3StreamGemvKernel<16>, sgrid, dim3(256), 0, stream,
                             lin.tiles, lin.svh, lin.bias, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, s1, stream_cap);
        }
        HIP_OK(hipGetLastError());
        r0 += stream_cap;
        continue;
      }
    }

    int chunk = 1;
    int split_s = s1;
    if (rem >= 4 && max_chunk >= 4 && lds_4s <= 49152) {
      chunk = 4;
      split_s = s4;
    } else if (rem == 3 && !is_half && max_chunk >= 3 && lds_3s <= 49152) {
      chunk = 3;
      split_s = s3;
    } else if (rem >= 2 && max_chunk >= 2 && lds_2s <= 49152) {
      chunk = 2;
      split_s = s2;
    }
    const int span = a_blocks / split_s;
    const size_t lds_bytes =
        CheckedMulBytes(static_cast<size_t>(chunk) * static_cast<size_t>(span) * 8u, sizeof(uint32_t));
    if (lds_bytes > 65536) {
      throw std::invalid_argument("glm5_next: EXL3 GEMV input LDS exceeds 64 KiB");
    }

    // Persistent staggered b128 K=6 GEMV for default decode (R=1..4, off under CRUCIBLE_EXACT=1).
    // Split stag_s depends only on (I, O) so R=1..4 share identical FP32 reduction order (bit-exact AR == MTP-3).
    // Requires sc.xh_packed != nullptr so minimal-scratch StreamGemv parity harnesses keep StreamGemv == R=1 order.
    if (!crucible::NumericsExact() && lin.k == 6 && sc.xh_packed != nullptr && max_chunk >= chunk &&
        (sc.done != nullptr || (lin.in_dim <= 4096 && n_out_groups >= 24))) {
      int stag_s = 1;
      if (lin.in_dim > 8192) {
        stag_s = 4;
      } else if (lin.in_dim > 4096) {
        stag_s = 2;
      } else if (n_out_groups < 12 && (a_blocks % 4) == 0 && ((a_blocks / 4) & 7) == 0) {
        stag_s = 4;
      } else if (n_out_groups < 24 && (a_blocks % 2) == 0 && ((a_blocks / 2) & 7) == 0) {
        stag_s = 2;
      }
      const int stag_span = (a_blocks % stag_s == 0) ? (a_blocks / stag_s) : 0;
      const size_t stag_lds =
          CheckedMulBytes(static_cast<size_t>(chunk) * static_cast<size_t>(stag_span) * 8u, sizeof(uint32_t));
      const size_t stag_part_need =
          (stag_s > 1) ? CheckedMulBytes(static_cast<size_t>(stag_s) * static_cast<size_t>(chunk),
                                         static_cast<size_t>(lin.out_dim))
                       : 0u;
      if (stag_span >= 8 && ((stag_span & 7) == 0) && stag_lds <= 32768u &&
          (stag_s == 1 || (sc.done != nullptr && sc.partial_elems >= stag_part_need))) {
        const int in_waves = chunk * n_in_blocks;
        hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                           stream, src_r, lin.suh, sc.xh, chunk, lin.in_dim);
        const unsigned sgrid = static_cast<unsigned>(std::min(40, n_out_groups * stag_s));
        // A one-row tail of a multi-pass projection still reuses the weights.
        auto launch = [&]<int Rows, bool Stream>() {
          hipLaunchKernelGGL((Glm5NextExl3StagB128K6Kernel<Rows, Stream>), dim3(sgrid), dim3(256), stag_lds, stream,
                             lin.tiles, lin.svh, lin.bias, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, stag_s);
        };
        auto project = [&]<int Rows>() {
          if (n_tokens == Rows) launch.template operator()<Rows, true>();
          else launch.template operator()<Rows, false>();
        };
        if (chunk == 4) project.template operator()<4>();
        else if (chunk == 3) project.template operator()<3>();
        else if (chunk == 2) project.template operator()<2>();
        else project.template operator()<1>();
        HIP_OK(hipGetLastError());
        r0 += chunk;
        continue;
      }
    }

    const dim3 gemv_grid(static_cast<unsigned>(n_out_groups), static_cast<unsigned>(split_s));
    if (!is_half && ((span & 7) == 0) && sc.done != nullptr) {
      if (n_out_groups <= 32 && lin.in_dim <= 4096) {
        // Small-O (<= 4096) & I <= 4096: single-launch fused In + GEMV + atomic Out (fuses shared.down, mla.idx_wq_b!).
        if (chunk == 4) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<4, true>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else if (chunk == 3) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<3, true>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else if (chunk == 2) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<2, true>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<1, true>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        }
      } else {
        // Large-O (> 4096, e.g. qkv_proj, q_b_proj, dense.gate/up, lm_head): compute WHT128 ONCE in InDirect,
        // then fuse GEMV + Out in one launch (avoids repeating WHT128 across 96..1210 blocks!).
        const int in_waves = chunk * n_in_blocks;
        hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                           stream, src_r, lin.suh, sc.xh, chunk, lin.in_dim);
        if (chunk == 4) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<4, false>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else if (chunk == 3) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<3, false>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else if (chunk == 2) {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<2, false>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        } else {
          hipLaunchKernelGGL((Glm5NextExl3FusedGemvKernel<1, false>), gemv_grid, dim3(256), lds_bytes, stream,
                             lin.tiles, lin.suh, lin.svh, lin.bias, src_r, sc.xh, sc.partial, sc.done, dst_r,
                             lin.in_dim, lin.out_dim, out_stride, lin.k, split_s);
        }
      }
      HIP_OK(hipGetLastError());
      r0 += chunk;
      continue;
    }

    const int in_waves = chunk * n_in_blocks;
    hipLaunchKernelGGL(Glm5NextExl3InDirectKernel, dim3(static_cast<unsigned>((in_waves + 7) / 8)), dim3(256), 0,
                       stream, src_r, lin.suh, sc.xh, chunk, lin.in_dim);
    if (is_half) {
      if (chunk == 4) {
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<4>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      } else if (chunk == 2) {
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<2>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvDirectKernel<1>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      }
    } else {
      if (chunk == 4) {
        hipLaunchKernelGGL(Glm5NextExl3GemvDirectKernel<4>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      } else if (chunk == 2) {
        hipLaunchKernelGGL(Glm5NextExl3GemvDirectKernel<2>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3GemvDirectKernel<1>, gemv_grid, dim3(256),
                           lds_bytes, stream, lin.tiles, sc.xh, sc.partial, lin.in_dim, lin.out_dim, lin.k, split_s);
      }
    }
    const int out_waves = chunk * n_out_groups;
    hipLaunchKernelGGL(Glm5NextExl3OutDirectKernel, dim3(static_cast<unsigned>((out_waves + 7) / 8)), dim3(256), 0,
                       stream, sc.partial, lin.svh, lin.bias, dst_r, chunk, lin.out_dim, out_stride, split_s);
    HIP_OK(hipGetLastError());
    r0 += chunk;
  }
}

inline void LaunchGlm5NextLinear(const Glm5NextLinearRef& lin, const float* d_src, int n_tokens, int out_stride,
                                 float* d_dst, Glm5NextExl3Scratch& sc, hipStream_t stream = nullptr,
                                 bool exact_decode = false) {
  LaunchGlm5NextLinearEx(lin, d_src, n_tokens, out_stride, d_dst, sc, stream, exact_decode, false, false);
}

}  // namespace crucible::glm5next
#include "gpu_wide_rows.h"
