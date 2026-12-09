// Wave32 gfx1151 EXL3 mul1 linear reuse kernels for glm5_next (K=2..8 + half-integer K2.5/K3.5 routed experts).
// Reuses engine/exl3/exl3.h and engine/exl3/kernels/ (LaneWindow, DecodeLane, Wht128, LinInLane, LinWriteBlock)
// with zero duplicated codebook/dequant math and SCRATCH=0.
#pragma once

#include "../../exl3/exl3.h"
#include "../../gfx1151/common.h"
#include "arena_plan.h"
#include "gpu_moe_kernels.h"
#include "gpu_state.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace crucible::glm5next {

// Half-integer (K=25 => K2.5, K=35 => K3.5) EXL3 mul1 GEMV body reusing crucible::LaneWindow<K>,
// crucible::DecodeLane<K, kMulTrue16, kCbMul1>, crucible::StreamRsrc, and crucible::Dot2.
template <int K, int R>
__device__ __forceinline__ void Glm5NextExl3HalfGemvBody(const crucible::LinJob& job, const crucible::GemvItem& item,
                                                         uint32_t* xs) {
  static_assert(crucible::IsHalfK(K));
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const crucible::LaneWindow<K> win(lane);
  const int q = lane & 3;
  constexpr int T = crucible::TileDwords(K);
  const int A = job.I >> 4;
  const int span = A / job.S;
  const int a0 = item.s * span;

  const uint32_t* xg = reinterpret_cast<const uint32_t*>(job.xh);
  for (int i = static_cast<int>(threadIdx.x); i < R * span * 8; i += static_cast<int>(blockDim.x)) {
    const int r = i / (span * 8);
    const int o = i - r * (span * 8);
    xs[i] = xg[static_cast<size_t>(r) * A * 8 + a0 * 8 + o];
  }
  __syncthreads();

  if (wave < item.nb) {
    const int b = item.b0 + wave;
    const __amdgpu_buffer_rsrc_t rs =
        crucible::StreamRsrc(job.tiles + (static_cast<size_t>(b) * A + a0) * T,
                             static_cast<uint32_t>(static_cast<size_t>(span) * T * 4));
    const int o0 = 4 * win.d0;
    const int o1 = 4 * ((win.d0 + 1) % T);
    const int o2 = 4 * ((win.d0 + 2) % T);

    float acc[R][2];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r][0] = acc[r][1] = 0.0f;

    for (int a = 0; a < span; ++a) {
      const int so = a * T * 4;
      const uint32_t w0 = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 0);
      const uint32_t w1 = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 0);
      const uint32_t w2 = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, 0);
      __half2 P[4];
      crucible::DecodeLane<K, crucible::kMulMode, crucible::kCbMul1>(w0, w1, w2, win.shift, P);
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

__global__ void __launch_bounds__(256) Glm5NextExl3InKernel(
    const crucible::LinJob* __restrict__ jobs, const crucible::XfItem* __restrict__ items, int n) {
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= n) return;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const crucible::XfItem it = items[w];
  const crucible::LinJob& j = jobs[it.job];
  if (j.K == 0) return;
  const int c0 = it.blk * 128 + lane * 4;
  const float* s = j.src + static_cast<size_t>(it.r) * static_cast<size_t>(j.lds) + c0;
  __half scale_in[4];
  crucible::LinScaleLane(j.suh, c0, scale_in);
  float v[4];
  crucible::LinInLane(s, scale_in, v);
  __half* d = j.xh + static_cast<size_t>(it.r) * static_cast<size_t>(j.I) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
}

template <int R>
__global__ void __launch_bounds__(256) Glm5NextExl3GemvKernel(
    const crucible::LinJob* __restrict__ jobs, const crucible::GemvItem* __restrict__ items, int n) {
  extern __shared__ uint32_t xs[];
  for (int it = static_cast<int>(blockIdx.x); it < n; it += static_cast<int>(gridDim.x)) {
    const crucible::GemvItem item = items[it];
    const crucible::LinJob& job = jobs[item.job];
    const int K = __builtin_amdgcn_readfirstlane(job.K);
    crucible::DispatchLinBaseline<R, 0, crucible::kMaxWideDecodeK>(K, job, item, xs);
  }
}

template <int R>
__global__ void __launch_bounds__(256) Glm5NextExl3HalfGemvKernel(
    const crucible::LinJob* __restrict__ jobs, const crucible::GemvItem* __restrict__ items, int n) {
  extern __shared__ uint32_t xs[];
  for (int it = static_cast<int>(blockIdx.x); it < n; it += static_cast<int>(gridDim.x)) {
    const crucible::GemvItem item = items[it];
    const crucible::LinJob& job = jobs[item.job];
    const int K = __builtin_amdgcn_readfirstlane(job.K);
    if (K == 25) {
      Glm5NextExl3HalfGemvBody<25, R>(job, item, xs);
    } else if (K == 35) {
      Glm5NextExl3HalfGemvBody<35, R>(job, item, xs);
    }
  }
}

__global__ void __launch_bounds__(256) Glm5NextExl3OutKernel(
    const crucible::LinJob* __restrict__ jobs, const crucible::XfItem* __restrict__ items,
    const float* __restrict__ bias, int n) {
  const int w = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  if (w >= n) return;
  const crucible::XfItem it = items[w];
  const crucible::LinJob& j = jobs[it.job];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  float v[4];
  crucible::LinOutBlock(j, it.r, it.blk, v);
  const int c0 = it.blk * 128 + lane * 4;
  float* d = j.dst + static_cast<size_t>(it.r) * static_cast<size_t>(j.ldd) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = bias ? (v[i] + bias[c0 + i]) : v[i];
}

// Dispatches one EXL3 mul1 (K=2..8 or K2.5/K3.5) OR dense FP32 linear projection for n_tokens rows.
inline void LaunchGlm5NextLinear(const Glm5NextLinearRef& lin, const float* d_src, int n_tokens, int out_stride,
                                 float* d_dst, Glm5NextExl3Scratch& sc, hipStream_t stream = nullptr) {
  if (!lin.IsValid() || !d_src || !d_dst || n_tokens <= 0 || out_stride < lin.out_dim) {
    throw std::invalid_argument("glm5_next: invalid LaunchGlm5NextLinear arguments");
  }
  if (!lin.IsExl3()) {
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
  if (static_cast<size_t>(lin.in_dim) > sc.max_io || static_cast<size_t>(lin.out_dim) > sc.max_io || sc.exl3_r < 1) {
    throw std::invalid_argument("glm5_next: EXL3 linear exceeds scratch capacity");
  }

  const int a_blocks = lin.in_dim / 16;
  const int b_blocks = lin.out_dim / 16;
  const int n_out_groups = b_blocks / 8;
  const bool is_half = crucible::HalfDecodeK(lin.k);

  for (int r0 = 0; r0 < n_tokens;) {
    const int rem = n_tokens - r0;
    const size_t lds_4 = CheckedMulBytes(static_cast<size_t>(4) * static_cast<size_t>(lin.in_dim), sizeof(__half));
    const int chunk = (rem >= 4 && sc.exl3_r >= 4 && lds_4 <= 49152) ? 4 : 1;
    const size_t lds_bytes =
        CheckedMulBytes(static_cast<size_t>(chunk) * static_cast<size_t>(a_blocks) * 8u, sizeof(uint32_t));
    if (lds_bytes > 65536) {
      throw std::invalid_argument("glm5_next: EXL3 GEMV input LDS exceeds 64 KiB");
    }

    crucible::LinJob job{};
    job.tiles = lin.tiles;
    job.suh = lin.suh;
    job.svh = lin.svh;
    job.src = d_src + static_cast<size_t>(r0) * static_cast<size_t>(lin.in_dim);
    job.xh = sc.xh;
    job.partial = sc.partial;
    job.dst = d_dst + static_cast<size_t>(r0) * static_cast<size_t>(out_stride);
    job.aux = nullptr;
    job.done = sc.done;
    job.cache_policy = 0;
    job.I = lin.in_dim;
    job.O = lin.out_dim;
    job.K = lin.k;
    job.S = 1;
    job.R = chunk;
    job.lds = lin.in_dim;
    job.ldd = out_stride;
    job.epi = crucible::kEpiStore;

    std::vector<crucible::XfItem> in_items;
    in_items.reserve(static_cast<size_t>(chunk * (lin.in_dim / 128)));
    for (int r = 0; r < chunk; ++r) {
      for (int blk = 0; blk < lin.in_dim / 128; ++blk) in_items.push_back({0, r, blk});
    }
    std::vector<crucible::GemvItem> g_items;
    g_items.reserve(static_cast<size_t>(n_out_groups));
    for (int g = 0; g < n_out_groups; ++g) g_items.push_back({0, 0, g * 8, 8});
    std::vector<crucible::XfItem> out_items;
    out_items.reserve(static_cast<size_t>(chunk * n_out_groups));
    for (int r = 0; r < chunk; ++r) {
      for (int blk = 0; blk < n_out_groups; ++blk) out_items.push_back({0, r, blk});
    }

    HIP_OK(hipMemcpyAsync(sc.jobs, &job, sizeof(job), hipMemcpyHostToDevice, stream));
    HIP_OK(hipMemcpyAsync(sc.in_xf, in_items.data(), in_items.size() * sizeof(crucible::XfItem), hipMemcpyHostToDevice,
                          stream));
    HIP_OK(hipMemcpyAsync(sc.items, g_items.data(), g_items.size() * sizeof(crucible::GemvItem), hipMemcpyHostToDevice,
                          stream));
    HIP_OK(hipMemcpyAsync(sc.out_xf, out_items.data(), out_items.size() * sizeof(crucible::XfItem), hipMemcpyHostToDevice,
                          stream));

    hipLaunchKernelGGL(Glm5NextExl3InKernel, dim3(static_cast<unsigned>((in_items.size() + 7) / 8)), dim3(256), 0,
                       stream, sc.jobs, sc.in_xf, static_cast<int>(in_items.size()));
    HIP_OK(hipGetLastError());

    if (is_half) {
      if (chunk == 4) {
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvKernel<4>, dim3(static_cast<unsigned>(n_out_groups)), dim3(256),
                           lds_bytes, stream, sc.jobs, sc.items, n_out_groups);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3HalfGemvKernel<1>, dim3(static_cast<unsigned>(n_out_groups)), dim3(256),
                           lds_bytes, stream, sc.jobs, sc.items, n_out_groups);
      }
    } else {
      if (chunk == 4) {
        hipLaunchKernelGGL(Glm5NextExl3GemvKernel<4>, dim3(static_cast<unsigned>(n_out_groups)), dim3(256), lds_bytes,
                           stream, sc.jobs, sc.items, n_out_groups);
      } else {
        hipLaunchKernelGGL(Glm5NextExl3GemvKernel<1>, dim3(static_cast<unsigned>(n_out_groups)), dim3(256), lds_bytes,
                           stream, sc.jobs, sc.items, n_out_groups);
      }
    }
    HIP_OK(hipGetLastError());

    hipLaunchKernelGGL(Glm5NextExl3OutKernel, dim3(static_cast<unsigned>((out_items.size() + 7) / 8)), dim3(256), 0,
                       stream, sc.jobs, sc.out_xf, lin.bias, static_cast<int>(out_items.size()));
    HIP_OK(hipGetLastError());
    HIP_OK(hipStreamSynchronize(stream));
    r0 += chunk;
  }
}

}  // namespace crucible::glm5next
