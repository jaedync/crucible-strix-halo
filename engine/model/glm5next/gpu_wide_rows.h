// K=6 projections of a decode pass with 17 to 32 rows. One pass reads the weights once for two WMMA row tiles.
// The kernels keep the tile order of the 16-row kernels, so the bits of a row are the same for both.
#pragma once

#include "gpu_exl3_kernels.h"

namespace crucible::glm5next {

// Glm5NextExl3StagDecodeWmmaK6Kernel for two row tiles (I > 4096). Grid: min(40, O/128), Block: 256.
template <bool Stream>
__global__ void __launch_bounds__(256) Glm5NextExl3StagWideK6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int RM = kGlm5NextWideRows / 16;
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
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
  }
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

    crucible::GemmH16 activations[kPf][RM];
    uint32_t ring[kPf][3];
    const int a0 = s_at(0) << 2;
#pragma unroll
    for (int f = 0; f < kPf; ++f) {
#pragma unroll
      for (int r = 0; r < RM; ++r) activations[f][r] = crucible::GemmAFragment<false>(xrs, xo[r], a0 + f, nullptr, 0, astep);
      const int so = (a0 + f) * kT * 4;
      ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, kCache);
      ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, kCache);
      ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so, kCache);
    }

    crucible::GemmF8 acc[RM] = {};
    for (int s = 0; s < n_steps; ++s) {
      const int an = (s + 1 < n_steps) ? (s_at(s + 1) << 2) : -1;
#pragma unroll
      for (int f = 0; f < kPf; ++f) {
        // Each register loads its next tile after its last use. A copy of the old value would wait for the new load.
        __half2 p[4];
        Glm5NextTileDecodeSched<6>(ring[f][0], ring[f][1], ring[f][2], win.shift, p);
        __builtin_amdgcn_sched_barrier(0);
        if (an >= 0) {
          const int so_next = (an + f) * kT * 4;
          ring[f][0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so_next, kCache);
          ring[f][1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so_next, kCache);
          ring[f][2] = __builtin_amdgcn_raw_buffer_load_b32(rs, o2, so_next, kCache);
        }
        __builtin_amdgcn_sched_barrier(0);
        const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
#pragma unroll
        for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(activations[f][r], bf, acc[r]);
        __builtin_amdgcn_sched_barrier(0);
        if (an >= 0) {
#pragma unroll
          for (int r = 0; r < RM; ++r) activations[f][r] = crucible::GemmAFragment<false>(xrs, xo[r], an + f, nullptr, 0, astep);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    Glm5NextStoreFused128<RM, false, 8>(acc, svh, bias, dst, out_stride, M, 0, b0, stage);
    __syncthreads();
  }
#endif
}

// Glm5NextExl3CoopDecodeWmmaK6Kernel for two row tiles (I <= 4096). Grid: min(40, O/128), Block: 256.
// Each activation register loads its tile of the next chunk after the last use.
template <bool Stream>
__global__ void __launch_bounds__(256) Glm5NextExl3CoopWideK6Kernel(
    const uint32_t* __restrict__ tiles, const __half* __restrict__ xh_packed,
    const __half* __restrict__ svh, const float* __restrict__ bias, float* __restrict__ dst,
    int in_dim, int out_dim, int out_stride, int M) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int RM = kGlm5NextWideRows / 16;
  constexpr int kT = 48;
  constexpr int kChunk = 8;
  constexpr int kChunkBytes = kChunk * kT * 4;
  constexpr int kPad = 132;
  using B128u4 = uint32_t __attribute__((ext_vector_type(4)));
  alignas(16) __shared__ uint32_t s_wt[8 * kChunk * kT];               // 12,288 B
  alignas(16) __shared__ uint32_t s_tr[8 * crucible::kGemmWaveWords];  // 6,144 B (8 * 192 * 4)
  alignas(16) __shared__ float s_red[8][16 * RM][16];                  // 16,384 B
  alignas(16) __shared__ float stage[16 * RM * kPad];                  // 16,896 B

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
  uint32_t xo[RM];
#pragma unroll
  for (int r = 0; r < RM; ++r) {
    const int row = r * 16 + (lane & 15);
    xo[r] = (row < M) ? static_cast<uint32_t>(row * 32) : xbytes;
  }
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
      crucible::GemmF8 acc[RM] = {};
      crucible::GemmH16 activations[kChunk][RM];
      auto load_x = [&](int f, int a) {
#pragma unroll
        for (int r = 0; r < RM; ++r) activations[f][r] = crucible::GemmAFragment<false>(xrs, xo[r], a, nullptr, 0, astep);
      };
      if (w_chunks > 0) {
        load_wt(0);
#pragma unroll
        for (int f = 0; f < kChunk; ++f) load_x(f, w_a0 + f);
      }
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
          const crucible::GemmH16 bf = crucible::GemmBFragment<true>(p, w, lane);
#pragma unroll
          for (int r = 0; r < RM; ++r) acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(activations[f][r], bf, acc[r]);
          __builtin_amdgcn_sched_barrier(0);
          if (c + 1 < w_chunks) load_x(f, a_base + kChunk + f);
          __builtin_amdgcn_sched_barrier(0);
        }
        crucible::GemmWaveSync();
      }
#pragma unroll
      for (int z = 0; z < 8 * RM; ++z) {
        s_red[wave][2 * z + (lane >> 4)][lane & 15] = acc[z >> 3][z & 7];
      }
      __syncthreads();
      for (int i = tid; i < M * 16; i += 256) {
        const int r = i >> 4;
        const int c16 = i & 15;
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) sum += s_red[ww][r][c16];
        stage[r * kPad + col_i * 16 + c16] = sum;
      }
      __syncthreads();
    }
    const int c0 = g * 128 + lane * 4;
    for (int r = wave; r < M; r += 8) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = stage[r * kPad + lane * 4 + i];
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
  }
#endif
}

// The input is packed by Glm5NextExl3InPackedKernel for the same row count.
template <bool Stream>
void LaunchGlm5NextPackedRowsK6(const Glm5NextLinearRef& lin, const __half* xh_packed, float* dst, int out_stride, int rows,
                                hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(std::min(40, lin.out_dim >> 7)));
  const int a_blocks = lin.in_dim >> 4;
  const bool coop = lin.in_dim <= 4096 && (a_blocks & 7) == 0 && a_blocks >= 64;
  auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, grid, dim3(256), 0, stream, lin.tiles, xh_packed, lin.svh, lin.bias, dst, lin.in_dim,
                       lin.out_dim, out_stride, rows);
  };
  if (rows <= 16) {
    if (coop) launch(Glm5NextExl3CoopDecodeWmmaK6Kernel<Stream>);
    else launch(Glm5NextExl3StagDecodeWmmaK6Kernel<Stream>);
  } else {
    if (coop) launch(Glm5NextExl3CoopWideK6Kernel<Stream>);
    else launch(Glm5NextExl3StagWideK6Kernel<Stream>);
  }
}

}  // namespace crucible::glm5next
