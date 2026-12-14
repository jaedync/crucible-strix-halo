// Packed expert decode. Preserve the FP32 lane order of the expanded reference.
#pragma once

#include "gpu_arena.h"
#include "gpu_expert_groups.h"
#include "gpu_kernels.h"
#include "../../exl3/exl3.h"

namespace crucible::inkling2 {

// Align the two mantissas to the half mantissa. Exact powers of two adjust the
// exponent biases after widening. This includes the smallest subnormal and -0.
__device__ __forceinline__ float DevE4M3(unsigned b) {
  const unsigned bits = ((b & 128) << 8) | ((b & 127) << 7);
  return (b & 127) == 127 ? __uint_as_float(0x7fc00000u)
                          : __half2float(__ushort_as_half(bits)) * 256.0f;
}

__device__ __forceinline__ float DevE2M1(unsigned b) {
  const unsigned bits = ((b & 8) << 12) | ((b & 7) << 9);
  return __half2float(__ushort_as_half(bits)) * 16384.0f;
}

__device__ __forceinline__ float DevE8M0(unsigned b) {
  // 2^-127 is subnormal in FP32. OCP reserves 255 for NaN.
  return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7fc00000u : b << 23);
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingBlockFpKernel(
    DeviceBlockFp weights, const float* __restrict__ x, const int* __restrict__ ids,
    int top_k, int in, int out, bool down, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (o >= out) return;
  const int slot = blockIdx.y;
  const int e = ids[slot];
  // w13 interleaves gate/up. Map the output row, not the weights.
  const int row = down ? o : (o < out / 2 ? 2 * o : 2 * (o - out / 2) + 1);
  const size_t offset = (size_t(e) * out + row) * in;
  const float* src = x + size_t(down ? slot : slot / top_k) * in;
  const uint8_t* w = weights.values + offset / (Nv ? 2 : 1);
  const uint8_t* scales = weights.scales + offset / (Nv ? 16 : 32);
  const float outer = Nv ? weights.outer[e] : 1.0f;
  float acc = 0;
#pragma unroll 4
  for (int i = lane; i < in; i += 32) {
    float value;
    if constexpr (Nv) {
      const unsigned code = w[i >> 1] >> ((lane & 1) * 4);
      value = (DevE2M1(code) * DevE4M3(scales[i >> 4])) * outer;
    } else {
      value = DevE4M3(w[i]) * DevE8M0(scales[i >> 5]);
    }
    acc += src[i] * value;
  }
  const float sum = crucible::WaveSum(acc);
  if (!lane) y[size_t(slot) * out + o] = sum;
}

// Wave shuffles restore the dense FMA order after each contiguous load.
template <bool Nv, int Rows>
__device__ __forceinline__ void BlockFpTile(
    DeviceBlockFp weights, const float* __restrict__ x, int e, int slot, int src_row,
    int in, int out, bool down, float* __restrict__ y) {
  const int lane = threadIdx.x & 31;
  const int o = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int row = down ? o : (o < out / 2 ? 2 * o : 2 * (o - out / 2) + 1);
  const size_t offset = (size_t(e) * out + row) * in;
  const float* src = x + size_t(src_row) * in;
  const uint8_t* w = weights.values + offset / (Nv ? 2 : 1);
  const uint8_t* scales = weights.scales + offset / (Nv ? 16 : 32);
  const float outer = Nv ? weights.outer[e] : 1.0f;
  float acc[Rows] = {};
#if __clang_major__ >= 24  // Clang 22 cannot unroll the outer tile loop.
#pragma unroll 2
#endif
  for (int i = 0; i < in; i += 128) {
    unsigned codes, lo, hi = 0;
    if constexpr (Nv) {
      codes = reinterpret_cast<const uint16_t*>(w + i / 2)[lane];
      lo = reinterpret_cast<const uint32_t*>(scales + i / 16)[0];
      hi = reinterpret_cast<const uint32_t*>(scales + i / 16)[1];
    } else {
      codes = reinterpret_cast<const uint32_t*>(w + i)[lane];
      lo = reinterpret_cast<const uint32_t*>(scales + i / 32)[0];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned group = __shfl(codes, (lane >> 2) + j * 8);
      float value;
      if constexpr (Nv) {
        const unsigned code = group >> ((lane & 3) * 4);
        const unsigned scale = ((j < 2 ? lo : hi) >> (16 * (j & 1) + 8 * (lane >> 4))) & 255;
        value = (DevE2M1(code) * DevE4M3(scale)) * outer;
      } else {
        const unsigned code = (group >> ((lane & 3) * 8)) & 255;
        value = DevE4M3(code) * DevE8M0((lo >> (8 * j)) & 255);
      }
#pragma unroll
      for (int r = 0; r < Rows; ++r) acc[r] += src[r * in + i + 32 * j + lane] * value;
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const float sum = crucible::WaveSum(acc[r]);
    if (!lane) y[size_t(slot + r) * out + o] = sum;
  }
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingBlockFpTileKernel(
    DeviceBlockFp weights, const float* x, const int* ids, int top_k, int in, int out, bool down, float* y) {
  const int slot = blockIdx.y;
  BlockFpTile<Nv, 1>(weights, x, ids[slot], slot, down ? slot : slot / top_k, in, out, down, y);
}

template <bool Nv>
__global__ void __launch_bounds__(256) InklingGroupedBlockFpKernel(
    DeviceBlockFp weights, const float* x, const ExpertGroup* tasks, int in, int out, bool down, float* y) {
  const auto task = tasks[blockIdx.y];
  const int e = task.expert, r = task.first;
  switch (task.rows) {
    case 8: BlockFpTile<Nv, 8>(weights, x, e, r, r, in, out, down, y); break;
    case 4: BlockFpTile<Nv, 4>(weights, x, e, r, r, in, out, down, y); break;
    case 2: BlockFpTile<Nv, 2>(weights, x, e, r, r, in, out, down, y); break;
    case 1: BlockFpTile<Nv, 1>(weights, x, e, r, r, in, out, down, y); break;
  }
}

inline void LaunchGroupedBlockFp(DeviceBlockFp weights, const float* x, const ExpertGroup* tasks,
                                 int bound, int in, int out, bool down, float* y, hipStream_t stream) {
  const dim3 grid(out / 8, bound);
  if (weights.outer) {
    InklingGroupedBlockFpKernel<true><<<grid, 256, 0, stream>>>(weights, x, tasks, in, out, down, y);
  } else {
    InklingGroupedBlockFpKernel<false><<<grid, 256, 0, stream>>>(weights, x, tasks, in, out, down, y);
  }
  HIP_OK(hipGetLastError());
}

inline void LaunchBlockFp(DeviceBlockFp weights, const float* x, const int* ids, int slots,
                          int top_k, int in, int out, bool down, float* y, hipStream_t stream) {
  const dim3 grid((out + 7) / 8, slots);
  if (in % 128 == 0 && out % 8 == 0) {
    if (weights.outer) {
      InklingBlockFpTileKernel<true><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
    } else {
      InklingBlockFpTileKernel<false><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
    }
  } else if (weights.outer) {
    InklingBlockFpKernel<true><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
  } else {
    InklingBlockFpKernel<false><<<grid, 256, 0, stream>>>(weights, x, ids, top_k, in, out, down, y);
  }
  HIP_OK(hipGetLastError());
}

// A workgroup owns a whole Hadamard output block. The input transform runs
// directly in LDS. Each supported I is a multiple of 128, so span % PF == 0.
template <int Rows, int K = 2>
__device__ __forceinline__ void RoutedDot(int k, const crucible::LinJob& job,
                                         const crucible::GemvItem& item, uint32_t* xs) {
  constexpr int kLimit = (Rows > 4) ? kExl3Row8MaxK : crucible::kMaxWideDecodeK;
  // Non-temporal streaming weight loads (CACHE=4) are bitwise identical to CACHE=0
  // while keeping KV, blocks, suh/svh, and activations hot in the 32 MiB MALL.
  if (k == K) crucible::LinGemvBody<K, Rows, 4, false, true>(job, item, xs, true);
  else if constexpr (K < kLimit) RoutedDot<Rows, K + 1>(k, job, item, xs);
}

template <bool Grouped>
__global__ void __launch_bounds__(256) InklingRoutedExl3Kernel(
    const DeviceExl3Expert* __restrict__ experts, const int* __restrict__ ids,
    const float* __restrict__ x, float* y, int top_k, int in, int out, bool down,
    const ExpertGroup* tasks, int slots) {
  extern __shared__ uint32_t xs[];
  int slot = blockIdx.y, rows = 1, e;
  if constexpr (Grouped) {
    const auto task = tasks[blockIdx.y];
    rows = task.rows;
    if (!rows) return;
    slot = task.first;
    e = task.expert;
  } else {
    e = ids[slot];
  }
  const auto& expert = experts[e];
  const auto& lin = down ? expert.down : (blockIdx.z ? expert.up : expert.gate);
  const int blk = blockIdx.x;
  // LinGemvBody stores adjacent rows at stride O. Separate gate and up planes in grouped mode.
  const size_t row = Grouped ? size_t(blockIdx.z) * slots + slot : size_t(slot) * gridDim.z + blockIdx.z;
  float* dst = y + row * out;
  crucible::LinJob job{};
  job.tiles = lin.tiles;
  job.suh = lin.suh;
  job.svh = lin.svh;
  job.src = x + size_t(Grouped || down ? slot : slot / top_k) * in;
  job.partial = job.dst = dst;
  job.I = job.lds = in;
  job.O = job.ldd = out;
  job.R = rows;
  job.S = 1;
  job.epi = crucible::kEpiStore;
  const auto k = __builtin_amdgcn_readfirstlane(lin.k);
  const crucible::GemvItem item{0, 0, blk * 8, 8};
  if (Grouped && rows == 8) RoutedDot<8>(k, job, item, xs);
  else if (Grouped && rows == 7) RoutedDot<7>(k, job, item, xs);
  else if (Grouped && rows == 6) RoutedDot<6>(k, job, item, xs);
  else if (Grouped && rows == 5) RoutedDot<5>(k, job, item, xs);
  else if (Grouped && rows == 4) RoutedDot<4>(k, job, item, xs);
  else if (Grouped && rows == 3) RoutedDot<3>(k, job, item, xs);
  else if (Grouped && rows == 2) RoutedDot<2>(k, job, item, xs);
  else RoutedDot<1>(k, job, item, xs);
  __syncthreads();
  const int wave = threadIdx.x / 32;
  if (wave < rows) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchRoutedExl3(const DeviceExl3Expert* experts, const int* ids, const float* x,
                             float* y, int slots, int top_k, int in, int out, bool down, hipStream_t stream,
                             const ExpertGroup* tasks = nullptr, int bound = 0, bool wide = false) {
  if (in % 128 || out % 128 || in > 32768) throw std::invalid_argument("inkling2: invalid routed EXL3 dimensions");
  const size_t bytes = size_t(in) * sizeof(__half);
  if (tasks) {
    const dim3 grid(out / 128, bound, down ? 1 : 2);
    InklingRoutedExl3Kernel<true><<<grid, 256, (wide ? 8 : 4) * bytes, stream>>>(
        experts, ids, x, y, top_k, in, out, down, tasks, slots);
  } else {
    const dim3 grid(out / 128, slots, down ? 1 : 2);
    InklingRoutedExl3Kernel<false><<<grid, 256, bytes, stream>>>(
        experts, ids, x, y, top_k, in, out, down, nullptr, slots);
  }
  HIP_OK(hipGetLastError());
}

// ---------------------------------------------------------------------------
// Specialized EXL3 K=4 MoE kernels (bit-exact K=4 decode: 2 loads/tile, shift=20)
// ---------------------------------------------------------------------------
// Chunked-LDS K=4 grouped body (ChunkTiles = 24 => 384 halves/row => 6 KiB LDS at Rows=8
// vs 36.8 KiB full-row LDS). Reuses LDS for WHT-128 output transpose (zero partial DRAM trip).
// Exact same tile accumulation order as LinGemvBody<4, Rows, 4, false, true>.
template <int Rows, int ChunkTiles, bool FuseAct>
__device__ __forceinline__ void RoutedDotK4Chunked(
    const Inkling2LinearRef& lin, const float* __restrict__ src, float* __restrict__ dst,
    int in, int out, int blk, int slot, int slots, float gate_cap, float up_cap, bool bf16_act,
    uint32_t* xs) {
  static_assert(ChunkTiles % 8 == 0 && ChunkTiles >= 8);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int q = lane & 3;
  constexpr int kT = 32;  // 8 * K for K = 4
  constexpr int kPf = crucible::kPrefetch;
  constexpr int kBlocks = ChunkTiles / 8;
  const int A = in >> 4;
  const int b = blk * 8 + wave;
  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(lin.tiles + size_t(b) * size_t(A) * kT, uint32_t(A) * kT * 4u);
  // LaneWindow<4>(lane): d0 = (lane + 31) & 31, d1 = lane, shift = 20 for all lanes; w2 is dead.
  const int o0 = 4 * ((lane + 31) & 31);
  const int o1 = 4 * lane;
  auto load_tile = [&](int tile, uint32_t* d) {
    const int so = tile * (kT * 4);
    d[0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    d[1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
  };

  uint32_t ring[kPf][2];
#pragma unroll
  for (int f = 0; f < kPf; ++f) {
    load_tile(f, ring[f]);
    __builtin_amdgcn_sched_barrier(0);
  }

  float acc[Rows][2];
#pragma unroll
  for (int r = 0; r < Rows; ++r) acc[r][0] = acc[r][1] = 0.0f;

  for (int a_chunk = 0; a_chunk < A; a_chunk += ChunkTiles) {
    if (a_chunk > 0) __syncthreads();
    for (int i = wave; i < Rows * kBlocks; i += 8) {
      const int r = i / kBlocks;
      const int iblk = i - r * kBlocks;
      const int c0 = a_chunk * 16 + iblk * 128 + lane * 4;
      __half suh_h[4];
      crucible::LinScaleLane(lin.suh, c0, suh_h);
      float v[4];
      if constexpr (FuseAct) {
        const float* gp = src + size_t(slot + r) * in + c0;
        const float* up = src + size_t(slots + slot + r) * in + c0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float gv = gp[c];
          const float uv = up[c];
          const float act = DevMaybeBf16(DevSoftcap(gv, gate_cap) * DevSigmoid(gv) * DevSoftcap(uv, up_cap), bf16_act);
          v[c] = crucible::RoundH(crucible::RoundH(act) * __half2float(suh_h[c]));
        }
      } else {
        const float* sp = src + size_t(r) * in + c0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[c] = crucible::RoundH(crucible::RoundH(sp[c]) * __half2float(suh_h[c]));
        }
      }
      crucible::Wht128(v);
      __half* xd = reinterpret_cast<__half*>(xs) + (r * ChunkTiles * 16 + iblk * 128 + lane * 4);
#pragma unroll
      for (int c = 0; c < 4; ++c) xd[c] = __float2half(v[c] * crucible::kHadNorm);
    }
    __syncthreads();

    for (int a = 0; a < ChunkTiles; a += kPf) {
#pragma unroll
      for (int f = 0; f < kPf; ++f) {
        __half2 P[4];
        crucible::DecodeLane<4, crucible::kMulTrue16>(ring[f][0], ring[f][1], 0u, 20, P);
        load_tile(a_chunk + a + f + kPf, ring[f]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          const uint32_t* xr = xs + (r * ChunkTiles + a + f) * 8;
          uint32_t xa = xr[q], xb = xr[4 + q];
          __half2 ha = *reinterpret_cast<__half2*>(&xa);
          __half2 hb = *reinterpret_cast<__half2*>(&xb);
          acc[r][0] = crucible::Dot2(P[0], ha, acc[r][0]);
          acc[r][0] = crucible::Dot2(P[1], hb, acc[r][0]);
          acc[r][1] = crucible::Dot2(P[2], ha, acc[r][1]);
          acc[r][1] = crucible::Dot2(P[3], hb, acc[r][1]);
        }
      }
    }
  }

  // Transpose wave partials through xs (Rows * 128 * 4 B <= Rows * ChunkTiles * 32 B for ChunkTiles >= 16).
  __syncthreads();
  float* out_lds = reinterpret_cast<float*>(xs);
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    float v0 = acc[r][0], v1 = acc[r][1];
    v0 += __shfl_xor(v0, 1);
    v0 += __shfl_xor(v0, 2);
    v1 += __shfl_xor(v1, 1);
    v1 += __shfl_xor(v1, 2);
    if (q == 0) {
      const int col = 16 * wave + (lane >> 2);
      out_lds[r * 128 + col] = v0;
      out_lds[r * 128 + col + 8] = v1;
    }
  }
  __syncthreads();
  if (wave < Rows) {
    const int oc0 = blk * 128 + lane * 4;
    __half sv_h[4];
    crucible::LinScaleLane(lin.svh, oc0, sv_h);
    float v[4];
    crucible::LinOutLane(out_lds + wave * 128 + lane * 4, sv_h, v);
    float* d = dst + size_t(wave) * out + oc0;
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c] = v[c];
  }
}

// Single-launch K=4 grouped MoE kernel with ChunkTiles=72 (18 KiB LDS => 3 WGs/CU vs 1 WG/CU at 36.8 KiB;
// 0 extra loop barriers on down I=1152 and 1 on gate/up I=2304, fused SoftcapAct on down).
template <bool FuseAct>
__global__ void __launch_bounds__(256) InklingRoutedExl3K4GroupedKernel(
    const DeviceExl3Expert* __restrict__ experts, const float* __restrict__ x, float* __restrict__ y,
    int in, int out, bool down, const ExpertGroup* __restrict__ tasks, int slots,
    float gate_cap, float up_cap, bool bf16_act) {
  __shared__ uint32_t xs[8 * 72 * 8];  // 18,432 B (8 rows x 1152 halves)
  const auto task = tasks[blockIdx.y];
  const int rows = task.rows;
  if (rows <= 0) return;
  const auto& expert = experts[task.expert];
  const auto& lin = down ? expert.down : (blockIdx.z ? expert.up : expert.gate);
  const int blk = int(blockIdx.x);
  const size_t row = size_t(blockIdx.z) * slots + size_t(task.first);
  const float* src = FuseAct ? x : (x + size_t(task.first) * in);
  float* dst = y + row * out;
  if (rows == 8) RoutedDotK4Chunked<8, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 7) RoutedDotK4Chunked<7, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 6) RoutedDotK4Chunked<6, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 5) RoutedDotK4Chunked<5, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 4) RoutedDotK4Chunked<4, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 3) RoutedDotK4Chunked<3, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else if (rows == 2) RoutedDotK4Chunked<2, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
  else RoutedDotK4Chunked<1, 72, FuseAct>(lin, src, dst, in, out, blk, task.first, slots, gate_cap, up_cap, bf16_act, xs);
}

inline void LaunchRoutedExl3K4Grouped(
    const DeviceExl3Expert* experts, const float* x, float* y, int slots, int in, int out, bool down,
    const ExpertGroup* tasks, int bound,
    bool fuse_act, float gate_cap, float up_cap, bool bf16_act, hipStream_t stream) {
  if (in % 1152 != 0 || out % 128 != 0) throw std::invalid_argument("inkling2: K4 grouped dimensions must align");
  if (bound <= 0) return;
  const dim3 grid(out / 128, bound, down ? 1 : 2);
  if (fuse_act) {
    InklingRoutedExl3K4GroupedKernel<true><<<grid, 256, 0, stream>>>(
        experts, x, y, in, out, down, tasks, slots, gate_cap, up_cap, bf16_act);
  } else {
    InklingRoutedExl3K4GroupedKernel<false><<<grid, 256, 0, stream>>>(
        experts, x, y, in, out, down, tasks, slots, gate_cap, up_cap, bf16_act);
  }
  HIP_OK(hipGetLastError());
}

// B=1 AR 1-split K=4 MoE kernel: 2 loads/tile (shift=20), 4.6 KiB LDS (4 WGs/CU), LDS output transpose
// (zero __threadfence, zero atomic counter, zero global partial), optional fused SoftcapAct on down.
template <bool FuseAct>
__global__ void __launch_bounds__(256) InklingRoutedExl3K4Row1Kernel(
    const DeviceExl3Expert* __restrict__ experts, const int* __restrict__ ids,
    const float* __restrict__ x, float* __restrict__ y,
    int slots, int in, int out, bool down,
    float gate_cap, float up_cap, bool bf16_act) {
  extern __shared__ uint32_t xs[];
  const int ob = out >> 7;
  const int z_idx = down ? 0 : (int(blockIdx.x) / ob);
  const int blk = down ? int(blockIdx.x) : (int(blockIdx.x) - z_idx * ob);
  const int slot = int(blockIdx.y);
  const int e = ids[slot];
  const auto& expert = experts[e];
  const auto& lin = down ? expert.down : (z_idx ? expert.up : expert.gate);

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int q = lane & 3;
  constexpr int kT = 32;
  constexpr int kPf = crucible::kPrefetch;
  const int A = in >> 4;
  const int b = blk * 8 + wave;
  const __amdgpu_buffer_rsrc_t rs =
      crucible::StreamRsrc(lin.tiles + size_t(b) * size_t(A) * kT, uint32_t(A) * kT * 4u);
  const int o0 = 4 * ((lane + 31) & 31);
  const int o1 = 4 * lane;
  auto load_tile = [&](int tile, uint32_t* d) {
    const int so = tile * (kT * 4);
    d[0] = __builtin_amdgcn_raw_buffer_load_b32(rs, o0, so, 4);
    d[1] = __builtin_amdgcn_raw_buffer_load_b32(rs, o1, so, 4);
  };

  uint32_t ring[kPf][2];
#pragma unroll
  for (int f = 0; f < kPf; ++f) {
    load_tile(f, ring[f]);
    __builtin_amdgcn_sched_barrier(0);
  }

  const int blocks = A >> 3;
  for (int iblk = wave; iblk < blocks; iblk += 8) {
    const int c0 = iblk * 128 + lane * 4;
    __half suh_h[4];
    crucible::LinScaleLane(lin.suh, c0, suh_h);
    float v[4];
    if constexpr (FuseAct) {
      const float* gp = x + size_t(slot * 2) * in + c0;
      const float* up = x + size_t(slot * 2 + 1) * in + c0;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float gv = gp[c];
        const float uv = up[c];
        const float act = DevMaybeBf16(DevSoftcap(gv, gate_cap) * DevSigmoid(gv) * DevSoftcap(uv, up_cap), bf16_act);
        v[c] = crucible::RoundH(crucible::RoundH(act) * __half2float(suh_h[c]));
      }
    } else {
      const float* sp = x + (down ? size_t(slot) * in : 0u) + c0;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        v[c] = crucible::RoundH(crucible::RoundH(sp[c]) * __half2float(suh_h[c]));
      }
    }
    crucible::Wht128(v);
    __half* xd = reinterpret_cast<__half*>(xs) + iblk * 128 + lane * 4;
#pragma unroll
    for (int c = 0; c < 4; ++c) xd[c] = __float2half(v[c] * crucible::kHadNorm);
  }
  __syncthreads();

  float acc0 = 0.0f, acc1 = 0.0f;
  for (int a = 0; a < A; a += kPf) {
#pragma unroll
    for (int f = 0; f < kPf; ++f) {
      __half2 P[4];
      crucible::DecodeLane<4, crucible::kMulTrue16>(ring[f][0], ring[f][1], 0u, 20, P);
      load_tile(a + f + kPf, ring[f]);
      __builtin_amdgcn_sched_barrier(0);
      const uint32_t* xr = xs + (a + f) * 8;
      uint32_t xa = xr[q], xb = xr[4 + q];
      __half2 ha = *reinterpret_cast<__half2*>(&xa);
      __half2 hb = *reinterpret_cast<__half2*>(&xb);
      acc0 = crucible::Dot2(P[0], ha, acc0);
      acc0 = crucible::Dot2(P[1], hb, acc0);
      acc1 = crucible::Dot2(P[2], ha, acc1);
      acc1 = crucible::Dot2(P[3], hb, acc1);
    }
  }
  acc0 += __shfl_xor(acc0, 1);
  acc0 += __shfl_xor(acc0, 2);
  acc1 += __shfl_xor(acc1, 1);
  acc1 += __shfl_xor(acc1, 2);

  __syncthreads();
  float* out_lds = reinterpret_cast<float*>(xs);
  if (q == 0) {
    const int col = 16 * wave + (lane >> 2);
    out_lds[col] = acc0;
    out_lds[col + 8] = acc1;
  }
  __syncthreads();
  if (wave == 0) {
    const int oc0 = blk * 128 + lane * 4;
    __half sv_h[4];
    crucible::LinScaleLane(lin.svh, oc0, sv_h);
    float v[4];
    crucible::LinOutLane(out_lds + lane * 4, sv_h, v);
    const size_t row = down ? size_t(slot) : size_t(slot * 2 + z_idx);
    float* d = y + row * out + oc0;
#pragma unroll
    for (int c = 0; c < 4; ++c) d[c] = v[c];
  }
}

inline bool LaunchRoutedExl3K4Row1(
    const DeviceExl3Expert* experts, const int* ids, const float* x, float* y,
    int slots, int in, int out, bool down,
    bool fuse_act, float gate_cap, float up_cap, bool bf16_act, hipStream_t stream) {
  if (!experts || !ids || !x || !y || slots <= 0 || (in % 128) || (out % 128)) return false;
  const int A = in >> 4;
  if (A < 16 || (A % crucible::kPrefetch) != 0) return false;
  const size_t lds = size_t(in) * sizeof(__half);
  if (lds > 49152) return false;
  const int ob = out >> 7;
  const int z = down ? 1 : 2;
  const dim3 grid(z * ob, slots);
  if (fuse_act) {
    InklingRoutedExl3K4Row1Kernel<true><<<grid, 256, lds, stream>>>(
        experts, ids, x, y, slots, in, out, down, gate_cap, up_cap, bf16_act);
  } else {
    InklingRoutedExl3K4Row1Kernel<false><<<grid, 256, lds, stream>>>(
        experts, ids, x, y, slots, in, out, down, gate_cap, up_cap, bf16_act);
  }
  HIP_OK(hipGetLastError());
  return true;
}

}  // namespace crucible::inkling2
