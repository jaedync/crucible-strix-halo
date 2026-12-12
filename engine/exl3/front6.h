// Front-order K6 dense projections. A wave reads and contracts its own four-tile
// chunk. No loader waves, inter-wave queue, or per-chunk workgroup barrier.
#pragma once
#include "decode_split.h"
#include <cstdlib>

#if defined(__HIPCC__) || defined(__HIP__)
#include "exl3_ring.h"
#define FRONT6_HD __host__ __device__
#else
#define FRONT6_HD
#endif

namespace crucible {

struct Front6Cursor {
  int base, stride;
  FRONT6_HD constexpr Front6Cursor(int col, int split, int columns, int splits)
      : base((split * columns + col) * kFrontTiles), stride(columns * splits * kFrontTiles) {}
  FRONT6_HD constexpr int Tile(int step) const { return base + step * stride; }
};
#undef FRONT6_HD

// Four outstanding chunks per wave. Limit the activation buffer to 16 KiB.
constexpr int kFront6Depth = 4;
constexpr int kFront6MaxSpan = 128;
constexpr int kFront6Waves = 4;

template<class Job>
bool Front6Fits(const Job& j, int rows) {
  if (rows < 1 || rows > kFront6Waves || j.K != 6 || j.S != 8 || j.I <= 0 || j.I % (16 * j.S) ||
      j.O <= 0 || j.O % 128) return false;
  const int span = j.I / 16 / j.S;
  return span <= kFront6MaxSpan && span % (kFront6Depth * kFrontTiles) == 0;
}

#if defined(__HIPCC__) || defined(__HIP__)
namespace front6 {
using U4 = unsigned int __attribute__((ext_vector_type(4)));
using U2 = unsigned int __attribute__((ext_vector_type(2)));
constexpr int kWords = kFrontTiles * TileDwords(6);
static_assert(kWords == 32 * (4 + 2));

// FrontTile orders the four adjacent tiles contiguously: 512 + 256 bytes.
// Use the vector offset for the pipeline drain, so out-of-range loads return zero.
struct Window {
  __amdgpu_buffer_rsrc_t rs;
  int stride;
  U4 lo[kFront6Depth];
  U2 hi[kFront6Depth];

  __device__ __forceinline__ void Load(int step, int d, int lane) {
    lo[d] = __builtin_amdgcn_raw_buffer_load_b128(rs, lane * 16 + step * stride, 0, 4);
    hi[d] = __builtin_amdgcn_raw_buffer_load_b64(rs, lane * 8 + step * stride, 512, 4);
    __builtin_amdgcn_sched_barrier(0);
  }
};

template<int R>
__device__ __forceinline__ void Contract(const uint32_t* tile, const uint32_t* xs, int span, int step,
                                          int lane, float (&acc)[R][2]) {
  constexpr int T = TileDwords(6);
  const LaneWindow<6> win(lane);
#pragma unroll
  for (int f = 0; f < kFrontTiles; ++f) {
    const uint32_t* t = tile + f * T;
    __half2 p[4];
    DecodeLane<6, kMulMode>(t[win.d0], t[(win.d0 + 1) % T], t[(win.d0 + 2) % T], win.shift, p);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const auto* x = reinterpret_cast<const __half2*>(xs) + (r * span + step * kFrontTiles + f) * 8 + (lane & 3);
      acc[r][0] = Dot2(p[0], x[0], acc[r][0]);
      acc[r][0] = Dot2(p[1], x[4], acc[r][0]);
      acc[r][1] = Dot2(p[2], x[0], acc[r][1]);
      acc[r][1] = Dot2(p[3], x[4], acc[r][1]);
    }
  }
}

template<int R>
__device__ __forceinline__ void Finish(const LinJob& j, const GemvItem& item, int col, int wave,
                                        int lane, float (&acc)[R][2]) {
  __shared__ int last;
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float v = acc[r][h];
      v += __shfl_xor(v, 1);
      v += __shfl_xor(v, 2);
      if (!(lane & 3)) j.partial[(item.s * R + r) * j.O + 16 * col + (lane >> 2) + 8 * h] = v;
    }
  }
  // Every producer wave must release its own stores before the workgroup signals completion.
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* done = j.done + item.b0 / 8;
    last = __hip_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == unsigned(2 * j.S - 1);
    if (last) __hip_atomic_store(done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
  }
  __syncthreads();
  if (last && wave < R) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    LinWriteBlock(j, wave, item.b0 / 8);
  }
}
}  // namespace front6

template<int R>
__global__ void __launch_bounds__(128) Front6Kernel(const LinJob* __restrict__ jobs,
                                                    const GemvItem* __restrict__ items) {
  static_assert(R >= 1 && R <= kFront6Waves && 2 * kFront6Waves == kFrontCols);
  __shared__ __attribute__((aligned(16))) uint32_t weight[kFront6Waves][front6::kWords];
  extern __shared__ __attribute__((aligned(16))) uint32_t xs[];
  const int lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const auto item = lin_ring::ReadUniformDesc(items, blockIdx.x);
  const auto j = lin_ring::ReadUniformDesc(jobs, item.job);
  if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) PublishWeights(j.tiles);
  // Two groups share the existing eight-column descriptor and completion counter.
  const int col = item.b0 + blockIdx.y * kFront6Waves + wave;
  const int span = j.I / 16 / j.S, steps = span / kFrontTiles;
  const Front6Cursor cursor(col, item.s, j.O / 16, j.S);
  const int stride = cursor.stride * TileDwords(6) * 4;
  const auto rs = StreamRsrc(j.tiles + cursor.Tile(0) * TileDwords(6), (steps - 1) * stride + front6::kWords * 4);
  front6::Window win{rs, stride, {}, {}};
#pragma unroll
  for (int d = 0; d < kFront6Depth; ++d) win.Load(d, d, lane);
  {
    const int n = span * 2;
    const auto* src = reinterpret_cast<const front6::U4*>(j.xh);
    for (int i = threadIdx.x; i < R * n; i += kFront6Waves * 32)
      reinterpret_cast<front6::U4*>(xs)[i] = src[(i / n) * (j.I / 8) + item.s * n + (i % n)];
  }
  __syncthreads();
  uint32_t* tile = weight[wave];
  float acc[R][2] = {};
#pragma unroll 1
  for (int s = 0; s < steps; s += kFront6Depth) {
#pragma unroll
    for (int d = 0; d < kFront6Depth; ++d) {
      // Only lanes of this wave exchange weight words, including wraparound trellis windows.
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      reinterpret_cast<front6::U4*>(tile)[lane] = win.lo[d];
      reinterpret_cast<front6::U2*>(tile + 128)[lane] = win.hi[d];
      __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront");
      win.Load(s + d + kFront6Depth, d, lane);
      front6::Contract(tile, xs, span, s + d, lane, acc);
      __builtin_amdgcn_sched_barrier(0);
    }
  }
  front6::Finish(j, item, col, wave, lane, acc);
}

inline void LaunchFront6(int rows, const LinJob* jobs, const GemvItem* items, int n, size_t lds,
                         hipStream_t stream = nullptr) {
  switch (rows) {
    case 1: Front6Kernel<1><<<dim3(n, 2), 128, lds, stream>>>(jobs, items); break;
    case 2: Front6Kernel<2><<<dim3(n, 2), 128, lds, stream>>>(jobs, items); break;
    case 3: Front6Kernel<3><<<dim3(n, 2), 128, lds, stream>>>(jobs, items); break;
    case 4: Front6Kernel<4><<<dim3(n, 2), 128, lds, stream>>>(jobs, items); break;
    default: std::abort();
  }
}
#endif
}  // namespace crucible
