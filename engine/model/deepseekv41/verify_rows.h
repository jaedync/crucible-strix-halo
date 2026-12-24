// Routed experts of one decode pass with 2 to 63 rows. A workgroup reads one expert matrix once for the one to six
// rows that selected it. The row count is a template argument of the tile loop: a run-time test for each row in that
// loop costs more cycles than the dot products.
// Each row keeps one ascending FP32 sum per lane, so the bits equal Dsv41VerifyExpertKernel<K, false> in both modes.
#pragma once

#include "gpu_kernels.h"

namespace crucible::deepseekv41 {

inline constexpr int kDsv41VerifyRows = 6;

template <int K>
inline constexpr int kDsv41VerifyWeightWords =
    8 * 8 * crucible::TileDwords(K) > kDsv41VerifyRows * 128 ? 8 * 8 * crucible::TileDwords(K) : kDsv41VerifyRows * 128;

#if defined(__HIP_DEVICE_COMPILE__)
// One tile for R rows. Paired windows keep the two sums of a lane in one output column, for one row only.
template <int K, int R, bool Paired>
__device__ __forceinline__ void Dsv41VerifyTile(const uint32_t* tile, const uint32_t* xs,
                                                const crucible::LaneWindow<K>& win, int lane, int f,
                                                float (&acc)[R][2]) {
  if constexpr (Paired) {
    sub2::PairedStep<K>(tile, xs, lane, f, acc[0][0], acc[0][1]);
  } else {
    constexpr int kT = crucible::TileDwords(K);
    const int d0 = win.d0, d1 = (win.d0 + 1) % kT;
    __half2 p[4];
    if constexpr (Dsv41ExpertColumn::Supports(K)) {
      sub2::ScheduledLane<K>(tile[d0], tile[d1], win.shift, p);
    } else {
      crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(
          tile[d0], tile[d1], K == 35 ? tile[(d0 + 2) % kT] : 0u, win.shift, p);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t* x = xs + r * 64 + f * 8 + (lane & 3);
      crucible::DualDot2(p, __builtin_bit_cast(__half2, x[0]), __builtin_bit_cast(__half2, x[4]), acc[r][0], acc[r][1]);
    }
  }
}

// Accumulates one 16-column slab for each wave and leaves the 128 columns of each row in `stage`.
template <int K, int R>
__device__ __forceinline__ void Dsv41VerifySlab(__amdgpu_buffer_rsrc_t weights, int stride, int n_chunks,
                                                __amdgpu_buffer_rsrc_t inputs, const uint32_t (&row_offset)[R], int lane,
                                                int wave, uint32_t* s_wt, uint32_t* s_xs, float* stage) {
  using Words2 = uint32_t __attribute__((ext_vector_type(2)));
  constexpr int kT = crucible::TileDwords(K), kChunk = 8;
  constexpr bool paired = R == 1 && (K == 1 || K == 2);
  const crucible::LaneWindow<K> win(lane);
  uint32_t* wt = s_wt + wave * kChunk * kT;
  uint32_t* xs = s_xs + wave * kDsv41VerifyRows * 64;
  Dsv41MoeChunk<K> next;
  Words2 x[R];
  // Loads return in order: request the small inputs before the weights of the same chunk.
  auto load = [&](int c) {
#pragma unroll
    for (int r = 0; r < R; ++r) x[r] = __builtin_amdgcn_raw_buffer_load_b64(inputs, lane * 8, row_offset[r] + c * 256, 0);
    next.Load(weights, lane, c * stride);
  };
  float acc[R][2] = {};
  load(0);
  for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
    for (int r = 0; r < R; ++r) {
      if constexpr (paired) {
        xs[sub2::PairedWindow<K>::ActivationSlot(2 * lane)] = x[r][0];
        xs[sub2::PairedWindow<K>::ActivationSlot(2 * lane + 1)] = x[r][1];
      } else {
        reinterpret_cast<Words2*>(xs + r * 64)[lane] = x[r];
      }
    }
    next.Store(wt, lane);
    crucible::GemmWaveSync();
    if (c + 1 < n_chunks) load(c + 1);
#pragma unroll
    for (int f = 0; f < kChunk; ++f) Dsv41VerifyTile<K, R, paired>(wt + f * kT, xs, win, lane, f, acc);
    crucible::GemmWaveSync();
  }
  // The stage shares its storage with the weights of every wave.
#pragma unroll
  for (int r = 0; r < R; ++r) {
    if constexpr (!paired) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        acc[r][h] += __shfl_xor(acc[r][h], 1);
        acc[r][h] += __shfl_xor(acc[r][h], 2);
      }
    }
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) {
    float* out = stage + r * 128 + wave * 16;
    if constexpr (paired) {
      sub2::PairedFinish<K>(acc[r][0], acc[r][1], lane, out);
    } else if ((lane & 3) == 0) {
      out[lane >> 2] = acc[r][0];
      out[(lane >> 2) + 8] = acc[r][1];
    }
  }
  __syncthreads();
}
#endif

// The tasks are (bucket, matrix, 128-column group). Grid: min(512, tasks). Block: 256.
template <int K>
__global__ void __launch_bounds__(256)
Dsv41VerifyRowsKernel(const Dsv41DeviceExpert* __restrict__ experts, const Dsv41MoeSmallBucket* __restrict__ buckets,
                      const int* __restrict__ n_unique, int slots, const __half* __restrict__ xh_a,
                      const __half* __restrict__ xh_b, int in_dim, int out_dim, int is_down, float* __restrict__ out_a,
                      float* __restrict__ out_b) {
#if defined(__HIP_DEVICE_COMPILE__)
  alignas(16) __shared__ uint32_t s_wt[kDsv41VerifyWeightWords<K>];
  alignas(16) __shared__ uint32_t s_xs[8 * kDsv41VerifyRows * 64];
  constexpr int kT = crucible::TileDwords(K);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_chunks = A >> 3;
  if (n_chunks <= 0 || (A & 7) != 0) return;
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int per_bucket = (is_down ? 1 : 2) * n_groups;
  const int tasks = __builtin_amdgcn_readfirstlane(*n_unique) * per_bucket;
  const uint32_t row_bytes = static_cast<uint32_t>(in_dim) * 2u;
  float* stage = reinterpret_cast<float*>(s_wt);

  for (int task = blockIdx.x; task < tasks; task += gridDim.x) {
    const int u = task / per_bucket;
    const int rest = task - u * per_bucket;
    const bool second = rest >= n_groups;
    const int grp = second ? rest - n_groups : rest;
    const Dsv41MoeSmallBucket* bucket = Dsv41UniformPtr(buckets + u);
    const int e = __builtin_amdgcn_readfirstlane(bucket->expert_id);
    const int rows = __builtin_amdgcn_readfirstlane(bucket->count);
    if (e < 0 || rows <= 0) continue;
    const Dsv41DeviceLinear lin = is_down ? experts[e].w2 : (second ? experts[e].w3 : experts[e].w1);
    if (__builtin_amdgcn_readfirstlane(lin.exl3_k) != K) continue;

    const auto column = Dsv41ExpertLayout<K>(lin, grp * 8 + wave, A, out_dim);
    const auto weights = crucible::StreamRsrc(Dsv41UniformPtr(lin.tiles) + column.base * kT,
                                              static_cast<uint32_t>(column.Extent(A) * kT * 4u));
    const auto inputs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(Dsv41UniformPtr(second ? xh_b : xh_a)),
                                             static_cast<uint32_t>(slots) * row_bytes);
    auto slab = [&]<int R>() {
      uint32_t offset[R];
#pragma unroll
      for (int r = 0; r < R; ++r) offset[r] = __builtin_amdgcn_readfirstlane(bucket->slots[r]) * row_bytes;
      Dsv41VerifySlab<K, R>(weights, column.stride, n_chunks, inputs, offset, lane, wave, s_wt, s_xs, stage);
    };
    switch (rows) {
      case 1: slab.template operator()<1>(); break;
      case 2: slab.template operator()<2>(); break;
      case 3: slab.template operator()<3>(); break;
      case 4: slab.template operator()<4>(); break;
      case 5: slab.template operator()<5>(); break;
      default: slab.template operator()<6>(); break;
    }

    const int c0 = grp * 128 + lane * 4;
    __half scale[4];
    crucible::LinScaleLane(Dsv41UniformPtr(lin.out_scale), c0, scale);
    if (wave < rows) {
      const float* in = stage + wave * 128 + lane * 4;
      float v[4] = {in[0], in[1], in[2], in[3]}, y[4];
      crucible::LinOutLane<true>(v, scale, y);
      float* out = (second ? out_b : out_a) + static_cast<size_t>(bucket->slots[wave]) * out_dim + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) out[i] = Dsv41RoundBf16(y[i]);
    }
    __syncthreads();
  }
#endif
}

}  // namespace crucible::deepseekv41
