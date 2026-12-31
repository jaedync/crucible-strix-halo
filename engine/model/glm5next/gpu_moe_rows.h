// Routed experts of one decode pass with 5 to 32 rows. The pass reads each expert matrix once for up to eight rows.
// The row count is a template argument of the tile loop, because a run-time test for each row costs more cycles there
// than the dot products. Each row keeps the tile order of Glm5NextMoeIntArFastKernel<K>, so the bits are the same for
// every batch size.
#pragma once

#include "gpu_exl3_kernels.h"

namespace crucible::glm5next {

// Input of Glm5NextMoeRowsKernel.
inline constexpr int kGlm5NextMoeRowsMaxTokens = 32;
inline constexpr int kGlm5NextMoeRowsMaxSlots = 256;  // 32 rows with eight experts for each row
inline constexpr int kGlm5NextMoeRowsPerRead = 8;
inline constexpr int kGlm5NextMoeRowsMinTokens = 5;  // Glm5NextMoeIntDedupFastKernel is faster for fewer rows

// The slots (row * top_k + k) of one pass, sorted by expert. A group holds at most eight slots of one expert.
struct Glm5NextMoeRowGroups {
  int count;
  int expert[kGlm5NextMoeRowsMaxSlots];
  int start[kGlm5NextMoeRowsMaxSlots + 1];
  int slot[kGlm5NextMoeRowsMaxSlots];
};

// Sorts the slots by rank counting, so equal routes give equal groups. Grid: 1, Block: 256.
__global__ void __launch_bounds__(256) Glm5NextMoeRowGroupsKernel(
    const int* __restrict__ topk_ids, int slots, Glm5NextMoeRowGroups* __restrict__ out) {
  static_assert(kGlm5NextMoeRowsMaxSlots == 256);
  constexpr int kNone = 1 << 30;
  __shared__ int s_key[256], s_sorted[256], s_head[256];
  const int i = static_cast<int>(threadIdx.x);
  const int e = i < slots ? topk_ids[i] : -1;
  const int key = (e >= 0 && e < kMoeMaxExperts) ? e * 256 + i : kNone;
  s_key[i] = key;
  s_head[i] = 0;
  __syncthreads();
  if (key != kNone) {
    int before = 0, same = 0;
    for (int j = 0; j < slots; ++j) {
      const int other = s_key[j];
      before += other < key;
      same += other < key && (other >> 8) == e;
    }
    s_sorted[before] = key;
    s_head[before] = same % kGlm5NextMoeRowsPerRead == 0;
  }
  __syncthreads();
  int groups = 0, upto = 0, live = 0;
  for (int j = 0; j < slots; ++j) {
    groups += s_head[j];
    if (j <= i) upto += s_head[j];
    live += s_key[j] != kNone;
  }
  if (i < live) {
    out->slot[i] = s_sorted[i] & 255;
    if (s_head[i]) {
      out->expert[upto - 1] = s_sorted[i] >> 8;
      out->start[upto - 1] = i;
    }
  }
  if (i == 0) {
    out->count = groups;
    out->start[groups] = live;
  }
}

#if defined(__HIP_DEVICE_COMPILE__)
// The weights of eight tiles, held in registers while the tiles before them are in LDS.
template <int K>
struct Glm5NextRowsWeights {
  using Words2 = uint32_t __attribute__((ext_vector_type(2)));
  using Words4 = uint32_t __attribute__((ext_vector_type(4)));
  static_assert(K >= 2 && K <= 4);
  Words4 a, b;
  Words2 c;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t rs, int lane, int offset) {
    a = crucible::LoadB128<crucible::kCacheSlcDlc>(rs, lane * 16, offset);
    if constexpr (K == 3) c = __builtin_amdgcn_raw_buffer_load_b64(rs, 512 + lane * 8, offset, crucible::kCacheSlcDlc);
    if constexpr (K == 4) b = crucible::LoadB128<crucible::kCacheSlcDlc>(rs, 512 + lane * 16, offset);
  }
  __device__ __forceinline__ void Store(uint32_t* lds, int lane) const {
    reinterpret_cast<Words4*>(lds)[lane] = a;
    if constexpr (K == 3) reinterpret_cast<Words2*>(lds + 128)[lane] = c;
    if constexpr (K == 4) reinterpret_cast<Words4*>(lds + 128)[lane] = b;
  }
};

// One wave computes 16 output columns for R rows that share an expert.
template <int K, int R>
__device__ __forceinline__ void Glm5NextMoeRowsSlab(
    __amdgpu_buffer_rsrc_t weights, __amdgpu_buffer_rsrc_t inputs, const uint32_t (&row_offset)[R],
    const ChannelStagger& order, int lane, uint32_t* wt, uint32_t* xs, float (&sum)[R][2]) {
  using Words2 = uint32_t __attribute__((ext_vector_type(2)));
  constexpr int kT = 8 * K, kChunk = 8;
  const int q = lane & 3;
  const crucible::LaneWindow<K> win(lane);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT;
  // The stagger moves in steps of 16 tiles. Each step has two chunks.
  const int n_chunks = order.count * 2;
  Glm5NextRowsWeights<K> next;
  Words2 x[R];
  // Loads return in order: request the small inputs before the weights of the same chunk.
  auto load = [&](int c) {
    const int tile = order(c >> 1) * 16 + (c & 1) * kChunk;
#pragma unroll
    for (int r = 0; r < R; ++r) x[r] = __builtin_amdgcn_raw_buffer_load_b64(inputs, lane * 8, row_offset[r] + tile * 32, 0);
    next.Load(weights, lane, tile * kT * 4);
  };
#pragma unroll
  for (int r = 0; r < R; ++r) sum[r][0] = sum[r][1] = 0.0f;
  load(0);
  for (int c = 0; c < n_chunks; ++c) {
#pragma unroll
    for (int r = 0; r < R; ++r) reinterpret_cast<Words2*>(xs + r * 64)[lane] = x[r];
    next.Store(wt, lane);
    crucible::GemmWaveSync();
    if (c + 1 < n_chunks) load(c + 1);
#pragma unroll
    for (int f = 0; f < kChunk; ++f) {
      const uint32_t* tile = wt + f * kT;
      __half2 p[4];
      Glm5NextTileDecodeSched<K>(tile[d0], tile[d1], 0u, win.shift, p);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        const uint32_t* in = xs + r * 64 + f * 8 + q;
        crucible::DualDot2(p, __builtin_bit_cast(__half2, in[0]), __builtin_bit_cast(__half2, in[4]), sum[r][0], sum[r][1]);
      }
    }
    crucible::GemmWaveSync();
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      sum[r][h] += __shfl_xor(sum[r][h], 1);
      sum[r][h] += __shfl_xor(sum[r][h], 2);
    }
  }
}
#endif

// The tasks are (group, matrix, 128 columns). Grid: min(512, tasks), Block: 256.
template <int K>
__global__ void __launch_bounds__(256) Glm5NextMoeRowsKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const Glm5NextMoeRowGroups* __restrict__ groups, int slots,
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b, float* __restrict__ part_a,
    float* __restrict__ part_b, int in_dim, int out_dim, int is_down) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = 8 * K;
  alignas(16) __shared__ uint32_t s_wt[8 * 8 * kT];
  alignas(16) __shared__ uint32_t s_xs[8 * kGlm5NextMoeRowsPerRead * 64];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int A = __builtin_amdgcn_readfirstlane(in_dim >> 4);
  const int n_steps = A >> 4;
  if (n_steps <= 0 || (A & 15) != 0) return;
  const int n_groups = __builtin_amdgcn_readfirstlane(out_dim >> 7);
  const int per_expert = (is_down ? 1 : 2) * n_groups;
  const int tasks = __builtin_amdgcn_readfirstlane(groups->count) * per_expert;
  const uint32_t row_bytes = static_cast<uint32_t>(in_dim) * 2u;
  uint32_t* wt = s_wt + wave * 8 * kT;
  uint32_t* xs = s_xs + wave * kGlm5NextMoeRowsPerRead * 64;

  for (int task = static_cast<int>(blockIdx.x); task < tasks; task += static_cast<int>(gridDim.x)) {
    const int u = task / per_expert;
    const int rest = task - u * per_expert;
    const int z = rest >= n_groups ? 1 : 0;
    const int grp = rest - z * n_groups;
    const int e = __builtin_amdgcn_readfirstlane(groups->expert[u]);
    const Glm5NextLinearRef lin = is_down ? experts[e].down : (z ? experts[e].up : experts[e].gate);
    if (__builtin_amdgcn_readfirstlane(lin.k) != K) continue;
    const int first = __builtin_amdgcn_readfirstlane(groups->start[u]);
    const int rows = __builtin_amdgcn_readfirstlane(groups->start[u + 1]) - first;
    const int b = grp * 8 + wave;
    const auto weights = crucible::StreamRsrc(
        Glm5NextUniformPtr(lin.tiles) + static_cast<size_t>(b) * static_cast<size_t>(A) * kT,
        static_cast<uint32_t>(A * kT * 4));
    const auto inputs = crucible::StreamRsrc(reinterpret_cast<const uint32_t*>(Glm5NextUniformPtr(z ? xh_b : xh_a)),
                                             static_cast<uint32_t>(slots) * row_bytes);
    // The phase of Glm5NextMoeIntArFastKernel<K>: it fixes the FP32 order of each sum.
    const int phase = wave * kGroupedWaveStride + GroupedChannelPhase(grp, z, e);
    const ChannelStagger order{n_steps, __builtin_amdgcn_readfirstlane(phase % n_steps)};
    float* part = z ? part_b : part_a;
    auto slab = [&]<int R>() {
      uint32_t offset[R];
      int slot[R];
#pragma unroll
      for (int r = 0; r < R; ++r) {
        slot[r] = __builtin_amdgcn_readfirstlane(groups->slot[first + r]);
        offset[r] = static_cast<uint32_t>(slot[r]) * row_bytes;
      }
      float sum[R][2];
      Glm5NextMoeRowsSlab<K, R>(weights, inputs, offset, order, lane, wt, xs, sum);
      if ((lane & 3) != 0) return;
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float* out = part + static_cast<size_t>(slot[r]) * static_cast<size_t>(out_dim) + 16 * b + (lane >> 2);
        out[0] = sum[r][0];
        out[8] = sum[r][1];
      }
    };
    switch (rows) {
      case 1: slab.template operator()<1>(); break;
      case 2: slab.template operator()<2>(); break;
      case 3: slab.template operator()<3>(); break;
      case 4: slab.template operator()<4>(); break;
      case 5: slab.template operator()<5>(); break;
      case 6: slab.template operator()<6>(); break;
      case 7: slab.template operator()<7>(); break;
      default: slab.template operator()<8>(); break;
    }
  }
#endif
}

// Launches one kernel for each bit width in k_mask (bits 2 to 4) on the groups of Glm5NextMoeRowGroupsKernel.
inline void LaunchGlm5NextMoeRows(uint32_t k_mask, const Glm5NextDeviceExpert* experts, const Glm5NextMoeRowGroups* groups,
                                  int slots, const __half* xh_a, const __half* xh_b, float* part_a, float* part_b,
                                  int in_dim, int out_dim, bool down, hipStream_t stream) {
  const dim3 grid(static_cast<unsigned>(std::min(512, slots * (down ? 1 : 2) * (out_dim / 128))));
  auto launch = [&]<int K>() {
    if ((k_mask & (1u << K)) == 0u) return;
    hipLaunchKernelGGL(Glm5NextMoeRowsKernel<K>, grid, dim3(256), 0, stream, experts, groups, slots, xh_a, xh_b, part_a,
                       part_b, in_dim, out_dim, down ? 1 : 0);
  };
  launch.template operator()<2>();
  launch.template operator()<3>();
  launch.template operator()<4>();
  HIP_OK(hipGetLastError());
}

// The same for the buckets of Glm5NextMoeDedupSmallBatchKernel, which reads a weight once for up to four rows.
inline void LaunchGlm5NextMoeFewRows(uint32_t k_mask, const Glm5NextDeviceExpert* experts, const Glm5NextMoeDedupBucket* buckets,
                                     const int* count, const __half* xh_a, const __half* xh_b, float* part_a, float* part_b,
                                     int in_dim, int out_dim, bool down, hipStream_t stream) {
  auto launch = [&]<int K>() {
    if ((k_mask & (1u << K)) == 0u) return;
    hipLaunchKernelGGL(Glm5NextMoeIntDedupFastKernel<K>, dim3(40u), dim3(256), 0, stream, experts, buckets, count, xh_a,
                       xh_b, part_a, part_b, in_dim, out_dim, down ? 1 : 0);
  };
  launch.template operator()<2>();
  launch.template operator()<3>();
  launch.template operator()<4>();
  HIP_OK(hipGetLastError());
}

// Stage 2b per-route parallel combine for top_k == 8 and small T (0-ULP exact with Glm5NextMoeDownOutCombineKernel).
// Launches one 256-thread block (8 warps, one warp per route k=0..7) per (token, 128-col output block), saturating 32 CUs
// at T=1 instead of 4 blocks, then warp 0 accumulates in exact ascending k=0..7 fmaf order. LDS: 4,128 B. SCRATCH=0.
__global__ void __launch_bounds__(256) Glm5NextMoeDownOutCombinePerRouteKernel(
    const Glm5NextDeviceExpert* __restrict__ experts, const int* __restrict__ topk_ids_txk,
    const float* __restrict__ topk_weights_txk, const float* __restrict__ part_down,
    const float* __restrict__ shared_out_txh, int T, int H, float* __restrict__ out_txh, int S = 1) {
  const int blocks_per_row = H >> 7;
  const int b = static_cast<int>(blockIdx.x);
  if (b >= T * blocks_per_row) return;
  const int t = b / blocks_per_row;
  const int blk = b - t * blocks_per_row;
  const int tid = static_cast<int>(threadIdx.x);
  const int k = tid >> 5;   // 0..7: route index
  const int lane = tid & 31;

  alignas(16) __shared__ float s_part[8][128];
  __shared__ float s_wt[8];

  const int tk = t * 8 + k;
  const int e = topk_ids_txk[tk];
  if (lane == 0) s_wt[k] = topk_weights_txk[tk];
  crucible::LinJob jd{};
  jd.svh = experts[e].down.svh;
  jd.partial = const_cast<float*>(part_down + static_cast<size_t>(tk) * static_cast<size_t>(S) * static_cast<size_t>(H));
  jd.O = H;
  jd.S = S;
  jd.R = 1;
  float vd[4];
  crucible::LinOutBlock(jd, 0, blk, vd);
  *reinterpret_cast<float4*>(&s_part[k][lane * 4]) = make_float4(vd[0], vd[1], vd[2], vd[3]);
  __syncthreads();

  if (k == 0) {
    const int c0 = blk * 128 + lane * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (shared_out_txh) {
      const float* sh = shared_out_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = sh[i];
    }
#pragma unroll
    for (int rk = 0; rk < 8; ++rk) {
      const float wt = s_wt[rk];
      const float4 v4 = *reinterpret_cast<const float4*>(&s_part[rk][lane * 4]);
      acc[0] = fmaf(wt, v4.x, acc[0]);
      acc[1] = fmaf(wt, v4.y, acc[1]);
      acc[2] = fmaf(wt, v4.z, acc[2]);
      acc[3] = fmaf(wt, v4.w, acc[3]);
    }
    float* dst = out_txh + static_cast<size_t>(t) * static_cast<size_t>(H) + c0;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = acc[i];
  }
}

}  // namespace crucible::glm5next
