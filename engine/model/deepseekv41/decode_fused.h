// EXL3 K=5 and K=6 projections of 1 to 6 rows with their input and output transforms in one launch.
// The general path takes three dependent launches for each projection, and most of them are too small to fill the GPU.
// The K-splits, the chunk order and the reduction order are those of Dsv41Exl3FastGemvKernel, so the bits are equal.
// A workgroup keeps its transformed input for several output groups, and each wave requests the first weights of the
// next group before it completes the present one. This keeps the memory busy between groups.
#pragma once

#include "gpu_kernels.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace crucible::deepseekv41 {

enum class Dsv41DecodeIn : int {
  kRows,    // src
  kSwiGlu,  // clamped SwiGLU of src (gate) and src_up, rounded to BF16
  kFp8,     // src after the block-32 FP8 activation quantizer
};

// One projection. Its workgroups start at `first`. Each split has `workers` workgroups, which share the output groups.
struct Dsv41DecodeJob {
  const uint32_t* tiles;
  const __half* in_scale;
  const __half* out_scale;
  const float* src;
  const float* src_up;
  float* partial;  // [splits, rows, out_dim], only for splits > 1
  float* dst;
  int in_dim, out_dim, src_stride, dst_stride;
  int splits, first, done, workers;
  Dsv41DecodeIn input;
};

inline constexpr int kDsv41DecodeJobs = 8;
inline constexpr int kDsv41DecodeRows = 6;
inline constexpr int kDsv41DecodeGroups = 512;
// Workgroups of one launch. A small matrix needs all its tasks in flight. A matrix with 256 output groups, or eight
// matrices, gives the best rate with one persistent workgroup for each compute unit.
inline constexpr int kDsv41DecodeAllTasks = 512;
inline constexpr int kDsv41DecodePersistent = 40;

struct Dsv41DecodeJobs {
  Dsv41DecodeJob job[kDsv41DecodeJobs];
  int count, round_bf16;
  float limit;
};

// Finished splits of each output group. Every launch leaves zeros. One stream runs all projections of a model.
static __device__ unsigned dsv41_decode_done[kDsv41DecodeGroups];

#if defined(__HIP_DEVICE_COMPILE__)
// Four adjacent columns of one input row. The wave holds 128 columns.
__device__ __forceinline__ void Dsv41DecodeInput4(const Dsv41DecodeJob& job, float limit, size_t at, float x[4]) {
  const float4 a = *reinterpret_cast<const float4*>(job.src + at);
  x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
  if (job.input == Dsv41DecodeIn::kSwiGlu) {
    const float4 b = *reinterpret_cast<const float4*>(job.src_up + at);
    const float up[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float gv = x[i], uv = up[i];
      if (limit > 0.0f) {
        uv = fminf(fmaxf(uv, -limit), limit);
        gv = fminf(gv, limit);
      }
      x[i] = Dsv41RoundBf16(gv / (1.0f + __expf(-gv)) * uv);
    }
  } else if (job.input == Dsv41DecodeIn::kFp8) {
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float scale = Dsv41FastRoundPow2Scale(fmaxf(1e-4f, amax) * (1.0f / 448.0f));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float clamped = fminf(fmaxf(x[i] / scale, -448.0f), 448.0f);
      x[i] = Dsv41RoundBf16(Dsv41F8E4M3FnToF32(Dsv41F32ToF8E4M3Fn(clamped)) * scale);
    }
  }
}

// Transforms the input span of one split for all rows: [R, span * 16] FP16 in LDS.
template <int R>
__device__ __forceinline__ void Dsv41DecodeStageInput(const Dsv41DecodeJob& job, float limit, int split, int n_chunks,
                                                      int lane, int wave, __half* xs) {
  for (int w = wave; w < R * n_chunks; w += 8) {
    const int r = w / n_chunks;
    const int c0 = (split * n_chunks + w - r * n_chunks) * 128 + lane * 4;
    float x[4], v[4];
    __half scale[4];
    Dsv41DecodeInput4(job, limit, static_cast<size_t>(r) * static_cast<size_t>(job.src_stride) + c0, x);
    crucible::LinScaleLane(Dsv41UniformPtr(job.in_scale), c0, scale);
    crucible::LinInLane<false, true>(x, scale, v);
    __half* d = xs + w * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) d[i] = __float2half(v[i] * crucible::kHadNorm);
  }
}

// Weights of the next eight tiles. They stay in registers while the tiles before them are in LDS.
template <int K>
struct Dsv41DecodeWords {
  using Words4 = uint32_t __attribute__((ext_vector_type(4)));
  using Words2 = uint32_t __attribute__((ext_vector_type(2)));
  static constexpr int kChunkBytes = 8 * crucible::TileDwords(K) * 4, kAux = kDsv41StreamOnceAux;
  Words4 low, high, last4;
  Words2 last2;

  __device__ __forceinline__ void Load(__amdgpu_buffer_rsrc_t weights, int lane, int chunk) {
    const int so = chunk * kChunkBytes;
    low = __builtin_amdgcn_raw_buffer_load_b128(weights, lane * 16, so, kAux);
    high = __builtin_amdgcn_raw_buffer_load_b128(weights, (32 + lane) * 16, so, kAux);
    if constexpr (K == 5) last2 = __builtin_amdgcn_raw_buffer_load_b64(weights, 256 * 4 + lane * 8, so, kAux);
    else last4 = __builtin_amdgcn_raw_buffer_load_b128(weights, (64 + lane) * 16, so, kAux);
  }
  __device__ __forceinline__ void Store(uint32_t* wt, int lane) const {
    reinterpret_cast<Words4*>(wt)[lane] = low;
    reinterpret_cast<Words4*>(wt)[32 + lane] = high;
    if constexpr (K == 5) reinterpret_cast<Words2*>(wt + 256)[lane] = last2;
    else reinterpret_cast<Words4*>(wt)[64 + lane] = last4;
  }
};

// Adds eight decoded tiles to the two column sums of each row.
template <int K, int R>
__device__ __forceinline__ void Dsv41DecodeChunk(const crucible::LaneWindow<K>& win, const uint32_t* wt, const uint32_t* x,
                                                 int row_words, float (&acc)[R][2]) {
  constexpr int kT = crucible::TileDwords(K);
  const int d0 = win.d0, d1 = (win.d0 + 1) % kT, d2 = (win.d0 + 2) % kT;
#pragma unroll
  for (int f = 0; f < 8; ++f) {
    const uint32_t* tile = wt + f * kT;
    __half2 p[4];
    crucible::DecodeLane<K, crucible::kMulTrue16, crucible::kCbMul1>(tile[d0], tile[d1], tile[d2], win.shift, p);
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const uint32_t* xr = x + r * row_words + f * 8;
      crucible::DualDot2(p, __builtin_bit_cast(__half2, xr[0]), __builtin_bit_cast(__half2, xr[4]), acc[r][0], acc[r][1]);
    }
  }
}

// Sums the splits of one output group and writes the transformed rows.
template <int R>
__device__ __forceinline__ void Dsv41DecodeStoreRows(const Dsv41DecodeJob& job, int round_bf16, const float* in,
                                                     size_t split_stride, size_t row_stride, int group, int lane, int wave) {
  if (wave >= R) return;
  const int c0 = group * 128 + lane * 4;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f}, y[4];
  const float* p = in + static_cast<size_t>(wave) * row_stride + lane * 4;
  if (job.splits == 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = p[i];
  } else {
    for (int s = 0; s < job.splits; ++s) {
#pragma unroll
      for (int i = 0; i < 4; ++i) sum[i] += p[static_cast<size_t>(s) * split_stride + i];
    }
  }
  __half scale[4];
  crucible::LinScaleLane(Dsv41UniformPtr(job.out_scale), c0, scale);
  crucible::LinOutLane<true>(sum, scale, y);
  float* out = job.dst + static_cast<size_t>(wave) * static_cast<size_t>(job.dst_stride) + c0;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = round_bf16 ? Dsv41RoundBf16(y[i]) : y[i];
}
#endif

// Grid: the sum of splits * workers over the jobs. Block: 256.
// The last workgroup of an output group adds the splits. Dynamic LDS: R * (in_dim / splits) FP16 values.
template <int K, int R>
__global__ void __launch_bounds__(256) Dsv41DecodeLinearKernel(Dsv41DecodeJobs jobs) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int kT = crucible::TileDwords(K);
  static_assert(R >= 1 && R <= kDsv41DecodeRows);
  extern __shared__ uint32_t s_xs[];
  alignas(16) __shared__ uint32_t s_wt[8 * 8 * kT];
  alignas(16) __shared__ float s_stage[R * 128];
  __shared__ int s_last;
  const int wg = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x), lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  int index = 0;
  while (index + 1 < jobs.count && wg >= jobs.job[index + 1].first) ++index;
  const Dsv41DecodeJob& job = jobs.job[__builtin_amdgcn_readfirstlane(index)];
  const int groups = job.out_dim >> 7, rel = wg - job.first, workers = __builtin_amdgcn_readfirstlane(job.workers);
  const int split = __builtin_amdgcn_readfirstlane(rel / workers);
  const int A = job.in_dim >> 4;
  const int n_chunks = __builtin_amdgcn_readfirstlane((A / job.splits) >> 3);
  const bool whole = job.splits == 1;
  const size_t row_stride = static_cast<size_t>(job.out_dim), split_stride = row_stride * R;

  Dsv41DecodeStageInput<R>(job, jobs.limit, split, n_chunks, lane, wave, reinterpret_cast<__half*>(s_xs));
  __syncthreads();

  const crucible::LaneWindow<K> win(lane);
  uint32_t* wt = s_wt + wave * 8 * kT;
  auto weights = [&](int group) {
    const size_t tile = static_cast<size_t>(group * 8 + wave) * static_cast<size_t>(A) + static_cast<size_t>(split * n_chunks * 8);
    return crucible::StreamRsrc(Dsv41UniformPtr(job.tiles) + tile * kT, static_cast<uint32_t>(n_chunks * 8 * kT * 4));
  };
  auto chunk = [&](int group, int i) { return (i + wave * 3 + group * 5 + split * 7) % n_chunks; };
  int group = __builtin_amdgcn_readfirstlane(rel - split * workers);
  Dsv41DecodeWords<K> next;
  next.Load(weights(group), lane, chunk(group, 0));
  for (; group < groups; group += workers) {
    const auto rs = weights(group);
    const int after = group + workers;
    float acc[R][2] = {};
    for (int i = 0; i < n_chunks; ++i) {
      next.Store(wt, lane);
      crucible::GemmWaveSync();
      if (i + 1 < n_chunks) next.Load(rs, lane, chunk(group, i + 1));
      else if (after < groups) next.Load(weights(after), lane, chunk(after, 0));
      Dsv41DecodeChunk<K, R>(win, wt, s_xs + chunk(group, i) * 64 + (lane & 3), n_chunks * 64, acc);
      crucible::GemmWaveSync();
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        acc[r][h] += __shfl_xor(acc[r][h], 1);
        acc[r][h] += __shfl_xor(acc[r][h], 2);
      }
    }
    if (whole) __syncthreads();  // The waves still read the stage of the group before.
    if ((lane & 3) == 0) {
      const int col = wave * 16 + (lane >> 2);
#pragma unroll
      for (int r = 0; r < R; ++r) {
        float* out = whole ? s_stage + r * 128 + col
                           : job.partial + static_cast<size_t>(split) * split_stride + static_cast<size_t>(r) * row_stride +
                                 group * 128 + col;
        out[0] = acc[r][0];
        out[8] = acc[r][1];
      }
    }
    if (whole) {
      __syncthreads();
      Dsv41DecodeStoreRows<R>(job, jobs.round_bf16, s_stage, 0, 128, group, lane, wave);
      continue;
    }
    // Every wave releases its own partial sums before the workgroup counts itself.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      unsigned* done = dsv41_decode_done + job.done + group;
      s_last = __hip_atomic_fetch_add(done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
               static_cast<unsigned>(job.splits - 1);
      if (s_last) __hip_atomic_store(done, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (!s_last) continue;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    Dsv41DecodeStoreRows<R>(job, jobs.round_bf16, job.partial + group * 128, split_stride, row_stride, group, lane, wave);
  }
#endif
}

// Collects up to eight projections with one K and one row count, then launches them together.
class Dsv41DecodeLaunch {
 public:
  Dsv41DecodeLaunch(int k, int rows, float* partial, size_t partial_cap)
      : k_(k), rows_(rows), partial_(partial), cap_(partial_cap), ok_((k == 5 || k == 6) && rows >= 1 && rows <= kDsv41DecodeRows) {}

  // False when a projection does not fit. The caller then uses the general path for all of them.
  bool Add(const Dsv41DeviceLinear& lin, int splits, const float* src, int src_stride, float* dst, int dst_stride,
           Dsv41DecodeIn input = Dsv41DecodeIn::kRows, const float* src_up = nullptr) {
    const int groups = lin.out_dim >> 7;
    const size_t need = splits > 1 ? static_cast<size_t>(splits) * static_cast<size_t>(rows_) * static_cast<size_t>(lin.out_dim) : 0;
    ok_ = ok_ && jobs_.count < kDsv41DecodeJobs && lin.exl3_k == k_ && (lin.in_dim & 127) == 0 && (lin.out_dim & 127) == 0 &&
          groups > 0 && splits > 0 && (lin.in_dim >> 7) >= splits && (lin.in_dim >> 7) % splits == 0 &&
          (splits == 1 || (partial_ && used_ + need <= cap_ && done_ + groups <= kDsv41DecodeGroups));
    const size_t row_lds = static_cast<size_t>(lin.in_dim / std::max(1, splits)) * sizeof(__half), lds = row_lds * static_cast<size_t>(rows_);
    // The same answer for every row count: a row then has the same order of additions in each batch.
    ok_ = ok_ && row_lds * kDsv41DecodeRows <= kMaxInputLds;
    if (!ok_) return false;
    jobs_.job[jobs_.count++] = {lin.tiles, lin.in_scale, lin.out_scale, src, src_up, partial_ + used_, dst, lin.in_dim,
                                lin.out_dim, src_stride, dst_stride, splits, 0, done_, 0, input};
    tasks_ += groups * splits;
    if (splits > 1) done_ += groups;
    used_ += need;
    lds_ = std::max(lds_, lds);
    return true;
  }

  bool Launch(bool round_bf16, float limit, hipStream_t stream, int workgroups = kDsv41DecodeAllTasks) {
    if (!ok_ || jobs_.count == 0) return false;
    // A workgroup serves `share` output groups of one split.
    const int share = std::max(1, (tasks_ + workgroups / 2) / workgroups);
    grid_ = 0;
    for (int i = 0; i < jobs_.count; ++i) {
      auto& job = jobs_.job[i];
      job.workers = ((job.out_dim >> 7) + share - 1) / share;
      job.first = grid_;
      grid_ += job.workers * job.splits;
    }
    jobs_.round_bf16 = round_bf16 ? 1 : 0;
    jobs_.limit = limit;
    if (k_ == 5) LaunchRows<5>(stream);
    else LaunchRows<6>(stream);
    HIP_OK(hipGetLastError());
    return true;
  }

 private:
  static constexpr size_t kMaxInputLds = 32768;

  template <int K>
  void LaunchRows(hipStream_t stream) {
    auto launch = [&]<int R>() {
      hipLaunchKernelGGL((Dsv41DecodeLinearKernel<K, R>), dim3(static_cast<unsigned>(grid_)), dim3(256), lds_, stream, jobs_);
    };
    switch (rows_) {
      case 1: launch.template operator()<1>(); break;
      case 2: launch.template operator()<2>(); break;
      case 3: launch.template operator()<3>(); break;
      case 4: launch.template operator()<4>(); break;
      case 5: launch.template operator()<5>(); break;
      default: launch.template operator()<6>(); break;
    }
  }

  Dsv41DecodeJobs jobs_{};
  int k_, rows_, tasks_ = 0, grid_ = 0, done_ = 0;
  float* partial_;
  size_t cap_, used_ = 0, lds_ = 0;
  bool ok_;
};

namespace gpu_detail {

// K splits of one decode GEMV: fill all 40 CUs / 160 SIMDs (>= 200 WGs) and keep >= 2 chunks per split so the
// prefetch of the next chunk overlaps the present one.
inline int DecodeSplits(int in_dim, int out_dim, int rows, size_t part_cap) {
  const int n_blocks = out_dim >> 7, n_chunks = in_dim >> 7;
  if (part_cap == 0 || n_blocks >= 160) return 1;
  const int min_chunks = n_blocks <= 6 ? 1 : 2;
  for (int cand : {20, 16, 10, 8, 5, 4, 2}) {
    if (n_chunks % cand == 0 && n_chunks / cand >= min_chunks && n_blocks * cand <= 360 &&
        static_cast<size_t>(cand) * static_cast<size_t>(rows) * static_cast<size_t>(out_dim) <= part_cap) {
      return cand;
    }
  }
  return 1;
}

// The helpers below serve default mode only. Each returns false, with no launch, when the general path must run.

inline bool RunFusedProjection(const Dsv41DeviceLinear& lin, const float* src, int rows, bool round_bf16, float* part,
                               size_t part_cap, float* dst, hipStream_t stream) {
  Dsv41DecodeLaunch launch(lin.exl3_k, rows, part, part_cap);
  const int splits = DecodeSplits(lin.in_dim, lin.out_dim, rows, part_cap);
  launch.Add(lin, splits, src, lin.in_dim, dst, lin.out_dim);
  return launch.Launch(round_bf16, 0.0f, stream, splits == 1 ? kDsv41DecodePersistent : kDsv41DecodeAllTasks);
}

// Two projections of the same rows.
inline bool RunFusedPair(const Dsv41DeviceLinear& a, const Dsv41DeviceLinear& b, const float* src, int rows, float* part,
                         size_t part_cap, float* dst_a, float* dst_b, hipStream_t stream) {
  Dsv41DecodeLaunch launch(a.exl3_k, rows, part, part_cap);
  launch.Add(a, DecodeSplits(a.in_dim, a.out_dim, rows, part_cap), src, a.in_dim, dst_a, a.out_dim);
  launch.Add(b, DecodeSplits(b.in_dim, b.out_dim, rows, part_cap), src, b.in_dim, dst_b, b.out_dim);
  return launch.Launch(true, 0.0f, stream);
}

// The grouped output projection, with the activation quantizer of its input when `quantize` is set.
inline bool RunFusedWoA(const std::vector<Dsv41DeviceLinear>& groups, const float* src, int rows, bool quantize, float* part,
                        size_t part_cap, float* dst, hipStream_t stream) {
  const int n = static_cast<int>(groups.size());
  const int in = groups.front().in_dim, out = groups.front().out_dim, chunks = in >> 7;
  int splits = 1;
  for (int cand : {4, 2}) {
    if (chunks % cand == 0 && chunks / cand >= 2 &&
        static_cast<size_t>(cand * n) * static_cast<size_t>(rows) * static_cast<size_t>(out) <= part_cap) {
      splits = cand;
      break;
    }
  }
  Dsv41DecodeLaunch launch(groups.front().exl3_k, rows, part, part_cap);
  for (int i = 0; i < n; ++i) {
    launch.Add(groups[static_cast<size_t>(i)], splits, src + static_cast<size_t>(i) * static_cast<size_t>(in), n * in,
               dst + static_cast<size_t>(i) * static_cast<size_t>(out), n * out,
               quantize ? Dsv41DecodeIn::kFp8 : Dsv41DecodeIn::kRows);
  }
  return launch.Launch(true, 0.0f, stream, kDsv41DecodePersistent);
}

// Gate and up projections of a dense SwiGLU expert, then its activation and down projection: two launches.
inline bool RunFusedSwiGlu(const Dsv41DeviceExpert& ffn, const float* src, int rows, float limit, float* part, size_t part_cap,
                           float* gate, float* up, float* dst, hipStream_t stream) {
  const auto &w1 = ffn.w1, &w2 = ffn.w2, &w3 = ffn.w3;
  const int chunks = w1.in_dim >> 7, groups = w1.out_dim >> 7;
  int splits = 1;
  for (int cand : {8, 5, 4, 2}) {
    if (chunks % cand == 0 && chunks / cand >= 2 && 2 * groups * cand <= 360 &&
        static_cast<size_t>(cand) * static_cast<size_t>(rows) * static_cast<size_t>(w1.out_dim) <= part_cap / 2) {
      splits = cand;
      break;
    }
  }
  Dsv41DecodeLaunch pair(w1.exl3_k, rows, part, part_cap), down(w2.exl3_k, rows, part, part_cap);
  pair.Add(w1, splits, src, w1.in_dim, gate, w1.out_dim);
  pair.Add(w3, splits, src, w3.in_dim, up, w3.out_dim);
  if (!down.Add(w2, DecodeSplits(w2.in_dim, w2.out_dim, rows, part_cap), gate, w2.in_dim, dst, w2.out_dim,
                Dsv41DecodeIn::kSwiGlu, up)) {
    return false;
  }
  return pair.Launch(true, 0.0f, stream) && down.Launch(true, limit, stream);
}

}  // namespace gpu_detail

}  // namespace crucible::deepseekv41
