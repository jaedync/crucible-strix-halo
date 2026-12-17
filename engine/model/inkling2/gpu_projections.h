// Disjoint 128-column tiles let each workgroup transform and store its own partials.
#pragma once

#include "gpu_packed_experts.h"

namespace crucible::inkling2 {

struct Exl3Projection {
  const uint32_t* tiles;
  const __half* suh;
  const __half* svh;
  const float* input;
  float* output;
  int k, width, first;
};

struct Exl3ProjectionBatch {
  Exl3Projection jobs[5]{};
  int count = 0, blocks = 0, in = 0;

  void Add(const Inkling2LinearRef& lin, const float* x, float* y, int expected_in, int expected_out) {
    if (count >= 5 || (count && in != expected_in) || lin.in_dim != expected_in || lin.out_dim != expected_out ||
        expected_in <= 0 || expected_in > 32768 || expected_in % 128 || expected_out <= 0 || expected_out % 128 ||
        !lin.IsExl3() || !crucible::LoadableDecodeK(lin.k) || !lin.suh || !lin.svh || !x || !y) {
      throw std::invalid_argument("inkling2: invalid EXL3 projection batch");
    }
    in = expected_in;
    jobs[count++] = {lin.tiles, lin.suh, lin.svh, x, y, lin.k, expected_out, blocks};
    blocks += expected_out / 128;
  }
};

template <int Rows, bool Stream = false>
__global__ void __launch_bounds__(256) InklingProjectionKernel(const Exl3ProjectionBatch batch, int first) {
  extern __shared__ uint32_t xs[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first;
  const size_t row = first + size_t(blockIdx.y) * Rows;
  crucible::LinJob job{};
  job.tiles = p.tiles;
  job.suh = p.suh;
  job.svh = p.svh;
  job.src = p.input + row * batch.in;
  job.partial = job.dst = p.output + row * p.width;
  job.I = job.lds = batch.in;
  job.O = job.ldd = p.width;
  job.S = 1;
  job.R = Rows;
  job.epi = crucible::kEpiStore;
  RoutedDot<Rows, Stream>(p.k, job, {0, 0, blk * 8, 8}, xs);
  __syncthreads();
  const int wave = threadIdx.x / 32;
  if (wave < Rows) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchExl3Projections(const Exl3ProjectionBatch& batch, int rows, hipStream_t stream) {
  if (!batch.count || rows <= 0) throw std::invalid_argument("inkling2: empty EXL3 batch");
  int max_k = 0;
  for (int i = 0; i < batch.count; ++i) max_k = std::max(max_k, batch.jobs[i].k);
  const int cap = (rows >= 8 && max_k <= kExl3Row8MaxK) ? 8 : 4;
  for (int first = 0; first < rows;) {
    const int width = Exl3ChunkRows(batch.in, rows - first, cap);
    const int tiles = std::min((rows - first) / width, 65535);
    const dim3 grid(batch.blocks, tiles);
    const size_t bytes = size_t(width) * batch.in * sizeof(__half);
    if (width == 8) InklingProjectionKernel<8><<<grid, 256, bytes, stream>>>(batch, first);
    else if (width == 4) InklingProjectionKernel<4><<<grid, 256, bytes, stream>>>(batch, first);
    else if (width == 2) InklingProjectionKernel<2><<<grid, 256, bytes, stream>>>(batch, first);
    else if (rows == 1) InklingProjectionKernel<1, true><<<grid, 256, bytes, stream>>>(batch, first);
    else InklingProjectionKernel<1><<<grid, 256, bytes, stream>>>(batch, first);
    HIP_OK(hipGetLastError());
    first += tiles * width;
  }
}

// Split-K B=1 EXL3 projection batch (non-exact only; off under CRUCIBLE_EXACT=1).
// Eliminates wave-tail and under-occupancy on B=1 projections (wo: 18->72 blocks, qkvrg: 67->134 blocks).
__global__ void __launch_bounds__(256) InklingProjectionSplit1Kernel(
    const Exl3ProjectionBatch batch, float* __restrict__ partial, int splits) {
  extern __shared__ uint32_t xs[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first;
  const int s = int(blockIdx.y);
  const int total_o = batch.blocks * 128;
  crucible::LinJob job{};
  job.tiles = p.tiles;
  job.suh = p.suh;
  job.svh = p.svh;
  job.src = p.input;
  // Offset partial so block blk of job index writes to [s * total_o + (p.first + blk) * 128].
  job.partial = partial + size_t(p.first) * 128;
  job.dst = p.output;
  job.I = job.lds = batch.in;
  job.O = total_o;
  job.ldd = p.width;
  job.S = splits;
  job.R = 1;
  job.epi = crucible::kEpiStore;
  RoutedDot<1, true>(p.k, job, {0, s, blk * 8, 8}, xs);
}

__global__ void __launch_bounds__(32) InklingProjectionSplit1ReduceKernel(
    const Exl3ProjectionBatch batch, const float* __restrict__ partial, int splits) {
  const int gblk = int(blockIdx.x);
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first;
  const int lane = threadIdx.x & 31;
  const int total_o = batch.blocks * 128;
  const int gcol = gblk * 128 + lane * 4;
  float sum[4] = {};
  for (int s = 0; s < splits; ++s) {
    const float* sp = partial + size_t(s) * total_o + gcol;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] += sp[i];
  }
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);
  float v[4];
  crucible::LinOutLaneAt(sum, sv_h, v, lane);
  float* d = p.output + oc0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = v[i];
}

inline bool LaunchExl3ProjectionsSplit1(const Exl3ProjectionBatch& batch, float* partial, size_t partial_cap_floats,
                                        int splits, hipStream_t stream) {
  if (batch.count <= 0 || batch.count > 5 || batch.blocks <= 0 || !partial || splits < 2 || (batch.in & 15) != 0) {
    return false;
  }
  const int a = batch.in >> 4;
  if (a <= 0 || (a % splits) != 0 || ((a / splits) % crucible::kPrefetch) != 0) return false;
  const size_t need = size_t(splits) * size_t(batch.blocks) * 128;
  if (need > partial_cap_floats) return false;
  const size_t lds_bytes = size_t((a / splits) * 16) * sizeof(__half);
  if (lds_bytes > 49152) return false;
  InklingProjectionSplit1Kernel<<<dim3(batch.blocks, splits), 256, lds_bytes, stream>>>(batch, partial, splits);
  HIP_OK(hipGetLastError());
  InklingProjectionSplit1ReduceKernel<<<batch.blocks, 32, 0, stream>>>(batch, partial, splits);
  HIP_OK(hipGetLastError());
  return true;
}

// Split-K B=8 EXL3 projection batch (non-exact only; off under CRUCIBLE_EXACT=1).
// Cuts dynamic LDS on wo (48 KiB -> 12 KiB, 18 -> 72 blocks) and qkvrg (36 KiB -> 18 KiB, 67 -> 134 blocks),
// raising occupancy from 1 WG/CU (8 waves/CU) to 2 WGs/CU (16 waves/CU) on both B=8 AR and B=1 --dflash!
__global__ void __launch_bounds__(256) InklingProjectionSplit8Kernel(
    const Exl3ProjectionBatch batch, float* __restrict__ partial, int splits) {
  extern __shared__ uint32_t xs[];
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && int(blockIdx.x) >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = int(blockIdx.x) - p.first;
  const int s = int(blockIdx.y);
  const int total_o = batch.blocks * 128;
  crucible::LinJob job{};
  job.tiles = p.tiles;
  job.suh = p.suh;
  job.svh = p.svh;
  job.src = p.input;
  // partial layout: [s][r][gcol], stride O = total_o so each job's blocks write disjoint column ranges.
  job.partial = partial + size_t(p.first) * 128;
  job.dst = p.output;
  job.I = job.lds = batch.in;
  job.O = total_o;
  job.ldd = p.width;
  job.S = splits;
  job.R = 8;
  job.epi = crucible::kEpiStore;
  RoutedDot<8, true>(p.k, job, {0, s, blk * 8, 8}, xs);
}

__global__ void __launch_bounds__(256) InklingProjectionSplit8ReduceKernel(
    const Exl3ProjectionBatch batch, const float* __restrict__ partial, int splits) {
  const int gblk = int(blockIdx.x);
  int index = 0;
#pragma unroll
  for (int i = 1; i < 5; ++i) {
    if (i < batch.count && gblk >= batch.jobs[i].first) index = i;
  }
  const auto& p = batch.jobs[index];
  const int blk = gblk - p.first;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int total_o = batch.blocks * 128;
  const int gcol = gblk * 128 + lane * 4;
  float sum[4] = {};
  for (int s = 0; s < splits; ++s) {
    const float* sp = partial + (size_t(s) * 8 + size_t(wave)) * total_o + gcol;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] += sp[i];
  }
  const int oc0 = blk * 128 + lane * 4;
  __half sv_h[4];
  crucible::LinScaleLane(p.svh, oc0, sv_h);
  float v[4];
  crucible::LinOutLaneAt(sum, sv_h, v, lane);
  float* d = p.output + size_t(wave) * p.width + oc0;
#pragma unroll
  for (int i = 0; i < 4; ++i) d[i] = v[i];
}

inline bool LaunchExl3ProjectionsSplit8(const Exl3ProjectionBatch& batch, float* partial, size_t partial_cap_floats,
                                        int splits, hipStream_t stream) {
  if (batch.count <= 0 || batch.count > 5 || batch.blocks <= 0 || !partial || splits < 2 || (batch.in & 15) != 0) {
    return false;
  }
  int max_k = 0;
  for (int i = 0; i < batch.count; ++i) max_k = std::max(max_k, batch.jobs[i].k);
  if (max_k > kExl3Row8MaxK) return false;
  const int a = batch.in >> 4;
  if (a <= 0 || (a % splits) != 0 || ((a / splits) % crucible::kPrefetch) != 0) return false;
  const size_t need = size_t(splits) * 8u * size_t(batch.blocks) * 128u;
  if (need > partial_cap_floats) return false;
  const size_t lds_bytes = size_t(8) * size_t((a / splits) * 16) * sizeof(__half);
  if (lds_bytes > 49152) return false;
  InklingProjectionSplit8Kernel<<<dim3(batch.blocks, splits), 256, lds_bytes, stream>>>(batch, partial, splits);
  HIP_OK(hipGetLastError());
  InklingProjectionSplit8ReduceKernel<<<batch.blocks, 256, 0, stream>>>(batch, partial, splits);
  HIP_OK(hipGetLastError());
  return true;
}

}  // namespace crucible::inkling2
