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

template <int Rows>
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
  RoutedDot<Rows>(p.k, job, {0, 0, blk * 8, 8}, xs);
  __syncthreads();
  const int wave = threadIdx.x / 32;
  if (wave < Rows) crucible::LinWriteBlock(job, wave, blk);
}

inline void LaunchExl3Projections(const Exl3ProjectionBatch& batch, int rows, hipStream_t stream) {
  if (!batch.count || rows <= 0) throw std::invalid_argument("inkling2: empty EXL3 batch");
  int max_k = 0;
  for (int i = 0; i < batch.count; ++i) max_k = std::max(max_k, batch.jobs[i].k);
  const int cap = (rows >= 16 && max_k <= kExl3Row8MaxK) ? 8 : 4;
  for (int first = 0; first < rows;) {
    const int width = Exl3ChunkRows(batch.in, rows - first, cap);
    const int tiles = std::min((rows - first) / width, 65535);
    const dim3 grid(batch.blocks, tiles);
    const size_t bytes = size_t(width) * batch.in * sizeof(__half);
    if (width == 8) InklingProjectionKernel<8><<<grid, 256, bytes, stream>>>(batch, first);
    else if (width == 4) InklingProjectionKernel<4><<<grid, 256, bytes, stream>>>(batch, first);
    else if (width == 2) InklingProjectionKernel<2><<<grid, 256, bytes, stream>>>(batch, first);
    else InklingProjectionKernel<1><<<grid, 256, bytes, stream>>>(batch, first);
    HIP_OK(hipGetLastError());
    first += tiles * width;
  }
}

}  // namespace crucible::inkling2
