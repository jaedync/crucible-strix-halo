// Group equal experts on the device. The inverse map preserves the original router order.
#pragma once

#include "gpu_state.h"

namespace crucible::inkling2 {

__global__ void __launch_bounds__(128) InklingMoeGroupKernel(
    const int* ids, int slots, bool wide, int bound, ExpertGroup* tasks, int* perm, int* inverse,
    bool single_read = false) {
  const int tid = threadIdx.x;
  // Reuse inverse for per-slot ordinals so slots up to kMaxGroupedSlots (16384) need 0 dynamic LDS.
  __shared__ int count[128], start[128], next_row, next_group;
  count[tid] = 0;
  if (!tid) next_row = next_group = 0;
  __syncthreads();
  for (int i = tid; i < slots; i += 128) inverse[i] = atomicAdd(count + ids[i], 1);
  __syncthreads();
  int left = count[tid];
  if (left) {
    int row = start[tid] = atomicAdd(&next_row, left);
    // Verification routes at most one row per token to any expert. Splitting 7 into
    // 4 + 2 + 1 would fetch the same matrix three times.
    const bool one = single_read && wide && left <= 8;
    int group = atomicAdd(&next_group, one ? 1 : ExpertGroupCount(left, wide));
    while (left) {
      const int n = one ? left : ExpertGroupRows(left, wide);
      tasks[group++] = {tid, row, n};
      left -= n;
      row += n;
    }
  }
  __syncthreads();
  for (int i = next_group + tid; i < bound; i += 128) tasks[i] = {};
  for (int i = tid; i < slots; i += 128) {
    const int row = start[ids[i]] + inverse[i];
    perm[row] = i;
    inverse[i] = row;
  }
}

__global__ void __launch_bounds__(256) InklingGatherExpertInputsKernel(
    const float* input, const int* perm, int top_k, int d, float* output) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  const int row = blockIdx.y;
  if (i < d) output[size_t(row) * d + i] = input[size_t(perm[row] / top_k) * d + i];
}

inline int GroupExpertInputs(Inkling2DeviceWorkspace& ws, int slots, bool wide, hipStream_t stream,
                             bool single_read = false) {
  const auto& g = ws.geom;
  const int bound = ExpertGroupBound(slots, g.n_experts, wide);
  InklingMoeGroupKernel<<<1, 128, 0, stream>>>(
      ws.top_k_idx, slots, wide, bound, ws.groups, ws.sorted_slots, ws.packed_rows, single_read);
  HIP_OK(hipGetLastError());
  // Down projection is the first writer after gate/up consumes this temporary input.
  InklingGatherExpertInputsKernel<<<dim3((g.hidden + 255) / 256, slots), 256, 0, stream>>>(
      ws.mlp_in, ws.sorted_slots, g.top_k, g.hidden, ws.expert_out);
  HIP_OK(hipGetLastError());
  return bound;
}

}  // namespace crucible::inkling2
