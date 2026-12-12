// Parallel candidate selection for keyed sampling. The target and draft use the same
// CPU filters and keyed draw as full logits, including the order of double sums.
#pragma once
#include "../gfx1151/pinned_buffer.h"
#include "sampling.h"

namespace crucible::sampling {
namespace shortlist {

constexpr int kShards = 256, kThreads = 256, kCapacity = 256;
static_assert(kShortlistMaxK <= kShards && kShards == kThreads);
struct Bounds { float maxima[kShards], floor; };
struct Packet {
  int count, invalid;
  struct Item { int token; float value; } items[kCapacity];
};

// Each shard covers a disjoint set of logits. Its maximum is a witness for at least
// one token at this score, so the k-th shard maximum cannot exceed the true k-th logit.
__global__ void __launch_bounds__(kThreads) Maxima(const float* logits, int stride, int vocab, Bounds* bounds) {
  const int t = threadIdx.x, row = blockIdx.y, shard = blockIdx.x;
  __shared__ float waves[kThreads / 32];
  float best = -INFINITY;
  for (int i = shard * kThreads + t; i < vocab; i += kShards * kThreads)
    best = fmaxf(best, logits[row * stride + i]);
  for (int d = 16; d; d >>= 1) best = fmaxf(best, __shfl_xor(best, d));
  if ((t & 31) == 0) waves[t / 32] = best;
  __syncthreads();
  if (t < 32) {
    best = t < kThreads / 32 ? waves[t] : -INFINITY;
    for (int d = 16; d; d >>= 1) best = fmaxf(best, __shfl_xor(best, d));
    if (!t) bounds[row].maxima[shard] = best;
  }
}

__global__ void __launch_bounds__(kThreads) Threshold(Bounds* bounds, Packet* out, int k) {
  const int t = threadIdx.x, row = blockIdx.x;
  __shared__ float m[kShards];
  const float value = m[t] = bounds[row].maxima[t];
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int i = 0; i < kShards; ++i) rank += m[i] > value || (m[i] == value && i < t);
  if (rank == k - 1) bounds[row].floor = value;
  if (!t) out[row].count = out[row].invalid = 0;
}

// Keep *all* ties. A concentrated row can exceed the packet; report its full count
// so the caller falls back to the complete logits instead of sampling a truncated set.
__global__ void __launch_bounds__(kThreads) Collect(const float* logits, int stride, int vocab,
                                                    const int* mapping, bool individual,
                                                    const Bounds* bounds, Packet* out) {
  const int t = threadIdx.x, row = blockIdx.y, lane = t & 31;
  const float floor = bounds[row].floor;
  for (int base = blockIdx.x * kThreads; base < vocab; base += kShards * kThreads) {
    const int i = base + t;
    const float v = i < vocab ? logits[row * stride + i] : -INFINITY;
    if (isnan(v) || v == INFINITY) atomicExch(&out[row].invalid, 1);
    const unsigned mask = __ballot(v >= floor && isfinite(v));
    if (!mask) continue;
    const int start = lane == 0 ? atomicAdd(&out[row].count, __popc(mask)) : 0;
    const int pos = __shfl(start, 0) + __popc(mask & ((1u << lane) - 1));
    if ((mask & (1u << lane)) && pos < kCapacity) {
      const int token = !mapping ? i : individual ? mapping[i] : mapping[i / 128] * 128 + i % 128;
      out[row].items[pos] = {token, v};
    }
  }
}
}  // namespace shortlist

class GpuShortlist {
 public:
  GpuShortlist() = default;
  GpuShortlist(const GpuShortlist&) = delete;
  GpuShortlist& operator=(const GpuShortlist&) = delete;
  ~GpuShortlist() { if (device_) HIP_OK_CLEANUP(hipFree(device_)); }

  uint64_t Rows() const { return rows_; }
  uint64_t Fallbacks() const { return fallbacks_; }

  CandidateRows Select(const float* logits, int rows, int stride, int vocab, int k,
                       const int* mapping = nullptr, bool individual = false) {
    using namespace shortlist;
    if (rows < 1 || rows > kPackedRows || k < 1 || k > kShortlistMaxK || vocab <= k || stride < vocab) return {};
    if (!device_) HIP_OK(hipMalloc(&device_, sizeof(Storage)));
    const dim3 grid(kShards, rows);
    Maxima<<<grid, kThreads>>>(logits, stride, vocab, device_->bounds);
    Threshold<<<rows, kThreads>>>(device_->bounds, device_->out, std::max(k, 2));
    Collect<<<grid, kThreads>>>(logits, stride, vocab, mapping, individual, device_->bounds, device_->out);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(host_.data(), device_->out, size_t(rows) * sizeof(Packet), hipMemcpyDeviceToHost));
    CandidateRows result(rows);
    for (int r = 0; r < rows; ++r) {
      const Packet& p = host_.data()[r];
      if (p.invalid || p.count < 1 || p.count > kCapacity) { ++fallbacks_; return {}; }
      result[r].reserve(p.count);
      for (int i = 0; i < p.count; ++i) result[r].push_back({p.items[i].token, p.items[i].value});
    }
    rows_ += rows;
    return result;
  }

 private:
  uint64_t rows_ = 0, fallbacks_ = 0;
  struct Storage {
    shortlist::Bounds bounds[kPackedRows];
    shortlist::Packet out[kPackedRows];
  };
  Storage* device_ = nullptr;
  PinnedBuffer<shortlist::Packet, kPackedRows> host_;
};
}  // namespace crucible::sampling
