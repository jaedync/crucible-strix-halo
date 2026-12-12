// Parallel candidate selection for keyed sampling (neutral and penalty-aware).
// The target and draft use the same CPU filters, penalties, and keyed draw as full logits,
// including exact double summation order.
#pragma once
#include "../gfx1151/pinned_buffer.h"
#include "sampling_penalty.h"

namespace crucible::sampling {
namespace shortlist {

constexpr int kShards = 256, kThreads = 256, kBlocks = 64;
static_assert(kShortlistMaxK <= kShards && kShards == kThreads);
static_assert(kShortlistMaxRows == kPackedRows);
struct Bounds { float partial[kBlocks][kShards], floor; };

// Assign token index i to shard (i % 256). Every 256 consecutive tokens (such as ASCII and common
// subwords) land in 256 distinct shards with zero collisions while every wave reads contiguous
// 128-byte cache lines. Each shard's maximum witnesses at least one token at that score, so the
// k-th shard maximum cannot exceed the true k-th raw logit.
__global__ void __launch_bounds__(kThreads) Maxima(const float* __restrict__ logits, int stride, int vocab,
                                                   ShortlistRowSpecs specs, Bounds* __restrict__ bounds) {
  const int row = blockIdx.y;
  if (specs.k[row] == 0) return;
  const int t = threadIdx.x, blk = blockIdx.x;
  const float* row_logits = logits + size_t(row) * stride;
  float best = -INFINITY;
  for (int i = blk * kThreads + t; i < vocab; i += kBlocks * kThreads)
    best = fmaxf(best, row_logits[i]);
  bounds[row].partial[blk][t] = best;
}

__global__ void __launch_bounds__(kThreads) Threshold(Bounds* __restrict__ bounds, ShortlistPacket* __restrict__ out,
                                                      ShortlistRowSpecs specs) {
  const int t = threadIdx.x, row = blockIdx.x;
  const int k = int(specs.k[row]);
  if (k == 0) {
    if (!t) { out[row].count = 0; out[row].invalid = 1; out[row].cutoff = INFINITY; out[row].pad = 0; }
    return;
  }
  const int k_eff = k < 2 ? 2 : k;
  float value = -INFINITY;
#pragma unroll 8
  for (int b = 0; b < kBlocks; ++b) value = fmaxf(value, bounds[row].partial[b][t]);
  __shared__ float m[kShards];
  m[t] = value;
  __syncthreads();
  int rank = 0;
#pragma unroll 8
  for (int i = 0; i < kShards; ++i) rank += m[i] > value || (m[i] == value && i < t);
  if (rank == k_eff - 1) {
    const float bound = value - specs.margin[row];
    // Never emit a subnormal cutoff so GPU and host comparisons agree even under FTZ hardware.
    const float cutoff = fabsf(bound) < 0x1p-126f ? -0x1p-126f : bound;
    bounds[row].floor = cutoff;
    out[row].cutoff = cutoff;
  }
  if (!t) { out[row].count = 0; out[row].invalid = 0; out[row].pad = 0; }
}

// Keep *all* ties at or above the cutoff. A concentrated row can exceed kShortlistCapacity;
// report its full count so the host falls back to the complete 1-row copy instead of truncating.
__global__ void __launch_bounds__(kThreads) Collect(const float* __restrict__ logits, int stride, int vocab,
                                                    const int* __restrict__ mapping, bool individual,
                                                    ShortlistRowSpecs specs, const Bounds* __restrict__ bounds,
                                                    ShortlistPacket* __restrict__ out) {
  const int row = blockIdx.y;
  if (specs.k[row] == 0) return;
  const int t = threadIdx.x, lane = t & 31;
  const float floor = bounds[row].floor;
  const float* row_logits = logits + size_t(row) * stride;
  for (int base = blockIdx.x * kThreads; base < vocab; base += kBlocks * kThreads) {
    const int i = base + t;
    const float v = i < vocab ? row_logits[i] : -INFINITY;
    if (isnan(v) || v == INFINITY) atomicExch(&out[row].invalid, 1);
    const unsigned mask = __ballot(v >= floor && isfinite(v));
    if (!mask) continue;
    const int start = lane == 0 ? atomicAdd(&out[row].count, __popc(mask)) : 0;
    const int pos = __shfl(start, 0) + __popc(mask & ((1u << lane) - 1));
    if ((mask & (1u << lane)) && pos < kShortlistCapacity) {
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

  // Select per-row shortlist packets into the pinned staging buffer. The returned borrowed span
  // remains valid until the next Select/SelectPackets call on this GpuShortlist instance.
  ShortlistPackets SelectPackets(const float* logits, int rows, int stride, int vocab,
                                 const ShortlistRowSpecs& specs,
                                 const int* mapping = nullptr, bool individual = false) {
    using namespace shortlist;
    if (!logits || rows < 1 || rows > kPackedRows || vocab < 2 || stride < vocab) return {};
    int active_rows = 0;
    for (int r = 0; r < rows; ++r) {
      if (specs.k[r] == 0) continue;
      if (int(specs.k[r]) > kShortlistMaxK || vocab <= int(specs.k[r]) ||
          !std::isfinite(specs.margin[r]) || specs.margin[r] < 0.f)
        return {};
      ++active_rows;
    }
    if (active_rows == 0) return {};
    if (!device_) HIP_OK(hipMalloc(&device_, sizeof(Storage)));
    const dim3 grid(kBlocks, rows);
    Maxima<<<grid, kThreads>>>(logits, stride, vocab, specs, device_->bounds);
    Threshold<<<rows, kThreads>>>(device_->bounds, device_->out, specs);
    Collect<<<grid, kThreads>>>(logits, stride, vocab, mapping, individual, specs, device_->bounds, device_->out);
    HIP_OK(hipGetLastError());
    HIP_OK(hipMemcpy(host_.data(), device_->out, size_t(rows) * sizeof(ShortlistPacket), hipMemcpyDeviceToHost));
    for (int r = 0; r < rows; ++r) {
      if (specs.k[r] == 0) continue;
      const ShortlistPacket& p = host_.data()[r];
      if (p.invalid || p.count < 1 || p.count > kShortlistCapacity) ++fallbacks_;
      else ++rows_;
    }
    return {host_.data(), size_t(rows)};
  }

  // Backward-compatible neutral top-k shortlist returning materialized CandidateRows.
  CandidateRows Select(const float* logits, int rows, int stride, int vocab, int k,
                       const int* mapping = nullptr, bool individual = false) {
    if (rows < 1 || rows > kPackedRows || k < 1 || k > kShortlistMaxK || vocab <= k || stride < vocab) return {};
    ShortlistRowSpecs specs{};
    for (int r = 0; r < rows; ++r) { specs.k[r] = uint8_t(k); specs.margin[r] = 0.f; }
    const auto packets = SelectPackets(logits, rows, stride, vocab, specs, mapping, individual);
    if (packets.empty()) return {};
    CandidateRows result(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const ShortlistPacket& p = packets[size_t(r)];
      if (p.invalid || p.count < 1 || p.count > kShortlistCapacity) return {};
      result[size_t(r)].reserve(size_t(p.count));
      for (int i = 0; i < p.count; ++i) result[size_t(r)].push_back({p.items[i].token, p.items[i].value});
    }
    return result;
  }

 private:
  uint64_t rows_ = 0, fallbacks_ = 0;
  struct Storage {
    shortlist::Bounds bounds[kPackedRows];
    ShortlistPacket out[kPackedRows];
  };
  Storage* device_ = nullptr;
  PinnedBuffer<ShortlistPacket, kPackedRows> host_;
};
}  // namespace crucible::sampling
