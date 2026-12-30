// Lossless verification of unconstrained draws. Keep the original logits for fallback.
#pragma once
#include "../gfx1151/common.h"
#include "../exl3/head_support.h"
#include "../model/flashnext/geometry.h"
#include "sampling_penalty.h"

namespace crucible::sampling {

constexpr int kShortlistLimit = 1024;
constexpr int kTailStart = 8;
constexpr int kBinsPerUnit = 4;
constexpr int kTailBins = 96;
struct Shortlist {
  unsigned count;
  unsigned tail[kTailBins];
  unsigned long long masked_mass;
  int ids[kShortlistLimit];
  float values[kShortlistLimit];
};
struct RowPeaks { int ids[kPackedRows]; };

inline std::optional<float> ChosenLogit(const Shortlist& list, int chosen) {
  if (list.count > kShortlistLimit) return std::nullopt;
  for (unsigned i = 0; i < list.count; ++i)
    if (list.ids[i] == chosen) return list.values[i];
  return std::nullopt;
}

// If the hash starts with b ones, 1-U >= 2^(-b-1), including b=52.
// A logit gap above (5+b)*T implies exp(-gap/T)/(1-U) < 1/37.
// The maximum logit always beats that rate. No device transcendental is needed.
__device__ inline bool RaceContender(double gap, double temperature, uint64_t key, int token) {
  const int b = __clzll(~Mix64(key ^ uint64_t(token)) | 0x800ull);
  return gap <= (5 + b) * temperature;
}

template <bool Race, bool MinP = false>
__global__ void __launch_bounds__(256) SamplingShortlistKernel(const float* logits, int vocab, RowPeaks peaks,
                                                              double temperature_or_gap, uint64_t seed, uint64_t pos,
                                                              Shortlist* out, const uint32_t* masks,
                                                              const uint32_t* required, double adjusted_peak) {
  const double temperature = temperature_or_gap;
  __shared__ unsigned counts[kTailBins];
  const int r = blockIdx.y;
  Shortlist& list = out[r];
  const float* row = logits + size_t(r) * vocab;
  const double peak = required ? adjusted_peak : row[peaks.ids[r]];
  const uint64_t key = Mix64(Mix64(seed) ^ (pos + r));
  unsigned long long mass = 0;
  if constexpr (!Race) {
    if (threadIdx.x < kTailBins) counts[threadIdx.x] = 0;
    __syncthreads();
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vocab; i += gridDim.x * blockDim.x) {
    const float x = row[i];
    if (masks) {
      const unsigned magnitude = __float_as_uint(x) & 0x7fffffffu;
      if (!(x < INFINITY) || (magnitude && magnitude < 0x00800000u))
        atomicMax(&list.count, unsigned(kShortlistLimit + 1));
      if (!(masks[r * ((vocab + 31) / 32) + i / 32] & (1u << (i % 32)))) continue;
    }
    // Keep every potentially penalized ID out of the tail bins. Its exact weight is computed on the host.
    const bool retain = required && (required[i / 32] & (1u << (i % 32)));
    if ((!retain && !(x <= peak)) || !isfinite(peak)) {
      atomicMax(&list.count, unsigned(kShortlistLimit + 1));
      continue;
    }
    const double gap = retain ? 0 : peak - x;
    if constexpr (MinP) {
      // Gather the whole min-p support, including boundary ties. The host
      // repeats the double-precision weight comparison before the keyed draw.
      const double max_gap = temperature_or_gap;
      if (gap > max_gap) continue;
    } else if constexpr (Race) {
      if (!RaceContender(gap, temperature, key, i)) continue;
    } else if (gap >= kTailStart * temperature) {
      if (masks) {
        // A coarse bin can straddle a nucleus boundary. Fixed-point addition is order independent:
        // V * exp(-8) * 2^52 fits in 59 bits and truncation costs less than V * 2^-52.
        const double z = gap / temperature;
        if (z < kSupportEnd) mass += static_cast<unsigned long long>(SupportTailWeight(z) * 0x1p52);
      } else {
        const double bin = gap * kBinsPerUnit / temperature - kTailStart * kBinsPerUnit;
        if (bin < kTailBins) atomicAdd(counts + max(0, int(bin)), 1u);
      }
      continue;
    }
    const unsigned slot = atomicAdd(&list.count, 1u);
    if (slot < kShortlistLimit) {
      list.ids[slot] = i;
      list.values[slot] = x;
    }
  }
  if constexpr (!Race) {
    if (masks) {
      for (int delta = 16; delta; delta /= 2) mass += __shfl_xor(mass, delta);
      if (!(threadIdx.x & 31) && mass) atomicAdd(&list.masked_mass, mass);
    } else {
      __syncthreads();
      if (threadIdx.x < kTailBins && counts[threadIdx.x]) atomicAdd(list.tail + threadIdx.x, counts[threadIdx.x]);
    }
  }
}

template <bool GatherMinP = false>
inline std::vector<Shortlist> CollectShortlists(const float* logits, int vocab, std::span<const int> peaks,
                                                const Options& o, uint64_t pos, Shortlist* device,
                                                const uint32_t* masks = nullptr, const uint32_t* required = nullptr,
                                                const PenaltyHistory* history = nullptr, double adjusted_peak = 0) {
  if (peaks.empty() || peaks.size() > kPackedRows || vocab < 1 || vocab > kVocab ||
      !std::isfinite(o.temperature) || o.temperature <= 0 || o.top_k ||
      (o.Penalized() && (!required || !history || !history->Active())) ||
      (required && (!o.Penalized() || !masks || peaks.size() != 1 || !std::isfinite(adjusted_peak))) ||
      std::any_of(peaks.begin(), peaks.end(), [=](int id) { return id < 0 || id >= vocab; }))
    throw std::invalid_argument("invalid sampling shortlist shape");
  RowPeaks p{};
  std::copy(peaks.begin(), peaks.end(), p.ids);
  std::vector<Shortlist> host(peaks.size());
  const size_t bytes = host.size() * sizeof(Shortlist);
  HIP_OK(hipMemsetAsync(device, 0, bytes, 0));
  const dim3 grid(128, unsigned(peaks.size()));
  if (GatherMinP && o.top_p == 1 && o.min_p > 0 && o.min_p <= 1) {
    const double gap = (-std::log(o.min_p) + 1e-12) * o.temperature;
    SamplingShortlistKernel<true, true><<<grid, 256>>>(logits, vocab, p, gap, o.seed, pos, device, masks, required, adjusted_peak);
  } else if (o.top_p == 1)
    SamplingShortlistKernel<true><<<grid, 256>>>(logits, vocab, p, o.temperature, o.seed, pos, device, masks, required, adjusted_peak);
  else
    SamplingShortlistKernel<false><<<grid, 256>>>(logits, vocab, p, o.temperature, o.seed, pos, device, masks, required, adjusted_peak);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost));
  auto& list = host.front();
  if (required && list.count && list.count <= kShortlistLimit) {
    history->Apply({list.values, list.count}, o, {list.ids, list.count});
    if (*std::max_element(list.values, list.values + list.count) != adjusted_peak) list.count = kShortlistLimit + 1;
  }
  return host;
}

// Bound the omitted mass by both ends of each bin. The slack covers rounding
// in the bin index and in the reference's sequential sum (kVocab * DBL_EPSILON).
inline std::optional<int> ShortlistDraw(const Shortlist& list, const Options& o, uint64_t pos) {
  if (!list.count || list.count > kShortlistLimit) return std::nullopt;
  const std::span<const float> values(list.values, list.count);
  const double peak = *std::max_element(values.begin(), values.end());
  if (o.top_p == 1) return SparseRace(values, o, pos, {list.ids, list.count}, peak);
  std::vector<Candidate> high;
  double sum = 0;
  for (unsigned i = 0; i < list.count; ++i) {
    const double w = std::exp((list.values[i] - peak) / o.temperature);
    high.push_back({list.ids[i], w});
    sum += w;
  }
  // The 1e-8 interval also covers SupportTailWeight error and fixed-point truncation.
  sum += double(list.masked_mass) * 0x1p-52;
  double lo = sum, hi = sum + kVocab * std::exp(-kTailStart - double(kTailBins) / kBinsPerUnit);
  for (int i = 0; i < kTailBins; ++i) {
    lo += list.tail[i] * std::exp(-kTailStart - double(i + 1) / kBinsPerUnit);
    hi += list.tail[i] * std::exp(-kTailStart - double(i) / kBinsPerUnit);
  }
  constexpr double slack = 1e-8;
  return CertifiedNucleus(std::move(high), lo * (1 - slack), hi * (1 + slack), o, pos,
                          std::exp(-kTailStart) * (1 + slack));
}

}  // namespace crucible::sampling
