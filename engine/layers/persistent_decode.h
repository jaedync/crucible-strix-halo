// Architecture 3 Phase 4: Persistent 40-WG decode block and gfx1151 grid barrier.
//
// Fuses the small non-GEMV R=1 decode sequence across all trunk layers
// (HcRead + RMSNorm -> barrier -> HcMix + ResidualWriteBack) into a single
// persistent 40-workgroup launch (40 CUs / 20 WGPs on gfx1151), eliminating
// 4 * 48 - 1 = 191 kernel launch boundaries per decode step.
//
// Deadlock safety: host-side PersistentDecodeConfig::Validate() and a device-side
// gridDim guard enforce 1 <= num_workgroups <= kPersistentMaxWorkgroups (40) so
// every workgroup co-resides on the 40 CUs simultaneously. Generation tracking
// uses wrap-safe signed modular comparison across uint32_t rollover.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../model/flashnext/geometry.h"

#ifdef __HIPCC__
#include "../gfx1151/common.h"
#define PERSISTENT_DECODE_HD __host__ __device__ __forceinline__
#else
#define PERSISTENT_DECODE_HD inline
#endif

namespace crucible {
namespace persistent_decode {

inline constexpr int kPersistentMaxWorkgroups = kHidden / 64;
inline constexpr int kPersistentThreadsPerWg = 256;
inline constexpr int kPersistentChannelsPerWg = kHidden / kPersistentMaxWorkgroups;  // 64
inline constexpr int kPersistentWidePerWg = kWide / kPersistentMaxWorkgroups;        // 256
inline constexpr size_t kPersistentScratchAlign = 256;
inline constexpr uint32_t kPersistentBarrierMaxPolls = 1u << 24;

static_assert(kHidden % kPersistentMaxWorkgroups == 0);
static_assert(kPersistentChannelsPerWg * kStreams == kPersistentThreadsPerWg);
static_assert(kPersistentMaxWorkgroups * kPersistentThreadsPerWg == kWide);

enum class PersistentDecodeStatus : int {
  kOk = 0,
  kInvalidWorkgroups = 1,
  kExceedsResidentWorkgroups = 2,
  kInvalidThreadsPerWg = 3,
  kInvalidLayers = 4,
  kInvalidStreams = 5,
  kHiddenNotDivisible = 6,
};

struct PersistentDecodeConfig {
  int num_workgroups = kPersistentMaxWorkgroups;
  int threads_per_wg = kPersistentThreadsPerWg;
  int num_layers = kLayers;
  int hidden = kHidden;
  int streams = kStreams;
  int max_resident_wgs = kPersistentMaxWorkgroups;

  constexpr PersistentDecodeStatus Validate() const {
    if (num_workgroups <= 0) return PersistentDecodeStatus::kInvalidWorkgroups;
    if (max_resident_wgs <= 0 || num_workgroups > max_resident_wgs ||
        num_workgroups > kPersistentMaxWorkgroups) {
      return PersistentDecodeStatus::kExceedsResidentWorkgroups;
    }
    if (threads_per_wg != kPersistentThreadsPerWg) {
      return PersistentDecodeStatus::kInvalidThreadsPerWg;
    }
    if (num_layers <= 0) return PersistentDecodeStatus::kInvalidLayers;
    if (streams != kStreams) return PersistentDecodeStatus::kInvalidStreams;
    if (hidden != kHidden || (hidden % num_workgroups) != 0) {
      return PersistentDecodeStatus::kHiddenNotDivisible;
    }
    if (num_workgroups != kPersistentMaxWorkgroups) {
      return PersistentDecodeStatus::kInvalidWorkgroups;
    }
    return PersistentDecodeStatus::kOk;
  }
};

constexpr size_t AlignUp256(size_t bytes) {
  return (bytes + kPersistentScratchAlign - 1) & ~(kPersistentScratchAlign - 1);
}

struct PersistentDecodeScratchLayout {
  size_t barrier_offset = 0;      // [3] uint32_t: count, gen, error
  size_t partial_ss_offset = 0;   // [num_workgroups * streams] float
  size_t hc_mixed_offset = 0;     // [hidden] float
  size_t partial_rms_offset = 0;  // [num_workgroups] float
  size_t norm_out_offset = 0;     // [hidden] float
  size_t h_scratch_offset = 0;    // [streams * hidden] float
  size_t total_bytes = 0;
};

constexpr PersistentDecodeScratchLayout ComputePersistentDecodeScratchLayout(
    const PersistentDecodeConfig& cfg) {
  if (cfg.Validate() != PersistentDecodeStatus::kOk) return PersistentDecodeScratchLayout{};
  PersistentDecodeScratchLayout lay{};
  size_t cursor = 0;
  lay.barrier_offset = cursor;
  cursor = AlignUp256(cursor + 3 * sizeof(uint32_t));
  lay.partial_ss_offset = cursor;
  cursor = AlignUp256(cursor + size_t(cfg.num_workgroups) * size_t(cfg.streams) * sizeof(float));
  lay.hc_mixed_offset = cursor;
  cursor = AlignUp256(cursor + size_t(cfg.hidden) * sizeof(float));
  lay.partial_rms_offset = cursor;
  cursor = AlignUp256(cursor + size_t(cfg.num_workgroups) * sizeof(float));
  lay.norm_out_offset = cursor;
  cursor = AlignUp256(cursor + size_t(cfg.hidden) * sizeof(float));
  lay.h_scratch_offset = cursor;
  cursor = AlignUp256(cursor + size_t(cfg.streams) * size_t(cfg.hidden) * sizeof(float));
  lay.total_bytes = cursor;
  return lay;
}

constexpr size_t PersistentDecodeScratchBytes(const PersistentDecodeConfig& cfg) {
  return ComputePersistentDecodeScratchLayout(cfg).total_bytes;
}

// Wrap-safe generation comparison: returns true once `current` has reached or
// passed `target` in modulo-2^32 arithmetic (valid for gaps < 2^31).
PERSISTENT_DECODE_HD bool GenerationReached(uint32_t current, uint32_t target) {
  return static_cast<int32_t>(current - target) >= 0;
}

struct PersistentGridBarrier {
  uint32_t* count = nullptr;
  uint32_t* gen = nullptr;
  uint32_t* error = nullptr;
  uint32_t expected_wgs = kPersistentMaxWorkgroups;

#ifdef __HIPCC__
  // Synchronizes all `expected_wgs` workgroups across the GPU and invalidates
  // GL0 vector caches so every wave observes global writes published before the
  // barrier. Returns false if gridDim violates the deadlock-free resident bound.
  __device__ __forceinline__ bool Sync(uint32_t target_gen) const {
    if (gridDim.x > static_cast<unsigned>(kPersistentMaxWorkgroups) ||
        gridDim.x != expected_wgs) {
      if (blockIdx.x == 0 && threadIdx.x == 0 && error != nullptr) {
        __hip_atomic_store(error, 0xDEAD0001u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      return false;
    }
    __shared__ uint32_t timed_out;
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
      timed_out = 0u;
      const uint32_t arrived =
          __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (arrived == expected_wgs) {
        __hip_atomic_store(count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(gen, target_gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      } else {
        uint32_t polls = 0;
        while (!GenerationReached(
            __hip_atomic_load(gen, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT), target_gen)) {
          __builtin_amdgcn_s_sleep(1);
          if (++polls == kPersistentBarrierMaxPolls) {
            if (error != nullptr) {
              __hip_atomic_store(error, target_gen ? target_gen : 0xDEAD0002u, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
            }
            timed_out = 1u;
            break;
          }
        }
      }
    }
    // Invalidate CU GL0 vector cache and drain prior memory operations so all
    // 8 waves of this workgroup see fresh L2/MALL values written by peer WGs.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
#endif
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    __syncthreads();
    return timed_out == 0u;
  }
#endif  // __HIPCC__
};

struct PersistentDecodeLayerViews {
  const float* hc_read_w = nullptr;       // [num_layers][kWide]
  const float* hc_read_alpha = nullptr;   // [num_layers][kStreams]
  const float* rms_weight = nullptr;      // [num_layers][kHidden]
  const float* hc_mix_mat = nullptr;      // [num_layers][kStreams * kStreams]
  const float* hc_post_scale = nullptr;   // [num_layers][kStreams]
  const float* sublayer_delta = nullptr;  // [num_layers][kHidden]
  int num_layers = kLayers;
};

struct PersistentDecodeScratchViews {
  PersistentGridBarrier barrier{};
  float* partial_ss = nullptr;   // [kStreams][kPersistentMaxWorkgroups]
  float* hc_mixed = nullptr;     // [kHidden]
  float* partial_rms = nullptr;  // [kPersistentMaxWorkgroups]
  float* norm_out = nullptr;     // [kHidden]
  float* h_scratch = nullptr;    // [kWide]
};

inline PersistentDecodeScratchViews BindPersistentDecodeScratch(
    void* base, const PersistentDecodeConfig& cfg) {
  PersistentDecodeScratchViews v{};
  if (base == nullptr || cfg.Validate() != PersistentDecodeStatus::kOk) return v;
  const PersistentDecodeScratchLayout lay = ComputePersistentDecodeScratchLayout(cfg);
  auto* bytes = reinterpret_cast<uint8_t*>(base);
  auto* bwords = reinterpret_cast<uint32_t*>(bytes + lay.barrier_offset);
  v.barrier.count = bwords + 0;
  v.barrier.gen = bwords + 1;
  v.barrier.error = bwords + 2;
  v.barrier.expected_wgs = static_cast<uint32_t>(cfg.num_workgroups);
  v.partial_ss = reinterpret_cast<float*>(bytes + lay.partial_ss_offset);
  v.hc_mixed = reinterpret_cast<float*>(bytes + lay.hc_mixed_offset);
  v.partial_rms = reinterpret_cast<float*>(bytes + lay.partial_rms_offset);
  v.norm_out = reinterpret_cast<float*>(bytes + lay.norm_out_offset);
  v.h_scratch = reinterpret_cast<float*>(bytes + lay.h_scratch_offset);
  return v;
}

// ---- Bit-exact CPU reference stages (fixed wave32 tree + ascending WG order) ----

inline float WaveSum32Cpu(const float vals[32]) {
  float a[32];
  for (int i = 0; i < 32; ++i) a[i] = vals[i];
  for (int m = 1; m < 32; m <<= 1) {
    float next[32];
    for (int i = 0; i < 32; ++i) next[i] = a[i] + a[i ^ m];
    for (int i = 0; i < 32; ++i) a[i] = next[i];
  }
  return a[0];
}

inline void HcReadReduceCpuRef(const float* H, float* partial_ss) {
  for (int bid = 0; bid < kPersistentMaxWorkgroups; ++bid) {
    const int d_base = bid * kPersistentChannelsPerWg;
    for (int s = 0; s < kStreams; ++s) {
      float lo[32], hi[32];
      for (int i = 0; i < 32; ++i) {
        const float vlo = H[size_t(s) * kHidden + d_base + i];
        const float vhi = H[size_t(s) * kHidden + d_base + 32 + i];
        lo[i] = vlo * vlo;
        hi[i] = vhi * vhi;
      }
      partial_ss[size_t(s) * kPersistentMaxWorkgroups + bid] =
          WaveSum32Cpu(lo) + WaveSum32Cpu(hi);
    }
  }
}

inline void HcReadMixRmsReduceCpuRef(const float* H, const float* partial_ss,
                                     const float* hc_read_w, const float* hc_read_alpha,
                                     float* hc_mixed, float* partial_rms) {
  float inv_h[kStreams];
  for (int s = 0; s < kStreams; ++s) {
    float ss = 0.0f;
    for (int w = 0; w < kPersistentMaxWorkgroups; ++w) {
      ss += partial_ss[size_t(s) * kPersistentMaxWorkgroups + w];
    }
    inv_h[s] = 1.0f / std::sqrt(ss / float(kHidden) + kEps);
  }
  for (int bid = 0; bid < kPersistentMaxWorkgroups; ++bid) {
    const int d_base = bid * kPersistentChannelsPerWg;
    float lo[32], hi[32];
    for (int local_d = 0; local_d < kPersistentChannelsPerWg; ++local_d) {
      const int d = d_base + local_d;
      float acc = 0.0f;
      for (int s = 0; s < kStreams; ++s) {
        const float ns = H[size_t(s) * kHidden + d] * inv_h[s] * hc_read_w[size_t(s) * kHidden + d];
        acc += hc_read_alpha[s] * ns;
      }
      const float mixed = acc * 0.25f;
      hc_mixed[d] = mixed;
      if (local_d < 32) {
        lo[local_d] = mixed * mixed;
      } else {
        hi[local_d - 32] = mixed * mixed;
      }
    }
    partial_rms[bid] = WaveSum32Cpu(lo) + WaveSum32Cpu(hi);
  }
}

inline void RmsNormHcMixCpuRef(const float* H, const float* hc_mixed, const float* partial_rms,
                               const float* rms_weight, const float* hc_mix_mat,
                               float* norm_out, float* H_scratch) {
  float ss = 0.0f;
  for (int w = 0; w < kPersistentMaxWorkgroups; ++w) ss += partial_rms[w];
  const float inv_rms = 1.0f / std::sqrt(ss / float(kHidden) + kEps);

  for (int d = 0; d < kHidden; ++d) {
    norm_out[d] = hc_mixed[d] * inv_rms * rms_weight[d];
  }
  for (int s_out = 0; s_out < kStreams; ++s_out) {
    const float* mrow = hc_mix_mat + size_t(s_out) * kStreams;
    for (int d = 0; d < kHidden; ++d) {
      float acc = 0.0f;
      for (int s_in = 0; s_in < kStreams; ++s_in) {
        acc += mrow[s_in] * H[size_t(s_in) * kHidden + d];
      }
      H_scratch[size_t(s_out) * kHidden + d] = acc;
    }
  }
}

inline void ResidualWriteBackCpuRef(const float* H_scratch, const float* norm_out,
                                    const float* sublayer_delta, const float* hc_post_scale,
                                    float* H) {
  for (int s = 0; s < kStreams; ++s) {
    const float post = hc_post_scale[s];
    for (int d = 0; d < kHidden; ++d) {
      H[size_t(s) * kHidden + d] =
          H_scratch[size_t(s) * kHidden + d] + post * (norm_out[d] + sublayer_delta[d]);
    }
  }
}

inline void PersistentDecodeHcBlockCpuRef(float* H, const PersistentDecodeLayerViews& layers,
                                          float* norm_out) {
  float partial_ss[kStreams * kPersistentMaxWorkgroups];
  float hc_mixed[kHidden];
  float partial_rms[kPersistentMaxWorkgroups];
  float h_scratch[kWide];

  for (int l = 0; l < layers.num_layers; ++l) {
    HcReadReduceCpuRef(H, partial_ss);
    HcReadMixRmsReduceCpuRef(H, partial_ss,
                             layers.hc_read_w + size_t(l) * kWide,
                             layers.hc_read_alpha + size_t(l) * kStreams,
                             hc_mixed, partial_rms);
    RmsNormHcMixCpuRef(H, hc_mixed, partial_rms,
                       layers.rms_weight + size_t(l) * kHidden,
                       layers.hc_mix_mat + size_t(l) * kStreams * kStreams,
                       norm_out, h_scratch);
    ResidualWriteBackCpuRef(h_scratch, norm_out,
                            layers.sublayer_delta + size_t(l) * kHidden,
                            layers.hc_post_scale + size_t(l) * kStreams,
                            H);
  }
}

#ifdef __HIPCC__

// ---- Shared device stage helpers (used by both unfused and persistent kernels) ----

// Stage 1: Per-WG, per-stream partial sum of squares over 64 hidden channels.
// Thread mapping: s = tid >> 6 (0..3), local_d = tid & 63 (0..63), d = bid * 64 + local_d.
__device__ __forceinline__ void HcReadReduceStage(const float* __restrict__ H,
                                                  float* __restrict__ partial_ss,
                                                  float* smem_wave) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int s = tid >> 6;
  const int local_d = tid & 63;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int d = bid * kPersistentChannelsPerWg + local_d;

  const float v = H[size_t(s) * kHidden + d];
  const float wsum = WaveSum(v * v);
  if (lane == 0) smem_wave[wave] = wsum;
  __syncthreads();
  if (tid < kStreams) {
    partial_ss[size_t(tid) * kPersistentMaxWorkgroups + bid] =
        smem_wave[tid * 2] + smem_wave[tid * 2 + 1];
  }
}

// Stage 2: Reduce stream RMS across 40 WGs, collapse 4 streams into hc_mixed[d],
// and emit per-WG partial sum of squares for RMSNorm.
__device__ __forceinline__ void HcReadMixRmsReduceStage(
    const float* __restrict__ H, const float* __restrict__ partial_ss,
    const float* __restrict__ hc_read_w, const float* __restrict__ hc_read_alpha,
    float* __restrict__ hc_mixed, float* __restrict__ partial_rms,
    float* smem_inv, float* smem_wave) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;

  if (tid < kStreams) {
    float ss = 0.0f;
#pragma unroll 4
    for (int w = 0; w < kPersistentMaxWorkgroups; ++w) {
      ss += partial_ss[size_t(tid) * kPersistentMaxWorkgroups + w];
    }
    smem_inv[tid] = __fdiv_rn(1.0f, __fsqrt_rn(ss / float(kHidden) + kEps));
  }
  __syncthreads();

  if (tid < kPersistentChannelsPerWg) {
    const int d = bid * kPersistentChannelsPerWg + tid;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const float ns =
          H[size_t(s) * kHidden + d] * smem_inv[s] * hc_read_w[size_t(s) * kHidden + d];
      acc += hc_read_alpha[s] * ns;
    }
    const float mixed = acc * 0.25f;
    hc_mixed[d] = mixed;
    const float wsum = WaveSum(mixed * mixed);
    if ((tid & 31) == 0) smem_wave[tid >> 5] = wsum;
  }
  __syncthreads();
  if (tid == 0) {
    partial_rms[bid] = smem_wave[0] + smem_wave[1];
  }
}

// Stage 3: Apply RMSNorm to hc_mixed -> norm_out and mix the 4 residual streams
// with the 4x4 HC mixing matrix into H_scratch.
__device__ __forceinline__ void RmsNormHcMixStage(
    const float* __restrict__ H, const float* __restrict__ hc_mixed,
    const float* __restrict__ partial_rms, const float* __restrict__ rms_weight,
    const float* __restrict__ hc_mix_mat, float* __restrict__ norm_out,
    float* __restrict__ H_scratch, float* smem_scalar) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;

  if (tid == 0) {
    float ss = 0.0f;
#pragma unroll 4
    for (int w = 0; w < kPersistentMaxWorkgroups; ++w) {
      ss += partial_rms[w];
    }
    smem_scalar[0] = __fdiv_rn(1.0f, __fsqrt_rn(ss / float(kHidden) + kEps));
  }
  __syncthreads();

  const int s_out = tid >> 6;
  const int local_d = tid & 63;
  const int d = bid * kPersistentChannelsPerWg + local_d;

  if (s_out == 0) {
    norm_out[d] = hc_mixed[d] * smem_scalar[0] * rms_weight[d];
  }

  const float* mrow = hc_mix_mat + size_t(s_out) * kStreams;
  float acc = 0.0f;
#pragma unroll
  for (int s_in = 0; s_in < kStreams; ++s_in) {
    acc += mrow[s_in] * H[size_t(s_in) * kHidden + d];
  }
  H_scratch[size_t(s_out) * kHidden + d] = acc;
}

// Stage 4: Residual write-back combining mixed streams with scaled sublayer delta + norm_out.
__device__ __forceinline__ void ResidualWriteBackStage(
    const float* __restrict__ H_scratch, const float* __restrict__ norm_out,
    const float* __restrict__ sublayer_delta, const float* __restrict__ hc_post_scale,
    float* __restrict__ H) {
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int s = tid >> 6;
  const int local_d = tid & 63;
  const int d = bid * kPersistentChannelsPerWg + local_d;

  H[size_t(s) * kHidden + d] =
      H_scratch[size_t(s) * kHidden + d] + hc_post_scale[s] * (norm_out[d] + sublayer_delta[d]);
}

#ifndef MODULAR_SKIP_SHARED_GLOBALS

// Single persistent 40-WG launch executing all `layers.num_layers` of the
// fused R=1 HcRead + RMSNorm + HcMix + ResidualWriteBack sequence.
__global__ void __launch_bounds__(kPersistentThreadsPerWg, 2) PersistentDecodeHcBlockKernel(
    float* __restrict__ H, PersistentDecodeLayerViews layers,
    PersistentDecodeScratchViews scratch, uint32_t initial_gen) {
  __shared__ float smem_wave[8];
  __shared__ float smem_inv[kStreams];
  __shared__ float smem_scalar[1];

  uint32_t gen = initial_gen;
  for (int l = 0; l < layers.num_layers; ++l) {
    HcReadReduceStage(H, scratch.partial_ss, smem_wave);
    if (!scratch.barrier.Sync(++gen)) return;

    HcReadMixRmsReduceStage(H, scratch.partial_ss,
                            layers.hc_read_w + size_t(l) * kWide,
                            layers.hc_read_alpha + size_t(l) * kStreams,
                            scratch.hc_mixed, scratch.partial_rms,
                            smem_inv, smem_wave);
    if (!scratch.barrier.Sync(++gen)) return;

    RmsNormHcMixStage(H, scratch.hc_mixed, scratch.partial_rms,
                      layers.rms_weight + size_t(l) * kHidden,
                      layers.hc_mix_mat + size_t(l) * kStreams * kStreams,
                      scratch.norm_out, scratch.h_scratch, smem_scalar);
    if (!scratch.barrier.Sync(++gen)) return;

    ResidualWriteBackStage(scratch.h_scratch, scratch.norm_out,
                           layers.sublayer_delta + size_t(l) * kHidden,
                           layers.hc_post_scale + size_t(l) * kStreams, H);
    if (l + 1 < layers.num_layers) {
      if (!scratch.barrier.Sync(++gen)) return;
    }
  }
}

#endif  // !MODULAR_SKIP_SHARED_GLOBALS
#endif  // __HIPCC__

}  // namespace persistent_decode

using persistent_decode::BindPersistentDecodeScratch;
using persistent_decode::ComputePersistentDecodeScratchLayout;
using persistent_decode::GenerationReached;
using persistent_decode::kPersistentChannelsPerWg;
using persistent_decode::kPersistentMaxWorkgroups;
using persistent_decode::kPersistentThreadsPerWg;
using persistent_decode::PersistentDecodeConfig;
using persistent_decode::PersistentDecodeHcBlockCpuRef;
using persistent_decode::PersistentDecodeLayerViews;
using persistent_decode::PersistentDecodeScratchBytes;
using persistent_decode::PersistentDecodeScratchLayout;
using persistent_decode::PersistentDecodeScratchViews;
using persistent_decode::PersistentDecodeStatus;
#if defined(__HIPCC__) && !defined(MODULAR_SKIP_SHARED_GLOBALS)
using persistent_decode::PersistentDecodeHcBlockKernel;
#endif

}  // namespace crucible

#undef PERSISTENT_DECODE_HD
