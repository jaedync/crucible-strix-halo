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
#include <stdexcept>
#include <string_view>
#include <vector>

#include "../exl3/hc8_layout.h"
#include "../model/flashnext/geometry.h"
#include "../switches.h"

#ifdef __HIPCC__
#include "../gfx1151/common.h"
#define PERSISTENT_DECODE_HD __host__ __device__ __forceinline__
#else
#define PERSISTENT_DECODE_HD inline
#endif

namespace crucible {
namespace persistent_decode {

inline constexpr int kPersistentMaxWorkgroups = kHidden / 64;
inline constexpr int kPersistentMaxResidentWgs = 40;
inline constexpr int kPersistentThreadsPerWg = 256;
inline constexpr int kPersistentChannelsPerWg = kHidden / kPersistentMaxWorkgroups;  // 64
inline constexpr int kPersistentWidePerWg = kWide / kPersistentMaxWorkgroups;        // 256
inline constexpr size_t kPersistentScratchAlign = 256;
inline constexpr uint32_t kPersistentBarrierMaxPolls = 1u << 24;
inline constexpr int kPersistentHcQ8Rows = 16;
inline constexpr int kPersistentHcQ8MaxRows = 8;
inline constexpr int kPersistentHcQ8Tiles = (kRank + kStreams + 15) / 16;
inline constexpr int kPersistentHcQ8Pad = kPersistentHcQ8Tiles * 16;

// Explicit opt-in applies to all eligible row counts. With the switch unset, the engine
// separately checks single-row occupancy on gfx1151.
inline bool PersistentDecodeSwitchOn() {
  const char* v = ::crucible::SwitchText("CRUCIBLE_PERSISTENT_DECODE");
  if (!v || !*v) return false;
  if (std::string_view(v) == "0") return false;
  if (std::string_view(v) == "1") return true;
  throw std::invalid_argument("CRUCIBLE_PERSISTENT_DECODE must be 0 or 1");
}

// Co-resident persistent grid size for Qwen4 int8 HC dots+mix (36 WGs when lookahead=4, 40 when lookahead=0,
// 32 when lookahead=8; requires >= 16 WGs so every (kc, s) pair has a dedicated primary WG).
constexpr int PersistentHcQ8GridWgs(int lookahead_blocks,
                                    int max_resident_wgs = kPersistentMaxResidentWgs) {
  if (lookahead_blocks < 0 || max_resident_wgs <= 0) return 0;
  const int capped = max_resident_wgs > kPersistentMaxResidentWgs ? kPersistentMaxResidentWgs : max_resident_wgs;
  const int avail = capped - lookahead_blocks;
  return avail >= 16 ? avail : 0;
}

// Deadlock-free eligibility guard for fusing Qwen4 int8 HC dots+mix (R = 1..kPersistentHcQ8MaxRows,
// or R = 1..kPersistentHcQ8Rows chunked in 8-row passes) into a resident persistent grid.
// Requires every workgroup plus any concurrent lookahead blocks to co-reside on the GPU's CUs, and forbids
// launch while AsyncHead overlap is active on a non-blocking stream.
constexpr bool PersistentHcQ8Eligible(bool enabled, int R, bool has_q8, int lookahead_blocks,
                                      int max_resident_wgs = kPersistentMaxResidentWgs,
                                      bool overlap_active = false) {
  return enabled && !overlap_active && R >= 1 && R <= kPersistentHcQ8Rows && has_q8 &&
         PersistentHcQ8GridWgs(lookahead_blocks, max_resident_wgs) >= 16;
}

// Only the measured single-row configuration uses automatic fusion. Reserve the lookahead
// blocks from the 40-block budget and require the whole grid to fit before entering the barrier.
constexpr bool AutoHcQ8(int rows, int lookahead_blocks, int resident_blocks, bool overlap_active) {
  return rows == 1 && lookahead_blocks > 0 && resident_blocks >= kPersistentMaxResidentWgs &&
         PersistentHcQ8Eligible(true, rows, true, lookahead_blocks, kPersistentMaxResidentWgs, overlap_active);
}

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
  // barrier. Traps on invalid gridDim or timeout so a broken persistent grid
  // cannot corrupt outputs or leave count stuck for subsequent launches.
  __device__ __forceinline__ bool Sync(uint32_t target_gen) const {
    if (gridDim.x == 0u || gridDim.x > static_cast<unsigned>(kPersistentMaxResidentWgs) ||
        gridDim.x != expected_wgs) {
      if (blockIdx.x == 0 && threadIdx.x == 0 && error != nullptr) {
        __hip_atomic_store(error, 0xDEAD0001u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      }
      __builtin_trap();
    }
    // Every wave must publish its stores before thread zero signals the other blocks.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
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
            __builtin_trap();
          }
        }
      }
    }
    __syncthreads();
    // Invalidate CU GL0 vector cache and acquire agent-scope writes AFTER all
    // waves exit the workgroup barrier so waves 1..7 observe peer WG stores.
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("buffer_gl0_inv\n\ts_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
    return true;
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

// ---- Bit-exact CPU reference for Qwen4 R=1..8 int8 HC Dots + Mix (unfused vs fused 32/36/40-WG persistent) ----

inline float CpuRoundH(float x) { return static_cast<float>(static_cast<_Float16>(x)); }
inline float CpuSigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float CpuSilu(float x) { return x * CpuSigmoid(x); }

// Exact CPU model of HcQ8DotsKernel<R_MAX> (engine/layers/qwen4_kernels.h) for R in 1..8:
// tiles x 4 streams x 4 K-chunks (512 floats each), 4 waves x 32 lanes,
// dequantizing packed int8 q + _Float16 scale in 16-element FMA steps and reducing
// via lane-xor-16 + (p0 + p1) + (p2 + p3), skipping padded rows m >= M.
inline void HcQ8DotsCpuRef(const uint8_t* fnq, int M, const float* H, int R, float* part, float* pss) {
  const int tiles = (M + 15) / 16;
  const _Float16* scales_base = reinterpret_cast<const _Float16*>(fnq + Hc8ScaleOffset(M, kWide));
  for (int kc = 0; kc < 4; ++kc) {
    const int k0 = kc * 512;
    for (int s = 0; s < kStreams; ++s) {
      std::vector<float> hs(size_t(R) * 512, 0.0f);
      float w_sq[4][kPersistentHcQ8MaxRows] = {};
      for (int r = 0; r < R; ++r) {
        for (int w = 0; w < 4; ++w) {
          float sq_lane[32];
          for (int lane = 0; lane < 32; ++lane) {
            const int t = w * 32 + lane;
            const float* src = H + (size_t(r) * kStreams + s) * kHidden + k0 + t * 4;
            hs[size_t(r) * 512 + t * 4 + 0] = src[0];
            hs[size_t(r) * 512 + t * 4 + 1] = src[1];
            hs[size_t(r) * 512 + t * 4 + 2] = src[2];
            hs[size_t(r) * 512 + t * 4 + 3] = src[3];
            sq_lane[lane] = src[0] * src[0] + src[1] * src[1] + src[2] * src[2] + src[3] * src[3];
          }
          w_sq[w][r] = WaveSum32Cpu(sq_lane);
        }
        pss[(kc * kStreams + s) * kPersistentHcQ8Rows + r] = (w_sq[0][r] + w_sq[1][r]) + (w_sq[2][r] + w_sq[3][r]);
      }

      for (int tile = 0; tile < tiles; ++tile) {
        float partial[4][16][kPersistentHcQ8MaxRows] = {};
        for (int w = 0; w < 4; ++w) {
          const int j_base = s * 128 + kc * 32 + w * 8;
          const uint8_t* qp = fnq + ((size_t)tile * (kWide / 16) + j_base) * 256;
          for (int row = 0; row < 16; ++row) {
            const int m = tile * 16 + row;
            if (m >= M) continue;
            const _Float16* sp = scales_base + size_t(m) * (kWide / kHc8FnGroup) + (j_base >> 2);
            const _Float16 sc[2] = {sp[0], sp[1]};
            float acc_half[2][kPersistentHcQ8MaxRows] = {};
            for (int half = 0; half < 2; ++half) {
              const int lane = half * 16 + row;
              for (int step_local = 0; step_local < 4; ++step_local) {
                const uint8_t* qb = qp + (size_t(step_local * 2) * 16 + lane) * 16;
                const _Float16 cur_s = (step_local < 2) ? sc[0] : sc[1];
                const int base = w * 128 + (step_local * 2 + half) * 16;
                for (int r = 0; r < R; ++r) {
                  for (int i = 0; i < 16; ++i) {
                    const float wf =
                        static_cast<float>(static_cast<_Float16>(float(int(qb[i]) - 128) * float(cur_s)));
                    acc_half[half][r] = std::fmaf(wf, hs[size_t(r) * 512 + base + i], acc_half[half][r]);
                  }
                }
              }
            }
            for (int r = 0; r < R; ++r) partial[w][row][r] = acc_half[0][r] + acc_half[1][r];
          }
        }
        for (int row = 0; row < 16; ++row) {
          const int m = tile * 16 + row;
          if (m < M) {
            for (int r = 0; r < R; ++r) {
              part[((size_t)(kc * kStreams + s) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m] =
                  (partial[0][row][r] + partial[1][row][r]) + (partial[2][row][r] + partial[3][row][r]);
            }
          }
        }
      }
    }
  }
}

inline void HcQ8DotsR1CpuRef(const uint8_t* fnq, int M, const float* H, float* part, float* pss) {
  HcQ8DotsCpuRef(fnq, M, H, 1, part, pss);
}

// Exact CPU model of HcQ8MixKernel<R_MAX> (engine/layers/qwen4_kernels.h) for R in 1..8.
inline void HcQ8MixCpuRef(const uint8_t* upq, const float* w1, const float* part, const float* pss, int M,
                          const float* H, int R, float* x, float* post) {
  float inv[kPersistentHcQ8MaxRows][kStreams] = {};
  for (int r = 0; r < R; ++r) {
    for (int st = 0; st < kStreams; ++st) {
      float a = 0.0f;
      for (int kc = 0; kc < 4; ++kc) a += pss[(kc * kStreams + st) * kPersistentHcQ8Rows + r];
      inv[r][st] = 1.0f / std::sqrt(a / float(kHidden) + kEps);
    }
  }
  float ts[kPersistentHcQ8MaxRows][kRank] = {};
  for (int r = 0; r < R; ++r) {
    for (int m = 0; m < kRank; ++m) {
      float a = 0.0f;
      for (int st = 0; st < kStreams; ++st) {
        float sum = 0.0f;
        for (int kc = 0; kc < 4; ++kc)
          sum += part[((size_t)(kc * kStreams + st) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m];
        a += inv[r][st] * sum;
      }
      ts[r][m] = CpuSilu(a * 0.25f);
    }
  }
  if (post != nullptr && M >= kRank + kStreams) {
    for (int r = 0; r < R; ++r) {
      for (int st = 0; st < kStreams; ++st) {
        const int m_inj = kRank + st;
        float a = 0.0f;
        for (int s2 = 0; s2 < kStreams; ++s2) {
          float sum = 0.0f;
          for (int kc = 0; kc < 4; ++kc)
            sum += part[((size_t)(kc * kStreams + s2) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m_inj];
          a += inv[r][s2] * sum;
        }
        post[r * kStreams + st] = 2.0f * CpuSigmoid(a * 0.25f);
      }
    }
  }
  const _Float16* scales_base = reinterpret_cast<const _Float16*>(upq + Hc8ScaleOffset(kWide, kRank));
  for (int b = 0; b < kHidden / 16; ++b) {
    float g_part[2][kStreams][16][kPersistentHcQ8MaxRows] = {};
    for (int kh = 0; kh < 2; ++kh) {
      for (int s = 0; s < kStreams; ++s) {
        const int ut = s * (kHidden / 16) + b;
        const uint8_t* qp = upq + ((size_t)ut * (kRank / 16) + kh * 8) * 256;
        for (int row = 0; row < 16; ++row) {
          const _Float16* sp = scales_base + size_t(ut * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
          float acc_half[2][kPersistentHcQ8MaxRows] = {};
          for (int half = 0; half < 2; ++half) {
            const int lane = half * 16 + row;
            for (int p = 0; p < 4; ++p) {
              const uint8_t* qb = qp + (size_t(p * 2) * 16 + lane) * 16;
              const int base = kh * 128 + (p * 2 + half) * 16;
              for (int r = 0; r < R; ++r) {
                for (int i = 0; i < 16; ++i) {
                  const float wf = static_cast<float>(static_cast<_Float16>(float(int(qb[i]) - 128) * float(sp[p])));
                  acc_half[half][r] = std::fmaf(wf, ts[r][base + i], acc_half[half][r]);
                }
              }
            }
          }
          for (int r = 0; r < R; ++r) g_part[kh][s][row][r] = acc_half[0][r] + acc_half[1][r];
        }
      }
    }
    for (int row = 0; row < 16; ++row) {
      const int d = b * 16 + row;
      for (int r = 0; r < R; ++r) {
        float sum = 0.0f;
        for (int st = 0; st < kStreams; ++st) {
          const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
          sum += CpuSigmoid(g) * H[(size_t(r) * kStreams + st) * kHidden + d] * inv[r][st] *
                 w1[size_t(st) * kHidden + d];
        }
        x[size_t(r) * kHidden + d] = CpuRoundH(sum * 0.25f);
      }
    }
  }
}

inline void HcQ8MixR1CpuRef(const uint8_t* upq, const float* w1, const float* part, const float* pss, int M,
                            const float* H, float* x, float* post) {
  HcQ8MixCpuRef(upq, w1, part, pss, M, H, 1, x, post);
}

// Exact CPU simulation of the generalized grid_wgs (16/32/36/40-WG) PersistentHcQ8Kernel<R_MAX>:
//   Phase 1: WGs 0..15 own primary (kc, s) groups (all tile pairs when grid_wgs <= 16, else first 3 tile pairs,
//            plus tail tile 16 with m < M skip + pss); WGs 16..grid_wgs-1 split remaining tile pairs evenly.
//   Grid barrier: publishes part + pss across all grid_wgs WGs.
//   Phase 2: Each WG computes inv + ts once and loops over strided output blocks b = bid, bid + grid_wgs, ...
inline void PersistentHcQ8CpuRef(const uint8_t* fnq, const uint8_t* upq, const float* w1, int M, const float* H,
                                 int R, float* x, float* post, int grid_wgs = 36) {
  std::vector<float> part(size_t(4 * kStreams * kPersistentHcQ8Rows) * kPersistentHcQ8Pad, 0.0f);
  std::vector<float> pss(size_t(4 * kStreams * kPersistentHcQ8Rows), 0.0f);
  const int tiles = (M + 15) / 16;
  const int full_pairs = tiles / 2;
  const bool has_tail = (tiles & 1) != 0;
  const int first_pairs = (grid_wgs <= 16 || full_pairs < 3) ? full_pairs : 3;
  const int per_ks_rem = full_pairs - first_pairs;
  const int total_rem = 16 * per_ks_rem;
  const _Float16* fn_scales = reinterpret_cast<const _Float16*>(fnq + Hc8ScaleOffset(M, kWide));

  auto run_tile = [&](int ks, int tile, const std::vector<float>& hs) {
    if (tile < 0 || tile >= tiles) return;
    const int s = ks & 3;
    const int kc = ks >> 2;
    float partial[4][16][kPersistentHcQ8MaxRows] = {};
    for (int w = 0; w < 4; ++w) {
      const int j_base = s * 128 + kc * 32 + w * 8;
      const uint8_t* qp = fnq + ((size_t)tile * (kWide / 16) + j_base) * 256;
      for (int row = 0; row < 16; ++row) {
        const int m = tile * 16 + row;
        if (m >= M) continue;
        const _Float16* sp = fn_scales + size_t(m) * (kWide / kHc8FnGroup) + (j_base >> 2);
        const _Float16 sc[2] = {sp[0], sp[1]};
        float acc_half[2][kPersistentHcQ8MaxRows] = {};
        for (int half = 0; half < 2; ++half) {
          const int lane = half * 16 + row;
          for (int step_local = 0; step_local < 4; ++step_local) {
            const uint8_t* qb = qp + (size_t(step_local * 2) * 16 + lane) * 16;
            const _Float16 cur_s = (step_local < 2) ? sc[0] : sc[1];
            const int base = w * 128 + (step_local * 2 + half) * 16;
            for (int r = 0; r < R; ++r) {
              for (int i = 0; i < 16; ++i) {
                const float wf = static_cast<float>(static_cast<_Float16>(float(int(qb[i]) - 128) * float(cur_s)));
                acc_half[half][r] = std::fmaf(wf, hs[size_t(r) * 512 + base + i], acc_half[half][r]);
              }
            }
          }
        }
        for (int r = 0; r < R; ++r) partial[w][row][r] = acc_half[0][r] + acc_half[1][r];
      }
    }
    for (int row = 0; row < 16; ++row) {
      const int m = tile * 16 + row;
      if (m < M) {
        for (int r = 0; r < R; ++r) {
          part[((size_t)(kc * kStreams + s) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m] =
              (partial[0][row][r] + partial[1][row][r]) + (partial[2][row][r] + partial[3][row][r]);
        }
      }
    }
  };

  auto stage_hs = [&](int ks, bool write_pss, std::vector<float>& hs) {
    const int s = ks & 3;
    const int kc = ks >> 2;
    const int k0 = kc * 512;
    float w_sq[4][kPersistentHcQ8MaxRows] = {};
    for (int r = 0; r < R; ++r) {
      for (int w = 0; w < 4; ++w) {
        float sq_lane[32];
        for (int lane = 0; lane < 32; ++lane) {
          const int t = w * 32 + lane;
          const float* src = H + (size_t(r) * kStreams + s) * kHidden + k0 + t * 4;
          hs[size_t(r) * 512 + t * 4 + 0] = src[0];
          hs[size_t(r) * 512 + t * 4 + 1] = src[1];
          hs[size_t(r) * 512 + t * 4 + 2] = src[2];
          hs[size_t(r) * 512 + t * 4 + 3] = src[3];
          sq_lane[lane] = src[0] * src[0] + src[1] * src[1] + src[2] * src[2] + src[3] * src[3];
        }
        w_sq[w][r] = WaveSum32Cpu(sq_lane);
      }
      if (write_pss) {
        pss[(kc * kStreams + s) * kPersistentHcQ8Rows + r] = (w_sq[0][r] + w_sq[1][r]) + (w_sq[2][r] + w_sq[3][r]);
      }
    }
  };

  // Phase 1 across grid_wgs resident WGs.
  for (int bid = 0; bid < grid_wgs; ++bid) {
    std::vector<float> hs(size_t(R) * 512, 0.0f);
    if (bid < 16) {
      stage_hs(bid, true, hs);
      for (int p = 0; p < first_pairs; ++p) {
        run_tile(bid, 2 * p, hs);
        run_tile(bid, 2 * p + 1, hs);
      }
      if (has_tail) run_tile(bid, tiles - 1, hs);
    } else if (total_rem > 0) {
      const int rem_wgs = grid_wgs - 16;
      const int rem_id = bid - 16;
      const int start = (rem_id * total_rem) / rem_wgs;
      const int end = ((rem_id + 1) * total_rem) / rem_wgs;
      int cur_ks = -1;
      for (int idx = start; idx < end; ++idx) {
        const int ks = idx / per_ks_rem;
        const int p = first_pairs + (idx % per_ks_rem);
        if (ks != cur_ks) {
          stage_hs(ks, false, hs);
          cur_ks = ks;
        }
        run_tile(ks, 2 * p, hs);
        run_tile(ks, 2 * p + 1, hs);
      }
    }
  }

  // Grid barrier complete -> Phase 2 across grid_wgs resident WGs (strided output blocks).
  const _Float16* up_scales = reinterpret_cast<const _Float16*>(upq + Hc8ScaleOffset(kWide, kRank));
  for (int bid = 0; bid < grid_wgs; ++bid) {
    float inv[kPersistentHcQ8MaxRows][kStreams] = {};
    for (int r = 0; r < R; ++r) {
      for (int st = 0; st < kStreams; ++st) {
        float a = 0.0f;
        for (int kc = 0; kc < 4; ++kc) a += pss[(kc * kStreams + st) * kPersistentHcQ8Rows + r];
        inv[r][st] = 1.0f / std::sqrt(a / float(kHidden) + kEps);
      }
    }
    float ts[kPersistentHcQ8MaxRows][kRank] = {};
    for (int r = 0; r < R; ++r) {
      for (int m = 0; m < kRank; ++m) {
        float a = 0.0f;
        for (int st = 0; st < kStreams; ++st) {
          float sum = 0.0f;
          for (int kc = 0; kc < 4; ++kc)
            sum += part[((size_t)(kc * kStreams + st) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m];
          a += inv[r][st] * sum;
        }
        ts[r][m] = CpuSilu(a * 0.25f);
      }
    }
    if (bid == 0 && post != nullptr && M >= kRank + kStreams) {
      for (int r = 0; r < R; ++r) {
        for (int st = 0; st < kStreams; ++st) {
          const int m_inj = kRank + st;
          float a = 0.0f;
          for (int s2 = 0; s2 < kStreams; ++s2) {
            float sum = 0.0f;
            for (int kc = 0; kc < 4; ++kc)
              sum += part[((size_t)(kc * kStreams + s2) * kPersistentHcQ8Rows + r) * kPersistentHcQ8Pad + m_inj];
            a += inv[r][s2] * sum;
          }
          post[r * kStreams + st] = 2.0f * CpuSigmoid(a * 0.25f);
        }
      }
    }
    for (int b = bid; b < kHidden / 16; b += grid_wgs) {
      float g_part[2][kStreams][16][kPersistentHcQ8MaxRows] = {};
      for (int kh = 0; kh < 2; ++kh) {
        for (int s = 0; s < kStreams; ++s) {
          const int ut = s * (kHidden / 16) + b;
          const uint8_t* qp = upq + ((size_t)ut * (kRank / 16) + kh * 8) * 256;
          for (int row = 0; row < 16; ++row) {
            const _Float16* sp = up_scales + size_t(ut * 16 + row) * (kRank / kHc8UpGroup) + kh * 4;
            float acc_half[2][kPersistentHcQ8MaxRows] = {};
            for (int half = 0; half < 2; ++half) {
              const int lane = half * 16 + row;
              for (int p = 0; p < 4; ++p) {
                const uint8_t* qb = qp + (size_t(p * 2) * 16 + lane) * 16;
                const int base = kh * 128 + (p * 2 + half) * 16;
                for (int r = 0; r < R; ++r) {
                  for (int i = 0; i < 16; ++i) {
                    const float wf =
                        static_cast<float>(static_cast<_Float16>(float(int(qb[i]) - 128) * float(sp[p])));
                    acc_half[half][r] = std::fmaf(wf, ts[r][base + i], acc_half[half][r]);
                  }
                }
              }
            }
            for (int r = 0; r < R; ++r) g_part[kh][s][row][r] = acc_half[0][r] + acc_half[1][r];
          }
        }
      }
      for (int row = 0; row < 16; ++row) {
        const int d = b * 16 + row;
        for (int r = 0; r < R; ++r) {
          float sum = 0.0f;
          for (int st = 0; st < kStreams; ++st) {
            const float g = g_part[0][st][row][r] + g_part[1][st][row][r];
            sum += CpuSigmoid(g) * H[(size_t(r) * kStreams + st) * kHidden + d] * inv[r][st] *
                   w1[size_t(st) * kHidden + d];
          }
          x[size_t(r) * kHidden + d] = CpuRoundH(sum * 0.25f);
        }
      }
    }
  }
}

inline void PersistentHcQ8R1CpuRef(const uint8_t* fnq, const uint8_t* upq, const float* w1, int M, const float* H,
                                   float* x, float* post) {
  PersistentHcQ8CpuRef(fnq, upq, w1, M, H, 1, x, post, 36);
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
using persistent_decode::HcQ8DotsCpuRef;
using persistent_decode::HcQ8DotsR1CpuRef;
using persistent_decode::HcQ8MixCpuRef;
using persistent_decode::HcQ8MixR1CpuRef;
using persistent_decode::kPersistentChannelsPerWg;
using persistent_decode::kPersistentHcQ8MaxRows;
using persistent_decode::kPersistentHcQ8Pad;
using persistent_decode::kPersistentHcQ8Rows;
using persistent_decode::kPersistentHcQ8Tiles;
using persistent_decode::kPersistentMaxResidentWgs;
using persistent_decode::kPersistentMaxWorkgroups;
using persistent_decode::kPersistentThreadsPerWg;
using persistent_decode::PersistentDecodeConfig;
using persistent_decode::PersistentDecodeHcBlockCpuRef;
using persistent_decode::PersistentDecodeLayerViews;
using persistent_decode::PersistentDecodeScratchBytes;
using persistent_decode::PersistentDecodeScratchLayout;
using persistent_decode::PersistentDecodeScratchViews;
using persistent_decode::PersistentDecodeStatus;
using persistent_decode::PersistentDecodeSwitchOn;
using persistent_decode::PersistentHcQ8CpuRef;
using persistent_decode::PersistentHcQ8Eligible;
using persistent_decode::PersistentHcQ8GridWgs;
using persistent_decode::PersistentHcQ8R1CpuRef;
#if defined(__HIPCC__) && !defined(MODULAR_SKIP_SHARED_GLOBALS)
using persistent_decode::PersistentDecodeHcBlockKernel;
#endif

}  // namespace crucible

#undef PERSISTENT_DECODE_HD
