// Coalesced BF16/FP32 GPU LoRA kernels, RAII device storage, and epilogue launchers for internal transformer
// and lm_head PEFT LoRA adapters (peft_lora.h holds the host loader, validator, Hadamard rotation, and CPU ref).
// Computes out += scale * (B @ (A @ x)) in FP32 accumulation with 0 VGPR scratch spills on gfx1151:
//   - R <= kPeftLoraDecodeMaxRows (or exact=true): fixed-order wave32/block reduction (R=1..32 bit-exact per row)
//   - R > kPeftLoraDecodeMaxRows (prefill): 64-row LDS-tiled kernels with coalesced [rank, out_dim] B_T loads
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../runtime/fatal.h"
#include "peft_lora.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_LAYERS_TU)
#include "../gfx1151/common.h"
#endif

#ifndef HIP_OK
#define HIP_OK(x)                                                                             \
  do {                                                                                        \
    hipError_t e_ = (x);                                                                      \
    if (e_ != hipSuccess) crucible::HipFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

#ifndef HIP_OK_CLEANUP
#define HIP_OK_CLEANUP(x)                                                                             \
  do {                                                                                                \
    hipError_t e_ = (x);                                                                              \
    if (e_ != hipSuccess) crucible::HipCleanupFailed(hipGetErrorString(e_), __FILE__, __LINE__, #x); \
  } while (0)
#endif

namespace crucible {

// Row threshold for fixed-order decode/verify kernels (bit-exact across R = 1..32) vs 64-row LDS-tiled prefill.
inline constexpr int kPeftLoraDecodeMaxRows = 32;

// Output epilogue modes for PeftLoraProjBAddKernel / PeftLoraProjBAddTiledKernel.
// When w_gate != nullptr, kAddF16 / kHcResidualF32 / kHcResidualF16 scale acc by w_gate[t * w_stride + w_offset].
enum class PeftLoraEpilogue : int {
  kAddF32 = 0,          // out_f32[t * out_ld + o] += acc
  kAddF16 = 1,          // out_f16[t * out_ld + o] = Fp16FromFloat(fmaf(1, v, Fp16ToFloat(cur)))
  kWeightedAddF32 = 2,  // out_f32[t * out_ld + o] += w_gate[t * w_stride + w_offset] * acc
  kHcResidualF32 = 3,   // H_f32[t * out_ld + s * out_dim + o] = fmaf(post[t * kStreams + s], v, cur)
  kHcResidualF16 = 4,   // H_f16[t * out_ld + s * out_dim + o] += post[t * kStreams + s] * v (Fp16ResidualAdd4)
};

// Packed EXL3 GEMM input index [in_dim / 16][packed_rows][16] (matches exl3/prefill_linear.h PackedIndex).
__host__ __device__ __forceinline__ size_t PeftLoraPackedIndex(int row, int col, int packed_rows) {
  return (static_cast<size_t>(col >> 4) * static_cast<size_t>(packed_rows) + static_cast<size_t>(row)) * 16 +
         static_cast<size_t>(col & 15);
}

// Non-owning device weight descriptor for one active PEFT LoRA module.
struct PeftLoraDev {
  const float* a_f32 = nullptr;       // [rank, in_dim] FP32 (mutually exclusive with a_bf16)
  const uint16_t* a_bf16 = nullptr;   // [rank, in_dim] BF16 (mutually exclusive with a_f32)
  const uint16_t* b_bf16_t = nullptr; // [rank, out_dim] BF16 transposed (mutually exclusive with b_f32_t)
  const float* b_f32_t = nullptr;     // [rank, out_dim] FP32 transposed (mutually exclusive with b_bf16_t)
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
  float scale = 0.f;

  bool Valid() const noexcept {
    const bool has_a = (a_f32 != nullptr) != (a_bf16 != nullptr);
    const bool has_b = (b_bf16_t != nullptr) != (b_f32_t != nullptr);
    return has_a && has_b && in_dim > 0 && out_dim > 0 && rank > 0 && rank <= kPeftLoraMaxRank &&
           std::isfinite(scale) && scale > 0.f;
  }

  bool HasAnyPointer() const noexcept {
    return a_f32 != nullptr || a_bf16 != nullptr || b_bf16_t != nullptr || b_f32_t != nullptr;
  }
};

// Allocator operation table so tests can deterministically inject OOM and cleanup failures without GPU exhaustion.
struct PeftLoraHipAllocOps {
  hipError_t (*alloc)(void** ptr, size_t bytes) = nullptr;
  hipError_t (*copy_h2d)(void* dst, const void* src, size_t bytes) = nullptr;
  hipError_t (*free_fn)(void* ptr) = nullptr;

  static PeftLoraHipAllocOps Default() noexcept {
    return {
        [](void** ptr, size_t bytes) -> hipError_t { return hipMalloc(ptr, bytes); },
        [](void* dst, const void* src, size_t bytes) -> hipError_t {
          return hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice);
        },
        [](void* ptr) -> hipError_t { return hipFree(ptr); },
    };
  }
};

namespace peft_lora_device_detail {

template <class T>
inline bool AllocAndCopy(const PeftLoraHipAllocOps& ops, T*& dst, const T* src, size_t count) {
  if (count == 0) return true;
  void* raw = nullptr;
  const size_t bytes = count * sizeof(T);
  const hipError_t e_alloc = ops.alloc(&raw, bytes);
  if (e_alloc != hipSuccess) {
    HIP_OK(e_alloc);
    return false;
  }
  dst = static_cast<T*>(raw);
  const hipError_t e_copy = ops.copy_h2d(dst, src, bytes);
  if (e_copy != hipSuccess) {
    HIP_OK(e_copy);
    return false;
  }
  return true;
}

inline bool AllocZeroedOrUninit(const PeftLoraHipAllocOps& ops, float*& dst, size_t count) {
  if (count == 0) return true;
  void* raw = nullptr;
  const size_t bytes = count * sizeof(float);
  const hipError_t e_alloc = ops.alloc(&raw, bytes);
  if (e_alloc != hipSuccess) {
    HIP_OK(e_alloc);
    return false;
  }
  dst = static_cast<float*>(raw);
  return true;
}

}  // namespace peft_lora_device_detail

// Owning RAII GPU storage for one active PEFT LoRA module with rollback-on-OOM and noexcept HIP_OK_CLEANUP teardown.
class PeftLoraModuleStorage {
 public:
  PeftLoraModuleStorage() = default;
  PeftLoraModuleStorage(const PeftLoraModuleStorage&) = delete;
  PeftLoraModuleStorage& operator=(const PeftLoraModuleStorage&) = delete;

  PeftLoraModuleStorage(PeftLoraModuleStorage&& o) noexcept
      : a_f32_(std::exchange(o.a_f32_, nullptr)),
        a_bf16_(std::exchange(o.a_bf16_, nullptr)),
        b_bf16_t_(std::exchange(o.b_bf16_t_, nullptr)),
        b_f32_t_(std::exchange(o.b_f32_t_, nullptr)),
        dev_(std::exchange(o.dev_, {})),
        ops_(o.ops_) {}

  PeftLoraModuleStorage& operator=(PeftLoraModuleStorage&& o) noexcept {
    if (this != &o) {
      Free();
      a_f32_ = std::exchange(o.a_f32_, nullptr);
      a_bf16_ = std::exchange(o.a_bf16_, nullptr);
      b_bf16_t_ = std::exchange(o.b_bf16_t_, nullptr);
      b_f32_t_ = std::exchange(o.b_f32_t_, nullptr);
      dev_ = std::exchange(o.dev_, {});
      ops_ = o.ops_;
    }
    return *this;
  }

  ~PeftLoraModuleStorage() { Free(); }

  bool HasGpuAllocations() const noexcept {
    return a_f32_ != nullptr || a_bf16_ != nullptr || b_bf16_t_ != nullptr || b_f32_t_ != nullptr;
  }
  bool Valid() const noexcept { return dev_.Valid(); }
  const PeftLoraDev& Dev() const noexcept { return dev_; }

  void Free() noexcept {
    auto release = [this](auto*& slot) {
      if (auto* p = std::exchange(slot, nullptr)) {
        HIP_OK_CLEANUP(ops_.free_fn(p));
      }
    };
    release(a_f32_);
    release(a_bf16_);
    release(b_bf16_t_);
    release(b_f32_t_);
    dev_ = {};
  }

  void Upload(const PeftLoraModule& mod, const float* a_f32_override = nullptr,
              PeftLoraHipAllocOps ops = PeftLoraHipAllocOps::Default()) {
    Free();
    if (!mod.Active()) return;
    ops_ = ops;
    const size_t na = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.in_dim);
    const size_t nb = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.out_dim);
    try {
      bool ok = true;
      if (a_f32_override != nullptr) {
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_f32_, a_f32_override, na);
      } else if (mod.a_is_bf16) {
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_bf16_, mod.a_bf16.data(), na);
      } else {
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_f32_, mod.a_f32.data(), na);
      }
      if (ok) {
        if (mod.b_is_bf16) {
          ok = peft_lora_device_detail::AllocAndCopy(ops_, b_bf16_t_, mod.b_bf16_t.data(), nb);
        } else {
          ok = peft_lora_device_detail::AllocAndCopy(ops_, b_f32_t_, mod.b_f32_t.data(), nb);
        }
      }
      if (!ok) {
        Free();
        return;
      }
    } catch (...) {
      Free();
      throw;
    }
    dev_.a_f32 = a_f32_;
    dev_.a_bf16 = a_bf16_;
    dev_.b_bf16_t = b_bf16_t_;
    dev_.b_f32_t = b_f32_t_;
    dev_.in_dim = mod.in_dim;
    dev_.out_dim = mod.out_dim;
    dev_.rank = mod.rank;
    dev_.scale = mod.scale;
  }

 private:
  float* a_f32_ = nullptr;
  uint16_t* a_bf16_ = nullptr;
  uint16_t* b_bf16_t_ = nullptr;
  float* b_f32_t_ = nullptr;
  PeftLoraDev dev_{};
  PeftLoraHipAllocOps ops_ = PeftLoraHipAllocOps::Default();
};

// Owning RAII GPU storage for a full PEFT LoRA adapter (all 13 trunk targets per layer + lm_head + mid scratch).
// Zero-masked modules allocate 0 device bytes. Matches PR #640's HasGpuAllocations() / sync-before-Free() contract.
class PeftLoraGpuStorage {
 public:
  PeftLoraGpuStorage() = default;
  PeftLoraGpuStorage(const PeftLoraGpuStorage&) = delete;
  PeftLoraGpuStorage& operator=(const PeftLoraGpuStorage&) = delete;
  ~PeftLoraGpuStorage() { Free(); }

  bool HasGpuAllocations() const noexcept {
    if (mid_ != nullptr || lm_head_.HasGpuAllocations()) return true;
    return std::any_of(trunk_.begin(), trunk_.end(), [](const auto& m) { return m.HasGpuAllocations(); });
  }

  void Free() noexcept {
    if (float* p = std::exchange(mid_, nullptr)) {
      HIP_OK_CLEANUP(ops_.free_fn(p));
    }
    lm_head_.Free();
    for (auto& mod : trunk_) mod.Free();
    trunk_.clear();
    layer_active_mask_.clear();
    num_layers_ = 0;
    rank_ = 0;
    mid_rows_ = 0;
    registered_modules_ = 0;
    active_modules_ = 0;
    skipped_zero_modules_ = 0;
    has_trunk_targets_ = false;
    sha256_.clear();
  }

  // Uploads all active modules from host and allocates mid scratch [max_mid_rows, host.cfg.r].
  // rotated_trunk_a (optional) has host.trunk.size() entries; non-empty entries override A with FP32 EXL3-rotated A.
  void Load(const PeftLoraHost& host, int max_mid_rows,
            const std::vector<std::vector<float>>* rotated_trunk_a = nullptr,
            const std::vector<float>* rotated_lm_head_a = nullptr,
            PeftLoraHipAllocOps ops = PeftLoraHipAllocOps::Default()) {
    Free();
    if (!host.Valid()) return;
    if (rotated_trunk_a != nullptr && rotated_trunk_a->size() != host.trunk.size()) {
      Fatal(FatalKind::kDevice, 1, "peft lora: rotated_trunk_a size mismatch with host.trunk");
    }
    if (host.active_modules > 0 && max_mid_rows <= 0) {
      Fatal(FatalKind::kDevice, 1, "peft lora: max_mid_rows must be positive when adapter has active modules");
    }
    ops_ = ops;
    try {
      trunk_.resize(host.trunk.size());
      for (size_t i = 0; i < host.trunk.size(); ++i) {
        if (!host.trunk[i].Active()) continue;
        const size_t na = static_cast<size_t>(host.trunk[i].rank) * static_cast<size_t>(host.trunk[i].in_dim);
        const float* a_ov = nullptr;
        if (rotated_trunk_a != nullptr && i < rotated_trunk_a->size() && !(*rotated_trunk_a)[i].empty()) {
          if ((*rotated_trunk_a)[i].size() != na) {
            Fatal(FatalKind::kDevice, 1, "peft lora: rotated trunk A override length mismatch");
          }
          a_ov = (*rotated_trunk_a)[i].data();
        }
        trunk_[i].Upload(host.trunk[i], a_ov, ops_);
        if (!trunk_[i].Valid()) {
          Free();
          return;
        }
      }
      if (host.lm_head.Active()) {
        const size_t na = static_cast<size_t>(host.lm_head.rank) * static_cast<size_t>(host.lm_head.in_dim);
        const float* lm_ov = nullptr;
        if (rotated_lm_head_a != nullptr && !rotated_lm_head_a->empty()) {
          if (rotated_lm_head_a->size() != na) {
            Fatal(FatalKind::kDevice, 1, "peft lora: rotated lm_head A override length mismatch");
          }
          lm_ov = rotated_lm_head_a->data();
        }
        lm_head_.Upload(host.lm_head, lm_ov, ops_);
        if (!lm_head_.Valid()) {
          Free();
          return;
        }
      }
      if (host.active_modules > 0) {
        const size_t mid_elems = static_cast<size_t>(max_mid_rows) * static_cast<size_t>(host.cfg.r);
        if (!peft_lora_device_detail::AllocZeroedOrUninit(ops_, mid_, mid_elems)) {
          Free();
          return;
        }
      }
    } catch (...) {
      Free();
      throw;
    }
    num_layers_ = host.geom.num_layers;
    rank_ = host.cfg.r;
    mid_rows_ = host.active_modules > 0 ? max_mid_rows : 0;
    registered_modules_ = host.registered_modules;
    active_modules_ = host.active_modules;
    skipped_zero_modules_ = host.skipped_zero_modules;
    layer_active_mask_ = host.layer_active_mask;
    has_trunk_targets_ = host.has_trunk_targets;
    sha256_ = host.sha256;
  }

  const PeftLoraDev* Find(int layer, PeftLoraTarget target) const noexcept {
    if (target == PeftLoraTarget::kLmHead) {
      return (layer == -1 && lm_head_.Valid()) ? &lm_head_.Dev() : nullptr;
    }
    const int ti = static_cast<int>(target);
    if (layer < 0 || layer >= num_layers_ || ti < 0 || ti >= kPeftLoraTrunkTargetCount) return nullptr;
    const size_t idx = static_cast<size_t>(layer) * kPeftLoraTrunkTargetCount + static_cast<size_t>(ti);
    return (idx < trunk_.size() && trunk_[idx].Valid()) ? &trunk_[idx].Dev() : nullptr;
  }

  bool HasLayerMask(int li, uint32_t mask) const noexcept {
    return li >= 0 && static_cast<size_t>(li) < layer_active_mask_.size() && (layer_active_mask_[li] & mask) != 0u;
  }

  bool HasTarget(int layer, PeftLoraTarget target) const noexcept { return Find(layer, target) != nullptr; }
  bool HasGdnLayer(int li) const noexcept { return HasLayerMask(li, 0x001Fu); }
  bool HasQsaLayer(int li) const noexcept { return HasLayerMask(li, 0x01E0u); }
  bool HasMoeGate(int li) const noexcept { return HasLayerMask(li, 1u << 9); }
  bool HasSharedGateUp(int li) const noexcept { return HasLayerMask(li, 0x0C00u); }
  bool HasSharedDown(int li) const noexcept { return HasLayerMask(li, 1u << 12); }
  bool HasAnyLayerTarget(int li) const noexcept { return HasLayerMask(li, 0x1FFFu); }
  bool HasTrunkTargets() const noexcept { return has_trunk_targets_; }
  bool HasLmHead() const noexcept { return lm_head_.Valid(); }

  float* Mid() const noexcept { return mid_; }
  int MidCapacityRows() const noexcept { return mid_rows_; }
  int Rank() const noexcept { return rank_; }
  int RegisteredModules() const noexcept { return registered_modules_; }
  int ActiveModules() const noexcept { return active_modules_; }
  int SkippedZeroModules() const noexcept { return skipped_zero_modules_; }
  const std::string& Sha256() const noexcept { return sha256_; }

 private:
  std::vector<PeftLoraModuleStorage> trunk_;
  PeftLoraModuleStorage lm_head_;
  float* mid_ = nullptr;
  int num_layers_ = 0;
  int rank_ = 0;
  int mid_rows_ = 0;
  int registered_modules_ = 0;
  int active_modules_ = 0;
  int skipped_zero_modules_ = 0;
  std::vector<uint32_t> layer_active_mask_;
  bool has_trunk_targets_ = false;
  std::string sha256_;
  PeftLoraHipAllocOps ops_ = PeftLoraHipAllocOps::Default();
};

#if defined(MODULAR_BUILD) && !defined(MODULAR_LAYERS_TU)

void LaunchPeftLoraProjAF32(const PeftLoraDev& lora, const float* x, int x_ld, float* mid, int R,
                            hipStream_t stream = 0, bool exact = false);

void LaunchPeftLoraProjAF16(const PeftLoraDev& lora, const __half* x, int x_ld, float* mid, int R,
                            hipStream_t stream = 0, bool exact = false, int packed_rows = 0,
                            int packed_row_off = 0);

void LaunchPeftLoraProjBAdd(const PeftLoraDev& lora, const float* mid, void* out, int out_ld, int R,
                            PeftLoraEpilogue epilogue = PeftLoraEpilogue::kAddF32, const float* post = nullptr,
                            const float* w_gate = nullptr, int w_stride = 1, int w_offset = 0,
                            hipStream_t stream = 0, bool exact = false);

#else

namespace peft_lora_kernel_detail {

__device__ __forceinline__ void Fp16ResidualAdd1(uint16_t* dst, float v, float scale) {
  *dst = Fp16FromFloat(fmaf(scale, v, Fp16ToFloat(*dst)));
}

template <bool kHalfX, bool kPacked>
__device__ __forceinline__ float LoadActElem(const void* x, int t, int d, int x_ld, int packed_rows,
                                             int packed_row_off) {
  if constexpr (kHalfX) {
    const __half* xh = static_cast<const __half*>(x);
    if constexpr (kPacked) return __half2float(xh[PeftLoraPackedIndex(packed_row_off + t, d, packed_rows)]);
    return __half2float(xh[static_cast<size_t>(t) * static_cast<size_t>(x_ld) + static_cast<size_t>(d)]);
  }
  return static_cast<const float*>(x)[static_cast<size_t>(t) * static_cast<size_t>(x_ld) + static_cast<size_t>(d)];
}

template <bool kBf16>
__device__ __forceinline__ float LoadWeightElem(const void* w, size_t idx) {
  if constexpr (kBf16) return Bf16(static_cast<const uint16_t*>(w)[idx]);
  return static_cast<const float*>(w)[idx];
}

__device__ __forceinline__ float LoadGateWeight(const float* w_gate, int t, int w_stride, int w_offset) {
  return w_gate[static_cast<size_t>(t) * static_cast<size_t>(w_stride) + static_cast<size_t>(w_offset)];
}

__device__ __forceinline__ void ScaleVec4(const float acc[4], const float* w_gate, int t, int w_stride, int w_offset,
                                          float out_v[4]) {
  if (w_gate != nullptr) {
    const float w = LoadGateWeight(w_gate, t, w_stride, w_offset);
#pragma unroll
    for (int c = 0; c < 4; ++c) out_v[c] = w * acc[c];
  } else {
#pragma unroll
    for (int c = 0; c < 4; ++c) out_v[c] = acc[c];
  }
}

__device__ __forceinline__ void Fp16AddSingleOrVec4(uint16_t* dst, float v, float scale, bool vec4_ok) {
  if (vec4_ok) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int base = lane & ~3;
    const float v4[4] = {__shfl(v, base + 0), __shfl(v, base + 1), __shfl(v, base + 2), __shfl(v, base + 3)};
    if ((lane & 3) == 0) Fp16ResidualAdd4(dst, v4, scale);
  } else {
    Fp16ResidualAdd1(dst, v, scale);
  }
}

// Applies the chosen epilogue for one row t and one column o (or 4-lane vectorized Fp16ResidualAdd4).
template <PeftLoraEpilogue kEpi>
__device__ __forceinline__ void ApplyEpilogueSingle(void* out, int out_ld, int out_dim, int t, int o, float acc,
                                                    const float* post, const float* w_gate, int w_stride,
                                                    int w_offset, bool vec4_ok) {
  const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(out_ld);
  if constexpr (kEpi == PeftLoraEpilogue::kAddF32) {
    static_cast<float*>(out)[row_off + static_cast<size_t>(o)] += acc;
  } else if constexpr (kEpi == PeftLoraEpilogue::kWeightedAddF32) {
    const float w = LoadGateWeight(w_gate, t, w_stride, w_offset);
    static_cast<float*>(out)[row_off + static_cast<size_t>(o)] += w * acc;
  } else if constexpr (kEpi == PeftLoraEpilogue::kAddF16) {
    const float v = (w_gate != nullptr) ? (LoadGateWeight(w_gate, t, w_stride, w_offset) * acc) : acc;
    Fp16AddSingleOrVec4(static_cast<uint16_t*>(out) + row_off + static_cast<size_t>(o), v, 1.f, vec4_ok);
  } else if constexpr (kEpi == PeftLoraEpilogue::kHcResidualF32) {
    const float v = (w_gate != nullptr) ? (LoadGateWeight(w_gate, t, w_stride, w_offset) * acc) : acc;
    float* hr = static_cast<float*>(out) + row_off;
    const float* pr = post + static_cast<size_t>(t) * kStreams;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(out_dim) + static_cast<size_t>(o);
      hr[idx] = __fmaf_rn(pr[s], v, hr[idx]);
    }
  } else if constexpr (kEpi == PeftLoraEpilogue::kHcResidualF16) {
    const float v = (w_gate != nullptr) ? (LoadGateWeight(w_gate, t, w_stride, w_offset) * acc) : acc;
    uint16_t* hr = static_cast<uint16_t*>(out) + row_off + static_cast<size_t>(o);
    const float* pr = post + static_cast<size_t>(t) * kStreams;
    if (vec4_ok) {
      const int lane = static_cast<int>(threadIdx.x) & 31;
      const int base = lane & ~3;
      const float v4[4] = {__shfl(v, base + 0), __shfl(v, base + 1), __shfl(v, base + 2), __shfl(v, base + 3)};
      if ((lane & 3) == 0) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
          Fp16ResidualAdd4(hr + static_cast<size_t>(s) * static_cast<size_t>(out_dim), v4, pr[s]);
        }
      }
    } else {
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        Fp16ResidualAdd1(hr + static_cast<size_t>(s) * static_cast<size_t>(out_dim), v, pr[s]);
      }
    }
  }
}

// Applies the chosen epilogue for one row t and up to 4 contiguous columns [o0, o0 + 4).
template <PeftLoraEpilogue kEpi>
__device__ __forceinline__ void ApplyEpilogueVec4(void* out, int out_ld, int out_dim, int t, int o0,
                                                  const float acc[4], const float* post, const float* w_gate,
                                                  int w_stride, int w_offset, bool vec4_f16_ok) {
  const size_t base_off = static_cast<size_t>(t) * static_cast<size_t>(out_ld) + static_cast<size_t>(o0);
  if constexpr (kEpi == PeftLoraEpilogue::kAddF32 || kEpi == PeftLoraEpilogue::kWeightedAddF32) {
    const float w = (kEpi == PeftLoraEpilogue::kWeightedAddF32) ? LoadGateWeight(w_gate, t, w_stride, w_offset) : 1.f;
    float* yr = static_cast<float*>(out) + base_off;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (o0 + c < out_dim) yr[c] += (kEpi == PeftLoraEpilogue::kWeightedAddF32) ? (w * acc[c]) : acc[c];
    }
  } else if constexpr (kEpi == PeftLoraEpilogue::kAddF16) {
    float v[4];
    ScaleVec4(acc, w_gate, t, w_stride, w_offset, v);
    uint16_t* dst = static_cast<uint16_t*>(out) + base_off;
    if (vec4_f16_ok) {
      Fp16ResidualAdd4(dst, v, 1.f);
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (o0 + c < out_dim) Fp16ResidualAdd1(dst + c, v[c], 1.f);
      }
    }
  } else if constexpr (kEpi == PeftLoraEpilogue::kHcResidualF32) {
    float v[4];
    ScaleVec4(acc, w_gate, t, w_stride, w_offset, v);
    float* hr = static_cast<float*>(out) + base_off;
    const float* pr = post + static_cast<size_t>(t) * kStreams;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      float* hs = hr + static_cast<size_t>(s) * static_cast<size_t>(out_dim);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (o0 + c < out_dim) hs[c] = __fmaf_rn(pr[s], v[c], hs[c]);
      }
    }
  } else if constexpr (kEpi == PeftLoraEpilogue::kHcResidualF16) {
    float v[4];
    ScaleVec4(acc, w_gate, t, w_stride, w_offset, v);
    uint16_t* hr = static_cast<uint16_t*>(out) + base_off;
    const float* pr = post + static_cast<size_t>(t) * kStreams;
    if (vec4_f16_ok) {
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        Fp16ResidualAdd4(hr + static_cast<size_t>(s) * static_cast<size_t>(out_dim), v, pr[s]);
      }
    } else {
#pragma unroll
      for (int s = 0; s < kStreams; ++s) {
        uint16_t* hs = hr + static_cast<size_t>(s) * static_cast<size_t>(out_dim);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          if (o0 + c < out_dim) Fp16ResidualAdd1(hs + c, v[c], pr[s]);
        }
      }
    }
  }
}

}  // namespace peft_lora_kernel_detail

// Step 1 (decode/verify/exact): mid[t, k] = scale * dot(x[t], A[k]) in fixed stride-256 + wave32 + block order.
// Processes up to 4 rows per block (reading A[k] once) while keeping every row bit-exact to R=1.
// Launch: grid(rank, (R + 3) / 4), block(256).
template <bool kHalfX, bool kBf16A, bool kPacked>
__global__ void __launch_bounds__(256) PeftLoraProjAKernel(
    const void* __restrict__ x, int x_ld, const void* __restrict__ a, float* __restrict__ mid,
    float scale, int R, int in_dim, int rank, int packed_rows, int packed_row_off) {
  const int k = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int rows = (R - t0 < 4) ? (R - t0) : 4;
  if (rows <= 0 || k >= rank) return;

  const size_t a_base = static_cast<size_t>(k) * static_cast<size_t>(in_dim);
  float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
  for (int d = tid; d < in_dim; d += 256) {
    const float av = peft_lora_kernel_detail::LoadWeightElem<kBf16A>(a, a_base + static_cast<size_t>(d));
    sum0 = __fmaf_rn(peft_lora_kernel_detail::LoadActElem<kHalfX, kPacked>(x, t0 + 0, d, x_ld, packed_rows,
                                                                            packed_row_off),
                     av, sum0);
    if (rows > 1) {
      sum1 = __fmaf_rn(peft_lora_kernel_detail::LoadActElem<kHalfX, kPacked>(x, t0 + 1, d, x_ld, packed_rows,
                                                                              packed_row_off),
                       av, sum1);
    }
    if (rows > 2) {
      sum2 = __fmaf_rn(peft_lora_kernel_detail::LoadActElem<kHalfX, kPacked>(x, t0 + 2, d, x_ld, packed_rows,
                                                                              packed_row_off),
                       av, sum2);
    }
    if (rows > 3) {
      sum3 = __fmaf_rn(peft_lora_kernel_detail::LoadActElem<kHalfX, kPacked>(x, t0 + 3, d, x_ld, packed_rows,
                                                                              packed_row_off),
                       av, sum3);
    }
  }

  __shared__ float red[4][8];
  const int wave = tid >> 5;
  const int lane = tid & 31;
  sum0 = WaveSum(sum0);
  if (rows > 1) sum1 = WaveSum(sum1);
  if (rows > 2) sum2 = WaveSum(sum2);
  if (rows > 3) sum3 = WaveSum(sum3);
  if (lane == 0) {
    red[0][wave] = sum0;
    if (rows > 1) red[1][wave] = sum1;
    if (rows > 2) red[2][wave] = sum2;
    if (rows > 3) red[3][wave] = sum3;
  }
  __syncthreads();

  if (tid < rows) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[tid][w];
    mid[static_cast<size_t>(t0 + tid) * static_cast<size_t>(rank) + static_cast<size_t>(k)] = tot * scale;
  }
}

// Step 1 (prefill tiled 64x32x32): mid[t, k] = scale * dot(x[t], A[k]) in fixed ascending d = 0..in_dim-1 order.
// Reads A once per 64 tokens (64x DRAM traffic reduction vs decode).
// Launch: grid((rank + 31) / 32, (R + 63) / 64), block(256).
template <bool kHalfX, bool kBf16A, bool kPacked>
__global__ void __launch_bounds__(256) PeftLoraProjATiledKernel(
    const void* __restrict__ x, int x_ld, const void* __restrict__ a, float* __restrict__ mid,
    float scale, int R, int in_dim, int rank, int packed_rows, int packed_row_off) {
  __shared__ float sX[64][33];
  __shared__ float sW[32][33];
  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk = tid & 31;
  const int lr0 = tid >> 5;
  float acc[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};

  for (int k0 = 0; k0 < in_dim; k0 += 32) {
    const int d = k0 + lk;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0 + i * 8;
      const int t = t0 + lr;
      sX[lr][lk] = (t < R && d < in_dim)
                       ? peft_lora_kernel_detail::LoadActElem<kHalfX, kPacked>(x, t, d, x_ld, packed_rows,
                                                                               packed_row_off)
                       : 0.f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lr = lr0 + i * 8;
      const int n = n0 + lr;
      sW[lr][lk] = (n < rank && d < in_dim)
                       ? peft_lora_kernel_detail::LoadWeightElem<kBf16A>(
                             a, static_cast<size_t>(n) * static_cast<size_t>(in_dim) + static_cast<size_t>(d))
                       : 0.f;
    }
    __syncthreads();
    const int k_end = (in_dim - k0 < 32) ? (in_dim - k0) : 32;
#pragma unroll 4
    for (int kk = 0; kk < k_end; ++kk) {
      const float w0 = sW[tx][kk];
      const float w1 = sW[tx + 16][kk];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float xv = sX[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(xv, w0, acc[m][0]);
        acc[m][1] = __fmaf_rn(xv, w1, acc[m][1]);
      }
    }
    __syncthreads();
  }

  const int o0 = n0 + tx;
  const int o1 = o0 + 16;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= R) continue;
    float* mr = mid + static_cast<size_t>(t) * static_cast<size_t>(rank);
    if (o0 < rank) mr[o0] = acc[m][0] * scale;
    if (o1 < rank) mr[o1] = acc[m][1] * scale;
  }
}

// Step 2 (decode/verify/exact): out += mid @ B_T with 100% coalesced [rank, out_dim] B_T loads (4 rows/block).
// Launch: grid((out_dim + 255) / 256, (R + 3) / 4), block(256).
template <bool kBf16B, PeftLoraEpilogue kEpi>
__global__ void __launch_bounds__(256) PeftLoraProjBAddKernel(
    const float* __restrict__ mid, const void* __restrict__ b_t, void* __restrict__ out, int out_ld,
    int R, int out_dim, int rank, const float* __restrict__ post, const float* __restrict__ w_gate,
    int w_stride, int w_offset) {
  const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  if (o >= out_dim) return;
  const int rows = (R - t0 < 4) ? (R - t0) : 4;
  if (rows <= 0) return;

  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  for (int k = 0; k < rank; ++k) {
    const float bv = peft_lora_kernel_detail::LoadWeightElem<kBf16B>(
        b_t, static_cast<size_t>(k) * static_cast<size_t>(out_dim) + static_cast<size_t>(o));
    acc0 = __fmaf_rn(mid[static_cast<size_t>(t0 + 0) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc0);
    if (rows > 1) {
      acc1 =
          __fmaf_rn(mid[static_cast<size_t>(t0 + 1) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc1);
    }
    if (rows > 2) {
      acc2 =
          __fmaf_rn(mid[static_cast<size_t>(t0 + 2) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc2);
    }
    if (rows > 3) {
      acc3 =
          __fmaf_rn(mid[static_cast<size_t>(t0 + 3) * static_cast<size_t>(rank) + static_cast<size_t>(k)], bv, acc3);
    }
  }

  const bool vec4_ok = ((out_dim & 3) == 0) && ((out_ld & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u);
  peft_lora_kernel_detail::ApplyEpilogueSingle<kEpi>(out, out_ld, out_dim, t0 + 0, o, acc0, post, w_gate, w_stride,
                                                     w_offset, vec4_ok);
  if (rows > 1) {
    peft_lora_kernel_detail::ApplyEpilogueSingle<kEpi>(out, out_ld, out_dim, t0 + 1, o, acc1, post, w_gate, w_stride,
                                                       w_offset, vec4_ok);
  }
  if (rows > 2) {
    peft_lora_kernel_detail::ApplyEpilogueSingle<kEpi>(out, out_ld, out_dim, t0 + 2, o, acc2, post, w_gate, w_stride,
                                                       w_offset, vec4_ok);
  }
  if (rows > 3) {
    peft_lora_kernel_detail::ApplyEpilogueSingle<kEpi>(out, out_ld, out_dim, t0 + 3, o, acc3, post, w_gate, w_stride,
                                                       w_offset, vec4_ok);
  }
}

// Step 2 (prefill tiled 64x64x32): out += mid @ B_T with 100% coalesced [rank, out_dim] B_T loads.
// Matches PeftLoraProjBAddKernel's k = 0..rank-1 FMA order bit-for-bit and uses vectorized Fp16ResidualAdd4.
// Launch: grid((out_dim + 63) / 64, (R + 63) / 64), block(256).
template <bool kBf16B, PeftLoraEpilogue kEpi>
__global__ void __launch_bounds__(256) PeftLoraProjBAddTiledKernel(
    const float* __restrict__ mid, const void* __restrict__ b_t, void* __restrict__ out, int out_ld,
    int R, int out_dim, int rank, const float* __restrict__ post, const float* __restrict__ w_gate,
    int w_stride, int w_offset) {
  __shared__ float sM[64][33];
  __shared__ __attribute__((aligned(16))) float sB[32][68];
  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int t0 = static_cast<int>(blockIdx.y) * 64;
  const int tx = tid & 15;
  const int ty = tid >> 4;
  const int lk_m = tid & 31;
  const int lr0_m = tid >> 5;
  const int ln_b = tid & 63;
  const int lk0_b = tid >> 6;
  float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  for (int k0 = 0; k0 < rank; k0 += 32) {
    const int km = k0 + lk_m;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lr = lr0_m + i * 8;
      const int t = t0 + lr;
      sM[lr][lk_m] = (t < R && km < rank) ? mid[static_cast<size_t>(t) * static_cast<size_t>(rank) + km] : 0.f;
    }
    const int nb = n0 + ln_b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lk = lk0_b + i * 4;
      const int kb = k0 + lk;
      sB[lk][ln_b] = (kb < rank && nb < out_dim)
                         ? peft_lora_kernel_detail::LoadWeightElem<kBf16B>(
                               b_t, static_cast<size_t>(kb) * static_cast<size_t>(out_dim) + static_cast<size_t>(nb))
                         : 0.f;
    }
    __syncthreads();
    const int k_end = (rank - k0 < 32) ? (rank - k0) : 32;
#pragma unroll 4
    for (int kk = 0; kk < k_end; ++kk) {
      const float4 bv = *reinterpret_cast<const float4*>(&sB[kk][tx * 4]);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float mv = sM[ty + m * 16][kk];
        acc[m][0] = __fmaf_rn(mv, bv.x, acc[m][0]);
        acc[m][1] = __fmaf_rn(mv, bv.y, acc[m][1]);
        acc[m][2] = __fmaf_rn(mv, bv.z, acc[m][2]);
        acc[m][3] = __fmaf_rn(mv, bv.w, acc[m][3]);
      }
    }
    __syncthreads();
  }

  const int o0 = n0 + tx * 4;
  if (o0 >= out_dim) return;
  const bool aligned_ptr = (reinterpret_cast<uintptr_t>(out) & 7u) == 0u;
  const bool full4 = (o0 + 3) < out_dim;
  const bool vec4_f16_ok =
      full4 && aligned_ptr && ((out_ld & 3) == 0) &&
      (kEpi != PeftLoraEpilogue::kHcResidualF16 || ((out_dim & 3) == 0));
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty + m * 16;
    if (t >= R) continue;
    peft_lora_kernel_detail::ApplyEpilogueVec4<kEpi>(out, out_ld, out_dim, t, o0, acc[m], post, w_gate, w_stride,
                                                     w_offset, vec4_f16_ok);
  }
}

namespace peft_lora_kernel_detail {

template <bool kHalfX, bool kPacked>
inline void DispatchProjA(const PeftLoraDev& lora, const void* x, int x_ld, float* mid, int R,
                          hipStream_t stream, bool exact, int packed_rows, int packed_row_off) {
  const bool use_tiled = (!exact && R > kPeftLoraDecodeMaxRows);
  const void* a_ptr = lora.a_bf16 ? static_cast<const void*>(lora.a_bf16) : static_cast<const void*>(lora.a_f32);
  if (use_tiled) {
    const dim3 grid(static_cast<unsigned>((lora.rank + 31) / 32), static_cast<unsigned>((R + 63) / 64));
    if (lora.a_bf16 != nullptr) {
      PeftLoraProjATiledKernel<kHalfX, true, kPacked><<<grid, 256, 0, stream>>>(
          x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
    } else {
      PeftLoraProjATiledKernel<kHalfX, false, kPacked><<<grid, 256, 0, stream>>>(
          x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned>(lora.rank), static_cast<unsigned>((R + 3) / 4));
  if (lora.a_bf16 != nullptr) {
    PeftLoraProjAKernel<kHalfX, true, kPacked><<<grid, 256, 0, stream>>>(
        x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
  } else {
    PeftLoraProjAKernel<kHalfX, false, kPacked><<<grid, 256, 0, stream>>>(
        x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
  }
}

template <PeftLoraEpilogue kEpi>
inline void DispatchProjBEpilogue(const PeftLoraDev& lora, const float* mid, void* out, int out_ld, int R,
                                  const float* post, const float* w_gate, int w_stride, int w_offset,
                                  hipStream_t stream, bool exact) {
  const bool use_tiled = (!exact && R > kPeftLoraDecodeMaxRows);
  const void* b_ptr = lora.b_bf16_t ? static_cast<const void*>(lora.b_bf16_t)
                                    : static_cast<const void*>(lora.b_f32_t);
  if (use_tiled) {
    const dim3 grid(static_cast<unsigned>((lora.out_dim + 63) / 64), static_cast<unsigned>((R + 63) / 64));
    if (lora.b_bf16_t != nullptr) {
      PeftLoraProjBAddTiledKernel<true, kEpi><<<grid, 256, 0, stream>>>(
          mid, b_ptr, out, out_ld, R, lora.out_dim, lora.rank, post, w_gate, w_stride, w_offset);
    } else {
      PeftLoraProjBAddTiledKernel<false, kEpi><<<grid, 256, 0, stream>>>(
          mid, b_ptr, out, out_ld, R, lora.out_dim, lora.rank, post, w_gate, w_stride, w_offset);
    }
    return;
  }
  const dim3 grid(static_cast<unsigned>((lora.out_dim + 255) / 256), static_cast<unsigned>((R + 3) / 4));
  if (lora.b_bf16_t != nullptr) {
    PeftLoraProjBAddKernel<true, kEpi><<<grid, 256, 0, stream>>>(
        mid, b_ptr, out, out_ld, R, lora.out_dim, lora.rank, post, w_gate, w_stride, w_offset);
  } else {
    PeftLoraProjBAddKernel<false, kEpi><<<grid, 256, 0, stream>>>(
        mid, b_ptr, out, out_ld, R, lora.out_dim, lora.rank, post, w_gate, w_stride, w_offset);
  }
}

}  // namespace peft_lora_kernel_detail

#ifndef MODULAR_BUILD
inline
#endif
void LaunchPeftLoraProjAF32(const PeftLoraDev& lora, const float* x, int x_ld, float* mid, int R,
                            hipStream_t stream = 0, bool exact = false) {
  if (!lora.Valid() || R <= 0) return;
  if (x == nullptr || mid == nullptr || x_ld < lora.in_dim) {
    Fatal(FatalKind::kDevice, 1, "peft lora: invalid F32 ProjA pointer or leading dimension");
  }
  peft_lora_kernel_detail::DispatchProjA<false, false>(lora, x, x_ld, mid, R, stream, exact, 0, 0);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchPeftLoraProjAF16(const PeftLoraDev& lora, const __half* x, int x_ld, float* mid, int R,
                            hipStream_t stream = 0, bool exact = false, int packed_rows = 0,
                            int packed_row_off = 0) {
  if (!lora.Valid() || R <= 0) return;
  if (x == nullptr || mid == nullptr || packed_rows < 0) {
    Fatal(FatalKind::kDevice, 1, "peft lora: invalid F16 ProjA pointer or packed_rows");
  }
  if (packed_rows > 0) {
    if ((lora.in_dim & 15) != 0 || packed_row_off < 0 || packed_row_off > packed_rows - R) {
      Fatal(FatalKind::kDevice, 1, "peft lora: invalid PackedIndex dimensions or row bounds");
    }
    peft_lora_kernel_detail::DispatchProjA<true, true>(lora, x, x_ld, mid, R, stream, exact, packed_rows,
                                                       packed_row_off);
    return;
  }
  if (x_ld < lora.in_dim) {
    Fatal(FatalKind::kDevice, 1, "peft lora: invalid F16 ProjA leading dimension");
  }
  peft_lora_kernel_detail::DispatchProjA<true, false>(lora, x, x_ld, mid, R, stream, exact, 0, 0);
}

#ifndef MODULAR_BUILD
inline
#endif
void LaunchPeftLoraProjBAdd(const PeftLoraDev& lora, const float* mid, void* out, int out_ld, int R,
                            PeftLoraEpilogue epilogue = PeftLoraEpilogue::kAddF32, const float* post = nullptr,
                            const float* w_gate = nullptr, int w_stride = 1, int w_offset = 0,
                            hipStream_t stream = 0, bool exact = false) {
  if (!lora.Valid() || R <= 0) return;
  if (mid == nullptr || out == nullptr) {
    Fatal(FatalKind::kDevice, 1, "peft lora: null mid or out pointer in ProjBAdd");
  }
  const bool is_hc = (epilogue == PeftLoraEpilogue::kHcResidualF32 || epilogue == PeftLoraEpilogue::kHcResidualF16);
  const int min_out_ld = is_hc ? (kStreams * lora.out_dim) : lora.out_dim;
  if (out_ld < min_out_ld) {
    Fatal(FatalKind::kDevice, 1, "peft lora: out_ld is smaller than required output width");
  }
  if (is_hc && post == nullptr) {
    Fatal(FatalKind::kDevice, 1, "peft lora: HC residual epilogue requires non-null post");
  }
  if (epilogue == PeftLoraEpilogue::kWeightedAddF32 && w_gate == nullptr) {
    Fatal(FatalKind::kDevice, 1, "peft lora: weighted epilogue requires non-null w_gate");
  }
  if (epilogue == PeftLoraEpilogue::kAddF32 && w_gate != nullptr) {
    Fatal(FatalKind::kDevice, 1, "peft lora: kAddF32 epilogue rejects non-null w_gate");
  }
  if (w_gate != nullptr && (w_stride < 1 || w_offset < 0 || w_offset >= w_stride)) {
    Fatal(FatalKind::kDevice, 1, "peft lora: invalid w_stride or w_offset");
  }
  switch (epilogue) {
    case PeftLoraEpilogue::kAddF32:
      peft_lora_kernel_detail::DispatchProjBEpilogue<PeftLoraEpilogue::kAddF32>(
          lora, mid, out, out_ld, R, post, w_gate, w_stride, w_offset, stream, exact);
      return;
    case PeftLoraEpilogue::kAddF16:
      peft_lora_kernel_detail::DispatchProjBEpilogue<PeftLoraEpilogue::kAddF16>(
          lora, mid, out, out_ld, R, post, w_gate, w_stride, w_offset, stream, exact);
      return;
    case PeftLoraEpilogue::kWeightedAddF32:
      peft_lora_kernel_detail::DispatchProjBEpilogue<PeftLoraEpilogue::kWeightedAddF32>(
          lora, mid, out, out_ld, R, post, w_gate, w_stride, w_offset, stream, exact);
      return;
    case PeftLoraEpilogue::kHcResidualF32:
      peft_lora_kernel_detail::DispatchProjBEpilogue<PeftLoraEpilogue::kHcResidualF32>(
          lora, mid, out, out_ld, R, post, w_gate, w_stride, w_offset, stream, exact);
      return;
    case PeftLoraEpilogue::kHcResidualF16:
      peft_lora_kernel_detail::DispatchProjBEpilogue<PeftLoraEpilogue::kHcResidualF16>(
          lora, mid, out, out_ld, R, post, w_gate, w_stride, w_offset, stream, exact);
      return;
  }
  Fatal(FatalKind::kDevice, 1, "peft lora: unsupported epilogue mode");
}

#endif  // MODULAR_BUILD && !MODULAR_LAYERS_TU

// Two-stage convenience wrappers (ProjA + ProjBAdd) available in both modular and single-TU builds.
inline void LaunchPeftLoraAddF32(const PeftLoraDev& lora, const float* x, int x_ld, void* out, int out_ld,
                                 float* mid, int R, PeftLoraEpilogue epilogue = PeftLoraEpilogue::kAddF32,
                                 const float* post = nullptr, const float* w_gate = nullptr, int w_stride = 1,
                                 int w_offset = 0, hipStream_t stream = 0, bool exact = false) {
  if (!lora.Valid() || R <= 0) return;
  LaunchPeftLoraProjAF32(lora, x, x_ld, mid, R, stream, exact);
  LaunchPeftLoraProjBAdd(lora, mid, out, out_ld, R, epilogue, post, w_gate, w_stride, w_offset, stream, exact);
}

inline void LaunchPeftLoraAddF16(const PeftLoraDev& lora, const __half* x, int x_ld, void* out, int out_ld,
                                 float* mid, int R, PeftLoraEpilogue epilogue = PeftLoraEpilogue::kAddF32,
                                 const float* post = nullptr, const float* w_gate = nullptr, int w_stride = 1,
                                 int w_offset = 0, hipStream_t stream = 0, bool exact = false,
                                 int packed_rows = 0, int packed_row_off = 0) {
  if (!lora.Valid() || R <= 0) return;
  LaunchPeftLoraProjAF16(lora, x, x_ld, mid, R, stream, exact, packed_rows, packed_row_off);
  LaunchPeftLoraProjBAdd(lora, mid, out, out_ld, R, epilogue, post, w_gate, w_stride, w_offset, stream, exact);
}

}  // namespace crucible
