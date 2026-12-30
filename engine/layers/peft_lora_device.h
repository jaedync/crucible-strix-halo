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
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "../runtime/fatal.h"
#include "peft_lora.h"
#if !defined(MODULAR_BUILD) || defined(MODULAR_LAYERS_TU)
#include "../gfx1151/cache_hints.h"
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

// Row threshold for fixed-order decode/verify kernels (bit-exact across R = 1..32) vs 32-row LDS-tiled prefill.
inline constexpr int kPeftLoraDecodeMaxRows = 32;
// Contiguous device arena slice alignment (matches 64-byte cache lines and 16-byte float4/uint4 vector loads).
inline constexpr size_t kPeftLoraArenaAlign = 64;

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
  const float* a_f32 = nullptr;       // [rank, in_dim] FP32 (mutually exclusive with a_bf16 / a_hilo)
  const uint16_t* a_bf16 = nullptr;   // [rank, in_dim] BF16 (mutually exclusive with a_f32 / a_hilo)
  const uint16_t* a_hilo = nullptr;   // [rank, in_dim/16, 2, 16] FP16 hi/lo split (scale=4096, 4 B/elem)
  const uint16_t* b_bf16_t = nullptr; // [rank, out_dim] BF16 transposed (mutually exclusive with b_f32_t)
  const float* b_f32_t = nullptr;     // [rank, out_dim] FP32 transposed (mutually exclusive with b_bf16_t)
  int in_dim = 0;
  int out_dim = 0;
  int rank = 0;
  float scale = 0.f;
  bool a_bf16_wmma_safe = false;  // true only after load-time check confirms every BF16 A weight has |f| <= 65280.f

  bool Valid() const noexcept {
    const int a_cnt = int(a_f32 != nullptr) + int(a_bf16 != nullptr) + int(a_hilo != nullptr);
    const bool has_b = (b_bf16_t != nullptr) != (b_f32_t != nullptr);
    const bool hilo_ok = (a_hilo == nullptr) || ((in_dim & 15) == 0);
    return a_cnt == 1 && has_b && hilo_ok && in_dim > 0 && out_dim > 0 && rank > 0 && rank <= kPeftLoraMaxRank &&
           std::isfinite(scale) && scale > 0.f;
  }

  bool HasAnyPointer() const noexcept {
    return a_f32 != nullptr || a_bf16 != nullptr || a_hilo != nullptr || b_bf16_t != nullptr || b_f32_t != nullptr;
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

inline constexpr float kPeftWmmaResScale = 4096.f;
inline constexpr float kPeftWmmaInvResScale = 1.f / 4096.f;

inline uint16_t F32ToF16RnBits(float v) noexcept {
  if (!std::isnan(v) && std::fabs(v) > 65504.f) v = std::copysign(65504.f, v);
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp == 128) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  if (exp >= -14) {
    const uint32_t rem = mant & 0x1FFFu;
    const bool up = (rem > 0x1000u) || (rem == 0x1000u && ((mant >> 13) & 1u));
    uint32_t hm = (mant >> 13) + (up ? 1u : 0u);
    int he = exp + 15;
    if (hm == 0x400u) { hm = 0; ++he; }
    if (he >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | static_cast<uint32_t>(he << 10) | hm);
  }
  const int shift = -1 - exp;
  if (shift > 24) return static_cast<uint16_t>(sign);
  const uint32_t full = 0x800000u | mant;
  const uint32_t rem = full & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1);
  uint32_t hm = full >> shift;
  if (rem > half || (rem == half && (hm & 1u))) ++hm;
  return static_cast<uint16_t>(sign | hm);
}

// Checks whether every BF16 weight in A converts to finite FP16 without overflow (|f| <= 65280.f,
// the largest finite BF16 representable as finite FP16; next BF16 is 65536.f -> FP16 Inf).
inline bool Bf16FitsF16Wmma(const uint16_t* src, size_t n) noexcept {
  if (src == nullptr) return false;
  for (size_t i = 0; i < n; ++i) {
    const float f = peft_lora_detail::Bf16ToF32(src[i]);
    if (!std::isfinite(f) || std::fabs(f) > 65280.f) return false;
  }
  return true;
}

// Pre-packs FP32 A [rank, in_dim] into [rank, in_dim/16, 2, 16] FP16 hi/lo pairs (same 4 B/elem footprint)
// so WMMA ProjA loads ready-made FP16 fragments directly without per-wave FP32->FP16 split conversion.
inline bool PackAF32ToHiLo(const float* src, int rank, int in_dim, std::vector<uint16_t>& dst) {
  if ((in_dim & 15) != 0 || src == nullptr || rank <= 0 || in_dim <= 0) return false;
  const size_t n = static_cast<size_t>(rank) * static_cast<size_t>(in_dim);
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(src[i]) || std::fabs(src[i]) > 32000.f) return false;
  }
  dst.resize(n * 2u);
  const int k_blocks = in_dim >> 4;
  for (int k = 0; k < rank; ++k) {
    for (int kb = 0; kb < k_blocks; ++kb) {
      const size_t src_off = static_cast<size_t>(k) * static_cast<size_t>(in_dim) + static_cast<size_t>(kb * 16);
      const size_t dst_off = (static_cast<size_t>(k) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb)) * 32u;
      for (int i = 0; i < 16; ++i) {
        const float f = src[src_off + i];
        const uint16_t hb = F32ToF16RnBits(f);
        const float hf = Exl3F16BitsToF32(hb);
        dst[dst_off + i] = hb;
        dst[dst_off + 16 + i] = F32ToF16RnBits((f - hf) * kPeftWmmaResScale);
      }
    }
  }
  return true;
}

inline size_t AlignUpArena(size_t n) {
  constexpr size_t kMask = kPeftLoraArenaAlign - 1;
  if (n > std::numeric_limits<size_t>::max() - kMask) {
    Fatal(FatalKind::kDevice, 1, "peft lora: GPU arena size overflow");
  }
  return (n + kMask) & ~kMask;
}

inline size_t CheckedAddSize(size_t a, size_t b) {
  if (a > std::numeric_limits<size_t>::max() - b) {
    Fatal(FatalKind::kDevice, 1, "peft lora: GPU arena offset overflow");
  }
  return a + b;
}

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
        a_hilo_(std::exchange(o.a_hilo_, nullptr)),
        b_bf16_t_(std::exchange(o.b_bf16_t_, nullptr)),
        b_f32_t_(std::exchange(o.b_f32_t_, nullptr)),
        dev_(std::exchange(o.dev_, {})),
        ops_(o.ops_) {}

  PeftLoraModuleStorage& operator=(PeftLoraModuleStorage&& o) noexcept {
    if (this != &o) {
      Free();
      a_f32_ = std::exchange(o.a_f32_, nullptr);
      a_bf16_ = std::exchange(o.a_bf16_, nullptr);
      a_hilo_ = std::exchange(o.a_hilo_, nullptr);
      b_bf16_t_ = std::exchange(o.b_bf16_t_, nullptr);
      b_f32_t_ = std::exchange(o.b_f32_t_, nullptr);
      dev_ = std::exchange(o.dev_, {});
      ops_ = o.ops_;
    }
    return *this;
  }

  ~PeftLoraModuleStorage() { Free(); }

  bool HasGpuAllocations() const noexcept {
    return a_f32_ != nullptr || a_bf16_ != nullptr || a_hilo_ != nullptr || b_bf16_t_ != nullptr || b_f32_t_ != nullptr;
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
    release(a_hilo_);
    release(b_bf16_t_);
    release(b_f32_t_);
    dev_ = {};
  }

  void Upload(const PeftLoraModule& mod, const float* a_f32_override = nullptr,
              PeftLoraHipAllocOps ops = PeftLoraHipAllocOps::Default(), bool allow_hilo_pack = true) {
    Free();
    if (!mod.Active()) return;
    ops_ = ops;
    const size_t na = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.in_dim);
    const size_t nb = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.out_dim);
    bool a_bf16_wmma_safe = false;
    try {
      bool ok = true;
      const float* const f32_src = (a_f32_override != nullptr) ? a_f32_override : (mod.a_is_bf16 ? nullptr : mod.a_f32.data());
      std::vector<uint16_t> hilo;
      if (allow_hilo_pack && f32_src != nullptr &&
          peft_lora_device_detail::PackAF32ToHiLo(f32_src, mod.rank, mod.in_dim, hilo)) {
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_hilo_, hilo.data(), hilo.size());
      } else if (f32_src != nullptr) {
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_f32_, f32_src, na);
      } else {
        a_bf16_wmma_safe = peft_lora_device_detail::Bf16FitsF16Wmma(mod.a_bf16.data(), na);
        ok = peft_lora_device_detail::AllocAndCopy(ops_, a_bf16_, mod.a_bf16.data(), na);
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
    dev_.a_hilo = a_hilo_;
    dev_.b_bf16_t = b_bf16_t_;
    dev_.b_f32_t = b_f32_t_;
    dev_.in_dim = mod.in_dim;
    dev_.out_dim = mod.out_dim;
    dev_.rank = mod.rank;
    dev_.scale = mod.scale;
    dev_.a_bf16_wmma_safe = a_bf16_wmma_safe;
  }

 private:
  float* a_f32_ = nullptr;
  uint16_t* a_bf16_ = nullptr;
  uint16_t* a_hilo_ = nullptr;
  uint16_t* b_bf16_t_ = nullptr;
  float* b_f32_t_ = nullptr;
  PeftLoraDev dev_{};
  PeftLoraHipAllocOps ops_ = PeftLoraHipAllocOps::Default();
};

// Owning RAII GPU storage for a full PEFT LoRA adapter (all 13 trunk targets per layer + lm_head + mid scratch).
// Packs all active device buffers (A, B_T, mid_) into one 64-byte-aligned contiguous hipMalloc arena to eliminate
// ROCm per-allocation slab overhead while keeping full F32 B_T precision. Zero-masked modules allocate 0 bytes.
class PeftLoraGpuStorage {
 public:
  PeftLoraGpuStorage() = default;
  PeftLoraGpuStorage(const PeftLoraGpuStorage&) = delete;
  PeftLoraGpuStorage& operator=(const PeftLoraGpuStorage&) = delete;
  ~PeftLoraGpuStorage() { Free(); }

  bool HasGpuAllocations() const noexcept { return arena_ != nullptr; }
  size_t ArenaBytes() const noexcept { return arena_bytes_; }

  void Free() noexcept {
    if (void* p = std::exchange(arena_, nullptr)) {
      HIP_OK_CLEANUP(ops_.free_fn(p));
    }
    arena_bytes_ = 0;
    mid_ = nullptr;
    trunk_.clear();
    lm_head_ = {};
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

  // Uploads all active modules from host and reserves mid scratch [max_mid_rows, host.cfg.r] in one contiguous arena.
  // rotated_trunk_a (optional) has host.trunk.size() entries; non-empty entries override A with FP32 EXL3-rotated A.
  void Load(const PeftLoraHost& host, int max_mid_rows,
            const std::vector<std::vector<float>>* rotated_trunk_a = nullptr,
            const std::vector<float>* rotated_lm_head_a = nullptr,
            PeftLoraHipAllocOps ops = PeftLoraHipAllocOps::Default(),
            bool allow_hilo_pack = true) {
    Free();
    if (!host.Valid()) return;
    if (rotated_trunk_a != nullptr && rotated_trunk_a->size() != host.trunk.size()) {
      Fatal(FatalKind::kDevice, 1, "peft lora: rotated_trunk_a size mismatch with host.trunk");
    }
    if (host.active_modules > 0 && max_mid_rows <= 0) {
      Fatal(FatalKind::kDevice, 1, "peft lora: max_mid_rows must be positive when adapter has active modules");
    }

    struct ModPlan {
      int trunk_idx = -1;  // -1 => lm_head
      size_t a_off = 0;
      size_t a_bytes = 0;
      const void* a_src = nullptr;
      std::vector<uint16_t> a_hilo_buf;
      int a_mode = 0;  // 0=f32, 1=bf16, 2=hilo_fp16
      bool a_bf16_wmma_safe = false;
      size_t b_off = 0;
      size_t b_bytes = 0;
      const void* b_src = nullptr;
      bool b_is_bf16 = false;
      int in_dim = 0;
      int out_dim = 0;
      int rank = 0;
      float scale = 0.f;
    };

    std::vector<ModPlan> plans;
    plans.reserve(static_cast<size_t>(host.active_modules));
    size_t total_bytes = 0;

    auto plan_module = [&](int trunk_idx, const PeftLoraModule& mod, const float* a_ov) {
      ModPlan mp;
      mp.trunk_idx = trunk_idx;
      mp.in_dim = mod.in_dim;
      mp.out_dim = mod.out_dim;
      mp.rank = mod.rank;
      mp.scale = mod.scale;
      const size_t na = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.in_dim);
      const size_t nb = static_cast<size_t>(mod.rank) * static_cast<size_t>(mod.out_dim);
      const float* const f32_src = (a_ov != nullptr) ? a_ov : (mod.a_is_bf16 ? nullptr : mod.a_f32.data());
      if (allow_hilo_pack && f32_src != nullptr &&
          peft_lora_device_detail::PackAF32ToHiLo(f32_src, mod.rank, mod.in_dim, mp.a_hilo_buf)) {
        mp.a_mode = 2;
        mp.a_bytes = mp.a_hilo_buf.size() * sizeof(uint16_t);
      } else if (f32_src != nullptr) {
        mp.a_mode = 0;
        mp.a_src = f32_src;
        mp.a_bytes = na * sizeof(float);
      } else {
        mp.a_mode = 1;
        mp.a_src = mod.a_bf16.data();
        mp.a_bytes = na * sizeof(uint16_t);
        mp.a_bf16_wmma_safe = peft_lora_device_detail::Bf16FitsF16Wmma(mod.a_bf16.data(), na);
      }
      if (mod.b_is_bf16) {
        mp.b_is_bf16 = true;
        mp.b_src = mod.b_bf16_t.data();
        mp.b_bytes = nb * sizeof(uint16_t);
      } else {
        mp.b_is_bf16 = false;
        mp.b_src = mod.b_f32_t.data();
        mp.b_bytes = nb * sizeof(float);
      }
      mp.a_off = peft_lora_device_detail::AlignUpArena(total_bytes);
      total_bytes = peft_lora_device_detail::CheckedAddSize(mp.a_off, mp.a_bytes);
      mp.b_off = peft_lora_device_detail::AlignUpArena(total_bytes);
      total_bytes = peft_lora_device_detail::CheckedAddSize(mp.b_off, mp.b_bytes);
      plans.push_back(std::move(mp));
    };

    for (size_t i = 0; i < host.trunk.size(); ++i) {
      if (!host.trunk[i].Active()) continue;
      const size_t na = static_cast<size_t>(host.trunk[i].rank) * static_cast<size_t>(host.trunk[i].in_dim);
      const float* a_ov = nullptr;
      if (rotated_trunk_a != nullptr && !(*rotated_trunk_a)[i].empty()) {
        if ((*rotated_trunk_a)[i].size() != na) {
          Fatal(FatalKind::kDevice, 1, "peft lora: rotated trunk A override length mismatch");
        }
        a_ov = (*rotated_trunk_a)[i].data();
      }
      plan_module(static_cast<int>(i), host.trunk[i], a_ov);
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
      plan_module(-1, host.lm_head, lm_ov);
    }

    const size_t weights_bytes = total_bytes;
    size_t mid_off = 0;
    if (host.active_modules > 0) {
      mid_off = peft_lora_device_detail::AlignUpArena(total_bytes);
      const size_t mid_elems = static_cast<size_t>(max_mid_rows) * static_cast<size_t>(host.cfg.r);
      const size_t mid_bytes = mid_elems * sizeof(float);
      total_bytes = peft_lora_device_detail::CheckedAddSize(mid_off, mid_bytes);
    }

    ops_ = ops;
    try {
      trunk_.assign(host.trunk.size(), PeftLoraDev{});
      lm_head_ = {};
      if (total_bytes > 0) {
        std::vector<uint8_t> stage(weights_bytes, 0u);
        for (const auto& mp : plans) {
          const void* const a_src = (mp.a_mode == 2) ? static_cast<const void*>(mp.a_hilo_buf.data()) : mp.a_src;
          std::memcpy(stage.data() + mp.a_off, a_src, mp.a_bytes);
          std::memcpy(stage.data() + mp.b_off, mp.b_src, mp.b_bytes);
        }
        void* raw = nullptr;
        const hipError_t e_alloc = ops_.alloc(&raw, total_bytes);
        if (e_alloc != hipSuccess) {
          HIP_OK(e_alloc);
          Free();
          return;
        }
        arena_ = raw;
        arena_bytes_ = total_bytes;
        if (weights_bytes > 0) {
          const hipError_t e_copy = ops_.copy_h2d(arena_, stage.data(), weights_bytes);
          if (e_copy != hipSuccess) {
            HIP_OK(e_copy);
            Free();
            return;
          }
        }
        uint8_t* const base = static_cast<uint8_t*>(arena_);
        for (const auto& mp : plans) {
          PeftLoraDev dev{};
          if (mp.a_mode == 2) dev.a_hilo = reinterpret_cast<const uint16_t*>(base + mp.a_off);
          else if (mp.a_mode == 0) dev.a_f32 = reinterpret_cast<const float*>(base + mp.a_off);
          else {
            dev.a_bf16 = reinterpret_cast<const uint16_t*>(base + mp.a_off);
            dev.a_bf16_wmma_safe = mp.a_bf16_wmma_safe;
          }
          if (mp.b_is_bf16) dev.b_bf16_t = reinterpret_cast<const uint16_t*>(base + mp.b_off);
          else dev.b_f32_t = reinterpret_cast<const float*>(base + mp.b_off);
          dev.in_dim = mp.in_dim;
          dev.out_dim = mp.out_dim;
          dev.rank = mp.rank;
          dev.scale = mp.scale;
          if (mp.trunk_idx < 0) lm_head_ = dev;
          else trunk_[static_cast<size_t>(mp.trunk_idx)] = dev;
        }
        if (host.active_modules > 0) {
          mid_ = reinterpret_cast<float*>(base + mid_off);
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
      return (layer == -1 && lm_head_.Valid()) ? &lm_head_ : nullptr;
    }
    const int ti = static_cast<int>(target);
    if (layer < 0 || layer >= num_layers_ || ti < 0 || ti >= kPeftLoraTrunkTargetCount) return nullptr;
    const size_t idx = static_cast<size_t>(layer) * kPeftLoraTrunkTargetCount + static_cast<size_t>(ti);
    return (idx < trunk_.size() && trunk_[idx].Valid()) ? &trunk_[idx] : nullptr;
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
  void* arena_ = nullptr;
  size_t arena_bytes_ = 0;
  std::vector<PeftLoraDev> trunk_;
  PeftLoraDev lm_head_{};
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

// A weight mode: 0 = FP32 [rank, in_dim], 1 = BF16 [rank, in_dim], 2 = pre-packed FP16 hi/lo [rank, in_dim/16, 2, 16].
template <int kAMode>
__device__ __forceinline__ float LoadAElem(const void* a, int k, int d, int in_dim) {
  if constexpr (kAMode == 2) {
    const size_t blk = static_cast<size_t>(k) * static_cast<size_t>(in_dim >> 4) + static_cast<size_t>(d >> 4);
    const size_t off = blk * 32u + static_cast<size_t>(d & 15);
    const __half* const ah = static_cast<const __half*>(a);
    return __fmaf_rn(__half2float(ah[off + 16u]), peft_lora_device_detail::kPeftWmmaInvResScale,
                     __half2float(ah[off]));
  }
  return LoadWeightElem<kAMode == 1>(a, static_cast<size_t>(k) * static_cast<size_t>(in_dim) + static_cast<size_t>(d));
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
template <bool kHalfX, int kAMode, bool kPacked>
__global__ void __launch_bounds__(256) PeftLoraProjAKernel(
    const void* __restrict__ x, int x_ld, const void* __restrict__ a, float* __restrict__ mid,
    float scale, int R, int in_dim, int rank, int packed_rows, int packed_row_off) {
  const int k = static_cast<int>(blockIdx.x);
  const int t0 = static_cast<int>(blockIdx.y) * 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int rows = (R - t0 < 4) ? (R - t0) : 4;
  if (rows <= 0 || k >= rank) return;

  float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
  for (int d = tid; d < in_dim; d += 256) {
    const float av = peft_lora_kernel_detail::LoadAElem<kAMode>(a, k, d, in_dim);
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

// Step 1 (prefill wave32 WMMA, zero LDS, zero barriers): mid[t, k] = scale * dot(x[t], A[k]) for FP16 x.
// kAMode == 2 reads pre-packed [rank, in_dim/16, 2, 16] FP16 hi/lo fragments directly with alternating 2-slot
// prefetch and 8-block FP32 chunked accumulation (eliminating both on-the-fly split conversions and WMMA RTZ drift).
// Launch: grid((rank + 31) / 32, (R + 31) / 32), block(128).
template <int kAMode, bool kPacked>
__global__ void __launch_bounds__(128) PeftLoraProjAWmmaKernel(
    const void* __restrict__ x, int x_ld, const void* __restrict__ a, float* __restrict__ mid,
    float scale, int R, int in_dim, int rank, int packed_rows, int packed_row_off) {
  static_assert(kAMode == 1 || kAMode == 2, "kAMode == 0 must stay on PeftLoraProjATiledKernel");
  using U4 = uint32_t __attribute__((ext_vector_type(4)));
  using H16 = _Float16 __attribute__((ext_vector_type(16)));
  using F8 = float __attribute__((ext_vector_type(8)));
  constexpr float kResScale = peft_lora_device_detail::kPeftWmmaResScale;
  constexpr float kInvResScale = peft_lora_device_detail::kPeftWmmaInvResScale;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int wr = wave >> 1;
  const int wc = wave & 1;
  const int t0 = static_cast<int>(blockIdx.y) * 32 + wr * 16;
  const int n0 = static_cast<int>(blockIdx.x) * 32 + wc * 16;
  if (t0 >= R || n0 >= rank) return;
  // Block-uniform check: when all 4 waves are active, wave-barrier every 8 K-blocks keeps the 2x2 wave
  // pairs lockstep inside L0 vector cache so x and A are each fetched once per block with zero cache flush.
  const bool block_full =
      (static_cast<int>(blockIdx.y) * 32 + 16 < R) && (static_cast<int>(blockIdx.x) * 32 + 16 < rank);

  const int l16 = lane & 15;
  const int row_m = t0 + l16;
  const int col_n = n0 + l16;
  const int k_blocks = in_dim >> 4;

  const uint32_t xbytes = kPacked ? static_cast<uint32_t>(static_cast<size_t>(packed_rows) * in_dim * 2u)
                                  : static_cast<uint32_t>(static_cast<size_t>(R) * x_ld * 2u);
  const uint32_t abytes = (kAMode == 1) ? static_cast<uint32_t>(static_cast<size_t>(rank) * in_dim * 2u)
                                        : static_cast<uint32_t>(static_cast<size_t>(rank) * in_dim * 4u);
  const auto xrs = StreamRsrc(reinterpret_cast<const uint32_t*>(x), xbytes);
  const auto ars = StreamRsrc(reinterpret_cast<const uint32_t*>(a), abytes);

  const uint32_t xo =
      (row_m < R)
          ? (kPacked ? static_cast<uint32_t>(packed_row_off + row_m) * 32u
                     : static_cast<uint32_t>(static_cast<size_t>(row_m) * static_cast<size_t>(x_ld) * 2u))
          : xbytes;
  const uint32_t xstep = kPacked ? static_cast<uint32_t>(packed_rows) * 32u : 32u;
  const uint32_t ao =
      (col_n < rank) ? ((kAMode == 1) ? static_cast<uint32_t>(static_cast<size_t>(col_n) * in_dim * 2u)
                                      : static_cast<uint32_t>(static_cast<size_t>(col_n) * in_dim * 4u))
                     : abytes;
  const uint32_t astep = (kAMode == 1) ? 32u : 64u;

  F8 acc_hi = {}, acc_lo = {}, hi_c = {};
  if constexpr (kAMode == 2) {
    U4 x0_0, x0_1, x1_0, x1_1;
    U4 a0_0, a0_1, a0_2, a0_3, a1_0, a1_1, a1_2, a1_3;
    auto fetch0 = [&](int kb_i) {
      const uint32_t x_off = static_cast<uint32_t>(kb_i) * xstep;
      const uint32_t a_off = static_cast<uint32_t>(kb_i) * 64u;
      x0_0 = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off, 0);
      x0_1 = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off + 16u, 0);
      a0_0 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off, 0);
      a0_1 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 16u, 0);
      a0_2 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 32u, 0);
      a0_3 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 48u, 0);
    };
    auto fetch1 = [&](int kb_i) {
      const uint32_t x_off = static_cast<uint32_t>(kb_i) * xstep;
      const uint32_t a_off = static_cast<uint32_t>(kb_i) * 64u;
      x1_0 = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off, 0);
      x1_1 = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off + 16u, 0);
      a1_0 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off, 0);
      a1_1 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 16u, 0);
      a1_2 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 32u, 0);
      a1_3 = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, a_off + 48u, 0);
    };
    auto mma = [&](U4 xa, U4 xb, U4 b0, U4 b1, U4 b2, U4 b3) {
      H16 af, b_hi, b_lo;
      U4* ap = reinterpret_cast<U4*>(&af);
      U4* bhp = reinterpret_cast<U4*>(&b_hi);
      U4* blp = reinterpret_cast<U4*>(&b_lo);
      ap[0] = xa; ap[1] = xb;
      bhp[0] = b0; bhp[1] = b1;
      blp[0] = b2; blp[1] = b3;
      hi_c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b_hi, hi_c);
      acc_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b_lo, acc_lo);
    };
    fetch0(0);
    int kb = 0;
    for (; kb + 8 <= k_blocks; kb += 8) {
#pragma unroll 1
      for (int u = 0; u < 4; ++u) {
        fetch1(kb + 2 * u + 1);
        __builtin_amdgcn_sched_barrier(0);
        mma(x0_0, x0_1, a0_0, a0_1, a0_2, a0_3);
        __builtin_amdgcn_sched_barrier(0);
        const int nxt = kb + 2 * u + 2;
        if (nxt < k_blocks) fetch0(nxt);
        __builtin_amdgcn_sched_barrier(0);
        mma(x1_0, x1_1, a1_0, a1_1, a1_2, a1_3);
        __builtin_amdgcn_sched_barrier(0);
      }
      acc_hi += hi_c;
      hi_c = {};
      if (block_full) __builtin_amdgcn_s_barrier();
    }
    for (; kb < k_blocks; ++kb) {
      const bool has_next = (kb + 1 < k_blocks);
      if (has_next) fetch1(kb + 1);
      __builtin_amdgcn_sched_barrier(0);
      mma(x0_0, x0_1, a0_0, a0_1, a0_2, a0_3);
      __builtin_amdgcn_sched_barrier(0);
      if (has_next) {
        x0_0 = x1_0; x0_1 = x1_1;
        a0_0 = a1_0; a0_1 = a1_1; a0_2 = a1_2; a0_3 = a1_3;
      }
    }
    acc_hi += hi_c;
  } else {
    auto load_a = [&](uint32_t soff, U4 dst[2]) {
      dst[0] = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, soff, 0);
      dst[1] = __builtin_amdgcn_raw_buffer_load_b128(ars, ao, soff + 16u, 0);
    };
    auto convert_a = [&](const U4 src[2], H16& b_hi, H16& b_lo) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t words[4] = {src[q][0], src[q][1], src[q][2], src[q][3]};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float f0 = Bf16(static_cast<uint16_t>(words[w] & 0xFFFFu));
          const float f1 = Bf16(static_cast<uint16_t>(words[w] >> 16));
          const _Float16 h0 = static_cast<_Float16>(f0), h1 = static_cast<_Float16>(f1);
          b_hi[q * 8 + w * 2 + 0] = h0;
          b_lo[q * 8 + w * 2 + 0] = static_cast<_Float16>((f0 - static_cast<float>(h0)) * kResScale);
          b_hi[q * 8 + w * 2 + 1] = h1;
          b_lo[q * 8 + w * 2 + 1] = static_cast<_Float16>((f1 - static_cast<float>(h1)) * kResScale);
        }
      }
    };
    U4 x_cur[2], a_cur[2];
    x_cur[0] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, 0u, 0);
    x_cur[1] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, 16u, 0);
    load_a(0u, a_cur);
    for (int kb = 0; kb < k_blocks; ++kb) {
      H16 b_hi, b_lo, af;
      convert_a(a_cur, b_hi, b_lo);
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = x_cur[0]; ap[1] = x_cur[1];
      if (kb + 1 < k_blocks) {
        const uint32_t x_off = static_cast<uint32_t>(kb + 1) * xstep;
        x_cur[0] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off, 0);
        x_cur[1] = __builtin_amdgcn_raw_buffer_load_b128(xrs, xo, x_off + 16u, 0);
        load_a(static_cast<uint32_t>(kb + 1) * astep, a_cur);
      }
      __builtin_amdgcn_sched_barrier(0);
      hi_c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b_hi, hi_c);
      acc_lo = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, b_lo, acc_lo);
      __builtin_amdgcn_sched_barrier(0);
      if (((kb + 1) & 7) == 0) {
        acc_hi += hi_c;
        hi_c = {};
      }
    }
    acc_hi += hi_c;
  }

  if (col_n < rank) {
    const int par = lane >> 4;
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int row = t0 + 2 * z + par;
      if (row < R) {
        const float val = __fmaf_rn(acc_lo[z], kInvResScale, acc_hi[z]) * scale;
        mid[static_cast<size_t>(row) * static_cast<size_t>(rank) + static_cast<size_t>(col_n)] = val;
      }
    }
  }
}

// Step 1 (prefill tiled 32x32x32, 2 waves/block): fallback for FP32 x or unaligned FP16 x.
// Launch: grid((rank + 31) / 32, (R + 31) / 32), block(64).
template <bool kHalfX, int kAMode, bool kPacked>
__global__ void __launch_bounds__(64) PeftLoraProjATiledKernel(
    const void* __restrict__ x, int x_ld, const void* __restrict__ a, float* __restrict__ mid,
    float scale, int R, int in_dim, int rank, int packed_rows, int packed_row_off) {
  __shared__ __attribute__((aligned(16))) float sX[32][36];
  __shared__ __attribute__((aligned(16))) float sW[32][36];
  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  const int t0 = static_cast<int>(blockIdx.y) * 32;
  const int tx = tid & 7;
  const int ty = tid >> 3;
  float acc[4][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

  const bool x_vec_row = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && (kHalfX ? ((x_ld & 7) == 0) : ((x_ld & 3) == 0));
  const bool a_vec_ok = (kAMode != 2) && ((in_dim & 3) == 0) && ((reinterpret_cast<uintptr_t>(a) & (kAMode == 1 ? 7u : 15u)) == 0u);

  for (int k0 = 0; k0 < in_dim; k0 += 32) {
    if constexpr (!kHalfX) {
      if (x_vec_row && k0 + 32 <= in_dim) {
        const int r_lo = tid >> 3, k_base = (tid & 7) * 4;
        const float* const xf = static_cast<const float*>(x);
#pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
          const int r = r_lo + rb * 8, t = t0 + r;
          if (t < R) {
            const float4 raw = *reinterpret_cast<const float4*>(
                xf + static_cast<size_t>(t) * static_cast<size_t>(x_ld) + static_cast<size_t>(k0 + k_base));
            sX[k_base + 0][r] = raw.x; sX[k_base + 1][r] = raw.y;
            sX[k_base + 2][r] = raw.z; sX[k_base + 3][r] = raw.w;
          } else {
            sX[k_base + 0][r] = sX[k_base + 1][r] = sX[k_base + 2][r] = sX[k_base + 3][r] = 0.f;
          }
        }
      } else {
        for (int idx = tid; idx < 32 * 32; idx += 64) {
          const int r = idx >> 5, kk = idx & 31, t = t0 + r, d = k0 + kk;
          sX[kk][r] = (t < R && d < in_dim)
                          ? peft_lora_kernel_detail::LoadActElem<false, false>(x, t, d, x_ld, packed_rows, packed_row_off)
                          : 0.f;
        }
      }
    } else {
      for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int r = idx >> 5, kk = idx & 31, t = t0 + r, d = k0 + kk;
        sX[kk][r] = (t < R && d < in_dim)
                        ? peft_lora_kernel_detail::LoadActElem<true, kPacked>(x, t, d, x_ld, packed_rows, packed_row_off)
                        : 0.f;
      }
    }

    if (a_vec_ok && k0 + 32 <= in_dim) {
      const int r_lo = tid >> 3, k_base = (tid & 7) * 4;
#pragma unroll
      for (int rb = 0; rb < 4; ++rb) {
        const int rn = r_lo + rb * 8, n = n0 + rn;
        if (n < rank) {
          const size_t off = static_cast<size_t>(n) * static_cast<size_t>(in_dim) + static_cast<size_t>(k0 + k_base);
          if constexpr (kAMode == 1) {
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(a) + off);
            sW[k_base + 0][rn] = Bf16(static_cast<uint16_t>(raw.x & 0xFFFFu));
            sW[k_base + 1][rn] = Bf16(static_cast<uint16_t>(raw.x >> 16));
            sW[k_base + 2][rn] = Bf16(static_cast<uint16_t>(raw.y & 0xFFFFu));
            sW[k_base + 3][rn] = Bf16(static_cast<uint16_t>(raw.y >> 16));
          } else {
            const float4 raw = *reinterpret_cast<const float4*>(static_cast<const float*>(a) + off);
            sW[k_base + 0][rn] = raw.x; sW[k_base + 1][rn] = raw.y;
            sW[k_base + 2][rn] = raw.z; sW[k_base + 3][rn] = raw.w;
          }
        } else {
          sW[k_base + 0][rn] = sW[k_base + 1][rn] = sW[k_base + 2][rn] = sW[k_base + 3][rn] = 0.f;
        }
      }
    } else {
      for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int rn = idx >> 5, kk = idx & 31, n = n0 + rn, d = k0 + kk;
        sW[kk][rn] = (n < rank && d < in_dim) ? peft_lora_kernel_detail::LoadAElem<kAMode>(a, n, d, in_dim) : 0.f;
      }
    }

    __syncthreads();
    const int k_end = (in_dim - k0 < 32) ? (in_dim - k0) : 32;
#pragma unroll 4
    for (int kk = 0; kk < k_end; ++kk) {
      const float4 xv = *reinterpret_cast<const float4*>(&sX[kk][ty * 4]);
      const float4 wv = *reinterpret_cast<const float4*>(&sW[kk][tx * 4]);
      acc[0][0] = __fmaf_rn(xv.x, wv.x, acc[0][0]); acc[0][1] = __fmaf_rn(xv.x, wv.y, acc[0][1]);
      acc[0][2] = __fmaf_rn(xv.x, wv.z, acc[0][2]); acc[0][3] = __fmaf_rn(xv.x, wv.w, acc[0][3]);
      acc[1][0] = __fmaf_rn(xv.y, wv.x, acc[1][0]); acc[1][1] = __fmaf_rn(xv.y, wv.y, acc[1][1]);
      acc[1][2] = __fmaf_rn(xv.y, wv.z, acc[1][2]); acc[1][3] = __fmaf_rn(xv.y, wv.w, acc[1][3]);
      acc[2][0] = __fmaf_rn(xv.z, wv.x, acc[2][0]); acc[2][1] = __fmaf_rn(xv.z, wv.y, acc[2][1]);
      acc[2][2] = __fmaf_rn(xv.z, wv.z, acc[2][2]); acc[2][3] = __fmaf_rn(xv.z, wv.w, acc[2][3]);
      acc[3][0] = __fmaf_rn(xv.w, wv.x, acc[3][0]); acc[3][1] = __fmaf_rn(xv.w, wv.y, acc[3][1]);
      acc[3][2] = __fmaf_rn(xv.w, wv.z, acc[3][2]); acc[3][3] = __fmaf_rn(xv.w, wv.w, acc[3][3]);
    }
    __syncthreads();
  }

  const int o0 = n0 + tx * 4;
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int t = t0 + ty * 4 + m;
    if (t >= R) continue;
    float* mr = mid + static_cast<size_t>(t) * static_cast<size_t>(rank);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (o0 + c < rank) mr[o0 + c] = acc[m][c] * scale;
    }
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
  const int a_mode = lora.a_hilo ? 2 : (lora.a_bf16 ? 1 : 0);
  const void* a_ptr = lora.a_hilo ? static_cast<const void*>(lora.a_hilo)
                                  : (lora.a_bf16 ? static_cast<const void*>(lora.a_bf16)
                                                 : static_cast<const void*>(lora.a_f32));
  auto go = [&](auto mode_tag) {
    constexpr int kM = decltype(mode_tag)::value;
    if (use_tiled) {
      const dim3 grid(static_cast<unsigned>((lora.rank + 31) / 32), static_cast<unsigned>((R + 31) / 32));
      if constexpr (kHalfX && (kM == 2 || kM == 1)) {
        const bool a_wmma_safe = (kM == 2) || lora.a_bf16_wmma_safe;
        const size_t x_bytes =
            kPacked ? (static_cast<size_t>(packed_rows) * static_cast<size_t>(lora.in_dim) * sizeof(__half))
                    : (static_cast<size_t>(R) * static_cast<size_t>(x_ld) * sizeof(__half));
        const size_t a_bytes = static_cast<size_t>(lora.rank) * static_cast<size_t>(lora.in_dim) *
                               ((kM == 1) ? sizeof(uint16_t) : sizeof(float));
        const bool wmma_ok = a_wmma_safe && ((lora.in_dim & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) && (kPacked || ((x_ld & 7) == 0)) &&
                             (x_bytes < (1ull << 30)) && (a_bytes < (1ull << 30));
        if (wmma_ok) {
          PeftLoraProjAWmmaKernel<kM, kPacked><<<grid, 128, 0, stream>>>(
              x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
          return;
        }
      }
      PeftLoraProjATiledKernel<kHalfX, kM, kPacked><<<grid, 64, 0, stream>>>(
          x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
      return;
    }
    const dim3 grid(static_cast<unsigned>(lora.rank), static_cast<unsigned>((R + 3) / 4));
    PeftLoraProjAKernel<kHalfX, kM, kPacked><<<grid, 256, 0, stream>>>(
        x, x_ld, a_ptr, mid, lora.scale, R, lora.in_dim, lora.rank, packed_rows, packed_row_off);
  };
  if (a_mode == 2) go(std::integral_constant<int, 2>{});
  else if (a_mode == 1) go(std::integral_constant<int, 1>{});
  else go(std::integral_constant<int, 0>{});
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
