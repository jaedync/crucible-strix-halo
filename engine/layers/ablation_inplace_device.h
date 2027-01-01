// Standalone gfx1151 in-place Rank-1 / Rank-2 and per-token detector-gated sublayer
// output abliteration kernels for GLM-5.3-Flash (libcrucible_glm5next.so) and
// Inkling-2-Mini (libcrucible_inkling2.so).
// Matches crucible::AblateInplaceRef and crucible::AblateGatedInplaceRef bit for bit (0-ULP)
// with zero register spills and zero overhead when disabled (ab == nullptr / weight == 0).
#pragma once

#include "ablation_core.h"
#include "../gfx1151/common.h"
#include "../switches.h"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace crucible {

struct GatedSiteDevice {
  const float* r = nullptr;   // [hidden] unit refusal direction
  const float* d = nullptr;   // [hidden] optional detector (nullptr => ungated)
  float weight = 0.0f;
  float offset = 0.0f;
  float threshold = 0.0f;
  bool clamp_positive = true;

  bool Active() const noexcept { return r != nullptr && weight != 0.0f; }
};

#if defined(MODULAR_ABLATION_INPLACE_DECL_ONLY)
void LaunchAblateInplace(int R, float* y, int hidden, const float* ab, int rank, uint64_t stock_mask,
                         hipStream_t stream = nullptr);
void LaunchAblateGatedInplace(int R, float* y, int hidden, const GatedSiteDevice& site, uint64_t stock_mask,
                              hipStream_t stream = nullptr);
void LaunchAblateGatedResidualTap(int R, float* y, const float* residual, float* tap, int num_taps, bool bf16_act,
                                  int hidden, const GatedSiteDevice& site, uint64_t stock_mask,
                                  hipStream_t stream = nullptr);
#else

namespace ablation_inplace_detail {

__device__ __forceinline__ float BlockDotDyn(const float* __restrict__ y, const float* __restrict__ a, int hidden,
                                             float* part) {
  const int t = threadIdx.x;
  float acc = 0.f;
  for (int d = t; d < hidden; d += kAblateThreads) {
    acc = __fmaf_rn(y[d], a[d], acc);
  }
  part[t] = acc;
  __syncthreads();
  for (int s = kAblateThreads / 2; s > 0; s >>= 1) {
    if (t < s) part[t] = __fadd_rn(part[t], part[t + s]);
    __syncthreads();
  }
  const float c = part[0];
  __syncthreads();  // part is reused by the second dot in Rank-2 and gated detector+projection
  return c;
}

// IEEE-754 RNE float32 -> BF16 rounding matching Inkling2 DevRoundBf16 bit for bit.
__device__ __forceinline__ float RoundBf16(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0) {
    return __uint_as_float((u | 0x00400000u) & 0xFFFF0000u);
  }
  const uint32_t lsb = (u >> 16) & 1u;
  return __uint_as_float((u + 0x7FFFu + lsb) & 0xFFFF0000u);
}

}  // namespace ablation_inplace_detail

// One block per row r in [0, R). Stock rows (bit r of stock_mask == 1 for r < 64) exit immediately (0-ULP untouched).
// ab layout: [a0 (hidden), b0 (hidden)].
__global__ void __launch_bounds__(kAblateThreads) AblateInplaceRank1Kernel(float* __restrict__ y, int hidden,
                                                                           const float* __restrict__ ab,
                                                                           uint64_t stock_mask) {
  const int r = blockIdx.x;
  if (r < 64 && ((stock_mask >> r) & 1ull)) return;
  float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(hidden);
  const float* a0 = ab;
  const float* b0 = ab + hidden;
  __shared__ float part[kAblateThreads];
  const float c0 = ablation_inplace_detail::BlockDotDyn(yr, a0, hidden, part);
  for (int d = threadIdx.x; d < hidden; d += kAblateThreads) {
    yr[d] = __fmaf_rn(-c0, b0[d], yr[d]);
  }
}

// One block per row r in [0, R). Computes both c0 = dot(y, a0) and c1 = dot(y, a1) on original y, then applies:
//   y[d] = fma(-c1, b1[d], fma(-c0, b0[d], y[d])).
// ab layout: [a0 (hidden), b0 (hidden), a1 (hidden), b1 (hidden)].
__global__ void __launch_bounds__(kAblateThreads) AblateInplaceRank2Kernel(float* __restrict__ y, int hidden,
                                                                           const float* __restrict__ ab,
                                                                           uint64_t stock_mask) {
  const int r = blockIdx.x;
  if (r < 64 && ((stock_mask >> r) & 1ull)) return;
  float* yr = y + static_cast<size_t>(r) * static_cast<size_t>(hidden);
  const float* a0 = ab;
  const float* b0 = ab + hidden;
  const float* a1 = ab + 2 * hidden;
  const float* b1 = ab + 3 * hidden;
  __shared__ float part[kAblateThreads];
  const float c0 = ablation_inplace_detail::BlockDotDyn(yr, a0, hidden, part);
  const float c1 = ablation_inplace_detail::BlockDotDyn(yr, a1, hidden, part);
  for (int d = threadIdx.x; d < hidden; d += kAblateThreads) {
    const float v = __fmaf_rn(-c0, b0[d], yr[d]);
    yr[d] = __fmaf_rn(-c1, b1[d], v);
  }
}

// One block per row r in [0, R). Per-token detector-gated in-place projection (crucible.ablate.4):
//   if (!stock && weight != 0 && (d_vec == nullptr || dot(y, d_vec) > threshold)):
//     proj = dot(y, r_vec) - offset; if (clamp_positive && proj < 0) proj = 0;
//     scale = weight * proj; if (scale != 0) y[i] = fma(-scale, r_vec[i], y[i]).
// Matches crucible::AblateGatedInplaceRef bit for bit (0-ULP). Zero writes when stock or gate does not fire.
__global__ void __launch_bounds__(kAblateThreads) AblateGatedInplaceKernel(
    float* __restrict__ y, int hidden, const float* __restrict__ r_vec, const float* __restrict__ d_vec,
    float weight, float offset, float threshold, int clamp_positive, uint64_t stock_mask) {
  const int row = blockIdx.x;
  if (weight == 0.0f || (row < 64 && ((stock_mask >> row) & 1ull))) return;
  float* yr = y + static_cast<size_t>(row) * static_cast<size_t>(hidden);
  __shared__ float part[kAblateThreads];
  if (d_vec != nullptr) {
    const float det_dot = ablation_inplace_detail::BlockDotDyn(yr, d_vec, hidden, part);
    if (!(det_dot > threshold)) return;
  }
  float proj = ablation_inplace_detail::BlockDotDyn(yr, r_vec, hidden, part) - offset;
  if (clamp_positive && proj < 0.0f) proj = 0.0f;
  const float scale = weight * proj;
  if (scale == 0.0f) return;
  for (int i = threadIdx.x; i < hidden; i += kAblateThreads) {
    yr[i] = __fmaf_rn(-scale, r_vec[i], yr[i]);
  }
}

// One block per row r in [0, R). Fused post-ShortConv gated ablation + residual add + optional BF16 rounding
// and DFlash/MTP tap write. Stock rows execute the exact stock `residual[i] + y[i]` (+ optional BF16 + tap)
// with zero dot products (0-ULP bit-identical to stock).
__global__ void __launch_bounds__(kAblateThreads) AblateGatedResidualTapKernel(
    float* __restrict__ y, const float* __restrict__ residual, float* __restrict__ tap, int num_taps, int bf16_act,
    int hidden, const float* __restrict__ r_vec, const float* __restrict__ d_vec, float weight, float offset,
    float threshold, int clamp_positive, uint64_t stock_mask) {
  const int row = blockIdx.x;
  float* yr = y + static_cast<size_t>(row) * static_cast<size_t>(hidden);
  const float* resr = residual + static_cast<size_t>(row) * static_cast<size_t>(hidden);
  const bool is_stock = (row < 64 && ((stock_mask >> row) & 1ull));
  float scale = 0.0f;
  if (!is_stock && weight != 0.0f) {
    __shared__ float part[kAblateThreads];
    bool fire = true;
    if (d_vec != nullptr) {
      const float det_dot = ablation_inplace_detail::BlockDotDyn(yr, d_vec, hidden, part);
      fire = (det_dot > threshold);
    }
    if (fire) {
      float proj = ablation_inplace_detail::BlockDotDyn(yr, r_vec, hidden, part) - offset;
      if (clamp_positive && proj < 0.0f) proj = 0.0f;
      scale = weight * proj;
    }
  }
  const size_t tap_base = static_cast<size_t>(row) * static_cast<size_t>(num_taps) * static_cast<size_t>(hidden);
  for (int i = threadIdx.x; i < hidden; i += kAblateThreads) {
    const float yv = (scale != 0.0f) ? __fmaf_rn(-scale, r_vec[i], yr[i]) : yr[i];
    float out_v = resr[i] + yv;
    if (bf16_act) out_v = ablation_inplace_detail::RoundBf16(out_v);
    yr[i] = out_v;
    if (tap) tap[tap_base + static_cast<size_t>(i)] = out_v;
  }
}

#if !defined(MODULAR_ABLATION_INPLACE_DEFINE)
inline
#endif
void LaunchAblateInplace(int R, float* y, int hidden, const float* ab, int rank, uint64_t stock_mask,
                         hipStream_t stream = nullptr) {
  if (R <= 0 || !y || hidden <= 0 || !ab || rank <= 0) return;
  if (rank == 1) {
    hipLaunchKernelGGL(AblateInplaceRank1Kernel, dim3(static_cast<unsigned>(R)), dim3(kAblateThreads), 0, stream,
                       y, hidden, ab, stock_mask);
  } else if (rank == 2) {
    hipLaunchKernelGGL(AblateInplaceRank2Kernel, dim3(static_cast<unsigned>(R)), dim3(kAblateThreads), 0, stream,
                       y, hidden, ab, stock_mask);
  } else {
    throw std::invalid_argument("LaunchAblateInplace: unsupported ablation rank");
  }
  HIP_OK(hipGetLastError());
}

#if !defined(MODULAR_ABLATION_INPLACE_DEFINE)
inline
#endif
void LaunchAblateGatedInplace(int R, float* y, int hidden, const GatedSiteDevice& site, uint64_t stock_mask,
                              hipStream_t stream = nullptr) {
  if (R <= 0 || !y || hidden <= 0 || !site.r) return;
  hipLaunchKernelGGL(AblateGatedInplaceKernel, dim3(static_cast<unsigned>(R)), dim3(kAblateThreads), 0, stream,
                     y, hidden, site.r, site.d, site.weight, site.offset, site.threshold,
                     site.clamp_positive ? 1 : 0, stock_mask);
  HIP_OK(hipGetLastError());
}

#if !defined(MODULAR_ABLATION_INPLACE_DEFINE)
inline
#endif
void LaunchAblateGatedResidualTap(int R, float* y, const float* residual, float* tap, int num_taps, bool bf16_act,
                                  int hidden, const GatedSiteDevice& site, uint64_t stock_mask,
                                  hipStream_t stream = nullptr) {
  if (R <= 0 || !y || !residual || hidden <= 0 || !site.r) return;
  hipLaunchKernelGGL(AblateGatedResidualTapKernel, dim3(static_cast<unsigned>(R)), dim3(kAblateThreads), 0, stream,
                     y, residual, tap, num_taps, bf16_act ? 1 : 0, hidden, site.r, site.d, site.weight, site.offset,
                     site.threshold, site.clamp_positive ? 1 : 0, stock_mask);
  HIP_OK(hipGetLastError());
}
#endif  // MODULAR_ABLATION_INPLACE_DECL_ONLY

// Single-arena GPU residency for family-agnostic Rank-1 / Rank-2 linear and crucible.ablate.4 gated sidecars.
struct FamilyDeviceAblation {
  int num_layers = 0;
  int num_visits = 0;
  int hidden = 0;
  bool request_mode = false;
  bool visit_indexed = false;
  bool has_gated = false;
  bool has_post_conv = false;
  std::string sha256;
  std::string path;
  int max_rank = 0;
  size_t site_count = 0;
  size_t detector_count = 0;
  std::vector<const float*> attn;
  std::vector<int> attn_rank;
  std::vector<const float*> mlp;
  std::vector<int> mlp_rank;
  std::vector<GatedSiteDevice> gated_attn;
  std::vector<GatedSiteDevice> gated_mlp;
  std::vector<GatedSiteDevice> gated_post_attn;
  std::vector<GatedSiteDevice> gated_post_mlp;
  float* arena = nullptr;
  size_t arena_bytes = 0;

  FamilyDeviceAblation() = default;
  ~FamilyDeviceAblation() { Release(); }
  FamilyDeviceAblation(const FamilyDeviceAblation&) = delete;
  FamilyDeviceAblation& operator=(const FamilyDeviceAblation&) = delete;
  FamilyDeviceAblation(FamilyDeviceAblation&& o) noexcept
      : num_layers(o.num_layers),
        num_visits(o.num_visits),
        hidden(o.hidden),
        request_mode(o.request_mode),
        visit_indexed(o.visit_indexed),
        has_gated(o.has_gated),
        has_post_conv(o.has_post_conv),
        sha256(std::move(o.sha256)),
        path(std::move(o.path)),
        max_rank(o.max_rank),
        site_count(o.site_count),
        detector_count(o.detector_count),
        attn(std::move(o.attn)),
        attn_rank(std::move(o.attn_rank)),
        mlp(std::move(o.mlp)),
        mlp_rank(std::move(o.mlp_rank)),
        gated_attn(std::move(o.gated_attn)),
        gated_mlp(std::move(o.gated_mlp)),
        gated_post_attn(std::move(o.gated_post_attn)),
        gated_post_mlp(std::move(o.gated_post_mlp)),
        arena(o.arena),
        arena_bytes(o.arena_bytes) {
    o.arena = nullptr;
    o.arena_bytes = 0;
  }
  FamilyDeviceAblation& operator=(FamilyDeviceAblation&& o) noexcept {
    if (this != &o) {
      Release();
      num_layers = o.num_layers;
      num_visits = o.num_visits;
      hidden = o.hidden;
      request_mode = o.request_mode;
      visit_indexed = o.visit_indexed;
      has_gated = o.has_gated;
      has_post_conv = o.has_post_conv;
      sha256 = std::move(o.sha256);
      path = std::move(o.path);
      max_rank = o.max_rank;
      site_count = o.site_count;
      detector_count = o.detector_count;
      attn = std::move(o.attn);
      attn_rank = std::move(o.attn_rank);
      mlp = std::move(o.mlp);
      mlp_rank = std::move(o.mlp_rank);
      gated_attn = std::move(o.gated_attn);
      gated_mlp = std::move(o.gated_mlp);
      gated_post_attn = std::move(o.gated_post_attn);
      gated_post_mlp = std::move(o.gated_post_mlp);
      arena = o.arena;
      arena_bytes = o.arena_bytes;
      o.arena = nullptr;
      o.arena_bytes = 0;
    }
    return *this;
  }

  void Release() noexcept {
    if (arena) {
      HIP_OK_CLEANUP(hipFree(arena));
      arena = nullptr;
    }
    arena_bytes = 0;
  }

  int NumSlots() const noexcept { return visit_indexed ? num_visits : num_layers; }
  int SiteIndex(int layer, int visit) const noexcept { return visit_indexed ? visit : layer; }
  bool Active() const noexcept { return arena != nullptr && site_count > 0; }

  bool HasAttn(int layer, int visit = -1) const noexcept {
    const int idx = SiteIndex(layer, visit >= 0 ? visit : layer);
    if (idx < 0 || idx >= NumSlots()) return false;
    return (attn[size_t(idx)] != nullptr && attn_rank[size_t(idx)] > 0) || gated_attn[size_t(idx)].Active();
  }
  bool HasMlp(int layer, int visit = -1) const noexcept {
    const int idx = SiteIndex(layer, visit >= 0 ? visit : layer);
    if (idx < 0 || idx >= NumSlots()) return false;
    return (mlp[size_t(idx)] != nullptr && mlp_rank[size_t(idx)] > 0) || gated_mlp[size_t(idx)].Active();
  }
  bool HasPostAttn(int layer, int visit = -1) const noexcept {
    const int idx = SiteIndex(layer, visit >= 0 ? visit : layer);
    if (idx < 0 || idx >= NumSlots()) return false;
    return gated_post_attn[size_t(idx)].Active();
  }
  bool HasPostMlp(int layer, int visit = -1) const noexcept {
    const int idx = SiteIndex(layer, visit >= 0 ? visit : layer);
    if (idx < 0 || idx >= NumSlots()) return false;
    return gated_post_mlp[size_t(idx)].Active();
  }

  static FamilyDeviceAblation Upload(const AblationSet& set, int layers, int hidden_dim, bool req_mode,
                                     const std::string& src_path = {}, int visits = 0) {
    if (layers <= 0 || hidden_dim <= 0) {
      throw std::invalid_argument("FamilyDeviceAblation: invalid geometry");
    }
    if (set.visit_indexed && visits <= 0) {
      throw std::invalid_argument("FamilyDeviceAblation: visit-indexed sidecar requires visits > 0");
    }
    FamilyDeviceAblation out;
    out.num_layers = layers;
    out.num_visits = visits;
    out.hidden = hidden_dim;
    out.request_mode = req_mode;
    out.visit_indexed = set.visit_indexed;
    out.has_gated = !set.gated_sites.empty();
    out.sha256 = set.sha256;
    out.path = src_path;
    out.max_rank = set.MaxRank();
    out.site_count = set.TotalSites();
    const int n_slots = out.NumSlots();
    out.attn.assign(size_t(n_slots), nullptr);
    out.attn_rank.assign(size_t(n_slots), 0);
    out.mlp.assign(size_t(n_slots), nullptr);
    out.mlp_rank.assign(size_t(n_slots), 0);
    out.gated_attn.assign(size_t(n_slots), {});
    out.gated_mlp.assign(size_t(n_slots), {});
    out.gated_post_attn.assign(size_t(n_slots), {});
    out.gated_post_mlp.assign(size_t(n_slots), {});

    std::vector<float> packed_all;
    std::vector<size_t> linear_offsets;
    linear_offsets.reserve(set.sites.size());
    for (const AblationSite& site : set.sites) {
      if (site.kind != AblationKind::kAttn && site.kind != AblationKind::kMlp) {
        throw std::invalid_argument("FamilyDeviceAblation: only abl_attn and abl_mlp linear sites are supported");
      }
      if (site.layer < 0 || site.layer >= n_slots) {
        throw std::invalid_argument("FamilyDeviceAblation: layer out of range");
      }
      linear_offsets.push_back(packed_all.size());
      const std::vector<float> packed = PackAblationPair(site.a, site.b, site.rank, hidden_dim, hidden_dim);
      packed_all.insert(packed_all.end(), packed.begin(), packed.end());
    }

    struct GatedOffsets {
      size_t r_off = 0;
      size_t d_off = 0;
      bool has_d = false;
    };
    std::vector<GatedOffsets> gated_offsets;
    gated_offsets.reserve(set.gated_sites.size());
    for (const GatedAblationSite& site : set.gated_sites) {
      if (site.index < 0 || site.index >= n_slots) {
        throw std::invalid_argument("FamilyDeviceAblation: gated site index out of range");
      }
      if (site.r.size() != size_t(hidden_dim) || (!site.d.empty() && site.d.size() != size_t(hidden_dim))) {
        throw std::invalid_argument("FamilyDeviceAblation: gated vector length mismatch");
      }
      GatedOffsets go;
      go.r_off = packed_all.size();
      packed_all.insert(packed_all.end(), site.r.begin(), site.r.end());
      if (!site.d.empty()) {
        go.has_d = true;
        go.d_off = packed_all.size();
        packed_all.insert(packed_all.end(), site.d.begin(), site.d.end());
        ++out.detector_count;
      }
      if (site.kind == AblationKind::kPostAttn || site.kind == AblationKind::kPostMlp) {
        out.has_post_conv = true;
      }
      gated_offsets.push_back(go);
    }

    if (!packed_all.empty()) {
      out.arena_bytes = packed_all.size() * sizeof(float);
      HIP_OK(hipMalloc(&out.arena, out.arena_bytes));
      HIP_OK(hipMemcpy(out.arena, packed_all.data(), out.arena_bytes, hipMemcpyHostToDevice));
      for (size_t i = 0; i < set.sites.size(); ++i) {
        const AblationSite& site = set.sites[i];
        const float* ptr = out.arena + linear_offsets[i];
        if (site.mlp) {
          out.mlp[size_t(site.layer)] = ptr;
          out.mlp_rank[size_t(site.layer)] = site.rank;
        } else {
          out.attn[size_t(site.layer)] = ptr;
          out.attn_rank[size_t(site.layer)] = site.rank;
        }
      }
      for (size_t i = 0; i < set.gated_sites.size(); ++i) {
        const GatedAblationSite& site = set.gated_sites[i];
        const GatedOffsets& go = gated_offsets[i];
        GatedSiteDevice dev_site;
        dev_site.r = out.arena + go.r_off;
        dev_site.d = go.has_d ? (out.arena + go.d_off) : nullptr;
        dev_site.weight = site.weight;
        dev_site.offset = site.offset;
        dev_site.threshold = site.threshold;
        dev_site.clamp_positive = site.clamp_positive;
        switch (site.kind) {
          case AblationKind::kAttn: out.gated_attn[size_t(site.index)] = dev_site; break;
          case AblationKind::kMlp: out.gated_mlp[size_t(site.index)] = dev_site; break;
          case AblationKind::kPostAttn: out.gated_post_attn[size_t(site.index)] = dev_site; break;
          case AblationKind::kPostMlp: out.gated_post_mlp[size_t(site.index)] = dev_site; break;
          default: throw std::invalid_argument("FamilyDeviceAblation: unsupported gated site kind");
        }
      }
    }
    return out;
  }
};

struct FamilyAblationPass {
  const FamilyDeviceAblation* abl = nullptr;
  uint64_t stock_mask = 0;  // bit r == 1 => row r is stock (untouched)

  bool Active() const noexcept { return abl != nullptr && abl->Active(); }
  bool HasAttn(int layer, int visit = -1) const noexcept { return Active() && abl->HasAttn(layer, visit); }
  bool HasMlp(int layer, int visit = -1) const noexcept { return Active() && abl->HasMlp(layer, visit); }
  bool HasPostAttn(int layer, int visit = -1) const noexcept { return Active() && abl->HasPostAttn(layer, visit); }
  bool HasPostMlp(int layer, int visit = -1) const noexcept { return Active() && abl->HasPostMlp(layer, visit); }

  void ApplyAttn(int layer, int R, float* y, hipStream_t stream) const { ApplyAttnAt(layer, layer, R, y, stream); }
  void ApplyMlp(int layer, int R, float* y, hipStream_t stream) const { ApplyMlpAt(layer, layer, R, y, stream); }

  void ApplyAttnAt(int layer, int visit, int R, float* y, hipStream_t stream) const {
    if (!Active()) return;
    const int idx = abl->SiteIndex(layer, visit);
    if (idx < 0 || idx >= abl->NumSlots()) return;
    if (abl->attn[size_t(idx)] != nullptr && abl->attn_rank[size_t(idx)] > 0) {
      LaunchAblateInplace(R, y, abl->hidden, abl->attn[size_t(idx)], abl->attn_rank[size_t(idx)], stock_mask, stream);
    }
    if (abl->gated_attn[size_t(idx)].Active()) {
      LaunchAblateGatedInplace(R, y, abl->hidden, abl->gated_attn[size_t(idx)], stock_mask, stream);
    }
  }
  void ApplyMlpAt(int layer, int visit, int R, float* y, hipStream_t stream) const {
    if (!Active()) return;
    const int idx = abl->SiteIndex(layer, visit);
    if (idx < 0 || idx >= abl->NumSlots()) return;
    if (abl->mlp[size_t(idx)] != nullptr && abl->mlp_rank[size_t(idx)] > 0) {
      LaunchAblateInplace(R, y, abl->hidden, abl->mlp[size_t(idx)], abl->mlp_rank[size_t(idx)], stock_mask, stream);
    }
    if (abl->gated_mlp[size_t(idx)].Active()) {
      LaunchAblateGatedInplace(R, y, abl->hidden, abl->gated_mlp[size_t(idx)], stock_mask, stream);
    }
  }

  // Post-ShortConv attention ablation: edits y in place (when residual == nullptr on boundary visits),
  // or fuses gated ablation + `residual + y` (non-boundary visits).
  void ApplyPostAttn(int layer, int visit, int R, float* y, const float* residual, hipStream_t stream) const {
    if (!Active()) return;
    const int idx = abl->SiteIndex(layer, visit);
    if (idx < 0 || idx >= abl->NumSlots()) return;
    const GatedSiteDevice& site = abl->gated_post_attn[size_t(idx)];
    if (!site.Active()) return;
    if (residual == nullptr) {
      LaunchAblateGatedInplace(R, y, abl->hidden, site, stock_mask, stream);
    } else {
      LaunchAblateGatedResidualTap(R, y, residual, nullptr, 0, false, abl->hidden, site, stock_mask, stream);
    }
  }

  // Post-ShortConv MLP ablation: fuses gated ablation + `residual + y` + optional BF16 rounding + DFlash/MTP tap.
  void ApplyPostMlp(int layer, int visit, int R, float* y, const float* residual, float* tap, int num_taps,
                    bool bf16_act, hipStream_t stream) const {
    if (!Active()) return;
    const int idx = abl->SiteIndex(layer, visit);
    if (idx < 0 || idx >= abl->NumSlots()) return;
    const GatedSiteDevice& site = abl->gated_post_mlp[size_t(idx)];
    if (!site.Active()) return;
    LaunchAblateGatedResidualTap(R, y, residual, tap, num_taps, bf16_act, abl->hidden, site, stock_mask, stream);
  }
};

// Loads CRUCIBLE_ABLATE / CRUCIBLE_ABLATE_MODE for a family plugin (GLM-5.3-Flash or Inkling-2-Mini).
// Returns std::nullopt when CRUCIBLE_ABLATE is unset. Throws std::invalid_argument fail-closed on bad mode/file.
inline std::optional<FamilyDeviceAblation> LoadFamilyDeviceAblationFromEnv(const AblationGeometry& geom) {
  const char* path = SwitchText("CRUCIBLE_ABLATE");
  const char* mode = SwitchText("CRUCIBLE_ABLATE_MODE");
  bool req_mode = false;
  if (mode && *mode) {
    if (std::string_view(mode) != "request") {
      throw std::invalid_argument("CRUCIBLE_ABLATE_MODE must be request (or unset for process-wide ablation)");
    }
    if (!path || !*path) {
      throw std::invalid_argument("CRUCIBLE_ABLATE_MODE=request needs CRUCIBLE_ABLATE=FILE");
    }
    req_mode = true;
  }
  if (!path || !*path) return std::nullopt;
  const AblationSet set = LoadFamilyAblationFile(path, geom);
  FamilyDeviceAblation dev = FamilyDeviceAblation::Upload(set, geom.layers, geom.hidden, req_mode, path, geom.visits);
  if (dev.has_gated) {
    std::fprintf(stderr, "ablation (%s): %zu gated %s sites (%s, detectors=%zu) from %s (sha256 %s)%s\n",
                 geom.family ? geom.family : "family", dev.site_count,
                 dev.visit_indexed ? "visit" : "layer", dev.has_post_conv ? "post-shortconv" : "pre-shortconv",
                 dev.detector_count, path, dev.sha256.c_str(), req_mode ? ", per request" : "");
  } else {
    std::fprintf(stderr, "ablation (%s): %zu sublayers (max_rank=%d) from %s (sha256 %s)%s\n",
                 geom.family ? geom.family : "family", dev.site_count, dev.max_rank, path, dev.sha256.c_str(),
                 req_mode ? ", per request" : "");
  }
  return dev;
}

inline FamilyAblationPass MakeSingleRowAblationPass(const FamilyDeviceAblation* abl, bool req_ablate) noexcept {
  if (!abl || !abl->Active()) return {};
  if (!abl->request_mode || req_ablate) return {abl, 0};
  return {};
}

// Builds a FamilyAblationPass for a batch of rows where row_ablate[r] is true iff row r is ablated.
// Returns an inactive pass when every row is stock (zero kernel launches, 0-ULP stock invariance),
// including batches with more than 64 all-stock rows.
inline FamilyAblationPass MakeBatchAblationPass(const FamilyDeviceAblation* abl, const std::vector<bool>& row_ablate) {
  if (!abl || !abl->Active()) return {};
  if (!abl->request_mode) return {abl, 0};
  bool any_ablate = false;
  const uint64_t stock_mask = BuildBatchStockMask(row_ablate, any_ablate);
  if (!any_ablate) return {};
  return {abl, stock_mask};
}

}  // namespace crucible
