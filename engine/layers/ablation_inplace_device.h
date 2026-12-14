// Standalone gfx1151 in-place Rank-1 / Rank-2 sublayer output abliteration kernels
// for GLM-5.3-Flash (libcrucible_glm5next.so) and Inkling-2-Mini (libcrucible_inkling2.so).
// Matches crucible::AblateInplaceRef bit for bit (0-ULP) with zero register spills and
// zero overhead when disabled (ab == nullptr or rank == 0).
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

#if defined(MODULAR_ABLATION_INPLACE_DECL_ONLY)
void LaunchAblateInplace(int R, float* y, int hidden, const float* ab, int rank, uint64_t stock_mask,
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
  __syncthreads();  // part is reused by the second dot in Rank-2
  return c;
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
#endif  // MODULAR_ABLATION_INPLACE_DECL_ONLY

// Single-arena GPU residency for family-agnostic Rank-1 / Rank-2 sublayer output sidecars.
struct FamilyDeviceAblation {
  int num_layers = 0;
  int hidden = 0;
  bool request_mode = false;
  std::string sha256;
  std::string path;
  int max_rank = 0;
  size_t site_count = 0;
  std::vector<const float*> attn;
  std::vector<int> attn_rank;
  std::vector<const float*> mlp;
  std::vector<int> mlp_rank;
  float* arena = nullptr;
  size_t arena_bytes = 0;

  FamilyDeviceAblation() = default;
  ~FamilyDeviceAblation() { Release(); }
  FamilyDeviceAblation(const FamilyDeviceAblation&) = delete;
  FamilyDeviceAblation& operator=(const FamilyDeviceAblation&) = delete;
  FamilyDeviceAblation(FamilyDeviceAblation&& o) noexcept
      : num_layers(o.num_layers),
        hidden(o.hidden),
        request_mode(o.request_mode),
        sha256(std::move(o.sha256)),
        path(std::move(o.path)),
        max_rank(o.max_rank),
        site_count(o.site_count),
        attn(std::move(o.attn)),
        attn_rank(std::move(o.attn_rank)),
        mlp(std::move(o.mlp)),
        mlp_rank(std::move(o.mlp_rank)),
        arena(o.arena),
        arena_bytes(o.arena_bytes) {
    o.arena = nullptr;
    o.arena_bytes = 0;
  }
  FamilyDeviceAblation& operator=(FamilyDeviceAblation&& o) noexcept {
    if (this != &o) {
      Release();
      num_layers = o.num_layers;
      hidden = o.hidden;
      request_mode = o.request_mode;
      sha256 = std::move(o.sha256);
      path = std::move(o.path);
      max_rank = o.max_rank;
      site_count = o.site_count;
      attn = std::move(o.attn);
      attn_rank = std::move(o.attn_rank);
      mlp = std::move(o.mlp);
      mlp_rank = std::move(o.mlp_rank);
      arena = o.arena;
      arena_bytes = o.arena_bytes;
      o.arena = nullptr;
      o.arena_bytes = 0;
    }
    return *this;
  }

  void Release() noexcept {
    if (arena) {
      (void)hipFree(arena);
      arena = nullptr;
    }
    arena_bytes = 0;
  }

  bool Active() const noexcept { return arena != nullptr && site_count > 0; }
  bool HasAttn(int layer) const noexcept {
    return layer >= 0 && layer < num_layers && attn[size_t(layer)] != nullptr && attn_rank[size_t(layer)] > 0;
  }
  bool HasMlp(int layer) const noexcept {
    return layer >= 0 && layer < num_layers && mlp[size_t(layer)] != nullptr && mlp_rank[size_t(layer)] > 0;
  }

  static FamilyDeviceAblation Upload(const AblationSet& set, int layers, int hidden_dim, bool req_mode,
                                     const std::string& src_path = {}) {
    if (layers <= 0 || hidden_dim <= 0) {
      throw std::invalid_argument("FamilyDeviceAblation: invalid geometry");
    }
    FamilyDeviceAblation out;
    out.num_layers = layers;
    out.hidden = hidden_dim;
    out.request_mode = req_mode;
    out.sha256 = set.sha256;
    out.path = src_path;
    out.max_rank = set.MaxRank();
    out.site_count = set.sites.size();
    out.attn.assign(size_t(layers), nullptr);
    out.attn_rank.assign(size_t(layers), 0);
    out.mlp.assign(size_t(layers), nullptr);
    out.mlp_rank.assign(size_t(layers), 0);

    std::vector<float> packed_all;
    std::vector<size_t> offsets;
    offsets.reserve(set.sites.size());
    for (const AblationSite& site : set.sites) {
      if (site.kind != AblationKind::kAttn && site.kind != AblationKind::kMlp) {
        throw std::invalid_argument("FamilyDeviceAblation: only abl_attn and abl_mlp sites are supported");
      }
      if (site.layer < 0 || site.layer >= layers) {
        throw std::invalid_argument("FamilyDeviceAblation: layer out of range");
      }
      offsets.push_back(packed_all.size());
      const std::vector<float> packed = PackAblationPair(site.a, site.b, site.rank, hidden_dim, hidden_dim);
      packed_all.insert(packed_all.end(), packed.begin(), packed.end());
    }
    if (!packed_all.empty()) {
      out.arena_bytes = packed_all.size() * sizeof(float);
      HIP_OK(hipMalloc(&out.arena, out.arena_bytes));
      HIP_OK(hipMemcpy(out.arena, packed_all.data(), out.arena_bytes, hipMemcpyHostToDevice));
      for (size_t i = 0; i < set.sites.size(); ++i) {
        const AblationSite& site = set.sites[i];
        const float* ptr = out.arena + offsets[i];
        if (site.mlp) {
          out.mlp[size_t(site.layer)] = ptr;
          out.mlp_rank[size_t(site.layer)] = site.rank;
        } else {
          out.attn[size_t(site.layer)] = ptr;
          out.attn_rank[size_t(site.layer)] = site.rank;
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
  bool HasAttn(int layer) const noexcept { return Active() && abl->HasAttn(layer); }
  bool HasMlp(int layer) const noexcept { return Active() && abl->HasMlp(layer); }

  void ApplyAttn(int layer, int R, float* y, hipStream_t stream) const {
    if (!HasAttn(layer)) return;
    LaunchAblateInplace(R, y, abl->hidden, abl->attn[size_t(layer)], abl->attn_rank[size_t(layer)], stock_mask,
                        stream);
  }
  void ApplyMlp(int layer, int R, float* y, hipStream_t stream) const {
    if (!HasMlp(layer)) return;
    LaunchAblateInplace(R, y, abl->hidden, abl->mlp[size_t(layer)], abl->mlp_rank[size_t(layer)], stock_mask, stream);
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
  FamilyDeviceAblation dev = FamilyDeviceAblation::Upload(set, geom.layers, geom.hidden, req_mode, path);
  std::fprintf(stderr, "ablation (%s): %zu sublayers (max_rank=%d) from %s (sha256 %s)%s\n",
               geom.family ? geom.family : "family", dev.site_count, dev.max_rank, path, dev.sha256.c_str(),
               req_mode ? ", per request" : "");
  return dev;
}

inline FamilyAblationPass MakeSingleRowAblationPass(const FamilyDeviceAblation* abl, bool req_ablate) noexcept {
  if (!abl || !abl->Active()) return {};
  if (!abl->request_mode || req_ablate) return {abl, 0};
  return {};
}

// Builds a FamilyAblationPass for a batch of rows where row_ablate[r] is true iff row r is ablated.
// Returns an inactive pass when every row is stock (zero kernel launches, 0-ULP stock invariance).
inline FamilyAblationPass MakeBatchAblationPass(const FamilyDeviceAblation* abl, const std::vector<bool>& row_ablate) {
  if (!abl || !abl->Active()) return {};
  if (!abl->request_mode) return {abl, 0};
  bool any_ablate = false;
  uint64_t stock_mask = 0;
  for (size_t r = 0; r < row_ablate.size(); ++r) {
    if (row_ablate[r]) {
      any_ablate = true;
    } else {
      if (r >= 64) {
        throw std::invalid_argument("mixed stock/ablated batch exceeds 64-row stock_mask capacity");
      }
      stock_mask |= (1ull << r);
    }
  }
  if (!any_ablate) return {};
  return {abl, stock_mask};
}

}  // namespace crucible
