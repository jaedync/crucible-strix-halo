// Standalone decode MoE rows, stage, and Q4/B64 kernel translation unit for modular CMake + Ninja builds
// (zero -fgpu-rdc). Owns MoeRowsUniqueKernel, MoeRowsInSlotsKernel, MoeRowsCombineKernel, MoeStageKernel,
// MoeQ4Kernel, and dispatches narrow MoeFusedKernel to K3/K4 TUs and MoeSgKernel to decode_moe_sg_tu.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_NARROW_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "moe_rows.h"
#include "moe_b128.h"
#include "moe_b128_switch.h"
#include "moe_sg.h"
#include "moe_stage.h"

namespace crucible {
namespace {
template <int R>
bool LaunchMoeQ4OrSg(int pass_rows, const MoeFusedLaunchArgs& a) {
  if (a.kr != 4 || a.moe_b128 == 0 || a.ks != 6 || a.cache != 4) return false;
  if constexpr (R <= kMaxRows) {
    if (MoeB128UsesStreamGrid(a.moe_b128, pass_rows)) {
      LaunchMoeSgModeModular(R, a.moe_b128, a.gu, a.dn, a.sg_ctl, pass_rows, a.top_k);
      return true;
    }
  }
  if (a.moe_ib == 20) {
    hipLaunchKernelGGL((MoeQ4Kernel<R, 4, 5, 0>), dim3(a.n_gu + a.n_dn), dim3(160),
                       MoeFusedLds(R, 0, a.gu_lds, a.dn_lds), 0, a.gu, a.gu_items, a.n_gu, a.dn, a.dn_items, a.n_dn,
                       a.done);
    return true;
  }
  if (a.moe_b128 == 1 || (a.top_k != kTopK && pass_rows == 1)) {
    hipLaunchKernelGGL((MoeQ4Kernel<R, 4, 8, 1>), dim3(a.n_gu + a.n_dn), dim3(256),
                       MoeFusedLds(R, 0, a.gu_lds, a.dn_lds), 0, a.gu, a.gu_items, a.n_gu, a.dn, a.dn_items, a.n_dn,
                       a.done);
    return true;
  }
  return false;
}
}  // namespace

void LaunchMoeRowsUniqueModular(const int* sel, int R, const ExpertPtrs* experts, LinJob* gu, LinJob* dn, int* map,
                                int* mapj, int* rows, unsigned* done, int top_k) {
  if (top_k == kTopK)
    MoeRowsUniqueKernel<<<1, 512>>>(sel, R, experts, gu, dn, map, mapj, rows, done);
  else
    MoeRowsUniqueDynKernel<<<1, 512>>>(sel, R, top_k, experts, gu, dn, map, mapj, rows, done);
}

void LaunchMoeRowsInSlotsModular(const LinJob* jobs, const int* map, const int* mapj, int R, int top_k) {
  if (top_k == kTopK)
    MoeRowsInSlotsKernel<<<MoeInSlotsBlocks(R), 256>>>(jobs, map, mapj, R);
  else
    MoeRowsInSlotsDynKernel<<<MoeInSlotsBlocks(R, top_k), 256>>>(jobs, map, mapj, R, top_k);
}

void LaunchMoeRowsCombineModular(bool store_y, const LinJob* dn, const int* map, const int* mapj, const float* wts,
                                 const float* post, float* H, int R, int top_k) {
  const int blocks = (R * (kHidden / 128) + 7) / 8;
  if (top_k == kTopK) {
    if (store_y) MoeRowsCombineKernel<true><<<blocks, 256>>>(dn, map, mapj, wts, post, H, R);
    else MoeRowsCombineKernel<<<blocks, 256>>>(dn, map, mapj, wts, post, H, R);
  } else {
    if (store_y) MoeRowsCombineDynKernel<true><<<blocks, 256>>>(dn, map, mapj, wts, post, H, R, top_k);
    else MoeRowsCombineDynKernel<<<blocks, 256>>>(dn, map, mapj, wts, post, H, R, top_k);
  }
}

void LaunchMoeStageModular(int kr, int grid, size_t lds, const MoeStageArgs& a) {
  const auto kernel = kr == 4 ? MoeStageKernel<1, 4, kMoePf, 4> : MoeStageKernel<1, 3, kMoePf, 4>;
  hipLaunchKernelGGL(kernel, dim3(grid), dim3(256), lds, 0, a);
}

void LaunchMoeFusedNarrowModular(int R, int pass_rows, const MoeFusedLaunchArgs& a) {
  bool handled = false;
  switch (R) {
    case 1: handled = LaunchMoeQ4OrSg<1>(pass_rows, a); break;
    case 2: handled = LaunchMoeQ4OrSg<2>(pass_rows, a); break;
    case 3: handled = LaunchMoeQ4OrSg<3>(pass_rows, a); break;
    case 4: handled = LaunchMoeQ4OrSg<4>(pass_rows, a); break;
    case 5: handled = LaunchMoeQ4OrSg<5>(pass_rows, a); break;
    case 6: handled = LaunchMoeQ4OrSg<6>(pass_rows, a); break;
    case 7: handled = LaunchMoeQ4OrSg<7>(pass_rows, a); break;
    default: handled = LaunchMoeQ4OrSg<8>(pass_rows, a); break;
  }
  if (handled) return;
  if (a.kr == 4) LaunchMoeFusedK4Modular(R, a);
  else if (R <= 5) LaunchMoeFusedK3LoModular(R, a);
  else LaunchMoeFusedK3HiModular(R, a);
}
}  // namespace crucible
