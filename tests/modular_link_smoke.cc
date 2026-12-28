// Modular link verification smoke test (Architecture 3 Phase 1):
// Links pure host C++20 TUs (addon_pipeline.cc, version_tu.cc, constraint_xgr.cc)
// with all six standalone gfx1151 kernel TUs (exl3, layers, hc, gdn, qsa, moe_tile)
// without -fgpu-rdc and without devsplit.py, and verifies host entry points offline.
#define MODULAR_BUILD 1
#include "../engine/cli/version.h"
#include "../engine/exl3/dense_rows.h"
#include "../engine/exl3/front_order.h"
#include "../engine/layers/ablation_device.h"
#include "../engine/layers/ple_args.h"
#include "../engine/layers/prefill_hc.h"
#include "../engine/layers/prefill_hc_hi.h"
#include "../engine/layers/prefill_ple.h"
#include "../engine/runtime/addon_pipeline.h"

#include <hip/hip_runtime_api.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace crucible {
struct HcWScratch;
struct HcW8;
struct LookaheadState;
struct QsaArgs;
struct PrefillMoe;
struct Exl3GemmJob;
struct Exl3GemmItem;

void HcW2Launch(const __half* fn, const __half* fnf, int M, const __half* up, const __half* upf,
                const float* w1, const float* H, int R, float* x, float* post, const HcWScratch& sc,
                unsigned epoch, const HcW8& q8);
void HcLookaheadInit(LookaheadState* s);
void LaunchQsaRetainRaw(const QsaArgs& a, hipStream_t stream);
void LaunchPrefillMoeTilePairModular(int kmax, const PrefillMoe& a, int lead);
void LaunchPrefillMoeTileDownModular(int kmax, const Exl3GemmJob* jobs, const Exl3GemmItem* items, const int* count);
void LaunchPrefillMoePcEngineModular(int kmax, const PrefillMoe& a, int lead);
void LaunchPrefillMoePcDownEngineModular(int kmax, const Exl3GemmJob* jobs, const Exl3GemmItem* items, const int* count);

namespace prefill {
struct GdnPrefill;
struct QsaPrefill;
struct QsaUnion;
struct QsaKvWindow;

bool GdnScanGateFits();
void LaunchGdnMaterialize(const std::vector<float*>& states, hipStream_t stream);
void LaunchGdnPrepQkHalo(GdnPrefill a, hipStream_t stream, int halo);
void LaunchGdnScanGate(GdnPrefill a, unsigned long long* prog, unsigned gen, hipStream_t stream, int halo);
void LaunchGdnLanes(GdnPrefill a, hipStream_t stream, bool sgpr, int halo);
void LaunchGdnMicro(GdnPrefill a, float* chunk_y, bool save_raw, hipStream_t stream);
void LaunchQsaPrefillCache(const QsaArgs& q, hipStream_t stream, bool cache_units, bool kv_only);
void LaunchQsaPrefillCb(QsaPrefill a, void (*mark)(void*, const char*), void* ctx, hipStream_t stream, int skip);
void LaunchQsaPrefillUnionCb(QsaPrefill a, QsaUnion u, void (*mark)(void*, const char*), void* ctx, hipStream_t stream,
                             int skip, QsaKvWindow* window);
}  // namespace prefill
}  // namespace crucible

int main() {
  // Verify pure host TUs linked and execute cleanly.
  assert(std::strlen(crucible::BuildVersion()) > 0);
  const auto pipe = crucible::AddonPipeline::Compile(crucible::AddonSet::Stock());
  assert(pipe.IsStockFastPath());

  // Take function pointers of extracted HIP kernel launch wrappers so the linker
  // proves every modular .hip TU symbol resolves without launching on a GPU.
  volatile uintptr_t syms[] = {
      reinterpret_cast<uintptr_t>(&crucible::LaunchFrontColumns),
      reinterpret_cast<uintptr_t>(&crucible::LaunchEngineToFront),
      reinterpret_cast<uintptr_t>(&crucible::LaunchExl3DenseRows),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillPle),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillPleRing),
      reinterpret_cast<uintptr_t>(&crucible::LaunchAblateWrite),
      reinterpret_cast<uintptr_t>(&crucible::LaunchAblateWriteRank2),
      reinterpret_cast<uintptr_t>(&crucible::LaunchAblateWriteFp16),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillPack),
      reinterpret_cast<uintptr_t>(&crucible::LaunchHcFragFn),
      reinterpret_cast<uintptr_t>(&crucible::LaunchHcFragUp),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillHcDots),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillDenseHalf),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillHcMidPack),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillHcMix),
      reinterpret_cast<uintptr_t>(&crucible::HcW2Launch),
      reinterpret_cast<uintptr_t>(&crucible::HcLookaheadInit),
      reinterpret_cast<uintptr_t>(&crucible::prefill::GdnScanGateFits),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchGdnMaterialize),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchGdnPrepQkHalo),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchGdnScanGate),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchGdnLanes),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchGdnMicro),
      reinterpret_cast<uintptr_t>(&crucible::LaunchQsaRetainRaw),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchQsaPrefillCache),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchQsaPrefillCb),
      reinterpret_cast<uintptr_t>(&crucible::prefill::LaunchQsaPrefillUnionCb),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillMoeTilePairModular),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillMoeTileDownModular),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillMoePcEngineModular),
      reinterpret_cast<uintptr_t>(&crucible::LaunchPrefillMoePcDownEngineModular),
  };
  for (uintptr_t addr : syms) {
    assert(addr != 0);
  }
  std::printf("modular_link_smoke passed (%s, %zu kernel wrappers linked across 6 HIP TUs)\n",
              crucible::VersionLine().c_str(), sizeof(syms) / sizeof(syms[0]));
  return 0;
}
