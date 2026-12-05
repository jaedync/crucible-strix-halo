// The modular (release) Qwen4 build must apply the extended ablation sites (abl_attn_in, abl_routed, abl_shexp).
// The CMake build passes -DMODULAR_BUILD=1 to every TU, and the shipped crucible-qwen4 and the Docker image are that
// build. A build without the Qwen4 geometry must refuse them. Host only: engine.hip calls CheckAblationWriteSupport.
#define MODULAR_BUILD 1
#define QWEN4_MODEL_TARGET 1
#include "../engine/layers/ablation.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

using namespace crucible;

namespace {

AblationSet OneSite(AblationKind kind) {
  AblationSet set;
  AblationSite site;
  site.kind = kind;
  site.mlp = kind != AblationKind::kAttn && kind != AblationKind::kAttnIn;
  set.sites.push_back(site);
  return set;
}

void Expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

bool Refused(const AblationSet& set, bool ext_build) {
  try {
    CheckAblationWriteSupport(set, ext_build);
  } catch (const std::invalid_argument& error) {
    return std::strstr(error.what(), "abl_attn_in") != nullptr;
  }
  return false;
}

}  // namespace

int main() {
  Expect(kAblationExtWriteBuild, "a modular Qwen4 build (MODULAR_BUILD, QWEN4_MODEL_TARGET) has the extended write");
  for (AblationKind kind : {AblationKind::kAttnIn, AblationKind::kRouted, AblationKind::kShexp}) {
    Expect(!Refused(OneSite(kind), kAblationExtWriteBuild), "the modular Qwen4 build accepts an extended site");
    Expect(Refused(OneSite(kind), false), "a build without the extended write refuses an extended site");
  }
  for (AblationKind kind : {AblationKind::kAttn, AblationKind::kMlp})
    Expect(!Refused(OneSite(kind), false), "every build accepts the crucible.ablate.1 sites");
  std::puts("qwen4_ablation_modular_test: ok");
}
