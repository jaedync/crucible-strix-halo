// Abliteration per request. CRUCIBLE_ABLATE=FILE CRUCIBLE_ABLATE_MODE=request loads the
// sidecar once; a request with "ablate":1 runs ablated, every other request runs stock. Without the mode switch the
// sidecar ablates every request (the process-wide profile).
#pragma once
#include "../switches.h"
#include "sha256.h"
#include "tenant.h"
#include <string>

namespace crucible {
// True when the process serves stock and ablated requests side by side. The engine checks at start that
// CRUCIBLE_ABLATE names a sidecar and that the mode has no other value.
inline bool AblateRequestMode() {
  const char* mode = SwitchText("CRUCIBLE_ABLATE_MODE");
  return mode && std::string(mode) == "request";
}
// The state tenant of an ablated request: sha256 of a fixed tag and the request's tenant. Every slot, checkpoint,
// frontier and disk match compares the tenant, so a state of one mode never restores into a request of the other.
inline StateTenant AblatedTenant(const StateTenant& tenant) {
  static constexpr char kTag[] = "crucible-ablate-request-v1";
  Sha256 sha;
  sha.Update(reinterpret_cast<const uint8_t*>(kTag), sizeof(kTag) - 1);
  sha.Update(tenant.data(), tenant.size());
  return sha.Digest();
}
// FP16 prefill residuals stay enabled whenever the pass itself executes no ablation write-backs:
// stock passes under --ablate-mode request, and MTP warm-up passes (li >= kLayers) under both
// request-mode and process-wide --ablate. An ablated trunk pass keeps them only under process-wide --ablate, when
// fp16_write says that every write-back of the sidecar has an FP16 kernel (Engine::AblateFp16Sites); request mode
// splits the plans by residual type, so its ablated passes use FP32 pf_H_.
inline constexpr bool PrefillFp16ResidualAllowed(bool abl_loaded, bool abl_request, bool pass_ablated,
                                                 bool fp16_write = false) {
  return !abl_loaded || !pass_ablated || (fp16_write && !abl_request);
}
// Homogeneous prompt bursts can use PrefillBatch under both request-mode and process-wide ablation
// (PrefillBlockBatch mirrors PrefillBlock's ablation write guards). Process-wide loop adapters stay
// on single-slot prefill.
inline constexpr bool PrefillBatchAllowedByAddons(bool abl_loaded, bool abl_request,
                                                  bool loop_loaded, bool loop_request) {
  (void)abl_loaded;
  (void)abl_request;
  if (loop_loaded && !loop_request) return false;
  return true;
}
}  // namespace crucible
