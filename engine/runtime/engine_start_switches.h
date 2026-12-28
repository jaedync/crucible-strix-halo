// The switch checks at the start of an engine load: Engine::Engine (engine.hip) and the C ABI's CPU fake backend
// (engine/ffi/fake_backend.cc) run the same code, so the C ABI test covers the real start checks on the CPU.
// A bad value is fatal (runtime/fatal.h): the CLI prints it and exits 2, a C ABI load returns CRUCIBLE_E_CONFIG.
#pragma once
#include <stdexcept>
#include <string>

#include "../exl3/row_policy.h"
#include "../gfx1151/limits.h"
#include "../layers/cache_storage.h"
#include "../layers/hc_mix_hi.h"
#include "../layers/moe_routing_config.h"
#include "../layers/numerics.h"
#include "../layers/persistent_decode.h"
#include "../layers/prefill_moe_kset.h"
#include "../layers/qsa_numerics.h"
#include "../model/flashnext/geometry.h"
#include "fatal.h"
#include "rope_mode.h"

namespace crucible {

// CRUCIBLE_PAGED_CUT: on unless 0 (Engine::PagedCutBytes); any other word fails the load.
inline bool PagedCutSwitchOn() {
  const char* v = SwitchText("CRUCIBLE_PAGED_CUT");
  if (!v || !*v || std::string(v) == "1") return true;
  if (std::string(v) == "0") return false;
  throw std::invalid_argument("CRUCIBLE_PAGED_CUT must be 0 or 1");
}

struct EngineStartSwitches {
  RowPolicy explicit_policy;
  bool hc_mix_hi = false;
  bool compact_state = true;
  int qsa_kv_layout = kQsaKvLayoutFp16;
  RopeSetting rope;
  MoeRoutingConfig moe_routing;
};

// hc_wmma: the engine's CRUCIBLE_HC_WMMA setting; context: the requested --ctx.
inline EngineStartSwitches ReadEngineStartSwitches(bool hc_wmma, int context) {
  EngineStartSwitches s;
  try {
    s.explicit_policy = ResolveRowPolicy(1, 0, 0);
  } catch (const std::invalid_argument& error) {
    SwitchFatal(std::string("row policy error: ") + error.what() + "; correct or unset that environment variable");
  }
  try {
    s.hc_mix_hi = HcMixHiFromEnv(hc_wmma);
  } catch (const std::invalid_argument& error) {
    SwitchFatal(error.what());
  }
  if (const char* conflict = HcMixHiConflict(s.hc_mix_hi, hc_wmma)) SwitchFatal(conflict);
  try {
    s.compact_state = EngineCompactState(SwitchText("CRUCIBLE_COMPACT_STATE"));
  } catch (const std::invalid_argument& error) {
    SwitchFatal(error.what());
  }
  try {
    (void)PersistentDecodeSwitchOn();
    (void)PrefillMoeDownLiveOnly();
    (void)PagedCutSwitchOn();
  } catch (const std::invalid_argument& error) {
    SwitchFatal(error.what());
  }
  try {
    (void)QsaPoolBf16FromEnv(false);
    s.qsa_kv_layout = QsaKvLayoutFromEnv();
    (void)HeadScreenFromEnv();
  } catch (const std::invalid_argument& error) {
    SwitchFatal(error.what());
  }
  try {
    s.rope = RopeSettingFromEnv();
    CheckRopeContext(context, s.rope, "context");
  } catch (const std::exception& error) {
    SwitchFatal(error.what());
  }
  try {
    s.moe_routing = MoeRoutingConfigFromEnv(kTopK, kExperts, kMaxRuntimeMoeTopK);
  } catch (const std::exception& error) {
    SwitchFatal(error.what());
  }
  return s;
}

// The numerics switch check of every entry point (gen_cli.h: ValidateNumericsSwitches and the CRUCIBLE_EXACT read of
// NumericsModeText), as a fatal switch error.
inline void ValidateNumericsSwitchesOrFatal() {
  try {
    ValidateNumericsSwitches();
    (void)NumericsExact();
  } catch (const std::invalid_argument& error) {
    SwitchFatal(error.what());
  }
}

}  // namespace crucible
