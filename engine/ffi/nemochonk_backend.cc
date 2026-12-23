// The standalone plugin uses only the templated EXL3 operations, not the engine's shared grids.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "nemochonk_backend.h"
#include "../layers/numerics.h"
#include "../model/nemochonk/forward.h"

namespace crucible::ffi {
std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& cfg) {
  if (cfg.context < 1 || cfg.context > nemochonk::kNemoContext)
    throw Failure(CRUCIBLE_E_INVALID_ARGUMENT,"NemoChonk context outside 1..1048576");
  try {
    crucible::ValidateNumericsSwitches();
    (void)crucible::NumericsExact();
  } catch (const std::invalid_argument& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  }
  try {
    return std::make_unique<nemochonk::NemoEngine<nemochonk::Network>>(cfg);
  } catch (const nemochonk::NemoCapacityError& e) {
    throw Failure(CRUCIBLE_E_REFUSED,e.what());
  } catch (const nemochonk::NemoAblationError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
  } catch (const nemochonk::NemoRouterBiasError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ROUTER_BIAS error: ") + e.what());
  }
}
}  // namespace crucible::ffi
