// The standalone plugin uses only the templated EXL3 operations, not the engine's shared grids.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "nemochonk_backend.h"
#include "../layers/numerics.h"
#include "../model/nemochonk/forward.h"
#include "../model/nemochonk/flash_forward.h"
#ifdef __HIPCC__
#include "../model/nemochonk/flash_gpu.h"
#endif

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
    // Nano ships its own consolidated index. An unrelated config.json must
    // not redirect a Nano checkpoint to the Flash loader.
    if (std::filesystem::is_regular_file(cfg.checkpoint+"/model.safetensors.index.json") &&
        !std::filesystem::is_regular_file(cfg.checkpoint+"/consolidated.safetensors.index.json")) {
      if (!cfg.lora_dir.empty() || cfg.lora_scale != 1.0f)
        throw Failure(CRUCIBLE_E_CONFIG, "NemoChonk Flash does not support --lora or --lora-scale");
#ifdef __HIPCC__
      using Flash = nemochonk::flash::Decoder<nemochonk::flash::Gpu,nemochonk::flash::GpuExecution>;
#else
      using Flash = nemochonk::flash::Decoder<nemochonk::flash::Host>;
#endif
      return std::make_unique<nemochonk::NemoEngine<Flash,true>>(cfg);
    }
    if (!cfg.mtp_file.empty() || !cfg.vision_tower.empty())
      throw Failure(CRUCIBLE_E_CONFIG,"--mtp and --vision-tower require NemoChonk Flash");
    return std::make_unique<nemochonk::NemoEngine<nemochonk::Network>>(cfg);
  } catch (const nemochonk::NemoLoraCapacityError& e) {
    throw Failure(CRUCIBLE_E_REFUSED, e.what());
  } catch (const nemochonk::NemoLoraError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, e.what());
  } catch (const nemochonk::NemoCapacityError& e) {
    throw Failure(CRUCIBLE_E_REFUSED,e.what());
  } catch (const nemochonk::NemoAblationError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ABLATE error: ") + e.what());
  } catch (const nemochonk::NemoRouterBiasError& e) {
    throw Failure(CRUCIBLE_E_CONFIG, std::string("CRUCIBLE_ROUTER_BIAS error: ") + e.what());
  }
}
}  // namespace crucible::ffi
