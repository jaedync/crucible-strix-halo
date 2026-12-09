// Standalone gfx1151 HIP plugin backend for libcrucible_glm5next.so (crucible_plugin_v1 family "glm5next").
// Links independently of engine/engine.hip (zero changes to Flash-Next, Qwen4, or Inkling 2 binaries).
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif

#include "../model/glm5next/pack_reader.h"
#include "glm5next_backend.h"

#include <hip/hip_runtime.h>

#include <memory>
#include <utility>

namespace crucible::glm5next {
const void* Glm5NextKernelTableAnchor() noexcept;
}  // namespace crucible::glm5next

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<glm5next::Glm5NextHostEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  (void)crucible::glm5next::Glm5NextKernelTableAnchor();
  return std::make_unique<glm5next::Glm5NextHostServe>(config, std::move(sink));
}

}  // namespace crucible::ffi
