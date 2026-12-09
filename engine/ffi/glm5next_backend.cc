// Pure-host C++20 implementation of LoadEngineBackend and StartServeBackend for libcrucible_glm5next_host.so.
// Enables host-only dlopen and crucible_plugin_v1 ABI tests without ROCm or GPU access.
#include "glm5next_backend.h"

#include <memory>
#include <utility>

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  return std::make_unique<glm5next::Glm5NextHostEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  return std::make_unique<glm5next::Glm5NextHostServe>(config, std::move(sink));
}

}  // namespace crucible::ffi
