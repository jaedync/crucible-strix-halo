// Pure-host C++20 implementation of LoadEngineBackend and StartServeBackend for libcrucible_inkling2_host.so.
// Enables host-only dlopen and crucible_plugin_v1 ABI tests without ROCm or GPU access.
#include "inkling2_backend.h"

#include <memory>
#include <utility>

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  return std::make_unique<inkling2::Inkling2HostEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  return std::make_unique<inkling2::Inkling2HostServe>(config, std::move(sink));
}

}  // namespace crucible::ffi
