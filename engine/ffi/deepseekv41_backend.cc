// Pure-host C++20 implementation of LoadEngineBackend and StartServeBackend for libcrucible_deepseekv41_host.so.
// Enables host-only dlopen, crucible_plugin_v1 ABI, and synthetic forward-pass parity tests without ROCm.
#include "deepseekv41_backend.h"

#include <memory>
#include <utility>

namespace crucible::ffi {

std::unique_ptr<EngineBackend> LoadEngineBackend(const LoadConfig& config) {
  return std::make_unique<deepseekv41::DeepseekV41HostEngine>(config);
}

std::unique_ptr<ServeBackend> StartServeBackend(const ServeConfig& config, LineSink sink) {
  return std::make_unique<deepseekv41::DeepseekV41HostServe>(config, std::move(sink));
}

}  // namespace crucible::ffi
