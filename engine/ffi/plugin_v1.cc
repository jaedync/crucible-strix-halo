// Plugin entry point (engine/ffi/crucible_plugin_v1.h) compiled into every per-family engine shared library
// (libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_fake.so).
// Compiles with -fPIC -fvisibility=hidden and links with plugin_v1.map so crucible_plugin_v1 is the sole global symbol.
#include "crucible_plugin_v1.h"

#include <cstring>

extern "C" {

CRUCIBLE_PLUGIN_EXPORT int32_t crucible_plugin_v1(crucible_plugin_v1_t* out) noexcept {
  if (!out) return CRUCIBLE_E_INVALID_ARGUMENT;
  if (out->struct_size != sizeof(crucible_plugin_v1_t)) return CRUCIBLE_E_ABI;
  crucible_plugin_v1_t table{};
  table.struct_size = static_cast<uint32_t>(sizeof(crucible_plugin_v1_t));
  table.abi_version = CRUCIBLE_PLUGIN_ABI_VERSION;
  table.family_name = CRUCIBLE_PLUGIN_FAMILY;
  table.build_info = CRUCIBLE_PLUGIN_BUILD_INFO;
  table.c_abi_version = &crucible_abi_version;
  table.last_error = &crucible_last_error;
  table.serve_start = &crucible_serve_start;
  table.serve_command = &crucible_serve_command;
  table.serve_stop = &crucible_serve_stop;
  table.engine_load = &crucible_engine_load;
  table.engine_get_info = &crucible_engine_get_info;
  table.engine_free = &crucible_engine_free;
  table.session_create = &crucible_session_create;
  table.session_get_info = &crucible_session_get_info;
  table.session_free = &crucible_session_free;
  std::memcpy(out, &table, sizeof(crucible_plugin_v1_t));
  return CRUCIBLE_OK;
}

}  // extern "C"
