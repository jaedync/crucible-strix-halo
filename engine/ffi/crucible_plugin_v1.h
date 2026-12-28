/* Crucible engine plugin ABI v1: one exported symbol per per-family shared library
 * (libcrucible_qwen4.so, libcrucible_flashnext.so, libcrucible_glm5next.so, libcrucible_inkling2.so,
 * libcrucible_deepseekv41.so, libcrucible_nemochonk.so, libcrucible_muse_glimmer.so, libcrucible_hy4flash.so, and
 * libcrucible_fake.so for tests).
 *
 * Rules:
 * - Every plugin library compiles with -fvisibility=hidden and a linker version script that exports ONLY
 *   crucible_plugin_v1. No other engine, HIP, or C++ symbol is exported globally.
 * - The host loads the plugin with dlopen(path, RTLD_NOW | RTLD_LOCAL), resolves "crucible_plugin_v1", sets
 *   out->struct_size = sizeof(crucible_plugin_v1_t), and calls crucible_plugin_v1(&vtable).
 * - Fail closed: if out is NULL, return CRUCIBLE_E_INVALID_ARGUMENT. If out->struct_size != sizeof(crucible_plugin_v1_t),
 *   return CRUCIBLE_E_ABI without writing past struct_size. No C++ exception crosses the entry point.
 * - All string pointers in crucible_plugin_v1_t (family_name, build_info) are static UTF-8 NUL-terminated strings valid
 *   for the lifetime of the loaded shared library.
 */
#ifndef CRUCIBLE_PLUGIN_V1_H
#define CRUCIBLE_PLUGIN_V1_H

#include <stddef.h>
#include <stdint.h>

#include "crucible_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CRUCIBLE_PLUGIN_ABI_VERSION 1u
#define CRUCIBLE_PLUGIN_ENTRY_SYMBOL "crucible_plugin_v1"

#define CRUCIBLE_PLUGIN_FAMILY_FLASHNEXT "flashnext"
#define CRUCIBLE_PLUGIN_FAMILY_QWEN4 "qwen4"
#define CRUCIBLE_PLUGIN_FAMILY_HY4 "hy4"
#define CRUCIBLE_PLUGIN_FAMILY_HY4FLASH "hy4flash"
#define CRUCIBLE_PLUGIN_FAMILY_INKLING2 "inkling2"
#define CRUCIBLE_PLUGIN_FAMILY_GLM5NEXT "glm5next"
#define CRUCIBLE_PLUGIN_FAMILY_DEEPSEEKV41 "deepseekv41"
#define CRUCIBLE_PLUGIN_FAMILY_MUSE_GLIMMER "muse_glimmer"

#ifndef CRUCIBLE_PLUGIN_FAMILY
#define CRUCIBLE_PLUGIN_FAMILY "unknown"
#endif

#ifndef CRUCIBLE_PLUGIN_BUILD_INFO
#define CRUCIBLE_PLUGIN_BUILD_INFO "crucible-plugin-v1/" CRUCIBLE_PLUGIN_FAMILY
#endif

typedef uint32_t (*crucible_abi_version_fn)(void);
typedef size_t (*crucible_last_error_fn)(char* buf, size_t cap);
typedef int32_t (*crucible_serve_start_fn)(const crucible_serve_cfg_t* cfg, crucible_line_cb sink, void* user_data,
                                           crucible_serve_t** out, int32_t* exit_status);
typedef int32_t (*crucible_serve_command_fn)(crucible_serve_t* serve, const char* line, size_t length);
typedef int32_t (*crucible_serve_stop_fn)(crucible_serve_t* serve, int32_t* exit_status);
typedef int32_t (*crucible_engine_load_fn)(const crucible_load_cfg_t* cfg, crucible_engine_t** out);
typedef int32_t (*crucible_engine_get_info_fn)(const crucible_engine_t* engine, crucible_engine_info_t* out);
typedef int32_t (*crucible_engine_free_fn)(crucible_engine_t* engine);
typedef int32_t (*crucible_session_create_fn)(crucible_engine_t* engine, const crucible_session_cfg_t* cfg,
                                              crucible_session_t** out);
typedef int32_t (*crucible_session_get_info_fn)(const crucible_session_t* session, crucible_session_info_t* out);
typedef int32_t (*crucible_session_free_fn)(crucible_session_t* session);

typedef struct crucible_plugin_v1 {
  uint32_t struct_size;
  uint32_t abi_version;
  const char* family_name;
  const char* build_info;
  crucible_abi_version_fn c_abi_version;
  crucible_last_error_fn last_error;
  crucible_serve_start_fn serve_start;
  crucible_serve_command_fn serve_command;
  crucible_serve_stop_fn serve_stop;
  crucible_engine_load_fn engine_load;
  crucible_engine_get_info_fn engine_get_info;
  crucible_engine_free_fn engine_free;
  crucible_session_create_fn session_create;
  crucible_session_get_info_fn session_get_info;
  crucible_session_free_fn session_free;
} crucible_plugin_v1_t;

typedef int32_t (*crucible_plugin_v1_fn)(crucible_plugin_v1_t* out);

#if defined(__GNUC__) || defined(__clang__)
#define CRUCIBLE_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
#define CRUCIBLE_PLUGIN_EXPORT
#endif

#ifdef __cplusplus
#define CRUCIBLE_PLUGIN_NOEXCEPT noexcept
#else
#define CRUCIBLE_PLUGIN_NOEXCEPT
#endif

CRUCIBLE_PLUGIN_EXPORT int32_t crucible_plugin_v1(crucible_plugin_v1_t* out) CRUCIBLE_PLUGIN_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif /* CRUCIBLE_PLUGIN_V1_H */
