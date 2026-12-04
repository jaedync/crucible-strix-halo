// Standalone GDN prefill kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for chunked/vscan/scan-gate/micro GDN prefill and lazy state materialization.
#define MODULAR_BUILD 1
#define MODULAR_GDN_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1

#include "kernels/prefill_gdn.h"
