// Standalone EXL3 kernel translation unit for modular CMake + Ninja builds (zero -fgpu-rdc).
// Exports host launch wrappers for front-order layout transforms and EXL3 dense-row decoding.
#define MODULAR_BUILD 1
#define MODULAR_EXL3_TU 1

#include "front_order.h"
#include "dense_rows.h"
