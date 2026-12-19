#pragma once

#include <cstdint>

// Minimal host-side HIP half type for unit-testing headers that only pass __half pointers.
struct __half {
  uint16_t bits;
};
