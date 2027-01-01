// Unsigned 64-bit byte arithmetic that throws in place of a wrap.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace crucible::kimi_k3 {

inline uint64_t CheckedSum(std::initializer_list<uint64_t> terms) {
  uint64_t total = 0;
  for (const uint64_t term : terms) {
    if (__builtin_add_overflow(total, term, &total)) throw std::overflow_error("kimi_k3: byte count overflow");
  }
  return total;
}

inline uint64_t CheckedProduct(std::initializer_list<uint64_t> factors) {
  uint64_t total = 1;
  for (const uint64_t factor : factors) {
    if (__builtin_mul_overflow(total, factor, &total)) throw std::overflow_error("kimi_k3: byte count overflow");
  }
  return total;
}

inline uint64_t CeilDivide(uint64_t value, uint64_t divisor) {
  if (divisor == 0) throw std::invalid_argument("kimi_k3: cannot divide a byte count by zero");
  return value / divisor + (value % divisor != 0);
}

inline uint64_t AlignUp(uint64_t bytes, uint64_t alignment) {
  return CheckedProduct({CeilDivide(bytes, alignment), alignment});
}

}  // namespace crucible::kimi_k3
