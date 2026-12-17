// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "measure.h"

namespace dsa_bench {
struct ColdAbba {
  measure::Timer timer;
  explicit ColdAbba(hipStream_t stream) : timer(stream) {}
  template<class Launch>
  void run(const char* name, size_t payload_bytes, Launch launch) {
    // Count the unique K/V bytes, not the query heads or the partial outputs.
    timer.Compare(name,payload_bytes,0,launch);
  }
};
}  // namespace dsa_bench
