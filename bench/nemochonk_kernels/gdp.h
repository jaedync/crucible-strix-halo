// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "measure.h"
#include <stdexcept>

namespace gdp_bench {
inline void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

struct Abba {
  measure::Timer timer;
  explicit Abba(hipStream_t stream) : timer(stream) {}
  template<class Reset, class Launch>
  void run(const char* label, int rows, Reset reset, Launch launch) {
    timer.Compare(std::string(label)+"_"+std::to_string(rows)+"_threads256vs512",0,0,reset,[&](int b) {
      launch(b!=0);
      return hipSuccess;
    });
  }
};
}  // namespace gdp_bench
