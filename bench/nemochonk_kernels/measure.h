// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../tests/nemochonk/kernel_fixture.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <string>

namespace measure {
namespace fs = std::filesystem;

static __global__ void Flush(uint4* data) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  uint4 x = data[i];
  data[i] = make_uint4(x.w+1,x.x+3,x.y+5,x.z+7);
}

static double Read(const fs::path& p, double units) {
  double raw;
  if (!(std::ifstream(p) >> raw)) {
    std::fprintf(stderr,"Cannot read telemetry: %s\n",p.c_str());
    std::exit(1);
  }
  return raw / units;
}

struct Timer {
  static constexpr int kWords = (64<<20)/sizeof(uint4);
  fixture::Buffer<uint4> data{kWords};
  hipEvent_t start, end;
  fs::path gpu;
  hipStream_t stream;
  explicit Timer(hipStream_t s=nullptr) : stream(s) {
    for (auto& hw : fs::directory_iterator("/sys/class/hwmon")) {
      std::string name;
      if (std::ifstream(hw.path()/"name") >> name && name=="amdgpu") gpu=hw.path();
    }
    if (gpu.empty()) { std::fprintf(stderr,"Missing amdgpu telemetry\n"); std::exit(1); }
    NK_CHECK(hipEventCreate(&start));
    NK_CHECK(hipEventCreate(&end));
    NK_CHECK(hipMemset(data.ptr,0,kWords*sizeof(uint4)));
  }
  ~Timer() { NK_CHECK(hipEventDestroy(end)); NK_CHECK(hipEventDestroy(start)); }

  template<class Launch> float Time(Launch launch) {
    Flush<<<kWords/256,256,0,stream>>>(data.ptr);
    NK_CHECK(hipGetLastError());
    NK_CHECK(hipEventRecord(start,stream));
    NK_CHECK(launch());
    NK_CHECK(hipEventRecord(end,stream));
    NK_CHECK(hipEventSynchronize(end));
    float ms;
    NK_CHECK(hipEventElapsedTime(&ms,start,end));
    if (!(ms>0)) { std::fprintf(stderr,"Invalid event interval\n"); std::exit(1); }
    return ms;
  }

  // Four ABBA blocks give eight adjacent pairs, four in each order.
  template<class Launch> void Compare(std::string name, double bytes, double flops, Launch launch) {
    Compare(name,bytes,flops,[]{},launch);
  }

  template<class Reset, class Launch>
  void Compare(std::string name, double bytes, double flops, Reset reset, Launch launch) {
    for (int i=0;i<4;++i) { reset(); NK_CHECK(launch(i%2)); }
    NK_CHECK(hipStreamSynchronize(stream));
    std::array<float,8> times[2];
    for (int pair=0;pair<8;++pair) for (int side=0;side<2;++side) {
      const int arm = (pair&1)^side;
      reset();
      const float ms = Time([&]{return launch(arm);});
      times[arm][pair] = ms;
      std::printf("sample %s %d %c ms=%.6f MHz=%.0f W=%.2f\n",name.c_str(),pair,'A'+arm,ms,
                  Read(gpu/"freq1_input",1e6),Read(gpu/"power1_average",1e6));
    }
    for (int arm=0;arm<2;++arm) {
      auto& a = times[arm];
      std::sort(a.begin(),a.end());
      double ms = (a[3]+a[4])*.5;
      std::printf("median %s %c ms=%.6f GB/s=%.3f TFLOPS=%.3f\n",name.c_str(),'A'+arm,ms,
                  bytes/(1e6*ms),flops/(1e9*ms));
    }
  }
};
}  // namespace measure
