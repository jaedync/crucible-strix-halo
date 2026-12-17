#include "../../engine/model/nemochonk/ops.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace crucible::nemochonk;
namespace {
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Vectors {
  float streams[3*kWidth], x[kWidth], out[kWidth], delta[kWidth];
  float router[kExperts], bias[kExperts], weights[kTop], experts[kTop*kLatent];
  uint16_t read[3], write[3], keep[3], gain[kWidth];
  int selected[kTop];
};

template<class V> void run(Vectors* a) {
  V::Read(a->x,a->streams,a->read,1,kWidth);
  V::Norm(a->out,a->x,a->gain,nullptr,1,kWidth);
  V::Add(a->delta,a->delta,a->out,kWidth,false);
  V::Write(a->streams,a->delta,a->write,a->keep,1,kWidth);
  V::Activate(a->delta,kWidth,true);
  V::Route(a->selected,a->weights,a->router,a->bias);
  V::Mix(a->x,a->experts,a->weights,kLatent);
  V::Norm(a->x,a->x,a->gain,nullptr,1,kLatent,true);
}

template<size_t N> void compare(const float (&cpu)[N], const float (&gpu)[N], const char* label) {
  float worst = 0;
  for (size_t i=0; i<N; ++i) {
    float error = std::abs(cpu[i]-gpu[i]);
    if (!(error <= 1.e-5f)) {
      std::fprintf(stderr,"%s[%zu]: CPU=%a, GPU=%a\n",label,i,cpu[i],gpu[i]);
      throw std::runtime_error("NemoChonk vector mismatch");
    }
    worst = std::max(worst,error);
  }
  std::printf("%s max_abs=%.9g\n",label,worst);
}
}  // namespace

int main() {
  Vectors expected{}, result{}, *gpu = nullptr;
  for (int i=0;i<kWidth;++i) {
    expected.streams[i] = i%2 ? 107.f/512 : 2.f;
    expected.gain[i] = 0x3f80;
    expected.delta[i] = i%3 ? 1.1484375f : -.25f;
  }
  for (int i=0;i<kExperts;++i) {
    expected.router[i] = (i%43-20)*.125f;
    expected.bias[i] = (i%7-3)*.0625f;
  }
  for (int i=0;i<kTop*kLatent;++i) expected.experts[i] = (i%127-64)*.015625f;
  check(hipMalloc(&gpu,sizeof(Vectors)));
  check(hipMemcpy(gpu,&expected,sizeof(Vectors),hipMemcpyHostToDevice));
  run<CpuOps>(&expected);
  run<GpuOps>(gpu);
  check(hipGetLastError());
  check(hipMemcpy(&result,gpu,sizeof(Vectors),hipMemcpyDeviceToHost));
  check(hipFree(gpu));
  if (!std::equal(expected.selected,expected.selected+kTop,result.selected)) return 1;
  compare(expected.out,result.out,"wide RMS");
  compare(expected.streams,result.streams,"retention");
  compare(expected.delta,result.delta,"activation");
  compare(expected.weights,result.weights,"routing");
  compare(expected.x,result.x,"latent RMS");
}
