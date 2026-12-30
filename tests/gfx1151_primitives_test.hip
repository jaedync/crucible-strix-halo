// Build with make build/tests/gfx1151_primitives_test. Run on gfx1151 with wave32.
#include "../engine/gfx1151/cache_hints.h"
#include "../engine/gfx1151/dual_dot.h"
#include "../engine/gfx1151/wht128_dpp.h"
#include "../engine/gfx1151/common.h"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace crucible;
constexpr int kWaves = 64;
constexpr int kThreads = kWaves * 32;

struct Result {
  float dpp[4], mov[4], shuffle[4];
  float dot[2], reference[2];
  uint32_t errors;
};

__global__ void Probe(const uint32_t* words, Result* output) {
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = id & 31;
  const auto rs = StreamRsrc(words, kThreads * 16);
  const auto cached = LoadB128<kCacheDefault>(rs, id * 16, 0);
  const auto streamed = LoadB128<kCacheDlc>(rs, lane * 16, (id - lane) * 16);
  const auto past = LoadB128<kCacheDlc>(rs, (kThreads + id) * 16, 0);
  const auto single = LoadB128<kCacheStream>(rs, lane * 16, (id - lane) * 16);
  const auto single_past = LoadB128<kCacheStream>(rs, (kThreads + id) * 16, 0);
  const uint4 nt = LoadNT(words + 4 * id);
  const uint32_t nt_words[] = {nt.x, nt.y, nt.z, nt.w};
  Result r{};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto x = words[4 * id + i];
    r.errors += cached[i] != x || streamed[i] != x || nt_words[i] != x || past[i] != 0;
    r.errors += single[i] != x || single_past[i] != 0;
    r.dpp[i] = r.mov[i] = r.shuffle[i] = __uint_as_float(x);
  }
  Wht128Dpp(r.dpp);
  Wht128Lane(r.mov, lane);
  Wht128(r.shuffle);
  __half2 w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w[i] = __floats2half2_rn(r.shuffle[i], r.shuffle[3 - i]);
  const __half2 a = __floats2half2_rn(0.03125f, 1.25f);
  const __half2 b = __floats2half2_rn(-0.5f, 0.75f);
  r.dot[0] = 1.f;
  r.dot[1] = -3.f;
  DualDot2(w, a, b, r.dot[0], r.dot[1]);
  r.reference[0] = Dot2(w[1], b, Dot2(w[0], a, 1.f));
  r.reference[1] = Dot2(w[3], b, Dot2(w[2], a, -3.f));
  output[id] = r;
}

void Hadamard(float* data) {
  for (int step = 1; step < 128; step *= 2) {
    for (int i = 0; i < 128; ++i) {
      if (i & step) continue;
      const float a = data[i], b = data[i + step];
      data[i] = a + b;
      data[i + step] = a - b;
    }
  }
}

bool Same(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }
}  // namespace

int main() {
  std::mt19937 rng(1151);
  std::vector<float> input(4 * kThreads);
  for (auto& x : input) x = std::uniform_real_distribution<float>(-8.f, 8.f)(rng);
  for (int i = 0; i < 128; ++i) input[i] = (i & 1) ? -0.f : 0.f;
  uint32_t* words;
  Result* results;
  std::vector<Result> host(kThreads);
  HIP_OK(hipMalloc(&words, input.size() * sizeof(float)));
  HIP_OK(hipMalloc(&results, kThreads * sizeof(Result)));
  HIP_OK(hipMemcpy(words, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
  hipLaunchKernelGGL(Probe, dim3(kThreads / 256), dim3(256), 0, nullptr, words, results);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpy(host.data(), results, kThreads * sizeof(Result), hipMemcpyDeviceToHost));
  HIP_OK(hipFree(results));
  HIP_OK(hipFree(words));
  for (int wave = 0; wave < kWaves; ++wave) Hadamard(input.data() + wave * 128);
  int errors = 0;
  for (int id = 0; id < kThreads; ++id) {
    const auto& r = host[id];
    errors += r.errors;
    for (int i = 0; i < 4; ++i) {
      const float value = input[4 * id + i];
      errors += !Same(r.dpp[i], value) || !Same(r.mov[i], value) || !Same(r.shuffle[i], value);
    }
    for (int i = 0; i < 2; ++i) errors += !Same(r.dot[i], r.reference[i]);
  }
  std::printf("gfx1151: %d waves, %d mismatches\n", kWaves, errors);
  return errors != 0;
}
