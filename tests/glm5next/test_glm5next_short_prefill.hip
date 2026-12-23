// Short GLM-5.3 prefill passes: the pipelined kernels give the bits of the plain kernels.
// - Glm5NextMoeShortBody against Glm5NextMoeWindowBody, for 1 to 32 rows of a routed expert.
// - Glm5NextExl3PrefillK6PipelineKernel against Glm5NextExl3PrefillK6Out128W4Kernel, for 1 to 511 rows,
//   with a bias, a row stride and FP16 output.
#ifndef MODULAR_BUILD
#define MODULAR_BUILD 1
#endif
#ifndef MODULAR_SKIP_SHARED_GLOBALS
#define MODULAR_SKIP_SHARED_GLOBALS 1
#endif
#include "../../engine/model/glm5next/gpu_exl3_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace {
using namespace crucible::glm5next;

template <int K, int RM, bool Short>
__global__ void __launch_bounds__(128) ExpertKernel(const uint32_t* tiles, const __half* x, const __half* svh,
                                                    __half* y, int in_dim, int out_dim, int rows) {
  __shared__ float stage[16 * 128];
  const int b0 = static_cast<int>(blockIdx.x) * 8;
  auto* ws = reinterpret_cast<uint32_t*>(stage);
  crucible::GemmF8 acc[2 * RM];
  if constexpr (Short) Glm5NextMoeShortBody<K, RM, 4>(tiles, x, in_dim, out_dim, rows, 0, b0, ws, acc);
  else Glm5NextMoeWindowBody<K, RM, RM>(tiles, x, in_dim, out_dim, rows, 0, b0, ws, acc);
  Glm5NextStoreFused128<RM, true, 4>(acc, svh, nullptr, y, out_dim, rows, 0, b0, stage);
}

void Check(hipError_t status, int line) {
  if (status == hipSuccess) return;
  std::fprintf(stderr, "HIP %s at line %d\n", hipGetErrorString(status), line);
  std::exit(1);
}
#define CHECK_HIP(x) Check((x), __LINE__)

template <class T>
struct Buffer {
  T* ptr = nullptr;
  size_t count;
  explicit Buffer(size_t n) : count(n) {
    CHECK_HIP(hipMalloc(&ptr, n * sizeof(T)));
    Clear();
  }
  explicit Buffer(const std::vector<T>& v) : Buffer(v.size()) {
    CHECK_HIP(hipMemcpy(ptr, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  }
  ~Buffer() { (void)hipFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Clear() { CHECK_HIP(hipMemset(ptr, 0x5a, count * sizeof(T))); }
  std::vector<unsigned char> Bytes() const {
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<unsigned char> out(count * sizeof(T));
    CHECK_HIP(hipMemcpy(out.data(), ptr, out.size(), hipMemcpyDeviceToHost));
    return out;
  }
};

constexpr int kIn = 1024, kOut = 384;
int cases = 0, failures = 0;

void Compare(const char* name, int k, int rows, const std::vector<unsigned char>& want,
             const std::vector<unsigned char>& got) {
  ++cases;
  if (want == got) return;
  ++failures;
  std::printf("FAIL %s K=%d rows=%d\n", name, k, rows);
}

struct Input {
  Buffer<uint32_t> tiles;
  Buffer<__half> x, svh;
  Buffer<float> bias;
};
Input MakeInput(int words, int rows, std::mt19937& rng) {
  std::vector<uint32_t> tiles(size_t(kIn / 16) * (kOut / 16) * words);
  for (auto& w : tiles) w = uint32_t(rng());
  std::uniform_real_distribution<float> value(-3.0f, 3.0f);
  std::vector<__half> x(size_t(rows) * kIn), svh(kOut);
  std::vector<float> bias(kOut);
  // Mixed magnitudes and exact zeros make a change of the accumulation order visible.
  for (auto& v : x) v = __float2half(rng() % 11 ? value(rng) * std::ldexp(1.0f, int(rng() % 9) - 6) : 0.0f);
  for (auto& v : svh) v = __float2half(value(rng));
  for (auto& v : bias) v = value(rng);
  return {Buffer<uint32_t>(tiles), Buffer<__half>(x), Buffer<__half>(svh), Buffer<float>(bias)};
}

template <int K, int RM>
void Experts(std::mt19937& rng) {
  for (int rows = 16 * RM - 15; rows <= 16 * RM; rows += RM == 1 ? 3 : 5) {
    const Input in = MakeInput(crucible::TileDwords(K), rows, rng);
    Buffer<__half> want(size_t(rows) * kOut), got(size_t(rows) * kOut);
    const dim3 grid(kOut / 128);
    hipLaunchKernelGGL((ExpertKernel<K, RM, false>), grid, dim3(128), 0, nullptr, in.tiles.ptr, in.x.ptr, in.svh.ptr,
                       want.ptr, kIn, kOut, rows);
    hipLaunchKernelGGL((ExpertKernel<K, RM, true>), grid, dim3(128), 0, nullptr, in.tiles.ptr, in.x.ptr, in.svh.ptr,
                       got.ptr, kIn, kOut, rows);
    CHECK_HIP(hipGetLastError());
    Compare("expert", K, rows, want.Bytes(), got.Bytes());
  }
}

template <int RowSpan, bool HalfOut>
void Projection(int rows, bool biased, std::mt19937& rng) {
  const Input in = MakeInput(48, rows, rng);
  constexpr int stride = kOut + 128;
  using Out = std::conditional_t<HalfOut, __half, float>;
  Buffer<Out> want(size_t(rows) * stride), got(size_t(rows) * stride);
  const float* bias = biased ? in.bias.ptr : nullptr;
  hipLaunchKernelGGL(Glm5NextExl3PrefillK6Out128W4Kernel<HalfOut>, dim3((rows + 127) / 128, kOut / 128), dim3(128), 0, nullptr,
                     in.tiles.ptr, in.x.ptr, in.svh.ptr, bias, want.ptr, kIn, kOut, stride, rows);
  hipLaunchKernelGGL((Glm5NextExl3PrefillK6PipelineKernel<RowSpan, HalfOut>),
                     dim3((rows + RowSpan - 1) / RowSpan, kOut / 128), dim3(256), 0, nullptr, in.tiles.ptr, in.x.ptr,
                     in.svh.ptr, bias, got.ptr, kIn, kOut, stride, rows);
  CHECK_HIP(hipGetLastError());
  Compare(HalfOut ? "projection fp16" : "projection fp32", 6, rows, want.Bytes(), got.Bytes());
}
}  // namespace

int main() {
  std::mt19937 rng(20261222);
  Experts<2, 1>(rng), Experts<2, 2>(rng), Experts<3, 1>(rng), Experts<3, 2>(rng), Experts<4, 1>(rng);
  Experts<4, 2>(rng), Experts<25, 1>(rng), Experts<25, 2>(rng), Experts<35, 1>(rng), Experts<35, 2>(rng);
  for (const int rows : {1, 15, 16, 17, 31, 33, 47, 64}) {
    for (const bool biased : {false, true}) {
      Projection<64, false>(rows, biased, rng);
      Projection<64, true>(rows, biased, rng);
    }
  }
  for (const int rows : {65, 100, 128, 129, 161, 200, 256, 300, 511}) {
    for (const bool biased : {false, true}) {
      Projection<128, false>(rows, biased, rng);
      Projection<128, true>(rows, biased, rng);
    }
  }
  std::printf("%s: %d cases, %d failures\n", failures ? "FAIL" : "PASS", cases, failures);
  return failures ? 1 : 0;
}
