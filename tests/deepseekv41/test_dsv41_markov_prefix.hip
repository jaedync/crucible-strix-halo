// Compare the surviving proposal against the native FP16 projection and full argmax.
#include "../../engine/model/deepseekv41/markov_prefix.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

using namespace crucible::deepseekv41;

int main() {
  constexpr int width = 129280, rank = 256;
  std::mt19937 gen(691);
  std::uniform_real_distribution<float> dist(-.5f, .5f);
  std::vector<__half> weights(width * rank);
  std::vector<float> x(rank), logits(width);
  for (auto& v : weights) v = __float2half(dist(gen));
  Dsv41DeviceArena arena(size_t{80} << 20);
  auto* w = arena.UploadVector(weights);
  auto* in = arena.UploadVector(x);
  auto* bias = arena.UploadVector(logits);
  auto* scores = arena.UploadVector(logits);
  auto* confidence = arena.UploadVector(std::vector<float>(5, 1));
  auto* ids = arena.UploadVector(std::vector<int>(2));
  for (int trial = 0; trial < 24; ++trial) {
    for (auto& v : x) v = trial == 0 ? 0.f : dist(gen);
    for (auto& v : logits) v = dist(gen);
    if (trial == 0) logits[171] = logits.back() = 10;
    HIP_OK(hipMemcpy(in, x.data(), rank * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(scores, logits.data(), width * sizeof(float), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(Dsv41DenseLinearF16TiledKernel<1>, dim3(width / 2), dim3(64), 0, nullptr,
                       in, w, 1, rank, width, 0, bias);
    hipLaunchKernelGGL(Dsv41AddBiasArgmaxKernel, dim3(1), dim3(256), 0, nullptr, scores, bias, width, ids);
    HIP_OK(hipMemcpy(scores, logits.data(), width * sizeof(float), hipMemcpyHostToDevice));
    std::vector<float> conf(5, .5f);
    if (trial % 3 == 1) conf[trial % 5] = .499f;
    if (trial % 3 == 2) conf[0] = NAN;
    HIP_OK(hipMemcpy(confidence, conf.data(), conf.size() * sizeof(float), hipMemcpyHostToDevice));
    RunMarkovPrefix(in, w, scores, width, confidence, 4, bias, ids + 1, nullptr);
    int result[2];
    HIP_OK(hipMemcpy(result, ids, sizeof(result), hipMemcpyDeviceToHost));
    if (trial == 0) assert(result[0] == 171);
    assert(result[1] == (trial % 3 ? 0 : result[0]));
  }
  std::puts("PASS: DSpark confidence prefix and exact Markov winner");
}
