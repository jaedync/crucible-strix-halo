// Standalone gfx1151 parity checks. Run once per CRUCIBLE_EXACT value in separate processes.
#include "../../engine/model/glm5next/gpu_exl3_kernels.h"
#include "../../engine/model/glm5next/gpu_mla_dsa_kernels.h"
#include "../../engine/model/inkling2/gpu_forward.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
namespace glm = crucible::glm5next;
namespace ink = crucible::inkling2;
using ink::DeviceArena;

void Require(bool ok, const char* name) {
  if (!ok) throw std::runtime_error(name);
}

std::vector<float> Samples(size_t n, std::mt19937& rng) {
  std::vector<float> x(n);
  for (float& v : x) v = float(int(rng() % 2049) - 1024) / 1024;
  return x;
}

template <typename T>
std::vector<T> Read(const T* device, size_t n) {
  std::vector<T> host(n);
  HIP_OK(hipGetLastError());
  HIP_OK(hipMemcpy(host.data(), device, n * sizeof(T), hipMemcpyDeviceToHost));
  return host;
}

void Same(const float* a, const float* b, size_t n, const char* name) {
  const auto x = Read(a, n), y = Read(b, n);
  Require(std::any_of(x.begin(), x.end(), [](float f) { return f != 0; }), "empty output");
  Require(std::all_of(x.begin(), x.end(), [](float f) { return std::isfinite(f); }), "nonfinite output");
  Require(std::memcmp(x.data(), y.data(), n * sizeof(float)) == 0, name);
  std::printf("%s: %zu values match bitwise\n", name, n);
}

void Swa(std::mt19937& rng) {
  constexpr int n = 65, heads = 24, kv = 8, dim = 128, width = kv * dim, qd = heads * dim;
  constexpr int window = 128, pos = 117, pitch = ink::SwaChunkPitch(width, n, n * 1152);
  static_assert(pitch == width + 64);
  DeviceArena arena(16 << 20);
  auto input = [&](size_t count) { return arena.UploadVector(Samples(count, rng)); };
  auto* q = input(n * qd);
  auto* gate = input(n * qd);
  auto* bias = input(n * heads * window);
  auto* proj = input(16 * window);
  auto* sinks = input(n * heads);
  auto* k = input(window * width);
  auto* v = input(window * width);
  auto* ck = input(n * width);
  auto* cv = input(n * width);
  auto* pk = input(n * pitch);
  auto* pv = input(n * pitch);
  auto* a = input(n * qd);
  auto* b = input(n * qd);
  for (auto [dst, src] : {std::pair{pk, ck}, std::pair{pv, cv}}) {
    HIP_OK(hipMemcpy2D(dst, pitch * 4, src, width * 4, width * 4, n, hipMemcpyDeviceToDevice));
  }
  for (bool flash : {false, true}) {
    for (bool pad : {false, true}) {
      const int stride = pad ? pitch : width;
      if (flash) {
        ink::LaunchInklingAttnFlashT<ink::kFlashRounded>(q, k, v, pad ? pk : ck, pad ? pv : cv, bias, proj,
            sinks, gate, n, pos, heads, kv, window, window, window, false, true, pad ? b : a, nullptr, stride);
      } else {
        ink::InklingAttnPrefillWmmaKernel<<<dim3(heads, (n + 15) / 16), 128>>>(q, k, v, pad ? pk : ck, pad ? pv : cv,
            bias, sinks, gate, n, pos, heads, kv, window, window, window, false, true, pad ? b : a, stride);
      }
    }
    Same(a, b, n * qd, flash ? "SWA flash" : "SWA WMMA");
  }
  a = input(2 * window * width);
  b = input(2 * window * width);
  HIP_OK(hipMemset(a, 0, 2 * window * width * sizeof(float)));
  HIP_OK(hipMemset(b, 0, 2 * window * width * sizeof(float)));
  ink::InklingCommitSwaChunkKernel<<<dim3(width / 256, n), 256>>>(ck, cv, a, a + window * width,
      pos, nullptr, 0, n, width, window);
  ink::InklingCommitSwaChunkKernel<<<dim3(width / 256, n), 256>>>(pk, pv, b, b + window * width,
      pos, nullptr, 0, n, width, window, pitch);
  Same(a, b, 2 * window * width, "SWA ring commit");
}

void Decode(std::mt19937& rng) {
  constexpr int width = 2304, experts = 128;
  DeviceArena arena(4 << 20);
  auto* x = arena.UploadVector(Samples(width, rng));
  std::vector<uint16_t> weights(width * experts);
  for (auto& v : weights) v = crucible::EmbedF32ToBf16Rne(float(int(rng() % 65) - 32) / 512);
  auto* w = arena.UploadVector(weights);
  auto* ref = arena.UploadVector(std::vector<float>(experts));
  auto* got = arena.UploadVector(std::vector<float>(experts));
  ink::InklingRouterScoresFastBf16Kernel<1, false><<<experts, 128>>>(x, w, 1, width, experts, ref);
  ink::InklingRouterScoresFastBf16Kernel<1, true><<<experts, 128>>>(x, w, 1, width, experts, got);
  Same(ref, got, experts, "Inkling router");

  constexpr int in = 1024, out = 512;
  std::vector<uint32_t> tiles(in * out * 6 / 32);
  for (auto& t : tiles) t = rng();
  auto* wt = arena.UploadVector(tiles);
  auto* scale = arena.UploadVector(std::vector<__half>(in, __float2half(0.0625f)));
  auto* xh = arena.UploadVector(std::vector<__half>(in));
  glm::Glm5NextExl3InDirectKernel<<<1, 256>>>(x, scale, xh, 1, in);
  auto* a = arena.UploadVector(std::vector<float>(out));
  auto* b = arena.UploadVector(std::vector<float>(out));
  glm::Glm5NextExl3StagB128K6Kernel<1, false><<<out / 128, 256, in * 2>>>(wt, scale, nullptr, xh, nullptr,
      nullptr, a, in, out, out, 1);
  glm::Glm5NextExl3StagB128K6Kernel<1, true><<<out / 128, 256, in * 2>>>(wt, scale, nullptr, xh, nullptr,
      nullptr, b, in, out, out, 1);
  Same(a, b, out, "GLM K6 decode");
}

void MoeDown(int rows, std::mt19937& rng) {
  constexpr int in = 1152, out = 128;
  DeviceArena arena(8 << 20);
  auto* x = arena.UploadVector(Samples(rows * in, rng));
  std::vector<uint32_t> tiles(in * out * 4 / 32);
  for (auto& t : tiles) t = rng();
  auto* wt = arena.UploadVector(tiles);
  auto* s = arena.UploadVector(std::vector<__half>(in, __float2half(0.25f)));
  auto* xh = arena.UploadVector(std::vector<__half>(rows * in));
  ink::DeviceExl3Expert e{};
  e.down = {in, out, 4, wt, s, s};
  auto* expert = arena.UploadVector(std::vector{e});
  auto* tasks = arena.UploadVector(std::vector{ink::ExpertGroup{0, 0, rows}});
  auto* a = arena.UploadVector(std::vector<float>(rows * out));
  auto* b = arena.UploadVector(std::vector<float>(rows * out));
  ink::LaunchExl3Wmma32Routed(expert, x, a, rows, in, out, true, tasks, 1, nullptr);
  ink::LaunchExl3Wmma128Routed(expert, x, b, xh, rows, in, out, true, tasks, 1, nullptr);
  Same(a, b, rows * out, "Inkling routed down");

  glm::Glm5NextDeviceExpert ge{};
  ge.down = {in, out, 4, wt, s, s};
  auto* g = arena.UploadVector(std::vector{ge});
  auto* task = arena.UploadVector(std::vector{glm::Glm5NextMoeWmmaTask{0, 0, rows, 0, 0}});
  auto* count = arena.UploadVector(std::vector<int>{1});
  auto* y = arena.UploadVector(std::vector<__half>(rows * out));
  glm::Glm5NextExl3InPackedKernel<<<(rows * (in / 128) + 7) / 8, 256>>>(x, s, xh, rows, in);
  glm::Glm5NextMoeGroupedWmmaInt4W64Kernel<4><<<1, 128>>>(g, task, count, xh, y, in, out, 2);
  const auto ref = Read(a, rows * out);
  const auto got = Read(y, rows * out);
  for (size_t j = 0; j < got.size(); ++j) {
    const __half rounded = __float2half(ref[j]);
    Require(std::memcmp(&rounded, &got[j], sizeof(rounded)) == 0, "GLM routed down");
  }
  std::printf("GLM routed down: %zu values match at FP16\n", got.size());
}

void Scores(std::mt19937& rng) {
  constexpr int rows = 11, cols = 1024, pitch = glm::DsaScorePitch(cols), pos = cols * 4 - rows;
  DeviceArena arena(2 << 20);
  auto* q = arena.UploadVector(Samples(rows * 32 * 128, rng));
  auto* w = arena.UploadVector(Samples(rows * 32, rng));
  std::vector<uint16_t> keys(cols * 128);
  for (auto& x : keys) x = crucible::EmbedF32ToBf16Rne(float(int(rng() % 101) - 50) / 32);
  auto* k = arena.UploadVector(keys);
  auto* a = arena.UploadVector(std::vector<float>(rows * cols, -123));
  auto* b = arena.UploadVector(std::vector<float>(rows * pitch, -123));
  auto score = [&](float* out, int stride) {
    if (crucible::NumericsExact()) {
      glm::Glm5NextDsaScoreBlocksBatchBf16Kernel<<<cols, 256>>>(q, w, k, rows, pos, 4, cols, stride, 32, 128, out);
    } else {
      glm::Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8><<<dim3(cols / 64, 2), 256>>>(q, w, k, rows, pos, 4,
          cols, stride, out);
    }
  };
  score(a, cols);
  score(b, pitch);
  auto x = Read(a, rows * cols), y = Read(b, rows * pitch);
  for (int t = 0; t < rows; ++t) {
    const int live = (pos + t + 4) / 4;
    Require(std::memcmp(&x[t * cols], &y[t * pitch], cols * sizeof(float)) == 0, "score pitch");
    for (int c = 0; c < pitch; ++c) {
      const float s = y[t * pitch + c];
      Require(std::isfinite(s) && (s == -123) == (c >= live), "causal score bounds");
    }
  }
  std::puts("DSA score pitch: causal rows and guards match");
}

}  // namespace

int main() try {
  std::printf("exact_mode=%d\n", int(crucible::NumericsExact()));
  std::mt19937 rng(452);
  Swa(rng);
  Scores(rng);
  Decode(rng);
  for (int rows : {1, 15, 16, 17, 31, 32}) MoeDown(rows, rng);
  HIP_OK(hipDeviceSynchronize());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
