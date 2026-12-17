// Standalone gfx1151 parity checks. Run once per CRUCIBLE_EXACT value in separate processes.
#include "../../engine/model/glm5next/gpu_exl3_kernels.h"
#include "../../engine/model/glm5next/gpu_mla_dsa_kernels.h"
#include "../../engine/model/inkling2/gpu_forward.h"
#include "dsa_iu4.h"
#include "dsa_oracle.h"

#include <algorithm>
#include <bit>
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
  auto* k_lin = input(n * width);
  auto* v_lin = input(n * width);
  auto* wk = input(width);
  auto* wv = input(width);
  HIP_OK(hipMemset(pk, 0, n * pitch * sizeof(float)));
  HIP_OK(hipMemset(pv, 0, n * pitch * sizeof(float)));
  for (bool pad : {false, true}) {
    ink::InklingKvConvClipKernel<<<dim3(kv, n), 256>>>(k_lin, v_lin, nullptr, nullptr, wk, nullptr, wv, nullptr,
        nullptr, nullptr, pad ? pk : ck, pad ? pv : cv, n, pos, nullptr, kv, dim, qd, 1, window, false, true,
        22.627417f, 1e-6f, true, nullptr, nullptr, pad ? pitch : 0);
  }
  for (auto [dense, padded] : {std::pair{ck, pk}, std::pair{cv, pv}}) {
    const auto x = Read(dense, n * width), y = Read(padded, n * pitch);
    for (int t = 0; t < n; ++t) {
      Require(std::memcmp(&x[t * width], &y[t * pitch], width * sizeof(float)) == 0, "SWA physical row");
      for (int j = width; j < pitch; ++j) Require(y[t * pitch + j] == 0, "SWA padding");
    }
  }
  for (bool flash : {false, true}) {
    HIP_OK(hipMemset(a, 0xff, n * qd * sizeof(float)));
    HIP_OK(hipMemset(b, 0xff, n * qd * sizeof(float)));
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
  for (int cap : {32, window}) {
    HIP_OK(hipMemset(a, 0, 2 * window * width * sizeof(float)));
    HIP_OK(hipMemset(b, 0, 2 * window * width * sizeof(float)));
    const int keep = std::min(cap, n);
    ink::InklingCommitSwaChunkKernel<<<dim3(width / 256, keep), 256>>>(ck, cv, a, a + window * width,
        pos, nullptr, n - keep, keep, width, cap);
    ink::InklingCommitSwaChunkKernel<<<dim3(width / 256, keep), 256>>>(pk, pv, b, b + window * width,
        pos, nullptr, n - keep, keep, width, cap, pitch);
    Same(a, b, 2 * window * width, "SWA ring commit");
  }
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

int Code(const glm::DsaPackedRow& row, int i) {
  const int nibble = (row.word[i / 8] >> (4 * (i % 8))) & 15;
  return nibble >= 8 ? nibble - 16 : nibble;
}

float PackedScore(const glm::DsaPackedRow* q, const glm::DsaPackedRow& k, const float* weights, float scale) {
  float sum[2]{};
  for (int h = 0; h < 32; ++h) {
    int dot = 0;
    for (int i = 0; i < 128; ++i) dot += Code(q[h], i) * Code(k, i);
    sum[h % 2] = std::fma(float(std::max(dot, 0)), weights[h], sum[h % 2]);
  }
  return (sum[0] + sum[1]) * scale;
}

float CheckPack(const glm::DsaPackedRow& packed, const uint16_t* input) {
  float x[128];
  for (int i = 0; i < 128; ++i) x[i] = std::bit_cast<float>(uint32_t(input[i]) << 16);
  for (int d = 1; d < 128; d *= 2) {
    for (int i = 0; i < 128; ++i) {
      if (i & d) continue;
      const float a = x[i], b = x[i + d];
      x[i] = a + b;
      x[i + d] = a - b;
    }
  }
  float peak = 0;
  for (float& v : x) {
    v *= crucible::kHadNorm;
    peak = std::max(peak, std::abs(v));
  }
  const float scale = peak / 7;
  for (int i = 0; i < 128; ++i) {
    const int expected = scale ? int(std::nearbyint(x[i] / scale)) : 0;
    Require(Code(packed, i) == expected, "signed WHT pack");
  }
  return scale;
}

constexpr int rows = 65, cols = 8192, pos = cols * 4 - rows - 1;
constexpr int pitch = glm::DsaScorePitch(cols), ids = 2052;

void CheckScreen(glm::DsaIu4View view, const std::vector<float>& queries, const std::vector<float>& weights,
                 const std::vector<uint16_t>& keys, const float* out) {
  auto scores = Read(out, rows * pitch);
  const auto qp = Read(view.q, rows * 32), kp = Read(view.k, cols);
  const auto qw = Read(view.qw, rows * 32), ks = Read(view.ks, cols);
  for (int c = 0; c < cols; ++c) Require(CheckPack(kp[c], &keys[c * 128]) == ks[c], "key scale");
  for (int h = 0; h < rows * 32; ++h) {
    uint16_t input[128];
    for (int j = 0; j < 128; ++j) input[j] = crucible::EmbedF32ToBf16Rne(queries[h * 128 + j]);
    Require(CheckPack(qp[h], input) / 64 * weights[h] == qw[h], "query scale");
  }
  for (int r = 0; r < rows; ++r) {
    const int live = (pos + r + 4) / 4;
    for (int c : {0, 1, 15, 16, 31, 32, 127, live - 1}) {
      const float ref = PackedScore(qp.data() + r * 32, kp[c], qw.data() + r * 32, ks[c]);
      Require(ref == scores[r * pitch + c], "iu4 integer oracle");
    }
    for (int c = 0; c < pitch; ++c) {
      const float value = scores[r * pitch + c];
      Require(std::isfinite(value) && (value == -123) == (c >= live), "iu4 causal guard");
    }
  }
}

void CheckSelection(DeviceArena& arena, const float* reference, const float* candidate) {
  const auto baseline = Read(reference, rows * pitch);
  const auto refined = Read(candidate, rows * pitch);
  auto* out = arena.UploadVector(std::vector<int>(rows * ids, -1));
  auto* counts = arena.UploadVector(std::vector<int>(rows));
  glm::Glm5NextDsaSelectPools4Kernel<<<rows, 256>>>(candidate, pitch, rows, pos, 2048, ids, out, counts);
  const auto sizes = Read(counts, rows), selected = Read(out, rows * ids);
  int hits = 0;
  for (int r = 0; r < rows; ++r) {
    const int visible = pos + r + 1;
    const auto a = glm5next_test::DsaOracle(&baseline[r * pitch], visible, 4, 2048, true);
    const auto b = glm5next_test::DsaOracle(&refined[r * pitch], visible, 4, 2048, true);
    Require(sizes[r] == int(b.size()) && std::equal(b.begin(), b.end(), selected.begin() + r * ids), "pool IDs");
    for (int i = 0; i < 2048; ++i) hits += std::binary_search(a.begin(), a.begin() + 2048, b[i]);
    int survivors = 0;
    for (int c = 0; c < visible / 4; ++c) {
      const float v = refined[r * pitch + c];
      if (v == -INFINITY) continue;
      Require(v == baseline[r * pitch + c], "BF16 refined score");
      ++survivors;
    }
    Require(survivors == glm::kDsaCandidates, "shortlist size");
    for (int c = (visible + 3) / 4; c < pitch; ++c) Require(refined[r * pitch + c] == -123, "score guard");
  }
  std::printf("IU4: 520 sampled dots at 0 ULP, BF16 rescore recall@2048 %.6f (%d/%d)\n",
              double(hits) / (rows * 2048), hits, rows * 2048);
  Require(hits >= 0.975 * rows * 2048, "GLM token recall below 0.975");
}

void Index(std::mt19937& rng) {
  DeviceArena arena(32 << 20);
  auto queries = Samples(rows * 32 * 128, rng), weights = Samples(rows * 32, rng);
  auto* q = arena.UploadVector(queries);
  auto* w = arena.UploadVector(weights);
  std::vector<uint16_t> keys(cols * 128);
  for (size_t i = 128; i < keys.size(); ++i) {
    float x = float(int(rng() % 2049) - 1024) / 1024;
    keys[i] = crucible::EmbedF32ToBf16Rne(i % 128 < 3 ? x * 8 : x);
  }
  auto* k = arena.UploadVector(keys);
  auto* reference = arena.UploadVector(std::vector<float>(rows * pitch, -123));
  auto* candidate = arena.UploadVector(std::vector<float>(rows * pitch, -123));
  auto* scratch = reinterpret_cast<float*>(arena.AllocBytes(glm::DsaIu4Floats(rows, cols) * sizeof(float)));
  glm::Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8><<<dim3(cols / 64, (rows + 7) / 8), 256>>>(
      q, w, k, rows, pos, 4, cols, pitch, reference);
  bool rejected = false;
  try {
    glm::LaunchDsaScores32(q, w, k, 1, 4, 4, 1, 1, candidate, scratch, nullptr);
  } catch (const std::invalid_argument&) { rejected = true; }
  Require(rejected, "short DSA row accepted");
  if (!crucible::NumericsExact()) {
    const glm::DsaIu4View view(scratch, rows, cols);
    glm::LaunchDsaScreen(view, q, w, k, rows, pos, cols, pitch, candidate, nullptr);
    CheckScreen(view, queries, weights, keys, candidate);
  }
  glm::LaunchDsaScores32(q, w, k, rows, pos, 4, cols, pitch, candidate, scratch, nullptr);
  if (crucible::NumericsExact()) Same(reference, candidate, rows * pitch, "exact BF16 dispatch");
  else CheckSelection(arena, reference, candidate);
}

// Low-amplitude differences can disappear after a rotation and quantization.
// A tied IU4 screen must not replace the production selector on this fixture.
void CheckCollision() {
  constexpr int pools = 4096, winners = pools - 512;
  DeviceArena arena(4 << 20);
  std::vector<float> q(32 * 128), w(32);
  for (int h = 0; h < 32; ++h) {
    q[128 * h] = 8;
    q[128 * h + 1] = -8;
    w[h] = h % 2 ? -0.5f : 1.0f;
  }
  std::vector<uint16_t> keys(pools * 128);
  for (int i = 0; i < pools * 128; ++i) {
    float x = i % 4 < 2 ? 1 : -1;
    if (i / 128 >= winners && i % 128 < 2) x += i % 2 ? -0.25f : 0.25f;
    keys[i] = crucible::EmbedF32ToBf16Rne(x);
  }
  auto* scores = arena.UploadVector(std::vector<float>(pools));
  glm::Glm5NextDsaScoreBlocksWmmaBf16BatchedKernel<8><<<pools / 64, 256>>>(arena.UploadVector(q), arena.UploadVector(w),
      arena.UploadVector(keys), 1, pools * 4 - 1, 4, pools, pools, scores);
  const auto ref = Read(scores, pools);
  const auto expected = glm5next_test::DsaOracle(ref.data(), pools * 4, 4, 2048, true);
  auto* checked = arena.UploadVector(std::vector<float>(pools));
  auto* scratch = reinterpret_cast<float*>(arena.AllocBytes(glm::DsaIu4Floats(1, pools) * sizeof(float)));
  glm::LaunchDsaScores32(arena.UploadVector(q), arena.UploadVector(w), arena.UploadVector(keys), 1,
                         pools * 4 - 1, 4, pools, pools, checked, scratch, nullptr);
  Require(expected.front() == winners * 4 && expected.back() == pools * 4 - 1, "low-margin BF16 ranking");
  if (crucible::NumericsExact()) {
    Same(scores, checked, pools, "low-margin exact dispatch");
  } else {
    const auto screened = Read(checked, pools);
    const auto actual = glm5next_test::DsaOracle(screened.data(), pools * 4, 4, 2048, true);
    Require(actual.back() < expected.front(), "expected disjoint rankings for the IU4 collision");
    std::puts("IU4 collision reproduced: 0/2048. Production keeps BF16.");
  }
}

}  // namespace

int main() try {
  std::printf("exact_mode=%d\n", int(crucible::NumericsExact()));
  std::mt19937 rng(452);
  Swa(rng);
  Scores(rng);
  CheckCollision();
  Index(rng);
  Decode(rng);
  for (int rows : {1, 15, 16, 17, 31, 32}) MoeDown(rows, rng);
  HIP_OK(hipDeviceSynchronize());
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "FAIL: %s\n", e.what());
  return 1;
}
