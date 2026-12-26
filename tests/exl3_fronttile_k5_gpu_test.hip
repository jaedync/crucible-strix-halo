// SPDX-License-Identifier: Apache-2.0
// hipcc -std=c++20 -O3 --offload-arch=gfx1151 tests/exl3_fronttile_k5_gpu_test.hip -o parity
#include "../bench/prefill_common.h"
#include "../engine/exl3/host_exl3.h"
#include "../engine/model/nemochonk/trunk_device.h"

using namespace crucible;
using namespace prefill_bench;

struct Store {
  float* y;
  int stride;
  __device__ void operator()(int r, int c, float x) const { y[r * stride + c] = x; }
};

// Compare all eight half values per lane before any rounding from the dot products.
template<int K>
__global__ void CheckLane(const uint32_t* tiles, uint16_t* values) {
  constexpr int T = TileDwords(K);
  const int lane = threadIdx.x;
  const LaneWindow<K> win(lane);
  const auto* t = tiles + blockIdx.x * T;
  __half2 p[4];
  DecodeLane<K, kMulTrue16, kCbMul1>(t[win.d0], t[(win.d0 + 1) % T], t[(win.d0 + 2) % T], win.shift, p);
  for (int i = 0; i < 4; ++i) {
    int pos = blockIdx.x * 256 + lane * 8 + 2 * i;
    values[pos] = __half_as_ushort(__low2half(p[i]));
    values[pos + 1] = __half_as_ushort(__high2half(p[i]));
  }
}

template<int K>
static bool Check(int inputs, int splits, int rows) {
  constexpr int outputs = 256, T = TileDwords(K);
  const int A = inputs / 16, B = outputs / 16;
  std::mt19937 rng(123 + inputs + K);
  std::vector<uint32_t> raw(A * B * T), engine(raw.size()), front(raw.size());
  for (auto& word : raw) word = rng();
  auto* bytes = reinterpret_cast<const uint8_t*>(raw.data());
  exl3_host::RepackTrellisToCrucible(bytes, inputs, outputs, K, engine.data());
  exl3_host::RepackTrellisToFront(bytes, inputs, outputs, K, splits, front.data());
  Buffer<uint32_t> w(front);
  if (rows == 1) {
    Buffer<uint16_t> values(A * B * 256);
    CheckLane<K><<<A * B, 32>>>(w.p, values.p);
    HIP_OK(hipGetLastError());
    auto decoded = values.Get();
    for (int tile = 0; tile < A * B; ++tile) {
      const auto* t = front.data() + tile * T;
      for (int lane = 0; lane < 32; ++lane) {
        LaneWindow<K> win(lane);
        uint32_t states[8];
        LaneStates<K>(t[win.d0], t[(win.d0 + 1) % T], t[(win.d0 + 2) % T], win.shift, states);
        for (int i = 0; i < 8; ++i)
          if (decoded[tile * 256 + lane * 8 + i] != exl3_host::F32ToHalfBits(exl3_host::DecodeMul1State(states[i])))
            return false;
      }
    }
  }
  auto src = Random(rows * inputs, 0.5f, 17);
  auto su = Half(Random(inputs, 0.5f, 18)), sv = Half(Random(outputs, 0.5f, 19));
  std::vector<uint16_t> u(inputs), v(outputs);
  std::memcpy(u.data(), su.data(), inputs * 2);
  std::memcpy(v.data(), sv.data(), outputs * 2);
  std::vector<float> oracle(rows * outputs);
  for (int r = 0; r < rows; ++r)
    exl3_host::HostMul1MatVec(engine.data(), u.data(), v.data(), nullptr, src.data() + r * inputs,
                             inputs, outputs, K, oracle.data() + r * outputs);
  Buffer<__half> du(su), dv(sv), xh(rows * inputs);
  Buffer<float> x(src), partial(rows * splits * outputs), y(rows * outputs);
  Buffer<unsigned> done(outputs / 128);
  LinJob j{w.p, du.p, dv.p, x.p, xh.p, partial.p, nullptr, nullptr, done.p, 0,
           inputs, outputs, K, splits, rows, inputs, outputs, kEpiStore};
  std::vector<float> first;
  for (int rep = 0; rep < 4; ++rep) {
    partial.Nan();
    xh.Nan();
    y.Nan();
    lin_fused::Apply(j, Store{y.p, outputs});
    auto result = y.Get();
    if (!rep) {
      auto err = Compare(result, oracle);
      std::printf("K=%s R=%d I=%d S=%d rel_l2=%.4g\n", KName(K).c_str(), rows, inputs, splits, err.rel_l2);
      // One ULP at an FP16 WHT midpoint gave 1.527e-5 for I=1152, K=3.5, R=4 on gfx1151.
      if (!(err.rel_l2 < 2.5e-5)) return false;
      first = result;
    } else if (std::memcmp(result.data(), first.data(), result.size() * sizeof(float))) return false;
    for (auto count : done.Get()) if (count) return false;
  }
  return true;
}

template<int K>
static bool CheckBatchInvariance(int inputs, int splits) {
  constexpr int outputs = 256, T = TileDwords(K);
  const int A = inputs / 16, B = outputs / 16;
  std::mt19937 rng(777 + inputs + K);
  std::vector<uint32_t> raw(A * B * T), front(raw.size());
  for (auto& word : raw) word = rng();
  exl3_host::RepackTrellisToFront(reinterpret_cast<const uint8_t*>(raw.data()), inputs, outputs, K, splits, front.data());
  constexpr int max_rows = 193;
  auto src = Random(max_rows * inputs, 0.5f, 31);
  auto su = Half(Random(inputs, 0.5f, 32)), sv = Half(Random(outputs, 0.5f, 33));
  Buffer<uint32_t> w(front);
  Buffer<__half> du(su), dv(sv), xh(max_rows * inputs);
  Buffer<float> x(src), partial(32 * splits * outputs), y(max_rows * outputs);
  Buffer<unsigned> done(outputs / 128);
  // Decode and WMMA have separate reference values. Compare every row with
  // its own one-row launch, including rows assigned to a wave a second time.
  for (bool prefill : {false, true}) {
    const int limit = prefill ? max_rows : 8;
    LinJob j{w.p, du.p, dv.p, x.p, xh.p, partial.p, nullptr, nullptr, done.p, 0,
             inputs, outputs, K, splits, 1, inputs, outputs, kEpiStore};
    y.Nan();
    for (int r = 0; r < limit; ++r) {
      j.src = x.p + r * inputs;
      lin_fused::Apply(j, Store{y.p + r * outputs, outputs}, nullptr, prefill);
    }
    auto ref = y.Get();
    for (int i = 0; i < limit * outputs; ++i) if (!std::isfinite(ref[i])) return false;
    j.src = x.p;
    for (int rows = 2; rows <= limit; ++rows) {
      if (rows > 17 && rows != 127 && rows != 128 && rows != 129 && rows != 192 && rows != 193) continue;
      partial.Nan();
      xh.Nan();
      y.Nan();
      j.R = rows;
      lin_fused::Apply(j, Store{y.p, outputs}, nullptr, prefill);
      auto got = y.Get();
      for (int r = 0; r < rows; ++r) {
        if (std::memcmp(got.data() + r * outputs, ref.data() + r * outputs, outputs * sizeof(float))) {
          std::printf("batch mismatch K=%d R=%d I=%d S=%d row=%d prefill=%d\n", K, rows, inputs, splits, r, prefill);
          return false;
        }
      }
      for (auto count : done.Get()) if (count) return false;
    }
  }
  // Single-pass Split-K WMMA (R in [9..32], prefill=false): check row invariance across RM=1 and RM=2.
  {
    LinJob j{w.p, du.p, dv.p, x.p, xh.p, partial.p, nullptr, nullptr, done.p, 0,
             inputs, outputs, K, splits, 32, inputs, outputs, kEpiStore};
    partial.Nan();
    xh.Nan();
    y.Nan();
    lin_fused::Apply(j, Store{y.p, outputs}, nullptr, false);
    auto ref32 = y.Get();
    for (int i = 0; i < 32 * outputs; ++i) if (!std::isfinite(ref32[i])) return false;
    for (auto count : done.Get()) if (count) return false;
    for (int rows : {9, 12, 16, 17, 24, 31}) {
      partial.Nan();
      xh.Nan();
      y.Nan();
      j.R = rows;
      lin_fused::Apply(j, Store{y.p, outputs}, nullptr, false);
      auto got = y.Get();
      for (int r = 0; r < rows; ++r) {
        if (std::memcmp(got.data() + r * outputs, ref32.data() + r * outputs, outputs * sizeof(float))) {
          std::printf("split-wmma batch mismatch K=%d R=%d I=%d S=%d row=%d\n", K, rows, inputs, splits, r);
          return false;
        }
      }
      for (auto count : done.Get()) if (count) return false;
    }
  }
  // Reject out-of-range R (> 65535) and missing scratch/input pointers.
  LinJob bad{w.p, du.p, dv.p, x.p, xh.p, partial.p, nullptr, nullptr, done.p, 0,
             inputs, outputs, K, splits, 65536, inputs, outputs, kEpiStore};
  auto throws = [&](LinJob job, bool prefill = false) {
    try { lin_fused::Apply(job, Store{y.p, outputs}, nullptr, prefill); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  if (!throws(bad)) return false;
  bad.R = 1;
  LinJob large = bad;
  // Even the smallest case (384 inputs at K3) must exceed the 32-bit
  // offset range without relying on speculative reads beyond the matrix.
  large.O = 1 << 25;
  if (size_t(inputs / 16) * (large.O / 16) * T * sizeof(uint32_t) <= UINT32_MAX) return false;
  if (!throws(large)) return false;
  if (!throws(large, true)) return false;
  LinJob large_prefill_r = large;
  large_prefill_r.R = 9;
  if (!throws(large_prefill_r)) return false;
  // Also reject prefill activation buffers exceeding 32-bit raw-buffer extent.
  LinJob huge_act = bad;
  huge_act.I = 40960;
  huge_act.lds = huge_act.I;
  huge_act.S = 40;
  huge_act.R = 65535;
  if (size_t(huge_act.R) * size_t(huge_act.I) * sizeof(__half) <= UINT32_MAX) return false;
  if (!throws(huge_act, true)) return false;
  bad.partial = nullptr;
  if (!throws(bad)) return false;
  bad.partial = partial.p; bad.done = nullptr;
  if (!throws(bad)) return false;
  bad.done = done.p; bad.R = 9; bad.xh = nullptr;
  if (!throws(bad)) return false;
  bad.R = 3; bad.xh = nullptr;
  if (!throws(bad, true)) return false;
  return true;
}

template<int K> static bool Suite() {
  for (int rows : {1,2,3,4,5,6,7,8,9,16,31,64})
    if (!Check<K>(1536, 3, rows) || !Check<K>(3072, 3, rows)) return false;
  if (!CheckBatchInvariance<K>(1536, 3) || !CheckBatchInvariance<K>(3072, 6) ||
      !CheckBatchInvariance<K>(3072, 3) || !CheckBatchInvariance<K>(4096, 8)) return false;
  // Exercise one and three complete transforms per split.
  if (!Check<K>(384, 3, 1) || !Check<K>(1152, 3, 4)) return false;
  if (!CheckBatchInvariance<K>(384, 3) || !CheckBatchInvariance<K>(1152, 3)) return false;
  return Check<K>(3072, 6, 4) && Check<K>(4096, 8, 6) && Check<K>(12288, 12, 8);
}

// Random FrontTile words exercise independent scale vectors and the K4/K5 boundaries.
// Reuse the same workspace across sizes, including the second decode panel.
static bool CheckTrunkFusion() {
  namespace trunk = nemochonk::trunk;
  constexpr int I = 3072, O = 18432, D = nemochonk::kDenseWidth, S = 3, max_rows = 32;
  static_assert(trunk::kCounters >= (O / 128) * sizeof(unsigned));
  std::mt19937 rng(991);
  std::vector<uint32_t> raw(I * (O * 5 - 9216) / 32);
  for (auto& word : raw) word = rng();
  Buffer<uint32_t> tiles(raw);
  Buffer<__half> su(Half(Random(4 * I, 0.5f, 101))), sv(Half(Random(O, 0.5f, 102)));
  Buffer<__half> xh(size_t(4) * max_rows * I);
  Buffer<float> x(Random(max_rows * I, 0.5f, 103)), partial(size_t(max_rows) * S * O);
  Buffer<unsigned> done(O / 128);
  Buffer<float> ref(max_rows * O), fused(max_rows * O), mid(max_rows * D);
  auto job = [&](int i, int col, int width, int bits, int offset) {
    return LinJob{tiles.p + I * offset / 32, su.p + i * I, sv.p + col, nullptr, xh.p,
                  partial.p, nullptr, nullptr, done.p, 0, I, width, bits, S, 1, I, width, kEpiStore};
  };
  const auto q = job(0, 0, 3072, 5, 0), k = job(1, 3072, 9216, 4, 3072 * 5);
  const auto v = job(2, 12288, 4608, 5, 3072 * 5 + 9216 * 4);
  const auto gate = job(3, 16896, 1536, 5, 16896 * 5 - 9216);
  const auto dense = job(0, 0, D, 5, 0);
  const trunk::GdpInput input{&q, &k, &v, &gate};
  trunk::Overlap overlap;
  // Use each row's own one-row result as a second reference. This catches
  // a common row-index error in both the fused and the separate launches.
  for (int r = 0; r < max_rows; ++r) {
    // Force two complete event batches before the first host read. Single
    // projections alone bypass the event pool and use the default stream.
    auto independent = [&] { HIP_OK(hipMemsetAsync(fused.p + r * O, 0xff, O * sizeof(float), nullptr)); };
    overlap.Run([&](hipStream_t stream) { input.ProjectInto(x.p + r * I, ref.p + r * O, 1, true, stream); },
                independent);
    overlap.Run([&](hipStream_t stream) { trunk::ProjectActivated(dense, x.p + r * I, mid.p + r * D, 1, stream); },
                independent);
  }
  const auto gdp_rows = ref.Get(), dense_rows = mid.Get();
  auto equal = [&](int rows, int count, const std::vector<float>& single, double tol) {
    auto a = ref.Get(), b = fused.Get();
    for (auto counter : done.Get()) if (counter) return false;
    for (int i = 0; i < count; ++i) if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return false;
    if (std::memcmp(a.data(), b.data(), count * sizeof(float)) != 0) return false;
    if (rows <= 8) return std::memcmp(single.data(), b.data(), count * sizeof(float)) == 0;
    std::vector<float> s(single.begin(), single.begin() + count);
    std::vector<float> g(b.begin(), b.begin() + count);
    const auto err = Compare(g, s);
    return err.rel_l2 < tol;
  };
  for (int rows = 1; rows <= max_rows; ++rows) {
    if (rows > 18 && rows != 24 && rows != 31 && rows != 32) continue;
    ref.Nan();
    fused.Nan();
    int col = 0;
    for (auto* j : {&q, &k, &v, &gate}) {
      trunk::Project(*j, x.p, ref.p + col, rows, O, nullptr, nullptr, true);
      col += j->O;
    }
    partial.Nan();
    xh.Nan();
    overlap.Run([&](hipStream_t stream) { input.ProjectInto(x.p, fused.p, rows, true, stream); },
                [&] { HIP_OK(hipMemsetAsync(mid.p, 0xff, mid.n * sizeof(float), nullptr)); });
    if (!equal(rows, rows * O, gdp_rows, 5e-3)) {
      std::printf("GDP fusion mismatch R=%d\n", rows);
      return false;
    }
    ref.Nan();
    fused.Nan();
    trunk::Project(dense, x.p, mid.p, rows, D, nullptr, nullptr, true);
    partial.Nan();
    xh.Nan();
    overlap.Run([&](hipStream_t stream) { trunk::ProjectActivated(dense, x.p, fused.p, rows, stream); }, [&] {
      nemochonk::kernels::linear::InputKernel<true><<<rows * D / 256, 256>>>(mid.p, ref.p, rows * D, true);
      HIP_OK(hipGetLastError());
    });
    if (!equal(rows, rows * D, dense_rows, 1e-2)) {
      std::printf("dense activation mismatch R=%d\n", rows);
      return false;
    }
  }
  return true;
}

int main() {
  static_assert(TileDwords(5) == 40 && TileDwords(35) == 28 && !LoadableDecodeK(35));
  if (!Suite<3>() || !Suite<35>() || !Suite<4>() || !Suite<5>()) return 1;
  static_assert(lin_fused::PrefillRows(127) == 32 && lin_fused::PrefillRows(128) == 64);
  if (!CheckTrunkFusion()) return 1;
  std::puts("PASS: FrontTile mul1 decode, prefill, GDP fusion and dense activation");
}
