// SPDX-License-Identifier: Apache-2.0
// hipcc -std=c++20 -O3 --offload-arch=gfx1151 tests/exl3_fronttile_k5_gpu_test.hip -o parity
#include "../bench/prefill_common.h"
#include "../engine/exl3/host_exl3.h"
#include "../engine/exl3/lin_fused.h"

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
      // A one-ULP WHT difference can round opposite ways at an FP16 midpoint.
      if (!(err.rel_l2 < 1.5e-5)) return false;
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
  constexpr int max_rows = 17;
  auto src = Random(max_rows * inputs, 0.5f, 31);
  auto su = Half(Random(inputs, 0.5f, 32)), sv = Half(Random(outputs, 0.5f, 33));
  Buffer<uint32_t> w(front);
  Buffer<__half> du(su), dv(sv), xh(max_rows * inputs);
  Buffer<float> x(src), partial(8 * splits * outputs), y(max_rows * outputs);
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
  large.O = 1 << 24;
  if (!throws(large)) return false;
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
      !CheckBatchInvariance<K>(3072, 3)) return false;
  // Two chunks and a partial final pipeline iteration, respectively.
  if (!Check<K>(384, 3, 1) || !Check<K>(1152, 3, 4)) return false;
  return Check<K>(3072, 6, 4) && Check<K>(4096, 8, 6) && Check<K>(12288, 12, 8);
}

int main() {
  static_assert(TileDwords(5) == 40 && TileDwords(35) == 28 && !LoadableDecodeK(35));
  if (!Suite<3>() || !Suite<35>() || !Suite<4>() || !Suite<5>()) return 1;
  std::puts("PASS: FrontTile mul1 decode and prefill");
}
