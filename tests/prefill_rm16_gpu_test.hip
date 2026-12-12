// RM16 covers 256 rows per item. The second 128-row strip still needs the previous
// three rows in the same item (the GDN convolution halo).
#include "../bench/prefill_common.h"
#include "../engine/exl3/prefill_linear.h"

#include <cstring>
#include <random>

namespace {
using namespace crucible;
using namespace prefill_bench;
constexpr int kI = 256, kO = 128;

struct Halo {
  float* dst;
  __device__ void Run(const float* src, int ld, int first, int end, int col) const {
    for (int row = first + 3; row < end; ++row)
      dst[row * ld + threadIdx.x] = src[(row - 3) * ld + col + threadIdx.x];
  }
};

template <bool Front>
bool Check(int rows, int k) {
  std::mt19937 rng(rows + k);
  std::vector<uint32_t> words(kI * kO / 256 * TileDwords(k));
  for (auto& w : words) w = rng();
  Buffer<uint32_t> tiles(words);
  Buffer<__half> x(Half(Random(rows * kI, .1f, 5))), scale(Half(Random(kO, 1.f, 7)));
  Buffer<float> y(rows * kO), halo(rows * kO);
  LinJob l{};
  l.svh = scale.p; l.dst = y.p; l.ldd = kO; l.epi = kEpiStore;
  Buffer<LinJob> lin(std::vector<LinJob>{l});
  Buffer<Exl3GemmJob> jobs(std::vector<Exl3GemmJob>{{tiles.p, x.p, nullptr, nullptr, kI, kO, rows, 1, k, rows,
                                                      Front ? 2 : 0}});
  std::vector<Exl3GemmItem> small, large;
  for (int r = 0; r < rows; r += 128) small.push_back({0, 0, r, 0});
  for (int r = 0; r < rows; r += 256) large.push_back({0, 0, r, 0});
  Buffer<Exl3GemmItem> a(small), b(large);
  y.Zero();
  PrefillGemmOutKernel<8, 2, true, false, Front><<<a.n, 128>>>(lin.p, jobs.p, a.p, a.n);
  CheckLaunch();
  const auto ref = y.Get();
  y.Nan();
  halo.Nan();
  PrefillGemmOutKernel<16, 2, true, false, Front, Halo><<<b.n, 128>>>(lin.p, jobs.p, b.p, b.n, Halo{halo.p});
  CheckLaunch();
  const auto out = y.Get(), history = halo.Get();
  if (std::memcmp(ref.data(), out.data(), ref.size() * sizeof(float))) return false;
  for (int r = 0; r < rows; ++r) {
    if (r % 256 < 3) continue;
    if (std::memcmp(&ref[(r - 3) * kO], &history[r * kO], kO * sizeof(float))) return false;
  }
  return true;
}
}  // namespace

int main() {
  for (int rows : {1, 127, 128, 129, 131, 255, 256, 257, 387, 512}) {
    for (int k : {3, 4, 5}) {
      if (!Check<false>(rows, k) || !Check<true>(rows, k)) {
        std::fprintf(stderr, "RM16 differs from RM8 or lost the halo: rows=%d K=%d\n", rows, k);
        return 1;
      }
    }
  }
  std::puts("RM16: 60 bitwise output and halo checks passed");
}
