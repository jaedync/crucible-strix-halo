// Compare the packed device map with the serial reference up to a permutation of jobs.
#define MODULAR_BUILD 1
#define MODULAR_DECODE_MOE_NARROW_TU 1
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "../engine/layers/moe_rows.h"
#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <vector>

using namespace crucible;
namespace {
constexpr int kSlotsMax = kPackedRows * kTopK;
constexpr int kJobsMax = MoeExpertJobs(kPackedRows);
struct Data {
  ExpertPtrs experts[kExperts];
  LinJob gu[2 * kJobsMax], dn[kJobsMax];
  int sel[kSlotsMax], map[kSlotsMax], mapj[kSlotsMax], rows[kJobsMax * kMaxRows];
  unsigned done[kJobsMax];
};

void Check(const Data& d, int r, bool sorted) {
  const int slots = r * kTopK;
  std::vector<int> seen(kExperts, -1), list(slots), count(slots), map(slots), j(slots), rows(slots * kMaxRows);
  const int n = BuildMoeChunkMap(d.sel, r, seen.data(), list.data(), count.data(), rows.data(), map.data(), j.data());
  assert(n > 0);
  std::vector<int> perm(n);
  std::iota(perm.begin(), perm.end(), 0);
  if (sorted) std::stable_sort(perm.begin(), perm.end(), [&](int a, int b) { return list[a] < list[b]; });
  for (int t = 0; t < slots; ++t) {
    assert(d.map[t] >= 0 && d.map[t] < n && perm[d.map[t]] == map[t] && d.mapj[t] == j[t]);
    assert(d.rows[d.map[t] * kMaxRows + j[t]] == t / kTopK);
  }
  for (int u = 0; u < n; ++u) {
    const int old = perm[u], e = list[old];
    assert(d.gu[2*u].tiles == d.experts[e].tiles[0] && d.gu[2*u+1].tiles == d.experts[e].tiles[1]);
    assert(d.dn[u].tiles == d.experts[e].tiles[2]);
    assert(d.gu[2*u].R == count[old] && d.gu[2*u+1].R == count[old] && d.dn[u].R == count[old]);
  }
  for (int u = n; u < slots; ++u) assert(!d.gu[2*u].K && !d.gu[2*u+1].K && !d.dn[u].K);
  for (int u = 0; u < MoeExpertJobs(r); ++u) assert(!d.done[u]);
  for (int i = 0; i < r; ++i) assert(d.rows[MoeSharedJob(r, i) * kMaxRows + MoeSharedRow(i)] == i);
}
}  // namespace

int main() {
  Data d{};
  Data* device = nullptr;
  HIP_OK(hipMalloc(&device, sizeof(Data)));
  for (int e = 0; e < kExperts; ++e)
    for (int m = 0; m < 3; ++m) {
      d.experts[e].tiles[m] = reinterpret_cast<const uint32_t*>(&device->experts[e].K[m]);
      d.experts[e].K[m] = 4;
    }
  std::mt19937 rng(20261212);
  std::vector<int> pool(kExperts);
  std::iota(pool.begin(), pool.end(), 0);
  for (int r = 1; r <= kPackedRows; ++r) {
    for (int mode = 0; mode < 8; ++mode) {
      for (int i = 0; i < r; ++i) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < kTopK; ++k) {
          const int t = i * kTopK + k;
          d.sel[t] = mode == 0 ? kExperts - 1 - k : mode == 1 ? (t * 73 + 17) % kExperts : pool[k];
        }
      }
      if (mode == 2) d.sel[1] = d.sel[0];  // A duplicate within a row needs the general map.
      std::fill_n(d.done, kJobsMax, 1u);
      HIP_OK(hipMemcpy(device, &d, sizeof(d), hipMemcpyHostToDevice));
      MoeRowsUniqueKernel<<<1,512>>>(device->sel, r, device->experts, device->gu, device->dn,
                                     device->map, device->mapj, device->rows, device->done);
      HIP_OK(hipGetLastError());
      HIP_OK(hipMemcpy(&d, device, sizeof(d), hipMemcpyDeviceToHost));
#ifdef QWEN4_MODEL_TARGET
      Check(d, r, mode != 2 && r > kMaxRows);
#else
      Check(d, r, false);
#endif
    }
  }
  HIP_OK(hipFree(device));
  std::puts("packed MoE map: PASS");
}
