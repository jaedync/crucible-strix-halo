// Check every retained logit bit, including the native 128-channel output transform and split order.
#include "../engine/runtime/constraint_head_gpu.h"
#include "../engine/exl3/ring_rows.h"
#include <cassert>
#include <cstring>
#include <random>

using namespace crucible;

namespace {
constexpr int I = 2048, O = 8192, S = 2, R = 4;

struct Device {
  std::vector<void*> pointers;
  template <class T> T* Copy(const std::vector<T>& data) {
    auto* ptr = Upload(data);
    pointers.push_back(ptr);
    return ptr;
  }
  ~Device() { for (auto* p : pointers) HIP_OK_CLEANUP(hipFree(p)); }
};

template <bool Front>
void Run(const Group& g) {
  const auto launch = [&]<int N>() {
#ifdef QWEN4_MODEL_TARGET
    if (g.wide) {
      if constexpr (N == 1)
        LinRingFlowKernel<true, kMaxWideDecodeK><<<std::min(80, g.nitems), 320, 2 * g.lds>>>(
            g.d_jobs, g.d_items, g.nitems, int(g.lds / 4), false, false);
      else
        LinRingRowsWideKernel<N, true><<<std::min(80, g.nitems), 320>>>(g.d_jobs, g.d_items, g.nitems, N == R);
      return;
    }
#endif
    if constexpr (!Front) {
      LinGemvKernel<N, 6, false><<<g.nitems, 256, g.lds>>>(g.d_jobs, g.d_items, g.nitems);
    } else if constexpr (N == 1) {
      LinRingFlowKernel<true><<<std::min(80, g.nitems), 320, 2 * g.lds>>>(
          g.d_jobs, g.d_items, g.nitems, int(g.lds / 4), false, false);
    } else {
      LinRingRowsKernel<N, true><<<std::min(80, g.nitems), 320>>>(g.d_jobs, g.d_items, g.nitems, N == R);
    }
  };
  if (g.R == 1) launch.template operator()<1>();
  else if (g.R == 2) launch.template operator()<2>();
  else { assert(g.R == R); launch.template operator()<R>(); }
  if (!Front || g.R != R) LinOutKernel<<<(g.nout + 7) / 8, 256>>>(g.d_jobs, g.d_out, g.nout);
  HIP_OK(hipGetLastError());
}

template <bool Front>
void Check(int bits) {
  Device dev;
  std::mt19937 rng(327);
  std::vector<uint32_t> tiles(size_t(I) * O * bits / 32);
  for (auto& v : tiles) v = rng();
  std::vector<float> x(R * I);
  for (float& f : x) f = float(int(rng() % 100) - 50) / 29.f;
  LinJob j{};
  j.tiles = dev.Copy(tiles);
  j.suh = dev.Copy(std::vector<__half>(I, __float2half(.7f)));
  j.svh = dev.Copy(std::vector<__half>(O, __float2half(.3f)));
  j.src = dev.Copy(x);
  j.xh = dev.Copy(std::vector<__half>(R * I));
  j.partial = dev.Copy(std::vector<float>(R * S * O));
  j.dst = dev.Copy(std::vector<float>(R * O));
  j.I = j.lds = I;
  j.O = j.ldd = O;
  j.R = R;
  j.S = S;
  j.K = bits;
  j.done = dev.Copy(std::vector<unsigned>(O / 128));
  std::vector<XfItem> in, out;
  std::vector<GemvItem> items;
  for (int s = 0; s < S; ++s)
    for (int b = 0; b < O / 128; ++b) items.push_back({0, s, 8 * b, 8});
  for (int r = 0; r < R; ++r) {
    for (int b = 0; b < I / 128; ++b) in.push_back({0, r, b});
    for (int b = 0; b < O / 128; ++b) out.push_back({0, r, b});
  }
  Group g;
  g.jobs = {j};
  g.d_jobs = dev.Copy(g.jobs);
  if (Front) g.d_front = g.d_jobs;
  g.d_in = dev.Copy(in);
  g.d_out = dev.Copy(out);
  g.d_items = dev.Copy(items);
  g.nin = int(in.size());
  g.nout = int(out.size());
  g.nitems = int(items.size());
  g.lds = R * I * sizeof(__half) / S;
  g.R = R;
  g.wide = WideDecodeK(bits);
  LinInKernel<<<(g.nin + 7) / 8, 256>>>(g.d_jobs, g.d_in, g.nin);
  Run<Front>(g);
  std::vector<float> ref(R * O), result(R * O);
  HIP_OK(hipMemcpy(ref.data(), j.dst, ref.size() * sizeof(float), hipMemcpyDeviceToHost));
  ConstraintHeadGpu head;
  for (bool all_forced : {false, true}) {
    HIP_OK(hipMemset(j.dst, 0xff, ref.size() * sizeof(float)));
    HIP_OK(hipMemset(j.partial, 0xff, S * ref.size() * sizeof(float)));
    std::vector<ConstraintRow> masks(R);
    std::vector<ConstraintRow*> rows;
    for (auto& m : masks) rows.push_back(&m);
    masks[0].ids = {23};
    for (int id = 0; id < 4095; ++id) masks[2].ids.push_back(id);
    masks[2].ids.push_back(O - 1);
    if (all_forced) for (auto& m : masks) m.ids = {9};
    int jobs = 0;
    auto ids = head.Project(g, rows, [&](const Group& selected) {
      jobs += selected.nitems;
      Run<Front>(selected);
    }, [&](int n) { return std::vector<int>(n, 42); });
    assert(ids.size() == R && masks[0].skipped);
    if (all_forced) { assert(jobs == 0); continue; }
    assert(jobs == (33 + O / 128) * S);
    HIP_OK(hipMemcpy(result.data(), j.dst, result.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int r : {1, 3}) {
      assert(ids[r] == 42);
      assert(std::memcmp(result.data() + r * O, ref.data() + r * O, O * sizeof(float)) == 0);
    }
    assert(masks[2].values.size() == 4096);
    for (size_t i = 0; i < masks[2].ids.size(); ++i)
      assert(std::memcmp(&masks[2].values[i], &ref[2 * O + masks[2].ids[i]], sizeof(float)) == 0);
  }
  std::vector<ConstraintRow> masks(R);
  std::vector<ConstraintRow*> rows;
  for (auto& m : masks) { m.ids = {1}; rows.push_back(&m); }
  HIP_OK(hipMemset(const_cast<float*>(j.src), 0xff, sizeof(float)));
  assert(head.Project(g, rows, Run<Front>, [](int) { return std::vector<int>{}; }).empty());
  assert(!masks.front().skipped);
}
}  // namespace

int main() {
  Check<false>(5);
  Check<true>(5);
  Check<true>(6);
#ifdef QWEN4_MODEL_TARGET
  Check<true>(8);
  std::puts("K8 front: 4096 sparse scores and 16384 dense scores match bitwise");
#endif
  std::puts("K5/K6: 12288 sparse scores and 49152 dense scores match bitwise; forced projections: 0");
}
