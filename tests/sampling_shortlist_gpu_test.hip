// Exercise the same device compactor as the speculative verify and draft heads.
#include "../engine/runtime/sampling_topk_gpu.h"
#include <cassert>
#include <chrono>
#include <numeric>
#include <random>

using namespace crucible::sampling;

static void Check(int vocab, int rows, int k, int mode, bool mask = false) {
  const int stride = vocab + 128;
  Options opts;
  opts.top_k = k;
  opts.top_p = 0.95;
  opts.temperature = 0.8;
  std::mt19937 rng(37 + vocab);
  std::vector<float> x(size_t(stride) * rows);
  for (float& value : x) value = (int(rng() % 1000000) - 500000) / 100000.f;
  std::vector<int> map(mode == 1 ? (vocab + 127) / 128 : vocab);
  std::iota(map.begin(), map.end(), 0);
  std::shuffle(map.begin(), map.end(), rng);
  std::vector<int> ids;
  if (mode) for (int j = 0; j < vocab; ++j)
    ids.push_back(mode == 1 ? map[j / 128] * 128 + j % 128 : map[j]);
  if (mask) {
    std::fill(x.begin(), x.end(), -INFINITY);
    for (int r = 0; r < rows; ++r) std::fill_n(x.begin() + r * stride, 9 + r, -0.f);
  }
  GpuShortlist shortlist;
  int* mapping = nullptr;
  float* logits = nullptr;
  HIP_OK(hipMalloc(&logits, x.size() * sizeof(float)));
  HIP_OK(hipMemcpy(logits, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
  if (mode) {
    HIP_OK(hipMalloc(&mapping, map.size() * sizeof(int)));
    HIP_OK(hipMemcpy(mapping, map.data(), map.size() * sizeof(int), hipMemcpyHostToDevice));
  }
  const auto result = shortlist.Select(logits, rows, stride, vocab, k, mapping, mode == 2);
  assert(int(result.size()) == rows);
  for (int r = 0; r < rows; ++r) {
    const auto reference = FromLogits(std::span(x).subspan(r * stride, vocab), opts, ids);
    const auto compact = FromShortlist(result[r], opts);
    assert(reference.Ids() == compact.Ids());
    assert(reference.Probabilities() == compact.Probabilities());
    assert(reference.KeyedSample(23, r) == compact.KeyedSample(23, r));
  }
  if (!mask && !mode && k == 40) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i) assert(!shortlist.Select(logits, rows, stride, vocab, k).empty());
    const auto end = std::chrono::steady_clock::now();
    std::printf("V=%d R=%d: %.2f us/select\n", vocab, rows,
                std::chrono::duration<double, std::micro>(end - start).count() / 100);
  }
  // Fail closed on ties that overflow the buffer, invalid input or an empty support.
  for (float bad : {0.f, -INFINITY, INFINITY, NAN}) {
    if (std::isnan(bad) || bad > 0) x[vocab - 1] = bad;
    else std::fill_n(x.begin(), vocab, bad);
    HIP_OK(hipMemcpy(logits, x.data(), vocab * sizeof(float), hipMemcpyHostToDevice));
    assert(shortlist.Select(logits, 1, stride, vocab, k).empty());
  }
  HIP_OK(hipFree(logits));
  if (mapping) HIP_OK(hipFree(mapping));
}

int main() {
  for (int k : {1, 20, 40, 64}) {
    Check(248320, 8, k, 0);
    Check(154880, 4, k, 0);
    Check(65536, 1, k, 1);
    Check(4099, 3, k, 2, true);
  }
  Check(154880, 32, 64, 0);
  std::puts("PASS: compact and full keyed sampling agree");
}
