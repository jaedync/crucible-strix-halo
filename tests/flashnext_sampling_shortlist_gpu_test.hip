// Compare the compact GPU result to the full host distribution, including ambiguous cutoffs.
#include "../engine/runtime/sampling_shortlist.h"
#include <cassert>
#include <cstdio>
#include <random>

using namespace crucible;
using namespace crucible::sampling;

static void Check(float* device, Shortlist* out, int rows, int vocab, double p, bool overflow) {
  Options o;
  o.temperature = 0.7;
  o.top_p = p;
  o.seed = 0xd124af0112345678ULL;
  constexpr uint64_t pos = 7431;
  std::mt19937 gen(287);
  std::vector<float> logits(size_t(rows) * vocab);
  std::vector<int> peaks(rows);
  for (int r = 0; r < rows; ++r) {
    auto row = std::span(logits).subspan(size_t(r) * vocab, vocab);
    for (float& v : row) v = overflow ? 1.f : gen() % 13 == 0 ? -INFINITY : -6.f - float(gen() % 1000) * .05f;
    if (overflow) continue;
    // The last four rows wrap at V=1025. C++ gives a negative remainder for a negative dividend.
    peaks[r] = vocab - 1 - (r * 37) % vocab;
    assert(peaks[r] >= 0 && peaks[r] < vocab);
    row[peaks[r]] = 4.f;
    row[(peaks[r] + 1) % vocab] = 3.9f;
    // Probe the quantized mass bounds and the transition to the omitted tail.
    for (int j = 2; j <= 99; ++j) row[(peaks[r] + j) % vocab] = 4.f - j * .175f;
  }
  HIP_OK(hipMemcpy(device, logits.data(), logits.size() * sizeof(float), hipMemcpyHostToDevice));
  auto shortlists = CollectShortlists(device, vocab, peaks, o, pos, out);
  int hits = 0;
  for (int r = 0; r < rows; ++r) {
    auto row = std::span(logits).subspan(size_t(r) * vocab, vocab);
    auto token = ShortlistDraw(shortlists[r], o, pos + r);
    if (overflow) assert(!token);
    const int actual = token ? *token : KeyedDraw(row, o, pos + r, {});
    assert(actual == FromLogits(row, o).KeyedSample(o.seed, pos + r));
    hits += token.has_value();
  }
  if (!overflow && p != .95) assert(hits == rows);
  if (!overflow && p == .95 && vocab != kVocab) assert(hits > 0);
  std::printf("rows=%d V=%d p=%.2f overflow=%d certified=%d\n", rows, vocab, p, int(overflow), hits);
}

int main() {
  float* logits = nullptr;
  Shortlist* out = nullptr;
  HIP_OK(hipMalloc(&logits, size_t(kPackedRows) * kVocab * sizeof(float)));
  HIP_OK(hipMalloc(&out, size_t(kPackedRows) * sizeof(Shortlist)));
  for (double p : {1., .95, 0.}) {
    Check(logits, out, 1, kVocab, p, false);
    Check(logits, out, 4, kVocab, p, true);
    Check(logits, out, 8, 4097, p, false);
    Check(logits, out, kPackedRows, 1025, p, false);
  }
  HIP_OK(hipFree(out));
  HIP_OK(hipFree(logits));
  std::puts("flashnext_sampling_shortlist_gpu_test: PASS");
}
