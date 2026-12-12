// Compare every score and mapped ID, including repeated winners from a single GPU lane.
#ifndef QWEN4_MODEL_TARGET
#define QWEN4_MODEL_TARGET 1
#endif
#include "../engine/layers/hc_int8.h"
#include "../engine/layers/hc_wmma.h"
#include "../engine/runtime/qwen4_dflash2.h"

#include <bit>
#include <numeric>
#include <random>

using namespace crucible;
using namespace crucible::qwen4;

namespace {
constexpr int kCandidates = kDFlashProposals * kDFlashSelTopK;

template<class T> struct Buffer {
  T* ptr = nullptr;
  explicit Buffer(size_t count) { HIP_OK(hipMalloc(&ptr, count * sizeof(T))); }
  ~Buffer() { HIP_OK_CLEANUP(hipFree(ptr)); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

bool Check(int width, bool mapped) {
  const int stride = width + 32;
  std::vector<float> rows(size_t(stride) * kDFlashProposals, INFINITY);
  std::mt19937 rng(width);
  for (int i = 0; i < width; ++i) {
    rows[i] = float(rng() % 29);
    rows[stride + i] = i % 256 ? -1.f : float(i % ((width + 31) / 32));
    rows[2 * stride + i] = NAN;
    rows[3 * stride + i] = -INFINITY;
    rows[4 * stride + i] = i % 7 ? NAN : -float(i);
    rows[5 * stride + i] = i % 2 ? -0.f : 0.f;
    rows[6 * stride + i] = float(rng());
  }
  std::vector<int> map(width / 128);
  std::iota(map.rbegin(), map.rend(), 0);
  Buffer<float> logits(rows.size()), partial(kCandidates * kDFlashTopKChunks), scores(kCandidates);
  Buffer<int> indices(kCandidates * kDFlashTopKChunks), ids(kCandidates), blocks(map.size());
  HIP_OK(hipMemcpy(logits.ptr, rows.data(), rows.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(blocks.ptr, map.data(), map.size() * sizeof(int), hipMemcpyHostToDevice));
  DFlashTopK16ChunkKernel<<<dim3(kDFlashTopKChunks, kDFlashProposals), 256>>>(
      logits.ptr, stride, width, indices.ptr, partial.ptr);
  DFlashTopK16MergeKernel<<<kDFlashProposals, 256>>>(
      indices.ptr, partial.ptr, mapped ? blocks.ptr : nullptr, ids.ptr, scores.ptr);
  int actual[kCandidates];
  float values[kCandidates];
  HIP_OK(hipMemcpy(actual, ids.ptr, sizeof(actual), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(values, scores.ptr, sizeof(values), hipMemcpyDeviceToHost));
  for (int r = 0; r < kDFlashProposals; ++r) {
    int expected[kDFlashSelTopK];
    float ref[kDFlashSelTopK];
    DFlashTopK16TwoStageRef(rows.data() + r * stride, width, mapped ? map.data() : nullptr, expected, ref);
    for (int k = 0; k < kDFlashSelTopK; ++k) {
      const int j = r * kDFlashSelTopK + k;
      if (actual[j] != expected[k] || std::bit_cast<uint32_t>(values[j]) != std::bit_cast<uint32_t>(ref[k])) {
        std::fprintf(stderr, "selector width=%d row=%d k=%d: %d:%g vs %d:%g\n", width, r, k,
                     actual[j], values[j], expected[k], ref[k]);
        return false;
      }
    }
  }
  return true;
}
// The production Q8 checkpoint exercises all five layer boundaries. The two contexts
// have different absolute positions, ring wrap, and different attention split counts.
bool CheckPair(const char* dir) {
  DFlash2Drafter drafter(dir, true, 2);
  Buffer<uint16_t> embed(size_t(kDFlashMaskTokenId + 1) * kHidden);
  Buffer<float> aux(8 * kWide), output(kDFlashProposals * kHidden), logits(kDFlashProposals * 128);
  std::mt19937 rng(901);
  std::vector<float> input(8 * kWide);
  for (auto& x : input) x = (int(rng() % 1024) - 512) / 512.f;
  HIP_OK(hipMemcpy(aux.ptr, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(logits.ptr, 0, kDFlashProposals * 128 * sizeof(float)));
  for (int token : {31, 47, kDFlashMaskTokenId}) {
    std::vector<uint16_t> row(kHidden);
    for (auto& x : row) x = DFlashFloatToBf16((int(rng() % 1024) - 512) / 4096.f);
    HIP_OK(hipMemcpy(embed.ptr + size_t(token) * kHidden, row.data(), row.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  }
  for (int layer : kDFlashTargetLayers) drafter.CaptureLayer(layer, aux.ptr, kWide, 8);
  drafter.CommitContext(0, 4, 8);
  for (int i = 0; i < 40; ++i) drafter.CommitContext(1, 1984 + i * 8, 8);
  const DFlashStep a = drafter.Step(0, 12, 31), b = drafter.Step(1, 2304, 47);
  auto run = [&](int slot, DFlashStep step, DFlashPartner peer = {}) {
    drafter.ForwardBlock(embed.ptr, nullptr, true, slot, step, output.ptr, nullptr, peer);
    drafter.LaunchSelector(output.ptr, logits.ptr, 128, 128, nullptr, step, nullptr,
                           peer.slot < 0 ? -1 : peer.step.anchor);
    std::vector<float> h(kDFlashProposals * kHidden);
    HIP_OK(hipMemcpy(h.data(), output.ptr, h.size() * sizeof(float), hipMemcpyDeviceToHost));
    return std::pair{h, drafter.ReadSelection()};
  };
  const auto [packed, selection] = run(0, a, {1, b});
  const auto pair = DFlashUnpackPair(selection);
  for (int slot = 0; slot < 2; ++slot) {
    const auto [solo, ref] = run(slot, slot ? b : a);
    for (int r = 0; r < kDFlashHalf - 1; ++r) {
      const int row = slot * kDFlashHalf + r;
      if (std::memcmp(packed.data() + row * kHidden, solo.data() + r * kHidden, kHidden * sizeof(float)) ||
          ref.tokens[r] < 0 || ref.tokens[r] != pair[slot].tokens[r] || ref.margins[r] != pair[slot].margins[r]) {
        std::fprintf(stderr, "paired DFlash2 mismatch at slot %d row %d\n", slot, r);
        return false;
      }
    }
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  for (int width : {128, 65536, 66816, 98304, kVocab})
    if (!Check(width, width != kVocab)) return 1;
  if (argc == 2 && !CheckPair(argv[1])) return 1;
  std::puts("qwen4_dflash2_selector_test: PASS");
}
