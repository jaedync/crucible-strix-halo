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
// Verify both WaveChunk (32t) and Chunk (256t) when >=5 Top-16 winners belong to one lane across
// head, float4 middle {j..j+3}, and tail at non-multiple-of-N offsets (including ties and V=160).
bool CheckSameLaneOverflow(bool wave_kernel, int width, int extra_stride) {
  const int stride = width + extra_stride;
  std::vector<float> rows(size_t(stride) * kDFlashProposals, -10.f);
  const int step = wave_kernel ? 128 : 1024;
  auto set_if = [&](int r, int col, float val) {
    if (col >= 0 && col < width) rows[size_t(r) * stride + col] = val;
  };
  const int chunk = (width + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  // Row 0: >=5 winners in lane/tid 0 inside chunk 0 at non-multiple-of-N offsets (middle {0..3} + step..step+3, or tail col 4 when V=160).
  for (int i = 0; i < 4; ++i) set_if(0, i, 100.f - float(i));
  if (chunk >= step + 4) {
    for (int i = 0; i < 4; ++i) set_if(0, step + i, 96.f - float(i));
    if (chunk >= step * 2 + 4) {
      set_if(0, step * 2 + 1, 92.f);
      set_if(0, step * 2 + 3, 91.f);
    }
  } else {
    set_if(0, 4, 96.f);
  }
  // Row 1: tied values across a single lane's float4 stripes (and unaligned chunk 1 for small V).
  for (int i = 0; i < 4; ++i) set_if(1, i, 50.f);
  if (chunk >= step + 4) {
    for (int i = 0; i < 4; ++i) set_if(1, step + i, 50.f);
  } else {
    set_if(1, 4, 50.f);
    for (int i = 5; i < 10; ++i) set_if(1, i, 49.f);
  }
  // Row 2: >=6 winners in a non-zero lane (lane 5) across two float4 stripes inside chunk 0.
  for (int i = 0; i < 4; ++i) set_if(2, 20 + i, 80.f - float(i));
  if (chunk >= step + 24) {
    set_if(2, step + 21, 76.f);
    set_if(2, step + 23, 75.f);
  }
  // Row 3: winners in chunk 1 (non-zero begin, potentially unaligned when extra_stride is odd or chunk % 4 != 0).
  for (int i = 0; i < 10 && chunk + i < width; ++i) set_if(3, chunk + i, 60.f - float(i));
  if (chunk >= step + 4 && chunk + step + 3 < width) {
    for (int i = 0; i < 4; ++i) set_if(3, chunk + step + i, 55.f - float(i));
  }
  // Row 4: mix of NaNs, -INF, and >=5 winners in lane 0 inside chunk 0.
  for (int i = 0; i < width; ++i) rows[size_t(4) * stride + i] = (i & 1) ? NAN : -INFINITY;
  for (int i = 0; i < 4; ++i) set_if(4, i, 10.f - float(i));
  if (chunk >= step + 4) {
    set_if(4, step + 1, 6.f);
    set_if(4, step + 3, 5.f);
  } else {
    set_if(4, 4, 6.f);
  }
  // Rows 5..6: deterministic stress with ties and negative values.
  std::mt19937 rng(width * 17 + extra_stride + (wave_kernel ? 1 : 2));
  for (int i = 0; i < width; ++i) {
    rows[size_t(5) * stride + i] = float(int(rng() % 5) - 2);
    rows[size_t(6) * stride + i] = -float(i % 19);
  }

  Buffer<float> logits(rows.size()), partial(kCandidates * kDFlashTopKChunks), scores(kCandidates);
  Buffer<int> indices(kCandidates * kDFlashTopKChunks), ids(kCandidates);
  HIP_OK(hipMemcpy(logits.ptr, rows.data(), rows.size() * sizeof(float), hipMemcpyHostToDevice));
  if (wave_kernel) {
    DFlashTopK16WaveChunkKernel<<<dim3(kDFlashTopKChunks, kDFlashProposals), 32>>>(
        logits.ptr, stride, width, indices.ptr, partial.ptr);
  } else {
    DFlashTopK16ChunkKernel<<<dim3(kDFlashTopKChunks, kDFlashProposals), 256>>>(
        logits.ptr, stride, width, indices.ptr, partial.ptr);
  }
  DFlashTopK16MergeKernel<<<kDFlashProposals, 32>>>(indices.ptr, partial.ptr, nullptr, ids.ptr, scores.ptr);
  int actual[kCandidates];
  float values[kCandidates];
  HIP_OK(hipMemcpy(actual, ids.ptr, sizeof(actual), hipMemcpyDeviceToHost));
  HIP_OK(hipMemcpy(values, scores.ptr, sizeof(values), hipMemcpyDeviceToHost));
  for (int r = 0; r < kDFlashProposals; ++r) {
    int expected[kDFlashSelTopK];
    float ref[kDFlashSelTopK];
    DFlashTopK16TwoStageRef(rows.data() + size_t(r) * stride, width, nullptr, expected, ref);
    for (int k = 0; k < kDFlashSelTopK; ++k) {
      const int j = r * kDFlashSelTopK + k;
      if (actual[j] != expected[k] || std::bit_cast<uint32_t>(values[j]) != std::bit_cast<uint32_t>(ref[k])) {
        std::fprintf(stderr, "overflow %s width=%d extra=%d row=%d k=%d: %d:%g vs %d:%g\n",
                     wave_kernel ? "wave" : "chunk", width, extra_stride, r, k,
                     actual[j], values[j], expected[k], ref[k]);
        return false;
      }
    }
  }
  return true;
}

// Compare both packed layouts against solo proposals across wrap and split boundaries.
bool CheckPacked(const char* dir) {
  DFlash2Drafter drafter(dir, true, 4);
  Buffer<uint16_t> embed(size_t(kDFlashMaskTokenId + 1) * kHidden);
  Buffer<float> aux(8 * kWide), output(kDFlashProposals * kHidden), logits(kDFlashProposals * 128);
  std::mt19937 rng(901);
  std::vector<float> input(8 * kWide);
  for (auto& x : input) x = (int(rng() % 1024) - 512) / 512.f;
  HIP_OK(hipMemcpy(aux.ptr, input.data(), input.size() * sizeof(float), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(logits.ptr, 0, kDFlashProposals * 128 * sizeof(float)));
  for (int token : {31, 47, 53, 73, kDFlashMaskTokenId}) {
    std::vector<uint16_t> row(kHidden);
    for (auto& x : row) x = DFlashFloatToBf16((int(rng() % 1024) - 512) / 4096.f);
    HIP_OK(hipMemcpy(embed.ptr + size_t(token) * kHidden, row.data(), row.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
  }
  for (int layer : kDFlashTargetLayers) drafter.CaptureLayer(layer, aux.ptr, kWide, 8);
  drafter.CommitContext(0, 4, 8);
  for (int i = 0; i < 40; ++i) drafter.CommitContext(1, 1984 + i * 8, 8);
  drafter.CommitContext(2, 256, 3);
  drafter.CommitContext(3, 2046, 7);
  const std::array steps{drafter.Step(0, 12, 31), drafter.Step(1, 2304, 47),
                         drafter.Step(2, 259, 53), drafter.Step(3, 2053, 73)};
  auto run = [&](int slot, std::span<const DFlashPartner> peers = {}) {
    drafter.ForwardBlock(embed.ptr, nullptr, true, slot, steps[slot], output.ptr, nullptr, peers);
    drafter.LaunchSelector(output.ptr, logits.ptr, 128, 128, nullptr, steps[slot], nullptr, peers);
    std::vector<float> h(kDFlashProposals * kHidden);
    HIP_OK(hipMemcpy(h.data(), output.ptr, h.size() * sizeof(float), hipMemcpyDeviceToHost));
    return std::pair{h, drafter.ReadSelection()};
  };
  // Project adjacent, gapped and wrapped slices. Compare after resetting the
  // windows and projecting exactly the same rows one slot at a time.
  const std::array<DFlashCommitSpan, 4> slices{{{0, 4, 0, 2}, {1, 2300, 2, 1}, {2, 8, 4, 2}, {3, 2047, 6, 2}}};
  for (int n : {2, 4}) {
    const int width = kDFlashBlock / n;
    std::vector<DFlashPartner> peers;
    for (int i = 1; i < n; ++i) peers.push_back({i, steps[i]});
    const auto [packed, selection] = run(0, peers);
    for (int slot = 0; slot < n; ++slot) {
      const auto [solo, ref] = run(slot);
      if (slot && selection.tokens[slot * width - 1] != -1) return false;
      for (int r = 0; r < width - 1; ++r) {
        const int row = slot * width + r;
        if (std::memcmp(packed.data() + row * kHidden, solo.data() + r * kHidden, kHidden * sizeof(float)) ||
            ref.tokens[r] < 0 || ref.tokens[r] != selection.tokens[row] || ref.margins[r] != selection.margins[row]) {
          std::fprintf(stderr, "packed DFlash2 mismatch at width %d slot %d row %d\n", width, slot, r);
          return false;
        }
      }
    }
  }
  for (const auto& s : slices) drafter.Reset(s.slot);
  drafter.CommitPacked(slices);
  for (const auto& s : slices) {
    auto probe = [&] {
      const auto step = drafter.Step(s.slot, s.pos + s.count, steps[s.slot].anchor);
      drafter.ForwardBlock(embed.ptr, nullptr, true, s.slot, step, output.ptr);
      std::vector<float> h(kDFlashProposals * kHidden);
      HIP_OK(hipMemcpy(h.data(), output.ptr, h.size() * sizeof(float), hipMemcpyDeviceToHost));
      return h;
    };
    const auto packed = probe();
    drafter.Reset(s.slot);
    drafter.CommitContext(s.slot, s.pos, s.count, s.first);
    if (packed != probe()) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char** argv) {
  for (int width : {128, 65536, 66816, 98304, kVocab})
    if (!Check(width, width != kVocab)) return 1;
  for (int extra : {0, 32, 33}) {
    if (!CheckSameLaneOverflow(true, 160, extra)) return 1;
    if (!CheckSameLaneOverflow(false, 160, extra)) return 1;
    if (!CheckSameLaneOverflow(true, 16384, extra)) return 1;
    if (!CheckSameLaneOverflow(false, 65536, extra)) return 1;
  }
  if (argc == 2 && !CheckPacked(argv[1])) return 1;
  std::puts("qwen4_dflash2_selector_test: PASS");
}
