// Host unit tests for v0.45.2 LPDDR5X stride padding, MALL MoE band planner, BF16 dispatch,
// PrefillMoeHalf router input selection, EXL3 K=4 4-window alignbit extraction, and BF16->F16 router exactness.
#include "../engine/gfx1151/huffman_bf16_codec.h"
#include "../engine/gfx1151/stride_pad.h"
#include "../engine/layers/bf16_dispatch.h"
#include "../engine/model/flashnext/bf16_half.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
    ++g_failures;
  }
}

#define EXPECT(cond, msg) Check((cond), (msg), __LINE__)

void TestLpddr5xStridePadding() {
  using namespace crucible;

  // Below 4 KiB: never a bank-camping cliff.
  EXPECT(!IsLpddr5xBankCliffStride(0), "0 B not cliff");
  EXPECT(!IsLpddr5xBankCliffStride(512), "512 B not cliff");
  EXPECT(!IsLpddr5xBankCliffStride(2048), "2 KiB not cliff");
  EXPECT(PadLpddr5xFloatStride(512) == 512, "2 KiB float row unchanged");

  // Power-of-2 multiples >= 4 KiB: MUST pad by +64 floats (+256 B).
  for (int floats : {1024, 2048, 4096, 8192, 16384, 32768, 65536}) {
    const size_t bytes = static_cast<size_t>(floats) * 4u;
    EXPECT(IsLpddr5xBankCliffStride(bytes), "pow2 >= 4 KiB is cliff");
    const int padded = PadLpddr5xFloatStride(floats);
    EXPECT(padded == floats + 64, "pow2 >= 4 KiB padded by +64 floats");
    EXPECT(!IsLpddr5xBankCliffStride(static_cast<size_t>(padded) * 4u), "padded stride is off cliff");
  }

  // The 5 KiB issue applies to row-major FP16 PLE input, not to FP32 scores or packed tiles.
  for (int rows : {1, 511, 512, 513, 2048, 4096, 8192}) {
    EXPECT(PrefillPleHalfStride(2560, rows) == (rows >= 512 ? 2688 : 2560), "5 KiB PLE pitch");
    for (int width : {2048, 2432, 2688, 3072, 5120})
      EXPECT(PrefillPleHalfStride(width, rows) == width, "unmeasured PLE widths stay dense");
  }

  // Non-power-of-2 FP32 score strides stay unchanged.
  for (int floats : {2560, 3072, 6144, 10240, 12288, 24576}) {
    const size_t bytes = static_cast<size_t>(floats) * 4u;
    EXPECT(!IsLpddr5xBankCliffStride(bytes), "non-pow2 is not cliff");
    EXPECT(PadLpddr5xFloatStride(floats) == floats, "non-pow2 stride unchanged");
  }
}

void TestFp8MoeMallBands() {
  using namespace crucible;

  // Small prefills keep 1 band (zero extra launches).
  EXPECT(ChooseFp8MoeMallBands(0, 256) == 1, "0 routes -> 1 band");
  EXPECT(ChooseFp8MoeMallBands(512, 256) == 1, "512 routes -> 1 band");
  EXPECT(ChooseFp8MoeMallBands(4096, 256) == 1, "4096 routes (8 MiB) -> 1 band");

  // Medium/large prefills split into MALL-resident bands capped at kFp8MallMaxBands (16).
  EXPECT(ChooseFp8MoeMallBands(4097, 256) == 2, "4097 routes -> 2 bands");
  EXPECT(ChooseFp8MoeMallBands(16384, 256) == 4, "16384 routes (32 MiB) -> 4 bands (8 MiB/band)");
  EXPECT(ChooseFp8MoeMallBands(65536, 256) == 16, "65536 routes (134 MiB) -> 16 bands (8.4 MiB/band)");
  EXPECT(ChooseFp8MoeMallBands(131072, 256) == 16, "131072 routes capped at 16 bands");

  // Exhaustive partition check: every expert [0..E) visited exactly once, contiguous, non-overlapping.
  for (int E : {1, 7, 16, 128, 256, 512}) {
    for (int routes : {64, 4096, 8192, 32768, 65536}) {
      const int B = ChooseFp8MoeMallBands(routes, E);
      EXPECT(B >= 1 && B <= kFp8MallMaxBands && B <= E, "band count in valid range");
      std::vector<int> seen(static_cast<size_t>(E), 0);
      int prev_end = 0;
      for (int b = 0; b < B; ++b) {
        int e0 = -1, e1 = -1;
        Fp8MoeMallBandRange(b, B, E, e0, e1);
        EXPECT(e0 == prev_end, "bands contiguous");
        EXPECT(e0 < e1 && e1 <= E, "band non-empty and in range");
        for (int e = e0; e < e1; ++e) seen[static_cast<size_t>(e)]++;
        prev_end = e1;
      }
      EXPECT(prev_end == E, "bands cover all experts");
      for (int e = 0; e < E; ++e) EXPECT(seen[static_cast<size_t>(e)] == 1, "each expert covered once");
    }
  }
}

void TestBf16LinearViewAndRouterDispatch() {
  using namespace crucible;

  // Regression for H1: R <= 32 MUST stay on kHuffmanGemv even when O = 2048 > kPackedRows and unpack_scratch exists.
  constexpr int O = 2048, I = 2048;
  constexpr size_t cap = static_cast<size_t>(O) * I;
  for (int R : {1, 2, 4, 8, 16, 32}) {
    for (bool residual : {false, true}) {
      for (bool exact : {false, true}) {
        const Bf16LinearPath path = SelectBf16LinearPath(R, I, residual, exact);
        const bool want_wmma = (path == Bf16LinearPath::kWmma128 || path == Bf16LinearPath::kWmma64);
        EXPECT(!want_wmma, "R <= 32 must never select WMMA");
        EXPECT(SelectBf16LinearViewAction(false, true, want_wmma, O, I, true, cap) ==
                   Bf16LinearViewAction::kHuffmanGemv,
               "R <= 32 compressed matrix must use Huffman GEMV directly (no DRAM unpack)");
        EXPECT(SelectBf16LinearViewAction(true, true, want_wmma, O, I, false, 0) ==
                   Bf16LinearViewAction::kHuffmanGemv,
               "R <= 32 dual raw+huff matrix uses Huffman GEMV");
      }
    }
  }

  // R > 32 (non-exact): uses raw W directly when resident (streaming EXL3 sidecar), unpacks when W is null and
  // scratch fits, and falls back to chunked Huffman GEMV when scratch is null or too small.
  for (int R : {33, 64, 128}) {
    for (bool residual : {false, true}) {
      const Bf16LinearPath path = SelectBf16LinearPath(R, I, residual, false);
      const bool want_wmma = (path == Bf16LinearPath::kWmma128 || path == Bf16LinearPath::kWmma64);
      EXPECT(want_wmma, "R > 32 non-exact selects WMMA");
      EXPECT(SelectBf16LinearViewAction(true, true, want_wmma, O, I, false, 0) == Bf16LinearViewAction::kRawLinear,
             "R > 32 with resident raw W uses raw WMMA directly");
      EXPECT(SelectBf16LinearViewAction(false, true, want_wmma, O, I, true, cap) ==
                 Bf16LinearViewAction::kUnpackThenWmma,
             "R > 32 Huffman-only with scratch unpacks then runs WMMA");
      EXPECT(SelectBf16LinearViewAction(false, true, want_wmma, O, I, true, cap - 1) ==
                 Bf16LinearViewAction::kHuffmanGemv,
             "R > 32 Huffman-only with undersized scratch falls back to Huffman GEMV");
      EXPECT(SelectBf16LinearViewAction(false, true, want_wmma, O, I, false, 0) ==
                 Bf16LinearViewAction::kHuffmanGemv,
             "R > 32 Huffman-only without scratch falls back to Huffman GEMV");
    }
    // Exact mode must never select WMMA even at R = 64.
    const Bf16LinearPath ex_path = SelectBf16LinearPath(R, I, false, true);
    const bool ex_wmma = (ex_path == Bf16LinearPath::kWmma128 || ex_path == Bf16LinearPath::kWmma64);
    EXPECT(!ex_wmma, "CRUCIBLE_EXACT=1 never selects WMMA");
  }

  // Regression for Issue #124: bulk_prefill=true removes the R<=32 GEMV cliff for R > kMaxRows (8),
  // so solo short prompts (R = 9..32) and packed PrefillBatch prompts (R > 32) share WMMA reduction order.
  for (int R : {1, 4, 8}) {
    EXPECT(SelectBf16LinearPath(R, I, false, false, true) == Bf16LinearPath::kGemvExact,
           "bulk_prefill=true R <= kMaxRows stays on kGemvExact");
    EXPECT(SelectBf16LinearPath(R, I, true, false, true) == Bf16LinearPath::kGemvExact,
           "bulk_prefill=true residual R <= kMaxRows stays on kGemvExact");
  }
  for (int R : {9, 16, 29, 32, 33}) {
    EXPECT(SelectBf16LinearPath(R, I, false, false, true) == Bf16LinearPath::kWmma64,
           "bulk_prefill=true R=9..33 residual=false uses kWmma64");
    EXPECT(SelectBf16LinearPath(R, I, true, false, true) == Bf16LinearPath::kWmma64,
           "bulk_prefill=true R=9..33 residual=true uses kWmma64");
    const Bf16LinearPath ex_bp = SelectBf16LinearPath(R, I, false, true, true);
    EXPECT(ex_bp == (R > 16 ? Bf16LinearPath::kGemvChunked16 : Bf16LinearPath::kGemvExact),
           "bulk_prefill=true with exact_decode=true stays on GEMV");
  }
  EXPECT(SelectBf16LinearPath(64, I, false, false, true) == Bf16LinearPath::kWmma128,
         "bulk_prefill=true R=64 residual=false uses kWmma128");
  EXPECT(SelectBf16LinearPath(64, I, true, false, true) == Bf16LinearPath::kWmma64,
         "bulk_prefill=true R=64 residual=true uses kWmma64");
  EXPECT(SelectBf16LinearPath(64, I, false, true, true) == Bf16LinearPath::kGemvChunked16,
         "bulk_prefill=true R=64 exact_decode=true stays on kGemvChunked16");
  // bulk_prefill=false preserves decode/verify GEMV guard for R <= kPackedRows (32).
  for (int R : {9, 16}) {
    EXPECT(SelectBf16LinearPath(R, I, false, false, false) == Bf16LinearPath::kGemvExact,
           "bulk_prefill=false R=9..16 stays on kGemvExact");
  }
  for (int R : {29, 32}) {
    EXPECT(SelectBf16LinearPath(R, I, false, false, false) == Bf16LinearPath::kGemvChunked16,
           "bulk_prefill=false R=17..32 stays on kGemvChunked16");
  }
  EXPECT(SelectBf16LinearPath(33, I, false, false, false) == Bf16LinearPath::kWmma64,
         "bulk_prefill=false R=33 uses kWmma64");
  EXPECT(SelectBf16LinearPath(64, I, false, false, false) == Bf16LinearPath::kWmma128,
         "bulk_prefill=false R=64 uses kWmma128");

  // Regression for C2: PrefillMoeHalf router input must read xh_ iff HcRead ran bulk prefill with half_only=true.
  EXPECT(PrefillRouterUsesXh(true, true), "bulk prefill + half_only=true -> router reads xh_");
  EXPECT(!PrefillRouterUsesXh(false, true), "bulk prefill + half_only=false -> router reads x_");
  EXPECT(!PrefillRouterUsesXh(true, false), "non-bulk HcRead + half_only=true -> router reads x_");
  EXPECT(!PrefillRouterUsesXh(false, false), "non-bulk HcRead + half_only=false -> router reads x_");
}

void TestExl3K4FourWindowExtract() {
  // Regression for C1: verify 4-window alignbit(w0, w1, {12, 8, 4, 0}) matches 64-bit EXL3 K=4 bit extraction
  // (W64 = (w0 << 32) | w1, shift = 20 -> state j = bits [20+4j .. 35+4j] from MSB).
  auto alignbit = [](uint32_t src0, uint32_t src1, uint32_t amt) -> uint32_t {
    const uint64_t combined = (static_cast<uint64_t>(src0) << 32) | static_cast<uint64_t>(src1);
    return static_cast<uint32_t>(combined >> (amt & 31u));
  };
  auto check_pair = [&](uint32_t w0, uint32_t w1) {
    const uint64_t W64 = (static_cast<uint64_t>(w0) << 32) | static_cast<uint64_t>(w1);
    uint16_t ref[8];
    for (int j = 0; j < 8; ++j) {
      // shift = 20, end = 20 + j*4 + 16 = 36 + 4*j -> shift right by 64 - end = 28 - 4*j.
      ref[j] = static_cast<uint16_t>((W64 >> (28 - 4 * j)) & 0xFFFFu);
    }
    const uint32_t q[4] = {alignbit(w0, w1, 12u), alignbit(w0, w1, 8u), alignbit(w0, w1, 4u), w1};
    for (int i = 0; i < 4; ++i) {
      const uint16_t hi = static_cast<uint16_t>(q[i] >> 16);
      const uint16_t lo = static_cast<uint16_t>(q[i] & 0xFFFFu);
      EXPECT(hi == ref[i], "EXL3 K=4 high half state matches reference");
      EXPECT(lo == ref[i + 4], "EXL3 K=4 low half state matches reference");
    }
  };
  // Exact counterexample from Round 1 review + deterministic pseudo-random pairs.
  check_pair(0x00000000u, 0x00001234u);
  check_pair(0xFFFFFFFFu, 0x00000000u);
  check_pair(0x12345678u, 0x9ABCDEF0u);
  uint64_t rng = 0x9E3779B97F4A7C15ULL;
  for (int t = 0; t < 1000; ++t) {
    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t w0 = static_cast<uint32_t>(rng >> 32);
    const uint32_t w1 = static_cast<uint32_t>(rng & 0xFFFFFFFFu);
    check_pair(w0, w1);
  }
}

void TestRouterBf16ToF16ParityGate() {
  using namespace crucible;
  // Regression for R2-H2: Concat16 rounds BF16 -> F16 via Bf16ToHalf. QueueRouterHuff must apply the same
  // Bf16ToHalf rounding before F16RoundTripsExactThroughBf16 so R <= 32 and R > 32 see bit-identical weights.
  uint16_t f16 = 0;
  bool exact = false;
  // 0x3280 (2^-26) flushes to F16 +0.0f; exact round-trip gives BF16 +0.0f (matches Concat16).
  EXPECT(Bf16ToHalf(0x3280u, &f16, &exact), "BF16 0x3280 converts to finite F16");
  EXPECT(f16 == 0x0000u && !exact, "BF16 0x3280 flushes to F16 0x0000");
  uint16_t bf = 0;
  EXPECT(huff_bf16::F16RoundTripsExactThroughBf16(f16, bf) && bf == 0x0000u, "F16 0x0000 round-trips to BF16 0x0000");

  // 0x3681 (64.5 * 2^-24): Bf16ToHalf rounds to F16 subnormal 0x0040 (64 * 2^-24 = 2^-18); round-tripping
  // through F16 produces BF16 0x3680 (matching Concat16 bit-for-bit instead of keeping unrounded 0x3681).
  EXPECT(Bf16ToHalf(0x3681u, &f16, &exact), "BF16 0x3681 converts to finite F16 subnormal");
  EXPECT(f16 == 0x0040u && !exact, "BF16 0x3681 rounds to F16 0x0040");
  EXPECT(huff_bf16::F16RoundTripsExactThroughBf16(f16, bf) && bf == 0x3680u,
         "F16 0x0040 maps to BF16 0x3680 matching Concat16");

  // Native F16 subnormal 0x0101 (257 * 2^-24, 9-bit significand) MUST be rejected by 0-ULP gate.
  EXPECT(!huff_bf16::F16RoundTripsExactThroughBf16(0x0101u, bf), "F16 0x0101 subnormal rejected by 0-ULP gate");

  // Normal BF16 value 0x3F80 (1.0f): exact in F16 and exact back to BF16.
  EXPECT(Bf16ToHalf(0x3F80u, &f16, &exact) && exact && f16 == 0x3C00u, "BF16 1.0f exact in F16");
  EXPECT(huff_bf16::F16RoundTripsExactThroughBf16(f16, bf) && bf == 0x3F80u, "F16 1.0f round-trips to BF16 1.0f");
}

}  // namespace

int main() {
  TestLpddr5xStridePadding();
  TestFp8MoeMallBands();
  TestBf16LinearViewAndRouterDispatch();
  TestExl3K4FourWindowExtract();
  TestRouterBf16ToF16ParityGate();
  if (g_failures == 0) {
    std::printf("stride_mall_v0452_test: ALL PASS\n");
    return 0;
  }
  std::fprintf(stderr, "stride_mall_v0452_test: %d FAILURES\n", g_failures);
  return 1;
}
