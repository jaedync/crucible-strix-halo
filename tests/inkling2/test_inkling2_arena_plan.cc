// Pure host C++20 unit test for Inkling 2 Mini/Tiny 3-arena planner and EXL3 tile repacking.
#include "../../engine/model/inkling2/arena_plan.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace crucible::inkling2;

static void TestMiniExl3Plan() {
  const auto plan = PlanInkling2Exl3Arenas(kInkling2Mini, /*attn_k=*/8, /*head_k=*/6, /*moe_k=*/4,
                                          /*embed_k=*/6, /*unembed_padded_vocab=*/201088);
  assert(plan.arena0_moe_layers.size() == 24);
  assert(plan.AllocationCount() == 26);  // 24 MoE layer arenas + 1 attn/head + 1 small/embed
  for (size_t b : plan.arena0_moe_layers) {
    assert(b > 0 && (b % kGpuWeightAlign) == 0);
    // ~430 MiB per layer at 4 bpw (128 experts x 3 projections of 2304x1152).
    assert(b > (400ULL << 20) && b < (500ULL << 20));
  }
  assert((plan.arena1_attn_head % kGpuWeightAlign) == 0);
  // 24 layers x 6 attn linears @ K=8 + unembed @ K=6 (~1.0 GiB).
  assert(plan.arena1_attn_head > (850ULL << 20) && plan.arena1_attn_head < (1400ULL << 20));
  assert((plan.arena2_small_embed % kGpuWeightAlign) == 0);
  // QuantEmbedding + strict-FP32 small tensors (~400-500 MiB).
  assert(plan.arena2_small_embed > (300ULL << 20) && plan.arena2_small_embed < (700ULL << 20));
  assert(plan.TotalBytes() > (11ULL << 30) && plan.TotalBytes() < (14ULL << 30));
  std::printf("PASS: TestMiniExl3Plan (allocs=%zu, total=%.2f GiB, moe_layer=%.1f MiB, a1=%.1f MiB, a2=%.1f MiB)\n",
              plan.AllocationCount(), double(plan.TotalBytes()) / double(1ULL << 30),
              double(plan.arena0_moe_layers[0]) / double(1ULL << 20),
              double(plan.arena1_attn_head) / double(1ULL << 20),
              double(plan.arena2_small_embed) / double(1ULL << 20));
}

static void TestTinyDensePlan() {
  const auto plan = PlanInkling2DenseArenas(kInkling2Tiny);
  assert(plan.arena0_moe_layers.size() == 8);
  assert(plan.AllocationCount() == 10);
  for (size_t b : plan.arena0_moe_layers) assert(b > 0 && (b % kGpuWeightAlign) == 0);
  assert(plan.arena1_attn_head > 0 && (plan.arena1_attn_head % kGpuWeightAlign) == 0);
  assert(plan.arena2_small_embed > 0 && (plan.arena2_small_embed % kGpuWeightAlign) == 0);
  std::printf("PASS: TestTinyDensePlan (allocs=%zu, total=%zu bytes)\n",
              plan.AllocationCount(), plan.TotalBytes());
}

static void TestRepackExl3Tiles() {
  constexpr int I = 128;
  constexpr int O = 256;
  for (int k : {2, 4, 6, 8}) {
    const int A = I / 16;
    const int B = O / 16;
    const size_t T = size_t(8 * k);
    std::vector<uint32_t> src(size_t(A * B) * T);
    for (int a = 0; a < A; ++a) {
      for (int b = 0; b < B; ++b) {
        const size_t tile = size_t(a) * size_t(B) + size_t(b);
        for (size_t d = 0; d < T; ++d) {
          src[tile * T + d] = uint32_t((a << 20) | (b << 10) | int(d));
        }
      }
    }
    std::vector<uint32_t> dst(src.size(), 0u);
    RepackExl3TrellisToCrucible(reinterpret_cast<const uint8_t*>(src.data()), I, O, k, dst.data());
    for (int b = 0; b < B; ++b) {
      for (int a = 0; a < A; ++a) {
        const size_t tile = size_t(b) * size_t(A) + size_t(a);
        for (size_t d = 0; d < T; ++d) {
          const uint32_t want = uint32_t((a << 20) | (b << 10) | int(d));
          assert(dst[tile * T + d] == want);
        }
      }
    }
  }
  std::printf("PASS: TestRepackExl3Tiles\n");
}

static void TestInvalidInputsRejected() {
  bool threw = false;
  try {
    (void)Exl3MatrixBytes(128, 128, 1);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)Exl3MatrixBytes(128, 128, 9);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)Exl3MatrixBytes(130, 128, 4);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)CheckedAddBytes(std::numeric_limits<size_t>::max(), 1);
  } catch (const std::overflow_error&) {
    threw = true;
  }
  assert(threw);

  threw = false;
  try {
    (void)CheckedMulBytes(std::numeric_limits<size_t>::max() / 2 + 1, 2);
  } catch (const std::overflow_error&) {
    threw = true;
  }
  assert(threw);
  std::printf("PASS: TestInvalidInputsRejected\n");
}

int main() {
  TestMiniExl3Plan();
  TestTinyDensePlan();
  TestRepackExl3Tiles();
  TestInvalidInputsRejected();
  return 0;
}
