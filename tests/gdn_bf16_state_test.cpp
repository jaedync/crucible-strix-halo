// CPU unit and numerical precision tests for BF16 GDN recurrent state (engine/layers/gdn_state_bf16.h).
// Tests:
//   1. Exact BF16 round-to-nearest-even (RNE) edge cases: +/-0, ties to even/odd, overflow, +/-Inf, NaN.
//   2. Per-layer and per-stream DRAM byte savings for both head counts.
//   3. 64-step GDN recurrent decode precision: 100% FP32 arithmetic with BF16 state load/store vs FP32 reference,
//      confirming small, non-divergent max abs and relative L2 error on outputs and state.
//   4. Switch semantics for CRUCIBLE_GDN_STATE_BF16 (including CRUCIBLE_EXACT=1 override and invalid input).
#include "../engine/gfx1151/limits.h"
#include "../engine/layers/gdn_state_bf16.h"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace crucible;

namespace {

// Deterministic xorshift64* PRNG for reproducible test vectors.
struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  uint64_t NextU64() {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545f4914f6cdd1dull;
  }
  float Uniform(float lo, float hi) {
    const double u = double(NextU64() >> 11) * (1.0 / double(1ull << 53));
    return float(lo + (hi - lo) * u);
  }
};

void TestBf16RneRounding() {
  // Exact zero and negative zero.
  assert(FloatToBf16Rne(0.0f) == 0x0000u);
  assert(FloatToBf16Rne(-0.0f) == 0x8000u);
  assert(std::bit_cast<uint32_t>(Bf16ToFloat(0x0000u)) == 0x00000000u);
  assert(std::bit_cast<uint32_t>(Bf16ToFloat(0x8000u)) == 0x80000000u);

  // Exact ties: halfway (low 16 bits == 0x8000) rounds to even LSB.
  const float tie_even = std::bit_cast<float>(0x3f808000u);  // 1.0 + 0.5 ulp_bf16, lsb=0 -> 0x3f80
  const float tie_odd = std::bit_cast<float>(0x3f818000u);   // lsb=1 -> 0x3f82
  const float above_half = std::bit_cast<float>(0x3f808001u);  // > halfway -> 0x3f81
  const float below_half = std::bit_cast<float>(0x3f807fffu);  // < halfway -> 0x3f80
  assert(FloatToBf16Rne(tie_even) == 0x3f80u);
  assert(FloatToBf16Rne(tie_odd) == 0x3f82u);
  assert(FloatToBf16Rne(above_half) == 0x3f81u);
  assert(FloatToBf16Rne(below_half) == 0x3f80u);

  // Negative ties round to even LSB as well.
  assert(FloatToBf16Rne(std::bit_cast<float>(0xbf808000u)) == 0xbf80u);
  assert(FloatToBf16Rne(std::bit_cast<float>(0xbf818000u)) == 0xbf82u);

  // Infinities and overflow to infinity.
  assert(FloatToBf16Rne(std::numeric_limits<float>::infinity()) == 0x7f80u);
  assert(FloatToBf16Rne(-std::numeric_limits<float>::infinity()) == 0xff80u);
  assert(FloatToBf16Rne(std::bit_cast<float>(0x7f7fffffu)) == 0x7f80u);  // max finite rounds to +Inf
  assert(std::isinf(Bf16ToFloat(0x7f80u)) && Bf16ToFloat(0x7f80u) > 0.0f);
  assert(std::isinf(Bf16ToFloat(0xff80u)) && Bf16ToFloat(0xff80u) < 0.0f);

  // Signaling and quiet NaNs must stay NaN (never become infinity).
  const uint16_t snan_bf16 = FloatToBf16Rne(std::bit_cast<float>(0x7f800001u));
  const uint16_t qnan_bf16 = FloatToBf16Rne(std::numeric_limits<float>::quiet_NaN());
  assert(std::isnan(Bf16ToFloat(snan_bf16)));
  assert(std::isnan(Bf16ToFloat(qnan_bf16)));

  // Round-trip of every exact BF16 finite value is bit-identical.
  for (uint32_t b = 0; b <= 0xffffu; ++b) {
    const uint16_t h = static_cast<uint16_t>(b);
    const float f = Bf16ToFloat(h);
    if (std::isnan(f)) {
      assert(std::isnan(Bf16ToFloat(FloatToBf16Rne(f))));
      assert(std::isnan(RoundBf16Rne(f)));
    } else {
      assert(FloatToBf16Rne(f) == h);
      assert(std::bit_cast<uint32_t>(RoundBf16Rne(f)) == std::bit_cast<uint32_t>(f));
    }
  }
}

void TestByteSavings() {
  constexpr size_t layers = kLayers - kLayers / kQsaPeriod;
  constexpr size_t fp32_matrix_bytes = size_t(kGdnStateFloats) * sizeof(float);
  constexpr size_t bf16_matrix_bytes = size_t(kGdnStateFloats) * sizeof(uint16_t);
  static_assert(fp32_matrix_bytes == (kGdnHeads == 32 ? 2097152 : 3145728));
  static_assert(bf16_matrix_bytes == (kGdnHeads == 32 ? 1048576 : 1572864));
  static_assert(bf16_matrix_bytes % 256 == 0);
  static_assert(kGdnStateBf16Bytes == bf16_matrix_bytes + size_t(kGdnScaleFloats) * sizeof(float));
  static_assert(kGdnStateBf16TagOffset == kGdnStateFloats + kGdnScaleFloats - 1);
  constexpr size_t saved_rw_per_stream = layers * 2 * (fp32_matrix_bytes - bf16_matrix_bytes);
  static_assert(saved_rw_per_stream == (kGdnHeads == 32 ? 62914560ull : 113246208ull));
}

// Single-head GDN recurrent step matching engine/layers/ops.h GdnKernel arithmetic:
//   S *= decay
//   mem_j = sum_i S[i, j] * k[i]
//   delta_j = beta * (v[j] - mem_j)
//   S[i, j] += k[i] * delta_j
//   y_j = sum_i S[i, j] * q[i]
// FP32 arithmetic inside; BF16 variant converts ONLY at state load and state store.
void Test64StepRecurrencePrecision() {
  constexpr int D = kGdnDim;  // 128
  constexpr int kSteps = 64;
  Rng rng;

  // Start from a realistic non-zero warm state (as after prompt prefill).
  std::vector<float> s_fp32(D * D);
  std::vector<uint16_t> s_bf16(D * D);
  for (int idx = 0; idx < D * D; ++idx) {
    const float v = rng.Uniform(-0.15f, 0.15f);
    s_fp32[idx] = v;
    s_bf16[idx] = FloatToBf16Rne(v);
  }

  double max_y_abs = 0.0;
  double max_y_rel_l2 = 0.0;
  double first_half_rel = 0.0;
  double second_half_rel = 0.0;

  std::array<float, D> q{}, k{}, v{};
  std::array<float, D> y_ref{}, y_bf16{};

  for (int step = 0; step < kSteps; ++step) {
    // Realistic L2-normalized k, scaled L2-normalized q (1/sqrt(128)), and bounded v.
    float sq = 0.0f, sk = 0.0f;
    for (int i = 0; i < D; ++i) {
      q[i] = rng.Uniform(-1.0f, 1.0f);
      k[i] = rng.Uniform(-1.0f, 1.0f);
      v[i] = rng.Uniform(-0.5f, 0.5f);
      sq += q[i] * q[i];
      sk += k[i] * k[i];
    }
    const float inv_q = (1.0f / std::sqrt(sq + kEps)) * kHadNorm;
    const float inv_k = 1.0f / std::sqrt(sk + kEps);
    for (int i = 0; i < D; ++i) {
      q[i] *= inv_q;
      k[i] *= inv_k;
    }
    // Realistic GDN decay in [0.85, 0.995] and beta in [0.05, 0.6].
    const float decay = rng.Uniform(0.85f, 0.995f);
    const float beta = rng.Uniform(0.05f, 0.60f);

    // 1. FP32 reference step.
    for (int j = 0; j < D; ++j) {
      float mem = 0.0f;
      for (int i = 0; i < D; ++i) {
        s_fp32[i * D + j] *= decay;
        mem += s_fp32[i * D + j] * k[i];
      }
      const float delta = beta * (v[j] - mem);
      float y = 0.0f;
      for (int i = 0; i < D; ++i) {
        s_fp32[i * D + j] += k[i] * delta;
        y += s_fp32[i * D + j] * q[i];
      }
      y_ref[j] = y;
    }

    // 2. BF16 state load -> 100% FP32 arithmetic -> BF16 RNE state store.
    for (int j = 0; j < D; ++j) {
      float col[D];
      for (int i = 0; i < D; ++i) col[i] = Bf16ToFloat(s_bf16[i * D + j]);
      float mem = 0.0f;
      for (int i = 0; i < D; ++i) {
        col[i] *= decay;
        mem += col[i] * k[i];
      }
      const float delta = beta * (v[j] - mem);
      float y = 0.0f;
      for (int i = 0; i < D; ++i) {
        col[i] += k[i] * delta;
        y += col[i] * q[i];
      }
      y_bf16[j] = y;
      for (int i = 0; i < D; ++i) s_bf16[i * D + j] = FloatToBf16Rne(col[i]);
    }

    double err_sq = 0.0, ref_sq = 0.0;
    for (int j = 0; j < D; ++j) {
      const double diff = std::abs(double(y_bf16[j]) - double(y_ref[j]));
      if (diff > max_y_abs) max_y_abs = diff;
      err_sq += diff * diff;
      ref_sq += double(y_ref[j]) * double(y_ref[j]);
    }
    const double rel_l2 = std::sqrt(err_sq) / std::max(std::sqrt(ref_sq), 1e-12);
    if (rel_l2 > max_y_rel_l2) max_y_rel_l2 = rel_l2;
    if (step < kSteps / 2) first_half_rel = std::max(first_half_rel, rel_l2);
    else second_half_rel = std::max(second_half_rel, rel_l2);
  }

  // Final state relative L2 error across all 128 x 128 entries.
  double s_err_sq = 0.0, s_ref_sq = 0.0, s_max_abs = 0.0;
  for (int idx = 0; idx < D * D; ++idx) {
    const double b = double(Bf16ToFloat(s_bf16[idx]));
    const double r = double(s_fp32[idx]);
    const double d = std::abs(b - r);
    if (d > s_max_abs) s_max_abs = d;
    s_err_sq += d * d;
    s_ref_sq += r * r;
  }
  const double state_rel_l2 = std::sqrt(s_err_sq) / std::max(std::sqrt(s_ref_sq), 1e-12);

  std::printf("gdn_bf16_state_test: 64-step max_y_abs=%.6g max_y_rel_l2=%.6g state_max_abs=%.6g state_rel_l2=%.6g "
              "(half1=%.6g half2=%.6g)\n",
              max_y_abs, max_y_rel_l2, s_max_abs, state_rel_l2, first_half_rel, second_half_rel);

  // BF16 has ~0.0039 relative precision (7 mantissa bits); over 64 contractive GDN steps,
  // error must stay well under 2% relative L2 and non-divergent.
  assert(std::isfinite(max_y_abs) && max_y_abs < 5e-3);
  assert(std::isfinite(max_y_rel_l2) && max_y_rel_l2 < 2e-2);
  assert(std::isfinite(state_rel_l2) && state_rel_l2 < 2e-2);
  assert(second_half_rel < 2e-2);
}

void TestInPlaceRoundTripInvariant() {
  // Verify PackBf16x2Rne / UnpackBf16x2 bit-exactness.
  {
    const float a = -0.1234567f, b = 3.1415926f;
    const uint32_t w = PackBf16x2Rne(a, b);
    float ua = 0.0f, ub = 0.0f;
    UnpackBf16x2(w, ua, ub);
    assert(std::bit_cast<uint32_t>(ua) == std::bit_cast<uint32_t>(Bf16ToFloat(FloatToBf16Rne(a))));
    assert(std::bit_cast<uint32_t>(ub) == std::bit_cast<uint32_t>(Bf16ToFloat(FloatToBf16Rne(b))));
  }

  // Regression check for WAR aliasing and 8-row packed layout across all heads (including head 2, index 33024):
  // when all waves synchronize per head, ascending FP32 -> packed BF16 and descending packed BF16 -> FP32
  // produce a bit-exact roundtrip across all state elements with zero scratch.
  Rng rng;
  std::vector<float> orig(kGdnStateFloats);
  for (int i = 0; i < kGdnStateFloats; ++i) orig[i] = rng.Uniform(-0.25f, 0.25f);
  std::vector<float> buf = orig;
  auto* bf16_view = reinterpret_cast<uint16_t*>(buf.data());
  constexpr int kElemsPerHead = kGdnDim * kGdnDim;

  // Ascending FP32 -> packed BF16 (synchronized per head).
  for (int h = 0; h < kGdnHeads; ++h) {
    std::vector<uint16_t> stage(kElemsPerHead);
    for (int i = 0; i < kGdnDim; ++i) {
      for (int j = 0; j < kGdnDim; ++j) {
        const size_t local_packed = ((size_t(i >> 3) * kGdnDim + j) * kGdnBf16PackRows) + (i & 7);
        stage[local_packed] = FloatToBf16Rne(buf[(size_t(h) * kGdnDim + i) * kGdnDim + j]);
      }
    }
    for (int k = 0; k < kElemsPerHead; ++k) bf16_view[size_t(h) * kElemsPerHead + k] = stage[k];
  }
  for (int h = 0; h < kGdnHeads; ++h) {
    for (int i = 0; i < kGdnDim; ++i) {
      for (int j = 0; j < kGdnDim; ++j) {
        const size_t flat = (size_t(h) * kGdnDim + i) * kGdnDim + j;
        assert(bf16_view[GdnBf16PackedIndex(h, i, j)] == FloatToBf16Rne(orig[flat]));
      }
    }
  }

  // Descending packed BF16 -> FP32 (synchronized per head).
  for (int h = kGdnHeads - 1; h >= 0; --h) {
    std::vector<float> stage(kElemsPerHead);
    for (int i = 0; i < kGdnDim; ++i) {
      for (int j = 0; j < kGdnDim; ++j) {
        const size_t local_packed = ((size_t(i >> 3) * kGdnDim + j) * kGdnBf16PackRows) + (i & 7);
        stage[size_t(i) * kGdnDim + j] = Bf16ToFloat(bf16_view[size_t(h) * kElemsPerHead + local_packed]);
      }
    }
    for (int k = 0; k < kElemsPerHead; ++k) buf[size_t(h) * kElemsPerHead + k] = stage[k];
  }
  for (int i = 0; i < kGdnStateFloats; ++i) {
    const float want = Bf16ToFloat(FloatToBf16Rne(orig[i]));
    assert(std::bit_cast<uint32_t>(buf[i]) == std::bit_cast<uint32_t>(want));
  }
}

void TestSwitchSemantics() {
  for (const char* value : std::array<const char*, 3>{nullptr, "", "auto"}) {
    if (value) setenv("CRUCIBLE_GDN_STATE_BF16", value, 1);
    else unsetenv("CRUCIBLE_GDN_STATE_BF16");
    for (const char* exact : {"0", "1"}) {
      setenv("CRUCIBLE_EXACT", exact, 1);
      ValidateNumericsSwitches();
      assert(GdnStateBf16On() == (*exact == '0'));
      assert(!GdnStateBf16On(/*use_pgdn=*/true));
    }
  }
  unsetenv("CRUCIBLE_EXACT");

  setenv("CRUCIBLE_GDN_STATE_BF16", "0", 1);
  assert(!GdnStateBf16On());

  setenv("CRUCIBLE_GDN_STATE_BF16", "1", 1);
  assert(GdnStateBf16On());
  assert(GdnStateBf16On(/*use_pgdn=*/true));  // Engine rejects this explicit conflict.

  // CRUCIBLE_EXACT=1 forces option A (default FP32 state) even when CRUCIBLE_GDN_STATE_BF16=1.
  setenv("CRUCIBLE_EXACT", "1", 1);
  assert(!GdnStateBf16On());

  unsetenv("CRUCIBLE_EXACT");
  setenv("CRUCIBLE_GDN_STATE_BF16", "2", 1);
  for (bool startup : {false, true}) {
    bool threw = false;
    try {
      if (startup) ValidateNumericsSwitches();
      else (void)GdnStateBf16On();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    assert(threw);
  }

  unsetenv("CRUCIBLE_GDN_STATE_BF16");
  unsetenv("CRUCIBLE_EXACT");
}

// Regression test for HIGH-12: rounding register state S to BF16 RNE after every replay row
// and every row r < R - 1 makes Chunk R=4 and Verify R=4 + Replay=3 bitwise identical to Serial R=1.
void TestSerialChunkVerifyReplayBitwiseInvariance() {
  constexpr int D = kGdnDim;
  constexpr int kSteps = 5;
  Rng rng;

  std::vector<uint16_t> init_state(D * D);
  for (int idx = 0; idx < D * D; ++idx) init_state[idx] = FloatToBf16Rne(rng.Uniform(-0.15f, 0.15f));

  std::array<std::array<float, D>, kSteps> q{}, k{}, v{};
  std::array<float, kSteps> decay{}, beta{};
  for (int s = 0; s < kSteps; ++s) {
    float sq = 0.0f, sk = 0.0f;
    for (int i = 0; i < D; ++i) {
      q[s][i] = rng.Uniform(-1.0f, 1.0f);
      k[s][i] = rng.Uniform(-1.0f, 1.0f);
      v[s][i] = rng.Uniform(-0.5f, 0.5f);
      sq += q[s][i] * q[s][i];
      sk += k[s][i] * k[s][i];
    }
    const float inv_q = (1.0f / std::sqrt(sq + kEps)) * kHadNorm;
    const float inv_k = 1.0f / std::sqrt(sk + kEps);
    for (int i = 0; i < D; ++i) {
      q[s][i] *= inv_q;
      k[s][i] *= inv_k;
    }
    decay[s] = rng.Uniform(0.85f, 0.995f);
    beta[s] = rng.Uniform(0.05f, 0.60f);
  }

  auto run_pass = [&](std::vector<uint16_t>& dram, int start_row, int R, int replay_start, int replay, int commit,
                      std::vector<std::array<float, D>>& outs) {
    outs.resize(R);
    for (int j = 0; j < D; ++j) {
      float S[D];
      for (int i = 0; i < D; ++i) S[i] = Bf16ToFloat(dram[i * D + j]);
      for (int rp = 0; rp < replay; ++rp) {
        const int idx = replay_start + rp;
        float mem = 0.0f;
        for (int i = 0; i < D; ++i) {
          S[i] *= decay[idx];
          mem += S[i] * k[idx][i];
        }
        const float delta = beta[idx] * (v[idx][j] - mem);
        for (int i = 0; i < D; ++i) S[i] += k[idx][i] * delta;
        for (int i = 0; i < D; ++i) S[i] = RoundBf16Rne(S[i]);
      }
      for (int r = 0; r < R; ++r) {
        const int idx = start_row + r;
        float mem = 0.0f;
        for (int i = 0; i < D; ++i) {
          S[i] *= decay[idx];
          mem += S[i] * k[idx][i];
        }
        const float delta = beta[idx] * (v[idx][j] - mem);
        float y = 0.0f;
        for (int i = 0; i < D; ++i) {
          S[i] += k[idx][i] * delta;
          y += S[i] * q[idx][i];
        }
        outs[r][j] = y;
        if (r == commit - 1) {
          for (int i = 0; i < D; ++i) dram[i * D + j] = FloatToBf16Rne(S[i]);
        }
        if (r < R - 1) {
          for (int i = 0; i < D; ++i) S[i] = RoundBf16Rne(S[i]);
        }
      }
    }
  };

  // Reference: 5 serial R=1 steps.
  std::vector<uint16_t> s_serial = init_state;
  std::vector<uint16_t> serial_state_4;
  std::array<std::array<float, D>, kSteps> serial_y{};
  for (int s = 0; s < kSteps; ++s) {
    std::vector<std::array<float, D>> out;
    run_pass(s_serial, s, 1, 0, 0, 1, out);
    serial_y[s] = out[0];
    if (s == 3) serial_state_4 = s_serial;
  }

  // Gate 2: Chunk R=4 (commit=4).
  std::vector<uint16_t> s_chunk = init_state;
  std::vector<std::array<float, D>> chunk_y;
  run_pass(s_chunk, 0, 4, 0, 0, 4, chunk_y);
  for (int r = 0; r < 4; ++r)
    for (int j = 0; j < D; ++j)
      assert(std::bit_cast<uint32_t>(chunk_y[r][j]) == std::bit_cast<uint32_t>(serial_y[r][j]));
  assert(s_chunk == serial_state_4);

  // Gate 3: Verify R=4 (commit=1) + Replay=3 R=1 (commit=1).
  std::vector<uint16_t> s_vr = init_state;
  std::vector<std::array<float, D>> ver_y, rep_y;
  run_pass(s_vr, 0, 4, 0, 0, 1, ver_y);
  for (int r = 0; r < 4; ++r)
    for (int j = 0; j < D; ++j)
      assert(std::bit_cast<uint32_t>(ver_y[r][j]) == std::bit_cast<uint32_t>(serial_y[r][j]));
  run_pass(s_vr, 4, 1, 1, 3, 1, rep_y);
  for (int j = 0; j < D; ++j)
    assert(std::bit_cast<uint32_t>(rep_y[0][j]) == std::bit_cast<uint32_t>(serial_y[4][j]));
  assert(s_vr == s_serial);
}

// Q4-01: EnsureGdnFp32 and MaterializeGdn must unpack BF16-tagged snapshots even when gdn_state_bf16_ is false.
void TestGdnStateTransitionPredicates() {
  for (bool gdn_state_bf16 : {false, true}) {
    for (bool gdn_bf16 : {false, true}) {
      for (bool gdn_bf16_unknown : {false, true}) {
        const bool want_unpack = gdn_bf16 || gdn_bf16_unknown;
        assert(NeedGdnUnpackToFp32(gdn_bf16, gdn_bf16_unknown) == want_unpack);
        assert(NeedGdnMaterializeFp32Unpack(gdn_state_bf16, gdn_bf16, gdn_bf16_unknown) ==
               (!gdn_state_bf16 && want_unpack));
        assert(NeedGdnPackToBf16(gdn_state_bf16, gdn_bf16, gdn_bf16_unknown) ==
               (gdn_state_bf16 && (!gdn_bf16 || gdn_bf16_unknown)));
      }
    }
  }
  // Exact regression case: FP32 mode (gdn_state_bf16=false) after restoring a snapshot (gdn_bf16_unknown=true).
  assert(NeedGdnUnpackToFp32(false, true));
  assert(NeedGdnMaterializeFp32Unpack(false, false, true));
  assert(!NeedGdnPackToBf16(false, false, true));
}

}  // namespace

int main() {
  TestBf16RneRounding();
  TestByteSavings();
  TestInPlaceRoundTripInvariant();
  Test64StepRecurrencePrecision();
  TestSwitchSemantics();
  TestSerialChunkVerifyReplayBitwiseInvariance();
  TestGdnStateTransitionPredicates();
  std::cout << "gdn_bf16_state_test: ok\n";
  return 0;
}
