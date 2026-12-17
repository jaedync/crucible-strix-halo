// Exact mul1 decode for one wave32. Each tile advances two independent FP32 chains.
#pragma once
#include "lane_window.h"

#ifdef __HIPCC__
#include "exl3_gemv.h"
#define SUB2_HD __host__ __device__ __forceinline__
#else
#define SUB2_HD inline
#endif

namespace crucible::sub2 {

template <int K>
SUB2_HD constexpr int Offset(int j) {
  static_assert(K == 1 || K == 15 || K == 2);
  return K == 15 ? j + (j + 1) / 2 : j * K;
}

// Two states 16 bits apart occupy the high and low halves of a single funnel shift.
template <int K>
struct PairedWindow {
  static_assert(K == 1 || K == 2);
  static constexpr int T = TileDwords(K);

  // Integer widths: split the two columns between lanes. Pair q with q + 2 (K1)
  // or q + 1 (K2), since the two streams start 8 * K bits per q apart.
  SUB2_HD static int First(int lane) { return (lane & 1) * K; }
  SUB2_HD static int Second(int lane) { return First(lane) + 2 / K; }

  // Store the two activation pairs for both halves together. A lane can then
  // read all four operands with one aligned LDS instruction.
  SUB2_HD static int ActivationSlot(int i) {
    const int q = i & 3;
    return (i & ~7) + (q / K % 2) * 4 + (i & 4) / 2 + (q / (2 / K)) % 2;
  }

  SUB2_HD static uint32_t Word(const uint32_t* tile, int lane, int j) {
    const LaneWindow<K> win((lane & ~3) + First(lane));
    const int column = (lane >> 1) & 1;
    const int shift = 32 - win.shift - (4 * column + j) * K;
    return AlignBit(tile[win.d0], tile[(win.d0 + 1) % T], shift);
  }
};

#ifdef __HIPCC__
// Issue all eight independent high products before the dependent multiply-adds.
// This uses the order from TileMulPairsSched (prefill_moe_tile.h), but keeps the
// constants in SGPRs instead of appending literals to the unrolled instructions.
__device__ __forceinline__ void ScheduledPairs(const uint32_t s[8], __half2 P[4]) {
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7, o[4];
  asm("v_pk_mul_lo_u16 %[t0], %[s0], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t1], %[s1], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t2], %[s2], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t3], %[s3], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t4], %[s4], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t5], %[s5], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t6], %[s6], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t7], %[s7], %[m] op_sel_hi:[0,1]\n\t"
      "v_mad_u32_u16 %[t0], %[s0].h, %[mlo], %[t0]\n\t"
      "v_mad_u32_u16 %[t2], %[s2].l, %[mlo], %[t2]\n\t"
      "v_mad_u32_u16 %[t4], %[s4].l, %[mlo], %[t4]\n\t"
      "v_mad_u32_u16 %[t6], %[s6].l, %[mlo], %[t6]\n\t"
      "v_mad_u32_u16 %[t1], %[s1].l, %[mlo], %[t1]\n\t"
      "v_sad_u8 %[t0], %[t0], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t3], %[s3].l, %[mlo], %[t3]\n\t"
      "v_sad_u8 %[t2], %[t2], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t5], %[s5].l, %[mlo], %[t5]\n\t"
      "v_sad_u8 %[t4], %[t4], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t7], %[s7].l, %[mlo], %[t7]\n\t"
      "v_sad_u8 %[t6], %[t6], 0, %[base]\n\t"
      "v_sad_hi_u8 %[t1], %[t1], 0, %[t0]\n\t"
      "v_sad_hi_u8 %[t3], %[t3], 0, %[t2]\n\t"
      "v_sad_hi_u8 %[t5], %[t5], 0, %[t4]\n\t"
      "v_sad_hi_u8 %[t7], %[t7], 0, %[t6]\n\t"
      "v_pk_fma_f16 %[o0], %[t1], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o1], %[t3], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o2], %[t5], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o3], %[t7], %[inv], %[bias]"
      : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [t4] "=&v"(t4), [t5] "=&v"(t5),
        [t6] "=&v"(t6), [t7] "=&v"(t7), [o0] "=v"(o[0]), [o1] "=v"(o[1]), [o2] "=v"(o[2]), [o3] "=v"(o[3])
      : [s0] "v"(s[0]), [s1] "v"(s[1]), [s2] "v"(s[2]), [s3] "v"(s[3]), [s4] "v"(s[4]), [s5] "v"(s[5]),
        [s6] "v"(s[6]), [s7] "v"(s[7]), [m] "s"(kMul1 & 0xffff0000u), [inv] "s"(0x1eee1eeeu),
        [mlo] "s"(kMul1 & 65535u), [base] "s"(0x64006400u), [bias] "s"(0xc931c931u));
#pragma unroll
  for (int i = 0; i < 4; ++i) P[i] = __builtin_bit_cast(__half2, o[i]);
}

// The next two LDS reads can overlap the current dot pair. Reusing one
// quartet forces LLVM to copy the prefetched operands before every tile.
__device__ __forceinline__ void StripedDots(const uint32_t s[4], U32x4 x, int bank, float& lo, float& hi) {
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
  register uint32_t w0 asm("v40"), w1 asm("v41"), w2 asm("v42"), w3 asm("v43");
  asm("v_pk_mul_lo_u16 %[t0], %[s0], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t1], %[s1], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t2], %[s2], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t3], %[s3], %[m] op_sel_hi:[1,1]\n\t"
      "v_pk_mul_lo_u16 %[t4], %[s0], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t5], %[s1], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t6], %[s2], %[m] op_sel_hi:[0,1]\n\t"
      "v_pk_mul_lo_u16 %[t7], %[s3], %[m] op_sel_hi:[0,1]\n\t"
      "v_mad_u32_u16 %[t0], %[s0].h, %[mlo], %[t0]\n\t"
      "v_mad_u32_u16 %[t2], %[s2].h, %[mlo], %[t2]\n\t"
      "v_mad_u32_u16 %[t4], %[s0].l, %[mlo], %[t4]\n\t"
      "v_mad_u32_u16 %[t6], %[s2].l, %[mlo], %[t6]\n\t"
      "v_mad_u32_u16 %[t1], %[s1].h, %[mlo], %[t1]\n\t"
      "v_sad_u8 %[t0], %[t0], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t3], %[s3].h, %[mlo], %[t3]\n\t"
      "v_sad_u8 %[t2], %[t2], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t5], %[s1].l, %[mlo], %[t5]\n\t"
      "v_sad_u8 %[t4], %[t4], 0, %[base]\n\t"
      "v_mad_u32_u16 %[t7], %[s3].l, %[mlo], %[t7]\n\t"
      "v_sad_u8 %[t6], %[t6], 0, %[base]\n\t"
      "v_sad_hi_u8 %[t1], %[t1], 0, %[t0]\n\t"
      "v_sad_hi_u8 %[t3], %[t3], 0, %[t2]\n\t"
      "v_sad_hi_u8 %[t5], %[t5], 0, %[t4]\n\t"
      "v_sad_hi_u8 %[t7], %[t7], 0, %[t6]\n\t"
      "v_pk_fma_f16 %[o0], %[t1], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o1], %[t3], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o2], %[t5], %[inv], %[bias]\n\t"
      "v_pk_fma_f16 %[o3], %[t7], %[inv], %[bias]"
      : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3), [t4] "=&v"(t4), [t5] "=&v"(t5),
        [t6] "=&v"(t6), [t7] "=&v"(t7), [o0] "=&v"(w0), [o1] "=&v"(w2), [o2] "=&v"(w1), [o3] "=&v"(w3)
      : [s0] "v"(s[0]), [s1] "v"(s[1]), [s2] "v"(s[2]), [s3] "v"(s[3]),
        [m] "s"(kMul1 & 0xffff0000u), [inv] "s"(0x1eee1eeeu),
        [mlo] "s"(kMul1 & 65535u), [base] "s"(0x64006400u), [bias] "s"(0xc931c931u));
  register float a asm("v38") = lo, b asm("v39") = hi;
#define SUB2_DOT_QUARTET(X0, X1, X2, X3)                                                         \
  register uint32_t x0 asm(X0) = x[0], x1 asm(X1) = x[1], x2 asm(X2) = x[2], x3 asm(X3) = x[3];   \
  asm("v_dual_dot2acc_f32_f16 %0, %2, %6 :: v_dual_dot2acc_f32_f16 %1, %3, %7\n\t"               \
      "v_dual_dot2acc_f32_f16 %0, %4, %8 :: v_dual_dot2acc_f32_f16 %1, %5, %9"                   \
      : "+v"(a), "+v"(b) : "v"(w0), "v"(w1), "v"(w2), "v"(w3), "v"(x0), "v"(x1), "v"(x2), "v"(x3))
  if (bank == 0) {
    SUB2_DOT_QUARTET("v24", "v25", "v26", "v27");
  } else if (bank == 1) {
    SUB2_DOT_QUARTET("v28", "v29", "v30", "v31");
  } else {
    SUB2_DOT_QUARTET("v32", "v33", "v34", "v35");
  }
#undef SUB2_DOT_QUARTET
  lo = a;
  hi = b;
}

template <int K>
__device__ __forceinline__ void PairedStep(const uint32_t* src, const uint32_t* xs, int lane, int tile,
                                          float& lo, float& hi) {
  uint32_t words[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) words[j] = PairedWindow<K>::Word(src, lane, j);
  const auto act = reinterpret_cast<const U32x4*>(xs)[tile * 2 + (lane & 1)];
  StripedDots(words, act, tile % 3, lo, hi);
}

template <int K>
__device__ __forceinline__ void ScheduledLane(uint32_t u, uint32_t v, int shift, __half2 p[4]) {
  const uint32_t bits = AlignBit(u, v, 32 - shift);
  uint32_t states[8];
  states[0] = bits;
#pragma unroll
  for (int j = 1; j < 8; ++j) states[j] = bits >> (16 - Offset<K>(j));
  ScheduledPairs(states, p);
}

// Preserve the reference tree (q0 + q1) + (q2 + q3), including the order of each add.
template <int K>
__device__ __forceinline__ void PairedFinish(float a, float b, int lane, float* dst) {
  if constexpr (K == 1) {
    a += __shfl_xor(a, 1);
    b += __shfl_xor(b, 1);
    a += b;
  } else {
    a += b;
    a += __shfl_xor(a, 1);
  }
  if (!(lane & 1)) dst[(lane >> 2) + ((lane & 2) << 2)] = a;
}

#endif
}  // namespace crucible::sub2
#undef SUB2_HD
