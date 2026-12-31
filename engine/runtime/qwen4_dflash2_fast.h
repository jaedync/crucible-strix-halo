#pragma once

// Accelerated gfx1151 DFlash2 kernels (BF16 WMMA sliding-window GQA attention, single-launch fused Q4(Q)+Q8(KV),
// double-buffered R<=8 Q4 WMMA down_proj, deterministic 4-split Q4 conv_proj + prepare, 5-layer batched Q8
// CommitContext KV projection + write, and zero-scratch scalar-top4 Wave32 TopK16).
// DFlash2 block-diffusion speculative decoding: z-lab/dflash (MIT, https://github.com/z-lab/dflash).
// gfx1151 WMMA fragment layout and LDS bank-conflict avoidance: jhinpan/ROCmKernelWiki
// (Apache-2.0, https://github.com/jhinpan/ROCmKernelWiki).
// Included by engine/runtime/qwen4_dflash2.h after DFlashStep/DFlashExtras/DFlashRopeCosSin declarations.

// Included inside namespace crucible::qwen4 by qwen4_dflash2.h.
#ifdef __HIPCC__

struct DFlash5KvArgs {
  const uint4* wk[kDFlashLayers];
  const __half* sk[kDFlashLayers];
  const uint4* wv[kDFlashLayers];
  const __half* sv[kDFlashLayers];
  const uint16_t* k_norm[kDFlashLayers];
  uint16_t* k_cache[kDFlashLayers];
  uint16_t* v_cache[kDFlashLayers];
};

// By-value scalar Top-4 state (zero references, zero stack frame -> 0 scratch bytes!).
struct DFlashTop4 {
  float v0 = -INFINITY, v1 = -INFINITY, v2 = -INFINITY, v3 = -INFINITY;
  int i0 = -1, i1 = -1, i2 = -1, i3 = -1;
};

__device__ __attribute__((always_inline)) inline DFlashTop4 DFlashTopKPush4(DFlashTop4 s, float v, int idx) {
  if (!(v == v)) return s;
  if (!(s.i3 < 0 || v > s.v3 || (v == s.v3 && idx < s.i3))) return s;
  if (s.i0 < 0 || v > s.v0 || (v == s.v0 && idx < s.i0)) {
    return {v, s.v0, s.v1, s.v2, idx, s.i0, s.i1, s.i2};
  }
  if (s.i1 < 0 || v > s.v1 || (v == s.v1 && idx < s.i1)) {
    return {s.v0, v, s.v1, s.v2, s.i0, idx, s.i1, s.i2};
  }
  if (s.i2 < 0 || v > s.v2 || (v == s.v2 && idx < s.i2)) {
    return {s.v0, s.v1, v, s.v2, s.i0, s.i1, idx, s.i2};
  }
  return {s.v0, s.v1, s.v2, v, s.i0, s.i1, s.i2, idx};
}

// 1-wave (32-thread) zero-barrier, zero-LDS exact Top-16 chunk kernel (best for draft vocab V <= 32768).
__global__ void __launch_bounds__(32) DFlashTopK16WaveChunkKernel(
    const float* __restrict__ logits, int stride, int V,
    int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  const int ch = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const int chunk = (V + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  const int begin = ch * chunk, end = min(V, begin + chunk);
  const float* row = logits + (size_t)r * stride;
  const int out_base = (r * kDFlashTopKChunks + ch) * kDFlashSelTopK;

  DFlashTop4 top{};
  const int mis = int((reinterpret_cast<uintptr_t>(row + begin) & 15u) >> 2);
  const int base4 = begin + (mis ? (4 - mis) : 0);
  const int end4 = base4 < end ? (base4 + ((end - base4) & ~3)) : base4;
  for (int j = begin + lane; j < min(end, base4); j += 32) top = DFlashTopKPush4(top, row[j], j);
  for (int j = base4 + lane * 4; j < end4; j += 128) {
    const float4 q = *reinterpret_cast<const float4*>(row + j);
    top = DFlashTopKPush4(top, q.x, j);
    top = DFlashTopKPush4(top, q.y, j + 1);
    top = DFlashTopKPush4(top, q.z, j + 2);
    top = DFlashTopKPush4(top, q.w, j + 3);
  }
  for (int j = max(begin, end4) + lane; j < end; j += 32) top = DFlashTopKPush4(top, row[j], j);

  int cur = 0;
  float local = top.v0;
  int index = top.i0;
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    float bv = local;
    int bi = index;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float ov = __shfl_xor(bv, s);
      const int oi = __shfl_xor(bi, s);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
    }
    if (lane == 0) {
      tmp_ids[out_base + k] = bi;
      tmp_vals[out_base + k] = bv;
    }
    if (index >= 0 && index == bi) {
      ++cur;
      if (cur == 1) { local = top.v1; index = top.i1; }
      else if (cur == 2) { local = top.v2; index = top.i2; }
      else if (cur == 3) { local = top.v3; index = top.i3; }
      else {
        const float pv = local;
        const int pi = index;
        local = -INFINITY;
        index = -1;
        auto consider = [&](float v, int j) {
          if ((v == v) && (v < pv || (v == pv && j > pi))) {
            if (index < 0 || v > local || (v == local && j < index)) local = v, index = j;
          }
        };
        for (int j = begin + lane; j < min(end, base4); j += 32) consider(row[j], j);
        for (int j = base4 + lane * 4; j < end4; j += 128) {
          const float4 q = *reinterpret_cast<const float4*>(row + j);
          consider(q.x, j);
          consider(q.y, j + 1);
          consider(q.z, j + 2);
          consider(q.w, j + 3);
        }
        for (int j = max(begin, end4) + lane; j < end; j += 32) consider(row[j], j);
      }
    }
  }
}

// Load 16 BF16 elements from a 16-byte aligned LDS row into a 32-byte-aligned DFlashBf16x16 fragment
// without invoking over-aligned vector pointer dereference UB (Qs/Ks stride 272 B, VsT/Ps stride 48 B).
__device__ __forceinline__ DFlashBf16x16 LoadDFlashBf16x16Align16(const uint16_t* p) {
  const uint4* src = reinterpret_cast<const uint4*>(p);
  const uint4 pair[2] = {src[0], src[1]};
  DFlashBf16x16 out;
  __builtin_memcpy(&out, pair, sizeof(out));
  return out;
}

// One 16x16 BF16 WMMA attention tile step (S = Q @ K^T, wave-level online softmax, O = alpha*O + P @ V).
// Keeps live VGPRs low (~140, 0 spills) via sched_barrier between d-tiles and on-the-fly start_p arithmetic.
__device__ __forceinline__ void DFlashSlidingAttnWmmaTile(
    const uint16_t Qs[64][136], const uint16_t Ks[16][136], const uint16_t VsT[128][24],
    uint16_t Ps[4][16][24], int w, int half, int row16, int r0, int nr,
    int step_start, int end_ctx, float (&m)[8], float (&l)[8], DFlashF8 (&O)[8],
    int lim, int tile_base_p, bool is_blk) {
  DFlashF8 S = {};
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const DFlashBf16x16 qf = LoadDFlashBf16x16Align16(&Qs[w * 16 + row16][d * 16]);
    const DFlashBf16x16 kf = LoadDFlashBf16x16Align16(&Ks[row16][d * 16]);
    S = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qf, kf, S);
    __builtin_amdgcn_sched_barrier(0);
  }
  const int base_sp = end_ctx + r0 - kDFlashWindow + 1;
#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int u = (2 * z + half) & 7;
    const int sp = max(step_start, base_sp + u);
    const bool valid_k = (row16 < lim) && (u < nr) &&
        (is_blk ? (tile_base_p + row16 <= r0 + u) : (tile_base_p + row16 >= sp));
    const float sc = valid_k ? (S[z] * kDFlashAttnScaleLog2E) : -INFINITY;
    float rm = sc;
    rm = fmaxf(rm, __shfl_xor(rm, 1));
    rm = fmaxf(rm, __shfl_xor(rm, 2));
    rm = fmaxf(rm, __shfl_xor(rm, 4));
    rm = fmaxf(rm, __shfl_xor(rm, 8));
    const float m_new = fmaxf(m[z], rm);
    const float a = (m_new == -INFINITY) ? 0.f : exp2f(m[z] - m_new);
    const float p = valid_k ? exp2f(sc - m_new) : 0.f;
    float rs = p;
    rs += __shfl_xor(rs, 1); rs += __shfl_xor(rs, 2);
    rs += __shfl_xor(rs, 4); rs += __shfl_xor(rs, 8);
    l[z] = fmaf(l[z], a, rs);
    m[z] = m_new;
#pragma unroll
    for (int d = 0; d < 8; ++d) O[d][z] *= a;
    Ps[w][2 * z + half][row16] = DFlashFloatToBf16(p);
  }
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
  const DFlashBf16x16 pf = LoadDFlashBf16x16Align16(&Ps[w][row16][0]);
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const DFlashBf16x16 vf = LoadDFlashBf16x16Align16(&VsT[d * 16 + row16][0]);
    O[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(pf, vf, O[d]);
    __builtin_amdgcn_sched_barrier(0);
  }
}

// Native gfx1151 BF16 WMMA Split-K causal sliding-window GQA attention over [ctx_kv | block_kv].
// Grid: (kDFlashKvHeads=2, ceil(rows/8), splits), 128 threads (4 waves x 16 queries = 64 queries/block).
template <bool kSplitOut>
__global__ void __launch_bounds__(128) DFlashSlidingAttnWmmaKernel(
    const float* __restrict__ Q, const uint16_t* __restrict__ K_ctx, const uint16_t* __restrict__ V_ctx,
    const float* __restrict__ K_blk, const float* __restrict__ V_blk,
    float* __restrict__ out, float* __restrict__ part_acc, float* __restrict__ part_ml,
    DFlashStep step, int rows, int splits) {
  __shared__ __align__(16) uint16_t Qs[64][136];
  __shared__ __align__(16) uint16_t Ks[16][136];
  __shared__ __align__(16) uint16_t VsT[128][24];
  __shared__ __align__(16) uint16_t Ps[4][16][24];

  const int kvh = blockIdx.x, r0 = blockIdx.y * 8, s = blockIdx.z;
  const int t = threadIdx.x, w = t >> 5, lane = t & 31, half = lane >> 4, row16 = lane & 15;
  const int nr = min(8, rows - r0);
  const int end_ctx = step.Position();

  for (int idx = t; idx < 64 * 32; idx += 128) {
    const int qi = idx >> 5, d4 = idx & 31, u = qi & 7;
    if (u < nr) {
      const int qh = kvh * 8 + (qi >> 3);
      const float4 qv = *reinterpret_cast<const float4*>(
          Q + (size_t)(r0 + u) * kDFlashHidden + qh * kDFlashHeadDim + d4 * 4);
      Qs[qi][d4 * 4 + 0] = DFlashFloatToBf16(qv.x); Qs[qi][d4 * 4 + 1] = DFlashFloatToBf16(qv.y);
      Qs[qi][d4 * 4 + 2] = DFlashFloatToBf16(qv.z); Qs[qi][d4 * 4 + 3] = DFlashFloatToBf16(qv.w);
    } else {
      *reinterpret_cast<uint2*>(&Qs[qi][d4 * 4]) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();

  const int p_min = max(step.Start(), end_ctx + r0 - kDFlashWindow + 1);
  const int win_len = max(0, end_ctx - p_min);
  const int chunk = kSplitOut ? ((win_len + splits - 1) / splits) : win_len;
  const int p0 = kSplitOut ? (p_min + s * chunk) : p_min;
  const int p1 = kSplitOut ? min(end_ctx, p0 + chunk) : end_ctx;

  const int step_start = step.Start();
  float m[8], l[8];
  DFlashF8 O[8];
#pragma unroll
  for (int z = 0; z < 8; ++z) { m[z] = -INFINITY; l[z] = 0.f; O[z] = {}; }

  const int kvh_off = kvh * kDFlashHeadDim;
#pragma unroll 1
  for (int pb = p0; pb < p1; pb += 16) {
    const int lim = min(16, p1 - pb);
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int i = pass * 128 + t, k_tok = i >> 4, d8 = i & 15;
      if (k_tok < lim) {
        const int slot = (pb + k_tok) & (kDFlashWindow - 1);
        const uint4 ku = *reinterpret_cast<const uint4*>(K_ctx + (size_t)slot * kDFlashKvWidth + kvh_off + d8 * 8);
        const uint4 vu = *reinterpret_cast<const uint4*>(V_ctx + (size_t)slot * kDFlashKvWidth + kvh_off + d8 * 8);
        *reinterpret_cast<uint4*>(&Ks[k_tok][d8 * 8]) = ku;
        const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vu);
#pragma unroll
        for (int j = 0; j < 8; ++j) VsT[d8 * 8 + j][k_tok] = vp[j];
      } else {
        *reinterpret_cast<uint4*>(&Ks[k_tok][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int j = 0; j < 8; ++j) VsT[d8 * 8 + j][k_tok] = 0;
      }
    }
    __syncthreads();
    DFlashSlidingAttnWmmaTile(Qs, Ks, VsT, Ps, w, half, row16, r0, nr, step_start, end_ctx, m, l, O, lim, pb, false);
    __syncthreads();
  }

  if (!kSplitOut || s == splits - 1) {
    const int blk_lim = r0 + nr;
    for (int jb = 0; jb < blk_lim; jb += 16) {
      const int lim = min(16, blk_lim - jb);
#pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int i = pass * 128 + t, k_tok = i >> 4, d8 = i & 15;
        if (k_tok < lim) {
          const float* kp = K_blk + (size_t)(jb + k_tok) * kDFlashKvWidth + kvh_off + d8 * 8;
          const float* vp = V_blk + (size_t)(jb + k_tok) * kDFlashKvWidth + kvh_off + d8 * 8;
          const float4 k0 = *reinterpret_cast<const float4*>(kp), k1 = *reinterpret_cast<const float4*>(kp + 4);
          const float4 v0 = *reinterpret_cast<const float4*>(vp), v1 = *reinterpret_cast<const float4*>(vp + 4);
          Ks[k_tok][d8 * 8 + 0] = DFlashFloatToBf16(k0.x); Ks[k_tok][d8 * 8 + 1] = DFlashFloatToBf16(k0.y);
          Ks[k_tok][d8 * 8 + 2] = DFlashFloatToBf16(k0.z); Ks[k_tok][d8 * 8 + 3] = DFlashFloatToBf16(k0.w);
          Ks[k_tok][d8 * 8 + 4] = DFlashFloatToBf16(k1.x); Ks[k_tok][d8 * 8 + 5] = DFlashFloatToBf16(k1.y);
          Ks[k_tok][d8 * 8 + 6] = DFlashFloatToBf16(k1.z); Ks[k_tok][d8 * 8 + 7] = DFlashFloatToBf16(k1.w);
          VsT[d8 * 8 + 0][k_tok] = DFlashFloatToBf16(v0.x); VsT[d8 * 8 + 1][k_tok] = DFlashFloatToBf16(v0.y);
          VsT[d8 * 8 + 2][k_tok] = DFlashFloatToBf16(v0.z); VsT[d8 * 8 + 3][k_tok] = DFlashFloatToBf16(v0.w);
          VsT[d8 * 8 + 4][k_tok] = DFlashFloatToBf16(v1.x); VsT[d8 * 8 + 5][k_tok] = DFlashFloatToBf16(v1.y);
          VsT[d8 * 8 + 6][k_tok] = DFlashFloatToBf16(v1.z); VsT[d8 * 8 + 7][k_tok] = DFlashFloatToBf16(v1.w);
        } else {
          *reinterpret_cast<uint4*>(&Ks[k_tok][d8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int j = 0; j < 8; ++j) VsT[d8 * 8 + j][k_tok] = 0;
        }
      }
      __syncthreads();
      DFlashSlidingAttnWmmaTile(Qs, Ks, VsT, Ps, w, half, row16, r0, nr, step_start, end_ctx, m, l, O, lim, jb, true);
      __syncthreads();
    }
  }

#pragma unroll
  for (int z = 0; z < 8; ++z) {
    const int qr = w * 16 + (2 * z + half), u = qr & 7;
    if (u >= nr) continue;
    const int r = r0 + u, qh = kvh * 8 + (qr >> 3);
    if constexpr (kSplitOut) {
      const size_t idx = ((size_t)r * kDFlashQHeads + qh) * splits + s;
      float* dst = part_acc + idx * kDFlashHeadDim;
#pragma unroll
      for (int d = 0; d < 8; ++d) dst[d * 16 + row16] = O[d][z];
      if (row16 == 0) { part_ml[idx * 2 + 0] = m[z]; part_ml[idx * 2 + 1] = l[z]; }
    } else {
      const float inv_l = 1.f / l[z];
      float* dst = out + (size_t)r * kDFlashHidden + qh * kDFlashHeadDim;
#pragma unroll
      for (int d = 0; d < 8; ++d) dst[d * 16 + row16] = DFlashRoundBf16(O[d][z] * inv_l);
    }
  }
}

// Double-buffered R<=8 Q4_64 WMMA linear kernel (1 barrier per 512 K-chunk, used for I >= 4096 down_proj).
template <bool kRoundOut>
__global__ void __launch_bounds__(128) DFlashQ4WmmaR8DbKernel(
    const uint4* __restrict__ words, const __half* __restrict__ scales,
    const float* __restrict__ x, int ldx, int O, int I, int R, float* __restrict__ out) {
  constexpr int kChunkK = 512;
  __shared__ __align__(16) _Float16 as[2][8][kChunkK];
  const int tile = blockIdx.x, t = threadIdx.x;
  const int w = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15;
  const int G = I >> 6, n_chunks = I >> 9, r_sw = row & 7;
  const bool live_a = row < R;
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef unsigned U4 __attribute__((ext_vector_type(4)));
  const int st_chunk = t >> 1, st_sub = t & 1;

  auto stage_x = [&](int buf, int k0) {
    const float* xb = x + k0 + t * 4;
#pragma unroll 1
    for (int r = 0; r < R; ++r) {
      const float4 v = *reinterpret_cast<const float4*>(xb + (size_t)r * ldx);
      *reinterpret_cast<H4*>(&as[buf][r][(st_chunk ^ (r & 7)) * 8 + st_sub * 4]) =
          {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
    }
  };
  auto split_pair = [&](uint4 qp, uint4& qa, uint4& qb) {
    const uint4 p = make_uint4(__shfl_xor(qp.x, 16), __shfl_xor(qp.y, 16),
                               __shfl_xor(qp.z, 16), __shfl_xor(qp.w, 16));
    qa = half ? p : qp; qb = half ? qp : p;
  };

  crucible::prefill::F8 acc = {};
  const size_t tile_base = (size_t)tile * G;
  stage_x(0, 0);
  uint4 q_a = LoadNT(words + (tile_base + w * 2) * 32 + lane);
  uint4 q_b = LoadNT(words + (tile_base + w * 2 + 1) * 32 + lane);
  _Float16 s_a = static_cast<_Float16>(scales[(tile_base + w * 2) * 16 + row]);
  _Float16 s_b = static_cast<_Float16>(scales[(tile_base + w * 2 + 1) * 16 + row]);

#pragma unroll 1
  for (int ch = 0; ch < n_chunks; ++ch) {
    __syncthreads();
    const int buf = ch & 1;
    uint4 qa_next = {}, qb_next = {};
    _Float16 sa_next = 0, sb_next = 0;
    if (ch + 1 < n_chunks) {
      const int g0 = (ch + 1) * 8 + w * 2;
      stage_x(buf ^ 1, (ch + 1) * kChunkK);
      qa_next = LoadNT(words + (tile_base + g0) * 32 + lane);
      qb_next = LoadNT(words + (tile_base + g0 + 1) * 32 + lane);
      sa_next = static_cast<_Float16>(scales[(tile_base + g0) * 16 + row]);
      sb_next = static_cast<_Float16>(scales[(tile_base + g0 + 1) * 16 + row]);
    }
    uint4 qa0, qa1, qb0, qb1;
    split_pair(q_a, qa0, qa1); split_pair(q_b, qb0, qb1);
    const uint2 ktiles[8] = {
        make_uint2(qa0.x, qa0.y), make_uint2(qa0.z, qa0.w), make_uint2(qa1.x, qa1.y), make_uint2(qa1.z, qa1.w),
        make_uint2(qb0.x, qb0.y), make_uint2(qb0.z, qb0.w), make_uint2(qb1.x, qb1.y), make_uint2(qb1.z, qb1.w),
    };
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const crucible::prefill::H16 bw = DFlashQ4Unpack16(ktiles[s], s < 4 ? s_a : s_b);
      crucible::prefill::H16 af = {};
      if (live_a) {
        const int c0 = w * 16 + s * 2;
        U4* ap = reinterpret_cast<U4*>(&af);
        ap[0] = *reinterpret_cast<const U4*>(&as[buf][row][(c0 ^ r_sw) * 8]);
        ap[1] = *reinterpret_cast<const U4*>(&as[buf][row][((c0 + 1) ^ r_sw) * 8]);
      }
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc);
      __builtin_amdgcn_sched_barrier(0);
    }
    q_a = qa_next; q_b = qb_next; s_a = sa_next; s_b = sb_next;
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(&as[0][0][0]);
#pragma unroll
  for (int z = 0; z < 4; ++z) red[(w * 8 + crucible::prefill::FragmentRow(z)) * 17 + row] = acc[z];
  __syncthreads();
  const int er0 = t >> 4, ec = t & 15, col = tile * 16 + ec;
  if (er0 < R && col < O) {
    const float v = (red[(0 * 8 + er0) * 17 + ec] + red[(1 * 8 + er0) * 17 + ec]) +
                    (red[(2 * 8 + er0) * 17 + ec] + red[(3 * 8 + er0) * 17 + ec]);
    out[(size_t)er0 * O + col] = kRoundOut ? DFlashRoundBf16(v) : v;
  }
}

// Single-launch fused Q4(Q, blocks 0..127) + Q8(K,V, blocks 128..255) for R <= 8 (0-ULP bit-exact).
__global__ void __launch_bounds__(128) DFlashQ4Q8TrueFusedQkvR8Kernel(
    const uint4* __restrict__ wq, const __half* __restrict__ sq,
    const uint4* __restrict__ wk, const __half* __restrict__ sk,
    const uint4* __restrict__ wv, const __half* __restrict__ sv,
    const float* __restrict__ x, int R,
    float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv) {
  __shared__ __align__(16) uint4 smem[1024];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  if (blockIdx.x < 128) {
    auto* as = reinterpret_cast<_Float16 (*)[512]>(smem);
    const int tile = blockIdx.x, half = lane >> 4, row = lane & 15, r_sw = row & 7;
    const bool live_a = row < R;
    typedef _Float16 H4 __attribute__((ext_vector_type(4)));
    typedef unsigned U4 __attribute__((ext_vector_type(4)));
    const int st_chunk = tid >> 1, st_sub = tid & 1;
    crucible::prefill::F8 acc = {};
    const size_t tile_base = (size_t)tile * 32;
#pragma unroll 1
    for (int ch = 0; ch < 4; ++ch) {
      const int g0 = ch * 8 + w * 2;
      const uint4 q_a = LoadNT(wq + (tile_base + g0) * 32 + lane);
      const uint4 q_b = LoadNT(wq + (tile_base + g0 + 1) * 32 + lane);
      const _Float16 s_a = static_cast<_Float16>(sq[(tile_base + g0) * 16 + row]);
      const _Float16 s_b = static_cast<_Float16>(sq[(tile_base + g0 + 1) * 16 + row]);
      if (ch > 0) __syncthreads();
      const float* xb = x + ch * 512 + tid * 4;
#pragma unroll 1
      for (int r = 0; r < R; ++r) {
        const float4 v = *reinterpret_cast<const float4*>(xb + (size_t)r * 2048);
        *reinterpret_cast<H4*>(&as[r][(st_chunk ^ (r & 7)) * 8 + st_sub * 4]) =
            {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
      }
      __syncthreads();
      auto sp = [&](uint4 qp, uint4& qa, uint4& qb) {
        const uint4 p = make_uint4(__shfl_xor(qp.x, 16), __shfl_xor(qp.y, 16),
                                   __shfl_xor(qp.z, 16), __shfl_xor(qp.w, 16));
        qa = half ? p : qp; qb = half ? qp : p;
      };
      uint4 qa0, qa1, qb0, qb1; sp(q_a, qa0, qa1); sp(q_b, qb0, qb1);
      const uint2 kt[8] = {
          make_uint2(qa0.x, qa0.y), make_uint2(qa0.z, qa0.w), make_uint2(qa1.x, qa1.y), make_uint2(qa1.z, qa1.w),
          make_uint2(qb0.x, qb0.y), make_uint2(qb0.z, qb0.w), make_uint2(qb1.x, qb1.y), make_uint2(qb1.z, qb1.w),
      };
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const crucible::prefill::H16 bw = DFlashQ4Unpack16(kt[s], s < 4 ? s_a : s_b);
        crucible::prefill::H16 af = {};
        if (live_a) {
          const int c0 = w * 16 + s * 2;
          U4* ap = reinterpret_cast<U4*>(&af);
          ap[0] = *reinterpret_cast<const U4*>(&as[row][(c0 ^ r_sw) * 8]);
          ap[1] = *reinterpret_cast<const U4*>(&as[row][((c0 + 1) ^ r_sw) * 8]);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc);
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int z = 0; z < 4; ++z) red[(w * 8 + crucible::prefill::FragmentRow(z)) * 17 + row] = acc[z];
    __syncthreads();
    const int er0 = tid >> 4, ec = tid & 15, col = tile * 16 + ec;
    if (er0 < R) {
      yq[(size_t)er0 * 2048 + col] = (red[(0 * 8 + er0) * 17 + ec] + red[(1 * 8 + er0) * 17 + ec]) +
                                     (red[(2 * 8 + er0) * 17 + ec] + red[(3 * 8 + er0) * 17 + ec]);
    }
  } else {
    auto* xs_lo = reinterpret_cast<uint4 (*)[8][32]>(smem);
    auto* xs_hi = reinterpret_cast<uint4 (*)[8][32]>(smem + 512);
    const int g_lane = lane >> 2, g_row = (blockIdx.x - 128) * 4 + w;
    const bool is_v = (g_row >= 256);
    const int local_o = is_v ? (g_row - 256) : g_row;
    const uint4* w_row = (is_v ? wv : wk) + (size_t)local_o * 128;
    const __half* s_row = (is_v ? sv : sk) + (size_t)local_o * 32;
    float* y_ptr = is_v ? yv : yk;
    float acc[8] = {};
    DFlashQ8StageXTile<8, 4>(x, 2048, 0, R, w, lane, xs_lo[0], xs_hi[0]);
    uint4 w_cur = LoadNT(w_row + lane);
    float s_cur = __half2float(s_row[g_lane]);
#pragma nounroll
    for (int t = 0; t < 4; ++t) {
      __syncthreads();
      const int buf = t & 1;
      uint4 w_next = {}; float s_next = 0.f;
      if (t + 1 < 4) {
        const int nt = t + 1;
        DFlashQ8StageXTile<8, 4>(x, 2048, nt * 512, R, w, lane, xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
        w_next = LoadNT(w_row + nt * 32 + lane);
        s_next = __half2float(s_row[nt * 8 + g_lane]);
      }
      DFlashQ8Accum16<8>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
      w_cur = w_next; s_cur = s_next;
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r >= R) break;
      const float v = WaveSum(acc[r]);
      if (lane == 0) y_ptr[(size_t)r * 256 + local_o] = v;
    }
  }
}

// Deterministic Split-K=4 Q4_64 ConvProj (O=512, I=2048 -> 128 blocks instead of 32, zero memset, zero atomic!).
__global__ void __launch_bounds__(128) DFlashQ4ConvSplit4Kernel(
    const uint4* __restrict__ words, const __half* __restrict__ scales,
    const float* __restrict__ x, int R, float* __restrict__ out_part) {
  __shared__ __align__(16) _Float16 as[8][512];
  const int tile = blockIdx.x, ch = blockIdx.y, t = threadIdx.x;
  const int w = t >> 5, lane = t & 31, half = lane >> 4, row = lane & 15, r_sw = row & 7;
  const bool live_a = row < R;
  typedef _Float16 H4 __attribute__((ext_vector_type(4)));
  typedef unsigned U4 __attribute__((ext_vector_type(4)));
  const int st_chunk = t >> 1, st_sub = t & 1;
  const size_t tile_base = (size_t)tile * 32;
  const int g0 = ch * 8 + w * 2;
  const uint4 q_a = LoadNT(words + (tile_base + g0) * 32 + lane);
  const uint4 q_b = LoadNT(words + (tile_base + g0 + 1) * 32 + lane);
  const _Float16 s_a = static_cast<_Float16>(scales[(tile_base + g0) * 16 + row]);
  const _Float16 s_b = static_cast<_Float16>(scales[(tile_base + g0 + 1) * 16 + row]);
  const float* xb = x + ch * 512 + t * 4;
  for (int r = 0; r < R; ++r) {
    const float4 v = *reinterpret_cast<const float4*>(xb + (size_t)r * 2048);
    *reinterpret_cast<H4*>(&as[r][(st_chunk ^ (r & 7)) * 8 + st_sub * 4]) =
        {(_Float16)v.x, (_Float16)v.y, (_Float16)v.z, (_Float16)v.w};
  }
  __syncthreads();
  auto sp = [&](uint4 qp, uint4& qa, uint4& qb) {
    const uint4 p = make_uint4(__shfl_xor(qp.x, 16), __shfl_xor(qp.y, 16),
                               __shfl_xor(qp.z, 16), __shfl_xor(qp.w, 16));
    qa = half ? p : qp; qb = half ? qp : p;
  };
  uint4 qa0, qa1, qb0, qb1; sp(q_a, qa0, qa1); sp(q_b, qb0, qb1);
  const uint2 kt[8] = {
      make_uint2(qa0.x, qa0.y), make_uint2(qa0.z, qa0.w), make_uint2(qa1.x, qa1.y), make_uint2(qa1.z, qa1.w),
      make_uint2(qb0.x, qb0.y), make_uint2(qb0.z, qb0.w), make_uint2(qb1.x, qb1.y), make_uint2(qb1.z, qb1.w),
  };
  crucible::prefill::F8 acc = {};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const crucible::prefill::H16 bw = DFlashQ4Unpack16(kt[s], s < 4 ? s_a : s_b);
    crucible::prefill::H16 af = {};
    if (live_a) {
      const int c0 = w * 16 + s * 2;
      U4* ap = reinterpret_cast<U4*>(&af);
      ap[0] = *reinterpret_cast<const U4*>(&as[row][(c0 ^ r_sw) * 8]);
      ap[1] = *reinterpret_cast<const U4*>(&as[row][((c0 + 1) ^ r_sw) * 8]);
    }
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bw, acc);
  }
  __syncthreads();
  float* red = reinterpret_cast<float*>(&as[0][0]);
#pragma unroll
  for (int z = 0; z < 4; ++z) red[(w * 8 + crucible::prefill::FragmentRow(z)) * 17 + row] = acc[z];
  __syncthreads();
  const int er0 = t >> 4, ec = t & 15, col = tile * 16 + ec;
  if (er0 < R) {
    const float v = (red[(0 * 8 + er0) * 17 + ec] + red[(1 * 8 + er0) * 17 + ec]) +
                    (red[(2 * 8 + er0) * 17 + ec] + red[(3 * 8 + er0) * 17 + ec]);
    out_part[((size_t)ch * R + er0) * kDFlashConvProjOut + col] = v;
  }
}

// Consumes deterministic 4-split ConvProj partials directly inside side-0 grouped dynamic 2-tap conv prepare.
__global__ void __launch_bounds__(256) DFlashConvPrepareSplit4Kernel(
    const float* __restrict__ proj_part, const float* __restrict__ x, const uint16_t* __restrict__ base0,
    float* __restrict__ y, float* __restrict__ d1, int block_size, int width) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= block_size || c >= kDFlashHidden) return;
  const int g = c / kDFlashConvGroupSize;
  const size_t stride_s = (size_t)block_size * kDFlashConvProjOut;
  auto sum4 = [&](int idx) -> float {
    const size_t off = (size_t)t * kDFlashConvProjOut + idx;
    return (proj_part[off] + proj_part[stride_s + off]) +
           (proj_part[2 * stride_s + off] + proj_part[3 * stride_s + off]);
  };
  const float d0_0 = DFlashRoundBf16(sum4(g));
  const float d0_1 = DFlashRoundBf16(sum4(kDFlashConvGroups + g));
  if ((c & (kDFlashConvGroupSize - 1)) == 0) {
    d1[(t * 2 + 0) * kDFlashConvGroups + g] = DFlashRoundBf16(sum4(2 * kDFlashConvGroups + g));
    d1[(t * 2 + 1) * kDFlashConvGroups + g] = DFlashRoundBf16(sum4(3 * kDFlashConvGroups + g));
  }
  float acc = (DFlashBf16ToFloat(base0[c]) + d0_0) * x[t * kDFlashHidden + c];
  if (DFlashHasPrevious(t, width))
    acc += (DFlashBf16ToFloat(base0[kDFlashHidden + c]) + d0_1) * x[(t - 1) * kDFlashHidden + c];
  y[t * kDFlashHidden + c] = DFlashRoundBf16(acc);
}

// 5-layer batched Q8_64 KV projection for CommitContext (R <= 8, 640 blocks = 16/CU, 0-ULP exact).
template <int NR>
__global__ void __launch_bounds__(128) DFlashQ8FusedKvAll5Kernel(
    DFlash5KvArgs a, const float* __restrict__ x, int R,
    float* __restrict__ yk_all, float* __restrict__ yv_all) {
  constexpr int kO_KV = 256, kC = 2048 >> 4, kG = 2048 >> 6, kTiles = 2048 >> 9;
  __shared__ uint4 xs_lo[2][NR][32];
  __shared__ uint4 xs_hi[2][NR][32];
  const int l = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, g_lane = lane >> 2;
  const int g_row = blockIdx.x * 4 + wave;
  const bool is_v = (g_row >= kO_KV);
  const int local_o = is_v ? (g_row - kO_KV) : g_row;
  const uint4* w_row = (is_v ? a.wv[l] : a.wk[l]) + (size_t)local_o * kC;
  const __half* s_row = (is_v ? a.sv[l] : a.sk[l]) + (size_t)local_o * kG;
  float* y_ptr = (is_v ? yv_all : yk_all) + (size_t)l * R * kO_KV;
  float acc[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) acc[r] = 0.f;
  DFlashQ8StageXTile<NR, 4>(x, 2048, 0, R, wave, lane, xs_lo[0], xs_hi[0]);
  uint4 w_cur = LoadNT(w_row + lane);
  float s_cur = __half2float(s_row[g_lane]);
#pragma nounroll
  for (int t = 0; t < kTiles; ++t) {
    __syncthreads();
    const int buf = t & 1;
    uint4 w_next = make_uint4(0u, 0u, 0u, 0u);
    float s_next = 0.f;
    if (t + 1 < kTiles) {
      const int nt = t + 1;
      DFlashQ8StageXTile<NR, 4>(x, 2048, nt * kDFlashQ8TileK, R, wave, lane, xs_lo[buf ^ 1], xs_hi[buf ^ 1]);
      w_next = LoadNT(w_row + nt * 32 + lane);
      s_next = __half2float(s_row[nt * 8 + g_lane]);
    }
    DFlashQ8Accum16<NR>(w_cur, s_cur, xs_lo[buf], xs_hi[buf], lane, acc);
    w_cur = w_next; s_cur = s_next;
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    if (r >= R) break;
    const float v = WaveSum(acc[r]);
    if (lane == 0) y_ptr[(size_t)r * kO_KV + local_o] = v;
  }
}

// 5-layer batched per-head RMSNorm + NeoX RoPE KV cache commit (0-ULP exact to 5x DFlashCtxKvWriteKernel).
__global__ void __launch_bounds__(64) DFlashCtxKvWriteAll5Kernel(
    DFlash5KvArgs a, const float* __restrict__ k_all, const float* __restrict__ v_all,
    const float* __restrict__ rope_inv_freq, int pos0, int count) {
  __shared__ float smem[2];
  const int h = blockIdx.x, r = blockIdx.y, l = blockIdx.z, i = threadIdx.x;
  if (r >= count || h >= kDFlashKvHeads) return;
  const int pos = pos0 + r, slot = pos % kDFlashWindow;
  const float* kr = k_all + ((size_t)l * count + r) * kDFlashKvWidth + h * kDFlashHeadDim;
  const float* vr = v_all + ((size_t)l * count + r) * kDFlashKvWidth + h * kDFlashHeadDim;
  const float k0 = kr[i], k1 = kr[i + 64];
  float ss = WaveSum(k0 * k0 + k1 * k1);
  if ((i & 31) == 0) smem[i >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem[0] + smem[1]) / float(kDFlashHeadDim) + kDFlashRmsEps);
  const float n0 = k0 * inv * DFlashBf16ToFloat(a.k_norm[l][i]);
  const float n1 = k1 * inv * DFlashBf16ToFloat(a.k_norm[l][i + 64]);
  float cs = 0.f, sn = 0.f;
  DFlashRopeCosSin(rope_inv_freq, pos, i, cs, sn);
  uint16_t* kd = a.k_cache[l] + ((size_t)slot * kDFlashKvHeads + h) * kDFlashHeadDim;
  uint16_t* vd = a.v_cache[l] + ((size_t)slot * kDFlashKvHeads + h) * kDFlashHeadDim;
  kd[i] = DFlashFloatToBf16(n0 * cs - n1 * sn);
  kd[i + 64] = DFlashFloatToBf16(n1 * cs + n0 * sn);
  vd[i] = DFlashFloatToBf16(vr[i]);
  vd[i + 64] = DFlashFloatToBf16(vr[i + 64]);
}


// Two-stage parallel exact top-16 per row across all 40 CUs (float4 + register top-4, 0 scratch bytes).
__global__ void __launch_bounds__(256) DFlashTopK16ChunkKernel(const float* __restrict__ logits, int stride, int V,
                                                               int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int winner;
  const int ch = blockIdx.x, r = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int chunk = (V + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  const int begin = ch * chunk, end = min(V, begin + chunk);
  const float* row = logits + (size_t)r * stride;
  const int out_base = (r * kDFlashTopKChunks + ch) * kDFlashSelTopK;
  static_assert(kVocab <= 32 * 256 * kDFlashTopKChunks);

  DFlashTop4 top{};
  const int mis = int((reinterpret_cast<uintptr_t>(row + begin) & 15u) >> 2);
  const int base4 = begin + (mis ? (4 - mis) : 0);
  const int end4 = base4 < end ? (base4 + ((end - base4) & ~3)) : base4;
  for (int j = begin + tid; j < min(end, base4); j += 256) top = DFlashTopKPush4(top, row[j], j);
  for (int j = base4 + tid * 4; j < end4; j += 1024) {
    const float4 q = *reinterpret_cast<const float4*>(row + j);
    top = DFlashTopKPush4(top, q.x, j);
    top = DFlashTopKPush4(top, q.y, j + 1);
    top = DFlashTopKPush4(top, q.z, j + 2);
    top = DFlashTopKPush4(top, q.w, j + 3);
  }
  for (int j = max(begin, end4) + tid; j < end; j += 256) top = DFlashTopKPush4(top, row[j], j);

  int cur = 0;
  float local = top.v0;
  int index = top.i0;
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    float bv = local;
    int bi = index;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float ov = __shfl_xor(bv, s);
      const int oi = __shfl_xor(bi, s);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
    }
    if (lane == 0) wv[wave] = bv, wi[wave] = bi;
    __syncthreads();
    if (wave == 0) {
      float mv = lane < 8 ? wv[lane] : -INFINITY;
      int mi = lane < 8 ? wi[lane] : -1;
#pragma unroll
      for (int s = 1; s < 8; s <<= 1) {
        const float ov = __shfl_xor(mv, s);
        const int oi = __shfl_xor(mi, s);
        if (oi >= 0 && (mi < 0 || ov > mv || (ov == mv && oi < mi))) mv = ov, mi = oi;
      }
      if (lane == 0) { winner = mi; tmp_ids[out_base + k] = mi; tmp_vals[out_base + k] = mv; }
    }
    __syncthreads();
    if (index >= 0 && index == winner) {
      ++cur;
      if (cur == 1) { local = top.v1; index = top.i1; }
      else if (cur == 2) { local = top.v2; index = top.i2; }
      else if (cur == 3) { local = top.v3; index = top.i3; }
      else {
        const float pv = local; const int pi = index;
        local = -INFINITY; index = -1;
        auto consider = [&](float v, int j) {
          if ((v == v) && (v < pv || (v == pv && j > pi))) {
            if (index < 0 || v > local || (v == local && j < index)) local = v, index = j;
          }
        };
        for (int j = begin + tid; j < min(end, base4); j += 256) consider(row[j], j);
        for (int j = base4 + tid * 4; j < end4; j += 1024) {
          const float4 q = *reinterpret_cast<const float4*>(row + j);
          consider(q.x, j);
          consider(q.y, j + 1);
          consider(q.z, j + 2);
          consider(q.w, j + 3);
        }
        for (int j = max(begin, end4) + tid; j < end; j += 256) consider(row[j], j);
      }
    }
  }
}

// Stage 2: 1-wave zero-barrier sorted-chunk merge (each lane owns 1 sorted 16-entry chunk; works at 32 or 256 threads).
__global__ void __launch_bounds__(256) DFlashTopK16MergeKernel(const int* __restrict__ tmp_ids,
                                                               const float* __restrict__ tmp_vals,
                                                               const int* __restrict__ block_ids,
                                                               int* __restrict__ cand_ids, float* __restrict__ cand_vals) {
  static_assert(kDFlashTopKChunks == 32);
  if (threadIdx.x >= 32) return;
  const int r = blockIdx.x, lane = threadIdx.x;
  const int chunk_base = (r * kDFlashTopKChunks + lane) * kDFlashSelTopK;
  int ptr = 0;
  int ci = tmp_ids[chunk_base];
  float cv = ci >= 0 ? tmp_vals[chunk_base] : -INFINITY;
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    float bv = cv;
    int bi = ci, bl = lane;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float ov = __shfl_xor(bv, s);
      const int oi = __shfl_xor(bi, s);
      const int ol = __shfl_xor(bl, s);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi, bl = ol;
    }
    if (lane == 0) {
      const int tok = (bi >= 0 && block_ids) ? (block_ids[bi >> 7] * 128 + (bi & 127)) : bi;
      cand_ids[r * kDFlashSelTopK + k] = tok;
      cand_vals[r * kDFlashSelTopK + k] = bv;
    }
    if (lane == bl && ci >= 0) {
      ++ptr;
      if (ptr < kDFlashSelTopK) {
        ci = tmp_ids[chunk_base + ptr];
        cv = ci >= 0 ? tmp_vals[chunk_base + ptr] : -INFINITY;
      } else {
        ci = -1;
        cv = -INFINITY;
      }
    }
  }
}

#endif  // __HIPCC__
