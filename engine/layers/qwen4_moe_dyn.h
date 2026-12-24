#pragma once

// Dynamic-top-k FP8/BF16-Huffman MoE decode routing and shared-down combine launchers for Qwen4.
// Included at the bottom of engine/layers/qwen4_kernels.h inside crucible::qwen4.

namespace crucible::qwen4 {

#if !defined(MODULAR_SKIP_SHARED_GLOBALS)

// Fused MoeRouteDyn + Fp8MoeUniqueDyn (1 block of kExperts=256 threads): exact dynamic top_k
// + Eq. 4 alpha_norm routing and unique-expert grouping via warp-parallel prefix sum.
__global__ void __launch_bounds__(kExperts) Fp8MoeRouteAndUniqueDynKernel(
    const float* __restrict__ logits, int R, int top_k, int alpha_norm, int* __restrict__ sel,
    float* __restrict__ wts, int* __restrict__ u_exp, int* __restrict__ u_off, int* __restrict__ u_rows,
    int* __restrict__ slot_map, int* __restrict__ num_unique) {
  static_assert(kExperts == 256);
  __shared__ float lv[kExperts];
  __shared__ float sl[kMaxRuntimeMoeTopK];
  __shared__ int s_sel[kMaxRows * kMaxRuntimeMoeTopK];
  __shared__ int w_cnt[8];
  __shared__ int w_uni[8];

  const int denom_k = alpha_norm ? kTopK : top_k;
  const int need_k = top_k > denom_k ? top_k : denom_k;
  if (R < 1 || R > kMaxRows || top_k < 1 || need_k > kMaxRuntimeMoeTopK || need_k > kExperts) __builtin_trap();

  const int e = threadIdx.x;
  const int slots = top_k + 1;
  int my_cnt = 0;
  for (int r = 0; r < R; ++r) {
    const float* lg = logits + (size_t)r * (kExperts + 1);
    const float v = lg[e];
    if (e < need_k) sl[e] = 0.f;
    if (e < top_k) {
      s_sel[r * top_k + e] = 0;
      sel[(size_t)r * top_k + e] = 0;
    }
    lv[e] = v;
    __syncthreads();
    int rank = 0;
    for (int i = 0; i < kExperts; ++i) {
      const float o = lv[i];
      rank += (o > v) || (o == v && i < e);
    }
    if (rank < need_k) {
      sl[rank] = v;
      if (rank < top_k) {
        s_sel[r * top_k + rank] = e;
        sel[(size_t)r * top_k + rank] = e;
        ++my_cnt;
      }
    }
    __syncthreads();
    if (e < top_k) {
      float sum = 0.f;
      for (int k = 0; k < denom_k; ++k) sum += __expf(sl[k] - sl[0]);
      wts[(size_t)r * slots + e] = __expf(sl[e] - sl[0]) / sum;
    }
    if (e == 0) wts[(size_t)r * slots + top_k] = Sigmoid(lg[kExperts]);
    if (r + 1 < R) __syncthreads();
  }

  const int my_uni = (my_cnt > 0) ? 1 : 0;
  const int wave = e >> 5;
  const int lane = e & 31;
  int c_inc = my_cnt;
  int u_inc = my_uni;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nc = __shfl_up(c_inc, d, 32);
    const int nu = __shfl_up(u_inc, d, 32);
    if (lane >= d) {
      c_inc += nc;
      u_inc += nu;
    }
  }
  if (lane == 31) {
    w_cnt[wave] = c_inc;
    w_uni[wave] = u_inc;
  }
  __syncthreads();
  if (e == 0) {
    int cs = 0, us = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int tc = w_cnt[w], tu = w_uni[w];
      w_cnt[w] = cs;
      w_uni[w] = us;
      cs += tc;
      us += tu;
    }
  }
  __syncthreads();
  const int off = w_cnt[wave] + (c_inc - my_cnt);
  const int uid = w_uni[wave] + (u_inc - my_uni);
  if (my_cnt > 0) {
    u_exp[uid] = e;
    u_off[uid] = off;
  }
  if (e == kExperts - 1) {
    u_off[uid + my_uni] = off + my_cnt;
    num_unique[0] = uid + my_uni;
  }
  if (my_cnt > 0) {
    const int total = R * top_k;
    int pos = off;
    for (int i = 0; i < total; ++i) {
      if (s_sel[i] == e) {
        u_rows[pos] = i / top_k;
        slot_map[i] = pos;
        ++pos;
      }
    }
  }
}

inline void LaunchFp8MoeRouteAndUniqueSingleRow(bool override_active, int top_k, bool alpha_norm, const float* logits,
                                                int* sel, float* wts, int* u_exp, int* u_off, int* u_rows,
                                                int* slot_map, int* num_unique) {
  if (!override_active)
    Fp8MoeRouteAndUniqueKernel<<<1, kExperts>>>(logits, 1, sel, wts, u_exp, u_off, u_rows, slot_map, num_unique);
  else
    Fp8MoeRouteAndUniqueDynKernel<<<1, kExperts>>>(logits, 1, top_k, alpha_norm ? 1 : 0, sel, wts, u_exp, u_off, u_rows,
                                                   slot_map, num_unique);
}

inline void LaunchFp8MoeSharedDownCombine(const uint16_t* Wsd, const float* sh_mid, const float* routed_dn,
                                          const int* slot_map, const float* wts, const float* post, float* out,
                                          int ldo, int R, bool ablate, float* ys = nullptr,
                                          hipStream_t stream = nullptr, int top_k = kTopK) {
  const int blocks = (kHidden + 7) / 8;
  const bool dyn_k = (top_k != kTopK);
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    const float* sm = sh_mid + (size_t)r0 * kMoeInter;
    const int* smap = slot_map + (size_t)r0 * top_k;
    const float* wr = wts + (size_t)r0 * (top_k + 1);
    const float* pr = post ? post + (size_t)r0 * kStreams : nullptr;
    float* outr = out + (size_t)r0 * ldo;
    float* ysr = ys ? ys + (size_t)r0 * kHidden : nullptr;
    auto go = [&]<int RM>() {
      if (!dyn_k) {
        if (ablate)
          Fp8MoeSharedDownCombineKernel<RM, true, false><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr,
                                                                                     nullptr, outr, ldo, n, ysr);
        else
          Fp8MoeSharedDownCombineKernel<RM, false, false><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr, pr,
                                                                                      outr, ldo, n);
      } else {
        if (ablate)
          Fp8MoeSharedDownCombineKernel<RM, true, true><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr,
                                                                                    nullptr, outr, ldo, n, ysr, top_k);
        else
          Fp8MoeSharedDownCombineKernel<RM, false, true><<<blocks, 256, 0, stream>>>(Wsd, sm, routed_dn, smap, wr, pr,
                                                                                     outr, ldo, n, nullptr, top_k);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else if (n == 4) go.template operator()<4>();
    else go.template operator()<8>();
  }
}

inline void LaunchFp8MoeSharedDownCombineView(const uint16_t* Wsd,
                                              const ::crucible::huff_bf16::Bf16HuffmanDeviceView& sd_huff,
                                              const float* sh_mid, const float* routed_dn, const int* slot_map,
                                              const float* wts, const float* post, float* out, int ldo, int R,
                                              bool ablate, float* ys = nullptr, hipStream_t stream = nullptr,
                                              int top_k = kTopK) {
  if (!sd_huff.Valid()) {
    LaunchFp8MoeSharedDownCombine(Wsd, sh_mid, routed_dn, slot_map, wts, post, out, ldo, R, ablate, ys, stream, top_k);
    return;
  }
  const int blocks = (sd_huff.num_superblocks + 3) / 4;
  const bool dyn_k = (top_k != kTopK);
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int n = (R - r0 < 8) ? (R - r0) : 8;
    const float* sm = sh_mid + static_cast<size_t>(r0) * kMoeInter;
    const int* smap = slot_map + static_cast<size_t>(r0) * top_k;
    const float* wr = wts + static_cast<size_t>(r0) * (top_k + 1);
    const float* pr = post ? post + static_cast<size_t>(r0) * kStreams : nullptr;
    float* outr = out + static_cast<size_t>(r0) * ldo;
    float* ysr = ys ? ys + static_cast<size_t>(r0) * kHidden : nullptr;
    auto go = [&]<int RM>() {
      if (!dyn_k) {
        if (ablate)
          Bf16HuffmanSharedDownCombineKernel<RM, true, false><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, nullptr, outr, ldo, n, ysr);
        else
          Bf16HuffmanSharedDownCombineKernel<RM, false, false><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, pr, outr, ldo, n);
      } else {
        if (ablate)
          Bf16HuffmanSharedDownCombineKernel<RM, true, true><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, nullptr, outr, ldo, n, ysr, top_k);
        else
          Bf16HuffmanSharedDownCombineKernel<RM, false, true><<<blocks, 128, 0, stream>>>(
              sd_huff, sm, routed_dn, smap, wr, pr, outr, ldo, n, nullptr, top_k);
      }
    };
    if (n == 1) go.template operator()<1>();
    else if (n == 2) go.template operator()<2>();
    else if (n == 3) go.template operator()<3>();
    else if (n == 4) go.template operator()<4>();
    else go.template operator()<8>();
  }
}

#endif  // !defined(MODULAR_SKIP_SHARED_GLOBALS)

}  // namespace crucible::qwen4
