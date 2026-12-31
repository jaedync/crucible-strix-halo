// GPU-quantized low-bit draft head for Qwen4 BF16 lm_head (proposer-only, 100% lossless verify).
// Reuses DraftQGemvKernel (engine/runtime/draft_quant.h) for the coarse 2- or 4-bit pass (~245 GB/s),
// then rescores the top-8 128-token blocks directly from the exact BF16 lm_head rows (~4.2 MB).
// Supports adaptive block append (--draft-adapt 1) by quantizing new blocks on the GPU on demand.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "draft_quant.h"
#include "../layers/qwen4_kernels.h"

namespace crucible::qwen4 {

template <int BITS, bool TILE_PAIR = false>
__global__ void __launch_bounds__(64) Bf16DraftQuantizeBlocksKernel(const uint16_t* __restrict__ W_bf16,
                                                                    const int* __restrict__ block_ids,
                                                                    int dst_block0, uint32_t* __restrict__ words,
                                                                    __half* __restrict__ scales) {
  constexpr int L = DraftQLoads(kHidden, BITS);
  constexpr int kElems = 128 / BITS;
  constexpr int kLevels = 1 << BITS;
  constexpr int kPpw = 16 / BITS;
  constexpr float kCenter = DraftQCenter(BITS);
  static_assert(L == 32 || L == 64);

  const int g = threadIdx.x;
  if (g >= L) return;
  const int b_local = blockIdx.x >> 7;
  const int r_in_blk = blockIdx.x & 127;
  const int tok = block_ids[b_local] * 128 + r_in_blk;
  const size_t dst_row = (size_t)(dst_block0 + b_local) * 128 + r_in_blk;
  const uint16_t* w_row = W_bf16 + (size_t)tok * kHidden;

  float xv[kElems];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int e = 2 * ((i >> 1) * L + g) + (i & 1);
    const float v = BitsToF32((uint32_t)w_row[e] << 16);
    xv[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }

  float best_s = 0.f;
  float best_err = INFINITY;
  if (amax > 0.f && isfinite(amax)) {
    for (int k = 0; k < 16; ++k) {
      const float s = __half2float(__float2half(amax / kCenter * (1.f - 0.03f * k)));
      if (!(s > 0.f)) continue;
      const float inv_s = 1.f / s;
      float err = 0.f;
#pragma unroll
      for (int i = 0; i < kElems; ++i) {
        const float q = fminf(fmaxf(rintf(xv[i] * inv_s + kCenter), 0.f), float(kLevels - 1));
        const float d = xv[i] - (q - kCenter) * s;
        err = fmaf(d, d, err);
      }
      if (err < best_err) {
        best_err = err;
        best_s = s;
      }
    }
  }

  uint32_t w4[4] = {0u, 0u, 0u, 0u};
  const float inv_best = best_s > 0.f ? (1.f / best_s) : 0.f;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const uint32_t q = best_s > 0.f
                           ? (uint32_t)fminf(fmaxf(rintf(xv[i] * inv_best + kCenter), 0.f), float(kLevels - 1))
                           : (uint32_t)(kCenter + 0.5f);
    const int pair_slot = i >> 1;
    const int wi = pair_slot / kPpw;
    const int sh = (i & 1) * 16 + (pair_slot % kPpw) * BITS;
    w4[wi] |= q << sh;
  }

  if constexpr (TILE_PAIR && BITS == 2) {
    constexpr int kLP = L / 2;
    const size_t tile = dst_row >> 4;
    const int r16 = int(dst_row & 15);
    const size_t dst_idx = (tile * kLP + (g >> 1)) * 32 + (g & 1) * 16 + r16;
    reinterpret_cast<uint4*>(words)[dst_idx] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    scales[dst_idx] = __float2half(best_s);
  } else {
    reinterpret_cast<uint4*>(words)[dst_row * L + g] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
    scales[dst_row * L + g] = __float2half(best_s);
  }
}

__global__ void __launch_bounds__(256) Bf16DraftPackXKernel(const float* __restrict__ x, __half* __restrict__ xh,
                                                            int n) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  const int total = n * (kHidden / 8);
  if (idx < total) {
    reinterpret_cast<uint4*>(xh)[idx] = Float8ToHalfU4(x + (size_t)idx * 8);
  }
}

__global__ void __launch_bounds__(32) Bf16DraftQTopKKernel(const float* __restrict__ maxima, int blocks,
                                                           int* __restrict__ chosen) {
  __shared__ float m[kDraftQMaxBlocks];
  __shared__ unsigned char taken[kDraftQMaxBlocks];
  const int r = blockIdx.x;
  const int lane = threadIdx.x;
  for (int j = lane; j < blocks; j += 32) {
    m[j] = maxima[(size_t)r * blocks + j];
    taken[j] = 0;
  }
  __syncthreads();
  for (int slot = 0; slot < kDraftQBlocks; ++slot) {
    float bv = -INFINITY;
    int bi = -1;
    for (int j = lane; j < blocks; j += 32) {
      if (!taken[j] && (bi < 0 || DraftQBefore(m[j], j, bv, bi))) {
        bv = m[j];
        bi = j;
      }
    }
#pragma unroll
    for (int k = 1; k < 32; k <<= 1) {
      const float ov = __shfl_xor(bv, k);
      const int oi = __shfl_xor(bi, k);
      if (oi >= 0 && (bi < 0 || DraftQBefore(ov, oi, bv, bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      chosen[r * kDraftQBlocks + slot] = bi;
      if (bi >= 0) taken[bi] = 1;
    }
    __syncthreads();
  }
}

// Recomputes exact BF16 logits for the kDraftQBlocks chosen 128-token blocks per scored row.
// Grid: (16, kDraftQBlocks, n) x 256 threads (128 blocks/row -> 1,024 rows = 4.2 MB BF16).
__global__ void __launch_bounds__(256) Bf16DraftQRescoreKernel(const uint16_t* __restrict__ W_bf16,
                                                               const __half* __restrict__ xh,
                                                               const int* __restrict__ ids,
                                                               const int* __restrict__ chosen, int V,
                                                               float* __restrict__ logits,
                                                               float* __restrict__ rescored) {
  static_assert(kHidden == 2048);
  __shared__ uint4 xs[256];
  const int slot = blockIdx.y;
  const int r = blockIdx.z;
  const int head_blk = chosen[r * kDraftQBlocks + slot];
  if (head_blk < 0) return;

  xs[threadIdx.x] = reinterpret_cast<const uint4*>(xh + (size_t)r * kHidden)[threadIdx.x];
  __syncthreads();

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row_in_blk = blockIdx.x * 8 + wave;
  const int tok = ids[head_blk] * 128 + row_in_blk;
  const uint16_t* w_row = W_bf16 + (size_t)tok * kHidden + lane * 8;

  uint4 ring[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) ring[i] = LoadNT(reinterpret_cast<const uint4*>(w_row + i * 256));

  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint4 cur = ring[k & 3];
    if (k + 4 < 8) ring[k & 3] = LoadNT(reinterpret_cast<const uint4*>(w_row + (k + 4) * 256));
    const uint32_t wu[4] = {cur.x, cur.y, cur.z, cur.w};
    const uint4 x4 = xs[k * 32 + lane];
    const __half* xhv = reinterpret_cast<const __half*>(&x4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(BitsToF32(wu[i] << 16), __half2float(xhv[2 * i]), acc);
      acc = fmaf(BitsToF32(wu[i] & 0xffff0000u), __half2float(xhv[2 * i + 1]), acc);
    }
  }
  const float v = WaveSum(acc);
  if (lane == 0) {
    logits[(size_t)r * V + head_blk * 128 + row_in_blk] = v;
    rescored[(size_t)(r * kDraftQBlocks + slot) * 128 + row_in_blk] = v;
  }
}

__global__ void __launch_bounds__(256) Bf16DraftQChoiceKernel(const float* __restrict__ rescored,
                                                              const int* __restrict__ chosen,
                                                              const int* __restrict__ ids,
                                                              DraftChoice* __restrict__ out) {
  static_assert(kDraftQBlocks == 8);
  __shared__ float best[8], second[8];
  __shared__ int tokens[8];
  const int r = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int head_blk = chosen[r * kDraftQBlocks + wave];
  float b = -INFINITY, s = -INFINITY;
  int id = 0;
  if (head_blk >= 0) {
    const int base_tok = ids[head_blk] * 128 + lane * 4;
    const float* rv = rescored + (size_t)(r * kDraftQBlocks + wave) * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = rv[i];
      const int tok = base_tok + i;
      if (v > b || (v == b && tok < id)) {
        s = b;
        b = v;
        id = tok;
      } else {
        s = fmaxf(s, v);
      }
    }
  }
#pragma unroll
  for (int k = 1; k < 32; k <<= 1) {
    const float ob = __shfl_xor(b, k), os = __shfl_xor(s, k);
    const int oi = __shfl_xor(id, k);
    if (ob > b || (ob == b && oi < id)) {
      s = fmaxf(b, os);
      b = ob;
      id = oi;
    } else {
      s = fmaxf(s, ob);
    }
  }
  if (lane == 0) {
    best[wave] = b;
    second[wave] = s;
    tokens[wave] = id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    b = best[0];
    s = second[0];
    id = tokens[0];
    for (int w = 1; w < 8; ++w) {
      if (best[w] > b || (best[w] == b && tokens[w] < id)) {
        s = fmaxf(b, second[w]);
        b = best[w];
        id = tokens[w];
      } else {
        s = fmaxf(s, best[w]);
      }
    }
    out[r] = {id, b - s};
  }
}

class Bf16DraftQuantHead {
 public:
  Bf16DraftQuantHead(const uint16_t* W_bf16, const int* dev_ids, int blocks, int cap_blocks, int bits,
                     ::crucible::huff_bf16::Bf16HuffmanDeviceView W_huff = {}, bool use_wmma = false)
      : W_bf16_(W_bf16), W_huff_(W_huff), bits_(bits), blocks_(blocks),
        cap_blocks_(std::min(cap_blocks, kDraftQMaxBlocks)), wmma_q2_(use_wmma && bits == 2) {
    if ((bits != 4 && bits != 2) || blocks < 1 || blocks > cap_blocks_) {
      std::fprintf(stderr, "BF16 low-bit draft head needs 2 or 4 bits and 1..%d blocks\n", cap_blocks_);
      std::exit(2);
    }
    const size_t max_rows = (size_t)cap_blocks_ * 128;
    try {
      HIP_OK(hipMalloc(&words_, max_rows * DraftQWords(kHidden, bits_) * sizeof(uint32_t)));
      HIP_OK(hipMalloc(&scales_, max_rows * DraftQScales(kHidden, bits_) * sizeof(__half)));
      HIP_OK(hipMalloc(&maxima_, (size_t)kDraftQMaxRows * cap_blocks_ * sizeof(float)));
      HIP_OK(hipMalloc(&chosen_, (size_t)kDraftQMaxRows * kDraftQBlocks * sizeof(int)));
      HIP_OK(hipMalloc(&rescored_, (size_t)kDraftQMaxRows * kDraftQBlocks * 128 * sizeof(float)));
      QuantizeRange(dev_ids, 0, blocks_);
      // Fixed (!adapt) heads have blocks_ == cap_blocks_ and never append, so release Huffman unpack scratch.
      if (blocks_ >= cap_blocks_ && huff_tmp_w_) {
        HIP_OK(hipDeviceSynchronize());
        if (uint16_t* p = std::exchange(huff_tmp_w_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        if (int* p = std::exchange(huff_tmp_ids_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
        huff_tmp_cap_ = 0;
      }
    } catch (...) {
      Release();
      throw;
    }
  }

  ~Bf16DraftQuantHead() { Release(); }
  void Release() noexcept {
    if (uint32_t* p = std::exchange(words_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (__half* p = std::exchange(scales_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(maxima_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (int* p = std::exchange(chosen_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (float* p = std::exchange(rescored_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (uint16_t* p = std::exchange(huff_tmp_w_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    if (int* p = std::exchange(huff_tmp_ids_, nullptr)) HIP_OK_CLEANUP(hipFree(p));
    huff_tmp_cap_ = 0;
  }
  Bf16DraftQuantHead(const Bf16DraftQuantHead&) = delete;
  Bf16DraftQuantHead& operator=(const Bf16DraftQuantHead&) = delete;

  bool AppendBlocks(const int* dev_new_ids, int new_count, hipStream_t stream = nullptr) {
    if (new_count <= 0) return true;
    if (blocks_ + new_count > cap_blocks_) return false;
    QuantizeRange(dev_new_ids, blocks_, new_count, stream);
    blocks_ += new_count;
    return true;
  }

  void Score(const float* x, __half* xh_scratch, int n, float* logits, const int* ids, DraftChoice* choice,
             hipStream_t stream = nullptr) const {
    if (n < 1 || n > kMaxStreams) std::abort();
    const int V = blocks_ * 128;
    for (int r0 = 0; r0 < n; r0 += kDraftQMaxRows) {
      const int chunk = std::min(kDraftQMaxRows, n - r0);
      const float* x_c = x + (size_t)r0 * kHidden;
      float* log_c = logits + (size_t)r0 * V;
      DraftChoice* ch_c = choice ? choice + r0 : nullptr;
      const int pack_blocks = (chunk * (kHidden / 8) + 255) / 256;
      Bf16DraftPackXKernel<<<pack_blocks, 256, 0, stream>>>(x_c, xh_scratch, chunk);
      if (bits_ == 4) LaunchCoarse<4>(xh_scratch, chunk, V, log_c, stream);
      else LaunchCoarse<2>(xh_scratch, chunk, V, log_c, stream);
      Bf16DraftQTopKKernel<<<chunk, 32, 0, stream>>>(maxima_, blocks_, chosen_);
      if (!W_bf16_ && W_huff_.Valid()) {
        ::crucible::huff_bf16::Bf16HuffmanDraftQRescoreKernel<<<dim3(32, kDraftQBlocks, chunk), 128, 0, stream>>>(
            W_huff_, xh_scratch, ids, chosen_, kDraftQBlocks, V, log_c, rescored_);
      } else {
        Bf16DraftQRescoreKernel<<<dim3(16, kDraftQBlocks, chunk), 256, 0, stream>>>(W_bf16_, xh_scratch, ids, chosen_, V,
                                                                                    log_c, rescored_);
      }
      if (ch_c) Bf16DraftQChoiceKernel<<<chunk, 256, 0, stream>>>(rescored_, chosen_, ids, ch_c);
    }
  }

  int Bits() const { return bits_; }
  int Blocks() const { return blocks_; }
  int Vocabulary() const { return blocks_ * 128; }
  size_t Bytes() const {
    return (size_t)blocks_ * 128 *
           (DraftQWords(kHidden, bits_) * sizeof(uint32_t) + DraftQScales(kHidden, bits_) * sizeof(__half));
  }

 private:
  void LaunchQuantize(const uint16_t* src_w, const int* src_ids, int dst_block0, int count, hipStream_t stream) {
    const int grid = count * 128;
    if (bits_ == 4) {
      Bf16DraftQuantizeBlocksKernel<4, false><<<grid, DraftQLoads(kHidden, 4), 0, stream>>>(
          src_w, src_ids, dst_block0, words_, scales_);
    } else if (wmma_q2_) {
      Bf16DraftQuantizeBlocksKernel<2, true><<<grid, DraftQLoads(kHidden, 2), 0, stream>>>(
          src_w, src_ids, dst_block0, words_, scales_);
    } else {
      Bf16DraftQuantizeBlocksKernel<2, false><<<grid, DraftQLoads(kHidden, 2), 0, stream>>>(
          src_w, src_ids, dst_block0, words_, scales_);
    }
  }

  void QuantizeRange(const int* dev_ids, int dst_block0, int count, hipStream_t stream = nullptr) {
    if (!W_bf16_ && W_huff_.Valid()) {
      constexpr int kHuffChunk = 64;  // 32 MiB persistent scratch; eliminates per-append hipMalloc and stream sync.
      const int need = std::min(count, kHuffChunk);
      if (need > huff_tmp_cap_) {
        if (huff_tmp_w_) HIP_OK(hipStreamSynchronize(stream));
        uint16_t* new_w = nullptr;
        int* new_ids = nullptr;
        try {
          HIP_OK(hipMalloc(&new_w, static_cast<size_t>(need) * 128 * kHidden * sizeof(uint16_t)));
          HIP_OK(hipMalloc(&new_ids, static_cast<size_t>(need) * sizeof(int)));
          std::vector<int> seq_ids(static_cast<size_t>(need));
          for (int i = 0; i < need; ++i) seq_ids[static_cast<size_t>(i)] = i;
          HIP_OK(hipMemcpy(new_ids, seq_ids.data(), static_cast<size_t>(need) * sizeof(int), hipMemcpyHostToDevice));
        } catch (...) {
          if (new_ids) HIP_OK_CLEANUP(hipFree(new_ids));
          if (new_w) HIP_OK_CLEANUP(hipFree(new_w));
          throw;
        }
        if (uint16_t* old_w = std::exchange(huff_tmp_w_, new_w)) HIP_OK_CLEANUP(hipFree(old_w));
        if (int* old_ids = std::exchange(huff_tmp_ids_, new_ids)) HIP_OK_CLEANUP(hipFree(old_ids));
        huff_tmp_cap_ = need;
      }
      for (int off = 0; off < count; off += huff_tmp_cap_) {
        const int c = std::min(huff_tmp_cap_, count - off);
        ::crucible::huff_bf16::LaunchBf16HuffmanUnpackBlocks(W_huff_, dev_ids + off, c, huff_tmp_w_, stream);
        LaunchQuantize(huff_tmp_w_, huff_tmp_ids_, dst_block0 + off, c, stream);
      }
      return;
    }
    LaunchQuantize(W_bf16_, dev_ids, dst_block0, count, stream);
  }

  template <int BITS>
  void LaunchCoarse(const __half* xh, int n, int V, float* logits, hipStream_t stream) const {
    const auto* w = reinterpret_cast<const uint4*>(words_);
    if constexpr (BITS == 2) {
      if (wmma_q2_) {
        if (n == 1) DraftQ2TileVecKernel<1><<<blocks_, 256, 0, stream>>>(w, scales_, xh, n, V, logits, maxima_);
        else if (n == 2) DraftQ2TileVecKernel<2><<<blocks_, 256, 0, stream>>>(w, scales_, xh, n, V, logits, maxima_);
        else DraftQ2WmmaKernel<<<blocks_, 256, 0, stream>>>(w, scales_, xh, n, V, logits, maxima_);
        return;
      }
    }
    // DraftQGemvKernel supports NR <= 8, so chunk n > 8 cleanly in steps of 8 rows (matches DraftQuantHead::Launch).
    for (int r0 = 0; r0 < n; r0 += 8) {
      const int cn = std::min(8, n - r0);
      const __half* xh_c = xh + (size_t)r0 * kHidden;
      float* log_c = logits + (size_t)r0 * V;
      float* max_c = maxima_ + (size_t)r0 * blocks_;
      const int rows = cn <= 1 ? 1 : cn <= 2 ? 2 : cn <= 4 ? 4 : 8;
      const size_t lds = (size_t)rows * kHidden * sizeof(__half);
      if (rows == 1) DraftQGemvKernel<BITS, 1><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V, log_c, max_c);
      else if (rows == 2) DraftQGemvKernel<BITS, 2><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V, log_c, max_c);
      else if (rows == 4) DraftQGemvKernel<BITS, 4><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V, log_c, max_c);
      else DraftQGemvKernel<BITS, 8><<<blocks_, 256, lds, stream>>>(w, scales_, xh_c, cn, V, log_c, max_c);
    }
  }

  const uint16_t* W_bf16_;
  ::crucible::huff_bf16::Bf16HuffmanDeviceView W_huff_;
  int bits_, blocks_, cap_blocks_;
  bool wmma_q2_ = false;
  uint32_t* words_ = nullptr;
  __half* scales_ = nullptr;
  float* maxima_ = nullptr;
  int* chosen_ = nullptr;
  float* rescored_ = nullptr;
  uint16_t* huff_tmp_w_ = nullptr;
  int* huff_tmp_ids_ = nullptr;
  int huff_tmp_cap_ = 0;
};

}  // namespace crucible::qwen4
