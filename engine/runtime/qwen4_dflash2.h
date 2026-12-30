// DFlash2 parallel block-diffusion drafter for Qwen4-35B-A3B (RadixArk/Qwen4-35B-A3B-Dflash2).
//
// Captures the 4-stream hyper-connection mean after target layers {19, 23, 27, 31, 35}, projects committed tokens
// through fc + hidden_norm into a 2048-token sliding-window draft KV cache across 5 causal GQA layers, drafts a
// block of 8 tokens [anchor, MASK x 7] in one parallel pass with 2-tap grouped dynamic convolutions around every
// attention and MLP sublayer, scores top-16 unary candidates via the target lm_head, and walks the rank-256
// predecessor/successor bigram transition lattice to propose 7 coherent tokens for exact 8-row target verification.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <type_traits>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../exl3/safetensors.h"
#include "../model/flashnext/geometry.h"
#include "draft_accept.h"
#include "dflash_tree.h"
#include "qwen4_dflash2_window.h"

#ifdef __HIPCC__
#include "../exl3/kernels/exl3_gemv.h"
#include "../gfx1151/common.h"
#include "../gfx1151/graph.h"
#include "../layers/qwen4_kernels.h"
#endif

namespace crucible::qwen4 {

inline constexpr int kDFlashLayers = 5;
inline constexpr int kDFlashAuxCount = 5;
inline constexpr std::array<int, kDFlashAuxCount> kDFlashTargetLayers{19, 23, 27, 31, 35};
inline constexpr int kDFlashHidden = kHidden;       // 2048
inline constexpr int kDFlashAuxWidth = kDFlashAuxCount * kDFlashHidden;  // 10240
inline constexpr int kDFlashInter = 3 * kDFlashHidden;  // 6144
inline constexpr int kDFlashQHeads = 16;
inline constexpr int kDFlashKvHeads = 2;
inline constexpr int kDFlashHeadDim = 128;
inline constexpr int kDFlashGqaRatio = kDFlashQHeads / kDFlashKvHeads;  // 8
inline constexpr int kDFlashKvWidth = kDFlashKvHeads * kDFlashHeadDim;  // 256
inline constexpr int kDFlashMaxBlock = dflash::kBlockRows;
inline constexpr int kDFlashMaxProposals = kDFlashMaxBlock - 1;  // 15
// DFlash2 q_proj and o_proj always run fixed R = kDFlashBlock (8) rows on one stream, so they opt into the
// single-pass 8-row fp16-staged square kernel (identical to v0.42.9) rather than two 4-row float launches.
inline constexpr bool kDFlashSquareUseFp16R8 = true;
inline constexpr int kDFlashTaps = 2;
inline constexpr int kDFlashConvGroupSize = 16;
inline constexpr int kDFlashConvGroups = kDFlashHidden / kDFlashConvGroupSize;  // 128
inline constexpr int kDFlashConvProjOut = 2 * kDFlashTaps * kDFlashConvGroups;  // 512
inline constexpr int kDFlashSelRank = 256;
inline constexpr int kDFlashSelTopK = 16;
inline constexpr int kDFlashTopKChunks = 32;
inline constexpr int kDFlashMaskTokenId = 248077;
inline constexpr float kDFlashRmsEps = 1e-6f;
inline constexpr double kDFlashRopeTheta = 10000000.0;
inline constexpr int kDFlashRopePairs = kDFlashHeadDim / 2;  // 64

struct DFlashSelection {
  std::array<int, kDFlashMaxProposals> tokens{};
  std::array<float, kDFlashMaxProposals> margins{};
};

struct DFlashCommitSpan { int slot, pos, first, count; };

// Keep the Q8 decode GEMV reduction. Never project a gap left by rejected proposals.
template <class Run>
void ForDFlashCommitRuns(std::span<const DFlashCommitSpan> spans, Run run) {
  while (!spans.empty()) {
    int rows = spans.front().count;
    size_t n = 1;
    while (n < spans.size() && spans[n].first == spans.front().first + rows &&
           rows + spans[n].count <= kDFlashBlock) {
      rows += spans[n++].count;
    }
    run(spans.first(n), rows);
    spans = spans.subspan(n);
  }
}

// Each slice contains an anchor and a causal prefix. Four single-proposal
// requests therefore fit the same eight-row projections as two longer ones.
inline constexpr int kDFlashHalf = kDFlashBlock / 2;
inline int DFlashGroupSize(std::span<const int> caps) {
  if (caps.size() >= 4 && std::all_of(caps.begin(), caps.begin() + 4, [](int n) { return n == 1; })) return 4;
  return caps.size() >= 2 ? 2 : int(caps.size());
}
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr bool DFlashHasPrevious(int row, int width) {
  // Width is 2 or 4 for packed blocks, 16 for a solo block of any length.
  return (row & (width - 1)) != 0;
}

template <int N>
inline std::array<DFlashSelection, N> DFlashUnpack(const DFlashSelection& packed) {
  static_assert(N == 2 || N == 4);
  constexpr int width = kDFlashBlock / N;
  std::array<DFlashSelection, N> slices{};
  for (int i = 0; i < N; ++i) {
    slices[i].tokens.fill(-1);
    const int off = i * width;
    std::copy_n(packed.tokens.begin() + off, width - 1, slices[i].tokens.begin());
    std::copy_n(packed.margins.begin() + off, width - 1, slices[i].margins.begin());
  }
  return slices;
}

struct DFlashWalkOut {
  int tokens[kDFlashMaxProposals];
  float margins[kDFlashMaxProposals];
};
static_assert(sizeof(DFlashWalkOut) <= 32 * sizeof(float));

// Returns the aux tap slot (0..4) for target layer `li`, or -1 if `li` is not captured.
constexpr int DFlashAuxSlot(int li) {
  for (int i = 0; i < kDFlashAuxCount; ++i)
    if (kDFlashTargetLayers[i] == li) return i;
  return -1;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint32_t DFlashFloatBits(float x) {
#ifdef __HIP_DEVICE_COMPILE__
  return __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float DFlashBitsFloat(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(u);
#else
  float y;
  std::memcpy(&y, &u, sizeof(y));
  return y;
#endif
}

// Host-and-device BF16 round-to-nearest-even (matches the checkpoint's BF16 conv_prepare / conv_finish materialization).
#ifdef __HIPCC__
__host__ __device__
#endif
inline float DFlashRoundBf16(float x) {
  uint32_t u = DFlashFloatBits(x);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  u &= 0xFFFF0000u;
  return DFlashBitsFloat(u);
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint16_t DFlashFloatToBf16(float x) {
  uint32_t u = DFlashFloatBits(x);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return uint16_t(u >> 16);
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float DFlashBf16ToFloat(uint16_t b) {
  return DFlashBitsFloat(uint32_t(b) << 16);
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline bool DFlashIsFinite(float x) {
  return (DFlashFloatBits(x) & 0x7F800000u) != 0x7F800000u;
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline float DFlashComputeMargin(float best_score, float second_score) {
  if (!DFlashIsFinite(best_score)) return 0.f;
  if (second_score == -INFINITY) return INFINITY;
  if (!DFlashIsFinite(second_score)) return 0.f;
  const float diff = best_score - second_score;
  return diff > 0.f ? diff : 0.f;
}

}  // namespace crucible::qwen4

#include "qwen4_dflash2_quant.h"

namespace crucible::qwen4 {

// Precomputed FP32 NeoX RoPE inverse-frequency table for head_dim=128 (matches ops.h:676-711).
inline void DFlashFillRopeInvFreqHost(float* out) {
  for (int i = 0; i < kDFlashRopePairs; ++i) {
    out[i] = static_cast<float>(std::pow(kDFlashRopeTheta, -2.0 * double(i) / double(kDFlashHeadDim)));
  }
}

#ifdef __HIPCC__
__host__ __device__
#endif
inline void DFlashRopeCosSin(const float* rope_inv_freq, int pos, int i, float& cs, float& sn) {
  const float ang = static_cast<float>(pos) * rope_inv_freq[i];
  cs = cosf(ang);
  sn = sinf(ang);
}

// Pure CPU reference helpers (used directly by tests/qwen4_dflash2_test.cpp).
inline void DFlashConvPrepareRef(const float* proj, const float* x, const uint16_t* base0,
                                 float* y, float* d1, int block_size) {
  constexpr int G = kDFlashConvGroups;
  constexpr int GS = kDFlashConvGroupSize;
  constexpr int NC = kDFlashConvProjOut;
  for (int t = 0; t < block_size; ++t) {
    for (int g = 0; g < G; ++g) {
      const float d0_0 = DFlashRoundBf16(proj[t * NC + 0 * G + g]);
      const float d0_1 = DFlashRoundBf16(proj[t * NC + 1 * G + g]);
      d1[(t * 2 + 0) * G + g] = DFlashRoundBf16(proj[t * NC + 2 * G + g]);
      d1[(t * 2 + 1) * G + g] = DFlashRoundBf16(proj[t * NC + 3 * G + g]);
      for (int s = 0; s < GS; ++s) {
        const int c = g * GS + s;
        float acc = (DFlashBf16ToFloat(base0[0 * kDFlashHidden + c]) + d0_0) * x[t * kDFlashHidden + c];
        if (t >= 1)
          acc += (DFlashBf16ToFloat(base0[1 * kDFlashHidden + c]) + d0_1) * x[(t - 1) * kDFlashHidden + c];
        y[t * kDFlashHidden + c] = DFlashRoundBf16(acc);
      }
    }
  }
}

inline void DFlashTopK16TwoStageRef(const float* row, int V, const int* block_ids,
                                   int* out_ids, float* out_vals) {
  const int chunk = (V + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  int tmp_ids[kDFlashTopKChunks * kDFlashSelTopK];
  float tmp_vals[kDFlashTopKChunks * kDFlashSelTopK];
  for (int ch = 0; ch < kDFlashTopKChunks; ++ch) {
    const int begin = ch * chunk;
    const int end = std::min(V, begin + chunk);
    int picked[kDFlashSelTopK];
    for (int k = 0; k < kDFlashSelTopK; ++k) {
      float bv = -INFINITY;
      int bi = -1;
      for (int j = begin; j < end; ++j) {
        bool skip = false;
        for (int p = 0; p < k; ++p)
          if (picked[p] == j) { skip = true; break; }
        if (skip) continue;
        const float v = row[j];
        if (v > bv || (v == bv && (bi < 0 || j < bi))) bv = v, bi = j;
      }
      picked[k] = bi;
      tmp_ids[ch * kDFlashSelTopK + k] = bi;
      tmp_vals[ch * kDFlashSelTopK + k] = bv;
    }
  }
  constexpr int M = kDFlashTopKChunks * kDFlashSelTopK;
  int picked[kDFlashSelTopK];
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    float bv = -INFINITY;
    int bi = -1;
    int bpos = -1;
    for (int j = 0; j < M; ++j) {
      const int idx = tmp_ids[j];
      if (idx < 0) continue;
      bool skip = false;
      for (int p = 0; p < k; ++p)
        if (picked[p] == j) { skip = true; break; }
      if (skip) continue;
      const float v = tmp_vals[j];
      if (v > bv || (v == bv && (bi < 0 || idx < bi))) bv = v, bi = idx, bpos = j;
    }
    picked[k] = bpos;
    out_ids[k] = (bi >= 0 && block_ids) ? (block_ids[bi >> 7] * 128 + (bi & 127)) : bi;
    out_vals[k] = bv;
  }
}

inline void DFlashSelectorGreedyWalkRef(const int* cand_ids, const float* unary_logits,
                                        const float* hidden_proj, const uint16_t* pred_cb,
                                        const uint16_t* succ_cb, int anchor_tok,
                                        int proposals, int top_k, int rank, int* out_tokens,
                                        float* out_margins = nullptr) {
  int prev = anchor_tok;
  for (int e = 0; e < proposals; ++e) {
    float best_score = -INFINITY;
    float second_score = -INFINITY;
    int best_id = -1;
    bool saw_nan = false;
    for (int c = 0; c < top_k; ++c) {
      const int cid = cand_ids[e * top_k + c];
      if (cid < 0) continue;
      float dot = 0.f;
      for (int r = 0; r < rank; ++r) {
        const float pv = DFlashBf16ToFloat(pred_cb[(size_t)prev * rank + r]) * hidden_proj[e * rank + r];
        dot += pv * DFlashBf16ToFloat(succ_cb[(size_t)cid * rank + r]);
      }
      const float score = unary_logits[e * top_k + c] + dot;
      if (score != score) saw_nan = true;
      if (score > best_score) {
        second_score = best_score;
        best_score = score;
        best_id = cid;
      } else {
        if (score > second_score) second_score = score;
        if (best_id < 0) best_id = cid;
      }
    }
    out_tokens[e] = best_id;
    if (best_id < 0) {
      // No candidate (NaN row): propose nothing from this slot on.
      if (out_margins) out_margins[e] = 0.f;
      for (int f = e + 1; f < proposals; ++f) {
        out_tokens[f] = -1;
        if (out_margins) out_margins[f] = 0.f;
      }
      return;
    }
    if (out_margins) out_margins[e] = saw_nan ? 0.f : DFlashComputeMargin(best_score, second_score);
    prev = best_id;
  }
}

// Shared DFlash2 proposal count and adaptive depth helpers (defined in draft_accept.h so greedy and
// sampled loops share one implementation).
using ::crucible::DFlashAdaptiveProposalCount;
using ::crucible::DFlashProposalCount;

inline constexpr uint64_t kDFlashMaxHeaderBytes = 64ull << 20;
inline constexpr size_t kDFlashMaxTensorRank = 16, kDFlashMaxTensorEntries = 4096;
struct DFlashTensorEntry {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t begin = 0, end = 0;
};
struct DFlashMappedSafetensors {
  void* ptr = nullptr;
  size_t size = 0, data_bytes = 0;
  uint64_t hdr_len = 0;
  std::unordered_map<std::string, DFlashTensorEntry> entries;
  DFlashMappedSafetensors() = default;
  DFlashMappedSafetensors(const DFlashMappedSafetensors&) = delete;
  DFlashMappedSafetensors& operator=(const DFlashMappedSafetensors&) = delete;
  DFlashMappedSafetensors(DFlashMappedSafetensors&& o) noexcept
      : ptr(std::exchange(o.ptr, nullptr)), size(std::exchange(o.size, 0)), data_bytes(o.data_bytes),
        hdr_len(o.hdr_len), entries(std::move(o.entries)) {}
  DFlashMappedSafetensors& operator=(DFlashMappedSafetensors&& o) noexcept {
    if (this != &o) {
      if (ptr && ptr != MAP_FAILED) ::munmap(ptr, size);
      ptr = std::exchange(o.ptr, nullptr); size = std::exchange(o.size, 0);
      data_bytes = o.data_bytes; hdr_len = o.hdr_len; entries = std::move(o.entries);
    }
    return *this;
  }
  ~DFlashMappedSafetensors() { if (ptr && ptr != MAP_FAILED) ::munmap(ptr, size); }
  const uint8_t* Payload() const { return static_cast<const uint8_t*>(ptr) + 8 + hdr_len; }
};
inline DFlashMappedSafetensors OpenAndParseDFlash2Safetensors(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
  if (fd < 0) throw std::runtime_error("DFlash2: cannot open " + path);
  struct stat st_buf{};
  if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode) || st_buf.st_size < 16) {
    ::close(fd);
    throw std::runtime_error("DFlash2: invalid safetensors file " + path);
  }
  const size_t fsize = static_cast<size_t>(st_buf.st_size);
  void* base_ptr = ::mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (base_ptr == MAP_FAILED) throw std::runtime_error("DFlash2: mmap failed for " + path);
  DFlashMappedSafetensors out;
  out.ptr = base_ptr; out.size = fsize;
  std::memcpy(&out.hdr_len, base_ptr, sizeof(out.hdr_len));
  if (out.hdr_len == 0 || out.hdr_len > kDFlashMaxHeaderBytes || out.hdr_len > fsize - 8)
    throw std::runtime_error("DFlash2: corrupt safetensors header length");
  out.data_bytes = fsize - (8 + static_cast<size_t>(out.hdr_len));
  st::Scanner sc(std::string_view(static_cast<const char*>(base_ptr) + 8, out.hdr_len), path, /*recover=*/true);
  sc.Expect('{');
  while (!sc.Peek('}')) {
    const std::string name = sc.Str();
    sc.Expect(':');
    if (name == "__metadata__") { sc.Skip(); }
    else {
      if (out.entries.size() >= kDFlashMaxTensorEntries) throw std::runtime_error("DFlash2: too many safetensors entries");
      DFlashTensorEntry e;
      sc.Expect('{');
      while (!sc.Peek('}')) {
        const std::string k = sc.Str();
        sc.Expect(':');
        if (k == "dtype") e.dtype = sc.Str();
        else if (k == "shape") {
          sc.Expect('[');
          while (!sc.Peek(']')) {
            if (e.shape.size() >= kDFlashMaxTensorRank) throw std::runtime_error("DFlash2: tensor rank exceeds limit");
            e.shape.push_back(sc.Int());
            sc.Separator(']');
          }
          sc.Expect(']');
        } else if (k == "data_offsets") {
          sc.Expect('['); e.begin = sc.Uint(); sc.Expect(','); e.end = sc.Uint(); sc.Expect(']');
        } else { sc.Skip(); }
        sc.Separator('}');
      }
      sc.Expect('}');
      if (!out.entries.emplace(name, std::move(e)).second) throw std::runtime_error("DFlash2: duplicate tensor key " + name);
    }
    sc.Separator('}');
  }
  sc.Expect('}');
  sc.Finish();
  return out;
}

// Grows a device aux_concat buffer [cap, kDFlashAuxWidth] of floats. Clears ptr and cap before releasing the previous
// allocation and commits both only after alloc succeeds so a hipMalloc OOM never double-frees in FreeArenas.
template <class AllocFn, class FreeFn>
inline void EnsureDFlashAuxCapacity(float*& ptr, int& cap, int rows, AllocFn&& alloc, FreeFn&& free_fn) {
  if (rows <= cap) return;
  if (ptr) { float* old = std::exchange(ptr, nullptr); cap = 0; free_fn(old); }
  const int next_cap = std::max(rows, 64);
  float* next = nullptr;
  alloc(&next, static_cast<size_t>(next_cap) * kDFlashAuxWidth * sizeof(float));
  ptr = next;
  cap = next_cap;
}

#ifdef __HIPCC__

// ---- DFlash2 GPU kernels (gfx1151 wave32, SCRATCH=0) ------------------------------------------

// Captures the post-HC mixed attention input x_[R, 2048] (layer[l+1].hca = %next_mixed) into aux[r][slot][d].
// Matches RadixArk/Qwen4-35B-A3B-Dflash2 training features (layer[l+1].attn_boundary.prepare) and cuts tap
// global memory reads 4x vs averaging all 4 residual streams.
template <bool X_FP16 = false>
__global__ void __launch_bounds__(256) DFlashCaptureMixedKernel(const void* __restrict__ X,
                                                                float* __restrict__ aux_concat, int slot, int R) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (r >= R || d >= kDFlashHidden) return;
  float v;
  if constexpr (X_FP16) {
    v = __half2float(static_cast<const __half*>(X)[(size_t)r * kDFlashHidden + d]);
  } else {
    v = static_cast<const float*>(X)[(size_t)r * kDFlashHidden + d];
  }
  aux_concat[(size_t)r * kDFlashAuxWidth + slot * kDFlashHidden + d] = DFlashRoundBf16(v);
}

// Captures the mean of Qwen4's 4 FP32 hyper-connection streams into interleaved aux[r][slot][d].
template <bool H_FP16 = false>
__global__ void __launch_bounds__(256) DFlashCaptureAuxKernel(const float* __restrict__ H, int ldh,
                                                              float* __restrict__ aux_concat, int slot, int R) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (r >= R || d >= kDFlashHidden) return;
  float m;
  if constexpr (H_FP16) {
    const uint16_t* row = reinterpret_cast<const uint16_t*>(H) + (size_t)r * ldh;
    m = 0.25f * (Fp16ToFloat(row[d]) + Fp16ToFloat(row[kDFlashHidden + d]) +
                 Fp16ToFloat(row[2 * kDFlashHidden + d]) + Fp16ToFloat(row[3 * kDFlashHidden + d]));
  } else {
    const float* row = H + (size_t)r * ldh;
    m = 0.25f * (row[d] + row[kDFlashHidden + d] + row[2 * kDFlashHidden + d] + row[3 * kDFlashHidden + d]);
  }
  aux_concat[(size_t)r * kDFlashAuxWidth + slot * kDFlashHidden + d] = DFlashRoundBf16(m);
}

// Standard Qwen3 RMSNorm: y[r, d] = w[d] * x[r, d] * rsqrt(mean(x^2) + eps), optional BF16 output rounding.
template <bool kRoundOut>
__global__ void __launch_bounds__(256) DFlashRmsNormKernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                                           float* __restrict__ y, int R, float eps) {
  __shared__ float smem[8];
  const int r = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const float* xr = x + (size_t)r * kDFlashHidden;
  float* yr = y + (size_t)r * kDFlashHidden;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = xr[i * 256 + tid];
    ss += v * v;
  }
  ss = WaveSum(ss);
  if (lane == 0) smem[wave] = ss;
  __syncthreads();
  float total = (tid < 8) ? smem[tid] : 0.f;
  total = WaveSum(total);
  if (tid == 0) smem[0] = rsqrtf(total / float(kDFlashHidden) + eps);
  __syncthreads();
  const float inv = smem[0];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = i * 256 + tid;
    const float v = xr[d] * inv * DFlashBf16ToFloat(w[d]);
    yr[d] = kRoundOut ? DFlashRoundBf16(v) : v;
  }
}

// Graph replays change these three scalars without replacing any kernel nodes.
struct DFlashStep {
  int pos, anchor, start;
  const int* device;
  __device__ int Position() const { return device ? device[0] : pos; }
  __device__ int Anchor() const { return device ? device[1] : anchor; }
  __device__ int Start() const { return device ? device[2] : start; }
};

// Only the draft stream uses this cache. ReadSelection synchronizes each replay
// before the next slot can reuse the parameters or evict an executable.
class DFlashGraphRuntime {
  struct Release {
    void operator()(hipGraphExec_t exec) const noexcept { HIP_OK_CLEANUP(hipGraphExecDestroy(exec)); }
  };
  using Exec = std::unique_ptr<std::remove_pointer_t<hipGraphExec_t>, Release>;
  DFlashGraphCache<Exec> cache_;
  hipStream_t stream_ = nullptr;
  hipEvent_t ready_ = nullptr;
  int* params_ = nullptr;
  std::array<int, 3> host_{};
 public:
  ~DFlashGraphRuntime() {
    Clear();
    if (params_) HIP_OK_CLEANUP(hipFree(params_));
    if (ready_) HIP_OK_CLEANUP(hipEventDestroy(ready_));
    if (stream_) HIP_OK_CLEANUP(hipStreamDestroy(stream_));
  }
  void Clear() { cache_.Clear(); }

  template <class Emit>
  hipStream_t Replay(DFlashGraphKey key, DFlashStep step, Emit emit) {
    if (!stream_) HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    if (!ready_) HIP_OK(hipEventCreateWithFlags(&ready_, hipEventDisableTiming));
    if (!params_) HIP_OK(hipMalloc(&params_, sizeof(host_)));
    auto& exec = cache_.Get(key);
    if (!exec) {
      step.device = params_;
      hipGraph_t graph = nullptr;
      HIP_OK(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal));
      try {
        emit(stream_, step);
      } catch (...) {
        HIP_OK_CLEANUP(hipStreamEndCapture(stream_, &graph));
        if (graph) HIP_OK_CLEANUP(hipGraphDestroy(graph));
        throw;
      }
      HIP_OK(hipStreamEndCapture(stream_, &graph));
      hipGraphExec_t result = nullptr;
      const auto status = crucible::InstantiateGraph(&result, graph);
      HIP_OK_CLEANUP(hipGraphDestroy(graph));
      HIP_OK(status);
      exec.reset(result);
    }
    HIP_OK(hipEventRecord(ready_, nullptr));
    HIP_OK(hipStreamWaitEvent(stream_, ready_, 0));
    host_ = {step.pos, step.anchor, step.start};
    HIP_OK(hipMemcpyAsync(params_, host_.data(), sizeof(host_), hipMemcpyHostToDevice, stream_));
    HIP_OK(hipGraphLaunch(exec.get(), stream_));
    return stream_;
  }
};

struct DFlashPartner {
  int slot = -1;
  DFlashStep step{};
};

// The first slot may use graph parameters. Extra slots always use launch arguments.
struct DFlashExtras {
  int second = -1, third = -1, fourth = -1;
  __host__ __device__ int Count() const { return second < 0 ? 1 : third < 0 ? 2 : 4; }
  __host__ __device__ int Width() const { return second < 0 ? kDFlashMaxBlock : third < 0 ? kDFlashHalf : 2; }
  __device__ int Slice(int row) const { return second < 0 ? 0 : third < 0 ? row >> 2 : row >> 1; }
  __device__ int At(int i) const { return i == 1 ? second : i == 2 ? third : fourth; }
};

inline DFlashExtras DFlashValues(std::span<const DFlashPartner> peers, int DFlashStep::*field) {
  if (peers.empty()) return {};
  if (peers.size() == 1) return {peers[0].step.*field};
  if (peers.size() != 3) throw std::invalid_argument("DFlash2 needs one, two or four streams");
  return {peers[0].step.*field, peers[1].step.*field, peers[2].step.*field};
}
__global__ void __launch_bounds__(256) DFlashEmbedBlockKernel(const uint16_t* __restrict__ emb_bf16,
                                                              const __half* __restrict__ emb_f16, bool is_bf16,
                                                              DFlashStep step, DFlashExtras anchors, int block_size,
                                                              float* __restrict__ out) {
  const int r = blockIdx.y;
  const int d = blockIdx.x * 256 + threadIdx.x;
  if (r >= block_size || d >= kDFlashHidden) return;
  const int tok = r == 0 ? step.Anchor() : DFlashHasPrevious(r, anchors.Width()) ? kDFlashMaskTokenId
                                                                                : anchors.At(anchors.Slice(r));
  const float v = is_bf16 ? DFlashBf16ToFloat(emb_bf16[(size_t)tok * kDFlashHidden + d])
                          : __half2float(emb_f16[(size_t)tok * kDFlashHidden + d]);
  out[(size_t)r * kDFlashHidden + d] = v;
}

// Side-0 grouped dynamic 2-tap convolution + store side-1 BF16-rounded deltas. Grid (kDFlashHidden/256, block_size).
__global__ void __launch_bounds__(256) DFlashConvPrepareKernel(const float* __restrict__ proj,
                                                               const float* __restrict__ x,
                                                               const uint16_t* __restrict__ base0,
                                                               float* __restrict__ y, float* __restrict__ d1,
                                                               int block_size, int width) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (t >= block_size || c >= kDFlashHidden) return;
  const int g = c / kDFlashConvGroupSize;
  const float* pt = proj + t * kDFlashConvProjOut;
  const float d0_0 = DFlashRoundBf16(pt[g]);
  const float d0_1 = DFlashRoundBf16(pt[kDFlashConvGroups + g]);
  if ((c & (kDFlashConvGroupSize - 1)) == 0) {
    d1[(t * 2 + 0) * kDFlashConvGroups + g] = DFlashRoundBf16(pt[2 * kDFlashConvGroups + g]);
    d1[(t * 2 + 1) * kDFlashConvGroups + g] = DFlashRoundBf16(pt[3 * kDFlashConvGroups + g]);
  }
  float acc = (DFlashBf16ToFloat(base0[c]) + d0_0) * x[t * kDFlashHidden + c];
  if (DFlashHasPrevious(t, width)) acc += (DFlashBf16ToFloat(base0[kDFlashHidden + c]) + d0_1) * x[(t - 1) * kDFlashHidden + c];
  y[t * kDFlashHidden + c] = DFlashRoundBf16(acc);
}

// Fused side-1 grouped dynamic 2-tap conv + BF16 round + residual add + RMSNorm.
// When kSkipAnchor=true (final layer), launches kDFlashProposals (7) blocks for t = 1..7 and writes
// directly to y_norm[0..6] (proposal_hidden_out), eliminating the 56 KB D2D copy and anchor row norm.
template <bool kSkipAnchor = false>
__global__ void __launch_bounds__(256) DFlashConvFinishAddNormKernel(const float* __restrict__ x,
                                                                     const float* __restrict__ d1,
                                                                     const uint16_t* __restrict__ base1,
                                                                     const float* __restrict__ residual,
                                                                     const uint16_t* __restrict__ norm_w,
                                                                     float* __restrict__ y_norm,
                                                                     float* __restrict__ res_out, float eps, int width) {
  __shared__ float smem[8];
  const int out_t = blockIdx.x;
  const int t = kSkipAnchor ? (out_t + 1) : out_t;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  float vals[8];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = i * 256 + tid;
    const int g = c / kDFlashConvGroupSize;
    const float d1_0 = d1[(t * 2 + 0) * kDFlashConvGroups + g];
    const float d1_1 = d1[(t * 2 + 1) * kDFlashConvGroups + g];
    float acc = (DFlashBf16ToFloat(base1[c]) + d1_0) * x[t * kDFlashHidden + c];
    if (DFlashHasPrevious(t, width)) acc += (DFlashBf16ToFloat(base1[kDFlashHidden + c]) + d1_1) * x[(t - 1) * kDFlashHidden + c];
    const float s = DFlashRoundBf16(acc) + residual[t * kDFlashHidden + c];
    const float sr = DFlashRoundBf16(s);
    if (res_out) res_out[t * kDFlashHidden + c] = sr;
    vals[i] = sr;
    ss += sr * sr;
  }
  ss = WaveSum(ss);
  if (lane == 0) smem[wave] = ss;
  __syncthreads();
  float total = (tid < 8) ? smem[tid] : 0.f;
  total = WaveSum(total);
  if (tid == 0) smem[0] = rsqrtf(total / float(kDFlashHidden) + eps);
  __syncthreads();
  const float inv = smem[0];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c = i * 256 + tid;
    y_norm[out_t * kDFlashHidden + c] = DFlashRoundBf16(vals[i] * inv * DFlashBf16ToFloat(norm_w[c]));
  }
}

// Per-head RMSNorm + NeoX RoPE (full head_dim=128, theta=10M) for context KV commit into 2048-slot ring cache.
// Uses precomputed FP32 inverse-frequency table (matching ops.h:676-711). Grid (kDFlashKvHeads, count), 64 threads.
__global__ void __launch_bounds__(64) DFlashCtxKvWriteKernel(const float* __restrict__ k_in,
                                                             const float* __restrict__ v_in,
                                                             const uint16_t* __restrict__ k_norm_w,
                                                             const float* __restrict__ rope_inv_freq,
                                                             uint16_t* __restrict__ k_cache,
                                                             uint16_t* __restrict__ v_cache, int pos0, int count) {
  __shared__ float smem[2];
  const int h = blockIdx.x, r = blockIdx.y;
  const int i = threadIdx.x;  // 0..63
  if (r >= count || h >= kDFlashKvHeads) return;
  const int pos = pos0 + r;
  const int slot = pos % kDFlashWindow;
  const float* kr = k_in + (size_t)r * kDFlashKvWidth + h * kDFlashHeadDim;
  const float* vr = v_in + (size_t)r * kDFlashKvWidth + h * kDFlashHeadDim;
  const float k0 = kr[i], k1 = kr[i + 64];
  float ss = WaveSum(k0 * k0 + k1 * k1);
  if ((i & 31) == 0) smem[i >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem[0] + smem[1]) / float(kDFlashHeadDim) + kDFlashRmsEps);
  const float n0 = k0 * inv * DFlashBf16ToFloat(k_norm_w[i]);
  const float n1 = k1 * inv * DFlashBf16ToFloat(k_norm_w[i + 64]);
  float cs = 0.f, sn = 0.f;
  DFlashRopeCosSin(rope_inv_freq, pos, i, cs, sn);
  uint16_t* kd = k_cache + ((size_t)slot * kDFlashKvHeads + h) * kDFlashHeadDim;
  uint16_t* vd = v_cache + ((size_t)slot * kDFlashKvHeads + h) * kDFlashHeadDim;
  kd[i] = DFlashFloatToBf16(n0 * cs - n1 * sn);
  kd[i + 64] = DFlashFloatToBf16(n1 * cs + n0 * sn);
  vd[i] = DFlashFloatToBf16(vr[i]);
  vd[i + 64] = DFlashFloatToBf16(vr[i + 64]);
}

// In-place per-head RMSNorm + NeoX RoPE for Q (16 heads) and K (2 heads) of the 8-token draft block.
// Uses precomputed FP32 inverse-frequency table (matching ops.h:676-711). Grid (kDFlashQHeads + kDFlashKvHeads, kDFlashBlock), 64 threads.
__global__ void __launch_bounds__(64) DFlashBlockQkNormRopeKernel(float* __restrict__ Q, float* __restrict__ K,
                                                                  const uint16_t* __restrict__ q_norm_w,
                                                                  const uint16_t* __restrict__ k_norm_w,
                                                                  const float* __restrict__ rope_inv_freq, DFlashStep step, DFlashExtras positions) {
  __shared__ float smem[2];
  const int bh = blockIdx.x, r = blockIdx.y, i = threadIdx.x;
  const bool is_k = bh >= kDFlashQHeads;
  const int h = is_k ? (bh - kDFlashQHeads) : bh;
  float* ptr = is_k ? (K + (size_t)r * kDFlashKvWidth + h * kDFlashHeadDim)
                    : (Q + (size_t)r * kDFlashHidden + h * kDFlashHeadDim);
  const uint16_t* nw = is_k ? k_norm_w : q_norm_w;
  const float x0 = ptr[i], x1 = ptr[i + 64];
  float ss = WaveSum(x0 * x0 + x1 * x1);
  if ((i & 31) == 0) smem[i >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((smem[0] + smem[1]) / float(kDFlashHeadDim) + kDFlashRmsEps);
  const float n0 = x0 * inv * DFlashBf16ToFloat(nw[i]);
  const float n1 = x1 * inv * DFlashBf16ToFloat(nw[i + 64]);
  float cs = 0.f, sn = 0.f;
  const int slice = positions.Slice(r);
  const int pos = slice ? positions.At(slice) + (r & (positions.Width() - 1)) : step.Position() + r;
  DFlashRopeCosSin(rope_inv_freq, pos, i, cs, sn);
  ptr[i] = DFlashRoundBf16(n0 * cs - n1 * sn);
  ptr[i + 64] = DFlashRoundBf16(n1 * cs + n0 * sn);
}

// GQA-grouped vectorized Split-K causal sliding-window (2048) attention over [ctx_kv | block_kv].
// One 256-thread block owns 1 KV head (all 8 Q heads across 8 waves) and up to 4 block rows,
// staging 8 consecutive KV tokens into 4 KiB LDS so global KV traffic drops up to 32x.
// Grid: (kDFlashKvHeads=2, ceil(rows/4), splits), 256 threads, zero spills.
template <bool kSplitOut>
__global__ void __launch_bounds__(256) DFlashSlidingAttnGqaKernel(const float* __restrict__ Q,
                                                                  const uint16_t* __restrict__ K_ctx,
                                                                  const uint16_t* __restrict__ V_ctx,
                                                                  const float* __restrict__ K_blk,
                                                                  const float* __restrict__ V_blk,
                                                                  float* __restrict__ out,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_ml,
                                                                  DFlashStep step, int rows, int splits) {
  __shared__ uint2 ks[8][32];
  __shared__ uint2 vs[8][32];

  const int kvh = blockIdx.x;
  const int r0 = blockIdx.y * 4;
  const int s = blockIdx.z;
  const int t = threadIdx.x;
  const int w = t >> 5, lane = t & 31;
  const int qh = kvh * kDFlashGqaRatio + w;
  const int nr = min(4, rows - r0);

  float4 q4[4];
  float acc[4][4];
  float m[4], l[4];
  int start_p[4];
  const int end_ctx = step.Position();
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    const int r = r0 + u;
    if (u < nr) {
      q4[u] = *reinterpret_cast<const float4*>(Q + (size_t)r * kDFlashHidden + qh * kDFlashHeadDim + lane * 4);
      start_p[u] = max(step.Start(), end_ctx + r - kDFlashWindow + 1);
    } else {
      q4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      start_p[u] = end_ctx;
    }
    m[u] = -INFINITY;
    l[u] = 0.f;
    acc[u][0] = acc[u][1] = acc[u][2] = acc[u][3] = 0.f;
  }

  const int p_min = start_p[0];
  const int win_len = max(0, end_ctx - p_min);
  const int chunk = kSplitOut ? ((win_len + splits - 1) / splits) : win_len;
  const int p0 = kSplitOut ? (p_min + s * chunk) : p_min;
  const int p1 = kSplitOut ? min(end_ctx, p0 + chunk) : end_ctx;
  const int kv_lane_off = kvh * kDFlashHeadDim + lane * 4;

  auto step_kv_row = [&](int u, float k0, float k1, float k2, float k3, float v0, float v1, float v2, float v3) {
    float dot = fmaf(q4[u].x, k0, fmaf(q4[u].y, k1, fmaf(q4[u].z, k2, q4[u].w * k3)));
    const float sc = WaveSum(dot) * kDFlashAttnScaleLog2E;
    const float m_new = fmaxf(m[u], sc);
    const float alpha = exp2f(m[u] - m_new);
    const float beta = exp2f(sc - m_new);
    l[u] = fmaf(l[u], alpha, beta);
    acc[u][0] = fmaf(acc[u][0], alpha, beta * v0);
    acc[u][1] = fmaf(acc[u][1], alpha, beta * v1);
    acc[u][2] = fmaf(acc[u][2], alpha, beta * v2);
    acc[u][3] = fmaf(acc[u][3], alpha, beta * v3);
    m[u] = m_new;
  };

#pragma unroll 1
  for (int pb = p0; pb < p1; pb += 8) {
    const int p_load = pb + w;
    if (p_load < p1) {
      const int slot = p_load & (kDFlashWindow - 1);
      ks[w][lane] = *reinterpret_cast<const uint2*>(K_ctx + (size_t)slot * kDFlashKvWidth + kv_lane_off);
      vs[w][lane] = *reinterpret_cast<const uint2*>(V_ctx + (size_t)slot * kDFlashKvWidth + kv_lane_off);
    }
    __syncthreads();
    const int lim = min(8, p1 - pb);
    for (int k = 0; k < lim; ++k) {
      const uint2 ku = ks[k][lane];
      const uint2 vu = vs[k][lane];
      const float k0 = __uint_as_float(ku.x << 16);
      const float k1 = __uint_as_float(ku.x & 0xFFFF0000u);
      const float k2 = __uint_as_float(ku.y << 16);
      const float k3 = __uint_as_float(ku.y & 0xFFFF0000u);
      const float v0 = __uint_as_float(vu.x << 16);
      const float v1 = __uint_as_float(vu.x & 0xFFFF0000u);
      const float v2 = __uint_as_float(vu.y << 16);
      const float v3 = __uint_as_float(vu.y & 0xFFFF0000u);
      const int p_tok = pb + k;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u < nr && p_tok >= start_p[u]) step_kv_row(u, k0, k1, k2, k3, v0, v1, v2, v3);
      }
    }
    __syncthreads();
  }

  // Causal block attention (only on the final split so every block token is counted once).
  if (!kSplitOut || s == splits - 1) {
    const int max_j = r0 + nr - 1;
    for (int j = 0; j <= max_j; ++j) {
      const float4 k4 = *reinterpret_cast<const float4*>(K_blk + (size_t)j * kDFlashKvWidth + kv_lane_off);
      const float4 v4 = *reinterpret_cast<const float4*>(V_blk + (size_t)j * kDFlashKvWidth + kv_lane_off);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        if (u < nr && j <= r0 + u) step_kv_row(u, k4.x, k4.y, k4.z, k4.w, v4.x, v4.y, v4.z, v4.w);
      }
    }
  }

#pragma unroll
  for (int u = 0; u < 4; ++u) {
    if (u >= nr) break;
    const int r = r0 + u;
    if constexpr (kSplitOut) {
      const size_t idx = ((size_t)r * kDFlashQHeads + qh) * splits + s;
      *reinterpret_cast<float4*>(part_acc + idx * kDFlashHeadDim + lane * 4) =
          make_float4(acc[u][0], acc[u][1], acc[u][2], acc[u][3]);
      if (lane == 0) {
        part_ml[idx * 2 + 0] = m[u];
        part_ml[idx * 2 + 1] = l[u];
      }
    } else {
      const float inv_l = 1.f / l[u];
      *reinterpret_cast<float4*>(out + (size_t)r * kDFlashHidden + qh * kDFlashHeadDim + lane * 4) =
          make_float4(DFlashRoundBf16(acc[u][0] * inv_l), DFlashRoundBf16(acc[u][1] * inv_l),
                      DFlashRoundBf16(acc[u][2] * inv_l), DFlashRoundBf16(acc[u][3] * inv_l));
    }
  }
}

// Split-K online-softmax merge for DFlashSlidingAttnKernel. Grid: (kDFlashQHeads=16, kDFlashBlock=8), 32 threads.
__global__ void __launch_bounds__(32) DFlashSlidingAttnReduceKernel(const float* __restrict__ part_acc,
                                                                    const float* __restrict__ part_ml,
                                                                    float* __restrict__ out, int splits) {
  const int qh = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const size_t base_idx = ((size_t)r * kDFlashQHeads + qh) * splits;
  float m_all = -INFINITY;
  for (int s = 0; s < splits; ++s) m_all = fmaxf(m_all, part_ml[(base_idx + s) * 2 + 0]);
  float l_all = 0.f;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < splits; ++s) {
    const float ls = part_ml[(base_idx + s) * 2 + 1];
    if (ls != 0.f) {
      const float w = exp2f(part_ml[(base_idx + s) * 2 + 0] - m_all);
      l_all = fmaf(ls, w, l_all);
      const float4 pa = *reinterpret_cast<const float4*>(part_acc + (base_idx + s) * kDFlashHeadDim + lane * 4);
      acc[0] = fmaf(pa.x, w, acc[0]);
      acc[1] = fmaf(pa.y, w, acc[1]);
      acc[2] = fmaf(pa.z, w, acc[2]);
      acc[3] = fmaf(pa.w, w, acc[3]);
    }
  }
  const float inv_l = 1.f / l_all;
  *reinterpret_cast<float4*>(out + (size_t)r * kDFlashHidden + qh * kDFlashHeadDim + lane * 4) =
      make_float4(DFlashRoundBf16(acc[0] * inv_l), DFlashRoundBf16(acc[1] * inv_l),
                  DFlashRoundBf16(acc[2] * inv_l), DFlashRoundBf16(acc[3] * inv_l));
}

// Two-stage parallel exact top-16 per row across all 40 CUs:
// Stage 1: Grid (kDFlashTopKChunks=32, kDFlashProposals=7) = 224 blocks; each scans V/32 floats (L1/L2-resident).
__global__ void __launch_bounds__(256) DFlashTopK16ChunkKernel(const float* __restrict__ logits, int stride, int V,
                                                               int* __restrict__ tmp_ids, float* __restrict__ tmp_vals) {
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int winner;
  const int ch = blockIdx.x, r = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int chunk = (V + kDFlashTopKChunks - 1) / kDFlashTopKChunks;
  const int begin = ch * chunk;
  const int end = min(V, begin + chunk);
  const float* row = logits + (size_t)r * stride;
  const int out_base = (r * kDFlashTopKChunks + ch) * kDFlashSelTopK;
  // Each lane owns at most 31 logits. Only the winning lane needs to find a new
  // maximum. A local bit mask avoids rescanning 16 shared IDs for every logit.
  static_assert(kVocab <= 32 * 256 * kDFlashTopKChunks);
  uint32_t removed = 0;
  float local = -INFINITY;
  int index = -1;
  bool refresh = true;
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    if (refresh) {
      local = -INFINITY;
      index = -1;
      for (int j = begin + tid; j < end; j += 256) {
        if (removed & (1u << ((j - begin) / 256))) continue;
        const float v = row[j];
        if (v > local || (v == local && index < 0)) local = v, index = j;
      }
    }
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
    if (tid == 0) {
      float mb = wv[0];
      int mi = wi[0];
      for (int w = 1; w < 8; ++w)
        if (wi[w] >= 0 && (mi < 0 || wv[w] > mb || (wv[w] == mb && wi[w] < mi))) mb = wv[w], mi = wi[w];
      winner = mi;
      tmp_ids[out_base + k] = mi;
      tmp_vals[out_base + k] = mb;
    }
    __syncthreads();
    refresh = index >= 0 && index == winner;
    if (refresh) removed |= 1u << ((index - begin) / 256);
  }
}

// Stage 2: Grid (kDFlashProposals=7), 256 threads; merges 32 * 16 = 512 chunk candidates into final top-16.
__global__ void __launch_bounds__(256) DFlashTopK16MergeKernel(const int* __restrict__ tmp_ids,
                                                               const float* __restrict__ tmp_vals,
                                                               const int* __restrict__ block_ids,
                                                               int* __restrict__ cand_ids, float* __restrict__ cand_vals) {
  constexpr int M = kDFlashTopKChunks * kDFlashSelTopK;  // 512
  static_assert(M == 512);
  __shared__ float wv[8];
  __shared__ int wi[8];
  __shared__ int wp[8];
  __shared__ int winner;
  const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int base = r * M;
  const int i0 = tmp_ids[base + tid];
  const float v0 = tmp_vals[base + tid];
  const int i1 = tmp_ids[base + tid + 256];
  const float v1 = tmp_vals[base + tid + 256];
  bool skip0 = i0 < 0, skip1 = i1 < 0;
  for (int k = 0; k < kDFlashSelTopK; ++k) {
    float bv = -INFINITY;
    int bi = -1, bp = -1;
    if (!skip0) bv = v0, bi = i0, bp = tid;
    if (!skip1 && (bi < 0 || v1 > bv || (v1 == bv && i1 < bi))) bv = v1, bi = i1, bp = tid + 256;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const float ov = __shfl_xor(bv, s);
      const int oi = __shfl_xor(bi, s);
      const int op = __shfl_xor(bp, s);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi, bp = op;
    }
    if (lane == 0) wv[wave] = bv, wi[wave] = bi, wp[wave] = bp;
    __syncthreads();
    if (tid == 0) {
      float mb = wv[0];
      int mi = wi[0], mp = wp[0];
      for (int w = 1; w < 8; ++w)
        if (wi[w] >= 0 && (mi < 0 || wv[w] > mb || (wv[w] == mb && wi[w] < mi))) mb = wv[w], mi = wi[w], mp = wp[w];
      winner = mp;
      const int tok = (mi >= 0 && block_ids) ? (block_ids[mi >> 7] * 128 + (mi & 127)) : mi;
      cand_ids[r * kDFlashSelTopK + k] = tok;
      cand_vals[r * kDFlashSelTopK + k] = mb;
    }
    __syncthreads();
    skip0 |= winner == tid;
    skip1 |= winner == tid + 256;
  }
}

// Greedy left-to-right CandidateSelector walk across `proposals` (7..15) slots using rank-256 codebooks.
// Exports per-slot unary+bigram score margins alongside selected token IDs for adaptive verify depth.
// Grid (1 or 2), 256 threads (1 thread per rank dimension). Zero spills, <5 us!
__global__ void __launch_bounds__(256) DFlashSelectorWalkKernel(const int* __restrict__ cand_ids,
                                                                const float* __restrict__ cand_vals,
                                                                const float* __restrict__ hidden_proj,
                                                                const uint16_t* __restrict__ pred_cb,
                                                                const uint16_t* __restrict__ succ_cb,
                                                                DFlashStep step, DFlashExtras anchors, int proposals,
                                                                DFlashWalkOut* __restrict__ out) {
  __shared__ float wsum[8];
  __shared__ int prev_tok;
  __shared__ int stop;
  const int r = threadIdx.x, lane = r & 31, wave = r >> 5;
  const int width = anchors.Width();
  const int first = blockIdx.x * width;
  const int end = anchors.Count() == 1 ? proposals : first + width - 1;
  if (r == 0) {
    prev_tok = first ? anchors.At(blockIdx.x) : step.Anchor();
    stop = 0;
    if (end < proposals) {
      out->tokens[end] = -1;
      out->margins[end] = 0.f;
    }
    if (!first) {
      for (int f = proposals; f < kDFlashMaxProposals; ++f) {
        out->tokens[f] = -1;
        out->margins[f] = 0.f;
      }
    }
  }
  __syncthreads();
  for (int e = first; e < end; ++e) {
    const float pv = DFlashBf16ToFloat(pred_cb[(size_t)prev_tok * kDFlashSelRank + r]) *
                     hidden_proj[e * kDFlashSelRank + r];
    float best_score = -INFINITY;
    float second_score = -INFINITY;
    int best_tok = -1;
    bool saw_nan = false;
    for (int c = 0; c < kDFlashSelTopK; ++c) {
      const int cid = cand_ids[e * kDFlashSelTopK + c];
      if (cid < 0) continue;
      const float prod = pv * DFlashBf16ToFloat(succ_cb[(size_t)cid * kDFlashSelRank + r]);
      const float ws = WaveSum(prod);
      if (lane == 0) wsum[wave] = ws;
      __syncthreads();
      if (r == 0) {
        float dot = wsum[0] + wsum[1] + wsum[2] + wsum[3] + wsum[4] + wsum[5] + wsum[6] + wsum[7];
        const float sc = cand_vals[e * kDFlashSelTopK + c] + dot;
        if (sc != sc) saw_nan = true;
        if (sc > best_score) {
          second_score = best_score;
          best_score = sc;
          best_tok = cid;
        } else {
          if (sc > second_score) second_score = sc;
          if (best_tok < 0) best_tok = cid;
        }
      }
      __syncthreads();
    }
    if (r == 0) {
      out->tokens[e] = best_tok;
      if (best_tok < 0) {
        // No candidate (NaN row): write -1 for this and every later slot. The host cuts the list there.
        // prev_tok keeps a valid id, so no thread reads the codebooks at a negative row.
        out->margins[e] = 0.f;
        for (int f = e + 1; f < end; ++f) {
          out->tokens[f] = -1;
          out->margins[f] = 0.f;
        }
        stop = 1;
      } else {
        out->margins[e] = saw_nan ? 0.f : DFlashComputeMargin(best_score, second_score);
        prev_tok = best_tok;
      }
    }
    __syncthreads();
    if (stop) break;
  }
}

// ---- DFlash2 Drafter runtime class ------------------------------------------------------------

class DFlash2Drafter {
 public:
  explicit DFlash2Drafter(const std::string& dir, bool quantize = true, int slots = 1, bool q4_body = true)
      : use_quant_(quantize), use_q4_body_(quantize && q4_body), slots_(slots) {
    if (slots < 1 || slots > kMaxStreams) throw std::invalid_argument("invalid DFlash2 slot count");
    try {
      Load(dir);
    } catch (...) {
      FreeArenas();
      throw;
    }
  }
  ~DFlash2Drafter() { FreeArenas(); }
  DFlash2Drafter(const DFlash2Drafter&) = delete;
  DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

  void Reset(int slot, int prompt_end = 0) {
    windows_.at(slot) = {};
    prompt_end_.at(slot) = prompt_end;
  }
  int WindowEnd(int slot) const { return windows_.at(slot).end; }
  int WindowValid(int slot) const { return windows_.at(slot).valid; }
  bool ExtendWindow(int slot, int prompt_end, int live) {
    if (windows_.at(slot).CanExtend(live)) {
      prompt_end_.at(slot) = prompt_end;
      return true;
    }
    Reset(slot, prompt_end);
    return false;
  }
  int PromptSkip(int slot, int pos, int rows) const {
    return DFlashPromptSkip(pos, rows, prompt_end_.at(slot));
  }
  DFlashStep Step(int slot, int pos, int anchor, const int* device = nullptr) const {
    return {pos, anchor, pos - windows_.at(slot).Rows(pos), device};
  }
  static int Splits(const DFlashStep& step) {
    return step.pos - step.start >= kDFlashAttnSplitMinWin ? kDFlashAttnSplits : 1;
  }

  // Captures the post-HC mixed attention input x_[R, 2048] from layer[target_layer + 1].hca (%next_mixed).
  void CaptureMixed(int target_layer, const void* X, int R, bool x_fp16 = false, bool bulk = false) {
    const int slot = DFlashAuxSlot(target_layer);
    if (slot < 0 || R <= 0) return;
    if (bulk) EnsureAuxCapacity(R);
    else if (R > kPackedRows) throw std::logic_error("DFlash2 decode row overflow");
    float* aux = bulk ? aux_concat_ : decode_aux_;
    if (x_fp16) DFlashCaptureMixedKernel<true><<<dim3(kDFlashHidden / 256, R), 256>>>(X, aux, slot, R);
    else DFlashCaptureMixedKernel<false><<<dim3(kDFlashHidden / 256, R), 256>>>(X, aux, slot, R);
  }

  // Captures target layer `li` (if in {19, 23, 27, 31, 35}) from Qwen4's 4-stream H [R, ldh].
  void CaptureLayer(int li, const float* H, int ldh, int R, bool h_fp16 = false, bool bulk = false) {
    const int slot = DFlashAuxSlot(li);
    if (slot < 0 || R <= 0) return;
    // A decode pass can run between two bulk layers. Its taps must not overwrite the prompt.
    if (bulk) EnsureAuxCapacity(R);
    else if (R > kPackedRows) throw std::logic_error("DFlash2 decode row overflow");
    float* aux = bulk ? aux_concat_ : decode_aux_;
    if (h_fp16) DFlashCaptureAuxKernel<true><<<dim3(kDFlashHidden / 256, R), 256>>>(H, ldh, aux, slot, R);
    else DFlashCaptureAuxKernel<false><<<dim3(kDFlashHidden / 256, R), 256>>>(H, ldh, aux, slot, R);
  }

  // Commits `count` rows (from the start of the most recent CaptureLayer buffer) into the sliding draft KV cache
  // at positions `pos0 .. pos0 + count - 1`.
  void CommitContext(int slot, int pos0, int count, int row_offset = 0, bool bulk = false) {
    if (count <= 0) return;
    const auto& kv = cache_.at(slot);
    const float* aux = bulk ? aux_concat_ : decode_aux_;
    // Project only the tail that actually falls within the 2048-token sliding window.
    int skip = 0;
    if (count > kDFlashWindow) {
      skip = count - kDFlashWindow;
      pos0 += skip;
      row_offset += skip;
      count = kDFlashWindow;
    }
    for (int off = 0; off < count; off += kCtxChunk) {
      const int n = std::min(kCtxChunk, count - off);
      const float* src = aux + (size_t)(row_offset + off) * kDFlashAuxWidth;
      ProjectContext(src, n, [&](int l) {
        DFlashCtxKvWriteKernel<<<dim3(kDFlashKvHeads, n), 64>>>(
            ctx_k_, ctx_v_, layers_[l].k_norm, rope_inv_freq_, kv.k[l], kv.v[l], pos0 + off, n);
      });
    }
    windows_[slot].Commit(pos0, count);
  }

  void CommitPacked(std::span<const DFlashCommitSpan> spans) {
    ForDFlashCommitRuns(spans, [&](auto run, int rows) {
      const int first = run.front().first;
      ProjectContext(decode_aux_ + size_t(first) * kDFlashAuxWidth, rows, [&](int l) {
        for (const auto& s : run) {
          const auto& kv = cache_.at(s.slot);
          const int off = (s.first - first) * kDFlashKvWidth;
          DFlashCtxKvWriteKernel<<<dim3(kDFlashKvHeads, s.count), 64>>>(
              ctx_k_ + off, ctx_v_ + off, layers_[l].k_norm, rope_inv_freq_, kv.k[l], kv.v[l], s.pos, s.count);
        }
      });
      for (const auto& s : run) windows_[s.slot].Commit(s.pos, s.count);
    });
  }

  // Slice Q/K/V before attention to isolate the streams.
  // The reduction finishes on this stream before the next slice can reuse the partials.
  void AttentionRows(int l, int slot, DFlashStep step, int first, int rows, hipStream_t stream) {
    const auto& kv = cache_.at(slot);
    const int splits = Splits(step);
    const float* q = blk_q_ + first * kDFlashHidden;
    const float* k = blk_k_ + first * kDFlashKvWidth;
    const float* v = blk_v_ + first * kDFlashKvWidth;
    float* out = blk_attn_ + first * kDFlashHidden;
    const int r_groups = (rows + 3) / 4;
    if (splits > 1) {
      DFlashSlidingAttnGqaKernel<true><<<dim3(kDFlashKvHeads, r_groups, splits), 256, 0, stream>>>(
          q, kv.k[l], kv.v[l], k, v, out, attn_part_acc_, attn_part_ml_, step, rows, splits);
      DFlashSlidingAttnReduceKernel<<<dim3(kDFlashQHeads, rows), 32, 0, stream>>>(
          attn_part_acc_, attn_part_ml_, out, splits);
    } else {
      DFlashSlidingAttnGqaKernel<false><<<dim3(kDFlashKvHeads, r_groups, 1), 256, 0, stream>>>(
          q, kv.k[l], kv.v[l], k, v, out, nullptr, nullptr, step, rows, 1);
    }
  }

  // Packed requests share projections, never attention, convolution history or RoPE positions.
  void ForwardBlock(const uint16_t* emb_bf16, const __half* emb_f16, bool emb_is_bf16,
                    int slot, DFlashStep step, float* proposal_hidden_out, hipStream_t stream = nullptr,
                    std::span<const DFlashPartner> peers = {}, int block_size = kDFlashBlock) {
    const auto anchors = DFlashValues(peers, &DFlashStep::anchor);
    const auto positions = DFlashValues(peers, &DFlashStep::pos);
    const int B = peers.empty() ? std::clamp(block_size, kDFlashBlock, kDFlashMaxBlock) : kDFlashBlock;
    const int width = anchors.Width();
    const int proposals = B - 1;
    DFlashEmbedBlockKernel<<<dim3(kDFlashHidden / 256, B), 256, 0, stream>>>(
        emb_bf16, emb_f16, emb_is_bf16, step, anchors, B, blk_res_);
    DFlashRmsNormKernel<true><<<B, 256, 0, stream>>>(blk_res_, layers_[0].input_ln, blk_h_, B, kDFlashRmsEps);
    for (int l = 0; l < kDFlashLayers; ++l) {
      const LayerW& L = layers_[l];
      const LayerQ8& Q = q8_layers_[l];
      const LayerQ4& Q4 = q4_layers_[l];
      // Attention grouped conv prepare
      if (use_q4_body_) {
        LaunchDFlashQ4Linear<false>(Q4.attn_conv_proj, blk_h_, kDFlashHidden, blk_conv_p_, B, stream);
      } else if (use_quant_) {
        LaunchDFlashQ8Linear<false>(Q.attn_conv_proj, blk_h_, kDFlashHidden, blk_conv_p_, B, stream);
      } else {
        LaunchBf16Linear(L.attn_conv_proj, kDFlashConvProjOut, kDFlashHidden,
                         blk_h_, kDFlashHidden, blk_conv_p_, kDFlashConvProjOut, nullptr, B, false, false);
      }
      DFlashConvPrepareKernel<<<dim3(kDFlashHidden / 256, B), 256, 0, stream>>>(
          blk_conv_p_, blk_h_, L.attn_conv_base, blk_tmp_, blk_d1_, B, width);
      // Q, K, V projections (Hybrid Q4_64 Q + Q8_64 K/V when q4_body is enabled)
      if (use_q4_body_) {
        LaunchDFlashQ4Q8FusedQkv(Q4.q_proj, Q.k_proj, Q.v_proj, blk_tmp_, B, blk_q_, blk_k_, blk_v_, stream);
      } else if (use_quant_) {
        if (B == kDFlashBlock) {
          LaunchDFlashQ8FusedQkvR8(Q.q_proj, Q.k_proj, Q.v_proj, blk_tmp_, blk_q_, blk_k_, blk_v_, stream);
        } else {
          LaunchDFlashQ8Linear<false>(Q.q_proj, blk_tmp_, kDFlashHidden, blk_q_, B, stream);
          LaunchDFlashQ8FusedKvCtx(Q.k_proj, Q.v_proj, blk_tmp_, blk_k_, blk_v_, B, stream);
        }
      } else {
        LaunchBf16Linear(L.q_proj, kDFlashHidden, kDFlashHidden,
                         blk_tmp_, kDFlashHidden, blk_q_, kDFlashHidden, nullptr, B, false, false,
                         nullptr, B == kDFlashBlock && kDFlashSquareUseFp16R8);
        LaunchBf16FusedProj2(L.k_proj, kDFlashKvWidth, blk_k_,
                             L.v_proj, kDFlashKvWidth, blk_v_,
                             blk_tmp_, kDFlashHidden, B);
      }
      DFlashBlockQkNormRopeKernel<<<dim3(kDFlashQHeads + kDFlashKvHeads, B), 64, 0, stream>>>(
          blk_q_, blk_k_, L.q_norm, L.k_norm, rope_inv_freq_, step, positions);
      AttentionRows(l, slot, step, 0, peers.empty() ? B : width, stream);
      for (size_t i = 0; i < peers.size(); ++i)
        AttentionRows(l, peers[i].slot, peers[i].step, int(i + 1) * width, width, stream);
      if (use_q4_body_) {
        LaunchDFlashQ4Linear<false>(Q4.o_proj, blk_attn_, kDFlashHidden, blk_tmp_, B, stream);
      } else if (use_quant_) {
        LaunchDFlashQ8Linear<false>(Q.o_proj, blk_attn_, kDFlashHidden, blk_tmp_, B, stream);
      } else {
        LaunchBf16Linear(L.o_proj, kDFlashHidden, kDFlashHidden,
                         blk_attn_, kDFlashHidden, blk_tmp_, kDFlashHidden, nullptr, B, false, false,
                         nullptr, B == kDFlashBlock && kDFlashSquareUseFp16R8);
      }
      // Attention conv finish + residual add + post_attention_layernorm
      DFlashConvFinishAddNormKernel<<<B, 256, 0, stream>>>(
          blk_tmp_, blk_d1_, L.attn_conv_base + 2 * kDFlashHidden, blk_res_, L.post_attn_ln,
          blk_h_, blk_res_, kDFlashRmsEps, width);
      // MLP grouped conv prepare + fused Gate/Up SwiGLU + Down
      if (use_q4_body_) {
        LaunchDFlashQ4Linear<false>(Q4.mlp_conv_proj, blk_h_, kDFlashHidden, blk_conv_p_, B, stream);
      } else if (use_quant_) {
        LaunchDFlashQ8Linear<false>(Q.mlp_conv_proj, blk_h_, kDFlashHidden, blk_conv_p_, B, stream);
      } else {
        LaunchBf16Linear(L.mlp_conv_proj, kDFlashConvProjOut, kDFlashHidden,
                         blk_h_, kDFlashHidden, blk_conv_p_, kDFlashConvProjOut, nullptr, B, false, false);
      }
      DFlashConvPrepareKernel<<<dim3(kDFlashHidden / 256, B), 256, 0, stream>>>(
          blk_conv_p_, blk_h_, L.mlp_conv_base, blk_tmp_, blk_d1_, B, width);
      if (use_q4_body_) {
        LaunchDFlashQ4GateUpSwiglu(Q4.gate_proj, Q4.up_proj, blk_tmp_, B, blk_mlp_mid_, stream);
        LaunchDFlashQ4Linear<false>(Q4.down_proj, blk_mlp_mid_, kDFlashInter, blk_tmp_, B, stream);
      } else if (use_quant_) {
        if (B == kDFlashBlock) {
          LaunchDFlashQ8GateUpSwigluR8(Q.gate_proj, Q.up_proj, blk_tmp_, blk_mlp_mid_, stream);
        } else {
          for (int r0 = 0; r0 < B; r0 += 8) {
            LaunchDFlashQ8GateUpSwigluR8(Q.gate_proj, Q.up_proj, blk_tmp_ + (size_t)r0 * kDFlashHidden,
                                         blk_mlp_mid_ + (size_t)r0 * kDFlashInter, stream);
          }
        }
        LaunchDFlashQ8Linear<false>(Q.down_proj, blk_mlp_mid_, kDFlashInter, blk_tmp_, B, stream);
      } else {
        LaunchBf16GateUpSwiglu(L.gate_proj, L.up_proj, kDFlashInter,
                               blk_tmp_, kDFlashHidden, blk_mlp_mid_, kDFlashInter, B);
        LaunchBf16Linear(L.down_proj, kDFlashHidden, kDFlashInter,
                         blk_mlp_mid_, kDFlashInter, blk_tmp_, kDFlashHidden, nullptr, B, false, false);
      }
      // MLP conv finish + residual add + next layer input_layernorm (or final norm written directly to proposal_hidden_out)
      if (l + 1 < kDFlashLayers) {
        DFlashConvFinishAddNormKernel<false><<<B, 256, 0, stream>>>(
            blk_tmp_, blk_d1_, L.mlp_conv_base + 2 * kDFlashHidden, blk_res_, layers_[l + 1].input_ln,
            blk_h_, blk_res_, kDFlashRmsEps, width);
      } else {
        DFlashConvFinishAddNormKernel<true><<<proposals, 256, 0, stream>>>(
            blk_tmp_, blk_d1_, L.mlp_conv_base + 2 * kDFlashHidden, blk_res_, w_norm_,
            proposal_hidden_out, nullptr, kDFlashRmsEps, width);
      }
    }
  }

  // Runs CandidateSelector given target lm_head logits [proposals, stride] over V columns (optional block_ids).
  void LaunchSelector(const float* proposal_hidden, const float* logits,
                      int stride, int V, const int* block_ids, DFlashStep step, hipStream_t stream = nullptr,
                      std::span<const DFlashPartner> peers = {}, int proposals = kDFlashProposals) {
    const auto anchors = DFlashValues(peers, &DFlashStep::anchor);
    const int P = peers.empty() ? std::clamp(proposals, 1, kDFlashMaxProposals) : kDFlashProposals;
    DFlashTopK16ChunkKernel<<<dim3(kDFlashTopKChunks, P), 256, 0, stream>>>(
        logits, stride, V, topk_tmp_ids_, topk_tmp_vals_);
    DFlashTopK16MergeKernel<<<P, 256, 0, stream>>>(
        topk_tmp_ids_, topk_tmp_vals_, block_ids, cand_ids_, cand_vals_);
    if (use_quant_) {
      LaunchDFlashQ8Linear<false>(q8_sel_proj_, proposal_hidden, kDFlashHidden, sel_proj_, P, stream);
    } else {
      LaunchBf16Linear(w_sel_proj_, kDFlashSelRank, kDFlashHidden,
                       proposal_hidden, kDFlashHidden, sel_proj_, kDFlashSelRank, nullptr, P, false, false);
    }
    DFlashSelectorWalkKernel<<<anchors.Count(), 256, 0, stream>>>(
        cand_ids_, cand_vals_, sel_proj_, w_pred_cb_, w_succ_cb_, step, anchors, P, walk_out_dev_);
  }

  DFlashSelection ReadSelection(hipStream_t stream = nullptr, int proposals = kDFlashProposals) const {
    DFlashWalkOut host_out{};
    HIP_OK(hipMemcpyAsync(&host_out, walk_out_dev_, sizeof(host_out), hipMemcpyDeviceToHost, stream));
    HIP_OK(hipStreamSynchronize(stream));
    DFlashSelection out{};
    out.tokens.fill(-1);
    const int P = std::clamp(proposals, 1, kDFlashMaxProposals);
    for (int e = 0; e < P; ++e) {
      out.tokens[size_t(e)] = host_out.tokens[e];
      out.margins[size_t(e)] = host_out.margins[e];
    }
    return out;
  }

  size_t WeightBytes() const { return weight_bytes_; }

 private:
  template <class Write>
  void ProjectContext(const float* src, int n, Write write) {
    if (use_quant_) {
      LaunchDFlashQ8Linear<false>(q8_fc_, src, kDFlashAuxWidth, ctx_proj_, n);
    } else {
      LaunchBf16Linear(w_fc_, kDFlashHidden, kDFlashAuxWidth, src, kDFlashAuxWidth,
                       ctx_proj_, kDFlashHidden, nullptr, n, false, false);
    }
    DFlashRmsNormKernel<true><<<n, 256>>>(ctx_proj_, w_hidden_norm_, ctx_hidden_, n, kDFlashRmsEps);
    for (int l = 0; l < kDFlashLayers; ++l) {
      if (use_quant_) {
        LaunchDFlashQ8FusedKvCtx(q8_layers_[l].k_proj, q8_layers_[l].v_proj,
                                 ctx_hidden_, ctx_k_, ctx_v_, n);
      } else {
        LaunchBf16FusedProj2(layers_[l].k_proj, kDFlashKvWidth, ctx_k_,
                             layers_[l].v_proj, kDFlashKvWidth, ctx_v_,
                             ctx_hidden_, kDFlashHidden, n);
      }
      write(l);
    }
  }

  static constexpr int kCtxChunk = 256;

  struct LayerW {
    const uint16_t* input_ln = nullptr;
    const uint16_t* post_attn_ln = nullptr;
    const uint16_t* attn_conv_base = nullptr;
    const uint16_t* attn_conv_proj = nullptr;
    const uint16_t* mlp_conv_base = nullptr;
    const uint16_t* mlp_conv_proj = nullptr;
    const uint16_t* q_proj = nullptr;
    const uint16_t* k_proj = nullptr;
    const uint16_t* v_proj = nullptr;
    const uint16_t* o_proj = nullptr;
    const uint16_t* q_norm = nullptr;
    const uint16_t* k_norm = nullptr;
    const uint16_t* gate_proj = nullptr;
    const uint16_t* up_proj = nullptr;
    const uint16_t* down_proj = nullptr;
  };

  struct LayerQ8 {
    DFlashQ8Matrix attn_conv_proj{};
    DFlashQ8Matrix mlp_conv_proj{};
    DFlashQ8Matrix q_proj{};
    DFlashQ8Matrix k_proj{};
    DFlashQ8Matrix v_proj{};
    DFlashQ8Matrix o_proj{};
    DFlashQ8Matrix gate_proj{};
    DFlashQ8Matrix up_proj{};
    DFlashQ8Matrix down_proj{};
  };

  struct LayerQ4 {
    DFlashQ4Matrix attn_conv_proj{};
    DFlashQ4Matrix mlp_conv_proj{};
    DFlashQ4Matrix q_proj{};
    DFlashQ4Matrix o_proj{};
    DFlashQ4Matrix gate_proj{};
    DFlashQ4Matrix up_proj{};
    DFlashQ4Matrix down_proj{};
  };

  using TensorEntry = DFlashTensorEntry;

  void EnsureAuxCapacity(int R) {
    EnsureDFlashAuxCapacity(aux_concat_, aux_cap_, R,
                            [](float** out, size_t n) { HIP_OK(hipMalloc(out, n)); },
                            [](float* p) noexcept { HIP_OK_CLEANUP(hipFree(p)); });
  }

  void Load(const std::string& dir) {
    const std::string path = dir + "/model.safetensors";
    const DFlashMappedSafetensors mapped = OpenAndParseDFlash2Safetensors(path);
    const size_t data_bytes = mapped.data_bytes;
    const auto& entries = mapped.entries;
    const uint8_t* payload = mapped.Payload();
    if (!payload) {
      throw std::runtime_error("DFlash2: invalid safetensors mapping for " + path);
    }

    auto need = [&](const std::string& name, std::vector<int64_t> shape) -> const TensorEntry& {
      auto it = entries.find(name);
      if (it == entries.end()) {
        throw std::runtime_error("DFlash2: missing tensor " + name);
      }
      if (it->second.dtype != "BF16" || it->second.shape != shape) {
        throw std::runtime_error("DFlash2: unexpected dtype/shape for " + name);
      }
      size_t expected = 2;
      for (int64_t dim : shape) {
        if (dim <= 0 || expected > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
          throw std::runtime_error("DFlash2: invalid tensor shape for " + name);
        }
        expected *= static_cast<size_t>(dim);
      }
      if (it->second.begin > it->second.end || it->second.end > data_bytes ||
          static_cast<size_t>(it->second.end - it->second.begin) != expected) {
        throw std::runtime_error("DFlash2: out-of-bounds tensor offsets for " + name);
      }
      return it->second;
    };

    struct CopyItem { const TensorEntry* e; const uint16_t** dst; size_t off; };
    struct QuantItem { const TensorEntry* e; DFlashQ8Matrix* dst; int O; int I; size_t w_off; size_t s_off; };
    struct Quant4Item { const TensorEntry* e; DFlashQ4Matrix* dst; int O; int I; size_t w_off; size_t s_off; };
    std::vector<CopyItem> plan;
    std::vector<QuantItem> qplan;
    std::vector<Quant4Item> q4plan;
    size_t total_bytes = 0;
    size_t q8_total_bytes = 0;
    size_t q4_total_bytes = 0;
    size_t max_stage_bytes = 0;
    auto add_bf16 = [&](const std::string& name, std::vector<int64_t> shape, const uint16_t** dst) {
      const TensorEntry& e = need(name, std::move(shape));
      const size_t sz = (size_t)(e.end - e.begin);
      total_bytes = (total_bytes + 255) & ~size_t(255);
      plan.push_back({&e, dst, total_bytes});
      total_bytes += sz;
    };
    auto add_proj = [&](const std::string& name, int O, int I, const uint16_t** bf16_dst, DFlashQ8Matrix* q8_dst) {
      const TensorEntry& e = need(name, {O, I});
      const size_t sz = (size_t)(e.end - e.begin);
      if (use_quant_) {
        q8_total_bytes = (q8_total_bytes + 255) & ~size_t(255);
        const size_t w_off = q8_total_bytes;
        q8_total_bytes += DFlashQ8WordsBytes(O, I);
        q8_total_bytes = (q8_total_bytes + 255) & ~size_t(255);
        const size_t s_off = q8_total_bytes;
        q8_total_bytes += DFlashQ8ScalesBytes(O, I);
        qplan.push_back({&e, q8_dst, O, I, w_off, s_off});
        max_stage_bytes = std::max(max_stage_bytes, sz);
      } else {
        total_bytes = (total_bytes + 255) & ~size_t(255);
        plan.push_back({&e, bf16_dst, total_bytes});
        total_bytes += sz;
      }
    };
    auto add_body_proj = [&](const std::string& name, int O, int I, const uint16_t** bf16_dst,
                             DFlashQ8Matrix* q8_dst, DFlashQ4Matrix* q4_dst) {
      if (use_q4_body_) {
        const TensorEntry& e = need(name, {O, I});
        const size_t sz = (size_t)(e.end - e.begin);
        q4_total_bytes = (q4_total_bytes + 255) & ~size_t(255);
        const size_t w_off = q4_total_bytes;
        q4_total_bytes += DFlashQ4WordsBytes(O, I);
        q4_total_bytes = (q4_total_bytes + 255) & ~size_t(255);
        const size_t s_off = q4_total_bytes;
        q4_total_bytes += DFlashQ4ScalesBytes(O, I);
        q4plan.push_back({&e, q4_dst, O, I, w_off, s_off});
        max_stage_bytes = std::max(max_stage_bytes, sz);
      } else {
        add_proj(name, O, I, bf16_dst, q8_dst);
      }
    };

    add_proj("fc.weight", kDFlashHidden, kDFlashAuxWidth, &w_fc_, &q8_fc_);
    add_bf16("hidden_norm.weight", {kDFlashHidden}, &w_hidden_norm_);
    add_bf16("norm.weight", {kDFlashHidden}, &w_norm_);
    add_proj("candidate_selector.hidden_projection.weight", kDFlashSelRank, kDFlashHidden, &w_sel_proj_, &q8_sel_proj_);
    add_bf16("candidate_selector.predecessor_codebook", {kVocab, kDFlashSelRank}, &w_pred_cb_);
    add_bf16("candidate_selector.successor_codebook", {kVocab, kDFlashSelRank}, &w_succ_cb_);
    for (int l = 0; l < kDFlashLayers; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      LayerW& L = layers_[l];
      LayerQ8& Q = q8_layers_[l];
      LayerQ4& Q4 = q4_layers_[l];
      add_bf16(p + "input_layernorm.weight", {kDFlashHidden}, &L.input_ln);
      add_bf16(p + "post_attention_layernorm.weight", {kDFlashHidden}, &L.post_attn_ln);
      add_bf16(p + "attention_conv.base_kernel", {2, kDFlashTaps, kDFlashHidden}, &L.attn_conv_base);
      add_body_proj(p + "attention_conv.kernel_projection.weight", kDFlashConvProjOut, kDFlashHidden,
                    &L.attn_conv_proj, &Q.attn_conv_proj, &Q4.attn_conv_proj);
      add_bf16(p + "mlp_conv.base_kernel", {2, kDFlashTaps, kDFlashHidden}, &L.mlp_conv_base);
      add_body_proj(p + "mlp_conv.kernel_projection.weight", kDFlashConvProjOut, kDFlashHidden,
                    &L.mlp_conv_proj, &Q.mlp_conv_proj, &Q4.mlp_conv_proj);
      add_body_proj(p + "self_attn.q_proj.weight", kDFlashHidden, kDFlashHidden,
                    &L.q_proj, &Q.q_proj, &Q4.q_proj);
      add_proj(p + "self_attn.k_proj.weight", kDFlashKvWidth, kDFlashHidden, &L.k_proj, &Q.k_proj);
      add_proj(p + "self_attn.v_proj.weight", kDFlashKvWidth, kDFlashHidden, &L.v_proj, &Q.v_proj);
      add_body_proj(p + "self_attn.o_proj.weight", kDFlashHidden, kDFlashHidden,
                    &L.o_proj, &Q.o_proj, &Q4.o_proj);
      add_bf16(p + "self_attn.q_norm.weight", {kDFlashHeadDim}, &L.q_norm);
      add_bf16(p + "self_attn.k_norm.weight", {kDFlashHeadDim}, &L.k_norm);
      add_body_proj(p + "mlp.gate_proj.weight", kDFlashInter, kDFlashHidden,
                    &L.gate_proj, &Q.gate_proj, &Q4.gate_proj);
      add_body_proj(p + "mlp.up_proj.weight", kDFlashInter, kDFlashHidden,
                    &L.up_proj, &Q.up_proj, &Q4.up_proj);
      add_body_proj(p + "mlp.down_proj.weight", kDFlashHidden, kDFlashInter,
                    &L.down_proj, &Q.down_proj, &Q4.down_proj);
    }

    HIP_OK(hipMalloc(&weights_arena_, total_bytes));
    for (const auto& item : plan) {
      uint8_t* dst = static_cast<uint8_t*>(weights_arena_) + item.off;
      HIP_OK(hipMemcpy(dst, payload + item.e->begin, (size_t)(item.e->end - item.e->begin), hipMemcpyHostToDevice));
      *item.dst = reinterpret_cast<const uint16_t*>(dst);
    }
    if (use_quant_ && (!qplan.empty() || !q4plan.empty())) {
      if (q8_total_bytes > 0) HIP_OK(hipMalloc(&q8_arena_, q8_total_bytes));
      if (q4_total_bytes > 0) HIP_OK(hipMalloc(&q4_arena_, q4_total_bytes));
      q8_bytes_ = q8_total_bytes;
      q4_bytes_ = q4_total_bytes;
      struct StageGuard {
        uint16_t* ptr = nullptr;
        ~StageGuard() {
          if (ptr) {
            (void)hipDeviceSynchronize();
            HIP_OK_CLEANUP(hipFree(ptr));
          }
        }
      } stage;
      HIP_OK(hipMalloc(&stage.ptr, max_stage_bytes));
      for (const auto& qi : qplan) {
        HIP_OK(hipMemcpy(stage.ptr, payload + qi.e->begin, (size_t)(qi.e->end - qi.e->begin), hipMemcpyHostToDevice));
        auto* w_dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(q8_arena_) + qi.w_off);
        auto* s_dst = reinterpret_cast<__half*>(static_cast<uint8_t*>(q8_arena_) + qi.s_off);
        DFlashQuantizeBf16ToQ8Kernel<<<qi.O, 256>>>(stage.ptr, qi.O, qi.I, w_dst, s_dst);
        qi.dst->words = w_dst;
        qi.dst->scales = s_dst;
        qi.dst->O = qi.O;
        qi.dst->I = qi.I;
      }
      for (const auto& qi : q4plan) {
        HIP_OK(hipMemcpy(stage.ptr, payload + qi.e->begin, (size_t)(qi.e->end - qi.e->begin), hipMemcpyHostToDevice));
        auto* w_dst = reinterpret_cast<uint4*>(static_cast<uint8_t*>(q4_arena_) + qi.w_off);
        auto* s_dst = reinterpret_cast<__half*>(static_cast<uint8_t*>(q4_arena_) + qi.s_off);
        DFlashQuantizeBf16ToQ4Kernel<<<qi.O, 256>>>(stage.ptr, qi.O, qi.I, w_dst, s_dst);
        qi.dst->words = w_dst;
        qi.dst->scales = s_dst;
        qi.dst->O = qi.O;
        qi.dst->I = qi.I;
      }
      HIP_OK(hipGetLastError());
      HIP_OK(hipDeviceSynchronize());
      uint16_t* p = stage.ptr;
      stage.ptr = nullptr;
      HIP_OK(hipFree(p));
    }
    weight_bytes_ = total_bytes + q8_bytes_ + q4_bytes_;

    // Allocate 2048-slot BF16 KV cache (5 layers * 2 * 2048 * 256 * 2 bytes = 10.5 MB)
    const size_t kv_one = (size_t)kDFlashWindow * kDFlashKvWidth;
    HIP_OK(hipMalloc(&kv_arena_, slots_ * size_t(kDFlashLayers) * 2 * kv_one * sizeof(uint16_t)));
    for (int slot = 0; slot < slots_; ++slot) {
      for (int l = 0; l < kDFlashLayers; ++l) {
        const size_t offset = size_t(slot * kDFlashLayers + l) * 2 * kv_one;
        cache_[slot].k[l] = static_cast<uint16_t*>(kv_arena_) + offset;
        cache_[slot].v[l] = cache_[slot].k[l] + kv_one;
      }
    }

    // Allocate compact workspace (~6 MB total)
    size_t work_floats = 0;
    auto alloc_f = [&](size_t n) {
      size_t off = (work_floats + 63) & ~size_t(63);
      work_floats = off + n;
      return off;
    };
    const size_t o_ctx_proj = alloc_f((size_t)kCtxChunk * kDFlashHidden);
    const size_t o_ctx_hid = alloc_f((size_t)kCtxChunk * kDFlashHidden);
    const size_t o_ctx_k = alloc_f((size_t)kCtxChunk * kDFlashKvWidth);
    const size_t o_ctx_v = alloc_f((size_t)kCtxChunk * kDFlashKvWidth);
    const size_t o_blk_res = alloc_f((size_t)kDFlashMaxBlock * kDFlashHidden);
    const size_t o_blk_h = alloc_f((size_t)kDFlashMaxBlock * kDFlashHidden);
    const size_t o_blk_tmp = alloc_f((size_t)kDFlashMaxBlock * kDFlashHidden);
    const size_t o_blk_cp = alloc_f((size_t)kDFlashMaxBlock * kDFlashConvProjOut);
    const size_t o_blk_d1 = alloc_f((size_t)kDFlashMaxBlock * kDFlashTaps * kDFlashConvGroups);
    const size_t o_blk_q = alloc_f((size_t)kDFlashMaxBlock * kDFlashHidden);
    const size_t o_blk_k = alloc_f((size_t)kDFlashMaxBlock * kDFlashKvWidth);
    const size_t o_blk_v = alloc_f((size_t)kDFlashMaxBlock * kDFlashKvWidth);
    const size_t o_blk_attn = alloc_f((size_t)kDFlashMaxBlock * kDFlashHidden);
    const size_t o_blk_mid = alloc_f((size_t)kDFlashMaxBlock * kDFlashInter);
    const size_t o_sel_proj = alloc_f((size_t)kDFlashMaxProposals * kDFlashSelRank);
    const size_t o_cvals = alloc_f((size_t)kDFlashMaxProposals * kDFlashSelTopK);
    const size_t o_cids = alloc_f((size_t)kDFlashMaxProposals * kDFlashSelTopK);
    const size_t o_tvals = alloc_f((size_t)kDFlashMaxProposals * kDFlashTopKChunks * kDFlashSelTopK);
    const size_t o_tids = alloc_f((size_t)kDFlashMaxProposals * kDFlashTopKChunks * kDFlashSelTopK);
    const size_t o_out = alloc_f(32);
    const size_t o_decode_aux = alloc_f(size_t(kPackedRows) * kDFlashAuxWidth);
    const size_t o_rope = alloc_f(kDFlashRopePairs);
    const size_t o_attn_acc = alloc_f((size_t)kDFlashMaxBlock * kDFlashQHeads * kDFlashAttnSplits * kDFlashHeadDim);
    const size_t o_attn_ml = alloc_f((size_t)kDFlashMaxBlock * kDFlashQHeads * kDFlashAttnSplits * 2);
    HIP_OK(hipMalloc(&work_arena_, work_floats * sizeof(float)));
    float* wf = static_cast<float*>(work_arena_);
    ctx_proj_ = wf + o_ctx_proj;
    ctx_hidden_ = wf + o_ctx_hid;
    ctx_k_ = wf + o_ctx_k;
    ctx_v_ = wf + o_ctx_v;
    blk_res_ = wf + o_blk_res;
    blk_h_ = wf + o_blk_h;
    blk_tmp_ = wf + o_blk_tmp;
    blk_conv_p_ = wf + o_blk_cp;
    blk_d1_ = wf + o_blk_d1;
    blk_q_ = wf + o_blk_q;
    blk_k_ = wf + o_blk_k;
    blk_v_ = wf + o_blk_v;
    blk_attn_ = wf + o_blk_attn;
    blk_mlp_mid_ = wf + o_blk_mid;
    sel_proj_ = wf + o_sel_proj;
    cand_vals_ = wf + o_cvals;
    cand_ids_ = reinterpret_cast<int*>(wf + o_cids);
    topk_tmp_vals_ = wf + o_tvals;
    topk_tmp_ids_ = reinterpret_cast<int*>(wf + o_tids);
    walk_out_dev_ = reinterpret_cast<DFlashWalkOut*>(wf + o_out);
    rope_inv_freq_ = wf + o_rope;
    decode_aux_ = wf + o_decode_aux;
    attn_part_acc_ = wf + o_attn_acc;
    attn_part_ml_ = wf + o_attn_ml;
    float host_rope[kDFlashRopePairs];
    DFlashFillRopeInvFreqHost(host_rope);
    HIP_OK(hipMemcpy(rope_inv_freq_, host_rope, sizeof(host_rope), hipMemcpyHostToDevice));

    EnsureAuxCapacity(256);
    if (use_q4_body_) {
      std::fprintf(stderr,
                   "DFlash2 drafter loaded: %.1f MB weights (Q4 body %.1f MB + Q8 ctx/kv %.1f MB + BF16 tables %.1f MB, 5 layers, B=%d..%d, topK=%d, window=%d)\n",
                   double(weight_bytes_) / 1e6, double(q4_bytes_) / 1e6, double(q8_bytes_) / 1e6,
                   double(total_bytes) / 1e6, kDFlashBlock, kDFlashMaxBlock, kDFlashSelTopK, kDFlashWindow);
    } else if (use_quant_) {
      std::fprintf(stderr,
                   "DFlash2 drafter loaded: %.1f MB weights (Q8 body %.1f MB + BF16 tables %.1f MB, 5 layers, B=%d..%d, topK=%d, window=%d)\n",
                   double(weight_bytes_) / 1e6, double(q8_bytes_) / 1e6, double(total_bytes) / 1e6,
                   kDFlashBlock, kDFlashMaxBlock, kDFlashSelTopK, kDFlashWindow);
    } else {
      std::fprintf(stderr, "DFlash2 drafter loaded: %.1f MB weights (BF16, 5 layers, B=%d..%d, topK=%d, window=%d)\n",
                   double(weight_bytes_) / 1e6, kDFlashBlock, kDFlashMaxBlock, kDFlashSelTopK, kDFlashWindow);
    }
  }

  void FreeArenas() {
    void* ptrs[] = {weights_arena_, q8_arena_, q4_arena_, kv_arena_, work_arena_, static_cast<void*>(aux_concat_)};
    weights_arena_ = q8_arena_ = q4_arena_ = kv_arena_ = work_arena_ = nullptr;
    aux_concat_ = nullptr;
    aux_cap_ = 0;
    for (void* p : ptrs) if (p) HIP_OK_CLEANUP(hipFree(p));
  }

  bool use_quant_ = true;
  bool use_q4_body_ = true;
  void* weights_arena_ = nullptr;
  void* q8_arena_ = nullptr;
  void* q4_arena_ = nullptr;
  void* kv_arena_ = nullptr;
  void* work_arena_ = nullptr;
  size_t weight_bytes_ = 0;
  size_t q8_bytes_ = 0;
  size_t q4_bytes_ = 0;

  const uint16_t* w_fc_ = nullptr;
  const uint16_t* w_hidden_norm_ = nullptr;
  const uint16_t* w_norm_ = nullptr;
  const uint16_t* w_sel_proj_ = nullptr;
  const uint16_t* w_pred_cb_ = nullptr;
  const uint16_t* w_succ_cb_ = nullptr;
  DFlashQ8Matrix q8_fc_{};
  DFlashQ8Matrix q8_sel_proj_{};
  std::array<LayerW, kDFlashLayers> layers_{};
  std::array<LayerQ8, kDFlashLayers> q8_layers_{};
  std::array<LayerQ4, kDFlashLayers> q4_layers_{};
  struct Cache {
    std::array<uint16_t*, kDFlashLayers> k{}, v{};
  };
  int slots_ = 1;
  std::array<Cache, kMaxStreams> cache_{};
  std::array<DFlashWindow, kMaxStreams> windows_{};
  std::array<int, kMaxStreams> prompt_end_{};
  float* decode_aux_ = nullptr;
  float* aux_concat_ = nullptr;
  int aux_cap_ = 0;

  float *ctx_proj_ = nullptr, *ctx_hidden_ = nullptr, *ctx_k_ = nullptr, *ctx_v_ = nullptr;
  float *blk_res_ = nullptr, *blk_h_ = nullptr, *blk_tmp_ = nullptr, *blk_conv_p_ = nullptr, *blk_d1_ = nullptr;
  float *blk_q_ = nullptr, *blk_k_ = nullptr, *blk_v_ = nullptr, *blk_attn_ = nullptr, *blk_mlp_mid_ = nullptr;
  float *sel_proj_ = nullptr, *cand_vals_ = nullptr, *topk_tmp_vals_ = nullptr;
  int *cand_ids_ = nullptr, *topk_tmp_ids_ = nullptr;
  DFlashWalkOut* walk_out_dev_ = nullptr;
  float *rope_inv_freq_ = nullptr, *attn_part_acc_ = nullptr, *attn_part_ml_ = nullptr;
};

#endif  // __HIPCC__

}  // namespace crucible::qwen4
