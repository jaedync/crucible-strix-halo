#pragma once

#include <hip/hip_runtime.h>
#include "formats.h"
#include "tree_layout.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <algorithm>
#include <stdexcept>

namespace crucible::nemochonk::kernels {

// NemoChonk Nano. One sequence per call. All strides count FP32 elements.
// Use native BF16 bits for the filters and norm weights. Expand the small
// scalar parameter vectors to FP32 once at load time. Activations stay FP32.
inline constexpr int kGdpHeads = 24;
inline constexpr int kGdpChannels = 16896;
inline constexpr int kGdpOutput = 1536;
inline constexpr int kGdpInput = kGdpChannels + kGdpOutput;
inline constexpr int kGdpLogits = 96;
inline constexpr int kGdpMatrix = kGdpHeads * 64 * 128;
inline constexpr int kGdpWindowRows = 8;
inline constexpr size_t kGdpLiveFloats = kGdpMatrix + 3 * kGdpChannels;
inline constexpr size_t kGdpWindowFloats = kGdpWindowRows*kGdpMatrix + (kGdpWindowRows+2)*kGdpChannels;
inline constexpr int kWideWidth = 3072;

// Zero-copy indirection over the existing live (1 matrix + 3 history) and
// snapshot (8 matrices + 10 history) banks. Live slots never overlap the
// snapshot targets of the next verify pass, so cancellation keeps them intact.
struct GdpBankMap {
  int8_t live_mat = kGdpWindowRows;
  int8_t live_hist[3] = {kGdpWindowRows + 2, kGdpWindowRows + 3, kGdpWindowRows + 4};
  int8_t snap_hist[kGdpWindowRows + 2] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  uint8_t pad[2] = {};

  __host__ __device__ bool Canonical() const {
    return live_mat == kGdpWindowRows && live_hist[0] == kGdpWindowRows + 2 &&
           live_hist[1] == kGdpWindowRows + 3 && live_hist[2] == kGdpWindowRows + 4;
  }
  __host__ __device__ int PhysMat(int t) const { return t == live_mat ? kGdpWindowRows : t; }
  void Reset() {
    live_mat = kGdpWindowRows;
    live_hist[0] = kGdpWindowRows + 2;
    live_hist[1] = kGdpWindowRows + 3;
    live_hist[2] = kGdpWindowRows + 4;
    for (int i = 0; i < kGdpWindowRows + 2; ++i) snap_hist[i] = int8_t(i);
  }
  void Commit(int kept, int last = -1, TreeFork fork = {}) {
    const int depth = kept - 1;
    const int row = last < 0 ? depth : last;
    if (depth < 0 || depth >= kGdpWindowRows || row < 0 || row >= kGdpWindowRows) {
      throw std::out_of_range("GdpBankMap::Commit: invalid kept/last bounds");
    }
    live_mat = int8_t(PhysMat(row));
    int s0, s1, s2;
    fork.HistorySlots(row, s0, s1, s2);
    if (s0 < 0 || s0 >= kGdpWindowRows + 2 || s1 < 0 || s1 >= kGdpWindowRows + 2 ||
        s2 < 0 || s2 >= kGdpWindowRows + 2 || s0 == s1 || s0 == s2 || s1 == s2) {
      throw std::out_of_range("GdpBankMap::Commit: invalid history slot bounds");
    }
    const int8_t h0 = snap_hist[s0], h1 = snap_hist[s1], h2 = snap_hist[s2];
    live_hist[0] = h0;
    live_hist[1] = h1;
    live_hist[2] = h2;
    int k = 0;
    for (int i = 0; i < kGdpWindowRows + 5; ++i) {
      if (i != h0 && i != h1 && i != h2) snap_hist[k++] = int8_t(i);
    }
  }
};

struct GdpWeights {
  const uint16_t* conv;    // [16896,4], stacked Q, K, V filters, oldest tap first
  const uint16_t* o_norm;  // [24,64]
  const float* a_log;      // [24]
  const float* dt_bias;    // [24]
};

struct GdpRows {
  // Each projected row concatenates Q[24,128], K[24,3,128], V[24,3,64]
  // and gate[24,64]. The gate does not pass through the convolution.
  const float* qkv_gate;
  const float* decay_beta;  // [T,96]: decay[24], then beta[24,3], both raw logits
  float* output;            // [T,24,64] after the gated RMSNorm, before wo
  int qkv_stride = kGdpInput;
  int logit_stride = kGdpLogits;
  int output_stride = kGdpOutput;
  bool native = false;  // Nano rounds the recurrent readout before the SiLU gate.
  // Direct projection buffers avoid an extra stack and round trip. Here
  // qkv_gate and decay_beta point to just Q and decay, respectively.
  const float *key = nullptr, *value = nullptr, *gate = nullptr, *beta = nullptr;
};

struct GdpState {
  float* matrix;   // [24,64,128], value-major. Zero both buffers for a fresh sequence.
  float* history;  // [3,16896], raw QKV from the oldest to the latest token
};

// One descriptor per active sequence, not per token. The packed row
// interval shares a single ordered convolution and recurrent history.
struct GdpWindow {
  float *live, *saved;
  int first, count;
  GdpBankMap map{};
};

struct WideFactors { float values[4][3]; };

struct WideRead {
  const float* logits;   // [3]
  const uint16_t* norm;  // [3072], BF16 bits
  float* output;         // [T,3072], or BF16 panels with ApplyWide<true>
};

inline constexpr int kWideAblateMaxRank = 4;

struct WideAblate {
  const float* basis = nullptr;           // row-major [rank, 3072]
  float strength[kWideAblateMaxRank]{};   // per-column strength s[0..rank-1]
  int rank = 0;                           // 0 = inactive, 1..4 = active
  uint64_t stock_mask = 0;                // bit r == 1 => row r is stock (untouched)
};

struct WideWrite {
  const float* update;     // [T,3072]
  const float* extra;      // optional second [T,3072] update, added before writing
  const float* logits;     // [3]
  const float* retention;  // [3], raw retention logits
  WideAblate ablate{};
};

namespace gdp_detail {

constexpr int kKey = 128, kValue = 64, kSteps = 3;
constexpr int kQ = kGdpHeads * kKey, kQK = (1 + kSteps) * kQ;
constexpr float kEps = 1e-5f;
static_assert(kQK + kSteps * kGdpOutput == kGdpChannels);

// gfx1151: stream cold filter and norm reads with slc dlc (aux=6). Keep the
// mutable state on the regular cache path. No weight expansion in global memory.
__device__ __forceinline__ auto buffer(const void* p, unsigned bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), short(0), bytes, 0x31004000);
}

__device__ __forceinline__ float scalar(const float* p, int count, int index) {
  return __uint_as_float(__builtin_amdgcn_raw_buffer_load_b32(buffer(p, count * 4), index * 4, 0, 6));
}

__device__ __forceinline__ float gdp_lo(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float gdp_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ uint32_t norm_pair(const uint16_t* p, int count, int i) {
  return __builtin_amdgcn_raw_buffer_load_b32(buffer(p, count * 2), i * 2, 0, 6);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

// A fixed XOR tree for a full wave32. Use DPP inside each 16-lane row and
// exchange rows once. This leaves the LDS path free for the shared vectors.
template <int Mask>
__device__ __forceinline__ float row_peer(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 | Mask, 15, 15, true));
}

__device__ __forceinline__ float wave_sum(float x) {
  x += row_peer<1>(x);
  x += row_peer<2>(x);
  x += row_peer<4>(x);
  x += row_peer<8>(x);
  int bits = __float_as_int(x);
  return x + __int_as_float(__builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false));
}

// Each lane owns four entries of a 128-wide row, at offsets lane + 32*i.
__device__ __forceinline__ float gdp_dot(const float* x, const float* y) {
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum = fmaf(x[i], y[i], sum);
  return wave_sum(sum);
}

__device__ __forceinline__ float bf(float x) { return format::Expand(format::Bfloat(x)); }

struct Filter {
  float oldest, middle, latest;
  uint32_t w01, w23;

  __device__ __forceinline__ void load(GdpWeights w, const float* history, int c) {
    load_rows(w, history, history + kGdpChannels, history + 2 * kGdpChannels, c);
  }
  __device__ __forceinline__ void load_rows(GdpWeights w, const float* h0, const float* h1, const float* h2, int c) {
    auto weights = __builtin_amdgcn_raw_buffer_load_b64(buffer(w.conv, kGdpChannels * 8), c * 8, 0, 6);
    w01 = weights[0];
    w23 = weights[1];
    oldest = h0[c];
    middle = h1[c];
    latest = h2[c];
  }
  __device__ __forceinline__ float next(float raw) {
    float x = oldest * gdp_lo(w01);
    x = fmaf(middle, gdp_hi(w01), x);
    x = fmaf(latest, gdp_lo(w23), x);
    x = fmaf(raw, gdp_hi(w23), x);
    oldest = middle;
    middle = latest;
    latest = raw;
    return silu(x);
  }
  __device__ __forceinline__ void save(float* history, int c) const {
    save_rows(history, history + kGdpChannels, history + 2 * kGdpChannels, c);
  }
  __device__ __forceinline__ void save_rows(float* h0, float* h1, float* h2, int c) const {
    h0[c] = oldest;
    h1[c] = middle;
    h2[c] = latest;
  }
};

struct Head {
  float qk[1 + kSteps][kKey];
  float v[kSteps * kValue];
  float beta[kSteps], alpha;
  float readout[kValue];
};

__device__ __forceinline__ float* bank_mat(float* live, float* saved, int layer, int idx) {
  return idx == kGdpWindowRows ? live + size_t(layer) * kGdpLiveFloats
                               : saved + size_t(layer) * kGdpWindowFloats + size_t(idx) * kGdpMatrix;
}
__device__ __forceinline__ float* bank_hist(float* live, float* saved, int layer, int idx) {
  return idx >= kGdpWindowRows + 2
             ? live + size_t(layer) * kGdpLiveFloats + kGdpMatrix + size_t(idx - (kGdpWindowRows + 2)) * kGdpChannels
             : saved + size_t(layer) * kGdpWindowFloats + size_t(kGdpWindowRows) * kGdpMatrix +
                   size_t(idx) * kGdpChannels;
}

// A block owns the entire head for a chunk. The matrix stays in VGPRs.
// Four waves prepare Q and K. The next 48 lanes prepare V. Wave 6 gates
// and normalizes the result. Wave 7 prepares the scalar recurrence factors.
// All waves participate in every update and readout.
template <int Threads, bool Snapshots, bool Batched=false, bool Tree=false, bool Mapped=false>
__device__ __forceinline__ void scan_body(int rows, GdpWeights weights, GdpRows io,
                                                GdpState initial, GdpState dest,
                                                const GdpWindow* windows=nullptr, int layer=0, TreeFork fork={},
                                                GdpBankMap map={}) {
  static_assert(!Tree || (Snapshots && !Batched && kGdpWindowRows>=TreeRows(kTreeDepth)));
  float *live_base = nullptr, *saved_base = nullptr;
  if constexpr (Batched) {
    const auto w = windows[blockIdx.y];
    const int f=w.first;
    rows=w.count;
    io.qkv_gate += f*io.qkv_stride;
    io.decay_beta += f*io.logit_stride;
    io.output += f*io.output_stride;
    if (io.key) {
      io.key += f*kQ*kSteps;
      io.value += f*kGdpOutput*kSteps;
      io.gate += f*kGdpOutput;
      io.beta += f*kGdpHeads*kSteps;
    }
    if constexpr (Mapped) {
      live_base = w.live;
      saved_base = w.saved;
      map = w.map;
    } else {
      auto* live=w.live+layer*(kGdpMatrix+3*kGdpChannels);
      initial={live,live+kGdpMatrix};
      if constexpr (Snapshots) {
        auto* saved=w.saved+layer*kGdpWindowFloats;
        // A sibling without a draft can publish its one row in place.
        dest=rows==1 ? initial : GdpState{saved,saved+kGdpWindowRows*kGdpMatrix};
      } else dest=initial;
    }
  } else if constexpr (Mapped) {
    live_base = initial.matrix;
    saved_base = dest.matrix;
  }
  const bool in_place = !Snapshots || (Batched && rows == 1);
  static_assert(Threads == 256 || Threads == 512);
  constexpr int values = kValue / (Threads / 32);
  __shared__ Head head;
  const int h = blockIdx.x, tid = threadIdx.x, wave = tid / 32, lane = tid % 32;
  const int v0 = wave * values;
  const int base = (h * kValue + v0) * kKey + lane;
  const float* init_mat = Mapped ? bank_mat(live_base, saved_base, layer, map.live_mat) : initial.matrix;
  float state[values][4];
#pragma unroll
  for (int v = 0; v < values; ++v)
#pragma unroll
    for (int i = 0; i < 4; ++i) state[v][i] = init_mat[base + v * kKey + i * 32];

  // The head owns 704 channels. Each of the first 176 threads filters four.
  const int first = wave == 0 ? h * kKey + lane
                    : wave < 4 ? kQ + (h * kSteps + wave - 1) * kKey + lane
                               : kQK + h * kSteps * kValue + tid - 128;
  const int stride = wave < 4 ? 32 : 48;
  Filter filters[4];
  if (tid < 176) {
    if constexpr (Mapped) {
      const float* h0 = bank_hist(live_base, saved_base, layer, map.live_hist[0]);
      const float* h1 = bank_hist(live_base, saved_base, layer, map.live_hist[1]);
      const float* h2 = bank_hist(live_base, saved_base, layer, map.live_hist[2]);
#pragma unroll
      for (int i = 0; i < 4; ++i) filters[i].load_rows(weights, h0, h1, h2, first + i * stride);
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) filters[i].load(weights, initial.history, first + i * stride);
    }
  }
  const int pair = h * kValue + lane * 2;
  uint32_t norm = 0;
  if (wave == 6) norm = norm_pair(weights.o_norm, kGdpOutput, pair);
  float rate = 0, bias = 0;
  if (tid == 224) {
    rate = -expf(scalar(weights.a_log, kGdpHeads, h));
    bias = scalar(weights.dt_bias, kGdpHeads, h);
  }

  const bool separate = io.key != nullptr;
  for (int t = 0; t < rows; ++t) {
    // A sibling resumes *both* the matrix and the time convolution. Each
    // lane reloads its own snapshot writes. The update below is unchanged.
    if constexpr (Tree) {
      const int parent = fork.Parent(t);
      if (t > 0 && parent != t - 1) {
        const float* src = (Mapped ? bank_mat(live_base, saved_base, layer, map.PhysMat(parent))
                                   : dest.matrix + parent * kGdpMatrix) + base;
#pragma unroll
        for (int v=0;v<values;++v)
#pragma unroll
          for (int i=0;i<4;++i) state[v][i]=src[v*kKey+i*32];
        if (tid<176) {
          int s0, s1, s2;
          fork.HistorySlots(parent, s0, s1, s2);
          if constexpr (Mapped) {
            const float* h0 = bank_hist(live_base, saved_base, layer, map.snap_hist[s0]);
            const float* h1 = bank_hist(live_base, saved_base, layer, map.snap_hist[s1]);
            const float* h2 = bank_hist(live_base, saved_base, layer, map.snap_hist[s2]);
#pragma unroll
            for (int i=0;i<4;++i) filters[i].load_rows(weights, h0, h1, h2, first+i*stride);
          } else {
            const float* h0 = dest.history + s0 * kGdpChannels;
            const float* h1 = dest.history + s1 * kGdpChannels;
            const float* h2 = dest.history + s2 * kGdpChannels;
#pragma unroll
            for (int i=0;i<4;++i) filters[i].load_rows(weights, h0, h1, h2, first+i*stride);
          }
        }
      }
    }
    const float* x = io.qkv_gate + size_t(t) * io.qkv_stride;
    const float* logits = io.decay_beta + size_t(t) * io.logit_stride;
    if (tid == 224) {
      float a = (separate ? bf(logits[h]) : logits[h]) + bias;
      float dt = a > 20.f ? a : log1pf(expf(a));
      head.alpha = expf(rate * dt);
    }
    if (tid >= 225 && tid < 228) {
      int j = h*kSteps+tid-225;
      head.beta[tid-225] = sigmoid(separate ? bf(io.beta[t*kGdpHeads*kSteps+j]) : logits[kGdpHeads+j]);
    }
    float gate0 = 0, gate1 = 0;
    if (wave == 6) {
      gate0 = silu(separate ? bf(io.gate[t*kGdpOutput+pair]) : x[kGdpChannels+pair]);
      gate1 = silu(separate ? bf(io.gate[t*kGdpOutput+pair+1]) : x[kGdpChannels+pair+1]);
    }
    if (tid < 176) {
      float a[4];
      float *sh0 = nullptr, *sh1 = nullptr, *sh2 = nullptr;
      if constexpr (Mapped && Snapshots) {
        if (in_place) {
          sh0 = bank_hist(live_base, saved_base, layer, map.live_hist[0]);
          sh1 = bank_hist(live_base, saved_base, layer, map.live_hist[1]);
          sh2 = bank_hist(live_base, saved_base, layer, map.live_hist[2]);
        } else if (t == 0) {
          sh0 = bank_hist(live_base, saved_base, layer, map.snap_hist[0]);
          sh1 = bank_hist(live_base, saved_base, layer, map.snap_hist[1]);
          sh2 = bank_hist(live_base, saved_base, layer, map.snap_hist[2]);
        } else {
          sh2 = bank_hist(live_base, saved_base, layer, map.snap_hist[t + 2]);
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int c = first + i * stride;
        float raw;
        if (!separate) raw = x[c];
        else if (wave==0) raw = bf(x[c]);
        else if (wave<4) raw = bf(io.key[t*kQ*kSteps+c-kQ]);
        else raw = bf(io.value[t*kGdpOutput*kSteps+c-kQK]);
        a[i] = filters[i].next(raw);
        if constexpr (Snapshots) {
          // Store each new input once, in physical row order. A leaf
          // shares the other two history rows with its parent.
          if constexpr (Mapped) {
            if (in_place || t == 0) filters[i].save_rows(sh0, sh1, sh2, c);
            else sh2[c] = filters[i].latest;
          } else {
            if (t == 0) filters[i].save(dest.history, c);
            else dest.history[(t + 2) * kGdpChannels + c] = filters[i].latest;
          }
        }
      }
      if (wave < 4) {
        float inv = 1.f / sqrtf(gdp_dot(a, a) + 1e-6f);
        if (wave == 0) inv *= 0.08838834764831844f;  // query scale 1/sqrt(128)
#pragma unroll
        for (int i = 0; i < 4; ++i) head.qk[wave][lane + i * 32] = a[i] * inv;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) head.v[tid - 128 + i * 48] = a[i];
      }
    }
    __syncthreads();

    // GDP applies decay once, then three ordered rank-one corrections.
#pragma unroll
    for (int v = 0; v < values; ++v)
#pragma unroll
      for (int i = 0; i < 4; ++i) state[v][i] *= head.alpha;
#pragma unroll
    for (int j = 0; j < kSteps; ++j) {
      float key[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) key[i] = head.qk[j + 1][lane + i * 32];
#pragma unroll
      for (int v = 0; v < values; ++v) {
        float delta = (head.v[j * kValue + v0 + v] - gdp_dot(state[v], key)) * head.beta[j];
#pragma unroll
        for (int i = 0; i < 4; ++i) state[v][i] = fmaf(delta, key[i], state[v][i]);
      }
    }
    float query[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) query[i] = head.qk[0][lane + i * 32];
#pragma unroll
    for (int v = 0; v < values; ++v) {
      float y = gdp_dot(state[v], query);
      if (lane == 0) head.readout[v0 + v] = io.native ? format::Expand(format::Bfloat(y)) : y;
    }
    if (Snapshots || t + 1 == rows) {
      float* dst = (Mapped ? bank_mat(live_base, saved_base, layer, in_place ? map.live_mat : map.PhysMat(t))
                           : dest.matrix + (Snapshots ? t * kGdpMatrix : 0)) + base;
#pragma unroll
      for (int v = 0; v < values; ++v)
#pragma unroll
        for (int i = 0; i < 4; ++i) dst[v * kKey + i * 32] = state[v][i];
    }
    __syncthreads();
    // The first barrier of the next token protects readout until wave 6 finishes.
    if (wave == 6) {
      float y0 = head.readout[lane * 2] * gate0;
      float y1 = head.readout[lane * 2 + 1] * gate1;
      float inv = 1.f / sqrtf(wave_sum(y0 * y0 + y1 * y1) / kValue + kEps);
      float* y = io.output + size_t(t) * io.output_stride + pair;
      float a = y0 * inv * gdp_lo(norm), b = y1 * inv * gdp_hi(norm);
      // Native wo consumes BF16 for both split and fused input projections.
      y[0] = (io.native || separate) ? bf(a) : a;
      y[1] = (io.native || separate) ? bf(b) : b;
    }
  }
  if constexpr (!Snapshots) {
    if (tid < 176) {
      if constexpr (Mapped) {
        float* h0 = bank_hist(live_base, saved_base, layer, map.live_hist[0]);
        float* h1 = bank_hist(live_base, saved_base, layer, map.live_hist[1]);
        float* h2 = bank_hist(live_base, saved_base, layer, map.live_hist[2]);
#pragma unroll
        for (int i = 0; i < 4; ++i) filters[i].save_rows(h0, h1, h2, first + i * stride);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) filters[i].save(dest.history, first + i * stride);
      }
    }
  }
}

template <int Threads, bool Snapshots, bool Batched=false, bool Tree=false, bool Mapped=false>
__global__ void __launch_bounds__(Threads) scan(int rows, GdpWeights weights, GdpRows io,
                                                GdpState initial, GdpState dest,
                                                const GdpWindow* windows=nullptr, int layer=0, TreeFork fork={},
                                                GdpBankMap map={}) {
  scan_body<Threads,Snapshots,Batched,Tree,Mapped>(rows,weights,io,initial,dest,windows,layer,fork,map);
}

// Each thread handles adjacent pairs for coalesced BF16 norm reads. A write
// updates all streams before either read. Each read uses its own RMS divisor.
template <bool Native>
__device__ __forceinline__ float stream_value(float x) {
  if constexpr (Native) return format::Expand(format::Bfloat(x));
  return x;
}

// The plugin's BF16 boundary makes the RMS reduction order observable.
// Match the 256-thread normalization tree even when two reads share a write.
template<bool Native>
__device__ __forceinline__ float residual_sum(float x) {
  if constexpr (!Native) return wave_sum(x);
#pragma unroll
  for (int d=16;d;d/=2) x+=__shfl_down(x,d,32);
  return x;
}

template <int Threads, bool Native = false, bool Prepared=false, bool Two=false, bool Extra=false, class Storage>
__global__ void __launch_bounds__(Threads) residual(Storage* streams, WideRead a, WideRead b, WideWrite w,
                                                   WideFactors factors={}) {
  constexpr int pairs = kWideWidth / (2 * Threads), waves = Threads / 32;
  static_assert(kWideWidth % (2 * Threads) == 0);
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const size_t row = size_t(blockIdx.x) * kWideWidth;
  const bool writing = Prepared || w.update != nullptr, two = Prepared ? Two : b.output != nullptr;
  __shared__ float partial[2][waves];
  __shared__ WideFactors shared;
  if constexpr (!Prepared) {
    if (tid < 3) {
      shared.values[0][tid] = stream_value<Native>(sigmoid(scalar(a.logits, 3, tid)));
      if (two) shared.values[1][tid] = stream_value<Native>(sigmoid(scalar(b.logits, 3, tid)));
      if (writing) {
        shared.values[2][tid] = 2.f * sigmoid(scalar(w.logits, 3, tid));
        shared.values[3][tid] = fmaf(-0.1f, sigmoid(-scalar(w.retention, 3, tid)), 1.f);
      }
    }
    __syncthreads();
  }
  const auto& coefficients=Prepared ? factors.values : shared.values;
  float first[pairs * 2], second[pairs * 2];
  float sa = 0, sb = 0;
#pragma unroll
  for (int i = 0; i < pairs * 2; ++i) {
    int col = Native ? tid + i*Threads : (tid + i / 2 * Threads) * 2 + i % 2;
    float update = 0;
    if (writing) {
      update = w.update[row + col];
      if (Prepared ? Extra : w.extra!=nullptr) update += w.extra[row + col];
    }
    float u = 0, v = 0;
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      Storage* stream = streams + row * 3 + s * kWideWidth + col;
      // Native streams start at BF16 embeddings. Every write below
      // restores that precision before the following mixer reads it.
      float x;
      if constexpr (std::is_same_v<Storage,uint16_t>) x=format::Expand(*stream);
      else x=*stream;
      if (writing) {
        x = stream_value<Native>(fmaf(update, coefficients[2][s], x * coefficients[3][s]));
        if constexpr (std::is_same_v<Storage,uint16_t>) *stream=format::Bfloat(x);
        else *stream=x;
      }
      u = fmaf(x, coefficients[0][s], u);
      if (two) v = fmaf(x, coefficients[1][s], v);
    }
    u = stream_value<Native>(u);
    v = stream_value<Native>(v);
    first[i] = u;
    second[i] = v;
    sa = fmaf(u, u, sa);
    if (two) sb = fmaf(v, v, sb);
  }
  sa = residual_sum<Native>(sa);
  if (two) sb = residual_sum<Native>(sb);
  if (lane == 0) {
    partial[0][wave] = sa;
    if (two) partial[1][wave] = sb;
  }
  __syncthreads();
  if constexpr (Native) {
    sa = sb = 0;
#pragma unroll
    for (int w=0;w<waves;++w) {
      sa += partial[0][w];
      if (two) sb += partial[1][w];
    }
    float ra = 1.f / sqrtf(sa / kWideWidth + kEps);
    float rb = two ? 1.f / sqrtf(sb / kWideWidth + kEps) : 0.f;
#pragma unroll
    for (int i=0;i<pairs*2;++i) {
      int col = tid + i*Threads;
      a.output[row+col] = bf(first[i]*ra*format::Expand(a.norm[col]));
      if (two) b.output[row+col] = bf(second[i]*rb*format::Expand(b.norm[col]));
    }
    return;
  }
  float ra = 1.f / sqrtf(wave_sum(lane < waves ? partial[0][lane] : 0.f) / kWideWidth + kEps);
  float rb = 0;
  if (two) rb = 1.f / sqrtf(wave_sum(lane < waves ? partial[1][lane] : 0.f) / kWideWidth + kEps);
#pragma unroll
  for (int i = 0; i < pairs; ++i) {
    int col = (tid + i * Threads) * 2;
    uint32_t wa = norm_pair(a.norm, kWideWidth, col);
    a.output[row + col] = stream_value<Native>(first[2 * i] * ra * gdp_lo(wa));
    a.output[row + col + 1] = stream_value<Native>(first[2 * i + 1] * ra * gdp_hi(wa));
    if (two) {
      uint32_t wb = norm_pair(b.norm, kWideWidth, col);
      b.output[row + col] = stream_value<Native>(second[2 * i] * rb * gdp_lo(wb));
      b.output[row + col + 1] = stream_value<Native>(second[2 * i + 1] * rb * gdp_hi(wb));
    }
  }
}

// Round the FP32 bits in place. Keep the NaN sign and payload and set
// the quiet bit. One select avoids a divergent branch on every value.
__device__ __forceinline__ float RoundBf(float x) {
  unsigned bits=__float_as_uint(x);
  unsigned rounded=bits+0x7fff+((bits>>16)&1);
  return __uint_as_float(((bits&0x7fffffff)>0x7f800000 ? bits|0x400000 : rounded)&0xffff0000);
}

// A decode row has only eight waves. Issue the independent reads before
// any in-place writes so the GPU can overlap their memory latency. Keep
// the same 12 FMAs per thread and the same RMS tree as residual().
template<bool Two, bool Extra, bool Panel, int Group=0, bool Ablate=false, class Storage, class Store>
__device__ __forceinline__ void WideBody(Storage* __restrict__ streams, WideRead a, WideRead b,
                                         WideWrite w, WideFactors factors, Store store) {
  constexpr int Threads=256, reads=Two ? 2 : 1, count=kWideWidth/Threads;
  constexpr int rows=Panel ? 2 : Group ? Group : 1;
  const int tid=threadIdx.x, rank=rows>1 ? threadIdx.y : 0;
  const size_t row_idx=(Group ? 0 : size_t(blockIdx.x)*rows)+rank;
  const size_t row=row_idx*kWideWidth;
  float mixed[reads][count], norm[reads][count], input[3][count], update[count];
  __shared__ float partial[rows][reads][Threads/32];
  __shared__ uint16_t tile[rows][reads][Panel ? kWideWidth : 1];
  if constexpr (Ablate) {
    // Load update first and project in place before loading streams/norm so
    // peak VGPR live range stays unchanged (zero extra register spills).
#pragma unroll
    for (int i=0;i<count;++i) {
      const int col=tid+i*Threads;
      update[i]=w.update[row+col];
      if constexpr (Extra) update[i]+=w.extra[row+col];
    }
    const bool is_stock = row_idx < 64 && ((w.ablate.stock_mask >> row_idx) & 1ull);
    // Single-load sequential orthonormal projection: each basis vector B_k is read once
    // into bv[12] registers before streams/norm are live (0 spills, 0 extra LDS, <0.06 ms/pass).
#pragma unroll
    for (int k=0;k<kWideAblateMaxRank;++k) {
      if (k < w.ablate.rank) {
        const float sk = w.ablate.strength[k];
        if (sk != 0.f) {
          const float* bk = w.ablate.basis + size_t(k) * kWideWidth;
          float bv[count];
          float dot = 0.f;
          if (!is_stock) {
#pragma unroll
            for (int i=0;i<count;++i) {
              bv[i] = bk[tid + i*Threads];
              dot = fmaf(update[i], bv[i], dot);
            }
          }
          dot = residual_sum<true>(dot);
          if (!(tid % 32)) partial[rank][0][tid / 32] = dot;
          __syncthreads();
          if (!is_stock) {
            float total = 0.f;
#pragma unroll
            for (int wave=0;wave<Threads/32;++wave) total += partial[rank][0][wave];
            const float c = sk * total;
#pragma unroll
            for (int i=0;i<count;++i) update[i] = fmaf(-c, bv[i], update[i]);
          }
          __syncthreads();
        }
      }
    }
#pragma unroll
    for (int i=0;i<count;++i) {
      const int col=tid+i*Threads;
#pragma unroll
      for (int s=0;s<3;++s) {
        auto x=streams[3*row+s*kWideWidth+col];
        if constexpr (std::is_same_v<Storage,float>) input[s][i]=x;
        else input[s][i]=format::Expand(x);
      }
#pragma unroll
      for (int r=0;r<reads;++r) norm[r][i]=format::Expand((r ? b : a).norm[col]);
    }
  } else {
#pragma unroll
    for (int i=0;i<count;++i) {
      const int col=tid+i*Threads;
      update[i]=w.update[row+col];
      if constexpr (Extra) update[i]+=w.extra[row+col];
#pragma unroll
      for (int s=0;s<3;++s) {
        auto x=streams[3*row+s*kWideWidth+col];
        if constexpr (std::is_same_v<Storage,float>) input[s][i]=x;
        else input[s][i]=format::Expand(x);
      }
#pragma unroll
      for (int r=0;r<reads;++r) norm[r][i]=format::Expand((r ? b : a).norm[col]);
    }
  }
#pragma unroll
  for (int i=0;i<count;++i) {
    const int col=tid+i*Threads;
    float sum[reads]={};
#pragma unroll
    for (int s=0;s<3;++s) {
      float x=RoundBf(fmaf(update[i],factors.values[2][s],input[s][i]*factors.values[3][s]));
      if constexpr (std::is_same_v<Storage,float>) streams[3*row+s*kWideWidth+col]=x;
      else streams[3*row+s*kWideWidth+col]=uint16_t(__float_as_uint(x)>>16);
#pragma unroll
      for (int r=0;r<reads;++r) sum[r]=fmaf(x,factors.values[r][s],sum[r]);
    }
#pragma unroll
    for (int r=0;r<reads;++r) mixed[r][i]=RoundBf(sum[r]);
  }
#pragma unroll
  for (int r=0;r<reads;++r) {
    float sum=0;
#pragma unroll
    for (int i=0;i<count;++i) sum=fmaf(mixed[r][i],mixed[r][i],sum);
    sum=residual_sum<true>(sum);
    if (!(tid%32)) partial[rank][r][tid/32]=sum;
  }
  __syncthreads();
#pragma unroll
  for (int r=0;r<reads;++r) {
    float sum=0;
#pragma unroll
    for (int wave=0;wave<Threads/32;++wave) sum+=partial[rank][r][wave];
    float inv=1.f/sqrtf(sum/kWideWidth+kEps);
#pragma unroll
    for (int i=0;i<count;++i) {
      const float value=RoundBf(mixed[r][i]*inv*norm[r][i]);
      if constexpr (Panel) tile[rank][r][tid+i*Threads]=uint16_t(__float_as_uint(value)>>16);
      else store(r,(r ? b : a).output,row+tid+i*Threads,value);
    }
  }
  if constexpr (Panel) {
    // Adjacent lanes write a pair of rows in the 128-row WMMA layout.
    // The 256 lanes of each row keep the original RMS reduction tree.
    __syncthreads();
    constexpr int vectors=kWideWidth/8;
    for (int i=tid+rank*Threads;i<vectors*rows*reads;i+=rows*Threads) {
      const int z=i%rows, col=i/rows%vectors, r=i/(vectors*rows);
      const int index=blockIdx.x*rows+z;
      const int offset=(index/128*vectors+col)*128+index%128;
      auto* dst=reinterpret_cast<uint16_t*>((r ? b : a).output);
      __builtin_memcpy(dst+8*offset,&tile[z][r][8*col],16);
    }
  }
}

template<bool Two, bool Extra, bool Panel, bool Ablate=false, class Storage>
__global__ void __launch_bounds__(Panel ? 512 : 256) WidePrepared(Storage* __restrict__ streams, WideRead a,
                                                     WideRead b, WideWrite w, WideFactors factors) {
  WideBody<Two,Extra,Panel,0,Ablate>(streams,a,b,w,factors,[](int,float* y,size_t i,float value) { y[i]=value; });
}

// Standalone in-place rank-R projection matching WideBody<..., Ablate=true> bit for bit
// (256 threads, 8-wave reduction tree). Used by exact-mode LaunchWideResidual and kernel parity tests.
template<bool Extra>
__global__ void __launch_bounds__(256) NemoAblateInplaceKernel(float* __restrict__ update,
                                                                const float* __restrict__ extra,
                                                                WideAblate ablate) {
  constexpr int Threads = 256, count = kWideWidth / Threads;
  const int tid = threadIdx.x;
  const size_t row_idx = blockIdx.x;
  const size_t row = row_idx * kWideWidth;
  float u[count];
#pragma unroll
  for (int i = 0; i < count; ++i) {
    const int col = tid + i * Threads;
    u[i] = update[row + col];
    if constexpr (Extra) u[i] += extra[row + col];
  }
  const bool is_stock = row_idx < 64 && ((ablate.stock_mask >> row_idx) & 1ull);
  if (!is_stock) {
    __shared__ float partial[Threads / 32];
#pragma unroll
    for (int k = 0; k < kWideAblateMaxRank; ++k) {
      if (k < ablate.rank) {
        const float sk = ablate.strength[k];
        if (sk != 0.f) {
          const float* bk = ablate.basis + size_t(k) * kWideWidth;
          float bv[count];
          float dot = 0.f;
#pragma unroll
          for (int i = 0; i < count; ++i) {
            bv[i] = bk[tid + i * Threads];
            dot = fmaf(u[i], bv[i], dot);
          }
          dot = residual_sum<true>(dot);
          if (!(tid % 32)) partial[tid / 32] = dot;
          __syncthreads();
          float total = 0.f;
#pragma unroll
          for (int wave = 0; wave < Threads / 32; ++wave) total += partial[wave];
          const float c = sk * total;
#pragma unroll
          for (int i = 0; i < count; ++i) u[i] = fmaf(-c, bv[i], u[i]);
          __syncthreads();
        }
      }
    }
#pragma unroll
    for (int i = 0; i < count; ++i) update[row + tid + i * Threads] = u[i];
  } else if constexpr (Extra) {
#pragma unroll
    for (int i = 0; i < count; ++i) {
      update[row + tid + i * Threads] = u[i];
    }
  }
}

inline bool overlaps(float* a, size_t na, float* b, size_t nb) {
  uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return x <= y ? y - x < na * sizeof(float) : x - y < nb * sizeof(float);
}

inline bool valid(GdpState s) {
  return s.matrix && s.history && !overlaps(s.matrix, kGdpMatrix, s.history, 3 * kGdpChannels);
}

inline bool valid(GdpWeights w, GdpRows io, GdpState s) {
  return w.conv && w.o_norm && w.a_log && w.dt_bias && io.qkv_gate && io.decay_beta && io.output &&
         io.qkv_stride >= (io.key ? kQ : kGdpInput) && io.logit_stride >= (io.key ? kGdpHeads : kGdpLogits) &&
         io.output_stride >= kGdpOutput && valid(s);
}

inline bool separate(int rows, GdpState s, GdpState snapshots) {
  if (!valid(s) || !snapshots.matrix || !snapshots.history) return false;
  const int m = rows * kGdpMatrix, c = (rows + 2) * kGdpChannels;
  return !overlaps(s.matrix, kGdpMatrix, snapshots.matrix, m) &&
         !overlaps(s.matrix, kGdpMatrix, snapshots.history, c) &&
         !overlaps(s.history, 3 * kGdpChannels, snapshots.matrix, m) &&
         !overlaps(s.history, 3 * kGdpChannels, snapshots.history, c) &&
         !overlaps(snapshots.matrix, m, snapshots.history, c);
}

}  // namespace gdp_detail

// Use one disjoint allocation per buffer. Launches do not synchronize the stream.
// For AR, omit snapshots and pass rows=1. For verification, pass 1..8 rows and
// disjoint snapshots: matrix[rows,24,64,128] and history[rows+2,16896].
// Verification leaves state unchanged. Snapshot i uses history rows i..i+2.
inline hipError_t LaunchGdpDecode(hipStream_t stream, int rows, GdpWeights w, GdpRows io,
                                  GdpState state, GdpState snapshots = {}) {
  if (rows < 1 || rows > kGdpWindowRows || !gdp_detail::valid(w, io, state)) return hipErrorInvalidValue;
  if (!snapshots.matrix && !snapshots.history && rows == 1) {
    gdp_detail::scan<512, false><<<kGdpHeads, 512, 0, stream>>>(rows, w, io, state, state);
  } else {
    if (!gdp_detail::separate(rows, state, snapshots)) return hipErrorInvalidValue;
    gdp_detail::scan<512, true><<<kGdpHeads, 512, 0, stream>>>(rows, w, io, state, snapshots);
  }
  return hipGetLastError();
}

// Commit exactly the accepted prefix. Zero discards the whole window. To avoid
// copies, use the selected matrix and history offsets as the next state instead.
// Keep that view disjoint from the next window's destination buffers.
inline hipError_t AcceptGdpPrefix(hipStream_t stream, int rows, int accepted, GdpState state, GdpState snapshots) {
  if (rows < 1 || rows > kGdpWindowRows || accepted < 0 || accepted > rows || !gdp_detail::separate(rows, state, snapshots))
    return hipErrorInvalidValue;
  if (!accepted) return hipSuccess;
  int i = accepted - 1;
  auto err = hipMemcpyAsync(state.matrix, snapshots.matrix + i * kGdpMatrix, sizeof(float) * kGdpMatrix,
                            hipMemcpyDeviceToDevice, stream);
  if (err != hipSuccess) return err;
  return hipMemcpyAsync(state.history, snapshots.history + i * kGdpChannels, sizeof(float) * 3 * kGdpChannels,
                        hipMemcpyDeviceToDevice, stream);
}

// Process one contiguous prefill chunk of any positive length. Only the final
// matrix and raw history return to global memory. Pass them to the next chunk.
inline hipError_t LaunchGdpPrefill(hipStream_t stream, int rows, GdpWeights w, GdpRows io, GdpState state) {
  if (rows < 1 || !gdp_detail::valid(w, io, state)) return hipErrorInvalidValue;
  gdp_detail::scan<512, false><<<kGdpHeads, 512, 0, stream>>>(rows, w, io, state, state);
  return hipGetLastError();
}

namespace gdp_detail {
// One block owns each head. Keep the history and the recurrent matrix
// in registers while the waves prepare eight inputs at a time in LDS.
constexpr int kScanTile=8;
template<bool Compact>
static __global__ void __launch_bounds__(512) FusedScan(int rows, GdpWeights w, GdpRows io, GdpState state) {
  constexpr int channels=kGdpChannels/kGdpHeads, width=kKey*(1+kSteps), tile=kScanTile;
  constexpr int threads=512, step=8, values=2, parts=32/step, dims=4*parts;
  constexpr int gateWave=(channels-width)/32+1;
  static_assert(width==threads && parts==4 && tile*4==32);
  alignas(16) __shared__ Head heads[tile];
  const int h=blockIdx.x, tid=threadIdx.x, lane=tid%32, wave=tid/32;
  // The first eight waves keep two value rows per eight lanes. Each
  // group reads a key only once for both rows. A lane owns four adjacent
  // columns of each 32-column stripe, one 128-bit LDS read per stripe.
  const int v0=tid/step*values, keyLane=tid%step;
  const auto column=[&](int i) { return keyLane*parts+(i/parts)*32+i%parts; };
  float matrix[values][dims];
  float* src=state.matrix+h*kValue*kKey;
  if (v0<kValue) {
#pragma unroll
    for (int v=0;v<values;++v)
#pragma unroll
      for (int i=0;i<dims;++i) matrix[v][i]=src[(v0+v)*kKey+column(i)];
  }
  // Every lane filters one Q or K channel. Waves 0..5 also filter V.
  // Wave 6 computes decay and beta. Waves 7..14 gate the eight results.
  const int qk=tid<kKey ? h*kKey+tid : kQ+h*kSteps*kKey+tid-kKey;
  const int value=kQK+h*kSteps*kValue+tid;
  Filter fq, fv;
  fq.load(w,state.history,qk);
  if (tid<channels-width) fv.load(w,state.history,value);
  const int pair=h*kValue+lane*2, g=wave-gateWave;
  uint32_t norm=0;
  if (g>=0 && g<tile) norm=norm_pair(w.o_norm,kGdpOutput,pair);
  float rate=-expf(w.a_log[h]),bias=w.dt_bias[h];
  auto projected=[&](size_t index) {
    if constexpr (Compact) return format::Expand(reinterpret_cast<const uint16_t*>(io.qkv_gate)[index]);
    else return io.qkv_gate[index];
  };
  float raw[tile], v[tile];
  auto load=[&](int t) {
#pragma unroll
    for (int i=0;i<tile;++i) raw[i]=projected(size_t(t+i)*io.qkv_stride+qk);
    if (tid<channels-width) {
#pragma unroll
      for (int i=0;i<tile;++i) v[i]=projected(size_t(t+i)*io.qkv_stride+value);
    }
    if (wave==gateWave-1) {
      const int col=lane%4 ? kGdpHeads+h*kSteps+lane%4-1 : h;
      return make_float2(io.decay_beta[size_t(t+lane/4)*io.logit_stride+col],0.f);
    } else if (g>=0 && g<tile) {
      const size_t gate=size_t(t+g)*io.qkv_stride+kGdpChannels+pair;
      return make_float2(projected(gate),projected(gate+1));
    }
    return make_float2(0.f,0.f);
  };
  float2 z=load(0);
#pragma unroll 1
  for (int t=0;t<rows;t+=tile) {
    float gate0=0,gate1=0;
#pragma unroll
    for (int i=0;i<tile;++i) heads[i].qk[tid/kKey][tid%kKey]=fq.next(raw[i]);
    if (tid<channels-width) {
#pragma unroll
      for (int i=0;i<tile;++i) heads[i].v[tid]=fv.next(v[i]);
    }
    if (wave==gateWave-1) {
      if (lane%4) heads[lane/4].beta[lane%4-1]=sigmoid(z.x);
      else {
        float x=z.x+bias;
        heads[lane/4].alpha=expf(rate*(x>20.f ? x : log1pf(expf(x))));
      }
    } else if (g>=0 && g<tile) {
      gate0=silu(z.x); gate1=silu(z.y);
    }
    __syncthreads();
#pragma unroll
    for (int j=0;j<tile;j+=threads/kKey) {
      float* qk=heads[j+wave/4].qk[wave%4];
      float a[4];
#pragma unroll
      for (int i=0;i<4;++i) a[i]=qk[lane+i*32];
      float inv=1.f/sqrtf(gdp_dot(a,a)+1e-6f);
      if (!(wave%4)) inv*=0.08838834764831844f;
#pragma unroll
      for (int i=0;i<4;++i) qk[lane+i*32]=a[i]*inv;
    }
    __syncthreads();
    // Overlap global reads for the next tile with the ordered recurrence.
    if (t+tile<rows) z=load(t+tile);
    if (v0<kValue) {
#pragma unroll 1
      for (int n=0;n<tile;++n) {
        const Head& head=heads[n];
#pragma unroll
        for (int v=0;v<values;++v)
#pragma unroll
          for (int i=0;i<dims;++i) matrix[v][i]*=head.alpha;
#pragma unroll
        for (int j=0;j<4;++j) {
          float key[dims];
#pragma unroll
          for (int i=0;i<dims;++i) key[i]=head.qk[(j+1)%4][column(i)];
#pragma unroll
          for (int v=0;v<values;++v) {
            // Keep scan()'s four FMAs per logical lane. XOR 1 and 2
            // are local. Physical XOR 1, 2 and 4 do logical XOR 4, 8 and 16.
            float x[parts]={};
#pragma unroll
            for (int p=0;p<parts;++p)
#pragma unroll
              for (int i=0;i<4;++i) x[p]=fmaf(matrix[v][i*parts+p],key[i*parts+p],x[p]);
            float dot=(x[0]+x[1])+(x[2]+x[3]);
            dot+=row_peer<1>(dot);
            dot+=row_peer<2>(dot);
            dot+=row_peer<4>(dot);
            if (j==3) {
              if (!keyLane) heads[n].readout[v0+v]=dot;
            } else {
              const float delta=(head.v[j*kValue+v0+v]-dot)*head.beta[j];
#pragma unroll
              for (int i=0;i<dims;++i) matrix[v][i]=fmaf(delta,key[i],matrix[v][i]);
            }
          }
        }
      }
    }
    __syncthreads();
    if (g>=0 && g<tile) {
      float a=RoundBf(heads[g].readout[lane*2])*gate0, b=RoundBf(heads[g].readout[lane*2+1])*gate1;
      float inv=1.f/sqrtf(wave_sum(a*a+b*b)/kValue+kEps);
      float* y=io.output+size_t(t+g)*io.output_stride+pair;
      y[0]=RoundBf(a*inv*gdp_lo(norm));
      y[1]=RoundBf(b*inv*gdp_hi(norm));
    }
  }
  fq.save(state.history,qk);
  if (tid<channels-width) fv.save(state.history,value);
  if (v0<kValue) {
#pragma unroll
    for (int v=0;v<values;++v)
#pragma unroll
      for (int i=0;i<dims;++i) src[(v0+v)*kKey+column(i)]=matrix[v][i];
  }
}

}  // namespace gdp_detail

// A full prompt chunk takes one launch. A short tail continues from the
// same live state, without reading padding or inventing filter inputs.
template<bool Compact=false>
inline hipError_t LaunchGdpParallel(hipStream_t stream,int rows,GdpWeights w,GdpRows io,GdpState state) {
  using namespace gdp_detail;
  if (rows<=0 || !io.native || io.key || !valid(w,io,state)) return hipErrorInvalidValue;
  if (Compact && rows%kScanTile) return hipErrorInvalidValue;
  const int full=rows-rows%kScanTile;
  if (full) {
    FusedScan<Compact><<<kGdpHeads,512,0,stream>>>(full,w,io,state);
    auto err=hipGetLastError();
    if (err!=hipSuccess || full==rows) return err;
    io.qkv_gate+=size_t(full)*io.qkv_stride;
    io.decay_beta+=size_t(full)*io.logit_stride;
    io.output+=size_t(full)*io.output_stride;
  }
  return LaunchGdpPrefill(stream,rows-full,w,io,state);
}

// The same checkpoint logits apply to every token. Compute on the device
// once to preserve the native expf and BF16 rounding rules.
static __global__ void PrepareWide(const float* a,const float* b,const float* write,
                                   const float* retention,WideFactors* out) {
  using namespace gdp_detail;
  const int i=threadIdx.x;
  if (i>=3) return;
  out->values[0][i]=stream_value<true>(sigmoid(a[i]));
  out->values[1][i]=b ? stream_value<true>(sigmoid(b[i])) : 0.f;
  out->values[2][i]=2.f*sigmoid(write[i]);
  out->values[3][i]=fmaf(-0.1f,sigmoid(-retention[i]),1.f);
}

inline hipError_t LaunchNemoAblateInplace(hipStream_t stream, int rows, float* update,
                                          const float* extra, WideAblate ablate) {
  if (rows < 1 || !update || ablate.rank <= 0 || ablate.rank > kWideAblateMaxRank || !ablate.basis)
    return hipErrorInvalidValue;
  if (extra) gdp_detail::NemoAblateInplaceKernel<true><<<rows, 256, 0, stream>>>(update, extra, ablate);
  else gdp_detail::NemoAblateInplaceKernel<false><<<rows, 256, 0, stream>>>(update, nullptr, ablate);
  return hipGetLastError();
}

template<bool Panel=false,class Storage>
inline hipError_t ApplyWide(hipStream_t stream,int rows,Storage* streams,WideRead a,WideRead b,
                            WideWrite w,WideFactors factors) {
  if (Panel && (rows<=0 || rows%128)) return hipErrorInvalidValue;
  constexpr int batch=Panel ? 2 : 1;
  auto launch=[&]<bool Two,bool Extra>() {
    if (w.ablate.rank > 0)
      gdp_detail::WidePrepared<Two,Extra,Panel,true><<<rows/batch,dim3(256,batch),0,stream>>>(streams,a,b,w,factors);
    else
      gdp_detail::WidePrepared<Two,Extra,Panel,false><<<rows/batch,dim3(256,batch),0,stream>>>(streams,a,b,w,factors);
  };
  if (b.output) {
    if (w.extra) launch.template operator()<true,true>();
    else launch.template operator()<true,false>();
  } else if (w.extra) launch.template operator()<false,true>();
  else launch.template operator()<false,false>();
  return hipGetLastError();
}

// streams[T,3,3072] initially contains three copies of each embedding. The
// optional write changes it in place. The next sublayer can take either read.
// Pass {} for unused descriptors. Only the streams can change in place.
// Native writes round to BF16. A packed prompt can keep only those bits
// between layers without changing the 256-thread normalization tree.
template<class Storage>
inline hipError_t LaunchWideResidual(hipStream_t stream, int rows, Storage* streams, WideRead first,
                                     WideRead second = {}, WideWrite write = {}, bool native = false) {
  if (rows < 1 || !streams || !first.logits || !first.norm || !first.output) return hipErrorInvalidValue;
  if ((second.logits || second.norm || second.output) && (!second.logits || !second.norm || !second.output))
    return hipErrorInvalidValue;
  if ((write.update || write.extra || write.logits || write.retention) &&
      (!write.update || !write.logits || !write.retention)) return hipErrorInvalidValue;
  if (native) gdp_detail::residual<256,true><<<rows,256,0,stream>>>(streams,first,second,write);
  else if constexpr (std::is_same_v<Storage,float>)
    gdp_detail::residual<512><<<rows,512,0,stream>>>(streams,first,second,write);
  else return hipErrorInvalidValue;
  return hipGetLastError();
}

}  // namespace crucible::nemochonk::kernels
