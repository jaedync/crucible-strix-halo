// DFly2-LC shares the target's embedding, head and accepted sparse prefix. The
// five local KV planes never alias the pages that verification will overwrite.
#include "../../gfx1151/common.h"
#include "../../layers/qwen4_math.h"
#include "hy4flash_tu_api.h"

namespace crucible::hy4flash {
namespace {

constexpr int kThreads = 256, kWaves = kThreads / 32;
constexpr int kKvWidth = kKvLora + kRope;
constexpr int kDflyKvbBatchTile = 16;
constexpr int kDflyLcBatchSlots = 4;
// Keep batched DFly2 projections below the 16-row WMMA prefill threshold in
// hy4flash_kernels_tu.hip so every row matches serial Propose bit-for-bit.
constexpr int kMaxDflyGemvRows = 2 * kVerifyRows - 1;

struct DflyRows {
  float* data;
  int stride;
  __host__ __device__ float* operator[](int row) const { return data + size_t(row) * stride; }
};

DflyRows MatrixAt(const Hy4Workspace& ws, Hy4Region region) {
  return {reinterpret_cast<float*>(ws.base + region.offset), int(region.stride_bytes / sizeof(float))};
}

void ProjectRows(const Hy4Workspace& ws, bool exact_mode, Hy4Stream stream, const Hy4DeviceLinear& linear,
                 DflyRows src, int rows, DflyRows dst) {
  const auto& w = ws.layout;
  const Hy4LinearScratch scratch{reinterpret_cast<uint16_t*>(ws.base + w.linear_in.offset),
                                 MatrixAt(ws, w.linear_partial).data, w.linear_in.bytes,
                                 std::max(w.linear_partial.bytes, w.head_partial.bytes)};
  const int chunks = (rows + kMaxDflyGemvRows - 1) / kMaxDflyGemvRows;
  const int tile = (rows + chunks - 1) / chunks;
  for (int first = 0; first < rows; first += tile) {
    const int n = std::min(tile, rows - first);
    RunHy4DeviceLinearTu(linear, src[first], n, src.stride, dst[first], dst.stride, scratch, exact_mode, stream);
  }
}

void Project(const Hy4DflyPass& p, const Hy4DeviceLinear& linear, DflyRows src, int rows, DflyRows dst) {
  ProjectRows(p.workspace, p.exact_mode, p.stream, linear, src, rows, dst);
}

Hy4DeviceVector Dense(const Hy4DeviceLinear& w) {
  return {w.weight_f32, w.weight_f16, w.weight_bf16};
}

__device__ __forceinline__ float Read(Hy4DeviceVector v, int i) {
  if (v.f32) return v.f32[i];
  return v.bf16 ? Bf16(v.bf16[i]) : Fp16ToFloat(v.f16[i]);
}

__device__ __forceinline__ float InvRms(float sum, int width) {
  __shared__ float red[kWaves];
  return 1.f / sqrtf(BlockSum<kThreads>(sum, red) / float(width) + 1e-5f);
}

// Fusion concatenates (embedding, hidden). Logit correction reverses that order.
__global__ void __launch_bounds__(kThreads)
Hy4DflyConcatNormKernel(const uint16_t* embedding, const int32_t* token, const float* hidden,
                        const uint16_t* en, const uint16_t* hn, bool fusion, float* dst) {
  const bool embed = (blockIdx.x == 0) == fusion;
  const auto* row = embedding + *token * kHidden;
  const auto* gain = embed ? en : hn;
  float values[kHidden / kThreads];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    const float x = embed ? Bf16(row[d]) : hidden[d];
    values[j] = x;
    sum += x * x;
  }
  const float inv = InvRms(sum, kHidden);
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    dst[blockIdx.x * kHidden + d] = values[j] * inv * Bf16(gain[d]);
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyFuse012Kernel(const uint16_t* embedding, const int32_t* seed, const float* projected,
                     Hy4DeviceVector gate0, Hy4DeviceVector gate1, Hy4DeviceVector gate2, DflyRows dst) {
  const int d = blockIdx.x * kThreads + threadIdx.x, r = blockIdx.y;
  float x = Bf16(embedding[(r == 0 ? *seed : kMask) * kHidden + d]);
  if (r < 3) x += Read(r == 0 ? gate0 : r == 1 ? gate1 : gate2, d) * projected[d];
  dst[r][d] = x;
}

template<int Width>
__global__ void __launch_bounds__(kThreads)
Hy4DflyNormKernel(DflyRows src, const uint16_t* gain, DflyRows dst, bool residual) {
  static_assert(Width % kThreads == 0);
  const int r = blockIdx.x;
  float values[Width / kThreads];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < Width / kThreads; ++j) {
    const float x = src[r][threadIdx.x + j * kThreads];
    values[j] = x;
    sum += x * x;
  }
  const float inv = InvRms(sum, Width);
#pragma unroll
  for (int j = 0; j < Width / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    const float x = values[j] * inv * Bf16(gain[d]);
    dst[r][d] = residual ? dst[r][d] + x : x;
  }
}

template<int Width = kHidden>
void NormalizeRows(Hy4Stream stream, int rows, DflyRows src, const uint16_t* norm, DflyRows dst, bool residual = false) {
  Hy4DflyNormKernel<Width><<<rows, kThreads, 0, stream>>>(src, norm, dst, residual);
  HIP_OK(hipGetLastError());
}

template<int Width = kHidden>
void Normalize(const Hy4DflyPass& p, DflyRows src, const uint16_t* norm, DflyRows dst, bool residual = false) {
  NormalizeRows<Width>(p.stream, p.rows, src, norm, dst, residual);
}

__global__ void __launch_bounds__(kThreads)
Hy4DflySwiGluKernel(DflyRows gate, DflyRows up, int width) {
  const int d = blockIdx.x * kThreads + threadIdx.x, r = blockIdx.y;
  if (d < width) gate[r][d] = Silu(gate[r][d]) * up[r][d];
}

void FeedForwardRows(const Hy4Workspace& ws, bool exact_mode, Hy4Stream stream, const Hy4DeviceMlp& mlp,
                     DflyRows src, int rows, DflyRows dst) {
  // This phase aliases attention scratch. Finish o_proj before writing either half.
  const auto gate = MatrixAt(ws, ws.layout.draft_mlp);
  const DflyRows up{gate[rows], gate.stride};
  ProjectRows(ws, exact_mode, stream, mlp.gate, src, rows, gate);
  ProjectRows(ws, exact_mode, stream, mlp.up, src, rows, up);
  const int width = mlp.gate.logical_out;
  Hy4DflySwiGluKernel<<<dim3((width + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(gate, up, width);
  HIP_OK(hipGetLastError());
  ProjectRows(ws, exact_mode, stream, mlp.down, gate, rows, dst);
}

void FeedForward(const Hy4DflyPass& p, const Hy4DeviceMlp& mlp, DflyRows src, int rows, DflyRows dst) {
  FeedForwardRows(p.workspace, p.exact_mode, p.stream, mlp, src, rows, dst);
}

__global__ void __launch_bounds__(kThreads) Hy4DflyResidualKernel(DflyRows x, DflyRows branch) {
  const int d = blockIdx.x * kThreads + threadIdx.x, r = blockIdx.y;
  x[r][d] += branch[r][d];
}

// The seed and all mask rows are text, including after an image. The rotary
// time at the end of the image need not equal the number of occupied KV rows.
__global__ void __launch_bounds__(kThreads)
Hy4DflyRotateKernel(DflyRows query, int heads, DflyRows kv, const uint16_t* norm, const double* inv_freq,
                    const int32_t* pos, const Hy4RotaryState* rotary, Hy4KvRow* local) {
  static_assert(kKvLora == 2 * kThreads && kRope == 64);
  const int r = blockIdx.x, tid = threadIdx.x, pair = tid % 32;
  const float a = kv[r][tid], b = kv[r][tid + kThreads];
  const float inv = InvRms(a * a + b * b, kKvLora);
  local[r][tid] = qwen4::F32ToBf16(a * inv * Bf16(norm[tid]));
  local[r][tid + kThreads] = qwen4::F32ToBf16(b * inv * Bf16(norm[tid + kThreads]));
  const int time = (rotary ? rotary->next_time : *pos) + r;
  constexpr double two_pi = 6.283185307179586476925286766559;
  const double raw = double(time) * inv_freq[pair];
  float s, c;
  sincosf(float(raw - rint(raw / two_pi) * two_pi), &s, &c);
  if (tid < 32) {
    const int i = kKvLora + 2 * pair;
    const float x = kv[r][i], y = kv[r][i + 1];
    local[r][i] = qwen4::F32ToBf16(c * x - s * y);
    local[r][i + 1] = qwen4::F32ToBf16(s * x + c * y);
  }
  for (int h = tid / 32; h < heads; h += kWaves) {
    float* q = query[r] + h * kQkHead + kNope + 2 * pair;
    const float x = q[0], y = q[1];
    q[0] = c * x - s * y;
    q[1] = s * x + c * y;
  }
}

// Absorb W_K into Q once per draft block. Both KV-B kernels use each weight for
// all live rows. The attention kernel never expands history to per-head K and V.
__global__ void __launch_bounds__(kThreads)
Hy4DflyAbsorbKernel(Hy4DeviceVector kvb, DflyRows query, int rows, DflyRows absorbed) {
  const int head = blockIdx.y, d = blockIdx.x * kThreads + threadIdx.x;
  __shared__ float q[kDflyMaxDraft][kNope];
  for (int r = 0; r < rows; ++r)
    if (threadIdx.x < kNope) q[r][threadIdx.x] = query[r][head * kQkHead + threadIdx.x];
  __syncthreads();
  float sum[kDflyMaxDraft]{};
#pragma unroll 4
  for (int i = 0; i < kNope; ++i) {
    const float w = Read(kvb, (head * (kNope + kVHead) + i) * kKvLora + d);
#pragma unroll
    for (int r = 0; r < kDflyMaxDraft; ++r) if (r < rows) sum[r] += q[r][i] * w;
  }
#pragma unroll
  for (int r = 0; r < kDflyMaxDraft; ++r) if (r < rows) absorbed[r][head * kKvLora + d] = sum[r];
}

struct DflyPrefix {
  const Hy4FlashKvSegTables* tables;
  const int32_t *pages, *selection, *pos;
  const Hy4KvRow* draft_rows;
  Hy4FlashKvPaging paging;
  int source;
};

using Words8 = uint16_t __attribute__((ext_vector_type(8)));
using Bytes8 = uint8_t __attribute__((ext_vector_type(8)));

// Local KV always uses BF16. The target can also store signed int8 or E4M3FN
// latents with one UE8M0 scale per 32 channels and a separate FP16 rotary tail.
template<Hy4KvTier Tier>
__device__ __forceinline__ void ReadLatent(const uint8_t* row, int d, bool local, float* values) {
  if (Tier == Hy4KvTier::kBf16 || local) {
    const auto v = *reinterpret_cast<const Words8*>(row + 2 * d);
#pragma unroll
    for (int i = 0; i < 8; ++i) values[i] = Bf16(v[i]);
  } else {
    const auto v = *reinterpret_cast<const Bytes8*>(row + d);
    const unsigned code = row[kKvLora + d / 32];
    const float scale = __uint_as_float(code ? code << 23 : 0x00400000u);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x = Tier == Hy4KvTier::kQ8Latent ? float(int8_t(v[i])) : qwen4::E4m3FnToF32(v[i]);
      values[i] = x * scale;
    }
  }
}

// Each of eight waves streams a disjoint set of selected keys. A lane keeps
// 16 latent values. Reduce two halves through the same 8 KiB LDS tile.
template<Hy4KvTier Tier>
__device__ __forceinline__ void CausalMlaCore(DflyPrefix cache, DflyRows query, DflyRows absorbed,
                                              Hy4DeviceVector sinks, int head, int r, int row) {
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const int first = *cache.pos, past = min(first, kIdxTokens);
  float* state = absorbed[row] + head * kKvLora;
  float q[16], acc[16]{};
#pragma unroll
  for (int i = 0; i < 16; ++i) q[i] = state[(i / 8) * 256 + lane * 8 + i % 8];
  const float* rope = query[row] + head * kQkHead + kNope + lane * 2;
  const float q0 = rope[0], q1 = rope[1];
  float peak = -INFINITY, mass = 0.f;
  for (int col = wave; col < past + r + 1; col += kWaves) {
    const bool local = col >= past;
    const uint8_t* kv;
    if (local) {
      kv = reinterpret_cast<const uint8_t*>(cache.draft_rows[col - past]);
    } else {
      const int token = cache.selection[col];
      if (token < 0 || token >= first) continue;
      const auto loc = ResolveHy4FlashPagedRow(token, Hy4FlashKvPaging::kv_rows_shift);
      const uint32_t page = cache.pages[loc.page_idx];
      kv = cache.tables->kv[cache.source][Hy4FlashGpuSegment(page)] +
           cache.paging.KvOffset(Hy4FlashLocalPage(page), loc.row_in_page);
    }
    float latent[16];
    ReadLatent<Tier>(kv, lane * 8, local, latent);
    ReadLatent<Tier>(kv, lane * 8 + 256, local, latent + 8);
    const bool compact = Tier != Hy4KvTier::kBf16 && !local;
    const int tail = compact ? kKvLora + kKvLora / 32 : 2 * kKvLora;
    const auto* k = reinterpret_cast<const uint16_t*>(kv + tail) + 2 * lane;
    float dot = q0 * (compact ? Fp16ToFloat(k[0]) : Bf16(k[0])) + q1 * (compact ? Fp16ToFloat(k[1]) : Bf16(k[1]));
#pragma unroll
    for (int i = 0; i < 16; ++i) dot += q[i] * latent[i];
    const float score = WaveSum(dot) * (1.f / 16.f);
    const float next = fmaxf(peak, score);
    const float scale = expf(peak - next), weight = expf(score - next);
    mass = mass * scale + weight;
    peak = next;
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = acc[i] * scale + weight * latent[i];
  }
  __shared__ float maxima[kWaves], masses[kWaves], tile[kWaves][kThreads];
  if (lane == 0) {
    maxima[wave] = peak;
    masses[wave] = mass;
  }
  __syncthreads();
  const float sink = Read(sinks, head);
  float maximum = sink;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) maximum = fmaxf(maximum, maxima[w]);
  float total = expf(sink - maximum);  // One sink in the denominator, zero contribution to V.
#pragma unroll
  for (int w = 0; w < kWaves; ++w) total += masses[w] * expf(maxima[w] - maximum);
  const float scale = expf(peak - maximum) / total;
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    if (part) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) tile[wave][lane * 8 + i] = acc[part * 8 + i] * scale;
    __syncthreads();
    float y = 0.f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) y += tile[w][tid];
    state[part * kThreads + tid] = y;
  }
}

template<Hy4KvTier Tier>
__global__ void __launch_bounds__(kThreads)
Hy4DflyCausalMlaKernel(DflyPrefix cache, DflyRows query, DflyRows absorbed, Hy4DeviceVector sinks) {
  CausalMlaCore<Tier>(cache, query, absorbed, sinks, blockIdx.x, blockIdx.y, blockIdx.y);
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyValueKernel(Hy4DeviceVector kvb, DflyRows state, DflyRows gate, int rows, DflyRows out) {
  const int lane = threadIdx.x % 32, head = blockIdx.y;
  const int v = blockIdx.x * kWaves + threadIdx.x / 32;
  const int base = (head * (kNope + kVHead) + kNope + v) * kKvLora;
  float sum[kDflyMaxDraft]{};
#pragma unroll 2
  for (int i = lane; i < kKvLora; i += 32) {
    const float w = Read(kvb, base + i);
#pragma unroll
    for (int r = 0; r < kDflyMaxDraft; ++r) if (r < rows) sum[r] += w * state[r][head * kKvLora + i];
  }
  const int d = head * kVHead + v;
#pragma unroll
  for (int r = 0; r < kDflyMaxDraft; ++r) if (r < rows) {
    const float y = WaveSum(sum[r]);
    if (!lane) out[r][d] = y * Sigmoid(gate[r][d]);
  }
}

void CausalMla(const Hy4DflyPass& p, const Hy4DeviceAttention& a, int layer, const double* inv_freq) {
  const auto& w = p.workspace.layout;
  const auto q = MatrixAt(p.workspace, w.query), state = MatrixAt(p.workspace, w.absorbed);
  const int heads = a.qb.logical_out / kQkHead;
  auto* local = p.draft_kv + layer * kDflyMaxDraft;
  Hy4DflyRotateKernel<<<p.rows, kThreads, 0, p.stream>>>(q, heads, MatrixAt(p.workspace, w.kv), a.kv_norm_bf16,
                                                        inv_freq, p.pos_dev, p.rotary, local);
  HIP_OK(hipGetLastError());
  Hy4DflyAbsorbKernel<<<dim3(kKvLora / kThreads, heads), kThreads, 0, p.stream>>>(Dense(a.kvb), q, p.rows, state);
  HIP_OK(hipGetLastError());
  const DflyPrefix prefix{p.tables, p.page_ids, p.history_indices + layer * kIdxTokens, p.pos_dev, local,
                          p.paging, kSparseSource[kDraftSources[layer]]};
  const auto attend = [&]<Hy4KvTier Tier>() {
    Hy4DflyCausalMlaKernel<Tier><<<dim3(heads, p.rows), kThreads, 0, p.stream>>>(prefix, q, state, a.sinks);
  };
  switch (p.paging.tier) {
    case Hy4KvTier::kBf16: attend.template operator()<Hy4KvTier::kBf16>(); break;
    case Hy4KvTier::kFp8Latent: attend.template operator()<Hy4KvTier::kFp8Latent>(); break;
    case Hy4KvTier::kQ8Latent: attend.template operator()<Hy4KvTier::kQ8Latent>(); break;
    default: throw std::invalid_argument("Hy4.1: invalid draft KV tier");
  }
  HIP_OK(hipGetLastError());
  Hy4DflyValueKernel<<<dim3(kVHead / kWaves, heads), kThreads, 0, p.stream>>>(
      Dense(a.kvb), state, MatrixAt(p.workspace, w.gate), p.rows, MatrixAt(p.workspace, w.attention));
  HIP_OK(hipGetLastError());
}

// Sixteen lanes own one vocabulary row. Each reads eight consecutive weights.
// Only the first block exports the scaled rank vector. No delta logits buffer.
__global__ void __launch_bounds__(kThreads)
Hy4DflyOutProjAddKernel(const uint16_t* weights, bool bf16, const float* low, Hy4DeviceVector scales,
                        int slot, float* rank, float* logits) {
  static_assert(kDflyLcRank == 128 && kVocab % (kThreads / 16) == 0);
  __shared__ float r[kDflyLcRank];
  const int tid = threadIdx.x, id = (blockIdx.x * kThreads + tid) / 16, d = (tid % 16) * 8;
  if (tid < kDflyLcRank) {
    const float x = low[tid] * Read(scales, slot);
    r[tid] = x;
    if (blockIdx.x == 0) rank[tid] = x;
  }
  const auto w = *reinterpret_cast<const Words8*>(weights + id * kDflyLcRank + d);
  __syncthreads();
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += (bf16 ? Bf16(w[i]) : Fp16ToFloat(w[i])) * r[d + i];
#pragma unroll
  for (int i = 1; i < 16; i <<= 1) sum += __shfl_xor(sum, i);
  if (tid % 16 == 0) logits[id] += sum;
}

struct Best {
  float value;
  int token;
  __device__ void Update(float x, int id) {
    if (!isnan(x) && (x > value || (x == value && id < token))) {
      value = x;
      token = id;
    }
  }
  __device__ void Reduce() {
#pragma unroll
    for (int i = 1; i < 32; i <<= 1) Update(__shfl_xor(value, i), __shfl_xor(token, i));
  }
};

__global__ void __launch_bounds__(kThreads)
Hy4DflyArgmaxKernel(const float* logits, int32_t* proposal) {
  __shared__ Best wave[kWaves];
  Best best{-INFINITY, kVocab};
  for (int i = 4 * threadIdx.x; i < kVocab; i += 4 * kThreads) {
    const auto x = *reinterpret_cast<const float4*>(logits + i);
    best.Update(x.x, i);
    best.Update(x.y, i + 1);
    best.Update(x.z, i + 2);
    best.Update(x.w, i + 3);
  }
  best.Reduce();
  if (threadIdx.x % 32 == 0) wave[threadIdx.x / 32] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < kWaves; ++i) best.Update(wave[i].value, wave[i].token);
    *proposal = best.token == kVocab ? 0 : best.token;
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyConfidenceKernel(Hy4DeviceVector w, Hy4DeviceVector bias, const float* h, const float* rank, float* result) {
  __shared__ float red[kWaves];
  float sum = 0.f;
  for (int i = threadIdx.x; i < kHidden; i += kThreads) sum += h[i] * Read(w, i);
  if (threadIdx.x < kDflyLcRank) sum += rank[threadIdx.x] * Read(w, kHidden + threadIdx.x);
  const float score = BlockSum<kThreads>(sum, red) + Read(bias, 0);
  if (threadIdx.x == 0) *result = Sigmoid(score);
}

struct DflyBatchSeeds {
  int32_t seed_id[kMaxBatchSlots];
};

struct DflyBatchFusionArgs {
  int32_t seed_id[kMaxBatchSlots];
  const float* accepted_hidden[kMaxBatchSlots];
};

struct DflyBatchRotateArgs {
  const int32_t* pos[kMaxBatchSlots];
  const Hy4RotaryState* rotary[kMaxBatchSlots];
  Hy4KvRow* draft_rows[kMaxBatchSlots];
};

struct DflyBatchPrefix {
  const Hy4FlashKvSegTables* tables[kMaxBatchSlots];
  const int32_t* pages[kMaxBatchSlots];
  const int32_t* selection[kMaxBatchSlots];
  const int32_t* pos[kMaxBatchSlots];
  const Hy4KvRow* draft_rows[kMaxBatchSlots];
  Hy4FlashKvPaging paging;
  int source;
};

__global__ void __launch_bounds__(kThreads)
Hy4DflyConcatNormFusionBatchKernel(const uint16_t* embedding, DflyBatchFusionArgs args,
                                   const uint16_t* en, const uint16_t* hn, DflyRows dst) {
  const int s = blockIdx.y;
  const bool embed = blockIdx.x == 0;
  const auto* row = embedding + size_t(args.seed_id[s]) * kHidden;
  const float* hidden = args.accepted_hidden[s];
  const auto* gain = embed ? en : hn;
  float values[kHidden / kThreads];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    const float x = embed ? Bf16(row[d]) : hidden[d];
    values[j] = x;
    sum += x * x;
  }
  const float inv = InvRms(sum, kHidden);
  float* out = dst[s] + blockIdx.x * kHidden;
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    out[d] = values[j] * inv * Bf16(gain[d]);
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyConcatNormLcBatchKernel(const uint16_t* embedding, DflyBatchSeeds seeds, const int32_t* proposals,
                               DflyRows draft_hidden, int depth, int depth_stride,
                               const uint16_t* en, const uint16_t* hn, DflyRows dst) {
  const int s = blockIdx.y;
  const bool embed = blockIdx.x == 1;
  const int token = depth ? proposals[s * depth_stride + depth - 1] : seeds.seed_id[s];
  const auto* row = embedding + size_t(token) * kHidden;
  const float* hidden = draft_hidden[s * depth_stride + depth];
  const auto* gain = embed ? en : hn;
  float values[kHidden / kThreads];
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    const float x = embed ? Bf16(row[d]) : hidden[d];
    values[j] = x;
    sum += x * x;
  }
  const float inv = InvRms(sum, kHidden);
  float* out = dst[s] + blockIdx.x * kHidden;
#pragma unroll
  for (int j = 0; j < kHidden / kThreads; ++j) {
    const int d = threadIdx.x + j * kThreads;
    out[d] = values[j] * inv * Bf16(gain[d]);
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyFuse012BatchKernel(const uint16_t* embedding, DflyBatchSeeds seeds, DflyRows projected,
                          Hy4DeviceVector gate0, Hy4DeviceVector gate1, Hy4DeviceVector gate2,
                          int depth_stride, DflyRows dst) {
  const int d = blockIdx.x * kThreads + threadIdx.x, r = blockIdx.y, s = blockIdx.z;
  const int token = r == 0 ? seeds.seed_id[s] : kMask;
  float x = Bf16(embedding[size_t(token) * kHidden + d]);
  if (r < 3) x += Read(r == 0 ? gate0 : r == 1 ? gate1 : gate2, d) * projected[s][d];
  dst[s * depth_stride + r][d] = x;
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyRotateBatchKernel(DflyRows query, int heads, DflyRows kv, const uint16_t* norm, const double* inv_freq,
                         DflyBatchRotateArgs args, int depth_stride) {
  static_assert(kKvLora == 2 * kThreads && kRope == 64);
  const int r = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, pair = tid % 32;
  const int row = s * depth_stride + r;
  Hy4KvRow* local = args.draft_rows[s];
  const float a = kv[row][tid], b = kv[row][tid + kThreads];
  const float inv = InvRms(a * a + b * b, kKvLora);
  local[r][tid] = qwen4::F32ToBf16(a * inv * Bf16(norm[tid]));
  local[r][tid + kThreads] = qwen4::F32ToBf16(b * inv * Bf16(norm[tid + kThreads]));
  const int time = (args.rotary[s] ? args.rotary[s]->next_time : *args.pos[s]) + r;
  constexpr double two_pi = 6.283185307179586476925286766559;
  const double raw = double(time) * inv_freq[pair];
  float sin_v, cos_v;
  sincosf(float(raw - rint(raw / two_pi) * two_pi), &sin_v, &cos_v);
  if (tid < 32) {
    const int i = kKvLora + 2 * pair;
    const float x = kv[row][i], y = kv[row][i + 1];
    local[r][i] = qwen4::F32ToBf16(cos_v * x - sin_v * y);
    local[r][i + 1] = qwen4::F32ToBf16(sin_v * x + cos_v * y);
  }
  for (int h = tid / 32; h < heads; h += kWaves) {
    float* q = query[row] + h * kQkHead + kNope + 2 * pair;
    const float x = q[0], y = q[1];
    q[0] = cos_v * x - sin_v * y;
    q[1] = sin_v * x + cos_v * y;
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyAbsorbBatchKernel(Hy4DeviceVector kvb, DflyRows query, int total_rows, DflyRows absorbed) {
  const int head = blockIdx.y, d = blockIdx.x * kThreads + threadIdx.x;
  const int first = blockIdx.z * kDflyKvbBatchTile;
  const int n = min(kDflyKvbBatchTile, total_rows - first);
  __shared__ float q[kDflyKvbBatchTile][kNope];
  for (int r = 0; r < n; ++r)
    if (threadIdx.x < kNope) q[r][threadIdx.x] = query[first + r][head * kQkHead + threadIdx.x];
  __syncthreads();
  float sum[kDflyKvbBatchTile]{};
#pragma unroll 4
  for (int i = 0; i < kNope; ++i) {
    const float w = Read(kvb, (head * (kNope + kVHead) + i) * kKvLora + d);
#pragma unroll
    for (int r = 0; r < kDflyKvbBatchTile; ++r)
      if (r < n) sum[r] += q[r][i] * w;
  }
#pragma unroll
  for (int r = 0; r < kDflyKvbBatchTile; ++r)
    if (r < n) absorbed[first + r][head * kKvLora + d] = sum[r];
}

template<Hy4KvTier Tier>
__global__ void __launch_bounds__(kThreads)
Hy4DflyCausalMlaBatchKernel(DflyBatchPrefix batch, DflyRows query, DflyRows absorbed,
                            Hy4DeviceVector sinks, int depth_stride) {
  const int head = blockIdx.x, r = blockIdx.y, s = blockIdx.z;
  const DflyPrefix cache{batch.tables[s], batch.pages[s], batch.selection[s], batch.pos[s],
                         batch.draft_rows[s], batch.paging, batch.source};
  CausalMlaCore<Tier>(cache, query, absorbed, sinks, head, r, s * depth_stride + r);
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyValueBatchKernel(Hy4DeviceVector kvb, DflyRows state, DflyRows gate, int total_rows, DflyRows out) {
  const int lane = threadIdx.x % 32, head = blockIdx.y;
  const int v = blockIdx.x * kWaves + threadIdx.x / 32;
  const int first = blockIdx.z * kDflyKvbBatchTile;
  const int n = min(kDflyKvbBatchTile, total_rows - first);
  const int base = (head * (kNope + kVHead) + kNope + v) * kKvLora;
  float sum[kDflyKvbBatchTile]{};
#pragma unroll 2
  for (int i = lane; i < kKvLora; i += 32) {
    const float w = Read(kvb, base + i);
#pragma unroll
    for (int r = 0; r < kDflyKvbBatchTile; ++r)
      if (r < n) sum[r] += w * state[first + r][head * kKvLora + i];
  }
  const int d = head * kVHead + v;
#pragma unroll
  for (int r = 0; r < kDflyKvbBatchTile; ++r)
    if (r < n) {
      const float y = WaveSum(sum[r]);
      if (!lane) out[first + r][d] = y * Sigmoid(gate[first + r][d]);
    }
}

void CausalMlaBatch(const Hy4DflyBatchPass& p, const Hy4DeviceAttention& a, int layer, const double* inv_freq) {
  const auto& w = p.workspace.layout;
  const auto q = MatrixAt(p.workspace, w.query), state = MatrixAt(p.workspace, w.absorbed);
  const int heads = a.qb.logical_out / kQkHead;
  const int total_rows = p.slots * p.rows;
  DflyBatchRotateArgs rot{};
  DflyBatchPrefix prefix{};
  prefix.paging = p.paging;
  prefix.source = kSparseSource[kDraftSources[layer]];
  for (int s = 0; s < p.slots; ++s) {
    const auto& sl = p.slot[s];
    auto* local = sl.draft_kv + layer * kDflyMaxDraft;
    rot.pos[s] = sl.pos_dev;
    rot.rotary[s] = sl.rotary;
    rot.draft_rows[s] = local;
    prefix.tables[s] = sl.tables;
    prefix.pages[s] = sl.page_ids;
    prefix.selection[s] = sl.history_indices + layer * kIdxTokens;
    prefix.pos[s] = sl.pos_dev;
    prefix.draft_rows[s] = local;
  }
  Hy4DflyRotateBatchKernel<<<dim3(p.rows, p.slots), kThreads, 0, p.stream>>>(
      q, heads, MatrixAt(p.workspace, w.kv), a.kv_norm_bf16, inv_freq, rot, p.rows);
  HIP_OK(hipGetLastError());
  const int kvb_tiles = (total_rows + kDflyKvbBatchTile - 1) / kDflyKvbBatchTile;
  Hy4DflyAbsorbBatchKernel<<<dim3(kKvLora / kThreads, heads, kvb_tiles), kThreads, 0, p.stream>>>(
      Dense(a.kvb), q, total_rows, state);
  HIP_OK(hipGetLastError());
  const auto attend = [&]<Hy4KvTier Tier>() {
    Hy4DflyCausalMlaBatchKernel<Tier><<<dim3(heads, p.rows, p.slots), kThreads, 0, p.stream>>>(
        prefix, q, state, a.sinks, p.rows);
  };
  switch (p.paging.tier) {
    case Hy4KvTier::kBf16: attend.template operator()<Hy4KvTier::kBf16>(); break;
    case Hy4KvTier::kFp8Latent: attend.template operator()<Hy4KvTier::kFp8Latent>(); break;
    case Hy4KvTier::kQ8Latent: attend.template operator()<Hy4KvTier::kQ8Latent>(); break;
    default: throw std::invalid_argument("Hy4.1: invalid draft KV tier");
  }
  HIP_OK(hipGetLastError());
  Hy4DflyValueBatchKernel<<<dim3(kVHead / kWaves, heads, kvb_tiles), kThreads, 0, p.stream>>>(
      Dense(a.kvb), state, MatrixAt(p.workspace, w.gate), total_rows, MatrixAt(p.workspace, w.attention));
  HIP_OK(hipGetLastError());
}

// Sixteen lanes own one vocabulary row and add rank-128 corrections across up
// to four slots per pass using 4 x 128-float LDS rank vectors (2048 B).
__global__ void __launch_bounds__(kThreads)
Hy4DflyOutProjAddBatchKernel(const uint16_t* weights, bool bf16, DflyRows low, Hy4DeviceVector scales,
                             int depth, int depth_stride, int slot_base, int count,
                             DflyRows draft_low, float* logits, int logits_stride) {
  static_assert(kDflyLcRank == 128 && kVocab % (kThreads / 16) == 0);
  __shared__ float r[kDflyLcBatchSlots][kDflyLcRank];
  const int tid = threadIdx.x, id = (blockIdx.x * kThreads + tid) / 16, d = (tid % 16) * 8;
  const float scale = Read(scales, depth);
  if (tid < kDflyLcRank) {
    for (int s = 0; s < count; ++s) {
      const float x = low[slot_base + s][tid] * scale;
      r[s][tid] = x;
      if (blockIdx.x == 0) draft_low[(slot_base + s) * depth_stride + depth][tid] = x;
    }
  }
  const auto w = *reinterpret_cast<const Words8*>(weights + size_t(id) * kDflyLcRank + d);
  __syncthreads();
  float sum[kDflyLcBatchSlots]{};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float wv = bf16 ? Bf16(w[i]) : Fp16ToFloat(w[i]);
#pragma unroll
    for (int s = 0; s < kDflyLcBatchSlots; ++s)
      if (s < count) sum[s] += wv * r[s][d + i];
  }
#pragma unroll
  for (int s = 0; s < kDflyLcBatchSlots; ++s) {
    if (s < count) {
      float v = sum[s];
#pragma unroll
      for (int i = 1; i < 16; i <<= 1) v += __shfl_xor(v, i);
      if (tid % 16 == 0) logits[size_t((slot_base + s) * depth_stride + depth) * logits_stride + id] += v;
    }
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyArgmaxBatchKernel(const float* logits, int logits_stride, int depth, int depth_stride, int32_t* proposals) {
  __shared__ Best wave[kWaves];
  const int row = blockIdx.x * depth_stride + depth;
  const float* src = logits + size_t(row) * logits_stride;
  Best best{-INFINITY, kVocab};
  for (int i = 4 * threadIdx.x; i < kVocab; i += 4 * kThreads) {
    const auto x = *reinterpret_cast<const float4*>(src + i);
    best.Update(x.x, i);
    best.Update(x.y, i + 1);
    best.Update(x.z, i + 2);
    best.Update(x.w, i + 3);
  }
  best.Reduce();
  if (threadIdx.x % 32 == 0) wave[threadIdx.x / 32] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < kWaves; ++i) best.Update(wave[i].value, wave[i].token);
    proposals[row] = best.token == kVocab ? 0 : best.token;
  }
}

__global__ void __launch_bounds__(kThreads)
Hy4DflyConfidenceBatchKernel(Hy4DeviceVector w, Hy4DeviceVector bias, DflyRows draft_hidden, DflyRows draft_low,
                             int depth, int depth_stride, float* results) {
  __shared__ float red[kWaves];
  const int row = blockIdx.x * depth_stride + depth;
  const float* h = draft_hidden[row];
  const float* rank = draft_low[row];
  float sum = 0.f;
  for (int i = threadIdx.x; i < kHidden; i += kThreads) sum += h[i] * Read(w, i);
  if (threadIdx.x < kDflyLcRank) sum += rank[threadIdx.x] * Read(w, kHidden + threadIdx.x);
  const float score = BlockSum<kThreads>(sum, red) + Read(bias, 0);
  if (threadIdx.x == 0) results[row] = Sigmoid(score);
}

// A packed slot gets one grid row. The first tasks copy the overwritten SWA
// rows and the twelve group tails. W1 records the post-input tail at each step.
constexpr int kRingTasks = kSwaLayers * kVerifyRows;
constexpr int kSnapshotTasks = kRingTasks + kSparseLayers;
constexpr int kPageTasks = kSparseLayers * kVerifyRows;

template<bool Restore>
__device__ __forceinline__ void TransferSnapshot(const Hy4DeviceSlot& slot, int task, int rows, int committed) {
  auto& saved = *slot.rollback;
  if (task < kRingTasks) {
    const int ring = task / kVerifyRows, r = task % kVerifyRows;
    if (r < committed || r >= rows) return;
    auto& live = slot.swa[ring * kSwaWindow + ((*slot.pos_dev + r) & (kSwaWindow - 1))];
    auto& old = saved.swa[ring][r];
    for (int d = threadIdx.x; d < kKvWidth; d += kThreads) {
      if constexpr (Restore) live[d] = old[d];
      else old[d] = live[d];
    }
  } else {
    const int source = task - kRingTasks;
    for (int d = threadIdx.x; d < (kIdxGroup - 1) * kIdxDim; d += kThreads) {
      const int row = d / kIdxDim, i = d % kIdxDim;
      auto& live = slot.tails[source][row][i];
      auto& initial = saved.initial[source][row][i];
      if constexpr (Restore) live = committed ? saved.steps[source][committed - 1][row][i] : initial;
      else initial = live;
    }
  }
}

__global__ void __launch_bounds__(kThreads) Hy4VerifySnapshotKernel(Hy4BatchPlan batch) {
  const int packed = blockIdx.y;
  TransferSnapshot<false>(batch.slot[packed], blockIdx.x, batch.row_count[packed], 0);
}

__device__ __forceinline__ void ZeroBytes(uint8_t* dst, unsigned bytes) {
  for (unsigned i = threadIdx.x; i < bytes / 4; i += kThreads) reinterpret_cast<uint32_t*>(dst)[i] = 0;
}

__device__ __forceinline__ void ClearRejected(const Hy4DeviceSlot& slot, Hy4FlashKvPaging paging,
                                              int source, int pos) {
  const auto loc = ResolveHy4FlashPagedRow(pos, Hy4FlashKvPaging::kv_rows_shift);
  const uint32_t id = slot.page_ids[loc.page_idx];
  const auto seg = Hy4FlashGpuSegment(id), page = Hy4FlashLocalPage(id);
  ZeroBytes(slot.tables->kv[source][seg] + paging.KvOffset(page, loc.row_in_page), paging.kv_row_bytes);
  // An index row exists only when this input completed a group. The compact
  // scale plane follows all sixteen keys, not each individual key.
  if ((pos + 1) % kIdxGroup) return;
  const int group = loc.row_in_page / kIdxGroup;
  auto* index = slot.tables->index[source][seg];
  ZeroBytes(index + paging.IndexKeyOffset(page, group), paging.compact_index ? kIdxDim : paging.index_row_bytes);
  if (paging.compact_index) ZeroBytes(index + paging.IndexScaleOffset(page, group), kIdxDim / 32);
}

__global__ void __launch_bounds__(kThreads)
Hy4VerifyRollbackKernel(Hy4BatchPlan batch, Hy4FlashKvPaging paging, const int32_t* committed_rows,
                        const Hy4VerifySelections* selections, DflyRows normalized) {
  const int packed = blockIdx.y, task = blockIdx.x;
  const auto& slot = batch.slot[packed];
  const int rows = batch.row_count[packed], committed = committed_rows[packed];
  if (committed < 0 || committed > rows) return;
  if (task < kSnapshotTasks) {
    TransferSnapshot<true>(slot, task, rows, committed);
    return;
  }
  const int page_task = task - kSnapshotTasks;
  if (page_task < kPageTasks) {
    const int r = page_task % kVerifyRows;
    if (r >= committed && r < rows) ClearRejected(slot, paging, page_task / kVerifyRows, *slot.pos_dev + r);
    return;
  }
  if (committed == 0) return;
  const int layer = page_task - kPageTasks;
  if (layer == kDflyLayers) {
    if (!slot.accepted_hidden) return;
    const int r = batch.CommittedRow(packed, committed);
    for (int i = threadIdx.x; i < kHidden; i += kThreads) slot.accepted_hidden[i] = normalized[r][i];
  } else if (slot.draft_indices) {
    const auto* groups = selections[packed].Committed(layer, committed);
    const int end = *slot.pos_dev + committed;
    for (int i = threadIdx.x; i < kIdxTokens; i += kThreads) {
      const int group = groups[i / kIdxGroup];
      const int token = group * kIdxGroup + i % kIdxGroup;
      slot.draft_indices[layer * kIdxTokens + i] = group >= 0 && token < end ? token : -1;
    }
  }
}

void CheckRows(const Hy4DflyPass& p) {
  if (p.rows < 1 || p.rows > kDflyMaxDraft || !p.workspace.base || !p.workspace.layout.draft_hidden.bytes)
    throw std::invalid_argument("Hy4.1: invalid draft block");
}

void CheckBatch(const Hy4DflyBatchPass& p, bool need_head = false) {
  const auto& w = p.workspace.layout;
  if (p.slots < 1 || p.slots > kMaxBatchSlots || p.rows < 1 || p.rows > kDflyMaxDraft || !p.workspace.base ||
      !w.draft_hidden.bytes || !w.draft_low.bytes || !w.draft_mlp.bytes || !w.draft_hidden.stride_bytes ||
      !w.draft_low.stride_bytes || !w.draft_mlp.stride_bytes)
    throw std::invalid_argument("Hy4.1: invalid draft batch");
  const int total = p.slots * p.rows;
  if (total > w.rows || total > w.output_rows || uint64_t(total) > w.draft_hidden.bytes / w.draft_hidden.stride_bytes ||
      uint64_t(total) > w.draft_low.bytes / w.draft_low.stride_bytes ||
      uint64_t(2 * total) > w.draft_mlp.bytes / w.draft_mlp.stride_bytes)
    throw std::invalid_argument("Hy4.1: draft batch exceeds workspace");
  if (need_head && (!p.proposals || !p.logits || (p.use_confidence && !p.confidence)))
    throw std::invalid_argument("Hy4.1: missing draft batch output buffers");
  for (int s = 0; s < p.slots; ++s) {
    const auto& sl = p.slot[s];
    if (sl.seed_id < 0 || sl.seed_id >= kVocab || !sl.accepted_hidden || !sl.history_indices || !sl.page_ids ||
        !sl.pos_dev || !sl.tables || !sl.draft_kv)
      throw std::invalid_argument("Hy4.1: invalid draft batch slot");
    for (int j = 0; j < s; ++j)
      if (sl.draft_kv == p.slot[j].draft_kv) throw std::invalid_argument("Hy4.1: duplicate draft_kv in batch");
  }
}

void CheckVerify(const Hy4Pass& p) {
  const auto& b = p.batch;
  if (b.slots < 1 || b.slots > kMaxBatchSlots || b.rows < 1 || b.rows > kMaxBatchRows)
    throw std::invalid_argument("Hy4.1: invalid verify batch");
  for (int s = 0; s < b.slots; ++s) {
    const auto& slot = b.slot[s];
    if (b.row_count[s] < 1 || b.row_count[s] > kVerifyRows || b.row_off[s] < 0 ||
        b.row_off[s] > b.rows - b.row_count[s] || !slot.rollback || !slot.pos_dev || !slot.swa || !slot.tails)
      throw std::invalid_argument("Hy4.1: invalid verify slot");
  }
}
}  // namespace

void RunHy4DflyFuse012Tu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft, const Hy4DflyPass& p) {
  CheckRows(p);
  const auto& w = p.workspace.layout;
  const auto pair = MatrixAt(p.workspace, w.streams), projection = MatrixAt(p.workspace, w.branch);
  Hy4DflyConcatNormKernel<<<2, kThreads, 0, p.stream>>>(target.embedding_bf16, p.seed_ids, p.accepted_hidden,
                                                       draft.enorm_bf16, draft.hnorm_bf16, true, pair.data);
  HIP_OK(hipGetLastError());
  Project(p, draft.eh_proj, pair, 1, projection);
  Hy4DflyFuse012Kernel<<<dim3(kHidden / kThreads, p.rows), kThreads, 0, p.stream>>>(
      target.embedding_bf16, p.seed_ids, projection.data, draft.fusion_gate[0], draft.fusion_gate[1],
      draft.fusion_gate[2], MatrixAt(p.workspace, w.draft_hidden));
  HIP_OK(hipGetLastError());
}

void RunHy4DflyLayerTu(const Hy4DeviceDflyLayer& weights, int layer, const double* inv_freq, const Hy4DflyPass& p) {
  CheckRows(p);
  if (layer < 0 || layer >= kDflyLayers) throw std::invalid_argument("Hy4.1: invalid draft layer");
  const auto& w = p.workspace.layout;
  const auto hidden = MatrixAt(p.workspace, w.draft_hidden), x = MatrixAt(p.workspace, w.normalized);
  const auto branch = MatrixAt(p.workspace, w.branch), q = MatrixAt(p.workspace, w.q_latent);
  const auto& a = weights.attention;
  Normalize(p, hidden, a.input_norm_bf16, x);
  Project(p, a.qa, x, p.rows, q);
  Normalize<kQLora>(p, q, a.q_norm_bf16, q);
  Project(p, a.qb, q, p.rows, MatrixAt(p.workspace, w.query));
  Project(p, a.kva, x, p.rows, MatrixAt(p.workspace, w.kv));
  Project(p, a.gate, x, p.rows, MatrixAt(p.workspace, w.gate));
  CausalMla(p, a, layer, inv_freq);
  Project(p, a.output, MatrixAt(p.workspace, w.attention), p.rows, branch);
  Normalize(p, branch, a.post_norm_bf16, hidden, true);
  Normalize(p, hidden, weights.mlp_norm_bf16, x);
  FeedForward(p, weights.mlp, x, p.rows, branch);
  Hy4DflyResidualKernel<<<dim3(kHidden / kThreads, p.rows), kThreads, 0, p.stream>>>(hidden, branch);
  HIP_OK(hipGetLastError());
}

void RunHy4DflyLogitCorrectionTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft,
                                 int slot, const Hy4DflyPass& p) {
  CheckRows(p);
  if (slot < 0 || slot >= p.rows) throw std::invalid_argument("Hy4.1: invalid correction slot");
  const auto& w = p.workspace.layout;
  const auto pair = MatrixAt(p.workspace, w.streams), low = MatrixAt(p.workspace, w.branch);
  const auto* h = MatrixAt(p.workspace, w.draft_hidden)[slot];
  const auto* previous = slot ? p.proposals + slot - 1 : p.seed_ids;
  Hy4DflyConcatNormKernel<<<2, kThreads, 0, p.stream>>>(target.embedding_bf16, previous, h, draft.embed_norm_bf16,
                                                       draft.hidden_norm_bf16, false, pair.data);
  HIP_OK(hipGetLastError());
  FeedForward(p, draft.correction, pair, 1, low);
  const auto& out = draft.out_proj;
  float* logits = p.logits + slot * (w.logits.stride_bytes / sizeof(float));
  float* rank = MatrixAt(p.workspace, w.draft_low)[slot];
  Hy4DflyOutProjAddKernel<<<kVocab / (kThreads / 16), kThreads, 0, p.stream>>>(
      out.weight_bf16 ? out.weight_bf16 : out.weight_f16, bool(out.weight_bf16), low.data,
      draft.slot_scale, slot, rank, logits);
  HIP_OK(hipGetLastError());
  Hy4DflyArgmaxKernel<<<1, kThreads, 0, p.stream>>>(logits, p.proposals + slot);
  HIP_OK(hipGetLastError());
  if (p.use_confidence && !p.exact_mode && !NumericsExact()) {
    Hy4DflyConfidenceKernel<<<1, kThreads, 0, p.stream>>>(Dense(draft.confidence), draft.confidence_bias,
                                                         h, rank, p.confidence + slot);
    HIP_OK(hipGetLastError());
  }
}

void RunHy4DflyProposeTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft, const Hy4DflyPass& p) {
  RunHy4DflyFuse012Tu(target, draft, p);
  for (int layer = 0; layer < kDflyLayers; ++layer)
    RunHy4DflyLayerTu(draft.layers[layer], layer, target.inv_freq_sparse, p);
  const auto hidden = MatrixAt(p.workspace, p.workspace.layout.draft_hidden);
  Normalize(p, hidden, draft.final_norm_bf16, hidden);
  // The correction can promote any token. Compute the full head once, without a shortlist.
  Project(p, target.lm_head, hidden, p.rows, {p.logits, int(p.workspace.layout.logits.stride_bytes / sizeof(float))});
  for (int i = 0; i < p.rows; ++i) RunHy4DflyLogitCorrectionTu(target, draft, i, p);
}

void RunHy4DflyFuse012BatchTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft,
                              const Hy4DflyBatchPass& p) {
  CheckBatch(p);
  const auto& w = p.workspace.layout;
  const auto pair = MatrixAt(p.workspace, w.streams), projection = MatrixAt(p.workspace, w.branch);
  DflyBatchFusionArgs fusion{};
  DflyBatchSeeds seeds{};
  for (int s = 0; s < p.slots; ++s) {
    fusion.seed_id[s] = p.slot[s].seed_id;
    fusion.accepted_hidden[s] = p.slot[s].accepted_hidden;
    seeds.seed_id[s] = p.slot[s].seed_id;
  }
  Hy4DflyConcatNormFusionBatchKernel<<<dim3(2, p.slots), kThreads, 0, p.stream>>>(
      target.embedding_bf16, fusion, draft.enorm_bf16, draft.hnorm_bf16, pair);
  HIP_OK(hipGetLastError());
  ProjectRows(p.workspace, p.exact_mode, p.stream, draft.eh_proj, pair, p.slots, projection);
  Hy4DflyFuse012BatchKernel<<<dim3(kHidden / kThreads, p.rows, p.slots), kThreads, 0, p.stream>>>(
      target.embedding_bf16, seeds, projection, draft.fusion_gate[0], draft.fusion_gate[1], draft.fusion_gate[2],
      p.rows, MatrixAt(p.workspace, w.draft_hidden));
  HIP_OK(hipGetLastError());
}

void RunHy4DflyLayerBatchTu(const Hy4DeviceDflyLayer& weights, int layer, const double* inv_freq,
                            const Hy4DflyBatchPass& p) {
  CheckBatch(p);
  if (layer < 0 || layer >= kDflyLayers) throw std::invalid_argument("Hy4.1: invalid draft layer");
  const auto& w = p.workspace.layout;
  const int total = p.slots * p.rows;
  const auto hidden = MatrixAt(p.workspace, w.draft_hidden), x = MatrixAt(p.workspace, w.normalized);
  const auto branch = MatrixAt(p.workspace, w.branch), q = MatrixAt(p.workspace, w.q_latent);
  const auto& a = weights.attention;
  NormalizeRows(p.stream, total, hidden, a.input_norm_bf16, x);
  ProjectRows(p.workspace, p.exact_mode, p.stream, a.qa, x, total, q);
  NormalizeRows<kQLora>(p.stream, total, q, a.q_norm_bf16, q);
  ProjectRows(p.workspace, p.exact_mode, p.stream, a.qb, q, total, MatrixAt(p.workspace, w.query));
  ProjectRows(p.workspace, p.exact_mode, p.stream, a.kva, x, total, MatrixAt(p.workspace, w.kv));
  ProjectRows(p.workspace, p.exact_mode, p.stream, a.gate, x, total, MatrixAt(p.workspace, w.gate));
  CausalMlaBatch(p, a, layer, inv_freq);
  ProjectRows(p.workspace, p.exact_mode, p.stream, a.output, MatrixAt(p.workspace, w.attention), total, branch);
  NormalizeRows(p.stream, total, branch, a.post_norm_bf16, hidden, true);
  NormalizeRows(p.stream, total, hidden, weights.mlp_norm_bf16, x);
  FeedForwardRows(p.workspace, p.exact_mode, p.stream, weights.mlp, x, total, branch);
  Hy4DflyResidualKernel<<<dim3(kHidden / kThreads, total), kThreads, 0, p.stream>>>(hidden, branch);
  HIP_OK(hipGetLastError());
}

void RunHy4DflyLogitCorrectionBatchTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft,
                                      int depth, const Hy4DflyBatchPass& p) {
  CheckBatch(p, true);
  if (depth < 0 || depth >= p.rows) throw std::invalid_argument("Hy4.1: invalid correction depth");
  const auto& w = p.workspace.layout;
  const auto pair = MatrixAt(p.workspace, w.streams), low = MatrixAt(p.workspace, w.branch);
  const auto hidden = MatrixAt(p.workspace, w.draft_hidden), draft_low = MatrixAt(p.workspace, w.draft_low);
  DflyBatchSeeds seeds{};
  for (int s = 0; s < p.slots; ++s) seeds.seed_id[s] = p.slot[s].seed_id;
  Hy4DflyConcatNormLcBatchKernel<<<dim3(2, p.slots), kThreads, 0, p.stream>>>(
      target.embedding_bf16, seeds, p.proposals, hidden, depth, p.rows,
      draft.embed_norm_bf16, draft.hidden_norm_bf16, pair);
  HIP_OK(hipGetLastError());
  FeedForwardRows(p.workspace, p.exact_mode, p.stream, draft.correction, pair, p.slots, low);
  const auto& out = draft.out_proj;
  const int logits_stride = int(w.logits.stride_bytes / sizeof(float));
  for (int s0 = 0; s0 < p.slots; s0 += kDflyLcBatchSlots) {
    const int count = std::min(kDflyLcBatchSlots, p.slots - s0);
    Hy4DflyOutProjAddBatchKernel<<<kVocab / (kThreads / 16), kThreads, 0, p.stream>>>(
        out.weight_bf16 ? out.weight_bf16 : out.weight_f16, bool(out.weight_bf16), low,
        draft.slot_scale, depth, p.rows, s0, count, draft_low, p.logits, logits_stride);
    HIP_OK(hipGetLastError());
  }
  Hy4DflyArgmaxBatchKernel<<<p.slots, kThreads, 0, p.stream>>>(p.logits, logits_stride, depth, p.rows, p.proposals);
  HIP_OK(hipGetLastError());
  if (p.use_confidence && !p.exact_mode && !NumericsExact()) {
    Hy4DflyConfidenceBatchKernel<<<p.slots, kThreads, 0, p.stream>>>(
        Dense(draft.confidence), draft.confidence_bias, hidden, draft_low, depth, p.rows, p.confidence);
    HIP_OK(hipGetLastError());
  }
}

void RunHy4DflyProposeBatchTu(const Hy4DeviceWeights& target, const Hy4DeviceDflyWeights& draft,
                              const Hy4DflyBatchPass& p) {
  CheckBatch(p, true);
  RunHy4DflyFuse012BatchTu(target, draft, p);
  for (int layer = 0; layer < kDflyLayers; ++layer)
    RunHy4DflyLayerBatchTu(draft.layers[layer], layer, target.inv_freq_sparse, p);
  const int total = p.slots * p.rows;
  const auto hidden = MatrixAt(p.workspace, p.workspace.layout.draft_hidden);
  NormalizeRows(p.stream, total, hidden, draft.final_norm_bf16, hidden);
  const int logits_stride = int(p.workspace.layout.logits.stride_bytes / sizeof(float));
  ProjectRows(p.workspace, p.exact_mode, p.stream, target.lm_head, hidden, total, {p.logits, logits_stride});
  for (int depth = 0; depth < p.rows; ++depth) RunHy4DflyLogitCorrectionBatchTu(target, draft, depth, p);
}

void RunHy4VerifySnapshotTu(const Hy4Pass& p) {
  CheckVerify(p);
  Hy4VerifySnapshotKernel<<<dim3(kSnapshotTasks, p.batch.slots), kThreads, 0, p.stream>>>(p.batch);
  HIP_OK(hipGetLastError());
}

void RunHy4VerifyRollbackTu(const Hy4Pass& p, const int32_t* committed_rows) {
  CheckVerify(p);
  const auto& w = p.workspace.layout;
  for (int s = 0; s < p.batch.slots; ++s) {
    const auto& slot = p.batch.slot[s];
    if (!committed_rows || !slot.tables || !slot.page_ids ||
        (slot.draft_indices && (!p.workspace.base || w.verify_groups.bytes < (s + 1) * sizeof(Hy4VerifySelections))) ||
        (slot.accepted_hidden && (!p.workspace.base || w.rows < p.batch.rows)))
      throw std::invalid_argument("Hy4.1: invalid rollback buffers");
  }
  const auto* selections = p.workspace.base ?
      reinterpret_cast<const Hy4VerifySelections*>(p.workspace.base + w.verify_groups.offset) : nullptr;
  const auto normalized = p.workspace.base ? MatrixAt(p.workspace, w.normalized) : DflyRows{};
  const dim3 grid(kSnapshotTasks + kPageTasks + kDflyLayers + 1, p.batch.slots);
  Hy4VerifyRollbackKernel<<<grid, kThreads, 0, p.stream>>>(p.batch, p.paging, committed_rows, selections, normalized);
  HIP_OK(hipGetLastError());
}

}  // namespace crucible::hy4flash
