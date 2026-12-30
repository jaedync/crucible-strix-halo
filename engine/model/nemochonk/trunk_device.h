// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "trunk_pack.h"
#include "kernels/decode.h"
#include "trunk_panel.h"
#include "../../exl3/lin_fused.h"
#include <array>
#include <list>

namespace crucible::nemochonk::trunk {
// Decode partials and packed WMMA inputs have disjoint lifetimes for prefill,
// and sit at disjoint offsets inside kWorkspace for single-pass R=9..32 split WMMA.
// Counters stay separate and return to zero after the last block of each group.
inline constexpr int kPanelRows = 512;
inline constexpr int kDecodeSplitRows = 32;
inline constexpr size_t kCounters = Aligned(sizeof(unsigned) * (kGdpStride / 128));
inline constexpr size_t kWorkspace = kPanelRows * kDenseWidth * sizeof(__half);
inline constexpr size_t kSplitXhBytes = Aligned(4ULL * kDecodeSplitRows * kWidth * sizeof(__half));
inline constexpr size_t kScratch = kCounters + kWorkspace;
static_assert(size_t(kDecodeSplitRows) * kDenseWidth * sizeof(__half) <= kSplitXhBytes);
static_assert(kGdpStride >= kDenseWidth &&
              kSplitXhBytes + size_t(kDecodeSplitRows) * kGdpSplits * kGdpStride * sizeof(float) <= kWorkspace);

inline uint64_t Reservation(uint64_t stock, const Pack& pack) {
  Require(stock >= pack.Displaced(), "invalid trunk reservation");
  return stock - pack.Displaced() + pack.Resident() + kScratch;
}

struct Store {
  float *out, *key, *value;
  int stride;
  __device__ void operator()(int r, int c, float x) const {
    // Match the BF16 projection boundary before the activation or residual update.
    const float y = kernels::format::Expand(kernels::format::Bfloat(x));
    if (!key) out[size_t(r) * size_t(stride) + c] = y;
    else if (c < 4096) out[size_t(r) * 4096 + c] = y;
    else if (c < 4352) key[size_t(r) * 256 + c - 4096] = y;
    else value[size_t(r) * 256 + c - 4352] = y;
  }
};

inline void Project(LinJob j, const float* input, float* out, int rows, int stride = 0,
                    float* key = nullptr, float* value = nullptr, bool decode = false,
                    hipStream_t stream = nullptr) {
  if (!stride) stride = j.O;
  const int max_panel = decode ? kDecodeSplitRows : kPanelRows;
  for (int first = 0; first < rows; first += j.R) {
    j.src = input + size_t(first) * size_t(j.I);
    j.R = std::min(max_panel, rows - first);
    Store store{out + size_t(first) * size_t(stride),
                key ? key + size_t(first) * 256 : nullptr,
                value ? value + size_t(first) * 256 : nullptr, stride};
    lin_fused::Apply(j, store, stream, !decode);
  }
}

// The side stream owns the sidecar workspace. The two event edges also
// order reuse of the default stream's aliased activation buffers.
class Overlap {
  struct Events {
    hipEvent_t ready = nullptr, done = nullptr;
    ~Events() {
      if (ready) HIP_OK_CLEANUP(hipEventDestroy(ready));
      if (done) HIP_OK_CLEANUP(hipEventDestroy(done));
    }
  };
  // HIP forbids recording an event again while it is pending. Recording one
  // join event on the default stream after the final wait of a FIFO batch
  // covers both streams for every pair in that batch.
  static constexpr size_t kBatch = 16;
  struct Batch {
    std::array<Events, kBatch> items;
    hipEvent_t joined = nullptr;
    ~Batch() {
      if (joined) HIP_OK_CLEANUP(hipEventDestroy(joined));
    }
  };
  std::list<Batch> batches_;
  size_t next_ = kBatch;
  hipStream_t stream_ = nullptr;

  bool Reusable() const {
    if (batches_.empty() || !batches_.front().joined) return false;
    const auto status = hipEventQuery(batches_.front().joined);
    if (status == hipErrorNotReady) {
      // Do not attribute the expected query result to the next launch.
      const auto last = hipGetLastError();
      if (last != hipErrorNotReady) HIP_OK(last);
      return false;
    }
    HIP_OK(status);
    return true;
  }

  Events& Acquire() {
    if (next_ == kBatch) {
      if (Reusable()) batches_.splice(batches_.end(), batches_, batches_.begin());
      else batches_.emplace_back();
      next_ = 0;
    }
    auto& e = batches_.back().items[next_];
    if (!e.ready) HIP_OK(hipEventCreateWithFlags(&e.ready, hipEventDisableTiming));
    if (!e.done) HIP_OK(hipEventCreateWithFlags(&e.done, hipEventDisableTiming));
    ++next_;
    return e;
  }
 public:
  Overlap() = default;
  Overlap(const Overlap&) = delete;
  Overlap& operator=(const Overlap&) = delete;
  ~Overlap() {
    if (stream_) {
      HIP_OK_CLEANUP(hipStreamSynchronize(stream_));
      HIP_OK_CLEANUP(hipStreamSynchronize(nullptr));
      HIP_OK_CLEANUP(hipStreamDestroy(stream_));
    }
  }

  template<class Side, class Main>
  void Run(Side side, Main main) {
    if (!stream_) HIP_OK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    auto& e = Acquire();
    try {
      HIP_OK(hipEventRecord(e.ready, nullptr));
      HIP_OK(hipStreamWaitEvent(stream_, e.ready, 0));
      side(stream_);
      HIP_OK(hipEventRecord(e.done, stream_));
      main();
      HIP_OK(hipStreamWaitEvent(nullptr, e.done, 0));
      if (next_ == kBatch) {
        auto& joined = batches_.back().joined;
        if (!joined) HIP_OK(hipEventCreateWithFlags(&joined, hipEventDisableTiming));
        HIP_OK(hipEventRecord(joined, nullptr));
      }
    } catch (...) {
      // A failed launch must not leave a writer racing the next request.
      HIP_OK_CLEANUP(hipStreamSynchronize(stream_));
      HIP_OK_CLEANUP(hipStreamSynchronize(nullptr));
      next_ = 0;
      throw;
    }
  }
  template<class Side> void Run(Side side) { side(nullptr); }

  template<class Main>
  void WithProjection(const LinJob* job, const float* input, float* out, int rows, Main main) {
    if (!job) return main();
    Run([&](hipStream_t stream) { Project(*job, input, out, rows, 0, nullptr, nullptr, true, stream); }, main);
  }
};

struct StoreActivated {
  float* out;
  __device__ void Store4(int row, int col, const float (&v)[4]) const {
    // Four consecutive outputs per lane form one MX group in eight lanes.
    uint16_t raw[4];
    int peak = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      raw[i] = kernels::linear::InputBits<true>(kernels::format::Bfloat(v[i]), false);
      peak = max(peak, raw[i] & 0x7fff);
    }
#pragma unroll
    for (int d = 4; d; d /= 2) peak = max(peak, __shfl_xor(peak, d, 8));
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[row * kDenseWidth + col + i] = kernels::format::Expand(kernels::linear::PrepareAtPeak(raw[i], peak));
  }
};

inline void ProjectActivated(LinJob j, const float* input, float* out, int rows, hipStream_t stream) {
  Require(j.K == 5 && j.I == kWidth && j.O == kDenseWidth && j.S == 3, "invalid dense sidecar");
  for (int first = 0; first < rows; first += kDecodeSplitRows) {
    j.src = input + size_t(first) * kWidth;
    j.R = std::min(kDecodeSplitRows, rows - first);
    lin_fused::Apply(j, StoreActivated{out + size_t(first) * kDenseWidth}, stream, false);
  }
}

struct GdpMatrix {
  const uint32_t* tiles;
  const __half *suh, *svh;
};

// Use whole blocks for each [matrix,split,group,part]. The K4 and K5
// branches share LDS, but each matrix keeps its original FrontTile stride.
template<int R, class Extra>
__global__ void __launch_bounds__(32 * lin_fused::kWaves<R>) FrontDecodeGdp(
    GdpMatrix q, GdpMatrix k, GdpMatrix v, GdpMatrix gate, const float* input,
    float* dst, float* partial, unsigned* done, Extra extra) {
  constexpr int waves = lin_fused::kWaves<R>, parts = kFrontCols / waves;
  if constexpr (!std::is_same_v<Extra, std::nullptr_t>) {
    constexpr int blocks = kGdpSplits * kGdpStride / (16 * waves);
    if (blockIdx.x >= unsigned(blocks)) return extra((blockIdx.x - blocks) * waves + threadIdx.x / 32);
  }
  __shared__ __attribute__((aligned(16))) uint32_t weight[waves * lin_fused::kWords<5>];
  extern __shared__ __attribute__((aligned(16))) uint32_t xs[];
  const auto [start, width, local] = GdpSlice(blockIdx.x / parts);
  const bool key = start == kGdpKey;
  const auto w = start == 0 ? q : key ? k : start == kGdpValue ? v : gate;
  const LinJob j{w.tiles, w.suh, w.svh, input, nullptr, partial + start * kGdpSplits * R,
                 nullptr, nullptr, done + start / 128, 0, kWidth, width, key ? 4 : 5,
                 kGdpSplits, R, kWidth, kGdpStride, kEpiStore};
  Store store{dst + start, nullptr, nullptr, kGdpStride};
  if (key) lin_fused::DecodeBlock<4, R, true>(j, store, local, weight, xs);
  else lin_fused::DecodeBlock<5, R, true>(j, store, local, weight, xs);
}

// Read shared GDP input once across all four scale vectors for batched split-K WMMA (R in [9..32]).
static __global__ void __launch_bounds__(256) PackGdpSplit(
    GdpMatrix q, GdpMatrix k, GdpMatrix v, GdpMatrix gate,
    const float* __restrict__ input, __half* __restrict__ packed, int rows) {
  const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int row = int(blockIdx.y) * 8 + wave;
  if (row >= rows) return;
  const int c = int(blockIdx.x) * 128 + lane * 4;
  const float4 v4 = *reinterpret_cast<const float4*>(input + size_t(row) * kWidth + c);
  const float s[4] = {v4.x, v4.y, v4.z, v4.w};
  const GdpMatrix mats[4] = {q, k, v, gate};
  const size_t mat_elems = size_t(rows) * kWidth;
  const size_t dst_off = PackedIndex(row, c, rows);
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    __half s_in[4];
    LinScaleLane(mats[m].suh, c, s_in);
    float out[4];
    LinInLane<false, true>(s, s_in, out);
    __half* dst = packed + size_t(m) * mat_elems + dst_off;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = __float2half(out[i] * kHadNorm);
  }
}

template<int RM>
__global__ void __launch_bounds__(256) FrontWmmaSplitGdp(
    GdpMatrix q, GdpMatrix k, GdpMatrix v, GdpMatrix gate, const __half* packed,
    float* dst, float* partial, unsigned* done, int rows) {
  __shared__ __attribute__((aligned(16))) uint32_t w_chunk[8 * std::max(lin_fused::kWords<5>, lin_fused::kVectorWords)];
  __shared__ __attribute__((aligned(16))) uint32_t b_stage[8 * kGemmWaveWords];
  __shared__ uint32_t last;
  const auto [start, width, local] = GdpSlice(blockIdx.x);
  const bool key = start == kGdpKey;
  const int index = start == 0 ? 0 : key ? 1 : start == kGdpValue ? 2 : 3;
  const auto w = index == 0 ? q : index == 1 ? k : index == 2 ? v : gate;
  const LinJob j{w.tiles, w.suh, w.svh, nullptr,
                 const_cast<__half*>(packed) + size_t(index) * size_t(rows) * kWidth,
                 partial + size_t(start) * size_t(kGdpSplits) * size_t(rows),
                 nullptr, nullptr, done + start / 128, 0, kWidth, width, key ? 4 : 5,
                 kGdpSplits, rows, kWidth, kGdpStride, kEpiStore};
  const Store store{dst + start, nullptr, nullptr, kGdpStride};
  if (key) lin_fused::FrontWmmaSplitBlock<4, RM>(j, store, local, w_chunk, b_stage, &last);
  else lin_fused::FrontWmmaSplitBlock<5, RM>(j, store, local, w_chunk, b_stage, &last);
}

// The four prompt projections have independent inputs and outputs. One grid
// keeps the GPU full. Four launches of 12 to 72 blocks leave most of it idle.
static __global__ void PackGdp(GdpMatrix q, GdpMatrix k, GdpMatrix v, GdpMatrix gate, const float* input,
                               __half* packed, int rows) {
  const GdpMatrix m = blockIdx.z == 0 ? q : blockIdx.z == 1 ? k : blockIdx.z == 2 ? v : gate;
  LinJob j{};
  j.src = input;
  j.suh = m.suh;
  j.xh = packed + size_t(blockIdx.z) * size_t(rows) * kWidth;
  j.lds = kWidth;
  j.R = rows;
  lin_fused::PackRow(j);
}

template<int Fragments>
__global__ void __launch_bounds__(256) FrontPrefillGdp(GdpMatrix q, GdpMatrix k, GdpMatrix v, GdpMatrix gate,
                                                      __half* packed, float* dst, int rows) {
  __shared__ float stage[lin_fused::kPrefillStage];
  const auto [start, width, local] = GdpSlice(blockIdx.x * kGdpSplits);
  const bool key = start == kGdpKey;
  const int index = start == 0 ? 0 : key ? 1 : start == kGdpValue ? 2 : 3;
  const auto w = index == 0 ? q : index == 1 ? k : index == 2 ? v : gate;
  const LinJob j{w.tiles, w.suh, w.svh, nullptr, packed + size_t(index) * size_t(rows) * kWidth, nullptr,
                 nullptr, nullptr, nullptr, 0, kWidth, width, key ? 4 : 5,
                 kGdpSplits, rows, kWidth, kGdpStride, kEpiStore};
  const Store store{dst + start, nullptr, nullptr, kGdpStride};
  const int first = 16 * Fragments * blockIdx.y;
  if (key) lin_fused::PrefillBlock<4, Fragments>(j, store, local / kGdpSplits, first, stage);
  else lin_fused::PrefillBlock<5, Fragments>(j, store, local / kGdpSplits, first, stage);
}

struct GdpInput {
  const LinJob *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr;

  template<int R, class Extra = std::nullptr_t>
  void Launch(const float* input, float* dst, hipStream_t stream, Extra extra = nullptr) const {
    constexpr int waves = lin_fused::kWaves<R>;
    int blocks = kGdpSplits * kGdpStride / (16 * waves);
    if constexpr (!std::is_same_v<Extra, std::nullptr_t>) {
      static_assert(R == 1);
      Require(extra.Waves() % waves == 0, "incomplete GDP auxiliary block");
      blocks += extra.Waves() / waves;
    }
    constexpr size_t lds = R * (kWidth / kGdpSplits) * sizeof(__half);
    auto matrix = [](const LinJob* j) { return GdpMatrix{j->tiles, j->suh, j->svh}; };
    FrontDecodeGdp<R><<<blocks, 32 * waves, lds, stream>>>(
        matrix(q), matrix(k), matrix(v), matrix(gate), input, dst, q->partial, q->done, extra);
    HIP_OK(hipGetLastError());
  }

  template<int R = 1>
  void Decode(const float* input, float* dst, int rows, hipStream_t stream) const {
    if (rows == R) return Launch<R>(input, dst, stream);
    if constexpr (R < 8) Decode<R + 1>(input, dst, rows, stream);
  }

  // The four matrices have independent input scales. Keep the common
  // row stride so the scan can read their outputs without a copy.
  template<class Input>
  void Panels(const Input* x, float* dst, int rows, bool compact, uint16_t* packed, uint16_t* tile) const {
    namespace g = kernels::g64;
    const g::TrunkScales<4> scales{{q->suh, k->suh, v->suh, gate->suh}};
    const dim3 grid(kWidth / 128, g::PanelRows(rows) / 16);
    g::PackTrunk<false><<<grid, 256>>>(x, scales, reinterpret_cast<U32x4*>(packed), kWidth, rows, nullptr);
    HIP_OK(hipGetLastError());
    for (auto [job, first] : {std::pair{q, 0}, {k, kGdpKey}, {v, kGdpValue}, {gate, kGdpGate}}) {
      if (compact) {
        auto* y = reinterpret_cast<uint16_t*>(dst) + first;
        HIP_OK(g::MultiplyTrunk(*job, y, rows, packed, tile, kGdpStride));
      } else HIP_OK(g::MultiplyTrunk(*job, dst + first, rows, packed, tile, kGdpStride));
      packed += g::PanelRows(rows) * kWidth;
    }
  }

  void ProjectInto(const float* input, float* dst, int rows, bool decode = false,
                   hipStream_t stream = nullptr) const {
    auto matrix = [](const LinJob* j) { return GdpMatrix{j->tiles, j->suh, j->svh}; };
    if (decode) {
      for (int first = 0; first < rows; first += kDecodeSplitRows) {
        const int count = std::min(kDecodeSplitRows, rows - first);
        const float* src = input + size_t(first) * kWidth;
        float* out = dst + size_t(first) * kGdpStride;
        if (count <= 8) {
          Decode(src, out, count, stream);
        } else {
          Require(q->xh && q->partial && q->done, "invalid GDP split scratch");
          PackGdpSplit<<<dim3(kWidth / 128, (count + 7) / 8), 256, 0, stream>>>(
              matrix(q), matrix(k), matrix(v), matrix(gate), src, q->xh, count);
          HIP_OK(hipGetLastError());
          constexpr int blocks = kGdpSplits * (kGdpStride / 128);
          if (count <= 16)
            FrontWmmaSplitGdp<1><<<blocks, 256, 0, stream>>>(
                matrix(q), matrix(k), matrix(v), matrix(gate), q->xh, out, q->partial, q->done, count);
          else
            FrontWmmaSplitGdp<2><<<blocks, 256, 0, stream>>>(
                matrix(q), matrix(k), matrix(v), matrix(gate), q->xh, out, q->partial, q->done, count);
          HIP_OK(hipGetLastError());
        }
      }
      return;
    }
    static_assert(4 * kWidth <= kDenseWidth);
    for (int first = 0; first < rows; first += kPanelRows) {
      const int count = std::min(kPanelRows, rows - first);
      const float* src = input + size_t(first) * kWidth;
      float* out = dst + size_t(first) * kGdpStride;
      PackGdp<<<dim3(kWidth / 128, count, 4), 32, 0, stream>>>(matrix(q), matrix(k), matrix(v), matrix(gate), src, q->xh, count);
      HIP_OK(hipGetLastError());
      const int tile = lin_fused::PrefillRows(count);
      const dim3 grid(kGdpStride / 128, (count + tile - 1) / tile);
      auto launch = [&]<int Fragments>() {
        FrontPrefillGdp<Fragments><<<grid, 256, 0, stream>>>(matrix(q), matrix(k), matrix(v), matrix(gate), q->xh, out, count);
      };
      if (tile == 128) launch.template operator()<8>();
      else if (tile == 64) launch.template operator()<4>();
      else launch.template operator()<2>();
      HIP_OK(hipGetLastError());
    }
  }
};

template<class Storage> class Sidecar {
  Storage arena_, scratch_;
  std::unordered_map<std::string, LinJob> jobs_;
  std::string digest_;
 public:
  const std::string& Digest() const { return digest_; }
  const LinJob* Find(const std::string& name) const {
    if (jobs_.empty()) return nullptr;
    auto it = jobs_.find(name);
    return it == jobs_.end() ? nullptr : &it->second;
  }
  void Load(const std::string& dir, const std::string& root, Layout& schema) {
    const Pack pack;
    const auto expected = pack.ValidateIndex(ReadText(dir + "/" + kIndex));
    File file(dir + "/" + kFile);
    pack.ValidateFile(file);
    VerifyBase(root);
    arena_.Allocate(pack.Resident());
    scratch_.Allocate(kScratch);
    scratch_.Zero(kCounters);
    auto* dst = arena_.Data();
    pack.Upload(file, expected, [&](const Field& field, const void* data) {
      Storage::Upload(dst + field.offset, data, field.bytes);
    });
    auto* work = scratch_.Data() + kCounters;
    for (size_t i = 0; i < pack.matrices.size(); ++i) {
      const auto& m = pack.matrices[i];
      const auto* fields = &pack.tensors[3 * i];
      Require(m.in <= kDenseWidth && m.out <= kDenseWidth &&
              kSplitXhBytes + size_t(kDecodeSplitRows) * m.splits * m.out * sizeof(float) <= kWorkspace,
              "invalid trunk scratch size");
      LinJob job{reinterpret_cast<const uint32_t*>(dst + fields[0].offset),
                 reinterpret_cast<const __half*>(dst + fields[1].offset),
                 reinterpret_cast<const __half*>(dst + fields[2].offset),
                 nullptr, reinterpret_cast<__half*>(work),
                 reinterpret_cast<float*>(work + kSplitXhBytes), nullptr, nullptr,
                 reinterpret_cast<unsigned*>(scratch_.Data()), 0, m.in, m.out, fields[0].code, m.splits,
                 1, m.in, m.out, kEpiStore};
      Require(jobs_.emplace(m.prefix, job).second, "duplicate trunk projection");
      for (const auto& src : m.sources) {
        schema.at(src + ".weight").resident = false;
        auto scale = schema.find(src + ".qscale_weight");
        if (scale != schema.end()) scale->second.resident = false;
      }
    }
    digest_ = expected;
  }
};
}  // namespace crucible::nemochonk::trunk
