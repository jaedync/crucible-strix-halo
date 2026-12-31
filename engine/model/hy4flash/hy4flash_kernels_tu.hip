// All target launches live in this non-RDC TU. Other plugin objects see
// only the host declarations and pass device addresses on the caller's stream.
#define MODULAR_SKIP_SHARED_GLOBALS 1
#include "gpu_slice1_kernels.h"
#include "decode_graph.h"
#include "indexer.h"
#include "mla_flash.h"

namespace crucible::hy4flash {
using namespace compute;

namespace {
void DenseLinear(Hy4DeviceLinear w, const float* x, int rows, int stride, float* y, int out_stride,
                 Hy4LinearScratch scratch, bool exact, bool force_gemv, Hy4Stream stream) {
  if (int(w.weight_f16 != nullptr) + int(w.weight_bf16 != nullptr) + int(w.weight_f32 != nullptr) != 1)
    throw std::invalid_argument("Hy4.1: select one dense weight format");
  const auto* weights = w.weight_f16 ? w.weight_f16 : w.weight_bf16;
  const bool tiled = !exact && weights && !(w.in_dim % 16) && !(uintptr_t(weights) % 32);
  if (tiled && !force_gemv && rows >= 16 &&
      (w.weight_bf16 || (scratch.partial && scratch.partial != x && scratch.partial != y &&
                         scratch.partial_bytes >= rows * sizeof(float)))) {
    const bool narrow = w.logical_out <= 32;
    const dim3 grid(narrow ? 1 : (w.logical_out + 63) / 64, (rows + 15) / 16);
    if (w.weight_bf16) {
      auto kernel = narrow ? Hy4DensePrefillKernel<true, false, 2> : Hy4DensePrefillKernel<true>;
      kernel<<<grid, 128, 0, stream>>>(w, x, rows, stride, y, out_stride, nullptr);
    } else {
      Hy4DenseScaleKernel<<<rows, 256, 0, stream>>>(x, stride, w.in_dim, scratch.partial);
      auto kernel = w.in_dim == kHidden && w.logical_out == kExperts ? Hy4DensePrefillKernel<false, true>
                    : narrow ? Hy4DensePrefillKernel<false, false, 2> : Hy4DensePrefillKernel<false>;
      kernel<<<grid, 128, 0, stream>>>(w, x, rows, stride, y, out_stride, scratch.partial);
    }
  } else if (!exact && w.in_dim >= 1024 && w.in_dim % 4 == 0 && (w.weight_f32 || w.logical_out <= 128)) {
    auto column = w.weight_f32 ? Hy4DenseColumnGemvKernel<true> : Hy4DenseColumnGemvKernel<false>;
    column<<<dim3(w.logical_out, rows), 256, 0, stream>>>(w, x, stride, y, out_stride);
  } else if (tiled) {
    const int blocks = (w.logical_out + 7) / 8;
    if (rows == 1) Hy4RouterF16GemvKernel<1><<<blocks, 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    else if (rows <= 4) Hy4RouterF16GemvKernel<4><<<blocks, 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    else if (rows <= 8) Hy4RouterF16GemvKernel<8><<<dim3(blocks, 1), 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    else if (rows <= 16) Hy4RouterF16GemvKernel<16><<<dim3(blocks, 1), 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
    else Hy4RouterF16GemvKernel<32><<<dim3(blocks, (rows + 31) / 32), 256, 0, stream>>>(w, x, rows, stride, y, out_stride);
  } else {
    Hy4DenseOrderedKernel<<<dim3((w.logical_out + 127) / 128, rows), 128, 0, stream>>>(w, x, stride, y, out_stride);
  }
}

template <int K>
void ProjectPacked(Hy4DeviceLinear w, int rows, Hy4LinearLayout layout, Hy4LinearScratch s, bool exact,
                   int gemv_tile, Hy4Stream stream) {
  if (exact) {
    const dim3 grid((w.out_dim + 255) / 256, rows);
    Hy4Exl3GemvExact<K><<<grid, 128, 0, stream>>>(w, s.xh, s.partial, layout);
  } else if (layout.packed) {
    const dim3 grid(w.out_dim / 64, (rows + kHy4GemmRows - 1) / kHy4GemmRows, layout.splits);
    Exl3GemmJob job{w.tiles, reinterpret_cast<const __half*>(s.xh), s.partial, nullptr,
                    w.in_dim, layout.y_pitch, rows, layout.splits, K, layout.x_pitch, w.front_s};
    if constexpr (K == 6 || K == 8) {
      if (Hy4StagePrefill(w, rows, layout.splits)) {
        const dim3 staged((rows + kHy4PairRows - 1) / kHy4PairRows, w.out_dim / 128, layout.splits);
        Hy4StagedPrefillKernel<K><<<staged, 128, 0, stream>>>(job);
        return;
      }
    }
    Hy4Exl3PrefillGemm<K><<<grid, 128, 0, stream>>>(job, w.out_dim);
  } else {
    const int splits = layout.splits;
    if (gemv_tile == kHy4SuperGemv) {
      Hy4Exl3FastGemv<K, kHy4SuperGemv><<<dim3(w.out_dim / 128, (rows + kHy4SuperGemv - 1) / kHy4SuperGemv, splits),
                                          256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
      return;
    }
    if (gemv_tile == kHy4WideGemv || layout.paired) {
      Hy4Exl3FastGemv<K, kHy4WideGemv><<<dim3(w.out_dim / 128, (rows + kHy4WideGemv - 1) / kHy4WideGemv, splits),
                                         256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
      return;
    }
    if constexpr (K == 6) {
      if (splits == 2 && !w.front_s && rows >= 3 && rows <= kVerifyRows && w.in_dim > 512) {
        Hy4Exl3FastGemvAdjacent<<<w.out_dim / 64, 256, 0, stream>>>(w, s.xh, rows, s.partial);
        return;
      }
    }
    const dim3 grid(w.out_dim / 128, (rows + 7) / 8, splits);
    if (rows == 1) Hy4Exl3FastGemv<K, 1><<<grid, 256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
    else Hy4Exl3FastGemv<K, 8><<<grid, 256, 0, stream>>>(w, s.xh, rows, splits, s.partial);
  }
}

void PackedLinear(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                  Hy4LinearScratch s, bool exact, int gemv_tile, int split_rows, Hy4Stream stream) {
  if (!IsHy4Exl3K(w.exl3_k) || !w.tiles || !w.in_scale || !w.out_scale ||
      w.in_dim < 128 || w.out_dim < 128 || w.in_dim % 128 || w.out_dim % 128 ||
      (w.front_s && !FrontFitsShape(w.in_dim / 16, w.out_dim / 16, w.front_s)))
    throw std::invalid_argument("Hy4.1: invalid packed projection");
  const uint64_t input_bytes = uint64_t(rows) * w.in_dim * sizeof(uint16_t);
  const uint64_t output_bytes = uint64_t(rows) * w.out_dim * sizeof(float);
  if (!s.xh || !s.partial || s.xh_bytes < input_bytes || s.partial_bytes < output_bytes ||
      input_bytes >= (1ull << 31) || output_bytes >= (1ull << 31))
    throw std::invalid_argument("Hy4.1: invalid projection scratch extent");
  const bool force_gemv = gemv_tile > 0;
  const bool packed = !exact && !force_gemv && rows >= 16;
  // WMMA reads [I/16][pitch][16]. Exact GEMV reads row-major halves.
  const int pitch = packed ? Hy4ScratchPitch(rows, w.in_dim / 16, 32, s.xh_bytes)
                           : exact ? Hy4ScratchPitch(w.in_dim, rows, 2, s.xh_bytes) : w.in_dim;
  const int out = packed || exact ? Hy4ScratchPitch(w.out_dim, rows, 4, s.partial_bytes) : w.out_dim;
  const int splits = Hy4LinearSplits(w, force_gemv ? split_rows : rows, s.partial_bytes, exact);
  const uint64_t total_partial = uint64_t(rows) * out * splits * sizeof(float);
  if (s.partial_bytes < total_partial || total_partial >= (1ull << 31))
    throw std::invalid_argument("Hy4.1: insufficient multi-split projection partial scratch");
  const Hy4LinearLayout layout{pitch, out, splits, packed, gemv_tile == kHy4WideGemv};
  Hy4LinearInputKernel<<<dim3((w.in_dim + 1023) / 1024, rows), 256, 0, stream>>>(
      x, stride, w.in_scale, w.in_dim, layout, s.xh);
  if (packed && (w.exl3_k == 6 || w.exl3_k == 8) && !w.front_s && layout.splits == 1 && rows >= kHy4PairRows) {
    // A fused store must not overwrite packed rows that other blocks still read.
    const uintptr_t in_begin = uintptr_t(s.xh), out_begin = uintptr_t(y);
    const uint64_t in_extent = uint64_t(pitch) * w.in_dim * sizeof(uint16_t);
    const uint64_t out_extent = (uint64_t(rows - 1) * out_stride + w.logical_out) * sizeof(float);
    if (in_begin + in_extent <= out_begin || out_begin + out_extent <= in_begin) {
      // Adjacent blocks share the same columns. Limit the active rows as in PrefillHalfItemsOf.
      const int tiles = (rows + kHy4PairRows - 1) / kHy4PairRows;
      const int group = std::min(tiles, w.out_dim > 4096 ? 16 : 8);
      const dim3 grid(group, w.out_dim / 128, (tiles + group - 1) / group);
      auto project = w.exl3_k == 6 ? Hy4Exl3PrefillOutKernel<6> : Hy4Exl3PrefillOutKernel<8>;
      project<<<grid, 128, 0, stream>>>(w, s.xh, pitch, rows, y, out_stride);
      return;
    }
  }
  switch (w.exl3_k) {
    case 3: ProjectPacked<3>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 35: ProjectPacked<35>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 4: ProjectPacked<4>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 5: ProjectPacked<5>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 6: ProjectPacked<6>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 7: ProjectPacked<7>(w, rows, layout, s, exact, gemv_tile, stream); break;
    case 8: ProjectPacked<8>(w, rows, layout, s, exact, gemv_tile, stream); break;
  }
  const dim3 grid((w.out_dim + 1023) / 1024, rows);
  Hy4LinearOutputKernel<<<grid, 256, 0, stream>>>(s.partial, rows, layout, w, y, out_stride);
}

void Linear(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
            Hy4LinearScratch s, bool exact, int gemv_tile, int split_rows, Hy4Stream stream) {
  if (!x || !y || rows <= 0 || rows > kMaxPrefillLaunchRows || w.in_dim <= 0 || w.in_dim > kVocab ||
      w.out_dim <= 0 || w.out_dim > kVocab || w.logical_out <= 0 || w.logical_out > w.out_dim ||
      stride < w.in_dim || out_stride < w.logical_out)
    throw std::invalid_argument("Hy4.1: invalid input, output or projection stride");
  if (w.exl3_k) PackedLinear(w, x, rows, stride, y, out_stride, s, exact, gemv_tile, split_rows, stream);
  else DenseLinear(w, x, rows, stride, y, out_stride, s, exact, gemv_tile > 0, stream);
  HIP_OK(hipGetLastError());
}
}  // namespace

void RunHy4DeviceLinearTu(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                          Hy4LinearScratch s, bool exact, Hy4Stream stream) {
  Linear(w, x, rows, stride, y, out_stride, s, exact, 0, rows, stream);
}

void RunHy4DflyBatchLinearTu(const Hy4DeviceLinear& w, const float* x, int rows, int stride, float* y, int out_stride,
                             Hy4LinearScratch s, bool exact, int split_rows, Hy4Stream stream) {
  if (exact || rows <= kVerifyRows) {
    Linear(w, x, rows, stride, y, out_stride, s, exact, 0, rows, stream);
    return;
  }
  const int ref_rows = std::clamp(split_rows, 1, kVerifyRows);
  if (!w.exl3_k) {
    Linear(w, x, rows, stride, y, out_stride, s, false, kHy4SuperGemv, ref_rows, stream);
    return;
  }
  if (w.in_dim < 128 || w.out_dim < 128 || w.in_dim % 128 || w.out_dim % 128) {
    Linear(w, x, rows, stride, y, out_stride, s, false, 0, rows, stream);
    return;
  }
  const int splits = Hy4LinearSplits(w, ref_rows, s.partial_bytes, false);
  auto fits = [&](int tile) {
    const uint64_t in_b = uint64_t(tile) * w.in_dim * sizeof(uint16_t);
    const uint64_t out_b = uint64_t(tile) * w.out_dim * splits * sizeof(float);
    return s.xh_bytes >= in_b && s.partial_bytes >= out_b && in_b < (1ull << 31) && out_b < (1ull << 31);
  };
  const bool wide_enough = (w.out_dim / 128) * splits >= 40 || rows >= 2 * kHy4SuperGemv;
  const int cap = (wide_enough && fits(kHy4SuperGemv)) ? kHy4SuperGemv
                : fits(kHy4WideGemv) ? kHy4WideGemv
                : fits(kVerifyRows) ? kVerifyRows
                : ref_rows;
  for (int first = 0; first < rows;) {
    const int n = std::min(cap, rows - first);
    const int gemv_tile = n > kHy4WideGemv ? kHy4SuperGemv : n > kVerifyRows ? kHy4WideGemv : kVerifyRows;
    Linear(w, x + size_t(first) * stride, n, stride, y + size_t(first) * out_stride, out_stride,
           s, false, gemv_tile, ref_rows, stream);
    first += n;
  }
}

void RunHy4TargetLinear(const Hy4DeviceLinear& w, const float* src, int rows, int stride, float* dst,
                        int out_stride, Hy4LinearScratch scratch, const Hy4Pass& p) {
  if (!src || !dst || rows <= 0 || stride < w.in_dim || out_stride < w.logical_out)
    throw std::invalid_argument("Hy4.1: invalid target projection");
  const bool decode = !p.exact_mode && p.DecodeMath();
  const bool can_super = decode && rows > kHy4WideGemv &&
                         Hy4CanWideDecode(w, kHy4SuperGemv, scratch.xh_bytes, scratch.partial_bytes);
  const int super_splits = can_super ? Hy4LinearSplits(w, kVerifyRows, scratch.partial_bytes, false) : 1;
  const bool super_wide = can_super && ((w.out_dim / 128) * super_splits >= 40 || rows >= 2 * kHy4SuperGemv);
  const bool wide = super_wide ||
                    (decode && rows > kVerifyRows && Hy4CanPairDecode(w, scratch.xh_bytes, scratch.partial_bytes));
  const int tile = !decode ? rows : super_wide ? kHy4SuperGemv : wide ? kHy4WideGemv : kVerifyRows;
  for (int first = 0; first < rows;) {
    const int n = std::min(tile, rows - first);
    const int gemv_tile = (super_wide && n > kHy4WideGemv) ? kHy4SuperGemv
                        : (wide && n > kVerifyRows) ? kHy4WideGemv : 0;
    Linear(w, src + size_t(first) * stride, n, stride, dst + size_t(first) * out_stride, out_stride,
           scratch, p.exact_mode, gemv_tile, kVerifyRows, p.stream);
    first += n;
  }
}

void RunHy4MRopeTu(float* data, int rows, int heads, int dim, int stride, const double* freq,
                   const int32_t* pos, const Hy4Axes* axes, Hy4Stream stream) {
  if (!data || !freq || (!pos && !axes) || rows < 1 || heads < 1 || dim < kRope || int64_t(heads) * dim > stride)
    throw std::invalid_argument("Hy4.1: invalid rotary input");
  const dim3 grid(rows, (heads + 7) / 8);
  if (axes) Hy4MRopeAdjacentKernel<true><<<grid, 256, 0, stream>>>(data, heads, dim, stride, freq, pos, axes);
  else Hy4MRopeAdjacentKernel<false><<<grid, 256, 0, stream>>>(data, heads, dim, stride, freq, pos, axes);
  HIP_OK(hipGetLastError());
}

namespace {
int PassRows(const Hy4Pass& p) {
  if (!p.workspace.base || p.batch.rows <= 0 || p.batch.rows > p.workspace.layout.rows ||
      p.batch.rows > kMaxPrefillRows || p.batch.slots < 1 || p.batch.slots > kMaxBatchSlots ||
      (p.batch.slots > 1 && p.batch.rows > kMaxBatchRows))
    throw std::invalid_argument("Hy4.1: invalid workspace or batch");
  return p.batch.rows;
}

void Project(const Hy4Pass& p, const Hy4DeviceLinear& w, Hy4Region input, Hy4Region output) {
  RunHy4TargetLinear(w, Hy4Ptr(p, input), p.batch.rows, Hy4Stride(input), Hy4Ptr(p, output),
                     Hy4Stride(output), Hy4Scratch(p), p);
}

void FeedForward(const Hy4DeviceMlp& mlp, const Hy4Pass& p, Hy4Region gate, Hy4Region up, Hy4Region dst) {
  const int rows = PassRows(p);
  const int width = mlp.gate.logical_out;
  if (width != mlp.up.logical_out || width != mlp.down.in_dim || gate.stride_bytes != up.stride_bytes)
    throw std::invalid_argument("Hy4.1: inconsistent MLP widths");
  Project(p, mlp.gate, p.workspace.layout.normalized, gate);
  Project(p, mlp.up, p.workspace.layout.normalized, up);
  Hy4DenseSwiGluKernel<<<dim3((width + 255) / 256, rows), 256, 0, p.stream>>>(
      Hy4Ptr(p, gate), Hy4Ptr(p, up), Hy4Stride(gate), width);
  HIP_OK(hipGetLastError());
  Project(p, mlp.down, gate, dst);
}
}  // namespace

void RunHy4EmbedTu(const Hy4DeviceWeights& w, const Hy4Pass& p) {
  if (!p.tokens || !w.embedding_bf16) throw std::invalid_argument("Hy4.1: missing token or embedding buffer");
  const auto s = p.workspace.layout.streams;
  Hy4EmbedKernel<<<dim3(kHidden / 256, PassRows(p)), 256, 0, p.stream>>>(
      w.embedding_bf16, p.tokens, Hy4Ptr(p, s), Hy4Stride(s));
  HIP_OK(hipGetLastError());
}

void RunHy4GatherHeadTu(const int32_t* ids, int count, float* saved, const Hy4Pass& p) {
  if (!saved || count <= 0 || count > p.batch.rows) throw std::invalid_argument("Hy4.1: invalid head gather");
  const auto x = p.workspace.layout.normalized;
  const int rows = PassRows(p);
  Hy4GatherHeadKernel<<<dim3(kHidden / 256, count), 256, 0, p.stream>>>(ids, Hy4Ptr(p, x), Hy4Stride(x), rows, saved);
  HIP_OK(hipGetLastError());
}

namespace {
bool LongIhcPass(const Hy4Pass& p) { return !p.exact_mode && !p.DecodeMath() && p.batch.rows >= kHy4FlashMinRows; }

// Apply the residual of the previous branch when post_norm is set. Then mix
// the streams for the next branch.
void RunIhcPrefill(const uint16_t* post_norm, bool add_shared, const Hy4DeviceIhc& hc, const uint16_t* norm,
                   const Hy4Pass& p) {
  if (!hc.fn || !hc.base || !hc.scale || !norm) throw std::invalid_argument("Hy4.1: missing iHC pre weights");
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  const IhcPrefillJob job{Hy4Ptr(p, l.streams), Hy4Stride(l.streams), hc.fn, hc.base, hc.scale, norm,
                          Hy4Ptr(p, l.post), Hy4Ptr(p, l.normalized), Hy4Stride(l.normalized),
                          Hy4Ptr(p, l.branch), Hy4Ptr(p, l.shared), Hy4Stride(l.branch), Hy4Stride(l.shared), post_norm};
  auto run = !post_norm ? Hy4IhcPrefillKernel<false>
                        : add_shared ? Hy4IhcPrefillKernel<true, true> : Hy4IhcPrefillKernel<true>;
  run<<<rows, 256, 0, p.stream>>>(job);
  HIP_OK(hipGetLastError());
}
}  // namespace

void RunHy4IhcPreTu(const Hy4DeviceIhc& hc, const uint16_t* norm, bool head, const Hy4Pass& p) {
  if (!head && LongIhcPass(p)) return RunIhcPrefill(nullptr, false, hc, norm, p);
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  const int splits = p.exact_mode || LongIhcPass(p) ? 1 : 4;
  const int cols = 1 + (head ? kHcMult : 2 * kHcMult);
  const auto* x = Hy4Ptr(p, l.streams);
  const int stride = Hy4Stride(l.streams);
  auto* part = Hy4Ptr(p, l.linear_partial);
  if (!hc.fn || !hc.base || !hc.scale || !norm) throw std::invalid_argument("Hy4.1: missing iHC pre weights");
  if (p.exact_mode) Hy4IhcOrderedKernel<<<rows, 32, 0, p.stream>>>(x, stride, hc.fn, cols, part);
  else if (rows >= 4) Hy4IhcProjectTileKernel<4><<<dim3(cols, (rows + 3) / 4, splits), 256, 0, p.stream>>>(
      x, stride, rows, hc.fn, splits, part);
  else Hy4IhcProjectTileKernel<1><<<dim3(cols, rows, splits), 256, 0, p.stream>>>(
      x, stride, rows, hc.fn, splits, part);
  auto finalize = p.exact_mode ? Hy4IhcFinalizePreMixRmsNormKernel<true> : Hy4IhcFinalizePreMixRmsNormKernel<false>;
  finalize<<<rows, 256, 0, p.stream>>>(x, stride, part, splits, hc.base, hc.scale, norm,
      head ? nullptr : Hy4Ptr(p, l.post), Hy4Ptr(p, l.normalized), Hy4Stride(l.normalized));
  HIP_OK(hipGetLastError());
}

void RunHy4IhcPostTu(const uint16_t* norm, bool add_shared, const Hy4Pass& p) {
  if (!norm) throw std::invalid_argument("Hy4.1: missing output norm");
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  auto post = p.exact_mode ? (add_shared ? Hy4IhcPostNormResidualKernel<true, true> : Hy4IhcPostNormResidualKernel<false, true>)
                           : (add_shared ? Hy4IhcPostNormResidualKernel<true, false> : Hy4IhcPostNormResidualKernel<false, false>);
  post<<<rows, 256, 0, p.stream>>>(Hy4Ptr(p, l.streams), Hy4Stride(l.streams), Hy4Ptr(p, l.branch),
      Hy4Stride(l.branch), Hy4Ptr(p, l.shared), Hy4Stride(l.shared), norm, Hy4Ptr(p, l.post), Hy4Ptr(p, l.linear_partial));
  HIP_OK(hipGetLastError());
}

void RunHy4DenseMlpTu(const Hy4DeviceMlp& mlp, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  FeedForward(mlp, p, l.dense_gate, l.dense_up, l.branch);
}

void RunHy4EngramMixTu(const Hy4DeviceEngram& w, const float* input, const Hy4Pass& p) {
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  if (!input || !p.tokens || !w.head_norm_f16 || !w.key_bias_f16 || !w.value_bias_f16 || !w.norm_key_f16 ||
      !w.norm_query_f16 || !w.branch_scales_f16 || !w.gamma_bf16)
    throw std::invalid_argument("Hy4.1: missing Engram inputs");
  auto heads = p.exact_mode ? Hy4EngramHeadsKernel<true> : Hy4EngramHeadsKernel<false>;
  heads<<<dim3(kEngramHeads / 8, rows), 256, 0, p.stream>>>(input, w.head_norm_f16, Hy4Ptr(p, l.engram_input),
                                                         Hy4Stride(l.engram_input));
  HIP_OK(hipGetLastError());
  Project(p, w.key, l.engram_input, l.engram_keys);
  Project(p, w.value, l.engram_input, l.engram_value);
  EngramParams args{w.key_bias_f16, w.value_bias_f16, w.norm_key_f16, w.norm_query_f16, w.branch_scales_f16,
                    w.gamma_bf16, p.tokens, Hy4Ptr(p, l.engram_keys), Hy4Ptr(p, l.engram_value), Hy4Ptr(p, l.streams),
                    Hy4Stride(l.engram_keys), Hy4Stride(l.engram_value), Hy4Stride(l.streams)};
  auto mix = p.exact_mode ? Hy4EngramMixKernel<true> : Hy4EngramMixKernel<false>;
  mix<<<dim3(rows, kHcMult), 256, 0, p.stream>>>(args);
  HIP_OK(hipGetLastError());
}

namespace {
template <RouteOutput Out>
void FusedUpProject(ExpertJob j, dim3 grid, int width, Hy4Stream stream) {
  if (width == 3) Hy4RouteProjectKernel<3, Out><<<grid, 128, 0, stream>>>(j);
  else {
    Hy4RouteProject64Kernel<Out><<<grid, 128, 0, stream>>>(j);
    Hy4RouteProjectKernel<4, Out><<<grid, 128, 0, stream>>>(j);
  }
}

template <int Height>
void RoutedProject(ExpertJob j, int capacity, int width, bool fuse, Hy4Stream stream) {
  constexpr bool packed = Height == kHy4PairRows;
  const int blocks = j.routes * kLatentMoe / 1024;
  auto pack = j.kind == Projection::Down ? Hy4PackRoutesKernel<true, packed> : Hy4PackRoutesKernel<false, packed>;
  if (!fuse || j.kind != Projection::Down) pack<<<blocks, 256, 0, stream>>>(j);
  if constexpr (Height == 0) {
    Hy4MoeExactGemvKernel<true, false><<<j.routes * (kLatentMoe / 256), 128, 0, stream>>>(j);
  } else {
    if constexpr (packed) {
      const dim3 grid(kLatentMoe / 128, capacity);
      if (fuse && j.kind == Projection::Up) {
        if (j.routes < kHy4SingleRoundRows * kTopK) FusedUpProject<RouteOutput::kPackDownFp32>(j, grid, width, stream);
        else FusedUpProject<RouteOutput::kPackDown>(j, grid, width, stream);
      } else {
        if (!width || width == 3) Hy4RouteProjectKernel<3><<<grid, 128, 0, stream>>>(j);
        if (!width || width == 35) Hy4RouteProjectKernel<35><<<grid, 128, 0, stream>>>(j);
        if (!width || width == 4) {
          Hy4RouteProject64Kernel<><<<grid, 128, 0, stream>>>(j);
          Hy4RouteProjectKernel<4><<<grid, 128, 0, stream>>>(j);
        }
        if (!width || width == 5) Hy4RouteProjectKernel<5><<<grid, 128, 0, stream>>>(j);
      }
    } else {
      const dim3 grid(kLatentMoe / 128, capacity);
      if (!width || width == 3) Hy4MoeFastGemvKernel<3, Height><<<grid, 256, 0, stream>>>(j);
      if (!width || width == 35) Hy4MoeFastGemvKernel<35, Height><<<grid, 256, 0, stream>>>(j);
      if (!width || width == 4) Hy4MoeFastGemvKernel<4, Height><<<grid, 256, 0, stream>>>(j);
      if (!width || width == 5) Hy4MoeFastGemvKernel<5, Height><<<grid, 256, 0, stream>>>(j);
    }
    if (!width) Hy4MoeExactGemvKernel<false, packed><<<dim3(kLatentMoe / 256, capacity), 128, 0, stream>>>(j);
  }
  if constexpr (packed) {
    if (!width) Hy4UnpackFallbackRoutesKernel<<<capacity, 128, 0, stream>>>(j);
  } else Hy4UnpackRoutesKernel<<<blocks, 256, 0, stream>>>(j);
  HIP_OK(hipGetLastError());
}

// The up projection writes its partials into the gate buffer. Restore up
// first so the gate unpack can reuse that space without a second scratch row.
template <int K, int Height>
void DecodeGateUp(ExpertJob j, int capacity, Hy4Stream stream) {
  const int blocks = j.routes * kLatentMoe / 1024;
  Hy4PackDecodePairKernel<<<blocks, 256, 0, stream>>>(j);
  Hy4MoeFastGemvKernel<K, Height, true><<<dim3(kLatentMoe / 128, capacity, 2), 256, 0, stream>>>(j);
  auto up = j;
  up.kind = Projection::Up;
  up.partial = j.gate;
  up.result = j.up;
  Hy4UnpackRoutesKernel<<<blocks, 256, 0, stream>>>(up);
  Hy4UnpackRoutesKernel<<<blocks, 256, 0, stream>>>(j);
  HIP_OK(hipGetLastError());
}

template <int Height>
void Experts(const Hy4DeviceMoe& moe, const Hy4Pass& p) {
  const auto& l = p.workspace.layout;
  const int routes = p.batch.rows * kTopK;
  auto* ids = Hy4Ptr<int>(p, l.route_ids);
  int* order = nullptr;
  RouteTile* tiles = nullptr;
  int capacity = routes;
  if constexpr (Height > 1) {
    const int active = std::min(routes, kExperts);
    capacity = active + (routes - active) / Height;
    if (routes * sizeof(int) + capacity * sizeof(RouteTile) > l.route_groups.bytes)
      throw std::invalid_argument("Hy4.1: insufficient route grouping scratch");
    order = Hy4Ptr<int>(p, l.route_groups);
    tiles = reinterpret_cast<RouteTile*>(order + routes);
    Hy4GroupRoutesKernel<<<1, 256, 0, p.stream>>>(ids, routes, Height, order, tiles, capacity);
  }
  auto* gate = Hy4Ptr(p, l.moe_gate);
  auto* up = Hy4Ptr(p, l.moe_up);
  auto* down = Hy4Ptr(p, l.moe_down);
  auto* latent = Hy4Ptr(p, l.latent);
  constexpr bool decode = Height == 1 || Height == kVerifyRows;
  const int gate_k = moe.uniform_k[int(Projection::Gate)];
  const bool join = decode && (gate_k == 3 || gate_k == 4) && moe.uniform_k[int(Projection::Up)] == gate_k;
  for (auto kind : {Projection::Gate, Projection::Up, Projection::Down}) {
    if (join && kind == Projection::Up) continue;
    float* result = kind == Projection::Gate ? gate : kind == Projection::Up ? up : down;
    float* partial = kind == Projection::Down ? up : down;
    // Paired blocks write results while others still read the pack, so padded
    // input cannot reuse the result. Linear scratch is idle between reduce and
    // expand, and disjoint from all MoE buffers.
    constexpr bool paired = Height == kHy4PairRows;
    const int pitch = paired ? Hy4ScratchPitch(routes, kLatentMoe / 16, 32, l.linear_partial.bytes) : routes;
    auto* packed = Hy4Ptr<uint16_t>(p, l.moe_packed);
    if (pitch != routes) packed = Hy4Ptr<uint16_t>(p, l.linear_partial);
    // A mixed bank still needs the FP32 up matrix for the fallback kernel.
    const int up_k = moe.uniform_k[int(Projection::Up)];
    const bool fuse = paired && (up_k == 3 || up_k == 4) && moe.uniform_k[int(Projection::Down)] &&
                      uint64_t(pitch) * kLatentMoe * sizeof(uint16_t) <= l.moe_up.bytes;
    if (fuse && kind == Projection::Down) packed = reinterpret_cast<uint16_t*>(up);
    ExpertJob j{moe.experts, ids, order, tiles, routes, pitch, kind, packed, partial, result,
                latent, Hy4Stride(l.latent), gate, up};
    if constexpr (decode) {
      if (join && kind == Projection::Gate) {
        if (gate_k == 3) DecodeGateUp<3, Height>(j, capacity, p.stream);
        else DecodeGateUp<4, Height>(j, capacity, p.stream);
        continue;
      }
    }
    RoutedProject<Height>(j, capacity, moe.uniform_k[int(kind)], fuse, p.stream);
  }
  Hy4MoeLatentCombineKernel<<<dim3(kLatentMoe / 256, p.batch.rows), 256, 0, p.stream>>>(
      down, Hy4Ptr(p, l.route_weights), latent, Hy4Stride(l.latent));
  HIP_OK(hipGetLastError());
}
}  // namespace

void RunHy4LatentMoeTu(const Hy4DeviceMoe& moe, const Hy4Pass& p) {
  const int rows = PassRows(p);
  const auto& l = p.workspace.layout;
  if (!moe.experts || !moe.correction_bias || moe.router.logical_out != kExperts ||
      moe.reduce.logical_out != kLatentMoe || moe.expand.in_dim != kLatentMoe)
    throw std::invalid_argument("Hy4.1: invalid latent MoE geometry");
  Project(p, moe.router, l.normalized, l.router_scores);
  Hy4MoeGateSigmoidTop16Kernel<<<rows, 32, 0, p.stream>>>(Hy4Ptr(p, l.router_scores), moe.correction_bias,
      Hy4Ptr<int>(p, l.route_ids), Hy4Ptr(p, l.route_weights));
  HIP_OK(hipGetLastError());
  Project(p, moe.reduce, l.normalized, l.latent);
  if (p.exact_mode) Experts<0>(moe, p);
  else if (rows == 1) Experts<1>(moe, p);
  else if (rows < kHy4FlashMinRows || p.verify) Experts<8>(moe, p);
  else Experts<kHy4PairRows>(moe, p);
  Project(p, moe.expand, l.latent, l.branch);
  FeedForward(moe.shared, p, l.moe_gate, l.moe_up, l.shared);
}

namespace {
void CheckSequence(const Hy4Pass& p) {
  const int rows = PassRows(p);
  int end = 0;
  for (int s = 0; s < p.batch.slots; ++s) {
    const int n = p.batch.row_count[s];
    if (n <= 0 || n > rows - end || p.batch.row_off[s] != end || !p.batch.slot[s].pos_dev ||
        (p.verify && n > kVerifyRows))
      throw std::invalid_argument("Hy4.1: invalid packed sequence range");
    if (p.batch.slots > 1) {
      for (int i = end; i < end + n; ++i)
        if (p.batch.row_slot[i] != s) throw std::invalid_argument("Hy4.1: invalid slot map");
    }
    end += n;
  }
  if (end != rows || p.index_limit < 0 || p.index_limit > kMaxContext / kIdxGroup || !Hy4ValidTier(p.paging.tier))
    throw std::invalid_argument("Hy4.1: invalid attention pass");
  const auto g = ComputeHy4FlashPagedKvGeometry(p.paging.tier, p.paging.compact_index);
  if (g.kv_row_bytes != p.paging.kv_row_bytes || g.index_row_bytes != p.paging.index_row_bytes ||
      (p.exact_mode && (p.paging.tier != Hy4KvTier::kBf16 || p.paging.compact_index)))
    throw std::invalid_argument("Hy4.1: inconsistent KV format");
}
}  // namespace

void RunHy4MlaProjectTu(const Hy4DeviceAttention& a, int layer, const double* freq, const Hy4Pass& p) {
  CheckSequence(p);
  if (!freq || !a.q_norm_bf16 || !a.kv_norm_bf16) throw std::invalid_argument("Hy4.1: missing MLA gains or frequencies");
  LaunchHy4MlaProject(a, layer, freq, p);
}

void RunHy4CompressedIndexerTu(const Hy4DeviceIndexer& idx, int source, const double* freq, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4CompressedIndexer(idx, source, freq, p);
}

void RunHy4MlaAbsorbedTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4MlaAbsorbed(a, layer, p);
}

void RunHy4MlaFlashTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4MlaFlash(a, layer, p);
}

void RunHy4CommitSwaRingTu(int ring, const Hy4Pass& p) {
  CheckSequence(p);
  LaunchHy4CommitSwaRing(ring, p);
}

void RunHy4MlaOutputTu(const Hy4DeviceAttention& a, int layer, const Hy4Pass& p) {
  PassRows(p);
  LaunchHy4MlaOutput(a, layer, p);
}

void RunHy4LayerTu(const Hy4DeviceWeights& w, int layer, const Hy4PrefillPolicy& policy, const Hy4Pass& p) {
  if (layer < 0 || layer >= kLayers) throw std::invalid_argument("Hy4.1: invalid target layer");
  CheckSequence(p);
  const auto& l = w.layers[layer];
  const auto& a = l.attention;
  const bool sparse = Sparse(layer);
  const double* freq = sparse ? w.inv_freq_sparse : w.inv_freq_swa;
  // A long pass applies each residual together with the next iHC mix. The
  // previous layer already mixed the streams unless Engram changed them.
  const bool long_ihc = LongIhcPass(p);
  const auto joined = [&](int i) { return long_ihc && i > 0 && i < kLayers && kEngramSlot[i] < 0; };
  if (!joined(layer)) RunHy4IhcPreTu(l.hc_attn, a.input_norm_bf16, false, p);
  RunHy4MlaProjectTu(a, layer, freq, p);
  if (sparse) RunHy4CompressedIndexerTu(l.indexer, kSparseSource[layer], freq, p);
  if (policy.expanded_flash && !p.exact_mode && !p.verify && p.batch.rows >= kHy4FlashMinRows)
    RunHy4MlaFlashTu(a, layer, p);
  else RunHy4MlaAbsorbedTu(a, layer, p);
  if (!sparse) RunHy4CommitSwaRingTu(kSwaRing[layer], p);
  RunHy4MlaOutputTu(a, layer, p);
  if (long_ihc) {
    if (!a.post_norm_bf16) throw std::invalid_argument("Hy4.1: missing output norm");
    RunIhcPrefill(a.post_norm_bf16, false, l.hc_mlp, l.mlp_norm_bf16, p);
  } else {
    RunHy4IhcPostTu(a.post_norm_bf16, false, p);
    RunHy4IhcPreTu(l.hc_mlp, l.mlp_norm_bf16, false, p);
  }
  if (layer == 0) RunHy4DenseMlpTu(l.dense, p);
  else RunHy4LatentMoeTu(l.moe, p);
  if (joined(layer + 1)) {
    if (!l.output_norm_bf16) throw std::invalid_argument("Hy4.1: missing output norm");
    const auto& next = w.layers[layer + 1];
    RunIhcPrefill(l.output_norm_bf16, layer != 0, next.hc_attn, next.attention.input_norm_bf16, p);
  } else RunHy4IhcPostTu(l.output_norm_bf16, layer != 0, p);
}

}  // namespace crucible::hy4flash
