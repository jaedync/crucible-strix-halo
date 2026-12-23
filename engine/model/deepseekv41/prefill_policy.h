// Host-visible dispatch rules for DeepSeek-V4.1 prefill and decode kernels. Pure C++20 (standard library only),
// so host tests pin each rule without HIP and the GPU orchestrator reads the same constants.
#pragma once

#include <cstdint>

namespace crucible::deepseekv41 {

// EXL3 widths that have a packed 128-row prefill projection (Dsv41DenseProjectKernel<K>). The 1214 pack stores
// ten dense projection types at K=6 (wq_a, wkv, wo_a, wo_b, shared w1/w3/w2, compressor wkv/wgate, indexer wq_b).
constexpr bool Dsv41PackedDenseWidth(int exl3_k) { return exl3_k == 5 || exl3_k == 6; }

// The verify GEMV can share weights across six rows without splitting or rotating the input sum.
constexpr int kDsv41ExactRows = 6;
constexpr int Dsv41ExactRowTiles(bool exact, int rows, int k, int in_dim, int out_dim) {
  if (!exact || rows <= kDsv41ExactRows || rows > 65535 * kDsv41ExactRows || !Dsv41PackedDenseWidth(k) ||
      in_dim <= 0 || out_dim <= 0 || in_dim % 128 || out_dim % 128) return 0;
  return (rows + kDsv41ExactRows - 1) / kDsv41ExactRows;
}

// Below 64 rows the 128-row tile wastes more than half of each WMMA row block.
constexpr int kDsv41PackedMinRows = 64;
// The packed activation buffer is addressed with 32-bit byte offsets.
constexpr uint64_t kDsv41PackedMaxBytes = uint64_t{1} << 31;

constexpr bool Dsv41PackedBytesFit(int rows, int in_dim) {
  return rows > 0 && in_dim > 0 &&
         static_cast<uint64_t>(rows) * static_cast<uint64_t>(in_dim) * 2u <= kDsv41PackedMaxBytes;
}

// One dense projection (RunDeviceLinear). CRUCIBLE_EXACT=1 keeps the row-invariant GEMV order.
constexpr bool Dsv41UsePackedDense(bool exact_mode, int rows, bool has_scratch, int exl3_k, bool packed_f16,
                                   int in_dim, int out_dim) {
  return !exact_mode && rows >= kDsv41PackedMinRows && has_scratch &&
         (Dsv41PackedDenseWidth(exl3_k) || packed_f16) && in_dim % 128 == 0 && out_dim % 128 == 0 &&
         Dsv41PackedBytesFit(rows, in_dim);
}

// Batched decode and short appends (wide_decode.h): one weight stream serves up to 32 rows, so the DRAM traffic
// does not grow with the rows. The one-row and six-row GEMVs stay in use up to six rows. From 33 rows the
// projection runs in two strips, up to the packed 128-row tile. The short parts of a long prefill (the decoder
// tail and the last attention strip) also use this path. CRUCIBLE_EXACT=1 keeps its reduction order.
constexpr int kDsv41WideTileRows = 32;
constexpr int kDsv41WideMinRows = 7;

// Two near-equal strips, so no strip falls below kDsv41WideMinRows and changes to the short-row GEMV order.
constexpr int Dsv41WideStripRows(int rows) { return rows > kDsv41WideTileRows ? (rows + 1) / 2 : rows; }

constexpr bool Dsv41UseWideExl3(bool exact_mode, int rows, int exl3_k, int in_dim, int out_dim) {
  return !exact_mode && rows >= kDsv41WideMinRows && rows < kDsv41PackedMinRows && exl3_k >= 4 && exl3_k <= 6 &&
         in_dim > 0 && out_dim > 0 && in_dim % 128 == 0 && out_dim % 128 == 0;
}

// The Engram projection (6144 to 25600). A workgroup writes 128 columns, and 40 workgroups fill the GPU.
// The input copy is FP16. The caller sets fp16_input when that copy is exact: Engram embeddings are, FP32
// activations are not.
constexpr int kDsv41WideF16MinCols = 40 * 128;
constexpr bool Dsv41UseWideF16(bool exact_mode, int rows, bool has_scratch, bool fp16_input, int in_dim, int out_dim) {
  return !exact_mode && has_scratch && fp16_input && rows >= 2 && rows < kDsv41PackedMinRows &&
         in_dim > 0 && in_dim % 64 == 0 && out_dim >= kDsv41WideF16MinCols && out_dim % 128 == 0;
}

// Shared-memory tables of the expert group kernel: route slots of one pass, and expert ids.
constexpr int kDsv41GroupSlots = 384;
constexpr int kDsv41GroupExperts = 512;

// Routed experts of 9 to 63 rows: read each active expert once for its rows in place of once for each row.
constexpr bool Dsv41UseWideMoe(bool exact_mode, bool fast_width, int rows, int n_experts) {
  return !exact_mode && fast_width && rows > 8 && rows < kDsv41PackedMinRows && n_experts <= kDsv41GroupExperts;
}

// DSpark drafts are verified up to the first draft whose confidence is below this value. A weak draft costs
// almost one full row share of the verify pass. The target still samples each token, so this value changes
// the speed and not the output distribution. CRUCIBLE_EXACT=1 verifies the full block.
constexpr float kDsv41DraftConfidence = 0.5f;

// The grouped wo_a projection (RunWoAGroupsGpu): all groups share one EXL3 width.
constexpr bool Dsv41UsePackedWoA(bool exact_mode, bool grouped, int rows, int wo_a_k, int grp_in) {
  return grouped && !exact_mode && rows >= kDsv41PackedMinRows && Dsv41PackedDenseWidth(wo_a_k) &&
         Dsv41PackedBytesFit(rows, grp_in);
}

// Routed MoE prefill tile height (rows per expert tile). The 128-row tile reuses each decoded weight fragment over
// eight row blocks but pads short expert lists. hw-plumb phase 1 Suite 3.4 (gfx1151, aux=0, ms per 4096 tokens):
// at T=1920 (30 rows per expert) the 32-row tile wins in every cell (K=1: 25.12 vs 26.54, K=1.5: 26.06 vs 27.12,
// K=2: 26.61 vs 29.86, down K=2: 26.70 vs 29.09); at T>=2048 the 128-row tile is the measured choice
// (T=4096: 21.13 to 23.45). Switch at an average of 32 rows per expert. The T=1920 end-to-end drop comes from
// the smaller chunk, not from this rule.
constexpr int kDsv41RouteRowsSmall = 32;
constexpr int kDsv41RouteRowsWide = 128;
constexpr int Dsv41RouteHeightFor(bool fast_width, int slots, int experts) {
  return fast_width && slots >= kDsv41RouteRowsSmall * experts ? kDsv41RouteRowsWide : kDsv41RouteRowsSmall;
}

// Cache policy operand (aux) of gfx11 raw buffer loads: bit 1 is slc, bit 2 is dlc.
// Decode GEMVs (Dsv41Exl3FastGemvBody, Dsv41MoeChunk) read each weight tile once per launch. slc|dlc keeps those
// tiles out of L2 and the 32 MiB MALL, so activations and KV stay resident (hw-plumb phase 1: 58x more L2 hits
// and 3.66x to 3.78x hot-set bandwidth). Kernels that share weight tiles across workgroups (every prefill GEMM,
// and the exact multi-row GEMVs) keep their policy: slc|dlc cost Dsv41DenseK6 41 percent on silicon.
constexpr int kDsv41StreamOnceAux = 6;

}  // namespace crucible::deepseekv41
