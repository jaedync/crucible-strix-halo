// Host-visible dispatch rules for DeepSeek-V4.1 prefill and decode kernels. Pure C++20 (standard library only),
// so host tests pin each rule without HIP and the GPU orchestrator reads the same constants.
#pragma once

#include <cstdint>

namespace crucible::deepseekv41 {

// EXL3 widths that have a packed 128-row prefill projection (Dsv41DenseProjectKernel<K>). The 1214 pack stores
// ten dense projection types at K=6 (wq_a, wkv, wo_a, wo_b, shared w1/w3/w2, compressor wkv/wgate, indexer wq_b).
constexpr bool Dsv41PackedDenseWidth(int exl3_k) { return exl3_k == 5 || exl3_k == 6; }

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

// The grouped wo_a projection (RunWoAGroupsGpu): all groups share one EXL3 width.
constexpr bool Dsv41UsePackedWoA(bool exact_mode, bool grouped, int rows, int wo_a_k, int grp_in) {
  return grouped && !exact_mode && rows >= kDsv41PackedMinRows && Dsv41PackedDenseWidth(wo_a_k) &&
         Dsv41PackedBytesFit(rows, grp_in);
}

// Cache policy operand (aux) of gfx11 raw buffer loads: bit 1 is slc, bit 2 is dlc.
// Decode GEMVs (Dsv41Exl3FastGemvBody, Dsv41MoeChunk) read each weight tile once per launch. slc|dlc keeps those
// tiles out of L2 and the 32 MiB MALL, so activations and KV stay resident (hw-plumb phase 1: 58x more L2 hits
// and 3.66x to 3.78x hot-set bandwidth). Kernels that share weight tiles across workgroups (every prefill GEMM,
// and the exact multi-row GEMVs) keep their policy: slc|dlc cost Dsv41DenseK6 41 percent on silicon.
constexpr int kDsv41StreamOnceAux = 6;

}  // namespace crucible::deepseekv41
