# `engine/model/nemochonk/kernels`

Standalone `gfx1151` Wave32 HIP kernel headers for NemoChonk Nano (rank 3).
Parents: [engine/model/nemochonk/README.md](../README.md) · [engine/README.md](../../../README.md).
Benchmarks and probes: [bench/nemochonk_kernels/README.md](../../../../bench/nemochonk_kernels/README.md).

## Interface

- **Formats and scale packing**: `formats.h` (E2M1, E4M3FN, BF16, UE8M0 helpers), `expert_scales.h` (lossless 2-bit UE8M0 scale slabs), and `w2_layout.h` (striped and column-reordered W2 layouts).
- **MXFP4 and dense linear kernels**: `decode.h`, `prefill.h`, `tiled.h`, `panel.h`, `panel_layout.h`, `short_prompt.h`, `sparse_decode.h`, `sparse_prompt.h`, `batch_decode.h`, and `routed_grouped_decode.h`.
- **Grouped projections and head screen**: `g32.h`, `g64.h` (`Q4/Q5/Q6/Q8` grouped decode and prefill), and `head_screen.h` (Q4 vocabulary upper-bound screen with exact rescore).
- **Packed MXFP8 and BF16 Huffman**: `mxfp8.h` (`PackMx8`, `Mx8Project`, `Mx8Panel`) and `huffman.h`, `huffman_wave.h`, `huffman_device.h` (Wave32 Huffman-in-LDS GEMV and `ExpandRows`).
- **Native prefill pipeline**: `native_prefill.h`, `native_tile.h`, `native_wide.h`, `native_huffman_brief.h`, `native_activation.h`, `native_route.h`, `native_gather.h`, `native_experts.h`, `native_expert_pair.h`, `native_expert_sparse.h`, `native_scan.h`, `native_scan_ring.h`, `native_select.h`, `native_select_fp8.h` (direct FP8 DSA index scorer), `native_select_stream.h`, and `native_attend.h`. Short-tail `Q5/Q4/Q6` GDP passes up to 64 rows dispatch through `brief::LaunchDense` (`UseNativeQ5Brief` in `../final_rows.h`).
- **Recurrence, sparse attention, and trees**: `gdp.h` (fused 3-Householder GDP recurrence and wide residual), `dsa.h`, `dsa_select.h`, `dsa_decode_fast.h` (FP8 Lightning indexer and split-K sparse MQA), and `tree_layout.h`.

## Invariants and includes

- Every header holds device code, launch wrappers, and compile-time geometry only. Host orchestration stays in `engine/model/nemochonk/`.
- Every compiled kernel keeps zero register spills and zero scratch bytes (`tools/kernel_regs.py check-spills --strict`).
- Cold weight reads emit `slc dlc` cache controls where required by the decode and prefill probes.
- Includes go down only: other headers in `engine/model/nemochonk/kernels/`, `engine/gfx1151/`, and leaves such as `engine/switches.h`.
- No kernel header includes host model files, another model family, or `bench/`.
- Kernels read no raw environment variables. Host code selects paths through `engine/switches.h`.

## Checks

Build `nemochonk_gpu_tests`, `nemochonk_huffman_gpu`, and `nemochonk_huffman_test` from CMake, or run the standalone probes in [bench/nemochonk_kernels/README.md](../../../../bench/nemochonk_kernels/README.md).
See [docs/NEMOCHONK_DESIGN.md](../../../../docs/NEMOCHONK_DESIGN.md) for the numerical contract.
