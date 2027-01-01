# engine/model/glm5next: charter

Geometry, configuration parser, UMA memory planner, unified paged KV layout, pure-host CPU reference math, and `gfx1151` HIP kernels for the `glm5_next` multimodal family (`Glm5NextForConditionalGeneration`).
Parent: [engine/README.md](../../README.md). User guide: [docs/GLM5.md](../../../docs/GLM5.md). Paged KV math: [docs/UNIFIED_KV_POOL.md](../../../docs/UNIFIED_KV_POOL.md).

## Pure-host files

These 14 headers have no HIP dependency and compile on CPU-only hosts under ASan and UBSan:

- `geometry.h` (leaf; standard library only): compile-time `kGlm5NextFlash`, `kGlm5NextVision`, `kGlm5NextTiny`, and `kGlm5NextVisionTiny` descriptors, 3:1 hybrid schedule, and dimension validation.
- `config.h`: checkpoint detector (`IsGlm5NextCheckpoint`) and fail-closed `config.json` parser (`ParseGlm5NextConfigJson`, `LoadGlm5NextConfig`).
- `arena_plan.h`: checked byte planners (`PlanGlm5NextSlotBytes`, `PlanGlm5NextMemoryBytes`, `PlanGlm5NextWeightArenas`) for 128 GB UMA sizing.
- `kv_pool_layout.h`: unified paged KV geometry (`64`-token pages, `441,344` bytes per page, `512`-page segments, `81,391,616`-byte KDA checkpoints) and bitshift GPU page IDs.
- `scratch_plan.h`: shared 256-byte-aligned workspace and MTP rollback offsets for host preflight and device constructors.
- `prefix_snapshot.h`: portable snapshots and incremental slot cuts for GLM prefill state.
- `draft_chain.h`: draft result structures and selective host readback interfaces for single and batched MTP proposals.
- `projection_policy.h`: host dispatch rules for dense FP16 and DSA indexer WMMA projections.
- `cpu_ref.h`: host FP32 reference for mHC, KDA, NoPE MLA, FP8 latent KV, DSA indexer, MoE, dense MLP, and 1-layer MTP.
- `vision_ref.h`: host FP32 reference for `glm5_next_vision` (3D patch embed, 24-layer ViT with 2D RoPE, `2x2` spatial merge, clamped-SwiGLU projector).
- `vision_cache.h`: image input validation, pixel staging, and SHA-256 content-digest prefix keys.
- `tensors.h`: canonical 151,554-tensor inventory (`ExpectedGlm5NextTensorNames`) and strict-FP32 table (`IsStrictFp32Tensor`).
- `pack_reader.h`: fail-closed EXL3 `mul1` and dense BF16/F16/F32 validator (`ValidateGlm5NextPack`) and host FP32 loader (`LoadTensorF32`).
- `stream_loader.h`: single-shard streaming uploader (`<= 1` open shard fd) with bounded host staging and `POSIX_FADV_DONTNEED` eviction.

## GPU files

These 26 files implement the Wave32 `gfx1151` runtime for `libcrucible_glm5next.so`:

- `gpu_mhc_kernels.h`, `gpu_kda_kernels.h`, `gpu_kda_wy.h`, `gpu_mla_dsa_kernels.h`, `gpu_absorb_query.h`, `gpu_moe_kernels.h`: text trunk kernels for mHC, KDA (including 32-row WY recurrence), MLA/DSA, and MoE/MTP (`SCRATCH=0`).
- `gpu_dsa_fast_kernels.h`, `gpu_dsa_topk.h`, `gpu_dsa_dispatch.h`: DSA index scoring, key selection for 1 to 16 rows, and their dispatch.
- `gpu_batched_graph.h`: batched decode and verify graph. `gpu_lane_ops.h`: DPP lane moves and wave reductions.
- `gpu_vision_kernels.h`, `gpu_vision_attention.h`, `gpu_vision_dense.h`: `glm5_next_vision` kernels, including tiled bidirectional attention and WMMA/FP32 dense projections.
- `gpu_exl3_kernels.h`, `gpu_head_screen.h`, `gpu_block_select.h`, `gpu_prefill_pack.h`, `gpu_prefill_projection.h`: EXL3 `mul1` dispatch (`K=2..8`, `K2.5`/`K3.5`), shared Q2 head screen, prefill packing, and full-tile FP16 WMMA prefill projections.
- `gpu_moe_rows.h`, `gpu_wide_rows.h`, `f16_tiles.h`: multi-row decode kernels for 5 to 32 expert rows, 17 to 32 `K=6` rows, and 1 to 16 F16 rows.
- `gpu_state.h`: `Glm5NextUnifiedKvSlab` paged KV segments, per-slot O(1) KDA and rolling-tail state, MTP rollback buffers, and shared workspace.
- `gpu_weights.h`: 3-arena device weight allocator and validated streaming loader (EXL3 `mul1`, dense BF16/F16/F32, and split EXL3 or dense vision QKV).
- `gpu_model.h`: GPU forward orchestrator for text trunk, multimodal image splice, 1-layer MTP draft, `hipGraph` decode capture, and `glm5_next_vision`.
- `glm5next_kernels_tu.hip`: standalone `gfx1151` translation unit compiling all `glm5_next` kernels for `libcrucible_glm5next.so`.

## Invariants

- The 14 pure-host headers carry zero HIP dependency and compile on CPU-only hosts under ASan and UBSan.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Includes stay within `model/glm5next/`, lower ranks (`gfx1151/`, `exl3/`, `layers/`), and leaf headers (`runtime/sha256.h`, `runtime/pass_wait.h`).
- This module contains no cross-family includes into other `model/*/` folders and requires zero edits to `engine/engine.hip`.
