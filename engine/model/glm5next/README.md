# engine/model/glm5next: charter

Geometry, configuration parser, 128 GB UMA arena and slot-memory planner, and pure-host CPU reference math for the `glm5_next` multimodal family (`Glm5NextForConditionalGeneration`, targeting GLM-5.3-Flash EXL3 `sc_2.60bpw`).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kGlm5NextFlash`, `kGlm5NextVision`, `kGlm5NextTiny`, and `kGlm5NextVisionTiny` descriptors, 3:1 hybrid layer schedule, and dimension validation.
- `config.h`: pre-HIP checkpoint family detector (`IsGlm5NextCheckpoint`) and fail-closed `config.json` parser (`ParseGlm5NextConfigJson`, `LoadGlm5NextConfig`) covering `text_config`, `vision_config`, `linear_attn_config`, and `quantization_config`.
- `arena_plan.h`: pure-host checked byte planner (`PlanGlm5NextSlotBytes`, `PlanGlm5NextMemoryBytes`, `PlanGlm5NextWeightArenas`) for 128 GB UMA tight-headroom sizing (`101.3 GiB` weights, 34-layer KDA state, 11-layer FP8 E4M3 MLA latent KV cache, `kpool=4` compressed DSA indexer, and 1-layer MTP).
- `cpu_ref.h`: exact host FP32 reference implementations for 4-stream mHC Sinkhorn normalization, KDA step-by-step and chunkwise linear attention, NoPE MLA decompressed prefill and absorbed decode, FP8 E4M3FN latent KV quantize/dequantize, DSA pooled Lightning Indexer with interleaved RoPE, `sigmoid` + `noaux_tc` MoE with clamped SwiGLU and ungated shared expert, dense MLP, and 1-layer MTP block.
- `vision_ref.h`: exact host FP32 reference implementation for `glm5_next_vision` (3D patch embed, 24-layer ViT with 2D RoPE and biased QKV/MLP, `2x2` spatial downsample/merge, and clamped-SwiGLU projector to text hidden width).
- `tensors.h`: canonical 151,554-tensor inventory (`ExpectedGlm5NextTensorNames`) and strict-FP32 precision table (`IsStrictFp32Tensor`) matching `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`.
- `pack_reader.h`: fail-closed EXL3 `mul1` and dense BF16/F16/F32 checkpoint validator (`ValidateGlm5NextPack`) and host FP32 tensor loader (`LoadTensorF32`).
- `gpu_mhc_kernels.h`, `gpu_kda_kernels.h`, `gpu_mla_dsa_kernels.h`, `gpu_moe_kernels.h`, `gpu_vision_kernels.h`: standalone Wave32 `gfx1151` HIP kernels for all five GLM-5.3-Flash blocks (`SCRATCH=0`).
- `gpu_exl3_kernels.h`: Wave32 `gfx1151` EXL3 `mul1` linear dispatch reusing `engine/exl3/` (`K=2..8` and half-integer `K2.5`/`K3.5` routed experts).
- `gpu_moe_rows.h`: routed experts of one decode pass with 5 to 32 rows. Each `K=2..4` expert matrix is read once for up to eight rows.
- `gpu_wide_rows.h`: `K=6` projections of one decode pass with 17 to 32 rows. One pass reads the weights once for two WMMA row tiles.
- `f16_tiles.h`: the input and weight loop of the F16 decode projections (router gate, KDA `f_a`, `g_a` and beta, MLA index). The loads of the next tiles go out before the sums of the current ones. The order of the additions is that of a loop over single tiles.
- `gpu_state.h`: contiguous per-slot device state (KDA conv+recurrent, FP8 E4M3FN MLA latent KV, `kpool=4` DSA indexer), MTP KDA rollback buffer, and shared activation/EXL3 scratch workspace.
- `gpu_weights.h`: 3-arena device weight allocator and validated safetensors loader (EXL3 `mul1` + dense BF16/F16/F32, split EXL3 vision `q/k/v_proj` + unquantized `qkv` fallback).
- `gpu_model.h`: full GPU forward orchestrator (text trunk + multimodal `image_token_id` splice, 1-layer MTP speculative draft, and `glm5_next_vision` encoder).
- `glm5next_kernels_tu.hip`: standalone `gfx1151` translation unit launching all `glm5_next` kernels for `libcrucible_glm5next.so`.

## Invariants

- Pure-host headers (`geometry.h`, `config.h`, `arena_plan.h`, `cpu_ref.h`, `vision_ref.h`, `tensors.h`, `pack_reader.h`) carry zero HIP dependency and compile on CPU-only hosts under ASan+UBSan.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Includes stay within `model/glm5next/` and lower ranks (`gfx1151/`, `exl3/`).
- No cross-family includes into `model/flashnext/` or `model/inkling2/`, and zero edits to `engine/engine.hip`.
