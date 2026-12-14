# engine/model/deepseekv41: charter

Geometry, configuration parser, 128 GiB UMA memory planner, NVMe Engram n-gram reader, safetensors and EXL3 loader, exact pure-host reference forward engine, and Wave32 `gfx1151` HIP kernels for the `deepseek_v41` family (`DeepseekV41ForCausalLM`).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kDeepseekV41Flash`, `kDeepseekV41Vision`, and `kDeepseekV41Tiny` descriptors, layer schedule helpers, and fail-closed geometry checks.
- `config.h`: pre-HIP family detector (`IsDeepseekV41Checkpoint`) and fail-closed `config.json` parser (`ParseDeepseekV41ConfigJson`, `LoadDeepseekV41Config`) for `text_config`, `vision_config`, and `quantization_config`.
- `arena_plan.h`: checked byte planner (`PlanDeepseekV41SlotBytes`, `PlanDeepseekV41WorkspaceBytes`, `PlanDeepseekV41MemoryBytes`) for 128 GiB UMA sizing across native FP4/FP8, FP8, and BF16 KV storage tiers.
- `engram_reader.h`: streaming `pread` + `POSIX_FADV_RANDOM` reader for `ngram_embedding.safetensors` (`F8_E4M3` weights and `F8_E8M0` block-32 scales), exact NumPy-compatible `PCG64` hash multipliers, prime bucket layout, and `NgramHashState`.
- `pack_reader.h`: safetensors index and shard loader supporting dense (`BF16`/`F16`/`F32`) and EXL3 `mul1` (`K=1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8`, including `wo_a.slice.{0..7}`).
- `cpu_ref.h`: pure-host reference forward engine covering shifted 4-stream Hyper-Connections, Engram gating, shared-KV sliding-window and 4-source compressed attention, two-level sparse indexer, `o_groups` output projection, `sqrtsoftplus` + `noaux_tc` MoE with asymmetric SwiGLU clamping, DSpark stream-mean tap capture, and zero-replay verify rollback.
- `dspark.h`: pure-host DSpark 3-layer speculative drafter (`mtp.0..2`, non-causal block-parallel attention, sequential `markov_head`, `confidence_head`) and checkpoint loader.
- `stream_loader.h`: bounded-staging (`<= 64 MiB`) single-shard streaming loader with `POSIX_FADV_DONTNEED` eviction and fail-closed validator (`ValidateDeepseekV41Pack`).
- `gpu_weights.h`: 3-arena UMA device weight allocator (`HIP_OK_CLEANUP` RAII) and streaming GPU loader for dense, EXL3 `mul1` (`K=1.5..8`), `wo_a.slice.{0..7}`, and optional DSpark weights.
- `gpu_state.h`: persistent per-slot GPU KV/compressor/indexer/DSpark state, zero-replay rollback buffers, reusable workspace, and overlapped NVMe Engram `pread` prefetch worker thread.
- `gpu_kernels.h`: Wave32 `gfx1151` HIP kernels for all DeepSeek-V4.1 operators, EXL3 `mul1` (`K=1.5..8`), channel-staggered `K=1.5`/`K=2.0` MoE decode GEMV, grouped WMMA prefill, and DSpark drafter stages.
- `gpu_model.h`: full 40-layer GPU forward, chunked prefill, overlapped NVMe Engram prefetch, DSpark proposal, and zero-replay rollback orchestrator.
- `deepseekv41_kernels_tu.hip`: standalone `gfx1151` translation unit compiling all `deepseek_v41` kernels and GPU model entry points for `libcrucible_deepseekv41.so`.

## Invariants

- Pure-host headers (`geometry.h`, `config.h`, `arena_plan.h`, `engram_reader.h`, `pack_reader.h`, `cpu_ref.h`, `dspark.h`, `stream_loader.h`) carry zero HIP dependency and compile on CPU-only hosts under ASan and UBSan.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Includes stay within `model/deepseekv41/` and lower ranks (`gfx1151/`, `exl3/`, `layers/`).
- No cross-family includes into `model/flashnext/`, `model/inkling2/`, or `model/glm5next/`, and zero edits to `engine/engine.hip`.
