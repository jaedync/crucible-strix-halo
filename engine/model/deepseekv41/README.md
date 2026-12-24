# engine/model/deepseekv41: charter

Geometry, configuration parser, 128 GiB UMA memory planner, NVMe Engram n-gram reader, safetensors and EXL3 loader, exact pure-host reference forward engine, and Wave32 `gfx1151` HIP kernels for the `deepseek_v41` family (`DeepseekV41ForCausalLM`).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kDeepseekV41Flash`, `kDeepseekV41Vision`, and `kDeepseekV41Tiny` descriptors, layer schedule helpers, and fail-closed geometry checks.
- `config.h`: pre-HIP family detector (`IsDeepseekV41Checkpoint`) and fail-closed `config.json` parser (`ParseDeepseekV41ConfigJson`, `LoadDeepseekV41Config`) for `text_config`, `vision_config`, and `quantization_config`.
- `arena_plan.h`: checked byte planner (`PlanDeepseekV41SlotBytes`, `PlanDeepseekV41WorkspaceBytes`, `PlanDeepseekV41MemoryBytes`) for 128 GiB UMA sizing across native FP4/FP8, FP8, and BF16 KV storage tiers.
- `engram_reader.h`: SSD row reads with `pread` and `POSIX_FADV_RANDOM`, NumPy-compatible `PCG64` hash multipliers, and prime buckets.
- `pack_reader.h`: safetensors index and shard loader supporting dense (`BF16`/`F16`/`F32`) and EXL3 `mul1` (`K=1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8`, including `wo_a.slice.{0..7}`).
- `cpu_ref.h`: pure-host reference forward engine covering shifted 4-stream Hyper-Connections, Engram gating, shared-KV sliding-window and 4-source compressed attention, two-level sparse indexer, `o_groups` output projection, `sqrtsoftplus` + `noaux_tc` MoE with asymmetric SwiGLU clamping, DSpark stream-mean tap capture, and zero-replay verify rollback.
- `dspark.h`: pure-host DSpark 3-layer speculative drafter (`mtp.0..2`, non-causal block-parallel attention, sequential `markov_head`, `confidence_head`) and checkpoint loader.
- `prefix_snapshot.h`: pure-host compact portable prefix snapshot (`Dsv41PrefixSnapshot`) serializing occupied KV, indexer, compressor state, optional DSpark window, and Engram hash history for both host and device states.
- `stream_loader.h`: bounded-staging (`<= 64 MiB`) single-shard streaming loader with `POSIX_FADV_DONTNEED` eviction and fail-closed validator (`ValidateDeepseekV41Pack`).
- `gpu_weights.h`: 3-arena UMA device weight allocator (`HIP_OK_CLEANUP` RAII) and streaming GPU loader for dense, EXL3 `mul1` (`K=1..8`), `wo_a.slice.{0..7}`, and optional DSpark weights.
- `gpu_state.h`: persistent per-slot GPU KV/compressor/indexer/DSpark state, zero-replay rollback buffers, reusable workspace, and overlapped NVMe Engram `pread` prefetch worker thread.
- `gpu_kernels.h`: Wave32 `gfx1151` HIP kernels for all DeepSeek-V4.1 operators, EXL3 `mul1` (`K=1..8`), channel-staggered `K=1..3` MoE decode GEMV, grouped WMMA prefill, and DSpark drafter stages.
- `verify_rows.h`: expert projections for two or more rows. One task decodes each EXL3 tile once for up to six rows with a compile-time row count, so both modes keep the same bits.
- `decode_fused.h`: one launch for the input transform, the K-split GEMV and the output transform of K=5 and K=6 projections with 1 to 6 rows. One launch can hold up to eight projections (`wq_a` with `wkv`, the eight `wo_a` groups, the shared expert pair). The bits equal the separate launches; exact mode keeps the general path.
- `hc_decode.h`: the hyper-connection input mix with its RMS norm for four streams of 5120 values. The loads go out ten steps ahead, and the bits equal the generic kernel.
- `prefill_f16.h`: the dense FP16 prefill projection (Engram inputs). Four waves share each input and weight tile through LDS. The order of the additions is that of one wave for each tile, so the bits are equal.
- `gpu_model.h`: full 40-layer GPU forward, chunked prefill, overlapped NVMe Engram prefetch, DSpark proposal, and zero-replay rollback orchestrator.
- `deepseekv41_kernels_tu.hip`: standalone `gfx1151` translation unit compiling all `deepseek_v41` kernels and GPU model entry points for `libcrucible_deepseekv41.so`.

## Flash checkpoints

Use `crucible serve <checkpoint>` with the checkpoint directory or the Hub repository and revision.
Keep the complete index and all shards together.

- Flash 1017 uses `ngram_embedding.safetensors` outside the weight index.
- Flash 1214 lists two `engram-*.safetensors` files in the index. The reader also accepts indexed `ngram_embedding-*.safetensors` files.
  It reads the F8_E4M3 rows and F8_E8M0 scales from the files that the index specifies.
  Only the projections and normalization weights go to the GPU. The loader expands the FP8 projection in bounded chunks.

The gate and up projections share one width. The down projection can use a different width.
The fused decode and grouped prefill kernels use the width of each projection.
For mixed widths across experts in one layer, the GPU uses the exact per-width path.

## Thinking-only dynamic MoE routing

DeepSeek-V4.1 supports per-request `think_moe_top_k` (`1..=min(32, n_routed_experts)`) and `think_moe_alpha_norm` during the `Thinking` phase.
On Flash (`n_routed_experts = 384`, native `k = 6`), the router computes `s_e = sqrt(softplus(z_e))` (`scoring_func = "sqrtsoftplus"`), ranks experts by `s_e + bias_e` (`noaux_tc`), selects the top `r = think_moe_top_k` experts, and computes Eq. 4 normalized weights:

- When `think_moe_alpha_norm = true`, the denominator sums the top `k` (native `num_experts_per_tok`) unbiased scores `Z_k = sum_{j < k} s_{e_j}`, so `w_i = routed_scaling_factor * s_{e_i} / (Z_k + 1e-20)` for `i < r`.
- When `think_moe_alpha_norm = false`, the denominator sums the top `r` unbiased scores `Z_r = sum_{j < r} s_{e_j}`.
- When `r == k`, both paths collapse to stock `k = 6` routing with zero ULP difference and zero extra kernel launches.
- After `</think>`, generation returns to native `k = 6` routing. DSpark verification trims drafts at `</think>` when `r != k` so speculative and non-speculative decoding match bit-for-bit.
- Workspace sizing reserves `max(T * K_max, blk_min * min(32, n_routed_experts))` routed slots, adding zero bytes at production Flash prefill widths (`T >= 32`) while chunking wider thinking prefills inside the allocated workspace.

## Phase sampling, `top_logprobs`, and `xgrammar` constraints

- Multi-token DSML tool boundaries (`tool_start_ids`, `tool_end_ids`, 1 to 16 tokens) use allocation-free KMP matching on committed tokens in `sampling::Phases::Step`. Rejected DSpark drafts never advance the phase cursor.
- `top_logprobs` (`1..=20`, requiring `max_tokens = 1` and `temperature = 0`) scores raw FP32 logits before penalties and forces `HeadScreenHint::kExact`.
- Structured output (`constraint` and `constraint_from`) runs lazily through Crucible's embedded `crucible-grammar-helper` and vendored `xgrammar` (`LoadConstraintVocab` with dynamically extracted `</think>` and `｜DSML｜` IDs). DSpark trims illegal drafts via `CutDrafts` before verification and ends dead-end grammars with a recoverable error without poisoning the session.

## KV storage for Flash

The GPU stores one 288-byte row per compressed latent and one 68-byte row per index key.
Both formats store two E2M1 values per byte, with the even dimension in the low nibble.
The scales follow the values. Latents use E4M3 per 16 dimensions. Keys use UE8M0 per 32 dimensions.
Each window row holds 512 E4M3 values and 16 UE8M0 scales.
The target and DSpark use the same window format, including in exact mode.
Each partial compressor group keeps its FP32 values and scores.

The Engram reader shares one four-way cache across slots for the life of the open table.
It stores raw 256-byte rows and eight scale bytes per row.
The cache, tags, locks and counters use less than 256 MiB in total.

## Prefill for Flash

For a prompt longer than 140 tokens, the default GPU session runs layers 0 through 19 on every row.
Layer 20 also writes compressed KV and index keys for every row.
The decoder computes attention for the final 140 rows.
Layer 39 runs routed experts only for rows that produce logits.
The layer keeps the original batch size for the router and shared projections to preserve the arithmetic.
Those rows still use the full compressed history.
The local decoder window starts empty and has 128 entries after the first 128 rows.
DSpark uses the same absolute positions for its last 128 entries.

This approximation can change logits and generated tokens.
Use exact mode to run all 40 layers on every token.
Full-sequence scoring, verification and short prompts also use all layers.
The chunk size controls progress updates, not the start of the decoder window.

Keep an unfinished prefill with its request.
A completed prompt or completed turn holds a full 128-token local decoder window (`decoder_window_valid`).
When a follow-up appends fewer than 140 tokens to a complete decoder window, all 40 layers continue directly from that window.
When a follow-up appends 140 or more tokens, fast prefill skips decoder layers until the new 140-token tail.
An encoder-only prefix snapshot (`decoder_window_valid == false`) is eligible only in fast mode when the new suffix is at least 140 tokens.
In exact mode, every snapshot holds full-stack state and restores with zero ULP difference against cold execution.

## Invariants

- Pure-host headers (`native_kv.h`, `geometry.h`, `config.h`, `arena_plan.h`, `engram_reader.h`, `pack_reader.h`, `cpu_ref.h`, `dspark.h`, `prefix_snapshot.h`, `stream_loader.h`) carry zero HIP dependency and compile on CPU-only hosts under ASan and UBSan.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Includes stay within `model/deepseekv41/` and lower ranks (`gfx1151/`, `exl3/`, `layers/`).
- No cross-family includes into `model/flashnext/`, `model/inkling2/`, or `model/glm5next/`, and zero edits to `engine/engine.hip`.
