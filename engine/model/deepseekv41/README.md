# engine/model/deepseekv41: charter

Rank 3 module for `deepseek_v41` (`DeepseekV41ForCausalLM`).
It provides geometry, config validation, UMA and paged-KV planners, NVMe Engram and expert-streaming readers, CPU references, and Wave32 `gfx1151` HIP kernels.
Parent: [engine/README.md](../../README.md).
Guides: [Run DeepSeek V4.1 Flash](../../../docs/models/deepseek.md) · [Design](../../../docs/DEEPSEEK_V41_DESIGN.md) · [Vision](../../../docs/DEEPSEEK_V41_VISION.md) · [Expert streaming](../../../docs/DSV41_EXPERT_STREAMING.md) · [Unified KV pool](../../../docs/UNIFIED_KV_POOL.md).

## Files

| Area | File | Role |
|---|---|---|
| Geometry and config | `geometry.h` | Leaf descriptor (`kDeepseekV41Flash`, `kDeepseekV41Vision`, `kDeepseekV41Tiny`) and schedule checks |
| Geometry and config | `config.h` | Pre-HIP detector (`IsDeepseekV41Checkpoint`), fail-closed `config.json` parser, `ResolveDsv41PrefillPlan` |
| Memory and KV layout | `arena_plan.h` | Checked slot, phase-aliased workspace, vision, rollback, and 128 GiB UMA byte planner |
| Memory and KV layout | `kv_paging.h` | Leaf bitshift page-table addressing for 64-token unified KV pages |
| Memory and KV layout | `kv_pool_layout.h` | Paged KV segment geometry (`4,096` pages, `222.50 MiB`), overflow slots, and turn checkpoints |
| Memory and KV layout | `native_kv.h` | Native FP4 E2M1 latent/index and FP8 E4M3 sliding-window pack/unpack helpers |
| Memory and KV layout | `prefix_snapshot.h` | Portable prefix snapshot serializer for host and device states |
| Checkpoints and Engram | `engram_reader.h` | NVMe `pread` + `POSIX_FADV_RANDOM` Engram reader, 254 MiB `RawRowCache`, `PCG64` hashing |
| Checkpoints and Engram | `engram_prefetch.h` | DeepSeek-V4.1 wrapper around shared `engine/layers/engram_prefetch.h` |
| Checkpoints and Engram | `pinned_host_buf.h` | HIP-pinned host buffer with pageable fallback for Engram prefetch |
| Checkpoints and Engram | `fp8_checkpoint.h` | UE8M0-aware safetensors shard reader for native FP8 checkpoints |
| Checkpoints and Engram | `pack_reader.h` | Fail-closed safetensors loader for dense, FP8, and EXL3 `mul1` (`K=1..8`, `wo_a.slice.{0..7}`) |
| Checkpoints and Engram | `stream_loader.h` | Bounded-staging (`<= 64 MiB`) single-shard streaming validator and uploader |
| Checkpoints and Engram | `device_layout.h` | Device-copyable weight descriptors shared by resident loader and expert store |
| Checkpoints and Engram | `expert_stripe.h` | Unpadded eight-tile packet stripe layout for coalesced MoE weight storage |
| Checkpoints and Engram | `expert_store.h` | Runtime NVMe routed-expert LRU cache, SHA-256 check, compaction, and dirty layer tables |
| CPU reference | `cpu_ref.h` | Pure-host reference forward engine covering all 40 layers, Engram, HC, MoE, and rollback |
| CPU reference | `dspark.h` | Pure-host DSpark 3-layer drafter (`mtp.0..2`, `markov_head`, `confidence_head`) |
| CPU reference | `vision_ref.h` | Pure-host ViT, 3x3 aligner, image validation, and `BuildDsv41CacheKey` |
| Dispatch policies | `prefill_policy.h` | Pure-host dispatch rules for packed/wide linear tiles, MoE heights, and `kDsv41StreamOnceAux` |
| Dispatch policies | `moe_widths.h` | Layer MoE EXL3 width masks and fast/mixed/grouped dispatch predicates |
| GPU weights and state | `gpu_weights.h` | 3-arena UMA device weight allocator and streaming uploader for text and DSpark |
| GPU weights and state | `gpu_state.h` | Per-slot device KV/compressor/indexer/DSpark state, rollback buffers, and workspace |
| GPU weights and state | `decode_graph.h` | Executable HIP graph cache with arena-generation invalidation |
| GPU weights and state | `vision_gpu.h` | Device vision weight arena, phase-aliased scratch workspace, and external TU declarations |
| GPU kernels | `gpu_kernels.h` | Core Wave32 `gfx1151` HIP kernels for attention, indexer, HC, Engram, MoE, EXL3, and DSpark |
| GPU kernels | `decode_fused.h` | Single-launch fused transform and K-split GEMV for `K=5,6` projections (`1..6` rows) |
| GPU kernels | `wide_decode.h` | Up-to-32-row WMMA decode projections sharing one weight stream (`CRUCIBLE_EXACT=0`) |
| GPU kernels | `verify_rows.h` | Bit-exact multi-row (`2..63`) routed-expert verify GEMV reusing one tile decode over `1..6` rows |
| GPU kernels | `hc_decode.h` | Lookahead decode Hyper-Connection input mix and RMSNorm across four 5120-wide streams |
| GPU kernels | `hc_fused.h` | Single-pass fused Hyper-Connection post-residual, mix, and tile kernel for bulk prefill |
| GPU kernels | `hc_fused_math.h` | Shared FP32 element helpers proving exact arithmetic parity for `hc_fused.h` |
| GPU kernels | `prefill_f16.h` | LDS-shared dense FP16 prefill projection for Engram inputs |
| GPU kernels | `prefill_wmma.h` | Packed 128-row EXL3 WMMA prefill projections (`K=5,6`) |
| GPU kernels | `router_wmma.h` | Split-FP16 WMMA prefill router logits (`[rows, 5120] x [5120, 384]`) |
| GPU kernels | `fp8_linear.h` | Native block-scaled `E4M3FN` linear kernels with zero expanded weight buffer |
| GPU kernels | `head_screen.h` | Optional 2-bit `lm_head` block screen with exact K=6 rescore on selected blocks |
| GPU kernels | `indexer_iu4.h` | Hadamard-rotated symmetric INT4 WMMA Lightning Indexer with per-tile FP32 fallback |
| GPU kernels | `tiled_index.h` | Exact FP32 tiled sparse indexer reusing each query load across 8 keys |
| GPU kernels | `split_attention.h` | Split-key sparse attention preserving exact online softmax order |
| Orchestrator and TUs | `gpu_model.h` | Full 40-layer GPU forward, chunked prefill, Engram prefetch, DSpark, and rollback orchestrator |
| Orchestrator and TUs | `deepseekv41_kernels_tu.hip` | Sole `gfx1151` HIP TU compiling text, MoE, and DSpark kernels for `libcrucible_deepseekv41.so` |
| Orchestrator and TUs | `deepseekv41_vision_kernels_tu.hip` | Sole `gfx1151` HIP TU compiling ViT, aligner, and image-scatter kernels |

## Checkpoints and execution contract

- **Checkpoints and Engram:** Flash `1017` reads `ngram_embedding.safetensors` outside the weight index. Flash `1214` reads indexed `engram-*.safetensors` or `ngram_embedding-*.safetensors` shards, or an `external_engram.json` manifest (root or nested `external_engram/` shards). Only projections and norms upload to GPU; raw rows stay on NVMe behind one shared 4-way host cache under `256 MiB`.
- **EXL3 and FP8 widths:** The loader and kernels handle `K in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}` and native `E4M3` block-scaled projections. They also support asymmetric `(K_gu, K_dn)` MoE pairs and per-expert mixed `K`.
- **KV storage:** Native mode stores `288`-byte FP4 compressed latents, `68`-byte FP4 index keys, and `528`-byte FP8 sliding-window rows in both default and exact mode. Batch sessions share `222.50 MiB` segments of `4,096` 64-token pages ([UNIFIED_KV_POOL.md](../../../docs/UNIFIED_KV_POOL.md)).
- **Prefill policy:** For prompts over `140` tokens in default mode, layers `0..19` and layer `20` KV/index run on every row. Decoder attention runs on the last `140` rows, and layer `39` routes only logit rows. Exact mode (`CRUCIBLE_EXACT=1`), full-sequence scoring, verification, and short prompts run all 40 layers. A completed turn (`decoder_window_valid == true`) continues all 40 layers when a follow-up adds fewer than `140` tokens.
- **Routing, sampling, and constraints:** Thinking-only `think_moe_top_k` (`1..=min(32, n_routed_experts)`) and `think_moe_alpha_norm` apply Eq. 4 normalization during `<think>` and return to `k = 6` after `</think>` (DSpark trims drafts at `</think>`). Multi-token DSML boundaries (`1..16` tokens) use allocation-free KMP matching on committed tokens. `top_logprobs` (`1..=20`, `max_tokens = 1`, `temperature = 0`) forces `HeadScreenHint::kExact`. Structured output runs through `crucible-grammar-helper` and vendored `xgrammar`, trimming illegal drafts with `CutDrafts` before verification.

## Invariants

- Pure-host headers compile on CPU-only hosts under ASan and UBSan with zero HIP dependency. This set covers `geometry.h`, `config.h`, `arena_plan.h`, `kv_paging.h`, `kv_pool_layout.h`, `prefill_policy.h`, `moe_widths.h`, `hc_fused_math.h`, `expert_stripe.h`, `engram_reader.h`, `engram_prefetch.h`, `fp8_checkpoint.h`, `pack_reader.h`, `stream_loader.h`, `cpu_ref.h`, `dspark.h`, `prefix_snapshot.h`, `vision_ref.h`, and host-guarded `native_kv.h`.
- `geometry.h` is a rank 3 leaf and includes only C++ standard library headers.
- Includes stay within `model/deepseekv41/`, lower ranks (`gfx1151/`, `exl3/`, `layers/`), and leaf headers (`engine/switches.h`, `engine/runtime/fatal.h`, `engine/runtime/meminfo.h`, `engine/runtime/pass_wait.h`, `engine/runtime/sha256.h`).
- Zero cross-family includes into other `engine/model/` directories, zero edits to `engine/engine.hip`, and zero `-fgpu-rdc` (all `__global__` kernels compile solely in `deepseekv41_kernels_tu.hip` and `deepseekv41_vision_kernels_tu.hip`).
