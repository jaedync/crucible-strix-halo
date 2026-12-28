# engine/model/inkling2: charter

Rank 3 geometry, pack validation, quantized embedding codec, state sizing, CPU oracle, and `gfx1151` GPU kernels for `inkling2_loop` (Inkling-2-Mini).
Parent: [engine/README.md](../../README.md).
See [Run Inkling-2-Mini](../../../docs/models/inkling2.md) and [GPU checks](../../../tests/inkling2/README.md).

## Files

| File | Role |
| --- | --- |
| `geometry.h` | Leaf header (stdlib only): `kInkling2Mini` and `kInkling2Tiny` descriptors, loop schedule, and cache-slot mapping |
| `family.h` | Pre-HIP checkpoint family check (`IsInkling2Checkpoint`) |
| `quant_embed.h` | ExLlamaV3 1D trellis embedding decoder (`embed.trellis`, `embed.signs`) and `embed_norm` |
| `tensors.h` | Canonical tensor names, strict-FP32 table, `+1` AttnRes offset, `w13` de-interleave, and NVFP4/MXFP8 dequantization |
| `pack_reader.h` | Fail-closed validator and host loader for `kExl3Mul1`, `kUpstreamBlockFp`, and `kDenseBf16` packs |
| `state.h` | 48-application KV cache, `48 x 4` short-convolution rings, and memory sizing helpers |
| `prefix_cache.h` | Bounded host conversation cache keyed by tenant, tokens, and expert route |
| `cpu_forward.h` | Pure-host `FP32`/`BF16` reference forward matching upstream `Inkling2LoopForCausalLM` |
| `arena_plan.h` | Pure-host 3-arena byte planner, KV format helpers, and EXL3 tile repack helper |
| `head_policy.h` | Pure-host `ForwardLogitsMode` enum and head-screening block counts |
| `forward_graph_cache.h` | Pure-host bounded LRU cache and address-bound keys for captured forward graphs |
| `mtp_geometry.h` | DSpark MTP drafter geometry (`kInkling2MiniMtp`, `kInkling2TinyMtp`) and `mtp_config` parser |
| `mtp_pack.h` | Fail-closed 54-tensor DSpark MTP validator and host FP32 loader |
| `mtp_cpu_forward.h` | Host FP32 DSpark MTP oracle (`WarmMtpContext`, `ProposeMtpBlock`) |
| `spec_verify.h` | Pure-host MTP tap collector, bit-exact rollback journal, and speculative verify (`VerifyDraftRows`) |
| `dflash_geometry.h` | DFlash 2 drafter geometry (`kInkling2MiniDFlash`, `incoai/Inkling-2-Mini-DFlash2` `4f9088ea66c2`), tap map, and ring sizing |
| `dflash_pack.h` | Single-file safetensors reader, 81-tensor manifest validator, and host BF16 DFlash 2 loader |
| `dflash_cpu_forward.h` | Host FP32 DFlash 2 oracle (context commit, bidirectional draft, selector lattice, lossless verify) |
| `dflash_device_state.h` | HIP runtime structs for DFlash 2 device weights, BF16 KV ring, and stream workspace (no `__global__`) |
| `gpu_arena.h` | 3-arena HIP device allocator and weight uploader (`Inkling2DeviceWeights`) |
| `gpu_checkpoint.h` | GPU upload of NVFP4/MXFP8 layers, EXL3 projections, DSpark weights, and BF16 output heads |
| `gpu_state.h` | HIP device KV cache (`KvFormat::kBf16` in engine), short-convolution rings, and token workspace |
| `gpu_prefix_snapshot.h` | Packed device snapshot copy for target KV, short-convolution rings, and MTP or DFlash 2 context |
| `gpu_projections.h` | Batched 128-column EXL3 projection descriptors and split-K dispatch kernels |
| `gpu_message_gate.h` | Wave32 message-gate projections preserving serial channel reduction order |
| `gpu_attention_wave.h` | Pipelined Wave32 attention and BF16/FP32 KV unpack helpers for 128-channel Mini heads |
| `gpu_attention_flash.h` | Zero-materialization Wave32 WMMA flash and split-KV attention for prefill and verification |
| `gpu_slot_attention.h` | Multi-slot batched verification flash attention (one workgroup per KV head and slot) |
| `gpu_expert_groups.h` | Device-side expert routing grouping and inverse permutation preserving router order |
| `gpu_packed_experts.h` | Wave32 packed NVFP4/MXFP8 and EXL3 expert kernels preserving FP32 reduction order |
| `gpu_prefill_wmma.h` | Wave32 FP16 WMMA prefill attention and `K = 2..8` EXL3 prefill GEMM kernels |
| `gpu_kernels.h` | Fused Wave32 kernels for QuantEmbedding, AttnRes, MessageGate, ShortConv, QRelClip, and GQA |
| `gpu_moe_kernels.h` | Fused Wave32 kernels for post-attention ShortConv, MoE router/SwiGLU, head softcap, and EXL3 reuse |
| `gpu_forward.h` | Full looped GPU forward pass (`ForwardTokensGpu`) for prefill, chunked decode, and cached decode |
| `gpu_forward_graph.h` | HIP Graph capture and LRU replay for 1 to 8 token decode and verification shapes |
| `gpu_slot_batch.h` | Concurrent multi-slot AR and verify orchestrator for 1 to 8 independent streams |
| `gpu_tree.h` | 31-node DFlash 2 tree verification enqueue and rollback staging |
| `gpu_mtp_state.h` | HIP runtime DSpark MTP device weights, KV state, workspace, and rollback buffer (no `__global__`) |
| `gpu_mtp_kernels.h` | Fused Wave32 DSpark MTP kernels and `WarmMtpContextGpu` / `ProposeMtpBlockGpu` orchestrators |
| `gpu_dflash_kernels.h` | Wave32 DFlash 2 kernels (BF16 linear, grouped conv, ring KV, bidirectional attention, top-K, lattice) |
| `gpu_dflash_runtime.h` | DFlash 2 GPU orchestrators (`CommitDFlashContextGpu`, `ProposeDFlashBlockGpu`) |
| `gpu_kernels_tu.hip` | Standalone `gfx1151` translation unit compiling all Inkling 2 kernels independently of `engine/engine.hip` |

## Prefill and conversation cache

Each `prefill` command runs one pass. Fast mode processes at most 1,280 rows per pass; exact mode keeps its configured width (default 256).
The scheduler can serve another request or cancel between passes, leaving the last complete snapshot intact.
For the C API, call `crucible_session_prefill` again while it returns without a token or completion event.

`--conversation-cache-mib N` stores up to `N` MiB of snapshots (`0` disables; see [Conversation cache](../../../docs/CONVERSATION_CACHE.md)).
Each snapshot uses about 165 MiB plus 32 KiB per token (BF16 target KV).
Short-convolution rings hold 3 rows and sliding KV rings hold 1,024. A snapshot restores only at its exact length when a new prompt extends it.
Keys include tenant, token IDs, and expert routes. Snapshots include MTP or DFlash 2 state when active.
Eviction drops superseded prompts first, then replies whose prompts remain cached, then least recently used conversation ends.

## Target head screening

The Mini EXL3 K6 head stores 201,088 rows with 200,058 valid token rows.
One 2-bit screen table and workspace use 133,182,656 bytes per session and exclude padding before block selection.
Add the `CRUCIBLE_` prefix to switch names below (see [engine/switches.h](../../switches.h#L54-L63)).

In numerics mode B, `HEAD_SCREEN=auto` or `1` enables screening on eligible single-stream decode and verification.
Greedy decode rescores 32 blocks of 128 tokens; bounded sampling rescores 64 blocks with original K6 weights and accumulation order.
Set `HEAD_SCREEN=0` or `EXACT=1` for full projection. Penalties, unsupported sampling settings, batched slots, prefill, dense heads, drafts, and logit copies always use full projection.

## Native DFlash 2 and linear verification

Run the Mini target with `incoai/Inkling-2-Mini-DFlash2` (`config.json` and `model.safetensors`):

```sh
crucible serve "$TARGET" --dflash "$DRAFT" --streams 1 --ctx 4096
```

Set `spec` to 7 for a full proposal or 0 for plain AR.
The target supplies normalized embeddings, features 5, 23, 41, and 48 (post-final-norm), and the output head.
HIP graphs replay 1 to 8 token shapes using a device position word across up to 8 slots with GQA-3.
In fast mode, full attention splits at 4,096 visible keys during verification and 65,536 keys during single-row decode. Exact mode keeps the unsplit path.

Add `--dflash-tree` with `--streams 1` for experimental 31-node tree verification (linear verification stays default).
The plugin uses linear verification when penalties, phase changes, ablation, head screening, or fewer than 32 free context rows apply.

| Prompt | Temperature | Linear tok/s | Tree tok/s | Linear accepted | Tree accepted |
|---|---:|---:|---:|---:|---:|
| Code | 0 | 52.14 | 41.97 | 2.444 | 3.769 |
| Code | 0.8 | 73.74 | 45.36 | 3.846 | 4.250 |
| Math | 0 | 80.96 | 53.94 | 3.846 | 4.727 |
| Math | 0.8 | 68.03 | 45.60 | 3.429 | 3.846 |
| Prose | 0 | 35.14 | 23.77 | 1.172 | 1.583 |
| Prose | 0.8 | 34.77 | 25.79 | 1.250 | 1.864 |

<sub>Medians on gfx1151, ROCm 7.2.4, Mini EXL3 target, BF16 draft, 64 output tokens, seed 371, `CRUCIBLE_EXACT=1`, `CRUCIBLE_HEAD_SCREEN=0`. All 2,304 tree and 2,304 linear tokens matched serial decoding. Accepted counts exclude the bonus token.</sub>

## KV storage and exact decode

The engine rounds target K and V to BF16 (`KvFormat::kBf16`, `2.32 GB` per 64K slot); short-convolution rings and DSpark KV stay FP32.
State constructors default to `KvFormat::kF32`, and mismatched formats throw before launch.
Split attention retains `+0.0` low-part products so BF16 matches FP32 operation order (`test_inkling2_kv_format_gpu.hip`).
Exact decode preserves identical reduction order across 1-token and 4-token passes, keeps router IDs on device, and writes DSpark taps directly into the draft workspace.

## Invariants

- Pure-host headers (`geometry.h`, `family.h`, `quant_embed.h`, `tensors.h`, `pack_reader.h`, `state.h`, `prefix_cache.h`, `cpu_forward.h`, `arena_plan.h`, `head_policy.h`, `forward_graph_cache.h`, `mtp_geometry.h`, `mtp_pack.h`, `mtp_cpu_forward.h`, `spec_verify.h`, `dflash_geometry.h`, `dflash_pack.h`, `dflash_cpu_forward.h`) compile as host C++20 with zero HIP dependency.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Header includes stay inside `model/inkling2/`, `gfx1151/`, `exl3/`, `layers/`, and runtime leaves (`dflash_accept.h`, `dflash_tree.h`, `pass_wait.h`).
- No cross-family includes into `model/flashnext/`, and no edits to `engine/engine.hip` or Flash-Next/Qwen4 binaries.
