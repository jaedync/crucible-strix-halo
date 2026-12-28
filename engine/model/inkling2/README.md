# engine/model/inkling2: charter

Geometry, pack validation, quantized embedding codec, state sizing, CPU reference oracle, and `gfx1151` GPU kernels and 3-arena weight allocator for the `inkling2_loop` model family (Inkling 2 Mini).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kInkling2Mini` and `kInkling2Tiny` descriptors, logical application schedule, and cache-slot mapping.
- `family.h`: pre-HIP checkpoint family check (`IsInkling2Checkpoint`).
- `quant_embed.h`: ExLlamaV3 1D trellis embedding decoder (`embed.trellis` + `embed.signs`) and `embed_norm`.
- `tensors.h`: canonical tensor naming, strict-FP32 table, `+1` attention-residual query offset, `w13` de-interleave, cross-pass query merge, and NVFP4/MXFP8 expert dequantization.
- `pack_reader.h`: fail-closed validation of `kExl3Mul1`, `kUpstreamBlockFp`, and `kDenseBf16` checkpoints plus `F16`/`BF16`/`F32` host loading.
- `state.h`: `48`-application KV cache, `48 x 4` short-convolution ring buffers, and memory sizing helpers.
- `prefix_cache.h`: cache of whole turns, keyed by tenant, tokens and expert route, and the packed host snapshot. See [conversation cache](#conversation-cache).
- `gpu_prefix_snapshot.h`: packed device snapshot of the target KV, the short-convolution rings, and the MTP or DFlash 2 context. It copies only and has no kernels.
- `cpu_forward.h`: exact host `FP32`/`BF16` reference forward pass matching upstream `transformers` `Inkling2LoopForCausalLM`.
- `arena_plan.h`: pure-host 3-arena byte planner (Arena 0 per-layer MoE, Arena 1 attention + unembed, Arena 2 embed + small FP32) and EXL3 tile repack helper.
- `gpu_arena.h`: 3-arena HIP device allocator and weight uploader (`Inkling2DeviceWeights`).
- `gpu_checkpoint.h`: upload of mixed NVFP4 and MXFP8 layers, EXL3 projections and DSpark weights. The GPU keeps BF16 output heads in BF16.
- `gpu_packed_experts.h`: Wave32 expert kernels. These use the device router indices and keep the FP32 reduction order.
- `gpu_state.h`: HIP device KV cache (BF16 rows in the engine, see [KV storage](#kv-storage)), `48 x 4` short-convolution rings, and token workspace (`Inkling2DeviceState`, `Inkling2DeviceWorkspace`).
- `gpu_kernels.h`: fused `gfx1151` wave32 HIP kernels for QuantEmbedding, AttnRes, MessageGate, ShortConv, QRelClip, and GQA attention.
- `gpu_moe_kernels.h`: fused `gfx1151` wave32 HIP kernels for post-attention ShortConv, MoE router/softcapped SwiGLU, final head/logit softcap, dense fallback, and `mul1` EXL3 `K = 2..8` reuse (`engine/exl3/exl3.h`).
- `gpu_forward.h`: full looped GPU forward pass (`ForwardTokensGpu`) for prefill, chunked decode, and cached single-token decode.
- `gpu_kernels_tu.hip`: standalone `gfx1151` translation unit compiling the Inkling 2 kernels independently of `engine/engine.hip`.
- `mtp_geometry.h`: DSpark MTP drafter geometry (`kInkling2MiniMtp`, `kInkling2TinyMtp`), 1M KV sizing, and `config.json` `mtp_config` parser.
- `mtp_pack.h`: fail-closed 54-tensor DSpark MTP validator (`kDenseBf16`, `kExl3Mul1`) and host FP32 loader.
- `mtp_cpu_forward.h`: exact host FP32 DSpark MTP oracle (`WarmMtpContext`, `ProposeMtpBlock` with bidirectional GQA + Markov RNN head).
- `gpu_mtp_state.h`: pure host+HIP-runtime DSpark MTP device weights, KV state, workspace, dense uploader, and speculative rollback buffer (zero `__global__` kernels).
- `gpu_mtp_kernels.h`: fused `gfx1151` wave32 DSpark MTP kernels and `WarmMtpContextGpu`/`ProposeMtpBlockGpu` orchestrators.
- `dflash_geometry.h`: DFlash 2 drafter geometry (`kInkling2MiniDFlash`, pinned to `incoai/Inkling-2-Mini-DFlash2` revision `4f9088ea66c2`), fail-closed `config.json` parser, feature tap map (id `v` is the residual before visit `v`; the last id is the post-final-norm row), ring KV sizing, and shared host+device BF16 helpers.
- `dflash_pack.h`: single-file safetensors reader, 81-tensor manifest validator, and host BF16 loader for the DFlash 2 drafter.
- `dflash_cpu_forward.h`: host FP32 DFlash 2 oracle (context commit, bidirectional block draft with grouped 2-tap convolutions, top-K candidates, after-correction selector lattice, greedy and sampled walks, lossless verify law).
- `gpu_dflash_kernels.h`: `gfx1151` wave32 DFlash 2 drafter kernels (BF16 linear, RMSNorm, grouped conv, fused conv + add + norm, q/k norm + RoPE, ring KV write, bidirectional sliding-window attention, two-stage top-K, selector lattice, path walk).
- `spec_verify.h`: pure-host DSpark MTP tap collector, bit-exact KV/ShortConv rollback journal, and exact keyed-match speculative verify (`VerifyDraftRows`, `SpeculativeStepCpu`).

## Prefill progress

Each `prefill` command runs one pass. The `batch_end` cursor counts all prompt rows through that pass, including restored rows.
Fast mode processes at most 1,280 rows per pass. Exact mode keeps its configured width (256 rows by default).
The scheduler can run another request or close this one between passes.
Closing an incomplete prefill releases the slot and leaves the last complete snapshot intact.

For the C API, call `crucible_session_prefill` again if it succeeds without a token or a completion event.
Only the last pass produces logits. The reported prefill time adds the pass times and excludes the time between calls.

## Conversation cache

`--conversation-cache-mib N` keeps up to `N` MiB of conversation snapshots. `0` stores nothing.

- **Capture.** A session saves the state after prefill, at the end of a turn, and when a client closes a request during decode.
  A row belongs to the snapshot after its token went through the target. The last sampled token of a reply has no row yet.
- **Restore.** The short-convolution rings hold three rows, and the sliding KV rings hold 1,024. A snapshot is therefore usable
  only at its own length. The new prompt must repeat all its rows and have at least one more token.
- **Key.** The tenant, the token IDs and the expert route of each row. Stock and ablated requests have different tenants.
- **Drafts.** The snapshot includes the MTP or DFlash 2 context when the request has one. A snapshot without it leaves the
  draft context empty, and the next pass warms it from the new tokens.
- **Size.** About 165 MiB for each snapshot plus 32 KiB for each token (BF16 target KV).
- **Eviction.** A full cache first drops a snapshot that its client went past: a longer prompt continues all its rows, or the
  next prompt came without its reply. Then it drops a reply whose prompt has its own snapshot, because a miss computes only
  the reply again. The ends of other conversations, and a start that two conversations share, leave last. In each group, the
  least recently used snapshot goes first. A prompt that continues a stored reply shows that the client sends replies back.
  Its next reply then replaces the snapshot of its prompt, so such a conversation needs one snapshot, and any other needs two.
  Two requests with the same text can be two conversations or a retry. When only one of them goes on, the snapshot of that text
  leaves after the replies and before the ends of other conversations.

## Target head screening

The Mini EXL3 K6 head stores 201,088 rows. Only the first 200,058 rows represent tokens.
The GPU builds one 2-bit table per session. It excludes padding before block selection.
The table and workspace use 133,182,656 bytes.

Add the prefix `CRUCIBLE_` to the switch names below. See the [full names in the registry](../../switches.h#L54-L62).

In numerics mode B, set `HEAD_SCREEN` to `auto` or `1` for eligible single-stream decode and verification.
Greedy decoding selects 32 blocks of 128 tokens. Sampling selects 64 blocks at temperature 1, top-p 0.95, top-k 1 through 20 and min-p 0.
The GPU computes the selected scores with the original K6 weights and the same accumulation order as the full head.
Screening can omit a candidate. For full projection, set `HEAD_SCREEN` to `0` or `EXACT` to `1`.

The plugin uses full projection for penalties, other sampling settings, batched slots, prefill and dense heads.
The draft path uses the original head. A logit copy computes the entire requested row from the saved input.

## Native DFlash 2

Use the GPU batch plugin with the Mini target and the matching DFlash 2 directory.
The directory must contain `config.json` and `model.safetensors` from `incoai/Inkling-2-Mini-DFlash2`.

```sh
crucible-server serve "$TARGET" --dflash "$DRAFT" --streams 1 --ctx 4096
```

Set `spec` to 7 for a full proposal or 0 for autoregressive decoding.
The verifier uses the target distribution at each absolute position, including penalties and stop tokens.
The draft uses the same seed and token keys to increase agreement with the target.
The target supplies normalized embeddings, features 5, 23, 41 and 48, and the output projection.
Feature 48 comes after final normalization.

### Experimental tree verification

Use `--dflash-tree` with one stream and the full target head. Set `spec` to 7.
For the measured configuration, set `EXACT=1` and `HEAD_SCREEN=0` with the prefix specified above.

```sh
crucible-server serve "$TARGET" --dflash "$DRAFT" --streams 1 --ctx 4096 --dflash-tree
```

The selector supplies the primary path. The remaining rows hold alternatives from each position, up to 31 proposals plus the anchor.
The target draws one token per position. Only the matched path enters the cache.
With penalties, phase changes, ablation, a screened head, or fewer than 32 free context rows, the plugin uses linear verification.

Linear verification remains the default. These medians use the Mini EXL3 target and the BF16 draft on gfx1151 with ROCm 7.2.4.
Each case used a serial control, three linear/tree/tree/linear groups, 64 output tokens, seed 371 and the full vocabulary.
In exact mode, all 2,304 tree tokens and all 2,304 linear tokens matched serial decoding.
Use exact mode for reproducible tokens. In a separate fast-mode check, tree and linear decoding differed at 78 of 384 positions.
Fast mode uses different projection and expert kernels at different row counts.
The acceptance columns count matched proposals per round, excluding the bonus token.

| Prompt | Temperature | Linear tok/s | Tree tok/s | Linear accepted | Tree accepted |
|---|---:|---:|---:|---:|---:|
| Code | 0 | 52.14 | 41.97 | 2.444 | 3.769 |
| Code | 0.8 | 73.74 | 45.36 | 3.846 | 4.250 |
| Math | 0 | 80.96 | 53.94 | 3.846 | 4.727 |
| Math | 0.8 | 68.03 | 45.60 | 3.429 | 3.846 |
| Prose | 0 | 35.14 | 23.77 | 1.172 | 1.583 |
| Prose | 0.8 | 34.77 | 25.79 | 1.250 | 1.864 |

### Linear verification

The GPU records a HIP graph for each decode or verification shape of one to eight tokens.
Each replay reads the current sequence position from device memory.

A batch can contain up to eight requests. Each request keeps its own position and cache.
In fast mode, three query heads share each KV load for Mini decode and DFlash verification.
Verification computes the relative bias in shared memory from 16 values per query head.

For a single request, fast verification with two to eight rows splits full attention at 4,096 visible keys.
Batched verification splits full attention when the longest slot reaches position 4,096.
The gate and up projection buffer limits the number of partial sums. Single-row decode switches at 65,536 visible keys.
In split full attention, each query has a private final tile. Future values cannot change the rounding of earlier results there.
In fast mode, the verification width and the other slot lengths can change the reduction order.
The graph key includes the split count for each request. Exact mode retains the original attention path.

## KV storage

The engine rounds K and V to BF16 before it stores them. The target cache keeps only the high 16 bits of each value (`KvFormat::kBf16`).
A 64K slot uses 2.32 GB of target KV. The short-convolution rings and the DSpark KV stay FP32.
`KvFormat::kF32` is the default of the state constructor. A forward without activation rounding requires it.
The state, the verification rows, the rollback buffer and the graph key all carry the format. A mix of formats throws before a launch.

The split attention kernel gives the same bits for both formats. Its products with the zero low parts stay in the reduction as `+0.0` operands.
This keeps the operation sequence of the FP32 path. Do not remove these products: `test_inkling2_kv_format_gpu.hip` finds the change.

## Exact decode

The GPU uses the same reduction order for a single token and a group of four tokens.
Each EXL3 workgroup owns one output block of 128 elements.
The router keeps the selected expert IDs on the device.
The last residual operation writes the DSpark taps directly into the draft workspace.
The bidirectional draft pass uses the full block. The recurrent head computes only the requested prefix.

See [GPU checks](../../../tests/inkling2/README.md) for the parity tests and paired benchmark.

## Invariants

- Host headers (`geometry.h`, `family.h`, `quant_embed.h`, `tensors.h`, `pack_reader.h`, `state.h`, `cpu_forward.h`, `arena_plan.h`, `mtp_geometry.h`, `mtp_pack.h`, `mtp_cpu_forward.h`, `spec_verify.h`, `dflash_geometry.h`, `dflash_pack.h`, `dflash_cpu_forward.h`) stay pure host C++20 with zero HIP dependency.
- Includes stay within `model/inkling2/` and lower ranks (`gfx1151/`, `exl3/`).
- No cross-family includes into `model/flashnext/`, and zero changes to `engine/engine.hip` or FlashNext/Qwen4 kernel binaries.
