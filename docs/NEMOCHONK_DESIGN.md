# NemoChonk Nano: text and vision inference contract

The target is [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
This document specifies the checkpoint, arithmetic, scheduling, caching, vision, and memory reservation contract.
For generic server flags and cache policies, see [SERVER.md](SERVER.md), [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md), and [CONVERSATION_CACHE.md](CONVERSATION_CACHE.md).

The default `gfx1151` path packs projections at load time and loads the `native_prefill` overlay (`NativePrefill::kAll`, `+2,688 MiB`) in non-exact mode (`CRUCIBLE_EXACT=0`).
The overlay reserves `1,280 MiB` for exact MXFP8 weights and `1,408 MiB` for compact `Q5/Q4/Q6` GDP weights; MoE, indexer, and GDP logit prefill reuse `Q8_G64`.
Pass `CRUCIBLE_NEMO_TRUNK=native_prefill=off` (or `CRUCIBLE_NEMO_TRUNK=<dir>,native_prefill=off` with `full-k54`) to disable the overlay.

In the packed arena, GDP inputs use Q4, dense and shared FFNs use Q5, and GDP outputs and DSA projections use Q6.
Each group of 32 weights shares one least-squares signed BF16 scale.
The router, routed down and up projections, indexer, and first 65,536 output IDs use `Q8_G64`; the other 196,608 output IDs use Q6 with 32-weight scales.
Both modes keep MXFP4 weight codes.
Non-exact mode packs UE8M0 scales losslessly: W1 stores a base exponent and twelve 2-bit deltas per word, and W2 stores sixteen 2-bit deltas from 119.
A tagged word selects a raw block on outliers or tag collisions so each projection reads the exact exponents.
`CRUCIBLE_EXACT=1` keeps raw scales, exact MXFP8 weights, and lossless BF16 Huffman projections.

Sources: [Mistral's inference code](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia),
its `common/layer_pattern.py` and `transformers_utils/configs/mistral.py`, and
[mistral-common 1.13.1](https://pypi.org/project/mistral-common/1.13.1/) (`InstructTokenizerV15`).

## On disk

The pinned revision contains `params.json`, `tekken.json`, and `consolidated.safetensors.index.json`.
The index maps 60,861 tensors to four shards.
Lengths below exclude the 8-byte little-endian header-length prefix:

| Shard | JSON bytes | Payload bytes | U8 | BF16 | F32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,132,120 | 19,996,504,714 | 18,700 | 444 | 141 |
| 2 | 2,489,560 | 19,976,059,410 | 22,260 | 318 | 0 |
| 3 | 1,880,672 | 19,996,831,516 | 16,408 | 554 | 0 |
| 4 | 228,448 | 3,314,456,070 | 2,024 | 12 | 0 |

The executable schema lives in [schema.h](../engine/model/nemochonk/schema.h).
The loader validates every tensor name, dtype, shape, shard assignment, and byte interval, and requires the pinned `params.json` bytes.
Each payload starts at byte `8 + header_length`.
The loader opens one shard at a time with a 64 MiB transfer buffer.
With `--no-vision`, it validates vision tensor headers and skips their payloads.

By default, `crucible serve` loads the `3,339,231,232`-byte BF16 vision tower and reserves a fixed `553,648,128`-byte (`528 MiB`) GPU scratch arena across all pass sizes.
If UMA memory cannot fit the tower, automatic startup drops vision with a one-line notice and serves text only.
Pass `--vision` to require vision or `--no-vision` to reclaim memory.
Projected `[N_img, 3072]` embeddings replace `[IMG]` (`10`) rows before the three residual stream copies.
The plugin ABI stays at v1.

The 72 symbols in `hybrid_layer_pattern` define 40 mixers and 32 feed-forward layers.
Use zero-based symbol indices as `layers.i.` prefixes; each `E` uses the preceding mixer's index.
Dense layers sit at 1, 3, 69, and 71.
The eight `*` mixers sit at 5, 12, 21, 30, 39, 48, 57, and 64, each with its own indexer.
The other 32 mixers use GDP.
All matrix shapes are `[output, input]`:

| Relative name | Shape and storage |
| --- | --- |
| `tok_embeddings.weight`, `output.weight` | Separate BF16 `[262144,3072]` matrices |
| `norm.weight`, `attention_norm.weight`, `ffn_norm.weight` | BF16 `[3072]` |
| `{attention,ffn}_connection.{reader.read_logit,writer.write_logit,writer.discount.retention_logit}` | BF16 `[3]` each |
| GDP `attention.{wq,wk,wv,wo_gate,w_decay,w_beta}.weight` | BF16 `[3072/9216/4608/1536/24/72,3072]` |
| GDP `attention.{q,k,v}_conv1d.weight` | BF16 `[3072/9216/4608,4]` |
| GDP `attention.decay.{A_log,dt_bias}`, `attention.o_norm.weight`, `attention.wo.weight` | BF16 `[24]`, `[1536]`, `[3072,1536]` |
| DSA `attention.{wq,wk,wv,wo}` | Scaled `[4096,3072]`, `[256,3072]`, `[256,3072]`, `[3072,4096]` |
| DSA `attention.indexer.{wq_b,wk,weights_proj}` | Scaled `[512,3072]`, BF16 `[128,3072]` and `[4,3072]` |
| DSA `attention.indexer.{q_input_norm,k_norm}.{weight,bias}` | BF16 `[3072]` and `[128]` |
| `ffn.ffn.{w1,w2}`, `shared_experts.{w1,w2}` | Scaled `[H,3072]` and `[3072,H]`, `H=12288` or `4096` |
| `shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm.weight` | BF16 `[3]`, `[3072]` |
| `gate.weight`, `router_biases` | BF16 `[512,3072]`, F32 `[512]` |
| `routed_expert_{down_proj,norm,up_proj}.weight` | BF16 `[768,3072]`, `[768]`, `[3072,768]` |
| `experts.j.{w1,w2}.weight` | U8 `[4096,384]`, `[768,2048]`, `j=0..511` |
| `experts.j.{w1,w2}.weight_scale` | U8 `[4096,24]`, `[768,128]` |
| `mtp_linear`, `mtp_norm{,_e,_h}.weight` | Scaled `[3072,6144]`, BF16 `[3072]` |

## Arithmetic

Each scaled matrix stores BF16 `.weight[N,K]` and F32 `.qscale_weight[N,K/32]` on disk.
The 49,152 scales in `layers.5.attention.indexer.wq_b` are powers of two from `2^-14` to `2^-11`.
Always use the supplied weight scales; do not re-estimate them.

- **E2M1**: take the low nibble first. Bit 3 is the sign; bits 0..2 select `0, 0.5, 1, 1.5, 2, 3, 4, 6`. Multiply by the UE8M0 scale `2^(byte-127)` per 32-column group (byte `255` is NaN).
- **E4M3FN**: bit 7 is the sign; magnitude is `(1+mantissa/8)*2^(exponent-7)` for nonzero exponent, or `mantissa/512` for exponent 0 (`exponent=15, mantissa=7` is NaN). Quantize with `Q(x,s)=s*E4M3FN_RNE(clamp(x/s,-448,448))` (ties to even; zero block gives zero). Round dynamic `max(abs(x))/448` up to a power of two. Use groups of 32 for MX projections and 128 for FP8 index and KV caches.
- **Projections and norms**: compute `x W^T` with FP32 accumulation and BF16 activation boundaries. The router and output head return FP32 logits. Only scaled and routed projections use MX activation rounding. Use `RMS(x,g)=g*x/sqrt(mean(x*x)+1e-5)`. Indexer LayerNorm subtracts the mean first with `eps=1e-6` and an additive bias.

### Wide residual and GDP

Initialize all three streams with the token embedding.
Read `sum_s sigmoid(read_logit[s])*stream[s]` and apply RMSNorm.
For update `u`, write `stream[s] = (1-0.1*sigmoid(-retention_logit[s]))*stream[s] + 2*sigmoid(write_logit[s])*u`.
Apply `wide_residual_readout.read_logit` and `norm.weight` before the output head.

For each GDP channel, compute `SiLU(sum_{i=0..3} tap[i]*x[t-3+i])` on raw Q, K, and V projections with zero-padded history (`SiLU(x)=x*sigmoid(x)`).
Reshape K and V by head, update index, then coordinate.
Normalize Q and each K with `x/sqrt(dot(x,x)+1e-6)`.
Keep one FP32 matrix `S[64,128]` for each of the 24 heads:

1. Compute `d = -exp(A_log)*softplus(w_decay*x + dt_bias)`, using `softplus(z)=z` for `z > 20`.
2. Multiply `S` by `exp(d)` once per token.
3. For `j = 0, 1, 2`, update `S = S + sigmoid(beta_logit[j])*(v[j]-S*k[j])*k[j]^T`.
4. Compute `S*q/sqrt(128)`, multiply by `SiLU(wo_gate*x)`, apply group-64 RMSNorm, and project with `wo`.

### Sparse MQA

Sparse MQA uses no positional rotation.
Compute index queries with `wq_b(LayerNorm(x))`, keys with `LayerNorm(wk(x))`, and four head weights with `weights_proj(x)` scaled by `1/sqrt(4*128)`.
For each visible position `j`, sum `scaled_weight[h]*ReLU(dot(iq[h],ik[j]))` across heads using FP8 index vectors.
Select the top 2,048 positions (or the full causal prefix if shorter), preferring earlier positions on ties.
All 16 query heads share those positions and the single K/V head.
Compute `softmax_j(dot(q[h],k[j])/16)`, sum V, concatenate heads, and project with `wo`.

### Dense FFN, shortcut MoE and MTP

Use `A(x)=max(0,16*tanh(x/16))^2` and `FFN(x)=w2*A(w1*x)` for dense, routed, and shared experts.
Read the shortcut from pre-mixer streams and apply `shortcut_moe_pre_norm` to get `z`.
Select 10 experts by `sigmoid(gate*z) + router_biases`, then normalize their unbiased sigmoid scores to sum to `3.16`.
Project `z` to 768, sum weighted expert outputs, apply `routed_expert_norm`, and project back to 3,072.
Add the post-mixer shared FFN before the wide residual write.
Routed activation rounds the clamp to BF16 before squaring; dense and shared activations round after squaring.
Target updates accumulate in FP32 before the wide write; MTP rounds the combined update to BF16.
Native RMS rounds the normalized vector to BF16 before gain; wide RMS applies gain first.

All draft steps reuse `mtp_layers.0.` on one residual stream and share the target embedding and output head.
Project `[RMS_e(embedding[t+1]), RMS_h(hidden[t])]`, starting from the final normalized target hidden state.
Apply sparse attention, shortcut MoE, shared FFN, and `mtp_norm`.
Draft KV uses BF16 and its index uses FP8.
Only target draws commit.
On rejection, the GPU restores the GDP snapshot at the last accepted input; the CPU restores saved GDP bytes and replays accepted inputs.

In one slot, the server defaults to MTP-5 for greedy requests and MTP-3 for sampled requests.
Multi-slot sessions default to MTP-3.
Disable MTP with `--mtp-window 0` or `"spec": 0`.
In one slot, a linear draft needs lead `>= 2` to continue and `>= 3` on both prior steps for a third proposal.

With one GPU slot and the vendor sampler, MTP-3 can run a tree of up to 6 target rows.
That tree holds the root and up to 2 extra leaves.
Default mode supports `spec=4` (up to 7 rows) and `spec=5` (up to 8 rows).
Each leaf competes with the primary proposal at the root or first step.
One pass emits at most `spec + 1` tokens.
Sparse queries mask siblings before selection, and dense queries pack ancestors in serial order.
GDP reloads the parent state and 3 convolution inputs for each leaf.
A target draw selects a branch; a mismatch emits the target draw and ends verification.
When a leaf wins, its state replaces the rejected sibling and commits its latest convolution input with the parent's prior two.

With multiple slots, minimum draft leads are 2, 3, and 4 (a lead under 3 ends the window).
Default mode uses MTP-3 through 5 active requests, MTP-2 at 6 or 7, and MTP-1 at 8 to stay inside the 32-row packed cap.
Above 8 active requests, default mode uses AR decode.
Exact mode keeps MTP-3 through 8 active requests and uses AR decode above 8.

The draft head uses Q4 for the first 16,384 IDs.
For each remaining 32-ID band, it scores one candidate with target weights, ranked by the previous committed row.
For eligible greedy, DRY-guarded, constrained, or min-p draws at widths 1..32, a Q4 screen bounds all 262,144 target scores.
Each bound uses the residual norm, hidden norm, and a rounding margin.
It keeps ties and nonfinite bounds, skips only IDs strictly below the exact lower bound plus margin, and rescores survivors with Q8 or Q6 weights.
Full-logit requests recompute the complete row from the saved hidden vector.

Under the vendor sampler, target and draft share one random key per `(seed, position, token_id)` and pick the largest `p_i / (-log U_i)` after filtering.
Draft proposals change only how many rows commit per pass.

## Prompt lookup

Pass `--lookup 7` to propose up to 7 tokens from a matching prompt or output suffix before MTP (default `0`).
The index verifies token IDs after a hash match (minimum 8 IDs, longest match up to 32 IDs, latest match on ties).
A hit replaces MTP for that pass; a miss keeps MTP.
Each request can propose at most `floor(32 / active) - 1` tokens within its output limit.
Rejected rows do not advance recurrent state, attention visibility, or visible logits.

Run `python3 tools/bench_nano_lookup_p1.py "$CHECKPOINT" > nano.json` to compare depths 0 and 7.
The benchmark runs four isolated single-slot servers (`0, 7, 7, 0`) and enforces token parity with a 99.5% speed floor.
With `CRUCIBLE_SPEC_STATS=1`, the plugin logs one `spec_stats` line per completed speculative request (`rows`, `lookup_steps`, `lookup_probes`) to stderr.

## Concurrent decode

Use `--streams 1` through `--streams 16`.
When `--streams` is omitted, the server auto-fits up to `8` streams on `128 GB`, `4` on `96 GB`, and `2` on `64 GB`.
All slots share one context limit (`1,048,576` tokens by default) over one unified paged KV pool ([UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md)):

```sh
crucible serve "$CHECKPOINT" --streams 8
crucible serve "$CHECKPOINT" --streams 4 --ctx 262144
```

Each slot owns independent GDP, anchor, page table, and sampling state.
A decode pass concatenates active windows in request order so trunk and head share weight reads.
W1 and W2 share one route permutation without changing each token's 10-expert sum order.
Only committed rows appear in the logit API; an interrupted pass publishes zero rows.

Default builds (`NEMOCHONK_PREFILL_16K=ON`) process up to `16,384` prompt rows per uncontended pass.
Configure `-DNEMOCHONK_PREFILL_16K=OFF` for `4,096` rows, or add `-DNEMOCHONK_WIDE_PREFILL=ON` for `8,192` rows.
With an active decoder and layer-boundary interleaving (`SupportsLayerInterleave()` in non-exact builds), a contended chunk runs up to `2,048` rows.
Active decoders step at layer boundaries inside that chunk.
Without layer interleaving, or on tails under `256` rows, contended prefill caps at `512` rows (`256` rows in exact mode).
Those fallback chunks run one decode pass before the chunk.
Interleaving never interrupts a speculative update.

With interleaving enabled, a solo active decoder with at most `512` tokens left can receive extra decode steps.
This applies on the `512`-row or `2,048`-row contended grid when every pending prompt has more than `4,096` rows left and none is a continuation.
The burst stops after `32` extra steps or `750 ms`, checking output room and cancellation between steps.
In `crucible_prefill`, `chunk_rows` counts computed prompt rows and excludes cache-copied rows.

At 128 rows or more in non-exact mode, packed projections use 128-row BF16 panels.
Only the last scratch panel carries zero padding; stores mask out padding, and attention, routing, GDP, and checkpoints use only prompt rows.
A partial 64-token page can still take a separate pass after a grid checkpoint.

## Structured output and logprobs

The plugin compiles native `xgrammar` constraints (`json_schema`, `json_object`, and Tekken v15 `[TOOL_CALLS]`/`[ARGS]` tool grammars) from `tekken.json`.
Strict tools keep their schemas; other tools share one `{"type":"object"}` node with precomputed JSON object masks so 64 tools compile nearly as fast as one.
Without an explicit user grammar, the server sets `"implicit":1` (`Constraint::OnlyCalls`) so thinking keeps control tokens and can close with `[/THINK]`.
A 3-state reasoning gate handles optional `[THINK]` (`34`) and `[/THINK]` (`35`) spans and masks Tekken control tokens during constrained reasoning.
The gate works with MTP and multi-slot serving.
`/v1/completions` supports `top_logprobs` (`0..20`, `max_tokens: 1`, `temperature: 0`, `stream: false`, no active constraint) via `Model::Logits(0)`.

## Prefix reuse

The server reserves `2,048 MiB` for host snapshots by default (`--conversation-cache-mib 0` disables them; `--slot-resume 0` uses only host snapshots).
Each lookup checks the tenant, image digests, and every prefix token ID; see [CONVERSATION_CACHE.md](CONVERSATION_CACHE.md) for bypass and refresh modes.
Each snapshot stores the GDP bank, final hidden row, target KV, draft KV (one row shorter), index keys, and token IDs.
The last emitted token still needs a forward pass; a full prompt hit runs only the output head.

By default (`CRUCIBLE_NEMO_REUSE_REPLY=1`), the packed GPU backend reuses committed decode state directly across turns (including replies over 512 tokens with multiple slots).
It skips `FinishTail` rebase at release, omits per-slot `32 MiB` prompt rebase banks, and canonicalizes completed decode pages live.
It also enables periodic 512-token `.gdp` checkpoints under `--state-dir` and isolates spill keys with `|reply=decode`.
Decode GEMV and prefill WMMA use different reductions, so follow-up logits can differ slightly from cold prefill.
A 12-turn, 36,545-token check measured flat divergence with zero compounding drift against `CRUCIBLE_EXACT=1`.
Appends to held requests follow the same rule; `CRUCIBLE_NEMO_REUSE_REPLY=0` disables `append` and restores `FinishTail` rebase (with the 512-token multi-slot rebase cap).
`CRUCIBLE_EXACT=1` ignores `CRUCIBLE_NEMO_REUSE_REPLY` and reuses exact decode state with bitwise parity to cold prefill.

### Routed replies (`-prime`, `think_moe_top_k` other than 10)

A routed request prefills prompts with 10 experts and runs thinking with `think_moe_top_k`, so reply state differs from native state.
In paged mode, the backend records every row where routing switched between native and routed experts.
Each 64-token block hashes the native tenant, `top_k`, `alpha_norm`, and all earlier switch points into its tenant key.
Blocks before the first switch keep the native tenant.
Off-grid GDP checkpoints store the same switch history, and later blocks chain from the native parent page without copying prompt pages.

1. **First routed turn**: prompt pages and checkpoints stay native; reply pages publish on release.
2. **Next turn on the same route**: lookup picks the longest match across the native chain and known histories. Ties break by fewer disk reads, then native. New prompt rows run with 10 experts inside that history's tenant.
3. **Different route or native `k=10`**: lookup stops at the native prompt.
4. **LIFO pause**: pause records the history under `pause_id` (`slot_generation`); resume replays missing rows with their prior experts (without `pause_id`, it picks the newest matching pause).
5. **Periodic checkpoints and restart**: fresh routed requests with `cache_control: auto` write 512-token checkpoints under `--state-dir` (resumed requests skip them). In-memory tables hold the last 1,024 histories and 32 pauses; after a restart, lookup probes standard `[THINK]`..`[/THINK]` histories and falls back to re-reading other histories.

A routed hit keeps the state generated under routed experts, whereas a cold prompt reads prior replies with 10 experts.
`CRUCIBLE_EXACT=1`, `CRUCIBLE_NEMO_REUSE_REPLY=0`, and legacy non-paged cache reuse only native prompt prefixes.

### Checks

Run `build/bin/nemochonk_cache_gpu CHECKPOINT` for cache continuity and exact-mode parity.
Run `build/bin/nemochonk_unified_kv_gpu CHECKPOINT --reply-reuse` for reply checkpoints past 512 rows, and add `--routed-reply` to measure routed hits at 35K tokens.

## Per-phase router bias and route dumps

Set `CRUCIBLE_ROUTER_BIAS=PATH` to load a validated `crucible.router_bias.1` safetensors sidecar (`router_bias_delta`, `F32`, shape `[28, 512]`, `57,344` bytes).
At load time, the engine pre-adds the delta onto each trunk MoE layer's `router_biases` in a separate 57 KB device buffer without altering base weights.
Thinking decode and thinking replay select experts from that table while keeping mixture weights unchanged; prefill, answer decode, tool calls, and MTP use base biases.
Uniform `top_k=10` passes stay on stock kernels, while mixed batches pick per-row bias pointers in `FusedRoutePlan` and `RoutedPlan`.
`NemoRoutedTenant`, `SpillIdentityKey`, and `StateDiskSettings` include the sidecar SHA-256 digest to isolate biased KV pages and disk states.
Active `CRUCIBLE_ROUTER_BIAS` or `CRUCIBLE_ROUTE_DUMP` sets `"router_bias":1` and `"route_dump":1` in `NemoReady`.
`crucible-server` then sends thinking boundaries on stock requests and preserves `think_moe_start`, `think_moe_end`, and `pause_id` across LIFO pause and resume.

Set `CRUCIBLE_ROUTE_DUMP=FILE` to append `CRTD` v1 binary routing records per trunk MoE layer (layer, flags, `top_k`, phase flags, slot, token ID, selected expert IDs).
Speculative verification buffers records and writes only committed rows, excluding rejected drafts, off-path siblings, and replays.
Use `tools/route_bias_fit.py` to parse `CRTD` dumps, exclude super experts, and build a candidate sidecar plus a firing-rate-matched random control.

## Tekken and chat

The tokenizer is n4-v6 in Tekken v15 format.
Pre-tokenize with the file's Unicode pattern and merge adjacent byte sequences by ascending rank.
Add `1,000` to regular ranks (261,144 entries including 256 raw bytes) and decode byte fragments across tokens.

Start with BOS `1` and delimit system text with `17`/`18`.
Place available tools in `5`/`6` and model settings in `36`/`37` before the first user turn.
Format JSON in UTF-8 with spaces after commas and colons, sorting only top-level setting keys.
Wire `reasoning_effort` accepts `low`, `high` (default), and `max`.
The HTTP API maps `off`, `none`, and `minimal` to `low`, `medium` to `high`, and `xhigh` to `max`.
Wrap each user turn in `3`/`4` and use `34`/`35` for `[THINK]`/`[/THINK]`.
Emit each tool call as `9`, name, `32`, and JSON arguments (repeated for parallel calls), and wrap each result in `7`/`8`.
End complete assistant turns with EOS `2` and reserve `10`/`12`/`13` for `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`.
V15 validates call IDs and omits token `33` on the wire.

## Vision

`crucible serve` loads the 30-layer Pixtral vision tower by default (`hidden=2048`, 16 heads, `intermediate=6144` SwiGLU, `patch=14`, `max_image_size=1540`, `spatial_merge_size=2`).
Pass `--no-vision` to skip the tower and save `3.63 GiB` (`3,892,879,360` bytes) of UMA memory across all pass sizes; `--vision` requires it explicitly.
The tower uses 2D interleaved RoPE (`theta=10000`), `ln_pre` and `pre_mm_projector_norm` RMSNorm (`eps=1e-5`), a channel-major `2x2` `patch_merger`, and a 2-layer GELU-tanh `vision_language_adapter`.
Each image resizes to `(h_tok * 28, w_tok * 28)` with `1 <= h_tok, w_tok <= 55` and expands as `([10] * w_tok + [12]) * h_tok` with the final `12` replaced by `13`.
Projected vectors replace only `[IMG]` (`10`) embeddings before residual stream copies and MTP teacher forcing; `[IMG_BREAK]` and `[IMG_END]` keep vocabulary embeddings.
Prefix caches and live slot resume key each image on `(offset, end, height, width, sha256_digest)`, so follow-up turns reuse cached image KV while distinct same-size images miss cleanly.

In non-exact mode (`CRUCIBLE_EXACT=0`), Pixtral self-attention uses BF16 WMMA for `head_dim=128` when an image has at least 64 patches.
It packs Q, K, and transposed V into recycled buffers inside the existing `528 MiB` (`553,648,128`-byte) vision scratch arena with zero extra UMA allocation.
Scores and online softmax stay in FP32, and unnormalized probabilities round to BF16 before the V product.
`CRUCIBLE_EXACT=1`, other head dimensions, and images under 64 patches keep the FP32 `VisionBidirectionalAttnKernel` path.

## Optional DFlash2 drafters

Built-in MTP-3 stays the default when `--dflash` is omitted.
Pass `--dflash DIR` (and optional `--dflash-tree`) to load a 5-layer DFlash2 drafter from `engine/model/nemochonk/dflash2_kernels.hip`.
The drafter uses `block_size=16`, `CandidateSelector` rank `256`, top-`32`, and mask ID `999`.
Target verification matches target decoding losslessly (`24/24` `CRUCIBLE_EXACT=1` parity checks pass across linear and tree modes for `k=10` and `-prime` `k=14`).

The loader in [dflash2_geometry.h](../engine/model/nemochonk/dflash2_geometry.h) supports two contracts across four Hugging Face repositories:

| Contract | Supported checkpoints | Geometry and taps | KV ring / slot |
| --- | --- | --- | ---: |
| `readout` (`560M` BF16, packed `Q4_G64`) | `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` | `16Q/2KV`, `d_ff=6144`, `5x SWA-2048`, causal, `conv_kernel_size=2`, sublayers `[5, 21, 39, 57, 72]` | `10.0 MiB` |
| `block_readout` (`921.7M` BF16 or EXL3 8bpw) | `sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`, `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, `abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw` | `24Q/8KV`, `d_ff=12288`, `4x SWA-4096` + `1x full NoPE` (layer `4`), bidirectional, `conv_kernel_size=4`, logical blocks `[0, 10, 19, 29, 39]` -> sublayers `[2, 20, 36, 54, 72]` | `80.0 MiB` |

C++ admission (`dflash2_pack.h`) reserves `1,032 MiB` for shared DFlash2 workspace at `16,384` rows (`672 MiB` at `4,096` rows plus `360 MiB` for wider-pass taps).
It also adds the checkpoint size and per-slot KV ring above.
Rust preflight (`draft_fit.rs`) also checks per-geometry workspace, snapshot retention, and the temporary host load peak.
See [models/nemochonk.md](models/nemochonk.md#optional-dflash2-drafters---dflash-and---dflash-tree-opt-in) for measured speeds and workload guidance.

## UMA reservation

The checkpoint payload is `63,283,851,710` bytes: `3,339,231,232` bytes for vision and `59,944,620,478` bytes for text and MTP before alignment.
Default mode charges packed trunk and scale bytes (`52,712,878,784` bytes) plus the `native_prefill` overlay (`2,818,572,288` bytes, or `2,688 MiB`; `0` with `native_prefill=off`).
Exact mode (`CRUCIBLE_EXACT=1`) charges uncompressed BF16 and UE8M0 bytes (`59,944,695,040` bytes).
For one stream with capacity `C`, reserve these bytes:

| Component | Bytes |
| --- | ---: |
| Text and MTP weights (default packed / `CRUCIBLE_EXACT=1`) | 52,712,878,784 / 59,944,695,040 |
| `native_prefill` overlay (default on in non-exact mode: `1,280 MiB` exact MXFP8 + `1,408 MiB` compact `Q5/Q4/Q6` GDP; `0` with `native_prefill=off` or `CRUCIBLE_EXACT=1`) | 2,818,572,288 |
| Four pointer arrays for each of 29 expert groups | 475,136 |
| Eight target KV and index caches | 8 x (512 + 16 + 128 + 4) x C |
| MTP KV and index | (1024 + 128 + 4) x C |
| Reusable DSA workspace | 262,144 + 4 x C |
| Fixed allowance for phase-aliased workspace, GDP bank, and snapshot bank (`2,048 MiB` with default `NEMOCHONK_PREFILL_16K=ON`) | 2,147,483,648 |
| Vision tower and scratch arena (default on; omit with `--no-vision`: `3,339,231,232` + `553,648,128` across all pass sizes) | 3,892,879,360 |
| Host snapshot prefix cache (default `--conversation-cache-mib 2048`) | 2,147,483,648 |

Each live GDP bank uses `31,653,888` bytes; 8 rollback positions use `212.625 MiB` per slot including shared history rows.
In default mode, complete 128-row panels write GDP inputs and expert shortcuts directly in BF16 panel layout.
Each GDP head holds state in registers across tiles.
Short prompts keep multiple weight reads in flight with specialized kernels that preserve wide-kernel operation order (passes above 1,024 rows use wide expert kernels only).
Default `Q5/Q4/Q6` GDP mode widens un-paneled short-tail dispatch through `brief::LaunchDense` (`UseNativeQ5Brief`, up to 64 rows with zero DRAM weight expansion).
For sparse attention past one 16,384-token window, `native_select_fp8.h` scores FP8 index keys directly (`UseAttendNativeWide` and `UseAttendWide`).

| Kernel | Used for |
| --- | --- |
| `brief::FirstW1` | Expert W1 with at most 16 routes |
| `sparse::PromptW2` | Expert W2 with at most 8 routes (skips input pairs that are zero in every route) |
| `brief::Dense` | Dense products with at most 64 rows |
| `trunk::FrontPrefillGdp` | Four GDP projections of a trunk sidecar in one launch per 512 rows |

All `1` to `16` slots share one unified paged KV pool of `max(6440 x C bytes, segment_floor)`.
For `N` slots, add these allowances:

- `(N - 1) x 272 MiB` for live GDP banks, 8 verification states, draft anchors, prior logits, and per-slot page tables.
- `64 MiB` for shared buffers and `N x 412,160` bytes for per-slot private overflow pages (Rust admission).
- `N x (64 x C bytes + 1 MiB)` for suffix indexes.
- `32 MiB` per slot when `N > 1` and slot resume is on. Rust preflight always reserves it; C++ session admission adds it only when `CRUCIBLE_NEMO_REUSE_REPLY=0`.

At `C = 1,048,576` in one slot, the base reservation before shared buffers, suffix index, host cache, and reserve is:

- Default packed with `native_prefill=all` (`CRUCIBLE_EXACT=0`, `NEMOCHONK_PREFILL_16K=ON`): `68,325,380,800` bytes with vision (`64,432,501,440` bytes with `--no-vision`).
- Default packed with `native_prefill=off` (`CRUCIBLE_EXACT=0`, `NEMOCHONK_PREFILL_16K=ON`): `65,506,808,512` bytes with vision (`61,613,929,152` bytes with `--no-vision`).
- Exact weights (`CRUCIBLE_EXACT=1`, `NEMOCHONK_PREFILL_16K=ON`): `72,738,624,768` bytes with vision (`68,845,745,408` bytes with `--no-vision`).

One host cache budget covers all slots.
Admission checks both host and device memory before allocating slots; these figures are reservations, not measured free RAM.

## Reproduce the operator checks

Run the Python suite with CPU PyTorch and NumPy.
Run the GPU fixtures on a `gfx1151` host with ROCm 10.2 and an existing CMake `build` directory:

```sh
python3 -m pytest -q tests/nemochonk
cmake --build build --target nemochonk_gpu_tests crucible_plugin_nemochonk
python3 tests/nemochonk/test_nemochonk_parity.py > build/nano.bin
python3 tests/nemochonk/test_vision_parity.py --gpu-fixture | build/bin/nemochonk_vision_gpu
python3 tests/nemochonk/test_vision_parity.py --gpu-fixture --wmma | build/bin/nemochonk_vision_gpu
for exact in 0 1; do
  export CRUCIBLE_EXACT=$exact
  build/bin/nemochonk_parity_gpu < build/nano.bin
  for op in linear gdp dsa ops batch_decode; do build/bin/nemochonk_${op}_gpu; done
done
```

Operator fixtures require no checkpoint and enforce a `1e-5` absolute bound.
They compare single-row and batched GPU projections bit for bit and check replay against an unchanged recurrent copy.
The second GDP fixture checks five 20-step sequences using the wave32 reduction order in `gdp_wave.py`.
Each lane sums 4 products, reduces by XOR from 16 to 1, and rounds to BF16 per update.
A different FP32 reduction order can cross a BF16 midpoint before gating.

With a local checkpoint `MODEL_DIR`, run these optional GPU targets:

- `build/bin/nemochonk_rollback_gpu MODEL_DIR` (both exactness modes): compares all 262,144 FP32 logits across 48 steps at draft depths 1..3 (greedy and seeded). It also checks C ABI rejection of uncommitted rows. Add `--batch` to test 1-, 4-, and 8-slot engines with request rotation, mixed policies, cancellation, and slot reuse.
- `build/bin/nemochonk_tree_gpu MODEL_DIR` (default numerics): checks all tree paths (logits, GDP, KV, index keys, anchor) against serial decode across page and sparse boundaries.
- `build/bin/nemochonk_lookup_gpu MODEL_DIR` (both modes): checks file-edit lookup against serial AR at temperatures 0, 0.7, and 1.
- `build/bin/nemochonk_kld_gpu MODEL_DIR`: checks the original 162 rows (`--original` during tuning) and the held-out gate (`--heldout` for final checks).
