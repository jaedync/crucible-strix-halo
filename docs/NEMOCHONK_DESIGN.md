# NemoChonk Nano: text and vision inference contract

The target is [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6).
This document specifies the checkpoint and the reference operations.
The default `gfx1151` path packs projections at load time and also loads the lossless `native_prefill` overlay (`NativePrefill::kAll`, `+4,480 MiB`) in non-exact mode (`CRUCIBLE_EXACT=0`).
Pass `CRUCIBLE_NEMO_TRUNK=native_prefill=off` (or `CRUCIBLE_NEMO_TRUNK=<dir>,native_prefill=off` with a `full-k54` trunk) to disable the native prefill overlay.
GDP inputs use Q4. Dense and shared FFNs use Q5.
GDP outputs and DSA query, key, value and output projections use Q6.
Each group of 32 weights shares a signed BF16 scale fitted by least squares.
The router, routed down and up projections, index projections and first 65,536 output IDs use `Q8_G64`. The other 196,608 output IDs use Q6 with 32 weights per scale.
Both modes keep the MXFP4 weight codes. The default path also packs the UE8M0 scales without rounding.
W1 stores a base exponent and twelve 2-bit differences per word. W2 stores sixteen 2-bit differences from 119.
A tagged word selects a raw block for outliers or a tag collision. Each projection reads the original exponents.
`CRUCIBLE_EXACT=1` keeps raw scales and the original MXFP8 and BF16 projections.

Sources: [Mistral's inference code](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia),
its `common/layer_pattern.py` and `transformers_utils/configs/mistral.py`, and
[mistral-common 1.13.1](https://pypi.org/project/mistral-common/1.13.1/), specifically `InstructTokenizerV15` and its base classes.

## On disk

The pinned revision has `params.json`, `tekken.json` and `consolidated.safetensors.index.json`.
The index maps 60,861 names to four files. The following lengths exclude the eight-byte little-endian prefix.

| Shard | JSON bytes | Payload bytes | U8 | BF16 | F32 |
|---|---:|---:|---:|---:|---:|
| 1 | 2,132,120 | 19,996,504,714 | 18,700 | 444 | 141 |
| 2 | 2,489,560 | 19,976,059,410 | 22,260 | 318 | 0 |
| 3 | 1,880,672 | 19,996,831,516 | 16,408 | 554 | 0 |
| 4 | 228,448 | 3,314,456,070 | 2,024 | 12 | 0 |

The complete name and shape specification is executable: [schema.h](../engine/model/nemochonk/schema.h).
The loader checks each name, type, dimension and byte interval. The index cannot select other filenames.
The server and direct plugin both require the pinned `params.json` bytes. Changing the MTP norm strategy changes inference without changing any tensor shape.
Each data block starts at byte `8 + header_length`. The transfer buffer holds at most 64 MiB.
The loader opens one shard at a time. With `--no-vision`, it checks the vision tensors and skips their payloads.
By default, `crucible serve` loads the `3,339,231,232`-byte BF16 vision tower and reserves a `704,692,224`-byte (`672.05 MiB`) GPU scratch arena at the default `16,384`-row pass size.
When UMA memory cannot fit the tower, automatic startup disables vision with a one-line notice and serves text-only. Pass `--vision` to require vision or `--no-vision` to reclaim RAM.
It injects projected `[N_img, 3072]` embeddings at `[IMG]` (`10`) positions before the three residual embedding copies. The plugin ABI stays at v1.

The 72 symbols in `hybrid_layer_pattern` describe 40 mixers and 32 feed-forward operations.
Use zero-based symbol positions as `layers.i.` prefixes. An `E` uses the preceding mixer's position, not its own.
The four dense operations use positions 1, 3, 69 and 71.
The eight `*` mixers use 5, 12, 21, 30, 39, 48, 57 and 64. Each has its own full indexer.
The other 32 mixers use GDP. Read all matrix shapes as [output, input].

| Relative name | Shape and storage |
|---|---|
| `tok_embeddings.weight`, `output.weight` | Separate BF16 [262144,3072] matrices |
| `norm.weight`, `attention_norm.weight`, `ffn_norm.weight` | BF16 [3072] |
| `{attention,ffn}_connection.{reader.read_logit,writer.write_logit,writer.discount.retention_logit}` | BF16 [3] each |
| GDP `attention.{wq,wk,wv,wo_gate,w_decay,w_beta}.weight` | BF16 [3072/9216/4608/1536/24/72,3072] |
| GDP `attention.{q,k,v}_conv1d.weight` | BF16 [3072/9216/4608,4] |
| GDP `attention.decay.{A_log,dt_bias}`, `attention.o_norm.weight`, `attention.wo.weight` | BF16 [24], [1536], [3072,1536] |
| DSA `attention.{wq,wk,wv,wo}` | Scaled [4096,3072], [256,3072], [256,3072], [3072,4096] |
| DSA `attention.indexer.{wq_b,wk,weights_proj}` | Scaled [512,3072], BF16 [128,3072] and [4,3072] |
| DSA `attention.indexer.{q_input_norm,k_norm}.{weight,bias}` | BF16 [3072] and [128] |
| `ffn.ffn.{w1,w2}`, `shared_experts.{w1,w2}` | Scaled [H,3072] and [3072,H], H=12288 or 4096 |
| `shortcut_moe_reader.read_logit`, `shortcut_moe_pre_norm.weight` | BF16 [3], [3072] |
| `gate.weight`, `router_biases` | BF16 [512,3072], F32 [512] |
| `routed_expert_{down_proj,norm,up_proj}.weight` | BF16 [768,3072], [768], [3072,768] |
| `experts.j.{w1,w2}.weight` | U8 [4096,384], [768,2048], j=0..511 |
| `experts.j.{w1,w2}.weight_scale` | U8 [4096,24], [768,128] |
| `mtp_linear`, `mtp_norm{,_e,_h}.weight` | Scaled [3072,6144], BF16 [3072] |

## Arithmetic

A scaled matrix has **BF16** `.weight[N,K]` and F32 `.qscale_weight[N,K/32]` on disk.
The 49,152 scales in `layers.5.attention.indexer.wq_b` are powers of two from 2^-14 to 2^-11.
Use the supplied weight scales. Do not estimate them from the weights.

- For E2M1, take the low nibble first. Bit 3 selects the sign. Bits 0..2 select 0, 0.5, 1, 1.5, 2, 3, 4 or 6.
  Multiply by the UE8M0 scale `2^(byte-127)` for that row and group of 32 columns. Byte 255 denotes NaN.
- For E4M3FN, the sign is bit 7. The magnitude is `(1+mantissa/8)*2^(exponent-7)` for a nonzero exponent.
  Exponent 0 gives `mantissa/512`. Exponent 15 with mantissa 7 denotes NaN.
  Use `Q(x,s)=s*E4M3FN_RNE(clamp(x/s,-448,448))`. RNE means nearest with ties to even.
  A zero block gives zero. For dynamic scales, round `max(abs(x))/448` up to a power of two.
  Use 32 values per activation block for MX projections. The FP8 index and KV caches use groups of 128.
- The projection is `x W^T`. Use FP32 accumulation and BF16 activation boundaries. The router and output head return FP32 logits.
  Only the scaled and routed projections use MX activation rounding. Keep the packed experts in their native format.
  The model's specified FP8 rounding is distinct from a new checkpoint quantization.
- Use `RMS(x,g)=g*x/sqrt(mean(x*x)+1e-5)`. Indexer LayerNorm subtracts the mean first and uses epsilon 1e-6 and an additive bias.

### Wide residual and GDP

Initialize all three streams with the token embedding. Read `sum_s sigmoid(read_logit[s])*stream[s]`, then apply RMS.
For update `u`, write `stream[s] = (1-0.1*sigmoid(-retention_logit[s]))*stream[s] + 2*sigmoid(write_logit[s])*u`.
The initial training scales do not multiply the trained weights. Use `wide_residual_readout.read_logit` and `norm.weight` before the output head.

For each GDP channel, apply `SiLU(sum_{i=0..3} tap[i]*x[t-3+i])` to the raw Q, K and V projections.
Pad the initial history with zeros. Use `SiLU(x)=x*sigmoid(x)`. Reshape K and V by head, update number, then coordinate.
Normalize Q and each K with `x/sqrt(dot(x,x)+1e-6)`. For each of the 24 heads, keep an FP32 matrix S[64,128].

1. Set `d = -exp(A_log)*softplus(w_decay*x + dt_bias)`, where `softplus(z)=log(1+exp(z))`. Use z above 20.
2. Multiply S by `exp(d)` once per token.
3. For j=0,1,2 in order, set `S = S + sigmoid(beta_logit[j])*(v[j]-S*k[j])*k[j]^T`.
4. Compute `S*q/sqrt(128)`. Multiply by `SiLU(wo_gate*x)` before the RMS over each group of 64. Apply `wo`.

### Sparse MQA

Use no positional rotation. Compute index queries from `wq_b(LayerNorm(x))`, the key from `LayerNorm(wk(x))`, and four weights from `weights_proj(x)`.
Scale each head weight by `1/sqrt(4*128)` before multiplication.
For each visible position j, sum `scaled_weight[h]*ReLU(dot(iq[h],ik[j]))` across heads with FP8 index vectors.
Select the highest 2,048 scores, or the entire causal prefix if shorter. Prefer the earlier position on ties.
All 16 query heads use the same selected positions and the same K and V head.
Compute `softmax_j(dot(q[h],k[j])/16)` over that set. Sum V with those probabilities. Concatenate the heads and apply `wo`.

### Dense FFN, shortcut MoE and MTP

Use `A(x)=max(0,16*tanh(x/16))^2` and `FFN(x)=w2*A(w1*x)` for dense, routed and shared experts.
Read the shortcut from the **pre-mixer** streams. Apply the separate shortcut RMS to obtain z.
Select ten experts by `sigmoid(gate*z) + router_biases`. Normalize only their unbiased sigmoid scores to a sum of 3.16.
Project z to 768. Compute the weighted sum of expert outputs, apply the latent RMS, then project back to 3,072.
Add the shared FFN output from the **post-mixer** read before the residual write.
The routed activation rounds the clamp to BF16 before the square. Dense and shared activations round after the square.
Accumulate the two target updates in FP32 before the wide write. For MTP, round the combined update to BF16.
Native RMS rounds the normalized vector to BF16 before gain. Wide RMS applies the gain before that rounding.

All draft steps reuse `mtp_layers.0.` with a single residual stream. The embedding and output head belong to the target.
Project `[RMS_e(embedding[t+1]), RMS_h(hidden[t])]` in that order. Use the final normalized target hidden state for the first step.
Add sparse attention on the normalized input. Add the shortcut MoE and shared FFN. Apply `mtp_norm` before feedback and logits.
Use BF16 for draft KV and FP8 for its index. Commit only tokens from the target distribution.
On rejection, the GPU commits the GDP snapshot at the last accepted input. The CPU restores its saved GDP bytes and replays those inputs.
The committed length limits KV visibility.

The server defaults to MTP-5 for greedy requests in one slot and MTP-3 for sampled requests or multiple slots.
Use `--mtp-window 0` at startup or send `"spec": 0` in a request to disable it.
`spec` sets an upper bound on the chain length. In one slot, a linear draft needs a lead of 2 to continue.
The third linear proposal requires a lead of at least 3 on both previous decisions.

With one GPU slot and the vendor sampler, a full MTP-3 window can use a tree instead.
MTP-3 can verify up to six rows, including the root and up to two extra branches.
In default mode, set `spec` to 4 or 5 for a longer tree with up to seven or eight target rows, respectively.
The draft can add one leaf at the root and another at the first proposal.
Each leaf competes with the primary token at the same position. The draft estimates the probability of reaching each candidate.
The proposal count includes both leaves, but an MTP pass emits at most `spec + 1` tokens.
A sparse query excludes siblings before selection. A dense query packs its ancestors and its own key in serial order.
The GDP scan reloads both the parent matrix and the three convolution inputs before it evaluates the leaf.
Only the target draw can select a child. A mismatch emits the target draw and ends verification.
When the target selects a leaf, its state replaces the rejected sibling at the same logical depth.
The commit takes the latest convolution input from that leaf and the other two from its parent.

With multiple slots, the minimum leads are 2, 3 and 4. A lead below 3 ends the window.
With multiple slots, default mode keeps MTP-3 through five active requests, then MTP-2 at six or seven
and MTP-1 at eight. Each of those passes stays inside the 32-row packed cap. Exact mode keeps MTP-3
through eight active requests. A later, narrower batch can resume a deeper window.

The first 16,384 IDs use a Q4 draft head. Each remaining band of 32 IDs contributes one candidate.
The draft ranks each band with the previous committed row. It can use coarse scores for this ranking only.
It scores the selected ID with the target weights.

For eligible greedy, DRY-guarded, constrained, or min-p requests, a Q4 screen bounds all target scores at widths one through 32.
Each bound includes the residual norm times the hidden norm and a rounding allowance.
A set of exact scores gives a lower bound on the maximum. The verifier keeps ties and nonfinite bounds.
It skips an ID only if its upper bound falls below that lower bound plus the sampling margin.
The verifier recomputes surviving scores with the original Q8 or Q6 projection before sampling.
For a full logit request, it recomputes the complete row from the saved hidden vector.
A tree commit preserves this vector for the selected leaf.

For the vendor sampler, the target and draft use the same random key for each seed, absolute position and token ID.
The target selects the largest `p_i / (-log U_i)` after filtering. Independent exponential clocks with rates `p_i` give each ID probability `p_i`.
The verifier emits that draw even on a mismatch. The draft changes only the number of rows that the verifier can commit.

## Prompt lookup

Set `--lookup 7` to propose up to seven tokens from a matching suffix before MTP. The default is 0.
The HTTP scheduler enables lookup on speculative requests. The native protocol also accepts lookup without MTP.
The index covers the complete prompt and committed output. It checks token IDs after a hash match.
The default minimum is eight IDs. The longest match wins, up to 32 IDs. A tie uses the latest match.
A miss keeps the configured MTP depth. A hit replaces MTP for that pass only.
Nano uses the primary host index. It does not build the four-token table for adaptive lookup.
Both lookup settings use the same GPU buffers and rollback banks.

Each request can use at most `floor(32 / active) - 1` proposals. The pass also respects the remaining output limit.
The target samples each row with the original request settings. The first mismatch ends the span.
Only accepted inputs advance the recurrent state. Rejected rows stay outside the next attention prefix and the visible logits.

Run `python3 tools/bench_nano_lookup_p1.py "$CHECKPOINT" > nano.json` with a local build to compare depths 0 and 7.
The benchmark starts four single-slot servers in order 0, 7, 7, 0. Each server runs alone.
It checks token IDs and requires at least 99.5% of baseline speed for each prose and math case.
With `CRUCIBLE_SPEC_STATS=1`, the plugin writes one `spec_stats` line per completed speculative request to stderr.
`rows` counts passes at widths 1 through 8. `lookup_steps` counts suffix hits, including rejected copies.
`lookup_probes` counts passes that tried lookup. The first output token comes from prefill.

## Concurrent decode

Use `--streams 1` through `--streams 16`.
When you omit `--streams`, the server auto-fits host memory up to `8` streams on `128 GB`, `4` streams on `96 GB`, and `2` streams on `64 GB`.
Each slot uses the same context limit.
Without `--ctx`, the default context is `1,048,576` tokens and does not divide by stream count.
The unified paged KV pool shares physical pages across active slots.
For example, these commands start multi-stream servers with the default full context or an explicit context limit:

```sh
crucible serve "$CHECKPOINT" --streams 8
crucible serve "$CHECKPOINT" --streams 4 --ctx 262144
```

Each slot has independent GDP, target KV, draft KV, index, anchor and sampling state.
A decode pass concatenates the active windows in request order. The trunk and head share weight reads across rows.
The GDP kernel advances one head per slot in token order. Each attention row has its own cache and absolute position.
W1 and W2 share a permutation of all routes. Grouping does not change the order of the ten contributions to a token.
Only committed rows appear in the logit API. An interrupted pass publishes zero rows.
The draft uses the last committed row of its own slot.

With multiple slots, default builds (`NEMOCHONK_PREFILL_16K=ON`) process up to 16,384 prompt rows when no other slot decodes.
Configure with `-DNEMOCHONK_PREFILL_16K=OFF` for 4,096 rows, or `-DNEMOCHONK_PREFILL_16K=OFF -DNEMOCHONK_WIDE_PREFILL=ON` for 8,192 rows.
With an active decoder, it processes up to 512 rows. Exact mode limits both sizes to 256 rows.
An interleaved command runs one decode pass before that chunk. It never interrupts a speculative update.

With interleaving enabled, the server can give the only active decoder extra steps when it has at most 512 tokens left.
This applies to the default 512-row grid when all pending prompts have more than 4,096 rows left and none is a continuation.
The server stops adding steps after 32 extra steps or 750 ms, whichever comes first. It finishes the current step.
It checks output capacity and cancellation between steps. Multiple active decoders keep the normal schedule.
In `crucible_prefill`, the `chunk_rows` field counts prompt rows for that command. It excludes rows copied from cache.

In default mode, projection tiles do not split a prompt pass. Vision overrides keep their positions in that pass.
At 128 rows or more, the packed projections use 128-row BF16 panels. Only the last scratch panel can contain zero padding.
The products mask output stores. Attention, routing, GDP and cache checkpoints use only prompt rows.
A partial page can still require a separate pass after a checkpoint at the last complete 64-token page.

## Structured output and logprobs

The plugin compiles native `xgrammar` constraints (`json_schema`, `json_object`, and Tekken v15 token-ID `[TOOL_CALLS]`/`[ARGS]` tool grammars) from `tekken.json`.
Each chat request with tools gets the call syntax. The strict tools keep their schemas, and all other tools share one `{"type":"object"}` node, so 64 tools compile about as fast as one.
The helper process computes the token masks of the JSON object rules once at its start, and each compile starts from them.
If the client asked for no grammar, the server marks the constraint `"implicit":1`. It then holds the calls only (`Constraint::OnlyCalls`):
thoughts keep all control tokens, a call in a thought can still close with `[/THINK]`, and a new thought can start before the first call.
A 3-state reasoning gate handles optional `[THINK]` (`34`) and `[/THINK]` (`35`) spans and masks Tekken control tokens during reasoning when the client asked for the grammar.
The gate stays compatible with MTP verification and multi-slot serving.
`/v1/completions` supports `top_logprobs` (`0..20`, `max_tokens: 1`, `temperature: 0`, `stream: false`, no active constraint) through `Model::Logits(0)`.

## Prefix reuse

The server reserves 2,048 MiB for host snapshots by default. Set `--conversation-cache-mib 0` to disable them.
With replay enabled, the slot also keeps its committed prefix. Set `--slot-resume 0` to use only host snapshots.
Each lookup checks the tenant and every prefix ID. A bypass skips reads and writes. A refresh skips reads.

The host stores the prefix before the first user instruction and the full prompt. The slot also retains committed output IDs.
The last emitted ID still needs a forward pass. A complete prompt hit needs only the output head.
Each host snapshot contains the GDP bank, the final hidden row, target KV, draft KV, index keys and token IDs.
The draft has one fewer row than the target because each row uses the next input.

By default (`CRUCIBLE_NEMO_REUSE_REPLY=1`), the packed GPU backend reuses committed decode state directly across turns,
including replies longer than 512 tokens with multiple slots configured. It skips `FinishTail` rebase at release,
skips allocating per-slot 32 MiB prompt rebase banks, canonicalizes completed decode pages live, and enables periodic
512-token `.gdp` checkpoints when `--state-dir` is active. The last emitted token still needs a forward pass.
Because fast decode and prefill use different reductions, follow-up logits can differ slightly from cold prefill
(a 12-turn, 36,545-token check measured flat divergence with no compounding drift vs `CRUCIBLE_EXACT=1`).
This mode uses a separate spill identity (`|reply=decode`) for packed state.

An append to a held request uses the same rule: it continues from the committed decode state of the slot.
Exact mode gives the bits of a cold prefill. Default mode can differ slightly from one, as a follow-up turn can.
The engine reports `append` only when it reuses decode state, so `CRUCIBLE_NEMO_REUSE_REPLY=0` turns it off.

Set `CRUCIBLE_NEMO_REUSE_REPLY=0` at startup to roll back to `FinishTail` prompt-reduction rebase: one slot saves
the prompt bank in unused workspace, multiple slots allocate separate 32 MiB prompt banks and retain up to 512
rebased reply tokens at release, and the next turn processes any longer tail as ordinary prefill.
Exact mode (`CRUCIBLE_EXACT=1`) ignores `CRUCIBLE_NEMO_REUSE_REPLY` and reuses exact decode state directly with
bitwise parity to cold prefill.
### Routed replies (`-prime`, `think_moe_top_k` other than 10)

A routed request computes its prompt with 10 experts and its thinking with `think_moe_top_k`, so its reply state is not native state.
In paged mode the backend records the rows where a sequence changed between native and routed experts.
The tenant of each 64-token block is a hash of the native tenant, `top_k`, `alpha_norm` and every change before the end
of that block. A block with no earlier change keeps the native tenant. Each off-grid GDP checkpoint stores the changes
before its last row. So a page or state matches only when all its earlier rows used the same experts.

Equal tokens alone are not sufficient. For example, one prompt can hold tokens that another request generated,
or a follow-up can read part of an evicted reply again with 10 experts. These cases get different keys.

The later blocks chain from the native parent page, so the prompt pages are shared and not copied.
A native lookup never names another tenant, in memory or in `--state-dir`.

1. **First routed turn, cold or after a native hit.** The prompt pages and the prompt checkpoint stay native.
   The reply pages and the reply checkpoint are published when the request ends.
2. **Next turn on the same route.** The lookup compares the native chain with each known history for these tokens.
   The longest match wins. A tie goes to the chain that needs fewer disk reads, then to the native chain.
   Only the pages and the state of the selected history are read from disk. New prompt rows use 10 experts. Their KV and GDP depend on
   the routed rows before them, so they stay in the tenant of that history.
3. **Next turn on another route or with 10 experts.** The lookup stops at the native prompt.
4. **LIFO pause.** The pause keeps the history of the prompt. The resume matches only states of that history,
   and reads each missing row with the experts that it had before. The reply is published when the request ends.
   Two pauses can have equal tokens and different histories, so the server sends the `slot_generation` of the paused
   event back as `pause_id`. A client that does not send it gets the newest pause with these tokens.
5. **Periodic checkpoints.** With `--state-dir`, a fresh routed request with `cache_control: auto` also gets the
   512-token checkpoints. A resumed request gets none while it replays or generates.
6. **Restart.** The histories are in memory only. After a restart the lookup tries the usual histories,
   in which each span from `[THINK]` to `[/THINK]` is routed. `[THINK]` can be generated or be the end of the prompt. Other histories read the reply again.

The session keeps the last 1,024 histories and 32 pauses. If the entry of a pause is gone, for example after a restart,
the resume uses the longest match, and its next tokens can differ from an uninterrupted run.

A cold prompt reads old replies with 10 experts, and a routed hit keeps the state that the reply was generated with.
So the two next turns differ in numerics by design. `CRUCIBLE_EXACT=1`, `CRUCIBLE_NEMO_REUSE_REPLY=0` and the non-paged
legacy cache reuse only the native prompt of a routed request, and they read the old reply again.
Run `build/bin/nemochonk_unified_kv_gpu CHECKPOINT --routed-reply` to measure a routed hit against a second read at 35K tokens.

### Checks

Run `build/bin/nemochonk_cache_gpu CHECKPOINT` to verify cache continuity and exact-mode parity, and run
`build/bin/nemochonk_unified_kv_gpu CHECKPOINT --reply-reuse` to check full and partial reply checkpoints past 512 rows.

## Per-phase router bias and route dumps

Set `CRUCIBLE_ROUTER_BIAS=PATH` to load a validated `crucible.router_bias.1` safetensors sidecar (`router_bias_delta`,
`F32`, shape `[28, 512]`, `57,344` bytes).
At load time, the engine pre-adds the delta onto each trunk MoE layer's `router_biases` into a separate 57 KB device
buffer and leaves the base weights untouched.
During thinking decode and thinking replay, the router selects experts with the pre-added table and leaves the mixture
weight formula unchanged.
Prompt prefill, answer decode, tool calls, and the MTP draft layer use the base biases.
Uniform `top_k=10` passes stay on the stock kernels, and mixed batches select per-row bias pointers inside
`FusedRoutePlan` and `RoutedPlan`.
`NemoRoutedTenant`, `SpillIdentityKey`, and `StateDiskSettings` include the sidecar SHA-256 digest so biased thinking KV pages and disk states stay isolated
from stock and differently biased pages.
When `CRUCIBLE_ROUTER_BIAS` or `CRUCIBLE_ROUTE_DUMP` is active, `NemoReady` advertises `"router_bias":1` and `"route_dump":1` so `crucible-server` sends thinking-phase boundaries on stock chat requests and preserves `think_moe_start`, `think_moe_end`, and `pause_id` across LIFO pause and resume.

Set `CRUCIBLE_ROUTE_DUMP=FILE` to append self-describing `CRTD` v1 binary routing records per trunk MoE layer.
Each record stores the layer index, pass flags, per-row `top_k`, phase/routed flags, slot index, token ID, and selected
expert IDs.
Speculative verification passes buffer records and write only the committed path after acceptance, excluding rejected drafts, off-path tree siblings, and replay passes.
Use `tools/route_bias_fit.py` to parse `CRTD` dumps, isolate per-slot turns, exclude high-frequency or high-norm super experts, and emit both
a candidate bias sidecar and a firing-rate-matched seeded random control sidecar.

## Tekken and chat

The model card calls the tokenizer n4-v6. The serialized format is Tekken v15.
Use the file's Unicode pattern for pre-tokenization. Merge adjacent byte sequences in ascending rank order within each piece.
Add 1,000 to the regular rank. The 261,144 regular entries include the 256 individual bytes. Decode byte fragments across tokens.

Start with BOS 1. Delimit system text with 17/18. Before the first user turn, put available tools in 5/6 and model settings in 36/37.
Use UTF-8 JSON with spaces after commas and colons. Sort only top-level setting names.
The wire setting `reasoning_effort` accepts `low`, `high` (default) and `max`; the HTTP API maps standard OpenAI words (`off`, `none`, `minimal` -> `low`; `medium` -> `high`; `xhigh` -> `max`) onto them. Wrap each user turn in 3/4.
Use 34/35 for `[THINK]` and `[/THINK]`. Each tool call uses 9, the name, 32 and the JSON arguments.
Repeat the sequence for parallel calls. Use 7/8 around each result. V15 validates call IDs but omits token 33 from the wire format.
End a complete assistant turn with EOS 2. Reserve 10/12/13 for `[IMG]`, `[IMG_BREAK]` and `[IMG_END]`.

## Vision

`crucible serve` loads the 30-layer Pixtral vision tower by default (`hidden=2048`, 16 heads, `intermediate=6144` SwiGLU, `patch=14`, `max_image_size=1540`, `spatial_merge_size=2`). Pass `--no-vision` to skip the tower and save `3.77 GiB` of UMA memory at the default `16,384`-row pass size. `--vision` remains accepted as an explicit requirement.
The tower uses 2D interleaved RoPE (`theta=10000`), `ln_pre` and `pre_mm_projector_norm` RMSNorm (`eps=1e-5`), a channel-major `2x2` `patch_merger`, and a 2-layer GELU-tanh `vision_language_adapter`.
Each image resizes to `(h_tok * 28, w_tok * 28)` with `1 <= h_tok, w_tok <= 55`.
In the prompt, the image expands as `([10] * w_tok + [12]) * h_tok`, and the final `12` becomes `13`.
Projected vectors replace only `[IMG]` (`10`) embeddings before the three wide-residual stream copies and MTP teacher forcing; `[IMG_BREAK]` and `[IMG_END]` keep their vocabulary embeddings.
Prefix cache entries and live slot resume track `(offset, end, height, width, sha256_digest)` for each image.
Follow-up turns reuse cached image KV without running the vision tower again, while distinct same-size images miss cleanly.

In default mode (`CRUCIBLE_EXACT=0`), Pixtral self-attention uses BF16 WMMA for head dimension 128 when an image has at least 64 patches.
It packs Q, K, and transposed V into recycled buffers inside the existing `672 MiB` (`704,692,224`-byte) vision scratch arena with no extra UMA allocation.
Scores and online softmax stay in FP32, and unnormalized attention probabilities round to BF16 before the V product.
`CRUCIBLE_EXACT=1`, other head dimensions, and images with fewer than 64 patches keep the original FP32 `VisionBidirectionalAttnKernel` path.

## Optional DFlash2 drafters

Built-in MTP-3 stays the default when `--dflash` is omitted.
Pass `--dflash DIR` (with optional `--dflash-tree`) to load a 5-layer DFlash2 drafter from `engine/model/nemochonk/dflash2_kernels.hip`.
The drafter uses `block_size=16`, `CandidateSelector` rank `256`, top-`32`, and mask ID `999`.
Target verification stays 100% lossless (`24/24` `CRUCIBLE_EXACT=1` parity checks pass across linear and tree modes for `k=10` and `-prime` `k=14`).

The loader in [dflash2_geometry.h](../engine/model/nemochonk/dflash2_geometry.h) supports two checkpoint contracts across four Hugging Face repositories:

| Contract | Supported checkpoints | Geometry and taps | KV ring / slot |
| --- | --- | --- | ---: |
| `readout` (`560M` BF16, packed `Q4_G64`) | `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` | `16Q/2KV`, `d_ff=6144`, `5x SWA-2048`, causal, `conv_kernel_size=2`, sublayers `[5, 21, 39, 57, 72]` | `10.0 MiB` |
| `block_readout` (`921.7M` BF16 or EXL3 8bpw) | `sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`, `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`, `abliter8-ai/NemoChonk-Nano-95B-A7B-DFlash2-EXL3-8bpw` | `24Q/8KV`, `d_ff=12288`, `4x SWA-4096` + `1x full NoPE` (layer `4`), bidirectional, `conv_kernel_size=4`, logical blocks `[0, 10, 19, 29, 39]` -> sublayers `[2, 20, 36, 54, 72]` | `80.0 MiB` |

Admission reserves `1,032 MiB` for shared DFlash2 workspace plus the per-slot KV ring above.
The target taps of the 16,384-row prefill pass use `360 MiB` of it. A 4,096-row build reserves `672 MiB`.
The `921.7M` `block_readout` drafters have higher per-round draft latency and trail built-in MTP-3 on prose and general serving on Radeon 8060S.
See [models/nemochonk.md](models/nemochonk.md#optional-dflash2-drafters---dflash-and---dflash-tree-opt-in) for measured speeds and workload recommendations.

## UMA reservation

The payload is 63,283,851,710 bytes. Vision accounts for 3,339,231,232 bytes. The text and draft tensors use 59,944,620,478 bytes before alignment.
Default mode charges packed trunk and scale bytes (`52,712,878,784` bytes) plus the lossless `native_prefill` overlay (`4,697,620,480` bytes; `0` with `native_prefill=off`). Exact mode (`CRUCIBLE_EXACT=1`) charges uncompressed BF16 and UE8M0 bytes (`59,944,695,040` bytes).
For one stream with capacity C, reserve these bytes:

| Component | Bytes |
|---|---:|
| Text and MTP weights (default packed / `CRUCIBLE_EXACT=1`) | 52,712,878,784 / 59,944,695,040 |
| Lossless `native_prefill` overlay (default on in non-exact mode; `0` with `native_prefill=off` or `CRUCIBLE_EXACT=1`) | 4,697,620,480 |
| Four pointer arrays for each of 29 expert groups | 475,136 |
| Eight target KV and index caches | 8 × (512 + 16 + 128 + 4) × C |
| MTP KV and index | (1024 + 128 + 4) × C |
| Reusable DSA workspace | 262,144 + 4 × C |
| Fixed allowance for workspace, GDP bank, and snapshot bank (`4,352 MiB` with default `NEMOCHONK_PREFILL_16K=ON`) | 4,563,402,752 |
| Vision tower and scratch arena (default on; omit with `--no-vision`: `3,339,231,232` + `704,692,224` at 16K rows) | 4,043,923,456 |
| Host snapshot prefix cache (default `--conversation-cache-mib 2048`) | 2,147,483,648 |

Each live GDP bank uses 31,653,888 bytes. Eight rollback positions use 212.625 MiB per slot, including the shared history rows.
The single-slot GPU path uses up to 16,384 rows per prompt pass in default builds (`NEMOCHONK_PREFILL_16K=ON`). The exact path uses 256.
For complete 128-row panels, the residual kernel can write the GDP input and the expert shortcut directly in BF16 panel layout.
The GDP and expert projections use the layout that the residual kernel produced.
Each GDP head keeps its state in registers. The waves filter, update and gate successive tiles in the same launch.

A short prompt pass has few rows for each weight, so its speed depends on the weight reads in flight. These kernels keep several reads in flight:

| Kernel | Used for |
|---|---|
| `brief::FirstW1` | Expert W1 with at most 16 routes |
| `sparse::PromptW2` | Expert W2 with at most 8 routes. It skips each pair of inputs that is zero in every route |
| `brief::Dense` | Dense products with at most 64 rows |
| `trunk::FrontPrefillGdp` | The four GDP projections of a trunk sidecar, in one launch for each 512 rows |

A pass of more than 1,024 rows uses only the wide expert kernels.
Each kernel applies the operations of the wide kernel in the same order, so the logits have the same bits for every split of a prompt.

All `1` to `16` slots share one unified paged KV pool of `max(6440 × C bytes, segment_floor)`.
For `N` slots, add these allowances to the base:

- `(N - 1) × 272 MiB` for live GDP banks, eight verification states, draft anchors, prior logits, and per-slot page tables.
- `64 MiB` for shared buffers.
- `N × 412,160 bytes` for per-slot private overflow pages (Rust admission).
- `N × (64 × C bytes + 1 MiB)` for suffix indexes.
- `32 MiB` per slot when `N` exceeds `1`, resume is on, and `CRUCIBLE_NEMO_REUSE_REPLY=0` needs prompt banks for tail recomputation (omitted by default and under `CRUCIBLE_EXACT=1`).

At 1,048,576 positions in one slot, the base reservation before shared buffers, suffix index, host cache, and reserve is:

- Default packed with `native_prefill=all` (`CRUCIBLE_EXACT=0`, `NEMOCHONK_PREFILL_16K=ON`): `72,771,392,192` bytes with vision enabled (`68,727,468,736` bytes with `--no-vision`).
- Default packed with `native_prefill=off` (`CRUCIBLE_EXACT=0`, `NEMOCHONK_PREFILL_16K=ON`): `68,073,771,712` bytes with vision enabled (`64,029,848,256` bytes with `--no-vision`).
- Exact weights (`CRUCIBLE_EXACT=1`, `NEMOCHONK_PREFILL_16K=ON`): `75,305,587,968` bytes with vision enabled (`71,261,664,512` bytes with `--no-vision`).

The host cache has one budget for all slots. Admission checks both host and device memory before it allocates the extra slots.
These are reservations, not measured free memory.

## Reproduce the operator checks

Run the Python tests with CPU PyTorch and NumPy. The parity test compiles the host driver and compares all output elements.
Use the same fixture on a gfx1151 host with ROCm 10.2. The commands below assume an existing CMake build directory.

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

The comparison limit is 1e-5 absolute. Compare GPU single-row and batched projections bit for bit.
Check replay against an unchanged copy of the recurrent state. The operator fixtures do not require a checkpoint.

The fixture includes two GDP checks. The first compares two steps against the tensor equations.
The second uses five sequences of 20 steps with the wave32 reduction order in `gdp_wave.py`.
Each lane accumulates four products. Reduce 32 lane totals by halving the distance from 16 to 1.
The second reference rounds after each fused update. A different FP32 reduction can cross a BF16 midpoint before gating.
Thus the 1e-5 check applies to the specified operations and fixtures, not to every PyTorch backend.

For a real checkpoint, build the optional `nemochonk_rollback_gpu` target. Run `build/bin/nemochonk_rollback_gpu MODEL_DIR` in each exactness mode.
This test compares all 262,144 FP32 logits on each of 48 steps with plain decoding, at draft depths one through three.
It uses greedy and seeded sampling. It also checks that the C ABI refuses access to rejected rows.

Run `build/bin/nemochonk_tree_gpu MODEL_DIR` with default numerics to check all tree paths against serial decode.
The test compares full logits, GDP, KV, index keys and the draft anchor across page and sparse attention boundaries.

Build `nemochonk_lookup_gpu` to test file edits. Run `build/bin/nemochonk_lookup_gpu MODEL_DIR` in each mode.
The test compares full FP32 rows against serial AR at temperatures 0, 0.7 and 1.
Run `build/bin/nemochonk_kld_gpu MODEL_DIR` for the original 162 rows and the separate held-out gate.
Use `--original` during tuning. Reserve the held-out prompts for the final evaluation.

Run `build/bin/nemochonk_rollback_gpu MODEL_DIR --batch` to compare independent one-, four- and eight-slot engines.
The test rotates the order of the requests and mixes draft depths, limits and sampling policies.
It cancels one request, reuses its slot and checks every emitted logit row against single-stream AR.
