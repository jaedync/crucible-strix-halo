# Hy4.1 Flash: EXL3 and streamed Engram

See [Run Hy4.1-flash](models/hy4flash.md) for serving instructions and [engine/model/hy4flash/README.md](../engine/model/hy4flash/README.md) for the rank 3 module inventory.

## Scope and components

Crucible runs the EXL3 text model in UMA and keeps the n-gram table on NVMe.
The Honkware pack includes a 506 MB DFly2-LC shard (`mtp.safetensors`). Both EXL3 packs use the same K4 row format.
The official BF16 table is an alternative to K4. It uses 93,720,895,328 additional bytes on disk.

The [inspector](../engine/cli/hy4flash_inspect.cc) validates a local pack before GPU allocation.
The [CPU oracle](../engine/model/hy4flash/forward_ref.h) runs a small text model for reference parity.
The GPU plugin (`libcrucible_hy4flash.so`, [gpu_model.h](../engine/model/hy4flash/gpu_model.h)) handles weight upload, 16-worker NVMe Engram prefetch, unified paged KV, vision inference, and DFly2-LC serving.

### Sources and method

These revisions identify the checkpoints used for the layout and byte counts. GB means `10^9` bytes. GiB means `2^30` bytes.

| Repository | Revision | Index entries | Indexed shards | Index `metadata.total_size` (B) |
|---|---|---:|---:|---:|
| [Tencent](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff) | `e0835510` | 1,968 | 132 | 440,533,691,524 |
| [Xylolabs](https://huggingface.co/Xylolabs/Hy4.1-flash-EXL3-4.0bpw/tree/2f9d4a70184917b98347e1ec5758c58960aad60b) | `2f9d4a70` | 255,354 | 11 | 81,707,029,112 |
| [Honkware](https://huggingface.co/Honkware/Hy4.1-flash-exl3-4.0bpw/tree/6525742a91e7f4dbb92d7736f004e955168ff588) | `6525742a` | 255,577 | 12 | 82,838,795,462 |

The layout and byte counts come from the three configs, indexes, templates, and JSON headers of all 157 safetensors files.
Each `weight_map` entry maps to a shard name, and component payloads sum `data_offsets[1] - data_offsets[0]`.
The EXL3 indexes exclude `ngram_embedding.safetensors`. Honkware includes `mtp.safetensors` in its index. File sizes include headers.

The equations follow ExLlamaV3 v1.7.6:
[backbone](https://github.com/turboderp-org/exllamav3/blob/v1.7.6/exllamav3/architecture/hy_v4_flash.py),
[draft](https://github.com/turboderp-org/exllamav3/blob/v1.7.6/exllamav3/architecture/hy_v4_flash_dfly.py), and
[row codec](https://github.com/turboderp-org/exllamav3/blob/v1.7.6/exllamav3/modules/quant/exl3_lib/ngram_codec.py).
[Transformers PR 50903](https://github.com/huggingface/transformers/pull/50903) at `aac86b46` provides a second reference for the target.
Its Engram code uses an FP8 round trip, while these 4.1 configs set `engram_fp8_embedding=false`. Follow the checkpoint setting.

## Checkpoint contract

[The schema](../engine/model/hy4flash/schema.h) checks `HYV4FlashForConditionalGeneration` and `model_type=hy_v4_flash`.
The older Hy4 also uses this model type. Check the nested `text_config`, `vision_config`, and top-level `dfly_*` fields together.
The four Engram IDs in the config start at one. The DFly source IDs and tensor names start at zero.

[WeightSchema](../engine/model/hy4flash/weights.h) defines tensor names, dtypes, shapes, and padding.
Dense `.weight` tensors use logical shape `[out,in]`.
EXL3 `Q(I,O)` entries use `(in,out)`, where `I` is input width and `O` is logical output width.
In the official format, a linear projection uses `.weight`. In EXL3, `Q(I,O)` denotes these four tensors:

| Suffix | Storage |
|---|---|
| `.suh` | F16[I] input scales |
| `.svh` | F16[P] output scales, P = 128 ceil(O/128) |
| `.trellis` | I16[I/16,P/16,16K] |
| `.mul1` | I32 scalar; unsigned bits `0x83dcd12d` |

Both configs specify `exl3`, `mul1`, version 1.7.5, `out_scales=auto`, `head_bits=6`, and `vision_bits=6`.
The recorded averages are 4.07 and 4.10 bits. Dispatch on the actual trellis width `K`, not the average or H6 label.
The embedded config and tensor headers suffice at load time.

| Component | Counts of projections by K |
|---|---|
| Xylolabs text | 4: 62,976; 5: 3; 6: 428 |
| Honkware text | 4: 61,440; 5: 1,536; 6: 253; 8: 178 |
| Vision, either | 6: 162 |
| Honkware DFly | 3: 27; 4: 4; 5: 1; 6: 5; 7: 3; 8: 4 |

[host_exl3.h](../engine/exl3/host_exl3.h) handles tile repacking, input scales, normalized 128-point Hadamard transforms, `mul1`, and output scales.
The CPU `Matrix` adapter trims padded outputs.
The GPU loader and [hy4flash_kernels_tu.hip](../engine/model/hy4flash/hy4flash_kernels_tu.hip) dispatch per projection across `K = 3` to `8`.

For Xylolabs, K4 covers all routed experts, K5 covers layer 0, and K6 covers the remaining text projections.
For Honkware, K5 covers the routed down projections in layers 1, 2, and 41, and K4 covers the other routed expert matrices.
K8 covers Q-A, KV-A, the indexer query, and both latent projections. K6 covers the remaining packed text projections.

### Text layers and tensors

The token table `model.embed_tokens.weight` is `BF16[120832,3072]`. The separate `lm_head` is `Q(3072,120832)`.
Copy each embedding into four streams. Under `model.layers.L.`, use this schedule:

- L = 0: dense MLP and indexed attention.
- L = 1 to 41: one shared expert and 16 routed experts per token.
- L = 0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41: sparse MLA with 32 heads.
- The other 30 layers use 64 heads and a causal window of 512, including the current token.
- L = 1, 11, 21, 31: apply Engram before attention.

**Identity hyper-connections.** Use `hc_attn_layer.hc_pre.` and `hc_mlp_layer.hc_pre.` separately.
Each has F32 `hc_fn[8,12288]`, `hc_base[8]`, and `hc_scale[2]`.
For flat streams `X`, compute `z = fn X / sqrt(mean(X^2) + 1e-5)` and split `z` and `base` into two halves.
The input coefficients are `sigmoid(scale[0] z_0 + base_0) + 1e-6`. The output coefficients are `2 sigmoid(scale[1] z_1 + base_1) + 1e-6`.
Sum the four weighted streams, apply the input RMSNorm, run the sublayer, and apply the output RMSNorm.
Add the result to each original stream with its output coefficient. The residual matrix is the identity.

Use `BF16[3072]` gains for `input_layernorm`, `self_attn.post_proj_norm`, `post_attention_layernorm`, and the MLP output norm with epsilon `1e-5`.
At the end, `model.hc_head.hc_head_{fn,base,scale}` have shapes `[4,12288]`, `[4]`, and `[1]`.
Apply only the input mix, then apply `model.norm.weight` `[3072]` before the output head.

**Gated MLA.** Let `H` be the head count. Names in this table start with `self_attn.`.

| Tensor | EXL3 shape or storage | Operation |
|---|---|---|
| `q_a_proj`, `q_a_layernorm`, `q_b_proj` | Q(3072,1024), BF16[1024], Q(1024,H×256) | Keep the normalized query latent for the indexer. |
| `kv_a_proj_with_mqa`, `kv_a_layernorm` | Q(3072,576), BF16[512] | Trim 640 to 576. Normalize the first 512 channels. |
| `kv_b_proj.weight` | F16[H×448,512] | Expand 192 key and 256 value channels per head. |
| `learnable_sink_param` | F32[H] | Append one softmax logit with zero value. |
| `linear_gate`, `o_proj` | Q(3072,H×256), Q(H×256,3072) | Apply the elementwise sigmoid gate before output projection. |

Rotate the last 64 query channels and the shared 64 key channels in adjacent pairs.
Use interleaved M-RoPE sections `[12,10,10]`. The three coordinates agree on text.
Theta is `10,000,000` for sparse attention and `10,000` for sliding attention.
Scale each dot product by `1/16`. The CPU oracle expands keys, while GPU decode absorbs the non-rotary key projection into `Q`.

**Compressed indexer.** Each sparse layer adds `self_attn.compressed_indexer.`:

| Tensor | Storage |
|---|---|
| `query_projection`, `head_weight_projection.weight` | Q(1024,2048), F16[16,3072] |
| `token_key_projection.weight`, `token_key_norm.weight` | F16[128,3072], BF16[128] |
| `key_value_projection.weight`, `key_gate_projection.weight` | F32[128,128] each |
| `intra_group_ape`, `key_norm.weight` | F32[4,128], F32[128] |

Normalize each token key. For each of four slots, compute the value and gate projections.
Add the position bias to each gate and apply FP32 softmax over slots independently per channel.
Normalize the weighted sum and rotate its trailing 64 channels at the first position of the group.
Rotate the 16 query heads at the query position.
Compute `sum_h weight_h ReLU(q_h . k) / sqrt(16 * 128)`.
Select up to 511 earlier complete groups and reserve one group for the current causal tail.
This selects at most 2,048 tokens and skips the second selection stage.

**LatentMoE.** In `mlp.`, layer 0 uses `gate_proj` and `up_proj` `Q(3072,13824)`, `down_proj` `Q(13824,3072)`, and `post_fc2_norm`.
Layers 1 to 41 use these tensors:

- `gate.weight` `F16[512,3072]` and `gate.e_score_correction_bias` `F32[512]`. Compute `s = sigmoid(Wx)` and rank by `s + bias`.
  For each selected expert, use `3.998 s_i / (sum_selected s + 1e-20)`. The oracle selects the lower ID first on ties.
- `routed_expert_down_proj` `Q(3072,1536)` precedes the routed experts. `routed_expert_up_proj` `Q(1536,3072)` follows their weighted sum.
- Tencent stores BF16 `experts.gate_up_proj` `[512,3072,1536]` and `experts.down_proj` `[512,1536,1536]`.
  Each EXL3 pack splits these into `experts.E.{gate,up,down}_proj` `Q(1536,1536)`. Apply `SiLU(min(g,10)) * clamp(u,-10,10)`.
- `shared_experts.{gate,up}_proj` use `Q(3072,1536)` and `shared_experts.down_proj` uses `Q(1536,3072)`.
  Apply unclamped SwiGLU on this branch and on layer 0. Sum both branches before `combine_output_norm`.

### Engram

The four `model.layers.L.engram_layer.` blocks have 16 heads of 96 channels each.
The [test configuration](../tests/hy4flash/config.json) lists all 64 moduli, which are the next 64 primes after `10,312,000`.
Read the two lists of eight per layer in numeric layer order. Use their prefix sums within each layer as row offsets.

| Layer | Config key | Rows | Official shard number of 132 | K4 first row, byte offset |
|---:|---:|---:|---:|---:|
| 1 | 2 | 164,994,380 | 102 | 16,352 |
| 11 | 12 | 164,999,008 | 72 | 8,249,735,352 |
| 21 | 22 | 165,004,086 | 40 | 16,499,685,752 |
| 31 | 32 | 165,008,942 | 1 | 24,749,890,052 |

Use the pack's I32 `lookup_table` `[120832]`. Tencent stores `120818` entries before padding.
Map out-of-table positions to the mapped pad ID. Left-pad with `120002`. The image token is `120120`.
Advance the history for pad and image positions, and skip their residual update.

Let `V = 1 + max(map)`. Seed NumPy PCG64 with `10007 * (L+1)`, since `engram_seed` is zero.
Draw three integers in `[0, floor((2^63-1)/(2V)))` and set `m_i = 2 draw_i + 1`.
Multiply the mapped current, previous, and second-previous IDs by `m_0`, `m_1`, and `m_2`.
XOR the first two products for heads 0 to 7, and XOR all three for heads 8 to 15.
The row ID is `offset_h + (mix mod prime_h)`. No EOS reset occurs between adjacent positions.

Append `multi_head_embedding.embedding.` to the layer prefix. The two formats use these suffixes:

- Official `weight`: `BF16[rows,96]`, 192 bytes per row. Each file has an 8-byte length plus a 144-byte JSON header.
- EXL3 `trellis`: `I16[rows,25]`, 50 bytes per row. Word 0 is an FP16 scale, and the next 24 words hold 96 low-first nibbles.
  For channel `i`, assemble the 16-bit state from symbols `i, i-1, i-2, i-3`, low nibble first, modulo 96.
  Multiply the shared `mul1` code by the scale, then add `head_bias` `F16[16,96]`.
  Verify `head_offsets` and `head_vocab_sizes` `I64[16]` and `layer_multipliers` `I64[3]` against the config and map.

Normalize each row with `head_norm.weight` `F16[16,96]` and concatenate the 16 rows.
The pack fuses 16 `lookup_per_head_norms` and four `key_projs` from Tencent.
Use F16 `key_proj` `[12288,1536]` and `value_proj` `[3072,1536]`, with biases `[12288]` and `[3072]`.
The four F16 `norm_key.weight`, `norm_query.weight`, and `branch_scales` rows each have 3,072 channels.
Tencent stores the scales as `unified_per_hc_scales.C`.
Normalize the value with BF16 `unified_pre_gamma` `[3072]`. Engram RMSNorm uses epsilon `2^-23`.

For stream `c`, compute `u = dot(norm_key(k_c), norm_query(X_c)) / sqrt(3072)`.
Add `(sigmoid(sign(u) sqrt(max(|u|,1e-6))) + branch_scales_c) * normalized_value` to that stream.

### DFly2-LC

The block size is eight: one anchor and up to seven draft tokens. The target supplies the embedding and output head.
Under `model.dfly_layers.`, the official shard `model-00132-of-00132.safetensors` stores 91 BF16 tensors.
Honkware stores 223 tensors in `mtp.safetensors`. An explicit `--mtp FILE` selects an external draft instead of the indexed draft.

The packed draft uses K6 for fusion. Its logit correction uses K3 for gate and up, then K8 for down.
The table gives all five packed draft blocks in layer order.

| Projection | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Q-A | 3 | 3 | 3 | 3 | 3 |
| Q-B | 4 | 3 | 3 | 3 | 4 |
| KV-A | 8 | 8 | 8 | 4 | 4 |
| Output | 7 | 3 | 6 | 6 | 3 |
| Attention gate | 3 | 3 | 3 | 6 | 3 |
| MLP gate | 3 | 3 | 3 | 3 | 3 |
| MLP up | 3 | 3 | 7 | 3 | 3 |
| MLP down | 3 | 6 | 5 | 3 | 7 |

1. Apply `mtp_fusion.enorm` to the seed embedding and `hnorm` to the last accepted hidden state.
   Concatenate in that order and apply `eh_proj` `Q(6144,3072)` once.
   Initialize slot 0 with the seed and the remaining slots with mask ID `120009`.
   Add the projected vector to slots 0, 1, and 2 with F32 `gate`, `gate1`, and `gate2` `[3072]`.
2. Run five causal blocks. Blocks 0 to 4 read accepted target KV and indices from layers 25, 29, 33, 37, and 41.
   Append only causal local rows. Use the same 32-head MLA tensor layout with the draft projections.
   Apply the attention input and output norms, then `post_attention_layernorm` before the dense 9,216-wide SwiGLU.
   Add the two residuals in order. These blocks use one stream.
3. Apply `final_norm` and sample from the anchor slot first.
   For slot `i`, concatenate `logit_correction.hidden_norm` of the slot and `embed_norm` of the preceding sampled embedding.
   Apply `gate_proj` and `up_proj` `Q(6144,3072)`, SwiGLU, and `down_proj` `Q(3072,128)`.
   Multiply the result by F32 `slot_scale[i]` from `[7]` to form `r`.
   Add `out_proj.weight` `F16[120832,128]` times `r` to the target head logits.
4. Apply `confidence_head.proj` `F16[1,3200]` and bias `[1]` to `[slot hidden; r]` to get a confidence logit.
   Only verified tokens enter the sequence. The oracle uses the shared [linear walk](../engine/runtime/dflash_accept.h) for greedy verification.
   A mismatch or bonus token becomes the next anchor. Draft KV never modifies the accepted prefix.
   In non-exact multi-slot decode, `Hy4DflyBatchPass` (`Hy4GpuModel::ProposeBatch`) batches drafting when two or more active slots share an equal positive limit.
   It uses one device-to-host transfer and a `0.5` confidence cutoff per slot.
   Uneven limits and `CRUCIBLE_EXACT=1` use serial `Propose`.

### Vision and chat

The inspector checks `vit.`. The official encoder uses BF16. In both EXL3 packs:

- `embeddings.patch_embedding` is `F16[1152,3,16,16]` plus `[1152]`. `position_embedding.weight` is `BF16[16385,1152]`.
- Each of 27 `layers.L` uses 16 heads. `self_attn.{q,k,v,o}_proj` are `Q(1152,1152)`.
  `mlp.dense_h_to_4h` and `dense_4h_to_h` use 4,352 padded channels for 4,304 logical channels.
  Each linear operation has an F16 output bias. Both layer norms have F16 gains and biases `[1152]`.
- `perceive.norm.weight` is `BF16[1152]`. `proj.0` and `proj.2` have F16 weights `[4608,1152,2,2]` and `[3072,4608,1,1]` with output biases.
  `image_newline` is `F16[3072]`. The 2 x 2 merge produces text-width image embeddings.

The three chat templates have identical bytes and accept `high` and `no_think` (template default `high`).
The server keeps its configured default, and explicit `no_think` maps to `off` for Hy4 requests.
The [renderer](../rust/crucible-chat/src/template.rs) maps `max` and `xhigh` to `high` for this two-level template.
[The Hy4 parser](../rust/crucible-chat/src/tools/hy4.rs) handles `:opensource` tags and stop ID `120025`.
The [tests](../rust/crucible-chat/tests/hy41.rs) split reasoning and tool calls at character boundaries and check malformed blocks.

## Capacity and I/O

### 128 GiB shared memory

The payload figures are exact sums of tensor sizes in packed form.
Count shared UMA pages once. Do not add host RAM and GPU memory as separate capacities.

| Component | Bytes | GiB |
|---|---:|---:|
| Xylolabs text | 81,284,273,648 | 75.702 |
| Honkware text | 81,909,880,304 | 76.285 |
| Packed vision, either | 422,755,464 | 0.394 |
| Honkware draft | 506,159,694 | 0.471 |
| Official draft | 1,704,230,480 | 1.587 |
| Wired Engram table | 0 | 0 |

The Engram files stay on NVMe. Header mappings, read buffers, the OS page cache, and runtime allocations still use host memory.
The text totals include lookup maps. The EXL3 table also stores 13,408 bytes of auxiliary tensors before the rings.

For one sequence, let `T` be the allocated token capacity rounded up to 64. The GPU slab layout ([arena_plan.h](../engine/model/hy4flash/arena_plan.h)) uses:

- 512 latent and 64 rotary BF16 elements per position (`1,152` bytes per row).
- 12 full KV banks and one `FP32[128]` group key per four rows per bank.
- 30 rings of 512 rows each. Total slab bytes are `12 T * 1152 + 12 (T/4) * 512 + 30 * 512 * 1152`.
- `12 * 3 * 128 * 4` bytes for unfinished groups. Rotary positions derive from sequence lengths.
- Five lists of 2,048 I32 indices and five sets of seven local draft rows (`99,712` bytes total for these three extra buffers).

| T | Slab bytes | Slab GiB |
|---:|---:|---:|
| 32,768 | 521,011,200 | 0.485 |
| 131,072 | 2,030,960,640 | 1.891 |
| 262,144 | 4,044,226,560 | 3.766 |
| 524,288 | 8,070,758,400 | 7.516 |
| 1,048,576 | 16,123,822,080 | 15.016 |

Honkware text, vision, BF16 draft, one 1M slab, and the three extra buffers total `100,160,788,040` bytes (`93.282 GiB`).
The nominal `128 GiB` budget leaves `34.718 GiB` for the OS, runtime, page tables, staging, workspaces, and fragmentation.
These figures describe the allocation plan, not measured peak residency. The tiny FP32 oracle retains all rows for inspection.

### Random reads

A token needs `4 layers * 2 orders * 8 heads = 64` lookups, each requesting one row with `pread`.
With a 4 KiB page, a row of width `b` at file offset `o` touches `1 + floor(((o mod 4096) + b - 1)/4096)` pages.
A row that fits on one page costs one page in either format. Packed files do not align every row to a page boundary.

- BF16 starts at byte 152 with stride 192. Of 64 start offsets modulo 4096, three cross a page boundary.
- K4 starts at even offsets with stride 50. Of 2,048 start offsets, 24 cross a page boundary.
- With uniform head-local hashes, the finite tables give `66.99999983` (BF16) and `64.74999998` (K4) expected page touches per token.
  The table rounds these values for a cold cache with separate 4 KiB reads per touched page.

| Format | Useful bytes/token | Pages/token | Page bytes/token | IOPS at 20 tokens/s |
|---|---:|---:|---:|---:|
| K4 | 3,200 | 64.75 | 265,216 | 1,295 |
| BF16 | 12,288 | 67 | 274,432 | 1,340 |

At rate `R`, multiply the page count by `R`. BF16 adds `2.25 R` IOPS (`3.47%` more).
For average page time `L`, serial service takes about `64.75 L` (K4) or `67 L` (BF16). At `80 us`, this is `5.18` or `5.36 ms`.
For `Q` independent requests in flight, the ideal bound is `pages * L / Q`. At `Q=16`, this gives `324` or `335 us`.
The CPU oracle ([engram.h](../engine/model/hy4flash/engram.h)) reads synchronously, while the GPU plugin ([engram_ssd.h](../engine/model/hy4flash/engram_ssd.h)) runs 16 prefetch workers with a striped row cache.
BF16 avoids K4 decoding. Measure both prefill and decode before selecting the table.

### Disk requirements

These totals include 11 model shards, one Engram table, the specified draft, and seven small files:
`config.json`, `model.safetensors.index.json`, `tokenizer.json`, `tokenizer_config.json`, `processor_config.json`, `generation_config.json`, and `chat_template.jinja`.
They exclude conversion logs, optional recipes, filesystem overhead, and duplicate cache copies.
The four official BF16 table files total `126,721,232,480` bytes. Each K4 file uses `33,000,337,152` bytes.

| Pack | Draft | Disk with K4 (B) | Disk with BF16 (B) |
|---|---|---:|---:|
| Xylolabs | Target only | 114,770,624,205 | 208,491,519,533 |
| Xylolabs | Official | 116,474,865,749 | 210,195,761,077 |
| Honkware | Embedded | 115,902,433,117 | 209,623,328,445 |
| Honkware | Official instead of embedded | 117,100,489,400 | 210,821,384,728 |

## Integration map

| Subsystem | Shared reuse and plugin integration |
|---|---|
| [EXL3](../engine/exl3/README.md) | Reuses `st::Checkpoint`, random range reads, tile repack, `HostMul1MatVec`, and shared EXL3 linear kernels across `K = 3` to `8`. |
| [DeepSeek-V4.1](../engine/model/deepseekv41/README.md) | Shares PCG64 and prime generation through [engram_hash.h](../engine/layers/engram_hash.h), bounded prefetch queues, and `pinned_host_buf.h`. Uses a 12-source KV layout. |
| [Inkling 2](../engine/model/inkling2/cpu_forward.h) | Uses the inclusive lower bound `max(0,p-window+1)` with window 512 instead of Inkling's 1,024. Keeps latent rows instead of relative attention layout. |
| [Flash-Next](../engine/model/flashnext/geometry.h) | Reuses the four-stream organization with full-width dot products and identity residuals instead of the rank-320 mixer. |
| [NemoChonk](../engine/model/nemochonk/README.md) | Reuses the shared target verification walk. DFly reads sparse target indices and uses causal block attention instead of a DFlash lattice. |
| [KV pool](../engine/runtime/kv_page_pool.h) | Forks full pages and privatizes a partial tail before verification. Restores the ring, group tail, and two history tokens on rejection. |
| [Pass wait](../engine/runtime/pass_wait.h) | Uses the event wait on prompt passes of at least 256 rows. Keeps decode and verification on the short path. |

The model headers stay at rank 3. The rank 4 page pool stays in the runtime adapter.

## Reproduction

Configure CMake with the local ROCm root. Build all CPU `hy4flash` test targets and the inspector with ASan and UBSan:

```sh
cmake -S . -B build/hy -G Ninja -DROCM_PATH="$ROCM_PATH" \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
cmake --build build/hy -j4 --target \
  hy4flash_schema_test hy4flash_weights_test hy4flash_forward_test pr0_contracts_test \
  slice1_policy_test test_hy4flash_engram_prefetch test_hy4flash_paged_kv \
  test_hy4flash_arena_plan test_hy4flash_plugin_abi hy4flash_inspect
ctest --test-dir build/hy -R hy4flash --output-on-failure
cmake --build build/hy -j4 --target hy4flash_parity
python3 tools/kernel_regs.py check-spills build/hy/bin/hy4flash_parity
CRUCIBLE_EXACT=1 build/hy/bin/hy4flash_parity
```

Use the first command for the pack's K4 table. Use the second command for both official sidecars:

```sh
build/hy/hy4flash_inspect PACK
build/hy/hy4flash_inspect PACK --engram-dir BF16_DIR --mtp BF16_DIR/model-00132-of-00132.safetensors
```
