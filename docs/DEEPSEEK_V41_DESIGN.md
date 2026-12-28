# DeepSeek-V4.1-Flash (`deepseek_v41`) Plugin Design and 128 GiB UMA Budget

Crucible ships `libcrucible_deepseekv41.so` as a standalone model plugin for `DeepSeek-V4.1-Flash`.
See [Run DeepSeek V4.1 Flash](models/deepseek.md) for setup commands, [DEEPSEEK_V41_VISION.md](DEEPSEEK_V41_VISION.md) for the vision tower and image-aware prefix caching, and [DSV41_EXPERT_STREAMING.md](DSV41_EXPERT_STREAMING.md) for NVMe routed-expert streaming.
All shapes, equations, tensor inventories, and byte counts come from primary upstream sources:

- `deepseek-ai/DeepSeek-V4.1-Flash-1214`: `config.json`, `inference/model.py`, `inference/engram.py`, `inference/kernel.py`, `inference/convert.py`, and `encoding/encoding.py`.
- `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (branch `1.68bpw`, commit `4a72d559`): `config.json`, `model.safetensors.index.json`, `quantization_config.json`, all 18 shard safetensors headers, and the `ngram_embedding.safetensors` header.
- `deepseek-ai/deepseek-recipe`: recipe overview and `Cargo.toml`.

## 1. Architecture Summary

`DeepseekV41ForCausalLM` (`model_type: "deepseek_v41"`, text `model_type: "deepseek_v41_text"`, vision `model_type: "deepseek_v41_vision"`) combines six components:

1. **Shifted 4-stream Hyper-Connections (`hc_mult = 4`):**
   - Token embeddings expand to 4 identical residual copies `[B, L, 4, 5120]`.
   - `pre_mix` starts as the one-hot vector `[1, 0, 0, 0]`.
   - Each block computes `hc_mixes` twice: once before attention (`hc_attn_*`) and once before FFN (`hc_ffn_*`).
   - Attention uses the incoming `pre_mix` from the previous sub-block. `hc_attn_*` produces `attn_pre` for this block's FFN, plus `attn_post` and `attn_comb` for this block's attention residual update.
   - `hc_ffn_*` produces `ffn_pre` for the next layer's attention (or the final collapse before `norm` and `head` after layer 39).
   - `hc_mixes` flattens `[B, L, 4, 5120]` to `[B, L, 20480]`, applies RMSNorm over `20480` with `rms_norm_eps = 1e-20`, and multiplies by `hc_*_fn` (`[24, 20480]`).
   - The output splits into `pre` (`sigmoid(x * scale[0] + base) + hc_eps`), `post` (`2 * sigmoid(x * scale[1] + base)`), and `comb` (`4 x 4`). `comb` runs row-softmax `+ hc_eps`, column normalization, and `hc_sinkhorn_iters - 1 = 19` alternating row and column normalizations with `hc_eps = 1e-6`.
   - `hc_post` updates stream `k` as `post[k] * sublayer + sum_j comb[j, k] * residual[j]`.

2. **Shared-KV Latent Attention with Grouped Low-Rank Output Projection:**
   - Every layer has `num_attention_heads = 64`, `num_key_value_heads = 1`, `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, and `o_groups = 8`.
   - A single normalized latent `kv = kv_norm(wkv(x))` (`[B, L, 512]`) acts as both key and value.
   - Rotary position embeddings rotate the trailing 64 elements (`[-64:]`) as adjacent complex pairs `(2i, 2i+1)`.
   - Attention uses `softmax_scale = 512^-0.5` and a per-head denominator bias `attn_sink[64]` (`sum_exp[h] += exp(attn_sink[h] - max[h])`). It then applies inverse rotary conjugation to the trailing 64 elements of `o`.
   - `wo_a` is block-diagonal across `o_groups = 8` groups (`8` heads x `512 = 4096 -> 1024` per group). `wo_b` maps `8192 -> 5120`.
   - Layers `0`, `1`, and MTP layers `40..42` have `compress_ratio = 0`: sliding window `128` only, base `rope_theta = 10000`, and no YaRN scaling.
   - Layers `2..19` have `compress_ratio = 2`, and layers `20..39` have `compress_ratio = 1`. Both ranges use YaRN (`original_max_position_embeddings = 65536`, `factor = 16`, `beta_fast = 32`, `beta_slow = 1`) with `compress_rope_theta = 160000`.
   - Only four layers own compressed KV caches (`kv_source_layer_ids = [2, 8, 14, 20]`):
     - Layers `2`, `8`, and `14` pool `2` tokens into `1` latent with FP32 softmax-gated `wkv` and `wgate` (`Compressor`) plus persistent partial-group state across decode steps. They then apply `RMSNorm`, RoPE at position `j * 2`, and group-16 FP4 E2M1 quantization with E4M3 scales.
     - Layer `20` has `ratio = 1`, so it applies `RMSNorm(wkv(x))` directly with no `wgate`.
     - Consumer layers `3..7`, `9..13`, `15..19`, and `21..39` read their source layer's compressed KV cache.

3. **Two-Level Sparse Indexer:**
   - Eight layers compute top-k selection (`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, `index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`).
   - Only `kv_source_layer_ids = [2, 8, 14, 20]` own `wk`, `k_norm`, and `k_cache`. Index keys derive from the pre-RoPE compressed latent, rotate on the trailing 64 dims at `j * ratio`, and quantize to group-32 FP4 with UE8M0 scales.
   - Layers `24`, `28`, `32`, and `36` reuse layer `20`'s `k_cache`.
   - Index score is `sum_h relu(dot(q_idx[h], k_idx)) * weights_proj(x)[h] * (128^-0.5 * 32^-0.5)`. A compressed slot `j` becomes visible when `(pos + 1) // ratio > j`.
   - **Level 1 (`candidate_source_layer_id = 20`):** groups compressed positions into blocks of `candidate_block_size = 8` and takes block maximums. It pins the newest reachable block `(compress_len - 1) // 8` to `+inf` and retains `candidate_topk_blocks = 2048` blocks (`16,384` positions).
   - **Level 2 (layers `24, 28, 32, 36`):** masks `index_score` outside layer `20`'s candidate mask before taking `index_topk = 512`.

4. **Engram SSD N-Gram Tables (`engram_layer_ids = [1, 14]`):**
   - Engram runs before `Block.forward` and before `main_hiddens` capture for DSpark.
   - It maps raw token IDs through a deterministic compressed vocabulary (`engram_compressed_vocab_size = 99092`) and blocks look-back at sequence start and image spans (`DEAD = -1`).
   - It hashes `2`-grams, `3`-grams, and `4`-grams across `8` heads (`24` hash columns per layer). Each layer uses odd int64 multipliers (`default_rng(10007 * layer_id)`) and disjoint prime bucket ranges above `15,999,999`.
   - It reads `24` rows of width `256` from the Engram table (`F8_E4M3` weights and `F8_E8M0` block-32 scales, `264` bytes per row). It projects `6144 -> 25600` via `wkv` into `key[4, 5120]` and `value[5120]`, then injects `gate[c] * value` per HC copy `c` (`gate[c] = sigmoid(copysign(sqrt(max(|dot[c]|, 1e-6)), dot[c]))`).

5. **Sparse MoE on All 40 Backbone Layers:**
   - Every layer `0..39` has `n_routed_experts = 384`, `num_experts_per_tok = 6`, `n_shared_experts = 1`, `moe_intermediate_size = 2304`, and `routed_scaling_factor = 1.5`.
   - The router uses `scoring_func = "sqrtsoftplus"` (`sqrt(softplus(x @ W_gate^T))`) and `topk_method = "noaux_tc"`. It adds `bias` or `bias_vl` for selection only, gathers unbiased scores, normalizes by `sum + 1e-20`, and multiplies by `1.5`.
   - Thinking-only dynamic routing (`think_moe_top_k` in `1..=min(32, n_routed_experts)` and `think_moe_alpha_norm`) applies Eq. 4 per-token normalization to `sqrtsoftplus` and `noaux_tc`.
   - With `s_e = sqrt(softplus((x @ W_gate^T)_e / gate_temp))` ranked by `s_e + bias_e`, `alpha_norm = true` divides the top-`r` unbiased scores by `Z_k = sum_{j=0..k-1} s_{e_j} + 1e-20` (`k = 6`). This preserves trained top-`k` weights while scaling extra experts by the same native denominator.
   - When `r == k`, both paths collapse to stock `k = 6` routing with zero extra launches. After `</think>`, routing returns to native `k = 6`.
   - Workspace sizing uses `moe_slots = max(T * K_max, blk_min * min(32, n_routed_experts))` (`0` extra UMA bytes at Flash `T >= 32`) and chunks wider thinking prefills across `moe_slot_cap`.
   - SwiGLU applies asymmetric clamping (`swiglu_limit = 10.0`): `up = clamp(w3(x), -10, 10)` and `gate = clamp(w1(x), max=10)`, then `silu(gate) * up`.

6. **DSpark 3-Layer Speculative Drafter (`mtp.0..2`):**
   - Captures `h.mean(dim=2)` before backbone layers `[37, 38, 39]`, concatenates to `15360`, and projects through `mtp.0.main_proj` and `main_norm`.
   - Uses `dspark_block_size = 5`, `dspark_noise_token_id = 128799`, `128` routed experts (`top-3`), sliding-window `128` attention only, `mtp.2.markov_head` (rank `256` bigram bias), and `mtp.2.confidence_head` (`5376 -> 1`).

### 1017 EXL3 vs 1214 Reference Tensor Naming Differences

The loader handles both checkpoint revisions:

- `turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw` uses converted names without a `model.` prefix (`embed.weight`, `layers.{L}.attn.*`, `layers.{L}.ffn.*`, `head.*`, `norm.weight`, `mtp.{M}.*`).
- `wo_a` in `1.68bpw` stores `8` separate EXL3 slices (`layers.{L}.attn.wo_a.slice.{0..7}.{trellis,suh,svh,mul1}`) rather than one monolithic `wo_a.weight` tensor.
- `1017` includes unused `layers.{2,8,14,20}.attn.compressor.ape` (`F32`, `14,336` bytes total), which `inference/model.py` does not read and `1214` omits. The loader ignores it.
- `mtp.2.markov_head` uses `markov_w1.weight` and `markov_w2.weight` in `1017`, and `embed.weight` and `head.weight` in `1214`. The loader accepts both.

## 2. Exact Byte Accounting (`turboderp` `1.68bpw`)

Every byte below comes directly from the safetensors headers of `model-00001-of-00018.safetensors` through `model-00018-of-00018.safetensors` (`193,412` tensors, `0` discrepancies against `model.safetensors.index.json`) and `ngram_embedding.safetensors`.

### 2.1 GPU-Resident Weight Shards

| Component | Tensors | Exact Bytes | Size (GiB) | Residency |
|---|---:|---:|---:|---|
| Routed MoE experts (`L0..39`, `384 x 3`) | 184,320 | 111,948,779,520 | 104.260 | GPU always |
| Attention (`wq_a/b`, `wkv`, `wo_a.slice.0..7`, `wo_b`, norms, `attn_sink`) | 2,040 | 3,173,572,480 | 2.956 | GPU always |
| Token embedding (`embed.weight`, BF16 `[129280, 5120]`) | 1 | 1,323,827,200 | 1.233 | GPU always |
| Shared MoE experts (`L0..39`, `w1/w2/w3`, K=5) | 480 | 886,518,240 | 0.826 | GPU always |
| Engram projections (`L1, L14`, `wkv` F16 + `q/k_weight` BF16) | 6 | 629,309,440 | 0.586 | GPU always |
| Output head (`head.*`, K=6) | 4 | 496,704,004 | 0.463 | GPU always |
| MoE routers (`gate.weight` F16, `bias` F16, `bias_vl` F32) | 120 | 157,378,560 | 0.147 | GPU always |
| Hyper-Connections (`hc_{attn,ffn}_{fn,base,scale}`, F32) | 240 | 157,295,040 | 0.146 | GPU always |
| Sparse Indexers (`L2,8,14,20,24,28,32,36`) | 48 | 29,447,200 | 0.027 | GPU always |
| KV Compressors (`L2,8,14,20`, incl. `ape`) | 36 | 11,566,108 | 0.011 | GPU always |
| Layer + final RMSNorms | 81 | 829,440 | 0.001 | GPU always |
| **Subtotal: Text backbone (no DSpark, no vision)** | **187,376** | **118,815,227,232** | **110.655** | Minimum (`--mtp-window 0 --no-vision`) |
| DSpark MTP layers (`mtp.0..2` + `main_proj` + `markov_head` + `confidence_head`) | 4,836 | 3,967,322,432 | 3.695 | Default on (`--mtp-window 0` opts out) |
| **Subtotal: Text + DSpark (no vision)** | **192,212** | **122,782,549,664** | **114.350** | Default text-only (`--no-vision`) |
| Vision tower + aligner (`vision.*`, `aligner.*`, `image_*`) | 1,200 | 936,917,896 | 0.873 | Default on (`--no-vision` opts out) |
| **Total GPU shards (all 18 files)** | **193,412** | **123,719,467,560** | **115.223** | Default multimodal |

The server loads DSpark by default (`default_mtp_window = 4096`) and vision by default when the checkpoint includes a vision tower.
On `1017`, the vision loader skips `96` unused duplicate dense tensors (`544.19 MiB`) and loads `349.33 MiB` of active EXL3 vision weights ([DEEPSEEK_V41_VISION.md](DEEPSEEK_V41_VISION.md)).

### 2.2 NVMe-Streamed Engram Table (`ngram_embedding.safetensors`)

| Tensor | Dtype | Shape | Exact Bytes | Size (GiB) |
|---|---|---|---:|---:|
| `layers.1.engram.embed.weight` | `F8_E4M3` | `[384006168, 256]` | 98,305,579,008 | 91.554 |
| `layers.1.engram.embed.scale` | `F8_E8M0` | `[384006168, 8]` | 3,072,049,344 | 2.861 |
| `layers.14.engram.embed.weight` | `F8_E4M3` | `[384016682, 256]` | 98,308,270,592 | 91.557 |
| `layers.14.engram.embed.scale` | `F8_E8M0` | `[384016682, 8]` | 3,072,133,456 | 2.861 |
| **Total Engram payload (+ 504 B header)** | | | **202,758,032,904** | **188.833** |

Each token needs 24 rows from each of two Engram layers. The host cache stores raw weights and scales.
A miss uses one 256-byte weight read and one 8-byte scale read. A token with 48 misses reads 12,672 bytes.
The reader sets `POSIX_FADV_RANDOM` to disable automatic readahead. It issues hints for known hashes in batches of 128 or more tokens.

### 2.3 Per-Slot KV Cache and Indexer State Budget

Layers 2, 8, and 14 each store one compressed row per two tokens. Layer 20 stores one row per token.
For a context of `C` tokens, these layers store `3 * floor(C / 2) + C` complete rows.
The allocator reserves at least one row per source and aligns each bank separately.
Every layer also holds a fixed `128`-token sliding-window ring buffer (`40` backbone layers, plus `3` MTP layers when DSpark is enabled).
The `3` `ratio = 2` compressors hold `24 KiB` of partial-group FP32 state. Each slot also holds `4 B/tok` of Engram history (`engram_history_bytes`) for snapshot and resume.
All sub-buffers align up to `256` bytes, matching `arena_plan.h` and `memory_fit.rs` byte-for-byte.

| Storage Tier | 16K (`16,384`) | 64K (`65,536`) | 256K (`262,144`) | 1M (`1,048,576`) |
|---|---:|---:|---:|---:|
| **Native storage (FP4-KV g16 E4M3 `288 B`, FP4-Idx g32 E8M0 `68 B`, FP8-Win `528 B`, Engram hist `4 B/tok`)** | **16.57 MiB** (`+0.19` MTP) | **58.48 MiB** (`+0.19` MTP) | **226.10 MiB** (`+0.19` MTP) | **896.60 MiB** (`+0.19` MTP) |
| FP8 middle tier (FP8-KV `528 B`, FP8-Idx `132 B`, FP8-Win `528 B`, Engram hist `4 B/tok`) | 28.45 MiB (`+0.19` MTP) | 105.98 MiB (`+0.19` MTP) | 416.10 MiB (`+0.19` MTP) | 1,656.60 MiB (`+0.19` MTP) |
| BF16 reference (BF16-KV `1024 B`, BF16-Idx `256 B`, BF16-Win `1024 B`, Engram hist `4 B/tok`) | 55.09 MiB (`+0.38` MTP) | 205.27 MiB (`+0.38` MTP) | 806.02 MiB (`+0.38` MTP) | 3,209.02 MiB (`+0.38` MTP) |

### 2.4 Reference layouts for 128 GiB of UMA

The GPU stores native FP4 and FP8 rows in both default and exact mode.
In the flat C++ slot planner (`PlanDeepseekV41SlotBytes`), a 1M slot with DSpark uses `936,163,328` bytes on GPU. Host history adds `4,194,304` bytes and six-step rollback adds `305,152` bytes (`897.09 MiB` total).

In batch serving, DeepSeek-V4.1 uses the unified dynamic paged KV pool (`kv_pool_layout.h`, see [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md)).
Each slot holds O(1) fixed device state (`2,930,688` bytes with DSpark) plus a `305,152`-byte rollback buffer (`3.09 MiB` per slot).
The shared pool allocates `233,308,160`-byte (`222.50 MiB`) segments of `4,096` 64-token pages (`56,960` bytes per page).
It reserves at least `2` segments (`445.00 MiB`) for `256K` context and `4` segments (`890.00 MiB`) for `1M` context.

Both the C++ and Rust planners use the phase-aliased GPU workspace (`PlanDeepseekV41WorkspaceLayout` in `arena_plan.h` and `deepseekv41_live_workspace_bytes` in `memory_fit.rs`).
Disjoint lifetimes (`PHASE_ENGRAM`, `PHASE_ATTN`, `PHASE_MOE`, and `PHASE_POST`) share one arena, cutting the 4,096-row workspace to `2,165,817,344` bytes (`2.017 GiB`).
Every total below includes `122,782,549,664` bytes of text and DSpark weights plus a `6 GiB` host reserve. Each total also adds the `186,250,496`-byte head screen, pinned Engram batches, and the `256 MiB` Engram cache.
The paged Rust columns also include the `0 MiB`-cache five-entry checkpoint headroom (`14,653,520` bytes).

| Prefill rows | Aliased workspace (bytes) | Flat C++ `4 x 262,144` (bytes) | Flat C++ `1 x 1,048,576` (bytes) | Paged Rust `8 x 262,144` (bytes) | Paged Rust `1 x 1,048,576` (bytes) |
|---:|---:|---:|---:|---:|---:|
| 256 | 282,003,968 | 130,924,643,744 | 130,914,936,224 | 130,481,942,640 | 130,925,509,360 |
| 1,024 | 847,759,360 | 131,528,147,872 | 131,518,440,352 | 131,085,446,768 | 131,529,013,488 |
| 2,048 | 1,548,972,032 | 132,279,692,192 | 132,269,984,672 | 131,836,991,088 | 132,280,557,808 |
| 4,096 | 2,165,817,344 | 132,997,200,800 | 132,987,493,280 | 132,554,499,696 | 132,998,066,416 |

At `125 GiB` (`134,217,728,000` bytes) of usable UMA, every layout in the table fits at all four prefill widths, including the default `4,096` rows.
With unified paged KV, `8 x 262,144` also fits a `1,024 MiB` conversation cache (`133,616,518,704` bytes at `4,096` rows).
These totals are admission estimates, not measured peaks.

The CLI computes the UMA budget from the minimum of `MemTotal`, pinnable `MemAvailable`, and any hard cap. Pinnable `MemAvailable` subtracts `CmaFree` and adds bounded `GPUReclaim` credit up to `MemTotal`.
For indexed DeepSeek-V4.1 checkpoints, `uma_fit.rs` reads one safetensors header at a time and sums aligned device tensor bytes for active components.
It excludes SSD Engram tables, and omits vision or DSpark tensors when those features are off.
It falls back to raw shard file sizes only when a header is unreadable (`123,739,918,197` bytes across the 18 `1017` files).

The loader streams one shard at a time with at most `64 MiB` of host staging and calls `POSIX_FADV_DONTNEED` after upload.
The `188.833 GiB` Engram table stays on disk.
The host reserve leaves room for the operating system and page cache.

## 3. EXL3 K-Bit Coverage Audit (`mul1` Codebook)

All `48,120` quantized matrices in `turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw` use the standard EXL3 `mul1` codebook (`0x83DCD12D`, `0` `mcg` tensors).

| EXL3 Width `K` | Code | Dwords/Tile | Tensor Count | Checkpoint Roles | Crucible Core Support (`engine/exl3/`) | `libcrucible_deepseekv41.so` Status |
|---:|---:|---:|---:|---|---|---|
| `1.5` | `15` | `12` | 33,408 | Routed experts `L6..L34` (`29 x 384 x 3`) | `LaneWindow<15>`, `LaneStates<15>`, `DecodeLane<15>`, `Exl3GemmBody<15>` unit-tested (`tests/lane_window_test.cpp`) | **Instantiated in `deepseekv41`** (`Dsv41Exl3GemvKernel<15>`, `Dsv41Exl3PrefillGemmKernel<15>`, and host decoder) |
| `2.0` | `2` | `16` | 13,824 | Routed experts `L0..L5`, `L35..L39`, `mtp.0..2` | Full support | Instantiated in `deepseekv41` |
| `4.0` | `4` | `32` | 1 | `mtp.0.main_proj` | Full support | Instantiated in `deepseekv41` |
| `5.0` | `5` | `40` | 615 | Backbone attn (`wq_a/b`, `wkv`, `wo_a.slice.{0..7}`, `wo_b`), shared experts, compressor `wkv`/`wgate`, indexer `wq_b` | Full support | Instantiated in `deepseekv41` |
| `6.0` | `6` | `48` | 272 | `head`, `mtp.0..2` attn + shared experts, `vision.*`, `aligner.*` | Full support | Instantiated in `deepseekv41` |

`K = 1.5` (`code = 15`) fits every lane's 8-state window inside `27` bits (`shift + 27 <= 59 <= 64`), so decode GEMV uses no `w2` load.
The `deepseekv41` plugin instantiates `K in {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8}` with shared `engine/exl3/` transforms and decoders.
This set covers `1017` `1.68bpw`, `1214` `1.60bpw`, and `1214` `1.55bpw`, including `K = 1`, per-expert mixed `K`, and asymmetric routed `(K_gu, K_dn)` MoE pairs.
The `tests/test_format_seam.py` allowlist stays unchanged.

## 4. Plugin architecture and integration

### 4.1 Standalone Plugin Layout

`deepseek_v41` implements Crucible's standalone `crucible_plugin_v1` contract (see [ARCHITECTURE.md](ARCHITECTURE.md) and [engine/model/deepseekv41/README.md](../engine/model/deepseekv41/README.md)), with zero changes to `engine/engine.hip`:

- `engine/model/deepseekv41/geometry.h` (rank 3 leaf; standard library only): `DeepseekV41Geometry`, `DeepseekV41VisionGeometry`, `kDeepseekV41Flash`, `kDeepseekV41Tiny`.
- `engine/model/deepseekv41/config.h`: `IsDeepseekV41Checkpoint`, fail-closed `ParseDeepseekV41ConfigJson`, `LoadDeepseekV41Config`.
- `engine/model/deepseekv41/arena_plan.h` and `engine/model/deepseekv41/kv_pool_layout.h`: checked per-slot, phase-aliased workspace, paged KV segment, and 128 GiB UMA byte planners.
- `engine/model/deepseekv41/engram_reader.h`: streaming `pread` and `POSIX_FADV_RANDOM` reader for `1017` `ngram_embedding.safetensors`, `1214` split `engram-*.safetensors` / `ngram_embedding-*.safetensors`, and `external_engram.json` (root or nested `external_engram/` shards). It includes a 254 MiB host raw-row cache (`RawRowCache`), `POSIX_FADV_WILLNEED` hints, chunked FP8 projection streaming, and exact `PCG64` hash state.
- `engine/model/deepseekv41/pack_reader.h`: safetensors validator for dense (`BF16`/`F16`/`F32`), native FP8 (`fp8_checkpoint.h`), and EXL3 `mul1` (`K in {1, 15, 2, 25, 3, 35, 4, 5, 6, 7, 8}`). It supports `wo_a.slice.{0..7}` and asymmetric or mixed routed MoE widths.
- `engine/model/deepseekv41/cpu_ref.h`: exact host reference forward engine (prefill and decode, sliding window, 4-source compressed KV, two-level sparse indexer, Engram, shifted 4-stream HC, `sqrtsoftplus` MoE, `o_groups` attention).
- `engine/model/deepseekv41/gpu_kernels.h`, `engine/model/deepseekv41/deepseekv41_kernels_tu.hip`, and `engine/model/deepseekv41/deepseekv41_vision_kernels_tu.hip`: Wave32 `gfx1151` HIP kernels compiled with `SCRATCH=0`, `VSPILL=0`, `SSPILL=0`.
- `engine/ffi/deepseekv41_backend.h`, `engine/ffi/deepseekv41_backend.cc`, `engine/ffi/deepseekv41_ffi.hip`, `engine/ffi/deepseekv41_paged_kv.h`, and `engine/ffi/deepseekv41_gpu_paged_storage.h`: `crucible_plugin_v1` (`family_name = "deepseekv41"`) for both `libcrucible_deepseekv41_host.so` (CPU CI) and `libcrucible_deepseekv41.so` (`gfx1151` HIP), exporting only `crucible_plugin_v1` via `engine/ffi/plugin_v1.map`.

### 4.2 Rust CLI, UMA Fit, `deepseek-recipe`, and Release Bundling

- **Plugin discovery and UMA fit:**
  - `engine/ffi/crucible_plugin_v1.h`: `CRUCIBLE_PLUGIN_FAMILY_DEEPSEEKV41 = "deepseekv41"`.
  - `rust/crucible-chat/src/template.rs`: maps `model_type` `"deepseek_v41"` and `"deepseek_v41_text"` to family `"deepseekv41"`.
  - `rust/crucible-server/src/cli/formats/deepseekv41.rs`: `DeepseekV41Config`, `is_deepseekv41()`, and fail-closed `deepseekv41_config()`.
  - `rust/crucible-server/src/cli/plugin_link.rs`: discovers `libcrucible_deepseekv41.so` automatically for `deepseek_v41` checkpoints.
  - `rust/crucible-server/src/cli/memory_fit.rs`, `rust/crucible-server/src/cli/uma_fit.rs`, and `rust/crucible-server/src/cli/uma_fit/ladders.rs`: mirror `arena_plan.h` and `kv_pool_layout.h` accounting. They exclude SSD-streamed Engram tables from GPU weights while charging GPU-resident projections and the `256 MiB` cache budget. On `128 GiB` UMA, the auto-fit ladder starts at `8 x 256K` with `2048`, `1024`, and `0 MiB` cache steps. It then steps through `4 x 256K`, `2 x 256K`, `1 x 256K`, and `1 x 64K` down to `1 x 16K`.
- **Prompt encoding, DSML tool calling, and GPU execution:**
  - `rust/crucible-chat/src/deepseekv41.rs` and `rust/crucible-chat/src/deepseekv41/dsml/`: render DeepSeek-V4.1 control tokens (`<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`) and numeric reasoning effort (`1..100`). They parse spaced DSML tool calls (`<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`) with control-token boundary tokenization (`allow_special: false`).
  - Default sampling in `rust/crucible-server/src/cli/defaults.rs`: `temperature = 1.0`, `top_p = 1.0`.
  - `engine/model/deepseekv41/native_kv.h`, `stream_loader.h`, `gpu_weights.h`, `gpu_state.h`, `gpu_kernels.h`, `gpu_model.h`, `moe_widths.h`, and `dspark.h`: implement native FP4/FP8 KV storage and bounded 64 MiB streaming shard loads. The 40-layer `gfx1151` orchestrator uses grid-strided MoE launches (`gridDim.y <= 65535`) and grouped WMMA prefill. It runs fused `K in {1, 1.5, 2, 2.5, 3, 3.5, 4}` and asymmetric `(K_gu, K_dn)` MoE GEMV plus DSpark rollback.
- **Bundled 8-plugin packaging and container build:**
  - `tools/release_engine.py`, `tools/crucible_cli/bundle.py`, `install.sh`, `tools/build_release_plugins.sh`, `Makefile`, and `Dockerfile` build, verify, and ship all eight plugins with `crucible`. The bundle includes `libcrucible_deepseekv41.so` and the other seven plugins (`libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_hy4flash.so`, `libcrucible_inkling2.so`, `libcrucible_muse_glimmer.so`, `libcrucible_nemochonk.so`, `libcrucible_qwen4.so`).
  - Build `libcrucible_deepseekv41.so` locally with CMake and Ninja:

```sh
cmake -S . -B build/deepseekv41 -G Ninja -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF
ninja -C build/deepseekv41 crucible_plugin_deepseekv41
mkdir -p build/lib
cp build/deepseekv41/lib/libcrucible_deepseekv41.so build/lib/libcrucible_deepseekv41.so
```
