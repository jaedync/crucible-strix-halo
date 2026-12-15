# DeepSeek-V4.1-Flash (`deepseek_v41`) Plugin Design and 128 GiB UMA Budget

Crucible v0.44.27 ships `libcrucible_deepseekv41.so` as its fifth model plugin.
All shapes, equations, tensor inventories, and byte counts come from primary upstream sources:

- `deepseek-ai/DeepSeek-V4.1-Flash-1214`: `config.json`, `inference/model.py`, `inference/engram.py`, `inference/kernel.py`, `inference/convert.py`, and `encoding/encoding.py`.
- `turboderp/DeepSeek-V4.1-Flash-1017-exl3` (branch `1.68bpw`, commit `4a72d559`): `config.json`, `model.safetensors.index.json`, `quantization_config.json`, all 18 shard safetensors headers, and the `ngram_embedding.safetensors` safetensors header.
- `deepseek-ai/deepseek-recipe`: `README.md` and `Cargo.toml`.

## 1. Architecture Summary

`DeepseekV41ForCausalLM` (`model_type: "deepseek_v41"`, text `model_type: "deepseek_v41_text"`, vision `model_type: "deepseek_v41_vision"`) combines six components that differ from Crucible's four existing model families:

1. **Shifted 4-stream Hyper-Connections (`hc_mult = 4`):**
   - Token embeddings expand to 4 identical residual copies `[B, L, 4, 5120]`.
   - `pre_mix` starts as the one-hot vector `[1, 0, 0, 0]`.
   - Each block computes `hc_mixes` twice: once before attention (`hc_attn_*`) and once before FFN (`hc_ffn_*`).
   - Attention consumes the incoming `pre_mix` from the previous sub-block, while `hc_attn_*` produces `attn_pre` for this block's FFN, plus `attn_post` and `attn_comb` for this block's attention residual update.
   - `hc_ffn_*` produces `ffn_pre` for the next layer's attention (or the final collapse before `norm` and `head` after layer 39).
   - `hc_mixes` flattens `[B, L, 4, 5120]` to `[B, L, 20480]`, applies RMSNorm over `20480` with `rms_norm_eps = 1e-20`, multiplies by `hc_*_fn` (`[24, 20480]`), and splits into `pre` (`sigmoid(x * scale[0] + base) + hc_eps`), `post` (`2 * sigmoid(x * scale[1] + base)`), and `comb` (`4 x 4`, row-softmax `+ hc_eps`, column normalization, then `hc_sinkhorn_iters - 1 = 19` alternating row and column normalizations with `hc_eps = 1e-6`).
   - `hc_post` updates stream `k` as `post[k] * sublayer + sum_j comb[j, k] * residual[j]`.

2. **Shared-KV Latent Attention with Grouped Low-Rank Output Projection:**
   - Every layer has `num_attention_heads = 64`, `num_key_value_heads = 1`, `head_dim = 512`, `qk_rope_head_dim = 64`, `q_lora_rank = 1280`, `o_lora_rank = 1024`, and `o_groups = 8`.
   - A single normalized latent `kv = kv_norm(wkv(x))` (`[B, L, 512]`) acts as both key and value.
   - Rotary position embeddings rotate the trailing 64 elements (`[-64:]`) as adjacent complex pairs `(2i, 2i+1)`.
   - Attention uses `softmax_scale = 512^-0.5`, a per-head learnable denominator bias `attn_sink[64]` (`sum_exp[h] += exp(attn_sink[h] - max[h])`), and inverse rotary conjugation on the trailing 64 elements of the attention output `o`.
   - `wo_a` is block-diagonal across `o_groups = 8` groups (`8` heads x `512 = 4096 -> 1024` per group). `wo_b` maps `8192 -> 5120`.
   - Layers `0`, `1`, and MTP layers `40..42` have `compress_ratio = 0`: sliding window `128` only, base `rope_theta = 10000`, and no YaRN scaling.
   - Layers `2..19` have `compress_ratio = 2`; layers `20..39` have `compress_ratio = 1`. Both use YaRN (`original_max_position_embeddings = 65536`, `factor = 16`, `beta_fast = 32`, `beta_slow = 1`) with `compress_rope_theta = 160000`.
   - Only four layers own compressed KV caches (`kv_source_layer_ids = [2, 8, 14, 20]`):
     - Layers `2`, `8`, and `14` pool `2` tokens into `1` latent using FP32 softmax-gated `wkv` + `wgate` (`Compressor`) with a persistent partial-group state across decode steps, then apply `RMSNorm`, RoPE at position `j * 2`, and group-16 FP4 E2M1 quantization with E4M3 scales.
     - Layer `20` has `ratio = 1`, so it applies `RMSNorm(wkv(x))` directly with no `wgate`.
     - Consumer layers `3..7`, `9..13`, `15..19`, and `21..39` read their source layer's compressed KV cache.

3. **Two-Level Sparse Indexer:**
   - Eight layers compute top-k selection (`index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`, `index_n_heads = 32`, `index_head_dim = 128`, `index_topk = 512`).
   - Only `kv_source_layer_ids = [2, 8, 14, 20]` own `wk`, `k_norm`, and `k_cache`. Index keys are derived from the pre-RoPE compressed latent, rotated on the trailing 64 dims at `j * ratio`, and quantized to group-32 FP4 with UE8M0 scales.
   - Layers `24`, `28`, `32`, and `36` reuse layer `20`'s `k_cache`.
   - Index score is `sum_h relu(dot(q_idx[h], k_idx)) * weights_proj(x)[h] * (128^-0.5 * 32^-0.5)`. A compressed slot `j` becomes visible when `(pos + 1) // ratio > j`.
   - **Level 1 (`candidate_source_layer_id = 20`):** groups compressed positions into blocks of `candidate_block_size = 8`, takes block maximums, pins the newest reachable block `(compress_len - 1) // 8` to `+inf`, and retains `candidate_topk_blocks = 2048` blocks (`16,384` positions).
   - **Level 2 (layers `24, 28, 32, 36`):** masks `index_score` outside layer `20`'s candidate mask before taking `index_topk = 512`.

4. **Engram SSD N-Gram Tables (`engram_layer_ids = [1, 14]`):**
   - Runs before `Block.forward` (and before capturing `main_hiddens` for DSpark).
   - Maps raw token IDs through a deterministic compressed vocabulary (`engram_compressed_vocab_size = 99092`), blocks look-back at sequence start and image spans (`DEAD = -1`), and hashes `2`-grams, `3`-grams, and `4`-grams across `8` heads (`24` hash columns per layer) with deterministic odd int64 multipliers (`default_rng(10007 * layer_id)`) and disjoint prime bucket ranges starting above `15,999,999`.
   - Looks up `24` rows of width `256` from `ngram_embedding.safetensors` (`F8_E4M3` weights + `F8_E8M0` block-32 scales, `264` bytes per row), projects `6144 -> 25600` via `wkv` into `key[4, 5120]` and `value[5120]`, and injects `gate[c] * value` per HC copy `c` where `gate[c] = sigmoid(copysign(sqrt(max(|dot[c]|, 1e-6)), dot[c]))`.

5. **Sparse MoE on All 40 Backbone Layers:**
   - Every layer `0..39` has `n_routed_experts = 384`, `num_experts_per_tok = 6`, `n_shared_experts = 1`, `moe_intermediate_size = 2304`, and `routed_scaling_factor = 1.5`.
   - Router uses `scoring_func = "sqrtsoftplus"` (`sqrt(softplus(x @ W_gate^T))`) and `topk_method = "noaux_tc"` (adds `bias` or `bias_vl` for selection only, gathers unbiased scores, normalizes by `sum + 1e-20`, multiplies by `1.5`).
   - SwiGLU applies asymmetric clamping (`swiglu_limit = 10.0`): `up = clamp(w3(x), -10, 10)` and `gate = clamp(w1(x), max=10)`, then `silu(gate) * up`.

6. **DSpark 3-Layer Speculative Drafter (`mtp.0..2`):**
   - Captures `h.mean(dim=2)` before backbone layers `[37, 38, 39]`, concatenates to `15360`, and projects through `mtp.0.main_proj` + `main_norm`.
   - Uses `dspark_block_size = 5`, `dspark_noise_token_id = 128799`, `128` routed experts (`top-3`), sliding-window `128` attention only, plus `mtp.2.markov_head` (rank `256` bigram bias) and `mtp.2.confidence_head` (`5376 -> 1`).

### 1017 EXL3 vs 1214 Reference Tensor Naming Differences

The loader handles both checkpoint revisions cleanly:

- `turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw` uses converted names without a `model.` prefix (`embed.weight`, `layers.{L}.attn.*`, `layers.{L}.ffn.*`, `head.*`, `norm.weight`, `mtp.{M}.*`).
- `wo_a` in `1.68bpw` is stored as `8` separate EXL3 slices (`layers.{L}.attn.wo_a.slice.{0..7}.{trellis,suh,svh,mul1}`) rather than one monolithic `wo_a.weight` tensor.
- `1017` includes unused `layers.{2,8,14,20}.attn.compressor.ape` (`F32`, `14,336` bytes total), which `inference/model.py` does not read and `1214` omits; the loader ignores it.
- `mtp.2.markov_head` uses `markov_w1.weight` / `markov_w2.weight` in `1017` and `embed.weight` / `head.weight` in `1214`; the loader accepts both.

## 2. Exact Byte Accounting (`turboderp` `1.68bpw`)

Every byte below is verified directly from the safetensors headers of `model-00001-of-00018.safetensors` through `model-00018-of-00018.safetensors` (`193,412` tensors, `0` discrepancies against `model.safetensors.index.json`) and `ngram_embedding.safetensors`.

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
| **Subtotal: Text backbone (no DSpark, no vision)** | **187,376** | **118,815,227,232** | **110.655** | Default min |
| DSpark MTP layers (`mtp.0..2` + `main_proj` + `markov_head` + `confidence_head`) | 4,836 | 3,967,322,432 | 3.695 | Optional (`--mtp-window`) |
| **Subtotal: Text + DSpark (no vision)** | **192,212** | **122,782,549,664** | **114.350** | Recommended default |
| Vision tower + aligner (`vision.*`, `aligner.*`, `image_*`) | 1,200 | 936,917,896 | 0.873 | Optional (`--vision`) |
| **Total GPU shards (all 18 files)** | **193,412** | **123,719,467,560** | **115.223** | Full multimodal |

### 2.2 NVMe-Streamed Engram Table (`ngram_embedding.safetensors`)

| Tensor | Dtype | Shape | Exact Bytes | Size (GiB) |
|---|---|---|---:|---:|
| `layers.1.engram.embed.weight` | `F8_E4M3` | `[384006168, 256]` | 98,305,579,008 | 91.554 |
| `layers.1.engram.embed.scale` | `F8_E8M0` | `[384006168, 8]` | 3,072,049,344 | 2.861 |
| `layers.14.engram.embed.weight` | `F8_E4M3` | `[384016682, 256]` | 98,308,270,592 | 91.557 |
| `layers.14.engram.embed.scale` | `F8_E8M0` | `[384016682, 8]` | 3,072,133,456 | 2.861 |
| **Total Engram payload (+ 504 B header)** | | | **202,758,032,904** | **188.833** |

Engram rows are never loaded into GPU memory. Each token reads `24` weight rows (`256 B` each) and `24` scale rows (`8 B` each) per Engram layer (`12,672 B` total per token across both layers) via `pread` on a descriptor configured with `POSIX_FADV_RANDOM`. Disabling kernel readahead prevents 128 KiB read amplification from thrashing the remaining OS page cache.

### 2.3 Per-Slot KV Cache and Indexer State Budget

Because only 4 layers own compressed KV caches (`L2`, `L8`, `L14` at `ratio = 2`; `L20` at `ratio = 1`), total compressed slots per context length `C` equal `3 * floor(C / 2) + C = 2.5 * C`.
Every layer also holds a fixed `128`-token sliding-window ring buffer (`40` backbone layers, plus `3` optional MTP layers). The `3` `ratio = 2` compressors hold `24 KiB` of partial-group FP32 state, and each slot holds `4 B/tok` of compressed-token Engram history (`engram_history_bytes`) for snapshot and resume. All sub-buffers align up to `256` bytes, matching `arena_plan.h` and `memory_fit.rs` byte-for-byte.

| Storage Tier | 16K (`16,384`) | 64K (`65,536`) | 256K (`262,144`) | 1M (`1,048,576`) |
|---|---:|---:|---:|---:|
| **Native reference (FP4-KV g16 E4M3 `288 B`, FP4-Idx g32 E8M0 `68 B`, FP8-Win `528 B`, Engram hist `4 B/tok`)** | **16.57 MiB** (`+0.19` MTP) | **58.48 MiB** (`+0.19` MTP) | **226.10 MiB** (`+0.19` MTP) | **896.60 MiB** (`+0.19` MTP) |
| FP8 middle tier (FP8-KV `528 B`, FP8-Idx `132 B`, FP8-Win `528 B`, Engram hist `4 B/tok`) | 28.45 MiB (`+0.19` MTP) | 105.98 MiB (`+0.19` MTP) | 416.10 MiB (`+0.19` MTP) | 1,656.60 MiB (`+0.19` MTP) |
| BF16 exact tier (BF16-KV `1024 B`, BF16-Idx `256 B`, BF16-Win `1024 B`, Engram hist `4 B/tok`) | 55.09 MiB (`+0.38` MTP) | 205.27 MiB (`+0.38` MTP) | 806.02 MiB (`+0.38` MTP) | 3,209.02 MiB (`+0.38` MTP) |

### 2.4 Reference layouts for 128 GiB of UMA

The table uses the native FP4/FP8 reference tier. For serving, v0.44.27 uses the BF16 tier from section 2.3.
With automatic fit enabled, the CLI checks that tier and the shared workspace in `deepseekv41_layout_fits_uma` before startup.

Assuming `125.0 GiB` usable Linux `MemTotal` (`512 MiB` BIOS UMA carveout) and the checked workspace budget from `arena_plan.h` and `memory_fit.rs`: `459,793,408 B` (`0.428 GiB`) at `--prefill 1024` (or `165,667,840 B` / `0.154 GiB` at `--prefill 256`, which budgets FP16 attention/MoE activations plus `64 MiB` EXL3 staging; standalone FP32 scratch doubles Q/O/MoE buffers to `~0.68 GiB` at `T = 1024`):

| Profile | Weights | KV Slots (Native FP4/FP8) | Working Scratch (`T=1024`) | Remaining OS + Engram Page Cache | Fits 128 GiB UMA |
|---|---:|---:|---:|---:|---|
| Text only + `4 x 256K` | 110.655 GiB | 0.883 GiB | 0.428 GiB | **13.034 GiB** | Yes (wide headroom) |
| Text only + `1 x 1M` | 110.655 GiB | 0.876 GiB | 0.428 GiB | **13.041 GiB** | Yes (wide headroom) |
| Text + DSpark + `4 x 256K` | 114.350 GiB | 0.884 GiB | 0.428 GiB | **9.338 GiB** | Yes (recommended) |
| Text + DSpark + `1 x 1M` | 114.350 GiB | 0.876 GiB | 0.428 GiB | **9.346 GiB** | Yes |
| Text + DSpark + Vision + `2 x 256K` | 115.223 GiB | 0.442 GiB | 0.428 GiB | **8.907 GiB** | Yes |
| Text + DSpark + Vision + `1 x 1M` | 115.223 GiB | 0.876 GiB | 0.428 GiB | **8.473 GiB** | Yes (tight; `--prefill 512`) |

Two operational requirements follow directly from this table:

1. **Streaming cold load:** Like `glm5next`'s `stream_loader.h`, load one shard at a time with bounded host staging (`<= 64 MiB`) and call `posix_fadvise(..., POSIX_FADV_DONTNEED)` after upload so host RSS never spikes into swap during startup.
2. **Engram page-cache discipline:** Do not charge `ngram_embedding.safetensors` (`188.833 GiB`) against GPU VRAM in `uma_fit.rs`. Reserve `6 GiB` to `8 GiB` of host/page-cache headroom (with `POSIX_FADV_RANDOM` on the Engram fd) so hot n-gram pages remain cached without triggering OOM or swap.

## 3. EXL3 K-Bit Coverage Audit (`mul1` Codebook)

All `48,120` quantized matrices in `turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw` use the standard EXL3 `mul1` codebook (`0x83DCD12D`, `0` `mcg` tensors).

| EXL3 Width `K` | Code | Dwords/Tile | Tensor Count | Checkpoint Roles | Crucible Core Support (`engine/exl3/`) | `libcrucible_deepseekv41.so` Status |
|---:|---:|---:|---:|---|---|---|
| `1.5` | `15` | `12` | 33,408 | Routed experts `L6..L34` (`29 x 384 x 3`) | `LaneWindow<15>`, `LaneStates<15>`, `DecodeLane<15>`, `Exl3GemmBody<15>` already present and unit-tested (`tests/lane_window_test.cpp`) | **Instantiated in `deepseekv41`** (`Dsv41Exl3GemvKernel<15>`, `Dsv41Exl3PrefillGemmKernel<15>`, and host decoder); not instantiated in `glm5next`/`flashnext` |
| `2.0` | `2` | `16` | 13,824 | Routed experts `L0..L5`, `L35..L39`, `mtp.0..2` | Full support | Instantiated in `deepseekv41` |
| `4.0` | `4` | `32` | 1 | `mtp.0.main_proj` | Full support | Instantiated in `deepseekv41` |
| `5.0` | `5` | `40` | 615 | Backbone attn (`wq_a/b`, `wkv`, `wo_a.slice.{0..7}`, `wo_b`), shared experts, compressor `wkv`/`wgate`, indexer `wq_b` | Full support | Instantiated in `deepseekv41` |
| `6.0` | `6` | `48` | 272 | `head`, `mtp.0..2` attn + shared experts, `vision.*`, `aligner.*` | Full support | Instantiated in `deepseekv41` |

`K = 1.5` (`code = 15`) fits every lane's 8-state window inside `27` bits (`shift + 27 <= 59 <= 64`), so `w2` is never needed in decode GEMV.
To keep `1.68bpw` plus future `2.25bpw` / `2.68bpw` quantizations supported without rebuilds, `deepseekv41` instantiates `K in {15, 2, 25, 3, 35, 4, 5, 6, 7, 8}` using Crucible's shared `engine/exl3/` transforms (`LinInLane`, `LinOutLane`, `LinScaleLane`) and kernel decoders (`DecodeLane`, `Exl3GemmBody`), adding zero entries to `tests/test_format_seam.py`.

## 4. Plugin architecture and integration

### 4.1 Standalone Plugin Layout

`deepseek_v41` follows Crucible's standalone Pillar 3 plugin contract (`libcrucible_glm5next.so` and `libcrucible_inkling2.so`), with zero changes to `engine/engine.hip`:

- `engine/model/deepseekv41/geometry.h` (rank 3 leaf; standard library only): `DeepseekV41Geometry`, `DeepseekV41VisionGeometry`, `kDeepseekV41Flash`, `kDeepseekV41Tiny`.
- `engine/model/deepseekv41/config.h`: `IsDeepseekV41Checkpoint`, fail-closed `ParseDeepseekV41ConfigJson`, `LoadDeepseekV41Config`.
- `engine/model/deepseekv41/arena_plan.h`: checked per-slot, workspace, and 128 GiB UMA byte planner.
- `engine/model/deepseekv41/engram_reader.h`: streaming `pread` + `POSIX_FADV_RANDOM` reader for `ngram_embedding.safetensors` (`F8_E4M3` + `F8_E8M0`), exact NumPy-compatible `PCG64` hash multipliers, prime bucket layout, and `EngramHashState`.
- `engine/model/deepseekv41/pack_reader.h`: safetensors index/shard validator and loader supporting dense (`BF16`/`F16`/`F32`) and EXL3 `mul1` (`K=15, 2..8, 25, 35`, including `wo_a.slice.{0..7}`).
- `engine/model/deepseekv41/cpu_ref.h`: exact host reference forward engine (prefill + autoregressive decode, sliding window, 4-source compressed KV, two-level sparse indexer, Engram, shifted 4-stream HC, `sqrtsoftplus` MoE, `o_groups` attention).
- `engine/model/deepseekv41/gpu_kernels.h` and `engine/model/deepseekv41/deepseekv41_kernels_tu.hip`: Wave32 `gfx1151` HIP kernels compiled with `SCRATCH=0`, `VSPILL=0`, `SSPILL=0`.
- `engine/ffi/deepseekv41_backend.h`, `engine/ffi/deepseekv41_backend.cc`, and `engine/ffi/deepseekv41_ffi.hip`: `crucible_plugin_v1` (`family_name = "deepseekv41"`) for both `libcrucible_deepseekv41_host.so` (CPU CI) and `libcrucible_deepseekv41.so` (`gfx1151` HIP), exporting only `crucible_plugin_v1` via `plugin_v1.map`.

### 4.2 Rust CLI, UMA Fit, `deepseek-recipe`, and Release Bundling

- **Plugin discovery and UMA fit:**
  - `crucible_plugin_v1.h`: `CRUCIBLE_PLUGIN_FAMILY_DEEPSEEKV41 = "deepseekv41"`.
  - `rust/crucible-chat/src/template.rs`: maps `model_type` `"deepseek_v41"` and `"deepseek_v41_text"` to family `"deepseekv41"`.
  - `rust/crucible-server/src/cli/formats.rs`: `DeepseekV41Config`, `is_deepseekv41()`, and fail-closed `deepseekv41_config()`.
  - `rust/crucible-server/src/cli/plugin_link.rs`: auto-discovers `libcrucible_deepseekv41.so` for `deepseek_v41` checkpoints.
  - `rust/crucible-server/src/cli/memory_fit.rs` and `uma_fit.rs`: exact per-slot byte accounting mirroring `arena_plan.h`, excluding SSD-streamed `ngram_embedding.safetensors` from GPU weight totals, and selecting safe 128 GiB UMA defaults (`4 x 256K` down to `1 x 64K`).
- **Prompt encoding, DSML tool calling, and GPU execution:**
  - `rust/crucible-chat/src/deepseekv41.rs` and `dsml.rs`: renders DeepSeek-V4.1 control tokens (`<｜User｜>`, `<｜Assistant｜>`, `<｜System｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`), numeric reasoning effort (`1..100`), spaced DSML tool calls (`<｜DSML｜ calls>`, `<｜DSML｜ invoke>`, `<｜DSML｜ parameter>`), and safe control-token boundary tokenization (`allow_special: false`).
  - Recommended default sampling: `temperature = 1.0`, `top_p = 1.0`.
  - `engine/model/deepseekv41/stream_loader.h`, `gpu_weights.h`, `gpu_state.h`, `gpu_kernels.h`, `gpu_model.h`, and `dspark.h`: bounded 64 MiB streaming shard loader, full 40-layer `gfx1151` GPU orchestrator with grid-strided MoE launches (`gridDim.y <= 65535`), channel-staggered fused `K = 1.5` and `K = 2.0` MoE GEMV, grouped WMMA prefill, and DSpark 3-layer speculative verification with lossless rollback.
- **Bundled 5-plugin packaging and container build:**
  - `tools/release_engine.py`, `tools/crucible_cli/bundle.py`, `install.sh`, `tools/build_release_plugins.sh`, `Makefile`, and `Dockerfile` build, verify, and ship `libcrucible_deepseekv41.so` alongside `crucible` and the other four plugins (`libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_qwen4.so`).
  - Build `libcrucible_deepseekv41.so` locally with CMake and Ninja:

```sh
cmake -S . -B build/deepseekv41 -G Ninja -DQWEN4_MODEL_TARGET=OFF -DCRUCIBLE_EMBED_RPATH=OFF
ninja -C build/deepseekv41 crucible_plugin_deepseekv41
mkdir -p build/lib
cp build/deepseekv41/lib/libcrucible_deepseekv41.so build/lib/libcrucible_deepseekv41.so
```
