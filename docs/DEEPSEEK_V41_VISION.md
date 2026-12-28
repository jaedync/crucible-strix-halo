# DeepSeek-V4.1 Vision Tower, Aligner, and Multimodal Prefix Caching

This specification defines the vision pipeline of `deepseek_v41` (`DeepseekV41ForCausalLM`).
See [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md) for the text backbone and UMA budget, and [Run DeepSeek V4.1 Flash](models/deepseek.md) for serving commands.
Every formula, shape, dtype, and byte count comes directly from primary upstream files.

## 1. Primary Sources

| Source | Revision / Commit SHA | Files Inspected |
|---|---|---|
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | `main` (`1589ebaad349c28fa53ee02584ff0b48c1728522`) | `config.json`, `inference/config.json`, `inference/vision.py` (L1-L119), `inference/image_processor.py` (L1-L176), `inference/model.py` (L117-L141, L350-L366, L794-L830, L970-L997, L1218-L1275), `inference/engram.py` (L129-L184), `inference/generate.py` (L29-L99), `inference/convert.py` (L100-L126), `encoding/encoding.py` (L41-L42, L436-L533), `model.safetensors.index.json`, shard headers `00001..00003` of `00048` |
| `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` | `main` (`4c50e518102133f3b071141087be2ba2f303ed09`) | `config.json`, `model.safetensors.index.json`, shard headers `00001`, `00017`, and `00018` of `00018` |
| `turboderp/DeepSeek-V4.1-Flash-1017-exl3` | `1.68bpw` (`4a72d55980fd56672eec4f9aabdff239fc961a29`) | `config.json`, `model.safetensors.index.json`, shard headers `00001`, `00017`, and `00018` of `00018` |

## 2. Vision Configuration Parameters

Verified from `config.json` (`vision_config`) across all three repositories:

| Parameter | Value | Source Reference |
|---|---:|---|
| `model_type` | `"deepseek_v41_vision"` | `config.json` `vision_config.model_type` |
| `num_hidden_layers` | `32` | `config.json` `vision_config.num_hidden_layers` |
| `hidden_size` | `1024` | `config.json` `vision_config.hidden_size` |
| `num_attention_heads` | `16` (`head_dim = 64`) | `config.json` `vision_config.num_attention_heads`, `vision.py:49-50` |
| `intermediate_size` | `2816` | `config.json` `vision_config.intermediate_size` |
| `patch_size` | `14` | `config.json` `vision_config.patch_size` |
| `rope_theta` | `10000.0` | `config.json` `vision_config.rope_theta` |
| `downsample_ratio` | `3` | `config.json` `vision_config.downsample_ratio` |
| `max_image_tokens` | `1024` | `config.json` `vision_config.max_image_tokens` |
| `min_pixels` | `295936` (`544 * 544`) | `config.json` `vision_config.min_pixels`, `model.py:125` |
| `max_wh_ratio` | `null` (upstream; Crucible enforces `200:1`) | `config.json` `vision_config.max_wh_ratio`, `rust/crucible-server/src/vision/mod.rs` |
| `image_token_id` | `129264` (`<｜deepseek_image｜>`) | `config.json` `image_token_id`, `encoding.py:41` |
| Text `hidden_size` | `5120` | `config.json` `text_config.hidden_size` |
| Vision RMSNorm `eps` | `1e-6` | `vision.py:25` (`class RMSNorm(dim, eps=1e-6)`) |

## 3. Image Preprocessing and Token Grid

Verified from `inference/image_processor.py:35-176`.

### 3.1 Grid Planning (`plan_image_grid`, `safe_resize`, `solve_resize_ratio`)

Given original image size `(width, height)` in pixels, `p = patch_size = 14`, `r = downsample_ratio = 3`, `min_pixels = 295936`, and `max_n_token = max_image_tokens = 1024`:

1. Optional aspect clamp (`image_processor.py:104-105`): when `max_wh_ratio` is set and `width > height * max_wh_ratio`, set `width = height * max_wh_ratio`.
2. Minimum area upscale (`image_processor.py:106-109`): when `0 < width * height < min_pixels`, set `ratio = sqrt(min_pixels / (width * height))`, `width = int(width * ratio)`, and `height = int(height * ratio)`.
3. Patch ceiling (`image_processor.py:110-111`):
   - `best_width = ceil(width / p) * p`
   - `best_height = ceil(height / p) * p`
4. Aligner token grid (`llm_grid`, `image_processor.py:39-43`):
   - `n_vit_h = best_height // p`, `n_vit_w = best_width // p`
   - `n_llm_h = ceil(n_vit_h / r)`, `n_llm_w = ceil(n_vit_w / r)`
   - `n_vit_h` and `n_vit_w` are integer patch counts and do not need to be multiples of `r = 3`. The aligner zero-pads the right and bottom edges to multiples of `r`.
5. LLM placeholder token count (`num_image_tokens`, `image_processor.py:35-36`):
   - `total_tokens = n_llm_h * (n_llm_w + 1) + 2`
6. Token budget shrink (`safe_resize` / `solve_resize_ratio`, `image_processor.py:46-67`):
   - If `total_tokens > max_n_token`:
     - Let `hw = height / width`, `cell = p * r` (`42`).
     - `max_w_float = sqrt((max_n_token - 2) / hw + 0.25) - 0.5`
     - `max_h_float = max_w_float * hw`
     - If `max_w_float < 1.0`: `best_height = ((max_n_token - 2) // 2) * cell`, `best_width = cell`.
     - Else if `max_h_float < 1.0`: `best_height = cell`, `best_width = (max_n_token - 3) * cell`.
     - Else:
       - `beta = min(floor(max_w_float) * cell / width, floor(max_h_float) * cell / height)`
       - `best_height = floor(height * beta / p) * p`
       - `best_width = floor(width * beta / p) * p`
     - Recompute `n_llm_h, n_llm_w = llm_grid(best_height, best_width, p, r)`. The resulting count satisfies `num_image_tokens(n_llm_h, n_llm_w) <= max_n_token`.

Crucible enforces three server-side limits in `rust/crucible-server/src/vision/mod.rs` on top of upstream `image_processor.py`:

- **Aspect ratio (`200:1`):** `check_dimensions` rejects images whose aspect ratio exceeds `200:1` with HTTP 400 before resize. Consequently, the upstream `max_w_float < 1.0` and `max_h_float < 1.0` extreme-aspect branches are unreachable in Crucible.
- **Pre-resize decode cap (`4 * max_pixels`):** `decode_bytes` rejects raw images exceeding `4 * max_pixels` (`16,777,216` pixels at the default `2048 * 2048` limit) with HTTP 400 before resize.
- **Resized area clamp (`--vision-max-pixels`):** After `solve_resize_ratio`, Crucible shrinks `(best_height, best_width)` by multiples of `patch_size` (`14`) until `best_height * best_width <= max_pixels` (default `2048 * 2048`, overridable via `--vision-max-pixels`).

### 3.2 Pixel Resize, Padding, and Normalization (`load_image`, `image_processor.py:115-129`)

1. Convert the source image to 3-channel RGB (`source.convert("RGB")`). Transparent inputs composite onto white in Crucible's image loader.
2. When `max_wh_ratio` is unset (`null` in `config.json`) or `orig_width < max_wh_ratio * orig_height`:
   - Resize and center-pad into `(best_width, best_height)` with Pillow `ImageOps.pad(..., color=(127, 127, 127))` using bicubic resampling (`centering = (0.5, 0.5)`).
   - Otherwise call `image.resize((best_width, best_height))`.
3. Normalize each `uint8` RGB channel `u`:
   - `x = (float(u) / 255.0 - 0.5) / 0.5` (mean `0.5`, std `0.5`, range `[-1.0, 1.0]`, rounded to BF16 in PyTorch).
4. Extract `n_vit_h * n_vit_w` patches in row-major `(gh, gw)` order. Flatten each patch in channel-major `(c, ph, pw)` order of length `3 * patch_size * patch_size = 588` (`image_processor.py:128`).

### 3.3 Prompt Placeholder Expansion (`image_processor.py:132-176`, `encoding.py:459-532`)

- In the prompt template, each image content block emits one special `<｜deepseek_image｜>` token (`129264`).
- Untrusted text fields reject or escape literal `<｜deepseek_image｜>` strings so user text never injects image placeholders (`encoding.py:478-503`). Crucible escapes literal occurrences with a zero-width space (`<\u{200b}｜deepseek_image｜>`).
- During multimodal input expansion, each single `<｜deepseek_image｜>` placeholder expands to `n_llm_h * (n_llm_w + 1) + 2` copies of `image_token_id` (`129264`).
- Each expanded span carries an internal per-position type sequence (`image_processor.py:132-137`):
  - Index `0`: `IMAGE_START` (uses learned vector `image_start[5120]`).
  - For each row `r` in `0..n_llm_h - 1`:
    - `n_llm_w` positions of `IMAGE` (uses aligner row `r * n_llm_w + c`).
    - `1` position of `IMAGE_NEW_LINE` (uses learned vector `image_newline[5120]`).
  - Last index `n_llm_h * (n_llm_w + 1) + 1`: `IMAGE_END` (uses learned vector `image_end[5120]`).

## 4. ViT and Aligner Equations

Verified from `inference/vision.py:8-119`.

1. **Patch Embedding (`PatchEmbed`, `vision.py:37-43`):**
   - `x = Linear(patches, vision.patch_embed.proj.weight[1024, 588], vision.patch_embed.proj.bias[1024])`
   - Output shape: `[N, 1024]`, where `N = n_vit_h * n_vit_w`.
2. **2D Axial Split-Half RoPE (`get_vision_cos_sin`, `apply_rotary`, `vision.py:8-21, 92`):**
   - `head_dim = hidden_size / num_attention_heads = 64`.
   - `rope_dim = head_dim / 2 = 32`, `quarter = head_dim / 4 = 16`.
   - `inv_freq[k] = 1.0 / (rope_theta ** (2 * k / rope_dim))` for `k` in `0..quarter - 1`.
   - For patch `(h, w)` (`h` in `0..n_vit_h - 1`, `w` in `0..n_vit_w - 1`):
     - `freqs[k] = h * inv_freq[k]` for `k` in `0..quarter - 1`.
     - `freqs[quarter + k] = w * inv_freq[k]` for `k` in `0..quarter - 1`.
     - `cos[j] = cos(freqs[j])`, `sin[j] = sin(freqs[j])` for `j` in `0..half - 1` (`half = 32`).
   - Apply split-half rotation to each head vector `u[0..head_dim - 1]` of `Q` and `K`:
     - `out[j] = u[j] * cos[j] - u[j + half] * sin[j]`
     - `out[j + half] = u[j + half] * cos[j] + u[j] * sin[j]`
3. **Transformer Block (`Block`, `vision.py:46-84`, 32 layers `0..31`):**
   - `RMSNorm` uses `eps = 1e-6` (`vision.py:25`), computed in FP32 and cast back.
   - `h1 = RMSNorm(x, norm1.weight, eps=1e-6)`.
   - `Q, K, V = chunk3(Linear(h1, wqkv.weight[3072, 1024], wqkv.bias[3072]))` (or split `q_proj`, `k_proj`, `v_proj` with biases in EXL3 checkpoints). DeepSeek-V4.1 ViT has no QK-norm.
   - Reshape `Q, K, V` to `[N, 16, 64]`, then apply 2D RoPE to `Q` and `K`.
   - Run full bidirectional scaled dot-product attention per head `h` with `scale = 1 / sqrt(64) = 0.125`, no causal mask, and no `attn_sink`.
   - `x = x + Linear(attn_out, wo.weight[1024, 1024], wo.bias[1024])`.
   - `h2 = RMSNorm(x, norm2.weight, eps=1e-6)`.
   - `gate, up = chunk2(Linear(h2, mlp.w1.weight[5632, 1024]))` (no bias; or split `mlp.gate_proj` and `mlp.up_proj` without bias).
   - Unclamped SwiGLU: `mid = silu(gate) * up` (`vision.py:71`, no `swiglu_limit` clamp).
   - `x = x + Linear(mid, mlp.w2.weight[1024, 2816])` (no bias).
4. **Final ViT Norm (`vision.py:96, 103`):**
   - `x = RMSNorm(x, vision.norm.weight[1024], eps=1e-6)`.
5. **Aligner (`Aligner`, `vision.py:106-119`):**
   - Reshape `x` to `[n_vit_h, n_vit_w, 1024]` and permute to `[1024, n_vit_h, n_vit_w]`.
   - Zero-pad right by `(-n_vit_w) % r` and bottom by `(-n_vit_h) % r` to `[1024, n_llm_h * r, n_llm_w * r]`.
   - Unfold non-overlapping `r x r` blocks in reading order `(bh, bw)`. Flatten each block in channel-major `(d, dh, dw)` order to length `1024 * 9 = 9216`.
   - `y1 = Linear(unfolded, aligner.w1.weight[5120, 9216], aligner.w1.bias[5120])`.
   - Exact erf GELU (`F.gelu` default `approximate="none"`): `y2 = 0.5 * y1 * (1 + erf(y1 / sqrt(2)))`.
   - `out = Linear(y2, aligner.w2.weight[5120, 5120], aligner.w2.bias[5120])`.
   - Output shape: `[n_llm_h * n_llm_w, 5120]`.

## 5. Multimodal Interactions in the Text Backbone

Verified from `inference/model.py:350-366, 794-830, 970-997, 1231-1275` and `inference/engram.py:160-184`.

1. **Embedding Replacement (`model.py:1231-1242, 1256-1261`):**
   - Embed `input_ids` with `embed.weight` to `[B, L, 5120]`.
   - Overwrite every image span `[start, start + span_len)` with `image_start`, `aligner` rows (`IMAGE`), `image_newline`, and `image_end`.
   - Expand `h` to 4 Hyper-Connection streams `[B, L, 4, 5120]` after the overwrite.
2. **Per-Token `image_mask` (`model.py:1252`):**
   - `image_mask[t]` is `true` for every position inside an image span (`IMAGE_START`, `IMAGE`, `IMAGE_NEW_LINE`, and `IMAGE_END`).
   - `image_mask[t]` is `false` for every text token, including decode steps.
3. **Engram `DEAD = -1` Look-Back Reset and Gate Masking (`model.py:363-364, 1254-1266`, `engram.py:160-175`):**
   - `engram_mask[t] = !image_mask[t]`.
   - `NgramHashState` writes `DEAD = -1` into its rolling history cache at every position where `engram_mask[t]` is `false`.
   - Any later text token whose look-back shift reaches a `DEAD` slot replaces that shift and all further shifts with `pad_id`, blocking n-grams across image spans.
   - `Engram.forward` forces `gate = 0` wherever `engram_mask[t]` is `false`, so image-span tokens receive zero Engram residual contribution.
4. **MoE Router `gate.bias_vl` (`model.py:820-824, 1129`):**
   - `bias_vl` applies per token on all 40 backbone layers (`0..39`).
   - When `image_mask[t]` is `true` and `gate.bias_vl` is loaded, top-k expert selection adds `gate.bias_vl`. Otherwise it adds `gate.bias`.
   - Routing weights always gather the unbiased `sqrtsoftplus` scores.
   - DSpark MTP blocks (`mtp.0..2`) always pass `image_mask = None` and never use `bias_vl`.
5. **Fast-Prefill (`Dsv41PrefillPlan`) Compatibility:**
   - Layers `0..19` run all rows `0..total` with `d_image_mask` and `d_engram_mask`, producing exact compressed KV caches for layers `2, 8, 14`, and `20`.
   - At `kDecoder = 20`, when `skip > 0`, the GPU runner advances `d_img_ptr += skip` alongside `h_cur`, `h_nxt`, `pm_cur`, and `pm_nxt`. Layers `20..39` therefore keep exact `bias_vl` alignment across chunked multimodal prefills.
   - `ResolveDsv41PrefillPlan` uses the same condition on both the session driver and `gpu_model.h`, avoiding chunk boundary mismatches when an image appears in a later chunk.

## 6. Checkpoint Tensor Formats and Byte Inventory

Both `1214` and `1017` checkpoints store vision tensors without a `model.` prefix (`vision.*`, `aligner.*`, `image_start`, `image_newline`, `image_end`).
Crucible's loader also accepts an optional `model.` prefix (`model.vision.*`, `model.aligner.*`, `model.image_*`).

### 6.1 Dense BF16 Vision Tower (`deepseek-ai/DeepSeek-V4.1-Flash-1214` and `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`)

In `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw`, all `266` vision tensors live in `model-00018-of-00018.safetensors`:

| Component | Tensor Names | Dtype & Shape | Tensors | Exact Bytes | Size (MiB) |
|---|---|---|---:|---:|---:|
| Patch Embed | `vision.patch_embed.proj.{weight,bias}` | `BF16 [1024, 588]`, `[1024]` | 2 | 1,206,272 | 1.15 |
| ViT Blocks (`0..31`) | `norm1.weight`, `norm2.weight`, `attn.wqkv.{weight,bias}`, `attn.wo.{weight,bias}`, `mlp.w1.weight`, `mlp.w2.weight` | `BF16` (`[3072,1024]`, `[1024,1024]`, `[5632,1024]`, `[1024,2816]`) | 256 | 822,476,800 | 784.38 |
| Final ViT Norm | `vision.norm.weight` | `BF16 [1024]` | 1 | 2,048 | 0.00 |
| Aligner | `aligner.w1.{weight,bias}`, `aligner.w2.{weight,bias}` | `BF16 [5120, 9216]`, `[5120, 5120]` | 4 | 146,821,120 | 140.02 |
| Delimiters | `image_start`, `image_newline`, `image_end` | `BF16 [5120]` | 3 | 30,720 | 0.03 |
| **Total Active Vision** | | | **266** | **970,536,960** | **925.58** |

### 6.2 EXL3 `K=6` `mul1` Vision Tower (`turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw`)

In `turboderp/DeepSeek-V4.1-Flash-1017-exl3@1.68bpw`, shard `17` holds split EXL3 `K=6` `mul1` projections (`q_proj`, `k_proj`, `v_proj`, `wo`, `gate_proj`, `up_proj`, `w2`, `aligner.w1`, `aligner.w2`) with `F16` biases and `F16` `patch_embed.proj.{weight,bias}`.
Shard `18` holds `image_start`, `image_newline`, and `image_end`, plus `96` unquantized duplicate `wqkv.{weight,bias}` and `mlp.w1.weight` tensors (`570,621,952` bytes, `544.19 MiB`).

| Component | Storage | Tensors | Exact Bytes | Size (MiB) |
|---|---|---:|---:|---:|
| Patch Embed | Dense `F16` (`[1024, 588]`, `[1024]`) | 2 | 1,206,272 | 1.15 |
| ViT Blocks (`0..31`) | EXL3 `K=6` `mul1` split `q/k/v/wo/gate/up/w2` + `F16` bias + `BF16` norms | 1,088 | 309,937,024 | 295.58 |
| Final ViT Norm | Dense `BF16 [1024]` | 1 | 2,048 | 0.00 |
| Aligner | EXL3 `K=6` `mul1` `w1/w2` + `F16` bias | 10 | 55,119,880 | 52.57 |
| Delimiters | Dense `BF16 [5120]` | 3 | 30,720 | 0.03 |
| **Active EXL3 Vision Loaded** | | **1,104** | **366,295,944** | **349.33** |
| Unused Duplicate `wqkv` / `w1` | Skipped when split EXL3 is present | 96 | 570,621,952 | 544.19 |
| **Total Shard Vision Tensors** | | **1,200** | **936,917,896** | **893.51** |

### 6.3 Linear Projection Resolution Priority

For each ViT block, Crucible resolves `qkv` and `mlp_in` in this order:

1. Fused EXL3 `mul1` (`attn.wqkv.trellis` or `mlp.w1.trellis`)
2. Split EXL3 `mul1` (`attn.{q,k,v}_proj.trellis` or `mlp.{gate,up}_proj.trellis`)
3. Fused dense (`attn.wqkv.weight` or `mlp.w1.weight`)
4. Split dense (`attn.{q,k,v}_proj.weight` or `mlp.{gate,up}_proj.weight`)

This priority supports `1214` dense BF16, `tekosML` `1.60bpw` dense BF16, `turboderp` `1.68bpw` split EXL3 `mul1`, and fused EXL3 checkpoints.
On `turboderp` `1.68bpw`, skipping duplicate dense tensors saves `544.19 MiB` of UMA.
Vision is on by default when the checkpoint has a vision tower and fits in UMA.
With `--no-vision` (internal plugin `--vision 0`), Crucible loads zero vision tensors and allocates zero vision arena memory.
When `crucible serve --vision` (internal plugin `--vision 1`) runs on a checkpoint without required vision tensors, loading fails closed with an explicit error.

## 7. Image-Aware Prefix Caching

Every token inside an image span shares the same raw token ID (`129264`).
To prevent false cache hits across distinct images of the same size:

- Each image carries a 64-hex SHA-256 `digest` computed over `(le32(height), le32(width), rgb_u8)`.
- In GPU batch sessions, `Dsv41PagedKvManager` (`engine/ffi/deepseekv41_paged_kv.h`) hashes `(offset, end, height, width, digest)` for every image span overlapping a 64-token page into its `PageKey` ([UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md)). `ClampDsv41CachedTokens` keeps cached boundaries from splitting an image span.
- In non-paged and host sessions (`engine/ffi/deepseekv41_backend.h`), `BuildDsv41CacheKey(ids, images)` keeps raw IDs for text tokens. Each image-span position `offset + k` maps to `kDsv41ImageKeyBase | hash30(digest, height, width, k)` (`kDsv41ImageKeyBase = 1 << 30`). `BatchConversationCache` keys prefix lookup, frontier capture, tail capture, and resident reuse on this key, and `Dsv41ImagesPrefixMatch` verifies full 256-bit digests ([CONVERSATION_CACHE.md](CONVERSATION_CACHE.md)).
- Follow-up turns with unchanged earlier images reuse KV, indexer, compressor, and Engram (`DEAD = -1`) state past the images without re-running the ViT.
- Replacing an image with different pixels of the same `(height, width)` diverges at `offset` and invalidates the suffix.
- Adding a new image in a later turn runs the ViT only on images whose span extends past `cached_tokens`.

## Related documents

- [Run DeepSeek V4.1 Flash](models/deepseek.md): curated packs, serving commands, and client test request.
- [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md): text backbone architecture, EXL3 K-bit coverage, and UMA budget.
- [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md): 64-token paged KV pool, prefix sharing, and SSD spill.
- [engine/model/deepseekv41/README.md](../engine/model/deepseekv41/README.md): rank 3 plugin modules and invariants.
- [Documentation index](README.md): all Crucible guides and references.
