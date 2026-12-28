# engine/model/muse_glimmer: charter

Rank 3 geometry, pack validation, state sizing, CPU oracle, DFlash 2 drafter, vision encoder, and `gfx1151` GPU kernels for Meta `Muse-Glimmer-1.5-30B` (`muse_glimmer`).
Parent: [engine/README.md](../../README.md).
See [Run Muse-Glimmer-1.5-30B](../../../docs/models/muse-glimmer.md).

## Files

| File | Role |
| --- | --- |
| `geometry.h` | Leaf header (stdlib only): `kMuseGlimmer15_30B`, `kMuseGlimmerTiny`, `kMuseVision`, and 3:1 SWA-2048/NoPE schedule |
| `family.h` | Pre-HIP checkpoint family check (`IsMuseGlimmerCheckpoint`) and fail-closed `config.json` parser |
| `pack_reader.h` | Fail-closed validator and host loader for EXL3 `mul1` (`exl3`/`exl3-SC`, integer `K = 1..8`, half-integer `K = 1.5, 2.5, 3.5`), dense BF16/F16/F32, and vision weights |
| `state.h` | KV cache sizing and pure-host FP32 reference state |
| `cpu_forward.h` | Host CPU reference matching Hugging Face `MuseGlimmerForConditionalGeneration`, vision encode, DFlash 2 taps, and tree evaluation |
| `verify_plan.h` | Pure-host FrontTile split-K and GQA-4 speculative attention dispatch predicates |
| `dflash_geometry.h` | Pure-host DFlash 2 drafter geometry and config parser |
| `dflash_pack.h` | EXL3 and BF16 single-file safetensors DFlash 2 drafter validator and loader |
| `dflash_cpu_forward.h` | Host CPU DFlash 2 reference using raw `embed_tokens` and raw `lm_head` |
| `forward_graph_cache.h` | Pure-host bounded LRU HIP Graph cache and keys for target forward and DFlash 2 replay |
| `gpu_arena.h` | HIP device arenas and weight uploaders for target, vision tower, and EXL3/BF16 DFlash 2 drafter |
| `gpu_state.h` | BF16 KV state, vision workspace, GPU prefix cache, and speculative rollback staging |
| `gpu_exl3.h` | Wave32 EXL3 `mul1` (`K = 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8`) FrontTile decode, Split-K WMMA, wide WMMA, and dense fallbacks |
| `gpu_exl3_panel.h` | Expand-once FP16 `256x128` WMMA prefill and fused SwiGLU panel kernels for EXL3 `mul1` |
| `gpu_kernels.h` | Wave32 norms, QK norm, RoPE/NoPE, exact/tree/split-KV/GQA-4-prefill/slot-batch attention, SwiGLU, softcap, GPU sampler, and DFlash 2 kernels |
| `gpu_spec_attn_gqa4.h` | Four-wave GQA-4 speculative attention sharing one KV head across four query heads for multi-slot verification |
| `gpu_vision_attention.h` | Tiled Wave32 WMMA and FP32 vision attention for the 50-layer ViT encoder (16 heads of 96 dimensions, 13 global and 37 windowed layers) |
| `gpu_forward.h` | Target forward, vision encode, tree verify/compaction, slot-batch AR/verify, and DFlash 2 draft/commit orchestrators |
| `muse_glimmer_kernels_tu.hip` | Standalone `gfx1151` translation unit compiled into `libcrucible_muse_glimmer.so` |

## Image input

Pass `--vision 1` to the batch-v1 plugin (`crucible serve --vision` sets this). The ready event reports `"has_vision":true` after loading.
Text mode skips vision config, weights, and workspace.

- Convert images to RGB8 with the Muse processor's aspect-preserving resize on a 28-pixel grid.
  Above a 200:1 aspect ratio, the server shrinks the image to fit and centers it on an `RGB(128, 128, 128)` canvas of at most 200:1.
- Supply each image as a regular file of interleaved RGB bytes in row order, not PNG or JPEG.
- Replace the chat template's single `<|patch|>` with `<|image_start|>` (`200080`), `N` patch tokens (`200092`), and `<|image_end|>` (`200081`).
- Set `N` to `(height / 28) * (width / 28)`. Limits are 4,096 tokens per image, 256 images per prompt, and 16,384 image tokens per prompt.
- Add an `images` array to the open request ordered by token position, with `offset`, `height`, `width`, `digest`, and absolute `path`.
  Compute `digest` as the hex SHA-256 of `le32(height) || le32(width) || rgb`. Keep files available until the open response.

The encoder duplicates each 14-pixel patch in temporal order, runs windowed and global attention, and applies a channel-major 2x2 shuffle.
The target replaces normalized token rows with the normalized projection. DFlash 2 reads target taps and uses raw anchor and mask embeddings.
A cache hit requires the same tenant and ordered image identities including offsets; text-only requests use the token prefix.

## Checks

- Run `muse_glimmer_cpu_test --vision-headers PACK` to validate a checkpoint without a GPU.
- Run `python3 tests/muse_glimmer/vision_reference.py PATH_TO_CPU_TEST` with CPU PyTorch, NumPy, and safetensors.
- Run `test_muse_glimmer_gpu_parity PATH_TO_PLUGIN` to check the encoder, target, image cache isolation, and DFlash 2.

## Invariants

- Pure-host headers (`geometry.h`, `family.h`, `pack_reader.h`, `state.h`, `cpu_forward.h`, `verify_plan.h`, `dflash_geometry.h`, `dflash_pack.h`, `dflash_cpu_forward.h`, `forward_graph_cache.h`) have zero HIP dependency.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Headers include only `model/muse_glimmer/`, `gfx1151/`, `exl3/`, `layers/`, and shared `runtime/` leaves (`dflash_accept.h`, `dflash_tree.h`, `pass_wait.h`).
- All plugin kernels compile with zero VGPR spills and zero scratch (`tools/kernel_regs.py check-spills`).
