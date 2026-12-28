# engine/model/muse_glimmer: charter

Geometry, pack validation, state sizing, CPU reference oracle, DFlash 2 drafter support, and `gfx1151` GPU plugin kernels for Meta `Muse-Glimmer-1.5-30B` (`muse_glimmer`).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kMuseGlimmer15_30B` and `kMuseGlimmerTiny` descriptors and 3:1 SWA-2048/NoPE-global layer schedule.
- `family.h`: pre-HIP checkpoint family check (`IsMuseGlimmerCheckpoint`) and fail-closed `config.json` parser.
- `pack_reader.h`: fail-closed validator and host loader for EXL3 `mul1` (`exl3` and `exl3-SC`, integer `K = 2..8` and half-integer `K = 2.5, 3.5`) and dense BF16/F16/F32 checkpoints. Vision tensors are ignored cleanly in text mode.
- `state.h`: KV cache sizing and pure-host FP32 reference state.
- `cpu_forward.h`: exact host CPU reference forward matching Hugging Face `MuseGlimmerForConditionalGeneration` (weightless `embed_norm`, centered pre/post norms with `1e-5`/`1e-8` eps, weightless QK norm + `qk_scale_factor`, 3:1 SWA-2048/NoPE, sigmoid output gating, `output_multiplier` + tanh softcap, DFlash 2 post-layer tap capture, and rooted tree evaluation).
- `dflash_geometry.h`, `dflash_pack.h`, `dflash_cpu_forward.h`: pure-host DFlash 2 drafter geometry, EXL3/BF16 single-file safetensors loader, and CPU reference (using raw `embed_tokens` and raw `lm_head`).
- `gpu_arena.h`, `gpu_state.h`: HIP device arenas, weight uploader (target + EXL3/BF16 DFlash 2 drafter), BF16 KV state, GPU prefix cache, and rollback staging.
- `forward_graph_cache.h`: pure-host bounded LRU graph cache and keys for target forward and DFlash 2 drafter HIP Graph replay.
- `gpu_exl3.h`: `gfx1151` Wave32 EXL3 `mul1` (`K = 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8`) FrontTile fused decode, Split-K WMMA, wide WMMA, and dense BF16/FP32 fallback kernels.
- `gpu_exl3_panel.h`: expand-once FP16 `256x128` WMMA prefill and fused SwiGLU panel kernels for EXL3 `mul1`.
- `gpu_kernels.h`: `gfx1151` Wave32 target norms, QK norm + RoPE/NoPE, exact/tree/split-KV/GQA-4-prefill/slot-batch attention, SwiGLU, logit softcap, GPU sampler, and DFlash 2 drafter kernels.
- `gpu_forward.h`: target forward, tree verify/compaction, slot-batch AR/verify, and DFlash 2 draft/commit orchestrators.
- `muse_glimmer_kernels_tu.hip`: standalone `gfx1151` translation unit compiled into `libcrucible_muse_glimmer.so`.

## Image input

Use `--vision 1` with the batch-v1 plugin. The ready event includes `"has_vision":true` after loading.
The default text path skips the image config, weights, and workspace.

- Convert images to RGB8. Use the Muse processor's aspect-preserving resize on a 28-pixel grid.
  Above an aspect ratio of 200:1, the server shrinks the image if it does not fit, and puts it in the center of an `RGB(128, 128, 128)` canvas of at most 200:1.
- Supply each image as a regular file of interleaved RGB bytes in row order. Do not send a PNG or a JPEG.
- Replace the chat template's single `<|patch|>` with `<|image_start|>` (200080), N patch tokens (200092), and `<|image_end|>` (200081).
- Set N to `(height / 28) * (width / 28)`. Each image can use 4096 tokens. Each prompt can use 256 images and 16384 image tokens.
- Add an `images` array to the open request. Order the entries by token position.
  Each entry has `offset` (zero-based index of the first patch token), `height`, `width`, `digest`, and `path` (absolute).
  Use the hexadecimal SHA-256 digest of `le32(height) || le32(width) || rgb`.
  Keep the files available until the open response. The plugin verifies the bytes before cache lookup.

The encoder duplicates each 14-pixel patch in temporal order. It uses window and full attention before a channel-major 2x2 shuffle.
The target replaces normalized token rows with the normalized projection. DFlash2 reads the resulting target taps and uses raw anchor and mask embeddings.
A cache hit requires the same tenant and ordered image identities, including offsets. Text without images uses the normal token prefix.

## Checks

- Run `muse_glimmer_cpu_test --vision-headers PACK` to check a checkpoint without a GPU.
- Run `python tests/muse_glimmer/vision_reference.py PATH_TO_CPU_TEST` with CPU PyTorch, NumPy, and safetensors.
- Run `test_muse_glimmer_gpu_parity PATH_TO_PLUGIN` to check the encoder, the target, image cache isolation, and DFlash2.

## Invariants

- Pure-host headers (`geometry.h`, `family.h`, `pack_reader.h`, `state.h`, `cpu_forward.h`, `dflash_geometry.h`, `dflash_pack.h`, `dflash_cpu_forward.h`, `forward_graph_cache.h`) have zero HIP dependency.
- Includes stay within `model/muse_glimmer/` and lower ranks (`gfx1151/`, `exl3/`, `layers/`, leaves).
- Zero VGPR spills and zero scratch across all kernels (`tools/kernel_regs.py check-spills`).
