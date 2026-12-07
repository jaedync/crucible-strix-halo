# engine/model/inkling2: charter

Host-only C++20 geometry, pack validation, quantized embedding codec, state sizing, and CPU reference forward pass for the `inkling2_loop` model family (Inkling 2 Mini).

## Files

- `geometry.h` (leaf; standard library only): compile-time `kInkling2Mini` and `kInkling2Tiny` descriptors, logical application schedule, and cache-slot mapping.
- `family.h`: pre-HIP checkpoint family check (`IsInkling2Checkpoint`).
- `quant_embed.h`: ExLlamaV3 1D trellis embedding decoder (`embed.trellis` + `embed.signs`) and `embed_norm`.
- `tensors.h`: canonical tensor naming, strict-FP32 table, `+1` attention-residual query offset, `w13` de-interleave, cross-pass query merge, and NVFP4/MXFP8 expert dequantization.
- `pack_reader.h`: fail-closed validation of `kExl3Mul1`, `kUpstreamBlockFp`, and `kDenseBf16` checkpoints plus `F16`/`BF16`/`F32` host loading.
- `state.h`: `48`-application KV cache, `48 x 4` short-convolution ring buffers, and memory sizing helpers.
- `cpu_forward.h`: exact host `FP32`/`BF16` reference forward pass matching upstream `transformers` `Inkling2LoopForCausalLM`.

## Invariants

- Pure host C++20 with zero HIP dependency.
- Includes stay within `model/inkling2/` and lower-rank `exl3/` (`safetensors.h`, `embed_trellis.h`).
- No cross-family includes into `model/flashnext/`.
