# NemoChonk Nano

This module implements the NemoChonk Nano Preview checkpoint, text and vision models, MTP and DFlash2 drafters, and HIP forward schedule.
Parent: [engine/README.md](../../README.md).
Kernels: [kernels/README.md](kernels/README.md).
Design contract: [docs/NEMOCHONK_DESIGN.md](../../../docs/NEMOCHONK_DESIGN.md).

## Weight layout and trunk sidecar

The host and HIP builds share one forward schedule.
The FFI layer in `engine/ffi/nemochonk_backend.h` manages requests, sampling, prefix caches, and rollback.

In non-exact GPU mode (`EXACT=0` with the `CRUCIBLE_` prefix), the loader packs projections into one contiguous arena with fitted BF16 scales:

- GDP inputs use `Q4_G32`; GDP outputs and DSA `wq`, `wk`, `wv`, and `wo` use `Q6_G32`.
- Dense and shared FFNs use `Q5_G32`.
- Router, routed `down_proj` and `up_proj`, indexer, and the first 65,536 vocabulary rows use `Q8_G64`; the other 196,608 rows use `Q6_G32`.
- MTP drafts use `Q4_G32` for large projections and the first 16,384 vocabulary rows, plus one target-scored candidate per 32-ID tail band.
- Routed experts keep MXFP4 weight codes in all modes, with lossless 2-bit packed UE8M0 scales in non-exact mode.

At widths `1..32`, a Q4 head screen bounds all 262,144 IDs and rescores survivors with exact Q8/Q6 weights.
It serves eligible greedy, min-p, DRY-guarded, and constrained draws when the packet certifies `eff_peak == raw_peak`.
Full-logit requests, base penalties (`presence`, `frequency`, `repetition`), uncertified constrained or DRY packets, `top_k`, `top_p`, wide margins, and widths above 32 run the full head.
Exact mode (`EXACT=1`) keeps exact MXFP8 and lossless BF16 Huffman weights.

`./crucible setup` enables the `full-k54` EXL3 trunk by default (opt out with `--nemo-trunk stock`).
Pass `--trunk DIR` to `crucible serve`, or set `NEMO_TRUNK` (with the `CRUCIBLE_` prefix) to a directory holding `trunk.safetensors` and `trunk.safetensors.index.json`.
The pack uses version 1 `nemochonk.exl3.mul1` (`full-k54`, beam 64, `sigma_reg` 0.30) across 144 logical projections (240 matrices: K4 on GDP keys, K5 on other matrices).
The HIP loader verifies base shards and sidecar digests before use.

In non-exact mode, `native_prefill` (`NativePrefill::kAll`, `+2,688 MiB`) loads by default for both `full-k54` and stock trunks.
It reserves `1,280 MiB` for exact MXFP8 weights and `1,408 MiB` for compact `Q5/Q4/Q6` GDP weights; MoE, indexer, and GDP logits reuse `Q8_G64`.
Append `,native_prefill=off` to a trunk path (or set `NEMO_TRUNK=native_prefill=off` with the `CRUCIBLE_` prefix) to disable it.
Override modes `native_prefill=mx8`, `native_prefill=bf16`, and `native_prefill=fp32_gdp` remain accepted.

Download the prebuilt `full-k54` sidecar (`1.88 GB`):

```sh
hf download jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54 \
  --local-dir ./NemoChonk-Nano-95B-A7B-EXL3-full-k54
(cd NemoChonk-Nano-95B-A7B-EXL3-full-k54 && sha256sum -c SHA256SUMS)
```

Or build it locally on a ROCm host (`rocblas` and `rocsolver` required):

```sh
cmake --build build --target nemochonk_trunk_capture nemochonk_trunk_encode nemochonk_trunk_pack
uv run tools/nemochonk_trunk_windows.py /path/to/NemoChonk-Nano-95B-A7B-Preview/tekken.json ./cal
build/bin/nemochonk_trunk_capture /path/to/NemoChonk-Nano-95B-A7B-Preview ./cal/windows.i32 ./capture
build/bin/nemochonk_trunk_encode /path/to/NemoChonk-Nano-95B-A7B-Preview ./capture ./raw --no-control
build/bin/nemochonk_trunk_pack ./raw ./full-k54
```

## Prefill passes, speculation, and slots

`NEMOCHONK_PREFILL_16K` defaults to `ON`, and `NEMOCHONK_WIDE_PREFILL` defaults to `OFF`.
If both are `ON`, `NEMOCHONK_PREFILL_16K` sets the pass size.
Exact GPU mode and the CPU reference use 256 rows.

| Build option | Uncontended pass rows | `kWorkspaceBudget` (`schema.h`) | Delta vs 4K |
| --- | ---: | ---: | ---: |
| `-DNEMOCHONK_PREFILL_16K=OFF` | 4,096 | 640 MiB | base |
| `-DNEMOCHONK_PREFILL_16K=OFF -DNEMOCHONK_WIDE_PREFILL=ON` | 8,192 | 1,024 MiB | +384 MiB |
| `NEMOCHONK_PREFILL_16K=ON` (default) | 16,384 | 1,792 MiB | +1,152 MiB |

`kVisionWorkspaceBytes` stays at `528 MiB` across all pass sizes.
In default multi-slot GPU serving (`--prefill-interleave` defaults to `10`), a contended interleaved chunk runs up to `2,048` rows.
Active decoders step at layer boundaries inside that chunk.
Without interleaved decoders, contended prefill caps at `512` rows (`256` in exact mode).

With one GPU slot, the server defaults to MTP-5 at temperature 0 and MTP-3 at positive temperatures.
Set `spec` in `0..5` (up to 8 target rows with tree branches).
Multi-slot default mode uses MTP-3 through 5 active requests, MTP-2 at 6 or 7, MTP-1 at 8, and AR decode above 8.
Exact mode keeps MTP-3 through 8 active requests and uses AR decode above 8.
Use `--lookup 7` for suffix proposals on copy and edit workloads.

Set `think_moe_top_k` (`1..32`) and optional `think_moe_alpha_norm` to override thinking-phase routing.
Prompts always prefill at native width 10 and share native prefixes; routed reply reuse tracks exact change boundaries.

A session supports 1 to 16 slots (`kMaxSlots = 16`).
All slots share one unified paged KV pool (`UnifiedKvSlab`), while each slot owns its GDP state, rollback bank, anchor, and page table.
The target packs up to 32 decode rows and groups expert routes on the GPU without host synchronization.

## PEFT LoRA adapters

Pass `--lora DIR` (`DIR` or `DIR/peft`) to load a BF16 PEFT LoRA or rsLoRA adapter on NemoChonk Nano (`nemochonk_lora.h`).
Set `--lora-scale` in `(0, 64]` (default `1`) to scale adapter strength.
NemoChonk Flash refuses `--lora` and `--lora-scale`.

| Sublayer kind | Supported target names (10 unique) |
| --- | --- |
| DSA (`*`) | `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj` |
| GDP (`M`) | `self_attn.o_proj` |
| MoE (`E`) | `ffn.shared_w1`, `ffn.shared_w2`, `ffn.routed_expert_down_proj`, `ffn.routed_expert_up_proj` |
| Dense FFN (`-`) | `ffn.w1`, `ffn.w2` |

LoRA deltas add before wide-residual ablation, so `--lora` composes with `--ablate`.
Active adapters hash their SHA-256 and scale into `StateTenant` and spill keys to isolate caches.
All-zero adapters keep stock cache identity.

## Checks

Build `nemochonk_gpu_tests` for device unit checks.
Run `nemochonk_rollback_gpu CHECKPOINT --batch` to verify multi-slot token and logit parity, and run `bin/nemochonk_kld_gpu CHECKPOINT` for full-logit KLD checks.
