# engine/model/qwen4: charter

This charter documents the Qwen 4 engine for `Qwen4-35B-A3B` (`qwen4_moe`, EXL3 and FP8 checkpoints) and `Qwen4-27B` dense (`qwen4` and `qwen4_text`).
Parent: [engine/README.md](../../README.md).
User guides: [docs/models/qwen4.md](../../../docs/models/qwen4.md) and [docs/QWEN4.md](../../../docs/QWEN4.md).

## Architecture and code map

Qwen 4 builds from the shared translation unit `engine/engine.hip` with `-DQWEN4_MODEL_TARGET=ON`.
It shares rank 3 base geometry, state layouts, and load plans with [engine/model/flashnext/README.md](../flashnext/README.md).
Qwen 4 adds rank 2 kernels, rank 3 dense validation, and rank 4 runtime components:

| File | Rank | Role |
| --- | ---: | --- |
| `engine/layers/qwen4_math.h` | 2 | Host-and-device math for OCP FP8 E4M3FN 128x128 block-scaled MoE, FP8/BF16 PLE tables, and BF16 dense linears |
| `engine/layers/qwen4_kernels.h` | 2 | Native `gfx1151` BF16 dense GEMV/WMMA prefill, FP8 routed MoE, BF16 shared expert, and PLE gather kernels |
| `engine/layers/qwen4_moe_dyn.h` | 2 | Dynamic-top-k FP8 and BF16-Huffman MoE decode routing and shared-down combine launchers |
| `engine/layers/qwen4_dense_ops.h` | 2 | Pure C++20/device helpers for Qwen4-27B QSA indexer scoring, GDN output gates, and SwiGLU FFN |
| `engine/layers/qwen4_dense_kernels.h` | 2 | `gfx1151` dense kernels for Qwen4-27B EXL3, BF16, and FP8 projections |
| `engine/model/flashnext/qwen4_dense.h` | 3 | Qwen4-27B dense config parser, fail-closed checkpoint validator, and per-tensor EXL3/BF16/FP8 dispatch plan |
| `engine/runtime/qwen4_kv_pool.h` | 4 | Unified dynamic paged KV pool controller (`qwen4_moe`, `qwen4_exp`, `qwen4_dense`), GDN+PLE checkpoints, and SSD spill |
| `engine/runtime/qwen4_dflash2.h` | 4 | DFlash2 parallel block-diffusion drafter (5 causal GQA layers, 2048-token window, 8-token default block up to 16-token solo burst) |
| `engine/runtime/qwen4_dflash2_quant.h` | 4 | On-GPU quantized DFlash2 weights (hybrid `Q4_64` body, `Q8_64` context/KV), LDS-tiled decode GEMV, BF16 WMMA commit, and split-K attention |
| `engine/runtime/qwen4_dflash2_window.h` | 4 | Sliding-window constants and span helpers for DFlash2 drafting |
| `engine/runtime/qwen4_draft_quant.h` | 4 | Low-bit coarse draft head over BF16 `lm_head` with exact top-8 block rescoring |
| `engine/engine.hip` | 7 | Compiles class `Engine` under `QWEN4_MODEL_TARGET`, wiring BF16/FP8 paths, MTP, DFlash2, ablation, and paged KV |

## Build targets

Build the dynamic plugin for `crucible serve`:

```sh
make build/lib/libcrucible_qwen4.so
```

This rule configures CMake with `-DQWEN4_MODEL_TARGET=ON` and builds target `crucible_plugin`.
Run `make qwen4-engine` to build the standalone CLI binary `build/engine/crucible-qwen4`.

## Invariants and switches

- Every Qwen 4 header follows the rank rules in `tools/layout.py` and `tests/test_layering.py`.
- All engine switches live in [engine/switches.h](../../switches.h). Switch names omit the `CRUCIBLE_` prefix in engine charters.
- Relevant `runtime` and `layers` switches: `EXACT`, `ROPE_MODE`, `GDN_STATE_BF16`, `QSA_KV_QUANT`, `QSA_POOL_BF16`, `MOE_TOP_K`, `MOE_ALPHA_NORM`, and `PERSISTENT_DECODE`.
- Relevant `model` and `serve` switches: `ABLATE`, `ABLATE_MODE`, `PLE_HOST`, `PLE_BF16`, `ROUTER_BIAS`, and `EXPERIMENTAL_PRO_HIGH_CONF`.
- `EXACT=1` disables non-bitwise paths and forces FP32 GDN state, FP16 QSA KV, FP32 QSA indexer pool, and unscreened head logits.
- See [docs/QWEN4.md](../../../docs/QWEN4.md#batch-exactness) for batch exactness rules and [tests/formal/qsa-kv-slab/README.md](../../../tests/formal/qsa-kv-slab/README.md) for formal verification of the QSA paged KV pool.
