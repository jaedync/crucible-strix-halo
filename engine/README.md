# engine: charter

Host and device C++20/HIP code of the Crucible engine across all eight model families.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Interface

- `engine.hip` is the shared translation unit for `flashnext` and `qwen4`: class `Engine`, its `runtime/` fragments, and `cli/gen_cli.h` included last.
- Standalone family plugins (`deepseekv41`, `glm5next`, `hy4flash`, `inkling2`, `muse_glimmer`, and `nemochonk`) compile their own translation units under `engine/model/<family>/` and `engine/ffi/`.
- `make` builds `build/engine/crucible`, and `make build/lib/libcrucible_<family>.so` builds a per-family plugin (see [docs/BUILD.md](../docs/BUILD.md)).

## Modules and charters

`tools/layout_map.tsv` assigns every engine source file to one module, and `tools/layout.py` defines the ranks from low to high:

| Rank | Module | Guide | Role |
| ---: | --- | --- | --- |
| 0 | `gfx1151/` | [gfx1151/README.md](gfx1151/README.md) | Device helpers, WMMA, sync, and pinned memory |
| 1 | `exl3/` | [exl3/README.md](exl3/README.md) | EXL3 format, linear ops, and load plans |
| 1 | `exl3/kernels/` | [exl3/kernels/README.md](exl3/kernels/README.md) | EXL3 decode and prefill GPU kernels |
| 1 | `runtime/device` | [runtime/README.md](runtime/README.md) | Standalone HIP device ABI shared by format and model heads |
| 2 | `layers/` | [layers/README.md](layers/README.md) | GDN, QSA, HC, MoE routing, and PLE operators |
| 2 | `layers/kernels/` | [layers/kernels/README.md](layers/kernels/README.md) | Layer-level GPU kernels |
| 3 | `model/deepseekv41/` | [model/deepseekv41/README.md](model/deepseekv41/README.md) | DeepSeek V4.1 Flash model, vision, DSpark, and NVMe Engram |
| 3 | `model/flashnext/` | [model/flashnext/README.md](model/flashnext/README.md) | Qwen 3.8 Flash Next geometry, weights, vision, and state layout |
| 3 | `model/glm5next/` | [model/glm5next/README.md](model/glm5next/README.md) | GLM 5.3 Flash model, KDA, vision, and MTP |
| 3 | `model/hy4flash/` | [model/hy4flash/README.md](model/hy4flash/README.md) | Hy4.1-flash EXL3 model, streamed Engram, and DFly2-LC |
| 3 | `model/inkling2/` | [model/inkling2/README.md](model/inkling2/README.md) | Inkling 2 Mini model, loop attention, and DFlash2 |
| 3 | `model/kimi_k3/` | [model/kimi_k3/README.md](model/kimi_k3/README.md) | Kimi K3 and K3.1 host reference and byte planner (no plugin) |
| 3 | `model/muse_glimmer/` | [model/muse_glimmer/README.md](model/muse_glimmer/README.md) | Muse-Glimmer-1.5-30B model, vision, compact KV, and DFlash2 |
| 3 | `model/nemochonk/` | [model/nemochonk/README.md](model/nemochonk/README.md) | NemoChonk Nano (Mistral 5 Nano) model, vision, MTP, and DFlash2 |
| 3 | `model/nemochonk/kernels/` | [model/nemochonk/kernels/README.md](model/nemochonk/kernels/README.md) | NemoChonk DSA, GDP, and Huffman GPU kernels |
| 3 (guide) | `model/qwen4/` | [model/qwen4/README.md](model/qwen4/README.md) | Qwen 4 (35B-A3B and 27B dense) charter-only guide over shared `engine.hip` |
| 4 | `runtime/` | [runtime/README.md](runtime/README.md) | Class `Engine` parts, decode, drafts, paged KV pool, and caches |
| 5 | `serve/` | [serve/README.md](serve/README.md) | Serve protocols and batched sessions |
| 6 | `cli/` | [cli/README.md](cli/README.md) | `gen`, inspector, and bench CLI modes |
| 7 | `engine.hip` | [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md) | Shared translation unit for `flashnext` and `qwen4` |
| 7 | `ffi/` | [ffi/README.md](ffi/README.md) | Engine C ABI and `crucible_plugin_v1` per-family plugin wrappers |
| 8 | `bench/kernels/` | [bench/README.md](../bench/README.md) | Bench-only kernel headers (engine code never includes them) |

## Invariants

- Includes go down only. A kernel header includes only kernel headers, `gfx1151/`, and the leaves.
- The 13 leaf headers in `tools/layout.py` include only the standard library: `model/flashnext/geometry.h`, `model/inkling2/geometry.h`, `model/muse_glimmer/geometry.h`, `model/hy4flash/geometry.h`, `model/glm5next/geometry.h`, `model/deepseekv41/geometry.h`, `switches.h`, `runtime/sha256.h`, `runtime/fatal.h`, `runtime/meminfo.h`, `runtime/dflash_tree.h`, `runtime/dflash_accept.h`, and `runtime/pass_wait.h`.
- `tests/test_layering.py` enforces include direction, symbol layering, family independence, and file ownership in `tools/layout_map.tsv`; its baselines may only shrink.
- Bench-only kernel headers live in `bench/kernels/` (rank 8). Engine code never includes them.
- Selected numerics paths run by default. Set `EXACT=1` to select the bitwise reference path (see [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md#exactness-rules)).
- No new layer loop, no runtime model descriptor, and no dynamic shapes on hot paths.

## Switches

- Every `CRUCIBLE_*` switch declares name, kind, default, module, issue, decide_by, use, and note in [switches.h](switches.h). The engine has no raw `getenv` outside it.
- The registry defines six kinds: numerics, exact-speed, layout, diagnostic, build, and profile.
- The registry is the source of truth for switch names and modules. Each module charter lists its switches without the prefix.

## Lever ledger

- Durable results live under `docs/` and are linked from the corresponding module charter.
