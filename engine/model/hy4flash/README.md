# engine/model/hy4flash: charter

Rank 3 GPU model and CPU reference for Hy4.1-flash (`hy_v4_flash`).
Parent: [engine/README.md](../../README.md).
See [Run Hy4.1-flash](../../../docs/models/hy4flash.md) and [HY4_FLASH_DESIGN.md](../../../docs/HY4_FLASH_DESIGN.md).

## Files

| File | Role |
| --- | --- |
| `geometry.h` | Leaf header (stdlib only): compile-time Hy4.1-flash dimensions, schedules, and token IDs |
| `schema.h` | `config.json` validation for architecture, layer schedules, Engram moduli, and draft options |
| `weights.h` | Canonical EXL3 and BF16 tensor specifications for backbone, Engram, vision, and DFly2-LC |
| `engram.h` | Synchronous CPU reader for selected K4 or BF16 Engram rows and NumPy hash multipliers |
| `ihc.h` | CPU four-stream identity hyper-connections, Engram residual update, and sandwich norms |
| `compressed_indexer.h` | CPU group indexer and latent KV expansion for sparse and sliding layers |
| `latent_moe.h` | CPU dense MLP, full-width shared expert, and LatentMoE routing and EXL3 projections |
| `forward_ref.h` | Single-token CPU reference forward oracle |
| `dfly2.h` | CPU DFly2-LC five-block draft forward and target verification reference |
| `device_layout.h` | Non-owning device descriptors (`Hy4KvTier`, `Hy4DeviceLinear`, and layer handles) |
| `kv_pool_layout.h` | Paged KV segment tables and page layout for 12 sparse layers and 30 sliding rings |
| `prefill_policy.h` | Pass-size dispatch policy, Engram worker count, and exact-mode row order rules |
| `arena_plan.h` | Pure-host UMA byte planner for weights, KV segments, slots, and workspaces |
| `hy4flash_tu_api.h` | Host-only launch declarations (`Hy4Pass`, `Hy4DflyPass`, `Hy4DflyBatchPass`) across the three HIP TUs |
| `mrope.h` | Interleaved M-RoPE plane mapping (`[12,10,10]`) and bank-padded workspace pointers |
| `engram_ssd.h` | 16-worker NVMe Engram prefetch pool and striped row cache (`<= 254 MiB`) |
| `gpu_weights.h` | Checkpoint validator and HIP weight uploader for text, vision, and draft arenas |
| `gpu_state.h` | Per-slot device KV bindings, rollback buffers, workspace arenas, and head-screen state |
| `decode_graph.h` | Single-slot HIP Graph capture and replay keyed by allocation generations and bound addresses |
| `gpu_slice1_kernels.h` | Wave32 target operators, scratch pitch helpers, and EXL3 linear and MoE kernels |
| `gpu_dense_prefill.h` | Four-tile WMMA prefill kernel for the dense FP16 and BF16 projections |
| `gpu_wide_kernels.h` | Staged K4 expert kernel for route tiles of 64 rows or fewer |
| `indexer.h` | Device compressed lightning indexer and compact ascending token selection |
| `mla_absorbed.h` | Absorbed MLA decode and verification kernels sharing KV loads across 16 heads |
| `mla_flash.h` | Expanded MLA and sliding-window prefill kernels over 8-head slabs |
| `gpu_model.h` | GPU target, vision encoder, and DFly2-LC speculative verify orchestrator |
| `hy4flash_kernels_tu.hip` | Standalone non-RDC HIP translation unit for target kernels |
| `hy4flash_dfly2_kernels_tu.hip` | Standalone HIP translation unit for DFly2-LC drafter kernels |
| `hy4flash_vision_kernels_tu.hip` | Standalone HIP translation unit for the 27-layer ViT and perceive adapter |

## GPU plugin

The CMake target `crucible_plugin_hy4flash` builds `lib/libcrucible_hy4flash.so`.
The Rust server loads this library through `crucible_plugin_v1`.
The host inspector uses the same interface for metadata checks.
`tests/hy4flash/gpu_kernels.h` provides independent HIP operators for synthetic parity tests.

## Checks

Run `hy4flash_inspect PACK` to validate a checkpoint directory.
Pass `--engram-dir DIR` and `--mtp FILE` for the official BF16 sidecars.

Build `test_hy4flash_e2e_gpu` to test the linked library from the repository root.
Set `BUILD` to the CMake build directory and `SCRATCH` to a private directory on a sparse-file filesystem.
The synthetic checkpoint uses full model dimensions and requires the same GPU memory class as a real pack.
Run both tests with default settings, then run both with `EXACT=1`.

```sh
plugin="$BUILD/lib/libcrucible_hy4flash.so"
test_bin="$BUILD/bin/test_hy4flash_e2e_gpu"
"$test_bin" "$plugin" tests/hy4flash/config.json "$SCRATCH"
"$test_bin" "$plugin" --pack "$PACK" "$SCRATCH"
```

The real test uses the Honkware pack with its K4 table and EXL3 draft.
It compares greedy tokens and the two highest log probabilities across solo, batched, and speculative decode.

## Invariants

- Pure-host headers (`geometry.h`, `schema.h`, `weights.h`, `engram.h`, `ihc.h`, `compressed_indexer.h`, `latent_moe.h`, `forward_ref.h`, `dfly2.h`, `device_layout.h`, `kv_pool_layout.h`, `arena_plan.h`, `hy4flash_tu_api.h`) have zero HIP dependency.
- `geometry.h` is a leaf and includes only C++ standard library headers.
- Includes stay within `model/hy4flash/`, lower ranks (`gfx1151/`, `exl3/`, `layers/`), and runtime leaves (`runtime/dflash_accept.h`, `runtime/fatal.h`, `runtime/pass_wait.h`, `runtime/sha256.h`). `engram_ssd.h` also includes `../deepseekv41/pinned_host_buf.h` under `__HIPCC__`.
