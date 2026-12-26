# Hy4.1 Flash

This rank 3 module contains the GPU model and the CPU reference. See the [design and tensor tables](../../../docs/HY4_FLASH_DESIGN.md).

- `schema.h` checks the architecture, schedules, moduli and draft options. `weights.h` specifies the EXL3 and BF16 tensor layouts.
- `engram.h` reads only selected K4 or BF16 rows. The shared Engram code reproduces the NumPy multipliers.
- `ihc.h` implements the four streams, Engram update and sandwich norms.
- `compressed_indexer.h` selects complete groups and the local causal tail. It also expands latent KV rows for the CPU oracle.
- `latent_moe.h` runs dense or EXL3 projections. The shared expert uses the full width.
- `forward_ref.h` advances one token at a time. `dfly2.h` reads the accepted prefix and verifies proposals with the target.
- `tests/hy4flash/gpu_kernels.h` contains the independent HIP operators for the synthetic tests.

## GPU plugin

The CMake target `crucible_plugin_hy4flash` builds `lib/libcrucible_hy4flash.so`.
The Rust server loads this library through `crucible_plugin_v1`.
The host inspector uses the same interface for metadata checks.

- `gpu_weights.h` validates each projection before upload. `engram_ssd.h` reads table rows from disk with 16 workers.
- `gpu_model.h` runs the target, the vision encoder and the DFly2-LC draft. The target verifies each proposed token.
- `kv_pool_layout.h` defines the page layout for 12 sparse layers. Each slot also has 30 sliding windows.

## Checks

Run `hy4flash_inspect PACK` to check the checkpoint directory. Use `--engram-dir DIR` and `--mtp FILE` for the official sidecars.

Build `test_hy4flash_e2e_gpu` to test the linked library. Run the following commands from the repository root.
Set `BUILD` to the CMake build directory. Use a private directory on a filesystem that supports sparse files for `SCRATCH`.
The synthetic checkpoint uses the full model dimensions. It requires the same GPU memory class as the real checkpoint.
Run both tests with the default settings. Then run both tests with the `EXACT` switch set to `1`.

```sh
plugin="$BUILD/lib/libcrucible_hy4flash.so"
test_bin="$BUILD/bin/test_hy4flash_e2e_gpu"
"$test_bin" "$plugin" tests/hy4flash/config.json "$SCRATCH"
"$test_bin" "$plugin" --pack "$PACK" "$SCRATCH"
```

The real test uses the Honkware pack with its K4 table and EXL3 draft.
It compares greedy tokens and the two highest log probabilities across solo, batched and speculative decode.
