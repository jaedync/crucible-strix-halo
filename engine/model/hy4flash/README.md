# Hy4.1 Flash

This rank 3 module contains the Phase 1 vertical slice. See the [design and tensor tables](../../../docs/HY4_FLASH_DESIGN.md).

- `schema.h` checks the architecture, schedules, moduli and draft options. `weights.h` specifies the EXL3 and BF16 tensor layouts.
- `engram.h` reads only selected K4 or BF16 rows. The shared Engram code reproduces the NumPy multipliers.
- `ihc.h` implements the four streams, Engram update and sandwich norms.
- `compressed_indexer.h` selects complete groups and the local causal tail. It also expands latent KV rows for the CPU oracle.
- `latent_moe.h` runs dense or EXL3 projections. The shared expert uses the full width.
- `forward_ref.h` advances one token at a time. `dfly2.h` reads the accepted prefix and verifies proposals with the target.
- `tests/hy4flash/gpu_kernels.h` contains the independent HIP operators for the synthetic tests.

The CMake targets are `hy4flash_inspect`, `hy4flash_schema_test`, `hy4flash_weights_test`, `hy4flash_forward_test` and `hy4flash_parity`.
The inspector operates on a checkpoint directory. The tests use synthetic payloads. Server registration belongs to Phase 2.
