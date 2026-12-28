# engine/exl3/kernels: charter

Device-only EXL3 kernels (rank 1).
Parent: [engine/exl3/README.md](../README.md) (holds the lever ledger).

## Interface

- Trellis extraction, codebook decode, lane windows, sub-2-bit decode, and ordered GEMV (`exl3_gemv.h`, `codebook.h`, `lane_window.h`, `sub2_mul1.h`).
- WMMA prefill GEMM bodies: `exl3_gemm.h`, `exl3_gemm_pair.h`, `exl3_moe_window.h`.
- Bench-only variants live in `bench/kernels/` (see [bench/README.md](../../../bench/README.md)).

## Invariants

- Kernel headers hold device code and launch shapes only. Host plans stay in `engine/exl3/`.
- Every kernel keeps the contraction order of `exl3_gemv.h` for its rows.

## Allowed includes

- Other kernel headers of the same or lower rank, `engine/gfx1151/`, and the leaves. Never host engine code.
- All headers in this module satisfy this rule under `tests/test_layering.py`.

## Switches

- Host code reads switches in [engine/exl3/README.md](../README.md) and selects kernels.
- A kernel header may include the leaf [engine/switches.h](../../switches.h).
