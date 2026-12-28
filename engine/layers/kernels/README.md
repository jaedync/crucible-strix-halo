# engine/layers/kernels: charter

Device-only layer kernels (rank 2).
Parent: [engine/layers/README.md](../README.md) (holds the lever ledger).

## Interface

- Chunk-64 GDN prefill (`prefill_gdn.h`) and ordered coefficient loads (`persistent_gdn_load.h`). Bench-only `prefill_gdn_packed.h` lives in `bench/kernels/` (see [bench/README.md](../../../bench/README.md)).
- QSA prefill: `prefill_qsa.h`, `prefill_qsa_score*.h`, `prefill_qsa_select.h`, `prefill_qsa_union.h`, `qsa_union_lds.h`, `qsa_union_merge.h`.
- Multi-row HC (`hc_multirow.h`), expert-major MoE dispatch (`prefill_moe.h`), and the vision tower (`vision.h`).

## Invariants

- Kernel headers hold device code and launch shapes only.
- Decode and speculative replay keep their own paths; prefill kernels do not alter them.

## Allowed includes

- Kernel headers of the same or lower rank (`engine/exl3/kernels/`), `engine/gfx1151/`, and the leaves. Never host engine code.
- Five host-header includes remain in `BASELINE` in `tests/test_layering.py` (`ops.h` three times, `numerics.h`, and `qsa_long.h`). Removing an include requires deleting its baseline entry.

## Switches

- Host code reads switches under module `layers` (see [engine/layers/README.md](../README.md)).
- A kernel header may include the leaf [engine/switches.h](../../switches.h).
