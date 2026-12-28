# engine/exl3: charter

Rank 1 (format). A format swap replaces this module.
Parent: [engine/README.md](../README.md).

## Interface

- EXL3 linear op (`Lin`): input transform, multi-matrix matvec, and output transform (`exl3.h`, `transform.h`, `lin_fused.h`) on the weight view of `lin_view.h`. The format seam sits at the linear op.
- Plans and work lists: `plans.h`, `balanced_items.h`, `decode_split.h`, `row_policy.h`, `front_order.h`, `front6.h`, `lookahead.h`.
- Dense decode schedules: `exl3_ring.h`, `ring_rows.h`, `dense_rows.h`, `embed_trellis.h`, `hc8_layout.h`, `loop_rotate.h`.
- Head screening: `head_screen.h`, `head_screen_api.h`, `head_screen_policy.h`, `head_screen_confidence.h` (2-bit `lm_head` screen with exact block-128 rescore).
- Batched prefill plans: `prefill_linear.h`, `prefill_items.h`, `prefill_half.h`.
- Load support: `load_tasks.h`, `decode_support.h`, `host_exl3.h`, and the checkpoint container reader `safetensors.h`.
- Device-only kernels live in [kernels/README.md](kernels/README.md).

## Invariants

- Codebook decode is exact and stays inside the GEMV and GEMM inner loops to avoid materializing uncompressed weights.
- Input scaling precedes the 128-element Hadamard transform. Output scaling follows the output transform (see [docs/EXL3_FORMAT.md](../../docs/EXL3_FORMAT.md)).
- Each output element keeps one fixed contraction order for every row count.

## Allowed includes

- `engine/gfx1151/`, `engine/exl3/kernels/`, and the leaves.
- Not `layers/`, `model/`, `runtime/`, `serve/`, or `cli/`. One leaf include stays in the `tests/test_layering.py` baseline: `exl3.h` reads residual epilogue widths from `engine/model/flashnext/geometry.h`.

## Switches

Switch names omit the prefix; [engine/switches.h](../switches.h) is the registry.

- Numerics: `HEAD_SCREEN`.
- Exact-speed: `DECODE_RING`, `PF_TILES`.
- Build macro: `MOE_WINDOW_PROBE`.

## Lever ledger (closed)

| Lever | Result | Evidence |
|---|---|---|
| Lookahead phase caps (`LOOKAHEAD_PHASE`) | Closed: bitwise, gain under 0.5 ms per forward | gfx1151 measurement |
| Lookup-table mul1 decode | Closed: 128 KiB table exceeds 64 KiB LDS | gfx1151 LDS limit |
| Fold the mul1 scale into WMMA | Closed: inexact per-weight fp16 rounding | [docs/EXL3_FORMAT.md](../../docs/EXL3_FORMAT.md) |
| `v_sad_hi_u8` pair decode in the MoE body | Closed: no gain in the full prefill MoE body | gfx1151 measurement |
| Second expert copy in a cheaper format | Closed: exceeds available UMA headroom (about 41 GB spare) | 128 GB UMA budget |
