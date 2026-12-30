# engine/gfx1151: charter

Rank 0 (lowest) of the engine layers.
Parent: [engine/README.md](../README.md).

## Interface

- Wave32 sums and HIP checks (`common.h`), FP16 clamps (`fp16_clamp.h`), and stride padding (`stride_pad.h`).
- Shared execution limits and the EXL3 Hadamard norm (`limits.h`, no includes).
- Wave32 Hadamard transforms (`wht128_dpp.h`). All lanes must participate.
- Raw buffer descriptors, load hints, and non-temporal pointer loads (`cache_hints.h`).
- Two independent dot products with a fixed accumulation order (`dual_dot.h`).
- Cyclic tile traversal (`channel_stagger.h`). The caller selects the starting offset and any wave broadcast.
- WMMA primitives with high/low expansion (`prefill_wmma.h`).
- Shared gfx1151 format primitives: wave-specialized EXL3 K=4 producer-consumer ring GEMM (`exl3_k4_ring_gemm.cuh`), and 0-ULP BF16 exponent-Huffman codec and GEMV (`huffman_bf16_codec.h`, `huffman_bf16_gemv.cuh`).
- Synchronization and coherent rings: compute-only barriers (`persistent_sync.h`), LDS stream handoff (`lds_stream_ring.h`), and UMA zero-copy CPU/GPU ring (`uma_ring.h`).
- SSD staging: aligned memory locks (`uma_arena.h`), HIP registration (`registered_arena.h`), and fixed reads (`fixed_read.h`).
- Host memory and queues: pinned buffers and allocator, page-migration warm-up, sleep waits, and SVM policy (`pinned_*.h`, `warmup.h`, `migration_wait.h`, `sleep_wait.h`, `runtime_memory_policy.h`). The engine never calls `hipSetDeviceFlags`, because changing scheduling mode at runtime drops CLR completion handlers.

## Invariants

- No model-family knowledge and no includes of model headers (`tests/test_layering.py` enforces this rule). Shared helpers and reusable gfx1151 format primitives (`exl3_k4_ring_gemm.cuh`, `huffman_bf16_gemv.cuh`) stay family-neutral.
- Every helper keeps its arithmetic order for bitwise reproducibility. Keep the wave offset separate from the group phase. Keep individual `Dot2` calls in GLM; grouping them changed the ROCm 10.2 instruction schedule.
- `gfx1151` (gfx11) provides `s_barrier` only. Split barriers are gfx12 only.

## Allowed includes

- System and HIP headers, and non-model leaves in `tools/layout.py` (never a model-family header or leaf).
- Nothing else in `engine/`. `tests/test_layering.py` checks this rule.

## Switches

Switch names omit the prefix; [engine/switches.h](../switches.h) is the registry.

- Exact-speed: `UMA_OVERLAP`.

## Lever ledger (closed)

| Lever | Result | Evidence |
|---|---|---|
| Larger GPU pages for expert gather | Closed: 2 GB and 16 GB pools give the same rate | gfx1151 measurement |
| Persistent MALL residency for weights | Closed: 4.62 GB per token streams once; 32 MB helps only as staging | gfx1151 MALL limit |
| int8 or int4 WMMA for prefill | Closed: iu8 matches f16 rate; iu4 is lossy for mul1 weights | [docs/CALIBRATION.md](../../docs/CALIBRATION.md) |
