# engine/runtime: charter

Rank 4 (runtime). Parent: [engine/README.md](../README.md).
The shared device ABI in `deepconf_device.h` has rank 1 (`runtime/device`) and depends only on HIP and the C++ standard library.
The target head writes one 16-byte row per prediction. Record only accepted rows in `ConfidenceTracker`, and pass the raw logit from the sampling packet for sampled tokens.
For Qwen4 greedy batches, run `build/engine/crucible-qwen4 gen CKPT --streams 1 --ids 1,2,3 --deepconf 1` to print a summary per stream (the generic `crucible` build rejects `--deepconf 1`).

## Interface

- Class `Engine` fragments (`engine.hip`): `batch_forward.h`, `batch_spec_forward.h`, `draft_overlap.h`, `prefill_engine.inc`, `paged_slot_state.inc`, `conversation_snapshot.h`, `slot_checkpoint_io.h`.
- Single trunk layer loop: `layer_loop.h` (`RunTrunk`). All four forward passes call it; `tests/test_layer_loops.py` permits no other trunk loop.
- Standard-library leaf helpers shared with model code: `dflash_tree.h`, `dflash_accept.h`, `pass_wait.h`, `sha256.h`, `fatal.h`, `meminfo.h`.
  In DFlash2 trees, row zero holds the anchor and parents precede children. Use the same logical-to-physical map for attention, short convolutions, and commits.
  Use `Walk` with depth-keyed target draws, use `RejectSample` only with an independent primary draw from the sparse distribution, match residual draws against all children on rejection, and keep the next anchor outside the committed prefix.
- Sequence state, addons, RoPE, and request rules: `sequence_state.h`, `retained_prefix.h`, `bounds.h`, `prompt.h`, `decode_policy.h`, `tenant.h`, `addon_pipeline.{h,cc}`, `ablate_request.h`, `loop_request.h`, `rope_mode.h`, `rope_policy.h`, `phase_routing.h`, `pixel_staging.h`, `dump_io.h`, `device_zero.h`.
- Decode, verification, sampling, and structured output: `generation.h`, `spec_steps.h`, `sampling*.h`, `constraint*.{h,cc}`.
- Drafts and options: `draft_*.h`, `mtp_bulk.h`, `qwen4_dflash2*.h`, `tap_segment_writer.h`, `gen_options.h` (`GenOptions`, `CliGenOptions`, draft rules).
- Prefill and batch contracts: `prefill_*.h`, `stage_arena.h`, `batch_*.h`, `packed_rows_option.h`, `pass_rows.h`, `spec_span.h`.
- State caches and paged KV pool: `conversation_*.h`, `slot_checkpoints.h`, `snapshot_bytes.h`, `state_*.h`, `kv_*.h`, `qwen4_kv_pool.h`, `paged_kv_coordinator.h`.

## Invariants

- A request's output depends only on the request: batching, load, and speculation do not change it. Session replay is the exception (docs/SESSION_REPLAY.md). See [SESSION_REPLAY.md](../../docs/SESSION_REPLAY.md).
- Verification, never a proposal, commits tokens. Only verified tokens enter the suffix index. A copy can repeat a short period within one proposal.
- A sampled proposal must match the target draw at its absolute position. For top-k from 1 to 64 without penalties, the GPU filters logits below the k-th largest shard maximum while keeping every tie. The CPU applies token order, filters, and the keyed draw; overflow or invalid rows fall back to full logits.
- A single session verifies up to `SPEC_SPAN` rows (default 16) in one pass. By default, only prompt copies use rows past eight. When `SPEC_SPAN` explicitly sets 9 to 16, solo neural MTP and DFlash2 draft blocks also grow to that span (`NeuralSpanRows` in `spec_span.h`, `DraftCosts` through `R=16`). Copy depth starts at 7, rises after each full acceptance, and resets to 7 at the first miss (`CopySpan`). Wide copies that keep 7 or fewer tokens delay the next wide copy. The engine buffers up to 8 pending pairs before warming the MTP cache. CLI conversation runs keep the 8-row limit.

## Allowed includes

- Every lower-rank module (ranks 0 to 3 in `tools/layout.py`: `gfx1151`, `exl3`, `runtime/device`, `layers`, and the rank-3 `model/` modules) and the leaves. Never `serve/` or `cli/`.

## Switches

Switch names omit the prefix; [engine/switches.h](../switches.h) is the registry.

- Numerics: `ABLATE_FP16`, `EXACT`.
- Exact-speed: `DRAFT_CHAIN`, `DRAFT_HEAD`, `FUSE`, `LOOKAHEAD`, `LOOKAHEAD_MIB`, `PAGED_CUT`, `PF_LAUNCH_ROWS`, `PF_PRUNE`, `STATE_CACHE`, `STATIC_CACHE`, `TUNE_ROWS`, `WARMUP`.
- Layout: `COMPACT_STATE`, `PF_PAD_H`.
- Diagnostic: `INTERLEAVE_CHECK`, `ROUTE_DUMP`.
- Build macro: `DEBUG_NONFINITE`.
- Profile: `ROPE_MODE`.

## Lever ledger (closed)

| Lever | Result | Evidence |
|---|---|---|
| Prompt lookup default | Landed: output identity and ABBA PASS | gfx1151 gate run |
| Tree verification (top-2 siblings) | Closed: runner-up right in 36% of rejections | gfx1151 measurement |
| 8K prefill chunks | Closed: about 1%; VGPR cap keeps 96-row units | gfx1151 VGPR limit |
| Pipelining sub-chunks across layers | Closed: per-row MoE cost +29% | gfx1151 measurement |
| Prefill megakernel | Closed: launch cost is 7 ms of 2,979 ms per 4K | gfx1151 profile |
| Draft or prefill work on CPU | Closed: shared DRAM and shared power limit | Strix Halo UMA architecture |
| Exact greedy LM-head shortcut | Closed: no usable bound on skipped logits | Analytical bound |
