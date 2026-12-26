# engine/runtime: charter

Rank 4 (runtime). The shared device interface in `deepconf_device.h` has rank 1 (runtime/device).
It depends only on HIP and the C++ standard library.
The target head writes one 16-byte row per prediction. Record only accepted rows in `ConfidenceTracker`.
Use the raw logit from the sampling packet for a sampled token.
For greedy batches, use `gen CKPT --streams 1 --ids 1,2,3 --deepconf 1` to print a summary per stream.

## Interface

- Class `Engine` fragments (included inside or after the class in
  `engine.hip`): `batch_forward.h`, `batch_spec_forward.h`,
  `draft_overlap.h`, `prefill_engine.inc`, `conversation_snapshot.h`,
  `slot_checkpoint_io.h`.
- The one trunk layer loop: `layer_loop.h` (`RunTrunk`). The four
  forward passes call it; `tests/test_layer_loops.py` allows no other.
- The standard-library headers `dflash_tree.h`, `dflash_accept.h`, and `pass_wait.h` also serve model code.
  Row zero holds the anchor. Parents precede their children. The layout maps each logical position to a physical row.
  Use the same map for attention, short convolutions and the commit path.
  Use `Walk` with the target draw for greedy or keyed sampling. Key by depth, not by row.
  Use `RejectSample` only with an independent primary draw from the supplied sparse distribution.
  On rejection, match the residual draw against all children. The next anchor stays outside the committed prefix.
- Sequence state and request rules: `sequence_state.h`, `retained_prefix.h`,
  `bounds.h`, `prompt.h`, `decode_policy.h`.
- Small helpers: `dump_io.h` (checked residual dump output), `device_zero.h`
  (zero-span check for `gen --jobs` state).
- Decode, verification and sampling: `generation.h`, `spec_steps.h`,
  `sampling.h`, `sampling_penalty.h`, `sampling_generation.h`, `sampling_topk_gpu.h`.
- Drafts: `draft_*.h` (`draft_accept.h`: the acceptance prior), `mtp_bulk.h`.
- Generation options: `gen_options.h` (`GenOptions`, `CliGenOptions`
  and the draft selection rules). The CLI parses them. Serve reads them.
- Prefill scheduling: `prefill_interleave.h`, `prefill_plan_budget.h`,
  `prefill_prune.h`, `prefill_front_check.h`, `stage_arena.h`, `prefill_rows.h`
  (the row limits and `kPrefillAuto`).
- Batch contracts: `batch_admission.h`, `batch_contract.h`,
  `batch_inputs.h`, `batch_spec_contract.h`, `packed_rows_option.h`,
  `pass_rows.h`.
- State caches: `conversation_*.h`, `slot_checkpoints.h`,
  `snapshot_bytes.h`, `state_disk.h`, `state_root.h` (where the state folder
  can be), `state_siblings.h` (the lock, the byte count and the removal of
  the identity folders for both disk stores), `kv_write_ledger.h` (the daily
  SSD write count of all paged engines on one state folder), `kv_page_pool.h`, `kv_spill_budget.h` (unified 64-token paged KV
  pool, prefix page tree, FIFO admission, and bounded SSD spill budget).
- `sha256.h`: a leaf. Any module may include it. It includes only the
  standard library.

## Invariants

- A request's output depends only on the request: batching, load and
  speculation do not change it.
  Session replay is the exception (docs/SESSION_REPLAY.md).
- Verification, never a proposal, commits tokens. Only verified tokens enter
  the suffix index. A copy can repeat a short period within one proposal.
- A sampled proposal must match the target draw at its absolute position.
  For top-k from 1 to 64 without penalties, the GPU can discard logits below
  the k-th largest shard maximum. It retains every tie at that threshold.
  The CPU applies the original token order, filters and keyed draw. Overflow
  or an invalid row selects the full logits path.
- A single session verifies up to `SPEC_SPAN` rows (default 16) in one pass.
  Only prompt copies use rows past eight. The copy depth starts at 7. It rises
  after each fully accepted copy and falls back to 7 at the first miss.
  A wide copy that keeps no more than seven tokens delays the next wide copy
  (`CopySpan` in `spec_span.h`). The engine saves up to eight pending
  pairs before it warms the MTP cache with the older pairs. CLI conversation
  runs keep the eight-row limit.

## Allowed includes

- Every lower module (`gfx1151`, `exl3`, `layers`, `model/flashnext`) and the
  leaves. Not `serve/` or `cli/`.

## Switches

The registry (`engine/switches.h`) is the truth for the names and the module of each switch.
Names have the prefix `CRUCIBLE_`, left out here.

- Numerics: `EXACT`.
- Exact-speed: `FUSE`, `LOOKAHEAD`, `LOOKAHEAD_MIB`, `PF_PRUNE`, `STATE_CACHE`, `STATIC_CACHE`, `TUNE_ROWS`, `WARMUP`.
- Layout: `COMPACT_STATE`, `PF_LAUNCH_ROWS`, `PF_PAD_H`, `PF_STAGE_SHARE`.
- Diagnostic: `INTERLEAVE_CHECK`, `ROUTE_DUMP`.

## Lever ledger (closed)

| Lever | Result | Evidence |
|---|---|---|
| Prompt lookup default | Landed: output identity and ABBA PASS | development notes (not public) |
| Tree verification (top-2 siblings) | Killed: runner-up right in 36% of rejections | development notes (not public) |
| 8K prefill chunks | About 1 percent; VGPR cap keeps 96-row units | development notes (not public) |
| Pipelining sub-chunks across layers | Per-row MoE cost +29 percent | development notes (not public) |
| A prefill megakernel | Launch cost is 7 ms of 2,979 ms per 4K | development notes (not public) |
| Draft or prefill work on the CPU | Same DRAM and one shared power limit | development notes (not public) |
| An exact greedy LM-head shortcut | No usable bound on the skipped logits | development notes (not public) |
