# Batched speculative decoding MTP and DFlash2 state machine

Parent: [Formal verification models](../README.md).

Batched speculative decoding must keep MTP and DFlash2 draft state contiguous, bounded, and isolated across prompt warm-up, verification, extensions, forks, closes, and cache settlement.
A broken draft rule feeds out-of-order rows into the MTP KV cache or drops pending pairs.
It can also leak device buffers or commit tokens that differ from the target model.
This target spans six serve headers: `engine/serve/batch_spec_decoder.h`, `engine/serve/batch_spec_accept.h`, `engine/serve/batch_spec_propose.h`, `engine/serve/batch_spec_warmup.h`, `engine/serve/batch_mtp_history.h`, and `engine/serve/batch_mtp_slots.h`.
It also depends on the runtime warm-up, draft-bound, stop-token, constraint, and DFlash2 window helpers listed in [the check record](fv.json).

[The Quint specification](specDecoderMtp.qnt) models the code at commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5` (`AT_SYNC = true`).
It also models a fixed `Fork` variant (`fixed`, `AT_SYNC = false`).
Quint 0.33.1 expresses each synchronous hook call with line citations to commit `8dd7a77`.
TLC checks every reachable state within the model bounds and produces a shortest counterexample for each violation.

## Properties and mutants

With one TLC worker at commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5`, [fv.json](fv.json) passes all 31 checks.
Each of the 16 safety invariants fails under at least one model mutant or finding check, leaving zero surviving mutants.

| Property | Required behavior | Breaking check or mutant |
| --- | --- | --- |
| `mtpContiguous` | MTP feeds stay contiguous with zero gaps, zero duplicate rows, and `mpos` equal to the device MTP length. | `sync-fork-held` (Finding 1), `mutant-extend-no-clamp`, `mutant-chunk-skip-carry`, `mutant-overlap-skip-mpos`, `mutant-mtp-off-extend-keeps` |
| `acceptedBounds` | Verified steps keep `0 <= accepted <= depth <= cap`, emit `accepted + 1` tokens, and set `replay` equal to `accepted`. | `mutant-accept-exceeds-depth`, `mutant-replay-stale` |
| `exactTruncate` | `Accept` calls `Truncate(p.base + accepted + 1)` when `depth > 0` and skips `Truncate` when `depth == 0`. | `mutant-truncate-off-by-one`, `mutant-truncate-zero-depth` |
| `emittedParity` | Emitted tokens match the exact target draw at every step and never emit a grammar-forbidden token. | `mutant-emit-draft-on-miss` |
| `pendingConservation` | Pending pairs stay within `kMaxRows`, match trunk row order, and end at the last emitted token. | `mutant-flush-drop-newest`, `mutant-pending-wrong-row` |
| `overlapConsistency` | Overlapped MTP runs only on eligible non-grammar spans, advances `mpos` by `accepted`, and keeps row `first + accepted`. | `mutant-overlap-copy-row0`, `mutant-overlap-with-grammar`, `mutant-overlap-skip-mpos` |
| `mtpOffBypass` | After a step sets `mtp_off`, later steps make zero MTP calls, keep `mpos` and `ctoks` unchanged, and propose zero MTP drafts. | `mutant-mtp-off-accept-bypass`, `mutant-mtp-off-packed-bypass` |
| `warmupStartBounds` | Warm-up start stays in `[0, promptLen]`, clamps to `cached` on `Extend`, and keeps `mpos` inside `MTP_CAP`. | `mutant-fit-no-restart` |
| `tallyMonotonic` | `proposed`, `accepted`, `steps`, `restarts`, and `flushes` stay non-decreasing within each request, with `accepted <= proposed`. | `mutant-tally-skip-proposed` |
| `dflashCommitBounds` | DFlash2 keeps `mtp_off`, clears `have_carry`, commits solo steps directly, drains packed commits in `settle`, and enforces same-tenant `Extend`. | `mutant-dflash-solo-queues`, `mutant-dflash-settle-no-clear`, `mutant-dflash-extend-cross-tenant` |
| `forkIsolation` | `Fork` leaves donor slot state unchanged and copies the donor carry row to the sibling slot when available. | `mutant-fork-mutates-donor` |
| `closedSettleFidelity` | `Close` captures `mpos`, `ctoks`, and `Full()`, clears `carry` and `restored_carry`, and `Settle` consumes the snapshot once. | `mutant-settle-reuses-closed`, `mutant-close-skips-snapshot` |
| `cacheResumeCompat` | `Live`, `Paired`, `Open`, and `Restored` obey `BatchMtpHistory`, `MtpContinues`, and `MtpHeld` rules. | `mutant-continues-ignores-prefix` |
| `slotSeparation` | Single-slot operations never modify the peer slot (except `Lead` epoch invalidation) and active requests hold distinct IDs. | `mutant-close-cross-slot` |
| `resetRecovery` | Deferred reset (`mtp_needs_reset`) skips stale flushes, bounds pending pairs to one, and resets device MTP before drafting resumes. | `mutant-reset-skip-ensure` |
| `stopAndGrammarDraftBounds` | Draft proposals stay within `DraftRoom`, stop at the first stop token, cut grammar-forbidden tokens, and track lookup counts. | `mutant-trim-past-stop`, `mutant-grammar-no-cut` |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `at-sync` | 12,256 | 21 | All 15 header contract invariants hold |
| `sync-fork-held` | 123 | 3 | Violates `mtpContiguous` (Finding 1) |
| `fixed` | 12,221 | 21 | All 16 safety invariants hold with fixed `Fork` |

All 28 model mutants in [fv.json](fv.json) violate their target invariants with zero survivors.

## Proven finding at `8dd7a77`

TLC proves one MTP cache contract defect at commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5`.
The C++ conformance harness reproduces this defect live on the unmodified headers.
In live `BatchedServeLoop`, `BatchSession::ForksOn()` (`engine/serve/batch_session.h:288-290`) masks this defect today because it requires `!cache_.pd_claim && !cache_.pd_export && !cache_.restore && !cache_.checkpoint_save`.
The defect remains a genuine `BatchSpecDecoderT` and `BatchMtpSlots` contract break whenever a caller enables forks with cache restoration or settlement.

### 1. `sync-fork-held`: `BatchSpecDecoderT::Fork` leaves stale `MtpContinues` state on an empty device MTP cache

1. Open donor request `id1` on slot 0 with prompt length 4, `mtp_prefix = 0`, and `have_carry = true`.
2. Store `MtpHeld{4, 0}` on slot 1 with `Restored(1, MtpHeld{4, 0})` or a prior `Settle(1, 4)`.
3. Open sibling `id2` on slot 1 through `BatchSession::OpenFork` (`engine/serve/batch_session_open.h:543,553-554,572-574`) without `cache_.overwrite` wired, or invoke `BatchSpecDecoderT::Open` plus `Fork` directly after `engine_.Reset()`.
4. `engine_.Reset()` clears the device MTP cache while `held_[1]` remains set if `cache_.overwrite` is unset.
5. `BatchSpecDecoderT::Open` (`engine/serve/batch_spec_warmup.h:60-82`) matches `MtpContinues`, sets `mpos = 3` and `continued = true`, and skips `ResetMtp()`.
6. `BatchSpecDecoderT::Fork` (`engine/serve/batch_spec_decoder.h:285-289`) copies `carry_[0]` to `carry_[1]` and leaves `mpos = 3` and `continued = true` active.

- **Harm:** Sibling slot 1 violates `Fork`'s documented contract that the MTP cache starts empty. `Live(1, 4)` and `State::Full()` report a full prefix while device MTP rows `[0..2]` are uninitialized. The next `Propose` feeds MTP at position `3` (`devMtpGap`), and a later `Close` plus `Settle` publishes corrupted MTP history to cache.
- **Live repro:** Conformance replay reproduces both failure modes live on unmodified `BatchSpecDecoderT`, including `witnessForkStaleHeld` and `witnessForkStaleGap`. It confirms 11 stale `Live()` reads on an empty MTP cache and 6 gap-flagged replay steps across 5 out-of-order MTP feeds.
- **Proposed fix:** In `BatchSpecDecoderT::Fork` (`engine/serve/batch_spec_decoder.h:285-289`), check `if (s.mpos != 0 || s.continued)` and call `engine_.SelectStream(s.slot); engine_.ResetMtp();` first. Then set `s.mpos = 0`, `s.origin = std::max(s.cached, s.mtp_start)`, and `s.continued = false`, and zero `carry_[s.slot]` when `!donor.have_carry`. `BatchSession::OpenFork` calls `if (cache_.overwrite) cache_.overwrite(slot);` before `engine_.Reset()` at `engine/serve/batch_session_open.h:553-554`, matching `LeaveSlotState` (`engine/serve/batch_session_open.h:227`). Under `fixed` (`AT_SYNC = false`), all 16 safety invariants pass exhaustively.

## Bounds and assumptions

- **Finite bounds:** The model bounds `SLOTS` to 2, `MAX_ROWS` to 8, `CTX` to 14, and `MTP_CAP` to 10. It sets `PREFILL_ROWS` to 4, `PROMPT_SHORT` to 4, and `PROMPT_LONG` to 6. It explores five scenario families (`lifecycle`, `verify`, `warmup`, `dflash`, `fork`).
- **Excluded scope:** Larger slot counts beyond auxiliary concurrency scaffolding, value-chain calibration (`DraftValue`), and DRY or repetition penalty arithmetic. It also excludes asynchronous GPU stream races and temporal liveness properties.
- **Platform rules:** [replay_driver.cpp](replay_driver.cpp) compiles the six unmodified serve headers under `-DQWEN4_MODEL_TARGET` on Linux x86_64. The harness shims only `engine/runtime/sampling_shortlist.h` to remove one HIP kernel launch. All other runtime headers compile unmodified with a counted host-backed HIP stub and deterministic `MockEngine`.

## Conformance replay and code mutants

[traces.itf.jsonl.gz](traces.itf.jsonl.gz) stores 235 traces of `at-sync` (200 random walks and 35 named witnesses, 2,020 states, 1,785 steps, up to 14 steps, seed `0x5ec7`).
The witnesses include `witnessLifecycleSettleTwice`, `witnessVerifyPostLookup`, and three non-DFlash post-`mtpOff` witnesses (`solo`, `commit_packed`, and `extend`).
[replay.py](replay.py) builds [replay_driver.cpp](replay_driver.cpp) against the unmodified headers in `engine/serve/` with ASan and UBSan enabled.
At every step, the driver verifies reply status, proposed and accepted counts, `Truncate` length, and overlapped MTP flags.
It also checks DFlash2 commits, lookup rounds, `Lead` epochs, `HasCarry`, `carry_` and `stk_` tags, MTP feed order, and `Live`, `Paired`, and `Settle` outputs.
After trace replay, [replay_driver.cpp](replay_driver.cpp) also runs direct boundary checks on pure helpers in `batch_mtp_history.h` and `BatchMtpSlots::kCarryFloats` in `batch_mtp_slots.h`.
For `mtp_off` enforcement, removing only `if (!s.mtp_off)` at `engine/serve/batch_spec_propose.h:22` is a redundant fast-path mutant because `Pending` (`batch_spec_decoder.h:324`) and `BoundedDraftDepth` (`engine/runtime/bounds.h:24-27`) already keep `bound <= 0`.
The suite therefore tests all five state-affecting `mtp_off` guards individually (`batch_spec_propose.h:32,83`, `batch_spec_accept.h:96,165`, and `batch_spec_warmup.h:12`).

At commit `8dd7a77cc6ae5df34450f30fc5fda97413e6b7c5` on Linux x86_64:

- **ASan + UBSan replay:** All 235 traces (2,020 states, 1,785 steps) pass with 0 live HIP allocations and 0 sanitizer findings.
- **Real-header code mutants ([code_mutants.py](code_mutants.py)):** 43 of 43 mutants applied to private temporary header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

| Mutant | Header | Change tested |
| --- | --- | --- |
| `extend-no-clamp` | `batch_spec_warmup.h` | Drop `std::min(state.mtp_start, cached)` on `Extend` |
| `extend-skip-trim` | `batch_spec_warmup.h` | Skip `Trim(s, 1)` before copying carry in `Extend` |
| `pd-skip-origin-check` | `batch_spec_warmup.h` | Drop `held->origin < state.mtp_start` guard in PD resume |
| `restored-carry-dropped` | `batch_spec_warmup.h` | Disable the `restored_carry` whole-prompt resume branch |
| `chunk-skip-carry` | `batch_spec_warmup.h` | Drop `+ int(s.have_carry)` in `ChunkRows` warm-up pairs |
| `chunk-stacks-skip-reset` | `batch_spec_warmup.h` | Leave `mtp_needs_reset` false on `skip_warm` in `ChunkFromPromptStacks` |
| `dflash-extend-cross-tenant` | `batch_spec_warmup.h` | Drop `!same_tenant` guard before `DFlashExtend` |
| `mtp-off-extend-bypass` | `batch_spec_warmup.h` | Drop `!s.mtp_off` guard before keeping MTP history in `Extend` |
| `fresh-open-no-zero-carry` | `batch_spec_warmup.h` | Omit `Zero(carry_[slot], kWide)` on target-only `Open` |
| `truncate-off-by-one` | `batch_spec_accept.h` | Call `Truncate(p.base + accepted)` instead of `p.base + accepted + 1` |
| `truncate-zero-depth` | `batch_spec_accept.h` | Call `Truncate` unconditionally when `depth == 0` |
| `dflash-solo-queues` | `batch_spec_accept.h` | Queue solo DFlash2 commits into `draft_commits_` instead of `DFlashCommit` |
| `replay-stale` | `batch_spec_accept.h` | Set `s.replay = 0` instead of `accepted` in `Accept` |
| `tally-skip-proposed` | `batch_spec_accept.h` | Omit `s.proposed += depth` in `Accept` |
| `overlap-skip-mpos` | `batch_spec_accept.h` | Omit `s.mpos += accepted` on overlapped MTP `Accept` |
| `overlap-copy-row0` | `batch_spec_accept.h` | Copy trunk row `first` instead of `first + accepted` on overlap |
| `overlap-with-grammar` | `batch_spec_accept.h` | Drop `!s.grammar` guard on overlapped MTP eligibility |
| `pending-wrong-row` | `batch_spec_accept.h` | Copy into `stk_[slot][0]` instead of `ctoks.size()` on unconsumed `Accept` |
| `flush-drop-newest` | `batch_spec_accept.h` | Clear `s.ctoks` instead of keeping `s.ctoks.back()` in `Flush` |
| `mtp-off-accept-bypass` | `batch_spec_accept.h` | Drop `if (s.mtp_off) return verified` early exit in `Accept` |
| `mtp-off-packed-bypass` | `batch_spec_accept.h` | Drop `if (s.mtp_off)` bypass in `Packed` |
| `packed-skip-flush-off` | `batch_spec_accept.h` | Disable high-concurrency `skip_flush` in `Packed` |
| `reset-skip-ensure` | `batch_spec_propose.h` | Omit `EnsureMtpReady(s)` when `cap > 0` in `Propose` |
| `mtp-off-not-set` | `batch_spec_propose.h` | Leave `s.mtp_off` false when `bound <= 0` in `Propose` |
| `mtp-off-propose-all-bypass` | `batch_spec_propose.h` | Drop `s.mtp_off` bypass guard in `ProposeAll` |
| `stop-chain-past-stop` | `batch_spec_propose.h` | Ignore `IsStopToken` when chaining in `GreedyDrafts` |
| `grammar-no-cut` | `batch_spec_propose.h` | Omit `CutConstrained` before adding drafts in `Propose` |
| `skip-drafts-off` | `batch_spec_propose.h` | Disable high-concurrency `SkipDrafts` in `ProposeAll` |
| `lookup-skip-mpos` | `batch_spec_propose.h` | Omit `s.mpos += rows` on stacked lookup catch-up in `Propose` |
| `lead-disabled` | `batch_spec_propose.h` | Return early in `Lead` before launching lookahead MTP |
| `close-skips-snapshot` | `batch_spec_decoder.h` | Reset `closed_[slot]` instead of capturing snapshot in `hooks.close` |
| `close-no-zero-carry` | `batch_spec_decoder.h` | Omit `Zero(carry_[slot], kWide)` in `hooks.close` |
| `settle-reuses-closed` | `batch_spec_decoder.h` | Read `closed_[slot]` without consuming it via `std::exchange` |
| `dflash-settle-no-drain` | `batch_spec_decoder.h` | Clear `draft_commits_` without calling `DFlashCommitPacked` |
| `can-pair-pd-dflash` | `batch_spec_decoder.h` | Return true for DFlash2 in `CanPairPd` |
| `fork-no-copy` | `batch_spec_decoder.h` | Return early in `Fork` without copying donor carry |
| `fit-no-restart` | `batch_spec_decoder.h` | Disable `MtpRestart` reset in `FitMtp` |
| `continues-ignores-prefix` | `batch_mtp_history.h` | Drop `r.mtp_prefix == 0` in `BatchMtpHistory` |
| `tail-flush-past-mtp` | `batch_mtp_history.h` | Ignore `mtp_rows` bound in `MtpTailFlush` |
| `tail-flush-le-mpos` | `batch_mtp_history.h` | Drop `logical <= mpos` check in `MtpTailFlush` |
| `pd-warmup-fits-bypass` | `batch_mtp_history.h` | Return true unconditionally in `PdMtpWarmupFits` |
| `restore-limit-wrong` | `batch_mtp_history.h` | Return `r.ids.size()` instead of `r.ids.size() - 1` in `BatchRestoreLimit` |
| `carry-floats-short` | `batch_mtp_slots.h` | Reduce `BatchMtpSlots::kCarryFloats` by one float |

## Reproduce

Set `FV` to the path of `fv.mjs`.
Run these commands from the repository root on Linux x86_64.

```sh
record=tests/formal/spec-decoder-mtp/fv.json
node "$FV" setup
node "$FV" check "$record" --workers 1
node "$FV" drift "$record"
python3 -I tests/formal/spec-decoder-mtp/replay.py --sanitizer asan
python3 -I tests/formal/spec-decoder-mtp/code_mutants.py --jobs 4
```

To regenerate the trace archive, run `node "$FV" traces "$record"`.
