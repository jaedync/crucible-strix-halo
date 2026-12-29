# Slot LRU and prefix admission

Parent: [Formal verification models](../README.md).

The scheduler must pin each active lease to its slot, prefer unprotected entries for eviction, and release every slot on exit.
It must also keep head marks exact and share only aligned, verified prompt prefixes between compatible requests.
A wrong choice can force a new prefill, overwrite a busy lease, or delay a peer after cancellation.

[The Quint model](slotLru.qnt) and [the check record](fv.json) cover commit `8e4a411`.
Unit tests on one helper cannot check how slot heat, late outcomes, prefix cuts, and cancellation interact across turns.
TLC explores all permitted transitions in this finite model.
Quint also produces inputs for [the Rust replay](../../../rust/crucible-server/tests/slot_lru_model.rs).

## What the scheduler does

Paths in this section start at `rust/crucible-server/src/sched`.

1. `SlotEvictionTracker` configures logical slots and selects an idle slot by minimum context or exact class (`slot_lru.rs:152-189,238-309`).
   The tracker first selects the match with the highest watermark, then the smallest empty slot.
   If neither exists, it selects an unprotected entry before a protected one (`slot_lru.rs:44-80,204-224,346-372`).
   Exact-class helpers `would_evict_hot_large` and `matches_hot_large_slot` report hot eviction and hit checks (`slot_lru.rs:313-344`).
2. Direct acquisition pins the slot, updates counters, extends short prefixes, and keeps the larger watermark on a hit (`slot_lru.rs:375-441,457-470`).
   `record_progress` raises cached tokens without shrinking them. `finish_request` and `release_if_busy` free the slot and update heat (`slot_lru.rs:473-521`).
   `apply_session_outcome` applies a late tool or length outcome to an idle non-cancelled slot by request ID or session key (`slot_lru.rs:527-571`).
3. `PrefixMarks` keeps up to 64 tool setups in a least recently used (LRU) cache (`prefix_marks.rs:19-23,90-201`).
   It hashes rendered heads with a per-process BLAKE2b key and verifies exact token prefixes by digest (`prefix_marks.rs:204-298`).
   The cache and the slot table use different keys. A slot eviction does not remove a cached head.
4. `BatchedEngineBackend::start_with_link` validates the ready event, configures `slot_lru`, and computes `(prefix_grid, prefix_min_cut)` through `SchedFamilyPolicy::prefix_admission_plan` (`batch_backend.rs:601-605,675-735`, `family_policy.rs:61-78`).
5. `Batch::admit` pulls queued jobs in arrival order (`fork.rs:62-75`) and checks each candidate in `evaluate_waiting_candidate` (`batch/admit.rs:195-270`).
   This code calls `Batch::wait_for_prefix` and `common_rows` (`prefix_admission.rs:10-79,135-155`) to defer a matching peer until the producer reaches the cut.
6. An admission runs `Batch::open_with` (`batch/admit.rs:603-675`), which calls `Batch::plan_prefix` (`prefix_admission.rs:82-133`) and `Payload::with_shared_prefix` (`payload.rs:138-142`).
   When `opened` arrives over `ScriptLink` (`link.rs:565-635`, `batch/command.rs:482-524`), `Batch::publish_opened` acquires the slot with `job_session_key` and `job_prefix_tokens` (`batch/events.rs:448-474`, `batch.rs:659-666,764-838`).
7. `Batch::prefill` advances the producer by 64 rows per pass in these traces (`batch/dispatch.rs:146-180,192-212`, `batch/command.rs:482-524`).
   `Batch::cancelled` sends `close` and records `Cancelled` in `slot_lru` (`batch/admit.rs:680-724`, `job.rs:129-165,221-227,320-326`).
   It then calls `Batch::release` to return the slot context and clear active state (`batch/events.rs:683-698`, `backend/shared.rs:324-330`).

## Properties

Each name in the last column has the prefix `mutant-` in `fv.json`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `pins` | An open never selects a busy slot. Busy slots keep their state across opens. | `busy-hit` |
| `capacity` | The tracker selects a slot exactly when an idle slot fits. The test inputs keep watermarks within capacity. | `spill-class` |
| `resident` | The key and overlapping IDs must match. The prompt must contain at least half the cached length. Hits keep the larger watermark. | `tiny-hit`, `ignore-head` |
| `reuse` | Prefer the highest matching watermark. Otherwise prefer the smallest fitting empty slot. Use the lower index for ties. | `small-hit`, `largest-empty` |
| `priority` | Unprotected slots go first, by effective idle time. Among protected slots, the least recently active one goes first. | `lose-shield`, `newest-hot` |
| `counts` | Opens equal hits plus evictions plus fills. Hot-large eviction counts track only idle residents with at least 100,000 tokens and positive heat. | `lost-eviction` |
| `noLeak` | Busy slots equal opens minus releases and hold matching active and last IDs. At `done`, all tracker leases and admission jobs are closed. | `leaked-id` |
| `heat` | Tool calls raise heat. Length preserves it. Stop and cancellation clear it. Only a late correction can restore heat after a stop. Progress cannot reduce the watermark. | `late-cancel`, `lose-upgrade` |
| `marksLru` | The cache holds at most 64 entries. Hits move to the end. An insertion into a full cache removes the oldest entry. | `stale-head`, `oversize-cache` |
| `exactMarks` | A changed ID suppresses the tools boundary. Overflow suppresses all marks. Tools after system content use the system boundary. | `digest-length`, `post-boundary` |
| `privateTail` | Cuts respect the grid, bounds, and private tail. Paged QSA keeps at least nine trailing tokens. Qwen and NemoChonk require at least 256 shared tokens. | `short-tail`, `exact-cut`, `host-floor` |
| `sharing` | An inferred cut requires compatible prompts. An explicit system mark can remain valid even when the peer has a different tenant. | `private-token`, `tenant`, `drop-mark` |
| `waiting` | A peer waits only below a matching cut on a live producer. Cancellation ends the wait. | `early-peer`, `late-peer` |
| `continuity` | A waiting peer has no lease. After cancellation, the matching peer keeps the producer's watermark. A mismatch at token 256 selects a different entry. | `forget-peak` |

[The temporal check](temporal.py) requires eventual completion (`pc == "done"`) under weak fairness of `work`.
The model assumes that the engine completes each open, prefill and close command.
The negative control routes a deferred wait into a `stranded` state that stutters forever.
TLC reports a counterexample trace that stays in `stranded`.

## Bounds and limitations

- **Tracker paths:** Two slots hold `[8, 8]` units in `pair` and `heat`, or `[8, 2]` units in `mixed`.
  Each unit equals 32,768 tokens, with `bonus_scale_s = 60`, `max_size_bonus = 8`, `heat_step_bonus = 1.5`, and `max_heat = 8`.
  The inputs exercise heat values up to two and use the default configuration. Request IDs and session keys are disjoint.
  A positive heat value protects a resident of at least 100,000 tokens while its effective idle time is negative.
  Step delays use 10 s for active turns and 900 s to expire protection.
  Up to nine calls per walk cover minimum-size and exact-class opens, busy rejection, short-prompt collisions, and eviction protection.
  They also cover `[7]` prefix extension, mismatches, progress, cancellations, and late outcomes.
- **Marks paths:** `PrefixMarks` runs independently of the tracker in `heads` (empty start) and `full` (primed with 64 distinct keys `1..=64`).
  Each walk has up to three serial calls. The 11 inputs cover short and full encodings, changed IDs, overflow and template failure.
  The cache lookup precedes the digest check. Integer overflow can suppress all fields after the cache order changes.
- **Admission paths and waits:** One producer and one queued peer run on a 2-slot `BatchedEngineBackend` with 4,096 tokens per slot and 64-row prefills.
  Twenty prompt pairs span `qwen4_moe` (paged QSA, grid 64, floor 256, 8-token tail reserve) and `glm5_next` (grid 64, floor 0).
  They also cover `nemochonk` (host boundary only, grid 1, floor 256).
  The replay uses raw IDs. It checks repeated waits, producer cancellation, and the next admission attempt.

### Reuse after cancellation

In case `private`, a 329-token producer and a 320-token peer share 320 tokens and plan a 256-token cut.
When the producer cancels during a wait, slot 0 becomes idle with its 329-token watermark, session key, and 256-token prefix intact.
The matching peer then reuses slot 0 (`2 * 320 >= 329`). The tracker retains its watermark (`slot_lru.rs:405-411`).
The initial replay expected 320 tokens. The `witnessReuse` trace checks that the tracker retains 329.
In `witnessSplitHead`, the first 255 IDs match. ID 256 differs, so the peer takes the other tracker entry.
`peerSlot` identifies a Rust tracker entry. The engine chooses its own device slot (`engine/ffi/plugin_batch_serve.h:381-389,487-495`).

### Observations and scope

- **Ghost state versus observable state:** `before`, `last`, and `m.prior` record prior state and inputs for the invariants.
  `Batch` keeps `prefix_cut` private.
  The replay checks the observable `shared_prefix_tokens` wire field, `Batch::admit` deferral, active and waiting queues, `free_contexts`, `pending_tokens`, and `slot_lru` entries.
  For a different tenant, a cut affects packing even when the peer opens immediately (`batch/dispatch.rs:306-374`).
  The replay checks `prefill_batch_candidates` for both the unmarked pair and a producer with a 256-token mark.
  The `drop-mark` mutant lets both requests share a prefill. The replay detects this at trace 97, step 2.
- **Scripted fixtures and excluded paths:** The marks replay uses a fixture `HeadTokenizer` instead of a checkpoint template or tokenizer RPC.
  `BatchedEngineBackend::with_state` holds the worker lock during each admission trace (`batch_backend.rs:838-845,982-1006`).
  `ScriptLink` supplies the `ready`, `opened`, and `batch_end` events.
  The `exact` case exercises a synthetic `SchedJob` field. The image case supplies metadata only.
  These tests check the Rust scheduler, not engine parsing, pixel files, device allocation, or generation.
  The capacity check covers the modeled inputs. It excludes progress on a final reply token (`batch/admit.rs:25-28`, `batch/events.rs:490-506`).
  The model excludes `guard_prompt_cache_ram_margin`, `hot_slot_waiter_ready` reordering with multiple peers, and the details of image hashing.
  It also excludes `fork_from` trees, LIFO pauses, disk staging, GPU memory, and `CRUCIBLE_EXACT=1` startup wiring.
  The [scheduler suite](../sched-fork-pd/README.md) checks forks, pauses, and cancellation separately.
- **Temporal assumptions:** The `returns` check assumes weak fairness of `work` and responsive engine commands in the finite model.
  It does not test Rust thread scheduling, lock fairness, or real subprocess hangs.

## Replay and results

| Check | Result |
| --- | --- |
| Safety | All 14 invariants hold in 5,876 distinct states. The search reached depth 14. |
| Model mutants | All 25 mutants broke their target properties. All 26 checks matched the expected results. |
| Termination | All fair paths reach `done`. TLC checked 5,876 distinct states. |
| Lost wakeup | TLC found a counterexample where a deferred peer stays in `stranded`. |
| Rust replay | All 298 traces passed (256 random walks and 42 named witnesses, 4,362 states including stutters). |
| Rust mutants | The control passed. All 35 mutants produced a trace and step mismatch: 16 tracker, 7 marks, and 12 admission. |
| Platform | All 33 existing platform tests passed. |

The [trace archive](traces.itf.jsonl.gz) uses seed `0x5eed` and at most 15 steps per trace.
The traces cover 140 tracker runs, 65 marks runs across all 11 marks inputs, and 93 admission runs across all 20 prompt pairs.
The replay takes actions and inputs from `mbt::actionTaken` and `mbt::nondetPicks`. It compares each Rust decision with the expected result.
At each step, it compares the real `SlotEvictionTracker` table, stats, and effective idle times, or the `PrefixMarks` cache order and fields.
In admission walks, it checks `Batch` queues, wire requests, pending tokens, and slot leases.

[The mutation runner](code_mutants.py) edits a private copy of the Rust tree outside the repository.
It builds once and activates one fault per process through `SLOT_LRU_MUTANT`.
It requires a passing control run and a specific `MISMATCH` trace and step for each mutant. Build errors and timeouts fail the run.
The runner checks all 25 model faults. The ten other Rust faults are:

- Tracker: overwrite a busy slot (`overwrite-busy`), reduce the watermark (`lose-progress`), or skip the hot eviction count (`hot-stats`).
- Marks: ignore `tool_choice: "none"` (`ignore-choice`), check only the first candidate (`first-only`), or skip cache hits (`reject-hit`).
- Admission: ignore a route change (`route`) or image (`image`), drop the cache bound (`no-bound`), or omit the shared prefix upgrade (`no-upgrade`).

## Reproduce

Set `FV` to the path of `fv.mjs`. Run these commands from the repository root.

```sh
record=tests/formal/slot-lru/fv.json
export CARGO_BUILD_JOBS=4 CARGO_TARGET_DIR=/tmp/target-slot-lru
node "$FV" setup
node "$FV" drift "$record"
node "$FV" check "$record" --workers 1
python3 tests/formal/slot-lru/temporal.py
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test slot_lru_model
python3 tests/formal/slot-lru/code_mutants.py
cargo clippy --manifest-path rust/Cargo.toml --locked -p crucible-server --test slot_lru_model -- -D warnings
```

To regenerate the archive, run `node "$FV" traces "$record"` before the Rust replay.
For the 33 scheduler tests, run this command:

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib -- \
  sched::prefix_admission::tests:: sched::prefix_marks::tests:: sched::slot_lru::tests:: \
  sched::batch_tests::qwen4_paged_prefix_admission sched::batch_tests::nemochonk_prefix_admission
```

The recorded checks used Quint 0.33.1, one TLC worker, and a 2 GiB heap limit (`-Xmx2G`).
The temporal script selects a free loopback port and writes a one-worker `-Xmx2G` TLC config.
Stock `fv.mjs` uses `-Xmx4G` and port `8822` for safety checks.
Run `fv.mjs` in isolation, or use an external Quint launcher.
The external launcher for these checks set `maxHeap` to `-Xmx2G` and appended `--server-endpoint=localhost:<free-port>` to each `quint verify` call.
