# PLE host gather and UMA zero-copy ring

Parent: [Formal verification models](../README.md).

Host PLE prefetching and the zero-copy UMA ring must deliver exact checkpoint bytes to GPU kernels without data races, stale reads, or buffer use-after-free bugs.
A break lets a GPU gather read unwritten or corrupted PLE rows, crashes the host process after stack unwinding, or exceeds the NVMe queue limit.
This target carries high concurrency risk because five actors share lock-free atomics, condition variables, and destructor teardown order across `engine/gfx1151/uma_ring.h`, `engine/model/flashnext/ple_host.h`, and `engine/engine.hip`.

[The Quint specification](pleHostUmaRing.qnt) models both the proposed host protocol (`fixed`) and the behavior at commit `386e49e078cdb3e2318d79b5fe7be4c422d3e1f7` (`AT_SYNC`).
[The check record](fv.json) lists the covered files, exact line ranges, invariants, and model mutants.
Quint 0.33.1 defines each synchronous step.
TLC explores every reachable state inside the stated bounds and prints a shortest counterexample on each violation.

## Properties and mutants

All 15 safety checks in `fv.json` and all 3 temporal liveness checks in [`temporal.py`](temporal.py) gave the expected result with one TLC worker at commit `386e49e078cdb3e2318d79b5fe7be4c422d3e1f7`.

| Property | Required behavior | Breaking mutant |
| --- | --- | --- |
| `noUmaSlotDataRace` | The GPU reads a slot only after publication and while no gather writes it. Host slot reuse waits for the prior slot event. | `mutant-skip-event` |
| `noCorruptPleConsumed` | The GPU gather never reads a slot after producer error (`0xDEAD0011`) or wait timeout (`0xDEAD0010`). | `mutant-pre-599`, `mutant-pre-599-ready` |
| `casPreservesError` | A timeout CAS never replaces a producer error that arrived first. | `mutant-overwrite-cas` |
| `noHostBufferUaf` | `FrontLoop` never reads freed `ple_host_rows_` or `uma_ple_ring_`. `GatherPool` workers never invoke an expired callback. | `mutant-unguarded-rows`, `mutant-no-join` |
| `singleFrontJob` | `PleHostTable::Start` rejects a second call while `front_job_` is active. | `mutant-double-start` |
| `inflightReadBound` | Under `limit = N > 0`, `HintRow` never executes while `HintPause` is active, and unretired hints never exceed `N`. | `mutant-unlock-before-issue`, `mutant-forget-sent` |
| `wrapSafeSequence` | `UmaSeqReached` preserves ordering across `uint32_t` rollover (`0xFFFFFFFF` to `0x00000000`). | `mutant-unsigned` |
| `noDestructorOrHintDeadlock` | Under weak fairness, every active gather ends and destructor teardown joins `front_`, `hint_`, and `pool_` without deadlock. | `lost-wake` (`temporal.py`) |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `fixed` (safety) | 16,974 | 47 | All 7 safety invariants hold |
| `sync-ring` (safety) | 39,247 | 47 | Merged UMA protocol and `Start` guard hold (`5` invariants) |
| `sync-throw` | 12 | 4 | Violates `noHostBufferUaf` (Finding 1) |
| `sync-pause` | 223 | 7 | Violates `inflightReadBound` (Finding 2) |
| `sync-clear` | 42 | 10 | Violates `inflightReadBound` (Finding 3) |
| `fixed` (temporal) | 16,974 | 47 | `noDestructorOrHintDeadlock` holds |
| `sync` (temporal) | 39,247 | 47 | `noDestructorOrHintDeadlock` holds |
| `lost-wake` (temporal) | 10,188 | 25 | Violates `noDestructorOrHintDeadlock` (`closing = "stop"`, `h.pc = "wait"`) |

All 10 safety mutants in `fv.json` (`mutant-skip-event`, `mutant-pre-599`, `mutant-pre-599-ready`, `mutant-overwrite-cas`, `mutant-unguarded-rows`, `mutant-no-join`, `mutant-double-start`, `mutant-unsigned`, `mutant-unlock-before-issue`, and `mutant-forget-sent`) violate their target invariants.
Zero survivor mutants remain.

## Verified merged UMA fix

PR #599 (`a09ddbd`) updated `engine/gfx1151/uma_ring.h` with `UmaWaitPoll` (lines 59-73) and `UmaRingStatus::kError` (line 38).
It also added a system-scope strong CAS on timeout (lines 130-132) and `__builtin_trap()` on non-zero error (line 138).
In `sync-ring` (39,247 distinct states), `noUmaSlotDataRace`, `noCorruptPleConsumed`, `casPreservesError`, `singleFrontJob`, and `wrapSafeSequence` all hold.
Restoring pre-#599 wait behavior in `mutant-pre-599` (352 states, depth 8) and `mutant-pre-599-ready` (519 states, depth 9) violates `noCorruptPleConsumed`.
Overwriting a competing producer error in `mutant-overwrite-cas` (554 states, depth 9) violates `casPreservesError`.

## Findings in `engine/model/flashnext/ple_host.h`

All three findings occur in live code at commit `386e49e078cdb3e2318d79b5fe7be4c422d3e1f7`.
TLC proves each finding, and the C++ harness reproduces each finding live on the unmodified headers.

### 1. `sync-throw`: `GatherPool::Run` unwinds before worker join

1. A caller invokes `GatherPool::Run(job)` (`ple_host.h:115-122`). The method stores `job_ = &job`, sets `pending_ = 1`, increments `generation_`, and notifies worker threads.
2. The caller executes `job(0)` (`ple_host.h:123`), which throws an exception before `done_.wait` runs (`ple_host.h:125`).
3. Stack unwinding exits `GatherPool::Run` and destroys the caller's `std::function<void(int)>` and captured locals while `pending_ == 1`.
4. The worker thread executes `(*job)(part)` (`ple_host.h:141`) on the expired reference.

- **Harm:** Stack or heap use-after-free in any caller whose `GatherPool::Run` callback throws. (`PleHostTable::Gather` validates row indices at `ple_host.h:348-349` before dispatch, so its internal callbacks do not trigger this path today.)
- **Live repro:** `replay.py --sanitizer asan --repro-uaf` triggers `AddressSanitizer: heap-use-after-free` on the unmodified `GatherPool::Run`.
- **Proposed fix:** Hold a run mutex (`run_mu_`) or catch exceptions around `job(0)`, wait for `pending_ == 0` in all exit paths, clear `job_ = nullptr`, and rethrow the saved exception.

### 2. `sync-pause`: `HintLimited` TOCTOU across `gathers_.load()` and `HintRow`

1. The hint thread enters `HintLimited` (`ple_host.h:455`) and loads `gathers_.load() == 0` (`ple_host.h:458`).
2. `FrontLoop` starts `Gather` and constructs `HintPause`, incrementing `gathers_` to `1` (`ple_host.h:273,353`).
3. The hint thread proceeds to `HintRow(rows[i])` (`ple_host.h:468`) and issues `madvise(..., MADV_WILLNEED)` while `gathers_ > 0`.

- **Harm:** Background read hints issue disk reads concurrently with an active foreground gather despite the `HintPause` contract (`ple_host.h:23-24,270`).
- **Live repro:** Conformance replay of `traces.itf.jsonl.gz` reproduces this exact conflict live on unmodified `PleHostTable::HintLimited` across 50 traces (including `witnessIssuedDuringPause`).
- **Proposed fix:** Serialize `HintPause` entry/exit and `HintLimited` pause-check plus `HintRow`/`DrainOneSent` under a shared `pause_mu_` and `pause_cv_` that also wakes on `hint_stop_`.

### 3. `sync-clear`: `HintLoop` drops unretired rows on empty queue

1. The hint thread issues `N = 2` rows in batch 1 (`sent.size() == 2`).
2. `HintLoop` reacquires `hint_mu_`, sees `hint_pos_ >= hints_.size()`, and calls `sent.clear()` (`ple_host.h:561`) without waiting for those kernel `MADV_WILLNEED` reads to complete.
3. A second `Hint` batch arrives immediately. `HintLimited` sees `sent.size() == 0 < 2` and issues 2 more `HintRow` calls without retiring batch 1, placing 4 unretired hints in flight (`> LIMIT = 2`).

- **Harm:** `ple_host.h:24-25` and `ple_host.h:561` clear `sent` at idle to avoid faulting evicted pages. Back-to-back empty-queue batches still exceed `inflight=N`, and repeated small batches can stack more than `2N` unretired hints.
- **Live repro:** Conformance replay reproduces `sent.clear()` followed by `out > 2` live on unmodified `PleHostTable::HintLoop` across 49 traces (including `witnessForgotten`).
- **Proposed fix:** Retain `sent` across empty queue transitions while `limit > 0`, and retire entries via `DrainOneSent` before issuing hints past `limit`. Clear `sent` only when switching to `limit == 0` or during teardown.

## Bounds and assumptions

- **Finite bounds:** The model uses 2 UMA ring slots (`SLOTS = 2`), 2 forward steps (`FORWARDS = 2`), and rollover window `-3..0` (`0xFFFFFFFD..0x00000000`). It also bounds `LIMIT = 2`, `PARTS = {0, 1}`, and `BATCHES = 2`.
- **Excluded scope:** Larger ring slot counts, multi-file segment splits, actual ROCm/HIP hardware memory fences, `buffer_gl0_inv` GPU cache invalidation, and OS page-cache eviction timing.
- **Platform rules:** The C++ conformance harness directly exercises C++20 release-acquire atomics, `std::atomic<int>::wait`/`notify_all`, `std::mutex`/`std::condition_variable`, and Linux `madvise` on Linux x86_64. The specification and host harness model GPU `__builtin_trap()` abort behavior and `hipEventSynchronize` stream ordering.

## Conformance replay and code mutants

[The ITF trace archive](traces.itf.jsonl.gz) stores 176 traces of `sync-ring` (160 random traces plus 16 witnesses, 8,768 states, up to 52 steps, seed `0x5eed`).
[`replay.py`](replay.py) builds [`replay_driver.cpp`](replay_driver.cpp) against the unmodified production headers `engine/gfx1151/uma_ring.h` and `engine/model/flashnext/ple_host.h` with `-fno-access-control -finstrument-functions -rdynamic`.

At commit `386e49e078cdb3e2318d79b5fe7be4c422d3e1f7` on Linux x86_64:

- **ASan + UBSan replay:** 176 of 176 traces (8,768 states) pass, plus live `AddressSanitizer: heap-use-after-free` reproduction on `GatherPool::Run`.
- **TSan replay:** 176 of 176 traces (8,768 states) pass with zero reported data races.
- **Real-header code mutants ([`code_mutants.py`](code_mutants.py)):** 16 of 16 mutants applied to private header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

| Mutant | Header | Change tested |
| --- | --- | --- |
| `uma-seq-unsigned` | `uma_ring.h` | Unsigned `current >= target` comparison at rollover |
| `uma-wait-ignore-err` | `uma_ring.h` | Ignore producer error when sequence is ready |
| `uma-wait-timeout-zero` | `uma_ring.h` | Return `0` after timeout CAS instead of error code |
| `uma-wait-overwrite-cas` | `uma_ring.h` | Return timeout code even when CAS fails against producer error |
| `uma-state-ignore-error` | `uma_ring.h` | Allow `AcquireNext` after `MarkError` |
| `uma-mark-error-overwrite` | `uma_ring.h` | Overwrite first recorded error code in `MarkError` |
| `ple-double-start` | `ple_host.h` | Remove `front_job_` duplicate-start guard in `Start` |
| `ple-front-skip-error-store` | `ple_host.h` | Skip `0xDEAD0011` release store in `FrontLoop` catch block |
| `ple-front-skip-signal-store` | `ple_host.h` | Skip ready-sequence release store in `FrontLoop` |
| `ple-pause-no-inc` | `ple_host.h` | Skip `gathers_.fetch_add(1)` in `HintPause` constructor |
| `ple-pause-no-notify` | `ple_host.h` | Skip `gathers_.notify_all()` in `~HintPause` |
| `ple-drain-skip-wait` | `ple_host.h` | Skip `front_finished_.wait` in `Drain` |
| `ple-pool-no-wait` | `ple_host.h` | Skip `done_.wait` in `GatherPool::Run` |
| `ple-hint-skip-stop` | `ple_host.h` | Remove `if (hint_stop_) return;` in `HintLimited` |
| `ple-hint-skip-pause-check` | `ple_host.h` | Disable `gathers_.load()` pause check in `HintLimited` |
| `ple-hint-skip-clear` | `ple_host.h` | Remove `sent.clear()` at empty queue in `HintLoop` |

## Reproduce

Set `FV` to the path of `fv.mjs`. Run these commands from the repository root on Linux x86_64.

```sh
record=tests/formal/ple-host-uma-ring/fv.json
node "$FV" setup
node "$FV" check "$record" --workers 1
node "$FV" drift "$record"
python3 tests/formal/ple-host-uma-ring/temporal.py
python3 tests/formal/ple-host-uma-ring/replay.py --sanitizer asan --repro-uaf
python3 tests/formal/ple-host-uma-ring/replay.py --sanitizer tsan
python3 tests/formal/ple-host-uma-ring/code_mutants.py --jobs 4
```

`temporal.py` binds an unused local port and passes `--server-endpoint=localhost:<port>` to `quint verify` so concurrent sessions do not collide on port `8822`.
To regenerate the trace archive, run `node "$FV" traces "$record"`.
