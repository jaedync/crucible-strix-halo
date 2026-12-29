# PLE host gather and UMA zero-copy ring

Parent: [Formal verification models](../README.md).

Host PLE prefetching and the zero-copy UMA ring must deliver exact checkpoint bytes to GPU kernels without data races, stale reads, or buffer use-after-free bugs.
A break lets a GPU gather read unwritten or corrupted PLE rows, crashes the host process after stack unwinding, or exceeds the NVMe queue limit.
This target carries high concurrency risk across `engine/gfx1151/uma_ring.h`, `engine/model/flashnext/ple_host.h`, and `engine/engine.hip`.
Five actors share lock-free atomics, condition variables, and destructor teardown order.

[The Quint specification](pleHostUmaRing.qnt) models both the proposed host protocol (`fixed`) and the behavior at commit `3758776beaa3263efc5b846b213f52a6fff1b948` (`AT_SYNC`).
[The check record](fv.json) lists the covered files, exact line ranges, invariants, and model mutants.
Quint 0.33.1 defines each synchronous step.
TLC explores every reachable state inside the stated bounds and prints a shortest counterexample on each violation.

## Properties and mutants

All 14 safety checks in `fv.json` and all 3 temporal checks in [`temporal.py`](temporal.py) gave the expected result with one TLC worker at commit `3758776beaa3263efc5b846b213f52a6fff1b948`.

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
| `sync-ring` (safety) | 39,246 | 47 | Merged PR #599 UMA protocol, PR #589 `GatherPool::Run`, and `Start` guard hold (`6` invariants) |
| `sync-pause` | 222 | 7 | Violates `inflightReadBound` (Finding 1) |
| `sync-clear` | 41 | 10 | Violates `inflightReadBound` (Finding 2) |
| `fixed` (temporal) | 16,974 | 47 | `noDestructorOrHintDeadlock` holds |
| `sync` (temporal) | 39,246 | 47 | `noDestructorOrHintDeadlock` holds |
| `lost-wake` (temporal) | 12,246 | 25 | Violates `noDestructorOrHintDeadlock` (`closing = "stop"`, `h.pc = "wait"`) |

All 10 safety mutants in `fv.json` break their target invariants with zero survivors.
Those mutants are `mutant-skip-event`, `mutant-pre-599`, `mutant-pre-599-ready`, `mutant-overwrite-cas`, `mutant-unguarded-rows`, `mutant-no-join`, `mutant-double-start`, `mutant-unsigned`, `mutant-unlock-before-issue`, and `mutant-forget-sent`.

## Verified merged fixes

1. **PR #599 (`a09ddbd`, `engine/gfx1151/uma_ring.h`):** Added `UmaWaitPoll` (lines 59-73) and `UmaRingStatus::kError` (line 38). It also added a system-scope strong CAS on timeout (lines 130-132) and `__builtin_trap()` on non-zero error (line 138). `mutant-pre-599` (352 states, depth 8) and `mutant-pre-599-ready` (519 states, depth 9) violate `noCorruptPleConsumed`. `mutant-overwrite-cas` (554 states, depth 9) violates `casPreservesError`.
2. **PR #589 (`89c3a5c`, `engine/model/flashnext/ple_host.h`):** Updated `GatherPool::Run` (lines 117-134) and `RunPart` (lines 147-154) to serialize calls with `run_mu_` and catch exceptions. Each run waits for `pending_ == 0`, clears `job_`, and rethrows the first error afterward. In `sync-ring` (39,246 distinct states), `noHostBufferUaf` holds. Reverting PR #589 in `mutant-no-join` (12 states, depth 4) violates `noHostBufferUaf`. `replay.py --verify-join-on-throw` confirms live under ASan+UBSan and TSan that `GatherPool::Run` joins the worker before unwinding.

## Open findings in `engine/model/flashnext/ple_host.h`

Two concurrency findings remain in live code at commit `3758776beaa3263efc5b846b213f52a6fff1b948`.
TLC proves each finding, and the C++ harness reproduces each finding live on the unmodified headers.

### 1. `sync-pause`: `HintLimited` TOCTOU across `gathers_.load()` and `HintRow`

1. The hint thread enters `HintLimited` (`ple_host.h:545`) and loads `gathers_.load() == 0` (`ple_host.h:548`).
2. `FrontLoop` starts `Gather` and constructs `HintPause`, incrementing `gathers_` to `1` (`ple_host.h:329,416`).
3. The hint thread proceeds to `HintRow(rows[i])` (`ple_host.h:558`) and issues `madvise(..., MADV_WILLNEED)` while `gathers_ > 0`.

- **Harm:** Background read hints issue disk reads during an active foreground gather despite the `HintPause` contract (`ple_host.h:23-24,327`).
- **Live repro:** Conformance replay of `traces.itf.jsonl.gz` reproduces this conflict live on unmodified `PleHostTable::HintLimited` across 50 traces (including `witnessIssuedDuringPause`).
- **Proposed fix:** Serialize `HintPause` entry and exit with `HintLimited` pause checks, `HintRow`, and `DrainOneSent` under `pause_mu_` and `pause_cv_`. Wake `pause_cv_` on `hint_stop_` as well.

### 2. `sync-clear`: `HintLoop` drops unretired rows on empty queue

1. The hint thread issues `N = 2` rows in batch 1 (`sent.size() == 2`).
2. `HintLoop` reacquires `hint_mu_` and sees `hint_pos_ >= hints_.size()`. It calls `sent.clear()` (`ple_host.h:668`) without waiting for those `MADV_WILLNEED` reads to complete.
3. A second `Hint` batch arrives right away. `HintLimited` sees `sent.size() == 0 < 2` and issues 2 more `HintRow` calls, placing 4 unretired hints in flight (`> LIMIT = 2`).

- **Harm:** `ple_host.h:24-25` and `ple_host.h:668` clear `sent` at idle to avoid faulting evicted pages (and `drop_hints` at `ple_host.h:649` clears `sent` on OOM). Back-to-back empty-queue batches still exceed `inflight=N`, and repeated small batches can stack more than `2N` unretired hints.
- **Live repro:** Conformance replay reproduces `sent.clear()` followed by `out > 2` live on unmodified `PleHostTable::HintLoop` across 49 traces (including `witnessForgotten`).
- **Proposed fix:** Retain `sent` across empty queue transitions while `limit > 0`, and retire entries via `DrainOneSent` before issuing hints past `limit`. Clear `sent` only when switching to `limit == 0` or during teardown.

## Bounds and assumptions

- **Finite bounds:** The model uses 2 UMA ring slots (`SLOTS = 2`), 2 forward steps (`FORWARDS = 2`), and rollover window `-3..0` (`0xFFFFFFFD..0x00000000`). It also bounds `LIMIT = 2`, `PARTS = {0, 1}`, and `BATCHES = 2`.
- **Excluded scope:** Larger ring slot counts, multi-file segment splits, actual ROCm/HIP hardware memory fences, `buffer_gl0_inv` GPU cache invalidation, and OS page-cache eviction timing.
- **Platform rules:** The C++ conformance harness directly exercises C++20 release-acquire atomics, `std::atomic<int>::wait`/`notify_all`, `std::mutex`/`std::condition_variable`, and Linux `madvise` on Linux x86_64. The specification and host harness model GPU `__builtin_trap()` abort behavior and `hipEventSynchronize` stream ordering.

## Conformance replay and code mutants

[The ITF trace archive](traces.itf.jsonl.gz) stores 176 traces of `sync-ring` (160 random traces plus 16 witnesses, 8,767 states, up to 52 steps, seed `0x5eed`).
[`replay.py`](replay.py) builds [`replay_driver.cpp`](replay_driver.cpp) against unmodified `engine/gfx1151/uma_ring.h` and `engine/model/flashnext/ple_host.h` with `-fno-access-control -finstrument-functions -rdynamic`.
It also exercises `~PleHostTable()` directly while both `front_` and `hint_` threads are joinable (`ple_host.h:286-298`).

At commit `3758776beaa3263efc5b846b213f52a6fff1b948` on Linux x86_64:

- **ASan + UBSan replay:** 176 of 176 traces (8,767 states) pass, plus live `GatherPool::Run` join-on-throw verification (`--verify-join-on-throw`).
- **TSan replay:** 176 of 176 traces (8,767 states) pass with zero reported data races, plus live `GatherPool::Run` join-on-throw verification.
- **Real-header code mutants ([`code_mutants.py`](code_mutants.py)):** 17 of 17 mutants applied to private header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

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
| `ple-pool-no-join-on-throw` | `ple_host.h` | Revert `RunPart(job, 0)` to direct `job(0)` call in `GatherPool::Run` |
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
python3 tests/formal/ple-host-uma-ring/replay.py --sanitizer asan --verify-join-on-throw
python3 tests/formal/ple-host-uma-ring/replay.py --sanitizer tsan --verify-join-on-throw
python3 tests/formal/ple-host-uma-ring/code_mutants.py --jobs 4
```

`temporal.py` binds an unused local port and passes `--server-endpoint=localhost:<port>` to `quint verify` so concurrent sessions do not collide on port `8822`.
To regenerate the trace archive, run `node "$FV" traces "$record"`.
