# PLE host gather and UMA zero-copy ring

Parent: [Formal verification models](../README.md).

Host PLE prefetching and the zero-copy UMA ring must deliver exact checkpoint bytes to GPU kernels without data races, stale reads, or use-after-free bugs.
A defect lets a GPU gather read unwritten or corrupt PLE rows, crashes the host process after stack unwinding, or exceeds the NVMe queue limit.
This target covers high-risk concurrency across `engine/gfx1151/uma_ring.h`, `engine/model/flashnext/ple_host.h`, and `engine/engine.hip`.
Five actors share lock-free atomics, condition variables, and destructor teardown order.

[The Quint specification](pleHostUmaRing.qnt) models the host protocol at commit `d4130c290ff6f8881651b3c8cb9732e95fb86d5b` (`AT_SYNC` matches `fixed`).
[The check record](fv.json) lists the covered files, exact line ranges, invariants, and model mutants.
Quint 0.33.1 defines each synchronous step.
TLC explores every reachable state inside the stated bounds and prints a shortest counterexample on each violation.

## Properties and mutants

All 14 safety checks in `fv.json` and all 3 temporal checks in [`temporal.py`](temporal.py) gave the expected result with one TLC worker at commit `d4130c290ff6f8881651b3c8cb9732e95fb86d5b`.

| Property | Required behavior | Breaking mutant |
| --- | --- | --- |
| `noUmaSlotDataRace` | The GPU reads a slot only after publication and while no gather writes it. Host slot reuse waits for the prior slot event. | `mutant-skip-event` |
| `noCorruptPleConsumed` | The GPU gather never reads a slot after producer error (`0xDEAD0011`) or wait timeout (`0xDEAD0010`). | `mutant-pre-599`, `mutant-pre-599-ready` |
| `casPreservesError` | A timeout CAS never replaces a producer error that arrived first. | `mutant-overwrite-cas` |
| `noHostBufferUaf` | `FrontLoop` never reads freed `ple_host_rows_` or `uma_ple_ring_`. `GatherPool` workers never invoke an expired callback. | `mutant-unguarded-rows`, `mutant-no-join` |
| `singleFrontJob` | `PleHostTable::Start` rejects a second call while `front_job_` is active. | `mutant-double-start` |
| `inflightReadBound` | Under `limit = N > 0`, `HintRow` and `DrainOneSent` never execute while `HintPause` is active, and unretired hints never exceed `N`. | `mutant-sync-pause`, `mutant-sync-clear`, `mutant-unlock-before-issue`, `mutant-forget-sent` |
| `wrapSafeSequence` | `UmaSeqReached` preserves ordering across `uint32_t` rollover (`0xFFFFFFFF` to `0x00000000`). | `mutant-unsigned` |
| `noDestructorOrHintDeadlock` | Under weak fairness, every active gather ends and destructor teardown joins `front_`, `hint_`, and `pool_` without deadlock. | `lost-wake` (`temporal.py`) |

## TLC check results

| Check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `fixed` (safety) | 16,758 | 47 | All 7 safety invariants hold |
| `sync-ring` (safety) | 16,758 | 47 | All 7 safety invariants hold (`AT_SYNC` matches `fixed`) |
| `fixed` (temporal) | 16,758 | 47 | `noDestructorOrHintDeadlock` holds |
| `sync` (temporal) | 16,758 | 47 | `noDestructorOrHintDeadlock` holds |
| `lost-wake` (temporal) | 16,470 | - | Violates `noDestructorOrHintDeadlock` (`closing = "stop"`, `h.pc = "wait"`) |

All 12 safety mutants in `fv.json` break their target invariants with zero survivors:

- `mutant-sync-pause` (222 states, depth 7) violates `inflightReadBound`.
- `mutant-sync-clear` (41 states, depth 10) violates `inflightReadBound`.
- `mutant-skip-event` (4 states, depth 2) violates `noUmaSlotDataRace`.
- `mutant-pre-599` (352 states, depth 8) violates `noCorruptPleConsumed`.
- `mutant-pre-599-ready` (519 states, depth 9) violates `noCorruptPleConsumed`.
- `mutant-overwrite-cas` (554 states, depth 9) violates `casPreservesError`.
- `mutant-unguarded-rows` (40 states, depth 5) violates `noHostBufferUaf`.
- `mutant-no-join` (12 states, depth 4) violates `noHostBufferUaf`.
- `mutant-double-start` (14 states, depth 4) violates `singleFrontJob`.
- `mutant-unsigned` (2,891 states, depth 15) violates `wrapSafeSequence`.
- `mutant-unlock-before-issue` (222 states, depth 7) violates `inflightReadBound`.
- `mutant-forget-sent` (884 states, depth 10) violates `inflightReadBound`.

## Verified fixes

1. **PR #599 (`a09ddbd`, `engine/gfx1151/uma_ring.h`):** Added `UmaWaitPoll` (lines 59-73) and `UmaRingStatus::kError` (line 38). It also added a system-scope strong CAS on timeout (lines 130-132) and `__builtin_trap()` on non-zero error (line 138). `mutant-pre-599` and `mutant-pre-599-ready` violate `noCorruptPleConsumed`. `mutant-overwrite-cas` violates `casPreservesError`.
2. **PR #589 (`89c3a5c`, `engine/model/flashnext/ple_host.h`):** Updated `GatherPool::Run` (lines 117-135) and `RunPart` (lines 148-155) to serialize calls with `run_mu_` and catch exceptions. Each run waits for `pending_ == 0`, clears `job_`, and rethrows the first error afterward. Reverting PR #589 in `mutant-no-join` violates `noHostBufferUaf`. `replay.py --verify-join-on-throw` confirms live under ASan+UBSan and TSan that `GatherPool::Run` joins the worker before unwinding.
3. **Commit `d4130c2` (`engine/model/flashnext/ple_host.h`):** Fixed both prior `inflightReadBound` defects in the host hint protocol.
   - **Pause serialization:** `HintPause` (lines 323-336) and `HintLimited` (lines 562-579) now serialize pause checks, `DrainOneSent` (lines 553-560), and `HintRow` under `pause_mu_` and `pause_cv_`. `HintLimited` reserves the row in `sent` before issuing `HintRow`. `StopHints` (lines 542-551) sets `hint_stop_` under `pause_mu_` and notifies both `pause_cv_` and `hint_wake_` without nested locks.
   - **Retained sent queue across idle:** `HintLoop` (lines 678-694) keeps `sent` across empty queue transitions while `limit > 0`. It clears `sent` only when `limit == 0`, in `drop_hints` on OOM or error, or at thread exit. A later batch with a smaller limit drains oldest rows until `sent.size() < limit`.
   - **Regression checks:** `sync-ring` proves all 7 safety invariants across 16,758 distinct states. `mutant-sync-pause`, `mutant-sync-clear`, `mutant-unlock-before-issue`, and `mutant-forget-sent` all violate `inflightReadBound`.

## Bounds and assumptions

- **Finite bounds:** The model uses 2 UMA ring slots (`SLOTS = 2`), 2 forward steps (`FORWARDS = 2`), and rollover window `-3..0` (`0xFFFFFFFD..0x00000000`). It also bounds `LIMIT = 2`, `PARTS = {0, 1}`, and `BATCHES = 2`.
- **Excluded scope:** Larger ring slot counts, multi-file segment splits, actual ROCm/HIP hardware memory fences, `buffer_gl0_inv` GPU cache invalidation, and OS page-cache eviction timing.
- **Platform rules:** The C++ conformance harness directly exercises C++20 release-acquire atomics, `std::mutex`, `std::condition_variable`, and Linux `madvise` on Linux x86_64. The specification and host harness model GPU `__builtin_trap()` abort behavior and `hipEventSynchronize` stream ordering.

## Conformance replay and code mutants

[The ITF trace archive](traces.itf.jsonl.gz) stores 176 traces of `sync-ring` (160 random traces plus 16 witnesses, 8,816 states, up to 52 steps, seed `0x5eed`).
[`replay.py`](replay.py) builds [`replay_driver.cpp`](replay_driver.cpp) against unmodified `engine/gfx1151/uma_ring.h` and `engine/model/flashnext/ple_host.h` with `-fno-access-control -finstrument-functions -rdynamic`.
It also exercises `~PleHostTable()` directly while both `front_` and `hint_` threads are joinable (`ple_host.h:286-295`), and tests `StopHints()` while `HintLimited` waits on `pause_cv_` under an active `HintPause`.

At commit `d4130c290ff6f8881651b3c8cb9732e95fb86d5b` on Linux x86_64:

- **ASan + UBSan replay:** 176 of 176 traces (8,816 states, 0 pause conflicts, 0 over-limit queues) pass, plus live `GatherPool::Run` join-on-throw verification (`--verify-join-on-throw`).
- **TSan replay:** 176 of 176 traces (8,816 states, 0 pause conflicts, 0 over-limit queues) pass with zero reported data races, plus live `GatherPool::Run` join-on-throw verification.
- **Real-header code mutants ([`code_mutants.py`](code_mutants.py)):** 23 of 23 mutants applied to private header copies fail replay with explicit `MISMATCH` errors (exit code `42`).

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
| `ple-pause-no-notify` | `ple_host.h` | Skip `pause_cv_.notify_all()` in `~HintPause` |
| `ple-drain-skip-wait` | `ple_host.h` | Skip `front_finished_.wait` in `Drain` |
| `ple-pool-no-wait` | `ple_host.h` | Skip `done_.wait` in `GatherPool::Run` |
| `ple-pool-no-join-on-throw` | `ple_host.h` | Revert `RunPart(job, 0)` to direct `job(0)` call in `GatherPool::Run` |
| `ple-hint-skip-stop` | `ple_host.h` | Remove `if (hint_stop_) return;` in `HintLimited` |
| `ple-hint-skip-pause-check` | `ple_host.h` | Disable `gathers_.load()` pause check in `HintLimited` |
| `ple-hint-unlock-issue` | `ple_host.h` | Unlock `pause_mu_` before `HintRow` in `HintLimited` |
| `ple-hint-unlock-drain` | `ple_host.h` | Unlock `pause_mu_` before `DrainOneSent` in `HintLimited` |
| `ple-hint-clear-idle` | `ple_host.h` | Clear `sent` on empty queue in `HintLoop` |
| `ple-hint-pop-newest` | `ple_host.h` | Pop newest entry (`pop_back`) instead of oldest (`pop_front`) in `DrainOneSent` |
| `ple-hint-no-reservation` | `ple_host.h` | Skip `sent.push_back(rows[i])` before `HintRow` in `HintLimited` |
| `ple-stop-no-pause-wake` | `ple_host.h` | Skip `pause_cv_.notify_all()` in `StopHints` |
| `ple-pause-ignore-stop` | `ple_host.h` | Omit `hint_stop_` from `pause_cv_.wait` predicate in `HintLimited` |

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
