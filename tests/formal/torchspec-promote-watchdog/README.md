# TorchSpec draft promotion and the 50-turn watchdog

Parent: [Formal verification models](../README.md).

## Promise and harm

A candidate must pass the offline, exactness, and serving gates before it replaces a verified draft.
The watchdog must measure the first 50 eligible live turns of a fresh invocation against the prior draft.
A drop above 0.15 must restore that draft.

A failure can leave a rejected draft in service, accept a regression, or cause repeated restarts.
Pointer validation alone misses those cases. Testing the acceptance formula alone misses them too.
A process can stop between renames, and a WAL join can change the first 50 completions.
[Quint 0.33.1](torchspecPromoteWatchdog.qnt) models those events separately. TLC checks every reachable order within the bounds below.

## Current verification at the sync commit

The [check record](fv.json) names the current verified revision in `syncCommit`.
The `at-sync` check models the fixed Python implementation under `tools/spec_train/`.
A is the previous verified draft. B and C are successive candidates.

With one worker, TLC checked 2,660 distinct states to depth 23. All 19 safety invariants held at `at-sync`.
Each of the 41 `mutant-*` checks violated its target invariant. Together they covered all 19 properties.

[The temporal checks](temporal.py) use weak fairness of `work`.
Under `completes`, the caller reaches a refusal, a pre-journal exit, or a final verdict and repeat poll.
This requires an available caller, advancing time, enough completed turns, and eventual service availability.

| Temporal check (`temporal.py`) | Distinct states | Result |
| --- | ---: | --- |
| `at-sync` | 2,660 | Satisfies `completes` |
| `operator-return` | 2,689 | Satisfies `completes` with the old stop guard and operator return |
| `lost-resume` | 1,051 | Violates `completes` with a stuttering trace at `resume` |
| `permanent-stop` | 2,662 | Violates `completes` with a stuttering trace at `parked` |

## Safety properties and controls

The [check record](fv.json) lists the active invariants and `mutant-*` checks for the sync commit.
Each name in the right column takes the prefix `mutant-` in [fv.json](fv.json).
Each mutation breaks its target invariant in TLC.
The [Python mutant runner](code_mutants.py) applies the matching edit to an isolated in-memory copy of `tools/spec_train/`.

| Invariant | Required behavior | Mutants |
| --- | --- | --- |
| `gateClosed` | Refuse invalid evidence, bad pointers, changed payloads, or a short baseline. Separate invariants below cover temperature and baseline provenance. | gain, nonce, digest, parity, kl, wave, al, confidence, speed, tail, snapshot, path, sha, copy, short, kiln-profile |
| `numericTemperature` | Reject non-numeric JSON values such as `false` for greedy parity temperature. | temperature |
| `stableBaseline` | Refuse a baseline when an unsettled WAL row can still join into its window. | baseline |
| `baselineOwner` | Measure the baseline only from turns that started under the current active draft. | prior-run |
| `writeAhead` | Save the previous pointer and journal before publishing the candidate. | journal |
| `freshInvocation` | Require a different active invocation before observation. | old-id |
| `guarded` | Reject competing promotions, stale handles, superseded pointers, and damaged recovery data. | run |
| `liveWindow` | Require 50 settled turns, a stable unit, and a drop of at most 0.15 from the recorded baseline. | pending, settle, restart, drop |
| `checkEarly` | Check the invocation even with partial or pending data. | early, unsettled |
| `exactBoundary` | Accept a drop of exactly 0.15 on a healthy unit. | boundary |
| `waitBound` | Roll back at 300 seconds if a pending join still blocks a verdict. | deadline |
| `protectArm` | Recover if publication of `watching` fails after reload. | arm |
| `restored` | Restore A. Confirm readiness or a clean stop before the final verdict. | restore, readiness, stale-stop |
| `noWake` | Do not force a reload after a clean stop while the unit stays off. | wake, manual-stop |
| `stopRace` | Recheck the live unit after restoring A so a restarted service cannot keep serving B. | restart-race |
| `noThrash` | Do not repeat a successful rollback switch after a process exit. | crash |
| `lostOnce` | Do not repeat a successful rollback switch after a confirmation timeout. | lost-reply |
| `stopProgress` | Complete rollback without waking a cleanly stopped profile during activation. | stopped |
| `finalStable` | Return the final verdict without changing the pointer. | final |

## Fixes and controls for the seven findings

At historical baseline `50afecd`, seven defects broke the stronger invariants in both TLC and Python.
The revision at `syncCommit` in [fv.json](fv.json) fixes all seven defects.
Each fix has a `mutant-*` check in [fv.json](fv.json) and a paired code mutant in [code_mutants.py](code_mutants.py).
Each fix also has a contract probe in [repro.py](repro.py) that exits 0.
The probes use real files and SQLite WAL, with synthetic counters, unit observations, and reload commands.
All line numbers below refer to `tools/spec_train/`.

1. **Numeric parity evidence** (`numericTemperature`, `serving.py:72-92`, `mutant-temperature`, `repro.py temperature`).
   At `50afecd`, Python treated JSON `false` as equal to zero, so `check_parity` accepted `temperature: false`.
   `check_parity` now checks `type(result.get('temperature')) in (int, float)` before comparing with zero (`serving.py:77-78`).
   `mutant-temperature` removes that type check.
   `repro.py temperature` verifies that `check_parity` raises `ValueError` on JSON `false`.
2. **Settled baseline** (`stableBaseline`, `watchdog.py:79-121`, `mutant-baseline`, `repro.py baseline`).
   At `50afecd`, the baseline query used no cutoff and no pending-row check.
   With 50 rows of 6 hits per 20 rounds (AL 1.300) and one pending 60-hit row, a late join raised the baseline to 1.354.
   The watchdog then accepted 1.150, a drop of 0.204.
   Baseline `window` now freezes `cutoff = time.time() - SETTLE_SECONDS` (10 seconds) and filters `ts_end <= cutoff`.
   It runs `_settled` inside the same WAL read transaction (`BEGIN`).
   A pending join that can change the selected turns blocks publication.
   `mutant-baseline` disables the baseline `_settled` check.
   `repro.py baseline` verifies refusal before settlement, then baseline 1.354 and rollback at 1.150 after settlement.
3. **Baseline ownership** (`baselineOwner`, `watchdog.py:129-158,247`, `mutant-prior-run`, `repro.py prior`).
   At `50afecd`, the baseline query read the newest 50 turns regardless of draft run.
   After rolling back B at 1.10 from A at 1.30, an immediate promotion of C used B's 1.10 baseline and accepted C at 1.05.
   `_baseline_since` now reads the prior final journal and verifies that `previous` matches the prior verdict.
   It restricts baseline rows to `ts_start >= baseline_since`.
   It uses `since` after acceptance, `restored_at` written on rollback (`watchdog.py:247`), or `0` right after `init`.
   If an older `rolled_back` journal omits `restored_at`, `_baseline_since` writes `restored_at = time.time()` once so promotion waits for 50 new turns.
   `mutant-prior-run` replaces `_baseline_since(store, previous)` with `0`.
   `repro.py prior` verifies refusal after B's rollback, then baseline 1.30 after 50 turns on A and rollback of C at 1.05.
4. **Service identity after stop** (`stopRace`, `watchdog.py:180-249`, `mutant-restart-race`, `repro.py restart`).
   At `50afecd`, `_restore` skipped reload whenever `watch.json` had `stopped=True`.
   When B stopped and recovery exited after publishing `rolling_back`, the service could start before the rename to A.
   A resumed `poll` then wrote `rolled_back` with pointer A while B still ran.
   `_restore` now publishes `active.json` with A first and then calls `_reload_previous`.
   `_reload_previous` queries the live unit after the rename and checks `_clean_stop`.
   If the service restarted before the rename, `_reload_previous` reloads A and waits for a fresh active invocation.
   `mutant-restart-race` restores the `state['stopped']` shortcut.
   `repro.py restart` interrupts `poll` at `rolling_back`, starts the service before the rename, resumes `poll`, and verifies pointer A matches the served draft.
5. **Process exit after rollback reload** (`noThrash`, `watchdog.py:207-249`, `mutant-crash`, `repro.py duplicate`).
   At `50afecd`, a process exit after a successful rollback reload and before publishing `rolled_back` made the resumed `poll` repeat the switch (B, A, A).
   After restoring `active.json` to A and before calling `reload_draft`, `_reload_previous` now writes `rollback_from` to `watch.json`.
   That field records the unit's `InvocationID` before the rollback switch.
   On resume, `_restore` verifies `active == previous`, `status == 'rolling_back'`, and the 32-hex or empty format of `rollback_from`.
   If the unit is `active` with an `InvocationID` different from `rollback_from`, every post-rename `ExecStart` resolved A (`engines/draft.py:66-92`).
   For a configured Kiln state file, the watchdog also requires `ready` for this profile before it skips a second switch.
   `mutant-crash` omits writing `rollback_from` to `watch.json`.
   `repro.py duplicate` exits before publishing `rolled_back`, resumes `poll`, and verifies the switch sequence `['b', 'a']`.
6. **Lost confirmation after rollback reload** (`lostOnce`, `watchdog.py:67-76,207-227`, `mutant-lost-reply`, `repro.py lost`).
   At `50afecd`, a `_new_invocation` failure after a successful rollback switch made `_retry` repeat the switch (B, A, A).
   Because `_reload_previous` writes `rollback_from` before `reload_draft`, the next retry compares the live unit with `rollback_from`.
   Once systemd reports a new active ID and Kiln confirms readiness, recovery skips the second switch.
   `mutant-lost-reply` disables the `rollback_from` check on retry.
   `repro.py lost` times out `_new_invocation` once after rollback and verifies the switch sequence `['b', 'a']`.
7. **Stopped activation** (`stopProgress`, `watchdog.py:36-55,148-249`, `gate.py:91-92`, `mutant-stopped`, `repro.py cancelled`, `repro.py stopped`).
   At `50afecd`, an operator stop during activation caused an immediate cancelled failure or a 600-second timeout with an inactive unit.
   Because `state['stopped']` was false, activation and two polls made nine refused reload calls and left `watch.json` in `rolling_back`.
   `invocation` now queries `ActiveState`, `InvocationID`, `Job`, and `Result`.
   For an `inactive` unit, a non-empty `Job` raises `BlockingIOError`, a missing `Result` raises `ValueError`, and a non-`success` `Result` maps to `failed`.
   The CLI checks Kiln's `state_file` before publication. Supply `--kiln-state` for a custom path.
   The default path is `~/.local/state/kiln/active.json`. The record must identify this profile as ready.
   Recovery checks the unit again after the pointer change. A clean stop during live observation takes priority over Kiln's later failure notice.
   A failed startup can also leave the unit inactive. In that case, Kiln's failure record for this profile permits a recovery reload.
   Recovery keeps the journal open during a transition or if Kiln reports a failure without a profile.
   A confirmed stop permits the final verdict without a reload. This includes a failed unit after a switch to another profile.
   Use `kiln stop` during recovery. A direct systemd stop after dispatch can resemble a failed startup.
   `mutant-stopped` gates `_clean_stop` on `state['stopped']`.
   `repro.py cancelled` and `repro.py stopped` verify `rolled_back`, pointer A, switch list `['b']`, and an inactive service.

## Historical results at `50afecd`

The results below come from the pre-fix baseline at commit `50afecd` (recorded in commit `41b3fbc`).
They preserve the original counterexample evidence and do not describe the current `syncCommit` in [fv.json](fv.json).
At `50afecd`, `at-sync` checked only 12 common invariants, `fixed` changed assumptions in the model only, and nine `sync-*` checks exposed the seven defects.

| Historical one-worker TLC check (`50afecd`) | Distinct states | Depth | Historical result |
| --- | ---: | ---: | --- |
| `at-sync` (12 common invariants) | 3,780 | 22 | The 12 common invariants held |
| `fixed` (model-only variant) | 1,804 | 21 | All 19 invariants held |
| `sync-temperature` | 8 | 2 | Non-numeric temperature passed |
| `sync-baseline` | 220 | 9 | A late join changed the baseline |
| `sync-prior-run` | 254 | 9 | A rejected draft supplied the baseline |
| `sync-restart-race` | 954 | 13 | The pointer and running draft differed |
| `sync-duplicate`, `sync-lost-reply` | 402 each | 11 | A successful switch repeated after a lost confirmation |
| `sync-crash` | 807 | 13 | A successful switch repeated after a process exit |
| `sync-stopped` | 173 | 9 | An immediate cancellation left recovery pending |
| `sync-stop-timeout` | 306 | 10 | A refused switch left recovery pending |

At `50afecd`, TLC stopped at the first counterexample for each negative check.
The general `noThrash` check (`sync-duplicate`) and the specific `lostOnce` check (`sync-lost-reply`) reached the same short path.
The separate `noDuplicate` check (`sync-crash`) isolated the crash path. Two checks (`sync-stopped`, `sync-stop-timeout`) covered a stopped profile.

At `50afecd`, the archived trace set held 256 random traces and 35 witnesses (SHA-256 `185b074ba2a3e66ed48a4cb63a3b60b61fcee3b75c89e8a8ac316414947ff3fe`).
Replay checked 6,811 states, including 5,209 idle steps, and detected 30 safety mutants plus `lost-resume`.
All 31 original controls and one equivalent edit passed. At `50afecd`, each `repro.py` command ended with an assertion failure.

## Scope, Kiln contract, and model limits

- **Store and failure bounds** (`drafts.py:51-121`, `files.py:12-70`): one initialized profile and one writer under `Drafts.lock()`.
  Each file replacement is atomic. The whole sequence is not.
  Initialization assumes that the existing profile history belongs to the known-good export.
  Later windows use the journal timestamps and assume a common clock and one telemetry store for that profile.
  The model permits one process exit or one exhausted retry sequence, three rollback attempts per poll, and one lost confirmation after the switch.
  The `fence` transition models writing `rollback_from` after restoring `active.json` and before `reload_draft`.
  It covers crashes before the fence, between `fence` and `reload` (`noFenceCut`), and after `reloaded` (`noCrashReceipt`).
- **Gate bounds** (`gate.py:28-72,91-92`, `offline.py:161-190`, `serving.py:46-178`): one failed predicate at a time under the profile lock.
  Gate 1 requires a gain of at least 0.05 and 55 to 100 distinct held-out prompts.
  Gate 2 checks runner identity, numeric zero temperature, greedy hashes, draft activity, and zero KL divergence.
  Gate 3 checks paired ABBA waves, AL gain, positive lower 95% confidence limit, at least 1% throughput gain, and at most 5% p95 regression.
  The model uses representative integer values, not a floating-point proof.
- **Watchdog bounds** (`watchdog.py:36-121,129-288`): unchanged observations collapse to deadline cases at 600 seconds (`_new_invocation` at `watchdog.py:67-76`).
  Systemd must report a fresh active `InvocationID`. A restart, stop, or failure can occur with partial or pending counters.
  The samples cover 49 and 50 completions, ages 9 and 10 seconds, and settling waits of 299 and 300 seconds.
  Acceptance length is `1 + sum(accepted) / sum(rounds)`. An early 100-round turn can replace the last 20-round turn after a WAL join.
- **Replay harness** ([fixtures.py](fixtures.py), [replay.py](replay.py)): fixtures supply exports, partitions, scores, clock readings, and subprocess responses.
  The CPU harness loads `screen` and `check_gain` from `offline.py` via AST without importing the PyTorch stack.
  Inside the isolated replay package, `os.fsync` is a no-op and SQLite uses `PRAGMA synchronous=OFF`.
  That keeps disk-backed CI runs fast while keeping real opens, locks, atomic renames, and WAL snapshots.
  `Mismatch` inherits from `BaseException` so `except Exception` in `activate()` cannot hide a conformance failure.
  Replay compares durable state at each cut, including pointers, journal, `rollback_from`, `restored_at`, IDs, counters, verdicts, and switch effects.
  Idle steps preserve the previous snapshot.
- **Platform probes** ([check_platform.py](check_platform.py)): run directly against `tools.spec_train` with real `fsync`.
  They verify [flock](https://man7.org/linux/man-pages/man2/flock.2.html), [rename](https://man7.org/linux/man-pages/man2/rename.2.html), `0o600` modes, and [WAL snapshots](https://sqlite.org/isolation.html) for both live and baseline windows.
  An optional `--unit` check reads an active user service to verify the systemd response format.
- **External Kiln contract (Kiln at `ca42be2`)**:
  `engines/draft.py:66-92` resolves `active.json` and verifies its SHA-256 on every `ExecStart`, including boot and automatic restart.
  The `rollback_from` fence relies on that rule.
  `engines/manager.py:1535-1586` checks profile ownership (`READY` or `FAILED`), acquires an exclusive `AdmissionHold`, and drains gateway traffic.
  It allows recovery of a crashed or `FAILED` unit and invokes `switch`.
  `engines/manager.py:1129-1140` (`_fail_start`) stops the unit after a failed readiness probe.
  Systemd can then report `ActiveState=inactive` and `Result=success` while Kiln's `state_file` (`engines/state.py:21-22,126-185`) records `state='failed'` for that profile.
  Kiln can also report a failure after a manual stop (`engines/manager.py:1219-1252`).
  The model distinguishes this case from a failure during activation.
  The `switchError` action covers failed startup, operator cancellation during shutdown, and a drain failure without a profile.
  The `inFlight` action covers a process exit after startup but before Kiln confirms readiness.
  A failed readiness probe permits another attempt. Only successful reloads count toward the duplicate limit.
  The watchdog clears an earlier stop flag when it saves the pre-switch invocation.
  The `defer` and `settleKiln` actions require a later observation or operator action before recovery can finish.
  Older journals without a state path use systemd observations only.
  `dash/app.py:1565-1581` and `cli.py:70-119` enforce the 600-second readiness check and return status 409 on cancellation or refusal.
  `collect/ingest.py:875-915` settles unmatched `gateway` and `engine_pending` rows after 8 seconds (`SETTLE_S`) with retries.
- **Limits of the model**:
  Kiln `switch --reload-draft` accepts no run-ID idempotency key.
  Crucible's `rollback_from` fence stops duplicate rollback switches when systemd already exposes the new active `InvocationID` at retry or resume time.
  If a process exits or times out before systemd assigns the new active `InvocationID`, the first switch can still be starting.
  Recovery waits while Kiln reports a pending switch. During admission, Kiln must reject overlapping requests before the new state becomes visible.
  Full cross-process idempotency during an in-flight switch requires a Kiln-side switch key.
  The model assumes these Kiln outcomes and excludes live service operation, GPU work, arbitrary traffic, and multi-host clock skew.
  It also excludes power loss, unmodeled filesystem corruption, and concurrent uncooperative writers.

## Reproduce

Install the CPU test dependencies and Node.js 22 or later.
Set `FV` to the path of the formal verification script, `fv.mjs`.
Start the TorchSpec checks at the repository root.

```sh
suite=tests/formal/torchspec-promote-watchdog
record="$suite/fv.json"
node "$FV" setup
export PATH="${XDG_CACHE_HOME:-$HOME/.cache}/pi-formal-verification/quint-0.33.1/node_modules/.bin:$PATH"
quint typecheck "$suite/torchspecPromoteWatchdog.qnt"
node "$FV" check "$record" --workers 1
node "$FV" check "$record" --only mutant-crash --trace
python3 -I "$suite/temporal.py"
node "$FV" traces "$record"
chmod 0644 "$suite/traces.itf.jsonl.gz"
node "$FV" drift "$record"
python3 -m pytest -q tests/test_torchspec_promote_watchdog_conformance.py
python3 -I "$suite/code_mutants.py"
python3 -I "$suite/check_platform.py"
```

[The ITF archive](traces.itf.jsonl.gz) contains 256 random traces and 47 witnesses with seed `0x5eed`.
Its SHA-256 digest is `849c87e2a89b720aee3291fdef2935e864b2c64dad4d0faee8df931c003a4956`.
Replay checked 6,960 states, including 5,287 idle steps. It detected all 42 code mutants.
The 42 original controls and one equivalent edit passed.
The step limit in [fv.json](fv.json) applies only to trace generation.
The [conformance test](../../test_torchspec_promote_watchdog_conformance.py) replays every trace in [the ITF archive](traces.itf.jsonl.gz) against the isolated Python modules.
[code_mutants.py](code_mutants.py) checks every paired safety mutant in [fv.json](fv.json) and `lost-resume` from [temporal.py](temporal.py).
Only an observable `Mismatch` counts as a detection. A load error or another exception fails the check.

Run the eight contract probes separately.
Each probe exits 0 at the sync commit in [fv.json](fv.json).
The `temperature` probe imports `tools.spec_train.serving` and needs the optional PyTorch dependencies.

```sh
python3 -I "$suite/repro.py" temperature
python3 -I "$suite/repro.py" baseline
python3 -I "$suite/repro.py" prior
python3 -I "$suite/repro.py" restart
python3 -I "$suite/repro.py" duplicate
python3 -I "$suite/repro.py" lost
python3 -I "$suite/repro.py" cancelled
python3 -I "$suite/repro.py" stopped
```

Run the unit tests for the watchdog and gate fixes separately.
`tests/test_spec_train_gate.py` skips when PyTorch is absent.

```sh
python3 -m pytest -q tests/test_spec_train_watchdog.py tests/test_spec_train_gate.py
```
