# TorchSpec draft promotion and the 50-turn watchdog

Parent: [Formal verification models](../README.md).

## Promise and harm

A candidate must pass the offline, exactness and serving gates before it can replace a verified draft.
The watchdog must measure the first 50 eligible live turns of a fresh invocation against the prior draft.
A drop above 0.15 must restore that draft.

A failure can leave a rejected draft in service, accept a regression, or cause repeated restarts.
Pointer validation alone misses those cases. So does testing the acceptance formula alone.
A process can stop between renames, and a WAL join can change the first 50 completions.
[Quint 0.33.1](torchspecPromoteWatchdog.qnt) represents those events separately. TLC checks every reachable order within the bounds below.

## Results at `50afecd`

The [check record](fv.json) covers commit `50afecd`. The default model uses the Python behavior at that commit.
The `fixed` variant changes assumptions in the model only. A is the original draft. B and C are successive candidates.

| One-worker TLC check | Distinct states | Depth | Result |
| --- | ---: | ---: | --- |
| `at-sync` | 3,780 | 22 | The 12 common invariants hold |
| `fixed` | 1,804 | 21 | All 19 invariants hold |
| `sync-temperature` | 8 | 2 | Non-numeric temperature passes |
| `sync-baseline` | 220 | 9 | A late join changes the baseline |
| `sync-prior-run` | 254 | 9 | A rejected draft supplies the baseline |
| `sync-restart-race` | 954 | 13 | The pointer and running draft differ |
| `sync-duplicate`, `sync-lost-reply` | 402 each | 11 | A successful switch repeats after a lost confirmation |
| `sync-crash` | 807 | 13 | A successful switch repeats after a process exit |
| `sync-stopped` | 173 | 9 | An immediate cancellation leaves recovery pending |
| `sync-stop-timeout` | 306 | 10 | A refused switch leaves recovery pending |

TLC stops at the first counterexample for each negative check. The nine negative checks expose seven failures.
The general `noThrash` check and the specific `lostOnce` check reach the same short path.
The separate `noDuplicate` check isolates the crash path. Two checks cover a stopped profile.

[The temporal checks](temporal.py) use weak fairness of `work`.
Both models satisfy `completes`: the caller reaches a refusal, a pre-journal exit, or a final verdict and repeat poll.
This requires an available caller, advancing time, enough completed turns and eventual service availability.
Disabling recovery leaves a stuttering trace at `resume`. A permanent stop leaves one at `parked`, even with fair polling.

## Safety properties and controls

Each name in the right column has the prefix `mutant-`. Each change breaks its target property in TLC.
The [Python runner](code_mutants.py) applies the matching change to an isolated in-memory copy of the source.

| Invariant | Required behavior | Mutants |
| --- | --- | --- |
| `gateClosed` | Refuse invalid evidence, bad pointers, changed payloads, or a short baseline. The separate checks below cover temperature and baseline provenance. | gain, nonce, digest, parity, kl, wave, al, confidence, speed, tail, snapshot, path, sha, copy, short |
| `writeAhead` | Save the previous pointer and journal before publishing the candidate. | journal |
| `freshInvocation` | Require a different active invocation before observation. | old-id |
| `guarded` | Reject competing promotions, stale handles, superseded pointers and damaged recovery data. | run |
| `liveWindow` | Require 50 settled turns, a stable unit, and a drop of at most 0.15 from the recorded baseline. | pending, settle, restart, drop |
| `checkEarly` | Check the invocation even with partial or pending data. | early, unsettled |
| `exactBoundary` | Accept a drop of exactly 0.15 on a healthy unit. | boundary |
| `waitBound` | Roll back at 300 seconds if the join still blocks a verdict. | deadline |
| `protectArm` | Recover if publication of `watching` fails after reload. | arm |
| `restored` | Restore A and retry a pending reload even when the pointer already names A. | restore |
| `noWake` | Do not force a reload after a clean stop while the unit stays off. | wake |
| `finalStable` | Return the final verdict without changing the pointer. | final |

The seven stronger properties below fail on unmodified Python. Those failures serve as their negative controls.

## Python reproductions and proposed fixes

[repro.py](repro.py) checks the stronger contracts. Each command below ends with an assertion failure at the sync commit.
The probes use real files and SQLite WAL, with synthetic counters, unit observations and reload commands.
All line numbers below refer to `tools/spec_train/`.

1. **Numeric parity evidence** (`numericTemperature`, `serving.py:72-91`). Decode a report with valid arms and JSON `false` for temperature.
   Call `check_parity`. Python treats `False` as equal to zero, so the report passes. Require a numeric type before comparing the value.
2. **Settled reference** (`stableBaseline`, `watchdog.py:84-110,126`). Insert 50 rows with 6 hits per 20 rounds and one pending row with 60 hits.
   Activate B. Resolve the pending row to `direct`. Supply 50 live turns with 3 hits each.
   The reference rises from 1.300 to 1.354. The watchdog accepts 1.150, a drop of 0.204. Require a settled baseline with its own cutoff and pending-row query.
3. **Baseline ownership** (`baselineOwner`, `watchdog.py:95-100`). Start with A at 1.30. Roll back B at 1.10.
   Immediately promote C and supply 50 turns at 1.05. The watchdog uses B's 1.10 and accepts C.
   Require 50 turns attributable to the active draft. The model seeds the second promotion. The probe executes both.
4. **Service identity** (`stopRace`, `watchdog.py:161-169,192-195`). Stop B and interrupt recovery after publishing `rolling_back`.
   Start the service before the pointer rename. Resume the poll. It reports `rolled_back` with pointer A while B still runs.
   Coordinate startup with pointer replacement. Recheck the running draft before completion and reload A if necessary.
5. **Process exit** (`noThrash`, `watchdog.py:161-169,181-182`). Fail activation after the swap. Restore A.
   Exit after the successful reload but before publishing `rolled_back`. Resume the poll. The command sequence is B, A, A.
6. **Lost confirmation** (`lostOnce`, `watchdog.py:51-57,148-152`). Trigger rollback. Let the switch succeed and fail the invocation check.
   The retry repeats the switch: B, A, A. For both duplicate paths, the proposed provider records the effect by run ID before returning.
   A local receipt written after the command still leaves a crash interval.
7. **Stopped activation** (`stopProgress`, `watchdog.py:139-145,166-167`). Stop the service during activation. Refuse reload while it stays off.
   A cancelled command fails immediately. A successful command can instead reach the 600-second deadline with the unit inactive.
   In both cases, activation and two more polls make nine refused calls. The journal still shows `rolling_back`.
   Confirm the operator stop and restore the pointer without waking the service. Distinguish a clean stop from a failed service.

## Scope and bounds

- `drafts.py:51-121` and `files.py:12-70`: one initialized profile and one writer. Each file replacement is atomic, not the three files together.
  The model permits one process exit or one exhausted retry sequence. Each rollback permits three calls per poll. One confirmation can fail after the switch.
- `gate.py:27-71`, `offline.py:161-190` and `serving.py:46-177`: one failed predicate at a time under the profile lock.
  Gate 1 needs a gain of 0.05 and 55 to 100 distinct prompts. Gate 2 checks runner identity, greedy hashes, activity and zero KL.
  Gate 3 checks paired ABBA waves, gain, positive lower confidence limit, throughput and p95. The model uses representative values, not a numerical proof.
- `watchdog.py:36-110,118-209`: unchanged observations collapse to deadline cases at 600 seconds. Systemd must report a fresh active ID.
  A restart, stop or failure can occur with partial or pending counters.
  The samples cover 49 and 50 completions, ages 9 and 10 seconds, and waits of 299 and 300 seconds.
  Acceptance length is `1 + sum(accepted) / sum(rounds)`. An early 100-round turn can replace the last 20-round turn.
- [Fixtures](fixtures.py) supply exports, partitions, scores, clock readings and subprocess responses.
  The CPU harness loads the source of `screen` and `check_gain` without importing the PyTorch stack.
  [Replay](replay.py) executes the real promotion, validation, serving comparisons, journal and SQL paths.
  It compares durable state at each cut, including pointers, journal, IDs, counters, verdicts and switch effects. Idle steps preserve the previous snapshot.
- [Platform probes](check_platform.py) check [flock](https://man7.org/linux/man-pages/man2/flock.2.html), [rename](https://man7.org/linux/man-pages/man2/rename.2.html) and [WAL snapshots](https://sqlite.org/isolation.html).
  An optional read of an active user service checks the systemd response format.
  The external contract follows Kiln at `ca42be2`: `engines/manager.py:1535-1586`, `dash/app.py:1565-1581` and `collect/ingest.py:875-915`.
  The CLI checks readiness in `cli.py:70-119`. Old IDs and delayed startup also exercise the defensive behavior in `watchdog.py:60-69`.
  The model assumes these outcomes. It excludes live service operation, GPU work, arbitrary traffic, power loss and concurrent uncooperative writers.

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
node "$FV" check "$record" --only sync-crash --trace
python3 -I "$suite/temporal.py"
node "$FV" traces "$record"
chmod 0644 "$suite/traces.itf.jsonl.gz"
node "$FV" drift "$record"
python3 -m pytest -q tests/test_torchspec_promote_watchdog_conformance.py
python3 -I "$suite/code_mutants.py"
python3 -I "$suite/check_platform.py"
```

[The ITF archive](traces.itf.jsonl.gz) contains 256 random traces and 35 witnesses with seed `0x5eed`.
The 24-step limit applies only to trace generation. Two runs produced identical bytes.
The SHA-256 digest is `185b074ba2a3e66ed48a4cb63a3b60b61fcee3b75c89e8a8ac316414947ff3fe`.
The [conformance test](../../test_torchspec_promote_watchdog_conformance.py) replays 6,811 states, including 5,209 idle steps.
Replay detects all 30 safety mutants and the missing resume transition from the temporal check.
The 31 original controls and one equivalent edit pass. Each mutant must cause an observable difference, not a load error.

Run the independent failure probes separately. The temperature probe also needs the optional PyTorch dependencies.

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
