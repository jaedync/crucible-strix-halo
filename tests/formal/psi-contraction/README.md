# PSI contraction and KV segment release

**Promise.** Pressure can release spare capacity, but each live page and each pending spill must keep its storage.
After a pressure release, PSI alone must wait 10 seconds before another release.
A real reserve deficit can still release more segments immediately.

A missed clock update can empty a warm cache during one pressure spike.
An early free can leave a page table or a spill ticket in a segment that no longer exists.

This record covers the time and pressure rules of #492 at `646b129`.
The Hy4.1 and QSA records cover page sharing and checkpoint placement.
They allow an arbitrary shrink, so neither one checks when contraction can start.
Quint describes each controller call. TLC checks all reachable orders inside each bound and gives short counterexamples.

## What runs

- `psiContraction.qnt` cites the headers in `engine/runtime/`. `fv.json` lists the covered files, checks, and exact mutations.
- `check_traces.py` runs the seeded simulator with all safety invariants. It compares each result with `traces.itf.jsonl.gz`.
- `replay.py` passes the action, arguments, and expected state to `conformance.cpp`. It enables ASan and UBSan by default.
- `guards.h` checks the platform rules and boundary cases. `code_mutants.py` tests isolated copies of the real headers.
- `repro.cpp` uses public QSA calls that exist before and after #492.

## Model and bounds

One thread controls the pool (`kv_segment_controller.h:3`, `kv_spill_policy.h:1`).
The model starts after growth and three opens. Each sequence holds one distinct 64-token page in a separate 1 KiB segment.
A page value above zero names its owner. Zero means free. Negative values represent fresh cold, expired cold, or spilling pages.

A close either frees a page or keeps it cold. A close uses a quiet sample. A maintenance tick can use any of 12 sample classes.
Each class selects host validity, available memory, CMA, GPU headroom, counter freshness, and PSI readings.
A valid reading below the 4 KiB reserve starts the deficit loop.
The next reading either stays below reserve or recovers to the reserve with high PSI.

- A finite `full avg10` of at least 10 qualifies regardless of headroom.
- A finite `some avg10` of at least 10 qualifies if the host reading is invalid or the GPU reading is stale.
- Otherwise, high `some` needs less than four spare segments above reserve. Equality protects the pool from a sibling spike.
  Use the smaller of host and GPU free memory. With no GPU reading and no stale flag, use host memory alone.

The model allows one cold leaf and one outstanding eviction ticket at the same time.
A ticket can complete successfully or fail at any later step. Both results return its page.
A spill outside the tail takes a destination. A spill in the tail blocks finalization.
The pool can grow by one segment at a time after a release. Growth resets the idle timer, not the PSI timer.
Manual release requests target 0, 2, or 3 segments. Two iterations cover every possible release above the floor.

The steady clock advances by 1, 3, 9, or 10 seconds. Calls can share a timestamp.
Ages stop increasing at their last decision boundary. A cold page starts aging at the first eligible scan.
The pool scans at most once per second.
The default check uses a 3-second idle delay and a 2-second cold limit.
At most half the remaining capacity can hold active and unexpired cold pages for an idle release.
With expiration enabled and zero live sequences, one idle call can release two segments.

The oracle computes a capacity floor from the active count, spill count, and highest spill address.
It classifies samples by name, independently of the numeric guards. It measures time since the actual pressure free separately from the controller timestamp.
The ghost fields `audit`, `since`, `event`, and the cause in `pending` support these checks and witnesses.

## Safety results

Quint 0.33.1 and TLC gave the expected results for all 30 checks.
The four safety checks exhaust the graph. Depth is the TLC graph depth, not a step cutoff.

| Check | Change from `joint` | Distinct states | Depth |
| --- | --- | ---: | ---: |
| `joint` | One-segment floor | 19,635 | 15 |
| `floor-two` | Two-segment floor | 15,514 | 14 |
| `no-expiry` | Keep fresh cold pages during idle | 8,156 | 13 |
| `no-idle` | Disable idle and expiration | 3,130 | 12 |

TLC detected all 23 single-guard model mutants. The last column omits the `mutant-` prefix.

| Invariant | Requirement | Mutants |
| --- | --- | --- |
| `floorKept` | Keep the allocation inside both limits. | floor |
| `activeKept` | Preserve each active owner exactly once across contraction. Clear the retiring tail of active pages. | capacity |
| `spillPinned` | Preserve each spill address during contraction. Only a spill can keep the tail pending. | free-pinned |
| `pressureOrigin` | Keep the pressure bit exactly while a pressure retirement waits. | pressure-bit |
| `freeStartsClock` | Stamp each pressure free, including a delayed free. Reset idle age on contraction and high usage. | manual-arms, no-stamp |
| `signalDecision` | Distinguish reserve deficits, local pressure, and unrelated stalls. | full, some, gpu, edge, no-host, stale, reserve, cma |
| `psiPolicy` | Start a single eligible PSI shrink only when the cooldown permits it. | cooldown |
| `deficitPolicy` | Shrink until recovery or the capacity floor, even during cooldown. | stop-after-one, no-reprobe |
| `idlePolicy` | Release only after the delay and preserve fresh pages. Allow idle during cooldown. | idle-blocked, idle-early, idle-once, idle-cold |
| `coldExpiry` | Count only cold pages that reach the age limit at a scan. | expire-early |
| `releaseTarget` | Stop at the requested target or the first physical limit. | release-target |

`reach-delayed-block` reaches a spill completion followed by a blocked PSI tick at depth 7.
The other two checks isolate historical failures. Both violate `psiPolicy`.

### Historical counterexamples

1. `defect-pre-492-loop`, depth 4. Release two of three sequences. Set `some avg10` to 10 just above reserve.
   The old loop frees two segments instead of one.
2. `defect-pre-492-delayed`, depth 7. Free the first page. Cache the tail, start a spill, then report a reserve deficit.
   Complete the spill. Without the timestamp at finalization, the next PSI tick frees another segment.
   Either spill result permits finalization. The TLC trace uses a failed write.

The ASan and UBSan probe ran both cases on QSA. The delayed case used a real successful write and an 11-second wait on the test clock.

| Revision | After synchronous PSI | After delayed spill and PSI | Probe exit |
| --- | ---: | ---: | ---: |
| `26ae4d0`, parent of #492 | 1 segment | 1 segment | 1 |
| `646b129` | 2 segments | 2 segments | 0 |

## Conformance and scope

The corpus has 180 seeded runs and seven witnesses. All 11 safety invariants hold in the 8,394 states.
The witnesses cover a pending pressure retirement, completion, a blocked follow-up, idle during cooldown, relocation, a double release, and cold expiration.
The traces include 15 manual release requests during retirement and ten pressure completions. Six writes succeed and four fail.

The replay uses `mbt::actionTaken` and `mbt::nondetPicks` for inputs. Expected states never determine the next operation.
Both `KvSegmentController` and Qwen4's `QsaUnifiedKvController` execute the same 8,207 steps.
The replay compares every initial state and every subsequent state.
It checks the allocation, synchronization count, page states, references, host and device addresses, row bytes, spill result, pressure flag, clocks, and cold scans.
It also calls `KvPagePool::CheckInvariants` and compares each release reply, including the target, bytes, and evictions.

The CPU storage adapter uses `tests/mock_qsa_kv_slab.h`. The replay reads private timestamps with `-fno-access-control`.
A Linux clock hook advances only the controller thread. The production timers use steady time, not the wall clock or PSI values.
The pool keeps a retiring tail until finalization. A failed device free leaves the cause in place for a retry.

The traces hold an eviction ticket and deliver the result through `CompleteSpills` with an empty admission queue.
A direct test pauses real disk workers with `SetWorkerPausedForTest` and calls `Flush` before a manual release.
The release must count that completion once and preserve the pressure cooldown.
Other direct tests cover a shared page, a failed free, a spill below the tail, the floor, and a one-day clock advance.
They also cover malformed meminfo, nonfinite PSI, saturated arithmetic, a live host probe, and absent, fresh, stale, and lost counters.
Expansion charges growth since the last GPU sample. PSI uses the recorded free bytes directly.
The shared controller can include allocation padding in its segment size. QSA uses the page payload times the page count.

These are bounded safety results. The model omits repeated admission, multiple simultaneous spills, deep prefix trees, disk capacity limits, and failures during relocation.
The clock does not go backward. The checks assume successful synchronization and page copies.
They do not establish device execution order, kernel accounting accuracy, or eventual disk progress.

## C++ mutation checks

The replay must pass with unchanged headers. Then each of 45 single-guard changes must produce an explicit replay mismatch.
A compiler error, timeout, signal, sanitizer report, or unexpected exception fails the run instead of counting as a detection.

| Header | Changes | Examples |
| --- | ---: | --- |
| `kv_segment_controller.h` | 13 | Forget the cause, charge a manual free, or skip the recheck. |
| `qwen4_kv_pool.h` | 13 | Count a completed drain twice, block idle, or release a pending spill. |
| `kv_spill_io.h` | 7 | Change thresholds or ignore missing and stale data. |
| `meminfo.h` | 5 | Ignore CMA, accept a wrong unit, or miss an overflow. |
| `kv_page_pool_segments.h` | 5 | Ignore the floor, outside spills, active pages, or cold age. |
| `kv_page_pool.h` | 1 | Stop after one idle release. |
| `kv_pool_release.h` | 1 | Replace the requested target with the floor. |

## Run from the repository root

Use Linux, Python 3, a C++20 compiler, Node 22 or later, and the `formal-verification` skill.
Replace `<skill>` with the skill folder. Run one TLC command at a time because the compiler uses a local port.

```sh
record=tests/formal/psi-contraction
node <skill>/scripts/fv.mjs setup
node <skill>/scripts/fv.mjs check "$record/fv.json" --workers 1
node <skill>/scripts/fv.mjs drift "$record/fv.json"
python3 "$record/check_traces.py"
python3 "$record/replay.py"
python3 "$record/code_mutants.py" --jobs 4
```

For the historical probe, use an empty scratch directory. Set `tree` to a checkout of the revision under test.

```sh
tree=.
scratch=$(mktemp -d)
g++ -std=c++20 -pthread -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I"$tree" -I"$tree/engine" "$record/repro.cpp" -o "$scratch/repro"
"$scratch/repro" "$scratch/state"
```

After a model change, use `node <skill>/scripts/fv.mjs traces "$record/fv.json"` to regenerate the corpus.
Review every covered change before updating `syncCommit`.
