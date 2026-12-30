# PSI contraction and KV segment release

Parent: [tests/formal/README.md](../README.md).

**Promise.** Pressure can release spare capacity, but each live page and each pending spill must keep its storage.
After a pressure release, PSI alone must wait 10 seconds before another release.
A real reserve deficit can still release more segments immediately.
An idle release evicts no cached page that a prompt can use. A pressure release evicts only the pages that have no room.

A missed clock update can empty a warm cache during one pressure spike.
An early free can leave a page table or a spill ticket in a segment that no longer exists.
A wrong victim makes the newest conversation compute its whole prompt again.

This record covers the time and pressure rules of #492 and the cold page rules of #297.
At `0cbe605`, KV reloads use a private buffer. This change preserves pressure sampling, reserve checks and release deadlines.
The sanitizer replay matched 190 traces on each controller.
The runs below name the code `1b4fcaa`. That is the commit of #523 on its branch, before the squash. The covered files are the same in both.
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
A page value above zero names its owner. Zero means free. Negative values represent cold, expired, or spilling pages.
Each cold page is also a leaf in the eviction order. The leaf holds its page, its conversation, and its age.

A close either frees a page or keeps it cold. A cold page starts with a stored checkpoint.
The host can lose that checkpoint at any later step. No prompt can then resume from the page, so the page is stranded.
The next scan expires a stranded page and puts it first in the eviction order.
A page that reaches the age limit also expires, but it keeps its place in the order until it loses its checkpoint.
A spill store turns the scan for stored checkpoints off, because the disk can hold a later checkpoint.
A stored checkpoint that does not know its page also stops the scan. The model has no such checkpoint, but a direct test covers it.

A close uses a quiet sample. A maintenance tick can use any of 12 sample classes.
Each class selects host validity, available memory, CMA, GPU headroom, counter freshness, and PSI readings.
A valid reading below the 4 KiB reserve starts the deficit loop.
The next reading either stays below reserve or recovers to the reserve with high PSI.

- A finite `full avg10` of at least 10 qualifies regardless of headroom.
- A finite `some avg10` of at least 10 qualifies if the host reading is invalid or the GPU reading is stale.
- Otherwise, high `some` needs less than four spare segments above reserve. Equality protects the pool from a sibling spike.
  Use the smaller of host and GPU free memory. With no GPU reading and no stale flag, use host memory alone.

Each contraction evicts an expired page of the tail and moves a kept page, active or cold, to the lowest free page.
Without a free page, it evicts an expired page below the tail.
Without an expired page, a pressure or manual release evicts the page of the oldest use. An idle release does not start.

The model allows two cold leaves and two outstanding eviction tickets at the same time.
A ticket can complete successfully or fail at any later step. Both results return its page.
A spill outside the tail takes a destination. A spill in the tail blocks finalization.
The pool can grow by one segment at a time after a release. Growth resets the idle timer, not the PSI timer.
Manual release requests target 0, 2, or 3 segments. Two iterations cover every possible release above the floor.

The steady clock advances by 1, 3, 9, or 10 seconds. Calls can share a timestamp.
Ages stop increasing at their last decision boundary. A cold page starts aging at the first eligible scan.
Each of the two scans runs at most once per second.
The default check uses a 3-second idle delay and a 2-second cold limit.
At most half the remaining capacity can hold active and unexpired cold pages for an idle release.
With an age limit and zero live sequences, one idle call can release two segments.

The oracle computes a capacity floor from the active count, spill count, and highest spill address.
It lists the usable conversations before a contraction and requires that only the oldest ones over the capacity leave.
It classifies samples by name, independently of the numeric guards. It measures time since the actual pressure free separately from the controller timestamp.
The ghost fields `audit`, `since`, `event`, and the cause in `pending` support these checks and witnesses.

## Safety results

Quint 0.33.1 and TLC gave the expected results for all 44 checks.
The five safety checks exhaust the graph. Depth is the TLC graph depth, not a step cutoff.

| Check | Change from `joint` | Distinct states | Depth |
| --- | --- | ---: | ---: |
| `joint` | One-segment floor | 56,265 | 17 |
| `floor-two` | Two-segment floor | 49,629 | 17 |
| `no-expiry` | No age limit. Only a lost checkpoint expires a page | 15,340 | 17 |
| `no-idle` | No idle release and no age limit | 5,948 | 15 |
| `with-disk` | No scan for stored checkpoints | 46,759 | 15 |

TLC detected all 36 single-guard model mutants. The last column omits the `mutant-` prefix.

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
| `idlePolicy` | Release only after the delay and only with room for each kept page. Evict no usable page. Allow idle during cooldown. | idle-blocked, idle-early, idle-once, idle-cold, idle-no-room, idle-free-only, idle-evicts |
| `coldExpiry` | Expire exactly the pages past the age limit and the pages without a stored checkpoint, at a scan. | expire-early, strand-never, strand-stored, strand-disk, strand-skips-old, scan-rate |
| `releaseTarget` | Stop at the requested target or the first physical limit. | release-target |
| `evictionPolicy` | Evict only the deficit: expired pages first, then the oldest use. Keep the order of the other pages. | evict-tail, evict-extra, evict-newest |
| `evictionOrder` | List each cold page once, with stranded pages first. | move-index, strand-last |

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
| `1b4fcaa` | 2 segments | 2 segments | 0 |

## Conformance and scope

The corpus has 180 seeded runs and ten witnesses. All 13 safety invariants hold in the 8,448 states.
The witnesses cover a pending pressure retirement, completion, a blocked follow-up, idle during cooldown, relocation, a double release, and cold expiration.
They also cover a stranded page and an idle release that moves a usable cold page.
Another witness covers a pressure release that evicts one of two usable pages.
The traces include 38 manual release requests during retirement and 18 pressure completions.
In them, 92 writes succeed, 93 fail, 111 checkpoints leave the store, 30 pages become stranded, and 19 cold pages move.

The replay uses `mbt::actionTaken` and `mbt::nondetPicks` for inputs. Expected states never determine the next operation.
Both `KvSegmentController` and Qwen4's `QsaUnifiedKvController` execute the same 8,258 steps.
The replay compares every initial state and every subsequent state.
It checks the allocation, synchronization count, page states, references, host and device addresses, row bytes, spill result, pressure flag, clocks, and cold scans.
For each cold page, it checks the place in the eviction list, the conversation, the row bytes, the age, and the stored checkpoint.
It also calls `KvPagePool::CheckInvariants` and compares each release reply, including the target, bytes, and evictions.

The CPU storage adapter uses `tests/mock_qsa_kv_slab.h`. The replay reads private timestamps with `-fno-access-control`.
A Linux clock hook advances only the controller thread. The production timers use steady time, not the wall clock or PSI values.
The pool keeps a retiring tail until finalization. A failed device free leaves the cause in place for a retry.

The traces hold an eviction ticket and deliver the result through `CompleteSpills` with an empty admission queue.
The replay runs without a spill store, so the scan for stored checkpoints is on while a ticket is out. Production never combines the two.
A direct test pauses real disk workers with `SetWorkerPausedForTest` and calls `Flush` before a manual release.
The release must count that completion once and preserve the pressure cooldown.
Other direct tests cover a shared page, a failed free, a spill below the tail, the floor, and a one-day clock advance.
For #297, they cover an off-grid checkpoint with and without a known page.
They also cover a stranded page used by two requests and a stranded page with a real disk.
Additional tests cover an idle tail without room and a stranded page that creates room.
Others cover a two-page deficit in one segment and a victim in either eviction list.
They also cover malformed meminfo, nonfinite PSI, saturated arithmetic, a live host probe, and absent, fresh, stale, and lost counters.
Expansion charges growth since the last GPU sample. PSI uses the recorded free bytes directly.
The shared controller can include allocation padding in its segment size. QSA uses the page payload times the page count.

These are bounded safety results. The model omits repeated admission, more than two simultaneous spills, deep prefix trees, disk capacity limits, and failures during relocation.
With one page for each conversation, the model does not show that a conversation leaves from its last page back.
The deficit test shows it for one case, and `tests/kv_eviction_property_test.cpp` tests it with random trees.
The clock does not go backward. The checks assume successful synchronization and page copies.
They do not establish device execution order, kernel accounting accuracy, or eventual disk progress.

## C++ mutation checks

The replay must pass with unchanged headers. Then each of 68 single-guard changes must produce an explicit replay mismatch.
For the #297 update, all 68 changes ran at `1b4fcaa`, without sanitizers. The replay detected each of them.
A compiler error, timeout, signal, sanitizer report, or unexpected exception fails the run instead of counting as a detection.

| Header | Changes | Examples |
| --- | ---: | --- |
| `kv_segment_controller.h` | 15 | Forget the cause, charge a manual free, skip the recheck, or scan with a disk. |
| `qwen4_kv_pool.h` | 15 | Count a completed drain twice, block idle, release a pending spill, or scan with a disk. |
| `kv_spill_io.h` | 7 | Change thresholds or ignore missing and stale data. |
| `meminfo.h` | 5 | Ignore CMA, accept a wrong unit, or miss an overflow. |
| `kv_page_pool_segments.h` | 21 | Evict a usable tail, ignore room, skip a copy, or keep the use of a stranded page. |
| `kv_page_pool.h` | 3 | Stop after one idle release, or change the victim order. |
| `host_checkpoint_store.h` | 1 | Scan although a stored checkpoint does not know its page. |
| `kv_pool_release.h` | 1 | Replace the requested target with the floor. |

## Run from the repository root

Use Linux, Python 3, a C++20 compiler, and Quint 0.33.1.
Run one TLC check at a time because Quint's Apalache compiler binds a local port.

```sh
record=tests/formal/psi-contraction
python3 "$record/check_traces.py" --quint "$(command -v quint)"
python3 "$record/replay.py"
python3 "$record/code_mutants.py" --jobs 4
```

Run `quint verify --backend=tlc` on `psiContraction.qnt` using the variants and invariants in `fv.json`.
See [tests/formal/README.md](../README.md#how-to-run-checks).
Check drift with `git diff --name-only` against `syncCommit` for the covered paths in `fv.json`.

For the historical probe, use an empty scratch directory.
Set `tree` to a checkout of the revision under test.

```sh
tree=.
scratch=$(mktemp -d)
g++ -std=c++20 -pthread -UNDEBUG -fsanitize=address,undefined -fno-sanitize-recover=all \
  -I"$tree" -I"$tree/engine" "$record/repro.cpp" -o "$scratch/repro"
"$scratch/repro" "$scratch/state"
```

After a model change, regenerate `traces.itf.jsonl.gz` with `quint run --mbt` using the `traces` settings in `fv.json`.
Review every covered change before updating `syncCommit`.
