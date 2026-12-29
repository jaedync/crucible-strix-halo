# Formal record: the Qwen4 paged KV pool and its slab

Parent: [tests/formal/README.md](../README.md).

This folder holds a checked model of the unified KV pool of Qwen4. The model is `qsaKvSlab.qnt` (Quint). It covers the page
tables, the reference counts, prefix sharing, eviction, segments, and the recurrent checkpoints. TLC checks each order of
events inside the bounds of a check. A replay runs the same event orders on the real C++ classes.

**State:** The model covers `8dd7a77`. PR #622 stages host data before the device writes. The modeled page and slot transitions stay the same.
The previous sync at `e4dc421` included #544, #570, #575, #584, #590, #597 and #603. It includes the CK1 fix (`#474`) and the changes for `#297` and `#375`. The first version followed `d0c65b3`. Prompts without `shared_prefix_tokens` keep the modeled eviction order after `#584`.
The runs below name the code `1b4fcaa`. That is the commit of #523 on its branch, before the squash. The covered files are the same in both.
The checks use Quint 0.33.1 and TLC. From `cdc765a` to `b7698da` (#491), `kv_page_pool.h` added `FindNode` and `NodeTokens` for tree reads.
In the same change, `kv_spill_policy.h` added a callback for each checkpoint dropped during a prune.
From there to `4ea1f8d` (#492), `qwen4_kv_pool.h` limits how often memory pressure shrinks the pool. The model lets
a shrink occur at any time. The rules of this model stay the same.

Commit `1b4fcaa` (#297, #375) gave the pool new rules for a contraction and for the order of eviction:

- An idle contraction moves the usable cold pages of the last segment. It starts only if each page that stays has room. It
  evicts only stranded pages and pages past the age limit. No stored checkpoint is at or after a stranded page, so no request
  can use it.
- A contraction for memory pressure, or by hand, moves cold pages too. It evicts only the pages that have no room: expired pages
  first, then the least recently used ones. Proven and unproven pages have one order here.
- The pages of one release have one use stamp, so a conversation leaves from its last page back.

At `8dd7a77`, TLC verified `sharing` in 2,175 states and `gdn-bf16` in 73 states.
Both controls, `defect-stop-then-promote` and `defect-gdn-bf16`, violated their target properties.

| File | Content |
| --- | --- |
| `qsaKvSlab.qnt`, `fv.json` | The model, its checks, its mutants and its source files (`covers`) |
| `traces.itf.jsonl.gz` | 142 traces of the model: 120 random ones and 22 witnesses |
| `checkpoints.fv.json`, `checkpoints.itf.jsonl.gz` | 44 traces with more checkpoints than the store holds: 40 random ones and 4 witnesses |
| `contraction.fv.json`, `contraction.itf.jsonl.gz` | 69 traces with idle and pressure contractions, moved cold pages and expired pages: 60 random ones and 9 witnesses |
| `replay.py`, `conformance.cpp` | The replay of the traces on the real pool, controller and slab, with ASan and UBSan |
| `hip_host.h` | A CPU stand-in for the HIP names, so the replay can use the real `qsa_kv_slab.h` |
| `code_mutants.py` | Changes one guard at a time in a copy of `engine/`. The replay or the lifecycle tests must find each change |
| `engine_rules_probe.cpp` | The layout rules that the model uses, checked on the real headers |
| `repro.cpp` | The open finding F7c |

## The promise

A request reads only rows that belong to its own prompt and its own tenant. This stays true when requests share a prefix, fork,
pause, end early, or open again from a checkpoint. It also stays true when the pool grows, shrinks or writes pages to the SSD,
and when one of these steps fails. Each page and each checkpoint comes back after its last use.

A broken promise causes wrong output with no error or shrinks the pool over time.
It can also pause a request with no valid cause.

## The properties

| Property | Meaning |
| --- | --- |
| `pageConservation` | Each page is in exactly one state, and the pool and the slab have the same segments |
| `refcountExact` | The count of a page is the number of leases that hold it |
| `noUseAfterFree` | No slot is bound to a free page or to a page of a freed segment |
| `noLeakedPagesOrCheckpoints` | A page that waits for a write has a write. Each checkpoint has a block, and the store stays in its cap |
| `noRetiringAlloc` | A segment that ends gives no new pages |
| `retiredSegmentCanEnd` | A segment that ends has no pages, or a write that will complete holds them |
| `treeAndEvictionSound` | The prefix tree and the eviction lists agree. Only a cold leaf can leave |
| `privatePartialTail` | Only one slot has an open tail page |
| `bindingMatchesPageTable` | The page table on the device is the page table of the pool |
| `noUnwrittenCanonicalPage` | A shared block has 64 written rows of its own prompt and its own route. A pass reads only written rows of its open page |
| `activeSlotTenantAndTreeSound` | A slot shares pages only in its tenant |
| `checkpointMatchesCommittedTokens` | A checkpoint holds the state after exactly the tokens of its block |
| `noOverwrittenRingSlot` | A checkpoint and a pass read only ring rows that no later row replaced |
| `matchedCheckpointStays` | A checkpoint that an open matched stays until the slot writes its first own row |
| `checkpointLinksFollowTree` | A checkpoint links to the nearest stored one before it in its text and tenant, or to none |
| `checkpointEndsExact` | The store measures the distance from a checkpoint to the end of its text as the prefix tree gives it |
| `cheapestCheckpointLeaves` | The checkpoint that leaves a full store costs least of the ones that no slot needs |
| `lifoPauseOrderValid` | The newest slot pauses first. No slot pauses for one that the full pool cannot hold, and no slot ends while a pause can help |
| `prefillTailCutSafe` | A cut of a prompt leaves a pass that the bulk kernels can take |
| `stopEndsSharing` | After `StopSharing` no block of the slot becomes shared |
| `refusedForkChangesNothing` | A refused fork does not change the state of the prefix |
| `leastRecentPageLeaves` | Each eviction list has the oldest use first, stranded pages have the first place, and a page has no older use than the pages after it |
| `expiredPagesHaveNoUse` | A scan marks each stranded page as expired. A stranded page has no stored checkpoint at or after it. Only cold pages expire, and always with the pages after them |
| `idleShrinkKeepsUsablePages` | An idle contraction evicts only expired pages. Each other cold page stays in the tree |
| `pressureShrinkTakesTheDeficit` | A contraction for memory pressure without a disk write evicts only as many usable pages as have no room, and they are the least recently used ones |

These are all safety properties. The model has no fairness rule and no temporal property.

## Findings

Each check with the name `defect-*` sets the `FIX_` constant of one finding to `false`, so the model is the code before the
fix. TLC then finds the defect again. The check with the fix has the same bounds and passes. The tests are in
`tests/qwen4_kv_lifecycle_test.cpp`, and the names leave out the word `Test`. Each of them failed on `d0c65b3`, and the ones
of CK1 failed on `e031e31`.

| Finding | Before the fix | Checks | Test |
| --- | --- | --- | --- |
| F1: failed page read | A page that could not go to the SSD stayed in the `Spilling` state for ever, with the pages after it. In a shrink, the moved active pages got no copy and no binding. A failed copy or upload in a shrink also left the pages of the queue in that state | `defect-spill-throw*`, `faults` | `FailedSpillReturnsItsPages`, `FailedShrinkKeepsMovedPages` |
| F3: useless pauses | A slot that needs more pages than the full pool has paused its peers one by one, and then ended anyway | `defect-grow-pauses-peer`, `grow-ceiling` | `NoPeerPausesForASlotThatOutgrewThePool` |
| F5: retained prefix | The loader refused a correct saved state after a rejected draft, and took counters that no pass can produce | The replay loads the counters at each step | `RetainedPrefixFieldsRoundTrip` |
| F7b: early busy answer | An open gave up while the last write of a retiring segment kept the pool from growing | Outside the model | `OpenWaitsForARetiringSegment` |
| F7e: refused fork | A refused fork marked the prefix as proven, so the SSD tier wrote it early | `defect-refused-fork`, `fork` | `RefusedForkLeavesThePrefixUnproven` |
| L1: stop and promotion | `StopSharing` used the mode of a waiting PD open. A promotion then made the slot shared again | `defect-stop-then-promote`, `sharing` | `NoPromotionAfterAStop` |
| L2: matched checkpoint | The store could drop a checkpoint before its slot loaded it. The slot then ran without its state and gave no error | `defect-ckpt-evicted-before-load`, `ckpt-pin` | `MatchedCheckpointStaysUntilTheFirstRow` |
| L3: free of a segment | The pool dropped a retired segment before the slab freed it. After a failed free the pool could not grow again | `defect-free-after-finalize`, `faults` | `FailedSegmentFreeCanRunAgain` |
| L4: release | A release uploaded the page table that it was about to drop. When the upload failed, the lease stayed | Outside the model | `ReleaseUploadsNoPageTable` |
| L5: status counters | An appended prompt contains the earlier output, and the status counted that output twice | Outside the model | `AppendedPromptCountsItsTokensOnce` |
| L6: slab after a release | The slab kept its page tables and the addresses of freed memory | Outside the model | Guard group 9 of the replay |
| CK1: checkpoint before stored ones | A checkpoint that came between two stored ones got no link from the later one. The store then counted tokens twice and dropped a checkpoint that costs more than another one, for example a shared start | `defect-ckpt-late-insert`, `defect-ckpt-late-insert-drop`, `ckpt-cost` | `SharedStartSavedLateKeepsItsCheckpoint`, `ACheckpointThatComesBackGetsItsPlace`, `LinksFollowTheTreeInEachOrder` |

Two more tests pass on both versions. They protect rules that a change can break:

- `RepeatedPromptWritesItsCheckpointOnce`: a repeated prompt does not write its checkpoint again. One checkpoint has 83 MiB on Qwen4,
  and the SSD has a daily write budget.
- `ABlockedPoolPausesTheNewestSlot`: while the pool can still grow later, the newest slot pauses and does not end. The first
  version of the F3 fix broke this rule. The review and `serve_protocol_fuzz_test` found it, and
  `mutant-grow-ends-at-current-size` keeps it.

F1 and L3 were also in the shared controller of the other families (`kv_segment_controller.h`). It has the same fixes. The tests are
in `tests/paged_kv_coordinator_test.cpp`.

Two more defects are in code that the families share, outside the model. The tests are in the same file:

- A free of a session counts a failed device read and goes on. The spill writer then put a page of zeros on the SSD with a correct
  hash, and a later start could use it. The writer now refuses the write (`TestCountedReadFailureWritesNoPage`).
- A release wrote pages to the SSD before it freed its slot. After a failed page read the slot stayed busy
  (`TestFailedSpillInAReleaseFreesTheSlot`).

No caller of the engine reaches L1, L2, F1, or F7b on Qwen4 in the current engine.
Its controller evicts and shrinks without the SSD tier, and an open loads its checkpoint in the same step.
The fixes keep the classes correct for later callers.

### Findings with no change here

- **F2 is a precondition.** `Engine::Reset` drops the pending side rows of all streams. A reset between a wide span and its
  `Truncate` would break another stream (`precondition-reset-side`). Each caller truncates in the step that ran the span
  (`batch_spec_accept.h:73`, `generation.h:112`, `dflash_lookup_greedy.h:83`), so no reset can meet these rows. The check
  `reset-side-scoped` shows that a reset of only one stream needs no precondition.
- **F4 came earlier.** An FP32 engine read the BF16 state of a snapshot without the unpack step. `#417` fixed it before `d0c65b3`.
  `defect-gdn-bf16` keeps the event order.
- **F6 is a rule, not a defect.** A thinking route can differ from the native route only in `think_moe_alpha_norm`. A pass can then
  cross the end of the thought, because the router ignores the normalization at the native width (`engine.hip:1178`).
  `think-route` has this rule, and `mutant-native-width-uses-alpha` shows why the code needs it.
- **F7c is open.** `PagedPrefillCut` misses two possible checkpoints. A shared prefix ending fewer than 8 rows after the cursor leaves the bulk kernels. An image spanning the last page end also removes the cut. The output stays correct, but a later request reuses fewer tokens. `repro.cpp` shows both cases.

## Checks and bounds

`fv.json` has 73 checks. On the model of `1b4fcaa`, 31 of them ran, each with the expected result. `faults`, `contract`, and
`survivor-stranded-keeps-its-use` passed. TLC caught the 11 new mutants and 17 of the older mutants and defects.
The other 42 checks did not run again. The checks that existed at `4ea1f8d` gave the expected result there, and the counts below are
from that run, except those of `faults` and `contract`. `traces-base` is the configuration of its traces.
`checkpoints.fv.json` and `contraction.fv.json` have only the configuration of their traces.

| Check that passes | Scope | Distinct states | Depth |
| --- | --- | --- | --- |
| `joint` | All parts together: 2 slots, 2 opens, 1 decode pass, 2 prompts, 1 tenant | 411,041 | 14 |
| `pool` | Segments, spill, shrink, fork, failed opens: 2 slots, 2 opens, 2 decode passes, 3 prompts, 2 tenants | 140,110 | 15 |
| `contract` | Idle and pressure contractions, stranded pages and the age limit: 3 segments of 2 pages, no disk, room for two checkpoints | 312,253 | 19 |
| `lifo-three` | Pauses: 3 slots on 3 pages, 3 opens, 2 decode passes | 68,710 | 12 |
| `prefill-finish` | Prompt cuts and the checkpoint at the end of a turn | 24,286 | 10 |
| `ckpt-cost` | Room for two checkpoints, 2 slots, 4 opens, 2 texts with an equal first block | 397,805 | 13 |
| `ckpt-cost-long` | Room for three checkpoints, 1 slot, 6 opens, the same texts | 140,125 | 19 |
| `ckpt-pin` | Room for one checkpoint, 2 slots, 3 opens | 22,795 | 11 |
| `faults` | A failed page read in a spill and in a shrink, and a failed free | 23,025 | 13 |
| `ring` | Spans of 1 to 16 rows on the rings with 16 rows | 11,783 | 9 |
| `fork` | A fork on a pool of two pages | 5,323 | 9 |
| `sharing` | `StopSharing` and a PD promotion at each moment | 2,171 | 10 |
| `grow-ceiling` | A pool whose expansion can fail at each step | 592 | 9 |
| `reset-side-scoped` | F2 with a reset of one stream | 1,179 | 10 |
| `think-route` | F6 | 250 | 9 |
| `gdn-bf16` | F4 | 73 | 6 |

The other checks are 12 `defect-*` and `precondition-*` checks, 39 mutants that TLC must catch, and 5 survivors.

The ring sizes, 64-row page, 16-row span, and 2,048-token checkpoint cost match the code.
The pool has 2 to 4 pages, and the prompts have 48 to 136 tokens. The checks of the checkpoint cost have 6 pages and prompts of 64
to 192 tokens. The code holds at least 4 checkpoints, and these checks have room for 2 or 3. The traces of `checkpoints.fv.json`
have room for the 4 of the code. Slots with equal rules are interchangeable, so an open takes the lowest free slot.

The model leaves out these parts:

- **`WaitForAdmissionSpills` and `ExtendPrompt`.** Unit tests cover them. Qwen4 uses the four-argument call
  (`qwen4_kv_pool.h:351,529`). The wrapper sets a one-second deadline for the entire wait (`kv_spill_policy.h:186-217`).
- **A checkpoint that an open loads from the SSD.** It takes its place in the store with the same function as a saved one.
  `ACheckpointThatComesBackGetsItsPlace` and `LinksFollowTheTreeInEachOrder` cover it.
- **Checkpoint cost rounding.** Integer comparisons in the model preserve the double-precision ranking within these bounds.
  See [the Hy4.1-flash formal record](../hy41-paged-kv/README.md#bounds-and-scope) for the equal-cost tie case.
- **The SSD store.** Its files and its worker thread have a record of their own ([tests/formal/state-spill/README.md](../state-spill/README.md)). A write here can
  complete at any later step.
- **Pressure policy.** An expand, a spill, a shrink or a scan for expired pages can start at any step. The clock and the memory
  limits that start them are outside the model.
- **Expired pages with a disk.** The engine skips stranded-page scans when an SSD store is active because the disk can hold
  a later checkpoint. Checks with expired pages therefore run without an SSD store.
- **Checkpoints off the page grid.** Qwen4 has none. The families of `kv_segment_controller.h` have them, and that scan is not in this
  record.
- **Device order.** `Synchronize` is one step, and a kernel ends before the next step.
- **Failures in the traces.** The traces have refused opens and failed uploads. The failed reads and frees are in `faults` and in the
  lifecycle tests. A failed copy or upload in a shrink is in the lifecycle tests.

## The replay

The 255 traces have 11,072 steps, and the code agrees with the model at each step.

After each step, the replay compares pages, reference counts, the prefix tree, and both eviction lists.
It also compares cold-page uses, expiries, row data, segments, checkpoint links and ages, slot leases, sharing states, ring rows, and bound page tables.
A witness is a trace that reaches a rare state.
Examples include a shrink moving an active page, a mid-prompt pause, and a promotion after a stop.
Ten groups of direct guard checks run before the traces.

## The mutants

- **Model:** 39 checks change one guard as a real code mistake can. TLC found the 28 older ones at `4ea1f8d` and the 11 new ones at `1b4fcaa`. Five `survivor-*` checks remove a
  second defence and pass. The "mirrors" line of each one names the rule that comes first.
- **Code:** `code_mutants.py` makes 70 changes in the engine, one at a time. The replay or the lifecycle tests found
  each one on `1b4fcaa`.
  The state check in `PopLowestFreePage` is absent from the list because no event order needs it.
  Both callers verify that a lower segment has a free page first. `survivor-pop-has-no-state-check` shows the same in the model.

## How to run it

Run the conformance replay, code mutants, layout probe, and F7c reproducer from `tests/formal/qsa-kv-slab`:

```bash
cd tests/formal/qsa-kv-slab
python3 replay.py
python3 code_mutants.py
g++ -std=c++20 -I../../.. -I../../../engine engine_rules_probe.cpp -o /tmp/probe && /tmp/probe
g++ -std=c++20 -I../../.. -I../../../engine repro.cpp -o /tmp/repro && /tmp/repro
```

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `qsaKvSlab.qnt` using `fv.json`. See [tests/formal/README.md](../README.md#how-to-run-checks).
- The model comments and `mirrors` fields cite line numbers at `1b4fcaa`.
- Run one `quint verify` command at a time on a machine because Quint binds a local port.
- When a file under `covers` changes, compare it with `qsaKvSlab.qnt`. Update `syncCommit` after review.
- After a model change, regenerate the trace archives with `quint run --mbt` for `fv.json`, `checkpoints.fv.json`, and `contraction.fv.json`.
