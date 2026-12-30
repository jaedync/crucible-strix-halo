# Formal record: plugin shutdown and interleaved passes

This folder holds a Quint model of the life of an in-process engine plugin. It covers the load, the owner thread, the watchdog and the
close of the server. It also covers prefill passes that have decode passes between their layers, and the pauses of the paged KV pool.
TLC checks each order of events inside the bounds. A replay runs the same orders against the real C++ code. A second program runs
the server's own Rust link.
Parent: [tests/formal/README.md](../README.md).

- Base: commit `e4dc421` (synced from `f437a2a` after `#544`, `#545`, `#572`, `#575`, `#581`, `#584`, `#590`, and `#591`). TLC checked the model on 2026-12-28 with Quint 0.33.1 on Linux 7.3.5 with GCC 16.2.1.
- Result: all 25 model checks give the result that the record expects. TLC catches each of the 18 model mutants.
- The model found one defect (F1, low). It is open. The check `fixed-f1-pixels` shows a fix.

| File | Content |
|---|---|
| `pluginShutdownPass.qnt`, `fv.json` | The model, and the record of its checks, mutants and trace settings |
| `replay.py`, `conformance.cpp` | The replay of the traces against a real plugin library, with ASan, UBSan and the leak check |
| `probe_plugin.cc`, `probe_gate.h` | The serve backend of the probe plugin, and the points where the owner thread stops |
| `code_mutants.py` | Changes one step of the C++ or Rust code at a time in a copy. The program that runs this code must fail |
| `link_probe.py`, `link_probe.rs`, `link_probe_gate.cc`, `link_probe_libc.rs` | Six scenarios on the server's own Rust link. `close-in-pass` is the repro of F1 |

## The promise

The server can close at any time, also while the engine is inside a pass.

- A layer of a prompt reads only pages that the prompt still owns. A decode pass that pauses the prompt stops the pass.
- A pause, a close or a failed pass leaves no page, no pin and no abort flag behind.
- The engine is freed in one order: session, engine, handle, library.
- The process runs the library finalizers only when the owner thread has left the plugin.
- The watchdog reports only an engine that was silent.

If the promise breaks, a prompt can read the rows of another request, or the process can end with a signal at the shutdown.

## The code in the model

| File | Part |
|---|---|
| `rust/crucible-ffi/src/plugin.rs` | `load`, `load_resident` (`RTLD_NODELETE`), `PluginServeLine` and its drop order, `dlclose` |
| `rust/crucible-server/src/cli/plugin_link.rs` | `OwnerThread`, `exit_now_if_pass_runs`, `OwnerDropGuard`, `PluginServeLineLink` |
| `rust/crucible-server/src/sched/batch_backend.rs`, `batch.rs` | `Closer::close`, `Batch::finish` |
| `rust/crucible-server/src/vision/pixel_files.rs` | The files of a job, the folder of the server, `remove_stale` |
| `rust/crucible-server/src/sched/engine_wait.rs`, `cli/sd_notify.rs` | The silence limit, the disk progress and the total bound |
| `engine/ffi/crucible_c_api.cc` | `crucible_serve_start`, `crucible_serve_command`, `crucible_serve_stop` |
| `engine/ffi/plugin_batch_serve.h`, `engine/serve/batched_serve.h` | `Finish` and the order of the teardown |
| `engine/serve/batch_session_prefill.h`, `batch_session_publish.h` | The abort flag, the order of the commits, the pauses, the close |
| `engine/runtime/prefill_engine.inc`, `prefill_interleave.h` | The abort checks of the layer loop |
| `engine/runtime/qwen4_kv_pool.h`, `kv_page_pool.h` | Open, growth, the last in, first out (LIFO) pause, release |
| `engine/ffi/nemochonk_backend.h` | The pinned prompt and the decode step before a short prompt chunk |

The two engine families differ in one rule. A `BatchSession` engine can pause the prompt that runs, and it then aborts the pass. NemoChonk
pins the prompt that runs, and it pauses a decoder. The model has both families.

## Properties

1. `noUseAfterFree`: no layer reads a page that its request does not own any more.
2. `noDeadRequest`: no code touches a request after its pause, its end or its close.
3. `pagesConserved`: each page has at most one owner, and only an active request owns pages.
4. `pauseIsLifo`: a pause takes the newest request that has no pin.
5. `passEndsClean`: between two commands no pass, no abort flag and no pin is left.
6. `teardownOrdered`: the session goes before the engine, the engine before the handle, and the handle before the library.
7. `codeStaysMapped`: the plugin is mapped while the owner thread can run its code.
8. `finalizersAreSafe`: the finalizers run only when no owner thread can be inside the plugin.
9. `joinCounted`: the count of threads is correct at each step, and a thread is joined at most one time.
10. `nothingLeaks`: after the owner thread frees the handle, it retains no session, engine, page or library reference.
    A refused stop that retains the handle and callback state is outside this model.
11. `noFlushAfterPoison`: a poisoned session writes no state.
12. `sinkNeverSticks`: a full event queue cannot hold the owner thread after the close.
13. `watchdogIsFair`: the watchdog reports only an engine that was silent for the full limit, or that passed the disk bound.
14. `pixelsOutliveReads`: the engine reads no pixel file after the server removed it. The code breaks it (F1).

## Findings

### F1 (low): the pixel files go while a pass can still read them

The server writes each image to a file, and the engine gets the path. The rule of `forget_job` is that the files go when the engine has
finished with the job. A close breaks this rule. The steps of the check `finding-f1-pixels`:

1. The owner thread runs a prefill command. The prompt has an image, and the pass did not read its file yet.
2. The server closes. The closed flag ends the wait of the scheduler worker (`engine_wait.rs:42`).
3. `Batch::finish` drops the jobs (`batch.rs:943-961`), and each job removes its files (`pixel_files.rs:107-114`).
4. The pass comes to the image, and the file is gone.

There is a second way. `Closer::close` removes the whole folder after `link.shutdown` (`batch_backend.rs:509-511`). The comment there says
that the engine has exited. For a plugin, `shutdown` also returns `Ok` when its deadline passes (`plugin_link.rs:511-517`), and the owner
thread is then still inside the pass. `python3 link_probe.py` shows this way on the server's own code: the scenario `close-in-pass`
prints `pixel files read after their removal: 1`.

The harm is small, because all requests have ended at step 2. Qwen 4 reads the file at the start of a prefill command, and a missing file ends
only that request (`batch_session_prefill.h:57-76`). NemoChonk opens its files at the open of the request (`nemochonk_backend.h:437`), so it
keeps them. An engine that reads a file inside a guarded pass would poison its session, and the stop would then skip the state flush.

A fix is one rule: the files go only when the owner thread was joined. `Batch::finish` can hand them to the `Closer`, which drops them
after `join_reader` returns true. After a timeout, `remove_stale` of the next server start removes the folder (`pixel_files.rs:388`). The check
`fixed-f1-pixels` has this rule, and all 14 properties hold.

### Observations

- O1 (fixed in `#564`): `~BatchedServeLoop` resets all seven members in reverse dependency order (`batched_serve.h:123-134`). Member declarations match that order (`batched_serve.h:417-425`).
- O2: `crucible_serve` destroys `line` before `backend` (`crucible_c_api.cc:35-46`). A backend that sends a line from its destructor
  would use a destroyed string. The backends in the tree send none there.
- O3: `dlclose` on the owner thread is safe only because of a rule of glibc. After an error, the plugin has a `thread_local` string
  (`last_error`) with a destructor that runs at the end of the thread. glibc keeps the library until then. The check `assume-tls-pins` removes the
  rule, and `codeStaysMapped` then fails. The server promotes real plugins to `RTLD_NOLOAD | RTLD_NODELETE` after the handshake succeeds (`#581`), so only the test plugin needs the rule.

## Bounds, and what they leave out

| Item | Bound in the model | In the code |
|---|---|---|
| Requests | 3 in `passes`, else 2. Each one opens one time | no limit |
| Pages | 4 in `passes`, else 2 | thousands |
| Layers of a pass | 4 with 2 decode passes, or 3 with 1 | 48 or more |
| New pages for each request in one decode pass | 1 | 2 with a shared tail |
| Threads that close | 1, and 2 in `lifecycle` and `fixed-f1-pixels` | 2 |
| Watchdog | 2 ticks of silence, 4 ticks in total, only in `watchdog` | 300 s and 1,800 s |

The model leaves these out:

- Checkpoints, the SSD spill and segments that grow or shrink. The suites `qsa-kv-slab`, `hy41-paged-kv` and `psi-contraction` have them.
- Speculative rows, appends, forks and holds. The suite `sched-fork-pd` has the forks, the holds and the rule that the server closes only active requests.
- Pages that two requests share. In the code a pause can free no page because another request still holds it, so one commit can pause two
  requests. In the model each pause frees at least one page. The suite `qsa-kv-slab` has the shared prefixes.
- State writes of destructors. `noFlushAfterPoison` covers the flush in `Finish`. A spill write that was queued before the poison can still end.
- A server worker that does not read its events. The model lets the worker empty the queue at any time while the server is open, so
  `sinkNeverSticks` is a statement about the close only.
- The room check of NemoChonk before a decode pass (`nemochonk_backend.h:1037-1041`). The model runs the pass in each case, so it has more orders than the code.
- The pages of a session that is destroyed. The model gives them back at the session step. In the code the pool goes with the engine.
- A plugin start that hangs, and an error of the sink callback.
- Progress. The model shows that bad states are out of reach. It does not show that each close ends. The two deadlines are the reason that it does.

## Conformance

`replay.py` builds a plugin from `plugin_v1.cc`, `crucible_c_api.cc`, `BatchCommandLoop`, `BatchSession` and `QsaUnifiedKvController`.
The device is host memory. Each build cuts two texts out of the engine and compiles them as they are. They are the layer loop with its
abort checks, and the body of `~BatchedServeLoop`. The driver loads the library with `dlopen`, runs the owner thread and stops it at each step of the trace.

After each step the driver compares these values with the model:

- the place of the thread, the count of unjoined threads and the mapping of the library
- the active requests in admission order, and their page counts
- the paused requests, the token lines, the poisoned state and the flush count

At the end it checks that nothing is left.

- Traces: 409 (400 random, 9 that reach a rare state), 13,875 steps. All agree. 371 of the 409 are different from each other.
  The traces have 33 pauses, and each one takes a prompt.
  10 pauses take the prompt that runs, in a decode pass between its layers. 23 pauses take a prompt that waits, in a step command.
- One run is written by hand, and it is the only run that pauses a decoder. One commit pauses a peer that comes later in the same step.
- `link_probe.py`: all 6 scenarios give the expected result. `crucible-ffi` and `sched/sync.rs` compile whole. The texts of
  `PluginServeLineLink` and `Closer` are cut out of the server at each build.
- `close-with-full-queue` holds the owner thread in the sink with a full event queue, and the close frees it.
- In each scenario that joins the owner thread, the last destructor of the thread runs while the server is inside the join. It reads the
  count of unjoined threads, and the count must still be 1.
- Code mutants: all 12 are caught by code that ran. `replay.py` catches the 9 in C++, and `link_probe.py` catches the 3 in Rust.
  The unchanged control passes both programs.
- `replay.py` also searches the Rust text for 40 steps in their order. This is a text check. It keeps the driver in line with the link.

The first replay corrected the model. The model said that glibc always keeps the library until the thread ends. The code showed that a
thread with no error text unmaps it at `dlclose`, which is also safe.

For these parts, the evidence is the model and the reading of the code:

- The NemoChonk family. Its layer loop needs the device.
- The watchdog and the silence limit (`sd_notify.rs`, `engine_wait.rs`). The text check covers only the call of `note_event` for each line
  in `plugin_link.rs`.
- The member order of the real backends (`RealServe`, `PluginBatchServe`). The probe backend copies the order of `RealServe`.

## Results

| Check | Result | States | Depth |
|---|---|---|---|
| `passes` | 13 of 13 properties hold | 1,056,068 | 56 |
| `lifecycle` | 13 of 13 properties hold | 307,180 | 44 |
| `watchdog` | 13 of 13 properties hold | 429,102 | 43 |
| `finding-f1-pixels` | `pixelsOutliveReads` fails, as expected | 437 | 10 |
| `fixed-f1-pixels` | 14 of 14 properties hold | 134,344 | 43 |
| `assume-tls-pins` | `codeStaysMapped` fails, as expected | 50 | 5 |
| `mutant-trunk-ignores-abort` | `noUseAfterFree` fails, as expected | 94,434 | 24 |
| `mutant-abort-not-set` | `noUseAfterFree` fails, as expected | 94,434 | 24 |
| `mutant-session-ignores-abort` | `noDeadRequest` fails, as expected | 62,835 | 22 |
| `mutant-pause-oldest` | `pauseIsLifo` fails, as expected | 31,539 | 20 |
| `mutant-pin-not-set` | `noUseAfterFree` fails, as expected | 107,977 | 24 |
| `mutant-pause-keeps-pages` | `pagesConserved` fails, as expected | 31,539 | 20 |
| `mutant-commit-to-paused-peer` | `noDeadRequest` fails, as expected | 126,682 | 25 |
| `mutant-close-inside-pass` | `noUseAfterFree` fails, as expected | 532 | 9 |
| `mutant-pass-state-stays` | `passEndsClean` fails, as expected | 85,283 | 23 |
| `mutant-engine-before-session` | `teardownOrdered` fails, as expected | 147 | 6 |
| `mutant-library-before-handle` | `teardownOrdered` fails, as expected | 711 | 8 |
| `mutant-handle-not-stopped` | `nothingLeaks` fails, as expected | 2,255 | 10 |
| `mutant-done-counts-as-join` | `finalizersAreSafe` fails, as expected | 3,850 | 11 |
| `mutant-exit-ignores-pass` | `finalizersAreSafe` fails, as expected | 1,363 | 9 |
| `mutant-handle-taken-twice` | `joinCounted` fails, as expected | 3,777 | 11 |
| `mutant-flush-after-poison` | `noFlushAfterPoison` fails, as expected | 55 | 5 |
| `mutant-sink-ignores-close` | `sinkNeverSticks` fails, as expected | 5,399 | 12 |
| `mutant-lines-do-not-count` | `watchdogIsFair` fails, as expected | 252 | 7 |
| `traces-base` | 13 of 13 properties hold | 64,723 | 55 |

## Platform rules

| Rule | Used by | Evidence |
|---|---|---|
| `dlclose` keeps a library that has a `thread_local` destructor to run on a live thread | `codeStaysMapped` | `conformance.cpp` checks the mapping after `dlclose` in each trace that ends the thread |
| `RTLD_NODELETE` keeps a library after the last `dlclose` | `loadPlugin` | `conformance.cpp` closes the last handle at the end of each trace with a resident library, and the library stays mapped |
| `_exit` runs no finalizer | `exitProcess` | Specified by POSIX. The scenario `close-in-pass` verifies the exit status 7 of `_exit` |

`RTLD_NODELETE` is a second guard in the server. `load_resident` also sets `close_on_drop` to false, so the link never calls `dlclose` for a real
plugin. The scenario `idle-close` shows that such a library is still mapped after the close of the server.

## Commands

- Run `quint verify --backend=tlc` (Quint 0.33.1) on `pluginShutdownPass.qnt` using the checks and invariants in `fv.json`. See
  [tests/formal/README.md](../README.md#how-to-run-checks).
- The check `passes` uses the specification as it is. For each other check, first apply the `replace` edits of its `base` and then its own.
- Run one `quint verify` command at a time on a machine, because Quint binds a local port.
- After a model change, regenerate `traces.itf.jsonl.gz` with `quint run --mbt`, using the `traces` settings in `fv.json`.
- List the covered files that changed with `git diff --name-only` against `syncCommit` in `fv.json`. Compare each change with the model, and then
  update `syncCommit`.

Run the conformance programs from the repository root. They use the CPU only:

```sh
python3 tests/formal/plugin-shutdown-pass/replay.py
python3 tests/formal/plugin-shutdown-pass/link_probe.py
python3 tests/formal/plugin-shutdown-pass/code_mutants.py --jobs 4
```
