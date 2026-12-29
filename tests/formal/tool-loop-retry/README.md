# Held tool calls, retry and grammar recovery

Parent: [tests/formal/README.md](../README.md).

A client must receive one answer. A retry must never replace output that the client has already received.
A loop must release its lease. A grammar that the server adds must not turn a valid request into an HTTP error.
A failure here can duplicate a tool call, keep a slot busy, or discard a reply.

These checks cross the parser, handler and worker boundaries.
A parser test alone cannot check the retry decision. A lease test alone cannot observe premature HTTP output.
Quint describes these boundaries. TLC checks every reachable event order within the bounds below.
The Rust tests replay the traces against the implementation.

## Finding: an implicit grammar ended the request

1. The server adds a lazy grammar for a non-strict NemoChonk tool in auto mode.
   See `structured.rs:1240-1249,1338-1350` and `structured/implicit.rs:1-2` under `rust/crucible-server/src/`.
2. After `[TOOL_CALLS]read`, only `[ARGS]` can follow. A negative infinity masks that token in the test row.
   The sampler excludes masked logits. Other tokens still have finite logits.
3. The CPU probe uses the production Tekken loader, XGrammar compiler and `ChooseKeyed`.
   With finite logits it selects token 32. After rollback, the masked row produces `constraint_dead_end`.
   See `engine/runtime/constraint_xgr.cc:959,1058-1135` and `engine/runtime/constraint.h:491-498,506-544`.
4. The NemoChonk backend reports an error for that lease (`engine/ffi/nemochonk_backend.h:1279-1313`).
   The engine removes the lease (`engine/ffi/nemochonk_serve.cc:546-619,674-678`).
   The adapter sends the generation, request ID and recoverable flag (`engine/ffi/plugin_batch_serve.h:323-348`).
   The HTTP test feeds the same error through the CPU batch fixture after two tokens.
   At `15c729e`, `sched/batch/command.rs:228-246` accepted the error and `sched/batch/events.rs:548-558` returned status 503.
   The real listener returned HTTP 503 instead of 200 (`handler.rs:203-219`).
5. Commit `8fbe702` (#506) drops the implicit constraint once. It returns the old slot and resumes the job with the committed prefix.
   The new open preserves the displayed request ID and uses the remaining token budget. A peer need not finish first.
   The HTTP test checks the two opens, the six remaining tokens and the final count of eight in both modes.
   The scheduler test covers a previous pause, a second dead end, explicit constraints and recoverable `kv_pool_busy:` errors.

The sampler input is synthetic. This test establishes reachability for an accepted sampler input, not the frequency of that input on a checkpoint.
The probe tests the CPU grammar and sampling code. The HTTP fixture supplies the protocol event separately.
The stream can already have HTTP 200 headers when an error occurs. A final SSE marker alone does not establish success.

## Model and results

`toolLoopRetry.qnt` cites the transition sites. `fv.json` lists every source and replacement.
The names in the last column omit `mutant-`. Each listed mutant violated the named property.

| Invariant | Promise | Model changes |
| --- | --- | --- |
| `leaseBalance` | Each open has one release or one live slot. | `no-close` |
| `noLeak` | Only a live attempt or a pending close can own a slot. | `no-cancel`, `probe-not-cancelled` |
| `bufferBoundary` | Only eager input exposes an unfinished call. | `ignore-buffer` |
| `closedCall` | A completed buffered call goes out. | `no-close-delta` |
| `guardBoundary` | At the limit, only a held call with the guard on triggers cancellation. | `guard-eager`, `guard-off`, `guard-exact`, `late-trigger` |
| `oneRetry` | A request tries at most one replacement. | `retry-again` |
| `noCorruption` | A retry cannot follow an exposed call or emit its own probe. | `retry-answered` |
| `allowedRetry` | A retry needs the option, at least 64 tokens and a stop or loop. | `retry-disabled`, `retry-short`, `retry-length` |
| `mustRetry` | An eligible failure gets a retry, even at exactly 64 tokens. | `skip-loop`, `skip-floor` |
| `quietProbe` | A probe cannot send a partial answer. | `leak-probe` |
| `cleanFallback` | If neither attempt completes a call, the server delivers the original fallback. | `accept-bad` |
| `validWins` | Only a valid replacement takes over. | `discard-valid` |
| `implicitContinues` | An implicit dead end does not return 503. | `defect-implicit-503` |
| `bareResume` | Recovery cannot restore the lost grammar. | `keep-grammar` |
| `explicitFails` | Explicit dead ends and `kv_pool_busy:` errors still fail the job. | `ignore-strict`, `ignore-pool` |

TLC checked 1,685 distinct states to depth 15. The fixed model passed all 15 invariants.
The two defect controls and 22 mutants gave the expected violations.
The implicit control reproduces the finding above.
The second control, `defect-header-before-499`, models the old adapter: it sent the tool header before it finished buffering the arguments.
That header made a replacement unsafe. The parser now holds the header too.

## Bounds and replay

- One request, one worker slot, one optional earlier call, one possible retry, and zero or two tokens before one implicit dead end.
  Modes cover Qwen4 eager and buffered Messages streams, whole chat replies and NemoChonk chat recovery.
  Eager input uses a complete string argument. Partial eager calls and lists are outside this bound.
  A prior tool can precede a buffered loop. The replay checks that the client receives only the prior tool.
- Status 503 means a job error. The pool control tests the Rust protocol response to a recoverable `kv_pool_busy:` error.
  The native NemoChonk decoder can pause or send `done` with `pool_limit` instead (`engine/ffi/nemochonk_backend.h:1548-1560`).
- The worker can process a cancellation before submission, after submission, or after the final reply.
  A grant requires a free slot. A terminal state can stutter only after the worker releases the slot.
  The normal path has no backward transition. This checks safety and bounded completion, not scheduling fairness.
- The model uses 63, 64 or 4,093 tokens after the thought. It assumes a supported tool, a complete thought and no stop string.
  The model groups a period of 12 tokens into a 2,047-token prefix and the decisive token. The Rust guard reads each real token.
  Its own tests cover narrow periods, other periods and resets. The model excludes arbitrary tokenization, several choices, process failure and competing clients.
- The handler replay uses the scripted jobs in `handler/tests/jobs.rs:42-57,215-272`.
  It samples actual writes at each job read and cancel. It checks emitted blocks, the replacement prompt, cancellation, retry counts and the final reply.
  A child test process sets `CRUCIBLE_EXACT=1` to avoid changing other tests.
- The slot replay drives `Batch` through `ScriptLink` (`sched/link.rs:603-616`).
  It checks active and free slots, completion epochs and cancellation after each action. It checks the actual prompt at each recovery open.
  The scheduler projection uses a stop token for normal release. The handler projection checks the full output and finish reason.
  These projections share the trace and cancellation observations, not a live engine. The separate HTTP test exercises both layers together.

The replay covers 272 ITF traces (256 random and 16 witnesses). The worker runs all 272.
The handler also runs the 133 traces with a completed reply. The remaining 139 end with a control error or cancellation before resume.
The mutant runner copies the source, compiles alternatives and enables one per process.
It requires a passing baseline and a failing replay. A compile error does not count as detection.

The replay caught all 27 Rust changes in a fresh single-branch clone.
They include the 22 changes in the table and both defect controls.
Three additional checks bypass the prior-call gate, report a cut as a stop, or repeat the thought during takeover.
The runner changes only the temporary copy. The replay caught the removal of the `answered` check on its own.

## Reproduce on a CPU

Start at the repository root.
Use Quint 0.33.1 for model verification and trace generation.
The CPU sampler probe needs CMake, Ninja, a C++20 compiler, and Python 3.

```sh
python3 -I tests/formal/tool-loop-retry/run_implicit_probe.py
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib -- replay_tool_loop_traces an_implicit_decode_dead_end an_implicit_dead_end_reopens_once
python3 -I tests/formal/tool-loop-retry/code_mutants.py
```

Run `quint verify --backend=tlc` on `toolLoopRetry.qnt` using the variants and invariants in `fv.json`.
Run `quint run --mbt` on `toolLoopRetry.qnt` using `fv.json` to rebuild `traces.itf.jsonl.gz`.
See [tests/formal/README.md](../README.md#how-to-run-checks).
Check covered-file drift against `syncCommit` in `fv.json` with `git diff --name-only`.
