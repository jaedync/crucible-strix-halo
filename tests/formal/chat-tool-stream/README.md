# Chat tool streams

Parent: [Formal verification models](../README.md).

A parser must give the same text, reasoning, calls and finish reason for every split of the same input.
A split fault can expose a control tag, lose text, duplicate a call or change the finish reason.

[The Quint model](chatToolStream.qnt) and [the check record](fv.json) cover commit `b1abe01961f1f36f135912f39fd9aaa515bd56d3`.
Template tests check the input format. A complete call test checks one parse.
Neither test checks the transition from a partial value to a final call across all modeled splits.
TLC checks every allowed partition of each input.
Quint generates traces for [the Rust replay](../../../rust/crucible-chat/tests/chat_tool_stream_model.rs).

## What one stream does

Short file names in this document refer to `rust/crucible-chat/src`, except where a section names a different root.

1. Open one parser.
   Qwen4 (Q) and Hy4 (H) use `ThinkSplitter` and `ToolOutput` (`thinking.rs:25-38`, `rust/crucible-chat/src/tools/output.rs:502-528`).
   GLM-5.3 (G) and Muse-Glimmer (M) use `Glm5NextStreamParser` and `MuseGlimmerStreamParser` (`glm5next.rs:1213-1232`, `muse_glimmer.rs:687-717`).
2. Feed nonempty slices until the input ends.
   Each parser keeps proper tag prefixes (`rust/crucible-chat/src/tools/mod.rs:99-113`, `thinking.rs:68-78`).
   The XML parsers stream function names and argument fragments (`rust/crucible-chat/src/tools/stream.rs:226-263,399-453`, `rust/crucible-chat/src/tools/hy4_stream.rs:89-138,237-254`).
   Strict JSON values can contain literal end tags (`rust/crucible-chat/src/tools/frame.rs:158-264`, `rust/crucible-chat/src/tools/hy4_frame.rs:18-48`, `glm5next.rs:1101-1184`).
3. For G and M, separate decoded end markers from stop IDs (`glm5next.rs:1242-1258`, `muse_glimmer.rs:738-758`).
   With `ignore_eos`, literal end markers stay in text.
   For a stop ID, the parser removes the matching suffix and keeps earlier bytes.
   Muse checks the full ATEM segment before it emits any calls (`muse_glimmer.rs:361-417,458-557,1011-1040`).
4. For XML `tail` and `deferred` inputs, feed the final suffix with `feed_tail` (`rust/crucible-chat/src/tools/output.rs:791-800`).
5. Call `finish` at end of file (EOF).
   Check the final message and incremental output separately.
   For malformed XML, the parser returns the original input as fallback content.
   The parser keeps earlier deltas, drains held prefixes and excludes calls from the final message (`rust/crucible-chat/src/tools/output.rs:814-852`).
   G and M keep earlier complete calls and report a later cut (`glm5next.rs:1261-1300`, `muse_glimmer.rs:776-843`).
6. Call `finish` a second time.
   Feed `!` to the same parser.

## Properties

The check record defines `at-sync` and 38 single-fault checks.
Each name in the last column leaves out the `mutant-` prefix from `fv.json`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `chunkInvariance` | Each prefix matches one fresh feed of the same bytes. | `pad-name`, `drop-prefix` |
| `noTagLeakage` | Visible text and reasoning exclude active tags. | `leak-open` |
| `losslessPlainTextFlush` | The parser releases unmatched prefixes on mismatch or EOF. | `drop-tail` |
| `boundedHoldback` | Pending and rescanned bytes stay below the delimiter length. | `rescan-spaces`, `retain-prose` |
| `callMonotonicity` | Completed calls keep their order and consecutive indices from zero. | `wrong-index`, `one-call` |
| `atemRejectsDuplicateParamAndAttr` | Duplicate ATEM keys or `name` attributes fail the batch. | `duplicate-key`, `duplicate-name` |
| `atemPreservesLiteralCloseInJson` | Strict JSON keeps `</atem:parameter>` without crossing ATEM boundaries. | `first-close`, `merge-sibling`, `merge-invoke`, `merge-wrapper`, `first-only` |
| `atemInterInvokeGarbageRejected` | Leading preamble passes, and inter-invoke text fails the batch. | `accept-gap`, `ban-preamble` |
| `ignoreEosParity` | End markers stop normal feeds. Ignore mode keeps later framing. | `stop-ignored`, `keep-id`, `no-inject`, `stop-in-call` |
| `segmentRouting` | Headers and think tags route reasoning, content and tools. | `wrong-recipient`, `skip-thought` |
| `valueFraming` | The correct delimiter closes each value. EOF and length cuts have different outcomes. | `lost-escape`, `raw-json`, `run-truncated`, `skip-eof`, `drop-json` |
| `incompletePolicy` | Cut calls report errors and set the expected finish reason. | `pad-cut`, `empty-open`, `cut-stop` |
| `rejectMalformed` | Nested calls and duplicate XML or GLM keys fail with zero calls. | `glm-repeat` |
| `prefixDrained` | Finish drains held prefixes and ATEM bodies. | `keep-fallback`, `keep-pending` |
| `finishIdempotence` | A second `finish` emits zero extra call deltas. | `repeat-xml`, `repeat-tail` |
| `finishDrainsAndSilences` | Finish sets a reason and closes the segment. Late feeds emit empty output. | `reopen-xml`, `resume` |

[The temporal check](temporal.py) checks `returns`: every fair path reaches `done` under weak fairness of `work`.
In the negative control, the driver loses EOF while it holds a prefix.
TLC finds an infinite wait in `hung`.
This check covers progress of the bounded driver and excludes termination of general Rust code.

## Fixed behaviors at the sync commit

All 16 properties hold at the sync commit. The following cases reproduce the six failures at `8dd7a77`.
[The direct tests](../../../rust/crucible-chat/src/tools/stream_tests.rs) check these cases in Rust.
In Quint, `FIXED = true` enables `BOUND_NAME`, `CONSUME_SPACES`, `DRAIN_PREFIX` and `CLOSE_XML`.
Six regression checks disable one flag at a time. Two properties depend on the name bound. Two depend on XML closure.

### 1. Padded Hy4 names keep live deltas

Feed `<tool_calls:opensource><tool_call:opensource>f`, 25 spaces and `<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>雪</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
Both a whole feed (`witnessHGapWhole`) and a split after the spaces (`witnessHGap`) send five live deltas before EOF.
`hy4_function` skips new whitespace and holds only a possible tag suffix (`rust/crucible-chat/src/tools/hy4_stream.rs:89-105`).
It trims the name as `parse_call` does (`rust/crucible-chat/src/tools/hy4.rs:115-121`).
Only the trimmed name counts against the longest advertised name.
Mutant `pad-name` breaks `chunkInvariance`.

### 2. Cut calls after padded Hy4 names keep `length`

Cut the padded Hy4 call after `<arg_value:opensource>雪`.
Call `finish("stop")`.
With or without a split after the spaces, the parser streams `{"x":"雪` and returns `length`.
The two witnesses are `witnessHGapCut` and `witnessLateArgument`.
`hy4_function` stays active across the padding (`rust/crucible-chat/src/tools/hy4_stream.rs:89-115`).
`start_call` and `hy4_string` emit deltas before EOF (`rust/crucible-chat/src/tools/hy4_stream.rs:118-138,237-254`).
`parse_block` returns `incomplete_call` (`rust/crucible-chat/src/tools/hy4.rs:171-179`).
`finish_once` checks `streamed_calls_started` and returns `length` (`rust/crucible-chat/src/tools/output.rs:803-805,835-849`).
Mutant `pad-cut` breaks `incompletePolicy`.

### 3. XML cursors scan inter-call spaces once

Feed one empty call for `f`, 24 spaces and a second call (`witnessQSpaces`, `witnessHSpaces`).
For Hy4, keep the tool block open across the gap.
On single-byte feeds, `between` (`rust/crucible-chat/src/tools/stream.rs:209-223`) and `tag_ahead` (`rust/crucible-chat/src/tools/hy4_stream.rs:56-76`) advance `self.pos` past leading whitespace.
Each cursor advances even without a complete tag and scans 1 byte per space feed, or 24 bytes total.
The shared `ToolOutput::feed` keeps all call bytes in `calls_text` for final validation (`rust/crucible-chat/src/tools/output.rs:689-726`).
Mutant `rescan-spaces` breaks `boundedHoldback`.

### 4. Qwen4 drains an incomplete opener on fallback

Feed prose followed by `<tool_c`.
Call `finish("stop")` (`witnessQPrefix`).
`parse_calls` detects the `<tool` prefix and returns `incomplete_call` (`rust/crucible-chat/src/tools/output.rs:1026-1033`).
`finish_once` builds the fallback text from `content`, `calls_text` and `pending`, records `incomplete_call` and clears `pending` (`rust/crucible-chat/src/tools/output.rs:833-849`).
The fallback message contains `<tool_c`, `pending` is empty and `finish` returns `stop`.
Mutant `keep-fallback` breaks `prefixDrained`.

### 5. Repeated XML finishes return the cached result

Split the closing tag after `</tool_c`. Pass the rest to `feed_tail` (`witnessQTail`, `witnessHTail`).
The first finish supplies the missing `{}` for Qwen4 or `}` for Hy4.
The same cache protects live calls (`witnessHGap`).
For `witnessHDeferred`, feed `<tool_calls:opensource><tool_call:opensource>`.
Then pass `f</tool_call:opensource></tool_calls:opensource>` to `feed_tail`.
`feed_tail` stops live deltas (`rust/crucible-chat/src/tools/output.rs:791-800`).
The first `finish("stop")` emits the whole call with one fresh ID (`rust/crucible-chat/src/tools/output.rs:874-910`, `rust/crucible-chat/src/tools/hy4.rs:156`).
`ToolOutput::finish` caches the first assistant message and finish reason in `self.finished` (`rust/crucible-chat/src/tools/output.rs:814-827`).
A second `finish("length")` returns that cached message, original call ID and finish reason with empty deltas.
Mutant `repeat-xml` breaks `finishIdempotence`, and code mutant `fresh-id` tests the cached ID of `witnessHDeferred`.

### 6. EOF closes the XML stack and silences late feeds

After `ThinkSplitter::flush` and two `ToolOutput::finish` calls, a late `!` feed emits empty output.
`witnessQPlain`, `witnessHPlain` and `witnessQPrefix` check plain text and fallback.
`witnessLateThought` and `witnessLateArgument` check an open thought and a cut Hy4 argument.
`ThinkSplitter::flush` sets `self.closed` so later `feed` calls return empty strings (`thinking.rs:45-49,85-92`).
`ToolOutput::finish` sets `self.finished` and calls `stream.close()` (`rust/crucible-chat/src/tools/output.rs:814-827`).
Later `ToolOutput::feed` and `ToolOutput::feed_tail` calls return early (`rust/crucible-chat/src/tools/output.rs:689-692,791-794`).
`ToolCallStream::close` sets `State::Closed` and keeps `stopped` unchanged, so `advance_marked` exits immediately (`rust/crucible-chat/src/tools/stream.rs:145-168`).
Both XML families match GLM-5.3 and Muse-Glimmer (`glm5next.rs:1244-1246,1281`, `muse_glimmer.rs:740-742,818`).
Mutant `reopen-xml` breaks `finishDrainsAndSilences`.

## Bounds and caller behavior

Each of the 69 profiles selects one family, a list of atoms and an EOS policy.
Each atom is a fixed UTF-8 fragment, from one character to a complete call component.
The longest input uses 18 atoms. The model limit is 19 atoms and two calls.
TLC checks all 256,188 allowed partitions.
For `n` atoms, each of the `n - 1` internal boundaries can separate feeds.
An initial stop ID must have its own feed. A decoder tail uses a separate action.
TLC combines paths that reach the same state.
The graph depth is the longest shortest path, not the longest partition.

- XML uses a strict tool `f` with string `x` and object `j`.
  The request allows parallel calls with `auto` choice and a constraint.
  The replay uses text delimiters for reasoning, live deltas and `whole=false`.
- G starts in content. G and M use both EOS settings and no schema.
  The GLM `defer` case keeps an open JSON string until EOF, then emits its raw value (`glm5next.rs:1142-1157,1261-1265`).
  The `reverse` case puts a literal value close before a literal call close in nested JSON.
- Plain delimiter lengths are 11 bytes for Q, 23 for H, 15 for G and 21 for M.
  H also checks a 24-byte block close.
  A possible recipient header has a separate limit (`muse_glimmer.rs:106,919-967`).
  The model abstracts complete values, schema checks and JSON spans.
  It excludes unlisted inputs, other schemas and EOF at unlisted prefixes.

This suite checks the parser APIs directly.
Server paths below start at `rust/crucible-server/src`.
The strict Hy4 grammar puts arguments directly after the name and uses an empty separator (`structured/hy4.rs:38-48,74-82`).
Qwen4 uses newline framing (`structured.rs:1093-1109,1158-1163`).
The server uses `ToolOutput` for GLM tools.
It can supply Muse definitions and a thinking end ID (`response.rs:268-303,639-662`).
The XML completion path calls `feed_tail` before one `finish` (`response.rs:875-936`).
The second `finish` and late feed test direct API reuse.
The replay excludes tokenization, HTTP, stop filters, retries, lenient parsing and concurrent writers.

## Replay and results

| Check | Result |
| --- | --- |
| `at-sync` | All 16 properties hold in 874 distinct states at depth 7. |
| Model mutants | Each of the 38 single-fault checks breaks its target property from `at-sync`. |
| Termination | All fair paths reach `done` in `at-sync`. TLC checked 874 distinct states. |
| Lost EOF | TLC found a stuttering counterexample in 858 distinct states. |
| Rust replay | All 377 traces passed, with 8,123 states and all eight actions. |
| Complete Rust probe | A separate Rust probe passed all 256,188 partitions and 2,276,144 prefix checks. |
| Rust mutants | The control passed. All 52 changes caused a trace mismatch. |

[The trace archive](traces.itf.jsonl.gz) contains 320 random walks and 57 named witnesses at `b1abe01961f1f36f135912f39fd9aaa515bd56d3`.
Each trace has up to 23 steps, with seed `0x5eed`.
The replay reads `mbt::actionTaken` and `mbt::nondetPicks`.
It checks each channel in order, not the number of fragments per feed.
It compares joined text, reasoning, names, indices, argument bytes, diagnostics, stop flags and final messages.
Fresh IDs can differ across runs.
Within one run, the replay checks ID uniqueness and exact match with the final message.
It checks public pending text, call status and closed XML methods after EOF.
It finishes clones to inspect native text and reasoning prefixes.
For each of the 69 profiles, it compares whole input, single Unicode scalars and every single cut.
These checks cover 6,729 internal cuts.
For Hy4 `gap` and `gapCut`, every split keeps the stream active and matches the whole feed.
The separate probe enumerated the boundary masks for each profile. It compared each live prefix with one fresh feed and each final result with ITF.

[The mutation runner](code_mutants.py) builds an external copy once and enables one fault per process.
The control instruments both XML cursors on one scalar run per family.
Each meter measured 1 byte per space feed, or 24 bytes per family.
The private build also checks the cursor position after each live step between calls.
Only a `MISMATCH trace <n>, step <k>` test failure counts.
Build failures and timeouts fail the run.
The runner checks 52 Rust faults. It covers all 38 model checks and these 14 additional faults:

- `wrong-brace`, `lost-string`, `skip-call` (`rust/crucible-chat/src/tools/stream.rs`).
- `skip-hy-key`, `drop-hy-value`, `rescan-hy4` (`rust/crucible-chat/src/tools/hy4_stream.rs`).
- `hy-open-block` (`rust/crucible-chat/src/tools/hy4_frame.rs`), `early-outer` (`rust/crucible-chat/src/tools/frame.rs`).
- `fresh-id`, `reopen-tail`, `reopen-argument` (`rust/crucible-chat/src/tools/output.rs`).
- `reopen-thought`, `reopen-answer` (`thinking.rs`), `stop-before-body` (`muse_glimmer.rs`).

## Reproduce

Set `FV` to the path of `fv.mjs`.
Install `gzip` for ITF replay.
Run these commands from the repository root.

```sh
record=tests/formal/chat-tool-stream/fv.json
node "$FV" setup
node "$FV" drift "$record"
JVM_ARGS=-Xmx2G node "$FV" check "$record" --workers 1
python3 tests/formal/chat-tool-stream/temporal.py
cargo test --manifest-path rust/Cargo.toml --locked --offline -p crucible-chat --lib stream_tests::
cargo test --manifest-path rust/Cargo.toml --locked --offline -p crucible-chat --test chat_tool_stream_model
python3 tests/formal/chat-tool-stream/code_mutants.py
```

Run `node "$FV" traces "$record"` to regenerate traces.
Pass `--work <dir>` to `code_mutants.py` to set an external scratch directory.
These checks used Quint 0.33.1, one TLC worker and a 2 GiB heap.
[The temporal script](temporal.py) binds a free loopback port (`--server-endpoint=localhost:<port>`).
For safety checks, we used an isolated Quint launcher. It set a free loopback port, `JVM_ARGS=-Xmx2G` and `maxHeap=-Xmx2G`.
