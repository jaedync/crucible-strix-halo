# Chat tool streams

Parent: [Formal verification models](../README.md).

A parser must give the same text, reasoning, calls and finish reason for every split of the same input.
A split fault can expose a control tag, lose text, duplicate a call or change the finish reason.

[The Quint model](chatToolStream.qnt) and [the check record](fv.json) cover commit `801ea9471a7019d8ed0e55846e78b7a97e83ab17`.
Template tests check the input format. A complete call test checks one parse.
Neither check covers the transition from a partial value to a final call across all modeled splits.
TLC explores every permitted partition of each input. Quint generates traces for [the Rust replay](../../../rust/crucible-chat/tests/chat_tool_stream_model.rs).

## What one stream does

Short file names in this section and the findings refer to `rust/crucible-chat/src`.

1. Open one parser. Qwen4 (Q) and Hy4 (H) use `ThinkSplitter` and `ToolOutput` (`thinking.rs:23-35`, `rust/crucible-chat/src/tools/output.rs:500-525`).
   GLM-5.3 (G) and Muse-Glimmer (M) use `Glm5NextStreamParser` and `MuseGlimmerStreamParser` (`glm5next.rs:1213-1232`, `muse_glimmer.rs:687-717`).
2. Feed nonempty slices until input ends. Preserve proper tag prefixes (`rust/crucible-chat/src/tools/mod.rs:99-113`, `thinking.rs:66-76`).
   The XML parsers stream names and argument fragments (`rust/crucible-chat/src/tools/stream.rs:220-257,393-447`, `rust/crucible-chat/src/tools/hy4_stream.rs:89-132,230-248`).
   Strict JSON can contain literal end tags (`rust/crucible-chat/src/tools/frame.rs:158-264`, `rust/crucible-chat/src/tools/hy4_frame.rs:18-48`, `glm5next.rs:1101-1184`).
3. For G and M, distinguish decoded end markers from stop IDs (`glm5next.rs:1242-1258`, `muse_glimmer.rs:738-758`).
   With `ignore_eos`, literal markers remain text. For a stop ID, the parser removes the matching suffix but keeps earlier bytes.
   Muse checks the entire ATEM segment before it publishes any calls (`muse_glimmer.rs:361-417,458-557,1011-1040`).
4. For XML `tail` inputs, complete the last tag with `feed_tail` (`rust/crucible-chat/src/tools/output.rs:788-794`).
5. Call `finish` at end of file (EOF). Check the message and incremental output separately.
   For malformed XML, the parser returns the original input as fallback content. The parser keeps prior deltas and omits calls from the final message (`rust/crucible-chat/src/tools/output.rs:812-829`).
   G and M retain earlier complete calls and report a later cut (`glm5next.rs:1261-1300`, `muse_glimmer.rs:776-843`).
6. Call `finish` again. Feed `!` to the same parser.

## Properties

Each name in the last column omits `mutant-` from `fv.json`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `chunkInvariance` | Each prefix matches one fresh feed of the same bytes. | `drop-prefix` |
| `noTagLeakage` | Visible text and reasoning exclude active tags. | `leak-open` |
| `losslessPlainTextFlush` | The parser releases unmatched prefixes on mismatch or EOF. | `drop-tail` |
| `boundedHoldback` | Pending and rescanned bytes stay below the delimiter length. | `retain-prose` |
| `callMonotonicity` | Completed calls keep their order and consecutive indices from zero. | `wrong-index`, `one-call` |
| `atemRejectsDuplicateParamAndAttr` | Duplicate ATEM keys or `name` attributes fail the batch. | `duplicate-key`, `duplicate-name` |
| `atemPreservesLiteralCloseInJson` | Strict JSON keeps `</atem:parameter>` without crossing ATEM boundaries. | `first-close`, `merge-sibling`, `merge-invoke`, `merge-wrapper`, `first-only` |
| `atemInterInvokeGarbageRejected` | Leading preamble passes; inter-invoke text fails the batch. | `accept-gap`, `ban-preamble` |
| `ignoreEosParity` | End markers stop normal feeds. Ignore mode preserves subsequent framing. | `stop-ignored`, `keep-id`, `no-inject`, `stop-in-call` |
| `segmentRouting` | Headers and think tags route reasoning, content, and tools. | `wrong-recipient`, `skip-thought` |
| `valueFraming` | The correct delimiter closes each value. EOF and length cuts have distinct outcomes. | `lost-escape`, `raw-json`, `run-truncated`, `skip-eof`, `drop-json` |
| `incompletePolicy` | Cut calls report errors and set the required finish reason. | `empty-open`, `cut-stop` |
| `rejectMalformed` | Nested calls and duplicate XML or GLM keys fail without calls. | `glm-repeat` |
| `prefixDrained` | Finish drains held prefixes and ATEM bodies. | `keep-pending` |
| `finishIdempotence` | A second `finish` emits no extra call deltas. | `repeat-tail` |
| `finishDrainsAndSilences` | Finish sets a reason and closes the segment. Late feeds emit nothing. | `resume` |

[The temporal check](temporal.py) checks `returns`: every fair path reaches `done` under weak fairness of `work`.
In the negative control, the driver loses EOF while it holds a prefix. TLC finds an infinite wait in `hung`.
This checks progress of the bounded driver, not termination of arbitrary Rust code.

## Findings at the sync commit

Six properties fail in the original model. The replay checks the observed results at `801ea94`.
The `fixed` check assumes the changes below. It changes the model only.

### 1. A split after a padded Hy4 name stops live deltas

1. Start a Hy4 block with `<tool_calls:opensource><tool_call:opensource>f` and 25 spaces.
2. Append `<arg_key:opensource>x</arg_key:opensource><arg_value:opensource>雪</arg_value:opensource></tool_call:opensource></tool_calls:opensource>`.
3. Feed it whole. The parser sends five deltas before EOF.
4. Split after the spaces. The parser defers the whole call until EOF (`witnessHGap`).

Before the next tag arrives, `hy4_function` counts trailing spaces against the name limit (`rust/crucible-chat/src/tools/hy4_stream.rs:21-23,89-99`).
The name plus 24 spaces exceeds `1 + 23`. The stream stops (`rust/crucible-chat/src/tools/stream.rs:189-196`), but the final parser trims spaces (`rust/crucible-chat/src/tools/hy4.rs:115-121`).
Count the name separately from whitespace and a partial tag. Keep the bound on name characters.

### 2. The same split changes the finish reason

1. Cut that input after `<arg_value:opensource>雪`.
2. Feed it whole. Call `finish("stop")`. The parser emits `{"x":"雪` and returns `length`.
3. Split after the 25 spaces. The parser emits no arguments and returns `stop` (`witnessHGapCut`).

Both inputs give `incomplete_call` (`rust/crucible-chat/src/tools/hy4.rs:171-179`). Only the first starts a call before fallback (`rust/crucible-chat/src/tools/hy4_stream.rs:103-131`, `rust/crucible-chat/src/tools/output.rs:797-799,816-824`).
The name fix preserves this distinction between started and unstarted calls without making the result depend on the split.

### 3. The XML parsers rescan spaces between calls

1. Feed one empty call for `f`. Keep the Hy4 block open.
2. Feed 24 spaces, then another call (`witnessQSpaces`, `witnessHSpaces`).
3. Feed each space separately on a fresh stream. The two cursors each inspect 1 through 24 bytes, or 300 bytes total.

Both cursors stay at the first call end until a complete tag arrives (`rust/crucible-chat/src/tools/stream.rs:202-217`, `rust/crucible-chat/src/tools/hy4_stream.rs:58-76`).
This exceeds the 11-byte and 24-byte delimiter limits. Advance past whitespace even when the next tag is incomplete.
Keep the full `calls_text` for final validation (`rust/crucible-chat/src/tools/output.rs:697-698`, `rust/crucible-chat/src/tools/hy4.rs:222-224`). This finding concerns repeated scans, not another copy of that text.

### 4. Qwen4 retains an incomplete opener

1. Feed prose followed by `<tool_c`. Call `finish("stop")`.
2. Inspect the fallback message and `pending`. Both contain `<tool_c` (`witnessQPrefix`).

The parser returns `incomplete_call` before it drains `pending` (`rust/crucible-chat/src/tools/output.rs:700-708,812-825,1005-1011`).
Drain the prefix after the parser copies the fallback text. Preserve the diagnostic and cache the first result.

### 5. A second XML finish repeats call deltas

1. Feed the split Hy4 call from finding 1. Call `finish("stop")` twice.
2. Each result includes a whole call with a new ID (`witnessHGap`).
3. Alternatively, split the outer close after `</tool_c`. Supply the remaining bytes with `feed_tail`.
4. Call `finish("stop")` twice. Both results repeat the same suffix on index zero.

The suffix is `{}` for the empty Qwen4 call and `}` for the Hy4 string call (`witnessQTail`, `witnessHTail`).
The final IDs stay the same in these two cases. The continuation deltas carry no ID.
`feed_tail` stops live deltas. Reconciliation uses the original sent bytes on each finish (`rust/crucible-chat/src/tools/output.rs:788-793,851-887`, `rust/crucible-chat/src/tools/hy4.rs:156`).
Cache the final message and reason. Return empty deltas on later finishes.

### 6. XML parser stacks accept late feeds

1. Feed plain text, an open thought or the unsplit cut call from finding 2.
2. Flush the thought. Finish twice. Feed `!`.
3. Plain text gains `!`. Qwen4 fallback from finding 4 releases `<tool_c!`.
4. An open thought gains `!` as reasoning. The cut Hy4 string gains `!` as argument data.

See `witnessLateThought` and `witnessLateArgument`. The feed paths remain active (`thinking.rs:43-76,81-87`, `rust/crucible-chat/src/tools/output.rs:686-723`, `rust/crucible-chat/src/tools/hy4.rs:220-243`, `rust/crucible-chat/src/tools/hy4_stream.rs:230-248`).
Close the entire stack at EOF and ignore subsequent feeds. G and M already do this (`glm5next.rs:1244-1246,1281`, `muse_glimmer.rs:740-742,818`).

## Bounds and caller behavior

Each of the 68 profiles selects one family, a list of atoms and an EOS policy.
Each atom represents a fixed UTF-8 fragment, from one character to a complete call component.
The longest input uses 18 atoms. The model limit is 19 atoms and two calls.
TLC checks all 256,184 permitted partitions. For `n` atoms, each of the `n - 1` internal boundaries can separate feeds.
An initial stop ID must have its own feed. A decoder tail uses a separate action.
TLC combines paths that reach the same state. The graph depth is the longest shortest path, not the longest partition.

- XML uses a strict tool `f` with string `x` and object `j`. The request allows parallel calls with `auto` choice and a constraint.
  The replay uses text delimiters for reasoning, live deltas and `whole=false`.
- G starts in content. G and M use both EOS settings and no schema.
  The GLM `defer` case keeps an open JSON string until EOF, then emits its raw value (`glm5next.rs:1142-1157,1261-1265`).
  The `reverse` case puts a literal value close before a literal call close in nested JSON.
- The plain delimiter lengths are 11 bytes for Q, 23 for H, 15 for G and 21 for M.
  H also checks a 24-byte block close. A possible recipient header has a separate limit (`muse_glimmer.rs:106,919-967`).
  The model abstracts complete values, schema checks and JSON spans. It excludes arbitrary inputs, other schemas and EOF at unlisted prefixes.

These findings concern the parser APIs. They do not establish an HTTP failure.
Server paths below start at `rust/crucible-server/src`.
The strict Hy4 grammar places arguments directly after the name and uses an empty separator (`structured/hy4.rs:38-48,74-82`).
Qwen4 uses newline framing (`structured.rs:952-968,1016-1022`).
The server uses `ToolOutput` for GLM tools. It can supply Muse definitions and a thinking end ID (`response.rs:268-303,639-662`).
The XML completion path calls `feed_tail` before one `finish` (`response.rs:875-936`). The second finish and late feed test direct reuse.
The replay excludes tokenization, HTTP, stop filters, retries, lenient parsing and concurrent writers.

## Replay and results

| Check | Result |
| --- | --- |
| Original model | Six properties have counterexamples. The other ten hold in 862 distinct states. |
| Proposed fixes | All 16 properties hold in 832 distinct states. Both searches reached depth seven. |
| Model mutants | Each of the 32 changes breaks its target property under the fix assumptions. |
| Termination | All fair paths reach completion in the original model. TLC checked 862 distinct states. |
| Lost EOF | TLC found a stuttering counterexample in 846 distinct states. |
| Rust replay | All 376 traces passed, with 8,115 states and all eight actions. |
| Rust mutants | The control passed. All 40 changes caused a trace mismatch. |

[The trace archive](traces.itf.jsonl.gz) contains 320 random walks and 56 named witnesses at `801ea94`.
Each trace has up to 23 steps, with seed `0x5eed`.
The replay reads `mbt::actionTaken` and `mbt::nondetPicks`. It checks each channel in order, not the number of fragments per feed.
It compares joined text, reasoning, names, indices, argument bytes, diagnostics, stop flags and final messages.
Fresh IDs can differ across runs. Within a run, the replay checks uniqueness and correspondence with the final message.
It checks public pending text and call status. It finishes clones to inspect native text and reasoning prefixes.
For each profile it also compares whole input, single Unicode scalars and every single cut. These checks cover 6,685 internal cuts.
The Hy4 checks assert the exact range of cuts that change the result.

[The mutation runner](code_mutants.py) builds an external copy once and enables one fault per process.
The control measures both cursors on one scalar run per family. It confirms 300 bytes per 24 spaces.
Only a `MISMATCH trace <n>, step <k>` test failure counts. Build failures and timeouts fail the run.
The runner checks all 32 model changes and eight additional Rust faults:

- `wrong-brace`, `lost-string`, `skip-call` (`rust/crucible-chat/src/tools/stream.rs`).
- `skip-hy-key`, `drop-hy-value` (`rust/crucible-chat/src/tools/hy4_stream.rs`), `hy-open-block` (`rust/crucible-chat/src/tools/hy4_frame.rs`).
- `early-outer` (`rust/crucible-chat/src/tools/frame.rs`), `stop-before-body` (`muse_glimmer.rs`).

## Reproduce

Set `FV` to the path of `fv.mjs`.
Install `gzip` for ITF replay.
Run from the repository root.

```sh
record=tests/formal/chat-tool-stream/fv.json
node "$FV" setup
node "$FV" drift "$record"
node "$FV" check "$record" --workers 1
python3 tests/formal/chat-tool-stream/temporal.py
cargo test --manifest-path rust/Cargo.toml --locked --offline -p crucible-chat --test chat_tool_stream_model
python3 tests/formal/chat-tool-stream/code_mutants.py
```

Run `node "$FV" traces "$record"` to regenerate traces.
Pass `--work <dir>` to `code_mutants.py` for external scratch.
These checks used Quint 0.33.1, one TLC worker and a 2 GiB heap.
[The temporal script](temporal.py) binds a free loopback port (`--server-endpoint=localhost:<port>`).
For safety checks we used an isolated Quint launcher. It set a free loopback port, `JVM_ARGS=-Xmx2G` and `maxHeap=-Xmx2G`.
