# Response stream

Parent: [Formal verification models](../README.md).

A chat reply must give the same text, calls, finish reasons and counts in server-sent events (SSE) and JSON.
Each choice must stay within `max_tokens` and withhold stop sequences. Each modeled choice has at most one thought.
A fault can expose a stop string, lose held text at end of file (EOF), miscount tokens or end a reply early.

[The Quint model](responseStream.qnt) and [the check record](fv.json) cover commit `b1abe01`.
The server closes each XML stream once. Later parser calls fall outside this model.
A parser test alone cannot check how a forced close affects token counts after a continuation.
A relay test alone cannot detect a lost prefix. TLC checks every permitted order within the stated bounds.
Quint also generates traces for [the Rust replay](../../../rust/crucible-server/tests/response_stream_model.rs).

## What one request does

Server paths in this document start at `rust/crucible-server/src`. Chat paths start at `rust/crucible-chat/src`.

1. The handler plans the prompt and computes `ThinkCap` (`handler.rs:956-964`, `service.rs:666-676,753-764`, `thinking.rs:149-179`).
   The replay enables the loop guard for open thinking with close IDs (`handler/pro.rs:303-306`, `service.rs:698-708`).
   Single-choice requests submit one job directly (`handler.rs:1005-1028`). Multi-choice requests spawn one worker thread per choice (`handler/choices.rs:141-198`).
2. `build_job` sets `max_tokens` and `stop_ids` on the job payload (`sched/backend/submit.rs:663-675`, `sched/job.rs:427-433`).
   When `ignore_eos` is true, `stop_ids` is empty. The batch backend keeps the full `max_tokens` (`sched/batch_backend.rs:631`).
   Each token uses one position. An end-of-sequence (EOS) stop takes priority at the limit (`sched/batch/events.rs:149-175`, `service.rs:265-293`).
3. `CompletionResponse::token` decodes each token and passes text to `ThinkSplitter` (`response.rs:603-615,640-656`).
   Text mode holds partial `</think>` prefixes, while ID mode closes thinking only on `end_id` (`thinking.rs:45-78`).
   While thinking is open, each token, including the close token, increments `reasoning_tokens`. Only answer text enters `StopSequences`.
4. `StopSequences` runs per-character Knuth-Morris-Pratt (KMP) matching over four stop strings (`stop.rs:43-142`).
   On simultaneous matches, the earliest match start wins and clears held text (`stop.rs:120-131`).
   A stopped filter ignores further feeds (`stop.rs:97-100`). A text stop ends the choice without another read (`handler.rs:1118-1120,1228-1234`).
5. After an ordinary thinking token, the handler checks `ThinkCap` before `ThinkingLoopGuard` (`handler.rs:1122-1166`).
   The cap takes priority. `ThinkingLoopGuard` observes only open thinking tokens and triggers at most once on Rule A or Rule B (`thinking_loop.rs:30-49,96-107,121-190`).
   `close_thinking` uses only `end_id` when the full close needs more than half the remaining positions (`handler.rs:1385-1462`).
   It injects the close within remaining `max_tokens`, records closure when complete, and submits a continuation if room remains.
   A natural close clears the job cap (`handler.rs:1115-1117`). Only a complete forced close sets `reasoning_closed_by` and `reasoning_closed_at`.
   The handler tests the phase before `observe`. It does not call `disable()` on a natural close.
6. On engine `done` or early stop, `conclude` flushes both `ThinkSplitter` and `StopSequences` (`response.rs:877-908`, `thinking.rs:85-92`, `stop.rs:144-148`).
   A matched stop sets `finish_reason` to `"stop"`. Valid lenient tool calls set `"tool_calls"` (`response.rs:908-938`, `rust/crucible-chat/src/tools/output.rs:812-868`, `rust/crucible-chat/src/tools/lenient.rs:854-869`).
   `deliver` records the finish outcome and emits the choice result (`response.rs:1045-1147`).
7. For `n > 1`, workers send indexed frames over a bounded channel to `Handler::relay` (`handler/choices.rs:16-22,199-244`, `response/choices.rs:27-38`).
   Shared registration tracks live `completion_tokens` across choices (`handler/requests.rs:74-84,114-120,144-166`, `active_requests.rs:66-103,151-156`).
   `relay` waits for every `ChoiceEnd` before calling `finish_choices` (`handler/choices.rs:223-244`).
   `merged_usage` counts `prompt_tokens` once, sums completion and reasoning counters, and keeps the first forced-close pair (`response/choices.rs:53-116`).
   In SSE mode, the shared usage frame and `data: [DONE]` follow all choices (`response/choices.rs:68-78`).

## Properties

The model retains the input history to check counts and both buffers.
Each name in the last column has the prefix `mutant-` in `fv.json`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `noStopSequenceLeak` | Emitted answer text contains no complete stop sequence. | `leak-stop` |
| `stopBufferLosslessOnEof` | Unmatched output keeps `shown + held == answer`. At finish, `held` is empty. | `drop-tail` |
| `stopMatchExact` | Matched stop text, earliest-start ties, KMP fallback, and held suffixes match the whole-input oracle. | `short-tie`, `forget-border` |
| `stoppedChoiceSilent` | A finished or stopped choice emits no further text on later feeds, flushes, or post-finish chunks. | `late-feed`, `after-finish` |
| `splitterLossless` | Reasoning, pending text and answer match the input after removal of the close tag and addition of any cue. At finish, `pending` is empty. | `release-tag`, `lose-tag` |
| `thinkingClosesAtMostOnce` | Thinking closes at most once. Forced-close position and cause stay fixed, and caps beat the loop guard. | `overwrite-close`, `budget-late` |
| `loopGuardThinkingOnly` | The loop guard observes only open thinking tokens, triggers once at the profile threshold, and stays off after close. | `loop-early`, `watch-answer`, `early-narrow`, `early-collapse` |
| `maxTokensExactBound` | Generated tokens stay at or below `max_tokens`. Without pool exhaustion, length finishes equal `max_tokens`. | `force-overrun` |
| `ignoreEosRespected` | With `ignore_eos`, EOS tokens do not stop generation before `max_tokens`. | `use-eos` |
| `multiChoiceIsolated` | One choice step leaves sibling choices unchanged. Each choice keeps its assigned index. | `wrong-index` |
| `finishReasonConsistent` | Each finished choice reports `tool_calls`, `stop`, or `length` consistent with its output and stop state. | `stop-is-length`, `lose-call` |
| `allChoicesBeforeDone` | Every choice finishes before publication, and the stream ends once. | `early-end`, `drop-end` |
| `tokenAccounting` | Per-choice tokens, reasoning tokens (including close cues and end IDs), prompt count, and merged usage match billed inputs. | `omit-usage`, `double-prompt`, `miss-reasoning`, `shorten-cue` |
| `closeDetailsExact` | Usage keeps the first forced close in index order. It omits both fields if all closes are natural. | `lose-close`, `last-close` |

[The temporal check](temporal.py) requires eventual completion (`pc = "done"`) under weak fairness of `work`.
The model assumes progress on engine reads and choice completion. This check covers the finite model, not thread scheduling.
The negative control drops an EOF flush while `stop.held` is nonempty and moves to `pc = "hung"`.
TLC reports a stuttering counterexample that stays in `pc = "hung"`.

## Bounds and platform assumptions

The model covers one successful chat request with a two-token prompt. The replay sets the context to 4,096 and permits two choices.
The table gives the 13 profiles. The limit applies to each choice.

| Profile | Choices | Limit | Input and boundary |
| --- | ---: | ---: | --- |
| `kmp` | 1 | 4 | Answer fragments of one or more characters, including `水A` and `ABC水`. |
| `tag` | 1 | 4 | Text mode holds `</th` for a possible `ink>`. A single token can contain both reasoning and answer text. |
| `pair`, `ignore` | 2 | 3 | Answer tokens and EOS. Only `ignore` sets `ignore_eos`. |
| `budget` | 2 | 4 | Each choice has a thinking budget of two tokens and automatic answer space. |
| `room`, `tight` | 1 | 3 | Automatic answer space limits thinking to one token. In `tight`, the explicit budget is two. |
| `full` | 1 | 512 | A loop can trigger on the last token. Zero positions remain for a close. |
| `collision`, `dual` | 1, 2 | 515 | The budget is 512 or 513, respectively. A change in one ID can break the cycle. |
| `cycle` | 1 | 1,028 | After a natural or forced close, the model permits 512 periodic answer IDs or one valid `read` call. |
| `drift`, `narrow` | 1 | 1,025, 2,050 | Sustained duplicate windows or a single repeated ID. |

The profiles `kmp`, `pair` and `ignore` start in the answer. Only `tag` uses text mode for thinking.
Other thinking profiles use a dedicated end ID. A different ID with the same text stays in reasoning.

All profiles use `AB`, `ABC`, `AAB` and `BC`. The first complete match takes priority, so `AB` stops the scan before `ABC`.
At the same end position, the filter selects `AAB` instead of `AB`. After `AA` plus `A`, KMP releases one character and holds two.
The model specializes the prefix counts to these patterns. An independent scan of the full answer checks the cut and the held suffix.
In `AB</think>A` followed by `B`, the first `AB` stays in reasoning. The filter removes the second one.
The filter reads the answer before tool parsing. The call fixture contains no stop string.
The finite alphabet covers selected text fragments, not every possible tokenization.

The model compresses each deterministic prefix into one step. Rust processes each ID separately.

- Rule A: `warm` supplies 511 IDs with period eight. The next cycle ID triggers at 512.
  With a single repeated ID, `zeros` supplies 2,047 IDs and the next one triggers at 2,048.
- Rule B: each block starts with a new counter and repeats a 16-ID sequence four times.
  Each of 512 consecutive windows has 353 to 369 duplicate 16-grams out of 497. The last window ends at token 1,023.
- In `collision`, the cap takes priority at 512. In `dual`, one choice can loop at 512 while the other reaches its budget at 513.
  Both index orders test which pair of close fields the handler retains.
  In trace 275, choice 1 finishes first. Usage still reports the budget close at token 513 for choice 0.

The tokenizer uses `close_ids` and two fixture IDs for the Qwen4 cue, followed by the end ID (`thinking.rs:190-206`).
The production tokenizer uses its own segmentation (`cli/native_tokenizer.rs:1252-1260`).
Only `cycle` has room for the full cue. Other forced closes use the last ID alone when space permits.
The replay uses the Qwen4 parser, an empty EOS string and an incremental decoder with no extra bytes at EOF.

TLC checks all interleavings at the modeled reads and finishes. The model preserves order within each choice and abstracts channel delays.
The replay uses real threads and the 64-frame channel. It supplies the engine events, tokenizer and client connection.
The replay checks frame order at publication. It does not measure the time at which each frame reaches the client.
It uses a new submission for a continuation. The model excludes slot transfer, retries, cancellations and engine errors.
Pool exhaustion can produce an early `length` with `pool_limit: true` (`sched/batch/events.rs:167-172`). The model assumes available space.
The model excludes other family parsers, multiple thoughts, end-of-turn replacement, logit penalties, other cycle inputs and network timing.
See [HTTP reply ownership](../http-reply-ownership/README.md) and [tool loop retry](../tool-loop-retry/README.md) for those separate checks.

## Replay and results

At `b1abe01`, TLC verified all 14 invariants in 22,309 states. Both `release-tag` and `lose-tag` violated `splitterLossless`.
Quint 0.33.1 and TLC produced the full results below at `986eb9d`.

| Check | Result |
| --- | --- |
| Safety | All 14 invariants hold in 22,309 distinct states. The search reached depth 14. |
| Model mutants | 27 of 27 mutants violate their target properties. |
| Termination | All fair paths reach completion (`pc = "done"`). TLC checked 22,309 distinct states. |
| Lost flush | TLC found a stuttering counterexample at `pc = "hung"`. |
| Rust replay | All 287 traces (4,089 states) passed in both SSE and JSON modes. |
| Rust mutants | The control passed. All 36 mutants failed at a specific trace step. |
| Platform | All 40 selected tests passed for choices, EOS, stop strings, loop detection and batch events. |

The [trace archive](traces.itf.jsonl.gz) holds 256 random walks and 31 named witnesses.
The seed is `0x5eed`. Each trace has at most 14 steps.
The archive includes 204 single-choice requests and 83 two-choice requests.
The 370 choices account for 126,665 completion tokens per format, including 122,091 reasoning tokens.
All seven actions occur in the archive.
The replay clears `CRUCIBLE_EXACT` before it starts any workers.
It runs each trace through `Handler::dispatch_raising` as SSE with `include_usage: true`, then as JSON.
It exercises the real `CompletionResponse`, `ThinkSplitter`, `StopSequences`, `ThinkingLoopGuard`, `ToolOutput`, `build_job`, `ActiveRequests`, and multi-choice `relay` threads.
Channels control the engine reads.
It uses `mbt::actionTaken` and `mbt::nondetPicks` to release one choice step at a time.
A second `CompletionResponse` checks both buffers between reads. The tokenizer records every ID that the handler decodes, including forced IDs.
The test also calls `disable()` directly on a separate guard after closure.
During live reads, the test checks that `active_requests` reports one entry with the summed `completion_tokens` across choices.
At publication, it checks HTTP status 200, frame order, `finish_reason`, `stop_reason`, `token_ids`, merged usage, loop metrics, and empty `active_requests`.
It also checks that every choice finishes before the handler writes the final usage frame or JSON body.
The `probe` step checks that a stopped filter ignores extra `feed_owned`, `feed`, and `flush` calls.
It also checks that a disabled loop guard ignores 512 periodic tokens.

Examples from the witness traces:

- `witnessMixed` and `witnessMixedReverse` check different forced closes on the same request.
- `witnessCapWins` checks that `max_thinking_tokens` takes priority over `loop_guard` at token 512.
- `witnessNarrow` and `witnessDrift` check narrow Rule A at 2,048 tokens and Rule B duplicate collapse at 1,023 tokens.
- `witnessLoopClose` checks the 3-ID forced close on `cycle`, while `witnessLastClose` checks shortened 1-ID closing on the final position.
- `witnessNoRoom` checks that a loop trigger at `max_tokens = 512` records no forced close when zero positions remain.
- `witnessSiblingBudget`, `witnessStagger`, and `witnessReverse` verify independent progress, finish order, and merged close metadata across two choices.

[The mutation runner](code_mutants.py) copies the Rust tree to a private scratch directory outside the repository.
It builds in a private Cargo target and activates one fault per process through `RESPONSE_STREAM_MUTANT`.
Each run requires a passing control and a trace and step mismatch (`MISMATCH trace <n>, step <k>`) for every mutant.
Build errors, timeouts, and missed boundaries fail the run.
The runner checks the Rust counterparts of all 27 model mutants and nine additional faults:

- Bypass `StopSequences::feed_owned` when patterns exist, filter reasoning text with stop strings, or close ID-mode thinking on literal `</think>` (`bypass-owned`, `filter-reasoning`, `literal-end`).
- Skip the `answer_room` floor, ignore `ThinkingLoopGuard::disable`, or keep the loop guard armed after firing (`no-room-floor`, `ignore-disable`, `repeat-trigger`).
- Repeat streamed content on flush, drop summed detail counters, or omit the first JSON choice (`repeat-tail`, `drop-counter`, `forget-first`).

## Reproduce

Set `FV` to the path of `fv.mjs`. Run these commands from the repository root.

```sh
record=tests/formal/response-stream/fv.json
node "$FV" setup
node "$FV" drift "$record"
node "$FV" check "$record" --workers 1
python3 tests/formal/response-stream/temporal.py
cargo test --manifest-path rust/Cargo.toml --locked --offline -p crucible-server --test response_stream_model
python3 tests/formal/response-stream/code_mutants.py
cargo test --manifest-path rust/Cargo.toml --locked --offline -p crucible-server --test ignore_eos --lib -- \
  handler::tests::choices:: ignore_eos request_round_trip_and_build_job_wire_empty_stop_ids \
  test_spec_window_contract test_terminal_contract_rejects_invalid_or_missing_done stop::tests:: thinking_loop::tests::
```

To regenerate the archive, run `node "$FV" traces "$record"` before the Rust test.
Pass mutant names to select Rust faults. Use `--work <dir>` to select a scratch folder.
The mutation runner uses the offline Cargo cache.

These checks used one TLC worker and a 2 GiB heap. The temporal script selects an unused loopback port.
For safety checks, the standard `fv.mjs` uses a shared port. Run it separately from other verification jobs.
For concurrent checks, we used a Quint launcher with `JVM_ARGS=-Xmx2G` and `maxHeap` set to `-Xmx2G`.
The launcher added `--server-endpoint=localhost:<free-port>` for each `quint verify` call.
