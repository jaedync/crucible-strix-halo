# OpenAI Responses streams

Parent: [Formal verification models](../README.md).

For the same output IDs, `POST /v1/responses` must return the same items, statuses and usage in SSE and JSON.
The server keeps no conversation. A client sends the items back on its next turn, so a lost or moved item changes the prompt.

[The Quint model](responsesApiStream.qnt) and [the verification record](fv.json) cover commit `65933a2`.
The record lists 14 Rust files and [the public contract](../../../docs/OPENAI_CLIENTS.md#openai-responses-api).

## Target and tool

The unit tests of `ResponsesSink` feed it chat chunks. They do not compare the stream with the JSON reply of the same output IDs.
This suite drives `Handler` in both formats, with an interrupt possible at each engine call.
TLC explores every transition of the bounded model. Quint exports ITF traces for [the Cargo test](../../../rust/crucible-server/tests/responses_api_stream_model.rs).

Server paths below start at `rust/crucible-server/src`. Chat paths start at `rust/crucible-chat/src`.

1. `check_fields` refuses each field that needs stored state, before the request is in the list (`responses_api.rs:106-168`).
2. `Handler` submits one job. Plain streams send headers at admission, and a strict tool delays them until the first token (`handler.rs:935-950`).
3. The first chunk sends `response.created` and `response.in_progress` (`responses_api.rs:1136-1148`).
4. A new item first closes the open thought or message. A call stays open until the end (`responses_api.rs:1179-1188,1282-1293,1339-1374`).
5. Done events go out in the order of `output_index`. A closed item after an open call waits (`responses_api.rs:1191-1211`).
6. `done` closes the open items and sends `response.completed` or `response.incomplete` (`responses_api.rs:1382-1401`).
   `reply` rebuilds the same items from byte offsets in the chat message (`responses_api.rs:1057-1073,1404-1439`, `wire.rs:143-160`).
7. Before headers, an API cancellation returns HTTP 499 and an engine fault returns 503.
   After headers, each sends one `error` event with the next sequence number. A disconnect sends nothing (`handler/requests.rs:186-209`, `responses_api.rs:1443-1456`).

Crucible has no stored responses. So there is no update of `previous_response_id` and no `response.failed` or `response.cancelled` event to model.
The model checks the refusal of these fields. The replay checks that each response object has `store: false` and `previous_response_id: null`.

## Properties

The model checks these properties with a client that sees only the frames. In [fv.json](fv.json), each change below has the prefix `mutant-`.

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `sequence` | Sequence numbers start at zero and have no gap, also for an `error` event. | `skip-number`, `restart-error` |
| `startOnce` | `response.created` and `response.in_progress` come once, before every item. | `restart`, `no-progress` |
| `headerBoundary` | Plain SSE sends headers at admission, and a strict tool delays them until the first token. | `early-headers` |
| `itemIndices` | Items open at the next `output_index` from zero, empty and `in_progress`. | `wrong-index` |
| `partBoundary` | Each thought or message has one content part inside its item. A call has none. | `no-part-done` |
| `liveDeltas` | A delta goes only to the newest item, after its content part opens and before its done events. | `no-part`, `open-text` |
| `doneText` | Each done event repeats exactly the joined deltas. | `last-delta` |
| `doneOrder` | `response.output_item.done` events follow the order of `output_index`. | `early-done` |
| `terminalOrder` | One terminal event comes last, after all items are done, and its name matches the status. | `open-end`, `terminal-event` |
| `terminalItems` | The output of the terminal response is the list of items that the client folded. | `stale-output` |
| `streamItems` | The streamed items are the runs of thoughts, text and calls in the output IDs. | `split-item` |
| `jsonItems` | The JSON items are the same runs. | `late-thought`, `strip-thought`, `blank-thought` |
| `cutCallText` | JSON gives the source of a cut strict call as text and never as a `function_call`. | `json-filter` |
| `resultParity` | Both formats have the same usage, status, reason and items, apart from a cut strict call. | `json-status` |
| `terminalReason` | The token limit gives `max_output_tokens`. EOS inside a streamed strict call gives `content_filter`. | `limit-reason`, `complete-cut` |
| `itemStatus` | Only an item that the end cut is `incomplete`. A whole call is always `completed`. | `cut-call`, `every-item` |
| `callTiming` | A strict call opens at its name and sends each argument fragment when it is known. | `lose-argument` |
| `usage` | The counts of prompt, cached, output and reasoning tokens are exact. | `drop-usage`, `lose-reasoning`, `lose-cache` |
| `errorTerminal` | A failure sends one error after headers, or a JSON error with HTTP 499 or 503 before headers. | `silent-error`, `cancel-status` |
| `dropSilent` | A disconnect adds no status and no frame. | `drop-error` |
| `stateless` | A field that needs stored state gives HTTP 400 with its name, and no job starts. | `accept-state` |
| `cleanup` | A request is in the list only from acceptance to its end. | `leak-entry` |

[The temporal check](temporal.py) requires `pc = "done"` on all paths with weak fairness for `work`.
The control loses the end of a reply with an open item and stays in `pc = "hung"`.

## Findings

The differential test [responses_parity.rs](../../../rust/crucible-server/tests/responses_parity.rs) found five defects on `2c66375`. All five are fixed.
Each change that starts with "Defect" in [fv.json](fv.json) restores one of the first four. TLC then finds a counterexample, and the Rust replay fails.
The model has no buffered calls, so a parity test catches `late-text`.

| Defect | Shortest output | Before | After |
| --- | --- | --- | --- |
| A thought after text moved (`late-thought`) | Inkling 2 or Muse-Glimmer: text, thought, limit | JSON: thought `completed`, then text `incomplete` | Text `completed`, then thought `incomplete`, as in the stream |
| A thought lost whitespace (`strip-thought`) | Qwen4, GLM-5.3 or Hy4: a space, end of thought | JSON has no reasoning item | Both formats keep the item |
| A whole call was incomplete (`cut-call`) | Qwen4: a whole call at the limit | Both formats: `function_call` with status `incomplete` | `completed`. The response stays `incomplete` |
| A thought without text became an item (`blank-thought`) | NemoChonk: thought, text, reopened thought with an ID that has no text | JSON adds an empty reasoning item | Text is the last item, as in the stream |
| Text after a buffered call moved (`late-text`) | Qwen4 with `--stream-tool-calls off`: a call, text | The stream sends text, then the call | The call, then text, as in JSON |

`POST /v1/messages` has two of these fixes too: a late thought keeps its place in JSON, and a buffered call keeps its place in the stream.
Chat Completions output is the same as before the fixes.

## Accepted differences

A stream with a call grammar sends the arguments of a call before the call is whole. The output can end inside the call.
SSE then has a `function_call` with status `incomplete` and ends with `response.incomplete`.
JSON gives the source of all calls in the reply as text. Both replies have `tool_call_fallback: true` in the usage. `cutCallText` fixes this difference.
An earlier whole call in such a reply is `completed` in SSE. With `--tool-call-retry on`, JSON can retry the failed call. A stream cannot take back a call that it sent.

An Inkling 2 or Muse-Glimmer call goes out at the end of the turn. When the token limit comes first, both formats leave the call out.

Text after a buffered call waits for the end. An engine error before the end drops this text from the stream.

## Bounds and assumptions

One request uses five prompt IDs and one of 137 plans across five profiles. The cache covers zero, two or five prompt IDs.

| Profile | Scope |
| --- | --- |
| `plain` | 94 Qwen4 plans: six thoughts with fifteen answers, and four thoughts that stay open. |
| `strict` | 18 Qwen4 plans with a constrained call: whole, cut at the name, or cut in the argument, by EOS or the limit. |
| `native` | 11 NemoChonk plans: thoughts after text, reopened thoughts, IDs without text, and calls. |
| `inkling`, `muse` | Seven plans each: thoughts after text, reopened thoughts, and a call that waits for the end. |

A plan without EOS ends at its token limit. The model permits a drop, a cancellation or an engine error at submission and at each event read.
Each read includes all writes before the next read. An interrupt inside those writes is out of scope.

[The fixture](platform.rs) supplies engine events, a tokenizer and a recording connection. The model leaves out these cases:

- Thinking budgets and stop matches. [The Messages suite](../anthropic-messages-stream/README.md) checks them, and Responses has no stop parameter.
- Retries of tool calls. [The retry suite](../tool-loop-retry/README.md) checks them for the other APIs.
- Partial socket writes. [The ownership suite](../http-reply-ownership/README.md) checks them.
- Two calls with one index. The chat parsers give each call its own index. The unit tests of `ResponsesSink` check this path.
- `refusal` content parts. Crucible sends no such part.
- DeepSeek-V4.1, GLM-5.3 and Hy4, buffered calls, `parallel_tool_calls: false`, and a character that the token limit cuts.
  The differential test drives these cases with random outputs.
- A call inside a closed thought with a blank answer. The stream already sent the blank, and JSON has no message for it.
  The differential test allows only this case and a reply with a cut strict call. There, it compares the items before the calls and each whole call.

## Replay and evidence

[The replay](replay.rs) uses `mbt::actionTaken` and the input picks to drive `Handler::dispatch_raising` in each format.
After each step it compares the status, content type, decoded IDs, number of listed requests, and every field of each event or JSON reply.
It checks the prefix, width and uniqueness of the random IDs. Each `item_id` must be the ID of the item at its `output_index`.
It also sends the output of each reply through `chat_body` as the next turn. The chat history must have all thoughts, text and calls.

[The traces](traces.itf.jsonl.gz) come from `fixed` with seed `0x5eed` and at most 13 steps: 256 random walks, and 63 that each reach one rare state.
[code_mutants.py](code_mutants.py) builds one temporary copy with all faults and turns on one of them in each process.
The copy must pass without a fault. A fault counts as caught only when the replay names the trace and the step of the mismatch.
The traces do not reach five of the faults. Each of these must fail one named parity test.

| Check | Result at `65933a2` with Quint 0.33.1 |
| --- | --- |
| `fixed` | All 22 properties hold in 4,786 states, depth 13. |
| Model mutants | All 33 mutants violate their target properties. |
| `survivor-malformed` | The check of malformed arguments is a second barrier. The model has no output that needs it. |
| Termination | TLC checks 4,786 states and detects the lost end in the control. |
| Rust replay | Both formats pass all 319 traces and 4,018 states. |
| Rust mutants | The replay detects all 33 model counterparts and six more changes. The differential test detects five more. |

## Reproduce

These commands run from the repository root and need a populated Cargo cache. `FV` holds the path of `fv.mjs`.

```sh
record=tests/formal/responses-api-stream/fv.json
node "$FV" setup
node "$FV" drift "$record"
JAVA_TOOL_OPTIONS=-Xmx2g JVM_ARGS=-Xmx2g node "$FV" check "$record" --workers 1
python3 tests/formal/responses-api-stream/temporal.py
cargo test --manifest-path rust/Cargo.toml --offline --locked -p crucible-server --test responses_api_stream_model
cargo test --manifest-path rust/Cargo.toml --offline --locked -p crucible-server --test responses_parity
python3 tests/formal/responses-api-stream/code_mutants.py
```

Run `node "$FV" traces "$record"` to regenerate the archive. Pass mutant names to `code_mutants.py` to select individual changes.
To print the bytes of a schedule, set `RESPONSES_PROBE` to lines such as `plain 10 admit think end text eos finish` and run the ignored `probe` test.
