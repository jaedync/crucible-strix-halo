# Anthropic Messages streams

Parent: [Formal verification models](../README.md).

For the same output IDs, `POST /v1/messages` must return the same complete blocks, stop fields and usage in SSE and JSON.
A missing block changes the message that a client can submit on its next turn.

[The Quint model](anthropicMessagesStream.qnt) and [the verification record](fv.json) cover commit `972c4cfdeb0c9628d8197881989d1c20a38aba57`.
The record lists 18 Rust files and the two documented requirements for [omitted thoughts](../../../docs/OPENAI_CLIENTS.md) and [buffered tools](../../../docs/SERVER.md).

## Target and tool

The count route checks request conversion only. A tool parser test checks argument fragments but not the final HTTP reply.
This suite checks both output formats across the same engine events, including interrupts with a block open.
TLC explores every transition in the bounded model. Quint exports ITF traces for [the Cargo test](../../../rust/crucible-server/tests/anthropic_messages_stream_model.rs).

Server paths below start at `rust/crucible-server/src`. Chat paths start at `rust/crucible-chat/src`.

1. `anthropic.rs:433-459,797-874` converts requests and checks stop strings. `messages_api.rs:102-135` also enables usage for streams.
2. `Handler` submits one job and attaches `MessagesSink` (`handler.rs:1010-1034`, `messages_api.rs:453-466`).
   Plain streams send headers at admission. A strict tool delays headers until `CompletionResponse::start` (`response.rs:438-475`).
3. The first chunk starts the message with the cache split from `opened_cached` (`messages_api.rs:258-274`, `wire.rs:88-101`).
4. A change of block type closes the previous block. Each call opens a new block (`messages_api.rs:276-390`).
   The strict parser can hold the call ID and name with the input (`rust/crucible-chat/src/tools/stream.rs:111-141`).
5. At `budget_tokens: 1`, `close_thinking` processes the forced IDs until a stop match (`handler.rs:1121-1142,1392-1434`).
6. A complete call takes precedence over a stop match or limit in these cases (`response.rs:923-965`, `messages_api.rs:58-65,171-177`).
   `done` closes the stream. `reply` reconstructs the JSON blocks from byte offsets (`messages_api.rs:233-256,398-431`, `wire.rs:141-157`).
7. Before headers, an API cancellation returns HTTP 499 and an engine fault returns 503.
   After headers, each sends one `error` event. Disconnects end silently (`handler.rs:417-452,825-849`, `handler/requests.rs:186-209`).

## Properties

A separate reader checks the frames in order. Add `mutant-` to each change name to get its check in [fv.json](fv.json).

| Property | Requirement | Breaking changes |
| --- | --- | --- |
| `startOnce` | The stream sends `message_start` and `ping` once before the first block. | `no-ping`, `restart` |
| `headerBoundary` | Plain SSE sends headers at admission, and strict tools delay headers until the first token. | `early-headers` |
| `contiguousIndices` | Content blocks open with sequential indices from zero matching `count`. | `skip-index` |
| `exclusiveBlocks` | At most one block stays open, and each closes before another opens. | `overlap` |
| `matchingDeltas` | Each delta matches the open block index and kind before `signature_delta`. | `wrong-index` |
| `signedThoughts` | Each `thinking` block closes with one empty `signature_delta`, and other blocks emit none. | `no-signature` |
| `closedAtDelta` | Every open block closes before `message_delta` and before successful exit. | `open-at-delta` |
| `thinkingOmitted` | Under `display: "omitted"`, every SSE `thinking_delta` and JSON `thinking` block contains `""`. | `reveal-stream`, `reveal-json` |
| `omittedShape` | A thought in omitted mode must produce one empty thinking block in each completed reply. | `omit-block` |
| `toolTiming` | A strict tool opens at the name for eager input or at call close for buffered input. | `early-block` |
| `toolFragments` | Strict calls send four eager argument fragments or one complete buffered input. | `lose-arg`, `early-input` |
| `terminalOrder` | Success ends with `message_delta` then `message_stop`, and post-header failure ends with `error`. | `no-stop` |
| `errorTerminal` | Failure adds exactly one error after headers or returns JSON with HTTP 499 or 503 before headers. | `error-type`, `cancel-status`, `close-on-error` |
| `dropSilent` | A disconnect adds no status or frames, even when a block remains open. | `drop-error`, `close-on-drop` |
| `startAccounting` | `message_start` reports zero `output_tokens` and splits `PROMPT` using first-job `opened_cached`. | `start-cache`, `start-output` |
| `finalAccounting` | Final usage reports exact `output_tokens` and keeps cached and uncached prompt counts. | `drop-usage`, `double-cache` |
| `toolPriority` | A completed call sets `stop_reason` to `tool_use` before every other reason. | `tool-reason` |
| `matchPriority` | Without a call, a stop match sets `stop_reason` to `stop_sequence` and `stop_sequence` to `STOP`. | `leak-match`, `no-match` |
| `limitOrEos` | Without calls or matches, EOS sets `end_turn` and reaching the limit sets `max_tokens`. | `limit-reason`, `eos-reason` |
| `forcedCloseStops` | Forced thinking closure stays within `max_tokens` and stops feeding tokens after a match. | `late-forced` |
| `resultParity` | Completed SSE and JSON replies report equal `stop_reason`, `stop_sequence`, and `usage`. | `json-reason` |
| `blockParity` | Reassembled SSE blocks match JSON `content` in kind, order, and text. | `json-text` |

[The temporal check](temporal.py) requires `pc = "done"` on all paths with weak fairness for `work`.
The control loses the final flush with a block open and stays in `pc = "hung"`.

## Finding 1: JSON drops a thinking block

TLC found the shortest example in six states. The example uses omitted display (trace 257). Trace 256 shows the same input with visible reasoning.

1. Submit a Qwen4 request with `display: "omitted"` and `stop_sequences: ["STOP"]`.
2. Supply a space, `</think>` and `STOP` as three output IDs.
3. Read the SSE frames. Block zero contains one empty thinking delta and one empty signature (`messages_api.rs:335-346,398-406`).
4. Read the JSON response. `CompletionResponse::conclude` strips the space (`response.rs:957-965,1112-1118`).
   `MessagesSink::leading_blocks` skips the empty thought (`messages_api.rs:233-238`).

The loopback probe returned HTTP 200 in both modes. JSON had `content: []`. Both modes reported `stop_sequence`, `STOP` and three output tokens.
For visible thoughts, JSON also removes outer spaces from nonempty text.

The `fixed` variant preserves the original reasoning for Messages before JSON assembly. It leaves chat behavior outside the proposed change.

## Bounds and assumptions

One request uses five prompt IDs and one of 131 plans across eight profiles. The cache covers zero, two or five prompt IDs.

| Profile | Limit | Scope |
| --- | ---: | --- |
| `visible`, `omit` | 10 | 120 Qwen4 plans: six thought prefixes with ten answer, call, and stop suffixes. |
| `eager`, `buffer` | 10 | Strict Qwen4 tool: live `input_json_delta` (`eager`) or `ToolCallStream` buffering (`buffer`). |
| `forced`, `last` | 10, 2 | Forced close (`budget_tokens: 1`): a match at ID three of four (`forced`) or on the last ID (`last`). |
| `cut` | 2 | Five Qwen4 plans reaching `max_tokens` on call, text, thought, EOS, or stop. |
| `native` | 10 | Two NemoChonk plans: `[THINK]` after prose and reopened thoughts (`nemochonk/output.rs:294-319,362-375`). |

The model permits a drop, cancellation or engine error at submission and each event read, including the final read.
Each read includes all synchronous writes before the next read. A stop match ends the reply in the matching step.
The bounds exclude interrupts within that step, including cancellation between a match and settlement (`handler.rs:1236-1240`).

[The fixture](platform.rs) supplies engine events, a tokenizer and a recording connection.
The synthetic forced IDs exercise the handler contract in `handler/tests/thinking_loop_guard.rs:38-71`.
The native Qwen4 tokenizer ends its sequence at the marker (`cli/native_tokenizer.rs:1246-1253`).
The model excludes partial socket writes, queue delays, arbitrary tokenizations, retries, malformed tool markup and multiple concurrent requests.
See [response streaming](../response-stream/README.md), [tool parsing](../chat-tool-stream/README.md) and [HTTP ownership](../http-reply-ownership/README.md) for related checks.

## Replay and evidence

[The replay](replay.rs) uses `mbt::actionTaken` and the input picks to drive `Handler::dispatch_raising` in each mode.
It compares each recorded step with the model: decoded IDs, status, content type, frame names, indices, payloads, open blocks and JSON.
It checks ID prefixes, width and uniqueness before it replaces the random UUIDs.
[The conversion check](conversion.rs) tests both request routes and converts each completed JSON reply into assistant history.

[The archive](traces.itf.jsonl.gz) contains 256 random walks and 48 witnesses from `at-sync` (seed `0x5eed`, up to 13 steps).
[The mutation runner](code_mutants.py) activates one fault per process in a temporary copy. It requires a passing control and an explicit trace and step mismatch.

| Check | Result at `972c4cf` with Quint 0.33.1 |
| --- | --- |
| `at-sync` and `at-sync-omitted` | Finding 1 violates `blockParity` and `omittedShape`. |
| `at-sync-rest` | The other 20 properties hold in 4,353 states. |
| `fixed` | All 22 properties hold in 4,353 states, depth 13. |
| Model mutants | All 32 mutants violate their target properties. |
| Termination | TLC checks 4,353 states and detects the lost flush in the control. |
| Rust replay | Both modes pass all 304 traces and 3,903 states, including Finding 1. |
| Rust mutants | The replay detects all 32 model counterparts and 28 additional changes in `anthropic.rs`. |

## Reproduce

Set `FV` to the path of `fv.mjs`. Run these commands from the repository root with a populated Cargo cache.

```sh
record=tests/formal/anthropic-messages-stream/fv.json
node "$FV" setup
node "$FV" drift "$record"
JAVA_TOOL_OPTIONS=-Xmx2g JVM_ARGS=-Xmx2g node "$FV" check "$record" --workers 1
python3 tests/formal/anthropic-messages-stream/temporal.py
cargo test --manifest-path rust/Cargo.toml --offline --locked -p crucible-server --test anthropic_messages_stream_model
cargo test --manifest-path rust/Cargo.toml --offline --locked -p crucible-server --test anthropic_messages_stream_model live_probe -- --ignored --nocapture
python3 tests/formal/anthropic-messages-stream/code_mutants.py
```

Run `node "$FV" traces "$record"` to regenerate the archive. Pass mutant names to `code_mutants.py` to select individual changes.
The safety run used the [response suite](../response-stream/README.md) launcher with a separate loopback port and `maxHeap: "-Xmx2G"`.
The default `fv.mjs` sets a 4 GiB heap in the TLC configuration.
