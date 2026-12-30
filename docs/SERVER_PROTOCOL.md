# Crucible engine JSON-line protocol

Parents: [SERVER.md](SERVER.md) · [docs/README.md](README.md).

This page documents the internal stdin and stdout JSON-line protocol between `rust/crucible-server` and the C++/HIP engine plugins (`crucible_plugin_v1`) or standalone binaries.
User-facing HTTP routes, CLI flags, and request validation rules live in [SERVER.md](SERVER.md).

## Session lifecycle and framing

Start the standalone C++ engine binary with `build/engine/crucible serve CKPT [--ctx N]` using exclusive GPU access, or run the HTTP server (`build/crucible serve`) in-process with its eight plugins.
Only stdout carries protocol JSON events. The engine writes diagnostics and telemetry to stderr.

On the standalone C++ engine binary (`build/engine/crucible`), pass `--spec 0`, `--draft-q 0`, `--draft-head full`, `--draft-adapt 0`, or `--mtp-prefix 0` to override resident engine defaults at startup.
Those flags are standalone engine options only; `build/crucible serve` does not accept them (use `--mtp-window` and per-request JSON fields on the HTTP server).
On Qwen4 and Flash-Next, standalone `--mtp-prefix 0` (HTTP server flag `--mtp-window 0`) sets an unbounded full-prompt MTP warm-up window rather than disabling MTP.
Pass `--spec 0` to the standalone engine (or `"spec": 0` per HTTP request) to disable drafting on Qwen4 and Flash-Next.
On GLM-5.3-Flash, DeepSeek-V4.1, Hy4.1-flash, and NemoChonk (without `--dflash`), `--mtp-window 0` on `build/crucible serve` disables MTP at startup.
Per-request fields override startup settings for one request only.

The engine loads weights once and writes a `ready` event. Send one JSON object per stdin line:

```json
{"ids":[248045,846,198],"max_tokens":32,"spec":2,"stop_ids":[248046,248044]}
```

The engine writes accepted token IDs as soon as verification completes:

```json
{"event":"token","id":123}
```

A `done` event reports prompt usage, completion usage, timing, and the finish reason.
A malformed request returns an `error` event without stopping the resident engine.

### Input line limits

The engine advertises its maximum JSON line size in `ready.line_bytes`.
A longer stdin line returns an `error` event, and the HTTP server maps oversized requests to HTTP 413.

| Backend | `ready.line_bytes` rule | Source |
| --- | --- | --- |
| Qwen4, Flash-Next (`engine/serve`), NemoChonk | `max(2 MiB, 8 * ctx + 1 MiB)` | `engine/serve/serve_line.h` |
| Hosted plugins (`glm5next`, `deepseekv41`, `inkling2`, `hy4flash`, `muse_glimmer`) | Fixed `16 MiB` (`kPluginServeLineBytes`) | `engine/ffi/plugin_batch_serve.h` |

An engine that omits `line_bytes` defaults to `2 MiB` in the HTTP server.

### Speculative step counters and vision attachments

In batch mode, the first `token` event of a speculative request in each `spec_step` or `verify_step` carries cumulative `draft_proposed`, `draft_accepted`, and `spec_steps` counters.
Other `token` events and plain-decode events omit these fields.

When vision is active, a request can include an `"images"` list of at most 256 objects.
Each object contains `offset` (zero-based index of the first image token), `height`, `width`, `digest`, and `path`.
The `digest` is the 64-hex SHA-256 of little-endian `uint32` `(height, width)` followed by RGB bytes.
The `path` is an absolute path to a regular file of `height * width * 3` packed RGB8 bytes (not a symbolic link).
The engine rejects files that fail the digest check. The caller deletes the file after the request finishes.

- **Muse-Glimmer:** Checks each image file during `open`, including files for cached images. Each `<|patch|>` expands to `200080`, `(height / 28) * (width / 28)` copies of `200092`, and `200081`, with `offset` pointing to the first `200092`. The engine reads packed RGB8 in row order without row separators and applies normalization.
- **Qwen4 and Flash-Next:** Reads each file only when an image needs an encoder pass. Each image uses `(height / 32) * (width / 32)` pad tokens (`248056`) at `offset`. In batch mode, `opened` reports `vision_slices`. Each of those `prefill` commands runs one encoder slice (about 0.1 s or less) so other slots decode between slices. A post-open file error returns `{"event":"error","request_id":...,"slot_generation":...,"error":...,"recoverable":true}` and frees only that slot.

## Phase and routing wire fields

The `batch-v1` `ready` event advertises per-family phase, routing, and cache capabilities:

| `ready` field | Meaning |
| --- | --- |
| `output_sampling`, `tool_sampling` | Engine accepts phase-specific sampling blocks after thinking close and inside tool calls. |
| `tool_sampling_multi: 1` | Engine accepts multi-token tool delimiter sequences (for example DeepSeek-V4.1 DSML). Plugins without it return HTTP 400 for multi-token delimiters. |
| `think_moe_top_k_max` | Maximum accepted `think_moe_top_k` expert count (`0` on dense models). |
| `think_moe_start: 1` | Engine keeps prompt prefill at native routing width and applies `think_moe_top_k` starting at `think_moe_start` (Mistral 5 Nano). |
| `tool_match_len: 1` | Resumed jobs accept `tool_match_len` to continue matching a partial multi-token tool delimiter. |
| `thinking_tool_markers: 1` | Engine accepts `tool_start_closes_thinking: 1` and `think_end_closes_tool: 1` for tool markers inside reasoning. |
| `cache_breakpoints: true` | Engine accepts sorted, 64-token-aligned `"cache_breakpoints"` arrays (at most 16 entries) for mid-prefill checkpoints. |
| `has_vision: true` | Engine loaded a runnable vision tower. |
| `append: true`, `fork: true` | Engine supports held-slot appends and prompt-end slot forks. |

The server resolves delimiter IDs from the tokenizer.
On continuations and resumes, it sends `think_end_id`, `tool_start_id`, `tool_end_id`, `think_moe_start`, `think_moe_end` (excluding the closing token), `in_tool_call: 1`, and `tool_match_len`.
Mistral 5 Nano uses `[/THINK]` (`35`), `[TOOL_CALLS]` (`9`), and `</s>` (`2`) as phase delimiters.
MTP and lookup run at all thinking widths; any route or sampling change ends the active verification pass.

## Held requests and append

In batch mode, an engine advertising `"append": true` in `ready` can pause a slot and append continuation tokens without re-prefilling the prefix.

1. Send `open` with `pause_at` (`1` through `max_tokens - 1`). After that token, the engine emits `{"event":"held","request_id":N,"slot_generation":G}`. If the request finishes on or before `pause_at`, it emits `done` and does not hold.
2. A held request keeps its slot, KV rows, and recurrent state. It rejects `prefill` and decode commands. `close` frees the slot.
3. Send `{"op":"append","request_id":N}` to lift the hold and continue decoding with no extra prefill.
4. Send `{"op":"append","request_id":N,"request":{...}}` to extend the slot. `request.ids` must hold the original prompt, all generated tokens so far, and at least one new token. The engine returns `opened`, keeps `request_id` and `slot_generation`, reports kept rows in `cached_tokens`, and prefills only the last generated token plus the new tokens.

Sampling, stop, phase continuation, and grammar fields in the replacement `request` update the slot.
Routing and isolation settings cannot change across an append.
`CheckAppend` (`engine/serve/batch_session_validate.h`) rejects changes to `think_moe_start`, `think_moe_top_k`, `think_moe_alpha_norm`, wire tenant, RoPE mode, addons, images, or `cache_control`.
It also rejects any routed phase transition that conflicts with the live rows.

A refused append emits `{"event":"error",...,"recoverable":true}` and leaves the request held.
An engine without `"append": true` (including exact mode on backends without append) rejects `open` with `pause_at`.
If KV pool pressure preempts a held request (`paused`), the server releases the slot.
It then opens a fresh request when the continuation arrives, or resumes the original job after the output timeout.

## Forks

In batch mode, engines advertising `"fork": true` (Mistral 5 Nano, Qwen4, and Flash-Next) can fork a prompt-finished slot for `n > 1` choices.

1. Send `open` for the first choice with `"fork_children": K` (`1` through `15`). The engine keeps the final prompt logits for that request.
2. After the first token and before the next step, send `{"op":"open","request_id":C,"fork_from":P,"request":{...}}` for each sibling. Match `ids` and routing fields, and give each sibling its own seed and grammar.
3. The engine shares the full KV pages of `P` and copies its partial page and recurrent state. It returns `opened` with `cached_tokens` equal to the prompt length.
4. The next `prefill` runs zero rows and draws the sibling's first token from the retained logits.

`fork_from` is opportunistic.
The engine opens an ordinary request if the source slot stepped or closed, or if free pages run short.
It also falls back when `ids`, images, tenant, loop settings, or `cache_control != "auto"` differ.
In that case, `cached_tokens` reports prefix cache hits.
Once opened, the source and every copy run independently.

## Sampling and verification law

Both serial and batched backends use exact target verification and emit verified token IDs only, never unverified draft proposals.

- At `temperature: 0`, the engine skips probability filters and selects greedy argmax (ties break toward the lowest token ID).
- At positive temperature, `engine/runtime/sampling.h` applies `temperature`, `top_k`, `top_p`, and `min_p` in order, then normalizes.
  `top_p` keeps the token that crosses the cumulative probability threshold.
  `min_p` scales candidate weights relative to the highest logit (maximum weight `1.0`) and keeps tokens with normalized probability `p >= min_p * p_max`.
- Keyed sampling draws depend only on `(seed, absolute token position, token ID)`. Identical logits and settings give identical token IDs.
- On Muse-Glimmer in fast mode, batch size can shift logits slightly during linear DFlash2 verification. That shift can change `top_k` or `top_p` draws for a fixed seed. Set `CRUCIBLE_EXACT=1` to serialize verification.
- On Flash-Next, serial, speculative, and packed batch decoding produce identical sampled IDs for the same seed. For Qwen4 limits, see [QWEN4.md](QWEN4.md#batch-exactness).

The resident engine supports per-request prompt `lookup` depth (server default `0` on Hy4.1-flash and NemoChonk, `7` on other families).
In batched Qwen4 solo verification, `BatchSpecDecoderT::Solo` (`engine/serve/batch_spec_accept.h`) activates asynchronous MTP KV overlap (`AsyncHead`) when eligible.
For standalone CLI sampling at positive temperature, `--draft-overlap 1` is not supported.
Serial serve uses the adaptive 64K proposal head by default; pass `draft_head: "full"` to restore the full vocabulary head.

## Telemetry and log events

The HTTP server writes structured single-line telemetry records to stderr.
Records contain counts, timings, and fixed reason codes only.
They never include prompt text, reply text, tool arguments, API keys, or headers (except with explicit `--log-engine-errors`).

A gateway can pass a request correlation ID in `X-Client-Request-Id`.
Override the header name with `--client-request-id-header NAME` or `CRUCIBLE_CLIENT_REQUEST_ID_HEADER` (1 to 64 letters, digits, or hyphens; credential headers are refused).
Values matching `^[A-Za-z0-9_.:-]{1,64}$` appear as `client_request_id` on `crucible_prefill`, `crucible_decode`, `crucible_turn`, `crucible_error`, and `crucible_cancel` lines and in `GET /v1/requests`.

| Event | When written | Key fields |
| --- | --- | --- |
| `crucible_prefill` | After each batch prefill chunk | `request_id`, `done`, `total`, `elapsed_s`; continuation jobs add `turn_request_id` |
| `crucible_decode` | At most once per second during batch decode, plus final line | `request_id`, `completion_tokens`, `elapsed_s`; adds `spec_rounds`, `draft_proposed`, `draft_accepted` when live step counters exist, or `tok_s`, `active_decoders` otherwise |
| `crucible_turn` | Once per finished request (or choice) | Client counts, timings, pass/stall/token-class metrics, `forced_tokens`, `generated_tokens`, plus `think_closed_at`, `think_closed_by`, and `cont_*` after a forced think close |
| `crucible_rope` | YaRN clamp, cut, or crossing | Clamp, cut, and YaRN-crossing counters |
| `crucible_cancel` | Client disconnect or cancel API | `request_id`, optional `"reason": "api"` |
| `crucible_error` | Refused HTTP request or fallback | Fixed reason code (`auth`, malformed tool counts, etc.) |
| `crucible_engine_error` | Engine runtime failure | Known message or `other` with byte length and SHA-256 prefix (raw text only with `--log-engine-errors`) |
| `crucible_tool_pass` | Non-strict schema-mismatch tool call | Call count and reason codes (including `duplicate_parameter`) |
| `crucible_tool_call_retry` | `--tool-call-retry` attempt | Reason code, `rescued`, discarded token count |
| `crucible_end_of_turn_kept` | `--end-of-turn-guard` retained token | Request and count fields |
| `crucible_thinking_loop_guard` | Stage 2 thinking loop close | Request and close counters |
| `crucible_tool_loop_guard` | `--tool-loop-guard` cancel | `completion_tokens`, `period`, `repeats`, `retry` |
| `crucible_lenient` | When `--lenient-fields` ignores allowed unknown fields | `ignored` (field names only), optional `client_request_id` |
| `crucible_prefix_cache` | Prefix cache lookup/restore (with `--log-prefix-cache`) | `request_id`, `prompt_tokens`, `cached_tokens`, `hit_pct`, `prefill_tokens`, `cache_control`, optional `restore_ms` |
| `crucible_adapted` | When `-prime` or Responses adaptation rewrites request controls | `rules` (comma-separated active rule names), optional `client_request_id` |

On a `crucible_turn` line, `cache_breakpoint_s` is the time in seconds that the tokenizer spent mapping cache markers to token offsets.
This work runs before job submission, so `queue_s` and `ttft_s` exclude it.
The field is present even if no offset qualifies. It is absent when the server skips the lookup.

Related guides: [SERVER.md](SERVER.md), [ARCHITECTURE.md](ARCHITECTURE.md), [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md), [THINKING_GUARDS.md](THINKING_GUARDS.md).
