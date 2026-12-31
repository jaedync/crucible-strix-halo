# Crucible local server

Parents: [docs/README.md](README.md) · [README.md](../README.md).

The unified Rust `crucible` server provides OpenAI Chat Completions (`POST /v1/chat/completions`), text completions (`POST /v1/completions`), OpenAI Responses (`POST /v1/responses`), and Anthropic Messages (`POST /v1/messages`).
It supports text generation, still-image input, tool calls, structured output, greedy or seeded sampled decoding, and concurrent requests.

By default, the server listens on `127.0.0.1:8790`.
Loopback and private LAN addresses require no API key. Public and wildcard binds require `--api-key-file` (see [Bind address](#bind-address) and [API key](#api-key)).
The server speaks plain HTTP without TLS. Place it behind a reverse proxy for remote access (see [Remote access](REMOTE_ACCESS.md)).
Run it in the foreground, or install it as a systemd user service with `./crucible service install` (see [Quick start](QUICKSTART.md)).

See [OpenAI and Pi connections](OPENAI_CLIENTS.md) for SDK examples, lenient fields, and `timings`.
See [Engine JSON-line protocol](SERVER_PROTOCOL.md) for the internal wire protocol and stderr telemetry.

## Run a local server

Build `crucible` and its eight engine plugins with zero Python at runtime (see [Build](BUILD.md)).
Or download a curated checkpoint using the [install guide](../README.md#install-and-serve).

```bash
crucible serve "$CKPT" --ctx 32768
```

Default `--ctx` is `1,048,576` tokens on NemoChonk and Hy4.1-flash, `32,768` on legacy Hy4, and `262,144` on other families.
Native RoPE context without YaRN is `262,144` tokens on Flash-Next and legacy Hy4, and `1,048,576` on other families.

Qwen4 and Flash-Next share prefixes in the paged KV pool. Their separate host cache defaults to `0 MiB`.
Under `--serial`, split contexts, or `CRUCIBLE_LOOP_ADAPTER`, the default host cache is `2,048 MiB`.
Use `--conversation-cache-mib N` to set the budget explicitly.
Paged families share one KV pool. The memory check counts one full context or the explicit pool budget, plus working memory.
With `--fit auto` (default), most families reduce cache, execution width, then context. GLM-5.3-Flash reduces width first.
The server prints the fit. Pass `--fit off` to exit with code 4 instead.

These commands assume exclusive GPU use. On a shared GPU, run through `tools/gpu-run` with a timeout.
Do not run two full engines on the same GPU at once.
GEMM prefill keeps a `1.29 GB` copy of HC weights in memory. It cuts prefill time by about `44 ms` per 4K tokens with identical outputs.

Send a test chat request:

```bash
curl -sS -N http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],
       "temperature":0,"max_tokens":32,"stream":true,
       "stream_options":{"include_usage":true}}'
```

Set `stream` to `false` for one JSON response.

### Model discovery

`GET /v1/models` returns every accepted model ID and its `capabilities`.
The primary ID defaults to the detected model name, or `crucible` if unknown.
Detected names include `nemochonk-nano-95b-a7b-preview`, `qwen4-35b-a3b`, `qwen4-27b`, `qwen3.8-flash-next`, `glm-5.3-flash`, `deepseek-v4.1-flash`, `inkling2-mini`, `muse-glimmer-1.5-30b`, and `Hy4.1-flash`.
Use `--model-id NAME` to override the primary ID.
Without `--model-id`, the server also accepts `crucible` and the loaded family alias: `nemochonk`, `qwen4`, `flash-next`, `glm5`, `deepseek`, `inkling2`, `muse-glimmer`, or `hy4flash`.
Another family's alias returns HTTP 404.

Append mode suffixes to any accepted base ID in strict order:

- Standard modes: `<id>[-prime][-loop[-tN]][-ablit]`
- Experimental synthesis: `<id>[-prime][-ablit]-pro[-n4|-n8|-n16]` (`-loop` and `-pro` are mutually exclusive; see [Pro synthesis](PRO_SYNTHESIS.md))

All four HTTP APIs accept the same IDs. Legacy suffixes (`-canon`, `-abliterated`, `-looped`, `-looped-tN`, `-abliterated-looped`) work standalone, and `-abliterated` also works before `-looped[-tN]` (`-canon` works before `-loop[-tN]` and `-ablit`).
Use canonical `-prime` and `-ablit` when combining with `-pro` or with each other (`-canon-pro`, `-abliterated-pro`, `-prime-abliterated`, and `-abliterated-prime` return HTTP 400).
The default loop count is `2`. Pass `1` to disable looping while keeping other modifiers.
Request fields `crucible_ablate`, `crucible_loop`, and `crucible_loop_passes` also select adapters.
A pass count in the body overrides the ID; bare `"crucible_loop": true` selects `2` passes.
Unavailable modes, wrong suffix orders, or conflicting `false` flags return HTTP 400.

| Capability field | Meaning |
| --- | --- |
| `phase_sampling` | Supports separate reasoning, output, and tool sampling (including multi-token DeepSeek-V4.1 DSML delimiters). |
| `think_moe_top_k` | Accepts a reasoning expert count (`1..=32`), including Mistral 5 Nano. Dense models use fixed routing. |
| `ablate` | Per-request ablation is active (`--ablate <file>` with `--ablate-mode request`). |
| `loop` | Per-request loop passes are active (`CRUCIBLE_LOOP_ADAPTER=...,mode=request`). |
| `prime` | Server provides a verified `-prime` recipe (`qwen4`, `flash-next`, `nemochonk`; mirrored as `canon`; see [Prime mode](PRIME.md)). |
| `vision` | Server loaded still-image support. |
| `active_modifiers` | Ordered active suffixes for this entry, for example `["loop", "ablit"]`. |

A `-prime` recipe applies after API conversion.
It can lock base, output, and tool sampling (`qwen4_moe` locks `tool_sampling` unconditionally, even when `tools` is empty) and select a verified reasoning route.
`X-Crucible-Adapted` and `crucible_adapted` report active rules.

Each entry reports fitted context in `max_model_len` and `context_length`, plus `crucible_version`.
Looped IDs report the lower of the context limit and the loop limit.
`GET /v1/crucible/version` returns the version and git commit.
`GET /v1/crucible/trace` (`?since=<monotonic_s>`, enforces `Host` and API-key checks) returns scheduler trace events since that monotonic timestamp.
`GET /v1/identity` returns build, target, runtime-flag, and checkpoint digest metadata (`object: "crucible.identity"`, `schema_version: 1`).
At startup, the server computes `weights.manifest_sha256` from metadata JSON files and safetensors headers without reading tensor payloads.
Full `weights.sha256` is cached in `$XDG_CACHE_HOME/crucible/weights-digest-v1.json` (fallback `~/.cache/crucible/weights-digest-v1.json`, mode `0600`).
On a cache miss, `weights.sha256` stays `null` until `GET /v1/identity?digest=full` or `CRUCIBLE_IDENTITY_FULL_DIGEST=1`.
`/v1/identity` enforces `Host` and API-key checks. It omits paths, secrets, `allowed_hosts`, and execution width on paged runs.
Enable optional startup update checks with `--update-check` or `CRUCIBLE_UPDATE_CHECK=1`, or run `./crucible update --check` (see [Updates](UPDATES.md)).

### Readiness and load

`GET /health` requires no API key and enforces the `Host` check.
A ready server returns HTTP 200 with `status: "ok"`, `sampling_defaults`, `active`, `queued`, and `context`. Non-paged runs also report `sessions`.
Counts exclude connections still uploading or tokenizing prompts. A stopped engine returns HTTP 503.

`GET /metrics` returns Prometheus load counts, completed engine-job counters, and paged KV gauges (`crucible_kv_pool_supported`, `crucible_kv_pool_pages`).
Continuations, guards, and resumes count as separate jobs; cancelled jobs without `done` are omitted.
`/metrics` enforces `Host` and API-key checks and writes no access log on success.

Start-time memory admission keeps `9,216 MiB` free by default (`8 GiB` OS, `512 MiB` plans, `512 MiB` server).
Use `--memory-reserve-gib N` (`1..128`, batched only) to set both admission and host cache reserves together.
Override them separately with `--admission-reserve-mib N` (`1,024..1,048,576`, batched only) and `--host-reserve-mib N` (`1,024..131,072`).

`POST /v1/completions` accepts a `prompt` string or one token-ID list (no batches).
Request next-token log-probabilities with `logprobs: true` or `top_logprobs` in `0..20`, `max_tokens: 1`, `temperature: 0`, and `stream: false`.
The response returns raw values in `choices[0].logprobs.content`. A penalized token outside the raw top list gets `logprob: null`.

| Family group | Structured output (`response_format`) | `strict: true` tool grammar | `logprobs` / `top_logprobs` |
| --- | --- | --- | --- |
| Qwen4, Flash-Next, NemoChonk, DeepSeek-V4.1, Hy4.1-flash | Supported | Enforced | Supported |
| GLM-5.3-Flash, Inkling-2-Mini, Muse-Glimmer | HTTP 400 (`constraint_unsupported`) | Silent non-strict fallback | HTTP 400 (unsupported by model) |

### List and cancel requests (`GET /v1/requests`, `POST /v1/requests/{id}/cancel`)

Use these routes to list or cancel unfinished generation requests.
Both enforce `Host` and API-key checks and reject wrong methods (HTTP 405) or query strings (HTTP 400).

```bash
curl -sS http://127.0.0.1:8790/v1/requests
curl -sS -X POST http://127.0.0.1:8790/v1/requests/12/cancel
```

`GET /v1/requests` reads counts outside the scheduler lock and omits all prompt text, replies, keys, and paths:

| Field | Meaning |
| --- | --- |
| `id` | Positive integer request ID (starts at `1` per server start; matches `request_id` in logs and `req-<id>` in `/v1/crucible/kv-pool`). For `n > 1`, identifies the first choice and cancels all choices. |
| `state` | `queued`, `prefilling`, or `decoding`. |
| `endpoint`, `streamed`, `choices` | Request route, streaming flag, and value of `n`. |
| `prompt_tokens`, `prefill_done` | Prompt length (`0` before tokenization) and prefilled rows (`--serial` reports `0` until the first token). |
| `completion_tokens` | Generated tokens across all choices so far (excluding an in-progress retry). |
| `age_ms`, `client_request_id` | Elapsed milliseconds since acceptance and validated gateway ID header, if present. |

`POST /v1/requests/{id}/cancel` stops a request in any state (with all choices) and returns `{"id": 12, "status": "cancelled"}`.
Batch mode stops before the next prefill chunk or after the current decode step.
`--serial` finishes the active engine job internally to keep the protocol aligned.
The server writes `crucible_cancel` with `"reason": "api"` (disconnect cancels omit `reason`).
The caller receives HTTP 499 (`request_cancelled`) before headers, an error SSE frame during a stream, or `"The request was cancelled."` on `/v1/messages`.
Repeat cancels or unknown IDs return HTTP 404 (`request_not_found`); malformed IDs return HTTP 400.
Cross-origin requests (`Origin` not matching `Host`) receive HTTP 403.

### Behind a proxy (llama-swap)

Proxies such as `llama-swap`, nginx, or LiteLLM forward the client `Host` header.
Allow proxy names with `--allowed-host HOST[:PORT]` (repeatable or comma-separated; overrides `CRUCIBLE_ALLOWED_HOSTS`).
An entry without a port matches any port. Matching ignores case, leading port zeros, and one trailing dot.
Strict mode refuses missing or unlisted `Host` headers (HTTP 403) and duplicate `Host` headers (HTTP 400).
See [Remote access](REMOTE_ACCESS.md) for nginx TLS settings.

```yaml
healthCheckTimeout: 600
models:
  crucible:
    proxy: http://127.0.0.1:${PORT}
    cmd: >
      /path/to/crucible serve /path/to/checkpoint
      --port ${PORT}
```

`llama-swap` launches `crucible serve` with absolute paths and polls `/health` (or `/v1/models`) until HTTP 200.

### Bind address

`--host ADDRESS` binds an IPv4 or IPv6 literal (default `127.0.0.1`). Hostnames and zone IDs exit with code 2.
Wildcard `::` sets `IPV6_V6ONLY=0` so IPv4 clients connect too.

Loopback and private LAN addresses start without a key. Non-loopback private binds print a warning.
Public, wildcard (`0.0.0.0`, `::`), mapped IPv6, and reserved addresses require `--api-key-file` (exit 2 without it).
The Docker image is the one exception (`CRUCIBLE_CONTAINER_OPEN_BIND=1` with a container marker).
In Docker, `0.0.0.0` and `::` start without a key.
The default loopback `Host` allowlist (`localhost`, `127.0.0.1`, `[::1]`, and any non-wildcard bind address, excluding `0.0.0.0` and `::`) stays active.
Set `--api-key-file`, `--allowed-host`, or `CRUCIBLE_ALLOWED_HOSTS` to allow other hostnames (see [Docker](DOCKER.md)).
Outside Docker, an unkeyed server enforces the same strict `Host` validation.
See [Security](../SECURITY.md) for the full exposure and threat model.

### API key

Create a key file with `./crucible api-key` (`~/.config/crucible/api-key` or `$XDG_CONFIG_HOME/crucible/api-key`; use `--path` or `--force` to override or rotate).
Toggle key enforcement for `./crucible start` and the service with `./crucible setup --api-key` or `./crucible setup --no-api-key` (add `--yes` for scripts).

Pass `--api-key-file PATH` (absolute path) to `crucible serve`.
The file must be a regular file owned by the server user, mode `0600` or stricter, and at most `1,024` bytes.
It must hold one key of `32` to `256` characters from `A-Z a-z 0-9 . _ ~ + / = -` (exit 78 otherwise).
The server keeps only a SHA-256 digest and never logs the key.
Every route except `GET /health` requires `Authorization: Bearer KEY` or `x-api-key: KEY`.
Duplicate auth headers return HTTP 400. Missing or invalid keys return HTTP 401 (`authentication_error` with `WWW-Authenticate: Bearer`) and log `crucible_error` with reason `auth`.

### System prompt file (`--system-prompt-file`)

Use `--system-prompt-file PATH` to prepend fixed text to the first system message of every chat request on every family.
`PATH` expands `~` and must name a regular non-symlink UTF-8 file of `1..65536` bytes.
The server opens and checks the file once at startup, trims outer whitespace, and exits with code 2 on any error.

If the chat starts with `system`, the server prepends `<file text>\n\n` (or replaces whitespace-only text); otherwise it adds a leading `system` message.
Later system messages stay unchanged.
Restart the server to apply edits.
`GET /v1/identity` reports `system_prompt_enabled` (boolean) and the startup banner prints `System prompt file: on`, hiding the path and text.
`/apply-template` and `/tokenize` return the rendered prompt and token IDs including the file text.

### Tokenize and apply the template (`POST /tokenize`, `POST /v1/tokenize`, `POST /apply-template`)

These CPU-only routes accept OpenAI request shapes without touching the engine, queue, or cache.

- `/tokenize` and `/v1/tokenize` with `{"content": "text"}` return `{"tokens": [...]}` using raw completion tokenization. Special-token strings parse as control tokens, and token-ID lists pass through. `add_special` and `parse_special` are accepted no-ops; `with_pieces: true` or mixing `content` and `messages` returns HTTP 400.
- `/tokenize` with `{"messages": [...]}` returns the exact prompt token IDs for `/v1/chat/completions`, including `--min-thinking-tokens` skipping.
- `/apply-template` with `{"messages": [...]}` returns `{"prompt": "..."}` as rendered by the checkpoint template (images render as single placeholders).

### Token count (`POST /v1/messages/count_tokens`)

`POST /v1/messages/count_tokens` accepts an Anthropic Messages body (query strings such as `?beta=true` are allowed) and returns `200 {"input_tokens": N}` on the CPU via `Service::prompt_ids` (`rust/crucible-server/src/service.rs`).
The count uses the request's resolved thinking mode (`thinking.type: "disabled"` or `--default-thinking off` counts the thinking-off prompt).
Because count bodies omit `max_tokens`, `--min-thinking-tokens` never skips thinking here.
`rust/crucible-server/src/anthropic.rs` maps Anthropic fields onto chat requests:

| Anthropic field | Mapped chat behavior |
| --- | --- |
| `system` (string, text blocks, or `null`) or `system` message | First `system` message (`"system": null` counts as absent) |
| User `text` and `image` blocks, or string content | One `user` message (images active when vision loads) |
| User `tool_result` blocks | One `tool` message each before user text (`tool_call_id = tool_use_id`; `is_error: true` prefixes `Error: `; a `tool_reference` becomes the line `Tool loaded: NAME`). `tool_name` follows function name rules (`1..128` ASCII letters, digits, underscores, periods, or hyphens), and names absent from `tools` are accepted. |
| Assistant `text`, `thinking`, `tool_use` blocks | `content`, `reasoning_content` (`redacted_thinking` ignored), and `tool_calls` |
| `tools` (`name`, `description`, `input_schema`, `strict`, `allowed_callers`) | Function tools (`parameters = input_schema`, up to `256` tools; `allowed_callers` accepts `"direct"`; server tools refused) |
| `defer_loading` on a tool (`true`, `false`, or `null`) | The tool stays in the prompt and callable, with the same limits as other tools; other types return HTTP 400 |
| `stop_sequences` | Up to `64` stop strings (`1..4096` UTF-8 bytes each); OpenAI `stop` stays at `4` strings |
| `tool_choice` (`auto`, `none`, `any`, named `tool`) | `auto`, `none`, `required`, or named function |
| `disable_parallel_tool_use: true` | `parallel_tool_calls: false` |
| `thinking` (`disabled`, `enabled`, `adaptive`) | `enable_thinking` (`budget_tokens` maps to `max_thinking_tokens` when `enabled`) |
| `output_config.effort` | Forwards all eight effort words (`off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) directly to `reasoning_effort` |
| `output_config.format` (`json_schema`) | `response_format` `json_schema` |
| `enable_thinking`, `reasoning_effort`, `chat_template_kwargs` | Same as Chat Completions (including inside `extra_body`) |
| `cache_control: {"type":"ephemeral"}` on blocks or tools | Up to 16 64-token-aligned breakpoints on `/v1/messages` (ignored by `count_tokens`) |
| `context_management` (object or `null`) | Shape checked, zero edits applied. `edits` is the only key: up to `16` objects, each with a `type` of 1 to 128 letters, digits, underscores, periods, or hyphens. Other shapes return HTTP 400. |
| Generation fields, `metadata`, `service_tier`, `citations` | Validated or ignored; unsupported fields (`container`, `mcp_servers`, `frequency`, `diagnostics`) return HTTP 400 |

### Connection limits and safety

| Protection | Rule and behavior |
| --- | --- |
| Concurrent connections | Up to `256` active connections. Unkeyed servers return HTTP 503 immediately above `256`. Keyed servers admit up to `64` waiters and can evict idle unauthenticated connections (see [Security](../SECURITY.md#limits-on-connections)). |
| Request timeouts | `10 s` for the request line and headers (`head_deadline_seconds`), then `60 s` for the body (`read_deadline_seconds`). Stalled stream writes abort after `30 s` on both batched and `--serial` connections. |
| Request framing | Refuses any `Transfer-Encoding` header (even empty), bare CR, obs-fold, and malformed header lines with HTTP 400. Requires a single ASCII decimal `Content-Length` (HTTP 411) and `Content-Type: application/json` (HTTP 415). |
| Line and body limits | Exceeding `ready.line_bytes` (`max(2 MiB, 8 * ctx + 1 MiB)` on `engine/serve` and NemoChonk; `16 MiB` on hosted plugins) or `--max-body-mib` returns HTTP 413. Request JSON bodies and nested tool-call arguments have a limit of `500,000` nodes and `48 MiB` of structural weight. Violations return HTTP 400 (`invalid_request_error`, with `code: "json_node_limit"` on OpenAI and utility routes; `/v1/messages` omits `code`). Concurrent POST uploads share a server-wide byte budget of `min(512 MiB, 16 * --max-body-mib)` or `--max-body-mib` if larger (HTTP 503 with `Retry-After: 1`). |
| Per-client cap | `--max-requests-per-client N` (`0..64`, default `0`) limits open requests per peer IP (HTTP 429). |
| Server-only environment | `CRUCIBLE_NO_BANNER` suppresses the startup banner. `CRUCIBLE_CONTAINER_OPEN_BIND` and `CRUCIBLE_LENIENT_FIELDS` also stay in the Rust server (`SERVER_ONLY_VARIABLES` in `rust/crucible-server/src/sched/backend.rs`) and never pass to engine plugins. |
| Engine errors and switches | Unknown engine errors log as `other` with length and SHA-256 prefix unless `--log-engine-errors` is set. Only `kServe` switches in `engine/switches.h` (`ENGINE_KEEP_SWITCHES` in `rust/crucible-server/src/sched/backend.rs`) pass to plugins; others are stripped and logged once. |
| Content special tokens | `--content-special-tokens text` (default) encodes special-token strings in client content as literal text; `--content-special-tokens parse` restores legacy parsing. Model-generated added tokens keep their IDs when echoed verbatim for replay (cleared on restart). `/v1/completions` keeps raw control tokens. |
| Adaptive prefill | `CRUCIBLE_PREFILL_ADAPT` (NemoChonk batch mode, multiple of 128 in `512..2048`, off by default) shrinks interleaved chunks past `100,000` prefix tokens and tightens `--prefill-interleave` toward `2`. |

## Supported request options

| Field | Range, default, and rules |
| --- | --- |
| `temperature` | Finite `0..2`. Flag `--temperature` overrides family default. |
| `top_k` | Per-request integer `0..=vocab` (`0` disables; values above the model vocabulary return HTTP 400). Startup CLI `--top-k` accepts `0..262144` on NemoChonk and `0..248320` on other families, clamped to `vocab`. |
| `top_p`, `min_p` | Finite `0..1`. Flags `--top-p`, `--min-p`. |
| `seed` | Unsigned 64-bit integer; omitted or `null` uses system entropy. Every reply reports `seed`. |
| `presence_penalty`, `frequency_penalty` | Finite `-2..2`. Applies to reply tokens only (`c > 0` occurrences). |
| `repetition_penalty` (`repeat_penalty`) | Finite `0.01..2`. Applies across full prompt and reply before other penalties and filters, on greedy and sampled runs. |
| `max_tokens` / `max_completion_tokens` | Positive integer (`null` means omitted; sending both returns HTTP 400). Default follows `--default-max-tokens` (`max`). |
| `stop` | One string or up to 4 strings (`1..4096` UTF-8 bytes each). `null` or `[]` disables. |
| `stream`, `stream_options.include_usage` | Booleans; `include_usage` appends a final SSE usage chunk. |
| `spec` | Draft depth (`0` disables). Qwen4, Flash-Next, GLM-5.3, DeepSeek-V4.1, Inkling-2, and Hy4.1-flash: `0..7` (default `7`; `0` only on Hy4.1-flash with `--mtp-window 0`). NemoChonk: `0..5` (default `5` single-stream greedy, `3` sampled or multi-stream; `0..15` default `15` with `--dflash`; `0` only with `--mtp-window 0`). Muse-Glimmer: `0` without `--dflash`, `0..15` (default `15`) with `--dflash`. Legacy Hy4: `0` only. |
| `draft_q`, `draft_head`, `draft_adapt` | `draft_q`: `0..1`, default `0.3` (`0` disables). `draft_head`: `64k` (default) or `full`. `draft_adapt`: `0` or `1` (`1` requires `64k`). Batch mode rejects `draft_head: "full"`, `draft_adapt: 1`, and `draft_q: 0` (HTTP 400; serial only). |
| `mtp_prefix` | `0..262144`; defaults to `--mtp-window`. |
| `enable_thinking` | Boolean; defaults to `--default-thinking` (`on` for Qwen4, NemoChonk, DeepSeek-V4.1, GLM-5.3, Inkling-2, Muse-Glimmer, and Hy4.1-flash; `off` for Flash-Next and legacy Hy4). On NemoChonk, `false` appends `[THINK][/THINK]` and strips it from `cache_prefix_tokens`. |
| `reasoning_effort` | `off`, `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`. Rendered per family: Flash-Next uses the generic level (`off`/`none` -> thinking off, `minimal`/`low` -> `low`, `medium` -> `medium`, `high`/`xhigh`/`max` -> `xhigh`). Qwen4 maps thinking off to `off`, `minimal`/`low` to `low`, `medium`/`high` to `high`, and `xhigh`/`max` to `xhigh`. NemoChonk and GLM-5.3-Flash map `off`/`none`/`minimal`/`low` to `low` (NemoChonk also sets `enable_thinking: false` and prefills `[THINK][/THINK]` on `off`/`none`), `medium`/`high` to `high`, and `xhigh`/`max` to `max`. DeepSeek-V4.1 maps `off`/`none` to thinking off, `minimal`/`low` to `50`, `medium`/`high`/`xhigh` to `75`, and `max` to `100`, plus numeric `1..=100` (integers or digit strings). Inkling-2-Mini maps `off`/`none` to `0.0`, `minimal` to `0.1`, `low` to `0.2`, `medium` to `0.7`, `high` to `0.9`, and `xhigh`/`max` to `0.99`. Muse-Glimmer maps `off`/`none`/`minimal`/`low` to `low` (`8`), `medium` to `medium` (`32`), `high` to `high` (`256`), and `xhigh`/`max` to `xhigh` (`512`). Hy4.1-flash maps thinking off to `no_think` and all enabled words (`minimal`..`max`) to `high` (legacy Hy4 maps `minimal`..`high` to `high` and `xhigh`/`max` to `max`). |
| `chat_template_kwargs` | Accepts `enable_thinking`, `preserve_thinking` (`false` keeps only post-last-user reasoning), `reasoning_effort`, and thinking budget fields. |
| `ignore_eos` | Boolean (default `false`), accepted top-level or in `extra_body` on all four APIs. Sends empty `stop_ids`. Skips implicit `--thinking-answer-room`, `--min-thinking-tokens`, and server-level `--max-thinking-tokens` caps, honors explicit per-request thinking budgets, and runs to `max_tokens` unless a caller `stop` string matches. Incompatible with structured output or enforced tool grammars (HTTP 400). |
| `n` | Integer `1..16` on paged families. See [Several choices](#several-choices-n). |
| `return_token_ids` | Adds `token_ids` (non-streamed) or `token_id` (streamed), including stop IDs. Choices also report `stop_reason` (matched `stop` string or `null`). |

### Speculative drafting and capture flags

| Flag | Scope and rules |
| --- | --- |
| `--mtp-window N` (`0..262144`) | Qwen4 (default `0`) and Flash-Next (default `4096`): `0` sets an unbounded full-prompt MTP window (`N > 0` reserves `min(ctx, 262144, N + 33024)`); send `"spec": 0` per request to disable MTP. GLM-5.3, DeepSeek-V4.1, Hy4.1-flash (all default `4096`), and NemoChonk (without `--dflash`): `0` disables MTP at startup. |
| `--lookup N` (`0..7`) | Prompt lookup depth (minimum 8-token match). Default `0` on Hy4.1-flash and NemoChonk; `7` on other families. Outputs do not change. |
| `--draft-blocks FILE` | Batch mode only (absolute path, `1..65536` bytes, sorted unique 128-token block IDs in `[0, 1940)`). Replaces built-in 512-block (`64K`) head (`0.205 MB/block` 5-bit, `0.246 MB/block` 6-bit). |
| `--draft-capture DIR` | Batch mode, off by default (absolute path, mode `0700`, owned by user, non-symlink, `DIR/.lock`). Writes counts-only `draft-counts-YYYY-MM-DD.json` (`0600`) every 10 minutes and on stop (`--draft-stats` adds `draft-stats-YYYY-MM-DD.json`). `--draft-capture-mode tokens` (explicit approval only; capped by `--draft-capture-max-gib`) writes a training spool instead. |

### Thinking separation and guards

For families with a thinking end tag (Qwen `248069`, Hy4 `120030`, NemoChonk `[/THINK]`), tokens up to the tag populate `reasoning_content` and `reasoning_tokens`.
Tokens after the tag populate `content` and tool parsing.
Plain-text `</think>` pieces stay in reasoning when the checkpoint defines a dedicated end-tag token.
Inkling uses separate channel messages without forced thinking closes.

- **Answer room (`--thinking-answer-room auto|N`):** Reserves tokens for the final answer (`auto` default; `0` under `CRUCIBLE_EXACT=1`). Per-request budgets (`max_thinking_tokens`, `thinking_budget_tokens`, `thinking_budget`, `thinking_token_budget`) override `--max-thinking-tokens N`.
- **Short-reply skip (`--min-thinking-tokens N`, default `256`):** Turns thinking off for default-thinking requests when `max_tokens - room < N` (`max_tokens <= 340` under `auto`, unless the request enables thinking or sets a budget). Sets `reasoning_skipped_by: "min_thinking_tokens"`.
- **Thinking loop guard (`--thinking-loop-guard on|off`, default `on`; off under `CRUCIBLE_EXACT=1`):** Stage 1 applies a DRY repeat penalty inside open thoughts. Stage 2 closes looping thoughts (`reasoning_closed_by: "loop_guard"`).
- **In-place continuation:** Backends advertising `append` hold the slot at close and prefill only close tokens (see [Held requests and append](#held-requests-and-append)). This includes Mistral 5 Nano, Qwen4, and Flash-Next with `CRUCIBLE_EXACT=0`. Fallback jobs replay reasoning from the prompt snapshot and omit `prompt_tokens_details`.

See [Thinking guards](THINKING_GUARDS.md) for formulas, per-family close text rules, and measured rates.

### Queues, streaming, YaRN, and caching

- **Paged concurrency:** When requests wait, decoders take turns. The first target is `8` to `256` tokens. After a cache miss, a longer turn limits repeated prefill. The [shared pool](UNIFIED_KV_POOL.md) grows on demand and contracts under memory pressure. Use `--state-dir` for SSD spill.
- **Compatibility:** On paged runs, `--streams` hints at execution width, not request count. The server ignores oversized hints. `--serial` excludes `--streams` and processes one request at a time. Full queues return HTTP 503.
- **Headers and keepalives:** Streams send HTTP 200 headers before prefill (deferred during `--extend-tool-tails` wait or grammar compilation) and emit the SSE comment `: keepalive` every `10 s`. Non-streaming HTTP 200 replies include `X-Crucible-Queue-Wait-Ms` (integer milliseconds in queue, or maximum across choices for `n > 1`; omitted on streams, errors, or unavailable timings).
- **Wait limits and disconnects:** Wait caps are `3,600 s` to first token and `360 s` between tokens (reset up to `1,800 s` while disk reads sustain `>= 256 KiB/s`). New prefill rows start the cap again ([Long context](LONG_CONTEXT.md#wait-limits-and-keepalives)). One engine command can be silent for `300 s`. Disconnect polling runs every `0.25 s`.
- **Clamping and YaRN:** Oversized prompts return HTTP 400 (`exceeds the context window`). `--clamp-max-tokens` (default) clamps `max_tokens` to fit (`--no-clamp-max-tokens` returns HTTP 400). YaRN activates when `--ctx` exceeds native RoPE positions (`262,144` on Flash-Next and legacy Hy4; `1,048,576` on other families) or `CRUCIBLE_ROPE_MODE=auto:2|auto:4` is set. On a YaRN server, `--yarn-reply-reserve N` (default `32,768`) keeps short requests on plain RoPE and routes longer ones through YaRN (`crucible_rope` logs events).
- **Fields and body caps:** `--lenient-fields on` (default) ignores safe non-semantic fields and rejects all other unknown fields. Pass `--lenient-fields off` or `CRUCIBLE_LENIENT_FIELDS=0` to reject every unknown field (see [OpenAI and Pi connections](OPENAI_CLIENTS.md)). Default body limit is `256 MiB` with vision (`--max-body-mib 1..1024`) and `16 MiB` text-only (16 bytes per `--ctx` token yields `16 MiB` at the `1,048,576`-token cap; `--max-body-mib 1..64`).
- **Caches:** With a paged KV pool or positive `--conversation-cache-mib`, the server caches tokenized chat segments (`<= 16,384` segments, `64 MiB` cap, `cache_control: "auto"`). Legacy Hy4 omits both caches. See [Conversation cache](CONVERSATION_CACHE.md), [Unified KV pool](UNIFIED_KV_POOL.md), and [Session replay](SESSION_REPLAY.md).

### Mid-prefill cache checkpoints

Paged-KV engines support two mid-prefill checkpoint controls:

- **Anthropic `cache_control: {"type": "ephemeral"}` breakpoints** on `POST /v1/messages`: Breakpoints align down to the 64-token grid, clamp outside image spans, deduplicate, sort, and cap at 16 entries. The server sends `"cache_breakpoints"` when `cache_control != "bypass"` and `ready.cache_breakpoints` is true.
- **Periodic checkpoints (`--prefill-checkpoint-interval N`):** `0` (default, off) or a positive multiple of `64` up to `1,048,576`. Requires a [unified paged KV pool](UNIFIED_KV_POOL.md) in batched mode. Reported in `GET /v1/identity`.

Under `CRUCIBLE_EXACT=1`, `--prefill-checkpoint-interval > 0` fails at startup; Anthropic ephemeral requests return HTTP 200 (DeepSeek-V4.1 saves full decoder checkpoints at explicit breakpoints; other paged engines skip splits).
`cache_control: "bypass"` skips all splits and saves.
A full host checkpoint store evicts the least valuable checkpoint first. The last periodic cut must
precede the prompt end. Startup warns if `floor((ctx - 1) / interval) * checkpoint_bytes` exceeds the
host budget for one full-length prompt. Turn checkpoints and explicit breakpoints share that budget.
See [Choosing a checkpoint interval](CONVERSATION_CACHE.md#choosing-a-checkpoint-interval).

| Family | Checkpoint size | 64-token page size | Default budget (`cache_mib=0`) | Periodic checkpoints at 131,072 tokens (`interval=4096 / 8192 / 16384 / 32768`) |
| --- | --- | --- | --- | --- |
| Mistral 5 Nano (NemoChonk) | `31,666,176 B` (`30.20 MiB`) | `411,904 B` (`402.25 KiB`) | `120.80 MiB` (4 ckpts) | `936.2 / 453.0 / 211.4 / 90.6 MiB` |
| Qwen4-35B-A3B (`span-16` / `span-8`) | `95,026,688 B` (`90.62 MiB`) / `83.07 MiB` | `1,351,680 B` (`1,320 KiB`) | `2,048 MiB` (22 / 24 ckpts) | `2,809.4 / 1,359.4 / 634.4 / 271.9 MiB` (`span-16`) |
| Flash-Next (`span-16` / `span-8`) | `166,036,480 B` (`158.34 MiB`) / `144.74 MiB` | `1,622,016 B` (`1,584 KiB`) | `2,048 MiB` (12 / 14 ckpts) | `4,908.7 / 2,375.2 / 1,108.4 / 475.0 MiB` (`span-16`) |
| GLM-5.3-Flash | `81,391,616 B` (`77.62 MiB`) | `441,344 B` (`431.00 KiB`) | `512 MiB` (6 ckpts) | `2,406.3 / 1,164.3 / 543.3 / 232.9 MiB` |
| DeepSeek-V4.1-Flash (MTP / no MTP) | `2,930,704 B` (`2.79 MiB`, includes `4 B` trailer) / `2.60 MiB` | `56,960 B` (`55.625 KiB`) | `512 MiB` (183 MTP ckpts) | `86.6 / 41.9 / 19.6 / 8.4 MiB` |
| Hy4.1-flash (draft / no draft) | `17,766,424 B` (`16.94 MiB`) / `16.89 MiB` | `983,040 B` (`960.00 KiB`, BF16) / `516.75 KiB` (FP8/Q8) | `67.77 MiB` (4 draft ckpts) | `525.2 / 254.2 / 118.6 / 50.8 MiB` (draft) |
| Inkling 2 Mini | `171,606,016 B` (`163.66 MiB`) | `2,097,152 B` (`2.00 MiB`) | `0 MiB` | `5,073.3 / 2,454.8 / 1,145.6 / 491.0 MiB` |
| Muse-Glimmer-1.5-30B | `81,788,928 B` (`78.00 MiB`) | `851,968 B` (`832 KiB`) | `0 MiB` | `2,418.0 / 1,170.0 / 546.0 / 234.0 MiB` |

### Several choices (`n`)

`/v1/chat/completions` and `/v1/completions` accept `n` from `1` through `16` on paged runs, independently of `--streams`.
Other modes accept up to the configured concurrency or `16`, whichever is lower. Other values return HTTP 400.
`/v1/responses` and `/v1/messages` return one choice.

- Choice `i` uses seed `(seed + i) mod 2^64` (or independent entropy when omitted) and reports its own `seed`, `timings`, outputs, `finish_reason`, and `logprobs`.
- `usage.prompt_tokens` counts the prompt once; `usage.completion_tokens` sums all choices; `crucible_metrics` lists one item per choice.
- Streamed chunks interleave by `index`. One choice error aborts the request; client disconnect (including half-close) cancels all choices.
- Mistral 5 Nano, Qwen4, and Flash-Next can fork the first choice at prompt end (see [Forks](#forks)). Otherwise, siblings use ordinary prefix lookup.

### Server defaults

Sampling fallback defaults for each family and thinking mode across all four APIs (`frequency_penalty: 0`, `repetition_penalty: 1`):

| Family and mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash-Next or Qwen4, thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| Flash-Next or Qwen4, non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 |
| GLM-5.3-Flash, either mode | 1.0 | 0.95 | 0 | 0 | 0 |
| DeepSeek-V4.1, either mode | 1.0 | 1.0 | 0 | 0 | 0 |
| Inkling-2-Mini, either mode | 1.0 | 1.0 | 0 | 0 | 0 |
| Muse-Glimmer, either mode | 1.0 | 0.95 | 64 | 0 | 0 |
| Mistral 5 Nano (NemoChonk), either mode | 1.0 | 1.0 | 0 | 0.005 | 0 |
| Hy4.1-flash or legacy Hy4, either mode | 0.9 | 1.0 | 0 | 0 | 0 |

Precedence order:

1. Checkpoint `generation_config.json` (`do_sample: false` or `temperature: 0` falls back to family defaults; Hy4 uses `top_k: -1` for off).
2. Family fallback table above (Qwen4 and Flash-Next switch standard thinking values to non-thinking values when thinking is off).
3. Startup CLI flags (applied in both modes): `--temperature` (`0..2`), `--top-k` (`0..262144` NemoChonk, `0..248320` others; clamped to vocab), `--top-p`, and `--min-p` (`0..1`). Also `--presence-penalty` / `--frequency-penalty` (`-2..2`), `--repetition-penalty` (`0.01..2`), `--output-sampling-preset` (`none`, `vendor-non-thinking`), and `--default-max-tokens` (`1..262144`, `max`).
4. Non-null request fields.

At `temperature: 0`, probability filters turn off. At `temperature <= 0.05`, implicit checkpoint and family penalties turn off while explicit penalty flags and request fields remain active.
Scoring requests default to `temperature: 0` and require `max_tokens: 1`.
`GET /health` and `GET /v1/models` expose active defaults in `sampling_defaults`.
Set `CRUCIBLE_EXACT=1` for byte-exact greedy runs across speculation widths, batch sizes, and cache states (for Qwen4 limits, see [QWEN4.md](QWEN4.md#batch-exactness)).

### Sampling and expert counts by phase

Chat requests can override sampling after reasoning (`output_sampling`) and inside tool calls (`tool_sampling`), and override MoE reasoning width (`think_moe_top_k` in `1..min(experts, 32)` with optional `think_moe_alpha_norm: true`):

```json
{
  "enable_thinking": true,
  "temperature": 1.0,
  "top_k": 20,
  "output_sampling": {"temperature": 0.7},
  "tool_sampling": {"temperature": 0},
  "think_moe_top_k": 4,
  "think_moe_alpha_norm": true
}
```

`output_sampling` inherits omitted fields from the request, and `tool_sampling` inherits from `output_sampling`. All phases share one seed and penalty history.
When thinking is off, `output_sampling` starts at token 1.
On Mistral 5 Nano and DeepSeek-V4.1, a tool start inside an open thought ends reasoning when `tools` is nonempty.
On Mistral 5 Nano, a later `[/THINK]` marks the call as a rehearsal and resumes output sampling.

Qwen4 MoE, Flash-Next, GLM-5.3, Inkling-2, DeepSeek-V4.1, and Mistral 5 Nano accept `think_moe_top_k` (dense models return HTTP 400).
Mistral 5 Nano keeps prompt prefill at native width (`10`) and applies `think_moe_top_k` only to generated and resumed reasoning tokens.
Other supported families apply it to prompt and reasoning, reverting to native width at reasoning close.
`think_moe_alpha_norm: true` requires `think_moe_top_k`.
See [Phase and routing wire fields](SERVER_PROTOCOL.md#phase-and-routing-wire-fields) for the `batch-v1` capability fields.

## Image input

Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano, and Hy4.1-flash enable vision automatically when the vision tower fits in UMA memory.
If memory is too tight, the server logs one line and runs text-only.
Muse-Glimmer starts text-only by default and requires `--vision` for still images.
Inkling-2-Mini and legacy Hy4 accept text only.
Pass `--no-vision` to reclaim RAM, or `--vision` to require vision at startup.
Passing `--vision-max-pixels`, `--vision-max-images`, `--vision-max-image-mib`, or `--max-body-mib > 64` also requires vision and disables automatic fallback to text-only on tight memory.
Without vision, image requests return HTTP 400. Active vision raises the default body limit to `256 MiB` (`--max-body-mib` up to `1,024 MiB`).

Send OpenAI `image_url` parts (base64 `data:` URLs or bare base64) on `/v1/chat/completions`, `input_image` parts on `/v1/responses`, or Anthropic base64 `image` blocks on `/v1/messages`:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
  {"type": "text", "text": "What does the red button say?"}]}
```

Supported formats are `PNG`, `JPEG`, `WebP`, `GIF`, and `BMP`.
Muse-Glimmer rejects animated `GIF` and `WebP` files with HTTP 400; other vision families decode frame `0`.

| Vision family | Default `max_pixels` | Grid and resize | Padding and token formula |
| --- | ---: | --- | --- |
| Qwen4, Flash-Next | `2560x1440` (`3,686,400`) | Unit `32`, bicubic, min `256x256` | No pad; `(H/32) * (W/32)` |
| GLM-5.3-Flash | `1792x1792` (`3,211,264`) | Unit `28`, bicubic, min `16 * 28^2` | Right/bottom `[0,0,0]` pad; `(H/28) * (W/28)` |
| DeepSeek-V4.1-Flash | `2048x2048` (`4,194,304`) | Patch `14`, `3x3` downsample, bicubic, min `544x544` | Centered `[127,127,127]` pad; `<= 1,024` tokens |
| NemoChonk (Mistral 5 Nano) | `1540x1540` (`2,371,600`) | Unit `28`, longest side `<= 1540`, bicubic | No pad; `(H/28) * (W/28 + 1)` |
| Hy4.1-flash | `2048x2048` (`4,194,304`) | Unit `32`, bicubic, min `512x512` | No pad; `(H/32) * (W/32 + 1)` |
| Muse-Glimmer | `4096 * 28^2` (`3,211,264`) | Unit `28`, Lanczos, EXIF orientation, still only | `> 200:1` centered `[128,128,128]` pad; `<= 4,096` patches/image, `16,384`/prompt |

- **Preprocessing:** Muse-Glimmer discards alpha and applies EXIF orientation. Other vision families ignore EXIF orientation, composite alpha onto white, and reject aspect ratios above `200:1`. `--vision-max-pixels` (`65,536..4,194,304`) overrides the family pixel cap.
- **Limits:** Only `user` and `tool` messages accept images. Limits are `256` images (`--vision-max-images`), `16 MiB` encoded per image (`--vision-max-image-mib`), and `4x` the pixel cap before resize. Additional caps enforce `256 MiB` cumulative decoded RGB per request, `128` progressive JPEG scans (`128 MiB` decoder RAM), and `16 MiB` PNG metadata. HTTP/HTTPS URLs and video parts return HTTP 400. Oversized image token counts fail before decoding further images.
- **Caching:** Resized RGB8 images stage through private `/dev/shm` files (`0700` dir, `0600` files, deleted after completion) and key prefix reuse by SHA-256 digest. Muse-Glimmer requires identical images in the same order and token offsets. Text-only prompts produce identical tokens with vision on or off.

## Free-form findings with a final verdict

Use the `triggered_suffix` extension in `response_format` (`/v1/chat/completions`) or `text.format` (`/v1/responses`) for free-form text ending in one constrained label:

```json
{
  "messages": [{"role": "user", "content": "Review the change: remove the null check. Give findings first. End with plain text, without Markdown: VERDICT: followed by a space and PASS or FAIL."}],
  "enable_thinking": true,
  "max_tokens": 2048,
  "response_format": {
    "type": "triggered_suffix",
    "trigger": "VERDICT: ",
    "choices": ["PASS", "FAIL"]
  }
}
```

The first exact `trigger` match in the answer (never inside reasoning) starts the suffix grammar.
The engine then permits only one entry from `choices` followed immediately by the end-of-turn token.
Wait for `finish_reason: "stop"` (or `status: "completed"`) and treat truncated replies as missing a verdict.

- `trigger`: `1..64` printable ASCII characters, cannot start with a space, and cannot overlap itself.
- `choices`: `1..16` distinct labels (`1..32` ASCII letters, digits, underscores, or hyphens); no label may contain `trigger` or prefix another label.
- Extra fields, invalid values, or nonempty `tools` (even with `tool_choice: "none"`) return HTTP 400. Stop strings do not cut `triggered_suffix` or forced-call grammars short.

## Tool calls

Chat routes accept OpenAI `tools`, `tool_choice` (`auto`, `none`, `required`, or named function), and `parallel_tool_calls`.
The server validates and returns calls (`finish_reason: "tool_calls"`) and never executes functions.

### Streaming and grammar modes

A call grammar activates for `strict: true` tools, `tool_choice: "required"` or named functions, or `response_format` with tools:

- **Without a grammar:** Each validated call emits whole in one `delta.tool_calls` chunk (`parallel_tool_calls: false` buffers calls until reply end).
- **With a grammar:** Call ID, name, and plain-string parameters stream as written; other parameters emit on close. If a streamed call fails a late check, the stream ends with `finish_reason: "length"` so clients skip partial execution.
- **Overrides:** `--stream-tool-calls off` buffers all calls until end. On `/v1/messages`, `eager_input_streaming: false` buffers one tool's `tool_use` block until close.
- **Mistral 5 Nano auto syntax:** With `tool_choice: "auto"` and no strict tools, Mistral 5 Nano enforces `[TOOL_CALLS]name[ARGS]{...}` syntax automatically while leaving prose and thinking free. It skips under `ignore_eos` or `> 1 s` compile, caches `64` grammars, and retries once without grammar on a dead-end.

### Call formats and validation

- **Tagged formats:** Qwen4, Flash-Next, GLM-5.3, DeepSeek-V4.1 (DSML), and Hy4 parse checkpoint tags (plus JSON inside `<tool_call>` tags, lenient whitespace/quotes, and Checkpoint `<invoke>` calls when non-strict). Example markup in Markdown code blocks, quotes, or lines with trailing text stays content (capped at `128` examples).
- **Native JSON (`Mistral 5 Nano`, `Inkling-2-Mini`):** Validated as a complete call group and emitted whole.
- **Native ATEM XML (`Muse-Glimmer`):** Uses an iterative single-pass parser for `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>` blocks using tool schemas. It rejects duplicate parameters, duplicate `name` attributes, and JSON spans crossing sibling tags. Declared string parameters keep raw text; other values decode finite JSON or stay strings. Malformed or unterminated XML returns as content with `tool_call_fallback: true`.
- **Fallback and schema checks:** Well-formed non-strict calls that fail only JSON Schema checks still emit as `tool_calls` (`crucible_tool_pass`). The client then returns schema errors to the model. Duplicate identical Qwen parameters deduplicate (`duplicate_parameter`). Malformed calls, policy violations, or strict failures return as `content` with `usage.tool_call_fallback: true` and a fixed code in `usage.tool_call_invalid`.
- **History and limits:** Tool results use `{"role":"tool","tool_call_id":"...","content":...}` (`null`, omitted, or `[]` means empty). Truncated history JSON auto-closes; duplicate keys or `NaN` return HTTP 400. Non-strict MCP requests allow `256` tools (`MAX_TOOLS`), `128`-byte dotted names (`[A-Za-z0-9_.-]`), `65,536` nodes, `262,144` work steps (`MAX_SCHEMA_WORK`), and `512 KiB` UTF-8. Strict grammars keep `4,096` nodes, `16,384` steps, and a `1 MiB` cumulative cap (`MAX_SPEC_BYTES` / `kMaxSpecBytes`). They support canonical `allOf`, disjoint `oneOf`, root `anyOf` object unions, and raw-string regex constraints. Both cap refs at `512`, depth at `64`, and ref chains at `32`, with no regex execution.
- **Coding-agent parity:** `/v1/chat/completions` and `/v1/responses` accept consecutive and mid-conversation `system` and `developer` messages. `/v1/responses` also accepts `text.verbosity` (`low`, `medium`, `high`), `defer_loading` on functions, and `tool_choice` `allowed_tools` (`auto` or `required`).

### Tool guards and retries

- **`--tool-call-retry` (default off):** Triggers when a reply starts with a malformed call and ends cleanly (or hits the tool loop guard). With `>= 64` `max_tokens` left after reasoning, the server runs one fresh grammar-constrained retry job after kept reasoning. Requires no `return_token_ids`, no `logprobs`, and `tool_choice != "none"`. Supported on Qwen4, Flash-Next, DeepSeek-V4.1, Mistral 5 Nano, Hy4.1-flash, and legacy Hy4; GLM-5.3-Flash, Inkling-2-Mini, and Muse-Glimmer keep the fallback. Reports `tool_call_retried: true` and `tool_call_discarded_tokens` and logs `crucible_tool_call_retry`.
- **`--end-of-turn-guard on|off` (default `on`):** Keeps premature end-of-turn tokens inside reasoning (up to `16`) or open calls (up to `4`) as text. It also extracts complete calls at the end of unclosed reasoning (`tool_call_from_reasoning`), and stops on consecutive end tokens.
- **`--tool-loop-guard on|off` (default `on`):** Disabled under `CRUCIBLE_EXACT=1` or `ignore_eos`. Aborts held calls repeating a `1..256`-token cycle at least `16` times over `>= 2,048` tokens (`8,192` with `< 8` distinct tokens). It sets `tool_call_invalid: "tool_call_loop"` and logs `crucible_tool_loop_guard`.

## Engine wire protocol

The Rust server talks to C++/HIP engine plugins over stdin and stdout JSON lines (`batch-v1` and serial).
See [Engine JSON-line protocol](SERVER_PROTOCOL.md) for framing, `ready.line_bytes` limits, vision staging, phase fields, sampling law, and stderr telemetry.

### Held requests and append

Batch engines advertising `"append": true` can pause a slot at `pause_at`, keep its KV and recurrent state, and extend it via `append`.
See [Held requests and append](SERVER_PROTOCOL.md#held-requests-and-append) for the wire steps and routing immutability rules.

### Forks

Batch engines advertising `"fork": true` (Mistral 5 Nano, Qwen4, and Flash-Next) can fork a prompt-finished slot via `fork_children` and `fork_from` for `n > 1` choices.
See [Forks](SERVER_PROTOCOL.md#forks) for the wire sequence and fallback rules.

## Tests

Run CPU tests:

```bash
CRUCIBLE_TEST_CKPT="$CKPT" make test-cpu
```

Run the offline Rust server and sanitizer suite (no GPU required).
Both commands require Python 3 (`rust/crucible-ffi/build.rs` patches XGrammar, and `rust/test_sanitized.sh` parses Cargo JSON):

```bash
cargo test --manifest-path rust/Cargo.toml
bash rust/test_sanitized.sh
```

## Charter

- **Interface:** Local HTTP server (OpenAI Chat Completions, Completions, Responses, and Anthropic Messages), chat templates, tokenization, structured output, and tool-call validation (`rust/crucible-server`, `rust/crucible-chat`). Eight in-process engine plugins (`libcrucible_deepseekv41.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_hy4flash.so`, `libcrucible_inkling2.so`, `libcrucible_muse_glimmer.so`, `libcrucible_nemochonk.so`, and `libcrucible_qwen4.so`) load via `crucible_plugin_v1`.
- **Invariants:** Binds to `127.0.0.1` unless `--host` overrides it. A request's output depends only on the request, except with session replay ([Session replay](SESSION_REPLAY.md)). The serial backend stays behind `--serial`.
- **Allowed dependencies:** The unified Rust `crucible` binary and per-family engine plugins; zero Python at runtime. Model metadata comes from the engine's `ready` event, not hardcoded literals.
- **Switches:** Server CLI flags. Engine switches passed through to plugins come from `engine/switches.h`.
- **Lever ledger (closed):** None recorded.
