# Crucible local server

This server provides a small OpenAI-compatible API.
It supports text chat and text completions with greedy or exact sampled decoding.
It binds to `127.0.0.1` by default, on port 8790 unless `--port` selects another port.
`--host ADDRESS` selects another bind address (see [Bind address](#bind-address)).
It needs no key on loopback or private LAN addresses. A public address needs an API key (see [API key](#api-key)).
It has no TLS: use a reverse proxy for other machines (see [Remote access](REMOTE_ACCESS.md)).
It is not a persistent service.

## Agent clients

See [OpenAI and Pi connections](OPENAI_CLIENTS.md) for client settings and CPU compatibility checks.
Use Chat Completions with text input, streamed usage, and validated function calls, or the Responses API
(`POST /v1/responses`) or the Anthropic Messages API
(`POST /v1/messages`) on the same chat code.

## Run a local server

Build the unified Rust `crucible` binary and per-family engine plugins (zero Python required at runtime; see the [build guide](BUILD.md)).
Use a complete checkpoint from the [install guide](../README.md#install-and-serve).

```bash
crucible serve "$CKPT" --ctx 32768
```

Without `--ctx`, NemoChonk and Hy4.1-flash default to `1,048,576` tokens.
The older Hy4-flash defaults to `32,768` tokens. All other families default to `262,144` tokens.
Without YaRN, Flash-Next and the older Hy4-flash support `262,144` native RoPE positions.
All other families support `1,048,576` native positions.
Qwen4 and Flash-Next share prefixes in the paged KV pool. The separate host cache defaults to 0 MiB.
With `--serial`, fixed short slots or `CRUCIBLE_LOOP_ADAPTER`, the default is 2048 MiB instead.
Use `--conversation-cache-mib N` to set the budget explicitly.
When the layout does not fit the free memory, the memory fit starts a smaller cache, then a lower `--ctx`, and prints why.

These commands assume exclusive use of your own GPU.
On a shared GPU, start each command through `tools/gpu-run` with a timeout.
Stop the server with Ctrl-C after the test.
Do not run another full engine while this server uses the GPU.

GEMM prefill keeps a 1.29 GB copy of the HC weights for speed.
It makes prefill about 44 ms faster per 4K tokens. The results do not change.

Send a chat request from another terminal:

```bash
curl -sS -N http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],
       "temperature":0,"max_tokens":32,"stream":true,
       "stream_options":{"include_usage":true}}'
```

Set `stream` to `false` for one JSON response.

### Model discovery

Use `GET /v1/models` to find the model IDs that this server accepts.
By default, the first ID is the detected model name. If detection fails, the server uses `crucible`.
Examples include `qwen4-35b-a3b`, `qwen4-27b`, `qwen3.8-flash-next`, `glm-5.3-flash`, `inkling2-mini`, `deepseek-v4.1-flash` and `hy4-flash`.
Use `--model-id NAME` to set the base ID. Otherwise, the server also accepts `crucible` for compatibility,
and the short alias of the loaded family: `nemochonk`, `qwen4`, `flash-next`, `glm5`, `deepseek` or `inkling2`.
The alias takes the same mode suffixes as the base ID. The alias of another family gets HTTP `404`.

Add suffixes to the base ID in this order: `<id>[-prime][-loop][-ablit]`.
Chat Completions, text completions, Responses and Messages use the same IDs.
For example, a server with both adapters lists `<id>`, `<id>-ablit`, `<id>-loop` and `<id>-loop-ablit`.
The last ID selects both adapters in one request.

Each entry has a `capabilities` object. Its booleans describe the loaded engine. The list describes the selected ID.

| Field | Meaning |
| --- | --- |
| `phase_sampling` | The engine supports separate reasoning, output, and tool settings (`tool_sampling` includes multi-token DeepSeek-V4.1 DSML delimiters). |
| `think_moe_top_k` | The engine accepts an expert count (`1..=32`) for reasoning. This includes Mistral 5 Nano. Dense models use fixed routing. |
| `ablate` | The engine accepts ablation per request (`CRUCIBLE_ABLATE=<file> CRUCIBLE_ABLATE_MODE=request`). |
| `loop` | The engine accepts loop passes per request (`CRUCIBLE_LOOP_ADAPTER=...,mode=request`). |
| `prime` | The server has a prime recipe for this family and the engine supports it. `qwen4_moe` (`Qwen4-35B-A3B`) and `qwen4_exp` (`Qwen3.8-Flash-Next`) carry verified `-prime` recipes (`k=12`, `alpha_norm`; `qwen4_moe` also locks phase sampling). `nemochonk` (Mistral 5 Nano) sets `think_moe_top_k=14` and `think_moe_alpha_norm=false` with native `k=10` prefill (`171/200` vs `167/200` stock on the 200-task stratified evaluation). It keeps caller sampling settings unchanged. The `canon` capability field mirrors `prime` for compatibility. |
| `vision` | The server loaded image support. |
| `active_modifiers` | The ordered suffixes, for example `[]` or `["loop", "ablit"]`. |

The server lists each supported combination once. It still accepts `-canon` (as a compatibility alias for `-prime`), `-abliterated`, and `-looped`, including the old forms of `--model-name`.
The combined legacy suffix is `-abliterated-looped`. The default loop count is two.
For an explicit count, use `-loop-tN` before `-ablit` or `-looped-tN` in a legacy ID. One pass disables looping but keeps other modifiers.
The engine limits the pass count and the number of extra pass banks.
You can also set `crucible_ablate`, `crucible_loop` or `crucible_loop_passes` in the body.
A pass count in the body takes precedence over the ID. With only `"crucible_loop": true`, the server uses two passes, even for `-loop-t4`.
The server returns HTTP 400 for an unavailable mode, an invalid order such as `-ablit-loop`, or a conflicting `false` switch.

A prime recipe takes precedence over caller settings after API conversion.
It can set base sampling, replace output and tool settings, and select a verified reasoning route.
Tool overrides apply only to nonempty tool lists. The server keeps unrelated settings.
The `X-Crucible-Adapted` response header and the `crucible_adapted` log entry identify the rules by name.

Each entry reports the known context limit per slot in `max_model_len` and `context_length`.
Looped IDs use the lower of the slot limit and the loop limit.
The response also includes `crucible_version`. Use `GET /v1/crucible/version` for the version and the git commit.
Use `GET /v1/identity` for a full build, target, model, runtime-flag, and checkpoint-weight identity object
(`object: "crucible.identity"`, `schema_version: 1`).
At startup, the server computes a fast manifest digest (`weights.manifest_sha256`) from sorted metadata JSON files
and safetensors headers (or the first 1 MiB of non-safetensors shards) without reading weight tensors.
A full streaming SHA-256 (`weights.sha256`) is cached under `$XDG_CACHE_HOME/crucible/weights-digest-v1.json`
(fallback `~/.cache/crucible/weights-digest-v1.json`, mode `0600`) and validated against shard stat fingerprints.
On a cache miss, `weights.sha256` is `null` and `weights.sha256_status` is `"not_computed"` until a caller sends
`GET /v1/identity?digest=full` or starts the server with `CRUCIBLE_IDENTITY_FULL_DIGEST=1`.
The route enforces the same `Host` check and API key requirement as other `/v1/*` endpoints, writes an access log
line, and omits filesystem paths, secrets, and raw `allowed_hosts` entries.
Startup checks are off by default. Use `--update-check` or `CRUCIBLE_UPDATE_CHECK=1` to check GitHub Releases at startup.
Run `build/crucible update --check` or `./crucible update --check` to check GitHub manually (see [Updates](UPDATES.md)).

### Readiness and load

Use `GET /health` to check readiness without an API key. The Host rule still applies.
A ready server returns HTTP 200 with `status: "ok"`, `sampling_defaults` and these counts:

- `active`: requests that occupy engine slots.
- `queued`: requests that wait in the input queue or the scheduler.
- `sessions`: the number of slots after memory fitting.
- `context`: the context limit per slot in tokens after memory fitting.

The load counts are snapshots. They exclude HTTP connections that still send or prepare a prompt.
If the engine stops, the server returns HTTP 503. Memory fitting (`--fit`) can reduce the requested slot count and `--ctx`.

Use `GET /metrics` for Prometheus text exposition of the same load, plus completed engine-job counters
(prompt and completion tokens, prefill and decode seconds, draft and lookup proposed/accepted) and, when
the backend snapshot reports a paged KV pool (`supported` true), page and segment gauges. A snapshot with
`supported` false or absent emits `crucible_kv_pool_supported 0` and no page gauges. `crucible_kv_pool_pages`
is a gauge: it can shrink when a segment retires. The completed counters count engine jobs: a think-cap
continuation, an end-of-turn guard, or a bounded resume is a separate job, and a cancelled job that never
emits `done` is omitted. The Host rule applies. With an API key, the route needs the key. A successful
scrape writes no access line.

The start-time check keeps a reserve free: 9,216 MiB by default (8 GiB for the OS, 512 MiB for the engine plans and
512 MiB for the server). `--memory-reserve-gib N` (1 to 128 GiB, batched server only) sets both the admission reserve
and the conversation cache host reserve in one option. `--admission-reserve-mib N` (1,024 to 1,048,576, batched server
only) and `--host-reserve-mib N` (1,024 to 131,072) override each reserve individually, and the engine prints the
admission reserve at start as `admission reserve: N MiB (...)`. A low value leaves less memory for the OS. On a
unified-memory host the GPU uses the same memory, so use a low value only on a machine that runs little else.
A low admission reserve can admit a cache that the saves cannot fill: use `--memory-reserve-gib` or lower
`--host-reserve-mib` too.
Use `/v1/completions` with a `prompt` string for plain text.
A completion can return the log-probabilities of its one next token. Set `logprobs` to true or `top_logprobs` to an
integer from 0 to 20, with `max_tokens` 1, `temperature` 0 and `stream` false. The reply has `token_id`, `logprob` and
the top candidates in `choices[0].logprobs.content`. A request that breaks one of these limits gets HTTP 400.
The log-probabilities are the raw model values, also with a penalty. A penalty can choose a token that is not in the
raw top list. Then the token's `logprob` is `null`.
A completion prompt can also contain one list of token IDs.
Batches are not supported.

### List and cancel requests (`GET /v1/requests`, `POST /v1/requests/{id}/cancel`)

A proxy can send a long request again while the first one still runs. Use these two routes to find a request and to stop it.
Both routes apply the `Host` check and the API key rule of the other `/v1/*` routes (see [API key](#api-key)).
They return HTTP 405 for another method and HTTP 400 for a query string.

```bash
curl -sS http://127.0.0.1:8000/v1/requests
curl -sS -X POST http://127.0.0.1:8000/v1/requests/12/cancel
```

`GET /v1/requests` returns the generation requests that the server accepted and did not finish, in the order of their IDs:

```json
{"object": "list", "data": [{"id": 12, "state": "decoding", "endpoint": "/v1/chat/completions", "streamed": true,
  "choices": 1, "prompt_tokens": 8123, "prefill_done": 8123, "completion_tokens": 214, "age_ms": 9120,
  "client_request_id": "gateway-7"}]}
```

- `id`: the request ID. The log lines of the request have it in `request_id`, and `GET /v1/crucible/kv-pool` shows it as `req-12`.
  With `n` above 1, this is the ID of the first choice, and it stands for all choices. The other choices have their own IDs in
  their `crucible_turn` lines. A tool-call retry and an answer that needs a new slot after a closed thought also have their own.
- `state`: `queued`, `prefilling` or `decoding`. A queued request has no engine slot. A request that loses its slot during
  its answer is `queued` until it gets a slot again.
- `endpoint`: the route of the request. `streamed` tells if the client asked for a stream. `choices` is the value of `n`.
- `prompt_tokens`: the length of the prompt. It is 0 until the server has the tokens of the prompt.
- `prefill_done`: the prompt tokens that are ready. The serial worker (`--serial`) reports 0 until the first token.
- `completion_tokens`: the tokens of all choices so far, without the tokens of a tool-call retry that still runs.
- `age_ms`: the time since the server accepted the request.
- `client_request_id`: the gateway's ID, when the request has a valid one (see `X-Client-Request-Id` below).

The list holds counts and names only. It leaves out the text of prompts and replies, tool calls, headers, keys and file paths.
The server keeps the list apart from the scheduler, so a slow engine pass does not delay the reply.

`POST /v1/requests/{id}/cancel` stops a request in each state, with all its choices. It returns
`{"id": 12, "status": "cancelled"}`. The cancel does the same as a client that disconnects:

- A queued request leaves the queue. The engine never opens it.
- During the prefill, the batch worker stops the request before the next prefill chunk. During the decode, it stops the request
  after the current step. The serial worker (`--serial`) finishes the request internally before the next request starts.
- The server writes one `crucible_cancel` line with `"reason": "api"`. The line of a client that disconnects has no `reason`.

The server then ends the reply to the original caller and closes that connection. During a wait for the engine, this takes about
0.25 seconds. A step that prepares the prompt (text or images) or a write to a slow caller ends first.

- A caller without reply headers gets HTTP 499 with the error code `request_cancelled`.
- An open stream gets the same error as an event. `/v1/chat/completions` and `/v1/completions` then send `data: [DONE]`.
- The error format of `/v1/messages` has no code. Its message is `The request was cancelled.`

The first cancel removes the request from the list. A later cancel returns HTTP 404 with the code `request_not_found`, as for an
unknown or a finished request. An ID is a positive integer without a sign or leading zeros. Another form returns HTTP 400.
Use the `id` of the list, not the client request ID: a proxy can send the same client request ID with each retry.
IDs start at 1 at each server start, so read the list immediately before you cancel.

The cancel route returns HTTP 403 to a web page of another origin (the `Origin` header does not match `Host`). Without this rule,
each page that you open could stop requests on a server without a key.

Request IDs stay out of `/health` and `/metrics`. `/health` answers without a key, so it must not show who uses the server.
In Prometheus, each new label value makes a new time series, and a request ID is new for each request.

### Behind a proxy (llama-swap)

A reverse proxy such as llama-swap, nginx or LiteLLM sends the `Host` header of its client, for example `myserver:8080`.
Without a key, add that name with `--allowed-host myserver:8080`.
The server binds `127.0.0.1` by default, so the proxy must run on the same machine.
To reach it from another machine, use `--host` with an API key (see [Bind address](#bind-address) and [API key](#api-key)).

A llama-swap config (keys checked against llama-swap's `config-schema.json`):

```yaml
healthCheckTimeout: 600   # seconds to wait for a model to load; the default is 120
models:
  crucible:
    proxy: http://127.0.0.1:${PORT}
    cmd: >
      /path/to/crucible serve /path/to/checkpoint
      --port ${PORT}
```

- llama-swap polls `checkEndpoint` (default `/health`) for HTTP 200. `GET /health` answers `{"status":"ok",...}` once the
  engine is ready. The server binds its port only after that. `checkEndpoint: /v1/models` works too.
- llama-swap launches the unified `crucible serve` binary directly with no Python environment. Use absolute paths in `cmd`.
- The `Host` rule below applies to `/health` as it does to every other path.

Without a key, strict mode accepts only loopback names and the bind address. This stops DNS rebinding.
To add a proxy name, set a strict list. The server refuses other `Host` values with HTTP 403.

```bash
export CRUCIBLE_ALLOWED_HOSTS='127.0.0.1,localhost,[::1],myserver'
# or: crucible serve ... --allowed-host 127.0.0.1 --allowed-host localhost --allowed-host myserver
```

- Each entry is `HOST` or `HOST:PORT`. A `HOST` with no port matches any port. The match ignores case, leading zeros
  in a port, and one trailing dot in the host.
- `--allowed-host` (repeat it, or use commas) replaces `CRUCIBLE_ALLOWED_HOSTS` when you give both.
  A flag that names no host (`--allowed-host ""`) stops the start.
- In strict mode, a request with no `Host` header is refused (403), and a request with two `Host` headers is refused
  (400).
- Strict mode works through a proxy only if the proxy sends the client's `Host`. llama-swap does. nginx does not by
  default: it sends `Host $proxy_host`, so the server sees only the proxy's own address. Then the proxy must do the
  check, or you set `proxy_set_header Host $host;`.
- `CRUCIBLE_ALLOWED_HOSTS=127.0.0.1:<port>,localhost:<port>` gives the behavior of the versions before this change.
- The server prints `Host check: off (any Host)` or `Host check: only ...` at start.

### Bind address

- `--host ADDRESS` sets the bind address. The default is `127.0.0.1`, so nothing changes without the flag.
- `ADDRESS` is an IPv4 or IPv6 literal, for example `0.0.0.0`, `::`, or `::1`. A host name or a scope id (`%eth0`) stops the start (exit 2).
- The start line `Crucible is ready at ...` shows the real address. The `Models:` line after it lists the IDs of `/v1/models`.
- Private addresses need no key: loopback (`127.0.0.0/8`, `::1`), RFC1918, link-local (`169.254/16`, `fe80::/10`) and ULA (`fc00::/7`).
- Public addresses need `--api-key-file`. Wildcards (`0.0.0.0`, `::`), mapped IPv6 and reserved addresses also need it.
  Without the flag, these binds exit with code 2 before the model loads.
  The one exception is the Docker image: there `0.0.0.0` and `::` start with no key (see [Docker](DOCKER.md)).
- An address that is not loopback prints one `WARNING` line at start. With a key, the key is then the only protection.
  In the Docker image with no key, the line says that a published port on all addresses is an open server.
- Without a key, strict Host mode stays on. It accepts loopback names and the bind address by default.
  Add other names with `--allowed-host`. Use a firewall that limits the port to trusted clients.
- `::` accepts IPv4 clients too: the server sets `IPV6_V6ONLY` to 0 on every host.
- With no key, a private bind outside loopback prints one warning. Any device that can reach it can fill its sessions.

### API key

Setup asks about other machines and the listen address. Its private LAN key question defaults to no.
Use `./crucible api-key` to make the key file. It downloads nothing and does not start or stop a server.
Then use `./crucible setup --api-key` to turn the key on for `./crucible start` and the service, or give the file to `serve` with `--api-key-file`.
Use `./crucible setup --no-api-key` to turn it off on a private address. This keeps the file on disk.
Add `--yes` for scripts. The installer forwards these flags after `--setup`, `--model` or `--pack`.

- `--api-key-file PATH` names a file that holds the key. `PATH` must be absolute. `./crucible api-key` makes the file
  `~/.config/crucible/api-key` (`$XDG_CONFIG_HOME/crucible/api-key` when that variable is set), and `--path PATH` names another file.
  It prints the path and never the key. An existing valid file stays as it is. The key is never in an argument, a variable, `config.json` or a log.
- The file must be a regular file (not a link) of the user that runs the server, with mode 0600 or stricter, at most
  1024 bytes, and one key of 32 to 256 characters from `A-Z a-z 0-9 . _ ~ + / = -`. Otherwise the server exits with code 78
  and names the file and the rule, never the content. The server reads the file once at start and keeps only a sha256 digest.
  To change the key, run `./crucible api-key --force` and restart the server.
- With a key, every route needs it except `GET /health`: send `Authorization: Bearer KEY` or `x-api-key: KEY`.
  If a request has both headers, both must be right. A repeated header gives 400. A missing or wrong key gives 401
  with the same text, the header `WWW-Authenticate: Bearer` and an error body that OpenAI and Anthropic clients both read
  (error type `authentication_error`).
- The check runs after the Host check and before the server reads the body. The key is never logged. The 401 is one
  `crucible_error` line with the reason `auth`.
- The key also works on loopback (`--api-key-file` with the default host). Use it behind a reverse proxy.

### Tokenize and apply the template (`POST /tokenize`, `POST /v1/tokenize`, `POST /apply-template`)

These utility paths use the OpenAI-compatible request shapes. They use the CPU only: no engine command, no queue entry, no
slot, and no cache change. A success writes no log line; a refusal writes one `crucible_error` line, as on chat.

- `/tokenize` and `/v1/tokenize` with `{"content": "text"}` return `{"tokens": [...]}`: the IDs of a
  `/v1/completions` prompt with the same text (special-token text is parsed, as in a raw prompt). A list of token
  IDs comes back unchanged, and an empty text gives an empty list. `add_special` and `parse_special` are accepted
  and change nothing (the model has no BOS token). `with_pieces: true` gets HTTP 400, and so does a body with both
  `content` and `messages`.
- `/tokenize` with `{"messages": [...]}` and any chat field (`tools`, `tool_choice`, thinking fields, `model`)
  returns the IDs that `/v1/chat/completions` prefills for that request, with the server flags. This includes the
  thinking skip (`--min-thinking-tokens`), which uses the request's `max_tokens`.
- `/apply-template` with `{"messages": [...]}` and any chat field returns `{"prompt": "..."}`: the chat prompt text
  that the template renders for that request, with the thinking skip as above. An image part shows as one placeholder; the prefill expands it.

### Token count (`POST /v1/messages/count_tokens`)

Gateways that use the Anthropic Messages format ask for the input token count before each request. The server
answers `200 {"input_tokens": N}`. N is the number of prompt IDs that `/v1/chat/completions` prefills for the same
conversation with the same server flags (template, tools, `--default-thinking`, `--vision`). The count calls the same
prompt function as the chat path (`Service::prompt_ids` in `rust/crucible-server/src/service.rs`). It uses the CPU only: no engine command,
no queue entry, no slot, and no cache change. A query string such as `?beta=true` is accepted.
The count uses the thinking-on prompt. An Anthropic count body has no `max_tokens`, so the thinking skip (`--min-thinking-tokens`) does not apply.

The request body is an Anthropic Messages body. `rust/crucible-server/src/anthropic.rs` maps it to a chat request:

| Anthropic field | Chat request |
|---|---|
| `system` (text or text blocks), or a `system` message | the first `system` message (blocks become text parts) |
| user `text` and `image` blocks, or string content | one `user` message; images work by default when vision is active |
| user `tool_result` blocks | one `tool` message each, before the user's text, with `tool_call_id` = `tool_use_id`; text blocks are joined; `is_error: true` adds the text `Error: ` at the start |
| assistant `text` blocks | `content` (joined) |
| assistant `thinking` blocks | `reasoning_content` (joined); `redacted_thinking` is ignored |
| assistant `tool_use` blocks | `tool_calls` (`id`, `name`, `arguments` = JSON of `input`) |
| `tools` (`name`, `description`, `input_schema`, `strict`) | function tools with `parameters` = `input_schema` and the same `strict` (the template does not render it); server tools are refused |
| `tool_choice` `auto`, `none`, `any`, `{"type":"tool","name":...}` | `auto`, `none`, `required`, the named function |
| `disable_parallel_tool_use: true` | `parallel_tool_calls: false` |
| `thinking` `{"type":"disabled"}`; `enabled` or `adaptive` | thinking off; thinking on (`budget_tokens` does not change the prompt) |
| `output_config.effort` `low`, `medium`, `high`, `max` | `reasoning_effort` with the same name: template levels `low`, `medium`, `xhigh`, `xhigh` |
| `output_config.format` `{"type":"json_schema","schema":...}` | `response_format` `json_schema` with that `schema` (no prompt text) |
| `enable_thinking`, `reasoning_effort`, `chat_template_kwargs` | the Chat template settings, including those in `extra_body` |
| no thinking switch and no effort | the server default (`--default-thinking`) |
| `max_tokens`, `stream`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, penalties, `stop_sequences`, `metadata`, `service_tier`, `cache_control` | validated (generation fields) or ignored (hints) without changing the prompt; unknown fields such as `container` and `context_management` get HTTP 400 |
| `cache_control: {"type":"ephemeral"}` on `system`, `tools`, and `messages` blocks | maps each breakpoint to a 64-token grid offset on `/v1/messages` (up to 16 entries; ignored by token count and for other values) |
| `citations` on blocks and tools | ignored |

Errors are the same as on the chat path, with the server's error object: an unknown model gets HTTP 404, a bad
shape or an unknown field HTTP 400, and a body above `--max-body-mib` HTTP 413. A refusal writes one
`crucible_error` line with a reason code only. A successful count writes no log line.

The server protects itself against a bad client:

- It accepts at most 256 connections at one time. Above that, a new connection gets HTTP 503.
- A client must send the request head and body in 60 s. Then the server closes the connection.
- A request that does not fit the engine line limit gets HTTP 413. The engine reports the limit in its `ready` event
  (`line_bytes`: 8 bytes for each context token + 1 MiB, at least 2 MiB). An engine without the field has 2 MiB.
- With `--serial`, a stream that does not read its output for 30 s stops with an error.
- `--max-requests-per-client N` limits the open requests of one client address (HTTP 429). It is off by default,
  because all clients on the loopback address share one address.
- The log line `crucible_engine_error` holds only known engine messages. Another engine text appears as `other`, with
  its length and a sha256 prefix. `--log-engine-errors` also logs that text. Use it only with your own data, because
  the text could quote request content.
- The server passes only the allowed `CRUCIBLE_*` switches to the engine (`ENGINE_KEEP_SWITCHES` in
  `rust/crucible-server/src/sched/backend.rs`): kernel and layout switches, and switches that print numbers only (timings, draft counts,
  kill-check counts). It removes every other `CRUCIBLE_*` name, for example the capture, dump and interleave check
  switches, and names the removed switches once on stderr.
  The `kServe` column of the switch registry `engine/switches.h` is the source of this set. A CPU test checks it.
  Serve never writes content-derived data to disk.
- `CRUCIBLE_PREFILL_ADAPT` (NemoChonk batch mode, off by default) shrinks an interleaved prompt chunk from 100,000
  prefix tokens on, so a decoder waits less, and the prompt runs more slowly. The value is the smallest chunk in rows:
  `512` or `768` (any multiple of 128 within 512..2048). It also tightens `--prefill-interleave` towards 2. Only the
  server reads it, and it sends the chunk size to the engine in the prefill command.
- Special-token strings in client content are text (RA-8). This applies to message content, tool results, tool call
  arguments, tool definitions and the text parts of multi-part content. For example, a tool result that contains
  `<|im_end|>` or `<tool_call>` encodes to the characters that it shows. Only the chat template writes control
  tokens. A prompt with no such string gets the same IDs as before, so the cache, session replay and slot resume do
  not change. The `/v1/completions` prompt is raw model input: its special-token strings stay control tokens.
  An added token that the model wrote itself (for example in a tool-call fallback) keeps its ID when the client
  sends the returned assistant text back unchanged, so session replay still hits. The server remembers only a hash
  and token offsets of such texts. A text that the model generated in two different ways stays text. Because of
  this memory, one fixed request body can give other prompt IDs after a restart, as with session replay (main's
  decision). The token count and the tokenize paths follow the same memory.
  `--content-special-tokens parse` sets the old rule. The startup line names the mode
  (`Crucible is ready at ... (content special tokens: text)`). `rust/crucible-chat/src/content.rs` has the method.

## Supported request options

- `temperature`: a finite number from `0` through `2`. The server flag `--temperature` changes the default.
- `top_k`: an integer from `0` through `248320`; `0` disables this filter. The flag `--top-k` changes the default.
- `top_p`: a finite number from `0` through `1`. The flag `--top-p` changes the default.
- `min_p`: a finite number from `0` through `1`. The flag `--min-p` changes the default.
  A field in the request always wins over the server default. See [Server defaults](#server-defaults).
- `seed`: an unsigned 64-bit integer. An omitted or null seed uses fresh system entropy.
  Every response and stream chunk reports the selected value as `seed`.
- `presence_penalty`, `frequency_penalty`: finite numbers from `-2` through `2` (the OpenAI range).
  For each token that the reply already holds `c` times (`c > 0`), the engine subtracts `frequency_penalty * c`
  and then `presence_penalty` from its logit. Prompt tokens do not count.
- `repetition_penalty` (alias `repeat_penalty`): a finite number from `0.01` through `2`. For each token in the prompt or in
  the reply, the engine divides a positive logit by the value and multiplies any other logit by it.
  The prompt is the whole rendered prompt, with the template's special tokens. There is no window.
  The engine applies `repetition_penalty` first, then the other two.
  The penalties apply to greedy and sampled requests, before `temperature`, `top_k`, `top_p` and `min_p`.
  Null is the default value. A value outside the range gets HTTP 400 that names the field.
  A request with the default values gives the same tokens as a request without the fields.
  On Flash-Next, with speculation on, a penalized request gives the same tokens as with `spec` 0. For Qwen4, see
  [docs/QWEN4.md](QWEN4.md#batch-exactness). Logprobs stay the raw model values.
- `max_tokens` or `max_completion_tokens`: a positive integer. When the request has neither field, the default is `max`:
  all the context room after the prompt. The flag `--default-max-tokens N|max` changes the default (see [Server defaults](#server-defaults)).
  Use `--thinking-answer-room auto|N` to reserve tokens for an answer. The default is `auto` (`0` under `CRUCIBLE_EXACT=1`).
- `stop`: one string or at most four strings, each with 1 to 4096 UTF-8 bytes.
  Null, an empty list, or an omitted field disables text stops.
- `stream`: `true` or `false`.
- `stream_options.include_usage`: include the final SSE usage event.
- `spec`: draft depth (`0` disables speculative drafting for the request). Bounds and defaults depend on the model family:
  - Qwen4, Flash-Next, GLM-5.3, DeepSeek-V4.1, and Inkling-2 accept `0` through `7` (default `7`).
  - NemoChonk accepts `0` through `5` (default `5` single-stream greedy, `3` sampled or multi-stream).
    With `--dflash`, NemoChonk accepts `0` through `15` (default `15`). With `--mtp-window 0`, only `0` is valid.
  - Muse-Glimmer accepts `0` only without `--dflash`, and `0` through `15` (default `15`) with `--dflash`.
  - Hy4 accepts `0` only (default `0`). Positive values return HTTP 400.
- `draft_q`: the draft confidence limit from `0` through `1`, default `0.3`; `0` disables it.
- `draft_head`: `64k` by default; use `full` for the full vocabulary. In batched serve, the server flag
  `--draft-blocks FILE` (an absolute path) replaces the built-in 64K blocks for every request: a regular file of
  1 to 65536 bytes with sorted unique 128-token block IDs in `[0, 1940)`, comma-separated. The head changes only
  the drafts, not the output IDs. Memory: the head is a device copy of its blocks, one 128-row block per
  ID: 0.205 MB per block with the 5-bit head of the 3.05 pack, 0.246 MB with the 6-bit head of the 4.05 pack. The
  built-in 512 blocks take 105.0 MB or 126.0 MB; every block above 512 takes the same amount from the serve
  headroom (the full 1940 blocks: 397.8 MB or 477.3 MB, so 292.8 MB or 351.3 MB more). The engine prints
  `serve draft head: N blocks from --draft-blocks, X MB (the built-in head: 512 blocks, Y MB)` at startup.
- `mtp_prefix`: Set the warm-up limit for a request from `0` through `262144`. The server uses
  `--mtp-window N` when a request omits this field.
  On Qwen4 (default `0`) and Flash-Next (default `4096`), `--mtp-window 0` sets an unbounded full-prompt MTP window.
  To disable MTP during serving on Qwen4 or Flash-Next, send `"spec": 0` in the request JSON.
  On GLM-5.3-Flash (default `4096`) and DeepSeek-V4.1, `--mtp-window 0` disables MTP at startup (or send `"spec": 0` for one request).
  For Qwen4 and Flash-Next, batched serve reserves the full slot context for a zero window. A positive window
  reserves the smallest of the slot context, `262144`, and `N + 33024` positions. A request override changes
  the drafts, not the allocation. For example, with `--mtp-window 4096`, MTP restarts after at most
  `37120` positions. Use `--mtp-window 0` for full-history continuation across long requests.
- Draft vocabulary data is a server setting, off by default. `--draft-capture DIR` (an absolute path; the
  server makes it 0700) writes `DIR/draft-counts-YYYY-MM-DD.json` (0600) every 10 minutes and at stop: for each UTC
  day and turn class (`chat`, `chat+think`, `tool`, `tool+think`), how often each 128-token block occurs in the
  generated output. The file holds numbers only: no text, no prompt, no request ID, no time finer than the day.
  `--draft-capture-mode tokens` writes a token ID spool for the machine-only training pipeline instead. Only that
  exact value turns it on, and it needs the user's explicit approval. `--draft-capture-max-gib N` (tokens mode
  only) limits the spool. DIR must be the server user's own directory, closed to group and other, and not a
  symlink; one server at a time writes it (`DIR/.lock`); file times are set to 00:00 UTC of the day. A capture
  fault never fails a request. `--draft-stats` (batch mode, counts mode only, default off) also writes
  `DIR/draft-stats-YYYY-MM-DD.json`: per turn class, counts of draft tokens by position and by token ID, and of
  rejected target token IDs. Counts only. Run the server and the engine from the same commit: an older engine
  rejects the `draft_detail` request field.
  Export floor: the per-day files never leave the serving machine. Any export sums 7 or more days and drops each class with
  fewer than 20 sequences.
- `draft_adapt`: optional `0` or `1`; the default adapts the built-in 64K head.
  Value `1` requires the `64k` head.
- Prompt lookup is a server setting, not a request option. The server flag `--lookup N` sets the depth
  (`0` to `7`, default `7`; minimum match 8 tokens). A speculative request then also proposes earlier prompt or
  output tokens that follow the same 8 or more tokens. Use `--lookup 0` to turn it off. The output does not change.
- `enable_thinking`: `true` or `false`. The default comes from `--default-thinking` (`on` for Qwen4, NemoChonk, DeepSeek, GLM, Inkling and Muse Glimmer; `off` for Flash-Next and HY4).
  On Mistral 5 Nano (NemoChonk), `enable_thinking: false` or `--default-thinking off` appends an empty `[THINK][/THINK]` pair to the generation prompt.
  The model then answers directly with zero thinking tokens.
  Turn-2 history omits that empty pair, and `cache_prefix_tokens` strips it so multi-turn prefix caching matches the Turn-1 prompt.
  Use `reasoning_effort: "low"` without `enable_thinking: false` to keep thinking enabled at low effort.
- `ignore_eos`: optional `true` or `false` (default `false`).
  Accepted at top level or in `extra_body` on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`.
  When `ignore_eos` is `true`, the server sends an empty `stop_ids` list to the engine.
  Generation continues past EOS and family end-of-turn tokens until `max_tokens` (`finish_reason: "length"`), the context limit, or client disconnect.
  An explicit client `stop` string still ends generation with `finish_reason: "stop"`.
  Non-boolean values return HTTP 400. Combining `ignore_eos: true` with structured output (`response_format` or enforced tool grammars) returns HTTP 400.
- `chat_template_kwargs`: `enable_thinking`, `preserve_thinking`, `reasoning_effort`, and the thinking budget fields.
- `reasoning_effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`.
  The server maps `minimal` to `low`, and `high` and `max` to `xhigh`.
  Without an explicit `enable_thinking`, a level turns thinking on and `none` turns it off.
- `n`: the number of choices, `1` through the smaller of `--streams` and `16`. See [Several choices](#several-choices-n).
- `return_token_ids`: an optional diagnostic extension.

The diagnostic extension adds `token_ids` to a non-streamed choice.
It adds `token_id` to each streamed token choice.
It includes terminal stop IDs.
It also includes the IDs of a client `stop` string that ended the reply, as other engines do. The text stops before that string.

Each choice has `stop_reason`, as in other engines. A stream gives it on the chunk with `finish_reason`:

- The client `stop` string that ended the reply. To get the text from `token_ids`, decode them and cut at the string.
- `null` when an end-of-turn token (the last ID) or `max_tokens` ended the reply.

Inkling uses separate messages for reasoning, text, and tool calls. Its template uses the thinking switch and effort level.
Use `max_tokens` to limit the complete reply. Inkling does not use the Qwen forced close or answer reserve.
The server checks the complete group of Inkling tool calls before it sends them to a client.

For models with a thinking end tag, the server separates the output at that tag:

- The text before the tag goes to `message.reasoning_content` (streamed as `delta.reasoning_content`).
- Only the end-tag token (Qwen 248069, Hy4 120030) ends the reasoning, as in the engine grammar and the forced close.
  A `</think>` that the model quotes as plain pieces stays in `reasoning_content`. When the
  checkpoint has no `</think>` token, the server falls back to the text match.
- The text after the tag goes to `content`. Tool calls come only from this part.
- `usage.completion_tokens_details.reasoning_tokens` counts the tokens before and including the tag.
- If `max_tokens` stops the reasoning before the tag, all text is reasoning and `finish_reason` is `length`.
- The model sometimes writes complete tool calls inside the reasoning and then ends its turn there (no `</think>`).
  The reply then makes those calls: finish `tool_calls`, and the call text stays in `reasoning_content`. This is
  Halogen's rule (the end-of-turn guard).
  `usage.completion_tokens_details.tool_call_from_reasoning` gives the number of calls. The server reads the reasoning
  with the answer's tool parser and the request's tool policy (`tool_choice`, `parallel_tool_calls`, `strict`). The
  rule acts only when the turn ends in the reasoning, or right after `</think>` with an answer of whitespace only. A
  call that the model quotes before `</think>` stays reasoning text when the answer has other text. The rule is part
  of the end-of-turn guard: `--end-of-turn-guard off` turns it off.
  Differences from Halogen (`serve_api.py` `call_in_block`), kept by decision: the reply makes all the calls of the
  reasoning, not only the last one. From the first call on, the reasoning must be calls only: call, prose, call, end
  of turn makes no call, and the guard keeps the token as before. The `<invoke>` form counts. A forced `tool_choice`
  gets the policy check, and `tool_call_from_reasoning` is a count, not `true`. In a request with a call grammar, only
  complete calls of advertised functions in the checkpoint form or the `<invoke>` form count.

By default, the server reserves tokens for the final answer so thinking models exit thinking cleanly:

- Set `--thinking-answer-room auto|N` to control the reserve. The default is `auto` (`0` under `CRUCIBLE_EXACT=1`).
- `auto` keeps the larger of 15% of `max_tokens` and a floor of `min(1024, max_tokens / 4)`, after clamping.
  Thinking gets 75% or more of `max_tokens` from 8 tokens. [Thinking guards](THINKING_GUARDS.md) has the formulas, a table and the measured rates.
- Use `--thinking-answer-room 0` to let thinking use the full token limit.
- A thinking budget can close the block earlier: `max_thinking_tokens`, or the aliases `thinking_budget_tokens`,
  `thinking_budget`, and `thinking_token_budget` (two different values give HTTP 400).
  `--max-thinking-tokens N` sets a server default. The request value wins.
  With `auto`, only the floor applies next to a budget. The server obeys a budget exactly up to `max_tokens` minus the floor.
- The block closes after `max(1, max_tokens - room)` generated tokens, or after the budget if it is smaller.
  The server then writes the budget sentence and `</think>`.
  Flash-Next adds two trailing newlines after `</think>`. Qwen4 and DeepSeek V4.1 add no trailing newlines.
  GLM-5.3 writes only `</think>`, with no budget sentence. These tokens count against `max_tokens`.
- Mistral 5 Nano (NemoChonk) uses the same reserve and budget when thinking is on. The server writes the budget sentence
  as ordinary text and then the `[/THINK]` control token. `reasoning_effort` still selects the effort word; a budget
  closes the block earlier without a change of effort.
  On each family, the close text uses at most half of the tokens that remain. In a smaller room, the server writes only the end tag.
  A reserve of 1 counts as 2: the end token and one answer token. A call that the model opened in its thought stays open, because it can be the real call.
  When `--min-thinking-tokens` skips thinking on Mistral 5 Nano, the server renders the empty `[THINK][/THINK]` close pair and gives all tokens to the answer. Use `reasoning_effort` to select the amount of thinking when thinking is on.
- The engine holds the slot at the token where the block closes. The server then adds the close tokens to the same slot, so the
  answer starts after a prefill of those tokens only. As of the `append` operation, Mistral 5 Nano, Flash-Next and Qwen4 do this.
  If the thought ends before that token or on it, the request continues with no prefill.
  In these cases the server ends the first job and starts a second one, which reads the thought again or takes it from the cache:
  the engine does not report `append` (Flash-Next and Qwen4 with `CRUCIBLE_EXACT=1`), the engine refuses the append, or the close changes earlier tokens of the thought.
  Flash-Next, Qwen4 and DeepSeek V4.1 tokenize the closed thought again, so the last case can occur there.
  [Held requests](#held-requests-and-append) gives the engine operations.
- With a fixed `--thinking-answer-room N` and a `max_tokens` of `N + 1` or less, the block closes after 1 token.
- `--min-thinking-tokens N` (default 256, range 0 to 262144) skips thinking when the room leaves too little.
  The rule applies to a chat request with thinking on and no explicit thinking budget (from the request or `--max-thinking-tokens`).
  It applies when `max_tokens - room` is below N. The server then serves the request with thinking off.
  The prompt is the `enable_thinking: false` render, and the answer gets all of `max_tokens`.
  On Flash-Next and Qwen4, a skipped request also takes the non-thinking model-card sampling defaults for any field not
  set by the request or a serve flag.
  An explicit thinking budget never skips. `--thinking-answer-room 0` never skips. `--min-thinking-tokens 0` turns the rule off.
  With `auto`, a request that itself asks for thinking never skips: a true `enable_thinking`, an effort, or an active `thinking` object.
  The limit of 256 is the point where the forced close sentence (about 25 tokens) is a large part of the thinking.
  Below it, real thinking has no room.
- With `--thinking-answer-room auto`, a `max_tokens` of 340 or less skips thinking that only the server default turned on.
  This includes a request with no `max_tokens` under `--default-max-tokens 128`.
  To keep thinking, ask for it in the request, or send a `max_tokens` of 341 or more.
- With `--default-max-tokens max` or `--clamp-max-tokens`, the rule uses the final `max_tokens`. A skip counts the prompt again with thinking off.
- The server skips only when the request fits the context both with thinking on and with thinking off.
  Otherwise the request keeps thinking, and a prompt that does not fit gets the same HTTP 400 as before.
- A skipped request has `usage.completion_tokens_details.reasoning_skipped_by` set to `min_thinking_tokens`.
  It has no `reasoning_content`, as with thinking off.
- When the whole close text fits, `usage.completion_tokens_details` has `reasoning_closed_at` (the token count) and
  `reasoning_closed_by` (`answer_room`, `max_thinking_tokens`, or `loop_guard`).
- The close position depends only on the request, so it lands on the same token with any decode mode, layout, or load.

On Mistral 5 Nano (NemoChonk), Qwen 4, and Flash-Next (`CRUCIBLE_EXACT=0`), the engine holds the slot at close.
It then adds the close tokens in place with `append` (see [Held requests and append](#held-requests-and-append)).
Some cases still stop the first job and start a second job with the prompt, reasoning, and close text.
This fallback runs when a backend lacks `append` (including Qwen 4 and Flash-Next under `CRUCIBLE_EXACT=1`), refuses `append`, or retokenizes earlier tokens.
That fallback job restores the prompt snapshot and prefills the reasoning again (about 1 s for each 1,300 tokens). Only turns that fall back to a second job pay this cost.
The continuation depends only on the request. It is not bit-identical to one job that decodes the forced tokens,
because the fallback job computes the reasoning with prefill arithmetic.
That turn writes one `crucible_turn` line with the counts that the client sees and the first job's times,
so a gateway joins it to its own row for the request. `think_closed_at`, `think_closed_by`, and `cont_*` fields describe the
continuation phase. `crucible_metrics` in the reply describes the continuation phase.
`forced_tokens` is the number of tokens that the server wrote for all closes, and `generated_tokens` is the rest.
With more than one close or more than two jobs, the line has no token classes.
Every `crucible_turn` line also carries numbers about the engine, the decode passes, the stall and the token
classes.

A request may send a gateway's id for it in the header `X-Client-Request-Id`. The flag `--client-request-id-header NAME`
(or the variable `CRUCIBLE_CLIENT_REQUEST_ID_HEADER`; the flag wins) sets another header name: 1 to 64 letters, digits
or hyphens, matched without regard to case. An invalid name stops the start. When the value matches
`^[A-Za-z0-9_.:-]{1,64}$`, the server writes it as the field `client_request_id` in every `crucible_prefill`,
`crucible_decode`, `crucible_turn`, `crucible_error` and `crucible_cancel` line of that request, on both workers and
on both jobs of a closed think turn. So a gateway can pair a request with its lines when requests overlap. A missing or
invalid header adds no field and changes nothing else. `GET /v1/requests` shows the value while the request is in work.
The value is never part of a generation reply.

Two stderr lines show a turn while it runs. They hold counts only, never token IDs or text.

- `crucible_prefill`: one line after each prompt chunk of the batch worker. Fields: `request_id`, `done` (prompt
  rows prefilled), `total` (prompt rows), `elapsed_s` (from the job's first device command). The continuation job
  of a closed think turn also writes `turn_request_id` (the first job's `request_id`), so a reader can pair it with
  the turn.
- `crucible_decode`: live decode progress. The batch worker writes at most one line a second for each turn,
  and one more line when the turn ends. No line comes after the final line.
  A speculative turn whose engine attaches step counters to token events writes draft counters.
  Fields: `request_id`, `completion_tokens`, `spec_rounds`, `draft_proposed`, `draft_accepted`, `elapsed_s`
  (from the first token). All counts are cumulative for the turn. The last line has the values of the turn's
  `crucible_turn` line (`elapsed_s` is its `decode_s`).
  Every other decoding turn writes progress. Fields: `request_id`, `completion_tokens`, `elapsed_s`, `tok_s`,
  `active_decoders`. This includes plain decode (`spec` 0) and engines that omit live step counters, such as
  NemoChonk. NemoChonk writes those progress lines mid-turn. When `spec > 0`, the final `done` line carries
  draft counters.
  The two jobs of a closed think turn write their lines with the first job's `request_id`, which is also the
  `request_id` of the `crucible_turn` line. Their counts are cumulative over both jobs, and `completion_tokens` is
  the count that the client sees.
The reply has no `prompt_tokens_details`: the first job stops before it reports its cache count, and the second
job's count describes only the snapshot that the first job wrote.

The template replays assistant `reasoning_content` inside `<think>` for every turn, unless
`chat_template_kwargs.preserve_thinking` is `false`. Then it keeps only the reasoning after the last user turn.

The server renders the checkpoint's real chat template.
It accepts system, user, assistant, and tool messages.
It also accepts text content blocks, assistant `reasoning_content` (or `reasoning`, its alias), and assistant `tool_calls`.
When vision is active, it also accepts image content parts. See [Image input](#image-input).
It rejects video, unsupported sampling controls, and unknown fields. By default (`--lenient-fields on`), it ignores an
allow-list of fields that cannot change the tokens and refuses all other unknown fields (see `docs/OPENAI_CLIENTS.md`,
"Lenient request fields"). `--lenient-fields off` (or `CRUCIBLE_LENIENT_FIELDS=0`) refuses every unknown field.

Generation stops at `<|im_end|>` (`248046`) or `<|endoftext|>` (`248044`).
The response omits these markers from text.
Usage counts include the generated stop token.
The prompt must fit the configured context.
Otherwise the server returns HTTP 400 with a message that contains "exceeds the context window".
When the prompt fits but the prompt and `max_tokens` do not, the server lowers `max_tokens` to the remaining context
(`--clamp-max-tokens`, the default). With `--no-clamp-max-tokens`, it returns that HTTP 400.

A YaRN server (`--ctx` above 262144, or `CRUCIBLE_ROPE_MODE=auto:2|auto:4`) has a reply reserve R
(`--yarn-reply-reserve N`, default 32768):

- A request is plain when its prompt plus `min(max_tokens, R) - 1` is 262144 tokens or fewer. Else it runs YaRN.
- The server lowers the `max_tokens` of a plain request to the plain limit (prompt + `max_tokens` - 1 = 262144).
- A reply that reaches that limit ends with `finish_reason` `length`. The next request of the conversation runs YaRN.
- A `crucible_rope` stderr line counts each clamp, each cut (a clamped reply that reached its limit) and each crossing.
The default body limit is 256 MiB when vision is active (`--max-body-mib` accepts 1 to 1024 MiB).
For text-only servers, the default body limit is at least 16 MiB and scales at 16 bytes per `--ctx` token up to 64 MiB (`--max-body-mib` accepts 1 to 64 MiB; HTTP 413 above it).

`--streams N` accepts `1` to `16` and runs up to `N` requests at once.
When you omit `--streams`, direct server starts use the batch worker with one stream (`--streams 1`) on most families, processing one request at a time while other requests wait in a queue.
On NemoChonk (Mistral 5 Nano) and under zero-config `crucible serve`, omitting `--streams` auto-fits host memory (on NemoChonk: up to `8` on `128 GB`, `4` on `96 GB`, and `2` on `64 GB`).
`--serial` selects the serial worker. Do not use `--serial` with `--streams`. The serial worker has a FIFO queue with a limit of 64 waiting requests.
The batch worker refuses `draft_head` `full`, `draft_adapt` 1 and `draft_q` 0 with HTTP 400. Only `--serial` accepts them.
A full queue returns HTTP 503.

For most streams, the server sends HTTP 200 headers when it accepts the request, before prefill.
With `--extend-tool-tails`, the server first waits up to 120 seconds for a tool-tail extension.
If `response_format`, a strict tool or a forced tool call requires a grammar, the server sends headers with the first event.
The server sends no keepalive before that event.

A non-streaming HTTP 200 reply has the header `X-Crucible-Queue-Wait-Ms`.
It gives the time in the queue as a whole number of milliseconds.
With `n` above 1, it gives the longest wait of all choices.
Streamed replies and error replies do not have this header.
The server omits it when it has no valid time.

After the stream headers, the server sends the SSE comment `: keepalive` every 10 seconds without a body write.
This includes prefill and the time that the parser waits for complete tool arguments.
SSE clients ignore comments, and the comments keep body timers (for example undici's 300 s timer) from firing.
An error after the headers ends the stream with an error chunk and `data: [DONE]`.
A connected client waits up to 3600 seconds for its first token, and up to 360 seconds between tokens.
While a silent engine reads the disk at 256 KiB/s or more, the 360 seconds start again, for at most 1800 seconds.
The server checks the client connection every 0.25 seconds while no token comes.
If the client closed it, the server cancels the request and logs a `crucible_cancel` line.
The batch worker then stops the request before its next prefill chunk.
The serial worker (`--serial`) finishes a disconnected request internally before the next request starts.
This keeps the engine protocol synchronized.
To cancel a request from another connection, see
[List and cancel requests](#list-and-cancel-requests-get-v1requests-post-v1requestsidcancel).
On the legacy path, `--conversation-cache-mib 0` disables host snapshots. The shared paged pool can still reuse prefixes.
With a positive value, the server keeps prompt snapshots in host memory. It enables session replay by default
([session replay](SESSION_REPLAY.md)). A restart clears the cache.

With the shared paged pool or a positive `--conversation-cache-mib`, the server also reuses the tokens of unchanged parts of chat prompts.
It compares complete text segments and the special-token mode after rendering the chat template.
It applies to Qwen4 and DeepSeek-V4.1, and in the default `text` content mode to each model with a content encoder, which
encodes the text between control tokens on its own: Flash-Next, GLM-5.3-Flash, Muse-Glimmer and Inkling-2-Mini.
Hy4 has none at all: each turn prefills the whole prompt, and the server encodes it again.
The tokenizer keeps up to 16,384 segments in memory, with a separate 64 MiB limit for text and IDs.
Only text chats with `cache_control: "auto"` use or populate this cache. A restart clears it.

With `--state-dir`, states also go to the disk and stay over a restart
([conversation cache](CONVERSATION_CACHE.md): what is written, when, and the SSD wear guard).

### Mid-prefill cache checkpoints

Paged-KV engines can save recurrent checkpoints during long prefills. This feature supports two controls:

- **Anthropic `cache_control: {"type": "ephemeral"}` breakpoints** on `POST /v1/messages` (`system`, `tools`, and `messages` blocks).
  The server maps each breakpoint to its exact prompt token offset and aligns it down to the 64-token page grid.
  It clamps offsets out of image token spans, removes duplicates, sorts the offsets, and keeps at most 16 entries.
  The server sends `"cache_breakpoints"` on `batch-v1` only when the list is nonempty, `cache_control` is not `"bypass"`, and the engine `ready` event reports `"cache_breakpoints": true`.
- **Periodic prefill checkpoints** via `--prefill-checkpoint-interval N` (default `0`, off).
  `N` must be `0` or a positive multiple of `64` up to `1048576`.
  A positive interval requires a unified paged-KV engine (`Mistral 5 Nano`, `Qwen4`, `Flash-Next`, `GLM-5.3-Flash`, or `DeepSeek-V4.1-Flash`) in batched mode without static split short streams.
  The server includes `prefill_checkpoint_interval` in `GET /v1/identity`.

Exact mode (`CRUCIBLE_EXACT=1`) preserves bit-identical prefill output:

- Requests to `POST /v1/messages` with `cache_control: {"type": "ephemeral"}` return HTTP 200.
- DeepSeek-V4.1-Flash splits prefill at explicit breakpoints and prefix hints. It saves complete decoder checkpoints at these positions.
  Exact mode requires a valid decoder window for reuse. Other paged-KV engines skip these splits and checkpoint saves.
- Starting the server or engine with `--prefill-checkpoint-interval` above `0` fails at startup under `CRUCIBLE_EXACT=1`.

Requests with `cache_control: "bypass"` skip mid-prefill splits and save zero checkpoints.
A checkpoint hit counts as a use, so shared prefixes survive mid-prefill checkpoint bursts.
On each paged-KV family, also Hy4.1-flash, a full host store drops the checkpoint that costs least to lose: few saved tokens, a long time without use, or a place far before the end of its conversation.
Thus an idle long conversation keeps its last checkpoint while another conversation works.
On all of them except Qwen4 and Flash-Next, checkpoints at page boundaries and inside a page share the whole host budget.
When `(ctx / interval) * checkpoint_bytes` exceeds the active host checkpoint budget, the engine writes a sizing warning to stderr at startup.
Use `--conversation-cache-mib` to size the host checkpoint budget for your prompt length and interval:

| Family | Checkpoint size | 64-token page size | Default budget (`cache_mib=0`) | 128K prompt RAM (`interval=4096 / 8192 / 16384 / 32768`) |
| --- | --- | --- | --- | --- |
| Mistral 5 Nano (NemoChonk) | `31,666,176 B` (`30.20 MiB`) | `411,904 B` (`402.25 KiB`) | `120.80 MiB` (4 ckpts) | `966.4 / 483.2 / 241.6 / 120.8 MiB` |
| Qwen4-35B-A3B (`span-16` / `span-8`) | `95,026,688 B` (`90.62 MiB`) / `83.07 MiB` | `1,351,680 B` (`1,320 KiB`) | `2,048 MiB` (22 / 24 ckpts) | `2,900.0 / 1,450.0 / 725.0 / 362.5 MiB` (`span-16`) |
| Flash-Next (`span-16` / `span-8`) | `166,036,480 B` (`158.34 MiB`) / `144.74 MiB` | `1,622,016 B` (`1,584 KiB`) | `2,048 MiB` (12 / 14 ckpts) | `5,067.0 / 2,533.5 / 1,266.8 / 633.4 MiB` (`span-16`) |
| GLM-5.3-Flash | `81,391,616 B` (`77.62 MiB`) | `441,344 B` (`431.00 KiB`) | `512 MiB` (6 ckpts) | `2,483.9 / 1,241.9 / 621.0 / 310.5 MiB` |
| DeepSeek-V4.1-Flash (MTP / no MTP) | `2,930,704 B` (`2.79 MiB`) / `2.60 MiB` | `56,960 B` (`55.625 KiB`) | `512 MiB` (183 MTP ckpts) | `89.4 / 44.7 / 22.4 / 11.2 MiB` |

### Several choices (`n`)

`/v1/chat/completions` and `/v1/completions` accept `n`, with and without `stream`. `/v1/messages` and `/v1/responses` have one choice.
The server runs the prompt one time. It then decodes the choices in parallel, and each choice uses one stream.

- The limit is the smaller of `--streams` and `16`. Another value gets HTTP 400. The message names the active `--streams` value.
  `/tokenize` and `/apply-template` check `n` in the same way and do not use it.
- Choice `i` uses the seed `seed + i` (modulo 2^64). Without a `seed`, each choice gets its own random seed.
  Each choice reports its `seed` and its `timings`: in the choice object, or in the choice of its last chunk in a stream.
- With `temperature: 0`, the choices are equal. The server accepts the request.
- Each choice has its own text, reasoning, tool calls, `finish_reason` and `logprobs`. The thinking budget, the answer reserve and
  `--tool-call-retry` apply to each choice.
- A stream sends the chunks as they come, and `index` gives the choice. A slow choice does not hold the others.
- `usage.prompt_tokens` counts the prompt one time. `usage.completion_tokens` is the sum of the choices.
  With `include_usage`, a stream sends one usage chunk at its end. `crucible_metrics` is a list with one item for each choice.
- An error in one choice ends the request with that error. A client that disconnects cancels all choices.
  A client that closes only its sending side counts as disconnected.
- The request waits in the queue as one request and reserves its prompt one time.
  When fewer streams are free than `n`, the other choices start as streams become free.

Mistral 5 Nano, Qwen4 and Flash-Next copy the slot of the first choice when its prompt ends ([Forks](#forks)). The other engines open
each choice as a request with the same prompt, which reads the shared prefix from the cache where the engine has one.
A choice also opens this way when the first choice ended or decoded before a stream was free.

### Server defaults

The server selects sampling settings for the effective thinking mode. The same rules apply to Chat Completions, Responses, Messages, and text completions.

| Family and mode | temperature | top_p | top_k | min_p | presence_penalty |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flash-Next or Qwen4, thinking | 1.0 | 0.95 | 20 | 0 | 0 |
| Flash-Next or Qwen4, non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 |
| GLM-5.3-Flash, either mode | 1.0 | 0.95 | 0 | 0 | 0 |
| Inkling-2-Mini, either mode | 1.0 | 1 | 0 | 0 | 0 |
| HY4-Flash, either mode | 0.9 | 1 | 0 | 0 | 0 |

The table gives the fallback values. The default frequency penalty is 0. The default repetition penalty is 1.
See the [Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [Qwen4-35B](https://huggingface.co/Qwen/Qwen4-35B-A3B) cards.
Qwen4-27B uses the Qwen4 family values. The other sources are the generation files for
[GLM](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/generation_config.json),
[Inkling](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json), and
[HY4](https://huggingface.co/tencent/Hy4-flash/blob/main/generation_config.json).

1. The server reads the sampling fields in the checkpoint's `generation_config.json`. HY4 uses `top_k: -1` to disable filtering.
2. The family values fill missing fields. Files with `do_sample: false` or zero temperature use the family values.
   For Qwen, the server replaces the standard thinking values when thinking is off. It keeps custom checkpoint values in both modes.
3. Server flags replace individual settings in both modes. The server checks the values before it loads the engine.
4. A request replaces only the fields with non-null values. For example, `{"temperature":0.6}` retains the default filters and penalties.

Use `--temperature 0` or send `{"temperature":0}` for greedy output. The engine skips probability filters at zero temperature.
The server also skips checkpoint and family penalties in this case. It keeps explicit penalty flags and request fields.

| Flag | Value |
| --- | --- |
| `--temperature` | 0 through 2 |
| `--top-k` | integer from 0 through 248320 |
| `--top-p`, `--min-p` | 0 through 1 |
| `--presence-penalty`, `--frequency-penalty` | -2 through 2 |
| `--repetition-penalty` | 0.01 through 2 |
| `--default-max-tokens` | integer from 1 through 262144, or `max` (default) |

- `--default-max-tokens max` gives a request that has no `max_tokens` and no `max_completion_tokens` all the
  context room after its prompt. The room is `context - prompt tokens + 1`, the same room that `--clamp-max-tokens`
  uses. The rule applies to that request only.
- A request that sends `max_tokens` keeps the old rules. The server lowers a count that does not fit the context
  (`--clamp-max-tokens`, the default), or rejects it with `--no-clamp-max-tokens`.
- With `--thinking-answer-room auto`, the answer room and the think close position use the final count. For example, a context room of 30000
  tokens gives an answer room of 4500 tokens.
- A prompt that fills the context fails as before, with HTTP 400.
- A response that uses the whole room ends with `finish_reason` `length`. The usage counts show the tokens that
  the model made.
- A completion request with `logprobs` or `top_logprobs` needs temperature 0. If it sends no temperature, the
  server uses 0 for it and ignores `--temperature`. If it sends a temperature above 0, the server refuses it, as before.
  A scoring request also needs `max_tokens` 1, so `--default-max-tokens` does not apply to it.
- `--top-k` accepts 0 to 248320. If the value is larger than the vocabulary of the loaded model, the server uses
  the vocabulary size. This filters nothing.
- The server treats `null` as an omitted value for `max_tokens` and `max_completion_tokens`.
  If both limits have a non-null value, the server returns HTTP 400.
- With `--short-streams`, a request that gets `max` needs a full-context slot, so it can wait longer. The output
  does not change.
- The startup log shows the active sampling settings. `GET /health` and each `GET /v1/models` entry include `sampling_defaults`.
  This object shows the default thinking switch, temperature, filters, and penalties before a request overrides them.

Set `CRUCIBLE_EXACT=1` in the server environment when greedy runs must match byte-for-byte across speculation widths, batch sizes, or cache states.

On Flash-Next, greedy output is the same for every run of a request, and a sampled request that sends a `seed` gives
the same tokens each time. Sampled output changes with the `seed` field. On Qwen4 (`v0.42.9` release binary), greedy
server runs matched 32 of 32 requests at 1, 4, and 8 sessions (`--spec 0` and default speculation) on FP8, `4.08`, and
`5.05`, and seeded sampled requests with default speculation matched at 4 vs 1 sessions on FP8 and `4.08` (32 of 32);
for the full details, see
[docs/QWEN4.md](QWEN4.md#batch-exactness).

### Sampling and expert counts by phase

A Chat Completions request can change sampling after reasoning and inside tool calls. For example, these fields select four experts during reasoning:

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

The initial sampler applies during reasoning. The next token after the reasoning close uses `output_sampling`.
With reasoning off, output sampling starts at the first token.
A tool start in output selects `tool_sampling` for the next token. Each tool end restores output sampling.
In most families, tool markers inside reasoning leave the phase unchanged, because the model can quote them there.
Mistral 5 Nano and DeepSeek-V4.1 can call a tool from an open thought.
If the request offers tools, a tool start in the reasoning of these two families ends the reasoning.
The call then uses `tool_sampling`, or `output_sampling` if the request has no `tool_sampling`.
In Mistral 5 Nano, a `[/THINK]` after a tool start shows that the call was only a rehearsal, and output sampling continues.

Both objects accept `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `frequency_penalty` and `repetition_penalty`.
Output inherits omitted fields from the request. Tool calls inherit them from output. All phases use the same seed and penalty history.
For single-token tool delimiters, the server sends `tool_start_id` and `tool_end_id`. On plugins that advertise `tool_sampling_multi: 1` (such as DeepSeek-V4.1 DSML), the server sends multi-token delimiter sequences and matches them in-stream. On plugins without `tool_sampling_multi: 1`, a multi-token delimiter returns HTTP 400.

Qwen4 MoE, Flash-Next, GLM, Inkling, DeepSeek-V4.1 and Mistral 5 Nano accept `think_moe_top_k`.
The minimum is 1. The maximum is the model limit or 32, whichever is lower.
With `enable_thinking: true`, Mistral 5 Nano keeps prompt prefill at native width (`10`), shares native prompt prefixes across reasoning widths, and applies `think_moe_top_k` only to generated and resumed reasoning tokens.
The other listed families apply the requested count to the prompt and reasoning.
The engine uses the native count for the reasoning close and subsequent tokens.
With reasoning off, the engine uses the native count from the first prompt token.
The GLM-5.3-Flash chat template opens `<think>` even with `enable_thinking: false`.
With `think_moe_alpha_norm: true`, the router divides by the sum for the native expert count instead of the requested count.
This option requires `think_moe_top_k`. Dense models return HTTP 400 for a routing override.

The batch-v1 ready event reports `output_sampling`, `tool_sampling` and `think_moe_top_k_max`.
Mistral 5 Nano also reports `think_moe_start: 1` and accepts `think_moe_start` on routed continuations and resumes to mark the start of replayed reasoning tokens after the native prompt prefix.
The server resolves delimiter IDs from the tokenizer. The worker accepts `think_end_id`, `tool_start_id` and `tool_end_id`.
The `think_moe_end` prefix length excludes the closing token. The worker uses this boundary to replay a routed prompt.
Continuation jobs can start inside a tool call with `in_tool_call: 1`.
On plugins that advertise `tool_match_len: 1`, a resumed job can continue a partial delimiter.
The request field `tool_match_len` gives the number of matched tokens in the current start or end sequence.
On plugins that advertise `thinking_tool_markers: 1`, the server sends the two rules for tool markers in reasoning.
With `tool_start_closes_thinking: 1`, a tool start ends the reasoning. With `think_end_closes_tool: 1`, `think_end_id` ends a tool call.

Mistral 5 Nano uses `[/THINK]` (35), `[TOOL_CALLS]` (9) and `</s>` (2) as its phase delimiters.
The model can skip `[THINK]` after a user message or tool result.
In that case, the first generated token selects the output or tool settings for the next token.
MTP and lookup can run at all thinking widths. A change of route or sampling settings ends the current verification pass.

## Image input

The server checks the vision tower at startup for Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano and Hy4.1-flash.
It enables image input by default if the tower can run and fits in UMA memory.

Muse-Glimmer starts in text mode by default. Use `--vision --streams 1` or more streams for still images.
The server requires `has_vision: true` in the engine's `batch-v1` ready event.
Send OpenAI `image_url` parts to `/v1/chat/completions` or Anthropic base64 `image` blocks to `/v1/messages`.
The server uses the RGB channels of each image. It discards alpha and applies EXIF orientation before it selects the grid.
It uses Lanczos to resize the RGB8 image on a 28-pixel grid.
Each grid cell uses one patch token. The limits are 4,096 patch tokens per image and 16,384 per prompt.
The full prompt and output must fit the session context.

Inkling-2-Mini and the older Hy4-flash accept text only. Hy4.1-flash also accepts images.
If UMA memory cannot fit the vision tower during automatic startup, the server logs one line and degrades to text-only mode.
Use `--no-vision` to disable image input and reclaim RAM.
Use `--vision` to require image input and fail at startup if the checkpoint lacks a runnable vision tower or cannot fit in memory.
When the server runs without vision, a request with an image part returns HTTP 400.
Active vision sets the default request body limit to 256 MiB (`--max-body-mib` accepts up to 1024 MiB).

Send each image as an OpenAI `image_url` part with a base64 `data:` URL:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
  {"type": "text", "text": "What does the red button say?"}]}
```

- User and tool messages can contain images. System and assistant messages cannot.
- A request can contain at most 256 images (`--vision-max-images`). The context window is the real limit:
  an agent client can send every earlier screenshot again on each turn. When the image tokens of a request pass the
  context (`--ctx`), the server refuses the request (HTTP 400, "exceeds the context window") before it decodes the
  next image.
- The server gives the engine each resized image as a private file (mode 0600) in a private directory
  (mode 0700) under `/dev/shm`. The server deletes the files when the engine has finished with the request.
  Muse-Glimmer checks each file at open, including files for cached images.
- The server does not fetch `http` or `https` URLs. Send the pixels in the request.
- For Qwen4 and Flash-Next, the server resizes each image as Halogen does: both sides become multiples of 32,
  with at least 256x256 and at most 2560x1440 pixels. `--vision-max-pixels N` (65536 to 4194304) changes the maximum.
  An image of H x W pixels after the resize uses (H/32) x (W/32) prompt tokens.
  A 1280x800 screenshot uses 1,000 tokens.
- The server returns HTTP 400 for invalid base64, a decode error, or more than four times the pixel limit before resize.
  Qwen4 and Flash-Next also reject an aspect ratio above 200:1.
  Muse-Glimmer shrinks such an image if it does not fit, and puts it in the center of a gray canvas of at most 200:1.
- The conversation cache uses a SHA-256 digest of each resized image.
  The engine skips image encoding when it reuses a prefix that includes the image.
  Muse-Glimmer requires the same images in the same order at the same token offsets.
  If you add a screenshot, Muse-Glimmer computes the full prefix again, including the earlier images.
- Text-only requests give the same tokens with vision on or off (`--no-vision`).
- Video parts are not supported.

## Free-form findings with a final verdict

Use the Crucible extension `triggered_suffix` to require one final label.
For example, send this body to `POST /v1/chat/completions`:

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

The findings can have any format. The first exact `VERDICT: ` in the answer starts the suffix.
The space is part of the trigger. A quoted marker also starts the suffix.
A near match such as `**VERDICT:** PASS` stays in the findings. Ask for a plain marker without Markdown.
After the exact marker, the engine permits only `PASS` or `FAIL`.
Then the engine permits only the end-of-turn token. It cannot add a newline or a second verdict.
A marker in reasoning before `</think>` does not start the suffix.

For `POST /v1/responses`, put the same format object in `text.format`.
Read only the answer text, not the reasoning. Wait for `finish_reason: "stop"` on Chat or `status: "completed"` on Responses.
Set `max_tokens` or `max_output_tokens` high enough for the reasoning, findings, verdict and end token.
A token limit can interrupt the findings or the suffix. Treat an incomplete reply as a missing verdict, even if a label appears.
Match the exact marker and label at the end of the answer.
The grammar controls the format, not the accuracy of the verdict.

- `trigger` accepts 1 to 64 printable ASCII characters. The first character cannot be a space.
  A shorter nonempty prefix cannot also be a suffix. For example, `aba` overlaps itself at `a`.
- `choices` accepts 1 to 16 distinct labels. Each label has 1 to 32 ASCII letters, digits, underscores or hyphens.
  A label cannot contain the trigger or start with another label.
- Use only these three fields. The server rejects extra fields, invalid values and nonempty `tools` lists with HTTP 400.
  This applies even with `tool_choice: "none"`. Stop strings do not cut a `triggered_suffix` or forced-call grammar short; JSON formats and `tool_choice: "auto"` keep stop strings active.

## Tool calls

Chat requests accept `tools` with OpenAI function definitions.
The default `tool_choice` is `auto`.
Use `none`, `required`, or `{"type":"function","function":{"name":"add"}}` to select another policy.
Use `parallel_tool_calls: false` to allow at most one call in the model response.
These fields are not available on `/v1/completions`.

The server uses the checkpoint template and its typed XML format.
It returns OpenAI `tool_calls` with JSON argument strings and generated call IDs.
Its finish reason is `tool_calls` when the response contains calls.
The way that a call streams depends on the call grammar. On an engine with structured output, these arm the grammar:
a tool with `strict: true`, `tool_choice` `required` or a named function, and `response_format` with tools. In this
section, "without a grammar" means a request that has none of them.

- Without a grammar (Checkpoint, Qwen 4, GLM-5.3 Flash, DeepSeek-V4.1 and Hy4 formats), each call goes out whole. One
  `delta.tool_calls` entry holds the id, name and full arguments. It goes out when the call closes and passes its checks,
  so a client never gets a part of a call. While the model writes a long argument, the stream sends keepalives.
  With `parallel_tool_calls: false`, the calls go out when the output ends, because a later call can still break that
  policy.
- With a grammar, the call streams in indexed entries while the model writes it. The id, type and name go
  out when the function tag closes and the name passes `tool_choice` and `parallel_tool_calls`. A parameter whose
  schema is only `"type": "string"` streams as JSON-escaped argument text. Other parameters go out when they close and
  pass validation. The closing `}` goes out when the whole call passes validation.

Mistral 5 Nano (NemoChonk) also checks the syntax of each call while the model writes it when `tool_choice` is `auto` and
no tool is strict. This call syntax needs no setting:

- Thinking and prose stay free. After `[TOOL_CALLS]`, the output is the name of a function in `tools`, `[ARGS]` and one
  JSON object. Then another call follows, or the reply ends. Thus a line end inside a JSON string must be an escape, and no
  text can follow the last call.
- In an open thought, `[/THINK]` stays possible at each place of a call. It makes the call a part of the reasoning. The
  output after a `[TOOL_CALLS]` in a thought is a call or `[/THINK]`, thus the thought cannot write about the marker itself.
- The model selects the arguments. The schema of a tool that is not strict has no effect here, and cannot fail the request.
- A `"` without an escape ends a JSON string. If the model writes one inside code, the call stays valid JSON, but the
  string can end too early.
- The server skips this grammar with `ignore_eos` or if the engine cannot open it.
  Causes include a full compile queue, a compile limit or a compile time above 1 second.
- If this automatic grammar permits no next token, the batch worker reopens the request once without the grammar.
  It keeps the tokens already generated and continues the reply.
  This retry does not apply to a grammar that the client requested.
- The first request with a new set of tools waits until the grammar is compiled, and a free slot stays reserved for it.
  After a compile of more than 1 second, new requests do not wait until a grammar opens again. The engine keeps the last
  64 grammars.
- `stop` strings, the reply fields and the call forms below stay the same as without a grammar.
- The other formats run without this syntax. Their calls start with text that prose can also name, such as `<tool_call>`,
  and a grammar would make a call of each mention.

The joined argument text of a valid call is byte-equal to the non-streamed `arguments`.
Use `--stream-tool-calls off` to send all calls when the output ends.
On `/v1/messages`, set `eager_input_streaming: false` on a tool to hold its `tool_use` block until the call closes.
The server sends its input in one `input_json_delta`. Other tools can still stream their inputs.

Without a grammar, the server also reads these call forms, which other models and quantized checkpoints write:

- JSON in the call tags: `<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>`. `arguments` (or
  `parameters`) can be an object, a string that holds an object, `null`, `""` or absent (`{}`). An array of calls,
  more than one object in the tags, and extra commas between them are accepted. A tool with `strict: true` needs the
  checkpoint form. An unknown field next to `function` or `name` makes the call malformed.
- Prose before, between and after calls. The prose is `content` and the calls stay valid. White space between calls is
  dropped.
- A call that lacks only its end tags (`</function>`, `</tool_call>`, or the DSML or Hy4 end tags) when the model ends its
  turn. The call must match its schema, and its tool must not be strict. A call that lacks only `</tool_call>` also
  ends where the next call starts: at `<tool_call>` with a function tag, a JSON object or a GLM name and argument after
  it. A `<tool_call>` with other text after it is a mention. A call that `max_tokens` or a `stop` string cuts before
  that point, or that ends inside a parameter, stays an `incomplete_call`.
- White space or line ends around the name in `<function=NAME>` and `<parameter=NAME>`, for example a line end before
  the `>`. The name itself must be on one line. An advertised name that has these spaces stays as it is.
- White space in an end tag before its `>`, for example `</parameter >`, `</arg_value >` or `</｜DSML｜invoke >`. Such a
  tag ends a value only if the tags of the call go on after it. Else it is part of the value.
- Function and parameter names in single or double quotes: `<function="read">`, `<parameter='path'>`.
- White space around a GLM or Hy4 argument name, and between the name and the value of a Hy4 argument. A name that the
  tool advertises with these spaces stays as it is. Two arguments with the same name make the call malformed.
- DSML attributes in single quotes or without quotes: `name='path'`, `string=true`.
- A DSML parameter tag without its `string` attribute (`<｜DSML｜ parameter name="limit">5`), or with a colon in place
  of the attribute and the `>` (`<｜DSML｜ parameter name="limit": 5`). The schema then gives the type of the value: a
  declared string is text, and other values are JSON if they parse. A JSON string after a colon gives its content. If that
  string has a broken Unicode escape (such as `"\ud800"`), the call is malformed.
- A DeepSeek DSML block that the model spells with ordinary tokens. It is a call only when it starts a line outside a
  Markdown code block, ends the turn, and holds valid calls with the exact names of advertised functions that are not
  strict. The same rule applies at the end of reasoning that has no `</think>`. DSML text in prose, in closed
  reasoning or in the value of a DSML parameter stays text.

A call with damaged tags (the end tags, names and attributes above) is text when it is an example: in a Markdown code
block or a `>` quote, or in a line that has other text after it. Text after the last call of a line counts for all calls
of that line. A call in the exact form of the template is a call in those places too, because models put it directly
after a code block. One output can have 128 of these examples. The next one ends the calls (`too_many_calls`), so the
reader takes linear time.

A parameter value without its end tag must not take the end tag of the next call. A value that contains the start of
another call up to its first parameter (for example `<function=read><parameter=path>`), a line that starts with the tag
of an advertised parameter, a damaged end tag before such a tag, or the tag of an advertised parameter that the call
does not give, makes the call an `incomplete_call`. Other single tags in a value are data, and so are all tags in a JSON
value. In a GLM value, only the GLM argument tags count, so a quoted `<function=...>` call is data. A tool with
`strict: true` needs the template spelling of all tags.

The first malformed call ends the calls. The valid calls before it stand. Its text and all later text are `content`, and
the usage has `tool_call_fallback: true`.
For Checkpoint models, the server also reads a call in the Anthropic form (`<invoke name="read">`, then `<parameter name="path">a.py</parameter>`
tags, then `</invoke>`), as some agent clients and models write it (contributed by dineshr93).
It gets the same checks as a checkpoint call and goes out whole.
Prose that names the tag (the start tag and then text that is not a parameter tag) stays content.
For Qwen 4, `<invoke>` text is content.
With no grammar armed, prose that names `<tool_call>` also stays content: a `<tool_call>` whose next text that is not
white space cannot start `<function=` opens no call, and the search for the call goes on after it.
A start tag at the end of the output, a cut `<function=` tag and broken JSON (after `{`) are a malformed call.
A block that leaves the form after its first parameter tag is a malformed call (`parameter_tag`).
`<invoke>` text inside a `<tool_call>` argument stays argument text. In auto mode the strict call grammar takes the
text before the first `<tool_call>` as free text. So a fault in that text (or a policy fault that counts a call from it)
is not logged as `constraint_violation`. A fault in a `<tool_call>`, or `<invoke>` text after one, is logged.
A complete, well-formed call that fails only the schema goes out as a normal tool call with `finish_reason`
`tool_calls` (design decision, Oct 8). Examples: an unknown or missing property, a wrong type or enum value, a value
that is not JSON for its type (it goes out as the raw string), or a function that is not in `tools` (if its name
matches `[A-Za-z0-9_-]{1,64}`). The server never drops or changes a parameter. The client checks the call against
its own schema and sends the model the exact error. A tool with `strict: true` keeps the strict check.
stderr then has one `crucible_tool_pass` line with the call count and the reason codes only (not an error line).
In a Qwen call, a parameter that the model writes again with the same text counts once, and the call goes out. The line then has
the code `duplicate_parameter`. A parameter with two different texts, or any repeat in a strict call, is a malformed call.
Model output that is not a well-formed call comes back as content, with `tool_call_fallback: true` and a fixed reason
code in `usage.tool_call_invalid` (for example `incomplete_call`, `parameter_tag`, `unexpected_text`,
`duplicate_parameter`, `tool_choice`, `parallel_calls`, or `tool_call_loop` from the tool loop guard below).
Without a grammar, the finish reason is then `tool_calls` if valid calls came before it, else `stop`. It is `length` if
`max_tokens` cut the malformed call.
With a grammar, deltas of the malformed call can already be out. The stream then ends with `finish_reason`
`length`, not `stop`.
Clients such as Pi then do not run the partial call. Pi sends the model an error result and asks it to issue the call again.

Mistral 5 Nano (NemoChonk) and Inkling write native JSON calls. The server checks the complete group and sends it whole.
A group that fails comes back as content with the same usage fields, also for a function that is not in `tools`.
The reason codes of the native parsers are `incomplete_call`, `invalid_json`, `invalid_name`, `non_object_args`,
`too_many_calls` and `invalid_control`. The tool policy adds codes such as `unknown_function`, `tool_choice`,
`parallel_calls` and `schema_mismatch` (strict tools).
The Mistral content keeps the marker spellings, for example `[TOOL_CALLS]run[ARGS]{"x":`. A `stop` string also cuts this text,
except in a request with a forced-call or `triggered_suffix` grammar, where the server does not apply `stop` strings. JSON formats and `tool_choice: "auto"` keep `stop` strings active. A valid Mistral or Inkling call separates
the text before it from the text after it, so a `stop` string does not match across the call.
The usage of `/v1/responses` and `/v1/messages` has the same two fields.
Inkling can write prose after a call. This prose goes out when the output ends, in its order with the text of a failed group.
Without a grammar, Mistral prose that starts on a new line after the JSON of a call is `content` too. Text on the same
line, and JSON punctuation at the start of that line, make the group malformed.
Without a grammar, both parsers also read a call object with `arguments` or `parameters` (for Inkling also `args`), alone or
in `{"type":"function","function":{...}}`. The value can be an object, a string that holds an object, `null` or `""`.
Two argument fields, or an unknown field in place of the arguments, make the call `invalid_json`, so no argument gets
lost. A tool with `strict: true` needs the template form.
A Mistral call without arguments gets `{}`. The parser also reads the older form, one JSON array of calls after `[TOOL_CALLS]`.
A call that starts in the reasoning is a real call only if `[/THINK]` does not follow it. If `[/THINK]` follows, the text
stays in the reasoning. Other control tokens outside a call are dropped.
If `max_tokens` cuts a call group, Mistral returns its text with `incomplete_call` and `finish_reason` `length`.
Inkling returns only the text outside the calls in that case.

`--tool-call-retry` gives a malformed call one more try. It is off by default. When the answer of a chat reply starts with a
malformed call, the server keeps the reasoning, drops the call and all text after it, and starts one new engine job. A grammar forces that job to write a call.
The client then gets the valid calls with `finish_reason` `tool_calls`, and the reasoning only one time.
This works the same way on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, with and without `stream`.

- A valid call and a plain answer run as before: the server builds the grammar only after a malformed call.
- The server retries only if all of these are true:
  - The engine has structured output, and the model family has a call grammar. As of v0.54.0, the engines of Qwen, Hy4, DeepSeek V4.1
    and Mistral 5 Nano have it. GLM and Inkling replies keep the fallback.
  - The model ended its turn, or the tool loop guard ended the call. A call that `max_tokens` or a `stop` string cut keeps the fallback.
  - The malformed call is the first text of the answer. If answer text or a valid call came before it, that output stands.
    White space before the call does not count as answer text.
    Mistral calls are one group: a malformed call fails the whole group, and the retry writes the group again.
    With `stream`, a call whose header or arguments already went out also stands.
  - After the reasoning, 64 tokens or more of `max_tokens` are left.
  - The request has no `return_token_ids` and no `logprobs`, and `tool_choice` is not `none`.
- The grammar keeps `parallel_tool_calls` and a named `tool_choice`. A tool with `strict: true` keeps its schema if the schema has a
  grammar. Other tools get the syntax of the call form, and the model selects the values. The Qwen, GLM and
  DeepSeek forms also bind the parameter names.
- The retry goes through the normal job queue. On a busy server, the client can wait longer for the end of the reply.
- The retry is a new job and not an append to the slot of the first one. An append can only add tokens after the tokens of the slot, and the
  retry removes the malformed call. The server also finds the malformed call after the first job ended and its slot is free.
  The prefix cache can supply the prompt and the kept reasoning.
- If the retry fails too, or the engine refuses it, the client gets the first reply with `tool_call_fallback: true`, as without the flag.
- With the flag, the text of a malformed first call goes out at the end of the output, not live. The calls of a retry also go out
  when they are complete. The stream sends keepalive comments during that time.
- `usage.completion_tokens_details` then has `tool_call_retried: true` and `tool_call_discarded_tokens`, the generated tokens that the
  reply does not hold. `completion_tokens` counts the tokens of the reply only, so it stays at or below `max_tokens`.
  `/v1/responses` and `/v1/messages` have the two fields directly in `usage`.
- Each retry writes one `crucible_tool_call_retry` line to stderr with the reason code, `rescued` and the counts, with no model text.

The end-of-turn guard (`--end-of-turn-guard on`, the default) handles a model that writes an end-of-turn token
(`<|im_end|>` or `<|endoftext|>`) inside its reasoning or inside an open tool call, for example when it quotes a chat
template. The server keeps that token as plain text and the model goes on. This happens at most 16 times in the
reasoning and 4 times in a tool call for each reply. After that limit the token ends the reply as before. An
end-of-turn token in the answer itself always ends the reply. The guard acts on chat requests only, not on
`/v1/completions`. It does not act when the kept text would pass the thinking cap or leave no room for the reply
(`max_tokens`); the token then ends the reply as before. The kept tokens are counted in
`usage.completion_tokens_details.end_of_turn_kept` and each one writes a `crucible_end_of_turn_kept` line to stderr,
with no model text. A client `stop` string that the kept text matches ends the reply. Each kept token starts a new
engine job, so on a busy server a kept token can add a short delay (not measured). Use `--end-of-turn-guard off` for
the old behavior: the token ends the reply.
An end-of-turn token that comes directly after the kept text also ends the reply (in the reasoning and in a tool call):
the model means to end its turn. Before this rule, such a model got 16 kept tokens, 16 engine jobs and the same end.
Before the guard keeps a token in the reasoning, it checks for complete calls there (see the `</think>` split under "Supported request options").

The thinking loop guard (`--thinking-loop-guard on`, the default) protects chat requests against runaway loops inside thinking blocks only.
It uses two stages and never modifies answer content or tool-call arguments:

- Stage 1 is a repeat penalty (DRY) in the host sampler. It runs on Flash-Next, Qwen 4, Mistral 5 Nano, GLM-5.3 and DeepSeek V4.1.
  It lowers the logit of a token that followed the same 32 or more tokens at least three times in the last 1,024 generated tokens.
  The first three copies of a text have no penalty. The same applies to number grids and padding with fewer than eight different tokens.
  Each verification row uses the same penalty rule as serial decoding. Only accepted tokens enter the history.
  GLM-5.3 and DeepSeek V4.1 use full logits for a verification pass if any proposed prefix can trigger a penalty.
  Stage 1 turns off when thinking closes.
- Stage 2 reads the thinking tokens on the server with a 512-token window. It triggers on one of two conditions.
  The first condition is an exact cycle of 4 or more copies over 512 or more tokens (2,048 with fewer than 8 different tokens).
  The second condition is 70 percent or more duplicate 16-grams in the window for 512 tokens in a row.
  When Stage 2 triggers, the server closes thinking (`reasoning_closed_by: "loop_guard"`), writes `crucible_thinking_loop_guard` to stderr, and continues in the answer phase.
- [Thinking guards](THINKING_GUARDS.md) has the exact rules, the measured rates and the limits.
- Pass `--thinking-loop-guard off` to disable both stages.
  Under `CRUCIBLE_EXACT=1`, both stages are disabled and an omitted `--thinking-answer-room` resolves to `0`.
  `GET /v1/identity` reports `thinking_loop_guard` and `thinking_answer_room` in `effective_runtime_flags` (`null` for `auto`, `0` under `CRUCIBLE_EXACT=1`).

The tool loop guard (`--tool-loop-guard on`, the default) ends a tool call that only repeats itself. While the server
holds a call back, the client gets only keepalive comments. A model that writes one line again and again would
otherwise run to `max_tokens`.

- The guard reads the token IDs of a held call. It changes no logit and no sampling field.
- It acts on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`, with and without `stream`. It covers each call
  that waits for its end: a reply without `stream`, `--stream-tool-calls off`, a call without a grammar, and a native
  JSON call. In a live stream with a grammar, it covers each argument that goes out when it closes: a list or an
  object, and each GLM-5.3 and DeepSeek V4.1 argument. On `/v1/messages` it also covers calls to tools with
  `eager_input_streaming: false`, even with `--stream-tool-calls on`.
- It does not act on thinking, on answer text, or on a string argument that goes out as the model writes it. A
  DeepSeek V4.1 block that ordinary tokens spell is text until the reply ends, so the guard leaves it alone.
- It triggers on an exact cycle of 1 to 256 tokens with 16 or more copies in a row. The copies must take 2,048 or more
  tokens. A cycle with fewer than 8 different tokens (zeros, padding, a tile map) needs 8,192 tokens. One different
  token starts the count again. So does a new call. An end tag of a call inside an argument can count as a new call.
- A correct argument with that many equal lines ends too. Use `--tool-loop-guard off` for a client that writes such files.
- When the guard triggers, the server cancels the engine job at once. The fallback reports `tool_call_fallback: true`
  and `tool_call_invalid: "tool_call_loop"`. The finish reason is `length` (`max_tokens` on `/v1/messages`,
  `incomplete` on `/v1/responses`). A `stop` string in a native call cuts its text and changes the reason to `stop`.
- The fallback normally returns the text of the call as content. If a stream with a grammar already sent a tool
  header or arguments, the server omits the raw tool markup. Earlier valid calls stand.
- With `--tool-call-retry`, the call gets the one retry under the rules above. The new job starts after the reasoning
  and has no token of the loop. If the retry loops or fails too, the client gets the first reply with `tool_call_loop`.
- With `n` above 1, the guard ends only the choice that loops.
- Each trigger writes one `crucible_tool_loop_guard` line to stderr with `completion_tokens`, `period`, `repeats` and
  `retry` (true in the job of a retry), with no model text.
- `--tool-loop-guard off` and `CRUCIBLE_EXACT=1` turn it off. A request with `ignore_eos` has no guard.
  `GET /v1/identity` reports `tool_loop_guard` in `effective_runtime_flags`.

The limits come from a scan of 56,268 texts (58.8 million Qwen tokens) on one development machine: tool-call arguments of
more than 400 characters from agent sessions, and source files.
In the source files, the longest cycle with 16 or more copies took 892 tokens (199 tokens with fewer than 8 different tokens).
In the tool-call arguments, two calls had a cycle above 128 tokens: 10,103 tokens of one 9-token line, and one closing
brace 42,426 times.

The client must execute each function and send one tool result for each call ID.
Include the assistant message and its `tool_calls` before these results.
Use `{"role":"tool","tool_call_id":"call_...","content":"42"}` for a result.
A tool message with `null`, absent or `[]` content is an empty result. A list can hold `text`, `input_text` and
`output_text` parts.
The `arguments` of a call in the history can be an object, `null`, `""` or JSON text. The server closes JSON text that a
token limit cut, at any depth, and drops the last member if it has no value yet. For example, `{"path":"a","n":`
becomes `{"path":"a"}`. Duplicate keys, `NaN` and other broken JSON return HTTP 400.
Send all pending results before the next normal turn.
The server never executes a function.

Arguments must be finite JSON objects with unique keys.
The parser validates common types, required fields, bounds, and local schema references.
It does not implement complete JSON Schema. Structured output (`response_format` and tools with `strict: true`)
constrains the decoding with a grammar (see `docs/OPENAI_CLIENTS.md`).
It does not execute untrusted schema regular expressions.
Schema processing has a shared limit of 65,536 traversal steps per request or output.
Input schemas share limits of 16,384 JSON nodes (4,096 JSON nodes shared across schemas sent to the grammar compiler, and 16,384 traversal steps per grammar schema: `response_format` `json_schema` and `strict: true` tools), 128 KiB of compact UTF-8 JSON, and 512 reference entries.
Nesting cannot exceed 64 levels; each reference chain cannot exceed 32 links.
Cyclic references are not supported.
The validator checks each schema node once and caches output matches by schema node and argument path.
Over-limit input returns HTTP 400 before queue submission.
A model output that does not parse as valid calls (malformed, over a limit, or against `tool_choice` or
`parallel_tool_calls`) returns as content, as in other engines, with finish_reason `stop` (or `length` at `max_tokens`).
The usage then has `tool_call_fallback: true`, and stderr has one `crucible_error` line with counts only.
HTTP 502 stays for engine failures. Grammar-constrained calls would prevent malformed calls.
Raw string values can be ambiguous when they contain literal structural end tags.
Prefer simple parameter types over string/nonstring unions.

## Engine JSON-line protocol

Start `crucible serve CKPT [--ctx N]` with exclusive GPU access.
The resident server uses the same decode defaults as `gen`.
Use `--spec 0`, `--draft-q 0`, `--draft-head full`, `--mtp-prefix 0`, or `--draft-adapt 0` to disable each feature.
Raw request fields override these startup settings for one request only.
The engine loads once and writes a `ready` event.
Send one JSON object per stdin line:

```json
{"ids":[248045,846,198],"max_tokens":32,"spec":2,"stop_ids":[248046,248044]}
```

The engine writes accepted token IDs immediately:

```json
{"event":"token","id":123}
```

A `done` event gives prompt usage, completion usage, timing, and the finish reason.
A malformed request produces an `error` event without stopping the resident engine.
The input limit per line follows the context: 8 bytes for each context token + 1 MiB, at least 2 MiB
(`engine/serve/serve_line.h`). The `ready` event reports it as `line_bytes`. A longer line gets an `error` event.
With `--vision 1`, a request can add `"images"` (at most 256): a list of objects with `offset` (first image token),
`height`, `width`, `digest` (64 hex characters), and `path` (an absolute path to a regular file of
height x width x 3 RGB bytes, not a symbolic link). The digest is the SHA-256 of the little-endian `uint32` pair
(height, width) followed by the pixels. The engine refuses pixels that do not match the digest. The caller deletes the file.

Muse-Glimmer checks the file during `open`. Each `<|patch|>` expands to `200080`, then (height/28) x (width/28) copies of `200092`, then `200081`.
The zero-based `offset` points to the first `200092`. The server adds no row separators.
The engine reads packed RGB8 in row order and applies normalization.

For Qwen4 and Flash-Next, the engine reads the file only when the image needs an encoder pass.
In batch mode, a file that fails its check after the open ends only its request: the `prefill` command returns
`{"event":"error","request_id":...,"slot_generation":...,"error":...,"recoverable":true}`, and the slot is free.
Each image needs (height/32) x (width/32) image pad tokens (`248056`) at its offset.
In batch mode, the `opened` event of an image request has `vision_slices`: the next that many `prefill` commands
each run one encoder slice (about 0.1 s or less), so other sessions can decode between them.
In batch mode, the first `token` event of a speculative request in each `spec_step` or `verify_step` has the
request's cumulative `draft_proposed`, `draft_accepted` and `spec_steps` after that step (counters only). The
other `token` events and all events of plain requests do not change.
Only stdout carries protocol events.
The engine writes diagnostics to stderr.

### Held requests and append

In batch mode, an engine whose `ready` event has `"append": true` can hold a request and add tokens to it.

1. An `open` with `pause_at` (1 to `max_tokens - 1`) holds the request after that many output tokens. The engine sends the token and then
   `{"event":"held","request_id":N,"slot_generation":G}`. A request that ends on that token sends `done` and is not held.
2. A held request keeps its slot, its KV rows and its recurrent state. It refuses `prefill` and the step operations. `close` frees it.
3. `{"op":"append","request_id":N}` lifts the hold. The request continues as if it had no `pause_at`, and no row runs.
4. `{"op":"append","request_id":N,"request":{...}}` continues the slot with a new request. The object has the fields of an `open`.
   Its `ids` must be the old prompt, all output tokens, and one or more new tokens. Its sampling, phase, stop, grammar and routing fields replace the old ones.
   The engine answers with `opened`. The `request_id` and `slot_generation` stay the same, and `cached_tokens` counts the rows that the slot keeps.
   The `prefill` operations then run the last output token and the new tokens.

An append that the engine refuses gives an `error` event with `"recoverable": true` and changes nothing: the request stays held.
The engine refuses an unknown request, a request that is not held, `ids` that do not extend the slot, and a request that passes the context limit of the slot.
In exact mode, an engine without `"append": true` also refuses an `open` with `pause_at`.

A full KV pool can preempt a held request (event `paused`). The server then keeps the request out of the engine until its answer phase arrives.
That answer opens a new request. Without an answer, the first request resumes after the output timeout. Other requests do not wait for it.

### Forks

In batch mode, an engine whose `ready` event has `"fork": true` can open a request as a copy of a request that just ended its prompt.
The server uses this for the choices of a request with `n` above 1.

1. The `open` of the first choice has `"fork_children":K` (1 to 15). The engine then keeps the last prompt logits of that request.
2. After the first token of that request and before its next step, the server sends
   `{"op":"open","request_id":C,"fork_from":P,"request":{...}}`. The `request` has the same `ids` and routing fields, with its own seed and grammar.
3. The engine shares the full KV pages of `P`, copies its partial page and its recurrent state, and answers with `opened`.
   `cached_tokens` is then the prompt length.
4. The next `prefill` runs no row. It draws the first token of the copy from the kept logits with the seed and the grammar of the copy.

`fork_from` is a request, not a condition. When the engine cannot copy the slot, it opens an ordinary request, and `cached_tokens` gives
the rows that the cache had. Causes are a source that is gone or already decoded, other `ids` or images, another tenant (ablation, expert route,
adapter), a `cache_control` other than `auto`, loop passes, or too few free pages. The source and its copies are independent: each can end, stop or pause without an effect on the others.

Both modes use exact target verification.
Positive temperature applies top-k, top-p, and min-p in that order, then normalizes the probabilities.
Top-p retains the token that crosses its probability limit.
Min-p compares each probability with the largest probability.
Temperature zero ignores these filters and preserves greedy output.
Sampling uses a keyed draw: each draw depends only on the seed, the absolute token position, and the token ID.
Identical logits and sampling settings give the same token IDs for the same seed and position.
On Muse-Glimmer in fast mode, the active batch size can change the logits during linear DFlash2 verification.
Requests with `top_k` or `top_p` filtering can therefore produce different tokens even with a fixed seed.
Set `CRUCIBLE_EXACT=1` to keep verification serial.
On Flash-Next, serial, speculative, and packed batch decoding give the same sampled token IDs for the same seed
(`engine/runtime/sampling.h`, keyed sampling law). For Qwen4 batch and speculation limits, see
[docs/QWEN4.md](QWEN4.md#batch-exactness).

The CLI also supports optional draft policies and the same sampling parameters.
Use `--temperature`, `--top-k`, `--top-p`, `--min-p`, and `--seed`.
Positive-temperature CLI sampling does not support `--draft-overlap 1`.
The resident API uses exact target verification with the adaptive 64K proposal head by default.
It uses no lookup or asynchronous overlap.
Use `draft_head: "full"` to restore the full proposal vocabulary.
It emits verified IDs, never draft proposals.

## Tests

Run the CPU tests:

```bash
CRUCIBLE_TEST_CKPT="$CKPT" make test-cpu
```

Run the offline Rust server and sanitizer suite (no GPU or Python required):

```bash
cargo test --manifest-path rust/Cargo.toml
bash rust/test_sanitized.sh
```

## Charter

- **Interface:** the local HTTP API (OpenAI Chat Completions, Responses, and Anthropic Messages), the chat
  template, tokenization, structured output, and tool-call checks (`rust/crucible-server`, `rust/crucible-chat`).
  In-process per-family engine plugins (`libcrucible_qwen4.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`) load via `crucible_plugin_v1`.
- **Invariants:** binds to `127.0.0.1` unless `--host` says otherwise. A request's output depends only
  on the request, except with session replay ([session replay](SESSION_REPLAY.md)). The serial backend is
  behind `--serial`.
- **Allowed dependencies:** the unified Rust binary (`crucible`) and per-family engine plugins; zero Python at runtime.
  Model metadata comes from the engine's `ready` event, not from new
  literals.
- **Switches:** server flags. Engine switches that the server passes come
  from the registry.
- **Lever ledger (closed):** none recorded yet.
