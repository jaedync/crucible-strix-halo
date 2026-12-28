# Connect an OpenAI-compatible or Anthropic-compatible agent

Crucible supports text Chat Completions and function calls through a local OpenAI-compatible endpoint.
It also serves the OpenAI Responses API (`POST /v1/responses`) and the Anthropic Messages API (`POST /v1/messages`)
through the same chat code inside the server (see "OpenAI Responses API" and "Anthropic Messages API" below).
The official OpenAI SDK, the official Anthropic SDK and the Pi AI transport pass CPU compatibility tests.
These tests use recorded token scripts, not model quality or GPU performance tests.

## Connection settings

- Base URL: `http://127.0.0.1:8790/v1`
- Model: the detected model name (for example `qwen4-35b-a3b`, `qwen4-27b`, `qwen3.8-flash-next`, `glm-5.3-flash`, `inkling2-mini`, `deepseek-v4.1-flash`, `nemochonk-nano-95b-a7b-preview`, or `hy4-flash`), or `crucible` when no model family is detected, unless `--model-id` overrides it. When `--model-id` is omitted, requests that send `"model": "crucible"` are still accepted for backwards compatibility.
- API key: any dummy value, such as `unused`.
- API: Chat Completions, or the Responses API with no server-side state.
- Model discovery: `GET /v1/models` returns the loaded model and available variants. Query parameters do not change the list.
- Chat Completions accepts a leading `developer` message in place of the leading `system` message.
- Input: text and images (base64 `data:` URLs only).
  Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral 5 Nano and Hy4.1-flash enable images by default if the vision tower runs and fits in memory.
  Muse-Glimmer needs `--vision`.
  Pass `--no-vision` to disable image input and save RAM.

- Token count: `POST /v1/messages/count_tokens` takes an Anthropic Messages body and returns `{"input_tokens": N}`,
  the prompt size that Chat Completions prefills for the same conversation. It does no generation. The field
  mapping (system, text, thinking, `tool_use`, `tool_result`, tools, `tool_choice`, thinking and effort) is in
  `docs/SERVER.md`. It never applies the thinking skip, so its count can differ from what a served request
  prefills.
  Generation with an Anthropic body uses `POST /v1/messages` (see "Anthropic Messages API").

- Tokenize and template: `POST /tokenize` (also `/v1/tokenize`) and `POST /apply-template` use the OpenAI-compatible
  shapes. They return the prompt IDs or the prompt text of a request and do no generation. See `docs/SERVER.md`.

- Readiness: `GET /health` returns `{"status":"ok","sessions":N,"context":C}` when the engine is ready (the real slot
  count and `--ctx`), and HTTP 503 after it stops.

The server needs no key on loopback or a private LAN address. An unkeyed LAN start prints a warning.
Use `./crucible api-key` to make the key file and `./crucible setup --api-key` to require the key.
Use `./crucible setup --no-api-key` to stop using it on a private address.
With `--api-key-file` it needs the key on every route but `/health`:
set the key as the API key of the client (see `docs/SERVER.md`, API key).
Keep it on loopback or behind a reverse proxy (see `docs/REMOTE_ACCESS.md`). Do not expose it to an untrusted network.
See `docs/SERVER.md` for server startup.

If the agent runs on another machine, use a foreground SSH tunnel:

```bash
ssh -N -L 8790:127.0.0.1:8790 <gpu-host>
```

Keep that terminal open while the agent uses the server.
Stop the tunnel with Ctrl-C after the test.

## Official OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8790/v1",
    api_key="unused",
)
response = client.chat.completions.create(
    model="crucible",
    messages=[{"role": "user", "content": "Write a short Fibonacci function."}],
    max_completion_tokens=256,
    temperature=0,
)
print(response.choices[0].message.content)
```

For streaming, add `stream=True` and `stream_options={"include_usage": True}`.
Read `choice.delta.content` for text and `choice.delta.tool_calls` for function calls.
The final usage chunk has no choices.
Chunks before it have `usage: null` when usage streaming is requested.

For functions, supply OpenAI `tools` definitions with JSON object parameters.
Use `tool_choice="auto"`, `"none"`, `"required"`, or a named function object.
A response can contain multiple calls when `parallel_tool_calls` is true.
Execute each function in the client, then send its result with the matching `tool_call_id`.
The server does not execute functions.

Without a call grammar, the server streams each call whole when the call closes. One delta holds the ID, name
and full arguments. A malformed call comes as `delta.content`, and the stream has no partial call.
With a call grammar (a `strict: true` tool, or `tool_choice` `required` or a named function), the server
streams each call while the model writes it.
The call ID and name come first. An argument with a plain string schema streams as text.
Other arguments come when they pass the supported schema checks. The closing `}` comes after the whole call passes.
If such a call then fails a check, the stream ends with finish reason `length`.
The client then does not run the partial call. Pi sends an error result and the model writes the call again.
With `--stream-tool-calls off`, all calls come complete at the end of the output.
A reply can hold text and calls together, also text after a call. See docs/SERVER.md, "Tool calls", for the call forms.
Mistral 5 Nano (NemoChonk) keeps the syntax of each call valid without a strict tool (docs/SERVER.md, "Tool calls"), and
sends the calls whole.
Inkling always checks the full group before it sends calls.
If the token limit cuts the group before the end of sampling, the server returns `length` without calls.

## Speed numbers (`timings`)

Each chat and completion response has a `timings` object with the OpenAI-compatible field names and units.
In a stream, the last chunk has it: the usage chunk when `include_usage` is true, else the chunk with the finish reason.
Benchmark tools read the prompt and decode speeds from it.

- `cache_n`: prompt tokens that came from the cache. `prompt_n`: the other prompt tokens.
- `prompt_ms`: the server time from the request submit to the first generated token. It includes a queue wait.
- `predicted_n`: the generated tokens (the same value as `usage.completion_tokens`).
- `predicted_ms`: the time from the first generated token to the end of the reply.
- `prompt_per_token_ms`, `prompt_per_second`, `predicted_per_token_ms`, `predicted_per_second`: the rates of
  these counts and times. A rate is `0` when its count or its time is `0`.
- When a request runs at least one speculative verification round, the object includes `draft_n`, `draft_n_accepted`, and `draft_rounds`.
  `draft_n` counts proposed draft tokens, `draft_n_accepted` counts accepted tokens, and `draft_rounds` counts verification rounds.
  `draft_n_accepted` never exceeds `draft_n` or `predicted_n`.
  If a request runs zero verification rounds, the object omits all three keys even when drafting is enabled.
  `llama-swap` then stores `-1` and shows `-` instead of a 0.0% acceptance rate.

The field is always on. A client that does not know it ignores it.

## Token limits and stop sequences

Use `max_tokens` or `max_completion_tokens`, but not both.
Chat treats `null` as an omitted value for these limits, `n`, `stream`, and `parallel_tool_calls`.
`n` can be more than 1 when the server has that many streams (see `docs/SERVER.md`, "Several choices").
A request that sends neither field takes the server default (see `docs/SERVER.md`, "Server defaults").
Send one when you need a specific limit.
The prompt and requested output must fit the server context.
The finish reason is `stop`, `length`, or `tool_calls`.

`stop` accepts one string or a list of at most four strings.
Each string must contain 1 to 4096 UTF-8 bytes.
An omitted stop, `null`, or an empty list disables text stops.
The returned text excludes the matched sequence and any later text in that token.
Matching works across token boundaries and streaming chunks.

The API ends the client response when a text stop completes.
The resident worker drains the canceled generation before it starts the next request.
This preserves the native protocol without changing engine arithmetic.
Usage counts complete accepted tokens through the token that contains the text stop.
Diagnostic token IDs can therefore contain text that the visible response excludes.

The server returns OpenAI error objects with `message`, `type`, `param`, and `code`.
Unsupported request features return HTTP 400 before queue submission.
An unknown model returns HTTP 404.
The default request body limit is 256 MiB when vision is active.
For text-only servers (text-only checkpoints or `--no-vision`), the default limit is at least 16 MiB and scales at 16 bytes per `--ctx` token up to 64 MiB.
The launcher `./crucible` passes `--max-body-mib 16`, so its limit is 16 MiB.
A request body above the limit returns HTTP 413.
A client address above `--max-requests-per-client` returns HTTP 429. This limit is off by default.
A full or failed engine queue returns HTTP 503.
Invalid generated function calls come back as content with `usage.tool_call_fallback` (see docs/SERVER.md, "Tool calls").
A held call that only repeats itself ends early with `finish_reason` `length` and `usage.tool_call_invalid` `tool_call_loop`.
Multiple output choices are not supported.
A JSON Schema keyword that the grammar cannot enforce returns HTTP 400 `constraint_keyword` with its JSON pointer.
The grammar is stricter than JSON Schema in six named cases.
A string `format` grammar took no value that python-jsonschema 4.26.0 refuses, in all tests and probes. Some take only
a part of the valid values, for example a lowercase `z` in `time`.
A schema with about 6 or more hostname fields can exceed the 5 s grammar compile limit (HTTP 400).
A `pattern` grammar matches the whole string. In a differential test of 10,000 random patterns, it took exactly the
ASCII strings that Python's `re.fullmatch` takes. The engine reads `\d`, `\w` and `\s` as ECMAScript does: `\d` and `\w`
are ASCII only.
Outside ASCII, `\D`, `\W` and `\S` take characters that Python's `re` refuses (for example `\W` takes `é`), and
`(?i)` folds only ASCII letters.
A `pattern` part that the engine cannot read as written returns HTTP 400 `constraint_keyword`: a lookahead or
lookbehind, an atomic group, a group flag other than a leading `(?i)`, a quantifier after a quantifier (for example
`a++`), a `{` that is not a repetition such as `{2,5}`, and an anchor `^` or `$` that is not at an end of the pattern.
An anchor `^` or `$` inside a group is served when no group around it has a quantifier, and only anchors of its kind
come before `^` or after `$`, for example `(^\d{5}$)|(^\d{5}-\d{4}$)`.
A schema that no value can match returns HTTP 400 `constraint_impossible`.
A schema node that has no value, in a schema that has other valid documents, returns HTTP 400 `constraint_empty_branch`.
A number range whose values all have more than 6 decimal places returns HTTP 400 `constraint_range`.
An integer `const` or `enum` value outside the 64-bit range returns HTTP 400 `constraint_keyword`.
A Qwen or GLM string argument can contain `</tool_call>` before its parameter end tag.
If a grammar that the client requested permits no next token, the server ends only that request.
It returns HTTP 503 or an error event if the stream has started.
If the server added the grammar itself, the batch worker continues the reply once without the grammar.
When the server runs without vision (a text-only checkpoint, `--no-vision`, or automatic fallback under low memory), an image part returns HTTP 400.

## Accepted and refused request fields

The three generation APIs accept temperature, filters, penalties and seed. See [Server defaults](SERVER.md#server-defaults).
A null sampling field has the same effect as an omitted field. Send `temperature: 0` for greedy decoding.
The OpenAI Python SDK merges `extra_body` into the request. The server also accepts a nested `extra_body` for sampling and thinking fields.
Use `reasoning_effort` on any route. Chat and Responses also accept `reasoning.effort`. The level `none` disables thinking.
The server reads budget fields in `chat_template_kwargs` separately. For the template settings, this rule applies:
`chat_template_kwargs` takes `enable_thinking`, `preserve_thinking`, and `reasoning_effort` only.
`stream_options` accepts `include_usage` and `include_obfuscation: false`. A null `stream_options` uses the defaults.
A null function `strict` flag has the same effect as an omitted flag.
The thinking budget field is `max_thinking_tokens`.
`thinking_budget_tokens`, `thinking_budget`, and `thinking_token_budget` are aliases.

`docs/SERVER.md` "Supported request options" gives the accepted values and the thinking rules for these fields.
Its "Server defaults" subsection gives the flags that set a default.

The server refuses every unknown request field outside the allow-list of "Lenient request fields" with HTTP 400.
The error names that field. In the strict mode (`--lenient-fields off`), the server refuses every unknown field.
An unknown key inside `chat_template_kwargs` or `stream_options` also returns HTTP 400.
The error names the object and the keys that the object accepts.
The server refuses a field that it cannot apply instead of ignoring it, because the field could change the prompt.
It ignores only the allow-listed fields, which cannot change the tokens.
Other fields that another OpenAI-compatible server accepts can fail here.
The server applies `presence_penalty` and `frequency_penalty` (from `-2` to `2`) and `repetition_penalty`
(from `0.01` to `2`, alias `repeat_penalty`). Two different values for the aliases return HTTP 400. A value outside the range returns HTTP 400.
`docs/SERVER.md` gives the formula. With `response_format`, the penalties change the logits first and the grammar
mask applies after them, so a penalty never lets a token through that the grammar refuses.
Chat Completions accepts `text`, `json_object`, `json_schema` and `triggered_suffix` in `response_format`.
See "Structured output on the adapters" for the fields on `/v1/responses` and `/v1/messages`.
Chat Completions and Responses accept `client_metadata` in both modes. This optional object can hold up to 16 strings.
Each key can have up to 64 UTF-8 bytes. Each value can have up to 4096 UTF-8 bytes.
The server does not put these entries in the prompt, reply or log.

The server ignores `user` at any value (see "Lenient request fields"). With `--lenient-fields off`, the server refuses
`user`, so a client or a proxy must remove it before it sends the request.

### Lenient request fields (`--lenient-fields`, on by default)

Some clients send fields of other servers in every request (for example `user`, `cache_prompt` or `typical_p`).
The server accepts these requests by default: the mode is on.
Start the server with `--lenient-fields off`, or set `CRUCIBLE_LENIENT_FIELDS=0`, to use the strict mode.
In the strict mode, every unknown field returns HTTP 400. The flag wins over the environment variable.
An empty `CRUCIBLE_LENIENT_FIELDS` is the same as no variable: the mode is on.
`./crucible start` has no option for the mode.
Without the user service, run `CRUCIBLE_LENIENT_FIELDS=0 ./crucible start`.
To use the strict mode with the launcher user service, add a systemd drop-in.
Run `systemctl --user edit crucible-server.service` and add these lines:

```ini
[Service]
Environment=CRUCIBLE_LENIENT_FIELDS=0
```

Then run `systemctl --user restart crucible-server.service`.

With the mode on, the server looks only at the top-level fields that it does not know. The mode is an allow-list:
it ignores only the fields below, which cannot change the tokens.

- Ignored at any value, because each one is an account, cache or routing hint:
  - `user` and `safety_identifier`: an end-user ID for the abuse checks of a hosted API.
  - `metadata`: the tags of a stored completion. Crucible stores no completion.
  - `service_tier`: the latency and price tier of a hosted API.
  - `prompt_cache_key`, `prompt_cache_retention`, and `cache_prompt`: cache hints. Crucible finds a cached prefix by itself.
  - `keep_alive`: the time that Ollama keeps a model loaded. Crucible keeps its model loaded.
- Accepted only at the neutral value or `null`, because Crucible cannot apply another value:
  `typical_p` 1, `tfs_z` 1, `mirostat` 0, `dynatemp_range` 0, `xtc_probability` 0,
  `dry_multiplier` 0, `top_n_sigma` -1, `n_probs` 0, `best_of` 1, `logit_bias` `{}`, `options` `{}`, `echo`
  false, `store` false, `suffix` `""`, `modalities` `["text"]`. Another value returns HTTP 400 with the field name.
  The server never changes sampling silently.
- Accepted as a number or `null`, because each one is a setting of a sampler above that is off:
  `mirostat_tau` and `mirostat_eta` (`mirostat`), `dynatemp_exponent`
  (`dynatemp_range`), `xtc_threshold` (`xtc_probability`), `dry_base`, `dry_allowed_length` and
  `dry_penalty_last_n` (`dry_multiplier`).
- `repeat_last_n` must be `null` when the request sets `presence_penalty`, `frequency_penalty` or
  `repetition_penalty` to a value that is not neutral. Another value, also `0` or `-1`, returns HTTP 400 with the
  field name. In OpenAI-compatible, `repeat_last_n` is the window of all its penalties, and that window holds prompt tokens too.
  Crucible applies the penalties with no window, so it cannot apply a window that the client asks for.

Any other unknown field returns HTTP 400 with the field name, as in the strict mode. For example, the output controls
`allowed_token_ids`, `stop_token_ids`, `min_tokens`, `guided_regex`, `guided_json`, `grammar` and `json_schema`
return HTTP 400. `response_format` is a known field, so the mode does not change its checks.
A request never gets a reply with a constraint that the server did not apply.

Known fields keep all their checks. Nested objects (messages, `stream_options`, `chat_template_kwargs`) stay strict.
The ignored fields do not change the prompt or the sampling: the request is the same as without them.
The server log gets one `crucible_lenient` line for each request that had ignored fields. The line holds the field
names, never their values.
The startup log says when the mode is on.
Use `enable_thinking`, `think`, or `thinking.type` for Chat. The types `enabled` and `adaptive` turn thinking on. The type `disabled` turns it off.
`think` accepts a boolean or `"low"`, `"medium"`, or `"high"` (the effort strings enable thinking and set `reasoning_effort`).
When `reasoning_effort`, `reasoning.effort`, or `chat_template_kwargs.reasoning_effort` is set without `enable_thinking` or `thinking.type`, a leaked `think: false` from Open WebUI does not disable thinking.
Only `enabled` accepts `thinking.budget_tokens`. It sets `max_thinking_tokens` to an integer from 1 through 262144.
Chat accepts `think`, `thinking`, and `reasoning` inside `extra_body`. Conflicting values return HTTP 400.
A different name, such as `thinking_mode`, returns HTTP 400.

A history message takes `role`, `content`, and `reasoning_content`.
An assistant message also takes `tool_calls`. A tool message also takes `tool_call_id` and `name`.
A history call can have the `index` of its stream delta, as Open WebUI keeps it.
In `tools`, `parameters`, `description` and `strict` can be `null` or absent. The `parameters` can be `{}`.
`reasoning` is an alias of `reasoning_content`, because LiteLLM, Hermes, and other engines name the field `reasoning`.
Send one of the two, or the same text in both: the prompt is the same as for `reasoning_content` alone.
An empty string or `null` in either field counts as absent, as proxies send `null` for unset fields.
Two different non-empty texts return HTTP 400, because the server cannot know which text the client means.
A value that is not a string, `null`, or empty also returns HTTP 400.
Any other message field that is `null`, `annotations: []` and `tool_calls: []` count as absent, because the OpenAI SDK
writes each field of its message type into a history. The same applies to a `null` field next to the `name` and
`arguments` of a history call, and to a `null` `name` of a tool message.
A message field outside this list that has a value returns HTTP 400 with the message index, the role, and the field names, for example:
`messages[2] (assistant) has unsupported fields: foo. This role accepts: content, reasoning, reasoning_content, role, tool_calls.`

The server can drop thinking that only its default turned on, so do not assume that `reasoning_content` is present.
It does that when no thinking budget is set and the room left for thinking is small.
With a fixed `--thinking-answer-room N`, it can also drop thinking that the request asked for.
Detect a drop with `usage.completion_tokens_details.reasoning_skipped_by`, which is `min_thinking_tokens`.
`docs/SERVER.md`, `--min-thinking-tokens`, gives the threshold, the exact rule, and the ways to turn it off.

## OpenAI Responses API

`POST /v1/responses` takes a Responses body. The server maps it to a chat request, so the prompt, the sampling and
the tokens are the same as for the equal `/v1/chat/completions` request. A CPU test checks that the prompt bytes
and the engine request are equal. The server keeps no state: send the whole conversation in `input` each time.

- `input`: text, or a list of items. A `message` item has the role `user`, `assistant`, `system` or `developer`, with
  text or a list of `input_text` (user, system), `input_image` (user, requires active vision) or `output_text` (assistant)
  parts. A `reasoning` item gives its `reasoning_text` content to the assistant `message` or `function_call` after
  it (`summary` and `encrypted_content` do not reach the prompt). When a `user`, `system` or `developer` item or the
  end of the input comes first, the reasoning is its own assistant turn with empty text, as a reasoning-only chat
  reply is. So the `output` of an `incomplete` response goes back into `input` unchanged. A `function_call` item
  joins the assistant turn before it, unless a reasoning item comes between them. An assistant `message` after a
  `function_call` joins the turn of that call in the same way. The `output` keeps the order in which the model wrote
  text and calls. A `function_call_output` item is
  a tool result. `null` in `type`, `arguments` and `output` means a message, no arguments and an empty result.
  A reasoning item directly before a `function_call_output` returns HTTP 400.
- `instructions` and the `system` and `developer` messages before the first other item become one system message,
  joined with a blank line. A `system` or `developer` message after it returns HTTP 400.
- `max_output_tokens`, `temperature` and `top_p`. A field that the request leaves out gets the server default.
  `top_k`, `min_p`, `seed` and the three penalties are Crucible extensions.
- `tools` (functions and namespaces of functions), `tool_choice` (`auto`, `none`, `required` or a top-level function by name) and
  `parallel_tool_calls`. A function tool with `strict: true` gets the strict call grammar of Chat Completions.
  A function tool with `strict: false` gets no grammar for its schema.
  A function tool without `strict` (or with `null`) gets the strict grammar when the strict checks accept its schema.
  If they do not accept it, the tool gets no grammar for its schema, and the reply's `tools` show `strict: false`. This is the
  OpenAI rule in <https://platform.openai.com/docs/guides/function-calling> ("Strict mode"): "If you omit
  `strict`, the default depends on the API: Responses requests will attempt to normalize your schema into strict mode
  when possible, and will fall back to non-strict, best-effort function calling if the schema cannot be made
  compatible with strict mode." On an engine with no structured output, the tool falls back too.
  Chat Completions keep no schema grammar for a tool without `strict`. The engine compiles
  the grammar after the server checks: a compile refusal stays HTTP 400 and does not fall back. The prompt never
  holds a `strict` flag that the server set (`rust/crucible-server/src/responses_strict.rs`).
- `reasoning.effort` uses the `reasoning_effort` levels of Chat Completions (`none` turns thinking off).
  `reasoning.summary` is accepted and has no effect: the reply gives the reasoning text itself.
- `text.format` type `text`, `json_schema`, `json_object` or `triggered_suffix`. The server applies the same grammar
  as for the chat field `response_format` (see "Structured output on the adapters"). `include` accepts `reasoning.encrypted_content` only,
  and the reply has no encrypted content.
- `text.verbosity`: `medium` or absent only. `low` and `high` return HTTP 400, because they ask for a shorter or a
  longer answer, and the server cannot make that change. The official OpenAI SDK leaves out `text` by default, and
  the API default verbosity is `medium`.
- `client_metadata`: the same limits as in Chat Completions. Unlike `metadata`, it does not appear in the reply.
- Ignored hints: `metadata`, `user`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`,
  `service_tier` and `stream_options`.
- Refused with HTTP 400 that names the field: `previous_response_id`, `conversation`, `prompt`, `store: true` and
  `background: true` (no conversation store), `truncation: auto`, `top_logprobs`, `max_tool_calls`, `response_format`
  (use `text.format`), other tool types (except the Codex default below), items other than the four above
  (for example `item_reference`), and any other field.
- An error about a part of the input names its place and the supported values, for example
  `input[0].type must be message, reasoning, function_call, or function_call_output.` The `param` field holds the
  same place. The error never repeats the value that the client sent.

The reply has `output` items in this order: `reasoning` (with `reasoning_text` content and an empty `summary`),
`message` (`output_text`) and `function_call` items. `status` is `completed`, or `incomplete` with
`incomplete_details.reason` `max_output_tokens` when the token limit ended the reply.
The last unfinished item has status `incomplete`. Earlier items retain status `completed`.
`usage.input_tokens` includes
the cached tokens (`input_tokens_details.cached_tokens`).

A stream (`"stream": true`) sends `response.created` and `response.in_progress`. For each output item it sends
`response.output_item.added`, the content events (`response.content_part.added`, `response.reasoning_text.delta`
or `response.output_text.delta`, their `.done` events and `response.content_part.done`; or
`response.function_call_arguments.delta` and `.done`) and `response.output_item.done`. The stream ends with
`response.completed` or `response.incomplete`, which hold the whole response and its usage. Each event has a
`sequence_number`. A failure after the start ends the stream with an `error` event. Errors before the start use the
OpenAI error object. Request size limits, the API key and the per-client limit apply as on Chat Completions.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8790/v1", api_key="unused")
response = client.responses.create(
    model="crucible",
    instructions="Answer briefly.",
    input="Write a short Fibonacci function.",
    max_output_tokens=256,
)
print(response.output_text)
```

### Codex CLI

`/v1/responses` accepts [namespaces](https://developers.openai.com/api/docs/guides/function-calling#defining-namespaces)
with one or more `function` tools. Each name uses 1 to 64 ASCII letters, digits, underscores or hyphens.
The limit is 128 functions across all groups and top-level tools. A `function_call` returns the bare `name`
and a separate `namespace`, including in streams. Send that item back with a `function_call_output` that uses
the same `call_id`.

Crucible does not search the web. With `tool_choice` set to `auto` (the default) or `none`, it omits
`{"type":"web_search","external_web_access":false}` from the prompt and reply. The `X-Crucible-Adapted`
header and server log report `responses:cached_web_search_omitted`. Other web search requests, `custom`,
`tool_search` and deferred tools return HTTP 400. To stop Codex from requesting search, set
`web_search = "disabled"` in `config.toml`.

Codex CLI 0.179.0 with a custom provider and an unknown model sends only `function` tools, namespaces of
`function` tools and the cached web search. It sends no `apply_patch`, `custom` or `tool_search` tool.
Codex sends the full conversation in each request and no `previous_response_id`.
A `function_call_output` without a `call_id` returns HTTP 400. Codex sends this form only for messages
that a hook or another thread delivers.

## Structured output on the adapters

`/v1/responses` and `/v1/messages` map their answer format field to the chat field `response_format`
(`rust/crucible-server/src/responses_api.rs` `text_format`, `rust/crucible-server/src/anthropic.rs` `output_format`). So the request gets the same
grammar, the same refused JSON Schema keywords and the same limits as the equal chat request. Rust tests check that
the engine constraint and the prompt are equal (`rust/crucible-server`).

| API field | Value | Chat field `response_format` |
|---|---|---|
| Responses `text.format` | absent, `null` or `{"type":"text"}` | absent (no grammar) |
| Responses `text.format` | `{"type":"json_object"}` | `{"type":"json_object"}` |
| Responses `text.format` | `{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}` | Same object |
| Responses `text.format` | `{"type":"json_schema", "name", "schema", "description", "strict"}` | `{"type":"json_schema", "json_schema": {"name", "schema", "description", "strict"}}` |
| Anthropic `output_config.format` | absent or `null` | absent (no grammar) |
| Anthropic `output_config.format` | `{"type":"json_schema", "schema"}` | `{"type":"json_schema", "json_schema": {"schema"}}` |

The Crucible extension `triggered_suffix` permits free text before the first exact marker.
The answer ends with one of the specified labels. Omit tools. Check the completion status before you use the verdict.
See [Free-form findings with a final verdict](SERVER.md#free-form-findings-with-a-final-verdict) for the request and limits.

For JSON formats:

- The server enforces the schema at every value of `strict`: `true`, `false`, `null` or absent. The OpenAI default is
  `false`. The constant `STRICT_DEFAULT` in `rust/crucible-server/src/structured.rs` holds the value that a missing `strict` takes
  (`true`). A Responses reply echoes the format in `text.format`, with `strict` at this value.
- A null `description` or `strict` in `text.format` counts as absent.
- The answer is the JSON text: on `/v1/responses` the `output_text` of the `message` item (and `output_text` in the
  SDK), on `/v1/messages` one `text` block. A stream sends it as `response.output_text.delta` or `text_delta` events.
- With thinking on, the reasoning comes first, then the JSON.
- With tools, the model writes the JSON answer or tool calls, as on Chat Completions with `response_format`.
- An error keeps the API's own shape. On `/v1/responses`, `param` is `text.format`. The message names the place and
  the supported values, never the client's value. A refused schema gets the same message as on Chat Completions.
- An engine without structured output returns HTTP 400 for a JSON format.
- `POST /v1/messages/count_tokens` accepts `output_config.format`. The format adds no prompt text, so the count does
  not change.
- `response_format` on `/v1/responses` returns HTTP 400 (the Responses field is `text.format`).

## Anthropic Messages API

`POST /v1/messages` takes an Anthropic Messages body. The server maps it to a chat request, so the prompt, the
sampling and the tokens are the same as for the equal `/v1/chat/completions` request. A CPU test checks that the
prompt bytes and the engine request are equal. The message, tool and thinking mapping is the table of
`docs/SERVER.md`, "Token count". A query string such as `?beta=true` is accepted.

- Base URL: `http://127.0.0.1:8790` (the SDK adds `/v1/messages`).
- API key: any dummy value. With `--api-key-file`, send the key as `x-api-key` or as a bearer token.
- `max_tokens` is required, as in the Anthropic API.
- Sampling: `temperature`, `top_p` and `top_k`. A field that the request leaves out gets the server default, as on
  Chat Completions. `seed`, `min_p` and the three penalties are Crucible extensions.
- `stop_sequences`: at most four strings. A match gives `stop_reason` `stop_sequence` and the matched string.
- `thinking`: `enabled` turns thinking on and `budget_tokens` is the thinking cap (`max_thinking_tokens`). `disabled`
  turns it off. `adaptive` turns it on with no cap. Without the field, the server default applies.
  For enabled or adaptive thinking, `display: "summarized"` returns the local reasoning text.
  Set `display: "omitted"` to return an empty thinking block instead.
- Tools: custom tools with `input_schema`, `tool_choice`, `tool_use` and `tool_result` blocks. A tool with
  `strict: true` gets the strict call grammar of Chat Completions. A tool without `strict`, or with `strict: false`
  or `null`, gets no grammar for its arguments, as on Chat Completions. On an engine with no structured output, a
  strict tool runs with no grammar, as on Chat Completions. The prompt never holds the `strict` flag.
  The server sets `caller.type` to `direct`. Set `eager_input_streaming: false` on a tool to receive its input in one delta.
  Otherwise, the server uses the `--stream-tool-calls` setting.
  `null` in `caller`, `is_error`, the `content` of a `tool_result`, the `type` and `description` of a tool and
  `disable_parallel_tool_use` counts as absent, as the Python SDK writes it.
- `output_config.format` with `type: "json_schema"` and a `schema`: the answer is one `text` block that holds the
  JSON. It gets the grammar of the chat field `response_format` (see "Structured output on the adapters").
  `output_config.effort` sets the thinking level. The deprecated top-level `output_format` returns HTTP 400.
- Ignored hints: `metadata`, `service_tier`, `cache_control`, `inference_geo`, `speed`, `user_profile_id` and
  `workspace_id`.
- Refused with HTTP 400 that names the field: any other top-level field (for example `container`, `mcp_servers`
  or `context_management`), server tools, and content blocks other than text, image, `tool_use`, `tool_result`,
  thinking and `redacted_thinking` (for example `document` or `search_result`). The message names the block place,
  for example `messages[0].content[0].type`, and the supported types, never the type that the client sent.
  Images require active vision on the server. Hy4.1-flash enables it by default if the tower fits. Muse-Glimmer needs `--vision`.
- `diagnostics` returns HTTP 400. It asks for prompt-cache diagnostic data (`diagnostics.previous_message_id`), and
  the server has none to give. The official Anthropic SDK leaves out `diagnostics` by default.
- An assistant turn with only a `thinking` block (for example a reply that `max_tokens` ended) goes back unchanged.
  The prompt is the same as for the chat history with the reasoning and an empty `content`.

The reply has a `thinking` block (the model's reasoning, with an empty `signature`), a `text` block and `tool_use`
blocks, in that order. Send the blocks back unchanged in the next request. `stop_reason` is `end_turn`,
`max_tokens`, `stop_sequence` or `tool_use`. `usage.input_tokens` leaves out the cached prompt tokens, which are
in `usage.cache_read_input_tokens`. `cache_creation_input_tokens` is always 0.
The first usage snapshot uses the cache count available when the engine opens the request.
Use the totals in `message_delta` instead of adding the two snapshots.

A stream (`"stream": true`) sends `message_start`, `ping`, then for each block `content_block_start`,
`content_block_delta` (`thinking_delta`, `text_delta` or `input_json_delta`) and `content_block_stop`, then
`message_delta` (stop reason and usage) and `message_stop`. The last delta of a thinking block is a `signature_delta`
with an empty signature. A failure after the start ends the stream with an
`error` event. Errors use the Anthropic shape `{"type":"error","error":{"type":...,"message":...}}`.
Request size limits, the API key and the per-client limit apply as on Chat Completions.

```python
import anthropic

client = anthropic.Anthropic(base_url="http://127.0.0.1:8790", api_key="unused")
message = client.messages.create(
    model="crucible",
    max_tokens=256,
    messages=[{"role": "user", "content": "Write a short Fibonacci function."}],
)
print(message.content[-1].text)
```

If the Anthropic Python SDK omits sampling arguments, use `extra_body={"temperature": 0}` for greedy decoding.

## Pi coding agent

Pi can use this endpoint through `models.json`; no provider extension is needed.
Keep your existing providers and add this provider entry:

```json
{
  "providers": {
    "crucible": {
      "baseUrl": "http://127.0.0.1:8790/v1",
      "api": "openai-completions",
      "apiKey": "unused",
      "models": [
        {
          "id": "crucible",
          "name": "Crucible",
          "reasoning": false,
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 8192,
          "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
          "compat": {
            "supportsStore": false,
            "supportsDeveloperRole": false,
            "supportsReasoningEffort": false,
            "supportsLongCacheRetention": false,
            "supportsStrictMode": false,
            "supportsUsageInStreaming": true,
            "supportsFinishReason": true,
            "maxTokensField": "max_completion_tokens"
          }
        }
      ]
    }
  }
}
```

Set `contextWindow` to the server's actual `--ctx` value or less.
Pi compacts the history when a request gets the HTTP 400 text "exceeds the context window".
When the server accepts images, set `"input": ["text", "image"]`.
Hy4.1-flash enables vision by default if the tower fits. Muse-Glimmer needs `--vision`.
Pi then sends images, including images from tool results, as `image_url` parts with base64 `data:` URLs.
This profile keeps reasoning off.
The flags select the system role and disable storage, long cache retention, and reasoning controls.
They keep supported usage and finish-reason processing active.
If Pi sends `"prompt_cache_retention": "24h"`, the default lenient mode ignores it. This hint does not set the cache lifetime.
The dummy key makes the model available in Pi; it is not an authentication secret.

For thinking, make these changes to the model entry:

1. Set `"reasoning": true`.
2. Add `"thinkingLevelMap": {"minimal": "low", "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}`.
3. In `compat`, set `"supportsReasoningEffort": true`.
4. In `compat`, add `"thinkingFormat": "qwen"`.

Pi then sends `reasoning_effort`. The server returns the reasoning in `reasoning_content`.
Pi stores that reasoning and sends it back in later turns, as the chat template expects.
The Rust server test suite (`rust/crucible-server`) tests this profile.

The server keeps conversation state only with `--conversation-cache-mib`.
Pi sends the complete history in each turn. A later turn is fast only when its early tokens do not change.
Keep the system prompt and the tool list the same during a session. See `docs/SESSION_REPLAY.md`.

Open `/model` to reload the model file, then select `crucible/crucible`.
Alternatively, start a session with `pi --model crucible/crucible --thinking off`.
The CPU check runs only the HTTP transport of Pi against a fixture. No agent tool runs.

References: the Pi documentation pages `models.md`, `custom-provider.md`, `configuration.md` and `cli.md`.
The Pi source file `pi-ai/dist/api/openai-completions.js` shows the request flags and the stream handling.

## CPU compatibility checks

Run the offline Rust server and sanitizer suite (no Python or GPU required):

```bash
cargo test --manifest-path rust/Cargo.toml
bash rust/test_sanitized.sh
```

The tests cover text, streams, multiple calls, tool policies, tool results, token limits, stops, usage, models, errors, and cancellation.
They also check Unicode, repeated stop prefixes, Responses and Anthropic Messages adapters, and cross-request native protocol draining.
