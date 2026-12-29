# Connect an OpenAI-compatible or Anthropic-compatible agent

Crucible serves OpenAI Chat Completions (`POST /v1/chat/completions`), OpenAI Responses (`POST /v1/responses`), and Anthropic Messages (`POST /v1/messages`) on one chat backend.
The official OpenAI SDK, the official Anthropic SDK, and the Pi AI transport pass CPU compatibility tests.
Start the server first (see [the server guide](SERVER.md)).

## Connection settings

- **Base URL:** Use `http://127.0.0.1:8790/v1` for OpenAI Chat and Responses clients.
  Use `http://127.0.0.1:8790` for the Anthropic SDK, which appends `/v1/messages`.
- **Model ID:** Call `GET /v1/models` for loaded model IDs and active mode suffixes.
  Bundled defaults are `qwen4-35b-a3b`, `qwen4-27b`, `qwen3.8-flash-next`, `glm-5.3-flash`, `inkling2-mini`, `deepseek-v4.1-flash`, `nemochonk-nano-95b-a7b-preview`, `muse-glimmer-1.5-30b`, and `Hy4.1-flash`.
  Unrecognized checkpoints default to `crucible`.
  Override the base ID with `--model-id`; without it, `"model": "crucible"` also works.
- **API key:** Send any placeholder (such as `unused`) on loopback or unkeyed LAN binds.
  Create a key with `./crucible api-key`, and toggle it with `./crucible setup --api-key` or `--no-api-key`.
  With `--api-key-file`, send `Authorization: Bearer` or `x-api-key` on every route except `/health` (see [Remote access](REMOTE_ACCESS.md)).
- **Vision input:** Send base64 `data:` URLs (`image_url` or `input_image`) or Anthropic base64 `image` blocks.
  Qwen4, Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, NemoChonk, and Hy4.1-flash enable vision automatically when the tower fits.
  Muse-Glimmer requires `--vision`, Inkling-2-Mini is text-only, and `--no-vision` frees RAM (see [Image input](SERVER.md#image-input)).
- **Utility routes:** `GET /health` returns server status and counts (HTTP 503 when stopped).
  `POST /v1/messages/count_tokens`, `POST /tokenize` (`/v1/tokenize`), and `POST /apply-template` run on CPU (see [the server guide](SERVER.md)).

From another machine, open a foreground SSH tunnel and stop it with Ctrl-C:

```bash
ssh -N -L 8790:127.0.0.1:8790 <gpu-host>
```

## Official OpenAI SDK and curl

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8790/v1", api_key="unused")
response = client.chat.completions.create(
    model="crucible",
    messages=[{"role": "user", "content": "Write a short Fibonacci function."}],
    max_completion_tokens=256,
    temperature=0,
)
print(response.choices[0].message.content)
```

Test the endpoint with `curl`:

```bash
curl -sS http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"max_tokens":32}'
```

- **Streaming:** Pass `stream=True` and `stream_options={"include_usage": True}`.
  Read `choice.delta.content` and `choice.delta.tool_calls`.
  The final usage chunk has empty `choices`; earlier chunks carry `usage: null`.
- **Roles:** Consecutive and mid-conversation `system` and `developer` messages work in `/v1/chat/completions` and `/v1/responses`.
- **Function calls:** Supply `tools`, `tool_choice` (`auto`, `none`, `required`, or a named function), and `parallel_tool_calls`.
  Execute calls in the client and return results by `tool_call_id`.
  Grammar-constrained calls (`strict: true`, `tool_choice: "required"`, or a named function) stream incrementally unless `--stream-tool-calls off` is set.
  Unconstrained calls emit whole after the call closes (see [Tool calls](SERVER.md#tool-calls)).

## Speed numbers (`timings`)

Chat and completion replies include a `timings` object with prompt and decode rates.
When `n` is 1, `timings` sits on the reply body or final stream chunk (usage chunk when requested, else `finish_reason` chunk).
When `n` is above 1, each choice carries its own `timings` object on the choice or its last stream chunk.

| Field | Meaning |
|---|---|
| `cache_n`, `prompt_n` | Cached prompt tokens and newly prefilled prompt tokens |
| `prompt_ms` | Server time from submit to the first generated token, including queue wait |
| `predicted_n` | Generated tokens for this choice (equals `usage.completion_tokens` when `n` is 1; with `n > 1`, `usage.completion_tokens` sums all choices) |
| `predicted_ms` | Time from the first generated token to the end of the reply |
| `prompt_per_token_ms`, `prompt_per_second`, `predicted_per_token_ms`, `predicted_per_second` | Prompt and decode rates (`0` when count or time is `0`) |
| `draft_n`, `draft_n_accepted`, `draft_rounds` | Proposed drafts, accepted drafts, and verification rounds (included only when at least one verification round runs) |

## Limits, sampling, and thinking

- **Token limits and choices:** Send `max_tokens` or `max_completion_tokens`, not both; omitted or `null` uses the [Server defaults](SERVER.md#server-defaults).
  Chat and `/v1/completions` accept `n` up to `min(--streams, 16)`; Responses and Messages return one choice.
  Chat treats `null` as omitted for limits, `n`, `stream`, `parallel_tool_calls`, `stream_options`, and tool `strict`.
- **Stop sequences:** OpenAI `stop` takes up to 4 strings (`1..4096` UTF-8 bytes each); Anthropic `stop_sequences` takes up to `64`.
  Visible output omits matched text; `usage` counts tokens through the matched token.
- **Request body limit:** Default is 256 MiB with vision (`--max-body-mib 1..1024`) and 16 MiB text-only (`1..64`).
- **Sampling and penalties:** All APIs accept `temperature` (`0` greedy), `top_k`, `top_p`, `min_p`, `seed`, `presence_penalty` (`-2..2`), `frequency_penalty` (`-2..2`), and `repetition_penalty` (`0.01..2`, alias `repeat_penalty`).
  `null` uses [Server defaults](SERVER.md#server-defaults); `extra_body` accepts sampling and thinking fields.
- **Thinking and budgets:** Control thinking with `enable_thinking`, `think`, `thinking.type` (`enabled`, `adaptive`, `disabled`), `reasoning_effort` (`none` off), or `reasoning.effort`.
  Only `thinking.type: "enabled"` accepts `thinking.budget_tokens` (`1..262144`).
  Cap thinking with `max_thinking_tokens` (aliases `thinking_budget_tokens`, `thinking_budget`, `thinking_token_budget`).
  `chat_template_kwargs` accepts `enable_thinking`, `preserve_thinking`, `reasoning_effort`, and those four budget fields.
  Explicit effort overrides a leaked `think: false`; low output room skips default-on thinking (`reasoning_skipped_by: "min_thinking_tokens"`; see [Thinking guards](THINKING_GUARDS.md)).
- **History and metadata:** Messages accept `role`, `content`, `reasoning_content` (alias `reasoning`), `tool_calls`, `tool_call_id`, and `name`.
  Null fields, `annotations: []`, and `tool_calls: []` count as absent; unknown message fields return HTTP 400.
  `stream_options` accepts `include_usage` and `include_obfuscation: false`.
  Chat and Responses accept `client_metadata` (up to 16 strings; 64-byte keys, 4096-byte values), excluded from prompts, replies, and logs.

| HTTP status | Cause |
|---|---|
| `400` | Unsupported field, unsupported model `logprobs` or `top_logprobs`, out-of-range value, refused schema, any `Transfer-Encoding` header, bare CR, obs-fold, malformed header lines, or image sent to a text-only server |
| `401` | Missing or invalid key when `--api-key-file` is active |
| `404` | Unknown model ID |
| `411` | Missing, duplicate, or non-ASCII `Content-Length` header |
| `413` | Request body above the configured limit |
| `415` | `Content-Type` header is not `application/json` |
| `429` | Client address above `--max-requests-per-client` (off by default) |
| `503` | Full queue, failed engine, upload byte budget reached, or client grammar that permits no next token |

### Lenient request fields (`--lenient-fields`, on by default)

By default, the server ignores an allow-list of top-level fields from other servers that cannot change output tokens.
Other unknown fields and unknown nested keys (`messages`, `stream_options`, `chat_template_kwargs`) return HTTP 400.
Requests with ignored fields write one `crucible_lenient` log line containing field names only.

| Category | Fields |
|---|---|
| Ignored at any value | `user`, `safety_identifier`, `metadata`, `service_tier`, `prompt_cache_key`, `prompt_cache_retention`, `cache_prompt`, `keep_alive` |
| Neutral value or `null` only | `typical_p` (`1`), `tfs_z` (`1`), `best_of` (`1`), `mirostat` (`0`), `dynatemp_range` (`0`), `xtc_probability` (`0`), `dry_multiplier` (`0`), `n_probs` (`0`), `top_n_sigma` (`-1`), `logit_bias` (`{}`), `options` (`{}`), `echo` (`false`), `store` (`false`), `suffix` (`""`), `modalities` (`["text"]`) |
| Number or `null` (inactive samplers) | `mirostat_tau`, `mirostat_eta`, `dynatemp_exponent`, `xtc_threshold`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n` |
| Penalty window (`repeat_last_n`) | Must be `null` when any penalty is non-neutral; other values (including `0` and `-1`) return HTTP 400 |
| Always refused (HTTP 400) | Output controls: `allowed_token_ids`, `stop_token_ids`, `min_tokens`, `guided_regex`, `guided_json`, `guided_choice`, `guided_grammar`, `grammar`, `json_schema`, `structured_outputs`, `bad_words`, `n_predict`, `functions`, `function_call`, `samplers`, `prediction`, `audio`, `web_search_options` |

To refuse every unknown field, pass `--lenient-fields off` or set `CRUCIBLE_LENIENT_FIELDS=0`.
The flag overrides the environment variable.
`./crucible start` has no flag for this mode.
Run `CRUCIBLE_LENIENT_FIELDS=0 ./crucible start` for manual starts.
For the user service, run `systemctl --user edit crucible-server.service`, add this drop-in, and restart:

```ini
[Service]
Environment=CRUCIBLE_LENIENT_FIELDS=0
```

## Structured output and grammar limits

Chat Completions accepts `response_format` types `text`, `json_object`, `json_schema`, and `triggered_suffix`.
`/v1/responses` (`text.format`) and `/v1/messages` (`output_config.format`) map to `response_format` (`rust/crucible-server/src/responses_api.rs`, `rust/crucible-server/src/anthropic.rs`) and share one grammar engine.

| Family group | Structured output (`response_format`) | `strict: true` tool grammar | `logprobs` / `top_logprobs` |
|---|---|---|---|
| Qwen4, Flash-Next, NemoChonk, DeepSeek-V4.1, Hy4.1-flash | Supported | Enforced | Supported |
| GLM-5.3-Flash, Inkling-2-Mini, Muse-Glimmer | HTTP 400 (`constraint_unsupported`) | Silent non-strict fallback | HTTP 400 (unsupported by model) |

| API field | Value | Chat `response_format` |
|---|---|---|
| Responses `text.format` | absent, `null`, or `{"type":"text"}` | absent (no grammar) |
| Responses `text.format` | `{"type":"json_object"}` | `{"type":"json_object"}` |
| Responses `text.format` | `{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}` | Same object |
| Responses `text.format` | `{"type":"json_schema","name","schema","description","strict"}` | `{"type":"json_schema","json_schema":{"name","schema","description","strict"}}` |
| Anthropic `output_config.format` | absent or `null` | absent (no grammar) |
| Anthropic `output_config.format` | `{"type":"json_schema","schema"}` | `{"type":"json_schema","json_schema":{"schema"}}` |

- `triggered_suffix` allows free text before the trigger and finishes with one listed label (omit tools; see [Free-form findings with a final verdict](SERVER.md#free-form-findings-with-a-final-verdict)).
- JSON formats enforce the schema for every `strict` value (`STRICT_DEFAULT` in `rust/crucible-server/src/structured.rs` is `true`, echoed on `/v1/responses`).
  Penalties apply before the grammar mask, and reasoning appears before JSON when thinking is on.
- `pattern` matches the whole string with ECMAScript classes (`\d` and `\w` are ASCII only; `(?i)` folds ASCII letters only).
  Lookarounds, atomic groups, non-leading group flags, stacked quantifiers, raw `{`, and misplaced `^` or `$` return `constraint_keyword`.
- Strict tag-based parameters support raw-string `minLength`, `maxLength`, `pattern`, built-in `format`, and `anyOf`.
  Strict tool schemas also support root `anyOf` object unions across Qwen, Hy4, DeepSeek-V4.1, and NemoChonk.
  Canonical `allOf` and disjoint `oneOf` lower in `rust/crucible-server/src/structured/canonicalize.rs` within the `1 MiB` cumulative `MAX_SPEC_BYTES` cap.
- Six grammar rules are stricter than JSON Schema (`rust/crucible-server/src/structured/schema_exact.rs`).
  Objects with `properties` disallow extra keys unless `additionalProperties` allows them, and `pattern` matches full strings.
  Built-in `format` is an assertion, and some `format` grammars accept a valid subset only.
  Strings with `minLength` or `maxLength` exclude escape sequences, and bounded numbers follow the bound grid.

| Grammar error (HTTP 400) | Meaning |
|---|---|
| `constraint_unsupported` | Engine plugin does not support structured output grammars |
| `constraint_keyword` | Unsupported schema keyword, 64-bit integer overflow, or unsupported `pattern` syntax |
| `constraint_impossible` | Schema that no JSON document can match |
| `constraint_empty_branch` | Unsatisfiable branch inside an otherwise valid schema |
| `constraint_range` | Numeric bounds where every valid value exceeds 6 decimal places |
| `constraint_limit` | Schema exceeds grammar node, step, or pattern size limits |
| `constraint_depth` | Schema nesting exceeds the maximum depth (`64`) |
| Compile timeout | Grammar compilation exceeded 5 seconds |

## OpenAI Responses API

`POST /v1/responses` converts a stateless Responses body onto the chat backend so prompts and tokens match `/v1/chat/completions`.
Send the full conversation in `input` on every turn.

- **`input`:** Accepts text or `message` (`user`, `assistant`, `system`, `developer` with `input_text`, `input_image`, `output_text`), `reasoning`, `function_call`, and `function_call_output` items.
  `reasoning_text` attaches to the next assistant message or `function_call`, or becomes a reasoning-only turn; `summary` and `encrypted_content` stay out of the prompt.
  A `reasoning` item with non-empty `reasoning_text` directly before `function_call_output` returns HTTP 400 (put reasoning before `function_call`).
  Empty or summary-only reasoning items add no pending text.
- **`instructions`:** Merges with leading `system` and `developer` messages; consecutive and mid-conversation `system` and `developer` messages stay valid.
- **Sampling and tools:** Accepts `max_output_tokens`, `temperature`, `top_p`, `tools` (functions, namespaces, and `defer_loading`), `tool_choice`, and `parallel_tool_calls`.
  `tool_choice` supports `allowed_tools` (`auto` or `required`); extensions add `top_k`, `min_p`, `seed`, and penalties.
  Omitted or `null` `strict` normalizes to strict grammar when compatible and falls back to `strict: false` (`rust/crucible-server/src/responses_strict.rs`); compile errors return HTTP 400.
- **Reasoning and format:** `reasoning.effort` matches Chat levels (`none` turns thinking off); `reasoning.summary` has no effect.
  `text.format` maps to `response_format`; `text.verbosity` accepts `low`, `medium`, and `high`; `include` accepts `reasoning.encrypted_content` only.
- **Ignored hints:** `metadata`, `user`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `service_tier`, and `stream_options`.
- **Refused (HTTP 400):** `previous_response_id`, `conversation`, `prompt`, `store: true`, `background: true`, `truncation: "auto"`, `top_logprobs` other than `0` (or `null`), and `max_tool_calls`.
  `response_format` (use `text.format`), unsupported items or tools, and unknown fields also return HTTP 400.

Output items return in order (`reasoning`, `message`, `function_call`) with `status` `completed` or `incomplete` (`max_output_tokens`).
`usage.input_tokens` includes `input_tokens_details.cached_tokens`.
Streams emit sequenced `response.created`, `response.in_progress`, `response.output_item.*`, `response.content_part.*`, `response.reasoning_text.*`, `response.output_text.*`, `response.function_call_arguments.*`, and `response.completed` or `response.incomplete` events.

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

`/v1/responses` accepts function [namespaces](https://developers.openai.com/api/docs/guides/function-calling#defining-namespaces) with 1 to 64 ASCII letters, digits, underscores, or hyphens, and up to `256` non-strict functions (`128`-byte dotted names `[A-Za-z0-9_.-]`).
Each `function_call` returns bare `name` and separate `namespace`; reply in `function_call_output` with the matching `call_id` (required).

Crucible does not search the web.
With `tool_choice` `auto` or `none`, Crucible omits `{"type":"web_search","external_web_access":false}` and reports `responses:cached_web_search_omitted` in `X-Crucible-Adapted` and the server log.
Other web search tools, `custom`, and `tool_search` return HTTP 400. Function tools with `defer_loading` are accepted.
Set `web_search = "disabled"` in Codex `config.toml` to disable web search requests.

## Anthropic Messages API

`POST /v1/messages` maps an Anthropic Messages body onto the same chat backend.
Query strings such as `?beta=true` work (see [the server guide](SERVER.md) for the field table).

- **Endpoint and auth:** Base URL `http://127.0.0.1:8790`.
  Send any dummy key or the `--api-key-file` secret in `x-api-key` or `Authorization: Bearer`.
- **Generation options:** `max_tokens` is required.
  Accepts `temperature`, `top_p`, `top_k`, `stop_sequences` (up to `64` strings), `"system": null` (treated as absent), and extensions `seed`, `min_p`, and penalties.
- **Thinking:** Supports `enabled` (with `budget_tokens`), `adaptive`, and `disabled`.
  `display: "summarized"` returns reasoning text; `display: "omitted"` returns an empty thinking block.
- **Tools:** Custom tools with `input_schema`, `tool_choice`, `tool_use`, `tool_result` (with `tool_reference`), and `allowed_callers` containing `"direct"`.
  Call grammars activate for `strict: true` tools, `tool_choice: "any"`, a named `tool`, `output_config.format` with `tools`, or any `tools` on NemoChonk (`caller.type` is `direct`).
  Set `eager_input_streaming: false` on a tool to receive arguments in one delta.
  Tools with `defer_loading: true` stay callable.
- **Context management:** `context_management` applies zero edits; remove old turns in the client.
- **Structured output and effort:** `output_config.format` (`json_schema`) maps to `response_format`; `output_config.effort` forwards all eight effort words directly to `reasoning_effort` (see [per-family effort ladders](SERVER.md#supported-request-options)).
  Top-level `output_format` returns HTTP 400.
- **Ignored hints:** `metadata`, `service_tier`, `cache_control`, `inference_geo`, `speed`, `user_profile_id`, and `workspace_id`.
- **Refused (HTTP 400):** `diagnostics`, `container`, `mcp_servers`, `frequency`, server tools, and message blocks other than `text`, `image`, `tool_use`, `tool_result`, `thinking`, and `redacted_thinking`.

Replies return `thinking` (empty `signature`), `text`, and `tool_use` blocks in order.
`usage.input_tokens` excludes `usage.cache_read_input_tokens`, and `cache_creation_input_tokens` is `0`; read final totals from `message_delta`.
Streams emit `message_start`, `ping`, `content_block_start`, `content_block_delta` (`thinking_delta`, `signature_delta`, `text_delta`, `input_json_delta`), `content_block_stop`, `message_delta`, and `message_stop`.
Errors use `{"type":"error","error":{"type":...,"message":...}}`.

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

For greedy decoding with the Anthropic Python SDK, pass `extra_body={"temperature": 0}`.

### Claude Code

Point Claude Code at `http://127.0.0.1:8790` with `ANTHROPIC_BASE_URL` and any placeholder key (or your `--api-key-file` secret):

```sh
export ANTHROPIC_BASE_URL="http://127.0.0.1:8790"
export ANTHROPIC_API_KEY="unused"
claude --model qwen4-35b-a3b
```

Replace `qwen4-35b-a3b` with any model ID from `GET /v1/models` (or `crucible`).
Set `ENABLE_TOOL_SEARCH=false` to keep the tool list constant for prefix reuse.

## Pi coding agent

Add this `crucible` provider entry to `models.json` (no extension is needed):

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

- Set `contextWindow` to the server's `--ctx` value or less.
  Pi compacts history when a request returns `"exceeds the context window"`.
- For vision-enabled servers, set `"input": ["text", "image"]`.
- Keep the system prompt and tool list constant across turns for prefix reuse (see [Conversation cache](CONVERSATION_CACHE.md) and [Session replay](SESSION_REPLAY.md)).
- Reload with `/model` and select `crucible/crucible`, or run `pi --model crucible/crucible --thinking off`.

To enable thinking in Pi, update the model entry:

1. Set `"reasoning": true`.
2. Add `"thinkingLevelMap": {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh"}`. Use `"high": "high"` for families that separate `high` from `xhigh`. Mapping `"high": "xhigh"` raises effort on Muse-Glimmer (`256` to `512`), Qwen4 (`high` to `xhigh`), and Inkling-2-Mini (`0.9` to `0.99`). It also raises effort from `high` to `max` on NemoChonk and GLM-5.3-Flash.
3. Set `compat.supportsReasoningEffort` to `true`.
4. Set `compat.thinkingFormat` to `"qwen"`.

## CPU compatibility checks

The offline Rust server and sanitizer suites test chat, streaming, tools, stops, usage, errors, Responses, Messages, and the Pi transport with no GPU.
Both `cargo test --manifest-path rust/Cargo.toml` and `rust/test_sanitized.sh` require `python3`.
`rust/crucible-ffi/build.rs` runs `python3` to patch vendored xgrammar, and `rust/test_sanitized.sh` runs `python3` to select test binaries.
See [the server guide](SERVER.md) for the test commands.
