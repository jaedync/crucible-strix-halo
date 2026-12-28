# Agent conversation fixtures

Parent: [bench/suite/README.md](../README.md).

These fixtures test multi-turn cache performance with scripted user, assistant, and tool messages.
They are not model-generated chats or quality benchmarks.
Each case has three turns near 4K, 16K, and 30K final tokens (+1,500 tokens per turn).
Whole code records stay intact, so token counts stay close to the target rather than exact.

## Fixture files

Each scenario folder (`4k/`, `16k/`, `30k/`) stores three turns built through the checkpoint's Jinja template with `enable_thinking=False`:

- `turn-N.json`: raw messages, tool definitions, and thinking setting.
- `turn-N.ids.txt`: complete prompt token IDs.
- `manifest.json`: SHA-256 hashes, token counts, and common prefix lengths.
- `cache_prefix_tokens`: stable boundary before the assistant generation suffix, computed with `add_generation_prompt=False` and checked as an exact prefix of the full request.

The Rust HTTP chat API accepts `tool` messages when assistant tool calls include `id` and tool messages include `tool_call_id`.
These fixture JSON files omit both IDs, so the HTTP API rejects them. Send these token IDs through the direct engine serve protocol instead.

## Direct serve protocol

Each request uses the JSON-lines serve protocol:

```json
{"ids":[1,2,3],"max_tokens":1,"spec":0,"stop_ids":[],"cache_prefix_tokens":2,"cache_control":"auto"}
```

- `auto`: reuse matching cached prefixes and update cache state.
- `bypass`: run uncached for baseline comparisons.
- `refresh`: write a fresh cache entry without reusing an earlier one.

Current engine serve parsers accept and validate `cache_control` and `cache_prefix_tokens`.
For older engine builds without those fields, run `bench/suite/run.py serve` with `--legacy-protocol --cache-control bypass`.
Later turns use fixed assistant replies rather than timed output IDs.
The runner records actual cached tokens and misses; template, thinking, or tool changes alter the prefix boundary.

## Regenerate fixtures

Regenerate on CPU after loading `tools/work_paths.sh` (see [bench/suite/README.md](../README.md)):

```bash
$WORK_REFENV_PYTHON bench/suite/conversation_generate.py "$CKPT"
```
