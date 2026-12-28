# crucible-chat

Chat templates, tokenizers, thinking splitters, and tool-call parsers for `crucible-server`.
Parent: [rust/README.md](../README.md).

This crate replaces the retired Python server chat layer.
It keeps compatible text, token IDs, and error classes.

## Parts

| Module | Role |
| --- | --- |
| `qwen4`, `tiktoken`, `tokenizer` | Qwen 4 segment chat encoder, tiktoken BPE reader, and `SegmentTokenizer` / `HfPair` backends |
| `template` | Jinja chat templates (`minijinja` with `pycompat`, Python `tojson`, and `dictsort`) for Flash Next, Qwen 4, Hy4-flash, Hy4.1-flash, Inkling 2, GLM 5.3 Flash, and Muse-Glimmer |
| `deepseekv41` | DeepSeek V4.1 (`deepseek_v41`) prompt renderer, numeric effort mapping, boundary tokenizer, and spaced DSML tool-call parser |
| `glm5next` | GLM 5.3 Flash (`glm5_next`) model-type detection, multimodal special token IDs, and streaming `<think>` and `<tool_call>` parser |
| `inkling2` | Inkling-2-Mini (`inkling2_loop`) effort mapping, tool-call canonicalizer, and streaming output parser |
| `muse_glimmer` | Muse-Glimmer (`muse_glimmer`) recipient framing, effort mapping, multimodal special tokens, and ATEM XML tool-call parser |
| `nemochonk` | NemoChonk Nano Preview v15 Tekken BPE tokenizer, control-ID prompt builder, and streaming output parser |
| `content` | `ContentEncoder` special-token escaping and generated-token alignment |
| `reply_marks` | `ReplyMemory` digest cache that restores assistant reply markers for KV reuse |
| `tools` | Tool-call schema validation, framing, and streaming parsers (`ToolOutput`, `ToolCallStream`, `Qwen4ToolOutput`, `Qwen4ToolParser`, `hy4`) |
| `thinking` | `ThinkSplitter`, `think_cap`, `skips_thinking`, and `answer_room` |
| `pyjson`, `pystr`, `surrogates`, `value` | Python-compatible JSON, string whitespace and slicing, lone-surrogate stand-ins, and `Value` / `Dict` types |

## Tests

Run the unit and property tests from the repository root:

```sh
cargo test --manifest-path rust/Cargo.toml -p crucible-chat
```

- `tests/stream_props.rs`: Property tests checking that arbitrary chunk splits give the same parse as one piece.
- `tests/parity.rs`: Replays an external recorded parity corpus (`PARITY_CORPUS`). Plain `cargo test` skips it because the repository holds no corpus files.

### Hy4.1-flash

Hy4.1-flash uses the Hy4 tool parser, and its template accepts `high` and `no_think`.
The server accepts `no_think` as an alias for `off` on Hy4 checkpoints.
For `xhigh` and `max`, the renderer sends `high` to the two-level template and `max` to the three-level Hy4 template.

To compare five prompts against Python Jinja2, set `CRUCIBLE_TEST_HY41_CHECKPOINT` to a directory with `config.json` and `chat_template.jinja`.
Run this test from `rust/` with Jinja2 installed on `python3`.
The test needs no model weights:

```sh
cargo test -p crucible-chat --test hy41 -- --include-ignored
```

## Known differences from Python

- `content.rs` tracks byte offsets instead of character offsets.
- In `pyjson.rs`, lone surrogates either fail or become `U+FFFD` with a taint flag when `replace_surrogates` is `true`. Request parsing uses per-thread stand-in code points (`surrogates.rs`) so error formatting and key comparison stay consistent. `Qwen4ToolParser` output for an escaped lone surrogate can differ from Python.
- In `template.rs`, an integer outside `i128` / `u128` becomes a float, and `~` formats `none` and `true` in lowercase. No shipped template uses either behavior.
- `ToolError::Escape` maps uncaught Python `AttributeError` and `KeyError` cases. Server request validation rejects schemas that trigger them.
- `pyjson::loads` limits nesting to `900` levels, and tool argument checks enforce a `64`-level limit. Invalid deeply nested text stays raw text.
- `py_repr` escapes only C0 and C1 control characters (`0x00`..`0x1F` and `0x7F`..`0x9F`). Other non-printable characters stay unescaped.
- A lone surrogate in Qwen 4 history tool arguments returns `Error::Value`. Server request validation rejects such requests first.
- `reorder_tool_results` moves tool result messages without adding `tool` or `name` fields. The rendered prompt text is identical.

## Limits for a caller

- Recursive value helpers (`to_jinja`, `from_jinja`, `pyjson`, `whole_numbers`, `py_eq`) recurse once per nesting level. A `900`-level value uses more than `2 MB` of stack in debug builds. Run callers on a thread with at least `8 MB` of stack, or reject request JSON deeper than `64` levels first.
- Token counts in `thinking.rs` use `i64`. `answer_room` and `skips_thinking` use `i128` intermediate math, while `think_cap` calls `answer_room` and uses `saturating_sub` on `i64`.
