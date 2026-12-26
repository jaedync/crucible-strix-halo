# crucible-chat

The chat code of the Python server (`server/`) in Rust, for the unified binary of Pillar 2. The Python server is
the reference: each function gives the same text, the same token IDs and the same error class as its original.
The docs keep the Python names, so you can find the original.

## Parts

| Module | Python original |
| --- | --- |
| `qwen4`, `tiktoken` | `server/qwen4_format.py` (chat encoding with the tiktoken or the HF tokenizer) |
| `inkling2` | Inkling 2 Mini (`inkling2_loop`) effort mapping, tool-call canonicalizer, and streaming output parser |
| `glm5next` | GLM-5.3-Flash (`glm5_next`) model-type detection and multimodal special token IDs |
| `deepseekv41` | DeepSeek-V4.1-Flash (`deepseek-recipe`) prompt renderer, numeric effort mapping, and spaced DSML tool-call parser |
| `template` | the Jinja chat template of a Flash-Next, Qwen4, Hy4-flash, Hy4.1-flash, or Inkling 2 checkpoint (minijinja with pycompat, Python `tojson` and `dictsort`) |
| `content` | `ContentEncoder` (special-token escape and the generated strings) |
| `tools` | `ToolOutput`, `ToolCallStream`, `Qwen4ToolOutput`, `Qwen4ToolParser` (the XML tool-call parsers) |
| `thinking` | `ThinkSplitter`, `think_cap`, `answer_room` |
| `pyjson`, `pystr`, `value` | Python `json`, `repr` and `str` of the values that the server uses |

## Tests

```sh
cd rust
CARGO_TARGET_DIR=~/.cache/pillar2/target cargo test -p crucible-chat
```

- `tests/stream_props.rs`: property tests. Any split of the model text into pieces gives the same parse as one piece.
- `tests/parity.rs`: replays recorded Python calls and compares the results. It needs a corpus
  (`PARITY_CORPUS`), so a plain `cargo test` shows it as ignored. No corpus is in the repository: its files are
  data files, and the leak guard accepts a data file only after a person reviews it.

### Hy4.1-flash

Hy4.1 uses the Hy4 tool parser. Its template accepts `high` and `no_think`.
The server accepts `no_think` as an alias for `off` on Hy4 checkpoints.
For `xhigh` and `max`, the renderer sends `high` to the two-level template and `max` to the original Hy4 template.

To compare five prompts with Python Jinja2, set `CRUCIBLE_TEST_HY41_CHECKPOINT` to a directory with `config.json` and `chat_template.jinja`.
Run this test from `rust/` with Jinja2 on the `python3` path. The test needs no model weights.

```sh
cargo test -p crucible-chat --test hy41 -- --include-ignored
```

## The full parity gate

`parity/run_parity.sh` records the Python code while `server/tests` runs (`parity/record_plugin.py`), adds
the real-tokenizer prompts, the Qwen4 eval set and seeded fuzz sessions (`parity/build_corpus.py`), then runs
`tests/parity.rs` on the result. It fails when one case differs or when fewer than `PARITY_MIN_CASES` cases ran.
Before the replay, `parity/digest.py` checks the canonical unit count and SHA-256 of the corpus against the values
in `run_parity.sh`, so a smaller or changed corpus fails. After a reviewed change of `server/tests` or of the
generator, run with `PARITY_EXPECT=0`, check the new corpus, and set the new values.

```sh
PARITY_OUT=~/.cache/pillar2/parity PARITY_PYTHON=<python with tokenizers, tiktoken, jinja2, pytest-xdist> \
  PARITY_QWEN4=<qwen4 checkpoint> PARITY_FLASHNEXT=<flash-next checkpoint> PARITY_EVALSET=<eval set folder> \
  CARGO_TARGET_DIR=~/.cache/pillar2/target rust/crucible-chat/parity/run_parity.sh
```

`parity/make_small_corpus.py FULL_DIR OUT_DIR` takes a few cases of each kind from a full corpus, for a quick replay.

## Known differences from Python

- Text offsets are byte offsets (Python: character offsets). The parity test converts them.
- A lone surrogate in JSON text becomes U+FFFD, with a taint flag that keeps the Python failure result of the
  value check. Object keys with a lone surrogate are compared by their code points, as Python compares them. The `Qwen4ToolParser` output for an escaped lone surrogate can differ from Python.
- In a template, an integer outside the i128 range becomes a float, and `~` prints `none` and `true` (Python:
  `None` and `True`). No shipped template uses these.
- `ToolError::Escape` stands for the `AttributeError` and `KeyError` that Python does not catch. The request
  check of the server keeps out the schemas that cause them.
- JSON text deeper than 900 levels is not parsed. Python 3.14 parses about 52000 levels (a C stack check), and
  for those depths its value then fails the 64-level check of `json_value`. The tool parsers give that same
  failure for any depth above 900. Above about 52000 levels Python treats the text as not JSON, so the result can
  differ there. Deep text that is not valid JSON stays raw text, as in Python. The detector (`Qwen4ToolParser`)
  keeps the raw text of such a value, and the Qwen4 encoder does not map it for history arguments (the server's
  history check refuses that request first).
- `py_repr` escapes only the C0 and C1 control characters. Python also escapes the other characters that are
  not printable (for example U+00A0, U+200B and U+2028). Only error messages and a template that calls `repr` show it.
- A lone surrogate in the tool arguments of a history message gives a `ValueError` in the Qwen4 encoder. Python
  renders it. The server refuses such a request before the encoder.
- `reorder_tool_results` does not add the `tool` and `name` fields to the messages that it moves. The rendered
  text is the same.

## Limits for a caller

- The value functions recurse once for each nesting level (`to_jinja`, `from_jinja`, the JSON writer,
  `whole_numbers`, `py_eq`). A value of 900 levels needs more than 2 MB of stack in a debug build. Run this code
  on a thread with a stack of 8 MB or more, or refuse request JSON deeper than 64 levels first.
- Token counts are `i64`. `think_cap` and `skips_thinking` do not overflow, but a value outside `i64` (which Python
  takes) is not possible.
