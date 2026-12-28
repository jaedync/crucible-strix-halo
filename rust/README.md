# Rust crates

This Rust workspace builds the unified zero-Python `crucible` binary and HTTP server.
Parents: [docs/README.md](../docs/README.md) · [README.md](../README.md).

## Crates

| Crate | Role |
| --- | --- |
| [`crucible-server/`](crucible-server/README.md) | Unified zero-Python HTTP server and CLI (`build/crucible`), loading all eight per-family plugins (`libcrucible_deepseekv41.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_hy4flash.so`, `libcrucible_inkling2.so`, `libcrucible_muse_glimmer.so`, `libcrucible_nemochonk.so`, `libcrucible_qwen4.so`) via `crucible_plugin_v1` |
| [`crucible-ffi/`](crucible-ffi/README.md) | Safe Rust wrappers over `engine/ffi/crucible_c_api.h` and dynamic `crucible_plugin_v1` loader; builds the CPU fake engine and host test plugins under default features |
| [`crucible-chat/`](crucible-chat/README.md) | Chat templates, tokenizers, thinking splitters, and tool-call parsers across DeepSeek V4.1, Flash Next, GLM 5.3, Hy4.1-flash, Inkling 2, Muse-Glimmer, NemoChonk, and Qwen 4 |
| [`crucible-gen/`](crucible-gen/README.md) | Greedy generation smoke binary linked statically with `libcrucible_engine.a` |

## NemoChonk Nano Preview

`crucible serve nemochonk` selects `mistralai/NemoChonk-Nano-95B-A7B-Preview` at revision `9cd610c3f4de49ebdaed5ca745acee74757713d6`, or accepts a local checkpoint directory.
Before loading, the server checks `params.json`, `tekken.json`, `consolidated.safetensors.index.json`, the four shard sizes, and the four safetensors headers.
This check does not hash weight payloads.

- **Streams and context:** Supports `1` to `16` batch slots (`--streams`) and up to `1,048,576` positions. Defaults are `8` slots on 128 GB UMA, `4` on 96 GB, and `2` on smaller hosts.
- **Prefill and vision:** Uses `64`-token unified paged KV and negotiates prompt passes on a `16`-row grid. Exact mode runs `256`-row prompt passes. Default non-exact builds (`NEMOCHONK_PREFILL_16K=ON`) run up to `16,384`-row prompt passes (capped at `2,048` rows per interleaved multi-slot chunk). Vision loads automatically when it fits in UMA memory; pass `--no-vision` to disable it.
- **Cache and lookup defaults:** Conversation cache defaults to `2,048 MiB` when you omit `--conversation-cache-mib`. Disk state (`--state-dir`) and prompt lookup (`--lookup 0`) default off on direct `crucible serve`.
- **Reasoning and thinking budgets:** Set `reasoning_effort` to `low`, `high` (default), or `max`. If you omit `reasoning_effort`, `enable_thinking: false` selects `low`. Set thinking budgets with `max_thinking_tokens` per request or `--max-thinking-tokens` at startup.
- **Speculative decoding:** Multi-stream servers default to `spec: 3`; `--streams 1` defaults greedy requests to `spec: 5` and sampled requests to `spec: 3`. Requests accept `spec` from `0` through `5`. `--dflash` sets `spec` and `max_spec` to `15`. With `--mtp-window 0`, MTP stays off and only `spec: 0` runs; `--dflash` cannot combine with `--mtp-window 0`.
- **Memory reserve and tool checks:** Both the server and plugin subtract `CmaFree` from `MemAvailable` before allocation. Only the template inserts control IDs. The server validates tool calls before sending tool deltas.

To run the ignored v15 tokenizer and checkpoint checks, set `NEMOCHONK_CHECKPOINT` to a local checkpoint directory.
Then run these commands from `rust/`:

```sh
cargo test -p crucible-chat --test nemochonk -- --include-ignored
cargo test -p crucible-server --test nemochonk_plugin -- --include-ignored \
  --skip batch_v1_serves_real_chat_ids_through_the_cpu_bridge \
  --skip batch_v1_serves_mixed_lengths_on_eight_slots
cargo test -p crucible-server --test m3_plugin_serve nemochonk_http -- --ignored
```

## Tests on the fake engine

Run the workspace unit and fake-engine tests from `rust/`:

```sh
cd rust
cargo test
```

Run C++ AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer tests with `rust/test_sanitized.sh`.
The script prints `SANITIZED TESTS PASS` or `SANITIZED TESTS FAIL`:

```sh
bash rust/test_sanitized.sh
```

The script preloads GCC `libasan.so` because `rustc` links with `-nodefaultlibs`.
Under default features (`static-fake`), `ServeLine` relays the `batch-v1` loop through `/bin/sh` with `FAKE_SERVE_COMMAND`.
`rust/crucible-ffi/tests/serve_relay.rs` sets `FAKE_SERVE_COMMAND` to `python3 -I` with the canonical path to repository-root `tests/fake_batch_engine.py`.
With `--features engine`, `ServeLine` runs in process and ignores `FAKE_SERVE_COMMAND`.

## Build against the real engine

Build the CMake targets `crucible_engine`, `crucible_host`, `crucible_constraint`, and `crucible_xgr_core`.
Then build `crucible-gen`:

```sh
CRUCIBLE_ENGINE_BUILD_DIR=<cmake build dir> ROCM_PATH=/opt/rocm \
  cargo build --manifest-path rust/Cargo.toml --release -p crucible-gen
```

`crucible-ffi/build.rs` links `libcrucible_engine.a` with `+whole-archive` so HIP fat-binary registration stays intact.
It sets no RPATH, so `libamdhip64.so` resolves from the system library path.
