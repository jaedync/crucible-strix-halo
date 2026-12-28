# crucible-server

Unified zero-Python HTTP server and CLI crate for Crucible.
Parent: [rust/README.md](../README.md).
User and API reference: [docs/SERVER.md](../../docs/SERVER.md).

## Binaries and CLI

The crate builds three executables and depends on `crucible-ffi` with `default-features = false`.
Release binaries load family plugins dynamically via `dlopen` without linking a static fake engine.

| Binary | Entry point | Role |
| --- | --- | --- |
| `crucible` | `src/bin/crucible.rs` | User CLI (`serve`, `models`, `list`, `setup`, `pull`, `update`, `api-key`, `fetch-mtp`, `version`, `help`) |
| `crucible-server` | `src/main.rs` | Direct server entry (`serve CHECKPOINT [options]`) and `--test-rpc` test seam |
| `pd-prefill` | `src/bin/pd-prefill.rs` | Experimental remote prefill producer (`src/sched/pd.rs`) |

`src/cli/` parses options (`options/`), defines the curated catalog (`catalog.rs`), and stores the family capability table (`family.rs`).
It validates checkpoints (`formats/`) and computes UMA memory fits (`uma_fit/`, `memory_fit/`, `nemochonk.rs`, `glm5next_fit.rs`, `muse_fit.rs`).
It also handles model downloads (`hf_hub.rs`), plugin lookup (`plugin_link.rs`, `rocm_setup.rs`), and server launch (`run/`).

## HTTP routes and request handling

- `src/listener.rs`, `src/conn.rs`, `src/hosts.rs`: HTTP/1.1 connection pool, bind checks, strict `Host` validation, and API key authentication.
- `src/handler.rs` and `src/handler/`: routes OpenAI Chat (`/v1/chat/completions`), Completions (`/v1/completions`), Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`).
- Control and inspection routes: `/v1/models`, `/v1/identity`, `/v1/crucible/trace`, `/v1/crucible/version`, `/tokenize`, `/v1/tokenize`, `/apply-template`, `/v1/requests`, `/v1/requests/{id}/cancel`, `/v1/crucible/kv-pool`, `/v1/crucible/kv-pool/release`, `/metrics`, and `/health`.
- `src/api.rs`, `src/anthropic.rs`, `src/responses_api.rs`, `src/validation.rs`, `src/modifiers.rs`: request parsing, sampling defaults, modifier suffixes (`-prime`, `-canon`, `-loop`, `-ablit`, `-pro`), and structured output (`src/structured/`).
- `src/thinking_loop.rs`, `src/tool_loop.rs`, `src/handler/retry.rs`: thinking-block guards, held tool-call loop guard, and grammar-guided retry on malformed tool calls.

## Scheduler, paged KV, and vision

- `src/sched/`: runs batched and serial workers (`batch/`, `batch_backend.rs`, `serial.rs`) over `PluginServeLine` (`link.rs`, `lines.rs`). It handles admission (`admission.rs`, `prefix_admission.rs`), prefix state (`slot_lru.rs`, `prefix_marks.rs`), forks (`fork.rs`, `append.rs`), and remote PD (`pd.rs`).
- `src/vision/` and `src/vision_input.rs`: decodes JPEG, PNG, WebP, GIF, and BMP images in process and stages pixel files for vision plugins. `build.rs` links `libjpeg-turbo`, `zlib`, `libwebp`, and `libwebpdemux` (statically when `CRUCIBLE_STATIC_CODECS=1`, including `libsharpyuv` when present).

## Tests and references

Run unit and integration tests against the fake engine and host plugins:

```sh
cargo test --manifest-path rust/Cargo.toml -p crucible-server
```

Run `bash rust/test_sanitized.sh` for AddressSanitizer, LeakSanitizer, and UndefinedBehaviorSanitizer coverage.
See [crucible-ffi](../crucible-ffi/README.md), [crucible-chat](../crucible-chat/README.md), [docs/SERVER.md](../../docs/SERVER.md), and [docs/UNIFIED_KV_POOL.md](../../docs/UNIFIED_KV_POOL.md).
