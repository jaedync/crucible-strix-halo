# engine/serve: charter

Rank 5 (serve).
Parent: [engine/README.md](../README.md).

## Interface

- Serial JSON-line serve (`serve.h`, `serve_protocol.h`, `serve_settings.h`, `serve_line.h`; `serve_limits.h` holds family-wide limits). The server (`build/crucible serve`) defaults to batched serving (`--streams 1`). Pass `--serial` to run the single-request serial path (`serve/serve.h`).
- Batched serve (`batched_serve*.h`, `batch_session*.h`, `batch_serve_loop.h`): one caller owns the engine, and the frontend selects ready requests.
  - `batch_session.h` declares `BatchSession`. Companion headers cover each phase: `batch_session_validate.h` (checks), `_open` (open and restore), `_slots` (append, fork, close), `_copies` (twin and prefix copies), `_launch` (chunk plan), `_prefill`, `_decode` (steps and verification), and `_publish` (token events). `batch_event.h`, `batch_session_hooks.h`, and `draft_caps.h` hold events, hooks, and draft caps.
  - `batched_serve.h` holds `BatchedServeLoop`. `BatchPrefixCacheT` (`batch_prefix_cache.h`, `_hooks`, `_restore`, `_save`, `_disk`) connects sessions to prefix caches. `BatchSpecDecoderT` (`batch_spec_decoder.h`, `_warmup`, `_propose`, `_accept`) holds per-request MTP and DFlash2 draft state. `PagedPdBridgeT` (`paged_pd_bridge.h`) and `pd_*.h` handle remote prefill handoff to the paged pool.
  - Include only the main header; it includes its companion files at the end.
- Batched caches and protocol helpers: `batch_conversation_cache.h`, `batch_state_disk.h`, `batch_mtp_history.h`, `cache_status.h`, `phase_protocol.h`, `plugin_batch_protocol.h`, `logprobs.h`.
- The HTTP frontend is the Rust server in `rust/crucible-server/` (see [docs/SERVER.md](../../docs/SERVER.md)).

## Invariants

- All request checks run before any state reset or device work.
- `stdout` carries protocol messages only.
- Each command finishes before the frontend sends the next one.
- Prefix cache and draft source extensions belong in `batch_prefix_cache.h` and `batch_spec_decoder.h`.

## Allowed includes

- Every lower-rank module (ranks 0 to 4) and the leaves. Never `cli/`.
- Symbol layering (`tests/test_layering.py`) enforces the same direction on top-level names: serve reads `GenOptions` from `runtime/gen_options.h` and draft rules from `runtime/draft_accept.h`. The one allow-listed `cli/` symbol is `RunGen` in `serve.h` (`SYMBOL_BASELINE`).

## Switches

Switch names omit the prefix; [engine/switches.h](../switches.h) is the registry.

- Exact-speed: `EXACT_RESUME`, `PACKED_ROWS`, `SPEC_SPAN`, `TWIN`.
- Diagnostic: `EXPERIMENTAL_PRO_HIGH_CONF`, `LAZY_SHADOW`, `SERVE_PROFILE`, `SPEC_STATS`, `VERIFY_QSA_CHECK`.

## Lever ledger (closed)

- Record closed serve levers in this table with their measured evidence.
