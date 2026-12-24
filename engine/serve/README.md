# engine/serve: charter

Rank 5 (serve).

## Interface

- Serial JSON-line serve (`serve.h`, `serve_protocol.h`,
  `serve_settings.h`; `serve_limits.h` holds the limits for every family). The parity check at `--streams 1` passed. The
  server (`build/crucible serve`) now defaults to `--streams 1`; `--serial` keeps
  this path for one train. It is deleted in train 20.
- Batched serve (`batched_serve*.h`, `batch_session*.h`): one caller owns the
  engine; the frontend selects ready requests.
  - `batch_session.h` declares `BatchSession`. Its members are in one file for each phase:
    `batch_session_validate.h` (request checks), `_open` (open and restore), `_slots` (append, fork, close),
    `_copies` (twin and prefix copies), `_launch` (chunk plan), `_prefill`, `_decode` (steps and verification) and
    `_publish` (token events). `batch_event.h`, `batch_session_hooks.h` and `draft_caps.h` hold the event, the hook
    set and the draft caps.
  - `batched_serve.h` holds `BatchedServeLoop` (startup and the CLI entry). `BatchPrefixCacheT`
    (`batch_prefix_cache.h`, `_hooks`, `_restore`, `_save`, `_disk`) connects the session to the prefix caches.
    `BatchSpecDecoderT` (`batch_spec_decoder.h`, `_warmup`, `_propose`, `_accept`) holds the MTP draft state of each
    request. `PagedPdBridgeT` (`paged_pd_bridge.h`) connects remote prefill to the paged pool.
  - Include the main header only. It includes its companion files at its end.
- Batched caches: `batch_conversation_cache.h`, `batch_state_disk.h`,
  `batch_mtp_history.h`, `cache_status.h`.
- The HTTP frontend is the Rust server in `rust/crucible-server/` (see `docs/SERVER.md`).

## Invariants

- All request checks run before any state reset or device work.
- stdout carries protocol messages only.
- Each command completes before the frontend sends the next one.
- Planned extension points (`SnapshotPart`, `DraftSource`) go into
  `batch_prefix_cache.h` and `batch_spec_decoder.h` after an earlier change (structure advice item 7).

## Allowed includes

- Every lower module and the leaves. Not `cli/`. This holds for names too, not only for `#include`
  (the symbol ratchet in `tests/test_layering.py`): serve reads `GenOptions` and the draft
  rules from `runtime/gen_options.h` and `runtime/draft_accept.h`. The one remaining use of a `cli/`
  name is `RunGen` in `serve.h`, which goes with the serial serve.

## Switches

The registry (`engine/switches.h`) is the truth for the names and the module of each switch.
Names have the prefix `CRUCIBLE_`, left out here.

- Exact-speed: `PACKED_ROWS`.
- Diagnostic: `SERVE_PROFILE`, `SPEC_STATS`, `VERIFY_QSA_CHECK`.

## Lever ledger (closed)

- None recorded yet. Add each closed serve lever here with its issue.
