# Formal verification models

Quint state-machine specifications, TLC model checks, and conformance replay suites for scheduling, paged KV, SSD spill, lease, and retry logic.
Parents: [tests/README.md](../README.md) · [docs/README.md](../../docs/README.md).

## Suites

Each folder holds one or more `.qnt` specifications, an `fv.json` check record, and compressed `.itf.jsonl.gz` traces (inside `traces/` for `pd-usb4-lease/`).
Conformance replays and mutation checks live in each suite folder or in `crucible-server` and the shared mutant runner.

| Suite | Specification | Covered behavior | Conformance target |
| --- | --- | --- | --- |
| [`admission/`](admission/README.md) | `admission.qnt` | Pending open token reservations, concurrent builds, cancellation, and refusal release | Rust `crucible-server` (`replay_admission_traces`) |
| [`anthropic-messages-stream/`](anthropic-messages-stream/README.md) | `anthropicMessagesStream.qnt` | Anthropic Messages SSE and JSON blocks, stop reasons, usage, cancellation and errors | Rust `Handler` and `MessagesSink` (`replay_anthropic_messages_stream`) |
| [`batch-session-lifecycle/`](batch-session-lifecycle/README.md) | `batchSessionLifecycle.qnt`, `stageDecision.qnt` | `BatchSession` requests, resume origins, copies between slots, holds, prompt ends, device failures, and disk-stage decisions | C++ headers via `replay.py` (ASan/UBSan) |
| [`chat-tool-stream/`](chat-tool-stream/README.md) | `chatToolStream.qnt` | Qwen4, Hy4, GLM-5.3 and Muse-Glimmer streaming calls, reasoning, EOS and EOF | Rust `crucible-chat` (`replay_chat_tool_stream`) |
| [`conv-cache-disk-stage/`](conv-cache-disk-stage/README.md) | `convCacheDiskStage.qnt` | Host conversation cache accounting, retention classes, shared chunks, tenant isolation, and disk-stage read admission | C++ headers via `replay.py` (ASan/UBSan) |
| [`http-listener-conn/`](http-listener-conn/README.md) | `httpListenerConn.qnt`, `acceptLoop.qnt` | Connection slots, the line of waiters, eviction without a key, read deadlines, disconnects behind unread bytes, and the accept loop without a free file | Rust listener and `Handler` (`the_listener_follows_the_connection_model`) |
| [`http-reply-ownership/`](http-reply-ownership/README.md) | `httpReplyOwnership.qnt` | HTTP reply ownership: status line, stream end, grammar refusal, cancel, disconnect, shutdown, and what each exit releases | Rust `Handler` (`the_handler_follows_the_reply_ownership_model`) |
| [`hy41-paged-kv/`](hy41-paged-kv/README.md) | `hy41PagedKv.qnt` | Hy4.1-flash 12-source paged KV pool, prefix sharing, `HostCheckpointStore` budget and eviction, SSD spill, and LIFO preemption | C++ headers via `replay.py` (ASan/UBSan) |
| [`pd-usb4-lease/`](pd-usb4-lease/README.md) | `pdLease.qnt` | Remote prefill-decode (PD) ticket lifecycle and USB4 lane lease protocol | C++ headers via `replay.py` (ASan/UBSan) |
| [`ple-host-uma-ring/`](ple-host-uma-ring/README.md) | `pleHostUmaRing.qnt` | Host PLE gather pool, background read hints, destructor drain, and zero-copy UMA ring handoff | C++ headers via `replay.py` (ASan/UBSan/TSan) |
| [`plugin-shutdown-pass/`](plugin-shutdown-pass/README.md) | `pluginShutdownPass.qnt` | In-process plugin load, owner thread, interleaved prefill passes, last in, first out pauses, watchdog, and server close | C ABI plugin via `replay.py` (ASan/UBSan) and the Rust link via `link_probe.py` |
| [`pro-waves/`](pro-waves/README.md) | `proWaves.qnt` | Pro wave budgets, direct answers, escalation, fallback, cancellation, and slot recycling | Rust `Handler` and `Planner` (`replay_pro_waves`) |
| [`psi-contraction/`](psi-contraction/README.md) | `psiContraction.qnt` | PSI memory-pressure segment release, 10-second cooldown, reserve-deficit override, and spill protection | C++ headers via `replay.py` (ASan/UBSan) |
| [`qsa-kv-slab/`](qsa-kv-slab/README.md) | `qsaKvSlab.qnt` | Qwen 4 and Flash Next unified QSA paged KV pool, dynamic GPU segments, and recurrent checkpoints | C++ headers via `replay.py` (ASan/UBSan) |
| [`response-stream/`](response-stream/README.md) | `responseStream.qnt` | Stop prefixes, thinking limits, loop detection, EOS, choice isolation and shared usage | Rust `Handler` and `CompletionResponse` (`replay_response_stream`) |
| [`responses-api-stream/`](responses-api-stream/README.md) | `responsesApiStream.qnt` | OpenAI Responses SSE and JSON items, statuses, sequence numbers, usage, refused state fields, cancellation and errors | Rust `Handler` and `ResponsesSink` (`replay_responses_api_stream`) |
| [`sampling-phase-constraint/`](sampling-phase-constraint/README.md) | `samplingPhaseConstraint.qnt` | Sampling phases, penalty history and grammar constraint over speculative passes, rollbacks and forced tokens | C++ headers via `replay.py` (ASan/UBSan) |
| [`sched-fairness/`](sched-fairness/README.md) | `schedFairness.qnt`, `pagedRotation.qnt` | Decode and prefill under contention, paged lease rotation | Rust `the_scheduler_follows_the_fairness_model`, `replay_paged_rotation` |
| [`sched-fork-pd/`](sched-fork-pd/README.md) | `schedForkPd.qnt` | Batch scheduler forks, appends, pauses, API cancels, implicit grammars, and PD retries | Rust batch worker (`the_worker_follows_the_fork_pd_model`) |
| [`slot-checkpoints/`](slot-checkpoints/README.md) | `slotCheckpoints.qnt` | In-slot checkpoints, bank eviction, cross-slot copy, prefill cut planning, and rollback | C++ headers via `replay.py` (ASan/UBSan) |
| [`slot-lru/`](slot-lru/README.md) | `slotLru.qnt` | Slot selection, heat, prefix marks, admission waits, and cancellation | Rust `crucible-server` (`replay_slot_lru`) |
| [`spec-decoder-mtp/`](spec-decoder-mtp/README.md) | `specDecoderMtp.qnt` | Batched speculative decoding MTP and DFlash2 warm-up, verification, overlap, fork, close, and cache settlement | C++ headers via `replay.py` (ASan/UBSan) |
| [`stage-swap/`](stage-swap/README.md) | `stageSwap.qnt` | Bundle update, crash recovery, rollback, snapshot activation and pending ref promotion | Quint and TLC model with ITF traces |
| [`state-spill/`](state-spill/README.md) | `store.qnt`, `siblings.qnt`, `ledger.qnt` | `--state-dir` disk cap, sibling folder locks, and daily SSD write ledger | C++ headers via `replay.py` (ASan/UBSan/TSan) |
| [`storage-reload/`](storage-reload/README.md) | `charges.qnt`, `sibling_counts.qnt`, `kv_reload.qnt`, `cold_pages.qnt` | Grouped write-ledger charges, kept sibling folder counts, parallel SSD KV page reload, and cold page counts of each segment | C++ headers via `replay.py` (ASan/UBSan/TSan) |
| [`tap-segment-writer/`](tap-segment-writer/README.md) | `writers.qnt`, `durability.qnt`, `spool.qnt` | `TSV2`/`TSI2` tap segments with several writers, rollover, budgets, failed syncs, kills and power loss, and the `DCT3` spool | C++ header via `replay.py` (ASan/UBSan/TSan), read back by `tools/spec_train` |
| [`tool-loop-retry/`](tool-loop-retry/README.md) | `toolLoopRetry.qnt` | Held tool calls, loop-guard cancellation, single-retry transitions, and implicit grammar recovery | Rust `crucible-server` (`replay_tool_loop_traces`) |
| [`torchspec-promote-watchdog/`](torchspec-promote-watchdog/README.md) | `torchspecPromoteWatchdog.qnt` | Draft promotion, reload, 50 live turns, pending joins and rollback | Python `tools/spec_train` via [`pytest`](../test_torchspec_promote_watchdog_conformance.py) |

## How to run checks

- **Quint and TLC model checking:** Each `fv.json` records the Quint entry points, invariants, bounds, and model mutants. Run `quint verify --backend=tlc` with the configurations in `fv.json` whenever a specification or covered state machine changes.
- **C++ conformance replay and mutants:** Fourteen suites test C++ code (`batch-session-lifecycle`, `conv-cache-disk-stage`, `hy41-paged-kv`, `pd-usb4-lease`, `ple-host-uma-ring`, `plugin-shutdown-pass`, `psi-contraction`, `qsa-kv-slab`, `sampling-phase-constraint`, `slot-checkpoints`, `spec-decoder-mtp`, `state-spill`, `storage-reload`, and `tap-segment-writer`). Run each suite's `replay.py` under ASan and UBSan (`plugin-shutdown-pass` also runs `link_probe.py`, and `ple-host-uma-ring`, `state-spill`, `storage-reload` and `tap-segment-writer` also run under TSan). Then run `code_mutants.py` to confirm every code mutant fails replay. `hy41-paged-kv` and `psi-contraction` also include `check_traces.py`.
- **Rust conformance replay and mutants:** Run the Rust replay tests from the repository root:

```sh
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --lib -- \
  replay_admission_traces the_scheduler_follows_the_fairness_model \
  the_worker_follows_the_fork_pd_model replay_tool_loop_traces the_listener_follows_the_connection_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test anthropic_messages_stream_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-chat --test chat_tool_stream_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test http_reply_ownership_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test pro_waves_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test response_stream_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test responses_api_stream_model
cargo test --manifest-path rust/Cargo.toml --locked -p crucible-server --test slot_lru_model
```

Run `python3 -I tests/formal/tool-loop-retry/code_mutants.py --admission` for `admission` mutants.
Run `python3 tests/formal/<suite>/code_mutants.py` for the other suites.
See each suite guide for covered commits, trace regeneration commands, and defect records.
