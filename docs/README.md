# Documentation

Complete guide hub for the Crucible public source tree.
Return to the [repository overview](../README.md).

## Model guides

| Document | Content |
| --- | --- |
| [models/nemochonk.md](models/nemochonk.md) | Run NemoChonk Nano (Mistral 5 Nano): install, serve, `-prime`, `--ablate`, `full-k54`, `--dflash`, and `--dflash-tree` |
| [models/qwen4.md](models/qwen4.md) | Run Qwen 4 35B-A3B: packs, serve, `-prime`, and optional sidecars |
| [models/flash-next.md](models/flash-next.md) | Run Qwen 3.8 Flash Next: packs, serve, `-prime`, `--abliterated`, and `--ngram16` |
| [models/glm5.md](models/glm5.md) | Run GLM 5.3 Flash: packs, serve, and client test |
| [models/deepseek.md](models/deepseek.md) | Run DeepSeek V4.1 Flash: packs, NVMe Engram, serve, and expert streaming |
| [models/inkling2.md](models/inkling2.md) | Run Inkling-2-Mini: packs, serve, and `--dflash` |
| [models/muse-glimmer.md](models/muse-glimmer.md) | Run Muse-Glimmer-1.5-30B: EXL3 pack, still images with `--vision`, ATEM XML tool calling, `--dflash`, and `--dflash-tree` |
| [models/hy4flash.md](models/hy4flash.md) | Run Hy4.1-flash: EXL3 packs, NVMe Engram, vision, unified paged KV, and DFly2-LC speculative decoding |

## User and operations guides

| Document | Content |
| --- | --- |
| [QUICKSTART.md](QUICKSTART.md) | One-command install, interactive setup, host checks, and systemd service |
| [SERVER.md](SERVER.md) | Unified Rust HTTP server: OpenAI, Responses, and Anthropic Messages APIs, CLI flags, vision, and tool calls |
| [SERVER_PROTOCOL.md](SERVER_PROTOCOL.md) | Internal engine JSON-line protocol (`batch-v1`), held-slot appends, slot forks, sampling law, and stderr telemetry |
| [OPENAI_CLIENTS.md](OPENAI_CLIENTS.md) | Connect OpenAI, Responses, and Anthropic clients |
| [CONVERSATION_CACHE.md](CONVERSATION_CACHE.md) | Where conversation state lives across GPU memory, host memory, and `--state-dir` SSD spill |
| [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md) | Unified dynamic 64-token paged KV pool, dynamic GPU segments, LIFO pause/resume, SSD spill budget, and `GET /v1/crucible/kv-pool` telemetry |
| [SESSION_REPLAY.md](SESSION_REPLAY.md) | Conversation cache and session replay across turns |
| [THINKING_GUARDS.md](THINKING_GUARDS.md) | Answer-room reserve, thinking loop guard, and forced thinking-close behavior |
| [REMOTE_ACCESS.md](REMOTE_ACCESS.md) | Bind options, API keys, Host checks, and TLS reverse-proxy setup for remote access |
| [BUILD.md](BUILD.md) | Source builds, CPU tests, and GPU gates |
| [DOCKER.md](DOCKER.md) | Container image build, runtime flags, and tested setup |
| [UPDATES.md](UPDATES.md) | Manual updates, automatic rollback, and optional release timer |
| [PRIME.md](PRIME.md) | Built-in `<model>-prime` mode: per-model MoE routing widths, phase sampling, measured results, and modifier composition |
| [PRIME_EVAL.md](PRIME_EVAL.md) | Two-stage dev and held-out evaluation harness (`tools/prime_eval.py`) for verifying `-prime` recipes |
| [ABLITERATED.md](ABLITERATED.md) | Opt-in `--ablate` runtime sidecars (`<model>-ablit`): pinned sidecars, setup, measured costs, and responsibility note |
| [PRO_SYNTHESIS.md](PRO_SYNTHESIS.md) | Experimental `-pro` recursive synthesis controller and evaluation harness |
| [NGRAM16.md](NGRAM16.md) | Opt-in 16-bit n-gram table built with one command |
| [DSV41_EXPERT_STREAMING.md](DSV41_EXPERT_STREAMING.md) | Opt-in NVMe routed-expert streaming sidecar and UMA cache sizing for DeepSeek-V4.1-Flash |
| [PREFILL_DECODE.md](PREFILL_DECODE.md) | Experimental remote prefill for two Linux hosts over private TCP links and optional USB4STREAM payloads |
| [LONG_CONTEXT.md](LONG_CONTEXT.md) | Long-context configurations, YaRN modes, measured rows, costs, and limits |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Third-party software and model weight licenses |

## Architecture, design, and benchmarks

| Document | Content |
| --- | --- |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Modules, data flow, exactness rules, serving, caches, and speculative decoding |
| [DESIGN.md](DESIGN.md) | Seven engine-wide design principles: uniform policy, fail-closed boundaries, exactness, mode-isolated caches, single-owner memory and disk caps, clean module boundaries, and real-silicon verification |
| [WHY_CRUCIBLE.md](WHY_CRUCIBLE.md) | Five design choices: EXL3, KL gates, private ROCm runtime, unified memory, and runtime addons |
| [how-it-got-fast.md](how-it-got-fast.md) | Six ideas behind the speed, in plain words |
| [QWEN4.md](QWEN4.md) | Qwen4-35B-A3B build, EXL3 and FP8 checkpoints, batch exactness, and measured speeds on Radeon 8060S |
| [GLM5.md](GLM5.md) | GLM-5.3-Flash multimodal plugin build, EXL3 checkpoint setup, and measured speeds on Radeon 8060S |
| [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md) | DeepSeek-V4.1-Flash standalone plugin architecture, EXL3 K-bit coverage, UMA budget, and release bundling |
| [DEEPSEEK_V41_VISION.md](DEEPSEEK_V41_VISION.md) | DeepSeek-V4.1-Flash 32-layer vision tower, 3x3 aligner, and image-aware prefix caching |
| [NEMOCHONK_DESIGN.md](NEMOCHONK_DESIGN.md) | NemoChonk-Nano-95B-A7B-Preview tensor layout, text and vision contract, structured output, and execution modes |
| [HY4_FLASH_DESIGN.md](HY4_FLASH_DESIGN.md) | Hy4.1-flash EXL3 plugin architecture, NVMe Engram streaming, DFly2-LC speculative decoding, and UMA budget |
| [EXL3_FORMAT.md](EXL3_FORMAT.md) | EXL3 storage and rounding rules |
| [FLASHNEXT_FORWARD.md](FLASHNEXT_FORWARD.md) | Forward pass of Qwen3.8-Flash-Next and its MTP head |
| [BENCHMARKS.md](BENCHMARKS.md) | Benchmark suite, ceiling models, and current sweep results |
| [RESULTS.md](RESULTS.md) | Release data, method, hardware limits, and dated history of earlier tables |
| [HISTORY.md](HISTORY.md) | Every measured value by release, generated from [results.tsv](results.tsv) |
| [RIVALS.md](RIVALS.md) | Measurements of Halogen and Gufo with dates and packs |
| [CALIBRATION.md](CALIBRATION.md) | Measured memory, latency, and compute ceilings of `gfx1151` |
| [QUALITY.md](QUALITY.md) | KL divergence from 16-bit references and next-token quality |
| [QUALIFICATION.md](QUALIFICATION.md) | Check all eight families and compare performance with a baseline |
| [VERIFY.md](VERIFY.md) | Subsystem verification checklists for CLI, server, engine, and release changes |
| [ROADMAP.md](ROADMAP.md) | Next steps in priority order |
| [oracle/oracle-baseline.md](oracle/oracle-baseline.md) | Gate 1 fp64 oracle error baseline (main pack) |
| [oracle/oracle-baseline-405.md](oracle/oracle-baseline-405.md) | Gate 1 fp64 oracle error baseline (`4.05 bpw` quality checkpoint) |

## Repository guides

| Guide | Content |
| --- | --- |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | Contribution rules, exactness policy, tests, and pull request checklist |
| [SECURITY.md](../SECURITY.md) | Network bind defaults, API key rules, Host checks, and vulnerability reporting |
| [CHANGELOG.md](../CHANGELOG.md) | Changes and measured results for each release |
| [engine/README.md](../engine/README.md) | C++/HIP engine rank map and links to all module and model-family charters |
| [rust/README.md](../rust/README.md) | Rust workspace crates (`crucible-server`, `crucible-ffi`, `crucible-chat`, `crucible-gen`) |
| [tests/README.md](../tests/README.md) | CPU, GPU, Python, and ratchet test suites |
| [tests/formal/README.md](../tests/formal/README.md) | Index of all 17 Quint formal verification suites (including `stage-swap`, `ple-host-uma-ring`, `pro-waves`, `slot-checkpoints`, `slot-lru`, and `response-stream`) and conformance replays |
| [tools/README.md](../tools/README.md) | Gate runner, layout map, CLI package, qualification, and benchmark reproduction tools |
| [bench/README.md](../bench/README.md) | Microbenchmarks, probes, and the reproducible benchmark suite |
| [deploy/README.md](../deploy/README.md) | Opt-in systemd user service and daily update timer templates |
| [ref/README.md](../ref/README.md) | CPU references: EXL3 codec, fp64 layer oracle, prefill, and vision references |
| [training/README.md](../training/README.md) | Draft (MTP) head training pipeline |
| [third_party/README.md](../third_party/README.md) | Vendored third-party libraries and wrapper isolation rules |

## Features

- Target-verified speculative decoding (MTP, DSpark, DFlash2, and DFly2-LC) with a keyed sampling law. A seeded request produces the same tokens at any speculation depth ([how](how-it-got-fast.md#3-guess-ahead-and-check); Qwen 4 limits: [QWEN4.md](QWEN4.md#batch-exactness)).
- Local OpenAI Chat, Responses, and Anthropic Messages server supporting chat, streaming, tool calls, and up to 16 concurrent streams ([server guide](SERVER.md)).
- Conversation cache in memory with an optional SSD spill tier (`--state-dir`) ([conversation cache](CONVERSATION_CACHE.md), [session replay](SESSION_REPLAY.md)).
- Still-image vision loads automatically when the vision tower runs and fits in UMA memory, except on Muse-Glimmer. Pass `--vision` for Muse-Glimmer, or `--no-vision` to disable images.
- EXL3 loader supporting `K=1` through `K=8`, with curated packs from `1.60` to `5.10` bits per weight ([changelog](../CHANGELOG.md)).
- Opt-in 16-bit n-gram table built with one command ([NGRAM16.md](NGRAM16.md)).
- Manual updates with `./crucible update` (automatic rollback on failure) or an optional timer ([UPDATES.md](UPDATES.md)).
- Hardware ceilings measured on `gfx1151`, with every speed claim tied to its ceiling ([CALIBRATION.md](CALIBRATION.md)).

## Limits

Only the documented packs and `gfx1151` are qualified.
The server has no TLS and no multi-tenant isolation, and one API key is the only access control.
The [conversation cache](CONVERSATION_CACHE.md) keeps state in memory and, for paged KV models with `--state-dir`, on local SSD.
For paged KV models, `./crucible setup` enables SSD state by default when it detects a local SSD.
Generated tool arguments can be invalid; the server reports the error and never executes tools.
A long-context timing run is not a quality test.
