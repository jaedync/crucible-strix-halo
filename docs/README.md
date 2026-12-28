# Documentation

These documents are part of the public source tree.

| Document | Content |
|---|---|
| [QUICKSTART.md](QUICKSTART.md) | One-command install, interactive setup, host checks, and systemd service |
| [models/nemochonk.md](models/nemochonk.md) | Run NemoChonk Nano (Mistral 5 Nano): install, serve, `-prime`, `--ablate`, `full-k54`, `--dflash`, and `--dflash-tree` |
| [models/qwen4.md](models/qwen4.md) | Run Qwen 4 35B-A3B: packs, serve, `-prime`, and optional sidecars |
| [models/flash-next.md](models/flash-next.md) | Run Qwen 3.8 Flash Next: packs, serve, `-prime`, `--abliterated`, and `--ngram16` |
| [models/glm5.md](models/glm5.md) | Run GLM 5.3 Flash: packs, serve, and client test |
| [models/deepseek.md](models/deepseek.md) | Run DeepSeek V4.1 Flash: packs, NVMe Engram, serve, and expert streaming |
| [models/inkling2.md](models/inkling2.md) | Run Inkling-2-Mini: packs, serve, and `--dflash` |
| [models/muse-glimmer.md](models/muse-glimmer.md) | Run Muse-Glimmer-1.5-30B: EXL3 pack, still images with `--vision`, ATEM XML tool calling, `--dflash`, and `--dflash-tree` |
| [QWEN4.md](QWEN4.md) | Qwen4-35B-A3B build, EXL3 and FP8 checkpoints, and measured speeds on Radeon 8060S |
| [GLM5.md](GLM5.md) | GLM-5.3-Flash multimodal plugin build, EXL3 checkpoint setup, and measured v0.44.0 to v0.44.2 speeds on Radeon 8060S |
| [DEEPSEEK_V41_DESIGN.md](DEEPSEEK_V41_DESIGN.md) | DeepSeek-V4.1-Flash standalone plugin architecture, EXL3 K-bit coverage, UMA budget, and release bundling |
| [DEEPSEEK_V41_VISION.md](DEEPSEEK_V41_VISION.md) | DeepSeek-V4.1-Flash 32-layer vision tower, 3x3 aligner, and image-aware prefix caching |
| [NEMOCHONK_DESIGN.md](NEMOCHONK_DESIGN.md) | NemoChonk-Nano-95B-A7B-Preview tensor layout, text and vision inference contract, structured output, and `Q8_G64` / `CRUCIBLE_EXACT=1` execution modes |
| [HY4_FLASH_DESIGN.md](HY4_FLASH_DESIGN.md) | Hy4.1-flash EXL3 plugin architecture, NVMe Engram streaming, DFly2-LC speculative decoding, and UMA budget |
| [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md) | Unified dynamic 64-token paged KV pool, dynamic GPU segments, LIFO pause/resume, SSD spill budget, and `GET /v1/crucible/kv-pool` telemetry |
| [WHY_CRUCIBLE.md](WHY_CRUCIBLE.md) | Five design choices: EXL3, KL gates, private ROCm runtime, unified memory, and runtime addons |
| [DESIGN.md](DESIGN.md) | Seven engine-wide design principles: uniform policy, fail-closed boundaries, exactness, and execution-mode cache isolation |
| [QUALIFICATION.md](QUALIFICATION.md) | Check all eight families and compare performance with a baseline |
| [VERIFY.md](VERIFY.md) | Adversarial subsystem verification checklists for CLI, server, engine, and release changes |
| [ARCHITECTURE.md](ARCHITECTURE.md) | The modules, the data flow, the exactness rules, serving, caches and speculative decoding |
| [PREFILL_DECODE.md](PREFILL_DECODE.md) | Experimental remote prefill for two Linux hosts with private TCP links and optional USB4STREAM payloads |
| [how-it-got-fast.md](how-it-got-fast.md) | Six ideas behind the speed, in plain words |
| [RESULTS.md](RESULTS.md) | Release data, method, hardware limits and the dated history of earlier tables |
| [HISTORY.md](HISTORY.md) | Every measured value by release, made from [results.tsv](results.tsv) |
| [LONG_CONTEXT.md](LONG_CONTEXT.md) | The opt-in context of 524,288 tokens: configurations, measured rows, costs and limits |
| [ROADMAP.md](ROADMAP.md) | The next steps, in priority order |
| [RIVALS.md](RIVALS.md) | Our own measurements of Halogen and Gufo, with dates and packs |
| [QUALITY.md](QUALITY.md) | KL from the 16-bit model and next-token quality |
| [UPDATES.md](UPDATES.md) | Update, rollback and release watch |
| [NGRAM16.md](NGRAM16.md) | The opt-in 16-bit n-gram table |
| [BUILD.md](BUILD.md) | The build, the CPU tests and the GPU gates |
| [DOCKER.md](DOCKER.md) | The container image: build, run and the tested versions |
| [CALIBRATION.md](CALIBRATION.md) | The measured memory, latency and compute limits of gfx1151 |
| [BENCHMARKS.md](BENCHMARKS.md) | The benchmark suite, the ceiling models and the frozen results |
| [EXL3_FORMAT.md](EXL3_FORMAT.md) | The EXL3 storage and rounding rules |
| [FLASHNEXT_FORWARD.md](FLASHNEXT_FORWARD.md) | The forward pass of Qwen3.8-Flash-Next and its MTP head |
| [OPENAI_CLIENTS.md](OPENAI_CLIENTS.md) | How to connect an OpenAI-compatible client |
| [SESSION_REPLAY.md](SESSION_REPLAY.md) | The conversation cache and session replay |
| [PRIME.md](PRIME.md) | Built-in `<model>-prime` mode: per-model MoE routing widths, phase sampling, measured results, and modifier composition |
| [PRIME_EVAL.md](PRIME_EVAL.md) | Two-stage dev and held-out evaluation harness (`tools/prime_eval.py`) for verifying `-prime` recipes |
| [ABLITERATED.md](ABLITERATED.md) | Opt-in `--ablate` runtime sidecars (`<model>-ablit`): pinned sidecars, setup, measured costs, and responsibility note |
| [THIRD_PARTY.md](THIRD_PARTY.md) | Third-party software and model weight licenses |
| [oracle/](oracle/) | The fp64 oracle tables of Gate 1 |

The server guide is [docs/SERVER.md](SERVER.md).
Each module also has a charter `README.md` in its directory.

## Features

- Exact speculative decoding on Flash-Next with the model's draft head, and a keyed sampling law: a seeded request gives the same tokens at any speculation depth ([how](how-it-got-fast.md#3-guess-ahead-and-check); Qwen4 limits: [QWEN4.md](QWEN4.md#batch-exactness)).
- Local OpenAI-compatible and Anthropic Messages server: chat, streaming, tools, up to 16 sessions on one engine ([server guide](SERVER.md)).
- Conversation cache with an optional disk tier (`--state-dir`) ([session replay](SESSION_REPLAY.md)).
- The server enables still images by default when the vision tower runs and fits in memory, except on Muse-Glimmer.
  Use `--vision` for Muse-Glimmer. Use `--no-vision` to disable images.
- EXL3 packs from 2.18 to 4.18 bits per weight load. The qualified packs are 3.05 and 4.05 ([changelog](../CHANGELOG.md)).
- Opt-in 16-bit n-gram table, built with one command ([NGRAM16](NGRAM16.md)).
- Update by hand with `./crucible update` (automatic rollback on failure) or an optional timer ([Updates](UPDATES.md)).
- Hardware ceilings measured on the chip, and each speed claim names its ceiling ([calibration](CALIBRATION.md)).

## Limits

Only the named packs and gfx1151 are qualified. The server has no TLS and no tenant isolation, and one key is the only access control. The [conversation cache](CONVERSATION_CACHE.md) keeps state in memory.
For paged KV models, `./crucible setup` also enables the disk cache by default when it detects a local SSD.
Generated tool arguments can be invalid. The server reports the error and never runs a tool. A long-context timing is not a quality test.
