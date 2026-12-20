# Crucible

A native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`), serving Mistral 5 Nano and four other MoE families.

| Model | Pack (bold = measured and default) | 16K prefill | 1 stream (T=0 / Normal T)<br>real-world use (tok/s) | Copy (T=0)\*<br>benchmaxxed to compare (tok/s) | Multi-stream (T=0 / Normal T)<br>aggregate tok/s |
|---|---|---:|---:|---:|---:|
| **[NemoChonk Nano (Mistral 5 Nano)](docs/NEMOCHONK_DESIGN.md)**<br>MTP-5/3 · `v0.50.0` | **`4.41 bpw`** (`MXFP4` + `Q4/Q5/Q6`) (vision)<br>96 to 128 GB · 1M ctx | **2,515** | **78.2 / 76.5** | **155.9**<br>`--lookup 7` | **194.3 / 187.2**<br>8 streams |
| **[Qwen 4 35B](docs/QWEN4.md)**<br>MTP-7 · `v0.50.0` | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw`<br>96 to 128 GB · 1M ctx | **4,052** | **125.2 / 116.7** | **310.8**<br>`--lookup 7` | **501.5 / 458.9**<br>16 streams |
| **[Qwen 3.8 Flash Next](docs/QUICKSTART.md)**<br>MTP-7 · `v0.50.0` | EXL3 `3.05`, **`4.05`**, `4.18 bpw`<br>96 to 128 GB · 524K ctx | **2,193** | **81.3 / 77.4** | **164.8**<br>`--lookup 7` | **176.1 / 164.9**<br>8 streams |
| **[GLM 5.3 Flash](docs/GLM5.md)**<br>MTP-3 · `v0.50.0` | EXL3 **`91 GB` (`2.32 bpw`)** (vision)<br>128 GB · 1M ctx | **687** | **28.7 / 26.7** | **75.9**<br>`--lookup 7` | **48.0 / 43.9**<br>4 streams |
| **[DeepSeek V4.1 Flash](docs/DEEPSEEK_V41_DESIGN.md)**<br>DSpark 5 · `v0.50.0` | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **1,105** | **31.6 / 25.4** | **57.6**<br>`--lookup 7` | **42.2 / 34.3**<br>8 streams |

*\* Copy on `v0.46.7`. See [Benchmarks](docs/BENCHMARKS.md) for Inkling-2-Mini and full sweeps.*

## Install and serve

**Build from source (recommended)** on system ROCm 10.2 (~20 minutes for `./crucible setup`, or ~9 minutes for all plugins / ~2 to 3 for one):

<!-- results:start clone -->
```sh
git clone --branch v0.51.3 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

**Prebuilt release** into `~/crucible` (SHA-256 verified, private ROCm 10.2 runtime):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Run and update** (use `./crucible` with private ROCm or `build/crucible` with system ROCm):

```sh
./crucible models
./crucible serve nemochonk
./crucible update
```

By default, `serve` keeps conversation state in memory and skips the GitHub release check.
Use [`--state-dir DIR`](docs/CONVERSATION_CACHE.md#ssd-wear) for disk storage or [`--update-check`](docs/UPDATES.md) for release notices.

[Setup](docs/QUICKSTART.md) · [Build](docs/BUILD.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`). Use 96 or 128 GB as shown above.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`).
- **ROCm:** Source builds use system ROCm 10.2; releases include private ROCm 10.2 (`./crucible setup`).
- **GPU memory:** Two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#step-2-let-the-gpu-use-the-memory)).
- **Disk:** 31 to 125 GB per model or 305 GiB for DeepSeek on NVMe. Reserve up to 200 GiB for KV cache.

## Greedy vs sampled

Greedy decoding (`T=0`) selects the most likely token at each step.
Normal T uses each model's vendor sampling preset.
Cold 16K prefill uses real non-repeating Crucible source code with cache bypass (`cached=0`).
Multi-stream rates report aggregate decode throughput across active streams.
See [Benchmarks](docs/BENCHMARKS.md) for prompts, sampling presets, power, and GPU clocks.

## Benchmarks

### Unified five-family sweep

<!-- results:start sweep -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 78.2 greedy / 76.5 sampled; Qwen4-35B (C=1) 125.2 greedy / 116.7 sampled; Flash-Next (C=1) 81.3 greedy / 77.4 sampled; GLM-5.3 (C=1) 28.7 greedy / 26.7 sampled; DeepSeek-V4.1 (C=1) 31.6 greedy / 25.4 sampled. v0.50.0, Dec 19, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 194.3 greedy / 187.2 sampled; Qwen4-35B (C=16) 501.5 greedy / 458.9 sampled; Flash-Next (C=8) 176.1 greedy / 164.9 sampled; GLM-5.3 (C=4) 48.0 greedy / 43.9 sampled; DeepSeek-V4.1 (C=8) 42.2 greedy / 34.3 sampled. v0.50.0, Dec 19, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk 4.41 2,515; Qwen4-35B 4.08 4,052; Flash-Next 4.05 2,193; GLM-5.3 91 GB 687; DeepSeek-V4.1 1.60 1,105. v0.50.0, Dec 19, 2026."></picture>
</p>

<sub>As of v0.50.0 (Dec 19, 2026): Radeon 8060S, ROCm 10.2, performance profile.</sub>
<!-- results:end sweep -->

Charts follow the 1 to 5 table order above.

[Chart data](docs/results.json) · [Benchmarks](docs/BENCHMARKS.md) · [Long context](docs/LONG_CONTEXT.md) · [History](docs/HISTORY.md) · [Rivals](docs/RIVALS.md)

Flash-Next EXL3 packs ([`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3)): `3.05bpw_h5_ng5`, `4.05bpw_h6_ng6`, `4.18bpw_h6_ng8`.

## Features

- Rust `crucible` server loads C++20 ROCm/HIP EXL3 and native MXFP4 plugins (`libcrucible_*.so`) in-process.
- Exact speculative decoding (MTP, DSpark, and DFlash2) verified by the target model ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Unified dynamic GPU KV pool with prefix sharing, LIFO pause and resume, SSD spill, and `/v1/crucible/kv-pool`.
- OpenAI Chat, OpenAI Responses (including Codex `namespace` tools), and Anthropic Messages APIs with vision, `--lora`, `--ablate`, and up to 16 streams.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model gateway and dashboard.

## Read more

- [NemoChonk](docs/NEMOCHONK_DESIGN.md), [Qwen 4](docs/QWEN4.md), [GLM 5.3](docs/GLM5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key.
- [Updates](docs/UPDATES.md): update with `./crucible update` (`--check` reads GitHub only; automatic rollback on failure).

This is research software for one GPU architecture.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
NemoChonk uses the Mistral 5 Open-Weight License. Qwen 4 and Inkling use Apache-2.0.
Flash Next uses Qwen Community 1.0. GLM 5.3 and DeepSeek use MIT.
See [model licenses](docs/THIRD_PARTY.md#model-weights). No weights are included.
