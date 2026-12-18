# Crucible

A native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`), serving OpenAI and Anthropic APIs with exact speculative decoding.

| Model | Pack (bold = measured and default) | 16K prefill | 1 stream (T=0 / Normal T)<br>real-world use (tok/s) | Copy (T=0)<br>benchmaxxed to compare (tok/s) | Multi-stream (T=0 / Normal T)<br>aggregate tok/s |
|---|---|---:|---:|---:|---:|
| **[Qwen4-35B-A3B](docs/QWEN4.md)**<br>MTP-7 · `v0.44.28` | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw`<br>96 to 128 GB · 1M ctx | **4,518** | **128.0 / 119.5** | **310.8**<br>`--lookup 7` | **412.5 / 403.6**<br>16 streams |
| **[Qwen3.8-Flash-Next](docs/QUICKSTART.md)**<br>MTP-7 · `v0.44.28` | EXL3 `3.05`, **`4.05`**, `4.18 bpw`<br>96 to 128 GB · 524K ctx | **2,394** | **76.6 / 74.4** | **164.8**<br>`--lookup 7` | **169.9 / 169.9**<br>8 streams |
| **[Inkling-2-Mini](docs/BENCHMARKS.md)**<br>DFlash2 · `v0.44.28` | EXL3 **`4.09 SAGE`**, `5.10 bpw`<br>96 to 128 GB · 128K ctx | **1,025** | **92.1 / 87.6** | **122.6**<br>DFlash2 | **190.7 / 156.4**<br>8 streams |
| **[GLM-5.3-Flash](docs/GLM5.md)**<br>MTP-3 · `v0.44.28` | EXL3 **`2.60 bpw`**, `91 GB` (vision)<br>128 GB · 1M ctx | **686** | **27.1 / 24.5** | **75.9**†<br>`--lookup 7` | **43.0 / 41.6**<br>4 streams |
| **[DeepSeek-V4.1-Flash](docs/DEEPSEEK_V41_DESIGN.md)**<br>DSpark 5 · `v0.44.31`\* | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **930** | **31.4 / 25.7** | **57.6**<br>`--lookup 7` | [Benchmarks](docs/BENCHMARKS.md#deepseek-v41-flash-v04431) |
| **[Mistral 5 Nano (NemoChonk)](docs/NEMOCHONK_DESIGN.md)**<br>MTP-5/3 · `v0.48.0` | **`4.41 bpw`** (`MXFP4` + `Q4/Q5/Q6`) (vision)<br>96 to 128 GB · 1M ctx | **2,627**<br>`v0.46.7` | **95.3 / 89.4** | **155.9**<br>`--lookup 7` | **175.5 / 172.0**<br>8 streams (`v0.46.7`) |

*\* Prose and code; copy on `v0.46.7` († GLM `91 GB`, [benchmarks](docs/BENCHMARKS.md#verbatim-copy-sweep-v0467)).*

## Install and serve

**Install** into `~/crucible` (Flash-Next on `:8790`, SHA-256 verified):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Switch models** (stop `:8790` first; `pull`, `list`, and `setup` also work):

```sh
cd ~/crucible
build/crucible models
build/crucible serve qwen4
```

**Stay current.** Interactive runs check GitHub releases:

```sh
build/crucible update
```

**Build from source** (needs system ROCm 10.2):

<!-- results:start clone -->
```sh
git clone --branch v0.48.0 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

Test the server:

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}]}'
```

[Setup](docs/QUICKSTART.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`). Use 96 or 128 GB as shown above.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`).
- **ROCm:** Release uses private ROCm 10.2 (`./crucible setup`); source needs system ROCm 10.2.
- **GPU memory:** Two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#step-2-let-the-gpu-use-the-memory)).
- **Disk:** 31 to 125 GB per model or 305 GiB for DeepSeek on NVMe. Reserve up to 200 GiB for KV cache.

## Greedy vs sampled

Greedy decoding (`T=0`) selects the most likely token at each step.
Normal T uses the vendor sampling settings for each model.
The table shows total decode rates across streams. Inkling produced reasoning tokens.
See [Benchmarks](docs/BENCHMARKS.md) for the prompts, sampling settings, power and GPU clocks.

## Benchmarks

### Unified v0.44.28 sweep (four families)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=1) 128.0 greedy / 119.5 sampled; Flash-Next 4.05 (C=1) 76.6 greedy / 74.4 sampled; Inkling-2 4.09 (B=1) 92.1 greedy / 87.6 sampled; GLM-5.3 2.60 (C=1) 27.1 greedy / 24.5 sampled. v0.44.28, Dec 15, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=16) 412.5 greedy / 403.6 sampled; Flash-Next 4.05 (C=8) 169.9 greedy / 169.9 sampled; Inkling-2 4.09 (B=8) 190.7 greedy / 156.4 sampled; GLM-5.3 2.60 (C=4) 43.0 greedy / 41.6 sampled. v0.44.28, Dec 15, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across four model families, in tokens per second: Qwen4-35B 4.08 HQ 4,518; Flash-Next 4.05bpw 2,394; Inkling-2 SAGE 4.09 1,025; GLM-5.3 sc_2.60bpw 686. v0.44.28, Dec 15, 2026."></picture>
</p>

<sub>As of v0.44.28 (Dec 15, 2026): Radeon 8060S, ROCm 10.2, performance profile.</sub>

[Chart data](docs/results.json) · [DeepSeek single-stream tests](docs/BENCHMARKS.md#deepseek-v41-flash-v04431)

Flash-Next EXL3 packs ([`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3)): `3.05bpw_h5_ng5`, `4.05bpw_h6_ng6`, `4.18bpw_h6_ng8`.

### Qwen3.8-Flash-Next history

<!-- results:start charts -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-by-context-dark.svg"><img src="docs/img/prefill-by-context-light.svg" width="412" alt="Line chart: Cold prefill by context length, in tokens per second: 4.05 bpw from 1,978 at 32K to 1,753 at 250K; 3.05 bpw from 1,996 at 32K to 1,785 at 250K. v0.40.0, Nov 27 to 28, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-by-context-dark.svg"><img src="docs/img/decode-by-context-light.svg" width="412" alt="Line chart: Decode by context length, in tokens per second: 4.05 bpw from 65.4 at 32K to 63.6 at 250K; 3.05 bpw from 77.4 at 32K to 71.0 at 250K. v0.40.0, Nov 27 to 28, 2026."></picture>
</p>

<sub>As of v0.40.0 (Nov 27 to 28, 2026): 1 session, default, balanced.</sub>
<!-- results:end charts -->

<!-- results:start releases -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-by-release-dark.svg"><img src="docs/img/prefill-by-release-light.svg" width="412" alt="Line chart: Cold prefill of a 32K prompt, by release, in tokens per second: 4.05 bpw from 1,741 at v0.30.0 to 1,972 at v0.40.0; 3.05 bpw from 1,843 at v0.30.0 to 1,982 at v0.40.0. Oct 31 to Nov 28, 2026."></picture>
</p>

<sub>Through v0.40.0 (Oct 31 to Nov 28, 2026): each release at its own settings, balanced.</sub>
<!-- results:end releases -->

<!-- results:start table -->
| v0.40.0 | 4.05 pack | 3.05 pack |
|---|---:|---:|
| Cold 32K prompt: first token | 15.9 s | 15.7 s |
| Cold 130K prompt: first token | 67.2 s | 66.4 s |
| Same 32K prompt again: first token | 0.009 s | 0.009 s |
| Decode at 32K, 1 session, code | 74.0 tok/s | 77.7 tok/s |
| Decode at 32K, 1 session, prose | 59.6 tok/s | 63.6 tok/s |
| Decode, 4 sessions, total | 115.2 tok/s | 127.3 tok/s |

<sub>As of v0.40.0 (Nov 27, 2026): median of 6 texts (decode: mean, 3 runs a text), balanced.</sub>
<!-- results:end table -->

[Long context](docs/LONG_CONTEXT.md) · [Method](docs/RESULTS.md) · [History](docs/HISTORY.md) · [Rivals](docs/RIVALS.md)

## Features

- The Rust `crucible` binary loads C++20 ROCm/HIP EXL3 and native MXFP4/Q8_G64 plugins (`libcrucible_*.so`) in-process. The source includes experimental `Qwen4-27B` code.
- Exact speculative decoding (MTP and DFlash2): the target model verifies every draft token ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Tiered memory and SSD KV cache for fast multi-turn conversation resume across restarts.
- OpenAI Chat, OpenAI Responses, and Anthropic Messages APIs with streaming, tools, reasoning effort, vision (`--no-vision` opts out), `--lora`, [`--ablate`](docs/ABLITERATED.md), and up to 16 sessions.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model dashboard and gateway.

## Read more

- [Qwen4-35B-A3B](docs/QWEN4.md), [GLM-5.3-Flash](docs/GLM5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key.
- [Updates](docs/UPDATES.md): update with `build/crucible update` or `./crucible update` (`--check` reads GitHub only; automatic rollback on failure).

This is research software for one GPU architecture.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
**Model licenses:** Apache-2.0 for Qwen4 and Inkling-2-Mini, MIT for GLM-5.3-Flash and DeepSeek-V4.1-Flash, Qwen Community License 1.0 for Qwen3.8-Flash-Next, and Mistral 5 Ecosystem Open-Weight License for NemoChonk-Nano-95B-A7B-Preview.
Read [model licenses](docs/THIRD_PARTY.md#model-weights) before downloading.
This repository includes no weights.
