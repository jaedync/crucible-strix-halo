<p>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/crucible-banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/img/crucible-banner-light.svg">
  <img alt="Crucible: LLM inference for AMD Strix Halo" src="docs/img/crucible-banner-light.svg" width="838">
</picture>
</p>

Crucible is a native C++/HIP and Rust inference engine for AMD Strix Halo (`gfx1151`).

| Model | Pack (bold = measured) | 16K prefill<br>(tok/s) | 1 stream<br>T=0 / sampled (tok/s) | Copy (T=0)<br>(tok/s) | Multi-stream<br>T=0 / sampled (tok/s) |
|---|---|---:|---:|---:|---:|
| **[NemoChonk Nano (Mistral 5 Nano)](docs/models/nemochonk.md)**<br>MTP-5/3 | **`full-k54`** + 4-to-6-bit GDP native prefill (vision)<br>96 to 128 GB · 1M ctx | **3,472** | **91.6 / 84.9** | **135.8** | **205.9 / 191.1**<br>8 streams |
| **[Qwen 4 35B](docs/models/qwen4.md)**<br>MTP-7 | EXL3 **`4.08 HQ`**, `4.5`, `5.05 bpw` (vision)<br>64 to 128 GB · 1M ctx | **4,673** | **126.2 / 117.9** | **365.4** | **513.4 / 467.7**<br>16 streams |
| **[Qwen 3.8 Flash Next](docs/models/flash-next.md)**<br>MTP-7 | EXL3 `3.05`, **`4.05`**, `4.18 bpw` (vision)<br>96 to 128 GB · 262K native (`524K` YaRN, no `--state-dir`) | **2,367** | **81.2 / 77.7** | **196.6** | **177.3 / 170.7**<br>8 streams |
| **[GLM 5.3 Flash](docs/models/glm5.md)**<br>MTP-3 | EXL3 `2.60` (default `glm5`), **`91 GB`** (`2.32 bpw`, `glm5-91g`, vision)<br>128 GB · 1M ctx | **762** | **30.7 / 29.9** | **63.6** | **48.7 / 47.4**<br>4 streams |
| **[DeepSeek V4.1 Flash](docs/models/deepseek.md)**<br>DSpark 5 | EXL3 `1.68`, **`1.60`**, `1.55 bpw` (vision)<br>128 GB + 189 GiB NVMe · 1M ctx | **1,136** | **36.3 / 27.7** | **59.3** | **84.0 / 72.7**<br>8 streams |
| **[Inkling-2-Mini](docs/models/inkling2.md)**<br>DFlash2 · `v0.44.28` | EXL3 **`4.09 SAGE`**, `5.10 bpw`<br>64 to 128 GB · 1M ctx | **1,025** | **92.1 / 87.6** | **122.6**<br>`--dflash`, `v0.46.7` | **190.7 / 156.4**<br>8 streams |
| **[Muse-Glimmer-1.5-30B](docs/models/muse-glimmer.md)**<br>DFlash2 · `v0.56.0` | EXL3 **`4.0 SC`** (`--vision`)<br>64 to 128 GB · 1M ctx | **586** | **41.8** (`T=0`)<br>linear (`45.4` tree, `T=1`) | - | **93.9** (`T=0`)<br>4 streams |
| **[Hy4.1-flash](docs/models/hy4flash.md)**<br>DFly2-LC · `v0.62.0` | EXL3 **`4.10`**, `4.07 bpw` (vision)<br>128 GB + 31 GiB NVMe · 1M ctx | **741**<br>`v0.60.0` | **47.6** (`T=0`)<br>`55.1` BF16 draft | - | **67.2** (`T=0`)<br>4 streams |

<sub>Radeon 8060S, ROCm 10.2, performance profile. Top five rows: v0.58.2 sweep (Dec 25, 2026); Copy uses `--lookup 7`.</sub>

## Install and serve

Install the prebuilt release into `~/crucible` (SHA-256 checked, binaries only):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

List fitting models, serve one, or update in `~/crucible` (setup adds NemoChonk `full-k54`):

```sh
./crucible models
./crucible serve nemochonk   # stock trunk; setup adds full-k54 (64 GB: qwen4)
./crucible update
```

Build from source on system ROCm 10.2:

<!-- results:start clone -->
```sh
git clone --branch v0.63.0 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

[Setup](docs/QUICKSTART.md) · [Build](docs/BUILD.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (`gfx1151`), 64 to 128 GB unified memory.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`), Python 3.12+ for `./crucible` (`build/crucible` skips Python).
- **ROCm:** System ROCm 10.2 (builds), or `./crucible setup --yes --model none --private-runtime yes`.
- **GPU memory:** Two kernel parameters ([setup steps](docs/QUICKSTART.md#gpu-memory-kernel-parameters)).
- **Disk:** 16 to 125 GB (DeepSeek 328 to 333 GB), 64 (`serve`) or 200 GiB (`setup`) KV cache.

## Benchmarks

### Unified five-family sweep

<!-- results:start sweep -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 91.6 greedy / 84.9 sampled; Qwen4-35B (C=1) 126.2 greedy / 117.9 sampled; Flash-Next (C=1) 81.2 greedy / 77.7 sampled; GLM-5.3 (C=1) 30.7 greedy / 29.9 sampled; DeepSeek-V4.1 (C=1) 36.3 greedy / 27.7 sampled. v0.58.2, Dec 25, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 205.9 greedy / 191.1 sampled; Qwen4-35B (C=16) 513.4 greedy / 467.7 sampled; Flash-Next (C=8) 177.3 greedy / 170.7 sampled; GLM-5.3 (C=4) 48.7 greedy / 47.4 sampled; DeepSeek-V4.1 (C=8) 84.0 greedy / 72.7 sampled. v0.58.2, Dec 25, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk full-k54 3,472; Qwen4-35B 4.08 4,673; Flash-Next 4.05 2,367; GLM-5.3 91 GB 762; DeepSeek-V4.1 1.60 1,136. v0.58.2, Dec 25, 2026."></picture>
</p>

<sub>As of v0.58.2 (Dec 25, 2026): Radeon 8060S, ROCm 10.2, performance profile.</sub>
<!-- results:end sweep -->

Greedy (`T=0`) selects the top token; sampled uses each family's vendor preset.

[Benchmarks and method](docs/BENCHMARKS.md) · [Chart data](docs/results.json) · [Long context](docs/LONG_CONTEXT.md) · [History](docs/HISTORY.md) · [Rivals](docs/RIVALS.md)

## Features

- Rust server loads C++20/HIP EXL3 and native MXFP4 plugins (`libcrucible_*.so`) in-process.
- Target-verified speculative decoding (MTP, DSpark, DFlash2, and DFly2-LC; [Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Paged GPU KV pool with prefix sharing, LIFO pause and resume, and SSD spill.
- OpenAI Chat, Responses, and Anthropic Messages APIs with vision, `--lora`, and up to 16 streams.
- Built-in [Prime mode](docs/PRIME.md) (`<model>-prime`) and opt-in [abliterated sidecars](docs/ABLITERATED.md) (`--ablate`) with isolated prefix caches.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model gateway and dashboard.

## Read more

- [All documents](docs/README.md): full guide index, per-model guides, and design notes.
- [Quick start](docs/QUICKSTART.md), [Server](docs/SERVER.md), [Benchmarks](docs/BENCHMARKS.md), and [Build](docs/BUILD.md): setup, API options, methodology, and source builds.
- [Why Crucible](docs/WHY_CRUCIBLE.md) and [Architecture](docs/ARCHITECTURE.md): design choices, modules, and exactness rules.
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md): binds `127.0.0.1` by default; public binds require `./crucible api-key`.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
NemoChonk uses Mistral 5 Open-Weight. Qwen 4, Inkling, and Muse-Glimmer use Apache-2.0.
Flash Next uses Qwen Community 1.0. GLM 5.3 and DeepSeek use MIT. Hy4.1-flash uses Tencent HY.
See [model licenses](docs/THIRD_PARTY.md#model-weights). Crucible distributes no weights.
