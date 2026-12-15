# Crucible

A native C++/HIP and Rust EXL3 inference engine for AMD Strix Halo (`gfx1151`).
It serves OpenAI and Anthropic APIs with exact speculative decoding and a tiered memory/SSD KV cache.

| Model | Pack & Memory | Speed (greedy / sampled, tok/s) |
|---|---|---|
| **[Qwen4-35B-A3B](docs/QWEN4.md)** | EXL3 **`4.08`**, `5.05 bpw`<br>96 to 128 GB · 1M ctx | `v0.44.23`<br>16K prefill: **4,513**<br>1-stream: **113.6 / 107.9**<br>16-stream: **470.2 / 462.1** |
| **[Qwen3.8-Flash-Next](docs/QUICKSTART.md)** | EXL3 `3.05`, **`4.05`**, `4.18 bpw`<br>96 to 128 GB · 524K ctx | `v0.44.23`<br>16K prefill: **2,372**<br>1-stream: **74.9 / 72.5**<br>8-stream: **169.2 / 169.6** |
| **[Inkling-2-Mini](docs/BENCHMARKS.md)** | EXL3 **`4.09`**, `5.10 bpw`<br>96 GB · 128K ctx | `v0.44.23`<br>16K prefill: **1,026**<br>1-stream (`--dflash`): **91.1 / 87.9**<br>8-stream (`--dflash`): **192.4 / 156.6** |
| **[GLM-5.3-Flash](docs/GLM5.md)** | EXL3 **`2.60 bpw`** (vision)<br>128 GB · 1M ctx | `v0.44.23`<br>16K prefill: **683**<br>1-stream (MTP-3): **27.0 / 24.2**<br>4-stream (MTP-3): **42.8 / 40.5** |
| **[DeepSeek-V4.1-Flash](docs/DEEPSEEK_V41_DESIGN.md)**<br>1017 | EXL3 **`1.68 bpw`**<br>128 GB UMA + 189 GiB NVMe Engram<br>262K / 1M ctx (design) | **`v0.44.28`**<br>16K prefill: **475** (64K: **451**)<br>1-stream AR: **21.9 / 20.8**<br>1-stream DSpark 5: **28.5 / 26.4** |

## Install and serve

**One archive.** Install the server and all five model plugins (SHA-256 verified):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Serve a model.** It detects the family, sets its model ID, and fits UMA slots (`--vision`, `--lora`):

```sh
build/crucible serve <checkpoint-or-hf-repo> --port 8790
```

**Build from source** with ROCm 10.2:

<!-- results:start clone -->
```sh
git clone --branch v0.44.28 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

Send a test request:

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}]}'
```

[Setup guide](docs/QUICKSTART.md) · [Service](docs/QUICKSTART.md#run-as-a-service) · [Docker](docs/DOCKER.md) · [Clients](docs/OPENAI_CLIENTS.md) · [Upgrades](docs/UPDATES.md#upgrade-to-the-release-bundle)

## What you need

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`). Use 96 or 128 GB as shown above.
- **OS:** Linux x86_64 (`GLIBC >= 2.36`).
- **ROCm:** Built with ROCm 10.2. `./crucible setup` installs the private ROCm 10.2 runtime.
- **GPU memory:** Two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#step-2-let-the-gpu-use-the-memory)).
- **Disk:** 31 to 125 GB per model or 305 GiB for DeepSeek on NVMe. Reserve up to 200 GiB for KV cache.

## Greedy vs sampled

Greedy (`T=0`) picks one top token per step and can trap reasoning models in loops.
We publish greedy ceilings beside daily vendor-sampled speeds (default since `v0.44.8`).
Cold prefill holds `140 W` boost (`2.7 GHz`), while decode saturates memory bandwidth at `103 to 138 W` (`2.9 GHz`).
See every arm, power draw, and clock in [Benchmarks](docs/BENCHMARKS.md).

## Benchmarks

### Unified v0.44.23 sweep (four families)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=1) 113.6 greedy / 107.9 sampled; Flash-Next 4.05 (C=1) 74.9 greedy / 72.5 sampled; Inkling-2 4.09 (B=1) 91.1 greedy / 87.9 sampled; GLM-5.3 2.60 (C=1) 27.0 greedy / 24.2 sampled. v0.44.23, Dec 14, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=16) 470.2 greedy / 462.1 sampled; Flash-Next 4.05 (C=8) 169.2 greedy / 169.6 sampled; Inkling-2 4.09 (B=8) 192.4 greedy / 156.6 sampled; GLM-5.3 2.60 (C=4) 42.8 greedy / 40.5 sampled. v0.44.23, Dec 14, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across four model families, in tokens per second: Qwen4-35B 4.08 HQ 4,513; Flash-Next 4.05bpw 2,372; Inkling-2 SAGE 4.09 1,026; GLM-5.3 sc_2.60bpw 683. v0.44.23, Dec 14, 2026."></picture>
</p>

<sub>As of v0.44.23 (Dec 14, 2026): Radeon 8060S, ROCm 10.2, performance, greedy and vendor-sampled.</sub>

Full raw data in [Benchmarks](docs/BENCHMARKS.md) and [results.json](docs/results.json).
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

- The Rust `crucible` binary loads C++20 ROCm/HIP EXL3 plugins (`libcrucible_*.so`) in-process. The source includes experimental `Qwen4-27B` code.
- Exact speculative decoding (MTP and DFlash2): the target model verifies every draft token ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Tiered memory and SSD KV cache for fast multi-turn conversation resume across restarts.
- OpenAI Chat, OpenAI Responses, and Anthropic Messages APIs with streaming, tools, reasoning effort, `--vision`, `--lora`, and up to 16 sessions.
- [Kiln](https://github.com/jaedync/crucible-kiln): multi-model dashboard and gateway.

## Read more

- [Qwen4-35B-A3B](docs/QWEN4.md), [GLM-5.3-Flash](docs/GLM5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key.
- [Updates](docs/UPDATES.md): update with `./crucible update` (`./crucible update --check` checks GitHub without changing files; automatic rollback on failure).

This is research software for one GPU architecture.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
**Model licenses:** Apache-2.0 for Qwen4 and Inkling-2-Mini, MIT for GLM-5.3-Flash and DeepSeek-V4.1-Flash, Qwen Community License 1.0 for Qwen3.8-Flash-Next.
Read [model weight licenses](docs/THIRD_PARTY.md#model-weights) before downloading weights.
This repository does not include weights.
