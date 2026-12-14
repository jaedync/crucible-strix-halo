# Crucible

A zero-Python EXL3 and FP8 inference engine for AMD Strix Halo (`gfx1151`) with a unified server and per-family ROCm/HIP plugins.
It serves OpenAI and Anthropic APIs with speculative decoding and a memory and SSD cache.

| Model family | Formats and memory | Latest speed (greedy / vendor-sampled) |
|---|---|---|
| **Qwen4-35B-A3B** | EXL3 (4.08 HQ, 5.05 bpw), FP8, opt-in `q8-q4_1` KV · 96 to 128 GB · 1M | [Guide](docs/QWEN4.md) · `4.08 HQ` (`v0.44.22` sweep): `4,389 / 4,517 / 4,449` prefill (`4K/16K/32K`), `113.5 / 108.0` (`C=1`), `374.9 / 393.8` (`C=12`), `439.4 / 449.3` (`C=16`); `q8-q4_1` KV (`-9.65 GiB` at `C=16 256K`) |
| **GLM-5.3-Flash** | EXL3 `sc_2.60bpw` (101.4 GiB, vision) · 128 GB · 1M | [Guide](docs/GLM5.md) · `sc_2.60bpw` (`v0.44.22` sweep): `676` prefill (`16K`), `23.1 / 20.4` (`C=1` MTP-3), `39.0 / 35.5` (`C=4` MTP-3, `161.1 ms/pass` sampled), `31 s` load |
| **Qwen3.8-Flash-Next** | EXL3 ([`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3): `3.05bpw_h5_ng5`, `4.05bpw_h6_ng6`, `4.18bpw_h6_ng8`) · 96 to 128 GB · 262K / 524K | [Setup](docs/QUICKSTART.md) · `4.05` (`v0.44.22` sweep): `2,268 / 2,263` prefill (`16K/32K`), `70.9 / 72.4` (`C=1`), `126.8 / 128.6` (`C=4`), `162.1 / 154.4` (`C=8`) |
| **Inkling-2-Mini** | EXL3 (`4.09`, `sc_5.10`), Native NVFP4/MXFP8, `--dflash` · 96 GB | [Benchmarks](docs/BENCHMARKS.md) · `SAGE 4.09` + `--dflash` (`v0.44.22` sweep): `1,108 / 1,024 / 900` prefill (`4K/16K/32K`), `49.0 / 48.5` (`B=1` AR), `88.8 / 85.0` (`B=1` `--dflash`; `142.0 / 134.9` math), `153.6 / 147.0` (`B=8` `--dflash`) |
| **Source-build** | Qwen4-27B, HY4-Flash | [Benchmarks](docs/BENCHMARKS.md) · [Changelog](CHANGELOG.md) · [Architecture](docs/ARCHITECTURE.md) |

## Install and serve

**One archive.** Install the server and four plugins (SHA-256 verified):

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Serve any model.** The server detects the family, sets its model ID, and fits UMA slots (`--vision`, `--lora`):

```sh
build/crucible serve <checkpoint-or-hf-repo> --port 8790
```

**Build from source.** Compilation takes about 16 minutes with ROCm 7.2.4; `./crucible setup` runs Flash-Next setup:

<!-- results:start clone -->
```sh
git clone --branch v0.44.22 https://github.com/jaedync/crucible-strix-halo.git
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

- **Hardware:** AMD Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`), 96 GB memory (Qwen4-35B-A3B, Flash-Next `3.05`) or 128 GB (GLM-5.3-Flash, Flash-Next `4.05`/`4.18`).
- **OS:** Linux x86_64. Serving needs zero Python.
- **ROCm:** built with ROCm 10.2; runs on 10.2 (recommended), 10.1, and 7.2.4.
- **GPU memory:** two kernel parameters expose unified memory to the GPU ([setup steps](docs/QUICKSTART.md#step-1-rocm-the-hip-compiler-and-gpu-access)).
- **Disk:** SSD with 31 to 125 GB per model and up to 200 GiB for the conversation cache.

## Greedy vs sampled

Greedy (`T=0`) is myopic: picking one top token every step traps reasoning models in loops.
We publish greedy ceilings beside daily vendor-sampled speeds (default since `v0.44.8`).
Cold prefill holds `140 W` boost (`2.7 GHz`), while decode hits memory bandwidth at `103 to 138 W` (`2.9 GHz`).
See all measured arms, watts, and clocks in [Benchmarks](docs/BENCHMARKS.md).

## Benchmarks

### Unified v0.44.22 sweep (all four families)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-c1-dark.svg"><img src="docs/img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=1) 113.5 greedy / 108.0 sampled; Flash-Next 4.05 (C=1) 70.9 greedy / 72.4 sampled; Inkling-2 4.09 (B=1) 88.8 greedy / 85.0 sampled; GLM-5.3 2.60 (C=1) 23.1 greedy / 20.4 sampled. v0.44.22, Dec 13, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-decode-batch-dark.svg"><img src="docs/img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: Qwen4 4.08 (C=16) 439.4 greedy / 449.3 sampled; Flash-Next 4.05 (C=8) 162.1 greedy / 154.4 sampled; Inkling-2 4.09 (B=8) 153.6 greedy / 147.0 sampled; GLM-5.3 2.60 (C=4) 39.0 greedy / 35.5 sampled. v0.44.22, Dec 13, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/sweep-prefill-16k-dark.svg"><img src="docs/img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across four model families, in tokens per second: Qwen4-35B 4.08 HQ 4,517; Flash-Next 4.05bpw 2,268; Inkling-2 SAGE 4.09 1,024; GLM-5.3 sc_2.60bpw 676. v0.44.22, Dec 13, 2026."></picture>
</p>

<sub>As of v0.44.22 (Dec 13, 2026): Radeon 8060S, ROCm 10.2, performance, greedy and vendor-sampled.</sub>

[Qwen4](docs/QWEN4.md) (`4.08 HQ`): 439.4 / 449.3 (`C=16`), 4,517 `16K`.
[GLM5](docs/GLM5.md) (`sc_2.60bpw`): 39.0 / 35.5 (`C=4`), 676 `16K`.
Inkling-2 (`SAGE 4.09`): 153.6 / 147.0 (`B=8`), 1,024 `16K` ([results.json](docs/results.json)).

### Qwen3.8-Flash-Next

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

`v0.44.22` (`4.05`): 162.1 / 154.4 (`C=8`), 126.8 / 128.6 (`C=4`), 70.9 / 72.4 (`C=1`), 2,268 `16K`. [Benchmarks](docs/BENCHMARKS.md) · [Long context](docs/LONG_CONTEXT.md) · [Method](docs/RESULTS.md) · [Rivals](docs/RIVALS.md)

## Features

- Per-family C++20 ROCm/HIP plugins (`libcrucible_*.so`) for EXL3 and FP8, loaded in-process by `build/crucible`.
- Exact speculative decoding (MTP and DFlash2): the target model verifies every draft token ([Qwen4 limits](docs/QWEN4.md#batch-exactness)).
- Tiered memory and SSD conversation cache for fast multi-turn resume across restarts.
- OpenAI Chat, OpenAI Responses, and Anthropic Messages APIs with streaming, tools, reasoning effort, `--vision`, `--lora`, and up to 16 sessions.
- `./crucible` CLI for setup, host checks, systemd service, rollback updates, and removal.
- [Kiln](https://github.com/jaedync/crucible-kiln), a dashboard and OpenAI-compatible gateway.

## Read more

- [Qwen4-35B-A3B](docs/QWEN4.md), [GLM-5.3-Flash](docs/GLM5.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md), and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): changes and known limits for each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` without TLS or a key; public binds require a key.
- [Updates](docs/UPDATES.md): the server checks GitHub for newer releases every 24 hours (`--no-update-check` disables this).

This is research software for one GPU architecture. It is not a production service.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
**Model weights carry each upstream family's license** (Apache-2.0 for Qwen4 and Inkling 2 Mini, MIT for GLM-5.3-Flash, Qwen Community License 1.0 for Qwen3.8-Flash-Next).
Read [model weight licenses](docs/THIRD_PARTY.md#model-weights) before you download weights.
This repository does not include weights.
