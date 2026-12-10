# Crucible

An inference engine for EXL3 and FP8 models on AMD Strix Halo (Ryzen AI Max+ 395, 128 GB).
It serves GLM-5.3-Flash, Qwen4-35B-A3B, and Qwen3.8-Flash-Next with speculative decoding and a memory and SSD conversation cache.

<!-- results:start charts -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-by-context-dark.svg"><img src="docs/img/prefill-by-context-light.svg" width="412" alt="Line chart: Cold prefill by context length, in tokens per second: 4.05 bpw from 1,978 at 32K to 1,753 at 250K; 3.05 bpw from 1,996 at 32K to 1,785 at 250K. v0.40.0, Nov 27 to 28, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/decode-by-context-dark.svg"><img src="docs/img/decode-by-context-light.svg" width="412" alt="Line chart: Decode by context length, in tokens per second: 4.05 bpw from 65.4 at 32K to 63.6 at 250K; 3.05 bpw from 77.4 at 32K to 71.0 at 250K. v0.40.0, Nov 27 to 28, 2026."></picture>
</p>

<sub>1 session, default configuration, balanced power profile, v0.40.0 (Nov 27 to 28, 2026). No new run for v0.44.1.</sub>
<!-- results:end charts -->

## Qwen4-35B-A3B

EXL3 (`4.08`, `5.05 bpw`) and FP8 to 1M context with tools, reasoning effort, and vision.

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen4-prefill-by-context-dark.svg"><img src="docs/img/qwen4-prefill-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Prefill (whole-prompt avg), average over the whole prompt (median of the 3 workloads (prose, code, copy), 1 run each; performance profile, ROCm 7.2.4) in tokens per second: 5.05 bpw from 3,358 at 4K to 1,908 at 1M; FP8 from 1,385 at 4K to 1,059 at 1M. v0.42.6, Dec 4, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/qwen4-decode-by-context-dark.svg"><img src="docs/img/qwen4-decode-by-context-light.svg" width="412" alt="Line chart: Qwen4-35B-A3B: Decode at depth, greedy decode speed at this context depth (5.05 bpw · K8 MTP + lookup, --spec 7 --lookup 7), in tokens per second: copy from 178.3 at 4K to 140.5 at 1M; code from 107.7 at 4K to 73.7 at 1M; prose from 69.4 at 4K to 55.6 at 1M. v0.42.6, Dec 4, 2026."></picture>
</p>

<sub>Radeon 8060S, ROCm 7.2.4, performance profile, greedy (T=0), `--spec 7 --lookup 7`, v0.42.6 (Dec 4, 2026).</sub>

At 1M, `5.05 bpw` EXL3 (K8 MTP + lookup): 1,908 tok/s whole-prompt avg prefill, median of the 3 workloads (prose, code,
copy), 1 run each; 140.5 tok/s copy decode. [Qwen4 guide](docs/QWEN4.md).

## Install

<!-- The two ways below are whole blocks. To change their order, move one block above the other; no other edit. -->
**One command.** It downloads the release engine (about 25 MB) and checks its sha256.

```sh
curl -fsSL https://raw.githubusercontent.com/jaedync/crucible-strix-halo/main/install.sh | bash
```

**Build from source.** It takes about 16 minutes with the ROCm 7.2.4 compiler
([steps](docs/QUICKSTART.md#step-4-build-the-engine)).

<!-- results:start clone -->
```sh
git clone --branch v0.44.1 https://github.com/jaedync/crucible-strix-halo.git
cd crucible-strix-halo
./crucible setup
```
<!-- results:end clone -->

Setup checks the machine, downloads the model (about 107 GB), starts the server and sends a test request. Then send
your own:

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"crucible","messages":[{"role":"user","content":"Say hello."}]}'
```

Read more: [setup guide](docs/QUICKSTART.md) · [service](docs/QUICKSTART.md#run-as-a-service) ·
[Docker](docs/DOCKER.md) · [clients](docs/OPENAI_CLIENTS.md) · [updates](docs/UPDATES.md)

## What you need

- **Machine:** Ryzen AI Max+ 395 (Radeon 8060S, gfx1151), 128 GB memory (96 GB for 3.05 or Qwen4).
- **System:** Linux x86_64, zero Python to serve.
- **ROCm:** built with ROCm 7.2.4; runs on ROCm 10.1 (recommended) and 7.2.4.
- **GPU memory:** two kernel parameters expose system memory to the GPU. Setup asks `yes` first.
- **Disk:** SSD with 31 to 125 GB per model and up to 200 GiB for the conversation cache.

[Setup steps 1 and 2](docs/QUICKSTART.md#step-1-rocm-the-hip-compiler-and-gpu-access)

## Configurations

Setup installs the pack [`4.05bpw_h6_ng6`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/4.05bpw_h6_ng6).
`--pack 3.05` installs [`3.05bpw_h5_ng5`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/3.05bpw_h5_ng5),
faster, lower [quality](docs/QUALITY.md). `--pack 4.18` installs
[`4.18bpw_h6_ng8`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3/tree/4.18bpw_h6_ng8), 4.05 quality, slower, 128 GB only.
`./crucible setup --layout NAME` sets the sessions:

- `default`: 4 sessions of 262,144 tokens.
- `long`: 1 session of 524,288 tokens and 2 of 262,144.
- `two-long`: 2 sessions of 524,288 tokens.

Each needs about 28 GB of GPU memory for the sessions. Up to 262,144 tokens, all three give the same
tokens. A longer request uses YaRN. Measured in `long`:

<!-- results:start long -->
| `long`, 4.05 pack | 250,000 tokens | 490,000 tokens (YaRN) |
|---|---:|---:|
| Cold prompt: first token | 142.6 s | 326.9 s |
| Cold prompt: prefill | 1,752.9 tok/s | 1,495.5 tok/s |
| Decode, code | 61.9 tok/s | 65.6 tok/s |

<sub>v0.40.0, measured Nov 28, 2026: 1 run, balanced power profile. No new run for v0.44.1.</sub>
<!-- results:end long -->

Read more: [long context](docs/LONG_CONTEXT.md)

## Speed by release

<!-- results:start releases -->
<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/prefill-by-release-dark.svg"><img src="docs/img/prefill-by-release-light.svg" width="412" alt="Line chart: Cold prefill of a 32K prompt, by release, in tokens per second: 4.05 bpw from 1,741 at v0.30.0 to 1,972 at v0.40.0; 3.05 bpw from 1,843 at v0.30.0 to 1,982 at v0.40.0. Oct 31 to Nov 28, 2026."></picture>
</p>

<sub>Each release ran with the settings of its own time, balanced power profile. No new run for v0.44.1.</sub>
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

<sub>v0.40.0 (Nov 27, 2026): median of 6 texts (decode: mean, 3 runs a text), balanced. No new run for v0.44.1.</sub>
<!-- results:end table -->

The 4-session row uses warm prompts and the all-4 window. 4 sessions, one new 32K prompt: last first token after 17.4 s (was 79.5 s).

[Method](docs/RESULTS.md) · [History](docs/HISTORY.md) ·
[Rivals](docs/RIVALS.md) · [Development](docs/how-it-got-fast.md)

## Features

- Custom C++20 ROCm/HIP kernels for EXL3 and FP8.
- Exact speculative decoding: the model checks every draft token (Flash-Next bit-exact; Qwen4 greedy 32/32, [limits](docs/QWEN4.md#batch-exactness)).
- Tiered memory and SSD conversation cache for fast multi-turn resume after restarts.
- OpenAI-compatible API with streaming, tool calls, reasoning effort, and vision, up to 8 sessions.
- `./crucible` handles setup, checks, service, rollback updates, and removal.
- [Kiln](https://github.com/jaedync/crucible-kiln), a dashboard and OpenAI-compatible gateway.

## Read more

- [GLM-5.3-Flash](docs/GLM5.md), [Qwen4-35B-A3B](docs/QWEN4.md), [Why Crucible](docs/WHY_CRUCIBLE.md), [Architecture](docs/ARCHITECTURE.md), [Server](docs/SERVER.md) and [all documents](docs/README.md).
- [Changelog](CHANGELOG.md): the changes and the known limits of each release.
- [Security](SECURITY.md) and [remote access](docs/REMOTE_ACCESS.md). The server listens on `127.0.0.1` with no key
  and no TLS. A key is required for a public address, except in the Docker image.
- [Updates](docs/UPDATES.md): once in 24 hours the server asks GitHub if a newer release exists.
  `--no-update-check` turns this off.

This is research software for one GPU architecture. It is not a production service.

## Licenses

The engine uses Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). **The model weights use other terms:** the Qwen
Community License 1.0, with more conditions for commercial use. Read the
[model license note](docs/THIRD_PARTY.md#model-weights) before you download a pack. This repository does not include
the weights.
