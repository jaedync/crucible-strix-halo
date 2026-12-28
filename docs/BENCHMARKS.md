# Benchmarks

## Status and hardware

These results come from one test machine, a Framework Desktop with a Ryzen AI Max+ 395 and 128 GB of shared LPDDR5X memory.
The GPU is a Radeon 8060S, gfx1151, with 40 compute units.
[Calibration](CALIBRATION.md) records the measured limits and host setup.

The [README](../README.md) shows the `v0.58.2` five-family sweep and the `v0.58.2` verbatim copy sweep.
The five families are `NemoChonk Nano`, `Qwen 4 35B`, `Qwen 3.8 Flash Next`, `GLM 5.3 Flash`, and `DeepSeek V4.1 Flash`.
Compare rates only for the same prompts, pack, settings, and stream count. Some earlier tables cite commits from private development branches.

## Unified v0.58.2 sweep (five families)

As of `v0.58.2` (Dec 25, 2026, commit `4450205`), we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2).
The host ran Linux `7.2.11-arch1-1` in the `performance` profile (`120 W` sustained, `140 W` boost).
All six release binaries (`crucible` and the five model plugins) matched the `v0.58.2` `manifest.json` SHA-256 hashes.
Every decode, source-code prefill, and verbatim copy rate is the median of 3 runs (`--conversation-cache-mib 0` unless stated otherwise).
Greedy decoding (`T=0`) selects the highest-probability token at each step.
Sampled decoding uses each family's vendor sampling preset.
Multi-stream rates report aggregate decode throughput across active streams.
Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code from commit `4450205` with unique nonces and `cache_control: "bypass"` (`cached=0`).
All five families ran with shipped `v0.58.2` defaults (`--lookup 0`).
NemoChonk Nano used the unified default `full-k54` EXL3 trunk with lossless `native_prefill` and `16,384`-row passes.
See [results.json](results.json) for full artifact hashes, corpus hashes, sampling presets, and telemetry.

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-decode-c1-dark.svg"><img src="img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 91.6 greedy / 84.9 sampled; Qwen4-35B (C=1) 126.2 greedy / 117.9 sampled; Flash-Next (C=1) 81.2 greedy / 77.7 sampled; GLM-5.3 (C=1) 30.7 greedy / 29.9 sampled; DeepSeek-V4.1 (C=1) 36.3 greedy / 27.7 sampled. v0.58.2, Dec 25, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-decode-batch-dark.svg"><img src="img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 205.9 greedy / 191.1 sampled; Qwen4-35B (C=16) 513.4 greedy / 467.7 sampled; Flash-Next (C=8) 177.3 greedy / 170.7 sampled; GLM-5.3 (C=4) 48.7 greedy / 47.4 sampled; DeepSeek-V4.1 (C=8) 84.0 greedy / 72.7 sampled. v0.58.2, Dec 25, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-prefill-16k-dark.svg"><img src="img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk full-k54 3,472; Qwen4-35B 4.08 4,673; Flash-Next 4.05 2,367; GLM-5.3 91 GB 762; DeepSeek-V4.1 1.60 1,136. v0.58.2, Dec 25, 2026."></picture>
</p>

### Five-family decode rates (`v0.58.2`, 3-run medians, shipped `--lookup 0` defaults)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `full-k54` + native prefill | 1 | MTP-5/3 | 91.58 | 84.91 | 113.5 / 111.6 | 2,897 / 2,890 |
| NemoChonk Nano (Mistral 5 Nano) | `full-k54` + native prefill | 8 | MTP-5/3 | 205.89 | 191.14 | 119.5 / 119.9 | 2,830 / 2,765 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 126.22 | 117.88 | 115.7 / 112.4 | 2,900 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 513.42 | 467.67 | 122.4 / 125.6 | 2,898 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.15 | 77.74 | 123.2 / 121.9 | 2,899 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 177.30 | 170.71 | 124.4 / 127.1 | 2,899 / 2,899 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 30.65 | 29.91 | 113.1 / 113.3 | 2,898 / 2,867 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 48.74 | 47.35 | 133.3 / 129.8 | 2,891 / 2,809 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 1 | DSpark 5 | 36.25 | 27.65 | 118.2 / 119.7 | 2,799 / 2,726 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 8 | DSpark 5 | 83.96 | 72.70 | 140.5 / 135.6 | 2,694 / 2,608 |

### Five-family cold source prefill (`v0.58.2`, 3-run medians, `cached=0`)

| Model | 16K source (tok/s) | 16K TTFT (s) | 32K source (tok/s) | 32K TTFT (s) | Mean power 16K/32K (W) |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | 3,471.94 | 4.719 | 3,337.87 | 9.817 | 142.3 / 139.8 |
| Qwen 4 35B | 4,673.21 | 3.506 | 4,547.70 | 7.205 | 141.1 / 140.3 |
| Qwen 3.8 Flash Next | 2,366.73 | 6.923 | 2,310.86 | 14.180 | 141.8 / 139.7 |
| GLM 5.3 Flash (`91 GB`) | 762.49 | 21.488 | 744.14 | 44.034 | 140.0 / 128.7 |
| DeepSeek V4.1 Flash (`1.60 bpw`) | 1,135.71 | 14.426 | 1,132.30 | 28.939 | 139.0 / 134.3 |

### Five-family verbatim copy (`v0.58.2`, `T=0`, `--lookup 7`, `256` output tokens)

All five families reproduced the same deterministic 85-line `engine/runtime/conversation_cache.h` C++ block (`prompt_sha256` `7f4918e1058b`, 3-run medians).
NemoChonk closed `[THINK][/THINK]` via `/v1/completions` token IDs (`0` reasoning tokens).
`GLM 5.3 Flash` emitted `28` reasoning tokens before the copy; the other four families emitted `0`.

| Model | Measured pack | Speculative mode | Copy `T=0` median (tok/s) | Trials (tok/s) |
|---|---|---|---:|---|
| **NemoChonk Nano (Mistral 5 Nano)** | `full-k54` + native prefill | `--lookup 7` (`[THINK][/THINK]` closed) | **135.8** | `135.76 / 135.19 / 135.85` |
| **Qwen 4 35B** | EXL3 `4.08 HQ` | `--lookup 7` | **365.4** | `374.85 / 365.40 / 364.94` |
| **Qwen 3.8 Flash Next** | EXL3 `4.05` | `--lookup 7` | **196.6** | `195.53 / 196.63 / 196.72` |
| **GLM 5.3 Flash** | EXL3 `91 GB` (`2.32 bpw`) | `--lookup 7` | **63.6** | `62.47 / 63.65 / 63.58` |
| **DeepSeek V4.1 Flash** | EXL3 `1.60` | `--lookup 7` | **59.3** | `58.84 / 59.43 / 59.30` |

## Unified v0.53.0 sweep (five families, historical)

As of `v0.53.0` (Dec 22, 2026, commit `10260e8`), we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2, Linux `7.2.11-arch1-1`, performance profile: 120 W sustained, 140 W boost).
All six release binaries (`crucible` and the five model plugins) matched the `v0.53.0` `manifest.json` SHA-256 hashes.
Every decode, source-code prefill, and verbatim copy rate is the median of 3 runs (`--conversation-cache-mib 0` unless stated otherwise).
Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code from commit `10260e8` with unique nonces and `cache_control: "bypass"` (`cached=0`).
NemoChonk Nano ran with explicit `--lookup 7` and default MTP on 512-token prose, Python code, and math prompts (`C=1` and `C=4`) and 256-token 8-prompt bursts (`C=8`). NemoChonk ships with default `--lookup 0`.

### Five-family decode rates (`v0.53.0`, 3-run medians)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 1 | MTP-5/3 + `--lookup 7` | 97.48 | 93.39 | 112.0 / 114.1 | 2,900 / 2,900 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 4 | MTP-5/3 + `--lookup 7` | 170.28 | 168.29 | 126.0 / 126.8 | 2,899 / 2,899 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 8 | MTP-5/3 + `--lookup 7` | 220.96 | 218.53 | 137.1 / 124.7 | 2,891 / 2,884 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 126.00 | 117.46 | 121.8 / 120.6 | 2,898 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 509.47 | 464.72 | 126.8 / 129.7 | 2,889 / 2,891 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.11 | 77.47 | 127.9 / 127.0 | 2,898 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 173.23 | 164.59 | 128.9 / 130.3 | 2,879 / 2,881 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 30.40 | 28.41 | 116.7 / 119.2 | 2,899 / 2,854 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 47.85 | 46.73 | 135.0 / 132.2 | 2,896 / 2,816 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 1 | DSpark 5 | 33.68 | 26.99 | 122.7 / 121.6 | 2,867 / 2,837 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 8 | DSpark 5 | 83.35 | 73.52 | 140.6 / 135.9 | 2,695 / 2,651 |

NemoChonk `C=1` per-prompt medians (`512` tokens) were `86.85` prose, `93.01` Python code, and `117.54` math (`T=0`), and `87.56` prose, `91.19` code, and `101.81` math (sampled).
NemoChonk `C=4` full-wall aggregate throughput was `162.45` (`T=0`) and `160.65` tok/s (sampled) at `--ctx 1048576`.

### Five-family cold source prefill (`v0.53.0`, 3-run medians, `cached=0`)

| Model | 16K source (tok/s) | 16K TTFT (s) | 32K source (tok/s) | 32K TTFT (s) | Mean power 16K/32K (W) |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | 2,529.49 | 6.477 | 2,474.61 | 13.242 | 141.9 / 135.5 |
| Qwen 4 35B | 4,628.82 | 3.540 | 4,516.42 | 7.255 | 142.6 / 139.9 |
| Qwen 3.8 Flash Next | 2,351.99 | 6.966 | 2,305.31 | 14.214 | 142.7 / 139.7 |
| GLM 5.3 Flash (`91 GB`) | 688.62 | 23.793 | 659.22 | 49.707 | 140.1 / 125.9 |
| DeepSeek V4.1 Flash (`1.60 bpw`) | 1,102.05 | 14.867 | 1,102.08 | 29.733 | 139.5 / 139.6 |

### Five-family verbatim copy (`v0.53.0`, `T=0`, `--lookup 7`, `256` output tokens)

All five families reproduced the same deterministic 85-line `engine/runtime/conversation_cache.h` C++ block (`prompt_sha256` `7f4918e1058b`, 3-run medians).
NemoChonk closed `[THINK][/THINK]` via `/v1/completions` token IDs (`0` reasoning tokens).

| Model | Measured pack | Speculative mode | Copy `T=0` median (tok/s) | Trials (tok/s) |
|---|---|---|---:|---|
| **NemoChonk Nano (Mistral 5 Nano)** | Native `4.41` (`MXFP4` + `Q4/Q5/Q6`) | `--lookup 7` (`[THINK][/THINK]` closed) | **133.0** | `133.04 / 133.41 / 132.35` |
| **Qwen 4 35B** | EXL3 `4.08 HQ` | `--lookup 7` | **298.0** | `310.41 / 295.74 / 297.95` |
| **Qwen 3.8 Flash Next** | EXL3 `4.05` | `--lookup 7` | **155.8** | `160.62 / 154.46 / 155.83` |
| **GLM 5.3 Flash** | EXL3 `91 GB` (`2.32 bpw`) | `--lookup 7` | **62.4** | `62.01 / 62.43 / 62.49` |
| **DeepSeek V4.1 Flash** | EXL3 `1.60` | `--lookup 7` | **53.7** | `53.03 / 53.68 / 53.75` |

### Historical continuity delta (`v0.50.0` to `v0.53.0`, identical `v0.50.0` method)

To keep the `v0.50.0` to `v0.53.0` delta directly comparable, we also ran NemoChonk under the legacy `v0.50.0` settings (`--lookup 0`, 256-token Qwen prompts).

| Model | Streams | `v0.50.0` greedy / sampled | `v0.53.0` greedy / sampled | Delta greedy / sampled | 16K prefill delta |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (`--lookup 0`, 256 tok) | 1 | 78.18 / 76.45 | 88.35 / 86.72 | +13.0% / +13.4% | +0.6% |
| NemoChonk Nano (`--lookup 0`, 256 tok) | 8 | 194.26 / 187.19 | 237.81 / 233.21 | +22.4% / +24.6% | +0.6% |
| Qwen 4 35B | 1 | 125.22 / 116.71 | 126.00 / 117.46 | +0.6% / +0.6% | +14.2% |
| Qwen 4 35B | 16 | 501.51 / 458.89 | 509.47 / 464.72 | +1.6% / +1.3% | +14.2% |
| Qwen 3.8 Flash Next | 1 | 81.31 / 77.44 | 81.11 / 77.47 | -0.2% / +0.0% | +7.3% |
| Qwen 3.8 Flash Next | 8 | 176.11 / 164.85 | 173.23 / 164.59 | -1.6% / -0.2% | +7.3% |
| GLM 5.3 Flash | 1 | 28.72 / 26.72 | 30.40 / 28.41 | +5.8% / +6.3% | +0.2% |
| GLM 5.3 Flash | 4 | 48.00 / 43.92 | 47.85 / 46.73 | -0.3% / +6.4% | +0.2% |
| DeepSeek V4.1 Flash | 1 | 31.62 / 25.36 | 33.68 / 26.99 | +6.5% / +6.4% | -0.3% |
| DeepSeek V4.1 Flash | 8 | 42.19 / 34.32 | 83.35 / 73.52 | +97.6% / +114.2% | -0.3% |

### NemoChonk `v0.53.0` multi-agent and long-context receipts

As of `v0.53.0` (Dec 22, 2026), we measured stock `4.41 bpw` NemoChonk Nano across three external reference protocols on Radeon 8060S (`ROCm 10.2`, `performance` profile).

**`sojufx` (`eval/checks.py`) 1:1 check (`--streams 4 --ctx 1048576`, `T=0`, `512` tokens, 2-run medians)**

| Prompt | `C=1` decode (tok/s) | `C=4` full-wall aggregate (tok/s) | `C=4` decode span (tok/s) |
|---|---:|---:|---:|
| `code` (Python CLI task manager) | 92.47 | 180.12 | 189.62 |
| `prose` (900-word observatory narrative) | 86.86 | 177.46 | 186.75 |

**Cold source prefill and vision GTT footprint (`cache=0`, `spec=0`, 2-run medians)**

| Server mode | Loaded GTT (MiB) | 2K (tok/s) | 8K (tok/s) | 16K (tok/s) | 32K (tok/s) |
|---|---:|---:|---:|---:|---:|
| Default vision | 56,457.1 | 2,384.2 | 2,543.1 | 2,523.7 | 2,481.0 |
| `--no-vision` (-3,712 MiB / -3.63 GiB) | 52,745.1 | 2,394.8 | 2,552.8 | 2,532.5 | 2,450.4 |

**`2K` HTTP multi-user concurrency ladder (`pp2048 + tg128`, `T=0`, `--streams 8 --ctx 8192 --conversation-cache-mib 2048`, 2-run medians)**

Warm `2,048`-token prefixes are cached in the 2,048 MiB conversation cache (`cached=2048`, warm TTFT `31` to `85 ms`).
Identical-prompt runs verified 100% output equality across all streams (`C=1` through `C=8`).

| Concurrency | Identical prompt active sum / decode span / e2e (tok/s) | Diverse prompts active sum / decode span / e2e (tok/s) |
|---:|---:|---:|
| `C=1` | 94.00 / 94.00 / 92.47 | 94.13 / 94.13 / 92.62 |
| `C=2` | 159.44 / 159.43 / 156.71 | 139.26 / 134.30 / 132.43 |
| `C=4` | 245.37 / 245.34 / 240.09 | 191.15 / 179.55 / 176.96 |
| `C=8` | 300.42 / 300.36 / 295.41 | 224.75 / 212.37 / 210.24 |

**Multi-turn agentic decode at `32K` and `89K` depth (`--streams 4 --ctx 131072 --conversation-cache-mib 2048`, 3 warm follow-up turns of ~512 new tokens + 256 output tokens)**

| Depth and mode | Prime prefill (tok/s) | Median cached tokens | Warm TTFT (s) | Warm append (tok/s) | Decode (tok/s) | Peak GTT (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| `32K` greedy (`T=0`) | 2,443.9 | 33,307 | 0.545 | 965.7 | 79.94 | 57,201 |
| `32K` sampled | 2,434.2 | 33,308 | 0.550 | 956.9 | 80.99 | 57,201 |
| `89K` greedy (`T=0`) | 2,253.7 | 89,740 | 0.614 | 857.4 | 83.07 | 57,605 |
| `89K` sampled | 2,230.7 | 89,740 | 0.630 | 835.3 | 80.58 | 58,413 |

## Unified v0.50.0 sweep (five families)

On Dec 19, 2026, we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2, Linux `7.2.11-arch1-1`, performance profile: 120 W sustained, 140 W boost) against `main` commit `b59c87c` (`--conversation-cache-mib 0`, no `--state-dir`, zero kernel compute diffs between `b59c87c` and `v0.50.0`).
Every decode and source-code prefill value is the median of 3 runs. Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code with unique nonces and `cache_control: "bypass"` (`cached=0`). Kept below as dated history.

### Five-family decode rates (`v0.50.0`, 3-run medians)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 1 | MTP-5/3 | 78.18 | 76.45 | 110.2 / 108.9 | 2,900 / 2,900 |
| NemoChonk Nano (Mistral 5 Nano) | `4.41 bpw` packed | 8 | MTP-5/3 | 194.26 | 187.19 | 127.0 / 129.0 | 2,898 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 125.22 | 116.71 | 117.2 / 116.1 | 2,896 / 2,898 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 501.51 | 458.89 | 121.5 / 125.0 | 2,858 / 2,879 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.31 | 77.44 | 123.0 / 122.4 | 2,898 / 2,898 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 176.11 | 164.85 | 124.8 / 127.4 | 2,873 / 2,881 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 28.72 | 26.72 | 114.3 / 112.0 | 2,900 / 2,877 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 48.00 | 43.92 | 135.4 / 129.6 | 2,894 / 2,840 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 1 | DSpark 5 | 31.62 | 25.36 | 119.3 / 119.2 | 2,842 / 2,665 |
| DeepSeek V4.1 Flash | `1214 EXL3 1.60 bpw` | 8 | DSpark 5 | 42.19 | 34.32 | 131.1 / 125.8 | 2,867 / 2,833 |

### Five-family cold source prefill (`v0.50.0`, 3-run medians, `cached=0`)

| Model | 16K source (tok/s) | 16K TTFT (s) | 32K source (tok/s) | 32K TTFT (s) | Mean power 16K/32K (W) |
|---|---:|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | 2,514.71 | 6.515 | 2,421.55 | 13.532 | 140.2 / 139.8 |
| Qwen 4 35B | 4,052.20 | 4.043 | 3,892.20 | 8.419 | 142.1 / 139.9 |
| Qwen 3.8 Flash Next | 2,192.84 | 7.472 | 2,106.88 | 15.553 | 141.1 / 139.8 |
| GLM 5.3 Flash (`91 GB`) | 687.04 | 23.847 | 678.64 | 48.285 | 140.0 / 136.1 |
| DeepSeek V4.1 Flash (`1.60 bpw`) | 1,104.98 | 14.827 | 1,100.08 | 29.787 | 139.2 / 132.0 |

## Mistral 5 Nano (NemoChonk) v0.49.0

As of `v0.49.0` (Dec 18, 2026), we verified the unified dynamic shared KV pool (Phases 2B and 2C) on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2) with the default `4.41 bpw` packed `NemoChonk-Nano-95B-A7B-Preview` checkpoint.
The build compiled `446` kernels in `libcrucible_nemochonk.so` with `0` register spills.
See [UNIFIED_KV_POOL.md](UNIFIED_KV_POOL.md) for the segment layout, spill guards, and `GET /v1/crucible/kv-pool` schema.

| Check | Result | Notes |
|---|---|---|
| Startup KV allocation | **0.79 GiB** (`2` segments) | Down from `62.4 GiB` Phase 2B upfront slab (`402.25 MiB` per `1,024`-page segment) |
| Dynamic segment expand and shrink | **16/16 bitwise exact** | `1 -> 4 -> 1` segments with `CopyKvPageRowsKernel` relocation and `hipStreamSynchronize(0)` before `hipFree` |
| Prefix sharing parity | **0.0000 nats KLD** | Exact across `12,582,912` FP32 logits (`C=1..16` bitwise exact vs `C=1`) |
| 8-stream `crucible serve` A/B/B/A decode | **-0.01% (`T=0`) / +0.01% (`T=1`)** | Chunked Phase 2C vs Phase 2B monolithic slab: `66.94` vs `66.94` tok/s (`T=0`) and `71.04` vs `71.04` tok/s (`T=1`, `256` tokens, `6` runs per arm) |
| Single-stream paged `nemochonk_unified_kv_gpu` | **90.05 / 89.48 tok/s** | `T=0 spec=5` / `T=1 spec=3` |
| Mid-generation LIFO pause and resume | **8/8 bitwise exact** | SSE keepalives during pause; zero lost or duplicated tokens |

## Mistral 5 Nano (NemoChonk) v0.48.1

As of `v0.48.1` (Dec 18, 2026), we measured the lossless 2-branch tree MTP, 32K LLSQ draft head (`-25 MB` VRAM), and `R<=4` expert deduplication on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2).
The runs used the default `4.41 bpw` packed `NemoChonk-Nano-95B-A7B-Preview` checkpoint in the direct engine benchmark (`n=256` output tokens).
Parity and build checks confirmed `0.0000` nats KLD, `50,000`-draw `TwoBranchSample` `TVD = 0.00027650`, bit-exact `spec=0` parity on all `262,144` FP32 logits, and `0` register spills across `443` kernels.

| Workload | Speculation | Measured rate (tok/s) | Notes |
|---|---|---:|---|
| `C=1` `orig_prose`, `T=0` | `MTP-5` (`spec=5`, `lkp=0`) | **99.22** | Post-rebase direct bench; paired `v0.48.0` to pre-hardening `96.26` to `99.49 tok/s` (`99.2` in README) |
| `C=1` `orig_prose`, `T=0` | `MTP-5` + `--lookup 7` | **102.47** | `2.87` tokens/pass (direct bench) |
| `C=1` `orig_prose`, `T=1` | `MTP-3` (`spec=3`, `lkp=0`) | **91.12** | Post-hardening 3-seed mean, peak `96.14 tok/s` (`91.1` in README); paired `89.55` to `91.15 tok/s` (`+1.60`, peak `96.50`, `2.37` to `2.42` tpp) |
| `C=1` `prose`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **82.30** | Up from `77.13 tok/s` (`+5.17`, direct bench) |
| `C=1` `math`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **97.35** | Up from `94.01 tok/s` (`+3.34`, direct bench) |
| `C=1` `code`, `T=0` | `MTP-3` (`spec=3`, `lkp=0`) | **88.40** | Up from `84.94 tok/s` (`+3.46`, direct bench); `90.12 tok/s` with `--lookup 7` |
| `C=8`, `T=0` / `T=1` | Default | **221.63 / 173.15** | Eight concurrent streams (direct bench; distinct from `v0.46.7` HTTP `8`-stream sweep) |
| Cold prefill (`26.7K`) | Default | **2,454** | `26.7K` prompt prefill (direct bench) |

## Mistral 5 Nano (NemoChonk) v0.48.0

As of `v0.48.0` (Dec 18, 2026), we measured the strictly lossless decode roofline optimizations (`0.0000` nats KLD delta, bit-exact tokens, `0` register spills) on the 128 GB Radeon 8060S (`gfx1151`, ROCm 10.2) using the default `4.41 bpw` packed Mistral 5 Nano checkpoint in the direct engine benchmark (`64` decode tokens per prompt, `prose` and `math` suites, `T=1` with `top_p=0.95` and `min_p=0.005`, `3`-run mean).

| Workload | Speculation | Measured rate (tok/s) | Notes |
|---|---|---:|---|
| `C=1` prose, `T=1` | `MTP-3` (`spec=3`) | **89.35** | Up from `83.54 tok/s` (`+7.0%`, direct bench) |
| `C=1` prose, `T=0` | `MTP-5` (`spec=5`) | **95.25** | Single-stream greedy default (direct bench) |
| `C=1` math, `T=1` | `MTP-3` / `MTP-5` | **106.49 / 111.78** | Sampled reasoning and math (direct bench) |
| `C=4` prose, `T=1` | `MTP-3` (`spec=3`) | **170.85** | Four concurrent streams (direct bench; distinct from `v0.46.7` HTTP `8`-stream sweep) |
| Cold prefill (`n=2048`) | Default | **2,653.6** | `2K` prompt prefill (direct bench) |

## Verbatim Copy Sweep v0.46.7

We measured single-stream greedy (`T=0`) verbatim C++ snippet reproduction across all six model families on the 128 GB Radeon 8060S with ROCm 10.2.
Each row gives the `3`-run median on an idle dedicated `v0.46.7` server (`256` output tokens, `0` reasoning tokens).
This column shows the upper bound on prompt-copy workloads (`--lookup 7` on five families, DFlash2 on Inkling-2-Mini) next to the real-world prose and code column in the [README](../README.md).

| Model | Measured pack | Speculative mode | Copy `T=0` median (tok/s) | Trials (tok/s) |
|---|---|---|---:|---|
| **Qwen4-35B-A3B** | EXL3 `4.08 HQ` | `--lookup 7` | **310.8** | `310.99 / 310.81 / 310.83` |
| **Qwen3.8-Flash-Next** | EXL3 `4.05` | `--lookup 7` | **164.8** | `164.18 / 164.82 / 166.70` |
| **Mistral 5 Nano (NemoChonk)** | Native `4.41` (`MXFP4` + `Q4/Q5/Q6`) | `--lookup 7` (`[THINK][/THINK]` closed) | **155.9** | `155.86 / 154.66 / 155.88` |
| **Inkling-2-Mini** | EXL3 `4.09 SAGE` | `--dflash` (`Thinking effort level: 0`) | **122.6** | `122.56 / 121.74 / 122.62` |
| **GLM-5.3-Flash** | EXL3 `91 GB` | `--lookup 7` | **75.9** | `75.79 / 75.93 / 75.89` |
| **DeepSeek-V4.1-Flash** | EXL3 `1.60` | `--lookup 7` | **57.6** | `57.52 / 57.64 / 57.64` |

With normal short thinking enabled on Mistral 5 Nano, the same copy prompt measured `146.5 tok/s` (`v0.46.7`).

## DeepSeek-V4.1-Flash v0.44.31

We measured the MIT `tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw` checkpoint (commit `4c50e518`) on the 128 GB Radeon 8060S with ROCm 10.2.
Rate columns give medians across five paired trials in alternating order with one stream and 2,048 prefill rows.
`Paired change` is the median of the five paired percentage changes, and `Clock (MHz)` and `Power (W)` are sample means.
The performance profile used 120 W sustained and 140 W boost limits.

| Decode | Tokens/s | Passes/s | Tokens/pass | Clock (MHz) | Power (W) |
|---|---:|---:|---:|---:|---:|
| Greedy AR | 20.68 | 20.68 | 1.00 | 2,862 | 119.2 |
| Greedy DSpark 5 | 31.42 | 10.54 | 2.98 | 2,876 | 130.5 |
| Sampled AR | 19.47 | 19.47 | 1.00 | 2,861 | 120.0 |
| Sampled DSpark 5 | 25.71 | 9.96 | 2.77 | 2,802 | 131.1 |

Each decode trial combined two 80-token replies and excluded the first token.
Sampling used temperature 1.0 and top-p 1.0.
Median paired changes for DSpark 5 against AR were +51.63% greedy (39.92% draft acceptance) and +32.09% sampled (33.40% acceptance).
In default fast-math mode, greedy AR and DSpark 5 diverged on all 10 paired 80-token replies (matching at 420 of 800 positions).
In exact mode (`CRUCIBLE_EXACT=1`), AR and DSpark 5 matched 4,136,960 logits at 0 ULP and all 7 rollback lengths across two prompts (14 comparisons).

| Cold input | AR prefill (tok/s) | DSpark 5 prefill (tok/s) | Paired change | Clock (MHz), AR / DSpark 5 | Power (W), AR / DSpark 5 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 849.47 | 850.97 | +0.75% | 2,707 / 2,735 | 133.9 / 133.1 |
| 8,192 | 923.27 | 921.39 | -0.11% | 2,731 / 2,734 | 131.9 / 131.5 |
| 16,384 | 930.30 | 929.36 | -0.06% | 2,727 / 2,728 | 131.5 / 131.5 |
| 65,536 | 894.31 | 899.94 | +0.06% | 2,717 / 2,733 | 130.0 / 131.8 |

On 1214, live 262,144-token passkey retrieval returned `61546638` from offset 65,536 and reached 262,191 KV positions (711.95 tok/s prefill, 14.23 tok/s decode).
A 1,048,576-token slot allocated 897.09 MiB (including rollback and host history) and left 8.88 GiB of free HIP memory at 1,920 prefill rows.
In a four-turn Engram cache test on 1214, the 254 MiB host row cache reached an 81.37% hit rate.
On 1017, the native FP4/FP8 KV tier matched BF16 KV with 0.0 mean and max KL across 512 continuation rows at 8K and 24K.

## DeepSeek-V4.1-Flash v0.44.30

We compared the v0.44.29 control with the v0.44.30 prefill changes on the 1017 EXL3 1.68 bpw checkpoint.
Both production plugins used the same CLI, ROCm 10.2 and one stream. The performance profile permits 120 W sustained and 140 W boost.
Power samples include boost. We sampled power, clock and GTT every 100 ms.

Each row shows medians for six pairs in ABBA order. We divided the prompt length by server time to first token.
We used 66,048 context tokens, `--prefill 2048`, a 4 GiB host reserve and a 1 MiB cache.
Each request bypassed prompt reuse and generated four greedy tokens with MTP off. We excluded one warm-up per load.

| Input | Profiling | Prefill (tok/s), before / after | First token (s), after | Power (W), before / after | Clock (MHz), before / after |
|---|---|---:|---:|---:|---:|
| 2K | Off | 506.21 / 1,003.04 | 2.04 | 135.9 / 140.2 | 2,812 / 2,815 |
| 2K | On | 505.36 / 999.46 | 2.05 | 134.6 / 136.3 | 2,807 / 2,788 |
| 8K | On | 490.26 / 1,097.47 | 7.46 | 131.2 / 140.2 | 2,736 / 2,812 |
| 16K | On | 481.41 / 1,108.19 | 14.78 | 135.6 / 140.4 | 2,762 / 2,815 |
| 64K | On | 452.57 / 1,057.82 | 61.95 | 132.1 / 139.9 | 2,783 / 2,821 |

The default path limits decoder work to 140 rows. It can change the output. For full prefill, set `CRUCIBLE_EXACT=1`.
See the [release notes](../CHANGELOG.md#v04430-2026-12-15) for continuation quality and exact-mode checks.

| Decode | Greedy (tok/s), before / after | Sampled (tok/s), before / after | Power (W), greedy / sampled after |
|---|---:|---:|---:|
| AR | 21.90 / 21.91 | 20.88 / 20.85 | 107.8 / 106.0 |
| DSpark 3 | 27.53 / 27.60 | 27.42 / 27.46 | 118.9 / 120.5 |
| DSpark 5 | 28.54 / 28.54 | 26.15 / 26.32 | 132.1 / 129.9 |

Each trial combined 158 decode tokens from two 80-token replies. The first token of each reply counts toward prefill.
We used the Merkle tree and HIP prompts with thinking off. Sampling used temperature 1, top-p 0.95, top-k 0 and fixed seeds.
The sampled AR median was 20.845445 tok/s before display rounding. Direct rounding gives 20.85 at two decimal places and 20.8 at one.
The median paired changes ranged from -0.17% to +0.52%. All 5,760 IDs matched across builds at the same width.

## DeepSeek-V4.1-Flash v0.44.28

One ROCm 10.2 plugin ran the 1017 EXL3 1.68 bpw checkpoint on the Radeon 8060S.
The checkpoint uses 304.15 GiB on disk, including the 188.83 GiB NVMe Engram table.
Peak sampled GTT usage was 115.19 GiB.
The GPU code (`.text`) in the release plugin has the same SHA-256 hash as the code in these tests.
The performance profile used 120 W sustained and 140 W boost. Power samples include boost.

| One stream | Greedy (tok/s) | Sampled (tok/s) | Power (W), greedy / sampled | Clock (MHz), greedy / sampled |
|---|---:|---:|---:|---:|
| AR | 21.90 | 20.81 | 110.2 / 109.1 | 2,878 / 2,889 |
| DSpark 3 | 27.68 | 27.47 | 124.1 / 127.6 | 2,887 / 2,860 |
| DSpark 5 | 28.47 | 26.35 | 134.9 / 133.2 | 2,875 / 2,854 |

Each rate is the median of three trials. Each trial combined the Merkle tree and HIP prompts, with 80 output tokens per prompt.
The first token counts toward prefill. Thinking was off. Greedy used temperature 0. Sampling used temperature 1, top-p 0.95 and top-k 0.
The sampled DSpark 5 median was 26.34897 tok/s. It rounds directly to 26.35 here and 26.3 in the v0.44.28 changelog.

| Cold input | Prefill (tok/s) | First token (s) | Attention core (ms/step) | Power (W) | Clock (MHz) |
|---|---:|---:|---:|---:|---:|
| 2K | 434.95 | 4.709 | 2.04 | 100.3 | 2,199 |
| 8K | 462.70 | 17.705 | 2.05 | 129.5 | 2,681 |
| 16K | 475.22 | 34.476 | 2.04 | 135.0 | 2,764 |
| 64K | 450.57 | 145.451 | 2.05 | 138.1 | 2,811 |

The prefill profile used one cold request per length, 2,048 rows per chunk and four output tokens with MTP off.
The core time is the median of three decode steps. It excludes the indexer.
The [memory estimates](DEEPSEEK_V41_DESIGN.md) cover 262,144 and 1,048,576 tokens. The longest measured prompt was 65,536 tokens.

## Measured hardware ceilings

| Resource | Measured ceiling | Evidence |
|---|---:|---|
| Cold DRAM reads | 245.5 GB/s | 2 GiB stream, best measured shape |
| MALL rereads | 719 GB/s | 32 MiB working set |
| f16 to f32 WMMA | 48.2 TFLOPS | Sustained balanced-profile probe |
| Working f16 WMMA reference | about 49 TFLOPS | Rounded working value |

GB uses decimal bytes. TFLOPS uses decimal floating-point operations per second.
These are measured chip limits, not the theoretical rates on a product page.

## Unified v0.44.28 sweep

On Dec 15, 2026, we tested the [v0.44.28 release archive](https://github.com/jaedync/crucible-strix-halo/releases/tag/v0.44.28) (commit `fe67437`).
We verified the SHA-256 hashes of the archive, the server and all five plugins.
Each server used ROCm 10.2 on Linux `7.2.11-arch1-1` with the performance profile (120 W sustained, 140 W boost).
We used the v0.44.23 prompts and settings for all four chart families. The `v0.44.28` tables below preserve the historical numbers (including Inkling-2-Mini); the current charts above show the `v0.50.0` five-family sweep in [results.json](results.json).
The [DeepSeek tests](#deepseek-v41-flash-v04428) use a separate single-stream workload.

### Decode settings

The decode charts use MTP-7 for both Qwen models, DFlash2 for Inkling and MTP-3 for GLM.
The table also shows GLM with MTP-7 on the same prompts. The number after MTP sets the draft limit.
Greedy decoding uses temperature 0. These are the sampling settings:

- Qwen4 (4.08 bpw HQ) and Flash-Next (`4.05bpw_h6_ng6`): temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5, thinking off.
- Inkling-2-Mini (Sage 4.09 bpw): temperature 1, default thinking setting. The server used `--dflash`. The AR requests used `spec=0`.
- GLM-5.3-Flash (`sc_2.60bpw`): temperature 1, top-p 0.95, top-k 0, presence penalty 0, thinking off.

For Qwen4, we also tested the ProCreations 4.5 bpw pack with the same settings. Only rows marked **Qwen4 4.5** use this pack.
Both Qwen4 packs used the RadixArk DFlash2 draft model with `spec=7` for the DFlash2 rows.

### Decode rates

Each pair lists greedy first and sampled second. Pass times exclude stalls.
In the JSON data, `accept` is the mean number of output tokens per pass, including the first token and any forced tokens.
The benchmark client sampled power (`power1_average`), GPU clock (`pp_dpm_sclk`) and GTT usage every 100 ms. Power samples include boost.

| Model | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | ms/pass | Mean power (W) | Median clock (MHz) |
|---|---:|---|---:|---:|---:|---:|---:|
| Qwen4 | 1 | AR | 80.73 | 79.81 | 12.39 / 12.53 | 106.5 / 99.2 | 2,895 / 2,900 |
| Qwen4 | 1 | MTP-7 | 128.04 | 119.52 | 17.76 / 17.49 | 109.3 / 112.8 | 2,899 / 2,899 |
| Qwen4 | 12 | MTP-7 | 403.09 | 358.01 | 52.26 / 54.11 | 107.9 / 119.1 | 2,823 / 2,899 |
| Qwen4 | 16 | MTP-7 | 412.48 | 403.56 | 56.24 / 58.52 | 108.1 / 118.3 | 2,865 / 2,899 |
| Qwen4 | 1 | DFlash2 | 137.39 | 124.59 | 19.89 / 19.87 | 102.8 / 116.5 | 2,662 / 2,895 |
| Flash-Next | 1 | AR | 42.64 | 42.34 | 23.45 / 23.62 | 113.5 / 109.7 | 2,898 / 2,900 |
| Flash-Next | 1 | MTP-7 | 76.61 | 74.38 | 36.18 / 35.93 | 120.7 / 119.7 | 2,899 / 2,899 |
| Flash-Next | 4 | MTP-7 | 127.96 | 129.44 | 67.19 / 68.05 | 115.0 / 126.4 | 2,831 / 2,897 |
| Flash-Next | 8 | MTP-7 | 169.86 | 169.93 | 94.87 / 99.34 | 117.7 / 125.1 | 2,888 / 2,900 |
| Inkling-2 | 1 | AR | 52.07 | 49.35 | 19.36 / 20.43 | 87.9 / 84.9 | 2,892 / 2,892 |
| Inkling-2 | 1 | DFlash2 | 92.09 | 87.64 | 47.97 / 49.85 | 109.9 / 116.2 | 2,864 / 2,864 |
| Inkling-2 | 8 | DFlash2 | 190.69 | 156.42 | 144.14 / 143.95 | 142.0 / 140.4 | 2,749 / 2,874 |
| GLM-5.3 | 1 | AR | 19.21 | 19.73 | 52.47 / 51.12 | 105.6 / 95.6 | 2,896 / 2,899 |
| GLM-5.3 | 1 | MTP-3 | 27.11 | 24.48 | 71.83 / 76.77 | 109.8 / 110.3 | 2,896 / 2,884 |
| GLM-5.3 | 1 | MTP-7 | 27.74 | 24.94 | 75.83 / 80.52 | 112.0 / 111.5 | 2,897 / 2,880 |
| GLM-5.3 | 4 | MTP-3 | 43.02 | 41.62 | 142.10 / 152.49 | 126.4 / 128.9 | 2,897 / 2,854 |
| GLM-5.3 | 4 | MTP-7 | 43.05 | 41.42 | 139.17 / 150.20 | 130.2 / 130.6 | 2,897 / 2,860 |
| Qwen4 4.5 | 1 | MTP-7 | 147.53 | 129.76 | 23.35 / 22.95 | 97.1 / 110.8 | 2,609 / 2,892 |
| Qwen4 4.5 | 1 | DFlash2 | 142.79 | 129.84 | 22.90 / 22.57 | 102.0 / 110.8 | 2,637 / 2,894 |

All 4,864 output tokens in the Inkling decode tests were reasoning tokens.
At eight streams, the Inkling rates including prefill were 167.42 / 140.53 tok/s.
Qwen4 at 16 streams measured 412.48 / 403.56 tok/s, compared with 470.16 / 462.11 tok/s in v0.44.23.
The charts use one burst per batch size and sampling mode, as in v0.44.23.
We repeated the 16-stream Qwen4 test five more times per setting, alternating which setting ran first.
The greedy median was 414.72 tok/s (411.03 to 416.95). The sampled median was 411.18 tok/s (403.19 to 442.25).
These runs measure variation within v0.44.28. They do not isolate the effect of a single change.

The client counts the first token as part of prefill.
For one stream, it divides the remaining tokens by the sum of the decode times.
For concurrent requests, it divides the remaining tokens across all streams by the interval from the first output to the last.

- The single-stream Qwen tests used a ring buffer and a Merkle tree, with 256 output tokens each.
- Inkling used a derivative and a ring buffer, with 256 tokens each for AR and 192 each for DFlash2.
- GLM used the Merkle tree for AR (128 tokens). MTP used the Merkle tree and a HIP kernel (192 tokens each).
  Some GLM responses contain a token that closes the thinking section. The counts include that token.
- Each concurrent stream produced 192 tokens. The prompts covered code and systems design. Inkling used eight math and code prompts.

### Cold prefill

The server used `--conversation-cache-mib 0`. Each request had zero cached tokens.
For each input size, the table shows the median of two rates. Each rate is the input token count divided by time to first token.

| Model | Tier | Input tokens | Prefill (tok/s) | First token (s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---:|---:|---:|---:|
| Qwen4 | 4K | 4,402 | 4,385.30 | 1.004 | 107.8 | 2,168 |
| Qwen4 | 16K | 17,954 | 4,517.81 | 3.974 | 147.4 | 2,796 |
| Qwen4 | 32K | 35,874 | 4,439.22 | 8.081 | 141.7 | 2,750 |
| Flash-Next | 16K | 17,943 | 2,393.84 | 7.496 | 142.8 | 2,689 |
| Flash-Next | 32K | 35,863 | 2,326.44 | 15.415 | 139.9 | 2,645 |
| Inkling-2 | 4K | 4,283 | 1,109.12 | 3.862 | 117.6 | 2,769 |
| Inkling-2 | 16K | 17,051 | 1,024.58 | 16.642 | 129.0 | 2,894 |
| Inkling-2 | 32K | 34,075 | 900.30 | 37.848 | 128.3 | 2,894 |
| GLM-5.3 | 16K | 16,997 | 686.09 | 24.774 | 140.7 | 2,738 |

Peak sampled GTT usage was 26.94 GiB for Qwen4 HQ and 109.78 GiB for Flash-Next.
It was 21.77 GiB for Inkling-2 and 105.56 GiB for GLM-5.3. The ProCreations pack used up to 28.07 GiB.

<details>
<summary>Reproduce the prompts, seeds and request order</summary>

Use `crucible serve` from the release archive. Set `--conversation-cache-mib 0`. Set `--streams` to the stream count.
For one stream, set `--ctx 40960` for Qwen and Inkling. Use `--ctx 20480` for GLM.
For multiple streams, use `--ctx 4096`. Start a separate server for each stream count and draft model.
Use the default kernel settings. Send one user message per request to `/v1/chat/completions`.
Include `"stream": true` and `"stream_options": {"include_usage": true}` to receive the token counts.
Set `enable_thinking=false` for Qwen and GLM. Omit this field for Inkling.

**Warm-up.** Before each test series, send one greedy request with seed 1 and a limit of 16 output tokens.
Use `Hello.` for all single-stream tests and both Inkling tests.
For concurrent Qwen and GLM tests, use the first prompt from their list below.
Use `spec=7` for Qwen and `spec=3` for GLM. Omit `spec` for Inkling.
Run the cold prefill tests before decode on the four single-stream servers for the chart packs.
For Qwen4 DFlash2 and both ProCreations tests, start decode immediately after warm-up.
For each decode mode, run greedy before sampled.

**Cold input.** Use the following Python code for each prompt. Set `tier` to `"4K"`, `"16K"` or `"32K"` and `run` to 1 or 2.
Use `spec=0`, temperature 0, `max_tokens=8` and seeds 500 and 501.

```python
n = {"4K": 112, "16K": 448, "32K": 896}[tier]
line = ("Architecture review note on distributed consensus, cache coherency, lock-free queues, "
        "memory ordering, and kernel scheduling in modern heterogeneous compute nodes. ")
prompt = "\n".join(f"[{tier}R{run}:{i:04d}] {line}" for i in range(n))
prompt += "\nSummarize the key themes in three concise bullets."
```

**Qwen and GLM prompts:**

1. You are a systems performance engineer. Write a complete, self-contained C++20 lock-free SPSC ring buffer with cache-line padding, acquire-release memory ordering, and batch push/pop.
2. Write a detailed technical design and Python implementation of an incremental Merkle tree and content-addressed chunk store for a distributed build cache.
3. Explain how AMD RDNA3 wave32 execution, scalar vs vector registers, LDS bank conflicts, and memory coalescing interact in a tiled GEMV kernel, and write a clean HIP kernel example.
4. Write a complete Rust implementation of an adaptive token-bucket rate limiter with per-key sharding, monotonic clock handling, burst smoothing, and unit tests.

**Inkling prompts:**

1. Compute the first and second derivatives of f(x) = x^4 * exp(-2x) step by step and find all critical points.
2. Write a concise C++20 lock-free ring buffer with atomic head and tail indices and batch push/pop.
3. Explain the mathematical derivation of the Kalman filter predict and update equations, including the optimal Kalman gain, step by step.
4. Write a Python implementation of Dijkstra's shortest path algorithm using heapq with path reconstruction and complexity analysis.
5. Derive the closed-form solution for the recurrence a_n = 3 a_{n-1} - 2 a_{n-2} with a_0 = 1, a_1 = 4, and verify for n = 0..6.
6. Explain how RDNA3 wave32 execution, LDS bank conflicts, and non-temporal buffer loads work in AMD GPUs.
7. Write a clean Rust implementation of an LRU cache with O(1) get and put operations and brief unit tests.
8. Prove that the sum of the first n odd positive integers equals n^2 by mathematical induction and give a geometric interpretation.

For one stream, use prompts 1 and 2. For GLM, use prompt 2 for AR and prompts 2 and 3 for MTP.
Start the AR seeds at 100 for greedy and 110 for sampled decoding. Start the speculative seeds at 120 and 130, respectively.
Increase the seed by one per prompt. For Inkling DFlash2, omit `spec` on the request.

For concurrent requests, number the streams from zero. Repeat the prompt list in order. Prefix each message with `[S0]`, `[S1]` and so on, followed by one space.
For Qwen and GLM with `C` streams, start the greedy seeds at `200 + 10*C` and the sampled seeds at `400 + 10*C`.
For Inkling, start at 400 and 500. Increase the seed by one per stream.

</details>

## Crucible v0.44.23: Unified Greedy vs Vendor-Sampled Sweep (All 4 Families, ROCm 10.2)

As of `v0.44.23` (Dec 14, 2026, commit `e26bc8e`), all four shipped model families ran in one unified greedy and vendor-sampled sweep on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB LPDDR5X unified memory, ROCm 10.2 runtime, Linux `7.2.11-arch1-1`, `platform_profile=performance`, isolated single-process runs).
Every run used the SHA-256-verified `v0.44.23` release binary and plugins with `--conversation-cache-mib 0` (`cached_tokens=0` on every prefill).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Decode: greedy vs vendor-sampled (`v0.44.23`)

Vendor-sampled presets match each family's published coding settings:
- **Qwen4-35B-A3B** (`4.08 HQ`) and **Qwen3.8-Flash-Next** (`4.05bpw`): thinking off, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
- **GLM-5.3-Flash** (`sc_2.60bpw`): thinking off, `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
- **Inkling-2-Mini** (`SAGE 4.09` + `--dflash`): `temperature=1.0`.

| Model family and pack | Mode | Greedy (tok/s) | Vendor-sampled (tok/s) | No-stall ms/pass (G / S) | PPT mean W (G / S) | Median clock (G / S) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` AR (`spec=0`) | `71.49` | `71.50` | `13.99 / 13.99` | `105.3 / 99.0` | `2,897 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` MTP-7 | `113.62` | `107.91` | `19.62 / 19.21` | `107.2 / 106.5` | `2,900 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=12` MTP-7 | `407.02` | `416.56` | `49.94 / 50.97` | `111.6 / 123.5` | `2,820 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=16` MTP-7 | `470.16` | `462.11` | `52.98 / 54.38` | `112.3 / 124.3` | `2,848 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` AR (`spec=0`) | `40.49` | `40.31` | `24.70 / 24.81` | `113.8 / 110.3` | `2,899 / 2,900 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` MTP-7 | `74.90` | `72.47` | `37.21 / 36.88` | `117.3 / 119.4` | `2,900 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=4` MTP-7 | `125.61` | `127.65` | `68.46 / 68.85` | `117.8 / 126.0` | `2,838 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=8` MTP-7 | `169.16` | `169.59` | `94.45 / 99.48` | `118.0 / 125.1` | `2,887 / 2,899 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` AR (`spec=0`) | `18.91` | `19.73` | `53.30 / 51.12` | `106.3 / 97.8` | `2,896 / 2,899 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` MTP-3 | `26.98` | `24.25` | `77.72 / 80.09` | `108.3 / 108.9` | `2,898 / 2,886 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=4` MTP-3 | `42.81` | `40.46` | `140.11 / 151.41` | `125.9 / 125.3` | `2,899 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` AR (`spec=0`) | `49.85` | `49.54` | `20.23 / 20.35` | `88.0 / 83.5` | `2,892 / 2,893 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` `--dflash` (pooled) | `91.09` | `87.86` | `48.41 / 49.62` | `107.8 / 114.4` | `2,868 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=8` `--dflash` (decode / e2e) | `192.37 / 168.65` | `156.62 / 140.58` | `142.43 / 143.93` | `140.9 / 140.7` | `2,784 / 2,865 MHz` |

Notes on decode arms:
- Compared to `v0.44.22` on the same prompts and hardware, `v0.44.23` lifts `GLM-5.3-Flash` `C=1` AR by `+23.7%` greedy / `+24.1%` sampled (`+17.0%` / `+18.7%` `C=1` MTP-3, `+9.9%` / `+14.1%` `C=4` MTP-3), `Inkling-2-Mini` `B=8 --dflash` by `+25.3%` greedy / `+6.5%` sampled (`accept=4.31 / 3.98` via batched multi-stream DFlash2), `Qwen4-35B-A3B` `C=16` MTP-7 by `+7.0%` greedy / `+2.8%` sampled (`-6.6%` / `-6.3%` ms/pass), and `Qwen3.8-Flash-Next` `C=8` MTP-7 by `+4.4%` greedy / `+9.8%` sampled (`accept=2.36 / 2.38` with `R=32` packed `C=8`).
- Inkling-2-Mini `B=1 --dflash` pooled throughput combines the math and code prompts (`192` tokens each): greedy measured `145.72 tok/s` on math and `66.25 tok/s` on code (`105.99 tok/s` unweighted mean); vendor-sampled (`T=1.0`) measured `141.84 tok/s` on math and `63.64 tok/s` on code (`102.74 tok/s` unweighted mean).
- Concurrent decode speeds report steady-state aggregate decode throughput across all streams (`192` tokens per stream); Inkling-2-Mini `B=8` also lists end-to-end throughput including prompt prefill.
- GLM-5.3-Flash `C=4` MTP-3 sampled ran with full-vocabulary `top_k=0` (`accept=2.05`, `151.41 ms/pass` no-stall).

### Cold prefill (`v0.44.23`, median of 2 runs, `cached_tokens=0`)

| Model family and pack | Tier | Prompt tokens | Speed (tok/s) | TTFT | PPT mean (min to max) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `4K` | `4,402` | `4,408.02` | `0.999 s` | `110.2 W` (`62 to 136`) | `2,187 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `16K` | `17,954` | `4,513.48` | `3.978 s` | `147.1 W` (`132 to 152`) | `2,792 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `32K` | `35,874` | `4,442.18` | `8.076 s` | `141.5 W` (`132 to 150`) | `2,753 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `16K` | `17,943` | `2,372.34` | `7.563 s` | `143.6 W` (`68 to 155`) | `2,626 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `32K` | `35,863` | `2,331.26` | `15.383 s` | `139.9 W` (`128 to 144`) | `2,648 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `16K` | `16,997` | `682.63` | `24.899 s` | `141.1 W` (`88 to 153`) | `2,731 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `4K` | `4,283` | `1,109.74` | `3.860 s` | `117.1 W` (`40 to 133`) | `2,772 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `16K` | `17,051` | `1,026.35` | `16.614 s` | `128.8 W` (`108 to 135`) | `2,894 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `32K` | `34,075` | `902.06` | `37.775 s` | `127.9 W` (`106 to 134`) | `2,895 MHz` |

## Crucible v0.44.22: Unified Greedy vs Vendor-Sampled Sweep (All 4 Families, ROCm 10.2)

As of `v0.44.22` (Dec 13, 2026, commit `3c09a4f`), all four shipped model families ran in one unified greedy and vendor-sampled sweep on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB LPDDR5X unified memory, ROCm 10.2 runtime, Linux `7.2.11-arch1-1`, `platform_profile=performance`, isolated single-process runs).
Every run used the verified `v0.44.22` release binary and plugins with `--conversation-cache-mib 0` (`cached_tokens=0` on every prefill).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Decode: greedy vs vendor-sampled (`v0.44.22`)

Vendor-sampled presets match each family's published coding settings:
- **Qwen4-35B-A3B** (`4.08 HQ`) and **Qwen3.8-Flash-Next** (`4.05bpw`): thinking off, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
- **GLM-5.3-Flash** (`sc_2.60bpw`): thinking off, `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
- **Inkling-2-Mini** (`SAGE 4.09` + `--dflash`): `temperature=1.0`.

| Model family and pack | Mode | Greedy (tok/s) | Vendor-sampled (tok/s) | No-stall ms/pass (G / S) | PPT mean W (G / S) | Median clock (G / S) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` AR (`spec=0`) | `71.18` | `71.31` | `14.05 / 14.02` | `106.1 / 99.6` | `2,897 / 2,900 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=1` MTP-7 | `113.45` | `108.05` | `19.64 / 19.19` | `107.5 / 108.4` | `2,899 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=12` MTP-7 | `374.87` | `393.83` | `52.89 / 54.04` | `107.7 / 120.2` | `2,833 / 2,899 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `C=16` MTP-7 | `439.41` | `449.34` | `56.74 / 58.01` | `110.6 / 122.6` | `2,858 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` AR (`spec=0`) | `39.43` | `39.51` | `25.36 / 25.31` | `112.8 / 110.8` | `2,899 / 2,900 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=1` MTP-7 | `70.94` | `72.41` | `37.66 / 37.73` | `119.6 / 120.1` | `2,900 / 2,899 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=4` MTP-7 | `126.82` | `128.56` | `68.58 / 67.13` | `117.6 / 128.2` | `2,831 / 2,898 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `C=8` MTP-7 | `162.05` | `154.42` | `79.46 / 83.16` | `121.4 / 131.9` | `2,886 / 2,898 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` AR (`spec=0`) | `15.29` | `15.90` | `65.94 / 63.43` | `98.7 / 89.4` | `2,898 / 2,900 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=1` MTP-3 | `23.06` | `20.43` | `91.54 / 92.41` | `99.9 / 100.4` | `2,897 / 2,885 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `C=4` MTP-3 | `38.97` | `35.46` | `170.61 / 161.13` | `117.4 / 116.4` | `2,899 / 2,862 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` AR (`spec=0`) | `49.04` | `48.51` | `20.56 / 20.79` | `89.5 / 86.5` | `2,893 / 2,893 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=1` `--dflash` (pooled) | `88.84` | `85.01` | `49.69 / 51.56` | `108.4 / 113.5` | `2,865 / 2,820 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `B=8` `--dflash` (decode / e2e) | `153.56 / 138.95` | `147.02 / 133.62` | `52.45 / 54.79` | `112.0 / 121.0` | `2,882 / 2,805 MHz` |

Notes on decode arms:
- Inkling-2-Mini `B=1 --dflash` pooled throughput combines the math and code prompts (`192` tokens each): greedy measured `142.00 tok/s` on math and `64.64 tok/s` on code (`103.32 tok/s` unweighted mean); vendor-sampled (`T=1.0`) measured `134.94 tok/s` on math and `62.05 tok/s` on code (`98.50 tok/s` unweighted mean).
- Concurrent decode speeds report steady-state aggregate decode throughput across all streams (`192` tokens per stream); Inkling-2-Mini `B=8` also lists end-to-end throughput including prompt prefill.
- GLM-5.3-Flash `C=4` MTP-3 sampled ran with full-vocabulary `top_k=0` (`accept=1.78`, `161.13 ms/pass` no-stall).

### Cold prefill (`v0.44.22`, median of 2 runs, `cached_tokens=0`)

| Model family and pack | Tier | Prompt tokens | Speed (tok/s) | TTFT | PPT mean (min to max) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`4.08 HQ`) | `4K` | `4,402` | `4,388.54` | `1.003 s` | `110.4 W` (`53 to 138`) | `2,132 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `16K` | `17,954` | `4,517.28` | `3.974 s` | `146.9 W` (`134 to 151`) | `2,795 MHz` |
| **Qwen4-35B-A3B** (`4.08 HQ`) | `32K` | `35,874` | `4,449.44` | `8.062 s` | `141.6 W` (`132 to 150`) | `2,757 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `16K` | `17,943` | `2,268.47` | `7.910 s` | `142.9 W` (`34 to 159`) | `2,608 MHz` |
| **Qwen3.8-Flash-Next** (`4.05bpw`) | `32K` | `35,863` | `2,263.38` | `15.845 s` | `140.0 W` (`131 to 143`) | `2,620 MHz` |
| **GLM-5.3-Flash** (`sc_2.60bpw`) | `16K` | `16,997` | `676.30` | `25.133 s` | `140.4 W` (`85 to 149`) | `2,761 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `4K` | `4,283` | `1,107.81` | `3.867 s` | `119.0 W` (`42 to 132`) | `2,769 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `16K` | `17,051` | `1,023.53` | `16.659 s` | `130.5 W` (`111 to 137`) | `2,890 MHz` |
| **Inkling-2-Mini** (`SAGE 4.09`) | `32K` | `34,075` | `900.32` | `37.847 s` | `129.6 W` (`110 to 138`) | `2,892 MHz` |

## Crucible v0.44.21: Inkling-2-Mini `+34%` to `+38%` Cold Prefill (`1,126 / 1,030 / 907 tok/s`) (ROCm 10.2)

As of `v0.44.21` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling-2-Mini replaces inline WHT-128 input transforms in wide (`>= 64` rows) EXL3 prefill projections and routed MoE with once-per-matrix/expert-group pre-transform kernels and 128-row `RM=8` Wave32 WMMA (`119` VGPRs, `32 KiB` LDS, `0` spills), raises default non-exact prefill chunk size from `512` to `2048` rows (`0` dynamic LDS in both MoE grouping kernels), and enables 2-WG/CU overlapped-LDS `InklingAttnFlashKernel` on SWA and within-rel chunks (`123/123` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `10/10` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.20` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling-2-Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.20` | `v0.44.21` | Delta | Notes |
|---|---:|---:|---:|---|
| Cold prefill `4K` | `816.2 tok/s` | `1,126.0 tok/s` | `+37.95%` | 128-row WMMA + 2048-row chunk + 2-WG/CU flash |
| Cold prefill `16K` | `747.2 tok/s` | `1,029.9 tok/s` | `+37.84%` | `4x` fewer routed expert weight DRAM reads |
| Cold prefill `32K` | `674.8 tok/s` | `906.7 tok/s` | `+34.38%` | `10/10` `CRUCIBLE_EXACT=1` SHA-256 parity |
| Decode (`B=1` AR, `B=1` `--dflash`, `B=8` greedy/sampled) | `v0.44.20` | flat to faster | `+0.12%` to `+0.45%` | `< 64`-row and DFlash `P=7` paths preserved |

## Crucible v0.44.20: Qwen4-35B-A3B Opt-In Hybrid `Q8` K / `Q4_1` V KV Cache (`-9.65 GiB` at `C=16 256K`, `12/12` `32K`/`128K` NIAH) (ROCm 10.2)

As of `v0.44.20` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), `--kv-cache-dtype q8-q4_1` stores QSA keys in `Q8_0-g32` (`272 B/head`) and values in affine `Q4_1-g32` (`160 B/head`, `864 B/pos` total: `-57.8%` vs `fp16`, `-20.6%` vs `q8`), keeping `fp16` as the default and `q8` unchanged (`1,182/1,182` Qwen4 and `955/955` Flash-Next zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are on live `crucible serve` with `Qwen4-35B-A3B` EXL3 `4.08 HQ`.

| `Qwen4-35B-A3B` `4.08 HQ` metric (`C=16` capacity / 2-round ABBA) | `fp16` | `q8` | `q8-q4_1` | Delta vs `q8` / `fp16` |
|---|---:|---:|---:|---|
| Peak UMA `C=16` `128K` (VRAM + GTT) | `72.16 GiB` | `51.50 GiB` | `46.69 GiB` | `-4.81 GiB` / `-25.47 GiB` |
| Peak UMA `C=16` `256K` (VRAM + GTT) | OOM (`>96 GiB`) | `76.53 GiB` | `66.88 GiB` | `-9.65 GiB` / fits (`~29 GiB` headroom) |
| Teacher-forced KL `short_256` / `long_4k` (vs `FP8 fp16`, `64` steps) | `0.001474` / `0.000850` | `0.001546` / `0.000692` | `0.002312` / `0.000259` | `64/64` (`100.0%`) top-1 on both |
| Benign `32K` + `128K` needle-in-a-haystack (`6` depths each) | `6/6` + `6/6` | `6/6` + `6/6` | `6/6` + `6/6` | `12/12` exact recall |
| `C=1` greedy `spec=0` (pure kernel) | `71.57 tok/s` | `71.16 tok/s` | `71.44 tok/s` | `+0.39%` / `-0.18%` |
| `C=16` sampled `spec=7` (`6K` long context) | `62.61 tok/s` | `65.28 tok/s` | `66.81 tok/s` | `+2.34%` / `+6.71%` |
| `16K` prefill (`14,733` tok) | `4,469.86 tok/s` | `4,487.87 tok/s` | `4,474.84 tok/s` | `-0.29%` / `+0.11%` |
| `128K` prefill (`124,610` tok, 6-run mean) | `32.8 s` | `31.7 s` | `31.3 s` | `-1.3%` / `-4.6%` wall time |

## Crucible v0.44.19: Inkling 2 Mini Multi-Stream `--dflash` (`158.7 tok/s` `B=8` Greedy, `151.0 tok/s` `T=1.0`, `1.82x to 1.92x`) (ROCm 10.2)

As of `v0.44.19` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini routes concurrent `--dflash` bursts (`B >= 3`) into batched AR while staging per-slot FP32 target taps via `DFlashScatterTapsSlotsKernel` (`9` VGPRs, `0` spills) into a pre-allocated 256-row deferred ring, flushing surviving slots back into solo DFlash via one batched `CommitDFlashContextTu` call (`119/119` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `7/7` `CRUCIBLE_EXACT=1` SHA-256 parity across `B=1 -> B=4 -> B=1` transitions). All measurements are 2-round interleaved ABBA runs on live `crucible serve --dflash --streams 8` against shipped `v0.44.18` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` `--dflash --streams 8` (2-round ABBA) | `v0.44.18` | `v0.44.19` | Delta | Notes |
|---|---:|---:|---:|---|
| `B=8` `--dflash` greedy (decode / e2e) | `87.06` / `78.22 tok/s` | `158.70` / `137.26 tok/s` | `+82.3%` (`1.82x`) / `+75.5%` | Deferred tap sync; `7/7` `CRUCIBLE_EXACT=1` parity |
| `B=8` `--dflash` `T=1.0` (decode / e2e) | `78.63` / `71.31 tok/s` | `150.98` / `131.41 tok/s` | `+92.0%` (`1.92x`) / `+84.3%` | Deferred tap sync; `7/7` `CRUCIBLE_EXACT=1` parity |
| `B=4` `--dflash` greedy (decode / e2e) | `86.71` / `78.06 tok/s` | `109.84` / `99.14 tok/s` | `+26.7%` (`1.27x`) / `+27.0%` | Batched AR burst + deferred tap flush |
| `B=2` `--dflash` greedy (decode / e2e) | `91.25` / `81.55 tok/s` | `91.21` / `81.52 tok/s` | `1.00x` | Threshold `B >= 3` keeps `B=2` on serial DFlash |
| `B=1` solo `--dflash` before / after burst | `103.56` / `103.61 tok/s` | `103.70` / `103.74 tok/s` | `+0.13%` (`1.00x`) | Math `142.3 tok/s`, code `65.1 tok/s` preserved |

## Crucible v0.44.18: Inkling 2 Mini Wave 2 (`159.7 tok/s` `B=8` OpenAI, `103.6 tok/s` `--dflash`, `49.8 tok/s` `B=1` AR) (ROCm 10.2)

As of `v0.44.18` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds split-K `B=8` EXL3 projections (`S=2` `qkvrg`, `S=4` `wo`), fused MoE weighted sum plus post-MLP ShortConv/residual on both multi-slot and solo `B=1` AR, 2-stage prefetch plus `LoadNT` in DFlash, decode-only `LoadNT` in BF16 message/router gates, and single-launch 2D rollback copy (`118/118` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.17` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.17` | `v0.44.18` | Delta | Notes |
|---|---:|---:|---:|---|
| `B=1` `--dflash` (`spec=7`, math + code) | `101.41 tok/s` | `103.58 tok/s` | `+2.14%` | Math `137.91 -> 142.16 tok/s` (`+3.08%`) |
| `B=8` default OpenAI `T=1.0` (no `"spec"`) | `156.57 tok/s` | `159.71 tok/s` | `+2.01%` | `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |
| `B=8` default OpenAI greedy (no `"spec"`) | `153.42 tok/s` | `155.97 tok/s` | `+1.67%` | `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |
| `B=1` AR greedy (`spec=0`) | `49.27 tok/s` | `49.84 tok/s` | `+1.16%` | Fused `B=1` MoE + post-MLP ShortConv (`-48` launches/tok) |
| Cold prefill `4K` / `16K` / `32K` | `815.01 / 750.21 / 675.68` | `814.90 / 751.29 / 676.84` | `-0.01% / +0.14% / +0.17%` | Flat / slightly faster |

## Crucible v0.44.17: Inkling 2 Mini `+19.3%` `B=8` OpenAI Decode (`156.3 tok/s`) and `101.5 tok/s` `--dflash` (ROCm 10.2)

As of `v0.44.17` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini fuses all five per-slot decode loops (`1,920 -> 240` launches/step), enables bitwise-exact `LoadNT` (`CACHE=4`) EXL3 streaming loads plus single-barrier `DevAttnResMixFused`, and adds numerics-B split-K=4 `wo` (`107/107` zero-spill kernels on both ROCm 10.2 and ROCm 7.2, `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve` against shipped `v0.44.16` on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload (2-round ABBA) | `v0.44.16` | `v0.44.17` | Delta | Power / notes |
|---|---:|---:|---:|---|
| `B=8` default OpenAI greedy (no `"spec"`) | `128.68 tok/s` | `153.43 tok/s` | `+19.23%` | `101.6 -> 111.1 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=8` default OpenAI `T=1.0` (no `"spec"`) | `130.99 tok/s` | `156.32 tok/s` | `+19.34%` | `101.6 -> 114.2 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=1` `--dflash` (`spec=7`, math + code) | `98.64 tok/s` | `101.45 tok/s` | `+2.85%` | `97.7 -> 98.8 W`; bit-exact under `CRUCIBLE_EXACT=1` |
| `B=1` AR greedy (`spec=0`) | `48.53 tok/s` | `49.23 tok/s` | `+1.45%` | `78.9 -> 79.7 W` (split-K=4 `wo` in numerics B) |
| Cold prefill `4K` / `16K` / `32K` | `814.97 / 748.53 / 674.36` | `811.88 / 747.72 / 674.66` | `-0.38% / -0.11% / +0.05%` | Flat; `8/8` `CRUCIBLE_EXACT=1` SHA-256 parity |

## Crucible v0.44.16: Inkling 2 Mini Default OpenAI `B=8` (`3.36x`) and Qwen4 BF16 GDN State (`+8.3%` `C=16`, `449.4 tok/s`) (ROCm 10.2)

As of `v0.44.16` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini routes concurrent standard OpenAI requests (`B=2..8`) directly into batched AR with no `"spec": 0` flag needed (`99/99` zero-spill, `8/8` `CRUCIBLE_EXACT=1` parity across `B=1 -> B=4 -> B=1` transitions), and Qwen4-35B-A3B enables BF16 GDN recurrent state storage by default in numerics B (`1,159/1,159` zero-spill, `kl_mean = 0.000115..0.000201`, `128/128` top-1 agreement, `6/6` `32K`/`128K` needles, `9/9` `CRUCIBLE_EXACT=1` parity). All measurements are 2-round interleaved ABBA runs on live `crucible serve`.

| Model and workload (2-round ABBA) | Baseline | `v0.44.16` | Delta | Quality / notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, `B=8` standard OpenAI greedy (`--streams 8`) | `38.69 tok/s` | `130.12 tok/s` | `+236.30%` (`3.36x`) | No `"spec": 0` needed; `8/8` exact parity |
| Inkling 2 Mini `SAGE 4.09`, `B=8` standard OpenAI `T=1.0` (`--streams 8`) | `35.66 tok/s` | `118.63 tok/s` | `+232.62%` (`3.33x`) | No `"spec": 0` needed; `8/8` exact parity |
| Inkling 2 Mini `SAGE 4.09`, `B=1` solo DSpark greedy / sampled / `--dflash` | `34.38 / 30.62 / 57.06` | `34.33 / 30.63 / 57.08` | `-0.13% / +0.05% / +0.03%` | Solo speculation preserved |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (BF16 GDN vs FP32) | `414.89 tok/s` (`60.52 ms`) | `449.36 tok/s` (`57.85 ms`) | `+8.31%` (`-4.42%` ms/pass) | Peak `450.01 tok/s`; `128/128` top-1, `6/6` needles |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (BF16 GDN vs FP32) | `56.34 ms/pass` | `54.66 ms/pass` | `-2.98%` ms/pass | Default-unset verify: `379.39 tok/s` (`54.07 ms`) |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled (BF16 GDN vs FP32) | `107.23 tok/s` | `110.47 tok/s` | `+3.02%` | `-1.7 W`; default-unset verify `110.69 tok/s` |
| Qwen4 `4.08 HQ`, `16K` cold prefill (BF16 GDN vs FP32) | `4,433.2 tok/s` | `4,490.0 tok/s` | `+1.28%` | Default-unset verify `4,537.59 tok/s` |

## Crucible v0.44.15: Qwen3.8-Flash-Next `4.05 bpw` `+29.1%` `C=8` and `+8.9%` `C=4` Sampled Decode (ROCm 10.2)

As of `v0.44.15` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Qwen3.8-Flash-Next adds single-pass `LoadNT` INT8 WMMA hyper-connection decode (`hc_wmma2.h`), `R=9..32` wide-verify WMMA (`PrefillGemmOutKernel<1,2>`), default-on bitwise-equal `GdnVerifyKernel`, and `C=8` 16-row batched MTP (`938/938` zero-spill ROCm 10.2 kernels, `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity). All measurements are cumulative 2-round interleaved ABBA results against `v0.44.13` on `Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6`.

| Flash-Next `4.05 bpw` workload (2-round ABBA) | `v0.44.13` | `v0.44.15` | Delta | Latency / notes |
|---|---:|---:|---:|---|
| `C=1` MTP-7 sampled | `71.19 tok/s` | `73.39 tok/s` | `+3.08%` | No-stall `39.36 -> 37.91 ms/pass` (`-3.69%`) |
| `C=4` MTP-7 sampled | `118.16 tok/s` | `128.62 tok/s` | `+8.86%` | No-stall `73.10 -> 68.66 ms/pass` (`-6.08%`) |
| `C=8` MTP-7 sampled | `119.12 tok/s` | `153.74 tok/s` | `+29.06%` | 16-row batched MTP (`accept 1.00 -> 1.79`) |
| Cold prefill `16K` | `2,363.99 tok/s` | `2,368.76 tok/s` | `+0.20%` | Flat; `9/9` `CRUCIBLE_EXACT=1` SHA-256 parity |

## Crucible v0.44.14: Inkling 2 Mini `B=8` Batched AR (`2.57x`) and `64K` Split-KV / Long-Context Prefill (ROCm 10.2)

As of `v0.44.14` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds `B=1..8` multi-slot batched AR decode (`gpu_slot_batch.h`), tiled long full-attention, and `64K` split-KV attention (`gpu_attention_flash.h`) with `99/99` zero-spill kernels across ROCm 7.2 and 10.2. All measurements ran live on unmodified `crucible serve` against the shipped `v0.44.13` ROCm 10.2 plugin on `Inkling-2-Mini` SAGE EXL3 `4.09 bpw`.

| Inkling 2 Mini `SAGE 4.09` workload | `v0.44.13` | `v0.44.14` | Delta | Parity / verification |
|---|---:|---:|---:|---|
| `B=8` batched AR, greedy (`8 x 256` tok, `spec=0`) | `46.98 tok/s` | `120.60 tok/s` | `+156.7%` (`2.57x`) | `8/8` exact SHA-256 match vs `B=1` |
| `B=8` batched AR, `T=1.0` (`8 x 256` tok, `spec=0`) | `46.36 tok/s` | `114.59 tok/s` | `+147.2%` (`2.47x`) | `8/8` exact SHA-256 match vs `B=1` |
| Cold prefill `4K` (`3,823` tok, 2-round ABBA) | `803.96 tok/s` | `818.39 tok/s` | `+1.79%` | `cache=0` |
| Cold prefill `16K` (`15,289` tok, 2-round ABBA) | `707.90 tok/s` | `752.55 tok/s` | `+6.31%` | `cache=0` |
| Cold prefill `32K` (`30,556` tok, 2-round ABBA) | `617.45 tok/s` | `684.85 tok/s` | `+10.92%` | `cache=0` |
| `78K` (`78,056` tok) prefill (`> 64K` split-KV) | `437.75 tok/s` | `534.86 tok/s` | `+22.18%` | Exact needle retrieved |
| `78K` (`78,056` tok) AR decode (`64` tok) | `9.96 tok/s` | `24.89 tok/s` | `+149.9%` (`2.50x`) | Exact needle retrieved |
| `78K` (`78,056` tok) DSpark decode (`64` tok) | `10.11 tok/s` | `24.83 tok/s` | `+145.6%` (`2.46x`) | Exact needle retrieved |
| `128K` (`118,061` tok, `--ctx 131072`) AR | `> 300 s` timeout | `453.89` pf / `13.48` dec | End-to-end pass | `260.1 s` prefill, exact needle retrieved |

## Crucible v0.44.13: Inkling 2 Mini Native DFlash 2 (`--dflash`) + HIP Graphs and GLM-5.3-Flash `C=4` Pass-Time Cut (ROCm 10.2)

As of `v0.44.13` (Dec 13, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), Inkling 2 Mini adds opt-in native zero-Python DFlash 2 (`--dflash`, `incoai/Inkling-2-Mini-DFlash2`) and bounded `1..8`-row HIP graph replay (`96/96` zero-spill, `4/4` exact SHA-256 text parity against AR), and GLM-5.3-Flash expands `K=4..6` decode WMMA (`>= 32` output groups) plus non-temporal KDA state streaming at `B >= 2` (`191/191` zero-spill, `7/7` `CRUCIBLE_EXACT=1` parity).

| Model and workload | Baseline | `v0.44.13` | Delta | Notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, math greedy (`256` tok, `--dflash` `spec=7` vs AR) | `47.62 tok/s` | `76.75 tok/s` | `+61.2%` | Exact SHA-256 text match (`e641eef12464268f`) |
| Inkling 2 Mini `SAGE 4.09`, math `T=1.0` (`256` tok, `--dflash` `spec=7` vs AR) | `47.00 tok/s` | `69.01 tok/s` | `+46.8%` | Exact SHA-256 text match (`8c13a70cf503b281`) |
| Inkling 2 Mini `SAGE 4.09`, code greedy (`256` tok, `--dflash` `spec=7` vs AR) | `47.89 tok/s` | `57.66 tok/s` | `+20.4%` | Exact SHA-256 text match (`b7048af599f930a7`) |
| Inkling 2 Mini `SAGE 4.09`, code `T=1.0` (`256` tok, `--dflash` `spec=7` vs AR) | `47.25 tok/s` | `48.43 tok/s` | `+2.5%` | Exact SHA-256 text match (`7e8704931f1d35d3`) |
| Inkling 2 Mini `SAGE 4.09`, cold prefill (`5,614` tok, `cache_n=0`) | n/a (`5,614`-tok prompt) | `771.72 tok/s` | Preserved | Wave32 WMMA prefill retained (`v0.44.12` `4K` ref: `801.01 tok/s`) |
| GLM-5.3-Flash `sc_2.60bpw`, `C=4` MTP-3 sampled (2-round ABBA vs `v0.44.11`) | `185.24 ms/pass` (`41.17 tok/s`) | `172.49 ms/pass` (`41.69 tok/s`) | `-6.88%` ms/pass (`-8.94%` no-stall) | `179.83 -> 163.75 ms/pass` all-4 no-stall; `+1.24%` agg tok/s |
| GLM-5.3-Flash `sc_2.60bpw`, `C=1` AR / `C=1` MTP-3 greedy / `16K` prefill | `15.86 / 25.47 / 730.71 tok/s` | `15.84 / 25.50 / 729.25 tok/s` | `-0.09% / +0.10% / -0.20%` | Flat; `7/7` `CRUCIBLE_EXACT=1` parity |

## Crucible v0.44.12: Inkling 2 Mini `+142.3%` Prefill and Qwen4 `425.6 tok/s` Sampled `C=16` (ROCm 10.2)

As of `v0.44.12` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved same-prompt ABAB runs vs `v0.44.11` measured Wave32 WMMA prefill and vectorized BF16 message/router gates on Inkling 2 Mini (`SAGE 4.09 bpw`, `83/83` zero-spill, `6/6` `CRUCIBLE_EXACT=1` parity) and MALL-preserving streaming GDN state stores plus single-pass 32-row EXL3 ring projections on Qwen4 `4.08 HQ` (`1,159/1,159` zero-spill, `9/9` `CRUCIBLE_EXACT=1` parity).

| Model and workload (same-prompt ABAB) | `v0.44.11` baseline | `v0.44.12` | Delta | Power / notes |
|---|---:|---:|---:|---|
| Inkling 2 Mini `SAGE 4.09`, `4K` prefill (`3,765` tok) | `330.58 tok/s` | `801.01 tok/s` | `+142.31%` (`2.42x`) | `138.9 W` (`-5.9 W`, `4.70 s`) |
| Inkling 2 Mini `SAGE 4.09`, `AR` (`spec=0`, `2x256` tok) | `40.03 tok/s` | `48.31 tok/s` | `+20.70%` | `79.1 W` |
| Inkling 2 Mini `SAGE 4.09`, `spec=3` (`2x256` tok) | `39.67 tok/s` | `44.32 tok/s` | `+11.70%` | `98.5 W` |
| Inkling 2 Mini `SAGE 4.09`, `spec=7` (`2x256` tok) | `30.75 tok/s` | `32.30 tok/s` | `+5.05%` | `113.3 W` |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `389.37 tok/s` (`62.41 ms/pass`) | `425.56 tok/s` (`60.42 ms/pass`) | `+9.30%` (`-3.19%` ms/pass) | `110.4 W` (`+12.68%` vs `v0.44.10`) |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `351.73 tok/s` (`57.81 ms/pass`) | `354.49 tok/s` (`56.21 ms/pass`) | `+0.78%` (`-2.78%` ms/pass) | `107.1 W` |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled | `107.58 tok/s` | `107.60 tok/s` | `+0.02%` | `97.3 W` (flat) |
| Qwen4 `4.08 HQ`, `16K` prefill (`14,733` tok) | `4,511.38 tok/s` | `4,503.30 tok/s` | `-0.18%` | `138.3 W` (flat) |

## Crucible v0.44.11: Qwen4 `406.6 tok/s` Sampled `C=16`, Flash-Next `+6.5%` Prefill, and GLM Hardening (ROCm 10.2)

As of `v0.44.11` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved same-prompt ABAB runs vs `v0.44.10` measured single-pass `R=17..32` INT8 WMMA hyper-connections on Qwen4 `4.08 HQ` (`1,158/1,158` zero-spill, `9/9` `CRUCIBLE_EXACT=1` parity), the FP16 bulk prefill residual stream on Flash-Next `4.05 bpw` (`929/929` zero-spill, `6/6` `CRUCIBLE_EXACT=1` parity), and GLM-5.3-Flash review hardening (`188/188` zero-spill, `7/7` `CRUCIBLE_EXACT=1` parity).

| Model and workload (same-prompt ABAB) | `v0.44.10` baseline | `v0.44.11` | Delta | Power / notes |
|---|---:|---:|---:|---|
| Qwen4 `4.08 HQ`, `C=16` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `377.67 tok/s` | `406.57 tok/s` | `+7.65%` | `108.7 W`, `62.96 ms/pass` (`-5.43%`) |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 sampled (`T=0.7, top_p=0.80, top_k=20, P=1.5`) | `335.00 tok/s` | `352.60 tok/s` | `+5.25%` | `107.1 W`, `57.05 ms/pass` (`-7.26%`) |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 sampled | `107.58 tok/s` | `107.69 tok/s` | `+0.10%` | `98.0 W` (flat) |
| Qwen4 `4.08 HQ`, `16K` prefill (`14,733` tok) | `4,488.68 tok/s` | `4,507.48 tok/s` | `+0.42%` | `137.8 W` (flat) |
| Flash-Next `4.05 bpw`, `16K` prefill (`14,722` tok) | `2,180.96 tok/s` | `2,321.75 tok/s` | `+6.46%` | `136.6 W`, `64/64` exact greedy match |
| Flash-Next `4.05 bpw`, `C=4` MTP-7 sampled (`4x256` tok) | `113.70 tok/s` | `115.99 tok/s` | `+2.02%` | `125.8 W` (`-0.6 W`) |
| Flash-Next `4.05 bpw`, `C=1` MTP-7 greedy (`2x256` tok) | `69.59 tok/s` | `69.57 tok/s` | `-0.04%` | `106.1 W` (`-1.8 W`) |
| GLM-5.3-Flash `sc_2.60bpw`, `C=1` AR / `C=1` MTP-3 greedy / `C=4` MTP-3 sampled | `15.79 / 25.45 / 41.34 tok/s` | `15.86 / 25.51 / 41.28 tok/s` | `+0.41% / +0.24% / -0.15%` | `-0.8 W` at `C=4`; `8/8` review items hardened |

## Crucible v0.44.10: GLM-5.3-Flash Cold-Start, Prefill, and Decode Updates (ROCm 10.2)

As of `v0.44.10` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), GLM-5.3-Flash (`sc_2.60bpw`, `108.92 GB`) gains sequential single-shard streaming cold starts (`Fixes #69`), tiled prefill projections with shared KDA state, and a Q2 coarse draft head with `RM=1` WMMA and fused rollback (`188/188` zero-spill kernels, `7/7` `CRUCIBLE_EXACT=1` raw token-ID parity).

| GLM-5.3-Flash workload (`sc_2.60bpw`, same-prompt ABAB) | Baseline (`v0.44.9` / prefill-only) | `v0.44.10` | Delta | Notes |
|---|---:|---:|---:|---|
| Cold start to ready (`108.92 GB`, evicted) | `93.5 s` (`20.0 GiB` RSS, `609 MiB` swap) | `39.8 s` (`982 MiB` RSS, `0 MiB` swap) | `20.8x` lower RSS | `1` open shard fd, `2,126` `fadvise` evictions |
| Cold `16K` prefill (`16,195` tok, vs `v0.44.9`) | `609.4 tok/s` (`26.53 s`) | `665.7 tok/s` (`24.28 s`) | `+9.24%` | `141.0 W`, `2,784 MHz` |
| Cold `32K` prefill (`32,570` tok, vs `v0.44.9`) | `606.5 tok/s` (`53.73 s`) | `659.7 tok/s` (`49.39 s`) | `+8.78%` | `139.9 W`, `2,756 MHz` |
| `C=1` MTP-3 greedy decode (ABAB vs prefill-only) | `24.54 tok/s` | `25.46 tok/s` | `+3.75%` | `-1.7 W` vs prefill-only |
| `C=4` MTP-3 sampled decode (ABAB `T=1.0, top_p=0.95`, vs prefill-only) | `37.43 tok/s` | `40.45 tok/s` | `+8.07%` | `-0.7 W` vs prefill-only |

Qwen4 `4.08 HQ` (`1,155/1,155` zero-spill, `5/5` `CRUCIBLE_EXACT=1` parity) overlaps sampled solo MTP catch-up and removes one redundant `choice_` D2H sync per draft step (`C=1` sampled `108.59 -> 108.88 tok/s`, `+0.27%`, `19.47 ms/round` vs `19.54 ms` greedy; `C=16` sampled `368.77 -> 371.21 tok/s`, `+0.66%`).

## Crucible v0.44.9: Paired ABAB Updates and Inkling 2 Mini 4-Pack Shootout (ROCm 10.2)

As of `v0.44.9` (Dec 12, 2026, Radeon 8060S `gfx1151`, 128 GB UMA, ROCm 10.2, `platform_profile=performance`), paired interleaved ABAB runs measured the penalty-aware GPU top-k shortlist, Qwen4 expert-ordered route compaction, Flash-Next spill-free grouped keyed-sampled MTP drafts, and the prebuilt Inkling 2 Mini plugin (`libcrucible_inkling2.so`).

### Penalty-aware shortlist, Qwen4 wide routing, and Flash-Next grouped drafts (`P=1.5`, `384` tokens)

All Qwen4 (`4.08 HQ`) and Flash-Next (`4.05 bpw`) runs used the vendor non-thinking sampled preset (`T=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`) and matched `100%` raw token-ID SHA-256 digests under `CRUCIBLE_EXACT=1` (including `16/16` Qwen4 and `4/4` Flash-Next concurrent streams).

| Model and mode | `v0.44.8` baseline (tok/s) | Shortlist only (tok/s) | `v0.44.9` final (tok/s) | Cumulative gain vs `v0.44.8` | Final PPT (W) |
|---|---:|---:|---:|---:|---:|
| Qwen4 `4.08 HQ`, `C=1` AR | `69.48` | `70.45` | `70.47` | `+1.4%` | `95.1 W` |
| Qwen4 `4.08 HQ`, `C=1` MTP-7 | `107.41` | `111.78` | `111.82` | `+4.1%` | `94.3 W` |
| Qwen4 `4.08 HQ`, `C=12` MTP-7 | `309.07` | `328.90` | `336.78` | `+9.0%` | `111.5 W` (`-8.9 W` vs shortlist) |
| Qwen4 `4.08 HQ`, `C=16` MTP-7 | n/a | `353.63` | `368.98` | `+4.3%` vs shortlist | `111.9 W` (`-9.3 W` vs shortlist) |
| Flash-Next `4.05 bpw`, `C=1` AR | `38.21` | `38.46` | `38.46` | `+0.7%` | `103.3 W` |
| Flash-Next `4.05 bpw`, `C=1` MTP-7 | `66.25` | `68.21` | `68.27` | `+3.0%` | `104.6 W` |
| Flash-Next `4.05 bpw`, `C=4` MTP-7 | `108.09` | `112.08` | `119.86` | `+10.9%` | `121.7 W` (`-1.6 W` vs shortlist) |

Flash-Next `C=1` greedy MTP-7 measured `66.32 -> 66.52 tok/s` (`+0.30%`, `102.1 W`).

### Inkling 2 Mini 4-Pack Shootout (`libcrucible_inkling2.so`, `63/63` zero-spill kernels)

Measured on `512`-token prompts across `5` interleaved pairs (`63` decode tokens per mode, `performance` profile). All four Phase 2 kernel commits preserved bit-exact `kl = 0` parity across `256` full-vocabulary logit rows and `2,224,512` router IDs.

| Pack | KL vs Native (`256` rows) | Top-1 agreement | `512`-tok prefill | `spec=0` (AR) | `spec=3` | `spec=7` | `spec=7` PPT (W) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SAGE EXL3 (`4.09 bpw`)** | `0.01192 nats` | `96.09%` | `418.0 tok/s` | `37.8 tok/s` | `69.8 tok/s` | `92.9 tok/s` | `129.2 W` |
| **turboderp EXL3 (`sc_5.10 bpw`)** | `0.00707 nats` | `95.70%` | `413.0 tok/s` | `32.3 tok/s` | `63.5 tok/s` | `84.1 tok/s` | `127.9 W` |
| **Hybrid (Native exp + SAGE K6)** | `0.00627 nats` | `97.27%` | `156.1 tok/s` | `30.1 tok/s` | `44.7 tok/s` | `53.7 tok/s` | `131.5 W` |
| **Native (`NVFP4/MXFP8` ref)** | `0.00000 nats` | `100.00%` | `145.2 tok/s` | `22.9 tok/s` | `37.1 tok/s` | `44.8 tok/s` | `128.0 W` |

## Crucible v0.44.8: Greedy Roofline vs Vendor Sampled (ROCm 10.2, 102-Arm Sweep)

As of `v0.44.8` (Dec 12, 2026), all `102` arms across `12` suites ran on one AMD Ryzen AI Max+ 395 system (Radeon 8060S `gfx1151`, 128 GB unified memory, ROCm 10.2, `platform_profile=performance`, isolated runs with zero concurrent GPU work).
Power and GPU clock telemetry sampled `power1_average` and `pp_dpm_sclk` at 100 ms intervals during every arm.

### Why show both greedy and vendor-sampled decoding?

Greedy decoding (`T=0`) is myopic: it always picks the single highest-probability next token.
When a model faces a 51% vs 49% choice during reasoning or tool calling, greedy takes the same wrong turn on every retry.
Repeated thoughts reinforce the same next token and trap the model in loops.

Modern reasoning models are trained with sampled rollouts, not greedy decoding.
For daily coding use, set `temperature > 0` with `top_p`, `top_k`, and `presence_penalty` at the model producer's recommended values.
In `v0.44.8`, Crucible applies those family defaults automatically when the request omits them, while explicit `temperature: 0` stays strictly greedy.

We publish both columns side by side: greedy gives an apples-to-apples engine ceiling against public leaderboards, and vendor-sampled shows the speed you get in daily coding work.

### Power regimes: 140 W boost prefill vs bandwidth-bound decode

- **Cold prefill is compute-bound and holds `140 W` boost continuously:** Qwen4 `4.08 HQ` reaches `4,616 tok/s` at `16K` (`3.42 s`), `4,498 tok/s` at `32K` (`7.04 s`), and `4,119 tok/s` at `122K` (`29.59 s`, `140.0 W`). During a 4-minute continuous soak (`52` back-to-back `16K` prefills), the GPU held `139.9 W` (`2,676 to 2,690 MHz`) throughout.
- **Sustained decode is memory-bandwidth-bound and runs below the `140 W` prefill boost ceiling:** Single-stream MTP decode draws `103 to 123 W` (`89 to 112 W` AR) at `2,883 to 2,900 MHz`, and multi-stream decode draws `111 to 138 W` because LPDDR5X-8533 memory bandwidth caps throughput before power does.

### 1. Qwen4-35B-A3B (`4.08 bpw HQ` and `5.05 bpw`)

Vendor-sampled settings (thinking off): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
Thinking on (`2,048` cap): `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`.
Decode runs generated `384` output tokens with MTP-7.
Exact AR-vs-MTP token-ID SHA-256 parity matched on every `C=1`, `C=4`, and `C=8` pair (`C=12` and `C=16` ran with default `CRUCIBLE_EXACT=0`).

| Pack and mode | Build | Greedy AR -> MTP-7 (tok/s) | Vendor-sampled AR -> MTP-7 (tok/s) | MTP-7 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `4.08 HQ`, `C=1` | `v0.44.7` | `72.08 -> 138.63` | `71.27 -> 122.91` | `116.4 / 112.4` | `2,898 MHz` |
| `4.08 HQ`, `C=1` | `v0.44.8` | `70.34 -> 138.09` | `69.35 -> 121.35` | `116.5 / 112.1` | `2,896 MHz` |
| `4.08 HQ`, `C=1` (thinking on) | `v0.44.8` | `69.70 -> 128.29` | `69.03 -> 115.98` | `115.8 / 115.0` | `2,900 MHz` |
| `4.08 HQ`, `C=4` | `v0.44.8` | `181.76 -> 245.67` | `175.22 -> 241.39` | `123.0 / 122.0` | `2,898 MHz` |
| `4.08 HQ`, `C=8` | `v0.44.8` | `248.76 -> 285.78` | `239.06 -> 275.07` | `127.8 / 123.7` | `2,899 MHz` |
| `4.08 HQ`, `C=12` | `v0.44.7` | `286.00 -> 397.53` | `263.78 -> 303.48` | `122.1 / 112.2` | `2,900 MHz` |
| `4.08 HQ`, `C=12` | `v0.44.8` | `272.76 -> 386.74` | `261.05 -> 370.49` (`+22.1%`) | `125.1 / 121.7` | `2,899 MHz` |
| `4.08 HQ`, `C=16` | `v0.44.8` | `297.50 -> 399.25` | `281.47 -> 383.12` | `127.0 / 118.1` | `2,900 MHz` |
| `5.05 bpw`, `C=1` | `v0.44.8` | `59.38 -> 101.18` | `58.82 -> 98.51` | `105.2 / 103.3` | `2,898 MHz` |
| `5.05 bpw`, `C=12` | `v0.44.8` | `266.35 -> 331.56` | `249.59 -> 313.54` | `114.6 / 111.3` | `2,900 MHz` |

| Pack and prefill workload | Build | Prompt tokens (cached) | Speed (tok/s) | TTFT | Measured PPT (mean / range) | Median clock |
|---|---|---:|---:|---:|---:|---:|
| `4.08 HQ`, cold `4K` | `v0.44.8` | `4,020` (`0`) | `4,283.17` | `0.939 s` | `92.7 W` (`55 to 113`) | `1,877 MHz` |
| `4.08 HQ`, cold `16K` (boost) | `v0.44.8` | `15,803` (`0`) | `4,615.54` | `3.424 s` | `140.1 W` (`111 to 152`) | `2,717 MHz` |
| `4.08 HQ`, cold `32K` (boost) | `v0.44.8` | `31,689` (`0`) | `4,498.49` | `7.044 s` | `150.3 W` (`140 to 154`) | `2,784 MHz` |
| `4.08 HQ`, cold `122K` (boost) | `v0.44.8` | `121,864` (`0`) | `4,119.07` | `29.585 s` | `140.0 W` (`123 to 147`) | `2,708 MHz` |
| `4.08 HQ`, cold `16K` (post-4m soak) | `v0.44.8` | `15,805` (`0`) | `4,529.60` | `3.489 s` | `139.6 W` (`133 to 143`) | `2,677 MHz` |
| `4.08 HQ`, cold `32K` (post-4m soak) | `v0.44.8` | `31,691` (`0`) | `4,412.23` | `7.183 s` | `139.7 W` (`130 to 144`) | `2,683 MHz` |
| `4.08 HQ`, warm `64K` + `2K` tail | `v0.44.7` | `63,476` (`61,440`) | `2,949.2` | `0.691 s` | `137.1 W` | `2,750 MHz` |
| `4.08 HQ`, warm `64K` + `2K` tail | `v0.44.8` | `63,476` (`61,440`) | `3,026.8` | `0.673 s` | `137.6 W` | `2,786 MHz` |
| `5.05 bpw`, cold `16K` (boost) | `v0.44.8` | `15,803` (`0`) | `4,578.75` | `3.451 s` | `125.0 W` (`52 to 150`) | `2,502 MHz` |
| `5.05 bpw`, cold `32K` (boost) | `v0.44.8` | `31,689` (`0`) | `4,443.61` | `7.131 s` | `150.7 W` (`134 to 155`) | `2,760 MHz` |

### 2. GLM-5.3-Flash (`sc_2.60bpw`)

Vendor-sampled settings: `temperature=1.0`, `top_p=0.95`, `top_k=0`, `presence_penalty=0`.
Decode runs generated `384` output tokens with MTP-3.
Every `v0.44.8` AR-vs-MTP-3 pair matched exact token-ID SHA-256 digests.

| Concurrency | Build | Greedy AR -> MTP-3 (tok/s) | Vendor-sampled AR -> MTP-3 (tok/s) | MTP-3 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `C=1` | `v0.44.7` | `15.73 -> 29.18` | `15.45 -> 27.27` | `103.9 / 105.0` | `2,900 / 2,849 MHz` |
| `C=1` | `v0.44.8` | `15.71 -> 28.74` | `15.58 -> 27.28` | `104.2 / 104.7` | `2,900 / 2,883 MHz` |
| `C=4` | `v0.44.7` | `41.03 -> 47.15` | `35.41 -> 42.79` | `121.5 / 118.1` | `2,899 / 2,810 MHz` |
| `C=4` | `v0.44.8` | `39.62 -> 57.02` (`+20.9%`) | `36.07 -> 49.64` (`+16.0%`) | `125.7 / 123.5` | `2,899 / 2,854 MHz` |

| Prefill workload | Build | Prompt tokens | Speed (tok/s) | TTFT | Measured PPT | Median clock |
|---|---|---:|---:|---:|---:|---:|
| Cold `16K` | `v0.44.7` | `16,103` | `557.52` | `28.883 s` | `129.2 W` | `2,859 MHz` |
| Cold `16K` | `v0.44.8` | `16,103` | `616.24` (`+10.5%`) | `26.131 s` | `135.5 W` | `2,804 MHz` |
| Cold `32K` | `v0.44.7` | `32,019` | `545.83` | `58.661 s` | `133.3 W` | `2,855 MHz` |
| Cold `32K` | `v0.44.8` | `32,019` | `611.97` (`+12.1%`) | `52.321 s` | `138.9 W` | `2,809 MHz` |

### 3. Qwen3.8-Flash-Next (`4.05 bpw`, `CRUCIBLE_PF_LAUNCH_ROWS=8192+128`)

Vendor-sampled settings (thinking off): `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`.
Decode runs generated `384` output tokens with MTP-7.

| Concurrency | Build | Greedy AR -> MTP-7 (tok/s) | Vendor-sampled AR -> MTP-7 (tok/s) | MTP-7 PPT (W) | Median clock |
|---|---|---:|---:|---:|---:|
| `C=1` | `v0.44.7` | `38.50 -> 90.49` | `38.20 -> 82.69` | `125.2 / 122.3` | `2,895 MHz` |
| `C=1` | `v0.44.8` | `38.34 -> 90.20` | `38.13 -> 82.81` | `123.2 / 121.5` | `2,892 MHz` |
| `C=4` | `v0.44.7` | `97.15 -> 149.14` | `92.96 -> 132.85` | `134.5 / 129.9` | `2,897 MHz` |
| `C=4` | `v0.44.8` | `96.97 -> 142.71` | `91.90 -> 132.08` | `137.8 / 131.9` | `2,898 MHz` |

| Prefill workload (`v0.44.8`) | Prompt tokens | Speed (tok/s) | TTFT | Measured PPT (mean / range) | Median clock |
|---|---:|---:|---:|---:|---:|
| Cold `16K` (boost) | `15,792` | `2,085.35` | `7.573 s` | `137.4 W` (`25 to 157`) | `2,728 MHz` |
| Cold `32K` (boost) | `31,678` | `2,062.06` | `15.362 s` | `142.4 W` (`131 to 154`) | `2,665 MHz` |
| Cold `122K` (boost) | `121,853` | `1,983.35` | `61.438 s` | `139.9 W` (`113 to 149`) | `2,649 MHz` |
| Cold `16K` (post-122K warm) | `15,792` | `2,059.26` | `7.669 s` | `139.7 W` (`131 to 144`) | `2,644 MHz` |
| Cold `32K` (post-122K warm) | `31,678` | `2,051.06` | `15.445 s` | `139.8 W` (`127 to 145`) | `2,642 MHz` |

## Reproducible long-context suite (4K to 1M)

`tools/bench_prompts.py` builds deterministic, license-clean prompts for three workloads that separate speculative
decoding behavior: `prose` (original technical narrative), `code` (C++20 module implementation), and `copy` (verbatim
retrieval and 2-field edit of a target specification placed at 50% context depth).

Measured live on Radeon 8060S (128 GB, ROCm 7.2.4, performance power profile, Dec 4, 2026, `v0.42.6`, greedy
decoding at `temperature 0`, `--prefill 4096 --spec 7 --lookup 7 --n 256`, 1 run per cell, 255 decode tokens). Prefill
rates are the average over the whole prompt (median of the 3 workloads `prose`, `code`, and `copy`, 1 run each), plus
the incremental depth-segment rate `(N1 - N0) / (T1 - T0)` derived from the runs at 2 tiers. Decode rates are measured
at that context depth. In every `copy` run, all 255 generated tokens (about half of the 524-token block, including
both edits) matched the edited target block verbatim. The binary of the sweep is not recorded. The MTP code path is the
same in v0.42.0 to v0.42.6. The DFlash2 rows finished before the v0.42.3 NaN-row fix. That fix does not change the
tokens of normal rows.

### Qwen3.8-Flash-Next (EXL3 4.05 bpw, MTP (`mtp.fc` K5) + prompt lookup, 4K to 512K YaRN)

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/flashnext-405-decode-by-workload-dark.svg"><img src="img/flashnext-405-decode-by-workload-light.svg" width="412" alt="Line chart: Flash-Next 4.05 bpw: Decode at depth, greedy decode speed at this context depth (MTP (mtp.fc K5) + lookup, --spec 7 --lookup 7; 512K yarn:2 test mode), in tokens per second: copy from 121.1 at 4K to 104.4 at 512K; code from 84.5 at 4K to 74.7 at 512K; prose from 52.0 at 4K to 49.1 at 512K. v0.42.6, Dec 4, 2026."></picture>
</p>

The 512K row ran with `CRUCIBLE_ROPE_MODE=yarn:2`, a test-only mode that applies YaRN from token 0; the served `long`
layout uses `auto:2`.

| Context | RoPE mode | Prompt tokens | Prefill avg over whole prompt (median, 3 workloads, 1 run each) | Prefill segment at depth `(N1-N0)/(T1-T0)`, derived from 2 tiers | `prose` decode at depth (greedy) | `code` decode at depth (greedy) | `copy` decode at depth (greedy) |
|---|---|---:|---:|---:|---:|---:|---:|
| 4K | plain | 3,584 | 1,925 tok/s | 1,925 tok/s | 52.0 tok/s | 84.5 tok/s | 121.1 tok/s |
| 32K | plain | 32,256 | 2,143 tok/s | 2,173 tok/s | 53.0 tok/s | 79.1 tok/s | 122.7 tok/s |
| 128K | plain | 130,560 | 2,059 tok/s | 2,033 tok/s | 50.6 tok/s | 82.9 tok/s | 118.6 tok/s |
| 256K | plain | 261,632 | 1,783 tok/s | 1,574 tok/s | 50.5 tok/s | 85.9 tok/s | 111.8 tok/s |
| 512K | `yarn:2` | 523,776 | 1,497 tok/s | 1,290 tok/s | 49.1 tok/s | 74.7 tok/s | 104.4 tok/s |

Reproduce the Flash-Next suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/flashnext-bench --tiers 4k,32k,128k,256k,512k \
  --reserve 512 --checkpoint ~/models/Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6
CRUCIBLE_ROPE_MODE=yarn:2 build/engine/crucible gen ~/models/Qwen3.8-Flash-Next-exl3-4.05bpw_h6_ng6 \
  --ids-file /tmp/flashnext-bench/copy_512k.ids --ctx 524288 --prefill 4096 --spec 7 --lookup 7 --n 256
```

### Qwen4-35B-A3B (4K to 1M summary, greedy)

Full per-context tables, `MTP + lookup` vs `DFlash2` comparisons, and the reproducible `v0.42.13` head-to-head comparison against `Gufo v0.40.0` and `llama.cpp` (Vulkan and ROCm) live in [QWEN4.md](QWEN4.md). Summary at `4K`
(`3,584` prompt tokens) and `1M` (`1,048,064` prompt tokens, native 1M context, `CRUCIBLE_PLE_HOST=1`, greedy
`temperature 0`, `--spec 7 --lookup 7`, performance profile, Radeon 8060S, ROCm 7.2.4, Dec 4, 2026, `v0.42.6`):

| Checkpoint and drafter | 4K / 1M prefill avg over whole prompt (median, 3 workloads, 1 run each) | 4K `prose` / `code` / `copy` decode at depth (greedy) | 1M `prose` / `code` / `copy` decode at depth (greedy) |
|---|---:|---:|---:|
| EXL3 `5.05 bpw` (K8 `mtp.fc_hidden` + prompt lookup) | 3,358 / 1,908 tok/s | 69.4 / 107.7 / 178.3 tok/s | 55.6 / 73.7 / 140.5 tok/s |
| Official `FP8` (BF16 `mtp.fc_hidden` + prompt lookup) | 1,385 / 1,059 tok/s | 55.3 / 68.6 / 116.7 tok/s | 40.9 / 53.1 / 99.0 tok/s |

The Qwen4 EXL3 `4.08 bpw` long-context sweep with the BF16 `mtp.fc_hidden` sidecar follows in a later release.

Reproduce the Qwen4 suite:

```sh
python3 tools/bench_prompts.py --suite-dir /tmp/qwen4-bench --tiers 4k,32k,128k,256k,512k,1m \
  --reserve 512 --checkpoint ~/models/Qwen4-35B-A3B-EXL3-5.05bpw
CRUCIBLE_PLE_HOST=1 build/engine/crucible-qwen4 gen ~/models/Qwen4-35B-A3B-EXL3-5.05bpw \
  --ids-file /tmp/qwen4-bench/copy_1m.ids --ctx 1048576 --prefill 4096 --spec 7 --lookup 7 --n 256
```

## Published main results: October 3, 2026

Engine source: `origin/main` `c286bda`, with bulk prefill rows set to 4,096.
The engine and all 46 recorded source hashes match that published main commit.
The suite uses the 3.05 checkpoint and the fixed committed prompt IDs.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---:|---:|---:|
| 4,096 | 1,193.87 | 3.431 | 51.68% |
| 16,384 | 1,275.75 | 12.843 | 55.23% |
| 65,536 | 1,185.11 | 55.300 | 51.30% |

Each long run measures prefill through one target ID, with no warmup or decode loop.
The 64K small-row comparison is not run because it exceeds the 300-second execution limit.
The 2,310 tok/s reference includes EXL3 decode work. It does not model every long-context cost.

| Prompt | Serial tok/s | Serial ceiling % | Spec2 tok/s | Spec2 ceiling % | Accept % | Serial TTFT s | Spec2 TTFT s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code Fibonacci | 34.31 | 64.50 | 65.12 | 62.86 | 91.96 | 0.144 | 0.155 |
| Chat planning | 34.28 | 64.45 | 49.35 | 64.66 | 55.26 | 0.154 | 0.167 |
| Prose story | 34.31 | 64.49 | 50.34 | 65.08 | 56.00 | 0.155 | 0.167 |
| Copy Python | 34.31 | 64.49 | 67.44 | 62.77 | 99.07 | 0.288 | 0.324 |

All four measured 160-ID speculative sequences match their serial sequences.
The short run uses one warmup and one measured repetition per mode.
The full-head spec2 ceilings are 103.59, 76.33, 77.35, and 107.43 tok/s, respectively.
They use the 27.41 ms R=3 weight-read floor and measured delivered IDs per forward.
These percentages are model ratios, not hardware utilization measurements.

Bulk chat IDs differ from the earlier `e0bf131` small-row chat IDs.
The other three short outputs remain equal. Do not claim cross-path bitwise equality or an exact chat speedup.
Raw main evidence (`bench/suite/results/2026-10-03-main-c286bda/README.md`) includes commands, hashes, complete IDs, and logs.

## Three-repetition spread: published main 093fc4c

These six sessions use the newest published main available when they entered the queue.
Main `a60dfe2` was published during the wait. Its post-push regression is separate.
Every workload has three genuine measurements. All six process exit codes are zero.
All 46 engine source hashes match the exact `093fc4c` archive.
All short serial/spec2 pairs and all repeated output sequences match exactly.

Values below use **min / median / max**.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---|---|---|
| 4,096 | 1,245.95 / 1,268.30 / 1,272.63 | 3.219 / 3.230 / 3.287 | 53.94 / 54.90 / 55.09 |
| 16,384 | 1,278.20 / 1,286.31 / 1,293.91 | 12.662 / 12.737 / 12.818 | 55.33 / 55.68 / 56.01 |
| 65,536 | 1,172.26 / 1,185.20 / 1,189.86 | 55.079 / 55.295 / 55.906 | 50.75 / 51.31 / 51.51 |

One long session serves all three lengths, with no warmup and one target ID per length.
The context allocation fits the 64K request for every long measurement.
The short sessions use one discarded warmup per mode and 160 measured output IDs.

| Prompt | Serial tok/s | Full-head spec2 tok/s | Serial TTFT s | Spec2 TTFT s |
|---|---|---|---|---|
| Code Fibonacci | 34.488 / 34.603 / 34.638 | 65.279 / 65.716 / 66.395 | 0.144 / 0.144 / 0.147 | 0.153 / 0.155 / 0.157 |
| Chat planning | 34.596 / 34.625 / 34.626 | 49.499 / 49.528 / 49.555 | 0.154 / 0.154 / 0.155 | 0.167 / 0.167 / 0.167 |
| Prose story | 34.611 / 34.614 / 34.621 | 50.475 / 50.519 / 50.533 | 0.154 / 0.155 / 0.155 | 0.167 / 0.167 / 0.179 |
| Copy Python | 34.612 / 34.617 / 34.622 | 67.628 / 67.636 / 67.694 | 0.288 / 0.288 / 0.288 | 0.324 / 0.325 / 0.344 |

Median serial ceiling ratios are 65.06%, 65.10%, 65.08%, and 65.08%, respectively.
Median spec2 ceiling ratios are 63.44%, 64.89%, 65.31%, and 62.96%, respectively.
The model still uses the 27.41 ms R=3 floor and representative expert union of 22.4.
These are model ratios, not hardware utilization measurements.
The short TTFT spread includes isolated increases above five percent. Do not treat one sample as stable performance.

Raw repeated evidence (`bench/suite/results/2026-10-03-main-093fc4c-three/README.md`, in the tag `archive/pre-reset-2026-10-22`) preserves every measurement and source hash.
The repaired spread tool rejects renamed copies as independent samples.
It also protects primary inputs and rechecks their hashes before publication.

## Three-repetition spread: frozen main 45c3f0e

These six sessions freeze published main `45c3f0e`. They are not current-main `c5dfa33` results.
All 61 source hashes match the archive in every report. Every workload has three genuine measurements.
All repeated output sequences match. Each short serial/spec2 pair has 160 equal IDs.
Values use **min / median / max**.

| Prompt tokens | Prefill tok/s | Compute TTFT s | Percent of 2,310 tok/s reference |
|---:|---|---|---|
| 4,096 | 1103.204 / 1314.965 / 1349.608 | 3.035 / 3.115 / 3.713 | 47.758 / 56.925 / 58.425 |
| 16,384 | 1267.617 / 1321.632 / 1331.127 | 12.308 / 12.397 / 12.925 | 54.875 / 57.213 / 57.625 |
| 65,536 | 1155.110 / 1201.228 / 1206.973 | 54.298 / 54.557 / 56.736 | 50.005 / 52.001 / 52.250 |

| Prompt | Serial tok/s | Full-head spec2 tok/s | Median serial ceiling % | Median spec2 ceiling % |
|---|---|---|---:|---:|
| Code Fibonacci | 35.919 / 36.380 / 36.606 | 68.725 / 69.517 / 69.982 | 68.393 | 67.107 |
| Chat planning | 36.032 / 36.521 / 36.596 | 51.315 / 51.829 / 52.029 | 68.658 | 67.901 |
| Prose story | 36.061 / 36.437 / 36.557 | 52.466 / 52.709 / 52.871 | 68.501 | 68.145 |
| Copy Python | 36.296 / 36.323 / 36.565 | 70.627 / 70.727 / 71.036 | 68.286 | 65.837 |

The 4K range is wide. Do not use one sample as a stable performance claim.
Percentages are analytical model ratios, not measured hardware utilization.
Raw frozen evidence (`bench/suite/results/2026-10-03-main-45c3f0e-three/README.md`, in the tag `archive/pre-reset-2026-10-22`) preserves all six sessions and source verification as of `45c3f0e`.

## Post-push regression check

The command in [the suite guide](../bench/suite/README.md#post-push-regression) runs two short prompts and 4K prefill.
One checkpoint load serves serial/spec2 warmups, measured decode, and the first 4K target ID.
It compares complete IDs and rates with frozen published main reports.
The default threshold is five percent for throughput decreases and TTFT increases.
The tool returns nonzero on missing data, changed IDs, failed processes, or larger slowdowns.
A completed `c286bda` smoke passes all five comparisons with exact baseline IDs.
Its conservative admission estimate is 104.18 seconds.
The exact published `a60dfe2` regression also returns zero and passes all five comparisons.
Its two serial rates increase by 1.73% and 2.00%. Its two spec2 rates increase by 2.85% and 1.09%.
Its 4K prefill rate increases by 12.42%, with an 11.04% lower compute TTFT.
All five complete ID sequences match the frozen published baseline.
Raw regression evidence (`bench/suite/results/2026-10-03-regression-main-a60dfe2/README.md`, in the tag `archive/pre-reset-2026-10-22`) includes the outer exit code.
This performance check does not replace the mandatory correctness gates.

## Historical engine measurements

These runs predate `bench/suite`. Their prompt sets and timing paths differ.
The entries below preserve that distinction.

| Workload | Branch and commit | Measured result | Ceiling model | Percent |
|---|---|---:|---:|---:|
| Serial, 3.05, 160 outputs | speculative-decoding branch `44450ab` | 34.24 to 34.62 tok/s | 53.19 tok/s weight model | 64.4 to 65.1% |
| Code Fibonacci, adaptive speculation | speculative-decoding branch `72fcd5a` | 97.2 tok/s | Workload ceiling not measured | n/a |
| Copy, adaptive speculation and lookup | speculative-decoding branch `72fcd5a` | 130.6 tok/s | Estimated 235 to 260 tok/s | 50.2 to 55.6% |
| 4K prefill, v33 | prefill branch `5431bde` | 1,375.2 tok/s | 2,310 tok/s current dataflow | 59.5% |
| 16K prefill, v33 | prefill branch `5431bde` | 1,304.4 tok/s | Context-specific ceiling not established | n/a |

Evidence:

- The working notes of the two branches, October 2. They are not public.
- [Forward specification](FLASHNEXT_FORWARD.md#5-per-token-checkpoint-weight-byte-accounting), logical weight bytes.

The historical speculative runs use depth seven, a 32K adaptive draft head, and `--draft-q 0.3`.
The copy run also uses lookup depth seven.
Their percentages are estimates, not measured DRAM utilization.

The v33 prefill runs use a bulk path with different arithmetic from the small-row decode path.
The findings report oracle qualification and separate long-prompt checks.
Do not describe those prefill values as bitwise equality with serial recurrence.

## Fixed suite results: October 3, 2026

Engine source: speculative-decoding branch `44450ab`. Harness source: suite branch `933cd15`.
The run used the 3.05 checkpoint, one warmup, and one measured repetition.
It used the full draft head, depth two, and no lookup or adaptive policy.

| Prompt | Serial tok/s | Serial ceiling % | Spec tok/s | Acceptance % | Serial TTFT s | Spec TTFT s |
|---|---:|---:|---:|---:|---:|---:|
| Code Fibonacci | 34.11 | 64.13 | 65.90 | 91.96 | 0.385 | 0.389 |
| Chat planning | 34.16 | 64.21 | 50.49 | 57.43 | 0.451 | 0.463 |
| Prose story | 34.09 | 64.09 | 51.41 | 58.90 | 0.446 | 0.457 |
| Copy Python | 34.12 | 64.14 | 66.91 | 99.07 | 1.516 | 1.550 |

All four 160-ID speculative outputs match their serial outputs exactly.
One checkpoint load serves all 16 requests, including warmups.
Load plus plan preparation takes 33.97 seconds. The checkpoint loader itself reports 22.2 seconds.
The run uses `HSA_USERPTR_FOR_PAGED_MEM=0`.

Raw JSON, timings, and source hashes (`bench/suite/results/2026-10-03-spec444/results.json`, in the tag `archive/pre-reset-2026-10-22`)
provide the evidence. The adjacent Markdown table includes prefill rates.
These short-prefill rates are not the bulk prefill measurements above.
The separate ceiling annotation applies the representative R=3 route model to measured acceptance.
It preserves the original raw report and records its SHA-256.

| Prompt | Full-head spec2 ceiling tok/s | Measured percent of ceiling |
|---|---:|---:|
| Code Fibonacci | 103.59 | 63.62% |
| Chat planning | 78.39 | 64.41% |
| Prose story | 79.47 | 64.69% |
| Copy Python | 107.43 | 62.29% |

These are weight-read estimates, not measured hardware utilization.
The two full-head drafts and R=3 verification give a 27.41 ms step floor.
Ceiling evidence (`bench/suite/results/2026-10-03-spec444/ceiling-estimates.json`, in the tag `archive/pre-reset-2026-10-22`) includes every model input and source hash.

The published main table above contains the completed 4K, 16K, and 64K bulk measurements.
The 64K small-row case remains not run under the 300-second execution limit.

## Fixed suite method

The reproducible suite lives in [`bench/suite`](../bench/suite/README.md).
Its manifest commits all token IDs and their hashes.
The prompt classes are code, chat, prose, copy-heavy edits, and repeated-record long contexts.
The long inputs contain exactly 4K, 16K, and 64K IDs, where K means 1,024.

The default run uses four short prompts, one discarded warmup, and one measured repetition per mode.
It produces 160 output IDs with greedy serial decode and depth-two speculation.
There is no EOS stop and no reused prompt prefix.
This fixed output length measures throughput. It does not measure complete-answer latency or task quality.

Each harness process loads the checkpoint once and resets sequence state between requests.
It calls the selected engine's `RunGen` function.
It does not add event profiling or expert-count kernels to the timed path.
The runner starts each process through `gpu-run` (see `tools/gpu-run`) at priority three.
The helper holds the GPU lock only during the bounded resident process.
Each process has a 300-second timeout.

## Metrics

| Metric | Definition |
|---|---|
| Prefill tok/s | Prompt ID count divided by engine prefill seconds |
| Compute TTFT | Engine prefill time through the first target ID |
| Serial decode tok/s | Remaining `N - 1` IDs divided by serial decode seconds |
| Speculative decode tok/s | Remaining `N - 1` verified IDs divided by speculative decode seconds |
| Acceptance | Accepted drafts divided by proposed drafts |
| IDs per forward | Remaining `N - 1` IDs divided by target decode forwards |
| Percent of ceiling | Measured throughput divided by its stated ceiling, times 100 |

Compute TTFT excludes checkpoint load, request setup, tokenization, queue time, and network transport.
The load event reports checkpoint load and plan preparation separately.
Draft counters can include verified tokens beyond the requested final output length.

The JSON preserves individual repetitions and full output IDs.
The Markdown table does not hide variation behind a best-of-run selection.
For stable comparisons, run multiple repetitions and reverse the binary order.

## Ceiling models

### Serial decode

The 3.05 logical weight model uses 4,615,344,324 bytes per target token, including small gathers.
At 245.5 GB/s, its ideal time is 18.80 ms and its rate is 53.19 tok/s.
This model excludes recurrent-state traffic, context reads, activation traffic, and launch costs.
It assumes one read of each selected weight. It is not a complete memory-transaction measurement.

The runner applies this model only to the known 3.05 checkpoint name.
Use checkpoint-specific accounting for 4.05. Do not reuse the 3.05 byte count.

### Speculative decode

Acceptance alone does not determine the ceiling.
The model must also include draft cost, verification width, and the union of selected experts.
The serial ceiling is not a valid speculative denominator.

The historical copy estimate uses an R=8 verification floor of 31 to 34 ms.
At 7.95 emitted IDs per step, that gives about 235 to 260 tok/s.
Other prompts need their own route and draft accounting.
The fixed suite uses a representative route model supplied by the speculative-decoding branch on October 3.

| Verify rows R | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean distinct experts per layer U(R) | 10 | 16 | 22.4 | 26.2 | 32.0 | 37 | 41 | 44.1 |

```text
verify_GB(R) = 3.726 + 0.0894 * U(R)
step_floor_s = (verify_GB(R) + draft_depth * 0.500118692) / 245.5
ceiling_tok_s = delivered_IDs_per_forward / step_floor_s
```

For plain spec2, R=3 gives 5.72856 GB per verification pass.
Two full-head drafts raise the step floor to about 27.41 ms.
The suite uses its measured delivered IDs per forward to account for acceptance and final output truncation.
It applies this model only when every forward has the requested fixed draft depth.

The unions are representative, not measured on these suite prompts.
The copy workload can use more distinct experts; a separate R=8 measurement found 51.3 per layer.
Thus the reported percentage is an estimate against a weight-read model, not an actual bandwidth measurement.
It excludes KV/state reads, activation traffic, and launch gaps.
An explicit operator-supplied speculative ceiling replaces this estimate.

### Prefill

The historical 4K current-dataflow model gives 2,310 tok/s, including EXL3 decode work.
An estimated fused design gives about 3,866 tok/s.
The fused value is not a measured engine result.
Use `--prefill-ceiling 2310` for the documented current-dataflow reference.
The suite also reports a separate ratio against the 3,866 tok/s fused-design estimate.
The prefill branch confirms these per-token references across the tested lengths.
QSA index selection grows with context, so the reference does not model all long-context costs.

A tok/s ratio against these models is not a direct fraction of 49 TFLOPS.
Report WMMA utilization only when the operation count and measured kernel time support that calculation.

## Correctness and reproducibility

The suite checks every output ID between serial and speculative runs.
It rejects failed processes, incomplete records, duplicate records, wrong lengths, and unequal outputs.
It also checks binary and prompt hashes.
Its comparison mode requires matching request settings, checkpoint metadata, prompt IDs, and output IDs.

The suite records compiler details, source identity, source hashes, host memory state, HSA policy, and raw logs.
Memory fragmentation and cache state can move results by several percent.
The runner records `/proc/meminfo` and `/proc/buddyinfo` inside the GPU lock before model load.
It does not change host memory policy or clear caches.

The checkpoint record does not hash every weight shard.
Record the external checkpoint revision when copying a result outside this repository.
A corpus or runner test is not an end-to-end model-quality result.

The full shared gates remain required for engine changes.
The suite's token checks cover selected Gate 3 cases only.
Use the shared gate tool for complete engine qualification.
It requires fresh full-size dumps, byte equality, complete IDs, and all three successful gates.
Its bulk option also checks live decode and speculative continuation after prefill.

## Benchmark freshness policy

Benchmark refreshes do not block releases. A release ships after its build, register-spill, version, and hardware smoke gates pass.

Run `python3 tools/readme/bench_freshness.py` to check [results.json](results.json) for stale families. The tool flags a model family as stale when any condition below holds:

- One or more `perf` commits touched that family's engine files or shared hot paths since its recorded commit.
- `VERSION` is at least `2` minor release trains ahead of the family's recorded release.
- The family's recorded date is older than `14` days and an engine commit touched its paths.

The tool exits `0` by default so CI and releases stay unblocked. Pass `--fail-on-stale` in periodic idle-host checks.

During idle GPU time, refresh only stale families on the released binary with low-priority `tools/gpu-run` leases. Record optional per-family `measured_release`, `measured_commit`, and `measured_date` keys in [results.json](results.json) for `bench_freshness.py`. Update top-level `release` and `date` when all five families finish, then regenerate the SVG charts and [README.md](../README.md).
