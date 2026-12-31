# Benchmarks

## Status and hardware

These results come from one test machine, a Framework Desktop with a Ryzen AI Max+ 395 and 128 GB of shared LPDDR5X memory.
The GPU is a Radeon 8060S, gfx1151, with 40 compute units.
[Calibration](CALIBRATION.md) records the measured limits and host setup.

The [README](../README.md) shows the `v0.58.2` five-family sweep and the `v0.58.2` verbatim copy sweep.
The five families are `NemoChonk Nano`, `Qwen 4 35B`, `Qwen 3.8 Flash Next`, `GLM 5.3 Flash`, and `DeepSeek V4.1 Flash`.
Compare rates only for the same prompts, pack, settings, and stream count. Earlier per-release sweeps and October 2026 baselines live in [Results](RESULTS.md#archived-release-sweeps).

**LM-head screening note.**
Default decode requests without `logprobs` use `CRUCIBLE_HEAD_SCREEN=auto` where supported ([`engine/exl3/head_screen.h`](../engine/exl3/head_screen.h), [`engine/switches.h`](../engine/switches.h)).
Requests with `logprobs` bypass `CRUCIBLE_HEAD_SCREEN=auto` and evaluate the full unscreened LM head.
KLD tables captured via OpenAI `logprobs` therefore measure the full unscreened LM head rather than the screened default path.

## Unified v0.58.2 sweep (five families)

As of `v0.58.2` (Dec 25, 2026, commit `4450205`), we ran a unified five-family sweep on Radeon 8060S (`gfx1151`, 128 GB LPDDR5X UMA, ROCm 10.2).
The host ran Linux `7.2.11-arch1-1` in the `performance` profile (`120 W` sustained, `140 W` boost).
The six sweep binaries (`crucible` and the five swept model plugins, from the eight-binary `v0.58.2` release) matched their `v0.58.2` `manifest.json` SHA-256 hashes.
Every decode, source-code prefill, and verbatim copy rate is the median of 3 runs (`--conversation-cache-mib 0` unless stated otherwise).
Greedy decoding (`T=0`) selects the highest-probability token at each step.
Sampled decoding uses each family's vendor sampling preset.
Multi-stream rates report aggregate decode throughput across active streams.
Cold `16K` and `32K` prefill prompts use real non-repeating Crucible source code from commit `4450205` with unique nonces and `cache_control: "bypass"` (`cached=0`).
All five families ran with `--lookup 0` and `--conversation-cache-mib 0`. In `v0.58.2`, `--lookup 0` is the shipped default for NemoChonk, while the other four swept families default to `--lookup 7`.
NemoChonk Nano used the default `full-k54` EXL3 trunk with the `v0.58.2` lossless `native_prefill` overlay (native MXFP8 and bit-exact BF16 Huffman) and `16,384`-row passes.
Starting in `v0.59.0`, the default `native_prefill` overlay packs GDP projections at 4 to 6 bits to save memory.
See [results.json](results.json) for full artifact hashes, corpus hashes, sampling presets, and telemetry.

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-decode-c1-dark.svg"><img src="img/sweep-decode-c1-light.svg" width="412" alt="Grouped bar chart: Single-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=1) 91.6 greedy / 84.9 sampled; Qwen4-35B (C=1) 126.2 greedy / 117.9 sampled; Flash-Next (C=1) 81.2 greedy / 77.7 sampled; GLM-5.3 (C=1) 30.7 greedy / 29.9 sampled; DeepSeek-V4.1 (C=1) 36.3 greedy / 27.7 sampled. v0.58.2, Dec 25, 2026."></picture>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-decode-batch-dark.svg"><img src="img/sweep-decode-batch-light.svg" width="412" alt="Grouped bar chart: Multi-stream decode throughput (greedy vs vendor-sampled), in tokens per second: NemoChonk (C=8) 205.9 greedy / 191.1 sampled; Qwen4-35B (C=16) 513.4 greedy / 467.7 sampled; Flash-Next (C=8) 177.3 greedy / 170.7 sampled; GLM-5.3 (C=4) 48.7 greedy / 47.4 sampled; DeepSeek-V4.1 (C=8) 84.0 greedy / 72.7 sampled. v0.58.2, Dec 25, 2026."></picture>
</p>

<p>
<picture><source media="(prefers-color-scheme: dark)" srcset="img/sweep-prefill-16k-dark.svg"><img src="img/sweep-prefill-16k-light.svg" width="412" alt="Bar chart: Cold 16K prefill throughput across five model families, in tokens per second: NemoChonk full-k54 3,472; Qwen4-35B 4.08 4,673; Flash-Next 4.05 2,367; GLM-5.3 91 GB 762; DeepSeek-V4.1 1.60 1,136. v0.58.2, Dec 25, 2026."></picture>
</p>

### Five-family decode rates (`v0.58.2`, 3-run medians, `--lookup 0`)

| Model | Pack | Streams | Mode | Greedy (tok/s) | Sampled (tok/s) | Mean power (W) | Median clock (MHz) |
|---|---|---:|---|---:|---:|---:|---:|
| NemoChonk Nano (Mistral 5 Nano) | `full-k54` + native prefill | 1 | MTP-5/3 | 91.58 | 84.91 | 113.5 / 111.6 | 2,897 / 2,890 |
| NemoChonk Nano (Mistral 5 Nano) | `full-k54` + native prefill | 8 | MTP-5/3 | 205.89 | 191.14 | 119.5 / 119.9 | 2,830 / 2,765 |
| Qwen 4 35B | `4.08 HQ` | 1 | MTP-7 | 126.22 | 117.88 | 115.7 / 112.4 | 2,900 / 2,899 |
| Qwen 4 35B | `4.08 HQ` | 16 | MTP-7 | 513.42 | 467.67 | 122.4 / 125.6 | 2,898 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 1 | MTP-7 | 81.15 | 77.74 | 123.2 / 121.9 | 2,899 / 2,899 |
| Qwen 3.8 Flash Next | `4.05bpw_h6_ng6` | 8 | MTP-7 | 177.30 | 170.71 | 124.4 / 127.1 | 2,899 / 2,899 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 1 | MTP-3 | 30.65 | 29.91 | 113.1 / 113.3 | 2,898 / 2,867 |
| GLM 5.3 Flash | `91 GB` (`2.32 bpw`) | 4 | MTP-3 | 48.74 | 47.35 | 133.4 / 129.8 | 2,891 / 2,809 |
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

## Earlier release sweeps

<a id="deepseek-v41-flash-v04431"></a>
<a id="deepseek-v41-flash-v04430"></a>
<a id="deepseek-v41-flash-v04428"></a>

Earlier multi-family sweeps, single-family release checks, and dated October 2026 fixed-suite runs live in
[Results](RESULTS.md#archived-release-sweeps):

- Five-family unified sweeps: [v0.53.0](RESULTS.md#unified-v0530-sweep-five-families-historical) and
  [v0.50.0](RESULTS.md#unified-v0500-sweep-five-families).
- DeepSeek-V4.1-Flash release checks: [v0.44.31](RESULTS.md#deepseek-v41-flash-v04431),
  [v0.44.30](RESULTS.md#deepseek-v41-flash-v04430), and
  [v0.44.28](RESULTS.md#deepseek-v41-flash-v04428).
- Earlier multi-family and per-release runs (`v0.44.8` through `v0.49.0`):
  [Unified v0.44.28 sweep](RESULTS.md#unified-v04428-sweep) and adjacent sections in
  [Results](RESULTS.md#archived-release-sweeps).
- Reproducible 4K to 1M long-context suite (`v0.42.6`):
  [Reproducible long-context suite (4K to 1M)](RESULTS.md#reproducible-long-context-suite-4k-to-1m).
- October 2026 fixed-suite baselines:
  [Published main results: October 3, 2026](RESULTS.md#published-main-results-october-3-2026).
- Historical Flash-Next release ladder and charts: [Results history](HISTORY.md).

## Measured hardware ceilings

| Resource | Measured ceiling | Evidence |
|---|---:|---|
| Cold DRAM reads | 245.5 GB/s | 2 GiB stream, best measured shape |
| MALL rereads | 719 GB/s | 32 MiB working set |
| f16 to f32 WMMA | 48.2 TFLOPS | Sustained balanced-profile probe |
| Working f16 WMMA reference | about 49 TFLOPS | Rounded working value |

GB uses decimal bytes. TFLOPS uses decimal floating-point operations per second.
These are measured chip limits, not the theoretical rates on a product page.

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
