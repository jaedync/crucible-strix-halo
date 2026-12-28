# Reproduce paired parity, coding tasks, and historical Flash-Next rows

Parent: [tools/README.md](../README.md). Top-level results: [README.md](../../README.md).

This directory runs paired greedy-versus-sampled decode and coding-task suites for `qwen4`, `glm5`, and `flash-next`.
It also covers archived Flash-Next rows in [docs/HISTORY.md](../../docs/HISTORY.md) ([docs/results.tsv](../../docs/results.tsv)) and Flash-Next BF16 KL scoring.
It does not reproduce the current five-family `16K`/`32K` source-prefill or verbatim-copy sweep in [README.md](../../README.md) ([docs/BENCHMARKS.md](../../docs/BENCHMARKS.md)).
Every command below uses only this repository and public downloads.
None requires a private sidecar, tuned draft head, or private measurement tool.

## Downloads

| What | Where |
| --- | --- |
| Crucible 4.05 pack | Hugging Face `turboderp/Qwen3.8-Flash-Next-exl3`, revision `4.05bpw_h6_ng6` |
| Crucible 3.05 pack | Same repository, revision `3.05bpw_h5_ng5` |
| Halogen pack | Hugging Face `peonist-ai/halogen-qwen3.8-flash-next`, file `qwen38-flash-next-v2.hgn` with `mtp`, `ngram`, and `vision` files; image `ghcr.io/peonist-ai/halogen-flash-server:0.18.22` |
| Gufo model | Hugging Face `unsloth/Qwen3.8-Flash-Next-GGUF`, folder `UD-Q4_K_XL` (4 files) and `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`; Gufo v0.27.0 |
| BF16 reference | Build `logprobs.f32.npy`, `reference.npz`, and `meta.json` from Hugging Face `Qwen/Qwen3.8-Flash-Next` (revision `de4b8e4d43b917e7706784d8bb445c9af86a3540`) and `tools/repro/kl/texts.json` via `ref/bf16/run.py` |

## Compare greedy and sampled decoding

Use Python 3.12 or later on the server host. These commands print plans without inference:

```sh
python3 tools/repro/readme_rows.py matrix --family qwen4
python3 tools/repro/bench_parity.py --family glm5
python3 tools/repro/bench_parity.py --family flash-next
python3 tools/repro/coding_task_eval.py --family qwen4
```

For a live run, start one local Crucible server on a dedicated port with model ID `bench`.
Record the launch command, hardware, runtime, release, checkpoint, draft, and tokenizer revisions.
Set `PORT`, `BUILD`, and `PACK`, and use a fresh output directory per run:

```sh
python3 tools/repro/bench_parity.py --family qwen4 --clients 1 4 8 12 16 --reps 6 \
  --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/sustained
python3 tools/repro/bench_parity.py --family qwen4 --clients 1 12 --reps 6 --power-regime burst \
  --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/burst
```

### Power qualification

All three clients require the `performance` platform profile by default and never change power settings.
Select an AMD GPU with `--card card1` on multi-GPU hosts.
Clients sample `power1_average` (microwatts) and active `pp_dpm_sclk` on the same DRM device at both ends and every 100 ms.
A warm-up loop loads the GPU until three consecutive readings span one second in the target band.

| Option | Target band | Label |
| --- | --- | --- |
| `--power-regime sustained` | 115 to 125 W throughout the arm | `120w_sustained` |
| `--power-regime burst` | 135 to 145 W throughout the arm | `140w_burst` |
| `--allow-balanced` | 95 to 105 W (separate historical series) | `100w_balanced` |

Any reading outside the band, gap above 500 ms, profile change, or missing sensor rejects the arm (`mixed_power_invalid`).
For fixture tests only, `CRUCIBLE_BENCH_SYSFS` replaces `/sys` and marks test sensors in output.

### Speed rows

| Family and mode | Vendor temperature | Top-p | Top-k | Presence penalty | Draft depth |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4, thinking | 1.0 | 0.95 | 20 | 0 | 7 |
| Qwen4, thinking off | 0.7 | 0.80 | 20 | 1.5 | 7 |
| GLM-5.3-Flash | 1.0 | 0.95 | 0 | 0 | 3 |
| Qwen3.8-Flash-Next, thinking off | 0.7 | 0.80 | 20 | 1.5 | 7 |

Greedy sets temperature 0, top-p 1, top-k 0, and presence penalty 0. Both policies set min-p 0, frequency penalty 0, and repetition penalty 1.
For Qwen4, pass `--thinking on` or `--thinking off`; thinking rows require at least 1,280 output tokens and reasoning usage evidence.
Pairs alternate serial and speculative waves (ABBA) across identical synthetic code prompts (~512 target input tokens) and seeds, bypassing cache.
Default output length is 384 tokens (2,048 with thinking). Early stops invalidate fixed-length runs; pass `--natural-stop` for a separate capped series.
Serial and speculative waves must match in prompt, seed, finish reason, and SHA-256 of output IDs.

| Output or clock | Definition |
| --- | --- |
| TTFT | Time from send to first streamed token ID, including queue wait. |
| Steady speed | Token IDs after the latest first ID through the earliest last ID (common window >= 2 s). |
| Aggregate decode | All IDs except the first per request, from earliest first ID to latest last ID. |
| Wall speed | All IDs, from first send to last stream terminator. |
| Files | `manifest.json` (plan and layout), `rows.jsonl` (arms, power, clocks), `tables.md` (medians and nearest-rank p95 TTFT). |

### Coding tasks

```sh
python3 tools/repro/coding_task_eval.py --family qwen4 --seeds 42 43 44 \
  --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/tasks
```

The suite has 40 synthetic SQLite tickets covering report creation, query fixes, log debugging, and two-file edits.
Each attempt runs in a fresh workspace with read, write, and test tools.
Turn 0 refreshes cache; later turns allow reuse, up to eight turns (`--thinking` runs a separate Qwen4 thinking pass).
The test tool checks the public example only.
Grading checks saved files on the public example and five hidden datasets.
Queries execute in a read-only in-memory SQLite sandbox with an instruction limit and no shell access.

`rows.jsonl` records per-attempt `retries`, `first_valid_tool_call_s`, `longest_inter_token_gap_s`, and `prompt_reuse_rate` (`cached_tokens / prompt_tokens`).
`summary.json` reports passes per elapsed hour (`3,600 * total_passes / sum(task_seconds)`).
It adds 5,000-draw paired ticket bootstrap 95% intervals (2.5th to 97.5th percentiles) for sampled minus greedy and sampled divided by greedy.

## Historical Flash-Next rows

`readme_rows.py` starts `build/crucible serve`, runs the rows, stops the server, and reports medians.
It configures 4 sessions of 262,144 tokens, vision, MTP, `CRUCIBLE_PLE_HOST=1`, `CRUCIBLE_COMPACT_STATE=1`, and `CRUCIBLE_PF_LAUNCH_ROWS=8192+128` (4.05 pack only):

```sh
python3 tools/repro/readme_rows.py serve-cmd --ckpt PACK_DIR --pack 4.05
python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 4.05 --out out/405 --runs 2 --profile balanced --allow-balanced
python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 3.05 --out out/305 --runs 2 --profile balanced --allow-balanced
python3 tools/repro/readme_rows.py rows --url http://127.0.0.1:PORT/v1 --kind halogen --out out/halo
python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 4.05 --out out/d3 --row d3
```

Valid `--row` names: `cold32_ttft`, `cold32_prefill`, `cold130_ttft`, `cold130_prefill`, `resend32`, `dec32_code`, `dec32_prose`, `dec4`, `d3`, `d1_mixed`.
Stop other GPU work first. Each run is one power arm; request one row per run for isolated readings, and pass matching power flags to `readme_rows.py table`.
`resend32` resends the 32K prompt six times (0.25 s after the cold prompt, then 1 s apart).
It reports the median first-token time; cache misses or errors void the row.

## Quality table

Build the CPU BF16 reference once (install `ref/bf16/requirements.txt`), capture top-20 log-probabilities per engine, and score common positions:

```sh
PYTHONPATH=ref python3 -m bf16.run --ckpt BF16_DIR --texts tools/repro/kl/texts.json --work work/bf16 --out REF_DIR
python3 tools/repro/kl_capture.py --engine crucible --url http://127.0.0.1:PORT --texts tools/repro/kl/texts.json \
  --tokenizer PACK_DIR/tokenizer.json --stride 8 --passes 4 --out rows-c405.jsonl
python3 tools/repro/kl_capture.py --engine gufo --gufo-logprobs --url http://127.0.0.1:PORT \
  --texts tools/repro/kl/texts.json --tokenizer PACK_DIR/tokenizer.json --stride 8 --passes 4 --out rows-gufo.jsonl
python3 tools/repro/kl_score.py --ref REF_DIR --tokenizer PACK_DIR/tokenizer.json --ci 2000 \
  --engine c405=rows-c405.jsonl --engine halogen=rows-halogen.jsonl --out-md quality.md
```

Start Crucible with `--streams 2 --ctx 8192 --prefill 4096` and send `spec` 0.
`--gufo-logprobs` requires Gufo v0.27.0 or later.
The score is a 21-bucket lower bound of full-vocabulary KL (top 20 tokens plus a rest bucket).
