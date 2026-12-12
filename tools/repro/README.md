# Reproduce the README tables from this tree

Every command here uses only this tree and files that anyone can download. None uses a private sidecar, a tuned draft head file
or a private measurement tool.

## Downloads

| What | Where |
|---|---|
| Crucible 4.05 pack | Hugging Face `turboderp/Qwen3.8-Flash-Next-exl3`, revision `4.05bpw_h6_ng6` |
| Crucible 3.05 pack | same repository, revision `3.05bpw_h5_ng5` |
| Halogen pack | Hugging Face `peonist-ai/halogen-qwen3.8-flash-next`, file `qwen38-flash-next-v2.hgn` and the `mtp`, `ngram` and `vision` files; image `ghcr.io/peonist-ai/halogen-flash-server:0.18.22` |
| Gufo model | Hugging Face `unsloth/Qwen3.8-Flash-Next-GGUF`, folder `UD-Q4_K_XL` (4 files) and `MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`; Gufo v0.27.0 |
| BF16 reference | the folder with `logprobs.f32.npy`, `reference.npz` and `meta.json` that was built from `kl/texts.json` |

## Compare greedy and sampled decoding

Use Python 3.12 or later on the same machine as the server. These commands print the plans without inference:

    python3 tools/repro/readme_rows.py matrix --family qwen4
    python3 tools/repro/bench_parity.py --family glm5
    python3 tools/repro/bench_parity.py --family flash-next
    python3 tools/repro/coding_task_eval.py --family qwen4

For a live test, start one local Crucible server with the selected pack. Use a separate port.
Record the launch command, hardware, runtime, release, checkpoint, draft and tokenizer revisions with the results.
Use identical settings for both arms. Select client counts that fit the live layout.
The commands below use a model ID of `bench`. Set `PORT`, `BUILD` and `PACK` to the actual values.
Use a new output directory for each run.

    python3 tools/repro/bench_parity.py --family qwen4 --clients 1 4 8 12 16 --reps 6 \
      --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/sustained
    python3 tools/repro/bench_parity.py --family qwen4 --clients 1 12 --reps 6 --power-regime burst \
      --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/burst

### Power qualification

All three clients require the `performance` platform profile by default. They never change power settings.
Select an AMD GPU with `--card card1` if the system has more than one.
The client reads `power1_average` in microwatts and the active `pp_dpm_sclk` on the same DRM device.
These are sampled readings, not energy at the wall or a firmware limit.

- `--power-regime sustained` requires 115 to 125 W throughout the arm (`120w_sustained`).
- `--power-regime burst` requires 135 to 145 W throughout the arm (`140w_burst`).
- `--allow-balanced` permits a separate historical series at 95 to 105 W (`100w_balanced`). Use the sustained option.

These disjoint bands are acceptance criteria. A warm-up loop applies load until at least three consecutive readings span one second in the target band.
The client samples at both ends and every 100 ms during each arm. A gap above 500 ms, a profile change or a missing sensor stops the run.
One reading outside the band rejects the arm, even if the average is 120 W. A transition gives `mixed_power_invalid`.
The client accepts a burst only if the entire arm fits. It never extracts a short interval from a failed run.
For fixture tests only, `CRUCIBLE_BENCH_SYSFS` replaces `/sys`. The output identifies test sensors.

### Speed rows

| Family and mode | Vendor temperature | Top-p | Top-k | Presence penalty | Draft depth |
|---|---:|---:|---:|---:|---:|
| Qwen4, thinking | 1.0 | 0.95 | 20 | 0 | 7 |
| Qwen4, thinking off | 0.7 | 0.80 | 20 | 1.5 | 7 |
| GLM-5.3-Flash | 1.0 | 0.95 | 0 | 0 | 3 |
| Qwen3.8-Flash-Next, thinking off | 0.7 | 0.80 | 20 | 1.5 | 7 |

Greedy uses temperature 0, top-p 1, top-k 0 and presence penalty 0. Both policies use min-p 0, frequency penalty 0 and repetition penalty 1.
The Qwen4 matrix includes both thinking settings. Select one with `--thinking on` or `--thinking off`.
A thinking row needs at least 1,280 output tokens of room and evidence of reasoning in the usage record.

Each pair uses one serial wave and one speculative wave. The client reverses the order on alternate repetitions (ABBA).
Each lane receives the same synthetic code prompt and seed across policies. The target input length defaults to about 512 tokens.
The server renders the prompt with its own tokenizer. The client saves the actual input length and a digest of the rendered IDs.
Each request bypasses the cache. Each wave starts all clients together.

The default output length is 384 tokens, or 2,048 with thinking. An early stop invalidates a fixed-length test.
Use `--natural-stop` for a separate series with output caps. The serial and speculative requests must match by prompt, seed, finish reason and SHA-256 of all output IDs.
This is a token check within one policy, not a comparison of greedy output with sampled output or a test of logit equality.

- TTFT measures the time from send to the first streamed token ID, including the wait in the queue.
- Steady speed counts IDs after the latest first ID through the earliest last ID. The common interval must span at least two seconds.
- Aggregate decode uses all IDs except the first per request, from the earliest first ID to the latest last ID.
- Wall speed uses all IDs, from the first send to the last stream terminator.

`manifest.json` records the plan and server layout. `rows.jsonl` records each arm, its power trace and the client clocks.
`tables.md` gives median wave rates and the median and nearest-rank p95 TTFT across requests. Compare public results only with matching prompts, settings and clocks.

### Coding tasks

    python3 tools/repro/coding_task_eval.py --family qwen4 --seeds 42 43 44 \
      --live --port "$PORT" --model bench --build "$BUILD" --pack "$PACK" --out out/tasks

The default set has 40 SQLite tickets. Create a report, fix an existing query, diagnose a failure from a long log or correct two related files.
The client offers read, write and test tools. It uses a fresh workspace for each attempt. The first turn refreshes the cache. Later turns permit reuse.
The default limit is eight turns. Use `--thinking` for a separate Qwen4 thinking run.

The test tool checks only the public example. At the end, the verifier reads the actual files, even when the last edit uses the final turn.
It compares query results with independent Python calculations on the public example and five hidden datasets.
SQLite runs a restricted read-only query on an in-memory database with an instruction limit. The client never runs shell commands from the model.
The hidden cases stay out of the conversation. This synthetic suite measures SQL work, not general coding ability.

`summary.json` gives passes per elapsed hour: 3,600 times the total passes divided by the sum of all task seconds.
Each task includes setup, request time, tools, retries, failures and grading. Server startup and power conditioning are separate.
A retry is a further turn after an invalid call or failed public check. First valid call time ends at the last fragment of the first valid call.
The longest token gap uses adjacent IDs within a turn. Prompt reuse divides total cached tokens by total input tokens.

The paired bootstrap draws whole tickets with replacement 5,000 times. Each draw keeps both policies and all seeds of each ticket together.
The 95% intervals use the 2.5th and 97.5th percentiles. The difference is sampled minus greedy. The ratio is sampled divided by greedy.
A zero baseline in a draw makes the ratio interval undefined. Use the difference and the counts that passed under only one policy.

## Historical Flash-Next rows

`readme_rows.py` starts `build/crucible serve` with the settings of the README (4 sessions of 262,144 tokens, image input and MTP on,
`CRUCIBLE_PF_LAUNCH_ROWS=8192+128` on the 4.05 pack), runs the rows, stops the server, and prints the median of the runs.

    python3 tools/repro/readme_rows.py serve-cmd --ckpt PACK_DIR --pack 4.05        # print the server command only
    python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 4.05 --out out/405 --runs 2 --profile balanced --allow-balanced
    python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 3.05 --out out/305 --runs 2 --profile balanced --allow-balanced
    python3 tools/repro/readme_rows.py rows --url http://127.0.0.1:PORT/v1 --kind halogen --out out/halo   # a running rival server
    python3 tools/repro/readme_rows.py rows --ckpt PACK_DIR --pack 4.05 --out out/d3 --row d3             # one row

One `--row` name per README row: `cold32_ttft`, `cold32_prefill`, `cold130_ttft`, `cold130_prefill`, `resend32`, `dec32_code`,
`dec32_prose`, `dec4`, `d3`, `d1_mixed`. Stop other GPU work first. Use `--profile` for an extra profile check. Each run is one power arm. For separate readings, request one row per run.
Use the same power options when you run `readme_rows.py table` on saved files.

`resend32` sends the cold 32K prompt of the run again. The first re-send starts 0.25 s after the end of the cold prompt,
and each next re-send starts 1 s after the end of the previous one. The row value is the median of the first-token
times of 6 re-sends. When a re-send fails or does not hit the cache, the run has no value for the row. A re-send right after a long cold reply is slower for about 40 ms. The wait keeps that delay out
of the row.

## Quality table

Capture the top-20 log-probabilities of each engine on the reference texts, then score them against the BF16 reference.

    python3 tools/repro/kl_capture.py --engine crucible --url http://127.0.0.1:PORT --texts tools/repro/kl/texts.json \
        --tokenizer PACK_DIR/tokenizer.json --stride 8 --passes 4 --out rows-c405.jsonl
    python3 tools/repro/kl_capture.py --engine gufo --gufo-logprobs ...      # Gufo v0.27.0 and later
    python3 tools/repro/kl_score.py --ref REF_DIR --tokenizer PACK_DIR/tokenizer.json --ci 2000 \
        --engine c405=rows-c405.jsonl --engine halogen=rows-halogen.jsonl --out-md quality.md

Start the Crucible server with `--streams 2 --ctx 8192 --prefill 4096` on a pack, and send `spec` 0. The score uses the positions
that every engine file has. The KL is a lower bound of the full-vocabulary KL (21 buckets: the top 20 and a rest bucket).
