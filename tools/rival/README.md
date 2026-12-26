# NemoChonk Nano rival scoreboard

Use Python 3.11 or later. The scoreboard, the benchmark, the KLD tools and direct trace replay use the standard library.
Run the commands from this directory. Use new output directories for each run.

## Grade a candidate

```sh
python3 nemochonk_scoreboard.py run --out report
```

Supply a directory with one speed file and one quality file:

- Use `*_results.json`, `benchmark.json` or `speed.json` at the root or in `crucible/`.
  The speed reader selects default lookup 7, text-only memory, natural-stop C1 and end-to-end C4 and C8.
- Use `post_analysis_summary.json` at the root or next to the speed file.
  Select one Crucible row with `--label` if the summary contains multiple builds.
  Use the full `prefill_kld_1024` and `decode_kld_all_1024` tables.
  The [public fixture](../../tests/rival_v2.json) shows both file bodies under `speed` and `summary`.

Open `scoreboard.md` in the output directory. The report links to `bars.svg`, `radar.svg` and `scoreboard.json`.
The JSON contains each measured rival, the leader, the target, and signed absolute and relative margins.
A positive margin favors the candidate. A zero denominator gives a null percentage.
The radar uses the lowest measured ratio in each cell. It inverts lower-is-better ratios and caps the display at 125%.

- **PASS:** The result matches or exceeds the best measured rival and meets the applicable target.
- **WARN:** The result misses a target but matches or exceeds the rival. C4 identical sampled uses a provisional target of 178 tok/s only.
  This target comes from C4 diverse sampled. The v2 archive omits C4 identical sampled. A missing value for this arm gives WARN.
- **FAIL:** The result trails a rival, or a measurement with a reference is missing.
  The worst metric determines each cell grade. The worst cell determines the run grade.

Exit codes: 0 for PASS or WARN, 1 for FAIL, 2 for an invalid input. Use `--strict` to return 1 for WARN too.
The 4K limits apply to both throughput and TTFT. The 16K to 128K loss must stay below 7%.
A copy hit means that the first source line occurs in the output. It does not certify the entire block.
The no-think arm requires zero reasoning tokens. The KLD mean limits are 0.0030 and 0.0042 nats.
Other quality metrics use the best measured rival as their limit.

## Reference data

[rivals.json](rivals.json) pins the default arms on a Radeon 8060S on 2026-12-25.
The file includes SHA-256 digests of the source receipts. The scoreboard checks the snapshot digest before grading.

| Engine | Configuration | Coverage |
|---|---|---|
| Gufo v0.45.0 | UD-Q4_K_XL, MTP Q8_0 | Speed, no-think addendum, no-BOS quality |
| FAF 3f0a8a1 | speedy_ht4, half-u, suffix on | Speed and no-BOS quality |
| llama.cpp b13710 ROCm | UD-Q4_K_XL, MTP Q8_0 | Speed and BOS quality |
| llama.cpp b13710 Vulkan | Same weights | Measured speed subset |

FAF used the upstream binary for the first speed stage. Subsequent stages and KLD used the four-site `strip_n` guard alignment.
The reference for default copy is FAF at 215.23 tok/s. Gufo leads no-think copy at 224.16 tok/s.
The best default 512 sampled rate is FAF at 84.41 tok/s.
The tests use the public projection of Crucible v0.58.2. Set `RIVAL_V2` to the full archive root to verify the original JSON and JSONL files.

## Run without a GPU

```sh
python3 benchmark.py mock --dry-run
python3 kld.py candidate mock --dry-run
python3 kld.py exact mock --dry-run
python3 kld.py verify mock
python3 agentx.py --trace example_weka.json --dry-run --out mock/replay.json
```

The mock transport uses synthetic timings and distributions. The scoreboard rejects synthetic receipts.
For a portable copy, export the corpus from a full Git clone. Keep the exported `corpus.txt` next to `corpus.py` when you copy the directory to the benchmark machine.

```sh
python3 corpus.py > corpus.txt
```

## Measure speed

Start an isolated server for each stage. Use the same build and model ID for all candidate stages.
Use the performance power profile, the full-k54 trunk, `--no-vision` and `--lookup 7`.
Set `TRUNK_SHA` to the SHA-256 digest of `trunk.safetensors`. Supply it only when the server uses a trunk.
Use the same trunk options for speed and quality. The server reports trunk activation. The operator supplies the digest.
Set `URL` to the server origin without `/v1`. Set `MODEL` to its model ID.
Set `GTT` to the GPU's `mem_info_gtt_used` file. This counter must report bytes.

| Stage | Streams | Context | Conversation cache (MiB) | Additional setting |
|---|---:|---:|---:|---|
| single | 1 | 140000 | 0 | Read idle GTT before the workload |
| copy-off | 1 | 8192 | 0 | `--default-thinking off` |
| c4 | 4 | 40960 | 2048 | Keep the cache for both warm turns |
| c8 | 8 | 8192 | 2048 | Use eight slots |

Run the applicable command after each server start:

```sh
python3 benchmark.py run --stage single --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --gtt "$GTT" --corpus corpus.txt
python3 benchmark.py run --stage copy-off --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
python3 benchmark.py run --stage c4 --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
python3 benchmark.py run --stage c8 --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --corpus corpus.txt
```

Cold throughput divides prompt tokens by time to first content or reasoning. Cold prompts bypass the cache.
C1 divides total decoded tokens after the first token by total decode time across three prompts.
The concurrent tests divide all generated tokens by batch wall time. The benchmark records trial rates and their median.
The warm test primes 32K once and appends each assistant reply before the next turn.
The short tests require all 256 or 512 tokens. The natural-stop test requires at least 3000 of 4096 tokens.
After an interruption, start the same server configuration. Repeat the command to resume at the first incomplete cell or KLD pair.

## Verify quality

Set `TEKKEN` to the model's Tekken v15 JSON file. The collector checks its digest.
Use one stream, a 4096-token context, `--lookup 0 --no-vision --log-prefix-cache` and a fresh 150 MiB conversation cache.
Use the candidate trunk for the first pass. Then start the reference server with `CRUCIBLE_EXACT=1` and the stock weights.
Use the same model family and tokenizer for both passes. The client checks the exact flag through `/v1/identity`.
The v2 exact server allowed cached prefixes with 2048 MiB. This collector requires cold starts and one-token continuations for both passes.

```sh
python3 kld.py candidate run --trunk-sha256 "$TRUNK_SHA" --url "$URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py exact run --url "$EXACT_URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py verify run
python3 nemochonk_scoreboard.py run --out report --strict
```

[kld_ids.json](kld_ids.json) stores four nested token sequences. Each domain has 256 prefixes from 64 to 1084 tokens in steps of four.
The collector adds BOS 1 and alternates prose, code, math and tool prompts. Each pair uses two one-token requests.
Step A requires zero cached tokens. Step B adds the candidate's first token and requires the entire prefix in cache.
The exact pass conditions on that candidate token even when the exact argmax differs.

The verifier uses the v2 top-20 plus tail estimator. It keeps the largest log probability for duplicate token strings.
It uses the lower of the smallest candidate probability and the tail mass for missing tokens, with a floor of 1e-12.
It rounds percentile indices to the nearest position. The bottom 5% means the 51 lowest exact top-1 probabilities.
For existing v2 files, use `verify` on a new directory with the candidate JSONL. Pass `--reference` to select the exact files.

## Compare v3 runs

Use a new directory for each candidate and width. Select `--corpus v3` on both passes.
The verifier reads the settings from the receipts. The v2 scoreboard rejects the v3 dataset.

```sh
python3 kld.py candidate run3 --corpus v3 --bos force --top-logprobs 20 --url "$URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py exact run3 --corpus v3 --top-logprobs 20 --url "$EXACT_URL" --model "$MODEL" --tekken "$TEKKEN"
python3 kld.py verify run3
```

The v3 default, `--bos force`, sends one probe with three ordinary IDs. A count of four indicates an automatic BOS.
For a count of three, the collector inserts ID 1. Other counts stop collection.
Every measured prefix must have one extra token. Counts alone cannot prove the identity of a hidden token.
Confirm the tokenizer and BOS ID independently. The v2 default sends ID 1 without a probe.

For an OpenAI completion server, add `--rival-build BUILD_ID` to the v3 candidate command.
This label comes from the operator instead of the Crucible identity endpoint.
The server must accept ID arrays and integer `logprobs`. It must report zero cached tokens and return two steps.
The collector accepts IDs or unambiguous Tekken strings. It rejects shortened tables and ambiguous byte fragments.
Use a separate Crucible exact pass for each candidate. It replays the actual first token.

V3 uses numeric token IDs for the top-K plus tail estimate. Both passes must return exactly K distinct IDs per step.
The range is 1 to 200. The Crucible server validator accepts 1 to 20. Test K=200 offline with `--dry-run` on both passes.
The summary and each row record `top_logprobs`. Compare only runs with the same dataset, width and reference.

[kld_v3_ids.json](kld_v3_ids.json) contains four documents per domain.
Each domain rotates through four documents at lengths 64, 68, …, 1084. Each document contributes 64 nested prefixes.
Treat documents as clusters, not 1,024 independent observations. The sources include technical prose, code, worked arithmetic and simulated tool exchanges.
To regenerate the vectors, use a full clone and the pinned tokenizer:

```sh
uv run --no-project --with tiktoken==0.14.0 python kld_v3.py "$TEKKEN" | cmp - kld_v3_ids.json
```

## Replay Weka traces

Direct replay sends ordered, flat Weka requests to `/v1/completions`. It preserves block prefixes, timestamp floors and token counts.
It uses synthetic token IDs and nonstreaming replies for both request types. It checks the output length with `ignore_eos: true`.
Use [AgentX](https://github.com/SemiAnalysisAI/agentx-harness) for the full scheduler, nested agents and official scenarios.
Install its `aiperf` command with Python 3.11 to 3.13 for the two external modes. The verified CLI reference is commit `f37d4aea`.

```sh
python3 agentx.py --url "$URL" --model "$MODEL" --trace example_weka.json --out replay.json
python3 agentx.py --runner finite --url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER" --trace traces --concurrency 2
python3 agentx.py --runner agentx --url "$URL" --model "$MODEL" --tokenizer "$TOKENIZER" --concurrency 4
```

Both external modes pass `--extra-inputs ignore_eos:true`. The default public dataset is `semianalysis_cc_traces_weka_062126`.
Use `--dry-run` instead of `--url` to inspect an external command. The installed harness controls dataset access and submission checks.
