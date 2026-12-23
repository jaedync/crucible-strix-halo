# Prime evaluation

Use `tools/prime_eval.py` to compare expert counts during reasoning.
For what `<model>-prime` enables on each supported family, see [PRIME.md](PRIME.md).
The primary measures are pass rate and solves per million generated tokens.
Run the screen first. Confirm only the selected candidate against stock.
Report confirmation results even when stock wins.

## Set up

Use Python 3.14 on Linux. Preparation needs PyArrow and Hugging Face Hub.
Scoring needs bubblewrap with user namespaces, the system Python runtime and libseccomp 2.
Use an isolated machine for untrusted programs. Run the harness as an unprivileged user.

1. Review the dataset terms below. Accept the [GPQA terms](https://huggingface.co/datasets/Idavidrein/gpqa) and sign in with `hf auth login`.
2. Install the preparation dependencies in a virtual environment. The verified versions are `pyarrow==26.0.1` and `huggingface_hub==2.4.0`.
3. Run `python3 tools/prime_eval.py prepare`. The default cache is `~/.cache/crucible-prime-eval`. Each command accepts `--cache DIR`.

Preparation checks the revision and SHA-256 pins in [prime_data.py](../tools/prime_data.py).
Downloads run in series at up to 60 MB/s. The public files come first.
Keep the cache and raw receipts private. Use only a trusted endpoint that permits private evaluation.
GPQA prohibits public disclosure of examples. Receipts can contain questions, reasoning and generated code.

## Run the two stages

Set `ENDPOINT` to the full chat completions URL. Set `MODEL` to the base ID from `/v1/models`.
Use `PRIME_API_KEY` if the endpoint requires authentication.
Keep the weights, build, server settings and hardware fixed. Record them with the results.
This example uses Mistral 5 Nano with MTP-3 and eight concurrent requests.

```bash
work="$HOME/.cache/crucible-prime-eval/runs/nano"
common=(--endpoint "$ENDPOINT" --model "$MODEL" --native-k 10 --spec 3
        --concurrency 8 --temperature 1 --top-p 1 --top-k 0 --seed 1729
        --reasoning-effort high --return-token-ids --max-tokens 16384)
python3 tools/prime_eval.py run "${common[@]}" --split dev --no-alpha-norm \
  --k 10 12 14 16 20 24 --receipts "$work/dev.jsonl"
python3 tools/prime_eval.py score --receipts "$work/dev.jsonl" --out "$work/screen"
```

Stock uses the server's native routing. The harness rotates the arm order for each task.
The explicit native width is a control. For Nano, this is [10](../engine/model/nemochonk/README.md).
For another family, set `--native-k` to its own width. Check its supported range and MTP settings.
Use `--output-sampling` and `--tool-sampling` with JSON objects to set phase controls for all arms.
The harness enables thinking. Use `--alpha-norm` to change normalization for the explicit widths.

A candidate must match or exceed stock accuracy and improve solves/Mtok.
The harness selects the highest solves/Mtok, then the highest pass rate, then the smaller width.
If no candidate qualifies, stop. Otherwise run:

```bash
python3 tools/prime_eval.py run "${common[@]}" --split heldout \
  --confirm "$work/screen.json" --receipts "$work/heldout.jsonl"
python3 tools/prime_eval.py score --receipts "$work/heldout.jsonl" --out "$work/confirmation"
```

The confirmation uses the same settings and the selected routing values from the original dev report.
A local lock binds the model ID to that report and receipt path. This guards against accidental reuse, not deliberate changes.
Use a fresh panel for further tuning after confirmation.

Repeat an interrupted command with the same arguments. The harness preserves a torn final line separately and retries the incomplete request.
It rejects duplicate records, incompatible configurations and incomplete panels at scoring.
The timer starts before the HTTP request. TTFT uses the first token ID or visible content, reasoning or tool delta.
A non-streaming reply has no measured TTFT. Missing reasoning counts remain null.
A malformed native call counts as a failure. Without usage, the affected rate and paired token comparisons remain unavailable.
Transport errors stop the run. Resume after you correct the cause.

## What the numbers mean

Each panel has 100 tasks. SHA-256 ordering within fixed groups assigns alternate tasks to each panel.
The checks reject duplicate IDs and repeated normalized prompts. The splits isolate tuning, not pretraining.
These public sources can occur in training data. The results describe this panel, not official leaderboard scores.

| Source | Tasks per panel | Selection and terms |
|---|---:|---|
| MathArena [2025](https://huggingface.co/datasets/MathArena/aime_2025) and [2026](https://huggingface.co/datasets/MathArena/aime_2026) | 30 | All 60 AIME prompts, grouped by year and problem position. CC BY-NC-SA 4.0. |
| [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) | 29 | Physics only. Both validators correct, no extra revision, four distinct options. CC BY 4.0 and access terms. |
| [LiveCodeBench Lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | 20 | V6 additions, January through April 2025. Seven medium and 13 hard AtCoder tasks. The card specifies only `cc`. Check original contest terms. |
| [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | 21 | Nine parallel, nine parallel multiple and three live parallel multiple. Apache 2.0. |

AIME grading normalizes one final integer to three digits. MCQ grading checks one final letter after a fixed permutation.
Tool grading compares native JSON calls against the accepted argument sets. Each call must match exactly once, in any order.
Function names use underscores instead of dots. The harness never invokes the tools. It measures one-turn calls, not stateful execution.

For each coding task, all public and private cases must pass. The grader checks one fenced program against exact output after trimming outer whitespace.
It reads the test container as data without executing pickle instructions.
Each case has a new namespace, a read-only runtime, a syscall filter and no network.
Limits are 2 CPU seconds, 4 wall seconds, 512 MiB of address space and 64 KiB of output.
Machine load can affect results near those limits.

- Solves/Mtok divides one million times the number of passes by all completion tokens, including reasoning and failed attempts.
- The JSON also reports solves per million total tokens, including prompts.
- Savings equal one minus the ratio of candidate tokens to stock tokens.
- Rescues count passes on stock failures. Losses count failures on stock passes.
- Intervals use 10,000 paired task resamples and the 2.5th and 97.5th percentiles. McNemar uses the exact two-sided binomial test.
- Dev comparisons are exploratory. A single seed measures variation across tasks, not repeated sampling within a task.
- Solves/hour uses summed request durations. It measures latency cost, not concurrent server throughput.
