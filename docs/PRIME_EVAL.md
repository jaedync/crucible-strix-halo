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
4. For the hard panel, also run `python3 tools/prime_eval.py prepare --panel v2`. It downloads about 690 MB.

Preparation checks the revision and SHA-256 pins in [prime_data.py](../tools/prime_data.py) and [prime_data_v2.py](../tools/prime_data_v2.py).
Downloads run in series at up to 60 MB/s. The public files come first.
Keep the cache and raw receipts private. Use only a trusted endpoint that permits private evaluation.
GPQA prohibits public disclosure of examples. Receipts can contain questions, reasoning and generated code.

## Select a panel

| Panel | Dev | Held-out | Use |
|---|---:|---:|---|
| `v1` (default) | 100 | 100 | A quick screen. Strong models solve most of its tasks. |
| `v2` | 353 | 347 | Harder math, code, science, instructions and tool episodes. Use it with several seeds. |

The two panels share GPQA physics and hard code tasks. A shared task stays on the same side in both panels.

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
A local lock binds the model ID to that report and receipt path. Each panel has its own lock. This guards against accidental reuse, not deliberate changes.
Use a fresh panel for further tuning after confirmation.

Repeat an interrupted command with the same arguments. The harness preserves a torn final line separately and retries the incomplete request.
It rejects duplicate records, incompatible configurations and incomplete panels at scoring.
The timer starts before the HTTP request. TTFT uses the first token ID or visible content, reasoning or tool delta.
A non-streaming reply has no measured TTFT. Missing reasoning counts remain null.
A malformed native call counts as a failure. Without usage, the affected rate and paired token comparisons remain unavailable.
Transport errors stop the run. Resume after you correct the cause.

## Run the hard panel with several seeds

Add `--panel v2` to `run` and replace `--seed` with `--seeds`. `score` reads the panel and the seeds from the receipts.
Use the candidates from an earlier screen. Each arm on dev makes 353 runs for each seed.

```bash
work="$HOME/.cache/crucible-prime-eval/runs/nano-v2"
hard=(--endpoint "$ENDPOINT" --model "$MODEL" --panel v2 --native-k 10 --spec 3
      --concurrency 16 --temperature 1 --top-p 1 --top-k 0 --seeds 1729 1730 1731
      --reasoning-effort high --return-token-ids --max-tokens 32768)
python3 tools/prime_eval.py run "${hard[@]}" --split dev --no-alpha-norm \
  --k 12 14 --receipts "$work/dev.jsonl"
python3 tools/prime_eval.py score --jobs 8 --receipts "$work/dev.jsonl" --out "$work/screen"
python3 tools/prime_eval.py run "${hard[@]}" --split heldout \
  --confirm "$work/screen.json" --receipts "$work/heldout.jsonl"
python3 tools/prime_eval.py score --jobs 8 --receipts "$work/heldout.jsonl" --out "$work/confirmation"
```

- `--seeds` runs every task and arm once with each seed. The harness completes one seed before the next. The arm order rotates across tasks and seeds.
- `--concurrency` accepts 1 to 16 on both panels. Keep it at or below the number of streams that the server can run together.
- `--jobs` grades up to 16 tasks at once. Use 1 if other programs load the processor, because the code tests have time limits.
- With one seed on `v1`, the configuration and the receipts keep their earlier format.

Look at the limit rate first. If many runs reach `--max-tokens`, the result measures the token budget. Use a larger budget and a new receipt file.

## What the numbers mean

Each `v1` panel has 100 tasks. SHA-256 ordering within fixed groups assigns alternate tasks to each panel.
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
- With several seeds, one resample draws whole tasks with all their seeds. Repeated seeds of one task do not count as independent tasks.
- Wilcoxon is the exact two-sided signed-rank test on the change in passes for each task. With one seed it equals McNemar.
- With several seeds, McNemar treats all pairs as independent. Use the Wilcoxon value and the interval.
- The detectable change is the smallest pass-rate change that a repeat of this design finds with 80 percent power at the 5 percent level. It uses the measured variation across tasks.
- Dev comparisons are exploratory. A single seed measures variation across tasks, not repeated sampling within a task.
- Solves/hour uses summed request durations. It measures latency cost, not concurrent server throughput.

Each run has one of four outcomes:

| Outcome | Meaning |
|---|---|
| Passed | The grader accepted the answer. |
| Reached a limit | The run used `--max-tokens`, or an episode used 20 model steps in one turn. |
| No final answer | The run stopped without an answer in the requested form. |
| Wrong answer | The run gave an answer that the grader rejected, or a malformed tool call. |

The report names each group of five or more tasks that no run passes or that every run passes.
A group with no passes can be a fault in the tasks or in the grader. Check it before you use the result.

Three seeds on the held-out panel give 1,041 pairs for each arm. If 25 percent of the pairs differ, the design detects a change of about 4.3 points. At 15 percent it detects about 3.4 points.
These values assume independent pairs. The report gives the value for the measured data.

## The hard panel

| Source | Dev | Held-out | Selection | Terms |
|---|---:|---:|---|---|
| [GPQA Diamond](https://huggingface.co/datasets/Idavidrein/gpqa) | 100 | 98 | All 198 questions: 93 chemistry, 86 physics, 19 biology. | CC BY 4.0 and access terms |
| [IFBench](https://huggingface.co/datasets/allenai/IFBench_test) and [IFEval](https://huggingface.co/datasets/google/IFEval) | 86 | 84 | IFBench prompts with one or two rules, and IFEval prompts with three rules. | ODC-BY 1.0, Apache 2.0 |
| [MathArena](https://huggingface.co/MathArena) | 62 | 61 | Competition and research problems with one exact number as the answer. | CC BY-NC-SA 4.0. The two arXivMath sets use CC BY-SA 4.0. |
| [BFCL v3](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) multi-turn | 60 | 60 | 40 base, 40 missing-parameter and 40 missing-function episodes. | Apache 2.0 |
| [LiveCodeBench Lite](https://huggingface.co/datasets/livecodebench/code_generation_lite) | 45 | 44 | Hard AtCoder tasks, September 2024 to April 2025, with one accepted output. | The card specifies only `cc`. Check original contest terms. |

The repository contains identifiers and hashes. It does not contain benchmark text. The panel files stay in the private cache.
Each math problem has a pass rate between 5 and 80 percent for mid-size open models in the published MathArena outputs.
The other sources use published difficulty labels or the number of rules. Measure the stock pass rate of your model on dev before you rely on a group.
The panel leaves out AIME and single-turn tool calls, because models solve most of them.

### Graders

- **Math:** The grader reads the last line that contains `\boxed{}` (trailing lines after it are allowed). Every `\boxed{}` value on that line must equal the reference value; two different values fail. The grader computes integers and fractions exactly and other numbers to 80 digits. A rounded decimal fails. A box that is only a part of an expression, such as `\boxed{42} + 1`, also fails.
- **Instructions:** Each rule is a deterministic check. The panel leaves out rules that need a language model, a tagger or a sentence splitter. The grader checks the rules, not the quality of the text.
- **Code:** Limits are 10 CPU seconds, 20 wall seconds, 1 GiB of address space and 16 MiB of output for each case. The comparison ignores whitespace between values.
- **Tool episodes:** The model uses simulated file, trading, travel, vehicle, ticket and message systems for three or more turns. The pinned simulators run in the same sandbox as the code tasks.

After each user turn with reference calls, the simulated state must equal the reference state. The results of the reference calls must also occur in the model's results.
One result counts for one reference call. If a later turn asks for the same result again, the model must get it again.
A function works only from the turn that offers it. An earlier call returns an error to the model.
Arguments must be strict JSON. An empty string, `NaN` or an infinite number is a malformed call and ends the episode.
Extra read-only calls are allowed. In a missing-parameter episode, the model must ask for the value. In a missing-function episode, the function arrives in a later turn.
The harness sends each tool result and the model's earlier reasoning back to the model. One episode is one run, and its tokens and times are sums over its steps.
The simulated date is fixed at 2026-01-01.

The tool rules for repeated results and early calls are stricter than the published BFCL checker.
The instruction checks follow the published verifiers with small differences in pronoun splitting, indentation, letter case and paragraph punctuation.
They are also stricter for nested brackets, nested quotes and answers that are too short for a Japanese-word rule.
Do not compare these scores with the official leaderboards.
