# Reproducible benchmark suite

Parent: [bench/README.md](../README.md).

## Fixed inputs

`prompts.json` defines two code, two prose, two copy-edit, and three chat prompts (one in Spanish to test vocabulary bias).
Long fixtures contain 4,096, 16,384, and 65,536 IDs built from repeated service records with a final question and chat suffix.
These are throughput fixtures, not quality benchmarks.

`manifest.json` records token counts and SHA-256 hashes from `tools/tok.py --chat` with an empty think block.
The runner rejects checkpoints with a different tokenizer hash. Regenerate IDs on CPU:

```bash
python3 bench/suite/generate.py "$CKPT"
python3 -m unittest discover -s bench/suite -p 'test_*.py'
```

## Build the resident harness

The source tree must expose `RunGen`, `GenOptions`, and `Engine::WarmPlans` (present in main `e0bf131` and speculative branch `44450ab`).
The harness includes the engine directly and compiles with ROCm, C++20, and `gfx1151`.
Keep the generated `.build.json` sidecar with the binary because the runner verifies its hash.

```bash
python3 bench/suite/run.py build \
  --source /path/to/source-worktree \
  --output build/bench/suite-resident
```

For a `git archive` export, pass explicit origin metadata (the build also hashes all engine and kernel sources):

```bash
python3 bench/suite/run.py build \
  --source /path/to/export \
  --source-branch spec-branch --source-commit 44450ab \
  --output build/bench/suite-resident
```

## Run

Set `CKPT` to a complete checkpoint and invoke `run.py` without an outer lock:

`$WORK_DIR` and the `WORK_` variables come from `tools/work_paths.sh`.
Run `. tools/work_paths.sh` in a checkout before the commands.

```bash
python3 bench/suite/run.py run "$CKPT" \
  --binary build/bench/suite-resident \
  --output results/suite-short
```

The default run tests `code_fibonacci`, `chat_planning`, `prose_story`, and `copy_python` for 160 output IDs.
Each prompt runs serial and `--spec 2` with one warmup, one measured repeat, reset state, and one checkpoint load.
Each resident process runs under `$WORK_GPU_RUN -p 3 -- timeout -k 10 300` (see [tools/README.md](../../tools/README.md) for `tools/gpu-run`).

| Option or guard | Behavior |
| --- | --- |
| `--gpu-run`, `--gpu-wait`, `--priority` | Override lock binary, queue wait (default 3,600 s; exit 75 on lock timeout), and priority (0 to 3, default 3). GPU timeout stays 300 s with a 10 s kill grace. |
| Admission control | Refuses runs estimated above 270 s; pass fewer prompts for repeats. Unset unknown `CRUCIBLE_*` variables and keep recorded policy files unchanged. |
| Failure handling | Use a fresh output directory after any failed run to preserve earlier artifacts. |

```bash
python3 bench/suite/run.py run "$CKPT" \
  --binary build/bench/suite-resident \
  --prompts code_fibonacci --repeat 3 \
  --output results/suite-code-repeat
```

## Long contexts

Run one long fixture per session and pass a measured lower bound via `--prefill-floor`.
The default 100 tok/s floor rejects 16K and 64K on small-row prefill (historical 16K took 211.7 s; 64K exceeds 300 s).
Build bulk-prefill trees with `--bulk-prefill` (candidate `577b645` supports the 3.05 checkpoint only).

```bash
python3 bench/suite/run.py build \
  --source /path/to/prefill-source --bulk-prefill \
  --output build/bench/suite-prefill
python3 bench/suite/run.py run "$CKPT" \
  --binary build/bench/suite-main \
  --compare-binary build/bench/suite-prefill --compare-prefill-rows 4096 \
  --mode prefill --tokens 1 --warmup 0 --prompts long_4096 \
  --prefill-floor 77 --prefill-ceiling 2310 --output results/prefill-4k
python3 bench/suite/run.py run "$CKPT" \
  --binary build/bench/suite-prefill --prefill-rows 4096 \
  --mode prefill --tokens 1 --warmup 0 --prompts long_65536 \
  --prefill-floor 1000 --prefill-ceiling 2310 --output results/prefill-64k
```

Use `long_16384` for the 16K comparison.

## Post-push regression

Build from published main and compare `code_fibonacci`, `copy_python`, and `long_4096` against a frozen main baseline.
One checkpoint load serves nine requests in under two minutes of GPU time (priority 3, 7,200 s queue wait, 300 s timeout):

```sh
SHA=$(git rev-parse --short HEAD)
python3 bench/suite/run.py build --source . --bulk-prefill \
  --output build/bench/suite-regression-$SHA
python3 bench/suite/run.py regression "$CKPT" \
  --binary build/bench/suite-regression-$SHA \
  --baseline bench/suite/results/2026-10-03-main-c286bda \
  --noise-percent 5 --gpu-wait 7200 \
  --output results/post-push-$SHA
```

The command verifies baseline hashes, checkpoint metadata, and exact output IDs (including serial versus speculative parity).
A rate drop or TTFT rise above `--noise-percent` (default 5%) exits nonzero and records `FAIL` in `regression.json`.
Advance the baseline only to a reviewed, published main measurement.

## Repetition spread

Run three short sessions and three long sessions, then aggregate min, median, and max on CPU:

```sh
for REP in 1 2 3; do
  python3 bench/suite/run.py run "$CKPT" \
    --binary "$BINARY" --prefill-rows 4096 --prefill-ceiling 2310 \
    --gpu-wait 7200 --output results/repeat-$REP-short
  python3 bench/suite/run.py run "$CKPT" \
    --binary "$BINARY" --mode prefill --tokens 1 --warmup 0 \
    --prompts long_4096,long_16384,long_65536 \
    --prefill-rows 4096 --prefill-floor 1000 --prefill-ceiling 2310 \
    --gpu-wait 7200 --output results/repeat-$REP-long
done
python3 bench/suite/spread.py results/repeat-{1,2,3}-{short,long}/a/results.json \
  --samples 3 --expect-full-suite --output results/full-spread.json
```

`spread.py` rejects missing repeats, mismatched settings or IDs, different checkpoint or binary hashes, and copied reports. Keep raw reports beside the summary.

## Conversation TTFT through serve

The [conversations/](conversations/README.md) fixtures hold three scripted tool-use turns near 4K, 16K, and 30K tokens (+1,500 tokens per turn).

```bash
python3 bench/suite/run.py serve "$CKPT" \
  --engine build/engine/crucible --source-commit COMMIT \
  --fixture 4k --cache-control auto --output results/serve-4k-auto
```

Run again with `--cache-control bypass` in a new output directory for uncached numbers, or add `--legacy-protocol --cache-control bypass` for older engines.
`bench/suite/conversation_run.py` defines `EngineBackend` for the resident JSON-lines transport and requests one target ID per turn.
Wall TTFT includes dispatch and transport but excludes load and queue time; admission assumes uncached prefill at `--prefill-floor 77` tok/s.
The resident harness pins full-head draft selection, adaptation, Q, lookup, and overlap explicitly.

## Outputs

Each binary writes to subdirectory `a` or `b`:

| File | Contents |
| --- | --- |
| `results.json` | Timings, counters, output IDs, source identity, hashes, and ceilings |
| `results.md` | Markdown table of measured rows |
| `stdout.jsonl` | Raw result records, including discarded warmups |
| `stderr.log` | Engine diagnostics |
| `requests.txt` | Exact resident request list |
| `host.json` | `/proc/meminfo`, `/proc/buddyinfo`, and HSA policy captured inside the lock (`HSA_USERPTR_FOR_PAGED_MEM` defaults to `0`) |
| `environment.json` | Parent runtime environment snapshot and policy hashes (unknown `CRUCIBLE_*` values redacted) |
| `command.json` | Exact queued command array and process exit status |

TTFT measures engine prefill through the first target ID; decode tok/s uses the remaining `N - 1` IDs.
The runner verifies complete output IDs (covering Gate 3 on selected prompts) and hashes checkpoint config, tokenizer, and quantization manifests (preserve weight revisions separately).

## Ceilings

The known 3.05 checkpoint receives the 53.19 tok/s serial weight-model ceiling and the representative expert-union speculative weight model.
Pass `--serial-ceiling`, `--prefill-ceiling`, or `--spec-ceiling` only with a documented workload model.
The 2,310 tok/s prefill ceiling also reports a percentage of the 3,866 tok/s fused estimate (see [benchmark method](../../docs/BENCHMARKS.md)).
Annotate older reports without altering measurements:

```bash
python3 bench/suite/run.py annotate results/old/results.json \
  --output results/old/with-ceilings.json
```

## Compare binaries or branches

Run two binaries under separate locks or compare saved reports offline.
Positive throughput change and negative TTFT change are faster; repeat in B/A order for small deltas:

```bash
python3 bench/suite/run.py run "$CKPT" \
  --binary build/bench/suite-a \
  --compare-binary build/bench/suite-b \
  --output results/suite-compare
python3 bench/suite/run.py compare \
  results/suite-compare/a/results.json \
  results/suite-compare/b/results.json \
  --output results/suite-compare/delta.json
```

## Full engine gates

Run `bench/spec_gates.sh` under the shared GPU lock with a trusted baseline to verify Gates 1(a), 2, and 3.
The gate requires 49 nonempty dump files and all expected sweep verdicts.
Gate 1(b) oracle checks are separate.
