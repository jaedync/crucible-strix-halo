# Family qualification

Run [family_qualification.py](../tools/family_qualification.py) with Python 3.11 or later.
The eight default batteries use the Python standard library.
Reserve the GPU before you run the server.
Use a new output folder for each run.

## Select the tests

Print the offline plan for all eight plugins:

~~~sh
python3 tools/family_qualification.py --mode plan --family all
python3 tools/pre_release_gpu_gate.py --plan --models all
~~~

Set `BIN` to the release folder that contains `crucible` and the plugins.
Use `--plugin-dir` for a separate library folder.
Set `PACK` to the checkpoint folder.
Use the consolidated checkpoint for NemoChonk.
Use `--trunk DIR` for the optional Nano overlay, or add `trunk` to its manifest entry.
Quick and performance modes use the default kernels (`CRUCIBLE_EXACT=0`) on all eight families.
For `concurrency_exact` or `guards_protocol`, these modes start a separate server with `CRUCIBLE_EXACT=1` for the greedy comparisons.
Full mode uses exact prefill and decode unless you supply a Nano trunk.
The server cannot use that overlay in exact mode.
With the overlay, all modes run the exact comparisons on a separate server without the trunk.
The suite removes inherited `CRUCIBLE_*` overrides before startup.
Pass `--drafter DIR` to test speculation on Muse-Glimmer (Inkling-2-Mini, NemoChonk, and Qwen4 also accept `--drafter DIR` for DFlash2).

~~~sh
python3 tools/family_qualification.py --mode quick --family qwen4 \
  --bin-dir "$BIN" --checkpoint "$PACK" --out-dir results/quick
python3 tools/family_qualification.py --mode full --family qwen4 \
  --bin-dir "$BIN" --checkpoint "$PACK" --batteries cache_restart,warm_cancel_soak \
  --out-dir results/soak
~~~

For `--family all`, supply `--manifest FILE`.
Use a JSON object with one entry per family.
A value can be a path or an object like the second example.
Use paths relative to the current directory or absolute paths.

~~~json
{
  "qwen4": "packs/qwen",
  "muse_glimmer": {"checkpoint": "packs/muse", "drafter": "packs/assistant"},
  "deepseekv41": "packs/deepseek",
  "flashnext": "packs/flash",
  "glm5next": "packs/glm",
  "hy4flash": "packs/hy",
  "inkling2": "packs/inkling",
  "nemochonk": "packs/nano"
}
~~~

## Compare performance

Use the same checkpoint, drafter, GPU, power profile, arguments, and number of runs.

~~~sh
python3 tools/family_qualification.py --family qwen4 --checkpoint "$PACK" \
  --mode perf --runs 3 --bin-dir "$REFERENCE" --record-baseline base.json --out-dir results/base
python3 tools/family_qualification.py --family qwen4 --checkpoint "$PACK" \
  --mode perf --runs 3 --bin-dir "$CANDIDATE" --baseline base.json --out-dir results/candidate
~~~

Check `report.md` for the verdict and measurements.
Use `report.json` for the samples, timing counters, token digests, and server settings.
Exit codes: 0 for success or a plan, 1 for a failed check, and 2 for invalid input.
A partial report contains `PENDING` until the server checks finish.
`--record-baseline` keeps the measurements even when a check fails.
Use a new file in an existing folder or in the new output folder.
Use only a passing report with the same model and checkpoint manifest as a comparison baseline.
The suite also compares SHA-256 digests of external trunk and drafter files.
Record a new baseline if the previous run used a different `exact` setting on the native server.

The default regression limit is 3 percent.
Set `--max-regression-pct` to change it.
A higher latency or a lower rate indicates a regression.
Use quick runs for fault detection only.
One sample cannot separate clock changes from a performance change.

## Interpret the checks

Quick mode uses 32 warm turns, a 16,384-token deep prompt, and 48 IDs per decode lane.
Full mode uses 64 turns, a 65,536-token deep prompt, and 256 IDs per lane.
Performance mode runs the length, vision, and performance checks by default.
Use `--batteries` to select checks separately.

- `cache_restart` compares warm, edited, refreshed, and displaced prompts with cold greedy IDs.
  The server cannot select a tenant from HTTP.
  A disposable batch adapter assigns tenants A, A, and B to three plugin requests.
  The adapter runs outside the timed measurements. Nano uses the plugin directly.
  For paged families, the suite restarts with the same state folder and checks the reload counter.
  Full mode also sets the daily write budget to zero after restart.
  Inkling and Muse use memory snapshots.
- `concurrency_exact` compares each output ID with the one-request reference from the same mode.
  The exact server uses its own reference.
  The suite checks the scheduler trace for widths 1, 4, and 8.
  A failed request stops the other requests in its group.
  Without a drafter, Muse runs each plain width once per trial.
  At widths 4 and 8, Inkling uses plain decode for unphased requests in exact mode or without DFlash.
  These rates carry the label `spec_request_ar`.
  Muse verifies exact drafts one slot at a time. The report separates scheduler width from verification width.
  One active request must retain at least 90 percent of its single-slot rate and draft depth.
  A short cached request must start within `--fair-ms` during a long prefill.
- `length_cliffs` checks the adjacent lengths around 2,048 and 4,096 tokens.
  A smaller prompt must reach 85 percent of the next rate.
  Full and performance modes also measure 16,384 tokens.
- `vision_fuzz` tests PNG size, transparency, truncation, image counts, cache isolation, and a second turn.
  It covers the seven vision families: `qwen4`, `flashnext`, `glm5next`, `deepseekv41`, `nemochonk`, `hy4flash`, and `muse_glimmer`.
  The server limit defaults to eight images in this suite.
  Set `--max-images 256` to test the product limit when the context fits.
  The suite starts each vision family with `--vision`, including Muse-Glimmer. Muse-Glimmer keeps its cache in memory.
  Each vision family must identify red and blue squares at 1,536 pixels per side and at its default pixel limit.
  For a vision-only run across all families, the suite marks Inkling-2-Mini (text-only) as N/A.
  Use `--require-vision` to fail on Inkling-2-Mini. Muse-Glimmer must pass with or without this flag.
  At least one family must pass. A failure in any family fails the run.
- `warm_cancel_soak` checks prefill cancellation, decode cancellation, client disconnect, and recovery.
  The suite uses request states, not a delay after submission.
  A cancellation requires `request_cancelled` and the correct HTTP or stream ending.
  The settlement deadline includes the cancellation response.
  A single prefill command can report zero completed rows until decode starts.
- `guards_protocol` checks Chat, Messages, and Responses with both transfer modes.
  It also checks JSON and a named tool call.
  Engines without a grammar must reject the format with HTTP 400 and `constraint_unsupported`.
  The suite then checks the JSON reply to an unconstrained prompt.
  The guard comparison uses two non-exact starts because exact mode disables the guard.
  The allowed slowdown is 3 percent.
  Inkling and Muse lack thinking close IDs. Their comparison measures the switch only.
- `synthetic_plugins` needs `--build-dir DIR`.
  Supply all eight plugin libraries.
  The [target map](../tools/qualification/synthetic.py) lists the repository test binaries and their arguments.
  The suite searches `DIR/bin` and `DIR`.
  Supply a checkpoint for Nano and for any family without a dedicated binary.
  In that case, the suite verifies two synthetic requests through the build plugin.
  It rejects VGPR spills, SGPR spills, and scratch allocation.
- `detailed_perf` records per-arm latency, rates, acceptance, and device counters.
  Prefill rates use uncached tokens and server time to the first token.
  TTFT measures the time from HTTP submission to the first token ID.
  ITL measures the time between token IDs.
  A speculative round can return several IDs together. The median gap can then measure client timing.
  The report includes `spec.itl_p50_ms`, but the regression check excludes it.
  The check still includes the 95th and 99th percentiles and the median for plain decode.
  Concurrent rates count IDs only in the common decode interval.
  Read the overlap duration before you use a rate.
  Treat image TTFT minus text TTFT as total overhead, not pure encoder time.
  GTT measures the whole device. RSS measures the server process.
  The suite samples readable sensors at the start, every 100 ms, and at the end of each arm.

## Independent KLD (opt in)

The ninth battery, `kld_reference`, compares two engine modes with frozen upstream logits.
Only the independent native model supplies the reference logits.
The exact engine mode is a diagnostic.

Native entropy determines the syntax and fork cohorts.
For MoE models, the producer uses each row's smallest normalized FP32 router gap across visits.
It selects the 10% of rows with the smallest gaps in each category, rounded up.
This avoids ties from BF16 rounding that favor early rows.
The producer stores the FP32 boundary fields in `positions.jsonl` for replay.
In protocol v1, the default limit for Qwen4 mean KL is 0.160.

~~~sh
python3 tools/family_qualification.py --mode plan --family all --batteries kld_reference
python3 tools/crucible_ref.py verify-faults --require-all-red
~~~

The plan needs neither checkpoints nor drivers.
The fault controls use a small CPU model.
See [the offline protocol](../tools/reference/README.md) for local verification, data formats and dependencies.

Quick and full modes add the battery when you supply `--kld-reference-dir DIR` without a list.
An explicit `--batteries all` selects all nine batteries.
Select the eight default names instead to run only those checks.
Use a separate invocation for performance mode.

## Verify the test suite

~~~sh
PYTHONPATH=tests python3 -m unittest tests/test_family_qualification.py
~~~

The offline server injects faults in isolation.
The tests require a healthy run and the expected failure reason for each fault.
See [Build and test](BUILD.md) for pre-release GPU gates and [Verification checklists](VERIFY.md) for subsystem checks.
