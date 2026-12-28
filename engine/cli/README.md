# engine/cli: charter

Rank 6 (command line).
Parent: [engine/README.md](../README.md).

## Interface

- `gen` (`gen_cli.h`, `RunGen`), its `--jobs` driver (`gen_jobs.h`, `gen_job_state.h`), debug schedule (`gen_debug_schedule.h`), and greedy multi-stream mode (`batch_cli.h`, `batch_options.h`).
- Option parsing and validation (`ParseGenOptions`, `CheckGenOptions`) for `GenOptions`. The struct lives in `runtime/gen_options.h`, because serve reads it too.
- `main` (`main.cc` / `gen_cli.h`), version reporting (`version.h`, `version_tu.cc`), and `serve` dispatch: `TryBatchedServeCommand` (`serve/batched_serve.h`) starts batched serve, and `ServeCommand` (`serve/serve.h`) starts serial serve when `--streams` is absent.
- Prefill benchmark mode (`prefill_bench.h`, included after class `Engine`).
- Standalone Hy4.1-flash pack inspector (`hy4flash_inspect.cc`).
- `bench/suite/resident.hip` calls `RunGen` instead of implementing a separate engine.

## Invariants

- Parse and check every option before the model allocates device memory.
- CLI modes add no forward path. They call the runtime.

## Allowed includes

- Every lower-rank module (ranks 0 to 5) and the leaves.

## Switches

Switch names omit the prefix; [engine/switches.h](../switches.h) is the registry.

- Diagnostic: `PFBENCH_PASSES`, `PF_OUT`, `PROFILE`.

## Lever ledger (closed)

- CLI changes add no forward path and do not change decode speed.
