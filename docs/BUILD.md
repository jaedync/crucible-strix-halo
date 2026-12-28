# Build and test

Use GNU Make as the build entry point.
Run these commands from the repository root.

## Requirements

The tested GPU uses gfx1151, Linux, and ROCm 10.2+.
The engine requires a HIP compiler with C++20 support and POSIX threads.
Other GPU targets and ROCm versions are not qualified.

CPU tests require Linux, GNU Make, a C++20 compiler, Rust 1.91+ (`cargo`), and Python 3.12+ (for `./crucible` and tests).
Install development packages for `libjpeg-turbo`, `zlib`, and `libwebp`.
Modular CMake plugin and GPU gate builds also require CMake 3.31.6+ (CMake 3.22 fails Ninja depfile parsing on `hipcc -MMD -MP`) and Ninja.
`tools/build_nano_kld_corpora.py` uses `uv` with Python 3.13.
Fetch Python and Cargo dependencies first; then CPU tests run offline with no ROCm or model weights.

Prepare Python and Cargo dependencies:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
cargo fetch --manifest-path rust/Cargo.toml --locked
```

## Engine and probes

Build the engine:

```sh
make
```

The output is `build/engine/crucible`.
On ROCm 10.2+ (`hipcc` is clang 24), `make` builds with plain `hipcc` (`SPLIT=0`) in one compile, and `make isa-check` skips.
On the older clang 22 toolchain, `make` splits device code into parallel parts.
Use `make -j` to set parallel jobs, `make -j 1` on tight memory, or `make SPLIT=0` for plain `hipcc`.

Every `hipcc` recipe runs through `tools/hipcc_checked.sh`.
It deletes stale output first and fails if the compiler exits 0 without writing an object (for example after an OOM kill).
The engine recipe also writes `build/engine/crucible.build-info` (commit, clean tree, hash) for the standalone engine.

On a clean release tag, `make release-engine` builds the Rust server and all eight portable plugins (`libcrucible_flashnext.so`, `libcrucible_qwen4.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`, `libcrucible_nemochonk.so`, `libcrucible_muse_glimmer.so`, and `libcrucible_hy4flash.so`).
The release server build requires static JPEG, zlib, and WebP libraries and embeds `CRUCIBLE_GIT_SHA` so `GET /v1/identity` reports the release commit.
`tools/build_release_server.sh` builds that server in a Debian 12 container for glibc portability; `tools/release_identity.py` checks `GET /v1/identity` against `manifest.json`.
`tools/build_release_plugins.sh` builds plugins in a container (`--cache-dir DIR` persists the CMake archive and host C++ `ccache`, leaving `hipcc` direct; `--families LIST` builds a subset).
The packager checks build stamps and dynamic dependencies for all nine files, then writes the archive and `SHA256SUMS` to `dist/release-<TAG>/`.

## Parallel worktrees and Rust cache

Do not point concurrent git worktrees at one shared `CARGO_TARGET_DIR`.
Cargo holds an exclusive file lock on `.cargo-lock` across each build, test, or clippy run, which blocks sibling workers and causes build-script path thrash in `crucible-ffi`.

For the local edit loop, run these two commands from the same worktree:

```sh
python3 tools/cpu_build.py -j4 && make run-fast TEST_JOBS=4
```

The first command builds the C++ tests and the release CLI in sequence.
The second command runs the same checks as `make test-fast`. Some Python tests compile their own fixtures.
The parallel pytest steps use the xdist `worksteal` scheduler and one OpenBLAS thread per worker unless you set `OPENBLAS_NUM_THREADS`.
Keep the worktree unchanged between the two commands. Use `make test-cpu` for the full offline suite.

- Pass `--lock FILE` to the build command if a scheduler requires a common file lock.
  The script checks the tool paths before it waits. It releases the lock before the test command.
- Use `cpp` or `cli` to build only that part. Use `rust` to compile the default Rust test binaries without running them.
- The script sets both Cargo output directories to this worktree's `rust/target`, even with a global `CARGO_TARGET_DIR`.
  It also checks the Cargo home directory for tools after it checks `PATH`.
- For the default Make compiler, the script selects `ccache` first, then `sccache`.
  With a cache, it uses `-O2 -g1` unless you set `CXXFLAGS`. An explicit `CXX` keeps your compiler command.
- For Rust, the script selects `sccache` for rustc and the FFI compiles, or `ccache` for the FFI compiles alone.
  Pass `--no-cache` to disable automatic selection. The script keeps explicit wrappers.

To run Cargo directly with a separate `rust/target` per worktree:

```sh
RUSTC_WRAPPER=sccache CRUCIBLE_CXX_LAUNCHER=sccache \
  SCCACHE_DIR=~/.cache/sccache SCCACHE_CACHE_SIZE=6G \
  cargo test --manifest-path rust/Cargo.toml --locked
```

`rust/Cargo.toml` sets `incremental = false` and `debug = "line-tables-only"`, which matches `sccache` caching requirements.
`rust/crucible-ffi/build.rs` compiles C and C++ objects from the repository root with relative paths and `-fno-working-directory` (without absolute worktree paths in compiler flags) so `sccache` and `ccache` reuse objects across worktrees.
For external C or C++ builds outside `build.rs`, set `SCCACHE_BASEDIRS` or pass relative paths with `-fno-working-directory`.
Remove idle worktree `rust/target` folders after tests complete so disk usage stays bounded while `sccache` keeps cold rebuilds fast.

On the older clang 22 split build, after a kernel change (ROCm 10.2+ clang 24 skips `make isa-check`):

1. Build. If it stops with `argument facts drift`, run `make -j 8 split-facts` (`make -j 1 split-facts` on tight memory) and commit `tools/devsplit_facts.tsv`.
2. Run `make isa-check`.
3. If it lists changed kernels, run `make split-groups CHANGED=<file>` and commit `tools/devsplit_groups.tsv`.
4. On a merge conflict in either table, regenerate it. Do not merge lines by hand.

Read the comment above `isa-check` in the Makefile before adding a kernel.
`build/engine/crucible` provides `gen`, `serve`, and `pfbench` (batched runs use options on `gen`, not a `batch` subcommand).
The HTTP server is the zero-Python Rust binary `build/crucible` (`make crucible`). It loads per-family plugins (`libcrucible_*.so`) in-process or calls `build/engine/crucible` via `--engine`.

Build the standard C++ and HIP executables, without running them:

```sh
make binaries
```

This includes calibration probes, experimental probes, the resident suite, and device test programs.
Some probes require checkpoints or fixtures when run.
Their build targets are not a claim that each experiment passes on current hardware.

The three `isa_hc_*` probes require an archived HC reference.
The generic target excludes them. Their explicit file targets remain available.
Build them by hand with `ISA_HC_REFERENCE` set to the quoted path of a pinned `engine/layers/prefill_hc.h` (see `bench/isa_hc_ws.h`).

Use a specific target for a shorter build:

```sh
make build/bench/membw
make build/bench/suite/resident
make gpu-tests
```

Use `make -j2` only when memory permits parallel HIP compilation.
A full engine compile can take several minutes.

Override toolchain settings as needed:

```sh
make ROCM_PATH=/opt/rocm HIPCC=/opt/rocm/bin/hipcc GPU_ARCH=gfx1151
make cpu-tests CXX=g++
```

`CPPFLAGS`, `CXXFLAGS`, `HIPFLAGS`, `LDFLAGS`, and `LDLIBS` accept standard build flags.
Generated dependency files track included headers.
CPU assertion tests retain assertions, even when `CXXFLAGS` contains `-DNDEBUG`.
Changing compiler flags alone does not invalidate existing binaries.
Use `make -B` when changing flags or compilers.

## CPU tests

Run the normal offline suite:

```sh
make -j2 test-cpu
```

`make test` is an alias for this target.
It runs C++ state, parser, sampling, and layout tests.
It also runs the Rust server tests (`rust/test_sanitized.sh`), tooling, suite, and NumPy reference tests.
Tests that require a checkpoint, GPU binary, or upstream fixtures report skips when those inputs are absent.
They are not gate passes.

Run the same suite with sanitizers:

```sh
make -B -j2 test-cpu SANITIZERS='-fsanitize=address,undefined -fno-omit-frame-pointer'
```

Optional synthetic codec tests require the CPU build of PyTorch and safetensors:

```sh
python -m pip install 'torch>=2.4,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'safetensors>=0.4,<1'
make test-reference
```

These tests do not run the full model oracle.
For optional real tokenizer tests, set `CRUCIBLE_TEST_CKPT` to a complete checkpoint directory.

## Manual GPU gates

GPU gates stay outside GitHub Actions.
Read the gate procedure before running them.
The gate tool owns queue admission and oracle locking.
Do not wrap the whole gate tool in a second GPU lock.

```sh
make test-gpu GATE_ARGS="$CKPT --engine build/engine/crucible \
  --baseline-engine build/engine/main-baseline --baseline-name MAIN_COMMIT \
  --ids prompt.ids --output results/new-gates"
```

Use a distinct, named baseline binary. Do not compare the candidate with itself.
Pass `--prefill-rows` when the changed path includes GEMM prefill.
Keep the complete `report.json` and its fresh artifacts.

The CPU workflow cannot establish GPU correctness, throughput, or a clean HIP build.

## Pre-release GPU checks

Use the [family qualification suite](QUALIFICATION.md) to start isolated servers and test cache, concurrency, vision, protocols, and performance.

Use `python3 tools/pre_release_gpu_gate.py --plan` to inspect the commands without contacting a server.
Select one or more families with `--models`. Use a separate run for each family if memory is limited.
The driver uses existing loopback servers. It also loads a separate model for each local KLD check.
Reserve memory for both models. Use an isolated server with eight streams, prefix caching and `--lookup 0`.
The version endpoint must report the candidate commit. Set `CRUCIBLE_ROOT` to its checkout.

Start the candidate server in its shipping configuration (`CRUCIBLE_EXACT=0`, default) on `--port`.
For Nano, `tools/pre_release_gpu_gate.py` caps shipping speculative parity at C=4 (`--parity-spec` at C=1 and C=4) and runs C=8 as plain decode (`spec=0`).
The gate exposes no option to raise that cap.
To test shipping C=8 speculation directly, run `tools/release_perf_canary.py --parity-only --concurrency 8 --parity-spec-max-concurrency 8 --models nemochonk --port nemochonk=PORT --hardware "$PROFILE"`.
To verify exact C=8 speculative parity on Nano through the gate, start a separate `CRUCIBLE_EXACT=1` server and pass `--parity-port nemochonk=PORT`.
For each family, allow enough packed rows for eight streams and speculative tokens.
Start Muse with `--dflash DIR`. The gate checks that the server loaded its drafter.
For Inkling, the gate tests speculation at one stream and plain decode at each width.
Parity checks compare token IDs at temperature 0 and seed 42, and report the first zero-based mismatch.
They also verify one-row and packed decode traces, and fail speculative runs when narrower commands explain all proposals.

Record a baseline on the reference release. Use the same model, hardware profile, flags, and prompt lengths on the candidate.
Ensure the server context fits prompt plus generated tokens. Pass `--lengths` on both runs for a shorter matrix.

```sh
python3 tools/release_perf_canary.py --models nemochonk --port nemochonk=9000 \
  --hardware "$PROFILE" --concurrency 8 --lengths 4096 30720 122880 262144 \
  --record-baseline baseline.json
```

Configure a CMake build directory (`build/`) first. Then build the Nano gate binary and plugin, prepare evaluation data, and run the gate.
Use the WikiText-2 test split plus independent code, math, and reasoning sources.
Supply all calibration windows; the builder rejects any shared 32-token sequence.
Keep the printed manifest digest with the reference results.

```sh
cmake -S . -B build -G Ninja -DGPU_ARCH=gfx1151
cmake --build build --target nemochonk_kld_long_gpu crucible_plugin_nemochonk
uv run tools/build_nano_kld_corpora.py --tekken "$CKPT/tekken.json" \
  --wt2 wiki.test.raw --ood code.txt math.txt reasoning.txt \
  --calibration calibration.i32 --out-dir nano-corpora
python3 tools/pre_release_gpu_gate.py --models nemochonk --port nemochonk=9000 \
  --hardware "$PROFILE" --baseline baseline.json --out-dir results/candidate \
  --nano-checkpoint "$CKPT" --nano-manifest-sha256 "$MANIFEST_SHA256" \
  --nano-max-kl "$KL_LIMIT" --dual-oracle
```

The Nano check needs 12 GiB of free scratch space in `--out-dir`.
It scores all next-token positions with four-row teacher-forced replay (`kReplayRows = 4`, testing `FuseDecode(4)`) and splits scores at 2,048 tokens of visible context.
`nemochonk_cache_gpu` and `release_perf_canary.py` test bulk WMMA prefill kernels.
`--nano-max-kl` applies to the mean KL in each split, corpus, and reference.
Top-5 measures how often the runtime top five include the reference winner.
The default reference uses official MXFP8. `--dual-oracle` (alias `--vs-bf16`) adds raw BF16 trunk projections. Both keep MXFP4 experts.
By default the candidate uses the stock runtime pack (`"trunk":"stock"`).
Set `CRUCIBLE_NEMO_TRUNK` to a full-k54 directory to test the sidecar on the candidate (`trunk_digest` records the SHA-256 of `trunk.safetensors`).
Build target `nemochonk_rollback_gpu` and run `build/bin/nemochonk_rollback_gpu "$CKPT" --timing-batch` to time eight simultaneous greedy requests (excluding load, prefill, warm-up, and completion).
Single-request `--timing` also reports `steady_tps`.
For a smoke test after configuring and building `build/`, run `build/bin/nemochonk_kld_long_gpu "$CKPT" --self-test`.
For custom data, repeat `--corpus NAME:PATH` with little-endian `.i32` or whitespace-separated text IDs.

For Qwen 4, pass `--qwen-bin`, `--qwen-ref`, `--qwen-cand`, `--qwen-ids`, and `--qwen-max-kl`.
Install NumPy and supply at least 4,096 comma-separated IDs; the gate requires at least 16 comparable positions.
For other families, pass `--kld-hook 'FAMILY=COMMAND'` (nonzero exit on failure).
Add `--churn-soak` when `tools/kv_churn_soak.py` is present. Keep `summary.json` and `summary.md` with the measurements.
See [Verification checklists](VERIFY.md) for pre-review subsystem checks and [Quick start](QUICKSTART.md) for host setup.
