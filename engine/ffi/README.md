# engine/ffi: charter

Rank 7 (the same rank as `engine.hip`, because `engine_ffi.hip` includes it).
Parent: [engine/README.md](../README.md).

## Interface

- `crucible_c_api.h` and `crucible_c_api.cc`: the engine C ABI for in-process hosts (`rust/`). Provides opaque engine and session handles, `int32_t` status codes, per-thread error strings, `struct_size` versioning, argument and owner-thread checks, and synchronous callbacks.
- `crucible_plugin_v1.h`, `plugin_v1.cc`, and `plugin_v1.map`: the dynamic plugin entry point (`crucible_plugin_v1`). Every per-family plugin library compiles with `-fvisibility=hidden` and exports only `crucible_plugin_v1`.
- `backend.h` and `plugin_batch_serve.h`: internal C++ backend interfaces and the shared batch-v1 serve loop used by standalone family plugins.
- `engine_ffi.hip`: real backend for `flashnext` and `qwen4` (`libcrucible_flashnext.so`, `libcrucible_qwen4.so`). Wraps `BatchSession<Engine>` and runs `BatchedServeLoop` (`engine/serve/batched_serve.h`) into the host line sink.
- Standalone per-family plugin backends (link independently of `engine/engine.hip`):
  - `deepseekv41_backend.{h,cc}`, `deepseekv41_ffi.hip`, `deepseekv41_paged_kv.h`, `deepseekv41_gpu_paged_storage.h`, `deepseekv41_decode_ckpt.h`: DeepSeek-V4.1-Flash HIP and host plugins.
  - `glm5next_backend.{h,cc}`, `glm5next_ffi.hip`, `glm5next_paged_kv.h`, `glm5next_drafting.h`, `glm5next_mtp_state.h`, `glm5next_reserved_frontiers.h`: GLM-5.3-Flash HIP and host plugins (explicit per-slot MTP state, batched `KdaShortConv`, and vision `PassWait`).
  - `hy4flash_backend.{h,cc}`, `hy4flash_ffi.hip`, `hy4flash_paged_kv.h`, `hy4flash_gpu_paged_storage.h`: Hy4.1-flash HIP plugin.
  - `inkling2_backend.{h,cc}`, `inkling2_ffi.hip`: Inkling 2 Mini HIP and host plugins.
  - `muse_glimmer_backend.{h,cc}`, `muse_glimmer_ffi.hip`: Muse-Glimmer-1.5-30B HIP and host plugins.
  - `nemochonk_backend.{h,cc}`, `nemochonk_serve.cc`, `nemochonk_cache.h`, `nemochonk_prompt_fifo.h`, `nemochonk_screen.h`: NemoChonk Nano HIP and host plugins.
- Serve line (`crucible_serve_start`, `crucible_serve_command`, `crucible_serve_stop`): runs the batch-v1 loop in process. Arguments match CLI options after `serve CKPT`; the sink receives protocol lines; start and stop return the CLI exit status.
- `fake_backend.{h,cc}` and `serve_relay.cc` (test library only): deterministic CPU fake backend and subprocess relay (`FAKE_SERVE_COMMAND`, for example `python3 tests/fake_batch_engine.py`) for C ABI and Rust tests. The shell reads `FAKE_SERVE_COMMAND`, so `engine/switches.h` remains the only environment reader in engine code. Release plugins exclude `serve_relay.cc` and require no Python.

## Invariants

- No C++ exception crosses an `extern "C"` function.
- Every entry point runs inside `crucible::FatalScope` (`runtime/fatal.h`): `HIP_OK`, invalid switches, and load errors throw `FatalError` (`E_DEVICE`, `E_CONFIG`, or `E_ENGINE`) instead of calling `std::exit`. Free functions record any HIP error and return. CLI binaries keep `std::exit`.
- Static links pick one backend (`libcrucible_engine.a` or fake). Dynamic hosts load `libcrucible_<family>.so` with `dlopen(..., RTLD_NOW | RTLD_LOCAL)` and resolve `crucible_plugin_v1`.
- `engine_ffi.hip` changes no kernel ISA: `tools/isa_diff.py same` against the base build reports 0 changed kernels.
- One session per engine load, and one real engine per process. A real serve-line handle counts as that engine.
- The `engine_ffi.hip` serve line writes the same protocol lines in the same order as the CLI. `tests/batch_serve_loop_test.cpp` checks it byte for byte against `tests/batch_serve_loop_old.h`. In-process hosts own their own signals.

## Allowed includes

- Every lower-rank module (ranks 0 to 6) and the leaves. Only `engine_ffi.hip` includes `engine.hip`.

## Switches

- None assigned to `ffi` in [engine/switches.h](../switches.h). Backends read serve and family switches through the same helpers as the CLI and engine modules.

## Lever ledger (closed)

- The ABI adds no forward path.
