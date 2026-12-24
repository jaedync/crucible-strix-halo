# engine/ffi: charter

Rank 7 (the same rank as `engine.hip`, because the real backend includes it).

## Interface

- `crucible_c_api.h`: the engine C ABI for in-process hosts (the Rust crates in `rust/`). Opaque engine and
  session handles, `int32_t` status codes, a per-thread last error, `struct_size` versioning and synchronous
  event callbacks.
- `crucible_c_api.cc`: the C layer. It checks arguments, the owner thread and reentrancy, tracks the active
  requests (close is idempotent), and maps every exception to a status code.
- `backend.h`: the internal interface under the C layer.
- `engine_ffi.hip`: the real backend. It wraps `BatchSession<Engine>` as the batched serve sets it up. Its serve
  line (`RealServe`) runs the CLI's `BatchedServeLoop` (`engine/serve/batched_serve.h`) with the lines going to the
  host's sink.
- `inkling2_backend.h`, `inkling2_backend.cc`, `inkling2_ffi.hip`: the Inkling 2 Mini (`inkling2_loop`) per-family
  plugin backend (`libcrucible_inkling2.so` on HIP, `libcrucible_inkling2_host.so` on CPU-only hosts), linking
  independently of `engine/engine.hip`.
- `glm5next_backend.h`, `glm5next_backend.cc`, `glm5next_ffi.hip`: the GLM-5.3-Flash (`glm5_next`) per-family
  plugin backend (`libcrucible_glm5next.so` on HIP, `libcrucible_glm5next_host.so` on CPU-only hosts), linking
  independently of `engine/engine.hip`. `glm5next_reserved_frontiers.h` holds the resume points of each slot.
- Serve line (`crucible_serve_start`, `crucible_serve_command`, `crucible_serve_stop`, Pillar 2 M2): the batch-v1
  loop of `crucible serve CKPT --streams N ...` in process. The arguments are the CLI arguments after `serve CKPT`;
  the sink gets the stdout lines of the CLI; start and stop give the CLI's exit status.
- `fake_backend.h`, `fake_backend.cc`: a deterministic CPU fake backend for the C ABI tests and the Rust tests.
- `serve_relay.cc` (fake library only): the serve line relays the loop to a child process. `/bin/sh` runs the shell
  command in `FAKE_SERVE_COMMAND` with the arguments `serve CKPT ARGS...` (for example
  `FAKE_SERVE_COMMAND="python3 tests/fake_batch_engine.py"`). The shell reads the variable, so
  `engine/switches.h` stays the only environment reader of the engine. The product library does not contain it and
  needs no Python.

## Invariants

- No C++ exception leaves an `extern "C"` function.
- Every entry point runs in a `crucible::FatalScope` (`runtime/fatal.h`): `HIP_OK`, a bad switch and a load error
  throw `FatalError` (status E_DEVICE, E_CONFIG or E_ENGINE) in place of `std::exit`; a free records
  a HIP error and completes. The CLI binaries keep the exit.
- A program links exactly one backend: the real one (`libcrucible_engine.a`) or the fake one.
- The real backend changes no kernel: `tools/isa_diff.py same` against the base build shows 0 changed kernels.
- One session per engine load, and one real engine per process. A real serve-line handle counts as that engine.
- The serve line writes the same stdout lines, in the same order, as the CLI. `tests/batch_serve_loop_test.cpp`
  compares the loop with a verbatim copy of the old `BatchedServe` code (`tests/batch_serve_loop_old.h`), byte for
  byte and flush for flush. The CLI keeps its SIGTERM rule of the state disk; an in-process host owns its signals.

## Allowed includes

- Every lower module and the leaves. Only `engine_ffi.hip` includes `engine.hip`.

## Switches

- None. The real backend reads the serve switches through the same calls as the batched serve.

## Lever ledger (closed)

- None. The ABI adds no forward path.
