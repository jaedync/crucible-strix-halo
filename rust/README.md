# Rust crates (Pillar 2)

The Rust side of the unified binary. The crates:

- `crucible-ffi`: safe wrappers over the engine C ABI (`engine/ffi/crucible_c_api.h`). Without features it links
  the CPU fake engine (`engine/ffi/fake_backend.cc`) and the serve-line relay (`engine/ffi/serve_relay.cc`), which
  its build script compiles. `ServeLine` runs the batch-v1 loop of `crucible serve CKPT --streams N ...` in process.
- `crucible-gen`: greedy generation through the C ABI, linked with the real `libcrucible_engine.a`.
- `crucible-chat` (M1): the chat templates, tokenizers and output parsers (originally ported from the retired Python server).
  See `crucible-chat/README.md`.
- `crucible-server` (M2-M3): the unified zero-Python HTTP server and CLI binary (`build/crucible`), loading per-family engine plugins (`libcrucible_qwen4.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`) via `crucible_plugin_v1`.

## Tests on the fake engine

```sh
cd rust
CARGO_TARGET_DIR=~/.cache/pillar2/target cargo test
```

With the C++ side under AddressSanitizer, LeakSanitizer and UndefinedBehaviorSanitizer (it prints
`SANITIZED TESTS PASS` or `SANITIZED TESTS FAIL`):

```sh
CARGO_TARGET_DIR=~/.cache/pillar2/target ./test_sanitized.sh
```

The script runs the test programs with `LD_PRELOAD` set to the gcc `libasan.so`: rustc links with
`-nodefaultlibs`, so the sanitizer runtimes come in as plain libraries and ASan must load first. A failed sanitized
build fails the script.

The serve line of the fake library runs the loop in a child process: `/bin/sh` runs the shell command in
`FAKE_SERVE_COMMAND` with the arguments `serve CKPT ARGS...`. `tests/serve_relay.rs` sets
`FAKE_SERVE_COMMAND="python3 -I tests/fake_batch_engine.py"` and the `FAKE_*` switches of that fake engine.
The real library (`--features engine`) runs the loop in the host process and does not read `FAKE_SERVE_COMMAND`.

## The real engine

Build the CMake targets `crucible_engine`, `crucible_host`, `crucible_constraint` and `crucible_xgr_core` (for
example `-DQWEN4_MODEL_TARGET=ON -DCRUCIBLE_EMBED_RPATH=OFF`), then:

```sh
CRUCIBLE_ENGINE_BUILD_DIR=<cmake build dir> ROCM_PATH=<rocm prefix> \
  CARGO_TARGET_DIR=~/.cache/pillar2/target cargo build --release -p crucible-gen
```

The build script links `libcrucible_engine.a` as a whole archive, so every HIP object and its fat binary registration
stays in the program, and it sets no RPATH: `libamdhip64.so` comes from the system library path at run time.

```sh
crucible-gen CKPT --prompts FILE --n 64 --ctx 4096 --spec 0   # one "ids: ..." line per prompt, as crucible gen
```
