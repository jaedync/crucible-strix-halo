# crucible-gen

Standalone Rust smoke binary for greedy token generation directly over the engine C ABI.
Parent: [rust/README.md](../README.md).
FFI layer: [crucible-ffi](../crucible-ffi/README.md).

## Role and modules

`crucible-gen` depends on `crucible-ffi` with the `engine` feature enabled, so it links statically against `libcrucible_engine.a` and `libamdhip64.so`.
`rust/Cargo.toml` excludes it from `default-members` so offline `cargo test` runs without a ROCm engine build.

| File | Role |
| --- | --- |
| `src/main.rs` | CLI parser, `Engine::load` and `Session` driver, batched or sequential greedy loop, and `ids: ...` output |
| `src/checkpoint_policy.rs` | Inspects `<checkpoint>/config.json` and rejects `--moe-top-k` and `--moe-alpha-norm` on dense checkpoints (`qwen4`, `qwen4_text`, or `num_experts: 0`) |

Generation flags include `--ids a,b,c`, `--prompts FILE`, `--n`, `--ctx`, `--spec`, `--prefill auto|0|R`, and `--batch` (up to 8 prompts).
Diagnostic and routing flags include `--fail-load-first BAD_CKPT`, `--mem` (prints `hipMemGetInfo` readings), `--moe-top-k N`, and `--moe-alpha-norm`.

## Build and run

Build the CMake targets `crucible_engine`, `crucible_host`, `crucible_constraint`, and `crucible_xgr_core` first (see [docs/BUILD.md](../../docs/BUILD.md)).
Then build and run `crucible-gen`:

```sh
CRUCIBLE_ENGINE_BUILD_DIR=<cmake build dir> ROCM_PATH=/opt/rocm \
  cargo build --manifest-path rust/Cargo.toml --release -p crucible-gen

crucible-gen CKPT --prompts FILE --n 64 --ctx 4096 --spec 0
```

See [rust/README.md](../README.md) for workspace conventions and sanitizer runs.
