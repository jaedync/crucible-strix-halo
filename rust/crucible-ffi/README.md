# crucible-ffi

Safe Rust wrappers over the Crucible engine C ABI (`engine/ffi/crucible_c_api.h`) and dynamic plugin loader (`engine/ffi/crucible_plugin_v1.h`).
Parent: [rust/README.md](../README.md).
C++ ABI charter: [engine/ffi/README.md](../../engine/ffi/README.md).

## Dynamic plugin loader

`src/plugin.rs` provides `EnginePlugin` and `PluginServeLine` to load per-family shared libraries (`libcrucible_<family>.so`) at runtime:

- **Symbol isolation:** Each plugin compiles with `-fvisibility=hidden` and `engine/ffi/plugin_v1.map`, exporting only `crucible_plugin_v1`.
- **Load flags:** Both `EnginePlugin::load` and `EnginePlugin::load_resident` call `dlopen` with `RTLD_NOW | RTLD_LOCAL` first and call `dlclose` if handshake validation fails. After a valid handshake, `EnginePlugin::load_resident` promotes the verified handle with `RTLD_NOLOAD | RTLD_NODELETE` so HIP exit destructors stay mapped until process exit.
- **Fail-closed handshake:** Validation checks `struct_size`, `CRUCIBLE_PLUGIN_ABI_VERSION`, `CRUCIBLE_ABI_VERSION`, non-null `family_name` and `build_info`, and every required vtable function pointer.
- **Thread affinity:** `EnginePlugin` is `Send + Sync`. `PluginServeLine` is `!Send` so one dedicated thread owns the HIP device state and runs the `batch-v1` serve loop.

## Static wrappers and build script

`src/lib.rs` and `src/sys.rs` expose `Engine`, `Session`, `ServeLine`, typed `Status` and `Error` values, and raw C bindings.
`build.rs` selects one of three Cargo build modes:

| Mode | Cargo feature | Linked C++ artifacts |
| --- | --- | --- |
| Plugin-only | `default-features = false` | None; `crucible-server` loads plugins only via `dlopen` with no `libstdc++` link |
| CPU fake and host plugins | `static-fake` (default) | Builds `libcrucible_engine_fake.a`, `libcrucible_fake.so`, host test plugins (`inkling2`, `glm5next`, `glm5next_fixture`, `deepseekv41`, and `hy4flash`), and vendored XGrammar via `python3 -I tools/vendor_patch.py` |
| Real engine archive | `engine` | Links `libcrucible_engine.a` (`+whole-archive`), `libcrucible_constraint.a`, `libcrucible_xgr_core.a`, `libcrucible_host.a` from `CRUCIBLE_ENGINE_BUILD_DIR`, and `libamdhip64.so` from `ROCM_PATH` with no RPATH |

Set `CRUCIBLE_FFI_SANITIZE=1` to compile the C++ fake library and host plugins with ASan and UBSan (`rust/test_sanitized.sh` also enables LeakSanitizer).

## Tests and references

`tests/` verifies C struct layout (`layout_probe.c`), ABI status handling (`fake_abi.rs`, `fake_fatal.rs`), dynamic plugin loading (`plugin_v1.rs`), and child-process serve relay (`serve_relay.rs`).
`tests/glm5next_fixture.cc` provides the GLM 5.3 host fixture plugin.

```sh
cargo test --manifest-path rust/Cargo.toml -p crucible-ffi
```

See [rust/README.md](../README.md), [crucible-server](../crucible-server/README.md), and [crucible-gen](../crucible-gen/README.md).
