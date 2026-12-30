//! Integration tests for `crucible_plugin_v1` (`dlopen` loader, fail-closed ABI checks, symbol visibility, and
//! `PluginServeLine` lifecycle against `libcrucible_fake.so`).
#![cfg(all(feature = "static-fake", not(feature = "engine")))]
use crucible_ffi::sys::{self, crucible_plugin_v1_fn, crucible_plugin_v1_t};
use crucible_ffi::{EnginePlugin, PluginServeLine, ServeConfig, Status};
use std::ffi::{c_char, CString};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

const FAKE_PLUGIN_SO: &str = env!("CRUCIBLE_FAKE_PLUGIN_SO");
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn plugin_load_validates_vtable_and_metadata() {
    let plugin = EnginePlugin::load(FAKE_PLUGIN_SO).expect("load libcrucible_fake.so");
    assert_eq!(plugin.family_name(), "fake");
    assert_eq!(plugin.abi_version(), sys::CRUCIBLE_PLUGIN_ABI_VERSION);
    assert!(plugin.build_info().contains("fake"), "build_info={}", plugin.build_info());
    assert_eq!(plugin.path(), Path::new(FAKE_PLUGIN_SO));
}

#[test]
fn hy4flash_host_plugin_shares_explicit_and_default_pools_across_sixteen_lanes() {
    let Some(path) = option_env!("CRUCIBLE_HY4FLASH_HOST_SO") else {
        assert!(!repo_root().join("engine/ffi/hy4flash_backend.cc").exists());
        return;
    };
    let root = repo_root().join("tests/hy4flash");
    let checkpoint = root.to_str().unwrap();
    let start = |args: &[&str], lines: Arc<Mutex<Vec<String>>>| {
        let plugin = EnginePlugin::load(path).unwrap();
        assert_eq!(plugin.family_name(), "hy4flash");
        let cfg = ServeConfig::new(checkpoint, args.iter().copied());
        PluginServeLine::start(plugin, &cfg, move |bytes| {
            lines.lock().unwrap().push(String::from_utf8_lossy(bytes).into_owned());
        })
    };
    let lines = Arc::new(Mutex::new(Vec::new()));
    let mut serve = start(&["--streams", "16", "--ctx", "1048576", "--kv-pool-tokens", "1048576",
        "--kv-pages-per-segment", "256", "--vision", "1", "--fit", "off", "--mtp-window", "0"], lines.clone()).unwrap();
    serve.command(r#"{"op":"ping"}"#).unwrap();
    serve.stop().unwrap();
    let events = lines.lock().unwrap().join("\n");
    assert!(events.contains(r#""arch":"hy4flash""#) && events.contains(r#""pass_rows":128"#), "{events}");
    assert!(events.contains(r#""event":"batch_end","op":"ping""#), "{events}");
    let mut shared = start(&["--streams", "16", "--ctx", "262144"], Default::default()).unwrap();
    shared.command(r#"{"op":"ping"}"#).unwrap();
    shared.stop().unwrap();
    // Even the largest segment geometry addresses only 256 * 1024 pages of 64 tokens.
    let oversized = ["--streams", "16", "--ctx", "262144", "--kv-pool-tokens", "16777217"];
    assert!(start(&oversized, Default::default()).is_err());
}

#[test]
fn plugin_exports_only_crucible_plugin_v1_symbol() {
    let out = Command::new("nm")
        .args(["-D", "--defined-only", "--format=just-symbols", FAKE_PLUGIN_SO])
        .output()
        .expect("run nm -D");
    assert!(out.status.success(), "nm failed: {}", String::from_utf8_lossy(&out.stderr));
    let defined: Vec<&str> = std::str::from_utf8(&out.stdout)
        .unwrap()
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('_'))
        .collect();
    assert_eq!(defined, vec!["crucible_plugin_v1"], "unexpected exported symbols: {defined:?}");
}

#[test]
fn plugin_entry_fails_closed_on_bad_struct_size_and_null() {
    let c_path = CString::new(FAKE_PLUGIN_SO).unwrap();
    // SAFETY: FAKE_PLUGIN_SO is a valid shared library built by build.rs.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    assert!(!handle.is_null(), "dlopen failed");
    // SAFETY: handle is valid; symbol string is NUL-terminated.
    let sym = unsafe { libc::dlsym(handle, sys::CRUCIBLE_PLUGIN_ENTRY_SYMBOL.as_ptr().cast::<c_char>()) };
    assert!(!sym.is_null(), "dlsym failed");
    // SAFETY: symbol matches crucible_plugin_v1_fn.
    let entry: crucible_plugin_v1_fn = unsafe { std::mem::transmute(sym) };

    // NULL pointer -> CRUCIBLE_E_INVALID_ARGUMENT.
    assert_eq!(unsafe { entry(std::ptr::null_mut()) }, sys::CRUCIBLE_E_INVALID_ARGUMENT);

    // Wrong struct_size -> CRUCIBLE_E_ABI without mutating abi_version.
    let exact = std::mem::size_of::<crucible_plugin_v1_t>() as u32;
    for bad in [0u32, 4, exact - 4, exact + 8] {
        let mut table = crucible_plugin_v1_t { struct_size: bad, ..crucible_plugin_v1_t::default() };
        assert_eq!(unsafe { entry(&mut table) }, sys::CRUCIBLE_E_ABI, "bad size {bad}");
        assert_eq!(table.abi_version, 0);
    }

    // Exact struct_size -> CRUCIBLE_OK.
    let mut table = crucible_plugin_v1_t { struct_size: exact, ..crucible_plugin_v1_t::default() };
    assert_eq!(unsafe { entry(&mut table) }, sys::CRUCIBLE_OK);
    assert_eq!(table.abi_version, sys::CRUCIBLE_PLUGIN_ABI_VERSION);

    unsafe {
        libc::dlclose(handle);
    }
}

fn existing_system_non_plugin_so() -> PathBuf {
    for cand in [
        "/usr/lib/libm.so.6",
        "/usr/lib64/libm.so.6",
        "/lib/x86_64-linux-gnu/libm.so.6",
        "/usr/lib/libc.so.6",
        "/lib/x86_64-linux-gnu/libc.so.6",
    ] {
        let p = PathBuf::from(cand);
        if p.is_file() {
            return p;
        }
    }
    panic!("no system ELF shared library found for non-plugin dlopen test");
}

#[test]
fn plugin_load_rejects_empty_bare_missing_or_non_plugin_library() {
    for bad in ["", "libc.so.6", "libcrucible_fake.so"] {
        let err = EnginePlugin::load(bad).err().expect("bare or empty path must fail");
        assert_eq!(err.status, Status::InvalidArgument, "load({bad:?})");
        let err = EnginePlugin::load_resident(bad).err().expect("bare or empty resident path must fail");
        assert_eq!(err.status, Status::InvalidArgument, "load_resident({bad:?})");
    }

    let err = EnginePlugin::load("/nonexistent/libcrucible_missing.so").err().expect("missing must fail");
    assert_eq!(err.status, Status::Engine);

    // A valid ELF shared library at an explicit path without crucible_plugin_v1 must fail closed with Status::Abi.
    let sys_so = existing_system_non_plugin_so();
    let err = EnginePlugin::load(&sys_so).err().expect("non-plugin library must fail");
    assert_eq!(err.status, Status::Abi);
}

#[test]
fn plugin_load_resident_unloads_on_handshake_failure_and_pins_on_success() {
    let dir = std::env::temp_dir().join(format!("crucible-ffi-res-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Copy a non-plugin ELF .so to a fresh path not yet loaded in this process.
    let non_plugin = dir.join("not_a_plugin.so");
    std::fs::copy(existing_system_non_plugin_so(), &non_plugin).unwrap();
    let non_plugin_canon = std::fs::canonicalize(&non_plugin).unwrap();
    let c_non_plugin = CString::new(non_plugin_canon.to_str().unwrap()).unwrap();
    // SAFETY: RTLD_NOLOAD queries whether the shared object is already mapped without loading it.
    let before = unsafe { libc::dlopen(c_non_plugin.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NOLOAD) };
    assert!(before.is_null(), "fresh copy should not be loaded before test");

    let err = EnginePlugin::load_resident(&non_plugin).err().expect("non-plugin resident load must fail");
    assert_eq!(err.status, Status::Abi);

    // Failed handshake must dlclose without pinning RTLD_NODELETE.
    // SAFETY: RTLD_NOLOAD checks whether the rejected library stayed mapped.
    let after = unsafe { libc::dlopen(c_non_plugin.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NOLOAD) };
    if !after.is_null() {
        // SAFETY: release probe reference if test fails.
        unsafe {
            libc::dlclose(after);
        }
    }
    assert!(after.is_null(), "failed load_resident must unload rejected library instead of pinning RTLD_NODELETE");

    // Successful load_resident via a symlinked path must canonicalize, pass handshake, and remain pinned after drop.
    let fake_copy = dir.join("resident_fake_real.so");
    let fake_link = dir.join("resident_fake_link.so");
    std::fs::copy(FAKE_PLUGIN_SO, &fake_copy).unwrap();
    std::os::unix::fs::symlink(&fake_copy, &fake_link).unwrap();
    let fake_canon = std::fs::canonicalize(&fake_copy).unwrap();
    let c_fake = CString::new(fake_canon.to_str().unwrap()).unwrap();
    {
        let plugin = EnginePlugin::load_resident(&fake_link).expect("load_resident through symlink");
        assert_eq!(plugin.family_name(), "fake");
    }
    // SAFETY: RTLD_NOLOAD verifies the promoted resident plugin stays mapped after Arc drop.
    let pinned = unsafe { libc::dlopen(c_fake.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NOLOAD) };
    assert!(!pinned.is_null(), "successful load_resident must pin library with RTLD_NODELETE");
    // SAFETY: release the probe reference added by RTLD_NOLOAD.
    unsafe {
        libc::dlclose(pinned);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn plugin_serve_line_panic_in_sink_is_sticky() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let script = repo_root().join("tests/fake_batch_engine.py");
    let py = std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    let saved_cmd = std::env::var("FAKE_SERVE_COMMAND").ok();
    let saved_ping = std::env::var("FAKE_PING").ok();
    std::env::set_var("FAKE_SERVE_COMMAND", format!("{py} -I {}", script.display()));
    std::env::set_var("FAKE_PING", "1");

    let plugin = EnginePlugin::load(FAKE_PLUGIN_SO).expect("load fake plugin");
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_cb = seen.clone();
    let cfg = ServeConfig::new("fake-ckpt", ["--streams", "1", "--ctx", "512"]);
    let mut serve = PluginServeLine::start(plugin, &cfg, move |bytes| {
        let text = String::from_utf8_lossy(bytes).into_owned();
        seen_cb.lock().unwrap().push(text.clone());
        if text.contains("\"op\": \"ping\"") {
            panic!("plugin sink panic");
        }
    })
    .expect("start PluginServeLine");

    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| serve.command(r#"{"op":"ping"}"#)));
    assert_eq!(caught.expect_err("panic resumes").downcast_ref::<&str>(), Some(&"plugin sink panic"));
    let count_after_panic = seen.lock().unwrap().len();
    serve.command(r#"{"op":"ping"}"#).expect("subsequent command runs without re-invoking panicked sink");
    assert_eq!(seen.lock().unwrap().len(), count_after_panic);
    serve.stop().expect("clean stop");

    match saved_cmd {
        Some(v) => std::env::set_var("FAKE_SERVE_COMMAND", v),
        None => std::env::remove_var("FAKE_SERVE_COMMAND"),
    }
    match saved_ping {
        Some(v) => std::env::set_var("FAKE_PING", v),
        None => std::env::remove_var("FAKE_PING"),
    }
}

#[test]
fn plugin_serve_line_runs_batch_v1_lifecycle() {
    let _lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let script = repo_root().join("tests/fake_batch_engine.py");
    let py = std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
    let saved = std::env::var("FAKE_SERVE_COMMAND").ok();
    std::env::set_var("FAKE_SERVE_COMMAND", format!("{py} {}", script.display()));

    let plugin = EnginePlugin::load(FAKE_PLUGIN_SO).expect("load fake plugin");
    let lines: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let sink_lines = lines.clone();
    let cfg = ServeConfig::new("fake-ckpt", ["--streams", "1", "--ctx", "512"]);
    let mut serve = PluginServeLine::start(plugin, &cfg, move |bytes| {
        sink_lines.lock().unwrap().push(String::from_utf8_lossy(bytes).into_owned());
    })
    .expect("start PluginServeLine");

    assert!(
        lines.lock().unwrap().iter().any(|l| l.contains("\"ready\"") && l.contains("\"event\"")),
        "lines={:?}",
        lines.lock().unwrap()
    );

    serve
        .command(r#"{"op":"open","request_id":1,"request":{"ids":[1,2,3],"max_tokens":2,"spec":0}}"#)
        .expect("open command");
    serve.command(r#"{"op":"prefill","request_id":1}"#).expect("prefill command");
    serve.command(r#"{"op":"step","request_ids":[1]}"#).expect("step command");
    assert!(
        lines.lock().unwrap().iter().any(|l| l.contains("\"done\"") && l.contains("\"event\"")),
        "missing done event: {:?}",
        lines.lock().unwrap()
    );

    serve.stop().expect("clean stop");

    match saved {
        Some(v) => std::env::set_var("FAKE_SERVE_COMMAND", v),
        None => std::env::remove_var("FAKE_SERVE_COMMAND"),
    }
}
