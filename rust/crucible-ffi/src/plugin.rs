//! Dynamic per-family engine plugin loader (`dlopen` + `crucible_plugin_v1` vtable) and `PluginServeLine`.
//!
//! Each engine family (`libcrucible_qwen4.so`, `libcrucible_flashnext.so`, `libcrucible_glm5next.so`, `libcrucible_inkling2.so`, `libcrucible_deepseekv41.so`, `libcrucible_fake.so`, ...) exports ONLY
//! `crucible_plugin_v1` via `-fvisibility=hidden` and `plugin_v1.map`. The unified `crucible` executable loads the
//! required family library at runtime with `RTLD_NOW | RTLD_LOCAL` and runs its batch-v1 serve loop through
//! [`PluginServeLine`].
use crate::sys::{
    self, crucible_abi_version_fn, crucible_last_error_fn, crucible_plugin_v1_fn, crucible_plugin_v1_t,
    crucible_serve_command_fn, crucible_serve_start_fn, crucible_serve_stop_fn,
};
use crate::{on_line, struct_size, Error, LineState, Result, ServeConfig, ServeExit, Status};
use std::ffi::{c_char, c_void, CStr, CString};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::panic;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

/// Serialize dlopen/dlerror/dlsym calls because `dlerror()` uses process-global error state on some libc builds.
static DL_LOCK: Mutex<()> = Mutex::new(());

/// Validated function table extracted from a loaded `crucible_plugin_v1` shared library.
#[derive(Clone, Copy)]
struct PluginVtable {
    abi_version: u32,
    c_abi_version: crucible_abi_version_fn,
    last_error: crucible_last_error_fn,
    serve_start: crucible_serve_start_fn,
    serve_command: crucible_serve_command_fn,
    serve_stop: crucible_serve_stop_fn,
}

/// A loaded per-family engine plugin (`libcrucible_<family>.so`).
///
/// The shared library remains resident while any `Arc<EnginePlugin>` (including active [`PluginServeLine`] handles)
/// is alive. Dropping the final `Arc` calls `dlclose` unless loaded with `RTLD_NODELETE`.
pub struct EnginePlugin {
    handle: *mut c_void,
    path: PathBuf,
    family_name: String,
    build_info: String,
    vtable: PluginVtable,
    close_on_drop: bool,
}

// SAFETY: `dlopen` handles and validated static C function pointers / static C strings are immutable after load and
// safe to share across threads; thread affinity of individual engine/serve handles is enforced by `!Send` on
// `PluginServeLine`.
unsafe impl Send for EnginePlugin {}
unsafe impl Sync for EnginePlugin {}

fn dl_error_text() -> String {
    // SAFETY: called while holding DL_LOCK right after a failed dlopen/dlsym call.
    let ptr = unsafe { libc::dlerror() };
    if ptr.is_null() {
        return "unknown dynamic loader error".into();
    }
    // SAFETY: dlerror returns a NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

fn cstr_owned(ptr: *const c_char, field: &str) -> Result<String> {
    if ptr.is_null() {
        return Err(Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, &format!("plugin v1: null {field}")));
    }
    // SAFETY: plugin_v1 contract guarantees static NUL-terminated UTF-8 strings for the lifetime of the library.
    Ok(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
}

impl EnginePlugin {
    /// Load a plugin shared library with `RTLD_NOW | RTLD_LOCAL` and validate its `crucible_plugin_v1` vtable.
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<EnginePlugin>> {
        Self::load_inner(path.as_ref(), false)
    }

    /// Load a plugin with `RTLD_NOW | RTLD_LOCAL`, validate its `crucible_plugin_v1` handshake, and promote it to
    /// `RTLD_NODELETE` after validation (safe for GPU HIP plugins whose runtime registers process-exit destructors
    /// while ensuring invalid shared libraries are always unloaded via `dlclose`).
    pub fn load_resident(path: impl AsRef<Path>) -> Result<Arc<EnginePlugin>> {
        Self::load_inner(path.as_ref(), true)
    }

    fn load_inner(path: &Path, resident: bool) -> Result<Arc<EnginePlugin>> {
        let raw_bytes = path.as_os_str().as_bytes();
        if raw_bytes.is_empty() || !raw_bytes.contains(&b'/') {
            return Err(Error::local(
                Status::InvalidArgument,
                sys::CRUCIBLE_E_INVALID_ARGUMENT,
                "plugin path must be a non-empty path containing '/'",
            ));
        }
        if raw_bytes.contains(&0) {
            return Err(Error::local(
                Status::InvalidArgument,
                sys::CRUCIBLE_E_INVALID_ARGUMENT,
                "plugin path holds a NUL byte",
            ));
        }
        let canon = std::fs::canonicalize(path).map_err(|err| {
            Error::local(Status::Engine, sys::CRUCIBLE_E_ENGINE, &format!("cannot load plugin {}: {err}", path.display()))
        })?;
        let c_path = CString::new(canon.as_os_str().as_bytes()).map_err(|_| {
            Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, "plugin path holds a NUL byte")
        })?;
        let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Clear any stale dlerror state.
        // SAFETY: clearing dlerror while holding DL_LOCK.
        unsafe {
            let _ = libc::dlerror();
        }
        // SAFETY: c_path is a canonical NUL-terminated path; open without RTLD_NODELETE until handshake succeeds.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let detail = dl_error_text();
            return Err(Error::local(
                Status::Engine,
                sys::CRUCIBLE_E_ENGINE,
                &format!("cannot load plugin {}: {detail}", path.display()),
            ));
        }

        let init = (|| -> Result<Arc<EnginePlugin>> {
            // SAFETY: CRUCIBLE_PLUGIN_ENTRY_SYMBOL is NUL-terminated; handle is valid.
            let sym = unsafe { libc::dlsym(handle, sys::CRUCIBLE_PLUGIN_ENTRY_SYMBOL.as_ptr().cast::<c_char>()) };
            if sym.is_null() {
                let detail = dl_error_text();
                return Err(Error::local(
                    Status::Abi,
                    sys::CRUCIBLE_E_ABI,
                    &format!("plugin {} does not export crucible_plugin_v1: {detail}", path.display()),
                ));
            }
            // SAFETY: symbol matches the C entry point signature in crucible_plugin_v1.h.
            let entry: crucible_plugin_v1_fn = unsafe { std::mem::transmute(sym) };
            let mut raw = crucible_plugin_v1_t {
                struct_size: struct_size::<crucible_plugin_v1_t>(),
                ..crucible_plugin_v1_t::default()
            };
            // SAFETY: raw has struct_size set to sizeof(crucible_plugin_v1_t) and lives for the call.
            let rc = unsafe { entry(&mut raw) };
            if rc != sys::CRUCIBLE_OK {
                return Err(Error::local(
                    Status::from_code(rc),
                    rc,
                    &format!("plugin {} rejected v1 handshake (status {rc})", path.display()),
                ));
            }
            if raw.struct_size != struct_size::<crucible_plugin_v1_t>()
                || raw.abi_version != sys::CRUCIBLE_PLUGIN_ABI_VERSION
            {
                return Err(Error::local(
                    Status::Abi,
                    sys::CRUCIBLE_E_ABI,
                    &format!(
                        "plugin {} ABI mismatch (got version {}, size {})",
                        path.display(),
                        raw.abi_version,
                        raw.struct_size
                    ),
                ));
            }
            let family_name = cstr_owned(raw.family_name, "family_name")?;
            let build_info = cstr_owned(raw.build_info, "build_info")?;
            let req = |name: &str| Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, &format!("plugin v1: null {name}"));
            let _ = raw.engine_load.ok_or_else(|| req("engine_load"))?;
            let _ = raw.engine_get_info.ok_or_else(|| req("engine_get_info"))?;
            let _ = raw.engine_free.ok_or_else(|| req("engine_free"))?;
            let _ = raw.session_create.ok_or_else(|| req("session_create"))?;
            let _ = raw.session_get_info.ok_or_else(|| req("session_get_info"))?;
            let _ = raw.session_free.ok_or_else(|| req("session_free"))?;
            let vtable = PluginVtable {
                abi_version: raw.abi_version,
                c_abi_version: raw.c_abi_version.ok_or_else(|| req("c_abi_version"))?,
                last_error: raw.last_error.ok_or_else(|| req("last_error"))?,
                serve_start: raw.serve_start.ok_or_else(|| req("serve_start"))?,
                serve_command: raw.serve_command.ok_or_else(|| req("serve_command"))?,
                serve_stop: raw.serve_stop.ok_or_else(|| req("serve_stop"))?,
            };
            // SAFETY: c_abi_version is a pure getter with no side effects.
            let c_abi = unsafe { (vtable.c_abi_version)() };
            if c_abi != sys::CRUCIBLE_ABI_VERSION {
                return Err(Error::local(
                    Status::Abi,
                    sys::CRUCIBLE_E_ABI,
                    &format!("plugin {} C ABI version {c_abi} != {}", path.display(), sys::CRUCIBLE_ABI_VERSION),
                ));
            }
            if resident {
                // SAFETY: clearing dlerror while holding DL_LOCK.
                unsafe {
                    let _ = libc::dlerror();
                }
                // SAFETY: `c_path` is the canonical path loaded into `handle`; promote that exact object to resident.
                let pin = unsafe {
                    libc::dlopen(
                        c_path.as_ptr(),
                        libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NOLOAD | libc::RTLD_NODELETE,
                    )
                };
                if pin.is_null() || pin != handle {
                    let detail = if pin.is_null() {
                        dl_error_text()
                    } else {
                        // SAFETY: `pin` is a distinct handle opened by `dlopen(..., RTLD_NOLOAD)`; release its ref.
                        unsafe {
                            libc::dlclose(pin);
                        }
                        "resident promotion returned a different handle".into()
                    };
                    return Err(Error::local(
                        Status::Engine,
                        sys::CRUCIBLE_E_ENGINE,
                        &format!("cannot pin resident plugin {}: {detail}", path.display()),
                    ));
                }
                // SAFETY: `pin == handle` incremented the refcount; release that extra ref while keeping RTLD_NODELETE.
                unsafe {
                    libc::dlclose(pin);
                }
            }
            Ok(Arc::new(EnginePlugin {
                handle,
                path: path.to_path_buf(),
                family_name,
                build_info,
                vtable,
                close_on_drop: !resident,
            }))
        })();

        if init.is_err() {
            // SAFETY: handle was opened without RTLD_NODELETE and initialization failed before ownership escaped.
            unsafe {
                libc::dlclose(handle);
            }
        }
        init
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    pub fn build_info(&self) -> &str {
        &self.build_info
    }

    pub fn abi_version(&self) -> u32 {
        self.vtable.abi_version
    }

    /// This thread's last error message recorded by this plugin's C ABI layer.
    pub fn last_error(&self) -> String {
        crate::read_last_error(self.vtable.last_error)
    }

    fn check(&self, code: i32) -> Result<()> {
        if code == sys::CRUCIBLE_OK {
            Ok(())
        } else {
            Err(Error { status: Status::from_code(code), code, message: self.last_error() })
        }
    }
}

impl Drop for EnginePlugin {
    fn drop(&mut self) {
        if self.close_on_drop && !self.handle.is_null() {
            let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: handle belongs solely to this EnginePlugin and no PluginServeLine remains alive.
            unsafe {
                libc::dlclose(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Safe, `!Send` in-process batch-v1 serve loop running inside a dynamically loaded [`EnginePlugin`].
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<crucible_ffi::PluginServeLine>();
/// ```
pub struct PluginServeLine {
    raw: Option<NonNull<sys::crucible_serve_t>>,
    state: Box<LineState>,
    plugin: Arc<EnginePlugin>,
    _not_send: PhantomData<*mut ()>,
}

impl PluginServeLine {
    /// Start the batch-v1 serve loop inside `plugin`.
    pub fn start(
        plugin: Arc<EnginePlugin>,
        config: &ServeConfig,
        sink: impl FnMut(&[u8]) + 'static,
    ) -> std::result::Result<PluginServeLine, ServeExit> {
        let bad = |message: &str| ServeExit {
            error: Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, message),
            exit_status: 2,
        };
        let checkpoint =
            CString::new(config.checkpoint.as_str()).map_err(|_| bad("checkpoint path holds a NUL byte"))?;
        let args = config
            .args
            .iter()
            .map(|arg| CString::new(arg.as_str()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| bad("an argument holds a NUL byte"))?;
        let pointers: Vec<*const c_char> = args.iter().map(|arg| arg.as_ptr()).collect();
        let cfg = sys::crucible_serve_cfg_t {
            struct_size: struct_size::<sys::crucible_serve_cfg_t>(),
            checkpoint: checkpoint.as_ptr(),
            args: if pointers.is_empty() { ptr::null() } else { pointers.as_ptr() },
            n_args: pointers.len(),
        };
        let mut state = LineState::new(sink);
        let user_data = (&mut *state as *mut LineState).cast::<c_void>();
        let mut raw = ptr::null_mut();
        let mut exit_status = 0;
        // SAFETY: cfg, checkpoint, args, and pointers live across the call; state is boxed and owned together with raw;
        // plugin stays loaded via Arc<EnginePlugin> until after raw is stopped.
        let code = unsafe { (plugin.vtable.serve_start)(&cfg, Some(on_line), user_data, &mut raw, &mut exit_status) };
        let error = plugin.check(code).err();
        let mut serve = PluginServeLine { raw: NonNull::new(raw), state, plugin, _not_send: PhantomData };
        if let Some(payload) = serve.state.panic.take() {
            drop(serve);
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = serve.state.abi_error {
            drop(serve);
            return Err(ServeExit {
                error: Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err),
                exit_status: if exit_status != 0 { exit_status } else { 1 },
            });
        }
        if let Some(error) = error {
            return Err(ServeExit { error, exit_status });
        }
        if serve.raw.is_none() {
            return Err(ServeExit {
                error: Error::local(Status::Unknown, sys::CRUCIBLE_E_UNKNOWN, "serve start returned OK and no handle"),
                exit_status: 1,
            });
        }
        Ok(serve)
    }

    /// Send one batch-v1 command line (no trailing newline).
    pub fn command(&mut self, line: impl AsRef<[u8]>) -> Result<()> {
        let line = line.as_ref();
        let Some(raw) = self.raw else {
            return Err(Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, "the loop is stopped"));
        };
        let ptr = if line.is_empty() { ptr::null() } else { line.as_ptr().cast::<c_char>() };
        // SAFETY: live handle owned by this thread (`!Send`); line is valid for line.len() bytes (or NULL when empty).
        let code = unsafe { (self.plugin.vtable.serve_command)(raw.as_ptr(), ptr, line.len()) };
        if let Some(payload) = self.state.panic.take() {
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = self.state.abi_error {
            return Err(Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err));
        }
        self.plugin.check(code)
    }

    /// End the serve loop (flushing disk state if still running) and return its exit status.
    pub fn stop(mut self) -> std::result::Result<(), ServeExit> {
        let (code, exit_status) = self.stop_raw();
        if let Some(payload) = self.state.panic.take() {
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = self.state.abi_error {
            return Err(ServeExit {
                error: Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err),
                exit_status: if exit_status != 0 { exit_status } else { 1 },
            });
        }
        match self.plugin.check(code) {
            Ok(()) if exit_status == 0 => Ok(()),
            Ok(()) => Err(ServeExit {
                error: Error::local(
                    Status::Unknown,
                    sys::CRUCIBLE_E_UNKNOWN,
                    "serve stop returned OK and an exit status",
                ),
                exit_status,
            }),
            Err(error) => Err(ServeExit { error, exit_status }),
        }
    }

    fn stop_raw(&mut self) -> (i32, i32) {
        let Some(raw) = self.raw.take() else { return (sys::CRUCIBLE_OK, 0) };
        let mut exit_status = 0;
        // SAFETY: live handle; if C refuses to free it (reentrant or wrong thread), restore `self.raw` so `Drop`
        // preserves `LineState` and `EnginePlugin` instead of freeing them while the C handle stays alive.
        let code = unsafe { (self.plugin.vtable.serve_stop)(raw.as_ptr(), &mut exit_status) };
        if code == sys::CRUCIBLE_E_REENTRANT || code == sys::CRUCIBLE_E_WRONG_THREAD {
            self.raw = Some(raw);
        }
        (code, exit_status)
    }
}

impl Drop for PluginServeLine {
    fn drop(&mut self) {
        // Must stop before `self.plugin` drops (field drop order in Rust is declaration order: `raw`, `state`, `plugin`,
        // AND we explicitly stop here before any field drops).
        let _ = self.stop_raw();
        if self.raw.is_some() {
            // The C handle was not freed (reentrant or wrong thread); keep the live `LineState` muted and allocated
            // and keep the plugin library pinned so the live C code never hits freed memory or an unmapped `.so`.
            self.state.panicked = true;
            let live = std::mem::replace(&mut self.state, Box::new(LineState::noop()));
            std::mem::forget(live);
            std::mem::forget(Arc::clone(&self.plugin));
        }
        if let Some(payload) = self.state.panic.take() {
            if !std::thread::panicking() {
                panic::resume_unwind(payload);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};

    static STOP_CODE: AtomicI32 = AtomicI32::new(sys::CRUCIBLE_OK);
    static SAW_NULL_CMD: AtomicBool = AtomicBool::new(false);
    static INJECT_BAD_LINE_IN_START: AtomicBool = AtomicBool::new(false);
    static INJECT_BAD_LINE_IN_CMD: AtomicBool = AtomicBool::new(false);
    static INJECT_BAD_LINE_IN_STOP: AtomicBool = AtomicBool::new(false);
    static MOCK_LOCK: Mutex<()> = Mutex::new(());

    struct MockServe {
        sink: sys::crucible_line_cb,
        ud: *mut c_void,
    }

    unsafe extern "C" fn mock_abi_version() -> u32 {
        sys::CRUCIBLE_ABI_VERSION
    }
    unsafe extern "C" fn mock_last_error(buf: *mut c_char, cap: usize) -> usize {
        let msg = b"mock error";
        if !buf.is_null() && cap > 0 {
            let n = msg.len().min(cap - 1);
            // SAFETY: caller allocated `cap` bytes at `buf`.
            unsafe {
                ptr::copy_nonoverlapping(msg.as_ptr(), buf.cast::<u8>(), n);
                *buf.add(n) = 0;
            }
        }
        msg.len()
    }
    unsafe extern "C" fn mock_serve_start(
        _cfg: *const sys::crucible_serve_cfg_t,
        sink: sys::crucible_line_cb,
        ud: *mut c_void,
        out: *mut *mut sys::crucible_serve_t,
        exit_status: *mut i32,
    ) -> i32 {
        if INJECT_BAD_LINE_IN_START.load(Ordering::SeqCst) {
            if let Some(cb) = sink {
                // SAFETY: testing on_line's NULL+nonzero guard during start.
                unsafe { cb(ptr::null(), 4, ud) };
            }
        }
        let boxed = Box::new(MockServe { sink, ud });
        // SAFETY: `out` and `exit_status` are valid out pointers from PluginServeLine::start.
        unsafe {
            *out = Box::into_raw(boxed).cast::<sys::crucible_serve_t>();
            if !exit_status.is_null() {
                *exit_status = 0;
            }
        }
        sys::CRUCIBLE_OK
    }
    unsafe extern "C" fn mock_serve_command(serve: *mut sys::crucible_serve_t, line: *const c_char, len: usize) -> i32 {
        if len == 0 && line.is_null() {
            SAW_NULL_CMD.store(true, Ordering::SeqCst);
        }
        if INJECT_BAD_LINE_IN_CMD.load(Ordering::SeqCst) {
            // SAFETY: `serve` is a live `MockServe` created by `mock_serve_start`.
            let ms = unsafe { &*serve.cast::<MockServe>() };
            if let Some(cb) = ms.sink {
                // SAFETY: testing on_line's NULL+nonzero guard during command.
                unsafe { cb(ptr::null(), 3, ms.ud) };
            }
        }
        sys::CRUCIBLE_OK
    }
    unsafe extern "C" fn mock_serve_stop(serve: *mut sys::crucible_serve_t, exit_status: *mut i32) -> i32 {
        let code = STOP_CODE.load(Ordering::SeqCst);
        if code == sys::CRUCIBLE_E_REENTRANT || code == sys::CRUCIBLE_E_WRONG_THREAD {
            return code;
        }
        if INJECT_BAD_LINE_IN_STOP.load(Ordering::SeqCst) {
            // SAFETY: `serve` is a live `MockServe`.
            let ms = unsafe { &*serve.cast::<MockServe>() };
            if let Some(cb) = ms.sink {
                // SAFETY: testing on_line's NULL+nonzero guard during stop.
                unsafe { cb(ptr::null(), 2, ms.ud) };
            }
        }
        // SAFETY: `serve` was created by `Box::into_raw` in `mock_serve_start`.
        unsafe {
            drop(Box::from_raw(serve.cast::<MockServe>()));
            if !exit_status.is_null() {
                *exit_status = 0;
            }
        }
        code
    }

    fn mock_plugin() -> Arc<EnginePlugin> {
        Arc::new(EnginePlugin {
            handle: ptr::null_mut(),
            path: PathBuf::from("/mock/plugin.so"),
            family_name: "mock".into(),
            build_info: "mock".into(),
            vtable: PluginVtable {
                abi_version: sys::CRUCIBLE_PLUGIN_ABI_VERSION,
                c_abi_version: mock_abi_version,
                last_error: mock_last_error,
                serve_start: mock_serve_start,
                serve_command: mock_serve_command,
                serve_stop: mock_serve_stop,
            },
            close_on_drop: false,
        })
    }

    #[test]
    fn plugin_serve_line_passes_null_for_empty_command_and_propagates_abi_errors() {
        let _lock = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        STOP_CODE.store(sys::CRUCIBLE_OK, Ordering::SeqCst);
        SAW_NULL_CMD.store(false, Ordering::SeqCst);
        INJECT_BAD_LINE_IN_START.store(false, Ordering::SeqCst);
        INJECT_BAD_LINE_IN_CMD.store(false, Ordering::SeqCst);
        INJECT_BAD_LINE_IN_STOP.store(false, Ordering::SeqCst);

        let cfg = ServeConfig::new("/ckpt", ["--streams", "1"]);

        // Empty command passes NULL pointer.
        let mut serve = PluginServeLine::start(mock_plugin(), &cfg, |_| {}).unwrap();
        serve.command("").unwrap();
        assert!(SAW_NULL_CMD.load(Ordering::SeqCst), "empty command must pass ptr::null()");
        serve.stop().unwrap();

        // ABI error during start stops the started handle and returns Status::Abi.
        INJECT_BAD_LINE_IN_START.store(true, Ordering::SeqCst);
        let err = PluginServeLine::start(mock_plugin(), &cfg, |_| {}).err().expect("must fail");
        assert_eq!(err.error.status, Status::Abi);
        INJECT_BAD_LINE_IN_START.store(false, Ordering::SeqCst);

        // ABI error during command returns Status::Abi.
        let mut serve = PluginServeLine::start(mock_plugin(), &cfg, |_| {}).unwrap();
        INJECT_BAD_LINE_IN_CMD.store(true, Ordering::SeqCst);
        let err = serve.command("x").unwrap_err();
        assert_eq!(err.status, Status::Abi);
        INJECT_BAD_LINE_IN_CMD.store(false, Ordering::SeqCst);
        let stop_err = serve.stop().unwrap_err();
        assert_eq!(stop_err.error.status, Status::Abi);

        // ABI error during stop returns Status::Abi.
        let serve = PluginServeLine::start(mock_plugin(), &cfg, |_| {}).unwrap();
        INJECT_BAD_LINE_IN_STOP.store(true, Ordering::SeqCst);
        let err = serve.stop().unwrap_err();
        assert_eq!(err.error.status, Status::Abi);
        INJECT_BAD_LINE_IN_STOP.store(false, Ordering::SeqCst);
    }

    #[test]
    fn plugin_serve_line_stop_raw_and_drop_retain_state_and_plugin_on_reentrant_or_wrong_thread() {
        let _lock = MOCK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        INJECT_BAD_LINE_IN_START.store(false, Ordering::SeqCst);
        INJECT_BAD_LINE_IN_CMD.store(false, Ordering::SeqCst);
        INJECT_BAD_LINE_IN_STOP.store(false, Ordering::SeqCst);

        for (code, want_status) in [
            (sys::CRUCIBLE_E_REENTRANT, Status::Reentrant),
            (sys::CRUCIBLE_E_WRONG_THREAD, Status::WrongThread),
        ] {
            STOP_CODE.store(code, Ordering::SeqCst);
            let plugin = mock_plugin();
            let calls = Arc::new(AtomicUsize::new(0));
            let calls_cb = calls.clone();
            let cfg = ServeConfig::new("/ckpt", ["--streams", "1"]);
            let serve = PluginServeLine::start(plugin.clone(), &cfg, move |_| {
                calls_cb.fetch_add(1, Ordering::SeqCst);
            })
            .unwrap();
            let raw_ptr = serve.raw.unwrap().as_ptr();
            let state_ptr: *mut LineState = &*serve.state as *const LineState as *mut LineState;
            assert_eq!(Arc::strong_count(&plugin), 2);

            let err = serve.stop().unwrap_err();
            assert_eq!(err.error.status, want_status);

            // Drop must keep both the Arc<EnginePlugin> and the live muted LineState alive.
            assert_eq!(Arc::strong_count(&plugin), 2, "Drop must pin Arc<EnginePlugin> on {want_status:?}");
            // SAFETY: Drop intentionally forgot `state_ptr` instead of freeing it.
            assert!(unsafe { (*state_ptr).panicked });
            let sample = b"{}\0";
            // SAFETY: `state_ptr` remains allocated and valid; panicked state makes on_line a no-op.
            unsafe {
                on_line(sample.as_ptr().cast::<c_char>(), 2, state_ptr.cast::<c_void>());
            }
            assert_eq!(calls.load(Ordering::SeqCst), 0);

            // Reclaim intentionally forgotten test resources so LeakSanitizer reports zero leaks.
            // SAFETY: matching the intentional mem::forget in Drop and Box::into_raw in mock_serve_start.
            unsafe {
                drop(Box::from_raw(raw_ptr.cast::<MockServe>()));
                drop(Box::from_raw(state_ptr));
                Arc::decrement_strong_count(Arc::as_ptr(&plugin));
            }
            assert_eq!(Arc::strong_count(&plugin), 1);
        }
        STOP_CODE.store(sys::CRUCIBLE_OK, Ordering::SeqCst);
    }
}
