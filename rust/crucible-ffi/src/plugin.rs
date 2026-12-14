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
        Self::load_with_flags(path.as_ref(), libc::RTLD_NOW | libc::RTLD_LOCAL, true)
    }

    /// Load a plugin with `RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE` (safe for GPU HIP plugins whose runtime registers
    /// process-exit destructors that must remain mapped until exit).
    pub fn load_resident(path: impl AsRef<Path>) -> Result<Arc<EnginePlugin>> {
        Self::load_with_flags(path.as_ref(), libc::RTLD_NOW | libc::RTLD_LOCAL | libc::RTLD_NODELETE, false)
    }

    fn load_with_flags(path: &Path, flags: libc::c_int, close_on_drop: bool) -> Result<Arc<EnginePlugin>> {
        let c_path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, "plugin path holds a NUL byte")
        })?;
        let _guard = DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Clear any stale dlerror state.
        // SAFETY: clearing dlerror while holding DL_LOCK.
        unsafe {
            let _ = libc::dlerror();
        }
        // SAFETY: c_path is a valid NUL-terminated path; flags are standard RTLD_* bits.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), flags) };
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
            Ok(Arc::new(EnginePlugin {
                handle,
                path: path.to_path_buf(),
                family_name,
                build_info,
                vtable,
                close_on_drop,
            }))
        })();

        if init.is_err() && close_on_drop {
            // SAFETY: handle was returned by dlopen above and initialization failed before ownership escaped.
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
        // SAFETY: NULL with cap 0 queries the byte length without writing.
        let len = unsafe { (self.vtable.last_error)(ptr::null_mut(), 0) };
        let mut buf = vec![0u8; len + 1];
        // SAFETY: buf holds len + 1 bytes; the C side writes at most buf.len() bytes including NUL.
        unsafe { (self.vtable.last_error)(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
        buf.truncate(len);
        String::from_utf8_lossy(&buf).into_owned()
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
        let mut state = Box::new(LineState { sink: Box::new(sink), panic: None });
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
        // SAFETY: live handle owned by this thread (`!Send`); line is valid for line.len() bytes.
        let code =
            unsafe { (self.plugin.vtable.serve_command)(raw.as_ptr(), line.as_ptr().cast::<c_char>(), line.len()) };
        if let Some(payload) = self.state.panic.take() {
            panic::resume_unwind(payload);
        }
        self.plugin.check(code)
    }

    /// End the serve loop (flushing disk state if still running) and return its exit status.
    pub fn stop(mut self) -> std::result::Result<(), ServeExit> {
        let (code, exit_status) = self.stop_raw();
        if let Some(payload) = self.state.panic.take() {
            panic::resume_unwind(payload);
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
        // SAFETY: live handle owned by this thread, not inside a sink call.
        let code = unsafe { (self.plugin.vtable.serve_stop)(raw.as_ptr(), &mut exit_status) };
        (code, exit_status)
    }
}

impl Drop for PluginServeLine {
    fn drop(&mut self) {
        // Must stop before `self.plugin` drops (field drop order in Rust is declaration order: `raw`, `state`, `plugin`,
        // AND we explicitly stop here before any field drops).
        let _ = self.stop_raw();
        if let Some(payload) = self.state.panic.take() {
            if !std::thread::panicking() {
                panic::resume_unwind(payload);
            }
        }
    }
}
