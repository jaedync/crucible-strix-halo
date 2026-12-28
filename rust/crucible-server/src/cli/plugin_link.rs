//! Per-family engine plugin discovery (`libcrucible_<family>.so`) and in-process [`PluginServeLineLink`] implementing
//! [`EngineLink`] over `crucible_ffi::PluginServeLine`.
use super::family::{detect_family, unique_engine_binaries};
use crate::sched::backend::{Environ, Shared, SERVICE_ENV_NAMES};
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::lines::LineSink;
use crate::sched::link::{parse_event_line, EngineLink, LinkObserver, ENGINE_EVENTS, ENGINE_STOPPED, INVALID_EVENT};
use crate::sched::sync::{lock, BoundedQueue, Event};
use crucible_chat::Value;
use crucible_ffi::{EnginePlugin, PluginServeLine, ServeConfig, Status};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Owner threads that started and that no caller has joined. Each one can still be inside a plugin call.
static UNJOINED_OWNER_THREADS: AtomicUsize = AtomicUsize::new(0);

/// A plugin owner thread. Only `join` proves that the thread left the plugin, so a dropped handle stays counted.
struct OwnerThread(JoinHandle<()>);

impl OwnerThread {
    fn spawn(body: impl FnOnce() + Send + 'static) -> std::io::Result<OwnerThread> {
        UNJOINED_OWNER_THREADS.fetch_add(1, Ordering::SeqCst);
        let spawned = std::thread::Builder::new().name("plugin-serve-line".into()).spawn(body);
        if spawned.is_err() {
            UNJOINED_OWNER_THREADS.fetch_sub(1, Ordering::SeqCst);
        }
        spawned.map(OwnerThread)
    }

    /// Wait for the thread to end. `OwnerDropGuard` has already reported a panic in it.
    fn join(self) {
        let _ = self.0.join();
        UNJOINED_OWNER_THREADS.fetch_sub(1, Ordering::SeqCst);
    }
}

/// The last step before the server executables call `std::process::exit`: returns `code` when each owner thread has
/// ended, and otherwise ends the process here.
///
/// `std::process::exit` runs the C and C++ finalizers, which unregister the HIP kernels of each loaded plugin. An
/// owner thread that is still inside a pass then launches kernels that no longer exist, and the process ends with a
/// signal (#431). `_exit` skips the finalizers and keeps the exit status. The kernel driver releases the GPU memory.
pub fn exit_now_if_pass_runs(code: i32) -> i32 {
    if UNJOINED_OWNER_THREADS.load(Ordering::SeqCst) == 0 {
        return code;
    }
    // eprintln! panics when stderr is a closed pipe, and the panic would run the finalizers.
    crate::conn::stderr_write(&format!(
        "crucible: an engine pass is still running; the server exits without library cleanup (status {code})\n"
    ));
    // SAFETY: `_exit` takes no pointers and does not return.
    unsafe { libc::_exit(code) }
}

/// Map a checkpoint folder's detected model family to its canonical plugin family name.
pub fn checkpoint_family(checkpoint: &Path) -> &'static str {
    detect_family(checkpoint).caps().plugin_name
}

/// True when `executable`'s filename is a `.so` shared library (explicit plugin selection).
pub fn is_plugin_path(executable: &str) -> bool {
    let Some(name) = Path::new(executable).file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".so") || lower.contains(".so.")
}

/// True ONLY when `executable` matches one of `cli::run::hy4_start`'s exact default build-tree paths under `repo_root`
/// (so an explicit `--engine /other/worktree/build/engine/crucible-qwen4` is never silently replaced by a plugin).
pub fn is_default_engine_target(executable: &str, repo_root: &Path) -> bool {
    let target = Path::new(executable);
    let build = repo_root.join("build/engine");
    unique_engine_binaries().into_iter().any(|name| target == build.join(name))
}

fn is_valid_plugin_family(family: &str) -> bool {
    !family.is_empty() && family.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_trusted_plugin_file(path: &Path, euid: u32, egid: u32) -> bool {
    use std::os::unix::fs::MetadataExt;
    std::fs::symlink_metadata(path).is_ok_and(|m| {
        !m.file_type().is_symlink()
            && m.file_type().is_file()
            && super::rocm_setup::trusted_runtime_meta(m.uid(), m.gid(), m.mode(), euid, egid)
    })
}

/// Search plugin directories for `libcrucible_<family>.so` in priority order:
/// 1. `$CRUCIBLE_PLUGIN_DIR`
/// 2. `<exe_dir>/../lib/crucible/`
/// 3. `<exe_dir>/lib/`
/// 4. `<exe_dir>/`
///
/// Rejects invalid family names and skips untrusted directories, symlinks, and world- or foreign-group-writable files.
pub fn find_plugin(family: &str, plugin_dir_env: Option<&str>, exe_path: Option<&Path>) -> Option<PathBuf> {
    if !is_valid_plugin_family(family) {
        return None;
    }
    let (euid, egid) = super::rocm_setup::effective_ids();
    let filename = format!("libcrucible_{family}.so");
    if let Some(dir) = plugin_dir_env.filter(|s| !s.is_empty()) {
        let dir_path = Path::new(dir);
        if super::rocm_setup::is_trusted_runtime_dir(dir_path, euid, egid) {
            let candidate = dir_path.join(&filename);
            if is_trusted_plugin_file(&candidate, euid, egid) {
                return Some(candidate);
            }
        }
    }
    if let Some(exe_dir) = exe_path.and_then(Path::parent) {
        let mut dirs: Vec<PathBuf> = Vec::with_capacity(3);
        if let Some(parent) = exe_dir.parent() {
            dirs.push(parent.join("lib/crucible"));
        }
        dirs.push(exe_dir.join("lib"));
        dirs.push(exe_dir.to_path_buf());
        for dir in dirs {
            if !super::rocm_setup::is_trusted_runtime_dir(&dir, euid, egid) {
                continue;
            }
            let candidate = dir.join(&filename);
            if is_trusted_plugin_file(&candidate, euid, egid) {
                return Some(candidate);
            }
        }
    }
    None
}

/// Resolve the plugin `.so` to load for `executable` and `checkpoint`.
/// Returns `Ok(Some((path, explicit)))` when a plugin should be loaded in-process, `Ok(None)` when a subprocess
/// executable should be spawned instead, or `Err` if an explicit `.so` path does not exist.
pub fn resolve_plugin(
    executable: &str,
    checkpoint: &Path,
    repo_root: &Path,
    plugin_dir_env: Option<&str>,
    exe_path: Option<&Path>,
    engine_explicit: bool,
) -> SchedResult<Option<(PathBuf, bool)>> {
    if is_plugin_path(executable) {
        let path = if executable.contains('/') { PathBuf::from(executable) } else { Path::new(".").join(executable) };
        if !path.is_file() {
            return Err(SchedError::Os {
                kind: "FileNotFoundError",
                text: format!("engine plugin not found: {}", path.display()),
            });
        }
        return Ok(Some((path, true)));
    }
    if engine_explicit || !is_default_engine_target(executable, repo_root) {
        return Ok(None);
    }
    let family = checkpoint_family(checkpoint);
    Ok(find_plugin(family, plugin_dir_env, exe_path).map(|p| (p, false)))
}

/// One-shot sentinel preventing repeated `execve` under `AT_SECURE=1` (e.g., file capabilities/setuid) where glibc
/// `ld.so` strips `LD_LIBRARY_PATH` at every exec.
pub const PRIVATE_RUNTIME_REEXEC_ENV: &str = "CRUCIBLE_PRIVATE_RUNTIME_REEXEC";

/// Compute the updated `LD_LIBRARY_PATH` when a private ROCm runtime directory (`<repo_root>/.crucible/rocm-runtime/lib`,
/// `<exe_dir>/../share/crucible/rocm-runtime/lib`, or `$XDG_DATA_HOME/crucible/rocm-runtime/lib`) contains a usable
/// `libamdhip64.so.<major>` (`major >= 7`), no supported system or `LD_LIBRARY_PATH` ROCm runtime is already present,
/// and the private directory is not yet listed in `LD_LIBRARY_PATH`.
pub fn private_runtime_reexec_ld_path(
    current_ld_path: Option<&std::ffi::OsStr>,
    repo_root: &Path,
) -> Option<std::ffi::OsString> {
    private_runtime_reexec_ld_path_for(current_ld_path, repo_root, None, Path::new("/opt/rocm"))
}

/// Same as [`private_runtime_reexec_ld_path`], with explicit `exe_path` and injectable `rocm_root` for tests.
pub fn private_runtime_reexec_ld_path_for(
    current_ld_path: Option<&std::ffi::OsStr>,
    repo_root: &Path,
    exe_path: Option<&Path>,
    rocm_root: &Path,
) -> Option<std::ffi::OsString> {
    let candidates = super::rocm_setup::private_runtime_lib_candidates(repo_root, exe_path);
    private_runtime_reexec_ld_path_with_candidates(current_ld_path, &candidates, rocm_root)
}

/// Core private runtime re-exec resolution with explicit `candidates` and `rocm_root` (fully hermetic in tests).
pub fn private_runtime_reexec_ld_path_with_candidates(
    current_ld_path: Option<&std::ffi::OsStr>,
    candidates: &[PathBuf],
    rocm_root: &Path,
) -> Option<std::ffi::OsString> {
    use std::os::unix::ffi::{OsStrExt, OsStringExt};
    // Supported system /opt/rocm or user-supplied LD_LIBRARY_PATH always takes precedence over the private fallback.
    let active = super::rocm_setup::detect_rocm_os(rocm_root, current_ld_path, &[]);
    if matches!(active.state, "current" | "tested") {
        return None;
    }
    let eligible = candidates.iter().filter(|dir| dir.is_absolute() && !dir.as_os_str().as_bytes().contains(&b':'));
    let lib = super::rocm_setup::select_private_runtime(eligible.cloned())?.lib?;
    let lib_bytes = lib.as_os_str().as_bytes();
    let existing = current_ld_path.map(OsStrExt::as_bytes).unwrap_or(b"");
    if existing.split(|&b| b == b':').filter(|p| !p.is_empty()).any(|p| p == lib_bytes) {
        return None;
    }
    let mut out = Vec::with_capacity(lib_bytes.len() + 1 + existing.len());
    out.extend_from_slice(lib_bytes);
    if !existing.is_empty() {
        out.push(b':');
        out.extend_from_slice(existing);
    }
    Some(std::ffi::OsString::from_vec(out))
}

/// Re-exec the current `crucible` process once with the private ROCm runtime `lib/` prepended to `LD_LIBRARY_PATH`
/// before any worker threads spawn, so glibc `ld.so` resolves private ROCm libraries during `dlopen`.
///
/// Must be called only from the binary entrypoint (`crucible` / `crucible-server`) before spawning any threads.
pub fn maybe_reexec_private_runtime() {
    use std::os::unix::process::CommandExt;
    if std::env::var_os(PRIVATE_RUNTIME_REEXEC_ENV).is_some() {
        std::env::remove_var(PRIVATE_RUNTIME_REEXEC_ENV);
        return;
    }
    let repo_root = crate::version::root();
    let current_ld = std::env::var_os("LD_LIBRARY_PATH");
    let exe = std::env::current_exe().ok();
    let Some(updated_ld) =
        private_runtime_reexec_ld_path_for(current_ld.as_deref(), &repo_root, exe.as_deref(), Path::new("/opt/rocm"))
    else {
        return;
    };
    let Some(exe) = exe else {
        return;
    };
    let mut args = std::env::args_os();
    let arg0 = args.next();
    let mut cmd = std::process::Command::new(&exe);
    if let Some(a0) = arg0 {
        cmd.arg0(a0);
    }
    let err = cmd
        .args(args)
        .env("LD_LIBRARY_PATH", &updated_ld)
        .env(PRIVATE_RUNTIME_REEXEC_ENV, "1")
        .exec();
    eprintln!("crucible: warning: private ROCm runtime re-exec failed ({err}); continuing with current LD_LIBRARY_PATH");
}

/// Apply the RA-15 filtered engine environment (`engine_environment`) to this process before spawning the in-process
/// plugin owner thread, so the loaded plugin sees the exact allow-listed switches and added allocator env (such as
/// `HSA_DISABLE_FRAGMENT_ALLOCATOR=1` for Hy4) and never reads disallowed `CRUCIBLE_*` or `SERVICE_ENV_NAMES` vars.
///
/// Precondition: must only be called on the single-threaded startup path before HTTP, watchdog, or plugin threads
/// start, because mutating `environ` concurrently with `getenv`/`dlopen` is undefined behavior on glibc.
pub(crate) fn apply_filtered_env(filtered: &Environ) {
    let to_remove: Vec<std::ffi::OsString> = std::env::vars_os()
        .filter_map(|(k, _)| {
            let is_crucible = k.as_encoded_bytes().starts_with(b"CRUCIBLE_");
            let is_service = k.to_str().is_some_and(|s| SERVICE_ENV_NAMES.contains(&s));
            let is_kept = k.to_str().is_some_and(|s| filtered.contains_key(s));
            ((is_crucible || is_service) && !is_kept).then_some(k)
        })
        .collect();
    for key in to_remove {
        std::env::remove_var(&key);
    }
    for (key, value) in filtered {
        if std::env::var(key).ok().as_deref() != Some(value.as_str()) {
            std::env::set_var(key, value);
        }
    }
}

/// Extract `(checkpoint, args)` from `argv` starting after the `"serve"` subcommand token.
fn parse_serve_argv(argv: &[String]) -> (String, Vec<String>) {
    if let Some(pos) = argv.iter().position(|a| a == "serve") {
        let ckpt = argv.get(pos + 1).cloned().unwrap_or_default();
        let args = argv.iter().skip(pos + 2).cloned().collect();
        return (ckpt, args);
    }
    let ckpt = argv.get(2).cloned().unwrap_or_default();
    let args = argv.iter().skip(3).cloned().collect();
    (ckpt, args)
}

enum ServeMsg {
    Command(String),
    Stop(mpsc::Sender<SchedResult<()>>),
}

struct OwnerDropGuard {
    exit_code: Arc<Mutex<Option<i64>>>,
    observer: Arc<Shared>,
    thread_done: Arc<Event>,
}

impl Drop for OwnerDropGuard {
    fn drop(&mut self) {
        {
            let mut code = lock(&self.exit_code);
            if code.is_none() {
                *code = Some(1);
            }
        }
        if !self.observer.is_closed() {
            self.observer.set_fatal_if_unset(ENGINE_STOPPED);
        }
        self.thread_done.set();
    }
}

/// In-process [`EngineLink`] running `crucible_ffi::PluginServeLine` on its dedicated `!Send` owner thread.
///
/// Matches the non-blocking command queue, serialized `close_lock`, bounded `join_reader`, and
/// `exit_code`-before-`ENGINE_STOPPED` ordering verified in M2 E3 tests.
pub struct PluginServeLineLink {
    tx: Mutex<Option<mpsc::Sender<ServeMsg>>>,
    events: Arc<BoundedQueue<Value>>,
    exit_code: Arc<Mutex<Option<i64>>>,
    thread: Mutex<Option<OwnerThread>>,
    thread_done: Arc<Event>,
    close_lock: Mutex<()>,
}

impl PluginServeLineLink {
    /// Load `plugin_path` via `dlopen` and start its batch-v1 serve loop on a dedicated owner thread.
    pub fn start(
        plugin_path: &Path,
        expected_family: Option<&str>,
        argv: &[String],
        observer: Arc<Shared>,
    ) -> SchedResult<Arc<PluginServeLineLink>> {
        let is_fake = plugin_path.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("fake"));
        let plugin = if is_fake { EnginePlugin::load(plugin_path) } else { EnginePlugin::load_resident(plugin_path) }
            .map_err(|e| SchedError::protocol(&e.to_string()))?;

        if let Some(want) = expected_family {
            if plugin.family_name() != "fake" && plugin.family_name() != want {
                return Err(SchedError::protocol(&format!(
                    "plugin {} has family {:?}, expected {:?}",
                    plugin_path.display(),
                    plugin.family_name(),
                    want
                )));
            }
        }

        let (checkpoint, args) = parse_serve_argv(argv);
        let cfg = ServeConfig::new(checkpoint, args);

        let events = Arc::new(BoundedQueue::new(ENGINE_EVENTS));
        let exit_code = Arc::new(Mutex::new(None));
        let thread_done = Arc::new(Event::new());
        let (tx, rx) = mpsc::channel::<ServeMsg>();
        let (ready_tx, ready_rx) = mpsc::channel::<SchedResult<()>>();

        let events_cb = events.clone();
        let obs_cb = observer.clone();
        let exit_t = exit_code.clone();
        let obs_t = observer.clone();
        let events_t = events.clone();
        let done_t = thread_done.clone();

        let handle = OwnerThread::spawn(move || {
            // Guarantees exit_code, ENGINE_STOPPED, and thread_done are set even if the thread unwinds.
            let _guard =
                OwnerDropGuard { exit_code: exit_t.clone(), observer: obs_t.clone(), thread_done: done_t.clone() };
            let mut invalid = false;
            let sink = move |bytes: &[u8]| {
                if invalid {
                    return;
                }
                obs_cb.note_event();
                match parse_event_line(bytes) {
                    Ok(mut val) => {
                        while !obs_cb.is_closed() {
                            match events_cb.put_timeout(val, 0.1) {
                                Ok(()) => break,
                                Err(back) => val = back,
                            }
                        }
                    }
                    Err(_) => {
                        invalid = true;
                        obs_cb.set_fatal_if_unset(INVALID_EVENT);
                    }
                }
            };
            let mut serve = match PluginServeLine::start(plugin, &cfg, sink) {
                Ok(s) => {
                    let _ = ready_tx.send(Ok(()));
                    s
                }
                Err(e) => {
                    *lock(&exit_t) = Some(i64::from(e.exit_status));
                    if e.error.status == Status::Refused && !events_t.is_empty() {
                        let _ = ready_tx.send(Ok(()));
                        return;
                    }
                    if !obs_t.is_closed() {
                        obs_t.set_fatal_if_unset(ENGINE_STOPPED);
                    }
                    let _ = ready_tx.send(Err(SchedError::protocol(&e.to_string())));
                    return;
                }
            };

            while let Ok(msg) = rx.recv() {
                match msg {
                    ServeMsg::Command(line) => {
                        if serve.command(line.as_bytes()).is_err() {
                            break;
                        }
                    }
                    ServeMsg::Stop(reply) => {
                        let code = match serve.stop() {
                            Ok(()) => 0,
                            Err(e) => i64::from(e.exit_status),
                        };
                        *lock(&exit_t) = Some(code);
                        let _ = reply.send(Ok(()));
                        return;
                    }
                }
            }
            let code = match serve.stop() {
                Ok(()) => 0,
                Err(e) => i64::from(e.exit_status),
            };
            *lock(&exit_t) = Some(code);
            if !obs_t.is_closed() {
                obs_t.set_fatal_if_unset(ENGINE_STOPPED);
            }
        })
        .map_err(SchedError::from)?;

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                handle.join();
                return Err(err);
            }
            Err(_) => {
                handle.join();
                return Err(SchedError::protocol("plugin serve-line thread ended during start"));
            }
        }
        Ok(Arc::new(PluginServeLineLink {
            tx: Mutex::new(Some(tx)),
            events,
            exit_code,
            thread: Mutex::new(Some(handle)),
            thread_done,
            close_lock: Mutex::new(()),
        }))
    }
}

impl EngineLink for PluginServeLineLink {
    fn send(&self, line: &str) -> SchedResult<()> {
        self.send_owned(line.to_owned())
    }

    fn send_owned(&self, line: String) -> SchedResult<()> {
        let tx = lock(&self.tx)
            .clone()
            .ok_or_else(|| SchedError::Other { kind: "ValueError".into(), at: "plugin serve_line closed".into() })?;
        tx.send(ServeMsg::Command(line))
            .map_err(|_| SchedError::Os { kind: "BrokenPipeError", text: "plugin serve_line ended".into() })
    }

    fn recv(&self, timeout: f64) -> Option<Value> {
        self.events.get_timeout(timeout)
    }

    fn pid(&self) -> Option<u32> {
        None
    }

    fn poll(&self) -> Option<i64> {
        *lock(&self.exit_code)
    }

    fn wait(&self, timeout: f64) -> Option<i64> {
        let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
        loop {
            if let Some(code) = self.poll() {
                return Some(code);
            }
            if Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn shutdown(&self, flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
        let _closing = lock(&self.close_lock);
        let wait_secs = flush_seconds.max(10.0);
        let deadline = Instant::now() + Duration::from_secs_f64(wait_secs);
        let tx = lock(&self.tx).take();
        if let Some(tx) = tx {
            let (reply_tx, reply_rx) = mpsc::channel();
            let _ = tx.send(ServeMsg::Stop(reply_tx));
            let remaining = deadline.saturating_duration_since(Instant::now());
            let _ = reply_rx.recv_timeout(remaining);
        }
        let remaining = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
        if self.thread_done.wait(remaining) {
            if let Some(h) = lock(&self.thread).take() {
                h.join();
            }
        }
        Ok(())
    }

    fn join_reader(&self, timeout: f64) -> bool {
        if self.thread_done.wait(timeout.max(0.0)) {
            let _closing = lock(&self.close_lock);
            if let Some(h) = lock(&self.thread).take() {
                h.join();
            }
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn regression_unusable_ld_path_does_not_hide_next_candidate() {
        let root = std::env::temp_dir().join(format!("crucible-plug-next-{}", std::process::id()));
        let bad = root.join("bad:path");
        let good = root.join("lib");
        for lib in [&bad, &good] {
            std::fs::create_dir_all(lib).unwrap();
            std::fs::write(lib.join("libamdhip64.so.7"), b"").unwrap();
        }
        let path = private_runtime_reexec_ld_path_with_candidates(None, &[bad, good.clone()], &root.join("system"));
        std::fs::remove_dir_all(root).unwrap();
        assert_eq!(path, Some(good.into_os_string()));
    }

    proptest! {
        #[test]
        fn prop_plugin_detection_uses_basename_only(major in any::<u16>(), stem in "[a-z0-9_]{1,20}") {
            let dir = format!("/opt/{stem}.so.{major}");
            let program = format!("{dir}/{stem}");
            let library = format!("{program}.SO.{major}");
            prop_assert!(!is_plugin_path(&program));
            prop_assert!(is_plugin_path(&library));
        }
    }

    #[test]
    fn default_engine_target_matches_only_repo_root_defaults() {
        let root = Path::new("/repo");
        assert!(is_plugin_path("/opt/lib/libcrucible_qwen4.so"));
        assert!(is_plugin_path("libcrucible_fake.so"));
        assert!(!is_plugin_path("/opt/v1.so.2/crucible-qwen4"));
        assert!(!is_plugin_path("/repo/build/engine/crucible-qwen4"));
        assert!(is_default_engine_target("/repo/build/engine/crucible-qwen4", root));
        assert!(is_default_engine_target("/repo/build/engine/crucible", root));
        assert!(is_default_engine_target("/repo/build/engine/crucible-hy4", root));
        assert!(is_default_engine_target("/repo/build/engine/crucible-deepseekv41", root));
        // Review M3a H2: explicit --engine in another worktree's build/engine/ must NOT be replaced by a plugin.
        assert!(!is_default_engine_target("/other/worktree/build/engine/crucible-qwen4", root));
        assert!(!is_default_engine_target("/usr/bin/python3", root));
    }

    #[test]
    fn find_plugin_checks_env_then_exe_relative_dirs() {
        let dir = std::env::temp_dir().join(format!("crucible-plug-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let env_dir = dir.join("env");
        let exe_dir = dir.join("install/bin");
        let lib_dir = dir.join("install/lib/crucible");
        std::fs::create_dir_all(&env_dir).unwrap();
        std::fs::create_dir_all(&exe_dir).unwrap();
        std::fs::create_dir_all(&lib_dir).unwrap();
        let env_so = env_dir.join("libcrucible_qwen4.so");
        let lib_so = lib_dir.join("libcrucible_qwen4.so");
        let fn_so = lib_dir.join("libcrucible_flashnext.so");
        let ds_so = lib_dir.join("libcrucible_deepseekv41.so");
        std::fs::write(&env_so, b"").unwrap();
        std::fs::write(&lib_so, b"").unwrap();
        std::fs::write(&fn_so, b"").unwrap();
        std::fs::write(&ds_so, b"").unwrap();
        let exe = exe_dir.join("crucible");

        assert_eq!(find_plugin("qwen4", Some(env_dir.to_str().unwrap()), Some(&exe)), Some(env_so));
        assert_eq!(find_plugin("qwen4", None, Some(&exe)), Some(lib_so));
        assert_eq!(find_plugin("flashnext", Some(env_dir.to_str().unwrap()), Some(&exe)), Some(fn_so));
        assert_eq!(find_plugin("deepseekv41", Some(env_dir.to_str().unwrap()), Some(&exe)), Some(ds_so));
        assert_eq!(find_plugin("inkling2", Some(env_dir.to_str().unwrap()), Some(&exe)), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_serve_argv_handles_launcher_prefix() {
        let plain: Vec<String> = ["bin", "serve", "/ckpt", "--streams", "1"].iter().map(|s| s.to_string()).collect();
        assert_eq!(parse_serve_argv(&plain), ("/ckpt".into(), vec!["--streams".into(), "1".into()]));
        let wrapped: Vec<String> =
            ["python3", "fake.py", "serve", "/ckpt", "--ctx", "64"].iter().map(|s| s.to_string()).collect();
        assert_eq!(parse_serve_argv(&wrapped), ("/ckpt".into(), vec!["--ctx".into(), "64".into()]));
    }

    #[test]
    fn explicit_engine_flag_disables_plugin_auto_discovery() {
        let dir = std::env::temp_dir().join(format!("crucible-plug-explicit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let plug_dir = dir.join("plugins");
        let ckpt = dir.join("ckpt");
        std::fs::create_dir_all(&plug_dir).unwrap();
        std::fs::create_dir_all(&ckpt).unwrap();
        std::fs::write(ckpt.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let so = plug_dir.join("libcrucible_qwen4.so");
        std::fs::write(&so, b"").unwrap();
        let default_bin = dir.join("build/engine/crucible-qwen4");

        // Omitted --engine auto-discovers the plugin.
        let found = resolve_plugin(
            default_bin.to_str().unwrap(),
            &ckpt,
            &dir,
            Some(plug_dir.to_str().unwrap()),
            None,
            false,
        )
        .unwrap();
        assert_eq!(found, Some((so.clone(), false)));

        // Explicit --engine pointing to the same default build-tree binary must NOT auto-discover the plugin.
        let skipped = resolve_plugin(
            default_bin.to_str().unwrap(),
            &ckpt,
            &dir,
            Some(plug_dir.to_str().unwrap()),
            None,
            true,
        )
        .unwrap();
        assert_eq!(skipped, None);

        // Explicit --engine pointing to a .so still loads that .so.
        let explicit_so = resolve_plugin(so.to_str().unwrap(), &ckpt, &dir, None, None, true).unwrap();
        assert_eq!(explicit_so, Some((so, true)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn private_runtime_reexec_prepends_once() {
        use std::ffi::{OsStr, OsString};
        use std::os::unix::ffi::{OsStrExt, OsStringExt};
        let dir = std::env::temp_dir().join(format!("crucible-plug-rocm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lib = dir.join(".crucible/rocm-runtime/lib");
        let cands = vec![lib.clone()];
        let no_rocm = Path::new("/nonexistent-rocm-root");
        std::fs::create_dir_all(&lib).unwrap();
        assert_eq!(private_runtime_reexec_ld_path_with_candidates(None, &cands, no_rocm), None);

        std::fs::write(lib.join("libamdhip64.so.7"), b"").unwrap();
        let lib_os = lib.as_os_str();
        assert_eq!(private_runtime_reexec_ld_path_with_candidates(None, &cands, no_rocm), Some(lib_os.to_os_string()));
        assert_eq!(
            private_runtime_reexec_ld_path_with_candidates(Some(OsStr::new("/opt/other")), &cands, no_rocm),
            Some(OsString::from(format!("{}:/opt/other", lib.display())))
        );
        assert_eq!(
            private_runtime_reexec_ld_path_with_candidates(
                Some(OsStr::new(&format!("{}:/opt/other", lib.display()))),
                &cands,
                no_rocm
            ),
            None
        );

        // Non-UTF-8 LD_LIBRARY_PATH entries are preserved verbatim rather than dropped.
        let non_utf8 = OsString::from_vec(b"/opt/\xff/lib".to_vec());
        let prepended = private_runtime_reexec_ld_path_with_candidates(Some(&non_utf8), &cands, no_rocm).unwrap();
        assert!(prepended.as_bytes().ends_with(b":/opt/\xff/lib"));

        // A root path containing ':' must not trigger a re-exec loop.
        let colon_dir = std::env::temp_dir().join(format!("crucible-plug:colon-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&colon_dir);
        let colon_lib = colon_dir.join(".crucible/rocm-runtime/lib");
        std::fs::create_dir_all(&colon_lib).unwrap();
        std::fs::write(colon_lib.join("libamdhip64.so.7"), b"").unwrap();
        assert_eq!(private_runtime_reexec_ld_path_with_candidates(None, &[colon_lib], no_rocm), None);

        // A supported system ROCm runtime (/opt/rocm) must win over the private fallback.
        let sys_rocm = dir.join("sys-rocm");
        std::fs::create_dir_all(sys_rocm.join(".info")).unwrap();
        std::fs::write(sys_rocm.join(".info/version"), "10.2.0\n").unwrap();
        assert_eq!(private_runtime_reexec_ld_path_with_candidates(None, &cands, &sys_rocm), None);

        // A supported user LD_LIBRARY_PATH runtime (even alongside a non-UTF-8 entry) must win over private fallback.
        let env_rocm = dir.join("env-rocm");
        std::fs::create_dir_all(&env_rocm).unwrap();
        std::fs::write(env_rocm.join("libamdhip64.so.7.17.26434"), b"").unwrap();
        let mut mixed_ld = b"/opt/\xff/lib:".to_vec();
        mixed_ld.extend_from_slice(env_rocm.as_os_str().as_bytes());
        let mixed_os = OsString::from_vec(mixed_ld);
        assert_eq!(private_runtime_reexec_ld_path_with_candidates(Some(&mixed_os), &cands, no_rocm), None);

        // Relative private candidate directories must never be prepended to LD_LIBRARY_PATH.
        assert_eq!(
            private_runtime_reexec_ld_path_with_candidates(None, &[PathBuf::from(".local/share/rocm/lib")], no_rocm),
            None
        );

        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&colon_dir);
    }

    #[test]
    fn crucible_root_is_server_only_not_warned() {
        let mut env = Environ::new();
        env.insert("CRUCIBLE_ROOT".into(), "/tmp/custom-root".into());
        env.insert("CRUCIBLE_PLUGIN_DIR".into(), "/tmp/plugins".into());
        env.insert(PRIVATE_RUNTIME_REEXEC_ENV.into(), "1".into());
        let (kept, removed) = crate::sched::backend::engine_environment(&env, None);
        assert!(!kept.contains_key("CRUCIBLE_ROOT"));
        assert!(!kept.contains_key("CRUCIBLE_PLUGIN_DIR"));
        assert!(!kept.contains_key(PRIVATE_RUNTIME_REEXEC_ENV));
        assert!(removed.is_empty(), "expected no warning for server-only vars, got {removed:?}");
    }

    #[test]
    fn find_plugin_rejects_invalid_family_names() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("crucible-plug-fam-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("sub");
        let nested = sub.join("libcrucible_a");
        std::fs::create_dir_all(&nested).unwrap();
        let slash_so = nested.join("b.so");
        let dot_so = sub.join("libcrucible_qwen4.evil.so");
        let space_so = sub.join("libcrucible_a b.so");
        for f in [&slash_so, &dot_so, &space_so] {
            std::fs::write(f, b"").unwrap();
            std::fs::set_permissions(f, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
        for d in [&dir, &sub, &nested] {
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        for bad in ["", "../evil", "a/b", "qwen4.evil", "qwen4\0", "a b"] {
            assert_eq!(find_plugin(bad, Some(sub.to_str().unwrap()), None), None, "family={bad:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn find_plugin_rejects_untrusted_dirs_symlinks_and_world_writable_files() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("crucible-plug-trust-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let install = dir.join("install");
        let exe_dir = install.join("bin");
        let trusted_lib = install.join("lib/crucible");
        let untrusted_env = dir.join("world_writable_env");
        let symlink_env = dir.join("symlink_env");
        let file_env = dir.join("file_env");
        std::fs::create_dir_all(&exe_dir).unwrap();
        std::fs::create_dir_all(&trusted_lib).unwrap();
        std::fs::create_dir_all(&untrusted_env).unwrap();
        std::fs::create_dir_all(&file_env).unwrap();
        for d in [&dir, &install, &exe_dir, &trusted_lib, &file_env] {
            std::fs::set_permissions(d, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let trusted_so = trusted_lib.join("libcrucible_qwen4.so");
        std::fs::write(&trusted_so, b"").unwrap();
        std::fs::set_permissions(&trusted_so, std::fs::Permissions::from_mode(0o644)).unwrap();
        let exe = exe_dir.join("crucible");

        // 1. World-writable CRUCIBLE_PLUGIN_DIR must be skipped, falling through to trusted exe-relative dir.
        let bad_dir_so = untrusted_env.join("libcrucible_qwen4.so");
        std::fs::write(&bad_dir_so, b"").unwrap();
        std::fs::set_permissions(&bad_dir_so, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(&untrusted_env, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(
            find_plugin("qwen4", Some(untrusted_env.to_str().unwrap()), Some(&exe)),
            Some(trusted_so.clone())
        );

        // 2. Symlinked CRUCIBLE_PLUGIN_DIR must be skipped, falling through.
        std::os::unix::fs::symlink(&trusted_lib, &symlink_env).unwrap();
        assert_eq!(
            find_plugin("qwen4", Some(symlink_env.to_str().unwrap()), Some(&exe)),
            Some(trusted_so.clone())
        );

        // 3. Symlinked .so inside a trusted dir must be skipped, falling through.
        let sym_so = file_env.join("libcrucible_qwen4.so");
        std::os::unix::fs::symlink(&trusted_so, &sym_so).unwrap();
        assert_eq!(
            find_plugin("qwen4", Some(file_env.to_str().unwrap()), Some(&exe)),
            Some(trusted_so.clone())
        );
        std::fs::remove_file(&sym_so).unwrap();

        // 4. World-writable .so inside a trusted dir must be skipped, falling through.
        let ww_so = file_env.join("libcrucible_qwen4.so");
        std::fs::write(&ww_so, b"").unwrap();
        std::fs::set_permissions(&ww_so, std::fs::Permissions::from_mode(0o666)).unwrap();
        assert_eq!(
            find_plugin("qwen4", Some(file_env.to_str().unwrap()), Some(&exe)),
            Some(trusted_so.clone())
        );

        // 5. Untrusted exe-relative <exe_dir>/../lib/crucible falls through to trusted <exe_dir>/lib.
        let exe_lib = exe_dir.join("lib");
        std::fs::create_dir_all(&exe_lib).unwrap();
        std::fs::set_permissions(&exe_lib, std::fs::Permissions::from_mode(0o755)).unwrap();
        let exe_lib_so = exe_lib.join("libcrucible_qwen4.so");
        std::fs::write(&exe_lib_so, b"").unwrap();
        std::fs::set_permissions(&exe_lib_so, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::fs::set_permissions(&trusted_lib, std::fs::Permissions::from_mode(0o777)).unwrap();
        assert_eq!(find_plugin("qwen4", None, Some(&exe)), Some(exe_lib_so));

        // 6. Restore permissions before cleanup.
        let _ = std::fs::set_permissions(&untrusted_env, std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::set_permissions(&trusted_lib, std::fs::Permissions::from_mode(0o755));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_plugin_prefixes_bare_cwd_so_names() {
        let dir = Path::new("/nonexistent-repo-root");
        let err = resolve_plugin("nonexistent_bare_plugin.so", dir, dir, None, None, true).unwrap_err();
        assert!(
            err.to_string().contains("./nonexistent_bare_plugin.so"),
            "bare .so path must be prefixed with ./, got: {err}"
        );
    }

    fn locate_fake_plugin_so() -> PathBuf {
        let exe = std::env::current_exe().expect("current_exe");
        let build_dir = exe
            .ancestors()
            .find_map(|p| {
                if p.file_name().and_then(|n| n.to_str()) == Some("build") && p.is_dir() {
                    Some(p.to_path_buf())
                } else if p.join("build").is_dir() {
                    Some(p.join("build"))
                } else {
                    None
                }
            })
            .expect("locate target build dir");
        let mut found: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&build_dir).expect("read build dir").flatten() {
            let p = entry.path();
            if p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("crucible-ffi")) {
                let direct = p.join("out/libcrucible_fake.so");
                if direct.is_file() {
                    found.push(direct);
                }
                if let Ok(sub) = std::fs::read_dir(&p) {
                    for s in sub.flatten() {
                        let nested = s.path().join("out/libcrucible_fake.so");
                        if nested.is_file() {
                            found.push(nested);
                        }
                    }
                }
            }
        }
        found
            .into_iter()
            .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
            .unwrap_or_else(|| panic!("libcrucible_fake.so not found under {}", build_dir.display()))
    }

    #[test]
    fn invalid_event_preserves_earlier_fatal_cause() {
        if std::env::var_os("PLUGIN_LINK_INVALID_EVENT_CHILD").is_none() {
            let exe = std::env::current_exe().expect("current_exe");
            let python = std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into());
            let relay = python
                + r#" -u -c 'import sys; print("{\"event\":\"ready\"}", flush=True); sys.stdin.readline(); print("not-valid-json", flush=True)'"#;
            let out = std::process::Command::new(exe)
                .args(["--exact", "cli::plugin_link::tests::invalid_event_preserves_earlier_fatal_cause", "--nocapture"])
                .env("PLUGIN_LINK_INVALID_EVENT_CHILD", "1")
                .env("FAKE_SERVE_COMMAND", relay)
                .output()
                .expect("spawn child test");
            assert!(
                out.status.success(),
                "child test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
            return;
        }
        use crate::sched::backend::EngineConfig;
        use crate::sched::clock::SystemClock;
        use crate::sched::lines::CaptureSink;

        let fake_so = locate_fake_plugin_so();
        let args = ["crucible", "serve", "fixture", "--streams", "1"].map(String::from);

        // 1. An earlier fatal cause must NOT be overwritten when an invalid event arrives.
        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let link = PluginServeLineLink::start(&fake_so, None, &args, shared.clone()).expect("start plugin link");
        let ready = link.recv(5.0).expect("ready event");
        assert_eq!(ready.get("event").and_then(Value::as_str), Some("ready"));
        shared.set_fatal("earlier root cause");
        link.send(r#"{"op":"ping"}"#).expect("send trigger");
        assert!(link.join_reader(5.0), "owner thread must exit");
        assert_eq!(shared.fatal().as_deref(), Some("earlier root cause"));

        // 2. When no fatal cause was set yet, an invalid event still sets INVALID_EVENT.
        let shared2 = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        ));
        let link2 = PluginServeLineLink::start(&fake_so, None, &args, shared2.clone()).expect("start second link");
        let ready2 = link2.recv(5.0).expect("ready event 2");
        assert_eq!(ready2.get("event").and_then(Value::as_str), Some("ready"));
        link2.send(r#"{"op":"ping"}"#).expect("send trigger 2");
        assert!(link2.join_reader(5.0), "owner thread 2 must exit");
        assert_eq!(shared2.fatal().as_deref(), Some(INVALID_EVENT));
    }
}
