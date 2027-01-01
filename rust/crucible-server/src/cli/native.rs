//! The native Startup of the product: `crucible-server serve CHECKPOINT ...` (the argv of python -m server).
//!
//! All runtime components are native: `NativeTokenizer` (`native_tokenizer`), `BatchedEngineBackend` and
//! `EngineBackend` (`native_backend`), `Service`, the HTTP listener, signal handling, sd_notify, and the watchdog.
//! Tests may override `tokenizer_factory` and `backend_factory` on `NativeStartup`.
use super::api_key::NativeKeyGate;
use super::family::VisionTemplate;
use super::memory_fit::{self, Holder, MemoryFit};
use super::sd_notify::{Fatal, Fault, LogFn, WatchTarget};
use super::startup::{Call, Class, Raised, Startup, Stream, A, R};
use crate::draft_capture::DraftCapture;
use crate::listener::Server;
use crate::service::{Capture, KeyGate, Service, ServiceOptions, StderrLog};
use crate::traits::{Backend, Tokenizer};
use crate::vision::VisionFamily;
use crucible_chat::Value;
use std::collections::HashMap;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// What the native start needs of an engine backend beyond the HTTP Backend trait (backend.py EngineBackend and
/// batch_backend.BatchedEngineBackend attributes that main() and the watchdog read).
pub trait ServeBackend: Backend {
    /// Prepare read-only token pieces before any Muse chat jobs can start.
    fn init_muse_accounting(&self, _decode: &dyn Fn(i64) -> String) {}
    /// backend.last_event_at (time.monotonic of the last engine line)
    fn last_event_at(&self) -> f64;
    /// bool(backend.ping_op)
    fn ping_op(&self) -> bool;
    /// bool(backend.awaiting)
    fn awaiting(&self) -> bool;
    /// Optional lock-safe summary of the in-flight engine command and active slots for silence logs.
    fn silence_detail(&self) -> Option<String> {
        None
    }
    /// backend.process.pid
    fn pid(&self) -> Option<i64>;
    /// _exit_code(backend.process): the exit code once the engine has exited (negative: the signal)
    fn exit_code(&self, seconds: f64) -> Option<i64>;
    /// backend.memory_fit
    fn memory_fit(&self) -> Option<MemoryFit>;
    /// backend.session_counts() as (busy, total)
    fn session_pair(&self) -> Option<(i64, i64)>;
    /// backend.draft_detail = on
    fn set_draft_detail(&self, on: bool);
    /// backend.ping_idle_seconds = seconds
    fn set_ping_idle_seconds(&self, seconds: f64);
    /// backend.close()
    fn close(&self);
}

pub type TokenizerFactory = fn(&Call<NativeObj>) -> R<Arc<dyn Tokenizer>>;
/// (the call, serial): EngineBackend(...) when serial, else BatchedEngineBackend(...)
pub type BackendFactory = fn(&Call<NativeObj>, bool) -> R<Arc<dyn ServeBackend>>;

/// The objects of a native start.
#[derive(Clone)]
pub enum NativeObj {
    Tokenizer(Arc<dyn Tokenizer>),
    Backend(Arc<dyn ServeBackend>),
    Service(Arc<Service>),
    Server(Arc<NativeServer>),
    Capture(Arc<DraftCapture>),
    Vision(Value),
    Defaults(crate::api::ServerDefaults),
    KeyGate(Arc<dyn KeyGate>),
    Handlers(Arc<OldHandlers>),
}

// ---- signals: REPORT C #8, the first SIGTERM or SIGINT starts the stop; later ones are ignored ----

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

extern "C" fn stop_handler(_: libc::c_int) {
    // SAFETY: sigaction is async-signal-safe; the zeroed struct names SIG_IGN.
    unsafe {
        let mut ignore: libc::sigaction = std::mem::zeroed();
        ignore.sa_sigaction = libc::SIG_IGN;
        libc::sigaction(libc::SIGTERM, &ignore, std::ptr::null_mut());
        libc::sigaction(libc::SIGINT, &ignore, std::ptr::null_mut());
    }
    INTERRUPTED.store(true, Ordering::SeqCst);
}

/// The handlers that install_stop replaced.
pub struct OldHandlers {
    term: libc::sigaction,
    int: libc::sigaction,
}

// SAFETY: plain data (handler addresses and flags), never dereferenced here.
unsafe impl Send for OldHandlers {}
// SAFETY: as above.
unsafe impl Sync for OldHandlers {}

/// The HTTP server of handler_for(service), bound (bind_server).
pub struct NativeServer {
    pub server: Arc<Server>,
    listener: Mutex<Option<TcpListener>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    pub port: u16,
}

/// bind_server: an IPv6 address gets IPV6_V6ONLY 0, so "::" accepts IPv4 clients on every host. SO_REUSEADDR as
/// HTTPServer (allow_reuse_address). The kernel queue must fit a simultaneous burst while
/// the accept thread starts the first handler. The listener still limits active connections.
fn bind(host: super::ip::Ip, port: u16) -> std::io::Result<TcpListener> {
    use std::os::fd::FromRawFd;
    let (family, v6) = match host {
        super::ip::Ip::V4(_) => (libc::AF_INET, false),
        super::ip::Ip::V6(_) => (libc::AF_INET6, true),
    };
    // SAFETY: plain socket calls on a descriptor that this function owns until from_raw_fd takes it.
    unsafe {
        let fd = libc::socket(family, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let fail = |fd: i32| {
            let e = std::io::Error::last_os_error();
            libc::close(fd);
            Err(e)
        };
        let one: libc::c_int = 1;
        let size = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
        if libc::setsockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEADDR, (&one as *const libc::c_int).cast(), size) != 0 {
            return fail(fd);
        }
        let rc = match host {
            super::ip::Ip::V4(a) => {
                let mut addr: libc::sockaddr_in = std::mem::zeroed();
                addr.sin_family = libc::AF_INET as libc::sa_family_t;
                addr.sin_port = port.to_be();
                addr.sin_addr.s_addr = a.to_be();
                libc::bind(
                    fd,
                    (&addr as *const libc::sockaddr_in).cast(),
                    std::mem::size_of::<libc::sockaddr_in>() as u32,
                )
            }
            super::ip::Ip::V6(a) => {
                let zero: libc::c_int = 0;
                if v6
                    && libc::setsockopt(
                        fd,
                        libc::IPPROTO_IPV6,
                        libc::IPV6_V6ONLY,
                        (&zero as *const libc::c_int).cast(),
                        size,
                    ) != 0
                {
                    return fail(fd);
                }
                let mut addr: libc::sockaddr_in6 = std::mem::zeroed();
                addr.sin6_family = libc::AF_INET6 as libc::sa_family_t;
                addr.sin6_port = port.to_be();
                addr.sin6_addr.s6_addr = a.to_be_bytes();
                libc::bind(
                    fd,
                    (&addr as *const libc::sockaddr_in6).cast(),
                    std::mem::size_of::<libc::sockaddr_in6>() as u32,
                )
            }
        };
        if rc != 0 || libc::listen(fd, crate::tunables::DEFAULT.max_connections as libc::c_int) != 0 {
            return fail(fd);
        }
        Ok(TcpListener::from_raw_fd(fd))
    }
}

/// An OSError as main() prints it: "[Errno 98] Address already in use".
fn os_raised(e: &std::io::Error) -> Raised {
    let errno = e.raw_os_error().unwrap_or(0);
    Raised::native(
        super::sd_notify::os_error_name(Some(errno)),
        format!("[Errno {errno}] {}", super::api_key::strerror(errno)),
    )
}

pub struct NativeStartup {
    argv: Vec<String>,
    env: HashMap<String, String>,
    env_os: HashMap<String, std::ffi::OsString>,
    pub tokenizer_factory: TokenizerFactory,
    pub backend_factory: Option<BackendFactory>,
    engine_explicit: bool,
    log_engine_text: bool,
    #[cfg(test)]
    cwd_override: Option<PathBuf>,
}

impl NativeStartup {
    /// The process: argv (argv[0] is the program), the environment of this process.
    pub fn new(argv: Vec<String>) -> NativeStartup {
        let mut env = HashMap::new();
        let mut env_os = HashMap::new();
        for (k, v) in std::env::vars_os() {
            if let Ok(ks) = k.into_string() {
                if let Ok(vs) = v.clone().into_string() {
                    env.insert(ks.clone(), vs);
                }
                env_os.insert(ks, v);
            }
        }
        NativeStartup {
            argv,
            env,
            env_os,
            tokenizer_factory: super::native_tokenizer::build_native_tokenizer,
            backend_factory: None,
            engine_explicit: false,
            log_engine_text: false,
            #[cfg(test)]
            cwd_override: None,
        }
    }

    /// metrics.LOG_ENGINE_TEXT of this start (the native backend reads it).
    pub fn log_engine_text(&self) -> bool {
        self.log_engine_text
    }

    #[cfg(test)]
    pub(crate) fn set_env_for_test(&mut self, name: &str, value: &str) {
        self.env.insert(name.into(), value.into());
        self.env_os.insert(name.into(), value.into());
    }

    #[cfg(test)]
    pub(crate) fn set_cwd_for_test(&mut self, cwd: PathBuf) {
        self.cwd_override = Some(cwd);
    }
}

fn backend_of(o: &NativeObj) -> R<Arc<dyn ServeBackend>> {
    match o {
        NativeObj::Backend(b) => Ok(b.clone()),
        _ => Err(Raised::native("TypeError", "not an engine backend")),
    }
}

fn server_of(o: &NativeObj) -> R<Arc<NativeServer>> {
    match o {
        NativeObj::Server(s) => Ok(s.clone()),
        _ => Err(Raised::native("TypeError", "not an HTTP server")),
    }
}

fn kw_int(call: &Call<NativeObj>, name: &str) -> Option<i64> {
    match call.get(name) {
        Some(A::V(Value::Int(i))) => Some(*i),
        _ => None,
    }
}

fn kw_bool_opt(call: &Call<NativeObj>, name: &str) -> Option<bool> {
    match call.get(name) {
        Some(A::V(Value::Bool(b))) => Some(*b),
        _ => None,
    }
}

fn kw_bool(call: &Call<NativeObj>, name: &str) -> bool {
    kw_bool_opt(call, name).unwrap_or(false)
}

fn kw_str(call: &Call<NativeObj>, name: &str) -> Option<String> {
    match call.get(name) {
        Some(A::V(Value::Str(s))) => Some(s.clone()),
        _ => None,
    }
}

/// The DeepSeek-V4.1 limits of the checkpoint config, with the image token ID of its tokenizer.
fn deepseekv41_vision_family(checkpoint: Option<&str>, cwd: &Path) -> VisionFamily {
    let resolved = checkpoint.map(|raw| {
        let path = Path::new(raw);
        if path.is_absolute() { path.to_path_buf() } else { cwd.join(path) }
    });
    let mut family = resolved
        .as_deref()
        .and_then(|dir| super::formats::deepseekv41_config(dir).ok())
        .map_or(crate::vision::DEEPSEEKV41_VISION, |config| config.vision_family());
    if let Some(id) = resolved.as_deref().and_then(crucible_chat::deepseekv41::image_token_id_from_checkpoint) {
        let id = i64::from(id);
        (family.start, family.pad, family.end) = (id, id, id);
    }
    family
}

fn kw_obj<'a>(call: &'a Call<NativeObj>, name: &str) -> Option<&'a NativeObj> {
    match call.get(name) {
        Some(A::Obj(o)) => Some(o),
        _ => None,
    }
}

impl Startup for NativeStartup {
    type Obj = NativeObj;

    fn argv(&self) -> Vec<String> {
        self.argv.clone()
    }
    fn prog(&self) -> String {
        let zero = self.argv.first().cloned().unwrap_or_default();
        let base = zero.rsplit('/').next().unwrap_or("crucible-server").to_string();
        format!("{base} serve")
    }
    fn columns(&self) -> usize {
        if let Some(c) = self.env.get("COLUMNS").and_then(|c| c.trim().parse::<usize>().ok()).filter(|c| *c > 0) {
            return c;
        }
        // SAFETY: TIOCGWINSZ on fd 1 with a valid winsize out pointer.
        let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
        if unsafe { libc::ioctl(1, libc::TIOCGWINSZ, &mut ws) } == 0 && ws.ws_col > 0 {
            return ws.ws_col as usize;
        }
        80
    }
    fn pid(&self) -> i64 {
        std::process::id() as i64
    }
    fn cwd(&self) -> PathBuf {
        #[cfg(test)]
        if let Some(cwd) = &self.cwd_override {
            return cwd.clone();
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"))
    }
    fn uid(&self) -> u32 {
        // SAFETY: geteuid has no preconditions.
        unsafe { libc::geteuid() }
    }
    fn root(&self) -> PathBuf {
        self.env
            .get("CRUCIBLE_ROOT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(crate::version::compile_root)
    }
    fn env(&self, name: &str) -> Option<String> {
        self.env.get(name).cloned()
    }
    fn env_os(&self, name: &str) -> Option<std::ffi::OsString> {
        self.env_os.get(name).cloned()
    }
    fn env_pop(&mut self, name: &str) -> Option<String> {
        // The engine is a child of this process: the name must leave the real environment too.
        std::env::remove_var(name);
        self.env_os.remove(name);
        self.env.remove(name)
    }
    fn env_set(&mut self, name: &str, value: &str) {
        std::env::set_var(name, value);
        self.env_os.insert(name.into(), value.into());
        self.env.insert(name.into(), value.into());
    }
    fn write(&mut self, stream: Stream, text: &str) {
        use std::io::Write;
        match stream {
            Stream::Stderr => crate::conn::stderr_write(text),
            Stream::Stdout => {
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
            }
        }
    }
    fn stderr_is_tty(&self) -> bool {
        std::io::IsTerminal::is_terminal(&std::io::stderr())
    }
    fn stderr_columns(&self) -> Option<usize> {
        super::banner::probe_stderr_columns()
    }
    fn log(&self) -> LogFn {
        Arc::new(|line: &str| crate::conn::stderr_write(&format!("{line}\n")))
    }
    fn container_markers(&mut self) -> Vec<String> {
        super::api_key::CONTAINER_MARKERS.iter().map(|s| s.to_string()).collect()
    }
    fn tower_fault(&mut self, checkpoint: &str) -> R<Option<String>> {
        let path = if checkpoint.starts_with('/') { PathBuf::from(checkpoint) } else { self.cwd().join(checkpoint) };
        Ok(super::formats::tower_fault(&path).map(str::to_string))
    }
    fn set_log_engine_text(&mut self, on: bool) -> R<()> {
        self.log_engine_text = on;
        crate::sched::lines::LOG_ENGINE_TEXT.store(on, Ordering::Relaxed);
        Ok(())
    }
    fn install_stop(&mut self) -> R<NativeObj> {
        INTERRUPTED.store(false, Ordering::SeqCst);
        // SAFETY: sigaction with valid structs; the handler only stores an atomic and calls sigaction.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = stop_handler as extern "C" fn(libc::c_int) as usize;
            let mut term: libc::sigaction = std::mem::zeroed();
            let mut int: libc::sigaction = std::mem::zeroed();
            libc::sigaction(libc::SIGTERM, &action, &mut term);
            libc::sigaction(libc::SIGINT, &action, &mut int);
            Ok(NativeObj::Handlers(Arc::new(OldHandlers { term, int })))
        }
    }
    fn restore_stop(&mut self, old: &NativeObj) -> R<()> {
        if let NativeObj::Handlers(h) = old {
            // SAFETY: the saved sigaction structs of install_stop.
            unsafe {
                libc::sigaction(libc::SIGTERM, &h.term, std::ptr::null_mut());
                libc::sigaction(libc::SIGINT, &h.int, std::ptr::null_mut());
            }
        }
        Ok(())
    }
    fn draft_capture(&mut self, call: Call<NativeObj>) -> R<NativeObj> {
        let dir = match call.args.first() {
            Some(A::Path(s)) | Some(A::V(Value::Str(s))) => {
                if s.starts_with('/') {
                    PathBuf::from(s)
                } else {
                    self.cwd().join(s)
                }
            }
            _ => return Err(Raised::native("ValueError", "draft capture needs a directory path")),
        };
        let mode = kw_str(&call, "mode").unwrap_or_default();
        let max_bytes = match kw_int(&call, "max_bytes") {
            Some(n) if n >= 0 => n as u64,
            Some(_) => return Err(Raised::native("ValueError", "draft capture max_bytes must be non-negative")),
            None => 8u64 << 30,
        };
        let draft_stats = kw_bool(&call, "draft_stats");
        let cap = DraftCapture::new(dir, &mode, max_bytes, draft_stats)
            .map_err(|e| Raised::native(e.kind, e.message))?;
        Ok(NativeObj::Capture(Arc::new(cap)))
    }
    fn capture_mode(&mut self, capture: &NativeObj) -> R<String> {
        match capture {
            NativeObj::Capture(c) => Ok(c.mode().to_string()),
            _ => Err(Raised::native("TypeError", "not a draft capture")),
        }
    }
    fn tokenizer(&mut self, call: Call<NativeObj>) -> R<NativeObj> {
        (self.tokenizer_factory)(&call).map(NativeObj::Tokenizer)
    }
    fn serial_backend(&mut self, call: Call<NativeObj>) -> R<NativeObj> {
        let b = match self.backend_factory {
            Some(f) => f(&call, true)?,
            None => super::native_backend::build_native_backend_with_mode(&call, true, self.engine_explicit)?,
        };
        Ok(NativeObj::Backend(b))
    }
    fn batched_backend(&mut self, call: Call<NativeObj>) -> R<NativeObj> {
        let b = match self.backend_factory {
            Some(f) => f(&call, false)?,
            None => super::native_backend::build_native_backend_with_mode(&call, false, self.engine_explicit)?,
        };
        Ok(NativeObj::Backend(b))
    }
    fn set_engine_explicit(&mut self, explicit: bool) {
        self.engine_explicit = explicit;
    }
    fn set_attr(&mut self, obj: &NativeObj, name: &str, value: Value) -> R<()> {
        match (obj, name, &value) {
            (NativeObj::Backend(b), "draft_detail", Value::Bool(on)) => b.set_draft_detail(*on),
            (NativeObj::Backend(b), "ping_idle_seconds", Value::Float(s)) => b.set_ping_idle_seconds(*s),
            (NativeObj::Server(_), "daemon_threads", _) => {} // each connection thread is detached already
            _ => return Err(Raised::native("AttributeError", format!("cannot set {name}"))),
        }
        Ok(())
    }
    fn vision_settings(&mut self, call: Call<NativeObj>, family: &str) -> R<NativeObj> {
        // dataclasses.asdict(VisionSettings(...)): the value that ServiceOptions.vision holds.
        let template = VisionTemplate::from_name(family);
        let vision_family = if template == VisionTemplate::DeepseekV41 {
            let cwd = self.cwd();
            deepseekv41_vision_family(kw_str(&call, "checkpoint").as_deref(), &cwd)
        } else {
            template.vision_family()
        };
        let mut settings = crate::vision::VisionSettings {
            family: vision_family,
            reorder_tool_results: template.reorders_tool_results(),
            ..crate::vision::VisionSettings::default()
        };
        if let Some(v) = kw_int(&call, "max_pixels") {
            settings.max_pixels = v;
        }
        if let Some(v) = kw_int(&call, "max_images") {
            settings.max_images = v;
        }
        if let Some(v) = kw_int(&call, "max_image_bytes") {
            settings.max_image_bytes = v;
        }
        if let Some(v) = kw_int(&call, "max_image_tokens") {
            settings.max_image_tokens = v;
        }
        Ok(NativeObj::Vision(settings.to_value()))
    }
    fn server_defaults(&mut self, defaults: &super::defaults::PyDefaults) -> R<NativeObj> {
        Ok(NativeObj::Defaults(defaults.native()))
    }
    fn key_gate(&mut self, digest: [u8; 32]) -> R<NativeObj> {
        Ok(NativeObj::KeyGate(Arc::new(NativeKeyGate(digest))))
    }
    fn service(&mut self, call: Call<NativeObj>) -> R<NativeObj> {
        let backend = match call.args.first() {
            Some(A::Obj(NativeObj::Backend(b))) => b.clone(),
            _ => return Err(Raised::native("TypeError", "Service needs a backend")),
        };
        let tokenizer = match call.args.get(1) {
            Some(A::Obj(NativeObj::Tokenizer(t))) => t.clone(),
            _ => return Err(Raised::native("TypeError", "Service needs a tokenizer")),
        };
        let mut o = ServiceOptions {
            model: match call.args.get(2) {
                Some(A::V(Value::Str(s))) => s.clone(),
                _ => "crucible".into(),
            },
            ..ServiceOptions::default()
        };
        o.model_name = kw_str(&call, "model_name").unwrap_or_default();
        o.model_aliases = match call.get("model_aliases") {
            Some(A::Tuple(items)) => items
                .iter()
                .filter_map(|item| match item {
                    A::V(Value::Str(s)) => Some(s.clone()),
                    _ => None,
                })
                .collect(),
            _ => vec![],
        };
        o.clamp_max_tokens = kw_bool(&call, "clamp_max_tokens");
        o.default_thinking = kw_bool(&call, "default_thinking");
        o.max_body_mib = kw_int(&call, "max_body_mib").unwrap_or(1);
        o.thinking_answer_room = kw_int(&call, "thinking_answer_room");
        o.max_thinking_tokens = kw_int(&call, "max_thinking_tokens");
        o.min_thinking_tokens = kw_int(&call, "min_thinking_tokens").unwrap_or(0);
        o.stream_tool_calls = kw_bool_opt(&call, "stream_tool_calls").unwrap_or(o.stream_tool_calls);
        o.end_of_turn_guard = kw_bool_opt(&call, "end_of_turn_guard").unwrap_or(o.end_of_turn_guard);
        o.thinking_loop_guard = kw_bool_opt(&call, "thinking_loop_guard").unwrap_or(o.thinking_loop_guard);
        o.tool_loop_guard = kw_bool_opt(&call, "tool_loop_guard").unwrap_or(o.tool_loop_guard);
        o.tool_call_retry = kw_bool_opt(&call, "tool_call_retry").unwrap_or(o.tool_call_retry);
        o.max_requests_per_client = kw_int(&call, "max_requests_per_client").unwrap_or(0);
        o.vision = match kw_obj(&call, "vision") {
            Some(NativeObj::Vision(v)) => Some(v.clone()),
            _ => None,
        };
        o.default_mtp_prefix = kw_int(&call, "default_mtp_prefix").unwrap_or(crate::request::MTP_WINDOW);
        o.allowed_hosts = match call.get("allowed_hosts") {
            Some(A::Tuple(items)) => Some(
                items
                    .iter()
                    .filter_map(|i| match i {
                        A::Tuple(pair) => match (pair.first(), pair.get(1)) {
                            (Some(A::V(Value::Str(h))), Some(A::V(port))) => {
                                Some((h.clone(), port.as_str().map(str::to_string)))
                            }
                            _ => None,
                        },
                        _ => None,
                    })
                    .collect(),
            ),
            _ => None,
        };
        if let Some(NativeObj::Defaults(d)) = kw_obj(&call, "defaults") {
            o.defaults = d.clone();
        }
        o.client_request_id_header = kw_str(&call, "client_request_id_header").unwrap_or(o.client_request_id_header);
        o.rope_reserve = kw_int(&call, "rope_reserve");
        o.rope_word = kw_str(&call, "rope_word");
        o.lenient_fields = kw_bool_opt(&call, "lenient_fields").unwrap_or(o.lenient_fields);
        o.extend_tool_tails = kw_bool_opt(&call, "extend_tool_tails").unwrap_or(o.extend_tool_tails);
        let api_key = match kw_obj(&call, "api_key") {
            Some(NativeObj::KeyGate(k)) => Some(k.clone()),
            _ => None,
        };
        let capture: Option<Arc<dyn Capture>> = match kw_obj(&call, "capture") {
            Some(NativeObj::Capture(c)) => Some(c.clone()),
            _ => None,
        };
        backend.init_muse_accounting(&|id| tokenizer.decode(&[id]).unwrap_or_default());
        let backend: Arc<dyn Backend> = Arc::new(BackendRef(backend));
        Ok(NativeObj::Service(Arc::new(Service::new(backend, tokenizer, o, api_key, capture, Arc::new(StderrLog)))))
    }
    fn set_identity(
        &mut self,
        service: &NativeObj,
        checkpoint: &str,
        load_seconds: f64,
        runtime_flags: Value,
    ) -> R<()> {
        let NativeObj::Service(service) = service else { return Err(Raised::native("TypeError", "not a service")) };
        let ckpt = std::path::Path::new(checkpoint);
        let resolved = if ckpt.is_absolute() { ckpt.to_path_buf() } else { self.cwd().join(ckpt) };
        let state = Arc::new(crate::identity::IdentityState::new(&resolved, load_seconds, runtime_flags));
        service.set_identity(state);
        Ok(())
    }
    fn advertised_models(&mut self, service: &NativeObj) -> R<Vec<String>> {
        let NativeObj::Service(service) = service else { return Err(Raised::native("TypeError", "not a service")) };
        Ok(service.advertised_models())
    }
    fn handler_for(&mut self, service: &NativeObj) -> R<NativeObj> {
        Ok(service.clone())
    }
    fn bind_server(&mut self, host: super::ip::Ip, port: i64, handler: &NativeObj) -> R<NativeObj> {
        let NativeObj::Service(service) = handler else { return Err(Raised::native("TypeError", "not a handler")) };
        let listener = bind(host, port as u16).map_err(|e| os_raised(&e))?;
        let port = listener.local_addr().map(|a| a.port()).unwrap_or(port as u16);
        let server = Server::new(service.clone());
        Ok(NativeObj::Server(Arc::new(NativeServer {
            server,
            listener: Mutex::new(Some(listener)),
            thread: Mutex::new(None),
            port,
        })))
    }
    fn backend_fit(&mut self, backend: &NativeObj) -> R<Option<MemoryFit>> {
        Ok(backend_of(backend)?.memory_fit())
    }
    fn backend_vocab(&mut self, backend: &NativeObj) -> R<i64> {
        Ok(backend_of(backend)?.model_info_vocab())
    }
    fn backend_output_sampling_ready(&mut self, backend: &NativeObj) -> R<bool> {
        Ok(backend_of(backend)?.output_sampling_ready())
    }
    fn memory_holders_now(&mut self, backend: &NativeObj) -> R<Option<Vec<Holder>>> {
        let mut exclude = vec![self.pid()];
        exclude.extend(backend_of(backend)?.pid());
        Ok(Some(memory_fit::memory_holders_now(&exclude, std::path::Path::new("/proc"), self.uid())))
    }
    fn session_facts(&mut self, backend: &NativeObj) -> R<(Option<i64>, Option<i64>)> {
        let b = backend_of(backend)?;
        Ok((b.session_pair().map(|p| p.1), crate::pyval::as_int(Some(&b.context()))))
    }
    fn update_check(&mut self, version: &str, _label: &str, disabled: bool) -> R<()> {
        if disabled
            || super::update_check::is_env_disabled_with(|k| self.env.get(k).cloned())
            || super::update_check::process_already_checked()
        {
            return Ok(());
        }
        super::update_check::mark_process_checked();
        let opts = super::update_check::UpdateCheckOptions { disabled, ..Default::default() };
        if let Some(info) = super::update_check::check_for_update_with_now(
            version,
            &opts,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
        ) {
            let installed_tag = super::update_check::SemVer::parse(version)
                .map(super::update_check::SemVer::tag_string)
                .unwrap_or_else(|| version.to_string());
            crate::conn::stderr_write(&format!(
                "crucible: update available {} (installed {installed_tag}); run 'crucible update'\n",
                info.tag
            ));
        }
        Ok(())
    }
    fn watch_target(&mut self, backend: &NativeObj, server: &NativeObj) -> Arc<dyn WatchTarget> {
        Arc::new(NativeWatch { backend: backend_of(backend).ok(), server: server_of(server).ok() })
    }
    fn serve_forever(&mut self, server: &NativeObj) -> R<()> {
        let s = server_of(server)?;
        let listener = s.listener.lock().unwrap_or_else(|e| e.into_inner()).take();
        let Some(listener) = listener else { return Err(Raised::native("OSError", "the server is closed")) };
        let serving = s.server.clone();
        let handle = std::thread::Builder::new()
            .name("http-accept".into())
            .spawn(move || serving.serve(listener))
            .map_err(|e| os_raised(&e))?;
        *s.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        wait_for_server_thread(&s)
    }
    fn server_close(&mut self, server: &NativeObj) -> R<()> {
        let s = server_of(server)?;
        s.server.stop.store(true, Ordering::SeqCst);
        if let Some(identity) = s.server.service.identity() {
            identity.stop();
        }
        let joined = join(&s);
        if let Some(identity) = s.server.service.identity() {
            identity.stop();
        }
        s.listener.lock().unwrap_or_else(|e| e.into_inner()).take();
        joined
    }
    fn close(&mut self, obj: &NativeObj) -> R<()> {
        match obj {
            NativeObj::Backend(b) => b.close(),
            NativeObj::Capture(c) => {
                c.close().map_err(|e| Raised::native(e.kind, e.message))?;
            }
            _ => {}
        }
        Ok(())
    }
}

fn wait_for_server_thread(s: &NativeServer) -> R<()> {
    loop {
        if INTERRUPTED.load(Ordering::SeqCst) {
            s.server.stop.store(true, Ordering::SeqCst);
            join(s)?;
            return Err(Raised { class: Class::KeyboardInterrupt, ..Raised::native("KeyboardInterrupt", "") });
        }
        let done = s.thread.lock().map(|t| t.as_ref().is_none_or(|h| h.is_finished())).unwrap_or(true);
        if done {
            join(s)?;
            if !s.server.stop.load(Ordering::SeqCst) {
                return Err(Raised::native("RuntimeError", "the HTTP listener thread stopped unexpectedly"));
            }
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

fn join(s: &NativeServer) -> R<()> {
    let handle = s.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(h) = handle {
        if h.join().is_err() {
            crate::conn::stderr_write("server error: the HTTP listener thread panicked\n");
            return Err(Raised::native("RuntimeError", "the HTTP listener thread panicked"));
        }
    }
    Ok(())
}

/// The HTTP Backend of a ServeBackend.
struct BackendRef(Arc<dyn ServeBackend>);

impl Backend for BackendRef {
    fn reserve_request_id(&self) -> Option<u64> {
        self.0.reserve_request_id()
    }
    fn submit(
        &self,
        ids: &[i64],
        request: &crate::request::Request,
        options: &crucible_chat::Dict,
    ) -> crate::error::Res<crate::traits::JobRef> {
        self.0.submit(ids, request, options)
    }
    fn submit_checked(
        &self,
        ids: &[i64],
        request: &crate::request::Request,
        options: &crucible_chat::Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> crate::error::Res<crate::traits::JobRef> {
        self.0.submit_checked(ids, request, options, gone)
    }
    fn submit_choices(
        &self,
        ids: &[i64],
        requests: &[crate::request::Request],
        options: &crucible_chat::Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> crate::error::Res<Vec<crate::traits::JobRef>> {
        self.0.submit_choices(ids, requests, options, gone)
    }
    fn choice_slots(&self) -> i64 {
        self.0.choice_slots()
    }
    fn has_continue_job(&self) -> bool {
        self.0.has_continue_job()
    }
    fn continue_job(
        &self,
        first: &crate::traits::JobRef,
        ids: &[i64],
        request: &crate::request::Request,
        options: &crucible_chat::Dict,
    ) -> crate::error::Res<crate::traits::JobRef> {
        self.0.continue_job(first, ids, request, options)
    }
    fn continue_job_checked(
        &self,
        first: &crate::traits::JobRef,
        ids: &[i64],
        request: &crate::request::Request,
        options: &crucible_chat::Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> crate::error::Res<crate::traits::JobRef> {
        self.0.continue_job_checked(first, ids, request, options, gone)
    }
    fn context(&self) -> Value {
        self.0.context()
    }
    fn session_counts(&self) -> Option<Value> {
        self.0.session_counts()
    }
    fn health_load(&self) -> crate::traits::Load {
        self.0.health_load()
    }
    fn fatal(&self) -> Value {
        self.0.fatal()
    }
    fn disk_progress_at(&self) -> f64 {
        self.0.disk_progress_at()
    }
    fn trace_since(&self, since: f64) -> crate::error::Res<Value> {
        self.0.trace_since(since)
    }
    fn ablate_request(&self) -> bool {
        self.0.ablate_request()
    }
    fn loop_request(&self) -> bool {
        self.0.loop_request()
    }
    fn loop_max_passes(&self) -> i64 {
        self.0.loop_max_passes()
    }
    fn loop_pass_banks(&self) -> i64 {
        self.0.loop_pass_banks()
    }
    fn loop_ctx(&self) -> i64 {
        self.0.loop_ctx()
    }
    fn constraint_ready(&self) -> bool {
        self.0.constraint_ready()
    }
    fn sampling_limits(&self) -> crate::traits::SamplingLimits {
        self.0.sampling_limits()
    }
    fn output_sampling_ready(&self) -> bool {
        self.0.output_sampling_ready()
    }
    fn model_vocab(&self) -> crate::error::Res<i64> {
        self.0.model_vocab()
    }
    fn model_info_vocab(&self) -> i64 {
        self.0.model_info_vocab()
    }
    fn record_finish_outcome(&self, session_key: u64, finish_reason: &str) {
        self.0.record_finish_outcome(session_key, finish_reason);
    }
    fn kv_pool_snapshot(&self) -> Option<crucible_chat::Dict> {
        self.0.kv_pool_snapshot()
    }
    fn pending_tokens(&self) -> i64 {
        self.0.pending_tokens()
    }
    fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
        self.0.prom_counters()
    }
    fn kv_pool_release(&self, target_segments: u32) -> crate::error::Res<Option<crucible_chat::Dict>> {
        self.0.kv_pool_release(target_segments)
    }
    fn experimental_pro(&self) -> Option<(&crate::Dict, f64, bool)> {
        self.0.experimental_pro()
    }
    fn engine_identity(&self) -> Option<crate::traits::EngineIdentity> {
        self.0.engine_identity()
    }
}

/// The watchdog's reads of a native backend and server.
struct NativeWatch {
    backend: Option<Arc<dyn ServeBackend>>,
    server: Option<Arc<NativeServer>>,
}

fn missing() -> Fault {
    Fault { kind: "AttributeError".into(), text: "no backend".into() }
}

impl WatchTarget for NativeWatch {
    fn fatal(&self) -> Result<Fatal, Fault> {
        let v = self.backend.as_ref().ok_or_else(missing)?.fatal();
        Ok(match v {
            Value::Str(s) => Fatal { truthy: !s.is_empty(), text: s, is_str: true },
            Value::Null => Fatal { truthy: false, text: "None".into(), is_str: false },
            other => Fatal { truthy: other.truthy(), text: crate::api::py_str(&other), is_str: false },
        })
    }
    fn ping_op(&self) -> Result<bool, Fault> {
        Ok(self.backend.as_ref().ok_or_else(missing)?.ping_op())
    }
    fn awaiting(&self) -> Result<bool, Fault> {
        Ok(self.backend.as_ref().ok_or_else(missing)?.awaiting())
    }
    fn process_state(&self) -> Result<Option<String>, Fault> {
        Ok(self.backend.as_ref().ok_or_else(missing)?.pid().and_then(super::sd_notify::proc_state))
    }
    fn last_event_at(&self) -> Result<f64, Fault> {
        Ok(self.backend.as_ref().ok_or_else(missing)?.last_event_at())
    }
    fn disk_progress_at(&self) -> Result<f64, Fault> {
        Ok(self.backend.as_ref().ok_or_else(missing)?.disk_progress_at())
    }
    fn silence_detail(&self) -> Option<String> {
        self.backend.as_ref()?.silence_detail()
    }
    fn session_counts(&self) -> Result<(String, String), Fault> {
        match self.backend.as_ref().ok_or_else(missing)?.session_pair() {
            Some((busy, total)) => Ok((busy.to_string(), total.to_string())),
            None => Err(Fault { kind: "TypeError".into(), text: "cannot unpack non-iterable NoneType object".into() }),
        }
    }
    fn exit_code(&self, seconds: f64) -> Option<i64> {
        self.backend.as_ref()?.exit_code(seconds)
    }
    fn server_port(&self) -> Option<String> {
        self.server.as_ref().map(|s| s.port.to_string()).filter(|p| p != "0")
    }
    fn http_alive_at(&self) -> Result<Option<f64>, Fault> {
        Ok(self.server.as_ref().map(|s| s.server.alive_at()))
    }
    fn shutdown(&self) -> Result<(), Fault> {
        if let Some(s) = &self.server {
            s.server.stop.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
}

/// `crucible-server serve ...`: the exit code of the native main().
pub fn serve(argv: Vec<String>) -> i32 {
    let mut s = NativeStartup::new(argv);
    match super::run::main(&mut s) {
        super::startup::Flow::Return(code) | super::startup::Flow::Exit(code) => code,
        super::startup::Flow::Raise(raised) => {
            crate::conn::stderr_write(&format!(
                "Traceback (most recent call last):\n{}: {}\n",
                raised.kind, raised.text
            ));
            1
        }
    }
}

#[cfg(test)]
mod tests {
    //! The native start end to end with a fake tokenizer and a fake engine (the server/tests/test_engine_exit.py path):
    //! the engine stops, the watchdog shuts the HTTP loop down, main() returns 3 and the port is free again.
    use super::*;
    use crate::error::Res;
    use crate::request::Request;
    use crate::traits::{JobRef, StreamState};
    use std::time::{Duration, Instant};

    struct FakeTokenizer;

    impl Tokenizer for FakeTokenizer {
        fn has(&self, _name: &str) -> bool {
            false
        }
        fn flag(&self, _name: &str) -> bool {
            false
        }
        fn encode(&self, _request: &Request) -> Res<Vec<i64>> {
            Ok(vec![1])
        }
        fn encode_images(&self, _request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
            Ok((vec![1], vec![]))
        }
        fn render_chat(&self, _request: &Request) -> Res<String> {
            Ok(String::new())
        }
        fn stream(&self) -> Res<StreamState> {
            Ok(StreamState::Value(Value::Null))
        }
        fn step(&self, _stream: &StreamState, _token: i64) -> Res<String> {
            Ok(String::new())
        }
        fn decode(&self, _ids: &[i64]) -> Res<String> {
            Ok(String::new())
        }
    }

    /// Whether the next fake engine stops 300 ms after it starts (else it runs until close).
    static ENGINE_STOPS: AtomicBool = AtomicBool::new(true);
    static ENGINE_CLOSED: AtomicBool = AtomicBool::new(false);
    static DRAFT_DETAIL_SET: AtomicBool = AtomicBool::new(false);

    struct FakeEngine {
        started: Instant,
        stops: bool,
    }

    impl Backend for FakeEngine {
        fn submit(&self, _ids: &[i64], _request: &Request, _options: &crucible_chat::Dict) -> Res<JobRef> {
            Err(crate::error::Fail::unexpected("RuntimeError", "the fake engine takes no jobs"))
        }
        fn submit_checked(
            &self,
            ids: &[i64],
            request: &Request,
            options: &crucible_chat::Dict,
            gone: &mut dyn FnMut() -> bool,
        ) -> Res<JobRef> {
            if gone() {
                return Err(crate::error::Fail::Gone("BrokenPipeError"));
            }
            self.submit(ids, request, options)
        }
        fn continue_job_checked(
            &self,
            _first: &JobRef,
            ids: &[i64],
            request: &Request,
            options: &crucible_chat::Dict,
            gone: &mut dyn FnMut() -> bool,
        ) -> Res<JobRef> {
            self.submit_checked(ids, request, options, gone)
        }
        fn context(&self) -> Value {
            Value::Int(512)
        }
        fn fatal(&self) -> Value {
            if self.stops && self.started.elapsed() > Duration::from_millis(300) {
                Value::str("The engine stopped. Check its stderr log.")
            } else {
                Value::Null
            }
        }
    }

    impl ServeBackend for FakeEngine {
        fn last_event_at(&self) -> f64 {
            crate::pyval::monotonic()
        }
        fn ping_op(&self) -> bool {
            true
        }
        fn awaiting(&self) -> bool {
            false
        }
        fn pid(&self) -> Option<i64> {
            None
        }
        fn exit_code(&self, _seconds: f64) -> Option<i64> {
            Some(-9)
        }
        fn memory_fit(&self) -> Option<MemoryFit> {
            None
        }
        fn session_pair(&self) -> Option<(i64, i64)> {
            Some((0, 1))
        }
        fn set_draft_detail(&self, on: bool) {
            DRAFT_DETAIL_SET.store(on, Ordering::SeqCst);
        }
        fn set_ping_idle_seconds(&self, _seconds: f64) {}
        fn close(&self) {
            ENGINE_CLOSED.store(true, Ordering::SeqCst);
        }
    }

    fn fake_tokenizer(_: &Call<NativeObj>) -> R<Arc<dyn Tokenizer>> {
        Ok(Arc::new(FakeTokenizer))
    }

    fn fake_engine(call: &Call<NativeObj>, serial: bool) -> R<Arc<dyn ServeBackend>> {
        assert!(!serial);
        assert!(matches!(call.get("streams"), Some(A::V(Value::Int(1)))));
        Ok(Arc::new(FakeEngine { started: Instant::now(), stops: ENGINE_STOPS.load(Ordering::SeqCst) }))
    }

    #[test]
    fn the_native_factories_reject_missing_arguments() {
        let e = super::super::native_tokenizer::build_native_tokenizer(&Call::new(vec![])).err().unwrap();
        assert_eq!(e.kind, "TypeError");
        assert_eq!(e.class, Class::Exception);
        let b = super::super::native_backend::build_native_backend(&Call::new(vec![]), false).err().unwrap();
        assert_eq!(b.kind, "TypeError");
        assert_eq!(b.class, Class::Exception);
    }

    #[test]
    fn listen_queue_fits_a_full_stream_wave_before_accept() {
        let listener = bind(super::super::ip::Ip::V4(u32::from(std::net::Ipv4Addr::LOCALHOST)), 0).unwrap();
        let addr = listener.local_addr().unwrap();
        // Keep all connections pending. A five-entry listen queue drops SYNs during this burst.
        let sockets: Vec<_> = (0..16)
            .map(|_| std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap())
            .collect();
        assert_eq!(sockets.len(), 16);
    }

    /// The defaults of the trait do not look at the client, so the wrapper must forward each checked call.
    #[test]
    fn the_http_backend_passes_the_look_at_the_client_to_the_engine() {
        let backend = BackendRef(Arc::new(FakeEngine { started: Instant::now(), stops: false }));
        let (request, options) = (Request::new("completion", "crucible", 1, 0), crucible_chat::Dict::new());
        let first: JobRef = crate::sched::job::SchedJob::new(crucible_chat::Dict::new());
        let mut looks = 0;
        let mut gone = || {
            looks += 1;
            true
        };
        let submitted = backend.submit_checked(&[1], &request, &options, &mut gone);
        assert!(matches!(submitted, Err(crate::error::Fail::Gone(_))));
        let continued = backend.continue_job_checked(&first, &[1], &request, &options, &mut gone);
        assert!(matches!(continued, Err(crate::error::Fail::Gone(_))));
        assert_eq!(looks, 2);
    }

    fn free_port() -> u16 {
        // Pick a distinct free port outside the kernel ephemeral range (32768..60999) without calling listen(), and
        // with SO_REUSEADDR set so a concurrent test's fork()->execve() window cannot keep the probe port listening or
        // cause EADDRINUSE when bind() opens it next.
        static NEXT_OFFSET: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
        let base = 20000 + (std::process::id() % 7000) as u16;
        for _ in 0..1000u16 {
            let offset = NEXT_OFFSET.fetch_add(1, Ordering::Relaxed) % 2000;
            let candidate = base + offset;
            // SAFETY: probe socket closed immediately; SO_REUSEADDR without listen() avoids holding a LISTEN socket.
            let ok = unsafe {
                let fd = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
                if fd < 0 {
                    false
                } else {
                    let one: libc::c_int = 1;
                    let _ = libc::setsockopt(
                        fd,
                        libc::SOL_SOCKET,
                        libc::SO_REUSEADDR,
                        (&one as *const libc::c_int).cast(),
                        std::mem::size_of::<libc::c_int>() as libc::socklen_t,
                    );
                    let mut addr: libc::sockaddr_in = std::mem::zeroed();
                    addr.sin_family = libc::AF_INET as libc::sa_family_t;
                    addr.sin_port = candidate.to_be();
                    addr.sin_addr.s_addr = u32::from_be_bytes([127, 0, 0, 1]).to_be();
                    let rc = libc::bind(
                        fd,
                        (&addr as *const libc::sockaddr_in).cast(),
                        std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
                    );
                    libc::close(fd);
                    rc == 0
                }
            };
            if ok {
                return candidate;
            }
        }
        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    fn assert_port_free(port: u16) {
        // Under parallel tests, a concurrent Command::spawn() fork()->execve() window can hold a CLOEXEC copy of the
        // closed listener fd for a few milliseconds; retry briefly so only a genuinely leaked listener fails.
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match TcpListener::bind(("127.0.0.1", port)) {
                Ok(_) => return,
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("port {port} stayed bound after server stop: {e}"),
            }
        }
    }

    fn run_once(stops: bool, port: u16) -> crate::cli::startup::Flow {
        ENGINE_STOPS.store(stops, Ordering::SeqCst);
        ENGINE_CLOSED.store(false, Ordering::SeqCst);
        let argv = ["crucible-server", "/nonexistent-checkpoint", "--no-update-check", "--port", &port.to_string()];
        let mut s = NativeStartup::new(argv.iter().map(|a| a.to_string()).collect());
        s.tokenizer_factory = fake_tokenizer;
        s.backend_factory = Some(fake_engine);
        crate::cli::run::main(&mut s)
    }

    fn sigterm_action() -> usize {
        // SAFETY: a query of the current action into a zeroed struct.
        unsafe {
            let mut now: libc::sigaction = std::mem::zeroed();
            libc::sigaction(libc::SIGTERM, std::ptr::null(), &mut now);
            now.sa_sigaction
        }
    }

    static NATIVE_RUN_LOCK: Mutex<()> = Mutex::new(());

    /// One test for both paths: the stop handler is process-wide, so the two starts must not overlap.
    #[test]
    fn the_native_server_stops_on_an_engine_stop_and_on_sigterm() {
        let _guard = NATIVE_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // The engine stops: exit 3 (test_engine_exit.py), the engine is closed, and the port is free again.
        let port = free_port();
        assert_eq!(run_once(true, port), crate::cli::startup::Flow::Return(3));
        assert!(ENGINE_CLOSED.load(Ordering::SeqCst));
        assert_port_free(port);
        // SIGTERM (REPORT C #8): the stop, exit 0, and the old handler comes back.
        let before = sigterm_action();
        let handler_addr = stop_handler as extern "C" fn(libc::c_int) as usize;
        let port = free_port();
        let done = Arc::new(AtomicBool::new(false));
        let done_k = done.clone();
        let killer = std::thread::spawn(move || {
            // Wait for both our stop_handler installation and the bound listener before sending SIGTERM.
            let deadline = Instant::now() + Duration::from_secs(30);
            while !done_k.load(Ordering::SeqCst) {
                if sigterm_action() == handler_addr && std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                    // SAFETY: stop_handler is confirmed installed in this process.
                    unsafe { libc::kill(libc::getpid(), libc::SIGTERM) };
                    return;
                }
                assert!(Instant::now() < deadline, "the server did not listen");
                std::thread::yield_now();
            }
        });
        let flow = run_once(false, port);
        done.store(true, Ordering::SeqCst);
        killer.join().unwrap();
        assert_eq!(flow, crate::cli::startup::Flow::Return(0));
        assert!(ENGINE_CLOSED.load(Ordering::SeqCst));
        assert_eq!(sigterm_action(), before);
        assert_port_free(port);
    }

    /// Review R1 C1: NativeStartup::vision_settings must produce a dict that VisionSettings::from_value accepts.
    #[test]
    fn vision_settings_round_trips_through_vision_module() {
        let mut s = NativeStartup::new(vec!["crucible-server".into()]);
        for family in ["qwen", "hy4", "glm5next", "deepseekv41", "nemochonk", "flashnext"] {
            let mut call = Call::new(vec![]);
            call.kwargs.push(("max_pixels".into(), A::V(Value::Int(1_000_000))));
            call.kwargs.push(("max_images".into(), A::V(Value::Int(4))));
            call.kwargs.push(("max_image_bytes".into(), A::V(Value::Int(8_000_000))));
            call.kwargs.push(("max_image_tokens".into(), A::V(Value::Int(2048))));
            let NativeObj::Vision(v) = s.vision_settings(call, family).expect("vision_settings") else {
                panic!("expected NativeObj::Vision");
            };
            let parsed = crate::vision::VisionSettings::from_value(&v)
                .unwrap_or_else(|e| panic!("VisionSettings::from_value failed for {family}: {e}"));
            assert_eq!(parsed.max_pixels, 1_000_000);
            assert_eq!(parsed.max_images, 4);
            let want = match family {
                "hy4" => crate::vision::HY4_VISION,
                "glm5next" => crate::vision::GLM5NEXT_VISION,
                "nemochonk" => crate::vision::NEMOCHONK_VISION,
                "deepseekv41" => crate::vision::DEEPSEEKV41_VISION,
                _ => crate::vision::QWEN_VISION,
            };
            assert_eq!(parsed.family, want);
            assert_eq!(parsed.reorder_tool_results, matches!(family, "qwen" | "glm5next" | "deepseekv41" | "nemochonk"));
        }
    }

    #[test]
    fn output_sampling_preset_exits_2_when_engine_lacks_support() {
        let _guard = NATIVE_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ENGINE_STOPS.store(false, Ordering::SeqCst);
        ENGINE_CLOSED.store(false, Ordering::SeqCst);
        let port = free_port();
        let argv = [
            "crucible-server",
            "/nonexistent-checkpoint",
            "--no-update-check",
            "--output-sampling-preset",
            "vendor-non-thinking",
            "--port",
            &port.to_string(),
        ];
        let mut s = NativeStartup::new(argv.iter().map(|a| a.to_string()).collect());
        s.tokenizer_factory = fake_tokenizer;
        s.backend_factory = Some(fake_engine);
        assert_eq!(crate::cli::run::main(&mut s), crate::cli::startup::Flow::Return(2));
        assert!(ENGINE_CLOSED.load(Ordering::SeqCst));
    }

    #[test]
    fn draft_capture_and_stats_start_through_cli_and_release_lock_on_exit() {
        let _guard = NATIVE_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ENGINE_STOPS.store(true, Ordering::SeqCst);
        ENGINE_CLOSED.store(false, Ordering::SeqCst);
        DRAFT_DETAIL_SET.store(false, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!("crucible-native-dc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let port = free_port();
        let dir_s = dir.to_string_lossy().into_owned();
        let argv = [
            "crucible-server",
            "/nonexistent-checkpoint",
            "--no-update-check",
            "--draft-capture",
            &dir_s,
            "--draft-stats",
            "--port",
            &port.to_string(),
        ];
        let mut s = NativeStartup::new(argv.iter().map(|a| a.to_string()).collect());
        s.tokenizer_factory = fake_tokenizer;
        s.backend_factory = Some(fake_engine);
        assert_eq!(crate::cli::run::main(&mut s), crate::cli::startup::Flow::Return(3));
        assert!(ENGINE_CLOSED.load(Ordering::SeqCst));
        assert!(DRAFT_DETAIL_SET.load(Ordering::SeqCst));
        assert!(dir.join(".gitignore").exists());
        assert!(dir.join(".lock").exists());
        // Lock was released cleanly on exit: another DraftCapture can acquire it immediately.
        let cap = DraftCapture::new(dir.clone(), "counts", 8u64 << 30, true).expect("lock released");
        // While held, a second CLI start exits 2 (lock contention).
        let port2 = free_port();
        let argv2 = [
            "crucible-server",
            "/nonexistent-checkpoint",
            "--no-update-check",
            "--draft-capture",
            &dir_s,
            "--draft-stats",
            "--port",
            &port2.to_string(),
        ];
        let mut s2 = NativeStartup::new(argv2.iter().map(|a| a.to_string()).collect());
        s2.tokenizer_factory = fake_tokenizer;
        s2.backend_factory = Some(fake_engine);
        assert_eq!(crate::cli::run::main(&mut s2), crate::cli::startup::Flow::Return(2));
        cap.close().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn backend_ref_forwards_record_finish_outcome_to_inner_serve_backend() {
        use std::sync::Mutex;
        struct OutcomeSpy(Mutex<Vec<(u64, String)>>);
        impl Backend for OutcomeSpy {
            fn submit(
                &self,
                _ids: &[i64],
                _request: &crate::request::Request,
                _options: &crucible_chat::Dict,
            ) -> crate::error::Res<crate::traits::JobRef> {
                unreachable!()
            }
            fn reserve_request_id(&self) -> Option<u64> {
                Some(9)
            }
            fn record_finish_outcome(&self, session_key: u64, finish_reason: &str) {
                self.0.lock().unwrap().push((session_key, finish_reason.to_string()));
            }
            fn kv_pool_snapshot(&self) -> Option<crucible_chat::Dict> {
                Some(crate::dict! {"object" => "crucible.kv_pool", "supported" => true})
            }
            fn pending_tokens(&self) -> i64 {
                42
            }
            fn disk_progress_at(&self) -> f64 {
                7.5
            }
            fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
                crate::metrics_prom::CounterSnapshot { requests: 7, prompt_tokens: 11, ..Default::default() }
            }
            fn kv_pool_release(&self, target: u32) -> crate::error::Res<Option<crucible_chat::Dict>> {
                Ok(Some(crate::dict! {"target_segments" => i64::from(target)}))
            }
        }
        impl ServeBackend for OutcomeSpy {
            fn last_event_at(&self) -> f64 {
                0.0
            }
            fn ping_op(&self) -> bool {
                false
            }
            fn awaiting(&self) -> bool {
                false
            }
            fn pid(&self) -> Option<i64> {
                None
            }
            fn exit_code(&self, _seconds: f64) -> Option<i64> {
                None
            }
            fn memory_fit(&self) -> Option<MemoryFit> {
                None
            }
            fn session_pair(&self) -> Option<(i64, i64)> {
                Some((0, 2))
            }
            fn set_draft_detail(&self, _on: bool) {}
            fn set_ping_idle_seconds(&self, _seconds: f64) {}
            fn close(&self) {}
        }
        let spy = Arc::new(OutcomeSpy(Mutex::new(Vec::new())));
        let wrapped: Arc<dyn Backend> = Arc::new(BackendRef(spy.clone()));
        wrapped.record_finish_outcome(777, "tool_calls");
        wrapped.record_finish_outcome(777, "stop");
        assert_eq!(
            *spy.0.lock().unwrap(),
            vec![(777, "tool_calls".to_string()), (777, "stop".to_string())]
        );
        let snap = wrapped.kv_pool_snapshot().expect("BackendRef must forward kv_pool_snapshot");
        assert_eq!(snap.get("object").and_then(Value::as_str), Some("crucible.kv_pool"));
        assert_eq!(wrapped.reserve_request_id(), Some(9), "BackendRef must forward reserve_request_id");
        assert_eq!(wrapped.pending_tokens(), 42, "BackendRef must forward pending_tokens");
        assert_eq!(wrapped.disk_progress_at(), 7.5, "BackendRef must forward disk_progress_at");
        assert_eq!(NativeWatch { backend: Some(spy), server: None }.disk_progress_at(), Ok(7.5));
        let counters = wrapped.prom_counters();
        assert_eq!(counters.requests, 7, "BackendRef must forward prom_counters");
        assert_eq!(counters.prompt_tokens, 11, "BackendRef must forward prom_counters");
        let released = wrapped.kv_pool_release(3).ok().flatten().expect("BackendRef must forward kv_pool_release");
        assert!(matches!(released.get("target_segments"), Some(Value::Int(3))));
    }

    #[test]
    fn uma_cli_01_accept_thread_panic_propagates_as_fatal_error() {
        let _guard = NATIVE_RUN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let service = Arc::new(Service::new(
            Arc::new(FakeEngine { started: Instant::now(), stops: false }),
            Arc::new(FakeTokenizer),
            crate::service::ServiceOptions::default(),
            None,
            None,
            Arc::new(StderrLog),
        ));
        let server = Server::new(service);
        let panicked_thread = std::thread::spawn(|| panic!("simulated accept-thread panic"));
        let native_server = NativeServer {
            server,
            listener: Mutex::new(None),
            thread: Mutex::new(Some(panicked_thread)),
            port: 0,
        };
        let err = wait_for_server_thread(&native_server)
            .expect_err("accept-thread panic must propagate as fatal error instead of Ok(())");
        assert_eq!(err.class, Class::Exception);
        assert_eq!(err.kind, "RuntimeError");
        assert!(err.text.contains("panicked"), "{err:?}");
    }

    #[cfg(unix)]
    #[test]
    fn cru_l2_deepseekv41_vision_family_rejects_fifo_and_reads_lightweight_image_token_id() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::mpsc;

        let base = std::env::temp_dir().join(format!("crucible-cru2-native-dsv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();

        // 1. FIFO tokenizer.json must not block deepseekv41_vision_family.
        let d_fifo = base.join("fifo-ckpt");
        std::fs::create_dir_all(&d_fifo).unwrap();
        let fifo = d_fifo.join("tokenizer.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let d_fifo_s = d_fifo.to_string_lossy().into_owned();
        let base_c = base.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(deepseekv41_vision_family(Some(&d_fifo_s), &base_c));
        });
        let fam = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(std::fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("deepseekv41_vision_family blocked on FIFO tokenizer.json");
            }
        };
        assert_eq!(fam, crate::vision::DEEPSEEKV41_VISION);

        // 2. Relative checkpoint path resolves against self.cwd() and extracts image_token_id without full BPE load.
        let d_light = base.join("rel-ckpt");
        std::fs::create_dir_all(&d_light).unwrap();
        std::fs::write(
            d_light.join("config.json"),
            r#"{"model_type":"deepseek_v41","image_token_id":10,"text_config":{"model_type":"deepseek_v41_text","vocab_size":129280},"vision_config":{"model_type":"deepseek_v41_vision","patch_size":14,"downsample_ratio":3,"max_image_tokens":512}}"#,
        )
        .unwrap();
        std::fs::write(
            d_light.join("tokenizer.json"),
            format!(
                r#"{{"added_tokens":[{{"id":10,"content":"{}"}}]}}"#,
                crucible_chat::deepseekv41::IMAGE
            ),
        )
        .unwrap();
        let mut s = NativeStartup::new(vec!["crucible-server".into()]);
        s.set_cwd_for_test(base.clone());
        let mut call = Call::new(vec![]);
        call.kwargs.push(("checkpoint".into(), A::V(Value::str("rel-ckpt"))));
        let NativeObj::Vision(val) = s.vision_settings(call, "deepseekv41").expect("vision_settings") else {
            panic!("expected NativeObj::Vision");
        };
        let parsed = crate::vision::VisionSettings::from_value(&val).expect("parse vision settings");
        assert_eq!(parsed.family.layout, crate::vision::VisionLayout::DeepseekV41);
        assert_eq!(parsed.family.pad, 10);
        assert_eq!(parsed.family.per_image_max_tokens, 512);

        let _ = std::fs::remove_dir_all(&base);
    }
}
