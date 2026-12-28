//! server/sd_notify.py: systemd notify and watchdog (design wp-service s2).
//!
//! Notifier sends text datagrams to NOTIFY_SOCKET. Watchdog is a thread that feeds the systemd watchdog only while the
//! engine and the HTTP loop make progress, and that ends the server when the engine has stopped (exit code 3).
use std::os::unix::net::{SocketAddr, UnixDatagram};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// ENV_NAMES
pub const ENV_NAMES: [&str; 3] = ["NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID"];
/// CHECK_SECONDS: the watchdog thread looks at the backend this often.
pub const CHECK_SECONDS: f64 = 1.0;
/// HTTP_STALL_SECONDS: the HTTP loop sets http_alive_at each 0.5 s.
pub const HTTP_STALL_SECONDS: f64 = 10.0;
/// STATUS_SECONDS: the status line period when systemd sets no watchdog.
pub const STATUS_SECONDS: f64 = 10.0;
/// ALIVE_STATES: /proc stat field 3 of an engine that can still run (T, t, Z, X cannot).
pub const ALIVE_STATES: [&str; 3] = ["R", "S", "D"];
/// GENERIC_FATAL: backend.py's text when the engine closed its output.
pub const GENERIC_FATAL: &str = "The engine stopped. Check its stderr log.";

pub type LogFn = Arc<dyn Fn(&str) + Send + Sync>;

/// The Python name of an OSError subclass for an errno (error.__class__.__name__).
pub fn os_error_name(errno: Option<i32>) -> &'static str {
    match errno {
        Some(libc::ENOENT) => "FileNotFoundError",
        Some(libc::ECONNREFUSED) => "ConnectionRefusedError",
        Some(libc::EACCES) | Some(libc::EPERM) => "PermissionError",
        Some(libc::ECONNRESET) => "ConnectionResetError",
        Some(libc::ECONNABORTED) => "ConnectionAbortedError",
        Some(libc::EPIPE) | Some(libc::ESHUTDOWN) => "BrokenPipeError",
        Some(libc::EAGAIN) | Some(libc::EALREADY) | Some(libc::EINPROGRESS) => "BlockingIOError",
        Some(libc::ETIMEDOUT) => "TimeoutError",
        Some(libc::ENOTDIR) => "NotADirectoryError",
        Some(libc::EISDIR) => "IsADirectoryError",
        Some(libc::EEXIST) => "FileExistsError",
        Some(libc::EINTR) => "InterruptedError",
        Some(libc::ECHILD) => "ChildProcessError",
        Some(libc::ESRCH) => "ProcessLookupError",
        _ => "OSError",
    }
}

/// What a watchdog sends to: Notifier, or a test stand-in.
pub trait Notify: Send + Sync {
    fn send(&self, text: &str) -> bool;
    fn watchdog_seconds(&self) -> Option<f64>;
    fn enabled(&self) -> bool;
}

#[derive(Clone, Debug, PartialEq)]
enum Address {
    Path(String),
    Abstract(Vec<u8>),
}

/// Notifier: one datagram socket to NOTIFY_SOCKET. A failure logs one line and is ignored: it never stops the server.
pub struct Notifier {
    address: Option<Address>,
    /// Why NOTIFY_SOCKET was not used, or None.
    pub refused: Option<String>,
    pub watchdog_seconds: Option<f64>,
    log: LogFn,
    socket: Mutex<Option<UnixDatagram>>,
    failed: AtomicBool,
}

impl Notifier {
    /// Notifier(): disabled.
    pub fn disabled(log: LogFn) -> Notifier {
        Notifier {
            address: None,
            refused: None,
            watchdog_seconds: None,
            log,
            socket: Mutex::new(None),
            failed: AtomicBool::new(false),
        }
    }

    /// Notifier.from_environ: read the three names and remove them from the environment (\`pop\`), so that the
    /// engine never sees them.
    pub fn from_environ(pop: &mut dyn FnMut(&str) -> Option<String>, pid: i64, log: LogFn) -> Notifier {
        let values: Vec<Option<String>> = ENV_NAMES.iter().map(|n| pop(n)).collect();
        let (mut refused, mut address) = (None, None);
        if let Some(text) = values[0].as_deref().filter(|t| !t.is_empty()) {
            if text.starts_with('@') && text.chars().count() > 1 {
                address = Some(Address::Abstract(text.as_bytes()[1..].to_vec()));
            } else if text.starts_with('/') {
                address = Some(Address::Path(text.into()));
            } else {
                refused = Some("NOTIFY_SOCKET must be a path that starts with / or a name that starts with @".into());
            }
        }
        let mut usec = match values[1].as_deref().filter(|t| !t.is_empty()) {
            Some(t) => super::options::to_int(t).ok().and_then(|a| a.int()),
            None => None,
        };
        if usec.is_some_and(|u| u <= 0) {
            usec = None;
        }
        if let Some(owner) = values[2].as_deref().filter(|o| !o.is_empty()) {
            if owner != pid.to_string() {
                usec = None;
            }
        }
        let mut n = Notifier::disabled(log);
        n.address = address;
        n.refused = refused;
        n.watchdog_seconds = usec.map(|u| u as f64 / 1e6);
        n
    }

    pub fn enabled(&self) -> bool {
        self.address.is_some()
    }

    pub fn send(&self, text: &str) -> bool {
        let Some(address) = &self.address else { return false };
        let result = (|| -> std::io::Result<()> {
            let mut slot = self.socket.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(UnixDatagram::unbound()?);
            }
            let socket = slot.as_ref().expect("just made");
            match address {
                Address::Path(p) => socket.send_to(text.as_bytes(), p).map(|_| ()),
                Address::Abstract(name) => {
                    use std::os::linux::net::SocketAddrExt;
                    let to = SocketAddr::from_abstract_name(name)?;
                    socket.send_to_addr(text.as_bytes(), &to).map(|_| ())
                }
            }
        })();
        match result {
            Ok(()) => true,
            Err(error) => {
                if !self.failed.swap(true, Ordering::SeqCst) {
                    (self.log)(&format!(
                        "notify: cannot send to the systemd socket ({}); the server goes on",
                        os_error_name(error.raw_os_error())
                    ));
                }
                false
            }
        }
    }

    pub fn close(&self) {
        self.socket.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

impl Notify for Notifier {
    fn send(&self, text: &str) -> bool {
        Notifier::send(self, text)
    }
    fn watchdog_seconds(&self) -> Option<f64> {
        self.watchdog_seconds
    }
    fn enabled(&self) -> bool {
        Notifier::enabled(self)
    }
}

/// proc_state: field 3 of /proc/<pid>/stat (R, S, D, T, t, Z, X), or None. The name in field 2 may hold spaces and
/// brackets.
pub fn proc_state(pid: i64) -> Option<String> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    state_of(&text)
}

fn state_of(text: &str) -> Option<String> {
    let rest = match text.rfind(')') {
        Some(i) => &text[i + 1..],
        None => text,
    };
    rest.split_whitespace().next().map(str::to_string)
}

/// signal.Signals(n).name, or None for a number that Python's enum does not name.
pub fn signal_name(n: i64) -> Option<&'static str> {
    const NAMES: [&str; 31] = [
        "SIGHUP",
        "SIGINT",
        "SIGQUIT",
        "SIGILL",
        "SIGTRAP",
        "SIGABRT",
        "SIGBUS",
        "SIGFPE",
        "SIGKILL",
        "SIGUSR1",
        "SIGSEGV",
        "SIGUSR2",
        "SIGPIPE",
        "SIGALRM",
        "SIGTERM",
        "SIGSTKFLT",
        "SIGCHLD",
        "SIGCONT",
        "SIGSTOP",
        "SIGTSTP",
        "SIGTTIN",
        "SIGTTOU",
        "SIGURG",
        "SIGXCPU",
        "SIGXFSZ",
        "SIGVTALRM",
        "SIGPROF",
        "SIGWINCH",
        "SIGIO",
        "SIGPWR",
        "SIGSYS",
    ];
    match n {
        1..=31 => Some(NAMES[(n - 1) as usize]),
        34 => Some("SIGRTMIN"),
        64 => Some("SIGRTMAX"),
        _ => None,
    }
}

/// A Python exception of the watchdog's reads: its class name and text (the "watchdog: Kind: text" line).
#[derive(Clone, Debug, PartialEq)]
pub struct Fault {
    pub kind: String,
    pub text: String,
}

/// backend.fatal as the watchdog reads it: its truth value, str(fatal), and whether it is a str.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Fatal {
    pub truthy: bool,
    pub text: String,
    pub is_str: bool,
}

/// What the watchdog reads from the backend and the HTTP server (duck typed in Python).
pub trait WatchTarget: Send + Sync {
    /// backend.fatal
    fn fatal(&self) -> Result<Fatal, Fault>;
    /// bool(backend.ping_op)
    fn ping_op(&self) -> Result<bool, Fault>;
    /// bool(backend.awaiting)
    fn awaiting(&self) -> Result<bool, Fault>;
    /// proc_state(backend.process.pid)
    fn process_state(&self) -> Result<Option<String>, Fault>;
    /// backend.last_event_at (a number)
    fn last_event_at(&self) -> Result<f64, Fault>;
    /// When a silent engine last made disk progress (sched/engine_wait.rs). 0.0: never.
    fn disk_progress_at(&self) -> Result<f64, Fault> {
        Ok(0.0)
    }
    /// Optional lock-safe diagnostic detail about the stalled engine command and active requests.
    fn silence_detail(&self) -> Option<String> {
        None
    }
    /// busy, total = backend.session_counts(): str() of each
    fn session_counts(&self) -> Result<(String, String), Fault>;
    /// _exit_code(backend.process): the exit code (an int), or None
    fn exit_code(&self, seconds: f64) -> Option<i64>;
    /// getattr(server, "server_port", None): str() of it when it is true, else None
    fn server_port(&self) -> Option<String>;
    /// getattr(server, "http_alive_at", None)
    fn http_alive_at(&self) -> Result<Option<f64>, Fault>;
    /// server.shutdown()
    fn shutdown(&self) -> Result<(), Fault>;
}

/// engine_stopped_line: the one log line of an engine death (E3). It names the exit code, or the signal of a killed
/// engine: the kernel out-of-memory killer sends SIGKILL, and the engine then writes nothing itself.
pub fn engine_stopped_line(fatal: &Fatal, code: Option<i64>, port: Option<&str>, systemd: bool) -> String {
    let mut why: Vec<String> = vec![];
    if fatal.is_str && !fatal.text.is_empty() && fatal.text != GENERIC_FATAL {
        why.push(fatal.text.trim_end_matches('.').to_string());
    }
    match code {
        Some(c) if c < 0 => {
            why.push(format!("killed by signal {}, {}", -c, signal_name(-c).unwrap_or("unknown")));
            if -c == libc::SIGKILL as i64 {
                why.push(
                    "the kernel out-of-memory killer sends this signal: see journalctl -k | grep -i 'out of memory'"
                        .into(),
                );
            }
        }
        Some(c) => why.push(format!("exit code {c}")),
        None => {}
    }
    let then = if systemd {
        "systemd starts it again. To keep it stopped, use the stop command of the launcher; do not kill the engine."
    } else {
        "Check the server log before you start it again."
    };
    let where_ = match port {
        Some(p) => format!(" frees port {p}"),
        None => " frees its port".into(),
    };
    let reason = if why.is_empty() { "no reason given".to_string() } else { why.join("; ") };
    format!(
        "The engine stopped ({reason}). The server exits with code 3 and{where_}. The engine lines above give the cause. \
         {then}"
    )
}

pub type Clock = Arc<dyn Fn() -> f64 + Send + Sync>;
pub type ProcState = Arc<dyn Fn(&dyn WatchTarget) -> Result<Option<String>, Fault> + Send + Sync>;

struct Inner {
    alive_at: f64,
    next_feed: f64,
    reported: bool,
}

/// Watchdog: feeds WATCHDOG=1 each watchdog_seconds / 3 while the engine and the HTTP loop make progress.
///
/// Progress of the engine: any engine line (last_event_at), or the disk reads of a silent engine (disk_progress_at).
/// A backend that sends no ping and has no command in flight also counts as alive while its process is in state R, S
/// or D (this finds SIGSTOP, not a deadlock).
pub struct Watchdog {
    notifier: Arc<dyn Notify>,
    target: Arc<dyn WatchTarget>,
    pub stall_seconds: f64,
    clock: Clock,
    proc_state: ProcState,
    check_seconds: f64,
    log: LogFn,
    fatal_exit: AtomicBool,
    inner: Mutex<Inner>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    done: Arc<(Mutex<bool>, Condvar)>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    feed_seconds: Option<f64>,
    period: f64,
}

pub struct WatchdogOptions {
    pub stall_seconds: f64,
    pub clock: Clock,
    pub proc_state: ProcState,
    pub check_seconds: f64,
    pub log: LogFn,
}

impl WatchdogOptions {
    /// The defaults of Watchdog(...): time.monotonic, proc_state of backend.process.pid, CHECK_SECONDS.
    pub fn new(stall_seconds: f64, log: LogFn) -> WatchdogOptions {
        WatchdogOptions {
            stall_seconds,
            clock: Arc::new(crate::pyval::monotonic),
            proc_state: Arc::new(|t: &dyn WatchTarget| t.process_state()),
            check_seconds: CHECK_SECONDS,
            log,
        }
    }
}

impl Watchdog {
    pub fn new(notifier: Arc<dyn Notify>, target: Arc<dyn WatchTarget>, o: WatchdogOptions) -> Arc<Watchdog> {
        let interval = notifier.watchdog_seconds().filter(|s| *s != 0.0);
        let feed_seconds = interval.map(|i| i / 3.0);
        Arc::new(Watchdog {
            notifier,
            target,
            stall_seconds: o.stall_seconds,
            clock: o.clock,
            proc_state: o.proc_state,
            check_seconds: o.check_seconds,
            log: o.log,
            fatal_exit: AtomicBool::new(false),
            inner: Mutex::new(Inner { alive_at: f64::NEG_INFINITY, next_feed: f64::NEG_INFINITY, reported: false }),
            stop: Arc::new((Mutex::new(false), Condvar::new())),
            done: Arc::new((Mutex::new(false), Condvar::new())),
            thread: Mutex::new(None),
            feed_seconds,
            period: feed_seconds.filter(|f| *f != 0.0).unwrap_or(STATUS_SECONDS),
        })
    }

    pub fn fatal_exit(&self) -> bool {
        self.fatal_exit.load(Ordering::SeqCst)
    }

    fn progress_at(&self, now: f64) -> Result<f64, Fault> {
        if !self.target.ping_op()? && !self.target.awaiting()? {
            let state = (self.proc_state)(self.target.as_ref())?;
            if state.as_deref().is_some_and(|s| ALIVE_STATES.contains(&s)) {
                self.inner.lock().unwrap_or_else(|e| e.into_inner()).alive_at = now;
            }
        }
        let last = self.target.last_event_at()?.max(self.target.disk_progress_at()?);
        let alive_at = self.inner.lock().unwrap_or_else(|e| e.into_inner()).alive_at;
        Ok(if alive_at > last { alive_at } else { last })
    }

    /// tick: one check. Ok(false) when the watchdog is done (the engine stopped and the server was shut down).
    pub fn tick(&self) -> Result<bool, Fault> {
        let now = (self.clock)();
        let fatal = self.target.fatal()?;
        if fatal.truthy {
            let line = engine_stopped_line(
                &fatal,
                self.target.exit_code(2.0),
                self.target.server_port().as_deref(),
                self.notifier.enabled(),
            );
            (self.log)(&line);
            let status = sanitize_sd_notify_value(&fatal.text);
            let payload = if status.is_empty() {
                "STATUS=engine stopped".to_string()
            } else {
                format!("STATUS=engine stopped: {status}")
            };
            self.notifier.send(&payload);
            self.fatal_exit.store(true, Ordering::SeqCst);
            self.target.shutdown()?;
            return Ok(false);
        }
        let silent = now - self.progress_at(now)?;
        let http_silent = match self.target.http_alive_at()? {
            None => 0.0,
            Some(at) => now - at,
        };
        if silent <= self.stall_seconds && http_silent <= HTTP_STALL_SECONDS {
            let feed = {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                inner.reported = false;
                let feed = now >= inner.next_feed;
                if feed {
                    inner.next_feed = now + self.period;
                }
                feed
            };
            if feed {
                if self.feed_seconds.is_some_and(|f| f != 0.0) {
                    self.notifier.send("WATCHDOG=1");
                }
                let (busy, total) = self.target.session_counts()?;
                let answered = self.target.last_event_at()?;
                let engine = if self.target.disk_progress_at()? > answered {
                    format!("engine reads the disk, answered {} s ago", py_int(now - answered))
                } else {
                    format!("engine answered {} s ago", py_int(silent))
                };
                let busy = sanitize_sd_notify_value(&busy);
                let total = sanitize_sd_notify_value(&total);
                self.notifier.send(&format!("STATUS=ready: {busy} of {total} sessions busy; {engine}"));
            }
        } else {
            let report = {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                !std::mem::replace(&mut inner.reported, true)
            };
            if report {
                let what = if silent > self.stall_seconds {
                    format!("engine silent for {} s", py_int(silent))
                } else {
                    format!("HTTP loop silent for {} s", py_int(http_silent))
                };
                self.notifier.send(&format!("STATUS={}", sanitize_sd_notify_value(&what)));
                let detail = if silent > self.stall_seconds {
                    self.target.silence_detail().filter(|d| !d.is_empty())
                } else {
                    None
                };
                match detail {
                    Some(d) => (self.log)(&format!("watchdog: {what} ({d}); the feed to systemd stops")),
                    None => (self.log)(&format!("watchdog: {what}; the feed to systemd stops")),
                }
            }
        }
        Ok(true)
    }

    fn run(self: &Arc<Self>) {
        loop {
            match self.tick() {
                Ok(false) => break,
                Ok(true) => {}
                // No feed follows: systemd restarts the unit, which is the safe result.
                Err(fault) => (self.log)(&format!("watchdog: {}: {}", fault.kind, fault.text)),
            }
            let (lock, cv) = &*self.stop;
            let stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (stopped, _) = cv
                .wait_timeout_while(stopped, std::time::Duration::from_secs_f64(self.check_seconds), |s| !*s)
                .unwrap_or_else(|e| e.into_inner());
            if *stopped {
                break;
            }
        }
        let (lock, cv) = &*self.done;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
    }

    pub fn start(self: &Arc<Self>) -> std::io::Result<()> {
        self.start_with(|f| std::thread::Builder::new().name("watchdog".into()).spawn(f))
    }

    fn start_with<F>(self: &Arc<Self>, spawn: F) -> std::io::Result<()>
    where
        F: FnOnce(Box<dyn FnOnce() + Send>) -> std::io::Result<std::thread::JoinHandle<()>>,
    {
        let me = self.clone();
        let handle = spawn(Box::new(move || me.run()))?;
        *self.thread.lock().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        Ok(())
    }

    /// stop: set the flag, then wait at most STOP_JOIN_SECONDS for the thread.
    pub const STOP_JOIN_SECONDS: u64 = 5;

    pub fn stop(&self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
        let handle = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(handle) = handle {
            if handle.thread().id() == std::thread::current().id() {
                return;
            }
            let (lock, cv) = &*self.done;
            let done = lock.lock().unwrap_or_else(|e| e.into_inner());
            let (done, _) = cv
                .wait_timeout_while(done, std::time::Duration::from_secs(Self::STOP_JOIN_SECONDS), |d| !*d)
                .unwrap_or_else(|e| e.into_inner());
            if *done {
                // The loop has ended: the join returns at once.
                let _ = handle.join();
            }
        }
    }

    pub fn thread_alive(&self) -> bool {
        !*self.done.0.lock().unwrap_or_else(|e| e.into_inner())
            && self.thread.lock().map(|t| t.is_some()).unwrap_or(false)
    }
}

const MAX_SD_NOTIFY_VALUE_BYTES: usize = 512;

/// Strip control bytes, fold line breaks/tabs to single spaces, and cap to MAX_SD_NOTIFY_VALUE_BYTES
/// on a UTF-8 char boundary so untrusted text cannot inject extra sd_notify keys or hit EMSGSIZE.
fn sanitize_sd_notify_value(text: &str) -> String {
    let mut out = String::with_capacity(text.len().min(MAX_SD_NOTIFY_VALUE_BYTES));
    let mut pending_space = false;
    for c in text.chars() {
        if matches!(c, '\r' | '\n' | '\t') {
            if !out.is_empty() {
                pending_space = true;
            }
        } else if c.is_control() {
            // Drop NUL and all other C0/DEL/C1 control characters.
        } else {
            let need_space = pending_space && !out.ends_with(' ') && c != ' ';
            let need_bytes = usize::from(need_space) + c.len_utf8();
            if out.len() + need_bytes > MAX_SD_NOTIFY_VALUE_BYTES {
                break;
            }
            if need_space {
                out.push(' ');
            }
            pending_space = false;
            out.push(c);
        }
    }
    out
}

/// int(x) of a float, as text (truncation toward zero).
fn py_int(x: f64) -> String {
    if x.is_finite() && x.abs() < 9.0e18 {
        (x.trunc() as i64).to_string()
    } else {
        format!("{:.0}", x.trunc())
    }
}

#[cfg(test)]
mod tests {
    //! Mirrors server/tests/test_sd_notify.py NotifierTest and server/tests/test_watchdog.py WatchdogTest.
    use super::*;
    use std::collections::HashMap;
    use std::time::Duration;

    fn quiet() -> LogFn {
        Arc::new(|_: &str| {})
    }

    fn from(env: &[(&str, &str)], log: LogFn) -> (Notifier, HashMap<String, String>) {
        let mut map: HashMap<String, String> = env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        let n = Notifier::from_environ(&mut |k| map.remove(k), std::process::id() as i64, log);
        (n, map)
    }

    fn listener(path: &str) -> UnixDatagram {
        let s = UnixDatagram::bind(path).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        s
    }

    fn folder() -> std::path::PathBuf {
        let d =
            std::env::temp_dir().join(format!("crs-notify-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sends_text_to_a_path_socket() {
        let dir = folder();
        let path = dir.join("notify").to_string_lossy().to_string();
        let sock = listener(&path);
        let (n, _) = from(&[("NOTIFY_SOCKET", &path)], quiet());
        assert!(n.enabled());
        assert!(n.send("READY=1\nSTATUS=ready"));
        let mut buf = [0u8; 256];
        let got = sock.recv(&mut buf).unwrap();
        assert_eq!(&buf[..got], b"READY=1\nSTATUS=ready");
        n.close();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn abstract_address_with_an_at_sign() {
        use std::os::linux::net::SocketAddrExt;
        let name = format!("crucible-test-{}-rs", std::process::id());
        let sock = UnixDatagram::bind_addr(&SocketAddr::from_abstract_name(name.as_bytes()).unwrap()).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let (n, _) = from(&[("NOTIFY_SOCKET", &format!("@{name}"))], quiet());
        assert!(n.enabled());
        assert!(n.send("WATCHDOG=1"));
        let mut buf = [0u8; 256];
        let got = sock.recv(&mut buf).unwrap();
        assert_eq!(&buf[..got], b"WATCHDOG=1");
    }

    #[test]
    fn refuses_an_address_that_is_not_a_path_or_abstract() {
        for bad in ["vsock:1:2", "relative/path", "", "127.0.0.1:9"] {
            let (n, _) = from(&[("NOTIFY_SOCKET", bad)], quiet());
            assert!(!n.enabled(), "{bad}");
            assert!(!n.send("READY=1"));
        }
    }

    #[test]
    fn no_socket_means_disabled_and_silent() {
        let (n, _) = from(&[], quiet());
        assert!(!n.enabled());
        assert!(!n.send("READY=1"));
    }

    #[test]
    fn the_three_names_leave_the_environment() {
        let pid = std::process::id().to_string();
        let (_, rest) = from(
            &[("NOTIFY_SOCKET", "/x"), ("WATCHDOG_USEC", "30000000"), ("WATCHDOG_PID", &pid), ("PATH", "/bin")],
            quiet(),
        );
        assert_eq!(rest.keys().collect::<Vec<_>>(), ["PATH"]);
        assert_eq!(ENV_NAMES, ["NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID"]);
    }

    #[test]
    fn watchdog_interval_from_usec_and_pid() {
        let pid = std::process::id();
        assert_eq!(
            from(&[("NOTIFY_SOCKET", "/x"), ("WATCHDOG_USEC", "30000000")], quiet()).0.watchdog_seconds,
            Some(30.0)
        );
        let mine = pid.to_string();
        let n = from(&[("NOTIFY_SOCKET", "/x"), ("WATCHDOG_USEC", "3000000"), ("WATCHDOG_PID", &mine)], quiet()).0;
        assert_eq!(n.watchdog_seconds, Some(3.0));
        let other = (pid + 1).to_string();
        let n = from(&[("NOTIFY_SOCKET", "/x"), ("WATCHDOG_USEC", "3000000"), ("WATCHDOG_PID", &other)], quiet()).0;
        assert_eq!(n.watchdog_seconds, None);
        for bad in ["0", "-5", "abc", ""] {
            assert_eq!(
                from(&[("NOTIFY_SOCKET", "/x"), ("WATCHDOG_USEC", bad)], quiet()).0.watchdog_seconds,
                None,
                "{bad}"
            );
        }
    }

    #[test]
    fn a_send_failure_logs_one_line_and_never_raises() {
        let lines = Arc::new(Mutex::new(Vec::<String>::new()));
        let sink = lines.clone();
        let dir = folder();
        let gone = dir.join("gone").to_string_lossy().to_string();
        let (n, _) = from(&[("NOTIFY_SOCKET", &gone)], Arc::new(move |t: &str| sink.lock().unwrap().push(t.into())));
        assert!(!n.send("READY=1"));
        assert!(!n.send("READY=1"));
        let lines = lines.lock().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("notify"));
        assert_eq!(lines[0], "notify: cannot send to the systemd socket (FileNotFoundError); the server goes on");
        std::fs::remove_dir_all(dir).unwrap();
    }

    // ---- test_watchdog.py WatchdogTest ----

    #[derive(Default)]
    struct Notes {
        sent: Mutex<Vec<String>>,
        watchdog_seconds: Mutex<Option<f64>>,
    }
    impl Notify for Notes {
        fn send(&self, text: &str) -> bool {
            self.sent.lock().unwrap().push(text.into());
            true
        }
        fn watchdog_seconds(&self) -> Option<f64> {
            *self.watchdog_seconds.lock().unwrap()
        }
        fn enabled(&self) -> bool {
            false
        }
    }
    impl Notes {
        fn feeds(&self) -> usize {
            self.sent.lock().unwrap().iter().filter(|t| t.starts_with("WATCHDOG=1")).count()
        }
        fn any(&self, prefix: &str) -> usize {
            self.sent.lock().unwrap().iter().filter(|t| t.starts_with(prefix)).count()
        }
    }

    struct Fake {
        fatal: Mutex<Option<String>>,
        last_event_at: Mutex<f64>,
        disk_progress_at: Mutex<f64>,
        awaiting: AtomicBool,
        ping_op: bool,
        http_alive_at: Mutex<f64>,
        shut: Mutex<usize>,
    }
    impl WatchTarget for Fake {
        fn fatal(&self) -> Result<Fatal, Fault> {
            Ok(match &*self.fatal.lock().unwrap() {
                Some(t) => Fatal { truthy: !t.is_empty(), text: t.clone(), is_str: true },
                None => Fatal { truthy: false, text: "None".into(), is_str: false },
            })
        }
        fn ping_op(&self) -> Result<bool, Fault> {
            Ok(self.ping_op)
        }
        fn awaiting(&self) -> Result<bool, Fault> {
            Ok(self.awaiting.load(Ordering::SeqCst))
        }
        fn process_state(&self) -> Result<Option<String>, Fault> {
            Ok(proc_state(4242))
        }
        fn last_event_at(&self) -> Result<f64, Fault> {
            Ok(*self.last_event_at.lock().unwrap())
        }
        fn disk_progress_at(&self) -> Result<f64, Fault> {
            Ok(*self.disk_progress_at.lock().unwrap())
        }
        fn session_counts(&self) -> Result<(String, String), Fault> {
            Ok(("1".into(), "4".into()))
        }
        fn exit_code(&self, _: f64) -> Option<i64> {
            None
        }
        fn server_port(&self) -> Option<String> {
            None
        }
        fn http_alive_at(&self) -> Result<Option<f64>, Fault> {
            Ok(Some(*self.http_alive_at.lock().unwrap()))
        }
        fn shutdown(&self) -> Result<(), Fault> {
            *self.shut.lock().unwrap() += 1;
            Ok(())
        }
    }

    struct Rig {
        clock: Arc<Mutex<f64>>,
        notes: Arc<Notes>,
        fake: Arc<Fake>,
        dog: Arc<Watchdog>,
        state: Arc<Mutex<Option<String>>>,
    }

    fn build(ping_op: bool, state: Option<&str>) -> Rig {
        let clock = Arc::new(Mutex::new(1000.0));
        let notes = Arc::new(Notes::default());
        *notes.watchdog_seconds.lock().unwrap() = Some(30.0);
        let fake = Arc::new(Fake {
            fatal: Mutex::new(None),
            last_event_at: Mutex::new(1000.0),
            disk_progress_at: Mutex::new(0.0),
            awaiting: AtomicBool::new(false),
            ping_op,
            http_alive_at: Mutex::new(1000.0),
            shut: Mutex::new(0),
        });
        let st = Arc::new(Mutex::new(state.map(str::to_string)));
        let dog = make(&clock, &notes, &fake, &st);
        Rig { clock, notes, fake, dog, state: st }
    }

    fn make(
        clock: &Arc<Mutex<f64>>,
        notes: &Arc<Notes>,
        fake: &Arc<Fake>,
        st: &Arc<Mutex<Option<String>>>,
    ) -> Arc<Watchdog> {
        let c = clock.clone();
        let s = st.clone();
        Watchdog::new(
            notes.clone(),
            fake.clone(),
            WatchdogOptions {
                stall_seconds: 50.0,
                clock: Arc::new(move || *c.lock().unwrap()),
                proc_state: Arc::new(move |_| Ok(s.lock().unwrap().clone())),
                check_seconds: CHECK_SECONDS,
                log: quiet(),
            },
        )
    }

    impl Rig {
        fn now(&self) -> f64 {
            *self.clock.lock().unwrap()
        }
        /// run(clock, dog, seconds, backend, events_every, http, server)
        fn run(&self, seconds: usize, events_every: Option<usize>, http: bool) {
            for step in 0..seconds {
                *self.clock.lock().unwrap() += 1.0;
                if let Some(every) = events_every {
                    if step % every == 0 {
                        *self.fake.last_event_at.lock().unwrap() = self.now();
                    }
                }
                if http {
                    *self.fake.http_alive_at.lock().unwrap() = self.now();
                }
                self.dog.tick().unwrap();
            }
        }
    }

    #[test]
    fn busy_engine_with_events_keeps_feeding_each_third_of_the_interval() {
        let r = build(false, Some("S"));
        r.fake.awaiting.store(true, Ordering::SeqCst);
        r.run(60, Some(3), true);
        assert!((6..=7).contains(&r.notes.feeds()));
        assert!(!r.dog.fatal_exit());
    }

    #[test]
    fn idle_ping_engine_that_answers_keeps_feeding() {
        let r = build(true, Some("S"));
        r.run(120, Some(10), true);
        assert!(r.notes.feeds() >= 11);
    }

    #[test]
    fn silent_busy_engine_stops_the_feed_after_the_stall_and_says_so_once() {
        let r = build(false, Some("S"));
        r.fake.awaiting.store(true, Ordering::SeqCst);
        r.run(20, Some(1), true);
        let before = r.notes.feeds();
        r.run(120, None, true);
        assert!(r.notes.feeds() - before <= 6);
        assert_eq!(r.notes.any("STATUS=engine silent for"), 1);
        r.run(60, None, true);
        let count = r.notes.feeds();
        r.run(30, None, true);
        assert_eq!(r.notes.feeds(), count);
    }

    #[test]
    fn a_silent_engine_that_reads_the_disk_keeps_the_feed() {
        let r = build(false, Some("S"));
        r.fake.awaiting.store(true, Ordering::SeqCst);
        for _ in 0..80 {
            *r.fake.disk_progress_at.lock().unwrap() = r.now();
            r.run(5, None, true);
        }
        // 400 s without an engine line.
        assert!(r.notes.feeds() >= 39, "{}", r.notes.feeds());
        assert_eq!(r.notes.any("STATUS=engine silent for"), 0);
        let last = r.notes.sent.lock().unwrap().last().cloned().unwrap();
        assert_eq!(last, "STATUS=ready: 1 of 4 sessions busy; engine reads the disk, answered 391 s ago");
        // The reads stop: the feed ends after the stall, and the unit restarts.
        let before = r.notes.feeds();
        r.run(120, None, true);
        assert!(r.notes.feeds() - before <= 6);
        assert_eq!(r.notes.any("STATUS=engine silent for"), 1);
    }

    #[test]
    fn feed_resumes_when_events_return() {
        let r = build(false, Some("S"));
        r.fake.awaiting.store(true, Ordering::SeqCst);
        r.run(90, None, true);
        let count = r.notes.feeds();
        *r.fake.last_event_at.lock().unwrap() = r.now();
        r.run(12, Some(2), true);
        assert!(r.notes.feeds() > count);
    }

    #[test]
    fn idle_old_engine_alive_by_proc_state_moves_the_clock() {
        for state in ["R", "S", "D"] {
            let r = build(false, Some(state));
            r.run(200, None, true);
            assert!(r.notes.feeds() >= 19, "{state}");
            assert_eq!(r.notes.sent.lock().unwrap().iter().filter(|t| t.contains("silent")).count(), 0);
        }
    }

    #[test]
    fn idle_old_engine_stopped_or_zombie_stops_the_feed() {
        for state in [Some("T"), Some("t"), Some("Z"), Some("X"), None] {
            let r = build(false, Some("S"));
            r.run(30, None, true);
            *r.state.lock().unwrap() = state.map(str::to_string);
            let before = r.notes.feeds();
            r.run(150, None, true);
            assert!(r.notes.feeds() - before <= 6, "{state:?}");
            assert!(r.notes.any("STATUS=engine silent") > 0);
        }
    }

    #[test]
    fn proc_state_does_not_count_while_a_command_is_in_flight() {
        let r = build(false, Some("S"));
        r.fake.awaiting.store(true, Ordering::SeqCst);
        r.run(150, None, true);
        assert!(r.notes.any("STATUS=engine silent") > 0);
    }

    #[test]
    fn ping_engine_does_not_use_proc_state() {
        let r = build(true, Some("S"));
        r.run(150, None, true);
        assert!(r.notes.any("STATUS=engine silent") > 0);
    }

    #[test]
    fn http_loop_stall_stops_the_feed() {
        let r = build(false, Some("S"));
        r.run(20, Some(1), true);
        let before = r.notes.feeds();
        r.run(60, Some(1), false);
        assert!(r.notes.feeds() - before <= 2);
    }

    #[test]
    fn fatal_backend_shuts_the_server_down_and_asks_for_exit_3() {
        let r = build(false, Some("S"));
        *r.fake.fatal.lock().unwrap() = Some(GENERIC_FATAL.into());
        assert!(!r.dog.tick().unwrap());
        assert_eq!(*r.fake.shut.lock().unwrap(), 1);
        assert!(r.dog.fatal_exit());
        assert!(r.notes.any("STATUS=engine stopped: The engine stopped") > 0);
        assert_eq!(r.notes.feeds(), 0);
    }

    #[test]
    fn status_line_names_sessions_and_the_last_answer() {
        let r = build(true, Some("S"));
        *r.clock.lock().unwrap() += 3.0;
        *r.fake.http_alive_at.lock().unwrap() = r.now();
        r.dog.tick().unwrap();
        let status: Vec<String> =
            r.notes.sent.lock().unwrap().iter().filter(|t| t.starts_with("STATUS=ready")).cloned().collect();
        assert_eq!(status, ["STATUS=ready: 1 of 4 sessions busy; engine answered 3 s ago"]);
    }

    #[test]
    fn no_watchdog_interval_means_no_feed_but_fatal_still_works() {
        let r = build(false, Some("S"));
        *r.notes.watchdog_seconds.lock().unwrap() = None;
        let st = Arc::new(Mutex::new(Some("S".to_string())));
        let dog = make(&r.clock, &r.notes, &r.fake, &st);
        let r = Rig { dog, ..r };
        r.run(30, Some(1), true);
        assert_eq!(r.notes.feeds(), 0);
        *r.fake.fatal.lock().unwrap() = Some("x".into());
        assert!(!r.dog.tick().unwrap());
    }

    #[test]
    fn start_and_stop_run_the_loop_in_a_thread() {
        let notes = Arc::new(Notes::default());
        *notes.watchdog_seconds.lock().unwrap() = Some(30.0);
        let now = crate::pyval::monotonic();
        let fake = Arc::new(Fake {
            fatal: Mutex::new(None),
            last_event_at: Mutex::new(now),
            disk_progress_at: Mutex::new(0.0),
            awaiting: AtomicBool::new(false),
            ping_op: false,
            http_alive_at: Mutex::new(now),
            shut: Mutex::new(0),
        });
        let mut o = WatchdogOptions::new(10.0, quiet());
        o.check_seconds = 0.01;
        let dog = Watchdog::new(notes.clone(), fake, o);
        dog.start().unwrap();
        std::thread::sleep(Duration::from_millis(200));
        dog.stop();
        assert!(notes.feeds() >= 1);
        assert!(!dog.thread_alive());
    }

    #[test]
    fn proc_state_reads_the_third_field_even_with_a_bracket_in_the_name() {
        // This thread runs (the Python test reads its own process, whose main thread runs the test).
        // SAFETY: gettid has no preconditions.
        let tid = unsafe { libc::gettid() } as i64;
        assert_eq!(proc_state(tid).as_deref(), Some("R"));
        assert_eq!(state_of("12 (a) b (c) T 1 2 3").as_deref(), Some("T"));
        assert_eq!(proc_state((1 << 22) + 12345), None);
    }

    // ---- engine_stopped_line (test_engine_exit.py and test_engine_death_cause.py texts) ----

    #[test]
    fn engine_stopped_line_names_the_port_the_signal_and_the_exit_code() {
        let generic = Fatal { truthy: true, text: GENERIC_FATAL.into(), is_str: true };
        let line = engine_stopped_line(&generic, None, Some("8791"), false);
        assert!(line.contains("The server exits with code 3 and frees port 8791."), "{line}");
        assert!(line.starts_with("The engine stopped (no reason given)."));
        let killed = engine_stopped_line(&generic, Some(-9), None, true);
        assert!(killed.contains("killed by signal 9, SIGKILL; the kernel out-of-memory killer"), "{killed}");
        assert!(killed.contains("frees its port"));
        assert!(killed.ends_with("do not kill the engine."));
        let own = Fatal { truthy: true, text: "batch memory does not fit.".into(), is_str: true };
        assert!(engine_stopped_line(&own, Some(1), None, false)
            .starts_with("The engine stopped (batch memory does not fit; exit code 1)."));
        assert!(engine_stopped_line(&generic, Some(-40), None, false).contains("signal 40, unknown"));
    }

    #[test]
    fn silence_log_includes_in_flight_detail_when_provided() {
        struct DetailedFake {
            base: Fake,
            detail: Mutex<Option<String>>,
        }
        impl WatchTarget for DetailedFake {
            fn fatal(&self) -> Result<Fatal, Fault> { self.base.fatal() }
            fn ping_op(&self) -> Result<bool, Fault> { self.base.ping_op() }
            fn awaiting(&self) -> Result<bool, Fault> { self.base.awaiting() }
            fn process_state(&self) -> Result<Option<String>, Fault> { self.base.process_state() }
            fn last_event_at(&self) -> Result<f64, Fault> { self.base.last_event_at() }
            fn silence_detail(&self) -> Option<String> { self.detail.lock().unwrap().clone() }
            fn session_counts(&self) -> Result<(String, String), Fault> { self.base.session_counts() }
            fn exit_code(&self, s: f64) -> Option<i64> { self.base.exit_code(s) }
            fn server_port(&self) -> Option<String> { self.base.server_port() }
            fn http_alive_at(&self) -> Result<Option<f64>, Fault> { self.base.http_alive_at() }
            fn shutdown(&self) -> Result<(), Fault> { self.base.shutdown() }
        }
        let clock = Arc::new(Mutex::new(1000.0));
        let notes = Arc::new(Notes::default());
        *notes.watchdog_seconds.lock().unwrap() = Some(30.0);
        let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(vec![]));
        let logs_cb = logs.clone();
        let target = Arc::new(DetailedFake {
            base: Fake {
                fatal: Mutex::new(None),
                last_event_at: Mutex::new(1000.0),
                disk_progress_at: Mutex::new(0.0),
                awaiting: AtomicBool::new(true),
                ping_op: true,
                http_alive_at: Mutex::new(1055.0),
                shut: Mutex::new(0),
            },
            detail: Mutex::new(Some("op=verify_step elapsed=51s active=[id=7* phase=decode prompt=45766 prefilled=45766 gen=512 ctx=131072]".into())),
        });
        let c = clock.clone();
        let dog = Watchdog::new(
            notes,
            target,
            WatchdogOptions {
                stall_seconds: 50.0,
                clock: Arc::new(move || *c.lock().unwrap()),
                proc_state: Arc::new(|_| Ok(Some("S".into()))),
                check_seconds: CHECK_SECONDS,
                log: Arc::new(move |line| logs_cb.lock().unwrap().push(line.to_string())),
            },
        );
        *clock.lock().unwrap() = 1055.0;
        dog.tick().unwrap();
        let lines = logs.lock().unwrap();
        assert_eq!(lines.len(), 1);
        assert!(
            lines[0].contains("engine silent for 55 s (op=verify_step elapsed=51s active=[id=7* phase=decode prompt=45766 prefilled=45766 gen=512 ctx=131072]); the feed to systemd stops"),
            "got: {}",
            lines[0]
        );
    }

    #[test]
    fn fatal_status_sanitizes_control_bytes_and_blocks_key_injection() {
        let r = build(false, Some("S"));
        *r.fake.fatal.lock().unwrap() = Some("engine died\nREADY=1\r\nMAINPID=1\0\x07\x1b[31m".into());
        assert!(!r.dog.tick().unwrap());
        let sent = r.notes.sent.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let msg = &sent[0];
        assert!(msg.starts_with("STATUS=engine stopped: "), "got: {msg:?}");
        assert!(!msg.chars().any(char::is_control), "control char leaked into sd_notify payload: {msg:?}");
        assert_eq!(msg.lines().count(), 1, "injected extra sd_notify key line: {msg:?}");
        assert!(msg.contains("engine died READY=1 MAINPID=1"), "got: {msg:?}");
    }

    #[test]
    fn ready_status_sanitizes_control_bytes_in_session_counts() {
        struct DirtyCountsFake {
            base: Fake,
        }
        impl WatchTarget for DirtyCountsFake {
            fn fatal(&self) -> Result<Fatal, Fault> { self.base.fatal() }
            fn ping_op(&self) -> Result<bool, Fault> { self.base.ping_op() }
            fn awaiting(&self) -> Result<bool, Fault> { self.base.awaiting() }
            fn process_state(&self) -> Result<Option<String>, Fault> { self.base.process_state() }
            fn last_event_at(&self) -> Result<f64, Fault> { self.base.last_event_at() }
            fn session_counts(&self) -> Result<(String, String), Fault> {
                Ok(("1\nREADY=1".into(), "4\r\nWATCHDOG=0\0".into()))
            }
            fn exit_code(&self, s: f64) -> Option<i64> { self.base.exit_code(s) }
            fn server_port(&self) -> Option<String> { self.base.server_port() }
            fn http_alive_at(&self) -> Result<Option<f64>, Fault> { self.base.http_alive_at() }
            fn shutdown(&self) -> Result<(), Fault> { self.base.shutdown() }
        }
        let clock = Arc::new(Mutex::new(1000.0));
        let notes = Arc::new(Notes::default());
        *notes.watchdog_seconds.lock().unwrap() = Some(30.0);
        let target = Arc::new(DirtyCountsFake {
            base: Fake {
                fatal: Mutex::new(None),
                last_event_at: Mutex::new(1000.0),
                disk_progress_at: Mutex::new(0.0),
                awaiting: AtomicBool::new(false),
                ping_op: true,
                http_alive_at: Mutex::new(1000.0),
                shut: Mutex::new(0),
            },
        });
        let c = clock.clone();
        let dog = Watchdog::new(
            notes.clone(),
            target,
            WatchdogOptions {
                stall_seconds: 50.0,
                clock: Arc::new(move || *c.lock().unwrap()),
                proc_state: Arc::new(|_| Ok(Some("S".into()))),
                check_seconds: CHECK_SECONDS,
                log: quiet(),
            },
        );
        dog.tick().unwrap();
        let status: Vec<String> =
            notes.sent.lock().unwrap().iter().filter(|t| t.starts_with("STATUS=")).cloned().collect();
        assert_eq!(status.len(), 1);
        assert!(!status[0].chars().any(char::is_control), "control char leaked: {:?}", status[0]);
        assert_eq!(status[0].lines().count(), 1);
    }

    #[test]
    fn fatal_status_with_only_control_bytes_sends_clean_fallback() {
        let r = build(false, Some("S"));
        *r.fake.fatal.lock().unwrap() = Some("\n\r\0\x1b".into());
        assert!(!r.dog.tick().unwrap());
        let sent = r.notes.sent.lock().unwrap();
        assert_eq!(sent.as_slice(), ["STATUS=engine stopped"]);
    }

    #[test]
    fn start_propagates_spawn_error_without_panicking() {
        let r = build(false, Some("S"));
        let err = r
            .dog
            .start_with(|_| Err(std::io::Error::from_raw_os_error(libc::EAGAIN)))
            .expect_err("spawn failure must return Err instead of panicking");
        assert_eq!(err.raw_os_error(), Some(libc::EAGAIN));
        assert!(!r.dog.thread_alive());
        r.dog.stop();
    }

    #[test]
    fn fatal_status_truncates_oversized_payload_utf8_safely() {
        // ASCII payload exceeding the 512-byte cap.
        let r = build(false, Some("S"));
        *r.fake.fatal.lock().unwrap() = Some("a".repeat(2000));
        assert!(!r.dog.tick().unwrap());
        let sent = r.notes.sent.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let suffix = sent[0].strip_prefix("STATUS=engine stopped: ").expect("expected status prefix");
        assert_eq!(suffix.len(), 512);
        assert!(suffix.bytes().all(|b| b == b'a'));

        // Multi-byte UTF-8 payloads (4-byte emoji, 3-byte euro straddling cap, 2-byte exact boundary,
        // and folded newline right before the cap).
        let emojis = sanitize_sd_notify_value(&"🚀".repeat(200));
        assert_eq!(emojis.len(), 512);
        assert_eq!(emojis, "🚀".repeat(128));

        let mut straddle = "a".repeat(510);
        straddle.push('€'); // 3 bytes: 510 + 3 = 513 > 512
        let cut = sanitize_sd_notify_value(&straddle);
        assert_eq!(cut.len(), 510);
        assert_eq!(cut, "a".repeat(510));

        let mut exact = "a".repeat(510);
        exact.push('é'); // 2 bytes: 510 + 2 = 512
        assert_eq!(sanitize_sd_notify_value(&exact).len(), 512);

        let mut trailing_break = "a".repeat(511);
        trailing_break.push_str("\nb"); // 511 + ' ' + 'b' = 513 > 512; must not leave trailing space
        let cut_break = sanitize_sd_notify_value(&trailing_break);
        assert_eq!(cut_break, "a".repeat(511));
    }
}
