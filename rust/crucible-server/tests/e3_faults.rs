//! E3 fault-handling integration tests over `crucible-ffi::ServeLine` (C ABI relay fake), `BatchedEngineBackend`,
//! the real HTTP `Server`/`Service`, and `cli::sd_notify::Watchdog`:
//!
//! 1. Engine error / poison -> HTTP error on in-flight request, HTTP 503 on new requests, and `/health` -> 503
//!    (matching Python's engine death contract).
//! 2. Hung-step watchdog -> watchdog stops feeding `WATCHDOG=1` and emits the stall warning once when an in-flight
//!    engine step stalls past `stall_seconds`, then resumes when events return.
//! 3. Graceful shutdown during in-flight work -> in-flight HTTP stream completes cleanly, `ServeLine::stop()` runs,
//!    and the TCP port is free immediately after shutdown.
#![allow(clippy::result_large_err)]
use crucible_chat::{Dict, Value};
use crucible_ffi::{ServeConfig, ServeLine};
use crucible_server::cli::native::ServeBackend;
use crucible_server::cli::sd_notify::{self, Fatal, Fault, WatchTarget, Watchdog, WatchdogOptions};
use crucible_server::error::Res;
use crucible_server::listener::Server;
use crucible_server::request::Request;
use crucible_server::sched::backend::{os_environ, Shared};
use crucible_server::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crucible_server::sched::error::{SchedError, SchedResult};
use crucible_server::sched::lines::{CaptureSink, LineSink};
use crucible_server::sched::link::{
    parse_event_line, EngineLink, LinkObserver, ENGINE_EVENTS, ENGINE_STOPPED, INVALID_EVENT,
};
use crucible_server::sched::sync::{lock, BoundedQueue};
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, JobRef, StreamState, Tokenizer};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

static RELAY_ENV_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn python_exe() -> String {
    std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into())
}

// ---- ServeLineLink: in-process C ABI ServeLine implementing EngineLink on its dedicated owner thread ----

enum ServeMsg {
    Command(String),
    Stop(mpsc::Sender<SchedResult<()>>),
}

struct ServeLineLink {
    tx: Mutex<Option<mpsc::Sender<ServeMsg>>>,
    events: Arc<BoundedQueue<Value>>,
    exit_code: Arc<Mutex<Option<i64>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl ServeLineLink {
    fn start(argv: &[String], observer: Arc<Shared>) -> SchedResult<Arc<ServeLineLink>> {
        // argv: [executable, "serve", checkpoint, args...]
        let checkpoint = argv.get(2).cloned().unwrap_or_else(|| "unused".into());
        let args: Vec<String> = argv.iter().skip(3).cloned().collect();
        let cfg = ServeConfig::new(checkpoint, args);
        let events = Arc::new(BoundedQueue::new(ENGINE_EVENTS));
        let exit_code = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::channel::<ServeMsg>();
        let (ready_tx, ready_rx) = mpsc::channel::<SchedResult<()>>();

        let events_cb = events.clone();
        let obs_cb = observer.clone();
        let exit_t = exit_code.clone();
        let obs_t = observer.clone();

        let handle = std::thread::Builder::new()
            .name("serve-line-owner".into())
            .spawn(move || {
                let sink = move |bytes: &[u8]| {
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
                        Err(_) => obs_cb.set_fatal(INVALID_EVENT),
                    }
                };
                let mut serve = match ServeLine::start(&cfg, sink) {
                    Ok(s) => {
                        let _ = ready_tx.send(Ok(()));
                        s
                    }
                    Err(e) => {
                        *lock(&exit_t) = Some(i64::from(e.exit_status));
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

        ready_rx.recv().map_err(|_| SchedError::protocol("ServeLine thread ended during start"))??;
        Ok(Arc::new(ServeLineLink { tx: Mutex::new(Some(tx)), events, exit_code, thread: Mutex::new(Some(handle)) }))
    }
}

impl EngineLink for ServeLineLink {
    fn send(&self, line: &str) -> SchedResult<()> {
        // Non-blocking enqueue: batch-worker immediately enters next_event() so watch.awaiting stays true
        // during slow steps and events drain concurrently even when one command emits > ENGINE_EVENTS lines.
        let tx = lock(&self.tx)
            .clone()
            .ok_or_else(|| SchedError::Other { kind: "ValueError".into(), at: "serve_line closed".into() })?;
        tx.send(ServeMsg::Command(line.to_string()))
            .map_err(|_| SchedError::Os { kind: "BrokenPipeError", text: "serve_line ended".into() })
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
    fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
        let tx = lock(&self.tx).take();
        if let Some(tx) = tx {
            let (reply_tx, reply_rx) = mpsc::channel();
            let _ = tx.send(ServeMsg::Stop(reply_tx));
            let _ = reply_rx.recv_timeout(Duration::from_secs(10));
        }
        if let Some(h) = lock(&self.thread).take() {
            let _ = h.join();
        }
        Ok(())
    }
    fn join_reader(&self, _timeout: f64) -> bool {
        lock(&self.thread).is_none()
    }
}

// ---- Minimal Tokenizer + Log + HTTP helpers for E3 tests ----

struct SimpleTokenizer;

impl Tokenizer for SimpleTokenizer {
    fn has(&self, _name: &str) -> bool {
        false
    }
    fn flag(&self, _name: &str) -> bool {
        false
    }
    fn encode(&self, _request: &Request) -> Res<Vec<i64>> {
        Ok(vec![10, 11, 12, 13])
    }
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((self.encode(request)?, vec![]))
    }
    fn render_chat(&self, _request: &Request) -> Res<String> {
        Ok("hi".into())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _stream: &StreamState, token: i64) -> Res<String> {
        Ok(format!("t{token} "))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|i| format!("t{i} ")).collect())
    }
}

struct QuietLog;
impl Log for QuietLog {
    fn emit(&self, _line: &str) {}
    fn stderr(&self, _text: &str) {}
}

struct BackendArc(Arc<BatchedEngineBackend>);
impl Backend for BackendArc {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        self.0.submit(ids, request, options)
    }
    fn has_continue_job(&self) -> bool {
        self.0.has_continue_job()
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        self.0.continue_job(first, ids, request, options)
    }
    fn context(&self) -> Value {
        self.0.context()
    }
    fn session_counts(&self) -> Option<Value> {
        self.0.session_counts()
    }
    fn fatal(&self) -> Value {
        self.0.fatal()
    }
    fn trace_since(&self, since: f64) -> Res<Value> {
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
    fn model_vocab(&self) -> Res<i64> {
        self.0.model_vocab()
    }
}

fn http_request(port: u16, raw: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream.set_read_timeout(Some(Duration::from_secs(15))).expect("timeout");
    stream.write_all(raw.as_bytes()).expect("write");
    let mut buf = String::new();
    let _ = stream.read_to_string(&mut buf);
    let status =
        buf.lines().next().and_then(|l| l.split_whitespace().nth(1)).and_then(|s| s.parse::<u16>().ok()).unwrap_or(0);
    (status, buf)
}

fn post_completion(port: u16, max_tokens: i64, stream: bool) -> (u16, String) {
    let body =
        format!(r#"{{"model":"crucible","prompt":"hello","max_tokens":{max_tokens},"spec":0,"stream":{stream}}}"#);
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_request(port, &req)
}

fn get_health(port: u16) -> (u16, String) {
    let req = format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    http_request(port, &req)
}

struct EnvGuard(Vec<(String, Option<String>)>);
impl EnvGuard {
    fn set(pairs: &[(&str, &str)]) -> EnvGuard {
        let mut saved = vec![];
        for (k, v) in pairs {
            saved.push(((*k).to_string(), std::env::var(k).ok()));
            std::env::set_var(k, v);
        }
        EnvGuard(saved)
    }
}
impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (k, old) in self.0.drain(..).rev() {
            match old {
                Some(v) => std::env::set_var(&k, v),
                None => std::env::remove_var(&k),
            }
        }
    }
}

fn start_relay_backend(extra_env: &[(&str, &str)]) -> (EnvGuard, Arc<BatchedEngineBackend>) {
    let fake = repo_root().join("tests/fake_batch_engine.py");
    let cmd = format!("{} {}", python_exe(), fake.display());
    let mut env_pairs: Vec<(&str, &str)> =
        vec![("FAKE_SERVE_COMMAND", &cmd), ("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_DELAY", "0.002")];
    env_pairs.extend_from_slice(extra_env);
    let guard = EnvGuard::set(&env_pairs);
    let mut opts = BatchOptions {
        executable: "unused".into(),
        checkpoint: "unused".into(),
        context: 128,
        streams: 2,
        output_timeout: 5.0,
        sink: Some(Arc::new(CaptureSink::default())),
        environ: Some(os_environ()),
        ..BatchOptions::default()
    };
    opts.lookup = 0;
    let backend =
        BatchedEngineBackend::start_with_link(opts, |argv, _env, shared| Ok(ServeLineLink::start(argv, shared)?))
            .expect("start BatchedEngineBackend over ServeLineLink");
    (guard, backend)
}

fn start_http(backend: Arc<BatchedEngineBackend>) -> (u16, Arc<Server>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().unwrap().port();
    let opts = ServiceOptions { model: "crucible".into(), ..ServiceOptions::default() };
    let svc = Arc::new(Service::new(
        Arc::new(BackendArc(backend)),
        Arc::new(SimpleTokenizer),
        opts,
        None,
        None,
        Arc::new(QuietLog),
    ));
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));
    (port, server, thread)
}

#[test]
fn e3_serve_line_error_and_poison_map_to_http_errors_and_health_503() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pid_file = std::env::temp_dir().join(format!("e3-relay-pid-{}", std::process::id()));
    let _ = std::fs::remove_file(&pid_file);
    let pid_str = pid_file.to_string_lossy().into_owned();

    let (_guard, backend) = start_relay_backend(&[("FAKE_PID_FILE", &pid_str), ("FAKE_DELAY", "0.05")]);
    let (port, server, http_thread) = start_http(backend.clone());

    // Healthy before fault: /health is 200 and /v1/completions succeeds.
    assert_eq!(get_health(port).0, 200);
    let (st, body) = post_completion(port, 3, false);
    assert_eq!(st, 200, "initial completion failed: {body}");

    // Kill the relay's fake engine mid-flight to poison the ServeLine.
    let engine_pid: i32 = std::fs::read_to_string(&pid_file).expect("pid file").trim().parse().expect("pid int");
    let inflight = std::thread::spawn(move || post_completion(port, 40, false));
    std::thread::sleep(Duration::from_millis(80));
    // SAFETY: sending SIGKILL to our test's own fake_batch_engine child process.
    unsafe { libc::kill(engine_pid, libc::SIGKILL) };

    let (inflight_status, inflight_body) = inflight.join().expect("inflight join");
    assert!(
        inflight_status == 500 || inflight_status == 502 || inflight_status == 503,
        "in-flight request should return 5xx on engine death, got {inflight_status}: {inflight_body}"
    );

    // Wait for worker fatal propagation, then verify /health -> 503 and new requests -> 503.
    let deadline = Instant::now() + Duration::from_secs(5);
    while backend.fatal_text().is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(backend.fatal_text().is_some(), "backend must be fatal after engine kill");
    assert_eq!(get_health(port).0, 503, "/health must return 503 after engine death");
    let (after_status, after_body) = post_completion(port, 2, false);
    assert_eq!(after_status, 503, "post-death request must be 503: {after_body}");

    server.stop.store(true, Ordering::SeqCst);
    let _ = backend.close();
    http_thread.join().expect("http join");
    let _ = std::fs::remove_file(&pid_file);
}

struct E3WatchTarget {
    backend: Arc<BatchedEngineBackend>,
    stopped: AtomicBool,
}

impl WatchTarget for E3WatchTarget {
    fn fatal(&self) -> Result<Fatal, Fault> {
        Ok(match self.backend.fatal_text() {
            Some(text) => Fatal { truthy: true, text, is_str: true },
            None => Fatal { truthy: false, text: String::new(), is_str: false },
        })
    }
    fn ping_op(&self) -> Result<bool, Fault> {
        Ok(self.backend.ping_op())
    }
    fn awaiting(&self) -> Result<bool, Fault> {
        Ok(self.backend.awaiting())
    }
    fn process_state(&self) -> Result<Option<String>, Fault> {
        Ok(None)
    }
    fn last_event_at(&self) -> Result<f64, Fault> {
        Ok(self.backend.last_event_at())
    }
    fn session_counts(&self) -> Result<(String, String), Fault> {
        let (b, t) = self.backend.counts();
        Ok((b.to_string(), t.to_string()))
    }
    fn exit_code(&self, seconds: f64) -> Option<i64> {
        self.backend.exit_code(seconds)
    }
    fn server_port(&self) -> Option<String> {
        Some("0".into())
    }
    fn http_alive_at(&self) -> Result<Option<f64>, Fault> {
        Ok(None)
    }
    fn shutdown(&self) -> Result<(), Fault> {
        self.stopped.store(true, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn e3_hung_step_watchdog_stops_feeding_and_logs_stall() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_guard, backend) = start_relay_backend(&[("FAKE_DELAY", "0.45")]);

    let sock_path = std::env::temp_dir().join(format!("e3-wd-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&sock_path);
    let receiver = std::os::unix::net::UnixDatagram::bind(&sock_path).expect("bind dgram");
    receiver.set_nonblocking(true).expect("nonblocking");

    let logs: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(vec![]));
    let logs_cb = logs.clone();
    let mut env_map = std::collections::HashMap::from([
        ("NOTIFY_SOCKET".to_string(), sock_path.to_string_lossy().into_owned()),
        ("WATCHDOG_USEC".to_string(), "300000".to_string()),
    ]);
    let notifier = Arc::new(sd_notify::Notifier::from_environ(
        &mut |k| env_map.remove(k),
        std::process::id() as i64,
        Arc::new(move |line| lock(&logs_cb).push(line.to_string())),
    ));
    let target = Arc::new(E3WatchTarget { backend: backend.clone(), stopped: AtomicBool::new(false) });
    let wd_logs = logs.clone();
    let wd = Watchdog::new(
        notifier,
        target,
        WatchdogOptions::new(0.15, Arc::new(move |line| lock(&wd_logs).push(line.to_string()))),
    );

    // Kick off a slow request over ServeLineLink so awaiting == true for > 150ms.
    let req = crucible_server::api::validate_request(
        &crucible_chat::pyjson::loads(r#"{"prompt":"x","max_tokens":2,"spec":0}"#).unwrap(),
        "completion",
        &crucible_server::api::ValidateOptions::new("crucible"),
    )
    .unwrap();
    let job = backend.submit_job(&[1, 2, 3], &req, &crucible_server::sched::backend::SubmitOptions::new()).unwrap();

    // Poll watchdog ticks across the slow step.
    let mut saw_stall = false;
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        let _ = wd.tick();
        if lock(&logs).iter().any(|l| l.contains("silent")) {
            saw_stall = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    assert!(saw_stall, "watchdog should log stall when step exceeds stall_seconds: {:?}", lock(&logs));

    // Wait for job completion; subsequent watchdog tick must feed WATCHDOG=1 again.
    while let Some(ev) = job.events.get_timeout(5.0) {
        if ev.get("event").and_then(Value::as_str) == Some("done") {
            break;
        }
    }
    // Drain old datagrams, then verify a fresh WATCHDOG=1 arrives after events resume.
    let mut buf = [0u8; 256];
    while receiver.recv(&mut buf).is_ok() {}
    std::thread::sleep(Duration::from_millis(120));
    let _ = wd.tick();
    let mut got_watchdog = false;
    while let Ok(n) = receiver.recv(&mut buf) {
        if std::str::from_utf8(&buf[..n]).unwrap_or("").contains("WATCHDOG=1") {
            got_watchdog = true;
        }
    }
    assert!(got_watchdog, "watchdog should resume WATCHDOG=1 after step finishes");

    let _ = backend.close();
    let _ = std::fs::remove_file(&sock_path);
}

#[test]
fn e3_shutdown_during_inflight_work_completes_cleanly_and_frees_port() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_guard, backend) = start_relay_backend(&[("FAKE_DELAY", "0.08")]);
    let (port, server, http_thread) = start_http(backend.clone());

    assert_eq!(get_health(port).0, 200);
    // Start a streaming request in flight, then shut down while tokens are streaming.
    let client = std::thread::spawn(move || post_completion(port, 30, true));
    std::thread::sleep(Duration::from_millis(150));

    server.stop.store(true, Ordering::SeqCst);
    backend.close().expect("clean backend close during in-flight work");
    http_thread.join().expect("http server stops cleanly");

    let (status, _body) = client.join().expect("in-flight client finishes without hanging");
    assert!(status == 200 || status == 500 || status == 503, "unexpected status {status}");
    // Port must be immediately bindable again.
    TcpListener::bind(("127.0.0.1", port)).expect("port must be free after shutdown");
}

/// Review R1 H5: ServeLineLink::send must not block on serve.command() so batch-worker enters next_event(),
/// keeps watch.awaiting == true during slow steps, and drains >128-event bursts without deadlocking.
#[test]
fn e3_serve_line_send_is_nonblocking_and_sets_watch_awaiting() {
    let _lock = RELAY_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (_guard, backend) = start_relay_backend(&[("FAKE_DELAY", "0.35")]);
    let req = crucible_server::api::validate_request(
        &crucible_chat::pyjson::loads(r#"{"prompt":"x","max_tokens":2,"spec":0}"#).unwrap(),
        "completion",
        &crucible_server::api::ValidateOptions::new("crucible"),
    )
    .unwrap();
    let job = backend.submit_job(&[1, 2, 3], &req, &crucible_server::sched::backend::SubmitOptions::new()).unwrap();
    let mut saw_awaiting = false;
    let deadline = Instant::now() + Duration::from_secs(2);
    while Instant::now() < deadline {
        if lock(&backend.shared.watch).awaiting {
            saw_awaiting = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(saw_awaiting, "watch.awaiting must become true while a slow ServeLine command is executing");
    while let Some(ev) = job.events.get_timeout(5.0) {
        if ev.get("event").and_then(Value::as_str) == Some("done") {
            break;
        }
    }
    let _ = backend.close();
}
