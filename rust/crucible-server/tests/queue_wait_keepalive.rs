//! Queue wait header and streaming pre-first-token keepalive coverage.
use crucible_chat::pyjson;
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::{Wire, QUEUE_WAIT_HEADER};
use crucible_server::{dict, Dict, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct StubLog;

impl Log for StubLog {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}

#[derive(Clone, Default)]
struct Captured {
    status: Vec<u16>,
    headers: Vec<(String, String)>,
    writes: Vec<String>,
}

struct MemoryConn {
    record: Arc<Mutex<Captured>>,
    body: Vec<u8>,
    gone: Arc<AtomicBool>,
    auto_gone_after: Option<usize>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        self.record.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.record.lock().unwrap().headers.push((name.to_string(), value.to_string()));
    }
    fn end_headers(&mut self) -> Result<(), Fail> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        let mut record = self.record.lock().unwrap();
        record.writes.push(String::from_utf8_lossy(data).into_owned());
        if self.auto_gone_after.is_some_and(|n| record.writes.len() >= n) {
            self.gone.store(true, Ordering::SeqCst);
        }
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.gone.load(Ordering::SeqCst)
    }
    fn read_body(&mut self, _: usize) -> Result<Vec<u8>, Fail> {
        Ok(std::mem::take(&mut self.body))
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

struct Tok;

impl Tokenizer for Tok {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, _: &str) -> bool {
        false
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 2, 3])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((vec![1, 2, 3], vec![]))
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok("hi".into())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, _: i64) -> Res<String> {
        Ok("ok".into())
    }
    fn decode(&self, _: &[i64]) -> Res<String> {
        Ok("ok".into())
    }
}

struct Plan {
    queue_s: Option<f64>,
    delay: Duration,
    refuse: bool,
}

struct JobState {
    events: VecDeque<Value>,
    ready_at: Option<Instant>,
    cancelled: Arc<AtomicBool>,
}

struct FakeJob {
    state: Mutex<JobState>,
    turn: Dict,
}

impl Job for FakeJob {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let mut state = self.state.lock().unwrap();
        if state.cancelled.load(Ordering::SeqCst) {
            return Ok(None);
        }
        if let Some(ready) = state.ready_at {
            if Instant::now() < ready {
                drop(state);
                std::thread::sleep(Duration::from_secs_f64(timeout.max(0.001)));
                return Ok(None);
            }
            state.ready_at = None;
        }
        Ok(state.events.pop_front())
    }
    fn cancel(&self) {
        self.state.lock().unwrap().cancelled.store(true, Ordering::SeqCst);
    }
    fn turn(&self) -> Value {
        Value::Dict(self.turn.clone())
    }
}

struct Engine {
    plans: Mutex<VecDeque<Plan>>,
    cancelled: Mutex<Vec<Arc<AtomicBool>>>,
}

impl Engine {
    fn new(plans: Vec<Plan>) -> Arc<Engine> {
        Arc::new(Engine {
            plans: Mutex::new(plans.into()),
            cancelled: Mutex::new(vec![]),
        })
    }
    fn all_cancelled(&self) -> bool {
        let flags = self.cancelled.lock().unwrap();
        !flags.is_empty() && flags.iter().all(|flag| flag.load(Ordering::SeqCst))
    }
}

impl Backend for Engine {
    fn choice_slots(&self) -> i64 {
        4
    }
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        let plan = self.plans.lock().unwrap().pop_front().expect("a plan");
        if plan.refuse {
            return Err(ApiError::status("The engine is busy.", 503).into());
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        self.cancelled.lock().unwrap().push(cancelled.clone());
        let mut turn = crucible_server::metrics::new_turn_for(Value::Int(7));
        turn.insert("t_submit".into(), Value::Float(10.0));
        let first_gpu = plan.queue_s.map(|s| Value::Float(10.0 + s)).unwrap_or(Value::Null);
        turn.insert("t_first_gpu".into(), first_gpu);
        let events = VecDeque::from(vec![
            Value::Dict(dict! {"event" => "token", "id" => 1i64}),
            Value::Dict(dict! {
                "event" => "done", "finish_reason" => "stop",
                "prompt_tokens" => ids.len() as i64, "completion_tokens" => 1i64,
            }),
        ]);
        let ready_at = (plan.delay > Duration::ZERO).then(|| Instant::now() + plan.delay);
        Ok(Arc::new(FakeJob {
            state: Mutex::new(JobState { events, ready_at, cancelled }),
            turn,
        }))
    }
}

fn json(text: &str) -> Value {
    pyjson::loads(text).unwrap()
}

fn service(engine: Arc<Engine>) -> Service {
    Service::new(
        engine,
        Arc::new(Tok),
        ServiceOptions::default(),
        None,
        None,
        Arc::new(StubLog),
    )
}

fn dispatch(service: &Service, path: &str, body: &Value, auto_gone_after: Option<usize>) -> Captured {
    let raw = pyjson::dumps(body).into_bytes();
    let incoming = Incoming {
        command: "POST".into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), raw.len().to_string()),
        ])),
    };
    let record = Arc::new(Mutex::new(Captured::default()));
    let conn = MemoryConn {
        record: record.clone(),
        body: raw,
        gone: Arc::new(AtomicBool::new(false)),
        auto_gone_after,
    };
    let wire = Wire {
        conn: Box::new(conn),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(StubLog),
        canary: false,
    };
    Handler::new(service, wire, incoming).dispatch_raising().unwrap();
    let captured = record.lock().unwrap().clone();
    captured
}

fn header<'a>(captured: &'a Captured, name: &str) -> Option<&'a str> {
    captured.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

fn plan(queue_s: Option<f64>, delay: Duration, refuse: bool) -> Plan {
    Plan { queue_s, delay, refuse }
}

#[test]
fn non_streaming_queue_wait_header_on_all_routes() {
    let bodies = [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8}"#),
        ("/v1/completions", r#"{"prompt":"Go","max_tokens":8}"#),
        ("/v1/messages", r#"{"model":"crucible","max_tokens":8,"messages":[{"role":"user","content":"Go"}]}"#),
        ("/v1/responses", r#"{"model":"crucible","input":"Go","max_output_tokens":8}"#),
    ];
    for (path, text) in bodies {
        let engine = Engine::new(vec![plan(Some(0.25), Duration::ZERO, false)]);
        let svc = service(engine);
        let captured = dispatch(&svc, path, &json(text), None);
        assert_eq!(captured.status, [200], "{path}: {:?}", captured.writes);
        assert_eq!(header(&captured, QUEUE_WAIT_HEADER), Some("250"), "{path}");
    }
    let engine = Engine::new(vec![
        plan(Some(0.1), Duration::ZERO, false),
        plan(Some(0.25), Duration::ZERO, false),
    ]);
    let svc = service(engine);
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"n":2}"#);
    let captured = dispatch(&svc, "/v1/chat/completions", &body, None);
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), Some("250"));
}

#[test]
fn queue_wait_header_omitted_when_missing_or_error() {
    let engine = Engine::new(vec![plan(None, Duration::ZERO, false)]);
    let svc = service(engine);
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8}"#);
    let captured = dispatch(&svc, "/v1/chat/completions", &body, None);
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);

    let engine = Engine::new(vec![]);
    let svc = service(engine);
    let captured = dispatch(&svc, "/v1/chat/completions", &json(r#"{"messages":"bad"}"#), None);
    assert!(captured.status.first().is_some_and(|s| (400..500).contains(s)));
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);

    let engine = Engine::new(vec![plan(Some(0.25), Duration::ZERO, true)]);
    let svc = service(engine);
    let captured = dispatch(&svc, "/v1/chat/completions", &body, None);
    assert!(captured.status.first().is_some_and(|s| *s >= 500));
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);
}

static KEEPALIVE_LOCK: Mutex<()> = Mutex::new(());

struct Restore {
    old: crucible_server::tunables::Tunables,
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for Restore {
    fn drop(&mut self) {
        let mut patch = Dict::new();
        patch.insert("POLL_SECONDS".into(), Value::Float(self.old.poll_seconds));
        patch.insert("KEEPALIVE_SECONDS".into(), Value::Float(self.old.keepalive_seconds));
        let _ = crucible_server::tunables::apply(&patch);
    }
}

fn short_keepalive() -> Restore {
    let guard = KEEPALIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let old = crucible_server::tunables::get();
    let patch = dict! {"POLL_SECONDS" => 0.01f64, "KEEPALIVE_SECONDS" => 0.05f64};
    crucible_server::tunables::apply(&patch).unwrap();
    Restore { old, _guard: guard }
}

fn keepalive_count_before_first_data(writes: &[String]) -> usize {
    let text = writes.concat();
    let first_data = text.find("data:").unwrap_or(text.len());
    text[..first_data].matches(": keepalive\n\n").count()
}

#[test]
fn streaming_keepalive_before_first_token_all_paths() {
    let _restore = short_keepalive();
    let delay = Duration::from_millis(350);
    let cases: [(&str, &str, usize); 4] = [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true}"#, 1),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true,"n":2}"#,
            2,
        ),
        (
            "/v1/messages",
            r#"{"model":"crucible","max_tokens":8,"messages":[{"role":"user","content":"Go"}],"stream":true}"#,
            1,
        ),
        (
            "/v1/responses",
            r#"{"model":"crucible","input":"Go","max_output_tokens":8,"stream":true}"#,
            1,
        ),
    ];
    for (path, text, choices) in cases {
        let plans = (0..choices).map(|_| plan(Some(0.25), delay, false)).collect();
        let engine = Engine::new(plans);
        let svc = service(engine);
        let captured = dispatch(&svc, path, &json(text), None);
        assert_eq!(captured.status, [200], "{path}: {:?}", captured.writes);
        let count = keepalive_count_before_first_data(&captured.writes);
        assert!(count >= 2, "{path} (n={choices}) keepalives before first data: {count}; writes={:?}", captured.writes);
    }
}

#[test]
fn disconnect_during_queued_keepalive_cancels_jobs() {
    let _restore = short_keepalive();
    let delay = Duration::from_secs(5);
    for (choices, body) in [
        (1, r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true}"#),
        (2, r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true,"n":2}"#),
    ] {
        let plans = (0..choices).map(|_| plan(Some(0.25), delay, false)).collect();
        let engine = Engine::new(plans);
        let svc = service(engine.clone());
        let started = Instant::now();
        let captured = dispatch(&svc, "/v1/chat/completions", &json(body), Some(1));
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(2), "disconnect took {elapsed:?}");
        assert!(engine.all_cancelled(), "every backend job is cancelled for n={choices}");
        assert_eq!(captured.status, [200]);
    }
}
