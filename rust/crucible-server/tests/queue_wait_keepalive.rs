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
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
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

/// Releases when the wire has recorded at least two keepalive frames.
struct Gate {
    frames: AtomicUsize,
    released: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate {
            frames: AtomicUsize::new(0),
            released: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        })
    }

    fn record(&self, data: &[u8]) {
        if String::from_utf8_lossy(data).contains(": keepalive\n\n") {
            let count = self.frames.fetch_add(1, Ordering::SeqCst) + 1;
            if count >= 2 {
                self.release();
            }
        }
    }

    fn release(&self) {
        if !self.released.swap(true, Ordering::SeqCst) {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    fn is_released(&self) -> bool {
        self.released.load(Ordering::SeqCst)
    }
}

#[derive(Default)]
struct Probe {
    response_started: AtomicBool,
    polls_while_waiting: AtomicUsize,
    response_started_while_waiting: AtomicBool,
}

struct MemoryConn {
    record: Arc<Mutex<Captured>>,
    body: Vec<u8>,
    gone: Arc<AtomicBool>,
    auto_gone_after: Option<usize>,
    gate: Option<Arc<Gate>>,
    probe: Option<Arc<Probe>>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        if let Some(probe) = &self.probe {
            probe.response_started.store(true, Ordering::SeqCst);
        }
        self.record.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.record.lock().unwrap().headers.push((name.to_string(), value.to_string()));
    }
    fn end_headers(&mut self) -> Result<(), Fail> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
        if let Some(gate) = &self.gate {
            gate.record(data);
        }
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
    fn flag(&self, name: &str) -> bool {
        name == "structured"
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
    gate: Option<Arc<Gate>>,
    never: bool,
    refuse: bool,
    probe: Option<Arc<Probe>>,
}

fn plan(queue_s: Option<f64>) -> Plan {
    Plan { queue_s, gate: None, never: false, refuse: false, probe: None }
}

fn gated_plan(queue_s: Option<f64>, gate: Arc<Gate>, probe: Option<Arc<Probe>>) -> Plan {
    Plan { queue_s, gate: Some(gate), never: false, refuse: false, probe }
}

fn never_plan(queue_s: Option<f64>) -> Plan {
    Plan { queue_s, gate: None, never: true, refuse: false, probe: None }
}

fn refused_plan(queue_s: Option<f64>) -> Plan {
    Plan { queue_s, gate: None, never: false, refuse: true, probe: None }
}

struct JobState {
    events: VecDeque<Value>,
    cancelled: Arc<AtomicBool>,
    gate: Option<Arc<Gate>>,
    never: bool,
    probe: Option<Arc<Probe>>,
}

struct FakeJob {
    state: Mutex<JobState>,
    turn: Dict,
}

impl Job for FakeJob {
    fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
        let mut state = self.state.lock().unwrap();
        if state.cancelled.load(Ordering::SeqCst) {
            return Ok(None);
        }
        if let Some(gate) = &state.gate {
            if !gate.is_released() {
                if let Some(probe) = &state.probe {
                    if probe.response_started.load(Ordering::SeqCst) {
                        probe.response_started_while_waiting.store(true, Ordering::SeqCst);
                    }
                    probe.polls_while_waiting.fetch_add(1, Ordering::SeqCst);
                }
                return Ok(None);
            }
        }
        if state.never {
            return Ok(None);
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
    fn constraint_ready(&self) -> bool {
        true
    }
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
        Ok(Arc::new(FakeJob {
            state: Mutex::new(JobState {
                events,
                cancelled,
                gate: plan.gate,
                never: plan.never,
                probe: plan.probe,
            }),
            turn,
        }))
    }
}

fn json(text: &str) -> Value {
    pyjson::loads(text).unwrap()
}

fn service(engine: Arc<Engine>) -> Service {
    Service::new(engine, Arc::new(Tok), ServiceOptions::default(), None, None, Arc::new(StubLog))
}

#[derive(Default, Clone)]
struct DispatchOptions {
    auto_gone_after: Option<usize>,
    gate: Option<Arc<Gate>>,
    probe: Option<Arc<Probe>>,
    record: Option<Arc<Mutex<Captured>>>,
}

fn dispatch_opts(service: &Service, path: &str, body: &Value, opts: DispatchOptions) -> Captured {
    let raw = pyjson::dumps(body).into_bytes();
    let incoming = Incoming {
        command: "POST".into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), raw.len().to_string()),
        ])),
    };
    let record = opts.record.unwrap_or_else(|| Arc::new(Mutex::new(Captured::default())));
    let conn = MemoryConn {
        record: record.clone(),
        body: raw,
        gone: Arc::new(AtomicBool::new(false)),
        auto_gone_after: opts.auto_gone_after,
        gate: opts.gate,
        probe: opts.probe,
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
    drop(record);
    captured
}

fn dispatch(service: &Service, path: &str, body: &Value) -> Captured {
    dispatch_opts(service, path, body, DispatchOptions::default())
}

fn header<'a>(captured: &'a Captured, name: &str) -> Option<&'a str> {
    captured.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

static KEEPALIVE_LOCK: Mutex<()> = Mutex::new(());

fn lock_tunables() -> MutexGuard<'static, ()> {
    KEEPALIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct Restore(crucible_server::tunables::Tunables);

impl Drop for Restore {
    fn drop(&mut self) {
        let mut patch = Dict::new();
        patch.insert("POLL_SECONDS".into(), Value::Float(self.0.poll_seconds));
        patch.insert("KEEPALIVE_SECONDS".into(), Value::Float(self.0.keepalive_seconds));
        let _ = crucible_server::tunables::apply(&patch);
    }
}

fn tune(poll: f64, keepalive: f64) -> Restore {
    let old = crucible_server::tunables::get();
    let patch = dict! {"POLL_SECONDS" => poll, "KEEPALIVE_SECONDS" => keepalive};
    crucible_server::tunables::apply(&patch).unwrap();
    Restore(old)
}

fn keepalives_before_data(writes: &[String]) -> (usize, bool) {
    let text = writes.concat();
    let Some(first_data) = text.find("data:") else { return (0, false) };
    let count = text[..first_data].matches(": keepalive\n\n").count();
    (count, text[first_data..].starts_with("data: "))
}

#[test]
fn non_streaming_queue_wait_header_on_all_routes() {
    let _lock = lock_tunables();
    let bodies = [
        ("/v1/chat/completions", r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8}"#),
        ("/v1/completions", r#"{"prompt":"Go","max_tokens":8}"#),
        ("/v1/messages", r#"{"model":"crucible","max_tokens":8,"messages":[{"role":"user","content":"Go"}]}"#),
        ("/v1/responses", r#"{"model":"crucible","input":"Go","max_output_tokens":8}"#),
    ];
    for (path, text) in bodies {
        let engine = Engine::new(vec![plan(Some(0.25))]);
        let svc = service(engine);
        let captured = dispatch(&svc, path, &json(text));
        assert_eq!(captured.status, [200], "{path}: {:?}", captured.writes);
        assert_eq!(header(&captured, QUEUE_WAIT_HEADER), Some("250"), "{path}");
    }
    let engine = Engine::new(vec![plan(Some(0.0))]);
    let svc = service(engine);
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8}"#);
    let captured = dispatch(&svc, "/v1/chat/completions", &body);
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), Some("0"));
    for queues in [[0.1, 0.25], [0.25, 0.1]] {
        let engine = Engine::new(vec![plan(Some(queues[0])), plan(Some(queues[1]))]);
        let svc = service(engine);
        let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"n":2}"#);
        let captured = dispatch(&svc, "/v1/chat/completions", &body);
        assert_eq!(captured.status, [200]);
        assert_eq!(header(&captured, QUEUE_WAIT_HEADER), Some("250"), "{queues:?}");
    }
}

#[test]
fn queue_wait_header_omitted_when_missing_or_error() {
    let _lock = lock_tunables();
    let engine = Engine::new(vec![plan(None)]);
    let svc = service(engine);
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8}"#);
    let captured = dispatch(&svc, "/v1/chat/completions", &body);
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);

    let engine = Engine::new(vec![]);
    let svc = service(engine);
    let captured = dispatch(&svc, "/v1/chat/completions", &json(r#"{"messages":"bad"}"#));
    assert!(captured.status.first().is_some_and(|s| (400..500).contains(s)));
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);

    let engine = Engine::new(vec![refused_plan(Some(0.25))]);
    let svc = service(engine);
    let captured = dispatch(&svc, "/v1/chat/completions", &body);
    assert!(captured.status.first().is_some_and(|s| *s >= 500));
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);
}

#[test]
fn streaming_keepalive_before_first_token_all_paths() {
    let _lock = lock_tunables();
    let _restore = tune(0.001, 0.02);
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
        ("/v1/responses", r#"{"model":"crucible","input":"Go","max_output_tokens":8,"stream":true}"#, 1),
    ];
    for (path, text, choices) in cases {
        let gate = Gate::new();
        let plans = (0..choices).map(|_| gated_plan(Some(0.25), gate.clone(), None)).collect();
        let engine = Engine::new(plans);
        let svc = service(engine);
        let captured = dispatch_opts(
            &svc,
            path,
            &json(text),
            DispatchOptions { gate: Some(gate), ..Default::default() },
        );
        assert_eq!(captured.status, [200], "{path}: {:?}", captured.writes);
        assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None, "{path}");
        let (count, has_data) = keepalives_before_data(&captured.writes);
        assert!(has_data, "{path} (n={choices}) has a data frame: {:?}", captured.writes);
        assert!(count >= 2, "{path} (n={choices}) keepalives before first data: {count}");
    }
}

#[test]
fn disconnect_during_queued_keepalive_cancels_jobs() {
    let _lock = lock_tunables();
    let _restore = tune(0.001, 0.02);
    for (choices, body) in [
        (1, r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true}"#),
        (2, r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true,"n":2}"#),
    ] {
        let plans = (0..choices).map(|_| never_plan(Some(0.25))).collect();
        let engine = Engine::new(plans);
        let svc = service(engine.clone());
        let started = Instant::now();
        let captured = dispatch_opts(
            &svc,
            "/v1/chat/completions",
            &json(body),
            DispatchOptions { auto_gone_after: Some(1), ..Default::default() },
        );
        let elapsed = started.elapsed();
        assert!(elapsed < Duration::from_secs(2), "disconnect took {elapsed:?}");
        assert!(engine.all_cancelled(), "every backend job is cancelled for n={choices}");
        assert_eq!(captured.status, [200]);
    }
}

#[test]
fn explicit_constraint_defers_stream_headers_and_keepalives_until_first_event() {
    let _lock = lock_tunables();
    let _restore = tune(0.001, 0.0);
    let path = "/v1/chat/completions";
    let explicit = json(
        r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true,"response_format":{"type":"json_object"}}"#,
    );
    let gate = Gate::new();
    let probe = Arc::new(Probe::default());
    let engine = Engine::new(vec![gated_plan(Some(0.25), gate.clone(), Some(probe.clone()))]);
    let svc = service(engine);
    let record = Arc::new(Mutex::new(Captured::default()));
    let captured = std::thread::scope(|scope| {
        let opts = DispatchOptions {
            record: Some(record.clone()),
            probe: Some(probe.clone()),
            ..Default::default()
        };
        let handle = scope.spawn(|| dispatch_opts(&svc, path, &explicit, opts));
        while probe.polls_while_waiting.load(Ordering::SeqCst) == 0 && !handle.is_finished() {
            std::thread::yield_now();
        }
        assert!(probe.polls_while_waiting.load(Ordering::SeqCst) > 0, "handler finished early: {:?}", record.lock().unwrap().status);
        {
            let running = record.lock().unwrap();
            assert!(running.status.is_empty(), "headers wait for the first event: {:?}", running.status);
            assert!(running.writes.is_empty(), "keepalives wait for the first event: {:?}", running.writes);
            assert_eq!(header(&running, QUEUE_WAIT_HEADER), None);
        }
        assert!(!probe.response_started.load(Ordering::SeqCst));
        gate.release();
        handle.join().unwrap()
    });
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);
    assert!(!probe.response_started_while_waiting.load(Ordering::SeqCst));
    let text = captured.writes.concat();
    let first_data = text.find("data: ").expect("a data frame arrives");
    assert_eq!(text[..first_data].matches(": keepalive\n\n").count(), 0);

    let gate = Gate::new();
    let probe = Arc::new(Probe::default());
    let engine = Engine::new(vec![gated_plan(Some(0.25), gate.clone(), Some(probe.clone()))]);
    let svc = service(engine);
    let implicit = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":8,"stream":true}"#);
    let captured = dispatch_opts(
        &svc,
        path,
        &implicit,
        DispatchOptions { gate: Some(gate), probe: Some(probe.clone()), ..Default::default() },
    );
    assert_eq!(captured.status, [200]);
    assert_eq!(header(&captured, QUEUE_WAIT_HEADER), None);
    assert!(probe.response_started_while_waiting.load(Ordering::SeqCst));
    let (count, has_data) = keepalives_before_data(&captured.writes);
    assert!(has_data, "a data frame arrives: {:?}", captured.writes);
    assert!(count >= 2, "unconstrained streaming sends keepalives immediately: {count}");
}
