//! Test helpers: requests, the fake engine launcher, scripted backends, and the collect loops of the Python tests.
use super::backend::{os_environ, EngineConfig, Shared};
use super::batch::{Batch, LiveRequest};
use super::batch_backend::{BatchOptions, BatchedEngineBackend};
use super::clock::FakeClock;
use super::job::{JobParts, SchedJob};
use super::lines::CaptureSink;
use super::link::ScriptLink;
use crate::api::{validate_request, ValidateOptions};
use crate::request::Request;
use crucible_chat::{pyjson, Dict, Value};
use std::path::PathBuf;
use std::sync::Arc;

/// json text to a Value (test data).
pub fn v(text: &str) -> Value {
    match pyjson::loads(text) {
        Ok(value) => value,
        Err(e) => panic!("bad test JSON {text}: {e:?}"),
    }
}

pub fn d(text: &str) -> Dict {
    match v(text) {
        Value::Dict(d) => d,
        other => panic!("not a dict: {other:?}"),
    }
}

/// validate_request(body, kind, "crucible")
pub fn request_kind(body: &str, kind: &str) -> Request {
    match validate_request(&v(body), kind, &ValidateOptions::new("crucible")) {
        Ok(r) => r,
        Err(e) => panic!("request {body}: {}", e.message),
    }
}

/// validate_request(dict(prompt="x", max_tokens=n, spec=0, ...), "completion", "crucible")
pub fn request(max_tokens: i64) -> Request {
    request_kind(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}, "spec": 0}}"#), "completion")
}

pub fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The Python of the fake engine: CRUCIBLE_TEST_PYTHON, else python3 (the fixture uses the standard library only).
pub fn python() -> String {
    std::env::var("CRUCIBLE_TEST_PYTHON").unwrap_or_else(|_| "python3".into())
}

/// BatchedEngineBackend("unused", "unused", context=128, streams=2, output_timeout=.3) on fake_batch_engine.py, with
/// these FAKE_* variables (the patch.dict(os.environ) of the Python tests).
pub fn fake_options(env: &[(&str, &str)]) -> BatchOptions {
    let mut environ = os_environ();
    environ.retain(|k, _| !k.starts_with("FAKE_") && k != "CRUCIBLE_SPEC_SPAN" && k != "CRUCIBLE_PACKED_ROWS");
    for (k, val) in env {
        environ.insert(k.to_string(), val.to_string());
    }
    let fake = repo().join("tests/fake_batch_engine.py");
    BatchOptions {
        context: 128,
        streams: 2,
        output_timeout: 0.3,
        environ: Some(environ),
        launcher: Some(vec![python(), fake.to_string_lossy().to_string()]),
        sink: Some(Arc::new(CaptureSink::default())),
        ..BatchOptions::default()
    }
}

/// A started backend; close() runs at drop.
pub struct Started {
    pub backend: Arc<BatchedEngineBackend>,
    pub sink: Arc<CaptureSink>,
}

impl std::ops::Deref for Started {
    type Target = BatchedEngineBackend;
    fn deref(&self) -> &BatchedEngineBackend {
        &self.backend
    }
}

impl Drop for Started {
    fn drop(&mut self) {
        if let Err(e) = self.backend.close() {
            eprintln!("close: {e}");
        }
    }
}

pub fn start(mut options: BatchOptions) -> Started {
    let sink = Arc::new(CaptureSink::default());
    options.sink = Some(sink.clone());
    match BatchedEngineBackend::start(options) {
        Ok(backend) => Started { backend, sink },
        Err(e) => panic!("start: {e}"),
    }
}

/// Keep the decode deadline from expiring between the two prefill commands under load.
pub fn freeze_clock(options: &mut BatchOptions) {
    options.clock = Some(Arc::new(FakeClock::at(1.0)));
}

/// The worker takes the state lock before each admission pass. Queue both jobs before it can start.
pub fn submit_pair(b: &Started, first: (i64, &Request), peer: (i64, &Request)) -> [Arc<SchedJob>; 2] {
    b.with_state(|_| {
        [first, peer].map(|(id, req)| b.submit_job(&[id], req, &super::backend::SubmitOptions::new()).expect("submit"))
    })
}

/// The collect loop: token IDs until done (an error event fails the test); returns the IDs and the done event.
pub fn collect_done(job: &SchedJob) -> (Vec<i64>, Value) {
    collect_done_with_timeout(job, 5.0)
}

pub fn collect_done_with_timeout(job: &SchedJob, seconds: f64) -> (Vec<i64>, Value) {
    let mut ids = vec![];
    loop {
        let Some(event) = job.events.get_timeout(seconds) else { panic!("no event within {seconds} s after {ids:?}") };
        match event.get("event").and_then(Value::as_str) {
            Some("error") => panic!("error event: {event:?}"),
            Some("done") => {
                assert_eq!(
                    event.get("completion_tokens").and_then(|c| super::lines::int_of(Some(c))),
                    Some(ids.len() as i64)
                );
                return (ids, event);
            }
            _ => ids.push(super::lines::int_of(event.get("id")).unwrap_or(-1)),
        }
    }
}

pub fn collect(job: &SchedJob) -> Vec<i64> {
    collect_done(job).0
}

/// The interleave tests' collect: an error event ends the list with -1.
pub fn collect_or_error(job: &SchedJob) -> Vec<i64> {
    let mut ids = vec![];
    loop {
        let Some(event) = job.events.get_timeout(5.0) else { panic!("no event within 5 s after {ids:?}") };
        match event.get("event").and_then(Value::as_str) {
            Some("error") => {
                ids.push(-1);
                return ids;
            }
            Some("done") => return ids,
            _ => ids.push(super::lines::int_of(event.get("id")).unwrap_or(-1)),
        }
    }
}

pub fn wait_for(what: &str, mut predicate: impl FnMut() -> bool) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !predicate() {
        assert!(std::time::Instant::now() < deadline, "the fixture did not reach the state: {what}");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
}

/// value == json (Python ==; Value has no PartialEq)
pub fn same(value: Option<&Value>, json: &str) -> bool {
    value.is_some_and(|value| crucible_chat::value::py_eq(value, &v(json)))
}

/// A float or int field as f64.
pub fn num(value: Option<&Value>) -> Option<f64> {
    match value {
        Some(Value::Float(f)) => Some(*f),
        Some(Value::Int(i)) => Some(*i as f64),
        _ => None,
    }
}

pub fn ints(ids: &[i64]) -> Vec<i64> {
    ids.to_vec()
}

/// A scratch folder in the project (not /tmp); it is removed at drop (the TemporaryDirectory of the Python tests).
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new() -> Scratch {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = repo().join(format!(".test-scratch/{}-{n}", std::process::id()));
        if let Err(e) = std::fs::create_dir_all(&path) {
            panic!("scratch {path:?}: {e}");
        }
        Scratch(path)
    }

    pub fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().to_string()
    }

    pub fn read(&self, name: &str) -> String {
        std::fs::read_to_string(self.0.join(name)).unwrap_or_default()
    }
}

impl Default for Scratch {
    fn default() -> Scratch {
        Scratch::new()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            eprintln!("scratch {:?}: {e}", self.0);
        }
    }
}

/// The ops of the trace since t.
pub fn trace_ops(b: &BatchedEngineBackend, since: f64) -> Vec<(String, Vec<i64>)> {
    b.shared
        .trace
        .since(since)
        .iter()
        .map(|e| (e.op.clone(), e.request_ids.iter().filter_map(|id| super::lines::int_of(Some(id))).collect()))
        .collect()
}

/// The collect loop that keeps every event (to the done event).
pub fn events_to_done(job: &SchedJob) -> Vec<Value> {
    let mut events: Vec<Value> = vec![];
    while events.last().and_then(|e| e.get("event")).and_then(Value::as_str) != Some("done") {
        match job.events.get_timeout(5.0) {
            Some(event) => events.push(event),
            None => panic!("no event within 5 s after {events:?}"),
        }
    }
    events
}

/// A worker state on a scripted engine (object.__new__(BatchedEngineBackend) of the Python tests).
pub struct Scripted {
    pub batch: Batch,
    pub link: Arc<ScriptLink>,
    pub clock: Arc<FakeClock>,
    pub sink: Arc<CaptureSink>,
}

pub fn scripted() -> Scripted {
    let clock = Arc::new(FakeClock::default());
    let sink = Arc::new(CaptureSink::default());
    let shared = Arc::new(Shared::new(
        EngineConfig { bounds_think_cap: false, counts_stall: true, ..Default::default() },
        clock.clone(),
        sink.clone(),
    ));
    let link = ScriptLink::new();
    let batch = Batch::new(shared, link.clone());
    Scripted { batch, link, clock, sink }
}

/// Job(dict(...)) with a queue size.
pub fn job_with(payload: Dict, capacity: usize) -> Arc<SchedJob> {
    let mut parts = JobParts::new(payload, 0.0);
    parts.capacity = capacity;
    SchedJob::from_parts(parts)
}

pub fn job(payload: &str) -> Arc<SchedJob> {
    job_with(d(payload), 32)
}

/// dict(ids=list(range(n)), ...) as JSON text
pub fn range_ids(n: i64) -> String {
    let ids: Vec<String> = (0..n).map(|i| i.to_string()).collect();
    format!("[{}]", ids.join(","))
}

pub fn live(job: Arc<SchedJob>) -> LiveRequest {
    LiveRequest::new(job)
}
