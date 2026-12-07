//! Test fakes of the Service collaborators (the Python tests use SimpleNamespace objects and small classes).
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::{Dict, Value};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// metrics.emit and log_message into a list.
#[derive(Default)]
pub struct Lines {
    pub emitted: Mutex<Vec<String>>,
    pub stderr: Mutex<Vec<String>>,
}

impl Log for Lines {
    fn emit(&self, line: &str) {
        self.emitted.lock().unwrap().push(line.to_string());
    }
    fn stderr(&self, text: &str) {
        self.stderr.lock().unwrap().push(text.to_string());
    }
}

impl Lines {
    pub fn emitted(&self) -> Vec<String> {
        self.emitted.lock().unwrap().clone()
    }
}

/// A job whose events are a fixed queue (queue.Empty when it is empty) and whose cancel flag is visible.
#[derive(Default)]
pub struct QueueJob {
    pub events: Mutex<VecDeque<Value>>,
    pub cancelled: AtomicBool,
}

impl QueueJob {
    pub fn new(events: Vec<Value>) -> Arc<QueueJob> {
        Arc::new(QueueJob { events: Mutex::new(events.into()), cancelled: AtomicBool::new(false) })
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

impl Job for QueueJob {
    fn next_event(&self, _timeout: f64) -> Res<Option<Value>> {
        Ok(self.events.lock().unwrap().pop_front())
    }
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

/// What FakeBackend.submit does.
pub enum Submit {
    Job(Arc<QueueJob>),
    Refuse(ApiError),
    Fault(&'static str),
}

/// A backend with a context value, a vocabulary and a scripted submit.
pub struct FakeBackend {
    pub context: Value,
    pub vocab: i64,
    pub submit: Mutex<Option<Submit>>,
    pub submissions: Mutex<Vec<(Vec<i64>, Request, Dict)>>,
    /// session_counts(): its result, or None without the method.
    pub session_counts: Option<Value>,
}

impl FakeBackend {
    pub fn new(context: Value) -> FakeBackend {
        FakeBackend {
            context,
            vocab: 248320,
            submit: Mutex::new(None),
            submissions: Mutex::new(vec![]),
            session_counts: None,
        }
    }
    pub fn with_submit(self, submit: Submit) -> FakeBackend {
        *self.submit.lock().unwrap() = Some(submit);
        self
    }
}

impl Backend for FakeBackend {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        self.submissions.lock().unwrap().push((ids.to_vec(), request.clone(), options.clone()));
        match self.submit.lock().unwrap().as_ref() {
            Some(Submit::Job(job)) => Ok(job.clone()),
            Some(Submit::Refuse(e)) => Err(Fail::Api(e.clone())),
            Some(Submit::Fault(kind)) => Err(Fail::unexpected(kind, "fake submit")),
            None => Err(Fail::unexpected("AttributeError", "no submit")),
        }
    }
    fn context(&self) -> Value {
        self.context.clone()
    }
    fn session_counts(&self) -> Option<Value> {
        self.session_counts.clone()
    }
    fn model_vocab(&self) -> Res<i64> {
        Ok(self.vocab)
    }
    fn model_info_vocab(&self) -> i64 {
        self.vocab
    }
}

/// A tokenizer whose encode gives a fixed ID list per thinking mode, with a set of attributes.
pub struct FakeTokenizer {
    pub has: Vec<&'static str>,
    pub flags: Vec<&'static str>,
    /// encode(request): these IDs (thinking on), or off_ids when the request has thinking off.
    pub ids: Vec<i64>,
    pub off_ids: Option<Vec<i64>>,
    /// next_prompt_ids: the IDs, or a fault of this Python type.
    pub next: Result<Vec<i64>, &'static str>,
    pub seen: Mutex<Vec<Request>>,
    /// step(stream, token) and decode(ids): this text (the Python lambdas return a constant).
    pub text: String,
}

impl FakeTokenizer {
    pub fn new(ids: Vec<i64>) -> FakeTokenizer {
        FakeTokenizer {
            has: vec![],
            flags: vec![],
            ids,
            off_ids: None,
            next: Ok(vec![]),
            seen: Mutex::new(vec![]),
            text: String::new(),
        }
    }
}

impl Tokenizer for FakeTokenizer {
    fn has(&self, name: &str) -> bool {
        self.has.contains(&name)
    }
    fn flag(&self, name: &str) -> bool {
        self.flags.contains(&name)
    }
    fn encode(&self, request: &Request) -> Res<Vec<i64>> {
        Ok(match (&self.off_ids, request.enable_thinking) {
            (Some(off), false) => off.clone(),
            _ => self.ids.clone(),
        })
    }
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((self.encode(request)?, vec![]))
    }
    fn render_chat(&self, _request: &Request) -> Res<String> {
        Ok(String::new())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _stream: &StreamState, _token: i64) -> Res<String> {
        Ok(self.text.clone())
    }
    fn decode(&self, _ids: &[i64]) -> Res<String> {
        Ok(self.text.clone())
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![7, 8])
    }
    fn next_prompt_ids(&self, request: &Request) -> Res<Vec<i64>> {
        self.seen.lock().unwrap().push(request.clone());
        match &self.next {
            Ok(ids) => Ok(ids.clone()),
            Err(kind) => Err(Fail::unexpected(kind, "fake render")),
        }
    }
}

/// Service(backend, tokenizer, **options) with the lines of its log.
/// The fakes may be Arcs that the test keeps, to read their records after the call.
pub fn service(
    backend: impl Into<Arc<FakeBackend>>,
    tokenizer: impl Into<Arc<FakeTokenizer>>,
    options: ServiceOptions,
) -> (Service, Arc<Lines>) {
    let lines = Arc::new(Lines::default());
    let (backend, tokenizer): (Arc<FakeBackend>, Arc<FakeTokenizer>) = (backend.into(), tokenizer.into());
    let s = Service::new(backend, tokenizer, options, None, None, lines.clone());
    (s, lines)
}
