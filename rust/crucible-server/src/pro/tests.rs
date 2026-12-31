//! In-memory HTTP requests with real handler threads, token parsing, continuations, adapters and cancellation.
use super::*;
use crate::conn::{Conn, Headers};
use crate::dict;
use crate::handler::{Handler, Incoming};
use crate::service::{Log, ServiceOptions};
use crate::pyval::TEST_MONOTONIC;
use crate::traits::{Backend, EngineIdentity, Job, JobPhase, JobProgress, JobRef, SamplingLimits, StreamState, Tokenizer};
use crate::wire::Wire;
use crucible_chat::pyjson;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Condvar, Mutex, Weak};

mod requests;
mod scheduler;

const CHAT: &str = "/v1/chat/completions";
const QUESTION: &str = r#""messages":[{"role":"user","content":"Write code in Python"}]"#;

#[derive(Default)]
struct State {
    waves: Mutex<Vec<usize>>,
    active: AtomicUsize,
    issued: AtomicUsize,
    cancelled: AtomicUsize,
    replies: Mutex<String>,
    status: Mutex<Vec<u16>>,
    heat: Mutex<Vec<(u64, String)>>,
    disconnect: usize,
    agree: bool,
    missing_confidence: bool,
    constraint_starts: Mutex<Vec<Option<i64>>>,
    cancel_on_submit: Option<std::sync::OnceLock<std::sync::Weak<Service>>>,
    streams: AtomicUsize,
    fail_submit: bool,
    fail_grammar: bool,
    stop_at: usize,
    context: Option<i64>,
    count_evidence: bool,
    calls: AtomicUsize,
    prompts: Mutex<Vec<String>>,
    /// The first branch decodes. The second one runs its own prompt until the client gets a byte or the test gives up.
    slow_branch: bool,
    /// The prompt rows of the first branch, which ended, and of the second one.
    branch_rows: [i64; 2],
    /// Every job. A wave must not keep the jobs of the wave before it.
    leases: Mutex<Vec<Weak<Trial>>>,
    kept_alive: AtomicBool,
    written: Condvar,
}

struct Fake(Arc<State>);

struct Trial {
    state: Arc<State>,
    serial: usize,
    events: Mutex<VecDeque<Value>>,
    cancelled: AtomicBool,
}

impl Job for Trial {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        if self.state.disconnect > 0 && self.state.waves.lock().unwrap().len() == self.state.disconnect {
            return Ok(None);
        }
        if self.state.slow_branch && self.serial == 1 && !self.state.kept_alive.load(SeqCst) {
            let replies = self.state.replies.lock().unwrap();
            let patience = std::time::Duration::from_secs(10);
            let (replies, _) = self.state.written.wait_timeout_while(replies, patience, |r| r.is_empty()).unwrap();
            self.state.kept_alive.store(!replies.is_empty(), SeqCst);
        }
        self.state.calls.fetch_add(1, SeqCst);
        if self.state.fail_grammar {
            return Ok(Some(Value::Dict(dict! {"event" => "error", "status" => 400i64, "error" => "invalid grammar"})));
        }
        Ok(self.events.lock().unwrap().pop_front())
    }
    fn cancel(&self) {
        if !self.cancelled.swap(true, SeqCst) {
            self.state.active.fetch_sub(1, SeqCst);
            self.state.cancelled.fetch_add(1, SeqCst);
        }
    }
    fn turn(&self) -> Value {
        if self.state.missing_confidence && self.serial >= 4 {
            return Value::Null;
        }
        Value::Dict(dict! {"min_win_conf" => 6.0, "opened_cached" => if self.serial == 0 { 37i64 } else { 5i64 }})
    }
    fn session_key(&self) -> Option<u64> {
        Some(self.serial as u64)
    }
    fn progress(&self) -> Option<JobProgress> {
        let phase = if self.serial == 0 { JobPhase::Ended } else { JobPhase::Prefilling };
        let prefilled = self.state.branch_rows[self.serial.min(1)];
        self.state.slow_branch.then_some(JobProgress { phase, prefilled })
    }
}

impl Fake {
    // Cancel after admission but before the handler can register the jobs.
    fn cancelled_submission(&self, prompt: usize, count: usize) -> Vec<JobRef> {
        let jobs = (0..count).map(|_| self.job(prompt, &[1])).collect();
        let service = self.0.cancel_on_submit.as_ref().unwrap().get().unwrap().upgrade().unwrap();
        assert!(service.active_requests.cancel(1));
        jobs
    }

    fn job(&self, prompt: usize, ids: &[i64]) -> JobRef {
        let mut events: VecDeque<_> =
            ids.iter().map(|&id| Value::Dict(dict! {"event" => "token", "id" => id})).collect();
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => "stop",
        "prompt_tokens" => prompt, "completion_tokens" => ids.len()}));
        let serial = self.0.issued.fetch_add(1, SeqCst);
        assert!(self.0.active.fetch_add(1, SeqCst) < 16);
        let trial = Trial { state: self.0.clone(), serial, events: Mutex::new(events), cancelled: AtomicBool::new(false) };
        let trial = Arc::new(trial);
        self.0.leases.lock().unwrap().push(Arc::downgrade(&trial));
        trial
    }
}

impl Backend for Fake {
    fn context(&self) -> Value {
        self.0.context.map(Value::Int).unwrap_or(Value::Null)
    }
    fn engine_identity(&self) -> Option<EngineIdentity> {
        Some(EngineIdentity { arch: "qwen4_moe".into(), append_op: true, constraint_ready: true, ..Default::default() })
    }
    fn choice_slots(&self) -> i64 {
        16
    }
    fn constraint_ready(&self) -> bool {
        true
    }
    fn output_sampling_ready(&self) -> bool {
        true
    }
    fn has_continue_job(&self) -> bool {
        true
    }
    fn sampling_limits(&self) -> SamplingLimits {
        SamplingLimits {
            arch: Some("qwen4_moe".into()),
            tool_sampling: true,
            think_moe_top_k_max: 16,
            ..Default::default()
        }
    }
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        assert!(self.0.cancel_on_submit.is_some(), "a wave must use one atomic submission");
        Ok(self.cancelled_submission(ids.len(), 1).pop().unwrap())
    }
    fn submit_choices(
        &self,
        ids: &[i64],
        rows: &[Request],
        opts: &Dict,
        _: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        assert_eq!(self.0.active.load(SeqCst), 0, "all earlier leases must be cancelled first");
        // The wire keeps the first job of the request for its log lines.
        let kept = self.0.leases.lock().unwrap().iter().filter(|job| job.strong_count() > 0).count();
        assert!(kept <= 1, "{kept} jobs of an earlier wave");
        if self.0.cancel_on_submit.is_some() {
            return Ok(self.cancelled_submission(ids.len(), rows.len()));
        }
        assert!(!opts.contains_key("thinking_dry"));
        assert!(matches!(opts.get("crucible_confidence"), Some(Value::Bool(true))));
        if self.0.fail_submit {
            return Err(ApiError::status("full queue", 429).into());
        }
        self.0.waves.lock().unwrap().push(rows.len());
        let words = self.render_chat(&rows[0])?;
        self.0.prompts.lock().unwrap().push(words.clone());
        if self.0.stop_at != 0 && rows.len() > 1 {
            return Ok(rows.iter().map(|_| self.job(ids.len(), &[2, 3, 4])).collect());
        }
        let tokens: &[i64] = if rows.len() > 1 {
            assert_eq!(crate::pyval::as_int(opts.get("think_cap")), Some(2));
            assert!(rows.iter().all(|r| self.render_chat(r).unwrap() == words));
            assert_eq!(rows[0].think_moe_top_k, Some(if rows.len() == 4 { 10 } else { 12 }));
            if rows.len() > 4 {
                assert!(words.contains("Scouts disagree"))
            }
            &[1, 1]
        } else if words.contains("Audit these") {
            assert_eq!(rows[0].max_tokens, 1024);
            &[2, 7]
        } else {
            assert!(words.contains("Reconcile") && words.contains("input zero"));
            assert_eq!(crate::pyval::as_int(opts.get("think_cap")), Some(1024));
            &[2, 8]
        };
        Ok(rows.iter().map(|_| self.job(ids.len(), tokens)).collect())
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, opts: &Dict) -> Res<JobRef> {
        self.0.constraint_starts.lock().unwrap().push(crate::pyval::as_int(opts.get("constraint_from")));
        assert!(ids.ends_with(&[9; 18]));
        assert!(opts.contains_key("think_cap"));
        assert_eq!(request.in_thinking, Some(true));
        first.cancel();
        let choice = if self.0.agree { 3 } else { 3 + (request.seed % 4) as i64 };
        Ok(self.job(ids.len(), &[2, choice]))
    }
    fn record_finish_outcome(&self, key: u64, reason: &str) {
        self.0.heat.lock().unwrap().push((key, reason.into()));
    }
}

impl Tokenizer for Fake {
    fn has(&self, name: &str) -> bool {
        matches!(name, "think_close_ids" | "think_end_id")
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn think_end_id(&self) -> Value {
        Value::Int(2)
    }
    fn tool_start_id(&self) -> Value {
        Value::Int(30)
    }
    fn tool_end_id(&self) -> Value {
        Value::Int(31)
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![2])
    }
    fn encode(&self, r: &Request) -> Res<Vec<i64>> {
        if r.is_chat() {
            let extra = if self.0.count_evidence {
                let words = self.render_chat(r)?;
                words.len().saturating_sub(self.0.prompts.lock().unwrap().first().map_or(words.len(), String::len))
            } else {
                0
            };
            Ok(vec![42; 1024 + extra])
        } else {
            Ok(vec![9; 18])
        }
    }
    fn render_chat(&self, r: &Request) -> Res<String> {
        Ok(pyjson::dumps(&Value::List(r.messages.clone())))
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        self.0.streams.fetch_add(1, SeqCst);
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        self.decode(&[id])
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        let pieces = [
            "",
            "note",
            if self.0.stop_at == 1 { "</think>alpha" } else { "</think>" },
            "alpha",
            "beta",
            "gamma",
            "delta",
            "C1: input zero",
            "integrated",
            "invariant-cue",
        ];
        Ok(ids.iter().map(|&id| pieces[id as usize]).collect())
    }
}

impl Log for State {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}

/// Only a test with its own clock has this time.
fn pass_time(seconds: f64) {
    TEST_MONOTONIC.set(TEST_MONOTONIC.get().map(|now| now + seconds));
}

struct Client(Arc<State>, Vec<u8>);
impl Conn for Client {
    fn send_response(&mut self, status: u16) {
        self.0.status.lock().unwrap().push(status)
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.0.replies.lock().unwrap().push_str(std::str::from_utf8(bytes).unwrap());
        self.0.written.notify_all();
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        pass_time(5.0);
        self.0.disconnect != 0 && self.0.waves.lock().unwrap().len() >= self.0.disconnect
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        pass_time(11.0);
        Ok(std::mem::take(&mut self.1))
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

fn http(state: State, path: &str, body: String, ready: bool) -> Arc<State> {
    let state = Arc::new(state);
    let engine = Arc::new(Fake(state.clone()));
    exchange(state, engine, path, body, ready)
}

fn exchange<E: Backend + Tokenizer + 'static>(
    state: Arc<State>,
    engine: Arc<E>,
    path: &str,
    body: String,
    ready: bool,
) -> Arc<State> {
    exchange_while(state, engine, path, body, ready, |_| ())
}

/// other runs on its own thread while the server answers the request.
fn exchange_while<E: Backend + Tokenizer + 'static>(
    state: Arc<State>,
    engine: Arc<E>,
    path: &str,
    body: String,
    ready: bool,
    other: impl FnOnce(&Service) + Send,
) -> Arc<State> {
    let opts = ServiceOptions { default_thinking: true, max_requests_per_client: 1, ..Default::default() };
    let service = Arc::new(Service::new(engine.clone(), engine, opts, None, None, state.clone()));
    if let Some(slot) = &state.cancel_on_submit {
        slot.set(Arc::downgrade(&service)).unwrap();
    }
    let req = Incoming {
        command: "POST".into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), body.len().to_string()),
        ])),
    };
    let wire = Wire {
        conn: Box::new(Client(state.clone(), body.into_bytes())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: state.clone(),
        canary: false,
    };
    let mut handler = Handler::new(&service, wire, req);
    if ready {
        handler = handler.with_pro_ready(
            &dict! {"fork" => true, "fork_route_jitter" => true, "confidence" => 1i64},
            4.0,
            false,
        );
    }
    std::thread::scope(|scope| {
        scope.spawn(|| other(&service));
        handler.dispatch_raising().unwrap();
    });
    assert!(service.client_requests().is_empty());
    assert!(service.active_requests.list().is_empty());
    assert_eq!(state.active.load(SeqCst), 0);
    assert_eq!(state.issued.load(SeqCst), state.cancelled.load(SeqCst));
    state
}

fn chat(extra: &str) -> String {
    format!(r#"{{"model":"crucible-pro-n16",{QUESTION},"seed":3,"max_tokens":16384{extra}}}"#)
}

fn check_cancelled_stream(body: String, jobs: usize) {
    let state = http(State { cancel_on_submit: Some(Default::default()), ..Default::default() }, CHAT, body, true);
    assert_eq!(state.issued.load(SeqCst), jobs);
    assert_eq!(*state.status.lock().unwrap(), [499]);
    let reply = pyjson::loads(&state.replies.lock().unwrap()).unwrap();
    assert_eq!(reply.get("error").unwrap().get("code").and_then(Value::as_str), Some("request_cancelled"));
    assert_eq!(state.calls.load(SeqCst), 0, "a cancelled job was polled");
    assert!(state.streams.load(SeqCst) <= 1, "a worker opened a token stream");
}

#[test]
fn cancelled_submission_single_stream() {
    check_cancelled_stream(format!(r#"{{{QUESTION},"stream":true}}"#), 1);
}

#[test]
fn cancelled_submission_choice_stream() {
    check_cancelled_stream(format!(r#"{{{QUESTION},"stream":true,"n":2}}"#), 2);
}

#[test]
fn cancelled_submission_pro_stream() {
    check_cancelled_stream(chat(r#", "stream":true"#), 4);
}

#[test]
fn cancelled_submission_before_grammar_ready_skips_workers() {
    let extra = r#", "stream":true, "response_format":{"type":"json_object"}"#;
    check_cancelled_stream(chat(extra), 4);
    check_cancelled_stream(format!(r#"{{{QUESTION},"n":2{extra}}}"#), 2);
}

#[test]
fn strategy_continuations_replay_constraints_from_the_original_prompt_only() {
    for (extra, expected) in [
        ("", None),
        (r#", "response_format":{"type":"json_object"}"#, Some(1024)),
        (
            r#", "response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object"}}}"#,
            Some(1024),
        ),
    ] {
        let state = http(State { agree: true, ..Default::default() }, CHAT, chat(extra), true);
        assert_eq!(*state.status.lock().unwrap(), [200]);
        assert_eq!(*state.constraint_starts.lock().unwrap(), vec![expected; 4]);
    }
}
