//! In-memory HTTP requests with real handler threads, token parsing, continuations, adapters and cancellation.
use super::*;
use crate::conn::{Conn, Headers};
use crate::dict;
use crate::handler::{Handler, Incoming};
use crate::service::{Log, ServiceOptions};
use crate::traits::{Backend, EngineIdentity, Job, JobRef, SamplingLimits, StreamState, Tokenizer};
use crate::wire::Wire;
use crucible_chat::pyjson;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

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
}

impl Fake {
    fn job(&self, prompt: usize, ids: &[i64]) -> JobRef {
        let mut events: VecDeque<_> =
            ids.iter().map(|&id| Value::Dict(dict! {"event" => "token", "id" => id})).collect();
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => "stop",
        "prompt_tokens" => prompt, "completion_tokens" => ids.len()}));
        let serial = self.0.issued.fetch_add(1, SeqCst);
        assert!(self.0.active.fetch_add(1, SeqCst) < 16);
        Arc::new(Trial { state: self.0.clone(), serial, events: Mutex::new(events), cancelled: AtomicBool::new(false) })
    }
}

impl Backend for Fake {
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
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        panic!("a wave must use one atomic submission")
    }
    fn submit_choices(
        &self,
        ids: &[i64],
        rows: &[Request],
        opts: &Dict,
        _: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        assert_eq!(self.0.active.load(SeqCst), 0, "all earlier leases must be cancelled first");
        assert!(!opts.contains_key("thinking_dry"));
        assert!(matches!(opts.get("crucible_confidence"), Some(Value::Bool(true))));
        self.0.waves.lock().unwrap().push(rows.len());
        let words = self.render_chat(&rows[0])?;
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
            Ok(vec![42; 1024])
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
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        self.decode(&[id])
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        let pieces = ["", "note", "</think>", "alpha", "beta", "gamma", "delta", "C1: input zero", "integrated", "cue"];
        Ok(ids.iter().map(|&id| pieces[id as usize]).collect())
    }
}

impl Log for State {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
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
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.0.disconnect != 0 && self.0.waves.lock().unwrap().len() >= self.0.disconnect
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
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
    let opts = ServiceOptions { default_thinking: true, max_requests_per_client: 1, ..Default::default() };
    let service = Service::new(engine.clone(), engine, opts, None, None, state.clone());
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
    handler.dispatch_raising().unwrap();
    assert!(service.client_requests().is_empty());
    assert_eq!(state.active.load(SeqCst), 0);
    assert_eq!(state.issued.load(SeqCst), state.cancelled.load(SeqCst));
    state
}

fn chat(extra: &str) -> String {
    format!(r#"{{"model":"crucible-pro-n16",{QUESTION},"seed":3,"max_tokens":16384{extra}}}"#)
}

#[test]
fn pro_suffix_is_terminal_and_does_not_shadow_opaque_ids() {
    use crate::modifiers::resolve;
    let mut opts = crate::api::ValidateOptions::new("m");
    opts.model_aliases = vec!["served-pro".into()];
    let req = |model: &str| dict! {"model" => model};
    for id in ["m-pro", "m-prime-pro-n8", "m-ablit-pro-n4", "served-pro-prime-ablit-pro-n16"] {
        let (_, mode) = resolve(&req(id), &opts).unwrap();
        let root = if id.starts_with("served-pro") { "served-pro" } else { "m" };
        assert_eq!(mode.id(root), id);
        assert!(mode.names().any(|name| name == "pro"), "{id}");
    }
    assert_eq!(resolve(&req("served-pro"), &opts).unwrap().1.names().count(), 0);
    for id in ["m-pro-n1", "m-pro-n04", "m-pro-n16-prime", "m-n8-pro", "m-pro-pro", "m-loop-pro", "m-pro-ablit"] {
        assert_eq!(resolve(&req(id), &opts).unwrap_err().status, 400, "{id}");
    }
    assert_eq!(resolve(&req("m-prototype"), &opts).unwrap_err().status, 404);
    let old = resolve(&req("m-ablit-loop"), &opts).unwrap_err();
    assert_eq!(old.message, "Use model suffixes in this order: -prime, -loop, -ablit.");
    assert!(resolve(&req("m-loop-pro"), &opts).unwrap_err().message.contains("-pro"));
}

#[test]
fn reject_before_admission() {
    for (path, body, ready) in [
        (CHAT, chat(""), false),
        (CHAT, chat(r#", "n": 2"#), true),
        (CHAT, chat(r#", "enable_thinking":false"#), true),
        (CHAT, chat(r#", "top_logprobs":1"#), true),
        (CHAT, chat(r#", "top_logprobs": 1, "logprobs": true"#), true),
        (CHAT, chat("").replace("-pro", "-loop-pro"), true),
        (CHAT, chat("").replace("-pro-n16", "-pro-prime"), true),
        ("/v1/completions", r#"{"model":"crucible-pro","prompt":"hello"}"#.into(), true),
    ] {
        let state = http(State::default(), path, body, ready);
        assert_eq!(*state.status.lock().unwrap(), [400]);
        assert_eq!(state.issued.load(SeqCst), 0);
    }
}

#[test]
fn synthesis_and_scout_exit_bill_all_completions_and_hide_private_cues() {
    for agree in [false, true] {
        let state = http(State { agree, ..Default::default() }, CHAT, chat(""), true);
        let raw = state.replies.lock().unwrap();
        assert_eq!(*state.status.lock().unwrap(), [200], "{raw}");
        let packet = pyjson::loads(&raw).unwrap();
        let count = packet.get("usage").unwrap().get("completion_tokens").unwrap();
        assert_eq!(crate::pyval::as_int(Some(count)), Some(if agree { 16 } else { 68 }));
        let waves = if agree { vec![4] } else { vec![4, 12, 1, 1] };
        assert_eq!(*state.waves.lock().unwrap(), waves);
        assert!(raw.contains(if agree { "alpha" } else { "integrated" }));
        assert!(!raw.contains("cue") && !raw.contains("input zero"));
        let heat = state.heat.lock().unwrap();
        assert_eq!(heat.last().unwrap().1, "tool_calls");
        assert!(heat.iter().any(|(_, reason)| reason == "stop"));
        assert!(!heat.iter().any(|(_, reason)| reason == "cancelled"));
        let details = packet.get("usage").unwrap().get("prompt_tokens_details").unwrap();
        assert_eq!(crate::pyval::as_int(details.get("cached_tokens")), Some(37));
    }
}

#[test]
fn an_opening_score_without_a_decode_window_cannot_certify_a_win() {
    let state = State { agree: true, missing_confidence: true, ..Default::default() };
    let result = http(state, CHAT, chat(""), true);
    assert_eq!(*result.waves.lock().unwrap(), [4, 12, 1, 1]);
}

#[test]
fn disconnect_at_every_barrier_cancels_the_current_wave() {
    for disconnect in 1..=4 {
        let state = http(State { disconnect, ..Default::default() }, CHAT, chat(r#", "stream":true"#), true);
        assert_eq!(state.waves.lock().unwrap().len(), disconnect);
        assert_eq!(*state.replies.lock().unwrap(), ": keepalive\n\n");
    }
}

#[test]
fn eval_receipt_contains_the_exact_branches_and_excludes_probe_and_judge() {
    let body = chat(r#", "stream":true, "stream_options":{"include_usage":true}, "crucible_metrics":true"#);
    let state = http(State::default(), CHAT, body, true);
    let bytes = state.replies.lock().unwrap();
    let usage = bytes
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| pyjson::loads(line).unwrap())
        .find_map(|packet| packet.get("usage").filter(|u| !u.is_null()).cloned())
        .unwrap();
    let branches = usage.get("crucible_metrics").unwrap().get("pro_branches").unwrap().as_list().unwrap();
    assert_eq!(branches.len(), 16);
    for (index, row) in branches.iter().enumerate() {
        let expected = ["delta", "alpha", "beta", "gamma"][index % 4];
        assert_eq!(row.get("content").and_then(Value::as_str), Some(expected));
        assert_eq!(crate::pyval::as_f64(row.get("min_win_conf")), Some(6.0));
    }
    assert_eq!(crate::pyval::as_int(usage.get("completion_tokens")), Some(68));
    assert_eq!(crate::pyval::as_int(usage.get("total_tokens")), Some(1092));
    assert!(bytes.ends_with("data: [DONE]\n\n"));
}

#[test]
fn adapters_stream_only_the_final_response() {
    for (path, fields) in
        [(CHAT, QUESTION), ("/v1/messages", QUESTION), ("/v1/responses", r#""input":"Write code in Python""#)]
    {
        let budget = if path == "/v1/responses" { "max_output_tokens" } else { "max_tokens" };
        let body = format!(r#"{{"model":"crucible-pro-n8",{fields},"{budget}":8192,"stream":true}}"#);
        let state = http(State::default(), path, body, true);
        let raw = state.replies.lock().unwrap();
        assert!(raw.starts_with(": keepalive\n\n"), "{path}: {raw}");
        assert!(raw.contains("integrated"), "{path}: {raw}");
        assert!(!raw.contains("alpha") && !raw.contains("cue"));
        if path != CHAT {
            let field = if path == "/v1/messages" { "cache_read_input_tokens" } else { "cached_tokens" };
            assert!(raw.contains(&format!("\"{field}\": 37")), "{path}: {raw}");
        }
    }
}
