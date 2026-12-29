//! Drive the public Handler at prompt encoding and every wave's engine reads.
//! Only the engine, tokenizer and client are scripted. No copy of escalate::run.
use crucible_chat::pyjson;
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::pro::recycle::{ForkPlan, Lease, Planner};
use crucible_server::pyval::as_int;
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, EngineIdentity, Job, JobRef, SamplingLimits, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use std::collections::{BTreeSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

const CONTEXT: usize = 20_000;
const CUE: usize = 18;
const STOP: i64 = 0;

fn cue_length(seed: usize) -> usize {
    15 + (seed - 1) % 4
}
const PIECES: [&str; 10] =
    ["", "note", "</think>", "alpha", "beta", "delta", "C1: input zero", "merged", "C1: unknown", "private-cue"];

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key} in {v:?}"))
}
fn word<'a>(v: &'a Value, key: &str) -> &'a str {
    get(v, key).as_str().unwrap()
}
fn number(v: &Value) -> usize {
    word(v, "#bigint").parse().unwrap()
}
fn n(v: &Value, key: &str) -> usize {
    number(get(v, key))
}
fn yes(v: &Value, key: &str) -> bool {
    matches!(get(v, key), Value::Bool(true))
}
fn pick<'a>(step: &'a Value, key: &str) -> &'a Value {
    get(get(get(step, "mbt::nondetPicks"), key), "value")
}
fn action(step: &Value) -> &str {
    word(step, "mbt::actionTaken")
}
fn state(step: &Value) -> &Value {
    get(step, "s")
}

// The job keeps the scheduler's cancel flag (sched/job.rs:436-454). A held
// append creates another job on the same logical slot (sched/batch_backend.rs:871-888).
struct Ticket {
    seed: usize,
    prompt: usize,
    limit: usize,
    cap: usize,
    appended: bool,
    tokens: AtomicUsize,
    confidence: AtomicUsize,
    cancelled: AtomicBool,
    lifted: AtomicBool,
}

struct Read {
    ticket: Arc<Ticket>,
    send: Sender<VecDeque<Value>>,
}

enum Gate {
    Plan(String, usize, Sender<usize>),
    Batch(usize),
    Read(Read),
    Return,
}

struct EngineJob {
    gate: Sender<Gate>,
    ticket: Arc<Ticket>,
    events: Mutex<VecDeque<Value>>,
}

impl Job for EngineJob {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        let mut events = self.events.lock().unwrap();
        if events.is_empty() {
            let (send, rx) = channel();
            let read = Read { ticket: self.ticket.clone(), send };
            self.gate.send(Gate::Read(read)).map_err(|_| Fail::Gone("replay stopped"))?;
            *events = rx.recv().map_err(|_| Fail::Gone("replay stopped"))?;
        }
        let Some(event) = events.pop_front() else { return Ok(None) };
        if word(&event, "event") == "token" {
            self.ticket.tokens.fetch_add(1, SeqCst);
        }
        Ok(Some(event))
    }
    fn think_cap(&self) -> Value {
        if self.ticket.lifted.load(SeqCst) {
            Value::Null
        } else {
            Value::Int(self.ticket.cap as i64)
        }
    }
    fn clear_think_cap(&self) {
        self.ticket.lifted.store(true, SeqCst);
    }
    fn turn(&self) -> Value {
        Value::Dict(dict! {"min_win_conf" => self.ticket.confidence.load(SeqCst) as i64})
    }
    fn session_key(&self) -> Option<u64> {
        Some(self.ticket.seed as u64)
    }
    fn cancel(&self) {
        self.ticket.cancelled.store(true, SeqCst);
    }
}

struct Host {
    gate: Sender<Gate>,
    busy: AtomicBool,
    jobs: Mutex<Vec<Arc<Ticket>>>,
    heat: Mutex<Vec<u64>>,
    status: Mutex<Vec<u16>>,
    body: Mutex<String>,
}

impl Host {
    fn job(&self, ids: &[i64], row: &Request, options: &Dict, appended: bool) -> JobRef {
        let ticket = Arc::new(Ticket {
            seed: row.seed as usize,
            prompt: ids.len(),
            limit: row.max_tokens as usize,
            cap: as_int(options.get("think_cap")).unwrap() as usize,
            appended,
            tokens: AtomicUsize::new(0),
            confidence: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            lifted: AtomicBool::new(false),
        });
        self.jobs.lock().unwrap().push(ticket.clone());
        Arc::new(EngineJob { gate: self.gate.clone(), ticket, events: Mutex::default() })
    }
}

impl Backend for Host {
    fn context(&self) -> Value {
        Value::Int(CONTEXT as i64)
    }
    fn engine_identity(&self) -> Option<EngineIdentity> {
        Some(EngineIdentity { arch: "qwen4_moe".into(), append_op: true, constraint_ready: true, ..Default::default() })
    }
    fn sampling_limits(&self) -> SamplingLimits {
        SamplingLimits {
            arch: Some("qwen4_moe".into()),
            tool_sampling: true,
            think_moe_top_k_max: 16,
            ..Default::default()
        }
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
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        panic!("expected atomic pro submission")
    }
    // sched/batch_backend.rs:943-979 returns the leader and all siblings, or an error.
    fn submit_choices(
        &self,
        ids: &[i64],
        rows: &[Request],
        opts: &Dict,
        _: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        if self.busy.load(SeqCst) {
            // sched/admission.rs:39-46 refuses a batch before the first job.
            return Err(ApiError::status("full queue", 503).into());
        }
        self.gate.send(Gate::Batch(rows.len())).map_err(|_| Fail::Gone("replay stopped"))?;
        Ok(rows.iter().map(|row| self.job(ids, row, opts, false)).collect())
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], row: &Request, opts: &Dict) -> Res<JobRef> {
        assert_eq!(first.session_key(), Some(row.seed));
        assert_eq!(row.in_thinking, Some(true));
        let start = ids.len() - cue_length(row.seed as usize);
        assert!(ids[start..].iter().all(|id| *id == 9));
        assert_eq!(&ids[start - 2..start], &[1, 1]);
        // sched/append.rs:120-150 transfers the session before the first follow-up token.
        first.cancel();
        Ok(self.job(ids, row, opts, true))
    }
    fn record_finish_outcome(&self, key: u64, reason: &str) {
        if reason == "tool_calls" {
            self.heat.lock().unwrap().push(key);
        }
    }
}

impl Tokenizer for Host {
    fn has(&self, name: &str) -> bool {
        matches!(name, "think_close_ids" | "think_end_id")
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![2])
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
    fn is_stop(&self, id: i64) -> Res<bool> {
        Ok(id == STOP)
    }
    fn encode(&self, row: &Request) -> Res<Vec<i64>> {
        if !row.is_chat() {
            // pro/strategy.rs:65-82,86-93. The longest cue must fit even on the first row.
            let size = match row.prompt.as_str().unwrap().split_whitespace().next().unwrap() {
                "State" | "Break" => 15,
                "Compare" | "Build" => 16,
                "Derive" | "Identify" => 17,
                "Try" | "Work" => CUE,
                other => panic!("unexpected cue: {other}"),
            };
            return Ok(vec![9; size]);
        }
        let text = word(row.messages.last().unwrap(), "content").to_owned();
        let (tx, rx) = channel();
        self.gate.send(Gate::Plan(text, row.max_tokens as usize, tx)).map_err(|_| Fail::Gone("replay stopped"))?;
        let count = rx.recv().map_err(|_| Fail::Gone("replay stopped"))?;
        Ok(vec![42; count])
    }
    fn render_chat(&self, row: &Request) -> Res<String> {
        Ok(pyjson::dumps(&Value::List(row.messages.clone())))
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        self.decode(&[token])
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|id| PIECES[*id as usize]).collect())
    }
}

impl Log for Host {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}
struct Client(Arc<Host>, Vec<u8>);
impl Conn for Client {
    fn send_response(&mut self, status: u16) {
        self.0.status.lock().unwrap().push(status);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.0.body.lock().unwrap().push_str(std::str::from_utf8(bytes).unwrap());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Ok(std::mem::take(&mut self.1))
    }
    fn client_address(&self) -> Option<String> {
        Some("model-client".into())
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

// Wake a blocked controller even if dispatch unwinds.
struct End(Sender<Gate>);
impl Drop for End {
    fn drop(&mut self) {
        drop(self.0.send(Gate::Return));
    }
}

fn dispatch(service: &Service, host: Arc<Host>, first: &Value) {
    let _end = End(host.gate.clone());
    let width = number(pick(first, "w"));
    let limit = number(pick(first, "maxTokens"));
    let question = if matches!(pick(first, "isCode"), Value::Bool(true)) { "Write code" } else { "Explain" };
    let body = format!(
        r#"{{"model":"crucible-pro-n{width}","messages":[{{"role":"user","content":"{question}"}}],"max_tokens":{limit},"enable_thinking":true,"seed":1,"crucible_metrics":true}}"#
    );
    let incoming = Incoming {
        command: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), body.len().to_string()),
        ])),
    };
    let wire = Wire {
        conn: Box::new(Client(host.clone(), body.into_bytes())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: host,
        canary: false,
    };
    let ready = dict! {"fork" => true, "fork_route_jitter" => true, "confidence" => 1i64};
    Handler::new(service, wire, incoming).with_pro_ready(&ready, 4.0, false).dispatch_raising().unwrap();
}

fn token(id: i64) -> Value {
    Value::Dict(dict! {"event" => "token", "id" => id})
}

// These are engine inputs, never the model's predicted winner or next phase.
fn sample(k: &str, seed: usize) -> (usize, i64, bool) {
    let score = match (seed, k) {
        (1, _) => 4,
        (2, _) => 6,
        (3, "two") => 3,
        (3, _) => 5,
        (4, "missing") => 0,
        (4, "heavy") => 11,
        (4, "two") => 2,
        (4, _) => 10,
        _ => 5,
    };
    let answer = match (seed, k) {
        (_, "blank") => 0,
        (3, "split") | (4, _) => 4,
        (1..=3, _) => 3,
        (5..=16, _) => 5,
        (17, "unknown") => 8,
        (17, _) => 6,
        (18, _) => 7,
        _ => unreachable!(),
    };
    (score, answer, k == "cut" || (k == "partial" && seed == 3))
}

impl Read {
    fn complete(self, k: &str) {
        let t = self.ticket;
        let (score, answer, cut) = sample(k, t.seed);
        t.confidence.store(score, SeqCst);
        let mut events = VecDeque::new();
        let previous = t.tokens.load(SeqCst);
        if k == "over" {
            // Offer every reserved position. Only the real direct loop can stop the read at 64.
            events.extend((previous..t.limit).map(|_| token(answer)));
        } else {
            if previous == 0 {
                events.push_back(token(2));
            }
            if answer != 0 {
                events.push_back(token(answer));
            }
            // sched/batch/events.rs:163-175,490-503: stop consumes one ID;
            // a short length finish requires a pool limit.
            if !cut {
                events.push_back(token(STOP));
            }
        }
        let count = previous + events.len();
        let reason = if cut || k == "over" { "length" } else { "stop" };
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => reason,
        "prompt_tokens" => t.prompt, "completion_tokens" => count, "pool_limit" => cut}));
        self.send.send(events).unwrap();
    }
}

fn check_prompt(s: &Value, text: &str, budget: usize) {
    let (prefix, maximum) = match word(s, "phase") {
        "Scout" => (if yes(s, "code") { "Write code" } else { "Explain" }, 8192),
        "Deep" => ("Scouts disagree", 16384),
        "Probe" => ("Audit these", 1024),
        "Synthesis" => ("Reconcile", 2048),
        other => panic!("phase {other}"),
    };
    assert!(text.contains(prefix), "{text}");
    assert_eq!(budget, n(s, "limit").min(maximum));
    assert_eq!(text.contains("Unverified C1 counterexample: \"input zero\""), yes(s, "critique"));
    assert!(!text.contains("private-cue"));
    let group = get(s, "group");
    let best = n(group, "best");
    assert_eq!(text.contains("C1: support="), best != 0);
    if best != 0 {
        let leader = match best {
            2 => "alpha",
            4 => "beta",
            5 => "delta",
            _ => unreachable!(),
        };
        let line = format!("C1: support={}/{}; final=\"{leader}\"", n(group, "support"), n(group, "complete"));
        assert!(text.contains(&line), "expected {line} in {text}");
    }
}

impl Host {
    fn check_reply(&self, s: &Value) {
        let status = n(s, "status");
        let raw = self.body.lock().unwrap();
        assert_eq!(*self.status.lock().unwrap(), [status as u16], "{raw}");
        let reply = pyjson::loads(&raw).unwrap();
        let heat = self.heat.lock().unwrap();
        if status != 200 {
            let error = get(&reply, "error");
            assert!(heat.is_empty());
            if status == 400 && n(s, "room") == 63 {
                assert_eq!(word(error, "code"), "pro_evidence_too_long");
            }
            return;
        }
        let winner = n(s, "winner");
        let jobs = self.jobs.lock().unwrap();
        assert_eq!(*heat, [winner as u64]);
        let choices = get(&reply, "choices").as_list().unwrap();
        assert_eq!(choices.len(), 1);
        let expected = match winner {
            2 => "alpha",
            4 => "beta",
            5 => "delta",
            18 if word(s, "last") == "blank" => "",
            18 => "merged",
            _ => unreachable!(),
        };
        let reason = if winner == 18 && word(s, "last") == "cut" { "length" } else { "stop" };
        assert_eq!(word(&choices[0], "finish_reason"), reason);
        let content = get(get(&choices[0], "message"), "content");
        assert_eq!(content.as_str().unwrap_or(""), expected, "{raw}");
        assert!(!raw.contains("private-cue") && !raw.contains("input zero"));
        let usage = get(&reply, "usage");
        assert_eq!(as_int(usage.get("completion_tokens")), Some(n(s, "billed") as i64));
        let rows = get(get(usage, "crucible_metrics"), "pro_branches").as_list().unwrap();
        let samples = jobs.iter().filter(|job| job.seed <= 16 && !job.appended);
        assert_eq!(rows.len(), samples.clone().count());
        for (branch, job) in rows.iter().zip(samples) {
            let tokens: usize = jobs.iter().filter(|t| t.seed == job.seed).map(|t| t.tokens.load(SeqCst)).sum();
            assert_eq!(as_int(branch.get("completion_tokens")), Some(tokens as i64));
        }
    }
}

struct Replay<'a> {
    service: &'a Service,
    host: Arc<Host>,
    gates: Receiver<Gate>,
    plan: Option<Sender<usize>>,
    waiting: Vec<Read>,
    waves: usize,
    prompt: usize,
}

impl Replay<'_> {
    fn act(&mut self, step: &Value) {
        let s = state(step);
        match action(step) {
            "init" | "begin" | "idle" => (),
            "submit" => {
                let space = number(pick(step, "space"));
                self.host.busy.store(space == 0, SeqCst);
                let cue = if word(s, "phase") == "Deep" { CUE } else { 0 };
                self.prompt = if space == 0 || space == CONTEXT { 1 } else { CONTEXT + 1 - space - cue };
                self.plan.take().unwrap().send(self.prompt).unwrap();
            }
            "openRows" => {
                let direct = number(pick(step, "direct"));
                for (i, read) in self.waiting.drain(..).enumerate() {
                    read.send.send(VecDeque::from([token(1), token(if i < direct { 2 } else { 1 })])).unwrap();
                }
            }
            "collect" => {
                let k = pick(step, "k").as_str().unwrap();
                for read in self.waiting.drain(..) {
                    read.complete(k);
                }
            }
            "abortWave" => {
                let cancel = matches!(pick(step, "cancel"), Value::Bool(true));
                if cancel {
                    assert!(self.service.active_requests.cancel(1));
                }
                for read in self.waiting.drain(..) {
                    // An idle poll must propagate cancellation without a second engine error.
                    let mut events = VecDeque::new();
                    if !cancel {
                        events.push_back(Value::Dict(
                            dict! {"event" => "error", "status" => 503i64, "error" => "wave failed"},
                        ));
                    }
                    read.send.send(events).unwrap();
                }
            }
            other => panic!("unknown HTTP action {other}"),
        }
    }

    fn reads(&mut self, s: &Value) {
        let nrows = n(s, "live");
        if word(s, "pc") == "reading" {
            let Gate::Batch(count) = self.gates.recv().unwrap() else { panic!("expected batch") };
            assert_eq!(count, nrows);
            self.waves += 1;
        }
        for _ in 0..nrows {
            let Gate::Read(read) = self.gates.recv().unwrap() else { panic!("expected job read") };
            self.waiting.push(read);
        }
        self.waiting.sort_by_key(|read| read.ticket.seed);
        let lifted = self.waiting.iter().filter(|r| r.ticket.lifted.load(SeqCst)).count();
        assert_eq!(lifted, n(s, "lifted"));
        let offset = match word(s, "phase") {
            "Scout" => 1,
            "Deep" => 5,
            "Probe" => 17,
            "Synthesis" => 18,
            _ => unreachable!(),
        };
        for (i, read) in self.waiting.iter().enumerate() {
            let t = &read.ticket;
            assert_eq!(t.seed, offset + i);
            assert_eq!(t.appended, i >= nrows - n(s, "appended"));
            assert_eq!(t.lifted.load(SeqCst), i < n(s, "lifted"));
            let pause = if nrows == 1 { n(s, "cap") } else { 2 };
            assert_eq!(t.cap, if t.appended { n(s, "cap") - 2 } else { pause });
            assert_eq!(t.limit, if t.appended { n(s, "budget") - 2 } else { n(s, "reserve") });
            assert_eq!(t.prompt, self.prompt + if t.appended { cue_length(t.seed) + 2 } else { 0 });
        }
    }

    fn compare(&mut self, step: &Value) {
        let s = state(step);
        let pc = word(s, "pc");
        match (pc, action(step)) {
            ("new", "init") | ("done", "idle") => (),
            ("plan", _) => {
                let Gate::Plan(text, budget, send) = self.gates.recv().unwrap() else { panic!("expected prompt") };
                self.plan = Some(send);
                check_prompt(s, &text, budget);
            }
            ("reading" | "derive", _) => self.reads(s),
            ("done", _) => {
                assert!(matches!(self.gates.recv().unwrap(), Gate::Return), "unexpected work");
                self.host.check_reply(s);
            }
            _ => panic!("unexpected state {pc}"),
        }
        let active = pc != "new" && pc != "done";
        let entries = self.service.active_requests.list();
        assert_eq!(entries.len(), usize::from(active));
        assert_eq!(self.service.client_requests().len(), usize::from(active));
        if active {
            assert!(self.host.status.lock().unwrap().is_empty());
            let prefix = if pc == "derive" { n(s, "live") * 2 } else { 0 };
            assert_eq!(as_int(entries[0].get("completion_tokens")), Some((n(s, "billed") + prefix) as i64));
        }
        assert_eq!(self.waves, n(s, "waves"));
        assert_eq!(self.waiting.len(), n(s, "live"));
        let jobs = self.host.jobs.lock().unwrap();
        assert_eq!(jobs.len(), n(s, "issued"));
        assert_eq!(jobs.iter().filter(|t| t.cancelled.load(SeqCst)).count(), n(s, "closed"));
    }
}

fn checked(index: usize, pos: usize, step: &Value, f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        panic!("MISMATCH trace {index}, step {pos}: {} {}", action(step), pyjson::dumps(state(step)));
    }
}

fn http(index: usize, steps: &[Value]) {
    let (gate, gates) = channel();
    let host = Arc::new(Host {
        gate,
        busy: AtomicBool::new(false),
        jobs: Mutex::default(),
        heat: Mutex::default(),
        status: Mutex::default(),
        body: Mutex::default(),
    });
    let opts = ServiceOptions { default_thinking: true, max_requests_per_client: 1, ..Default::default() };
    let service = Service::new(host.clone(), host.clone(), opts, None, None, host.clone());
    std::thread::scope(|scope| {
        // Drop outstanding gate senders before joining on mismatch, including in mutant runs.
        let mut replay =
            Replay { service: &service, host: host.clone(), gates, plan: None, waiting: vec![], waves: 0, prompt: 0 };
        checked(index, 0, &steps[0], || replay.compare(&steps[0]));
        scope.spawn(|| dispatch(&service, host, &steps[1]));
        for (pos, step) in steps.iter().enumerate().skip(1) {
            checked(index, pos, step, || {
                let first = replay.waiting.first().map(|r| r.ticket.clone());
                replay.act(step);
                replay.compare(step);
                if action(step) == "collect" {
                    // The direct worker can read more IDs than the parser accepts.
                    let direct = first.filter(|t| t.seed <= 16 && !t.appended);
                    assert_eq!(direct.map_or(0, |t| t.tokens.load(SeqCst)), n(state(step), "directIds"));
                }
            });
        }
    });
}

fn recycle(index: usize, steps: &[Value]) {
    let mut planner = None;
    let old = Lease { slot: 0, generation: 0 };
    let mut plan: Option<ForkPlan> = None;
    let mut late = false;
    for (pos, step) in steps.iter().enumerate() {
        checked(index, pos, step, || {
            let p = get(step, "p");
            if action(step) == "init" {
                assert_eq!(n(p, "generation"), 0);
                return;
            }
            if action(step) == "planner" {
                planner = Planner::new(4);
            }
            let rows = planner.as_mut().unwrap();
            match action(step) {
                "planner" | "idle" => (),
                "observe" => {
                    let donor = rows.lease(1).unwrap();
                    assert!(!rows.observe(donor, 511, 9.0, 9.0));
                    if matches!(pick(step, "ready"), Value::Bool(true)) {
                        assert!(rows.observe(donor, 512, 3.0, 8.0));
                        assert!(rows.observe(donor, 1024, 6.0, 2.0));
                        assert!(rows.observe(rows.lease(2).unwrap(), 512, 4.0, 5.0));
                    }
                }
                "prune" => {
                    plan = rows.pruned(old);
                    if let Some(fork) = plan {
                        assert_eq!(fork.donor.slot, n(p, "donor"));
                        assert_eq!(fork.checkpoint, n(p, "checkpoint"));
                        assert_eq!(fork.target.slot, 0);
                        assert!(!rows.valid(&ForkPlan { checkpoint: 1024, ..fork }));
                    }
                }
                "stale" => {
                    late = rows.observe(old, 1536, 9.0, 9.0) | rows.finish(old) | rows.pruned(old).is_some();
                }
                "resolveFork" => {
                    let fork = plan.unwrap();
                    assert!(match pick(step, "event").as_str().unwrap() {
                        "consume" => rows.observe(fork.target, 1024, 3.0, 1.0),
                        "failed" => rows.finish(fork.target),
                        "donor" => rows.finish(fork.donor),
                        _ => unreachable!(),
                    });
                }
                "release" => {
                    for slot in 0..4 {
                        if let Some(current) = rows.lease(slot) {
                            assert!(rows.finish(current));
                        }
                    }
                }
                other => panic!("unknown planner action {other}"),
            }
            let live = get(get(p, "live"), "#set").as_list().unwrap();
            for slot in 0..4 {
                let generation = if slot == 0 { n(p, "generation") as u64 } else { 0 };
                let expected = live.iter().any(|v| number(v) == slot).then_some(Lease { slot, generation });
                assert_eq!(rows.lease(slot), expected);
            }
            assert_eq!(late, yes(p, "late"));
            assert_eq!(plan.is_some_and(|fork| rows.valid(&fork)), yes(p, "valid"));
        });
    }
}

#[test]
fn replay_pro_waves() {
    let data = include_bytes!("../../../tests/formal/pro-waves/traces.itf.jsonl.gz");
    let manifest = pyjson::loads(include_str!("../../../tests/formal/pro-waves/fv.json")).unwrap();
    let traces = get(&manifest, "traces");
    let mut witnesses = BTreeSet::new();
    let (mut walks, mut states) = (0, 0);
    for (index, line) in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines().enumerate() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let meta = get(&doc, "#meta");
        if let Some(name) = meta.get("witness") {
            assert!(witnesses.insert(name.as_str().unwrap().to_owned()));
        } else {
            assert_eq!(as_int(meta.get("index")), Some(walks));
            walks += 1;
        }
        let steps = get(&doc, "states").as_list().unwrap();
        states += steps.len();
        assert_eq!(action(&steps[0]), "init");
        assert_eq!(word(state(steps.last().unwrap()), "pc"), "done");
        match action(&steps[1]) {
            "begin" => http(index, steps),
            "planner" => recycle(index, steps),
            other => panic!("unexpected entry {other}"),
        }
    }
    assert!(walks >= 100);
    assert_eq!(Some(walks), as_int(traces.get("n")));
    let named = get(traces, "witnesses").as_list().unwrap().iter().map(|v| v.as_str().unwrap().to_owned()).collect();
    assert_eq!(witnesses, named);
    println!("{walks} random walks, {} witnesses, {states} states", witnesses.len());
}
