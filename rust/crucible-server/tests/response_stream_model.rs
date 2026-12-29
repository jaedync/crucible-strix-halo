//! Replay responseStream.qnt through the public handler, including its private ChoiceEnd relay.
//! A second CompletionResponse exposes both buffers between reads of the same actual token IDs.
use crucible_chat::pyjson;
use crucible_chat::thinking::{close_ids, ThinkCap, ThinkSplitter, QWEN_BUDGET_SENTENCE};
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::pyval::as_int;
use crucible_server::request::Request;
use crucible_server::response::CompletionResponse;
use crucible_server::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::job::SchedJob;
use crucible_server::sched::lines::CaptureSink;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::stop::StopSequences;
use crucible_server::thinking_loop::ThinkingLoopGuard;
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use std::collections::{BTreeSet, VecDeque};
use std::io::{BufRead, BufReader};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

const PROMPT: [i64; 2] = [42, 43];
const EOS: i64 = 0;
const END: i64 = 2;
const CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>a.py\n</parameter>\n</function>\n</tool_call>";
const PIECES: [(&str, &str); 19] = [
    ("eos", ""),
    ("x", "x"),
    ("end", "</think>"),
    ("A", "A"),
    ("B", "B"),
    ("C", "C"),
    ("AA", "AA"),
    ("all", "ABC水"),
    ("tail", "水A"),
    ("pre", "</th"),
    ("right", "ink>A"),
    ("inline", "AB</think>A"),
    ("call", CALL),
    ("literal", "</think>"),
    ("newline", "\n\n"),
    ("cue", QWEN_BUDGET_SENTENCE),
    ("AB", "AB"),
    ("BC", "BC"),
    ("AAB", "AAB"),
];

fn get<'a>(v: &'a Value, key: &str) -> &'a Value {
    v.get(key).unwrap_or_else(|| panic!("missing {key} in {v:?}"))
}
fn word<'a>(v: &'a Value, key: &str) -> &'a str {
    get(v, key).as_str().unwrap()
}
fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    get(v, key).as_list().unwrap()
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
fn piece(id: i64) -> &'static str {
    if (93..166).contains(&id) {
        "x"
    } else {
        PIECES[id as usize].1
    }
}
fn ids(k: &str) -> Vec<i64> {
    match k {
        // The changing counter breaks exact cycles. Each block has four copies of a 16-ID core.
        "copies" => (150..166).flat_map(|n| std::iter::once(n).chain((93..109).cycle().take(64))).take(1022).collect(),
        "zeros" => vec![107; 2047],
        "warm" => (100..108).cycle().take(511).collect(),
        "run" => (100..108).cycle().take(512).collect(),
        "fire" => vec![107],
        _ => vec![PIECES.iter().position(|(name, _)| *name == k).unwrap_or_else(|| panic!("unknown input {k}")) as i64],
    }
}
fn expand(v: &Value, key: &str) -> String {
    list(v, key)
        .iter()
        .map(|value| match value.as_str().unwrap() {
            "water" => "水".to_owned(),
            "post" => "ink>".to_owned(),
            k => ids(k).into_iter().map(piece).collect(),
        })
        .collect()
}

// The profile fixes HTTP inputs. Expected results and nondeterministic choices stay separate.
struct Case<'a>(&'a str);
impl Case<'_> {
    fn count(&self) -> usize {
        1 + usize::from(matches!(self.0, "pair" | "budget" | "ignore" | "dual"))
    }
    fn max(&self) -> usize {
        match self.0 {
            "kmp" | "budget" | "tag" => 4,
            "cycle" => 1028,
            "drift" => 1025,
            "narrow" => 2050,
            "collision" | "dual" => 515,
            "full" => 512,
            "room" | "tight" | "pair" | "ignore" => 3,
            other => panic!("unknown profile {other}"),
        }
    }
    fn thinking(&self) -> bool {
        !matches!(self.0, "kmp" | "pair" | "ignore")
    }
    fn body(&self, stream: bool) -> String {
        let mut body = dict! {"messages" => vec![Value::Dict(dict! {"role" => "user", "content" => "Go"})],
        "max_tokens" => self.max(), "enable_thinking" => self.thinking(), "seed" => 1i64,
        "ignore_eos" => self.0 == "ignore", "return_token_ids" => true, "n" => self.count(), "stream" => stream,
        "stop" => vec![Value::str("AB"), Value::str("ABC"), Value::str("AAB"), Value::str("BC")]};
        if stream {
            body.insert("stream_options".into(), Value::Dict(dict! {"include_usage" => true}));
        }
        let cap = match self.0 {
            "budget" | "tight" => 2,
            "collision" => 512,
            "dual" => 513,
            _ => 0,
        };
        if cap > 0 {
            body.insert("max_thinking_tokens".into(), Value::Int(cap));
        }
        if self.0 == "cycle" {
            body.insert("tools".into(), pyjson::loads(r#"[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]"#).unwrap());
        }
        pyjson::dumps(&Value::Dict(body))
    }
}

struct Pieces {
    can_close: bool,
    decoded: Option<Arc<Mutex<Vec<i64>>>>,
}
impl Tokenizer for Pieces {
    fn has(&self, name: &str) -> bool {
        self.can_close && matches!(name, "think_end_id" | "think_close_ids")
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(PROMPT.to_vec())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok("Go".into())
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![EOS])
    }
    fn think_end_id(&self) -> Value {
        if self.can_close {
            Value::Int(END)
        } else {
            Value::Null
        }
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        // cli/native_tokenizer.rs:1252-1260. Tokenize the actual Qwen4 cue into two fixture IDs.
        let encode = |s: &str| {
            assert_eq!(s, format!("\n\n{QWEN_BUDGET_SENTENCE}"));
            Ok(vec![14, 15])
        };
        Ok(close_ids(encode, "</think>", Some(END as u32), "", "").unwrap().into_iter().map(i64::from).collect())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        if let Some(log) = &self.decoded {
            log.lock().unwrap().push(token);
        }
        Ok(piece(token).into())
    }
    fn decode(&self, tokens: &[i64]) -> Res<String> {
        Ok(tokens.iter().copied().map(piece).collect())
    }
}

struct Read {
    row: usize,
    job: Arc<SchedJob>,
    request: Arc<Request>,
    count: usize,
    done: Option<&'static str>,
    send: Sender<VecDeque<Value>>,
}
enum Gate {
    Read(Read),
    Finish(usize, String),
    Return,
}

// sched/batch/events.rs:149-175,490-508: a stop consumes one position and beats a simultaneous limit.
// The real build_job supplies both the limit and the stop list, including on a continuation.
struct Engine {
    gate: Sender<Gate>,
    job: Arc<SchedJob>,
    request: Arc<Request>,
    row: usize,
    events: Mutex<VecDeque<Value>>,
    generated: Mutex<Vec<i64>>,
}
impl Job for Engine {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        let mut events = self.events.lock().unwrap();
        let mut generated = self.generated.lock().unwrap();
        if events.is_empty() {
            let (send, receiver) = channel();
            let done = if generated.last().is_some_and(|t| self.job.is_stop(*t)) {
                Some("stop")
            } else if generated.len() as i64 == self.job.max_tokens() {
                Some("length")
            } else {
                None
            };
            let read = Read {
                row: self.row,
                job: self.job.clone(),
                request: self.request.clone(),
                count: generated.len(),
                done,
                send,
            };
            self.gate.send(Gate::Read(read)).map_err(|_| Fail::Gone("replay stopped"))?;
            *events = receiver.recv().map_err(|_| Fail::Gone("replay stopped"))?;
        }
        let event = events.pop_front().unwrap();
        if word(&event, "event") == "token" {
            generated.push(as_int(event.get("id")).unwrap());
        }
        Ok(Some(event))
    }
    fn cancel(&self) {
        self.job.cancel();
    }
    fn think_cap(&self) -> Value {
        self.job.think_cap()
    }
    fn clear_think_cap(&self) {
        self.job.clear_think_cap();
    }
    fn session_key(&self) -> Option<u64> {
        Some(self.row as u64)
    }
}

struct Host {
    gate: Sender<Gate>,
    shared: Shared,
    finished: AtomicUsize,
    loops: Mutex<Vec<Value>>,
    decoded: Arc<Mutex<Vec<i64>>>,
}
impl Backend for Host {
    fn choice_slots(&self) -> i64 {
        2
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    fn submit(&self, prompt: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let job = build_job(&self.shared, prompt, request, &SubmitOptions::from_dict(options)).unwrap();
        Ok(Arc::new(Engine {
            gate: self.gate.clone(),
            job,
            request: Arc::new(request.clone()),
            row: request.seed as usize - 1,
            events: Mutex::default(),
            generated: Mutex::default(),
        }))
    }
    // response.rs:1046-1048. The next observable boundary of a worker after its final read.
    fn record_finish_outcome(&self, key: u64, reason: &str) {
        self.finished.fetch_add(1, SeqCst);
        drop(self.gate.send(Gate::Finish(key as usize, reason.to_owned())));
    }
}
impl Log for Host {
    fn emit(&self, message: &str) {
        if let Some(json) = message.strip_prefix("crucible_thinking_loop_guard ") {
            self.loops.lock().unwrap().push(pyjson::loads(json).unwrap());
        }
    }
    fn stderr(&self, _: &str) {}
}

#[derive(Default)]
struct Client {
    body: Vec<u8>,
    status: Vec<u16>,
    written: String,
    // Count completed choices at each write, not just after dispatch returns.
    host: Option<Arc<Host>>,
    counts: Vec<usize>,
}
impl Conn for Client {
    fn send_response(&mut self, code: u16) {
        self.status.push(code);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        if let Some(host) = &self.host {
            self.counts.push(host.finished.load(SeqCst));
        }
        self.written.push_str(std::str::from_utf8(bytes).unwrap());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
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
fn wire(log: Arc<Host>, client: Client) -> Wire {
    Wire {
        conn: Box::new(client),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log,
        canary: false,
    }
}

struct End(Sender<Gate>);
impl Drop for End {
    fn drop(&mut self) {
        drop(self.0.send(Gate::Return));
    }
}
fn dispatch(service: &Service, host: Arc<Host>, body: String) -> Client {
    let _end = End(host.gate.clone());
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), body.len().to_string()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: "/v1/chat/completions".into(), headers: Some(headers) };
    let client = Client { body: body.into_bytes(), host: Some(host.clone()), ..Default::default() };
    let mut h = Handler::new(service, wire(host, client), incoming);
    h.dispatch_raising().unwrap();
    assert!(h.wire.close_connection);
    *h.wire.conn.into_any().downcast::<Client>().unwrap()
}

// The controller releases exactly one job at a time. The tokenizer records even injected IDs.
// Compare that record before another choice can issue work. The model never supplies a close ID.
struct Choice {
    output: CompletionResponse,
    wire: Wire,
    cap: Option<ThinkCap>,
    guard: ThinkingLoopGuard,
    fires: usize,
    read: Option<Read>,
    reason: String,
    close: Option<ThinkCap>,
}
impl Choice {
    fn new(service: &Service, host: Arc<Host>, read: Read) -> Self {
        let mut request = (*read.request).clone();
        request.stream = false;
        let output = CompletionResponse::new(service, &request, &PROMPT, None).unwrap();
        let cap = service.think_cap(&request);
        assert_eq!(read.job.think_cap_value(), cap.as_ref().map(|c| c.tokens));
        let mut guard = ThinkingLoopGuard::new();
        if !service.thinking_loop_guard_active(&request) || !service.tokenizer.has("think_close_ids") {
            guard.disable();
        }
        Self {
            output,
            wire: wire(host, Client::default()),
            cap,
            guard,
            fires: 0,
            read: Some(read),
            reason: String::new(),
            close: None,
        }
    }
    fn send(&mut self, step: &Value) -> (Vec<i64>, &'static str) {
        let read = self.read.take().expect("read after ChoiceEnd");
        let mut events = VecDeque::new();
        let token = |id: i64| Value::Dict(dict! {"event" => "token", "id" => id});
        let (input, upstream) = if action(step) == "eof" {
            let why = read.done.expect("EOF before EOS or limit");
            events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => why,
            "prompt_tokens" => read.job.ids_len(), "completion_tokens" => read.count}));
            // The handler must leave any subsequent engine events unread.
            events.push_back(token(3));
            (vec![], why)
        } else {
            assert!(read.done.is_none());
            let input = ids(pick(step, "piece").as_str().unwrap());
            events.extend(input.iter().copied().map(token));
            (input, "length")
        };
        read.send.send(events).unwrap();
        (input, upstream)
    }
    // handler.rs:1102-1166. Observe ordinary thinking IDs only. Test disable separately:
    // the real handler tests the phase before observe, rather than calling disable on natural close.
    fn observe(&mut self, service: &Service, input: &[i64], actual: &[i64]) {
        assert!(actual.starts_with(input), "unexpected decoded IDs");
        let mut force = None;
        for &id in input {
            self.output.token(&mut self.wire, service, id, Value::Null).unwrap();
            if !self.output.think.thinking {
                self.guard.disable();
                assert!(self.guard.observe(id).is_none());
            } else if id != EOS {
                force = self.observe_thinking(id);
            }
        }
        let extra = &actual[input.len()..];
        if let Some(cap) = force.filter(|_| (self.output.ids.len() as i64) < self.output.request.max_tokens) {
            assert!(extra == [END] || extra == [14, 15, END]);
            for &id in extra {
                self.output.token(&mut self.wire, service, id, Value::Null).unwrap();
            }
            self.guard.disable();
            self.close = Some(cap);
        } else {
            assert!(extra.is_empty(), "unexpected forced close");
        }
    }
    fn observe_thinking(&mut self, id: i64) -> Option<ThinkCap> {
        let n = self.output.ids.len() as i64;
        if let Some(cap) = self.cap.as_ref().filter(|c| n >= c.tokens) {
            return Some(cap.clone());
        }
        let trigger = self.guard.observe(id)?;
        assert!(matches!((n, trigger.period, trigger.repeats), (512, 8, 64) | (2048, 1, 2048) | (1023, 0, 0)));
        assert!(self.guard.is_disabled());
        self.fires += 1;
        Some(ThinkCap { tokens: n, by: "loop_guard" })
    }
    fn check(&self, row: &Value, case: &Case<'_>) {
        let q = &self.output;
        assert_eq!(q.ids.len(), n(row, "tokens"));
        assert_eq!(q.reasoning_tokens as usize, n(row, "reasoningTokens"));
        assert_eq!(self.reason, word(row, "reason"));
        assert_eq!(self.read.is_some(), self.reason.is_empty());
        assert_eq!(self.fires, n(row, "fires"));
        assert_eq!(self.guard.observed(), n(row, "observed"));
        assert_eq!(!self.guard.is_disabled(), yes(row, "guard"));
        if let Some(read) = &self.read {
            let prior = read.job.ids_len() as usize - PROMPT.len();
            assert_eq!(prior + read.count, q.ids.len());
            assert_eq!(prior + read.job.max_tokens() as usize, case.max());
            assert_eq!(read.job.is_stop(EOS), case.0 != "ignore");
            assert_eq!(
                read.done,
                match word(row, "cause") {
                    "eos" => Some("stop"),
                    "limit" => Some("length"),
                    "" => None,
                    other => panic!("unexpected cause {other}"),
                }
            );
            if !q.think.thinking {
                assert_eq!(read.job.think_cap_value(), None);
            }
        }
        if let Some(cap) = &self.close {
            assert_eq!((cap.by, cap.tokens as usize), (word(row, "by"), n(row, "at")));
        } else if q.think.enabled && !q.think.thinking {
            assert_eq!((word(row, "by"), n(row, "at")), ("natural", q.reasoning_tokens as usize));
        } else {
            assert_eq!((word(row, "by"), n(row, "at")), ("", 0));
        }
        check_split(&q.think, get(row, "split"));
        check_stop(&q.stop_filter, get(row, "stop"), q);
    }
    fn probe(&mut self, service: &Service) {
        let filter = &mut self.output.stop_filter;
        if filter.stopped {
            let matched = filter.matched.clone();
            // Exercise crate-private feed_owned through read_token without reopening a completed choice.
            let mut probe = CompletionResponse::new(service, &self.output.request, &PROMPT, None).unwrap();
            probe.think.thinking = false;
            probe.stop_filter = filter.clone();
            probe.token(&mut self.wire, service, 8, Value::Null).unwrap();
            assert!(probe.text.is_empty() && probe.stop_filter.stopped);
            assert_eq!(probe.stop_filter.matched, matched);
            assert_eq!(filter.feed("水BC"), "");
            assert_eq!(filter.flush(), "");
            assert_eq!(filter.flush(), "");
            assert!(filter.stopped);
            assert_eq!(filter.matched, matched);
        }
        if self.guard.is_disabled() {
            let n = self.guard.observed();
            for id in (100..108).cycle().take(512) {
                assert!(self.guard.observe(id).is_none());
            }
            assert_eq!(self.guard.observed(), n);
        }
    }
}
fn check_split(split: &ThinkSplitter, t: &Value) {
    assert_eq!(split.thinking, yes(t, "inside"));
    assert_eq!(split.reasoning, expand(t, "reasoning"));
    assert_eq!(split.pending(), expand(t, "pending"));
    assert_eq!(split.answer, expand(t, "answer"));
}
fn check_stop(filter: &StopSequences, f: &Value, output: &CompletionResponse) {
    let matched = word(f, "matched");
    assert_eq!(filter.stopped, !matched.is_empty());
    assert_eq!(filter.matched.as_deref(), (!matched.is_empty()).then_some(matched));
    assert_eq!(filter.clone().flush(), expand(f, "held"));
    let shown = expand(f, "shown");
    // conclude appends the final tail to message.content, not to CompletionResponse.text.
    if let Some(message) = &output.message {
        assert_eq!(get(message, "content").as_str().unwrap_or(""), content(&shown));
    } else {
        assert_eq!(output.text, shown);
    }
}
fn content(shown: &str) -> &str {
    if shown == CALL {
        ""
    } else {
        shown
    }
}

#[derive(Default)]
struct Received {
    ids: Vec<i64>,
    text: String,
    reasoning: String,
    calls: usize,
    reason: Option<String>,
    stop: Option<String>,
}
impl Received {
    fn push(&mut self, choice: &Value, stream: bool) {
        assert!(self.reason.is_none(), "delta after finish");
        let delta = get(choice, if stream { "delta" } else { "message" });
        self.text += delta.get("content").and_then(Value::as_str).unwrap_or("");
        self.reasoning += delta.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_list) {
            for call in calls.iter().filter(|v| v.get("id").is_some()) {
                assert_eq!(word(get(call, "function"), "name"), "read");
                self.calls += 1;
            }
        }
        if stream {
            self.ids.extend(as_int(choice.get("token_id")));
        } else {
            self.ids.extend(list(choice, "token_ids").iter().map(|v| as_int(Some(v)).unwrap()));
        }
        if let Some(why) = get(choice, "finish_reason").as_str() {
            self.reason = Some(why.to_owned());
            self.stop = get(choice, "stop_reason").as_str().map(str::to_owned);
        }
    }
    fn check(&self, row: &Value, actual: &Choice) {
        let stop = get(row, "stop");
        assert_eq!(self.ids, actual.output.ids);
        assert_eq!(self.text, content(&expand(stop, "shown")));
        assert_eq!(self.reasoning, expand(get(row, "split"), "reasoning"));
        assert_eq!(self.calls, usize::from(word(row, "reason") == "tool_calls"));
        assert_eq!(self.reason.as_deref(), Some(word(row, "reason")));
        assert_eq!(self.stop.as_deref(), actual.output.stop_filter.matched.as_deref());
    }
}
fn check_usage(usage: &Value, model: &Value, thinking: bool) {
    assert_eq!(as_int(usage.get("prompt_tokens")), Some(PROMPT.len() as i64));
    assert_eq!(as_int(usage.get("completion_tokens")), Some(n(model, "billed") as i64));
    assert_eq!(as_int(usage.get("total_tokens")), Some(n(model, "total") as i64));
    let details = usage.get("completion_tokens_details");
    assert_eq!(details.is_some(), thinking);
    if let Some(d) = details {
        assert_eq!(as_int(d.get("reasoning_tokens")), Some(n(model, "reasoning") as i64));
        let by = word(model, "by");
        if by.is_empty() {
            assert!(d.get("reasoning_closed_by").is_none() && d.get("reasoning_closed_at").is_none());
        } else {
            assert_eq!(word(d, "reasoning_closed_by"), by);
            assert_eq!(as_int(d.get("reasoning_closed_at")), Some(n(model, "at") as i64));
        }
    }
}
impl Client {
    fn stream(&self, rows: &mut [Received]) -> Value {
        let frames = self.written.strip_suffix("data: [DONE]\n\n").expect("missing final DONE");
        let mut usage = None;
        let mut id = None;
        for (pos, data) in frames.split_terminator("\n\n").enumerate() {
            assert!(usage.is_none(), "data after usage");
            let frame = pyjson::loads(data.strip_prefix("data: ").unwrap()).unwrap();
            let frame_id = word(&frame, "id");
            assert_eq!(frame_id, id.get_or_insert_with(|| frame_id.to_owned()));
            match list(&frame, "choices") {
                [] => {
                    assert!(rows.iter().all(|r| r.reason.is_some()));
                    assert_eq!(self.counts[pos], rows.len());
                    usage = Some(get(&frame, "usage").clone());
                }
                [one] => {
                    assert!(get(&frame, "usage").is_null());
                    rows[as_int(one.get("index")).unwrap() as usize].push(one, true);
                }
                _ => panic!("expected a single delta"),
            }
        }
        usage.expect("missing usage")
    }
    fn check(&self, s: &Value, choices: &[Choice], stream: bool, case: &Case<'_>) {
        assert_eq!(self.status, [200]);
        let mut rows: Vec<_> = choices.iter().map(|_| Received::default()).collect();
        assert_eq!(self.counts.last(), Some(&rows.len()));
        let usage = if stream {
            self.stream(&mut rows)
        } else {
            assert_eq!(self.counts.len(), 1);
            let body = pyjson::loads(&self.written).unwrap();
            assert_eq!(list(&body, "choices").len(), rows.len());
            for (i, choice) in list(&body, "choices").iter().enumerate() {
                assert_eq!(as_int(choice.get("index")), Some(i as i64));
                rows[i].push(choice, false);
            }
            get(&body, "usage").clone()
        };
        check_usage(&usage, get(s, "usage"), case.thinking());
        for (i, row) in rows.iter().enumerate() {
            row.check(&list(s, "rows")[i], &choices[i]);
        }
    }
}

fn receive(gates: &Receiver<Gate>) -> Gate {
    // A broken mutant can stop a worker before it notifies the controller.
    gates.recv_timeout(std::time::Duration::from_secs(10)).expect("worker did not reach a boundary")
}
fn release(step: &Value, choices: &mut [Choice], gates: &Receiver<Gate>, host: &Host, inspect: &Service) {
    let i = number(pick(step, if action(step) == "token" { "row" } else { "last" }));
    let choice = &mut choices[i];
    let (input, upstream) = choice.send(step);
    let next = receive(gates);
    let actual = std::mem::take(&mut *host.decoded.lock().unwrap());
    choice.observe(inspect, &input, &actual);
    match next {
        Gate::Read(read) => {
            assert_eq!(read.row, i);
            choice.read = Some(read);
        }
        Gate::Finish(row, reason) => {
            assert_eq!(row, i);
            choice.reason = reason;
            choice.output.finish(&mut choice.wire, inspect, &dict! {"finish_reason" => upstream}).unwrap();
        }
        Gate::Return => panic!("dispatch ended before finish"),
    }
}
fn check_rows(s: &Value, choices: &[Choice], case: &Case<'_>, host: &Host, handler: &Service) {
    let rows = list(s, "rows");
    assert_eq!(choices.len(), rows.len());
    for (i, choice) in choices.iter().enumerate() {
        assert_eq!(n(&rows[i], "index"), i);
        choice.check(&rows[i], case);
    }
    if choices.iter().any(|c| c.read.is_some()) {
        let live = handler.active_requests.list();
        assert_eq!(live.len(), 1);
        let billed: usize = rows.iter().map(|r| n(r, "tokens")).sum();
        assert_eq!(as_int(live[0].get("completion_tokens")), Some(billed as i64));
    }
    let loops = host.loops.lock().unwrap();
    assert_eq!(loops.len(), rows.iter().map(|r| n(r, "fires")).sum::<usize>());
    for metric in loops.iter() {
        let want = match case.0 {
            "narrow" => [2048, 1, 2048],
            "drift" => [1023, 0, 0],
            _ => [512, 8, 64],
        };
        assert_eq!(["completion_tokens", "period", "repeats"].map(|k| as_int(metric.get(k)).unwrap()), want);
    }
}
fn checked(index: usize, pos: usize, step: &Value, f: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
        panic!("MISMATCH trace {index}, step {pos}: {} {}", action(step), pyjson::dumps(state(step)));
    }
}
fn replay(index: usize, steps: &[Value], stream: bool) {
    let case = Case(pick(&steps[1], "profile").as_str().unwrap());
    let (gate, gates) = channel();
    // sched/batch_backend.rs:631 keeps the full limit on a batch job.
    let config = EngineConfig { context: 4096, stop_ids: vec![EOS], bounds_think_cap: false, ..Default::default() };
    let host = Arc::new(Host {
        gate,
        shared: Shared::new(config, Arc::new(SystemClock), Arc::new(CaptureSink::default())),
        finished: AtomicUsize::new(0),
        loops: Mutex::default(),
        decoded: Arc::default(),
    });
    let service = |record: bool| {
        let tok = Pieces { can_close: case.0 != "tag", decoded: record.then(|| host.decoded.clone()) };
        let auto = matches!(case.0, "budget" | "room");
        let opts = ServiceOptions { thinking_answer_room: (!auto).then_some(0), ..Default::default() };
        Service::new(host.clone(), Arc::new(tok), opts, None, None, host.clone())
    };
    let (handler, inspect) = (service(true), service(false));
    std::thread::scope(|scope| {
        // On unwind, drop every pending sender and the receiver before joining the handler.
        let inbox = gates;
        let mut choices = vec![];
        let mut worker = None;
        for (pos, step) in steps.iter().enumerate() {
            let s = state(step);
            checked(index, pos, step, || {
                match action(step) {
                    "init" => assert_eq!(word(s, "pc"), "new"),
                    "open" => {
                        worker = Some(scope.spawn(|| dispatch(&handler, host.clone(), case.body(stream))));
                        let mut reads: Vec<_> = (0..case.count())
                            .map(|_| match receive(&inbox) {
                                Gate::Read(r) => r,
                                _ => panic!("expected initial read"),
                            })
                            .collect();
                        reads.sort_by_key(|r| r.row);
                        for (i, read) in reads.into_iter().enumerate() {
                            assert_eq!(read.row, i);
                            choices.push(Choice::new(&inspect, host.clone(), read));
                        }
                    }
                    "token" | "eof" => release(step, &mut choices, &inbox, &host, &inspect),
                    "publish" => {
                        assert!(matches!(receive(&inbox), Gate::Return));
                        let client = worker.take().unwrap().join().unwrap();
                        client.check(s, &choices, stream, &case);
                        assert!(handler.active_requests.list().is_empty());
                        assert_eq!(n(s, "ends"), 1);
                    }
                    "probe" => choices.iter_mut().for_each(|c| c.probe(&inspect)),
                    "idle" => assert!(worker.is_none() && word(s, "pc") == "done"),
                    other => panic!("unknown action {other}"),
                }
                if action(step) != "idle" {
                    check_rows(s, &choices, &case, &host, &handler);
                }
            });
        }
        assert!(worker.is_none());
    });
}

#[test]
fn replay_response_stream() {
    // This integration binary has one test. Set its guard policy before starting any worker.
    std::env::remove_var("CRUCIBLE_EXACT");
    let data = include_bytes!("../../../tests/formal/response-stream/traces.itf.jsonl.gz");
    let manifest = pyjson::loads(include_str!("../../../tests/formal/response-stream/fv.json")).unwrap();
    let traces = get(&manifest, "traces");
    let (mut witnesses, mut actions) = (BTreeSet::new(), BTreeSet::new());
    let (mut walks, mut states) = (0, 0);
    for (index, line) in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines().enumerate() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let meta = get(&doc, "#meta");
        assert_eq!(word(meta, "check"), word(traces, "check"));
        assert_eq!(word(meta, "seed"), word(traces, "seed"));
        if let Some(name) = meta.get("witness") {
            assert!(witnesses.insert(name.as_str().unwrap().to_owned()));
        } else {
            assert_eq!(as_int(meta.get("index")), Some(walks));
            walks += 1;
        }
        let steps = list(&doc, "states");
        states += steps.len();
        actions.extend(steps.iter().map(|s| action(s).to_owned()));
        assert_eq!((action(&steps[0]), action(&steps[1])), ("init", "open"));
        assert_eq!(word(state(steps.last().unwrap()), "pc"), "done");
        for stream in [true, false] {
            replay(index, steps, stream);
        }
    }
    assert!(walks >= 200);
    assert_eq!(Some(walks), as_int(traces.get("n")));
    assert_eq!(
        actions,
        BTreeSet::from(["init", "open", "token", "eof", "publish", "probe", "idle"].map(str::to_string))
    );
    let named = list(traces, "witnesses").iter().map(|v| v.as_str().unwrap().to_owned()).collect();
    assert_eq!(witnesses, named);
    println!("{walks} walks and {} witnesses, {states} states, both SSE and JSON", witnesses.len());
}
