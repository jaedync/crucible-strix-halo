//! Replay the traces of tests/formal/http-reply-ownership on the real Handler, one model action at a time.
//! Each request runs on its own thread. The thread stops at the calls that the handler makes into its collaborators
//! (tokenizer, backend, job, connection, log), and the trace says when it goes on. The scheduler is a fake that copies the
//! rules of the model; the real scheduler has its own replays (sched-fork-pd, admission).
use crucible_chat::pyjson;
use crucible_server::conn::{Conn, Headers};
use crucible_server::dict;
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::listener::Server;
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobPhase, JobProgress, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{Dict, Value};
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

const PATH: &str = "/v1/chat/completions";
const ADDRESS: &str = "192.0.2.9";
/// The text of STOP is the stop string of a request without a grammar. IDs below 1,000 are controls in one family.
const WORD: i64 = 1005;
const STOP: i64 = 1006;

const BUSY: &str = "The engine cannot answer now.";

/// Where a handler thread stops. The model has a segment border at each one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Gate {
    /// The tokenizer reads the prompt: the request has its place and its entry (handler.rs:929-934).
    Planned,
    /// The backend owns the job, and the entry does not have it yet (handler.rs:990-993).
    Submitted,
    /// The output starts its text stream: the entry has the job (handler.rs:995).
    Joined,
    SendingHead,
    Event,
    /// The text of a stop token (handler.rs:1084). The reply ends without the engine.
    Stopped,
    /// The done event is valid (handler.rs:1183).
    Concluded,
    /// The entry is out of the list, and the reply is next (response.rs:959).
    Deliver,
    /// The log line of an error: the disposition is final, and its reply is next (handler.rs:415-446).
    Reply,
    /// The last bytes of the reply went out.
    Written,
    CancelJob,
    CancelledJob,
    Exited,
}

enum Go {
    On,
    Event(Option<Value>),
    Fail(ApiError),
    Panic,
}

#[derive(Default)]
struct State {
    at: Option<Gate>,
    go: Option<Go>,
    /// Let the thread run to its end.
    free: bool,
    /// The grammar that the trace gives to the request.
    grammar: String,
    joined: bool,
    /// The next submission gets a 503.
    refuse: bool,
    /// The client left, and the handler can see it.
    noticed: bool,
    pause_head: bool,
    /// The next write fails.
    broken: bool,
    job: Option<Arc<Probe>>,
    /// What the scheduler shows of the job.
    progress: Option<JobProgress>,
    statuses: Vec<u16>,
    writes: Vec<String>,
}

#[derive(Default)]
struct Pad(Mutex<State>, Condvar);

thread_local!(static PAD: RefCell<Option<Arc<Pad>>> = const { RefCell::new(None) });

fn pad() -> Option<Arc<Pad>> {
    PAD.with_borrow(Clone::clone)
}

/// Stop the handler thread here. Other threads pass.
fn stop_at(gate: Gate) -> Go {
    let Some(pad) = pad().filter(|_| !std::thread::panicking()) else { return Go::On };
    let go = pad.park(gate);
    assert!(!matches!(go, Go::Panic), "scripted panic");
    go
}

impl Pad {
    fn park(&self, gate: Gate) -> Go {
        let mut state = self.0.lock().unwrap();
        state.at = Some(gate);
        self.1.notify_all();
        let mut state = self.1.wait_while(state, |s| s.go.is_none() && !s.free).unwrap();
        state.at = None;
        state.go.take().unwrap_or(Go::Fail(ApiError::status("The trace ended.", 503)))
    }
    fn wait(&self) -> Gate {
        let state = self.0.lock().unwrap();
        let (state, late) =
            self.1.wait_timeout_while(state, Duration::from_secs(20), |s| s.at.is_none() || s.go.is_some()).unwrap();
        assert!(!late.timed_out(), "the handler reaches no gate");
        state.at.unwrap()
    }
    fn go(&self, go: Go) -> Gate {
        let mut state = self.0.lock().unwrap();
        assert!(state.at.is_some_and(|gate| gate != Gate::Exited), "the handler has ended");
        state.go = Some(go);
        self.1.notify_all();
        drop(state);
        self.wait()
    }
    fn state<T>(&self, read: impl FnOnce(&mut State) -> T) -> T {
        read(&mut self.0.lock().unwrap())
    }
}

/// The last thing of a handler thread, also when it unwinds.
struct Exit(Arc<Pad>);

impl Drop for Exit {
    fn drop(&mut self) {
        self.0 .0.lock().unwrap_or_else(|e| e.into_inner()).at = Some(Gate::Exited);
        self.0 .1.notify_all();
    }
}

#[derive(Default)]
struct Probe(AtomicBool);

impl Job for Probe {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        match stop_at(Gate::Event) {
            Go::Event(event) => Ok(event),
            Go::Fail(error) => Err(error.into()),
            _ => panic!("an event gate needs an event"),
        }
    }
    fn cancel(&self) {
        // The cleanup of the handler is two segments. A late job that the entry stops (active_requests.rs:53-55) is none.
        let cleanup = pad().is_some_and(|pad| pad.state(|s| s.joined));
        if cleanup {
            stop_at(Gate::CancelJob);
        }
        self.0.store(true, Ordering::SeqCst);
        if cleanup {
            stop_at(Gate::CancelledJob);
        }
    }
    fn bounded_at(&self) -> Value {
        stop_at(Gate::Concluded);
        Value::Null
    }
    fn progress(&self) -> Option<JobProgress> {
        pad()?.state(|s| s.progress)
    }
}

/// The job of a request with no trace: one token, then the end. A job with no events is a defect that unwinds.
struct Script(Mutex<Vec<Value>>);

impl Job for Script {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        Ok(Some(self.0.lock().unwrap().pop().expect("scripted panic")))
    }
    fn cancel(&self) {}
}

struct Fake {
    family: &'static str,
}

impl Tokenizer for Fake {
    fn has(&self, name: &str) -> bool {
        name == "remember_output"
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        stop_at(Gate::Planned);
        Ok(vec![WORD])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok(String::new())
    }
    fn stream(&self) -> Res<StreamState> {
        if let Some(pad) = pad() {
            pad.state(|s| s.joined = true);
        }
        stop_at(Gate::Joined);
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        if token == STOP {
            stop_at(Gate::Stopped);
        }
        self.decode(&[token])
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| if id == STOP { "HALT" } else { "word " }).collect())
    }
    fn remember_output(&self, _: &[i64], _: &Value, _: bool) -> Res<()> {
        match stop_at(Gate::Deliver) {
            Go::Fail(error) => Err(error.into()),
            _ => Ok(()),
        }
    }
}

impl Backend for Fake {
    fn reserve_request_id(&self) -> Option<u64> {
        std::thread::current().name().and_then(|name| name.parse().ok())
    }
    fn constraint_ready(&self) -> bool {
        true
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    fn submit(&self, _: &[i64], request: &Request, _: &Dict) -> Res<JobRef> {
        let Some(pad) = pad() else {
            let events =
                if request.max_tokens == 1 { vec![] } else { vec![event("done", 1, false), event("token", 0, false)] };
            return Ok(Arc::new(Script(Mutex::new(events))));
        };
        let implicit = request.constraint.as_ref().map(|constraint| constraint.get("implicit").is_some());
        let grammar = implicit.map_or("none", |implicit| if implicit { "implicit" } else { "explicit" });
        assert_eq!(pad.state(|s| s.grammar.clone()), grammar);
        if pad.state(|s| s.refuse) {
            return Err(ApiError::status(BUSY, 503).into());
        }
        let job = Arc::new(Probe::default());
        pad.state(|s| s.job = Some(job.clone()));
        stop_at(Gate::Submitted);
        Ok(job)
    }
}

struct Lines;

impl Log for Lines {
    fn emit(&self, line: &str) {
        if line.starts_with("crucible_error ") || line.starts_with("crucible_cancel ") {
            stop_at(Gate::Reply);
        }
    }
    fn stderr(&self, _: &str) {}
}

struct Client(Arc<Pad>, Vec<u8>);

impl Conn for Client {
    fn send_response(&mut self, code: u16) {
        if self.0.state(|s| s.pause_head) {
            stop_at(Gate::SendingHead);
        }
        self.0.state(|s| s.statuses.push(code));
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        match self.0.state(|s| std::mem::take(&mut s.broken)) {
            true => Err(Fail::Gone("BrokenPipeError")),
            false => Ok(()),
        }
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        if self.0.state(|s| std::mem::take(&mut s.broken)) {
            return Err(Fail::Gone("BrokenPipeError"));
        }
        let text = String::from_utf8(data.to_vec()).unwrap();
        let last = ends_reply(&text);
        self.0.state(|s| s.writes.push(text));
        if last {
            stop_at(Gate::Written);
        }
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.0.state(|s| s.noticed)
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Ok(std::mem::take(&mut self.1))
    }
    fn client_address(&self) -> Option<String> {
        Some(ADDRESS.into())
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// [DONE], or a whole JSON body.
fn ends_reply(text: &str) -> bool {
    text == "data: [DONE]\n\n" || text.starts_with('{')
}

// The ITF form of a state.
struct Step(Value);

fn get<'v>(value: &'v Value, key: &str) -> &'v Value {
    value.get(key).unwrap_or_else(|| panic!("no {key} in {}", pyjson::dumps(value)))
}

fn number(value: &Value) -> usize {
    get(value, "#bigint").as_str().unwrap().parse().unwrap()
}

fn at(map: &Value, key: usize) -> &Value {
    let pairs = get(map, "#map").as_list().unwrap();
    let pair = pairs.iter().map(|pair| pair.as_list().unwrap()).find(|pair| number(&pair[0]) == key);
    &pair.expect("a key of the map")[1]
}

fn yes(value: &Value, key: &str) -> bool {
    matches!(get(value, key), Value::Bool(true))
}

fn text<'v>(value: &'v Value, key: &str) -> &'v str {
    get(value, key).as_str().unwrap()
}

impl Step {
    fn action(&self) -> &str {
        text(&self.0, "mbt::actionTaken")
    }
    fn pick(&self, key: &str) -> &Value {
        get(get(get(&self.0, "mbt::nondetPicks"), key), "value")
    }
    fn on(&self, key: &str) -> bool {
        matches!(self.pick(key), Value::Bool(true))
    }
    fn request(&self, r: usize) -> &Value {
        at(get(&self.0, "q"), r)
    }
    fn job(&self, r: usize) -> &Value {
        at(get(self.request(r), "jobs"), 0)
    }
}

/// JobProgress for a job of the model. The scheduler shows an admitted job before the engine answers its open, so a job
/// that the engine can still refuse has the phase of a prompt and no rows.
fn progress(job: &Value) -> Option<JobProgress> {
    let phase = match text(job, "st") {
        "none" => return None,
        "queued" => JobPhase::Waiting,
        "leased" if number(get(job, "sent")) > 0 => JobPhase::Decoding,
        "over" => JobPhase::Ended,
        _ => JobPhase::Prefilling,
    };
    Some(JobProgress { phase, prefilled: i64::from(yes(job, "accepted")) })
}

/// The error that each code of the model gives to the client, in JSON or in the open stream.
const ERRORS: [(&str, &str); 6] = [
    ("e400", "The grammar is not valid."),
    ("e429", "This client has too many open requests."),
    ("e499", "The request was cancelled."),
    ("e500", "invalid cache count"),
    ("e503", BUSY),
    ("fault", "The server could not process the request."),
];

/// One request of the trace and its thread.
struct Run {
    pad: Arc<Pad>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Older traces open a stream after the API cancelled the request.
    cancelled_before_head: bool,
    /// The handler read this and did not go on yet: the model has the error in hand, and no call of the handler shows it.
    held: Option<Go>,
    tokens: usize,
}

struct Replay {
    service: Arc<Service>,
    /// For the second run of a race, cancel inside send_response, before the client sees the status.
    cancel_at_send: Option<usize>,
    runs: [Run; 2],
}

fn body(stream: bool, grammar: &str) -> String {
    let more = match grammar {
        "none" => r#","stop":["HALT"]"#,
        "explicit" => r#","response_format":{"type":"json_object"}"#,
        "implicit" => r#","tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]"#,
        other => panic!("unknown grammar: {other}"),
    };
    format!(
        r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":64,"enable_thinking":false,"stream":{stream}{more}}}"#
    )
}

fn event(kind: &str, tokens: usize, stop: bool) -> Value {
    Value::Dict(match kind {
        "token" => dict! {"event" => "token", "id" => if stop { STOP } else { WORD }},
        "done" => {
            dict! {"event" => "done", "finish_reason" => "stop", "prompt_tokens" => 1, "completion_tokens" => tokens}
        }
        "e400" => dict! {"event" => "error", "error" => "The grammar is not valid.", "status" => 400},
        "e503" => dict! {"event" => "error", "error" => BUSY},
        "fault" => return Value::Int(1),
        other => panic!("unknown event: {other}"),
    })
}

impl Replay {
    fn of(steps: &[Step]) -> Replay {
        let implicit = steps.iter().any(|s| s.action() == "admit" && s.pick("grammar").as_str() == Some("implicit"));
        Replay::new(implicit, number(get(get(&steps[0].0, "sys"), "places")) as i64)
    }

    fn new(implicit: bool, places: i64) -> Replay {
        let fake = Arc::new(Fake { family: if implicit { "nemochonk" } else { "qwen4" } });
        let options = ServiceOptions { max_requests_per_client: places, ..Default::default() };
        let service = Arc::new(Service::new(fake.clone(), fake, options, None, None, Arc::new(Lines)));
        let run = || Run { pad: Arc::default(), thread: None, held: None, tokens: 0, cancelled_before_head: false };
        Replay { service, cancel_at_send: None, runs: [run(), run()] }
    }

    fn admit(&mut self, r: usize, stream: bool, grammar: &str) -> Gate {
        let run = &mut self.runs[r - 1];
        let (pad, service, body) = (run.pad.clone(), self.service.clone(), body(stream, grammar));
        pad.state(|s| s.grammar = grammar.into());
        let work = move || {
            let _exit = Exit(pad.clone());
            PAD.set(Some(pad.clone()));
            let headers = [("Content-Length", body.len().to_string()), ("Content-Type", "application/json".into())];
            let headers = headers.into_iter().map(|(name, value)| (name.to_string(), value)).collect();
            let wire = Wire {
                conn: Box::new(Client(pad, body.into_bytes())),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: service.log.clone(),
                canary: false,
            };
            let request = Incoming { command: "POST".into(), path: PATH.into(), headers: Some(Headers::new(headers)) };
            Handler::new(&service, wire, request).dispatch();
        };
        run.thread = Some(std::thread::Builder::new().name(r.to_string()).spawn(work).unwrap());
        run.pad.wait()
    }

    /// Run the code that the action stands for.
    fn act(&mut self, before: &Step, step: &Step) {
        let action = step.action();
        if matches!(action, "openJob" | "emitToken" | "endJob" | "reap" | "sweep" | "step" | "") {
            return; // The fake scheduler has no state of its own: take() reads its events from the trace.
        }
        for (r, run) in (1..).zip(&self.runs) {
            run.pad.state(|s| s.progress = progress(before.job(r)));
        }
        if action == "shutdown" {
            for (r, run) in (1..).zip(&self.runs) {
                // sched/backend/shared.rs:458-466. Only the jobs that the scheduler still owns.
                let owned = matches!(text(before.job(r), "st"), "queued" | "compiling" | "leased");
                run.pad.state(|s| {
                    s.job.iter().filter(|_| owned).for_each(|job| job.0.store(true, Ordering::SeqCst));
                });
            }
            return;
        }
        let r = number(step.pick("r"));
        let (last, next) = (before.request(r), step.request(r));
        let pc = text(next, "pc");
        if action == "admit" {
            let stream = step.on("stream");
            let gate = self.admit(r, stream, step.pick("grammar").as_str().unwrap());
            assert_eq!(gate, if pc == "track" { Gate::Planned } else { Gate::Reply });
            return;
        }
        if action == "apiCancel" {
            if self.cancel_at_send == Some(r) {
                let pad = &self.runs[r - 1].pad;
                if text(last, "pc") == "submitted" {
                    assert_eq!(pad.go(Go::On), Gate::Joined);
                }
                pad.state(|s| s.pause_head = true);
                assert_eq!(pad.go(Go::On), Gate::SendingHead);
            }
            assert!(self.service.active_requests.cancel(r as u64), "the entry is in the list");
            return;
        }
        let opens = yes(last, "stream") && yes(before.job(r), "accepted");
        if action == "take" && yes(last, "here") && !yes(last, "head") && !opens && text(last, "reg") == "listed" {
            // An idle poll that the model does not show: before the head, the handler writes nothing.
            assert_eq!(self.runs[r - 1].pad.go(Go::Event(None)), Gate::Event);
            self.compare(before);
        }
        let run = &mut self.runs[r - 1];
        let pad = run.pad.clone();
        let go = |go: Go, gate: Gate| assert_eq!(pad.go(go), gate, "{action}");
        match action {
            "submit" if pc == "submitted" => go(Go::On, Gate::Submitted),
            "submit" => {
                pad.state(|s| s.refuse = text(next, "err") == "e503");
                run.held = Some(Go::On);
            }
            "join" if self.cancel_at_send == Some(r) && text(last, "reg") == "cancelled" => {
                assert_eq!(pad.wait(), Gate::SendingHead);
            }
            "join" => go(Go::On, Gate::Joined),
            "cancelBeforeHead" => run.held = Some(Go::On),
            "openHead" if text(last, "reg") == "cancelled" && self.cancel_at_send != Some(r) => {
                // The new check fails before the first read. Advance to the same failSettle or panic.
                run.cancelled_before_head = true;
                run.held = Some(Go::On);
            }
            "openHead" => go(Go::On, Gate::Event),
            "keepalive" | "openAccepted" => go(Go::Event(None), Gate::Event),
            "leave" => {}
            "poll" => {
                pad.state(|s| s.noticed = !yes(next, "here"));
                run.held = Some(Go::Event(None));
            }
            // The replay gives the deadline error at the read (handler.rs:197-199).
            "timeout" => run.held = Some(Go::Fail(ApiError::status(BUSY, 503))),
            "take" if run.cancelled_before_head => {
                assert_eq!((pc, text(next, "err")), ("fail", "gone"));
            }
            "take" => {
                let kind = get(before.job(r), "events").as_list().unwrap()[0].as_str().unwrap();
                let event = Go::Event(Some(event(kind, run.tokens, step.on("stop"))));
                run.tokens += usize::from(kind == "token");
                match pc {
                    "wait" => go(event, Gate::Event),
                    "concluded" if step.on("stop") => go(event, Gate::Stopped),
                    "concluded" => go(event, Gate::Concluded),
                    _ => {
                        pad.state(|s| s.noticed = step.on("noticed"));
                        run.held = Some(event);
                    }
                }
            }
            "settle" if pc == "deliver" => go(Go::On, Gate::Deliver),
            // Tracked::settle releases the permit even when cancellation wins. The next
            // observable gate is the error reply. failSettle has no further work in this case.
            "settle" => go(Go::On, Gate::Reply),
            "deliver" => match step.pick("how").as_str().unwrap() {
                "ok" => go(Go::On, Gate::Written),
                "broken" => {
                    pad.state(|s| s.broken = true);
                    go(Go::On, Gate::Reply);
                }
                _ => go(Go::Fail(ApiError::status("The engine returned an invalid cache count.", 500)), Gate::Reply),
            },
            "failSettle" => {
                if let Some(held) = run.held.take() {
                    go(held, if pc == "closing" { Gate::CancelJob } else { Gate::Reply });
                }
            }
            "reply" => {
                go(Go::On, if matches!(text(next, "err"), "gone" | "fault") { Gate::CancelJob } else { Gate::Written })
            }
            "cancelJobs" => {
                if pad.state(|s| s.job.is_some()) {
                    if pad.wait() == Gate::Written {
                        go(Go::On, Gate::CancelJob);
                    }
                    go(Go::On, Gate::CancelledJob);
                }
            }
            "release" => go(Go::On, if pc == "last" { Gate::Reply } else { Gate::Exited }),
            "lastResort" => {
                if pad.go(Go::On) == Gate::Written {
                    go(Go::On, Gate::Exited);
                }
            }
            "panic" => go(Go::Panic, Gate::Exited),
            other => panic!("unknown action: {other}"),
        }
    }

    /// What the client, the list and the counters show, against the model.
    fn compare(&self, step: &Step) {
        let listed = self.service.active_requests.list();
        let mut places = 0;
        for (r, run) in (1..).zip(&self.runs) {
            let model = step.request(r);
            places += usize::from(yes(model, "place"));
            let has = |entry: &Value| matches!(entry.get("id"), Some(Value::Int(id)) if *id == r as i64);
            assert_eq!(listed.iter().any(has), text(model, "reg") == "listed", "request {r}: the list");
            run.pad.state(|s| {
                let (heads, status) = if run.cancelled_before_head {
                    // A pre-stream cancellation has no headers until the single JSON error reply.
                    if yes(model, "body") {
                        (1, 499)
                    } else {
                        (0, 0)
                    }
                } else {
                    (number(get(model, "heads")), number(get(model, "status")))
                };
                assert_eq!(s.statuses.len(), heads, "request {r}: the heads {:?}", s.statuses);
                assert_eq!(usize::from(s.statuses.first().copied().unwrap_or(0)), status, "request {r}");
                assert_eq!(!s.writes.is_empty(), yes(model, "body"), "request {r}: the body {:?}", s.writes);
                let ends = s.writes.iter().filter(|text| ends_reply(text)).count();
                assert_eq!(ends, number(get(model, "ends")), "request {r}: the ends {:?}", s.writes);
                assert!(ends == 0 || ends_reply(s.writes.last().unwrap()), "request {r}: bytes after the end");
                let failed = ends == 1 && !yes(model, "full");
                let found = ERRORS.iter().filter(|(_, message)| s.writes.iter().any(|text| text.contains(message)));
                let codes: Vec<_> = found.map(|(code, _)| *code).collect();
                assert_eq!(
                    codes,
                    if failed { vec![text(model, "err")] } else { vec![] },
                    "request {r}: the error {:?}",
                    s.writes
                );
                if let Some(job) = s.job.as_ref().filter(|_| !yes(model, "sweep")) {
                    assert_eq!(job.0.load(Ordering::SeqCst), yes(step.job(r), "cancelled"), "request {r}: the job");
                }
            });
        }
        let counted: i64 = self.service.client_requests().iter().map(|(_, open)| open).sum();
        assert_eq!(counted as usize, places, "the places of the client");
    }

    fn end(self) {
        for run in self.runs {
            run.pad.state(|s| s.free = true);
            run.pad.1.notify_all();
            run.thread.into_iter().for_each(|thread| drop(thread.join()));
        }
    }
}

#[test]
fn the_handler_follows_the_reply_ownership_model() {
    // Each check looks at the client, and each idle poll of a trace writes its keepalive.
    crucible_server::tunables::apply(&dict! {"POLL_SECONDS" => 0.0, "KEEPALIVE_SECONDS" => 0.0}).unwrap();
    std::panic::set_hook(Box::new(|info| {
        if info.payload().downcast_ref::<&str>() != Some(&"scripted panic") {
            eprintln!("{info}");
        }
    }));
    let data = include_bytes!("../../../tests/formal/http-reply-ownership/traces.itf.jsonl.gz");
    let (mut traces, mut actions) = (0, std::collections::BTreeMap::<String, usize>::new());
    for (index, line) in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines().enumerate() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let steps: Vec<Step> = get(&doc, "states").as_list().unwrap().iter().cloned().map(Step).collect();
        let run = |cancel_at_send| {
            let mut replay = Replay::of(&steps);
            replay.cancel_at_send = cancel_at_send;
            for (n, pair) in steps.windows(2).enumerate() {
                let check = std::panic::AssertUnwindSafe(|| {
                    replay.act(&pair[0], &pair[1]);
                    replay.compare(&pair[1]);
                });
                if std::panic::catch_unwind(check).is_err() {
                    panic!("trace {index}, step {}: {}", n + 1, pyjson::dumps(&pair[1].0));
                }
            }
            // Only a streaming response with early headers can race send_response. Whole
            // replies and explicit grammars wait for an event without entering that gate.
            let early = replay.runs.iter().enumerate().position(|(i, run)| {
                run.cancelled_before_head && steps.iter().any(|step| yes(step.request(i + 1), "head"))
            });
            replay.end();
            early
        };
        // Exercise both sides of the check. The second run must match every original status and event read.
        if let Some(index) = run(None) {
            assert_eq!(run(Some(index + 1)), None);
        }
        for step in steps.iter().skip(1) {
            *actions.entry(step.action().to_string()).or_default() += 1;
        }
        traces += 1;
    }
    println!("{traces} traces: {actions:?}");
    assert!(traces >= 300, "{traces} traces");
    let driven =
        "admit submit join openHead cancelBeforeHead openAccepted keepalive timeout take settle deliver failSettle reply cancelJobs release \
                  lastResort panic apiCancel leave shutdown";
    let absent: Vec<&str> = driven.split_whitespace().filter(|action| !actions.contains_key(*action)).collect();
    assert!(absent.is_empty(), "no trace has {absent:?}");
}

/// One request on its own connection. The status, as soon as the last bytes of the reply are here.
fn ask(address: SocketAddr, max_tokens: usize) -> String {
    let body = format!(r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max_tokens},"stream":true}}"#);
    let mut stream = TcpStream::connect(address).unwrap();
    let head = format!(
        "POST {PATH} HTTP/1.1\r\nHost: a\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
        body.len()
    );
    stream.write_all((head + &body).as_bytes()).unwrap();
    let (mut reply, mut part) = (String::new(), [0; 4096]);
    while !reply.contains("[DONE]") {
        match stream.read(&mut part) {
            Ok(0) | Err(_) => break,
            Ok(n) => reply.push_str(&String::from_utf8_lossy(&part[..n])),
        }
    }
    reply.split(' ').nth(1).unwrap_or("closed").into()
}

/// The action poll of the model. The engine is silent: a cancel or a client that left ends the wait at the next poll.
#[test]
fn a_silent_wait_ends_after_a_cancel_or_a_lost_client() {
    for (grammar, stream) in [("none", true), ("explicit", true), ("none", false)] {
        for cancel in [true, false] {
            let mut replay = Replay::new(false, 1);
            assert_eq!(replay.admit(1, stream, grammar), Gate::Planned);
            let pad = replay.runs[0].pad.clone();
            assert_eq!([pad.go(Go::On), pad.go(Go::On), pad.go(Go::On)], [Gate::Submitted, Gate::Joined, Gate::Event]);
            if cancel {
                assert!(replay.service.active_requests.cancel(1));
            } else {
                pad.state(|s| s.noticed = true);
            }
            // The log line of the end, then the 499 or the stop of the jobs.
            assert_eq!(pad.go(Go::Event(None)), Gate::Reply, "{grammar}, cancel {cancel}");
            assert_eq!(pad.go(Go::On), if cancel { Gate::Written } else { Gate::CancelJob });
            let open = stream && grammar == "none";
            let status = if open {
                vec![200]
            } else if cancel {
                vec![499]
            } else {
                vec![]
            };
            assert_eq!(pad.state(|s| s.statuses.clone()), status, "{grammar}, cancel {cancel}");
            replay.end();
        }
    }
}

/// A job that joins the entry after an API cancel stops immediately (active_requests.rs:53-55).
#[test]
fn a_late_job_joining_after_cancel_is_stopped_immediately() {
    let mut replay = Replay::new(false, 1);
    assert_eq!(replay.admit(1, true, "none"), Gate::Planned);
    let pad = replay.runs[0].pad.clone();
    assert_eq!(pad.go(Go::On), Gate::Submitted);
    assert!(replay.service.active_requests.cancel(1));
    assert_eq!(pad.go(Go::On), Gate::Joined);
    assert!(
        pad.state(|s| s.job.as_ref().expect("submitted job").0.load(Ordering::SeqCst)),
        "a late job joining after apiCancel must be cancelled immediately"
    );
    replay.end();
}

#[test]
fn cancelled_submission_during_stream_setup_sends_only_json() {
    let mut replay = Replay::new(false, 1);
    assert_eq!(replay.admit(1, true, "none"), Gate::Planned);
    let pad = replay.runs[0].pad.clone();
    assert_eq!((pad.go(Go::On), pad.go(Go::On)), (Gate::Submitted, Gate::Joined));
    assert!(replay.service.active_requests.cancel(1));
    assert_eq!(pad.go(Go::On), Gate::Reply);
    assert_eq!(pad.go(Go::On), Gate::Written);
    pad.state(|s| {
        assert_eq!(s.statuses, [499]);
        let body = pyjson::loads(&s.writes.concat()).unwrap();
        assert_eq!(text(get(&body, "error"), "code"), "request_cancelled");
    });
    replay.end();
}

/// Finding 3 regression test on the real Handler: the client resets the connection while the head of the stream goes out.
#[test]
fn a_reset_in_the_head_of_a_cancelled_stream() {
    let mut replay = Replay::new(false, 1);
    assert_eq!(replay.admit(1, true, "none"), Gate::Planned);
    let pad = replay.runs[0].pad.clone();
    assert_eq!((pad.go(Go::On), pad.go(Go::On)), (Gate::Submitted, Gate::Joined));
    pad.state(|s| s.pause_head = true);
    assert_eq!(pad.go(Go::On), Gate::SendingHead);
    assert!(replay.service.active_requests.cancel(1));
    pad.state(|s| s.broken = true);
    // After the broken 200 head, end_cancelled logs and stops the job without writing a second 499 status line.
    assert_eq!((pad.go(Go::On), pad.go(Go::On)), (Gate::Reply, Gate::CancelJob));
    assert_eq!(pad.state(|s| s.statuses.clone()), vec![200]);
    replay.end();
}

/// Findings 1 and 2 regression test on the real listener: back-to-back replies never hit spurious 429s,
/// and a handler panic never leaks the client permit.
#[test]
fn the_place_of_a_client_on_the_real_listener() {
    let fake = Arc::new(Fake { family: "qwen4" });
    let options = ServiceOptions { max_requests_per_client: 1, ..Default::default() };
    let service = Arc::new(Service::new(fake.clone(), fake, options, None, None, Arc::new(Lines)));
    let server = Server::new(service.clone());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let accept = {
        let server = server.clone();
        std::thread::spawn(move || server.serve(listener))
    };
    let mut statuses = std::collections::BTreeMap::<String, usize>::new();
    for _ in 0..500 {
        *statuses.entry(ask(address, 64)).or_default() += 1;
    }
    assert_eq!(statuses.get("200").copied(), Some(500), "unexpected back-to-back statuses: {statuses:?}");
    assert_eq!(statuses.get("429").copied(), None, "spurious 429 after complete reply: {statuses:?}");
    while !service.client_requests().is_empty() {
        std::thread::yield_now();
    }
    // Request with max_tokens == 1 triggers a scripted handler panic; the permit must still release.
    let _ = ask(address, 1);
    let after: std::collections::BTreeSet<String> = (0..100).map(|_| ask(address, 64)).collect();
    assert_eq!(after, std::collections::BTreeSet::from(["200".to_string()]), "leaked permit after panic: {after:?}");
    assert!(service.client_requests().is_empty(), "open requests leaked: {:?}", service.client_requests());
    server.stop.store(true, Ordering::SeqCst);
    accept.join().unwrap();
}
