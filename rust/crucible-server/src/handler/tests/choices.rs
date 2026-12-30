//! n > 1: one request with several choices, on one shared prompt.
use super::jobs::{turn, Jobs, Submissions, Turn, PROMPT};
use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Condvar;
use std::time::{Duration, Instant};

const TEXT: &str = "/v1/completions";

fn chat(extra: &str) -> Value {
    json(&format!(r#"{{"messages":[{{"role":"user","content":"Go"}}]{extra}}}"#))
}

fn serve_jobs(path: &str, body: &Value, opt: ServiceOptions, jobs: Jobs) -> Trace {
    serve_with(path, body, opt, |_| jobs)
}

fn four_turns() -> [Turn; 4] {
    [
        turn(&["alpha", " one"], "stop"),
        turn(&["beta"], "length"),
        turn(&["gamma", " two", " three"], "stop"),
        turn(&["delta"], "stop"),
    ]
}

fn engine(turns: &[Turn], streams: i64, seen: &Submissions) -> Jobs {
    let mut jobs = Jobs::new("qwen4", turns, &[], false, seen.clone());
    jobs.streams = streams;
    jobs
}

fn list<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key).and_then(Value::as_list).unwrap_or_default()
}

fn int(v: &Value, key: &str) -> i64 {
    match v.get(key) {
        Some(Value::Int(i)) => *i,
        other => panic!("{key}: {other:?}"),
    }
}

fn text_of(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

/// What the client joins for one choice.
#[derive(Clone, Debug, Default, PartialEq)]
struct Joined {
    text: String,
    reasoning: String,
    calls: usize,
    reasons: Vec<String>,
}

/// The choices of a reply, with the checks that hold for each reply.
fn read(path: &str, stream: bool, n: usize, trace: &Trace) -> (Vec<Joined>, Option<Value>) {
    let mut joined = vec![Joined::default(); n];
    let chat = path == CHAT;
    if !stream {
        let body = json(&trace.writes.concat());
        assert_eq!(trace.writes.len(), 1);
        for (i, choice) in list(&body, "choices").iter().enumerate() {
            assert_eq!(int(choice, "index"), i as i64);
            let message = if chat { choice.get("message").unwrap() } else { choice };
            joined[i] = Joined {
                text: text_of(message, if chat { "content" } else { "text" }),
                reasoning: text_of(message, "reasoning_content"),
                calls: list(message, "tool_calls").len(),
                reasons: vec![text_of(choice, "finish_reason")],
            };
        }
        assert_eq!(list(&body, "choices").len(), n);
        return (joined, body.get("usage").cloned());
    }
    let frames = trace.writes.concat();
    assert_eq!(frames.matches("data: [DONE]").count(), 1);
    assert!(frames.ends_with("data: [DONE]\n\n"));
    let events = trace.events();
    let ids: std::collections::BTreeSet<String> = events.iter().map(|e| text_of(e, "id")).collect();
    assert_eq!(ids.len(), 1, "one reply has one id");
    let mut usage = vec![];
    for event in &events {
        if list(event, "choices").is_empty() {
            usage.push(event.get("usage").unwrap().clone());
            continue;
        }
        assert!(usage.is_empty(), "the usage is last");
        let [choice] = list(event, "choices") else { panic!("{event:?}") };
        let one = &mut joined[int(choice, "index") as usize];
        assert!(one.reasons.is_empty(), "a delta after the finish of its choice");
        let delta = if chat { choice.get("delta").unwrap() } else { choice };
        one.text += &text_of(delta, if chat { "content" } else { "text" });
        one.reasoning += &text_of(delta, "reasoning_content");
        one.calls += list(delta, "tool_calls").iter().filter(|c| c.get("id").is_some()).count();
        one.reasons.extend(Some(text_of(choice, "finish_reason")).filter(|r| !r.is_empty()));
    }
    assert!(usage.len() <= 1);
    (joined, usage.pop())
}

#[test]
fn each_choice_has_its_own_text_reason_and_place() {
    let expected = [("alpha one", "stop"), ("beta", "length"), ("gamma two three", "stop"), ("delta", "stop")];
    for (path, stream) in [(CHAT, false), (CHAT, true), (TEXT, false), (TEXT, true)] {
        for n in [1usize, 2, 4] {
            let tail = format!(r#","n":{n},"seed":3,"stream":{stream},"stream_options":{{"include_usage":true}}"#);
            let tail = if stream { tail } else { format!(r#","n":{n},"seed":3"#) };
            let body = if path == CHAT { chat(&tail) } else { json(&format!(r#"{{"prompt":"Go"{tail}}}"#)) };
            let seen = Submissions::default();
            let trace = serve_jobs(path, &body, ServiceOptions::default(), engine(&four_turns()[..n], 4, &seen));
            assert_eq!(trace.status, [200], "{:?}", trace.writes);
            let (joined, usage) = read(path, stream, n, &trace);
            for (one, (text, reason)) in joined.iter().zip(expected) {
                assert_eq!((one.text.as_str(), one.reasons.as_slice()), (text, &[reason.to_string()][..]));
            }
            let usage = usage.unwrap();
            let tokens = [2, 1, 3, 1][..n].iter().sum::<i64>();
            assert_eq!(int(&usage, "prompt_tokens"), 1, "the prompt counts one time");
            assert_eq!((int(&usage, "completion_tokens"), int(&usage, "total_tokens")), (tokens, tokens + 1));
            let seen = seen.lock().unwrap();
            assert_eq!(seen.iter().map(|s| s.request.seed).collect::<Vec<_>>(), [3, 4, 5, 6][..n]);
            assert!(seen.iter().all(|s| s.text == PROMPT && s.request.choice_seeds.is_empty()));
        }
    }
}

#[test]
fn a_stream_without_usage_has_no_usage_chunk() {
    let trace = serve_jobs(
        CHAT,
        &chat(r#","n":2,"stream":true"#),
        ServiceOptions::default(),
        engine(&four_turns()[..2], 2, &Submissions::default()),
    );
    let (joined, usage) = read(CHAT, true, 2, &trace);
    assert_eq!((joined[0].text.as_str(), joined[1].text.as_str()), ("alpha one", "beta"));
    assert!(usage.is_none());
}

#[test]
fn an_explicit_n_of_one_sends_the_same_bytes() {
    let clean = |trace: &Trace| {
        let mut text = trace.writes.concat();
        for (mark, end) in [(r#""id": ""#, '"'), (r#""created": "#, ',')] {
            while let Some(at) = text.find(mark) {
                let from = at + mark.len();
                let to = from + text[from..].find(end).unwrap();
                text.replace_range(at..to, "");
            }
        }
        text
    };
    for stream in [false, true] {
        let send = |n: &str| {
            let body = chat(&format!(r#"{n},"seed":9,"stream":{stream}"#));
            clean(&serve_jobs(
                CHAT,
                &body,
                ServiceOptions::default(),
                engine(&four_turns()[..1], 4, &Default::default()),
            ))
        };
        assert_eq!(send(""), send(r#","n":1"#));
        assert_eq!(send(""), send(r#","n":null"#));
    }
}

#[test]
fn seeds_follow_the_supplied_seed_or_are_independent() {
    let seeds = |extra: &str| {
        let seen = Submissions::default();
        let body = chat(&format!(r#","n":4{extra}"#));
        let trace = serve_jobs(CHAT, &body, ServiceOptions::default(), engine(&four_turns(), 4, &seen));
        let reply = json(&trace.writes.concat());
        let sent: Vec<u64> = seen.lock().unwrap().iter().map(|s| s.request.seed).collect();
        let named: Vec<String> =
            list(&reply, "choices").iter().map(|c| pyjson::dumps(c.get("seed").unwrap())).collect();
        assert_eq!(named, sent.iter().map(u64::to_string).collect::<Vec<_>>(), "each choice names its seed");
        sent
    };
    assert_eq!(seeds(r#","seed":18446744073709551614"#), [u64::MAX - 1, u64::MAX, 0, 1]);
    assert_eq!(seeds(r#","seed":0,"temperature":0"#), [0, 1, 2, 3]);
    let free = seeds("");
    for (i, a) in free.iter().enumerate() {
        for b in &free[i + 1..] {
            assert!(a.wrapping_sub(*b) > 16 && b.wrapping_sub(*a) > 16, "{free:?}");
        }
    }
}

#[test]
fn a_bad_n_is_a_400_that_names_the_applicable_limit() {
    for (streams, bad, high) in [
        (1, "2", 1),
        (4, "0", 4),
        (4, "-1", 4),
        (4, "5", 4),
        (4, "1.5", 4),
        (4, "2.0", 4),
        (4, r#""2""#, 4),
        (4, "true", 4),
        (32, "17", 16),
        (32, "18446744073709551616", 16),
    ] {
        for path in [CHAT, TEXT] {
            let tail = format!(r#","n":{bad}"#);
            let body = if path == CHAT { chat(&tail) } else { json(&format!(r#"{{"prompt":"Go"{tail}}}"#)) };
            let seen = Submissions::default();
            let trace = serve_jobs(path, &body, ServiceOptions::default(), engine(&[], streams, &seen));
            assert_eq!(trace.status, [400], "{streams} {bad}");
            let reply = json(&trace.writes.concat());
            let error = reply.get("error").unwrap();
            assert_eq!(text_of(error, "param"), "n");
            let message = text_of(error, "message");
            assert!(message.starts_with(&format!("n must be an integer in [1,{high}].")), "{message}");
            if high == crate::api::MAX_CHOICES {
                assert!(!message.contains("--streams"), "{message}");
            } else {
                assert!(message.contains(&format!("--streams {streams}")), "{message}");
            }
            assert!(seen.lock().unwrap().is_empty());
        }
    }
}

#[test]
fn a_tool_call_retry_belongs_to_its_choice() {
    let tools = r#","tools":[{"type":"function","function":{"name":"read","parameters":
        {"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]"#;
    let bad = ["</think>", "\n\n", "<tool_call>\n<function=read>\n", "DAMAGED\n", "</function>\n</tool_call>"];
    let good =
        ["<tool_call>\n<function=read>\n", "<parameter=path>\na.py\n</parameter>\n</function>\n", "</tool_call>"];
    for stream in [false, true] {
        let turns = [turn(&["</think>", "Plain."], "stop"), turn(&bad, "stop"), turn(&good, "stop")];
        let seen = Submissions::default();
        let mut jobs = Jobs::new("qwen4", &turns, &[], true, seen.clone());
        jobs.streams = 2;
        let usage = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = chat(&format!(
            r#"{tools},"n":2,"seed":40,"enable_thinking":true,"max_tokens":4096,"stream":{stream}{usage}"#
        ));
        let opt = ServiceOptions { tool_call_retry: true, ..Default::default() };
        let trace = serve_jobs(CHAT, &body, opt, jobs);
        assert_eq!(trace.status, [200], "{:?}", trace.writes);
        let (joined, usage) = read(CHAT, stream, 2, &trace);
        assert_eq!((joined[0].text.as_str(), joined[0].calls), ("Plain.", 0), "{:?}", trace.writes);
        assert_eq!((joined[1].calls, joined[1].reasons.as_slice()), (1, &["tool_calls".to_string()][..]));
        let usage = usage.unwrap();
        let details = usage.get("completion_tokens_details").unwrap();
        assert!(matches!(details.get("tool_call_retried"), Some(Value::Bool(true))), "{usage:?}");
        let seen = seen.lock().unwrap();
        assert_eq!(seen.iter().map(|s| s.request.seed).collect::<Vec<_>>(), [40, 41, 41]);
        assert!(seen[2].request.constraint.is_some());
    }
}

#[test]
fn each_thought_closes_on_its_own() {
    const CLOSE: [&str; 3] = ["\n\nTime ", "is up.", "[/THINK]"];
    let long = turn(&["[THINK]", "a ", "b ", "c ", "d "], "stop");
    let short = turn(&["[THINK]", "x", "[/THINK]", "Fast.", ""], "stop");
    for stream in [false, true] {
        let seen = Submissions::default();
        let turns = [long.clone(), short.clone(), turn(&["Done.", ""], "stop")];
        let mut jobs = Jobs::new("nemochonk", &turns, &CLOSE, false, seen.clone());
        jobs.streams = 2;
        let usage = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = chat(&format!(r#","n":2,"seed":7,"max_tokens":12,"enable_thinking":true,"stream":{stream}{usage}"#));
        let opt = ServiceOptions { thinking_answer_room: Some(8), ..Default::default() };
        let trace = serve_jobs(CHAT, &body, opt, jobs);
        assert_eq!(trace.status, [200], "{:?}", trace.writes);
        let (joined, usage) = read(CHAT, stream, 2, &trace);
        assert_eq!((joined[0].reasoning.as_str(), joined[0].text.as_str()), ("a b c \n\nTime is up.", "Done."));
        assert_eq!((joined[1].reasoning.as_str(), joined[1].text.as_str()), ("x", "Fast."));
        let usage = usage.unwrap();
        let details = usage.get("completion_tokens_details").unwrap();
        assert_eq!((int(details, "reasoning_closed_at"), int(details, "reasoning_tokens")), (4, 5 + 1));
        assert_eq!(int(&usage, "completion_tokens"), 9 + 5);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.iter().map(|s| s.request.seed).collect::<Vec<_>>(), [7, 8, 7]);
    }
}

#[test]
fn a_failed_choice_ends_the_reply_with_one_error() {
    for stream in [false, true] {
        let seen = Submissions::default();
        let turns = [turn(&["alpha"], "stop"), Turn::Broken(vec!["beta".into()])];
        let body = chat(&format!(r#","n":2,"stream":{stream}"#));
        let trace = serve_jobs(CHAT, &body, ServiceOptions::default(), engine(&turns, 2, &seen));
        let frames = trace.writes.concat();
        assert_eq!(frames.matches("constraint_replay").count(), 1, "{frames}");
        if stream {
            assert_eq!(trace.status, [200]);
            assert!(frames.ends_with("data: [DONE]\n\n"));
        } else {
            assert_eq!(trace.status, [503]);
        }
    }
}

#[test]
fn a_refused_choice_refuses_the_request() {
    for stream in [false, true] {
        let turns = [turn(&["alpha"], "stop"), Turn::Refused(429)];
        let body = chat(&format!(r#","n":2,"stream":{stream}"#));
        let trace = serve_jobs(CHAT, &body, ServiceOptions::default(), engine(&turns, 2, &Default::default()));
        assert_eq!(trace.status, [429]);
    }
}

/// A job that the test feeds.
#[derive(Default)]
struct Live {
    events: Mutex<VecDeque<Value>>,
    ready: Condvar,
    cancelled: AtomicBool,
    prompt: AtomicUsize,
    /// A token for each poll, without an end.
    endless: bool,
}

impl Live {
    fn push(&self, event: Value) {
        self.events.lock().unwrap().push_back(event);
        self.ready.notify_all();
    }
    fn token(&self, id: i64) {
        self.push(Value::Dict(dict! {"event" => "token", "id" => id}));
    }
    fn done(&self, tokens: i64) {
        self.push(Value::Dict(dict! {"event" => "done", "finish_reason" => "stop",
        "prompt_tokens" => self.prompt.load(Ordering::SeqCst), "completion_tokens" => tokens}));
    }
}

impl Job for Live {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        if self.endless {
            std::thread::sleep(Duration::from_millis(1));
            return Ok(Some(Value::Dict(dict! {"event" => "token", "id" => 0i64})));
        }
        let events = self.events.lock().unwrap();
        let wait = Duration::from_secs_f64(timeout);
        let (mut events, _) = self.ready.wait_timeout_while(events, wait, |e| e.is_empty()).unwrap();
        Ok(events.pop_front())
    }
    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

/// An engine and a client that the test controls.
struct Stage {
    jobs: Vec<Arc<Live>>,
    next: AtomicUsize,
    gone: AtomicBool,
    broken: AtomicBool,
    record: Arc<Recorder>,
}

struct StageRef(Arc<Stage>);

impl Backend for StageRef {
    fn submit(&self, ids: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        let job = self.0.jobs[self.0.next.load(Ordering::SeqCst)].clone();
        job.prompt.store(ids.len(), Ordering::SeqCst);
        self.0.next.fetch_add(1, Ordering::SeqCst);
        Ok(job)
    }
    fn constraint_ready(&self) -> bool {
        true
    }
    fn choice_slots(&self) -> i64 {
        8
    }
}

struct StageConn(MemoryConn, Arc<Stage>);

impl Conn for StageConn {
    fn send_response(&mut self, code: u16) {
        self.0.send_response(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        self.0.send_header(name, value);
    }
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        if self.1.broken.load(Ordering::SeqCst) {
            return Err(Fail::Gone("BrokenPipeError"));
        }
        self.0.write(bytes)
    }
    fn client_gone(&mut self) -> bool {
        self.1.gone.load(Ordering::SeqCst)
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        self.0.read_body(n)
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, text: &str) {
        self.0.log(text);
    }
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// One request on its own thread. act controls the jobs and the client while it runs.
fn staged(n: usize, stream: bool, endless: bool, act: impl FnOnce(&Stage)) -> (Arc<Stage>, Trace, Duration) {
    staged_with("", n, stream, endless, act)
}

fn staged_with(
    extra: &str,
    n: usize,
    stream: bool,
    endless: bool,
    act: impl FnOnce(&Stage),
) -> (Arc<Stage>, Trace, Duration) {
    let record = Arc::new(Recorder::default());
    let live = || Arc::new(Live { endless, ..Default::default() });
    let stage = Arc::new(Stage {
        jobs: (0..n).map(|_| live()).collect(),
        next: AtomicUsize::new(0),
        gone: AtomicBool::new(false),
        broken: AtomicBool::new(false),
        record: record.clone(),
    });
    let started = std::thread::scope(|scope| {
        let handler = scope.spawn(|| {
            let words = Script {
                record: record.clone(),
                pieces: ["a", "b", "c", "d"].map(String::from).to_vec(),
                family: "qwen4",
                empty_polls: 0,
                mask: 0,
            };
            let backend = Arc::new(StageRef(stage.clone()));
            let service = Service::new(backend, Arc::new(words), Default::default(), None, None, record.clone());
            let raw =
                pyjson::dumps(&chat(&format!(r#","n":{n},"max_tokens":100000,"stream":{stream}{extra}"#))).into_bytes();
            let headers = Headers::new(vec![
                ("Content-Type".into(), "application/json".into()),
                ("Content-Length".into(), raw.len().to_string()),
            ]);
            let incoming = Incoming { command: "POST".into(), path: CHAT.into(), headers: Some(headers) };
            let wire = Wire {
                conn: Box::new(StageConn(MemoryConn { record: record.clone(), body: raw }, stage.clone())),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: record.clone(),
                canary: false,
            };
            Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        });
        let test = std::panic::AssertUnwindSafe(|| {
            until(|| stage.next.load(Ordering::SeqCst) == n);
            act(&stage);
        });
        let failed = std::panic::catch_unwind(test).err();
        let started = Instant::now();
        if failed.is_some() {
            stage.gone.store(true, Ordering::SeqCst); // The scope waits for the handler.
        }
        handler.join().unwrap();
        if let Some(panic) = failed {
            std::panic::resume_unwind(panic);
        }
        started.elapsed()
    });
    let trace = std::mem::take(&mut *record.0.lock().unwrap());
    (stage, trace, started)
}

fn until(ready: impl Fn() -> bool) {
    let limit = Instant::now() + Duration::from_secs(20);
    while !ready() {
        assert!(Instant::now() < limit, "the state did not come");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn frames(stage: &Stage, part: &str) -> usize {
    stage.record.0.lock().unwrap().writes.iter().filter(|w| w.contains(part)).count()
}

#[test]
fn a_slow_choice_does_not_hold_the_others() {
    let (_, trace, _) = staged(3, true, false, |stage| {
        // Choice 0 is silent until the others are complete at the client.
        stage.jobs[2].token(2);
        until(|| frames(stage, r#""content": "c""#) == 1);
        stage.jobs[1].token(1);
        stage.jobs[1].done(1);
        until(|| frames(stage, r#""finish_reason": "stop""#) == 1);
        stage.jobs[2].done(1);
        until(|| frames(stage, r#""finish_reason": "stop""#) == 2);
        assert_eq!(frames(stage, "[DONE]"), 0);
        stage.jobs[0].token(0);
        stage.jobs[0].done(1);
    });
    let (joined, _) = read(CHAT, true, 3, &trace);
    assert_eq!(joined.iter().map(|j| j.text.as_str()).collect::<Vec<_>>(), ["a", "b", "c"]);
}

#[test]
fn a_client_that_leaves_cancels_each_choice() {
    for n in [1, 2, 4] {
        for stream in [false, true] {
            // endless: tokens come faster than the idle poll.
            for endless in [false, true] {
                let (stage, trace, took) = staged(n, stream, endless, |s| s.gone.store(true, Ordering::SeqCst));
                assert!(stage.jobs.iter().all(|job| job.cancelled.load(Ordering::SeqCst)), "{n} {stream} {endless}");
                assert!(took < Duration::from_secs(5), "{n} {stream} {endless}: {took:?}");
                let lines = trace.logs.iter().filter(|l| l.contains("crucible_cancel")).count();
                assert_eq!(lines, 1, "one line for one client: {:?}", trace.logs);
            }
        }
    }
}

/// A continuation or a retry that a choice adds stops with the request, also when it comes after the cancel.
#[test]
fn a_cancelled_request_stops_the_added_jobs() {
    let [early, late] = [Arc::new(Live::default()), Arc::new(Live::default())];
    let group = super::super::choices::Group::default();
    group.add(&(early.clone() as JobRef));
    assert!(!early.cancelled.load(Ordering::SeqCst));
    group.cancel();
    assert!(early.cancelled.load(Ordering::SeqCst));
    group.add(&(late.clone() as JobRef));
    assert!(late.cancelled.load(Ordering::SeqCst));
}

/// A request with a grammar sends its headers with the first token, so the cancel line reads the state at the end.
#[test]
fn the_cancel_line_of_a_constrained_stream_says_streamed() {
    let format = r#","response_format":{"type":"json_object"}"#;
    for n in [1, 2] {
        for sent in [false, true] {
            let (_, trace, _) = staged_with(format, n, true, false, |stage| {
                if sent {
                    stage.jobs[0].token(0);
                    until(|| frames(stage, "data: ") > 0);
                }
                stage.gone.store(true, Ordering::SeqCst);
            });
            let line = trace.logs.iter().find(|l| l.contains("crucible_cancel")).expect("a cancel line");
            assert!(line.contains(&format!(r#""streamed": {sent}"#)), "n={n}: {line}");
        }
    }
}

#[test]
fn a_failed_write_cancels_each_choice() {
    for n in [1, 3] {
        let (stage, ..) = staged(n, true, true, |s| s.broken.store(true, Ordering::SeqCst));
        assert!(stage.jobs.iter().all(|job| job.cancelled.load(Ordering::SeqCst)));
    }
}

#[test]
fn a_failed_choice_cancels_its_siblings() {
    let (stage, trace, took) = staged(3, true, false, |stage| {
        stage.jobs[1].push(Value::Dict(dict! {"event" => "error", "error" => "broken"}));
    });
    assert!(stage.jobs.iter().all(|job| job.cancelled.load(Ordering::SeqCst)));
    assert!(took < Duration::from_secs(5), "{took:?}");
    assert_eq!(trace.events().iter().filter(|e| e.get("error").is_some()).count(), 1);
}
