//! E1 mirror tests of server/tool_tail.py (rust/crucible-server/src/tool_tail.rs). Python original:
//! server/tests/test_tool_replay.py (the unit tests of the module; the HTTP and checkpoint tests run through the
//! parity adapter). extension() and drain() are private in Rust: the tests reach them through extend(). The Python
//! tests use the real tokenizer of a synthetic checkpoint; here a fake tokenizer gives the next prompt's IDs. The
//! expected lines are the Python lines of the same fakes (e1gen/probe_tool_tail.py).
// Fail is large; the crate allows this lint too (src/lib.rs:7).
#![allow(clippy::result_large_err)]
mod e1_common;
use crucible_server::error::ApiError;
use crucible_server::service::ServiceOptions;
use crucible_server::tool_tail::{self, extend, Pending, TailPending};
use crucible_server::Value;
use e1_common::fakes::*;
use e1_common::*;
use std::sync::Arc;
use std::time::{Duration, Instant};

const BODY: &str = r#"{"messages": [{"role": "user", "content": "Edit a.py"}], "max_tokens": 16, "seed": 42}"#;
const MESSAGE: &str = r#"{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "edit", "arguments": "{\"path\": \"a.py\"}"}}]}"#;
const PROMPT: [i64; 3] = [1, 2, 3];
const OUTPUT: [i64; 3] = [4, 5, 6];

fn tokenizer(next: Result<Vec<i64>, &'static str>) -> FakeTokenizer {
    let mut t = FakeTokenizer::new(PROMPT.to_vec());
    t.has = vec!["render_prompt"];
    t.next = next;
    t
}

proptest::proptest! {
    #[test]
    fn shared_agrees_with_scalar_scan(
        n in 0..4097usize, tail in 0..256usize, mismatch in 0..4097usize, invert in proptest::bool::ANY
    ) {
        let left:Vec<i64>=(0..n as i64).collect();
        let mut right:Vec<i64>=(0..(n+tail) as i64).collect();
        if let Some(x) = right.get_mut(mismatch) { *x = i64::MIN; }
        let (a,b) = if invert { (&right,&left) } else { (&left,&right) };
        assert_eq!(crucible_server::tool_tail::shared(a,b),a.iter().zip(b).take_while(|(l,r)| l==r).count());
    }
}

fn request() -> crucible_server::request::Request {
    validate(BODY, "chat", &opts("crucible")).unwrap()
}

/// The emitted lines, after the drain thread wrote its line (it runs on a thread of its own).
fn lines_after(lines: &Lines, count: usize) -> Vec<String> {
    let start = Instant::now();
    while lines.emitted().len() < count && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    lines.emitted()
}

/// server/tests/test_tool_replay.py::test_the_extension_skips_requests_that_it_cannot_help
#[test]
fn tool_replay_the_extension_skips_requests_that_it_cannot_help() {
    let message = j(MESSAGE);
    // A request that the extension can help: extend() submits (Python: extension(...) is not None).
    let (s, _) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Job(QueueJob::new(vec![]))),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    let r = request();
    assert_eq!(r.cache_control, "auto");
    assert!(extend(&s, &r, &PROMPT, &OUTPUT, &message).is_some());
    // images, constraint, bypass, refresh: no job and no line.
    let mut changed = vec![];
    let mut x = request();
    x.images = vec![crucible_server::vision::VisionImage {
        height: 16,
        width: 16,
        rgb: std::sync::Arc::from(vec![0u8; 16 * 16 * 3]),
        digest: String::new(),
        unit: crucible_server::vision::UNIT,
        row_end: false,
        downsample_ratio: 0,
    }];
    changed.push(x);
    let mut x = request();
    x.constraint = Some(j(r#"{"kind": "json_object"}"#));
    changed.push(x);
    for cache in ["bypass", "refresh"] {
        let mut x = request();
        x.cache_control = cache.into();
        changed.push(x);
    }
    for r in &changed {
        let (s, lines) = service(
            FakeBackend::new(Value::Null).with_submit(Submit::Job(QueueJob::new(vec![]))),
            tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
            ServiceOptions::default(),
        );
        assert!(extend(&s, r, &PROMPT, &OUTPUT, &message).is_none());
        assert!(lines.emitted().is_empty());
    }
    let mut no_calls = message.as_dict().unwrap().clone();
    no_calls.insert("tool_calls".into(), Value::Null);
    let (s, _) =
        service(FakeBackend::new(Value::Null), tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])), ServiceOptions::default());
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &Value::Dict(no_calls)).is_none());
    // The refused job: one line of counts, and no running extension.
    let refusal = ApiError::status("The batch request queue is full. Try again later.", 503);
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Refuse(refusal)),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &message).is_none());
    assert_eq!(
        lines.emitted(),
        [
            r#"crucible_tail_extend {"previous_tokens": 6, "prompt_tokens": 6, "shared_tokens": 4, "outcome": "refused", "status": 503}"#
        ]
    );
    assert!(!tool_tail::running(s.tail_extensions.as_ref(), &[1, 2, 3, 4, 9, 10]).unwrap());
}

#[test]
fn routed_tool_tail_skips_background_extension() {
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Job(QueueJob::new(vec![]))),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    let mut routed = request();
    routed.think_moe_top_k = Some(6);
    assert!(extend(&s, &routed, &PROMPT, &OUTPUT, &j(MESSAGE)).is_none());
    assert!(lines.emitted().is_empty());
}

/// The next request's render (tool_tail.next_prompt_ids): the request's messages, then the reply as normalize_message
/// gives it. The Python test reaches it through the real tokenizer; here the fake tokenizer records it.
#[test]
fn tool_replay_the_extension_renders_the_returned_reply() {
    let tok = Arc::new(tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])));
    let (s, _) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Job(QueueJob::new(vec![]))),
        tok.clone(),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &j(MESSAGE)).is_some());
    let seen = tok.seen.lock().unwrap();
    assert_py_eq(
        &Value::List(seen[0].messages.clone()),
        &j(
            r#"[{"role": "user", "content": "Edit a.py", "reasoning_content": ""}, {"role": "assistant", "content": "", "reasoning_content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "edit", "arguments": {"path": "a.py"}}}]}]"#,
        ),
    );
}

/// server/tests/test_tool_replay.py::test_a_fault_in_the_extension_writes_one_count_line[render,submit]
#[test]
fn tool_replay_a_fault_in_the_extension_writes_one_count_line() {
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Fault("RuntimeError")),
        tokenizer(Err("RuntimeError")),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &j(MESSAGE)).is_none());
    assert_eq!(
        lines.emitted(),
        [r#"crucible_tail_extend {"previous_tokens": 6, "outcome": "fault", "error": "RuntimeError"}"#]
    );
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Fault("RuntimeError")),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &j(MESSAGE)).is_none());
    assert_eq!(
        lines.emitted(),
        [
            r#"crucible_tail_extend {"previous_tokens": 6, "prompt_tokens": 6, "shared_tokens": 4, "outcome": "fault", "error": "RuntimeError"}"#
        ]
    );
    assert!(!tool_tail::running(s.tail_extensions.as_ref(), &[1, 2, 3, 4, 9, 10]).unwrap());
}

/// server/tests/test_tool_replay.py::test_the_extension_job_is_a_shape_that_the_engine_keeps_as_a_tail (the job request:
/// greedy, max_tokens 2, no stop, the rope clamp cleared; the engine tail part needs the engine)
#[test]
fn tool_replay_the_extension_job_is_a_shape_that_the_engine_keeps_as_a_tail() {
    let backend = Arc::new(FakeBackend::new(Value::Null).with_submit(Submit::Job(QueueJob::new(vec![]))));
    let (s, _) = service(backend.clone(), tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])), ServiceOptions::default());
    let mut r = request();
    r.temperature = 0.7;
    r.top_p = 0.9;
    r.stop = vec!["x".into()];
    r.stream = true;
    r.rope_clamped_from = 5;
    assert!(extend(&s, &r, &PROMPT, &OUTPUT, &j(MESSAGE)).is_some());
    // Python: [1, 2, 3, 4, 9, 10] 2 0 () False 0 0 {'log_turn': False}, and replace() keeps top_p.
    let submissions = backend.submissions.lock().unwrap();
    let (ids, job, options) = &submissions[0];
    assert_eq!(ids, &[1, 2, 3, 4, 9, 10]);
    assert_eq!(
        (job.max_tokens, job.temperature, job.stop.len(), job.stream, job.top_logprobs, job.rope_clamped_from),
        (2, 0.0, 0, false, 0, 0)
    );
    assert_eq!(job.top_p, 0.9);
    assert_eq!(dumps(&Value::Dict(options.clone())), r#"{"log_turn": false}"#);
}

/// server/tests/test_tool_replay.py::test_the_drain_line_has_counts_only
#[test]
fn tool_replay_the_drain_line_has_counts_only() {
    let done = j(
        r#"{"event": "done", "request_id": 7, "slot_generation": 1, "prompt_tokens": 100, "completion_tokens": 2, "finish_reason": "length", "prefill_seconds": 0.5, "decode_seconds": 0.01, "cache_hit": true, "cached_tokens": 90, "prefill_tokens": 10, "cache_bytes": 0, "restore_seconds": 0.0, "capture_seconds": 0.0, "slot_context": 262144, "cache_class": "session"}"#,
    );
    let job = QueueJob::new(vec![j(r#"{"event": "token", "request_id": 7, "slot_generation": 1, "id": 5}"#), done]);
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Job(job.clone())),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &j(MESSAGE)).is_some());
    let got = lines_after(&lines, 1);
    let fields = j(got[0].strip_prefix("crucible_tail_extend ").unwrap());
    let d = fields.as_dict().unwrap();
    assert_eq!(d.get("outcome").and_then(Value::as_str), Some("done"));
    assert!(matches!(d.get("cached_tokens"), Some(Value::Int(90))));
    assert_eq!(
        d.keys().map(String::as_str).collect::<Vec<_>>(),
        ["previous_tokens", "prompt_tokens", "shared_tokens", "outcome", "cached_tokens", "seconds"]
    );
    let start = Instant::now();
    while !job.is_cancelled() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(job.is_cancelled());
    // The running extension ends with the drain.
    assert!(!tool_tail::running(s.tail_extensions.as_ref(), &[1, 2, 3, 4, 9, 10]).unwrap());
}

/// server/tests/test_tool_replay.py::test_a_next_request_waits_for_the_running_extension (the parts without the
/// timeout argument; Rust wait() always uses WAIT_SECONDS)
#[test]
fn tool_replay_a_next_request_waits_for_the_running_extension() {
    let pending = Arc::new(Pending::default());
    let entry = pending.add(&[1, 2, 3]).unwrap();
    let lines = Lines::default();
    assert!(tool_tail::wait(pending.as_ref(), &[1, 2, 4, 5], &lines, &mut || Ok(())).unwrap().is_none());
    let (p, e) = (pending.clone(), entry.clone());
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        p.finish(&e);
    });
    let start = Instant::now();
    let (_, done) = tool_tail::wait(pending.as_ref(), &[1, 2, 3, 9], &lines, &mut || Ok(())).unwrap().unwrap();
    let took = start.elapsed().as_secs_f64();
    timer.join().unwrap();
    assert!(done && 0.1 < took && took < 4.0);
    assert!(pending.found(&[1, 2, 3, 9]).unwrap().is_empty());
    let line = lines.emitted().pop().unwrap();
    assert!(
        line.starts_with("crucible_tail_wait {\"seconds\": ") && line.ends_with(", \"outcome\": \"done\"}"),
        "{line}"
    );
}

/// server/tests/test_tool_replay.py::test_an_extension_with_no_end_writes_expired (an empty queue: queue.Empty)
#[test]
fn tool_replay_an_extension_with_no_end_writes_expired() {
    let job = QueueJob::new(vec![]);
    let (s, lines) = service(
        FakeBackend::new(Value::Null).with_submit(Submit::Job(job.clone())),
        tokenizer(Ok(vec![1, 2, 3, 4, 9, 10])),
        ServiceOptions::default(),
    );
    assert!(extend(&s, &request(), &PROMPT, &OUTPUT, &j(MESSAGE)).is_some());
    let got = lines_after(&lines, 1);
    let fields = j(got[0].strip_prefix("crucible_tail_extend ").unwrap());
    assert_eq!(fields.get("outcome").and_then(Value::as_str), Some("expired"));
    assert!(fields.get("cached_tokens").is_some_and(Value::is_null));
    let start = Instant::now();
    while !job.is_cancelled() && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(job.is_cancelled());
}

/// server/tests/test_tool_replay.py::test_the_wait_runs_idle_between_polls (the idle part; the timeout=0.05 part has
/// no Rust argument)
#[test]
fn tool_replay_the_wait_runs_idle_between_polls() {
    let pending = Pending::default();
    let entry = pending.add(&[1, 2]).unwrap();
    let lines = Lines::default();
    let mut calls = 0;
    let result = tool_tail::wait(&pending, &[1, 2, 3], &lines, &mut || {
        calls += 1;
        if calls == 3 {
            return Err(crucible_server::error::Fail::Gone("ConnectionResetError"));
        }
        Ok(())
    });
    assert!(matches!(result, Err(crucible_server::error::Fail::Gone("ConnectionResetError"))));
    assert_eq!(calls, 3);
    assert!(lines.emitted().is_empty(), "an exception from idle ends the wait before its line");
    pending.finish(&entry);
}

#[test]
fn inkling_diverging_tool_call_triggers_zero_background_tail_stall() {
    use crucible_server::cli::family::FamilyId;
    use crucible_server::conn::{Conn, Headers};
    use crucible_server::error::Res;
    use crucible_server::handler::{Handler, Incoming};
    use crucible_server::wire::Wire;
    use std::sync::Mutex;

    struct MemoryConn {
        body: Vec<u8>,
        reply: Arc<Mutex<Vec<u8>>>,
    }
    impl Conn for MemoryConn {
        fn send_response(&mut self, status: u16) {
            assert_eq!(status, 200);
        }
        fn send_header(&mut self, _: &str, _: &str) {}
        fn end_headers(&mut self) -> Res<()> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> Res<()> {
            self.reply.lock().unwrap().extend_from_slice(data);
            Ok(())
        }
        fn client_gone(&mut self) -> bool {
            false
        }
        fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
            Ok(self.body.clone())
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

    // Diverging Inkling tool call: prompt + generated IDs [1, 2, 3, 4] diverge from
    // next_prompt_ids [1, 2, 3, 9, 10] after prompt_ids. With FamilyId::Inkling's default
    // extend_tool_tails policy, no background tail-extend job runs and no follow-up wait stalls.
    let call_text = concat!(
        r#"<|message_model|>edit<|content_invoke_tool_json|>"#,
        r#"{"name":"edit","args":{"path":"a.py"}}"#,
        r#"<|end_message|><|content_model_end_sampling|>"#,
    );
    let mut tok = FakeTokenizer::new(PROMPT.to_vec());
    tok.flags = vec!["inkling2"];
    tok.has = vec!["render_prompt"];
    tok.next = Ok(vec![1, 2, 3, 9, 10]);
    tok.text = call_text.to_string();

    let job = QueueJob::new(vec![
        j(r#"{"event": "token", "id": 4}"#),
        j(r#"{"event": "done", "prompt_tokens": 3, "completion_tokens": 1, "finish_reason": "stop"}"#),
    ]);
    let backend = Arc::new(FakeBackend::new(Value::Null).with_submit(Submit::Job(job)));
    let opts = ServiceOptions {
        extend_tool_tails: FamilyId::Inkling.caps().default_extend_tool_tails,
        ..ServiceOptions::default()
    };
    let (s, lines) = service(backend.clone(), tok, opts);

    let body = br#"{"messages":[{"role":"user","content":"Edit a.py"}],"tools":[{"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}],"max_tokens":16,"seed":42}"#.to_vec();
    let req = Incoming {
        command: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), body.len().to_string()),
        ])),
    };
    let reply = Arc::new(Mutex::new(Vec::new()));
    let wire = Wire {
        conn: Box::new(MemoryConn { body, reply: reply.clone() }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: lines.clone(),
        canary: false,
    };
    Handler::new(&s, wire, req).dispatch_raising().unwrap();

    let response = j(std::str::from_utf8(&reply.lock().unwrap()).unwrap());
    let calls = response.get("choices").unwrap().as_list().unwrap()[0]
        .get("message")
        .unwrap()
        .get("tool_calls")
        .unwrap()
        .as_list()
        .unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(backend.submissions.lock().unwrap().len(), 1, "no background tail-extend job may be submitted");
    assert!(!tool_tail::running(s.tail_extensions.as_ref(), &[1, 2, 3, 9, 10]).unwrap());
    assert!(lines.emitted().iter().all(|l| !l.starts_with("crucible_tail_")), "{:?}", lines.emitted());
}
