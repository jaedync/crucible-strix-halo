//! Exercise the HTTP handler, including adapters, without sockets or a model.
use super::*;
use crate::conn::Conn;
use crate::pyval::TEST_MONOTONIC;
use crate::service::{Log, ServiceOptions};
use crate::traits::{Backend, Job, StreamState, Tokenizer};
use crucible_chat::{pyjson, qwen4};
use std::collections::VecDeque;
use std::sync::Mutex;

mod api_contracts;
mod choices;
mod client_history;
mod cut_connection;
mod drifted_calls;
mod guard_torture;
mod held;
mod jobs;
mod lenient_calls;
mod lora;
mod models;
mod muse_vision;
mod native_calls;
mod native_close;
mod pd;
mod prefill_wait;
mod requests;
mod sec_framing_ratelimit;
mod sec_json_body_limit;
mod second_thought;
mod thinking_loop_guard;
mod tool_loop_guard;
mod tool_retry;

/// A piece that is the end-of-turn token.
const EOS: &str = "<|im_end|>";
const CHAT: &str = "/v1/chat/completions";
const CHAT_BODY: &str = r#"{"messages":[{"role":"user","content":"Show a small example."}],"seed":3}"#;
const HINT: &str = r#"{"x-codex-installation-id":"hint-value","session_id":"hint-value",
    "thread_id":"hint-value","x-codex-window-id":"hint-value"}"#;

fn json(s: &str) -> Value {
    pyjson::loads(s).unwrap()
}

#[derive(Default)]
struct Trace {
    status: Vec<u16>,
    adapted: Vec<String>,
    content_type: Vec<String>,
    retry_after: Vec<String>,
    writes: Vec<String>,
    times: Vec<f64>,
    logs: Vec<String>,
    submissions: Vec<(Vec<i64>, String)>,
    /// The next end_headers fails after the status line.
    cut_headers: bool,
    /// The client closed its side.
    left: bool,
}

impl Trace {
    fn events(&self) -> Vec<Value> {
        self.writes
            .iter()
            .flat_map(|s| s.lines())
            .filter_map(|s| s.strip_prefix("data: "))
            .filter(|s| *s != "[DONE]")
            .map(json)
            .collect()
    }
}

#[derive(Default)]
struct Recorder(Mutex<Trace>);

impl Log for Recorder {
    fn emit(&self, line: &str) {
        self.0.lock().unwrap().logs.push(line.into());
    }
    fn stderr(&self, line: &str) {
        self.emit(line);
    }
}

struct MemoryConn {
    record: Arc<Recorder>,
    body: Vec<u8>,
}

impl Conn for MemoryConn {
    fn send_response(&mut self, code: u16) {
        self.record.0.lock().unwrap().status.push(code);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        if name == "X-Crucible-Adapted" {
            self.record.0.lock().unwrap().adapted.push(value.to_string());
        }
        if name.eq_ignore_ascii_case("Content-Type") {
            self.record.0.lock().unwrap().content_type.push(value.to_string());
        }
        if name.eq_ignore_ascii_case("Retry-After") {
            self.record.0.lock().unwrap().retry_after.push(value.to_string());
        }
    }
    fn end_headers(&mut self) -> Res<()> {
        match std::mem::take(&mut self.record.0.lock().unwrap().cut_headers) {
            true => Err(Fail::Gone("TimeoutError")),
            false => Ok(()),
        }
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        let mut trace = self.record.0.lock().unwrap();
        trace.times.push(monotonic());
        trace.writes.push(std::str::from_utf8(bytes).unwrap().into());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.record.0.lock().unwrap().left
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        assert_eq!(n, self.body.len());
        Ok(std::mem::take(&mut self.body))
    }
    fn client_address(&self) -> Option<String> {
        None
    }
    fn log(&self, text: &str) {
        self.record.emit(text);
    }
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

struct Script {
    record: Arc<Recorder>,
    pieces: Vec<String>,
    family: &'static str,
    empty_polls: usize,
    mask: u8,
}

impl Tokenizer for Script {
    fn is_stop(&self, token: i64) -> Res<bool> {
        Ok(self.pieces[token as usize] == EOS)
    }
    fn has(&self, name: &str) -> bool {
        (self.family == "breakpoints" && name == "cache_breakpoint_tokens")
            || (self.family.starts_with("phase_") && matches!(name, "think_end_id" | "tool_start_id" | "tool_end_id"))
    }
    fn think_end_id(&self) -> Value {
        if self.family.starts_with("phase_") {
            Value::Int(99)
        } else {
            Value::Null
        }
    }
    fn tool_start_id(&self) -> Value {
        Value::Int(101)
    }
    fn tool_end_id(&self) -> Value {
        if self.family == "phase_missing" {
            Value::Null
        } else {
            Value::Int(102)
        }
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn encode(&self, req: &Request) -> Res<Vec<i64>> {
        if !req.is_chat() {
            return Ok(vec![1]);
        }
        // A reversible ID per prompt byte makes a change in the rendered prompt observable.
        // The batch fixture counts up from the last prompt ID. Tekken discards text for control IDs.
        let base = if self.family == "nemochonk" { i64::from(crucible_chat::nemochonk::SPECIALS) } else { 0 };
        Ok(self.render_chat(req)?.bytes().map(|byte| base + i64::from(byte)).collect())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, req: &Request) -> Res<String> {
        let tools = req.render_tools.as_deref().unwrap_or(&req.tools);
        let (messages, tools) =
            qwen4::prepare_chat_inputs(&req.messages, &Value::List(tools.clone()), &req.tool_choice).unwrap();
        Ok(qwen4::Qwen4ChatEncoder::default().render_string(&messages, &tools, &Default::default()).unwrap())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.pieces[token as usize].clone())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&i| self.pieces[i as usize].as_str()).collect())
    }
}

struct Events(Mutex<VecDeque<Value>>);
impl Job for Events {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let event = self.0.lock().unwrap().pop_front().expect("unexpected poll");
        if let Some(now) = TEST_MONOTONIC.get() {
            assert_eq!(timeout, 0.25);
            // Use integer ticks at 60 Hz so 250 ms polls and 15 pieces/s cannot accumulate rounding error.
            let ticks = (now * 60.0).round() + if event.is_null() { 15.0 } else { 4.0 };
            TEST_MONOTONIC.set(Some(ticks / 60.0));
        }
        Ok((!event.is_null()).then_some(event))
    }
    fn cancel(&self) {}
}

impl Backend for Script {
    fn model_vocab(&self) -> Res<i64> {
        Ok(if self.family == "small_vocab" { 129_280 } else { crate::traits::LEGACY_VOCAB })
    }
    fn constraint_ready(&self) -> bool {
        self.family == "structured"
    }
    fn ablate_request(&self) -> bool {
        self.mask & 1 != 0
    }
    fn loop_request(&self) -> bool {
        self.mask & 2 != 0
    }
    fn loop_max_passes(&self) -> i64 {
        4
    }
    fn sampling_limits(&self) -> crate::traits::SamplingLimits {
        crate::traits::SamplingLimits {
            arch: (self.mask & 4 != 0).then(|| "synthetic_matrix".into()),
            tool_sampling: true,
            tool_sampling_multi: false,
            think_moe_top_k_max: 16,
        }
    }
    fn output_sampling_ready(&self) -> bool {
        self.family.starts_with("phase_")
    }
    fn disk_progress_at(&self) -> f64 {
        match self.family {
            "slow_disk" => monotonic(),
            _ => 0.0,
        }
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        if self.family.starts_with("phase_") {
            use crate::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
            let mut config = EngineConfig::default();
            let ready = if self.family == "phase_old" {
                json(r#"{"event":"ready","context":32768,"output_sampling":1}"#)
            } else {
                json(
                    r#"{"event":"ready","context":32768,"output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":16}"#,
                )
            };
            validate_ready_base(&mut config, &ready)?;
            config.ablate_request = self.ablate_request();
            config.loop_request = self.loop_request();
            config.loop_max_passes = self.loop_max_passes();
            let shared = Shared::new(
                config,
                Arc::new(crate::sched::clock::SystemClock),
                Arc::new(crate::sched::lines::CaptureSink::default()),
            );
            build_job(&shared, ids, request, &SubmitOptions::from_dict(options))?;
        }
        let record = Value::Dict(dict! {"request" => request.to_value(), "options" => options.clone()});
        self.record.0.lock().unwrap().submissions.push((ids.to_vec(), pyjson::dumps(&record)));
        let mut events = VecDeque::from(vec![Value::Null; self.empty_polls]);
        events.extend((0..self.pieces.len()).map(|i| Value::Dict(dict! {"event" => "token", "id" => i})));
        let capped = self.constraint_ready() && self.pieces.len() as i64 == request.max_tokens;
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => if capped { "length" } else { "stop" },
        "prompt_tokens" => ids.len(), "completion_tokens" => self.pieces.len()}));
        if self.family == "slow_disk" {
            // The reply has begun: the empty polls come after its first token.
            events.swap(0, self.empty_polls);
        }
        Ok(Arc::new(Events(Mutex::new(events))))
    }
}

fn post(path: &str, body: &Value, lenient: bool, pieces: &[&str]) -> Trace {
    run(path, body, lenient, pieces, "qwen4", 0)
}

fn run(path: &str, body: &Value, lenient: bool, pieces: &[&str], family: &'static str, empty_polls: usize) -> Trace {
    exchange(path, body, lenient, pieces, family, empty_polls, 0)
}

fn exchange(
    path: &str,
    body: &Value,
    lenient: bool,
    pieces: &[&str],
    family: &'static str,
    empty_polls: usize,
    mask: u8,
) -> Trace {
    let pieces = pieces.iter().map(|s| s.to_string()).collect();
    serve(path, body, lenient, |record| Script { record, pieces, family, empty_polls, mask })
}

/// One request against an engine that is also the tokenizer.
fn serve<E: Tokenizer + Backend + 'static>(
    path: &str,
    body: &Value,
    lenient: bool,
    make: impl FnOnce(Arc<Recorder>) -> E,
) -> Trace {
    serve_with(path, body, ServiceOptions { lenient_fields: lenient, ..Default::default() }, make)
}

fn serve_with<E: Tokenizer + Backend + 'static>(
    path: &str,
    body: &Value,
    opt: ServiceOptions,
    make: impl FnOnce(Arc<Recorder>) -> E,
) -> Trace {
    let record = Arc::new(Recorder::default());
    let engine = Arc::new(make(record.clone()));
    serve_pair(path, body, opt, record, engine.clone(), engine)
}

fn serve_pair(
    path: &str,
    body: &Value,
    opt: ServiceOptions,
    record: Arc<Recorder>,
    backend: Arc<dyn Backend>,
    tokenizer: Arc<dyn Tokenizer>,
) -> Trace {
    {
        let service = Service::new(backend, tokenizer, opt, None, None, record.clone());
        dispatch(&service, &record, path, body);
    }
    Arc::into_inner(record).unwrap().0.into_inner().unwrap()
}

fn dispatch(service: &Service, record: &Arc<Recorder>, path: &str, body: &Value) {
    let raw = pyjson::dumps(body).into_bytes();
    let incoming = Incoming {
        command: if body.is_null() { "GET" } else { "POST" }.into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), raw.len().to_string()),
        ])),
    };
    let wire = Wire {
        conn: Box::new(MemoryConn { record: record.clone(), body: raw }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: record.clone(),
        canary: false,
    };
    Handler::new(service, wire, incoming).dispatch_raising().unwrap();
}

#[test]
fn r1_dct3_guard_marks_replaced_end_of_turn_tokens_as_forced() {
    use crate::draft_capture::{spool_header, DraftCapture};
    use jobs::{turn, Jobs};
    use std::os::unix::fs::DirBuilderExt;
    let dir = std::env::temp_dir().join(format!("crucible-guard-dct3-{}", std::process::id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let cap = Arc::new(DraftCapture::with_clock(dir.clone(), "tokens", 4096, false, Arc::new(|| 0.0)).unwrap());
    let record = Arc::new(Recorder::default());
    let turns = [turn(&["Plan.", EOS], "stop"), turn(&["</think>", "OK", EOS], "stop")];
    let jobs = Arc::new(Jobs::new("qwen4", &turns, &[], false, Default::default()).with_think_end("</think>"));
    let service = Service::new(jobs.clone(), jobs, ServiceOptions::default(), None, Some(cap.clone()), record.clone());
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"enable_thinking":true,"max_tokens":100}"#);
    dispatch(&service, &record, CHAT, &body);
    cap.close().unwrap();
    let data = std::fs::read(dir.join("draft-tokens-1970-01-01.bin")).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    let trace = record.0.lock().unwrap();
    assert_eq!(trace.status, [200]);
    let reply = json(&trace.writes.concat());
    let details = reply.get("usage").unwrap().get("completion_tokens_details").unwrap();
    assert!(matches!(details.get("end_of_turn_kept"), Some(Value::Int(1))));
    assert_ne!(data[spool_header().len() + 22] & (1 << 3), 0);
}

#[test]
fn dct3_handler_records_engine_vocabulary_and_final_reason_for_stream_and_choices() {
    use crate::draft_capture::{canary::canary_bytes, DraftCapture};
    use jobs::{turn, Jobs};
    use std::os::unix::fs::DirBuilderExt;
    let dir = std::env::temp_dir().join(format!("crucible-handler-dct3-{}", std::process::id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
    let cap = Arc::new(DraftCapture::with_clock(dir.clone(), "tokens", 4096, false, Arc::new(|| 0.0)).unwrap());
    let record = Arc::new(Recorder::default());
    let engine = Arc::new(Script {
        record: record.clone(),
        pieces: vec!["out".into()],
        family: "small_vocab",
        empty_polls: 0,
        mask: 0,
    });
    let service = Service::new(engine.clone(), engine, ServiceOptions::default(), None, Some(cap.clone()), record.clone());
    dispatch(&service, &record, "/v1/completions", &json(r#"{"prompt":"a","stream":true,"spec":0}"#));
    let spool = dir.join("draft-tokens-1970-01-01.bin");
    let data = std::fs::read(&spool).unwrap();
    let body = &data[4 + canary_bytes().len()..];
    assert_eq!(body.len(), 56 + 2 * 5);
    assert_ne!(&body[..16], &[0; 16]);
    assert_eq!(&body[16..20], &129_280_u32.to_le_bytes());
    assert_eq!(&body[21..24], &[1, 1, 0]); // stop, streamed
    assert_eq!(&body[64..], &[0, 1]);
    service.capture_turn(false, false, &[1], &[129_280]);
    assert_eq!(std::fs::read(&spool).unwrap(), data);
    cap.close().unwrap();

    let cap = Arc::new(DraftCapture::with_clock(dir.clone(), "tokens", 4096, false, Arc::new(|| 0.0)).unwrap());
    let mut jobs = Jobs::new("qwen4", &[turn(&["a"], "stop"), turn(&["b"], "length")], &[], false, Default::default());
    jobs.streams = 2;
    let jobs = Arc::new(jobs);
    let service = Service::new(jobs.clone(), jobs, ServiceOptions::default(), None, Some(cap.clone()), record.clone());
    dispatch(&service, &record, CHAT, &json(r#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#));
    cap.close().unwrap();
    let all = std::fs::read(&spool).unwrap();
    let records = &all[data.len()..];
    assert_eq!(records.len(), 2 * 66);
    let mut reasons = [records[21], records[66 + 21]];
    reasons.sort();
    assert_eq!(reasons, [1, 2]);
    assert_ne!(&records[..16], &body[..16]);
    assert_eq!(&records[16..20], &248_320_u32.to_le_bytes());
    assert_eq!(record.0.lock().unwrap().status, [200, 200]);
    std::fs::remove_dir_all(dir).unwrap();
}

fn timed(path: &str, body: &Value, pieces: &[&str], empty_polls: usize) -> Trace {
    let previous = TEST_MONOTONIC.replace(Some(0.0));
    let trace = run(path, body, true, pieces, "glm5next", empty_polls);
    TEST_MONOTONIC.set(previous);
    assert_eq!(trace.status, [200]);
    trace
}

fn check_heartbeats(trace: &Trace, expected: usize) {
    let mut last = 0.0;
    let mut count = 0;
    for (&time, frame) in trace.times.iter().zip(&trace.writes) {
        let gap = time - last;
        assert!(gap <= 10.25, "{gap} seconds between SSE writes");
        if frame.starts_with(':') {
            assert_eq!(frame, ": keepalive\n\n");
            assert!(gap >= 10.0);
            count += 1;
        }
        last = time;
    }
    assert_eq!(count, expected);
}

#[test]
fn triggered_suffix_http_contract() {
    let format = r#"{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}"#;
    for (route, field) in [(CHAT, "response_format"), (RESPONSES_PATH, "text.format")] {
        let request = |spec: &str, stream: bool| {
            if route == CHAT {
                json(&format!(
                    r#"{{"messages":[{{"role":"user","content":"Review"}}],"enable_thinking":true,"stop":"VERD","response_format":{spec},"stream":{stream}}}"#
                ))
            } else {
                json(&format!(
                    r#"{{"input":"Review","reasoning":{{"effort":"high"}},"text":{{"format":{spec}}},"stream":{stream}}}"#
                ))
            }
        };
        for stream in [false, true] {
            let bad = format.replace("PASS", "");
            let trace = run(route, &request(&bad, stream), true, &[], "structured", 0);
            assert_eq!(trace.status, [400]);
            assert!(trace.submissions.is_empty());
            let reply = json(&trace.writes.concat());
            let error = reply.get("error").unwrap();
            assert_eq!(error.get("param").and_then(Value::as_str), Some(field));
            assert!(error.get("message").unwrap().as_str().unwrap().contains("choices"));
            let pieces = ["VERDICT: FAIL", "</think>", "\n\nChecks OK.\nVERD", "ICT: PASS"];
            let trace = run(route, &request(format, stream), false, &pieces, "structured", 0);
            assert_eq!(trace.status, [200], "{:?}", trace.writes);
            assert_eq!(trace.submissions.len(), 1);
            let record = json(&trace.submissions[0].1);
            let constraint = record.get("request").unwrap().get("constraint").unwrap();
            assert_eq!(constraint.get("kind").and_then(Value::as_str), Some("structural_tag"));
            if route == RESPONSES_PATH {
                let reply = if stream {
                    trace.events().last().unwrap().get("response").unwrap().clone()
                } else {
                    json(&trace.writes.concat())
                };
                let echo = reply.get("text").unwrap().get("format").unwrap();
                assert_eq!(pyjson::dumps_compact(echo).unwrap(), format);
                let output = reply.get("output").unwrap().as_list().unwrap();
                let item = output.iter().find(|v| v.get("type").and_then(Value::as_str) == Some("message")).unwrap();
                let text = &item.get("content").unwrap().as_list().unwrap()[0];
                assert_eq!(text.get("text").and_then(Value::as_str), Some("Checks OK.\nVERDICT: PASS"));
            } else if stream {
                let events = trace.events();
                let content: String = events
                    .iter()
                    .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("delta")?.get("content")?.as_str())
                    .collect();
                assert_eq!(content, "Checks OK.\nVERDICT: PASS");
            } else {
                let reply = json(&trace.writes.concat());
                let choice = &reply.get("choices").unwrap().as_list().unwrap()[0];
                let message = choice.get("message").unwrap();
                assert_eq!(message.get("content").and_then(Value::as_str), Some("Checks OK.\nVERDICT: PASS"));
                assert_eq!(message.get("reasoning_content").and_then(Value::as_str), Some("VERDICT: FAIL"));
            }
        }
    }
}

#[test]
fn triggered_suffix_marks_a_token_limit_as_incomplete() {
    let format = json(r#"{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}"#);
    let chat = Value::Dict(dict! {
        "messages" => json(r#"[{"role":"user","content":"Review"}]"#), "max_tokens" => 2,
        "response_format" => format.clone(), "enable_thinking" => false,
    });
    let responses = Value::Dict(dict! {
        "input" => "Review", "max_output_tokens" => 2, "text" => dict! {"format" => format},
    });
    // Even a complete label is not final until the engine has emitted the end-of-turn token.
    for pieces in [["Notes", "\nVERDICT: P"], ["Notes", "\nVERDICT: PASS"]] {
        let send = |path, body| {
            let trace = run(path, body, false, &pieces, "structured", 0);
            assert_eq!(trace.status, [200], "{:?}", trace.writes);
            json(&trace.writes.concat())
        };
        let reply = send(CHAT, &chat);
        let choice = &reply.get("choices").unwrap().as_list().unwrap()[0];
        assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"));
        let reply = send(RESPONSES_PATH, &responses);
        assert_eq!(reply.get("status").and_then(Value::as_str), Some("incomplete"));
    }
}

#[test]
fn chat_passes_only_the_requested_phase_markers_to_the_scheduler() {
    for (controls, keys) in [
        (r#""tool_sampling":{}"#, vec![("think_end_id", 99), ("tool_start_id", 101), ("tool_end_id", 102)]),
        (r#""think_moe_top_k":16"#, vec![("think_end_id", 99)]),
        (r#""output_sampling":{}"#, vec![("think_end_id", 99)]),
        (r#""temperature":0"#, vec![]),
        // A call can end an open thought, so a request with phases and tools needs the tool markers.
        (
            r#""output_sampling":{},"tools":[{"type":"function","function":{"name":"ping"}}]"#,
            vec![("think_end_id", 99), ("tool_start_id", 101), ("tool_end_id", 102)],
        ),
        (
            r#""output_sampling":{},"tool_choice":"none","tools":[{"type":"function","function":{"name":"ping"}}]"#,
            vec![("think_end_id", 99)],
        ),
        (r#""temperature":0,"tools":[{"type":"function","function":{"name":"ping"}}]"#, vec![]),
    ] {
        let body = json(&format!(r#"{{"messages":[{{"role":"user","content":"test"}}],{controls}}}"#));
        let trace = run(CHAT, &body, true, &["OK"], "phase_test", 0);
        assert_eq!(trace.status, [200], "{controls}: {:?}", trace.writes);
        let entry = json(&trace.submissions[0].1);
        let options = entry.get("options").unwrap().as_dict().unwrap();
        assert_eq!(options.len(), keys.len());
        for (key, id) in keys {
            assert!(matches!(options.get(key), Some(Value::Int(actual)) if *actual == id), "{key}");
        }
    }
}

#[test]
fn unsupported_phases_return_http_400_before_stream_headers_or_enqueue() {
    for (family, key, value, hint) in [
        ("phase_old", "tool_sampling", "{}", "does not support"),
        ("phase_old", "think_moe_top_k", "4", "does not support"),
        ("phase_missing", "tool_sampling", "{}", "single-token"),
        ("phase_test", "think_moe_top_k", "17", "[1,16]"),
    ] {
        let body =
            json(&format!(r#"{{"messages":[{{"role":"user","content":"test"}}],"stream":true,"{key}":{value}}}"#));
        let trace = run(CHAT, &body, false, &[], family, 0);
        assert_eq!(trace.status, [400]);
        assert!(trace.submissions.is_empty());
        let response = json(&trace.writes[0]);
        let error = response.get("error").unwrap();
        assert_eq!(error.get("param").and_then(Value::as_str), Some(key));
        assert!(error.get("message").unwrap().as_str().unwrap().contains(hint));
    }
}

#[test]
fn idle_prefill_keeps_only_open_streams_alive() {
    for (path, body) in [(CHAT, json(CHAT_BODY)), (RESPONSES_PATH, json(r#"{"input":"ping"}"#))] {
        let plain = timed(path, &body, &["</think>", "OK"], 96);
        assert_eq!(plain.writes.len(), 1);
        assert!(json(&plain.writes[0]).as_dict().is_some());
        let mut streaming = body.as_dict().unwrap().clone();
        streaming.insert("stream".into(), Value::Bool(true));
        let mut pieces = vec!["</think>"];
        pieces.extend(["OK"; 100]);
        check_heartbeats(&timed(path, &Value::Dict(streaming), &pieces, 96), 2);
    }
}

#[test]
fn a_reply_waits_while_the_engine_reads_a_slow_disk() {
    // 394 s between two tokens, more than next_event_seconds.
    let previous = TEST_MONOTONIC.replace(Some(0.0));
    let trace = run(CHAT, &json(CHAT_BODY), true, &["one", " two"], "slow_disk", 394 * 4);
    TEST_MONOTONIC.set(previous);
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let reply = json(&trace.writes.concat());
    let message = reply.get("choices").unwrap().as_list().unwrap()[0].get("message").unwrap();
    assert_eq!(message.get("content").and_then(Value::as_str), Some("one two"));
}

#[test]
fn a_request_without_events_ends_at_its_deadline() {
    struct Nothing;
    impl Job for Nothing {
        fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
            TEST_MONOTONIC.set(Some(monotonic() + timeout));
            Ok(None)
        }
        fn cancel(&self) {}
    }
    // The seconds that the request waits while the disk makes progress until `until`.
    let waited = |until: f64| {
        let previous = TEST_MONOTONIC.replace(Some(1000.0));
        let progress = Progress { disk_at: &|| monotonic().min(1000.0 + until), prompts: &Vec::new };
        let error = next_event(&Nothing, 360.0, Some(&mut || Ok(())), &progress);
        let seconds = TEST_MONOTONIC.replace(previous).unwrap() - 1000.0;
        assert!(matches!(&error, Err(Fail::Api(e)) if e.status == 503), "{error:?}");
        seconds
    };
    assert_eq!(waited(0.0), 360.0);
    assert_eq!(waited(400.0), 760.0);
    assert_eq!(waited(1e9), 1800.0 + 360.0);
}

#[test]
fn busy_buffered_glm_tool_call_keeps_chat_and_responses_alive() {
    let chat = json(
        r#"{"messages":[{"role":"user","content":"Write"}],"max_tokens":8192,"stream":true,
        "stream_options":{"include_usage":true},"tools":[{"type":"function","function":{"name":"write",
        "parameters":{"type":"object","properties":{"content":{"type":"string"}}}}}]}"#,
    );
    let responses = json(
        r#"{"input":"Write","max_output_tokens":8192,"stream":true,
        "tools":[{"type":"function","name":"write","strict":false,
        "parameters":{"type":"object","properties":{"content":{"type":"string"}}}}]}"#,
    );
    let mut pieces =
        vec!["plan", "</think>", "<tool_call>", "write", "<arg_key>", "content", "</arg_key>", "<arg_value>"];
    pieces.extend(["x"; 5120]);
    pieces.extend(["</arg_value>", "</tool_call>"]);
    for (path, body) in [(CHAT, chat), (RESPONSES_PATH, responses)] {
        let trace = timed(path, &body, &pieces, 0);
        check_heartbeats(&trace, 34);
        let events = trace.events();
        let last = events.last().unwrap();
        let (arguments, count) = if path == CHAT {
            assert_eq!(trace.writes.last().unwrap(), "data: [DONE]\n\n");
            let choices = events.iter().filter_map(|e| e.get("choices")?.as_list()?.first());
            let calls: Vec<_> = choices
                .filter_map(|c| c.get("delta")?.get("tool_calls")?.as_list()?.first()?.get("function"))
                .collect();
            assert_eq!(calls.iter().filter(|c| c.get("name").and_then(Value::as_str) == Some("write")).count(), 1);
            let args = calls.iter().filter_map(|c| c.get("arguments")?.as_str()).collect::<String>();
            (args, last.get("usage").unwrap().get("completion_tokens"))
        } else {
            for (i, e) in events.iter().enumerate() {
                assert!(matches!(e.get("sequence_number"), Some(Value::Int(n)) if *n == i as i64));
            }
            assert_eq!(last.get("type").and_then(Value::as_str), Some("response.completed"));
            let response = last.get("response").unwrap();
            let calls: Vec<_> = response
                .get("output")
                .unwrap()
                .as_list()
                .unwrap()
                .iter()
                .filter(|i| i.get("type").and_then(Value::as_str) == Some("function_call"))
                .collect();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].get("name").and_then(Value::as_str), Some("write"));
            let args = calls[0].get("arguments").and_then(Value::as_str).unwrap();
            (args.to_owned(), response.get("usage").unwrap().get("output_tokens"))
        };
        assert!(matches!(count, Some(Value::Int(n)) if *n == pieces.len() as i64));
        assert_eq!(json(&arguments).get("content").and_then(Value::as_str), Some("x".repeat(5120).as_str()));
    }
}

fn with_hint(body: &Value, hint: Value) -> Value {
    let mut fields = body.as_dict().unwrap().clone();
    fields.insert("client_metadata".into(), hint);
    Value::Dict(fields)
}

fn assert_private(run: &Trace) {
    let mut text = run.writes.concat() + &run.logs.concat();
    for (ids, submission) in &run.submissions {
        text.push_str(submission);
        text.extend(ids.iter().map(|&i| i as u8 as char));
    }
    for marker in ["x-codex-installation-id", "hint-value", "hint-key"] {
        assert!(!text.contains(marker));
    }
}

#[test]
fn codex_namespace_survives_the_template_parser_and_replay() {
    let mut body = json(
        r#"{"input":[{"role":"user","content":"Read a"}],"stream":true,"store":false,"tool_choice":"auto",
        "tools":[{"type":"namespace","name":"files","description":"Use relative paths.","tools":[
            {"type":"function","name":"read","description":"Read a file.","strict":false,
             "parameters":{"type":"object","properties":{"path":{"type":"string"}}}},
            {"type":"function","name":"list","strict":false}]}]}"#,
    );
    let pieces = ["</think>", "<tool_call><function=files__read><parameter=path>a</parameter></function></tool_call>"];
    let trace = post(RESPONSES_PATH, &body, false, &pieces);
    assert_eq!(trace.status, [200]);
    let prompt = |trace: &Trace| trace.submissions[0].0.iter().map(|&id| id as u8 as char).collect::<String>();
    let rendered = prompt(&trace);
    assert_eq!(rendered.matches("Use relative paths.").count(), 1);
    assert!(rendered.contains("Read a file.") && rendered.contains("files__list"));
    let events = trace.events();
    let call = events
        .iter()
        .filter(|event| event.get("type").and_then(Value::as_str) == Some("response.output_item.done"))
        .filter_map(|event| event.get("item"))
        .find(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
        .unwrap();
    assert_eq!(call.get("namespace").and_then(Value::as_str), Some("files"));
    assert_eq!(call.get("name").and_then(Value::as_str), Some("read"));
    let Value::Dict(fields) = &mut body else { unreachable!() };
    let Some(Value::List(input)) = fields.get_mut("input") else { unreachable!() };
    input.push(call.clone());
    input.push(Value::Dict(dict! {
        "type" => "function_call_output",
        "call_id" => call.get("call_id").unwrap().clone(),
        "output" => "File contents.",
    }));
    let replay = post(RESPONSES_PATH, &body, false, &["</think>", "OK"]);
    assert_eq!(replay.status, [200]);
    let rendered = prompt(&replay);
    assert!(rendered.contains("<function=files__read>") && rendered.contains("File contents."));
}

/// Codex CLI 0.179.0 default tools for a custom provider and an unknown model (fallback metadata), captured from
/// \`codex exec\` and the TUI. Descriptions and schemas are reduced; the types, names, order and strict flags are as sent.
const CODEX_0179_TOOLS: &str = r#"[{"type":"function","name":"exec_command","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"function","name":"write_stdin","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"function","name":"list_mcp_resources","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"function","name":"list_mcp_resource_templates","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"function","name":"read_mcp_resource","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"namespace","name":"message_user","description":"Ask the user questions.","tools":[{"type":"function","name":"request_user_input","strict":false,"parameters":{"type":"object","properties":{}}}]},
    {"type":"function","name":"view_image","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"function","name":"list_agent_models","strict":false,"parameters":{"type":"object","properties":{}}},
    {"type":"namespace","name":"multi_agent_v1","description":"Tools for spawning and managing sub-agents.","tools":[{"type":"function","name":"close_agent","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"resume_agent","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"send_input","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"spawn_agent","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"wait_agent","strict":false,"parameters":{"type":"object","properties":{}}}]},
    {"type":"namespace","name":"mcp__codex_tui","description":"Tools in the mcp__codex_tui namespace.","tools":[{"type":"function","name":"create_thread","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"create_worktree","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"fork_thread","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"get_worktree_creation_status","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"list_archived_threads","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"list_threads","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"list_worktrees","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"read_thread","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"send_message_to_thread","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"set_thread_archived","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"set_thread_title","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"wait_threads","strict":false,"parameters":{"type":"object","properties":{}}}]},
    {"type":"namespace","name":"goals","description":"Tools in the goals namespace.","tools":[{"type":"function","name":"create_goal","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"get_goal","strict":false,"parameters":{"type":"object","properties":{}}},{"type":"function","name":"update_goal","strict":false,"parameters":{"type":"object","properties":{}}}]},
    {"type":"web_search","external_web_access":false}]"#;

#[test]
fn codex_0179_default_tools_round_trip_a_namespaced_call() {
    let mut body = json(&format!(
        r#"{{"model":"crucible","input":[{{"type":"message","role":"user","id":"msg_1","content":[{{"type":"input_text","text":"Reply OK."}}]}}],
        "tools":{CODEX_0179_TOOLS},"tool_choice":"auto","parallel_tool_calls":true,"reasoning":{{"summary":"auto"}},
        "store":false,"stream":true,"include":["reasoning.encrypted_content"],"prompt_cache_key":"k"}}"#
    ));
    let pieces = ["</think>", "<tool_call><function=mcp__codex_tui__list_threads></function></tool_call>"];
    let trace = post(RESPONSES_PATH, &body, false, &pieces);
    assert_eq!(trace.status, [200]);
    assert_eq!(trace.adapted, ["responses:cached_web_search_omitted"]);
    let prompt = |trace: &Trace| trace.submissions[0].0.iter().map(|&id| id as u8 as char).collect::<String>();
    let rendered = prompt(&trace);
    for name in ["exec_command", "message_user__request_user_input", "multi_agent_v1__spawn_agent", "goals__get_goal"] {
        assert!(rendered.contains(name), "{name}");
    }
    assert!(!rendered.contains("web_search"));
    let call = trace
        .events()
        .iter()
        .filter(|event| event.get("type").and_then(Value::as_str) == Some("response.output_item.done"))
        .filter_map(|event| event.get("item").cloned())
        .find(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
        .unwrap();
    assert_eq!(call.get("namespace").and_then(Value::as_str), Some("mcp__codex_tui"));
    assert_eq!(call.get("name").and_then(Value::as_str), Some("list_threads"));
    // Codex 0.179.0 sends the call back with its id and status, and the output with an id of its own.
    let Value::Dict(fields) = &mut body else { unreachable!() };
    let Some(Value::List(input)) = fields.get_mut("input") else { unreachable!() };
    input.push(call.clone());
    input.push(Value::Dict(dict! {
        "type" => "function_call_output",
        "id" => "fco_1",
        "call_id" => call.get("call_id").unwrap().clone(),
        "output" => "No threads.",
    }));
    let replay = post(RESPONSES_PATH, &body, false, &["</think>", "OK"]);
    assert_eq!(replay.status, [200]);
    let rendered = prompt(&replay);
    assert!(rendered.contains("<function=mcp__codex_tui__list_threads>") && rendered.contains("No threads."));
}

#[test]
fn codex_cached_search_is_reported_but_not_offered_to_the_model() {
    for stream in [false, true] {
        let body = json(&format!(
            r#"{{"input":"Say OK","stream":{stream},"store":false,"tool_choice":"auto",
            "tools":[{{"type":"namespace","name":"files","tools":[{{"type":"function","name":"read"}}]}},
                     {{"type":"web_search","external_web_access":false}}]}}"#,
        ));
        let run = post(RESPONSES_PATH, &body, false, &["</think>", "OK"]);
        assert_eq!(run.status, [200]);
        assert_eq!(run.adapted, ["responses:cached_web_search_omitted"]);
        assert!(run.logs.iter().any(|s| s.contains("crucible_adapted") && s.contains(&run.adapted[0])));
        let prompt: String = run.submissions[0].0.iter().map(|&id| id as u8 as char).collect();
        assert!(prompt.contains("files__read") && !prompt.contains("web_search"));
        assert!(!run.writes.concat().contains("web_search"));
        if stream {
            assert_eq!(run.events().last().unwrap().get("type").and_then(Value::as_str), Some("response.completed"));
        }
    }
}

#[test]
fn codex_client_metadata_does_not_change_responses_requests() {
    // Reduced Codex 0.177.3 HTTP projection: text, function declaration and completed tool exchange.
    let base = json(
        r#"{"model":"crucible","seed":3,"stream":true,"store":false,"tool_choice":"auto",
        "parallel_tool_calls":false,"reasoning":{"effort":"medium"},"include":["reasoning.encrypted_content"],
        "prompt_cache_key":"sample","input":[{"type":"message","role":"user",
        "content":[{"type":"input_text","text":"Show a small example."}]}]}"#,
    );
    let mut function = base.as_dict().unwrap().clone();
    function.insert(
        "tools".into(),
        json(
            r#"[{"type":"function","name":"write","strict":false,
        "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}]"#,
        ),
    );
    let mut replay = function.clone();
    let Value::List(input) = replay.get_mut("input").unwrap() else { unreachable!() };
    input.push(json(
        r#"{"type":"function_call","name":"write","arguments":"{\"path\":\"sample.txt\"}","call_id":"example"}"#,
    ));
    input.push(json(r#"{"type":"function_call_output","call_id":"example","output":"Example recorded."}"#));
    let answer = ["plan", "</think>", "OK"];
    let call = [
        "plan",
        "</think>",
        "<tool_call><function=write><parameter=path>sample.txt</parameter></function></tool_call>",
    ];
    for (body, pieces) in [(base, &answer), (Value::Dict(function), &call), (Value::Dict(replay), &answer)] {
        for lenient in [true, false] {
            let control = post(RESPONSES_PATH, &body, lenient, pieces);
            assert_eq!(control.status, [200]);
            assert_eq!(control.submissions.len(), 1);
            for hint in [json(HINT), json("{}")] {
                let run = post(RESPONSES_PATH, &with_hint(&body, hint), lenient, pieces);
                assert_eq!(run.status, [200]);
                assert_eq!(run.submissions, control.submissions);
                assert_private(&run);
                let events = run.events();
                assert_eq!(events.last().unwrap().get("type").and_then(Value::as_str), Some("response.completed"));
                assert_eq!(
                    events
                        .iter()
                        .filter(
                            |v| v.get("type").and_then(Value::as_str) == Some("response.function_call_arguments.done")
                        )
                        .count(),
                    usize::from(pieces == &call)
                );
            }
        }
    }
}

#[test]
fn chat_client_metadata_is_a_transport_hint_in_both_modes() {
    for lenient in [true, false] {
        let base = json(CHAT_BODY);
        let control = post(CHAT, &base, lenient, &["OK"]);
        for hint in [json(HINT), json("{}")] {
            let run = post(CHAT, &with_hint(&base, hint), lenient, &["OK"]);
            assert_eq!(run.status, [200]);
            assert_eq!(run.submissions, control.submissions);
            assert!(run.writes.concat().contains("OK"));
            assert_private(&run);
        }
    }
}

#[test]
fn client_metadata_must_be_a_bounded_string_map() {
    let map = |n: usize| Value::Dict((0..n).map(|i| (format!("{i:064}"), Value::str("v".repeat(4096)))).collect());
    for (path, body) in [(CHAT, json(CHAT_BODY)), (RESPONSES_PATH, json(r#"{"input":"ping"}"#))] {
        for lenient in [true, false] {
            let limit = post(path, &with_hint(&body, map(16)), lenient, &["OK"]);
            assert_eq!(limit.status, [200]);
            for invalid in [
                Value::Null,
                json("[]"),
                Value::str("hint-value"),
                json(r#"{"hint-key":1}"#),
                json(r#"{"hint-key":{"k":"hint-value"}}"#),
                map(17),
                Value::Dict(dict! {"k".repeat(65) => "hint-value"}),
                Value::Dict(dict! {"hint-key" => "v".repeat(4097)}),
            ] {
                let run = post(path, &with_hint(&body, invalid), lenient, &["OK"]);
                assert_eq!(run.status, [400]);
                assert!(run.submissions.is_empty());
                assert_private(&run);
                assert_eq!(
                    json(&run.writes[0]).get("error").unwrap().get("param").and_then(Value::as_str),
                    Some("client_metadata")
                );
            }
        }
    }
}

#[test]
fn kv_pool_endpoint_enforces_auth_local_host_and_returns_pooled_and_non_pooled_schema() {
    struct PoolBackend(Option<Dict>);
    impl Backend for PoolBackend {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
        fn kv_pool_snapshot(&self) -> Option<Dict> {
            self.0.clone()
        }
    }
    struct StaticKeyGate(&'static str);
    impl crate::service::KeyGate for StaticKeyGate {
        fn check(&self, headers: &Headers) -> Result<(), ApiError> {
            if headers.get("authorization").map(str::trim) == Some(self.0) {
                Ok(())
            } else {
                Err(ApiError::status("unauthorized", 401))
            }
        }
    }

    let get_pool = |backend: PoolBackend, host: &str, api_key: Option<&'static str>, auth: Option<&str>| -> Trace {
        let record = Arc::new(Recorder::default());
        {
            let script = Arc::new(Script {
                record: record.clone(),
                pieces: vec![],
                family: "qwen4",
                empty_polls: 0,
                mask: 0,
            });
            let opt = ServiceOptions {
                model: "nemochonk-nano-95b-a7b-preview".into(),
                allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
                ..ServiceOptions::default()
            };
            let gate: Option<Arc<dyn crate::service::KeyGate>> =
                api_key.map(|k| Arc::new(StaticKeyGate(k)) as Arc<dyn crate::service::KeyGate>);
            let service = Service::new(Arc::new(backend), script, opt, gate, None, record.clone());
            let mut h = vec![("Host".into(), host.into())];
            if let Some(a) = auth {
                h.push(("Authorization".into(), a.into()));
            }
            let incoming = Incoming {
                command: "GET".into(),
                path: "/v1/crucible/kv-pool".into(),
                headers: Some(Headers::new(h)),
            };
            let wire = Wire {
                conn: Box::new(MemoryConn { record: record.clone(), body: vec![] }),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: record.clone(),
                canary: false,
            };
            Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        }
        Arc::into_inner(record).unwrap().0.into_inner().unwrap()
    };

    // 1. Non-pooled backend returns supported: false.
    let non_pooled = get_pool(PoolBackend(None), "127.0.0.1:8080", None, None);
    assert_eq!(non_pooled.status, [200]);
    let np_json = json(&non_pooled.writes[0]);
    assert_eq!(np_json.get("object").and_then(Value::as_str), Some("crucible.kv_pool"));
    assert!(matches!(np_json.get("schema_version"), Some(Value::Int(1))));
    assert!(matches!(np_json.get("supported"), Some(Value::Bool(false))));

    // 2. Pooled backend returns full schema with model injected and pages_shared preserved.
    let sample = dict! {
        "timestamp_s" => 1797645000.12f64,
        "spill" => dict! {"daily_budget_bytes" => Value::Null, "nvme_throttle_c" => 0i64},
        "stats" => dict! {"idle_shrink_evicted_pages" => 0i64, "pressure_shrink_evicted_pages" => 17i64},
        "pages" => dict! {"page_tokens" => 64i64, "page_bytes" => 412160i64, "total_pages" => 2048i64},
        "segments" => dict! {
            "items" => Value::List(vec![Value::Dict(dict! {
                "id" => 0i64, "state" => "active", "pages_total" => 1024i64,
                "pages_active" => 120i64, "pages_shared" => 32i64, "pages_cold" => 40i64,
                "pages_spilling" => 0i64, "pages_free" => 864i64
            })])
        }
    };
    let pooled = get_pool(
        PoolBackend(Some(sample.clone())),
        "127.0.0.1:8080",
        Some("Bearer secret"),
        Some("Bearer secret"),
    );
    assert_eq!(pooled.status, [200]);
    let p_json = json(&pooled.writes[0]);
    assert_eq!(p_json.get("object").and_then(Value::as_str), Some("crucible.kv_pool"));
    assert!(matches!(p_json.get("schema_version"), Some(Value::Int(1))));
    assert!(matches!(p_json.get("supported"), Some(Value::Bool(true))));
    assert_eq!(p_json.get("model").and_then(Value::as_str), Some("nemochonk-nano-95b-a7b-preview"));
    let seg0 = &p_json.get("segments").unwrap().get("items").unwrap().as_list().unwrap()[0];
    assert!(matches!(seg0.get("pages_shared"), Some(Value::Int(32))));
    let spill = p_json.get("spill").unwrap();
    assert!(matches!(spill.get("daily_budget_bytes"), Some(Value::Null)));
    assert!(matches!(spill.get("nvme_throttle_c"), Some(Value::Int(0))));
    let stats = p_json.get("stats").unwrap();
    assert!(matches!(stats.get("idle_shrink_evicted_pages"), Some(Value::Int(0))));
    assert!(matches!(stats.get("pressure_shrink_evicted_pages"), Some(Value::Int(17))));

    // 3. Missing API key returns 401; non-local Host returns 403!
    let unauth = get_pool(PoolBackend(Some(sample.clone())), "127.0.0.1:8080", Some("Bearer secret"), None);
    assert_eq!(unauth.status, [401]);
    let bad_host = get_pool(PoolBackend(Some(sample)), "evil.example.com:8080", None, None);
    assert_eq!(bad_host.status, [403]);
    // The 1 Hz dashboard poll must not flood the access log.
    assert!(!LOGGED_PATHS.contains(&"/v1/crucible/kv-pool"));
}

#[test]
fn metrics_endpoint_returns_prometheus_text_and_enforces_auth() {
    struct LoadBackend;
    impl Backend for LoadBackend {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
        fn health_load(&self) -> crate::traits::Load {
            crate::traits::Load { active: 3, queued: 1, sessions: Some(8) }
        }
        fn context(&self) -> Value {
            Value::Int(2048)
        }
        fn pending_tokens(&self) -> i64 {
            64
        }
        fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
            crate::metrics_prom::CounterSnapshot {
                requests: 2,
                completion_tokens: 11,
                draft_proposed: 5,
                ..Default::default()
            }
        }
    }
    struct StaticKeyGate(&'static str);
    impl crate::service::KeyGate for StaticKeyGate {
        fn check(&self, headers: &Headers) -> Result<(), ApiError> {
            if headers.get("authorization").map(str::trim) == Some(self.0) {
                Ok(())
            } else {
                Err(ApiError::status("unauthorized", 401))
            }
        }
    }

    let call_metrics = |command: &str, host: &str, api_key: Option<&'static str>, auth: Option<&str>| -> Trace {
        let record = Arc::new(Recorder::default());
        {
            let script =
                Arc::new(Script { record: record.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
            let opt = ServiceOptions {
                model: "nemochonk-nano-95b-a7b-preview".into(),
                allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
                ..ServiceOptions::default()
            };
            let gate: Option<Arc<dyn crate::service::KeyGate>> =
                api_key.map(|k| Arc::new(StaticKeyGate(k)) as Arc<dyn crate::service::KeyGate>);
            let service = Service::new(Arc::new(LoadBackend), script, opt, gate, None, record.clone());
            let mut h = vec![("Host".into(), host.into())];
            if let Some(a) = auth {
                h.push(("Authorization".into(), a.into()));
            }
            let incoming =
                Incoming { command: command.into(), path: "/metrics".into(), headers: Some(Headers::new(h)) };
            let wire = Wire {
                conn: Box::new(MemoryConn { record: record.clone(), body: vec![] }),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: record.clone(),
                canary: false,
            };
            Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        }
        Arc::into_inner(record).unwrap().0.into_inner().unwrap()
    };

    let ok = call_metrics("GET", "127.0.0.1:8080", None, None);
    assert_eq!(ok.status, [200]);
    assert_eq!(ok.content_type, ["text/plain; version=0.0.4; charset=utf-8"]);
    let body = ok.writes.concat();
    assert!(body.contains("crucible_active_requests 3\n"), "{body}");
    assert!(body.contains("crucible_queued_requests 1\n"), "{body}");
    assert!(body.contains("crucible_sessions 8\n"), "{body}");
    assert!(body.contains("crucible_context_tokens 2048\n"), "{body}");
    assert!(body.contains("crucible_admission_pending_tokens 64\n"), "{body}");
    assert!(body.contains("crucible_requests_total 2\n"), "{body}");
    assert!(body.contains("crucible_completion_tokens_total 11\n"), "{body}");
    assert!(body.contains("crucible_draft_proposed_total 5\n"), "{body}");
    let unauth = call_metrics("GET", "127.0.0.1:8080", Some("Bearer secret"), None);
    assert_eq!(unauth.status, [401]);
    let bad_host = call_metrics("GET", "evil.example.com:8080", None, None);
    assert_eq!(bad_host.status, [403]);
    let post = call_metrics("POST", "127.0.0.1:8080", None, None);
    assert_eq!(post.status, [404]);
    assert!(!LOGGED_PATHS.contains(&"/metrics"));
    assert!(QUIET_PATHS.contains(&"/metrics"));
}

#[test]
fn kv_pool_release_requires_auth_local_host_and_a_valid_json_body() {
    struct ReleaseBackend(Arc<std::sync::Mutex<Vec<u32>>>);
    impl Backend for ReleaseBackend {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
        fn kv_pool_release(&self, target_segments: u32) -> Res<Option<Dict>> {
            self.0.lock().unwrap().push(target_segments);
            match target_segments {
                255 => Ok(None),
                254 => Ok(Some(dict! {"supported" => false})),
                n => Ok(Some(
                    dict! {"supported" => true, "target_segments" => i64::from(n), "released_segments" => 28i64},
                )),
            }
        }
    }
    struct Gate;
    impl crate::service::KeyGate for Gate {
        fn check(&self, headers: &Headers) -> Result<(), ApiError> {
            match headers.get("authorization") {
                Some("Bearer secret") => Ok(()),
                _ => Err(ApiError::status("unauthorized", 401)),
            }
        }
    }
    let post = |host: &str, auth: Option<&str>, keyed: bool, content_type: &str, body: &str| -> (Trace, Vec<u32>) {
        let record = Arc::new(Recorder::default());
        let calls = Arc::new(std::sync::Mutex::new(vec![]));
        {
            let script =
                Arc::new(Script { record: record.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
            let opt = ServiceOptions {
                model: "m".into(),
                allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
                ..ServiceOptions::default()
            };
            let gate = keyed.then(|| Arc::new(Gate) as Arc<dyn crate::service::KeyGate>);
            let service =
                Service::new(Arc::new(ReleaseBackend(calls.clone())), script, opt, gate, None, record.clone());
            let mut h = vec![
                ("Host".into(), host.into()),
                ("Content-Type".into(), content_type.into()),
                ("Content-Length".into(), body.len().to_string()),
            ];
            if let Some(a) = auth {
                h.push(("Authorization".into(), a.into()));
            }
            let incoming = Incoming {
                command: "POST".into(),
                path: "/v1/crucible/kv-pool/release".into(),
                headers: Some(Headers::new(h)),
            };
            let wire = Wire {
                conn: Box::new(MemoryConn { record: record.clone(), body: body.as_bytes().to_vec() }),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: record.clone(),
                canary: false,
            };
            Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        }
        let calls = calls.lock().unwrap().clone();
        (Arc::into_inner(record).unwrap().0.into_inner().unwrap(), calls)
    };
    const JSON: &str = "application/json";
    const LOCAL: &str = "127.0.0.1:8080";

    let (run, calls) = post(LOCAL, Some("Bearer secret"), true, JSON, r#"{"target_segments":2}"#);
    assert_eq!((run.status.as_slice(), calls.as_slice()), ([200].as_slice(), [2].as_slice()));
    let reply = json(&run.writes[0]);
    assert_eq!(reply.get("object").and_then(Value::as_str), Some("crucible.kv_pool.release"));
    assert!(matches!(reply.get("supported"), Some(Value::Bool(true))));
    assert!(matches!(reply.get("released_segments"), Some(Value::Int(28))));

    // The default target is the floor of the pool.
    assert_eq!(post(LOCAL, None, false, JSON, "{}").1, [0]);

    // A backend without the operation, and an engine that reports no pool.
    for body in [r#"{"target_segments":255}"#, r#"{"target_segments":254}"#] {
        let (run, _) = post(LOCAL, None, false, JSON, body);
        assert_eq!(run.status, [200]);
        assert!(matches!(json(&run.writes[0]).get("supported"), Some(Value::Bool(false))), "{body}");
    }

    for (host, auth, keyed, content_type, body, status) in [
        (LOCAL, None, true, JSON, "{}", 401),
        ("evil.example.com", None, false, JSON, "{}", 403),
        // A web page can send these two without a CORS preflight.
        (LOCAL, None, false, "text/plain", "{}", 415),
        (LOCAL, None, false, JSON, "", 400),
        (LOCAL, None, false, JSON, "[]", 400),
        (LOCAL, None, false, JSON, r#"{"target_segments":257}"#, 400),
        (LOCAL, None, false, JSON, r#"{"target_segments":-1}"#, 400),
        (LOCAL, None, false, JSON, r#"{"target_segments":true}"#, 400),
        (LOCAL, None, false, JSON, r#"{"target":2}"#, 400),
    ] {
        let (run, calls) = post(host, auth, keyed, content_type, body);
        assert_eq!(run.status, [status], "{host} {content_type} {body}");
        assert!(calls.is_empty());
    }
}

#[test]
fn identity_endpoint_enforces_host_auth_and_logging() {
    struct StaticKeyGate(&'static str);
    impl crate::service::KeyGate for StaticKeyGate {
        fn check(&self, headers: &Headers) -> Result<(), ApiError> {
            if headers.get("authorization").map(str::trim) == Some(self.0) {
                Ok(())
            } else {
                Err(ApiError::status("unauthorized", 401))
            }
        }
    }
    struct DummyBackend;
    impl Backend for DummyBackend {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
    }

    let call = |path: &str, hosts: &[&str], api_key: Option<&'static str>, auth: Option<&str>| -> Trace {
        let record = Arc::new(Recorder::default());
        {
            let script =
                Arc::new(Script { record: record.clone(), pieces: vec![], family: "qwen4", empty_polls: 0, mask: 0 });
            let opt = ServiceOptions {
                model: "qwen4-35b-a3b".into(),
                model_name: "qwen4-35b-a3b".into(),
                allowed_hosts: Some(vec![("127.0.0.1".into(), None)]),
                ..ServiceOptions::default()
            };
            let gate: Option<Arc<dyn crate::service::KeyGate>> =
                api_key.map(|k| Arc::new(StaticKeyGate(k)) as Arc<dyn crate::service::KeyGate>);
            let service = Service::new(Arc::new(DummyBackend), script, opt, gate, None, record.clone());
            let mut h = vec![];
            for host in hosts {
                h.push(("Host".into(), (*host).into()));
            }
            if let Some(a) = auth {
                h.push(("Authorization".into(), a.into()));
            }
            let incoming = Incoming { command: "GET".into(), path: path.into(), headers: Some(Headers::new(h)) };
            let wire = Wire {
                conn: Box::new(MemoryConn { record: record.clone(), body: vec![] }),
                response_started: false,
                close_connection: false,
                last_write: 0.0,
                jobs: vec![],
                client_request_id: None,
                log: record.clone(),
                canary: false,
            };
            Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        }
        Arc::into_inner(record).unwrap().0.into_inner().unwrap()
    };

    assert!(LOGGED_PATHS.contains(&"/v1/identity"));
    assert!(!QUIET_PATHS.contains(&"/v1/identity"));

    let ok = call("/v1/identity", &["127.0.0.1:8790"], Some("Bearer secret"), Some("Bearer secret"));
    assert_eq!(ok.status, [200], "{:?}", ok.writes);
    let body = json(&ok.writes.concat());
    assert_eq!(body.get("object").and_then(Value::as_str), Some("crucible.identity"));
    assert!(matches!(body.get("schema_version"), Some(Value::Int(1))));

    // Missing / wrong API key -> 401; bad or missing Host -> 403; duplicate Host -> 400; invalid digest -> 400.
    assert_eq!(call("/v1/identity", &["127.0.0.1:8790"], Some("Bearer secret"), None).status, [401]);
    assert_eq!(call("/v1/identity", &["127.0.0.1:8790"], Some("Bearer secret"), Some("Bearer wrong")).status, [401]);
    assert_eq!(call("/v1/identity", &["evil.example.com:8790"], None, None).status, [403]);
    assert_eq!(call("/v1/identity", &[], None, None).status, [403]);
    assert_eq!(call("/v1/identity", &["127.0.0.1:8790", "127.0.0.1:8790"], None, None).status, [400]);
    assert_eq!(call("/v1/identity?digest=bogus", &["127.0.0.1:8790"], None, None).status, [400]);
}

#[test]
fn identity_endpoint_returns_engine_weights_triggers_full_digest_and_leaks_no_paths() {
    struct EngineIdBackend;
    impl Backend for EngineIdBackend {
        fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
            unreachable!()
        }
        fn engine_identity(&self) -> Option<crate::traits::EngineIdentity> {
            Some(crate::traits::EngineIdentity {
                arch: "nemochonk".into(),
                vocab: 131072,
                layers: 40,
                hidden: 4096,
                context: 65536,
                streams: 4,
                prefill_rows: Some(2048),
                engine_id: Some("0123456789ab".into()),
                kv_pool_op: true,
                append_op: true,
                constraint_ready: true,
                state_disk: false,
                lora: None,
                load_seconds: Some(2.345),
            })
        }
    }

    let ckpt = std::env::temp_dir().join(format!("crucible-handler-id-secret-ckpt-{}", std::process::id()));
    let cache_file = std::env::temp_dir().join(format!("crucible-handler-id-cache-{}.json", std::process::id()));
    let _ = std::fs::remove_dir_all(&ckpt);
    let _ = std::fs::remove_file(&cache_file);
    std::fs::create_dir_all(&ckpt).unwrap();
    let hdr = br#"{"w":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
    let mut st = Vec::new();
    st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    st.extend_from_slice(hdr);
    st.extend_from_slice(&[1, 2, 3, 4]);
    std::fs::write(ckpt.join("config.json"), br#"{"model_type":"nemochonk"}"#).unwrap();
    std::fs::write(ckpt.join("model.safetensors"), &st).unwrap();

    let record = Arc::new(Recorder::default());
    let script =
        Arc::new(Script { record: record.clone(), pieces: vec![], family: "nemochonk", empty_polls: 0, mask: 0 });
    let opt = ServiceOptions {
        model: "nemochonk-nano-95b-a7b-preview".into(),
        model_name: "nemochonk-nano-95b-a7b-preview".into(),
        allowed_hosts: Some(vec![("secret-proxy.internal".into(), None), ("127.0.0.1".into(), None)]),
        ..ServiceOptions::default()
    };
    let service = Service::new(Arc::new(EngineIdBackend), script, opt, None, None, record.clone());
    let id_state = Arc::new(crate::identity::IdentityState::new_with_options(
        &ckpt,
        Some(cache_file.clone()),
        3.5,
        Value::Dict(dict! {"streams" => 4_i64, "api_key_required" => false}),
        false,
    ));
    service.set_identity(id_state.clone());

    let fetch = |path: &str| -> (u16, String) {
        let rec = Arc::new(Recorder::default());
        let incoming = Incoming {
            command: "GET".into(),
            path: path.into(),
            headers: Some(Headers::new(vec![("Host".into(), "127.0.0.1:8790".into())])),
        };
        let wire = Wire {
            conn: Box::new(MemoryConn { record: rec.clone(), body: vec![] }),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: rec.clone(),
            canary: false,
        };
        Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
        let t = Arc::into_inner(rec).unwrap().0.into_inner().unwrap();
        (t.status[0], t.writes.concat())
    };

    // Initial GET /v1/identity: Tier 1 manifest ready, Tier 2 not_computed, zero secret/path leakage.
    let (status, raw) = fetch("/v1/identity");
    assert_eq!(status, 200);
    assert!(!raw.contains("secret-proxy.internal"), "allowed_hosts leaked: {raw}");
    assert!(!raw.contains(&ckpt.to_string_lossy().to_string()), "checkpoint path leaked: {raw}");
    let body = json(&raw);
    assert_eq!(body.get("object").and_then(Value::as_str), Some("crucible.identity"));
    assert_eq!(body.get("model").and_then(|m| m.get("arch")).and_then(Value::as_str), Some("nemochonk"));
    for key in ["kv_pool", "kv_pool_op"] {
        assert!(matches!(body.get("model").unwrap().get(key), Some(Value::Bool(true))), "{key}");
    }
    assert!(body.get("model").unwrap().get("streams").is_none());
    assert!(body.get("effective_runtime_flags").unwrap().get("streams").is_none());
    assert!(matches!(body.get("model").unwrap().get("context"), Some(Value::Int(65536))));
    assert!(!raw.contains("lora_"));
    let weights = body.get("weights").unwrap();
    assert_eq!(weights.get("format").and_then(Value::as_str), Some("safetensors"));
    assert_eq!(weights.get("sha256_status").and_then(Value::as_str), Some("not_computed"));
    assert!(weights.get("sha256").is_some_and(Value::is_null));

    // Trigger ?digest=full and wait briefly for completion.
    let (status2, _) = fetch("/v1/identity?digest=full");
    assert_eq!(status2, 200);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut final_raw = String::new();
    while std::time::Instant::now() < deadline {
        let (_, r) = fetch("/v1/identity");
        let b = json(&r);
        if b.get("weights").and_then(|w| w.get("sha256_status")).and_then(Value::as_str) == Some("computed") {
            final_raw = r;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(!final_raw.is_empty(), "expected ?digest=full to reach computed status");
    let final_body = json(&final_raw);
    let sha = final_body.get("weights").and_then(|w| w.get("sha256")).and_then(Value::as_str).unwrap();
    assert_eq!(sha.len(), 64);

    id_state.stop();
    let _ = std::fs::remove_dir_all(&ckpt);
    let _ = std::fs::remove_file(&cache_file);
}
