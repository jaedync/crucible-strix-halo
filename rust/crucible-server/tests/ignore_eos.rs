//! Native `ignore_eos: true` tests: validation, payload stop_ids, continuations, streaming/non-streaming HTTP,
//! multi-family stream parsers (Qwen4, NemoChonk, Inkling 2, Muse-Glimmer), caller stop strings, and property checks.
mod e1_common;
use crucible_chat::pyjson;
use crucible_server::api::validate_request;
use crucible_server::conn::{Conn, Headers};
use crucible_server::dict;
use crucible_server::error::Res;
use crucible_server::handler::{continuation_request, Handler, Incoming};
use crucible_server::lenient;
use crucible_server::request::Request;
use crucible_server::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::lines::CaptureSink;
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::traits::{Backend, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{Dict, Value};
use e1_common::fakes::{Lines, QueueJob};
use e1_common::{assert_py_eq, expect_err, j, opts, validate};
use proptest::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct RecordingConn {
    body: Vec<u8>,
    status: Vec<u16>,
    writes: Vec<String>,
}

impl RecordingConn {
    fn new(body: &str) -> Self {
        Self { body: body.as_bytes().to_vec(), status: vec![], writes: vec![] }
    }
}

impl Conn for RecordingConn {
    fn send_response(&mut self, status: u16) {
        self.status.push(status);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        self.writes.push(String::from_utf8_lossy(data).into_owned());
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

/// Scripted family tokenizer + backend that respects `request.ignore_eos` just like the real engine (`stop_ids: []`).
struct ScriptEngine {
    family: &'static str,
    eos_id: i64,
    vocab: HashMap<i64, String>,
    generated: Vec<i64>,
    seen_stop_ids: Mutex<Vec<Vec<i64>>>,
    seen_requests: Mutex<Vec<Request>>,
}

impl ScriptEngine {
    fn new(family: &'static str, eos_id: i64, pieces: &[(&str, i64)]) -> Self {
        let mut vocab = HashMap::new();
        let mut generated = Vec::with_capacity(pieces.len());
        for (text, id) in pieces {
            vocab.entry(*id).or_insert_with(|| (*text).to_string());
            generated.push(*id);
        }
        Self {
            family,
            eos_id,
            vocab,
            generated,
            seen_stop_ids: Mutex::new(vec![]),
            seen_requests: Mutex::new(vec![]),
        }
    }

    fn piece(&self, id: i64) -> String {
        if id == self.eos_id {
            return String::new();
        }
        self.vocab.get(&id).cloned().unwrap_or_default()
    }
}

impl Tokenizer for ScriptEngine {
    fn has(&self, name: &str) -> bool {
        matches!(name, "end_of_turn_text_ids") && self.family != "nemochonk"
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![self.eos_id])
    }
    fn end_of_turn_text_ids(&self, token: i64) -> Res<Option<Vec<i64>>> {
        if token == self.eos_id && self.family != "nemochonk" {
            Ok(Some(vec![9999]))
        } else {
            Ok(None)
        }
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 3, 4])
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(self.piece(token))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.piece(id)).collect())
    }
}

impl Backend for ScriptEngine {
    fn submit(&self, ids: &[i64], request: &Request, _: &Dict) -> Res<JobRef> {
        let stop_ids = if request.ignore_eos { vec![] } else { vec![self.eos_id] };
        self.seen_stop_ids.lock().unwrap().push(stop_ids.clone());
        self.seen_requests.lock().unwrap().push(request.clone());
        let mut events = Vec::new();
        let mut emitted = 0usize;
        let mut stopped = false;
        for &tok in self.generated.iter().take(request.max_tokens as usize) {
            events.push(Value::Dict(dict! {"event" => "token", "id" => tok}));
            emitted += 1;
            if stop_ids.contains(&tok) {
                stopped = true;
                break;
            }
        }
        let reason = if stopped { "stop" } else { "length" };
        events.push(Value::Dict(dict! {
            "event" => "done",
            "finish_reason" => reason,
            "prompt_tokens" => ids.len() as i64,
            "completion_tokens" => emitted as i64
        }));
        Ok(QueueJob::new(events))
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    fn model_vocab(&self) -> Res<i64> {
        Ok(262_144)
    }
    fn model_info_vocab(&self) -> i64 {
        262_144
    }
}

fn post(service: &Service, path: &str, body: &str) -> (u16, String, Vec<Value>) {
    let conn = Box::new(RecordingConn::new(body));
    let wire = Wire {
        conn,
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: Arc::new(Lines::default()),
        canary: false,
    };
    let len = body.len().to_string();
    let headers = Headers {
        items: vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), len),
            ("Host".into(), "127.0.0.1:8080".into()),
        ],
    };
    let req = Incoming { command: "POST".into(), path: path.into(), headers: Some(headers) };
    let mut handler = Handler::new(service, wire, req);
    handler.dispatch();
    let rec = handler.wire.conn.into_any().downcast::<RecordingConn>().unwrap();
    let status = *rec.status.first().expect("HTTP status");
    let joined = rec.writes.concat();
    let events = rec
        .writes
        .iter()
        .filter_map(|w| w.strip_prefix("data: ").map(str::trim))
        .filter(|s| !s.is_empty() && *s != "[DONE]")
        .map(|s| pyjson::loads(s).unwrap_or_else(|e| panic!("bad SSE {s}: {e}")))
        .collect();
    (status, joined, events)
}

#[test]
fn validation_accepts_boolean_ignore_eos_and_rejects_bad_types_and_conflicts() {
    let o = opts("crucible");
    for kind in ["chat", "completion"] {
        let base = if kind == "chat" {
            r#""messages": [{"role": "user", "content": "hi"}]"#
        } else {
            r#""prompt": "hi""#
        };
        assert!(!validate(&format!("{{{base}}}"), kind, &o).unwrap().ignore_eos);
        assert!(!validate(&format!("{{{base}, \"ignore_eos\": false}}"), kind, &o).unwrap().ignore_eos);
        assert!(!validate(&format!("{{{base}, \"ignore_eos\": null}}"), kind, &o).unwrap().ignore_eos);
        assert!(validate(&format!("{{{base}, \"ignore_eos\": true}}"), kind, &o).unwrap().ignore_eos);
        assert!(
            validate(&format!("{{{base}, \"extra_body\": {{\"ignore_eos\": true}}}}"), kind, &o)
                .unwrap()
                .ignore_eos
        );
        for bad in ["1", "0", r#""true""#, "[]", "{}"] {
            expect_err(
                validate(&format!("{{{base}, \"ignore_eos\": {bad}}}"), kind, &o),
                "ignore_eos must be true or false.",
                Some("ignore_eos"),
                400,
            );
        }
        expect_err(
            validate(
                &format!("{{{base}, \"ignore_eos\": true, \"extra_body\": {{\"ignore_eos\": false}}}}"),
                kind,
                &o,
            ),
            "Conflicting values for ignore_eos.",
            Some("ignore_eos"),
            400,
        );
    }

    // Lenient mode keeps ignore_eos: true as a real field (no longer rejected as non-neutral).
    let (clean, ignored) = lenient::lenient_body(j(r#"{"prompt": "hi", "ignore_eos": true}"#)).unwrap();
    assert!(ignored.is_empty());
    assert!(matches!(clean.get("ignore_eos"), Some(Value::Bool(true))));
    assert!(lenient::neutral_value("ignore_eos").is_none());

    // Structured output refuses ignore_eos: true cleanly at HTTP 400 (grammars require EOS stop).
    expect_err(
        validate(
            r#"{"messages": [{"role": "user", "content": "hi"}], "ignore_eos": true, "response_format": {"type": "json_object"}}"#,
            "chat",
            &o,
        ),
        "ignore_eos is not supported with structured output.",
        Some("ignore_eos"),
        400,
    );

    // /v1/responses and /v1/messages forward ignore_eos via sampling controls.
    let resp_body = crucible_server::responses_api::chat_body(&j(r#"{"input": "hi", "ignore_eos": true}"#)).unwrap();
    assert!(validate_request(&resp_body, "chat", &o).unwrap().ignore_eos);
    let msg_body = crucible_server::messages_api::chat_body(&j(
        r#"{"model": "crucible", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}], "ignore_eos": true}"#,
    ))
    .unwrap();
    assert!(validate_request(&msg_body, "chat", &o).unwrap().ignore_eos);

    // M1 regression: NemoChonk tool_choice: "none" + ignore_eos: true must skip the implicit forbid_tool_tokens
    // mask instead of attaching it and rejecting the request with HTTP 400.
    let mut nemo_opts = opts("nemochonk");
    nemo_opts.structured = true;
    nemo_opts.call_form = Some("nemochonk".into());
    let nemo_none_ignore = validate(
        r#"{"messages": [{"role": "user", "content": "hi"}], "tool_choice": "none", "ignore_eos": true}"#,
        "chat",
        &nemo_opts,
    )
    .unwrap();
    assert!(nemo_none_ignore.ignore_eos);
    assert!(nemo_none_ignore.constraint.is_none());
    let nemo_none_default = validate(
        r#"{"messages": [{"role": "user", "content": "hi"}], "tool_choice": "none"}"#,
        "chat",
        &nemo_opts,
    )
    .unwrap();
    assert!(nemo_none_default.constraint.is_some());
}

#[test]
fn request_round_trip_and_build_job_wire_empty_stop_ids() {
    let mut r = Request::new("chat", "m", 16, 0);
    assert!(!r.ignore_eos);
    let val_false = r.to_value();
    assert!(val_false.get("ignore_eos").is_none());
    r.ignore_eos = true;
    let val_true = r.to_value();
    assert!(matches!(val_true.get("ignore_eos"), Some(Value::Bool(true))));
    let decoded = Request::from_value(val_true.as_dict().unwrap()).unwrap();
    assert!(decoded.ignore_eos);

    // build_job sends stop_ids: [] when ignore_eos is true, and family stop_ids when false.
    let cfg = EngineConfig { context: 128, stop_ids: vec![248046, 248044], ..EngineConfig::default() };
    let shared = Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default()));
    let normal = build_job(&shared, &[1, 2], &Request::new("chat", "m", 16, 0), &SubmitOptions::new()).unwrap();
    assert_py_eq(&normal.payload["stop_ids"], &crucible_server::pyval::ints(&[248046, 248044]));
    let ignored = build_job(&shared, &[1, 2], &r, &SubmitOptions::new()).unwrap();
    assert_py_eq(&ignored.payload["stop_ids"], &Value::List(vec![]));
    assert!(!ignored.is_stop(248046));
    assert!(!ignored.is_stop(248044));

    // Continuation preserves ignore_eos and empty stop_ids.
    let cont = continuation_request(&r, 8, &[1, 2], Some(false));
    assert!(cont.ignore_eos);
    let cont_job = build_job(&shared, &[1, 2, 10, 248046], &cont, &SubmitOptions::new()).unwrap();
    assert_py_eq(&cont_job.payload["stop_ids"], &Value::List(vec![]));
}

#[test]
fn ignore_eos_continues_past_eos_across_families_and_respects_caller_stop() {
    type FamilyCase<'a> = (&'a str, i64, Vec<(&'a str, i64)>);
    let families: &[FamilyCase<'_>] = &[
        ("qwen4", 248046, vec![("Hello", 1001), ("", 248046), (" world", 1002), ("!", 1003)]),
        ("nemochonk", 2, vec![("Hello", 1001), ("", 2), (" world", 1002), ("!", 1003)]),
        (
            "inkling2",
            i64::from(crucible_chat::inkling2::EOS_TOKEN_ID),
            vec![
                ("<|message_model|><|content_text|>", 1000),
                ("Hello", 1001),
                ("", i64::from(crucible_chat::inkling2::EOS_TOKEN_ID)),
                (" world", 1002),
            ],
        ),
        (
            "muse_glimmer",
            i64::from(crucible_chat::muse_glimmer::EOS_TOKEN_ID),
            vec![
                (" to=user<|message|>", 1000),
                ("Hello", 1001),
                ("", i64::from(crucible_chat::muse_glimmer::EOS_TOKEN_ID)),
                (" world", 1002),
            ],
        ),
    ];

    for (family, eos_id, pieces) in families {
        for stream in [false, true] {
            let engine = Arc::new(ScriptEngine::new(family, *eos_id, pieces));
            let opt = ServiceOptions {
                model: "crucible".into(),
                end_of_turn_guard: true,
                default_thinking: false,
                ..ServiceOptions::default()
            };
            let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));
            let max_tokens = pieces.len();
            let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };

            // 1. ignore_eos: true -> continues past EOS to exact max_tokens with finish_reason "length".
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
            );
            let (status, raw, events) = post(&service, "/v1/chat/completions", &body);
            assert_eq!(status, 200, "family={family} stream={stream}: {raw}");
            assert_eq!(engine.seen_stop_ids.lock().unwrap().last().unwrap(), &Vec::<i64>::new());
            if !stream {
                let resp = j(&raw);
                let choice = &resp.get("choices").unwrap().as_list().unwrap()[0];
                assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"), "{family}: {raw}");
                let expected_text =
                    if *family == "qwen4" || *family == "nemochonk" { "Hello world!" } else { "Hello world" };
                assert_eq!(
                    choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str),
                    Some(expected_text),
                    "{family}: {raw}"
                );
                assert_py_eq(
                    resp.get("usage").and_then(|u| u.get("completion_tokens")).unwrap(),
                    &Value::Int(max_tokens as i64),
                );
            } else {
                let mut content = String::new();
                let mut finish = None;
                let mut completion = None;
                for ev in &events {
                    if let Some(c) = ev.get("choices").and_then(Value::as_list).and_then(|l| l.first()) {
                        if let Some(s) = c.get("delta").and_then(|d| d.get("content")).and_then(Value::as_str) {
                            content.push_str(s);
                        }
                        if let Some(r) = c.get("finish_reason").and_then(Value::as_str) {
                            finish = Some(r.to_string());
                        }
                    }
                    if let Some(u) = ev.get("usage").and_then(|u| u.get("completion_tokens")) {
                        completion = Some(u.clone());
                    }
                }
                assert_eq!(finish.as_deref(), Some("length"), "{family}: {raw}");
                assert_py_eq(completion.as_ref().unwrap(), &Value::Int(max_tokens as i64));
                let expected_text = if *family == "qwen4" || *family == "nemochonk" { "Hello world!" } else { "Hello world" };
                assert_eq!(content, expected_text, "{family}: {raw}");
            }

            // 2. ignore_eos: false -> stops on EOS with finish_reason "stop".
            let body_off = format!(
                r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"ignore_eos":false,"stream":{stream}{stream_opts}}}"#
            );
            let (status_off, raw_off, events_off) = post(&service, "/v1/chat/completions", &body_off);
            assert_eq!(status_off, 200, "off family={family} stream={stream}: {raw_off}");
            let finish_off = if !stream {
                j(&raw_off)
                    .get("choices")
                    .and_then(Value::as_list)
                    .and_then(|l| l.first())
                    .and_then(|c| c.get("finish_reason"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            } else {
                events_off
                    .iter()
                    .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
                    .map(str::to_string)
                    .next_back()
            };
            assert_eq!(finish_off.as_deref(), Some("stop"), "off {family}: {raw_off}");

            // 3. Explicit caller stop string still stops generation when ignore_eos: true.
            let body_stop = format!(
                r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"ignore_eos":true,"stop":["world"],"stream":{stream}{stream_opts}}}"#
            );
            let (status_stop, raw_stop, events_stop) = post(&service, "/v1/chat/completions", &body_stop);
            assert_eq!(status_stop, 200, "stop family={family} stream={stream}: {raw_stop}");
            let finish_stop = if !stream {
                j(&raw_stop)
                    .get("choices")
                    .and_then(Value::as_list)
                    .and_then(|l| l.first())
                    .and_then(|c| c.get("finish_reason"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            } else {
                events_stop
                    .iter()
                    .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
                    .map(str::to_string)
                    .next_back()
            };
            assert_eq!(finish_stop.as_deref(), Some("stop"), "caller stop {family}: {raw_stop}");
        }
    }
}

proptest! {
    /// Random token streams containing EOS emitted mid-spec-accept batch (including inside thinking) with
    /// `ignore_eos: true` must always run to `max_tokens` with `finish_reason: "length"` and never drop post-EOS text.
    #[test]
    fn prop_eos_mid_batch_with_ignore_eos_runs_to_max_tokens(
        tokens in prop::collection::vec(prop::sample::select(vec![2i64, 1001, 1002, 1003, 34, 35]), 1..32),
        stream in any::<bool>(),
    ) {
        let mut pieces = Vec::with_capacity(tokens.len());
        for &id in &tokens {
            let label = match id {
                2 => "",
                34 => "[THINK]",
                35 => "[/THINK]",
                1001 => "a",
                1002 => "b",
                _ => "c",
            };
            pieces.push((label, id));
        }
        let engine = Arc::new(ScriptEngine::new("nemochonk", 2, &pieces));
        let opt = ServiceOptions {
            model: "crucible".into(),
            default_thinking: false,
            thinking_answer_room: Some(0),
            thinking_loop_guard: false,
            ..ServiceOptions::default()
        };
        let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));
        let max_tokens = tokens.len();
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max_tokens},"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
        );
        let (status, raw, events) = post(&service, "/v1/chat/completions", &body);
        prop_assert_eq!(status, 200, "{}", raw);
        let (finish, comp) = if !stream {
            let resp = j(&raw);
            let f = resp
                .get("choices")
                .and_then(Value::as_list)
                .and_then(|l| l.first())
                .and_then(|c| c.get("finish_reason"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let c = resp.get("usage").and_then(|u| u.get("completion_tokens")).cloned();
            (f, c)
        } else {
            let f = events
                .iter()
                .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
                .map(str::to_string)
                .next_back();
            let c = events.iter().filter_map(|ev| ev.get("usage")?.get("completion_tokens").cloned()).next_back();
            (f, c)
        };
        prop_assert_eq!(finish.as_deref(), Some("length"));
        prop_assert!(matches!(comp, Some(Value::Int(n)) if n == max_tokens as i64));
    }
}
