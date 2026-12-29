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
    stop_ids: Vec<i64>,
    vocab: HashMap<i64, String>,
    generated: Vec<i64>,
    think_close: Option<Vec<i64>>,
    think_end: Option<i64>,
    repeat: bool,
    decoded_stops: bool,
    constraint_ready: bool,
    sessions: i64,
    force_stop_reason: bool,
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
            stop_ids: vec![eos_id],
            vocab,
            generated,
            think_close: None,
            think_end: None,
            repeat: false,
            decoded_stops: false,
            constraint_ready: false,
            sessions: 1,
            force_stop_reason: false,
            seen_stop_ids: Mutex::new(vec![]),
            seen_requests: Mutex::new(vec![]),
        }
    }

    fn with_stop_ids(mut self, stop_ids: Vec<i64>) -> Self {
        self.stop_ids = stop_ids;
        self
    }

    fn with_think_close(mut self, close: Vec<i64>, end: i64, extra_vocab: &[(&str, i64)]) -> Self {
        for (text, id) in extra_vocab {
            self.vocab.entry(*id).or_insert_with(|| (*text).to_string());
        }
        self.think_close = Some(close);
        self.think_end = Some(end);
        self
    }

    fn with_repeat(mut self) -> Self {
        self.repeat = true;
        self
    }

    /// Decode a stop token to its text, as a tokenizer that keeps special tokens does.
    fn with_decoded_stops(mut self) -> Self {
        self.decoded_stops = true;
        self
    }

    fn with_constraints(mut self) -> Self {
        self.constraint_ready = true;
        self
    }

    fn with_sessions(mut self, sessions: i64) -> Self {
        self.sessions = sessions;
        self
    }

    fn with_force_stop_reason(mut self) -> Self {
        self.force_stop_reason = true;
        self
    }

    fn piece(&self, id: i64) -> String {
        if self.stop_ids.contains(&id) && !self.decoded_stops {
            return String::new();
        }
        self.vocab.get(&id).cloned().unwrap_or_default()
    }
}

impl Tokenizer for ScriptEngine {
    fn has(&self, name: &str) -> bool {
        match name {
            "end_of_turn_text_ids" => self.family != "nemochonk",
            "think_close_ids" => self.think_close.is_some(),
            "think_end_id" => self.think_end.is_some(),
            _ => false,
        }
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(self.stop_ids.clone())
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(self.think_close.clone().unwrap_or_default())
    }
    fn think_end_id(&self) -> Value {
        self.think_end.map_or(Value::Null, Value::Int)
    }
    fn end_of_turn_text_ids(&self, token: i64) -> Res<Option<Vec<i64>>> {
        if self.stop_ids.contains(&token) && self.family != "nemochonk" {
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
        let stop_ids = if request.ignore_eos { vec![] } else { self.stop_ids.clone() };
        self.seen_stop_ids.lock().unwrap().push(stop_ids.clone());
        self.seen_requests.lock().unwrap().push(request.clone());
        let mut events = Vec::new();
        let mut emitted = 0usize;
        let mut stopped = false;
        let iter: Box<dyn Iterator<Item = i64> + '_> = if self.repeat {
            Box::new(self.generated.iter().copied().cycle().take(request.max_tokens as usize))
        } else {
            Box::new(self.generated.iter().copied().take(request.max_tokens as usize))
        };
        for tok in iter {
            events.push(Value::Dict(dict! {"event" => "token", "id" => tok}));
            emitted += 1;
            if stop_ids.contains(&tok) {
                stopped = true;
                break;
            }
        }
        let reason = if stopped || self.force_stop_reason { "stop" } else { "length" };
        events.push(Value::Dict(dict! {
            "event" => "done",
            "finish_reason" => reason,
            "prompt_tokens" => ids.len() as i64,
            "completion_tokens" => emitted as i64
        }));
        Ok(QueueJob::new(events))
    }
    fn choice_slots(&self) -> i64 {
        self.sessions
    }
    fn constraint_ready(&self) -> bool {
        self.constraint_ready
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
    let events = joined
        .lines()
        .filter_map(|line| line.strip_prefix("data: ").map(str::trim))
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
    type FamilyCase<'a> = (&'a str, Vec<i64>, Vec<(&'a str, i64)>, &'a str);
    let families: &[FamilyCase<'_>] = &[
        ("qwen4", vec![248_046, 248_044], vec![("Hello", 1001), ("", 248_046), (" world", 1002), ("!", 1003)], "Hello world!"),
        ("nemochonk", vec![2], vec![("Hello", 1001), ("", 2), (" world", 1002), ("!", 1003)], "Hello world!"),
        (
            "inkling2",
            vec![i64::from(crucible_chat::inkling2::EOS_TOKEN_ID)],
            vec![
                ("<|message_model|><|content_text|>", 1000),
                ("Hello", 1001),
                ("", i64::from(crucible_chat::inkling2::EOS_TOKEN_ID)),
                (" world", 1002),
            ],
            "Hello world",
        ),
        (
            "muse_glimmer",
            crucible_chat::muse_glimmer::STOP_TOKEN_IDS.iter().map(|&id| i64::from(id)).collect(),
            vec![
                (" to=user<|message|>", 1000),
                ("Hello", 1001),
                ("", i64::from(crucible_chat::muse_glimmer::EOS_TOKEN_ID)),
                (" ", 1002),
                ("", i64::from(crucible_chat::muse_glimmer::EOT_TOKEN_ID)),
                ("world", 1003),
            ],
            "Hello world",
        ),
        ("deepseekv41", vec![1], vec![("Hello", 1001), ("", 1), (" world", 1002), ("!", 1003)], "Hello world!"),
        (
            "glm5next",
            vec![154_820, 154_827, 154_829],
            vec![
                ("</think>", 1000),
                ("Hello", 1001),
                ("", 154_820),
                (" world", 1002),
                ("", 154_827),
                ("!", 1003),
                ("", 154_829),
            ],
            "Hello world!",
        ),
        ("hy4", vec![120_025], vec![("Hello", 1001), ("", 120_025), (" world", 1002), ("!", 1003)], "Hello world!"),
        (
            "flashnext",
            vec![248_046, 248_044],
            vec![("Hello", 1001), ("", 248_046), (" world", 1002), ("", 248_044), ("!", 1003)],
            "Hello world!",
        ),
    ];

    for (family, stop_ids, pieces, expected_text) in families {
        for stream in [false, true] {
            let engine = Arc::new(ScriptEngine::new(family, stop_ids[0], pieces).with_stop_ids(stop_ids.clone()));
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
                assert_eq!(
                    choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str),
                    Some(*expected_text),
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
                assert_eq!(content, *expected_text, "{family}: {raw}");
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

/// The text of an Inkling 2 end token does not show and does not end the reply. The same text from another token is
/// part of the answer.
#[test]
fn ignore_eos_keeps_an_inkling_reply_open_after_a_decoded_end_marker() {
    use crucible_chat::inkling2::{EOS_TOKEN, EOS_TOKEN_ID};
    let eos = i64::from(EOS_TOKEN_ID);
    let pieces = [
        ("<|message_model|><|content_text|>", 1000),
        ("Hello", 1001),
        (EOS_TOKEN, eos),
        (" world ", 1002),
        (EOS_TOKEN, 1003),
        ("!", 1004),
    ];
    let engine = Arc::new(ScriptEngine::new("inkling2", eos, &pieces).with_decoded_stops());
    let opt = ServiceOptions { model: "crucible".into(), default_thinking: false, ..ServiceOptions::default() };
    let service = Service::new(engine.clone(), engine, opt, None, None, Arc::new(Lines::default()));
    let (status, raw, _) = post(
        &service,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"user","content":"Say hello"}],"max_tokens":6,"ignore_eos":true}"#,
    );
    assert_eq!(status, 200, "{raw}");
    let reply = j(&raw);
    let choice = &reply.get("choices").and_then(Value::as_list).expect("choices")[0];
    let content = choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str);
    assert_eq!(content, Some(format!("Hello world {EOS_TOKEN}!").as_str()));
    assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"));
}

/// Decoded `<|eot|>` and `<|end_of_text|>` tokens do not stop a Muse-Glimmer reply or drop subsequent tokens
/// when `ignore_eos: true`, while literal stop markers from non-stop tokens stay part of the answer.
#[test]
fn ignore_eos_keeps_a_muse_glimmer_reply_open_after_decoded_eot_and_eos() {
    use crucible_chat::muse_glimmer::{EOS_TOKEN, EOS_TOKEN_ID, EOT_TOKEN, EOT_TOKEN_ID};
    let eos = i64::from(EOS_TOKEN_ID);
    let eot = i64::from(EOT_TOKEN_ID);
    let pieces = [
        (" to=user<|message|>", 1000),
        ("Hello", 1001),
        (EOT_TOKEN, eot),
        (" mid ", 1002),
        (EOS_TOKEN, eos),
        (" tail ", 1003),
        (EOT_TOKEN, 1004),
        (" ", 1005),
        (EOS_TOKEN, 1006),
        ("!", 1007),
    ];
    let expected = format!("Hello mid  tail {EOT_TOKEN} {EOS_TOKEN}!");
    let max_tokens = pieces.len();
    for stream in [false, true] {
        let engine = Arc::new(
            ScriptEngine::new("muse_glimmer", eos, &pieces)
                .with_stop_ids(vec![eos, eot])
                .with_decoded_stops(),
        );
        let opt = ServiceOptions { model: "crucible".into(), default_thinking: false, ..ServiceOptions::default() };
        let service = Service::new(engine.clone(), engine, opt, None, None, Arc::new(Lines::default()));
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
        );
        let (status, raw, events) = post(&service, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "stream={stream}: {raw}");
        if !stream {
            let reply = j(&raw);
            let choice = &reply.get("choices").and_then(Value::as_list).expect("choices")[0];
            let content = choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str);
            assert_eq!(content, Some(expected.as_str()), "non-stream: {raw}");
            assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"), "{raw}");
            assert_py_eq(
                reply.get("usage").and_then(|u| u.get("completion_tokens")).unwrap(),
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
            assert_eq!(content, expected, "stream: {raw}");
            assert_eq!(finish.as_deref(), Some("length"), "stream: {raw}");
            assert_py_eq(completion.as_ref().unwrap(), &Value::Int(max_tokens as i64));
        }

        // Control check: ignore_eos: false still stops on the first <|eot|> token.
        let off_body = format!(
            r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"ignore_eos":false,"stream":{stream}{stream_opts}}}"#
        );
        let (status_off, raw_off, events_off) = post(&service, "/v1/chat/completions", &off_body);
        assert_eq!(status_off, 200, "off stream={stream}: {raw_off}");
        if !stream {
            let reply = j(&raw_off);
            let choice = &reply.get("choices").and_then(Value::as_list).expect("choices")[0];
            assert_eq!(choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str), Some("Hello"));
            assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("stop"));
        } else {
            let content_off: String = events_off
                .iter()
                .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("delta")?.get("content")?.as_str())
                .collect();
            let finish_off = events_off
                .iter()
                .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
                .next_back();
            assert_eq!(content_off, "Hello", "off stream: {raw_off}");
            assert_eq!(finish_off, Some("stop"), "off stream: {raw_off}");
        }
    }
}

#[test]
fn ignore_eos_with_default_thinking_and_auto_room_reaches_exact_max_tokens_without_forced_close() {
    let extract = |stream: bool, raw: &str, events: &[Value]| -> (Option<String>, Value) {
        if !stream {
            let resp = j(raw);
            let finish = resp
                .get("choices")
                .and_then(Value::as_list)
                .and_then(|l| l.first())
                .and_then(|c| c.get("finish_reason"))
                .and_then(Value::as_str)
                .map(str::to_string);
            (finish, resp.get("usage").cloned().unwrap())
        } else {
            let finish = events
                .iter()
                .filter_map(|ev| ev.get("choices")?.as_list()?.first()?.get("finish_reason")?.as_str())
                .map(str::to_string)
                .next_back();
            let usage = events.iter().filter_map(|ev| ev.get("usage").cloned()).next_back().unwrap();
            (finish, usage)
        }
    };

    // 1. Default thinking with auto room (None), fixed room (Some(4)), min_thinking_tokens (256), and
    //    server-level max_thinking_tokens (Some(4)): ignore_eos: true skips all implicit caps on both stream modes.
    let qwen_pieces: Vec<(&str, i64)> = (0..16).map(|i| ("step ", 1000 + i)).collect();
    for stream in [false, true] {
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        for (answer_room, min_thinking, server_budget) in
            [(None, 256, None), (None, 0, None), (Some(4), 0, None), (None, 0, Some(4))]
        {
            let engine = Arc::new(
                ScriptEngine::new("qwen4", 248_046, &qwen_pieces).with_think_close(
                    vec![1098, 248_069],
                    248_069,
                    &[("CLOSE", 1098), ("</think>", 248_069)],
                ),
            );
            let opt = ServiceOptions {
                model: "crucible".into(),
                default_thinking: true,
                thinking_answer_room: answer_room,
                min_thinking_tokens: min_thinking,
                max_thinking_tokens: server_budget,
                thinking_loop_guard: true,
                ..ServiceOptions::default()
            };
            let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":"Think"}}],"max_tokens":16,"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
            );
            let (status, raw, events) = post(&service, "/v1/chat/completions", &body);
            assert_eq!(status, 200, "stream={stream} room={answer_room:?} min={min_thinking} budget={server_budget:?}: {raw}");
            let (finish, usage) = extract(stream, &raw, &events);
            let details = usage.get("completion_tokens_details");
            assert_eq!(finish.as_deref(), Some("length"), "{raw}");
            assert_py_eq(usage.get("completion_tokens").unwrap(), &Value::Int(16));
            assert!(
                details.and_then(|d| d.get("reasoning_skipped_by")).is_none(),
                "must not flip thinking off: {raw}"
            );
            assert!(
                details.and_then(|d| d.get("reasoning_closed_by")).is_none(),
                "must not force-close on implicit room or server budget: {raw}"
            );
            let reqs = engine.seen_requests.lock().unwrap();
            assert_eq!(reqs.len(), 1, "must not split into continuation jobs: {raw}");
            assert!(reqs[0].enable_thinking, "default thinking must stay enabled under ignore_eos");
            assert!(service.thinking_loop_guard_active(&reqs[0]), "Stage 1 DRY guard must remain active");
        }
    }

    // 2. Explicit per-request max_thinking_tokens is still honored under ignore_eos: true,
    //    and NemoChonk repeated [THINK] loops past MAX_CLOSED_THOUGHTS (4) must never end short of max_tokens.
    let nemo_pieces = [("[THINK]", 34), ("loop ", 1001)];
    let nemo_opt = ServiceOptions {
        model: "crucible".into(),
        default_thinking: true,
        thinking_answer_room: None,
        thinking_loop_guard: true,
        ..ServiceOptions::default()
    };
    for stream in [false, true] {
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let nemo_ignore = Arc::new(
            ScriptEngine::new("nemochonk", 2, &nemo_pieces)
                .with_repeat()
                .with_think_close(vec![35], 35, &[("[/THINK]", 35)]),
        );
        let nemo_service = Service::new(
            nemo_ignore.clone(),
            nemo_ignore.clone(),
            nemo_opt.clone(),
            None,
            None,
            Arc::new(Lines::default()),
        );
        let nemo_body = format!(
            r#"{{"messages":[{{"role":"user","content":"Loop"}}],"max_tokens":30,"max_thinking_tokens":2,"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
        );
        let (status, raw, events) = post(&nemo_service, "/v1/chat/completions", &nemo_body);
        assert_eq!(status, 200, "stream={stream}: {raw}");
        let (finish, usage) = extract(stream, &raw, &events);
        let details = usage.get("completion_tokens_details").unwrap();
        assert_eq!(finish.as_deref(), Some("length"), "{raw}");
        assert_py_eq(usage.get("completion_tokens").unwrap(), &Value::Int(30));
        assert_eq!(details.get("reasoning_closed_by").and_then(Value::as_str), Some("max_thinking_tokens"), "{raw}");
        // Exactly 4 forced closes (initial job + 4 continuations = 5 jobs), then undisturbed decode to max_tokens.
        assert_eq!(nemo_ignore.seen_requests.lock().unwrap().len(), 5, "{raw}");
    }

    // Without ignore_eos, hitting MAX_CLOSED_THOUGHTS still stops early at the 5th thought.
    let nemo_normal = Arc::new(
        ScriptEngine::new("nemochonk", 2, &nemo_pieces)
            .with_repeat()
            .with_think_close(vec![35], 35, &[("[/THINK]", 35)]),
    );
    let normal_service = Service::new(
        nemo_normal.clone(),
        nemo_normal.clone(),
        nemo_opt.clone(),
        None,
        None,
        Arc::new(Lines::default()),
    );
    let normal_body =
        r#"{"messages":[{"role":"user","content":"Loop"}],"max_tokens":30,"max_thinking_tokens":2,"ignore_eos":false}"#;
    let (status, raw_normal, _) = post(&normal_service, "/v1/chat/completions", normal_body);
    assert_eq!(status, 200, "{raw_normal}");
    let normal_comp = j(&raw_normal).get("usage").and_then(|u| u.get("completion_tokens")).cloned().unwrap();
    assert!(matches!(normal_comp, Value::Int(n) if n < 30), "expected early stop without ignore_eos: {raw_normal}");

    // 3. Stage 2 thinking_loop_guard fires under ignore_eos: true and reaches exact max_tokens,
    //    including when NemoChonk re-opens looping thoughts past MAX_CLOSED_THOUGHTS (4).
    let cycle: [(&str, i64); 8] = [
        ("w0 ", 1001),
        ("w1 ", 1002),
        ("w2 ", 1003),
        ("w3 ", 1004),
        ("w4 ", 1005),
        ("w5 ", 1006),
        ("w6 ", 1007),
        ("w7 ", 1008),
    ];
    for stream in [false, true] {
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let log = Arc::new(Lines::default());
        let qwen_loop = Arc::new(
            ScriptEngine::new("qwen4", 248_046, &cycle)
                .with_repeat()
                .with_think_close(vec![1098, 248_069], 248_069, &[("CLOSE", 1098), ("</think>", 248_069)]),
        );
        let qwen_service = Service::new(qwen_loop.clone(), qwen_loop.clone(), nemo_opt.clone(), None, None, log.clone());
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Repeat"}}],"max_tokens":600,"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
        );
        let (status, raw, events) = post(&qwen_service, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "stage2 qwen4 stream={stream}: {raw}");
        let (finish, usage) = extract(stream, &raw, &events);
        assert_eq!(finish.as_deref(), Some("length"), "{raw}");
        assert_py_eq(usage.get("completion_tokens").unwrap(), &Value::Int(600));
        assert_eq!(
            usage.get("completion_tokens_details").and_then(|d| d.get("reasoning_closed_by")).and_then(Value::as_str),
            Some("loop_guard"),
            "{raw}"
        );
        assert_eq!(qwen_loop.seen_requests.lock().unwrap().len(), 2, "{raw}");
        assert!(log.emitted().iter().any(|l| l.starts_with("crucible_thinking_loop_guard ")));
    }

    // NemoChonk Stage 2 loop_guard past MAX_CLOSED_THOUGHTS (4): never terminates short of max_tokens.
    let mut nemo_stage2_pieces = Vec::with_capacity(1 + 65 * 8);
    nemo_stage2_pieces.push(("[THINK]", 34));
    for _ in 0..65 {
        nemo_stage2_pieces.extend_from_slice(&cycle);
    }
    let nemo_s2_log = Arc::new(Lines::default());
    let nemo_s2 = Arc::new(
        ScriptEngine::new("nemochonk", 2, &nemo_stage2_pieces)
            .with_repeat()
            .with_think_close(vec![35], 35, &[("[/THINK]", 35)]),
    );
    let nemo_s2_service =
        Service::new(nemo_s2.clone(), nemo_s2.clone(), nemo_opt, None, None, nemo_s2_log.clone());
    let body = r#"{"messages":[{"role":"user","content":"Loop stage 2"}],"max_tokens":2650,"ignore_eos":true}"#;
    let (status, raw, _) = post(&nemo_s2_service, "/v1/chat/completions", body);
    assert_eq!(status, 200, "stage2 nemochonk: {raw}");
    let resp = j(&raw);
    let choice = &resp.get("choices").unwrap().as_list().unwrap()[0];
    let usage = resp.get("usage").unwrap();
    assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"), "{raw}");
    assert_py_eq(usage.get("completion_tokens").unwrap(), &Value::Int(2650));
    assert_eq!(nemo_s2.seen_requests.lock().unwrap().len(), 5, "{raw}");
    assert_eq!(
        nemo_s2_log.emitted().iter().filter(|l| l.starts_with("crucible_thinking_loop_guard ")).count(),
        4
    );
}

#[test]
fn ignore_eos_http_completions_messages_responses_and_count_tokens() {
    let pieces = [("Hello", 1001), ("", 248_046), (" world", 1002), ("!", 1003)];
    let max_tokens = pieces.len();

    for use_extra in [false, true] {
        let flag = if use_extra {
            r#""extra_body":{"ignore_eos":true}"#
        } else {
            r#""ignore_eos":true"#
        };
        for stream in [false, true] {
            let engine = Arc::new(ScriptEngine::new("qwen4", 248_046, &pieces));
            let opt = ServiceOptions { model: "crucible".into(), default_thinking: false, ..ServiceOptions::default() };
            let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));

            // 1. /v1/completions
            let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
            let comp_body = format!(
                r#"{{"prompt":"Say hello","max_tokens":{max_tokens},{flag},"stream":{stream}{stream_opts}}}"#
            );
            let (status, raw, events) = post(&service, "/v1/completions", &comp_body);
            assert_eq!(status, 200, "completions extra={use_extra} stream={stream}: {raw}");
            assert_eq!(engine.seen_stop_ids.lock().unwrap().last().unwrap(), &Vec::<i64>::new());
            if !stream {
                let resp = j(&raw);
                let choice = &resp.get("choices").unwrap().as_list().unwrap()[0];
                assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"), "{raw}");
                assert_eq!(choice.get("text").and_then(Value::as_str), Some("Hello world!"), "{raw}");
                assert_py_eq(
                    resp.get("usage").and_then(|u| u.get("completion_tokens")).unwrap(),
                    &Value::Int(max_tokens as i64),
                );
            } else {
                let mut text = String::new();
                let mut finish = None;
                let mut comp = None;
                for ev in &events {
                    if let Some(c) = ev.get("choices").and_then(Value::as_list).and_then(|l| l.first()) {
                        if let Some(t) = c.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                        if let Some(r) = c.get("finish_reason").and_then(Value::as_str) {
                            finish = Some(r.to_string());
                        }
                    }
                    if let Some(u) = ev.get("usage").and_then(|u| u.get("completion_tokens")) {
                        comp = Some(u.clone());
                    }
                }
                assert_eq!(text, "Hello world!", "{raw}");
                assert_eq!(finish.as_deref(), Some("length"), "{raw}");
                assert_py_eq(comp.as_ref().unwrap(), &Value::Int(max_tokens as i64));
            }

            // 2. /v1/messages -> stop_reason: "max_tokens"
            let msg_body = format!(
                r#"{{"model":"crucible","max_tokens":{max_tokens},"messages":[{{"role":"user","content":"Say hello"}}],{flag},"stream":{stream}}}"#
            );
            let (status, raw, events) = post(&service, "/v1/messages", &msg_body);
            assert_eq!(status, 200, "messages extra={use_extra} stream={stream}: {raw}");
            assert_eq!(engine.seen_stop_ids.lock().unwrap().last().unwrap(), &Vec::<i64>::new());
            if !stream {
                let resp = j(&raw);
                assert_eq!(resp.get("stop_reason").and_then(Value::as_str), Some("max_tokens"), "{raw}");
                assert_py_eq(
                    resp.get("usage").and_then(|u| u.get("output_tokens")).unwrap(),
                    &Value::Int(max_tokens as i64),
                );
                let text = resp
                    .get("content")
                    .and_then(Value::as_list)
                    .and_then(|l| l.first())
                    .and_then(|b| b.get("text"))
                    .and_then(Value::as_str);
                assert_eq!(text, Some("Hello world!"), "{raw}");
            } else {
                let mut text = String::new();
                let mut stop_reason = None;
                let mut out_tokens = None;
                for ev in &events {
                    if ev.get("type").and_then(Value::as_str) == Some("content_block_delta") {
                        if let Some(t) = ev.get("delta").and_then(|d| d.get("text")).and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    if ev.get("type").and_then(Value::as_str) == Some("message_delta") {
                        stop_reason = ev
                            .get("delta")
                            .and_then(|d| d.get("stop_reason"))
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        out_tokens = ev.get("usage").and_then(|u| u.get("output_tokens")).cloned();
                    }
                }
                assert_eq!(text, "Hello world!", "{raw}");
                assert_eq!(stop_reason.as_deref(), Some("max_tokens"), "{raw}");
                assert_py_eq(out_tokens.as_ref().unwrap(), &Value::Int(max_tokens as i64));
            }

            // 3. /v1/responses -> status: "incomplete", incomplete_details.reason: "max_output_tokens"
            let resp_body = format!(
                r#"{{"model":"crucible","input":"Say hello","max_output_tokens":{max_tokens},{flag},"stream":{stream}}}"#
            );
            let (status, raw, events) = post(&service, "/v1/responses", &resp_body);
            assert_eq!(status, 200, "responses extra={use_extra} stream={stream}: {raw}");
            assert_eq!(engine.seen_stop_ids.lock().unwrap().last().unwrap(), &Vec::<i64>::new());
            if !stream {
                let resp = j(&raw);
                assert_eq!(resp.get("status").and_then(Value::as_str), Some("incomplete"), "{raw}");
                assert_eq!(
                    resp.get("incomplete_details").and_then(|d| d.get("reason")).and_then(Value::as_str),
                    Some("max_output_tokens"),
                    "{raw}"
                );
                assert_py_eq(
                    resp.get("usage").and_then(|u| u.get("output_tokens")).unwrap(),
                    &Value::Int(max_tokens as i64),
                );
            } else {
                let final_ev = events
                    .iter()
                    .find(|ev| ev.get("type").and_then(Value::as_str) == Some("response.incomplete"))
                    .unwrap_or_else(|| panic!("expected response.incomplete event: {raw}"));
                let resp = final_ev.get("response").unwrap();
                assert_eq!(resp.get("status").and_then(Value::as_str), Some("incomplete"), "{raw}");
                assert_eq!(
                    resp.get("incomplete_details").and_then(|d| d.get("reason")).and_then(Value::as_str),
                    Some("max_output_tokens"),
                    "{raw}"
                );
                assert_py_eq(
                    resp.get("usage").and_then(|u| u.get("output_tokens")).unwrap(),
                    &Value::Int(max_tokens as i64),
                );
            }
        }

        // 4. /v1/messages/count_tokens accepts ignore_eos top-level and via extra_body.
        let engine = Arc::new(ScriptEngine::new("qwen4", 248_046, &pieces).with_constraints());
        let opt = ServiceOptions { model: "crucible".into(), default_thinking: false, ..ServiceOptions::default() };
        let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));
        let count_body = format!(
            r#"{{"model":"crucible","messages":[{{"role":"user","content":"Say hello"}}],{flag}}}"#
        );
        let (status, raw, _) = post(&service, "/v1/messages/count_tokens", &count_body);
        assert_eq!(status, 200, "count_tokens extra={use_extra}: {raw}");
        assert_py_eq(j(&raw).get("input_tokens").unwrap(), &Value::Int(3));
        assert!(engine.seen_requests.lock().unwrap().is_empty(), "count_tokens must not submit to backend");
    }
}

#[test]
fn ignore_eos_multiple_choices_n_gt_1_reaches_exact_max_tokens_per_choice() {
    let pieces = [("Hello", 1001), ("", 248_046), (" world", 1002), ("!", 1003)];
    let max_tokens = pieces.len();

    for stream in [false, true] {
        let engine = Arc::new(ScriptEngine::new("qwen4", 248_046, &pieces).with_sessions(4));
        let opt = ServiceOptions { model: "crucible".into(), default_thinking: false, ..ServiceOptions::default() };
        let service = Service::new(engine.clone(), engine.clone(), opt, None, None, Arc::new(Lines::default()));
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"Say hello"}}],"max_tokens":{max_tokens},"n":2,"ignore_eos":true,"stream":{stream}{stream_opts}}}"#
        );
        let (status, raw, events) = post(&service, "/v1/chat/completions", &body);
        assert_eq!(status, 200, "n=2 stream={stream}: {raw}");
        let seen_stops = engine.seen_stop_ids.lock().unwrap();
        assert_eq!(seen_stops.len(), 2, "expected 2 choice submissions");
        assert!(seen_stops.iter().all(Vec::is_empty), "every choice must submit empty stop_ids: {seen_stops:?}");

        if !stream {
            let resp = j(&raw);
            let choices = resp.get("choices").unwrap().as_list().unwrap();
            assert_eq!(choices.len(), 2, "{raw}");
            for (idx, choice) in choices.iter().enumerate() {
                assert_py_eq(choice.get("index").unwrap(), &Value::Int(idx as i64));
                assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("length"), "{raw}");
                assert_eq!(
                    choice.get("message").and_then(|m| m.get("content")).and_then(Value::as_str),
                    Some("Hello world!"),
                    "{raw}"
                );
            }
            assert_py_eq(
                resp.get("usage").and_then(|u| u.get("completion_tokens")).unwrap(),
                &Value::Int((2 * max_tokens) as i64),
            );
        } else {
            let mut texts = [String::new(), String::new()];
            let mut finishes: [Option<String>; 2] = [None, None];
            let mut comp = None;
            for ev in &events {
                if let Some(c) = ev.get("choices").and_then(Value::as_list).and_then(|l| l.first()) {
                    if let Some(Value::Int(idx)) = c.get("index") {
                        let i = *idx as usize;
                        if let Some(s) = c.get("delta").and_then(|d| d.get("content")).and_then(Value::as_str) {
                            texts[i].push_str(s);
                        }
                        if let Some(r) = c.get("finish_reason").and_then(Value::as_str) {
                            finishes[i] = Some(r.to_string());
                        }
                    }
                }
                if let Some(u) = ev.get("usage").and_then(|u| u.get("completion_tokens")) {
                    comp = Some(u.clone());
                }
            }
            assert_eq!(texts, ["Hello world!".to_string(), "Hello world!".to_string()], "{raw}");
            assert_eq!(finishes, [Some("length".to_string()), Some("length".to_string())], "{raw}");
            assert_py_eq(comp.as_ref().unwrap(), &Value::Int((2 * max_tokens) as i64));
        }
    }
}

#[test]
fn ignore_eos_suppresses_tool_call_retry() {
    let malformed = [
        ("<tool_call>\n<function=read>\n<parameter=path>oops</tool_call>", 1001),
        ("", 248_046),
        (" trailing", 1002),
    ];
    let tools = r#"[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]"#;
    let opt = ServiceOptions {
        model: "crucible".into(),
        default_thinking: false,
        end_of_turn_guard: false,
        tool_call_retry: true,
        ..ServiceOptions::default()
    };

    // Baseline: with ignore_eos: false, EOS ends the malformed call and --tool-call-retry submits a constrained retry.
    let baseline_log = Arc::new(Lines::default());
    let baseline_engine = Arc::new(ScriptEngine::new("qwen4", 248_046, &malformed).with_constraints());
    let baseline_service =
        Service::new(baseline_engine.clone(), baseline_engine.clone(), opt.clone(), None, None, baseline_log.clone());
    let body_off = format!(
        r#"{{"messages":[{{"role":"user","content":"Read"}}],"max_tokens":80,"tools":{tools},"ignore_eos":false}}"#
    );
    let (status, raw, _) = post(&baseline_service, "/v1/chat/completions", &body_off);
    assert_eq!(status, 200, "{raw}");
    let baseline_reqs = baseline_engine.seen_requests.lock().unwrap();
    assert_eq!(baseline_reqs.len(), 2, "baseline must run a constrained retry job: {raw}");
    assert!(baseline_reqs[1].constraint.is_some(), "retry job must carry forced-call grammar");
    assert!(baseline_log.emitted().iter().any(|l| l.starts_with("crucible_tool_call_retry ")));

    // Under ignore_eos: true (both normal finish_reason="length" and even if an engine reports "stop"),
    // --tool-call-retry must never submit a retry job.
    for force_stop in [false, true] {
        let log = Arc::new(Lines::default());
        let mut eng = ScriptEngine::new("qwen4", 248_046, &malformed).with_constraints().with_repeat();
        if force_stop {
            eng = eng.with_force_stop_reason();
        }
        let engine = Arc::new(eng);
        let service = Service::new(engine.clone(), engine.clone(), opt.clone(), None, None, log.clone());
        let body_on = format!(
            r#"{{"messages":[{{"role":"user","content":"Read"}}],"max_tokens":80,"tools":{tools},"ignore_eos":true}}"#
        );
        let (status, raw, _) = post(&service, "/v1/chat/completions", &body_on);
        assert_eq!(status, 200, "force_stop={force_stop}: {raw}");
        assert_eq!(
            engine.seen_requests.lock().unwrap().len(),
            1,
            "ignore_eos must suppress tool-call retry (force_stop={force_stop}): {raw}"
        );
        assert!(
            !log.emitted().iter().any(|l| l.starts_with("crucible_tool_call_retry ")),
            "must not emit retry metric under ignore_eos"
        );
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
