//! CPU contracts across request parsing, scheduling, and the actual wire encoders.
mod e1_common;

use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::service::{Service, ServiceOptions};
use crucible_server::wire::Wire;
use crucible_server::Value;
use e1_common::fakes::*;
use e1_common::{assert_py_eq, j};
use std::sync::Arc;

#[derive(Default)]
struct Exchange {
    body: Vec<u8>,
    status: u16,
    output: String,
    abort_after: Option<usize>,
}

impl Conn for Exchange {
    fn send_response(&mut self, status: u16) {
        self.status = status;
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        if self.client_gone() {
            return Err(Fail::Gone("BrokenPipeError"));
        }
        self.output.push_str(std::str::from_utf8(bytes).unwrap());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        self.abort_after.is_some_and(|n| self.output.len() >= n)
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        assert_eq!(n, self.body.len());
        Ok(std::mem::take(&mut self.body))
    }
    fn client_address(&self) -> Option<String> {
        Some("local".into())
    }
    fn log(&self, _: &str) {}
    fn local_port(&self) -> u16 {
        0
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

fn send(svc: &Service, path: &str, body: &str, abort_after: Option<usize>) -> Exchange {
    let req = Incoming {
        command: if body.is_empty() { "GET" } else { "POST" }.into(),
        path: path.into(),
        headers: Some(Headers::new(vec![
            ("Content-Type".into(), "application/json".into()),
            ("Content-Length".into(), body.len().to_string()),
        ])),
    };
    let wire = Wire {
        conn: Box::new(Exchange { body: body.as_bytes().to_vec(), abort_after, ..Exchange::default() }),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: svc.log.clone(),
        canary: false,
    };
    let mut handler = Handler::new(svc, wire, req);
    handler.dispatch_raising().unwrap();
    *handler.wire.conn.into_any().downcast::<Exchange>().unwrap()
}

fn fixture(events: Vec<Value>, text: &str) -> (Service, Arc<QueueJob>) {
    let job = QueueJob::new(events);
    let backend = FakeBackend::new(Value::Int(4096)).with_submit(Submit::Job(job.clone()));
    let mut tokenizer = FakeTokenizer::new(vec![1, 2, 3]);
    tokenizer.text = text.into();
    let options = ServiceOptions { max_requests_per_client: 1, ..ServiceOptions::default() };
    (service(backend, tokenizer, options).0, job)
}

fn completion() -> Vec<Value> {
    vec![
        j(r#"{"event":"token","id":4}"#),
        j(r#"{"event":"done","prompt_tokens":3,"cached_tokens":2,"completion_tokens":1,"finish_reason":"stop"}"#),
    ]
}

const CHAT: &str = r#"{"messages":[{"role":"user","content":"test"}],"stream":true,"max_tokens":4}"#;

#[test]
fn model_discovery_accepts_a_limit_query() {
    let (svc, _) = fixture(vec![], "");
    let reply = send(&svc, "/v1/models?limit=1000", "", None);
    assert_eq!(reply.status, 200, "{}", reply.output);
    assert_py_eq(&j(&reply.output), &j(&send(&svc, "/v1/models", "", None).output));
    let models = j(&reply.output);
    let first = &models.get("data").unwrap().as_list().unwrap()[0];
    assert_eq!(first.get("id").and_then(Value::as_str), Some("crucible"));
    let caps = first.get("capabilities").expect("discovery capabilities");
    assert_py_eq(
        caps,
        &j(r#"{"phase_sampling":false,"think_moe_top_k":false,"ablate":false,
        "loop":false,"prime":false,"canon":false,"vision":false,"active_modifiers":[]}"#),
    );
    for key in ["created", "object", "owned_by", "crucible_version"] {
        assert!(first.get(key).is_some(), "{key}");
    }
}

#[test]
fn model_discovery_omits_unknown_or_nonpositive_context() {
    for context in [Value::Null, Value::Int(0), Value::Int(-1)] {
        let (svc, _) = service(FakeBackend::new(context), FakeTokenizer::new(vec![]), ServiceOptions::default());
        let models = j(&send(&svc, "/v1/models", "", None).output);
        let first = &models.get("data").unwrap().as_list().unwrap()[0];
        assert!(first.get("max_model_len").is_none());
        assert!(first.get("context_length").is_none());
    }
}

#[test]
fn completion_routes_use_the_path_not_the_query() {
    for (route, payload) in [("/v1/chat/completions", CHAT), ("/v1/completions", r#"{"prompt":"test"}"#)] {
        let (svc, _) = fixture(completion(), "ok");
        let reply = send(&svc, &format!("{route}?api-version=1"), payload, None);
        assert_eq!(reply.status, 200, "{route}: {}", reply.output);
        assert_eq!(send(&svc, &format!("{route}/other?x"), payload, None).status, 404);
    }
}

#[test]
fn count_errors_match_the_messages_envelope() {
    let (svc, _) = fixture(vec![], "");
    let body = r#"{"model":"other","max_tokens":8,"messages":[{"role":"user","content":"test"}]}"#;
    let expected =
        j(r#"{"type":"error","error":{"type":"not_found_error","message":"The loaded model is crucible."}}"#);
    for route in ["/v1/messages?beta=true", "/v1/messages/count_tokens?beta=true"] {
        let reply = send(&svc, route, body, None);
        assert_eq!(reply.status, 404);
        assert_py_eq(&j(&reply.output), &expected);
        let bad = send(&svc, route, "{", None);
        assert_eq!(bad.status, 400);
        assert_eq!(j(&bad.output).get("type").and_then(Value::as_str), Some("error"));
    }
}

#[test]
fn developer_instructions_use_the_leading_system_slot() {
    let user = r#"{"role":"user","content":"test"}"#;
    let normalize = |role: &str| {
        let input = j(&format!(r#"[{{"role":"{role}","content":[{{"type":"text","text":"brief"}}]}},{user}]"#));
        Value::List(crucible_server::tool_requests::chat_messages(Some(&input), None, &mut vec![]).unwrap())
    };
    assert_py_eq(&normalize("developer"), &normalize("system"));
    let late = j(&format!(r#"[{user},{{"role":"developer","content":"late"}}]"#));
    let late = crucible_server::tool_requests::chat_messages(Some(&late), None, &mut vec![]).unwrap();
    assert_py_eq(&late[1], &j(r#"{"role":"system","content":"late","reasoning_content":""}"#));
}

#[test]
fn messages_take_64_stop_sequences_and_chat_takes_4() {
    let stops = |count: usize| {
        let mut all: Vec<String> = (1..count).map(|i| format!("stop {i}")).collect();
        all.push("END".into());
        Value::List(all.iter().map(Value::str).collect())
    };
    let ask = |route: &str, key: &str, count: usize| {
        let (svc, _) = fixture(completion(), "one END two");
        let body = crucible_chat::pyjson::dumps(&stops(count));
        let body = format!(r#"{{"max_tokens":8,"messages":[{{"role":"user","content":"test"}}],"{key}":{body}}}"#);
        send(&svc, route, &body, None)
    };
    let reply = ask("/v1/messages", "stop_sequences", 64);
    assert_eq!(reply.status, 200, "{}", reply.output);
    let message = j(&reply.output);
    assert_eq!(message.get("stop_sequence").and_then(Value::as_str), Some("END"), "{}", reply.output);
    assert_py_eq(message.get("content").unwrap(), &j(r#"[{"type":"text","text":"one "}]"#));
    let over = ask("/v1/messages", "stop_sequences", 65);
    assert_eq!((over.status, over.output.contains("at most 64")), (400, true), "{}", over.output);
    for (count, status) in [(4, 200), (5, 400)] {
        assert_eq!(ask("/v1/chat/completions", "stop", count).status, status, "{count}");
    }
}

#[test]
fn null_strict_preserves_the_default_tool_prompt() {
    let body = r#"{"messages":[{"role":"user","content":"test"}],
        "tools":[{"type":"function","function":{"name":"read","strict":null}}]}"#;
    let opts = e1_common::opts("crucible");
    let default = e1_common::validate(&body.replace(r#","strict":null"#, ""), "chat", &opts).unwrap();
    let explicit = e1_common::validate(body, "chat", &opts).unwrap();
    assert_py_eq(&Value::List(explicit.tools), &Value::List(default.tools));
    assert!(explicit.constraint.is_none());
}

#[test]
fn stream_options_accept_null_and_explicit_plain_chunks() {
    for (options, usage) in [("null", false), (r#"{"include_obfuscation":false,"include_usage":true}"#, true)] {
        let body = format!(r#"{{"stream_options":{options},{}"#, &CHAT[1..]);
        let request = e1_common::validate(&body, "chat", &e1_common::opts("crucible")).unwrap();
        assert_eq!(request.include_usage, usage);
    }
    for value in ["true", "1", "null"] {
        let body = format!(r#"{{"stream_options":{{"include_obfuscation":{value}}},{}"#, &CHAT[1..]);
        let error = e1_common::validate(&body, "chat", &e1_common::opts("crucible")).unwrap_err();
        assert_eq!(error.param.as_deref(), Some("stream_options"));
    }
}

#[test]
fn chat_stream_finishes_after_both_calls_and_then_reports_usage() {
    let output = concat!(
        "plan</think>check<tool_call>\n<function=read>\n<parameter=path>\né.rs\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>"
    );
    let (svc, _) = fixture(completion(), output);
    let body = r#"{"messages":[{"role":"user","content":"test"}],"stream":true,"stream_options":{"include_usage":true},
        "max_completion_tokens":2048,"presence_penalty":0.2,"frequency_penalty":-0.3,"seed":42,"store":false,
        "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},
                 {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}],
        "parallel_tool_calls":true,"tool_choice":"required","reasoning_effort":"medium"}"#;
    let reply = send(&svc, "/v1/chat/completions", body, None);
    assert_eq!(reply.status, 200, "{}", reply.output);
    let data = reply.output.strip_suffix("data: [DONE]\n\n").unwrap();
    let mut chunks: Vec<_> = data.split_terminator("\n\n").map(|s| j(s.strip_prefix("data: ").unwrap())).collect();
    let usage = chunks.pop().unwrap();
    assert!(usage.get("choices").unwrap().as_list().unwrap().is_empty());
    let counts = usage.get("usage").unwrap();
    assert_py_eq(counts.get("prompt_tokens_details").unwrap(), &j(r#"{"cached_tokens":2}"#));
    assert_py_eq(counts.get("total_tokens").unwrap(), &Value::Int(4));
    let mut ids = vec![];
    let mut args = [String::new(), String::new()];
    let mut reasoning = String::new();
    for (i, chunk) in chunks.iter().enumerate() {
        assert!(chunk.get("usage").unwrap().is_null());
        let choice = &chunk.get("choices").unwrap().as_list().unwrap()[0];
        let expected = (i + 1 == chunks.len()).then_some("tool_calls");
        assert_eq!(choice.get("finish_reason").and_then(Value::as_str), expected);
        let delta = choice.get("delta").unwrap();
        if let Some(text) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(text);
        }
        for call in delta.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
            let Some(Value::Int(index)) = call.get("index") else { panic!("missing index") };
            let function = call.get("function").unwrap();
            if let Some(id) = call.get("id").and_then(Value::as_str) {
                assert_eq!(*index as usize, ids.len());
                assert_eq!(call.get("type").and_then(Value::as_str), Some("function"));
                assert_eq!(function.get("name").and_then(Value::as_str), Some(["read", "ping"][ids.len()]));
                ids.push(id);
            }
            args[*index as usize].push_str(function.get("arguments").unwrap().as_str().unwrap());
        }
    }
    assert_eq!(reasoning, "plan");
    assert_ne!(ids[0], ids[1]);
    assert_py_eq(&j(&args[0]), &j(r#"{"path":"é.rs"}"#));
    assert_eq!(args[1], "{}");
}

#[test]
fn disconnect_cancels_the_job_and_releases_admission() {
    for cutoff in [0, 1] {
        let events = if cutoff == 0 { vec![] } else { completion() };
        let (svc, job) = fixture(events, "ok");
        let reply = send(&svc, "/v1/chat/completions", CHAT, Some(cutoff));
        assert_eq!(reply.status, 200);
        assert_eq!(reply.output.is_empty(), cutoff == 0);
        assert!(!reply.output.contains("[DONE]"));
        assert!(job.is_cancelled());
        let address = Some("local".to_owned());
        assert!(svc.admit_client(&address).unwrap().is_some());
    }
}

#[test]
fn qwen4_think_close_immediately_followed_by_tool_call_without_newline_parses_stream_and_json() {
    let output = concat!(
        "inspect file</think><tool_call>\n<function=read>\n<parameter=path>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>",
        "<tool_call><function=ping></function></tool_call>"
    );
    for stream in [false, true] {
        let job = QueueJob::new(completion());
        let backend = FakeBackend::new(Value::Int(4096)).with_submit(Submit::Job(job));
        let mut tokenizer = FakeTokenizer::new(vec![1, 2, 3]);
        tokenizer.flags.push("qwen4");
        tokenizer.text = output.into();
        let options = ServiceOptions { max_requests_per_client: 1, ..ServiceOptions::default() };
        let (svc, _) = service(backend, tokenizer, options);
        let body = format!(
            r#"{{"messages":[{{"role":"user","content":"edit"}}],"stream":{stream},"max_tokens":64,
               "tools":[{{"type":"function","function":{{"name":"read","parameters":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}}},
                        {{"type":"function","function":{{"name":"ping","parameters":{{"type":"object","properties":{{}}}}}}}}],
               "parallel_tool_calls":true,"enable_thinking":true}}"#
        );
        let reply = send(&svc, "/v1/chat/completions", &body, None);
        assert_eq!(reply.status, 200, "stream={stream}: {}", reply.output);
        if !stream {
            let doc = j(&reply.output);
            let choice = &doc.get("choices").unwrap().as_list().unwrap()[0];
            assert_eq!(choice.get("finish_reason").and_then(Value::as_str), Some("tool_calls"));
            let msg = choice.get("message").unwrap();
            assert_eq!(msg.get("reasoning_content").and_then(Value::as_str), Some("inspect file"));
            assert!(msg.get("content").unwrap().is_null());
            let calls = msg.get("tool_calls").unwrap().as_list().unwrap();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].get("function").unwrap().get("name").and_then(Value::as_str), Some("read"));
            assert_py_eq(
                &j(calls[0].get("function").unwrap().get("arguments").and_then(Value::as_str).unwrap()),
                &j(r#"{"path":"src/lib.rs"}"#),
            );
            assert_eq!(calls[1].get("function").unwrap().get("name").and_then(Value::as_str), Some("ping"));
            assert_eq!(calls[1].get("function").unwrap().get("arguments").and_then(Value::as_str), Some("{}"));
        } else {
            let data = reply.output.strip_suffix("data: [DONE]\n\n").unwrap();
            let chunks: Vec<_> = data.split_terminator("\n\n").map(|s| j(s.strip_prefix("data: ").unwrap())).collect();
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut names = vec![];
            let mut args = [String::new(), String::new()];
            for chunk in &chunks {
                let delta = chunk.get("choices").unwrap().as_list().unwrap()[0].get("delta").unwrap();
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                    reasoning.push_str(r);
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    content.push_str(c);
                }
                for call in delta.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
                    let Value::Int(idx) = call.get("index").unwrap() else { panic!("missing index") };
                    let f = call.get("function").unwrap();
                    if let Some(name) = f.get("name").and_then(Value::as_str) {
                        names.push(name.to_string());
                    }
                    if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                        args[*idx as usize].push_str(a);
                    }
                }
            }
            assert_eq!(reasoning, "inspect file");
            assert_eq!(content, "");
            assert_eq!(names, vec!["read", "ping"]);
            assert_py_eq(&j(&args[0]), &j(r#"{"path":"src/lib.rs"}"#));
            assert_eq!(args[1], "{}");
        }
    }
}

proptest::proptest! {
    #[test]
    fn adapted_streams_terminate_on_failure_or_disconnect(
        responses in proptest::bool::ANY, disconnect in proptest::bool::ANY,
        position in proptest::num::usize::ANY, client_error in proptest::bool::ANY, text in "[a-z水🦀]{1,24}",
    ) {
        let (route, body) = if responses {
            ("/v1/responses", r#"{"input":"test","stream":true,"max_output_tokens":16}"#)
        } else {
            ("/v1/messages", CHAT)
        };
        let mut events = completion();
        let output = format!("plan</think>{text}");
        let cutoff = if disconnect {
            // Choose a frame boundary, including the last write before completion, independent of envelope sizes.
            let (control, _) = fixture(completion(), &output);
            let full = send(&control, route, body, None);
            let starts: Vec<_> = full.output.match_indices("event: ").map(|(i, _)| i).collect();
            Some(starts[position % starts.len()])
        } else {
            let status = if client_error { 400 } else { 503 };
            events[1] = Value::Dict(crucible_server::dict! {"event" => "error", "error" => "test", "status" => status});
            events.drain(..position % 2);
            None
        };
        let (svc, job) = fixture(events, &output);
        let reply = send(&svc, route, body, cutoff);
        if let Some(bytes) = cutoff {
            assert_eq!(reply.output.len(), bytes);
        }
        assert_eq!(reply.status, 200, "{}", reply.output);
        assert!(job.is_cancelled());
        let address = Some("local".to_owned());
        assert!(svc.admit_client(&address).unwrap().is_some());
        let mut saw_error = false;
        for (i, frame) in reply.output.split_terminator("\n\n").enumerate() {
            assert!(!saw_error);
            let (event, data) = frame.split_once("\ndata: ").unwrap();
            let kind = event.strip_prefix("event: ").unwrap();
            let value = j(data);
            assert_eq!(value.get("type").and_then(Value::as_str), Some(kind));
            assert!(!matches!(kind, "message_stop" | "response.completed" | "response.incomplete"));
            if responses {
                assert_py_eq(value.get("sequence_number").unwrap(), &Value::Int(i as i64));
            }
            saw_error = kind == "error";
            if saw_error && responses {
                let code = if client_error { "invalid_request" } else { "server_error" };
                assert_eq!(value.get("code").and_then(Value::as_str), Some(code));
            } else if saw_error {
                let code = if client_error { "invalid_request_error" } else { "overloaded_error" };
                assert_eq!(value.get("error").unwrap().get("type").and_then(Value::as_str), Some(code));
            }
        }
        assert_eq!(saw_error, !disconnect);
    }
}
