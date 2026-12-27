//! CRUCIBLE_EXACT=1 turns off both stages of the thinking loop guard and the tool loop guard. The variable belongs to the
//! process, so this file has one test and its own binary.
mod e1_common;

use crucible_server::api::{validate_request, ValidateOptions};
use crucible_server::conn::{Conn, Headers};
use crucible_server::dict;
use crucible_server::error::Res;
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Service, ServiceOptions, StderrLog};
use crucible_server::traits::{StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::Value;
use e1_common::fakes::{FakeBackend, FakeTokenizer, Lines, QueueJob, Submit};
use std::sync::{Arc, Mutex};

/// Token 0 opens a call, and each other token is one word of its argument.
struct Words;

impl Words {
    fn text(token: i64) -> String {
        match token {
            0 => "<tool_call>\n<function=read>\n<parameter=path>\n".into(),
            word => format!("word{word} "),
        }
    }
}

impl Tokenizer for Words {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![1, 2])
    }
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        Ok((self.encode(request)?, vec![]))
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok(String::new())
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(StreamState::Value(Value::Null))
    }
    fn step(&self, _: &StreamState, token: i64) -> Res<String> {
        Ok(Self::text(token))
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| Self::text(id)).collect())
    }
}

struct Client(Vec<u8>, Arc<Mutex<Vec<u8>>>);

impl Conn for Client {
    fn send_response(&mut self, status: u16) {
        assert_eq!(status, 200);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        self.1.lock().unwrap().extend_from_slice(data);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Ok(std::mem::take(&mut self.0))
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

const TOKENS: usize = 2500;
const BODY: &str = r#"{"messages":[{"role":"user","content":"Read"}],"max_tokens":2500,"seed":3,"enable_thinking":false,
    "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}}]}"#;

/// One chat reply over HTTP, whose call writes the same 10 words until the token limit: the usage, the finish reason
/// with the text, the log lines, and whether the server stopped the engine.
fn looped_call(guard: bool) -> (Value, String, Vec<String>, bool) {
    let mut events: Vec<Value> = std::iter::once(0)
        .chain((1..=10).cycle())
        .take(TOKENS)
        .map(|id: i64| Value::Dict(dict! {"event" => "token", "id" => id}))
        .collect();
    events.push(Value::Dict(dict! {"event" => "done", "finish_reason" => "length", "prompt_tokens" => 2i64,
    "completion_tokens" => TOKENS as i64}));
    let job = QueueJob::new(events);
    let lines = Arc::new(Lines::default());
    let options = ServiceOptions { tool_loop_guard: guard, ..Default::default() };
    let backend = Arc::new(FakeBackend::new(Value::Int(4096)).with_submit(Submit::Job(job.clone())));
    let service = Service::new(backend, Arc::new(Words), options, None, None, lines.clone());
    let written = Arc::new(Mutex::new(vec![]));
    let headers = [("Content-Type", "application/json".to_string()), ("Content-Length", BODY.len().to_string())];
    let incoming = Incoming {
        command: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Some(Headers::new(headers.map(|(name, value)| (name.into(), value)).to_vec())),
    };
    let wire = Wire {
        conn: Box::new(Client(BODY.into(), written.clone())),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: lines.clone(),
        canary: false,
    };
    Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
    let reply = e1_common::j(std::str::from_utf8(&written.lock().unwrap()).unwrap());
    let choice = &reply.get("choices").and_then(Value::as_list).unwrap()[0];
    let usage = reply.get("usage").unwrap().clone();
    let stopped = !job.events.lock().unwrap().is_empty();
    (usage, e1_common::dumps(choice), lines.emitted(), stopped)
}

#[test]
fn exact_mode_turns_the_loop_guards_off() {
    let service = Service::new(
        Arc::new(FakeBackend::new(Value::Int(4096))),
        Arc::new(FakeTokenizer::new(vec![1, 2])),
        ServiceOptions::default(),
        None,
        None,
        Arc::new(StderrLog),
    );
    let validate = |body: &str| {
        let body = crucible_chat::pyjson::loads(body).unwrap();
        validate_request(&body, "chat", &ValidateOptions::new("crucible")).unwrap()
    };
    let request = validate(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2048,"enable_thinking":true}"#);
    for (value, active) in [(None, true), (Some("0"), true), (Some("1"), false), (Some(" 1 "), false)] {
        match value {
            Some(value) => std::env::set_var("CRUCIBLE_EXACT", value),
            None => std::env::remove_var("CRUCIBLE_EXACT"),
        }
        assert_eq!(service.thinking_loop_guard_active(&request), active, "{value:?}");
        assert_eq!(service.tool_loop_guard_active(&request), active, "{value:?}");
        let fixed = Request { ignore_eos: true, ..request.clone() };
        assert!(!service.tool_loop_guard_active(&fixed), "a fixed number of tokens");

        // The whole reply: with the guard off by either switch, the loop runs to the token limit as before.
        let (usage, choice, log, stopped) = looped_call(true);
        let guarded = log.iter().any(|line| line.starts_with("crucible_tool_loop_guard "));
        let invalid = usage.get("tool_call_invalid").and_then(Value::as_str);
        assert_eq!((guarded, stopped), (active, active), "{value:?} {log:?}");
        assert_eq!(invalid, Some(if active { "tool_call_loop" } else { "incomplete_call" }), "{value:?}");
        let (off_usage, off_choice, off_log, _) = looped_call(false);
        assert!(!off_log.iter().any(|line| line.starts_with("crucible_tool_loop_guard ")));
        let same = choice == off_choice && e1_common::dumps(&usage) == e1_common::dumps(&off_usage);
        assert_eq!(same, !active, "{value:?}");
    }
}
