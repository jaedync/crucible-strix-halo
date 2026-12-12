//! Exercise the HTTP handler, including adapters, without sockets or a model.
use super::*;
use crate::conn::Conn;
use crate::service::{Log, ServiceOptions};
use crate::traits::{Backend, Job, StreamState, Tokenizer};
use crucible_chat::{pyjson, qwen4};
use std::collections::VecDeque;
use std::sync::Mutex;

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
    writes: Vec<String>,
    logs: Vec<String>,
    submissions: Vec<(Vec<i64>, String)>,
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
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.record.0.lock().unwrap().writes.push(std::str::from_utf8(bytes).unwrap().into());
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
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
}

impl Tokenizer for Script {
    fn has(&self, _: &str) -> bool {
        false
    }
    fn flag(&self, name: &str) -> bool {
        name == "qwen4"
    }
    fn encode(&self, req: &Request) -> Res<Vec<i64>> {
        // A reversible ID per prompt byte makes a change in the rendered prompt observable.
        Ok(self.render_chat(req)?.bytes().map(i64::from).collect())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn render_chat(&self, req: &Request) -> Res<String> {
        let tools = req.render_tools.as_ref().unwrap_or(&req.tools);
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
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        Ok(Some(self.0.lock().unwrap().pop_front().expect("unexpected poll")))
    }
    fn cancel(&self) {}
}

impl Backend for Script {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let record = Value::Dict(dict! {"request" => request.to_value(), "options" => options.clone()});
        self.record.0.lock().unwrap().submissions.push((ids.to_vec(), pyjson::dumps(&record)));
        let mut events: VecDeque<_> =
            (0..self.pieces.len()).map(|i| Value::Dict(dict! {"event" => "token", "id" => i})).collect();
        events.push_back(Value::Dict(dict! {"event" => "done", "finish_reason" => "stop",
        "prompt_tokens" => ids.len(), "completion_tokens" => self.pieces.len()}));
        Ok(Arc::new(Events(Mutex::new(events))))
    }
}

fn post(path: &str, body: &Value, lenient: bool, pieces: &[&str]) -> Trace {
    let record = Arc::new(Recorder::default());
    {
        let engine =
            Arc::new(Script { record: record.clone(), pieces: pieces.iter().map(|s| s.to_string()).collect() });
        let opt = ServiceOptions { lenient_fields: lenient, ..Default::default() };
        let service = Service::new(engine.clone(), engine, opt, None, None, record.clone());
        let raw = pyjson::dumps(body).into_bytes();
        let incoming = Incoming {
            command: "POST".into(),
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
        Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
    }
    Arc::into_inner(record).unwrap().0.into_inner().unwrap()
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
