//! A synchronous engine and a recording connection. Each engine read starts one ITF step.
use crucible_chat::{
    nemochonk::{END_THINK, EOS, SPECIALS, THINK},
    pyjson,
};
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>";
const SECOND: &str = "\n<tool_call>\n<function=read>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>";
const PIECES: &[(&str, &str)] = &[
    ("eos", ""),
    ("think", "Plan"),
    ("end", "</think>"),
    ("text", "水"),
    ("call", CALL),
    ("head", "<tool_call>\n<function=read>\n<parameter=path>\n"),
    ("arg", "a.py"),
    ("tail", "\n</parameter>\n</function>\n</tool_call>"),
    ("call2", SECOND),
    ("stop", "STOP"),
    ("space", " "),
    ("final", "</think>水STOP"),
];
fn token(name: &str) -> i64 {
    match name {
        "begin" => THINK.into(),
        "close" => END_THINK.into(),
        "eos" => EOS.into(),
        _ => {
            i64::from(SPECIALS)
                + PIECES.iter().position(|(n, _)| *n == name).unwrap_or_else(|| panic!("unknown token {name}")) as i64
        }
    }
}
fn piece(id: i64) -> (&'static str, &'static str) {
    match id as u32 {
        THINK => ("begin", "[THINK]"),
        END_THINK => ("close", "[/THINK]"),
        EOS => ("eos", ""),
        other => PIECES[(other - SPECIALS) as usize],
    }
}

pub(super) fn body(profile: &str, stream: bool) -> Value {
    let limit = match profile {
        "last" | "cut" => 2,
        _ => 10,
    };
    let display = if profile == "omit" { "omitted" } else { "summarized" };
    let mut thinking = dict! {"type" => "enabled", "display" => display};
    if matches!(profile, "last" | "forced") {
        thinking.insert("budget_tokens".into(), Value::Int(1));
    }
    let schema =
        pyjson::loads(r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#).unwrap();
    let tool = dict! {"name" => "read", "description" => "Read file", "input_schema" => schema,
    "strict" => matches!(profile, "eager" | "buffer"), "eager_input_streaming" => profile != "buffer"};
    Value::Dict(dict! {"model" => "crucible", "system" => "Guide", "max_tokens" => limit as i64, "stream" => stream,
    "messages" => vec![Value::Dict(dict! {"role" => "user", "content" => "Go"})],
    "thinking" => thinking, "tool_choice" => dict! {"type" => "auto", "disable_parallel_tool_use" => false},
    "tools" => vec![Value::Dict(tool)], "stop_sequences" => vec![Value::str("STOP")]})
}

#[derive(Debug, Default)]
pub(super) struct Record {
    pub writes: Vec<(usize, String)>,
    pub status: Vec<(usize, u16)>,
    pub types: Vec<(usize, String)>,
    pub decoded: Vec<(usize, &'static str)>,
    pub cancelled: bool,
    pub cursor: usize,
}
struct Engine {
    profile: String,
    steps: Vec<String>,
    record: Mutex<Record>,
    service: OnceLock<Weak<Service>>,
    myself: Weak<Engine>,
}
impl Engine {
    fn next(&self) -> &str {
        let mut log = self.record.lock().unwrap();
        let index = log.cursor;
        log.cursor += 1;
        &self.steps[index]
    }
    fn cancel_api(&self) {
        let service = self.service.get().unwrap().upgrade().unwrap();
        assert!(service.active_requests.cancel(1));
    }
    fn cached(&self) -> i64 {
        match self.profile.as_str() {
            "omit" => 5,
            "buffer" => 0,
            _ => 2,
        }
    }
}
impl Backend for Engine {
    fn constraint_ready(&self) -> bool {
        matches!(self.profile.as_str(), "eager" | "buffer")
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    // handler.rs:1010-1030. Cancel inside submit to exercise the late job check.
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        match self.next() {
            "cancel" => self.cancel_api(),
            "drop" => return Err(Fail::Gone("ConnectionResetError")),
            "error" => return Err(ApiError::status("The engine request failed.", 503).into()),
            "admit" => (),
            other => panic!("unexpected submission {other}"),
        }
        Ok(self.myself.upgrade().unwrap())
    }
}
impl Job for Engine {
    // handler.rs:177-221,622-627. An empty poll gives idle a chance to observe a drop or cancellation.
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        let event = match self.next() {
            "cancel" => {
                self.cancel_api();
                return Ok(None);
            }
            "drop" => return Ok(None),
            "error" => dict! {"event" => "error"},
            "finish" => {
                let log = self.record.lock().unwrap();
                let reason = if log.decoded.last().is_some_and(|(_, t)| *t == "eos") { "stop" } else { "length" };
                dict! {"event" => "done", "prompt_tokens" => 5i64, "completion_tokens" => log.decoded.len() as i64,
                "finish_reason" => reason, "cached_tokens" => self.cached()}
            }
            input => dict! {"event" => "token", "id" => token(input)},
        };
        Ok(Some(Value::Dict(event)))
    }
    fn cancel(&self) {
        self.record.lock().unwrap().cancelled = true;
    }
    fn turn(&self) -> Value {
        Value::Dict(dict! {"opened_cached" => self.cached()})
    }
}
impl Tokenizer for Engine {
    fn has(&self, name: &str) -> bool {
        matches!(name, "think_close_ids" | "think_end_id")
    }
    fn flag(&self, name: &str) -> bool {
        name == if self.profile == "native" { "nemochonk" } else { "qwen4" }
    }
    fn encode(&self, _: &Request) -> Res<Vec<i64>> {
        Ok(vec![11; 5])
    }
    fn render_chat(&self, _: &Request) -> Res<String> {
        Ok("Go".into())
    }
    fn encode_images(&self, _: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        unreachable!()
    }
    fn stream(&self) -> Res<StreamState> {
        Ok(Value::Null.into())
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![token("eos")])
    }
    fn think_end_id(&self) -> Value {
        Value::Int(token(if self.profile == "last" { "final" } else { "end" }))
    }
    // handler/tests/thinking_loop_guard.rs:61-71. Include an ID after the stop to detect late reads.
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Ok(if self.profile == "last" {
            vec![token("final")]
        } else {
            ["end", "text", "stop", "text"].map(token).to_vec()
        })
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        let mut log = self.record.lock().unwrap();
        let pos = log.cursor;
        let (name, bytes) = piece(id);
        log.decoded.push((pos, name));
        Ok(bytes.to_owned())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| piece(id).1).collect())
    }
}
impl Log for Engine {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}
struct Client(Arc<Engine>, Vec<u8>);
impl Conn for Client {
    fn send_response(&mut self, code: u16) {
        let mut log = self.0.record.lock().unwrap();
        let pos = log.cursor;
        log.status.push((pos, code));
    }
    fn send_header(&mut self, name: &str, value: &str) {
        if name == "Content-Type" {
            let mut log = self.0.record.lock().unwrap();
            let pos = log.cursor;
            log.types.push((pos, value.into()));
        }
    }
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        let mut log = self.0.record.lock().unwrap();
        let pos = log.cursor;
        log.writes.push((pos, String::from_utf8(bytes.into()).unwrap()));
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        let pos = self.0.record.lock().unwrap().cursor;
        pos > 0 && self.0.steps[pos - 1] == "drop"
    }
    fn read_body(&mut self, _: usize) -> Res<Vec<u8>> {
        Ok(std::mem::take(&mut self.1))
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

fn engine(profile: &str, steps: &[&str]) -> Arc<Engine> {
    Arc::new_cyclic(|weak| Engine {
        myself: weak.clone(),
        profile: profile.into(),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        record: Mutex::default(),
        service: OnceLock::new(),
    })
}

pub(super) fn run(profile: &str, steps: &[&str], stream: bool) -> Record {
    let engine = engine(profile, steps);
    let bytes = pyjson::dumps(&body(profile, stream)).into_bytes();
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), bytes.len().to_string()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: "/v1/messages".into(), headers: Some(headers) };
    dispatch(&engine, Box::new(Client(engine.clone(), bytes)), incoming)
}

fn dispatch(engine: &Arc<Engine>, conn: Box<dyn Conn>, incoming: Incoming) -> Record {
    let opts = ServiceOptions { thinking_answer_room: Some(0), tool_call_retry: false, ..Default::default() };
    let service = Arc::new(Service::new(engine.clone(), engine.clone(), opts, None, None, engine.clone()));
    engine.service.set(Arc::downgrade(&service)).unwrap();
    let wire = Wire {
        conn,
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: engine.clone(),
        canary: false,
    };
    let mut handler = Handler::new(&service, wire, incoming);
    handler.dispatch_raising().unwrap();
    assert!(service.active_requests.list().is_empty());
    std::mem::take(&mut *engine.record.lock().unwrap())
}

// The manual probe uses the same HTTP head reader and socket implementation as listener.rs:523-556.
// It prints the response, so a later production fix does not turn the finding into a requirement.
#[test]
#[ignore = "print SSE and JSON over loopback for the shortest counterexample"]
fn live_probe() {
    use crucible_server::conn::{read_head, HeadRead, TcpConn};
    use std::io::{Read, Write};
    use std::net::{Ipv4Addr, TcpListener, TcpStream};

    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    for profile in ["visible", "omit"] {
        for stream in [true, false] {
            let input = pyjson::dumps(&body(profile, stream));
            let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let mut conn = TcpConn::new(listener.accept().unwrap().0, Box::new(|_| {})).unwrap();
            write!(client, "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{input}", input.len()).unwrap();
            let HeadRead::Ok(h) = read_head(&mut conn.reader).unwrap() else { panic!("bad request head") };
            conn.request_version = h.version;
            let incoming = Incoming { command: h.command, path: h.path, headers: h.headers };
            let host = engine(profile, &["admit", "space", "end", "stop"]);
            let record = dispatch(&host, Box::new(conn), incoming);
            let mut reply = String::new();
            client.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
            println!("{profile} stream={stream} {:?}\n{reply}", record.decoded);
        }
    }
}
