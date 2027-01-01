//! A synchronous engine and a recording connection. Each engine read starts one ITF step.
use crucible_chat::{inkling2 as ink, muse_glimmer as muse, nemochonk as nemo, pyjson};
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::{ApiError, Fail, Res};
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const STOP: i64 = 2;
const FIRST: i64 = 5000;
const ARGUMENTS: &str = r#"{"path":"a.py"}"#;
const CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>";
const SECOND: &str = "\n<tool_call>\n<function=read>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>";

/// The output IDs of a profile: name, ID and text. Only the text and the IDs reach the server.
fn pieces(profile: &str) -> Vec<(&'static str, i64, String)> {
    let mut texts: Vec<(&'static str, String)> =
        vec![("think", "Plan".into()), ("space", " ".into()), ("text", "水".into()), ("blank", String::new())];
    let mut marks: Vec<(&'static str, u32, &str)> = vec![];
    match profile {
        "plain" | "strict" => texts.extend([
            ("end", "</think>".into()),
            ("call", CALL.into()),
            ("call2", SECOND.into()),
            ("head", "<tool_call>\n<function=read>\n<parameter=path>\n".into()),
            ("arg", "a.py".into()),
            ("tail", "\n</parameter>\n</function>\n</tool_call>".into()),
        ]),
        "native" => {
            texts.extend([("name", "read".into()), ("body", ARGUMENTS.into())]);
            marks.extend([("begin", nemo::THINK, "[THINK]"), ("close", nemo::END_THINK, "[/THINK]")]);
            marks.extend([("mark", nemo::TOOL_CALLS, "[TOOL_CALLS]"), ("args", nemo::ARGS, "[ARGS]")]);
        }
        "inkling" => {
            let open = |kind: &str| format!("{}{}{kind}", ink::END_MESSAGE, ink::MESSAGE_MODEL);
            let invoke = format!(r#"{}{{"name":"read","args":{ARGUMENTS}}}"#, open(ink::CONTENT_INVOKE_TOOL_JSON));
            texts.extend([
                ("begin", open(ink::CONTENT_THINKING)),
                ("close", open(ink::CONTENT_TEXT)),
                ("call", format!("{invoke}{}", ink::END_MESSAGE)),
            ]);
        }
        "muse" => {
            let to = |name: &str| format!("{} to={name}{}", muse::START_ASSISTANT, muse::MESSAGE_TOKEN);
            let invoke = r#"<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a.py</atem:parameter></atem:invoke></atem:function_calls>"#;
            texts.extend([
                ("begin", to("self")),
                ("close", to("user")),
                ("call", format!("{}{invoke}{}", to("read"), muse::EOM_TOKEN)),
            ]);
        }
        other => panic!("unknown profile {other}"),
    }
    let texts = texts.into_iter().enumerate().map(|(i, (name, text))| (name, FIRST + i as i64, text));
    let marks = marks.into_iter().map(|(name, id, text)| (name, i64::from(id), text.to_owned()));
    texts.chain(marks).chain([("eos", STOP, String::new())]).collect()
}

fn flavor(profile: &str) -> &'static str {
    match profile {
        "native" => "nemochonk",
        "inkling" => "inkling2",
        "muse" => "muse_glimmer",
        _ => "qwen4",
    }
}

/// The request of a profile. A nonempty refused field asks for state or for a truncation that Crucible does not have.
pub(super) fn body(profile: &str, limit: i64, refused: &str, stream: bool) -> Value {
    let tool = dict! {"type" => "function", "name" => "read", "description" => "Read file", "parameters" => schema(),
    "strict" => profile == "strict"};
    let mut body = dict! {"model" => "crucible", "instructions" => "Guide", "input" => "Go", "stream" => stream,
    "max_output_tokens" => limit, "metadata" => dict! {"run" => "7"}, "temperature" => 0.5, "top_p" => 0.75,
    "reasoning" => dict! {"effort" => "high"}, "tools" => vec![Value::Dict(tool)], "store" => false,
    "background" => false, "previous_response_id" => Value::Null, "truncation" => "disabled"};
    let value = match refused {
        "" => return Value::Dict(body),
        "previous_response_id" => Value::str("resp_1"),
        "conversation" => Value::str("conv_1"),
        "prompt" => Value::Dict(dict! {"id" => "pmpt_1"}),
        "store" | "background" => Value::Bool(true),
        "truncation" => Value::str("auto"),
        other => panic!("unknown field {other}"),
    };
    body.insert(refused.into(), value);
    Value::Dict(body)
}
pub(super) fn schema() -> Value {
    pyjson::loads(r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#).unwrap()
}
pub(super) fn cached(profile: &str) -> i64 {
    match profile {
        "strict" | "muse" => 0,
        "native" => 5,
        _ => 2,
    }
}

#[derive(Debug)]
pub(super) struct Write {
    pub at: usize,
    pub bytes: String,
    /// The number of active requests when the bytes go out.
    pub listed: usize,
}
#[derive(Debug, Default)]
pub(super) struct Record {
    pub writes: Vec<Write>,
    pub status: Vec<(usize, u16)>,
    pub types: Vec<(usize, String)>,
    pub decoded: Vec<(usize, &'static str)>,
    /// The number of active requests at each engine call and at the end.
    pub listed: Vec<usize>,
    pub cancelled: bool,
    pub cursor: usize,
}
struct Engine {
    profile: String,
    pieces: Vec<(&'static str, i64, String)>,
    steps: Vec<String>,
    record: Mutex<Record>,
    service: OnceLock<Weak<Service>>,
    myself: Weak<Engine>,
}
impl Engine {
    fn service(&self) -> Arc<Service> {
        self.service.get().unwrap().upgrade().unwrap()
    }
    fn next(&self) -> &str {
        let listed = self.service().active_requests.list().len();
        let mut log = self.record.lock().unwrap();
        log.listed.push(listed);
        log.cursor += 1;
        // A refused request has no steps. If it reaches the engine, it fails.
        self.steps.get(log.cursor - 1).map_or("error", String::as_str)
    }
    fn cancel_api(&self) {
        assert!(self.service().active_requests.cancel(1));
    }
    fn piece(&self, id: i64) -> (&'static str, &str) {
        let (name, _, text) = self.pieces.iter().find(|(_, known, _)| *known == id).expect("a known ID");
        (name, text)
    }
    fn id(&self, name: &str) -> i64 {
        self.pieces.iter().find(|(known, _, _)| *known == name).unwrap_or_else(|| panic!("unknown token {name}")).1
    }
}
impl Backend for Engine {
    fn constraint_ready(&self) -> bool {
        self.profile == "strict"
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    // Cancel inside submit to exercise the check of a job that starts late.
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
    // An empty poll gives the idle check a chance to see a drop or a cancellation.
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
                "finish_reason" => reason, "cached_tokens" => cached(&self.profile)}
            }
            input => dict! {"event" => "token", "id" => self.id(input)},
        };
        Ok(Some(Value::Dict(event)))
    }
    fn cancel(&self) {
        self.record.lock().unwrap().cancelled = true;
    }
    fn turn(&self) -> Value {
        Value::Dict(dict! {"opened_cached" => cached(&self.profile)})
    }
}
impl Tokenizer for Engine {
    fn has(&self, name: &str) -> bool {
        name == "think_end_id"
    }
    fn flag(&self, name: &str) -> bool {
        name == flavor(&self.profile)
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
        Ok(vec![STOP])
    }
    fn think_end_id(&self) -> Value {
        self.pieces.iter().find(|(name, _, _)| *name == "end").map_or(Value::Null, |(_, id, _)| Value::Int(*id))
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        let (name, text) = self.piece(id);
        let mut log = self.record.lock().unwrap();
        let pos = log.cursor;
        log.decoded.push((pos, name));
        Ok(text.to_owned())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.piece(id).1).collect())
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
        let listed = self.0.service().active_requests.list().len();
        let mut log = self.0.record.lock().unwrap();
        let write = Write { at: log.cursor, bytes: String::from_utf8(bytes.into()).unwrap(), listed };
        log.writes.push(write);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        let pos = self.0.record.lock().unwrap().cursor;
        pos > 0 && self.0.steps.get(pos - 1).is_some_and(|step| step == "drop")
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

pub(super) fn run(profile: &str, body: &Value, steps: &[&str]) -> Record {
    let engine = Arc::new_cyclic(|weak| Engine {
        myself: weak.clone(),
        profile: profile.into(),
        pieces: pieces(profile),
        steps: steps.iter().map(|s| s.to_string()).collect(),
        record: Mutex::default(),
        service: OnceLock::new(),
    });
    let bytes = pyjson::dumps(body).into_bytes();
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), bytes.len().to_string()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: "/v1/responses".into(), headers: Some(headers) };
    let opts = ServiceOptions { thinking_answer_room: Some(0), tool_call_retry: false, ..Default::default() };
    let service = Arc::new(Service::new(engine.clone(), engine.clone(), opts, None, None, engine.clone()));
    engine.service.set(Arc::downgrade(&service)).unwrap();
    let wire = Wire {
        conn: Box::new(Client(engine.clone(), bytes)),
        response_started: false,
        close_connection: false,
        last_write: 0.0,
        jobs: vec![],
        client_request_id: None,
        log: engine.clone(),
        canary: false,
    };
    Handler::new(&service, wire, incoming).dispatch_raising().unwrap();
    let listed = service.active_requests.list().len();
    let mut log = std::mem::take(&mut *engine.record.lock().unwrap());
    log.listed.push(listed);
    log
}

/// Print the bytes of a schedule, for example "plain 10 admit think end text eos finish".
#[test]
#[ignore = "print SSE and JSON for the schedules in RESPONSES_PROBE, one in each line"]
fn probe() {
    for line in std::env::var("RESPONSES_PROBE").unwrap().lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        let limit = words[1].parse().unwrap();
        for stream in [true, false] {
            let log = run(words[0], &body(words[0], limit, "", stream), &words[2..]);
            println!("== {line} stream={stream} status={:?} listed={:?}", log.status, log.listed);
            log.writes.iter().for_each(|write| println!("{} {}", write.at, write.bytes));
        }
    }
}
