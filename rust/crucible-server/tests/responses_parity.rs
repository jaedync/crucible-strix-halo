//! POST /v1/responses must return the same items in SSE and JSON for the same output IDs.
//! Random token orders drive Handler in both formats for six model families. A client folds the events on its own.
use crucible_chat::{inkling2 as ink, muse_glimmer as muse, nemochonk as nemo, pyjson, tools::hy4};
use crucible_server::conn::{Conn, Headers};
use crucible_server::error::Res;
use crucible_server::handler::{Handler, Incoming};
use crucible_server::request::Request;
use crucible_server::service::{Log, Service, ServiceOptions};
use crucible_server::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crucible_server::wire::Wire;
use crucible_server::{dict, Dict, Value};
use proptest::prelude::*;
use std::sync::{Arc, Mutex, Weak};

const STOP: i64 = 2;
const FIRST: i64 = 5000;
const JOINED: i64 = 90_000;
const FAMILIES: [&str; 6] = ["qwen4", "glm5next", "hy4", "inkling2", "muse_glimmer", "nemochonk"];

/// The output IDs of a family with their text. The last one ends the turn.
fn pieces(family: &str) -> Vec<(i64, String)> {
    let mut texts: Vec<String> = ["Plan", " ", "\n\n", "text", "水"].map(str::to_owned).to_vec();
    let mut controls = vec![];
    match family {
        "qwen4" => texts.extend(
            [
                "</think>",
                "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
                "<tool_call>\n<function=read>\n<parameter=path>\n",
                "\n</parameter>\n</function>\n</tool_call>",
            ]
            .map(str::to_owned),
        ),
        "glm5next" => texts.extend(
            [
                "</think>",
                "<tool_call>read<arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>",
                "<tool_call>read<arg_key>path</arg_key><arg_value>",
                "</arg_value></tool_call>",
            ]
            .map(str::to_owned),
        ),
        "hy4" => {
            let (key, end) = (format!("{}path{}", hy4::ARG_KEY, hy4::ARG_KEY_END), hy4::ARG_VALUE_END);
            let head = format!("{}{}read{key}{}", hy4::CALLS, hy4::CALL, hy4::ARG_VALUE);
            let tail = format!("{end}{}{}", hy4::CALL_END, hy4::CALLS_END);
            texts.extend([hy4::THINK_END.to_owned(), format!("{head}a.py{tail}"), head, tail]);
        }
        "inkling2" => {
            texts.extend([r#"{"name":"read","args":{"path":"a.py"}}"#.into(), r#"{"name":"read","args":"#.into()]);
            controls.push((i64::from(ink::END_MESSAGE_ID), ink::END_MESSAGE.to_owned()));
            for (i, kind) in [ink::CONTENT_THINKING, ink::CONTENT_TEXT, ink::CONTENT_INVOKE_TOOL_JSON].iter().enumerate() {
                controls.push((JOINED + i as i64, format!("{}{kind}", ink::MESSAGE_MODEL)));
            }
        }
        "muse_glimmer" => {
            let call = r#"<atem:function_calls><atem:invoke name="read"><atem:parameter name="path">a.py</atem:parameter></atem:invoke></atem:function_calls>"#;
            texts.extend(
                [("self", ""), ("user", ""), ("read", call)]
                    .map(|(to, body)| format!("{} to={to}{}{body}", muse::START_ASSISTANT, muse::MESSAGE_TOKEN)),
            );
            controls.push((i64::from(muse::EOM_TOKEN_ID), muse::EOM_TOKEN.to_owned()));
        }
        "nemochonk" => {
            // An ID can decode to no text, for example a part of a character.
            texts.extend(["read", r#"{"path":"a.py"}"#, r#"{"path":"#, ""].map(str::to_owned));
            let marks = [(nemo::THINK, "[THINK]"), (nemo::END_THINK, "[/THINK]"), (nemo::TOOL_CALLS, "[TOOL_CALLS]")];
            controls.extend(marks.map(|(id, text)| (i64::from(id), text.to_owned())));
            controls.push((i64::from(nemo::ARGS), "[ARGS]".into()));
        }
        other => panic!("unknown family {other}"),
    }
    let mut all: Vec<(i64, String)> = texts.into_iter().enumerate().map(|(i, text)| (FIRST + i as i64, text)).collect();
    all.append(&mut controls);
    all.push((STOP, String::new()));
    all
}

struct Engine {
    family: &'static str,
    pieces: Vec<(i64, String)>,
    ids: Vec<i64>,
    reason: &'static str,
    strict: bool,
    next: Mutex<usize>,
    sent: Mutex<Vec<u8>>,
    myself: Weak<Engine>,
}

impl Engine {
    fn text(&self, id: i64) -> &str {
        &self.pieces.iter().find(|(known, _)| *known == id).expect("a known ID").1
    }
}

impl Backend for Engine {
    fn constraint_ready(&self) -> bool {
        self.strict
    }
    fn context(&self) -> Value {
        Value::Int(4096)
    }
    fn submit(&self, _: &[i64], _: &Request, _: &Dict) -> Res<JobRef> {
        Ok(self.myself.upgrade().expect("engine"))
    }
}

impl Job for Engine {
    fn next_event(&self, _: f64) -> Res<Option<Value>> {
        let mut next = self.next.lock().expect("lock");
        let event = match self.ids.get(*next) {
            Some(id) => dict! {"event" => "token", "id" => *id},
            None => dict! {"event" => "done", "prompt_tokens" => 5i64, "completion_tokens" => self.ids.len() as i64,
            "finish_reason" => self.reason, "cached_tokens" => 2i64},
        };
        *next += 1;
        Ok(Some(Value::Dict(event)))
    }
    fn cancel(&self) {}
    fn turn(&self) -> Value {
        Value::Dict(dict! {"opened_cached" => 2i64})
    }
}

impl Tokenizer for Engine {
    fn has(&self, name: &str) -> bool {
        name == "think_end_id"
    }
    fn flag(&self, name: &str) -> bool {
        name == self.family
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
        let end = self.pieces.iter().find(|(_, text)| text.starts_with("</think"));
        end.map_or(Value::Null, |(id, _)| Value::Int(*id))
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        Ok(self.text(id).to_owned())
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| self.text(id)).collect())
    }
}

impl Log for Engine {
    fn emit(&self, _: &str) {}
    fn stderr(&self, _: &str) {}
}

struct Client(Arc<Engine>, Vec<u8>);

impl Conn for Client {
    fn send_response(&mut self, code: u16) {
        assert_eq!(code, 200);
    }
    fn send_header(&mut self, _: &str, _: &str) {}
    fn end_headers(&mut self) -> Res<()> {
        Ok(())
    }
    fn write(&mut self, bytes: &[u8]) -> Res<()> {
        self.0.sent.lock().expect("lock").extend_from_slice(bytes);
        Ok(())
    }
    fn client_gone(&mut self) -> bool {
        false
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

#[derive(Clone, Debug)]
struct Case {
    family: &'static str,
    ids: Vec<i64>,
    reason: &'static str,
    tools: bool,
    strict: bool,
}

/// The bytes that a client gets for one request.
fn send(case: &Case, stream: bool) -> String {
    let engine = Arc::new_cyclic(|myself| Engine {
        family: case.family,
        pieces: pieces(case.family),
        ids: case.ids.clone(),
        reason: case.reason,
        strict: case.strict,
        next: Mutex::new(0),
        sent: Mutex::default(),
        myself: myself.clone(),
    });
    let mut body = dict! {"model" => "crucible", "input" => "Go", "max_output_tokens" => 64i64, "stream" => stream,
    "reasoning" => dict! {"effort" => "high"}};
    if case.tools {
        let schema = r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#;
        let tool = dict! {"type" => "function", "name" => "read", "parameters" => pyjson::loads(schema).unwrap(),
        "strict" => case.strict};
        body.insert("tools".into(), Value::List(vec![Value::Dict(tool)]));
    }
    let bytes = pyjson::dumps(&Value::Dict(body)).into_bytes();
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), bytes.len().to_string()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: "/v1/responses".into(), headers: Some(headers) };
    let opts = ServiceOptions { thinking_answer_room: Some(0), tool_call_retry: false, ..Default::default() };
    let service = Arc::new(Service::new(engine.clone(), engine.clone(), opts, None, None, engine.clone()));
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
    assert!(service.active_requests.list().is_empty());
    let sent = std::mem::take(&mut *engine.sent.lock().expect("lock"));
    String::from_utf8(sent).unwrap()
}

fn word<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or_else(|| panic!("missing {key} in {}", pyjson::dumps(value)))
}

fn number(value: &Value, key: &str) -> usize {
    crucible_server::pyval::as_int(value.get(key)).unwrap_or_else(|| panic!("missing {key}")) as usize
}

/// One item as (type, status, text), in the order of the output.
type Items = Vec<(String, String, String)>;

fn items(response: &Value) -> Items {
    let output = response.get("output").and_then(Value::as_list).expect("output");
    let read = |item: &Value| {
        let part = item.get("content").and_then(|content| content.as_list()?.first());
        let text = part.map_or_else(|| word(item, "arguments"), |part| word(part, "text"));
        (word(item, "type").to_owned(), word(item, "status").to_owned(), text.to_owned())
    };
    output.iter().map(read).collect()
}

/// Fold the events as a client does, then compare them with the terminal response.
fn fold(raw: &str) -> Value {
    let mut joined: Vec<String> = vec![];
    let (mut done, mut terminal) = (0, None);
    for (sequence, frame) in raw.trim_end().split("\n\n").enumerate() {
        assert!(terminal.is_none(), "an event follows the terminal event: {raw}");
        let (name, data) = frame.split_once("\ndata: ").expect("one frame");
        let event = pyjson::loads(data).unwrap();
        assert_eq!(name.strip_prefix("event: "), Some(word(&event, "type")));
        assert_eq!(number(&event, "sequence_number"), sequence, "{raw}");
        match word(&event, "type") {
            "response.output_item.added" => {
                assert_eq!(number(&event, "output_index"), joined.len());
                joined.push(String::new());
            }
            "response.output_item.done" => {
                assert_eq!(number(&event, "output_index"), done);
                done += 1;
            }
            "response.completed" | "response.incomplete" => terminal = event.get("response").cloned(),
            kind if kind.ends_with(".delta") => {
                let index = number(&event, "output_index");
                assert!(index >= done, "a delta follows the end of its item: {raw}");
                joined[index].push_str(word(&event, "delta"));
            }
            _ => {}
        }
    }
    let terminal = terminal.expect("a terminal event");
    let texts: Vec<String> = items(&terminal).into_iter().map(|(_, _, text)| text).collect();
    assert_eq!((joined, done), (texts.clone(), texts.len()), "{raw}");
    terminal
}

/// The items of the JSON reply, after a check that the stream has the same ones.
fn same_reply(case: &Case) -> Items {
    let stream = fold(&send(case, true));
    let reply = pyjson::loads(&send(case, false)).unwrap();
    let (mut sent, whole) = (items(&stream), items(&reply));
    // A thought that ends with a call gives the call when the answer is blank. The stream already sent the blank.
    let has = |kind: &str, part: &str| whole.iter().any(|item| item.0 == kind && item.2.contains(part));
    if has("reasoning", "tool_call") && has("function_call", "") && !has("message", "") {
        sent.retain(|(kind, _, text)| kind != "message" || !text.trim().is_empty());
    }
    let json = |value: &Value, key: &str| pyjson::dumps(value.get(key).unwrap());
    let usage = json(&reply, "usage");
    assert_eq!(json(&stream, "usage"), usage, "{case:?}");
    // The client already has the arguments of a constrained call that fails later. The JSON reply can still
    // return its source text.
    let cut_call = sent.last().is_some_and(|(kind, status, _)| kind == "function_call" && status == "incomplete");
    if !(case.strict && cut_call && usage.contains(r#""tool_call_fallback": true"#)) {
        assert_eq!(sent, whole, "{case:?}");
        for key in ["status", "incomplete_details"] {
            assert_eq!(json(&stream, key), json(&reply, key), "{case:?}");
        }
    }
    whole
}

fn ids(family: &str, texts: &[&str]) -> Vec<i64> {
    let all = pieces(family);
    let find = |text: &&str| all.iter().find(|(_, known)| known == text).unwrap_or_else(|| panic!("no piece {text:?}")).0;
    texts.iter().map(find).collect()
}

fn check(family: &'static str, texts: &[&str], expected: &[(&str, &str, &str)]) {
    let case = Case { family, ids: ids(family, texts), reason: "length", tools: true, strict: false };
    let expected: Items = expected.iter().map(|&(a, b, c)| (a.into(), b.into(), c.into())).collect();
    assert_eq!(same_reply(&case), expected, "{case:?}");
}

#[test]
fn a_thought_after_text_keeps_its_place() {
    let expected = [("message", "completed", "text"), ("reasoning", "incomplete", "Plan")];
    check("nemochonk", &["text", "[THINK]", "Plan"], &expected);
    check("inkling2", &["text", &format!("{}{}", ink::MESSAGE_MODEL, ink::CONTENT_THINKING), "Plan"], &expected);
    check("muse_glimmer", &["text", "<|start|>assistant to=self<|message|>", "Plan"], &expected);
}

#[test]
fn a_thought_without_text_is_not_an_item() {
    let open = ["[THINK]", "Plan", "[/THINK]", "text", "[THINK]", ""];
    let expected = [("reasoning", "completed", "Plan"), ("message", "incomplete", "text")];
    check("nemochonk", &open, &expected);
    // The stream keeps one message open across the empty thought.
    let expected = [("reasoning", "completed", "Plan"), ("message", "incomplete", "text水")];
    check("nemochonk", &[&open[..], &["[/THINK]", "水"]].concat(), &expected);
}

#[test]
fn a_whole_call_at_the_token_limit_is_completed() {
    let call = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>";
    let arguments = r#"{"path":"a.py"}"#;
    check("qwen4", &["</think>", call], &[("function_call", "completed", arguments)]);
    let expected = [("function_call", "completed", arguments), ("message", "incomplete", "text")];
    check("qwen4", &["</think>", call, "text"], &expected);
}

#[test]
fn a_thought_keeps_its_outer_whitespace() {
    for (family, end) in [("qwen4", "</think>"), ("glm5next", "</think>"), ("hy4", hy4::THINK_END)] {
        // Every family drops the newlines before a thought. Any other whitespace is a part of it.
        check(family, &["\n\n", " ", end], &[("reasoning", "incomplete", " ")]);
        let expected = [("reasoning", "completed", " Plan\n\n"), ("message", "incomplete", "text")];
        check(family, &[" ", "Plan", "\n\n", end, "text"], &expected);
    }
}

fn cases() -> impl Strategy<Value = Case> {
    let picks = prop::collection::vec(any::<prop::sample::Index>(), 0..8);
    (prop::sample::select(FAMILIES.to_vec()), picks, 0..3usize, any::<bool>(), any::<bool>()).prop_map(
        |(family, picks, end, tools, strict)| {
            let all = pieces(family);
            let mut ids: Vec<i64> = picks.iter().map(|pick| all[pick.index(all.len() - 1)].0).collect();
            if end == 0 {
                ids.push(STOP);
            }
            Case { family, ids, reason: if end == 1 { "length" } else { "stop" }, tools, strict: strict && tools }
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 1500, failure_persistence: None, ..Default::default() })]
    #[test]
    fn stream_and_json_return_the_same_items(case in cases()) {
        same_reply(&case);
    }
}
