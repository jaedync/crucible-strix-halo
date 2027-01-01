//! POST /v1/responses must return the same items in SSE and JSON for the same output IDs.
//! Random token orders drive Handler in both formats for seven model families. A client folds the events on its own.
use crucible_chat::{
    deepseekv41 as dsml, inkling2 as ink, muse_glimmer as muse, nemochonk as nemo, pyjson, tools::hy4,
};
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
const FAMILIES: [&str; 7] = ["qwen4", "glm5next", "hy4", "deepseekv41", "inkling2", "muse_glimmer", "nemochonk"];
/// The mark of a DeepSeek call is an ID of its own.
const DSML: i64 = 7;
const DSML_HEAD: [&str; 9] = [
    "<",
    dsml::DSML,
    " calls>\n",
    "<",
    dsml::DSML,
    " invoke name=\"read\">\n",
    "<",
    dsml::DSML,
    " parameter name=\"path\" string=\"true\">",
];
const DSML_TAIL: [&str; 9] =
    ["</", dsml::DSML, " parameter>\n", "</", dsml::DSML, " invoke>\n", "</", dsml::DSML, " calls>"];

/// A part of a character: a stream holds it, and only the end of the output gives its replacement text.
const CUT: i64 = 3;
const CUT_TEXT: &str = "\u{fffd}";

/// The output IDs of a family with their text. The last one ends the turn.
fn pieces(family: &str) -> Vec<(i64, String)> {
    let mut texts: Vec<String> = ["Plan", " ", "\n\n", "text", "水", "<"].map(str::to_owned).to_vec();
    let mut controls = vec![];
    match family {
        "qwen4" => texts.extend(
            [
                "</think>",
                "<tool_call>",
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
        "deepseekv41" => {
            let parts = ["</think>", "a.py"].into_iter().chain(DSML_HEAD).chain(DSML_TAIL);
            for text in parts.filter(|&text| text != dsml::DSML) {
                if !texts.iter().any(|known| known == text) {
                    texts.push(text.to_owned());
                }
            }
            controls.push((DSML, dsml::DSML.to_owned()));
        }
        "inkling2" => {
            texts.extend([r#"{"name":"read","args":{"path":"a.py"}}"#.into(), r#"{"name":"read","args":"#.into()]);
            controls.push((i64::from(ink::END_MESSAGE_ID), ink::END_MESSAGE.to_owned()));
            for (i, kind) in
                [ink::CONTENT_THINKING, ink::CONTENT_TEXT, ink::CONTENT_INVOKE_TOOL_JSON].iter().enumerate()
            {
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
        Value::Int(1 << 16)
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
    fn deepseek_dsml_id(&self) -> Option<u32> {
        (self.family == "deepseekv41").then_some(DSML as u32)
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![STOP])
    }
    fn think_end_id(&self) -> Value {
        let end = self.pieces.iter().find(|(_, text)| text.starts_with("</think"));
        end.map_or(Value::Null, |(id, _)| Value::Int(*id))
    }
    fn step(&self, _: &StreamState, id: i64) -> Res<String> {
        Ok(if id == CUT { String::new() } else { self.text(id).to_owned() })
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        Ok(ids.iter().map(|&id| if id == CUT { CUT_TEXT } else { self.text(id) }).collect())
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
    /// The client permits more than one call.
    parallel: bool,
    /// The server streams each call when it is whole.
    live: bool,
}

/// The bytes that a client of an API gets for one request.
fn post(case: &Case, path: &str, body: Dict) -> String {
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
    let bytes = pyjson::dumps(&Value::Dict(body)).into_bytes();
    let headers = Headers::new(vec![
        ("Content-Type".into(), "application/json".into()),
        ("Content-Length".into(), bytes.len().to_string()),
    ]);
    let incoming = Incoming { command: "POST".into(), path: path.into(), headers: Some(headers) };
    let opts = ServiceOptions {
        thinking_answer_room: Some(0),
        tool_call_retry: false,
        stream_tool_calls: case.live,
        ..Default::default()
    };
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

fn send(case: &Case, stream: bool) -> String {
    let limit = case.ids.len().max(256) as i64;
    let mut body = dict! {"model" => "crucible", "input" => "Go", "max_output_tokens" => limit, "stream" => stream,
    "reasoning" => dict! {"effort" => "high"}};
    if case.tools {
        let schema = r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#;
        let tool = dict! {"type" => "function", "name" => "read", "parameters" => pyjson::loads(schema).unwrap(),
        "strict" => case.strict};
        body.insert("tools".into(), Value::List(vec![Value::Dict(tool)]));
        body.insert("parallel_tool_calls".into(), Value::Bool(case.parallel));
    }
    post(case, "/v1/responses", body)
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
    let end = |value: &Value| (json(value, "status"), json(value, "incomplete_details"));
    // The client already has the arguments of a constrained call that fails later. The JSON reply can still
    // return the source text of all calls, after the same earlier items.
    let cut_call = sent.last().is_some_and(|(kind, status, _)| kind == "function_call" && status == "incomplete");
    if case.strict && cut_call && usage.contains(r#""tool_call_fallback": true"#) {
        let first = sent.iter().rposition(|(kind, ..)| kind != "function_call").map_or(0, |last| last + 1);
        let calls = sent.split_off(first);
        let source = whole.last().filter(|(kind, ..)| kind == "message").expect("the source of the call");
        // Each call names the tool once, and no other text has its name.
        assert!((1..=source.2.matches("read").count()).contains(&calls.len()), "{case:?}: {source:?} {calls:?}");
        let mut rest = &source.2[..];
        for (_, status, arguments) in &calls[..calls.len() - 1] {
            assert_eq!(status, "completed", "{case:?}");
            let arguments = pyjson::loads(arguments).unwrap();
            rest = rest.split_once(word(&arguments, "path")).expect("the argument in the source").1;
        }
        let prose = sent.pop_if(|(kind, ..)| kind == "message").map_or(String::new(), |(_, _, text)| text);
        assert!(source.2.starts_with(&prose), "{case:?}: {source:?} {prose:?}");
        assert_eq!(sent, whole[..whole.len() - 1], "{case:?}");
        let limit = case.reason == "length";
        let cut = |reason: &str| (r#""incomplete""#.to_owned(), format!(r#"{{"reason": "{reason}"}}"#));
        assert_eq!(end(&stream), cut(if limit { "max_output_tokens" } else { "content_filter" }), "{case:?}");
        let completed = (r#""completed""#.to_owned(), "null".to_owned());
        assert_eq!(end(&reply), if limit { cut("max_output_tokens") } else { completed }, "{case:?}");
    } else {
        assert_eq!((&sent, end(&stream)), (&whole, end(&reply)), "{case:?}");
    }
    whole
}

fn ids(family: &str, texts: &[&str]) -> Vec<i64> {
    let all = pieces(family);
    let find =
        |text: &&str| all.iter().find(|(_, known)| known == text).unwrap_or_else(|| panic!("no piece {text:?}")).0;
    texts.iter().map(find).collect()
}

fn at_limit(family: &'static str, ids: Vec<i64>) -> Case {
    Case { family, ids, reason: "length", tools: true, strict: false, parallel: true, live: true }
}

fn check_case(case: &Case, expected: &[(&str, &str, &str)]) {
    let expected: Items = expected.iter().map(|&(a, b, c)| (a.into(), b.into(), c.into())).collect();
    assert_eq!(same_reply(case), expected, "{case:?}");
}

fn check(family: &'static str, texts: &[&str], expected: &[(&str, &str, &str)]) {
    check_case(&at_limit(family, ids(family, texts)), expected);
}

#[test]
fn a_thought_after_text_keeps_its_place() {
    let expected = [("message", "completed", "text"), ("reasoning", "incomplete", "Plan")];
    check("nemochonk", &["text", "[THINK]", "Plan"], &expected);
    check("inkling2", &["text", &format!("{}{}", ink::MESSAGE_MODEL, ink::CONTENT_THINKING), "Plan"], &expected);
    check("muse_glimmer", &["text", "<|start|>assistant to=self<|message|>", "Plan"], &expected);
}

#[test]
fn a_messages_reply_keeps_the_place_of_a_late_thought() {
    let inkling = format!("{}{}", ink::MESSAGE_MODEL, ink::CONTENT_THINKING);
    let muse = format!("{} to=self{}", muse::START_ASSISTANT, muse::MESSAGE_TOKEN);
    for (family, think) in [("nemochonk", "[THINK]"), ("inkling2", &inkling), ("muse_glimmer", &muse)] {
        let body = dict! {"model" => "crucible", "max_tokens" => 2048i64,
        "thinking" => dict! {"type" => "enabled", "budget_tokens" => 1024i64},
        "messages" => vec![Value::Dict(dict! {"role" => "user", "content" => "Go"})]};
        let case = Case { tools: false, ..at_limit(family, ids(family, &["text", think, "Plan"])) };
        let reply = pyjson::loads(&post(&case, "/v1/messages", body)).unwrap();
        let blocks = reply.get("content").and_then(Value::as_list).expect("content");
        let blocks: Vec<&str> = blocks.iter().map(|block| word(block, "type")).collect();
        assert_eq!(blocks, ["text", "thinking"], "{family}");
    }
}

#[test]
fn a_deepseek_call_after_text_keeps_its_place() {
    let call = [&DSML_HEAD[..], &["a.py"], &DSML_TAIL].concat();
    let output = ids("deepseekv41", &[&["Plan", "</think>", "text"], &call[..], &["text"]].concat());
    let expected = [
        ("reasoning", "completed", "Plan"),
        ("message", "completed", "text"),
        ("function_call", "completed", r#"{"path":"a.py"}"#),
        ("message", "incomplete", "text"),
    ];
    for live in [true, false] {
        check_case(&Case { live, ..at_limit("deepseekv41", output.clone()) }, &expected);
    }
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

#[test]
fn a_call_that_waits_for_the_end_keeps_its_place() {
    let call = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>";
    let case = at_limit("qwen4", ids("qwen4", &["</think>", "text", "\n\n", call, "text"]));
    let arguments = r#"{"path":"a.py"}"#;
    for (parallel, live) in [(false, true), (true, false)] {
        let expected = [
            ("message", "completed", "text\n\n"),
            ("function_call", "completed", arguments),
            ("message", "incomplete", "text"),
        ];
        check_case(&Case { parallel, live, ..case.clone() }, &expected);
    }
}

#[test]
fn the_loop_guard_reads_a_buffered_call_the_same_in_both_formats() {
    let call = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>";
    let mut output = ids("qwen4", &["</think>", call, "text"]);
    output.extend([ids("qwen4", &["<tool_call>"])[0]].repeat(9000));
    for live in [true, false] {
        same_reply(&Case { live, ..at_limit("qwen4", output.clone()) });
    }
}

/// At the limit, a parser still holds a cut character or the possible start of a tag.
#[test]
fn held_text_at_the_token_limit_stays_in_its_item() {
    let inkling = [ink::CONTENT_THINKING, ink::CONTENT_TEXT].map(|kind| format!("{}{kind}", ink::MESSAGE_MODEL));
    let muse = ["self", "user"].map(|to| format!("{} to={to}{}", muse::START_ASSISTANT, muse::MESSAGE_TOKEN));
    for (family, think, text) in [
        ("qwen4", vec![], vec!["</think>"]),
        ("nemochonk", vec!["[THINK]"], vec!["[/THINK]"]),
        ("inkling2", vec![&*inkling[0]], vec![ink::END_MESSAGE, &*inkling[1]]),
        ("muse_glimmer", vec![&*muse[0]], vec![muse::EOM_TOKEN, &*muse[1]]),
    ] {
        let thought = ids(family, &[&think[..], &["Plan"]].concat());
        let answer = [&thought[..], &ids(family, &[&text[..], &["text"]].concat())].concat();
        for (held, shown) in [(CUT, CUT_TEXT), (ids(family, &["<"])[0], "<")] {
            let output = |ids: &[i64]| at_limit(family, [ids, &[held]].concat());
            check_case(&output(&thought), &[("reasoning", "incomplete", &format!("Plan{shown}"))]);
            let text = format!("text{shown}");
            let expected = [("reasoning", "completed", "Plan"), ("message", "incomplete", &*text)];
            check_case(&output(&answer), &expected);
        }
    }
}

/// What a random output can add at once: an ID, or the IDs of a DeepSeek call.
fn phrases(family: &str) -> Vec<Vec<i64>> {
    let mut all: Vec<Vec<i64>> =
        pieces(family).into_iter().map(|(id, _)| vec![id]).filter(|ids| ids != &[STOP]).collect();
    if family == "deepseekv41" {
        let whole = [&DSML_HEAD[..], &["a.py"], &DSML_TAIL].concat();
        all.extend([&whole[..], &whole, &DSML_HEAD, &DSML_TAIL].map(|texts| ids(family, texts)));
    }
    all
}

fn cases() -> impl Strategy<Value = Case> {
    let picks = prop::collection::vec(any::<prop::sample::Index>(), 0..8);
    let options = (any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>(), any::<bool>());
    (prop::sample::select(FAMILIES.to_vec()), picks, 0..3usize, options).prop_map(
        |(family, picks, end, (tools, strict, cut, parallel, live))| {
            let all = phrases(family);
            let mut ids: Vec<i64> = picks.iter().flat_map(|pick| all[pick.index(all.len())].clone()).collect();
            match end {
                0 => ids.push(STOP),
                _ if cut => ids.push(CUT),
                _ => {}
            }
            let reason = if end == 1 { "length" } else { "stop" };
            Case { family, ids, reason, tools, strict: strict && tools, parallel, live }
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
