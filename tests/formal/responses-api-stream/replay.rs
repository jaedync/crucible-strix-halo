//! Replay both formats through Handler. Inputs come from the ITF picks, not from the expected wire.
#[path = "platform.rs"]
mod platform;
use crucible_chat::pyjson;
use crucible_server::{dict, Value};
use platform::{body, run, schema, Record};
use std::collections::HashMap;
use std::io::{BufRead, BufReader};

fn get<'a>(v: &'a Value, k: &str) -> &'a Value {
    v.get(k).unwrap_or_else(|| panic!("missing {k} in {v:?}"))
}
fn word<'a>(v: &'a Value, k: &str) -> &'a str {
    get(v, k).as_str().unwrap()
}
fn list<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    get(v, k).as_list().unwrap()
}
fn n(v: &Value, k: &str) -> i64 {
    word(get(v, k), "#bigint").parse().unwrap()
}
fn flag(v: &Value, k: &str) -> bool {
    matches!(get(v, k), Value::Bool(true))
}
fn pick<'a>(step: &'a Value, k: &str) -> &'a Value {
    let choice = get(get(step, "mbt::nondetPicks"), k);
    assert_eq!(word(choice, "tag"), "Some");
    get(choice, "value")
}
fn action(v: &Value) -> &str {
    word(v, "mbt::actionTaken")
}

fn text(piece: &str) -> &'static str {
    match piece {
        "space" => " ",
        "think" => "Plan",
        "text" => "水",
        "newline" => "\n",
        "call" => r#"{"path":"a.py"}"#,
        "call2" => r#"{"path":"b.py"}"#,
        "head" => "{\"path\":\"",
        "arg" => "a.py",
        "quote" => "\"",
        "brace" => "}",
        "source" => r#"[TOOL_CALLS]read[ARGS]{"path":"a.py"}"#,
        _ => panic!("unknown piece {piece}"),
    }
}
/// The text of an item. In a JSON message, the fragments of a cut call are its source again.
fn joined(item: &Value, whole: bool) -> String {
    let pieces = list(item, "pieces").iter().map(|x| x.as_str().unwrap());
    let source = whole && word(item, "kind") == "message";
    let read = |x| if source && x == "head" { "<tool_call>\n<function=read>\n<parameter=path>\n" } else { text(x) };
    pieces.map(read).collect()
}
fn id(kind: &str, index: usize) -> String {
    let prefix = match kind {
        "reasoning" => "rs_",
        "message" => "msg_",
        "call" => "fc_",
        _ => panic!("unknown item {kind}"),
    };
    format!("{prefix}{index}")
}
fn part(kind: &str, text: &str, done: bool) -> Value {
    if kind == "reasoning" {
        return Value::Dict(dict! {"type" => "reasoning_text", "text" => text});
    }
    let mut part = dict! {"type" => "output_text", "text" => text, "annotations" => Value::List(vec![])};
    if done {
        part.insert("logprobs".into(), Value::List(vec![]));
    }
    Value::Dict(part)
}
fn item(x: &Value, index: usize, whole: bool) -> Value {
    let (kind, status, text) = (word(x, "kind"), word(x, "status"), joined(x, whole));
    let content = if status == "in_progress" { vec![] } else { vec![part(kind, &text, true)] };
    Value::Dict(match kind {
        "reasoning" => dict! {"type" => kind, "id" => id(kind, index), "summary" => Value::List(vec![]),
        "content" => content, "status" => status},
        "message" => dict! {"type" => kind, "id" => id(kind, index), "status" => status, "role" => "assistant",
        "content" => content},
        _ => dict! {"type" => "function_call", "id" => id(kind, index), "call_id" => format!("call_{index}"),
        "name" => "read", "arguments" => text, "status" => status},
    })
}
fn usage(v: &Value) -> Value {
    let (input, output) = (n(v, "input"), n(v, "output"));
    let mut counts = dict! {"input_tokens" => input, "input_tokens_details" => dict! {"cached_tokens" => n(v, "cached")},
    "output_tokens" => output, "output_tokens_details" => dict! {"reasoning_tokens" => n(v, "reasoning")},
    "total_tokens" => input + output};
    if flag(v, "fallback") {
        counts.insert("tool_call_fallback".into(), Value::Bool(true));
        counts.insert("tool_call_invalid".into(), Value::str("incomplete_call"));
    }
    Value::Dict(counts)
}
fn limit(s: &Value) -> i64 {
    let inputs = list(get(s, "p"), "inputs");
    if inputs.last().is_some_and(|x| x.as_str() == Some("eos")) {
        10
    } else {
        inputs.len() as i64
    }
}
/// The response object. None: the response of the first two events.
fn response(s: &Value, end: Option<&Value>, whole: bool) -> Value {
    let tool = dict! {"type" => "function", "name" => "read", "description" => "Read file", "parameters" => schema(),
    "strict" => word(get(s, "p"), "profile") == "strict"};
    let output: Vec<Value> =
        end.map_or(vec![], |end| list(end, "items").iter().enumerate().map(|(i, x)| item(x, i, whole)).collect());
    let incomplete = match end.map_or("", |end| word(end, "reason")) {
        "" => Value::Null,
        reason => Value::Dict(dict! {"reason" => reason}),
    };
    Value::Dict(dict! {"id" => "resp_", "object" => "response", "created_at" => 0i64,
    "status" => end.map_or("in_progress", |end| word(end, "status")), "model" => "crucible", "output" => output,
    "error" => Value::Null, "incomplete_details" => incomplete, "instructions" => "Guide",
    "max_output_tokens" => limit(s), "parallel_tool_calls" => true, "temperature" => 0.5, "top_p" => 0.75,
    "tool_choice" => "auto", "tools" => vec![Value::Dict(tool)],
    "reasoning" => dict! {"effort" => "high", "summary" => Value::Null},
    "text" => dict! {"format" => dict! {"type" => "text"}}, "store" => false, "previous_response_id" => Value::Null,
    "truncation" => "disabled", "metadata" => dict! {"run" => "7"},
    "usage" => end.map_or(Value::Null, |end| usage(get(end, "usage")))})
}
fn failure(s: &Value) -> (String, &'static str) {
    let fault = word(s, "fault");
    match word(s, "cause") {
        "cancel" => ("The request was cancelled.".into(), "invalid_request_error"),
        "error" => ("The engine request failed.".into(), "server_error"),
        "refused" if fault == "truncation" => ("truncation must be disabled.".into(), "invalid_request_error"),
        "refused" if matches!(fault, "store" | "background") => {
            (format!("{fault} must be false: Crucible keeps no conversation state."), "invalid_request_error")
        }
        "refused" => (
            format!("{fault} is not supported: Crucible keeps no conversation state. Send the whole input."),
            "invalid_request_error",
        ),
        cause => panic!("unexpected failure {cause}"),
    }
}
fn error(s: &Value) -> Value {
    let (message, kind) = failure(s);
    let refused = word(s, "cause") == "refused";
    let param = if refused { get(s, "fault").clone() } else { Value::Null };
    let code = if word(s, "cause") == "cancel" { get(s, "fault").clone() } else { Value::Null };
    Value::Dict(dict! {"error" => dict! {"message" => message, "type" => kind, "param" => param, "code" => code}})
}
fn frame(s: &Value, f: &Value) -> Value {
    let (event, x) = (word(f, "event"), get(f, "item"));
    let (kind, text) = (word(x, "kind"), joined(x, false));
    let channel = match kind {
        "reasoning" => "response.reasoning_text",
        "message" => "response.output_text",
        _ => "response.function_call_arguments",
    };
    let index = n(f, "index");
    let place = || dict! {"item_id" => id(kind, index as usize), "output_index" => index};
    let logprobs = || Value::List(vec![]);
    let (name, mut fields) = match event {
        "created" | "in_progress" => (format!("response.{event}"), dict! {"response" => response(s, None, false)}),
        "completed" | "incomplete" => {
            (format!("response.{event}"), dict! {"response" => response(s, Some(get(s, "sse")), false)})
        }
        "item.added" | "item.done" => (
            format!("response.output_{}", event),
            dict! {"output_index" => index, "item" => item(x, index as usize, false)},
        ),
        "part.added" | "part.done" => {
            let mut fields = place();
            fields.insert("content_index".into(), Value::Int(0));
            fields.insert("part".into(), part(kind, &text, event == "part.done"));
            (format!("response.content_{event}"), fields)
        }
        "delta" | "data.done" => {
            let done = event == "data.done";
            let mut fields = place();
            if kind == "call" {
                if done {
                    fields.insert("name".into(), Value::str("read"));
                }
            } else {
                fields.insert("content_index".into(), Value::Int(0));
            }
            if kind == "message" {
                fields.insert("logprobs".into(), logprobs());
            }
            let key = if !done {
                "delta"
            } else if kind == "call" {
                "arguments"
            } else {
                "text"
            };
            fields.insert(key.into(), Value::Str(text));
            (format!("{channel}.{}", if done { "done" } else { "delta" }), fields)
        }
        "error" => {
            let (message, _) = failure(s);
            ("error".into(), dict! {"code" => get(s, "fault").clone(), "message" => message, "param" => Value::Null})
        }
        other => panic!("unknown event {other}"),
    };
    fields.insert("type".into(), Value::Str(name));
    fields.insert("sequence_number".into(), Value::Int(n(f, "seq")));
    Value::Dict(fields)
}

/// The random IDs of one reply. Each gets its prefix and its output index as a stable name.
#[derive(Default)]
struct Ids {
    /// NemoChonk templates take call IDs of nine letters and digits.
    short_calls: bool,
    names: HashMap<String, String>,
    created: Option<Value>,
}
impl Ids {
    fn add(&mut self, id: &str, prefix: &str, index: &str, at: &str) {
        let valid = if self.short_calls && prefix == "call_" {
            id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric())
        } else {
            id.strip_prefix(prefix).is_some_and(|x| x.len() == 32 && x.bytes().all(|b| b.is_ascii_hexdigit()))
        };
        assert!(valid, "{at} ID: invalid {prefix} ID {id}");
        assert!(self.names.insert(id.into(), format!("{prefix}{index}")).is_none(), "{at} ID: duplicate {id}");
    }
    fn add_item(&mut self, item: &Value, index: usize, at: &str) {
        let (kind, index) = (word(item, "type"), index.to_string());
        let prefix = match kind {
            "reasoning" => "rs_",
            "message" => "msg_",
            _ => "fc_",
        };
        self.add(word(item, "id"), prefix, &index, at);
        if kind == "function_call" {
            self.add(word(item, "call_id"), "call_", &index, at);
        }
    }
    fn add_response(&mut self, response: &Value, at: &str) {
        self.add(word(response, "id"), "resp_", "", at);
        assert!(matches!(get(response, "created_at"), Value::Int(1..)), "{at} time");
        self.created = response.get("created_at").cloned();
    }
    /// Give each known ID its name. An unknown ID stays, so the comparison fails.
    fn rename(&self, v: &mut Value) {
        match v {
            Value::List(items) => items.iter_mut().for_each(|x| self.rename(x)),
            Value::Dict(fields) => {
                for (key, x) in fields.iter_mut() {
                    match (key.as_str(), &*x) {
                        ("id" | "item_id" | "call_id", Value::Str(id)) => {
                            if let Some(name) = self.names.get(id.as_str()) {
                                *x = Value::str(name);
                            }
                        }
                        ("created_at", time) if self.created.as_ref().is_some_and(|first| equal(first, time)) => {
                            *x = Value::Int(0);
                        }
                        _ => self.rename(x),
                    }
                }
            }
            _ => (),
        }
    }
}

// The wire distinguishes numbers from booleans. Python equality does not.
fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::List(x), Value::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(l, r)| equal(l, r)),
        (Value::Dict(x), Value::Dict(y)) => {
            x.len() == y.len() && x.iter().all(|(k, l)| y.get(k).is_some_and(|r| equal(l, r)))
        }
        _ => std::mem::discriminant(a) == std::mem::discriminant(b) && crucible_chat::value::py_eq(a, b),
    }
}
fn compare(actual: &Value, expected: &Value, at: &str, field: &str) {
    assert!(
        equal(actual, expected),
        "{at} {field}: got {}, expected {}",
        pyjson::dumps(actual),
        pyjson::dumps(expected)
    );
}

/// The next turn gets the items as they are. The server keeps nothing, so they must hold the whole turn.
fn check_history(output: &[Value], at: &str) {
    let mut input = vec![Value::Dict(dict! {"role" => "user", "content" => "Go"})];
    input.extend(output.iter().cloned());
    let request = Value::Dict(dict! {"model" => "crucible", "input" => input});
    let chat =
        crucible_server::responses_api::chat_body(&request).unwrap_or_else(|e| panic!("{at} history: {}", e.message));
    let (mut thought, mut content, mut calls) = (String::new(), String::new(), vec![]);
    for message in &list(&chat, "messages")[1..] {
        assert_eq!(word(message, "role"), "assistant", "{at} history role");
        thought.extend(message.get("reasoning_content").and_then(Value::as_str));
        content.extend(message.get("content").and_then(Value::as_str));
        for call in message.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
            calls.push((word(call, "id").to_owned(), word(get(call, "function"), "arguments").to_owned()));
        }
    }
    let of = |kind: &'static str| output.iter().filter(move |x| word(x, "type") == kind);
    let texts = |kind: &'static str| of(kind).map(|x| word(&list(x, "content")[0], "text")).collect::<String>();
    let sent: Vec<_> =
        of("function_call").map(|x| (word(x, "call_id").to_owned(), word(x, "arguments").to_owned())).collect();
    assert_eq!((thought, content, calls), (texts("reasoning"), texts("message"), sent), "{at} history");
}

struct Client<'a> {
    log: &'a Record,
    stream: bool,
    ids: Ids,
    frames: usize,
}
impl Client<'_> {
    fn check_frame(&mut self, s: &Value, bytes: &str, at: &str) {
        let f = list(s, "frames").get(self.frames).unwrap_or_else(|| panic!("{at} extra frame: {bytes}"));
        let expected = frame(s, f);
        let prefix = format!("event: {}\ndata: ", word(&expected, "type"));
        let data = bytes
            .strip_prefix(&prefix)
            .and_then(|t| t.strip_suffix("\n\n"))
            .unwrap_or_else(|| panic!("{at} event: expected {prefix:?}, got {bytes:?}"));
        let mut actual = pyjson::loads(data).unwrap();
        match word(f, "event") {
            "created" => self.ids.add_response(get(&actual, "response"), at),
            "item.added" => self.ids.add_item(get(&actual, "item"), n(f, "index") as usize, at),
            _ => (),
        }
        let sent = actual.clone();
        self.ids.rename(&mut actual);
        compare(&actual, &expected, at, "frame");
        if matches!(word(f, "event"), "completed" | "incomplete") {
            check_history(list(get(&sent, "response"), "output"), at);
        }
        self.frames += 1;
    }
    fn check_body(&mut self, s: &Value, bytes: &str, at: &str) {
        let mut actual = pyjson::loads(bytes).unwrap();
        let success = n(s, "status") == 200;
        if success {
            self.ids.add_response(&actual, at);
            for (i, x) in list(&actual, "output").iter().enumerate() {
                self.ids.add_item(x, i, at);
            }
        }
        let sent = actual.clone();
        let expected = if success { response(s, Some(get(s, "json")), true) } else { error(s) };
        self.ids.rename(&mut actual);
        compare(&actual, &expected, at, "body");
        if success {
            check_history(list(&sent, "output"), at);
        }
    }
    fn check_step(&mut self, s: &Value, pos: usize, at: &str) {
        let framed = self.stream && flag(s, "headers");
        let status = if framed { 200 } else { n(s, "status") as u16 };
        let log = self.log;
        let statuses: Vec<_> = log.status.iter().filter(|(i, _)| *i <= pos).map(|(_, code)| *code).collect();
        let types: Vec<_> = log.types.iter().filter(|(i, _)| *i <= pos).map(|(_, t)| t.as_str()).collect();
        let mime = if framed { "text/event-stream" } else { "application/json" };
        assert_eq!(statuses, if status == 0 { vec![] } else { vec![status] }, "{at} status");
        assert_eq!(types, if status == 0 { vec![] } else { vec![mime] }, "{at} type");
        let tokens: Vec<_> = log.decoded.iter().filter(|(i, _)| *i <= pos).map(|(_, t)| *t).collect();
        let expected: Vec<_> = list(s, "tokens").iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(tokens, expected, "{at} IDs");
        // The entry after the last step comes from the end of the dispatch.
        assert_eq!(log.listed[pos], usize::from(flag(s, "listed")), "{at} list");
        for write in log.writes.iter().filter(|write| write.at == pos) {
            // No cancel can reach a request after its end goes out.
            assert!(n(s, "status") != 200 || write.listed == 0, "{at} settlement: the request is still in the list");
            if framed {
                self.check_frame(s, &write.bytes, at);
            } else {
                self.check_body(s, &write.bytes, at);
            }
        }
        if framed {
            assert_eq!(self.frames, list(s, "frames").len(), "{at} frames");
        } else {
            let writes = log.writes.iter().filter(|write| write.at <= pos).count();
            assert_eq!(writes, usize::from(status != 0), "{at} writes");
        }
    }
}

/// The refused field and the engine inputs of a trace.
fn schedule(steps: &[Value]) -> (&str, Vec<&str>) {
    assert_eq!(action(&steps[0]), "init");
    if action(&steps[1]) == "refuse" {
        return (list(pick(&steps[1], "input"), "inputs")[0].as_str().unwrap(), vec![]);
    }
    assert_eq!(action(&steps[1]), "request");
    let mut tokens = list(pick(&steps[1], "input"), "inputs").iter();
    let inputs = steps[2..].iter().filter_map(|step| match action(step) {
        "token" => tokens.next().unwrap().as_str(),
        "interrupt" => {
            assert!(matches!(pick(&steps[1], "allow"), Value::Bool(true)));
            pick(step, "how").as_str()
        }
        "idle" => None,
        name @ ("admit" | "finish") => Some(name),
        name => panic!("unknown action {name}"),
    });
    ("", inputs.collect())
}
fn replay(steps: &[Value], trace: usize, stream: bool) {
    let (refused, inputs) = schedule(steps);
    let first = get(&steps[1], "s");
    let profile = if refused.is_empty() { word(get(first, "p"), "profile") } else { "plain" };
    let at = |pos| format!("MISMATCH trace {trace}, step {pos}: stream={stream} {profile}");
    let log =
        run(profile, &body(profile, if refused.is_empty() { limit(first) } else { 10 }, refused, stream), &inputs);
    let ids = Ids { short_calls: profile == "native", ..Ids::default() };
    let mut client = Client { log: &log, stream, ids, frames: 0 };
    let mut pos = 0;
    for (i, step) in steps.iter().enumerate().skip(1) {
        let state = get(step, "s");
        if action(step) == "idle" {
            assert!(equal(state, get(&steps[i - 1], "s")), "{} idle", at(i));
            continue;
        }
        pos = i - 1;
        if stream && action(step) == "interrupt" {
            assert_eq!(client.frames as i64, n(state, "beforeFault"), "{} prefix", at(i));
        }
        client.check_step(state, pos, &at(i));
    }
    let end = get(steps.last().unwrap(), "s");
    assert_eq!(word(end, "pc"), "done", "{} end", at(pos + 1));
    assert_eq!(log.cursor, inputs.len(), "{} reads", at(pos + 1));
    assert_eq!(log.cancelled, flag(end, "submitted") || word(end, "cause") == "cancel", "{} cleanup", at(pos + 1));
}

#[test]
fn replay_responses_api_stream() {
    let record = pyjson::loads(include_str!("fv.json")).unwrap();
    let config = get(&record, "traces");
    let random = crucible_server::pyval::as_int(config.get("n")).unwrap() as usize;
    let witnesses = list(config, "witnesses");
    let data = include_bytes!("traces.itf.jsonl.gz");
    let mut count = 0;
    for line in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let meta = get(&doc, "#meta");
        assert_eq!(word(meta, "check"), "fixed");
        assert_eq!(word(meta, "seed"), word(config, "seed"));
        if count < random {
            assert_eq!(crucible_server::pyval::as_int(meta.get("index")), Some(count as i64));
        } else {
            assert_eq!(word(meta, "witness"), witnesses[count - random].as_str().unwrap());
        }
        for stream in [true, false] {
            replay(list(&doc, "states"), count, stream);
        }
        count += 1;
    }
    assert!(random >= 200);
    assert_eq!(count, random + witnesses.len());
}
