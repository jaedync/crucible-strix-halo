//! Replay both modes through Handler. Inputs come from the ITF picks, not the expected wire.
#[path = "conversion.rs"]
mod conversion;
#[path = "platform.rs"]
mod platform;
use crucible_chat::pyjson;
use crucible_server::{dict, Value};
use platform::{run, Record};
use std::collections::HashSet;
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
fn sequence(v: &Value) -> Value {
    match word(v, "sequence") {
        "" => Value::Null,
        seq => Value::str(seq),
    }
}
fn usage(s: &Value, v: &Value) -> Value {
    let mut counts = dict! {"input_tokens" => n(v, "uncached"), "output_tokens" => n(v, "output"),
    "cache_read_input_tokens" => n(v, "read"), "cache_creation_input_tokens" => 0i64};
    // response.rs:39-55,985-988. Only the final counts carry the forced close details.
    if n(v, "output") > 0 && matches!(word(get(s, "p"), "profile"), "last" | "forced") {
        counts.insert("reasoning_closed_at".into(), Value::Int(1));
        counts.insert("reasoning_closed_by".into(), Value::str("max_thinking_tokens"));
    }
    Value::Dict(counts)
}
fn data(x: &str) -> &'static str {
    match x {
        "" => "",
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
        _ => panic!("unknown payload {x}"),
    }
}
fn block(k: &str, text: &str) -> Value {
    Value::Dict(match k {
        "thinking" => dict! {"type" => k, "thinking" => text, "signature" => ""},
        "text" => dict! {"type" => k, "text" => text},
        "tool_use" => {
            let input = pyjson::loads(if text.is_empty() { "{}" } else { text }).unwrap();
            dict! {"type" => k, "id" => "call_", "name" => "read", "input" => input, "caller" => dict! {"type" => "direct"}}
        }
        _ => panic!("unknown block {k}"),
    })
}
fn message(s: &Value, start: bool) -> Value {
    let (content, reason, stop, counts) = if start {
        (vec![], Value::Null, Value::Null, get(s, "startUsage"))
    } else {
        let blocks = list(s, "blocks")
            .iter()
            .map(|b| {
                let text: String = list(b, "pieces").iter().map(|x| data(x.as_str().unwrap())).collect();
                block(word(b, "kind"), &text)
            })
            .collect();
        let json = get(s, "json");
        (blocks, get(json, "reason").clone(), sequence(json), get(json, "usage"))
    };
    Value::Dict(dict! {"id" => "msg_", "type" => "message", "role" => "assistant", "model" => "crucible",
    "content" => content, "stop_reason" => reason, "stop_sequence" => stop, "usage" => usage(s,counts)})
}
fn error(s: &Value) -> Value {
    let message = match word(s, "cause") {
        "cancel" => "The request was cancelled.",
        "error" => "The engine request failed.",
        cause => panic!("unexpected error {cause}"),
    };
    Value::Dict(dict! {"type" => "error", "error" => dict! {"type" => word(s,"fault"), "message" => message}})
}
fn frame(s: &Value, f: &Value) -> Value {
    let event = word(f, "event");
    let index = n(f, "index");
    let arg = word(f, "data");
    let end = get(s, "sse");
    Value::Dict(match event {
        "message_start" => dict! {"type" => event, "message" => message(s, true)},
        "ping" | "message_stop" => dict! {"type" => event},
        "content_block_start" => dict! {"type" => event, "index" => index, "content_block" => block(arg, "")},
        "content_block_stop" => dict! {"type" => event, "index" => index},
        "message_delta" => dict! {"type" => event,
        "delta" => dict! {"stop_reason" => word(end, "reason"), "stop_sequence" => sequence(end)},
        "usage" => usage(s,get(end, "usage"))},
        "error" => return error(s),
        other => {
            let field = match other {
                "thinking_delta" => "thinking",
                "text_delta" => "text",
                "signature_delta" => "signature",
                "input_json_delta" => "partial_json",
                _ => panic!("unknown delta {other}"),
            };
            dict! {"type" => "content_block_delta", "index" => index, "delta" => dict! {"type" => other, field => data(arg)}}
        }
    })
}

// Ignore only freshly generated UUIDs. Validate the prefix, width and uniqueness before replacement.
fn normalize(v: &mut Value, ids: &mut HashSet<String>, at: &str) {
    match v {
        Value::List(items) => items.iter_mut().for_each(|x| normalize(x, ids, at)),
        Value::Dict(fields) => {
            let prefix = match fields.get("type").and_then(Value::as_str) {
                Some("message") => Some("msg_"),
                Some("tool_use") => Some("call_"),
                _ => None,
            };
            if let (Some(p), Some(Value::Str(id))) = (prefix, fields.get_mut("id")) {
                assert!(
                    id.strip_prefix(p).is_some_and(|x| x.len() == 32 && x.bytes().all(|b| b.is_ascii_hexdigit()))
                        && ids.insert(id.clone()),
                    "{at} invalid or duplicate ID"
                );
                id.truncate(p.len());
            }
            fields.values_mut().for_each(|x| normalize(x, ids, at));
        }
        _ => (),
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

fn schedule(steps: &[Value]) -> (&str, Vec<&str>) {
    assert_eq!(action(&steps[0]), "init");
    assert_eq!(action(&steps[1]), "request");
    let plan = pick(&steps[1], "input");
    let mut tokens = list(plan, "inputs").iter();
    let mut inputs = vec![];
    for step in &steps[2..] {
        let input = match action(step) {
            "admit" => "admit",
            "token" => tokens.next().unwrap().as_str().unwrap(),
            "finish" => "finish",
            "interrupt" => {
                assert!(matches!(pick(&steps[1], "allow"), Value::Bool(true)));
                pick(step, "how").as_str().unwrap()
            }
            "idle" => continue,
            a => panic!("unknown action {a}"),
        };
        inputs.push(input);
    }
    (word(plan, "profile"), inputs)
}

#[derive(Default)]
struct ClientView {
    ids: HashSet<String>,
    frames: usize,
    current: String,
    count: i64,
}
impl ClientView {
    fn check_frame(&mut self, s: &Value, bytes: &str, at: &str) {
        let f = list(s, "frames").get(self.frames).unwrap_or_else(|| panic!("{at} extra frame: {bytes}"));
        let expected = frame(s, f);
        let prefix = format!("event: {}\ndata: ", word(&expected, "type"));
        let body = bytes
            .strip_prefix(&prefix)
            .and_then(|t| t.strip_suffix("\n\n"))
            .unwrap_or_else(|| panic!("{at} expected {prefix:?}, got {bytes:?}"));
        let mut actual = pyjson::loads(body).unwrap();
        normalize(&mut actual, &mut self.ids, at);
        compare(&actual, &expected, at, "frame");
        match word(&actual, "type") {
            "content_block_start" => {
                self.current = word(get(&actual, "content_block"), "type").to_owned();
                self.count += 1;
            }
            "content_block_stop" => self.current.clear(),
            _ => (),
        }
        self.frames += 1;
    }
    fn check_body(&mut self, s: &Value, bytes: &str, at: &str) {
        let mut actual = pyjson::loads(bytes).unwrap();
        let success = n(s, "status") == 200;
        let expected = if success { message(s, false) } else { error(s) };
        if success {
            conversion::history(&actual, s, at);
        }
        normalize(&mut actual, &mut self.ids, at);
        compare(&actual, &expected, at, "body");
    }
    fn check_step(&mut self, log: &Record, s: &Value, pos: usize, stream: bool, at: &str) {
        let framed = stream && flag(s, "headers");
        let status = if framed { 200 } else { n(s, "status") as u16 };
        let statuses: Vec<_> = log.status.iter().filter(|(i, _)| *i <= pos).map(|(_, code)| *code).collect();
        let types: Vec<_> = log.types.iter().filter(|(i, _)| *i <= pos).map(|(_, t)| t.as_str()).collect();
        let mime = if framed { "text/event-stream" } else { "application/json" };
        assert_eq!(statuses, if status == 0 { vec![] } else { vec![status] }, "{at} status");
        assert_eq!(types, if status == 0 { vec![] } else { vec![mime] }, "{at} Content-Type");
        let tokens: Vec<_> = log.decoded.iter().filter(|(i, _)| *i <= pos).map(|(_, t)| *t).collect();
        let expected: Vec<_> = list(s, "tokens").iter().map(|v| v.as_str().unwrap()).collect();
        assert_eq!(tokens, expected, "{at} decoded IDs");
        for (_, bytes) in log.writes.iter().filter(|(i, _)| *i == pos) {
            if framed {
                self.check_frame(s, bytes, at);
            } else {
                self.check_body(s, bytes, at);
            }
        }
        let writes = log.writes.iter().filter(|(i, _)| *i <= pos).count();
        if framed {
            assert_eq!(self.frames, list(s, "frames").len(), "{at} frame count");
            assert_eq!(self.current, word(s, "current"), "{at} open block");
            assert_eq!(self.count, n(s, "count"), "{at} block count");
        } else {
            assert_eq!(writes, usize::from(status != 0), "{at} JSON write count");
        }
    }
}
fn replay(steps: &[Value], trace: usize, stream: bool) {
    let (profile, inputs) = schedule(steps);
    let at = |pos| format!("MISMATCH trace {trace}, step {pos}: stream={stream} {profile}");
    conversion::request(profile, stream, &at(1));
    let log = run(profile, &inputs, stream);
    let mut view = ClientView::default();
    let mut pos = 0;
    for (i, step) in steps.iter().enumerate() {
        if action(step) == "idle" {
            assert!(equal(get(step, "s"), get(&steps[i - 1], "s")), "{} terminal state", at(i));
            continue;
        }
        if i > 1 {
            pos += 1;
        }
        let state = get(step, "s");
        if stream && action(step) == "interrupt" {
            assert_eq!(view.frames as i64, n(state, "beforeFault"), "{} prefix before fault", at(i));
        }
        view.check_step(&log, state, pos, stream, &at(i));
    }
    let end = get(steps.last().unwrap(), "s");
    assert_eq!(word(end, "pc"), "done", "{} incomplete trace", at(pos + 1));
    assert_eq!(log.cursor, inputs.len(), "{} engine reads", at(pos + 1));
    assert_eq!(log.cancelled, flag(end, "submitted") || word(end, "cause") == "cancel", "{} cleanup", at(pos + 1));
}

#[test]
fn replay_anthropic_messages_stream() {
    let record = pyjson::loads(include_str!("fv.json")).unwrap();
    let config = get(&record, "traces");
    let random = crucible_server::pyval::as_int(config.get("n")).unwrap() as usize;
    let witnesses = list(config, "witnesses");
    let data = include_bytes!("traces.itf.jsonl.gz");
    let mut count = 0;
    for line in BufReader::new(flate2::read::GzDecoder::new(&data[..])).lines() {
        let doc = pyjson::loads(&line.unwrap()).unwrap();
        let meta = get(&doc, "#meta");
        assert_eq!(word(meta, "check"), "at-sync");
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
