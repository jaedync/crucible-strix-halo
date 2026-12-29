//! Mirrors of server/tests/test_hy4_stream.py: streamed Hy4-flash tool calls through ToolOutput (Flavor::Hy4). The
//! joined deltas equal the whole-call arguments byte for byte, for every split of the text, and an invalid block
//! keeps the content fallback. The requests come from api.validate_request, as in the Python tests.
use crucible_chat::pyjson;
use crucible_chat::tools::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_server::api::{validate_request, ValidateOptions};
use crucible_server::{Dict, Value};

/// MORE_TOOLS of test_hy4_stream.py (test_tool_stream.MORE_TOOLS and the strict tool put), as json.dumps prints it.
const MORE_TOOLS: &str = r##"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}, {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "required": ["path", "content"], "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "string", "enum": ["a", "w"]}, "note": {"type": ["string", "null"]}, "short": {"type": "string", "maxLength": 3}, "ref": {"$ref": "#/$defs/text"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "$defs": {"text": {"type": "string"}}}}}, {"type": "function", "function": {"name": "free", "parameters": {"type": "object"}}}, {"type": "function", "function": {"name": "put", "strict": true, "parameters": {"type": "object", "required": ["text"], "additionalProperties": false, "properties": {"text": {"type": "string"}, "obj": {"type": "object"}, "n": {"type": "integer"}}}}}]"##;

fn tag_soup() -> String {
    format!("{ARG_VALUE_END}{CALL_END}{CALLS_END}{CALLS}")
}

fn call(name: &str, arguments: &[(&str, &str)]) -> String {
    let body: String =
        arguments.iter().map(|(k, v)| format!("{ARG_KEY}{k}{ARG_KEY_END}{ARG_VALUE}{v}{ARG_VALUE_END}")).collect();
    format!("{CALL}{name}{body}{CALL_END}")
}

fn block(calls: &[String], gap: &str) -> String {
    format!("{CALLS}{}{CALLS_END}", calls.join(gap))
}

fn duplicate() -> String {
    let pair = |v: &str| format!("{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}{v}{ARG_VALUE_END}");
    format!("{CALL}read{}{}{CALL_END}", pair("a.py"), pair("b.py"))
}

/// json.dumps(value) with the default separators.
fn py_dumps(text: &str) -> String {
    pyjson::dumps(&pyjson::loads(text).expect("json"))
}

fn valid() -> Vec<String> {
    let soup = tag_soup();
    let put_obj = py_dumps(&format!("{{\"s\": {s}, \"t\": [{s}]}}", s = pyjson::dumps(&Value::str(soup.as_str()))));
    vec![
        block(&[call("read", &[("path", "a.py"), ("offset", "4"), ("flags", r#"{"full":true}"#)])], ""),
        block(&[call("read", &[("path", "line one\n\u{96ea}")])], ""),
        block(&[call("read", &[("path", "quote \" back \\ tab \t bell \u{7} end")])], ""),
        block(&[call("read", &[("path", "")])], ""),
        block(&[call("read", &[("path", "\n")])], ""),
        block(&[call("read", &[("path", "\nlead and trail\n")])], ""),
        block(&[call("read", &[("path", "x</arg_val y </tool_call z <tool_calls")])], ""),
        block(&[call("ping", &[])], ""),
        block(
            &[call(
                "write",
                &[
                    ("path", "f.txt"),
                    ("content", "def f():\n    return '</p>'\n\n"),
                    ("mode", "w"),
                    ("note", "null"),
                    ("short", "abc"),
                    ("ref", "r"),
                    ("lines", "[1, 2,3]"),
                ],
            )],
            "",
        ),
        block(&[call("write", &[("content", "first"), ("path", "second")])], ""),
        block(&[call("free", &[("anything", "1.5"), ("other", "text"), ("obj", r#"{"a": [1, {"b": null}]}"#)])], ""),
        block(
            &[call("read", &[("path", "a.py")]), call("ping", &[]), call("write", &[("path", "p"), ("content", "c")])],
            "",
        ),
        block(&[call("read", &[("path", "a.py")]), call("ping", &[])], "\n"),
        block(&[format!(" {}\n", call("read", &[("path", "a.py")]))], "") + "\n",
        block(&[call("read", &[("path", &format!("a{CALLS}b{CALLS_END}c"))])], ""),
        block(&[call("put", &[("text", &format!("x{CALL_END}{CALLS_END}y")), ("obj", &put_obj), ("n", " 3 ")])], ""),
        block(
            &[
                call("put", &[("obj", &format!("{{\"a\": \"{ARG_VALUE_END}\"}}")), ("text", "t")]),
                call("read", &[("path", "p")]),
            ],
            "",
        ),
    ]
}

fn request(stream: bool, options: &[(&str, Value)]) -> ToolRequest {
    let mut body = Dict::new();
    body.insert("messages".into(), pyjson::loads(r#"[{"role": "user", "content": "Go"}]"#).unwrap());
    body.insert("tools".into(), pyjson::loads(MORE_TOOLS).unwrap());
    body.insert("stream".into(), Value::Bool(stream));
    for (key, value) in options {
        body.insert(key.to_string(), value.clone());
    }
    let request = validate_request(&Value::Dict(body), "chat", &ValidateOptions::new("crucible")).expect("valid");
    ToolRequest {
        tools: request.tools,
        tool_choice: request.tool_choice,
        parallel_tool_calls: request.parallel_tool_calls,
        constraint: request.constraint.is_some(),
    }
}

/// The items of the deltas' tool_calls lists.
fn items(deltas: Vec<Value>) -> Vec<Value> {
    deltas.into_iter().flat_map(|d| d.get("tool_calls").and_then(Value::as_list).unwrap().to_vec()).collect()
}

struct Run {
    output: ToolOutput,
    content: String,
    message: Value,
    deltas: Vec<Value>,
    reason: String,
}

fn run(pieces: &[String], options: &[(&str, Value)]) -> Run {
    let mut output = ToolOutput::new(Flavor::Hy4, request(true, options), true, false).unwrap();
    let (mut content, mut deltas) = (String::new(), Vec::new());
    for piece in pieces {
        content += &output.feed(piece).unwrap();
        deltas.extend(items(output.take_deltas()));
    }
    let (message, tail, reason) = output.finish("stop").unwrap();
    deltas.extend(items(tail));
    Run { output, content, message, deltas, reason }
}

fn chars(text: &str) -> Vec<String> {
    text.chars().map(String::from).collect()
}

/// splits: the whole text, each character, pieces of 5 characters, and every cut in two.
fn splits(text: &str) -> Vec<Vec<String>> {
    let c: Vec<char> = text.chars().collect();
    let mut out = vec![vec![text.to_string()], chars(text)];
    out.push(c.chunks(5).map(|p| p.iter().collect()).collect());
    for cut in 0..=c.len() {
        out.push(vec![c[..cut].iter().collect(), c[cut..].iter().collect()]);
    }
    out
}

/// serve_fixtures.joined_calls: (id, name, arguments) of the streamed calls joined by index.
fn joined_calls(deltas: &[Value]) -> Vec<(Option<String>, String, String)> {
    let mut calls: std::collections::BTreeMap<i64, (Option<String>, String, String)> = Default::default();
    for call in deltas {
        let Some(Value::Int(index)) = call.get("index") else { panic!("an index") };
        let entry = calls.entry(*index).or_default();
        if entry.0.is_none() {
            entry.0 = call.get("id").and_then(Value::as_str).map(str::to_string);
        }
        let function = call.get("function");
        entry.1 += function.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
        entry.2 += function.and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or("");
    }
    calls.into_values().collect()
}

fn field<'v>(call: &'v Value, key: &str) -> &'v str {
    call.get("function").and_then(|f| f.get(key)).and_then(Value::as_str).expect("a function field")
}

fn content_only(message: &Value) -> String {
    let message = message.as_dict().expect("a dict");
    assert_eq!(message.keys().collect::<Vec<_>>(), ["role", "content"]);
    assert_eq!(message["role"].as_str(), Some("assistant"));
    message["content"].as_str().expect("content text").to_string()
}

#[test]
fn joined_deltas_equal_whole_call_arguments() {
    for raw in valid() {
        let text = format!("Before.\n{raw}");
        let mut plain = ToolOutput::new(Flavor::Hy4, request(false, &[]), false, false).unwrap();
        plain.feed(&text).unwrap();
        let (expected, _, expected_reason) = plain.finish("stop").unwrap();
        assert_eq!(expected_reason, "tool_calls", "{}", pyjson::dumps(&expected));
        let expected = expected.get("tool_calls").and_then(Value::as_list).unwrap().to_vec();
        for pieces in splits(&text) {
            let r = run(&pieces, &[]);
            assert_eq!((r.content.as_str(), r.reason.as_str(), r.output.fallback), ("Before.\n", "tool_calls", false));
            let joined = joined_calls(&r.deltas);
            let names: Vec<&str> = joined.iter().map(|c| c.1.as_str()).collect();
            assert_eq!(names, expected.iter().map(|c| field(c, "name")).collect::<Vec<_>>(), "{pieces:?}");
            let arguments: Vec<&str> = joined.iter().map(|c| c.2.as_str()).collect();
            assert_eq!(arguments, expected.iter().map(|c| field(c, "arguments")).collect::<Vec<_>>(), "{pieces:?}");
            let calls = r.message.get("tool_calls").and_then(Value::as_list).unwrap();
            let ids: Vec<Option<&str>> = calls.iter().map(|c| c.get("id").and_then(Value::as_str)).collect();
            assert_eq!(joined.iter().map(|c| c.0.as_deref()).collect::<Vec<_>>(), ids);
        }
    }
}

#[test]
fn deltas_go_out_before_the_output_ends() {
    let text = block(&[call("read", &[("path", "a.py")]), call("ping", &[])], "");
    let mut output = ToolOutput::new(Flavor::Hy4, request(true, &[]), true, false).unwrap();
    output.feed(&text[..text.find(CALL_END).unwrap() + CALL_END.len()]).unwrap();
    let deltas = items(output.take_deltas());
    assert_eq!(pyjson::dumps(deltas[0].get("function").unwrap()), r#"{"name": "read", "arguments": ""}"#);
    let joined: String = deltas[1..].iter().map(|d| field(d, "arguments")).collect();
    assert_eq!(joined, r#"{"path":"a.py"}"#);
}

#[test]
fn the_header_goes_out_when_the_name_ends() {
    let mut output = ToolOutput::new(Flavor::Hy4, request(true, &[]), true, false).unwrap();
    output.feed(&format!("Sure.{CALLS}{CALL}read")).unwrap();
    assert!(output.take_deltas().is_empty()); // "read" can still grow into another name
    output.feed(ARG_KEY).unwrap();
    let header = output.take_deltas();
    assert_eq!(header.len(), 1);
    let id = items(header.clone())[0].get("id").and_then(Value::as_str).unwrap().to_string();
    let want = format!(
        r#"{{"tool_calls": [{{"index": 0, "id": "{id}", "type": "function", "function": {{"name": "read", "arguments": ""}}}}]}}"#
    );
    assert_eq!(pyjson::dumps(&header[0]), want);
}

#[test]
fn a_string_value_streams_while_written_and_holds_tag_prefixes() {
    let arguments = |deltas: Vec<Value>| -> String {
        items(deltas).iter().filter(|d| d.get("function").is_some()).map(|d| field(d, "arguments")).collect()
    };
    let mut output = ToolOutput::new(Flavor::Hy4, request(true, &[]), true, false).unwrap();
    output.feed(&format!("{CALLS}{CALL}write{ARG_KEY}content{ARG_KEY_END}{ARG_VALUE}line 1\nline 2</arg_va")).unwrap();
    let deltas = output.take_deltas();
    assert_eq!(arguments(deltas[1..].to_vec()), r#"{"content":"line 1\nline 2"#);
    output.feed(&format!("x{ARG_VALUE_END}")).unwrap();
    assert_eq!(arguments(output.take_deltas()), r#"</arg_vax""#);
    output.feed(&format!("{ARG_KEY}mode{ARG_KEY_END}{ARG_VALUE}w")).unwrap();
    assert!(output.take_deltas().is_empty()); // an enum string is checked whole
}

#[test]
fn invalid_after_deltas_ends_with_length() {
    let cases = [
        (block(&[call("read", &[("path", "a.py")])], "") + " trailing", "unexpected_text"),
        (format!("{CALLS}{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}cut"), "incomplete_call"),
        (block(&[call("read", &[("path", &format!("a{CALL_END}b"))])], ""), "incomplete_call"),
        (block(&[call("put", &[("text", "a"), ("n", &format!("\"x{ARG_VALUE_END}"))])], ""), "incomplete_call"),
        (block(&[duplicate()], ""), "duplicate_parameter"),
    ];
    for (raw, code) in cases {
        let text = format!("Before.\n{raw}");
        for pieces in [vec![text.clone()], chars(&text)] {
            let r = run(&pieces, &[]);
            assert!(!r.deltas.is_empty(), "{raw}");
            assert!(["read", "put"].contains(&field(&r.deltas[0], "name")));
            assert_eq!((content_only(&r.message), r.reason.as_str()), (text.clone(), "length"));
            assert_eq!((r.output.fallback, r.output.invalid.as_deref()), (true, Some(code)), "{raw}");
        }
    }
}

#[test]
fn invalid_before_the_header_keeps_the_content_fallback() {
    let named = pyjson::loads(r#"{"type": "function", "function": {"name": "read"}}"#).unwrap();
    let cases = [
        (block(&[call("bad name", &[("path", "a")])], ""), None, "unknown_function"),
        (block(&[call("read", &[("path", "a")])], ""), Some(Value::str("none")), "tool_choice"),
        (block(&[call("ping", &[])], ""), Some(named), "tool_choice"),
        (format!("{CALLS}{{\"name\":\"read\"}}{CALLS_END}"), None, "function_tag"),
    ];
    for (raw, choice, code) in cases {
        let options: Vec<(&str, Value)> = choice.into_iter().map(|c| ("tool_choice", c)).collect();
        let r = run(&chars(&raw), &options);
        assert!(r.deltas.is_empty(), "{raw}");
        assert_eq!((content_only(&r.message), r.reason.as_str()), (raw.clone(), "stop"));
        assert_eq!(r.output.invalid.as_deref(), Some(code), "{raw}");
    }
}

#[test]
fn stream_off_sends_calls_whole() {
    let text = block(&[call("read", &[("path", "a.py")])], "");
    let mut output = ToolOutput::new(Flavor::Hy4, request(true, &[]), false, false).unwrap();
    output.feed(&text).unwrap();
    assert!(output.take_deltas().is_empty());
    let (_, deltas, reason) = output.finish("stop").unwrap();
    assert_eq!((reason.as_str(), deltas.len()), ("tool_calls", 1));
}

#[test]
fn no_streamed_prefix_can_make_the_next_request_fail() {
    let after_deltas = [
        block(&[duplicate()], ""),
        block(&[call("read", &[("path", "a.py"), ("offset", "x")])], ""),
        block(&[call("read", &[("offset", "4")])], ""),
        block(&[call("write", &[("path", "a"), ("content", "b"), ("mode", "x")])], ""),
        block(&[call("read", &[("path", "a.py")])], "") + " trailing",
        format!("{CALLS}{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}cut"),
        format!("{CALLS}{CALL}read{ARG_KEY}"),
        block(&[call("read", &[("path", &format!("a{CALL_END}b"))])], ""),
        block(
            &[call("read", &[("path", "a.py")]), call("write", &[("path", "p"), ("content", "c"), ("lines", "[1,")])],
            "",
        ),
    ];
    let mut checked = 0;
    for raw in after_deltas {
        let text = format!("Before.\n{raw}");
        for pieces in splits(&text) {
            let r = run(&pieces, &[]);
            let calls = joined_calls(&r.deltas);
            if calls.is_empty() {
                continue;
            }
            let call_values: Vec<Value> = calls
                .iter()
                .map(|(id, name, arguments)| {
                    let mut function = Dict::new();
                    function.insert("name".into(), Value::str(name.as_str()));
                    function.insert("arguments".into(), Value::str(arguments.as_str()));
                    let mut call = Dict::new();
                    call.insert("id".into(), id.clone().map(Value::Str).unwrap_or(Value::Null));
                    call.insert("type".into(), Value::str("function"));
                    call.insert("function".into(), Value::Dict(function));
                    Value::Dict(call)
                })
                .collect();
            let mut messages = vec![pyjson::loads(r#"{"role": "user", "content": "Go"}"#).unwrap()];
            let mut assistant = Dict::new();
            assistant.insert("role".into(), Value::str("assistant"));
            let content = if r.content.is_empty() { Value::Null } else { Value::str(r.content.as_str()) };
            assistant.insert("content".into(), content);
            assistant.insert("tool_calls".into(), Value::List(call_values));
            messages.push(Value::Dict(assistant));
            for (id, _, _) in &calls {
                let mut tool = Dict::new();
                tool.insert("role".into(), Value::str("tool"));
                tool.insert("tool_call_id".into(), id.clone().map(Value::Str).unwrap_or(Value::Null));
                tool.insert("content".into(), Value::str("cut"));
                messages.push(Value::Dict(tool));
            }
            messages.push(pyjson::loads(r#"{"role": "user", "content": "Again"}"#).unwrap());
            let mut body = Dict::new();
            body.insert("messages".into(), Value::List(messages));
            body.insert("tools".into(), pyjson::loads(MORE_TOOLS).unwrap());
            let follow = validate_request(&Value::Dict(body), "chat", &ValidateOptions::new("crucible"));
            let follow = follow.unwrap_or_else(|e| panic!("{raw:?} {pieces:?}: {}", e.message));
            let kept = follow.messages[1].get("tool_calls").and_then(Value::as_list).unwrap();
            assert_eq!(kept.len(), calls.len());
            for call in kept {
                assert!(matches!(call.get("function").and_then(|f| f.get("arguments")), Some(Value::Dict(_))));
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn hy4_stream_long_key_and_embedded_arg_value_end_scan_linearly() {
    // (a) 32 KiB key fed in 16-byte chunks into hy4_key.
    let long_key = "k".repeat(32_768);
    let key_input = block(&[call("free", &[(&long_key, "42")])], "");
    let key_chunks: Vec<String> = key_input
        .as_bytes()
        .chunks(16)
        .map(|b| std::str::from_utf8(b).unwrap().to_string())
        .collect();
    let r_key = run(&key_chunks, &[]);
    assert_eq!(r_key.reason, "tool_calls");
    let joined_key = joined_calls(&r_key.deltas);
    let expected_key = r_key.message.get("tool_calls").and_then(Value::as_list).unwrap()[0].clone();
    assert_eq!(joined_key.len(), 1);
    assert_eq!(joined_key[0].1, "free");
    assert_eq!(joined_key[0].2, field(&expected_key, "arguments"));

    // (b) Strict JSON object containing 2,000 literal `</arg_value:opensource>` tokens.
    let embedded = ARG_VALUE_END.repeat(2_000);
    let obj_val = format!(r#"{{"s":"{embedded}"}}"#);
    let obj_input = block(&[call("put", &[("text", "ok"), ("obj", &obj_val)])], "");
    let obj_chunks: Vec<String> = obj_input
        .as_bytes()
        .chunks(ARG_VALUE_END.len())
        .map(|b| std::str::from_utf8(b).unwrap().to_string())
        .collect();
    let r_obj = run(&obj_chunks, &[]);
    assert_eq!(r_obj.reason, "tool_calls");
    let joined_obj = joined_calls(&r_obj.deltas);
    let expected_obj = r_obj.message.get("tool_calls").and_then(Value::as_list).unwrap()[0].clone();
    assert_eq!(joined_obj.len(), 1);
    assert_eq!(joined_obj[0].1, "put");
    assert_eq!(joined_obj[0].2, field(&expected_obj, "arguments"));
}
