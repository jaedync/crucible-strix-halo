//! Unconstrained tool calls of the tag and DSML families: JSON bodies, prose around calls, and missing end tags.
//! A call that validates stands. The first malformed call ends the calls, and its text is content.
use crucible_chat::pyjson;
use crucible_chat::thinking::ThinkSplitter;
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::value::Value;
use proptest::prelude::*;

const FLAVORS: [Flavor; 4] = [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next, Flavor::DeepseekV41];
const XML: [Flavor; 3] = [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next];

fn request() -> ToolRequest {
    let tools = pyjson::loads(
        r#"[
      {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{
        "path":{"type":"string"},"offset":{"type":"integer"}},"required":["path"]}}},
      {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}]"#,
    )
    .unwrap();
    ToolRequest {
        tools: tools.as_list().unwrap().to_vec(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    }
}

#[derive(Debug, PartialEq, Clone)]
struct Run {
    content: String,
    calls: Vec<(String, String)>,
    reason: String,
    invalid: Option<String>,
    unchecked: Vec<&'static str>,
}

/// The parsed turn. The streamed text and argument deltas must join to the final message.
fn run_with(flavor: Flavor, req: &ToolRequest, stream: bool, pieces: &[&str], upstream: &str) -> Run {
    let mut out = ToolOutput::new(flavor, req.clone(), stream, false).unwrap();
    let (mut shown, mut deltas) = (String::new(), Vec::new());
    for piece in pieces {
        shown.push_str(&out.feed(piece).unwrap());
        deltas.extend(out.take_deltas());
    }
    let (message, rest, reason) = out.finish(upstream).unwrap();
    deltas.extend(rest);
    let content = message.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    assert!(content.starts_with(&shown), "{shown:?} / {content:?}");
    let calls: Vec<(String, String)> = message
        .get("tool_calls")
        .and_then(Value::as_list)
        .unwrap_or_default()
        .iter()
        .map(|c| {
            let f = c.get("function").unwrap();
            let text = |k: &str| f.get(k).unwrap().as_str().unwrap().to_string();
            (text("name"), text("arguments"))
        })
        .collect();
    let mut streamed: Vec<(String, String)> = Vec::new();
    for delta in &deltas {
        for item in delta.get("tool_calls").unwrap().as_list().unwrap() {
            let f = item.get("function").unwrap();
            if let Some(name) = f.get("name").and_then(Value::as_str) {
                assert!(matches!(item.get("index"), Some(Value::Int(i)) if *i as usize == streamed.len()));
                streamed.push((name.into(), String::new()));
            }
            streamed.last_mut().unwrap().1.push_str(f.get("arguments").and_then(Value::as_str).unwrap_or(""));
        }
    }
    // Also on a fallback, the client got exactly the calls of the message.
    if !req.constraint {
        assert_eq!(streamed, if stream { calls.clone() } else { streamed.clone() }, "{flavor:?} {pieces:?}");
        assert!(streamed.is_empty() || streamed == calls, "{flavor:?} {pieces:?}");
    }
    Run { content, calls, reason, invalid: out.invalid.clone(), unchecked: out.unchecked.clone() }
}

fn run(flavor: Flavor, text: &str, upstream: &str) -> Run {
    let whole = run_with(flavor, &request(), false, &[text], upstream);
    let chars: Vec<&str> = text.split_inclusive(|_| true).collect();
    for pieces in [vec![text], chars] {
        let streamed = run_with(flavor, &request(), true, &pieces, upstream);
        assert_eq!((&streamed.content, &streamed.calls), (&whole.content, &whole.calls), "{flavor:?} {text:?}");
        assert_eq!(streamed.invalid, whole.invalid);
    }
    whole
}

fn read(path: &str) -> (String, String) {
    ("read".into(), format!(r#"{{"path":{}}}"#, pyjson::dumps(&Value::str(path))))
}

fn ping() -> (String, String) {
    ("ping".into(), "{}".into())
}

fn call(flavor: Flavor, path: &str) -> String {
    match flavor {
        Flavor::Glm5Next => {
            format!("<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>{path}</arg_value>\n</tool_call>")
        }
        Flavor::DeepseekV41 => format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">{path}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        ),
        _ => format!("<tool_call>\n<function=read>\n<parameter=path>\n{path}\n</parameter>\n</function>\n</tool_call>"),
    }
}

// ---- Gap 1: JSON bodies ----

#[test]
fn json_bodies_are_calls() {
    let a = || vec![read("a")];
    for (body, want) in [
        (r#"{"name": "read", "arguments": {"path": "a"}}"#, a()),
        ("\n{\"name\": \"read\", \"arguments\": \"{\\\"path\\\": \\\"a\\\"}\"}\n", a()),
        (r#"{"name": "read", "parameters": {"path": "a"}}"#, a()),
        (r#"{"type":"function","function":{"name":"read","arguments":{"path":"a"}}}"#, a()),
        (r#"{"name": "ping"}"#, vec![ping()]),
        (r#"{"name": "ping", "arguments": null}"#, vec![ping()]),
        (r#"{"name": "ping", "arguments": ""}"#, vec![ping()]),
        (r#"[{"name":"read","arguments":{"path":"a"}}, {"name":"ping"},]"#, vec![read("a"), ping()]),
        ("{\"name\":\"read\",\"arguments\":{\"path\":\"a\"}},\n{\"name\":\"ping\"} ,", vec![read("a"), ping()]),
        (r#"{"name":"read","arguments":{"path":"</tool_call> {"}}"#, vec![read("</tool_call> {")]),
    ] {
        for flavor in XML {
            let got = run(flavor, &format!("Hi <tool_call>{body}</tool_call>"), "stop");
            assert_eq!((got.calls, got.reason.as_str()), (want.clone(), "tool_calls"), "{flavor:?} {body}");
            assert_eq!((got.content.as_str(), got.invalid), ("Hi ", None));
        }
    }
}

#[test]
fn json_bodies_keep_the_policy_and_the_schema_report() {
    for flavor in XML {
        let odd = run(flavor, r#"<tool_call>{"name":"read","arguments":{"offset":1}}</tool_call>"#, "stop");
        assert_eq!(odd.unchecked, ["schema_mismatch"]);
        let unknown = run(flavor, r#"<tool_call>{"name":"other","arguments":{}}</tool_call>"#, "stop");
        assert_eq!((unknown.calls.len(), unknown.unchecked), (1, vec!["unknown_function"]));
        let two = r#"<tool_call>[{"name":"ping"},{"name":"ping"}]</tool_call>"#;
        let single = ToolRequest { parallel_tool_calls: false, ..request() };
        let got = run_with(flavor, &single, false, &[two], "stop");
        assert_eq!((got.invalid.as_deref(), got.content.as_str(), got.calls.len()), (Some("parallel_calls"), two, 0));
        let many = format!("<tool_call>[{}]</tool_call>", vec![r#"{"name":"ping"}"#; 129].join(","));
        let got = run_with(flavor, &request(), false, &[&many], "stop");
        assert_eq!((got.invalid.as_deref(), got.calls.len()), (Some("too_many_calls"), 0));
        for bad in [
            r#"{"name":"ping","arguments":[1]}"#,
            r#"{"name":"ping","arguments":"[1]"}"#,
            r#"{"name":"ping","arguments":{"a":1,"a":2}}"#,
            r#"{"arguments":{}}"#,
            r#"{"name":"ping"} and more"#,
            r#"{"name":"ping","arguments":{},"parameters":{}}"#,
            "[]",
        ] {
            let text = format!("<tool_call>{bad}</tool_call>");
            let got = run(flavor, &text, "stop");
            assert!(got.calls.is_empty() && got.content == text, "{flavor:?} {bad}");
        }
    }
}

#[test]
fn a_constraint_keeps_the_exact_form() {
    let armed = ToolRequest { constraint: true, ..request() };
    for flavor in FLAVORS {
        for stream in [false, true] {
            let text = format!("{} and more", call(flavor, "a"));
            let got = run_with(flavor, &armed, stream, &[&text], "stop");
            assert_eq!((got.invalid.as_deref(), got.calls.len()), (Some("unexpected_text"), 0), "{flavor:?}");
        }
    }
    let json = r#"<tool_call>{"name":"ping"}</tool_call>"#;
    assert_eq!(run_with(Flavor::Qwen4, &armed, false, &[json], "stop").invalid.as_deref(), Some("function_tag"));
}

/// A field outside the function of a wrapper must not get lost.
#[test]
fn json_wrappers_keep_all_their_fields() {
    let inner = r#""function":{"name":"read","arguments":{"path":"old.py"}}"#;
    for body in [
        format!(r#"{{"type":"function",{inner},"arguments":{{"path":"new.py"}}}}"#),
        r#"{"type":"function","function":{"name":"read"},"arguments":{"path":"new.py"}}"#.to_string(),
        format!(r#"{{{inner},"parameters":{{}}}}"#),
        format!(r#"{{{inner},"path":"new.py"}}"#),
        format!(r#"{{"type":"custom",{inner}}}"#),
        r#"{"type":1,"name":"ping"}"#.to_string(),
        r#"{"function":{"name":"ping","function":{"name":"read"}}}"#.to_string(),
    ] {
        for flavor in XML {
            let text = format!("<tool_call>{body}</tool_call>");
            let got = run(flavor, &text, "stop");
            assert!(got.calls.is_empty() && got.content == text, "{flavor:?} {body} {:?}", got.calls);
        }
    }
    for flavor in XML {
        let text = format!(r#"<tool_call>{{"id":"c","type":"function",{inner}}}</tool_call>"#);
        assert_eq!(run(flavor, &text, "stop").calls, [read("old.py")], "{flavor:?}");
    }
}

fn strict_request() -> ToolRequest {
    let text = pyjson::dumps(&Value::List(request().tools)).replace(r#""name": "#, r#""strict": true, "name": "#);
    ToolRequest { tools: pyjson::loads(&text).unwrap().as_list().unwrap().to_vec(), ..request() }
}

/// A strict tool takes the form of its model only, with all end tags.
#[test]
fn strict_tools_need_the_exact_form() {
    for flavor in FLAVORS {
        let full = call(flavor, "a");
        for stream in [false, true] {
            assert_eq!(run_with(flavor, &strict_request(), stream, &[&full], "stop").calls, [read("a")], "{flavor:?}");
            for (cut, _) in full.char_indices().skip(1) {
                let got = run_with(flavor, &strict_request(), stream, &[&full[..cut]], "stop");
                assert!(got.calls.is_empty(), "{flavor:?} {:?}", &full[..cut]);
            }
            if flavor != Flavor::DeepseekV41 {
                let json = r#"<tool_call>{"name":"ping"}</tool_call>"#;
                let got = run_with(flavor, &strict_request(), stream, &[json], "stop");
                assert_eq!((got.calls.len(), got.invalid.as_deref()), (0, Some("function_tag")), "{flavor:?}");
            }
        }
    }
}

// ---- Gap 2: prose around calls ----

#[test]
fn prose_around_and_between_calls_stays_content() {
    for flavor in FLAVORS {
        let (one, two) = (call(flavor, "a"), call(flavor, "b"));
        for (text, content) in [
            (format!("Look. {one}\nDone."), "Look. \nDone."),
            (format!("{one}\n\nThen this:\n{two}\n"), if flavor == Flavor::DeepseekV41 { "\n\nThen this:" } else { "\n\nThen this:\n" }),
            (format!("{one}\nDone."), "\nDone."),
            (format!("{one}\n{two}"), ""),
        ] {
            let got = run(flavor, &text, "stop");
            let want = if text.contains(&two) { vec![read("a"), read("b")] } else { vec![read("a")] };
            assert_eq!((&got.calls, got.reason.as_str()), (&want, "tool_calls"), "{flavor:?} {text:?}");
            assert_eq!((got.content.as_str(), got.invalid), (content, None), "{flavor:?} {text:?}");
        }
    }
}

#[test]
fn calls_after_a_malformed_call_do_not_run() {
    for flavor in FLAVORS {
        let bad = match flavor {
            Flavor::Glm5Next => "<tool_call>read<arg_key>path</arg_key>oops</tool_call>",
            Flavor::DeepseekV41 => "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\noops\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
            _ => "<tool_call><function=read>oops</function></tool_call>",
        };
        let text = format!("{}{bad}{}", call(flavor, "a"), call(flavor, "b"));
        let got = run_with(flavor, &request(), false, &[&text], "stop");
        assert_eq!((got.calls, got.reason.as_str()), (vec![read("a")], "tool_calls"), "{flavor:?}");
        assert_eq!(got.content, format!("{bad}{}", call(flavor, "b")));
        assert!(got.invalid.is_some());
    }
}

// ---- Gap 3: missing end tags ----

#[test]
fn a_complete_call_survives_missing_end_tags_at_the_end_of_the_turn() {
    for flavor in FLAVORS {
        let full = call(flavor, "a b");
        let closed = match flavor {
            Flavor::Glm5Next => "</arg_value>",
            Flavor::DeepseekV41 => "</｜DSML｜ parameter>",
            _ => "</parameter>",
        };
        let complete = full.find(closed).unwrap() + closed.len();
        for (cut, _) in full.char_indices().skip(1) {
            let text = &full[..cut];
            let stop = run(flavor, text, "stop");
            let length = run(flavor, text, "length");
            assert!(length.calls.is_empty() && length.content == text, "{flavor:?} {text:?}");
            if cut >= complete {
                assert_eq!((stop.calls, stop.reason.as_str()), (vec![read("a b")], "tool_calls"), "{flavor:?} {text:?}");
                assert_eq!((stop.content.as_str(), stop.invalid), ("", None));
            } else {
                assert!(stop.calls.is_empty() && stop.content.trim_start() == text.trim_start(), "{flavor:?} {text:?}");
            }
        }
    }
}

#[test]
fn recovery_needs_a_call_that_fits_its_schema() {
    for (flavor, text) in [
        (Flavor::Checkpoint, "<tool_call>\n<function=read>\n"),
        (Flavor::Qwen4, "<tool_call>\n<function=read>\n<parameter=offset>\n1\n</parameter>\n"),
        (Flavor::Glm5Next, "<tool_call>read"),
        (Flavor::Glm5Next, "<tool_call>other"),
        (Flavor::DeepseekV41, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n"),
        (Flavor::Qwen4, r#"<tool_call>{"name":"read"}"#),
        (Flavor::Qwen4, r#"<tool_call>{"name":"read","arguments":{"path":"a"}"#),
    ] {
        let got = run(flavor, text, "stop");
        assert!(got.calls.is_empty() && got.content == text, "{flavor:?} {text:?} {got:?}");
    }
    for (flavor, text) in [
        (Flavor::Checkpoint, "<tool_call>\n<function=ping>\n"),
        (Flavor::Glm5Next, "<tool_call>ping"),
        (Flavor::Glm5Next, "<tool_call>\n ping \n</tool_call>"),
        (Flavor::Qwen4, r#"<tool_call>{"name":"ping"}"#),
        (Flavor::DeepseekV41, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n"),
    ] {
        assert_eq!(run(flavor, text, "stop").calls, [ping()], "{flavor:?} {text:?}");
    }
}

#[test]
fn a_missing_end_tag_between_calls_does_not_lose_them() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next] {
        let open = call(flavor, "a").replace("</tool_call>", "");
        let text = format!("{open}{}", call(flavor, "b"));
        assert_eq!(run(flavor, &text, "stop").calls, [read("a"), read("b")], "{flavor:?}");
    }
    let no_function_end = "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n</tool_call>";
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        assert_eq!(run(flavor, no_function_end, "stop").calls, [read("a")]);
    }
}

/// Text after </function> can still change the call, so only the end of the turn repairs the missing end tag.
#[test]
fn text_after_an_unclosed_call_waits_for_the_end_of_the_turn() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        let open = "<tool_call><function=read><parameter=path>a.py</parameter></function>";
        for tail in ["\nmore", "\n<parameter=path>b.py</parameter>", " <"] {
            let text = format!("{open}{tail}");
            let got = run(flavor, &text, "length");
            assert_eq!((got.calls.len(), got.invalid.as_deref()), (0, Some("incomplete_call")), "{flavor:?} {tail}");
            assert_eq!((got.content, got.reason.as_str()), (text, "length"));
        }
        let got = run(flavor, &format!("{open}\nmore"), "stop");
        assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![read("a.py")], "\nmore", None));
        for tail in ["\n<parameter=path>b.py</parameter>", "\nmore</tool_call>", "</function>"] {
            let got = run(flavor, &format!("{open}{tail}"), "stop");
            assert!(got.calls.is_empty() && got.invalid.is_some(), "{flavor:?} {tail} {:?}", got.calls);
        }
    }
}

#[test]
fn a_cut_call_start_reports_the_fallback() {
    for flavor in XML {
        for tail in ["<tool_call>", "<tool_call>[", "<tool_call>[ ", "<tool_call>[{", "<tool_call>{"] {
            let text = format!("{}{tail}", call(flavor, "a"));
            let got = run(flavor, &text, "length");
            assert_eq!((got.calls, got.reason.as_str()), (vec![read("a")], "length"), "{flavor:?} {tail}");
            assert_eq!((got.content.as_str(), got.invalid.as_deref()), (tail, Some("incomplete_call")));
        }
    }
}

#[test]
fn an_end_of_turn_is_not_kept_in_a_call_that_only_lacks_end_tags() {
    for flavor in FLAVORS {
        let full = call(flavor, "a");
        let mut out = ToolOutput::new(flavor, request(), false, false).unwrap();
        let cut = full.rfind("a</").or(full.rfind("a\n</")).unwrap() + 1;
        out.feed(&full[..cut]).unwrap();
        assert!(out.open_call().unwrap(), "{flavor:?}");
        let end = full.rfind("</").unwrap();
        out.feed(&full[cut..end]).unwrap();
        assert!(!out.open_call().unwrap(), "{flavor:?}");
    }
}

/// DSML in open reasoning is always spelled with ordinary tokens or comes from a cut turn. The rules of a spelled block
/// apply: its own line outside a code block, exact names, complete calls, no grammar, no strict tool.
#[test]
fn a_dsml_block_in_reasoning_needs_the_rules_of_a_spelled_block() {
    let find = |req: &ToolRequest, text: &str| {
        let out = ToolOutput::new(Flavor::DeepseekV41, req.clone(), false, false).unwrap();
        out.deepseek_block_in_reasoning(text).unwrap()
    };
    let block = call(Flavor::DeepseekV41, "a");
    let plan = format!("Plan.\n{block}");
    assert_eq!(find(&request(), &plan).as_deref(), Some(block.as_str()));
    assert_eq!(find(&ToolRequest { constraint: true, ..request() }, &plan), None);
    assert_eq!(find(&strict_request(), &plan), None);
    let named = pyjson::loads(r#"{"type":"function","function":{"name":"ping"}}"#).unwrap();
    assert_eq!(find(&ToolRequest { tool_choice: named, ..request() }, &plan), None);
    let invoke = "<｜DSML｜ invoke name=\"ping\">\n";
    let many = format!("<｜DSML｜ calls>\n{}</｜DSML｜ calls>", invoke.repeat(129));
    let in_value = call(Flavor::DeepseekV41, &format!("x\n<｜DSML｜ calls>\n{invoke}"));
    let open_value = in_value.split("</｜DSML｜ parameter>").next().unwrap();
    for text in [
        format!("~~~\n```\n{block}"),
        format!("````\n```\n{block}"),
        format!("Write {block}"),
        block.replace("\"read\"", "\"READ\""),
        block.replace("\"read\"", "\"x::read\""),
        many,
        open_value.to_string(),
    ] {
        assert_eq!(find(&request(), &text), None, "{text}");
    }
    // The second read of the block, as the reply makes its calls, resolves no name either.
    let out = ToolOutput::new(Flavor::DeepseekV41, request(), false, false).unwrap();
    let mut out = out.for_reasoning(false);
    out.feed(&block.replace("\"read\"", "\"READ\"")).unwrap();
    out.finish("stop").unwrap();
    assert_eq!(out.unchecked, ["unknown_function"]);
}

/// A long open call is not read again for each piece.
#[test]
fn long_open_calls_take_linear_time() {
    let start = std::time::Instant::now();
    let long = "let x = a > b; // </b>\n".repeat(12_000);
    let json = format!(r#"<tool_call>{{"name":"read","arguments":{{"path":{}}}}}</tool_call>"#, pyjson::dumps(&Value::str(&long)));
    for flavor in FLAVORS {
        let mut texts = vec![call(flavor, &format!("{long}x"))];
        if flavor != Flavor::DeepseekV41 {
            texts.push(json.clone());
        }
        for text in texts {
            let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).step_by(4).chain([text.len()]).collect();
            let pieces: Vec<&str> = bounds.windows(2).map(|w| &text[w[0]..w[1]]).collect();
            assert_eq!(run_with(flavor, &request(), true, &pieces, "stop").calls.len(), 1, "{flavor:?}");
        }
    }
    assert!(start.elapsed().as_secs() < 20, "possible quadratic read: {:?}", start.elapsed());
}

/// Markers and white space that come in many pieces are not read again from the start of the call.
#[test]
fn repeated_markers_take_linear_time() {
    let ping = r#"<tool_call>{"name":"ping"}</tool_call>"#;
    let value = |piece: &'static str| (r#"<tool_call>{"name":"read","arguments":{"path":""#, piece, r#""}}</tool_call>"#);
    let param = |piece: &'static str| {
        ("<tool_call><function=read><parameter=path>", piece, "</parameter></function></tool_call>")
    };
    let block = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">";
    let block_end = "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for (flavor, (head, piece, tail)) in [
        (Flavor::Checkpoint, value("</tool_call>")),
        (Flavor::Glm5Next, value("<tool_call>")),
        (Flavor::Qwen4, param("<tool_call>")),
        (Flavor::Checkpoint, (ping, "    ", "")),
        (Flavor::DeepseekV41, ("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">", "<｜DSML｜ ", "")),
        (Flavor::DeepseekV41, (block, "<｜DSML｜ calls>\n", block_end)),
        (Flavor::DeepseekV41, (block, "</｜DSML｜ calls>\n", block_end)),
    ] {
        let start = std::time::Instant::now();
        let pieces: Vec<&str> = [head].into_iter().chain(std::iter::repeat_n(piece, 30_000)).chain([tail]).collect();
        run_with(flavor, &request(), true, &pieces, "stop");
        assert!(start.elapsed().as_secs() < 6, "{flavor:?} {piece:?} took {:?}", start.elapsed());
    }
}

// ---- Properties ----

fn fragments(flavor: Flavor) -> Vec<String> {
    let mut parts: Vec<String> = ["Hello ", "\n", " ", "雪", "🦀", "<", "```", "text."].map(String::from).to_vec();
    parts.extend([call(flavor, "a"), call(flavor, "é </b>"), call(flavor, "x\ny")]);
    if flavor == Flavor::DeepseekV41 {
        let full = call(flavor, "z");
        parts.push(full[..full.len() - "</｜DSML｜ calls>".len()].into());
        parts.push("<｜DSML｜ calls>".into());
        parts.push("</｜DSML｜ calls>".into());
        parts.push("<｜DSML｜ invoke name=\"ping\">".into());
    } else {
        parts.push(call(flavor, "z").replace("</tool_call>", ""));
        parts.push("<parameter=path>b</parameter>".into());
        parts.push("</function>".into());
        parts.push("<tool_call>[".into());
        parts.push(r#"<tool_call>{"function":{"name":"ping"},"arguments":{}}</tool_call>"#.into());
        parts.push(r#"<tool_call>{"name":"read","arguments":{"path":"</tool_call>雪"}}</tool_call>"#.into());
        parts.push(r#"<tool_call>[{"name":"ping"},{"name":"read","arguments":"{\"path\":\"q\"}"}]</tool_call>"#.into());
        parts.push(r#"<tool_call>{"name":"#.into());
        parts.push("<tool_call>".into());
        parts.push("</tool_call>".into());
    }
    parts
}

fn cut<'a>(text: &'a str, cuts: &[usize]) -> Vec<&'a str> {
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    let mut at: Vec<usize> = cuts.iter().map(|c| bounds[c % bounds.len()]).chain([0, text.len()]).collect();
    at.sort_unstable();
    at.dedup();
    at.windows(2).map(|w| &text[w[0]..w[1]]).collect()
}

/// A DeepSeek token stream after the reasoning. Each piece is a token: (text, it is the DSML control).
fn tokens(pieces: &[(&str, bool)], stream: bool, upstream: &str) -> (String, usize, Option<String>) {
    const CONTROL: u32 = 7;
    let mut out = ToolOutput::new(Flavor::DeepseekV41, request(), stream, false).unwrap();
    let mut think = ThinkSplitter::new(false, "</think>", Some(8));
    let (mut shown, mut deltas) = (String::new(), 0);
    for &(text, control) in pieces {
        let (_, answer) = out.deepseek_token(&mut think, text, Some(if control { CONTROL } else { 1 }), CONTROL, false);
        shown.push_str(&out.feed(&answer).unwrap());
        deltas += out.take_deltas().len();
    }
    let (message, rest, _) = out.finish(upstream).unwrap();
    let content = message.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default().len();
    assert!(content.starts_with(&shown) && (!stream || deltas + rest.len() == calls));
    (content, calls, out.invalid.clone())
}

proptest! {
    /// Ordinary tokens spell the blocks, and some markers are real controls.
    #[test]
    fn spelled_blocks_give_one_result_for_every_split(
        picks in prop::collection::vec((any::<usize>(), prop::bool::weighted(0.2)), 0..8),
        cuts in prop::collection::vec(any::<usize>(), 0..24), length in any::<bool>(),
    ) {
        const MARK: &str = "｜DSML｜";
        let mut pool = fragments(Flavor::DeepseekV41);
        pool.extend(["```xml\n", "\n```\n", "\n~~~\n", "\n    ", "\n- ```\n", "\n"].map(String::from));
        pool.push(format!("\n{}", call(Flavor::DeepseekV41, "w").replace("read", "other")));
        pool.push(format!("\n{}", call(Flavor::DeepseekV41, "x\n<｜DSML｜ calls>\n")));
        pool.push(format!("\n{}", call(Flavor::DeepseekV41, "a")));
        let upstream = if length { "length" } else { "stop" };
        // The parts of a text between its control tokens, which no split can cut.
        let mut parts: Vec<(String, bool)> = vec![(String::new(), false)];
        for (pick, real) in picks {
            for (i, text) in pool[pick % pool.len()].split(MARK).enumerate() {
                if i > 0 && real {
                    parts.push((MARK.into(), true));
                    parts.push((String::new(), false));
                } else if i > 0 {
                    parts.last_mut().unwrap().0.push_str(MARK);
                }
                parts.last_mut().unwrap().0.push_str(text);
            }
        }
        let split = |by: &dyn Fn(&str) -> Vec<String>| -> Vec<(String, bool)> {
            let each = |(text, real): &(String, bool)| {
                let real = *real;
                let texts = if real { vec![text.clone()] } else { by(text) };
                texts.into_iter().map(|text| (text, real)).collect::<Vec<_>>()
            };
            parts.iter().flat_map(each).collect()
        };
        let own = |v: Vec<&str>| v.into_iter().map(String::from).collect::<Vec<_>>();
        let all = [
            split(&|t| vec![t.to_string()]),
            split(&|t| own(cut(t, &cuts))),
            split(&|t| own(t.split_inclusive(|_| true).collect())),
        ];
        let mut seen = None;
        for pieces in &all {
            let pieces: Vec<(&str, bool)> = pieces.iter().map(|(t, real)| (t.as_str(), *real)).collect();
            for stream in [false, true] {
                let got = tokens(&pieces, stream, upstream);
                prop_assert_eq!(seen.get_or_insert_with(|| got.clone()), &got, "{:?}", pieces);
            }
        }
    }

    #[test]
    fn any_mix_gives_one_result_for_every_split(
        picks in prop::collection::vec(any::<usize>(), 0..9),
        cuts in prop::collection::vec(any::<usize>(), 0..24),
        length in any::<bool>(),
    ) {
        for flavor in FLAVORS {
            let pool = fragments(flavor);
            let text: String = picks.iter().map(|p| pool[p % pool.len()].as_str()).collect();
            let upstream = if length { "length" } else { "stop" };
            let whole = run_with(flavor, &request(), false, &[&text], upstream);
            prop_assert!(!whole.content.contains("call_"));
            for pieces in [cut(&text, &cuts), text.split_inclusive(|_| true).collect()] {
                prop_assert_eq!(&run_with(flavor, &request(), false, &pieces, upstream), &whole, "{:?}", flavor);
                let live = run_with(flavor, &request(), true, &pieces, upstream);
                prop_assert_eq!(
                    (&live.content, &live.calls, &live.invalid),
                    (&whole.content, &whole.calls, &whole.invalid), "{:?} {:?}", flavor, &text
                );
            }
        }
    }

    #[test]
    fn prose_and_calls_interleave_without_loss(
        prose in prop::collection::vec("[a-z雪🦀]{1,6}", 1..6), values in prop::collection::vec("[a-z雪🦀 ]{0,8}x", 6),
        json in any::<bool>(),
    ) {
        for flavor in FLAVORS {
            let mut text = String::new();
            for (i, part) in prose.iter().enumerate() {
                text.push_str(part);
                if json && flavor != Flavor::DeepseekV41 {
                    let args = pyjson::dumps(&Value::str(&values[i]));
                    text.push_str(&format!(r#"<tool_call>{{"name":"read","arguments":{{"path":{args}}}}}</tool_call>"#));
                } else {
                    text.push_str(&call(flavor, &values[i]));
                }
            }
            let got = run(flavor, &text, "stop");
            prop_assert_eq!(&got.content, &prose.concat());
            prop_assert_eq!(got.calls, values[..prose.len()].iter().map(|v| read(v)).collect::<Vec<_>>());
            prop_assert_eq!(got.invalid, None);
        }
    }
}
