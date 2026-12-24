//! Property tests of the stream parsers: any split of the model text into pieces gives the same parse as one piece
//! (ToolOutput of both families with and without the call stream, Qwen4ToolParser, ThinkSplitter), and the
//! streamed argument deltas of a call join to the arguments of the final message.
use crucible_chat::pyjson;
use crucible_chat::thinking::{ThinkSplitter, END};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::qwen4::Qwen4ToolParser;
use crucible_chat::value::Value;
use proptest::prelude::*;
use regex::Regex;
use std::collections::HashMap;

const PIECES: &[&str] = &[
    "Hello ",
    " ",
    "\n",
    "\r\n",
    "é",
    "😀",
    "<",
    ">",
    "{",
    "x</para",
    "<tool_call>",
    "</tool_call>",
    "\n<function=read>\n",
    "<function=ping>",
    "<function=strict_read>\n",
    "<parameter=path>\na.py\n</parameter>\n",
    "<parameter=path>\nsay </parameter> twice\n</parameter>\n",
    "<parameter=offset>\n4\n</parameter>\n",
    "<parameter=offset>\nfour\n</parameter>\n",
    "<parameter=flags>\n{\"full\":true}\n</parameter>\n",
    "<parameter=flags>\n{\"a\": \"</tool_call>\"}\n</parameter>\n",
    "</function>\n",
    "<invoke name=\"read\">",
    "<parameter name=\"path\">b.py</parameter>",
    "</invoke>",
    "<think>",
    "</think>",
    "<tool_call>\n<function=read>\n<parameter=path>\nc.py\n</parameter>\n</function>\n</tool_call>",
    "<tool_call>\r\n<function=read>\r\n<parameter=path>\r\nd.py\r\n</parameter>\r\n</function>\r\n</tool_call>",
    "<tool_call>\n<function=strict_read>\n<parameter=path>\ne.py\n</parameter>\n<parameter=flags>\n{\"q\": \"</parameter>\"}\n</parameter>\n</function>\n</tool_call>",
];

fn tools() -> Vec<Value> {
    let text = r#"[
      {"type": "function", "function": {"name": "read", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "offset": {"type": "integer"}, "flags": {"type": "object"}}, "required": ["path"]}}},
      {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}},
      {"type": "function", "function": {"name": "strict_read", "strict": true, "parameters": {"type": "object",
        "properties": {"path": {"type": "string"}, "flags": {"type": "object"}}, "required": ["path"],
        "additionalProperties": false}}}]"#;
    pyjson::loads(text).unwrap().as_list().unwrap().to_vec()
}

fn model_text() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::sample::select(PIECES), 0..14).prop_map(|parts| parts.concat())
}

/// The text cut at the given fractions (on character boundaries).
fn split(text: &str, cuts: &[f64]) -> Vec<String> {
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    let mut at: Vec<usize> = cuts.iter().map(|f| bounds[((bounds.len() - 1) as f64 * f) as usize]).collect();
    at.sort_unstable();
    at.dedup();
    let mut pieces = Vec::new();
    let mut last = 0;
    for a in at.into_iter().chain([text.len()]) {
        pieces.push(text[last..a].to_string());
        last = a;
    }
    pieces
}

struct Normalizer {
    re: Regex,
    seen: HashMap<String, usize>,
}

impl Normalizer {
    fn new() -> Self {
        Normalizer { re: Regex::new("call_[0-9a-f]{32}").unwrap(), seen: HashMap::new() }
    }

    fn text(&mut self, v: &Value) -> String {
        let text = pyjson::dumps(v);
        let mut out = String::new();
        let mut last = 0;
        for m in self.re.find_iter(&text) {
            out.push_str(&text[last..m.start()]);
            let next = self.seen.len();
            out.push_str(&format!("#{}", self.seen.entry(m.as_str().to_string()).or_insert(next)));
            last = m.end();
        }
        out.push_str(&text[last..]);
        out
    }
}

struct Run {
    content: String,
    message: String,
    reason: String,
    invalid: Option<String>,
    /// The joined argument deltas of each streamed call.
    arguments: Vec<String>,
}

fn run_output(flavor: Flavor, stream: bool, pieces: &[String]) -> Run {
    run_armed(flavor, stream, false, pieces)
}

/// constraint: a call grammar is armed, so the calls stream as the model writes them.
fn run_armed(flavor: Flavor, stream: bool, constraint: bool, pieces: &[String]) -> Run {
    let request =
        ToolRequest { tools: tools(), tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint };
    let mut out = ToolOutput::new(flavor, request, stream, false).unwrap();
    let mut content = String::new();
    let mut deltas = Vec::new();
    for piece in pieces {
        content.push_str(&out.feed(piece).unwrap());
        deltas.extend(out.take_deltas());
    }
    let (message, rest, reason) = out.finish("stop").unwrap();
    deltas.extend(rest);
    let mut arguments: Vec<String> = Vec::new();
    for delta in &deltas {
        let item = &delta.get("tool_calls").unwrap().as_list().unwrap()[0];
        let index = match item.get("index") {
            Some(Value::Int(i)) => *i as usize,
            _ => unreachable!(),
        };
        if arguments.len() <= index {
            arguments.resize(index + 1, String::new());
        }
        if let Some(a) = item.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str) {
            arguments[index].push_str(a);
        }
    }
    let mut ids = Normalizer::new();
    Run { content, message: ids.text(&message), reason, invalid: out.invalid.clone(), arguments }
}

fn final_arguments(message: &str) -> Vec<String> {
    let message = pyjson::loads(message).unwrap();
    match message.get("tool_calls") {
        Some(Value::List(calls)) => calls
            .iter()
            .map(|c| c.get("function").unwrap().get("arguments").unwrap().as_str().unwrap().to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn two_calls(flavor: Flavor, value: &str) -> String {
    if flavor == Flavor::Glm5Next {
        format!("<tool_call>read<arg_key>path</arg_key><arg_value>{value}</arg_value></tool_call><tool_call>ping</tool_call>")
    } else if flavor == Flavor::DeepseekV41 {
        format!(
            "<\u{ff5c}DSML\u{ff5c} calls>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"read\">\n<\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">{value}</\u{ff5c}DSML\u{ff5c} parameter>\n</\u{ff5c}DSML\u{ff5c} invoke>\n<\u{ff5c}DSML\u{ff5c} invoke name=\"ping\">\n</\u{ff5c}DSML\u{ff5c} invoke>\n</\u{ff5c}DSML\u{ff5c} calls>"
        )
    } else {
        format!("<tool_call>\n<function=read>\n<parameter=path>\n{value}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>")
    }
}

fn check_call_boundaries(flavor: Flavor) {
    // A code edit can contain the literal delimiter. It still has a parameter terminator of its own.
    let value = "match \"</tool_call>\" in é.rs";
    let text = two_calls(flavor, value);
    let complete = run_output(flavor, false, std::slice::from_ref(&text));
    assert_eq!(complete.reason, "tool_calls", "{flavor:?}: {:?}", complete.invalid);
    let expected = final_arguments(&complete.message);
    assert_eq!(expected.len(), 2);
    assert_eq!(pyjson::loads(&expected[0]).unwrap().get("path").and_then(Value::as_str), Some(value));
    assert_eq!(expected[1], "{}");
    for (split, _) in text.char_indices() {
        let pieces = [text[..split].to_string(), text[split..].to_string()];
        for armed in [false, true] {
            let run = run_armed(flavor, true, armed, &pieces);
            assert_eq!(run.message, complete.message, "{flavor:?} at {split}");
            assert_eq!(run.arguments, expected, "{flavor:?} at {split}");
        }
    }
}

#[test]
fn qwen_calls_allow_a_literal_end_tag_in_a_string() {
    check_call_boundaries(Flavor::Checkpoint);
    check_call_boundaries(Flavor::Qwen4);
}

#[test]
fn glm_calls_allow_a_literal_end_tag_in_a_string() {
    check_call_boundaries(Flavor::Glm5Next);
}

#[test]
fn deepseekv41_calls_allow_a_literal_end_tag_in_a_string() {
    check_call_boundaries(Flavor::DeepseekV41);
    // Also allow the flavor's own closing block delimiter inside a string="true" value.
    let value = "match \"</\u{ff5c}DSML\u{ff5c} calls>\" in é.rs";
    let text = two_calls(Flavor::DeepseekV41, value);
    let complete = run_output(Flavor::DeepseekV41, false, std::slice::from_ref(&text));
    assert_eq!(complete.reason, "tool_calls", "{:?}", complete.invalid);
    let expected = final_arguments(&complete.message);
    assert_eq!(expected.len(), 2);
    assert_eq!(pyjson::loads(&expected[0]).unwrap().get("path").and_then(Value::as_str), Some(value));
    assert_eq!(expected[1], "{}");
    for (split, _) in text.char_indices() {
        let pieces = [text[..split].to_string(), text[split..].to_string()];
        for armed in [false, true] {
            let run = run_armed(Flavor::DeepseekV41, true, armed, &pieces);
            assert_eq!(run.message, complete.message, "DeepseekV41 at {split}");
            assert_eq!(run.arguments, expected, "DeepseekV41 at {split}");
        }
    }
}

#[test]
fn standalone_glm_stream_keeps_a_literal_end_tag() {
    let text = two_calls(Flavor::Glm5Next, "literal </tool_call> here");
    let mut parser = crucible_chat::glm5next::Glm5NextStreamParser::new(false);
    for ch in text.chars() {
        parser.feed(&ch.to_string());
    }
    let done = parser.finish("stop");
    assert!(done.malformed.is_empty(), "{:?}", done.malformed);
    assert_eq!(done.tool_calls.len(), 2);
    let args = done.tool_calls[0].get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
    assert_eq!(pyjson::loads(args).unwrap().get("path").and_then(Value::as_str), Some("literal </tool_call> here"));
}

/// A `read` or `strict_read` call that writes `path` at the start and again at the end.
fn call_with_two_paths(name: &str, first: &str, last: &str) -> String {
    format!("<tool_call>\n<function={name}>\n<parameter=path>\n{first}\n</parameter>\n<parameter=flags>\n{{\"x\": 1}}\n</parameter>\n<parameter=path>\n{last}\n</parameter>\n</function>\n</tool_call>")
}

#[test]
fn a_parameter_repeated_with_the_same_text_counts_once() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        let text = call_with_two_paths("read", "a.py", "a.py");
        let complete = run_output(flavor, false, std::slice::from_ref(&text));
        assert_eq!(complete.reason, "tool_calls", "{flavor:?}: {:?}", complete.invalid);
        let expected = final_arguments(&complete.message);
        assert_eq!(expected, [r#"{"path":"a.py","flags":{"x":1}}"#], "{flavor:?}");
        for (split, _) in text.char_indices() {
            let pieces = [text[..split].to_string(), text[split..].to_string()];
            let run = run_output(flavor, true, &pieces);
            assert_eq!(run.message, complete.message, "{flavor:?} at {split}");
            assert_eq!(run.arguments, expected, "{flavor:?} at {split}");
        }
    }
}

#[test]
fn a_parameter_repeated_with_another_text_stays_a_malformed_call() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        // The server cannot know which of the two values the model means, and a strict call has no repeats at all.
        for text in [call_with_two_paths("read", "a.py", "b.py"), call_with_two_paths("strict_read", "a.py", "a.py")] {
            for stream in [false, true] {
                let run = run_output(flavor, stream, std::slice::from_ref(&text));
                assert_eq!(run.invalid.as_deref(), Some("duplicate_parameter"), "{flavor:?} stream {stream}: {text}");
                assert_ne!(run.reason, "tool_calls", "{flavor:?} stream {stream}: {text}");
            }
        }
    }
}

#[test]
fn a_cut_parameter_cannot_consume_the_next_call() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next, Flavor::DeepseekV41] {
        let truncated = match flavor {
            Flavor::Glm5Next => "<tool_call>read<arg_key>path</arg_key><arg_value>cut</tool_call>",
            Flavor::DeepseekV41 => "<\u{ff5c}DSML\u{ff5c} calls><\u{ff5c}DSML\u{ff5c} invoke name=\"read\"><\u{ff5c}DSML\u{ff5c} parameter name=\"path\" string=\"true\">cut</\u{ff5c}DSML\u{ff5c} calls>",
            _ => "<tool_call><function=read><parameter=path>cut</tool_call>",
        };
        let pieces = [truncated.to_string(), two_calls(flavor, "later")];
        for (stream, armed) in [(false, false), (false, true), (true, false), (true, true)] {
            let run = run_armed(flavor, stream, armed, &pieces);
            assert!(run.invalid.is_some());
            assert!(final_arguments(&run.message).is_empty());
            assert_ne!(run.reason, "tool_calls");
        }
    }
}

/// A match of the standalone parser ends at the first end tags of its own call.
#[test]
fn qwen4_tool_parser_keeps_each_call_in_its_own_block() {
    let tools = tools();
    let next = "<tool_call>\n<function=read>\n<parameter=path>\nc.py\n</parameter>\n</function>\n</tool_call>";
    for (first, want) in [
        ("<tool_call>\n<function=read>\n</function>\n</tool_call>", vec!["{}", r#"{"path": "c.py"}"#]),
        (
            "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter></function></tool_call>",
            vec![r#"{"path": "a"}"#, r#"{"path": "c.py"}"#],
        ),
        // A value on its own lines keeps an end tag inside a line. A value that lacks the line end still ends its call.
        (
            "<tool_call>\n<function=read>\n<parameter=path>\n'</parameter></function></tool_call>'\n</parameter>\n</function>\n</tool_call>",
            vec![r#"{"path": "'</parameter></function></tool_call>'"}"#, r#"{"path": "c.py"}"#],
        ),
        ("<tool_call><function=read><parameter=path>\na</parameter></function></tool_call>", vec![r#"{"path": "\na"}"#, r#"{"path": "c.py"}"#]),
        ("<tool_call>\n<function=read>\n", vec![r#"{"path": "c.py"}"#]),
    ] {
        let text = format!("{first}\n{next}");
        let whole = Qwen4ToolParser::detect_and_parse(&text, &tools).unwrap();
        assert_eq!(whole.calls.iter().map(|c| c.parameters.as_str()).collect::<Vec<_>>(), want, "{first}");
        for (cut, _) in text.char_indices() {
            let mut parser = Qwen4ToolParser::new();
            let mut calls = parser.parse_streaming_increment(&text[..cut], &tools).unwrap().calls;
            calls.extend(parser.parse_streaming_increment(&text[cut..], &tools).unwrap().calls);
            assert_eq!(calls, whole.calls, "{first} at {cut}");
        }
    }
}

/// A call in the value of an argument is data. The standalone parser never returns it in place of the outer call.
#[test]
fn qwen4_tool_parser_never_returns_a_call_from_a_value() {
    let tools = tools();
    let next = "<tool_call>\n<function=read>\n<parameter=path>\nc.py\n</parameter>\n</function>\n</tool_call>";
    let parse = |text: &str| {
        let whole = Qwen4ToolParser::detect_and_parse(text, &tools).unwrap().calls;
        for (cut, _) in text.char_indices() {
            let mut parser = Qwen4ToolParser::new();
            let mut calls = parser.parse_streaming_increment(&text[..cut], &tools).unwrap().calls;
            calls.extend(parser.parse_streaming_increment(&text[cut..], &tools).unwrap().calls);
            calls.extend(parser.finish(&tools).unwrap().calls);
            assert_eq!(calls, whole, "{text} at {cut}");
        }
        whole.into_iter().map(|call| (call.name, call.parameters)).collect::<Vec<_>>()
    };
    let read = |value: &str| ("read".to_string(), pyjson::dumps(&pyjson::loads(&format!(r#"{{"path":{}}}"#, pyjson::dumps(&Value::str(value)))).unwrap()));
    for value in [
        "Write <tool_call><function=ping> as text",
        "Write <tool_call>\n<function=ping> as text",
        "Write <tool_call><function=ping></function></tool_call> as text",
        r#"'{"example":"<tool_call><function=ping>"}'"#,
    ] {
        for (open, close) in [("\n", "\n"), ("", "")] {
            let call = format!("<tool_call>\n<function=read>\n<parameter=path>{open}{value}{close}</parameter>\n</function>\n</tool_call>");
            assert_eq!(parse(&call), [read(value)], "{value}");
            assert_eq!(parse(&format!("{call}\n{next}")), [read(value), read("c.py")], "{value}");
        }
    }
    // A cut value runs into the next call. The boundary is not sure, so neither call comes out.
    for cut in ["", "\n</function>\n</tool_call>"] {
        let cut = format!("<tool_call>\n<function=read>\n<parameter=path>\nold.py{cut}\n");
        assert_eq!(parse(&format!("{cut}{next}")), []);
        assert_eq!(parse(&format!("{cut}{next}\n{next}")), [read("c.py")]);
        assert_eq!(parse(&format!("{cut}<tool_call>\n<function=ping>\n</function>\n</tool_call>")), []);
    }
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 768, ..ProptestConfig::default() })]

    #[test]
    fn tool_output_ignores_the_split(text in model_text(), cuts in prop::collection::vec(0.0f64..1.0, 0..12)) {
        let pieces = split(&text, &cuts);
        for flavor in [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next, Flavor::DeepseekV41] {
            for (stream, armed) in [(false, false), (false, true), (true, false), (true, true)] {
                let one = run_armed(flavor, stream, armed, std::slice::from_ref(&text));
                let many = run_armed(flavor, stream, armed, &pieces);
                prop_assert_eq!(&one.message, &many.message, "{:?} stream {} pieces {:?}", flavor, stream, pieces);
                prop_assert_eq!(&one.reason, &many.reason);
                prop_assert_eq!(&one.invalid, &many.invalid);
                if one.invalid.is_none() {
                    // Valid calls: the content deltas are a prefix of the message content (finish releases the rest),
                    // and each call's argument deltas join to its final arguments.
                    let message = pyjson::loads(&many.message).unwrap();
                    let content = message.get("content").and_then(Value::as_str).unwrap_or("").to_string();
                    prop_assert!(content.starts_with(&many.content), "{:?} / {:?}", many.content, content);
                    prop_assert_eq!(&many.arguments, &final_arguments(&many.message));
                }
            }
        }
    }

    #[test]
    fn qwen4_tool_parser_ignores_the_split(text in model_text(), cuts in prop::collection::vec(0.0f64..1.0, 0..12)) {
        let tools = tools();
        let run = |pieces: &[String]| {
            let mut parser = Qwen4ToolParser::new();
            let mut normal = String::new();
            let mut calls = Vec::new();
            for piece in pieces {
                let r = parser.parse_streaming_increment(piece, &tools).unwrap();
                normal.push_str(&r.normal_text);
                calls.extend(r.calls);
            }
            let r = parser.finish(&tools).unwrap();
            normal.push_str(&r.normal_text);
            calls.extend(r.calls);
            (normal, calls)
        };
        let one = run(std::slice::from_ref(&text));
        let many = run(&split(&text, &cuts));
        prop_assert_eq!(one, many);
    }

    #[test]
    fn think_splitter_ignores_the_split(text in model_text(), cuts in prop::collection::vec(0.0f64..1.0, 0..12),
                                        enabled in any::<bool>()) {
        let run = |pieces: &[String]| {
            let mut s = ThinkSplitter::new(enabled, END, None);
            let (mut r, mut c) = (String::new(), String::new());
            for piece in pieces {
                let (a, b) = s.feed(piece, None);
                r.push_str(&a);
                c.push_str(&b);
            }
            let (a, b) = s.flush();
            r.push_str(&a);
            c.push_str(&b);
            (r, c, s.reasoning.clone(), s.answer.clone())
        };
        let one = run(std::slice::from_ref(&text));
        let many = run(&split(&text, &cuts));
        prop_assert_eq!(&one, &many);
        prop_assert_eq!(&one.0, &one.2);
        prop_assert_eq!(&one.1, &one.3);
    }
}
