//! Unconstrained calls with small faults in their tags: quoted names, white space in end tags and around names, single
//! quotes in DSML attributes. The template form always comes first, and an example in a code block or in a line of prose
//! stays text.
use crucible_chat::pyjson;
use crucible_chat::thinking::ThinkSplitter;
use crucible_chat::tools::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::value::Value;
use proptest::prelude::*;

const FLAVORS: [Flavor; 5] = [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next, Flavor::Hy4, Flavor::DeepseekV41];

/// The examples with a fault that one output can have.
const MAX_EXAMPLES: usize = 128;

const READ: &str = r#"{"path":{"type":"string"},"offset":{"type":"integer"}}"#;

fn request_with(properties: &str, strict: bool) -> ToolRequest {
    let tools = pyjson::loads(&format!(
        r#"[
      {{"type":"function","function":{{"name":"read","strict":{strict},"parameters":{{"type":"object",
        "additionalProperties":false,"properties":{properties}}}}}}},
      {{"type":"function","function":{{"name":"ping","strict":{strict},"parameters":{{"type":"object","properties":{{}}}}}}}}]"#
    ))
    .unwrap();
    ToolRequest {
        tools: tools.as_list().unwrap().to_vec(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    }
}

fn request() -> ToolRequest {
    request_with(READ, false)
}

type Calls = Vec<(String, String)>;

#[derive(Debug, PartialEq, Clone)]
struct Run {
    content: String,
    calls: Calls,
    reason: String,
    invalid: Option<String>,
}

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
    let read = |item: &Value| {
        let text = |k: &str| item.get("function").unwrap().get(k).unwrap().as_str().unwrap().to_string();
        (text("name"), text("arguments"))
    };
    let list = |value: &Value| value.get("tool_calls").and_then(Value::as_list).unwrap_or_default().to_vec();
    let calls: Calls = list(&message).iter().map(read).collect();
    if stream && !req.constraint {
        // Each delta holds a whole call, so a client never gets a part of one.
        let sent: Calls = deltas.iter().flat_map(list).map(|item| read(&item)).collect();
        assert_eq!(sent, calls, "{flavor:?} {pieces:?}");
    }
    Run { content, calls, reason, invalid: out.invalid.clone() }
}

/// One result for both stream modes and for each split.
fn run_as(flavor: Flavor, req: &ToolRequest, text: &str, upstream: &str) -> Run {
    let whole = run_with(flavor, req, false, &[text], upstream);
    let chars: Vec<&str> = text.split_inclusive(|_| true).collect();
    for (stream, pieces) in [(true, vec![text]), (true, chars.clone()), (false, chars)] {
        assert_eq!(run_with(flavor, req, stream, &pieces, upstream), whole, "{flavor:?} {text:?}");
    }
    whole
}

fn run(flavor: Flavor, text: &str, upstream: &str) -> Run {
    run_as(flavor, &request(), text, upstream)
}

fn read(arguments: &str) -> (String, String) {
    ("read".into(), arguments.into())
}

fn both() -> Calls {
    vec![read(r#"{"path":"a","offset":3}"#)]
}

/// A call of read with a path and an offset, in the form of the template.
fn call(flavor: Flavor) -> String {
    match flavor {
        Flavor::Glm5Next => "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a</arg_value>\n<arg_key>offset</arg_key>\n<arg_value>3</arg_value>\n</tool_call>".into(),
        Flavor::Hy4 => format!(
            "{CALLS}{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}a{ARG_VALUE_END}{ARG_KEY}offset{ARG_KEY_END}{ARG_VALUE}3{ARG_VALUE_END}{CALL_END}{CALLS_END}"
        ),
        Flavor::DeepseekV41 => "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read\">\n<｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter>\n<｜DSML｜parameter name=\"offset\" string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>".into(),
        _ => "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=offset>\n3\n</parameter>\n</function>\n</tool_call>".into(),
    }
}

/// The same call with one kind of fault in each text.
fn drifted(flavor: Flavor) -> Vec<String> {
    let full = call(flavor);
    let with = |edits: &[(&str, &str)]| {
        let text = edits.iter().fold(full.clone(), |text, (from, to)| text.replace(from, to));
        assert_ne!(text, full, "{edits:?}");
        text
    };
    match flavor {
        Flavor::Glm5Next => vec![
            with(&[("<arg_key>path<", "<arg_key>\npath\n<")]),
            with(&[("<arg_key>offset<", "<arg_key> offset <")]),
            with(&[("</arg_key>", "</arg_key >")]),
            with(&[("</arg_value>", "</arg_value\n>")]),
            with(&[("3</arg_value>", "3</arg_value >")]),
            with(&[("</tool_call>", "</tool_call >")]),
            with(&[
                ("</arg_key>", "</arg_key\t>"),
                ("</arg_value>", "</arg_value >"),
                ("</tool_call>", "</tool_call\n>"),
            ]),
        ],
        Flavor::Hy4 => vec![
            with(&[("</arg_key:opensource><arg_value", "</arg_key:opensource>\n<arg_value")]),
            with(&[("<arg_key:opensource>path<", "<arg_key:opensource>\npath\n<")]),
            with(&[("offset<", " offset <")]),
            with(&[("</arg_key:opensource>", "</arg_key:opensource >")]),
            with(&[("</arg_value:opensource>", "</arg_value:opensource\n>")]),
            with(&[("</tool_call:opensource>", "</tool_call:opensource >")]),
            with(&[("</tool_calls:opensource>", "</tool_calls:opensource >")]),
        ],
        Flavor::DeepseekV41 => vec![
            with(&[("name=\"read\"", "name='read'")]),
            with(&[("name=\"path\"", "name='path'")]),
            with(&[("\"true\"", "'true'"), ("\"false\"", "'false'")]),
            with(&[("\"true\"", "true"), ("\"false\"", "false")]),
            with(&[("name=\"path\"", "name = \"path\"")]),
            with(&[("</｜DSML｜parameter>", "</｜DSML｜parameter >")]),
            with(&[("3</｜DSML｜parameter>", "3</｜DSML｜parameter\n>")]),
            with(&[("</｜DSML｜invoke>", "</｜DSML｜invoke >")]),
            with(&[("</｜DSML｜tool_calls>", "</｜DSML｜tool_calls >")]),
            with(&[("<｜DSML｜tool_calls>", "<｜DSML｜tool_calls >")]),
            with(&[("｜DSML｜parameter", "｜DSML｜  parameter")]),
        ],
        _ => vec![
            with(&[("<function=read>", "<function=\"read\">")]),
            with(&[("<function=read>", "<function='read'>")]),
            with(&[("<parameter=path>", "<parameter=\"path\">")]),
            with(&[("<parameter=path>", "<parameter='path'>"), ("<parameter=offset>", "<parameter= \"offset\" >")]),
            with(&[("</parameter>", "</parameter >")]),
            with(&[("3\n</parameter>", "3\n</parameter\n>")]),
            with(&[("</function>", "</function >")]),
            with(&[("</tool_call>", "</tool_call >")]),
            with(&[
                ("</function>", "</function\n>"),
                ("</tool_call>", "</tool_call\t>"),
                ("</parameter>", "</parameter >"),
            ]),
        ],
    }
}

#[test]
fn a_fault_in_a_tag_keeps_the_call() {
    for flavor in FLAVORS {
        assert_eq!(run(flavor, &call(flavor), "stop").calls, both(), "{flavor:?}");
        for text in drifted(flavor) {
            for (before, after) in [("", ""), ("Look.\n", ""), ("Look. ", "\n"), ("", "\nDone.")] {
                let got = run(flavor, &format!("{before}{text}{after}"), "stop");
                assert_eq!((got.calls, got.invalid.as_deref()), (both(), None), "{flavor:?} {text}");
                assert_eq!(got.reason, "tool_calls");
                assert_eq!(got.content.trim(), format!("{before}{after}").trim(), "{flavor:?} {text}");
            }
        }
    }
}

/// A complete call goes out before the token limit cuts later text. A call that the limit cuts is text.
#[test]
fn a_cut_call_with_a_fault_is_text() {
    for flavor in FLAVORS {
        for text in drifted(flavor) {
            assert_eq!(run(flavor, &format!("{text}\nMore"), "length").calls, both(), "{flavor:?} {text}");
            for (at, _) in text.char_indices().skip(1) {
                let got = run_with(flavor, &request(), true, &[&text[..at]], "length");
                assert_eq!((got.calls.len(), got.reason.as_str()), (0, "length"), "{flavor:?} {:?}", &text[..at]);
                assert_eq!(got.content, text[..at], "{flavor:?}");
            }
        }
    }
}

#[test]
fn strict_tools_grammars_and_policies_refuse_a_fault() {
    for flavor in FLAVORS {
        for text in drifted(flavor) {
            for stream in [false, true] {
                let strict = run_with(flavor, &request_with(READ, true), stream, &[&text], "stop");
                assert_eq!((strict.calls.len(), strict.content.as_str()), (0, text.as_str()), "{flavor:?} {text}");
                let armed = ToolRequest { constraint: true, ..request() };
                assert_ne!(run_with(flavor, &armed, stream, &[&text], "stop").calls, both(), "{flavor:?} {text}");
                let none = ToolRequest { tool_choice: Value::str("none"), ..request() };
                let none = run_with(flavor, &none, stream, &[&text], "stop");
                assert_eq!((none.calls.len(), none.content.as_str()), (0, text.as_str()), "{flavor:?} {text}");
            }
            // The name of a tool that the request does not have is no reason to read a damaged call.
            let other = text.replace("read", "other");
            let got = run(flavor, &other, "stop");
            assert!(got.calls.iter().all(|(_, arguments)| !arguments.contains('<')), "{flavor:?} {other}");
        }
    }
}

#[test]
fn an_example_with_a_fault_is_text() {
    for flavor in FLAVORS {
        for text in drifted(flavor) {
            for (before, after) in [
                ("```xml\n", "\n```\n"),
                ("~~~\n", "\n~~~"),
                ("Write this:\n\n    ", "\n"),
                ("Write `", "` to read."),
                ("Write \"", "\"."),
                ("Write ", " to read."),
                ("", " is how you read."),
                ("  ", " is how you read.\n"),
                ("> ", "\n"),
            ] {
                let example = format!("{before}{text}{after}");
                let got = run(flavor, &example, "stop");
                assert_eq!((got.calls.len(), got.reason.as_str()), (0, "stop"), "{flavor:?} {example}");
                // The example does not end the calls.
                let got = run(flavor, &format!("{example}\nNow:\n{}", call(flavor)), "stop");
                assert_eq!(got.calls, both(), "{flavor:?} {example}");
            }
        }
    }
}

/// One line of calls has one result: text after the last call makes each damaged call before it an example.
#[test]
fn text_after_the_last_call_of_a_line_decides_for_all_its_calls() {
    for flavor in FLAVORS {
        let text = match flavor {
            Flavor::Glm5Next => "<tool_call>read<arg_key>path</arg_key ><arg_value>a</arg_value></tool_call>".into(),
            Flavor::Hy4 => hy4_block(&hy4_read("a")).replace(CALL_END, "</tool_call:opensource >"),
            Flavor::DeepseekV41 => "<｜DSML｜tool_calls><｜DSML｜invoke name='read'><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>".into(),
            _ => "<tool_call><function=\"read\"><parameter=path>a</parameter></function></tool_call>".to_string(),
        };
        for before in ["", "Write "] {
            for (after, count) in [("", 2), ("\nDone.", 2), (" to read.", 0), (" to read.\n", 0)] {
                let line = format!("{before}{text} {text}{after}");
                let got = run(flavor, &line, "stop");
                assert_eq!((got.calls.len(), got.invalid.as_deref()), (count, None), "{flavor:?} {line}");
                if count == 0 {
                    assert_eq!(got.content, line, "{flavor:?}");
                }
            }
        }
    }
}

/// An advertised name is that name, also with white space or quotes in it.
#[test]
fn an_exact_name_comes_before_a_repaired_name() {
    let names = r#"{"path":{"type":"string"}," path ":{"type":"string"},"\"path\"":{"type":"string"}}"#;
    let only = r#"{"path":{"type":"string"}}"#;
    let text = |flavor, key: &str| match flavor {
        Flavor::Glm5Next => format!("<tool_call>read<arg_key>{key}</arg_key><arg_value>a</arg_value></tool_call>"),
        Flavor::Hy4 => {
            format!("{CALLS}{CALL}read{ARG_KEY}{key}{ARG_KEY_END}{ARG_VALUE}a{ARG_VALUE_END}{CALL_END}{CALLS_END}")
        }
        _ => format!("<tool_call><function=read><parameter={key}>a</parameter></function></tool_call>"),
    };
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Glm5Next, Flavor::Hy4] {
        let keys: &[&str] = if matches!(flavor, Flavor::Glm5Next | Flavor::Hy4) {
            &["path", " path "]
        } else {
            &["path", " path ", "\"path\""]
        };
        for key in keys {
            let want = format!("{{{}:\"a\"}}", pyjson::dumps(&Value::str(*key)));
            let got = run_as(flavor, &request_with(names, false), &text(flavor, key), "stop");
            assert_eq!(got.calls, [read(&want)], "{flavor:?} {key:?}");
            let got = run_as(flavor, &request_with(only, false), &text(flavor, key), "stop");
            assert_eq!(got.calls, [read(r#"{"path":"a"}"#)], "{flavor:?} {key:?}");
        }
        // Two spellings of one name are a duplicate, not a choice.
        let pair = match flavor {
            Flavor::Glm5Next => "<arg_key> path </arg_key><arg_value>b</arg_value></tool_call>".to_string(),
            Flavor::Hy4 => format!("{ARG_KEY} path {ARG_KEY_END}{ARG_VALUE}b{ARG_VALUE_END}{CALL_END}"),
            _ => "<parameter=\"path\">b</parameter></function>".to_string(),
        };
        let end = match flavor {
            Flavor::Glm5Next => "</tool_call>",
            Flavor::Hy4 => CALL_END,
            _ => "</function>",
        };
        let twice = text(flavor, "path").replace(end, &pair);
        let got = run_as(flavor, &request_with(only, false), &twice, "stop");
        assert_eq!((got.calls.len(), got.content.as_str()), (0, twice.as_str()), "{flavor:?}");
    }
}

/// A damaged end tag never joins two parameters or two calls, whatever the names are.
#[test]
fn a_damaged_end_tag_never_joins_two_parameters() {
    let any = r#"{"path":{"type":"string"},"offset":{"type":"integer"}}"#;
    for flavor in FLAVORS {
        let (end, next) = match flavor {
            Flavor::Glm5Next => ("</arg_value>", "<arg_key>"),
            Flavor::Hy4 => (ARG_VALUE_END, ARG_KEY),
            Flavor::DeepseekV41 => ("</｜DSML｜parameter>", "<｜DSML｜"),
            _ => ("</parameter>", "<parameter="),
        };
        for known in [true, false] {
            for gap in ["", " ", "\n"] {
                for space in [" ", "\n", "\t ", ""] {
                    let mut text = call(flavor);
                    let at = text.find(end).unwrap();
                    let after = at + text[at..].find(next).unwrap();
                    text.replace_range(at..after, &format!("{}{space}>{gap}", &end[..end.len() - 1]));
                    if !known {
                        text = text.replace("offset", "other");
                    }
                    let req = request_with(any, false);
                    for got in [run_as(flavor, &req, &text, "stop"), run_as(flavor, &req, &text.repeat(2), "stop")] {
                        for (_, arguments) in &got.calls {
                            let want = both()[0].1.replace("offset", if known { "offset" } else { "other" });
                            assert_eq!(arguments, &want, "{flavor:?} {text}");
                        }
                    }
                }
            }
        }
    }
}

/// A damaged DSML end tag without the "<" of the next tag, with each spelling of the attributes that the reader takes.
#[test]
fn a_dsml_end_tag_that_lost_its_bracket_never_joins_two_parameters() {
    for space in ["", " ", "  "] {
        for attributes in [
            "name=\"offset\" string=\"false\"",
            "name = 'offset' string=false",
            "name= 'offset'  string = 'false'",
            "string=false name='offset'",
            "string = \"false\" name = \"offset\"",
        ] {
            let text = format!("<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜param｜DSML｜{space}parameter {attributes}>3</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>");
            let got = run(Flavor::DeepseekV41, &text, "stop");
            assert_eq!((got.calls.len(), got.content.as_str()), (0, text.as_str()));
            assert_eq!(got.invalid.as_deref(), Some("incomplete_call"), "{text}");
        }
    }
}

/// White space in an end tag is data when more of the value follows it.
#[test]
fn a_spaced_end_tag_in_a_value_is_data() {
    for flavor in FLAVORS {
        let (end, fault) = match flavor {
            Flavor::Glm5Next => ("</arg_value>", ("</tool_call>", "</tool_call >")),
            Flavor::Hy4 => (ARG_VALUE_END, (CALL_END, "</tool_call:opensource >")),
            Flavor::DeepseekV41 => ("</｜DSML｜parameter>", ("</｜DSML｜invoke>", "</｜DSML｜invoke >")),
            _ => ("</parameter>", ("</function>", "</function >")),
        };
        let spaced = format!("{} >", &end[..end.len() - 1]);
        let value = format!("use {spaced} here");
        let text = call(flavor);
        let at = text.find(end).unwrap();
        let start = text[..at].rfind('a').unwrap();
        let text = format!("{}{value}{}", &text[..start], &text[start + 1..]);
        let want = format!(r#"{{"path":{},"offset":3}}"#, pyjson::dumps(&Value::str(value.as_str())));
        for text in [text.clone(), text.replace(fault.0, fault.1)] {
            assert_eq!(run(flavor, &text, "stop").calls, [read(&want)], "{flavor:?} {text}");
        }
    }
}

/// Two end tags after a value: the first can be data or a second copy. The call has no safe reading, so it is text.
#[test]
fn a_repeated_end_tag_never_becomes_a_part_of_the_value() {
    for flavor in FLAVORS {
        let (end, call_end) = match flavor {
            Flavor::Glm5Next => ("</arg_value>", "</tool_call>"),
            Flavor::Hy4 => (ARG_VALUE_END, CALL_END),
            Flavor::DeepseekV41 => ("</｜DSML｜parameter>", "</｜DSML｜invoke>"),
            _ => ("</parameter>", "</function>"),
        };
        let spaced = |tag: &str, space: &str| format!("{}{space}>", &tag[..tag.len() - 1]);
        for (first, gap, second) in [(" ", "", " "), ("\n", "\n", " "), (" ", " ", ""), ("", "", " ")] {
            let tags = format!("{}{gap}{}", spaced(end, first), spaced(end, second));
            let text = call(flavor).replace(end, &tags).replace(call_end, &spaced(call_end, " "));
            let got = run(flavor, &text, "stop");
            assert_eq!((got.calls.len(), got.content.as_str()), (0, text.as_str()), "{flavor:?} {text}");
        }
    }
}

// ---- Hy4: the reader of the other tag families ----

fn hy4_block(calls: &str) -> String {
    format!("{CALLS}{calls}{CALLS_END}")
}

fn hy4_read(path: &str) -> String {
    format!("{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}{path}{ARG_VALUE_END}{CALL_END}")
}

#[test]
fn hy4_prose_around_and_between_blocks_stays_content() {
    let block = |path: &str| format!("{CALLS}{}{CALLS_END}", hy4_read(path));
    let text = format!("One.{}Two.{}\nThree.", block("a"), block("b"));
    let got = run(Flavor::Hy4, &text, "stop");
    assert_eq!(got.calls, [read(r#"{"path":"a"}"#), read(r#"{"path":"b"}"#)]);
    assert_eq!((got.content.as_str(), got.reason.as_str(), got.invalid), ("One.Two.\nThree.", "tool_calls", None));
    // The first malformed block ends the calls. The calls before it stand.
    let bad = format!("{CALLS}{CALL}read{ARG_KEY}path{CALL_END}{CALLS_END}");
    let got = run(Flavor::Hy4, &format!("{}{bad}{}", block("a"), block("b")), "stop");
    assert_eq!((got.calls.len(), got.content, got.reason.as_str()), (1, format!("{bad}{}", block("b")), "tool_calls"));
    assert!(got.invalid.is_some());
    // A mention of the tag is prose.
    let got = run(Flavor::Hy4, &format!("The tag {CALLS} opens a block. {}", block("a")), "stop");
    assert_eq!((got.calls.len(), got.invalid), (1, None));
}

/// A call in the form of the template is a call in each place and for each name, also with end tags in its value.
#[test]
fn a_hy4_template_call_with_end_tags_in_a_value_stays_exact() {
    for value in [format!("a{CALL_END}b"), format!("a{CALL_END}{CALLS_END}b"), CALL_END.to_string()] {
        let want = format!("{{\"path\":{}}}", pyjson::dumps(&Value::str(value.as_str())));
        let block = hy4_block(&hy4_read(&value));
        for (before, after) in [("", ""), ("Look. ", " Done."), ("```\n", "\n```")] {
            let got = run(Flavor::Hy4, &format!("{before}{block}{after}"), "stop");
            assert_eq!((got.calls, got.invalid.as_deref()), (vec![read(&want)], None), "{before}{block}");
        }
        let got = run(Flavor::Hy4, &block.replace("read", "other"), "stop");
        assert_eq!(got.calls, [("other".to_string(), want)], "{block}");
        // The value of a call must not take the end tag of the next call.
        let joined = hy4_block(&format!("{}{}", hy4_read(&value).replace(ARG_VALUE_END, ""), hy4_read("b")));
        assert_eq!(run(Flavor::Hy4, &joined, "stop").calls, [], "{joined}");
    }
}

/// A client must not get a part of a call, and a turn that the model ended has no reason "length".
#[test]
fn hy4_never_streams_a_part_of_a_call() {
    let whole = format!("{CALLS}{}{}{CALLS_END}", hy4_read("a"), hy4_read("b"));
    let bad = [
        format!("{CALLS}{}{CALL}read{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}cut", hy4_read("a")),
        format!("{CALLS}{}junk{CALLS_END}", hy4_read("a")),
    ];
    for text in bad {
        let got = run(Flavor::Hy4, &text, "stop");
        assert_eq!((got.calls.len(), got.reason.as_str(), got.content.as_str()), (0, "stop", text.as_str()));
        assert!(got.invalid.is_some());
    }
    let mut out = ToolOutput::new(Flavor::Hy4, request(), true, false).unwrap();
    for piece in whole[..whole.len() - 1].split_inclusive(|_| true) {
        assert_eq!(out.feed(piece).unwrap(), "");
        assert!(out.take_deltas().is_empty());
    }
    out.feed(">").unwrap();
    assert_eq!(out.take_deltas().len(), 2);
}

/// A complete call can lack its end tags when the model ends its turn, as in the other families.
#[test]
fn hy4_recovers_missing_end_tags_only_at_the_end_of_the_turn() {
    let full = format!("{CALLS}{}{CALLS_END}", hy4_read("a"));
    for lost in [CALLS_END.len(), CALLS_END.len() + CALL_END.len(), CALLS_END.len() / 2] {
        let text = &full[..full.len() - lost];
        assert_eq!(run(Flavor::Hy4, text, "stop").calls, [read(r#"{"path":"a"}"#)], "{text}");
        assert_eq!(run(Flavor::Hy4, text, "length").calls, [], "{text}");
        assert_eq!(run_as(Flavor::Hy4, &request_with(READ, true), text, "stop").calls, [], "{text}");
    }
    let joined = full.replace(ARG_VALUE_END, &format!("{ARG_KEY}offset{ARG_KEY_END}{ARG_VALUE}3{ARG_VALUE_END}"));
    assert_eq!(run(Flavor::Hy4, &joined, "stop").calls, [], "{joined}");
}

// ---- DeepSeek tokens ----

/// Each piece is a token: (text, it is the DSML control).
fn tokens(pieces: &[(&str, bool)], stream: bool, upstream: &str) -> (String, Vec<String>) {
    const CONTROL: u32 = 7;
    let mut out = ToolOutput::new(Flavor::DeepseekV41, request(), stream, false).unwrap();
    let mut think = ThinkSplitter::new(false, "</think>", Some(8));
    for &(text, control) in pieces {
        let (_, answer) = out.deepseek_token(&mut think, text, Some(if control { CONTROL } else { 1 }), CONTROL, false);
        out.feed(&answer).unwrap();
    }
    let (message, _, _) = out.finish(upstream).unwrap();
    let content = message.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default();
    let arguments = calls.iter().map(|c| c.get("function").unwrap().get("arguments").unwrap().as_str().unwrap());
    (content, arguments.map(String::from).collect())
}

/// The engine follows these rules when it selects the sampling of a call (SchedFamilyPolicy in crucible-server): a block
/// ends an open thought, and a real </think> in the arguments is text.
#[test]
fn a_deepseek_call_in_an_open_thought_keeps_a_think_end_in_its_arguments() {
    const CONTROL: u32 = 7;
    const THINK_END: u32 = 8;
    let block = ["<", "｜DSML｜", " calls", ">\n<", "｜DSML｜", " invoke name=\"read\">\n<", "｜DSML｜",
        " parameter name=\"path\" string=\"true\">a", "</think>", "b</", "｜DSML｜", " parameter>\n</", "｜DSML｜",
        " invoke>\n</", "｜DSML｜", " calls>"];
    let mut out = ToolOutput::new(Flavor::DeepseekV41, request(), false, false).unwrap();
    let mut think = ThinkSplitter::new(true, "</think>", Some(THINK_END));
    for piece in ["I read it. "].iter().chain(&block) {
        let id = match *piece {
            "｜DSML｜" => CONTROL,
            "</think>" => THINK_END,
            _ => 1,
        };
        let (_, answer) = out.deepseek_token(&mut think, piece, Some(id), CONTROL, false);
        out.feed(&answer).unwrap();
    }
    assert!(!think.thinking);
    let (message, _, _) = out.finish("stop").unwrap();
    let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default();
    let arguments: Vec<_> = calls.iter().map(|c| c.get("function").unwrap().get("arguments").unwrap()).collect();
    assert_eq!(arguments.len(), 1, "{:?}", out.invalid);
    assert_eq!(arguments[0].as_str(), Some(r#"{"path":"a</think>b"}"#));
}

fn token_run(text: &str, real: bool, upstream: &str) -> (String, Vec<String>) {
    let mut parts = Vec::new();
    for (i, part) in text.split("｜DSML｜").enumerate() {
        if i > 0 {
            parts.push(("｜DSML｜", real));
        }
        parts.extend(part.split_inclusive(|_| true).map(|c| (c, false)));
    }
    let whole = tokens(&parts, false, upstream);
    assert_eq!(tokens(&parts, true, upstream), whole, "{text}");
    whole
}

/// Real control tokens and ordinary tokens that spell the block. The second is a call only if it ends the turn.
#[test]
fn dsml_tokens_with_a_fault_keep_the_call() {
    let want = vec![both()[0].1.clone()];
    for text in drifted(Flavor::DeepseekV41) {
        for real in [false, true] {
            let lead = format!("Look.\n\n{text}");
            assert_eq!(token_run(&lead, real, "stop"), ("Look.".to_string(), want.clone()), "{real} {text}");
            let fenced = format!("```\n{text}\n```");
            assert_eq!(token_run(&fenced, real, "stop").1, Vec::<String>::new(), "{real} {text}");
            let cut = &text[..text.len() - 3];
            assert_eq!(token_run(cut, real, "length").1, Vec::<String>::new(), "{real} {text}");
        }
        assert_eq!(token_run(&format!("{text}\nDone."), false, "stop").1, Vec::<String>::new(), "{text}");
        assert_eq!(token_run(&format!("{text}\nDone."), true, "stop").1, want, "{text}");
    }
    // A broken escape has no text, whatever the quotes are.
    let broken = "<｜DSML｜tool_calls><｜DSML｜invoke name='read'><｜DSML｜parameter name='path': \"\\ud800\"</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
    for real in [false, true] {
        assert_eq!(token_run(broken, real, "stop"), (broken.to_string(), vec![]));
    }
}

#[test]
fn repeated_damaged_tags_take_linear_time() {
    let long = " ".repeat(40);
    for (flavor, head, piece) in [
        (Flavor::Checkpoint, "<tool_call><function=read><parameter=path>", "</parameter >x"),
        (Flavor::Checkpoint, "<tool_call><function=read><parameter=path>", "</parameter"),
        (Flavor::Qwen4, "<tool_call><function=read><parameter=path>", long.as_str()),
        (Flavor::Qwen4, "", "<tool_call><function=\"read\"><parameter='path'>"),
        (Flavor::Qwen4, "", "<tool_call><function=\"ping\"></function ></tool_call >x\n"),
        (Flavor::Glm5Next, "<tool_call>read<arg_key>path</arg_key><arg_value>", "</arg_value >x"),
        (Flavor::Checkpoint, "<tool_call><function=ping>", "<parameter=a>x</parameter>"),
        (Flavor::Glm5Next, "", "<tool_call>ping</tool_call >x\n"),
        (Flavor::Hy4, "<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>", "</arg_value:opensource >x"),
        (Flavor::Hy4, "", "<tool_calls:opensource>x"),
        (Flavor::Hy4, "", "<tool_calls:opensource><tool_call:opensource>ping</tool_call:opensource >x"),
        (Flavor::DeepseekV41, "<｜DSML｜tool_calls><｜DSML｜invoke name='read'><｜DSML｜parameter name='path'>", "</｜DSML｜parameter >x"),
        (Flavor::DeepseekV41, "<｜DSML｜tool_calls>", "<｜DSML｜invoke name='read'>"),
    ] {
        let start = std::time::Instant::now();
        let pieces: Vec<&str> = [head].into_iter().chain(std::iter::repeat_n(piece, 30_000)).collect();
        run_with(flavor, &request(), true, &pieces, "stop");
        run_with(flavor, &request(), true, &[&pieces.concat()], "stop");
        assert!(start.elapsed().as_secs() < 12, "{flavor:?} {piece:?} took {:?}", start.elapsed());
    }
}

/// Examples do not end the calls, so each one gets both readings. An output has a limit of examples, as it has of calls.
#[test]
fn repeated_examples_with_a_fault_take_linear_time() {
    let hy4 = format!("{CALLS}{CALL}ping</tool_call:opensource >{CALLS_END}\n");
    for (flavor, piece, end) in [
        (Flavor::Hy4, hy4.as_str(), ""),
        (Flavor::Checkpoint, "<tool_call><function=read><parameter=path>a</parameter ></function></tool_call>\n", ""),
        (Flavor::Qwen4, "<tool_call><function=read><parameter=\"path\">a</parameter></function></tool_call >\n", "</tool_call>"),
        // Each exact reading goes through all later examples.
        (Flavor::Checkpoint, "<tool_call><function=ping><parameter=a>a</parameter ></function></tool_call ></parameter><parameter=b>\n", "</tool_call>"),
        (Flavor::Glm5Next, "<tool_call>read<arg_key>path</arg_key ><arg_value>a</arg_value></tool_call >\n", "</tool_call>"),
        (Flavor::DeepseekV41, "<｜DSML｜tool_calls><｜DSML｜invoke name='read'><｜DSML｜parameter name='path'>a</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls >\n", ""),
    ] {
        for (head, lead) in [("```xml\n", ""), ("Text:\n\n", "    ")] {
            let piece = format!("{lead}{piece}");
            // Up to the limit, the examples are plain text and a later call counts.
            let few = format!("{head}{}{end}", piece.repeat(MAX_EXAMPLES));
            let got = run_with(flavor, &request(), false, &[&few], "stop");
            assert_eq!((got.calls.len(), got.invalid.as_deref()), (0, None), "{flavor:?} {piece}");
            assert_eq!(got.content, few);
            let start = std::time::Instant::now();
            let pieces: Vec<&str> = [head].into_iter().chain(std::iter::repeat_n(piece.as_str(), 6_000)).chain([end]).collect();
            let whole = pieces.concat();
            for pieces in [pieces, vec![&whole]] {
                let got = run_with(flavor, &request(), true, &pieces, "stop");
                assert_eq!((got.calls.len(), got.reason.as_str()), (0, "stop"), "{flavor:?} {piece}");
                assert_eq!(got.invalid.as_deref(), Some("too_many_calls"), "{flavor:?} {piece}");
                assert_eq!(got.content, whole);
            }
            assert!(start.elapsed().as_secs() < 12, "{flavor:?} {piece:?} took {:?}", start.elapsed());
        }
    }
}

/// Ordinary-token DSML examples stay linear in length across all scan paths (R2-H1, bare open tags, far closes, and
/// respelled tails), and a non-turn-ending respelled example before a later exact block is never executed as a call.
#[test]
fn spelled_dsml_examples_take_linear_time() {
    const CONTROL: u32 = 7;
    let run_spelled = |pieces: &[&str], stream: bool| {
        let mut out = ToolOutput::new(Flavor::DeepseekV41, request(), stream, false).unwrap();
        let mut think = ThinkSplitter::new(false, "</think>", Some(8));
        for piece in pieces {
            let (_, ans) = out.deepseek_token(&mut think, piece, Some(1), CONTROL, false);
            out.feed(&ans).unwrap();
        }
        let (msg, _, reason) = out.finish("stop").unwrap();
        let content = msg.get("content").and_then(Value::as_str).unwrap_or("").to_string();
        let calls = msg.get("tool_calls").and_then(Value::as_list).map_or(0, <[Value]>::len);
        (content, calls, reason, out.invalid)
    };

    let q6 = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter ></｜DSML｜invoke></｜DSML｜tool_calls>x\n";
    let bare = "<｜DSML｜tool_calls>x\n";
    let far_tail = format!("</｜DSML｜parameter>{}foo", "</｜DSML｜invoke><｜DSML｜invoke name=\"read\">".repeat(2_000));
    let bad_respell = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜invoke>BAD</｜DSML｜tool_calls>\n";

    for (label, unit, count, tail, check_stream) in [
        ("q6_spaced_param_close", q6, 4_000usize, "", true),
        ("bare_block_open", bare, 4_000, "", false),
        ("far_exact_param_and_tail", q6, 2_000, far_tail.as_str(), false),
        ("far_respell_value_end_bad", bad_respell, 2_000, "</｜DSML｜parameter>BAD", false),
    ] {
        let whole = format!("{}{tail}", unit.repeat(count));
        let start = std::time::Instant::now();
        let (content, calls, reason, invalid) = run_spelled(&[&whole], false);
        assert_eq!((calls, reason.as_str(), invalid.as_deref()), (0, "stop", None), "{label}");
        assert_eq!(content, whole, "{label}");
        let out = ToolOutput::new(Flavor::DeepseekV41, request(), false, false).unwrap();
        assert_eq!(out.deepseek_block_in_reasoning(&whole).unwrap(), None, "{label} reasoning");
        if check_stream {
            let mut pieces: Vec<&str> = std::iter::repeat_n(unit, count).collect();
            if !tail.is_empty() {
                pieces.push(tail);
            }
            let (sc, scalls, sreason, sinv) = run_spelled(&pieces, true);
            assert_eq!((scalls, sreason.as_str(), sinv.as_deref()), (0, "stop", None), "{label} streamed");
            assert_eq!(sc, whole, "{label} streamed");
        }
        assert!(start.elapsed().as_secs() < 3, "{label} took {:?}", start.elapsed());
    }

    // Many spaced examples followed by a real turn-ending spelled call still emit that call cleanly.
    let ping = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"ping\"></｜DSML｜invoke></｜DSML｜tool_calls>";
    let with_call = format!("{}{ping}", q6.repeat(200));
    let (_, calls, reason, invalid) = run_spelled(&[&with_call], false);
    assert_eq!((calls, reason.as_str(), invalid.as_deref()), (1, "tool_calls", None));
}

#[test]
fn spelled_dsml_example_before_exact_block_is_not_executed() {
    const CONTROL: u32 = 7;
    let example = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"path\" string=\"true\">a</｜DSML｜parameter ></｜DSML｜invoke></｜DSML｜tool_calls> is an example.\n";
    let exact = "<｜DSML｜tool_calls><｜DSML｜invoke name=\"read\"><｜DSML｜parameter name=\"path\" string=\"true\">b</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>";
    let text = format!("{example}{exact}");
    let mut out = ToolOutput::new(Flavor::DeepseekV41, request(), false, false).unwrap();
    let mut think = ThinkSplitter::new(false, "</think>", Some(8));
    let (_, ans) = out.deepseek_token(&mut think, &text, Some(1), CONTROL, false);
    out.feed(&ans).unwrap();
    let (msg, _, _) = out.finish("stop").unwrap();
    let calls = msg.get("tool_calls").and_then(Value::as_list).unwrap_or(&[]);
    for c in calls {
        let args = c.get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
        assert!(!args.contains("\"a\""), "non-turn-ending example must not execute: {calls:?}");
    }
}

fn fragments(flavor: Flavor) -> Vec<String> {
    let mut parts: Vec<String> =
        ["Hello ", "\n", " ", "雪", "<", "```", "\n```\n", "\n    ", "text.", "`", ">"].map(String::from).to_vec();
    parts.push(call(flavor));
    parts.extend(drifted(flavor));
    // Each call without its last tags.
    let open: Vec<String> =
        parts.iter().filter(|p| p.contains("read")).map(|p| p[..p.rfind("</").unwrap()].into()).collect();
    parts.extend(open);
    let tags: &[&str] = match flavor {
        Flavor::Glm5Next => &["<tool_call>", "</tool_call >", "<arg_key>", "</arg_value >", "<tool_call>ping"],
        Flavor::Hy4 => &[CALLS, CALL, "</tool_call:opensource >", ARG_KEY, "</arg_value:opensource >", CALLS_END],
        Flavor::DeepseekV41 => {
            &["<｜DSML｜tool_calls>", "<｜DSML｜invoke name='ping'>", "</｜DSML｜parameter >", "</｜DSML｜tool_calls >"]
        }
        _ => &[
            "<tool_call>",
            "</tool_call >",
            "<function='ping'>",
            "</parameter >",
            "</function >",
            "<parameter='offset'>",
        ],
    };
    parts.extend(tags.iter().map(|tag| tag.to_string()));
    parts
}

fn cut<'a>(text: &'a str, cuts: &[usize]) -> Vec<&'a str> {
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    let mut at: Vec<usize> = cuts.iter().map(|c| bounds[c % bounds.len()]).chain([0, text.len()]).collect();
    at.sort_unstable();
    at.dedup();
    at.windows(2).map(|w| &text[w[0]..w[1]]).collect()
}

proptest! {
    #[test]
    fn faults_give_one_result_for_every_split(
        picks in prop::collection::vec(any::<usize>(), 0..8),
        cuts in prop::collection::vec(any::<usize>(), 0..24),
        length in any::<bool>(),
    ) {
        for flavor in FLAVORS {
            let pool = fragments(flavor);
            let text: String = picks.iter().map(|p| pool[p % pool.len()].as_str()).collect();
            let upstream = if length { "length" } else { "stop" };
            let whole = run_with(flavor, &request(), false, &[&text], upstream);
            prop_assert!(length || whole.reason != "length");
            // No value of the pool holds a start tag, so a value with one comes from two parameters. A damaged end tag
            // with text after it is data.
            for (_, arguments) in &whole.calls {
                prop_assert!(!["<parameter", "<arg_", "<tool_call", "<function", "<｜DSML｜"].iter().any(|tag| arguments.contains(tag)), "{:?} {arguments} {text:?}", flavor);
            }
            for pieces in [cut(&text, &cuts), text.split_inclusive(|_| true).collect()] {
                for stream in [false, true] {
                    prop_assert_eq!(&run_with(flavor, &request(), stream, &pieces, upstream), &whole, "{:?} {:?}", flavor, &text);
                }
            }
        }
    }
}
