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

// ---- Tag spellings that models write in Open WebUI ----

/// The tools of the two reports: an object of labels that can be absent, and a list of edits.
fn labelled_request() -> ToolRequest {
    let labels = r#""__labels__":{"type":"object","properties":{"running":{"type":"string"},"completed":{"type":"string"}}}"#;
    let tools = pyjson::loads(&format!(
        r#"[
      {{"type":"function","function":{{"name":"replace_file_content","parameters":{{"type":"object","properties":{{{labels},
        "path":{{"type":"string"}},"replacements":{{"type":"array","items":{{"type":"object"}}}}}},"required":["path","replacements"]}}}}}},
      {{"type":"function","function":{{"name":"run_command","parameters":{{"type":"object","properties":{{{labels},
        "command":{{"type":"string"}},"limit":{{"type":["integer","null"]}},"note":{{}}}},"required":["command"]}}}}}}]"#
    ))
    .unwrap();
    ToolRequest { tools: tools.as_list().unwrap().to_vec(), ..request() }
}

/// One result for both modes and all splits.
fn run_labelled(flavor: Flavor, request: &ToolRequest, text: &str, upstream: &str) -> Run {
    let whole = run_with(flavor, request, false, &[text], upstream);
    let chars: Vec<&str> = text.split_inclusive(|_| true).collect();
    for (stream, pieces) in [(true, vec![text]), (true, chars.clone()), (false, chars)] {
        let got = run_with(flavor, request, stream, &pieces, upstream);
        assert_eq!((&got.content, &got.calls, &got.invalid), (&whole.content, &whole.calls, &whole.invalid), "{text}");
    }
    whole
}

fn strictly(request: &ToolRequest) -> ToolRequest {
    let text = pyjson::dumps(&Value::List(request.tools.clone())).replace(r#""name": "#, r#""strict": true, "name": "#);
    ToolRequest { tools: pyjson::loads(&text).unwrap().as_list().unwrap().to_vec(), ..request.clone() }
}

/// Qwen 3.8 Flash-Next in Open WebUI: a line end before the ">" of a parameter tag.
#[test]
fn a_line_end_before_the_end_of_an_xml_tag_keeps_the_call() {
    let text = "<tool_call>\n<function=replace_file_content>\n<parameter=__labels__\n>\n\n</parameter>\n<parameter=path>\n/work/build.py\n</parameter>\n<parameter=replacements>\n[{\"target\": \"a\", \"replacement\": \"b\"}]\n</parameter>\n</function>\n</tool_call>";
    let arguments = r#"{"__labels__":"","path":"/work/build.py","replacements":[{"target":"a","replacement":"b"}]}"#;
    let request = labelled_request();
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        let got = run_labelled(flavor, &request, text, "stop");
        assert_eq!(got.calls, [("replace_file_content".to_string(), arguments.to_string())], "{flavor:?}");
        assert_eq!((got.reason.as_str(), got.invalid.as_deref(), got.content.as_str()), ("tool_calls", None, ""));
        // The empty text is no object. It goes to the client as it is, with a note in the log.
        assert_eq!(got.unchecked, ["parameter_json"]);
        for spelling in ["<parameter=__labels__ \r\n >", "<parameter= __labels__\n\n>", "<parameter=\n__labels__>"] {
            let got = run_labelled(flavor, &request, &text.replace("<parameter=__labels__\n>", spelling), "stop");
            assert_eq!(got.calls.len(), 1, "{spelling:?}");
            assert_eq!(got.calls[0].1, arguments, "{spelling:?}");
        }
        let function = text.replace("<function=replace_file_content>", "<function=replace_file_content\n>");
        assert_eq!(run_labelled(flavor, &request, &function, "stop").calls.len(), 1);
        for bad in ["<parameter=\n>", "<parameter=a\nb>", "<parameter=a<b\n>", "<parameter=__labels__\n"] {
            let got = run_labelled(flavor, &request, &text.replace("<parameter=__labels__\n>", bad), "stop");
            assert!(got.calls.is_empty() && got.invalid.is_some(), "{bad:?} {:?}", got.calls);
        }
        // Strict tools and grammars keep the template form.
        for request in [strictly(&request), ToolRequest { constraint: true, ..request.clone() }] {
            for stream in [false, true] {
                assert_eq!(run_with(flavor, &request, stream, &[text], "stop").calls, [], "{flavor:?}");
            }
        }
        let head = &text[..text.find("__labels__\n").unwrap() + "__labels__\n".len()];
        assert_eq!(run_labelled(flavor, &request, head, "length").invalid.as_deref(), Some("incomplete_call"));
    }
}

/// An advertised name with spaces is that name. Only a name that is not advertised loses the white space around it.
#[test]
fn an_exact_name_comes_before_a_trimmed_name() {
    let tools = |names: &[&str]| {
        let properties: Vec<String> = names.iter().map(|name| format!(r#""{name}":{{"type":"string"}}"#)).collect();
        let text = format!(
            r#"[{{"type":"function","function":{{"name":"read","parameters":{{"type":"object","additionalProperties":false,"properties":{{{}}}}}}}}}]"#,
            properties.join(",")
        );
        ToolRequest { tools: pyjson::loads(&text).unwrap().as_list().unwrap().to_vec(), ..request() }
    };
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        for (names, tag, key) in [
            (vec!["path", " path "], " path ", " path "),
            (vec!["path", " path "], "path", "path"),
            (vec!["path", " path "], "path\n", "path"),
            (vec!["path"], " path ", "path"),
        ] {
            let text = format!("<tool_call>\n<function=read>\n<parameter={tag}>\nfile\n</parameter>\n</function>\n</tool_call>");
            let want = [("read".to_string(), format!(r#"{{"{key}":"file"}}"#))];
            let got = run_labelled(flavor, &tools(&names), &text, "stop");
            assert_eq!((got.calls.as_slice(), got.unchecked.len()), (want.as_slice(), 0), "{flavor:?} {tag:?}");
            let strict = run_with(flavor, &strictly(&tools(&names)), true, &[&text], "stop");
            assert_eq!(strict.calls.len(), usize::from(tag == key), "{flavor:?} {tag:?}");
        }
        for name in [" read ", "read ", "\tread", "read\n"] {
            let text = call(flavor, "a").replace("read", name);
            assert_eq!(run(flavor, &text, "stop").calls, [read("a")], "{flavor:?} {name:?}");
            assert_eq!(run_with(flavor, &strict_request(), true, &[&text], "stop").calls, [], "{flavor:?} {name:?}");
        }
    }
}

/// A lone surrogate has no text. The server must not put a replacement character in an argument.
#[test]
fn a_broken_unicode_escape_never_changes_an_argument() {
    let dsml = |value: &str| {
        format!("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\": {value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>")
    };
    let inner = |value: &str| format!(r#"<tool_call>{{"name":"read","arguments":"{{\"path\":\"{value}\"}}"}}</tool_call>"#);
    let object = |value: &str| format!(r#"<tool_call>{{"name":"read","arguments":{{"path":"{value}"}}}}</tool_call>"#);
    for bad in [r"\ud800.txt", r"a\udc00", r"\ud800\ud800"] {
        let mut texts = vec![(Flavor::DeepseekV41, dsml(&format!("\"{bad}\"")))];
        texts.extend(XML.iter().flat_map(|&flavor| [(flavor, inner(bad)), (flavor, object(bad))]));
        for (flavor, text) in texts {
            let got = run(flavor, &text, "stop");
            assert_eq!((got.calls, got.content.as_str()), (vec![], text.as_str()), "{flavor:?}");
            assert_eq!(got.invalid.as_deref(), Some("parameter_json"), "{flavor:?} {text}");
        }
        assert_eq!(spelled_calls(&dsml(&format!("\"{bad}\""))), 0);
    }
    for (good, want) in [(r"\ud83d\ude80.txt", "🚀.txt"), ("\u{fffd}.txt", "\u{fffd}.txt")] {
        assert_eq!(run(Flavor::DeepseekV41, &dsml(&format!("\"{good}\"")), "stop").calls, [read(want)]);
        for flavor in XML {
            assert_eq!(run(flavor, &inner(good), "stop").calls, [read(want)], "{flavor:?}");
        }
    }
}

/// DeepSeek V4.1 in Open WebUI: a colon, or nothing, in place of the string attribute.
#[test]
fn a_dsml_parameter_without_the_string_attribute_keeps_the_call() {
    let call = |parameter: &str| {
        format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run_command\">\n{parameter}</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"command\" string=\"true\">python3 - <<'PY'\nprint(\"ready\")\nPY</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        )
    };
    let command = r#""command":"python3 - <<'PY'\nprint(\"ready\")\nPY""#;
    let request = labelled_request();
    let labels = r#"{"running": "Checking tools", "completed": "Checked tools"}"#;
    let compact = r#"{"running":"Checking tools","completed":"Checked tools"}"#;
    for (key, value, want) in [
        ("__labels__", labels, compact),
        ("limit", "5", "5"),
        ("limit", "null", "null"),
        ("note", "[1, 2]", "[1,2]"),
        ("note", "plain text", r#""plain text""#),
        ("other", "true", "true"),
    ] {
        for tag in ["\": ", "\":", "\" :\t", "\">", "\" >"] {
            let text = call(&format!("<｜DSML｜ parameter name=\"{key}{tag}{value}"));
            let got = run_labelled(Flavor::DeepseekV41, &request, &text, "stop");
            let arguments = format!(r#"{{"{key}":{want},{command}}}"#);
            assert_eq!(got.calls, [("run_command".to_string(), arguments)], "{text}");
            assert_eq!((got.reason.as_str(), got.invalid, got.content.as_str()), ("tool_calls", None, ""), "{text}");
            assert_eq!(got.unchecked, <[&str; 0]>::default(), "{text}");
        }
    }
    // A declared string keeps its text. After a colon, a JSON string is JSON.
    for (tag, value, want) in [
        ("\">", "123", "123"),
        ("\">", r#"{"a": 1}"#, r#"{"a": 1}"#),
        ("\">", r#""ls""#, r#""ls""#),
        ("\": ", "123", "123"),
        ("\": ", "ls \"a\"", "ls \"a\""),
        ("\": ", r#""ls \"a\"""#, "ls \"a\""),
    ] {
        let text = format!(
            "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"run_command\">\n<｜DSML｜ parameter name=\"command{tag}{value}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let got = run_labelled(Flavor::DeepseekV41, &request, &text, "stop");
        let arguments = format!(r#"{{"command":{}}}"#, pyjson::dumps(&Value::str(want)));
        assert_eq!(got.calls, [("run_command".to_string(), arguments)], "{text}");
    }
    let text = call(&format!("<｜DSML｜ parameter name=\"__labels__\": {labels}"));
    for request in [strictly(&request), ToolRequest { constraint: true, ..request.clone() }] {
        for stream in [false, true] {
            assert_eq!(run_with(Flavor::DeepseekV41, &request, stream, &[&text], "stop").calls, []);
        }
    }
    for bad in ["\"= ", "\" string: ", "\" x>", "\";"] {
        let got = run_labelled(Flavor::DeepseekV41, &request, &text.replace("\": ", bad), "stop");
        assert!(got.calls.is_empty() && got.invalid.is_some(), "{bad:?}");
    }
}

/// Each deletion and each insertion of a tag character at each place of a call: the reader gives the values of the call
/// or no call. A value never holds a part of another parameter when one tag is damaged. (An edit that damages the end
/// tag and the next tag leaves plain text between the values, so it has no sure sign of a second parameter.)
#[test]
fn a_damaged_tag_never_joins_two_parameters() {
    let xml = "<tool_call>\n<function=read>\n<parameter=path>\n@@\n</parameter>\n<parameter=offset>\n5\n</parameter>\n</function>\n</tool_call>";
    let compact = xml.replace('\n', "");
    let invoke = "<invoke name=\"read\">\n<parameter name=\"path\">@@</parameter>\n<parameter name=\"offset\">5</parameter>\n</invoke>";
    let glm = "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>@@</arg_value>\n<arg_key>offset</arg_key>\n<arg_value>5</arg_value>\n</tool_call>";
    let dsml = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">@@</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"offset\" string=\"false\">5</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    for (flavor, text) in [
        (Flavor::Checkpoint, xml), (Flavor::Checkpoint, &compact), (Flavor::Checkpoint, invoke), (Flavor::Qwen4, xml),
        (Flavor::Glm5Next, glm), (Flavor::DeepseekV41, dsml),
    ] {
        let chars: Vec<char> = text.chars().collect();
        let mut whole = 0;
        for at in 0..=chars.len() {
            let mut edits: Vec<String> = Vec::new();
            for new in [" ", "\n", "\"", ">", "<", ":", "=", "/"] {
                let mut edited = chars.clone();
                edited.splice(at..at, new.chars());
                edits.push(edited.into_iter().collect());
            }
            for count in 1..=24.min(chars.len() - at) {
                let mut edited = chars.clone();
                edited.drain(at..at + count);
                edits.push(edited.into_iter().collect());
            }
            let next = ["<parameter=offset>", "<parameter name=\"offset\">", "<arg_key>offset</arg_key>", "<｜DSML｜ parameter name=\"offset\" string=\"false\">"];
            let closes = ["</parameter>", "</arg_value>", "</｜DSML｜ parameter>"];
            let one = |text: &str| {
                let after = text.split("@@").nth(1).unwrap_or("").trim_start();
                next.iter().any(|t| text.contains(t)) || closes.iter().any(|t| after.starts_with(t))
            };
            for edited in edits.iter().filter(|edited| edited.contains("@@") && one(edited)) {
                let got = run_with(flavor, &request(), true, &[edited], "stop");
                for (_, arguments) in &got.calls {
                    let value = pyjson::loads(arguments).unwrap();
                    let path = value.as_dict().unwrap().values().find_map(|v| v.as_str().filter(|v| v.contains("@@")));
                    let path = path.unwrap_or_else(|| panic!("{arguments}"));
                    assert!(!["offset", "string=", "arg_", "DSML"].iter().any(|t| path.contains(t)), "{flavor:?} {edited} {path:?}");
                    whole += usize::from(path == "@@");
                }
            }
        }
        assert!(whole > 50, "{flavor:?} {whole}");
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

/// The text of a call up to its parameter value, which the output cut.
fn cut_value(flavor: Flavor, value: &str) -> String {
    let full = call(flavor, value);
    full[..full.find(value).unwrap() + value.len()].to_string()
}

/// A value without its end tag must not take the end tag of the next call or parameter.
#[test]
fn a_cut_value_cannot_end_in_the_next_call() {
    for flavor in FLAVORS {
        let mut joins = vec![call(flavor, "new.py"), format!("{}\n{}", call(flavor, "x"), call(flavor, "new.py"))];
        match flavor {
            Flavor::Glm5Next => joins.extend([
                "<tool_call>ping</tool_call><tool_call>read<arg_key>path</arg_key><arg_value>b</arg_value></tool_call>".into(),
                "<arg_key>offset</arg_key>\n<arg_value>5</arg_value></tool_call>".into(),
            ]),
            Flavor::DeepseekV41 => joins.extend([
                "<｜DSML｜ invoke name=\"read\"><｜DSML｜ parameter name=\"path\" string=\"true\">b</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into(),
                "  <｜DSML｜ parameter name=\"offset\" string=\"false\">5</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>".into(),
            ]),
            _ => joins.extend([
                "<function=read><parameter=path>b</parameter></function></tool_call>".into(),
                "  <parameter=offset>5</parameter></function></tool_call>".into(),
            ]),
        }
        for join in joins {
            let text = format!("{}\n{join}", cut_value(flavor, "old.py"));
            for upstream in ["stop", "length"] {
                let got = run(flavor, &text, upstream);
                assert_eq!((got.calls, got.content.as_str()), (vec![], text.as_str()), "{flavor:?}");
                assert!(
                    matches!(got.invalid.as_deref(), Some("incomplete_call" | "parameter_tag")),
                    "{flavor:?} {text}"
                );
            }
        }
    }
    let invoke = "<invoke name=\"read\">\n<parameter name=\"path\">";
    let text = format!("{invoke}old.py\n{invoke}new.py</parameter>\n</invoke>");
    let got = run(Flavor::Checkpoint, &text, "stop");
    assert_eq!((got.calls, got.invalid.as_deref()), (vec![], Some("incomplete_call")));
    assert_eq!(got.content, text);
    let key = "<tool_call>read<arg_key>pa\n<tool_call>ping<arg_key>path</arg_key><arg_value>b</arg_value></tool_call>";
    assert_eq!(run(Flavor::Glm5Next, key, "stop").calls, []);
}

/// Tags that do not start a call are data, and so are all tags in a JSON value.
#[test]
fn single_tags_in_a_value_stay_data() {
    for flavor in FLAVORS {
        let tags = match flavor {
            Flavor::Glm5Next => ["Use <tool_call>read here", "an <arg_key>path</arg_key> pair", "a\n<arg_value>"],
            Flavor::DeepseekV41 => [
                "a <｜DSML｜ calls>",
                "a <｜DSML｜ invoke name=\"read\"> b",
                "a <｜DSML｜ parameter name=\"path\" string=\"true\">b",
            ],
            _ => ["Use <tool_call><function=read> here", "a <parameter=path> b", "find(\"</parameter\") </param>\n<parameter=other>\nb"],
        };
        for value in tags {
            assert_eq!(run(flavor, &call(flavor, value), "stop").calls, [read(value)], "{flavor:?} {value}");
        }
    }
    let json = r#"{"doc": "<tool_call><function=read><parameter=path>"}"#;
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        let text = format!("<tool_call><function=ping><parameter=x>{json}</parameter></function></tool_call>");
        assert_eq!(run(flavor, &text, "stop").calls.len(), 1, "{flavor:?}");
    }
}

/// The tags of the XML form have no meaning in a GLM value (GLM-5.3 Flash wrote such a value on the GPU host).
#[test]
fn a_quoted_xml_call_in_a_glm_value_is_data() {
    let flavor = Flavor::Glm5Next;
    for quoted in [
        call(Flavor::Checkpoint, "x.txt"),
        "<function=read><parameter=path>".into(),
        "<parameter=path>a</parameter>".into(),
        "a </parameter<parameter=offset>5".into(),
        "<invoke name=\"read\">\n<parameter name=\"path\">x</parameter>\n</invoke>".into(),
        "a <parameter=offset> b".into(),
    ] {
        let value = format!("Example:\n{quoted}\nend");
        let got = run(flavor, &call(flavor, &value), "stop");
        assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![read(&value)], "", None), "{value}");
        // The value still cannot take the end tag of the next call.
        let text = format!("{}\n{}", cut_value(flavor, &value), call(flavor, "new.py"));
        assert_eq!(run(flavor, &text, "stop").calls, [], "{text}");
    }
}

fn invoke(name: &str, parameters: &str) -> String {
    format!("<invoke name=\"{name}\">\n{parameters}</invoke>")
}

const PATH_A: &str = "<parameter name=\"path\">a</parameter>\n";

/// Qwen 4 can write the <invoke> form in place of its own (it did so on the GPU host, with a damaged wrapper tag).
#[test]
fn qwen4_reads_invoke_calls_that_end_the_turn() {
    let one = invoke("read", PATH_A);
    let two = format!("{one}\n{}", invoke("ping", ""));
    for (before, calls, after) in [
        ("", &one, ""),
        ("I read it.\n\nfunction_calls>\n", &one, "\n</function_calls>"),
        ("<function_calls>\n", &two, "\n</function_calls>\n"),
        ("```xml\nx\n```\n", &two, "\n"),
    ] {
        let got = run(Flavor::Qwen4, &format!("{before}{calls}{after}"), "stop");
        let want = if calls == &one { vec![read("a")] } else { vec![read("a"), ping()] };
        assert_eq!((got.calls, got.reason.as_str(), got.invalid), (want, "tool_calls", None), "{before}{calls}");
        let after = if after.trim().is_empty() { "" } else { after };
        assert_eq!(got.content.trim_end(), format!("{before}{after}").trim_end());
    }
}

/// An example, a mention or a faulty block is text, and it does not mark the turn as a failed call.
#[test]
fn other_invoke_text_of_qwen4_stays_text() {
    let one = invoke("read", PATH_A);
    let nested = PATH_A.replace('a', &format!("\n{one}\n"));
    for text in [
        format!("```xml\n{one}\n```"),
        format!("```xml\n{one}"),
        format!("Use {one}"),
        format!("    {one}"),
        format!("{one}\nThis is the form."),
        format!("{one}\n</function_calls> is the end."),
        format!("{one}{}", invoke("other", "")),
        format!("{}\n{one}", invoke("other", "")),
        format!("{one}\n<invoke name=\"read\">\n<parameter name=\"path\">b"),
        invoke("other", PATH_A),
        invoke("other", &nested),
        invoke("read", ""),
        invoke("read", "<parameter name=\"path\">a</parameter><parameter name=\"offset\">x</parameter>"),
        invoke("read", "oops"),
        "<invoke name=\"read\">\n<parameter name=\"path\">a</parameter>".into(),
        "<invoke name=\"read\"> starts a call.".into(),
        // Each block of a group must start a line outside indented code.
        format!("{one}\n\n    {one}"),
        format!("{one}\n\t{one}"),
        format!("{one} {one}"),
        format!("{one}{one}"),
        // A block in an open value is part of that value.
        format!("<invoke name=\"other\"><parameter name=\"doc\">Example:\n{one}"),
        format!("<invoke name=\"read\"><parameter name=\"path\">Example:\n{}", invoke("ping", "")),
        // The first tag that is no call ends the form for the turn.
        format!("Use <invoke name=\"read\"> here.\n{one}"),
        format!("{one}\nis the form.\n{one}"),
        // A code block that a value opens holds the next block.
        format!("{}\n{one}", invoke("read", "<parameter name=\"path\">Example:\n~~~xml\n</parameter>\n")),
        format!("{}\n{one}", invoke("read", "<parameter name=\"path\">\n```\n</parameter>\n")),
    ] {
        let got = run(Flavor::Qwen4, &text, "stop");
        assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![], text.as_str(), None), "{text}");
    }
    assert_eq!(run(Flavor::Qwen4, &one, "length").calls, [], "a cut turn");
    // More blocks than a turn can have are text too, and a call of the template after them stands.
    let ping = format!("{}\n", invoke("ping", ""));
    assert_eq!(run(Flavor::Qwen4, &ping.repeat(128), "stop").calls.len(), 128);
    for count in [129, 200, 300] {
        let got = run(Flavor::Qwen4, &ping.repeat(count), "stop");
        assert_eq!((got.calls.len(), got.invalid), (0, None), "{count}");
        let got = run(Flavor::Qwen4, &format!("{}{}", ping.repeat(count), call(Flavor::Qwen4, "b")), "stop");
        assert_eq!((got.calls, got.invalid), (vec![read("b")], None), "{count}");
    }
    // A call in the form of the template decides the turn.
    let own = call(Flavor::Qwen4, "b");
    assert_eq!(run(Flavor::Qwen4, &format!("{own}\n{one}"), "stop").calls, [read("b")]);
    assert_eq!(run(Flavor::Qwen4, &format!("{one}\n{own}"), "stop").calls, [read("b")]);
}

/// A complete block that is text is one unit: no call form in it counts. A call of the template after it stands.
#[test]
fn the_values_of_refused_invoke_blocks_stay_text() {
    let ping_json = r#"<tool_call>{"name":"ping"}</tool_call>"#;
    let own = call(Flavor::Qwen4, "b");
    let doc = |name: &str, value: &str| invoke(name, &format!("<parameter name=\"path\">{value}</parameter>\n"));
    let nested = doc("other", &format!("\n{}\n{ping_json}\n", invoke("read", PATH_A)));
    for example in [
        doc("other", ping_json),
        doc("other", &own),
        doc("other", "<tool_call>{bad}</tool_call>"),
        doc("other", "a </invoke> <tool_call>{\"name\":\"ping\"}</tool_call>"),
        nested.clone(),
        format!("{}\n{}", invoke("read", PATH_A), doc("other", ping_json)),
        format!("Use {}\n{}", doc("read", ping_json), doc("read", "<tool_call>{bad}</tool_call>")),
        format!("{}\nis the form.", doc("read", ping_json)),
        format!("```xml\n{}\n```", doc("read", ping_json)),
    ] {
        for upstream in ["stop", "length"] {
            let got = run(Flavor::Qwen4, &example, upstream);
            assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![], example.as_str(), None), "{example}");
            let got = run(Flavor::Qwen4, &format!("{example}\n{own}"), upstream);
            assert_eq!((got.calls, got.invalid), (vec![read("b")], None), "{example}");
            assert_eq!(got.content.trim_end(), example);
        }
        let got = run(Flavor::Qwen4, &format!("{own}\n{example}\n{own}"), "stop");
        assert_eq!((got.calls, got.invalid), (vec![read("b"), read("b")], None), "{example}");
    }
    assert_eq!(run(Flavor::Qwen4, &doc("read", ping_json), "length").calls, [], "a cut turn");
    assert_eq!(run(Flavor::Qwen4, &doc("read", ping_json), "stop").calls, [read(ping_json)]);
    // A closed code block in a value does not hold the next block.
    let closed = format!("{}\n{}", doc("read", "\n~~~\nx\n~~~\n"), invoke("ping", ""));
    assert_eq!(run(Flavor::Qwen4, &closed, "stop").calls.len(), 2);
    // A tag without a value is a mention, and so is a block that leaves the form. A call of the template after it stands.
    let left = format!("<invoke name=\"read\">\n<parameter name=\"path\">{ping_json}</parameter>");
    for mention in ["Use <invoke name=\"read\"> here.", "<invoke name=\"read\">", "Use <invoke> here.", &left] {
        assert_eq!(run(Flavor::Qwen4, &format!("{mention}\n{own}"), "stop").calls, [read("b")], "{mention}");
    }
    // A value holds its text also when it has no end tag, or when it quotes parameters and blocks.
    let open = "<invoke name=\"other\">\n<parameter name=\"path\">Example:\n";
    for example in [
        format!("{open}{ping_json}"),
        format!("{open}{own}\n{own}"),
        format!("{open}{}\n{ping_json}", invoke("read", PATH_A)),
        doc("other", &format!("{own}\n{own}")),
        doc("other", &format!("{PATH_A}and {ping_json}")),
    ] {
        for upstream in ["stop", "length"] {
            let got = run(Flavor::Qwen4, &example, upstream);
            assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![], example.as_str(), None), "{example}");
        }
    }
}

/// White space that only Python knows (U+001C to U+001F) separates the parts of a tag, also in a value.
#[test]
fn every_tag_reader_takes_the_same_white_space() {
    let ping_json = r#"<tool_call>{"name":"ping"}</tool_call>"#;
    for space in [" ", "\n", "\u{a0}", "\u{1c}", "\u{1d}", "\u{1e}", "\u{1f}"] {
        let pair = format!("<parameter{space}name=\"path\">a</parameter>");
        assert_eq!(run(Flavor::Qwen4, &invoke("read", &pair), "stop").calls, [read("a")], "{space:?}");
        let block = format!("<invoke{space}name=\"read\">{pair}</invoke>");
        for inner in [&pair, &block] {
            let text = invoke("other", &format!("<parameter name=\"path\">{inner}\n{ping_json}</parameter>"));
            let got = run(Flavor::Qwen4, &text, "stop");
            assert_eq!((got.calls, got.content, got.invalid), (vec![], text, None), "{space:?}");
        }
        // A value without its end tag must not take the end tag of the next parameter.
        let joined = invoke("read", &format!("<parameter name=\"path\">a\n{pair}"));
        assert_eq!(run(Flavor::Checkpoint, &joined, "stop").calls, [], "{space:?}");
        let joined = format!("<tool_call>read<arg_key>path</arg_key><arg_value>a<arg_key>offset</arg_key>{space}<arg_value>1</arg_value></tool_call>");
        assert_eq!(run(Flavor::Glm5Next, &joined, "stop").calls, [], "{space:?}");
    }
}

/// A value can mention single tags. The end tags of its block still end it, and only a call after the block stands.
#[test]
fn single_tags_in_an_invoke_value_do_not_move_its_end() {
    let ping_json = r#"<tool_call>{"name":"ping"}</tool_call>"#;
    let own = call(Flavor::Qwen4, "b");
    for tag in [
        "<parameter=path>",
        "<parameter name=\"path\">",
        "<parameter>",
        "</parameter>",
        "<parameter=path> and <parameter=offset>",
        "<invoke name=\"read\">",
        "</invoke>",
        "a</parameter></invoke>",
        "<tool_call>",
    ] {
        for value in [
            format!("Use {tag} here"),
            format!("Use {tag} here {ping_json}"),
            format!("{ping_json} Use {tag} here"),
            format!("Use {tag} here <tool_call>{{bad}}</tool_call> or {own}"),
        ] {
            let text = invoke("other", &format!("<parameter name=\"path\">{value}</parameter>\n"));
            for upstream in ["stop", "length"] {
                let got = run(Flavor::Qwen4, &text, upstream);
                assert_eq!((got.calls, got.content.as_str(), got.invalid), (vec![], text.as_str(), None), "{text}");
                let got = run(Flavor::Qwen4, &format!("{text}\n{own}"), upstream);
                assert_eq!((got.calls, got.content.trim_end(), got.invalid), (vec![read("b")], text.as_str(), None), "{text}");
            }
        }
    }
}

#[test]
fn qwen4_invoke_calls_need_a_request_that_permits_them() {
    let text = invoke("read", PATH_A);
    let calls = |change: &dyn Fn(&mut ToolRequest)| {
        let mut req = request();
        change(&mut req);
        [false, true].map(|stream| run_with(Flavor::Qwen4, &req, stream, &[&text], "stop").calls.len())
    };
    assert_eq!(calls(&|_| {}), [1, 1]);
    assert_eq!(calls(&|req| req.constraint = true), [0, 0]);
    assert_eq!(calls(&|req| req.tool_choice = Value::str("none")), [0, 0]);
    let strict = r#"[{"type":"function","function":{"name":"read","strict":true,"parameters":{"type":"object",
        "properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}]"#;
    let strict = pyjson::loads(strict).unwrap().as_list().unwrap().to_vec();
    assert_eq!(calls(&|req| req.tools = strict.clone()), [0, 0]);
}

/// The start tag after a call that lacks its end tag can be a mention. Only a call after it ends the first call.
#[test]
fn a_tag_mention_does_not_release_an_unfinished_call() {
    for flavor in XML {
        let heads: &[&str] = match flavor {
            Flavor::Glm5Next => &["<tool_call>ping", r#"<tool_call>{"name":"ping"}"#],
            _ => &[
                "<tool_call><function=ping>",
                "<tool_call><function=ping></function>",
                r#"<tool_call>{"name":"ping"}"#,
            ],
        };
        for head in heads {
            for tail in [
                "<tool_call>",
                "<tool_call> is the tag",
                "\n<tool_call>\nand <tool_call>",
                "<tool_call>{",
                "<tool_call>pi",
            ] {
                let text = format!("{head}{tail}");
                let got = run(flavor, &text, "length");
                assert_eq!((got.calls, got.content.as_str()), (vec![], text.as_str()), "{flavor:?} {text}");
                assert_eq!((got.reason.as_str(), got.invalid.as_deref()), ("length", Some("incomplete_call")));
            }
            // The next call has started. A function without its end tag still waits for the end of the turn.
            let text = format!("{head}{}", cut_value(flavor, "b"));
            let want = if head.ends_with("=ping>") { vec![] } else { vec![ping()] };
            assert_eq!(run(flavor, &text, "length").calls, want, "{flavor:?} {text}");
            let text = format!("{head}{}", call(flavor, "b"));
            assert_eq!(run(flavor, &text, "stop").calls, [ping(), read("b")], "{flavor:?} {text}");
        }
        let text = format!("{}<tool_call> is the tag", heads[0]);
        assert_eq!(run(flavor, &text, "stop").calls, [], "{flavor:?}");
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
    let colon = plan.replace(" string=\"true\">", ": ");
    assert_eq!(find(&request(), &colon).as_deref(), colon.strip_prefix("Plan.\n"));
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

/// The calls of a text that ordinary tokens spell, in the answer and in open reasoning, whole and in small pieces.
fn spelled_calls(text: &str) -> usize {
    let out = ToolOutput::new(Flavor::DeepseekV41, request(), false, false).unwrap();
    let reasoning = usize::from(out.deepseek_block_in_reasoning(text).unwrap().is_some());
    for pieces in [vec![(text, false)], text.split_inclusive(|_| true).map(|t| (t, false)).collect()] {
        for stream in [false, true] {
            let (content, calls, _) = tokens(&pieces, stream, "stop");
            assert_eq!(calls, reasoning, "{text}");
            assert!(calls > 0 || content.trim_start() == text.trim_start(), "{content:?} / {text:?}");
        }
    }
    reasoning
}

const PING: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"ping\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
const VALUE: &str = "<｜DSML｜ parameter name=\"path\" string=\"true\">";

/// A block in a parameter value is data, also when the block around that value is no call.
#[test]
fn a_spelled_block_in_an_open_value_is_no_call() {
    let open = format!("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"read\">\n{VALUE}old.py\n");
    for before in ["", "Example: ", "    ", "- ", "```\n", "Text.\n\n    "] {
        assert_eq!(spelled_calls(&format!("{before}{open}{PING}")), 0, "{before:?}");
    }
    for before in [format!("The tag {VALUE}\n"), format!("<｜DSML｜ calls> has\n{VALUE}a\n")] {
        assert_eq!(spelled_calls(&format!("{before}{PING}")), 0, "{before:?}");
        assert_eq!(spelled_calls(&format!("{before}</｜DSML｜ parameter>\n{PING}")), 1, "{before:?}");
    }
    assert_eq!(spelled_calls(&format!("The tag <｜DSML｜ calls> opens a block.\n{PING}")), 1);
}

/// CommonMark: only a run of the same character, at least as long, with nothing but spaces and tabs after it, closes.
#[test]
fn a_code_block_stays_open_until_its_own_fence() {
    let run = |n: usize| "~".repeat(n);
    for (before, calls) in [
        ("~~~\n~~~\u{a0}\n".to_string(), 0),
        ("~~~\n~~~\u{2003}\n".into(), 0),
        ("~~~\n~~~\u{b}\n".into(), 0),
        (format!("{}\n{}\n", run(257), run(256)), 0),
        (format!("{}\n{}\n", run(5_000), run(4_999)), 0),
        (format!("{}\n{}\n", run(5_000), run(5_000)), 1),
        (format!("~~~\n{}~~~\n", " ".repeat(300)), 0),
        (format!("~~~\n~~~{}x\n", " ".repeat(300)), 0),
        (format!("~~~\n~~~{}\n", " ".repeat(300)), 1),
        ("~~~\r\ncode\r\n~~~\r\n".into(), 1),
        ("~~~\ncode\n~~~ \t\n".into(), 1),
        ("text\r~~~\n".into(), 0),
        ("~~~\ncode\r~~~\r".into(), 0),
    ] {
        assert_eq!(spelled_calls(&format!("{before}{PING}")), calls, "{:?}", &before[..before.len().min(40)]);
    }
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
        (Flavor::Qwen4, ("", "<invoke name=\"read\">\n<parameter name=\"path\">\n", "")),
        (Flavor::Qwen4, ("", "<invoke name=\"ping\">\n</invoke>\n", "")),
        (Flavor::Qwen4, ("<invoke name=\"ping\">\n</invoke>", "\n", "x")),
        (Flavor::Qwen4, ("", "<invoke name=\"read\">\n<parameter name=\"path\">\n", "</parameter></invoke>")),
        (Flavor::Qwen4, ("", "<invoke name=\"read\">\n<parameter name=\"path\">a</parameter></invoke>x", "")),
        (Flavor::Qwen4, ("x <invoke name=\"a\"><parameter name=\"b\">", "</invoke> ", "")),
        (Flavor::Qwen4, ("<invoke> <tool_call>{\"name\":\"ping\"}</tool_call>", "</tool_call> ", "")),
        (Flavor::Qwen4, ("<invoke> <tool_call>{\"name\":\"ping\"}</tool_call>", "<invoke name=\"a\"><parameter name=\"b\">", "")),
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

/// The search for the next start tag must not scan the rest of the text for each kind of tag again.
#[test]
fn repeated_mentions_in_one_piece_take_linear_time() {
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        let start = std::time::Instant::now();
        assert_eq!(run_with(flavor, &request(), true, &[&"<tool_call>x ".repeat(60_000)], "stop").calls, []);
        if flavor == Flavor::Qwen4 {
            for block in [
                "<invoke name=\"a\"> x ",
                "<invoke name=\"a\"><parameter name=\"b\">",
                "<invoke name=\"a\"><parameter name=\"b\"></parameter> x ",
                "<invoke name=\"a\"><parameter name=\"b\"></parameter></invoke> x ",
                "<invoke name=\"a\"><parameter name=\"b\"><invoke name=\"c\"></parameter> x ",
                "<invoke name=\"ping\"></invoke>\n",
                "<invoke> <tool_call>{bad}</tool_call></invoke>",
                "<invoke> <tool_call><function=ping></function></tool_call></invoke>",
            ] {
                assert_eq!(run_with(flavor, &request(), true, &[&block.repeat(30_000)], "stop").calls, [], "{block}");
            }
        }
        assert!(start.elapsed().as_secs() < 6, "{flavor:?} took {:?}", start.elapsed());
    }
}

/// DeepSeek holds newlines until the text after them is known. It must not scan them again for each token.
#[test]
fn held_newlines_take_linear_time() {
    let start = std::time::Instant::now();
    for lead in ["", "a"] {
        let newlines = "\n".repeat(16);
        let pieces: Vec<(&str, bool)> =
            [(lead, false)].into_iter().chain((0..60_000).map(|_| (newlines.as_str(), false))).collect();
        tokens(&pieces, true, "stop");
    }
    assert!(start.elapsed().as_secs() < 6, "took {:?}", start.elapsed());
}

// ---- Properties ----

fn fragments(flavor: Flavor) -> Vec<String> {
    let mut parts: Vec<String> = ["Hello ", "\n", " ", "雪", "🦀", "<", "```", "text."].map(String::from).to_vec();
    parts.extend([call(flavor, "a"), call(flavor, "é </b>"), call(flavor, "x\ny")]);
    if flavor == Flavor::DeepseekV41 {
        let full = call(flavor, "z");
        parts.push(full[..full.len() - "</｜DSML｜ calls>".len()].into());
        parts.push(cut_value(flavor, "w"));
        parts.push(call(flavor, "v").replace(" string=\"true\">", ": "));
        parts.push(call(flavor, "u").replace(" string=\"true\"", ""));
        parts.push("<｜DSML｜ calls>".into());
        parts.push("</｜DSML｜ calls>".into());
        parts.push("<｜DSML｜ invoke name=\"ping\">".into());
    } else {
        parts.push(call(flavor, "z").replace("</tool_call>", ""));
        parts.push(cut_value(flavor, "w"));
        parts.push(call(flavor, "v").replace("path>", "path\n>").replace("read>", "read\n>"));
        parts.push("<tool_call><function=ping>".into());
        parts.push("<tool_call>ping".into());
        parts.push(r#"<tool_call>{"name":"ping"}"#.into());
        parts.push("<parameter=path>b</parameter>".into());
        parts.push("</function>".into());
        parts.push("<tool_call>[".into());
        parts.push(r#"<tool_call>{"function":{"name":"ping"},"arguments":{}}</tool_call>"#.into());
        parts.push(r#"<tool_call>{"name":"read","arguments":{"path":"</tool_call>雪"}}</tool_call>"#.into());
        parts.push(r#"<tool_call>[{"name":"ping"},{"name":"read","arguments":"{\"path\":\"q\"}"}]</tool_call>"#.into());
        parts.push(r#"<tool_call>{"name":"#.into());
        parts.push("<tool_call>".into());
        parts.push("</tool_call>".into());
        parts.push(format!("\n{}", invoke("read", PATH_A)));
        parts.push(format!("\n{}\n</function_calls>", invoke("ping", "")));
        parts.push("\n<invoke name=\"read\">".into());
        // On its own line: in a line, one tag of a given parameter is data in the value before it.
        parts.push(format!("\n{PATH_A}"));
        parts.push("</invoke>".into());
        parts.push("\n```\n".into());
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

/// The value of an <invoke> example: text, call forms (also malformed ones), or more examples.
fn example() -> impl Strategy<Value = String> {
    let leaf = prop::sample::select(vec![
        "text", "\n", "雪", r#"<tool_call>{"name":"ping"}</tool_call>"#, "<tool_call>{bad}</tool_call>", "<tool_call>",
        "<parameter=path>", "Use <parameter name=\"path\"> here", "<parameter\u{1c}name=\"path\">a</parameter>",
        "<tool_call>\n<function=ping>\n</function>\n</tool_call>", "Use <invoke name=\"read\"> here", "\n```\n", "\n~~~\n",
    ])
    .prop_map(String::from);
    leaf.prop_recursive(3, 12, 3, |inner| {
        let names = prop::sample::select(vec!["read", "ping", "other"]);
        (names, prop::collection::vec(inner, 0..3))
            .prop_map(|(name, values)| invoke(name, &format!("<parameter name=\"path\">{}</parameter>\n", values.concat())))
    })
}

proptest! {
    /// The parts are examples of the function "other", which is not available, and calls of the template. Only the calls
    /// of the template count, and all other text stays.
    #[test]
    fn invoke_examples_hide_no_call_and_give_none(
        parts in prop::collection::vec(prop::option::weighted(0.6, example()), 1..5),
        cuts in prop::collection::vec(any::<usize>(), 0..16), length in any::<bool>(),
    ) {
        let (mut text, mut content, mut want) = (String::new(), String::new(), 0);
        for (i, part) in parts.iter().enumerate() {
            let shown = match part {
                Some(value) => format!("\n{}\n", invoke("other", &format!("<parameter name=\"path\">{value}</parameter>\n"))),
                None => format!("word{i}"),
            };
            text.push_str(&shown);
            content.push_str(&shown);
            if part.is_none() {
                text.push_str(&call(Flavor::Qwen4, "b"));
                want += 1;
            }
        }
        text.push_str("end");
        content.push_str("end");
        for pieces in [vec![text.as_str()], cut(&text, &cuts), text.split_inclusive(|_| true).collect()] {
            let got = run_with(Flavor::Qwen4, &request(), true, &pieces, if length { "length" } else { "stop" });
            prop_assert_eq!((got.calls, got.invalid), (vec![read("b"); want], None), "{}", &text);
            prop_assert_eq!(&got.content, &content);
        }
    }

    /// No text in a value can move a call of that value out of it, also with single tags of each kind.
    #[test]
    fn no_call_leaves_the_value_of_an_invoke_example(
        values in prop::collection::vec(prop_oneof![
            example(),
            prop::sample::select(vec!["</parameter>", "</invoke>", " x ", "</parameter></invoke>", "</tool_call>"]).prop_map(String::from),
        ], 0..6),
        name in prop::sample::select(vec!["read", "other"]), cuts in prop::collection::vec(any::<usize>(), 0..16),
    ) {
        let text = format!("Example: {}", invoke(name, &format!("<parameter name=\"path\">{}</parameter>\n", values.concat())));
        for pieces in [vec![text.as_str()], cut(&text, &cuts)] {
            let got = run_with(Flavor::Qwen4, &request(), true, &pieces, "stop");
            prop_assert_eq!((got.calls, got.invalid), (vec![], None), "{}", &text);
            prop_assert_eq!(&got.content, &text);
        }
    }

    /// Ordinary tokens spell the blocks, and some markers are real controls.
    #[test]
    fn spelled_blocks_give_one_result_for_every_split(
        picks in prop::collection::vec((any::<usize>(), prop::bool::weighted(0.2)), 0..8),
        cuts in prop::collection::vec(any::<usize>(), 0..24), length in any::<bool>(),
    ) {
        const MARK: &str = "｜DSML｜";
        let mut pool = fragments(Flavor::DeepseekV41);
        pool.extend(["```xml\n", "\n```\n", "\n~~~\n", "\n    ", "\n- ```\n", "\n", "\r", "\n~~~\u{a0}\n", VALUE].map(String::from));
        pool.push("</｜DSML｜ parameter>".into());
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

    /// The <invoke> rule of Qwen 4, written a second time as a pattern: from the first tag to the end of the turn there
    /// are only complete blocks, and each starts a line with at most three spaces before it.
    #[test]
    fn qwen4_invoke_calls_match_the_rule(
        picks in prop::collection::vec(0usize..14, 0..8), cuts in prop::collection::vec(any::<usize>(), 0..12),
    ) {
        let (a, p, other) = (invoke("read", PATH_A), invoke("ping", ""), invoke("other", ""));
        let pool = [
            &a, &a, &p, &p, "\n", "\n", "\n", "  ", "    ", "\t", "x", "\n</function_calls>", &other,
            "<invoke name=\"read\"><parameter name=\"path\">",
        ];
        let text: String = picks.iter().map(|&pick| pool[pick]).collect();
        let block = format!("(?:{}|{})", regex::escape(&a), regex::escape(&p));
        let rule = format!(r"\A{block}(?:\s*\n {{0,3}}{block})*\s*(?:</function_calls>\s*)?\z");
        let (before, run) = text.split_at(text.find("<invoke").unwrap_or(text.len()));
        let lead = before.rsplit('\n').next().unwrap();
        let is_run = lead.len() <= 3 && lead.trim_matches(' ').is_empty() && regex::Regex::new(&rule).unwrap().is_match(run);
        let want = if is_run { run.matches("<invoke").count() } else { 0 };
        for pieces in [vec![text.as_str()], cut(&text, &cuts), text.split_inclusive(|_| true).collect()] {
            for stream in [false, true] {
                let got = run_with(Flavor::Qwen4, &request(), stream, &pieces, "stop");
                prop_assert_eq!((got.calls.len(), got.invalid), (want, None), "{:?}", &text);
                if want == 0 {
                    prop_assert_eq!(&got.content, &text);
                }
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
            // No value of the pool holds these tags, so a value with one comes from two calls.
            for (_, arguments) in &whole.calls {
                prop_assert!(!["\\n<parameter", "read><parameter", "</arg_key>", "parameter name"].iter().any(|t| arguments.contains(t)), "{arguments}");
            }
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
