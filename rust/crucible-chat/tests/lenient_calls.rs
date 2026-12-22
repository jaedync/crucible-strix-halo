//! Unconstrained tool calls of the tag and DSML families: JSON bodies, prose around calls, and missing end tags.
//! A call that validates stands. The first malformed call ends the calls, and its text is content.
use crucible_chat::pyjson;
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
    if reason == "tool_calls" {
        assert_eq!(streamed, calls, "{flavor:?} {pieces:?}");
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

// ---- Gap 2: prose around calls ----

#[test]
fn prose_around_and_between_calls_stays_content() {
    for flavor in FLAVORS {
        let (one, two) = (call(flavor, "a"), call(flavor, "b"));
        for (text, content) in [
            (format!("Look. {one}\nDone."), "Look. \nDone."),
            (format!("{one}\n\nThen this:\n{two}\n"), if flavor == Flavor::DeepseekV41 { "Then this:" } else { "\n\nThen this:\n" }),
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

proptest! {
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
