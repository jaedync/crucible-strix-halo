//! --tool-call-retry: a malformed call gets one constrained job after the same thought.
use super::drifted_calls::{body, read, Reply};
use super::jobs::{turn, Jobs, Submissions, Turn, PROMPT};
use super::*;
use proptest::prelude::*;

mod codex;

const ARGUMENTS: &str = r#"{"path":"a.py"}"#;
const PATHS: [&str; 3] = [CHAT, RESPONSES_PATH, MESSAGES_PATH];

struct Family {
    name: &'static str,
    open: &'static [&'static str],
    close: &'static str,
    bad: &'static [&'static str],
    good: &'static [&'static str],
}

const FAMILIES: [Family; 5] = [
    Family {
        name: "nemochonk",
        open: &["[THINK]"],
        close: "[/THINK]",
        bad: &["[TOOL_CALLS]", "read", "[ARGS]", r#"{"path": DAMAGED"#, ""],
        good: &["[TOOL_CALLS]", "read", "[ARGS]", r#"{"path":"#, r#""a.py"}"#, ""],
    },
    Family {
        name: "qwen4",
        open: &[],
        close: "</think>",
        bad: &[
            "\n\n",
            "<tool_call>\n<function=read>\n",
            "<parameter=path>\na.py\n</parameter>\nDAMAGED\n",
            "</function>\n</tool_call>",
        ],
        good: &[
            "<tool_call>\n<function=read>\n",
            "<parameter=path>\na.py\n</parameter>\n</function>\n",
            "</tool_call>",
        ],
    },
    Family {
        name: "checkpoint",
        open: &[],
        close: "</think>",
        bad: &["\n\n", "<tool_call>\n<function=read", " DAMAGED\n</tool_call>"],
        good: &[
            "<tool_call>\n<function=read>\n",
            "<parameter=path>\na.py\n</parameter>\n</function>\n",
            "</tool_call>",
        ],
    },
    Family {
        name: "glm5next",
        open: &[],
        close: "</think>",
        bad: &["<tool_call>read", "<arg_key>path</arg_key>", "DAMAGED", "</tool_call>"],
        good: &["<tool_call>read", "<arg_key>path</arg_key><arg_value>a.py", "</arg_value></tool_call>"],
    },
    Family {
        name: "deepseekv41",
        open: &[],
        close: "</think>",
        // The marker is one control token. The reader takes only that token as a marker.
        bad: &[
            "\n\n",
            "<",
            "｜DSML｜",
            "tool_calls>\n<",
            "｜DSML｜",
            "invoke name=\"read\">\n",
            "DAMAGED\n</",
            "｜DSML｜",
            "invoke>\n</",
            "｜DSML｜",
            "tool_calls>",
        ],
        good: &[
            "<",
            "｜DSML｜",
            " calls>\n<",
            "｜DSML｜",
            " invoke name=\"read\">\n<",
            "｜DSML｜",
            " parameter name=\"path\" string=\"true\">a.py</",
            "｜DSML｜",
            " parameter>\n</",
            "｜DSML｜",
            " invoke>\n</",
            "｜DSML｜",
            " calls>",
        ],
    },
];

struct Run {
    reply: Reply,
    reasoning: String,
    usage: Value,
    trace: Trace,
    seen: Vec<super::jobs::Seen>,
}

/// The reasoning deltas that the client joins.
pub(super) fn reasoning(path: &str, stream: bool, trace: &Trace) -> String {
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let first = |v: &Value, key: &str| v.get(key).and_then(Value::as_list).and_then(|l| l.first()).cloned();
    if stream {
        let part = |event: &Value| match path {
            CHAT => {
                first(event, "choices").map_or(String::new(), |c| text(c.get("delta").unwrap(), "reasoning_content"))
            }
            MESSAGES_PATH => event.get("delta").map_or(String::new(), |d| text(d, "thinking")),
            _ if text(event, "type") == "response.reasoning_text.delta" => text(event, "delta"),
            _ => String::new(),
        };
        return trace.events().iter().map(part).collect();
    }
    let whole = json(&trace.writes.concat());
    match path {
        CHAT => text(first(&whole, "choices").unwrap().get("message").unwrap(), "reasoning_content"),
        MESSAGES_PATH => first(&whole, "content").map_or(String::new(), |b| text(&b, "thinking")),
        _ => first(&whole, "output")
            .filter(|i| text(i, "type") == "reasoning")
            .and_then(|i| first(&i, "content"))
            .map_or(String::new(), |c| text(&c, "text")),
    }
}

fn usage(trace: &Trace, stream: bool) -> Value {
    if !stream {
        return json(&trace.writes.concat()).get("usage").unwrap().clone();
    }
    let of = |event: &Value| {
        let usage = event.get("usage").or_else(|| event.get("response")?.get("usage"));
        usage.filter(|usage| !usage.is_null()).cloned()
    };
    trace.events().iter().rev().find_map(of).unwrap()
}

fn options(retry: bool) -> ServiceOptions {
    ServiceOptions { tool_call_retry: retry, thinking_answer_room: Some(0), ..Default::default() }
}

fn send(family: &'static str, path: &str, body: &Value, opt: ServiceOptions, constrained: bool, turns: &[Turn]) -> Run {
    let stream = matches!(body.get("stream"), Some(Value::Bool(true)));
    let seen = Submissions::default();
    let engine = Jobs::new(family, turns, &[], constrained, seen.clone());
    let trace = serve_with(path, body, opt, |_| engine);
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    Run {
        reply: read(path, stream, &trace),
        reasoning: reasoning(path, stream, &trace),
        usage: usage(&trace, stream),
        trace,
        seen,
    }
}

/// A field of the retry in the usage. Chat has it in the token details.
fn retry_field(run: &Run, path: &str, key: &str) -> Option<Value> {
    let holder = if path == CHAT { run.usage.get("completion_tokens_details")? } else { &run.usage };
    holder.get(key).cloned()
}

fn thought(family: &Family, rest: &[&str]) -> Turn {
    turn(&[family.open, &["Plan ", "it."], &[family.close], rest].concat(), "stop")
}

fn end_of_calls(path: &str) -> &'static str {
    match path {
        CHAT => "tool_calls",
        MESSAGES_PATH => "tool_use",
        _ => "completed",
    }
}

#[test]
fn a_retry_replaces_a_malformed_call_in_each_family_api_and_stream_mode() {
    for family in &FAMILIES {
        for (path, stream) in PATHS.iter().flat_map(|path| [(*path, false), (*path, true)]) {
            let note = format!("{} {path} stream={stream}", family.name);
            let turns = [thought(family, family.bad), turn(family.good, "stop")];
            let run = send(family.name, path, &body(path, stream, false), options(true), true, &turns);
            let want = Reply { calls: vec![ARGUMENTS.into()], end: end_of_calls(path).into(), ..Default::default() };
            assert_eq!(run.reply, want, "{note}");
            assert_eq!(run.reasoning, "Plan it.", "{note}");
            assert!(!run.trace.writes.concat().contains("DAMAGED"), "{note}");

            assert_eq!(run.seen.len(), 2, "{note}");
            assert!(requested(&run.seen[0].request).is_none(), "{note}");
            // Blank text after the thought belongs to the kept prompt.
            let blank = family.bad[0].trim().is_empty();
            let kept = format!("{}Plan it.{}{}", family.open.concat(), family.close, if blank { "\n\n" } else { "" });
            let retry = &run.seen[1];
            assert_eq!(retry.text, format!("{PROMPT}{kept}"), "{note}");
            assert!(retry.ids.starts_with(&run.seen[0].ids));
            let kept = retry.ids.len() - run.seen[0].ids.len();
            assert_eq!(retry.request.max_tokens, 4096 - kept as i64, "{note}");
            assert_eq!(retry.request.in_thinking, Some(false), "{note}");
            assert!(!retry.options.contains_key("constraint_from"), "{note}");
            let engine = crate::structured::engine_constraint(&retry.request).unwrap();
            assert!(matches!(engine.get("reasoning"), Some(Value::Int(0))), "{note}");

            let count = |key: &str| match run.usage.get(key) {
                Some(Value::Int(n)) => *n as usize,
                other => panic!("{key} {other:?}"),
            };
            let total = count(if path == CHAT { "completion_tokens" } else { "output_tokens" });
            assert_eq!(total, kept + family.good.len(), "{note}");
            assert!(matches!(retry_field(&run, path, "tool_call_retried"), Some(Value::Bool(true))), "{note}");
            let dropped = family.bad.len() - usize::from(blank);
            assert!(
                matches!(retry_field(&run, path, "tool_call_discarded_tokens"), Some(Value::Int(n)) if n == dropped as i64),
                "{note} {:?}",
                run.usage
            );
            let lines: Vec<_> = run.trace.logs.iter().filter(|l| l.starts_with("crucible_tool_call_retry ")).collect();
            assert_eq!(lines.len(), 1, "{note}");
            assert!(lines[0].contains(r#""rescued": true"#) && !lines[0].contains("DAMAGED"), "{note} {}", lines[0]);
            assert!(!run.trace.logs.iter().any(|l| l.contains("tool_call_fallback")), "{note}");
        }
    }
}

#[test]
fn a_valid_call_and_a_plain_answer_never_build_a_grammar() {
    for family in &FAMILIES {
        for (rest, calls) in [(family.good, 1), (&["Done."][..], 0)] {
            for stream in [false, true] {
                let run =
                    send(family.name, CHAT, &body(CHAT, stream, false), options(true), true, &[thought(family, rest)]);
                assert_eq!((run.reply.calls.len(), run.seen.len()), (calls, 1), "{}", family.name);
                assert!(requested(&run.seen[0].request).is_none());
                assert!(retry_field(&run, CHAT, "tool_call_retried").is_none());
            }
        }
    }
}

fn check_same(family: &'static str, path: &str, body: &Value, constrained: bool, turns: &[Turn], note: &str) {
    let on = send(family, path, body, options(true), constrained, turns);
    let off = send(family, path, body, options(false), constrained, turns);
    assert_eq!((on.seen.len(), off.seen.len()), (1, 1), "{note}");
    assert_eq!((&on.reply, &on.reasoning), (&off.reply, &off.reasoning), "{note}");
    assert_eq!(pyjson::dumps(&on.usage), pyjson::dumps(&off.usage), "{note}");
    assert_eq!(on.trace.writes.len(), off.trace.writes.len(), "{note}");
}

#[test]
fn a_reply_that_a_retry_cannot_replace_stays_the_same() {
    for family in &FAMILIES {
        for (path, stream) in PATHS.iter().flat_map(|path| [(*path, false), (*path, true)]) {
            let plain = body(path, stream, false);
            let bad = thought(family, family.bad);
            let with = |key: &str, value: &str| {
                let mut body = plain.clone();
                if let Value::Dict(d) = &mut body {
                    d.insert(key.into(), json(value));
                }
                body
            };
            let check = |body: &Value, constrained: bool, turn: &Turn, note: &str| {
                check_same(
                    family.name,
                    path,
                    body,
                    constrained,
                    std::slice::from_ref(turn),
                    &format!("{} {path} {stream} {note}", family.name),
                );
            };
            check(&plain, false, &bad, "no structured output");
            // The native parser retains blanks across a retry. The tag readers can already have released them.
            let blank = if family.name == "nemochonk" { " \nNote" } else { " \n" };
            for text in ["Let me look: ", "[1] <b>Look</b>: ", blank] {
                let prose = [&[text], family.bad].concat();
                check(&plain, true, &thought(family, &prose), "answer text went out");
            }
            let both = [family.good, family.bad].concat();
            check(&plain, true, &thought(family, &both), "a valid call stands");
            let Turn::Reply(pieces, _) = &bad else { unreachable!() };
            check(&plain, true, &Turn::Reply(pieces.clone(), "length"), "token limit");
            let limit = if path == RESPONSES_PATH { "max_output_tokens" } else { "max_tokens" };
            check(&with(limit, "60"), true, &bad, "no room");
            if path == CHAT {
                check(&with("return_token_ids", "true"), true, &bad, "token IDs went out");
                check(&with("stop", r#"["DAMAGED"]"#), true, &bad, "stop string");
                check(&with("tool_choice", r#""none""#), true, &bad, "no calls allowed");
                check(&with("tools", "[]"), true, &bad, "no tools");
            }
        }
    }
    let inkling = "<|message_model|><|content_invoke_tool_json|>{bad<|end_message|><|content_model_end_sampling|>";
    for stream in [false, true] {
        check_same("inkling2", CHAT, &body(CHAT, stream, false), true, &[turn(&[inkling], "stop")], "no call grammar");
    }
}

/// The reader looks at a long open call only near an end tag. One token can then complete call 1 and fail call 2.
#[test]
fn a_valid_call_that_ends_with_the_failure_of_the_next_call_still_goes_out() {
    let mut pieces = vec!["</think>", "<tool_call>", "\n<function=write", "_file>\n<parameter=content", ">\n"];
    pieces.extend(["word "; 60]);
    pieces.extend([
        "\n",
        "</",
        "parameter",
        ">",
        "\n",
        "</",
        "function",
        ">",
        "\n",
        "<tool_call>",
        "\n",
        "<",
        "function",
    ]);
    pieces.extend(["=read", "_file", ">", "\n", "<", "parameter", "=path", ">", "\n", "a.py", "\n", "</", "parameter"]);
    pieces.extend([">", "\n", "DAMAGED", "\n", "</", "function", ">", "\n", "</tool_call>"]);
    let tool = |name: &str, key: &str| {
        format!(
            r#"{{"type":"function","function":{{"name":"{name}","parameters":{{"type":"object","properties":{{"{key}":{{"type":"string"}}}},"required":["{key}"]}}}}}}"#
        )
    };
    let tools = [tool("write_file", "content"), tool("read_file", "path")].join(",");
    for (family, stream) in [("qwen4", false), ("qwen4", true), ("checkpoint", false), ("checkpoint", true)] {
        let request = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":4096,"enable_thinking":true,"stream":{stream},
                "stream_options":{},"tools":[{tools}]}}"#,
            if stream { r#"{"include_usage":true}"# } else { "null" }
        ));
        let note = format!("{family} stream={stream}");
        let run = send(family, CHAT, &request, options(true), true, &[turn(&pieces, "stop")]);
        assert_eq!((run.seen.len(), run.reply.calls.len()), (1, 1), "{note}: {:?}", run.reply);
        check_same(family, CHAT, &request, true, &[turn(&pieces, "stop")], &note);
    }
}

/// Prose can start with the same character as a call. It stands, also when a filter or the reader held it.
#[test]
fn prose_that_looks_like_a_tag_before_a_malformed_call_stands() {
    let stop = |path: &str, stream: bool| {
        let mut request = body(path, stream, false);
        if let Value::Dict(d) = &mut request {
            d.insert("stop".into(), json(r#"["[END]"]"#));
        }
        request
    };
    let call = |path: &str, tail: &str| {
        format!(
            "<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource>\
             <arg_value:opensource>{path}</arg_value:opensource>{tail}</tool_calls:opensource>"
        )
    };
    // The drifted end tag in the middle of a line makes the first block an example.
    let example = call(&"word ".repeat(60), "</tool_call:opensource >");
    let failed = call("a.py", "DAMAGED</tool_call:opensource>");
    let (failed, end) = failed.split_at(failed.len() - "</tool_calls:opensource>".len());
    let open = example.trim_end_matches("</tool_calls:opensource>");
    let hy4 = ["</think:opensource>", open, "</tool_calls:opensource>", " is an example.\n", failed, end];
    for stream in [false, true] {
        let mut bad = vec!["[EN"];
        bad.extend(FAMILIES[0].bad);
        for pieces in [bad.clone(), [&["[THINK]", "Plan it.", "[/THINK]"], &bad[..]].concat()] {
            check_same("nemochonk", CHAT, &stop(CHAT, stream), true, &[turn(&pieces, "stop")], "held stop prefix");
        }
        for path in PATHS {
            let run = send("hy4", path, &body(path, stream, false), options(true), true, &[turn(&hy4, "stop")]);
            assert!(run.reply.fallback && run.reply.text.contains("is an example."), "{:?}", run.reply);
            check_same("hy4", path, &body(path, stream, false), true, &[turn(&hy4, "stop")], "example");
        }
    }
}

/// The stop string cuts the text of the failed group, so its length no longer tells where the prose ends.
#[test]
fn a_stop_string_inside_a_failed_group_keeps_the_text_before_it() {
    let pieces = ["éééé", "[TOOL_CALLS]", "read", "[ARGS]", "{DAMAGED", ""];
    for stream in [false, true] {
        let mut request = body(CHAT, stream, false);
        if let Value::Dict(d) = &mut request {
            d.insert("stop".into(), json(r#"["D"]"#));
        }
        check_same("nemochonk", CHAT, &request, true, &[turn(&pieces, "stop")], "stop in the group");
    }
}

/// A model that stops inside the start tag wrote no prose.
#[test]
fn a_cut_start_tag_is_a_failed_call() {
    for (tail, jobs) in [("<tool", 2), ("See <tool", 1)] {
        for stream in [false, true] {
            let turns = [turn(&["Plan.", "</think>", tail], "stop"), turn(FAMILIES[1].good, "stop")];
            let run = send("qwen4", CHAT, &body(CHAT, stream, false), options(true), true, &turns);
            assert_eq!((run.seen.len(), run.reply.calls.len()), (jobs, jobs - 1), "{tail}: {:?}", run.reply);
        }
    }
}

/// With a grammar for the first request, the header of a call goes out before the call can fail.
#[test]
fn a_call_whose_header_went_out_stands() {
    let mut request = body(CHAT, true, false);
    if let Value::Dict(d) = &mut request {
        d.insert("tool_choice".into(), Value::str("required"));
    }
    let bad = thought(&FAMILIES[1], FAMILIES[1].bad);
    check_same("qwen4", CHAT, &request, true, &[bad], "the header went out");
}

/// The end token that the server adds to a thought is not a token of the model.
#[test]
fn the_discarded_tokens_of_a_call_in_a_nano_thought_are_all_counted() {
    let failed = ["[TOOL_CALLS]", "read", "[ARGS]", r#"{"path": DAMAGED"#, ""];
    for (failed, discarded) in [(&failed[..], 5), (&failed[..1], 1)] {
        for stream in [false, true] {
            let turns = [turn(&[&["[THINK]", "Plan it."], failed].concat(), "stop"), turn(FAMILIES[0].good, "stop")];
            let run = send("nemochonk", CHAT, &body(CHAT, stream, false), options(true), true, &turns);
            assert_eq!(run.reply.calls, [ARGUMENTS]);
            let count = retry_field(&run, CHAT, "tool_call_discarded_tokens");
            assert!(matches!(count, Some(Value::Int(n)) if n == discarded), "{count:?} {discarded}");
        }
    }
}

#[test]
fn a_retry_that_fails_gives_the_first_reply_and_ends_there() {
    for family in &FAMILIES {
        let texts = |pieces: &[&str]| pieces.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        let retries = [
            thought(family, &[]),
            turn(family.bad, "stop"),
            turn(&family.good[..1], "length"),
            turn(&["No call."], "stop"),
            turn(&[], "stop"),
            Turn::Refused(503),
            Turn::Refused(400),
            Turn::Broken(texts(&family.good[..1])),
            Turn::Broken(vec![]),
        ];
        for (index, retry) in retries.into_iter().enumerate() {
            for (path, stream) in PATHS.iter().flat_map(|path| [(*path, false), (*path, true)]) {
                let note = format!("{} {path} stream={stream} retry {index}", family.name);
                let request = body(path, stream, false);
                let bad = thought(family, family.bad);
                let run = send(family.name, path, &request, options(true), true, &[bad.clone(), retry.clone()]);
                let off = send(family.name, path, &request, options(false), true, &[bad]);
                assert_eq!(run.seen.len(), 2, "{note}");
                assert_eq!((&run.reply, &run.reasoning), (&off.reply, &off.reasoning), "{note}");
                assert!(run.reply.fallback && run.reply.text.contains("DAMAGED"), "{note}");
                assert!(matches!(retry_field(&run, path, "tool_call_retried"), Some(Value::Bool(true))), "{note}");
                let key = if path == CHAT { "completion_tokens" } else { "output_tokens" };
                assert_eq!(format!("{:?}", run.usage.get(key)), format!("{:?}", off.usage.get(key)), "{note}");
            }
        }
    }
}

#[test]
fn a_failed_nano_call_inside_the_thought_closes_it_before_the_retry() {
    let family = &FAMILIES[0];
    for stream in [false, true] {
        let first = turn(&[&["[THINK]", "Plan it."], family.bad].concat(), "stop");
        let turns = [first, turn(family.good, "stop")];
        let run = send(family.name, CHAT, &body(CHAT, stream, false), options(true), true, &turns);
        assert_eq!((run.reply.calls, run.reasoning.as_str()), (vec![ARGUMENTS.to_string()], "Plan it."));
        assert_eq!(run.seen[1].text, format!("{PROMPT}[THINK]Plan it.[/THINK]"));
    }
}

#[test]
fn a_retry_without_a_thought_starts_at_the_prompt() {
    for family in &FAMILIES {
        let mut request = body(CHAT, true, false);
        if let Value::Dict(d) = &mut request {
            d.insert("enable_thinking".into(), Value::Bool(false));
        }
        // GLM opens its thought at each effort.
        let bad: Vec<&str> = family.bad.iter().copied().filter(|p| !p.trim().is_empty() || p.is_empty()).collect();
        let glm = family.name == "glm5next";
        let first = if glm { thought(family, &bad) } else { turn(&bad, "stop") };
        let run = send(family.name, CHAT, &request, options(true), true, &[first, turn(family.good, "stop")]);
        assert_eq!(run.reply.calls, [ARGUMENTS], "{}", family.name);
        let kept = if glm { "Plan it.</think>" } else { "" };
        assert_eq!(run.seen[1].text, format!("{PROMPT}{kept}"), "{}", family.name);
    }
}

#[test]
fn the_one_call_limit_reaches_the_retry() {
    let mut request = body(CHAT, false, false);
    if let Value::Dict(d) = &mut request {
        d.insert("parallel_tool_calls".into(), Value::Bool(false));
    }
    for family in &FAMILIES {
        let turns = [thought(family, family.bad), turn(family.good, "stop")];
        let run = send(family.name, CHAT, &request, options(true), true, &turns);
        assert_eq!(run.reply.calls, [ARGUMENTS]);
        let form = Some(family.name).filter(|name| !matches!(*name, "qwen4" | "checkpoint"));
        let first = &run.seen[0].request;
        let forced =
            |parallel| crate::structured::retry::forced_call(&first.tools, &Value::str("auto"), parallel, form);
        let sent = pyjson::dumps(run.seen[1].request.constraint.as_ref().unwrap());
        assert_eq!(sent, pyjson::dumps(&forced(false).unwrap()));
        assert_ne!(sent, pyjson::dumps(&forced(true).unwrap()));
    }
}

/// A Responses tool without strict gets strict only when its schema has a grammar. Such a reply can still be retried.
#[test]
fn an_unsupported_schema_never_fails_the_request() {
    for family in &FAMILIES {
        for stream in [false, true] {
            let request = json(&format!(
                r#"{{"model":"crucible","stream":{stream},"max_output_tokens":4096,"reasoning":{{"effort":"high"}},"input":"Read","tools":[{{"type":"function","name":"read","parameters":{{"type":"object","properties":{{"path":{{"type":"string","not":{{"const":"x"}}}}}},"required":["path"]}}}}]}}"#
            ));
            let turns = [thought(family, family.bad), turn(family.good, "stop")];
            let run = send(family.name, RESPONSES_PATH, &request, options(true), true, &turns);
            assert_eq!(run.reply.calls, [ARGUMENTS], "{}", family.name);
            assert_eq!(run.seen.len(), 2);
        }
    }
}

/// The end-of-turn guard keeps the token of an open call and goes on. The retry then replaces the complete failed call.
#[test]
fn a_retry_follows_the_end_of_turn_guard() {
    for stream in [false, true] {
        let turns = [
            turn(
                &["Plan ", "it.", "</think>", "<tool_call>\n<function=read>\n<parameter=path>\n", "DAMAGED", EOS],
                "stop",
            ),
            turn(&[EOS], "stop"),
            turn(&[FAMILIES[1].good, &[EOS]].concat(), "stop"),
        ];
        let run = send("qwen4", CHAT, &body(CHAT, stream, false), options(true), true, &turns);
        assert_eq!((run.reply.calls, run.reasoning.as_str()), (vec![ARGUMENTS.to_string()], "Plan it."));
        assert_eq!(run.seen.len(), 3);
        assert_eq!(run.seen[2].text, format!("{PROMPT}Plan it.</think>"));
    }
}

const WORDS: [&str; 6] = ["one1 ", "two2 ", "three3 ", "four4 ", "five5 ", "six6 "];

proptest! {
    #![proptest_config(ProptestConfig { cases: 400, ..Default::default() })]

    /// The think close, the end-of-turn guard, the bounded job and the retry can each start a job. In each order the
    /// reply is complete, both stream modes agree, no token is counted twice and one retry is the maximum.
    #[test]
    fn the_retry_keeps_the_reply_whole_in_each_order_of_continuations(
        nano in any::<bool>(),
        words in 0usize..6,
        thought_ends in any::<bool>(),
        guard in 0usize..3,
        prose in any::<bool>(),
        call in 0usize..3,
        room in prop::sample::select(vec![0i64, 1, 3, 90, 100]),
        max_tokens in prop::sample::select(vec![6i64, 20, 70, 96, 100, 110]),
        bounds in any::<bool>(),
        retry in 0usize..5,
        path in prop::sample::select(PATHS.to_vec()),
    ) {
        let family = &FAMILIES[usize::from(!nano)];
        let end = if nano { "" } else { EOS };
        let mut turns = vec![];
        let mut pieces: Vec<&str> = family.open.to_vec();
        for (word, piece) in WORDS.iter().take(words).enumerate() {
            pieces.push(piece);
            if !nano && word < guard {
                pieces.push(EOS);
                turns.push(turn(&std::mem::take(&mut pieces), "stop"));
            }
        }
        if thought_ends {
            pieces.push(family.close);
        }
        if prose {
            pieces.push("Prose ");
        }
        pieces.extend(match call { 0 => &[][..], 1 => family.bad, _ => family.good });
        if pieces.last() != Some(&end) {
            pieces.push(end);
        }
        turns.push(turn(&pieces, "stop"));
        // What each later job gives. The guard alone can start 20 jobs.
        let retried = match retry {
            0 => turn(&[family.good, &[end]].concat(), "stop"),
            1 => turn(family.bad, "stop"),
            2 => Turn::Refused(503),
            3 => Turn::Broken(vec![family.good[0].into()]),
            _ => turn(&family.good[..1], "length"),
        };
        turns.extend(std::iter::repeat_n(retried, 30));

        let mut runs = [false, true].map(|stream| {
            let mut request = body(path, stream, false);
            if let Value::Dict(d) = &mut request {
                let limit = if path == RESPONSES_PATH { "max_output_tokens" } else { "max_tokens" };
                d.insert(limit.into(), Value::Int(max_tokens));
            }
            let opt = ServiceOptions { tool_call_retry: true, thinking_answer_room: Some(room), ..Default::default() };
            let seen = Submissions::default();
            let mut engine = Jobs::new(family.name, &turns, &["Time is up.", family.close], true, seen.clone());
            engine.bounds = bounds;
            let trace = serve_with(path, &request, opt, |_| engine);
            let seen = std::mem::take(&mut *seen.lock().unwrap());
            (trace, seen)
        });
        // A refused close or guard job is an error of the request with and without the retry.
        let failed = |trace: &Trace| {
            let all = trace.writes.concat();
            let marks = [r#""error": {"#, r#""type": "error""#, "response.failed"];
            trace.status != [200] || marks.iter().any(|mark| all.contains(mark))
        };
        prop_assert_eq!(failed(&runs[0].0), failed(&runs[1].0));
        for (_, seen) in &runs {
            let constrained: Vec<_> = seen.iter().filter(|s| requested(&s.request).is_some()).collect();
            prop_assert!(constrained.len() <= 1);
            prop_assert!(seen.iter().all(|s| s.ids.len() as i64 - 1 + s.request.max_tokens <= max_tokens));
            if let Some(retry) = constrained.first() {
                prop_assert!(std::ptr::eq(*retry, seen.last().unwrap()), "the retry is the last job");
                prop_assert!(retry.request.max_tokens >= RETRY_ROOM_FLOOR);
                let kept = retry.text.trim_end();
                prop_assert!(kept == PROMPT || kept.ends_with(family.close), "{kept}");
            }
        }
        if failed(&runs[0].0) {
            return Ok(());
        }
        let retried = |seen: &[super::jobs::Seen]| seen.iter().any(|s| requested(&s.request).is_some());
        prop_assert_eq!(retried(&runs[0].1), retried(&runs[1].1));
        let replies = [false, true].map(|stream| {
            let trace = &runs[usize::from(stream)].0;
            // Only a whole Qwen reply trims its reasoning.
            (read(path, stream, trace), reasoning(path, stream, trace).trim().to_string(), usage(trace, stream))
        });
        prop_assert_eq!(&replies[0].0, &replies[1].0);
        prop_assert_eq!(&replies[0].1, &replies[1].1);
        prop_assert_eq!(pyjson::dumps(&replies[0].2), pyjson::dumps(&replies[1].2));
        let (reply, thought, usage) = &replies[1];
        let total = usage.get(if path == CHAT { "completion_tokens" } else { "output_tokens" });
        prop_assert!(matches!(total, Some(Value::Int(n)) if *n <= max_tokens), "{:?}", usage);
        for word in WORDS.map(str::trim).into_iter().chain(["Time is up."]) {
            prop_assert!(thought.matches(word).count() <= 1, "{thought}");
        }
        prop_assert!(reply.calls.len() <= 1);
        prop_assert!(!(reply.fallback && reply.calls.len() == 1), "{:?}", reply);
        if retried(&runs[1].1) {
            // One clean result: the calls of the retry, or the first text with its fallback flag.
            prop_assert_eq!(reply.fallback, !reply.calls.is_empty() as usize == 0);
            prop_assert_eq!(reply.text.contains("DAMAGED"), reply.fallback);
            prop_assert_eq!(reply.calls.is_empty(), retry != 0);
        }
        runs[0].1.clear();
    }
}
