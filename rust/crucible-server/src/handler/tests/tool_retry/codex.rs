//! Replay the shape of #392, with synthetic commands. Never execute a prefix of a failed group.
use super::*;
use crucible_chat::nemochonk::{prompt, render, Segment, ARGS, TOOL_CALLS};

const GOOD: &str = r#"{"cmd":"echo ok","prefix_rule":["echo"]}"#;
const BAD: &str = r#"{"cmd":"echo bad","prefix_rule":["echo"]"}"#;
const PATCH: &str = r#"{"patch":"*** Begin Patch\n+\t\"水\" = \\x{]} [ARGS] [TOOL_CALLS]\n*** End Patch"}"#;

fn request(path: &str, stream: bool) -> Value {
    let tool = |name| {
        let function = dict! {"name" => name, "parameters" => dict! {"type" => "object"}, "strict" => false};
        let mut tool = dict! {"type" => "function"};
        if path == CHAT {
            tool.insert("function".into(), Value::Dict(function));
        } else {
            tool.extend(function);
        }
        Value::Dict(tool)
    };
    let Value::Dict(mut fields) = body(path, stream, false) else { unreachable!() };
    fields.insert("tools".into(), Value::List(vec![tool("exec_command"), tool("apply_patch")]));
    Value::Dict(fields)
}

fn batch(last: &str) -> [&str; 12] {
    [
        "[TOOL_CALLS]",
        "exec_command",
        "[ARGS]",
        GOOD,
        "[TOOL_CALLS]",
        "apply_patch",
        "[ARGS]",
        PATCH,
        "[TOOL_CALLS]",
        "exec_command",
        "[ARGS]",
        last,
    ]
}

#[test]
fn malformed_group_retries_after_a_blank_line_without_releasing_the_prefix() {
    for path in [CHAT, RESPONSES_PATH] {
        for stream in [false, true] {
            let request = request(path, stream);
            let pieces = [&["\n", " \t"][..], &batch(BAD), &[""]].concat();
            let first = thought(&FAMILIES[0], &pieces);
            let failed = send("nemochonk", path, &request, options(false), true, std::slice::from_ref(&first));
            assert_eq!(failed.reply.text, pieces.concat());
            assert!(failed.reply.calls.is_empty() && failed.reply.fallback);
            assert_eq!(failed.usage.get("tool_call_invalid").and_then(Value::as_str), Some("invalid_json"));
            let retry = turn(&[&batch(GOOD)[..], &[""]].concat(), "stop");
            let run = send("nemochonk", path, &request, options(true), true, &[first, retry]);
            assert_eq!(run.seen.len(), 2, "{path} stream={stream}: {:?}", run.reply);
            assert_eq!(run.seen[1].text, format!("{PROMPT}[THINK]Plan it.[/THINK]\n \t"));
            assert!(run.seen[1].request.constraint.is_some());
            assert_eq!(run.reply.calls, [GOOD, PATCH, GOOD]);
            assert_eq!(run.reply.text, "\n \t");
            assert_eq!(run.reasoning, "Plan it.");
            assert!(!run.reply.fallback && !run.trace.writes.concat().contains("echo bad"));
            assert!(matches!(retry_field(&run, path, "tool_call_discarded_tokens"), Some(Value::Int(13))));
        }
    }
}

#[test]
fn a_dropped_control_before_a_blank_keeps_the_prefix_on_retry() {
    let family = &FAMILIES[0];
    let pieces = [&["[ARGS]", "\n"][..], family.bad].concat();
    for path in [CHAT, RESPONSES_PATH] {
        for stream in [false, true] {
            let turns = [thought(family, &pieces), turn(family.good, "stop")];
            let run = send(family.name, path, &body(path, stream, false), options(true), true, &turns);
            assert_eq!(run.reply.calls, [ARGUMENTS]);
            assert_eq!(run.reply.text, "\n");
            assert_eq!(run.seen[1].text, format!("{PROMPT}[THINK]Plan it.[/THINK][ARGS]\n"));
        }
    }
}

fn response(run: &Run, stream: bool) -> Value {
    if stream {
        run.trace.events().last().unwrap().get("response").unwrap().clone()
    } else {
        json(&run.trace.writes.concat())
    }
}

#[test]
fn reopened_reasoning_keeps_its_position_and_completion_status() {
    for cut in [false, true] {
        let mut pieces = vec!["[THINK]", "First", "[/THINK]", "Check 水", "[THINK]", "Next"];
        if !cut {
            pieces.extend(["[/THINK]", "[TOOL_CALLS]", "exec_command", "[ARGS]", GOOD, ""]);
        }
        for stream in [true, false] {
            let job = turn(&pieces, if cut { "length" } else { "stop" });
            let req = request(RESPONSES_PATH, stream);
            let run = send("nemochonk", RESPONSES_PATH, &req, options(false), true, &[job]);
            let wire = response(&run, stream);
            let items = wire.get("output").unwrap().as_list().unwrap();
            assert_eq!(items.len(), if cut { 3 } else { 4 }, "{items:?}");
            assert_eq!([0, 1, 2].map(|i| output_text(&items[i])), ["First", "Check 水", "Next"]);
            assert_eq!(items[1].get("status").unwrap().as_str(), Some("completed"));
            assert_eq!(items[2].get("status").unwrap().as_str(), Some(if cut { "incomplete" } else { "completed" }));
            if !cut {
                assert_eq!(run.reply.calls, [GOOD]);
            }
        }
    }
}

fn output_text(item: &Value) -> &str {
    let part = &item.get("content").unwrap().as_list().unwrap()[0];
    part.get("text").unwrap().as_str().unwrap()
}

#[test]
fn responses_keep_parallel_calls_in_order_with_prose_and_replay_by_id() {
    let pieces = [
        "Before 水",
        "[TOOL_CALLS]",
        "exec_command",
        "[ARGS]",
        GOOD,
        "[TOOL_CALLS]",
        "apply_patch",
        "[ARGS]",
        PATCH,
        "\nBetween 🐬",
        "[TOOL_CALLS]",
        "exec_command",
        "[ARGS]",
        GOOD,
        "\nDone.",
        "",
    ];
    for stream in [false, true] {
        let request = request(RESPONSES_PATH, stream);
        let first = thought(&FAMILIES[0], &pieces);
        let run = send("nemochonk", RESPONSES_PATH, &request, options(false), true, &[first]);
        let wire = response(&run, stream);
        let items = wire.get("output").unwrap().as_list().unwrap();
        let kinds: Vec<_> = items.iter().map(|x| x.get("type").unwrap().as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            ["reasoning", "message", "function_call", "function_call", "message", "function_call", "message"]
        );
        assert_eq!([1, 4, 6].map(|i| output_text(&items[i])), ["Before 水", "\nBetween 🐬", "\nDone."]);
        assert_eq!(run.reply.calls, [GOOD, PATCH, GOOD]);
        if stream {
            let events = run.trace.events();
            let done: Vec<_> = events
                .iter()
                .filter(|e| e.get("type").and_then(Value::as_str) == Some("response.output_item.done"))
                .map(|e| e.get("item").unwrap().clone())
                .collect();
            assert_eq!(pyjson::dumps(&Value::List(done)), pyjson::dumps(wire.get("output").unwrap()));
        }
        let mut replay = vec![json(r#"{"role":"user","content":"Read"}"#)];
        replay.extend_from_slice(items);
        for (index, output) in [(5, "third"), (3, "second"), (2, "first")] {
            replay.push(Value::Dict(dict! {"type" => "function_call_output", "call_id" => items[index].get("call_id").unwrap().clone(), "output" => output}));
        }
        let Value::Dict(mut fields) = request else { unreachable!() };
        fields.insert("input".into(), Value::List(replay));
        let next =
            send("nemochonk", RESPONSES_PATH, &Value::Dict(fields), options(false), true, &[turn(&["ok", ""], "stop")]);
        let req = &next.seen[0].request;
        let segments = prompt(&req.messages, &req.tools, None, true).unwrap();
        for id in [TOOL_CALLS, ARGS] {
            assert_eq!(segments.iter().filter(|s| **s == Segment::Control(id)).count(), 3);
        }
        let rendered = render(&segments);
        assert!(rendered.contains("[THINK]Plan it.[/THINK]Before 水\nBetween 🐬\nDone."));
        assert!(rendered.ends_with("</s>[TOOL_RESULTS]first[/TOOL_RESULTS][TOOL_RESULTS]second[/TOOL_RESULTS][TOOL_RESULTS]third[/TOOL_RESULTS]"));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]
    #[test]
    fn legacy_array_prose_follows_all_calls_across_json_splits(
        count in 2usize..6, stream in any::<bool>(), width in 1usize..6,
        code in prop::collection::vec(prop::sample::select(vec!["\n", "\t", "\\", "\"", "水", "[]", "}{", "[ARGS]", "[/THINK]"]), 1..14),
    ) {
        let args = pyjson::dumps_compact(&Value::Dict(dict! {"patch" => code.concat()})).unwrap();
        let call = format!(r#"{{"name":"apply_patch","arguments":{args}}}"#);
        let array = format!("[{}]\nEnd.", vec![call; count].join(","));
        let chars: Vec<_> = array.chars().collect();
        let chunks: Vec<String> = chars.chunks(width).map(|chunk| chunk.iter().collect()).collect();
        let mut pieces = vec!["[TOOL_CALLS]"];
        pieces.extend(chunks.iter().map(String::as_str));
        let req = request(RESPONSES_PATH, stream);
        let run = send("nemochonk", RESPONSES_PATH, &req, options(false), true, &[turn(&pieces, "stop")]);
        let wire = response(&run, stream);
        let items = wire.get("output").unwrap().as_list().unwrap();
        prop_assert_eq!(items.len(), count + 1);
        prop_assert_eq!(items[count].get("type").and_then(Value::as_str), Some("message"));
        prop_assert_eq!(run.reply.calls, vec![args; count]);
        prop_assert_eq!(run.reply.text, "\nEnd.");
    }

    #[test]
    fn only_blank_prefixes_allow_one_retry(
        blanks in prop::collection::vec(prop::sample::select(vec![" ", "\t", "\n", " \n"]), 1..6),
        prose in any::<bool>(), stream in any::<bool>(), responses in any::<bool>(),
        rescue in any::<bool>(),
    ) {
        let path = if responses { RESPONSES_PATH } else { CHAT };
        let mut prefix = blanks;
        if prose { prefix.insert(1, "Note:"); }
        let failed = [&prefix[..], FAMILIES[0].bad].concat();
        let retry = if rescue { FAMILIES[0].good } else { FAMILIES[0].bad };
        let turns = [thought(&FAMILIES[0], &failed), turn(retry, "stop")];
        let run = send("nemochonk", path, &body(path, stream, false), options(true), true, &turns);
        prop_assert_eq!(run.seen.len(), if prose {1} else {2});
        prop_assert_eq!(run.reasoning, "Plan it.");
        prop_assert_eq!(run.reply.calls.len(), usize::from(!prose && rescue));
        prop_assert_eq!(run.reply.text, if prose || !rescue {failed.concat()} else {prefix.concat()});
    }
}
