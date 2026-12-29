//! Golden prompts from mistral-common 2.0.0rc1, ChatCompletionRequest.from_openai,
//! MistralTokenizer.encode_chat_completion, and the Nano Preview v15 tekken.json.
use crucible_chat::nemochonk::{
    append_empty_think, dropped_controls, is_control, prompt, prompt_with_replies, render, Parser, Segment, Tekken,
    END_THINK, EOS, THINK,
};
use crucible_chat::reply_marks::ReplyMemory;
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::ToolError;
use crucible_chat::{pyjson, Value};
use std::path::PathBuf;

fn list(s: &str) -> Vec<Value> {
    pyjson::loads(s).unwrap().as_list().unwrap().to_vec()
}

const CALLS: &str = r#"[
  {"role":"system","content":"a"},
  {"role":"user","content":"b"},
  {"role":"assistant","content":"I","tool_calls":[
     {"id":"111111111","type":"function","function":{"name":"run","arguments":"{\"x\":1}"}},
     {"id":"222222222","type":"function","function":{"name":"run","arguments":{"x":2}}}]},
  {"role":"tool","tool_call_id":"222222222","content":"x2"},
  {"role":"tool","tool_call_id":"111111111","content":"x1"}]"#;

#[test]
fn null_tool_parameters_have_the_same_v15_tokens_as_omitted_parameters() {
    let messages = list(r#"[{"role":"user","content":"Go"}]"#);
    let encode = |fields| {
        let tools = list(&format!(r#"[{{"type":"function","function":{{"name":"run"{fields}}}}}]"#));
        prompt(&messages, &tools, None, true).unwrap()
    };
    assert_eq!(encode(r#","parameters":null,"description":null"#), encode(""));
    assert_eq!(encode(r#","parameters":{}"#), encode(""));
}

#[test]
fn settings_before_first_user_and_no_implicit_think_open() {
    let messages = list(
        r#"[{"role":"system","content":"hi"},{"role":"system","content":"2"},
        {"role":"user","content":"a"},{"role":"user","content":"b"},
        {"role":"assistant","reasoning_content":"Rc","content":"2"},{"role":"user","content":"3"}]"#,
    );
    let tools = list(r#"[{"type":"function","function":{"parameters":{"type":"object"},"strict":true,"name":"run"}}]"#);
    let segments = prompt(&messages, &tools, None, true).unwrap();
    assert_eq!(
        render(&segments),
        concat!(
            "<s>[SYSTEM_PROMPT]hi[/SYSTEM_PROMPT][SYSTEM_PROMPT]2[/SYSTEM_PROMPT]",
            r#"[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "run", "description": "", "parameters": {"type": "object"}}}][/AVAILABLE_TOOLS]"#,
            r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#,
            "[INST]a\n\nb[/INST][THINK]Rc[/THINK]2</s>[INST]3[/INST]"
        )
    );
    for bad in ["minimal", "medium", "xhigh", "none", "off", "100"] {
        assert!(prompt(&messages, &[], Some(bad), true).is_err());
    }
}

/// With no tools, the model can still write a call. The client gets its text without the two controls, and the next
/// prompt must have them again: with one token less, the engine runs the whole reply again.
#[test]
fn a_returned_reply_keeps_the_call_controls_that_the_model_wrote() {
    let decode = |run: &[u32]| Some(run.iter().map(|id| char::from_u32(id - 1000).unwrap()).collect::<String>());
    let text = |s: &str| s.chars().map(|c| 1000 + c as u32).collect::<Vec<u32>>();
    let next = |ids: &[u32], content: &str| {
        let replies = ReplyMemory::new("");
        if let Some(marks) = dropped_controls(ids, decode, content) {
            replies.remember(content, marks);
        }
        let json =
            r#"[{"role":"user","content":"a"},{"role":"assistant","content":"X"},{"role":"user","content":"b"}]"#;
        let mut messages = list(json);
        if let Value::Dict(reply) = &mut messages[1] {
            reply.insert("content".into(), Value::str(content));
        }
        let all = render(&prompt_with_replies(&messages, &[], None, true, Some(&replies)).unwrap());
        assert_eq!(render(&prompt(&messages, &[], None, true).unwrap()).matches("[ARGS]").count(), 0);
        let (_, after) = all.split_once("[INST]a[/INST]").unwrap();
        after.strip_suffix("</s>[INST]b[/INST]").unwrap().to_string()
    };
    let call = [vec![34], text("plan"), vec![35], text("I look."), vec![9], text("run"), vec![32], text("{}"), vec![2]];
    assert_eq!(next(&call.concat(), "I look.run{}"), "I look.[TOOL_CALLS]run[ARGS]{}");
    let args_only = [text("run"), vec![32], text("{}")].concat();
    assert_eq!(next(&args_only, "run{}"), "run[ARGS]{}");
    assert_eq!(next(&[vec![9], text("run")].concat(), "run"), "[TOOL_CALLS]run");
    assert_eq!(next(&text("plain"), "plain"), "plain");
    // Another control gives no marks: an image token in the text would need an image.
    assert_eq!(next(&[text("a"), vec![10, 32], text("b")].concat(), "ab"), "ab");
    // A stop string cut the content.
    assert_eq!(dropped_controls(&args_only, decode, "ru"), None);
}

#[test]
fn a_split_reply_cannot_inherit_the_controls_of_a_shorter_reply() {
    let replies = ReplyMemory::new("");
    replies.remember("f{}", vec![(0, 9), (1, 32)]);
    let messages = list(
        r#"[{"role":"user","content":"Begin"},
        {"role":"assistant","content":"f{}"},
        {"role":"assistant","reasoning_content":"Check","content":"OK"},
        {"role":"user","content":"Next"}]"#,
    );
    let expected = prompt(&messages, &[], None, true).unwrap();
    assert_eq!(prompt_with_replies(&messages, &[], None, true, Some(&replies)).unwrap(), expected);
}

/// A thinking-off turn remembers a leading [THINK][/THINK] pair for its short reply. A later message with the same
/// content but its own reasoning must not render a second, empty thought before the reply.
#[test]
fn a_remembered_think_pair_does_not_duplicate_a_reasoned_reply() {
    let replies = ReplyMemory::new("");
    replies.remember("Yes.", vec![(0, THINK), (0, END_THINK)]);
    let reasoned = list(
        r#"[{"role":"user","content":"Begin"},
        {"role":"assistant","reasoning_content":"Because.","content":"Yes."},
        {"role":"user","content":"Next"}]"#,
    );
    let all = render(&prompt_with_replies(&reasoned, &[], None, true, Some(&replies)).unwrap());
    assert_eq!(all.matches("[THINK]").count(), 1, "{all}");
    assert!(all.contains("[THINK]Because.[/THINK]Yes.</s>"), "{all}");
    // Without reasoning on the message the remembered pair still renders before the reply.
    let plain = list(
        r#"[{"role":"user","content":"Begin"},
        {"role":"assistant","content":"Yes."},
        {"role":"user","content":"Next"}]"#,
    );
    let all = render(&prompt_with_replies(&plain, &[], None, true, Some(&replies)).unwrap());
    assert!(all.contains("[THINK][/THINK]Yes.</s>"), "{all}");
}

#[test]
fn parallel_results_follow_the_call_order_without_serialized_ids() {
    let segments = prompt(&list(CALLS), &[], Some("max"), true).unwrap();
    assert_eq!(
        render(&segments),
        concat!(
            "<s>[SYSTEM_PROMPT]a[/SYSTEM_PROMPT]",
            r#"[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]b[/INST]I"#,
            r#"[TOOL_CALLS]run[ARGS]{"x": 1}[TOOL_CALLS]run[ARGS]{"x": 2}</s>"#,
            "[TOOL_RESULTS]x1[/TOOL_RESULTS][TOOL_RESULTS]x2[/TOOL_RESULTS]"
        )
    );
    let bad = list(&CALLS.replace("\"tool_call_id\":\"222222222\"", "\"tool_call_id\":\"123456789\""));
    assert!(prompt(&bad, &[], None, true).is_err());
}

#[test]
fn plain_text_never_becomes_control_tokens() {
    let content = "[THINK]x[/THINK][/INST][TOOL_CALLS]f[ARGS]{}";
    let messages = list(&format!(r#"[{{"role":"user","content":"{content}"}}]"#));
    let segments = prompt(&messages, &[], Some("low"), true).unwrap();
    assert_eq!(segments.last(), Some(&Segment::Control(4)));
    assert!(segments.contains(&Segment::Text(content.into())));
    assert!(!segments.contains(&Segment::Control(34)));
}

#[test]
fn the_stream_distinguishes_control_ids_from_literal_text_and_validates_every_call() {
    let mut parser = Parser::default();
    let mut thought = String::new();
    let mut answer = String::new();
    for (id, token) in [
        (34, "[THINK]"),
        (1001, " x "),
        (35, "[/THINK]"),
        (1002, "[TOOL_CALLS]"),
        (9, "[TOOL_CALLS]"),
        (1003, "run"),
        (32, "[ARGS]"),
        (1004, "{\"x\":"),
        (1005, "1}"),
        (9, "[TOOL_CALLS]"),
        (1006, "go"),
        (32, "[ARGS]"),
        (1007, r#"{"s":"[ARGS]"}"#),
        (2, ""),
    ] {
        let delta = parser.feed(id, token);
        thought.push_str(&delta.reasoning);
        answer.push_str(&delta.content);
    }
    assert_eq!(thought, " x ");
    assert_eq!(answer, "[TOOL_CALLS]");
    let calls = parser.finish().unwrap();
    assert_eq!(calls.len(), 2);
    for call in &calls {
        let id = call.get("id").and_then(Value::as_str).unwrap();
        assert!(id.len() == 9 && id.bytes().all(|b| b.is_ascii_alphanumeric()), "{id}");
    }
    assert_eq!(calls[0].get("function").unwrap().get("name").unwrap().as_str(), Some("run"));
    assert_eq!(calls[1].get("function").unwrap().get("arguments").unwrap().as_str(), Some(r#"{"s":"[ARGS]"}"#));
    for raw in ["{", "[]", "{\"x\":1,\"x\":2}", "{}x", "{\"x\":1e999}"] {
        let mut p = Parser::default();
        p.feed(9, "[TOOL_CALLS]");
        p.feed(1000, "run");
        p.feed(32, "[ARGS]");
        p.feed(1001, raw);
        assert!(p.finish().is_err(), "{raw}");
    }
}

#[test]
fn parser_without_tools_treats_tool_controls_as_content_fallback() {
    // Answer-phase spontaneous [TOOL_CALLS] and [ARGS] stay in Answer and strip only the controls.
    let mut parser = Parser::with_tools(false);
    let mut thought = String::new();
    let mut answer = String::new();
    for (id, raw) in [
        (34, "[THINK]"),
        (1001, "plan"),
        (35, "[/THINK]"),
        (1002, "hi "),
        (9, "\u{FFFD}[TOOL_CALLS]"),
        (1003, "bash"),
        (32, "[ARGS]"),
        (1004, r#"{"cmd":"ls"}"#),
        (9, "[TOOL_CALLS]"),
        (1005, "incomplete"),
        (2, ""),
    ] {
        let delta = parser.feed(id, raw);
        thought.push_str(&delta.reasoning);
        answer.push_str(&delta.content);
    }
    assert_eq!(thought, "plan");
    assert_eq!(answer, "hi \u{FFFD}bash{\"cmd\":\"ls\"}incomplete");
    assert!(parser.finish().unwrap().is_empty());

    // Spontaneous [TOOL_CALLS] inside reasoning flushes preceding bytes to reasoning, then moves to Answer.
    let mut mid_think = Parser::with_tools(false);
    let mut r = String::new();
    let mut c = String::new();
    for (id, raw) in [
        (34, "[THINK]"),
        (1001, "thinking"),
        (32, "[ARGS]"),
        (1002, " still"),
        (9, "\u{FFFD}[TOOL_CALLS]"),
        (1003, r#"{"action":"read"}"#),
        (2, ""),
    ] {
        let delta = mid_think.feed(id, raw);
        r.push_str(&delta.reasoning);
        c.push_str(&delta.content);
    }
    assert_eq!(r, "thinking still\u{FFFD}");
    assert_eq!(c, r#"{"action":"read"}"#);
    assert!(mid_think.finish().unwrap().is_empty());
}

/// Feed (id, text) pairs: the reasoning, the content, and the calls as "name args" or the reason code.
fn parse(tokens: &[(u32, &str)]) -> (String, String, Result<Vec<String>, &'static str>) {
    let mut parser = Parser::default();
    let (mut thought, mut answer) = (String::new(), String::new());
    for (id, raw) in tokens {
        let delta = parser.feed(*id, raw);
        thought.push_str(&delta.reasoning);
        answer.push_str(&delta.content);
    }
    let calls = parser.finish().map(|calls| {
        let text = |f: &Value, key: &str| f.get(key).and_then(Value::as_str).unwrap().to_string();
        calls
            .iter()
            .map(|c| c.get("function").unwrap())
            .map(|f| format!("{} {}", text(f, "name"), text(f, "arguments")))
            .collect()
    });
    (thought, answer, calls)
}

const CALL: (u32, &str) = (9, "[TOOL_CALLS]");
const ARGS: (u32, &str) = (32, "[ARGS]");
const OPEN: (u32, &str) = (34, "[THINK]");
const CLOSE: (u32, &str) = (35, "[/THINK]");
const END: (u32, &str) = (2, "");

#[test]
fn a_call_without_arguments_gets_an_empty_object() {
    let one = [(1000, "ping")];
    for tail in [&[][..], &[ARGS], &[ARGS, (1001, " \n")], &[(1001, " ")]] {
        let tokens = [&[CALL], &one[..], tail, &[END]].concat();
        assert_eq!(parse(&tokens).2.unwrap(), ["ping {}"], "{tail:?}");
    }
    let chain = [CALL, (1000, "ping"), CALL, (1001, "pong"), ARGS, (1002, r#"{"x":1}"#), END];
    assert_eq!(parse(&chain).2.unwrap(), ["ping {}", r#"pong {"x":1}"#]);
    assert_eq!(parse(&[CALL, END]).2.unwrap_err(), "incomplete_call");
    assert_eq!(parse(&[CALL, ARGS, (1000, "{}"), END]).2.unwrap_err(), "invalid_name");
}

#[test]
fn a_tool_marker_in_the_reasoning_is_a_call_only_if_the_reasoning_never_closes() {
    let real = [OPEN, (1000, "a"), CALL, (1001, "run"), ARGS, (1002, "{}"), END];
    assert_eq!(parse(&real), ("a".into(), String::new(), Ok(vec!["run {}".into()])));
    // A valid rehearsal, a cut one, and prose after the marker.
    for body in
        [&[(1001, "run"), ARGS, (1002, "{}")][..], &[(1001, "run"), ARGS, (1002, "{")], &[(1001, "is a marker")]]
    {
        let held: String = body.iter().map(|(_, s)| *s).collect();
        let tokens = [&[OPEN, (1000, "a"), ARGS, CALL], body, &[CLOSE, (1003, "b"), END]].concat();
        assert_eq!(parse(&tokens), (format!("a[TOOL_CALLS]{held}"), "b".into(), Ok(vec![])));
        let tokens = [&[OPEN, CALL], body, &[CLOSE, CALL, (1003, "go"), END]].concat();
        assert_eq!(parse(&tokens).2.unwrap(), ["go {}"]);
    }
    // [/THINK] is a fault inside a call that started in the answer.
    assert_eq!(parse(&[CALL, (1000, "run"), CLOSE, END]).2.unwrap_err(), "invalid_control");
}

#[test]
fn stray_controls_keep_the_channel_and_the_cut_scalar() {
    for id in [1, 3, 4, 5, 8, 10, 32, 36, 500, 999] {
        let raw = "\u{FFFD}<x>";
        let raw = if id >= 500 { raw } else { "\u{FFFD}" };
        let tokens = [OPEN, (1000, "a"), (id, raw), (1001, "b"), CLOSE, (1002, "c"), (id, raw), (1003, "d"), END];
        assert_eq!(parse(&tokens), ("a\u{FFFD}b".into(), "c\u{FFFD}d".into(), Ok(vec![])), "{id}");
    }
}

#[test]
fn the_array_form_gives_calls_and_fixed_reason_codes() {
    for (raw, expected) in [
        (r#"[{"name":"foo","arguments":{"a":1}}]"#, Ok(vec![r#"foo {"a":1}"#.to_string()])),
        (r#" [{"name":"a","arguments":{}},{"id":"123456789","name":"b"}]"#, Ok(vec!["a {}".into(), "b {}".into()])),
        ("[]", Err("incomplete_call")),
        (r#"[{"name":"foo","arguments":{"a":1}"#, Err("incomplete_call")),
        (r#"[{"name":"foo"}] x"#, Err("invalid_json")),
        (r#"[{"name":"foo","args":{}}]"#, Err("invalid_json")),
        (r#"[1]"#, Err("invalid_json")),
        (r#"[{"name":"a b"}]"#, Err("invalid_name")),
        (r#"[{"name":"foo","arguments":[1]}]"#, Err("non_object_args")),
    ] {
        assert_eq!(parse(&[CALL, (1000, raw), END]).2, expected, "{raw}");
    }
    let many = format!("[{}]", vec![r#"{"name":"f"}"#; 129].join(","));
    assert_eq!(parse(&[CALL, (1000, &many), END]).2, Err("too_many_calls"));
}

#[test]
fn a_failed_group_keeps_its_reason_and_its_text() {
    for (raw, code) in [
        ("{", "incomplete_call"),
        ("[]", "non_object_args"),
        ("{\"x\":1,\"x\":2}", "invalid_json"),
        ("{}x", "invalid_json"),
        ("{\"x\":1e999}", "invalid_json"),
    ] {
        let mut p = Parser::default();
        for (id, text) in [CALL, (1000, "ok"), CALL, (1001, "run"), ARGS, (1002, raw), (2, "\u{FFFD}")] {
            assert!(p.feed(id, text).content.is_empty());
        }
        let cut = if raw == "{" { "invalid_json" } else { code };
        assert_eq!(p.finish().unwrap_err(), if raw == "[]" { "invalid_json" } else { cut });
        assert_eq!(p.take_held(), format!("[TOOL_CALLS]ok[TOOL_CALLS]run[ARGS]{raw}\u{FFFD}"));
        let mut p = Parser::default();
        for (id, text) in [CALL, (1001, "run"), ARGS, (1002, raw)] {
            p.feed(id, text);
        }
        assert_eq!(p.finish().unwrap_err(), code, "{raw}");
    }
}

#[test]
fn checked_json_calls_rejects_non_object_and_non_finite_arguments_as_parameter_json() {
    let tools = list(r#"[{"type":"function","function":{"name":"edit","parameters":{"type":"object"}}}]"#);
    for bad_args in [r#"[1,2]"#, r#""str""#, r#"{"x":1e999}"#, r#"{"x":1,"x":2}"#, r#"{"x":"#] {
        let req = ToolRequest {
            tools: tools.clone(),
            tool_choice: Value::str("auto"),
            parallel_tool_calls: true,
            constraint: false,
        };
        let mut out = ToolOutput::new(Flavor::Checkpoint, req, true, false).unwrap();
        let call = list(&format!(
            r#"[{{"id":"111111111","type":"function","function":{{"name":"edit","arguments":{}}}}}]"#,
            pyjson::dumps_compact(&Value::str(bad_args)).unwrap()
        ));
        let err = out.checked_json_calls(call).unwrap_err();
        assert!(matches!(err, ToolError::Malformed { code: "parameter_json", .. }), "bad_args={bad_args} err={err:?}");
    }
}

#[test]
fn checked_json_calls_maps_work_budget_exhaustion_to_malformed_parameter_json() {
    // A schema with many branches + a large array argument exhausts WorkBudget inside matches(...).
    let items: Vec<String> = (0..40_000).map(|i| i.to_string()).collect();
    let big_args = format!(r#"{{"xs":[{}]}}"#, items.join(","));
    let tools = list(
        r#"[{"type":"function","function":{"name":"bulk","strict":true,"parameters":{
            "type":"object","properties":{"xs":{"type":"array","items":{"anyOf":[{"type":"integer"},{"type":"string"}]}}},
            "required":["xs"]}}}]"#,
    );
    let req = ToolRequest { tools, tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint: false };
    let mut out = ToolOutput::new(Flavor::Checkpoint, req, true, false).unwrap();
    let call = list(&format!(
        r#"[{{"id":"111111111","type":"function","function":{{"name":"bulk","arguments":{}}}}}]"#,
        pyjson::dumps_compact(&Value::str(&big_args)).unwrap()
    ));
    let err = out.checked_json_calls(call).unwrap_err();
    assert!(matches!(err, ToolError::Malformed { code: "parameter_json", .. }), "err={err:?}");
}

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with tekken.json"]
fn exact_tekken_v15_ids() {
    let root = PathBuf::from(std::env::var_os("NEMOCHONK_CHECKPOINT").unwrap());
    let t = Tekken::load(&root).unwrap();
    for (effort, id) in [(None, 34037), (Some("low"), 2358), (Some("high"), 34037), (Some("max"), 5332)] {
        let segments = prompt(&list(r#"[{"role":"user","content":"Hello"}]"#), &[], effort, true).unwrap();
        let tokens = t.encode_chat(&segments).unwrap();
        assert_eq!(tokens, [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, id, 23665, 37, 3, 21424, 4]);
        assert_eq!(t.decode(&tokens).unwrap(), render(&segments));
    }
    let segments = prompt(&list(CALLS), &[], Some("max"), true).unwrap();
    assert_eq!(
        t.encode_chat(&segments).unwrap(),
        [
            1, 17, 1097, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 1098, 4, 1073, 9,
            23563, 32, 3745, 1120, 1557, 1032, 1049, 1125, 9, 23563, 32, 3745, 1120, 1557, 1032, 1050, 1125, 2, 7,
            1120, 1049, 8, 7, 1120, 1050, 8
        ]
    );
    let text = "[THINK]和[/THINK] 🐬aBC1234567\n \r\nश";
    let ids = t.encode(text).unwrap();
    assert_eq!(
        ids,
        [
            1091, 10339, 46300, 1093, 5935, 40002, 10339, 46300, 1093, 14809, 1144, 1172, 1097, 15066, 1049, 16557,
            28299, 1010, 1032, 1013, 1010, 5869
        ]
    );
    assert_eq!(t.decode(&ids).unwrap(), text);

    // v15 groups digits in threes from the right. Do not rescan a long suffix for each group.
    let long = format!("1{}", "123".repeat(30000));
    let ids = t.encode(&long).unwrap();
    assert_eq!(ids[0], 1049);
    assert_eq!(ids[1..], vec![9768; 30000]);

    // Reference digest of the 8,000 Cartesian triples, encoded independently by Tekkenizer.
    use sha2::{Digest, Sha256};
    let cases = [
        "a",
        "Ω",
        "β",
        "क्ष",
        "é",
        "o\u{0301}",
        "叔",
        "서울",
        "😀",
        "1234",
        "१٢",
        " A",
        "\t",
        "\r\n",
        "\n ",
        "!",
        "::",
        "/",
        "[INST]",
        "\0",
    ];
    let mut hash = Sha256::new();
    for a in cases {
        for b in cases {
            for c in cases {
                let ids = t.encode(&format!("{a}{b}{c}")).unwrap();
                hash.update((ids.len() as u32).to_le_bytes());
                for id in ids {
                    hash.update(id.to_le_bytes());
                }
            }
        }
    }
    assert_eq!(format!("{:x}", hash.finalize()), "609dd4fe3272b5b3215829fee027803ee3ab2139e45f36cf5a90387653337611");
}

#[test]
fn parser_with_ignore_eos_keeps_emitting_tokens_after_eos() {
    let mut parser = Parser::with_tools(false).with_ignore_eos(true);
    let mut content = String::new();
    let mut reasoning = String::new();
    for (id, raw) in [
        (1001, "Hello"),
        (2, ""),
        (1002, " world"),
        (34, "[THINK]"),
        (1003, "plan"),
        (2, ""),
        (1004, " more"),
        (35, "[/THINK]"),
        (1005, "!"),
    ] {
        let delta = parser.feed(id, raw);
        content.push_str(&delta.content);
        reasoning.push_str(&delta.reasoning);
    }
    assert!(!parser.stopped());
    assert_eq!(content, "Hello world!");
    assert_eq!(reasoning, "plan more");
    assert!(parser.finish().unwrap().is_empty());
}

#[test]
fn is_control_matches_exact_v15_control_table() {
    for valid in [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 17, 18, 32, 34, 35, 36, 37] {
        assert!(is_control(valid), "expected control id {valid}");
    }
    for invalid in [0u32, 11, 14, 15, 16, 19, 31, 33, 38, 999, 1000, 262_143] {
        assert!(!is_control(invalid), "unexpected control id {invalid}");
    }
}

#[test]
fn append_empty_think_only_follows_inst_and_tool_results() {
    let mut after_inst = vec![Segment::Control(1), Segment::Control(3), Segment::Text("Hi".into()), Segment::Control(4)];
    append_empty_think(&mut after_inst);
    assert_eq!(render(&after_inst), "<s>[INST]Hi[/INST][THINK][/THINK]");
    assert_eq!(
        &after_inst[after_inst.len() - 3..],
        &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]
    );
    // Calling a second time is a no-op because the last segment is [/THINK] (35).
    let len_after_once = after_inst.len();
    append_empty_think(&mut after_inst);
    assert_eq!(after_inst.len(), len_after_once);
    assert_eq!(render(&after_inst), "<s>[INST]Hi[/INST][THINK][/THINK]");

    let mut after_tool_results = vec![Segment::Control(7), Segment::Text("ok".into()), Segment::Control(8)];
    append_empty_think(&mut after_tool_results);
    assert_eq!(render(&after_tool_results), "[TOOL_RESULTS]ok[/TOOL_RESULTS][THINK][/THINK]");
    assert_eq!(
        &after_tool_results[after_tool_results.len() - 3..],
        &[Segment::Control(8), Segment::Control(THINK), Segment::Control(END_THINK)]
    );

    let mut after_eos = vec![Segment::Text("done".into()), Segment::Control(EOS)];
    append_empty_think(&mut after_eos);
    assert_eq!(render(&after_eos), "done</s>");

    let mut after_system = vec![Segment::Control(17), Segment::Text("rule".into()), Segment::Control(18)];
    append_empty_think(&mut after_system);
    assert_eq!(render(&after_system), "[SYSTEM_PROMPT]rule[/SYSTEM_PROMPT]");

    let mut empty = Vec::new();
    append_empty_think(&mut empty);
    assert!(empty.is_empty());

    let mut plain = vec![Segment::Text("plain".into())];
    append_empty_think(&mut plain);
    assert_eq!(plain, vec![Segment::Text("plain".into())]);
}
