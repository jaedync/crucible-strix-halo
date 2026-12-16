//! Regression tests of the M1 review findings (rust/crucible-chat): each expected value is the Python server's output
//! for the same input (server/tool_output.py, server/qwen4_format.py, server/tool_schema.py, server/think_budget.py).
use crucible_chat::pyjson;
use crucible_chat::qwen4::Qwen4ChatEncoder;
use crucible_chat::thinking::{answer_room, skips_thinking, think_cap};
use crucible_chat::tools::output::{Flavor, ToolOutput, ToolRequest};
use crucible_chat::tools::schema::{matches, WorkBudget};
use crucible_chat::value::Value;

fn request() -> ToolRequest {
    let tools = pyjson::loads(
        r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"o":{}}}}},
        {"type":"function","function":{"name":"s","strict":true,"parameters":{"type":"object","properties":{"u":{}}}}},
        {"type":"function","function":{"name":"g","parameters":{"type":"object","properties":{"o":{"type":"object"}}}}}]"#,
    )
    .unwrap();
    ToolRequest {
        tools: tools.as_list().unwrap().to_vec(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    }
}

/// (reason, invalid, unchecked, the first 30 bytes of the first call's arguments).
fn run(flavor: Flavor, function: &str, value: &str) -> (String, Option<String>, Vec<&'static str>, Option<String>) {
    let mut out = ToolOutput::new(flavor, request(), false, false).unwrap();
    out.feed(&format!("<tool_call>\n<function={function}>\n{value}\n</parameter>\n</function>\n</tool_call>")).unwrap();
    let (message, _, reason) = out.finish("stop").unwrap();
    let args = message.get("tool_calls").and_then(|c| c.as_list()).map(|calls| {
        let text = calls[0].get("function").unwrap().get("arguments").unwrap().as_str().unwrap();
        text.chars().take(30).collect()
    });
    (reason, out.invalid.clone(), out.unchecked.clone(), args)
}

// Finding M1: JSON deeper than the parser reads (900 levels) behaves as Python's parsed value does: the 64-level
// check refuses it (strict: the call falls back to content; soft: the raw text with parameter_json).
#[test]
fn deep_json_fails_the_nesting_check_as_in_python() {
    for depth in [899, 1000, 20000] {
        for (open, close) in [("[", "]"), ("{\"a\":", "}")] {
            let deep = format!("{}1{}", open.repeat(depth), close.repeat(depth));
            for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
                let strict = run(flavor, "s>\n<parameter=u", &deep);
                assert_eq!(
                    strict,
                    ("stop".into(), Some("parameter_json".into()), vec![], None),
                    "{depth} {open} {flavor:?}"
                );
                let prefix: String =
                    format!("{{\"o\":{}", pyjson::dumps(&Value::str(&deep))).chars().take(30).collect();
                for function in ["f>\n<parameter=o", "g>\n<parameter=o"] {
                    let soft = run(flavor, function, &deep);
                    let want = ("tool_calls".into(), None, vec!["parameter_json"], Some(prefix.clone()));
                    assert_eq!(soft, want, "{depth} {open} {flavor:?} {function}");
                }
            }
        }
    }
}

// Round 2, M-B: deep text that is not valid JSON is not JSON in Python (raw text), also past 900 levels.
#[test]
fn deep_text_that_is_not_json_stays_raw_as_in_python() {
    for depth in [1000, 20000] {
        let cases = [
            ("[".repeat(depth), false),
            (format!("{}1{}x", "[".repeat(depth), "]".repeat(depth)), true),
            (format!("{}1{},", "{\"a\":".repeat(depth), "}".repeat(depth)), true),
            (format!("{}1{}", "[".repeat(depth), "]".repeat(depth - 1)), false),
            (format!("{}{{\"b\":1,\"b\":2}}{}", "{\"a\":".repeat(depth), "}".repeat(depth)), true),
        ];
        for (k, (text, balanced)) in cases.iter().enumerate() {
            let raw = |name: &str| -> String {
                format!("{{\"{name}\":{}", pyjson::dumps(&Value::str(text))).chars().take(30).collect()
            };
            for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
                let strict = run(flavor, "s>\n<parameter=u", text);
                let want = if *balanced {
                    ("tool_calls".into(), None, vec![], Some(raw("u")))
                } else {
                    ("stop".into(), Some("incomplete_call".into()), vec![], None)
                };
                assert_eq!(strict, want, "{depth} case {k} {flavor:?} strict");
                let soft = run(flavor, "f>\n<parameter=o", text);
                assert_eq!(
                    soft,
                    ("tool_calls".into(), None, vec![], Some(raw("o"))),
                    "{depth} case {k} {flavor:?} soft"
                );
                let typed = run(flavor, "g>\n<parameter=o", text);
                let want = ("tool_calls".into(), None, vec!["parameter_json"], Some(raw("o")));
                assert_eq!(typed, want, "{depth} case {k} {flavor:?} typed");
            }
        }
    }
}

// Round 2, L-A: an integral float inside the i64 range decodes to an int that equals the same int in a schema.
#[test]
fn a_float_near_the_i64_limit_decodes_to_an_equal_int() {
    let tools = pyjson::loads(
        r#"[{"type":"function","function":{"name":"n","parameters":{"type":"object","properties":{
        "v":{"type":"integer","enum":[9210000000000000000]}}}}}]"#,
    )
    .unwrap();
    let request = ToolRequest {
        tools: tools.as_list().unwrap().to_vec(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    let mut out = ToolOutput::new(Flavor::Qwen4, request, false, false).unwrap();
    out.feed("<tool_call>\n<function=n>\n<parameter=v>\n9.21e18\n</parameter>\n</function>\n</tool_call>").unwrap();
    out.finish("stop").unwrap();
    assert_eq!(out.unchecked, Vec::<&str>::new());
}

// Finding L1: an int outside i64 equals a float of the same value, and orders exactly (Python compares int and float
// without rounding the int).
#[test]
fn big_ints_compare_exactly_with_floats() {
    let check = |value: &str, schema: &str| {
        let schema = pyjson::loads(schema).unwrap();
        matches(&pyjson::loads(value).unwrap(), &schema, &schema, &mut WorkBudget::new()).unwrap()
    };
    assert!(check("100000000000000000000", r#"{"enum": [1e20]}"#));
    assert!(check("100000000000000000000", r#"{"const": 1e20}"#));
    assert!(!check("100000000000000000001", r#"{"enum": [1e20]}"#));
    // 2**64 + 1 is above the float 2**64 although both round to the same float.
    assert!(!check("18446744073709551617", r#"{"maximum": 18446744073709551616.0}"#));
    assert!(check("18446744073709551616", r#"{"maximum": 18446744073709551616.0}"#));
    assert!(check("-100000000000000000000", r#"{"minimum": -1e20, "maximum": -99999999999999999999.5}"#));
    assert!(!check("100000000000000000000", r#"{"exclusiveMaximum": 1e20}"#));
}

// Finding L2: the conflict message shows the effort after the "none" to "off" mapping, as Python's does.
#[test]
fn the_conflict_message_shows_the_mapped_effort() {
    let error = Qwen4ChatEncoder::normalize_thinking_controls(&Value::Bool(true), &Value::str("none")).unwrap_err();
    assert_eq!(
        error.to_string(),
        "ValueError: conflict thinking settings: enable_thinking=True reasoning_effort='off'"
    );
}

// Finding L3: extreme token counts do not overflow (Python ints have no limit).
#[test]
fn think_budget_takes_extreme_values() {
    assert_eq!(answer_room(i64::MAX, None), i64::MAX / 100 * 15 + (i64::MAX % 100) * 15 / 100);
    assert!(think_cap(i64::MAX, None, None).is_some());
    assert!(think_cap(i64::MIN, None, Some(i64::MAX)).is_some());
    assert!(skips_thinking(i64::MIN, None, Some(1), 1));
    assert!(!skips_thinking(i64::MAX, None, Some(i64::MIN + 1), 1));
}

// Finding L4 (part): repr escapes the C1 control characters as Python does (U+0085 is '\x85').
#[test]
fn repr_escapes_c1_controls() {
    assert_eq!(crucible_chat::qwen4::py_repr(&Value::str("a\u{85}b\u{9f}")), "'a\\x85b\\x9f'");
}

// Round 3 L-3: with replace_surrogates, keys that held different lone surrogates both read as U+FFFD, but Python keeps
// them apart (json_values.json_object accepts the object; json_value then refuses the text). The expected values are
// json.loads(text, object_pairs_hook=json_object) in Python 3.14, at depth 0 and inside 1000 arrays (the path without
// recursion).
#[test]
fn lone_surrogate_keys_repeat_only_as_in_python() {
    let options = crucible_chat::tools::output::strict_json();
    let cases = [
        (r#"{"\ud800":1,"\udbff":2}"#, true),
        (r#"{"\ud800":1,"\ud800":2}"#, false),
        (r#"{"\ud800":1,"\ufffd":2}"#, true),
        (r#"{"\ufffd":1,"\ufffd":2}"#, false),
        (r#"{"\ud83d\ude00":1,"\ud83d\ude00":2}"#, false),
        ("{\"\\ud83d\\ude00\":1,\"\u{1F600}\":2}", false),
        (r#"{"a\ud800b":1,"a\udbffb":2}"#, true),
    ];
    for (text, python_accepts) in cases {
        match pyjson::loads_report(text, options) {
            Ok((_, tainted)) => assert!(python_accepts, "{text}: Python refuses a duplicate (tainted {tainted})"),
            Err(error) => assert!(!python_accepts, "{text}: Python accepts it, Rust: {error:?}"),
        }
        let deep = format!("{}{text}{}", "[".repeat(1000), "]".repeat(1000));
        let error = pyjson::loads_report(&deep, options).expect_err("deeper than the recursive parser reads");
        assert_eq!(error.is_too_deep(), python_accepts, "{text} inside 1000 arrays");
    }
}

// Regression test (gufo#1687): a model can close a Markdown code fence and immediately open <tool_call>
// on the same line (with or without horizontal whitespace). Both Flash-Next (Checkpoint) and Qwen4 must
// preserve the fenced code block in `content`, emit finish_reason="tool_calls", and stream identical deltas.
#[test]
fn fence_glued_tool_call_parses_whole_and_streamed() {
    let tools = pyjson::loads(
        r#"[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]"#,
    )
    .unwrap();
    let req = ToolRequest {
        tools: tools.as_list().unwrap().to_vec(),
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    };
    let call = "<tool_call>\n<function=read_file>\n<parameter=path>src/main.rs</parameter>\n</function>\n</tool_call>";
    let cases = [
        ("Here is the code:\n```rust\nfn f() {}\n```", ""),
        ("Here is the code:\n```rust\nfn f() {}\n```", " "),
        ("Here is the code:\n```rust\nfn f() {}\n```", "\t"),
        ("Here is the code:\n~~~python\nprint(1)\n~~~", ""),
        ("Here is the code:\n~~~python\nprint(1)\n~~~", "  "),
        ("Example:\n```\n<tool_call> literal prose example\n```", ""),
    ];
    for flavor in [Flavor::Checkpoint, Flavor::Qwen4] {
        for (prefix, sep) in cases {
            let full = format!("{prefix}{sep}{call}");
            let want_content = format!("{prefix}{sep}");
            for stream in [false, true] {
                let mut out = ToolOutput::new(flavor, req.clone(), stream, false).unwrap();
                let mut streamed_content = String::new();
                let mut streamed_args = String::new();
                let mut streamed_name = String::new();
                if stream {
                    for ch in full.chars() {
                        let piece = ch.to_string();
                        streamed_content.push_str(&out.feed(&piece).unwrap());
                        for delta in out.take_deltas() {
                            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_list) {
                                for item in calls {
                                    if let Some(f) = item.get("function") {
                                        if let Some(n) = f.get("name").and_then(Value::as_str) {
                                            streamed_name.push_str(n);
                                        }
                                        if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                                            streamed_args.push_str(a);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    streamed_content.push_str(&out.feed(&full).unwrap());
                }
                let (message, final_deltas, reason) = out.finish("stop").unwrap();
                for delta in final_deltas {
                    if let Some(calls) = delta.get("tool_calls").and_then(Value::as_list) {
                        for item in calls {
                            if let Some(f) = item.get("function") {
                                if let Some(n) = f.get("name").and_then(Value::as_str) {
                                    streamed_name.push_str(n);
                                }
                                if let Some(a) = f.get("arguments").and_then(Value::as_str) {
                                    streamed_args.push_str(a);
                                }
                            }
                        }
                    }
                }
                assert_eq!(reason, "tool_calls", "{flavor:?} stream={stream} prefix={prefix:?}");
                assert!(!out.fallback, "{flavor:?} stream={stream} fell back: {:?}", out.invalid);
                assert_eq!(
                    message.get("content").and_then(Value::as_str),
                    Some(want_content.as_str()),
                    "{flavor:?} stream={stream}"
                );
                assert_eq!(streamed_content, want_content, "{flavor:?} stream={stream}");
                let calls = message.get("tool_calls").and_then(Value::as_list).expect("tool_calls list");
                assert_eq!(calls.len(), 1, "{flavor:?} stream={stream}");
                let func = calls[0].get("function").unwrap();
                assert_eq!(func.get("name").and_then(Value::as_str), Some("read_file"));
                assert_eq!(func.get("arguments").and_then(Value::as_str), Some(r#"{"path":"src/main.rs"}"#));
                if stream {
                    assert_eq!(streamed_name, "read_file", "{flavor:?}");
                    assert_eq!(streamed_args, r#"{"path":"src/main.rs"}"#, "{flavor:?}");
                }
            }
        }
    }
}
