//! TDD, upstream Jinja2 parity, and streaming chunk-split property tests for Inkling 2 Mini (inkling2_loop).
//!
//! Fixture provenance: `tests/fixtures/inkling2_chat_template.jinja` is `chat_template.jinja` from
//! `thinkingmachines/Inkling-2-Mini` (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, Apache-2.0,
//! Thinking Machines Lab, Inc.).
use crucible_chat::inkling2::{
    self, Inkling2StreamParser, CONTENT_IMAGE, CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TEXT,
    CONTENT_THINKING, CONTENT_TOOL_ERROR, END_MESSAGE, EOS_TOKEN, EOS_TOKEN_ID, IMAGE_PLACEHOLDER,
    IMAGE_PLACEHOLDER_ID, MESSAGE_MODEL, PAD_TOKEN, PAD_TOKEN_ID, STOP_TOKEN_IDS,
};
use crucible_chat::pyjson;
use crucible_chat::template::{model_family, ChatTemplate, RenderOptions};
use crucible_chat::value::{Dict, Value};
use crucible_chat::Error;
use proptest::prelude::*;
use regex::Regex;
use std::collections::HashMap;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const INKLING2_TEMPLATE: &str = include_str!("fixtures/inkling2_chat_template.jinja");

fn inkling2_template() -> ChatTemplate {
    ChatTemplate::from_source_for_family(INKLING2_TEMPLATE, "inkling2", Dict::new()).unwrap()
}

fn json_val(s: &str) -> Value {
    pyjson::loads(s).unwrap()
}

fn json_list(s: &str) -> Vec<Value> {
    json_val(s).as_list().unwrap().to_vec()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-chat-inkling2-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Render using Python jinja2 3.x with Hugging Face transformers's tojson/raise_exception/generation setup.
fn python_jinja2_render(payload_json: &str) -> Option<String> {
    let script = r#"
import json, re, sys
try:
    import jinja2
except ImportError:
    sys.exit(42)

data = json.load(sys.stdin)
src = data["template"]
src = re.sub(r"\{%([-+]?)\s*(generation|endgeneration)\s*([-+]?)%\}", lambda m: "{%" + m.group(1) + (" if true " if m.group(2) == "generation" else " endif ") + m.group(3) + "%}", src)

env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
def raise_exception(msg):
    raise ValueError(str(msg))
def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["raise_exception"] = raise_exception
env.filters["tojson"] = tojson

tmpl = env.from_string(src)
out = tmpl.render(**data["context"])
sys.stdout.write(out)
"#;
    let mut child = Command::new("python3")
        .args(["-c", script])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    child.stdin.as_mut().unwrap().write_all(payload_json.as_bytes()).unwrap();
    let output = child.wait_with_output().unwrap();
    if output.status.code() == Some(42) {
        return None;
    }
    assert!(output.status.success(), "python3 jinja2 failed: {}", String::from_utf8_lossy(&output.stderr));
    Some(String::from_utf8(output.stdout).unwrap())
}

#[test]
fn special_token_constants_match_upstream() {
    assert_eq!(EOS_TOKEN, "<|content_model_end_sampling|>");
    assert_eq!(EOS_TOKEN_ID, 200_006);
    assert_eq!(STOP_TOKEN_IDS, [200_006]);
    assert_eq!(PAD_TOKEN, "<|endoftext|>");
    assert_eq!(PAD_TOKEN_ID, 199_999);
    assert_eq!(MESSAGE_MODEL, "<|message_model|>");
    assert_eq!(CONTENT_TEXT, "<|content_text|>");
    assert_eq!(CONTENT_IMAGE, "<|content_image|>");
    assert_eq!(CONTENT_TOOL_ERROR, "<|content_tool_error|>");
    assert_eq!(CONTENT_INVOKE_TOOL_TEXT, "<|content_invoke_tool_text|>");
    assert_eq!(IMAGE_PLACEHOLDER, "<|unused_200054|>");
    assert_eq!(IMAGE_PLACEHOLDER_ID, 200_054);
    assert_eq!(CONTENT_THINKING, "<|content_thinking|>");
    assert_eq!(CONTENT_INVOKE_TOOL_JSON, "<|content_invoke_tool_json|>");
    assert_eq!(END_MESSAGE, "<|end_message|>");
    assert_eq!(inkling2::special_token_id(EOS_TOKEN), Some(200_006));
    assert_eq!(inkling2::special_token_id(IMAGE_PLACEHOLDER), Some(200_054));
    assert_eq!(inkling2::special_token_id("<|unknown|>"), None);
}

#[test]
fn model_family_detects_inkling2_loop_and_loads_template() {
    let dir = temp_dir("detect");
    std::fs::write(dir.join("config.json"), r#"{"model_type": "inkling2_loop", "text_config": {"hidden_size": 2304}}"#)
        .unwrap();
    std::fs::write(dir.join("chat_template.jinja"), INKLING2_TEMPLATE).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token": "<|content_model_end_sampling|>", "pad_token": "<|endoftext|>"}"#,
    )
    .unwrap();
    assert_eq!(model_family(&dir), "inkling2");
    let loaded = ChatTemplate::load(&dir).unwrap();
    assert!(loaded.inkling2);
    assert!(!loaded.qwen4);
    assert!(!loaded.hy4);
    let _ = std::fs::remove_dir_all(&dir);

    let other = temp_dir("other");
    std::fs::write(other.join("config.json"), r#"{"model_type": "llama"}"#).unwrap();
    assert_eq!(model_family(&other), "other");
    let _ = std::fs::remove_dir_all(&other);
}

#[test]
fn reasoning_effort_mapping_covers_names_floats_and_errors() {
    let t = inkling2_template();
    let msgs = json_list(r#"[{"role": "user", "content": "hi"}]"#);

    let cases: &[(&str, bool, Option<&str>, &str, &str)] = &[
        ("thinking_off", false, None, "xhigh", "Thinking effort level: 0"),
        ("none", true, Some("none"), "high", "Thinking effort level: 0"),
        ("off_alias", true, Some("off"), "high", "Thinking effort level: 0"),
        ("minimal", true, Some("minimal"), "high", "Thinking effort level: 0.1"),
        ("low", true, Some("low"), "high", "Thinking effort level: 0.2"),
        ("medium", true, Some("medium"), "high", "Thinking effort level: 0.7"),
        ("high", true, Some("high"), "high", "Thinking effort level: 0.9"),
        ("xhigh", true, Some("xhigh"), "high", "Thinking effort level: 0.99"),
        ("max", true, Some("max"), "high", "Thinking effort level: 0.99"),
        ("float_mid", true, Some("0.45"), "high", "Thinking effort level: 0.45"),
        ("float_zero", true, Some("0.0"), "high", "Thinking effort level: 0"),
        ("float_top", true, Some("0.99"), "high", "Thinking effort level: 0.99"),
        ("default_fallback", true, None, "", "Thinking effort level: 0.9"),
    ];
    for &(label, enable_thinking, effort_word, reasoning_effort, expected) in cases {
        let opts = RenderOptions {
            enable_thinking,
            reasoning_effort: reasoning_effort.into(),
            effort_word: effort_word.map(str::to_string),
            ..Default::default()
        };
        let rendered = t.render(&msgs, &opts).unwrap_or_else(|e| panic!("{label}: {e}"));
        let want = format!(
            "<|message_system|><|content_text|>{expected}<|end_message|><|message_user|><|content_text|>hi<|end_message|>"
        );
        assert_eq!(rendered, want, "case {label}");
    }

    for bad in ["-0.01", "1.0", "1.5", "NaN", "inf", "-inf", "bogus_level"] {
        let opts = RenderOptions { enable_thinking: true, reasoning_effort: bad.into(), ..Default::default() };
        assert!(matches!(t.render(&msgs, &opts), Err(Error::Value(_))), "expected ValueError for {bad}");
    }
}

#[test]
fn canonicalizes_tool_calls_arguments_and_sorts_case_sensitively() {
    let t = inkling2_template();
    let tools = json_list(
        r#"[{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a record",
                "parameters": {"type": "object", "properties": {"b": {"type": "integer"}, "A": {"type": "string"}}}
            }
        }]"#,
    );
    let messages = json_list(
        r#"[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": [
                {"type": "text", "text": "Inspect this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
            ]},
            {
                "role": "assistant",
                "reasoning_content": "Need lookup first.",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": "{\"b\": 2, \"A\": \"hi\", \"a\": {\"z\": 1, \"a\": 2}, \"B\": true}"
                        }
                    }
                ]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "found 42"}
        ]"#,
    );
    let opts = RenderOptions { enable_thinking: true, reasoning_effort: "medium".into(), tools, ..Default::default() };
    let rendered = t.render(&messages, &opts).unwrap();

    // Case-sensitive dictsort puts "A", "B", "a", "b" (ASCII order), while nested object keeps insertion order {"z":1,"a":2}.
    assert!(
        rendered.contains(
            r#"<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"A":"hi","B":true,"a":{"z":1,"a":2},"b":2}}<|end_message|>"#
        ),
        "unexpected rendered tool call:\n{rendered}"
    );
    assert!(rendered.contains("<|content_image|><|unused_200054|><|end_message|>"));
    assert!(rendered.contains("<|message_tool|>lookup<|content_text|>found 42<|end_message|>"));
    assert!(rendered.contains("<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>"));
    assert!(rendered.contains("<|content_model_end_sampling|>"));
}

#[test]
fn rejects_malformed_or_non_object_tool_call_arguments_and_audio() {
    let t = inkling2_template();
    let opts = RenderOptions { enable_thinking: true, reasoning_effort: "high".into(), ..Default::default() };

    for bad_args in [r#"{not json"#, r#"[1, 2]"#, r#"42"#, r#""plain""#, r#"null"#] {
        let msgs = json_list(&format!(
            r#"[{{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "f", "arguments": {}}}}}]}}]"#,
            pyjson::dumps(&Value::str(bad_args))
        ));
        assert!(matches!(t.render(&msgs, &opts), Err(Error::Value(_))), "expected ValueError for args={bad_args}");
    }

    // Empty string arguments canonicalize to {}.
    let empty_args = json_list(
        r#"[{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "ping", "arguments": ""}}]}]"#,
    );
    let rendered = t.render(&empty_args, &opts).unwrap();
    assert!(rendered.contains(r#"{"name":"ping","args":{}}<|end_message|>"#));

    // Audio content rejected by upstream template.
    let audio = json_list(r#"[{"role": "user", "content": [{"type": "input_audio", "data": "abc"}]}]"#);
    assert!(matches!(t.render(&audio, &opts), Err(Error::Value(_))));

    // Image in system message rejected by upstream template.
    let sys_img = json_list(r#"[{"role": "system", "content": [{"type": "image"}]}]"#);
    assert!(matches!(t.render(&sys_img, &opts), Err(Error::Value(_))));
}

#[test]
fn matches_python_jinja2_bit_for_bit_across_scenarios() {
    let t = inkling2_template();
    let tools = json_list(
        r#"[
            {"type": "function", "function": {"name": "search", "description": "Search <docs> & café", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["q"]}}},
            {"type": "function", "function": {"name": "ping"}}
        ]"#,
    );

    struct Scenario {
        name: &'static str,
        msgs: Value,
        tools: Vec<Value>,
        enable_thinking: bool,
        rust_effort: &'static str,
        py_effort: Value,
        expected: &'static str,
    }

    let scenarios = vec![
        Scenario {
            name: "simple_user",
            msgs: json_val(r#"[{"role": "user", "content": "Hello, world!"}]"#),
            tools: vec![],
            enable_thinking: true,
            rust_effort: "high",
            py_effort: Value::Float(0.9),
            expected: concat!(
                "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>",
                "<|message_user|><|content_text|>Hello, world!<|end_message|>"
            ),
        },
        Scenario {
            name: "system_then_user_effort_off",
            msgs: json_val(
                r#"[{"role": "system", "content": "Sys A"}, {"role": "system", "content": "Sys B"}, {"role": "user", "content": "Go"}]"#,
            ),
            tools: vec![],
            enable_thinking: false,
            rust_effort: "xhigh",
            py_effort: Value::Float(0.0),
            expected: concat!(
                "<|message_system|><|content_text|>Sys A<|end_message|>",
                "<|message_system|><|content_text|>Sys B<|end_message|>",
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>",
                "<|message_user|><|content_text|>Go<|end_message|>"
            ),
        },
        Scenario {
            name: "system_only_emits_trailing_effort",
            msgs: json_val(r#"[{"role": "system", "content": "Only system"}]"#),
            tools: vec![],
            enable_thinking: true,
            rust_effort: "low",
            py_effort: Value::Float(0.2),
            expected: concat!(
                "<|message_system|><|content_text|>Only system<|end_message|>",
                "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
            ),
        },
        Scenario {
            name: "empty_messages_emits_effort",
            msgs: json_val(r#"[]"#),
            tools: vec![],
            enable_thinking: true,
            rust_effort: "minimal",
            py_effort: Value::Float(0.1),
            expected: "<|message_system|><|content_text|>Thinking effort level: 0.1<|end_message|>",
        },
        Scenario {
            name: "multiturn_tools_images_and_dictsort",
            msgs: json_val(
                r#"[
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": [
                        {"type": "input_text", "text": "Look at <tag> & café"},
                        {"type": "input_image"},
                        "plain string part"
                    ]},
                    {
                        "role": "assistant",
                        "reasoning_content": "Step 1\nStep 2",
                        "content": "",
                        "tool_calls": [
                            {"id": "tc_1", "type": "function", "function": {"name": "search", "arguments": "{\"z\":1,\"A\":\"<hi>\",\"a\":{\"k2\":2,\"k1\":1},\"B\":false}"}},
                            {"id": "tc_2", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                        ]
                    },
                    {"role": "tool", "tool_call_id": "tc_1", "content": [{"type": "text", "text": "result"}, {"type": "image"}]},
                    {"role": "tool", "name": "ping", "content": "pong"},
                    {"role": "assistant", "content": "Done!"},
                    {"role": "user", "content": "Thanks"}
                ]"#,
            ),
            tools,
            enable_thinking: true,
            rust_effort: "0.35",
            py_effort: Value::Float(0.35),
            expected: concat!(
                r#"<|message_system|>tool_declare<|content_xml|>[{"description":"Search <docs> & café","name":"search","parameters":{"properties":{"limit":{"type":"integer"},"q":{"type":"string"}},"required":["q"],"type":"object"},"type":"function"},{"description":"","name":"ping","parameters":{},"type":"function"}]<|end_message|>"#,
                "<|message_system|><|content_text|>You are helpful.<|end_message|>",
                "<|message_system|><|content_text|>Thinking effort level: 0.35<|end_message|>",
                "<|message_user|><|content_text|>Look at <tag> & café<|end_message|>",
                "<|message_user|><|content_image|><|unused_200054|><|end_message|>",
                "<|message_user|><|content_text|>plain string part<|end_message|>",
                "<|message_model|><|content_thinking|>Step 1\nStep 2<|end_message|>",
                r#"<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"A":"<hi>","B":false,"a":{"k2":2,"k1":1},"z":1}}<|end_message|>"#,
                r#"<|message_model|>ping<|content_invoke_tool_json|>{"name":"ping","args":{}}<|end_message|>"#,
                "<|content_model_end_sampling|>",
                "<|message_tool|>search<|content_text|>result<|end_message|>",
                "<|message_tool|>search<|content_image|><|unused_200054|><|end_message|>",
                "<|message_tool|>ping<|content_text|>pong<|end_message|>",
                "<|message_model|><|content_text|>Done!<|end_message|><|content_model_end_sampling|>",
                "<|message_user|><|content_text|>Thanks<|end_message|>"
            ),
        },
    ];

    let mut checked_python = 0usize;
    for sc in scenarios {
        let msgs = sc.msgs.as_list().unwrap().to_vec();
        let opts = RenderOptions {
            enable_thinking: sc.enable_thinking,
            reasoning_effort: sc.rust_effort.into(),
            tools: sc.tools.clone(),
            ..Default::default()
        };
        let rust_out = t.render(&msgs, &opts).unwrap_or_else(|e| panic!("{}: {e}", sc.name));
        assert_eq!(rust_out, sc.expected, "golden mismatch in scenario {}", sc.name);

        // Prepare canonicalized messages for Python jinja2 (matching upstream requirement).
        let canonical_msgs = inkling2::canonicalize_messages(&msgs).unwrap();
        let mut ctx = Dict::new();
        ctx.insert("messages".into(), Value::List(canonical_msgs));
        ctx.insert("tools".into(), Value::List(sc.tools));
        ctx.insert("reasoning_effort".into(), sc.py_effort);
        let mut payload = Dict::new();
        payload.insert("template".into(), Value::str(INKLING2_TEMPLATE));
        payload.insert("context".into(), Value::Dict(ctx));
        if let Some(py_out) = python_jinja2_render(&pyjson::dumps(&Value::Dict(payload))) {
            assert_eq!(rust_out, py_out, "mismatch vs Python jinja2 in scenario {}", sc.name);
            checked_python += 1;
        }
    }
    eprintln!("python_jinja2_checked={checked_python}");
    assert!(checked_python == 0 || checked_python == 5);
}

#[test]
fn stream_parser_parses_thinking_text_tool_calls_and_eos() {
    let raw = concat!(
        "<|message_model|><|content_thinking|>  keep leading spaces\nline 2<|end_message|>",
        "<|message_model|><|content_text|>Hello <world>!<|end_message|>",
        "<|message_model|>get_weather<|content_invoke_tool_json|>",
        r#"{"name":"get_weather","args":{"city":"Austin","units":"F"}}"#,
        "<|end_message|>",
        "<|message_model|><|content_tool_error|>warning note<|end_message|>",
        "<|message_model|><|content_invoke_tool_text|>raw tool text<|end_message|>",
        "<|content_model_end_sampling|>TRAILING_MUST_BE_IGNORED"
    );

    let mut parser = Inkling2StreamParser::new();
    let d1 = parser.feed(raw);
    assert!(parser.stopped());
    let done = parser.finish("stop");
    assert_eq!(d1.reasoning_content, "  keep leading spaces\nline 2");
    assert_eq!(d1.content, "Hello <world>!warning noteraw tool text");
    assert_eq!(d1.tool_calls.len(), 1);
    assert_eq!(done.finish_reason, "tool_calls");
    assert!(done.malformed.is_empty());
    assert_eq!(done.reasoning_content, "  keep leading spaces\nline 2");
    assert_eq!(done.content, "Hello <world>!warning noteraw tool text");
    assert_eq!(done.tool_calls.len(), 1);
    let tc = &done.tool_calls[0];
    assert_eq!(tc.get("type").and_then(Value::as_str), Some("function"));
    assert_eq!(tc.get("function").and_then(|f| f.get("name")).and_then(Value::as_str), Some("get_weather"));
    assert_eq!(
        tc.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str),
        Some(r#"{"city":"Austin","units":"F"}"#)
    );
}

#[test]
fn stream_parser_handles_token_id_eos_and_malformed_tool_json() {
    // Token-ID EOS without text stops cleanly and ignores trailing text.
    let mut p = Inkling2StreamParser::new();
    let d1 = p.feed_token(None, "<|content_thinking|>thought<|end_message|><|content_text|>answer");
    assert_eq!(d1.reasoning_content, "thought");
    assert_eq!(d1.content, "answer");
    let d2 = p.feed_token(Some(EOS_TOKEN_ID), "");
    assert!(p.stopped());
    assert!(d2.content.is_empty());
    let d3 = p.feed_token(None, "ignored after eos");
    assert!(d3.content.is_empty());
    let res = p.finish("length");
    assert_eq!(res.finish_reason, "stop");
    assert_eq!(res.content, "answer");

    // Malformed tool JSON is recorded explicitly and never panics.
    let mut bad = Inkling2StreamParser::new();
    let _ = bad.feed(
        "<|message_model|>broken<|content_invoke_tool_json|>{bad json<|end_message|><|content_model_end_sampling|>",
    );
    let res = bad.finish("stop");
    assert!(res.tool_calls.is_empty());
    assert_eq!(res.malformed.len(), 1);
    assert_eq!(res.finish_reason, "stop");

    // finish() is idempotent even when called mid-tool-json or with upstream "length".
    let mut cut = Inkling2StreamParser::new();
    let _ = cut.feed("<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\"");
    let first = cut.finish("length");
    let second = cut.finish("length");
    assert_eq!(first.malformed.len(), 1);
    assert_eq!(second.malformed.len(), 1);
    assert_eq!(first.finish_reason, "length");
    assert_eq!(second.finish_reason, "length");
}

#[test]
fn stream_parser_with_ignore_eos_continues_past_eos_tokens_and_literal_markers() {
    const EOS: Option<u32> = Some(EOS_TOKEN_ID);
    for (id, end) in [(EOS, ""), (EOS, EOS_TOKEN), (None, EOS_TOKEN)] {
        let mut normal = Inkling2StreamParser::new();
        assert_eq!(normal.feed("<|message_model|><|content_text|>hi").content, "hi");
        let _ = normal.feed_token(id, end);
        assert!(normal.stopped(), "{id:?} {end:?}");
        assert!(normal.feed(" dropped").content.is_empty(), "{id:?} {end:?}");
    }

    let lossy = format!("\u{FFFD}{EOS_TOKEN}");
    let pieces = [
        // An end token shows no text. The same text from another token is part of the output.
        (EOS, ""),
        (EOS, EOS_TOKEN),
        (None, MESSAGE_MODEL),
        (EOS, EOS_TOKEN),
        (None, CONTENT_THINKING),
        (None, "plan"),
        (EOS, EOS_TOKEN),
        (None, " more "),
        (EOS, lossy.as_str()),
        (None, EOS_TOKEN),
        (None, END_MESSAGE),
        (None, EOS_TOKEN),
        (None, MESSAGE_MODEL),
        (None, EOS_TOKEN),
        (None, MESSAGE_MODEL),
        (None, CONTENT_TEXT),
        (None, "Hello"),
        (EOS, ""),
        (None, EOS_TOKEN),
        (None, " world"),
        (None, END_MESSAGE),
        (None, MESSAGE_MODEL),
        (None, CONTENT_INVOKE_TOOL_JSON),
        (None, r#"{"name":"read","args":{"path":"a"#),
        (EOS, EOS_TOKEN),
        (EOS, ""),
        (None, EOS_TOKEN),
        (None, r#".txt"}}"#),
        (None, END_MESSAGE),
        (None, MESSAGE_MODEL),
        (None, CONTENT_TEXT),
        (None, "done"),
    ];
    for by_char in [false, true] {
        let mut parser = Inkling2StreamParser::new().with_ignore_eos(true);
        let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), vec![]);
        let mut feed = |id: Option<u32>, text: &str| {
            let delta = parser.feed_token(id, text);
            reasoning.push_str(&delta.reasoning_content);
            content.push_str(&delta.content);
            calls.extend(delta.tool_calls);
        };
        for (id, text) in pieces {
            if by_char && id.is_none() {
                text.split_inclusive(|_: char| true).for_each(|c| feed(id, c));
            } else {
                feed(id, text);
            }
        }
        assert!(!parser.stopped(), "by_char {by_char}");
        let done = parser.finish("length");
        assert_eq!(done.finish_reason, "length");
        assert!(done.malformed.is_empty(), "{:?}", done.malformed);
        assert_eq!(reasoning + &done.tail_reasoning_content, format!("plan more \u{FFFD}{EOS_TOKEN}"));
        let expected = format!("{EOS_TOKEN}{MESSAGE_MODEL}{EOS_TOKEN}Hello{EOS_TOKEN} worlddone");
        assert_eq!(content + &done.tail_content, expected, "by_char {by_char}");
        assert_eq!((calls.len(), done.tool_calls.len()), (1, 1));
        let arguments = done.tool_calls[0].get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str);
        assert_eq!(arguments, Some(format!(r#"{{"path":"a{EOS_TOKEN}.txt"}}"#).as_str()));
    }

    // Marker text as the last text of a reply goes out at once: a token limit would drop a held partial tag.
    let mut last = Inkling2StreamParser::new().with_ignore_eos(true);
    assert_eq!(last.feed(&format!("{CONTENT_TEXT}hi{END_MESSAGE}{EOS_TOKEN}")).content, format!("hi{EOS_TOKEN}"));
    assert_eq!(last.finish("length").content, format!("hi{EOS_TOKEN}"));
}

#[test]
fn tool_choice_none_and_required_work_with_inkling2_template() {
    let t = inkling2_template();
    let tools = json_list(r#"[{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}]"#);
    let msgs = json_list(r#"[{"role": "user", "content": "hi"}]"#);

    let none_opts = RenderOptions {
        enable_thinking: true,
        reasoning_effort: "low".into(),
        tools: tools.clone(),
        tool_choice: Value::str("none"),
        ..Default::default()
    };
    let none_out = t.render(&msgs, &none_opts).unwrap();
    assert!(!none_out.contains("tool_declare"));

    let req_opts = RenderOptions {
        enable_thinking: true,
        reasoning_effort: "low".into(),
        tools,
        tool_choice: Value::str("required"),
        ..Default::default()
    };
    let req_out = t.render(&msgs, &req_opts).unwrap();
    assert!(req_out.contains("tool_declare"));
    assert!(req_out.contains("Call one of the available tools."));
}

#[test]
fn stream_parser_byte_by_byte_matches_single_chunk_on_edge_cases() {
    let samples = [
        concat!(
            "<|message_model|><|content_thinking|>αβγ<|end_message|>",
            "<|message_model|><|content_text|>Hello <|end_mess not closed<|end_message|>",
            "<|message_model|>fn_a<|content_invoke_tool_json|>{\"name\":\"fn_a\",\"args\":{\"x\":1}}<|end_message|>",
            "<|message_model|>fn_b<|content_invoke_tool_json|>{\"name\":\"fn_b\",\"args\":{}}<|end_message|>",
            "<|content_model_end_sampling|>ignored"
        ),
        "<|content_thinking|>no header thinking<|end_message|><|content_text|>no header text<|end_message|>",
        "plain fallback <tag> <|bad<|content_text|>real text<|end_message|>",
        "é😀<|content_thinking|>αβγ<|end_message|>😀<|content_text|>ok<|end_message|>",
        "<|message_model|>fake_hdr<not_a_tag><|content_text|>after<|end_message|>",
        "<|message_model|>unterminated_tool<|content_invoke_tool_json|>{\"name\":\"x\",\"args\":{",
        "<|content_thinking|>cut mid thinking<|end_mes",
    ];

    for sample in samples {
        let one = run_stream(&[sample.to_string()]);
        let chars: Vec<String> = sample.chars().map(|c| c.to_string()).collect();
        let many = run_stream(&chars);
        assert_eq!(one, many, "char-by-char mismatch on sample: {sample:?}");
    }

    // Long `<|message_model|>` header exceeding MAX_HEADER_NAME_BYTES must also stay chunk-split invariant.
    let long_hdr = format!("<|message_model|>{}<|content_text|>tail<|end_message|>", "a".repeat(300));
    let one = run_stream(std::slice::from_ref(&long_hdr));
    let chars: Vec<String> = long_hdr.chars().map(|c| c.to_string()).collect();
    let many = run_stream(&chars);
    assert_eq!(one, many);
    assert!(one.final_content.ends_with("tail"));
}

#[test]
fn canonicalize_reasoning_effort_handles_json_types() {
    assert_eq!(pyjson::dumps(&inkling2::canonicalize_reasoning_effort(&Value::Null).unwrap()), "0.9");
    assert_eq!(pyjson::dumps(&inkling2::canonicalize_reasoning_effort(&Value::Int(0)).unwrap()), "0.0");
    assert_eq!(pyjson::dumps(&inkling2::canonicalize_reasoning_effort(&Value::Float(0.42)).unwrap()), "0.42");
    assert_eq!(pyjson::dumps(&inkling2::canonicalize_reasoning_effort(&Value::str("medium")).unwrap()), "0.7");
    assert!(matches!(inkling2::canonicalize_reasoning_effort(&Value::Bool(true)), Err(Error::Value(_))));
    assert!(matches!(inkling2::canonicalize_reasoning_effort(&Value::Float(f64::NAN)), Err(Error::Value(_))));
    assert!(matches!(inkling2::canonicalize_reasoning_effort(&Value::Float(1.0)), Err(Error::Value(_))));
    // L1: Value::Big must report the range error (or 0.0 for "0"), never "got int".
    assert_eq!(pyjson::dumps(&inkling2::canonicalize_reasoning_effort(&Value::Big("0".into())).unwrap()), "0.0");
    let big_err = inkling2::canonicalize_reasoning_effort(&Value::Big("100000000000000000000".into())).unwrap_err();
    assert_eq!(big_err, Error::Value("reasoning_effort must be in [0.0, 0.99]".into()));
    // L1: bogus effort strings are rejected even when enable_thinking == false.
    assert!(matches!(inkling2::map_reasoning_effort(false, Some("bogus"), "high"), Err(Error::Value(_))));
    assert!(matches!(inkling2::map_reasoning_effort(false, Some("1.5"), "high"), Err(Error::Value(_))));
}

#[test]
fn review_r1_h1_tool_json_scales_linearly_on_large_payload() {
    // 160 KB valid tool-call payload fed in 4-byte chunks must stay linear and match single-chunk parsing.
    let big_val = "abcd".repeat(40_000);
    let full = format!(
        r#"<|message_model|>write_file<|content_invoke_tool_json|>{{"name":"write_file","args":{{"body":"{big_val}"}}}}<|end_message|><|content_model_end_sampling|>"#
    );
    let mut parser = Inkling2StreamParser::new();
    let start = std::time::Instant::now();
    for chunk in full.as_bytes().chunks(4) {
        let s = std::str::from_utf8(chunk).unwrap();
        let _ = parser.feed(s);
    }
    let finished = parser.finish("stop");
    let elapsed = start.elapsed();
    assert!(finished.malformed.is_empty());
    assert_eq!(finished.tool_calls.len(), 1);
    assert_eq!(finished.finish_reason, "tool_calls");
    assert!(
        elapsed < std::time::Duration::from_millis(500),
        "ToolJson 160 KB in 4-byte chunks took {:?} (expected linear O(N) time)",
        elapsed
    );

    // Also verify unclosed 128 KB ToolJson payload with multi-byte UTF-8 remains fast and invariant.
    let unclosed = format!("<|content_invoke_tool_json|>{}", "éa".repeat(45_000));
    let mut p2 = Inkling2StreamParser::new();
    let t2 = std::time::Instant::now();
    let mut idx = 0;
    while idx < unclosed.len() {
        let mut next = (idx + 5).min(unclosed.len());
        while next < unclosed.len() && !unclosed.is_char_boundary(next) {
            next += 1;
        }
        let _ = p2.feed(&unclosed[idx..next]);
        idx = next;
    }
    let f2 = p2.finish("length");
    assert_eq!(f2.malformed.len(), 1);
    assert_eq!(f2.finish_reason, "length");
    assert!(t2.elapsed() < std::time::Duration::from_millis(500), "unclosed ToolJson took {:?}", t2.elapsed());
}

#[test]
fn review_r1_h2_dictsort_float_and_tojson_match_python_jinja2() {
    let render = |src: &str, msg: &str| {
        let t = ChatTemplate::from_source_for_family(src, "other", Dict::new()).unwrap();
        t.render(&[json_val(msg)], &RenderOptions::default())
    };

    // Repro 1: positional dictsort(true)
    assert_eq!(
        render(
            "{% for k, v in messages[0].d | dictsort(true) %}{{ k }}={{ v }};{% endfor %}",
            r#"{"d": {"b": 1, "A": 2, "a": 3}}"#
        )
        .unwrap(),
        "A=2;a=3;b=1;"
    );
    // Repro 2: positional dictsort(false, 'value')
    assert_eq!(
        render(
            "{% for k, v in messages[0].d | dictsort(false, 'value') %}{{ k }}={{ v }};{% endfor %}",
            r#"{"d": {"a": 10, "b": 2, "c": 5}}"#
        )
        .unwrap(),
        "b=2;c=5;a=10;"
    );
    // Repro 3: float(default=1.5) keyword arg
    assert_eq!(render("{{ 'abc' | float(default=1.5) }}", "{}").unwrap(), "1.5");
    // Repro 4: dictsort(by='value') preserves exact >2^53 integer order
    assert_eq!(
        render(
            "{% for k, v in messages[0].d | dictsort(by='value') %}{{ k }}={{ v }};{% endfor %}",
            r#"{"d": {"hi": 9007199254740993, "lo": 9007199254740992}}"#
        )
        .unwrap(),
        "lo=9007199254740992;hi=9007199254740993;"
    );
    // Repro 5: dictsort(by='value') compares lists element-by-element
    assert_eq!(
        render(
            "{% for k, v in messages[0].d | dictsort(by='value') %}{{ k }}={{ v }};{% endfor %}",
            r#"{"d": {"ten": [10], "two": [2]}}"#
        )
        .unwrap(),
        "two=[2];ten=[10];"
    );
    // Repro 6: dictsort(by='value') errors on incomparable mixed types and None
    assert!(render(
        "{% for k, v in messages[0].d | dictsort(by='value') %}{{ k }}={{ v }};{% endfor %}",
        r#"{"d": {"a": 1, "b": "x"}}"#
    )
    .is_err());
    assert!(render(
        "{% for k, v in messages[0].d | dictsort(by='value') %}{{ k }}={{ v }};{% endfor %}",
        r#"{"d": {"a": null, "b": "x"}}"#
    )
    .is_err());
    // Repro 7: Python underscore float literal
    assert_eq!(render("{{ '1_000.5' | float }}", "{}").unwrap(), "1000.5");
    assert_eq!(render("{{ '1__0' | float(default=2.5) }}", "{}").unwrap(), "2.5");
    assert_eq!(render("{{ '1_.5' | float(default=2.5) }}", "{}").unwrap(), "2.5");
    // Mixed positional + keyword arguments and duplicate-argument rejection
    assert_eq!(
        render(
            "{% for k, v in messages[0].d | dictsort(true, reverse=true) %}{{ k }}={{ v }};{% endfor %}",
            r#"{"d": {"b": 1, "A": 2, "a": 3}}"#
        )
        .unwrap(),
        "b=1;a=3;A=2;"
    );
    assert!(render("{{ messages[0].d | dictsort(true, case_sensitive=false) }}", r#"{"d": {"a": 1}}"#).is_err());
    assert!(render("{{ 'x' | float(1.0, default=2.0) }}", "{}").is_err());
    // L2: positional tojson(true) and mixed positional + keyword
    assert_eq!(render(r#"{{ messages[0].s | tojson(true) }}"#, r#"{"s": "é"}"#).unwrap(), r#""\u00e9""#);
    assert_eq!(
        render(r#"{{ messages[0].d | tojson(true, sort_keys=true) }}"#, r#"{"d": {"b": "é", "a": 1}}"#).unwrap(),
        r#"{"a": 1, "b": "\u00e9"}"#
    );
    assert!(render(r#"{{ messages[0].s | tojson(true, ensure_ascii=false) }}"#, r#"{"s": "é"}"#).is_err());
}

#[test]
fn length_discards_every_partial_header_between_inkling_calls() {
    let first = r#"<|content_text|>ok<|end_message|><|content_invoke_tool_json|>{"name":"ping"}<|end_message|>"#;
    let header = format!("{MESSAGE_MODEL}ping{CONTENT_INVOKE_TOOL_JSON}");
    for end in (0..header.len()).rev() {
        for split in 0..=end {
            let mut parser = Inkling2StreamParser::new();
            parser.feed(first);
            parser.feed(&header[..split]);
            parser.feed(&header[split..end]);
            let result = parser.finish("length");
            assert_eq!(result.content, "ok", "cut {end} split {split}");
            assert!(result.tail_content.is_empty(), "cut {end} split {split}");
            assert_eq!(result.finish_reason, "length");
            assert_eq!(parser.finish("stop").finish_reason, "length");
        }
    }
    let mut body = Inkling2StreamParser::new();
    body.feed("<|content_text|>x <");
    assert_eq!(body.finish("length").content, "x <");
}

#[test]
fn review_r1_m1_finish_preserves_length_on_truncated_tool_and_caches_reason() {
    // Repro 1: valid call followed by truncated call at max_tokens -> finish_reason == "length"
    let mut p = Inkling2StreamParser::new();
    let _ = p.feed(
        r#"<|message_model|>f1<|content_invoke_tool_json|>{"name":"f1","args":{}}<|end_message|><|message_model|>f2<|content_invoke_tool_json|>{"name":"f2","args":{"x":"#,
    );
    let r1 = p.finish("length");
    assert_eq!(r1.tool_calls.len(), 1);
    assert_eq!(r1.malformed.len(), 1);
    assert_eq!(r1.finish_reason, "length");

    // Repro 2: repeat finish() with different upstream_reason stays idempotent
    let mut p2 = Inkling2StreamParser::new();
    let _ = p2.feed("<|content_text|>hi");
    let first = p2.finish("length");
    let second = p2.finish("stop");
    assert_eq!(first.finish_reason, "length");
    assert_eq!(second.finish_reason, "length");
}

#[test]
fn review_r1_m2_rejects_non_finite_and_duplicate_keys_in_tool_arguments() {
    let t = inkling2_template();
    let opts = RenderOptions { enable_thinking: true, reasoning_effort: "high".into(), ..Default::default() };
    for bad in [r#"{"a": NaN}"#, r#"{"a": Infinity}"#, r#"{"a": 1e999}"#, r#"{"a": 1, "a": 2}"#] {
        let msgs = json_list(&format!(
            r#"[{{"role": "assistant", "content": "", "tool_calls": [{{"id": "c1", "type": "function", "function": {{"name": "f", "arguments": {}}}}}]}}]"#,
            pyjson::dumps(&Value::str(bad))
        ));
        assert!(matches!(t.render(&msgs, &opts), Err(Error::Value(_))), "expected ValueError for {bad}");
    }

    // Overflowing float in ignored top-level key of streamed tool JSON is also rejected.
    let mut p = Inkling2StreamParser::new();
    let _ = p.feed(
        r#"<|message_model|>f<|content_invoke_tool_json|>{"name":"f","args":{},"extra":1e999}<|end_message|><|content_model_end_sampling|>"#,
    );
    let done = p.finish("stop");
    assert!(done.tool_calls.is_empty());
    assert_eq!(done.malformed.len(), 1);
}

#[test]
fn template_dictsort_and_tojson_separators_edge_cases() {
    let mut d = Dict::new();
    d.insert("b".into(), Value::Int(10));
    d.insert("A".into(), Value::Int(2));
    d.insert("a".into(), Value::Int(3));
    d.insert("B".into(), Value::Int(4));
    let mut ctx = Dict::new();
    ctx.insert("d".into(), Value::Dict(d));
    let t = ChatTemplate::from_source_for_family(
        "{% set d = messages[0].d %}{% for k, v in d | dictsort(case_sensitive=true) %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d | dictsort(case_sensitive=false) %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d | dictsort(case_sensitive=true, reverse=true) %}{{ k }}={{ v }};{% endfor %}|{% for k, v in d | dictsort(by='value') %}{{ k }}={{ v }};{% endfor %}|{{ d | tojson(sort_keys=true, separators=(\",\", \":\")) }}",
        "other",
        Dict::new(),
    )
    .unwrap();
    let rendered = t.render(&[Value::Dict(ctx)], &RenderOptions::default()).unwrap();
    assert_eq!(
        rendered,
        r#"A=2;B=4;a=3;b=10;|A=2;a=3;b=10;B=4;|b=10;a=3;B=4;A=2;|A=2;a=3;B=4;b=10;|{"A":2,"B":4,"a":3,"b":10}"#
    );
}

#[derive(Debug, PartialEq, Eq)]
struct StreamRun {
    streamed_reasoning: String,
    streamed_content: String,
    streamed_tool_deltas: String,
    final_reasoning: String,
    final_content: String,
    final_tool_calls: String,
    malformed: Vec<String>,
    finish_reason: String,
    stopped: bool,
}

fn normalize_ids(text: &str) -> String {
    let re = Regex::new("call_[0-9a-f]{32}").unwrap();
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut out = String::new();
    let mut last = 0;
    for m in re.find_iter(text) {
        out.push_str(&text[last..m.start()]);
        let next = seen.len();
        let idx = *seen.entry(m.as_str().to_string()).or_insert(next);
        out.push_str(&format!("call_#{idx}"));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

fn run_stream(pieces: &[String]) -> StreamRun {
    run_stream_with(pieces, false)
}

fn run_stream_with(pieces: &[String], ignore_eos: bool) -> StreamRun {
    let mut parser = Inkling2StreamParser::new().with_ignore_eos(ignore_eos);
    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut streamed_deltas: Vec<Value> = Vec::new();
    for piece in pieces {
        let delta = parser.feed(piece);
        streamed_reasoning.push_str(&delta.reasoning_content);
        streamed_content.push_str(&delta.content);
        streamed_deltas.extend(delta.tool_calls);
    }
    let stopped = parser.stopped();
    let finished = parser.finish("stop");
    // Streamed deltas plus finish flush must match final accumulated strings.
    let mut combined_reasoning = streamed_reasoning.clone();
    combined_reasoning.push_str(&finished.tail_reasoning_content);
    let mut combined_content = streamed_content.clone();
    combined_content.push_str(&finished.tail_content);
    assert_eq!(combined_reasoning, finished.reasoning_content);
    assert_eq!(combined_content, finished.content);
    let mut all_deltas = streamed_deltas;
    all_deltas.extend(finished.tail_tool_calls.clone());

    let deltas_json = normalize_ids(&pyjson::dumps(&Value::List(all_deltas)));
    let calls_json = normalize_ids(&pyjson::dumps(&Value::List(finished.tool_calls)));
    StreamRun {
        streamed_reasoning: combined_reasoning,
        streamed_content: combined_content,
        streamed_tool_deltas: deltas_json,
        final_reasoning: finished.reasoning_content,
        final_content: finished.content,
        final_tool_calls: calls_json,
        malformed: finished.malformed,
        finish_reason: finished.finish_reason,
        stopped,
    }
}

const STREAM_PIECES: &[&str] = &[
    "Hello ",
    "\n",
    "  ",
    "é",
    "😀",
    "<",
    "<|",
    "<|end_mes",
    "<|content_",
    "<|message_model|>",
    "get_weather",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
    "<|content_invoke_tool_json|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    r#"{"name":"get_weather","args":{"city":"Austin","n":1}}"#,
    r#"{"name":"ping","args":{}}"#,
    r#"{"name":"bad""#,
    "<|message_model|>bad_hdr<foo>",
    "<|message_model|><|end_message|>",
    "<|message_model|><|content_model_end_sampling|>",
    "<|message_model|><|content_thinking|>plan<|end_message|><|message_model|><|content_text|>ans<|end_message|>",
];

fn stream_text() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::sample::select(STREAM_PIECES), 0..14).prop_map(|parts| parts.concat())
}

fn split_chars(text: &str, cuts: &[f64]) -> Vec<String> {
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

proptest! {
    #![proptest_config(ProptestConfig { cases: 768, ..ProptestConfig::default() })]

    #[test]
    fn inkling2_stream_parser_is_chunk_split_invariant(
        text in stream_text(),
        cuts in prop::collection::vec(0.0f64..1.0, 0..16),
        ignore_eos in any::<bool>(),
    ) {
        let pieces = split_chars(&text, &cuts);
        let one = run_stream_with(std::slice::from_ref(&text), ignore_eos);
        let many = run_stream_with(&pieces, ignore_eos);
        prop_assert_eq!(&one, &many);
        if ignore_eos {
            // The end marker is then text like any other unknown tag.
            let plain = |text: &str| text.replace(EOS_TOKEN, "<|other|>");
            let other = run_stream(&[plain(&text)]);
            prop_assert!(!one.stopped);
            prop_assert_eq!(plain(&one.final_reasoning), other.final_reasoning);
            prop_assert_eq!(plain(&one.final_content), other.final_content);
            prop_assert_eq!(plain(&one.final_tool_calls), other.final_tool_calls);
            prop_assert_eq!(one.malformed.len(), other.malformed.len());
            prop_assert_eq!(one.finish_reason, other.finish_reason);
        }
    }
}

#[test]
fn length_flushes_ordinary_prose_between_headers_and_holds_partial_tags() {
    let prose = "ordinary prose after the model header";
    let text = format!("{MESSAGE_MODEL}{prose}");
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
    for split in bounds {
        let mut parser = Inkling2StreamParser::new();
        let first = parser.feed(&text[..split]);
        let second = parser.feed(&text[split..]);
        let mut streamed = String::new();
        streamed.push_str(&first.content);
        streamed.push_str(&second.content);
        let done = parser.finish("length");
        assert_eq!(done.content, prose, "split {split}");
        assert_eq!(done.finish_reason, "length", "split {split}");
        streamed.push_str(&done.tail_content);
        assert_eq!(streamed, prose, "split {split}");
    }
    for tag in [
        "<",
        "<|",
        "<|content_",
        "<|content_invoke_tool_jso",
        "<|content_thinking",
        "<|content_tool_err",
        "<|content_model_end_sam",
        "<|end_mess",
        "<|message_mod",
    ] {
        let text = format!("{MESSAGE_MODEL}plain words{tag}");
        let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).chain([text.len()]).collect();
        for split in bounds {
            let mut parser = Inkling2StreamParser::new();
            let first = parser.feed(&text[..split]);
            let second = parser.feed(&text[split..]);
            let mut streamed = String::new();
            streamed.push_str(&first.content);
            streamed.push_str(&second.content);
            let done = parser.finish("length");
            streamed.push_str(&done.tail_content);
            assert_eq!(done.content, "plain words", "tag {tag} split {split}");
            assert_eq!(streamed, "plain words", "tag {tag} split {split}");
            assert!(!done.content.contains("<|"), "leaked a partial tag: {}", done.content);
        }
    }
    for tag in ["<", "<|", "<|content_", "<|message_mod", "<|end_mess"] {
        let mut parser = Inkling2StreamParser::new();
        let _ = parser.feed(&format!("<|content_text|>ok<|end_message|>{tag}"));
        let done = parser.finish("length");
        assert_eq!(done.content, "ok", "tag {tag}");
    }
    let mut marker = Inkling2StreamParser::new();
    let _ = marker.feed(MESSAGE_MODEL);
    let done = marker.finish("length");
    assert!(done.content.is_empty());
    assert!(done.tail_content.is_empty());

    let prose = "plain words é😀";
    for suffix in ["", "<", "<|content_", "<|end_mess", "<|content_model_end_sam"] {
        let text = format!("{MESSAGE_MODEL}{prose}{suffix}");
        for width in [1usize, 2, 3, 5, 11] {
            let mut parser = Inkling2StreamParser::new();
            let chars: Vec<char> = text.chars().collect();
            let mut streamed = String::new();
            for chunk in chars.chunks(width) {
                let piece: String = chunk.iter().collect();
                streamed.push_str(&parser.feed(&piece).content);
            }
            let done = parser.finish("length");
            assert_eq!(done.content, prose, "suffix {suffix:?} width {width}");
            streamed.push_str(&done.tail_content);
            assert_eq!(streamed, prose, "suffix {suffix:?} width {width}");
            let again = parser.finish("length");
            assert_eq!(again.content, prose);
            assert!(again.tail_content.is_empty());
        }
    }
}

#[test]
fn message_model_ordinary_lt_prose_strips_marker_while_fake_header_keeps_parity() {
    // Ordinary prose with `<` after `<|message_model|>` strips the marker across all chunk splits.
    for (input, expected) in [
        (format!("{CONTENT_TEXT}ok{END_MESSAGE}{MESSAGE_MODEL}x < y and z"), "okx < y and z"),
        (format!("{CONTENT_TEXT}ok{END_MESSAGE}{MESSAGE_MODEL}x < y <|content_th"), "okx < y "),
    ] {
        let bounds: Vec<usize> = input.char_indices().map(|(i, _)| i).chain([input.len()]).collect();
        for split in bounds {
            let mut parser = Inkling2StreamParser::new();
            let mut streamed = parser.feed(&input[..split]).content;
            streamed.push_str(&parser.feed(&input[split..]).content);
            let done = parser.finish("length");
            streamed.push_str(&done.tail_content);
            assert_eq!(done.content, expected, "input={input:?} split={split}");
            assert_eq!(streamed, expected, "input={input:?} split={split}");
            assert!(!done.content.contains(MESSAGE_MODEL), "leaked marker: {:?}", done.content);
        }
        for width in [1usize, 2, 3, 5, 13] {
            let mut parser = Inkling2StreamParser::new();
            let chars: Vec<char> = input.chars().collect();
            let mut streamed = String::new();
            for chunk in chars.chunks(width) {
                let piece: String = chunk.iter().collect();
                streamed.push_str(&parser.feed(&piece).content);
            }
            let done = parser.finish("length");
            streamed.push_str(&done.tail_content);
            assert_eq!(done.content, expected, "input={input:?} width={width}");
            assert_eq!(streamed, expected, "input={input:?} width={width}");
        }
    }

    // Malformed header name followed by `<not_a_tag>` preserves raw fallback and chunk-split parity.
    let fake = "<|message_model|>fake_hdr<not_a_tag><|content_text|>after<|end_message|>";
    let one = run_stream(&[fake.to_string()]);
    let chars: Vec<String> = fake.chars().map(|c| c.to_string()).collect();
    let many = run_stream(&chars);
    assert_eq!(one, many);
    assert_eq!(one.final_content, "<|message_model|>fake_hdr<not_a_tag>after");
}
