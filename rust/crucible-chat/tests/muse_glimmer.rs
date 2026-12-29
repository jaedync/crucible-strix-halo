//! TDD, upstream Jinja2 parity, ATEM XML tool-call round-trip, and streaming chunk-split property tests
//! for Meta Muse-Glimmer-1.5-30B (`muse_glimmer`).
//!
//! Fixture provenance: `tests/fixtures/muse_glimmer_chat_template.jinja` is `chat_template.jinja` from
//! `meta-models/Muse-Glimmer-1.5-30B` (Apache-2.0, Meta Superintelligence Labs).
use crucible_chat::muse_glimmer::{
    self, MuseGlimmerStreamParser, BOS_TOKEN, BOS_TOKEN_ID, EOM_TOKEN, EOM_TOKEN_ID, EOS_TOKEN, EOS_TOKEN_ID,
    EOT_TOKEN, EOT_TOKEN_ID, MASK_TOKEN_ID, MESSAGE_TOKEN, PAD_TOKEN, PAD_TOKEN_ID, START_TOKEN, STOP_TOKEN_IDS,
    UNTERMINATED_CALL,
};
use crucible_chat::pyjson;
use crucible_chat::reply_marks::ReplyMemory;
use crucible_chat::template::{model_family, ChatTemplate, RenderOptions};
use crucible_chat::value::{Dict, Value};
use crucible_chat::Error;
use proptest::prelude::*;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const MUSE_GLIMMER_TEMPLATE: &str = include_str!("fixtures/muse_glimmer_chat_template.jinja");

fn muse_template() -> ChatTemplate {
    let mut special = Dict::new();
    special.insert("bos_token".into(), Value::str(BOS_TOKEN));
    ChatTemplate::from_source_for_family(MUSE_GLIMMER_TEMPLATE, "muse_glimmer", special).unwrap()
}

fn json_val(s: &str) -> Value {
    pyjson::loads(s).unwrap()
}

fn json_list(s: &str) -> Vec<Value> {
    json_val(s).as_list().unwrap().to_vec()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crucible-chat-muse-glimmer-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Render with Python jinja2 3.x matching HF transformers setup.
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
    assert_eq!(BOS_TOKEN, "<|begin_of_text|>");
    assert_eq!(BOS_TOKEN_ID, 200_000);
    assert_eq!(EOS_TOKEN, "<|end_of_text|>");
    assert_eq!(EOS_TOKEN_ID, 200_001);
    assert_eq!(EOM_TOKEN, "<|eom|>");
    assert_eq!(EOM_TOKEN_ID, 200_007);
    assert_eq!(EOT_TOKEN, "<|eot|>");
    assert_eq!(EOT_TOKEN_ID, 200_008);
    assert_eq!(PAD_TOKEN, "<|finetune_right_pad|>");
    assert_eq!(PAD_TOKEN_ID, 200_018);
    assert_eq!(MASK_TOKEN_ID, 201_818);
    assert_eq!(STOP_TOKEN_IDS, [200_001, 200_008]);
    assert_eq!(muse_glimmer::special_token_id(START_TOKEN), Some(200_022));
    assert_eq!(muse_glimmer::special_token_id(MESSAGE_TOKEN), Some(200_023));
    assert_eq!(muse_glimmer::special_token_id("<|unknown|>"), None);
}

#[test]
fn model_family_detects_muse_glimmer_and_loads_template() {
    let dir = temp_dir("detect");
    std::fs::write(
        dir.join("config.json"),
        r#"{"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 6656}}"#,
    )
    .unwrap();
    std::fs::write(dir.join("chat_template.jinja"), MUSE_GLIMMER_TEMPLATE).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>", "pad_token": "<|finetune_right_pad|>"}"#,
    )
    .unwrap();
    assert_eq!(model_family(&dir), "muse_glimmer");
    let loaded = ChatTemplate::load(&dir).unwrap();
    assert!(loaded.muse_glimmer);
    assert!(!loaded.inkling2);
    assert!(!loaded.qwen4);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn minimal_effort_and_disabled_thinking_use_the_lowest_level() {
    for (enabled, word) in [(true, "minimal"), (true, "none"), (true, "off"), (false, "high"), (false, "max")] {
        let level = muse_glimmer::map_reasoning_effort(enabled, Some(word), "xhigh").unwrap();
        assert_eq!(level.as_str(), Some("low"));
    }
    assert!(muse_glimmer::map_reasoning_effort(false, Some("invalid"), "low").is_err());
}

#[test]
fn muse_vision_template_keeps_part_order_and_escapes_literal_patch_text() {
    let msgs = json_list(r#"[{"role":"user","content":[
        {"type":"text","text":"A<|patch|>"},{"type":"image_url","image_url":{"url":"ignored"}},
        {"type":"text","text":"B"},{"type":"image"},{"type":"input_image"}]}]"#);
    let rendered = muse_template().render(&msgs, &RenderOptions::default()).unwrap();
    assert!(rendered.contains("A< |patch|><|patch|>B<|patch|><|patch|>"), "{rendered}");
    assert_eq!(rendered.matches("<|patch|>").count(), 3);
}

#[test]
fn reasoning_effort_ladder_and_validation() {
    let t = muse_template();
    let msgs = json_list(r#"[{"role": "user", "content": "Hello"}]"#);
    for (effort, strength) in [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)] {
        let opts = RenderOptions {
            enable_thinking: true,
            reasoning_effort: effort.into(),
            ..RenderOptions::default()
        };
        let rendered = t.render(&msgs, &opts).unwrap();
        assert!(rendered.contains(&format!("Reasoning strength: {strength}.")), "missing {strength} in {rendered}");
        assert!(rendered.starts_with(BOS_TOKEN));
        assert!(rendered.ends_with("<|start|>assistant"));
    }
    for (enable_thinking, effort) in [(true, "minimal"), (false, "high"), (false, "max")] {
        let opts = RenderOptions {
            enable_thinking, effort_word: Some(effort.into()), ..RenderOptions::default()
        };
        assert!(t.render(&msgs, &opts).unwrap().contains("Reasoning strength: 8."));
    }
    let bad = RenderOptions {
        enable_thinking: true,
        effort_word: Some("invalid".into()),
        ..RenderOptions::default()
    };
    assert!(matches!(t.render(&msgs, &bad), Err(Error::Value(_))));
}

#[test]
fn chat_template_matches_python_jinja2_with_tools_namespaces_and_history() {
    let t = muse_template();
    let msgs = json_list(
        r#"[
            {"role": "system", "content": "Be exact. Keep reasoning effort concise."},
            {"role": "user", "content": "Look up 42 and read /tmp/a."},
            {"role": "assistant", "reasoning_content": "Need two tools.", "content": "Checking now.", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{\"number\": 42, \"tags\": [\"a\", \"b\"], \"flag\": true, \"empty\": null}"}},
                {"id": "c2", "type": "function", "function": {"name": "fs.read", "arguments": "{\"path\": \"/tmp/a\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "found 42"},
            {"role": "tool", "tool_call_id": "c2", "content": "file body"}
        ]"#,
    );
    let tools = json_list(
        r#"[
            {"type": "function", "function": {"name": "lookup", "description": "Look up a number", "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}}}},
            {"type": "namespace", "name": "fs", "description": "File tools", "defer_loading": true, "tools": [
                {"type": "function", "function": {"name": "read", "description": "Read a file", "defer_loading": false, "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
                {"type": "function", "function": {"name": "write", "description": "Write a file", "defer_loading": true}}
            ]},
            {"type": "namespace", "name": "Alpha", "description": "Case-sensitive sort check", "tools": [
                {"type": "function", "function": {"name": "run", "description": "Run"}}
            ]}
        ]"#,
    );
    let opts = RenderOptions {
        enable_thinking: true,
        reasoning_effort: "high".into(),
        tools: tools.clone(),
        add_generation_prompt: true,
        ..RenderOptions::default()
    };
    let rust_out = t.render(&msgs, &opts).unwrap();
    assert!(rust_out.contains("<atem:invoke name=\"lookup\">\n<atem:parameter name=\"number\">42</atem:parameter>"));
    assert!(rust_out.contains("<tool_output name=\"lookup\">\nfound 42\n</tool_output><|eot|>"));
    assert!(rust_out.contains("# Valid recipients: \"self\", \"commentary\", \"Alpha.*\", \"[func_name] (e.g., lookup)\", \"fs.*\", \"user\"."));

    // Byte-for-byte parity check against Python jinja2 3.x when installed.
    let canonical = muse_glimmer::canonicalize_messages(&msgs).unwrap();
    let mut ctx = Dict::new();
    ctx.insert("bos_token".into(), Value::str(BOS_TOKEN));
    ctx.insert("messages".into(), Value::List(canonical));
    ctx.insert("tools".into(), Value::List(tools));
    ctx.insert("add_generation_prompt".into(), Value::Bool(true));
    ctx.insert("reasoning_effort".into(), Value::str("high"));
    let mut payload = Dict::new();
    payload.insert("template".into(), Value::str(MUSE_GLIMMER_TEMPLATE));
    payload.insert("context".into(), Value::Dict(ctx));
    if let Some(py_out) = python_jinja2_render(&pyjson::dumps(&Value::Dict(payload))) {
        assert_eq!(rust_out, py_out);
    }
}

#[test]
fn atem_render_and_parse_round_trip() {
    let mut args = Dict::new();
    args.insert("text".into(), Value::str("line1\n\"quoted\" line2\n"));
    args.insert("spaces".into(), Value::str("  keep spaces  "));
    args.insert("count".into(), Value::Int(42));
    args.insert("flag".into(), Value::Bool(true));
    args.insert("empty".into(), Value::Null);
    args.insert("nested".into(), json_val(r#"{"a": [1, 2], "b": false}"#));

    let xml = muse_glimmer::render_atem_tool_call("fs.read_file", &args).unwrap();
    let parsed = muse_glimmer::parse_atem_invokes(&xml).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].0, "fs.read_file");
    let round_tripped = json_val(&parsed[0].1);
    assert!(crucible_chat::value::py_eq(&round_tripped, &Value::Dict(args)));
}

#[test]
fn atem_malformed_and_unterminated_fail_closed() {
    assert!(muse_glimmer::parse_atem_invokes("").is_err());
    assert!(muse_glimmer::parse_atem_invokes("<atem:function_calls><atem:invoke name=\"f\">").is_err());
    assert!(muse_glimmer::parse_atem_invokes(
        "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"x\">1</atem:invoke></atem:function_calls>"
    )
    .is_err());
    assert!(muse_glimmer::parse_atem_invokes("<atem:function_calls><atem:invoke name=\"\"></atem:invoke></atem:function_calls>").is_err());
}

#[test]
fn atem_rejects_duplicate_parameters_and_preserves_literal_atem_tags_in_values() {
    // (a) Duplicate parameter names must fail closed instead of silently overwriting.
    let dup_param = "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"x\">1</atem:parameter><atem:parameter name=\"x\">2</atem:parameter></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(dup_param).is_err(), "duplicate parameter must fail");

    // (b) Duplicate name= attributes on <atem:invoke> or <atem:parameter> must fail closed.
    let dup_invoke_attr = "<atem:function_calls><atem:invoke name=\"a\" name=\"b\"></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(dup_invoke_attr).is_err(), "duplicate invoke name= must fail");
    let dup_param_attr = "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"x\" name=\"y\">1</atem:parameter></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(dup_param_attr).is_err(), "duplicate parameter name= must fail");

    // (c) String values containing literal ATEM tags and JSON objects containing literal </atem:parameter>
    // must parse verbatim.
    let literal_tags = "<atem:parameter name=\"a\"><atem:invoke name=\"b\"></atem:invoke></atem:function_calls>";
    let json_with_close = r#"{"close":"</atem:parameter>","nested":[1,2]}"#;
    let payload = format!(
        "<atem:function_calls>\n<atem:invoke name=\"edit\">\n<atem:parameter name=\"code\">{literal_tags}</atem:parameter>\n<atem:parameter name=\"data\">{json_with_close}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"
    );
    let parsed = muse_glimmer::parse_atem_invokes(&payload).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].0, "edit");
    let args = json_val(&parsed[0].1);
    assert_eq!(args.get("code").and_then(Value::as_str), Some(literal_tags));
    assert_eq!(
        args.get("data").and_then(|d| d.get("close")).and_then(Value::as_str),
        Some("</atem:parameter>")
    );

    // (d) Stray junk inside <atem:invoke>, orphan ATEM tags, and trailing junk before </atem:function_calls>
    // fail closed, while non-ATEM literal text before <atem:invoke> stays allowed and truncated payloads report UNTERMINATED_CALL.
    let stray = "<atem:function_calls><atem:invoke name=\"f\">junk<atem:parameter name=\"x\">1</atem:parameter></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(stray).is_err(), "stray junk between tags must fail");
    let stray_outer = "<atem:function_calls><atem:invoke name=\"f\"></atem:invoke>junk</atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(stray_outer).is_err(), "stray outer junk must fail");
    let inter_invoke_junk =
        "<atem:function_calls><atem:invoke name=\"f\"></atem:invoke>junk<atem:invoke name=\"g\"></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(inter_invoke_junk).is_err(), "inter-invoke junk must fail");
    let orphan_param = "<atem:function_calls><atem:parameter name=\"x\">1</atem:parameter><atem:invoke name=\"f\"></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(orphan_param).is_err(), "orphan parameter before invoke must fail");
    let stray_start = "<atem:function_calls>\n<|start|>OK<atem:invoke name=\"weather\"><atem:parameter name=\"city\">Bern</atem:parameter></atem:invoke>\n</atem:function_calls>";
    let stray_start_parsed = muse_glimmer::parse_atem_invokes(stray_start).unwrap();
    assert_eq!(stray_start_parsed, vec![("weather".into(), r#"{"city":"Bern"}"#.into())]);
    let trunc_param = "<atem:function_calls><atem:invoke name=\"f\"><atem:parameter name=\"x\">12";
    assert_eq!(muse_glimmer::parse_atem_invokes(trunc_param).unwrap_err(), UNTERMINATED_CALL);
    let trunc_open = "<atem:function_calls><atem:invoke name=\"f";
    assert_eq!(muse_glimmer::parse_atem_invokes(trunc_open).unwrap_err(), UNTERMINATED_CALL);

    // (e) Iterative parser handles 10,000 sequential parameters in O(1) stack depth.
    let mut wide = String::from("<atem:function_calls><atem:invoke name=\"bulk\">");
    for i in 0..10_000 {
        wide.push_str(&format!("<atem:parameter name=\"p{i}\">{i}</atem:parameter>"));
    }
    wide.push_str("</atem:invoke></atem:function_calls>");
    let wide_parsed = muse_glimmer::parse_atem_invokes(&wide).unwrap();
    assert_eq!(wide_parsed.len(), 1);
    let wide_args = json_val(&wide_parsed[0].1);
    assert_eq!(wide_args.as_dict().unwrap().len(), 10_000);
    assert!(matches!(wide_args.get("p9999"), Some(Value::Int(9999))));
}

#[test]
fn atem_does_not_merge_parameters_across_sibling_boundaries() {
    // Repro 1: unclosed JSON object/string in parameter x must not merge sibling parameter user.
    let repro_obj = "<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"x\">{\"k\":\"v</atem:parameter><atem:parameter name=\"user\">\":1}</atem:parameter></atem:invoke></atem:function_calls>";
    let parsed_obj = muse_glimmer::parse_atem_invokes(repro_obj).unwrap();
    assert_eq!(parsed_obj.len(), 1);
    assert_eq!(parsed_obj[0].0, "edit");
    let args_obj = json_val(&parsed_obj[0].1);
    assert_eq!(args_obj.get("x").and_then(Value::as_str), Some("{\"k\":\"v"));
    assert_eq!(args_obj.get("user").and_then(Value::as_str), Some("\":1}"));

    // Repro 2: unclosed JSON string in single-quoted parameter a must not merge sibling parameter b.
    let repro_str = "<atem:function_calls><atem:invoke name='edit'><atem:parameter name='a'>\"hello</atem:parameter><atem:parameter name='b'>world\"</atem:parameter></atem:invoke></atem:function_calls>";
    let parsed_str = muse_glimmer::parse_atem_invokes(repro_str).unwrap();
    assert_eq!(parsed_str.len(), 1);
    assert_eq!(parsed_str[0].0, "edit");
    let args_str = json_val(&parsed_str[0].1);
    assert_eq!(args_str.get("a").and_then(Value::as_str), Some("\"hello"));
    assert_eq!(args_str.get("b").and_then(Value::as_str), Some("world\""));

    // Cross-invoke variant: unclosed string in invoke 1 must not merge across </atem:invoke> into invoke 2.
    let repro_two_invokes = "<atem:function_calls><atem:invoke name='first'><atem:parameter name='a'>\"hello</atem:parameter></atem:invoke><atem:invoke name='second'><atem:parameter name='b'>world\"</atem:parameter></atem:invoke></atem:function_calls>";
    let parsed_two = muse_glimmer::parse_atem_invokes(repro_two_invokes).unwrap();
    assert_eq!(parsed_two.len(), 2);
    assert_eq!(parsed_two[0].0, "first");
    assert_eq!(json_val(&parsed_two[0].1).get("a").and_then(Value::as_str), Some("\"hello"));
    assert_eq!(parsed_two[1].0, "second");
    assert_eq!(json_val(&parsed_two[1].1).get("b").and_then(Value::as_str), Some("world\""));

    // Embedded </atem:parameter> followed by text and a later sibling boundary must fail closed, not merge b.
    let nested_cross = "<atem:function_calls><atem:invoke name='edit'><atem:parameter name='a'>\"hi</atem:parameter> more</atem:parameter><atem:parameter name='b'>end\"</atem:parameter></atem:invoke></atem:function_calls>";
    assert!(muse_glimmer::parse_atem_invokes(nested_cross).is_err());

    // Literal </atem:parameter> inside a real single JSON string or object still parses verbatim.
    let literal_json_str = "<atem:function_calls><atem:invoke name=\"edit\"><atem:parameter name=\"s\">\"keep </atem:parameter> inside\"</atem:parameter><atem:parameter name=\"n\">2</atem:parameter></atem:invoke></atem:function_calls>";
    let parsed_lit = muse_glimmer::parse_atem_invokes(literal_json_str).unwrap();
    let args_lit = json_val(&parsed_lit[0].1);
    assert_eq!(args_lit.get("s").and_then(Value::as_str), Some("keep </atem:parameter> inside"));
    assert!(matches!(args_lit.get("n"), Some(Value::Int(2))));
}

#[test]
fn stream_parser_handles_reasoning_commentary_parallel_tools_and_user_answer() {
    let raw = concat!(
        " to=self<|message|>Plan A & B<|eom|>",
        "<|start|>assistant to=commentary<|message|>Running tools...<|eom|>",
        "<|start|>assistant to=lookup<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"lookup\">\n<atem:parameter name=\"n\">7</atem:parameter>\n</atem:invoke>\n",
        "</atem:function_calls><|eom|>",
        "<|start|>assistant to=fs.read<|message|><atem:function_calls>\n",
        "<atem:invoke name=\"fs.read\">\n<atem:parameter name=\"path\">/etc/hosts</atem:parameter>\n</atem:invoke>\n",
        "</atem:function_calls><|eot|>ignored trailing"
    );
    let mut p = MuseGlimmerStreamParser::new();
    let d = p.feed(raw);
    assert!(p.stopped());
    assert_eq!(d.reasoning_content, "Plan A & B");
    assert_eq!(d.content, "Running tools...");
    assert_eq!(d.tool_calls.len(), 2);
    let fin = p.finish("stop");
    assert_eq!(fin.finish_reason, "tool_calls");
    assert!(fin.malformed.is_empty());
    assert_eq!(fin.tool_calls.len(), 2);
    assert_eq!(fin.tool_calls[0].get("function").unwrap().get("name").unwrap().as_str(), Some("lookup"));
    assert_eq!(fin.tool_calls[0].get("function").unwrap().get("arguments").unwrap().as_str(), Some(r#"{"n":7}"#));
    assert_eq!(fin.tool_calls[1].get("function").unwrap().get("name").unwrap().as_str(), Some("fs.read"));
    assert_eq!(
        fin.tool_calls[1].get("function").unwrap().get("arguments").unwrap().as_str(),
        Some(r#"{"path":"/etc/hosts"}"#)
    );
}

#[test]
fn stream_parser_token_id_stops_without_special_token_text() {
    let mut p = MuseGlimmerStreamParser::new();
    let d1 = p.feed_token(None, " to=user<|message|>Done.");
    assert_eq!(d1.content, "Done.");
    assert!(!p.stopped());
    let d2 = p.feed_token(Some(EOT_TOKEN_ID), "");
    assert!(d2.content.is_empty());
    assert!(p.stopped());
    let fin = p.finish("stop");
    assert_eq!(fin.finish_reason, "stop");
    assert_eq!(fin.content, "Done.");
}

#[test]
fn stream_parser_truncated_tool_call_reports_malformed_and_preserves_group_text() {
    let mut p = MuseGlimmerStreamParser::new();
    let _ = p.feed(" to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"n\">12");
    let fin = p.finish("length");
    assert_eq!(fin.finish_reason, "length");
    assert!(fin.tool_calls.is_empty());
    assert_eq!(fin.malformed, vec![UNTERMINATED_CALL.to_string()]);
    assert!(fin.group_text.contains("<atem:invoke name=\"lookup\">"));
}

fn run_chunked(input: &str, splits: &[usize]) -> (String, String, Vec<(String, String)>, Vec<String>, String) {
    let mut p = MuseGlimmerStreamParser::new();
    let mut r_stream = String::new();
    let mut c_stream = String::new();
    let mut tc_stream = Vec::new();
    let mut pos = 0usize;
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let mut ci = 0usize;
    for &step in splits {
        if ci >= chars.len() {
            break;
        }
        let next_ci = (ci + (step % 7) + 1).min(chars.len());
        let end = if next_ci == chars.len() { input.len() } else { chars[next_ci].0 };
        let d = p.feed(&input[pos..end]);
        r_stream.push_str(&d.reasoning_content);
        c_stream.push_str(&d.content);
        for item in d.tool_calls {
            let f = item.get("tool_calls").unwrap().as_list().unwrap()[0].get("function").unwrap();
            tc_stream.push((f.get("name").unwrap().as_str().unwrap().to_string(), f.get("arguments").unwrap().as_str().unwrap().to_string()));
        }
        pos = end;
        ci = next_ci;
    }
    if pos < input.len() {
        let d = p.feed(&input[pos..]);
        r_stream.push_str(&d.reasoning_content);
        c_stream.push_str(&d.content);
        for item in d.tool_calls {
            let f = item.get("tool_calls").unwrap().as_list().unwrap()[0].get("function").unwrap();
            tc_stream.push((f.get("name").unwrap().as_str().unwrap().to_string(), f.get("arguments").unwrap().as_str().unwrap().to_string()));
        }
    }
    let fin = p.finish("stop");
    r_stream.push_str(&fin.tail_reasoning_content);
    c_stream.push_str(&fin.tail_content);
    for item in fin.tail_tool_calls {
        let f = item.get("tool_calls").unwrap().as_list().unwrap()[0].get("function").unwrap();
        tc_stream.push((f.get("name").unwrap().as_str().unwrap().to_string(), f.get("arguments").unwrap().as_str().unwrap().to_string()));
    }
    assert_eq!(r_stream, fin.reasoning_content);
    assert_eq!(c_stream, fin.content);
    (fin.reasoning_content, fin.content, tc_stream, fin.malformed, fin.finish_reason)
}

#[test]
fn streaming_parser_chunk_split_regression_h2_and_malformed_invoke_m6() {
    // Repro 1: plain text followed by ` to=self<|message|>` must stay plain content across all splits.
    let s1 = "Hello to=self<|message|>secret<|eot|>";
    let whole1 = run_chunked(s1, &[s1.len()]);
    assert_eq!(whole1.0, "");
    assert_eq!(whole1.1, "Hello to=self<|message|>secret");
    for split_at in 1..s1.len() {
        let mut p = MuseGlimmerStreamParser::new();
        let d1 = p.feed(&s1[..split_at]);
        let d2 = p.feed(&s1[split_at..]);
        let fin = p.finish("stop");
        assert_eq!(fin.reasoning_content, whole1.0, "split_at={split_at}");
        assert_eq!(fin.content, whole1.1, "split_at={split_at}");
        assert_eq!(format!("{}{}{}", d1.content, d2.content, fin.tail_content), whole1.1);
    }

    // Repro 2: `xto=lookup<|message|>...` must stay plain content when split after `x`.
    let s2 = "xto=lookup<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">1</atem:parameter></atem:invoke></atem:function_calls><|eot|>";
    let whole2 = run_chunked(s2, &[s2.len()]);
    assert!(whole2.2.is_empty());
    let mut p2 = MuseGlimmerStreamParser::new();
    let _ = p2.feed("x");
    let _ = p2.feed(&s2[1..]);
    let fin2 = p2.finish("stop");
    assert_eq!(fin2.content, whole2.1);
    assert!(fin2.tool_calls.is_empty());

    // Repro 3: literal `<|start|>foo` inside content must not transition to Between and hijack `to=self`.
    let s3 = " to=user<|message|>Example: <|start|>foo to=self<|message|>hijack<|eot|>";
    let whole3 = run_chunked(s3, &[s3.len()]);
    assert_eq!(whole3.0, "");
    assert_eq!(whole3.1, "Example: <|start|>foo to=self<|message|>hijack");
    for split_at in 1..s3.len() {
        let mut p = MuseGlimmerStreamParser::new();
        let _ = p.feed(&s3[..split_at]);
        let _ = p.feed(&s3[split_at..]);
        let fin = p.finish("stop");
        assert_eq!(fin.reasoning_content, whole3.0, "split_at={split_at}");
        assert_eq!(fin.content, whole3.1, "split_at={split_at}");
    }

    // M6: malformed extra `<atem:invoke>` without a valid `name=` attribute fails closed.
    let mut pm = MuseGlimmerStreamParser::new();
    let _ = pm.feed(" to=lookup<|message|><atem:function_calls><atem:invoke name=\"ok\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke><atem:invoke bad></atem:invoke></atem:function_calls><|eot|>");
    let fin_m = pm.finish("stop");
    assert!(fin_m.tool_calls.is_empty());
    assert!(!fin_m.malformed.is_empty());
}

fn adversarial_piece() -> impl Strategy<Value = String> {
    let atom = prop_oneof![
        "[a-zA-Z0-9 _\n\"&<>=|é]{0,12}",
        Just(" to=".to_string()),
        Just("to=".to_string()),
        Just(" to=self<|message|>".to_string()),
        Just("<|start|>".to_string()),
        Just("<|start|>foo".to_string()),
        Just("<|message|>".to_string()),
    ];
    prop::collection::vec(atom, 0..6).prop_map(|parts| parts.concat())
}

proptest! {
    #[test]
    fn stream_parser_is_chunk_split_invariant(
        kind in 0u8..6,
        body1 in adversarial_piece(),
        body2 in adversarial_piece(),
        splits in prop::collection::vec(0usize..16, 1..64),
    ) {
        let sample = match kind {
            0 => format!(" to=self<|message|>{body1}<|eom|><|start|>assistant to=user<|message|>{body2}<|eot|>"),
            1 => format!(" to=lookup<|message|><atem:function_calls>\n<atem:invoke name=\"lookup\">\n<atem:parameter name=\"q\">{body2}</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"),
            2 => format!(" to=broken_header\n{body2}<|eot|>"),
            3 => format!(" to=commentary<|message|>{body1}<|eom|><|start|>assistant to=tool<|message|><atem:function_calls><atem:invoke name=\"t\"><atem:parameter name=\"x\">1</atem:parameter></atem:invoke></atem:function_calls><|eom|><|start|>assistant to=user<|message|>{body2}<|end_of_text|>"),
            4 => format!("{body1} <atem:not_a_call> {body2}"),
            _ => format!("Hello {body1}<|start|>foo {body2}<|eot|>"),
        };
        let whole = run_chunked(&sample, &[sample.len().max(1)]);
        let chunked = run_chunked(&sample, &splits);
        prop_assert_eq!(whole, chunked);
    }
}

/// A reply of two messages (commentary, then the answer) reaches the client as one content string. The next prompt must
/// render both messages again: with one `to=user` message, the first reply token differs and the engine runs the whole
/// reply again.
#[test]
fn a_returned_reply_keeps_the_message_frames_that_the_model_wrote() {
    let template = muse_template();
    let options = RenderOptions { enable_thinking: false, add_generation_prompt: true, ..RenderOptions::default() };
    let user = |text: &str| json_val(&format!(r#"{{"role":"user","content":"{text}"}}"#));
    let first = template.render(&[user("Look at the log.")], &options).unwrap();
    let cases = [
        " to=commentary<|message|>I check the log first.<|eom|><|start|>assistant to=user<|message|>The log is empty.<|eot|>",
        " to=commentary<|message|>Only an update.<|eot|>",
        " to=commentary<|message|>One.<|eom|><|start|>assistant to=commentary<|message|>Two.<|eom|><|start|>assistant to=user<|message|>Três.<|eot|>",
        " to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>First update.<|eom|><|start|>assistant to=user<|message|>Last answer.<|eot|>",
        " to=user<|message|>One plain answer.<|eot|>",
    ];
    for raw in cases {
        let mut parser = MuseGlimmerStreamParser::new();
        let _ = parser.feed(raw);
        let reply = parser.finish("stop");
        let replies = ReplyMemory::new("");
        replies.remember(&reply.content, muse_glimmer::reply_marks(raw, &reply.content).unwrap());
        let mut message = json_val(r#"{"role":"assistant"}"#).as_dict().unwrap().clone();
        message.insert("content".into(), Value::Str(reply.content.clone()));
        if !reply.reasoning_content.is_empty() {
            message.insert("reasoning_content".into(), Value::Str(reply.reasoning_content.clone()));
        }
        let history = [user("Look at the log."), Value::Dict(message), user("Continue.")];
        let next = template.render(&muse_glimmer::split_replies(&history, &replies), &options).unwrap();
        // The template closes a commentary message with <|eom|>. The stop token of the reply never enters the KV state.
        let written = format!("{first}{}", raw.strip_suffix("<|eot|>").unwrap());
        assert!(next.starts_with(&written), "{raw}\n{next}");
    }
}

#[test]
fn only_an_exact_reply_without_calls_splits() {
    let raw = " to=commentary<|message|>Alpha update.<|eom|><|start|>assistant to=user<|message|>Beta answer.<|eot|>";
    let replies = ReplyMemory::new("");
    replies.remember("Alpha update.Beta answer.", muse_glimmer::reply_marks(raw, "Alpha update.Beta answer.").unwrap());
    let split = |json: &str| muse_glimmer::split_replies(&[json_val(json)], &replies).len();
    assert_eq!(split(r#"{"role":"assistant","content":"Alpha update.Beta answer."}"#), 2);
    for kind in ["text", "input_text", "output_text"] {
        let json = r#"{"role":"assistant","content":[{"type":"KIND","text":"Alpha update."},{"type":"KIND","text":"Beta answer."}]}"#;
        assert_eq!(split(&json.replace("KIND", kind)), 2);
    }
    // The template renders only the text parts.
    assert_eq!(split(r#"{"role":"assistant","content":[{"type":"image","text":"Alpha update.Beta answer."}]}"#), 1);
    assert_eq!(split(r#"{"role":"assistant","content":"Alpha update. Beta answer."}"#), 1);
    assert_eq!(split(r#"{"role":"user","content":"Alpha update.Beta answer."}"#), 1);
    assert_eq!(split(r#"{"role":"assistant","recipient":"user","content":"Alpha update.Beta answer."}"#), 1);
    let call = r#"{"role":"assistant","content":"Alpha update.Beta answer.","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]}"#;
    assert_eq!(split(call), 1);
    // A stop string cut the content.
    assert_eq!(muse_glimmer::reply_marks(raw, "Alpha update."), None);
    assert_eq!(muse_glimmer::reply_marks(" to=user<|message|>Plain.<|eot|>", "Plain."), Some(vec![]));

    // The template has its own order for reasoning and calls and ends each to=user message with <|eot|>, so a reply
    // with a late thought, a call or an early to=user message keeps one message.
    for raw in [
        " to=user<|message|>Gamma.<|eom|><|start|>assistant to=user<|message|>Delta.<|eot|>",
        " to=commentary<|message|>Gamma.<|eom|><|start|>assistant to=self<|message|>late<|eom|><|start|>assistant to=user<|message|>Delta.<|eot|>",
        " to=commentary<|message|>Gamma.<|eom|><|start|>assistant to=user<|message|>Delta.<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls><|eot|>",
    ] {
        assert_eq!(muse_glimmer::reply_marks(raw, "Gamma.Delta."), Some(vec![]), "{raw}");
    }
}
