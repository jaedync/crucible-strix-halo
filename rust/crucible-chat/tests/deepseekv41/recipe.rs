//! DeepSeek Recipe 0.2.0, MIT, deepseek-ai/deepseek-recipe@935817c66f5d6e64838f419692545f06787e485f.
//! The reference is DeepseekV41Encoding plus StreamProcessor with text chunks.
//! Compare JSON values, not spaces between fields or random call IDs.
use super::*;
use sha2::{Digest, Sha256};

fn tools() -> Vec<Value> {
    msg_list(
        r#"[
        {"type":"function","function":{"name":"echo","parameters":{"type":"object"}}},
        {"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}
    ]"#,
    )
}

fn history(mixed: bool) -> Vec<Value> {
    let mut messages = msg_list(
        r#"[
        {"role":"user","content":"Go."},
        {"role":"assistant","reasoning_content":"Plan.","content":"Run.","tool_calls":[
            {"id":"a","function":{"name":"echo","arguments":{"text":"```txt\n東京｜🤭\n```","data":{"x":[1,true,null]}}}},
            {"id":"b","function":{"name":"ping","arguments":"{}"}},
            {"id":"c","function":{"name":"echo","arguments":{"text":""}}}
        ]},
        {"role":"tool","tool_call_id":"c","content":"C"},
        {"role":"tool","tool_call_id":"b","content":"B"},
        {"role":"tool","tool_call_id":"a","content":"A"},
        {"role":"assistant","reasoning_content":"Next.","content":"Again.","tool_calls":[
            {"id":"b","function":{"name":"ping","arguments":"{}"}},
            {"id":"a","function":{"name":"echo","arguments":{"text":"```txt\n東京｜🤭\n```","data":{"x":[1,true,null]}}}}
        ]},
        {"role":"tool","tool_call_id":"a","content":"A2"},
        {"role":"tool","tool_call_id":"b","content":"B2"}
    ]"#,
    );
    if mixed {
        messages.insert(3, json(r#"{"role":"tool","content":"No ID"}"#));
        messages.insert(4, json(r#"{"role":"user","content":"More."}"#));
    }
    messages
}

#[test]
fn parallel_results_sort_only_the_slots_with_ids() {
    let opts = PromptOptions { tools: tools().into(), ..Default::default() };
    let rendered = render_prompt(&history(true), &opts).unwrap();
    assert!(rendered.contains(concat!(
        "<tool_result>A</tool_result>\n\n<tool_result>No ID</tool_result>\n\nMore.\n\n",
        "<tool_result>B</tool_result>\n\n<tool_result>C</tool_result>"
    )));
    assert!(rendered.contains("<tool_result>B2</tool_result>\n\n<tool_result>A2</tool_result>"));
    assert_eq!(
        format!("{:x}", Sha256::digest(&rendered)),
        "5492545ea5199718a82b4d8f4b37f6a5cddd749d3ac444c82616203a2d1ead0a"
    );
}

#[test]
fn parallel_history_includes_an_empty_reasoning_block_with_tools() {
    let mut msgs = msg_list(
        r#"[
        {"role":"user","content":"Go."},
        {"role":"assistant","content":"","tool_calls":[
            {"id":"a","function":{"name":"echo","arguments":"{}"}},
            {"id":"b","function":{"name":"echo","arguments":"{}"}}
        ]},
        {"role":"tool","tool_call_id":"b","content":"B"},
        {"role":"tool","tool_call_id":"a","content":"A"}
    ]"#,
    );
    let opts = PromptOptions { tools: vec![tools().remove(0)].into(), ..Default::default() };
    for empty in [false, true] {
        if empty {
            let Value::Dict(assistant) = &mut msgs[1] else { unreachable!() };
            assistant.insert("reasoning_content".into(), Value::str(""));
        }
        let prompt = render_prompt(&msgs, &opts).unwrap();
        assert!(prompt.contains(&format!("{ASSISTANT}{THINK_OPEN}{THINK_END}\n\n{CALLS_OPEN}")));
        assert_eq!(
            format!("{:x}", Sha256::digest(&prompt)),
            "a70637f41cd6a48ee5e1f605664f73c5583881567cd06751afefd0797a80eaf1"
        );
    }
}

#[test]
fn parallel_prompt_uses_one_plain_region_between_special_tokens() {
    let opts = PromptOptions { tools: tools().into(), ..Default::default() };
    let segments = encode_segments(&history(false), &opts).unwrap();
    let rendered: String = segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(
        format!("{:x}", Sha256::digest(&rendered)),
        "bbe2ac1cdd4fe40366cd3013077ec0b7148f59a6921610f676e16d2f53ca2f01"
    );
    // The recipe tokenizer merges across the edges of a parameter or result, but never across DSML.
    if let Ok(path) = std::env::var("CRUCIBLE_TEST_V41_TOKENIZER") {
        let tok = DeepseekV41Tokenizer::from_hf(std::path::Path::new(&path)).unwrap();
        let ids = tok.encode_segments(&segments).unwrap();
        assert_eq!(ids.len(), 528);
        let bytes: Vec<u8> = ids.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            "8a264a1e2ee5a7f6e18bd6f63d02ad0db684cb5611d7711e4e509bac00156659"
        );
    }
    assert!(segments.iter().any(|s| !s.allow_special && s.text.contains("string=\"true\">```txt\n東京｜🤭\n```</")));
    assert!(segments.iter().any(|s| !s.allow_special && s.text.contains("<tool_result>A</tool_result>")));
}

const BLOCK: &str = r#"<｜DSML｜ calls>
<｜DSML｜ invoke name="echo">
<｜DSML｜ parameter name="text" string="true">```txt
東京｜🤭
```</｜DSML｜ parameter>
<｜DSML｜ parameter name="data" string="false">{"x": [1, true, null]}</｜DSML｜ parameter>
</｜DSML｜ invoke>
<｜DSML｜ invoke name="ping">

</｜DSML｜ invoke>
<｜DSML｜ invoke name="echo">
<｜DSML｜ parameter name="text" string="true"></｜DSML｜ parameter>
</｜DSML｜ invoke>
</｜DSML｜ calls>"#;

fn expected_calls() -> Vec<(String, String)> {
    vec![
        ("echo".into(), r#"{"text":"```txt\n東京｜🤭\n```","data":{"x":[1,true,null]}}"#.into()),
        ("ping".into(), "{}".into()),
        ("echo".into(), r#"{"text":""}"#.into()),
    ]
}

fn check_calls(calls: &[Value], deltas: &[Value]) {
    assert_eq!(call_pairs(calls), expected_calls());
    assert_eq!(join_stream_deltas(deltas), expected_calls());
    let mut ids = std::collections::HashSet::new();
    for call in calls {
        // checked_history_calls in the server accepts exactly these fields. The stream carries the index.
        assert_eq!(call.as_dict().unwrap().len(), 3);
        assert_eq!(call.get("type").and_then(Value::as_str), Some("function"));
        let id = call.get("id").and_then(Value::as_str).unwrap();
        assert!(!id.is_empty() && ids.insert(id));
    }
    let mut headers = 0;
    for delta in deltas {
        for item in delta.get("tool_calls").unwrap().as_list().unwrap() {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                assert_eq!(calls[headers].get("id").and_then(Value::as_str), Some(id));
                headers += 1;
            }
            assert!(matches!(item.get("index"), Some(Value::Int(n)) if *n == headers as i64 - 1));
        }
    }
    assert_eq!(headers, calls.len());
}

fn check_stream<'a>(chunks: impl IntoIterator<Item = &'a [u8]>, thinking: bool, reasoning: &str, content: &str) {
    let mut parser = DeepseekV41StreamParser::new(thinking, DsmlTools::from_tools(&tools()));
    let (mut r, mut c, mut d) = (String::new(), String::new(), Vec::new());
    for chunk in chunks {
        let delta = parser.feed_bytes(chunk);
        r.push_str(&delta.reasoning_content);
        c.push_str(&delta.content);
        d.extend(delta.tool_calls);
    }
    let result = parser.finish("stop");
    r.push_str(&result.tail_reasoning_content);
    c.push_str(&result.tail_content);
    d.extend(result.tail_tool_calls);
    assert_eq!(r, reasoning);
    assert_eq!(c, content);
    assert_eq!(result.reasoning_content, reasoning);
    assert_eq!(result.content, content);
    assert_eq!(result.finish_reason, "tool_calls");
    check_calls(&result.tool_calls, &d);
}

#[test]
fn parallel_recipe_text_cases() {
    for (thinking, prefix, reasoning, content) in [
        (false, "\n\nUse 🤭.", "", "Use 🤭."),
        (true, "\n\n思考\n内\n</think>\n\nRun 🤭.", "思考\n内", "Run 🤭."),
        (true, "思考\n\n\n</think>```txt\n示例\n```", "思考", "```txt\n示例\n```"),
        (true, "思考</think>p</think>q", "思考", "pq"),
        (true, "思考", "思考", ""),
    ] {
        for count in [0, 1, 2, 3, 97] {
            for suffix in ["", "```", "\n```"] {
                let text = format!("{prefix}{}{BLOCK}{suffix}", "\n".repeat(count));
                let batch = parse_dsml_reply(&text, thinking, &DsmlTools::from_tools(&tools()));
                assert_eq!(batch.reasoning, reasoning);
                assert_eq!(batch.content, content);
                assert!(batch.calls.iter().all(|call| call.closed));
                let pairs: Vec<_> = batch.calls.into_iter().map(|call| (call.name, call.arguments)).collect();
                assert_eq!(pairs, expected_calls());
                for stride in [1, 7, text.len()] {
                    check_stream(text.as_bytes().chunks(stride), thinking, reasoning, content);
                }
            }
        }
    }
}

#[test]
fn parallel_recipe_two_way_split_at_every_byte() {
    let text = format!("思考\n</think>\n```txt\n示例\n```\n{BLOCK}```{EOS}");
    for cut in 0..=text.len() {
        let (a, b) = text.as_bytes().split_at(cut);
        check_stream([a, b], true, "思考", "```txt\n示例\n```");
    }
}

fn request() -> ToolRequest {
    ToolRequest { tools: tools(), tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint: false }
}

#[test]
fn parallel_recipe_tool_output_handles_adjacent_fences() {
    for (prefix, content) in [("```", "```"), ("\n\np</think>q", "pq"), ("```txt\n示例\n```", "```txt\n示例\n```")]
    {
        for sep in ["", "\n", "\n\n", "\n\n\n"] {
            for suffix in ["```", "\n```", ""] {
                for stream in [false, true] {
                    let mut output = ToolOutput::new(Flavor::DeepseekV41, request(), stream, false).unwrap();
                    let mut shown = String::new();
                    let mut deltas = Vec::new();
                    for ch in format!("{prefix}{sep}{BLOCK}{suffix}").chars() {
                        shown.push_str(&output.feed(&ch.to_string()).unwrap());
                        deltas.extend(output.take_deltas());
                    }
                    let (msg, rest, reason) = output.finish("stop").unwrap();
                    assert_eq!(reason, "tool_calls", "{:?}", output.invalid);
                    assert_eq!(shown, content);
                    assert_eq!(msg.get("content").and_then(Value::as_str), Some(content));
                    deltas.extend(rest);
                    check_calls(msg.get("tool_calls").unwrap().as_list().unwrap(), &deltas);
                }
            }
        }
    }
}

proptest! {
    #[test]
    fn parallel_random_byte_cuts_release_false_markers(
        runs in 1..130usize,
        cuts in prop::collection::vec(0.0f64..1.0, 0..64),
    ) {
        let lfs = "\n".repeat(runs);
        let reasoning = format!("思考{lfs}</thinX>");
        let content = format!("use{lfs}<｜DSML｜ calligrapher>🤭");
        let text = format!("{reasoning}{lfs}</think>{lfs}{content}{lfs}{BLOCK}```");
        let chunks = split_bytes(text.as_bytes(), &cuts);
        check_stream(chunks.iter().map(Vec::as_slice), true, &reasoning, &content);
    }
}

#[test]
fn parallel_recipe_fence_does_not_hide_trailing_text_or_override_policy() {
    // Without a grammar, text after the block is content and the calls stand.
    for suffix in ["```more", "``"] {
        let mut output = ToolOutput::new(Flavor::DeepseekV41, request(), true, false).unwrap();
        output.feed(&format!("before\n\n\n{BLOCK}{suffix}")).unwrap();
        let mut deltas = output.take_deltas();
        let (msg, rest, reason) = output.finish("stop").unwrap();
        deltas.extend(rest);
        assert_eq!((reason.as_str(), output.invalid), ("tool_calls", None));
        assert_eq!(msg.get("content").and_then(Value::as_str), Some(format!("before{suffix}").as_str()));
        check_calls(msg.get("tool_calls").unwrap().as_list().unwrap(), &deltas);
    }
    for (suffix, parallel) in [("```more", true), ("``", true), ("```", false)] {
        let raw = format!("before\n\n\n{BLOCK}{suffix}");
        let req = ToolRequest { parallel_tool_calls: parallel, constraint: true, ..request() };
        let mut output = ToolOutput::new(Flavor::DeepseekV41, req, true, false).unwrap();
        output.feed(&raw).unwrap();
        let (msg, _, reason) = output.finish("stop").unwrap();
        assert_eq!(reason, "length");
        assert_eq!(msg.get("content").and_then(Value::as_str), Some(raw.as_str()));
        assert!(msg.get("tool_calls").is_none());
        assert_eq!(output.invalid.as_deref(), Some(if parallel { "unexpected_text" } else { "parallel_calls" }));
    }
}
