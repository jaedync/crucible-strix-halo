//! Check the shared request conversion and re-submit each completed assistant message.
use super::{compare, data, get, list, platform::body, word};
use crucible_chat::pyjson;
use crucible_server::{anthropic, dict, messages_api, Dict, Value};

fn convert(input: &Value, route: bool, at: &str) -> Value {
    let result = if route { messages_api::chat_body(input) } else { anthropic::chat_body(input) };
    result.unwrap_or_else(|e| panic!("{at} rejected conversion: {e:?}"))
}

pub(super) fn request(profile: &str, stream: bool, at: &str) {
    let input = body(profile, stream);
    let strict = matches!(profile, "eager" | "buffer");
    let params =
        pyjson::loads(r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}"#).unwrap();
    let function = dict! {"name" => "read", "description" => "Read file", "parameters" => params, "strict" => strict};
    let tool = Value::Dict(dict! {"type" => "function", "function" => function});
    let limit = if matches!(profile, "last" | "cut") { 2i64 } else { 10 };
    let messages = pyjson::loads(
        r#"[{"role":"system","content":"Guide"},{"role":"user","content":[{"type":"text","text":"Go"}]}]"#,
    )
    .unwrap();
    let mut expected = dict! {"model" => "crucible", "messages" => messages, "enable_thinking" => true,
    "max_tokens" => limit, "stream" => stream, "stop" => vec![Value::str("STOP")],
    "parallel_tool_calls" => true, "tool_choice" => "auto", "tools" => vec![tool]};
    if matches!(profile, "last" | "forced") {
        expected.insert("max_thinking_tokens".into(), Value::Int(1));
    }
    compare(&convert(&input, false, at), &Value::Dict(expected.clone()), at, "count request");
    if stream {
        expected.insert("stream_options".into(), Value::Dict(dict! {"include_usage" => true}));
    }
    compare(&convert(&input, true, at), &Value::Dict(expected), at, "Messages request");
    if profile == "last" {
        check_invalid(input, at);
    }
}

// A bare string is valid on the chat path, but the Messages path requires a list.
fn check_invalid(input: Value, at: &str) {
    let Value::Dict(mut d) = input else { unreachable!() };
    for stops in [Value::str("STOP"), Value::List(vec![Value::str("")]), Value::List(vec![Value::str("x"); 65])] {
        d.insert("stop_sequences".into(), stops);
        let bad = Value::Dict(d.clone());
        for result in [anthropic::chat_body(&bad), messages_api::chat_body(&bad)] {
            assert!(
                matches!(result, Err(e) if e.status == 400 && e.param.as_deref() == Some("stop_sequences")),
                "{at} stop validation"
            );
        }
    }
}

fn expected_history(s: &Value, content: &[Value]) -> Dict {
    let mut thoughts = String::new();
    let mut text = String::new();
    let mut calls = vec![];
    let mut thought = false;
    for (i, b) in list(s, "blocks").iter().enumerate() {
        let part: String = list(b, "pieces").iter().map(|v| data(v.as_str().unwrap())).collect();
        match word(b, "kind") {
            "thinking" => {
                thought = true;
                thoughts.push_str(&part);
            }
            "text" => text.push_str(&part),
            "tool_use" => {
                let arguments = part.replace(':', ": ");
                let function = dict! {"name" => "read", "arguments" => arguments};
                let id = get(&content[i], "id").clone();
                calls.push(Value::Dict(dict! {"id" => id, "type" => "function", "function" => function}));
            }
            kind => panic!("unexpected block {kind}"),
        }
    }
    let content = if !calls.is_empty() && text.is_empty() { Value::Null } else { Value::Str(text) };
    let mut expected = dict! {"role" => "assistant", "content" => content};
    if thought {
        expected.insert("reasoning_content".into(), Value::Str(thoughts));
    }
    if !calls.is_empty() {
        expected.insert("tool_calls".into(), Value::List(calls));
    }
    expected
}

pub(super) fn history(reply: &Value, s: &Value, at: &str) {
    let blocks = list(reply, "content");
    assert_eq!(blocks.len(), list(s, "blocks").len(), "{at} JSON block count");
    let assistant = Value::Dict(dict! {"role" => "assistant", "content" => blocks.to_vec()});
    let follow = Value::Dict(dict! {"messages" => vec![assistant], "max_tokens" => 10i64});
    let expected = Value::List(vec![Value::Dict(expected_history(s, blocks))]);
    for route in [true, false] {
        compare(get(&convert(&follow, route, at), "messages"), &expected, at, "assistant history");
    }
}
