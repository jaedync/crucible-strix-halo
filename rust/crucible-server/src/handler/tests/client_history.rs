//! The null and empty fields that client libraries write into a history (OpenAI and Anthropic SDK model_dump, Open
//! WebUI, LiteLLM). Such a field holds no information, so the prompt is the same without it.
use super::*;

/// The prompt of a request, or the refusal.
fn prompt(path: &str, body: &str) -> Result<Vec<i64>, String> {
    let trace = post(path, &json(body), true, &["</think>", "OK"]);
    match trace.status[..] {
        [200] => Ok(trace.submissions[0].0.clone()),
        _ => Err(trace.writes.concat()),
    }
}

/// Each part of the plain request, with the spelling that must not change the prompt.
fn same_prompt(path: &str, plain: &str, spellings: &[(&str, &str)]) {
    let want = prompt(path, plain).unwrap();
    let mut all = plain.to_string();
    for (part, other) in spellings {
        assert!(plain.contains(part), "{part}");
        assert_eq!(prompt(path, &plain.replacen(part, other, 1)).as_ref(), Ok(&want), "{path} {other}");
        all = all.replacen(part, other, 1);
    }
    assert_eq!(prompt(path, &all).as_ref(), Ok(&want), "{path}");
}

#[test]
fn null_and_empty_chat_fields_are_absent() {
    let plain = r#"{"messages":[{"role":"user","content":"Go"},{"role":"assistant","content":"Hi"},{"role":"user","content":"Read"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"read","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c","content":"data"}],
        "tools":[{"type":"function","function":{"name":"read"}}]}"#;
    same_prompt(
        CHAT,
        plain,
        &[
            (r#""content":"Go""#, r#""content":"Go","name":null,"tool_calls":[]"#),
            (
                r#""content":"Hi""#,
                r#""content":"Hi","refusal":null,"annotations":[],"audio":null,"function_call":null,"tool_calls":[]"#,
            ),
            (r#""content":null,"#, r#""content":null,"refusal":null,"provider_specific_fields":null,"#),
            (r#""name":"read","arguments":"{}"}"#, r#""name":"read","arguments":"{}","parsed_arguments":null}"#),
            (r#""content":"data""#, r#""content":"data","name":null"#),
        ],
    );
    for (part, other) in [
        (r#""content":"Hi""#, r#""content":"Hi","refusal":"No.""#),
        (r#""content":"Hi""#, r#""content":"Hi","audio":{"id":"a"}"#),
        (r#""content":"Hi""#, r#""content":"Hi","tool_calls":{}"#),
        (
            r#""content":"Go""#,
            r#""content":"Go","tool_calls":[{"id":"c","type":"function","function":{"name":"read","arguments":"{}"}}]"#,
        ),
        (r#""content":"data""#, r#""content":"data","name":"""#),
        (r#""type":"function","function":{"name":"read","arg"#, r#""type":null,"function":{"name":"read","arg"#),
    ] {
        assert!(prompt(CHAT, &plain.replacen(part, other, 1)).is_err(), "{other}");
    }
}

#[test]
fn null_messages_fields_are_absent() {
    let plain = r#"{"model":"crucible","max_tokens":64,"messages":[{"role":"user","content":[{"type":"text","text":"Go"}]},
        {"role":"assistant","content":[{"type":"text","text":"Hi"},{"type":"tool_use","id":"c","name":"read","input":{}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":""}]}],
        "tools":[{"name":"read","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto"}}"#;
    same_prompt(
        "/v1/messages",
        plain,
        &[
            (r#""text":"Hi""#, r#""text":"Hi","citations":null"#),
            (r#""input":{}"#, r#""input":{},"caller":null,"cache_control":null"#),
            (r#""content":""}"#, r#""content":null,"is_error":null,"cache_control":null}"#),
            (r#"{"name":"read","input_schema""#, r#"{"type":null,"description":null,"name":"read","input_schema""#),
            (r#"{"type":"auto"}"#, r#"{"type":"auto","name":null,"disable_parallel_tool_use":null}"#),
        ],
    );
    assert!(prompt("/v1/messages", &plain.replace(r#""input":{}"#, r#""input":[]"#)).is_err());
    for choice in [r#"{"type":"auto","name":"read"}"#, r#"{"type":"tool","name":null}"#] {
        assert!(prompt("/v1/messages", &plain.replace(r#"{"type":"auto"}"#, choice)).is_err(), "{choice}");
    }
}

#[test]
fn null_responses_fields_are_absent() {
    let plain = r#"{"input":[{"role":"user","content":"Go"},
        {"type":"function_call","call_id":"c","name":"read","arguments":""},
        {"type":"function_call_output","call_id":"c","output":""}],
        "tools":[{"type":"function","name":"read","strict":false,"parameters":{"type":"object"}}]}"#;
    same_prompt(
        RESPONSES_PATH,
        plain,
        &[
            (r#"{"role":"user""#, r#"{"type":null,"id":null,"status":null,"role":"user""#),
            (r#""arguments":"""#, r#""arguments":null,"id":null,"status":null,"namespace":null"#),
            (r#""output":"""#, r#""output":null,"id":null,"status":null"#),
        ],
    );
    for (part, other) in
        [(r#","arguments":"""#, ""), (r#","output":"""#, ""), (r#""arguments":"""#, r#""arguments":{}"#)]
    {
        assert!(prompt(RESPONSES_PATH, &plain.replacen(part, other, 1)).is_err(), "{other}");
    }
}
