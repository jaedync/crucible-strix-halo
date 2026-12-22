//! The three chat APIs with calls from a model without a grammar, and the history that Open WebUI sends back.
use super::*;

const TOOL: &str = r#"{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}"#;
const MESSAGES: &str = "/v1/messages";
const GOOD: [&str; 5] = ["<tool_call>", "<function=read>", "<parameter=path>", "a.py</parameter>", "</function></tool_call>"];
/// The path closes, and then the call breaks.
const BAD: [&str; 5] = ["<tool_call>", "<function=read>", "<parameter=path>", "b.py</parameter>", "oops</function></tool_call>"];

fn chat_body(stream: bool, extra: &str) -> Value {
    json(&format!(
        r#"{{"messages":[{{"role":"user","content":"Read"}}],"enable_thinking":true,"stream":{stream},"stream_options":{},"tools":[{TOOL}]{extra}}}"#,
        if stream { r#"{"include_usage":true}"# } else { "null" }
    ))
}

fn pieces(parts: &[&[&'static str]]) -> Vec<&'static str> {
    std::iter::once("</think>").chain(parts.iter().flat_map(|p| p.iter().copied())).collect()
}

#[derive(Debug, Default, PartialEq)]
struct Turn {
    content: String,
    calls: Vec<String>,
    reason: String,
    fallback: bool,
}

fn chat(stream: bool, pieces: &[&str], extra: &str) -> Turn {
    let trace = post(CHAT, &chat_body(stream, extra), true, pieces);
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let replies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
    let mut turn = Turn::default();
    for reply in &replies {
        turn.fallback |= reply.get("usage").and_then(|u| u.get("tool_call_fallback")).is_some();
        let Some(choice) = reply.get("choices").and_then(Value::as_list).and_then(|c| c.first()) else { continue };
        let part = choice.get(if stream { "delta" } else { "message" }).unwrap();
        turn.content.push_str(part.get("content").and_then(Value::as_str).unwrap_or(""));
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            turn.reason = reason.into();
        }
        for call in part.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
            if call.get("id").is_some() {
                turn.calls.push(String::new());
            }
            let text = call.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or("");
            turn.calls.last_mut().unwrap().push_str(text);
        }
    }
    turn
}

fn turn(content: &str, calls: &[&str], reason: &str, fallback: bool) -> Turn {
    Turn { content: content.into(), calls: calls.iter().map(|s| s.to_string()).collect(), reason: reason.into(), fallback }
}

#[test]
fn a_malformed_call_never_leaves_partial_deltas() {
    let a = r#"{"path":"a.py"}"#;
    for stream in [false, true] {
        assert_eq!(chat(stream, &pieces(&[&BAD]), ""), turn(&BAD.concat(), &[], "stop", true));
        assert_eq!(chat(stream, &pieces(&[&GOOD, &BAD]), ""), turn(&BAD.concat(), &[a], "tool_calls", true));
        assert_eq!(chat(stream, &pieces(&[&GOOD, &["\nDone."]]), ""), turn("\nDone.", &[a], "tool_calls", false));
        // The end tags are missing at the end of the turn.
        assert_eq!(chat(stream, &pieces(&[&GOOD[..4]]), ""), turn("", &[a], "tool_calls", false));
        // A policy fault rejects the whole turn, so no call may go out before the end.
        let text = [GOOD.concat(), GOOD.concat()].concat();
        let got = chat(stream, &pieces(&[&GOOD, &GOOD]), r#","parallel_tool_calls":false"#);
        assert_eq!(got, turn(&text, &[], "stop", true));
    }
}

#[test]
fn a_stop_string_does_not_complete_a_call() {
    for stream in [false, true] {
        let got = chat(stream, &pieces(&[&GOOD[..4], &["\n\nSTOP", "x"]]), r#","stop":"STOP""#);
        assert_eq!((got.calls.len(), got.reason.as_str(), got.fallback), (0, "stop", true), "{got:?}");
    }
}

#[test]
fn each_api_reports_the_fallback_of_every_tag_family() {
    let responses = |stream: bool| {
        json(&format!(
            r#"{{"input":"Read","stream":{stream},"tools":[{{"type":"function","name":"read","strict":false,"parameters":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}]}}"#
        ))
    };
    let messages = |stream: bool| {
        json(&format!(
            r#"{{"model":"crucible","max_tokens":64,"messages":[{{"role":"user","content":"Read"}}],"stream":{stream},"tools":[{{"name":"read","input_schema":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}]}}"#
        ))
    };
    let glm = ["</think>", "<tool_call>read<arg_key>path</arg_key>", "oops", "</tool_call>"];
    let xml = pieces(&[&BAD]);
    for (family, parts) in [("qwen4", xml.as_slice()), ("glm5next", &glm), ("checkpoint", xml.as_slice())] {
        for stream in [false, true] {
            for (path, body) in [(RESPONSES_PATH, responses(stream)), (MESSAGES, messages(stream))] {
                let trace = run(path, &body, true, parts, family, 0);
                assert_eq!(trace.status, [200], "{:?}", trace.writes);
                let text = trace.writes.concat();
                assert!(text.contains(r#""tool_call_fallback": true"#), "{family} {path} {text}");
                assert!(text.contains(r#""tool_call_invalid": "parameter_tag""#), "{family} {path} {text}");
                assert!(!text.contains(r#""type": "function_call""#) && !text.contains(r#""type": "tool_use""#));
            }
        }
    }
}

#[test]
fn responses_accepts_its_own_stream_with_text_after_a_call() {
    let mut body = json(&format!(
        r#"{{"input":[{{"role":"user","content":"Read"}}],"stream":true,"tools":[{}]}}"#,
        r#"{"type":"function","name":"read","strict":false,"parameters":{"type":"object","properties":{"path":{"type":"string"}}}}"#
    ));
    let trace = post(RESPONSES_PATH, &body, true, &pieces(&[&["First."], &GOOD, &["\nDone."]]));
    let events = trace.events();
    let last = events.last().unwrap();
    assert_eq!(last.get("type").and_then(Value::as_str), Some("response.completed"));
    let output = last.get("response").unwrap().get("output").unwrap().as_list().unwrap().to_vec();
    let kinds: Vec<_> = output.iter().map(|i| i.get("type").unwrap().as_str().unwrap()).collect();
    assert_eq!(kinds, ["message", "function_call", "message"]);
    assert!(output.iter().all(|i| i.get("status").and_then(Value::as_str) == Some("completed")));
    let id = output[1].get("call_id").unwrap().clone();
    let Some(Value::List(input)) = (match &mut body { Value::Dict(d) => d.get_mut("input"), _ => None }) else { panic!() };
    input.extend(output);
    input.push(Value::Dict(dict! {"type" => "function_call_output", "call_id" => id, "output" => "data"}));
    let replay = post(RESPONSES_PATH, &body, true, &["</think>", "OK"]);
    assert_eq!(replay.status, [200], "{:?}", replay.writes);
    let prompt: Vec<u8> = replay.submissions[0].0.iter().map(|&i| i as u8).collect();
    assert!(String::from_utf8_lossy(&prompt).contains("First.\nDone."));
}

#[test]
fn open_webui_history_and_fields_are_accepted() {
    let calls = |arguments: &str| {
        format!(r#"{{"role":"assistant","content":null,"tool_calls":[{{"index":0,"id":"c","type":"function","function":{{"name":"read","arguments":{arguments}}}}}]}}"#)
    };
    let arguments = [
        r#""""#, "null", r#"{"path":"a"}"#, r#""{\"path\":{\"a\":[1,{\"b\":\"x""#, r#""{\"path\":[1,""#, r#""{\"path\":""#, r#""{\"path\":\"a\\""#,
    ];
    let contents = [r#""data""#, r#""""#, "null", "[]", r#"[{"type":"input_text","text":"data"}]"#, r#"[{"type":"text","text":""}]"#];
    for (i, args) in arguments.iter().enumerate() {
        let content = contents[i % contents.len()];
        let body = json(&format!(
            r#"{{"model":"crucible","messages":[{{"role":"user","content":"Go"}},{},{{"role":"tool","tool_call_id":"c","content":{content}}}],"tools":[{TOOL}]}}"#,
            calls(args)
        ));
        let trace = post(CHAT, &body, true, &["</think>", "OK"]);
        assert_eq!(trace.status, [200], "{args} {content}: {:?}", trace.writes);
    }
    for (function, extra) in [
        (r#"{"name":"f"}"#, r#""think":false"#),
        (r#"{"name":"f","parameters":{}}"#, r#""keep_alive":"5m""#),
        (r#"{"name":"f","parameters":null,"description":null,"strict":null}"#, r#""options":{},"mirostat":0"#),
    ] {
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"tools":[{{"type":"function","function":{function}}}],{extra}}}"#
        ));
        let trace = post(CHAT, &body, true, &["</think>", "OK"]);
        assert_eq!(trace.status, [200], "{function} {extra}: {:?}", trace.writes);
    }
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"options":{"num_ctx":4096}}"#);
    assert_eq!(post(CHAT, &body, true, &[]).status, [400]);
}
