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

/// Reasoning is read again after the turn. The forms that the grammar of the answer refuses must stay refused there.
#[test]
fn reasoning_calls_keep_the_form_of_the_grammar() {
    let strict = TOOL.replace(r#""name":"read","#, r#""name":"read","strict":true,"#);
    let json_call = r#"<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>"#;
    let unknown = "<tool_call>\n<function=other>\n</function>\n</tool_call>";
    let good = GOOD.concat();
    let unclosed = GOOD[..4].concat();
    for stream in [false, true] {
        for (tool, extra) in [(strict.as_str(), ""), (TOOL, r#","tool_choice":"required""#)] {
            for (text, calls) in [(json_call, 0), (unknown, 0), (unclosed.as_str(), 0), (good.as_str(), 1)] {
                let body = json(&format!(
                    r#"{{"messages":[{{"role":"user","content":"Read"}}],"enable_thinking":true,"max_tokens":1000,"stream":{stream},"tools":[{tool}]{extra}}}"#
                ));
                let trace = run(CHAT, &body, true, &[text, EOS], "structured", 0);
                assert_eq!(trace.status, [200], "{:?}", trace.writes);
                assert!(!json(&trace.submissions[0].1).get("request").unwrap().get("constraint").unwrap().is_null());
                let text_out = trace.writes.concat();
                assert_eq!(text_out.matches(r#""type": "function""#).count(), calls, "{text} {text_out}");
            }
        }
    }
}

/// The items of a reply in their order: text, or the arguments of a call; with the status in the Responses API.
fn items(path: &str, stream: bool, pieces: &[&str], limit: usize) -> Vec<(String, String)> {
    items_of("structured", path, stream, pieces, limit)
}

fn items_of(family: &'static str, path: &str, stream: bool, pieces: &[&str], limit: usize) -> Vec<(String, String)> {
    let body = if path == MESSAGES {
        format!(
            r#"{{"model":"crucible","max_tokens":{limit},"thinking":{{"type":"adaptive"}},"messages":[{{"role":"user","content":"Read"}}],"stream":{stream},"tools":[{{"name":"read","input_schema":{{"type":"object"}}}}]}}"#
        )
    } else {
        format!(
            r#"{{"input":"Read","reasoning":{{"effort":"high"}},"max_output_tokens":{limit},"stream":{stream},"tools":[{{"type":"function","name":"read","strict":false,"parameters":{{"type":"object"}}}}]}}"#
        )
    };
    let trace = run(path, &json(&body), true, pieces, family, 0);
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    if path != MESSAGES {
        let reply = if stream {
            trace.events().last().unwrap().get("response").unwrap().clone()
        } else {
            json(&trace.writes.concat())
        };
        let output = reply.get("output").unwrap().as_list().unwrap().to_vec();
        return output
            .iter()
            .map(|item| match item.get("content").and_then(Value::as_list) {
                Some(parts) => (text(&parts[0], "text"), text(item, "status")),
                None => (text(item, "arguments"), text(item, "status")),
            })
            .collect();
    }
    let mut out: Vec<(String, String)> = vec![];
    if !stream {
        let reply = json(&trace.writes.concat());
        for block in reply.get("content").unwrap().as_list().unwrap() {
            let input = block.get("input").map(crate::pyval::dumps_reply).transpose().unwrap();
            out.push((input.unwrap_or_else(|| text(block, "text")).replace(": ", ":"), String::new()));
        }
        return out;
    }
    for event in trace.events() {
        match event.get("type").and_then(Value::as_str).unwrap() {
            "content_block_start" => out.push(Default::default()),
            "content_block_delta" => {
                let delta = event.get("delta").unwrap();
                out.last_mut().unwrap().0.push_str(&(text(delta, "text") + &text(delta, "partial_json")));
            }
            _ => {}
        }
    }
    out
}

#[test]
fn text_and_calls_keep_their_order_in_each_api() {
    let (good, a) = (GOOD.concat(), r#"{"path":"a.py"}"#);
    let cut = "<tool_call>\n<function=read>";
    for (parts, limited, want) in [
        (vec!["</think>", "Go.", &good, "\nmore"], false, vec!["Go.", a, "\nmore"]),
        (vec!["</think>", &good, "one", &good, "two"], false, vec![a, "one", a, "two"]),
        (vec!["</think>", &good, cut], true, vec![a, cut]),
    ] {
        let one = parts[1..].concat();
        for path in [RESPONSES_PATH, MESSAGES] {
            for stream in [false, true] {
                for pieces in [parts.clone(), vec!["</think>", &one]] {
                    let limit = if limited { pieces.len() } else { 1000 };
                    let got = items(path, stream, &pieces, limit);
                    let texts: Vec<_> = got.iter().map(|(text, _)| text.as_str()).collect();
                    assert_eq!(texts, want, "{path} stream={stream} {pieces:?}");
                    if path == RESPONSES_PATH {
                        let last = got.len() - 1;
                        for (i, (_, status)) in got.iter().enumerate() {
                            assert_eq!(status, if limited && i == last { "incomplete" } else { "completed" }, "{got:?}");
                        }
                    }
                }
            }
        }
    }
}

/// Qwen 4 on the GPU host: a call in the <invoke> form ends the turn, after a damaged wrapper tag.
#[test]
fn a_qwen4_invoke_block_is_a_call_in_each_api() {
    let call = ["<invoke name=\"re", "ad\">\n<parameter name=\"path\">a.py</parameter>\n</inv", "oke>", "\n</function_calls>"];
    let before = ["</think>", "I read it.\n\n", "function_calls>\n"];
    let ends_turn: Vec<&str> = before.iter().chain(&call).copied().collect();
    let example: Vec<&str> = ends_turn.iter().copied().chain(["\nis the form."]).collect();
    for (pieces, count) in [(&ends_turn, 1), (&example, 0)] {
        for stream in [false, true] {
            let got = chat(stream, pieces, "");
            let want: Vec<String> = vec![r#"{"path":"a.py"}"#.to_string(); count];
            let reason = if count == 1 { "tool_calls" } else { "stop" };
            assert_eq!((got.calls, got.reason.as_str(), got.fallback), (want, reason, false), "{pieces:?}");
            assert!(got.content.starts_with("I read it.\n\nfunction_calls>\n"), "{}", got.content);
            assert_eq!(got.content.contains("<invoke"), count == 0, "{}", got.content);
            let messages = json(&format!(
                r#"{{"model":"crucible","max_tokens":1000,"thinking":{{"type":"adaptive"}},"messages":[{{"role":"user","content":"Read"}}],"stream":{stream},"tools":[{{"name":"read","input_schema":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}]}}"#
            ));
            let responses = json(&format!(
                r#"{{"input":"Read","reasoning":{{"effort":"high"}},"stream":{stream},"tools":[{{"type":"function","name":"read","strict":false,"parameters":{{"type":"object","properties":{{"path":{{"type":"string"}}}}}}}}]}}"#
            ));
            for (path, body, mark) in [
                (MESSAGES, messages, r#""type": "tool_use""#),
                (RESPONSES_PATH, responses, r#""type": "function_call""#),
            ] {
                let trace = run(path, &body, true, pieces, "qwen4", 0);
                assert_eq!(trace.status, [200], "{:?}", trace.writes);
                assert_eq!(trace.writes.concat().contains(mark), count == 1, "{path} stream={stream}");
            }
        }
    }
}

/// The values of an <invoke> example hold calls of the template and a code block. Each API keeps all of it as text.
#[test]
fn a_qwen4_invoke_example_keeps_the_calls_in_its_values_as_text() {
    let quoted = r#"<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>"#;
    let block = |name: &str, value: &str| format!("<invoke name=\"{name}\">\n<parameter name=\"path\">{value}</parameter>\n</invoke>");
    for example in [
        block("other", quoted),
        block("other", "<tool_call>{bad}</tool_call>"),
        format!("{}\nis the form.", block("read", quoted)),
        format!("{}\n{}", block("read", "Example:\n~~~xml\n"), block("read", "a.py")),
    ] {
        let pieces: Vec<&str> = ["</think>"].into_iter().chain(example.split_inclusive(['>', '\n'])).collect();
        for stream in [false, true] {
            assert_eq!(chat(stream, &pieces, ""), turn(&example, &[], "stop", false), "{example}");
            for path in [RESPONSES_PATH, MESSAGES] {
                let got = items_of("qwen4", path, stream, &pieces, 1000);
                assert_eq!(got.iter().map(|(text, _)| text.as_str()).collect::<Vec<_>>(), [example.as_str()], "{path}");
            }
        }
    }
}

/// Flash-Next in Open WebUI: a line end before the ">" of a parameter tag. Each API gives the whole call in both modes.
#[test]
fn a_respelled_tag_is_a_call_in_each_api() {
    let parts = ["</think>", "<tool_call>\n<function=read>\n<parameter=__labels__", "\n", ">\n\n</parameter>\n<parameter=path>", "\na.py\n</parameter>\n</function>\n</tool_call>"];
    let arguments = r#"{"__labels__":"","path":"a.py"}"#;
    for stream in [false, true] {
        assert_eq!(chat(stream, &parts, ""), turn("", &[arguments], "tool_calls", false));
        for path in [RESPONSES_PATH, MESSAGES] {
            let got = items(path, stream, &parts, 1000);
            let texts: Vec<_> = got.iter().map(|(text, _)| text.replace(' ', "")).collect();
            assert_eq!(texts, [arguments], "{path} {stream}");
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
