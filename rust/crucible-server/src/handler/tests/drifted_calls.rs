//! Damaged call tags from a model without a grammar, over the three chat APIs in both stream modes.
use super::*;

const MESSAGES: &str = "/v1/messages";
const ARGUMENTS: &str = r#"{"path":"a.py"}"#;

/// One call in the template's form, and in a form that the model damaged.
const FAMILIES: [(&str, &str, &str); 5] = [
    (
        "checkpoint",
        "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function=\"read\">\n<parameter='path'>\na.py\n</parameter >\n</function >\n</tool_call >",
    ),
    (
        "qwen4",
        "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>\n<function='read'>\n<parameter=\"path\">\na.py\n</parameter\n>\n</function >\n</tool_call\n>",
    ),
    (
        "glm5next",
        "<tool_call>read<arg_key>path</arg_key><arg_value>a.py</arg_value></tool_call>",
        "<tool_call>read<arg_key> path </arg_key ><arg_value>a.py</arg_value ></tool_call >",
    ),
    (
        "deepseekv41",
        "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"read\">\n<｜DSML｜parameter name=\"path\" string=\"true\">a.py</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
        "<｜DSML｜tool_calls >\n<｜DSML｜invoke name='read'>\n<｜DSML｜parameter name='path' string=true>a.py</｜DSML｜parameter >\n</｜DSML｜invoke >\n</｜DSML｜tool_calls >",
    ),
    (
        "hy4",
        "<tool_calls:opensource><tool_call:opensource>read<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.py</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
        "<tool_calls:opensource>\n<tool_call:opensource>read\n<arg_key:opensource> path </arg_key:opensource>\n\n<arg_value:opensource>a.py</arg_value:opensource>\n</tool_call:opensource>\n</tool_calls:opensource>",
    ),
];

pub(super) fn body(path: &str, stream: bool, strict: bool) -> Value {
    let schema =
        r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}"#;
    let options = if stream { r#"{"include_usage":true}"# } else { "null" };
    let fields = match path {
        CHAT => format!(
            r#""max_tokens":4096,"enable_thinking":true,"stream_options":{options},"messages":[{{"role":"user","content":"Read"}}],"tools":[{{"type":"function","function":{{"name":"read","strict":{strict},"parameters":{schema}}}}}]"#
        ),
        MESSAGES => format!(
            r#""max_tokens":4096,"thinking":{{"type":"adaptive"}},"messages":[{{"role":"user","content":"Read"}}],"tools":[{{"name":"read","strict":{strict},"input_schema":{schema}}}]"#
        ),
        _ => format!(
            r#""max_output_tokens":4096,"reasoning":{{"effort":"high"}},"input":"Read","tools":[{{"type":"function","name":"read","strict":{strict},"parameters":{schema}}}]"#
        ),
    };
    json(&format!(r#"{{"model":"crucible","stream":{stream},{fields}}}"#))
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Reply {
    pub text: String,
    pub calls: Vec<String>,
    pub end: String,
    pub fallback: bool,
}

fn string(v: &Value, key: &str) -> String {
    v.get(key).and_then(Value::as_str).unwrap_or("").to_string()
}

fn list(v: &Value, key: &str) -> Vec<Value> {
    v.get(key).and_then(Value::as_list).unwrap_or_default().to_vec()
}

fn arguments(call: &Value) -> String {
    string(call.get("function").unwrap(), "arguments")
}

/// The reply as the client library of each API reads it.
pub(super) fn read(path: &str, stream: bool, trace: &Trace) -> Reply {
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let all = trace.writes.concat();
    let mut reply = Reply { fallback: all.contains(r#""tool_call_fallback": true"#), ..Default::default() };
    match (path, stream) {
        (CHAT, false) => {
            let choice = list(&json(&all), "choices").remove(0);
            let message = choice.get("message").unwrap();
            reply.text = string(message, "content");
            reply.calls = list(message, "tool_calls").iter().map(arguments).collect();
            reply.end = string(&choice, "finish_reason");
        }
        (CHAT, true) => {
            for choice in trace.events().iter().filter_map(|e| list(e, "choices").into_iter().next()) {
                let delta = choice.get("delta").unwrap();
                reply.text += &string(delta, "content");
                for call in list(delta, "tool_calls") {
                    if call.get("id").is_some() {
                        reply.calls.push(String::new());
                    }
                    *reply.calls.last_mut().unwrap() += &arguments(&call);
                }
                reply.end += &string(&choice, "finish_reason");
            }
        }
        (MESSAGES, false) => {
            for block in list(&json(&all), "content") {
                reply.text += &string(&block, "text");
                reply
                    .calls
                    .extend(block.get("input").map(|v| crate::pyval::dumps_reply(v).unwrap().replace(": ", ":")));
            }
            reply.end = string(&json(&all), "stop_reason");
        }
        (MESSAGES, true) => {
            for event in trace.events() {
                if event.get("content_block").is_some_and(|b| string(b, "type") == "tool_use") {
                    reply.calls.push(String::new());
                }
                let Some(delta) = event.get("delta") else { continue };
                reply.text += &string(delta, "text");
                if delta.get("partial_json").is_some() {
                    *reply.calls.last_mut().unwrap() += &string(delta, "partial_json");
                }
                reply.end += &string(delta, "stop_reason");
            }
        }
        _ => {
            let whole = match stream {
                true => trace.events().last().unwrap().get("response").unwrap().clone(),
                false => json(&all),
            };
            for item in list(&whole, "output") {
                if string(&item, "type") == "function_call" {
                    reply.calls.push(string(&item, "arguments"));
                }
                if string(&item, "type") == "message" {
                    reply.text += &string(&list(&item, "content")[0], "text");
                }
            }
            reply.end = string(&whole, "status");
        }
    }
    reply
}

/// The reply of each API, in both stream modes, for whole pieces and for one piece per character.
fn check(family: &'static str, text: &str, strict: bool, want: (&str, &[&str], bool)) {
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let think = match family {
        "hy4" => "</think:opensource>",
        "inkling2" => "<|message_model|><|content_thinking|>Plan.<|end_message|>",
        _ => "</think>",
    };
    let chars: Vec<&str> = std::iter::once(think).chain(chars.iter().map(String::as_str)).collect();
    for path in [CHAT, RESPONSES_PATH, MESSAGES] {
        for stream in [false, true] {
            for pieces in [&[think, text][..], &chars] {
                let reply = read(path, stream, &run(path, &body(path, stream, strict), true, pieces, family, 0));
                let end = match (path, want.1.is_empty()) {
                    (CHAT, true) => "stop",
                    (CHAT, false) => "tool_calls",
                    (MESSAGES, true) => "end_turn",
                    (MESSAGES, false) => "tool_use",
                    _ => "completed",
                };
                let calls = want.1.iter().map(|c| c.to_string()).collect();
                let want = Reply { text: want.0.into(), calls, end: end.into(), fallback: want.2 };
                assert_eq!(reply, want, "{family} {path} stream={stream} {text}");
            }
        }
    }
}

#[test]
fn a_damaged_call_is_one_whole_call_in_each_api() {
    for (family, plain, damaged) in FAMILIES {
        for text in [plain, damaged] {
            check(family, text, false, ("", &[ARGUMENTS], false));
        }
        check(family, damaged, true, (damaged, &[], true));
        check(family, plain, true, ("", &[ARGUMENTS], false));
    }
}

#[test]
fn a_damaged_example_is_text_in_each_api() {
    for (family, _, damaged) in FAMILIES {
        let example = format!("Write:\n\n```xml\n{damaged}\n```\nDone.");
        check(family, &example, false, (&example, &[], false));
    }
}

/// Inkling writes native JSON. The payload of a refused call is the text.
#[test]
fn an_inkling_call_with_other_field_names_is_a_call_in_each_api() {
    let block = |payload: &str| format!("<|message_model|><|content_invoke_tool_json|>{payload}<|end_message|>");
    let end = "<|content_model_end_sampling|>";
    let plain = format!(r#"{{"name":"read","args":{ARGUMENTS}}}"#);
    let damaged = format!(r#"{{"name":"read","arguments":{ARGUMENTS}}}"#);
    let lost = r#"{"name":"read","path":"a.py"}"#;
    for payload in [&plain, &damaged] {
        check("inkling2", &(block(payload) + end), false, ("", &[ARGUMENTS], false));
    }
    check("inkling2", &(block(&plain) + end), true, ("", &[ARGUMENTS], false));
    check("inkling2", &(block(&damaged) + end), true, (&damaged, &[], true));
    check("inkling2", &(block(lost) + end), false, (lost, &[], true));
}

/// A call that does not parse gives its text and a normal end: no partial call, and no "length".
#[test]
fn a_broken_hy4_call_leaves_no_partial_call() {
    let (_, good, _) = FAMILIES[4];
    let broken = good.replace("</arg_value:opensource>", "</arg_value:opensource>oops");
    check("hy4", &broken, false, (&broken, &[], true));
    check("hy4", &format!("Go.\n{good}\n{broken}"), false, (&format!("Go.\n\n{broken}"), &[ARGUMENTS], true));
}
