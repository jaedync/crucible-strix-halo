//! Feed both adapters' own replies back as history, then validate the resulting chat request.
use super::e1_common::{assert_py_eq, dumps, j, opts};
use crucible_server::api::validate_request;
use crucible_server::request::Request;
use crucible_server::wire::OutView;
use crucible_server::{dict, messages_api, responses_api, responses_strict, Value};
use proptest::prelude::*;

fn list<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).unwrap().as_list().unwrap()
}

fn replay(rounds: &[(String, String, String)], responses: bool, bad_result: Option<usize>) -> Value {
    let adapter = if responses { responses_api::adapter() } else { messages_api::adapter() };
    let request = Request::new("chat", "test", 32, 7);
    let view = OutView { prompt_count: 3, matched: None, ..Default::default() };
    let mut items = vec![Value::Dict(dict! {"role" => "user", "content" => "test"})];
    for (i, (thought, argument, result)) in rounds.iter().enumerate() {
        let id = format!("c{i}");
        let args = dumps(&Value::Dict(dict! {"value" => argument}));
        let call = Value::Dict(dict! {"type" => "function", "id" => &id,
        "function" => dict! {"name" => "read", "arguments" => args}});
        let message = dict! {"content" => "checking", "reasoning_content" => thought, "tool_calls" => vec![call]};
        let choice = Value::Dict(dict! {"message" => message, "finish_reason" => "tool_calls"});
        let chat = Value::Dict(dict! {"choices" => vec![choice]});
        let reply = adapter.sink(&request, &j("{}")).reply(&chat, &view);
        let result_id = if bad_result == Some(i) { "wrong" } else { &id };
        if responses {
            items.extend_from_slice(list(&reply, "output"));
            items.push(Value::Dict(
                dict! {"type" => "function_call_output", "call_id" => result_id, "output" => result},
            ));
        } else {
            let block = Value::Dict(dict! {"type" => "tool_result", "tool_use_id" => result_id, "content" => result});
            items.push(Value::Dict(dict! {"role" => "assistant", "content" => reply.get("content").unwrap().clone()}));
            items.push(Value::Dict(dict! {"role" => "user", "content" => vec![block]}));
        }
    }
    let (input, limit) = if responses { ("input", "max_output_tokens") } else { ("messages", "max_tokens") };
    adapter.chat_body(&Value::Dict(dict! {input => items, limit => 32, "stream" => true})).unwrap()
}

fn strict(tool: &Value) -> Option<bool> {
    match tool.get("function").unwrap().get("strict") {
        Some(Value::Bool(flag)) => Some(*flag),
        None => None,
        other => panic!("unexpected strict flag: {other:?}"),
    }
}

proptest! {
    #[test]
    fn automatic_strict_agrees_with_explicit_grammar(
        n in 1usize..40, field in prop::sample::select(vec!["x", "key\"", "水"]),
        variant in 0..4usize, null_flag in any::<bool>(),
    ) {
        let child = match variant {
            0 => dict! {"type" => "string", "maxLength" => n},
            1 => dict! {"type" => "string", "enum" => vec![Value::str("</parameter>"), Value::str("ok")]},
            2 => dict! {"type" => "integer", "minimum" => n},
            _ => dict! {"type" => "string", "pattern" => format!("^x{{1,{n}}}$")},
        };
        let params = dict! {"type" => "object", "properties" => dict! {field => child},
            "required" => vec![Value::str(field)], "additionalProperties" => false};
        let mut tool = dict! {"type" => "function", "name" => "read", "parameters" => params};
        let body = |t| Value::Dict(dict! {"input" => "test", "tools" => vec![Value::Dict(t)]});
        if null_flag {
            tool.insert("strict".into(), Value::Null);
        }
        let omitted = responses_api::chat_body(&body(tool.clone())).unwrap();
        tool.insert("strict".into(), Value::Bool(true));
        let explicit = responses_api::chat_body(&body(tool)).unwrap();
        for form in [None, Some("nemochonk"), Some("hy4"), Some("deepseekv41")] {
            let mut options = opts("test");
            options.call_form = form.map(str::to_owned);
            let required = validate_request(&explicit, "chat", &options);
            let mut chat = omitted.clone();
            responses_strict::strict_default(&mut chat, true, form);
            let defaulted = validate_request(&chat, "chat", &options).unwrap();
            prop_assert_eq!(strict(&defaulted.tools[0]), Some(required.is_ok()), "{:?}", form);
            prop_assert_eq!(defaulted.constraint.is_some(), required.is_ok());
            if let Ok(request) = required {
                assert_py_eq(defaulted.constraint.as_ref().unwrap(), request.constraint.as_ref().unwrap());
            }
        }
    }

    #[test]
    fn strict_defaults_respect_the_schema_and_prompt(
        flags in prop::collection::vec((prop::option::of(any::<bool>()), any::<bool>()), 1..5),
        structured in any::<bool>(),
    ) {
        let mut tools = vec![];
        for (i, (explicit, bounded)) in flags.iter().enumerate() {
            // The raw XML parameter format cannot encode a string length constraint.
            let schema = if *bounded { j(r#"{"type":"string","maxLength":5}"#) } else { j(r#"{"type":"integer"}"#) };
            let params = dict! {"type" => "object", "properties" => dict! {"x" => schema}};
            tools.push(Value::Dict(dict! {"type" => "function", "name" => format!("f{i}"), "parameters" => params,
                "strict" => explicit.map(Value::Bool).unwrap_or(Value::Null)}));
        }
        let api = Value::Dict(dict! {"input" => "test", "tools" => tools});
        let mut chat = responses_api::chat_body(&api).unwrap();
        responses_strict::strict_default(&mut chat, structured, None);
        let mut options = opts("test");
        options.structured = structured;
        let request = validate_request(&chat, "chat", &options);
        // ANTHROPIC-04: engines without structured output skip grammar checks on strict tools.
        if structured && flags.iter().any(|(flag, bounded)| flag == &Some(true) && *bounded) {
            let err = request.unwrap_err();
            prop_assert_eq!(err.param.as_deref(), Some("tools"));
            prop_assert_eq!(err.status, 400);
        } else {
            let request = responses_strict::prompt_request(request.unwrap(), &api);
            let prompt = request.render_tools.as_ref().unwrap_or(&request.tools);
            prop_assert_eq!(prompt.len(), flags.len());
            for (i, (flag, bounded)) in flags.iter().enumerate() {
                prop_assert_eq!(strict(&request.tools[i]), Some(flag.unwrap_or(structured && !bounded)));
                prop_assert_eq!(strict(&prompt[i]), if structured { None } else { *flag });
            }
        }
    }

    #[test]
    fn replay_tool_rounds(rounds in prop::collection::vec(("[aé水]{0,8}", "(?s).{0,16}", "(?s).{0,10}"), 1..5),
                          wrong in any::<usize>()) {
        for responses in [false, true] {
            let chat = replay(&rounds, responses, None);
            let request = validate_request(&chat, "chat", &opts("test")).unwrap();
            prop_assert!(request.stream && request.include_usage);
            prop_assert_eq!(request.max_tokens, 32);
            let messages = request.messages;
            prop_assert_eq!(messages.len(), 1 + 2 * rounds.len());
            for (i, (thought, argument, result)) in rounds.iter().enumerate() {
                let assistant = &messages[2*i+1];
                let id = Value::str(format!("c{i}"));
                assert_py_eq(assistant.get("reasoning_content").unwrap(), &Value::str(thought));
                assert_py_eq(assistant.get("content").unwrap(), &Value::str("checking"));
                let calls = list(assistant, "tool_calls");
                prop_assert_eq!(calls.len(), 1);
                assert_py_eq(calls[0].get("id").unwrap(), &id);
                let function = calls[0].get("function").unwrap();
                assert_py_eq(function.get("name").unwrap(), &Value::str("read"));
                assert_py_eq(function.get("arguments").unwrap(), &Value::Dict(dict! {"value" => argument}));
                let tool = &messages[2*i+2];
                assert_py_eq(tool.get("tool_call_id").unwrap(), &id);
                assert_py_eq(tool.get("content").unwrap(), &Value::str(result));
            }
            let invalid = replay(&rounds, responses, Some(wrong % rounds.len()));
            let err = validate_request(&invalid, "chat", &opts("test")).unwrap_err();
            prop_assert_eq!(err.param.as_deref(), Some("messages"));
        }
    }

    #[test]
    fn multimodal_parts_keep_order(parts in prop::collection::vec((any::<bool>(), "[a-z水é]{1,6}"), 1..8)) {
        let mut openai = vec![];
        let mut anthropic = vec![];
        let mut expected = vec![];
        for (image, text) in parts {
            if image {
                let url = format!("https://example.org/{text}.png");
                openai.push(Value::Dict(dict! {"type" => "input_image", "image_url" => &url}));
                anthropic.push(Value::Dict(dict! {"type" => "image", "source" => dict! {"type" => "url", "url" => &url}}));
                expected.push(Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}}));
            } else {
                openai.push(Value::Dict(dict! {"type" => "input_text", "text" => &text}));
                let part = Value::Dict(dict! {"type" => "text", "text" => text});
                anthropic.push(part.clone());
                expected.push(part);
            }
        }
        let user = |content: Vec<Value>| vec![Value::Dict(dict! {"role" => "user", "content" => content})];
        let a = responses_api::chat_body(&Value::Dict(dict! {"input" => user(openai)})).unwrap();
        let b = messages_api::chat_body(&Value::Dict(dict! {"messages" => user(anthropic), "max_tokens" => 8})).unwrap();
        let messages = Value::List(user(expected));
        for chat in [a, b] {
            assert_py_eq(chat.get("messages").unwrap(), &messages);
        }
    }
}

#[test]
fn strict_defaults_align_with_request_wide_tag_budget_and_envelope() {
    let ref_params = |count: usize, target: Value| {
        let names: Vec<String> = (0..count).map(|i| format!("p{i}")).collect();
        let props: crucible_server::Dict = names
            .iter()
            .map(|k| (k.clone(), Value::Dict(dict! {"$ref" => "#/$defs/a"})))
            .collect();
        Value::Dict(dict! {
            "type" => "object", "properties" => props,
            "required" => names.into_iter().map(Value::str).collect::<Vec<_>>(),
            "$defs" => dict! {"a" => target},
        })
    };
    let ipv6 = j(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
    // Parallel Qwen single unset tool with 17 $ref ipv6 fields falls back cleanly instead of HTTP 400.
    let api = Value::Dict(dict! {
        "input" => "hi",
        "tools" => vec![Value::Dict(dict! {
            "type" => "function", "name" => "f", "parameters" => ref_params(17, ipv6.clone()),
        })],
    });
    let mut chat = responses_api::chat_body(&api).unwrap();
    responses_strict::strict_default(&mut chat, true, None);
    let req = validate_request(&chat, "chat", &opts("test")).unwrap();
    assert_eq!(strict(&req.tools[0]), Some(false));

    // Sequential multi-tool accumulation across Qwen, Hy4, and DeepSeek-V4.1.
    let pair = Value::Dict(dict! {
        "input" => "hi",
        "parallel_tool_calls" => false,
        "tools" => vec![
            Value::Dict(dict! {"type" => "function", "name" => "f", "parameters" => ref_params(17, ipv6.clone())}),
            Value::Dict(dict! {"type" => "function", "name" => "g", "parameters" => ref_params(16, ipv6)}),
        ],
    });
    for form in [None, Some("hy4"), Some("deepseekv41")] {
        let mut options = opts("test");
        options.call_form = form.map(str::to_owned);
        let mut chat = responses_api::chat_body(&pair).unwrap();
        responses_strict::strict_default(&mut chat, true, form);
        let req = validate_request(&chat, "chat", &options).unwrap();
        assert_eq!((strict(&req.tools[0]), strict(&req.tools[1])), (Some(true), Some(false)), "{form:?}");
    }
}
