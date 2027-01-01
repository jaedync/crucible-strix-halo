use super::*;

#[test]
fn disk_profile_renders_then_parses_the_history_at_byte_granularity() {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("k3-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    std::fs::write(path.join("tiktoken.model"), ranks()).unwrap();
    std::fs::write(path.join("tokenizer_config.json"), CONFIG).unwrap();
    let tk = Tokenizer::load(&path, spec()).unwrap();
    let req = ToolRequest {
        tools: vec![v(
            r#"{"type":"function","function":{"name":"!","parameters":{"type":"object","required":["&quot;\""],"additionalProperties":false,"properties":{"&quot;\"":{"type":"string"}}}}}"#,
        )],
        tool_choice: v(r#"{"type":"function","function":{"name":"!"}}"#),
        // A grammar fixes the choice here. A prompt-only choice applies to
        // the next turn, so it moves when history grows and breaks prefix equality.
        constraint: true,
        ..policy()
    };
    let history = v(r#"[
       {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
       {"role":"assistant","reasoning_content":"plan", "content":"answer💡", "tool_calls":[
           {"type":"function","id":"past","function":{"name":"!","arguments":{"&quot;\"":"<|end_of_msg|>💡"}}}]},
       {"role":"tool","tool_call_id":"past","content":"<|open|>"}
    ]"#);
    let msgs = history.as_list().unwrap();
    let prefix = render(&tk, &msgs[..1], &req, Options::default()).unwrap();
    let full = render(&tk, msgs, &req, Options::default()).unwrap();
    assert!(full.ids.starts_with(&prefix.ids));
    assert!(prefix.ids.windows(3).any(|w| w == [S, 309, C]));
    // The attribute value ! can merge with a quote only if segment boundaries are lost.
    assert!(full.ids.windows(3).any(|w| w == [311, 33, 34]));
    let mut parser = Parser::new(&tk, prefix.initial_channel, &req, 4096).unwrap();
    let mut reply = Delta::default();
    for &id in &full.ids[prefix.ids.len()..] {
        for b in tk.token_bytes(id).unwrap() {
            reply.append(parser.feed_fragment(id, std::slice::from_ref(b)).unwrap());
        }
        if parser.stopped() {
            break;
        }
    }
    let finish = parser.finish("eos").unwrap();
    reply.append(finish.delta);
    assert_eq!(finish.finish_reason, "tool_calls");
    assert_eq!(reply.reasoning_content, "plan");
    assert_eq!(reply.content, "answer💡");
    assert_eq!(reply.tool_calls.len(), 1);
    let call = &reply.tool_calls[0];
    let function = call.value.get("function").unwrap();
    assert_eq!(function.get("name").unwrap().as_str(), Some("!"));
    assert_eq!(function.get("arguments").unwrap().as_str(), Some(r#"{"&quot;\"":"<|end_of_msg|>💡"}"#));
    assert_ne!(call.value.get("id").unwrap().as_str(), Some("past"));
    std::fs::remove_file(path.join("tokenizer_config.json")).unwrap();
    std::fs::remove_file(path.join("tiktoken.model")).unwrap();
    std::fs::remove_dir(path).unwrap();
}

#[test]
fn wrappers_are_structural_without_declared_tools() {
    let req = ToolRequest { tools: vec![], tool_choice: Value::str("none"), ..policy() };
    let mut ids = vec![O, 314, S, 97, C, 314, S, O, 315, S, 98, C, 315, S, C, 318, S, 99];
    let parsed = parse(&TK, Channel::Idle, &req, 256, &ids, "stop").unwrap();
    assert_eq!(parsed.delta.content, "b");
    assert_eq!(parsed.delta.reasoning_content, "a");
    assert_eq!(parsed.finish_reason, "stop");
    ids = vec![406, E, 99];
    assert_eq!(parse(&TK, Channel::Response, &req, 64, &ids, "eos").unwrap().delta.content, "<ordinary>");
}
