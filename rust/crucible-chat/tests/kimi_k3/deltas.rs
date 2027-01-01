use super::*;

#[test]
fn live_reasoning_can_start_before_the_first_boundary() {
    let req = policy();
    let mut parser = Parser::streaming(&TK, Channel::Think, &req, 20_000).unwrap();
    let first = parser.feed(&[97; 18_001]).unwrap();
    assert_eq!(first.reasoning_content.len(), 18_001);
    let last = parser.feed(&wire("↓think§↑response§ok")).unwrap();
    assert!(last.reasoning_content.is_empty());
    assert_eq!(last.content, "ok");
    assert!(parser.finish("stop").unwrap().delta.reasoning_content.is_empty());
    parser.reset(Channel::Think);
    assert_eq!(parser.feed(&[98]).unwrap().reasoning_content, "b");
    assert!(parser.feed(&[98; 20_000]).is_err());
}

#[test]
fn provisional_deltas_reduce_to_the_single_unary_classification() {
    let req = policy();
    for text in ["abc↓response§", "abc↓think§↑response§yes", "↑think§private↓response§", "abc↑response§yes", "abc"]
    {
        let ids = wire(text);
        let expected = parse(&TK, Channel::Think, &req, LIMIT, &ids, "stop").unwrap();
        for split in 0..=ids.len() {
            let mut parser = Parser::streaming(&TK, Channel::Think, &req, LIMIT).unwrap();
            let mut all = Delta::default();
            all.append(parser.feed(&ids[..split]).unwrap());
            all.append(parser.feed(&ids[split..]).unwrap());
            all.append(parser.finish("stop").unwrap().delta);
            assert_eq!(normalize(&all), normalize(&expected.delta), "{text} at {split}");
        }
    }
}

#[test]
fn invalid_utf8_matches_lossy_decode_across_single_byte_ids() {
    let req = policy();
    let mut parser = Parser::new(&TK, Channel::Response, &req, 256).unwrap();
    for start in [0x80, 0xc0, 0xc2, 0xe0, 0xed, 0xf0, 0xf4, 0xff] {
        for next in 0..=255u8 {
            let bytes = [start, next, 0x80, 0xc2, 0xa2, 0xf0, 0x9f];
            parser.reset(Channel::Response);
            let mut output = String::new();
            for byte in bytes {
                output.push_str(&parser.feed(&[u32::from(byte)]).unwrap().content);
            }
            output.push_str(&parser.finish("length").unwrap().delta.content);
            assert_eq!(output, String::from_utf8_lossy(&bytes));
        }
    }
}

#[test]
fn errors_keep_valid_prefix_without_releasing_calls() {
    let req = policy();
    let mut parser = Parser::new(&TK, Channel::Response, &req, LIMIT).unwrap();
    let mut ids = wire("valid💡");
    ids.push(399);
    assert!(parser.feed(&ids).is_err());
    assert_eq!(parser.take_error_prefix().content, "valid💡");
    assert!(parser.take_error_prefix().content.is_empty());
    parser.reset(Channel::Response);
    assert!(parser.feed(&wire(&format!("text↑tools§{CALL}↑bogus§"))).is_err());
    let before = parser.take_error_prefix();
    assert_eq!(before.content, "text");
    assert!(before.tool_calls.is_empty());
    parser.reset(Channel::Response);
    assert!(parser.feed(&ids).is_err());
    parser.reset(Channel::Response);
    assert!(parser.take_error_prefix().content.is_empty());
}

#[test]
fn error_before_boundary_keeps_ambiguous_text_private() {
    let req = policy();
    let mut parser = Parser::new(&TK, Channel::Think, &req, LIMIT).unwrap();
    assert!(parser.feed(&[97, 98, 399]).is_err());
    let prefix = parser.take_error_prefix();
    assert!(prefix.content.is_empty());
    assert_eq!(prefix.reasoning_content, "ab");
}

#[test]
fn prompt_supplies_the_complete_tool_policy_for_parsing() {
    let msgs = v(r#"[{"role":"system","tools":[{"type":"function","function":{"name":"extra"}}]}]"#);
    let req = ToolRequest { tool_choice: v(r#"{"type":"function","function":{"name":"extra"}}"#), ..policy() };
    let p = render(&TK, msgs.as_list().unwrap(), &req, Options::default()).unwrap();
    assert_eq!(p.active_tools.tools.len(), 2);
    assert_eq!(p.active_tools.choice_name(), Some("extra"));
    let mut parser = Parser::new(&TK, p.initial_channel, &p.active_tools, LIMIT).unwrap();
    parser.feed(&wire(r#"↑tools§↑call tool="extra" index="1"§↓call§↓tools§"#)).unwrap();
    assert_eq!(parser.finish("stop").unwrap().delta.tool_calls.len(), 1);
}
