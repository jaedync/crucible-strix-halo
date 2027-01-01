use super::*;

fn reject(s: &str, req: &ToolRequest) {
    let ids = wire(s);
    let error = unary(s, Channel::Response, req, "stop").unwrap_err();
    assert!(matches!(error, ToolError::Malformed { .. }), "{s}");
    let mut parser = Parser::new(&TK, Channel::Response, req, LIMIT).unwrap();
    for split in 0..=ids.len() {
        parser.reset(Channel::Response);
        let result =
            parser.feed(&ids[..split]).and_then(|_| parser.feed(&ids[split..])).and_then(|_| parser.finish("stop"));
        assert_eq!(result.unwrap_err(), error, "split {split}: {s}");
    }
}
#[test]
fn strict_values_and_duplicate_keys() {
    for json in ["null", "[]", "1", "{", r#"{"a":1,"a":2}"#, r#"{"k":NaN}"#, r#"{"k":1e999}"#, r#"{"k":"\ud800"}"#] {
        reject(&format!(r#"↑tools§↑call tool="echo" index="1"§↑json§{json}↓json§↓call§↓tools§"#), &policy());
    }
    for bad in [
        CALL.replace("2.5", "false"),
        CALL.replace("false", "1"),
        CALL.replace("[1]", "{}"),
        CALL.replace("{}", "[]"),
        CALL.replace("§null", "§1"),
        CALL.replace("number", "int"),
        CALL.replace("\"obj\"", "\"arr\""),
        CALL.replace("echo", "absent"),
        CALL.replace("index=\"1\"", "index=\"0\""),
        CALL.replace("index=", "tool="),
    ] {
        reject(&format!("↑tools§{bad}↓tools§"), &policy());
    }
    reject("↑tools§↓tools§", &policy());
    reject(&format!("↑tools§{}↓tools§", CALL.replace("↓call§", "↑json§{}↓json§↓call§")), &policy());
}
#[test]
fn choices_and_schema() {
    let named = v(r#"{"type":"function","function":{"name":"other"}}"#);
    let mut req = policy();
    req.tools.push(v(r#"{"type":"function","function":{"name":"other"}}"#));
    req.tool_choice = named;
    reject(&two(), &req);
    reject("text", &req);
    req.tool_choice = Value::str("required");
    reject("text", &req);
    assert!(unary(&two(), Channel::Response, &req, "stop").is_ok());
    req.tool_choice = Value::str("none");
    reject(&two(), &req);
    req.tool_choice = Value::str("auto");
    req.parallel_tool_calls = false;
    reject(&two(), &req);
    req.parallel_tool_calls = true;
    req.tools = vec![v(
        r#"{"type":"function","function":{"name":"echo","strict":true,"parameters":{"type":"object","required":["ok"],"properties":{"ok":{"type":"boolean"}}}}}"#,
    )];
    reject(&two(), &req);
}
#[test]
fn explicit_stop_beats_length_for_policy_and_finish_reason() {
    let req = ToolRequest { tool_choice: Value::str("required"), ..policy() };
    for end in ["¶", "↓message§"] {
        assert!(unary(end, Channel::Response, &req, "length").is_err());
        assert_eq!(unary(end, Channel::Response, &policy(), "length").unwrap().finish_reason, "stop");
    }
    assert_eq!(unary(&two(), Channel::Think, &req, "length").unwrap().finish_reason, "tool_calls");
    assert_eq!(unary("cut", Channel::Response, &req, "length").unwrap().finish_reason, "length");
}
#[test]
fn invalid_second_call_never_releases_the_first() {
    let req = ToolRequest { parallel_tool_calls: false, ..policy() };
    let mut parser = Parser::new(&TK, Channel::Response, &req, LIMIT).unwrap();
    let first = parser.feed(&wire(&format!("↑tools§{CALL}"))).unwrap();
    assert!(first.tool_calls.is_empty());
    assert!(parser.feed(&wire(SECOND)).is_err());
    assert!(parser.stopped());
}
proptest! {
    #[test]
    fn chunk_cancel_finish_reset(actions in prop::collection::vec(0u8..32,1..75)){
        let req=policy();
        let ids=wire(&format!("think💡↓think§↑response§ok↓response§{}",two()));
        let mut parser=Parser::new(&TK,Channel::Think,&req,LIMIT).unwrap();
        let mut got=Delta::default();
        let mut offset=0;
        for action in actions {
            if action<=3{
                if action==0 {parser.cancel();prop_assert!(parser.stopped());}
                else if action==1 {
                    let reason = if parser.stopped() {"tool_calls"} else {"length"};
                    let end=parser.finish("length").unwrap();
                    prop_assert_eq!(end.finish_reason,reason);
                }
                parser.reset(Channel::Think);
                got=Delta::default();
                offset=0;
            }else{
                let stop=(offset+usize::from(action)).min(ids.len());
                got.append(parser.feed(&ids[offset..stop]).unwrap());
                offset=stop;
            }
        }
        got.append(parser.feed(&ids[offset..]).unwrap());
        let end=parser.finish("stop").unwrap();
        got.append(end.delta);
        let expected=parse(&TK,Channel::Think,&req,LIMIT,&ids,"stop").unwrap();
        prop_assert_eq!(normalize(&got),normalize(&expected.delta));
        prop_assert_eq!(end.finish_reason,expected.finish_reason);
    }
}
