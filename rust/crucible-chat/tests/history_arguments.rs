//! A history call without arguments renders as one with {}, as in the server's history_arguments.
use crucible_chat::{glm5next, inkling2, nemochonk, pyjson, Value};

/// The history as the family renders it, or None for a refusal.
type Render = fn(&[Value]) -> Option<String>;

fn messages(function: &str) -> Vec<Value> {
    let text = format!(
        r#"[{{"role":"user","content":"Go"}},{{"role":"assistant","content":"","tool_calls":[{{"id":"abcdefghi","type":"function","function":{function}}}]}},
        {{"role":"tool","tool_call_id":"abcdefghi","content":"ok"}}]"#
    );
    pyjson::loads(&text).unwrap().as_list().unwrap().to_vec()
}

#[test]
fn a_history_call_without_arguments_has_an_empty_object() {
    let families: [(&str, Render); 3] = [
        ("glm5next", |m| Some(format!("{:?}", glm5next::canonicalize_messages(m, false).ok()?[1]))),
        ("inkling2", |m| Some(format!("{:?}", inkling2::canonicalize_messages(m).ok()?[1]))),
        ("nemochonk", |m| Some(nemochonk::render(&nemochonk::prompt(m, &[], None, true).ok()?))),
    ];
    for (family, render) in families {
        let want = render(&messages(r#"{"name":"ping","arguments":{}}"#));
        assert!(want.is_some());
        for function in [
            r#"{"name":"ping"}"#,
            r#"{"name":"ping","arguments":null}"#,
            r#"{"name":"ping","arguments":""}"#,
            r#"{"name":"ping","arguments":" \n"}"#,
            r#"{"name":"ping","arguments":"{}"}"#,
        ] {
            assert_eq!(render(&messages(function)), want, "{family} {function}");
        }
        for arguments in [r#""[]""#, r#""null""#, "[]", "1", r#""{\"a\":""#, r#""{\"a\":1,\"a\":2}""#] {
            let function = format!(r#"{{"name":"ping","arguments":{arguments}}}"#);
            assert_eq!(render(&messages(&function)), None, "{family} {arguments}");
        }
    }
}
