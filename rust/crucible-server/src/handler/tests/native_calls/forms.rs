//! Other spellings of a native JSON call, from a model without a grammar.
use super::*;

const LOOSE: &str = r#""tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"read",
    "parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
    {"type":"function","function":{"name":"put","strict":true,"parameters":{"type":"object",
    "properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}]"#;
const PATH: &str = r#"{"path":"a"}"#;

/// The same reply in both stream modes, for a few pieces and for one piece per character.
fn same<E: Tokenizer + Backend + 'static>(extra: &str, make: impl Fn(bool) -> E) -> Reply {
    let mut replies = vec![];
    for chars in [false, true] {
        for stream in [false, true] {
            let body = chat_body(&format!(r#",{LOOSE},"max_tokens":4096{extra}"#), stream);
            replies.push(Reply::read(&serve(CHAT, &body, false, |_| make(chars)), stream));
        }
    }
    let first = replies.remove(0);
    assert!(replies.iter().all(|reply| *reply == first), "{first:?} {replies:?}");
    first
}

fn split(pieces: &[&str], chars: bool) -> Vec<String> {
    let control = |piece: &str| CONTROLS.iter().any(|(_, s)| *s == piece);
    pieces
        .iter()
        .flat_map(|p| match chars && !control(p) {
            true => p.chars().map(String::from).collect(),
            false => vec![p.to_string()],
        })
        .collect()
}

fn nemo(extra: &str, pieces: &[&str], reason: &'static str) -> Reply {
    same(extra, |chars| Nano { pieces: split(pieces, chars), reason })
}

fn ink(payload: &str) -> Reply {
    let text =
        format!("<|message_model|><|content_invoke_tool_json|>{payload}<|end_message|><|content_model_end_sampling|>");
    same(AUTO, |chars| Inkling { pieces: split(&[&text], chars), reason: "stop" })
}

/// The argument fields of a call object: the text of the field, and the arguments that the client gets.
const FIELDS: [(&str, &str); 6] = [
    (r#""arguments":{"path":"a"}"#, PATH),
    (r#""parameters":{"path":"a"}"#, PATH),
    (r#""arguments":"{\"path\":\"a\"}""#, PATH),
    (r#""arguments":null"#, "{}"),
    (r#""arguments":"""#, "{}"),
    (r#""id":"x","type":"function","arguments":{"path":"a"}"#, PATH),
];
/// A field that can hold arguments in the wrong place, two argument fields, and arguments that are no object.
const LOST: [&str; 4] = [
    r#""path":"a""#,
    r#""arguments":{"path":"a"},"parameters":{"path":"b"}"#,
    r#""arguments":"[1]""#,
    r#""arguments":7"#,
];

#[test]
fn an_inkling_call_never_loses_its_arguments() {
    for (fields, arguments) in FIELDS.into_iter().chain([(r#""args":"{\"path\":\"a\"}""#, PATH)]) {
        let reply = ink(&format!(r#"{{"name":"read",{fields}}}"#));
        assert_eq!(reply.calls, calls(&[("read", arguments)]), "{fields}");
        assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("", "tool_calls", None));
    }
    let reply = ink(&format!(r#"{{"type":"function","function":{{"name":"read","arguments":{PATH}}}}}"#));
    assert_eq!(reply.calls, calls(&[("read", PATH)]));
    for fields in LOST.into_iter().chain([r#""args":{},"arguments":{"path":"a"}"#]) {
        let payload = format!(r#"{{"name":"read",{fields}}}"#);
        let reply = ink(&payload);
        assert_eq!((reply.content, reply.reason.as_str(), reply.calls.len()), (payload, "stop", 0));
        assert_eq!(reply.invalid.as_deref(), Some("invalid_json"), "{fields}");
    }
    // The template's field does not hide a field next to it.
    for payload in [
        r#"{"name":"read","args":{},"path":"a"}"#,
        r#"{"name":"read","args":{"path":"a"},"offset":3}"#,
        r#"{"name":"read","type":"bogus","args":{"path":"a"}}"#,
        r#"{"name":"put","args":{"path":"a"},"offset":3}"#,
    ] {
        let reply = ink(payload);
        assert_eq!((reply.content.as_str(), reply.calls.len()), (payload, 0));
        assert_eq!(reply.invalid.as_deref(), Some("invalid_json"));
    }
    let reply = ink(r#"{"name":"read","type":"function","id":"x","args":{"path":"a"},"note":null}"#);
    assert_eq!(reply.calls, calls(&[("read", PATH)]));
    // A strict tool takes the template's form only.
    let reply = ink(&format!(r#"{{"name":"put","arguments":{PATH}}}"#));
    assert_eq!((reply.calls.len(), reply.invalid.as_deref()), (0, Some("invalid_json")));
    assert_eq!(ink(&format!(r#"{{"name":"put","args":{PATH}}}"#)).calls, calls(&[("put", PATH)]));
}

#[test]
fn a_nano_call_object_keeps_its_arguments() {
    for (open, close) in [("[", "]"), ("", ""), ("\n[", "]\n")] {
        let text = |name: &str, fields: &str| format!(r#"{open}{{"name":"{name}",{fields}}}{close}"#);
        for (fields, arguments) in FIELDS {
            let reply = nemo(AUTO, &["[TOOL_CALLS]", &text("read", fields), ""], "stop");
            assert_eq!(reply.calls, calls(&[("read", arguments)]), "{fields}");
            assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("", "tool_calls", None));
        }
        for fields in LOST {
            let text = text("read", fields);
            let reply = nemo(AUTO, &["[TOOL_CALLS]", &text, ""], "stop");
            assert_eq!((reply.content, reply.calls.len()), (format!("[TOOL_CALLS]{text}"), 0));
            assert!(reply.invalid.is_some());
        }
        let reply = nemo(AUTO, &["[TOOL_CALLS]", &text("put", r#""parameters":{"path":"a"}"#), ""], "stop");
        assert_eq!((reply.calls.len(), reply.invalid.is_some()), (0, true));
    }
}

#[test]
fn prose_on_a_new_line_after_a_nano_call_is_content() {
    let call = ["[TOOL_CALLS]", "read", "[ARGS]", PATH];
    let array = r#"[{"name":"read","arguments":{"path":"a"}}]"#;
    let done = |reply: &Reply| (reply.content.clone(), reply.reason.clone(), reply.invalid.clone());
    for head in [&call[..], &["[TOOL_CALLS]", array]] {
        for tail in ["\nDone.", " \r\n\nI read [ARGS]: it is \"{a\"."] {
            let reply = nemo(AUTO, &[head, &[tail, ""]].concat(), "stop");
            assert_eq!(reply.calls, calls(&[("read", PATH)]));
            assert_eq!(done(&reply), (tail.into(), "tool_calls".into(), None));
            // The token limit cuts the turn, so the call is not complete.
            let reply = nemo(AUTO, &[head, &[tail]].concat(), "length");
            assert_eq!((reply.calls.len(), reply.reason.as_str()), (0, "length"));
        }
        // Text on the same line, and more JSON, can belong to the call.
        for tail in ["x", " x", "\n{\"path\":\"b\"}", "\n[1]", "\n}", "\n]", "\n,\"n\":1}", "\n\"n\":1}"] {
            let reply = nemo(AUTO, &[head, &[tail, ""]].concat(), "stop");
            assert_eq!((reply.calls.len(), reply.reason.as_str()), (0, "stop"), "{tail}");
            assert_eq!((reply.content, reply.invalid.as_deref()), (head.concat() + tail, Some("invalid_json")));
        }
    }
    let reply = nemo(AUTO, &[&call[..], &["\nNext.\n"], &call, &["\nDone.", ""]].concat(), "stop");
    assert_eq!((reply.calls.len(), reply.content.as_str()), (2, "\nNext.\n\nDone."));
    // One bad call still rejects the group, with all its text.
    let bad = [&call[..], &["\nNext.\n", "[TOOL_CALLS]", "bad name", ""]].concat();
    let reply = nemo(AUTO, &bad, "stop");
    assert_eq!((reply.calls.len(), reply.content), (0, bad.concat()));
    let reply = nemo(AUTO, &["[TOOL_CALLS]", "put", "[ARGS]", PATH, "\nDone.", ""], "stop");
    assert_eq!((reply.calls.len(), reply.invalid.as_deref()), (0, Some("invalid_json")));
}

#[test]
fn a_stop_string_in_the_prose_after_a_nano_call_ends_the_reply() {
    let pieces = ["[TOOL_CALLS]", "read", "[ARGS]", PATH, "\nDone MARK tail"];
    for (pieces, reason) in [([&pieces[..], &[""]].concat(), "stop"), (pieces.to_vec(), "length")] {
        let reply = nemo(r#","stop":["MARK"]"#, &pieces, reason);
        assert_eq!(reply.calls.len(), 0);
        if reason == "stop" {
            assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("\nDone ", "stop", None));
        }
    }
}

/// A call separates the text around it, so no stop string matches across it.
#[test]
fn a_stop_string_does_not_join_the_prose_around_a_nano_call() {
    let call = ["[TOOL_CALLS]", "read", "[ARGS]", PATH];
    let pieces = [&["MA"], &call[..], &["\nRK", ""]].concat();
    let reply = nemo(r#","stop":["MA\nRK"]"#, &pieces, "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.invalid), ("MA\nRK", "tool_calls", None));
    assert_eq!(reply.calls, calls(&[("read", PATH)]));
    let pieces = [&call[..], &["\nNext."], &call, &["\nDone.", ""]].concat();
    let reply = nemo(r#","stop":["\nNext.\nDone."]"#, &pieces, "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.calls.len()), ("\nNext.\nDone.", "tool_calls", 2));
    // A stop string in one run still ends the reply.
    let reply = nemo(r#","stop":["Next"]"#, &pieces, "stop");
    assert_eq!((reply.content.as_str(), reply.reason.as_str(), reply.calls.len()), ("\n", "stop", 0));
}

#[test]
fn a_grammar_keeps_the_native_forms_exact() {
    let read = r#"{"name":"put","arguments":{"path":"a"}}"#;
    let array = format!("[{read}]");
    for call in [
        vec!["[TOOL_CALLS]", read],
        vec!["[TOOL_CALLS]", &array[..array.len() - 2], "}, ]"],
        vec!["[TOOL_CALLS]", "ping", "[ARGS]", "{}", "\nDone."],
    ] {
        for stream in [false, true] {
            let body = chat_body(&format!(",{LOOSE}"), stream);
            let trace = serve(CHAT, &body, false, |_| Strict(Nano { pieces: split(&call, false), reason: "stop" }));
            let reply = Reply::read(&trace, stream);
            assert_eq!((reply.calls.len(), reply.content), (0, call.concat()));
        }
    }
}
