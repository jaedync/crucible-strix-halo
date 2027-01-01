use super::*;
use crucible_chat::tools::{ToolError, ToolResult};
use proptest::prelude::*;

// Only these four synthetic sentinels have structural IDs.
fn wire(s: &str) -> Vec<u32> {
    let mut out = vec![];
    let mut rest = s;
    while let Some(i) = rest.find(['↑', '↓', '§', '¶']) {
        out.extend(TK.encode(&rest[..i]).unwrap());
        let c = rest[i..].chars().next().unwrap();
        out.push(match c {
            '↑' => O,
            '↓' => C,
            '§' => S,
            _ => E,
        });
        rest = &rest[i + c.len_utf8()..];
    }
    out.extend(TK.encode(rest).unwrap());
    out
}
const LIMIT: usize = 8192;
const CALL: &str = r#"↑call tool="echo" index="1"§↑argument key="a&amp;&quot;&amp;quot;" type="string"§💡<|close|>argument<|sep|>&amp;↓argument§↑argument key="n" type="number"§2.5↓argument§↑argument key="b" type="boolean"§false↓argument§↑argument key="arr" type="array"§[1]↓argument§↑argument key="obj" type="object"§{}↓argument§↑argument key="nil" type="null"§null↓argument§↓call§"#;
const SECOND: &str = r#"↑call tool="echo" index="2"§↑json type="object"§{"ok":true}↓json§↓call§"#;
fn two() -> String {
    format!("↑tools§{CALL}{SECOND}↓tools§↓message§¶")
}
fn normalize(d: &Delta) -> (String, String, Vec<String>) {
    let mut ids = std::collections::HashSet::new();
    let args = d
        .tool_calls
        .iter()
        .enumerate()
        .map(|(i, call)| {
            assert_eq!(call.index, i);
            let id = call.value.get("id").unwrap().as_str().unwrap();
            assert!(id.starts_with("call_") && ids.insert(id));
            let f = call.value.get("function").unwrap();
            assert_eq!(f.get("name").unwrap().as_str(), Some("echo"));
            f.get("arguments").unwrap().as_str().unwrap().to_owned()
        })
        .collect();
    (d.reasoning_content.clone(), d.content.clone(), args)
}
fn unary(s: &str, channel: Channel, req: &ToolRequest, reason: &str) -> ToolResult<Output> {
    parse(&TK, channel, req, LIMIT, &wire(s), reason)
}
fn compare(ids: &[u32], start: Channel, reason: &str, split: usize, bytes: bool, expected: &Output) {
    let req = policy();
    let mut p = Parser::new(&TK, start, &req, LIMIT).unwrap();
    let mut got = Delta::default();
    if bytes {
        let mut left = split;
        for &id in ids {
            let b = TK.token_bytes(id).unwrap();
            let (a, z) = b.split_at(left.min(b.len()));
            for part in [a, z].into_iter().filter(|b| !b.is_empty()) {
                got.append(p.feed_fragment(id, part).unwrap());
            }
            left = left.saturating_sub(b.len());
        }
    } else {
        got.append(p.feed(&ids[..split]).unwrap());
        got.append(p.feed(&ids[split..]).unwrap());
    }
    let end = p.finish(reason).unwrap();
    got.append(end.delta);
    assert_eq!(normalize(&got), normalize(&expected.delta));
    assert_eq!(end.finish_reason, expected.finish_reason);
}
#[test]
fn every_token_and_byte_split() {
    for (s, start, why, think, answer, count) in [
        (format!("inspect💡↓think§↑response§yes↓response§{}", two()), Channel::Think, "stop", "inspect💡", "yes", 2),
        (
            "quoted <|close|>response<|sep|>💡↓response§↓message§discard".into(),
            Channel::Think,
            "stop",
            "",
            "quoted <|close|>response<|sep|>💡",
            0,
        ),
        ("↑think§private↓think§↑response§visible↓response§¶".into(), Channel::Idle, "stop", "private", "visible", 0),
        ("private↑response§visible¶".into(), Channel::Think, "stop", "private", "visible", 0),
        ("raw💡漢字↓response§¶".into(), Channel::Response, "stop", "", "raw💡漢字", 0),
        ("cut↓thi".into(), Channel::Think, "length", "cut", "", 0),
        (format!("plan↑tools§{CALL}↑call tool=\"echo\" index=\"2\"§↑json§{{"), Channel::Think, "length", "plan", "", 1),
    ] {
        let ids = wire(&s);
        let expected = unary(&s, start, &policy(), why).unwrap();
        let (r, a, calls) = normalize(&expected.delta);
        assert_eq!((r.as_str(), a.as_str(), calls.len()), (think, answer, count));
        assert_eq!(expected.finish_reason, if count > 0 && why != "length" { "tool_calls" } else { why });
        if count > 0 {
            assert_eq!(
                calls[0],
                r#"{"a&\"&quot;":"💡<|close|>argument<|sep|>&amp;","n":2.5,"b":false,"arr":[1],"obj":{},"nil":null}"#
            );
        }
        if count == 2 {
            assert_eq!(calls[1], r#"{"ok":true}"#);
        }
        for split in 0..=ids.len() {
            compare(&ids, start, why, split, false, &expected);
        }
        for split in 0..=TK.decode_bytes(&ids).unwrap().len() {
            compare(&ids, start, why, split, true, &expected);
        }
    }
}
#[test]
fn partial_text_stops_and_errors() {
    let req = policy();
    let mut p = Parser::new(&TK, Channel::Think, &req, 12).unwrap();
    assert!(p.feed(&wire("hidden")).unwrap().reasoning_content.is_empty());
    assert!(p.feed(&wire("too much")).is_err());
    p.reset(Channel::Response);
    assert_eq!(p.feed(&[0xf0, 0x9f]).unwrap().content, "");
    assert_eq!(p.feed(&[0x92, 0xa1, EOS, 65]).unwrap().content, "💡");
    assert!(p.stopped());
    p.reset(Channel::Think);
    assert!(p.feed_fragment(O, b"invalid").is_err());
    p.reset(Channel::Response);
    assert!(p.feed(&[399]).is_err());
    let explicit = unary("↑think§private↓response§", Channel::Idle, &req, "stop").unwrap();
    assert_eq!(explicit.delta.reasoning_content, "private");
    assert!(explicit.delta.content.is_empty());
}
#[test]
fn explicit_thought_requires_a_real_think_close() {
    let req = policy();
    for start in [Channel::Idle, Channel::Think] {
        let result = unary(
            "↑think§private↑response§still private↓response§↓think§↑response§visible↓response§¶",
            start,
            &req,
            "stop",
        )
        .unwrap();
        assert_eq!(result.delta.reasoning_content, "privatestill private");
        assert_eq!(result.delta.content, "visible");
        let quoted =
            unary(&format!("↑think§draft↑tools§{CALL}↓tools§↓think§↑response§final"), start, &req, "stop").unwrap();
        assert_eq!(quoted.delta.content, "final");
        assert!(quoted.delta.tool_calls.is_empty());
    }
}
#[test]
fn late_think_close_after_prefilled_tool_boundary() {
    for (first, reason, answer) in [("r", "r", ""), ("a↓response§", "", "a")] {
        let s = format!("{first}↑tools§{CALL}↓tools§↓think§↓message§");
        let result = unary(&s, Channel::Think, &policy(), "stop").unwrap();
        assert_eq!(result.delta.reasoning_content, reason);
        assert_eq!(result.delta.content, answer);
        assert_eq!(result.delta.tool_calls.len(), 1);
    }
}
#[test]
fn truncated_calls() {
    let first = format!("↑tools§{CALL}");
    let complete = unary(&first, Channel::Response, &policy(), "stop").unwrap();
    assert_eq!(complete.finish_reason, "tool_calls");
    let cut = first + "↑call tool=\"echo\" index=\"2\"§";
    assert!(matches!(unary(&cut, Channel::Response, &policy(), "stop"), Err(ToolError::Malformed { .. })));
    let result = unary(&cut, Channel::Response, &policy(), "length").unwrap();
    assert_eq!(result.finish_reason, "length");
    assert_eq!(result.delta.tool_calls.len(), 1);
}

#[test]
fn length_at_every_token_keeps_exactly_the_closed_calls() {
    let ids = wire(&two());
    let req = policy();
    let mut complete = 0;
    for end in 0..=ids.len() {
        if ids[..end].ends_with(&[C, 317, S]) {
            complete += 1;
        }
        let output = parse(&TK, Channel::Think, &req, LIMIT, &ids[..end], "length").unwrap();
        // The message close immediately before E is itself a stop.
        let reason = if end >= ids.len() - 1 { "tool_calls" } else { "length" };
        assert_eq!(output.finish_reason, reason);
        assert_eq!(output.delta.tool_calls.len(), complete, "cut at {end}");
        assert!(output.delta.reasoning_content.is_empty());
        assert!(output.delta.content.is_empty());
    }
    assert_eq!(complete, 2);
}

#[path = "policy.rs"]
mod cases;
#[path = "compat.rs"]
mod compat;
#[path = "deltas.rs"]
mod deltas;
