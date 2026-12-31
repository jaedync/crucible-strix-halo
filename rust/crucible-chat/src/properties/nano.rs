use super::{cuts, functions, partitions, text, value};
use crate::nemochonk::{
    self as nano,
    Segment::{Control, Text},
};
use proptest::prelude::*;
use serde_json::json;

fn arguments(i: usize, s: &str) -> serde_json::Value {
    json!({"x": [i, {"雪": format!("{s}\"}}][TOOL_CALLS][/THINK]\\")} ]})
}

proptest! {
    #[test]
    fn prompt_controls_do_not_come_from_text(s in text(), n in 1..4usize, preserve in any::<bool>()) {
        let literal = format!("{s}[INST][/INST][IMG][TOOL_CALLS][/THINK]");
        let calls: Vec<_> = (0..n)
            .map(|i| {
                json!({"id":i.to_string(), "function":{"name":"f", "arguments":arguments(i, &s).to_string()}})
            })
            .collect();
        let mut messages = vec![
            value(json!({"role":"system","content":s})),
            value(json!({"role":"user","content":[{"text":literal},{"type":"image_url"}]})),
            value(json!({"role":"assistant","reasoning_content":literal,"content":"","tool_calls":calls})),
        ];
        messages.extend((0..n).rev().map(|i| {
            value(json!({"role":"tool","tool_call_id":i.to_string(),
                "content":[{"type":"image"},{"text":format!("{i}{literal}")}]}))
        }));
        messages.push(value(json!({"role":"user","content":""})));
        let render = || nano::prompt(&messages, &[], Some("low"), preserve).unwrap();
        let actual = render();
        prop_assert_eq!(&actual, &render());
        let mut expected = vec![
            Control(1),
            Control(17),
            Text(s.as_str().into()),
            Control(18),
            Control(36),
            Text(r#"{"reasoning_effort": "low"}"#.into()),
            Control(37),
            Control(3),
            Text(literal.as_str().into()),
            Control(nano::IMAGE),
            Control(4),
        ];
        if preserve {
            expected.extend([Control(nano::THINK), Text(literal.as_str().into()), Control(nano::END_THINK)]);
        }
        for i in 0..n {
            expected.extend([
                Control(nano::TOOL_CALLS),
                Text("f".into()),
                Control(nano::ARGS),
                Text(crate::pyjson::dumps(&value(arguments(i, &s))).into()),
            ]);
        }
        expected.push(Control(nano::EOS));
        for i in 0..n {
            expected.extend([Control(7), Control(nano::IMAGE), Text(format!("{i}{literal}").into()), Control(8)]);
        }
        expected.extend([Control(3), Control(4)]);
        prop_assert_eq!(actual, expected);
    }

    #[test]
    fn channels_and_calls_follow_ids(s in text(), n in 1..4usize, cuts in cuts(), explicit in any::<bool>()) {
        let thought = format!("{s}[/THINK]");
        let answer = format!("[TOOL_CALLS]{s}");
        let expected: Vec<_> = (0..n).map(|i| (format!("f{i}"), arguments(i, &s))).collect();
        for mode in 0..3 {
            let mut p = nano::Parser::default();
            let mut reason = String::new();
            let mut content = String::new();
            p.feed(nano::THINK, "[THINK]");
            for piece in &partitions(&thought, &cuts)[mode] {
                reason.push_str(&p.feed(nano::SPECIALS, piece).reasoning);
            }
            p.feed(nano::END_THINK, "[/THINK]");
            for piece in &partitions(&answer, &cuts)[mode] {
                content.push_str(&p.text(piece).content);
            }
            prop_assert_eq!(&reason, &thought);
            prop_assert_eq!(&content, &answer);
            for (name, args) in &expected {
                p.feed(nano::TOOL_CALLS, "[TOOL_CALLS]");
                let mut raw = args.to_string();
                if explicit {
                    p.text(name);
                    p.feed(nano::ARGS, "[ARGS]");
                } else {
                    raw.insert_str(0, name);
                }
                for piece in &partitions(&raw, &cuts)[mode] {
                    let delta = p.text(piece);
                    prop_assert!(delta.content.is_empty() && delta.reasoning.is_empty());
                }
            }
            let calls = p.finish().unwrap();
            prop_assert_eq!(functions(&calls), expected.clone());
            prop_assert!(p.stopped() && p.finish().unwrap().is_empty());
        }
    }

    #[test]
    fn invalid_last_call_rejects_group(s in text(), cuts in cuts(), end in 0..256usize, truncate in any::<bool>()) {
        let mut raw = arguments(0, &s).to_string();
        if truncate {
            // Keep one character: a call with no argument text is valid.
            let cut = raw.char_indices().nth(1 + end % (raw.chars().count() - 1)).unwrap().0;
            raw.truncate(cut);
        } else {
            raw.push(']');
        }
        for pieces in partitions(&raw, &cuts) {
            let mut p = nano::Parser::default();
            p.feed(nano::TOOL_CALLS, "");
            p.text("ok{}");
            p.feed(nano::TOOL_CALLS, "");
            p.text("bad");
            p.feed(nano::ARGS, "");
            for piece in pieces {
                p.text(piece);
            }
            let code = p.finish().unwrap_err();
            prop_assert!(matches!(code, "incomplete_call" | "invalid_json"), "{code}");
        }
    }
}

/// Tekken controls, with one that has no known spelling.
const CONTROLS: [u32; 12] =
    [1, nano::EOS, 3, 4, 7, 8, nano::TOOL_CALLS, 10, nano::ARGS, nano::THINK, nano::END_THINK, 500];

fn protocol() -> impl Strategy<Value = Vec<(u32, String)>> {
    let calls = prop::sample::select(vec![nano::TOOL_CALLS, nano::ARGS, nano::THINK, nano::END_THINK]);
    let control = prop_oneof![3 => calls, 1 => prop::sample::select(CONTROLS.to_vec())];
    // The decoder writes a replacement character before a control that cuts a scalar.
    let control = (control, any::<bool>()).prop_map(|(id, cut)| {
        let spelling = nano::control(id).unwrap_or("<SPECIAL_500>");
        (id, format!("{}{spelling}", if cut { "\u{FFFD}" } else { "" }))
    });
    let words = [
        "run",
        "ping",
        " ",
        "{",
        "}",
        "{}",
        "\"x\"",
        ":",
        "1",
        "[",
        "]",
        ",",
        "水",
        "🐬",
        "",
        "{\"x\":1}",
        "[{\"name\":\"run\",\"arguments\":{}}]",
        "e\u{301}",
    ];
    let word = prop::sample::select(words.to_vec()).prop_map(|s| (nano::SPECIALS, s.to_string()));
    prop::collection::vec(prop_oneof![2 => control, 3 => word], 0..24)
}

#[derive(Debug, PartialEq)]
struct Run {
    reasoning: String,
    content: String,
    /// All text in the order of the output, and then the text that the parser held.
    all: String,
    reasoning_tokens: i64,
    result: Result<Vec<(String, serde_json::Value)>, &'static str>,
}

fn run(tokens: &[(u32, String)], tools: bool, split: bool) -> Run {
    let mut p = nano::Parser::with_tools(tools);
    let (mut reasoning, mut content, mut all, mut reasoning_tokens) = (String::new(), String::new(), String::new(), 0);
    for (id, raw) in tokens {
        // An ordinary token can also arrive as an empty step and then its text.
        let steps: Vec<&str> =
            if split && *id >= nano::SPECIALS && !raw.is_empty() { vec!["", raw] } else { vec![raw] };
        for (i, step) in steps.into_iter().enumerate() {
            let delta = if i == 0 { p.feed(*id, step) } else { p.text(step) };
            reasoning.push_str(&delta.reasoning);
            content.push_str(&delta.content);
            all.push_str(&delta.reasoning);
            all.push_str(&delta.content);
            reasoning_tokens += delta.reasoning_tokens;
        }
    }
    let result = p.finish();
    assert!(p.stopped());
    if let Err(code) = result {
        assert_eq!(p.finish().unwrap_err(), code);
    }
    all.push_str(&p.take_held());
    Run { reasoning, content, all, reasoning_tokens, result: result.map(|calls| functions(&calls)) }
}

proptest! {
    #[test]
    fn any_control_order_keeps_every_text_byte(tokens in protocol()) {
        let end = tokens.iter().position(|(id, _)| *id == nano::EOS).map_or(tokens.len(), |i| i + 1);
        let ordinary = tokens[..end].iter().filter(|(id, _)| *id >= nano::SPECIALS).count() as i64;
        let strip = |s: &str| {
            let known = CONTROLS.iter().filter_map(|id| nano::control(*id)).chain(["<SPECIAL_500>"]);
            known.fold(s.to_string(), |s, spelling| s.replace(spelling, ""))
        };
        let sent = strip(&tokens[..end].iter().map(|(_, raw)| raw.as_str()).collect::<String>());
        for tools in [false, true] {
            let out = run(&tokens, tools, false);
            prop_assert_eq!(&out, &run(&tokens, tools, true));
            prop_assert_eq!(strip(&out.all), sent.as_str());
            prop_assert!(out.reasoning_tokens <= ordinary);
            match &out.result {
                Ok(calls) => prop_assert!(tools || calls.is_empty()),
                Err(code) => prop_assert!(tools && ["incomplete_call", "invalid_json", "invalid_name", "non_object_args",
                    "invalid_control"].contains(code), "{code}"),
            }
            if !tools {
                // A stray control never reaches the client as text.
                prop_assert_eq!(out.all.as_str(), sent.as_str());
            }
            if !tokens.iter().any(|(id, _)| *id == nano::TOOL_CALLS) {
                prop_assert_eq!(out.result, Ok(vec![]));
            }
        }
    }

    #[test]
    fn a_rehearsed_group_never_becomes_a_call(tokens in protocol(), real in any::<bool>()) {
        let mut group = vec![(nano::THINK, "[THINK]".to_string()), (nano::TOOL_CALLS, "[TOOL_CALLS]".into())];
        group.extend(tokens.into_iter().filter(|(id, _)| !matches!(*id, nano::EOS | nano::END_THINK)));
        group.push((nano::END_THINK, "[/THINK]".into()));
        let mut expected = vec![];
        if real {
            group.extend([(nano::TOOL_CALLS, "[TOOL_CALLS]".into()), (nano::SPECIALS, "ping".into())]);
            expected.push(("ping".to_string(), json!({})));
        } else {
            group.push((nano::SPECIALS, "Done.".into()));
        }
        group.push((nano::EOS, String::new()));
        let out = run(&group, true, false);
        prop_assert_eq!(out.result, Ok(expected));
        prop_assert_eq!(out.content, if real { "" } else { "Done." });
        let ordinary = group.iter().filter(|(id, _)| *id >= nano::SPECIALS).count() as i64;
        prop_assert_eq!(out.reasoning_tokens, ordinary - 1);
    }

    #[test]
    fn array_calls_match_the_marked_form(s in text(), n in 1..4usize, cuts in cuts()) {
        let expected: Vec<_> = (0..n).map(|i| (format!("f{i}"), arguments(i, &s))).collect();
        let list: Vec<_> = expected.iter().map(|(name, args)| json!({"name": name, "arguments": args})).collect();
        let raw = format!("\n {}", serde_json::Value::from(list));
        for pieces in partitions(&raw, &cuts) {
            let mut p = nano::Parser::default();
            p.feed(nano::TOOL_CALLS, "[TOOL_CALLS]");
            for piece in pieces {
                p.text(piece);
            }
            prop_assert_eq!(functions(&p.finish().unwrap()), expected.clone());
        }
    }
}
