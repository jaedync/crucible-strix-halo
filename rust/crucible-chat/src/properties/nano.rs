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
            Text(s.clone()),
            Control(18),
            Control(36),
            Text(r#"{"reasoning_effort": "low"}"#.into()),
            Control(37),
            Control(3),
            Text(literal.clone()),
            Control(nano::IMAGE),
            Control(4),
        ];
        if preserve {
            expected.extend([Control(nano::THINK), Text(literal.clone()), Control(nano::END_THINK)]);
        }
        for i in 0..n {
            expected.extend([
                Control(nano::TOOL_CALLS),
                Text("f".into()),
                Control(nano::ARGS),
                Text(crate::pyjson::dumps(&value(arguments(i, &s)))),
            ]);
        }
        expected.push(Control(nano::EOS));
        for i in 0..n {
            expected.extend([Control(7), Control(nano::IMAGE), Text(format!("{i}{literal}")), Control(8)]);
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
                reason.push_str(p.feed(nano::SPECIALS, piece).reasoning);
            }
            p.feed(nano::END_THINK, "[/THINK]");
            for piece in &partitions(&answer, &cuts)[mode] {
                content.push_str(p.text(piece).content);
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
            let cut = raw.char_indices().nth(end % raw.chars().count()).unwrap().0;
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
            prop_assert!(matches!(p.finish(), Err(crate::Error::Value(_))));
        }
    }
}
