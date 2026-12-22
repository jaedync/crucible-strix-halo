use super::{cuts, functions, output, partitions, text};
use crate::tools::{frame::Scan, hy4::*, hy4_frame, output::Flavor, schema::WorkBudget};
use proptest::prelude::*;
use serde_json::json;

fn pair(key: &str, raw: &str) -> String {
    format!("{ARG_KEY}{key}{ARG_KEY_END}{ARG_VALUE}{raw}{ARG_VALUE_END}")
}

fn block(s: &str, strict: bool, extra: bool) -> (String, serde_json::Value) {
    let tags = if strict { TAGS.concat() } else { "<think></tool_call>".into() };
    let obj = json!({"data":[s, tags]});
    let args = format!("{}{}", pair("x", &obj.to_string()), pair("雪", s));
    let second = if extra { format!("{CALL}f{CALL_END}") } else { String::new() };
    (format!("{CALLS}\n{CALL}f{args}{CALL_END}\n{second}{CALLS_END}"), json!({"x":obj,"雪":s}))
}

#[test]
fn partial_second_key_close_keeps_strict_block_open() {
    let req = output::request(true);
    let defs = req.definitions().unwrap();
    let obj = json!({"tag":CALL_END});
    let prefix = format!("{CALLS}{CALL}f{}{ARG_KEY}雪</arg_", pair("x", &obj.to_string()));
    assert_eq!(hy4_frame::block_end(&prefix, &defs, &mut WorkBudget::new()).unwrap(), Scan::Open);
}

proptest! {
    #[test]
    fn typed_and_raw_arguments(s in text(), strict in any::<bool>(), parallel in any::<bool>(), cuts in cuts()) {
        let req = output::request(strict);
        let defs = req.definitions().unwrap();
        let (body, args) = block(&s, strict, parallel);
        let end = hy4_frame::block_end(&body, &defs, &mut WorkBudget::new()).unwrap();
        prop_assert_eq!(end, Scan::At(body.len() - CALLS_END.len()));
        let input = format!("雪{s}{body}");
        let (content, calls) = parse_tool_calls(&input, &defs, &mut WorkBudget::new()).unwrap();
        let mut expected = vec![("f".into(), args)];
        if parallel {
            expected.push(("f".into(), json!({})));
        }
        prop_assert_eq!(functions(&calls), expected.clone());
        for pieces in partitions(&input, &cuts) {
            let run = output::parse(Flavor::Hy4, &req, &pieces);
            prop_assert_eq!(&run.content, &content);
            prop_assert_eq!(&run.calls, &expected);
            prop_assert_eq!(run.reason, "tool_calls");
            prop_assert_eq!(run.invalid, None);
        }
    }

    #[test]
    fn truncated_blocks_give_whole_calls_or_content(s in text(), cuts in cuts(), index in 0..1024usize, strict in any::<bool>()) {
        let req = output::request(strict);
        let defs = req.definitions().unwrap();
        let (body, args) = block(&s, strict, true);
        let at = body.char_indices().nth(index % body.chars().count()).unwrap().0;
        let prefix = &body[..at];
        if prefix.starts_with(CALLS) {
            let frame = hy4_frame::block_end(prefix, &defs, &mut WorkBudget::new()).unwrap();
            prop_assert_eq!(frame, Scan::Open);
        }
        let input = format!("雪{prefix}");
        let (content, calls) = parse_tool_calls(&input, &defs, &mut WorkBudget::new()).unwrap();
        prop_assert!(calls.is_empty());
        prop_assert_eq!(&content, &input);
        let whole = output::parse(Flavor::Hy4, &req, &[&input]);
        if whole.calls.is_empty() {
            prop_assert_eq!(&whole.content, &content);
        } else {
            // The turn ended and the block lacks only end tags.
            prop_assert!(!strict);
            prop_assert_eq!(whole.content.as_str(), "雪");
            for (key, value) in whole.calls.iter().flat_map(|(_, given)| given.as_object().unwrap()) {
                prop_assert_eq!(value, &args[key]);
            }
        }
        for pieces in partitions(&input, &cuts).into_iter().skip(1) {
            prop_assert_eq!(&output::parse(Flavor::Hy4, &req, &pieces), &whole);
        }
    }
}
