//! Test the live cursor as well as the public transcript. Final parsing alone hides a stopped stream.
use super::{Flavor, ToolRequest};
use crate::pyjson::{dumps_compact, loads};
use crate::thinking::{ThinkSplitter, END};
use crate::tools::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};
use crate::tools::output::ToolOutput;
use crate::Value;
use proptest::prelude::*;

const Q_CALL: &str = "<tool_call><function=f></function></tool_call>";

fn parser(flavor: Flavor) -> ToolOutput {
    let tool = loads(
        r#"{"type":"function","function":{"name":"f","strict":true,
        "parameters":{"type":"object","properties":{"x":{"type":"string"}}}}}"#,
    )
    .unwrap();
    let request =
        ToolRequest { tools: vec![tool], tool_choice: Value::str("auto"), parallel_tool_calls: true, constraint: true };
    ToolOutput::new(flavor, request, true, false).unwrap()
}

fn hy4_parts() -> (String, String, String) {
    let name = format!("{CALLS}{CALL}f{}", " ".repeat(25));
    let value = format!("{ARG_KEY}x{ARG_KEY_END}{ARG_VALUE}雪");
    (name, value, format!("{ARG_VALUE_END}{CALL_END}{CALLS_END}"))
}

fn arguments(deltas: &[Value]) -> String {
    deltas
        .iter()
        .map(|delta| {
            let call = &delta.get("tool_calls").unwrap().as_list().unwrap()[0];
            call.get("function").unwrap().get("arguments").unwrap().as_str().unwrap()
        })
        .collect()
}

#[test]
fn padded_hy4_name_keeps_live_deltas() {
    let (name, value, end) = hy4_parts();
    for cut in 0..ARG_KEY.len() {
        let mut p = parser(Flavor::Hy4);
        p.feed(&format!("{name}{}", &value[..cut])).unwrap();
        assert!(!p.stream.as_ref().unwrap().stopped, "tag bytes: {cut}");
        p.feed(&format!("{}{end}", &value[cut..])).unwrap();
        let live = p.take_deltas();
        assert_eq!(live.len(), 5);
        assert_eq!(arguments(&live), r#"{"x":"雪"}"#);
        assert!(p.finish("stop").unwrap().1.is_empty());
    }
}

#[test]
fn padded_hy4_cut_keeps_length_and_partial_argument() {
    let (name, value, _) = hy4_parts();
    for split in [false, true] {
        let mut p = parser(Flavor::Hy4);
        if split {
            p.feed(&name).unwrap();
            p.feed(&value).unwrap();
        } else {
            p.feed(&format!("{name}{value}")).unwrap();
        }
        let partial = arguments(&p.take_deltas());
        let (message, tail, reason) = p.finish("stop").unwrap();
        assert_eq!(p.invalid.as_deref(), Some("incomplete_call"));
        assert_eq!(message.get("content").unwrap().as_str().unwrap(), format!("{name}{value}"));
        assert!(tail.is_empty());
        assert_eq!((reason.as_str(), partial.as_str()), ("length", r#"{"x":"雪"#));
    }
}

fn check_spaces(flavor: Flavor, first: &str, next: &str) {
    let mut p = parser(flavor);
    p.feed(first).unwrap();
    let mut raw = first.to_owned();
    for _ in 0..24 {
        raw.push(' ');
        p.feed(" ").unwrap();
        assert_eq!(p.stream.as_ref().unwrap().pos, raw.len());
    }
    p.feed("\u{3000}<tool_c").unwrap();
    raw.push('\u{3000}');
    assert_eq!(p.stream.as_ref().unwrap().pos, raw.len());
    p.feed(next.strip_prefix("<tool_c").unwrap()).unwrap();
    raw.push_str(next);
    assert_eq!(p.calls_text.as_ref(), Some(&raw));
    assert_eq!(arguments(&p.take_deltas()), "{}{}");
    assert_eq!(p.finish("stop").unwrap().2, "tool_calls");
}

#[test]
fn qwen_cursor_consumes_each_gap_byte_once() {
    check_spaces(Flavor::Qwen4, Q_CALL, Q_CALL);
}

#[test]
fn hy4_cursor_consumes_each_gap_byte_once() {
    let call = format!("{CALL}f{CALL_END}");
    check_spaces(Flavor::Hy4, &format!("{CALLS}{call}"), &format!("{call}{CALLS_END}"));
}

#[test]
fn qwen_fallback_drains_the_opener() {
    let mut p = parser(Flavor::Qwen4);
    assert_eq!(p.feed("answer<tool_c").unwrap(), "answer");
    let (message, tail, why) = p.finish("stop").unwrap();
    assert_eq!(message.get("content").unwrap().as_str(), Some("answer<tool_c"));
    assert!(tail.is_empty() && p.fallback);
    assert_eq!(why, "stop");
    assert_eq!(p.invalid.as_deref(), Some("incomplete_call"));
    assert!(p.pending.is_empty());
}

fn repeat_finish(p: &mut ToolOutput) {
    let (first, _, reason) = p.finish("stop").unwrap();
    assert_eq!(reason, "tool_calls");
    let (again, tail, why) = p.finish("length").unwrap();
    assert_eq!(dumps_compact(&again).unwrap(), dumps_compact(&first).unwrap());
    assert_eq!(why, reason);
    assert!(tail.is_empty(), "duplicate tail: {tail:?}");
}

#[test]
fn hy4_rejects_an_overlong_name_before_the_tag() {
    let mut p = parser(Flavor::Hy4);
    p.feed(&format!("{CALLS}{CALL}fx<arg")).unwrap();
    assert!(p.stream.as_ref().unwrap().stopped);
}

#[test]
fn deferred_hy4_call_keeps_its_id() {
    let mut p = parser(Flavor::Hy4);
    p.feed_tail(&format!("{CALLS}{CALL}f{CALL_END}{CALLS_END}")).unwrap();
    repeat_finish(&mut p);
}

#[test]
fn padded_hy4_finish_keeps_the_call_id() {
    let (name, value, end) = hy4_parts();
    let mut p = parser(Flavor::Hy4);
    p.feed(&name).unwrap();
    p.feed(&(value + &end)).unwrap();
    repeat_finish(&mut p);
}

#[test]
fn decoder_tail_completes_the_call_only_once() {
    let (name, value, end) = hy4_parts();
    for (flavor, text) in [(Flavor::Qwen4, Q_CALL.to_owned()), (Flavor::Hy4, name + &value + &end)] {
        let mut p = parser(flavor);
        let cut = text.find("</tool_c").unwrap() + "</tool_c".len();
        p.feed(&text[..cut]).unwrap();
        p.take_deltas();
        p.feed_tail(&text[cut..]).unwrap();
        repeat_finish(&mut p);
    }
}

#[test]
fn late_feeds_cannot_extend_an_open_argument() {
    let (_, value, _) = hy4_parts();
    let input = format!("{CALLS}{CALL}f{value}");
    let mut p = parser(Flavor::Hy4);
    p.feed(&input).unwrap();
    p.take_deltas();
    p.finish("stop").unwrap();
    p.feed("!").unwrap();
    p.feed_tail("!").unwrap();
    assert_eq!(p.calls_text.as_ref(), Some(&input));
    assert!(p.take_deltas().is_empty());
    assert!(p.stream.as_mut().unwrap().advance(&(input + "!")).unwrap().is_empty());
}

#[test]
fn flush_closes_both_thinking_channels() {
    for enabled in [true, false] {
        let mut t = ThinkSplitter::new(enabled, END, None);
        t.feed("plan</th", None);
        t.flush();
        let before = (t.reasoning.clone(), t.answer.clone());
        assert_eq!(t.feed("!", None), (String::new(), String::new()));
        assert_eq!((t.reasoning, t.answer), before);
    }
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]
    #[test]
    fn eof_is_terminal(prefix in any::<bool>(), ops in prop::collection::vec(0..3u8, 1..16)) {
        let mut p = parser(Flavor::Qwen4);
        p.feed(if prefix { "answer<tool_c" } else { "answer" }).unwrap();
        let (message, _, why) = p.finish("stop").unwrap();
        let first = dumps_compact(&message).unwrap();
        for op in ops {
            match op {
                0 => prop_assert!(p.feed("!").unwrap().is_empty()),
                1 => p.feed_tail("!").unwrap(),
                _ => {
                    let (next, deltas, reason) = p.finish("length").unwrap();
                    prop_assert_eq!(&dumps_compact(&next).unwrap(), &first);
                    prop_assert_eq!(&reason, &why);
                    prop_assert!(deltas.is_empty());
                }
            }
            prop_assert_eq!(p.content.as_str(), "answer");
            prop_assert_eq!(p.fallback, prefix);
            prop_assert!(!p.stream.as_ref().unwrap().stopped);
        }
    }
}
