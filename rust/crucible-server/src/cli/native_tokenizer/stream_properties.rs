//! Same order as CompletionResponse::token and finish (response.rs:307-326,375-384).
use super::drain_utf8;
use crate::stop::StopSequences;
use crucible_chat::thinking::{ThinkSplitter, END};

fn stream(bytes: &[u8], cuts: &[usize]) -> (String, String) {
    let mut buf = Vec::new();
    let mut think = ThinkSplitter::new(true, END, None);
    let mut stops = StopSequences::new(&["終止".into(), "止".into()]);
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut start = 0;
    for &end in cuts.iter().chain([bytes.len()].iter()) {
        buf.extend_from_slice(&bytes[start..end]);
        start = end;
        let text = drain_utf8(&mut buf);
        assert!(buf.len() <= 3);
        let (r, a) = think.feed(&text, None);
        reasoning.push_str(&r);
        content.push_str(&stops.feed(&a));
    }
    assert!(buf.is_empty());
    reasoning.push_str(&think.flush().0);
    content.push_str(&stops.flush());
    assert_eq!(reasoning, think.reasoning);
    if stops.stopped {
        assert_eq!(stops.matched.as_deref(), Some("終止"));
    }
    (reasoning, content)
}

#[test]
fn split_bytes_tags_and_json() {
    // The first close ends text-mode reasoning. A nested open is literal text.
    let reason = "α<think>🧪雪</thin";
    let json = r#"{"v":["é雪🧪",{"s":"a\"b"}],"n":-2.5e2}"#;
    let input = format!("\n{reason}{END}\n{json}終止discard");
    let bytes = input.as_bytes();
    for i in 0..=bytes.len() {
        for j in i..=bytes.len() {
            let (r, a) = stream(bytes, &[i, j]);
            assert_eq!(r, reason);
            assert_eq!(a, json);
            assert!(crucible_chat::pyjson::loads(&a).is_ok());
        }
    }
    for len in 0..END.len() {
        let tail = format!("雪{}", &END[..len]);
        assert_eq!(stream(tail.as_bytes(), &[1]), (tail, String::new()));
    }
}

#[test]
fn token_delimited_reasoning_keeps_literal_tags() {
    let mut think = ThinkSplitter::new(true, END, Some(9));
    for _ in 0..4096 {
        for t in ["<think>", "雪", END, "🧪"] {
            let (r, a) = think.feed(t, Some(8));
            assert_eq!(r, t);
            assert!(a.is_empty());
        }
    }
    assert!(think.thinking);
    assert_eq!(think.feed(END, Some(9)), (String::new(), String::new()));
    assert_eq!(think.feed("\n  {}", Some(1)).1, "  {}");
}

#[test]
fn decoder_matches_bulk_across_incomplete_and_invalid_tails() {
    for lead in 0..=255u8 {
        for tail in [0x00, 0x80, 0x9f, 0xbf, 0xc0, 0xf4, 0xff] {
            let input = [lead, tail, 0x80, 0x81, b'a', 0xf0, 0x9f];
            let mut buf = vec![];
            let mut text = String::new();
            for byte in input {
                buf.push(byte);
                text.push_str(&drain_utf8(&mut buf));
                assert!(buf.len() <= 3);
            }
            text.push_str(&String::from_utf8_lossy(&buf));
            assert_eq!(text, String::from_utf8_lossy(&input));
        }
    }
}
