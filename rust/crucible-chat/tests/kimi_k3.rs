use base64::{engine::general_purpose::STANDARD, Engine as _};
use crucible_chat::kimi_k3::*;
use crucible_chat::tools::output::ToolRequest;
use crucible_chat::{pyjson, Value};
use std::sync::LazyLock;

#[path = "kimi_k3/render.rs"]
mod render_tests;
#[path = "kimi_k3/roundtrip.rs"]
mod roundtrip;
#[path = "kimi_k3/stream.rs"]
mod stream;

const O: u32 = 400;
const C: u32 = 401;
const S: u32 = 402;
const E: u32 = 403;
const MEDIA: u32 = 404;
const EOS: u32 = 405;
const CONFIG: &str = r#"{"added_tokens_decoder":{
"400":{"content":"<|open|>","special":false},"401":{"content":"<|close|>","special":false},
"402":{"content":"<|sep|>","special":false},"403":{"content":"<|end_of_msg|>","special":true},
"404":{"content":"<|media_pad|>","special":true},"405":{"content":"[EOS]","special":true},
"406":{"content":"<ordinary>","special":false}}}"#;
fn spec() -> Profile {
    Profile { version: Version::K3, vocab_size: 420, stop_ids: vec![EOS, E], media_id: Some(MEDIA) }
}
fn ranks() -> String {
    let mut rows: String = (0..=255u8).map(|b| format!("{} {b}\n", STANDARD.encode([b]))).collect();
    for (i, s) in [
        "漢字", "a\u{301}", "We're", "123", "456", "  ", "1234", "漢字a", " ab", "ab", "💡", "=\"", "=\"!", "!\"",
        "think", "response", "tools", "call", "message",
    ]
    .iter()
    .enumerate()
    {
        rows.push_str(&format!("{} {}\n", STANDARD.encode(s), 300 + i));
    }
    rows
}
static TK: LazyLock<Tokenizer> = LazyLock::new(|| Tokenizer::from_text(&ranks(), CONFIG, spec()).unwrap());
fn v(s: &str) -> Value {
    pyjson::loads(s).unwrap()
}
fn policy() -> ToolRequest {
    ToolRequest {
        tools: vec![v(r#"{"type":"function","function":{"name":"echo","parameters":{"type":"object"}}}"#)],
        tool_choice: Value::str("auto"),
        parallel_tool_calls: true,
        constraint: false,
    }
}
#[test]
fn splits_and_sparse_rank_boundary() {
    assert_eq!(TK.base_size(), 319);
    assert_eq!(TK.encode("漢字a\u{301}123456  ").unwrap(), [300, 301, 303, 304, 305]);
    assert_eq!(TK.encode("We're ab").unwrap(), [302, 308]);
    let plain = "<|open|><|media_pad|><|im_start|><ordinary>";
    let ids = TK.encode(plain).unwrap();
    assert!(ids.iter().all(|&i| i < 319));
    assert_eq!(TK.decode_bytes(&ids).unwrap(), plain.as_bytes());
    assert!(TK.decode_bytes(&[399]).is_err());
}
#[test]
fn rejects_rank_collisions_and_bad_lines() {
    for suffix in [
        "YQ== 380",
        "eHl6 65",
        "eHl6 400",
        "eHl6 420",
        "@@ 319",
        "YQ== 0 extra",
        "eHl6 -1",
        "eHl6 4294967295",
        "PHxvcGVufD4= 319",
    ] {
        assert!(Tokenizer::from_text(&(ranks() + suffix), CONFIG, spec()).is_err(), "{suffix}");
    }
    assert!(Tokenizer::from_text(&ranks().replacen("AA== 0\n", "", 1), CONFIG, spec()).is_err());
}
#[test]
fn rejects_invalid_profile() {
    for bad in [
        CONFIG.replace("400", "299"),
        CONFIG.replace("400", "401"),
        CONFIG.replace("400", "420"),
        CONFIG.replace("open", "close"),
        CONFIG.replacen("true", "false", 1),
        CONFIG.replace("open", "other"),
        CONFIG.replace("media_pad", "other"),
    ] {
        assert!(Tokenizer::from_text(&ranks(), &bad, spec()).is_err());
    }
    for stops in [vec![399, E], vec![O, E], vec![E, E], vec![MEDIA, E], vec![406, E], vec![EOS]] {
        assert!(Tokenizer::from_text(&ranks(), CONFIG, Profile { stop_ids: stops, ..spec() }).is_err());
    }
    assert!(Tokenizer::from_text(&ranks(), CONFIG, Profile { media_id: Some(EOS), ..spec() }).is_err());
}
