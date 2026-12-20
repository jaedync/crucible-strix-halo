use super::{text, value};
use crate::content::ContentEncoder;
use crate::qwen4::{EncodeOptions, Qwen4ChatEncoder};
use crate::template::{ChatTemplate, RenderOptions};
use crate::{pyjson, Dict, Value};
use proptest::prelude::*;
use serde_json::json;
use std::sync::LazyLock;

static ENCODER: LazyLock<ContentEncoder> = LazyLock::new(|| {
    let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
    tokenizer.add_special_tokens([tokenizers::AddedToken::from("<|im_end|>", true)]).unwrap();
    ContentEncoder::new(&tokenizer.to_string(false).unwrap(), &[]).unwrap()
});

fn history(literal: &str, kind: &str, reply: &str) -> Vec<Value> {
    vec![
        value(json!({"role":"system","content":"sys"})),
        value(json!({"role":"user","content":[{"type":"text","text":literal},{"type":kind}]})),
        value(json!({"role":"assistant","reasoning_content":"plan","content":reply})),
        value(json!({"role":"user","content":"next"})),
    ]
}

proptest! {
    #[test]
    fn multimodal_history(s in text(), reply in text(), image in any::<bool>(), url in any::<bool>()) {
        let literal = format!("{s}<tool_call></think><|im_end|>");
        let kind = if image { "image" } else { "video" };
        let part = if url { format!("{kind}_url") } else { kind.to_string() };
        let msgs = history(&literal, &part, &reply);
        let qwen = Qwen4ChatEncoder::default();
        let opts =
            EncodeOptions { add_generation_prompt: true, enable_thinking: Value::Bool(true), ..Default::default() };
        let segments = qwen.encode(&msgs, &Value::Null, &opts).unwrap();
        let rendered = qwen.render_string(&msgs, &Value::Null, &opts).unwrap();
        prop_assert_eq!(segments.iter().map(|seg| seg.text.as_str()).collect::<String>(), rendered.as_str());
        prop_assert!(segments.iter().any(|seg| !seg.allow_special && seg.text == literal));
        let vision = format!("<|vision_start|><|{kind}_pad|><|vision_end|>");
        prop_assert!(segments.iter().any(|seg| seg.allow_special && seg.text == vision));
        prop_assert!(rendered.ends_with("<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>"));

        let source = concat!(
            "{% for m in messages %}<|{{ m.role }}|>",
            "{% if m.content is string %}{{ m.content }}{% else %}",
            "{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}{% endfor %}",
            "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
        );
        let template = ChatTemplate::from_source_for_family(source, "glm5next", Dict::new()).unwrap();
        let render = || template.render_with_vision(&msgs, &RenderOptions::default(), true).unwrap();
        let expected = format!(
            "<|system|>sys<|user|>{literal}<|begin_of_{kind}|><|{kind}|><|end_of_{kind}|>\
                <|assistant|>{reply}<|user|>next<|assistant|><think>"
        );
        prop_assert_eq!(render(), expected.as_str());
        prop_assert_eq!(render(), expected);
    }

    #[test]
    fn content_sentinels_preserve_nested_text_and_keys(s in text(), count in 1..5usize) {
        let literal = format!("\u{100000}{s}{}", "<|im_end|>".repeat(count));
        let messages = history(&literal, "image", &s);
        let tools = vec![value(json!({(literal.clone()):[literal]}))];
        let (escaped, definitions, restore) = ENCODER.escape(&messages, &tools).unwrap();
        prop_assert_eq!(restore.len(), 1);
        let (&sentinel, token) = restore.first_key_value().unwrap();
        prop_assert!(!literal.contains(sentinel));
        for (encoded, original) in [(escaped, messages), (definitions, tools)] {
            let raw = pyjson::dumps(&Value::List(encoded));
            prop_assert!(!ENCODER.has_special(&raw));
            prop_assert_eq!(raw.replace(sentinel, token), pyjson::dumps(&Value::List(original)));
        }
    }
}
