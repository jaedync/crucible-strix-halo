use super::{partitions, text, value};
use crate::content::{ContentEncoder, EncodingCache, Restore};
use crate::qwen4::{EncodeOptions, Qwen4ChatEncoder};
use crate::template::{ChatTemplate, RenderOptions};
use crate::{glm5next, inkling2, muse_glimmer, pyjson, pystr, Dict, Value};
use proptest::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

static ENCODER: LazyLock<ContentEncoder> = LazyLock::new(|| {
    let mut tokenizer = tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::default());
    tokenizer.add_special_tokens([tokenizers::AddedToken::from("<|im_end|>", true)]).unwrap();
    ContentEncoder::new(&tokenizer.to_string(false).unwrap(), &[]).unwrap()
});

const FLASH: [&str; 10] = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
];
/// GLM has control strings with no angle brackets.
const GLM: [&str; 9] = [
    glm5next::ENDOFTEXT_TOKEN,
    glm5next::USER_TOKEN,
    glm5next::OBSERVATION_TOKEN,
    glm5next::GMASK_TOKEN,
    glm5next::SOP_TOKEN,
    glm5next::IMAGE_PLACEHOLDER,
    "/nothink",
    "<arg_key>",
    "</arg_key>",
];
/// Hy4 has a three-byte bar.
const HY4: [&str; 6] = [
    "<\u{ff5c}hy_pad:opensource\u{ff5c}>",
    "<\u{ff5c}hy_start:opensource\u{ff5c}>",
    "<\u{ff5c}hy_end:opensource\u{ff5c}>",
    "<think:opensource>",
    "</think:opensource>",
    "<arg_value:opensource>",
];
/// The first control ID of the test tokenizer. Its bytes and merges have smaller IDs.
const FIRST_CONTROL: u32 = 1000;

/// The control strings of one family, and a template that joins the text parts of a message with no separator.
struct Family {
    names: Vec<&'static str>,
    encoder: ContentEncoder,
    template: ChatTemplate,
}

static FAMILIES: LazyLock<[Family; 5]> = LazyLock::new(|| {
    [
        Family::new(FLASH.to_vec()),
        Family::new(GLM.to_vec()),
        Family::new(HY4.to_vec()),
        Family::new(muse_glimmer::SPECIAL_IDS.map(|(name, _)| name).to_vec()),
        Family::new(inkling2::SPECIAL_IDS.map(|(name, _)| name).to_vec()),
    ]
});

/// A byte-level tokenizer. Its merges cross the split points, so a lost character changes the IDs.
fn byte_level_json(names: &[&str]) -> String {
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let merges = [["<", "|"], ["|", ">"], ["i", "m"], ["<|", "im"], ["e", "n"], ["en", "d"], ["end", "|>"]];
    let tokens = alphabet.iter().map(char::to_string).chain(merges.iter().map(|pair| pair.concat()));
    let controls = || (FIRST_CONTROL..).zip(names);
    let vocab: serde_json::Map<_, _> = (0..)
        .zip(tokens)
        .chain(controls().map(|(id, name)| (id, name.to_string())))
        .map(|(id, token)| (token, json!(id)))
        .collect();
    let added: Vec<_> = controls()
        .map(|(id, name)| {
            json!({"id":id,"content":name,"single_word":false,"lstrip":false,"rstrip":false,
                "normalized":false,"special":true})
        })
        .collect();
    let bytes = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false});
    json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,"normalizer":null,
        "pre_tokenizer":bytes,"post_processor":null,"decoder":bytes,
        "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,
            "end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":vocab,"merges":merges}})
    .to_string()
}

fn restored(text: &str, restore: &Restore) -> String {
    text.chars().map(|c| restore.get(&c).cloned().unwrap_or_else(|| c.to_string())).collect()
}

fn part_message(parts: &[&str]) -> Value {
    let parts: Vec<_> = parts.iter().map(|part| json!({"type":"text","text":part})).collect();
    value(json!({"role":"user","content":parts}))
}

/// Each way to cut a string in two at a character boundary.
fn cuts_in_two(name: &str) -> impl Iterator<Item = (&str, &str)> {
    name.char_indices().skip(1).map(|(at, _)| name.split_at(at))
}

impl Family {
    fn new(names: Vec<&'static str>) -> Family {
        let source = format!(
            "{{% for m in messages %}}{}{{{{ m.role }}}}\n{{% if m.content is string %}}{{{{ m.content }}}}{{% else %}}\
                {{% for p in m.content %}}{{{{ p.text }}}}{{% endfor %}}{{% endif %}}{}\n{{% endfor %}}",
            names[1], names[2]
        );
        Family {
            encoder: ContentEncoder::new(&byte_level_json(&names), &[]).unwrap(),
            template: ChatTemplate::from_source_for_family(&source, "other", Dict::new()).unwrap(),
            names,
        }
    }

    fn render(&self, messages: &[Value]) -> String {
        self.template.render(messages, &RenderOptions::default()).unwrap()
    }

    /// The IDs of a rendered text; its control IDs; and its text.
    fn ids(&self, text: &str, restore: &Restore) -> (Vec<u32>, Vec<u32>, String) {
        let ids = self.encoder.encode(text, restore).unwrap();
        let controls = ids.iter().copied().filter(|id| *id >= FIRST_CONTROL).collect();
        let decoded = self.encoder.tokenizer().decode(&ids, false).unwrap();
        (ids, controls, decoded)
    }

    /// One user message per list of parts: the parts stay in place, and the prompt has the IDs of the joined text.
    fn assert_parts_are_text(&self, messages: &[Vec<&str>]) {
        let split: Vec<_> = messages.iter().map(|parts| part_message(parts)).collect();
        let joined: Vec<_> = messages.iter().map(|parts| part_message(&[&parts.concat()])).collect();
        let (escaped, _, restore) = self.encoder.escape(&split, &[]).unwrap();
        let back = restored(&pyjson::dumps(&Value::List(escaped.clone())), &restore);
        assert_eq!(back, pyjson::dumps(&Value::List(split.clone())), "a part moved or changed");
        let (ids, controls, decoded) = self.ids(&self.render(&escaped), &restore);
        assert_eq!(controls, [FIRST_CONTROL + 1, FIRST_CONTROL + 2].repeat(messages.len()), "{messages:?}");
        assert_eq!(decoded, self.render(&split));
        let (escaped, _, restore) = self.encoder.escape(&joined, &[]).unwrap();
        assert_eq!(ids, self.ids(&self.render(&escaped), &restore).0, "{messages:?}");
    }

    /// A text with no control string, and no part of one at an edge, also after a template trims it.
    fn is_ordinary(&self, text: &str) -> bool {
        let (left, right) = (pystr::lstrip(text), pystr::rstrip(text));
        self.names.iter().all(|name| {
            !text.contains(name)
                && cuts_in_two(name).all(|(head, tail)| {
                    !(text.ends_with(head) || right.ends_with(head) || text.starts_with(tail) || left.starts_with(tail))
                })
        })
    }
}

#[test]
fn every_split_of_every_control_string_over_message_parts_is_text() {
    for family in FAMILIES.iter() {
        for name in &family.names {
            let mut messages: Vec<Vec<&str>> = Vec::new();
            for (head, tail) in cuts_in_two(name) {
                messages.push(vec![head, tail]);
                messages.push(vec!["", head, "", tail, ""]);
                messages.extend(cuts_in_two(tail).map(|(middle, end)| vec![head, middle, end]));
            }
            family.assert_parts_are_text(&messages);
        }
    }
}

/// The template writes one half of the control string, next to a content, an argument name or an argument value.
#[test]
fn a_control_string_that_a_template_completes_is_text() {
    for family in FAMILIES.iter() {
        for (head, tail) in family.names.iter().flat_map(|name| cuts_in_two(name)) {
            for pad in ["", " \n"] {
                let (before, after) = (format!("{head}{pad}"), format!("{pad}{tail}"));
                let call = json!({"function":{"arguments":{(before.clone()):before}}});
                let messages = [
                    value(json!({"role":"tool","content":after})),
                    value(json!({"role":"assistant","tool_calls":[call]})),
                ];
                let (escaped, _, restore) = family.encoder.escape(&messages, &[]).unwrap();
                let calls = escaped[1].get("tool_calls").and_then(Value::as_list).unwrap();
                let arguments = calls[0].get("function").and_then(|f| f.get("arguments")).unwrap();
                let (key, item) = arguments.as_dict().unwrap().first().unwrap();
                let content = escaped[0].get("content").and_then(Value::as_str).unwrap();
                for rendered in [
                    format!("{head}{}", content.trim()),
                    format!("{}{tail}", key.trim()),
                    format!("{}{tail}", item.as_str().unwrap().trim()),
                ] {
                    let (_, controls, decoded) = family.ids(&rendered, &restore);
                    assert_eq!((controls, decoded), (vec![], format!("{head}{tail}")));
                }
            }
        }
    }
}

/// A returned text keeps the control strings that the model wrote. The cut one at its end is text.
#[test]
fn a_replayed_reply_keeps_its_control_strings_and_not_its_edge() {
    let family = Family::new(FLASH.to_vec());
    let reply = "<think>plan</think>\n<|im_";
    let kept = [(0, "<think>".to_string()), (11, "</think>".to_string())].into();
    family.encoder.remember(reply, kept);
    let messages = [value(json!({"role":"assistant","content":reply}))];
    let (escaped, _, restore) = family.encoder.escape(&messages, &[]).unwrap();
    let content = escaped[0].get("content").and_then(Value::as_str).unwrap();
    let (_, controls, decoded) = family.ids(&format!("{content}end|>"), &restore);
    assert_eq!(controls, [FIRST_CONTROL + 8, FIRST_CONTROL + 9]);
    assert_eq!(decoded, format!("{reply}end|>"));
}

#[test]
fn ordinary_content_gets_no_sentinel() {
    let texts =
        ["", " ", "x", "a < b and b > a", "see <|im_ in the docs", "<p>text</p>.", "if (x | y) {", "\u{ff5c}雪", "|"];
    for family in FAMILIES.iter() {
        for text in texts {
            assert!(family.is_ordinary(text), "{text:?}");
            let messages = [part_message(&[text, text]), value(json!({"role":"user","content":text}))];
            let (escaped, _, restore) = family.encoder.escape(&messages, &[]).unwrap();
            assert!(restore.is_empty(), "{text:?} {restore:?}");
            assert_eq!(pyjson::dumps(&Value::List(escaped)), pyjson::dumps(&Value::List(messages.to_vec())));
        }
    }
}

type PieceIds = HashMap<(String, bool), Arc<[u32]>>;

#[derive(Default)]
struct Pieces(Mutex<PieceIds>);

impl EncodingCache for Pieces {
    fn lookup(&self, text: &str, special: bool) -> Option<Arc<[u32]>> {
        self.0.lock().unwrap().get(&(text.to_string(), special)).cloned()
    }

    fn remember(&self, text: &str, special: bool, ids: &[u32]) {
        self.0.lock().unwrap().insert((text.to_string(), special), ids.into());
    }
}

/// GLM has the control string "/nothink", so common text can get a sentinel. The pieces of the earlier turns stay warm.
#[test]
fn an_edge_in_a_new_message_reuses_the_cached_pieces_of_the_others() {
    let (family, cache) = (&FAMILIES[1], Pieces::default());
    let mut messages = Vec::new();
    for text in ["first", "kill the job in src/", "last"] {
        messages.push(value(json!({"role":"user","content":text})));
        let (escaped, _, restore) = family.encoder.escape(&messages, &[]).unwrap();
        assert_eq!(restore.is_empty(), text == "first");
        let rendered = family.render(&escaped);
        let ids = family.encoder.encode_with_cache(&rendered, &restore, Some(&cache)).unwrap();
        assert_eq!(ids, family.encoder.encode(&rendered, &restore).unwrap());
    }
    let pieces = cache.0.lock().unwrap();
    let copies = |text: &str| pieces.keys().filter(|(piece, _)| piece.contains(text)).count();
    assert_eq!(["first", "kill", "last"].map(copies), [1, 1, 1]);
}

/// Client text can hold the sentinel characters. Without a free one, the request fails.
#[test]
fn a_split_control_string_needs_free_sentinels() {
    let family = &FAMILIES[0];
    let high = |last: u32| ('\u{100000}'..=char::from_u32(last).unwrap()).collect::<String>();
    let parts = ["<|im_", "end|>"];
    let two_free = [part_message(&[&high(0x10_FFFB), parts[0], parts[1]])];
    let (escaped, _, restore) = family.encoder.escape(&two_free, &[]).unwrap();
    assert_eq!(restore, Restore::from([('\u{10FFFC}', "_".into()), ('\u{10FFFD}', "e".into())]));
    let (_, controls, decoded) = family.ids(&family.render(&escaped), &restore);
    assert_eq!(controls, [FIRST_CONTROL + 1, FIRST_CONTROL + 2]);
    assert_eq!(decoded, family.render(&two_free));
    let one_free = high(0x10_FFFC);
    assert!(family.encoder.escape(&[part_message(&[&one_free, parts[0], parts[1]])], &[]).is_err());
    assert!(family.encoder.escape(&[part_message(&[&one_free, "text"])], &[]).unwrap().2.is_empty());
}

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
        prop_assert!(segments.iter().any(|seg| !seg.allow_special && *seg.text == *literal));
        let vision = format!("<|vision_start|><|{kind}_pad|><|vision_end|>");
        prop_assert!(segments.iter().any(|seg| seg.allow_special && *seg.text == *vision));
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
        prop_assert_eq!(restore.values().filter(|token| *token == "<|im_end|>").count(), 1);
        prop_assert!(restore.values().all(|token| token == "<|im_end|>" || token.chars().count() == 1));
        prop_assert!(!restore.keys().any(|sentinel| literal.contains(*sentinel)));
        for (encoded, original) in [(escaped, messages), (definitions, tools)] {
            let raw = pyjson::dumps(&Value::List(encoded));
            prop_assert!(!ENCODER.has_special(&raw));
            prop_assert_eq!(restored(&raw, &restore), pyjson::dumps(&Value::List(original)));
        }
    }

    /// Whole and cut control strings in arbitrary text, cut at each character and at random places.
    #[test]
    fn split_control_strings_stay_text(
        family in 0..5usize,
        pieces in prop::collection::vec((text(), any::<prop::sample::Index>(), any::<prop::sample::Index>()), 1..4),
        tail in text(),
        cuts in super::cuts(),
    ) {
        let family = &FAMILIES[family];
        let mut literal = String::new();
        for (before, name, cut) in &pieces {
            let name = name.get(&family.names);
            literal.push_str(before);
            literal.push_str(name);
            // The start of one control string can meet the end of the next one.
            literal.push_str(cuts_in_two(name).nth(cut.index(name.chars().count() - 1)).unwrap().0);
        }
        literal.push_str(&tail);
        family.assert_parts_are_text(&partitions(&literal, &cuts));
    }

    #[test]
    fn only_control_string_edges_add_sentinels(family in 0..5usize, s in text(), t in text()) {
        let family = &FAMILIES[family];
        let messages = [part_message(&[&s, &t])];
        let restore = family.encoder.escape(&messages, &[]).unwrap().2;
        prop_assert_eq!(restore.is_empty(), family.is_ordinary(&s) && family.is_ordinary(&t));
    }
}
