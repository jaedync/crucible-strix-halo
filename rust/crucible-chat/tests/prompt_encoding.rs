//! The fast prompt encoders give the IDs of one plain encode() per piece.
use crucible_chat::content::{restore_text, ContentEncoder, Restore};
use crucible_chat::tokenizer::{HfPair, SegmentTokenizer, REQUIRED_SPECIAL_IDS};
use crucible_chat::tokenizers::{pre_tokenizers::byte_level::ByteLevel, Tokenizer};
use proptest::prelude::*;
use serde_json::{json, Value};
use std::sync::{Arc, LazyLock};

fn spec(model: Value, added: &[(&str, u32)]) -> Value {
    let added: Vec<Value> = added
        .iter()
        .map(|(content, id)| {
            json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true})
        })
        .collect();
    let level = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
    json!({"version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": level, "post_processor": level, "decoder": level, "model": model})
}

/// Every byte, and merges for some common pairs.
fn bpe() -> Value {
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let merges = ["h e", "l l", "he ll", "hell o", "Ġ w", "Ġw o", "< |", "| >", "a b", "ab c"];
    let mut vocab: Vec<String> = alphabet.iter().map(char::to_string).collect();
    vocab.extend(merges.iter().map(|m| m.replace(' ', "")));
    let vocab: serde_json::Map<String, Value> = vocab.into_iter().enumerate().map(|(i, t)| (t, json!(i))).collect();
    json!({"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
        "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
        "vocab": vocab, "merges": merges})
}

static PAIR_JSON: LazyLock<String> = LazyLock::new(|| {
    let mut model = bpe();
    // An added token takes its ID from the vocabulary.
    for (name, id) in REQUIRED_SPECIAL_IDS {
        model["vocab"][name] = json!(id);
    }
    spec(model, &REQUIRED_SPECIAL_IDS).to_string()
});
static CONTENT: LazyLock<ContentEncoder> = LazyLock::new(|| ContentEncoder::new(&PAIR_JSON, &[]).unwrap());

fn slow_ids(tokenizer: &Tokenizer, text: &str) -> Vec<u32> {
    tokenizer.encode(text, false).unwrap().get_ids().to_vec()
}

fn text() -> impl Strategy<Value = String> {
    let control = prop::sample::select(REQUIRED_SPECIAL_IDS.map(|(name, _)| name.to_owned()).to_vec());
    let part = prop_oneof![
        3 => prop::sample::select(vec!["hello", " world", "abc", "<|", "|>", "<|im_", "end|>", "\n", "雪🚲", "e\u{301}"])
            .prop_map(str::to_owned),
        1 => any::<char>().prop_map(String::from),
        2 => control,
    ];
    prop::collection::vec(part, 0..10).prop_map(|parts| parts.concat())
}

#[test]
fn the_plain_tokenizer_equals_a_parse_without_added_tokens() {
    let unigram = json!({"type": "Unigram", "unk_id": 0, "byte_fallback": false,
        "vocab": [["<unk>", 0.0], ["h", -1.1], ["e", -2.345_678_901_234_568], ["he", -0.1], ["l", -3.3], ["o", -0.7]]});
    let words = json!({"type": "WordLevel", "unk_token": "hello", "vocab": {"hello": 0, "world": 1}});
    for model in [bpe(), unigram, words] {
        let text = spec(model.clone(), &[("<|im_end|>", 900), ("hello", 901)]).to_string();
        let pair = HfPair::from_json(&text).unwrap();
        let plain: Tokenizer = spec(model, &[]).to_string().parse().unwrap();
        let full: Tokenizer = text.parse().unwrap();
        let same = |a: &Tokenizer, b: &Tokenizer| {
            let value = |t: &Tokenizer| serde_json::from_str::<Value>(&t.to_string(false).unwrap()).unwrap();
            assert_eq!(value(a), value(b));
        };
        same(&pair.plain, &plain);
        same(&pair.full, &full);
        for input in ["hello<|im_end|>hello", "", "he llo"] {
            assert_eq!(HfPair::encode(&pair.plain, input).unwrap(), slow_ids(&plain, input));
            assert_eq!(HfPair::encode(&pair.full, input).unwrap(), slow_ids(&full, input));
        }
    }
}

#[test]
fn a_bad_tokenizer_json_keeps_its_error() {
    let error = |text: &str| HfPair::from_json(text).err().unwrap().to_string();
    let empty = "tokenizer: tokenizer.json contains an empty added token.";
    assert_eq!(error(&spec(bpe(), &[("<|im_end|>", 900), ("", 901)]).to_string()), empty);
    // The added tokens come before a model that does not load.
    assert_eq!(error(&spec(json!({"type": "Nothing"}), &[("", 901)]).to_string()), empty);
    let syntax = serde_json::from_str::<Value>("{\"a\":").unwrap_err();
    assert_eq!(error("{\"a\":"), format!("tokenizer: tokenizer.json: {syntax}"));
    let model = spec(json!({"type": "Nothing"}), &[]).to_string();
    let parse = model.parse::<Tokenizer>().unwrap_err();
    assert_eq!(error(&model), format!("tokenizer: tokenizer.json: {parse}"));
}

/// A batch pads each text to the longest one of the batch.
#[test]
fn a_padding_tokenizer_encodes_each_text_alone() {
    let mut model = spec(bpe(), &[]);
    model["padding"] = json!({"strategy": "BatchLongest", "direction": "Right", "pad_to_multiple_of": null,
        "pad_id": 0, "pad_type_id": 0, "pad_token": "!"});
    let pair = HfPair::from_json(&model.to_string()).unwrap();
    let long = "hello world ".repeat(4000);
    let found = HfPair::encode_all(&pair.plain, &["a", &long]).unwrap();
    assert_eq!(found, [slow_ids(&pair.plain, "a"), slow_ids(&pair.plain, &long)]);
    assert_eq!(found[0].len(), 1);
}

#[test]
fn an_empty_added_token_comes_before_a_model_that_panics() {
    let mut model = spec(json!({"type": "BPE", "vocab": {"a": 1, "b": 2}, "merges": ["a b"]}), &[("", 901)]);
    model["model"]["continuing_subword_prefix"] = json!("XX");
    let error = HfPair::from_json(&model.to_string()).err().unwrap().to_string();
    assert_eq!(error, "tokenizer: tokenizer.json contains an empty added token.");
}

#[test]
fn long_segments_match_one_encoding_each() {
    let dir = std::env::temp_dir().join(format!("crucible-chat-segments-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), &*PAIR_JSON).unwrap();
    let hf = SegmentTokenizer::load(&dir, false).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let long: Vec<String> = (0..12).map(|i| format!("hello {i}<|im_end|> abc 雪").repeat(400)).collect();
    let mut segments: Vec<(&str, bool)> = long.iter().enumerate().map(|(i, t)| (t.as_str(), i % 3 == 0)).collect();
    segments.extend([("", true), ("", false), ("<|im_end|>", true), ("<|im_end|>", false)]);
    let plain = HfPair::from_json(&PAIR_JSON).unwrap().plain;
    let expected: Vec<Vec<u32>> = segments
        .iter()
        .map(|&(text, special)| match special {
            false => slow_ids(&plain, text),
            true => {
                let mut ids = Vec::new();
                for (i, part) in text.split("<|im_end|>").enumerate() {
                    ids.extend((i > 0).then_some(hf.control_id("<|im_end|>").unwrap()));
                    ids.extend(slow_ids(&plain, part));
                }
                ids
            }
        })
        .collect();
    assert_eq!(hf.tokenize_segments(&segments).unwrap(), expected);
}

proptest! {
    #[test]
    fn content_ids_match_one_encoding_per_piece(input in text()) {
        let full: &Tokenizer = CONTENT.tokenizer();
        prop_assert_eq!(CONTENT.encode(&input, &Restore::new()).unwrap(), slow_ids(full, &input));
    }

    #[test]
    fn a_split_at_an_added_token_encodes_apart(head in text(), tail in text()) {
        let none = Restore::new();
        let ids = |text: &str| CONTENT.encode(text, &none).unwrap();
        if CONTENT.splits_between(&head, &tail) {
            prop_assert_eq!(ids(&format!("{head}{tail}")), [ids(&head), ids(&tail)].concat());
        }
    }

    #[test]
    fn restored_text_matches_a_character_loop(
        chars in prop::collection::vec(prop_oneof![
            any::<char>(),
            prop::char::range('\u{100000}', '\u{100004}'),
            prop::char::range('\u{f0000}', '\u{10ffff}'),
        ], 0..24),
        table in prop::collection::btree_map(prop::char::range('\u{100000}', '\u{100004}'), ".{0,4}", 0..4),
    ) {
        let input: String = chars.into_iter().collect();
        let restore: Restore = table.into_iter().collect();
        let slow: String =
            input.chars().map(|c| restore.get(&c).cloned().unwrap_or_else(|| c.to_string())).collect();
        let changes = input.chars().any(|c| restore.contains_key(&c));
        prop_assert_eq!(crucible_chat::content::restored_len(&input, &restore), slow.len());
        prop_assert_eq!(restore_text(&input, &restore), changes.then_some(slow));
    }
}

#[test]
fn a_split_inside_an_added_token_is_refused() {
    assert!(CONTENT.splits_between("hi", "<|im_end|>x") && CONTENT.splits_between("hi<|im_", ""));
    assert!(!CONTENT.splits_between("hi<|im_", "<|im_end|>") && !CONTENT.splits_between("hi", "x<|im_end|>"));
}

#[test]
fn a_shared_tokenizer_is_not_parsed_again() {
    let full: Arc<Tokenizer> = Arc::new(PAIR_JSON.parse().unwrap());
    let pair = HfPair::from_parsed(Arc::clone(&full), &PAIR_JSON).unwrap();
    assert!(Arc::ptr_eq(&pair.full, &full));
}
