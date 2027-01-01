//! Exercise the real encoders and continuation path without loading model weights.
use super::*;
use crate::dict;
use crate::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use crate::sched::clock::FakeClock;
use crate::sched::lines::{int_of, CaptureSink};
use crate::vision::VisionImage;
use proptest::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::LazyLock;

const FLASH: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/qwen_chat_template.jinja"));
const INKLING: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../crucible-chat/tests/fixtures/inkling2_chat_template.jinja"));
// Keep the GLM delimiters around the canonicalized text, including image parts and tool calls.
const GLM: &str = concat!(
    "{% for m in messages %}<|{{ m.role }}|>",
    "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}",
    "{% if m.content is string %}{{ m.content }}{% else %}",
    "{% for part in m.content %}{{ part.text }}{% endfor %}{% endif %}",
    "{% for call in m.tool_calls %}<tool_call>{{ call.function.name }}</tool_call>{% endfor %}{% endfor %}",
    "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
);

fn load(model: &str, added: &[(&str, u32)], template: &str) -> NativeTokenizer {
    let config = format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#);
    // Tests that load the same model run side by side.
    static LOADS: AtomicUsize = AtomicUsize::new(0);
    let load = LOADS.fetch_add(1, Ordering::Relaxed);
    let dir = make_temp_ckpt(&format!("prop-{model}-{load}"), &config, &synthetic_hf_tokenizer_json(added));
    std::fs::write(dir.join("chat_template.jinja"), template).unwrap();
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    tok
}

static FAMILIES: LazyLock<[NativeTokenizer; 6]> = LazyLock::new(|| {
    let mut qwen = flash_added();
    qwen.extend([("<|vision_start|>", 248053), ("<|image_pad|>", 248056), ("<|vision_end|>", 248054)]);
    let mut glm = GLM5NEXT_REQUIRED.to_vec();
    glm.extend([
        ("<|image|>", 154854),
        ("<think>", 154841),
        ("</think>", 154842),
        ("<tool_call>", 154843),
        ("</tool_call>", 154844),
    ]);
    let mut families = [
        load("qwen4_moe", &qwen, FLASH),
        load("qwen4", &qwen, FLASH),
        load("qwen4_exp", &qwen, FLASH),
        load("glm5_next", &glm, GLM),
        vision::deepseekv41::dsv41_tokenizer("prop-deepseek"),
        load("inkling2_loop", &inkling2::SPECIAL_IDS, INKLING),
    ];
    for tok in &mut families {
        tok.enable_piece_cache();
    }
    families
});

fn text() -> impl Strategy<Value = String> {
    prop_oneof![
        4 => prop::collection::vec(any::<char>(), 0..18).prop_map(|v| v.into_iter().collect()),
        2 => prop::sample::select(vec!["", " \n", "雪🦀", "e\u{301}", "\0\t", "<|im_end|>", "</think>",
            "<|user|>", "<|message_user|>", "[INST]", "<tool_call>", "<｜User｜>"]).prop_map(str::to_owned),
    ]
}

fn message(role: &str, content: &str) -> Value {
    Value::Dict(dict! {"role" => role, "content" => content})
}

fn chat(system: &str, user: &str, thinking: bool) -> Request {
    let mut req = Request::new("chat", "crucible", 64, 0);
    req.enable_thinking = thinking;
    req.preserve_thinking = Some(true);
    req.messages = vec![message("system", system), message("user", user)];
    req
}

fn follow(req: &mut Request, reasoning: &str, response: &str, tool: bool) {
    if tool {
        let function = Value::Dict(dict! {"name" => "view", "arguments" => Value::Dict(dict! {"id" => 1})});
        let id = format!("call_{}", req.messages.len());
        let call = Value::Dict(dict! {"type" => "function", "id" => id.clone(), "function" => function});
        req.messages
            .push(Value::Dict(dict! {"role" => "assistant", "content" => "", "tool_calls" => Value::List(vec![call])}));
        req.messages.push(Value::Dict(dict! {"role" => "tool", "tool_call_id" => id, "content" => response}));
    }
    req.messages
        .push(Value::Dict(dict! {"role" => "assistant", "reasoning_content" => reasoning, "content" => response}));
    req.messages.push(message("user", "Next?"));
}

fn boundaries(tok: &NativeTokenizer, req: &Request, ids: &[i64]) -> (usize, usize) {
    let shared = tok.shared_prefix_tokens(req, ids).unwrap();
    let cache = tok.cache_prefix_tokens(req, ids).unwrap();
    let (Value::Int(shared), Value::Int(cache)) = (shared, cache) else { panic!("non-integer boundary") };
    assert!((0..=cache).contains(&shared) && cache <= ids.len() as i64);
    (shared as usize, cache as usize)
}

/// The history as a second rendering and encoding of the whole chat finds it.
fn encoded_history(tok: &NativeTokenizer, req: &Request, ids: &[i64]) -> i64 {
    let mut prefix = tok.encode_chat_ids(req, false, None).unwrap();
    if !req.images.is_empty() {
        prefix = expand_pads(&prefix, &req.images, &tok.vision).unwrap().0;
    }
    if ids.starts_with(&prefix) {
        return prefix.len() as i64;
    }
    match prefix.split_last() {
        Some((last, history)) if tok.stop_ids.contains(last) && ids.starts_with(history) => history.len() as i64,
        _ => int_of(Some(&tok.shared_prefix_tokens(req, ids).unwrap())).unwrap(),
    }
}

fn image(family: VisionFamily, h: i64, w: i64) -> VisionImage {
    VisionImage {
        height: h * family.unit,
        width: w * family.unit,
        unit: family.unit,
        row_end: family.row_end,
        downsample_ratio: family.downsample_ratio,
        rgb: Arc::from([]),
        digest: String::new(),
    }
}

fn add_image(req: &mut Request, family: VisionFamily, h: i64, w: i64) {
    let parts = vec![Value::Dict(dict! {"type" => "text", "text" => "look"}), Value::Dict(dict! {"type" => "image"})];
    req.messages[1] = Value::Dict(dict! {"role" => "user", "content" => Value::List(parts)});
    req.images.push(image(family, h, w));
}

// Tekken validates a complete 262144-entry vocabulary. Use its real prompt segments and
// reserved single-byte ranks (1000..1255) to check control boundaries independently of merges.
fn nano_ids(req: &Request) -> Vec<i64> {
    let mut ids = vec![];
    for segment in NativeTokenizer::nemochonk_segments(&ReplyMemory::new(""), req, true, None, None).unwrap() {
        match segment {
            nemochonk::Segment::Control(id) => ids.push(i64::from(id)),
            nemochonk::Segment::Text(s) => ids.extend(s.bytes().map(|b| 1000 + i64::from(b))),
        }
    }
    expand_pads(&ids, &req.images, &NEMOCHONK_VISION).unwrap().0
}

#[test]
fn optional_hints_skip_a_busy_input_budget_after_the_prompt_fits() {
    static INPUT: crate::service::ByteBudget = crate::service::ByteBudget::new(8 << 20, "test");
    let mut tok = load("qwen4_exp_text", &flash_added(), FLASH);
    tok.input = &INPUT;
    let req = chat("cache this", "hi", true);
    let ids = tok.encode(&req).unwrap();
    let (shared, history) = boundaries(&tok, &req, &ids);
    assert!(shared > 0 && history > 0);
    let held = INPUT.reserve(8 << 20).unwrap();
    assert!(matches!(tok.encode(&req), Err(Fail::Api(e)) if e.status == 503));
    assert_eq!(boundaries(&tok, &req, &ids), (0, 0));
    drop(held);
    assert_eq!(boundaries(&tok, &req, &ids), (shared, history));
}

#[test]
fn optional_history_skips_a_history_only_eos_over_the_limit() {
    let template = "{{ messages[1].content }}{% if not add_generation_prompt %}<|im_end|>{% endif %}";
    let mut tok = load("qwen4_exp_text", &flash_added(), template);
    tok.enable_piece_cache();
    let text = "x".repeat((4 << 20) - 1);
    let req = chat("", &text, false);
    // A warm piece avoids allocating the full synthetic one-ID-per-byte encoding in the test.
    tok.chat_cache(&req).unwrap().insert(&text, true, &[42]);
    let ids = tok.encode(&req).unwrap();
    assert_eq!(ids.len(), 1);
    assert!(matches!(tok.encode_chat_ids(&req, false, None), Err(Fail::Api(e)) if e.status == 413));
    assert!(matches!(tok.cache_prefix_tokens(&req, &ids), Ok(Value::Int(0))));
}

#[test]
fn restored_special_strings_count_against_the_input_budget() {
    static INPUT: crate::service::ByteBudget = crate::service::ByteBudget::new(64, "test");
    let mut tok = load("qwen4_exp_text", &flash_added(), "{{ messages[1].content }}");
    tok.input = &INPUT;
    let req = chat("", &"<|im_end|>".repeat(10), false);
    let (escaped, restore) = tok.render_prompt_parts(&req, true, None).unwrap();
    assert_eq!(escaped.len(), 40);
    assert_eq!(crucible_chat::content::restore_text(&escaped, &restore).unwrap().len(), 100);
    assert!(matches!(tok.encode(&req), Err(Fail::Api(e)) if e.status == 503));
    let pass = ProbePass::new(tok.input, None);
    assert!(tok.encode_probe(&req, &ProbeChat::of(&req.messages), None, &pass).is_none());
    assert!(matches!(tok.cache_prefix_tokens(&req, &[]), Ok(Value::Int(0))));
}

#[test]
fn parallel_breakpoints_share_one_input_reservation() {
    // Scale the shared ceiling down so ten overlapping byte-level encodings fit in a CPU test.
    static INPUT: crate::service::ByteBudget = crate::service::ByteBudget::new(96 << 10, "test");
    let mut tok = load("qwen4_exp_text", &flash_added(), "{{ messages[0].content }}");
    tok.input = &INPUT;
    tok.enable_piece_cache();
    let mut req = chat(&"x".repeat(72 << 10), "go", false);
    let ends: Vec<_> = (60..70).map(|n| n << 10).collect();
    req.cache_breakpoints = ends
        .iter()
        .map(|&end| CacheBreakpoint::MessagePart { msg_idx: 0, part_idx: 0, text_byte_end: Some(end) })
        .collect();
    let ids = tok.encode(&req).unwrap();
    let small = INPUT.reserve(8 << 10).unwrap();
    let expected: Vec<_> = ends.into_iter().map(|n| n as i64).collect();
    assert_eq!(tok.cache_breakpoint_tokens(&req, &ids).unwrap(), expected);
    drop(small);
    assert!(INPUT.reserve(96 << 10).is_ok());
}

#[test]
fn history_only_suffix_does_not_invalidate_the_shared_prefix() {
    // Some templates close a non-generating history with EOS instead of opening an assistant turn.
    let template = concat!(
        "{% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }}<|im_end|>{% endfor %}",
        "{% if add_generation_prompt %}<|im_start|>assistant:{% else %}<|endoftext|>{% endif %}"
    );
    let tok = load("qwen4_exp_text", &flash_added(), template);
    let req = chat("rules", &"x".repeat(4096), true);
    let ids = tok.encode(&req).unwrap();
    let (shared, cache) = boundaries(&tok, &req, &ids);
    assert!(shared > 0);
    assert!(cache / 256 >= 16);
    assert_eq!(ids[cache], 248045);
}

/// An image whose closing token is in the generation prompt: the history alone has an incomplete image.
#[test]
fn an_image_that_ends_in_the_generation_prompt_keeps_its_error() {
    let mut added = flash_added();
    added.extend([("<|vision_start|>", 248053), ("<|image_pad|>", 248056), ("<|vision_end|>", 248054)]);
    let template = "x<|vision_start|><|image_pad|>{% if add_generation_prompt %}<|vision_end|>{% endif %}";
    let tok = load("qwen4_exp_text", &added, template);
    let mut req = chat("rules", "", true);
    add_image(&mut req, tok.vision, 4, 6);
    let ids = tok.encode_images(&req).unwrap().0;
    assert!(tok.history_tokens(&req, &ids).is_err());
}

#[test]
fn cached_generation_suffix_matches_the_full_chat_for_each_thinking_mode() {
    let qwen = load("qwen4", &flash_added(), FLASH);
    let deepseek = vision::deepseekv41::dsv41_tokenizer("generation-suffix");
    for tok in [&qwen, &deepseek] {
        let mut req = chat("rules", "hello", false);
        for word in [None, Some("minimal"), Some("low"), Some("medium"), Some("high"), Some("xhigh"), Some("max")] {
            req.effort_word = word.map(str::to_owned);
            for level in ["low", "high", "xhigh"] {
                req.reasoning_effort = level.into();
                for (thinking, phase) in [(true, None), (false, None), (true, Some(false)), (true, Some(true))] {
                    req.enable_thinking = thinking;
                    req.in_thinking = phase;
                    let mut ids = tok.encode(&req).unwrap();
                    let history = tok.encode_chat_ids(&req, false, None).unwrap();
                    let cut = history.len() as i64;
                    assert!(ids.starts_with(&history));
                    assert_eq!(tok.before_generation_prompt(&req, &ids), Some(cut));
                    assert!(matches!(tok.cache_prefix_tokens(&req, &ids).unwrap(), Value::Int(n) if n == cut));
                    let suffix = &ids[history.len()..];
                    let mut cached = tok.token_ids.generation.iter().filter_map(|cell| cell.get()?.as_deref());
                    assert!(cached.any(|stored| stored == suffix));
                    *ids.last_mut().unwrap() = -1;
                    assert_eq!(tok.before_generation_prompt(&req, &ids), None);
                    assert_eq!(tok.history_tokens(&req, &ids).unwrap(), cut);
                }
            }
        }
    }
}

#[test]
fn a_partial_deepseek_control_falls_back_only_for_its_own_suffix() {
    use crucible_chat::deepseekv41::{ASSISTANT, REQUIRED_CONTROL_TOKENS};

    let mut added: Vec<_> = REQUIRED_CONTROL_TOKENS.into_iter().zip(128_000..).collect();
    // A longer control takes the first part of <think>, so plain text follows it.
    let partial = format!("{ASSISTANT}<th");
    added.push((&partial, 128_900));
    let tok = load("deepseek_v41", &added, FLASH);
    for thinking in [true, false, true] {
        let req = chat("rules", "hello", thinking);
        let ids = tok.encode(&req).unwrap();
        let cut = encoded_history(&tok, &req, &ids);
        assert_eq!(tok.before_generation_prompt(&req, &ids), (!thinking).then_some(cut));
        assert_eq!(tok.history_tokens(&req, &ids).unwrap(), cut);
    }
}

#[test]
fn random_merges_never_take_the_split() {
    let json = synthetic_hf_tokenizer_json(&flash_added()).replacen(r#""dropout": null"#, r#""dropout": 0.5"#, 1);
    assert!(json.contains("0.5"));
    for (model, config) in [("flash", r#"{"model_type":"qwen4_exp"}"#), ("qwen4", r#"{"model_type":"qwen4"}"#)] {
        let dir = make_temp_ckpt(&format!("dropout-{model}"), config, &json);
        let tok = NativeTokenizer::load(&dir, "text").unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        let req = chat("rules", "hello", true);
        assert!(!tok.is_deterministic_tokenizer());
        assert!(tok.before_generation_prompt(&req, &tok.encode(&req).unwrap()).is_none());
        assert!(tok.token_ids.generation.iter().all(|cell| cell.get().is_none()));
    }
}

/// A template that the split at the generation prompt does not fit: the prompt changes the text before it, or starts
/// with text that merges with the chat.
#[test]
fn a_generation_prompt_that_is_not_a_suffix_falls_back_to_the_encoding() {
    let chat_part = "{% for m in messages %}<|im_start|>{{ m.role }}:{{ m.content }}{% endfor %}";
    for (tag, tail) in [
        ("qwen4_exp_text", "{% if add_generation_prompt %}assistant:{% endif %}"),
        ("qwen4_exp_text", "{% if add_generation_prompt %}<|im_end|>go{% else %}<|im_end|><|endoftext|>{% endif %}"),
        ("qwen4_exp_text", "{% if not add_generation_prompt %}<|im_end|>{% endif %}"),
        ("qwen4_exp_text", ""),
    ] {
        let tok = load(tag, &flash_added(), &format!("{chat_part}{tail}"));
        for user in ["hello", "a<|im_", "<|im_end|>", ""] {
            let req = chat("rules", user, true);
            let ids = tok.encode(&req).unwrap();
            assert_eq!(tok.history_tokens(&req, &ids).unwrap(), encoded_history(&tok, &req, &ids), "{tail} {user}");
        }
    }
}

proptest! {
    #[test]
    fn history_matches_a_second_encoding(
        family in 0usize..6, system in text(), user in text(), reply in text(), thinking: bool, tool: bool,
        close in prop::sample::select(vec![None, Some(false), Some(true)]), picture: bool, cached: bool,
        effort in prop::sample::select(vec![None, Some("low"), Some("max")]),
    ) {
        let tok = &FAMILIES[family];
        let mut req = chat(&system, &user, thinking);
        req.in_thinking = close;
        req.effort_word = effort.map(str::to_owned);
        req.cache_control = if cached { "auto" } else { "bypass" }.into();
        if picture && family != 5 {
            add_image(&mut req, tok.vision, 4, 6);
        }
        if tool {
            follow(&mut req, "why", &reply, true);
        }
        let ids = tok.encode_images(&req).unwrap().0;
        prop_assert_eq!(tok.history_tokens(&req, &ids).unwrap(), encoded_history(tok, &req, &ids));
    }

    #[test]
    fn follow_up_keeps_the_history_not_the_generation_suffix(
        family in 0usize..6, system in text(), user in text(), reasoning in text(), reply in text(),
        thinking: bool, actions in prop::collection::vec(any::<bool>(), 1..=3),
    ) {
        let tok = &FAMILIES[family];
        let mut req = chat(&system, &user, thinking);
        if user.len() > 12 {
            req.messages[1] = message("user", &user.repeat(12));
        }
        let mut first = tok.encode(&req).unwrap();
        let (shared, mut cache) = boundaries(tok, &req, &first);
        let history = tok.encode_chat_ids(&req, false, None).unwrap();
        prop_assert_eq!(&first[..cache], history.as_slice());
        prop_assert!(cache > 0);
        for tool in actions {
            follow(&mut req, &reasoning, &reply, tool);
            let next = tok.encode(&req).unwrap();
            let (again, end) = boundaries(tok, &req, &next);
            req.cache_control = "bypass".into();
            prop_assert_eq!(&tok.encode(&req).unwrap(), &next);
            req.cache_control = "auto".into();
            prop_assert_eq!(again, shared);
            prop_assert!(end > cache);
            prop_assert_eq!(&next[..cache], &first[..cache]);
            first = next;
            cache = end;
        }
    }

    #[test]
    fn complete_unicode_sequences_round_trip(family in 0usize..6, input in text()) {
        let tok = &FAMILIES[family];
        let mut req = Request::new("completion", "crucible", 8, 0);
        // Use a final ASCII byte to flush a literal replacement character held by the HF decoder.
        let input = format!("{input}.");
        req.prompt = Value::str(&input);
        let ids = tok.encode(&req).unwrap();
        let decoded = tok.decode(&ids).unwrap();
        // A recognized stop marker is omitted from both bulk and streaming output.
        if ids.iter().any(|id| tok.stop_ids.contains(id)) {
            prop_assert_eq!(&decoded, ".");
        } else {
            prop_assert_eq!(&decoded, &input);
        }
        let stream = tok.stream().unwrap();
        let mut emitted = String::new();
        for id in ids {
            emitted.push_str(&tok.step(&stream, id).unwrap());
            prop_assert!(decoded.starts_with(&emitted));
        }
        prop_assert_eq!(emitted, decoded);
    }

    #[test]
    fn expanded_images_stay_inside_history(family in 0usize..5, height in 4i64..32, width in 4i64..32) {
        let tok = &FAMILIES[family];
        let mut req = chat("rules", "", true);
        add_image(&mut req, tok.vision, height, width);
        let (ids, offsets) = tok.encode_images(&req).unwrap();
        let (shared, cache) = boundaries(tok, &req, &ids);
        prop_assert_eq!(offsets.len(), 1);
        let start = offsets[0] as usize;
        let end = start + req.images[0].tokens() as usize;
        prop_assert!(shared <= start && end <= cache);
        prop_assert!(ids[start..end].iter().all(|id| *id == tok.vision.pad));
        follow(&mut req, "reason", "description", false);
        let (next, positions) = tok.encode_images(&req).unwrap();
        prop_assert_eq!(positions, offsets);
        prop_assert_eq!(&next[..cache], &ids[..cache]);
    }

    #[test]
    fn nano_history_keeps_controls_separate(system in text(), user in text(), reply in text(),
        thinking: bool, tool: bool, picture: bool, h in 1i64..16, w in 1i64..16) {
        let mut req = chat(&system, &user, thinking);
        if picture { add_image(&mut req, NEMOCHONK_VISION, h, w); }
        let ids = nano_ids(&req);
        let shared = nemochonk_shared_prefix_tokens(&ids);
        prop_assert!(shared > 0 && ids[shared as usize] == 3);
        let length = if thinking {
            prop_assert_eq!(ids.last(), Some(&4));
            ids.len()
        } else {
            prop_assert_eq!(&ids[ids.len() - 3..], &[4, 34, 35]);
            ids.len() - 2
        };
        prop_assert_eq!(nemochonk_cache_prefix_tokens(&ids), length as i64);
        follow(&mut req, "because", &reply, tool);
        let next = nano_ids(&req);
        prop_assert_eq!(shared, nemochonk_shared_prefix_tokens(&next));
        prop_assert_eq!(&next[..length], &ids[..length]);
        prop_assert_eq!(next.contains(&9), tool);
        prop_assert_eq!(next.iter().filter(|&&id| id == 10).count(), if picture { (h * w) as usize } else { 0 });
    }

    #[test]
    fn routed_continuation_ignores_think_tags_in_history(family in 0usize..6, count in 0usize..64, closed: bool) {
        let tok = &FAMILIES[family];
        let mut req = chat("rules", "Q", true);
        follow(&mut req, "prior plan", "answer", false);
        req.think_moe_top_k = Some(8);
        let prompt = tok.encode(&req).unwrap();
        let end = tok.think_end_id.unwrap();
        let mut ids = prompt.clone();
        ids.extend(std::iter::repeat_n(42, count));
        if closed { ids.extend([end, 42, end]); }
        let resumed = crate::handler::continuation_request(&req, 8, &prompt, Some(!closed));
        let config = EngineConfig { context: 8192, think_moe_top_k_max: 32, ..Default::default() };
        let shared = Shared::new(config, Arc::new(FakeClock::at(0.0)), Arc::new(CaptureSink::default()));
        let opts = SubmitOptions::from_dict(&dict! {"think_end_id" => end});
        let job = build_job(&shared, &ids, &resumed, &opts).unwrap();
        prop_assert_eq!(int_of(job.payload.get("think_moe_end")), closed.then_some((prompt.len() + count) as i64));
    }
}
