//! The second turn after a forced close: its prompt starts with the IDs that the engine holds, so the cache serves it.
use super::*;

// Jinja drops the last newline of a template, so the generation prompt is an expression.
const TEMPLATE: &str = "{% for m in messages %}{% if m.role == 'assistant' %}<|im_start|>assistant\n<think>\n\
{{ m.reasoning_content }}\n</think>\n\n{{ m.content }}<|im_end|>\n{% else %}<|im_start|>user\n{{ m.content }}<|im_end|>\n\
{% endif %}{% endfor %}{{ '<|im_start|>assistant\\n<think>\\n' }}";

#[test]
fn the_second_turn_starts_with_the_ids_of_a_forced_close() {
    let dir =
        make_temp_ckpt("forced-close", r#"{"model_type":"qwen3_next"}"#, &synthetic_hf_tokenizer_json(&flash_added()));
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE).unwrap();
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let mut request = Request::new("chat", "m", 64, 0);
    request.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "Go"}));
    let prompt = tok.encode(&request).unwrap();
    let Kind::Hf { tokenizer, .. } = &tok.kind else { panic!("expected the Hugging Face tokenizer") };
    let done = to_i64(tokenizer.encode("Done.", false).unwrap().get_ids().to_vec());
    // The close can fall after a space, a newline, or no text at all.
    for thought in ["one two", "one two ", "one\n\n", ""] {
        for (close, note) in [(tok.think_close_ids().unwrap(), "sentence"), (vec![248_069], "end token")] {
            let text = tok.decode(&close).unwrap();
            let shown = format!("{thought}{}", text.split("</think>").next().unwrap());
            let mut held = prompt.clone();
            held.extend(tok.closed_think_ids(&shown, &[]).unwrap().unwrap());
            held.extend(done.clone());
            held.push(248_046);
            let mut second = request.clone();
            second.messages.push(Value::Dict(crate::dict! {
                "role" => "assistant", "reasoning_content" => shown.trim(), "content" => "Done."
            }));
            second.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "And now?"}));
            let next = tok.encode(&second).unwrap();
            assert!(next.starts_with(&held), "{thought:?} {note}");
        }
    }
}

/// The limit can fall inside a character of several tokens. The close text that follows stays complete, also when the
/// room is so small that the server writes only the end tag.
#[test]
fn a_close_inside_a_character_keeps_the_sentence() {
    let dir =
        make_temp_ckpt("close-utf8", r#"{"model_type":"qwen3_next"}"#, &synthetic_hf_tokenizer_json(&flash_added()));
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let Kind::Hf { tokenizer, .. } = &tok.kind else { panic!("expected the Hugging Face tokenizer") };
    let snow = to_i64(tokenizer.encode("\u{96ea}", false).unwrap().get_ids().to_vec());
    assert_eq!(snow.len(), 3, "one token for each byte");
    for kept in 0..=snow.len() {
        let state = tok.stream().unwrap();
        let ids = snow[..kept].iter().copied().chain(tok.think_close_ids().unwrap());
        let text: String = ids.map(|id| tok.step(&state, id).unwrap()).collect();
        assert!(text.contains(crucible_chat::thinking::QWEN_BUDGET_SENTENCE), "{kept}: {text:?}");
        assert_eq!(text.starts_with('\u{96ea}'), kept == snow.len(), "{text:?}");

        let state = tok.stream().unwrap();
        let mut split = crucible_chat::thinking::ThinkSplitter::new(true, "</think>", Some(248_069));
        for id in snow[..kept].iter().copied().chain([248_069]) {
            split.feed(&tok.step(&state, id).unwrap(), Some(id as u32));
        }
        assert!(!split.thinking && split.answer.is_empty(), "{kept}: {:?}", split.answer);
        assert_eq!(split.reasoning == "\u{96ea}", kept == snow.len(), "{kept}: {:?}", split.reasoning);
        assert!(!split.reasoning.contains('<'), "{kept}: {:?}", split.reasoning);
    }
}
