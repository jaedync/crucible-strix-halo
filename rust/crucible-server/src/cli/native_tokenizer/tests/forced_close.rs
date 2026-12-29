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

/// NemoChonk appends `reasoning_content` verbatim between `[THINK]` and `[/THINK]` (`nemochonk/prompt.rs`).
/// After a forced thinking close the held KV must be re-tokenized the same way, or turn 2 diverges inside thinking.
#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn nemochonk_second_turn_starts_with_ids_of_a_forced_close() {
    let root = std::env::var_os("NEMOCHONK_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .expect("NEMOCHONK_CHECKPOINT");
    let tok = NativeTokenizer::load(&root, "text").unwrap();
    assert!(tok.has("closed_think_ids"));
    let Kind::NemoChonk { tokenizer, .. } = &tok.kind else { panic!("expected the NemoChonk tokenizer") };

    let mut request = Request::new("chat", "m", 768, 0);
    request.enable_thinking = true;
    request.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "Explain the tide."}));
    let prompt = tok.encode(&request).unwrap();

    // Model-sampled thinking often splits merges differently from one-pass BPE of the visible text. Encode in small
    // runs so `sampled` decodes to `body` while its token boundaries differ from `encode_chat(Text(body))`.
    let body = "The moon pulls water toward one side, and the shore answers slowly. \
        Every inlet keeps its own rhythm, even when the tide turns back on itself. "
        .repeat(6);
    let mut sampled = vec![i64::from(nemochonk::THINK)];
    let chars: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let n = (3 + (i % 5)).min(chars.len() - i);
        let piece: String = chars[i..i + n].iter().collect();
        sampled.extend(to_i64(tokenizer.encode(&piece).unwrap()));
        i += n;
    }
    let mut out_ids = sampled.clone();
    out_ids.extend(tok.think_close_ids().unwrap());

    // The client sees `think.reasoning` verbatim (`response.rs` preserves_reasoning_whitespace for NemoChonk), fed by
    // the same `nemochonk::Parser` the response path uses, which consumes the [THINK] marker as a channel control.
    let state = tok.stream().unwrap();
    let mut parser = crucible_chat::nemochonk::Parser::with_tools(false);
    let mut reasoning = String::new();
    for &id in &out_ids {
        let raw = tok.step(&state, id).unwrap();
        reasoning.push_str(&parser.feed(id as u32, &raw).reasoning);
    }
    assert!(!parser.reasoning(), "forced close ends thinking");
    assert!(!reasoning.starts_with("[THINK]"), "the parser consumes the [THINK] marker: {reasoning:?}");

    let mut second = request.clone();
    second.messages.push(Value::Dict(crate::dict! {
        "role" => "assistant", "reasoning_content" => reasoning.clone(), "content" => "Tides follow the moon."
    }));
    second.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "And why do they lag?"}));
    let next = tok.encode(&second).unwrap();

    // Non-vacuity: the raw sampled held IDs do NOT prefix-match turn 2's prompt.
    let raw_continuation: Vec<i64> = prompt.iter().copied().chain(out_ids.iter().copied()).collect();
    assert!(!next.starts_with(&raw_continuation), "test input must exercise a non-canonical sampled tokenization");

    // Mirror handler.rs::close_thinking.
    let mut continuation = raw_continuation;
    if tok.has("closed_think_ids") {
        if let Some(canonical) = tok.closed_think_ids(&reasoning, &out_ids).unwrap() {
            let mut rendered = prompt.clone();
            rendered.extend(canonical);
            if rendered.len() <= continuation.len() {
                continuation = rendered;
            }
        }
    }
    assert!(next.starts_with(&continuation), "turn 2 prompt diverges from held prefix after forced close");
    assert_eq!(tok.closed_think_ids("", &out_ids).unwrap(), None, "empty reasoning adds no think block");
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

#[test]
#[ignore = "set NEMOCHONK_CHECKPOINT to a Nano Preview directory with params.json and tekken.json"]
fn nemochonk_thinking_off_reply_prompt_replays_next_turn_from_held_kv() {
    let root = std::env::var_os("NEMOCHONK_CHECKPOINT")
        .map(std::path::PathBuf::from)
        .expect("NEMOCHONK_CHECKPOINT");
    let tok = NativeTokenizer::load(&root, "text").unwrap();
    let Kind::NemoChonk { tokenizer, .. } = &tok.kind else { panic!("expected NemoChonk") };
    let mut req1 = Request::new("chat", "m", 256, 0);
    req1.enable_thinking = false;
    req1.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "Explain binary search in one paragraph."}));
    let p1 = tok.encode(&req1).unwrap();
    assert_eq!(&p1[p1.len() - 2..], &[i64::from(nemochonk::THINK), i64::from(nemochonk::END_THINK)]);

    let content = "Binary search repeatedly halves a sorted range until it finds the target, taking O(log n) time.";
    let gen_u32 = tokenizer.encode_chat(&[nemochonk::Segment::Text(content.to_string())]).unwrap();
    let gen_ids = to_i64(gen_u32.clone());
    let mut held = p1.clone();
    held.extend(&gen_ids);

    let reply = Value::Dict(crate::dict! {"role" => "assistant", "content" => content});
    tok.remember_output(&gen_ids, &reply, true).unwrap();

    for (next_thinking, effort) in [(false, "low"), (true, "low")] {
        let mut req2 = req1.clone();
        req2.enable_thinking = next_thinking;
        req2.reasoning_effort = effort.to_string();
        req2.messages.push(reply.clone());
        req2.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "And what if the array is not sorted?"}));
        let next = tok.encode(&req2).unwrap();
        assert!(next.starts_with(&held), "next turn did not start with held thinking-off KV (next_thinking={next_thinking}): p1={} held={} matched={}", p1.len(), held.len(), next.iter().zip(&held).take_while(|(a, b)| a == b).count());
        req2.cache_control = "bypass".into();
        let bypass = tok.encode(&req2).unwrap();
        assert!(!bypass.starts_with(&held));
    }
    // Non-vacuity of the explicit prefill flag: without thinking_off_prefill=true the same reply gets no think pair.
    let tok_plain = NativeTokenizer::load(&root, "text").unwrap();
    tok_plain.remember_output(&gen_ids, &reply, false).unwrap();
    let mut next_plain = req1.clone();
    next_plain.reasoning_effort = "low".to_string();
    next_plain.messages.push(reply);
    next_plain.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "And what if the array is not sorted?"}));
    let next_plain = tok_plain.encode(&next_plain).unwrap();
    assert!(!next_plain.starts_with(&held), "thinking_off_prefill=false must not synthesize [THINK][/THINK]");
    let _ = gen_u32;
}
