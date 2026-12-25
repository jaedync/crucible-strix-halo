//! A returned reply must give the tokens that the model wrote in the next prompt.
use super::super::tests::{make_temp_ckpt, synthetic_hf_tokenizer_json};
use super::*;

const TEMPLATE: &str = include_str!("../../../../../crucible-chat/tests/fixtures/muse_glimmer_chat_template.jinja");
const TWO_MESSAGES: &str =
    " to=commentary<|message|>I check it.<|eom|><|start|>assistant to=user<|message|>Done.<|eot|>";

fn muse(tag: &str) -> NativeTokenizer {
    let json = synthetic_hf_tokenizer_json(&muse_glimmer::SPECIAL_IDS);
    let dir = make_temp_ckpt(tag, r#"{"model_type":"muse_glimmer"}"#, &json);
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE).unwrap();
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    tok
}

fn user(text: &str) -> Value {
    Value::Dict(crate::dict! {"role" => "user", "content" => text})
}

/// The prompt, then the generated IDs without the stop token: the KV state after the reply. Also the next request.
fn turn(tok: &NativeTokenizer, generated: &str, content: &str) -> (Vec<i64>, Request) {
    let mut request = Request::new("chat", "m", 16, 0);
    request.enable_thinking = false;
    request.messages = vec![user("Check the log.")];
    let mut state = tok.encode(&request).unwrap();
    let Kind::Hf { tokenizer, .. } = &tok.kind else { unreachable!() };
    let ids = to_i64(tokenizer.encode(generated, false).unwrap().get_ids().to_vec());
    let reply = Value::Dict(crate::dict! {"role" => "assistant", "content" => content});
    tok.remember_output(&ids, &reply).unwrap();
    state.extend(&ids[..ids.len() - 1]);
    request.messages.extend([reply, user("Continue.")]);
    (state, request)
}

#[test]
fn a_muse_reply_of_two_messages_extends_the_state() {
    let tok = muse("two-messages");
    let (state, mut request) = turn(&tok, TWO_MESSAGES, "I check it.Done.");
    assert!(tok.encode(&request).unwrap().starts_with(&state));
    // A bypass uses nothing from an earlier request.
    request.cache_control = "bypass".into();
    let bypass = tok.encode(&request).unwrap();
    assert!(!bypass.starts_with(&state));
    assert_eq!(bypass, muse("no-memory").encode(&request).unwrap());
}

#[test]
fn an_ambiguous_muse_reply_stays_one_user_message() {
    let plain = " to=user<|message|>Done.<|eot|>";
    let update = " to=commentary<|message|>Done.<|eot|>";
    let commentary = |tok: &NativeTokenizer, request: &Request| {
        tok.decode(&tok.encode(request).unwrap()).unwrap().contains("to=commentary<|message|>Done.")
    };
    let tok = muse("ambiguous");
    let (state, request) = turn(&tok, update, "Done.");
    assert!(commentary(&tok, &request) && tok.encode(&request).unwrap().starts_with(&state));
    let (state, request) = turn(&tok, plain, "Done.");
    assert!(!commentary(&tok, &request) && tok.encode(&request).unwrap().starts_with(&state));
    let (_, request) = turn(&tok, update, "Done.");
    assert!(!commentary(&tok, &request));

    let split = |a: &str, b: &str| {
        format!(" to=commentary<|message|>{a}<|eom|><|start|>assistant to=user<|message|>{b}<|eot|>")
    };
    let _ = turn(&tok, &split("One.", "Two.Three."), "One.Two.Three.");
    let (_, request) = turn(&tok, &split("One.Two.", "Three."), "One.Two.Three.");
    let text = tok.decode(&tok.encode(&request).unwrap()).unwrap();
    // decode removes the stop token.
    assert!(text.contains("to=user<|message|>One.Two.Three.<|start|>user"), "{text}");
}

/// The content memory replaces special-token text before the template renders. The reply memory must see the text that
/// the client got.
#[test]
fn a_muse_reply_with_special_token_text_keeps_its_messages() {
    let tok = muse("special-text");
    let special = muse_glimmer::PATCH_TOKEN;
    let generated = TWO_MESSAGES.replace("Done.", &format!("The token is {special}."));
    let (_, request) = turn(&tok, &generated, &format!("I check it.The token is {special}."));
    let text = tok.decode(&tok.encode(&request).unwrap()).unwrap();
    // decode removes the stop token.
    let written = format!("<|start|>assistant{}<|start|>user", generated.strip_suffix("<|eot|>").unwrap());
    assert!(text.contains(&written), "{text}");
}

#[test]
fn a_cache_mark_on_a_muse_reply_of_two_messages_resolves() {
    let tok = muse("cache-mark");
    let (state, mut request) = turn(&tok, TWO_MESSAGES, "I check it.Done.");
    let parts = |text: &str| Value::List(vec![Value::Dict(crate::dict! {"type" => "text", "text" => text})]);
    for content in [Value::str("I check it.Done."), parts("I check it.Done.")] {
        if let Value::Dict(reply) = &mut request.messages[1] {
            reply.insert("content".into(), content);
        }
        request.cache_breakpoints = vec![CacheBreakpoint::Message(1)];
        let ids = tok.encode(&request).unwrap();
        assert!(ids.starts_with(&state));
        let on_grid = state.len() / PREFILL_CHECKPOINT_GRID * PREFILL_CHECKPOINT_GRID;
        assert_eq!(tok.cache_breakpoint_tokens(&request, &ids).unwrap(), [on_grid as i64]);
    }
}

/// The response calls remember_output only for a tokenizer that has it.
#[test]
fn each_family_with_reply_marks_has_remember_output() {
    assert!(nemochonk_has("remember_output"));
    assert!(muse("has").has("remember_output"));
}
