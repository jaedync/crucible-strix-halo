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

#[test]
fn nemochonk_system_prompt_keeps_literal_control_strings_as_text_and_merges_list_content() {
    use crate::api::{validate_request, ValidateOptions};
    use crucible_chat::nemochonk::{self, Segment};

    let mut opts = ValidateOptions::new("nano");
    opts.call_form = Some("nemochonk".into());
    opts.vocab = 262_144;
    let body = Value::Dict(crate::dict! {"messages" => vec![user("Hi")]});
    let req = validate_request(&body, "chat", &opts).unwrap();
    let replies = memory();
    let prompt = "[SYSTEM_PROMPT]RULE[/SYSTEM_PROMPT]\nBe brief.";
    let segs = NativeTokenizer::nemochonk_segments(&replies, &req, true, None, Some(prompt)).unwrap();
    assert_eq!(segs[0], Segment::Control(1));
    assert_eq!(segs[1], Segment::Control(17));
    assert_eq!(segs.iter().filter(|s| **s == Segment::Control(17)).count(), 1);
    assert_eq!(segs.iter().filter(|s| **s == Segment::Control(18)).count(), 1);
    let rendered = nemochonk::render(&segs);
    assert!(rendered.contains(&format!("[SYSTEM_PROMPT]{prompt}[/SYSTEM_PROMPT]")), "{rendered}");

    let mut list_req = req.clone();
    list_req.messages = vec![
        Value::Dict(crate::dict! {
            "role" => "system",
            "content" => vec![Value::Dict(crate::dict! {"type" => "text", "text" => "Be brief."})]
        }),
        user("Hi"),
    ];
    let segs = NativeTokenizer::nemochonk_segments(&replies, &list_req, false, None, Some("RULE")).unwrap();
    let rendered = nemochonk::render(&segs);
    assert!(rendered.contains("[SYSTEM_PROMPT]RULE\n\nBe brief.[/SYSTEM_PROMPT]"), "{rendered}");
}

#[test]
fn nemochonk_thinking_off_appends_empty_think_pair_for_generation_only() {
    use crate::api::{validate_request, ValidateOptions};
    use crucible_chat::nemochonk::{self, Segment, END_THINK, THINK};

    let mut off_opts = ValidateOptions::new("nano");
    off_opts.call_form = Some("nemochonk".into());
    off_opts.default_thinking = false;
    off_opts.vocab = 262_144;

    // 1. --default-thinking off: appends [THINK][/THINK] on generation prompt, omits on history probe.
    let body = Value::Dict(crate::dict! {"messages" => vec![user("Copy this verbatim.")]});
    let req_off = validate_request(&body, "chat", &off_opts).unwrap();
    assert!(!req_off.enable_thinking);
    assert_eq!(req_off.effort_word.as_deref(), Some("low"));
    let replies = memory();
    let gen_segs = NativeTokenizer::nemochonk_segments(&replies, &req_off, true, None, None).unwrap();
    assert!(nemochonk::render(&gen_segs).ends_with("[/INST][THINK][/THINK]"), "{}", nemochonk::render(&gen_segs));
    assert_eq!(&gen_segs[gen_segs.len() - 3..], &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]);
    let hist_segs = NativeTokenizer::nemochonk_segments(&replies, &req_off, false, None, None).unwrap();
    assert_eq!(hist_segs.last(), Some(&Segment::Control(4)));

    // 2. Explicit reasoning_effort: "low" keeps thinking enabled (no empty [THINK][/THINK]).
    let low_body = Value::Dict(crate::dict! {
        "messages" => vec![user("Solve carefully.")],
        "reasoning_effort" => "low",
    });
    let req_low = validate_request(&low_body, "chat", &off_opts).unwrap();
    assert!(req_low.enable_thinking);
    assert_eq!(req_low.effort_word.as_deref(), Some("low"));
    let low_segs = NativeTokenizer::nemochonk_segments(&replies, &req_low, true, None, None).unwrap();
    assert_eq!(low_segs.last(), Some(&Segment::Control(4)));
    assert!(nemochonk::render(&low_segs).contains(r#"{"reasoning_effort": "low"}"#));

    // 3. Explicit enable_thinking: false overrides --default-thinking on.
    let mut on_opts = off_opts.clone();
    on_opts.default_thinking = true;
    let explicit_off = Value::Dict(crate::dict! {
        "messages" => vec![user("Answer directly.")],
        "enable_thinking" => false,
    });
    let req_explicit_off = validate_request(&explicit_off, "chat", &on_opts).unwrap();
    assert!(!req_explicit_off.enable_thinking);
    let off_segs = NativeTokenizer::nemochonk_segments(&replies, &req_explicit_off, true, None, None).unwrap();
    assert_eq!(&off_segs[off_segs.len() - 3..], &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]);

    // 4. After [/TOOL_RESULTS] (token 8) with thinking off: appends [THINK][/THINK].
    let mut tool_req = req_off.clone();
    let call = Value::Dict(crate::dict! {
        "id" => "call00001",
        "type" => "function",
        "function" => crate::dict! {"name" => "ping", "arguments" => "{}"},
    });
    tool_req.messages = vec![
        user("Run ping"),
        Value::Dict(crate::dict! {"role" => "assistant", "content" => "", "tool_calls" => vec![call]}),
        Value::Dict(crate::dict! {"role" => "tool", "tool_call_id" => "call00001", "content" => "ok"}),
    ];
    let tool_segs = NativeTokenizer::nemochonk_segments(&replies, &tool_req, true, None, None).unwrap();
    assert_eq!(&tool_segs[tool_segs.len() - 3..], &[Segment::Control(8), Segment::Control(THINK), Segment::Control(END_THINK)]);

    // 5. Two-turn prefix cache check: cache_prefix_tokens strips [THINK][/THINK] so Turn 2 matches Turn 1 prefix.
    let encode_bytes = |segs: &[Segment]| -> Vec<i64> {
        let mut ids = vec![];
        for s in segs {
            match s {
                Segment::Control(id) => ids.push(i64::from(*id)),
                Segment::Text(t) => ids.extend(t.bytes().map(|b| 1000 + i64::from(b))),
            }
        }
        ids
    };
    let turn1_ids = encode_bytes(&gen_segs);
    let cache_cut = nemochonk_cache_prefix_tokens(&turn1_ids) as usize;
    assert_eq!(cache_cut, turn1_ids.len() - 2);
    let mut turn2_req = req_off.clone();
    turn2_req.messages.push(Value::Dict(crate::dict! {"role" => "assistant", "content" => "Verbatim text."}));
    turn2_req.messages.push(user("Follow up."));
    let turn2_segs = NativeTokenizer::nemochonk_segments(&replies, &turn2_req, true, None, None).unwrap();
    let turn2_ids = encode_bytes(&turn2_segs);
    assert_eq!(&turn2_ids[..cache_cut], &turn1_ids[..cache_cut]);
    assert_eq!(&turn2_ids[turn2_ids.len() - 3..], &[4, i64::from(THINK), i64::from(END_THINK)]);
}
