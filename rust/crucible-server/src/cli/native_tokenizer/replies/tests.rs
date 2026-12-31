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
    tok.remember_output(&ids, &reply, false).unwrap();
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

#[test]
fn nemochonk_empty_think_covers_effort_words_adapters_count_tokens_breakpoints_and_json_format() {
    use crate::api::{validate_request, ValidateOptions};
    use crate::{anthropic, messages_api, responses_api, structured};
    use crucible_chat::nemochonk::{self, Segment, END_THINK, THINK};

    let mut on_opts = ValidateOptions::new("nano");
    on_opts.call_form = Some("nemochonk".into());
    on_opts.default_thinking = true;
    on_opts.structured = true;
    on_opts.vocab = 262_144;
    let replies = memory();

    let encode_bytes = |segs: &[Segment]| -> Vec<i64> {
        let mut ids = Vec::new();
        for seg in segs {
            match seg {
                Segment::Control(id) => ids.push(i64::from(*id)),
                Segment::Text(t) => ids.extend(t.bytes().map(|b| 1000 + i64::from(b))),
            }
        }
        ids
    };

    // 1. reasoning_effort: "off" and "none" disable thinking and append [THINK][/THINK]; "minimal" keeps thinking on.
    for word in ["off", "none"] {
        let body = Value::Dict(crate::dict! {
            "messages" => vec![user("Answer directly.")],
            "reasoning_effort" => word,
        });
        let req = validate_request(&body, "chat", &on_opts).unwrap();
        assert!(!req.enable_thinking, "word={word}");
        assert_eq!(req.effort_word.as_deref(), Some("low"), "word={word}");
        let gen = NativeTokenizer::nemochonk_segments(&replies, &req, true, None, None).unwrap();
        assert_eq!(&gen[gen.len() - 3..], &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]);
        let hist = NativeTokenizer::nemochonk_segments(&replies, &req, false, None, None).unwrap();
        assert_eq!(hist.last(), Some(&Segment::Control(4)));
    }
    let minimal_body = Value::Dict(crate::dict! {
        "messages" => vec![user("Solve briefly.")],
        "reasoning_effort" => "minimal",
    });
    let req_minimal = validate_request(&minimal_body, "chat", &on_opts).unwrap();
    assert!(req_minimal.enable_thinking);
    assert_eq!(req_minimal.effort_word.as_deref(), Some("low"));
    let min_segs = NativeTokenizer::nemochonk_segments(&replies, &req_minimal, true, None, None).unwrap();
    assert_eq!(min_segs.last(), Some(&Segment::Control(4)));

    // 2. /v1/messages thinking: {"type": "disabled"} appends [THINK][/THINK].
    let msg_body = Value::Dict(crate::dict! {
        "model" => "nano",
        "max_tokens" => 32,
        "messages" => vec![user("Direct answer.")],
        "thinking" => crate::dict! {"type" => "disabled"},
    });
    let msg_chat = messages_api::chat_body(&msg_body).unwrap();
    let msg_req = validate_request(&msg_chat, "chat", &on_opts).unwrap();
    assert!(!msg_req.enable_thinking);
    assert_eq!(msg_req.effort_word.as_deref(), Some("low"));
    let msg_segs = NativeTokenizer::nemochonk_segments(&replies, &msg_req, true, None, None).unwrap();
    assert_eq!(
        &msg_segs[msg_segs.len() - 3..],
        &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]
    );

    // 3. /v1/responses reasoning: {"effort": "none"} appends [THINK][/THINK].
    let resp_body = Value::Dict(crate::dict! {
        "model" => "nano",
        "input" => "Direct answer.",
        "reasoning" => crate::dict! {"effort" => "none"},
    });
    let resp_chat = responses_api::chat_body(&resp_body).unwrap();
    let resp_req = validate_request(&resp_chat, "chat", &on_opts).unwrap();
    assert!(!resp_req.enable_thinking);
    assert_eq!(resp_req.effort_word.as_deref(), Some("low"));
    let resp_segs = NativeTokenizer::nemochonk_segments(&replies, &resp_req, true, None, None).unwrap();
    assert_eq!(
        &resp_segs[resp_segs.len() - 3..],
        &[Segment::Control(4), Segment::Control(THINK), Segment::Control(END_THINK)]
    );

    // 4. /v1/messages/count_tokens +2 token parity between thinking disabled and thinking enabled at the same effort.
    let count_disabled_body = Value::Dict(crate::dict! {
        "model" => "nano",
        "messages" => vec![user("Count tokens.")],
        "thinking" => crate::dict! {"type" => "disabled"},
        "output_config" => crate::dict! {"effort" => "low"},
    });
    let count_enabled_body = Value::Dict(crate::dict! {
        "model" => "nano",
        "messages" => vec![user("Count tokens.")],
        "thinking" => crate::dict! {"type" => "enabled", "budget_tokens" => 1024},
        "output_config" => crate::dict! {"effort" => "low"},
    });
    let count_disabled_req = validate_request(&anthropic::chat_body(&count_disabled_body).unwrap(), "chat", &on_opts).unwrap();
    let count_enabled_req = validate_request(&anthropic::chat_body(&count_enabled_body).unwrap(), "chat", &on_opts).unwrap();
    let disabled_ids = encode_bytes(&NativeTokenizer::nemochonk_segments(&replies, &count_disabled_req, true, None, None).unwrap());
    let enabled_ids = encode_bytes(&NativeTokenizer::nemochonk_segments(&replies, &count_enabled_req, true, None, None).unwrap());
    assert_eq!(disabled_ids.len(), enabled_ids.len() + 2);
    assert_eq!(&disabled_ids[..enabled_ids.len()], enabled_ids.as_slice());
    assert_eq!(&disabled_ids[enabled_ids.len()..], &[i64::from(THINK), i64::from(END_THINK)]);

    // 5. enable_thinking: false with cache_breakpoints aligns breakpoints inside the pre-[THINK][/THINK] prefix.
    let long_system = "System policy rule. ".repeat(6);
    let long_user = "User context block. ".repeat(6);
    let bp_api_body = Value::Dict(crate::dict! {
        "model" => "nano",
        "max_tokens" => 32,
        "system" => vec![Value::Dict(crate::dict! {
            "type" => "text",
            "text" => long_system.as_str(),
            "cache_control" => crate::dict! {"type" => "ephemeral"},
        })],
        "messages" => vec![Value::Dict(crate::dict! {
            "role" => "user",
            "content" => vec![Value::Dict(crate::dict! {
                "type" => "text",
                "text" => long_user.as_str(),
                "cache_control" => crate::dict! {"type" => "ephemeral"},
            })],
        })],
        "thinking" => crate::dict! {"type" => "disabled"},
    });
    let bp_chat = messages_api::chat_body(&bp_api_body).unwrap();
    let mut bp_req = validate_request(&bp_chat, "chat", &on_opts).unwrap();
    bp_req.cache_breakpoints =
        anthropic::try_extract_cache_breakpoints_with_messages(&bp_api_body, &bp_req.messages).unwrap();
    assert_eq!(bp_req.cache_breakpoints.len(), 2);
    let bp_gen_segs = NativeTokenizer::nemochonk_segments(&replies, &bp_req, true, None, None).unwrap();
    let bp_gen_ids = encode_bytes(&bp_gen_segs);
    let bp_hist_ids = encode_bytes(&NativeTokenizer::nemochonk_segments(&replies, &bp_req, false, None, None).unwrap());
    assert!(bp_gen_ids.starts_with(&bp_hist_ids));
    assert_eq!(bp_gen_ids.len(), bp_hist_ids.len() + 2);
    assert_eq!(nemochonk_cache_prefix_tokens(&bp_gen_ids) as usize, bp_hist_ids.len());
    let last_bp = clamp_breakpoint_pos(bp_hist_ids.len(), bp_gen_ids.len(), &[]).unwrap();
    assert!(last_bp > 0 && last_bp % PREFILL_CHECKPOINT_GRID as i64 == 0 && last_bp <= bp_hist_ids.len() as i64);
    let spliced = splice_breakpoint_in_place(&bp_req.messages, &bp_req.cache_breakpoints[0], false).unwrap();
    let probe_segs = NativeTokenizer::nemochonk_segments(&replies, &bp_req, false, Some(&spliced.into()), None).unwrap();
    let mut before_sentinel = Vec::new();
    for seg in &probe_segs {
        match seg {
            Segment::Text(t) if t.contains(BREAKPOINT_SENTINEL) => {
                let prefix = t.split(BREAKPOINT_SENTINEL).next().unwrap();
                if !prefix.is_empty() {
                    before_sentinel.push(Segment::Text(prefix.to_string()));
                }
                break;
            }
            Segment::Control(id) => before_sentinel.push(Segment::Control(*id)),
            Segment::Text(t) => before_sentinel.push(Segment::Text(t.clone())),
        }
    }
    let sys_prefix_ids = encode_bytes(&before_sentinel);
    assert!(bp_gen_ids.starts_with(&sys_prefix_ids));
    let sys_bp = clamp_breakpoint_pos(sys_prefix_ids.len(), bp_gen_ids.len(), &[]).unwrap();
    assert!(sys_bp > 0 && sys_bp < last_bp);

    // 6. enable_thinking: false with response_format: {"type": "json_object"} appends [THINK][/THINK]
    //    and arms the grammar immediately (reasoning: 0).
    let json_off_body = Value::Dict(crate::dict! {
        "messages" => vec![user("Return JSON.")],
        "enable_thinking" => false,
        "response_format" => crate::dict! {"type" => "json_object"},
    });
    let json_off_req = validate_request(&json_off_body, "chat", &on_opts).unwrap();
    assert!(!json_off_req.enable_thinking);
    let off_wire = structured::engine_constraint(&json_off_req).unwrap();
    assert!(matches!(off_wire.get("reasoning"), Some(Value::Int(0))));
    let json_off_segs = NativeTokenizer::nemochonk_segments(&replies, &json_off_req, true, None, None).unwrap();
    assert!(nemochonk::render(&json_off_segs).ends_with("[/INST][THINK][/THINK]"));

    let json_on_body = Value::Dict(crate::dict! {
        "messages" => vec![user("Return JSON.")],
        "enable_thinking" => true,
        "response_format" => crate::dict! {"type" => "json_object"},
    });
    let json_on_req = validate_request(&json_on_body, "chat", &on_opts).unwrap();
    let on_wire = structured::engine_constraint(&json_on_req).unwrap();
    assert!(matches!(on_wire.get("reasoning"), Some(Value::Int(1))));
    let json_on_segs = NativeTokenizer::nemochonk_segments(&replies, &json_on_req, true, None, None).unwrap();
    assert_eq!(json_on_segs.last(), Some(&Segment::Control(4)));
}

#[test]
fn nemochonk_closed_think_guard_accepts_only_one_leading_thought() {
    use crucible_chat::nemochonk;
    let (think, end_think, eos) =
        (i64::from(nemochonk::THINK), i64::from(nemochonk::END_THINK), i64::from(nemochonk::EOS));
    // One leading thought with ordinary tokens inside: the forced-close case.
    assert!(is_single_leading_thought(&[think, 100, 101, end_think]));
    assert!(is_single_leading_thought(&[think, end_think]));
    // A thought that opens after answer text keeps its raw sampled IDs.
    assert!(!is_single_leading_thought(&[100, think, 101, end_think]));
    // A second thought keeps its raw sampled IDs.
    assert!(!is_single_leading_thought(&[think, 100, end_think, 101, think, 102, end_think]));
    // An EOS or a stray think control inside the thought keeps its raw sampled IDs.
    assert!(!is_single_leading_thought(&[think, 100, eos, end_think]));
    assert!(!is_single_leading_thought(&[think, 100, think, end_think]));
    // No thought at all.
    assert!(!is_single_leading_thought(&[100, 101]));
    assert!(!is_single_leading_thought(&[think]));
    assert!(!is_single_leading_thought(&[]));
}

#[test]
fn nemochonk_remember_marks_prefill_pair_only_for_a_clean_thinking_off_reply() {
    use crucible_chat::nemochonk;
    let (think, end_think) = (nemochonk::THINK, nemochonk::END_THINK);
    let dropped = || Some(vec![(3, nemochonk::TOOL_CALLS)]);
    // Thinking-off prefill with no thought of its own: the pair goes before the dropped controls.
    assert_eq!(
        nemo_remember_marks(dropped(), &[100, 101], false, true),
        vec![(0, think), (0, end_think), (3, nemochonk::TOOL_CALLS)]
    );
    // A thought in the IDs or reasoning on the message: empty marks clear any earlier pair for the text.
    assert_eq!(nemo_remember_marks(dropped(), &[think, 100, end_think], false, true), vec![]);
    assert_eq!(nemo_remember_marks(dropped(), &[100], true, true), vec![]);
    // IDs that do not decode to the content invalidate earlier marks instead of fabricating positions.
    assert_eq!(nemo_remember_marks(None, &[100], false, true), vec![]);
    // Without the prefill flag the dropped controls are remembered unchanged.
    assert_eq!(nemo_remember_marks(dropped(), &[100], false, false), vec![(3, nemochonk::TOOL_CALLS)]);
    assert_eq!(nemo_remember_marks(None, &[100], false, false), vec![]);
}
