//! HTTP status, response content and accounting for the complete pro request.
use super::*;

#[test]
fn pro_suffix_is_terminal_and_does_not_shadow_opaque_ids() {
    use crate::modifiers::resolve;
    let mut opts = crate::api::ValidateOptions::new("m");
    opts.model_aliases = vec!["served-pro".into()];
    let req = |model: &str| dict! {"model" => model};
    for id in ["m-pro", "m-prime-pro-n8", "m-ablit-pro-n4", "served-pro-prime-ablit-pro-n16"] {
        let (_, mode) = resolve(&req(id), &opts).unwrap();
        let root = if id.starts_with("served-pro") { "served-pro" } else { "m" };
        assert_eq!(mode.id(root), id);
        assert!(mode.names().any(|name| name == "pro"), "{id}");
    }
    assert_eq!(resolve(&req("served-pro"), &opts).unwrap().1.names().count(), 0);
    for id in ["m-pro-n1", "m-pro-n04", "m-pro-n16-prime", "m-n8-pro", "m-pro-pro", "m-loop-pro", "m-pro-ablit"] {
        assert_eq!(resolve(&req(id), &opts).unwrap_err().status, 400, "{id}");
    }
    assert_eq!(resolve(&req("m-prototype"), &opts).unwrap_err().status, 404);
    let old = resolve(&req("m-ablit-loop"), &opts).unwrap_err();
    assert_eq!(old.message, "Use model suffixes in this order: -prime, -loop, -ablit.");
    assert!(resolve(&req("m-loop-pro"), &opts).unwrap_err().message.contains("-pro"));
}

#[test]
fn reject_before_admission() {
    for (path, body, ready) in [
        (CHAT, chat(""), false),
        (CHAT, chat(r#", "n": 2"#), true),
        (CHAT, chat(r#", "enable_thinking":false"#), true),
        (CHAT, chat(r#", "top_logprobs":1"#), true),
        (CHAT, chat(r#", "top_logprobs": 1, "logprobs": true"#), true),
        (CHAT, chat("").replace("-pro", "-loop-pro"), true),
        (CHAT, chat("").replace("-pro-n16", "-pro-prime"), true),
        ("/v1/completions", r#"{"model":"crucible-pro","prompt":"hello"}"#.into(), true),
    ] {
        let state = http(State::default(), path, body, ready);
        assert_eq!(*state.status.lock().unwrap(), [400]);
        assert_eq!(state.issued.load(SeqCst), 0);
    }
}

#[test]
fn synthesis_and_scout_exit_bill_all_completions_and_hide_private_cues() {
    for agree in [false, true] {
        let state = http(State { agree, ..Default::default() }, CHAT, chat(""), true);
        let raw = state.replies.lock().unwrap();
        assert_eq!(*state.status.lock().unwrap(), [200], "{raw}");
        let packet = pyjson::loads(&raw).unwrap();
        let count = packet.get("usage").unwrap().get("completion_tokens").unwrap();
        assert_eq!(crate::pyval::as_int(Some(count)), Some(if agree { 16 } else { 68 }));
        let waves = if agree { vec![4] } else { vec![4, 12, 1, 1] };
        assert_eq!(*state.waves.lock().unwrap(), waves);
        assert!(raw.contains(if agree { "alpha" } else { "integrated" }));
        assert!(!raw.contains("cue") && !raw.contains("input zero"));
        let heat = state.heat.lock().unwrap();
        assert_eq!(heat.last().unwrap().1, "tool_calls");
        assert!(heat.iter().any(|(_, reason)| reason == "stop"));
        assert!(!heat.iter().any(|(_, reason)| reason == "cancelled"));
        let details = packet.get("usage").unwrap().get("prompt_tokens_details").unwrap();
        assert_eq!(crate::pyval::as_int(details.get("cached_tokens")), Some(37));
    }
}

#[test]
fn an_opening_score_without_a_decode_window_cannot_certify_a_win() {
    let state = State { agree: true, missing_confidence: true, ..Default::default() };
    let result = http(state, CHAT, chat(""), true);
    assert_eq!(*result.waves.lock().unwrap(), [4, 12, 1, 1]);
}

#[test]
fn disconnect_at_every_barrier_cancels_the_current_wave() {
    for disconnect in 1..=4 {
        let state = http(State { disconnect, ..Default::default() }, CHAT, chat(r#", "stream":true"#), true);
        assert_eq!(state.waves.lock().unwrap().len(), disconnect);
        assert_eq!(*state.replies.lock().unwrap(), ": keepalive\n\n");
    }
}

#[test]
fn eval_receipt_contains_the_exact_branches_and_excludes_probe_and_judge() {
    let body = chat(r#", "stream":true, "stream_options":{"include_usage":true}, "crucible_metrics":true"#);
    let state = http(State::default(), CHAT, body, true);
    let bytes = state.replies.lock().unwrap();
    let usage = bytes
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(|line| pyjson::loads(line).unwrap())
        .find_map(|packet| packet.get("usage").filter(|u| !u.is_null()).cloned())
        .unwrap();
    let branches = usage.get("crucible_metrics").unwrap().get("pro_branches").unwrap().as_list().unwrap();
    assert_eq!(branches.len(), 16);
    for (index, row) in branches.iter().enumerate() {
        let expected = ["delta", "alpha", "beta", "gamma"][index % 4];
        assert_eq!(row.get("content").and_then(Value::as_str), Some(expected));
        assert_eq!(crate::pyval::as_f64(row.get("min_win_conf")), Some(6.0));
    }
    assert_eq!(crate::pyval::as_int(usage.get("completion_tokens")), Some(68));
    assert_eq!(crate::pyval::as_int(usage.get("total_tokens")), Some(1092));
    assert!(bytes.ends_with("data: [DONE]\n\n"));
}

#[test]
fn adapters_stream_only_the_final_response() {
    for (path, fields) in
        [(CHAT, QUESTION), ("/v1/messages", QUESTION), ("/v1/responses", r#""input":"Write code in Python""#)]
    {
        let budget = if path == "/v1/responses" { "max_output_tokens" } else { "max_tokens" };
        let body = format!(r#"{{"model":"crucible-pro-n8",{fields},"{budget}":8192,"stream":true}}"#);
        let state = http(State::default(), path, body, true);
        let raw = state.replies.lock().unwrap();
        assert!(raw.starts_with(": keepalive\n\n"), "{path}: {raw}");
        assert!(raw.contains("integrated"), "{path}: {raw}");
        assert!(!raw.contains("alpha") && !raw.contains("cue"));
        if path != CHAT {
            let field = if path == "/v1/messages" { "cache_read_input_tokens" } else { "cached_tokens" };
            assert!(raw.contains(&format!("\"{field}\": 37")), "{path}: {raw}");
        }
    }
}

#[test]
fn streaming_validation_errors_keep_the_original_http_status() {
    for (state, extra, expected) in [
        (State { fail_submit: true, ..Default::default() }, r#", "stream":true"#, 429),
        (
            State { fail_grammar: true, ..Default::default() },
            r#", "stream":true, "response_format":{"type":"json_object"}"#,
            400,
        ),
    ] {
        let state = http(state, CHAT, chat(extra), true);
        assert_eq!(*state.status.lock().unwrap(), [expected]);
        let bytes = state.replies.lock().unwrap();
        assert!(!bytes.contains("keepalive") && !bytes.contains("data: "));
        assert!(pyjson::loads(&bytes).unwrap().get("error").is_some());
    }
}

#[test]
fn unknown_model_roots_are_not_bad_suffixes() {
    for (name, status) in [
        ("crucible-v2-pro", 404),
        ("crucible-another-pro-n8", 404),
        ("crucible-pro-ablit", 400),
        ("crucible-n8-pro", 400),
        ("crucible-prime-bad-pro", 400),
    ] {
        let body = chat("").replace("crucible-pro-n16", name);
        let state = http(State::default(), CHAT, body, true);
        assert_eq!(*state.status.lock().unwrap(), [status], "{name}");
    }
}

#[test]
fn omitted_maximum_fits_the_context_and_strategy_without_clamping() {
    for (context, limit) in [(1200, 159), (40000, 8192)] {
        let state = Arc::new(State { context: Some(context), ..Default::default() });
        let engine = Arc::new(Fake(state.clone()));
        let opts = ServiceOptions { default_thinking: true, clamp_max_tokens: false, ..Default::default() };
        let service = Service::new(engine.clone(), engine, opts, None, None, state);
        let mut base = Request::new("chat", "m-pro", 262144, 0);
        base.max_tokens_all = true;
        base.enable_thinking = true;
        base.thinking_requested = true;
        let recipe = recipe::Recipe { width: 4, sampling: recipe::Sampling::TopK, high: 4.0 };
        let wave = Wave::new(escalate::Phase::Scout, 4, String::new());
        let batch = wave.prepare(&service, &base, recipe, Domain::Code).unwrap();
        assert!(batch.requests.iter().all(|r| !r.max_tokens_all && r.max_tokens == limit));
    }
}

#[test]
fn synthesis_ends_with_a_complete_scout_when_the_summary_cannot_fit() {
    let state = State { context: Some(1105), count_evidence: true, ..Default::default() };
    let body = chat("").replace("16384", "64");
    let result = http(state, CHAT, body, true);
    assert_eq!(*result.status.lock().unwrap(), [200]);
    assert_eq!(*result.waves.lock().unwrap(), [4]);
    let raw = result.replies.lock().unwrap();
    assert!(raw.contains("delta"), "{raw}");
}

#[test]
fn synthesis_ends_within_the_remaining_context() {
    let state = Arc::new(State { context: Some(2700), ..Default::default() });
    let engine = Arc::new(Fake(state.clone()));
    let opts = ServiceOptions { default_thinking: true, ..Default::default() };
    let service = Service::new(engine.clone(), engine, opts, None, None, state);
    let mut base = Request::new("chat", "m-pro", 4096, 0);
    base.enable_thinking = true;
    base.thinking_requested = true;
    base.messages.push(Value::Dict(dict! {"role" => "user", "content" => "question"}));
    let recipe = recipe::Recipe { width: 4, sampling: recipe::Sampling::TopK, high: 4.0 };
    let wave = Wave::new(escalate::Phase::Synthesis, 1, "evidence".into());
    let batch = wave.prepare(&service, &base, recipe, Domain::General).unwrap();
    assert_eq!(batch.requests[0].max_tokens, 2700 - 1024 + 1);
    assert_eq!(batch.cap.tokens, 1024);
}

#[test]
fn opening_stop_consumes_only_the_tokens_through_the_match() {
    for stop_at in [1, 2] {
        let state = State { stop_at, ..Default::default() };
        let body = chat(r#", "stop":"pha""#).replace("-n16", "-n4").replace("Write code in Python", "Explain");
        let result = http(state, CHAT, body, true);
        let raw = result.replies.lock().unwrap();
        assert_eq!(*result.status.lock().unwrap(), [200], "{raw}");
        assert_eq!(result.calls.load(SeqCst), 4 * stop_at);
        let packet = pyjson::loads(&raw).unwrap();
        let usage = packet.get("usage").unwrap();
        assert_eq!(crate::pyval::as_int(usage.get("completion_tokens")), Some(4 * stop_at as i64));
    }
}

#[test]
fn constrained_stream_starts_once_after_successful_grammar_compilation() {
    let body = chat(r#", "stream":true, "response_format":{"type":"json_object"}"#);
    let state = http(State { agree: true, ..Default::default() }, CHAT, body, true);
    assert_eq!(*state.status.lock().unwrap(), [200]);
    let bytes = state.replies.lock().unwrap();
    assert!(bytes.starts_with(": keepalive\n\n"));
    assert!(bytes.ends_with("data: [DONE]\n\n"));
}

#[test]
fn a_constrained_stream_stays_alive_while_a_branch_runs_its_own_prompt() {
    let body = chat(r#", "stream":true, "response_format":{"type":"json_object"}"#);
    // The rows of either branch show that the engine took the grammar, also when that branch ended.
    for branch_rows in [[0, 512], [512, 0]] {
        let previous = TEST_MONOTONIC.replace(Some(0.0));
        let state = State { agree: true, slow_branch: true, branch_rows, ..Default::default() };
        let state = http(state, CHAT, body.clone(), true);
        TEST_MONOTONIC.set(previous);
        assert_eq!(*state.status.lock().unwrap(), [200]);
        assert!(state.kept_alive.load(SeqCst), "no byte during the prompt: {branch_rows:?}");
    }
}

#[test]
fn a_refusal_after_a_slow_upload_keeps_its_status() {
    let previous = TEST_MONOTONIC.replace(Some(0.0));
    let state = http(State { fail_submit: true, ..Default::default() }, CHAT, chat(r#", "stream":true"#), true);
    TEST_MONOTONIC.set(previous);
    assert_eq!(*state.status.lock().unwrap(), [429]);
}

#[test]
fn private_strategy_text_stays_out_of_all_followup_prompts() {
    let result = http(State::default(), CHAT, chat(""), true);
    let prompts = result.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 4);
    assert!(prompts.iter().all(|text| !text.contains("invariant-cue")));
}
