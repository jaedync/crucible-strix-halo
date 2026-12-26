//! Per-request phase controls from HTTP validation through the batch protocol. No model or socket is needed.
use crucible_chat::{pyjson, value::py_eq};
use crucible_server::api::{validate_request, ServerDefaults, ValidateOptions};
use crucible_server::handler::continuation_request;
use crucible_server::lenient::lenient_body;
use crucible_server::request::Request;
use crucible_server::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::batch::Batch;
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::error::SchedError;
use crucible_server::sched::job::SchedJob;
use crucible_server::sched::lines::CaptureSink;
use crucible_server::{dict, Dict, Value};
use proptest::prelude::*;
use std::sync::Arc;

fn json(s: &str) -> Value {
    pyjson::loads(s).expect("test JSON")
}

fn body(fields: &str) -> Value {
    json(&format!(r#"{{"messages":[{{"role":"user","content":"hi"}}],"seed":3,"max_tokens":8,{fields}}}"#))
}

fn chat(fields: &str) -> Request {
    validate_request(&body(fields), "chat", &ValidateOptions::new("test")).expect("valid chat request")
}

fn ready(fields: &str) -> Shared {
    let event = json(&format!(r#"{{"event":"ready","context":128,{fields}}}"#));
    let mut cfg = EngineConfig { context: 128, ..Default::default() };
    validate_ready_base(&mut cfg, &event).expect("valid ready");
    Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default()))
}

#[test]
fn near_greedy_phases_only_replace_implicit_penalties() {
    let mut o = ValidateOptions::new("test");
    o.defaults = ServerDefaults {
        temperature: 0.7, presence_penalty: 1.5, frequency_penalty: 0.8, repetition_penalty: 1.2,
        greedy_penalties: Some([0.25, 0.0, 1.0]), ..Default::default()
    };
    for temp in [0.0, 0.05, 0.051] {
        let expected = if temp <= 0.05 { (0.25, 0.0, 1.0) } else { (1.5, 0.8, 1.2) };
        for key in ["output_sampling", "tool_sampling"] {
            let fields = format!(r#""{key}":{{"temperature":{temp}}}"#);
            let r = validate_request(&body(&fields), "chat", &o).unwrap();
            let phase = r.output_sampling.or(r.tool_sampling).unwrap();
            assert_eq!((phase.presence_penalty, phase.frequency_penalty, phase.repetition_penalty), expected);
        }
    }
    let r = validate_request(&body(r#""frequency_penalty":0.4,"output_sampling":{"presence_penalty":1.5},
        "tool_sampling":{"temperature":0.01,"repetition_penalty":1.1}"#), "chat", &o).unwrap();
    let tool = r.tool_sampling.unwrap();
    assert_eq!((tool.presence_penalty, tool.frequency_penalty, tool.repetition_penalty), (1.5, 0.4, 1.1));
}

#[test]
fn near_greedy_server_temperature_disables_vendor_output_preset() {
    let mut o = ValidateOptions::new("test");
    o.defaults.output_sampling_preset = "vendor-non-thinking".into();
    for temp in [0.01, 0.05, 0.051] {
        o.defaults.temperature = temp;
        let r = validate_request(&body(r#""enable_thinking":true"#), "chat", &o).unwrap();
        assert_eq!(r.output_sampling.is_some(), temp > 0.05);
    }
}

fn engine() -> Shared {
    ready(r#""output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":32"#)
}

fn job(shared: &Shared, req: &Request, opts: &SubmitOptions) -> Arc<SchedJob> {
    build_job(shared, &[9, 8, 7], req, opts).expect("accepted job")
}

fn refused(shared: &Shared, req: &Request, opts: &SubmitOptions) -> crucible_server::error::ApiError {
    let Err(SchedError::Api(error)) = build_job(shared, &[9, 8, 7], req, opts) else {
        panic!("expected an API refusal")
    };
    assert_eq!(error.status, 400);
    error
}

fn check(fields: &Dict, key: &str, expected: &str) {
    assert!(fields.get(key).is_some_and(|v| py_eq(v, &json(expected))), "{key}: {:?}", fields.get(key));
}

#[test]
fn tool_sampling_inherits_output_then_base_and_preserves_neutral_overrides() {
    let req = chat(
        r#""enable_thinking":true,"temperature":0.3,"top_k":7,"min_p":0.05,"repetition_penalty":1.1,
        "output_sampling":{"temperature":0.9,"top_p":0.8,"presence_penalty":1.2},
        "tool_sampling":{"temperature":0,"min_p":null,"presence_penalty":0,"frequency_penalty":-0.5}"#,
    );
    let expected = r#"{"temperature":0,"top_k":7,"top_p":0.8,"min_p":0.05,"presence_penalty":0,
        "frequency_penalty":-0.5,"repetition_penalty":1.1}"#;
    let value = req.to_value();
    check(value.as_dict().unwrap(), "tool_sampling", expected);
    let restored = Request::from_value(value.as_dict().unwrap()).unwrap();
    let j = job(&engine(), &restored, &SubmitOptions::new());
    check(&j.payload, "tool_sampling", expected);
    check(&j.payload, "in_thinking", "1");
    check(&j.payload, "think_end_id", "248069");
    check(&j.payload, "tool_start_id", "248058");
    check(&j.payload, "tool_end_id", "248059");
    assert!(!j.payload.contains_key("think_moe_top_k"));
}

#[test]
fn tool_only_sampling_sets_metrics_and_continuation_penalties() {
    let req = chat(r#""enable_thinking":true,"top_k":11,"tool_sampling":{"temperature":0.4,"frequency_penalty":1}"#);
    let shared = engine();
    let opts = SubmitOptions::new();
    let j = job(&shared, &req, &opts);
    let tool = j.payload["tool_sampling"].as_dict().unwrap();
    check(tool, "top_k", "11");
    assert!(!j.payload.contains_key("output_sampling"));
    assert!(matches!(j.turn_get("sampled"), Some(Value::Int(1))));
    for thinking in [true, false] {
        let follow = continuation_request(&req, 3, &[9, 8], Some(thinking));
        assert_eq!(follow.in_thinking, Some(thinking));
        let j = job(&shared, &follow, &opts);
        check(&j.payload, "penalty_prompt", "2");
        check(&j.payload, "in_thinking", if thinking { "1" } else { "0" });
    }
}

#[test]
fn phases_accept_expanded_controls_and_reject_conflicts() {
    let enabled = r#""output_sampling":{"top_p":0.8},"tool_sampling":{"min_p":0.1},"think_moe_top_k":15,"think_moe_alpha_norm":true"#;
    let req = chat(&format!(r#""extra_body":{{{enabled}}}"#));
    let direct = chat(enabled);
    assert!(py_eq(&req.to_value(), &direct.to_value()));
    for key in ["output_sampling", "tool_sampling", "think_moe_top_k", "think_moe_alpha_norm"] {
        let conflict = match key {
            "think_moe_top_k" => "12",
            "think_moe_alpha_norm" => "false",
            _ => "{}",
        };
        let bad = body(&format!(r#""{key}":{conflict},"extra_body":{{{enabled}}}"#));
        let error = validate_request(&bad, "chat", &ValidateOptions::new("test")).unwrap_err();
        assert_eq!(error.param.as_deref(), Some(key));
    }
}

#[test]
fn missing_and_null_controls_keep_the_original_wire_bytes() {
    let shared = ready(r#""output_sampling":0"#);
    let opts = SubmitOptions::new();
    let plain = chat(r#""enable_thinking":true"#);
    let nulls = chat(
        r#""enable_thinking":true,"tool_sampling":null,"output_sampling":null,
        "think_moe_top_k":null,"think_moe_alpha_norm":null"#,
    );
    let dump = |req| pyjson::dumps(&Value::Dict(job(&shared, req, &opts).payload.clone()));
    assert_eq!(dump(&plain), dump(&nulls));
    assert_eq!(pyjson::dumps(&plain.to_value()), pyjson::dumps(&nulls.to_value()));
    for key in [
        "tool_sampling",
        "tool_start_id",
        "tool_end_id",
        "think_end_id",
        "in_thinking",
        "think_moe_top_k",
        "think_moe_alpha_norm",
    ] {
        assert!(!job(&shared, &plain, &opts).payload.contains_key(key));
    }
}

#[test]
fn tool_errors_match_output_sampling_including_vocabulary_limits() {
    let mut opts = ValidateOptions::new("test");
    opts.vocab = 32;
    for bad in ["false", "[]", "1", r#"{"seed":4}"#] {
        let error = validate_request(&body(&format!(r#""tool_sampling":{bad}"#)), "chat", &opts).unwrap_err();
        assert_eq!((error.status, error.param.as_deref()), (400, Some("tool_sampling")));
    }
    for (name, invalid) in [
        ("temperature", "2.1"),
        ("top_k", "33"),
        ("top_k", "1.5"),
        ("top_p", "true"),
        ("min_p", "-0.1"),
        ("presence_penalty", "3"),
        ("frequency_penalty", "-3"),
        ("repetition_penalty", "0"),
    ] {
        for phase in ["tool_sampling", "output_sampling"] {
            let raw = body(&format!(r#""{phase}":{{"{name}":{invalid}}}"#));
            let error = validate_request(&raw, "chat", &opts).unwrap_err();
            assert_eq!(error.status, 400);
            assert_eq!(error.param, Some(format!("{phase}.{name}")));
        }
    }
    for (name, value) in [("tool_sampling", "{}"), ("think_moe_top_k", "4"), ("think_moe_alpha_norm", "false")] {
        let raw = json(&format!(r#"{{"prompt":"p","{name}":{value}}}"#));
        let error = validate_request(&raw, "completion", &opts).unwrap_err();
        assert_eq!((error.status, error.param.as_deref()), (400, Some(name)));
        assert!(error.message.contains("chat completions"));
    }
    let err = lenient_body(body(r#""repeat_last_n":8,"tool_sampling":{"repetition_penalty":1.1}"#)).unwrap_err();
    assert_eq!(err.param.as_deref(), Some("repeat_last_n"));
}

#[test]
fn routing_requires_a_bounded_integer_and_an_optional_boolean() {
    let opts = ValidateOptions::new("test");
    for bad in ["0", "-1", "33", "true", "4.0", "\"8\"", "18446744073709551617"] {
        let raw = body(&format!(r#""think_moe_top_k":{bad}"#));
        let error = validate_request(&raw, "chat", &opts).unwrap_err();
        assert_eq!((error.status, error.param.as_deref()), (400, Some("think_moe_top_k")));
        assert!(error.message.contains("[1,32]"));
    }
    for fields in [
        r#""think_moe_alpha_norm":true"#,
        r#""think_moe_alpha_norm":false"#,
        r#""think_moe_top_k":8,"think_moe_alpha_norm":1"#,
        r#""think_moe_top_k":8,"think_moe_alpha_norm":"true""#,
    ] {
        let error = validate_request(&body(fields), "chat", &opts).unwrap_err();
        assert_eq!((error.status, error.param.as_deref()), (400, Some("think_moe_alpha_norm")));
    }
}

#[test]
fn a_direct_submit_cannot_drop_a_requested_normalization_or_exceed_the_protocol_limit() {
    let shared = engine();
    let mut req = chat(r#""enable_thinking":true"#);
    req.think_moe_alpha_norm = true;
    let err = refused(&shared, &req, &SubmitOptions::new());
    assert_eq!(err.param.as_deref(), Some("think_moe_alpha_norm"));
    req.think_moe_top_k = Some(33);
    let err = refused(&shared, &req, &SubmitOptions::new());
    assert_eq!(err.param.as_deref(), Some("think_moe_top_k"));
}

#[test]
fn unsupported_controls_and_bad_markers_fail_before_enqueue() {
    let tools = chat(r#""tool_sampling":{}"#);
    let route = chat(r#""enable_thinking":true,"think_moe_top_k":8"#);
    let opts = SubmitOptions::new();
    for supported in ["0", "false", "true", "1.0", "2", "null"] {
        let shared = ready(&format!(r#""output_sampling":1,"tool_sampling":{supported}"#));
        let err = refused(&shared, &tools, &opts);
        assert_eq!(err.code.as_deref(), Some("tool_sampling_unsupported"));
    }
    for supported in [r#""output_sampling":1"#, r#""think_moe_top_k_max":0"#] {
        let err = refused(&ready(supported), &route, &opts);
        assert_eq!(err.code.as_deref(), Some("think_moe_top_k_unsupported"));
    }
    let err = refused(&ready(r#""think_moe_top_k_max":4"#), &route, &opts);
    assert!(err.message.contains('4'));
    for bad in ["false", "true", "4.0", "33", "-1", "null"] {
        let event = json(&format!(r#"{{"event":"ready","context":32768,"think_moe_top_k_max":{bad}}}"#));
        assert!(validate_ready_base(&mut EngineConfig::default(), &event).is_err());
    }
    for (key, invalid) in [
        ("tool_start_id", Value::Null),
        ("tool_end_id", Value::Int(-1)),
        ("tool_end_id", Value::Int(248_320)),
        ("tool_end_id", Value::Int(248_058)),
    ] {
        let mut d = Dict::new();
        d.insert(key.into(), invalid);
        let err = refused(&engine(), &tools, &SubmitOptions::from_dict(&d));
        assert_eq!(err.param.as_deref(), Some("tool_sampling"));
        assert!(err.message.contains("single-token"));
    }
    let missing = SubmitOptions::from_dict(&dict! {"think_end_id" => Value::Null});
    let err = refused(&engine(), &route, &missing);
    assert_eq!(err.param.as_deref(), Some("think_moe_top_k"));
    assert!(err.message.contains("think-end"));
    let follow = continuation_request(&route, 4, &[1], Some(false));
    let j = job(&engine(), &follow, &missing);
    assert!(!j.payload.contains_key("think_end_id"));
    check(&j.payload, "in_thinking", "0");
    check(&j.payload, "think_moe_alpha_norm", "0");
}

#[test]
fn tokenizer_overrides_family_defaults_and_inkling_shares_the_end_marker() {
    let request = chat(r#""enable_thinking":true,"tool_sampling":{},"think_moe_top_k":8"#);
    let opts = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 200010, "tool_start_id" => 200049, "tool_end_id" => 200010,
    });
    let j = job(&engine(), &request, &opts);
    check(&j.payload, "think_end_id", "200010");
    check(&j.payload, "tool_start_id", "200049");
    check(&j.payload, "tool_end_id", "200010");
    let glm = engine();
    glm.config_mut().markers = crucible_server::sched::backend::GLM5NEXT_MARKER_IDS;
    let j = job(&glm, &chat(r#""enable_thinking":false,"tool_sampling":{}"#), &SubmitOptions::new());
    check(&j.payload, "in_thinking", "1");
    check(&j.payload, "think_end_id", "154842");
    check(&j.payload, "tool_start_id", "154843");
    check(&j.payload, "tool_end_id", "154844");
    let ds = engine();
    ds.config_mut().markers = [128_799, 128_806, -1];
    assert!(refused(&ds, &request, &SubmitOptions::new()).message.contains("single-token"));

    // Multi-token DSML tool delimiters require tool_sampling_multi_ready on the engine.
    let ds_opts = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 128_799,
        "tool_start_id" => Value::Null,
        "tool_end_id" => Value::Null,
        "tool_start_ids" => vec![Value::Int(60), Value::Int(128_806), Value::Int(100), Value::Int(62)],
        "tool_end_ids" => vec![Value::Int(60), Value::Int(47), Value::Int(128_806), Value::Int(100), Value::Int(62)],
    });
    assert_eq!(refused(&ds, &request, &ds_opts).code.as_deref(), Some("tool_sampling_unsupported"));
    ds.config_mut().tool_sampling_multi_ready = true;
    let ds_job = job(&ds, &request, &ds_opts);
    assert!(!ds_job.payload.contains_key("tool_start_id"));
    assert!(!ds_job.payload.contains_key("tool_end_id"));
    check(&ds_job.payload, "tool_start_ids", "[60,128806,100,62]");
    check(&ds_job.payload, "tool_end_ids", "[60,47,128806,100,62]");

    // Replay complete delimiters and retain a prefix only when it reaches the pause.
    let prompt = [10, 11];
    let mut ids = prompt.to_vec();
    ids.extend([60, 128_806, 100, 62, 128_799]); // tool tag during thinking is ignored; think_end at index 6
    ids.extend([60, 128_806, 99]); // partial false prefix after think_end
    let after_false = continuation_request(&request, 4, &prompt, Some(false));
    let j_false = build_job(&ds, &ids, &after_false, &ds_opts).unwrap();
    check(&j_false.payload, "think_moe_end", "6");
    assert!(!j_false.payload.contains_key("in_tool_call"));
    ids.extend([60, 128_806]);
    // Older multi-token plugins reject the new resume field.
    let legacy = build_job(&ds, &ids, &after_false, &ds_opts).unwrap();
    assert!(!legacy.payload.contains_key("tool_match_len"));
    ds.config_mut().tool_match_ready = true;
    let j_partial = build_job(&ds, &ids, &after_false, &ds_opts).unwrap();
    check(&j_partial.payload, "tool_match_len", "2");
    assert_eq!(*j_partial.tool_match.lock().unwrap(), 2);
    ids.extend([100, 62, 55]); // full DSML open -> now inside tool call
    let j_open = build_job(&ds, &ids, &after_false, &ds_opts).unwrap();
    check(&j_open.payload, "in_tool_call", "1");
    assert!(matches!(j_open.turn_get("in_tool"), Some(Value::Bool(true))));
    ids.extend([60, 47, 128_806, 100, 62]); // full DSML close -> back in output
    let j_closed = build_job(&ds, &ids, &after_false, &ds_opts).unwrap();
    assert!(!j_closed.payload.contains_key("in_tool_call"));

    // DeepSeek-V4.1 BPE `">\n"` (1018) regression: 3-token prefixes [30, 128825, 10699] / [1718, 128825, 10699]
    // trigger in_tool_call for both `>` (32) and merged `>\n` (1018), while `<｜DSML｜ invoke>` (10700) does not.
    let bpe_opts = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 128_799,
        "tool_start_id" => Value::Null,
        "tool_end_id" => Value::Null,
        "tool_start_ids" => vec![Value::Int(30), Value::Int(128_825), Value::Int(10_699)],
        "tool_end_ids" => vec![Value::Int(1718), Value::Int(128_825), Value::Int(10_699)],
    });
    for tail in [1018_i64, 32_i64] {
        let mut seq = vec![10, 11, 128_799, 30, 128_825, 10_700, tail];
        let j_inv = build_job(&ds, &seq, &after_false, &bpe_opts).unwrap();
        assert!(!j_inv.payload.contains_key("in_tool_call"));
        seq.extend([30, 128_825, 10_699, tail]);
        let j_in = build_job(&ds, &seq, &after_false, &bpe_opts).unwrap();
        check(&j_in.payload, "in_tool_call", "1");
        seq.extend([1718, 128_825, 10_700, tail]);
        let j_still_in = build_job(&ds, &seq, &after_false, &bpe_opts).unwrap();
        check(&j_still_in.payload, "in_tool_call", "1");
        seq.extend([1718, 128_825, 10_699, tail]);
        let j_out = build_job(&ds, &seq, &after_false, &bpe_opts).unwrap();
        assert!(!j_out.payload.contains_key("in_tool_call"));
    }
}

#[test]
fn the_tool_sampler_inherits_the_output_preset() {
    let mut opts = ValidateOptions::new("test");
    opts.defaults =
        ServerDefaults { temperature: 1.0, output_sampling_preset: "vendor-non-thinking".into(), ..Default::default() };
    let request = validate_request(&body(r#""enable_thinking":true,"tool_sampling":{}"#), "chat", &opts).unwrap();
    let j = job(&engine(), &request, &SubmitOptions::new());
    assert!(py_eq(&j.payload["output_sampling"], &j.payload["tool_sampling"]));
    check(j.payload["tool_sampling"].as_dict().unwrap(), "temperature", "0.7");
}

#[test]
fn resumed_jobs_split_prefill_before_the_first_generated_think_end_and_restore_an_open_tool() {
    let shared = engine();
    let req = chat(r#""enable_thinking":true,"tool_sampling":{},"think_moe_top_k":12,"think_moe_alpha_norm":true"#);
    // The old turn in the prompt must not change this turn's phase.
    let prompt = [248069, 248058, 4, 248059, 248068];
    let opts = SubmitOptions::new();
    let mut ids = prompt.to_vec();
    ids.extend([248058, 1, 248059, 248058]);
    let first = continuation_request(&req, 4, &prompt, Some(true));
    let j = build_job(&shared, &ids, &first, &opts).unwrap();
    assert!(!j.payload.contains_key("in_tool_call"));
    assert!(!j.payload.contains_key("think_moe_end"));
    ids.extend([248069, 2, 248058, 3, 248059, 248058, 4]);
    let second = continuation_request(&req, 4, &prompt, Some(false));
    let second = Request::from_value(second.to_value().as_dict().unwrap()).unwrap();
    let j = build_job(&shared, &ids, &second, &opts).unwrap();
    check(&j.payload, "think_moe_end", "9");
    check(&j.payload, "in_tool_call", "1");
    assert!(matches!(j.turn_get("in_tool"), Some(Value::Bool(true))));
    ids.push(248059);
    let closed = build_job(&shared, &ids, &second, &opts).unwrap();
    check(&closed.payload, "think_moe_end", "9");
    assert!(!closed.payload.contains_key("in_tool_call"));
    let fresh = build_job(&shared, &ids, &req, &opts).unwrap();
    assert!(!fresh.payload.contains_key("think_moe_end"));
    assert!(!fresh.payload.contains_key("in_tool_call"));
}

const PING: &str = r#""tools":[{"type":"function","function":{"name":"ping"}}]"#;

/// An engine of this family that has every phase control. `extra` adds ready fields.
fn family_engine(arch: &str, vocab: i64, extra: &str) -> Shared {
    let event = json(&format!(
        r#"{{"event":"ready","context":128,"output_sampling":1,"tool_sampling":1,"tool_sampling_multi":1,
        "tool_match_len":1,"thinking_dry":1,"think_moe_top_k_max":32{extra},
        "model":{{"arch":"{arch}","vocab":{vocab},"eos":2,"layers":4,"hidden":64}}}}"#
    ));
    let mut cfg = EngineConfig { context: 128, stop_ids: vec![2], markers: [35, 9, 2], ..Default::default() };
    validate_ready_base(&mut cfg, &event).expect("valid ready");
    Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default()))
}

/// Without tool_sampling, the engine still learns that a call ends an open thought, so the loop penalty of the thought
/// does not apply to the JSON of the call.
#[test]
fn the_engine_gets_the_rules_of_the_reply_parser_for_tool_markers_in_a_thought() {
    let dry = crucible_server::thinking_loop::thinking_dry_spec();
    let nemo = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 35, "tool_start_id" => 9, "tool_end_id" => 2, "thinking_dry" => dry.clone(),
    });
    let dsml = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 128_799, "tool_start_id" => Value::Null, "tool_end_id" => Value::Null,
        "tool_start_ids" => vec![Value::Int(30), Value::Int(128_825), Value::Int(10_699)],
        "tool_end_ids" => vec![Value::Int(1718), Value::Int(128_825), Value::Int(10_699)],
        "thinking_dry" => dry,
    });
    let markers = r#","thinking_tool_markers":1"#;
    let sampling = r#","tool_sampling":{}"#;
    let none = format!(r#"{PING},"tool_choice":"none""#);
    // (family, vocabulary, options, start field, ready field, request, tool_start_closes_thinking, think_end_closes_tool)
    for (arch, vocab, options, field, extra, request, start_closes, end_closes) in [
        ("nemochonk", 262_144, &nemo, "tool_start_id", markers, PING.to_string(), true, false),
        ("nemochonk", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), true, true),
        // Without tools the parser reads a call marker in a thought as text.
        ("nemochonk", 262_144, &nemo, "tool_start_id", markers, none.clone(), false, false),
        ("nemochonk", 262_144, &nemo, "tool_start_id", markers, r#""tools":null"#.into(), false, false),
        ("nemochonk", 262_144, &nemo, "tool_start_id", markers, format!(r#""tools":null{sampling}"#), false, true),
        // An older engine refuses the fields.
        ("nemochonk", 262_144, &nemo, "tool_start_id", "", format!("{PING}{sampling}"), false, false),
        ("deepseek_v41", 129_280, &dsml, "tool_start_ids", markers, PING.to_string(), true, false),
        ("deepseek_v41", 129_280, &dsml, "tool_start_ids", markers, format!("{PING}{sampling}"), true, false),
        ("deepseek_v41", 129_280, &dsml, "tool_start_ids", markers, none, false, false),
        // These families end a thought only at the end tag.
        ("qwen4_exp", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("qwen4_moe", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("qwen4_dense", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("glm5_next", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("inkling2_loop", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("hy4flash", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("hy_v4_flash", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
        ("muse_glimmer", 262_144, &nemo, "tool_start_id", markers, format!("{PING}{sampling}"), false, false),
    ] {
        let shared = family_engine(arch, vocab, extra);
        assert!(shared.config().policy().family.is_known(), "{arch}");
        let j = job(&shared, &chat(&format!(r#""enable_thinking":true,{request}"#)), options);
        let note = format!("{arch} {extra} {request}");
        let flag = |key: &str| j.payload.get(key).map(Value::truthy);
        assert_eq!(flag("tool_start_closes_thinking"), start_closes.then_some(true), "{note}");
        assert_eq!(flag("think_end_closes_tool"), end_closes.then_some(true), "{note}");
        assert_eq!(j.payload.contains_key(field), start_closes || request.contains("tool_sampling"), "{note}");
        assert_eq!(j.payload.contains_key("tool_end_id"), field == "tool_start_id" && request.contains("tool_sampling"));
        check(&j.payload, "in_thinking", "1");
    }
}

/// The engine never gets a tool start that it must refuse, and a request without phases keeps its wire bytes.
#[test]
fn a_tool_start_that_the_engine_refuses_is_not_sent() {
    let shared = family_engine("nemochonk", 262_144, r#","thinking_tool_markers":1"#);
    let request = chat(&format!(r#""enable_thinking":true,"output_sampling":{{}},{PING}"#));
    for start in [Value::Int(35), Value::Null, Value::Int(262_144)] {
        let options = SubmitOptions::from_dict(&dict! {"think_end_id" => 35, "tool_start_id" => start});
        let j = job(&shared, &request, &options);
        for key in ["tool_start_id", "tool_start_ids", "tool_start_closes_thinking"] {
            assert!(!j.payload.contains_key(key), "{key}");
        }
    }
    let plain = job(&shared, &chat(&format!(r#""enable_thinking":true,{PING}"#)), &SubmitOptions::new());
    for key in ["in_thinking", "tool_start_id", "tool_start_closes_thinking", "think_end_closes_tool"] {
        assert!(!plain.payload.contains_key(key), "{key}");
    }
}

/// A new job for the rest of a reply starts in the phase that the parser has at that token.
#[test]
fn a_continuation_starts_after_a_call_that_ended_the_thought() {
    let markers = r#","thinking_tool_markers":1"#;
    let nemo = family_engine("nemochonk", 262_144, markers);
    let options = SubmitOptions::from_dict(&dict! {"think_end_id" => 35, "tool_start_id" => 9, "tool_end_id" => 2});
    let fields = format!(r#""enable_thinking":true,"tool_sampling":{{}},"think_moe_top_k":8,{PING}"#);
    let request = chat(&fields);
    let prompt = [1, 3, 4];
    for (output, in_tool, end) in [
        (&[34, 50, 9, 60, 32][..], true, "5"),
        (&[34, 50, 9, 60, 35], false, "5"),
        (&[34, 50, 35, 34, 9, 60, 35], false, "5"),
        (&[34, 50, 35, 34, 9, 60], true, "5"),
    ] {
        let ids = [&prompt[..], output].concat();
        let follow = continuation_request(&request, 4, &prompt, Some(false));
        let j = build_job(&nemo, &ids, &follow, &options).unwrap();
        assert_eq!(j.payload.contains_key("in_tool_call"), in_tool, "{output:?}");
        check(&j.payload, "think_moe_end", end);
        check(&j.payload, "in_thinking", "0");
    }

    // The job can also end in the middle of a DSML opener.
    let dsv = family_engine("deepseek_v41", 129_280, markers);
    let options = SubmitOptions::from_dict(&dict! {
        "think_end_id" => 128_799,
        "tool_start_ids" => vec![Value::Int(30), Value::Int(128_825), Value::Int(10_699)],
        "tool_end_ids" => vec![Value::Int(1718), Value::Int(128_825), Value::Int(10_699)],
    });
    let open = continuation_request(&request, 4, &prompt, Some(true));
    let j = build_job(&dsv, &[1, 3, 4, 50, 30, 128_825], &open, &options).unwrap();
    check(&j.payload, "in_thinking", "1");
    check(&j.payload, "tool_match_len", "2");
    let call = continuation_request(&request, 4, &prompt, Some(false));
    let j = build_job(&dsv, &[1, 3, 4, 50, 30, 128_825, 10_699, 32], &call, &options).unwrap();
    check(&j.payload, "in_tool_call", "1");
    check(&j.payload, "think_moe_end", "6");
}

proptest! {
    #[test]
    fn replay_the_committed_suffix_not_prior_turns_or_discarded_tokens(
        history in prop::collection::vec(1..=5i64, 1..20),
        generated in prop::collection::vec(1..=5i64, 1..64),
        cut in 0..64usize, thinking: bool, routed: bool, tools: bool,
    ) {
        let shared = engine();
        let controls = format!(r#""enable_thinking":{thinking},"output_sampling":{{}},"tool_sampling":{},"think_moe_top_k":{}"#,
            if tools { "{}" } else { "null" }, if routed { "8" } else { "null" });
        let req = chat(&controls);
        let opts = SubmitOptions::from_dict(&dict! {"think_end_id" => 1,"tool_start_id" => 2,"tool_end_id" => 3});
        let mut ids = history.clone();
        let mut in_thinking = thinking;
        let mut in_tool = false;
        let mut boundary = None;
        for &id in generated.iter().take(cut) {
            if in_thinking {
                if id == 1 {
                    in_thinking = false;
                    if routed { boundary = Some(ids.len() as i64); }
                }
            } else if tools && id == 2 {
                in_tool = true;
            } else if id == 3 {
                in_tool = false;
            }
            ids.push(id);
        }
        let follow = continuation_request(&req, 4, &history, Some(in_thinking));
        let j = build_job(&shared, &ids, &follow, &opts).unwrap();
        prop_assert_eq!(j.payload.get("in_tool_call").map(Value::truthy), in_tool.then_some(true));
        prop_assert_eq!(crucible_server::sched::lines::int_of(j.payload.get("think_moe_end")), boundary);
    }

    #[test]
    fn routing_round_trip_preserves_k_alpha_and_initial_phase(k in 1..=32i64, alpha: bool, thinking: bool) {
        let req = chat(&format!(r#""enable_thinking":{thinking},"think_moe_top_k":{k},"think_moe_alpha_norm":{alpha}"#));
        let restored = Request::from_value(req.to_value().as_dict().unwrap()).unwrap();
        let shared = engine();
        let opts = SubmitOptions::new();
        let stock = job(&shared, &chat(r#""enable_thinking":true"#), &opts);
        for phase in [None, Some(false), Some(true)] {
            let follow = continuation_request(&restored, 4, &[9,8], phase);
            let j = job(&shared, &follow, &opts);
            prop_assert!(matches!(j.payload.get("think_moe_top_k"), Some(Value::Int(i)) if *i == k));
            prop_assert!(matches!(j.payload.get("think_moe_alpha_norm"), Some(Value::Int(i)) if *i == i64::from(alpha)));
            prop_assert!(matches!(j.payload.get("in_thinking"), Some(Value::Int(i)) if *i == i64::from(phase.unwrap_or(thinking))));
            prop_assert!(!j.payload.contains_key("output_sampling"));
            prop_assert!(!j.payload.contains_key("tool_sampling"));
            prop_assert_ne!(Batch::job_session_key(&j), Batch::job_session_key(&stock));
        }
    }
}
