//! Mirrors of server/tests/test_phase_sampling.py (issue #17: phase-dependent thinking vs output sampling).
mod e1_common;

use crucible_chat::pyjson;
use crucible_server::api::{validate_request, ServerDefaults, ValidateOptions};
use crucible_server::cli::defaults::{Field, PyDefaults};
use crucible_server::cli::formats::Num;
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::run;
use crucible_server::cli::startup::Flow;
use crucible_server::handler::continuation_request;
use crucible_server::lenient::lenient_body;
use crucible_server::request::{OutputSampling, Request};
use crucible_server::sched::backend::{build_job, validate_ready_base, EngineConfig, Shared, SubmitOptions};
use crucible_server::sched::clock::SystemClock;
use crucible_server::sched::error::SchedError;
use crucible_server::sched::lines::CaptureSink;
use crucible_server::service::{Service, ServiceOptions, StderrLog};
use crucible_server::{Dict, Value};
use e1_common::fakes::{FakeBackend, FakeTokenizer};
use std::sync::Arc;

fn chat_body(extra: &str) -> Value {
    let base = format!(
        r#"{{"model": "crucible", "messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 16, "seed": 7, "enable_thinking": true{extra}}}"#
    );
    pyjson::loads(&base).expect("valid test json")
}

/// A request that leaves enable_thinking to the server default. Under auto room, only this one can skip its thinking.
fn default_thinking_body(extra: &str) -> Value {
    let mut body = chat_body(extra);
    let Value::Dict(fields) = &mut body else { panic!("expected an object") };
    fields.shift_remove("enable_thinking").expect("chat_body sets it");
    body
}

fn vendor_thinking_defaults(preset: &str) -> ServerDefaults {
    ServerDefaults {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        presence_penalty: 0.0,
        output_sampling_preset: preset.into(),
        ..ServerDefaults::default()
    }
}

fn make_shared(output_sampling_ready: bool) -> Arc<Shared> {
    let mut cfg = EngineConfig { context: 128, ..EngineConfig::default() };
    cfg.output_sampling_ready = output_sampling_ready;
    Arc::new(Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())))
}

#[test]
fn output_sampling_inherits_base_fields_and_overrides_specified() {
    let body = chat_body(
        r#", "temperature": 1.0, "top_k": 20, "top_p": 0.95, "min_p": 0.05, "presence_penalty": 0.25, "output_sampling": {"temperature": 0.0, "presence_penalty": 1.5}"#,
    );
    let req = validate_request(&body, "chat", &ValidateOptions::new("crucible")).expect("valid");
    assert_eq!(
        req.output_sampling,
        Some(OutputSampling {
            temperature: 0.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        })
    );
    assert!(req.supplied_output_sampling);
}

#[test]
fn output_sampling_null_is_unset() {
    let o = ValidateOptions::new("crucible");
    let plain = validate_request(&chat_body(""), "chat", &o).expect("plain");
    let with_null = validate_request(&chat_body(r#", "output_sampling": null"#), "chat", &o).expect("null");
    assert!(plain.output_sampling.is_none());
    assert!(with_null.output_sampling.is_none());
    assert!(!with_null.supplied_output_sampling);
    assert_eq!(pyjson::dumps(&plain.to_value()), pyjson::dumps(&with_null.to_value()));
}

#[test]
fn output_sampling_validation_errors() {
    let o = ValidateOptions::new("crucible");
    for bad in ["1", r#""greedy""#, "[]", "true"] {
        let err = validate_request(&chat_body(&format!(r#", "output_sampling": {bad}"#)), "chat", &o).unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.param.as_deref(), Some("output_sampling"));
    }

    let err = validate_request(&chat_body(r#", "output_sampling": {"seed": 9}"#), "chat", &o).unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.param.as_deref(), Some("output_sampling"));

    for (field, val) in [
        ("temperature", "-0.1"),
        ("temperature", "2.5"),
        ("top_k", "-1"),
        ("top_k", "300000"),
        ("top_p", "1.1"),
        ("min_p", "-0.01"),
        ("presence_penalty", "2.5"),
        ("frequency_penalty", "-3.0"),
        ("repetition_penalty", "0.0"),
    ] {
        let err = validate_request(
            &chat_body(&format!(r#", "output_sampling": {{"{field}": {val}}}"#)),
            "chat",
            &o,
        )
        .unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.param.as_deref(), Some(format!("output_sampling.{field}").as_str()));
    }
    // Non-finite float (NaN) rejected too.
    let mut os = Dict::new();
    os.insert("temperature".into(), Value::Float(f64::NAN));
    let mut b = match chat_body("") {
        Value::Dict(d) => d,
        _ => unreachable!(),
    };
    b.insert("output_sampling".into(), Value::Dict(os));
    let err = validate_request(&Value::Dict(b), "chat", &o).unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.param.as_deref(), Some("output_sampling.temperature"));
}

#[test]
fn output_sampling_rejected_on_completions() {
    let body = pyjson::loads(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": 7, "output_sampling": {"temperature": 0.0}}"#,
    )
    .unwrap();
    let err = validate_request(&body, "completion", &ValidateOptions::new("crucible")).unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.param.as_deref(), Some("output_sampling"));
}

#[test]
fn output_sampling_preset_applies_only_to_thinking_without_explicit_override() {
    let mut o = ValidateOptions::new("crucible");
    o.defaults = vendor_thinking_defaults("vendor-non-thinking");

    let thinking_req = validate_request(&chat_body(""), "chat", &o).expect("thinking");
    assert_eq!(
        thinking_req.output_sampling,
        Some(OutputSampling {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        })
    );
    assert!(!thinking_req.supplied_output_sampling);

    // Non-thinking request keeps its own sampling without overriding via preset.
    let nt_body = pyjson::loads(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "seed": 7, "enable_thinking": false, "temperature": 0.3}"#,
    )
    .unwrap();
    let non_thinking_req = validate_request(&nt_body, "chat", &o).expect("non-thinking");
    assert!(non_thinking_req.output_sampling.is_none());
    assert_eq!(non_thinking_req.temperature, 0.3);

    // Explicit client output_sampling wins over preset.
    let explicit = validate_request(&chat_body(r#", "output_sampling": {"temperature": 0.0}"#), "chat", &o).unwrap();
    assert_eq!(explicit.output_sampling.as_ref().unwrap().temperature, 0.0);
    assert!(explicit.supplied_output_sampling);

    // Explicit client sampling (such as temperature=0 or top_p=0.5) suppresses the preset.
    let greedy_req = validate_request(&chat_body(r#", "temperature": 0"#), "chat", &o).unwrap();
    assert_eq!(greedy_req.temperature, 0.0);
    assert!(greedy_req.output_sampling.is_none());

    let custom_top_p = validate_request(&chat_body(r#", "top_p": 0.5"#), "chat", &o).unwrap();
    assert!(custom_top_p.output_sampling.is_none());

    // Invalid preset refused by PyDefaults::checked.
    assert!(PyDefaults::checked(vec![("output_sampling_preset".into(), Field::Str("unknown".into()))]).is_err());

    // Valid preset shows in describe().
    let pd = PyDefaults::checked(vec![
        ("temperature".into(), Field::Num(Num::Float(1.0))),
        ("output_sampling_preset".into(), Field::Str("vendor-non-thinking".into())),
    ])
    .unwrap();
    assert_eq!(pd.describe(), "temperature 1.0; output-sampling-preset vendor-non-thinking");
}

#[test]
fn default_preset_none_leaves_output_sampling_unset() {
    let mut o = ValidateOptions::new("crucible");
    o.defaults = vendor_thinking_defaults("none");
    assert_eq!(o.defaults.output_sampling_preset, "none");
    let req = validate_request(&chat_body(""), "chat", &o).unwrap();
    assert!(req.output_sampling.is_none());
}

#[test]
fn continuation_request_propagates_penalty_prompt_and_phase() {
    let req = validate_request(
        &chat_body(r#", "temperature": 1.0, "output_sampling": {"temperature": 0.7, "presence_penalty": 1.5}"#),
        "chat",
        &ValidateOptions::new("crucible"),
    )
    .unwrap();
    let closed = continuation_request(&req, 10, &[1, 2, 3], Some(false));
    assert_eq!(closed.penalty_prompt, Some(3));
    assert_eq!(closed.in_thinking, Some(false));

    let still_thinking = continuation_request(&req, 10, &[1, 2, 3], Some(true));
    assert_eq!(still_thinking.penalty_prompt, Some(3));
    assert_eq!(still_thinking.in_thinking, Some(true));
}

#[test]
fn engine_dict_emits_all_three_penalty_keys_including_neutral_overrides() {
    let req = validate_request(
        &chat_body(
            r#", "temperature": 1.0, "presence_penalty": 1.5, "frequency_penalty": 0.5, "repetition_penalty": 1.2, "output_sampling": {"temperature": 0.7, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}"#,
        ),
        "chat",
        &ValidateOptions::new("crucible"),
    )
    .unwrap();
    let d = req.output_sampling.as_ref().unwrap().engine_dict();
    e1_common::assert_py_eq(d.get("presence_penalty").unwrap(), &Value::Float(0.0));
    e1_common::assert_py_eq(d.get("frequency_penalty").unwrap(), &Value::Float(0.0));
    e1_common::assert_py_eq(d.get("repetition_penalty").unwrap(), &Value::Float(1.0));
}

#[test]
fn build_job_payload_byte_identical_when_unset_and_wired_when_set() {
    let ready_val = pyjson::loads(r#"{"event": "ready", "context": 128, "output_sampling": 1}"#).unwrap();
    let mut cfg = EngineConfig { context: 128, ..EngineConfig::default() };
    validate_ready_base(&mut cfg, &ready_val).unwrap();
    assert!(cfg.output_sampling_ready);

    let shared = make_shared(true);
    let o = ValidateOptions::new("crucible");

    // Unset: single-phase payload omits all three output_sampling keys.
    let plain_req = validate_request(&chat_body(""), "chat", &o).unwrap();
    let plain_job = build_job(&shared, &[1, 2], &plain_req, &SubmitOptions::new()).unwrap();
    assert!(!plain_job.payload.contains_key("output_sampling"));
    assert!(!plain_job.payload.contains_key("think_end_id"));
    assert!(!plain_job.payload.contains_key("in_thinking"));

    // Phased request: wires output_sampling dict, think_end_id, in_thinking=1, no penalty_prompt on first turn.
    let phased_req = validate_request(
        &chat_body(r#", "temperature": 1.0, "output_sampling": {"temperature": 0.0, "presence_penalty": 1.5}"#),
        "chat",
        &o,
    )
    .unwrap();
    let mut opts = SubmitOptions::new();
    opts.think_end_id = Some(Some(248069));
    let phased_job = build_job(&shared, &[1, 2], &phased_req, &opts).unwrap();
    let expected_os = pyjson::loads(
        r#"{"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0}"#,
    )
    .unwrap();
    e1_common::assert_py_eq(phased_job.payload.get("output_sampling").unwrap(), &expected_os);
    e1_common::assert_py_eq(phased_job.payload.get("think_end_id").unwrap(), &Value::Int(248069));
    e1_common::assert_py_eq(phased_job.payload.get("in_thinking").unwrap(), &Value::Int(1));
    assert!(!phased_job.payload.contains_key("penalty_prompt"));

    // Closed continuation sends in_thinking=0 and penalty_prompt=2.
    let cont_req = continuation_request(&phased_req, 8, &[1, 2], Some(false));
    let cont_job = build_job(&shared, &[1, 2, 3, 248069], &cont_req, &opts).unwrap();
    e1_common::assert_py_eq(cont_job.payload.get("in_thinking").unwrap(), &Value::Int(0));
    e1_common::assert_py_eq(cont_job.payload.get("penalty_prompt").unwrap(), &Value::Int(2));

    // Missing think_end_id (explicit None from tokenizer) refuses with 400.
    let mut no_think_end = SubmitOptions::new();
    no_think_end.think_end_id = Some(None);
    let err = match build_job(&shared, &[1, 2], &phased_req, &no_think_end) {
        Ok(_) => panic!("expected ApiError when think_end_id is None"),
        Err(e) => e,
    };
    match err {
        SchedError::Api(api) => {
            assert_eq!(api.status, 400);
            assert!(api.message.contains("think-end"), "unexpected error: {}", api.message);
        }
        other => panic!("expected ApiError, got {other:?}"),
    }

    // Engine without output_sampling capability refuses with 400 output_sampling_unsupported.
    let no_cap_shared = make_shared(false);
    let err = match build_job(&no_cap_shared, &[1, 2], &phased_req, &opts) {
        Ok(_) => panic!("expected ApiError when engine lacks output_sampling"),
        Err(e) => e,
    };
    match err {
        SchedError::Api(api) => {
            assert_eq!(api.status, 400);
            assert_eq!(api.code.as_deref(), Some("output_sampling_unsupported"));
        }
        other => panic!("expected ApiError, got {other:?}"),
    }
}

#[test]
fn lenient_refuses_repeat_last_n_when_output_sampling_penalized() {
    let err = lenient_body(chat_body(r#", "repeat_last_n": 64, "output_sampling": {"presence_penalty": 1.5}"#))
        .unwrap_err();
    assert_eq!(err.status, 400);
    assert_eq!(err.param.as_deref(), Some("repeat_last_n"));
}

#[test]
fn skipping_thinking_resolves_null_fields_again_and_keeps_explicit_values() {
    let mut defaults = vendor_thinking_defaults("vendor-non-thinking");
    defaults.non_thinking = Some(Box::new(ServerDefaults {
        temperature: 0.7,
        top_p: 0.8,
        presence_penalty: 1.5,
        ..ServerDefaults::default()
    }));
    let mut o = ValidateOptions::new("crucible");
    o.defaults = defaults.clone();
    o.default_thinking = true;
    let opts = ServiceOptions { min_thinking_tokens: 100, defaults, ..ServiceOptions::default() };
    let mut tokenizer = FakeTokenizer::new(vec![1, 2]);
    tokenizer.has = vec!["think_close_ids"];
    let backend = FakeBackend::new(Value::Int(128));
    let service = Service::new(Arc::new(backend), Arc::new(tokenizer), opts, None, None, Arc::new(StderrLog));
    for temp in ["null", "0.6"] {
        let body = default_thinking_body(&format!(r#", "temperature":{temp}, "top_p":null"#));
        let req = validate_request(&body, "chat", &o).unwrap();
        assert_eq!(req.output_sampling.is_some(), temp == "null");
        let (planned, _, _) = service.plan(&req).unwrap();
        assert!(!planned.enable_thinking);
        assert!(planned.output_sampling.is_none());
        let expected = if temp == "null" { 0.7 } else { 0.6 };
        assert_eq!((planned.temperature, planned.top_p, planned.presence_penalty), (expected, 0.8, 1.5));
    }
}

#[test]
fn skipped_thinking_rebases_omitted_tool_fields_without_losing_explicit_values() {
    let mut defaults = vendor_thinking_defaults("vendor-non-thinking");
    defaults.non_thinking =
        Some(Box::new(ServerDefaults { temperature: 0.3, top_p: 0.6, top_k: 12, ..Default::default() }));
    let mut opts = ValidateOptions::new("crucible");
    opts.defaults = defaults.clone();
    opts.default_thinking = true;
    let mut tokenizer = FakeTokenizer::new(vec![1, 2]);
    tokenizer.has = vec!["think_close_ids"];
    let service = Service::new(
        Arc::new(FakeBackend::new(Value::Int(128))),
        Arc::new(tokenizer),
        ServiceOptions { min_thinking_tokens: 100, defaults, ..Default::default() },
        None,
        None,
        Arc::new(StderrLog),
    );
    let req = validate_request(
        &default_thinking_body(r#", "tool_sampling": {"temperature":0.7, "top_p":null, "presence_penalty":1.5}"#),
        "chat",
        &opts,
    )
    .unwrap();
    let (planned, _, _) = service.plan(&req).unwrap();
    assert!(!planned.enable_thinking && planned.output_sampling.is_none());
    let wire = planned.to_value();
    let tool = wire.get("tool_sampling").expect("tool phase");
    let expected = pyjson::loads(
        r#"{"temperature":0.7,"top_k":12,"top_p":0.6,"min_p":0,
        "presence_penalty":1.5,"frequency_penalty":0,"repetition_penalty":1}"#,
    )
    .unwrap();
    e1_common::assert_py_eq(tool, &expected);

    // A partial explicit output object still inherits the new base values. The tool inherits those in turn.
    let req = validate_request(
        &default_thinking_body(r#", "output_sampling": {"temperature":1.0}, "tool_sampling": {"top_k":20}"#),
        "chat",
        &opts,
    )
    .unwrap();
    let (planned, _, _) = service.plan(&req).unwrap();
    let output = planned.output_sampling.unwrap();
    let tool = planned.tool_sampling.unwrap();
    assert_eq!((output.temperature, output.top_k, output.top_p), (1.0, 12, 0.6));
    assert_eq!((tool.temperature, tool.top_k, tool.top_p), (1.0, 20, 0.6));
}

#[test]
fn skips_thinking_clears_preset_output_sampling_but_keeps_explicit() {
    let s_opts = ServiceOptions {
        min_thinking_tokens: 100,
        defaults: vendor_thinking_defaults("vendor-non-thinking"),
        ..ServiceOptions::default()
    };
    let backend = FakeBackend::new(Value::Int(128));
    let mut tokenizer = FakeTokenizer::new(vec![1, 2]);
    tokenizer.has = vec!["think_close_ids"];
    let service = Service::new(
        Arc::new(backend),
        Arc::new(tokenizer),
        s_opts,
        None,
        None,
        Arc::new(StderrLog),
    );
    let mut v_opts = ValidateOptions::new("crucible");
    v_opts.defaults = vendor_thinking_defaults("vendor-non-thinking");
    v_opts.default_thinking = true;
    let preset_req = validate_request(&default_thinking_body(""), "chat", &v_opts).unwrap();
    assert!(preset_req.output_sampling.is_some() && !preset_req.supplied_output_sampling);
    let (planned, _, _) = service.plan(&preset_req).unwrap();
    assert!(!planned.enable_thinking);
    assert!(planned.output_sampling.is_none());

    let explicit_body = default_thinking_body(r#", "output_sampling": {"temperature": 0.2}"#);
    let explicit_req = validate_request(&explicit_body, "chat", &v_opts).unwrap();
    assert!(explicit_req.supplied_output_sampling);
    let (planned_explicit, _, _) = service.plan(&explicit_req).unwrap();
    assert!(!planned_explicit.enable_thinking);
    assert_eq!(planned_explicit.output_sampling.as_ref().unwrap().temperature, 0.2);

    // The client asked for thinking itself, so the same small max_tokens keeps the thinking and its output sampling.
    let asked = validate_request(&chat_body(""), "chat", &v_opts).unwrap();
    let (planned_asked, _, _) = service.plan(&asked).unwrap();
    assert!(planned_asked.enable_thinking && planned_asked.output_sampling.is_some());
}

#[test]
fn cli_rejects_serial_with_output_sampling_preset_and_round_trips_request() {
    let argv = [
        "crucible-server",
        "/nonexistent",
        "--serial",
        "--output-sampling-preset",
        "vendor-non-thinking",
    ];
    let mut startup = NativeStartup::new(argv.iter().map(|s| s.to_string()).collect());
    assert_eq!(run::main(&mut startup), Flow::Exit(2));

    let mut r = Request::new("chat", "crucible", 16, 0);
    r.output_sampling = Some(OutputSampling {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        min_p: 0.0,
        presence_penalty: 1.5,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
    });
    r.supplied_output_sampling = true;
    r.in_thinking = Some(false);
    let Value::Dict(d) = r.to_value() else { panic!("dict") };
    let back = Request::from_value(&d).expect("round-trip");
    assert_eq!(back.output_sampling, r.output_sampling);
    assert!(back.supplied_output_sampling);
    assert_eq!(back.in_thinking, Some(false));
}

#[test]
fn thinking_dry_wire_forwarding_is_strictly_thinking_phase_and_engine_gated() {
    let ready_val =
        pyjson::loads(r#"{"event": "ready", "context": 128, "output_sampling": 1, "thinking_dry": 1}"#).unwrap();
    let mut cfg = EngineConfig { context: 128, ..EngineConfig::default() };
    validate_ready_base(&mut cfg, &ready_val).unwrap();
    assert!(cfg.thinking_dry_ready);
    let dry_shared = Arc::new(Shared::new(cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())));
    let legacy_shared = make_shared(true);

    let o = ValidateOptions::new("crucible");
    let dry_spec = crucible_server::thinking_loop::thinking_dry_spec();
    let mut opts = SubmitOptions::new();
    opts.think_end_id = Some(Some(248069));
    opts.thinking_dry = Some(dry_spec.clone());

    let think_req = validate_request(&chat_body(r#", "enable_thinking": true"#), "chat", &o).unwrap();
    let job = build_job(&dry_shared, &[1, 2], &think_req, &opts).unwrap();
    e1_common::assert_py_eq(job.payload.get("thinking_dry").unwrap(), &dry_spec);
    e1_common::assert_py_eq(job.payload.get("in_thinking").unwrap(), &Value::Int(1));
    e1_common::assert_py_eq(job.payload.get("think_end_id").unwrap(), &Value::Int(248069));

    let legacy_job = build_job(&legacy_shared, &[1, 2], &think_req, &opts).unwrap();
    assert!(!legacy_job.payload.contains_key("thinking_dry"));

    let non_think = validate_request(&chat_body(r#", "enable_thinking": false"#), "chat", &o).unwrap();
    let nt_job = build_job(&dry_shared, &[1, 2], &non_think, &opts).unwrap();
    assert!(!nt_job.payload.contains_key("thinking_dry"));

    let closed_cont = continuation_request(&think_req, 8, &[1, 2], Some(false));
    let closed_job = build_job(&dry_shared, &[1, 2, 3, 248069], &closed_cont, &opts).unwrap();
    assert!(!closed_job.payload.contains_key("thinking_dry"));

    let open_cont = continuation_request(&think_req, 8, &[1, 2], Some(true));
    let open_job = build_job(&dry_shared, &[1, 2, 3], &open_cont, &opts).unwrap();
    e1_common::assert_py_eq(open_job.payload.get("thinking_dry").unwrap(), &dry_spec);
    e1_common::assert_py_eq(open_job.payload.get("penalty_prompt").unwrap(), &Value::Int(2));

    let mut no_end = opts.clone();
    no_end.think_end_id = Some(None);
    let skipped = build_job(&dry_shared, &[1, 2], &think_req, &no_end).unwrap();
    assert!(!skipped.payload.contains_key("thinking_dry"));

    // NemoChonk with enable_thinking=false prefills empty [THINK][/THINK], so thinking is already closed
    // (in_thinking=0, no thinking_dry). Explicit reasoning_effort=low keeps thinking on and wires thinking_dry.
    let nemo_ready = pyjson::loads(
        r#"{"event":"ready","context":128,"output_sampling":1,"tool_sampling":1,"thinking_dry":1,"model":{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}"#,
    )
    .unwrap();
    let mut nemo_cfg =
        EngineConfig { context: 128, stop_ids: vec![2], markers: [35, 9, 2], ..EngineConfig::default() };
    validate_ready_base(&mut nemo_cfg, &nemo_ready).unwrap();
    assert!(nemo_cfg.thinking_dry_ready);
    let nemo_shared = Arc::new(Shared::new(nemo_cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())));
    let mut nemo_opts = SubmitOptions::new();
    nemo_opts.think_end_id = Some(Some(35));
    nemo_opts.thinking_dry = Some(dry_spec.clone());
    let nemo_off = validate_request(&chat_body(r#", "enable_thinking": false"#), "chat", &o).unwrap();
    let nemo_off_job = build_job(&nemo_shared, &[1, 3, 4, 34, 35], &nemo_off, &nemo_opts).unwrap();
    assert!(!nemo_off_job.payload.contains_key("thinking_dry"));
    assert!(!nemo_off_job.payload.contains_key("in_thinking"));
    let nemo_low = validate_request(&chat_body(r#", "reasoning_effort": "low""#), "chat", &o).unwrap();
    let nemo_low_job = build_job(&nemo_shared, &[1, 3, 4], &nemo_low, &nemo_opts).unwrap();
    e1_common::assert_py_eq(nemo_low_job.payload.get("thinking_dry").unwrap(), &dry_spec);
    e1_common::assert_py_eq(nemo_low_job.payload.get("in_thinking").unwrap(), &Value::Int(1));
    e1_common::assert_py_eq(nemo_low_job.payload.get("think_end_id").unwrap(), &Value::Int(35));

    // H2 regression: Inkling2 ready does not advertise thinking_dry, so direct text and tool-call requests
    // never receive thinking_dry.
    let ink_ready = pyjson::loads(
        r#"{"event":"ready","context":128,"output_sampling":1,"tool_sampling":1,"think_moe_top_k_max":4,"model":{"arch":"inkling2_loop","vocab":200064,"eos":200002,"layers":32,"hidden":2048}}"#,
    )
    .unwrap();
    let mut ink_cfg = EngineConfig { context: 128, stop_ids: vec![200002], ..EngineConfig::default() };
    validate_ready_base(&mut ink_cfg, &ink_ready).unwrap();
    assert!(!ink_cfg.thinking_dry_ready);
    let ink_shared = Arc::new(Shared::new(ink_cfg, Arc::new(SystemClock), Arc::new(CaptureSink::default())));
    let mut ink_opts = SubmitOptions::new();
    ink_opts.think_end_id = Some(Some(200010));
    ink_opts.thinking_dry = Some(dry_spec);
    let ink_job = build_job(&ink_shared, &[1, 2], &think_req, &ink_opts).unwrap();
    assert!(!ink_job.payload.contains_key("thinking_dry"));
    let ink_tool_req = validate_request(
        &chat_body(
            r#", "enable_thinking": true, "tools": [{"type": "function", "function": {"name": "ping"}}]"#,
        ),
        "chat",
        &o,
    )
    .unwrap();
    let ink_tool_job = build_job(&ink_shared, &[1, 2], &ink_tool_req, &ink_opts).unwrap();
    assert!(!ink_tool_job.payload.contains_key("thinking_dry"));
}
