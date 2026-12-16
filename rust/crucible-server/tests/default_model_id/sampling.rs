//! Exercise the actual serve parser and model detector, then the three HTTP converters.
use super::*;
use crucible_server::api::{validate_request, ValidateOptions};
use crucible_server::{lenient, messages_api, responses_api};

const FLASH: &str = r#"{"model_type":"qwen4_exp"}"#;
const MOE: &str = r#"{"model_type":"qwen4_moe","hidden_size":2048}"#;
const DENSE: &str = r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#;
const GLM: &str = r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#;
const INKLING: &str = r#"{"model_type":"inkling2_loop","text_config":{"model_type":"inkling2_loop_text"}}"#;
const HY4: &str = r#"{"model_type":"hy_v4_flash","vocab_size":120832}"#;

fn start(config: &str, generation: &str, flags: &[&str]) -> (Flow, RecordingStartup) {
    let dir = scratch_dir("sampling");
    fs::write(dir.join("config.json"), config).unwrap();
    if !generation.is_empty() {
        fs::write(dir.join("generation_config.json"), generation).unwrap();
    }
    let result = run_startup(&dir, flags);
    fs::remove_dir_all(dir).unwrap();
    result
}

fn options(config: &str, generation: &str, flags: &[&str]) -> ValidateOptions {
    let (flow, rec) = start(config, generation, flags);
    assert_eq!(flow, Flow::Return(0), "{}", rec.stderr);
    let mut o = ValidateOptions::new("crucible");
    o.defaults = rec.defaults.native();
    o.default_thinking = matches!(rec.service_call.unwrap().get("default_thinking"), Some(A::V(Value::Bool(true))));
    o
}

fn request(o: &ValidateOptions, route: &str, fields: &str) -> Result<Request, String> {
    let input = match route {
        "responses" => r#""input":"Hi""#,
        "completion" => r#""prompt":"Hi","max_tokens":1"#,
        _ => r#""messages":[{"role":"user","content":"Hi"}],"max_tokens":4096"#,
    };
    let body = pyjson::loads(&format!("{{{input},{fields}}}")).unwrap();
    let chat = match route {
        "messages" => messages_api::chat_body(&body),
        "responses" => responses_api::chat_body(&body),
        _ => lenient::lenient_body(body).map(|v| v.0),
    }
    .map_err(|e| e.message)?;
    let kind = if route == "completion" { "completion" } else { "chat" };
    validate_request(&chat, kind, o).map_err(|e| e.message)
}

fn profile(r: &Request) -> (f64, f64, i64, f64, f64, f64, f64) {
    (r.temperature, r.top_p, r.top_k, r.min_p, r.presence_penalty, r.frequency_penalty, r.repetition_penalty)
}

#[test]
fn startup_and_discovery_show_the_active_profile() {
    let (flow, rec) = start(FLASH, "", &["--top-k", "13"]);
    assert_eq!(flow, Flow::Return(0));
    assert!(rec.stderr.contains("Sampling (thinking off):"), "{}", rec.stderr);
    let backend = Arc::new(StubBackend { ablate: false, loop_req: false, last_models: Mutex::new(vec![]) });
    let opt = ServiceOptions { defaults: rec.defaults.native(), ..Default::default() };
    let svc = Arc::new(Service::new(backend, Arc::new(StubTokenizer), opt, None, None, Arc::new(NullLog)));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = Server::new(svc);
    let serving = server.clone();
    let thread = std::thread::spawn(move || serving.serve(listener));
    let (health_status, health) = http_json(port, "GET", "/health", None);
    let (models_status, models) = http_json(port, "GET", "/v1/models", None);
    server.stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    thread.join().unwrap();
    assert_eq!((health_status, models_status), (200, 200));
    for key in ["active", "queued"] {
        assert!(matches!(health.get(key), Some(Value::Int(0))), "{key}: {health:?}");
    }
    for api in [&health, &models.get("data").unwrap().as_list().unwrap()[0]] {
        let profile = api.get("sampling_defaults").unwrap();
        assert!(matches!(profile.get("temperature"), Some(Value::Float(0.7))));
        assert!(matches!(profile.get("top_k"), Some(Value::Int(13))));
        assert!(matches!(profile.get("presence_penalty"), Some(Value::Float(1.5))));
        assert!(matches!(profile.get("enable_thinking"), Some(Value::Bool(false))));
    }
}

#[test]
fn startup_reports_one_unambiguous_active_profile() {
    let (flow, rec) = start(FLASH, "", &["--temperature", "0", "--top-k", "200000"]);
    assert_eq!(flow, Flow::Return(0));
    let line = rec.stderr.lines().find(|s| s.starts_with("Sampling (")).unwrap();
    let active = pyjson::loads(line.split_once(": ").unwrap().1).unwrap();
    assert!(matches!(active.get("presence_penalty"), Some(Value::Float(0.0))));
    assert!(matches!(active.get("top_k"), Some(Value::Int(180_000))));
    assert!(!rec.stderr.contains("presence_penalty 1.5"), "{}", rec.stderr);
}

#[test]
fn every_partial_override_retains_the_other_non_thinking_defaults() {
    let o = options(FLASH, "", &[]);
    let fields =
        ["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty"];
    let values = ["0.6", "1", "0", "0.15", "0", "-1", "1.2"];
    for mask in 0..128 {
        let body = fields
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let v = if mask & (1 << i) != 0 { values[i] } else { "null" };
                format!(r#""{k}":{v}"#)
            })
            .collect::<Vec<_>>()
            .join(",");
        let r = request(&o, "chat", &body).unwrap();
        let got = [
            r.temperature,
            r.top_p,
            r.top_k as f64,
            r.min_p,
            r.presence_penalty,
            r.frequency_penalty,
            r.repetition_penalty,
        ];
        let defaults = [0.7, 0.8, 20.0, 0.0, 1.5, 0.0, 1.0];
        for i in 0..7 {
            let want = if mask & (1 << i) != 0 { values[i].parse().unwrap() } else { defaults[i] };
            assert_eq!(got[i], want, "{body} {}", fields[i]);
        }
    }
}

#[test]
fn qwen_cards_select_both_modes_on_all_routes() {
    for config in [FLASH, MOE, DENSE] {
        let o = options(config, r#"{"do_sample":true,"temperature":1.0,"top_k":20,"top_p":0.95}"#, &[]);
        assert_eq!(o.default_thinking, config != FLASH);
        for (route, fields, thinking) in [
            ("chat", r#""reasoning_effort":"none""#, false),
            ("chat", r#""reasoning_effort":"low""#, true),
            ("chat", r#""chat_template_kwargs":{"enable_thinking":false}"#, false),
            ("responses", r#""reasoning":{"effort":"none"}"#, false),
            ("responses", r#""reasoning":{"effort":"medium","summary":"auto"}"#, true),
            ("messages", r#""thinking":{"type":"disabled"}"#, false),
            ("messages", r#""thinking":{"type":"adaptive"},"output_config":{"effort":"high"}"#, true),
            ("messages", r#""thinking":{"type":"enabled","budget_tokens":1024}"#, true),
        ] {
            let r = request(&o, route, fields).unwrap();
            assert_eq!(r.enable_thinking, thinking);
            let want = if thinking { (1.0, 0.95, 20, 0.0, 0.0, 0.0, 1.0) } else { (0.7, 0.8, 20, 0.0, 1.5, 0.0, 1.0) };
            assert_eq!(profile(&r), want, "{config} {route}: {fields}");
            if fields.contains("budget_tokens") {
                assert_eq!(r.thinking_budget, Some(1024));
            }
        }
    }
}

#[test]
fn missing_or_greedy_files_use_the_family_profile() {
    for config in [FLASH, MOE, DENSE, GLM, INKLING, HY4] {
        for file in ["", "{}", r#"{"do_sample":false,"temperature":0.5}"#, r#"{"temperature":0}"#] {
            let o = options(config, file, &["--model-name", "renamed"]);
            for on in [true, false] {
                let r = request(&o, "chat", &format!(r#""enable_thinking":{on}"#)).unwrap();
                let want = match config {
                    GLM => (1.0, 0.95, 0, 0.0),
                    INKLING => (1.0, 1.0, 0, 0.0),
                    HY4 => (0.9, 1.0, 0, 0.0),
                    _ if on => (1.0, 0.95, 20, 0.0),
                    _ => (0.7, 0.8, 20, 1.5),
                };
                assert_eq!((r.temperature, r.top_p, r.top_k, r.presence_penalty), want, "{config} {file}");
                if config == HY4 {
                    assert_eq!(r.spec, 0);
                }
            }
        }
    }
}

#[test]
fn single_profile_families_keep_the_same_defaults_across_apis() {
    let glm = r#"{"_from_model_config":true,"eos_token_id":[154820,154827,154829],"pad_token_id":154820,
        "temperature":1.0,"top_p":0.95,"transformers_version":"5.16.0"}"#;
    let inkling = r#"{"do_sample":true,"temperature":1.0,"eos_token_id":200006,"pad_token_id":199999}"#;
    let hy4 = r#"{"bos_token_id":120000,"do_sample":true,"eos_token_id":120025,"pad_token_id":120002,
        "temperature":0.9,"top_k":-1,"top_p":1,"transformers_version":"5.23.0"}"#;
    for (config, file, temp, p) in [(GLM, glm, 1.0, 0.95), (INKLING, inkling, 1.0, 1.0), (HY4, hy4, 0.9, 1.0)] {
        let o = options(config, file, &[]);
        assert_eq!(o.default_thinking, config != HY4);
        for (route, fields, on) in [
            ("chat", r#""enable_thinking":false"#, false),
            ("chat", r#""reasoning_effort":"high""#, true),
            ("responses", r#""reasoning":{"effort":"low"}"#, true),
            ("responses", r#""reasoning":{"effort":"none"}"#, false),
            ("messages", r#""thinking":{"type":"enabled","budget_tokens":1024}"#, true),
            ("messages", r#""thinking":{"type":"disabled"}"#, false),
        ] {
            let r = request(&o, route, fields).unwrap();
            assert_eq!(r.enable_thinking, on);
            assert_eq!(profile(&r), (temp, p, 0, 0.0, 0.0, 0.0, 1.0));
        }
    }
}

#[test]
fn checkpoint_fields_survive_partial_cli_and_request_overrides() {
    let file = r#"{"temperature":0.9,"top_k":37.0,"top_p":0.92,"min_p":0.02,"presence_penalty":0.2,
                   "frequency_penalty":-0.3,"repetition_penalty":1.08,"max_new_tokens":8192}"#;
    for config in [GLM, INKLING, HY4, FLASH, MOE, DENSE] {
        let o = options(config, file, &["--default-thinking", "on", "--top-p", "0.85"]);
        assert_eq!(profile(&request(&o, "chat", r#""seed":1"#).unwrap()), (0.9, 0.85, 37, 0.02, 0.2, -0.3, 1.08));
        for route in ["chat", "responses", "messages"] {
            let r = request(&o, route, r#""temperature":0.6,"top_p":null,"seed":7"#).unwrap();
            assert_eq!(profile(&r), (0.6, 0.85, 37, 0.02, 0.2, -0.3, 1.08));
            assert_eq!(r.seed, 7);
        }
    }
}

#[test]
fn cli_flags_override_each_mode_and_greedy_disables_the_automatic_output_preset() {
    let o = options(
        MOE,
        "",
        &[
            "--temperature",
            "0",
            "--top-k",
            "16",
            "--top-p",
            "0.9",
            "--min-p",
            "0.03",
            "--presence-penalty",
            "0.1",
            "--frequency-penalty",
            "-0.2",
            "--repetition-penalty",
            "1.05",
            "--output-sampling-preset",
            "vendor-non-thinking",
        ],
    );
    for on in [true, false] {
        let r = request(&o, "chat", &format!(r#""enable_thinking":{on}"#)).unwrap();
        assert_eq!(profile(&r), (0.0, 0.9, 16, 0.03, 0.1, -0.2, 1.05));
        assert!(r.output_sampling.is_none());
    }
    let r = request(&o, "chat", r#""temperature":0.6,"repetition_penalty":1"#).unwrap();
    assert_eq!(profile(&r), (0.6, 0.9, 16, 0.03, 0.1, -0.2, 1.0));
    let r = request(&o, "completion", r#""logprobs":true,"temperature":0"#).unwrap();
    assert_eq!((r.presence_penalty, r.frequency_penalty, r.repetition_penalty), (0.0, 0.0, 1.0));
}

#[test]
fn invalid_checkpoint_numbers_fail_before_loading_the_engine() {
    for file in [r#"{"top_p":1.2}"#, r#"{"temperature":"cold"}"#, r#"{"repetition_penalty":0}"#, r#"{"do_sample":1}"#] {
        let (flow, rec) = start(FLASH, file, &[]);
        assert_eq!(flow, Flow::Exit(2), "{file}");
        assert!(rec.stderr.contains("generation_config.json"), "{}", rec.stderr);
    }
}

#[test]
fn nulls_are_omissions_but_zero_and_one_override() {
    let o = options(MOE, "", &[]);
    for route in ["chat", "responses", "messages"] {
        let r = request(
            &o,
            route,
            r#""temperature":null,"top_k":null,"top_p":null,"seed":null,"min_p":null,
            "presence_penalty":null,"frequency_penalty":null,"repetition_penalty":null"#,
        )
        .unwrap();
        assert_eq!(profile(&r), (1.0, 0.95, 20, 0.0, 0.0, 0.0, 1.0));
        assert!(r.supplied_sampling.is_empty());
        let r = request(
            &o,
            route,
            r#""temperature":1.2,"top_k":0,"top_p":1,"min_p":0.05,"seed":0,
            "presence_penalty":0.5,"frequency_penalty":-0.1,"repeat_penalty":1.2"#,
        )
        .unwrap();
        assert_eq!(profile(&r), (1.2, 1.0, 0, 0.05, 0.5, -0.1, 1.2));
        assert_eq!(r.seed, 0);
    }
    let chat = request(&o, "chat", r#""temperature":0.6,"n":1,"logprobs":false"#).unwrap();
    assert_eq!(profile(&chat), (0.6, 0.95, 20, 0.0, 0.0, 0.0, 1.0));
}

#[test]
fn neutral_client_options_and_null_output_fields_do_not_change_sampling() {
    let o = options(FLASH, "", &[]);
    for route in ["chat", "responses", "messages"] {
        let r =
            request(&o, route, r#""n":1,"logprobs":false,"chat_template_kwargs":{"enable_thinking":null}"#).unwrap();
        assert_eq!((r.temperature, r.top_logprobs), (0.7, 0));
        for bad in [r#""n":2"#, r#""logprobs":true"#, r#""temperature":2.1"#, r#""seed":-1"#] {
            assert!(request(&o, route, bad).is_err(), "{route}: {bad}");
        }
    }
    let r =
        request(&o, "chat", r#""output_sampling":{"temperature":null,"top_p":null,"presence_penalty":null}"#).unwrap();
    let out = r.output_sampling.unwrap();
    assert_eq!((out.temperature, out.top_p, out.presence_penalty), (0.7, 0.8, 1.5));
    for name in ["repeat_penalty", "repetition_penalty"] {
        let body = format!(r#""repeat_last_n":12,"extra_body":{{"{name}":1.1}}"#);
        assert!(request(&o, "chat", &body).unwrap_err().contains("repeat_last_n"));
    }
}

#[test]
fn count_and_generation_share_thinking_controls() {
    let o = options(FLASH, "", &[]);
    let body = pyjson::loads(
        r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2048,
        "extra_body":{"chat_template_kwargs":{"enable_thinking":true},"top_k":10},
        "reasoning_effort":"medium","repeat_penalty":1.2,"min_p":0.05}"#,
    )
    .unwrap();
    let count = crucible_server::anthropic::chat_body(&body).unwrap();
    let generation = messages_api::chat_body(&body).unwrap();
    for raw in [&count, &generation] {
        let r = validate_request(raw, "chat", &o).unwrap();
        assert!(r.enable_thinking);
        assert_eq!(r.reasoning_effort, "medium");
    }
    assert!(count.get("top_k").is_none());
    assert!(count.get("repeat_penalty").is_none());
}

#[test]
fn nested_and_flat_controls_are_equivalent_and_conflicts_fail() {
    let o = options(FLASH, "", &[]);
    for route in ["chat", "responses", "messages"] {
        for fields in [
            r#""extra_body":{"chat_template_kwargs":{"enable_thinking":true,"thinking_budget":512},"top_k":11}"#,
            r#""chat_template_kwargs":{"enable_thinking":true},"thinking_budget":512,"top_k":11"#,
            r#""reasoning_effort":"high","thinking_budget":512,"top_k":11"#,
        ] {
            let r = request(&o, route, fields).unwrap();
            assert!(r.enable_thinking);
            assert_eq!((r.thinking_budget, r.temperature, r.top_k, r.top_p), (Some(512), 1.0, 11, 0.95));
        }
        for bad in [
            r#""repeat_penalty":1.1,"repetition_penalty":1.2"#,
            r#""extra_body":{"tools":[]}"#,
            r#""extra_body":{"top_p":0.8},"top_p":1"#,
            r#""chat_template_kwargs":{"thinking_budget":0}"#,
            r#""thinking_budget":32,"chat_template_kwargs":{"thinking_budget":33}"#,
        ] {
            assert!(request(&o, route, bad).is_err(), "{route} {bad}");
        }
    }
    let r = request(&o, "chat", r#""repeat_penalty":1,"repetition_penalty":1.0"#).unwrap();
    assert_eq!(r.repetition_penalty, 1.0);
    let r = request(&o, "chat", r#""reasoning":{"effort":"low"}"#).unwrap();
    assert!(r.enable_thinking);
    let r = request(&o, "chat", r#""thinking":{"type":"enabled","clear_thinking":false}"#).unwrap();
    assert!(r.enable_thinking);
    assert_eq!(r.preserve_thinking, Some(true));
}

#[test]
fn chat_thinking_accepts_adaptive_and_enabled_budgets() {
    let o = options(FLASH, "", &[]);
    let adaptive = request(&o, "chat", r#""thinking":{"type":"adaptive"}"#).unwrap();
    assert!(adaptive.enable_thinking);
    assert_eq!(adaptive.thinking_budget, None);
    for budget in [1, 1024, 262144] {
        let fields = format!(r#""thinking":{{"type":"enabled","budget_tokens":{budget}}}"#);
        let r = request(&o, "chat", &fields).unwrap();
        assert!(r.enable_thinking);
        assert_eq!(r.thinking_budget, Some(budget));
        let same = format!(r#"{fields},"max_thinking_tokens":{budget}"#);
        assert_eq!(request(&o, "chat", &same).unwrap().thinking_budget, Some(budget));
    }
}

#[test]
fn chat_proxy_objects_select_the_same_mode_as_flat_fields() {
    let o = options(MOE, "", &[]);
    for fields in [
        r#""thinking":{"type":"disabled"}"#,
        r#""thinking":{"type":"adaptive"}"#,
        r#""thinking":{"type":"enabled","budget_tokens":1024,"clear_thinking":false}"#,
        r#""reasoning":{"effort":"high"}"#,
        r#""reasoning":{"effort":"none"}"#,
    ] {
        let flat = request(&o, "chat", fields).unwrap();
        let nested = format!(r#""extra_body":{{{fields}}}"#);
        for wrapped in [nested.clone(), format!("{fields},{nested}")] {
            let r = request(&o, "chat", &wrapped).unwrap();
            assert_eq!(r.enable_thinking, flat.enable_thinking, "{wrapped}");
            assert_eq!(r.effort_word, flat.effort_word, "{wrapped}");
            assert_eq!(r.thinking_budget, flat.thinking_budget, "{wrapped}");
            assert_eq!(r.preserve_thinking, flat.preserve_thinking, "{wrapped}");
            assert_eq!(profile(&r), profile(&flat), "{wrapped}");
        }
    }
}

#[test]
fn chat_rejects_conflicting_or_invalid_thinking_controls() {
    let o = options(FLASH, "", &[]);
    for bad in [
        r#""thinking":{"type":"enabled","budget_tokens":1024},"max_thinking_tokens":512"#,
        r#""extra_body":{"thinking":{"type":"enabled","budget_tokens":1024}},"thinking_budget":512"#,
        r#""thinking":{"type":"adaptive","budget_tokens":1024}"#,
        r#""thinking":{"type":"disabled","budget_tokens":1024}"#,
        r#""thinking":{"type":"enabled"},"extra_body":{"thinking":{"type":"disabled"}}"#,
        r#""reasoning":{"effort":"low"},"extra_body":{"reasoning":{"effort":"high"}}"#,
        r#""extra_body":{"reasoning":{"effort":"high"}},"reasoning_effort":"low""#,
        r#""extra_body":{"thinking":{"type":"adaptive"}},"enable_thinking":false"#,
        r#""extra_body":{"reasoning":{"summary":"auto"}}"#,
        r#""thinking":{"type":"enabled","budget_tokens":1},"extra_body":{"thinking":{"type":"enabled","budget_tokens":true}}"#,
    ] {
        assert!(request(&o, "chat", bad).is_err(), "{bad}");
    }
    for bad in ["0", "-1", "262145", "1.0", "true", r#""1""#] {
        let fields = format!(r#""thinking":{{"type":"enabled","budget_tokens":{bad}}}"#);
        assert!(request(&o, "chat", &fields).is_err(), "{fields}");
    }
}

#[test]
fn nested_thinking_affects_the_prompt_count_but_its_budget_does_not() {
    let body = pyjson::loads(
        r#"{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2048,
        "extra_body":{"thinking":{"type":"enabled","budget_tokens":1024},"reasoning":{"effort":"low"}}}"#,
    )
    .unwrap();
    let o = options(FLASH, "", &[]);
    let count = crucible_server::anthropic::chat_body(&body).unwrap();
    let generation = messages_api::chat_body(&body).unwrap();
    for (raw, budget) in [(&count, None), (&generation, Some(1024))] {
        let r = validate_request(raw, "chat", &o).unwrap();
        assert!(r.enable_thinking);
        assert_eq!(r.reasoning_effort, "low");
        assert_eq!(r.thinking_budget, budget);
    }
}

#[test]
fn chat_null_options_preserve_defaults_and_the_other_token_limit() {
    use crucible_server::api::{MaxDefault, MAX_COUNT};
    let mut o = ValidateOptions::new("crucible");
    let parse = |fields: &str, opts: &ValidateOptions| {
        let json = format!(r#"{{"messages":[{{"role":"user","content":"Hi"}}],{fields}}}"#);
        validate_request(&pyjson::loads(&json).unwrap(), "chat", opts).map_err(|e| e.message)
    };
    let keys = ["n", "max_tokens", "max_completion_tokens", "stream", "parallel_tool_calls"];
    for (default, count, all) in [(MaxDefault::Count(73), 73, false), (MaxDefault::All, MAX_COUNT, true)] {
        o.defaults.max_tokens = default;
        for mask in 1..1 << keys.len() {
            let fields = keys
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, k)| format!(r#""{k}":null"#))
                .collect::<Vec<_>>()
                .join(",");
            let r = parse(&fields, &o).unwrap();
            assert_eq!((r.max_tokens, r.max_tokens_all), (count, all), "{fields}");
            assert!(!r.stream && r.parallel_tool_calls, "{fields}");
        }
        for fields in
            [r#""max_tokens":null,"max_completion_tokens":128"#, r#""max_completion_tokens":null,"max_tokens":128"#]
        {
            let r = parse(fields, &o).unwrap();
            assert_eq!((r.max_tokens, r.max_tokens_all), (128, false));
        }
    }
    assert!(parse(r#""max_tokens":1,"max_completion_tokens":1"#, &o).is_err());
}

#[test]
fn explicit_greedy_and_scoring_do_not_inherit_model_penalties() {
    for args in [&[][..], &["--temperature", "0"][..]] {
        let o = options(MOE, "", &[args, &["--default-thinking", "off"]].concat());
        for route in ["chat", "responses", "messages", "completion"] {
            let fields = if args.is_empty() { r#""temperature":0"# } else { r#""seed":0"# };
            let r = request(&o, route, fields).unwrap();
            assert_eq!((r.temperature, r.presence_penalty, r.repetition_penalty), (0.0, 0.0, 1.0));
            let sampled = request(&o, route, r#""temperature":0.6"#).unwrap();
            assert_eq!(profile(&sampled), (0.6, 0.8, 20, 0.0, 1.5, 0.0, 1.0));
        }
        let r = request(&o, "completion", r#""logprobs":true,"top_logprobs":3,"temperature":null"#).unwrap();
        assert_eq!((r.temperature, r.top_logprobs, r.presence_penalty), (0.0, 3, 0.0));
        assert!(request(&o, "completion", r#""logprobs":true,"temperature":0.2"#).is_err());
    }
    let o = options(FLASH, "", &["--temperature", "0", "--presence-penalty", "0.25"]);
    let r = request(&o, "chat", r#""repetition_penalty":1.1"#).unwrap();
    assert_eq!((r.temperature, r.presence_penalty, r.repetition_penalty), (0.0, 0.25, 1.1));
}
