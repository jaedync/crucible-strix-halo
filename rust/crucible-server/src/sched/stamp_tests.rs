//! The backend cases of server/tests/test_yarn_host.py (RopeCounterLineTest), test_yarn_request_mode.py,
//! test_turn_log.py (TurnLogTest), test_turn_fields_wide.py, test_admission_exit.py and test_structured_messages.py.
//! Each test names its Python test.
use super::backend::{validate_ready_base, EngineConfig, Shared, SubmitOptions};
use super::engine_messages::KNOWN;
use super::error::SchedError;
use super::job::{JobParts, SchedJob};
use super::lines::{int_of, CaptureSink};
use super::serial::serial_submit;
use super::testkit::*;
use crucible_chat::{Dict, Value};
use std::sync::Arc;

/// A Shared state with a capture sink and the system clock (no worker runs the jobs).
fn shared(config: EngineConfig) -> (Shared, Arc<CaptureSink>) {
    let sink = Arc::new(CaptureSink::default());
    (Shared::new(config, Arc::new(super::clock::SystemClock), sink.clone()), sink)
}

/// MagicMock job with this turn
fn job_with_turn(turn: &str) -> Arc<SchedJob> {
    let mut parts = JobParts::new(d(r#"{"ids": [1, 2, 3], "max_tokens": 8}"#), 0.0);
    parts.turn = d(turn);
    SchedJob::from_parts(parts)
}

fn rope_lines(sink: &CaptureSink) -> Vec<String> {
    sink.lines().into_iter().filter(|l| l.starts_with("crucible_rope ")).collect()
}

// ---- test_yarn_host.py RopeCounterLineTest (the backend cases; the counters are global in Rust, so the tests check
// the event of each line and not the running counts)

#[test]
fn test_the_backend_gives_the_turn_its_rope_mode() {
    let (shared, sink) = shared(EngineConfig::default());
    let job = job_with_turn(
        r#"{"request_id": 6, "rope_mode": "plain", "enabled": false, "log": false, "t_first_token": null, "t_submit": 0.0}"#,
    );
    shared.stamp(
        &job,
        v(r#"{"event": "done", "finish_reason": "stop", "completion_tokens": 40, "prompt_tokens": 230000}"#),
    );
    let lines = rope_lines(&sink);
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains(r#""event": "plain_reply""#));
    // submit gives the turn its mode (the Python test reads backend.py for job.turn["rope_mode"] = request.rope_mode).
    let (shared, _) = shared_with(EngineConfig { context: 32, ..Default::default() });
    let mut request = request(4);
    request.rope_mode = Some("plain".into());
    let job = serial_submit(&shared, &[1], &request, &SubmitOptions::new()).expect("submit");
    assert_eq!(job.turn_get("rope_mode").as_ref().and_then(Value::as_str), Some("plain"));
}

fn shared_with(config: EngineConfig) -> (Shared, Arc<CaptureSink>) {
    shared(config)
}

#[test]
fn test_the_backend_writes_the_lines() {
    let (shared, sink) = shared(EngineConfig::default());
    let job = job_with_turn(
        r#"{"request_id": 5, "rope_cap": 10, "enabled": false, "log": false, "t_first_token": null, "t_submit": 0.0}"#,
    );
    shared
        .stamp(&job, v(r#"{"event": "done", "finish_reason": "length", "completion_tokens": 10, "prompt_tokens": 1}"#));
    let lines = rope_lines(&sink);
    assert_eq!(lines.len(), 1);
    assert!(lines[0].contains(r#""event": "cut""#));
}

#[test]
fn test_submit_marks_the_turn_and_writes_no_line() {
    let (shared, sink) = shared(EngineConfig {
        context: 524288,
        bounds_think_cap: false,
        event_capacity: 8,
        engine_id: Some("e".into()),
        ..Default::default()
    });
    let mut request = request_kind(r#"{"prompt": "x", "max_tokens": 41}"#, "completion");
    request.rope_clamped_from = 256;
    let job = serial_submit(&shared, &vec![1; 262104], &request, &SubmitOptions::new()).expect("submit");
    assert!(same(job.turn_get("rope_clamp").as_ref(), "[262104, 256, 41]"));
    assert!(same(job.turn_get("rope_cap").as_ref(), "41"));
    assert!(rope_lines(&sink).is_empty());
}

#[test]
fn test_a_plain_process_writes_no_rope_line() {
    let (shared, sink) = shared(EngineConfig::default());
    let job =
        job_with_turn(r#"{"request_id": 5, "enabled": false, "log": false, "t_first_token": null, "t_submit": 0.0}"#);
    shared
        .stamp(&job, v(r#"{"event": "done", "finish_reason": "length", "completion_tokens": 10, "prompt_tokens": 1}"#));
    assert!(rope_lines(&sink).is_empty());
}

// ---- test_yarn_request_mode.py (the backend cases: the payload of a request whose mode the server decided)

const NATIVE: i64 = crate::rope::ROPE_NATIVE_POSITIONS;

/// engine_mode: the payload word when present, else the job's fed positions with the auto:2 gate.
fn engine_mode(payload: &Dict) -> String {
    if let Some(mode) = payload.get("rope").and_then(Value::as_str) {
        return mode.into();
    }
    let fed = fed(payload);
    if fed <= NATIVE { "plain" } else { "yarn2" }.into()
}

fn fed(payload: &Dict) -> i64 {
    let ids = payload.get("ids").and_then(Value::as_list).map_or(0, |l| l.len() as i64);
    ids + int_of(payload.get("max_tokens")).unwrap_or(0) - 1
}

/// backend(serial, context): a real submit that builds the real payloads; no worker runs the jobs.
fn mode_backend(serial: bool, context: i64) -> Shared {
    shared(EngineConfig {
        context,
        bounds_think_cap: serial,
        event_capacity: 8,
        engine_line_bytes: Some(1 << 30),
        engine_id: Some("e".into()),
        ..Default::default()
    })
    .0
}

fn completion(max_tokens: i64, mode: Option<&str>) -> crate::request::Request {
    let mut request = request_kind(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}}}"#), "completion");
    request.rope_mode = mode.map(String::from); // Service.fit decides the mode (the HTTP part)
    request
}

/// think_budget.think_cap(max_tokens).tokens (no budget, the default answer room)
fn cap_of(max_tokens: i64) -> i64 {
    crucible_chat::thinking::think_cap(max_tokens, None, None).expect("a cap").tokens
}

#[test]
fn test_m1_a_serial_bounded_first_job_keeps_the_server_mode() {
    // prompt 232,000 + max_tokens 32,768 is YaRN, but the first job feeds fewer positions at the think cap.
    let b = mode_backend(true, 524288);
    let (p, m) = (232000, 32768);
    let cap = cap_of(m);
    let options = SubmitOptions { think_cap: Some(cap), ..SubmitOptions::new() };
    let job = serial_submit(&b, &vec![1; p], &completion(m, Some("yarn2")), &options).expect("submit");
    assert!(fed(&job.payload) < NATIVE); // the bounded count
    assert_eq!(engine_mode(&job.payload), "yarn2");
}

#[test]
fn test_a_plain_request_sends_plain() {
    let b = mode_backend(true, 524288);
    let job =
        serial_submit(&b, &vec![1; 100000], &completion(200000, Some("plain")), &SubmitOptions::new()).expect("submit");
    assert!(same(job.payload.get("rope"), r#""plain""#));
}

#[test]
fn test_a_default_server_sends_no_mode_key() {
    let b = mode_backend(true, 262144);
    // Service(clamp_max_tokens=True).fit clamps max_tokens 200000 to the room of a 100000-token prompt (the HTTP part).
    let request = completion(NATIVE - 100000 + 1, None);
    let options = SubmitOptions { think_cap: Some(cap_of(request.max_tokens)), ..SubmitOptions::new() };
    let job = serial_submit(&b, &vec![1; 100000], &request, &options).expect("submit");
    assert!(!job.payload.contains_key("rope"));
}

// ---- test_turn_log.py TurnLogTest (Shared::stamp is EngineBackend._stamp)

fn run_turn(enabled: bool) -> (Value, Value, Vec<Value>) {
    let (shared, sink) = shared(EngineConfig::default());
    let job = job_with_turn(r#"{}"#);
    job.with_turn(|turn| {
        *turn = super::lines::new_turn_at(Value::Null, 100.0);
        turn.insert("enabled".into(), Value::Bool(enabled));
        turn.insert("request_id".into(), Value::Int(7));
        turn.insert("t_admit".into(), Value::Float(100.01));
        turn.insert("t_first_gpu".into(), Value::Float(100.01));
    });
    let token = shared.stamp(&job, v(r#"{"event": "token", "id": 5}"#));
    let done = shared.stamp(
        &job,
        v(r#"{"event": "done", "prompt_tokens": 3, "completion_tokens": 1, "finish_reason": "stop", "cached_tokens": 0, "prefill_seconds": 0.002}"#),
    );
    (token, done, sink.bodies("crucible_turn"))
}

#[test]
fn a_completion_sink_can_read_the_final_turn() {
    struct Inspect(Arc<SchedJob>, std::sync::atomic::AtomicBool);
    impl super::lines::LineSink for Inspect {
        fn emit(&self, _: &str) {
            let turn = self.0.turn.try_lock().expect("sink called under turn lock");
            assert!(turn.contains_key("t_done"));
            self.1.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let job = job_with_turn("{}");
    let sink = Arc::new(Inspect(job.clone(), Default::default()));
    let state = Shared::new(EngineConfig::default(), Arc::new(super::clock::SystemClock), sink.clone());
    state.stamp(&job, v(r#"{"event":"done","finish_reason":"stop","completion_tokens":1,"prompt_tokens":3}"#));
    assert!(sink.1.load(std::sync::atomic::Ordering::Relaxed));
}

#[test]
fn test_line_without_opt_in_and_unchanged_events() {
    let (token, done, lines) = run_turn(false);
    assert!(same(Some(&token), r#"{"event": "token", "id": 5}"#));
    assert!(done.get("crucible_metrics").is_none());
    assert_eq!(lines.len(), 1);
    let line = &lines[0];
    assert!(same(line.get("request_id"), "7"));
    assert!(
        same(line.get("prompt_tokens"), "3")
            && same(line.get("cached_tokens"), "0")
            && same(line.get("completion_tokens"), "1")
    );
    assert!(same(line.get("finish"), r#""stop""#) && same(line.get("session_label"), r#""miss""#));
    assert!(num(line.get("ttft_s")).is_some_and(|t| t >= 0.0) && num(line.get("decode_s")).is_some_and(|t| t >= 0.0));
    assert!(same(line.get("prefill_s"), "0.002"));
}

#[test]
fn test_opt_in_keeps_response_metrics() {
    let (token, done, lines) = run_turn(true);
    assert!(token.get("crucible_t").is_some());
    assert!(same(done.get("crucible_metrics").and_then(|m| m.get("request_id")), "7"));
    assert_eq!(lines.len(), 1);
}

// ---- test_turn_fields_wide.py

#[test]
fn test_a_served_turn_names_its_max_tokens_and_whether_it_samples() {
    let mut options = fake_options(&[("FAKE_SLOT_CONTEXTS", "128,128")]);
    options.output_timeout = 30.0;
    let b = start(options);
    let req = |body: &str| request_kind(body, "completion");
    let none = SubmitOptions::new();
    collect(&b.submit_job(&[1, 2, 3], &req(r#"{"prompt": "x", "max_tokens": 9, "spec": 7}"#), &none).expect("submit"));
    collect(
        &b.submit_job(
            &[4, 5, 6],
            &req(r#"{"prompt": "x", "max_tokens": 7, "spec": 7, "temperature": 0.6, "seed": 3}"#),
            &none,
        )
        .expect("submit"),
    );
    let turns = b.sink.bodies("crucible_turn");
    assert_eq!(turns.len(), 2);
    assert!(same(turns[0].get("max_tokens"), "9") && same(turns[0].get("sampled"), "0"));
    assert!(same(turns[1].get("max_tokens"), "7") && same(turns[1].get("sampled"), "1"));
}

// ---- test_admission_exit.py (the backend case; the exit code 4 is the CLI's)

#[test]
fn test_admission_event_is_a_typed_start_error() {
    let mut config = EngineConfig { context: 128, ..Default::default() };
    let ready = v(r#"{"event": "admission_refused", "error": "batch memory does not fit: test"}"#);
    assert!(
        matches!(validate_ready_base(&mut config, &ready), Err(SchedError::AdmissionRefused(t)) if t.contains("batch memory does not fit"))
    );
}

// ---- test_allowed_hosts.py EngineLaunchTest: both backends build the engine environment with engine_environment
// (batch_backend.rs and serial.rs), so the tests check its result and start each backend with the variable set.

const ALLOWED_HOSTS_ENV: &str = "CRUCIBLE_ALLOWED_HOSTS";

fn launched_environment(extra: &[(&str, &str)]) -> super::backend::Environ {
    let mut environ: super::backend::Environ =
        [(ALLOWED_HOSTS_ENV, "localhost"), ("FAKE_CONTEXT", "64"), ("FAKE_SLOT_CONTEXTS", "64")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
    environ.extend(extra.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    super::backend::engine_environment(&environ, None).0
}

#[test]
fn test_the_serial_engine_does_not_inherit_the_variable_when_it_is_the_only_one() {
    assert!(!launched_environment(&[]).contains_key(ALLOWED_HOSTS_ENV));
    let b = super::serial_tests::serial(64, &[(ALLOWED_HOSTS_ENV, "localhost"), ("FAKE_CONTEXT", "64")]);
    assert_eq!(collect(&b.submit_job(&[1], &request(2), &SubmitOptions::new()).expect("submit")), vec![2, 3]);
}

#[test]
fn test_the_batch_engine_does_not_inherit_the_variable_when_it_is_the_only_one() {
    assert!(!launched_environment(&[]).contains_key(ALLOWED_HOSTS_ENV));
    let mut options = fake_options(&[(ALLOWED_HOSTS_ENV, "localhost"), ("FAKE_SLOT_CONTEXTS", "64")]);
    options.context = 64;
    options.streams = 1;
    let b = start(options);
    assert_eq!(collect(&b.submit_job(&[1], &request(2), &SubmitOptions::new()).expect("submit")), vec![2, 3]);
}

#[test]
fn test_other_variables_still_reach_the_engine() {
    let seen = launched_environment(&[("CRUCIBLE_STATE_CACHE", "1"), ("UNRELATED", "x")]);
    assert_eq!(
        (seen.get("CRUCIBLE_STATE_CACHE").map(String::as_str), seen.get("UNRELATED").map(String::as_str)),
        (Some("1"), Some("x"))
    );
}

// ---- test_structured_messages.py

/// engine_texts: "constraint_[a-z]+: [^"\\]*" in the engine sources
fn engine_texts() -> std::collections::BTreeSet<String> {
    let root = repo();
    let mut texts = std::collections::BTreeSet::new();
    for name in [
        "engine/runtime/constraint_helper.h",
        "engine/runtime/constraint_xgr.cc",
        "engine/serve/batch_session_validate.h",
        "engine/serve/serve.h",
    ] {
        let text = std::fs::read_to_string(root.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut from = 0;
        while let Some(i) = text[from..].find("\"constraint_") {
            let at = from + i + 1;
            from = at;
            let rest = &text[at..];
            let Some(end) = rest.find(['"', '\\']) else { break };
            if rest.as_bytes()[end] != b'"' {
                continue;
            }
            let body = &rest[..end];
            let word_end =
                "constraint_".len() + body["constraint_".len()..].find(|c: char| !c.is_ascii_lowercase()).unwrap_or(0);
            if word_end > "constraint_".len() && body[word_end..].starts_with(": ") {
                texts.insert(body.to_string());
            }
        }
    }
    texts
}

#[test]
fn test_the_scan_finds_the_helper_texts() {
    let texts = engine_texts();
    assert!(texts.contains("constraint_busy: the grammar compile queue is full (kCompileQueue = 8)"));
    assert!(texts.contains("constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB"));
    assert!(texts.len() >= 25);
}

#[test]
fn test_every_engine_constraint_text_is_known() {
    let missing: Vec<String> =
        engine_texts().into_iter().filter(|t| KNOWN.binary_search(&t.as_str()).is_err()).collect();
    assert_eq!(missing, Vec::<String>::new());
}
