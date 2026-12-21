//! The backend cases of server/tests/test_client_request_id.py, test_penalties.py (TestEnginePayload),
//! test_ablation.py (PayloadTests, BatchKeyTests, StateDiskKeyTests) and test_cache.py. Each test names its Python
//! test.
use super::backend::SubmitOptions;
use super::lines::{emit_turn, request_line};
use super::serial_tests::serial;
use super::testkit::*;
use crate::request::Request;
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn req(max_tokens: i64, spec: i64) -> Request {
    request_kind(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}, "spec": {spec}}}"#), "completion")
}

fn parsed(lines: &[String], kind: &str) -> Vec<Value> {
    let prefix = format!("{kind} ");
    lines.iter().filter_map(|l| l.strip_prefix(&prefix)).map(v).collect()
}

/// ids_of: (kind, client_request_id) of the lines of these kinds
fn ids_of(lines: &[String], wanted: &[&str]) -> Vec<(String, Option<String>)> {
    lines
        .iter()
        .filter_map(|l| l.split_once(' '))
        .filter(|(kind, _)| wanted.contains(kind))
        .map(|(kind, body)| {
            (kind.to_string(), v(body).get("client_request_id").and_then(Value::as_str).map(String::from))
        })
        .collect()
}

/// Wait for the done event; an error fails the test.
fn finish(job: &super::job::SchedJob) {
    loop {
        let event = job.events.get_timeout(20.0).expect("an event");
        match event.get("event").and_then(Value::as_str) {
            Some("done") => return,
            Some("error") => panic!("{event:?}"),
            _ => {}
        }
    }
}

// ---- test_client_request_id.py

const ID: &str = "0123456789abcdef0123456789abcdef";

fn with_id(id: &str) -> SubmitOptions {
    SubmitOptions { client_request_id: Some(Value::Str(id.into())), ..SubmitOptions::new() }
}

#[test]
fn test_a_job_writes_the_id_in_its_turn_line() {
    for batched in [false, true] {
        let (lines, _guard): (Vec<String>, Box<dyn std::any::Any>) = if batched {
            let mut options = fake_options(&[]);
            options.output_timeout = 30.0;
            let b = start(options);
            for options in [with_id(ID), with_id("not valid"), none()] {
                collect(&b.submit_job(&[1, 2, 3], &request(6), &options).expect("submit"));
            }
            (b.sink.lines(), Box::new(b))
        } else {
            let b = serial(32, &[]);
            for options in [with_id(ID), with_id("not valid"), none()] {
                collect(&b.submit_job(&[1, 2, 3], &request(6), &options).expect("submit"));
            }
            (b.sink_lines(), Box::new(b))
        };
        let turns = parsed(&lines, "crucible_turn");
        let ids: Vec<Option<&str>> = turns.iter().map(|t| t.get("client_request_id").and_then(Value::as_str)).collect();
        assert_eq!(ids, vec![Some(ID), None, None], "batch={batched}");
        let keys = |t: &Value| {
            t.as_dict().map(|d| d.keys().cloned().collect::<std::collections::BTreeSet<_>>()).unwrap_or_default()
        };
        let mut first = keys(&turns[0]);
        first.remove("client_request_id");
        assert!(turns[1..].iter().filter(|t| t.get("request_id").is_some()).all(|t| keys(t) == first));
    }
}

const LIVE: [(&str, &str); 2] = [("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_LIVE_DRAFTS", "1")];

#[test]
fn test_the_batch_worker_writes_the_id_in_prefill_and_decode_lines() {
    let mut options = fake_options(&LIVE);
    options.output_timeout = 30.0;
    let b = start(options);
    b.with_state(|s| s.decode_line_seconds = 0.0);
    collect(&b.submit_job(&[1, 2, 3, 4], &req(10, 7), &with_id(ID)).expect("submit"));
    collect(&b.submit_job(&[1, 2, 3, 4], &req(10, 7), &none()).expect("submit"));
    let seen = ids_of(&b.sink.lines(), &["crucible_prefill", "crucible_decode", "crucible_turn"]);
    let (first, second) = seen.split_at(seen.len() / 2);
    let kinds: std::collections::BTreeSet<&str> = first.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(kinds, ["crucible_decode", "crucible_prefill", "crucible_turn"].into());
    assert!(first.iter().all(|(_, id)| id.as_deref() == Some(ID)) && second.iter().all(|(_, id)| id.is_none()));
}

#[test]
fn test_a_closed_think_continuation_carries_the_id_on_both_jobs() {
    let mut options = fake_options(&[LIVE[0], LIVE[1], ("FAKE_CHECKPOINTS", "1"), ("FAKE_DELAY", ".002")]);
    options.output_timeout = 30.0;
    let b = start(options);
    b.with_state(|s| s.decode_line_seconds = 0.0);
    let cap = 5;
    let first_options = SubmitOptions { log_turn: false, think_cap: Some(cap), ..with_id(ID) };
    let first = b.submit_job(&[1, 2, 3, 4], &req(40, 7), &first_options).expect("submit");
    let mut seen = 0;
    while seen < cap {
        let event = first.events.get_timeout(3.0).expect("an event");
        seen += i64::from(event.get("event").and_then(Value::as_str) == Some("token"));
    }
    first.with_turn(|t| {
        t.insert("closed_count".into(), Value::Int(cap + 3));
    });
    let cont = b
        .continue_with(&first, &[1, 2, 3, 4, 5, 6], &req(6, 7), &SubmitOptions { log_turn: false, ..with_id(ID) })
        .expect("continue");
    let (_, cont_event) = collect_done(&cont);
    let cont_turn = cont.with_turn(|t| t.clone());
    let cont_event: Dict = cont_event.as_dict().cloned().expect("a dict");
    let mut lines = b.sink.lines();
    first.with_turn(|turn| {
        let counts = d(r#"{"prompt_tokens": 4, "completion_tokens": 20, "finish_reason": "stop"}"#);
        let text = request_line(
            turn,
            &counts,
            Some(&ThinkCap { tokens: cap, by: "answer_room" }),
            Some(&cont_turn),
            Some(&cont_event),
        );
        emit_turn(&text, turn, &mut |line| lines.push(line.to_string()));
    });
    let written = ids_of(&lines, &["crucible_prefill", "crucible_decode", "crucible_turn"]);
    let kinds: std::collections::BTreeSet<&str> = written.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(kinds, ["crucible_decode", "crucible_prefill", "crucible_turn"].into());
    assert!(written.iter().all(|(_, id)| id.as_deref() == Some(ID)), "{written:?}");
    assert!(parsed(&lines, "crucible_prefill").iter().any(|l| l.get("turn_request_id").is_some()));
}

// ---- test_penalties.py TestEnginePayload (the serial EngineBackend on fake_engine.py, context 32)

const FIELDS: [&str; 3] = ["presence_penalty", "frequency_penalty", "repetition_penalty"];

fn penalty_request(extra: &str) -> Request {
    request_kind(&format!(r#"{{"prompt": "x", "max_tokens": 8, "seed": 7{extra}}}"#), "completion")
}

fn served_payload(b: &super::serial_tests::Serial, ids: &[i64], request: &Request) -> Dict {
    let job = b.submit_job(ids, request, &none()).expect("submit");
    finish(&job);
    job.payload.clone()
}

#[test]
fn test_neutral_payload_is_unchanged() {
    let b = serial(32, &[]);
    let plain = served_payload(&b, &[1], &penalty_request(""));
    assert!(FIELDS.iter().all(|f| !plain.contains_key(*f)) && !plain.contains_key("penalty_prompt"));
    let neutral = served_payload(
        &b,
        &[1],
        &penalty_request(r#", "presence_penalty": 0, "frequency_penalty": null, "repetition_penalty": 1"#),
    );
    assert!(crucible_chat::value::py_eq(&Value::Dict(neutral), &Value::Dict(plain)));
}

#[test]
fn test_penalties_reach_the_engine() {
    let b = serial(32, &[]);
    let payload = served_payload(&b, &[1], &penalty_request(r#", "presence_penalty": 0.5, "repetition_penalty": 1.1"#));
    assert!(same(payload.get("presence_penalty"), "0.5") && same(payload.get("repetition_penalty"), "1.1"));
    assert!(!payload.contains_key("frequency_penalty") && !payload.contains_key("penalty_prompt"));
    let payload = served_payload(&b, &[1], &penalty_request(r#", "frequency_penalty": -1"#));
    assert!(same(payload.get("frequency_penalty"), "-1.0"));
}

#[test]
fn test_a_continuation_names_its_prompt_length() {
    // A server continuation job prefills the earlier output again: the engine counts the IDs after the client's
    // prompt as output, as one job would have counted them.
    let b = serial(32, &[]);
    let mut request = penalty_request(r#", "repetition_penalty": 1.1"#);
    request.max_tokens = 4;
    request.penalty_prompt = Some(1);
    assert!(same(served_payload(&b, &[1, 5, 6], &request).get("penalty_prompt"), "1"));
    let mut plain = penalty_request("");
    plain.max_tokens = 4;
    plain.penalty_prompt = Some(1);
    assert!(!served_payload(&b, &[1, 5, 6], &plain).contains_key("penalty_prompt"));
}

#[test]
fn triggered_suffix_wire() {
    let b = serial(32, &[]);
    b.shared.config_mut().constraint_ready = true;
    let request = request_kind(
        r#"{"messages":[{"role":"user","content":"Review"}],"max_tokens":16,"enable_thinking":true,
            "response_format":{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}}"#,
        "chat",
    );
    let payload = served_payload(&b, &[1], &request);
    let wire = payload.get("constraint").unwrap();
    assert!(same(wire.get("kind"), r#""structural_tag""#));
    assert!(same(wire.get("reasoning"), "1") && same(wire.get("require_answer"), "1"));
    assert_eq!(
        wire.get("spec").unwrap().as_str().unwrap(),
        concat!(
            r#"{"type":"structural_tag","format":{"type":"sequence","elements":["#,
            r#"{"type":"any_text","excludes":["VERDICT: "]},{"type":"const_string","value":"VERDICT: "},"#,
            r#"{"type":"or","elements":[{"type":"const_string","value":"PASS"},{"type":"const_string","value":"FAIL"}]}]}}"#,
        )
    );
}

#[test]
fn test_penalties_and_a_constraint_reach_the_engine_together() {
    // The Rust api does not take response_format yet: the test sets the constraint that structured.py makes for it.
    let b = serial(32, &[]);
    b.shared.config_mut().constraint_ready = true;
    let body = |extra: &str| {
        let mut request = request_kind(
            &format!(
                r#"{{"messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 8, "seed": 7, "enable_thinking": false{extra}}}"#
            ),
            "chat",
        );
        request.constraint = Some(v(r#"{"kind": "json_object", "spec": ""}"#));
        request
    };
    let mut request = body(r#", "presence_penalty": 0.5, "repetition_penalty": 1.1"#);
    request.penalty_prompt = Some(1);
    let from = SubmitOptions { constraint_from: Some(Value::Int(1)), ..SubmitOptions::new() };
    let job = b.submit_job(&[1, 5, 6], &request, &from).expect("submit");
    job.cancel_job();
    let p = &job.payload;
    assert!(same(p.get("constraint"), r#"{"kind": "json_object", "spec": "", "reasoning": 0}"#));
    assert!(same(p.get("constraint_from"), "1") && same(p.get("penalty_prompt"), "1"));
    assert!(same(p.get("presence_penalty"), "0.5") && same(p.get("repetition_penalty"), "1.1"));
    let neutral = b.submit_job(&[1, 5, 6], &body(""), &from).expect("submit");
    neutral.cancel_job();
    assert!(FIELDS.iter().chain(&["penalty_prompt"]).all(|f| !neutral.payload.contains_key(*f)));
    assert!(neutral.payload.contains_key("constraint"));
}

// ---- test_cache.py PrefixRenderTests.test_shared_prefix_reaches_the_payload_only_when_known

#[test]
fn test_shared_prefix_reaches_the_payload_only_when_known() {
    let b = serial(64, &[("FAKE_CONTEXT", "64")]);
    let request = request_kind(r#"{"prompt": [1, 2, 3], "max_tokens": 1, "spec": 0}"#, "completion");
    let cache = |shared: Option<i64>| SubmitOptions {
        cache_prefix_tokens: Some(Value::Int(2)),
        shared_prefix_tokens: shared.map(Value::Int),
        ..SubmitOptions::new()
    };
    let job = b.submit_job(&[1, 2, 3], &request, &cache(None)).expect("submit");
    assert!(!job.payload.contains_key("shared_prefix_tokens"));
    let job = b.submit_job(&[1, 2, 3], &request, &cache(Some(1))).expect("submit");
    assert!(same(job.payload.get("shared_prefix_tokens"), "1"));
}

// ---- test_ablation.py

/// PayloadTests: the serial engine with FAKE_REQUEST_LOG; the last logged request.
fn ablation_payload(ablate: bool) -> Value {
    let scratch = Scratch::new();
    let log = scratch.file("requests.jsonl");
    let b = serial(32, &[("FAKE_REQUEST_LOG", log.as_str()), ("FAKE_DELAY", "0"), ("FAKE_ABLATE_REQUEST", "1")]);
    let mut request = request_kind(r#"{"prompt": "x", "max_tokens": 4, "seed": 1, "spec": 0}"#, "completion");
    request.ablate = ablate; // validate_request(crucible_ablate=True, ablated_names=..., ablate_available=True)
    finish(&b.submit_job(&[1], &request, &none()).expect("submit"));
    v(scratch.read("requests.jsonl").lines().last().expect("a logged request"))
}

const GOLDEN: &str = r#"{"ids": [1], "max_tokens": 4, "spec": 0, "stop_ids": [248046, 248044], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1, "cache_control": "auto", "cache_prefix_tokens": 0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096}"#;

#[test]
fn test_the_stock_payload_is_the_golden_key() {
    assert!(same(Some(&ablation_payload(false)), GOLDEN));
}

#[test]
fn test_the_ablated_payload_adds_only_the_mode() {
    let mut golden = d(GOLDEN);
    golden.insert("ablate".into(), Value::Int(1));
    assert!(crucible_chat::value::py_eq(&ablation_payload(true), &Value::Dict(golden)));
}

#[test]
fn test_the_stock_payload_has_no_mode_or_tenant_key() {
    let payload = ablation_payload(false);
    assert!(payload.get("ablate").is_none() && payload.get("tenant").is_none());
}

/// BatchFixture: the batch fake engine with its command log; the requests of one op.
struct Fixture {
    scratch: Scratch,
}

impl Fixture {
    fn start(&self, env: &[(&str, &str)], state_disk: bool) -> Started {
        let log = self.scratch.file("commands.jsonl");
        let mut all = vec![
            ("FAKE_DELAY", "0"),
            ("FAKE_COMMAND_LOG", log.as_str()),
            ("FAKE_ABLATE_REQUEST", "1"),
            ("FAKE_SLOT_CONTEXTS", "40000,40000"),
        ];
        all.extend_from_slice(env);
        let mut options = fake_options(&all);
        options.context = 40000;
        options.streams = 2;
        options.output_timeout = 30.0;
        if state_disk {
            options.conversation_cache_mib = 64;
            options.session_replay = true;
            options.state_dir = Some(self.scratch.file("states"));
        }
        start(options)
    }

    fn run_job(&self, b: &Started, ids: &[i64], ablate: bool) {
        let mut request = req(4, 0);
        request.ablate = ablate;
        finish(&b.submit_job(ids, &request, &none()).expect("submit"));
    }

    fn requests(&self, op: &str) -> Vec<Value> {
        self.scratch
            .read("commands.jsonl")
            .lines()
            .map(v)
            .filter(|l| l.get("op").and_then(Value::as_str) == Some(op))
            .filter_map(|l| l.get("request").cloned())
            .collect()
    }
}

#[test]
fn test_the_open_carries_the_mode() {
    let f = Fixture { scratch: Scratch::new() };
    let b = f.start(&[], false);
    f.run_job(&b, &[1, 2, 3], true);
    let opens = f.requests("open");
    assert_eq!(opens.len(), 1);
    assert!(same(opens[0].get("ablate"), "1"));
}

#[test]
fn test_a_stock_open_carries_no_mode_key() {
    let f = Fixture { scratch: Scratch::new() };
    let b = f.start(&[], false);
    f.run_job(&b, &[1, 2, 3], false);
    assert!(f.requests("open")[0].get("ablate").is_none());
}

#[test]
fn test_a_think_cap_continuation_carries_the_mode() {
    // The Python test runs the HTTP close_thinking path; the backend part: a continuation job of an ablated turn
    // opens with the mode too.
    let f = Fixture { scratch: Scratch::new() };
    let b = f.start(&[("FAKE_CHECKPOINTS", "1")], false);
    let mut request = req(40, 0);
    request.ablate = true;
    let first = b
        .submit_job(&[1, 2, 3], &request, &SubmitOptions { log_turn: false, think_cap: Some(3), ..none() })
        .expect("submit");
    assert!(first.events.get_timeout(3.0).is_some());
    let mut follow = req(4, 0);
    follow.ablate = true;
    finish(&b.continue_with(&first, &[1, 2, 3, 4, 5], &follow, &none()).expect("continue"));
    let opens = f.requests("open");
    assert!(opens.len() >= 2);
    assert!(opens.iter().all(|o| same(o.get("ablate"), "1")), "{opens:?}");
}

fn long_ids() -> Vec<i64> {
    (1000..21000).collect()
}

#[test]
fn phase_fields_reach_both_stage_and_open_for_a_compact_prompt() {
    let f = Fixture { scratch: Scratch::new() };
    let disk = f.scratch.file("disk.json");
    let b = f.start(&[("FAKE_STATE_DISK", "1"), ("FAKE_DISK_FILE", disk.as_str()), ("FAKE_STAGE_READS", "1")], true);
    {
        let mut config = b.shared.config_mut();
        config.output_sampling_ready = true;
        config.tool_sampling_ready = true;
        config.think_moe_top_k_max = 32;
    }
    let request = request_kind(
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"spec":0,"enable_thinking":true,
        "output_sampling":{"temperature":0.6},"tool_sampling":{"top_k":4},"think_moe_top_k":16,"think_moe_alpha_norm":true}"#,
        "chat",
    );
    let job = b.submit_job(&long_ids(), &request, &none()).expect("submit");
    finish(&job);
    assert!(!job.payload.prompt.as_ref().unwrap().is_expanded());
    let opens = f.requests("open");
    assert_eq!(opens.len(), 1);
    let stages = f.requests("stage");
    assert!(!stages.is_empty());
    assert!(stages.iter().all(|stage| crucible_chat::value::py_eq(stage, &opens[0])));
    assert!(same(opens[0].get("think_moe_top_k"), "16"));
    assert!(same(opens[0].get("think_moe_alpha_norm"), "1"));
    assert!(same(opens[0].get("in_thinking"), "1"));
    assert!(same(opens[0].get("tool_sampling").unwrap().get("temperature"), "0.6"));
}

#[test]
fn test_the_stage_carries_the_mode() {
    let f = Fixture { scratch: Scratch::new() };
    let disk = f.scratch.file("disk.json");
    let b = f.start(&[("FAKE_STATE_DISK", "1"), ("FAKE_DISK_FILE", disk.as_str()), ("FAKE_STAGE_READS", "1")], true);
    f.run_job(&b, &long_ids(), true);
    let stages = f.requests("stage");
    assert!(!stages.is_empty());
    assert!(stages.iter().all(|s| same(s.get("ablate"), "1")));
}

#[test]
fn test_a_stock_stage_carries_no_mode_key() {
    let f = Fixture { scratch: Scratch::new() };
    let disk = f.scratch.file("disk.json");
    let b = f.start(&[("FAKE_STATE_DISK", "1"), ("FAKE_DISK_FILE", disk.as_str()), ("FAKE_STAGE_READS", "1")], true);
    f.run_job(&b, &long_ids(), false);
    let stages = f.requests("stage");
    assert!(!stages.is_empty() && stages[0].get("ablate").is_none());
}

// ---- test_lookup_default.py PayloadTest (the serial EngineBackend on fake_engine.py, context 32)

fn lookup_payload(lookup: Option<i64>, body: &str) -> Dict {
    let b = super::serial_tests::serial_with(32, &[], |o| {
        if let Some(depth) = lookup {
            o.lookup = depth;
        }
    });
    let request = request_kind(body, "completion");
    let job = b.submit_job(&[1], &request, &none()).expect("submit");
    while !matches!(
        job.events.get_timeout(5.0).as_ref().and_then(|e| e.get("event")).and_then(Value::as_str),
        Some("done" | "error")
    ) {}
    job.payload.clone()
}

const LOOKUP_BODY: &str = r#"{"prompt": "x", "max_tokens": 8}"#;

#[test]
fn test_speculative_requests_carry_lookup() {
    assert_eq!(super::backend::LOOKUP_MIN, 8);
    let payload = lookup_payload(Some(7), LOOKUP_BODY);
    assert!(same(payload.get("lookup"), "7") && same(payload.get("lookup_min"), "8"));
}

#[test]
fn test_plain_requests_and_the_off_switch_keep_the_old_payload() {
    for (lookup, body) in [
        (7, r#"{"prompt": "x", "max_tokens": 8, "spec": 0}"#),
        (7, r#"{"prompt": "x", "max_tokens": 1}"#),
        (0, LOOKUP_BODY),
    ] {
        let payload = lookup_payload(Some(lookup), body);
        assert!(!payload.contains_key("lookup") && !payload.contains_key("lookup_min"), "{lookup} {body}");
    }
}

#[test]
fn test_library_default_is_the_serve_default() {
    // Bench, soak and gate tools build backends directly; they must measure what production runs.
    let payload = lookup_payload(None, LOOKUP_BODY);
    assert!(same(payload.get("lookup"), "7") && same(payload.get("lookup_min"), "8"));
    assert_eq!(super::batch_backend::BatchOptions::default().lookup, 7);
}

#[test]
fn test_invalid_depth_is_refused() {
    // True and 1.5 are not applicable (the depth is an i64); the range check remains.
    for value in [-1, 8] {
        assert!(matches!(super::backend::check_lookup(value), Err(super::error::SchedError::Value(_))));
    }
}
