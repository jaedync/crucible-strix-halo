//! Backend parts of other Python test files: test_dead_end_server.py (the backend cases), test_engine_line.py (the
//! backend cases), test_turn_fields.py (the backend and _count_rounds cases), test_session_replay.py
//! (test_batch_flag) and test_structured.py PayloadTests. Each test names its Python test.
use super::backend::{dumps_line, validate_ready_base, EngineConfig, SubmitOptions, ENGINE_LINE_BYTES};
use super::batch_backend::{plan, BatchOptions};
use super::constraint::DEAD_END;
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::int_of;
use super::serial_tests::serial;
use super::testkit::*;
use crate::request::Request;
use crucible_chat::Value;
use indexmap::IndexMap;
use std::sync::Arc;

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn range(a: i64, b: i64) -> Vec<i64> {
    (a..b).collect()
}

/// request(max_tokens, spec) of test_dead_end_server.py and test_backend_paths.py
fn req(max_tokens: i64, spec: i64) -> Request {
    request_kind(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}, "spec": {spec}}}"#), "completion")
}

fn str_of<'a>(event: &'a Value, key: &str) -> Option<&'a str> {
    event.get(key).and_then(Value::as_str)
}

// ---- test_dead_end_server.py DeadEndBackendTest and DeadEndProtocolTest

fn dead_end_backend(after: i64, op: &str, extra: &[(&str, &str)], change: impl FnOnce(&mut BatchOptions)) -> Started {
    let after = after.to_string();
    let mut env = vec![
        ("FAKE_DEAD_END", "7"),
        ("FAKE_DEAD_END_AFTER", after.as_str()),
        ("FAKE_DEAD_END_OP", op),
        ("FAKE_PREFILL_ROWS", "16"),
    ];
    env.extend_from_slice(extra);
    let mut options = fake_options(&env);
    change(&mut options);
    start(options)
}

/// drain: the token IDs of a job and its last event (done or error).
fn drain(job: &SchedJob) -> (Vec<i64>, Value) {
    let mut ids = vec![];
    loop {
        let Some(event) = job.events.get_timeout(5.0) else { panic!("no event within 5 s after {ids:?}") };
        if str_of(&event, "event") != Some("token") {
            return (ids, event);
        }
        ids.push(int_of(event.get("id")).unwrap_or(-1));
    }
}

fn check_dead(job: &SchedJob, ids: &[i64]) {
    let (got, last) = drain(job);
    assert_eq!(got, ids);
    assert_eq!(
        (str_of(&last, "event"), str_of(&last, "error"), int_of(last.get("status"))),
        (Some("error"), Some(DEAD_END), Some(503)),
        "{last:?}"
    );
}

fn check_peer(job: &SchedJob, ids: &[i64]) {
    let (got, last) = drain(job);
    assert_eq!((got, str_of(&last, "event")), (ids.to_vec(), Some("done")));
}

/// check_alive: not fatal, no lease left, every slot free, and a new request is served.
fn check_alive(b: &Started) {
    assert!(b.fatal_text().is_none());
    check_peer(&b.submit_job(&[20], &req(3, 0), &none()).expect("submit"), &[21, 22, 23]);
    b.with_state(|s| {
        assert!(s.active.is_empty());
        let (mut free, mut expected) = (s.free_contexts.clone(), s.expected_contexts.clone());
        free.sort();
        expected.sort();
        assert_eq!(free, expected);
    });
}

/// last_command: the op and the request count of the last command (or decode pass) that held the job's request.
fn last_command(b: &Started, job: &SchedJob) -> (String, usize) {
    let id = job.turn_get("request_id").expect("request_id");
    let entries = b.shared.trace.since(0.0);
    let last = entries
        .iter()
        .rfind(|e| e.request_ids.iter().any(|r| crucible_chat::value::py_eq(r, &id)))
        .expect("a command with the request");
    (last.op.clone(), last.request_ids.len())
}

#[test]
fn test_a_plain_step_with_a_peer() {
    let b = dead_end_backend(2, "step", &[], freeze_clock);
    b.with_state(|s| {
        s.packed_op = "step".into();
        s.pack_enter = 1; // every decoder in one step command
    });
    let [dead, peer] = submit_pair(&b, (7, &req(8, 0)), (9, &req(8, 0)));
    check_dead(&dead, &[8, 9]);
    check_peer(&peer, &range(10, 18));
    assert_eq!(last_command(&b, &dead), ("step".into(), 2));
    check_alive(&b);
}

#[test]
fn test_a_verify_span_with_a_peer() {
    // A packed verify step: the dead request publishes the first token of its span (11), then the error.
    let b = dead_end_backend(4, "verify_step", &[], freeze_clock);
    b.with_state(|s| s.pack_enter = 1);
    let [dead, peer] = submit_pair(&b, (7, &req(8, 7)), (9, &req(8, 0)));
    check_dead(&dead, &[8, 9, 10, 11]);
    check_peer(&peer, &range(10, 18));
    assert_eq!(last_command(&b, &dead), ("verify_step".into(), 2));
    check_alive(&b);
}

#[test]
fn test_a_spec_step() {
    // A solo speculative step: two tokens of its three, then the error; a plain peer goes on.
    let b = dead_end_backend(3, "spec_step", &[], |_| {});
    b.with_state(|s| s.pack_enter = 99); // no packed pass: the speculative request runs spec_step
    let dead = b.submit_job(&[7], &req(8, 7), &none()).expect("submit");
    let peer = b.submit_job(&[9], &req(8, 0), &none()).expect("submit");
    check_dead(&dead, &[8, 9, 10]);
    check_peer(&peer, &range(10, 18));
    assert_eq!(last_command(&b, &dead).0, "spec_step");
    check_alive(&b);
}

#[test]
fn test_the_first_token_of_a_prefill() {
    let b = dead_end_backend(0, "prefill", &[], |_| {});
    let peer = b.submit_job(&[9], &req(8, 0), &none()).expect("submit");
    let dead = b.submit_job(&[7], &req(8, 0), &none()).expect("submit");
    check_dead(&dead, &[]);
    check_peer(&peer, &range(10, 18));
    assert_eq!(last_command(&b, &dead).0, "prefill");
    check_alive(&b);
}

#[test]
fn test_a_decode_pass_inside_a_prompt_chunk() {
    // batch_part: the decoder ends in a pass; the chunk's own request and the later passes go on.
    let b = dead_end_backend(1, "part", &[], |o| {
        o.prefill_interleave = 8;
        o.interleave_min_rows = 0;
    });
    let dead = b.submit_job(&[7], &req(30, 0), &none()).expect("submit");
    let first = dead.events.get_timeout(5.0).expect("an event");
    assert_eq!(int_of(first.get("id")), Some(8));
    let long = b.submit_job(&range(0, 40), &req(2, 0), &none()).expect("submit");
    let (ids, last) = drain(&dead);
    assert_eq!(ids, range(9, 9 + ids.len() as i64));
    assert_eq!((str_of(&last, "error"), int_of(last.get("status"))), (Some(DEAD_END), Some(503)));
    check_peer(&long, &[40, 41]);
    assert_eq!(last_command(&b, &dead).0, "verify_step");
    check_alive(&b);
}

fn check_fatal(mode: &str) {
    let b = dead_end_backend(2, "step", &[("FAKE_DEAD_END_MODE", mode)], |_| {});
    let (_, last) = drain(&b.submit_job(&[7], &req(8, 0), &none()).expect("submit"));
    assert_eq!(str_of(&last, "event"), Some("error"));
    assert!(b.fatal_text().is_some());
}

#[test]
fn test_output_after_the_dead_end() {
    check_fatal("output-after");
}

#[test]
fn test_a_stale_generation() {
    check_fatal("generation");
}

// ---- test_engine_line.py (the backend cases; [batch=False] and [batch=True])

const MIB: i64 = 1 << 20;
const WIDE_ID: i64 = 248000;

fn line_env(context: i64, streams: i64, line_bytes: i64) -> Vec<(String, String)> {
    let slots = vec![context.to_string(); streams as usize].join(",");
    vec![
        ("FAKE_LINE_LIMIT".into(), line_bytes.to_string()),
        ("FAKE_CONTEXT".into(), context.to_string()),
        ("FAKE_SLOT_CONTEXTS".into(), slots),
    ]
}

/// One backend of either kind: submit, fatal and the engine line limit.
enum Either {
    Batch(Started),
    Serial(super::serial_tests::Serial),
}

impl Either {
    fn start(batch: bool, env: &[(String, String)], context: i64, streams: i64) -> Either {
        let env: Vec<(&str, &str)> = env.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        if batch {
            let mut options = fake_options(&env);
            options.context = context;
            options.streams = streams;
            options.output_timeout = 30.0;
            Either::Batch(start(options))
        } else {
            Either::Serial(serial(context, &env))
        }
    }

    fn submit(&self, ids: &[i64], request: &Request) -> Result<Arc<SchedJob>, SchedError> {
        match self {
            Either::Batch(b) => b.submit_job(ids, request, &none()),
            Either::Serial(s) => s.submit_job(ids, request, &none()),
        }
    }

    fn fatal(&self) -> bool {
        match self {
            Either::Batch(b) => b.fatal_text().is_some(),
            Either::Serial(s) => s.fatal_text().is_some(),
        }
    }

    fn line_bytes(&self) -> Option<i64> {
        match self {
            Either::Batch(b) => b.shared.config().engine_line_bytes,
            Either::Serial(s) => s.shared.config().engine_line_bytes,
        }
    }
}

fn status_code(result: Result<Arc<SchedJob>, SchedError>) -> (u16, Option<String>) {
    match result {
        Err(SchedError::Api(e)) => (e.status, e.code),
        Err(e) => panic!("not an ApiError: {e}"),
        Ok(_) => panic!("the submit was accepted"),
    }
}

#[test]
fn test_a_full_context_yarn_prompt_above_2_mib_reaches_the_engine() {
    for batch in [false, true] {
        // 524,272 wide IDs are about 3.7 MB of JSON: above the old 2 MiB line, under the engine's 5 MiB.
        let (context, streams) = (524288, 2);
        let b = Either::start(batch, &line_env(context, streams, 5 * MIB), context, streams);
        let ids = vec![WIDE_ID; (context - 16) as usize];
        assert!(
            dumps_line(&Value::List(ids.iter().map(|i| Value::Int(*i)).collect()), true).expect("dumps").len() as i64
                > 2 * MIB
        );
        let job = b.submit(&ids, &request(16)).expect("submit");
        assert_eq!(collect(&job).len(), 16, "batch={batch}");
        assert!(!b.fatal());
        assert_eq!(b.line_bytes(), Some(5 * MIB));
    }
}

#[test]
fn test_a_line_above_the_reported_limit_gets_413_and_the_engine_lives() {
    for batch in [false, true] {
        let b = Either::start(batch, &line_env(4096, 2, 4000), 4096, 2);
        assert_eq!(b.line_bytes(), Some(4000));
        assert_eq!(status_code(b.submit(&range(1, 1200), &request(8))), (413, Some("line_too_large".into())));
        assert!(!b.fatal());
        assert_eq!(collect(&b.submit(&[9], &request(8)).expect("submit")), range(10, 18), "batch={batch}");
    }
}

#[test]
fn test_an_engine_that_does_not_report_its_limit_keeps_2_mib() {
    for batch in [false, true] {
        let context = 400000;
        let mut env = line_env(context, 1, ENGINE_LINE_BYTES);
        env.push(("FAKE_NO_LINE_BYTES".into(), "1".into()));
        let b = Either::start(batch, &env, context, 1);
        assert!(matches!(b.line_bytes(), None | Some(ENGINE_LINE_BYTES)));
        assert_eq!(status_code(b.submit(&vec![WIDE_ID; 300_000], &request(8))).0, 413);
        assert!(!b.fatal(), "batch={batch}");
    }
}

#[test]
fn test_a_bad_line_limit_in_the_ready_event_is_a_protocol_error() {
    for value in [r#""5242880""#, "true", "0", "1023", "2147483648", "1.5e6"] {
        let mut config = EngineConfig { context: 4096, ..Default::default() };
        let ready = v(&format!(r#"{{"event": "ready", "context": 4096, "line_bytes": {value}}}"#));
        assert!(matches!(validate_ready_base(&mut config, &ready), Err(SchedError::Protocol(_))), "{value}");
    }
}

// ---- test_turn_fields.py (the backend cases)

fn chat_request(count: i64, extra: &str) -> Request {
    request_kind(
        &format!(r#"{{"messages": [{{"role": "user", "content": "x"}}], "max_tokens": {count}, "spec": 0{extra}}}"#),
        "chat",
    )
}

fn turn_backend(env: &[(&str, &str)]) -> Started {
    let mut env = env.to_vec();
    env.push(("FAKE_SLOT_CONTEXTS", "128,128"));
    let mut options = fake_options(&env);
    options.output_timeout = 30.0;
    start(options)
}

fn turn_lines(b: &Started) -> Vec<Value> {
    b.sink.bodies("crucible_turn")
}

fn f(line: &Value, key: &str) -> f64 {
    num(line.get(key)).unwrap_or_else(|| panic!("{key}: {line:?}"))
}

#[test]
fn test_solo_spec_turn_reports_passes_and_rows() {
    let b = turn_backend(&[]);
    collect(&b.submit_job(&[1, 2, 3], &req(10, 7), &none()).expect("submit"));
    let lines = turn_lines(&b);
    assert_eq!(lines.len(), 1);
    let turn = &lines[0];
    // Three solo speculative steps: one decoder each, 1 + the draft depth bound of 7 rows each.
    assert_eq!((f(turn, "passes"), f(turn, "decoders_per_pass"), f(turn, "rows_per_pass")), (3.0, 1.0, 8.0));
    assert_eq!(f(turn, "stall_s"), 0.0);
    assert!(turn.get("engine_id").is_none()); // the executable of this fixture is not a file
}

#[test]
fn test_packed_passes_count_every_decoder() {
    let b = turn_backend(&[("FAKE_DELAY", ".002")]);
    let jobs: Vec<_> =
        [[1, 2, 3], [4, 5, 6]].iter().map(|ids| b.submit_job(ids, &req(9, 7), &none()).expect("submit")).collect();
    for job in &jobs {
        collect(job);
    }
    assert!(trace_ops(&b, 0.0).iter().any(|(op, ids)| op == "verify_step" && ids.len() == 2));
    let lines = turn_lines(&b);
    assert_eq!(lines.len(), 2);
    for turn in &lines {
        assert_eq!(f(turn, "passes"), f(turn, "spec_rounds"));
        assert!(1.0 < f(turn, "decoders_per_pass") && f(turn, "decoders_per_pass") <= 2.0);
        assert!(f(turn, "rows_per_pass") <= 8.0); // the pass row limit
    }
}

#[test]
fn test_prefill_of_another_session_stalls_a_decoder() {
    let b = turn_backend(&[("FAKE_PREFILL_ROWS", "16"), ("FAKE_DELAY", ".002")]);
    let decoder = b.submit_job(&[1], &request(60), &none()).expect("submit");
    let first = decoder.events.get_timeout(3.0).expect("an event");
    assert_eq!(str_of(&first, "event"), Some("token"));
    let long = b.submit_job(&range(0, 48), &request(2), &none()).expect("submit");
    let (rest, _) = drain(&decoder);
    assert_eq!(rest.len(), 59);
    collect(&long);
    let long_id = long.turn_get("request_id").expect("request_id");
    let expected: f64 = b
        .shared
        .trace
        .since(0.0)
        .iter()
        .filter(|e| {
            e.op == "prefill" && e.request_ids.len() == 1 && crucible_chat::value::py_eq(&e.request_ids[0], &long_id)
        })
        .map(|e| e.t_end - e.t_start)
        .sum();
    let by_id: IndexMap<i64, Value> =
        turn_lines(&b).into_iter().map(|t| (int_of(t.get("request_id")).expect("request_id"), t)).collect();
    let id = |job: &SchedJob| int_of(job.turn_get("request_id").as_ref()).expect("request_id");
    assert!(expected > 0.0);
    assert!((f(&by_id[&id(&decoder)], "stall_s") - expected).abs() <= 1e-3, "{:?} {expected}", by_id[&id(&decoder)]);
    assert_eq!(f(&by_id[&id(&long)], "stall_s"), 0.0);
}

#[test]
fn test_token_classes_reach_the_line_through_the_backend() {
    let b = turn_backend(&[]);
    // The fake engine counts up from the prompt's last ID: 248068 <think>, 248069 </think>, then 248070 and on.
    collect(&b.submit_job(&[248067], &chat_request(6, r#", "enable_thinking": true"#), &none()).expect("submit"));
    collect(&b.submit_job(&[248056], &chat_request(5, r#", "enable_thinking": false"#), &none()).expect("submit"));
    let lines = turn_lines(&b);
    assert_eq!(lines.len(), 2);
    let classes = |t: &Value| (f(t, "think_tokens"), f(t, "tool_tokens"), f(t, "answer_tokens"));
    assert_eq!(classes(&lines[0]), (2.0, 0.0, 4.0));
    // Tokens 248057, 248058 (tool start), 248059 (tool end), 248060, 248061.
    assert_eq!(classes(&lines[1]), (0.0, 2.0, 3.0));
    for line in &lines {
        let (a, b, c) = classes(line);
        assert_eq!(a + b + c, f(line, "completion_tokens"));
    }
}

/// pass_rows: the rows and decoders that count_rounds records for one pass over decoders with these draft depths.
fn pass_rows(op: &str, specs: &[i64], packed_rows: &str, streams: i64) -> (Vec<i64>, Vec<i64>) {
    let mut s = scripted();
    s.batch.packed_rows = packed_rows.into();
    s.batch.streams = streams;
    let jobs: Vec<_> = specs.iter().map(|spec| job(&format!(r#"{{"spec": {spec}, "max_tokens": 64}}"#))).collect();
    let mut tokens = IndexMap::new();
    for (id, job) in jobs.iter().enumerate() {
        s.batch.active.insert(id as u64, live(job.clone()));
        tokens.insert(id as u64, vec![1]);
    }
    s.batch.count_rounds(&tokens, op, None).expect("count_rounds");
    let set = |key: &str| {
        let mut values: Vec<i64> = jobs.iter().map(|j| int_of(j.turn_get(key).as_ref()).expect(key)).collect();
        values.sort();
        values.dedup();
        values
    };
    (set("pass_rows"), set("pass_decoders"))
}

#[test]
fn test_a_packed_pass_counts_the_rows_of_every_speculative_decoder() {
    assert_eq!(pass_rows("verify_step", &[2, 0], "", 8), (vec![4], vec![2])); // 3 + 1
    assert_eq!(pass_rows("verify_step", &[3, 3, 0], "", 8), (vec![9], vec![3])); // 4 + 4 + 1 within Flash-Next C=3 16-row cap
    assert_eq!(pass_rows("verify_step", &[7, 7, 7], "", 8), (vec![16], vec![3])); // capped at the 16 rows of a Flash-Next C=3 pass
    assert_eq!(pass_rows("verify_step", &[0, 0, 0], "", 8), (vec![3], vec![3]));
    assert_eq!(pass_rows("step", &[7, 7], "", 8), (vec![2], vec![2])); // a plain step has one row per decoder
    assert_eq!(pass_rows("spec_step", &[7], "", 8), (vec![8], vec![1]));
}

#[test]
fn test_a_decoder_with_one_token_left_is_not_speculative() {
    let mut s = scripted();
    let jobs: Vec<_> = [1, 9].iter().map(|m| job(&format!(r#"{{"spec": 5, "max_tokens": {m}}}"#))).collect();
    for (id, job) in jobs.iter().enumerate() {
        s.batch.active.insert(id as u64, live(job.clone()));
    }
    let tokens: IndexMap<u64, Vec<i64>> = [(0, vec![1]), (1, vec![2])].into_iter().collect();
    s.batch.count_rounds(&tokens, "verify_step", None).expect("count_rounds");
    assert_eq!(int_of(jobs[0].turn_get("pass_rows").as_ref()), Some(1 + 6));
}

#[test]
fn test_a_payload_without_spec_still_counts_one_row_each() {
    let mut s = scripted();
    let entry = job("{}");
    s.batch.active.insert(0, live(entry.clone()));
    s.batch.count_rounds(&[(0, vec![1])].into_iter().collect(), "verify_step", None).expect("count_rounds");
    assert_eq!(int_of(entry.turn_get("pass_rows").as_ref()), Some(1));
}

#[test]
fn test_the_default_pass_is_16_rows_from_4_decoders() {
    // CRUCIBLE_PACKED_ROWS unset: engine/runtime/packed_rows_option.h, Flash-Next widens to 16 rows at C=2..3
    // (when slots >= 4) and stays at 8 at C=1 or slots < 4.
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "", 8), (vec![16], vec![4]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7], "", 8), (vec![16], vec![3]));
    assert_eq!(pass_rows("verify_step", &[7, 7], "", 8), (vec![16], vec![2]));
    assert_eq!(pass_rows("verify_step", &[7], "", 8), (vec![8], vec![1]));
    assert_eq!(pass_rows("verify_step", &[0, 0, 0, 0], "", 8), (vec![4], vec![4]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "", 3), (vec![8], vec![4]));
    // fewer than 4 slots: no wide pass
}

#[test]
fn test_a_set_pass_row_cap_is_fixed_for_any_decoder_count() {
    assert_eq!(pass_rows("verify_step", &[7, 7], "12", 8), (vec![12], vec![2]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "16", 8), (vec![16], vec![4]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "32", 12), (vec![32], vec![4]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "8", 8), (vec![8], vec![4]));
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "bad", 8), (vec![8], vec![4])); // the engine refuses to start
    assert_eq!(pass_rows("verify_step", &[7, 7, 7, 7], "99", 8), (vec![8], vec![4]));
}

// ---- test_session_replay.py SessionReplayLabel.test_batch_flag

#[test]
fn test_batch_flag() {
    assert!(matches!(
        plan(&BatchOptions { session_replay: true, ..BatchOptions::default() }),
        Err(SchedError::Value(_))
    ));
    let mut seen = vec![];
    for replay in [false, true] {
        let mut options = fake_options(&[]);
        options.conversation_cache_mib = 64;
        options.session_replay = replay;
        seen.push(plan(&options).expect("plan").engine_options);
        start(options).close().expect("close");
    }
    assert!(!seen[0].contains(&"--session-replay".to_string()));
    assert!(seen[1].windows(2).any(|p| p == ["--session-replay", "1"]));
}

// ---- test_structured.py PayloadTests (the serial EngineBackend on fake_engine.py, context 32)

const GOLDEN: &str = concat!(
    r#"{"ids":[1,2,3],"max_tokens":8,"spec":7,"stop_ids":[248046,248044],"temperature":0.0,"top_k":0,"top_p":1.0,"#,
    r#""min_p":0.0,"seed":5,"cache_control":"auto","cache_prefix_tokens":0,"draft_q":0.3,"draft_head":"64k","#,
    r#""mtp_prefix":4096,"lookup":7,"lookup_min":8,"cache_tail":"guard"}"#
);

const SEARCH_TOOL: &str = r#"{"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}"#;

fn chat(fields: &str) -> Request {
    request_kind(&format!(r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "max_tokens": 8{fields}}}"#), "chat")
}

fn payload_of(
    b: &super::serial_tests::Serial,
    request: &Request,
    options: &SubmitOptions,
) -> Result<crucible_chat::Dict, SchedError> {
    let job = b.submit_job(&[1, 2, 3], request, options)?;
    job.cancel_job();
    Ok(job.payload.clone())
}

#[test]
fn test_no_constraint_payload_is_byte_identical() {
    // Recorded on trunk 33d3484f: a chat request with a tool that is not strict and thinking on.
    let b = serial(32, &[]);
    let request = chat(&format!(r#", "tools": [{SEARCH_TOOL}], "enable_thinking": true, "seed": 5"#));
    let payload = payload_of(&b, &request, &none()).expect("submit");
    assert_eq!(dumps_line(&Value::Dict(payload), true).as_deref(), Some(GOLDEN));
}

/// chat(response_format=dict(type="json_object"), ...): the Rust api does not take response_format yet, so the test
/// sets the constraint that structured.py makes for it (kind json_object, spec "").
fn json_object(fields: &str) -> Request {
    let mut request = chat(fields);
    request.constraint = Some(v(r#"{"kind": "json_object", "spec": ""}"#));
    request
}

/// The client did not ask for this constraint: an engine without structured output serves the request without it.
#[test]
fn an_implicit_constraint_reaches_only_an_engine_that_has_structured_output() {
    let b = serial(32, &[]);
    let mut request = chat("");
    request.constraint = Some(v(r#"{"kind": "structural_tag", "spec": "{}", "implicit": 1}"#));
    let from = SubmitOptions { constraint_from: Some(Value::Int(2)), ..SubmitOptions::new() };
    let free = payload_of(&b, &request, &from).expect("submit");
    assert!(!free.contains_key("constraint") && !free.contains_key("constraint_from"));
    b.shared.config_mut().constraint_ready = true;
    let armed = payload_of(&b, &request, &from).expect("submit");
    let constraint = armed.get("constraint").expect("a constraint");
    assert!(same(constraint.get("kind"), r#""structural_tag""#) && same(constraint.get("implicit"), "1"));
    assert!(same(armed.get("constraint_from"), "2"));
}

#[test]
fn test_constraint_payload() {
    let b = serial(32, &[]);
    match payload_of(&b, &json_object(""), &none()) {
        Err(SchedError::Api(e)) => assert_eq!(e.status, 400), // an engine without the ready field
        other => panic!("{other:?}"),
    }
    b.shared.config_mut().constraint_ready = true;
    let off = payload_of(&b, &json_object(r#", "enable_thinking": false"#), &none()).expect("submit");
    assert!(same(off.get("constraint"), r#"{"kind": "json_object", "spec": "", "reasoning": 0}"#));
    assert!(!off.contains_key("constraint_from"));
    let from = SubmitOptions { constraint_from: Some(Value::Int(2)), ..SubmitOptions::new() };
    let on = payload_of(&b, &json_object(r#", "enable_thinking": true"#), &from).expect("submit");
    assert!(same(on.get("constraint").and_then(|c| c.get("reasoning")), "1"));
    assert!(same(on.get("constraint_from"), "2"));
    assert!(!payload_of(&b, &chat(r#", "enable_thinking": true"#), &none())
        .expect("submit")
        .contains_key("constraint"));
}
