//! Integration tests: the batch backend on the Python fake engine (server/tests/fake_batch_engine.py) over the
//! subprocess link. Each test names the Python test that it mirrors.
use super::backend::SubmitOptions;
use super::lines::int_of;
use super::testkit::*;
use crucible_chat::Value;

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn range(a: i64, b: i64) -> Vec<i64> {
    (a..b).collect()
}

// ---- test_batch_backend.py BatchBackendTest

#[test]
fn test_concurrent_requests_preserve_identity() {
    let b = start(fake_options(&[]));
    let r = request(8);
    let jobs: Vec<_> = [1, 9, 1].iter().map(|id| b.submit_job(&[*id], &r, &none()).expect("submit")).collect();
    assert_eq!(collect(&jobs[0]), range(2, 10));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    assert_eq!(collect(&jobs[2]), range(2, 10));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_opened_event_reports_the_restored_tokens() {
    let b = start(fake_options(&[]));
    let job = b.submit_job(&[1], &request(8), &none()).expect("submit");
    collect(&job);
    assert!(same(job.turn_get("opened_cached").as_ref(), "0"));
}

#[test]
fn test_slow_output_does_not_block_peer() {
    let b = start(fake_options(&[]));
    let slow = b.submit_job(&[1], &request(80), &none()).expect("submit");
    wait_for("30 queued events", || slow.events.qsize() >= 30);
    assert_eq!(slow.events.qsize(), 30);
    let peer = b.submit_job(&[9], &request(8), &none()).expect("submit");
    assert_eq!(collect(&peer), range(10, 18));
    assert!(b.fatal_text().is_none());
    slow.cancel_job();
}

#[test]
fn test_cancelled_peer_and_recycled_slot() {
    let b = start(fake_options(&[]));
    let cancelled = b.submit_job(&[1], &request(8), &none()).expect("submit");
    assert!(cancelled.events.get_timeout(5.0).is_some());
    cancelled.cancel_job();
    let peer = b.submit_job(&[9], &request(8), &none()).expect("submit");
    assert_eq!(collect(&peer), range(10, 18));
    assert_eq!(collect(&b.submit_job(&[1], &request(8), &none()).expect("submit")), range(2, 10));
}

#[test]
fn test_close_stops_the_engine() {
    // BatchBackendTest.tearDown: the engine has exited after close().
    let b = start(fake_options(&[]));
    b.close().expect("close");
    assert!(b.link.poll().is_some());
}

#[test]
fn test_slot_classes_against_the_engine_protocol() {
    let scratch = Scratch::new();
    let log = scratch.file("opens");
    let mut options = fake_options(&[("FAKE_SLOT_CONTEXTS", "128,16,16"), ("FAKE_OPEN_LOG", &log)]);
    options.streams = 3;
    options.short_streams = 2;
    options.short_ctx = 16;
    let b = start(options);
    let long = request(40);
    let jobs = [
        b.submit_job(&[1], &long, &none()).expect("submit"),
        b.submit_job(&[9], &request(8), &none()).expect("submit"),
        b.submit_job(&[1], &long, &none()).expect("submit"),
    ];
    assert_eq!(collect(&jobs[0]), range(2, 42));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    let (ids, done) = collect_done(&jobs[2]);
    assert_eq!(ids, range(2, 42));
    assert_eq!(int_of(done.get("slot_context")), Some(128));
    assert!(b.fatal_text().is_none());
    wait_for("all slots free", || b.with_state(|s| s.free_contexts.len() == 3));
    let mut free = b.with_state(|s| s.free_contexts.clone());
    free.sort();
    assert_eq!(free, vec![16, 16, 128]);
    b.close().expect("close");
    let sizes: Vec<String> = scratch
        .read("opens")
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| l.split_whitespace().nth(1).unwrap_or("").to_string())
        .collect();
    assert_eq!(sizes, vec!["128", "16", "128"]);
}

#[test]
fn test_full_mtp_window_speculates_for_clients() {
    let b = start(fake_options(&[]));
    let spec = request_kind(r#"{"prompt": "x", "max_tokens": 8, "spec": 7, "mtp_prefix": 0}"#, "completion");
    let job = b.submit_job(&[1], &spec, &none()).expect("submit");
    assert!(same(job.payload.get("mtp_prefix"), "0"));
    assert_eq!(collect(&job), range(2, 10));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_speculative_steps_publish_windows() {
    let b = start(fake_options(&[]));
    let spec = request_kind(r#"{"prompt": "x", "max_tokens": 8, "spec": 7}"#, "completion");
    let jobs = [
        b.submit_job(&[1], &spec, &none()).expect("submit"),
        b.submit_job(&[9], &request(8), &none()).expect("submit"),
    ];
    assert!(same(jobs[0].payload.get("draft_adapt"), "0"));
    assert_eq!(collect(&jobs[0]), range(2, 10));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    let sampled =
        request_kind(r#"{"prompt": "x", "max_tokens": 5, "spec": 7, "temperature": 0.6, "seed": 3}"#, "completion");
    assert_eq!(collect(&b.submit_job(&[20], &sampled, &none()).expect("submit")), range(21, 26));
    assert!(b.fatal_text().is_none());
    assert!(trace_ops(&b, 0.0).iter().any(|(op, _)| op == "spec_step"));
    let one = request_kind(r#"{"prompt": "x", "max_tokens": 1, "spec": 7, "temperature": 0.5}"#, "completion");
    assert_eq!(collect(&b.submit_job(&[4], &one, &none()).expect("submit")), vec![5]);
}

#[test]
fn test_speculative_requests_join_the_packed_pass_under_load() {
    let mut options = fake_options(&[]);
    freeze_clock(&mut options);
    let b = start(options);
    b.with_state(|s| {
        s.pack_enter = 2;
        s.packed_op = "step".into();
    });
    let spec = request_kind(r#"{"prompt": "x", "max_tokens": 8, "spec": 7}"#, "completion");
    let jobs = submit_pair(&b, (1, &spec), (9, &request(8)));
    assert_eq!(collect(&jobs[0]), range(2, 10));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    let entries = trace_ops(&b, 0.0);
    let first = entries.iter().position(|(op, ids)| op == "step" && ids.len() == 2).expect("a packed step");
    let both: Vec<&String> =
        entries[first..].iter().map(|(op, _)| op).filter(|op| *op == "step" || *op == "spec_step").collect();
    assert!(both.iter().take(3).all(|op| *op == "step"), "{both:?}");
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_packed_verify_publishes_windows() {
    let mut options = fake_options(&[]);
    freeze_clock(&mut options);
    let b = start(options);
    assert_eq!(b.with_state(|s| (s.pack_enter, s.packed_op.clone())), (2, "verify_step".to_string()));
    let spec = request_kind(r#"{"prompt": "x", "max_tokens": 9, "spec": 7}"#, "completion");
    let jobs = submit_pair(&b, (1, &spec), (20, &request(8)));
    assert_eq!(collect(&jobs[0]), range(2, 11));
    assert_eq!(collect(&jobs[1]), range(21, 29));
    assert!(trace_ops(&b, 0.0).iter().any(|(op, ids)| op == "verify_step" && ids.len() == 2));
    assert!(b.fatal_text().is_none());
}

// ---- test_batch_backend.py InterleaveBackendTest

fn interleave_start(scratch: &Scratch, env: &[(&str, &str)]) -> Started {
    let log = scratch.file("commands.jsonl");
    let mut vars = vec![("FAKE_PREFILL_ROWS", "16"), ("FAKE_COMMAND_LOG", log.as_str())];
    vars.extend_from_slice(env);
    let mut options = fake_options(&vars);
    options.prefill_interleave = 8;
    options.interleave_min_rows = 0;
    start(options)
}

fn run_pair(b: &Started, decode_tokens: i64) -> (Vec<i64>, Vec<i64>) {
    let decoder = b.submit_job(&[1], &request(decode_tokens), &none()).expect("submit");
    let first = decoder.events.get_timeout(5.0).expect("first token");
    assert_eq!(int_of(first.get("id")), Some(2));
    let long = b.submit_job(&range(0, 40), &request(2), &none()).expect("submit");
    let mut decoded = vec![2];
    decoded.extend(collect_or_error(&decoder));
    (decoded, collect_or_error(&long))
}

#[test]
fn test_passes_publish_inside_the_chunk() {
    let scratch = Scratch::new();
    let b = interleave_start(&scratch, &[]);
    // Capacity covers the tightest automatic interval (every=2) on the 48-layer fake engine.
    assert_eq!(b.shared.config().event_capacity, 32 + 9 * super::scheduler::interleave_passes(2, 48));
    let (decoded, prompted) = run_pair(&b, 30);
    assert_eq!(decoded, range(2, 32));
    assert_eq!(prompted, vec![40, 41]);
    assert!(b.fatal_text().is_none());
    let commands: Vec<Value> = scratch.read("commands.jsonl").lines().map(v).collect();
    let interleaved: Vec<&Value> = commands
        .iter()
        .filter(|c| c.get("op").and_then(Value::as_str) == Some("prefill") && c.get("request_ids").is_some())
        .collect();
    assert!(!interleaved.is_empty());
    assert!(interleaved.iter().all(|c| int_of(c.get("every")) == Some(8) && same(c.get("request_ids"), "[1]")));
    assert!(trace_ops(&b, 0.0).iter().filter(|(op, _)| op == "verify_step").count() >= 5);
}

#[test]
fn test_a_decoder_that_finishes_in_a_pass_is_released() {
    let scratch = Scratch::new();
    let b = interleave_start(&scratch, &[]);
    let (decoded, prompted) = run_pair(&b, 3);
    assert_eq!(decoded, vec![2, 3, 4]);
    assert_eq!(prompted, vec![40, 41]);
    assert!(b.fatal_text().is_none());
    wait_for("no active request", || b.with_state(|s| s.active.is_empty()));
}

#[test]
fn test_a_pass_without_its_boundary_is_fatal() {
    let scratch = Scratch::new();
    let b = interleave_start(&scratch, &[("FAKE_PART_MODE", "missing-boundary")]);
    let (decoded, _) = run_pair(&b, 30);
    assert_eq!(decoded.last(), Some(&-1));
    assert!(b.fatal_text().is_some());
}

// ---- test_batch_scheduler.py ChunkedBackendTest

fn chunked() -> Started {
    let mut options = fake_options(&[("FAKE_PREFILL_ROWS", "4")]);
    options.output_timeout = 5.0;
    start(options)
}

#[test]
fn test_ready_reports_rows() {
    assert_eq!(chunked().prefill_rows, Some(4));
}

#[test]
fn test_long_prompt_and_peer_both_complete() {
    let b = chunked();
    let short = request(6);
    let jobs = [
        b.submit_job(&range(1, 41), &short, &none()).expect("submit"),
        b.submit_job(&[9], &short, &none()).expect("submit"),
    ];
    assert_eq!(collect(&jobs[1]), range(10, 16));
    assert_eq!(collect(&jobs[0]), range(41, 47));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_turn_metrics_and_trace() {
    let b = chunked();
    let short = request_kind(r#"{"prompt": "x", "max_tokens": 3, "spec": 0, "crucible_metrics": true}"#, "completion");
    let job = b.submit_job(&range(1, 11), &short, &none()).expect("submit");
    let events = events_to_done(&job);
    let times: Vec<f64> =
        events[..events.len() - 1].iter().map(|e| num(e.get("crucible_t")).expect("crucible_t")).collect();
    let mut sorted = times.clone();
    sorted.sort_by(f64::total_cmp);
    assert_eq!(times, sorted);
    let m = events.last().and_then(|e| e.get("crucible_metrics")).expect("crucible_metrics").clone();
    let f = |key: &str| num(m.get(key)).unwrap_or_else(|| panic!("{key}: {m:?}"));
    let rows: Vec<i64> = m
        .get("prefill_chunks")
        .and_then(Value::as_list)
        .expect("chunks")
        .iter()
        .filter_map(|c| c.as_list().and_then(|c| int_of(c.get(2))))
        .collect();
    assert_eq!(rows, vec![4, 4, 2]);
    assert!(f("t_submit") <= f("t_first_gpu"));
    assert!(f("t_first_gpu") <= f("t_prefill_end"));
    assert!(f("t_prefill_end") <= f("t_first_token"));
    assert_eq!(f("t_first_token"), times[0]);
    assert!(f("between_chunks_s") >= 0.0);
    assert!(same(m.get("restore_s"), "null"));
    assert!(same(m.get("memory"), "null"));
    let ttft = f("queue_s") + f("prefill_s") + f("between_chunks_s") + f("post_prefill_s");
    assert!((ttft - (f("t_first_token") - f("t_submit"))).abs() < 1e-9);
    assert_eq!(int_of(m.get("prefill_chunk_count")), Some(3));
    let plain = b.submit_job(&[5], &request(1), &none()).expect("submit");
    let done = events_to_done(&plain);
    assert!(done.last().and_then(|d| d.get("crucible_metrics")).is_none());
    let id = int_of(m.get("request_id")).expect("request_id");
    let ops: Vec<String> =
        trace_ops(&b, f("t_submit")).into_iter().filter(|(_, ids)| ids.contains(&id)).map(|(op, _)| op).collect();
    assert_eq!(ops, vec!["open", "prefill", "prefill", "prefill", "step", "step"]);
}

// ---- test_spec_span_server.py

#[test]
fn test_output_room_follows_the_engine_span() {
    // Room for one span and done: 8 needs 9, 13 needs 14, and 16 (also the default) needs 17.
    for (span, room) in [
        (None, 32 - 17),
        (Some(""), 32 - 17),
        (Some("8"), 32 - 9),
        (Some("10"), 32 - 11),
        (Some("13"), 32 - 14),
        (Some("16"), 32 - 17),
        (Some("99"), 32 - 17),
    ] {
        let env: Vec<(&str, &str)> = span.map(|s| vec![("CRUCIBLE_SPEC_SPAN", s)]).unwrap_or_default();
        let b = start(fake_options(&env));
        let spec_span = b.with_state(|s| s.spec_span);
        b.close().expect("close");
        assert_eq!(super::batch_tests::room_for_span(spec_span), room, "{span:?}");
    }
}
