//! server/tests/test_structured_pending.py (a slot with constraint_pending never blocks other slots: risk 4) and the
//! backend cases of server/tests/test_watchdog.py (PingTest). Each test names its Python test.
use super::backend::SubmitOptions;
use super::constraint::{COMPILE_POLL_SECONDS, COMPILE_WAIT_SECONDS};
use super::job::SchedJob;
use super::lines::int_of;
use super::sync::lock;
use super::testkit::*;
use crucible_chat::Value;
use std::time::{Duration, Instant};

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn range(a: i64, b: i64) -> Vec<i64> {
    (a..b).collect()
}

/// start_backend(True, streams=..., env=...) with the context 128
fn batch(streams: i64, env: &[(&str, &str)]) -> Started {
    let mut options = fake_options(env);
    options.streams = streams;
    options.output_timeout = 30.0;
    start(options)
}

fn event_name(event: &Value) -> Option<&str> {
    event.get("event").and_then(Value::as_str)
}

/// collect(job, prefix=[first]): the IDs after an event that the test already read.
fn collect_after(job: &SchedJob, first: i64) -> Vec<i64> {
    let mut ids = vec![first];
    ids.extend(collect_rest(job));
    ids
}

fn collect_rest(job: &SchedJob) -> Vec<i64> {
    let mut ids = vec![];
    loop {
        let Some(event) = job.events.get_timeout(5.0) else { panic!("no event within 5 s after {ids:?}") };
        match event_name(&event) {
            Some("done") => return ids,
            Some("error") => panic!("error event: {event:?}"),
            _ => ids.push(int_of(event.get("id")).unwrap_or(-1)),
        }
    }
}

fn sleep(seconds: f64) {
    std::thread::sleep(Duration::from_secs_f64(seconds));
}

// ---- test_structured_pending.py

#[test]
fn test_a_pending_open_is_retried_and_peers_keep_streaming() {
    let b = batch(2, &[("FAKE_PENDING_TOKEN", "555"), ("FAKE_PENDING_OPENS", "4"), ("FAKE_DELAY", ".002")]);
    let peer = b.submit_job(&[1], &request(60), &none()).expect("submit");
    let first = peer.events.get_timeout(3.0).expect("an event");
    assert_eq!(event_name(&first), Some("token"));
    let began = Instant::now();
    let pending = b.submit_job(&[555], &request(4), &none()).expect("submit");
    let (ids, done) = collect_done(&pending);
    assert_eq!((ids, event_name(&done)), (vec![556, 557, 558, 559], Some("done")));
    assert!(began.elapsed().as_secs_f64() < 3.0);
    assert_eq!(collect_after(&peer, int_of(first.get("id")).unwrap_or(-1)), range(2, 62));
    assert!(b.fatal_text().is_none());
    // A pending open is no engine error: no log line for it.
    assert!(!b
        .sink
        .lines()
        .iter()
        .any(|l| l.starts_with("crucible_engine_error ") && l.contains("constraint_pending")));
}

#[test]
fn test_a_pending_open_holds_no_slot() {
    // One slot: while the grammar compiles, the other request takes the slot and finishes.
    let b = batch(
        1,
        &[
            ("FAKE_SLOT_CONTEXTS", "128"),
            ("FAKE_PENDING_TOKEN", "555"),
            ("FAKE_PENDING_OPENS", "50"),
            ("FAKE_DELAY", ".002"),
        ],
    );
    let pending = b.submit_job(&[555], &request(2), &none()).expect("submit");
    sleep(0.05);
    assert_eq!(collect(&b.submit_job(&[7], &request(3), &none()).expect("submit")), vec![8, 9, 10]);
    assert_eq!(collect(&pending), vec![556, 557]);
}

#[test]
fn test_a_cancelled_pending_open_is_dropped() {
    let b = batch(2, &[("FAKE_PENDING_TOKEN", "555"), ("FAKE_PENDING_OPENS", "100000"), ("FAKE_DELAY", ".002")]);
    let pending = b.submit_job(&[555], &request(2), &none()).expect("submit");
    sleep(0.05);
    pending.cancel_job();
    sleep(0.1);
    assert_eq!(collect(&b.submit_job(&[7], &request(3), &none()).expect("submit")), vec![8, 9, 10]);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_a_refused_constraint_is_a_400_that_names_the_cause() {
    for (text, words) in [
        ("constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000", "5 s"),
        ("constraint_limit: the grammar compile exceeds kHelperMemoryBytes = 2 GiB", "2 GiB"),
        ("constraint_compile: the grammar compiler stopped on this schema", "compiler stopped"),
        ("unknown constraint field; check the serve protocol documentation", "Update the engine"),
    ] {
        let b = batch(2, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECT_TEXT", text), ("FAKE_DELAY", ".002")]);
        let peer = b.submit_job(&[1], &request(40), &none()).expect("submit");
        assert_eq!(peer.events.get_timeout(3.0).as_ref().and_then(event_name), Some("token"));
        let event =
            b.submit_job(&[777], &request(8), &none()).expect("submit").events.get_timeout(3.0).expect("an event");
        assert_eq!((event_name(&event), int_of(event.get("status"))), (Some("error"), Some(400)), "{text} {event:?}");
        assert!(event.get("error").and_then(Value::as_str).is_some_and(|e| e.contains(words)), "{text} {event:?}");
        assert_eq!(collect_after(&peer, 2).last(), Some(&41));
        assert!(b.fatal_text().is_none());
    }
}

#[test]
fn test_a_full_compile_queue_is_a_503_not_a_client_error() {
    // The schema is valid: the engine is busy. A 400 tells a client not to retry; a 503 tells it to retry later.
    let text = "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)";
    let b = batch(2, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECT_TEXT", text), ("FAKE_DELAY", ".002")]);
    let event = b.submit_job(&[777], &request(8), &none()).expect("submit").events.get_timeout(3.0).expect("an event");
    assert_eq!((event_name(&event), int_of(event.get("status"))), (Some("error"), Some(503)), "{event:?}");
    assert!(event.get("error").and_then(Value::as_str).is_some_and(|e| e.contains("Retry")), "{event:?}");
    assert_eq!(collect(&b.submit_job(&[7], &request(3), &none()).expect("submit")), vec![8, 9, 10]);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_the_compile_wait_is_bounded() {
    const { assert!(0.0 < COMPILE_POLL_SECONDS && COMPILE_POLL_SECONDS <= 0.05) };
    const { assert!(COMPILE_WAIT_SECONDS >= 60.0) }; // the helper start (60 s) is the longest wait
}

// ---- test_watchdog.py PingTest (context 128, streams 2, output_timeout .3)

fn ping_backend(env: &[(&str, &str)]) -> Started {
    start(fake_options(env))
}

fn logged_ops(scratch: &Scratch, op: &str) -> Vec<Value> {
    let path = scratch.0.join("log");
    if !path.exists() {
        return vec![];
    }
    scratch.read("log").lines().map(v).filter(|c| c.get("op").and_then(Value::as_str) == Some(op)).collect()
}

fn last_event_at(b: &Started) -> f64 {
    lock(&b.shared.watch).last_event_at
}

fn wait_until(seconds: f64, mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs_f64(seconds);
    while Instant::now() < deadline {
        if predicate() {
            return true;
        }
        sleep(0.01);
    }
    predicate()
}

#[test]
fn test_old_engine_gets_no_ping() {
    let scratch = Scratch::new();
    let path = scratch.file("log");
    let b = ping_backend(&[("FAKE_COMMAND_LOG", path.as_str())]);
    assert!(!b.shared.config().ping_op);
    b.with_state(|s| s.ping_idle_seconds = 0.05);
    sleep(0.5);
    assert!(logged_ops(&scratch, "ping").is_empty());
}

#[test]
fn test_ping_engine_is_pinged_when_idle() {
    let scratch = Scratch::new();
    let path = scratch.file("log");
    let b = ping_backend(&[("FAKE_COMMAND_LOG", path.as_str()), ("FAKE_PING", "1")]);
    assert!(b.shared.config().ping_op);
    b.with_state(|s| s.ping_idle_seconds = 0.1);
    let before = last_event_at(&b);
    wait_until(5.0, || logged_ops(&scratch, "ping").len() >= 3);
    let pings = logged_ops(&scratch, "ping");
    assert!(pings.len() >= 3);
    assert!(same(pings.first(), r#"{"op": "ping"}"#));
    assert!(last_event_at(&b) > before);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_a_wrong_ping_reply_is_fatal() {
    let b = ping_backend(&[("FAKE_PING", "1"), ("FAKE_PING_REPLY", "wrong")]);
    b.with_state(|s| s.ping_idle_seconds = 0.05);
    assert!(wait_until(5.0, || b.fatal_text().is_some()));
}

#[test]
fn test_a_request_still_works_with_ping_on() {
    let b = ping_backend(&[("FAKE_PING", "1")]);
    b.with_state(|s| s.ping_idle_seconds = 0.05);
    sleep(0.2);
    assert_eq!(collect(&b.submit_job(&[1], &request(4), &none()).expect("submit")), vec![2, 3, 4, 5]);
}

#[test]
fn test_last_event_at_moves_with_every_engine_line() {
    let b = ping_backend(&[]);
    let first = last_event_at(&b);
    sleep(0.05);
    collect(&b.submit_job(&[1], &request(2), &none()).expect("submit"));
    assert!(last_event_at(&b) > first);
}

#[test]
fn test_awaiting_is_false_when_idle_and_true_during_a_slow_command() {
    let b = ping_backend(&[("FAKE_COMMAND_SECONDS", "1.0")]);
    let awaiting = || lock(&b.shared.watch).awaiting;
    assert!(!awaiting());
    let job = b.submit_job(&[1], &request(2), &none()).expect("submit");
    assert!(wait_until(3.0, awaiting));
    while job.events.get_timeout(10.0).as_ref().and_then(event_name) != Some("done") {}
    sleep(0.1);
    assert!(!awaiting());
}

#[test]
fn test_largest_busy_gap_is_logged_once_per_new_maximum() {
    // The Rust worker writes the line with eprintln (not capturable here): the test checks the recorded maximum,
    // which decides the line (a new largest gap of 1 s or more).
    let b = ping_backend(&[("FAKE_COMMAND_SECONDS", "1.2")]);
    let job = b.submit_job(&[1], &request(2), &none()).expect("submit");
    while job.events.get_timeout(10.0).as_ref().and_then(event_name) != Some("done") {}
    assert!(lock(&b.shared.watch).largest_busy_gap >= 1.0);
}

#[test]
fn test_session_counts() {
    let b = ping_backend(&[]);
    assert_eq!(b.counts(), (0, 2));
}

#[test]
fn test_silence_detail_reports_in_flight_command_without_locking_batch_and_clears_after() {
    let b = ping_backend(&[("FAKE_COMMAND_SECONDS", "1.0")]);
    let detail = || b.shared.silence_detail(b.shared.clock.monotonic());
    assert!(detail().is_none());
    let mut opts = none();
    opts.client_request_id = Some(Value::Str("gw-req-83".into()));
    let job = b.submit_job(&[1, 2, 3], &request(2), &opts).expect("submit");
    let mut seen = String::new();
    assert!(wait_until(3.0, || {
        if let Some(d) = detail() {
            if d.contains("cid=gw-req-83") && d.contains("prompt=3") {
                seen = d;
                return true;
            }
        }
        false
    }));
    assert!(seen.contains("op="), "unexpected detail: {seen}");
    assert!(seen.contains("phase="), "unexpected detail: {seen}");
    while job.events.get_timeout(10.0).as_ref().and_then(event_name) != Some("done") {}
    assert!(wait_until(2.0, || detail().is_none()));
}

// ---- the disk progress of a silent engine (engine_wait.rs)

#[test]
fn both_backends_report_the_disk_progress_of_their_watch() {
    use crate::traits::Backend;
    let (batch, serial) = (ping_backend(&[]), super::serial_tests::serial(32, &[]));
    let backends: [(&dyn Backend, _); 2] = [(&*batch, &batch.shared), (&*serial, &serial.shared)];
    for (backend, shared) in backends {
        assert_eq!(backend.disk_progress_at(), 0.0);
        lock(&shared.watch).disk_progress_at = 5.0;
        assert_eq!(backend.disk_progress_at(), 5.0);
    }
}
