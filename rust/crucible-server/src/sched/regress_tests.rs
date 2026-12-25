//! The backend cases of server/tests/test_serve_regressions.py: request errors, fatal errors, shutdown, the engine
//! error log, and the line limit. Each test names its Python test; [batch] cases run both workers.
use super::backend::{engine_environment, SubmitOptions};
use super::engine_messages::{loggable, KNOWN, PREFIXES};
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::{engine_error_line, int_of, worker_error_line};
use super::serial::{serial_arguments, SerialOptions};
use super::serial_tests::{serial, Serial};
use super::testkit::*;
use crate::request::Request;
use crucible_chat::Value;
use std::collections::BTreeSet;
use std::sync::Arc;

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn range(a: i64, b: i64) -> Vec<i64> {
    (a..b).collect()
}

fn name(event: &Value) -> Option<&str> {
    event.get("event").and_then(Value::as_str)
}

fn error_text(event: &Value) -> &str {
    event.get("error").and_then(Value::as_str).unwrap_or("")
}

/// start_backend(True, streams=..., env=...)
fn batch(streams: i64, context: i64, env: &[(&str, &str)]) -> Started {
    let mut options = fake_options(env);
    options.streams = streams;
    options.context = context;
    options.output_timeout = 30.0;
    start(options)
}

/// One backend of either kind.
enum Either {
    Batch(Started),
    Serial(Serial),
}

impl Either {
    /// start_backend(batch, context=..., env=..., streams=...)
    fn start(batched: bool, streams: i64, context: i64, env: &[(&str, &str)]) -> Either {
        if batched {
            Either::Batch(batch(streams, context, env))
        } else {
            Either::Serial(serial(context, env))
        }
    }

    fn submit(&self, ids: &[i64], request: &Request) -> Result<Arc<SchedJob>, SchedError> {
        match self {
            Either::Batch(b) => b.submit_job(ids, request, &none()),
            Either::Serial(s) => s.submit_job(ids, request, &none()),
        }
    }

    fn shared(&self) -> &super::backend::Shared {
        match self {
            Either::Batch(b) => &b.shared,
            Either::Serial(s) => &s.shared,
        }
    }

    fn close(&self) {
        match self {
            Either::Batch(b) => b.close().expect("close"),
            Either::Serial(s) => s.close().expect("close"),
        }
    }

    fn worker_stopped(&self) -> bool {
        match self {
            Either::Batch(b) => b.worker_done.wait(2.0),
            Either::Serial(s) => s.worker_done.wait(2.0),
        }
    }

    fn fatal(&self) -> bool {
        self.shared().fatal().is_some()
    }

    fn lines(&self) -> Vec<String> {
        match self {
            Either::Batch(b) => b.sink.lines(),
            Either::Serial(s) => s.sink_lines(),
        }
    }
}

fn engine_lines(lines: &[String]) -> Vec<Value> {
    lines.iter().filter_map(|l| l.strip_prefix("crucible_engine_error ")).map(v).collect()
}

/// collect(job, prefix=[first]) after the test read the first token
fn collect_after(job: &SchedJob, first: i64) -> Vec<i64> {
    let mut ids = vec![first];
    loop {
        let Some(event) = job.events.get_timeout(5.0) else { panic!("no event within 5 s after {ids:?}") };
        match name(&event) {
            Some("done") => return ids,
            Some("error") => panic!("error event: {event:?}"),
            _ => ids.push(int_of(event.get("id")).unwrap_or(-1)),
        }
    }
}

fn first_token(job: &SchedJob) -> i64 {
    let event = job.events.get_timeout(3.0).expect("an event");
    assert_eq!(name(&event), Some("token"), "{event:?}");
    int_of(event.get("id")).unwrap_or(-1)
}

fn api_status(result: Result<Arc<SchedJob>, SchedError>) -> (u16, String) {
    match result {
        Err(SchedError::Api(e)) => (e.status, e.message),
        Err(e) => panic!("not an ApiError: {e}"),
        Ok(_) => panic!("the submit was accepted"),
    }
}

#[test]
fn test_batch_request_error_does_not_kill_live_peer_or_worker() {
    let b = batch(2, 128, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_DELAY", ".002")]);
    let peer = b.submit_job(&[1], &request(80), &none()).expect("submit");
    let first = first_token(&peer);
    let bad = b.submit_job(&[777], &request(8), &none()).expect("submit");
    assert_eq!(bad.events.get_timeout(3.0).as_ref().and_then(name), Some("error"));
    assert_eq!(collect_after(&peer, first), range(2, 82));
    assert!(b.fatal_text().is_none());
    assert_eq!(collect(&b.submit_job(&[9], &request(8), &none()).expect("submit")), range(10, 18));
}

#[test]
fn test_batch_open_error_without_a_safe_boundary_stops_all_peers() {
    for mode in [
        "unsafe",
        "missing-field",
        "integer-field",
        "opened-first",
        "duplicate-error",
        "missing-boundary",
        "wrong-boundary",
    ] {
        let b = batch(2, 128, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECTION_MODE", mode), ("FAKE_DELAY", ".002")]);
        let peer = b.submit_job(&[1], &request(80), &none()).expect("submit");
        first_token(&peer);
        let bad = b.submit_job(&[777], &request(8), &none()).expect("submit");
        assert_eq!(bad.events.get_timeout(3.0).as_ref().and_then(name), Some("error"), "{mode}");
        let mut events = vec![];
        loop {
            let event = peer.events.get_timeout(3.0).expect("an event");
            let end = name(&event) == Some("error");
            events.push(event);
            if end {
                break;
            }
        }
        wait_for("closed", || b.shared.closed.is_set());
        assert!(b.fatal_text().is_some(), "{mode}");
        assert!(events.iter().all(|e| name(e) != Some("done")));
        assert_eq!(api_status(b.submit_job(&[9], &request(8), &none())).0, 503);
    }
}

#[test]
fn test_non_open_error_stays_fatal_even_if_marked_recoverable() {
    for op in ["prefill", "verify_step"] {
        let b = batch(2, 128, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_ERROR_OP", op), ("FAKE_DELAY", ".002")]);
        let peer = b.submit_job(&[1], &request(80), &none()).expect("submit");
        first_token(&peer);
        let bad = b.submit_job(&[777], &request(8), &none()).expect("submit");
        while bad.events.get_timeout(3.0).as_ref().and_then(name) != Some("error") {}
        wait_for("closed", || b.shared.closed.is_set());
        assert!(b.fatal_text().is_some(), "{op}");
        wait_for("the engine exits", || b.link.poll().is_some());
    }
}

#[test]
fn test_a_failed_prompt_end_after_the_first_token_ends_the_request_with_an_error() {
    // Lever 3 (#29): the engine publishes the first token, then the prompt end fails; the client gets the token, then
    // an error, never a done event.
    let b = batch(2, 128, &[("FAKE_SETTLE_ERROR", "1")]);
    let job = b.submit_job(&[5], &request(8), &none()).expect("submit");
    let mut events = vec![job.events.get_timeout(3.0).expect("an event")];
    while !matches!(events.last().and_then(name), Some("error" | "done")) {
        events.push(job.events.get_timeout(3.0).expect("an event"));
    }
    assert_eq!((events.first().and_then(name), events.last().and_then(name)), (Some("token"), Some("error")));
    wait_for("closed", || b.shared.closed.is_set());
    assert!(b.fatal_text().is_some());
}

#[test]
fn test_serial_cli_explicit_zero_prefill_reaches_engine() {
    // The CLI part is m2-cli's; the backend part: an explicit --prefill 0 reaches the serial engine arguments.
    let arguments = serial_arguments(&SerialOptions { context: 32, prefill: Some(0), ..SerialOptions::default() });
    let at = arguments.iter().position(|a| a == "--prefill").expect("--prefill");
    assert_eq!(arguments[at + 1], "0");
}

#[test]
fn test_shutdown_delivers_terminal_error_to_waiting_turn() {
    for batched in [false, true] {
        let b = Either::start(
            batched,
            1,
            128,
            &[("FAKE_CONTEXT", "128"), ("FAKE_SLOT_CONTEXTS", "128"), ("FAKE_DELAY", ".003")],
        );
        let live = b.submit(&[1], &request(80)).expect("submit");
        let full = if batched { 30 } else { 32 };
        wait_for("a full queue", || live.events.qsize() == full);
        let waiting = b.submit(&[9], &request(8)).expect("submit");
        b.close();
        assert_eq!(waiting.events.get_timeout(0.1).as_ref().and_then(name), Some("error"), "batch={batched}");
        assert!(b.worker_stopped());
    }
}

#[test]
fn test_shutdown_owns_full_active_waiting_and_queued_jobs() {
    for batched in [false, true] {
        let slots = if batched { 2 } else { 1 };
        let b = Either::start(batched, slots, 128, &[("FAKE_CONTEXT", "128"), ("FAKE_SLOT_CONTEXTS", "128,128")]);
        let live: Vec<_> = (0..slots).map(|i| b.submit(&[1 + i], &request(80)).expect("submit")).collect();
        let full = if batched { 30 } else { 32 };
        wait_for("full queues", || live.iter().all(|j| j.events.qsize() == full));
        let waiting: Vec<_> =
            (0..if batched { 64 } else { 8 }).map(|_| b.submit(&[9], &request(8)).expect("submit")).collect();
        if let Either::Batch(started) = &b {
            wait_for("64 waiting", || started.with_state(|s| s.waiting.len()) == 64);
        }
        let queued: Vec<_> =
            if batched { (0..3).map(|_| b.submit(&[20], &request(8)).expect("submit")).collect() } else { vec![] };
        b.close();
        for job in live.iter().chain(&waiting).chain(&queued) {
            let events = job.events.drain();
            assert_eq!(events.last().and_then(name), Some("error"));
            assert_eq!(events.iter().filter(|e| name(e) == Some("error")).count(), 1);
        }
        assert!(b.worker_stopped());
        if let Either::Batch(started) = &b {
            assert_eq!(started.pending_tokens(), 0);
            started.with_state(|s| assert!(s.active.is_empty() && s.waiting.is_empty()));
            assert!(started.shared.jobs.is_empty());
        }
        b.close();
        assert!(live.iter().chain(&waiting).chain(&queued).all(|j| j.events.is_empty()), "batch={batched}");
    }
}

#[test]
fn test_shutdown_does_not_replace_a_completed_turn() {
    for batched in [false, true] {
        let b = Either::start(batched, 2, if batched { 128 } else { 32 }, &[]);
        let job = b.submit(&[1], &request(1)).expect("submit");
        wait_for("two events", || job.events.qsize() == 2);
        b.close();
        let names: Vec<_> = job.events.drain().iter().map(|e| name(e).map(String::from)).collect();
        assert_eq!(names, vec![Some("token".to_string()), Some("done".to_string())], "batch={batched}");
    }
}

#[test]
fn test_submit_racing_shutdown_never_accepts_an_orphan_job() {
    // The Python test pauses submit inside Job() with a patch; Rust has no such seam. The backend part that remains:
    // a submit after close is a 503, and no job stays owned.
    for batched in [false, true] {
        let b = Either::start(batched, 2, if batched { 128 } else { 32 }, &[]);
        b.close();
        assert_eq!(api_status(b.submit(&[1], &request(8))).0, 503);
        assert!(super::sync::lock(&b.shared().owned).is_empty(), "batch={batched}");
    }
}

#[test]
fn test_batch_engine_error_text_is_logged_with_the_request_id() {
    let text = "prompt token IDs must be in [0,248320)";
    for (mode, recoverable) in [("safe", true), ("unsafe", false)] {
        let b =
            batch(2, 128, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECTION_MODE", mode), ("FAKE_REJECT_TEXT", text)]);
        let event = b.submit_job(&[777], &request(8), &none()).expect("submit").events.get_timeout(3.0).expect("event");
        assert!(name(&event) == Some("error") && !error_text(&event).contains(text));
        if !recoverable {
            wait_for("closed", || b.shared.closed.is_set());
        }
        let lines = engine_lines(&b.sink.lines());
        let expect = format!(r#"{{"request_id": 1, "op": "open", "error": "{text}", "recoverable": {recoverable}}}"#);
        assert!(same(lines.first(), &expect), "{mode}: {lines:?}");
    }
}

const CANARY: &str = "CANARY-serve-api-5519";

#[test]
fn test_engine_error_logs_never_carry_unknown_text() {
    for batched in [false, true] {
        let raw = format!("{CANARY} near a quote");
        let b = Either::start(
            batched,
            2,
            if batched { 128 } else { 32 },
            &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECT_TEXT", &raw)],
        );
        let event = b.submit(&[777], &request(8)).expect("submit").events.get_timeout(3.0).expect("event");
        assert!(name(&event) == Some("error") && !error_text(&event).contains(CANARY));
        let all = b.lines();
        assert!(!all.iter().any(|l| l.contains(CANARY)));
        let lines = engine_lines(&all);
        assert_eq!(lines.len(), 1, "batch={batched}: {all:?}");
        assert_eq!(lines[0].get("error").and_then(Value::as_str), Some("other"));
        assert_eq!(lines[0].get("op").and_then(Value::as_str), Some(if batched { "open" } else { "generate" }));
        assert_eq!(int_of(lines[0].get("error_bytes")), Some(raw.len() as i64));
        let sha = super::digest::sha256_hex(raw.as_bytes());
        assert_eq!(lines[0].get("error_sha256").and_then(Value::as_str), Some(&sha[..16]));
        assert_eq!(
            error_text(&event),
            "The engine rejected this request. The crucible_engine_error line in the server log has the cause."
        );
    }
}

#[test]
fn test_log_engine_errors_logs_the_raw_text_when_asked() {
    // The Python test patches metrics.LOG_ENGINE_TEXT; a Rust test that sets the global flag would race the parallel
    // tests that check the log has no request text, so this test passes the flag to engine_error_line directly.
    let line = engine_error_line(&Value::Int(1), "open", Some(CANARY), true, true);
    let fields = v(line.strip_prefix("crucible_engine_error ").expect("prefix"));
    assert_eq!(fields.get("error").and_then(Value::as_str), Some("other"));
    assert_eq!(fields.get("text").and_then(Value::as_str), Some(CANARY));
    let line = engine_error_line(&Value::Int(1), "open", Some(CANARY), true, false);
    assert!(!line.contains(CANARY));
}

#[test]
fn test_worker_error_line_logs_only_server_messages() {
    let error = SchedError::Other { kind: "KeyError".into(), at: String::new() };
    let line = worker_error_line(&error);
    assert!(!line.contains(CANARY));
    assert!(same(
        Some(&v(line.strip_prefix("crucible_worker_error ").expect("prefix"))),
        r#"{"type": "KeyError", "error": "other", "at": ""}"#
    ));
    // The Python "at" frame (file:line:function of the raise) has no Rust traceback analogue: "at" is the place text
    // that the worker gives.
    let line = worker_error_line(&SchedError::protocol("The engine returned the wrong batch boundary."));
    assert!(line.contains("wrong batch boundary"));
}

#[test]
fn test_engine_error_text_keeps_known_messages_and_short_keys() {
    let same_text = |t: &str| assert_eq!(loggable(Some(t)), t);
    same_text("prompt token IDs must be in [0,248320)");
    same_text("a header copy must restore the donor point");
    same_text("duplicate request field: max_tokens");
    assert_eq!(loggable(Some(&format!("duplicate request field: {CANARY} x"))), "other");
    assert_eq!(loggable(Some("duplicate request field: 248044")), "other"); // a number could be a token ID
    assert_eq!(loggable(None), "other");
    assert_eq!(loggable(Some(&"x".repeat(100000))), "other");
}

#[test]
fn test_start_time_memory_refusal_is_not_logged() {
    let text = concat!(
        "batch memory does not fit: 1 stream at 256,000 context needs 7.9 GiB (8,498,762,752 bytes) of state. ",
        "All of that state is already allocated.\n  free host memory: 8.9 GiB (9,555,148,800 bytes)",
        "\n  free device memory: 8.0 GiB (8,544,751,616 bytes)",
        "\n  start-time reserve: 9.0 GiB (9,663,676,416 bytes): system 8.0 GiB, plans 512.0 MiB, host 512.0 MiB",
        "\n  conversation cache budget: 0.0 GiB (0 bytes)",
        "\nFree memory is at or below the reserve before any new state, so no stream count fits.",
        "\nThe check needs more than 9.0 GiB (9,663,676,416 bytes) free now, 1.0 GiB more than now.",
        "\nStop other memory-heavy programs, if any, or start with a lower --ctx.",
        "\nLargest --ctx at --streams 1: 221,184.",
        "\nThese numbers are text only: Crucible did not change your settings."
    );
    assert_eq!(loggable(Some(text)), "other");
    assert_eq!(loggable(Some("batch memory does not fit: canary-serve-api-5519")), "other");
    assert_eq!(loggable(Some(&format!("batch memory does not fit: {CANARY}"))), "other");
}

// ---- test_engine_messages_cover_the_serve_path: the regular expressions of the Python test, by hand

const THROWS: [&str; 9] = [
    "runtime_error",
    "invalid_argument",
    "logic_error",
    "out_of_range",
    "overflow_error",
    "length_error",
    "RecoverableOpenError",
    "ServeTenantError",
    "",
];

/// The text after `at` up to the next quote, if it has no backslash: [^"\\]* followed by a quote.
fn quoted(text: &str, at: usize) -> Option<(&str, usize)> {
    let rest = &text[at..];
    let end = rest.find(['"', '\\'])?;
    (rest.as_bytes()[end] == b'"').then(|| (&rest[..end], at + end + 1))
}

/// (?:runtime_error|...)\("([^"\\]*)"
fn throw_texts(text: &str, found: &mut BTreeSet<String>) {
    for name in THROWS.iter().filter(|n| !n.is_empty()) {
        let pattern = format!("{name}(\"");
        let mut from = 0;
        while let Some(i) = text[from..].find(&pattern) {
            let at = from + i + pattern.len();
            if let Some((message, _)) = quoted(text, at) {
                found.insert(message.to_string());
            }
            from = at;
        }
    }
    // runtime_error\([^"();]*\?\s*"([^"\\]*)"\s*:\s*"([^"\\]*)"
    let mut from = 0;
    while let Some(i) = text[from..].find("runtime_error(") {
        let start = from + i + "runtime_error(".len();
        from = start;
        let Some(q) = text[start..].find(['"', '(', ')', ';', '?']) else { break };
        if text.as_bytes()[start + q] != b'?' {
            continue;
        }
        let after = text[start + q + 1..].trim_start();
        let at = text.len() - after.len();
        if !after.starts_with('"') {
            continue;
        }
        let Some((first, next)) = quoted(text, at + 1) else { continue };
        let after = text[next..].trim_start();
        let Some(after) = after.strip_prefix(':') else { continue };
        let after = after.trim_start();
        if !after.starts_with('"') {
            continue;
        }
        let at = text.len() - after.len();
        if let Some((second, _)) = quoted(text, at + 1) {
            found.insert(first.to_string());
            found.insert(second.to_string());
        }
    }
}

/// return "([^"\\]* [^"\\]*)";
fn returned_texts(text: &str, found: &mut BTreeSet<String>) {
    let mut from = 0;
    while let Some(i) = text[from..].find("return \"") {
        let at = from + i + "return \"".len();
        from = at;
        if let Some((message, next)) = quoted(text, at) {
            if message.contains(' ') && text[next..].starts_with(';') {
                found.insert(message.to_string());
            }
        }
    }
}

/// (?:ConstraintError\(|constexpr const char\* k[A-Za-z]+Message = )"([^"\\]*)"
fn grammar_texts(text: &str, found: &mut BTreeSet<String>) {
    let mut from = 0;
    while let Some(i) = text[from..].find("ConstraintError(\"") {
        let at = from + i + "ConstraintError(\"".len();
        from = at;
        if let Some((message, _)) = quoted(text, at) {
            found.insert(message.to_string());
        }
    }
    let prefix = "constexpr const char* k";
    let mut from = 0;
    while let Some(i) = text[from..].find(prefix) {
        let at = from + i + prefix.len();
        from = at;
        let letters = text[at..].find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(0);
        let word = &text[at..at + letters];
        let tail = "Message = \"";
        if word.len() > "Message".len() && word.ends_with("Message") && text[at + letters..].starts_with(" = \"") {
            if let Some((message, _)) = quoted(text, at + letters + tail.len() - "Message".len()) {
                found.insert(message.to_string());
            }
        }
    }
}

fn files_with(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files_with(&path, out);
        } else if path.extension().is_some_and(|e| e == "h" || e == "cc") {
            out.push(path);
        }
    }
}

#[test]
fn test_engine_messages_cover_the_serve_path() {
    let root = repo();
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let serve = [
        "engine/serve/serve.h",
        "engine/serve/serve_protocol.h",
        "engine/serve/phase_protocol.h",
        "engine/serve/batched_serve.h",
        "engine/serve/batched_serve_protocol.h",
        "engine/serve/batch_prefix_cache.h",
        "engine/serve/batch_prefix_disk.h",
        "engine/serve/batch_prefix_hooks.h",
        "engine/serve/batch_prefix_restore.h",
        "engine/serve/batch_prefix_save.h",
        "engine/serve/batch_session.h",
        "engine/serve/batch_session_copies.h",
        "engine/serve/batch_session_decode.h",
        "engine/serve/batch_session_hooks.h",
        "engine/serve/batch_session_launch.h",
        "engine/serve/batch_session_open.h",
        "engine/serve/batch_session_prefill.h",
        "engine/serve/batch_session_publish.h",
        "engine/serve/batch_session_slots.h",
        "engine/serve/batch_session_validate.h",
        "engine/serve/batch_spec_accept.h",
        "engine/serve/batch_spec_decoder.h",
        "engine/serve/batch_spec_propose.h",
        "engine/serve/batch_spec_warmup.h",
        "engine/serve/paged_pd_bridge.h",
        "engine/runtime/conversation_admission.h",
        "engine/model/flashnext/multimodal.h",
        "engine/model/flashnext/vision.h",
        "engine/serve/serve_limits.h",
        "engine/serve/serve_settings.h",
        "engine/serve/batched_serve_settings.h",
        "engine/runtime/prefill_checkpoints.h",
        "engine/engine.hip",
        "engine/runtime/draft_policy.h",
    ];
    let mut found = BTreeSet::new();
    for name in serve {
        throw_texts(&read(name), &mut found);
    }
    let validators = [
        "engine/runtime/sampling.h",
        "engine/runtime/batch_contract.h",
        "engine/runtime/batch_admission.h",
        "engine/runtime/batch_spec_contract.h",
        "engine/runtime/retained_prefix.h",
        "engine/serve/batch_prefix_cache.h",
        "engine/serve/batch_prefix_disk.h",
        "engine/serve/batch_prefix_hooks.h",
        "engine/serve/batch_prefix_restore.h",
        "engine/serve/batch_prefix_save.h",
        "engine/serve/batch_spec_accept.h",
        "engine/serve/batch_spec_decoder.h",
        "engine/serve/batch_spec_propose.h",
        "engine/serve/batch_spec_warmup.h",
        "engine/serve/batched_serve.h",
        "engine/serve/paged_pd_bridge.h",
    ];
    for name in validators {
        returned_texts(&read(name), &mut found);
    }
    assert!(found.contains("temperature must be finite and nonnegative"));
    let known: BTreeSet<String> = KNOWN.iter().map(|s| s.to_string()).collect();
    let prefixes: BTreeSet<String> = PREFIXES.iter().map(|s| s.to_string()).collect();
    let unlogged: BTreeSet<String> = ["duplicate image field: ".to_string()].into();
    let extra: BTreeSet<String> = found.difference(&known).filter(|m| !prefixes.contains(*m)).cloned().collect();
    assert_eq!(extra, unlogged);
    let mut paths = vec![root.join("engine/engine.hip")];
    files_with(&root.join("engine"), &mut paths);
    let mut everything = BTreeSet::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        throw_texts(&text, &mut everything);
        returned_texts(&text, &mut everything);
        grammar_texts(&text, &mut everything);
    }
    let missing: BTreeSet<String> = known.difference(&everything).cloned().collect();
    assert!(missing.iter().all(|m| m == "std::bad_alloc"), "{missing:?}");
}

#[test]
fn test_batch_worker_failure_logs_its_cause() {
    let b = batch(2, 128, &[("FAKE_REJECT_TOKEN", "777"), ("FAKE_REJECTION_MODE", "wrong-boundary")]);
    b.submit_job(&[777], &request(8), &none()).expect("submit").events.get_timeout(3.0);
    wait_for("closed", || b.shared.closed.is_set());
    let worker: Vec<_> = b.sink.lines().into_iter().filter(|l| l.starts_with("crucible_worker_error ")).collect();
    assert_eq!(worker.len(), 1);
    assert!(worker[0].contains("wrong batch boundary"), "{worker:?}");
}

#[test]
fn test_a_request_above_the_engine_line_limit_fails_alone() {
    // The Python test patches ENGINE_LINE_BYTES to 2000; here the fake engine reports line_bytes 2000.
    for batched in [false, true] {
        let env = [("FAKE_LINE_LIMIT", "2000"), ("FAKE_CONTEXT", "4096"), ("FAKE_SLOT_CONTEXTS", "4096,4096")];
        let b = Either::start(batched, 2, 4096, &env);
        let peer = b.submit(&[1], &request(40)).expect("submit");
        first_token(&peer);
        let (status, message) = api_status(b.submit(&range(1, 700), &request(8)));
        assert!(status == 413 && message.contains("too large") && message.len() < 200);
        assert!(!b.fatal());
        assert_eq!(collect_after(&peer, 2).len(), 40);
        assert_eq!(collect(&b.submit(&[9], &request(8)).expect("submit")), range(10, 18), "batch={batched}");
    }
}

#[test]
fn test_the_engine_line_limit_matches_the_engine_source() {
    let root = repo().join("engine/serve");
    let source = std::fs::read_to_string(root.join("serve_line.h")).expect("serve_line.h");
    assert!(source.contains("inline constexpr size_t kServeLineFloorBytes = size_t(2) << 20;"));
    assert_eq!(super::backend::ENGINE_LINE_BYTES, 2 * 1024 * 1024);
    let serve = std::fs::read_to_string(root.join("serve.h")).expect("serve.h");
    assert!(!(source + &serve).contains("kServeVisionLine"));
}

#[test]
fn test_a_vision_engine_has_the_text_line_limit() {
    for batched in [false, true] {
        let env = [("FAKE_LINE_LIMIT", "4000"), ("FAKE_CONTEXT", "4096"), ("FAKE_SLOT_CONTEXTS", "4096,4096")];
        let vision = vec!["--vision".to_string(), "1".to_string()];
        let b = if batched {
            let mut options = fake_options(&env);
            options.context = 4096;
            options.output_timeout = 30.0;
            options.engine_options = vision;
            Either::Batch(start(options))
        } else {
            Either::Serial(super::serial_tests::serial_with(4096, &env, |o| o.engine_options = vision))
        };
        assert_eq!(collect(&b.submit(&range(1, 300), &request(8)).expect("submit")).len(), 8);
        assert!(!b.fatal());
        assert_eq!(api_status(b.submit(&range(1, 1200), &request(8))).0, 413);
        assert!(!b.fatal(), "batch={batched}");
    }
}

#[test]
fn test_serve_never_passes_capture_switches_to_the_engine() {
    // The stderr warning has no capture seam in Rust (eprintln); the environment rule is the backend part.
    let environ: super::backend::Environ =
        [("CRUCIBLE_QSA_CAPTURE_DIR", "/tmp/x"), ("CRUCIBLE_QSA_CAPTURE_AT", "3"), ("CRUCIBLE_PROFILE", "1")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
    let (seen, _) = engine_environment(&environ, None);
    assert!(!seen.contains_key("CRUCIBLE_QSA_CAPTURE_DIR") && !seen.contains_key("CRUCIBLE_QSA_CAPTURE_AT"));
    assert_eq!(seen.get("CRUCIBLE_PROFILE").map(String::as_str), Some("1"));
}

#[test]
fn test_serial_slow_reader_cannot_stall_other_clients() {
    // RA-6: a stream that stops reading filled its queue and held the serial worker. Its output now stops instead.
    let b = serial(128, &[("FAKE_DELAY", "0.001"), ("FAKE_CONTEXT", "128")]);
    b.shared.config_mut().output_timeout_seconds = 0.3;
    let slow = b.submit_job(&[1], &request(32 + 40), &none()).expect("submit");
    let began = std::time::Instant::now();
    assert_eq!(collect(&b.submit_job(&[9], &request(8), &none()).expect("submit")), range(10, 18));
    assert!(began.elapsed().as_secs_f64() < 3.0);
    let mut events: Vec<Value> = vec![];
    while !matches!(events.last().and_then(name), Some("done" | "error")) {
        events.push(slow.events.get_timeout(3.0).expect("an event"));
    }
    assert!(same(events.last(), r#"{"event": "error", "error": "The output consumer timed out. Retry the request."}"#));
    assert!(slow.is_cancelled());
}
