//! Integration tests of the serial EngineBackend on the Python fake engine (tests/fake_engine.py): the cases
//! of server/tests/test_backend.py and the serial cases of test_backend_paths.py. Each test names its Python test.
use super::backend::{os_environ, EngineConfig, PixelStore, Shared, SubmitOptions};
use super::clock::Clock;
use super::error::{SchedError, SchedResult};
use super::job::{PixelFiles, SchedJob};
use super::lines::{int_of, CaptureSink, LineSink};
use super::link::EngineLink;
use super::serial::{
    payload_line, send_unless_cancelled, serial_submit, serial_work, EngineBackend, SerialOptions,
};
use super::sync::{lock, BoundedQueue, Event};
use super::testkit::*;
use crate::error::Fail;
use crate::traits::Backend;
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

fn none() -> SubmitOptions {
    SubmitOptions::new()
}

fn range(a: i64, b: i64) -> Vec<i64> {
    (a..b).collect()
}

/// EngineBackend("unused", "unused", context) on fake_engine.py with these FAKE_* variables.
fn serial_options(context: i64, env: &[(&str, &str)]) -> SerialOptions {
    let mut environ = os_environ();
    environ.retain(|k, _| !k.starts_with("FAKE_") && k != "CRUCIBLE_LOG_PREFIX_CACHE");
    for (k, val) in env {
        environ.insert(k.to_string(), val.to_string());
    }
    let fake = repo().join("tests/fake_engine.py");
    SerialOptions {
        context,
        environ: Some(environ),
        launcher: Some(vec![python(), fake.to_string_lossy().to_string()]),
        sink: Some(Arc::new(CaptureSink::default())),
        ..SerialOptions::default()
    }
}

pub(super) struct Serial(Arc<EngineBackend>, Arc<CaptureSink>);

impl Serial {
    /// The lines that the backend wrote (metrics.emit).
    pub(super) fn sink_lines(&self) -> Vec<String> {
        self.1.lines()
    }
}

impl std::ops::Deref for Serial {
    type Target = EngineBackend;
    fn deref(&self) -> &EngineBackend {
        &self.0
    }
}

impl Drop for Serial {
    fn drop(&mut self) {
        if let Err(e) = self.0.close() {
            eprintln!("close: {e}");
        }
        // tearDown: the engine has exited.
        if self.0.link.poll().is_none() {
            eprintln!("the engine still runs after close");
        }
    }
}

pub(super) fn serial(context: i64, env: &[(&str, &str)]) -> Serial {
    serial_with(context, env, |_| {})
}

/// serial() with a change of the options.
pub(super) fn serial_with(context: i64, env: &[(&str, &str)], change: impl FnOnce(&mut SerialOptions)) -> Serial {
    let mut options = serial_options(context, env);
    let sink = Arc::new(CaptureSink::default());
    options.sink = Some(sink.clone());
    change(&mut options);
    match EngineBackend::start(options) {
        Ok(b) => Serial(b, sink),
        Err(e) => panic!("start: {e}"),
    }
}

fn request_full(body: &str) -> crate::request::Request {
    request_kind(body, "completion")
}

/// The request of test_backend.py: max_tokens 8 with the default speculation.
fn plain(max_tokens: i64) -> crate::request::Request {
    request_full(&format!(r#"{{"prompt": "x", "max_tokens": {max_tokens}}}"#))
}

// ---- test_backend.py

#[test]
fn test_fifo_requests_and_reset() {
    let b = serial(32, &[]);
    let jobs: Vec<_> = [1, 9, 1].iter().map(|id| b.submit_job(&[*id], &plain(8), &none()).expect("submit")).collect();
    assert_eq!(collect(&jobs[0]), range(2, 10));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    assert_eq!(collect(&jobs[2]), range(2, 10));
}

#[test]
fn test_disconnect_drains_before_next_request() {
    let b = serial(32, &[]);
    let cancelled = b.submit_job(&[1], &plain(8), &none()).expect("submit");
    assert!(cancelled.events.get_timeout(5.0).is_some());
    cancelled.cancel_job();
    let next = b.submit_job(&[9], &plain(8), &none()).expect("submit");
    assert_eq!(collect(&next), range(10, 18));
}

#[test]
fn test_sampling_options_reach_the_engine() {
    let b = serial(32, &[]);
    let r = request_full(
        r#"{"prompt": "x", "max_tokens": 8, "temperature": 0.7, "top_k": 50, "top_p": 0.9, "min_p": 0.05, "seed": 18446744073709551615}"#,
    );
    let job = b.submit_job(&[1], &r, &none()).expect("submit");
    for (key, value) in
        [("temperature", "0.7"), ("top_k", "50"), ("top_p", "0.9"), ("min_p", "0.05"), ("seed", "18446744073709551615")]
    {
        assert!(same(job.payload.get(key), value), "{key}: {:?}", job.payload.get(key));
    }
    collect(&job);
}

#[test]
fn test_decode_defaults_and_off_switches_reach_engine() {
    let b = serial(32, &[]);
    let cases = [
        (r#""#, [("spec", "7"), ("draft_q", "0.3"), ("draft_head", "\"64k\""), ("mtp_prefix", "4096")], None),
        (
            r#", "spec": 0, "draft_q": 0, "draft_head": "full", "mtp_prefix": 0, "draft_adapt": 0"#,
            [("spec", "0"), ("draft_q", "0"), ("draft_head", "\"full\""), ("mtp_prefix", "0")],
            Some("0"),
        ),
    ];
    for (extra, expected, adapt) in cases {
        let job = b
            .submit_job(&[1], &request_full(&format!(r#"{{"prompt": "x", "max_tokens": 8{extra}}}"#)), &none())
            .expect("submit");
        for (key, value) in expected {
            assert!(same(job.payload.get(key), value), "{key}: {:?}", job.payload.get(key));
        }
        match adapt {
            Some(value) => assert!(same(job.payload.get("draft_adapt"), value)),
            None => assert!(job.payload.get("draft_adapt").is_none()),
        }
        collect(&job);
    }
}

#[test]
fn test_context_preflight() {
    let b = serial(32, &[]);
    assert!(matches!(b.submit_job(&[1; 32], &plain(8), &none()), Err(SchedError::Api(_))));
}

// ---- test_backend_paths.py (serial cases)

#[test]
fn test_cancelled_waiter_never_reaches_engine_and_releases_admission() {
    // [batch=False]
    let scratch = Scratch::new();
    let log = scratch.file("commands.jsonl");
    let b = serial(128, &[("FAKE_DELAY", ".002"), ("FAKE_REQUEST_LOG", &log), ("FAKE_CONTEXT", "128")]);
    let first = b.submit_job(&[1], &request(80), &none()).expect("submit");
    wait_for("32 queued events", || first.events.qsize() == 32);
    let cancelled = b.submit_job(&[50], &request(8), &none()).expect("submit");
    cancelled.cancel_job();
    let peer = b.submit_job(&[9], &request(8), &none()).expect("submit");
    // The first job blocks on output. Both followers still occupy the queue until the worker drains it.
    assert_eq!(b.shared.request_load(), (1, 2));
    first.cancel_job();
    assert_eq!(collect(&peer), range(10, 18));
    let ids: Vec<Value> = scratch.read("commands.jsonl").lines().map(v).filter_map(|r| r.get("ids").cloned()).collect();
    assert_eq!(ids.len(), 2);
    assert!(same(ids.first(), "[1]") && same(ids.get(1), "[9]"));
    assert!(cancelled.events.is_empty());
    wait_for("idle worker", || b.shared.request_load() == (0, 0));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_midstream_disconnect_keeps_next_session_exact() {
    // [batch=False], the backend half (the writer errors belong to the handler tests).
    let b = serial(32, &[("FAKE_DELAY", ".002")]);
    let job = b.submit_job(&[1], &request(8), &none()).expect("submit");
    for _ in 0..2 {
        assert!(job.events.get_timeout(3.0).is_some());
    }
    job.cancel_job();
    assert_eq!(collect(&b.submit_job(&[90], &request(8), &none()).expect("submit")), range(91, 99));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_serial_request_rejection_does_not_poison_next_turn() {
    let b = serial(32, &[("FAKE_REJECT_TOKEN", "777")]);
    let bad = b.submit_job(&[777], &request(8), &none()).expect("submit");
    let event = bad.events.get_timeout(3.0).expect("an event");
    assert!(
        same(
            Some(&event),
            r#"{"event": "error", "error": "The engine rejected this request. The crucible_engine_error line in the server log has the cause."}"#
        ),
        "{event:?}"
    );
    assert_eq!(collect(&b.submit_job(&[9], &request(8), &none()).expect("submit")), range(10, 18));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_serial_metrics_stamp_every_token_and_usage() {
    let mut options = serial_options(32, &[]);
    options.conversation_cache_mib = 8;
    options.prefill = Some(16);
    let b = Serial(EngineBackend::start(options).expect("start"), Arc::new(CaptureSink::default()));
    let n = b.engine_arguments.len();
    assert_eq!(b.engine_arguments[n - 4..], ["--conversation-cache-mib", "8", "--prefill", "16"]);
    let job = b
        .submit_job(
            &[1],
            &request_full(r#"{"prompt": "x", "max_tokens": 2, "spec": 0, "crucible_metrics": true}"#),
            &none(),
        )
        .expect("submit");
    let events: Vec<Value> = (0..3).map(|_| job.events.get_timeout(3.0).expect("event")).collect();
    let kinds: Vec<&str> = events.iter().filter_map(|e| e.get("event").and_then(Value::as_str)).collect();
    assert_eq!(kinds, vec!["token", "token", "done"]);
    assert!(num(events[0].get("crucible_t")) <= num(events[1].get("crucible_t")));
    let m = events[2].get("crucible_metrics").expect("crucible_metrics");
    let f = |k: &str| num(m.get(k)).unwrap_or_else(|| panic!("{k}"));
    assert!(f("t_submit") <= f("t_admit") && f("t_admit") <= f("t_first_token") && f("t_first_token") <= f("t_done"));
    assert_eq!(int_of(m.get("completion_tokens")), Some(2));
}

#[test]
fn test_bad_serial_handshake_stops_the_child() {
    for mode in ["wrong-context", "invalid-json", "oversized", "exit"] {
        let scratch = Scratch::new();
        let pid_file = scratch.file("pid");
        let fake = repo().join("tests/fake_engine.py").to_string_lossy().to_string();
        let mut options = serial_options(32, &[("FAKE_ENGINE_MODE", mode)]);
        // The child writes its pid, then becomes the fake engine (exec keeps the pid).
        let script = format!("import os, sys\nopen({pid_file:?}, 'w').write(str(os.getpid()))\nos.execv(sys.executable, [sys.executable, {fake:?}])");
        options.launcher = Some(vec![python(), "-c".into(), script]);
        let started = EngineBackend::start(options);
        assert!(matches!(&started, Err(e) if e.is_runtime_error()), "{mode}: {:?}", started.as_ref().err());
        let pid: i32 = scratch.read("pid").trim().parse().expect("pid");
        // SAFETY: signal 0 only checks that the process exists; close() has reaped the child.
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        assert!(!alive, "{mode}: the child still runs");
    }
}

/// The client and the health state name the exit of the engine, not the error that it caused in the worker.
#[test]
fn a_killed_serial_engine_keeps_its_stop_cause() {
    let b = serial(128, &[("FAKE_CONTEXT", "128"), ("FAKE_DELAY", "0.05")]);
    let job = b.submit_job(&[1], &request(100), &none()).expect("submit");
    job.events.get_timeout(5.0).expect("a token");
    let pid = b.link.pid().expect("pid");
    // SAFETY: the child of this test.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    let error = loop {
        let event = job.events.get_timeout(5.0).expect("an end");
        if let Some(error) = event.get("error").and_then(Value::as_str) {
            break error.to_string();
        }
    };
    assert_eq!(error, super::link::ENGINE_STOPPED);
    assert_eq!(b.fatal_text().as_deref(), Some(super::link::ENGINE_STOPPED));
}

#[test]
fn test_unexpected_serial_protocol_event_is_fatal_and_rejects_later_work() {
    let b = serial(32, &[("FAKE_ENGINE_MODE", "unexpected-event")]);
    let event = b.submit_job(&[1], &request(8), &none()).expect("submit").events.get_timeout(3.0).expect("event");
    assert_eq!(event.get("event").and_then(Value::as_str), Some("error"));
    assert!(event.get("error").and_then(Value::as_str).unwrap_or("").contains("Restart"));
    assert!(matches!(b.submit_job(&[9], &request(8), &none()), Err(SchedError::Api(e)) if e.status == 503));
}

#[test]
fn test_serial_queue_limits_and_shutdown_reject_without_enqueue() {
    let mut shared = Shared::new(
        EngineConfig { context: 32, ..Default::default() },
        Arc::new(super::clock::SystemClock),
        Arc::new(CaptureSink::default()),
    );
    shared.jobs = BoundedQueue::new(1);
    serial_submit(&shared, &[1], &request(8), &none()).expect("submit");
    let full = serial_submit(&shared, &[9], &request(8), &none());
    assert!(
        matches!(&full, Err(SchedError::Api(e)) if e.status == 503 && e.message.contains("queue is full")),
        "{:?}",
        full.err()
    );
    assert_eq!(shared.jobs.qsize(), 1);
    shared.closed.set();
    assert!(
        matches!(serial_submit(&shared, &[9], &request(8), &none()), Err(SchedError::Api(e)) if e.message.contains("not available"))
    );
    assert!(
        matches!(serial_submit(&shared, &[], &request(8), &none()), Err(SchedError::Api(e)) if e.message.contains("fit"))
    );
}

fn chat(thinking: bool) -> crate::request::Request {
    request_kind(
        &format!(
            r#"{{"messages": [{{"role": "user", "content": "x"}}], "max_tokens": 2, "enable_thinking": {thinking}}}"#
        ),
        "chat",
    )
}

#[test]
fn test_thinking_turns_guard_their_replay_tail() {
    let b = serial(32, &[]);
    let guarded = b.submit_job(&[1], &chat(true), &none()).expect("submit");
    let plain = b.submit_job(&[2], &chat(false), &none()).expect("submit");
    assert!(same(guarded.payload.get("cache_tail"), "\"guard\""));
    assert!(plain.payload.get("cache_tail").is_none());
    collect(&guarded);
    collect(&plain);
}

#[test]
fn test_cache_tail_guard_needs_engine_support() {
    let b = serial(32, &[("FAKE_NO_CACHE_TAIL", "1")]);
    let job = b.submit_job(&[1], &chat(true), &none()).expect("submit");
    assert!(job.payload.get("cache_tail").is_none());
    collect(&job);
}

#[test]
fn test_serial_session_counts() {
    // session_counts(): (1 if self.owned_jobs else 0, 1)
    let b = serial(32, &[("FAKE_DELAY", ".01")]);
    assert_eq!(b.counts(), (0, 1));
    let job = b.submit_job(&[1], &request(8), &none()).expect("submit");
    assert_eq!(b.counts(), (1, 1));
    collect(&job);
    wait_for("no owned job", || b.counts() == (0, 1));
}

#[test]
fn test_serial_prefix_cache_logging_opt_in_and_default_off() {
    let off = serial(32, &[]);
    let j0 = off.submit_job(&[1, 2, 3, 4], &request(2), &none()).expect("submit off");
    collect(&j0);
    assert!(
        !off.sink_lines().iter().any(|l| l.starts_with("crucible_prefix_cache ")),
        "default off must emit no prefix cache line: {:?}",
        off.sink_lines()
    );

    let on = serial(32, &[("CRUCIBLE_LOG_PREFIX_CACHE", "1")]);
    let mut opts = none();
    opts.client_request_id = Some(Value::str("serial-sess-1"));
    let j1 = on.submit_job(&[1, 2, 3, 4], &request(2), &opts).expect("submit on");
    collect(&j1);
    let lines: Vec<String> =
        on.sink_lines().into_iter().filter(|l| l.starts_with("crucible_prefix_cache ")).collect();
    assert_eq!(lines.len(), 1, "expected 1 serial prefix cache line, got {:?}", on.sink_lines());
    assert!(lines[0].contains(r#""client_request_id": "serial-sess-1""#), "{}", lines[0]);
    assert!(lines[0].contains(r#""prompt_tokens": 4"#), "{}", lines[0]);
    assert!(lines[0].contains(r#""cache_control": "auto""#), "{}", lines[0]);
}

// ---- a client that leaves before the engine has its request

/// Counts the pixel files that the backend wrote and removed.
#[derive(Clone, Default)]
struct CountedPixels {
    written: Arc<AtomicUsize>,
    removed: Arc<AtomicUsize>,
}

impl PixelFiles for CountedPixels {
    fn paths(&self) -> Vec<String> {
        vec!["unused".into()]
    }
    fn remove(&self) {
        self.removed.fetch_add(1, Ordering::SeqCst);
    }
}

impl PixelStore for CountedPixels {
    fn write(&self, images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>> {
        self.written.fetch_add(images.len(), Ordering::SeqCst);
        Ok(Box::new(self.clone()))
    }
}

/// A request with one image, and its submit options.
fn request_with_image() -> (crate::request::Request, Dict) {
    let mut with_image = request(3);
    with_image.images = vec![crate::vision::VisionImage {
        width: 32,
        height: 32,
        rgb: Arc::from(vec![0u8; 32 * 32 * 3]),
        digest: "abc".into(),
        unit: crate::vision::UNIT,
        row_end: false,
        downsample_ratio: 0,
    }];
    (with_image, crate::dict! {"image_offsets" => Value::List(vec![Value::Int(0)])})
}

/// The prompt IDs of each line that the fake engine read.
fn sent_ids(scratch: &Scratch) -> Vec<Value> {
    scratch.read("commands.jsonl").lines().map(v).filter_map(|r| r.get("ids").cloned()).collect()
}

#[test]
fn a_submit_of_a_client_that_left_never_enters_the_serial_queue() {
    let scratch = Scratch::new();
    let log = scratch.file("commands.jsonl");
    let pixels = CountedPixels::default();
    let b = serial_with(32, &[("FAKE_REQUEST_LOG", &log)], |o| o.pixels = Some(Arc::new(pixels.clone())));
    let (with_image, options) = request_with_image();
    // The backend looks at the client before it builds the job, and again before the queue takes the job.
    for leaves_at in [1, 2] {
        let mut looks = 0;
        let mut gone = || {
            looks += 1;
            looks >= leaves_at
        };
        let submitted = b.submit_checked(&[50], &with_image, &options, &mut gone);
        assert!(matches!(submitted, Err(Fail::Gone(_))), "look {leaves_at}");
        assert_eq!(b.shared.request_load(), (0, 0));
        assert_eq!(pixels.written.load(Ordering::SeqCst), leaves_at - 1);
        assert_eq!(pixels.removed.load(Ordering::SeqCst), leaves_at - 1);
    }
    let stays = b.submit_checked(&[9], &request(3), &Dict::new(), &mut || false).expect("submit");
    assert_eq!(collect(&b.shared.find_job(&stays).expect("a job of this backend")), range(10, 13));
    let ids = sent_ids(&scratch);
    assert!(ids.len() == 1 && same(ids.first(), "[9]"), "{ids:?}");
}

#[test]
fn a_continuation_of_a_client_that_left_never_reaches_the_serial_engine() {
    let scratch = Scratch::new();
    let log = scratch.file("commands.jsonl");
    let pixels = CountedPixels::default();
    let b = serial_with(32, &[("FAKE_REQUEST_LOG", &log)], |o| o.pixels = Some(Arc::new(pixels.clone())));
    let (with_image, options) = request_with_image();
    let first = b.submit(&[5], &request(3), &Dict::new()).expect("submit");
    let first_job = b.shared.find_job(&first).expect("a job of this backend");
    for leaves_at in [1, 2] {
        let mut looks = 0;
        let mut gone = || {
            looks += 1;
            looks >= leaves_at
        };
        let next = b.continue_job_checked(&first, &[50], &with_image, &options, &mut gone);
        assert!(matches!(next, Err(Fail::Gone(_))), "look {leaves_at}");
        assert_eq!(pixels.written.load(Ordering::SeqCst), leaves_at - 1);
        assert_eq!(pixels.removed.load(Ordering::SeqCst), leaves_at - 1);
    }
    let next = b.continue_job_checked(&first, &[9], &request(3), &Dict::new(), &mut || false).expect("continue");
    let next = b.shared.find_job(&next).expect("a job of this backend");
    assert!(next.after.as_ref().is_some_and(|after| Arc::ptr_eq(after, &first_job)) && first_job.is_cancelled());
    assert_eq!(collect(&next), range(10, 13));
    let ids = sent_ids(&scratch);
    assert!(same(ids.last(), "[9]") && !ids.iter().any(|ids| same(Some(ids), "[50]")), "{ids:?}");
}

/// An engine that answers each request with two tokens and a done event.
#[derive(Default)]
struct TwoTokenLink {
    sent: Mutex<Vec<String>>,
    events: Mutex<VecDeque<Value>>,
    /// The client of this job leaves when the engine makes its second token.
    leaves: Mutex<Option<Arc<SchedJob>>>,
}

impl EngineLink for TwoTokenLink {
    fn send(&self, line: &str) -> SchedResult<()> {
        lock(&self.sent).push(line.into());
        let answer = [r#"{"event":"token","id":1}"#, r#"{"event":"token","id":2}"#, r#"{"event":"done"}"#];
        lock(&self.events).extend(answer.map(v));
        Ok(())
    }
    fn recv(&self, _timeout: f64) -> Option<Value> {
        let event = lock(&self.events).pop_front();
        if event.as_ref().and_then(|e| int_of(e.get("id"))) == Some(2) {
            if let Some(job) = lock(&self.leaves).take() {
                job.cancel_job();
            }
        }
        event
    }
    fn pid(&self) -> Option<u32> {
        None
    }
    fn poll(&self) -> Option<i64> {
        None
    }
    fn wait(&self, _timeout: f64) -> Option<i64> {
        None
    }
    fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
        Ok(())
    }
    fn join_reader(&self, _timeout: f64) -> bool {
        true
    }
}

/// The client of this job leaves at the next read of the clock.
#[derive(Default)]
struct LeavingClock(Mutex<Option<Arc<SchedJob>>>);

impl Clock for LeavingClock {
    fn monotonic(&self) -> f64 {
        if let Some(job) = lock(&self.0).take() {
            job.cancel_job();
        }
        0.0
    }
}

/// Runs the worker on two jobs, the second with the ID 9, until the second has its done event. Returns the two jobs.
fn run_two_jobs(
    clock: &Arc<LeavingClock>,
    link: &Arc<TwoTokenLink>,
    prepare: impl FnOnce(&Arc<SchedJob>),
) -> [Arc<SchedJob>; 2] {
    let shared = Arc::new(Shared::new(EngineConfig::default(), clock.clone(), Arc::new(CaptureSink::default())));
    let jobs = [50, 9].map(|id| serial_submit(&shared, &[id], &request(2), &none()).expect("submit"));
    prepare(&jobs[0]);
    let worker = std::thread::spawn({
        let (shared, link) = (shared.clone(), link.clone());
        move || serial_work(&shared, link.as_ref(), &Arc::new(Event::new()))
    });
    wait_for("an idle worker", || shared.request_load() == (0, 0));
    shared.close_jobs();
    worker.join().expect("the worker ends");
    assert!(shared.fatal().is_none());
    jobs
}

fn kinds(job: &SchedJob) -> Vec<String> {
    std::iter::from_fn(|| job.events.get_nowait())
        .map(|event| event.get("event").and_then(Value::as_str).unwrap_or("").to_string())
        .collect()
}

#[test]
fn a_job_that_ends_before_the_send_never_reaches_the_serial_engine() {
    let (clock, link) = (Arc::new(LeavingClock::default()), Arc::new(TwoTokenLink::default()));
    // The worker reads the clock after it took the job and before it sends the line.
    let [left, stays] = run_two_jobs(&clock, &link, |job| *lock(&clock.0) = Some(job.clone()));
    assert!(left.is_cancelled() && kinds(&left).is_empty());
    assert_eq!(kinds(&stays), ["token", "token", "done"]);
    let sent = lock(&link.sent);
    assert!(sent.len() == 1 && sent[0].contains("[9]"), "{sent:?}");
}

/// The worker makes the line of a job that has none. A cancel in this time must stop the send.
#[test]
fn a_job_cancelled_after_its_line_is_ready_never_reaches_the_serial_engine() {
    let (clock, log) = (Arc::new(LeavingClock::default()), Arc::new(CaptureSink::default()));
    let shared = Shared::new(EngineConfig::default(), clock, log);
    let prepared = serial_submit(&shared, &[50], &request(2), &none()).expect("submit");
    let encoded = SchedJob::new(super::job::payload(&[50], 2));
    for (job, owned) in [(prepared, false), (encoded, true)] {
        let link = TwoTokenLink::default();
        let line = || payload_line(&job).expect("a line");
        assert_eq!(matches!(line(), Cow::Owned(_)), owned);
        assert!(send_unless_cancelled(&link, &job, line()).expect("send"));
        assert!(lock(&link.sent).len() == 1 && lock(&link.sent)[0].contains("[50]"));

        let late = line();
        job.cancel_job();
        assert!(!send_unless_cancelled(&link, &job, late).expect("no send"));
        assert_eq!(lock(&link.sent).len(), 1);
    }
}

/// The engine protocol has no cancel line, so the worker reads the events of the job to their end.
#[test]
fn a_job_cancelled_during_its_run_gets_no_more_events() {
    let (clock, link) = (Arc::new(LeavingClock::default()), Arc::new(TwoTokenLink::default()));
    let [left, stays] = run_two_jobs(&clock, &link, |job| *lock(&link.leaves) = Some(job.clone()));
    assert_eq!(kinds(&left), ["token"]);
    assert_eq!(kinds(&stays), ["token", "token", "done"]);
    assert_eq!(lock(&link.sent).len(), 2);
}
