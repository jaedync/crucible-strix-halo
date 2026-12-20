//! Integration tests on the Python fake engine: the batch cases of server/tests/test_backend_paths.py, the
//! test_backend_close_pipe.py cases and the backend cases of test_memory_fit.py. Each test names its Python test.
use super::backend::{EngineConfig, Shared, SubmitOptions};
use super::batch_backend::{plan, BatchOptions, BatchedEngineBackend};
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::int_of;
use super::link::{EngineLink, ScriptLink};
use super::testkit::*;
use crucible_chat::Value;
use std::sync::atomic::Ordering;
use std::sync::Arc;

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

/// The fixture teardown: cancel every job, close, and check that the engine has exited.
fn teardown(b: &Started, jobs: &[&Arc<SchedJob>]) {
    for job in jobs {
        job.cancel_job();
    }
    b.close().expect("close");
    assert!(b.worker_done.wait(2.0));
    assert!(b.link.poll().is_some());
}

/// collect() of test_backend_paths.py: events within 3 s.
fn collect3(job: &SchedJob) -> Vec<i64> {
    collect(job)
}

fn request_id(job: &SchedJob) -> Option<i64> {
    int_of(job.turn_get("request_id").as_ref())
}

fn turn_f64(job: &SchedJob, key: &str) -> f64 {
    num(job.turn_get(key).as_ref()).unwrap_or_else(|| panic!("turn {key}"))
}

#[test]
fn test_cancelled_waiter_never_reaches_engine_and_releases_admission() {
    // [batch=True]; the serial case is in the serial tests.
    let scratch = Scratch::new();
    let log = scratch.file("commands.jsonl");
    let b = batch(1, &[("FAKE_DELAY", ".002"), ("FAKE_COMMAND_LOG", &log), ("FAKE_SLOT_CONTEXTS", "128")]);
    let first = b.submit_job(&[1], &request(80), &none()).expect("submit");
    wait_for("30 queued events", || first.events.qsize() == 30);
    let cancelled = b.submit_job(&[50], &request(8), &none()).expect("submit");
    cancelled.cancel_job();
    let peer = b.submit_job(&[9], &request(8), &none()).expect("submit");
    wait_for("one request running, one waiting", || b.shared.request_load() == (1, 1));
    first.cancel_job();
    assert_eq!(collect3(&peer), range(10, 18));
    let opens: Vec<Value> = scratch
        .read("commands.jsonl")
        .lines()
        .map(v)
        .filter(|c| c.get("op").and_then(Value::as_str) == Some("open"))
        .filter_map(|c| c.get("request").and_then(|r| r.get("ids")).cloned())
        .collect();
    assert_eq!(opens.len(), 2);
    assert!(same(opens.first(), "[1]") && same(opens.get(1), "[9]"));
    assert!(cancelled.events.is_empty());
    wait_for("no pending tokens", || b.pending_tokens() == 0);
    wait_for("the slot is free", || b.with_state(|s| s.free_contexts == vec![128]));
    assert!(b.fatal_text().is_none());
    teardown(&b, &[&first, &cancelled, &peer]);
}

#[test]
fn test_midstream_disconnect_keeps_next_session_exact() {
    // [batch=True], the backend half: the HTTP writer fails after two chunks, so the handler cancels the job.
    // The writer errors (BrokenPipeError, ConnectionResetError, TimeoutError) belong to the handler tests.
    let b = batch(2, &[("FAKE_DELAY", ".002")]);
    let job = b.submit_job(&[1], &request(8), &none()).expect("submit");
    for _ in 0..2 {
        assert!(job.events.get_timeout(3.0).is_some());
    }
    job.cancel_job();
    let peer = b.submit_job(&[90], &request(8), &none()).expect("submit");
    assert_eq!(collect3(&peer), range(91, 99));
    assert!(b.fatal_text().is_none());
    teardown(&b, &[&job, &peer]);
}

#[test]
fn test_six_concurrent_sessions_cache_metadata_and_slot_reuse() {
    // The backend half: six concurrent turns per cache control on four slots, with the cache prefix of
    // NumericTokenizer (2 of 3 IDs). The HTTP bodies and usage fields belong to the handler tests.
    let mut options =
        fake_options(&[("FAKE_SLOT_CONTEXTS", "128,128,128,128"), ("FAKE_DELAY", ".001"), ("FAKE_CACHE", "1")]);
    options.streams = 4;
    options.conversation_cache_mib = 1;
    let b = start(options);
    let mut groups: Vec<Vec<(Vec<i64>, i64)>> = vec![];
    for control in ["auto", "auto", "bypass", "refresh"] {
        let r = request_kind(
            &format!(r#"{{"prompt": "x", "max_tokens": 8, "spec": 0, "cache_control": "{control}"}}"#),
            "completion",
        );
        let options = SubmitOptions {
            cache_prefix_tokens: Some(Value::Int(2)),
            shared_prefix_tokens: Some(Value::Int(2)),
            ..none()
        };
        let group = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..6)
                .map(|index| {
                    let (b, r, options) = (&b, &r, &options);
                    scope.spawn(move || {
                        let job = b.submit_job(&[1, 2, 10 + index], r, options).expect("submit");
                        let (ids, done) = collect_done(&job);
                        assert_eq!(int_of(done.get("prompt_tokens")), Some(3));
                        (ids, int_of(job.turn_get("opened_cached").as_ref()).unwrap_or(-1))
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("turn")).collect::<Vec<_>>()
        });
        for (index, (ids, _)) in group.iter().enumerate() {
            assert_eq!(*ids, range(11 + index as i64, 19 + index as i64));
        }
        groups.push(group);
    }
    for (group, cached) in [(&groups[1], 2), (&groups[2], 0), (&groups[3], 0)] {
        assert!(group.iter().all(|(_, c)| *c == cached), "{group:?}");
    }
    wait_for("no active request", || b.with_state(|s| s.active.is_empty()));
    let mut free = b.with_state(|s| s.free_contexts.clone());
    free.sort();
    assert_eq!(free, vec![128; 4]);
    assert_eq!(b.pending_tokens(), 0);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_decoder_gets_passes_between_long_prompt_chunks() {
    let mut options =
        fake_options(&[("FAKE_SLOT_CONTEXTS", "1024,1024"), ("FAKE_PREFILL_ROWS", "1"), ("FAKE_DELAY", ".003")]);
    options.context = 1024;
    options.prefill = Some(1);
    options.output_timeout = 30.0;
    let b = start(options);
    let short = b.submit_job(&[10], &request(8), &none()).expect("submit");
    let long = b.submit_job(&[1; 200], &request(2), &none()).expect("submit");
    assert_eq!(collect3(&short), range(11, 19));
    assert_eq!(collect3(&long), vec![2, 3]);
    let entries = trace_ops(&b, 0.0);
    let long_id = request_id(&long).expect("request_id");
    let prefill: Vec<usize> = entries
        .iter()
        .enumerate()
        .filter(|(_, (op, ids))| op == "prefill" && *ids == vec![long_id])
        .map(|(i, _)| i)
        .collect();
    assert_eq!(prefill.len(), 200);
    assert!(entries
        .iter()
        .enumerate()
        .any(|(i, (op, _))| op == "step" && prefill[0] < i && i < prefill[prefill.len() - 1]));
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_cancel_during_prefill_closes_lease_before_slot_reuse() {
    let mut options =
        fake_options(&[("FAKE_SLOT_CONTEXTS", "128"), ("FAKE_PREFILL_ROWS", "1"), ("FAKE_DELAY", ".002")]);
    options.streams = 1;
    options.prefill = Some(1);
    options.output_timeout = 30.0;
    let b = start(options);
    let cancelled = b.submit_job(&[1; 100], &request(8), &none()).expect("submit");
    wait_for("a prefill", || trace_ops(&b, 0.0).iter().any(|(op, _)| op == "prefill"));
    cancelled.cancel_job();
    let peer = b.submit_job(&[9], &request(8), &none()).expect("submit");
    assert_eq!(collect3(&peer), range(10, 18));
    let entries = trace_ops(&b, 0.0);
    let id = request_id(&cancelled).expect("request_id");
    let close = entries.iter().position(|(op, _)| op == "close").expect("a close");
    assert_eq!(entries[close].1, vec![id]);
    assert!(entries[close + 1..].iter().all(|(_, ids)| !ids.contains(&id)));
    assert_eq!(b.pending_tokens(), 0);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_batch_output_timeout_frees_slow_slot_and_preserves_peer() {
    let mut options = fake_options(&[]);
    options.output_timeout = 0.03;
    let b = start(options);
    let slow = b.submit_job(&[1], &request(80), &none()).expect("submit");
    wait_for("the slow job is cancelled", || slow.is_cancelled());
    let events = slow.events.drain();
    let last = events.last().expect("events");
    assert_eq!(last.get("event").and_then(Value::as_str), Some("error"));
    assert!(last.get("error").and_then(Value::as_str).unwrap_or("").contains("consumer timed out"));
    assert_eq!(collect3(&b.submit_job(&[9], &request(8), &none()).expect("submit")), range(10, 18));
    wait_for("no active request", || b.with_state(|s| s.active.is_empty()));
    let mut free = b.with_state(|s| s.free_contexts.clone());
    free.sort();
    assert_eq!(free, vec![128, 128]);
    assert!(b.fatal_text().is_none());
}

#[test]
fn test_next_event_stop_and_timeout_are_bounded() {
    let shared = Shared::new(
        EngineConfig::default(),
        Arc::new(super::clock::SystemClock),
        Arc::new(super::lines::CaptureSink::default()),
    );
    let link = ScriptLink::new();
    shared.closed.set();
    assert!(matches!(shared.next_event(link.as_ref()), Err(SchedError::Protocol(t)) if t.contains("stopped")));
    shared.closed.clear();
    link.recvs.store(0, Ordering::Relaxed);
    assert!(matches!(shared.next_event(link.as_ref()), Err(SchedError::Protocol(t)) if t.contains("300 seconds")));
    assert_eq!(link.recvs.load(Ordering::Relaxed), 3000);
}

#[test]
fn test_close_kills_a_child_that_ignores_termination() {
    // The child ignores SIGTERM after its ready event; close() sends SIGTERM, waits, then SIGKILL.
    let script = "import signal, sys, time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\nprint('{\"event\": \"ready\"}', flush=True)\nsys.stdin.close()\ntime.sleep(60)\n";
    let shared = Arc::new(Shared::new(
        EngineConfig::default(),
        Arc::new(super::clock::SystemClock),
        Arc::new(super::lines::CaptureSink::default()),
    ));
    let process = super::link::SubprocessLink::spawn(
        &[python(), "-c".into(), script.into()],
        &super::backend::os_environ(),
        shared.clone(),
    )
    .expect("spawn");
    assert!(shared.next_event(process.as_ref()).is_ok());
    process.set_term_seconds(0.3);
    let started = std::time::Instant::now();
    process.shutdown(0.0, shared.sink.as_ref()).expect("close");
    assert_eq!(process.poll(), Some(-9), "SIGKILL ended the child");
    assert!(started.elapsed().as_secs_f64() < 5.0);
    assert!(process.stdin_closed());
    assert!(process.join_reader(5.0), "the reader saw the end of stdout");
}

#[test]
fn test_slot_resume_option_needs_replay() {
    assert!(matches!(
        plan(&BatchOptions { context: 128, slot_resume: Some(0), ..BatchOptions::default() }),
        Err(SchedError::Value(_))
    ));
}

#[test]
fn test_slot_checkpoints_option_needs_replay() {
    assert!(matches!(
        plan(&BatchOptions { context: 128, slot_checkpoints: Some(0), ..BatchOptions::default() }),
        Err(SchedError::Value(_))
    ));
    let options = BatchOptions {
        context: 128,
        conversation_cache_mib: 1,
        session_replay: true,
        slot_checkpoints: Some(2),
        ..BatchOptions::default()
    };
    assert!(matches!(plan(&options), Err(SchedError::Value(_))));
}

fn checkpoints(streams: i64, extra: &[(&str, &str)]) -> Started {
    let contexts = vec!["128"; streams as usize].join(",");
    let mut env = vec![("FAKE_SLOT_CONTEXTS", contexts.as_str()), ("FAKE_CHECKPOINTS", "1"), ("FAKE_DELAY", ".002")];
    env.extend_from_slice(extra);
    batch(streams, &env)
}

fn first_token(job: &SchedJob) {
    let event = job.events.get_timeout(3.0).expect("an event");
    assert_eq!(event.get("event").and_then(Value::as_str), Some("token"), "{event:?}");
}

#[test]
fn test_think_continuation_resumes_from_its_first_job_slot() {
    let b = checkpoints(2, &[]);
    let first = b.submit_job(&[1, 2, 3, 4], &request(40), &none()).expect("submit");
    first_token(&first);
    let peer = b.submit_job(&[9, 9, 9], &request(40), &none()).expect("submit");
    wait_for("the peer opened", || request_id(&peer).is_some());
    let waiting = b.submit_job(&[7, 7, 7], &request(4), &none()).expect("submit");
    let cont = b.continue_with(&first, &[1, 2, 3, 4, 5, 6], &request(4), &none()).expect("continue");
    collect3(&cont);
    assert_eq!(int_of(cont.turn_get("opened_cached").as_ref()), Some(4));
    collect3(&waiting);
    teardown(&b, &[&first, &peer, &waiting, &cont]);
}

#[test]
fn test_identical_resend_reports_the_whole_prompt_restored() {
    let b = checkpoints(1, &[("FAKE_END_RESUME", "1")]);
    let cold = collect3(&b.submit_job(&[1, 2, 3, 4], &request(4), &none()).expect("submit"));
    let again = b.submit_job(&[1, 2, 3, 4], &request(4), &none()).expect("submit");
    assert_eq!(collect3(&again), cold);
    assert_eq!(int_of(again.turn_get("opened_cached").as_ref()), Some(4));
    let id = request_id(&again).expect("request_id");
    let rows = trace_ops(&b, 0.0).into_iter().filter(|(op, ids)| op == "prefill" && *ids == vec![id]).count();
    assert_eq!(rows, 1);
}

#[test]
fn test_think_continuation_waits_for_its_first_job_to_close() {
    let b = checkpoints(2, &[]);
    let first = b.submit_job(&[1, 2, 3, 4], &request(40), &none()).expect("submit");
    first_token(&first);
    let cont = b
        .submit_job(&[1, 2, 3, 4, 5, 6], &request(4), &SubmitOptions { after: Some(first.clone()), ..none() })
        .expect("submit");
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(request_id(&cont).is_none());
    first.cancel_job();
    collect3(&cont);
    assert_eq!(int_of(cont.turn_get("opened_cached").as_ref()), Some(4));
}

#[test]
fn test_kept_slot_does_not_stall_peers_on_other_slots() {
    let b = checkpoints(2, &[]);
    let first = b.submit_job(&[1, 2, 3, 4], &request(40), &none()).expect("submit");
    first_token(&first);
    let linked = SchedJob::new(d(r#"{"ids": [1, 2, 3, 4, 5]}"#)); // linked, never submitted
    first.set_successor(&linked);
    first.cancel_job();
    let peer = b.submit_job(&[9, 9, 9], &request(4), &none()).expect("submit");
    collect3(&peer);
    assert!(turn_f64(&peer, "t_admit") - turn_f64(&peer, "t_submit") < 1.0);
    drop(linked);
}

#[test]
fn test_think_continuation_releases_its_slot_when_the_client_leaves() {
    let b = checkpoints(1, &[]);
    let first = b.submit_job(&[1, 2, 3, 4], &request(40), &none()).expect("submit");
    first_token(&first);
    let cont = b.continue_with(&first, &[1, 2, 3, 4, 5, 6], &request(4), &none()).expect("continue");
    cont.cancel_job();
    let later = b.submit_job(&[7, 7, 7], &request(4), &none()).expect("submit");
    collect3(&later);
}

fn capped() -> SubmitOptions {
    SubmitOptions { think_cap: Some(1), ..SubmitOptions::new() }
}

#[test]
fn test_think_cap_token_holds_peer_chunks_for_the_continuation() {
    let b = checkpoints(2, &[("FAKE_PREFILL_ROWS", "4")]);
    let peer = b.submit_job(&[9; 100], &request(4), &none()).expect("submit");
    wait_for("the peer opened", || request_id(&peer).is_some());
    let first = b.submit_job(&[1, 2, 3], &request(40), &capped()).expect("submit");
    first_token(&first);
    let token_at = b.shared.clock.now();
    std::thread::sleep(std::time::Duration::from_millis(50)); // the HTTP thread writes the close text first
    let cont = b.continue_with(&first, &[1, 2, 3, 4, 5], &request(4), &none()).expect("continue");
    collect3(&cont);
    let peer_id = request_id(&peer).expect("request_id");
    let admit = turn_f64(&cont, "t_admit");
    let chunks: Vec<_> = b
        .shared
        .trace
        .since(token_at)
        .into_iter()
        .filter(|e| {
            e.op == "prefill"
                && e.request_ids.len() == 1
                && int_of(e.request_ids.first()) == Some(peer_id)
                && e.t_start < admit
        })
        .collect();
    assert!(chunks.is_empty(), "{} peer chunks ran before the continuation", chunks.len());
    collect3(&peer);
}

#[test]
fn test_think_cap_hold_ends_when_no_continuation_comes() {
    let b = checkpoints(2, &[("FAKE_PREFILL_ROWS", "4")]);
    let first = b.submit_job(&[1, 2, 3], &request(40), &capped()).expect("submit");
    first_token(&first);
    let peer = b.submit_job(&[9; 20], &request(4), &none()).expect("submit");
    let started = std::time::Instant::now();
    collect3(&peer);
    assert!(started.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn test_think_cap_hold_still_steps_ready_decoders() {
    let b = checkpoints(3, &[("FAKE_PREFILL_ROWS", "4")]);
    let decoder = b.submit_job(&[5, 6, 7], &request(100), &none()).expect("submit");
    first_token(&decoder);
    let stop = Arc::new(super::sync::Event::new());
    let drain = {
        let (stop, decoder) = (stop.clone(), decoder.clone());
        std::thread::spawn(move || {
            while !stop.is_set() {
                let _consumed = decoder.events.get_timeout(0.05);
            }
        })
    };
    let peer = b.submit_job(&[9; 100], &request(4), &none()).expect("submit");
    wait_for("the peer opened", || request_id(&peer).is_some());
    let first = b.submit_job(&[1, 2, 3], &request(40), &capped()).expect("submit");
    first_token(&first);
    let token_at = b.shared.clock.now();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let cont = b.continue_with(&first, &[1, 2, 3, 4, 5], &request(4), &none()).expect("continue");
    collect3(&cont);
    let decoder_id = request_id(&decoder).expect("request_id");
    let steps = b
        .shared
        .trace
        .since(token_at)
        .into_iter()
        .filter(|e| {
            e.request_ids.iter().any(|id| int_of(Some(id)) == Some(decoder_id))
                && (e.op == "step" || e.op == "verify_step")
                && e.t_start < token_at + 0.1
        })
        .count();
    stop.set();
    assert!(drain.join().is_ok());
    decoder.cancel_job();
    assert!(steps >= 5, "{steps}");
    collect3(&peer);
}

// ---- test_backend_close_pipe.py

/// exited_backend: the engine exits (code 1) right after its ready event; the worker is idle.
fn exited_backend() -> Started {
    let b =
        start(fake_options(&[("FAKE_EXIT_AFTER_READY", "0"), ("FAKE_PING", "1"), ("FAKE_SLOT_CONTEXTS", "128,128")]));
    assert_eq!(b.link.wait(10.0), Some(1));
    b
}

fn exit_lines(b: &Started) -> Vec<String> {
    b.sink.bodies("crucible_engine_exit").iter().map(crucible_chat::pyjson::dumps).collect()
}

#[test]
fn test_close_after_a_write_met_the_closed_pipe_does_not_raise() {
    let b = exited_backend();
    let ping = b.with_state(|s| s.ping());
    assert!(matches!(ping, Err(SchedError::Os { kind: "BrokenPipeError", .. })), "{ping:?}");
    b.close().expect("close");
    b.close().expect("the second close"); // the fixture teardown closes again: no second line
    assert!(b.process.as_ref().unwrap().stdin_closed());
    assert_eq!(exit_lines(&b), vec![r#"{"code": 1, "unsent": "stdin"}"#]);
}

#[test]
fn test_worker_write_after_engine_exit_fails_the_backend_and_closes_cleanly() {
    let b = exited_backend();
    b.with_state(|s| s.ping_idle_seconds = 0.0); // the idle worker pings now, after the engine exited
    assert!(b.worker_done.wait(10.0));
    assert!(b.fatal_text().is_some() && b.shared.closed.is_set());
    let types: Vec<String> = b
        .sink
        .bodies("crucible_worker_error")
        .iter()
        .filter_map(|w| w.get("type").and_then(Value::as_str).map(String::from))
        .collect();
    assert_eq!(types, vec!["BrokenPipeError"]);
    assert_eq!(exit_lines(&b), vec![r#"{"code": 1, "unsent": "stdin"}"#]);
    assert!(b.process.as_ref().unwrap().join_reader(5.0));
}

#[test]
fn test_another_stdin_close_error_still_raises() {
    let b = exited_backend();
    b.process.as_ref().unwrap().fail_next_close(libc::EIO);
    let closed = b.close();
    assert!(
        matches!(&closed, Err(SchedError::Os { kind: "OSError", text }) if text.contains("Input/output error")),
        "{closed:?}"
    );
    assert!(exit_lines(&b).is_empty());
}

// ---- test_memory_fit.py (backend cases)

fn fit_start(
    env: &[(&str, &str)],
    change: impl FnOnce(&mut BatchOptions),
) -> Result<Arc<BatchedEngineBackend>, SchedError> {
    let mut options = fake_options(env);
    options.output_timeout = 1.0;
    change(&mut options);
    BatchedEngineBackend::start(options)
}

struct Closing(Arc<BatchedEngineBackend>);

impl Drop for Closing {
    fn drop(&mut self) {
        if let Err(e) = self.0.close() {
            eprintln!("close: {e}");
        }
    }
}

fn fit_backend(env: &[(&str, &str)], change: impl FnOnce(&mut BatchOptions)) -> Closing {
    Closing(fit_start(env, change).expect("start"))
}

#[test]
fn test_a_layout_that_fits_keeps_the_ready_event_and_the_engine_arguments() {
    let scratch = Scratch::new();
    let log = scratch.file("argv.json");
    let b = fit_backend(&[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_ARGV_LOG", &log)], |_| {});
    assert_eq!((b.0.streams, b.0.context_value(), b.0.memory_fit.is_none()), (2, 128, true));
    let argv = v(&scratch.read("argv.json"));
    assert!(!argv.as_list().expect("argv").iter().any(|a| a.as_str() == Some("--fit")));
}

#[test]
fn kv_shrink_options_cross_the_serve_ffi() {
    let scratch = Scratch::new();
    let log = scratch.file("argv.json");
    let flags = ["--kv-min-segments", "4", "--kv-idle-shrink-seconds", "0"];
    let _b = fit_backend(&[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_ARGV_LOG", &log)], |o| {
        o.engine_options = flags.iter().map(|s| s.to_string()).collect();
    });
    let argv = v(&scratch.read("argv.json"));
    let args: Vec<_> = argv.as_list().unwrap().iter().filter_map(|a| a.as_str()).collect();
    assert!(args.windows(flags.len()).any(|w| w == flags));
}

#[test]
fn test_fit_off_reaches_the_engine() {
    let scratch = Scratch::new();
    let log = scratch.file("argv.json");
    {
        let _b = fit_backend(&[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_ARGV_LOG", &log)], |o| o.fit = "off".into());
        let argv: Vec<String> = v(&scratch.read("argv.json"))
            .as_list()
            .expect("argv")
            .iter()
            .filter_map(|a| a.as_str().map(String::from))
            .collect();
        let at = argv.iter().position(|a| a == "--fit").expect("--fit");
        assert_eq!(argv[at + 1], "off");
    }
    assert!(matches!(
        plan(&BatchOptions { context: 128, streams: 2, fit: "on".into(), ..BatchOptions::default() }),
        Err(SchedError::Value(_))
    ));
}

#[test]
fn test_fewer_slots_queue_the_second_request_and_both_finish() {
    let b = fit_backend(&[("FAKE_SLOT_CONTEXTS", "128"), ("FAKE_FIT", "streams")], |_| {});
    assert_eq!((b.0.streams, b.0.context_value(), b.0.counts()), (1, 128, (0, 1)));
    let fit = b.0.memory_fit.clone().expect("fit");
    assert_eq!((fit.step.as_str(), fit.requested_streams, fit.streams, fit.context), ("streams", 2, 1, 128));
    let jobs: Vec<_> = [1, 9].iter().map(|t| b.0.submit_job(&[*t], &request(8), &none()).expect("submit")).collect();
    assert_eq!(collect(&jobs[0]), range(2, 10));
    assert_eq!(collect(&jobs[1]), range(10, 18));
    assert!(b.0.fatal_text().is_none());
}

#[test]
fn test_a_cache_fit_keeps_the_slots_and_records_the_budget() {
    let b =
        fit_backend(&[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_FIT", "cache"), ("FAKE_FIT_CACHE_MIB", "2048")], |o| {
            o.conversation_cache_mib = 9700
        });
    let fit = b.0.memory_fit.clone().expect("fit");
    assert_eq!((b.0.streams, fit.requested_cache_mib, fit.cache_mib), (2, 9700, 2048));
}

#[test]
fn test_a_context_fit_refuses_a_longer_prompt_with_400_not_5xx() {
    let b = fit_backend(&[("FAKE_SLOT_CONTEXTS", "64"), ("FAKE_FIT", "context")], |o| o.streams = 1);
    assert_eq!((b.0.streams, b.0.context_value()), (1, 64));
    let refused = b.0.submit_job(&[1], &request(80), &none());
    assert!(
        matches!(&refused, Err(SchedError::Api(e)) if e.status == 400 && e.code.as_deref() == Some("context_length")),
        "{:?}",
        refused.err()
    );
    assert_eq!(collect(&b.0.submit_job(&[1], &request(8), &none()).expect("submit")), range(2, 10));
}

#[test]
fn test_a_fit_that_does_not_match_the_request_is_a_protocol_error() {
    let cases: [&[(&str, &str)]; 8] = [
        &[("FAKE_SLOT_CONTEXTS", "128")],
        &[
            ("FAKE_SLOT_CONTEXTS", "128"),
            ("FAKE_FIT", "streams"),
            ("FAKE_FIT_REQUESTED", r#"{"streams":3,"context":128,"cache_mib":0}"#),
        ],
        &[("FAKE_SLOT_CONTEXTS", "128,128,128"), ("FAKE_FIT", "streams")],
        &[("FAKE_SLOT_CONTEXTS", "128"), ("FAKE_FIT", "shrink")],
        &[("FAKE_SLOT_CONTEXTS", "128"), ("FAKE_FIT", "cache")],
        &[("FAKE_SLOT_CONTEXTS", "64,64"), ("FAKE_FIT", "streams")],
        &[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_FIT", "context")],
        &[("FAKE_SLOT_CONTEXTS", "128,128"), ("FAKE_FIT", "cache"), ("FAKE_FIT_CACHE_MIB", "1")],
    ];
    for env in cases {
        let started = fit_start(env, |_| {});
        assert!(matches!(&started, Err(SchedError::Protocol(_))), "{env:?}: {:?}", started.as_ref().err());
    }
}
