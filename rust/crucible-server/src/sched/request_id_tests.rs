//! The request ID that an HTTP handler reserves before the engine opens its request, and the progress that the list of the
//! active requests reads (GET /v1/requests).
use super::append::enqueue_append;
use super::backend::SubmitOptions;
use super::batch::{as_id, LiveRequest, PausedJob};
use super::batch_backend::batch_submit_choices;
use super::job::{JobParts, SchedJob};
use super::lines::int_of;
use super::payload::Payload;
use super::serial_tests::serial;
use super::sync::lock;
use super::testkit::{collect, d, fake_options, job, request, scripted, start, v, wait_for, Scratch, Scripted};
use crate::request::Request;
use crate::traits::{Backend, Job, JobPhase, JobProgress};
use crucible_chat::Value;

fn with_id(id: Option<u64>) -> SubmitOptions {
    SubmitOptions { request_id: id, ..SubmitOptions::new() }
}

fn turn_id(job: &SchedJob) -> Option<u64> {
    as_id(job.turn_get("request_id").as_ref())
}

/// The engine IDs of the opens, in order.
fn opened(scratch: &Scratch) -> Vec<Option<i64>> {
    let lines = scratch.read("commands");
    let commands = lines.lines().map(v);
    commands
        .filter(|command| command.get("op").and_then(Value::as_str) == Some("open"))
        .map(|command| int_of(command.get("request_id")))
        .collect()
}

#[test]
fn a_request_keeps_its_reserved_id_when_it_opens_again() {
    let scratch = Scratch::new();
    let log = scratch.file("commands");
    // The engine refuses the first two opens of a prompt that ends on 7: its grammar still compiles.
    let env = [("FAKE_COMMAND_LOG", log.as_str()), ("FAKE_PENDING_TOKEN", "7"), ("FAKE_PENDING_OPENS", "2")];
    let server = start(fake_options(&env));
    let [slow, next] = [(); 2].map(|()| server.reserve_request_id());
    assert_eq!([slow, next], [Some(1), Some(2)]);
    let first = server.submit_job(&[7], &request(3), &with_id(next)).expect("submit");
    assert_eq!(turn_id(&first), next, "the ID is known before the open");
    assert_eq!(collect(&first), [8, 9, 10]);
    // A second open of the same request is a new sequence for the engine. The log lines keep the ID of the request.
    assert_eq!(opened(&scratch), [Some(2), Some(3), Some(4)]);
    assert_eq!(turn_id(&first), next);
    // A job without a reservation (a continuation) gets a free ID, and an older reservation is still good.
    let own = server.submit_job(&[20], &request(2), &SubmitOptions::new()).expect("submit");
    assert_eq!(collect(&own), [21, 22]);
    let last = server.submit_job(&[30], &request(2), &with_id(slow)).expect("submit");
    assert_eq!(collect(&last), [31, 32]);
    assert_eq!(opened(&scratch)[3..], [Some(5), Some(1)]);
    assert_eq!((turn_id(&own), turn_id(&last)), (Some(5), slow));
    assert_eq!(server.reserve_request_id(), Some(6));
}

const OPENED_AS_2: &str = r#"[{"event": "opened", "request_id": 2, "slot_generation": 1, "slot_context": 128,
    "cached_tokens": 0}, {"event": "batch_end", "op": "open"}]"#;

/// A request with ID 1. The pool is full at its first open, so the engine knows it as 2.
fn opened_again(second: &'static str) -> (Scripted, std::sync::Arc<SchedJob>) {
    let mut s = scripted();
    s.batch.shared.config_mut().log_prefix_cache = true;
    s.batch.kv_pool_op = true;
    s.batch.free_contexts = vec![128];
    s.link.respond(move |command| {
        let answers = match (command.get("op").and_then(Value::as_str), int_of(command.get("request_id"))) {
            (Some("open"), Some(1)) => {
                r#"[{"event": "error", "error": "kv_pool_busy: full", "recoverable": true},
                    {"event": "batch_end", "op": "open"}]"#
            }
            (Some("open"), _) => second,
            (Some("prefill"), _) => {
                r#"[{"event": "token", "request_id": 2, "slot_generation": 1, "index": 1, "id": 7, "logprob": null},
                    {"event": "done", "request_id": 2, "slot_generation": 1, "prompt_tokens": 3, "completion_tokens": 1,
                     "finish_reason": "length", "cached_tokens": 0},
                    {"event": "batch_end", "op": "prefill"}]"#
            }
            _ => {
                r#"[{"event": "kv_pool", "data": {"sessions": {"items": [{"id": "req-2", "state": "decode"}]}}},
                    {"event": "batch_end", "op": "kv_pool_status"}]"#
            }
        };
        v(answers).as_list().unwrap().to_vec()
    });
    let (payload, _) = Payload::prepare(d(r#"{"ids": [1, 2, 3], "max_tokens": 1}"#), &[1, 2, 3]);
    let mut parts = JobParts::new(payload.fields, 0.0);
    parts.request_id = Some(s.batch.shared.claim_request_id(1));
    let job = SchedJob::with_prompt(parts, payload.prompt);
    assert!(!s.batch.open(&job, 128).expect("a full pool"));
    s.batch.open(&job, 128).expect("the second open");
    assert_eq!(turn_id(&job), Some(1));
    (s, job)
}

fn logged_id(s: &Scripted, name: &str) -> Option<i64> {
    let lines = s.sink.lines();
    let line = lines.iter().find_map(|line| line.strip_prefix(name)).unwrap_or_else(|| panic!("no {name}: {lines:?}"));
    int_of(v(line).get("request_id"))
}

#[test]
fn a_request_that_opens_again_shows_its_own_id() {
    let (mut s, _job) = opened_again(OPENED_AS_2);
    s.batch.refresh_kv_pool().expect("a snapshot");
    let pool = lock(&s.batch.shared.kv_pool_cache).take().expect("a snapshot").1;
    let items = pool.get("sessions").and_then(|sessions| sessions.get("items")).and_then(Value::as_list).unwrap();
    assert_eq!(items[0].get("id").and_then(Value::as_str), Some("req-1"));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 2i64}, Some(3)).expect("prefill");
    assert_eq!(logged_id(&s, "crucible_prefix_cache "), Some(1));
}

#[test]
fn an_engine_error_after_a_second_open_shows_the_id_of_the_request() {
    let refused = r#"[{"event": "error", "error": "The slot is gone.", "recoverable": true},
        {"event": "batch_end", "op": "open"}]"#;
    let (s, _job) = opened_again(refused);
    assert_eq!(logged_id(&s, "crucible_engine_error "), Some(1));
}

/// Only a resume after a pause hides the cache counts of the engine. A second open has one lease, as a first open has.
#[test]
fn a_second_open_is_not_a_resume() {
    let opened = r#"[{"event": "opened", "request_id": 2, "slot_generation": 1, "slot_context": 128,
        "cached_tokens": 2}, {"event": "batch_end", "op": "open"}]"#;
    let (mut s, job) = opened_again(opened);
    assert_eq!(int_of(job.turn_get("opened_cached").as_ref()), Some(2));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 2i64}, Some(1)).expect("prefill");
    let events: Vec<Value> = std::iter::from_fn(|| job.events.get_nowait()).collect();
    let done = events.last().filter(|event| event.get("event").and_then(Value::as_str) == Some("done")).expect("done");
    assert!(done.get("cache_class_unknown").is_none(), "{done:?}");
}

/// A held request answers its thinking cap. The engine refuses the append of its continuation.
#[test]
fn a_refused_append_shows_the_id_of_the_request() {
    let (mut s, first) = opened_again(OPENED_AS_2);
    let entry = s.batch.active.get_mut(&2).expect("the open request");
    (entry.held, entry.ready) = (Some(0.0), true);
    (entry.generated_tokens, entry.count) = (vec![7], 1);
    let (payload, _) = Payload::prepare(d(r#"{"ids": [1, 2, 3, 7, 8], "max_tokens": 4}"#), &[1, 2, 3, 7, 8]);
    let mut parts = JobParts::new(payload.fields, 0.0);
    parts.after = Some(first.clone());
    let follow = SchedJob::with_prompt(parts, payload.prompt);
    enqueue_append(&s.batch.shared, &follow).expect("a continuation");
    s.link.respond(|_| {
        vec![
            v(r#"{"event": "error", "error": "The slot is gone.", "recoverable": true}"#),
            v(r#"{"event": "batch_end", "op": "append"}"#),
        ]
    });
    assert!(s.batch.serve_held().expect("a refused append"));
    assert_eq!(logged_id(&s, "crucible_engine_error "), Some(1));
}

/// A decode command names all its requests. Its error line shows the same IDs as their other log lines.
#[test]
fn a_failed_step_shows_the_ids_of_its_requests() {
    let (mut s, _job) = opened_again(OPENED_AS_2);
    s.batch.active.get_mut(&2).expect("the open request").ready = true;
    let other = job(r#"{"ids": [1, 2, 3], "max_tokens": 4}"#);
    let mut entry = LiveRequest::new(other);
    (entry.generation, entry.ready) = (3, true);
    s.batch.active.insert(3, entry);
    s.link.respond(|_| vec![v(r#"{"event": "error", "error": "The device is gone.", "recoverable": false}"#)]);
    s.batch.command(d(r#"{"op": "step", "request_ids": [2, 3]}"#), None).expect_err("a failed command");
    let lines = s.sink.lines();
    let line = lines.iter().find_map(|line| line.strip_prefix("crucible_engine_error ")).map(v).expect("an error line");
    let ids = line.get("request_id").and_then(Value::as_list).expect("the IDs of the command");
    assert_eq!(ids.iter().map(|id| int_of(Some(id))).collect::<Vec<_>>(), [Some(1), Some(3)]);
}

/// A further choice has no reservation. Each open gives it a new engine ID, and its log lines keep the first one.
#[test]
fn a_job_without_a_reservation_keeps_its_first_id_when_it_opens_again() {
    let scratch = Scratch::new();
    let log = scratch.file("commands");
    let env = [("FAKE_COMMAND_LOG", log.as_str()), ("FAKE_PENDING_TOKEN", "7"), ("FAKE_PENDING_OPENS", "2")];
    let server = start(fake_options(&env));
    let own = server.submit_job(&[7], &request(3), &SubmitOptions::new()).expect("submit");
    assert_eq!(collect(&own), [8, 9, 10]);
    assert_eq!(opened(&scratch), [Some(1), Some(2), Some(3)]);
    assert_eq!(turn_id(&own), Some(1));
}

#[test]
fn the_first_choice_has_the_id_of_the_request() {
    let server = start(fake_options(&[]));
    let id = server.reserve_request_id();
    let choices: Vec<Request> = (0..2).map(|seed| Request { seed, ..request(3) }).collect();
    let jobs = batch_submit_choices(&server.shared, &[40], &choices, &with_id(id), &mut || false).expect("submit");
    jobs.iter().for_each(|job| assert_eq!(collect(job).len(), 3));
    assert_eq!(jobs.iter().map(|job| turn_id(job)).collect::<Vec<_>>(), [Some(1), Some(2)]);
}

#[test]
fn the_serial_worker_logs_the_reserved_id() {
    let backend = serial(32, &[]);
    let id = backend.reserve_request_id();
    let job = backend.submit_job(&[1], &request(3), &with_id(id)).expect("submit");
    assert_eq!(collect(&job), [2, 3, 4]);
    let lines = backend.sink_lines();
    let turn = lines.iter().find_map(|line| line.strip_prefix("crucible_turn ")).map(v).expect("a turn line");
    assert_eq!(int_of(turn.get("request_id")), Some(1));
    wait_for("the end of the job", || job.progress().is_some_and(|at| at.phase == JobPhase::Ended));
}

/// A job that loses its slot waits again, and its next slot starts at the first prompt row.
#[test]
fn a_job_without_a_slot_is_waiting() {
    let mut s = scripted();
    let at = |job: &SchedJob| job.progress().unwrap();
    let waiting = JobProgress { phase: JobPhase::Waiting, prefilled: 0 };
    let refused = job(r#"{"ids": [1, 2, 3], "max_tokens": 4}"#);
    assert_eq!(at(&refused), waiting);
    refused.show_admitted(2);
    assert_eq!(at(&refused), JobProgress { phase: JobPhase::Prefilling, prefilled: 2 });
    s.batch.requeue(refused.clone());
    assert_eq!(at(&refused), waiting);
    let paused = job(r#"{"ids": [1, 2, 3], "max_tokens": 4}"#);
    paused.show_admitted(3);
    paused.show_decoding();
    s.batch.insert_paused(PausedJob {
        job: paused.clone(),
        original_prompt_len: 3,
        original_max_tokens: 4,
        generated_tokens: vec![4],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 0,
        original_request_id: 1,
        paused_generation: 1,
        paused_since: None,
    });
    assert_eq!(at(&paused), waiting);
}
