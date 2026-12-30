//! Unit tests of the batch worker on a scripted engine (the object.__new__(BatchedEngineBackend) tests of
//! server/tests/test_batch_backend.py, test_batch_scheduler.py, test_sched_l2.py, test_spec_span_server.py and
//! test_ready_model.py). Each test names the Python test that it mirrors.
use super::backend::{batch_submit_for_test, build_job, EngineConfig, Shared, SubmitOptions, MAX_KV_POOL_RELEASES};
use super::batch::{as_id, Batch, LiveRequest, StageReply, SPEC_SPAN_MAX, STAGE_MIN_TOKENS};
use super::batch_backend::{plan, BatchOptions, ReadyCheck};
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::int_of;
use super::scheduler::{choose, Action, PendingPrefill, ENCODER_SLICES_MAX, ENCODER_SLICE_BAND};
use super::sync::lock;
use super::testkit::*;
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::sync::{Arc, Mutex};

mod draft_tally;
mod fairness_model;
mod paged_rotation;
mod implicit_constraint_tests;
mod state_order_tests;

fn err_is_runtime<T>(r: Result<T, SchedError>) -> bool {
    matches!(r, Err(e) if e.is_runtime_error())
}

fn batch_end(op: &str) -> Value {
    v(&format!(r#"{{"event": "batch_end", "op": "{op}"}}"#))
}

fn token(id: u64, generation: u64, token: i64) -> Value {
    v(&format!(r#"{{"event": "token", "request_id": {id}, "slot_generation": {generation}, "id": {token}}}"#))
}

/// Answer every command with its batch_end (the engine of a close).
fn answer_boundaries(s: &Scripted) {
    s.link.respond(|command| vec![batch_end(command.get("op").and_then(Value::as_str).unwrap_or(""))]);
}

// ---- test_batch_backend.py

#[test]
fn test_a_cancelled_prefill_counts_its_rows() {
    let mut s = scripted();
    answer_boundaries(&s);
    let in_prefill = job(&format!(r#"{{"ids": {}, "max_tokens": 4}}"#, range_ids(9000)));
    let decoding = job(r#"{"ids": [1, 2], "max_tokens": 4}"#);
    in_prefill.turn_set("opened_cached", Value::Int(4096));
    let mut a = live(in_prefill.clone());
    a.prefilled = 8192;
    a.slot_context = 128;
    let mut b = live(decoding.clone());
    b.ready = true;
    b.prefilled = 2;
    b.slot_context = 128;
    s.batch.active.insert(1, a);
    s.batch.active.insert(2, b);
    in_prefill.cancel_job();
    decoding.cancel_job();
    assert!(s.batch.cancelled().expect("cancelled"));
    assert_eq!(in_prefill.turn_get("cancel_prefill_tokens").and_then(|v| int_of(Some(&v))), Some(4096));
    assert!(decoding.turn_get("cancel_prefill_tokens").is_none());
    assert_eq!(s.link.ops(), vec!["close", "close"]);
    let turn = lock(&in_prefill.turn).clone();
    assert_eq!(int_of(super::lines::load_fields(&[&turn]).get("cancel_prefill_tokens")), Some(4096));
}

fn ready_check(context: i64, streams: i64) -> (ReadyCheck, EngineConfig) {
    let check = ReadyCheck {
        streams,
        expected_contexts: vec![context; streams as usize],
        requested_layout: (streams, context, 0),
        ..Default::default()
    };
    (check, EngineConfig { context, ..Default::default() })
}

#[test]
fn test_ready_and_timeout_types_are_strict() {
    for ready in [
        r#"{"event": "ready", "context": true, "streams": 1, "protocol": "batch-v1"}"#,
        r#"{"event": "ready", "context": 1, "streams": true, "protocol": "batch-v1"}"#,
    ] {
        let (mut check, mut config) = ready_check(1, 1);
        assert!(err_is_runtime(check.validate(&mut config, &v(ready))), "{ready}");
    }
    // Python also refuses True, "1" and None: the Rust type is f64, so only the range check remains.
    for timeout in [0.0, -1.0, 300.5, f64::NAN] {
        let options = BatchOptions { output_timeout: timeout, ..BatchOptions::default() };
        assert!(matches!(plan(&options), Err(SchedError::Value(_))), "{timeout}");
    }
}

#[test]
fn test_prefill_option_is_forwarded_including_zero() {
    for rows in [0, 1024, 4096] {
        let p = plan(&BatchOptions { streams: 2, prefill: Some(rows), ..BatchOptions::default() }).expect("plan");
        let at = p.engine_options.iter().position(|o| o == "--prefill").expect("--prefill");
        assert_eq!(p.engine_options[at + 1], rows.to_string());
    }
    for rows in [-1, 4097] {
        assert!(matches!(
            plan(&BatchOptions { prefill: Some(rows), ..BatchOptions::default() }),
            Err(SchedError::Value(_))
        ));
    }
}

#[test]
fn test_ready_prefill_is_required_and_strict() {
    let ready = |rows: &str, contexts: &str| {
        v(&format!(
            r#"{{"event": "ready", "context": 128, "streams": 2, "protocol": "batch-v1", "slot_contexts": {contexts}, "prefill_rows": {rows}}}"#
        ))
    };
    for rows in ["null", "true", "-1", "4097", "\"1024\""] {
        let (mut check, mut config) = ready_check(128, 2);
        assert!(err_is_runtime(check.validate(&mut config, &ready(rows, "[128, 128]"))), "{rows}");
    }
    let (mut check, mut config) = ready_check(128, 2);
    check.validate(&mut config, &ready("0", "[128, 128]")).expect("ready");
    assert_eq!(check.prefill_rows, Some(0));
    check.requested_prefill = Some(0);
    config.model.arch = "glm5_next".into();
    check.validate(&mut config, &ready("128", "[128, 128]")).expect("resolved GLM grid");
    assert_eq!(check.prefill_rows, Some(128));
    check.requested_prefill = Some(1024);
    assert!(err_is_runtime(check.validate(&mut config, &ready("4096", "[128, 128]"))));
    check.requested_prefill = None;
    for contexts in ["null", "[128]", "[128, 16]", "[128, 128, 128]"] {
        let (mut check, mut config) = ready_check(128, 2);
        assert!(err_is_runtime(check.validate(&mut config, &ready("0", contexts))), "{contexts}");
        assert!(check.free_contexts.is_empty());
    }
    assert_eq!(check.free_contexts, vec![128, 128]);
}

#[test]
fn interleave_requires_explicit_boolean_support() {
    let (mut check, mut config) = ready_check(128, 1);
    for (field, enabled) in [
        (r#","prefill_interleave":true"#, true),
        ("", false),
        (r#","prefill_interleave":1"#, false),
        (r#","prefill_interleave":false"#, false),
    ] {
        let ready = v(&format!(
            r#"{{"event":"ready","protocol":"batch-v1","context":128,"streams":1,"slot_contexts":[128],"prefill_rows":64{field}}}"#
        ));
        check.validate(&mut config, &ready).unwrap();
        assert_eq!(check.prefill_interleave, enabled);
    }
}

#[test]
fn test_slot_classes_are_forwarded_and_validated() {
    let p =
        plan(&BatchOptions { context: 128, streams: 3, short_streams: 2, short_ctx: 16, ..BatchOptions::default() })
            .expect("plan");
    let at = p.engine_options.iter().position(|o| o == "--short-streams").expect("--short-streams");
    assert_eq!(&p.engine_options[at..at + 4], &["--short-streams", "2", "--short-ctx", "16"]);
    assert_eq!(p.expected_contexts, vec![128, 16, 16]);
    let plain = plan(&BatchOptions { context: 128, streams: 3, ..BatchOptions::default() }).expect("plan");
    assert!(!plain.engine_options.contains(&"--short-streams".to_string()));
    for (short, size) in [(3, 16), (-1, 16), (1, 0), (1, 128), (0, 16)] {
        let options =
            BatchOptions { context: 128, streams: 3, short_streams: short, short_ctx: size, ..BatchOptions::default() };
        assert!(matches!(plan(&options), Err(SchedError::Value(_))), "{short} {size}");
    }
}

/// The admission backend of test_admission_takes_the_smallest_fitting_slot_without_head_of_line_blocking: the
/// _command patch records the max_tokens of each open.
fn admission_backend(free: &[i64]) -> (Scripted, Arc<Mutex<Vec<i64>>>) {
    let mut s = scripted();
    s.batch.free_contexts = free.to_vec();
    let opened = Arc::new(Mutex::new(vec![]));
    let record = opened.clone();
    s.batch.command_stub = Some(Box::new(move |payload: &Dict, _rows| {
        if let Some(max) = payload.get("request").and_then(|r| r.get("max_tokens")).and_then(|m| int_of(Some(m))) {
            lock(&record).push(max);
        }
        (0.0, 0.0)
    }));
    (s, opened)
}

#[test]
fn test_admission_takes_the_smallest_fitting_slot_without_head_of_line_blocking() {
    let (mut s, opened) = admission_backend(&[128, 16, 16]);
    for count in [10, 40, 60, 16, 17] {
        s.batch.shared.add_pending(1);
        let j = job(&format!(r#"{{"ids": [1], "max_tokens": {count}}}"#));
        assert!(s.batch.shared.jobs.put_nowait(j).is_ok());
    }
    while s.batch.admit().expect("admit") {}
    // 10 and 16 take the short slots, 40 takes the full slot; 60 and 17 wait for a slot that holds them.
    assert_eq!(*lock(&opened), vec![10, 40, 16]);
    let mut slots: Vec<i64> = s.batch.active.values().map(|e| e.slot_context).collect();
    slots.sort();
    assert_eq!(slots, vec![16, 16, 128]);
    assert_eq!(s.batch.waiting.iter().map(|j| j.max_tokens()).collect::<Vec<_>>(), vec![60, 17]);
    s.batch.release(3).expect("release");
    assert!(!s.batch.admit().expect("admit"));
    s.batch.release(2).expect("release");
    assert!(s.batch.admit().expect("admit"));
    assert_eq!(lock(&opened).last(), Some(&60));
    assert!(!s.batch.admit().expect("admit"));
    s.batch.waiting[0].cancel_job();
    assert!(s.batch.admit().expect("admit"));
    assert_eq!(s.batch.waiting.len(), 0);
    assert_eq!(s.batch.shared.pending_tokens(), 0);
    let mut free = s.batch.free_contexts.clone();
    free.sort();
    assert_eq!(free, vec![16]);
}

/// reading_backend(): a state-disk backend with one free slot; every stage reply is "reading".
fn reading_backend() -> (Scripted, Arc<Mutex<Vec<Arc<SchedJob>>>>) {
    let mut s = scripted();
    s.batch.state_disk = true;
    s.batch.free_contexts = vec![40000];
    s.batch.stage_stub = Some(Box::new(|_, _, _, _| StageReply::state("reading")));
    let opened = Arc::new(Mutex::new(vec![]));
    let record = opened.clone();
    s.batch.open_stub = Some(Box::new(move |job, _slot| {
        lock(&record).push(job.clone());
        true
    }));
    (s, opened)
}

fn long_job(s: &Scripted, after: Option<Arc<SchedJob>>) -> Arc<SchedJob> {
    let mut parts = super::job::JobParts::new(
        d(&format!(
            r#"{{"ids": [{}], "cache_control": "auto", "max_tokens": 8}}"#,
            vec!["1"; STAGE_MIN_TOKENS as usize].join(",")
        )),
        0.0,
    );
    parts.after = after;
    let j = SchedJob::from_parts(parts);
    s.batch.shared.add_pending(j.ids_len());
    assert!(s.batch.shared.jobs.put_nowait(j.clone()).is_ok());
    j
}

#[test]
fn test_cancelled_turns_leave_the_queue_while_the_head_reads() {
    let (mut s, opened) = reading_backend();
    let head = long_job(&s, None);
    for _ in 0..4 {
        long_job(&s, None).cancel_job();
    }
    for _ in 0..3 {
        s.batch.admit().expect("admit");
    }
    assert!(!s.batch.admit().expect("admit")); // the head still waits for its read
    assert_eq!(s.batch.shared.pending_tokens(), head.ids_len());
    assert_eq!(s.batch.waiting.iter().map(|j| Arc::ptr_eq(j, &head)).collect::<Vec<_>>(), vec![true]);
    assert!(lock(&opened).is_empty());
    assert_eq!(s.batch.staging.keys().copied().collect::<Vec<_>>(), vec![head.key()]);
}

#[test]
fn test_a_cancelled_kept_successor_gives_back_its_tokens_once() {
    let (mut s, opened) = reading_backend();
    let head = long_job(&s, None);
    let first = job(r#"{"ids": [1], "max_tokens": 8}"#);
    let follow = long_job(&s, Some(first.clone()));
    let now = s.clock.monotonic_now();
    s.batch.kept.insert(first.key(), (first.clone(), 4096, now));
    follow.cancel_job();
    for _ in 0..5 {
        s.batch.admit().expect("admit");
    }
    assert_eq!(s.batch.shared.pending_tokens(), head.ids_len());
    assert_eq!(s.batch.waiting.iter().map(|j| Arc::ptr_eq(j, &head)).collect::<Vec<_>>(), vec![true]);
    assert!(s.batch.kept.is_empty() && lock(&opened).is_empty());
    let mut free = s.batch.free_contexts.clone();
    free.sort();
    assert_eq!(free, vec![4096, 40000]);
}

#[test]
fn test_unsupported_speculation_is_rejected_before_enqueue() {
    let shared = Shared::new(
        EngineConfig { context: 128, bounds_think_cap: false, ..Default::default() },
        Arc::new(super::clock::SystemClock),
        Arc::new(super::lines::CaptureSink::default()),
    );
    for extra in [r#""draft_adapt": 1"#, r#""draft_q": 0"#, r#""draft_head": "full""#] {
        let r = request_kind(&format!(r#"{{"prompt": "x", "spec": 7, {extra}}}"#), "completion");
        assert!(matches!(batch_submit_for_test(&shared, &[1], &r), Err(SchedError::Api(_))), "{extra}");
    }
    assert_eq!(shared.pending_tokens(), 0);
}

#[test]
fn test_packed_op_switch() {
    assert!(matches!(
        plan(&BatchOptions { context: 128, streams: 2, packed_op: "bogus".into(), ..BatchOptions::default() }),
        Err(SchedError::Value(_))
    ));
}

#[test]
fn build_runs_outside_admission_and_queue_limits_still_apply() {
    use std::sync::{OnceLock, Weak};
    #[derive(Default)]
    struct Checked(OnceLock<Weak<Shared>>);
    impl super::clock::Clock for Checked {
        fn monotonic(&self) -> f64 {
            0.
        }
        fn now(&self) -> f64 {
            let shared = self.0.get().unwrap().upgrade().unwrap();
            if shared.jobs.qsize() == 0 {
                assert!(shared.admission.try_lock().is_ok(), "job build holds admission");
            }
            0.
        }
    }
    let clock = Arc::new(Checked::default());
    let shared =
        Arc::new(Shared::new(EngineConfig::default(), clock.clone(), Arc::new(super::lines::CaptureSink::default())));
    clock.0.set(Arc::downgrade(&shared)).unwrap();
    let first = batch_submit_for_test(&shared, &[1, 2], &request(8)).unwrap();
    assert_eq!(first.ids_len(), 2);
    lock(&shared.admission).limit = 10;
    let barrier = std::sync::Barrier::new(16);
    let req = request(8);
    let count = std::thread::scope(|s| {
        let jobs: Vec<_> = (0..16)
            .map(|_| {
                s.spawn(|| {
                    barrier.wait();
                    match batch_submit_for_test(&shared, &[1, 2], &req) {
                        Ok(_) => 1,
                        Err(SchedError::Api(e)) if e.status == 503 => 0,
                        Err(e) => panic!("{e:?}"),
                    }
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().unwrap()).sum::<usize>()
    });
    assert_eq!(count, 4);
    assert_eq!(shared.pending_tokens(), 10);
    assert_eq!(shared.jobs.qsize(), 5);
}

#[test]
fn nano_branch_waits_for_the_exact_system_cut_not_a_whole_pass() {
    use super::backend::build_job;
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.prefix_grid = Some(1);
    let options = SubmitOptions {
        cache_prefix_tokens: Some(Value::Int(514)),
        shared_prefix_tokens: Some(Value::Int(513)),
        ..SubmitOptions::new()
    };
    let job = |token| {
        let mut ids = vec![7; 513];
        ids.push(token);
        build_job(&s.batch.shared, &ids, &request(1), &options).unwrap()
    };
    let (producer, consumer) = (job(6), job(7));
    s.batch.free_contexts.push(2048);
    s.link.respond(|_| {
        vec![v(r#"{"event":"opened","request_id":1,"slot_generation":2,"slot_context":2048}"#), batch_end("open")]
    });
    s.batch.open(&producer, 2048).unwrap();
    s.batch.active.get_mut(&1).unwrap().prefilled = 512;
    assert!(s.batch.wait_for_prefix(&consumer));
    s.batch.active.get_mut(&1).unwrap().prefilled = 513;
    assert!(!s.batch.wait_for_prefix(&consumer));
}

#[test]
fn nemochonk_prefix_admission_uses_shared_prefix_and_respects_min_cut() {
    use super::backend::build_job;
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.prefix_grid = Some(1);
    s.batch.prefix_min_cut = 300;
    let ids = vec![7; 400];
    // cache_prefix_tokens alone must not create a cut on NemoChonk.
    let cache_only = build_job(
        &s.batch.shared,
        &ids,
        &request(1),
        &SubmitOptions { cache_prefix_tokens: Some(Value::Int(350)), ..SubmitOptions::new() },
    )
    .unwrap();
    assert_eq!(s.batch.plan_prefix(&cache_only), (0, None));
    // shared_prefix_tokens below prefix_min_cut is skipped.
    let too_short = build_job(
        &s.batch.shared,
        &ids,
        &request(1),
        &SubmitOptions { shared_prefix_tokens: Some(Value::Int(299)), ..SubmitOptions::new() },
    )
    .unwrap();
    assert_eq!(s.batch.plan_prefix(&too_short), (0, None));
    // shared_prefix_tokens >= max(256, prefix_min_cut) is used.
    let ok = build_job(
        &s.batch.shared,
        &ids,
        &request(1),
        &SubmitOptions {
            cache_prefix_tokens: Some(Value::Int(400)),
            shared_prefix_tokens: Some(Value::Int(320)),
            ..SubmitOptions::new()
        },
    )
    .unwrap();
    assert_eq!(s.batch.plan_prefix(&ok), (320, None));
}

#[test]
fn late_glm_branch_waits_only_for_a_shared_snapshot() {
    use super::backend::build_job;
    for marked in [0, 1, 4] {
        let mut s = scripted();
        s.batch.prefix_grid = Some(2);
        let options = SubmitOptions { shared_prefix_tokens: Some(Value::Int(marked)), ..SubmitOptions::new() };
        let job = |last| build_job(&s.batch.shared, &[2, 3, 4, 5, last], &request(1), &options).unwrap();
        let producer = job(6);
        let consumer = job(7);
        s.batch.free_contexts.push(2048);
        s.link.respond(|_| {
            vec![v(r#"{"event":"opened","request_id":1,"slot_generation":2,"slot_context":2048}"#), batch_end("open")]
        });
        s.batch.open(&producer, 2048).unwrap();
        assert_eq!(s.batch.wait_for_prefix(&consumer), marked == 4);
        s.batch.active.get_mut(&1).unwrap().prefilled = 4;
        assert!(!s.batch.wait_for_prefix(&consumer));
    }
}

#[test]
fn prepared_glm_open_sends_the_inferred_mark_without_expanding_ids() {
    use super::backend::build_job;
    let mut s = scripted();
    let options = SubmitOptions { shared_prefix_tokens: Some(Value::Int(1)), ..SubmitOptions::new() };
    let producer = build_job(&s.batch.shared, &[2, 3, 4, 5, 6, 7, 8], &request(1), &options).unwrap();
    let consumer = build_job(&s.batch.shared, &[2, 3, 4, 5, 9, 9, 9], &request(1), &options).unwrap();
    assert!(producer.payload.prompt.is_some());
    s.batch.prefix_grid = Some(2);
    s.batch.waiting.push_back(consumer.clone());
    s.batch.free_contexts.push(2048);
    s.link.respond(|_| {
        vec![v(r#"{"event":"opened","request_id":1,"slot_generation":2,"slot_context":2048}"#), batch_end("open")]
    });
    s.batch.open(&producer, 2048).unwrap();
    let sent = lock(&s.link.sent);
    let open = v(&sent[0]);
    let request = open.as_dict().unwrap()["request"].as_dict().unwrap();
    assert_eq!(int_of(request.get("shared_prefix_tokens")), Some(4));
    assert_eq!(int_of(producer.payload.fields.get("shared_prefix_tokens")), Some(1));
    assert_eq!(s.batch.active[&1].prefix_cut, 4);
    for job in [producer, consumer] {
        assert!(!job.payload.prompt.as_ref().unwrap().is_expanded());
    }
}

#[test]
fn simultaneous_pro_waves_keep_the_same_cuts_as_their_siblings() {
    use super::backend::build_job;
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "qwen4_moe".into();
    s.batch.kv_pool_op = true;
    s.batch.prefix_grid = Some(64);
    s.batch.prefix_min_cut = 256;
    let opts = SubmitOptions { crucible_confidence: true, ..SubmitOptions::new() };
    let mut ids = vec![9; 350];
    let first = build_job(&s.batch.shared, &ids, &request(64), &opts).unwrap();
    ids[300] = 10;
    let second = build_job(&s.batch.shared, &ids, &request(64), &opts).unwrap();
    s.batch.waiting.push_back(second);
    // Otherwise only the producer sends shared_prefix_tokens=256. Every child must re-prefill.
    assert_eq!(s.batch.plan_prefix(&first), (0, None));
}

#[test]
fn qwen4_paged_prefix_admission_shares_long_prefixes_and_skips_short_headers() {
    use super::backend::build_job;
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "qwen4_moe".into();
    s.batch.kv_pool_op = true;
    s.batch.prefix_grid = Some(64);
    s.batch.prefix_min_cut = 256;

    // Short 128-token shared chat header (< 256 floor): never serializes short concurrent turns.
    let mut short_a = vec![5; 128];
    short_a.extend(100..140);
    let mut short_b = vec![5; 128];
    short_b.extend(200..240);
    let job_sa = build_job(&s.batch.shared, &short_a, &request(1), &SubmitOptions::new()).unwrap();
    let job_sb = build_job(&s.batch.shared, &short_b, &request(1), &SubmitOptions::new()).unwrap();
    s.batch.waiting.push_back(job_sb.clone());
    s.batch.free_contexts.push(65536);
    s.link.respond(|_| {
        vec![v(r#"{"event":"opened","request_id":1,"slot_generation":2,"slot_context":65536}"#), batch_end("open")]
    });
    s.batch.open(&job_sa, 65536).unwrap();
    assert_eq!(s.batch.active[&1].prefix_cut, 0);
    assert!(!s.batch.wait_for_prefix(&job_sb));
    s.batch.waiting.clear();
    s.batch.active.clear();
    s.batch.free_contexts.push(65536);

    // Long 300-token shared prefix (>= 256 floor): upgrades producer shared_prefix_tokens to 256 and holds consumer.
    let mut long_a = vec![9; 300];
    long_a.extend(100..150);
    let mut long_b = vec![9; 300];
    long_b.extend(200..250);
    let producer = build_job(&s.batch.shared, &long_a, &request(1), &SubmitOptions::new()).unwrap();
    let consumer = build_job(&s.batch.shared, &long_b, &request(1), &SubmitOptions::new()).unwrap();
    s.batch.waiting.push_back(consumer.clone());
    s.link.respond(|_| {
        vec![v(r#"{"event":"opened","request_id":2,"slot_generation":3,"slot_context":65536}"#), batch_end("open")]
    });
    s.batch.open(&producer, 65536).unwrap();
    {
        let sent = lock(&s.link.sent);
        let open = v(sent.last().unwrap());
        let req_dict = open.as_dict().unwrap()["request"].as_dict().unwrap();
        assert_eq!(int_of(req_dict.get("shared_prefix_tokens")), Some(256));
    }
    assert_eq!(s.batch.active[&2].prefix_cut, 256);
    // H1: Producer with prefix_cut != 0 must not be packed into prefill_batch alongside unrelated prompts.
    s.batch.prefill_batch_op = true;
    s.batch.prefill_rows = Some(4096);
    let unrelated = build_job(&s.batch.shared, &vec![42; 350], &request(1), &SubmitOptions::new()).unwrap();
    s.batch.free_contexts.push(65536);
    s.link.respond(|_| {
        vec![v(r#"{"event":"opened","request_id":3,"slot_generation":4,"slot_context":65536}"#), batch_end("open")]
    });
    s.batch.open(&unrelated, 65536).unwrap();
    let pending = s.batch.pending_prefills();
    assert!(s.batch.prefill_batch_candidates(2, &pending).unwrap().is_empty());
    assert!(s.batch.wait_for_prefix(&consumer));
    s.batch.active.get_mut(&2).unwrap().prefilled = 256;
    assert!(!s.batch.wait_for_prefix(&consumer));

    // H2: Paged Qwen4 never proposes a cut leaving <= 8 trailing tokens (e.g., 324 -> max cut 256, not 320).
    let mut near_a = vec![7; 320];
    near_a.extend(1..5);
    let mut near_b = vec![7; 320];
    near_b.extend(10..14);
    let job_na = build_job(&s.batch.shared, &near_a, &request(1), &SubmitOptions::new()).unwrap();
    let job_nb = build_job(&s.batch.shared, &near_b, &request(1), &SubmitOptions::new()).unwrap();
    s.batch.waiting.clear();
    s.batch.waiting.push_back(job_nb);
    assert_eq!(s.batch.plan_prefix(&job_na), (256, Some(256)));
}

#[test]
fn pass_row_cap_for_arch_mirrors_qwen4_and_flashnext_engine_caps() {
    use super::batch::pass_row_cap_for_arch;
    for arch in ["qwen4_moe", "qwen4_dense"] {
        assert_eq!(pass_row_cap_for_arch(arch, "", 1, 8), 8);
        assert_eq!(pass_row_cap_for_arch(arch, "", 2, 8), 8);
        assert_eq!(pass_row_cap_for_arch(arch, "", 3, 8), 24);
        assert_eq!(pass_row_cap_for_arch(arch, "", 3, 3), 8);
        for c in 4..=8 {
            assert_eq!(pass_row_cap_for_arch(arch, "", c, 8), c * 4);
        }
        for c in 9..=16 {
            assert_eq!(pass_row_cap_for_arch(arch, "", c, 16), 32);
        }
        assert_eq!(pass_row_cap_for_arch(arch, "16", 8, 8), 16);
    }
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 1, 8), 8);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 2, 8), 16);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 3, 8), 16);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 3, 3), 8);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 6, 8), 16);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 8, 8), 32);
    assert_eq!(pass_row_cap_for_arch("qwen4_exp", "", 12, 16), 12);
}

#[test]
fn prepared_open_and_stage_preserve_the_full_request_and_field_order() {
    use super::backend::{build_job, dumps_line, LINE_WRAPPER_BYTES};
    let mut s = scripted();
    let shared = s.batch.shared.clone();
    let ids: Vec<_> = (0..1024).map(|i| (i * 2459) % 248000).collect();
    let mut req = request(8);
    req.seed = u64::MAX;
    let job = build_job(&shared, &ids, &req, &SubmitOptions::new()).unwrap();
    let full = Value::Dict(job.payload.clone());
    let expected = dumps_line(&full, false).unwrap();
    let bound = expected.len() as i64 + LINE_WRAPPER_BYTES;
    shared.config_mut().engine_line_bytes = Some(bound - 1);
    assert!(matches!(build_job(&shared,&ids,&req,&SubmitOptions::new()), Err(SchedError::Api(e)) if e.status == 413));
    shared.config_mut().engine_line_bytes = Some(bound);
    let job = build_job(&shared, &ids, &req, &SubmitOptions::new()).unwrap();
    s.link.respond(|cmd| match cmd.get("op").and_then(Value::as_str) {
        Some("stage") => vec![v(r#"{"event":"staged","state":"none","tokens":0}"#), batch_end("stage")],
        Some("open") => {
            vec![v(r#"{"event":"opened","request_id":1,"slot_generation":2,"slot_context":2048}"#), batch_end("open")]
        }
        other => panic!("{other:?}"),
    });
    s.batch.stage_min_tokens = 1;
    s.batch.stage_job = true;
    s.batch.staged(&job, 0., false, 2, false).unwrap();
    s.batch.free_contexts.push(2048);
    s.batch.open(&job, 2048).unwrap();
    let sent = lock(&s.link.sent);
    let stage =
        Value::Dict(crate::dict! {"op"=>"stage", "request"=>full.clone(), "position"=>2i64, "read"=>0i64,"job"=>1i64});
    let open = Value::Dict(crate::dict! {"op"=>"open", "request_id"=>1i64, "request"=>full});
    assert_eq!(*sent, vec![dumps_line(&stage, false).unwrap(), dumps_line(&open, false).unwrap()]);
}

fn window_backend(max_tokens: i64, stops: &str) -> Batch {
    let s = scripted();
    let mut batch = s.batch;
    let mut entry = live(job(&format!(r#"{{"max_tokens": {max_tokens}, "stop_ids": {stops}, "ids": [1]}}"#)));
    entry.count = 1;
    entry.generation = 5;
    batch.active.insert(1, entry);
    batch
}

#[test]
fn test_spec_window_contract() {
    let batch = window_backend(4, "[99]");
    let mut tokens = IndexMap::new();
    for id in [2, 3, 4] {
        batch.validate_event(&token(1, 5, id), "spec_step", &[1], &mut tokens).expect("in window");
    }
    assert!(err_is_runtime(batch.validate_event(&token(1, 5, 5), "spec_step", &[1], &mut tokens))); // past max
    let mut tokens = IndexMap::new();
    batch.validate_event(&token(1, 5, 99), "spec_step", &[1], &mut tokens).expect("stop");
    assert!(err_is_runtime(batch.validate_event(&token(1, 5, 3), "spec_step", &[1], &mut tokens))); // after stop
    let mut tokens = IndexMap::new();
    batch.validate_event(&token(1, 5, 2), "step", &[1], &mut tokens).expect("one");
    assert!(err_is_runtime(batch.validate_event(&token(1, 5, 3), "step", &[1], &mut tokens)));
}

#[test]
fn test_token_budget_rejects_before_queue() {
    let shared = Shared::new(
        EngineConfig { context: 128, bounds_think_cap: false, ..Default::default() },
        Arc::new(super::clock::SystemClock),
        Arc::new(super::lines::CaptureSink::default()),
    );
    lock(&shared.admission).limit = 2;
    let refused = batch_submit_for_test(&shared, &[1, 2, 3], &request(8));
    assert!(matches!(refused, Err(SchedError::Api(e)) if e.status == 503));
    assert_eq!(shared.pending_tokens(), 0);
}

#[test]
fn test_terminal_contract_rejects_invalid_or_missing_done() {
    let cases: [(i64, &str, Option<&str>); 7] = [
        (8, "[99]", Some(r#""finish_reason": "length", "prompt_tokens": 1, "completion_tokens": 1"#)),
        (8, "[99]", Some(r#""finish_reason": "stop", "prompt_tokens": 1, "completion_tokens": 1"#)),
        (1, "[]", Some(r#""finish_reason": "length", "prompt_tokens": true, "completion_tokens": 1"#)),
        (1, "[]", Some(r#""finish_reason": "length", "prompt_tokens": 1, "completion_tokens": true"#)),
        (1, "[]", None),
        (8, "[2]", None),
        (8, "[2]", Some(r#""finish_reason": "length", "prompt_tokens": 1, "completion_tokens": 1"#)),
    ];
    for (max_tokens, stops, done) in cases {
        let s = scripted();
        let mut batch = s.batch;
        let j = job(&format!(r#"{{"ids": [1], "max_tokens": {max_tokens}, "stop_ids": {stops}}}"#));
        let mut entry = live(j.clone());
        entry.generation = 2;
        batch.active.insert(900, entry);
        s.link.push([token(900, 2, 2)]);
        if let Some(done) = done {
            s.link.push([v(&format!(r#"{{"event": "done", "request_id": 900, "slot_generation": 2, {done}}}"#))]);
        }
        s.link.push([batch_end("step")]);
        assert!(
            err_is_runtime(batch.command(d(r#"{"op": "step", "request_ids": [900]}"#), None)),
            "{max_tokens} {stops} {done:?}"
        );
        assert!(j.events.is_empty());
        assert_eq!(batch.active[&900].count, 0);
    }
}

#[test]
fn test_stale_generation_is_fatal() {
    let s = scripted();
    let mut batch = s.batch;
    let mut entry = live(job(r#"{"ids": [1], "max_tokens": 8}"#));
    entry.generation = 2;
    batch.active.insert(900, entry);
    assert!(err_is_runtime(batch.validate_event(&token(900, 1, 2), "step", &[900], &mut IndexMap::new())));
}

#[test]
fn test_interleave_range() {
    for bad in [-1, 48] {
        assert!(matches!(
            plan(&BatchOptions { context: 128, streams: 2, prefill_interleave: bad, ..BatchOptions::default() }),
            Err(SchedError::Value(_))
        ));
    }
}

fn nano_side_request(max_tokens: i64) -> Scripted {
    let mut s = backend_with(&[(1, 8192, 8), (2, 40, max_tokens)]);
    s.clock.set(0.0);
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.prefill_rows = Some(512);
    open_scripted(&mut s, 1, 0);
    open_scripted(&mut s, 2, 0);
    s.link.push([token(2, 2, 5), v(r#"{"event":"batch_end","op":"prefill","cursor":40}"#)]);
    assert!(s.batch.schedule().unwrap());
    assert!(s.batch.active[&2].ready);
    let mut cursor = 0;
    s.link.respond(move |cmd| {
        let op = cmd.get("op").unwrap().as_str().unwrap();
        let mut events = Vec::new();
        for id in cmd.get("request_ids").and_then(Value::as_list).unwrap_or_default() {
            let id = int_of(Some(id)).unwrap() as u64;
            events.push(token(id, id, 6));
        }
        if op == "prefill" {
            if !events.is_empty() {
                events.push(v(r#"{"event":"batch_part","op":"verify_step"}"#));
            }
            cursor += 512;
            events.push(v(&format!(r#"{{"event":"batch_end","op":"prefill","cursor":{cursor}}}"#)));
        } else {
            events.push(batch_end(op));
        }
        events
    });
    s
}

#[test]
fn nano_short_decoder_yields_after_a_bounded_burst() {
    let mut s = nano_side_request(300);
    for _ in 0..2 {
        let before = s.batch.active[&1].prefilled;
        for _ in 0..32 {
            assert!(s.batch.schedule().unwrap());
            assert_eq!(s.batch.active[&1].prefilled, before);
        }
        assert!(s.batch.schedule().unwrap());
        assert_eq!(s.batch.active[&1].prefilled, before + 512);
    }
    assert_eq!(s.batch.active[&2].count, 1 + 2 * 33);
}

#[test]
fn nano_burst_expires_and_rechecks_the_live_set() {
    let mut s = nano_side_request(300);
    for tick in 0..=4 {
        s.clock.set(tick as f64 * 0.2);
        assert!(s.batch.schedule().unwrap());
    }
    assert_eq!(s.batch.active[&1].prefilled, 512);
    s.batch.active[&2].job.cancel_job();
    assert!(s.batch.cancelled().unwrap());
    s.link.respond(|_| vec![v(r#"{"event":"batch_end","op":"prefill","cursor":4608}"#)]);
    assert!(s.batch.schedule().unwrap());
    let logs = s.sink.bodies("crucible_prefill");
    let chunks: Vec<_> = logs.iter().map(|line| int_of(line.get("chunk_rows"))).collect();
    assert_eq!(chunks, [Some(40), Some(512), Some(4096)]);
}

#[test]
fn nano_burst_keeps_other_schedules_and_short_prefills() {
    for case in ["long", "multiple", "blocked peer", "disabled", "other", "short prompt", "one grid", "exact"] {
        let mut s = nano_side_request(if case == "long" { 4096 } else { 300 });
        match case {
            "multiple" | "blocked peer" => {
                let mut other = live(job(r#"{"ids":[1],"max_tokens":4096,"spec":3}"#));
                if case == "blocked peer" {
                    let queue = &other.job.events;
                    while queue.qsize() < queue.maxsize() - 8 {
                        queue.put_nowait(token(3, 3, 7)).unwrap();
                    }
                }
                other.generation = 3;
                other.ready = true;
                other.last_step = Some(0.0);
                s.batch.active.insert(3, other);
            }
            "disabled" => s.batch.prefill_interleave = 0,
            "other" => s.batch.shared.config_mut().model.arch = "qwen4_exp".into(),
            "short prompt" => s.batch.active.get_mut(&1).unwrap().resumed_prompt_len = Some(1024),
            "one grid" => s.batch.active.get_mut(&1).unwrap().resumed_prompt_len = Some(4096),
            "exact" => {
                s.batch.prefill_rows = Some(256);
                s.batch.interleave_min_rows = 0;
            }
            _ => {}
        }
        assert!(s.batch.schedule().unwrap());
        assert_eq!(s.link.ops().last().unwrap(), "prefill", "{case}");
    }
}

#[test]
fn nano_slow_steps_do_not_renew_the_burst() {
    let mut s = nano_side_request(300);
    for _ in 0..4 {
        assert!(s.batch.schedule().unwrap());
        s.clock.advance(0.28); // Longer than the normal 250 ms decode deadline.
    }
    assert_eq!(s.batch.active[&1].prefilled, 512);
    assert_eq!(s.batch.active[&2].count, 5);
}

#[test]
fn nano_burst_uses_the_resumed_budget_and_respects_backpressure() {
    let mut s = nano_side_request(4096);
    let entry = s.batch.active.get_mut(&2).unwrap();
    entry.already_emitted = 4096 - 513;
    entry.resumed_max_tokens = Some(513);
    assert!(s.batch.schedule().unwrap());
    assert_eq!(s.batch.active[&2].count, 2);
    let queue = &s.batch.active[&2].job.events;
    while queue.qsize() < queue.maxsize() - 2 {
        queue.put_nowait(token(2, 2, 7)).unwrap();
    }
    assert!(s.batch.schedule().unwrap());
    assert_eq!(s.batch.active[&2].count, 2);
    assert_eq!(s.batch.active[&1].prefilled, 512);
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config { cases: 48, failure_persistence: None, ..Default::default() })]
    #[test]
    fn nano_burst_bounds_hold_across_clock_advances(delays in proptest::collection::vec(0u16..400, 35..50)) {
        let mut s = nano_side_request(300);
        s.batch.active.get_mut(&1).unwrap().resumed_prompt_len = Some(32_768);
        let mut start = None;
        let mut steps = 0;
        for delay in delays {
            s.clock.advance(f64::from(delay) / 1000.0);
            let now = s.clock.monotonic_now();
            let before = s.batch.active[&1].prefilled;
            assert!(s.batch.schedule().unwrap());
            if s.batch.active[&1].prefilled > before {
                steps = 0;
                start = None;
            } else {
                steps += 1;
                assert!(steps <= 32 && now < *start.get_or_insert(now) + 0.75);
            }
        }
        assert!(s.batch.active[&1].prefilled > 0);
    }
}

#[test]
fn nano_burst_stops_when_a_step_pauses_the_prefiller() {
    let mut s = nano_side_request(300);
    s.link.respond(|_| {
        vec![token(2, 2, 6), v(r#"{"event":"paused","request_id":1,"slot_generation":1}"#), batch_end("step")]
    });
    assert!(s.batch.schedule().unwrap());
    assert!(!s.batch.active.contains_key(&1));
    assert_eq!(s.batch.paused.front().unwrap().original_request_id, 1);
    assert_eq!(s.batch.active[&2].count, 2);
}

#[test]
fn nano_interleave_reserves_one_pass_per_chunk() {
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.model_layers = 72;
    s.batch.prefill_rows = Some(512);
    s.batch.interleave_min_rows = 0;
    let decoder = job_with(d(r#"{"ids":[1],"max_tokens":16}"#), s.batch.pass_event_budget());
    let mut ready = live(decoder.clone());
    ready.ready = true;
    s.batch.active.insert(2, ready);
    for every in 1..=47 {
        s.batch.prefill_interleave = every;
        assert_eq!(s.batch.interleave_decoders(1, 256).unwrap(), vec![2], "every={every}");
    }
    assert!(decoder.events.put_nowait(token(2, 2, 3)).is_ok());
    assert!(s.batch.interleave_decoders(1, 256).unwrap().is_empty());
}

#[test]
fn nano_layer_interleave_reserves_multi_pass_at_2048() {
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.model_layers = 72;
    s.batch.prefill_rows = Some(2048);
    s.batch.prefill_interleave = 8;
    s.batch.interleave_min_rows = 256;
    let need = s.batch.pass_event_budget() * super::scheduler::interleave_passes(8, 72);
    assert_eq!(super::scheduler::interleave_passes(8, 72), 9);
    let decoder = job_with(d(r#"{"ids":[1],"max_tokens":64}"#), need);
    let mut ready = live(decoder.clone());
    ready.ready = true;
    s.batch.active.insert(2, ready);
    assert_eq!(s.batch.interleave_decoders(1, 2048).unwrap(), vec![2]);
    // One fewer free event than all 9 passes must hold back the decoder cleanly.
    assert!(decoder.events.put_nowait(token(2, 2, 3)).is_ok());
    assert!(s.batch.interleave_decoders(1, 2048).unwrap().is_empty());
}

#[test]
fn nano_layer_interleave_multi_part_prunes_finished_decoder_and_switches_to_solo_tree() {
    let mut s = scripted();
    s.batch.shared.config_mut().model.arch = "nemochonk".into();
    s.batch.streams = 8;
    s.batch.model_layers = 72;
    s.batch.prefill_rows = Some(2048);
    s.batch.prefill_interleave = 8;
    s.batch.interleave_min_rows = 256;
    let cap = 32 + s.batch.pass_event_budget() * super::scheduler::interleave_passes(8, 72);
    let j1 = job_with(d(r#"{"ids":[1],"max_tokens":2,"spec":5}"#), cap);
    let j2 = job_with(d(r#"{"ids":[1],"max_tokens":64,"spec":5}"#), cap);
    let pf = job_with(d(&format!(r#"{{"ids":{},"max_tokens":8}}"#, range_ids(4096))), cap);
    for (id, j, ready, count) in [(1, j1.clone(), true, 1), (2, j2.clone(), true, 1), (3, pf.clone(), false, 0)] {
        let mut e = live(j);
        e.generation = id;
        e.ready = ready;
        e.count = count;
        e.prefilled = if ready { 1 } else { 0 };
        s.batch.active.insert(id, e);
    }
    s.link.push([
        // Pass 1: both decoders step (2-decoder verify cap = 4 + 4 = 8 rows); decoder 1 finishes.
        token(1, 1, 10),
        v(r#"{"event":"done","request_id":1,"slot_generation":1,"finish_reason":"length","prompt_tokens":1,"completion_tokens":2}"#),
        token(2, 2, 20),
        v(r#"{"event":"batch_part","op":"verify_step","pass_rows":8}"#),
        // Pass 2 & 3: solo decoder 2 steps with single-slot depth-5 tree (8 rows!).
        token(2, 2, 21),
        v(r#"{"event":"batch_part","op":"verify_step","pass_rows":8}"#),
        token(2, 2, 22),
        v(r#"{"event":"batch_part","op":"verify_step","pass_rows":8}"#),
        v(r#"{"event":"batch_end","op":"prefill","cursor":2048}"#),
    ]);
    s.batch.prefill(3).unwrap();
    assert!(!s.batch.active.contains_key(&1));
    assert_eq!(s.batch.active[&2].count, 4);
    assert_eq!(s.batch.active[&3].prefilled, 2048);
}

#[test]
fn nano_event_capacity_grows_for_72_layer_interleave() {
    use super::batch_backend::interleave_event_capacity;
    let pass_events = super::scheduler::PASS_EVENTS;
    let base_48 = 32 + pass_events * 6;
    assert_eq!(interleave_event_capacity(base_48, 0, 72, pass_events), base_48);
    // Default every=8 on 72-layer Nano: 9 passes * PASS_EVENTS (17) + 32 = 185 (> 48-layer default 134).
    let at8 = interleave_event_capacity(base_48, 8, 72, pass_events);
    assert_eq!(at8, 32 + pass_events * 9);
    assert!(at8 > base_48);
    // Extreme every=1 on 72-layer Nano: 70 passes * PASS_EVENTS + 32.
    let at1 = interleave_event_capacity(base_48, 1, 72, pass_events);
    assert_eq!(at1, 32 + pass_events * super::scheduler::interleave_passes(1, 72));
    for every in 1..=47 {
        let cap = interleave_event_capacity(base_48, every, 72, pass_events);
        let need = pass_events * super::scheduler::interleave_passes(every, 72);
        assert!(cap >= need + 32, "every={every} cap={cap} need={need}");
    }
}

#[test]
fn nano_lookup_can_verify_more_rows_than_the_mtp_depth() {
    for rows in [8, 9] {
        let mut s = scripted();
        s.batch.shared.config_mut().model.arch = "nemochonk".into();
        let request = job(r#"{"ids":[1],"max_tokens":16,"spec":3,"lookup":7}"#);
        let mut entry = live(request.clone());
        entry.generation = 1;
        s.batch.active.insert(1, entry);
        s.link.push([
            token(1, 1, 3),
            v(&format!(r#"{{"event":"batch_end","op":"spec_step","pass_rows":{rows}}}"#)),
        ]);
        let result = s.batch.command(d(r#"{"op":"spec_step","request_id":1}"#), None);
        if rows == 8 {
            result.unwrap();
            assert_eq!(int_of(request.turn_get("pass_rows").as_ref()), Some(rows));
        } else {
            assert!(err_is_runtime(result));
        }
    }
}

#[test]
fn nano_counts_only_single_slot_tree_siblings() {
    // Issue #270: a single active Nano decoder uses tree siblings regardless of configured stream count.
    for (streams, spec, limit) in [
        (1, 2, 3),
        (1, 3, 6),
        (1, 4, 7),
        (1, 5, 8),
        (4, 3, 6),
        (4, 5, 8),
        (8, 4, 7),
        (8, 5, 8),
    ] {
        for rows in [limit, limit + 1] {
            let mut s = scripted();
            s.batch.shared.config_mut().model.arch = "nemochonk".into();
            s.batch.streams = streams;
            let request = job(&format!(r#"{{"ids":[1],"max_tokens":16,"spec":{spec}}}"#));
            let mut entry = live(request.clone());
            entry.generation = 1;
            s.batch.active.insert(1, entry);
            s.link.push([
                token(1, 1, 3),
                v(&format!(r#"{{"event":"batch_end","op":"spec_step","pass_rows":{rows}}}"#)),
            ]);
            let result = s.batch.command(d(r#"{"op":"spec_step","request_id":1}"#), None);
            assert_eq!(result.is_ok(), rows == limit, "single streams={streams} spec={spec} rows={rows}");
        }
    }
    // Multi-decoder passes cap MTP depth at 3 per decoder (no tree siblings: 4 rows per slot).
    for (streams, spec, limit) in [(4, 5, 8), (8, 4, 8)] {
        for rows in [limit, limit + 1] {
            let mut s = scripted();
            s.batch.shared.config_mut().model.arch = "nemochonk".into();
            s.batch.streams = streams;
            for id in 1..=2 {
                let mut entry = live(job(&format!(r#"{{"ids":[1],"max_tokens":16,"spec":{spec}}}"#)));
                entry.generation = id;
                s.batch.active.insert(id, entry);
            }
            s.link.push([
                token(1, 1, 3),
                token(2, 2, 4),
                v(&format!(r#"{{"event":"batch_end","op":"verify_step","pass_rows":{rows}}}"#)),
            ]);
            let result = s.batch.command(d(r#"{"op":"verify_step","request_ids":[1,2]}"#), None);
            assert_eq!(result.is_ok(), rows == limit, "multi streams={streams} spec={spec} rows={rows}");
        }
    }
}

#[test]
fn nano_lookup_respects_the_packed_target_capacity() {
    for rows in [32, 33, 64] {
        let mut s = scripted();
        s.batch.shared.config_mut().model.arch = "nemochonk".into();
        for id in 1..=8 {
            let mut entry = live(job(r#"{"ids":[1],"max_tokens":16,"spec":3,"lookup":7}"#));
            entry.generation = id;
            s.batch.active.insert(id, entry);
            s.link.push([token(id, id, 3)]);
        }
        s.link.push([v(&format!(r#"{{"event":"batch_end","op":"verify_step","pass_rows":{rows}}}"#))]);
        let cmd = d(r#"{"op":"verify_step","request_ids":[1,2,3,4,5,6,7,8]}"#);
        let result = s.batch.command(cmd, None);
        assert_eq!(result.is_ok(), rows == 32);
    }
}

#[test]
fn nano_counts_verified_rows_including_rejected_drafts() {
    // A legacy Nano plugin omits pass_rows. Other architectures still use their own row caps.
    let report = r#", "pass_rows": 26"#;
    for (arch, field, expected) in [
        ("nemochonk", report, 26),
        ("nemochonk", "", 8),
        ("qwen4_exp", report, 32),
        ("qwen4_moe", report, 32),
    ] {
        let mut s = scripted();
        s.batch.shared.config_mut().model.arch = arch.into();
        for id in 1..=8 {
            let mut entry = live(job(r#"{"ids":[1],"max_tokens":16,"spec":3}"#));
            entry.generation = id;
            s.batch.active.insert(id, entry);
            s.link.push([token(id, id, 3)]);
        }
        s.link.push([v(&format!(r#"{{"event":"batch_end","op":"verify_step"{field}}}"#))]);
        s.batch.command(d(r#"{"op":"verify_step","request_ids":[1,2,3,4,5,6,7,8]}"#), None).unwrap();
        for entry in s.batch.active.values() {
            assert_eq!(int_of(entry.job.turn_get("pass_rows").as_ref()), Some(expected));
        }
    }
}

#[test]
fn nano_interleaved_rows_must_cover_the_tokens_and_fit_the_request() {
    // With spec=3 and one active interleaved decoder, TreeRows(3) = 6 rows fit; 1 (< emitted 2) and 7 (> 6) fail.
    for rows in ["1", "3", "6", "7", "true", "null", "3.0"] {
        let mut s = scripted();
        s.batch.shared.config_mut().model.arch = "nemochonk".into();
        s.batch.active.insert(1, live(job(r#"{"ids":[1],"max_tokens":4}"#)));
        let decoder = job(r#"{"ids":[1],"max_tokens":16,"spec":3}"#);
        let mut entry = live(decoder.clone());
        entry.generation = 2;
        s.batch.active.insert(2, entry);
        s.link.push([
            token(2, 2, 3),
            token(2, 2, 4),
            v(&format!(r#"{{"event":"batch_part","op":"verify_step","pass_rows":{rows}}}"#)),
            batch_end("prefill"),
        ]);
        let result = s.batch.command(d(r#"{"op":"prefill","request_id":1,"request_ids":[2],"every":1}"#), None);
        if rows == "3" || rows == "6" {
            result.unwrap();
            assert_eq!(int_of(decoder.turn_get("pass_rows").as_ref()), Some(rows.parse::<i64>().unwrap()));
        } else {
            assert!(err_is_runtime(result), "{rows}");
            assert!(decoder.events.is_empty());
            assert!(decoder.turn_get("pass_rows").is_none());
        }
    }
}

#[test]
fn test_interleave_decoders_uses_model_layer_count() {
    // every=8: 40 layers run 5 passes (45 events), 48 layers (also the fallback) 6 passes (54 events).
    for (layers, expected) in [(40, vec![2u64]), (48, vec![]), (super::scheduler::MODEL_LAYERS, vec![])] {
        let s = scripted();
        let mut batch = s.batch;
        batch.prefill_interleave = 8;
        batch.interleave_min_rows = 0;
        batch.spec_span = 8;
        batch.output_timeout = 1.0;
        batch.model_layers = layers;
        let decoder = job_with(d(r#"{"ids": [1], "max_tokens": 16, "spec": 0}"#), 50);
        for _ in 0..5 {
            assert!(decoder.events.put_nowait(v(r#"{"event": "token", "id": 1}"#)).is_ok());
            // 45 free places
        }
        batch.active.insert(1, live(job(&format!(r#"{{"ids": {}, "max_tokens": 2, "spec": 0}}"#, range_ids(40)))));
        let mut ready = live(decoder);
        ready.ready = true;
        batch.active.insert(2, ready);
        assert_eq!(batch.interleave_decoders(1, 40).expect("decoders"), expected);
    }
}

// ---- test_batch_scheduler.py (backend parts)

#[test]
fn test_backend_marks_think_cap_continuations() {
    let s = scripted();
    let mut batch = s.batch;
    let first = job(r#"{"ids": [1, 2, 3]}"#);
    let mut a = live(job(&format!(r#"{{"ids": {}}}"#, range_ids(40))));
    a.admitted_at = 2.0;
    let mut parts = super::job::JobParts::new(d(r#"{"ids": [1, 2, 3, 4]}"#), 0.0);
    parts.after = Some(first);
    let mut b = live(SchedJob::from_parts(parts));
    b.admitted_at = 3.0;
    b.prefilled = 1;
    batch.active.insert(1, a);
    batch.active.insert(2, b);
    assert_eq!(
        batch.pending_prefills(),
        vec![PendingPrefill::new(1, 40, 2.0), PendingPrefill { continuation: true, ..PendingPrefill::new(2, 3, 3.0) }]
    );
}

#[test]
fn test_a_capped_job_holds_new_chunks_until_it_closes() {
    let s = scripted();
    let mut batch = s.batch;
    let now = s.clock.monotonic_now();
    let capped = job(r#"{"ids": [1, 2, 3]}"#);
    capped.set_think_cap(Some(1));
    let mut first = live(capped.clone());
    first.capped_at = Some(now);
    batch.active.insert(1, first);
    assert!(batch.awaiting_continuation());
    capped.cancel_job();
    assert!(batch.awaiting_continuation());
    let old = job(r#"{"ids": [1]}"#);
    old.set_think_cap(Some(1));
    let mut entry = live(old);
    entry.capped_at = Some(now - 1.0);
    batch.active = IndexMap::from([(1, entry)]);
    assert!(!batch.awaiting_continuation());
    let mut disarmed = live(job(r#"{"ids": [1]}"#));
    disarmed.capped_at = Some(now);
    batch.active = IndexMap::from([(1, disarmed)]);
    assert!(!batch.awaiting_continuation());
    batch.active.clear();
    assert!(!batch.awaiting_continuation());
}

#[test]
fn test_progress_matches_reported_chunk_size() {
    for (rows, expected, rate) in
        [(None, 0, Some(1000.0)), (Some(8), 24, None), (Some(0), 24, None), (Some(16), 40, None)]
    {
        let s = scripted();
        let mut batch = s.batch;
        batch.prefill_rows = rows;
        batch.prefill_rate = 1000.0;
        batch.active.insert(1, live(job(&format!(r#"{{"ids": {}, "max_tokens": 4}}"#, range_ids(40)))));
        batch.command_stub = Some(Box::new(|_, _| (0.0, 0.01)));
        for _ in 0..3 {
            batch.prefill(1).expect("prefill");
        }
        assert_eq!(batch.active[&1].prefilled, expected, "{rows:?}");
        if let Some(rate) = rate {
            assert_eq!(batch.prefill_rate, rate);
        }
        assert!(batch.prefill_rate > 1.0);
    }
}

#[test]
fn test_invalid_rows_rejected() {
    for rows in ["true", "-1", "4097", "\"8\"", "null"] {
        let (mut check, mut config) = ready_check(1, 1);
        let ready = v(&format!(
            r#"{{"event": "ready", "context": 1, "streams": 1, "protocol": "batch-v1", "prefill_rows": {rows}}}"#
        ));
        assert!(err_is_runtime(check.validate(&mut config, &ready)), "{rows}");
    }
}

/// RestoredRemainingTest.backend: A is a 100K follow-up that restores 99K; B is a cold 30K turn admitted earlier.
fn restored_backend() -> Scripted {
    let mut s = scripted();
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    for (id, count, admitted) in [(1u64, 100_000, 5.0), (2, 30_000, 0.0)] {
        let mut entry = live(job(&format!(r#"{{"ids": {}, "max_tokens": 4, "stop_ids": []}}"#, range_ids(count))));
        entry.admitted_at = admitted;
        entry.slot_context = 262144;
        s.batch.active.insert(id, entry);
    }
    s
}

fn open_scripted(s: &mut Scripted, id: u64, cached: i64) {
    s.link.push([
        v(&format!(r#"{{"event": "opened", "request_id": {id}, "slot_generation": {id}, "slot_context": 262144, "cached_tokens": {cached}}}"#)),
        batch_end("open"),
    ]);
    s.batch.command(d(&format!(r#"{{"op": "open", "request_id": {id}, "request": {{}}}}"#)), None).expect("open");
}

/// RestoredRemainingTest.chunk: one prefill command with metrics.now() at 10.0 and 10.1.
fn chunk(s: &mut Scripted, boundary: &str) -> Result<(), SchedError> {
    s.link.push([v(boundary)]);
    s.clock.script_now(&[10.0, 10.1]);
    let result = s.batch.prefill(1);
    lock(&s.clock.now_script).clear();
    result
}

fn remaining(batch: &Batch) -> Vec<(u64, i64)> {
    batch.pending_prefills().iter().map(|p| (p.request_id, p.remaining)).collect()
}

fn last_rows(s: &Scripted) -> Option<i64> {
    s.batch.shared.trace.since(0.0).last().and_then(|e| e.rows)
}

#[test]
fn test_cached_follow_up_goes_before_cold_prefill() {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 99_000);
    open_scripted(&mut s, 2, 0);
    assert_eq!(remaining(&s.batch), vec![(1, 1_000), (2, 30_000)]);
    assert_eq!(choose(6.0, &[], &s.batch.pending_prefills(), 0.0, s.batch.prefill_rate), Some(Action::Prefill(1)));
}

#[test]
fn test_reported_cursor_sets_progress_and_a_head_chunk_does_not_inflate_the_rate() {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 99_000);
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill", "cursor": 99008}"#).expect("chunk");
    assert_eq!(s.batch.active[&1].prefilled, 99_008);
    assert!(s.batch.prefill_rate < 5000.0);
    assert_eq!(last_rows(&s), Some(8));
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill", "cursor": 100000}"#).expect("chunk");
    assert_eq!(s.batch.active[&1].prefilled, 100_000);
    assert_eq!(last_rows(&s), Some(992));
    assert!((s.batch.prefill_rate - (0.7 * 1000.0 + 0.3 * 9920.0)).abs() < 1e-6);
}

#[test]
fn test_engine_without_cursor_keeps_the_rate_after_a_restore() {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 99_000);
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill"}"#).expect("chunk");
    assert_eq!(s.batch.active[&1].prefilled, 100_000);
    assert_eq!(s.batch.prefill_rate, 1000.0);
    assert!(s.sink.bodies("crucible_prefill")[0].get("chunk_rows").is_none());
}

#[test]
fn exact_prompt_replay_needs_a_first_token_for_the_restored_request() {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 100_000);
    let boundary = r#"{"event":"batch_end","op":"prefill","cursor":100000}"#;
    assert!(err_is_runtime(chunk(&mut s, boundary)));

    let mut s = restored_backend();
    open_scripted(&mut s, 1, 100_000);
    s.link.push([token(1, 1, 42)]);
    chunk(&mut s, boundary).expect("replay saved logits");
    assert_eq!(last_rows(&s), Some(0));
    assert!(s.batch.active[&1].ready);
    assert_eq!(s.batch.prefill_rate, 1000.0);
}

#[test]
fn test_invalid_cursor_is_fatal() {
    for cursor in ["99000", "100001", "\"99008\"", "true"] {
        let mut s = restored_backend();
        open_scripted(&mut s, 1, 99_000);
        let boundary = format!(r#"{{"event": "batch_end", "op": "prefill", "cursor": {cursor}}}"#);
        assert!(err_is_runtime(chunk(&mut s, &boundary)), "{cursor}");
    }
}

#[test]
fn test_interleaved_chunk_reports_its_cursor() {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 99_000);
    {
        let decoder = s.batch.active.get_mut(&2).expect("decoder");
        decoder.generation = 2;
        decoder.ready = true;
    }
    s.link.push([
        token(2, 2, 5),
        v(r#"{"event": "batch_part", "op": "verify_step"}"#),
        v(r#"{"event": "batch_end", "op": "prefill", "cursor": 99008, "engine_s": 0.25}"#),
    ]);
    s.batch
        .command(d(r#"{"op": "prefill", "request_id": 1, "request_ids": [2], "every": 10}"#), Some(4096))
        .expect("prefill");
    assert_eq!(s.batch.prefill_cursor, Some(99_008));
    assert_eq!(s.batch.active[&2].count, 1);
    let entries = s.batch.shared.trace.since(0.0);
    let ops: Vec<&str> = entries[entries.len() - 2..].iter().map(|e| e.op.as_str()).collect();
    assert_eq!(ops, vec!["verify_step", "prefill"]);
    assert_eq!(entries.last().and_then(|e| e.rows), Some(8));
}

fn copied_backend() -> Scripted {
    let mut s = restored_backend();
    open_scripted(&mut s, 1, 0);
    s
}

#[test]
fn test_whole_end_copy_is_progress_and_keeps_the_rate() {
    let mut s = copied_backend();
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill", "restored": 100000, "engine_s": 0.01}"#).expect("chunk");
    assert_eq!(s.batch.active[&1].prefilled, 100_000);
    assert_eq!(s.batch.prefill_rate, 1000.0);
    assert_eq!(last_rows(&s), Some(0));
}

#[test]
fn test_partial_copy_counts_only_the_rows_that_ran() {
    let mut s = copied_backend();
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill", "cursor": 100000, "restored": 99000, "engine_s": 0.1}"#)
        .expect("chunk");
    assert_eq!(s.batch.active[&1].prefilled, 100_000);
    assert_eq!(last_rows(&s), Some(1_000));
    let lines = s.sink.bodies("crucible_prefill");
    assert_eq!(int_of(lines.last().unwrap().get("chunk_rows")), Some(1_000));
    assert!((s.batch.prefill_rate - (0.7 * 1000.0 + 0.3 * 10_000.0)).abs() < 1e-6);
}

#[test]
fn test_srpt_keeps_the_donor_first_after_twin_copies() {
    let mut s = copied_backend();
    for _ in 0..3 {
        s.batch.active.get_mut(&1).expect("entry").prefilled = 0;
        chunk(&mut s, r#"{"event": "batch_end", "op": "prefill", "restored": 100000}"#).expect("chunk");
    }
    let pending = [PendingPrefill::new(11, 33_828, 0.0), PendingPrefill::new(14, 16_420, 0.02)];
    assert_eq!(choose(8.5, &[], &pending, 0.0, s.batch.prefill_rate), Some(Action::Prefill(14)));
}

#[test]
fn test_invalid_restored_rows_are_fatal() {
    for boundary in [
        r#""restored": 0"#,
        r#""restored": -1"#,
        r#""restored": true"#,
        r#""restored": "5""#,
        r#""restored": 100001"#,
        r#""restored": 99000"#,
        r#""restored": 99000, "cursor": 99000"#,
    ] {
        let mut s = copied_backend();
        let text = format!(r#"{{"event": "batch_end", "op": "prefill", {boundary}}}"#);
        assert!(err_is_runtime(chunk(&mut s, &text)), "{boundary}");
    }
}

/// EncoderRowsTest.backend: a 2560x1440 screenshot turn (3,600 rows, 29 slices) and a text turn of 5,000 rows.
fn encoder_backend() -> Scripted {
    let mut s = restored_backend();
    s.batch.prefill_rate = 1500.0;
    s.batch.active.clear();
    for (id, count, slices) in [(1u64, 3_600, 29), (2, 5_000, 0)] {
        let mut entry =
            live(job(&format!(r#"{{"ids": {}, "max_tokens": 4, "stop_ids": [], "spec": 0}}"#, range_ids(count))));
        entry.admitted_at = 1.0;
        entry.slot_context = 262144;
        entry.vision_slices = slices;
        s.batch.active.insert(id, entry);
    }
    s
}

#[test]
fn test_a_longer_text_turn_goes_before_an_image_turn_of_more_work() {
    let mut s = encoder_backend();
    assert_eq!(remaining(&s.batch), vec![(1, 3_600 + 3_306), (2, 5_000)]);
    assert_eq!(choose(1.5, &[], &s.batch.pending_prefills(), 0.0, s.batch.prefill_rate), Some(Action::Prefill(2)));
    s.batch.active.get_mut(&1).expect("entry").vision_slices = 0;
    assert_eq!(choose(1.5, &[], &s.batch.pending_prefills(), 0.0, s.batch.prefill_rate), Some(Action::Prefill(1)));
}

#[test]
fn test_a_slice_command_lowers_the_remaining_work_and_feeds_the_slice_time() {
    let mut s = encoder_backend();
    chunk(&mut s, r#"{"event": "batch_end", "op": "prefill"}"#).expect("slice");
    let entry = &s.batch.active[&1];
    assert_eq!((entry.vision_slices, entry.prefilled), (28, 0));
    assert!((s.batch.encoder_slice_seconds - (0.7 * 0.076 + 0.3 * 0.1)).abs() < 1e-9);
    assert_eq!(s.batch.prefill_rate, 1500.0);
    let expected = 3_600 + super::scheduler::py_round(28.0 * s.batch.encoder_slice_seconds * 1500.0);
    assert_eq!(remaining(&s.batch)[0], (1, expected));
}

fn slice(s: &mut Scripted, seconds: f64) {
    s.link.push([batch_end("prefill")]);
    s.clock.script_now(&[10.0, 10.0 + seconds]);
    s.batch.prefill(1).expect("slice");
    lock(&s.clock.now_script).clear();
}

#[test]
fn test_each_slice_sample_is_held_to_the_band() {
    let mut s = encoder_backend();
    slice(&mut s, 2.5);
    assert!((s.batch.encoder_slice_seconds - (0.7 * 0.076 + 0.3 * ENCODER_SLICE_BAND.1)).abs() < 1e-9);
    assert_eq!(s.batch.active[&1].vision_slices, 28);
    let before = s.batch.encoder_slice_seconds;
    slice(&mut s, 0.001);
    assert!((s.batch.encoder_slice_seconds - (0.7 * before + 0.3 * ENCODER_SLICE_BAND.0)).abs() < 1e-9);
}

#[test]
fn test_a_slice_command_with_decoders_does_not_feed_the_slice_time() {
    let mut s = encoder_backend();
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_interleave = 10;
    let roomy = job_with(s.batch.active[&2].job.payload.clone(), 256);
    {
        let entry = s.batch.active.get_mut(&2).expect("entry");
        entry.ready = true;
        entry.job = roomy;
    }
    assert_eq!(s.batch.interleave_decoders(1, 3_600).expect("decoders"), vec![2]);
    s.link.push([batch_end("prefill")]);
    s.clock.script_now(&[10.0, 10.9]);
    s.batch.prefill(1).expect("slice");
    assert_eq!(s.batch.encoder_slice_seconds, 0.076);
    assert_eq!(s.batch.active[&1].vision_slices, 28);
}

#[test]
fn test_a_failed_slice_does_not_feed_the_slice_time() {
    // The Python test deletes active[1] after the command; here the engine fails the request (a changed image file).
    let mut s = encoder_backend();
    s.batch.active.get_mut(&1).expect("entry").generation = 5;
    s.link.push([v(r#"{"event": "error", "request_id": 1, "slot_generation": 5, "error": "an image file does not match its digest", "recoverable": true}"#), batch_end("prefill")]);
    s.clock.script_now(&[10.0, 10.1]);
    s.batch.prefill(1).expect("slice");
    assert!(!s.batch.active.contains_key(&1));
    assert_eq!(s.batch.encoder_slice_seconds, 0.076);
}

#[test]
fn test_a_first_image_counts_at_the_default_slice_time_and_rate() {
    let mut s = restored_backend();
    s.batch.active.clear();
    let mut entry = live(job(&format!(r#"{{"ids": {}, "max_tokens": 4, "stop_ids": []}}"#, range_ids(3_600))));
    entry.admitted_at = 1.0;
    entry.vision_slices = 29;
    s.batch.active.insert(1, entry);
    assert_eq!(remaining(&s.batch), vec![(1, 3_600 + super::scheduler::py_round(29.0 * 0.076 * 1000.0))]);
    assert_eq!(
        super::scheduler::encoder_rows(1 << 20, 0.076, 1000.0),
        super::scheduler::py_round(ENCODER_SLICES_MAX as f64 * 0.076 * 1000.0)
    );
}

#[test]
fn test_aging_counts_the_encoder_work() {
    let mut s = encoder_backend();
    s.batch.active.get_mut(&1).expect("entry").admitted_at = 0.0;
    s.batch.active.get_mut(&2).expect("entry").admitted_at = 0.1;
    assert_eq!(choose(6.0, &[], &s.batch.pending_prefills(), 0.0, s.batch.prefill_rate), Some(Action::Prefill(2)));
    s.batch.active.get_mut(&1).expect("entry").vision_slices = 0;
    assert_eq!(choose(6.0, &[], &s.batch.pending_prefills(), 0.0, s.batch.prefill_rate), Some(Action::Prefill(1)));
}

// ---- test_sched_l2.py

/// backend_with(*lives, rows=4096, interleave=10)
fn backend_with(lives: &[(u64, i64, i64)]) -> Scripted {
    let mut s = scripted();
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    s.batch.prefill_interleave = 10;
    for (id, prompt, max_tokens) in lives {
        let j = job_with(
            d(&format!(
                r#"{{"ids": {}, "max_tokens": {max_tokens}, "stop_ids": [99], "spec": 0}}"#,
                range_ids(*prompt)
            )),
            77,
        );
        let mut entry = live(j);
        entry.slot_context = 262144;
        s.batch.active.insert(*id, entry);
    }
    s
}

fn pending_prefill_with_decoders(decoders: u64) -> Scripted {
    let mut s = backend_with(&[(1, 937, 100)]);
    s.batch.prefill_interleave = 0;
    s.clock.set(0.0);
    open_scripted(&mut s, 1, 0);
    for id in 2..=decoders + 1 {
        let mut entry = live(job(r#"{"ids":[1], "max_tokens":100, "spec":0}"#));
        entry.generation = id;
        entry.ready = true;
        entry.count = 2;
        entry.stepped = true;
        entry.last_step = Some(0.0);
        s.batch.active.insert(id, entry);
    }
    s
}

#[test]
fn slow_decode_round_yields_to_pending_prefill() {
    for decoders in [1, 2] {
        let mut s = pending_prefill_with_decoders(decoders);
        let clock = s.clock.clone();
        s.link.respond(move |cmd| {
            let op = cmd.get("op").and_then(Value::as_str).unwrap();
            if op == "prefill" {
                return vec![token(1, 1, 5), batch_end(op)];
            }
            clock.advance(0.370);
            (2..=decoders + 1).map(|id| token(id, id, 6)).chain([batch_end(op)]).collect()
        });
        s.clock.advance(0.3);
        assert!(s.batch.schedule().unwrap());
        assert_eq!(s.batch.active[&2].count, 3);
        assert!(s.batch.schedule().unwrap());
        assert!(s.batch.active[&1].ready, "slow decode must yield, ops: {:?}", s.link.ops());
    }
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config { cases: 64, failure_persistence: None, ..Default::default() })]
    #[test]
    fn decode_and_prefill_both_make_bounded_progress(ticks in proptest::collection::vec(1u8..=8, 24)) {
        for decoders in [1, 2] {
            let mut s = pending_prefill_with_decoders(decoders);
            s.batch.prefill_rows = Some(32); // Even 24 chunks cannot finish the 937-token prompt.
            let clock = s.clock.clone();
            let mut durations = ticks.clone().into_iter();
            s.link.respond(move |cmd| {
                let op = cmd.get("op").and_then(Value::as_str).unwrap();
                // Binary fractions hit the 250 ms deadline exactly at four ticks.
                clock.advance(f64::from(durations.next().unwrap()) / 16.0);
                if op == "prefill" {
                    return vec![batch_end(op)];
                }
                (2..=decoders + 1).map(|id| token(id, id, 6)).chain([batch_end(op)]).collect()
            });
            for _ in &ticks {
                assert!(s.batch.schedule().unwrap());
            }

            let ops = s.link.ops();
            let commands = &ops[1..]; // Skip open.
            let decode = if decoders == 1 { "step" } else { "verify_step" };
            // Each round yields to prefill. At most four chunks can run before decode is due.
            proptest::prop_assert!(commands.windows(2).all(|w| w.iter().any(|op| op == "prefill")), "{:?}", ops);
            proptest::prop_assert!(commands.windows(5).all(|w| w.iter().any(|op| op == decode)), "{:?}", ops);
        }
    }
}

/// The clients of two decoders read slowly and in turns, so each round has the decoder that the last one left out. Its old
/// clock must not take the turn of the prompt.
#[test]
fn decoders_that_take_turns_yield_to_pending_prefill() {
    let mut s = pending_prefill_with_decoders(2);
    s.batch.prefill_rows = Some(32);
    let clock = s.clock.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap();
        if op == "prefill" {
            return vec![batch_end(op)];
        }
        clock.advance(0.370);
        let ids = cmd.get("request_ids").and_then(Value::as_list).unwrap().iter().filter_map(|id| as_id(Some(id)));
        ids.map(|id| token(id, id, 6)).chain([batch_end(op)]).collect()
    });
    s.clock.advance(0.3);
    let clients = [2, 3].map(|id| s.batch.active[&id].job.clone());
    for turn in 0..8 {
        while clients[turn % 2].events.get_nowait().is_some() {}
        let full = &clients[(turn + 1) % 2].events;
        while full.qsize() + 3 <= full.maxsize() {
            assert!(full.put_nowait(v(r#"{"event": "token"}"#)).is_ok());
        }
        assert!(s.batch.schedule().unwrap());
    }
    let ops = s.link.ops();
    assert!(ops[1..].windows(2).all(|w| w.iter().any(|op| op == "prefill")), "{ops:?}");
}

#[test]
fn test_excluded_decoder_keeps_its_own_step_clock() {
    let mut s = backend_with(&[(1, 100_000, 100), (2, 10, 100), (3, 10, 100)]);
    for id in [1, 2, 3] {
        open_scripted(&mut s, id, 0);
    }
    for id in [2, 3] {
        let entry = s.batch.active.get_mut(&id).expect("entry");
        entry.ready = true;
        entry.count = 1;
        entry.last_step = Some(0.0);
    }
    let slow = s.batch.active[&3].job.clone();
    for _ in 0..40 {
        assert!(slow.events.put_nowait(v(r#"{"event": "token"}"#)).is_ok()); // ready, but no room for 45
    }
    assert_eq!(s.batch.ready().expect("ready"), vec![2, 3]);
    assert_eq!(s.batch.interleave_decoders(1, 4096).expect("decoders"), vec![2]);
    s.link.push([
        token(2, 2, 5),
        v(r#"{"event": "batch_part", "op": "verify_step"}"#),
        v(r#"{"event": "batch_end", "op": "prefill", "cursor": 4096, "engine_s": 0.5}"#),
    ]);
    s.clock.set(0.3);
    s.batch
        .command(d(r#"{"op": "prefill", "request_id": 1, "request_ids": [2], "every": 10}"#), Some(4096))
        .expect("prefill");
    assert_eq!(s.batch.active[&2].last_step, Some(0.3));
    assert_eq!(s.batch.active[&3].last_step, Some(0.0));
    assert_eq!(s.batch.step_clock(&[2, 3]), 0.0);
    let action = choose(0.31, &[2, 3], &s.batch.pending_prefills(), s.batch.step_clock(&[2, 3]), 1000.0);
    assert!(matches!(action, Some(Action::Step(_))));
}

#[test]
fn test_every_decoder_in_the_passes_keeps_todays_choice() {
    let mut s = backend_with(&[(1, 100_000, 100), (2, 10, 100)]);
    open_scripted(&mut s, 1, 0);
    open_scripted(&mut s, 2, 0);
    {
        let entry = s.batch.active.get_mut(&2).expect("entry");
        entry.ready = true;
        entry.count = 1;
        entry.last_step = Some(0.0);
    }
    s.link.push([
        token(2, 2, 5),
        v(r#"{"event": "batch_part", "op": "verify_step"}"#),
        v(r#"{"event": "batch_end", "op": "prefill", "cursor": 4096, "engine_s": 0.5}"#),
    ]);
    s.clock.set(0.3);
    s.batch
        .command(d(r#"{"op": "prefill", "request_id": 1, "request_ids": [2], "every": 10}"#), Some(4096))
        .expect("prefill");
    assert_eq!(s.batch.step_clock(&[2]), 0.3);
    let action = choose(0.31, &[2], &s.batch.pending_prefills(), s.batch.step_clock(&[2]), 1000.0);
    assert!(matches!(action, Some(Action::Prefill(_))));
}

#[test]
fn test_a_new_decoder_starts_its_clock_at_its_first_token() {
    let mut s = backend_with(&[(1, 10, 100)]);
    open_scripted(&mut s, 1, 0);
    s.link.push([token(1, 1, 5), v(r#"{"event": "batch_end", "op": "prefill", "cursor": 10, "engine_s": 0.1}"#)]);
    s.clock.set(7.0);
    s.batch.command(d(r#"{"op": "prefill", "request_id": 1}"#), Some(10)).expect("prefill");
    assert_eq!(s.batch.active[&1].last_step, Some(7.0));
}

#[test]
fn test_resumed_first_job_counts_its_rows() {
    // The prefill half: the chunk records hold the rows that ran (8 and 674: 682), which metrics.request_line sums.
    let mut s = backend_with(&[(1, 14_163, 200)]);
    open_scripted(&mut s, 1, 13_481);
    for cursor in [13_489, 14_163] {
        s.link.push([v(&format!(r#"{{"event": "batch_end", "op": "prefill", "cursor": {cursor}, "engine_s": 0.1}}"#))]);
        s.batch.prefill(1).expect("prefill");
    }
    let turn = lock(&s.batch.active[&1].job.turn).clone();
    let rows: Vec<i64> = turn["prefill_chunks"]
        .as_list()
        .expect("chunks")
        .iter()
        .filter_map(|c| c.as_list().and_then(|c| int_of(c.get(2))))
        .collect();
    assert_eq!(rows, vec![8, 674]);
    assert_eq!(int_of(turn.get("chunk_count")), Some(2));
}

// ---- test_spec_span_server.py

#[test]
fn test_limit_is_the_engine_one() {
    let text = std::fs::read_to_string(repo().join("engine/runtime/spec_span.h")).expect("spec_span.h");
    let at = text.find("inline constexpr int kSpecSpanMax = ").expect("kSpecSpanMax");
    let rest = &text[at + "inline constexpr int kSpecSpanMax = ".len()..];
    let value: usize = rest[..rest.find(';').expect(";")].parse().expect("number");
    assert_eq!(SPEC_SPAN_MAX, value);
    assert_eq!(SPEC_SPAN_MAX, 16);
}

fn span_backend() -> (Batch, Arc<SchedJob>) {
    let s = scripted();
    let mut batch = s.batch;
    let j = job(r#"{"max_tokens": 64, "stop_ids": [99999], "ids": [1], "spec": 7}"#);
    let mut entry = live(j.clone());
    entry.count = 1;
    entry.generation = 5;
    entry.ready = true;
    batch.active.insert(1, entry);
    batch.output_timeout = 300.0;
    (batch, j)
}

#[test]
fn test_a_spec_step_of_13_tokens_is_accepted() {
    let (batch, _) = span_backend();
    for op in ["spec_step", "verify_step"] {
        let mut tokens = IndexMap::new();
        for id in 2..2 + SPEC_SPAN_MAX as i64 {
            batch.validate_event(&token(1, 5, id), op, &[1], &mut tokens).expect("in span");
        }
        assert_eq!(tokens[&1].len(), SPEC_SPAN_MAX);
        assert!(err_is_runtime(batch.validate_event(&token(1, 5, 50), op, &[1], &mut tokens)));
    }
}

#[test]
fn test_spec_entry_with_19_queued_events_stays_ready_on_default_engine() {
    let (mut batch, j) = span_backend();
    for _ in 0..19 {
        assert!(j.events.put_nowait(Value::Null).is_ok());
    }
    assert_eq!(batch.ready().expect("ready"), vec![1]);
}

/// The room of test_output_room_follows_the_engine_span for one spec span.
pub fn room_for_span(spec_span: usize) -> usize {
    let (mut batch, j) = span_backend();
    batch.spec_span = spec_span;
    while j.events.qsize() < j.events.maxsize() && batch.ready().expect("ready") == vec![1] {
        assert!(j.events.put_nowait(Value::Null).is_ok());
    }
    j.events.qsize() - 1
}

// ---- test_ready_model.py

#[test]
fn test_batch_tokens_use_the_engine_vocabulary() {
    let s = scripted();
    let mut batch = s.batch;
    batch.model_vocab = 248100;
    let mut entry = live(job(r#"{"max_tokens": 4, "stop_ids": [], "ids": [1]}"#));
    entry.count = 1;
    entry.generation = 5;
    batch.active.insert(1, entry);
    batch.validate_event(&token(1, 5, 248099), "spec_step", &[1], &mut IndexMap::new()).expect("in vocabulary");
    assert!(matches!(
        batch.validate_event(&token(1, 5, 248100), "spec_step", &[1], &mut IndexMap::new()),
        Err(SchedError::Protocol(_))
    ));
}

// ---- test_interleave_min_rows.py

fn ready_peer(min_rows: i64) -> Scripted {
    let mut s = backend_with(&[(1, 100_000, 100), (2, 10, 100)]);
    s.batch.interleave_min_rows = min_rows;
    open_scripted(&mut s, 1, 0);
    open_scripted(&mut s, 2, 0);
    let entry = s.batch.active.get_mut(&2).expect("entry");
    entry.ready = true;
    entry.count = 1;
    entry.last_step = Some(0.0);
    s
}

#[test]
fn test_default_threshold_is_300_rows() {
    assert_eq!(super::scheduler::INTERLEAVE_MIN_ROWS, 300);
}

#[test]
fn test_a_short_chunk_gets_no_decoders() {
    let mut s = ready_peer(super::scheduler::INTERLEAVE_MIN_ROWS);
    for rows in [9, 84, 299] {
        assert_eq!(s.batch.interleave_decoders(1, rows).expect("decoders"), Vec::<u64>::new(), "{rows}");
    }
}

#[test]
fn test_a_chunk_at_the_threshold_keeps_its_passes() {
    let mut s = ready_peer(super::scheduler::INTERLEAVE_MIN_ROWS);
    for rows in [300, 4096] {
        assert_eq!(s.batch.interleave_decoders(1, rows).expect("decoders"), vec![2], "{rows}");
    }
}

#[test]
fn test_zero_keeps_the_old_rule() {
    let mut s = ready_peer(0);
    assert_eq!(s.batch.interleave_decoders(1, 8).expect("decoders"), Vec::<u64>::new());
    for rows in [9, 84, 299, 4096] {
        assert_eq!(s.batch.interleave_decoders(1, rows).expect("decoders"), vec![2], "{rows}");
    }
}

#[test]
fn test_a_short_chunk_command_names_no_decoders() {
    let mut s = ready_peer(super::scheduler::INTERLEAVE_MIN_ROWS);
    s.batch.prefill_rows = Some(4096);
    let short =
        job_with(d(&format!(r#"{{"ids": {}, "max_tokens": 100, "stop_ids": [99], "spec": 0}}"#, range_ids(84))), 77);
    s.batch.active.get_mut(&1).expect("entry").job = short;
    let sent = Arc::new(Mutex::new(vec![]));
    let record = sent.clone();
    s.batch.command_stub = Some(Box::new(move |payload: &Dict, _| {
        lock(&record).push(Value::Dict(payload.clone()));
        (0.0, 0.1)
    }));
    s.batch.prefill(1).expect("prefill");
    let sent = lock(&sent).clone();
    assert_eq!(sent.len(), 1);
    assert!(crucible_chat::value::py_eq(&sent[0], &v(r#"{"op": "prefill", "request_id": 1}"#)), "{sent:?}");
}

#[test]
fn test_the_worker_defaults_to_the_threshold_and_checks_it() {
    assert_eq!(BatchOptions::default().interleave_min_rows, super::scheduler::INTERLEAVE_MIN_ROWS);
    assert_eq!(scripted().batch.interleave_min_rows, super::scheduler::INTERLEAVE_MIN_ROWS);
    // Python also refuses 1.5, "512" and True: the Rust type is i64, so only the range check remains.
    for bad in [-1, 4097] {
        let options = BatchOptions { context: 128, streams: 2, interleave_min_rows: bad, ..BatchOptions::default() };
        assert!(matches!(plan(&options), Err(SchedError::Value(_))), "{bad}");
    }
}

// ---- test_batch_startup.py, test_lookup_default.py, test_mtp_window_flag.py (the BatchedEngineBackend parts)

fn pairs(options: &[String]) -> Vec<(String, String)> {
    options.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].clone(), c[1].clone())).collect()
}

#[test]
fn test_cache_option_reaches_the_engine_command() {
    for (streams, mib) in [(2, 4096), (4, 28672)] {
        let p = plan(&BatchOptions { context: 128, streams, conversation_cache_mib: mib, ..BatchOptions::default() })
            .expect("plan");
        assert!(pairs(&p.engine_options[..p.engine_options.len().min(6)])
            .contains(&("--conversation-cache-mib".into(), mib.to_string())));
    }
    let p = plan(&BatchOptions { context: 128, streams: 2, ..BatchOptions::default() }).expect("plan");
    assert!(!p.engine_options.contains(&"--conversation-cache-mib".to_string()));
    // Python also refuses True: the Rust type is i64.
    for bad in [-1, 131073] {
        assert!(matches!(
            plan(&BatchOptions { streams: 2, conversation_cache_mib: bad, ..BatchOptions::default() }),
            Err(SchedError::Value(_))
        ));
    }
}

#[test]
fn test_batched_backend_keeps_the_depth() {
    // test_lookup_default.py: the depth reaches the base backend (config.lookup), and the library default is 7.
    assert_eq!(BatchOptions::default().lookup, 7);
    assert!(plan(&BatchOptions { context: 128, streams: 2, lookup: 7, ..BatchOptions::default() }).is_ok());
    for bad in [-1, 8] {
        assert!(matches!(
            plan(&BatchOptions { context: 128, streams: 2, lookup: bad, ..BatchOptions::default() }),
            Err(SchedError::Value(_))
        ));
    }
}

#[test]
fn hy4_starts_without_the_mtp_window_option() {
    let dir = Scratch::new();
    std::fs::write(dir.file("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
    let options = BatchOptions { checkpoint: dir.0.to_string_lossy().into_owned(), ..BatchOptions::default() };
    assert!(!plan(&options).unwrap().engine_options.iter().any(|key| key == "--mtp-window"));
}

#[test]
fn test_batch_engine_sizes_its_slot_mtp_caches_by_the_window() {
    for (window, sent) in [(4096, Some("4096")), (0, Some("0")), (256, Some("256"))] {
        let p = plan(&BatchOptions { streams: 2, mtp_window: window, ..BatchOptions::default() }).expect("plan");
        let at = p.engine_options.iter().position(|o| o == "--mtp-window");
        assert_eq!(at.map(|i| p.engine_options[i + 1].as_str()), sent, "{window}");
    }
    // Python also refuses "0" and 1.0: the Rust type is i64.
    for bad in [-1, 262145] {
        assert!(matches!(
            plan(&BatchOptions { streams: 2, mtp_window: bad, ..BatchOptions::default() }),
            Err(SchedError::Value(_))
        ));
    }
}

#[test]
fn cold_burst_wait_uses_one_deadline_and_never_delays_decode() {
    let mut s = backend_with(&[(1, 64, 100)]);
    s.batch.prefill_batch_op = true;
    s.batch.free_contexts = vec![4096; 15];
    s.batch.streams = 16;
    s.clock.set(0.0);
    let first = s.batch.cold_burst_wait().expect("short idle probe");
    assert!(first > 0.0 && first <= 0.001);
    s.clock.advance(0.002);
    assert_eq!(s.batch.cold_burst_wait(), None);
    let mut peer = live(job(&format!(r#"{{"ids": {}, "max_tokens": 100}}"#, range_ids(64))));
    peer.admitted_at = 0.002;
    s.batch.active.insert(2, peer);
    let left = s.batch.cold_burst_wait().expect("burst in progress");
    assert!(left > 0.0 && left <= 0.006);
    s.clock.advance(left);
    assert_eq!(s.batch.cold_burst_wait(), None);
    s.clock.set(0.003);
    s.batch.active[&1].ready = true;
    assert_eq!(s.batch.cold_burst_wait(), None);
    s.batch.active[&1].ready = false;
    s.batch.active[&1].restored = true;
    assert_eq!(s.batch.cold_burst_wait(), None);
    s.batch.active[&1].restored = false;
    s.batch.streams = 8;
    assert_eq!(s.batch.cold_burst_wait(), None);
    s.batch.streams = 16;
    s.batch.prefill_batch_op = false;
    assert_eq!(s.batch.cold_burst_wait(), None);
    s.batch.prefill_batch_op = true;
    s.batch.free_contexts.clear();
    assert_eq!(s.batch.cold_burst_wait(), None);
}

#[test]
fn cold_burst_wait_excludes_native_single_prefill_fallbacks() {
    // Exact resume can cut a 65-row fallback at 56, before its first token.
    // The prefill_batch protocol requires a token for every selected slot.
    for (field, value) in [
        (crate::looped::ENGINE_FIELD, Value::Int(2)),
        (crate::ablation::ENGINE_FIELD, Value::Int(1)),
        ("think_moe_top_k", Value::Int(6)),
        ("lora_ids", Value::List(vec![Value::str("math")])),
        ("steer_ids", Value::List(vec![Value::str("concise")])),
    ] {
        let mut s = backend_with(&[(1, 65, 100)]);
        s.batch.prefill_batch_op = true;
        s.batch.free_contexts = vec![4096; 14];
        s.batch.streams = 16;
        s.clock.set(0.0);
        let mut payload = d(&format!(r#"{{"ids": {}, "max_tokens": 100}}"#, range_ids(65)));
        payload.insert(field.into(), value);
        s.batch.active.insert(2, live(job_with(payload, 77)));
        assert_eq!(s.batch.cold_burst_wait(), None, "{field}");
        let pending = s.batch.pending_prefills();
        for target in [1, 2] {
            assert!(s.batch.prefill_batch_candidates(target, &pending).unwrap().is_empty(), "{field}");
        }
    }
}

#[test]
fn stock_addons_and_sampling_only_keep_cold_prefill_batching() {
    let mut s = backend_with(&[(1, 65, 100)]);
    s.batch.prefill_batch_op = true;
    let payload = d(&format!(
        r#"{{"ids": {}, "max_tokens": 100, "lora_ids": [], "steer_ids": [], "output_sampling": {{"top_k": 4}}}}"#,
        range_ids(65)
    ));
    s.batch.active.insert(2, live(job_with(payload, 77)));
    let pending = s.batch.pending_prefills();
    assert_eq!(s.batch.prefill_batch_candidates(1, &pending).unwrap(), vec![1, 2]);

    // Fresh native-prefill routed prompt (think_moe_start == prompt_len) stays batch-eligible,
    // while a routed prompt without think_moe_start (or with think_moe_start < prompt_len) does not.
    let fresh_routed = d(&format!(
        r#"{{"ids": {}, "max_tokens": 100, "think_moe_top_k": 14, "think_moe_start": 65, "in_thinking": 1}}"#,
        range_ids(65)
    ));
    let wide_routed = d(&format!(
        r#"{{"ids": {}, "max_tokens": 100, "think_moe_top_k": 14, "in_thinking": 1}}"#,
        range_ids(65)
    ));
    s.batch.active.insert(3, live(job_with(fresh_routed, 78)));
    s.batch.active.insert(4, live(job_with(wide_routed, 79)));
    let pending = s.batch.pending_prefills();
    assert_eq!(s.batch.prefill_batch_candidates(1, &pending).unwrap(), vec![1, 2, 3]);
}

#[test]
fn build_job_native_prefill_shares_prefix_slot_and_batching_across_fresh_nano_routes() {
    let ids: Vec<i64> = (1..=65).collect();
    let mut nano_cfg = EngineConfig { context: 4096, ..Default::default() };
    nano_cfg.model.arch = "nemochonk".into();
    nano_cfg.model_reported = true;
    nano_cfg.think_moe_start_ready = true;
    nano_cfg.think_moe_top_k_max = 32;
    nano_cfg.markers = [35, 9, 2];
    let nano_shared = Shared::new(
        nano_cfg.clone(),
        Arc::new(super::clock::FakeClock::default()),
        Arc::new(super::lines::CaptureSink::default()),
    );

    let mut legacy_cfg = nano_cfg;
    legacy_cfg.model.arch = "qwen4_exp".into();
    legacy_cfg.think_moe_start_ready = false;
    let legacy_shared = Shared::new(
        legacy_cfg,
        Arc::new(super::clock::FakeClock::default()),
        Arc::new(super::lines::CaptureSink::default()),
    );

    let make_req = |k: Option<i64>, thinking: bool, phase_prompt: Option<i64>| {
        let mut r = crate::request::Request::new("chat", "nano", 100, 0);
        r.enable_thinking = thinking;
        r.in_thinking = Some(thinking);
        r.think_moe_top_k = k;
        r.phase_prompt = phase_prompt;
        r
    };

    let stock = build_job(&nano_shared, &ids, &make_req(None, true, None), &SubmitOptions::default()).unwrap();
    let fresh_k14 = build_job(&nano_shared, &ids, &make_req(Some(14), true, None), &SubmitOptions::default()).unwrap();
    let fresh_k12 = build_job(&nano_shared, &ids, &make_req(Some(12), true, None), &SubmitOptions::default()).unwrap();
    let fresh_no_think =
        build_job(&nano_shared, &ids, &make_req(Some(14), false, None), &SubmitOptions::default()).unwrap();
    // Fresh Nano requests keep the PR #265 wire contract (no think_moe_start on initial turns).
    assert!(!fresh_k14.payload.fields.contains_key("think_moe_start"));

    // Continuation Nano request has think_moe_start < ids.len() and alters prompt prefix past prompt_len.
    let mut cont_ids = ids.clone();
    cont_ids.extend_from_slice(&[100, 101, 102]);
    let cont_k14 =
        build_job(&nano_shared, &cont_ids, &make_req(Some(14), true, Some(65)), &SubmitOptions::default()).unwrap();
    assert_eq!(int_of(cont_k14.payload.fields.get("think_moe_start")), Some(65));

    // Non-Nano engine (think_moe_start_ready = false) widens prompt prefill and stays isolated.
    let legacy_k14 =
        build_job(&legacy_shared, &ids, &make_req(Some(14), true, None), &SubmitOptions::default()).unwrap();

    // 1. Prefix admission coalescing (common_rows).
    assert_eq!(super::prefix_admission::common_rows(&stock, &fresh_k14, 64, 1), 64);
    assert_eq!(super::prefix_admission::common_rows(&fresh_k14, &fresh_k12, 64, 1), 64);
    assert_eq!(super::prefix_admission::common_rows(&stock, &fresh_no_think, 64, 1), 64);
    assert_eq!(super::prefix_admission::common_rows(&stock, &cont_k14, 64, 1), 0);
    assert_eq!(super::prefix_admission::common_rows(&stock, &legacy_k14, 64, 1), 0);

    // 2. Slot affinity session key.
    assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&fresh_k14));
    assert_eq!(Batch::job_session_key(&fresh_k14), Batch::job_session_key(&fresh_k12));
    assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&fresh_no_think));
    assert_ne!(Batch::job_session_key(&stock), Batch::job_session_key(&cont_k14));
    assert_ne!(Batch::job_session_key(&stock), Batch::job_session_key(&legacy_k14));

    // 3. Cold short-prompt prefill batching.
    let mut s = backend_with(&[]);
    s.batch.prefill_batch_op = true;
    s.batch.prefill_rows = Some(4096);
    s.batch.active.insert(1, live(stock));
    s.batch.active.insert(2, live(fresh_k14));
    s.batch.active.insert(3, live(fresh_k12));
    s.batch.active.insert(4, live(fresh_no_think));
    s.batch.active.insert(5, live(cont_k14));
    s.batch.active.insert(6, live(legacy_k14));
    let pending = s.batch.pending_prefills();
    assert_eq!(s.batch.prefill_batch_candidates(1, &pending).unwrap(), vec![1, 2, 3, 4]);
}

#[test]
fn cold_burst_wait_needs_room_for_another_short_prompt() {
    let mut s = backend_with(&[(1, 64, 100)]);
    s.batch.prefill_batch_op = true;
    s.batch.free_contexts = vec![4096; 15];
    s.batch.streams = 16;
    s.clock.set(0.0);
    for grid in [None, Some(32), Some(64), Some(72)] {
        s.batch.prefill_rows = grid;
        assert_eq!(s.batch.cold_burst_wait(), None);
    }
    s.batch.prefill_batch_rows = Some(4096);
    assert!(s.batch.cold_burst_wait().is_some());
}

#[test]
fn test_prefill_batch_packs_short_cold_prompts_up_to_launch_rows() {
    let items: Vec<(u64, i64, i64)> = (1..=12).map(|i| (i, 384, 100)).collect();
    let mut s = backend_with(&items);
    s.batch.streams = 12;
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_batch_op = true;
    // With prefill_batch_rows unset, caps at prefill_rows.min(4096): 10 * 384 = 3840 <= 4096.
    for i in 1..=12 {
        open_scripted(&mut s, i, 0);
    }
    let pending = s.batch.pending_prefills();
    let batch_4k = s.batch.prefill_batch_candidates(1, &pending).expect("candidates 4k");
    assert_eq!(batch_4k.len(), 10);
    // With prefill_batch_rows = 16384 (>= 8192), all 12 x 384 = 4,608 pack in 1 single pass.
    s.batch.prefill_batch_rows = Some(16384);
    let batch_16k = s.batch.prefill_batch_candidates(1, &pending).expect("candidates 16k");
    assert_eq!(batch_16k, (1..=12).collect::<Vec<u64>>());
    // Without engine capability advertised, falls back cleanly to single-slot prefill.
    s.batch.prefill_batch_op = false;
    assert!(s.batch.prefill_batch_candidates(1, &pending).expect("off").is_empty());
    // Restored or long prompts are excluded from multi-slot cold prefill batching.
    s.batch.prefill_batch_op = true;
    s.batch.active.get_mut(&2).expect("2").restored = true;
    let batch2 = s.batch.prefill_batch_candidates(1, &pending).expect("skip restored");
    assert!(!batch2.contains(&2));
    assert_eq!(batch2.len(), 11);
}

fn prefill_burst(rows: &[i64]) -> Scripted {
    let mut items = vec![(1, 10, 100)];
    items.extend(rows.iter().enumerate().map(|(i, &n)| (i as u64 + 2, n, 100)));
    let mut s = backend_with(&items);
    s.batch.streams = items.len() as i64;
    s.batch.prefill_batch_op = true;
    s.batch.prefill_batch_rows = Some(16_384);
    let peer = s.batch.active.get_mut(&1).expect("peer");
    peer.ready = true;
    peer.stepped = true;
    peer.count = 2;
    peer.last_step = Some(0.0);
    s.clock.set(0.05);
    s
}

#[test]
fn prefill_burst_yields_to_an_established_decoder() {
    for (layers, followers) in [(40, 10), (48, 2)] {
        let mut rows = vec![299];
        rows.extend(vec![1024; followers]);
        let mut s = prefill_burst(&rows);
        s.batch.model_layers = layers;
        let sent = Arc::new(Mutex::new(vec![]));
        let record = sent.clone();
        s.batch.command_stub = Some(Box::new(move |cmd, rows| {
            lock(&record).push((Value::Dict(cmd.clone()), rows));
            (0.05, 0.25)
        }));
        assert!(s.batch.schedule().expect("prefill"));
        let (cmd, rows) = lock(&sent)[0].clone();
        assert_eq!(rows, Some(299), "{cmd:?}");
        assert_eq!(cmd.get("op").and_then(Value::as_str), Some("prefill"));
        s.batch.active.get_mut(&2).expect("completed leader").ready = true;
        s.clock.set(0.25);
        assert!(s.batch.schedule().expect("decode"));
        let (cmd, rows) = lock(&sent)[1].clone();
        assert_eq!(rows, None);
        assert!(crucible_chat::value::py_eq(cmd.get("request_ids").expect("decoders"), &v("[1, 2]")));
    }
}

#[test]
fn prefill_burst_keeps_the_next_large_chunk_interleaved() {
    let mut s = prefill_burst(&[299, 1024]);
    for id in 1..=3 {
        open_scripted(&mut s, id, 0);
    }
    s.link.push([token(2, 2, 5), batch_end("prefill")]);
    assert!(s.batch.schedule().expect("short prefill"));
    assert_eq!(last_rows(&s), Some(299));
    s.clock.set(0.1);
    s.link.push([
        token(1, 1, 6),
        token(2, 2, 7),
        v(r#"{"event":"batch_part","op":"verify_step"}"#),
        token(3, 3, 8),
        batch_end("prefill"),
    ]);
    assert!(s.batch.schedule().expect("interleaved prefill"));
    assert_eq!(last_rows(&s), Some(1024));
    let peer = &s.batch.active[&1];
    assert_eq!(peer.count, 3);
    assert_eq!(peer.last_step, Some(0.1));
    let event = peer.job.events.get_nowait().expect("peer token");
    assert_eq!(int_of(event.get("id")), Some(6));
}

#[test]
fn prefill_burst_limits_the_sum_not_the_first_prompt() {
    let mut s = prefill_burst(&[99, 100, 100, 101]);
    let pending = s.batch.pending_prefills();
    for (threshold, expected) in [(0, vec![]), (199, vec![]), (200, vec![2, 3]), (300, vec![2, 3, 4])] {
        s.batch.interleave_min_rows = threshold;
        assert_eq!(s.batch.prefill_batch_candidates(2, &pending).expect("group"), expected);
    }
    // The peer has room for one decode step, but not for a full set of interleaved passes.
    for _ in 0..50 {
        assert!(s.batch.active[&1].job.events.put_nowait(Value::Null).is_ok());
    }
    assert_eq!(s.batch.ready().expect("ready"), vec![1]);
    assert_eq!(s.batch.prefill_batch_candidates(2, &pending).expect("step only"), vec![2, 3, 4]);
    s.batch.prefill_interleave = 0;
    assert_eq!(s.batch.prefill_batch_candidates(2, &pending).expect("off"), vec![2, 3, 4, 5]);
}

proptest::proptest! {
    #![proptest_config(proptest::test_runner::Config { failure_persistence: None, ..Default::default() })]

    #[test]
    fn cold_burst_wait_does_not_restart_on_later_arrivals(
        intervals in proptest::collection::vec(0u32..1500, 1..15), stop in 0usize..15,
    ) {
        let mut s = backend_with(&[(1, 64, 100)]);
        s.batch.streams = 16;
        s.batch.free_contexts = vec![4096; 15];
        s.batch.prefill_batch_op = true;
        s.clock.set(0.0);
        for (i, us) in intervals.into_iter().enumerate() {
            s.clock.advance(f64::from(us) / 1e6);
            let now = s.clock.monotonic_now();
            let mut peer = live(job(&format!(r#"{{"ids": {}, "max_tokens": 100}}"#, range_ids(64))));
            peer.admitted_at = now;
            s.batch.free_contexts.pop();
            s.batch.active.insert(i as u64 + 2, peer);
            if i == stop {
                s.batch.active[&1].job.cancel_job();
            }
            let left = s.batch.cold_burst_wait();
            proptest::prop_assert_eq!(left.is_some(), i < stop && now < 0.008);
            if let Some(wait) = left {
                proptest::prop_assert!((now + wait - 0.008).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn prefill_burst_stays_below_the_pass_threshold(
        rows in proptest::collection::vec(9i64..=1024, 2..12), threshold in 0i64..=4096,
    ) {
        let mut s = prefill_burst(&rows);
        s.batch.interleave_min_rows = threshold;
        let pending = s.batch.pending_prefills();
        let group = s.batch.prefill_batch_candidates(2, &pending).expect("group");
        let total: i64 = group.iter().map(|id| rows[*id as usize - 2]).sum();
        proptest::prop_assert!(group.is_empty() || total < threshold);
        s.batch.active.shift_remove(&1);
        let cold = s.batch.prefill_batch_candidates(2, &pending).expect("cold group");
        proptest::prop_assert_eq!(cold.len(), rows.len());
    }
}

#[test]
fn test_prefill_batch_command_updates_turns_and_requires_all_tokens() {
    let mut s = backend_with(&[(1, 384, 100), (2, 384, 100)]);
    s.batch.streams = 4;
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_batch_op = true;
    open_scripted(&mut s, 1, 0);
    open_scripted(&mut s, 2, 0);
    // The second request already emitted a token on its previous lease.
    s.batch.active[&2].job.turn_set("t_prefill_end", Value::Float(1.0));
    s.link.push([
        token(1, 1, 5),
        token(2, 2, 6),
        v(r#"{"event": "batch_end", "op": "prefill_batch", "engine_s": 0.2}"#),
    ]);
    s.clock.set(3.0);
    assert!(s.batch.schedule().expect("schedule"));
    assert_eq!(v(lock(&s.link.sent).last().expect("sent")).get("op").and_then(Value::as_str), Some("prefill_batch"));
    for id in [1u64, 2] {
        let entry = &s.batch.active[&id];
        assert!(entry.ready);
        assert_eq!(entry.prefilled, 384);
        assert_eq!(entry.last_step, Some(3.0));
        assert!(!entry.stepped);
        let turn = lock(&entry.job.turn).clone();
        assert_eq!(int_of(turn.get("chunk_count")), Some(1));
        assert_eq!(crate::pyval::as_f64(turn.get("t_prefill_end")), Some(if id == 1 { 3.0 } else { 1.0 }));
    }
    let logs = s.sink.bodies("crucible_prefill");
    assert_eq!(logs.len(), 2);
    assert!(logs.iter().all(|line| int_of(line.get("chunk_rows")) == Some(384)));
    let mut s2 = backend_with(&[(1, 384, 100), (2, 384, 100)]);
    s2.batch.streams = 4;
    s2.batch.prefill_rows = Some(4096);
    s2.batch.prefill_batch_op = true;
    open_scripted(&mut s2, 1, 0);
    open_scripted(&mut s2, 2, 0);
    s2.link.push([token(1, 1, 5), v(r#"{"event": "batch_end", "op": "prefill_batch", "engine_s": 0.2}"#)]);
    assert!(matches!(s2.batch.schedule(), Err(SchedError::Protocol(_))));
}

#[test]
fn test_burst_drain_does_not_starve_established_decoder() {
    let mut s = backend_with(&[(1, 384, 100), (2, 384, 100)]);
    s.batch.streams = 4;
    s.batch.prefill_rows = Some(4096);
    open_scripted(&mut s, 1, 0);
    open_scripted(&mut s, 2, 0);
    {
        let e1 = s.batch.active.get_mut(&1).expect("1");
        e1.ready = true;
        e1.count = 1;
        e1.last_step = Some(1.0);
        e1.stepped = false;
    }
    s.link.push([token(2, 2, 7), v(r#"{"event": "batch_end", "op": "prefill", "cursor": 384, "engine_s": 0.1}"#)]);
    s.clock.set(1.4);
    assert!(s.batch.schedule().expect("drain"));
    assert_eq!(v(lock(&s.link.sent).last().expect("sent")).get("op").and_then(Value::as_str), Some("prefill"));
    let mut s2 = backend_with(&[(1, 384, 100), (2, 384, 100)]);
    s2.batch.streams = 4;
    s2.batch.prefill_rows = Some(4096);
    open_scripted(&mut s2, 1, 0);
    open_scripted(&mut s2, 2, 0);
    {
        let e1 = s2.batch.active.get_mut(&1).expect("1");
        e1.ready = true;
        e1.count = 2;
        e1.last_step = Some(1.0);
        e1.stepped = true;
    }
    s2.link.push([token(1, 1, 9), v(r#"{"event": "batch_end", "op": "step", "engine_s": 0.02}"#)]);
    s2.clock.set(1.4);
    assert!(s2.batch.schedule().expect("step established"));
    assert_eq!(v(lock(&s2.link.sent).last().expect("sent")).get("op").and_then(Value::as_str), Some("step"));
}

#[test]
fn test_pass_row_cap_switches_to_pure_ar_at_8_plus() {
    for c in 1..=3 {
        assert_eq!(super::batch::pass_row_cap("", c, 12), 8);
    }
    for c in 4..=7 {
        assert_eq!(super::batch::pass_row_cap("", c, 12), 16);
    }
    for c in 8..=16 {
        assert_eq!(super::batch::pass_row_cap("", c, 16), c);
    }
    assert_eq!(super::batch::pass_row_cap("16", 12, 12), 16);
    assert_eq!(super::batch::pass_row_cap("32", 12, 12), 32);
}

#[test]
fn test_slot_lru_admit_protects_hot_200k_tool_calls_slot_against_queued_helper() {
    use super::slot_lru::SlotFinishReason;

    let mut s = scripted();
    s.batch.free_contexts = vec![262_144];
    s.batch.expected_contexts = vec![262_144];
    s.batch.slot_lru.configure_slots(&[262_144], 0.0);

    // Seed slot 0 with a hot 200K coding session that finished with tool_calls (upgraded via Shared::push_slot_outcome).
    let coding_ids: Vec<i64> = (1..=260).collect();
    let coding_job_1 = SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&coding_ids), "max_tokens" => 64i64});
    let coding_key = super::batch::Batch::job_session_key(&coding_job_1);
    let coding_pfx: Vec<i64> = coding_ids[..256].to_vec();
    let s0 = s.batch.slot_lru.acquire_in_class_with_prefix(262_144, 1, coding_key, 200_000, &coding_pfx, 1.0).unwrap();
    assert_eq!(s0, 0);
    s.batch.slot_lru.finish_request(1, SlotFinishReason::Stop, Some(200_500), 2.0);
    s.batch.shared.push_slot_outcome(coding_key, SlotFinishReason::ToolCalls);
    s.batch.apply_pending_slot_outcomes();
    assert_eq!(s.batch.slot_lru.slots()[0].heat, 1);

    // Queue a 2K helper FIRST, then the returning 200K coding turn SECOND, competing for the single free slot.
    let mut helper_ids: Vec<i64> = (1..=100).collect(); // shares 100-token system prompt!
    helper_ids.extend(9000..9156);
    let helper_job = SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&helper_ids), "max_tokens" => 32i64});
    let mut coding_ids_2 = coding_ids.clone();
    coding_ids_2.extend(300..500);
    // Simulate a 201K prompt length via explicit ids_len? Wait: use a 200_500-token prompt directly or adjust cached_tokens!
    // Check directly with 200K+ cached_tokens by setting slot cached_tokens to 100_000 and prompt to 100_000 tokens.
    let coding_job_2 = SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&coding_ids_2), "max_tokens" => 64i64});
    // Adjust slot 0 cached_tokens to 100_000 and make coding_job_2 match via prefix with >= 50_000 prompt tokens.
    drop(coding_job_2);
    let mut big_coding_ids: Vec<i64> = coding_ids.clone();
    big_coding_ids.resize(100_500, 7);
    let coding_job_2 =
        SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&big_coding_ids), "max_tokens" => 64i64});
    s.batch.waiting.push_back(helper_job.clone());
    s.batch.waiting.push_back(coding_job_2.clone());

    let opened_keys = Arc::new(Mutex::new(Vec::<usize>::new()));
    let rec = opened_keys.clone();
    s.batch.open_stub = Some(Box::new(move |job, _| {
        lock(&rec).push(job.key());
        true
    }));
    s.clock.set(3.0);
    assert!(s.batch.admit().expect("admit"));
    // The hot returning coding session MUST be admitted ahead of the queued 2K helper so slot 0 is not evicted!
    assert_eq!(lock(&opened_keys).as_slice(), &[coding_job_2.key()]);
    assert_eq!(s.batch.waiting.len(), 1);
    assert!(Arc::ptr_eq(&s.batch.waiting[0], &helper_job));
}

#[test]
fn test_multimodal_image_digest_keys_hit_same_image_and_isolate_distinct_images() {
    use super::slot_lru::SlotFinishReason;

    let make_glm_image_job = |prefix_len: usize, pad_count: usize, digest: &str, extra_tokens: usize, second_img: Option<(usize, &str)>| {
        let mut ids: Vec<i64> = (10..10 + prefix_len as i64).collect();
        ids.push(154_830); // <|begin_of_image|>
        let offset = ids.len() as i64;
        ids.extend(std::iter::repeat_n(154_854_i64, pad_count)); // <|image|>
        ids.push(154_831); // <|end_of_image|>
        ids.extend((500..500 + extra_tokens as i64).map(|t| t % 1000 + 500));
        let mut images = vec![Value::Dict(crate::dict! {
            "offset" => Value::Int(offset),
            "height" => Value::Int(448),
            "width" => Value::Int(448),
            "digest" => Value::str(digest),
            "path" => Value::str("/dev/shm/crucible-vision-test/0.rgb"),
        })];
        if let Some((off2, dig2)) = second_img {
            while ids.len() < off2 {
                ids.push(777);
            }
            ids.extend(std::iter::repeat_n(154_854_i64, 16));
            images.push(Value::Dict(crate::dict! {
                "offset" => Value::Int(off2 as i64),
                "height" => Value::Int(112),
                "width" => Value::Int(112),
                "digest" => Value::str(dig2),
                "path" => Value::str("/dev/shm/crucible-vision-test/1.rgb"),
            }));
        }
        SchedJob::new(crate::dict! {
            "ids" => crate::pyval::ints(&ids),
            "images" => Value::List(images),
            "max_tokens" => 64i64,
        })
    };

    let red = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";
    let red_upper = "ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789";
    let blue = "2222222222222222222222222222222222222222222222222222222222222222";
    let green = "3333333333333333333333333333333333333333333333333333333333333333";

    // Case 1: Image starts inside [0..64) -> session_key AND prefix_tokens distinguish Red vs Blue,
    // while Turn 1 -> Turn 2 (same Red image + follow-up text + optional 2nd image) match!
    let t1_red = make_glm_image_job(8, 256, red, 12, None);
    let t2_red = make_glm_image_job(8, 256, red_upper, 80, None);
    let t2_red_plus_green = make_glm_image_job(8, 256, red, 80, Some((400, green)));
    let t1_blue = make_glm_image_job(8, 256, blue, 12, None);

    assert_eq!(super::batch::Batch::job_session_key(&t1_red), super::batch::Batch::job_session_key(&t2_red));
    assert_eq!(
        super::batch::Batch::job_session_key(&t1_red),
        super::batch::Batch::job_session_key(&t2_red_plus_green)
    );
    assert_ne!(
        super::batch::Batch::job_session_key(&t1_red),
        super::batch::Batch::job_session_key(&t1_blue),
        "distinct same-size images inside [0..64) must not share session_key"
    );
    assert_eq!(
        super::batch::Batch::job_prefix_tokens(&t1_red),
        super::batch::Batch::job_prefix_tokens(&t2_red)
    );
    assert_ne!(
        super::batch::Batch::job_prefix_tokens(&t1_red),
        super::batch::Batch::job_prefix_tokens(&t1_blue),
        "distinct same-size images must not share prefix_tokens"
    );

    // Case 2: Image starts at offset 100 (inside [64..256)) and offset 300 (>= 256) ->
    // SlotEvictionTracker matches Turn 1 -> Turn 2 and isolates distinct same-size images!
    for prefix_len in [8usize, 100, 300] {
        let mut tracker = super::slot_lru::SlotEvictionTracker::default();
        tracker.configure_slots(&[262_144, 262_144], 0.0);

        let j1 = make_glm_image_job(prefix_len, 256, red, 12, None);
        let j2_same = make_glm_image_job(prefix_len, 256, red, 96, Some((700, green)));
        let j_diff = make_glm_image_job(prefix_len, 256, blue, 12, None);

        let k1 = super::batch::Batch::job_session_key(&j1);
        let p1 = super::batch::Batch::job_prefix_tokens(&j1);
        let s0 = tracker.acquire_in_class_with_prefix(262_144, 1, k1, 120_000, &p1, 1.0).unwrap();
        assert_eq!(s0, 0);
        tracker.finish_request(1, SlotFinishReason::Stop, Some(120_100), 2.0);

        // Distinct Blue image MUST take free slot 1, NOT collide with Red's slot 0!
        let k_diff = super::batch::Batch::job_session_key(&j_diff);
        let p_diff = super::batch::Batch::job_prefix_tokens(&j_diff);
        let s1 = tracker.acquire_in_class_with_prefix(262_144, 2, k_diff, 120_000, &p_diff, 3.0).unwrap();
        assert_eq!(s1, 1, "prefix_len={prefix_len}: distinct image must isolate onto slot 1");
        tracker.finish_request(2, SlotFinishReason::Stop, Some(120_100), 4.0);

        // Returning Turn 2 (same Red image + new 2nd image) MUST reuse Red's slot 0!
        let k2 = super::batch::Batch::job_session_key(&j2_same);
        let p2 = super::batch::Batch::job_prefix_tokens(&j2_same);
        let s2 = tracker.acquire_in_class_with_prefix(262_144, 3, k2, 120_500, &p2, 5.0).unwrap();
        assert_eq!(s2, 0, "prefix_len={prefix_len}: Turn 2 with same image must hit slot 0");
    }
}

#[test]
fn test_nemochonk_image_spans_unsorted_and_short_prompt_tail_guard() {
    use super::slot_lru::SlotFinishReason;

    // 2x3 merged NemoChonk image (56x84): [10,10,10,12, 10,10,10,13] (8 tokens).
    let make_nemo_job = |img1_digest: &str, img2_digest: Option<&str>, reverse_images: bool, extra: &[i64]| {
        let mut ids: Vec<i64> = vec![1, 3, 200, 201];
        let off1 = ids.len() as i64;
        ids.extend([10, 10, 10, 12, 10, 10, 10, 13]);
        ids.extend([300, 301]);
        let mut images = vec![Value::Dict(crate::dict! {
            "offset" => Value::Int(off1),
            "height" => Value::Int(56),
            "width" => Value::Int(84),
            "digest" => Value::str(img1_digest),
            "path" => Value::str("/dev/shm/nemo-test/0.rgb"),
        })];
        if let Some(d2) = img2_digest {
            let off2 = ids.len() as i64;
            ids.extend([10, 10, 12, 10, 10, 13]); // 56x56 (2x2 merged -> 6 tokens)
            images.push(Value::Dict(crate::dict! {
                "offset" => Value::Int(off2),
                "height" => Value::Int(56),
                "width" => Value::Int(56),
                "digest" => Value::str(d2),
                "path" => Value::str("/dev/shm/nemo-test/1.rgb"),
            }));
        }
        ids.push(4);
        ids.extend_from_slice(extra);
        if reverse_images {
            images.reverse();
        }
        SchedJob::new(crate::dict! {
            "ids" => crate::pyval::ints(&ids),
            "images" => Value::List(images),
            "max_tokens" => 32i64,
        })
    };

    let d_red = "aaaa0123456789abcdef0123456789abcdef0123456789abcdef0123456789aa";
    let d_blue = "bbbb0123456789abcdef0123456789abcdef0123456789abcdef0123456789bb";
    let d_green = "cccc0123456789abcdef0123456789abcdef0123456789abcdef0123456789cc";

    let j_red = make_nemo_job(d_red, None, false, &[]);
    let j_blue = make_nemo_job(d_blue, None, false, &[]);
    let p_red = super::batch::Batch::job_prefix_tokens(&j_red);
    let p_blue = super::batch::Batch::job_prefix_tokens(&j_blue);

    // Every position inside [4..12) ([10,10,10,12,10,10,10,13]) must be hashed (< 0) and distinct between images!
    assert_eq!(p_red.len(), 15);
    assert_eq!(&p_red[..4], &[1, 3, 200, 201]);
    assert_eq!(&p_red[12..], &[300, 301, 4]);
    for pos in 4..12 {
        assert!(p_red[pos] < 0, "pos {pos} in NemoChonk image span must be hashed");
        assert!(p_blue[pos] < 0, "pos {pos} in NemoChonk image span must be hashed");
        assert_ne!(p_red[pos], p_blue[pos], "pos {pos} must differ for distinct same-size images");
    }

    // Unsorted images array must produce the exact same prefix tokens and session key as sorted!
    let j_sorted = make_nemo_job(d_red, Some(d_green), false, &[500, 501]);
    let j_unsorted = make_nemo_job(d_red, Some(d_green), true, &[500, 501]);
    assert_eq!(
        super::batch::Batch::job_prefix_tokens(&j_sorted),
        super::batch::Batch::job_prefix_tokens(&j_unsorted)
    );
    assert_eq!(
        super::batch::Batch::job_session_key(&j_sorted),
        super::batch::Batch::job_session_key(&j_unsorted)
    );

    // SlotEvictionTracker isolates distinct same-size NemoChonk images and hits on Turn 2.
    let mut tracker = super::slot_lru::SlotEvictionTracker::default();
    tracker.configure_slots(&[131_072, 131_072], 0.0);
    let s0 = tracker
        .acquire_in_class_with_prefix(131_072, 1, super::batch::Batch::job_session_key(&j_red), 1000, &p_red, 1.0)
        .unwrap();
    assert_eq!(s0, 0);
    tracker.finish_request(1, SlotFinishReason::Stop, Some(1020), 2.0);
    let s1 = tracker
        .acquire_in_class_with_prefix(131_072, 2, super::batch::Batch::job_session_key(&j_blue), 1000, &p_blue, 3.0)
        .unwrap();
    assert_eq!(s1, 1);
    tracker.finish_request(2, SlotFinishReason::Stop, Some(1020), 4.0);
    let j_red_t2 = make_nemo_job(d_red, None, false, &[600, 601, 602]);
    let p_red_t2 = super::batch::Batch::job_prefix_tokens(&j_red_t2);
    let s2 = tracker
        .acquire_in_class_with_prefix(131_072, 3, super::batch::Batch::job_session_key(&j_red_t2), 1100, &p_red_t2, 5.0)
        .unwrap();
    assert_eq!(s2, 0);

    // Short prompt (< 256 tokens) must NOT emit image_tail_key for out-of-range offsets.
    let j_short_oob = SchedJob::new(crate::dict! {
        "ids" => crate::pyval::ints(&[1, 3, 200, 4]),
        "images" => Value::List(vec![Value::Dict(crate::dict! {
            "offset" => Value::Int(300),
            "height" => Value::Int(56),
            "width" => Value::Int(56),
            "digest" => Value::str(d_red),
            "path" => Value::str("/dev/shm/nemo-test/oob.rgb"),
        })]),
        "max_tokens" => 8i64,
    });
    assert_eq!(super::batch::Batch::job_prefix_tokens(&j_short_oob), vec![1, 3, 200, 4]);
}

#[test]
fn test_kv_pool_busy_yields_without_busy_spin_and_cancel_unblocks_waiting_head() {
    // H1 regression:
    // 1. When active is empty and open fails with kv_pool_busy (e.g. pages in PageState::Spilling),
    //    admit() must return Ok(false) so the worker sleeps instead of 100% CPU busy-spinning.
    // 2. When active is non-empty and a kv_pool_busy-blocked waiting head is cancelled,
    //    sweep_cancelled() clears kv_pool_blocked so the next waiting job is admitted without starvation.
    let mut s = scripted();
    s.batch.free_contexts = vec![128, 128];
    let busy_calls = Arc::new(Mutex::new(0usize));
    let busy_calls_c = busy_calls.clone();
    s.link.respond(move |command| {
        let op = command.get("op").and_then(Value::as_str).unwrap_or("");
        if op == "open" {
            let mut n = busy_calls_c.lock().unwrap();
            *n += 1;
            if *n <= 2 {
                return vec![
                    v(r#"{"event": "error", "error": "kv_pool_busy: unified KV pool active pages full", "recoverable": true}"#),
                    batch_end("open"),
                ];
            }
            let id = command.get("request_id").and_then(|v| int_of(Some(v))).unwrap_or(1);
            return vec![
                v(&format!(r#"{{"event": "opened", "request_id": {id}, "slot_generation": {id}, "slot_context": 128, "cached_tokens": 0}}"#)),
                batch_end("open"),
            ];
        }
        vec![batch_end(op)]
    });

    let j1 = job(r#"{"ids": [1, 2, 3], "max_tokens": 4}"#);
    let j2 = job(r#"{"ids": [4, 5, 6], "max_tokens": 4}"#);
    s.batch.waiting.push_back(j1.clone());
    s.batch.waiting.push_back(j2.clone());

    // Part 1: active is empty, j1 hits kv_pool_busy -> must return Ok(false) (no busy spin) and keep j1 at head.
    assert!(!s.batch.admit().expect("admit yields on kv_pool_busy"));
    assert_eq!(*busy_calls.lock().unwrap(), 1);
    assert_eq!(s.batch.waiting.len(), 2);
    assert!(Arc::ptr_eq(s.batch.waiting.front().unwrap(), &j1));
    assert!(s.batch.active.is_empty());

    // Part 2: insert an active peer, let j1 hit kv_pool_busy again -> kv_pool_blocked holds while active!
    let active_peer = job(r#"{"ids": [9, 10], "max_tokens": 4}"#);
    let mut peer = live(active_peer);
    peer.slot_context = 128;
    s.batch.free_contexts = vec![128];
    s.batch.active.insert(99, peer);
    // Clear via an empty-active pass? No: Part 1 already set kv_pool_blocked=true, so admit() stays blocked!
    assert!(!s.batch.admit().expect("blocked while active peer runs"));
    assert_eq!(*busy_calls.lock().unwrap(), 1);

    // Cancel blocked head j1 -> sweep_cancelled() clears kv_pool_blocked so j2 is tried on next admit()!
    j1.cancel_job();
    assert!(s.batch.admit().expect("sweep cancelled head"));
    assert_eq!(s.batch.waiting.len(), 1);
    // Call 2 hits kv_pool_busy once more on j2, returns Ok(false) cleanly.
    assert!(!s.batch.admit().expect("j2 hits busy once"));
    assert_eq!(*busy_calls.lock().unwrap(), 2);
    // Now remove active peer (slot freed) and admit j2 cleanly on call 3!
    s.batch.active.shift_remove(&99);
    assert!(s.batch.admit().expect("admit j2 after pool frees"));
    assert_eq!(*busy_calls.lock().unwrap(), 3);
    assert_eq!(s.batch.active.len(), 1);
    assert!(s.batch.waiting.is_empty());
}

#[test]
fn test_decode_kv_pool_busy_ends_only_overflowing_request_without_protocol_error() {
    // R2-H1 regression: on both `step` and `verify_step`, when request 2 emits
    // [token, error(recoverable=true, "kv_pool_busy: ...")] while request 1 emits [token],
    // request 2 receives a 503 capacity error (not constraint::DEAD_END) and releases only
    // its own slot, while request 1 stays active with zero SchedError::Protocol.
    for op in ["step", "verify_step"] {
        let mut s = scripted();
        s.batch.free_contexts = vec![];
        let j1 = job(r#"{"ids": [1, 2, 3], "max_tokens": 8}"#);
        let j2 = job(r#"{"ids": [4, 5, 6], "max_tokens": 8}"#);
        let mut e1 = live(j1.clone());
        e1.generation = 1;
        e1.slot_context = 128;
        e1.ready = true;
        let mut e2 = live(j2.clone());
        e2.generation = 2;
        e2.slot_context = 128;
        e2.ready = true;
        s.batch.active.insert(1, e1);
        s.batch.active.insert(2, e2);

        let op_owned = op.to_string();
        s.link.respond(move |_| {
            vec![
                token(1, 1, 10),
                token(2, 2, 20),
                v(r#"{"event":"error","request_id":2,"slot_generation":2,"recoverable":true,"error":"kv_pool_busy: unified KV pool capacity reached during decode"}"#),
                batch_end(&op_owned),
            ]
        });

        let payload = crate::dict! {"op" => op, "request_ids" => Value::List(vec![Value::Int(1), Value::Int(2)])};
        s.batch.command(payload, None).expect("decode kv_pool_busy must not raise SchedError::Protocol");

        // Request 1 remains active and received its token; request 2 released its slot.
        assert!(s.batch.active.contains_key(&1));
        assert!(!s.batch.active.contains_key(&2));
        assert_eq!(s.batch.free_contexts, vec![128]);

        let ev1 = j1.events.get_nowait().expect("peer token delivered");
        assert_eq!(ev1.get("event").and_then(Value::as_str), Some("token"));
        assert_eq!(int_of(ev1.get("id")), Some(10));

        let ev2_tok = j2.events.get_nowait().expect("overflowing req emitted token before error");
        assert_eq!(ev2_tok.get("event").and_then(Value::as_str), Some("token"));
        let ev2_err = j2.events.get_nowait().expect("overflowing req error delivered");
        assert_eq!(ev2_err.get("event").and_then(Value::as_str), Some("error"));
        assert_eq!(int_of(ev2_err.get("status")), Some(503));
        assert_ne!(ev2_err.get("error").and_then(Value::as_str), Some(super::constraint::DEAD_END));
        assert!(ev2_err.get("error").and_then(Value::as_str).is_some_and(|m| m.contains("KV pool")));
    }
}

/// A pool preemption of a held slot: the request still waits for its answer phase and decodes no token past its cap.
#[test]
fn a_preempted_hold_waits_for_its_answer() {
    for outcome in ["timeout", "closed", "answered"] {
        let mut s = scripted();
        s.clock.set(1.0);
        s.batch.free_contexts = vec![];
        let peer = job(r#"{"ids": [1, 2, 3], "max_tokens": 3}"#);
        let capped = job(r#"{"ids": [10, 11, 12], "max_tokens": 6, "pause_at": 2}"#);
        capped.set_think_cap(Some(2));
        for (id, j) in [(1, &peer), (2, &capped)] {
            let mut entry = live(j.clone());
            entry.generation = id;
            entry.slot_context = 128;
            entry.ready = true;
            entry.pause_at = int_of(j.payload.fields.get("pause_at"));
            s.batch.active.insert(id, entry);
        }
        let step = |ids: &[i64]| {
            crate::dict! {"op" => "step", "request_ids" => Value::List(ids.iter().map(|id| Value::Int(*id)).collect())}
        };
        s.link.respond(|_| vec![token(1, 1, 50), token(2, 2, 60), batch_end("step")]);
        s.batch.command(step(&[1, 2]), None).expect("step");
        s.link.respond(|_| {
            vec![
                token(1, 1, 51),
                token(2, 2, 61),
                v(r#"{"event":"held","request_id":2,"slot_generation":2}"#),
                batch_end("step"),
            ]
        });
        s.batch.command(step(&[1, 2]), None).expect("hold");
        assert!(capped.is_held());
        s.link.respond(|_| {
            vec![
                token(1, 1, 52),
                v(r#"{"event":"paused","request_id":2,"slot_generation":2,"reason":"kv_pool_lifo"}"#),
                v(r#"{"event":"done","request_id":1,"slot_generation":1,"finish_reason":"length","prompt_tokens":3,"completion_tokens":3}"#),
                batch_end("step"),
            ]
        });
        s.batch.command(step(&[1]), None).expect("preemption");
        assert!(!capped.is_held(), "the slot is gone, so the answer needs a reservation");
        assert_eq!(s.batch.paused[0].generated_tokens, vec![60, 61]);

        // The peer has ended, but the capped request does not decode on.
        let opened = Arc::new(Mutex::new(vec![]));
        let seen = opened.clone();
        s.link.respond(move |cmd| {
            seen.lock().unwrap().push(cmd.clone());
            let id = int_of(cmd.get("request_id")).unwrap();
            vec![
                v(&format!(r#"{{"event":"opened","request_id":{id},"slot_generation":{},"slot_context":128,"cached_tokens":0}}"#, id + 2)),
                batch_end("open"),
            ]
        });
        assert!(!s.batch.admit().expect("wait"));
        assert_eq!((s.batch.paused.len(), opened.lock().unwrap().len()), (1, 0));
        // It holds no slot, so it does not stop a new request.
        let fresh = job(r#"{"ids": [7, 8], "max_tokens": 2}"#);
        s.batch.waiting.push_back(fresh.clone());
        s.batch.shared.add_pending(2);
        assert!(s.batch.admit().expect("a new request"));
        assert_eq!((s.batch.active.len(), s.batch.paused.len()), (1, 1));
        let id = *s.batch.active.keys().next().unwrap();
        s.batch.release(id).expect("the new request ends");

        match outcome {
            "timeout" => s.clock.advance(s.batch.output_timeout),
            "closed" => capped.set_think_cap(None),
            _ => {
                capped.cancel_job();
                assert!(s.batch.admit().expect("answered"));
                assert!(s.batch.paused.is_empty());
                assert_eq!(opened.lock().unwrap().len(), 1);
                continue;
            }
        }
        // No answer comes: the request goes on as it does after the hold of a slot.
        assert!(s.batch.admit().expect("resume"));
        let commands = opened.lock().unwrap();
        let request = commands.last().unwrap().get("request").expect("request");
        assert_eq!(int_of(request.get("max_tokens")), Some(4), "{outcome}");
        assert!(request.get("pause_at").is_none());
    }
}

/// The end of a lease ends its hold.
#[test]
fn a_released_job_is_not_held() {
    let mut s = scripted();
    let j = job(r#"{"ids": [1, 2, 3], "max_tokens": 6, "pause_at": 2}"#);
    j.set_held(true);
    s.batch.active.insert(1, live(j.clone()));
    s.batch.release(1).expect("release");
    assert!(!j.is_held());
}

#[test]
fn test_lifo_pause_resume_zero_lost_or_duplicated_tokens_and_cancel_while_paused() {
    let mut s = scripted();
    s.batch.free_contexts = vec![];
    let j1 = job(r#"{"ids": [1, 2, 3], "max_tokens": 2}"#);
    let j2 = job(r#"{"ids": [10, 11, 12], "max_tokens": 3, "tool_start_id": 60, "tool_end_id": 62,
        "output_sampling": {"temperature": 0.6}, "tool_sampling": {"temperature": 0}}"#);
    let mut e1 = live(j1.clone());
    e1.generation = 1;
    e1.slot_context = 128;
    e1.ready = true;
    let mut e2 = live(j2.clone());
    e2.generation = 2;
    e2.slot_context = 128;
    e2.ready = true;
    s.batch.active.insert(1, e1);
    s.batch.active.insert(2, e2);

    // Step 1: j1 emits token 50, j2 emits token 60 and is paused LIFO (NO error/done sent to j2!).
    s.link.respond(|_| {
        vec![
            token(1, 1, 50),
            token(2, 2, 60),
            v(r#"{"event":"paused","request_id":2,"slot_generation":2,"reason":"kv_pool_lifo"}"#),
            batch_end("step"),
        ]
    });
    let payload = crate::dict! {"op" => "step", "request_ids" => Value::List(vec![Value::Int(1), Value::Int(2)])};
    s.batch.command(payload, None).expect("LIFO pause event must be accepted cleanly");
    assert!(s.batch.active.contains_key(&1));
    assert!(!s.batch.active.contains_key(&2));
    assert_eq!(s.batch.paused.len(), 1);
    assert_eq!(s.batch.paused[0].generated_tokens, vec![60]);
    assert_eq!(s.batch.paused[0].paused_generation, 2);
    assert_eq!(s.batch.free_contexts, vec![128]);
    // j2 received token 60 and NO terminal error/done (SSE connection stays open with keepalives!).
    let j2_ev0 = j2.events.get_nowait().expect("j2 token 60 delivered");
    assert_eq!(int_of(j2_ev0.get("id")), Some(60));
    assert!(j2.events.get_nowait().is_none(), "paused job must stay open without terminal event");

    // While j1 is still active (completion_epoch == paused_epoch), j2 must NOT thrash re-admit.
    assert!(!s.batch.admit().expect("admit waits for older completion"));
    assert_eq!(s.batch.paused.len(), 1);

    // Step 2: j1 finishes with token 51 + done -> completion_epoch advances!
    s.link.respond(|_| {
        vec![
            token(1, 1, 51),
            v(r#"{"event":"done","request_id":1,"slot_generation":1,"finish_reason":"length","prompt_tokens":3,"completion_tokens":2}"#),
            batch_end("step"),
        ]
    });
    s.batch
        .command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![Value::Int(1)])}, None)
        .expect("j1 finishes cleanly");
    assert!(s.batch.active.is_empty());

    // Now j2 resumes transparently with ids=[10,11,12,60] and max_tokens=2!
    let seen_open = std::sync::Arc::new(std::sync::Mutex::new(None::<Value>));
    let seen_open_cb = seen_open.clone();
    s.link.respond(move |cmd| {
        *seen_open_cb.lock().unwrap() = Some(cmd.clone());
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":3,"slot_context":128,"cached_tokens":3}}"#)),
            batch_end("open"),
        ]
    });
    assert!(s.batch.admit().expect("paused job resumes cleanly"));
    assert!(s.batch.paused.is_empty());
    assert_eq!(s.batch.active.len(), 1);
    let open_cmd = seen_open.lock().unwrap().clone().expect("open sent");
    let req = open_cmd.get("request").expect("open has request");
    assert_eq!(int_of(req.get("max_tokens")), Some(2));
    let ids_list = req.get("ids").and_then(Value::as_list).expect("ids list");
    let ids_vals: Vec<i64> = ids_list.iter().filter_map(|x| int_of(Some(x))).collect();
    assert_eq!(ids_vals, vec![10, 11, 12, 60]);
    assert_eq!(int_of(req.get("in_tool_call")), Some(1));
    assert_eq!(int_of(req.get("tool_end_id")), Some(62));
    assert_eq!(int_of(req.get("penalty_prompt")), Some(3));

    // Prefill resumed j2 -> emits exact next token 61, then step emits 62 + done!
    let resumed_id = *s.batch.active.keys().next().unwrap();
    s.link.respond(move |_| {
        vec![
            token(resumed_id, 3, 61),
            v(r#"{"event":"batch_end","op":"prefill","cursor":4}"#),
        ]
    });
    s.batch.prefill(resumed_id).expect("resumed prefill succeeds");
    s.link.respond(move |_| {
        vec![
            token(resumed_id, 3, 62),
            v(&format!(
                r#"{{"event":"done","request_id":{resumed_id},"slot_generation":3,"finish_reason":"length","prompt_tokens":4,"completion_tokens":2}}"#
            )),
            batch_end("step"),
        ]
    });
    s.batch
        .command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![Value::Int(resumed_id as i64)])}, None)
        .expect("resumed final step succeeds");

    // Client j2 sees exact continuous stream [61, 62] (after 60) + done with original prompt_tokens=3 and total completion_tokens=3!
    let ev1 = j2.events.get_nowait().expect("token 61");
    let ev2 = j2.events.get_nowait().expect("token 62");
    let ev_done = j2.events.get_nowait().expect("done");
    assert_eq!(int_of(ev1.get("id")), Some(61));
    assert_eq!(int_of(ev2.get("id")), Some(62));
    assert_eq!(ev_done.get("event").and_then(Value::as_str), Some("done"));
    assert_eq!(int_of(ev_done.get("prompt_tokens")), Some(3));
    assert_eq!(int_of(ev_done.get("completion_tokens")), Some(3));

    // Client disconnect while PausedLifo frees bookkeeping immediately!
    let j3 = job(r#"{"ids": [20, 21], "max_tokens": 5}"#);
    s.batch.paused.push_back(crate::sched::batch::PausedJob {
        job: j3.clone(),
        original_prompt_len: 2,
        original_max_tokens: 5,
        generated_tokens: vec![99],
        paused_at: 1.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 10,
        original_request_id: 9,
        paused_generation: 9,
        paused_since: None,
    });
    j3.cancel_job();
    assert!(s.batch.sweep_cancelled());
    assert!(s.batch.paused.is_empty());
}

#[test]
fn test_single_session_pool_limit_and_kv_pool_status_refresh() {
    let mut s = scripted();
    s.batch.kv_pool_op = true;
    let j1 = job(r#"{"ids": [1, 2, 3], "max_tokens": 10}"#);
    let mut e1 = live(j1.clone());
    e1.generation = 1;
    e1.slot_context = 128;
    e1.ready = true;
    s.batch.active.insert(1, e1);

    // Single-session hard pool ceiling emits DONE with finish_reason="length" and pool_limit=true before max_tokens!
    s.link.respond(|_| {
        vec![
            token(1, 1, 42),
            v(r#"{"event":"done","request_id":1,"slot_generation":1,"finish_reason":"length","pool_limit":true,"prompt_tokens":3,"completion_tokens":1}"#),
            batch_end("step"),
        ]
    });
    s.batch
        .command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![Value::Int(1)])}, None)
        .expect("pool_limit length completion must be accepted");
    assert!(s.batch.active.is_empty());
    let _tok = j1.events.get_nowait().expect("token");
    let done = j1.events.get_nowait().expect("done");
    assert_eq!(done.get("finish_reason").and_then(Value::as_str), Some("length"));

    // Verify kv_pool_status refresh merges paused_count, fifo_queue_depth, and paused items cleanly.
    let j_paused = job(r#"{"ids": [5, 6], "max_tokens": 4}"#);
    s.batch.paused.push_back(crate::sched::batch::PausedJob {
        job: j_paused,
        original_prompt_len: 2,
        original_max_tokens: 4,
        generated_tokens: vec![77],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 0,
        original_request_id: 7,
        paused_generation: 7,
        paused_since: None,
    });
    s.batch.waiting.push_back(job(r#"{"ids": [8, 9], "max_tokens": 4}"#));
    s.link.respond(|_| {
        vec![
            v(r#"{"event":"kv_pool","data":{"object":"crucible.kv_pool","schema_version":1,"supported":true,"sessions":{"active_streams":0,"max_streams":8,"paused_count":0,"fifo_queue_depth":0,"items":[]},"segments":{"items":[{"id":0,"state":"active","pages_total":1024,"pages_active":10,"pages_shared":4,"pages_cold":0,"pages_spilling":0,"pages_free":1014}]}}}"#),
            batch_end("kv_pool_status"),
        ]
    });
    s.batch.refresh_kv_pool().expect("kv_pool_status refresh");
    let cached = super::sync::lock(&s.batch.shared.kv_pool_cache).clone().expect("cached snapshot").1;
    let sess = cached.get("sessions").unwrap();
    assert_eq!(int_of(sess.get("paused_count")), Some(1));
    assert_eq!(int_of(sess.get("fifo_queue_depth")), Some(1));
    let items = sess.get("items").and_then(Value::as_list).unwrap();
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].get("state").and_then(Value::as_str), Some("paused"));
    assert_eq!(int_of(items[0].get("generated_tokens")), Some(1));
}

#[test]
fn test_kv_pool_release_runs_at_the_next_boundary_and_answers_the_waiter() {
    let mut s = scripted();
    s.batch.kv_pool_release_op = true;
    let first = s.batch.shared.request_kv_pool_release(2).expect("queued");
    let second = s.batch.shared.request_kv_pool_release(0).expect("queued");
    s.link.respond(|command| {
        assert_eq!(command.get("op").and_then(Value::as_str), Some("kv_pool_release"));
        let target = int_of(command.get("target_segments")).expect("target");
        vec![
            v(&format!(r#"{{"event":"kv_pool_release","data":{{"supported":true,"target_segments":{target}}}}}"#)),
            batch_end("kv_pool_release"),
        ]
    });
    s.batch.work_once().expect("release");
    assert_eq!(s.link.ops(), vec!["kv_pool_release", "kv_pool_release"]);
    assert_eq!(int_of(first.reply.try_recv().expect("first reply").get("target_segments")), Some(2));
    assert_eq!(int_of(second.reply.try_recv().expect("second reply").get("target_segments")), Some(0));
    // The queue is empty: another pass sends no command.
    s.batch.work_once().expect("idle");
    assert_eq!(s.link.ops().len(), 2);

    // A stopped worker disconnects the waiters.
    let late = s.batch.shared.request_kv_pool_release(2).expect("queued");
    s.batch.finish();
    assert_eq!(late.reply.try_recv().unwrap_err(), std::sync::mpsc::TryRecvError::Disconnected);
}

fn answer_kv_pool(s: &Scripted) {
    s.link.respond(|command| {
        let op = command.get("op").and_then(Value::as_str).expect("op").to_string();
        let mut reply = match op.as_str() {
            "kv_pool_release" => {
                let target = int_of(command.get("target_segments")).expect("target");
                vec![v(&format!(
                    r#"{{"event":"kv_pool_release","data":{{"supported":true,"target_segments":{target}}}}}"#
                ))]
            }
            "kv_pool_status" => vec![v(r#"{"event":"kv_pool","data":{"supported":true}}"#)],
            _ => vec![],
        };
        reply.push(batch_end(&op));
        reply
    });
}

#[test]
fn test_kv_pool_release_skips_a_caller_that_gave_up() {
    let mut s = scripted();
    s.batch.kv_pool_release_op = true;
    let shared = s.batch.shared.clone();
    let err = shared.release_kv_pool(0, std::time::Duration::ZERO).unwrap_err();
    assert_eq!((err.status, err.to_string().contains("in time")), (503, true));
    let live = shared.request_kv_pool_release(8).expect("queued");
    answer_kv_pool(&s);
    s.batch.work_once().expect("release");
    assert_eq!(s.link.ops(), ["kv_pool_release"]);
    assert_eq!(int_of(live.reply.try_recv().expect("reply").get("target_segments")), Some(8));
}

#[test]
fn test_kv_pool_release_bounds_the_waiting_calls() {
    let s = scripted();
    let shared = s.batch.shared.clone();
    // Calls that gave up do not use the limit.
    for _ in 0..100 {
        shared.release_kv_pool(0, std::time::Duration::ZERO).unwrap_err();
    }
    let live: Vec<_> = (0..MAX_KV_POOL_RELEASES).map(|_| shared.request_kv_pool_release(1).expect("queued")).collect();
    assert_eq!(lock(&shared.kv_pool_releases).len(), live.len());
    assert_eq!(shared.request_kv_pool_release(1).err().expect("full").status, 503);
}

#[test]
fn test_kv_pool_release_counts_the_waiting_calls_while_the_worker_runs() {
    let mut s = scripted();
    s.batch.kv_pool_release_op = true;
    let shared = s.batch.shared.clone();
    let _live: Vec<_> = (0..MAX_KV_POOL_RELEASES).map(|_| shared.request_kv_pool_release(1).expect("queued")).collect();
    let late = Arc::new(Mutex::new(vec![]));
    let (calls, queue) = (late.clone(), shared.clone());
    s.link.respond(move |_| {
        let mut calls = lock(&calls);
        if calls.is_empty() {
            // The first release runs, so one place is free.
            calls.extend((0..MAX_KV_POOL_RELEASES).map(|_| queue.request_kv_pool_release(1)));
        }
        vec![v(r#"{"event":"kv_pool_release","data":{"supported":true}}"#), batch_end("kv_pool_release")]
    });
    s.batch.work_once().expect("release");
    assert_eq!(lock(&late).iter().filter(|call| call.is_ok()).count(), 1);
    // A pass runs only the calls that waited at its start.
    assert_eq!(s.link.ops().len(), MAX_KV_POOL_RELEASES);
    assert_eq!(lock(&shared.kv_pool_releases).len(), 1);
}

#[test]
fn test_kv_pool_release_ends_at_once_when_the_engine_stops() {
    let s = scripted();
    let shared = s.batch.shared.clone();
    let waiting = shared.request_kv_pool_release(2).expect("queued");
    shared.close_jobs();
    assert_eq!(waiting.reply.try_recv().unwrap_err(), std::sync::mpsc::TryRecvError::Disconnected);
    // A call that passed the handler's check before the close.
    let err = shared.release_kv_pool(2, std::time::Duration::from_secs(1)).unwrap_err();
    assert_eq!((err.status, err.to_string().as_str()), (503, "The engine stopped."));
    assert!(lock(&shared.kv_pool_releases).is_empty());

    // The engine stops while the call waits.
    let s = scripted();
    let shared = s.batch.shared.clone();
    let caller = {
        let shared = shared.clone();
        std::thread::spawn(move || shared.release_kv_pool(2, std::time::Duration::from_secs(20)))
    };
    while lock(&shared.kv_pool_releases).is_empty() {
        std::thread::yield_now();
    }
    shared.close_jobs();
    assert_eq!(caller.join().expect("caller").unwrap_err().to_string(), "The engine stopped.");
}

#[test]
fn test_kv_pool_release_runs_after_the_cancellations_and_refreshes_once() {
    let mut s = scripted();
    s.batch.kv_pool_op = true;
    s.batch.kv_pool_release_op = true;
    let gone = job(r#"{"ids": [1, 2, 3], "max_tokens": 4}"#);
    let mut entry = live(gone.clone());
    entry.generation = 1;
    s.batch.active.insert(1, entry);
    gone.cancel_job();
    s.batch.shared.kv_pool_requested.store(true, std::sync::atomic::Ordering::Release);
    let _waiter = s.batch.shared.request_kv_pool_release(2).expect("queued");
    answer_kv_pool(&s);
    s.batch.work_once().expect("tick");
    assert_eq!(s.link.ops(), ["close", "kv_pool_release", "kv_pool_status"]);
}

#[test]
fn test_kv_pool_release_shows_in_the_silence_detail() {
    let mut s = scripted();
    s.batch.kv_pool_release_op = true;
    let _waiter = s.batch.shared.request_kv_pool_release(2).expect("queued");
    let shared = s.batch.shared.clone();
    let seen = Arc::new(Mutex::new(None));
    let seen_c = seen.clone();
    s.link.respond(move |_| {
        *seen_c.lock().unwrap() = shared.silence_detail(0.0);
        vec![v(r#"{"event":"kv_pool_release","data":{"supported":true}}"#), batch_end("kv_pool_release")]
    });
    s.batch.work_once().expect("release");
    let detail = seen.lock().unwrap().clone().expect("in flight");
    assert!(detail.starts_with("op=kv_pool_release "), "{detail}");
    assert!(s.batch.shared.silence_detail(0.0).is_none());
}

#[test]
fn test_kv_pool_release_rejects_a_wrong_engine_reply() {
    let mut s = scripted();
    s.batch.kv_pool_release_op = true;
    let waiter = s.batch.shared.request_kv_pool_release(2).expect("queued");
    s.link.respond(|_| vec![batch_end("ping")]);
    assert!(err_is_runtime(s.batch.work_once()));
    assert!(waiter.reply.try_recv().is_err());
}

#[test]
fn test_phase2c_audit_regressions_c1_h2_m1_m4_l2() {
    // 1. C1: Interleaved prefill where VerifyStep(decoders) LIFO-pauses the prefilling request_id
    //    AND/OR a third peer outside `decoders` inside batch_part -> zero Protocol error, clean move to paused!
    {
        let mut s = ready_peer(super::scheduler::INTERLEAVE_MIN_ROWS);
        s.batch.shared.config_mut().model.arch = "nemochonk".into();
        s.batch.prefill_rows = Some(4096);
        let j1 = job_with(d(&format!(r#"{{"ids": {}, "max_tokens": 10}}"#, range_ids(512))), 11);
        let j2 = job_with(d(r#"{"ids": [1, 2, 3, 4], "max_tokens": 10}"#), 128);
        let j3 = job_with(d(r#"{"ids": [5, 6, 7, 8], "max_tokens": 10}"#), 13);
        let mut e1 = live(j1);
        e1.generation = 1;
        e1.slot_context = 1024;
        e1.ready = false;
        let mut e2 = live(j2);
        e2.generation = 2;
        e2.slot_context = 1024;
        e2.ready = true;
        let mut e3 = live(j3);
        e3.generation = 3;
        e3.slot_context = 1024;
        e3.ready = false; // Third active peer outside `decoders = [2]`!
        s.batch.active.clear();
        s.batch.active.insert(1, e1);
        s.batch.active.insert(2, e2);
        s.batch.active.insert(3, e3);
        s.batch.prefill_rate = 1234.0;

        // Prefill of request 1 interleaves decoder 2; VerifyStep pauses BOTH third peer 3 and prefiller 1!
        s.link.respond(|_| {
            vec![
                token(2, 2, 77),
                v(r#"{"event":"paused","request_id":3,"slot_generation":3}"#),
                v(r#"{"event":"paused","request_id":1,"slot_generation":1}"#),
                v(r#"{"event":"batch_part","op":"verify_step","pass_rows":1}"#),
                batch_end("prefill"),
            ]
        });
        s.batch.prefill(1).expect("C1: interleaved prefill pause must not fail with Protocol error");
        assert!(!s.batch.active.contains_key(&1));
        assert!(!s.batch.active.contains_key(&3));
        assert!(s.batch.active.contains_key(&2));
        // M4: paused queue must be sorted ascending by original_request_id: [1, 3] (NOT [3, 1]!).
        let paused_ids: Vec<u64> = s.batch.paused.iter().map(|p| p.original_request_id).collect();
        assert_eq!(paused_ids, vec![1, 3], "M4: multi-step LIFO pauses must resume in ascending FIFO order");
        assert_eq!(s.batch.prefill_rate, 1234.0, "paused prefill must not skew prefill_rate");
    }

    // 2. H2 + L2: Resumed LIFO-paused job is excluded from prefill_batch and logs effective_prompt_len!
    {
        let mut s = scripted();
        s.batch.prefill_batch_op = true;
        s.batch.prefill_rows = Some(512);
        let j_res = job(r#"{"ids": [1,2,3,4,5,6,7,8,9,10,11,12], "max_tokens": 10}"#);
        let mut e_res = live(j_res);
        e_res.generation = 1;
        e_res.slot_context = 256;
        e_res.already_emitted = 3;
        e_res.resumed_prompt_len = Some(15);
        e_res.resumed_max_tokens = Some(7);
        e_res.generated_tokens = vec![50, 51, 52];
        s.batch.active.insert(1, e_res);
        let pending = s.batch.pending_prefills();
        assert!(s.batch.prefill_batch_candidates(1, &pending).unwrap().is_empty(),
                "H2: resumed job must be excluded from prefill_batch");

        // L2: prefill_line logs effective_prompt_len (15), not stale job.ids_len() (12).
        s.link.respond(|_| {
            vec![
                token(1, 1, 53),
                v(r#"{"event":"batch_end","op":"prefill","cursor":15,"engine_s":0.01}"#),
            ]
        });
        s.batch.prefill(1).expect("resumed prefill succeeds");
        let emitted = s.sink.lines();
        assert!(
            emitted.iter().any(|l| l.contains("crucible_prefill") && l.contains("\"total\": 15")),
            "L2: expected prefill_line total=15, got {emitted:?}"
        );
    }

    // 3. M1: compile_pending during open_resumed keeps PausedJob in self.paused with tokens intact!
    {
        let mut s = scripted();
        s.batch.free_contexts = vec![256];
        s.batch.completion_epoch = 5;
        let jc = job(r#"{"ids": [10, 11, 12], "max_tokens": 8}"#);
        s.batch.paused.push_back(crate::sched::batch::PausedJob {
            job: jc.clone(),
            original_prompt_len: 3,
            original_max_tokens: 8,
            generated_tokens: vec![80, 81],
            paused_at: 0.0,
            paused_count: 1,
            turn: None,
            tally: None,
            paused_epoch: 1,
            original_request_id: 4,
            paused_generation: 4,
            paused_since: None,
        });
        s.link.respond(|_| {
            vec![
                v(r#"{"event":"error","recoverable":true,"error":"constraint_pending: compiling"}"#),
                batch_end("open"),
            ]
        });
        assert!(s.batch.admit().expect("admit with compile_pending"));
        assert!(s.batch.waiting.is_empty(), "M1: resumed job must NOT downgrade to self.waiting");
        assert_eq!(s.batch.paused.len(), 1, "M1: resumed job must stay in self.paused");
        assert_eq!(s.batch.paused[0].generated_tokens, vec![80, 81]);
        assert_eq!(s.batch.paused[0].original_request_id, 4);
        assert!(s.batch.resuming_job.is_none(), "M1: resuming_job must be cleared");
        // Respects compile_waits backoff on immediate retry without hammering engine.
        assert!(!s.batch.admit().expect("compile_waits backoff holds retry"));
    }
}

#[test]
fn test_prefix_cache_logging_default_off_emits_nothing() {
    let mut s = scripted();
    s.batch.free_contexts = vec![128];
    s.link.respond(|cmd| match cmd.get("op").and_then(Value::as_str) {
        Some("open") => vec![
            v(r#"{"event":"opened","request_id":1,"slot_generation":1,"slot_context":128,"cached_tokens":3}"#),
            batch_end("open"),
        ],
        _ => vec![
            token(1, 1, 7),
            v(r#"{"event":"done","request_id":1,"slot_generation":1,"prompt_tokens":5,"completion_tokens":1,"finish_reason":"length","cached_tokens":3,"restore_seconds":0.01}"#),
            batch_end("prefill"),
        ],
    });
    let j = job(r#"{"ids": [1, 2, 3, 4, 5], "max_tokens": 1, "cache_control": "auto"}"#);
    assert!(s.batch.open(&j, 128).expect("open"));
    assert!(s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 1i64}, Some(2)).is_ok());
    assert!(
        !s.sink.lines().iter().any(|l| l.starts_with("crucible_prefix_cache ")),
        "expected no prefix cache line when disabled, got {:?}",
        s.sink.lines()
    );
}

#[test]
fn test_prefix_cache_logging_emits_once_on_done_with_restore_ms() {
    let mut s = scripted();
    s.batch.shared.config_mut().log_prefix_cache = true;
    s.batch.free_contexts = vec![128, 128];
    s.link.respond(|cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let rid = int_of(cmd.get("request_id")).unwrap_or(1);
        match (op, rid) {
            ("open", 1) => vec![
                v(r#"{"event":"opened","request_id":1,"slot_generation":1,"slot_context":128,"cached_tokens":4}"#),
                batch_end("open"),
            ],
            ("prefill", 1) => vec![
                token(1, 1, 7),
                // Final done reports deferred cached_tokens (6) and restore_seconds (0.0125).
                v(r#"{"event":"done","request_id":1,"slot_generation":1,"prompt_tokens":10,"completion_tokens":1,"finish_reason":"length","cached_tokens":6,"restore_seconds":0.0125}"#),
                batch_end("prefill"),
            ],
            ("open", 2) => vec![
                v(r#"{"event":"opened","request_id":2,"slot_generation":2,"slot_context":128,"cached_tokens":0}"#),
                batch_end("open"),
            ],
            ("prefill", 2) => vec![
                token(2, 2, 9),
                v(r#"{"event":"done","request_id":2,"slot_generation":2,"prompt_tokens":8,"completion_tokens":1,"finish_reason":"length","cached_tokens":0}"#),
                batch_end("prefill"),
            ],
            _ => vec![batch_end(op)],
        }
    });

    let j1 = job(r#"{"ids": [1,2,3,4,5,6,7,8,9,10], "max_tokens": 1, "cache_control": "auto"}"#);
    j1.turn_set("client_request_id", Value::str("sess-a-1"));
    assert!(s.batch.open(&j1, 128).expect("open 1"));
    // No line yet on opened alone; wait for final done.
    assert!(
        !s.sink.lines().iter().any(|l| l.starts_with("crucible_prefix_cache ")),
        "must not emit on opened before final done: {:?}",
        s.sink.lines()
    );
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 1i64}, Some(6)).expect("prefill 1");

    let j2 = job(r#"{"ids": [1,2,3,4,5,6,7,8], "max_tokens": 1, "cache_control": "bypass"}"#);
    j2.turn_set("client_request_id", Value::str("bad\nsecret"));
    assert!(s.batch.open(&j2, 128).expect("open 2"));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 2i64}, Some(8)).expect("prefill 2");

    let lines: Vec<String> =
        s.sink.lines().into_iter().filter(|l| l.starts_with("crucible_prefix_cache ")).collect();
    assert_eq!(lines.len(), 2, "expected one line per completed request, got {lines:?}");
    assert_eq!(
        lines[0],
        r#"crucible_prefix_cache {"request_id": 1, "client_request_id": "sess-a-1", "prompt_tokens": 10, "cached_tokens": 6, "hit_pct": 60.0, "prefill_tokens": 4, "restore_ms": 12.5, "cache_control": "auto"}"#
    );
    assert_eq!(
        lines[1],
        r#"crucible_prefix_cache {"request_id": 2, "prompt_tokens": 8, "cached_tokens": 0, "hit_pct": 0.0, "prefill_tokens": 8, "cache_control": "bypass"}"#
    );
}

#[test]
fn test_prefix_cache_logging_lifo_pause_resume_emits_once_with_original_id_and_prompt() {
    let mut s = scripted();
    s.batch.shared.config_mut().log_prefix_cache = true;
    s.batch.free_contexts = vec![128];
    s.link.respond(|cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let rid = int_of(cmd.get("request_id")).unwrap_or(1);
        match (op, rid) {
            ("open", 1) => vec![
                v(r#"{"event":"opened","request_id":1,"slot_generation":1,"slot_context":128,"cached_tokens":6}"#),
                batch_end("open"),
            ],
            ("prefill", 1) => vec![
                token(1, 1, 42),
                v(r#"{"event":"paused","request_id":1,"slot_generation":1,"reason":"kv_pool_lifo"}"#),
                batch_end("prefill"),
            ],
            ("open", 2) => vec![
                v(r#"{"event":"opened","request_id":2,"slot_generation":2,"slot_context":128,"cached_tokens":11}"#),
                batch_end("open"),
            ],
            ("prefill", 2) => vec![
                token(2, 2, 43),
                v(r#"{"event":"done","request_id":2,"slot_generation":2,"prompt_tokens":11,"completion_tokens":1,"finish_reason":"length","cached_tokens":11,"restore_seconds":0.004}"#),
                batch_end("prefill"),
            ],
            _ => vec![batch_end(op)],
        }
    });

    let j = job(r#"{"ids": [1,2,3,4,5,6,7,8,9,10], "max_tokens": 2, "cache_control": "auto"}"#);
    j.turn_set("client_request_id", Value::str("sess-pause"));
    assert!(s.batch.open(&j, 128).expect("open 1"));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 1i64}, Some(4)).expect("prefill+pause");
    assert_eq!(s.batch.paused.len(), 1);
    assert!(
        !s.sink.lines().iter().any(|l| l.starts_with("crucible_prefix_cache ")),
        "must not emit while paused: {:?}",
        s.sink.lines()
    );

    // Resume via admit (frees slot_context=128 -> open_resumed uses engine request_id=2).
    assert!(s.batch.admit().expect("admit paused"));
    assert!(s.batch.active.contains_key(&2));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 2i64}, Some(0)).expect("resumed prefill+done");

    let lines: Vec<String> =
        s.sink.lines().into_iter().filter(|l| l.starts_with("crucible_prefix_cache ")).collect();
    assert_eq!(lines.len(), 1, "LIFO pause/resume must emit exactly one line, got {lines:?}");
    assert_eq!(
        lines[0],
        r#"crucible_prefix_cache {"request_id": 1, "client_request_id": "sess-pause", "prompt_tokens": 10, "cached_tokens": 6, "hit_pct": 60.0, "prefill_tokens": 4, "restore_ms": 4.0, "cache_control": "auto"}"#
    );
}

#[test]
fn test_issue_267_cached_followup_not_starved_by_progressing_long_prompt() {
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1280.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![262_144, 262_144, 262_144];
    s.batch.streams = 3;

    let clock = s.clock.clone();
    let prefill_order = Arc::new(Mutex::new(Vec::<u64>::new()));
    let order_cb = prefill_order.clone();
    let dec_steps = Arc::new(Mutex::new(0usize));
    let dec_cb = dec_steps.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" => {
                let cached = if id == 3 { 154_217 } else { 0 };
                vec![
                    v(&format!(
                        r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":262144,"cached_tokens":{cached}}}"#
                    )),
                    batch_end("open"),
                ]
            }
            "prefill" => {
                order_cb.lock().expect("order").push(id);
                if id == 1 {
                    clock.advance(3.2);
                    vec![batch_end("prefill")]
                } else {
                    clock.advance(0.39);
                    vec![token(id, id, 42), batch_end("prefill")]
                }
            }
            "step" | "verify_step" | "spec_step" => {
                *dec_cb.lock().expect("dec_steps") += 1;
                clock.advance(0.10);
                vec![token(2, 2, 7), batch_end(op)]
            }
            _ => vec![batch_end(op)],
        }
    });

    // Request 1: 120,648 cold tokens. Request 2: live active decoder that interleaves throughout.
    let long_job = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(120_648)));
    assert!(s.batch.open(&long_job, 262_144).expect("open 1"));
    let dec_job = job(r#"{"ids": [1, 2], "max_tokens": 1000}"#);
    assert!(s.batch.open(&dec_job, 262_144).expect("open 2"));
    s.batch.active.get_mut(&2).expect("dec").ready = true;
    s.batch.active.get_mut(&2).expect("dec").prefilled = 2;
    s.batch.active.get_mut(&2).expect("dec").last_step = Some(s.clock.monotonic_now());

    // Advance Request 1 through 21 chunks (86,016 tokens, past the 2/3 crossover where unpatched main
    // flips overdue at 69.3 s >= 55.1125 s) while draining Request 2 so it stays alive.
    while s.batch.active[&1].prefilled < 86_016 {
        assert!(s.batch.schedule().expect("schedule long"));
        dec_job.events.drain();
    }
    assert!(!dec_job.is_cancelled(), "decoder must remain live during interleaved prefill");
    assert!(*dec_steps.lock().expect("dec_steps") >= 20, "decoder must actually interleave steps");

    // Now Request 3 arrives with 154,217 of 154,350 tokens cached (only 133 new tokens).
    let short_followup = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(154_350)));
    assert!(s.batch.open(&short_followup, 262_144).expect("open 3"));
    prefill_order.lock().expect("clear").clear();

    // Schedule until the next prefill executes: it MUST pick Request 3 (133 rows), not Request 1 (34,632 rows).
    while prefill_order.lock().expect("order").is_empty() {
        assert!(s.batch.schedule().expect("schedule followup"));
        dec_job.events.drain();
    }
    assert!(!dec_job.is_cancelled(), "decoder must still be live");
    assert_eq!(
        *prefill_order.lock().expect("order"),
        vec![3],
        "cached 133-token follow-up must run ahead of a progressing 120K prompt"
    );
}

#[test]
fn test_issue_267_prior_wait_plus_uninterrupted_progress_does_not_flip_overdue() {
    // Regression test for H1: Request 2 (120,648 tokens) waits 32 s behind Request 1 (40,960 tokens),
    // then makes uninterrupted progress for 25 chunks down to 18,248 tokens. Running its own chunk 25
    // must NOT flip Request 2 overdue and starve a newly arriving 133-token cached follow-up.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1280.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![262_144; 3];
    s.batch.streams = 3;

    let clock = s.clock.clone();
    let prefill_order = Arc::new(Mutex::new(Vec::<u64>::new()));
    let order_cb = prefill_order.clone();
    let req1_done = Arc::new(Mutex::new(0i64));
    let req1_cb = req1_done.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" => {
                let cached = if id == 3 { 154_217 } else { 0 };
                vec![
                    v(&format!(
                        r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":262144,"cached_tokens":{cached}}}"#
                    )),
                    batch_end("open"),
                ]
            }
            "prefill" => {
                order_cb.lock().expect("order").push(id);
                if id == 1 {
                    clock.advance(3.2);
                    let mut done = req1_cb.lock().expect("done");
                    *done += 4096;
                    if *done >= 40_960 {
                        vec![
                            token(1, 1, 99),
                            v(r#"{"event":"done","request_id":1,"slot_generation":1,"prompt_tokens":40960,"completion_tokens":1,"finish_reason":"length"}"#),
                            batch_end("prefill"),
                        ]
                    } else {
                        vec![batch_end("prefill")]
                    }
                } else if id == 2 {
                    clock.advance(3.2);
                    vec![batch_end("prefill")]
                } else {
                    clock.advance(0.39);
                    vec![token(id, id, 42), batch_end("prefill")]
                }
            }
            _ => vec![batch_end(op)],
        }
    });

    let med = job(&format!(r#"{{"ids": {}, "max_tokens": 1}}"#, range_ids(40_960)));
    let long = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(120_648)));
    assert!(s.batch.open(&med, 262_144).expect("open 1"));
    assert!(s.batch.open(&long, 262_144).expect("open 2"));

    // Request 1 drains first (32 s), leaving Request 2 with 32 s prior wait; then Request 2 runs 25 chunks.
    while s.batch.active[&2].prefilled < 25 * 4096 {
        assert!(s.batch.schedule().expect("schedule"));
    }
    assert!(!s.batch.active.contains_key(&1));

    // Request 3 (133 new tokens) arrives at t = 112 s when Request 2 has 18,248 rows left.
    let short_followup = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(154_350)));
    assert!(s.batch.open(&short_followup, 262_144).expect("open 3"));
    prefill_order.lock().expect("clear").clear();
    assert!(s.batch.schedule().expect("schedule followup"));
    assert_eq!(
        *prefill_order.lock().expect("order"),
        vec![3],
        "prior non-starving wait plus own progress must not flip long prompt overdue"
    );
}

#[test]
fn test_issue_267_starved_long_prompt_still_ages_ahead_of_short_flood_with_open_restore() {
    // Regression test for H2: synchronous KV restore time inside other requests' `open` must NOT credit
    // waiting prefills and amplify starvation past the aging budget.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![32_768; 4];
    s.batch.streams = 4;

    let clock = s.clock.clone();
    let prefill_order = Arc::new(Mutex::new(Vec::<u64>::new()));
    let order_cb = prefill_order.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" => {
                let cached = if id > 1 { 123 } else { 0 };
                if id > 1 {
                    // Simulate a 1.5 s synchronous KV restore for each arriving cached follow-up.
                    clock.advance(1.5);
                }
                vec![
                    v(&format!(
                        r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":32768,"cached_tokens":{cached}}}"#
                    )),
                    batch_end("open"),
                ]
            }
            "prefill" => {
                order_cb.lock().expect("order").push(id);
                if id == 1 {
                    clock.advance(4.0);
                    vec![batch_end("prefill")]
                } else {
                    clock.advance(0.15);
                    vec![
                        token(id, id, 42),
                        v(&format!(
                            r#"{{"event":"done","request_id":{id},"slot_generation":{id},"prompt_tokens":256,"completion_tokens":1,"finish_reason":"length"}}"#
                        )),
                        batch_end("prefill"),
                    ]
                }
            }
            _ => vec![batch_end(op)],
        }
    });

    // Request 1 (16,384 tokens) needs aging_floor + 2 * 16.384 = 33.768 s before aging ahead.
    let long_job = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(16_384)));
    assert!(s.batch.open(&long_job, 32_768).expect("open long"));

    // 21 cached follow-ups * (1.5 s open + 0.15 s prefill) = 34.65 s > 33.768 s.
    let mut ran_long_at = None;
    for k in 1..=25 {
        let short_job = job(&format!(r#"{{"ids": {}, "max_tokens": 1}}"#, range_ids(256)));
        assert!(s.batch.open(&short_job, 32_768).expect("open short"));
        prefill_order.lock().expect("clear").clear();
        assert!(s.batch.schedule().expect("schedule"));
        if *prefill_order.lock().expect("order") == vec![1] {
            ran_long_at = Some(k);
            break;
        }
    }
    assert_eq!(s.batch.active[&1].prefill_credit_s, 4.0, "only Request 1's own prefill should credit it");
    assert!(
        ran_long_at.is_some_and(|k| k <= 22),
        "Request 1 must age ahead within ~34 s (<= 22 follow-ups), not starve via open restore credit: got {ran_long_at:?}"
    );
}

#[test]
fn test_issue_267_starved_long_prompt_ages_under_live_decode_and_short_flood() {
    // Regression test for Round 2 H1: live decode steps interleaved with continuous short follow-ups
    // must NOT credit a stalled long prompt and multiply its starvation wait beyond 1x aging budget.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![32_768; 4];
    s.batch.streams = 4;

    let clock = s.clock.clone();
    let prefill_order = Arc::new(Mutex::new(Vec::<u64>::new()));
    let order_cb = prefill_order.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" => vec![
                v(&format!(
                    r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":32768,"cached_tokens":0}}"#
                )),
                batch_end("open"),
            ],
            "prefill" => {
                order_cb.lock().expect("order").push(id);
                if id == 1 {
                    clock.advance(4.0);
                    vec![batch_end("prefill")]
                } else {
                    clock.advance(0.05);
                    vec![
                        token(id, id, 42),
                        v(&format!(
                            r#"{{"event":"done","request_id":{id},"slot_generation":{id},"prompt_tokens":50,"completion_tokens":1,"finish_reason":"length"}}"#
                        )),
                        batch_end("prefill"),
                    ]
                }
            }
            "step" | "verify_step" | "spec_step" => {
                clock.advance(0.22);
                vec![token(2, 2, 7), batch_end(op)]
            }
            _ => vec![batch_end(op)],
        }
    });

    // Request 1: 16,384 cold tokens (budget = 1.0 + 2.0 * 16.384 = 33.768 s).
    let long_job = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(16_384)));
    assert!(s.batch.open(&long_job, 32_768).expect("open long"));
    let dec_job = job(r#"{"ids": [1, 2], "max_tokens": 2000}"#);
    assert!(s.batch.open(&dec_job, 32_768).expect("open dec"));
    s.batch.active.get_mut(&2).expect("dec").ready = true;
    s.batch.active.get_mut(&2).expect("dec").prefilled = 2;
    s.batch.active.get_mut(&2).expect("dec").last_step = Some(s.clock.monotonic_now());
    s.batch.last_step = s.clock.monotonic_now();

    let mut short_opened = 0usize;
    let mut ran_long_at_s = None;
    for _ in 0..500 {
        if s.batch.active.len() == 2 {
            let short_job = job(&format!(r#"{{"ids": {}, "max_tokens": 1}}"#, range_ids(50)));
            assert!(s.batch.open(&short_job, 32_768).expect("open short"));
            short_opened += 1;
        }
        prefill_order.lock().expect("clear").clear();
        let before = s.clock.monotonic_now();
        assert!(s.batch.schedule().expect("schedule"));
        dec_job.events.drain();
        if *prefill_order.lock().expect("order") == vec![1] {
            ran_long_at_s = Some(before);
            break;
        }
    }
    assert!(!dec_job.is_cancelled(), "decoder must remain live");
    assert!(
        ran_long_at_s.is_some_and(|t| t <= 35.0),
        "stalled 16K prompt must age ahead near its 33.77 s budget under live decode, got {ran_long_at_s:?} after {short_opened} follow-ups"
    );
    assert_eq!(
        s.batch.active[&1].prefill_credit_s, 4.0,
        "only Request 1's own prefill chunk should credit it while stalled behind short follow-ups"
    );
}

#[test]
fn test_issue_267_tail_starvation_ages_under_live_decode_and_short_flood() {
    // Regression test for Round 2 H1 (tail predicate): after Request 1 progresses down to 4,096 rows
    // (tail budget = 9.192 s), a sudden flood of short follow-ups + live decode steps must NOT credit
    // Request 1's credit_since_prefill_s and starve its tail past 1x tail budget.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![32_768; 4];
    s.batch.streams = 4;

    let clock = s.clock.clone();
    let prefill_order = Arc::new(Mutex::new(Vec::<u64>::new()));
    let order_cb = prefill_order.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" => vec![
                v(&format!(
                    r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":32768,"cached_tokens":0}}"#
                )),
                batch_end("open"),
            ],
            "prefill" => {
                order_cb.lock().expect("order").push(id);
                if id == 1 {
                    clock.advance(4.0);
                    vec![batch_end("prefill")]
                } else {
                    clock.advance(0.05);
                    vec![
                        token(id, id, 42),
                        v(&format!(
                            r#"{{"event":"done","request_id":{id},"slot_generation":{id},"prompt_tokens":50,"completion_tokens":1,"finish_reason":"length"}}"#
                        )),
                        batch_end("prefill"),
                    ]
                }
            }
            "step" | "verify_step" | "spec_step" => {
                clock.advance(0.22);
                vec![token(2, 2, 7), batch_end(op)]
            }
            _ => vec![batch_end(op)],
        }
    });

    let long_job = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(16_384)));
    assert!(s.batch.open(&long_job, 32_768).expect("open long"));
    let dec_job = job(r#"{"ids": [1, 2], "max_tokens": 2000}"#);
    assert!(s.batch.open(&dec_job, 32_768).expect("open dec"));
    s.batch.active.get_mut(&2).expect("dec").ready = true;
    s.batch.active.get_mut(&2).expect("dec").prefilled = 2;
    s.batch.active.get_mut(&2).expect("dec").last_step = Some(s.clock.monotonic_now());
    s.batch.last_step = s.clock.monotonic_now();

    // Progress Request 1 through 3 chunks (12,288 / 16,384), leaving 4,096 rows (tail budget = 9.192 s).
    while s.batch.active[&1].prefilled < 12_288 {
        assert!(s.batch.schedule().expect("progress long"));
        dec_job.events.drain();
    }
    let tail_start = s.clock.monotonic_now();

    let mut tail_wait = None;
    for _ in 0..300 {
        if s.batch.active.len() == 2 {
            let short_job = job(&format!(r#"{{"ids": {}, "max_tokens": 1}}"#, range_ids(50)));
            assert!(s.batch.open(&short_job, 32_768).expect("open short"));
        }
        prefill_order.lock().expect("clear").clear();
        let before = s.clock.monotonic_now();
        assert!(s.batch.schedule().expect("schedule tail"));
        dec_job.events.drain();
        if *prefill_order.lock().expect("order") == vec![1] {
            tail_wait = Some(before - tail_start);
            break;
        }
    }
    assert!(!dec_job.is_cancelled(), "decoder must remain live");
    assert!(
        tail_wait.is_some_and(|w| w <= 10.0),
        "4,096-row tail must age ahead within its ~9.19 s tail budget under live decode, got {tail_wait:?}"
    );
}

#[test]
fn test_issue_267_rejected_open_does_not_credit_peers_or_clear_owner() {
    // Regression test for Round 3 M1 + Round 2 L1: a rejected `open` (e.g. kv_pool_busy) must neither
    // credit waiting peers nor wipe last_prefill_id from the actively progressing prefill owner.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.prefill_rows = Some(4096);
    s.batch.prefill_rate = 1000.0;
    s.batch.prefill_interleave = 0;
    s.batch.free_contexts = vec![32_768; 4];
    s.batch.streams = 4;

    let clock = s.clock.clone();
    s.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(cmd.get("request_id")).unwrap_or(0) as u64;
        match op {
            "open" if id == 4 => {
                clock.advance(0.5);
                vec![
                    v(r#"{"event":"error","error":"kv_pool_busy:no_free_pages","recoverable":true}"#),
                    batch_end("open"),
                ]
            }
            "open" => vec![
                v(&format!(
                    r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":32768,"cached_tokens":0}}"#
                )),
                batch_end("open"),
            ],
            "prefill" => {
                clock.advance(4.0);
                vec![batch_end("prefill")]
            }
            "step" | "verify_step" | "spec_step" => {
                clock.advance(0.22);
                vec![token(3, 3, 7), batch_end(op)]
            }
            _ => vec![batch_end(op)],
        }
    });

    // Request 1 (12K) is shorter than Request 2 (20K), so Request 1 becomes the active prefill owner.
    let prog = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(12_288)));
    let peer = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(20_480)));
    let dec = job(r#"{"ids": [1, 2], "max_tokens": 100}"#);
    assert!(s.batch.open(&prog, 32_768).expect("open 1"));
    assert!(s.batch.open(&peer, 32_768).expect("open 2"));
    assert!(s.batch.open(&dec, 32_768).expect("open 3"));
    s.batch.active.get_mut(&3).expect("dec").ready = true;
    s.batch.active.get_mut(&3).expect("dec").prefilled = 2;
    s.batch.active.get_mut(&3).expect("dec").last_step = Some(s.clock.monotonic_now());
    s.batch.last_step = s.clock.monotonic_now();

    // Run one chunk of Request 1 so Request 1 is the active prefill owner.
    assert!(s.batch.schedule().expect("chunk 1"));
    assert_eq!(s.batch.active[&1].prefilled, 4096);
    assert_eq!(s.batch.active[&1].prefill_credit_s, 4.0);
    assert_eq!(s.batch.active[&2].prefill_credit_s, 0.0);

    // Rejected open (Request 4, 0.5 s) must credit NEITHER Request 1 nor Request 2.
    let busy = job(&format!(r#"{{"ids": {}, "max_tokens": 16}}"#, range_ids(128)));
    assert!(!s.batch.open(&busy, 32_768).expect("open 4 busy"));
    assert_eq!(s.batch.active[&1].prefill_credit_s, 4.0);
    assert_eq!(s.batch.active[&2].prefill_credit_s, 0.0);

    // Next schedule runs the interleaved decode step (0.22 s): Request 1 MUST still receive decode credit
    // (owner preserved across rejected open) while stalled peer Request 2 receives 0.0 s.
    assert!(s.batch.schedule().expect("decode step"));
    dec.events.drain();
    assert!((s.batch.active[&1].prefill_credit_s - 4.22).abs() < 1e-9);
    assert!((s.batch.active[&1].credit_since_prefill_s - 0.22).abs() < 1e-9);
    assert_eq!(s.batch.active[&2].prefill_credit_s, 0.0);
}

#[allow(dead_code)] // a type check of the test seam
fn _uses(_: LiveRequest, _: SubmitOptions) {}

/// Two paused requests can have equal tokens and different state histories. The resume names its own pause.
#[test]
fn routed_resume_names_its_pause() {
    for (ready, routed, expected) in [(true, true, Some(41)), (false, true, None), (true, false, None)] {
        let mut s = scripted();
        {
            let mut config = s.batch.shared.config_mut();
            config.think_moe_start_ready = true;
            config.pause_id_ready = ready;
        }
        s.batch.free_contexts = vec![256];
        s.batch.completion_epoch = 5;
        let route = if routed { r#", "think_moe_top_k": 14"# } else { "" };
        s.batch.paused.push_back(crate::sched::batch::PausedJob {
            job: job(&format!(r#"{{"ids": [10, 11, 12], "max_tokens": 8{route}}}"#)),
            original_prompt_len: 3,
            original_max_tokens: 8,
            generated_tokens: vec![80, 81],
            paused_at: 0.0,
            paused_count: 1,
            turn: None,
            tally: None,
            paused_epoch: 1,
            original_request_id: 4,
            paused_generation: 41,
            paused_since: None,
        });
        let seen = std::sync::Arc::new(std::sync::Mutex::new(None::<Value>));
        let sent = seen.clone();
        s.link.respond(move |cmd| {
            *sent.lock().unwrap() = Some(cmd.clone());
            let rid = int_of(cmd.get("request_id")).unwrap();
            vec![
                v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":42,"slot_context":256,"cached_tokens":3}}"#)),
                batch_end("open"),
            ]
        });
        assert!(s.batch.admit().expect("the paused job resumes"));
        let open = seen.lock().unwrap().clone().expect("open sent");
        assert_eq!(int_of(open.get("request").and_then(|r| r.get("pause_id"))), expected);
    }
}

#[test]
fn kept_slot_return_unblocks_kv_pool_and_bumps_completion_epoch() {
    // Expired or gone kept slot return to free_contexts must unblock kv_pool_blocked and advance completion_epoch.
    let mut s = scripted();
    s.clock.set(100.0);
    s.batch.kv_pool_blocked = true;
    s.batch.completion_epoch = 3;
    let first = job(r#"{"ids":[1,2],"max_tokens":4}"#);
    s.batch.kept.insert(first.key(), (first.clone(), 2048, 0.0));
    assert!(s.batch.admit().unwrap());
    assert!(s.batch.kept.is_empty());
    assert_eq!(s.batch.free_contexts, vec![2048]);
    assert!(!s.batch.kv_pool_blocked);
    assert_eq!(s.batch.completion_epoch, 4);

    // Kept successor whose need exceeds all free+kept slots also returns slot_context cleanly.
    let mut s2 = scripted();
    s2.clock.set(1.0);
    s2.batch.kv_pool_blocked = true;
    s2.batch.completion_epoch = 7;
    let first2 = job(r#"{"ids":[1,2],"max_tokens":4}"#);
    let follow2 = SchedJob::from_parts(crate::sched::job::JobParts {
        after: Some(first2.clone()),
        ..crate::sched::job::JobParts::new(
            crate::dict! {"ids" => crate::pyval::ints(&[1; 100]), "max_tokens" => 4000_i64},
            0.0,
        )
    });
    s2.batch.kept.insert(first2.key(), (first2.clone(), 2048, 0.0));
    s2.batch.waiting.push_back(follow2.clone());
    assert!(s2.batch.admit().unwrap());
    assert!(s2.batch.kept.is_empty());
    assert_eq!(s2.batch.free_contexts, vec![2048]);
    assert!(!s2.batch.kv_pool_blocked);
    assert_eq!(s2.batch.completion_epoch, 8);
}

#[test]
fn paused_job_blocks_only_fitting_ready_slots() {
    use crate::sched::batch::PausedJob;

    // 1. A paused job requiring a larger slot (8192) must not block a short waiting job from taking a 2048 slot.
    let mut s = scripted();
    s.batch.free_contexts = vec![2048];
    s.batch.completion_epoch = 1;
    let big_paused = job(r#"{"ids":[1,2,3],"max_tokens":8190}"#);
    s.batch.paused.push_back(PausedJob {
        job: big_paused,
        original_prompt_len: 3,
        original_max_tokens: 8190,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 1,
        paused_generation: 1,
        paused_since: None,
    });
    let short_wait = job(r#"{"ids":[4,5],"max_tokens":16}"#);
    s.batch.shared.add_pending(short_wait.ids_len());
    s.batch.waiting.push_back(short_wait.clone());
    s.batch.open_stub = Some(Box::new(|_, slot| {
        assert_eq!(slot, 2048);
        true
    }));
    assert!(s.batch.admit().unwrap(), "short job should use 2048 slot while paused job needs 8192");
    assert!(s.batch.waiting.is_empty());

    // 2. A paused job waiting in compile_waits must not block a waiting job from taking a free 2048 slot.
    let mut s2 = scripted();
    s2.clock.set(1.0);
    s2.batch.free_contexts = vec![2048];
    s2.batch.completion_epoch = 2;
    let compiling = job(r#"{"ids":[1,2],"max_tokens":16}"#);
    s2.batch.compile_waits.insert(compiling.key(), (0.5, 5.0));
    s2.batch.paused.push_back(PausedJob {
        job: compiling,
        original_prompt_len: 2,
        original_max_tokens: 16,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 1,
        paused_generation: 1,
        paused_since: None,
    });
    let wait2 = job(r#"{"ids":[4,5],"max_tokens":16}"#);
    s2.batch.shared.add_pending(wait2.ids_len());
    s2.batch.waiting.push_back(wait2);
    s2.batch.open_stub = Some(Box::new(|_, slot| {
        assert_eq!(slot, 2048);
        true
    }));
    assert!(s2.batch.admit().unwrap(), "waiting job should proceed while paused job is in compile_waits");

    // 3. A resumable paused job that fits 2048 (waiting on completion_epoch while active is busy) still blocks 2048.
    let mut s3 = scripted();
    s3.batch.free_contexts = vec![2048];
    s3.batch.completion_epoch = 1;
    let active_job = job(r#"{"ids":[9],"max_tokens":8}"#);
    s3.batch.active.insert(1, LiveRequest::new(active_job));
    let ready_paused = job(r#"{"ids":[1,2],"max_tokens":16}"#);
    s3.batch.paused.push_back(PausedJob {
        job: ready_paused,
        original_prompt_len: 2,
        original_max_tokens: 16,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 2,
        paused_generation: 1,
        paused_since: None,
    });
    let wait3 = job(r#"{"ids":[4,5],"max_tokens":16}"#);
    s3.batch.shared.add_pending(wait3.ids_len());
    s3.batch.waiting.push_back(wait3);
    s3.batch.open_stub = Some(Box::new(|_, _| panic!("must not steal slot from resumable paused job")));
    assert!(!s3.batch.admit().unwrap(), "resumable paused job fitting 2048 must still block waiting job");
}

#[test]
fn admit_paused_scans_past_oversized_and_compiling_paused_heads() {
    use crate::sched::batch::PausedJob;

    // Scenario 1 (H1): mixed slot classes — paused[0] needs 8192, paused[1] needs 512, waiting[0] needs 16,
    // free_contexts = [2048]. admit() must resume paused[1] on 2048 instead of deadlocking the free slot.
    let mut s = scripted();
    s.batch.free_contexts = vec![2048];
    s.batch.completion_epoch = 2;
    let p_big = job(r#"{"ids":[1,2,3],"max_tokens":8190}"#);
    let p_small = job(r#"{"ids":[4,5],"max_tokens":510}"#);
    s.batch.paused.push_back(PausedJob {
        job: p_big,
        original_prompt_len: 3,
        original_max_tokens: 8190,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 1,
        paused_generation: 1,
        paused_since: None,
    });
    s.batch.paused.push_back(PausedJob {
        job: p_small.clone(),
        original_prompt_len: 2,
        original_max_tokens: 510,
        generated_tokens: vec![11],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 2,
        paused_generation: 2,
        paused_since: None,
    });
    let w = job(r#"{"ids":[6,7],"max_tokens":16}"#);
    s.batch.shared.add_pending(w.ids_len());
    s.batch.waiting.push_back(w);
    s.link.respond(|cmd| {
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":10,"slot_context":2048,"cached_tokens":2}}"#)),
            batch_end("open"),
        ]
    });
    assert!(s.batch.admit().unwrap(), "paused[1] must resume on free 2048 slot when paused[0] needs 8192");
    assert!(s.batch.running(&p_small));
    assert_eq!(s.batch.paused.len(), 1);

    // Scenario 2 (H1): paused[0] is in active compile_waits, paused[1] is ready for 2048.
    let mut s2 = scripted();
    s2.clock.set(1.0);
    s2.batch.free_contexts = vec![2048];
    s2.batch.completion_epoch = 2;
    let p_comp = job(r#"{"ids":[1,2],"max_tokens":64}"#);
    let p_ready = job(r#"{"ids":[4,5],"max_tokens":64}"#);
    s2.batch.compile_waits.insert(p_comp.key(), (0.5, 5.0));
    s2.batch.paused.push_back(PausedJob {
        job: p_comp,
        original_prompt_len: 2,
        original_max_tokens: 64,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 1,
        paused_generation: 1,
        paused_since: None,
    });
    s2.batch.paused.push_back(PausedJob {
        job: p_ready.clone(),
        original_prompt_len: 2,
        original_max_tokens: 64,
        generated_tokens: vec![11],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 2,
        paused_generation: 2,
        paused_since: None,
    });
    let w2 = job(r#"{"ids":[6,7],"max_tokens":16}"#);
    s2.batch.shared.add_pending(w2.ids_len());
    s2.batch.waiting.push_back(w2);
    s2.link.respond(|cmd| {
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":11,"slot_context":2048,"cached_tokens":2}}"#)),
            batch_end("open"),
        ]
    });
    assert!(s2.batch.admit().unwrap(), "paused[1] must resume on 2048 when paused[0] is in compile_waits");
    assert!(s2.batch.running(&p_ready));
    assert_eq!(s2.batch.paused.len(), 1);

    // Scenario 3 (H1 FIFO preservation): active non-empty, paused[0] (need=1000) blocked on completion_epoch,
    // paused[1] (need=1000) has older paused_epoch -> must NOT jump ahead of paused[0] onto competing 2048 slot.
    // Meanwhile paused[2] (need=200) CAN resume onto a smaller non-competing 512 slot (< 1000).
    let mut s3 = scripted();
    s3.batch.free_contexts = vec![2048];
    s3.batch.completion_epoch = 2;
    s3.batch.active.insert(1, LiveRequest::new(job(r#"{"ids":[9],"max_tokens":8}"#)));
    let p_blocked = job(r#"{"ids":[1,2],"max_tokens":999}"#);
    let p_later = job(r#"{"ids":[3,4],"max_tokens":999}"#);
    s3.batch.paused.push_back(PausedJob {
        job: p_blocked,
        original_prompt_len: 2,
        original_max_tokens: 999,
        generated_tokens: vec![10],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 2, // == completion_epoch -> blocked
        original_request_id: 2,
        paused_generation: 1,
        paused_since: None,
    });
    s3.batch.paused.push_back(PausedJob {
        job: p_later.clone(),
        original_prompt_len: 2,
        original_max_tokens: 999,
        generated_tokens: vec![11],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1, // < completion_epoch, but competes for 2048 (>= 1000)
        original_request_id: 3,
        paused_generation: 2,
        paused_since: None,
    });
    assert!(!s3.batch.admit().unwrap(), "paused[1] must not jump ahead of competing epoch-blocked paused[0]");
    assert!(!s3.batch.running(&p_later));

    let p_tiny = job(r#"{"ids":[5,6],"max_tokens":199}"#);
    s3.batch.paused.push_back(PausedJob {
        job: p_tiny.clone(),
        original_prompt_len: 2,
        original_max_tokens: 199,
        generated_tokens: vec![12],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 4,
        paused_generation: 3,
        paused_since: None,
    });
    s3.batch.free_contexts.push(512);
    s3.link.respond(|cmd| {
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":12,"slot_context":512,"cached_tokens":2}}"#)),
            batch_end("open"),
        ]
    });
    assert!(s3.batch.admit().unwrap(), "non-competing paused[2] (need 200) must resume on 512 slot (< 1000)");
    assert!(s3.batch.running(&p_tiny));
}

#[test]
fn fork_slot_allows_sibling_when_paused_job_cannot_use_slot() {
    use crate::sched::batch::PausedJob;
    use crate::sched::job::JobParts;

    let mut s = scripted();
    s.batch.shared.config_mut().fork_op = true;
    s.batch.free_contexts = vec![2048];
    s.batch.completion_epoch = 1;

    let leader = job(r#"{"ids":[1,2,3],"max_tokens":16,"cache_control":"auto"}"#);
    s.batch.stamp(&leader);
    let mut entry = LiveRequest::new(leader.clone());
    entry.ready = true;
    entry.count = 1;
    entry.slot_context = 2048;
    s.batch.active.insert(1, entry);

    let sibling = SchedJob::from_parts(JobParts {
        fork_of: Some(Arc::downgrade(&leader)),
        ..JobParts::new(crate::dict! {"ids" => crate::pyval::ints(&[1, 2, 3]), "max_tokens" => 16_i64, "cache_control" => "auto"}, 0.0)
    });
    s.batch.stamp(&sibling);
    s.batch.siblings.push_back(sibling.clone());

    // Paused job needs 8192 (> 2048): must NOT block sibling from forking into 2048!
    let big_paused = job(r#"{"ids":[9,9],"max_tokens":8191}"#);
    s.batch.paused.push_back(PausedJob {
        job: big_paused,
        original_prompt_len: 2,
        original_max_tokens: 8191,
        generated_tokens: vec![50],
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 1,
        original_request_id: 9,
        paused_generation: 1,
        paused_since: None,
    });

    let seen_fork = std::sync::Arc::new(std::sync::Mutex::new(None::<i64>));
    let seen_fork_cb = seen_fork.clone();
    s.link.respond(move |cmd| {
        *seen_fork_cb.lock().unwrap() = int_of(cmd.get("fork_from"));
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":5,"slot_context":2048,"cached_tokens":3}}"#)),
            batch_end("open"),
        ]
    });
    assert!(s.batch.fork_siblings().unwrap());
    assert_eq!(*seen_fork.lock().unwrap(), Some(1), "sibling must fork leader into 2048 slot when paused job needs 8192");
    assert!(s.batch.running(&sibling));
}

#[test]
fn hy4flash_reserves_merged_image_rows_and_isolates_their_prefixes() {
    use crate::vision::{expand_pads, VisionImage, HY4_VISION};
    let image = VisionImage { height: 512, width: 1024, unit: 32, row_end: true, downsample_ratio: 0,
        rgb: vec![].into(), digest: "a".repeat(64) };
    let (ids, offsets) = expand_pads(&[120118, 120120, 120119], &[image], &HY4_VISION).unwrap();
    assert_eq!(ids.len(), 16 * 33 + 2);
    assert_eq!(offsets, [1]);
    let prefix = |color: &str| {
        let images = Value::List(vec![Value::Dict(crate::dict! {
            "offset" => offsets[0], "height" => 512i64, "width" => 1024i64, "digest" => Value::str(color.repeat(64)),
        })]);
        let j = SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&ids), "images" => images, "max_tokens" => 4i64});
        let mut s = scripted();
        s.batch.free_contexts = vec![532, 533];
        assert_eq!(s.batch.slot_for(&j), Some(533));
        super::batch::Batch::job_prefix_tokens(&j)
    };
    assert_ne!(prefix("a"), prefix("b"));
}

#[test]
fn hy4flash_reserves_eight_verify_rows_per_slot() {
    let mut s = scripted();
    {
        let mut cfg = s.batch.shared.config_mut();
        cfg.model.arch = "hy4flash".into();
        cfg.max_spec = 7;
    }
    let mut tokens = IndexMap::new();
    for id in 1..=16 {
        let j = job(r#"{"ids":[1,2],"max_tokens":32,"spec":7}"#);
        s.batch.stamp(&j);
        let mut live = LiveRequest::new(j);
        live.ready = true;
        s.batch.active.insert(id, live);
        tokens.insert(id, vec![10]);
    }
    assert_eq!(s.batch.pass_event_budget(), 9);
    assert!(s.batch.count_rounds(&tokens, "verify_step", Some(&Value::Int(128))).is_ok());
    assert!(s.batch.count_rounds(&tokens, "verify_step", Some(&Value::Int(129))).is_err());
}

#[test]
fn nemochonk_dflash_count_rounds_validates_pass_rows_and_preserves_telemetry() {
    let mut s = scripted();
    {
        let mut cfg = s.batch.shared.config_mut();
        cfg.model.arch = "nemochonk".into();
        cfg.model_reported = true;
    }
    let ready = v(
        r#"{"event":"ready","protocol":"batch-v1","context":128,"streams":4,"slot_contexts":[128,128,128,128],"prefill_rows":16,"has_dflash":true,"max_spec":15,"model":{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}"#,
    );
    let mut check = ReadyCheck {
        streams: 4,
        expected_contexts: vec![128; 4],
        requested_layout: (4, 128, 0),
        ..Default::default()
    };
    let mut cfg_check = EngineConfig { context: 128, stop_ids: vec![2], ..Default::default() };
    check.validate(&mut cfg_check, &ready).unwrap();
    *s.batch.shared.config_mut() = cfg_check;

    // C=1 with spec=15: accepts pass_rows=16 and adaptive pass_rows=4, rejects 17.
    let j1 = job(r#"{"ids":[1,2],"max_tokens":32,"spec":15}"#);
    s.batch.stamp(&j1);
    let mut l1 = LiveRequest::new(j1.clone());
    l1.ready = true;
    s.batch.active.insert(1, l1);
    let mut toks1 = IndexMap::new();
    toks1.insert(1, vec![10, 11, 12]);
    assert!(s.batch.count_rounds(&toks1, "verify_step", Some(&Value::Int(16))).is_ok());
    assert!(s.batch.count_rounds(&toks1, "verify_step", Some(&Value::Int(4))).is_ok());
    assert!(s.batch.count_rounds(&toks1, "verify_step", Some(&Value::Int(17))).is_err());

    // C=4 with spec=15 (capped to 7 proposals/slot = 8 rows/slot -> 32 total): accepts 32, rejects 33.
    let mut toks4 = IndexMap::new();
    toks4.insert(1, vec![10]);
    for id in 2..=4u64 {
        let j = job(r#"{"ids":[1,2],"max_tokens":32,"spec":15}"#);
        s.batch.stamp(&j);
        let mut l = LiveRequest::new(j);
        l.ready = true;
        s.batch.active.insert(id, l);
        toks4.insert(id, vec![10]);
    }
    assert!(s.batch.count_rounds(&toks4, "verify_step", Some(&Value::Int(32))).is_ok());
    assert!(s.batch.count_rounds(&toks4, "verify_step", Some(&Value::Int(33))).is_err());
}

#[test]
fn nemochonk_ready_layout_must_match_the_checkpoint() {
    for (nemochonk_flash, layers, hidden, valid) in
        [(false, 72, 3072, true), (true, 92, 5632, true), (false, 92, 5632, false), (true, 72, 3072, false)]
    {
        let ready = v(&format!(
            r#"{{"event":"ready","protocol":"batch-v1","context":128,"streams":1,"slot_contexts":[128],"prefill_rows":16,"max_spec":3,"model":{{"arch":"nemochonk","vocab":262144,"eos":2,"layers":{layers},"hidden":{hidden}}}}}"#
        ));
        let mut check = ReadyCheck {
            streams: 1,
            expected_contexts: vec![128],
            requested_layout: (1, 128, 0),
            nemochonk_flash,
            ..Default::default()
        };
        let mut config = EngineConfig { context: 128, stop_ids: vec![2], ..Default::default() };
        assert_eq!(check.validate(&mut config, &ready).is_ok(), valid, "{nemochonk_flash} {layers}");
    }
}

#[test]
fn nano_prefill_adapt_is_opt_in_and_sends_the_chunk_rows() {
    for (setting, arch_is_nano, every, rows) in
        [(0, true, 8, None), (512, true, 2, Some(512)), (768, true, 2, Some(768)), (512, false, 8, None)]
    {
        let mut s = scripted();
        if arch_is_nano {
            s.batch.shared.config_mut().model.arch = "nemochonk".into();
        }
        s.batch.model_layers = 72;
        s.batch.prefill_rows = Some(2048);
        s.batch.prefill_interleave = 8;
        s.batch.interleave_min_rows = 256;
        s.batch.prefill_adapt = setting;
        let decoder = job_with(d(r#"{"ids":[1],"max_tokens":64}"#), 4096);
        let prefiller = job_with(d(&format!(r#"{{"ids":{},"max_tokens":8}}"#, range_ids(4096))), 4096);
        let mut ready = live(decoder);
        ready.ready = true;
        s.batch.active.insert(2, ready);
        let mut long = live(prefiller);
        // A prefix past the adaptive start, with prompt left to run.
        long.prefilled = 400_000;
        long.resumed_prompt_len = Some(500_000);
        s.batch.active.insert(3, long);
        assert_eq!(s.batch.adapt_floor(), if arch_is_nano { setting } else { 0 });
        s.link.push([v(r#"{"event":"batch_end","op":"prefill","cursor":400512}"#)]);
        s.batch.prefill(3).unwrap();
        let sent = lock(&s.link.sent);
        let command = v(sent.last().unwrap());
        let command = command.as_dict().unwrap();
        assert_eq!(int_of(command.get("every")), Some(every), "setting={setting} nano={arch_is_nano}");
        assert_eq!(command.get("rows").and_then(|r| int_of(Some(r))), rows, "setting={setting} nano={arch_is_nano}");
    }
}
