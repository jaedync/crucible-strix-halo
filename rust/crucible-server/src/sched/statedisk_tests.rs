//! server/tests/test_state_disk.py: the disk tier for conversation states (the stage command before an open, and the
//! flush at stop). The worker-level tests run Batch with a fake clock and a stage stub (the Python tests patch
//! time.monotonic and backend._stage); the others run the Python fake engine with FAKE_STATE_DISK.
use super::backend::SubmitOptions;
use super::batch::{
    StageReply, STAGE_AHEAD_POLL_SECONDS, STAGE_COLD_TOKENS_PER_S, STAGE_MIN_TOKENS, STAGE_NONE_POLL_SECONDS,
    STAGE_POLL_SECONDS, STAGE_REFRESH_SECONDS, STAGE_WAIT_CAP_SECONDS, STAGE_WAIT_SECONDS, STATE_FLUSH_SECONDS,
};
use super::batch_backend::{plan, BatchOptions, ReadyCheck};
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::int_of;
use super::sync::lock;
use super::testkit::*;
use crucible_chat::Value;
use std::sync::{Arc, Mutex};

fn reply(state: &str, reason: &str, tokens: i64) -> StageReply {
    StageReply { reason: reason.into(), tokens, ..StageReply::state(state) }
}

fn long_job() -> Arc<SchedJob> {
    job(&format!(r#"{{"ids": {}, "cache_control": "auto", "max_tokens": 8}}"#, range_ids(STAGE_MIN_TOKENS)))
}

/// waiting_backend: one long turn in the queue and no free slot; state answers each stage command; opened records
/// the clock of each open.
fn waiting_backend(
    state: impl FnMut(&crucible_chat::Dict) -> StageReply + Send + 'static,
) -> (Scripted, Arc<SchedJob>, Arc<Mutex<Vec<f64>>>) {
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.state_disk = true;
    let mut state = state;
    s.batch.stage_stub = Some(Box::new(move |payload, _, _, _| state(payload)));
    let opened = Arc::new(Mutex::new(vec![]));
    let (record, clock) = (opened.clone(), s.clock.clone());
    s.batch.open_stub = Some(Box::new(move |_, _| {
        lock(&record).push(clock.monotonic_now());
        true
    }));
    let job = long_job();
    assert!(s.batch.shared.jobs.put_nowait(job.clone()).is_ok());
    s.batch.shared.add_pending(job.ids_len());
    (s, job, opened)
}

fn turn_str(job: &SchedJob, key: &str) -> Option<String> {
    job.turn_get(key).and_then(|v| v.as_str().map(String::from))
}

#[test]
fn test_options_are_forwarded() {
    let options = BatchOptions {
        streams: 2,
        conversation_cache_mib: 64,
        session_replay: true,
        state_dir: Some("/home/u/states".into()),
        state_disk_gib: Some(100),
        state_write_gib_per_day: Some(0),
        state_write_delay_ms: Some(3000),
        ..BatchOptions::default()
    };
    let o = plan(&options).expect("plan").engine_options;
    let after = |name: &str| o.iter().position(|x| x == name).map(|i| o[i + 1].clone());
    assert_eq!(after("--state-disk-write-delay-ms").as_deref(), Some("3000"));
    assert_eq!(after("--state-disk-write-gib-per-day").as_deref(), Some("0"));
    assert_eq!(after("--state-dir").as_deref(), Some("/home/u/states"));
    assert_eq!(after("--state-disk-gib").as_deref(), Some("100"));
    let o = plan(&BatchOptions {
        streams: 2,
        conversation_cache_mib: 64,
        cache_probation: Some(0),
        cache_idle_minutes: Some(5),
        ..BatchOptions::default()
    })
    .expect("plan")
    .engine_options;
    let after = |name: &str| o.iter().position(|x| x == name).map(|i| o[i + 1].clone());
    assert_eq!(after("--cache-probation").as_deref(), Some("0"));
    assert_eq!(after("--cache-idle-minutes").as_deref(), Some("5"));
    let base =
        || BatchOptions { streams: 2, conversation_cache_mib: 64, session_replay: true, ..BatchOptions::default() };
    let x = || Some("/x".to_string());
    let unlimited = plan(&BatchOptions {
        state_dir: x(), state_write_gib_per_day: Some(-1), state_disk_max_temp_c: Some(75), cache_idle_minutes: Some(0), ..base()
    }).expect("unlimited").engine_options;
    assert!(unlimited.windows(2).any(|w| w == ["--state-disk-write-gib-per-day", "unlimited"]));
    assert!(!unlimited.iter().any(|arg| arg == "--cache-idle-minutes"));
    assert!(unlimited.windows(2).any(|w| w == ["--state-disk-max-temp-c", "75"]));
    let bad: Vec<BatchOptions> = vec![
        BatchOptions { state_dir: Some("relative".into()), ..base() },
        BatchOptions { cache_probation: Some(2), ..base() },
        BatchOptions { cache_probation: Some(1), conversation_cache_mib: 0, session_replay: false, ..base() },
        BatchOptions { state_dir: x(), session_replay: false, ..base() },
        BatchOptions { state_disk_gib: Some(10), ..base() },
        BatchOptions { state_dir: x(), state_disk_gib: Some(0), ..base() },
        BatchOptions { state_write_gib_per_day: Some(10), ..base() },
        BatchOptions { state_dir: x(), state_write_gib_per_day: Some(-2), ..base() },
        BatchOptions { state_write_delay_ms: Some(10), ..base() },
        BatchOptions { state_dir: x(), state_write_delay_ms: Some(60001), ..base() },
        BatchOptions { cache_idle_minutes: Some(-1), ..base() },
        BatchOptions { cache_idle_minutes: Some(10081), ..base() },
        BatchOptions { cache_idle_minutes: Some(5), conversation_cache_mib: 0, session_replay: false, ..base() },
    ];
    for (i, options) in bad.iter().enumerate() {
        assert!(matches!(plan(options), Err(SchedError::Value(_))), "case {i}");
    }
}

#[test]
fn test_a_ready_read_is_kept_while_the_turn_waits_for_a_slot() {
    let mut s = scripted();
    s.clock.set(0.0);
    let replies = Arc::new(Mutex::new(vec!["ready", "ready", "reading", "ready"].into_iter()));
    s.batch.stage_stub = Some(Box::new(move |_, _, _, _| StageReply::state(lock(&replies).next().unwrap_or("none"))));
    let job = long_job();
    let staged = |s: &mut Scripted| s.batch.staged(&job, STAGE_POLL_SECONDS, false, 0, true).expect("staged");
    assert!(staged(&mut s));
    s.clock.set(STAGE_REFRESH_SECONDS / 2.0);
    assert!(staged(&mut s)); // no poll yet
    s.clock.set(STAGE_REFRESH_SECONDS + 1.0);
    assert!(staged(&mut s)); // a poll keeps the read state ("ready")
    s.clock.set(2.0 * STAGE_REFRESH_SECONDS + 2.0);
    assert!(!staged(&mut s)); // the engine reads it again: the turn waits
    assert!(same(job.turn_get("state_disk_wait_s").as_ref(), "0"));
    s.clock.advance(1.0);
    assert!(staged(&mut s));
    const { assert!(STAGE_REFRESH_SECONDS < 60.0 / 2.0) }; // engine/runtime/state_disk.h stage_seconds
}

/// The model engine of test_a_turn_that_waits_for_a_slot_keeps_its_read: it drops a ready read that no stage touched
/// for 60 s, and a stage of a dropped read starts a new one.
struct ExpiringEngine {
    reads: i64,
    started: Option<f64>,
    touched: f64,
}

impl ExpiringEngine {
    fn state(&mut self, now: f64) -> &'static str {
        if self.started.is_some_and(|s| now - s >= 1.0) && now - self.touched > 60.0 {
            self.started = None;
        }
        if self.started.is_none() {
            self.reads += 1;
            self.started = Some(now);
        }
        self.touched = now;
        if self.started.is_some_and(|s| now - s >= 1.0) {
            "ready"
        } else {
            "reading"
        }
    }
}

#[test]
fn test_a_turn_that_waits_for_a_slot_keeps_its_read() {
    let engine = Arc::new(Mutex::new(ExpiringEngine { reads: 0, started: None, touched: 0.0 }));
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let (e, c) = (engine.clone(), clock_cell.clone());
    let (mut s, _job, _) = waiting_backend(move |_| StageReply::state(lock(&e).state(*lock(&c))));
    let opened = Arc::new(Mutex::new(vec![]));
    let (record, e2, clock) = (opened.clone(), engine.clone(), s.clock.clone());
    s.batch.open_stub = Some(Box::new(move |_, _| {
        let t = clock.monotonic_now();
        let state = lock(&e2).state(t);
        lock(&record).push((t, state));
        true
    }));
    let mut t = 0.0;
    while t < 300.0 {
        s.clock.set(t);
        *lock(&clock_cell) = t;
        assert!(!s.batch.admit().expect("admit"));
        t += 0.5;
    }
    s.clock.set(t);
    *lock(&clock_cell) = t;
    s.batch.free_contexts.push(40000);
    assert!(s.batch.admit().expect("admit"));
    assert_eq!(lock(&engine).reads, 1);
    assert_eq!(*lock(&opened), vec![(300.0, "ready")]);
}

#[test]
fn test_a_state_that_reaches_the_disk_while_the_turn_waits_is_read() {
    // R-20261017-08: the first replies are "none" (the host cache holds the state); later the tier writes it to disk.
    let state = Arc::new(Mutex::new((0i64, None::<f64>, 0i64))); // reads, started, polls
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let (st, c) = (state.clone(), clock_cell.clone());
    let (mut s, job, opened) = waiting_backend(move |_| {
        let now = *lock(&c);
        let mut st = lock(&st);
        st.2 += 1;
        if now < 100.0 {
            return StageReply::state("none");
        }
        if st.1.is_none() {
            st.0 += 1;
            st.1 = Some(now);
        }
        StageReply::state(if st.1.is_some_and(|x| now - x >= 1.0) { "ready" } else { "reading" })
    });
    let set = |s: &Scripted, t: f64| {
        s.clock.set(t);
        *lock(&clock_cell) = t;
    };
    let mut t = 0.0;
    while t < 300.0 {
        set(&s, t);
        assert!(!s.batch.admit().expect("admit"));
        t += 0.5;
    }
    s.batch.free_contexts.push(40000);
    while lock(&opened).is_empty() && t < 400.0 {
        set(&s, t);
        s.batch.admit().expect("admit");
        t += 0.05;
    }
    let (reads, _, polls) = *lock(&state);
    assert_eq!(reads, 1);
    assert_eq!(turn_str(&job, "state_disk").as_deref(), Some("ready"));
    assert!(lock(&opened)[0] - 300.0 < 1.0);
    let bound = 100.0 / STAGE_NONE_POLL_SECONDS + 1.0 / STAGE_AHEAD_POLL_SECONDS + 200.0 / STAGE_REFRESH_SECONDS + 4.0;
    assert!(polls as f64 <= bound, "{polls} polls");
}

#[test]
fn test_a_none_reply_is_checked_again_when_the_slot_frees() {
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let c = clock_cell.clone();
    let (mut s, job, opened) = waiting_backend(move |_| {
        let now = *lock(&c);
        StageReply::state(if now < 3.0 {
            "none"
        } else if now < 4.0 {
            "reading"
        } else {
            "ready"
        })
    });
    let set = |s: &Scripted, t: f64| {
        s.clock.set(t);
        *lock(&clock_cell) = t;
    };
    assert!(!s.batch.admit().expect("admit")); // the first poll: "none"
    set(&s, 3.0); // sooner than the next "none" poll of a waiting turn
    s.batch.free_contexts.push(40000);
    assert!(!s.batch.admit().expect("admit")); // the open stages again: the read started, the turn waits
    let mut t = 3.0;
    while lock(&opened).is_empty() && t < 10.0 {
        set(&s, t);
        s.batch.admit().expect("admit");
        t += 0.05;
    }
    assert!(lock(&opened)[0] >= 4.0);
    assert_eq!(turn_str(&job, "state_disk").as_deref(), Some("ready"));
    // A turn whose reply stays "none" opens at once.
    let replies = Arc::new(Mutex::new(vec![]));
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let (r, c) = (replies.clone(), clock_cell.clone());
    let (mut s, _job, opened) = waiting_backend(move |_| {
        lock(&r).push(*lock(&c));
        StageReply::state("none")
    });
    assert!(!s.batch.admit().expect("admit"));
    s.clock.set(3.0);
    *lock(&clock_cell) = 3.0;
    s.batch.free_contexts.push(40000);
    assert!(s.batch.admit().expect("admit"));
    assert_eq!((lock(&replies).clone(), lock(&opened).clone()), (vec![0.0, 3.0], vec![3.0]));
}

#[test]
fn test_only_the_next_turn_starts_a_read_and_the_others_say_they_wait() {
    let calls = Arc::new(Mutex::new(vec![]));
    let (mut s, _first, _) = waiting_backend(|_| StageReply::state("none"));
    let (record, clock) = (calls.clone(), s.clock.clone());
    s.batch.stage_stub = Some(Box::new(move |payload, position, read, _| {
        let n = payload.get("ids").and_then(Value::as_list).map_or(0, |l| l.len() as i64);
        lock(&record).push((clock.monotonic_now(), n, position, read));
        StageReply { tag: if read { 0 } else { 3 }, ..reply("none", if read { "nostate" } else { "queued" }, 0) }
    }));
    let second =
        job(&format!(r#"{{"ids": {}, "cache_control": "auto", "max_tokens": 8}}"#, range_ids(STAGE_MIN_TOKENS + 1)));
    let short = job(r#"{"ids": [1, 2, 3], "cache_control": "auto", "max_tokens": 8}"#);
    assert!(s.batch.shared.jobs.put_nowait(short).is_ok());
    assert!(s.batch.shared.jobs.put_nowait(second.clone()).is_ok());
    let mut t = 0.0;
    while t < 60.0 {
        s.clock.set(t);
        assert!(!s.batch.admit().expect("admit"));
        t += 0.5;
    }
    let calls = lock(&calls).clone();
    let head: Vec<_> = calls.iter().filter(|c| c.1 == STAGE_MIN_TOKENS).collect();
    let behind: Vec<_> = calls.iter().filter(|c| c.1 == STAGE_MIN_TOKENS + 1).collect();
    assert!(!head.is_empty() && head.iter().all(|c| c.2 == 0 && c.3));
    // The short turn between them does not count: the second long turn is next after the first.
    assert!(!behind.is_empty() && behind.iter().all(|c| c.2 == 1 && !c.3));
    assert_eq!(
        behind.iter().map(|c| c.0).collect::<Vec<_>>(),
        vec![0.0, STAGE_REFRESH_SECONDS, 2.0 * STAGE_REFRESH_SECONDS]
    );
    assert!(second.turn_get("state_disk").is_none()); // a wait report is not the turn's stage reply
    assert!(same(second.turn_get("state_disk_tag").as_ref(), "3"));
    assert_eq!(s.batch.position(&second), 1);
}

fn stage_replies(s: &Scripted, events: &[&str]) {
    s.link.push(events.iter().map(|e| v(e)).chain([v(r#"{"event": "batch_end", "op": "stage"}"#)]));
}

fn ids12() -> crucible_chat::Dict {
    d(r#"{"ids": [1, 2]}"#)
}

#[test]
fn test_the_stage_reply_carries_the_read_ahead_tag() {
    let mut s = scripted();
    stage_replies(&s, &[r#"{"event": "staged", "state": "ready", "tokens": 40, "reason": "start", "tag": 7}"#]);
    let r = s.batch.stage(&ids12(), 2, false, 0).expect("stage");
    assert_eq!((r.state.as_str(), r.reason.as_str(), r.tokens, r.tag), ("ready", "start", 40, 7));
    let last = s.link.commands().last().cloned().expect("command");
    assert!(same(last.get("position"), "2") && same(last.get("read"), "0"));
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0}"#]);
    let r = s.batch.stage(&ids12(), 0, true, 0).expect("stage");
    assert_eq!((r.state.as_str(), r.reason.as_str(), r.tokens, r.tag), ("none", "-", 0, 0));
    // The default command (next turn, may read) is the 7b3106e8 one, byte for byte.
    assert_eq!(lock(&s.link.sent).last().map(String::as_str), Some(r#"{"op":"stage","request":{"ids":[1,2]}}"#));
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0}"#]);
    s.batch.stage(&ids12(), 0, false, 0).expect("stage");
    assert!(same(s.link.commands().last(), r#"{"op": "stage", "request": {"ids": [1, 2]}, "read": 0}"#));
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0, "reason": "Bad Word"}"#]);
    assert_eq!(s.batch.stage(&ids12(), 0, true, 0).expect("stage").reason, "other");
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0, "tag": -1}"#]);
    assert!(matches!(s.batch.stage(&ids12(), 0, true, 0), Err(SchedError::Protocol(_))));
}

#[test]
fn test_the_stage_reply_carries_the_ledger_words() {
    let mut s = scripted();
    stage_replies(
        &s,
        &[
            r#"{"event": "staged", "state": "none", "tokens": 0, "reason": "room", "tag": 0, "best": 171777, "wait": "room"}"#,
        ],
    );
    let r = s.batch.stage(&ids12(), 0, true, 0).expect("stage");
    assert_eq!((r.state.as_str(), r.tokens, r.best, r.wait.as_deref()), ("none", 0, Some(171777), Some("room")));
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0}"#]);
    let r = s.batch.stage(&ids12(), 0, true, 0).expect("stage");
    assert_eq!((r.best, r.wait), (None, None));
    stage_replies(&s, &[r#"{"event": "staged", "state": "reading", "tokens": 40, "wait": "Bad Word", "best": 40}"#]);
    assert_eq!(s.batch.stage(&ids12(), 0, true, 0).expect("stage").wait, None);
    stage_replies(&s, &[r#"{"event": "staged", "state": "none", "tokens": 0, "best": -1}"#]);
    assert!(matches!(s.batch.stage(&ids12(), 0, true, 0), Err(SchedError::Protocol(_))));
}

#[test]
fn test_the_stage_job_tag_goes_only_to_an_engine_that_takes_it() {
    let mut s = scripted();
    let (j, other) = (job("{}"), job("{}"));
    assert_eq!(s.batch.job_tag(&j), 0);
    assert!(j.turn_get("state_disk_job").is_none());
    s.batch.stage_job = true;
    assert_eq!((s.batch.job_tag(&j), s.batch.job_tag(&j), s.batch.job_tag(&other)), (1, 1, 2));
    assert!(same(j.turn_get("state_disk_job").as_ref(), "1"));
    stage_replies(&s, &[r#"{"event": "staged", "state": "reading", "tokens": 40, "reason": "writing"}"#]);
    let r = s.batch.stage(&ids12(), 0, true, 1).expect("stage");
    assert_eq!((r.state.as_str(), r.reason.as_str(), r.tokens, r.tag), ("reading", "writing", 40, 0));
    assert!(same(s.link.commands().last(), r#"{"op": "stage", "request": {"ids": [1, 2]}, "job": 1}"#));
    // The ready event decides it.
    for (flags, expect) in [
        (r#""state_disk": true, "stage_job": true"#, true),
        (r#""state_disk": true"#, false),
        (r#""stage_job": true"#, false),
    ] {
        let mut check = ReadyCheck {
            streams: 1,
            expected_contexts: vec![8],
            requested_state_dir: Some("states".into()),
            ..Default::default()
        };
        let mut config = super::backend::EngineConfig { context: 8, ..Default::default() };
        let ready = v(&format!(
            r#"{{"event": "ready", "protocol": "batch-v1", "context": 8, "streams": 1, "prefill_rows": 0, "slot_contexts": [8], {flags}}}"#
        ));
        check.validate(&mut config, &ready).expect("ready");
        assert_eq!(check.stage_job, expect, "{flags}");
    }
}

#[test]
fn test_a_writing_reply_waits_and_the_poll_after_the_write_reads() {
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let c = clock_cell.clone();
    let (mut s, job, opened) =
        waiting_backend(move |_| StageReply::state(if *lock(&c) < 2.0 { "reading" } else { "ready" }));
    s.batch.free_contexts.push(40000);
    let mut t = 0.0;
    while lock(&opened).is_empty() && t < 10.0 {
        s.clock.set(t);
        *lock(&clock_cell) = t;
        s.batch.admit().expect("admit");
        t += 0.05;
    }
    let at = lock(&opened)[0];
    assert!((2.0..2.2).contains(&at), "{at}");
    assert_eq!(turn_str(&job, "state_disk").as_deref(), Some("ready"));
}

#[test]
fn test_turns_without_a_slot_are_polled_less_often() {
    let polls = Arc::new(Mutex::new(0usize));
    let p = polls.clone();
    let (mut s, _job, _) = waiting_backend(move |_| {
        *lock(&p) += 1;
        StageReply::state("reading") // a slow read
    });
    s.batch.open_stub = None;
    s.batch.shared.add_pending(-STAGE_MIN_TOKENS); // the Python test does not count the turn's tokens
    s.batch.shared.add_pending(STAGE_MIN_TOKENS);
    let mut t = 0.0;
    while t < 10.0 {
        s.clock.set(t);
        assert!(!s.batch.admit().expect("admit"));
        t += 0.01;
    }
    assert!(*lock(&polls) as f64 <= 10.0 / STAGE_AHEAD_POLL_SECONDS + 2.0);
    // With a free slot the turn waits for its read and polls it every STAGE_POLL_SECONDS again.
    s.batch.free_contexts.push(40000);
    let before = *lock(&polls);
    while t < 11.0 {
        s.clock.set(t);
        assert!(!s.batch.admit().expect("admit"));
        t += 0.01;
    }
    assert!((*lock(&polls) - before) as f64 >= 0.5 / STAGE_POLL_SECONDS);
}

#[test]
fn test_a_new_read_after_a_gap_is_a_new_wait() {
    let mut s = scripted();
    s.clock.set(0.0);
    let replies = Arc::new(Mutex::new(vec!["reading", "reading", "ready"].into_iter()));
    s.batch.stage_stub = Some(Box::new(move |_, _, _, _| StageReply::state(lock(&replies).next().unwrap_or("none"))));
    let job = long_job();
    assert!(!s.batch.staged(&job, STAGE_POLL_SECONDS, false, 0, true).expect("staged"));
    s.clock.set(300.0);
    assert!(!s.batch.staged(&job, STAGE_POLL_SECONDS, false, 0, true).expect("staged"));
    assert!(same(job.turn_get("state_disk_wait_s").as_ref(), "0"));
    s.clock.advance(1.0);
    assert!(s.batch.staged(&job, STAGE_POLL_SECONDS, false, 0, true).expect("staged"));
}

/// A read that has no room until t=100 (first_reply), then starts, and ends 0.5 s later.
fn late_read(first_reply: &'static str, first_reason: &'static str) {
    let clock_cell = Arc::new(Mutex::new(0.0f64));
    let started = Arc::new(Mutex::new(None::<f64>));
    let (c, st) = (clock_cell.clone(), started.clone());
    let (mut s, job, opened) = waiting_backend(move |_| {
        let now = *lock(&c);
        if now < 100.0 {
            return reply(first_reply, first_reason, 100000);
        }
        let mut st = lock(&st);
        let begun = *st.get_or_insert(now);
        reply(if now - begun >= 0.5 { "ready" } else { "reading" }, if now == begun { "start" } else { "-" }, 100000)
    });
    let set = |s: &Scripted, t: f64| {
        s.clock.set(t);
        *lock(&clock_cell) = t;
    };
    let mut t = 0.0;
    while t < 100.0 {
        set(&s, t);
        assert!(!s.batch.admit().expect("admit"));
        t += 0.5;
    }
    s.batch.free_contexts.push(40000);
    while lock(&opened).is_empty() && t < 200.0 {
        set(&s, t);
        s.batch.admit().expect("admit");
        t += 0.05;
    }
    let opened = lock(&opened).clone();
    assert!(!opened.is_empty());
    assert_eq!(turn_str(&job, "state_disk").as_deref(), Some("ready")); // it opened on the finished read
    assert!(opened[0] - 100.0 < 2.0);
}

#[test]
fn test_a_slot_wait_does_not_use_up_the_time_of_a_read_that_starts_late() {
    late_read("reading", "freeing");
}

#[test]
fn test_a_none_reply_wait_does_not_use_up_the_time_of_a_read_that_starts_late() {
    late_read("none", "protected");
}

#[test]
fn test_a_read_that_never_starts_still_ends_the_wait() {
    let (mut s, _job, opened) = waiting_backend(|_| StageReply::state("reading"));
    s.batch.free_contexts.push(40000);
    let mut t = 0.0;
    while lock(&opened).is_empty() && t < 500.0 {
        s.clock.set(t);
        s.batch.admit().expect("admit");
        t += 0.05;
    }
    let at = lock(&opened)[0];
    assert!(at <= 2.0 * STAGE_WAIT_SECONDS + 1.0 && at > STAGE_WAIT_SECONDS - 1.0, "{at}");
}

#[test]
fn test_a_long_read_waits_up_to_its_cold_prefill_time() {
    let tokens = 150000;
    let bound = tokens as f64 / STAGE_COLD_TOKENS_PER_S;
    assert!(bound > 2.0 * STAGE_WAIT_SECONDS && bound < STAGE_WAIT_CAP_SECONDS);
    for (done_at, opens_ready) in [(Some(bound - 5.0), true), (None, false)] {
        let clock_cell = Arc::new(Mutex::new(0.0f64));
        let c = clock_cell.clone();
        let (mut s, job, opened) = waiting_backend(move |_| {
            let ready = done_at.is_some_and(|d| *lock(&c) >= d);
            reply(if ready { "ready" } else { "reading" }, "-", tokens)
        });
        s.batch.free_contexts.push(200000);
        let mut t = 0.0;
        while lock(&opened).is_empty() && t < 500.0 {
            s.clock.set(t);
            *lock(&clock_cell) = t;
            s.batch.admit().expect("admit");
            t += 0.25;
        }
        let at = lock(&opened)[0];
        assert_eq!(turn_str(&job, "state_disk").as_deref() == Some("ready"), opens_ready);
        if opens_ready {
            assert!(at < bound);
        } else {
            assert!(bound < at && at <= bound + 1.0, "{at} {bound}");
        }
    }
}

// ---- the stop budget (test_stop_fits_the_service_stop_time)

const LONG_CHUNK_SECONDS: f64 = 5.0;
const LEDGER_SECONDS: f64 = 5.0;
const KILL_WAIT_SECONDS: f64 = 10.0;
const STOP_MARGIN_SECONDS: f64 = 15.0;

#[derive(Clone, Copy, Debug)]
struct StopTimes {
    flush: f64,
    grace: f64,
    input_wait: f64,
    drain: f64,
    join: f64,
    stop_unit: f64,
}

fn number_after(text: &str, prefix: &str) -> f64 {
    let at = text.find(prefix).unwrap_or_else(|| panic!("{prefix} not found")) + prefix.len();
    let digits: String = text[at..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().unwrap_or_else(|_| panic!("{prefix}: no number"))
}

/// stop_times: the stop times from the sources.
fn stop_times() -> StopTimes {
    let root = repo();
    let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
    let header = read("engine/serve/state_stop.h");
    let unit = read("deploy/user-systemd/crucible-server.service");
    let stop_line = unit.lines().find(|l| l.starts_with("TimeoutStopSec=")).expect("TimeoutStopSec");
    StopTimes {
        flush: number_after(&header, "kStateFlushSeconds = "),
        grace: number_after(&header, "kStateTermGrace = "),
        input_wait: number_after(&header, "kStateInputWait = "),
        drain: number_after(&read("engine/serve/handover_spill.h"), "kHandoverDrainSeconds = "),
        join: number_after(&read("rust/crucible-server/src/cli/sd_notify.rs"), "pub const STOP_JOIN_SECONDS: u64 = "),
        stop_unit: number_after(stop_line, "TimeoutStopSec="),
    }
}

/// stop_budget_faults: the rules of the stop budget that do not hold.
fn stop_budget_faults(chunk: f64, t: StopTimes) -> Vec<&'static str> {
    let command = t.drain + chunk;
    let wait = STATE_FLUSH_SECONDS;
    let rules = [
        ("the flush is longer than 60 s", t.flush <= 60.0),
        ("the flush ends after the server's kill", command + t.flush + LEDGER_SECONDS <= wait),
        ("the flush ends after the engine's own exit (server)", t.join + command + t.flush + LEDGER_SECONDS <= t.grace),
        ("the engine exits before the server's kill", t.grace >= t.join + wait),
        (
            "the server's stop ends after TimeoutStopSec",
            t.join + wait + KILL_WAIT_SECONDS <= t.stop_unit - STOP_MARGIN_SECONDS,
        ),
        ("the grace ends after TimeoutStopSec", t.grace <= t.stop_unit - STOP_MARGIN_SECONDS),
        ("the engine ends the input before the server's close", t.input_wait > t.join),
        (
            "the flush ends after the engine's own exit (no server)",
            t.input_wait + command + t.flush + LEDGER_SECONDS <= t.grace,
        ),
    ];
    rules.iter().filter(|(_, holds)| !holds).map(|(rule, _)| *rule).collect()
}

fn max_chunk_seconds(t: StopTimes) -> f64 {
    let mut chunk = 0.0;
    while chunk < 60.0 && stop_budget_faults(chunk + 1.0, t).is_empty() {
        chunk += 1.0;
    }
    chunk
}

// ---- the fake engine with FAKE_STATE_DISK

struct Disk {
    scratch: Scratch,
}

impl Disk {
    fn new() -> Disk {
        Disk { scratch: Scratch::new() }
    }

    fn start(&self, state_disk: &str, flush_delay: &str, ignore_term: &str, extra: &[(&str, &str)]) -> Started {
        let (disk, commands) = (self.scratch.file("disk.json"), self.scratch.file("commands.jsonl"));
        let mut env = vec![
            ("FAKE_STATE_DISK", state_disk),
            ("FAKE_DISK_FILE", disk.as_str()),
            ("FAKE_COMMAND_LOG", commands.as_str()),
            ("FAKE_FLUSH_DELAY", flush_delay),
            ("FAKE_SLOT_CONTEXTS", "40000,40000"),
            ("FAKE_IGNORE_TERM", ignore_term),
        ];
        env.extend_from_slice(extra);
        let mut options = fake_options(&env);
        options.context = 40000;
        options.streams = 2;
        options.conversation_cache_mib = 64;
        options.session_replay = true;
        options.output_timeout = 30.0;
        options.state_dir = Some(self.scratch.file("states"));
        start(options)
    }

    fn ops(&self) -> Vec<String> {
        self.scratch
            .read("commands.jsonl")
            .lines()
            .filter_map(|l| v(l).get("op").and_then(Value::as_str).map(String::from))
            .collect()
    }
}

fn request4() -> crate::request::Request {
    request(4)
}

fn run_job(b: &Started, ids: &[i64]) -> Arc<SchedJob> {
    let job = b.submit_job(ids, &request4(), &SubmitOptions::new()).expect("submit");
    loop {
        let event = job.events.get_timeout(10.0).expect("an event");
        assert_ne!(event.get("event").and_then(Value::as_str), Some("error"), "{event:?}");
        if event.get("event").and_then(Value::as_str) == Some("done") {
            return job;
        }
    }
}

fn tokens(job: &SchedJob) -> Vec<i64> {
    collect(job)
}

#[test]
fn test_restart_resumes_from_disk() {
    let disk = Disk::new();
    let ids: Vec<i64> = (1..STAGE_MIN_TOKENS + 100).collect();
    let first = disk.start("1", "0.4", "0", &[]);
    assert!(first.with_state(|s| s.state_disk));
    run_job(&first, &ids);
    let began = std::time::Instant::now();
    first.close().expect("close");
    // The server closed stdin and waited for the engine to write its states; it did not stop it with a signal.
    assert!(began.elapsed().as_secs_f64() >= 0.4);
    assert_eq!(first.link.poll(), Some(0));
    assert!(same(
        Some(&v(&disk.scratch.read("disk.json"))),
        &format!("[{}]", crucible_chat::pyjson::dumps(&crate::pyval::ints(&ids)))
    ));
    std::fs::remove_file(disk.scratch.0.join("commands.jsonl")).expect("unlink");
    let second = disk.start("1", "0", "0", &[]);
    let mut more = ids.clone();
    more.extend([7, 8, 9]);
    let job = run_job(&second, &more);
    assert_eq!(int_of(job.turn_get("opened_cached").as_ref()), Some(ids.len() as i64));
    let ops = disk.ops();
    let open = ops.iter().position(|o| o == "open").expect("open");
    assert_eq!(ops[..open], ["stage", "stage", "stage"]);
    assert_eq!(turn_str(&job, "state_disk").as_deref(), Some("ready"));
}

#[test]
fn test_short_prompts_skip_the_stage_command() {
    let disk = Disk::new();
    let b = disk.start("1", "0", "0", &[]);
    run_job(&b, &[1, 2, 3]);
    assert!(!disk.ops().contains(&"stage".to_string()));
}

#[test]
fn test_an_engine_without_the_tier_gets_no_stage_command() {
    let disk = Disk::new();
    let b = disk.start("0", "0", "0", &[]);
    assert!(!b.with_state(|s| s.state_disk));
    run_job(&b, &(1..STAGE_MIN_TOKENS + 10).collect::<Vec<_>>());
    assert!(!disk.ops().contains(&"stage".to_string()));
}

#[test]
fn test_a_refused_read_names_its_state_on_the_turn_line() {
    let disk = Disk::new();
    let ids: Vec<i64> = (1..STAGE_MIN_TOKENS + 100).collect();
    std::fs::write(
        disk.scratch.0.join("disk.json"),
        format!("[{}]", crucible_chat::pyjson::dumps(&crate::pyval::ints(&ids))),
    )
    .expect("write");
    let b = disk.start("1", "0", "0", &[]);
    let mut more = ids.clone();
    more.extend([7, 8, 9]);
    let job = run_job(&b, &more);
    assert_eq!(int_of(job.turn_get("stage_best_tokens").as_ref()), Some(ids.len() as i64));
    assert!(matches!(turn_str(&job, "stage_wait_cause").as_deref(), Some("none" | "reader")));
}

#[test]
fn test_stop_fits_the_service_stop_time() {
    let times = stop_times();
    for chunk in [1.0, LONG_CHUNK_SECONDS] {
        assert_eq!(stop_budget_faults(chunk, times), Vec::<&str>::new(), "chunk {chunk}");
    }
    let room = max_chunk_seconds(times);
    assert!(room >= LONG_CHUNK_SECONDS);
    assert!(stop_budget_faults(room, times).is_empty());
    assert!(!stop_budget_faults(room + 1.0, times).is_empty());
    assert!(!stop_budget_faults(LONG_CHUNK_SECONDS, StopTimes { join: times.input_wait, ..times }).is_empty());
    assert!(!stop_budget_faults(LONG_CHUNK_SECONDS, StopTimes { input_wait: times.join + 12.0, ..times }).is_empty());
    let disk = Disk::new();
    let b = disk.start("1", "30", "1", &[]);
    b.shared.config_mut().flush_seconds = 0.5;
    let began = std::time::Instant::now();
    b.close().expect("close");
    assert!(began.elapsed().as_secs_f64() < 5.0);
    assert_eq!(b.link.poll(), Some(-9));
}

#[test]
fn test_a_cancel_during_the_head_read_frees_admission_at_once() {
    let disk = Disk::new();
    let point: Vec<i64> = (1..STAGE_MIN_TOKENS + 100).collect();
    std::fs::write(
        disk.scratch.0.join("disk.json"),
        format!("[{}]", crucible_chat::pyjson::dumps(&crate::pyval::ints(&point))),
    )
    .expect("write");
    let mut head_ids = point.clone();
    head_ids.extend([7, 8, 9]);
    let mut new_ids = vec![11; 999];
    new_ids.push(12);
    let expected: Vec<Vec<i64>> = {
        let idle = disk.start("1", "0", "0", &[]);
        [&head_ids, &new_ids]
            .iter()
            .map(|ids| tokens(&idle.submit_job(ids, &request4(), &SubmitOptions::new()).expect("submit")))
            .collect()
    };
    let gate = disk.scratch.file("read-done");
    let busy = disk.start("1", "0", "0", &[("FAKE_READ_UNTIL_FILE", gate.as_str())]);
    lock(&busy.shared.admission).limit = head_ids.len() as i64 + 4 * new_ids.len() as i64;
    let head = busy.submit_job(&head_ids, &request4(), &SubmitOptions::new()).expect("submit");
    wait_for("the head waits for its read on a free slot", || {
        busy.with_state(|s| s.staging.get(&head.key()).and_then(|r| r.slot_from).is_some())
    });
    let behind: Vec<_> = (0..4)
        .map(|_| busy.submit_job(&vec![13; new_ids.len()], &request4(), &SubmitOptions::new()).expect("submit"))
        .collect();
    for job in &behind {
        job.cancel_job();
    }
    wait_for("the cancelled turns give back their tokens", || busy.pending_tokens() == head_ids.len() as i64);
    // The read still runs: the head has no slot yet, and only its own tokens are pending.
    assert_eq!(
        (busy.pending_tokens(), head.turn_get("request_id").is_none_or(|id| id.is_null())),
        (head_ids.len() as i64, true),
        "turn {:?}; ops {:?}",
        lock(&head.turn).iter().filter(|(k, _)| k.starts_with("state") || k.starts_with("stage")).collect::<Vec<_>>(),
        disk.ops()
    );
    let new = busy.submit_job(&new_ids, &request4(), &SubmitOptions::new()).expect("admitted, not 503");
    std::fs::write(&gate, "").expect("touch");
    assert_eq!(vec![tokens(&head), tokens(&new)], expected);
    assert_eq!(int_of(head.turn_get("opened_cached").as_ref()), Some(point.len() as i64));
}

#[test]
fn expired_remote_ticket_can_stage_a_disk_only_prefix_at_admission() {
    let mut s = scripted();
    s.batch.state_disk = true;
    let request = job(&format!(
        r#"{{"ids": {}, "cache_control":"refresh", "pd_ticket":"{}", "max_tokens":8}}"#,
        range_ids(STAGE_MIN_TOKENS),
        "b".repeat(64)
    ));
    let mut replies = ["reading", "ready"].into_iter();
    s.batch.stage_stub = Some(Box::new(move |payload, _, read, _| {
        assert!(read && payload.contains_key("pd_ticket"));
        reply(replies.next().unwrap(), "-", 8192)
    }));
    assert!(s.batch.staged(&request, 0.0, false, 0, true).unwrap());
    assert!(!s.batch.staged(&request, 0.0, true, 0, true).unwrap());
    assert!(s.batch.staged(&request, 0.0, true, 0, true).unwrap());
}

#[test]
fn kv_pool_with_state_dir_enables_shutdown_flush_window() {
    use super::backend::EngineConfig;
    use super::batch_backend::ReadyCheck;

    let mut check = ReadyCheck {
        streams: 2,
        expected_contexts: vec![4096, 4096],
        requested_layout: (2, 4096, 1024),
        requested_state_dir: Some("/tmp/kv-pool-states".into()),
        ..ReadyCheck::default()
    };
    let ready = crucible_chat::pyjson::loads(
        r#"{"event":"ready","protocol":"batch-v1","context":4096,"streams":2,"prefill_rows":128,"slot_contexts":[4096,4096],"state_disk":false,"kv_pool":true}"#,
    )
    .expect("ready json");

    let mut config = EngineConfig { context: 4096, ..EngineConfig::default() };
    check.validate(&mut config, &ready).expect("validate ready");
    assert!(!check.state_disk, "kv_pool must not enable legacy stage commands");
    assert!(config.kv_pool_op, "kv_pool_op must be enabled");
    assert_eq!(config.flush_seconds, STATE_FLUSH_SECONDS, "kv_pool + state_dir must get shutdown flush window");
}
