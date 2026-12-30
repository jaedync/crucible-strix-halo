//! Event orders of the scheduler that ended, stalled or slowed a live reply: a wait clock that outlived its wait, a kept
//! slot that a compiling continuation lost, a paused fork leader, a stop cause that a later error replaced, a disk
//! read clock that outlived its slot, and a pause in the pass that ended another reply.
use super::*;
use crate::sched::batch::{PausedJob, KEEP_SECONDS};
use crate::sched::constraint::{COMPILE_TIMEOUT, COMPILE_WAIT_SECONDS};
use crate::sched::job::JobParts;
use crate::sched::link::ENGINE_STOPPED;

pub(super) const PENDING: &str = "constraint_pending: the grammar is not compiled yet";
pub(super) const BUSY: &str = "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)";
pub(super) const POOL_BUSY: &str = "kv_pool_busy: no free page";

/// The answer of the engine to an open.
#[derive(Clone, Copy)]
pub(super) enum Answer {
    Opens,
    Refuses(&'static str),
}

pub(super) fn answer_open(command: &Value, answer: Answer) -> Vec<Value> {
    let id = int_of(command.get("request_id")).unwrap_or(0);
    let event = match answer {
        Answer::Opens => {
            format!(
                r#"{{"event":"opened","request_id":{id},"slot_generation":{id},"slot_context":128,"cached_tokens":0}}"#
            )
        }
        Answer::Refuses(error) => {
            format!(r#"{{"event":"error","request_id":{id},"recoverable":true,"error":"{error}"}}"#)
        }
    };
    vec![v(&event), batch_end("open")]
}

/// Give each open the same answer, and each other command its boundary.
pub(super) fn answer_opens(s: &Scripted, answer: Answer) {
    s.link.respond(move |command| match command.get("op").and_then(Value::as_str).unwrap_or("") {
        "open" => answer_open(command, answer),
        op => vec![batch_end(op)],
    });
}

pub(super) fn queue(s: &mut Scripted, job: &Arc<SchedJob>) {
    s.batch.stamp(job);
    s.batch.shared.add_pending(job.ids_len());
    s.batch.waiting.push_back(job.clone());
}

pub(super) fn events(job: &SchedJob) -> Vec<Value> {
    std::iter::from_fn(|| job.events.get_nowait()).collect()
}

fn error_of(event: &Value) -> Option<&str> {
    event.get("error").and_then(Value::as_str)
}

pub(super) fn paused_job(job: &Arc<SchedJob>, prompt: i64, tokens: &[i64]) -> PausedJob {
    PausedJob {
        job: job.clone(),
        original_prompt_len: prompt,
        original_max_tokens: job.max_tokens(),
        generated_tokens: tokens.to_vec(),
        paused_at: 0.0,
        paused_count: 1,
        turn: None,
        tally: None,
        paused_epoch: 0,
        original_request_id: 4,
        paused_generation: 4,
        paused_since: None,
    }
}

fn step(s: &mut Scripted, id: u64, answer: Vec<Value>) {
    s.link.respond(move |_| answer.iter().cloned().chain([batch_end("step")]).collect());
    let ids = Value::List(vec![Value::Int(id as i64)]);
    s.batch.command(crate::dict! {"op" => "step", "request_ids" => ids}, None).expect("step");
}

/// The first compile wait ends with the open. A later one, after a pause, has its own 120 seconds.
#[test]
fn a_resume_waits_for_its_grammar_after_a_long_decode() {
    for decode_seconds in [60.0, 130.0, 10_000.0] {
        let mut s = scripted();
        s.clock.set(0.0);
        s.batch.free_contexts = vec![128];
        let j = job(r#"{"ids": [1, 2, 3], "max_tokens": 6}"#);
        queue(&mut s, &j);
        answer_opens(&s, Answer::Refuses(PENDING));
        assert!(s.batch.admit().unwrap());
        assert!(s.batch.compile_waits.contains_key(&j.key()));
        s.clock.advance(0.05);
        answer_opens(&s, Answer::Opens);
        assert!(s.batch.admit().unwrap());
        assert!(s.batch.compile_waits.is_empty(), "the open ended the wait");
        let id = *s.batch.active.keys().next().expect("an open request");
        s.batch.active.get_mut(&id).unwrap().ready = true;
        step(&mut s, id, vec![token(id, id, 50)]);
        s.clock.advance(decode_seconds);
        let pause = format!(r#"{{"event":"paused","request_id":{id},"slot_generation":{id},"reason":"kv_pool_lifo"}}"#);
        step(&mut s, id, vec![v(&pause)]);
        answer_opens(&s, Answer::Refuses(PENDING));
        s.batch.admit().unwrap();
        assert_eq!(s.batch.paused.len(), 1, "after {decode_seconds} s of decode");
        assert!(events(&j).iter().all(|event| error_of(event).is_none()), "after {decode_seconds} s of decode");
        // The grammar compiles, and the reply goes on.
        s.clock.advance(0.05);
        answer_opens(&s, Answer::Opens);
        s.batch.admit().unwrap();
        assert!(s.batch.running(&j));
    }
}

/// A full pool ends the compile wait too: the engine checks the grammar before the pool.
#[test]
fn a_pool_wait_ends_the_compile_wait() {
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.free_contexts = vec![128];
    let j = job(r#"{"ids": [1, 2, 3], "max_tokens": 6}"#);
    queue(&mut s, &j);
    answer_opens(&s, Answer::Refuses(PENDING));
    s.batch.admit().unwrap();
    s.clock.advance(0.05);
    answer_opens(&s, Answer::Refuses(POOL_BUSY));
    s.batch.admit().unwrap();
    assert!(s.batch.compile_waits.is_empty());
    s.clock.advance(COMPILE_WAIT_SECONDS + 10.0);
    answer_opens(&s, Answer::Refuses(PENDING));
    s.batch.admit().unwrap();
    assert_eq!(s.batch.waiting.len(), 1);
    assert!(events(&j).is_empty());
}

/// A full compile queue refuses a new request with 503, but a reply that already started waits for its place.
#[test]
fn a_started_reply_waits_for_a_full_compile_queue() {
    let ids = r#"{"ids": [1, 2, 3], "max_tokens": 8"#;
    for case in ["resume", "after", "constraint_from", "new"] {
        let mut s = scripted();
        s.clock.set(0.0);
        s.batch.free_contexts = vec![128];
        let first = job(r#"{"ids": [1], "max_tokens": 8}"#);
        let j = match case {
            "after" => {
                let mut parts = JobParts::new(d(&format!("{ids}}}")), 0.0);
                parts.after = Some(first.clone());
                SchedJob::from_parts(parts)
            }
            "constraint_from" => job(&format!(r#"{ids}, "constraint_from": 2}}"#)),
            _ => job(&format!("{ids}}}")),
        };
        if case == "resume" {
            s.batch.paused.push_back(paused_job(&j, 3, &[80, 81]));
        } else {
            queue(&mut s, &j);
        }
        answer_opens(&s, Answer::Refuses(BUSY));
        s.batch.admit().unwrap();
        assert_eq!(s.batch.free_contexts, [128], "{case}");
        let sent = events(&j);
        let logged = s.sink.lines().iter().any(|line| line.contains("constraint_busy"));
        if case == "new" {
            assert_eq!(int_of(sent[0].get("status")), Some(503));
            assert!(logged && s.batch.waiting.is_empty());
            continue;
        }
        assert!(sent.is_empty(), "{case}: {sent:?}");
        assert!(!logged, "{case}: each poll would write a line");
        assert_eq!(s.batch.paused.len() + s.batch.waiting.len(), 1, "{case}");
        // The wait has the limit of a compile.
        let opens = s.link.ops().len();
        s.batch.admit().unwrap();
        assert_eq!(s.link.ops().len(), opens, "{case}: the next open waits for its time");
        s.clock.advance(COMPILE_WAIT_SECONDS + 1.0);
        s.batch.admit().unwrap();
        assert_eq!(events(&j).iter().filter_map(error_of).collect::<Vec<_>>(), [COMPILE_TIMEOUT], "{case}");
        assert_eq!((s.batch.free_contexts.as_slice(), s.batch.compile_waits.len()), (&[128][..], 0), "{case}");
    }
}

/// The choices of n > 1 are one reply. When the leader sent a token, a sibling that opens as an ordinary request waits for
/// a full compile queue too: its 503 would end the choice that the client reads.
#[test]
fn a_sibling_of_a_started_choice_waits_for_a_full_compile_queue() {
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.free_contexts = vec![128];
    let request = r#"{"ids": [1, 2, 3], "max_tokens": 8, "cache_control": "auto"}"#;
    let leader = job(request);
    s.batch.stamp(&leader);
    let mut entry = live(leader.clone());
    (entry.generation, entry.slot_context, entry.ready, entry.count, entry.stepped) = (1, 128, true, 2, true);
    s.batch.active.insert(1, entry);
    s.batch.next_id = 5;
    let mut parts = JobParts::new(d(request), 0.0);
    parts.fork_of = Some(Arc::downgrade(&leader));
    let sibling = SchedJob::from_parts(parts);
    s.batch.siblings.push_back(sibling.clone());
    assert!(s.batch.fork_siblings().unwrap());
    assert_eq!(s.batch.waiting.len(), 1, "the leader decodes, so the sibling is an ordinary request");

    answer_opens(&s, Answer::Refuses(BUSY));
    s.batch.admit().unwrap();
    let sent = events(&sibling);
    assert!(sent.is_empty(), "the reply has output: {sent:?}");
    assert_eq!((s.batch.waiting.len(), s.batch.free_contexts.as_slice()), (1, &[128][..]));
    assert!(!s.sink.lines().iter().any(|line| line.contains("constraint_busy")), "each poll would write a line");

    s.clock.advance(0.05);
    answer_opens(&s, Answer::Opens);
    s.batch.admit().unwrap();
    assert!(s.batch.running(&sibling) && s.batch.compile_waits.is_empty());
}

/// A closed first job, its queued continuation, a decoding peer, and (blocked) a paused job that waits for pages.
fn compiling_continuation(blocked: bool) -> (Scripted, Arc<SchedJob>) {
    let mut s = scripted();
    s.clock.set(1.0);
    s.batch.next_id = 10;
    let decoding = |job: &Arc<SchedJob>| {
        let mut entry = live(job.clone());
        entry.generation = 1;
        entry.slot_context = 128;
        entry.ready = true;
        entry
    };
    s.batch.active.insert(1, decoding(&job(r#"{"ids": [4, 5], "max_tokens": 50}"#)));
    let first = job(r#"{"ids": [1, 2, 3], "max_tokens": 20}"#);
    s.batch.active.insert(2, decoding(&first));
    if blocked {
        s.batch.kv_pool_blocked = true;
        s.batch.free_contexts.push(128);
        s.batch.paused.push_back(paused_job(&job(r#"{"ids": [9, 9], "max_tokens": 20}"#), 2, &[50]));
    }
    let mut parts = JobParts::new(d(r#"{"ids": [1, 2, 3, 6, 7], "max_tokens": 10}"#), 0.0);
    parts.after = Some(first.clone());
    let follow = SchedJob::from_parts(parts);
    first.set_successor(&follow);
    first.cancel_job();
    queue(&mut s, &follow);
    answer_opens(&s, Answer::Refuses(PENDING));
    assert!(s.batch.cancelled().unwrap());
    assert_eq!(s.batch.kept.len(), 1);
    (s, follow)
}

fn opens(s: &Scripted) -> usize {
    s.link.ops().iter().filter(|op| *op == "open").count()
}

/// The slot of the first job stays with a continuation whose grammar compiles, also when the pool is full.
#[test]
fn a_compiling_continuation_keeps_its_slot() {
    for blocked in [true, false] {
        let (mut s, follow) = compiling_continuation(blocked);
        let free = s.batch.free_contexts.clone();
        s.batch.admit().unwrap();
        assert_eq!((opens(&s), s.batch.kept.len()), (1, 1), "blocked={blocked}");
        assert_eq!(s.batch.free_contexts, free, "blocked={blocked}: no other job can take the slot");
        s.batch.admit().unwrap();
        assert_eq!(opens(&s), 1, "blocked={blocked}: the next open waits for its time");
        // Each answer starts the keep time again, so a compile longer than KEEP_SECONDS does not lose the slot.
        for _ in 0..100 {
            s.clock.advance(0.1);
            s.batch.admit().unwrap();
            assert_eq!(s.batch.kept.len(), 1, "blocked={blocked}");
        }
        assert_eq!(opens(&s), 101, "blocked={blocked}");
        answer_opens(&s, Answer::Opens);
        s.clock.advance(0.1);
        s.batch.admit().unwrap();
        assert!(s.batch.running(&follow), "blocked={blocked}");
        assert!(s.batch.kept.is_empty() && s.batch.compile_waits.is_empty());
        assert_eq!(s.batch.free_contexts, free, "blocked={blocked}");
        assert_eq!(s.batch.shared.pending_tokens(), 0, "blocked={blocked}");
    }
}

/// One command of a peer can take longer than KEEP_SECONDS. The slot then stays too, until the limit of the compile.
#[test]
fn a_long_command_does_not_take_the_slot_of_a_compiling_continuation() {
    const STEP: f64 = 5.0;
    const { assert!(STEP > KEEP_SECONDS) };
    for blocked in [true, false] {
        let (mut s, follow) = compiling_continuation(blocked);
        let mut free = s.batch.free_contexts.clone();
        s.batch.admit().unwrap();
        for n in 1..=(COMPILE_WAIT_SECONDS / STEP) as usize {
            s.clock.advance(STEP);
            s.batch.admit().unwrap();
            assert_eq!((opens(&s), s.batch.kept.len()), (n + 1, 1), "blocked={blocked}: open {n}");
            assert_eq!(s.batch.free_contexts, free, "blocked={blocked}");
        }
        assert!(events(&follow).is_empty(), "blocked={blocked}");
        s.clock.advance(STEP);
        s.batch.admit().unwrap();
        assert_eq!(events(&follow).iter().filter_map(error_of).collect::<Vec<_>>(), [COMPILE_TIMEOUT]);
        free.push(128);
        assert!(s.batch.kept.is_empty() && !s.batch.kv_pool_blocked, "blocked={blocked}");
        assert_eq!(s.batch.free_contexts, free, "blocked={blocked}");
    }
}

/// The client can leave while the engine answers the open. No slot stays reserved for it.
#[test]
fn a_continuation_that_leaves_during_its_open_keeps_no_slot() {
    let (mut s, follow) = compiling_continuation(true);
    let (epoch, leaves) = (s.batch.completion_epoch, follow.clone());
    s.link.respond(move |command| {
        leaves.cancel_job();
        answer_open(command, Answer::Refuses(PENDING))
    });
    s.batch.admit().unwrap();
    assert_eq!((opens(&s), s.batch.kept.len()), (1, 0));
    assert_eq!(s.batch.free_contexts, [128, 128]);
    assert!(!s.batch.kv_pool_blocked && s.batch.completion_epoch > epoch, "the other jobs can open");
    // The same pass takes the job out of the queue.
    assert!(s.batch.waiting.is_empty() && s.batch.compile_waits.is_empty());
    assert_eq!(s.batch.shared.pending_tokens(), 0);
}

/// A continuation that ends during its compile gives the slot back one time.
#[test]
fn a_compiling_continuation_that_ends_frees_its_slot() {
    for timeout in [true, false] {
        let (mut s, follow) = compiling_continuation(true);
        s.batch.admit().unwrap();
        if timeout {
            for _ in 0..=(COMPILE_WAIT_SECONDS as usize) {
                s.clock.advance(1.0);
                s.batch.admit().unwrap();
            }
            assert_eq!(events(&follow).iter().filter_map(error_of).collect::<Vec<_>>(), [COMPILE_TIMEOUT]);
        } else {
            follow.cancel_job();
            s.batch.admit().unwrap();
        }
        assert!(s.batch.kept.is_empty() && !s.batch.waiting.iter().any(|j| Arc::ptr_eq(j, &follow)));
        assert_eq!(s.batch.free_contexts, [128, 128], "timeout={timeout}");
        assert_eq!(s.batch.shared.pending_tokens(), 0, "timeout={timeout}");
        assert!(!s.batch.kv_pool_blocked, "timeout={timeout}: the end of a reply opens the queue");
    }
}

/// A leader that pauses before its first token is still to come: the siblings wait, and they fork its new lease.
#[test]
fn siblings_wait_for_a_leader_that_pauses_in_its_prompt() {
    let mut s = scripted();
    s.batch.shared.config_mut().fork_op = true;
    s.batch.free_contexts = vec![128];
    let request = r#"{"ids": [1, 2, 3], "max_tokens": 16, "cache_control": "auto"}"#;
    let leader = job(request);
    s.batch.stamp(&leader);
    let mut entry = live(leader.clone());
    entry.generation = 1;
    entry.slot_context = 128;
    s.batch.active.insert(1, entry);
    s.batch.next_id = 5;
    let mut parts = JobParts::new(d(request), 0.0);
    parts.fork_of = Some(Arc::downgrade(&leader));
    let sibling = SchedJob::from_parts(parts);
    s.batch.stamp(&sibling);
    s.batch.siblings.push_back(sibling.clone());
    let pause = r#"{"event":"paused","request_id":1,"slot_generation":1,"reason":"kv_pool_lifo"}"#;
    s.link.respond(move |_| vec![v(pause), batch_end("prefill")]);
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 1i64}, Some(3)).expect("prefill");
    assert_eq!(s.batch.paused.len(), 1);
    assert!(!s.batch.fork_siblings().unwrap());
    assert_eq!((s.batch.siblings.len(), s.batch.waiting.len()), (1, 0), "the sibling waits for the leader");

    let sent = Arc::new(Mutex::new(vec![]));
    let log = sent.clone();
    s.link.respond(move |command| {
        log.lock().unwrap().push((int_of(command.get("fork_children")), int_of(command.get("fork_from"))));
        answer_open(command, Answer::Opens)
    });
    s.batch.admit().unwrap();
    let id = *s.batch.active.keys().next().expect("the resumed leader");
    assert_eq!(*sent.lock().unwrap(), [(Some(1), None)], "the engine keeps the prompt output for the sibling");
    assert!(!s.batch.fork_siblings().unwrap());
    let lead = s.batch.active.get_mut(&id).unwrap();
    (lead.ready, lead.count) = (true, 1);
    assert!(s.batch.fork_siblings().unwrap());
    assert_eq!(sent.lock().unwrap()[1], (None, Some(id as i64)));
    assert!(s.batch.running(&sibling));
}

/// A leader that pauses after a token cannot be copied: its siblings are ordinary requests on the cached prefix.
#[test]
fn siblings_of_a_leader_that_paused_in_its_answer_open_as_usual() {
    let mut s = scripted();
    s.batch.shared.config_mut().fork_op = true;
    let request = r#"{"ids": [1, 2, 3], "max_tokens": 16, "cache_control": "auto"}"#;
    let leader = job(request);
    s.batch.paused.push_back(paused_job(&leader, 3, &[50]));
    let mut parts = JobParts::new(d(request), 0.0);
    parts.fork_of = Some(Arc::downgrade(&leader));
    s.batch.siblings.push_back(SchedJob::from_parts(parts));
    assert!(s.batch.fork_siblings().unwrap());
    assert_eq!((s.batch.siblings.len(), s.batch.waiting.len()), (0, 1));
}

/// The engine keeps the prompt output of a leader until its first decode row. After it, a sibling is an ordinary request.
#[test]
fn siblings_fork_only_a_leader_at_the_end_of_its_prompt() {
    let request = r#"{"ids": [1, 2, 3], "max_tokens": 16, "cache_control": "auto"}"#;
    for (case, count, already, stepped, held) in [
        ("fresh", 1, 0, false, None),
        ("stepped", 1, 0, true, None),
        ("second token", 2, 0, false, None),
        ("resumed", 1, 1, false, None),
        ("held", 1, 0, false, Some(0.0)),
    ] {
        let mut s = scripted();
        s.batch.shared.config_mut().fork_op = true;
        s.batch.free_contexts = vec![128];
        s.batch.next_id = 5;
        answer_opens(&s, Answer::Opens);
        let leader = job(request);
        let mut entry = live(leader.clone());
        (entry.ready, entry.count, entry.already_emitted) = (true, count, already);
        (entry.stepped, entry.held) = (stepped, held);
        s.batch.active.insert(1, entry);
        let mut parts = JobParts::new(d(request), 0.0);
        parts.fork_of = Some(Arc::downgrade(&leader));
        let sibling = SchedJob::from_parts(parts);
        s.batch.siblings.push_back(sibling.clone());
        assert!(s.batch.fork_siblings().unwrap(), "{case}");
        assert_eq!(s.batch.running(&sibling), case == "fresh", "{case}");
        assert_eq!(s.batch.waiting.len(), usize::from(case != "fresh"), "{case}");
    }
}

/// The client and the health state name the exit of the engine, not the error that it caused in the worker.
#[test]
fn a_killed_engine_keeps_its_stop_cause() {
    let b = start(fake_options(&[("FAKE_DELAY", ".002")]));
    let j = b.submit_job(&[7], &super::super::testkit::request(100), &SubmitOptions::new()).expect("submit");
    j.events.get_timeout(5.0).expect("a token");
    let pid = b.with_state(|s| s.link.pid()).expect("pid");
    // SAFETY: the child of this test.
    unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) };
    let error = loop {
        let event = j.events.get_timeout(5.0).expect("an end");
        if let Some(error) = error_of(&event) {
            break error.to_string();
        }
    };
    assert_eq!(error, ENGINE_STOPPED);
    assert_eq!(b.fatal_text().as_deref(), Some(ENGINE_STOPPED));
}

/// A job with a slot and a running read, then (lost) an earlier job takes the slot, then the slot is free again at 67 s.
/// The read ends at 5 s. With restarts, the engine drops it and reads it again at 60 s.
fn read_after_a_lost_slot(restarts: bool) -> (Option<f64>, usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut s = scripted();
    s.batch.state_disk = true;
    s.batch.free_contexts = vec![40000];
    let clock = s.clock.clone();
    s.batch.stage_stub = Some(Box::new(move |_, _, _, _| {
        use crate::sched::clock::Clock;
        let ready = restarts && (5.0..60.0).contains(&clock.monotonic());
        StageReply::state(if ready { "ready" } else { "reading" })
    }));
    let opened = Arc::new(AtomicUsize::new(0));
    let count = opened.clone();
    s.batch.open_stub = Some(Box::new(move |_, _| {
        count.fetch_add(1, Ordering::SeqCst);
        true
    }));
    let j = job(&format!(r#"{{"ids": {}, "cache_control": "auto", "max_tokens": 8}}"#, range_ids(STAGE_MIN_TOKENS)));
    queue(&mut s, &j);
    s.clock.set(0.0);
    assert!(!s.batch.admit().unwrap());
    assert_eq!(s.batch.staging[&j.key()].slot_from, Some(0.0));
    s.batch.free_contexts.clear();
    for t in 1..67 {
        s.clock.set(f64::from(t));
        s.batch.admit().unwrap();
    }
    let without_slot = s.batch.staging[&j.key()].slot_from;
    s.batch.free_contexts.push(40000);
    s.clock.set(67.0);
    s.batch.admit().unwrap();
    (without_slot, opened.load(Ordering::SeqCst))
}

/// The wait of a read on a free slot starts when the job gets the slot, not at an earlier slot that it lost.
#[test]
fn a_disk_read_wait_starts_again_with_a_new_slot() {
    for restarts in [true, false] {
        assert_eq!(read_after_a_lost_slot(restarts), (None, 0), "restarts={restarts}");
    }
}

/// The engine can drop a ready read and start it again while the job has a slot. The new read has its own wait.
#[test]
fn a_restarted_disk_read_has_its_own_wait() {
    let mut s = scripted();
    s.batch.state_disk = true;
    let j = job(&format!(r#"{{"ids": {}, "cache_control": "auto", "max_tokens": 8}}"#, range_ids(STAGE_MIN_TOKENS)));
    let states = Arc::new(Mutex::new("reading"));
    let state = states.clone();
    s.batch.stage_stub = Some(Box::new(move |_, _, _, _| StageReply::state(*state.lock().unwrap())));
    s.clock.set(0.0);
    assert!(!s.batch.staged(&j, 0.0, true, 0, true).unwrap());
    s.clock.set(1.0);
    *states.lock().unwrap() = "ready";
    assert!(s.batch.staged(&j, 0.0, true, 0, true).unwrap());
    s.clock.set(100.0);
    *states.lock().unwrap() = "reading";
    assert!(!s.batch.staged(&j, 0.0, true, 0, true).unwrap(), "the old wait does not end the new read");
    assert_eq!(s.batch.staging[&j.key()].slot_from, Some(100.0));
}

/// The engine publishes the ends of a pass before it takes pages for the other rows. So an end in the pass of a pause gave
/// its pages already, and the paused job waits for a later end.
#[test]
fn an_end_in_the_pass_of_a_pause_does_not_resume_the_paused_job() {
    let mut s = scripted();
    for id in 1..=3u64 {
        let max_tokens = if id == 1 { 1 } else { 8 };
        let mut entry = live(job(&format!(r#"{{"ids": [1, 2, 3], "max_tokens": {max_tokens}}}"#)));
        (entry.generation, entry.slot_context, entry.ready) = (id, 128, true);
        s.batch.active.insert(id, entry);
    }
    s.batch.next_id = 4;
    s.batch.free_contexts.clear();
    let done = |id: u64, count: u64| {
        v(&format!(
            r#"{{"event":"done","request_id":{id},"slot_generation":{id},"finish_reason":"length","prompt_tokens":3,"completion_tokens":{count}}}"#
        ))
    };
    let paused = v(r#"{"event":"paused","request_id":3,"slot_generation":3,"reason":"kv_pool_lifo"}"#);
    let answer = vec![token(1, 1, 50), done(1, 1), token(2, 2, 50), paused, batch_end("step")];
    s.link.respond(move |_| answer.clone());
    let ids = Value::List((1..=3).map(Value::Int).collect());
    s.batch.command(crate::dict! {"op" => "step", "request_ids" => ids}, None).expect("step");

    answer_opens(&s, Answer::Opens);
    s.batch.admit().expect("admit");
    let paused_requests = s.batch.paused.len();
    assert_eq!((paused_requests, s.batch.active.len()), (1, 1), "request 2 still holds the pages that request 3 needs");

    s.batch.release(2).expect("release");
    s.batch.active.insert(9, live(job(r#"{"ids": [1], "max_tokens": 4}"#)));
    s.batch.free_contexts = vec![128];
    s.batch.admit().expect("admit");
    assert!(s.batch.paused.is_empty(), "a later end lets it resume");
}

/// The end of a short request in the pass of a pause frees a short slot, but no pages. A new short request must not open
/// into the full pool, in front of the paused one.
#[test]
fn an_end_in_the_pass_of_a_pause_does_not_open_a_new_request() {
    let mut s = scripted();
    for (id, tokens, max_tokens, slot) in [(1, 3, 1, 32), (2, 3, 8, 128), (3, 64, 8, 128)] {
        let mut entry = live(job(&format!(r#"{{"ids": {:?}, "max_tokens": {max_tokens}}}"#, vec![1; tokens])));
        (entry.generation, entry.slot_context, entry.ready) = (id, slot, true);
        s.batch.active.insert(id, entry);
    }
    s.batch.next_id = 4;
    s.batch.free_contexts.clear();
    let short = job(&format!(r#"{{"ids": {:?}, "max_tokens": 8}}"#, vec![1; 10]));
    queue(&mut s, &short);
    let done = v(
        r#"{"event":"done","request_id":1,"slot_generation":1,"finish_reason":"length","prompt_tokens":3,"completion_tokens":1}"#,
    );
    let paused = v(r#"{"event":"paused","request_id":3,"slot_generation":3,"reason":"kv_pool_lifo"}"#);
    let answer = vec![token(1, 1, 50), done, token(2, 2, 50), paused, batch_end("step")];
    s.link.respond(move |_| answer.clone());
    let ids = Value::List((1..=3).map(Value::Int).collect());
    s.batch.command(crate::dict! {"op" => "step", "request_ids" => ids}, None).expect("step");
    assert_eq!(s.batch.slot_for(&short), Some(32), "a short slot is free");

    answer_opens(&s, Answer::Refuses(POOL_BUSY));
    let opened = s.batch.admit().expect("admit");
    assert!(!opened && !s.link.ops().contains(&"open".to_string()), "the pool is full until request 2 ends");
    assert!(s.batch.kv_pool_blocked && s.batch.waiting.len() == 1 && s.batch.paused.len() == 1);

    s.batch.release(2).expect("release");
    answer_opens(&s, Answer::Opens);
    s.batch.admit().expect("admit");
    assert_eq!((s.batch.paused.len(), s.batch.waiting.len()), (0, 1), "the paused request goes first");
}

fn held_first_and_follow(s: &mut Scripted) -> (Arc<SchedJob>, Arc<SchedJob>) {
    let first_fields = crate::dict! {"ids" => crate::pyval::ints(&[1, 2]), "max_tokens" => 6_i64};
    let (first_payload, _) = crate::sched::payload::Payload::prepare(first_fields, &[1, 2]);
    let first = SchedJob::with_prompt(JobParts::new(first_payload.fields, 0.0), first_payload.prompt);
    first.set_held(true);
    let mut entry = live(first.clone());
    (entry.generation, entry.slot_context, entry.ready, entry.count, entry.held) = (1, 128, true, 2, Some(0.0));
    entry.generated_tokens = vec![10, 11];
    s.batch.active.insert(1, entry);
    s.batch.next_id = 5;

    let follow_ids = &[1, 2, 10, 11, 99];
    let follow_fields = crate::dict! {"ids" => crate::pyval::ints(follow_ids), "max_tokens" => 4_i64};
    let (follow_payload, _) = crate::sched::payload::Payload::prepare(follow_fields, follow_ids);
    let mut parts = JobParts::new(follow_payload.fields, 0.0);
    parts.after = Some(first.clone());
    let follow = SchedJob::with_prompt(parts, follow_payload.prompt);
    (first, follow)
}

/// F6: a refused append falls back to the waiting queue even when pending tokens exceed the admission limit.
#[test]
fn a_refused_append_continuation_passes_the_admission_limit() {
    use crate::sched::append::enqueue_append;
    use crate::sched::batch_backend::batch_submit;

    let mut s = scripted();
    lock(&s.batch.shared.admission).limit = 10;
    s.batch.free_contexts.clear();
    let peer = job(r#"{"ids": [20, 21, 22, 23, 24, 25], "max_tokens": 4}"#);
    queue(&mut s, &peer);
    assert_eq!(s.batch.shared.pending_tokens(), 6);

    let (first, follow) = held_first_and_follow(&mut s);
    enqueue_append(&s.batch.shared, &follow).expect("append queued");
    s.link.respond(|cmd| {
        if cmd.get("op").and_then(Value::as_str) == Some("append") {
            vec![
                v(r#"{"event":"error","request_id":1,"recoverable":true,"error":"constraint_pending: compiling"}"#),
                batch_end("append"),
            ]
        } else {
            vec![batch_end(cmd.get("op").and_then(Value::as_str).unwrap_or(""))]
        }
    });

    assert!(s.batch.serve_held().unwrap());
    assert!(events(&follow).is_empty(), "refused append must not send 503 after the thought");
    assert!(first.is_cancelled());
    assert!(!follow.is_cancelled());
    assert_eq!(s.batch.waiting.len(), 2);
    assert_eq!(s.batch.shared.pending_tokens(), 11, "continuation tokens count toward pending");

    // Ordinary new requests stay blocked while pending exceeds the limit.
    let err = batch_submit(&s.batch.shared, &[30], &request(4), &SubmitOptions::new())
        .err()
        .expect("ordinary request over limit must be refused");
    assert!(matches!(err, SchedError::Api(ref e) if e.status == 503));
    assert_eq!(s.batch.shared.pending_tokens(), 11);

    // The closed slot is kept for the continuation; once it opens, its pending tokens release.
    answer_boundaries(&s);
    assert!(s.batch.cancelled().unwrap());
    assert_eq!(s.batch.kept.len(), 1);
    answer_opens(&s, Answer::Opens);
    assert!(s.batch.admit().unwrap());
    assert!(s.batch.running(&follow));
    assert_eq!(s.batch.shared.pending_tokens(), 6);
    assert!(batch_submit(&s.batch.shared, &[30, 31, 32, 33], &request(4), &SubmitOptions::new()).is_ok());
    assert_eq!(s.batch.shared.pending_tokens(), 10);
}

/// F6: batch_continue on an unheld slot passes the pending-token admission limit while blocking ordinary new requests.
#[test]
fn an_unheld_continuation_passes_the_admission_limit() {
    use crate::sched::batch_backend::{batch_continue, batch_submit};

    let s = scripted();
    let shared = &s.batch.shared;
    lock(&shared.admission).limit = 10;
    let _peer = batch_submit(shared, &[20, 21, 22, 23, 24, 25], &request(4), &SubmitOptions::new()).unwrap();
    assert_eq!(shared.pending_tokens(), 6);

    let first = job(r#"{"ids": [1, 2], "max_tokens": 6}"#);
    assert!(!first.is_held());
    let follow = batch_continue(shared, &first, &[1, 2, 10, 11, 99], &request(4), &SubmitOptions::new())
        .expect("continuation of an accepted request passes the pending-token limit");
    assert!(first.is_cancelled());
    assert!(!follow.is_cancelled());
    assert_eq!(shared.pending_tokens(), 11);

    // Ordinary new requests remain blocked by the limit while the continuation is queued.
    let err = batch_submit(shared, &[30], &request(4), &SubmitOptions::new())
        .err()
        .expect("ordinary request over limit must be refused");
    assert!(matches!(err, SchedError::Api(ref e) if e.status == 503));
    assert_eq!(shared.pending_tokens(), 11);

    // A continuation that fails validation releases its reservation cleanly without altering pending.
    let bad = batch_continue(shared, &follow, &[], &request(4), &SubmitOptions::new());
    assert!(bad.is_err());
    assert_eq!(shared.pending_tokens(), 11);
}

/// F6 reservationExact: an over-limit continuation releases its exact pending tokens on open, cancel, and error.
#[test]
fn a_continuation_releases_its_over_limit_reservation_on_every_exit() {
    use crate::sched::batch_backend::{batch_continue, batch_submit};

    for exit in ["open", "cancel", "error"] {
        let mut s = scripted();
        s.clock.set(0.0);
        s.batch.free_contexts = vec![128];
        lock(&s.batch.shared.admission).limit = 10;
        let peer = job(r#"{"ids": [20, 21, 22, 23, 24, 25], "max_tokens": 4}"#);
        queue(&mut s, &peer);
        let first = job(r#"{"ids": [1, 2], "max_tokens": 6}"#);
        let follow = batch_continue(&s.batch.shared, &first, &[1, 2, 10, 11, 99], &request(4), &SubmitOptions::new())
            .expect("continuation accepted over limit");
        assert_eq!(s.batch.shared.pending_tokens(), 11, "{exit}");

        // Move peer out of the way so only follow is tested on the single slot, keeping its 6 pending tokens accounted.
        peer.cancel_job();
        s.batch.admit().unwrap(); // drains follow into waiting, sweeps peer (-6 -> 5)
        assert_eq!(s.batch.shared.pending_tokens(), 5, "{exit}");
        // Refill pending to 11 with a blocked peer that does not fit the 128-token slot.
        let large_peer = job(r#"{"ids": [1, 2, 3, 4, 5, 6], "max_tokens": 200}"#);
        queue(&mut s, &large_peer);
        assert_eq!(s.batch.shared.pending_tokens(), 11, "{exit}");
        assert!(batch_submit(&s.batch.shared, &[9], &request(4), &SubmitOptions::new()).is_err(), "{exit}");

        match exit {
            "open" => {
                answer_opens(&s, Answer::Opens);
                assert!(s.batch.admit().unwrap());
                assert!(s.batch.running(&follow));
            }
            "cancel" => {
                follow.cancel_job();
                assert!(s.batch.admit().unwrap());
                assert!(s.batch.waiting.iter().all(|j| !Arc::ptr_eq(j, &follow)));
            }
            "error" => {
                answer_opens(&s, Answer::Refuses(PENDING));
                assert!(s.batch.admit().unwrap());
                assert_eq!(s.batch.shared.pending_tokens(), 11, "requeued continuation keeps its reservation");
                s.clock.advance(COMPILE_WAIT_SECONDS + 1.0);
                assert!(s.batch.admit().unwrap());
                assert_eq!(events(&follow).iter().filter_map(error_of).collect::<Vec<_>>(), [COMPILE_TIMEOUT]);
            }
            _ => unreachable!(),
        }
        assert_eq!(s.batch.shared.pending_tokens(), 6, "{exit}: exact refund");
        assert!(
            batch_submit(&s.batch.shared, &[30, 31, 32, 33], &request(4), &SubmitOptions::new()).is_ok(),
            "{exit}: ordinary request fits again"
        );
        assert_eq!(s.batch.shared.pending_tokens(), 10, "{exit}");
    }
}

#[test]
fn dflash_reserves_the_protocol_span_even_with_a_smaller_verify_grid() {
    use crate::sched::batch_backend::{plan, BatchOptions};
    use crate::sched::scheduler::{interleave_passes, MODEL_LAYERS};
    for span in 8..=16 {
        let mut s = scripted();
        s.batch.spec_span = span;
        s.batch.shared.config_mut().has_dflash = true;
        for depth in [0, 3, 7, 8, 12, 15, 16] {
            s.batch.shared.config_mut().max_spec = depth;
            let tokens = if depth == 0 { 16 } else { (depth as usize + 1).clamp(span, 16) };
            assert_eq!(s.batch.pass_event_budget(), tokens + 1);
        }
        s.batch.shared.config_mut().max_spec = 15;
        let j = job_with(d(r#"{"ids":[1,2],"max_tokens":64,"spec":15}"#), 32);
        let mut entry = live(j.clone());
        entry.ready = true;
        s.batch.active.insert(1, entry);
        for size in 0..=23 {
            assert_eq!(!s.batch.ready().unwrap().is_empty(), size + 16 < 32, "{span} {size}");
            assert!(j.events.put_nowait(Value::Null).is_ok());
        }
        let planned = plan(&BatchOptions {
            prefill_interleave: 16,
            environ: Some(IndexMap::from([("CRUCIBLE_SPEC_SPAN".into(), span.to_string())])),
            ..Default::default()
        }).unwrap();
        assert_eq!(planned.event_capacity, 32 + 17 * interleave_passes(16, MODEL_LAYERS));
    }
}

/// ISM-02 Crash 1: a slow speculative consumer at qsize=31 that gets LIFO-paused and resumed must not
/// run a replay prefill (which would overflow 31 + 2 > 32 with fatal SchedError::Protocol), must preserve
/// paused_since across PausedJob, and must time out cleanly into its 1 reserved free slot.
#[test]
fn ism02_slow_spec_qsize31_lifo_pause_resume_does_not_overflow() {
    use crate::sched::backend::OUTPUT_TIMED_OUT;

    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.spec_span = 16;
    s.batch.output_timeout = 30.0;
    s.batch.free_contexts = vec![128];

    let j = job_with(d(r#"{"ids":[1,2],"max_tokens":32,"spec":15}"#), 32);
    for tok in 10..25 {
        assert!(j.events.put_nowait(token(1, 1, tok)).is_ok());
    }
    assert_eq!(j.events.qsize(), 15);
    let mut entry = live(j.clone());
    entry.generation = 1;
    entry.slot_context = 128;
    entry.ready = true;
    entry.count = 15;
    entry.generated_tokens = (10..25).collect();
    s.batch.active.insert(1, entry);

    // 15 + 17 <= 32 -> ready() admits one 16-token speculative step, pushing qsize to 31 (1 slot free).
    assert_eq!(s.batch.ready().unwrap(), vec![1]);
    let mut step_events: Vec<Value> = (25..41).map(|tok| token(1, 1, tok)).collect();
    step_events.push(batch_end("spec_step"));
    s.link.respond(move |_| step_events.clone());
    s.batch.command(crate::dict! {"op" => "spec_step", "request_id" => Value::Int(1)}, None).unwrap();
    assert_eq!(j.events.qsize(), 31);

    // Next tick at t=1.0 starts output_timeout tracking (paused_since = Some(1.0)).
    s.clock.set(1.0);
    assert!(s.batch.ready().unwrap().is_empty());
    assert_eq!(s.batch.active[&1].paused_since, Some(1.0));

    // Before output_timeout, peer KV pressure LIFO-pauses request 1.
    s.clock.set(5.0);
    let pause = v(r#"{"event":"paused","request_id":1,"slot_generation":1,"reason":"kv_pool_lifo"}"#);
    s.link.respond(move |_| vec![pause.clone(), batch_end("step")]);
    s.batch.command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![])}, None).unwrap();
    assert!(s.batch.active.is_empty());
    assert_eq!(s.batch.paused.len(), 1);

    // Resume request 1 at t=6.0: open_resumed succeeds, leaving it in !ready prefill state with qsize=31.
    s.clock.set(6.0);
    s.batch.completion_epoch += 1;
    answer_opens(&s, Answer::Opens);
    assert!(s.batch.admit().unwrap());
    assert_eq!(s.batch.active.len(), 1);
    let resumed_id = *s.batch.active.keys().next().unwrap();
    assert!(!s.batch.active[&resumed_id].ready);
    assert_eq!(s.batch.active[&resumed_id].paused_since, Some(1.0), "paused_since must survive PausedJob");

    // Gated: pending_prefills() must exclude qsize=31 because 31 + 2 > 32 would overflow on token + done.
    assert!(
        s.batch.pending_prefills().is_empty(),
        "prefill at qsize=31 must be held back so token+done cannot overflow maxsize=32"
    );

    // If a prefill were mistakenly dispatched, the engine would emit token + done and trigger fatal Protocol.
    s.link.respond(move |cmd| match cmd.get("op").and_then(Value::as_str).unwrap_or("") {
        "prefill" => vec![
            token(resumed_id, resumed_id, 41),
            v(&format!(
                r#"{{"event":"done","request_id":{resumed_id},"slot_generation":{resumed_id},"finish_reason":"length","prompt_tokens":33,"completion_tokens":1}}"#
            )),
            v(r#"{"event":"batch_end","op":"prefill","cursor":33}"#),
        ],
        op => vec![batch_end(op)],
    });
    assert!(s.batch.work_once().is_ok(), "work_once must not fatally overflow output queue");

    // At t=31.0 (30.0s after original paused_since=1.0), output_timeout fires and closes the job immediately.
    s.clock.set(31.0);
    assert!(s.batch.work_once().unwrap());
    assert!(s.batch.active.is_empty(), "timed-out slow job must leave active in the same work_once pass");
    assert!(j.is_cancelled());
    let drained = events(&j);
    assert_eq!(drained.len(), 32);
    assert_eq!(drained.last().and_then(error_of), Some(OUTPUT_TIMED_OUT));
}

/// ISM-02 Crash 2: interleaved verify with spec_span=16 (default) must reserve 17 events/pass in both
/// BoundedQueue capacity and interleave_decoders so 16-token verify passes never trigger fatal Protocol overflow.
#[test]
fn ism02_interleave_every16_wide_16token_verify_does_not_overflow() {
    use crate::sched::batch_backend::{plan, BatchOptions};
    use crate::sched::scheduler::{interleave_passes, MODEL_LAYERS};

    let empty_env = IndexMap::new();
    let planned = plan(&BatchOptions {
        prefill_interleave: 16,
        environ: Some(empty_env),
        ..BatchOptions::default()
    })
    .unwrap();
    let passes = interleave_passes(16, MODEL_LAYERS);
    assert_eq!(passes, 3);
    assert_eq!(
        planned.event_capacity,
        32 + 17 * passes,
        "default spec_span=16 needs 17 events/pass in BoundedQueue capacity"
    );

    // With spec_span=16 and legacy undersized capacity=50 (32 + 9*2 on 40 layers), qsize=32 must NOT
    // be interleaved because 32 + 17*2 = 66 > 50.
    let mut undersized = scripted();
    undersized.batch.spec_span = 16;
    undersized.batch.model_layers = 40;
    undersized.batch.prefill_interleave = 16;
    undersized.batch.interleave_min_rows = 0;
    let dec_small = job_with(d(r#"{"ids":[1],"max_tokens":100,"spec":15}"#), 50);
    for tok in 0..32 {
        assert!(dec_small.events.put_nowait(token(2, 2, tok)).is_ok());
    }
    let mut e_small = live(dec_small);
    e_small.generation = 2;
    e_small.ready = true;
    undersized.batch.active.insert(2, e_small);
    assert!(
        undersized.batch.interleave_decoders(1, 4096).unwrap().is_empty(),
        "undersized queue at qsize=32 must not admit two 16-token verify passes"
    );

    // With properly sized capacity (32 + 17*3 = 83), qsize=32 admits 3 full 16-token verify passes + done
    // without overflowing; qsize=33 holds back.
    let mut s = scripted();
    s.batch.spec_span = 16;
    s.batch.model_layers = MODEL_LAYERS;
    s.batch.prefill_interleave = 16;
    s.batch.interleave_min_rows = 0;
    s.batch.prefill_rows = Some(4096);
    let pf = job_with(d(&format!(r#"{{"ids":{},"max_tokens":4}}"#, range_ids(4096))), planned.event_capacity);
    let mut pf_entry = live(pf);
    pf_entry.generation = 1;
    s.batch.active.insert(1, pf_entry);

    let dec = job_with(d(r#"{"ids":[1],"max_tokens":48,"spec":15}"#), planned.event_capacity);
    for tok in 0..32 {
        assert!(dec.events.put_nowait(token(2, 2, tok)).is_ok());
    }
    let mut dec_entry = live(dec.clone());
    dec_entry.generation = 2;
    dec_entry.ready = true;
    s.batch.active.insert(2, dec_entry);

    assert_eq!(s.batch.interleave_decoders(1, 4096).unwrap(), vec![2]);
    // 3 passes x 16 tokens + done = 49 events; 32 + 49 = 81 <= 83 (zero fatal overflow).
    let mut wire = Vec::new();
    for pass in 0..3 {
        for j in 0..16 {
            wire.push(token(2, 2, 100 + pass * 16 + j));
        }
        if pass == 2 {
            wire.push(v(
                r#"{"event":"done","request_id":2,"slot_generation":2,"finish_reason":"length","prompt_tokens":1,"completion_tokens":48}"#,
            ));
        }
        wire.push(v(r#"{"event":"batch_part","op":"verify_step"}"#));
    }
    wire.push(v(r#"{"event":"batch_end","op":"prefill","cursor":4096}"#));
    s.link.push(wire);
    s.batch.prefill(1).expect("three 16-token verify passes must fit without fatal overflow");
    assert!(!s.batch.active.contains_key(&2));
    assert_eq!(dec.events.qsize(), 32 + 49);
}

/// ISM-02 secondary: output_timeout must fire in 1x output_timeout for both LIFO-paused consumers
/// (without waiting for resume) and held consumers (without waiting for serve_held lift first).
#[test]
fn ism02_paused_and_held_slow_consumers_enforce_output_timeout() {
    use crate::sched::backend::OUTPUT_TIMED_OUT;

    // Case A: slow consumer sitting in self.paused times out at paused_since + output_timeout.
    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.output_timeout = 30.0;
    let j = job_with(d(r#"{"ids":[1,2],"max_tokens":10}"#), 32);
    for tok in 0..30 {
        assert!(j.events.put_nowait(token(1, 1, tok)).is_ok());
    }
    let mut entry = live(j.clone());
    entry.generation = 1;
    entry.slot_context = 128;
    entry.ready = true;
    entry.paused_since = Some(5.0);
    s.batch.active.insert(1, entry);
    let pause = v(r#"{"event":"paused","request_id":1,"slot_generation":1,"reason":"kv_pool_lifo"}"#);
    s.link.respond(move |_| vec![pause.clone(), batch_end("step")]);
    s.batch.command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![])}, None).unwrap();
    assert_eq!(s.batch.paused.len(), 1);
    s.batch.free_contexts.clear(); // no free slot to resume into

    s.clock.set(35.0);
    assert!(s.batch.work_once().unwrap());
    assert!(s.batch.paused.is_empty(), "timed-out paused job must be evicted from self.paused");
    assert!(j.is_cancelled());
    assert_eq!(events(&j).last().and_then(error_of), Some(OUTPUT_TIMED_OUT));

    // Case B: slow consumer entering engine `held` times out in 1x output_timeout (not 2x) without lifting.
    let mut s2 = scripted();
    s2.clock.set(5.0);
    s2.batch.output_timeout = 30.0;
    let j2 = job_with(d(r#"{"ids":[1,2],"max_tokens":10,"pause_at":30}"#), 32);
    j2.set_think_cap(Some(30));
    for tok in 0..30 {
        assert!(j2.events.put_nowait(token(1, 1, tok)).is_ok());
    }
    let mut entry2 = live(j2.clone());
    entry2.generation = 1;
    entry2.slot_context = 128;
    entry2.ready = true;
    entry2.count = 30;
    entry2.held = Some(5.0);
    entry2.paused_since = Some(5.0);
    s2.batch.active.insert(1, entry2);
    let ops = Arc::new(Mutex::new(Vec::<String>::new()));
    let ops_ref = ops.clone();
    s2.link.respond(move |cmd| {
        let op = cmd.get("op").and_then(Value::as_str).unwrap_or("").to_string();
        ops_ref.lock().unwrap().push(op.clone());
        vec![batch_end(&op)]
    });

    s2.clock.set(35.0);
    assert!(s2.batch.work_once().unwrap());
    assert!(s2.batch.active.is_empty(), "timed-out held slow job must leave active immediately");
    assert!(j2.is_cancelled());
    assert_eq!(events(&j2).last().and_then(error_of), Some(OUTPUT_TIMED_OUT));
    assert_eq!(*ops.lock().unwrap(), vec!["close".to_string()], "must close directly without lifting via append");
}

/// ISM-02 secondary: an active slow job that crosses output_timeout must be closed and removed from
/// `active` inside the same `work_once` pass (never lingering until the next worker tick).
#[test]
fn ism02_timed_out_active_slow_job_leaves_active_in_same_work_once() {
    use crate::sched::backend::OUTPUT_TIMED_OUT;

    let mut s = scripted();
    s.clock.set(0.0);
    s.batch.output_timeout = 30.0;
    let j = job_with(d(r#"{"ids":[1,2],"max_tokens":10}"#), 32);
    for tok in 0..30 {
        assert!(j.events.put_nowait(token(1, 1, tok)).is_ok());
    }
    let mut entry = live(j.clone());
    entry.generation = 1;
    entry.slot_context = 128;
    entry.ready = true;
    entry.paused_since = Some(0.0);
    s.batch.active.insert(1, entry);
    s.link.respond(|cmd| vec![batch_end(cmd.get("op").and_then(Value::as_str).unwrap_or(""))]);

    s.clock.set(30.0);
    assert!(s.batch.work_once().unwrap());
    assert!(s.batch.active.is_empty(), "timed-out slow job must be removed from active in the same work_once");
    assert_eq!(s.batch.free_contexts, vec![128]);
    assert_eq!(events(&j).last().and_then(error_of), Some(OUTPUT_TIMED_OUT));
}
