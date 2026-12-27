//! Admission at the gap between sending an open and receiving the engine reply.
use super::*;
use crate::sched::admission::Reservation;
use crate::sched::backend::{build_job, enqueue};

#[test]
fn an_open_refusal_stream_cannot_starve_a_decoder() {
    let mut h = Harness::new(256, &[8, 16]);
    h.submit(2, 4, None, (0, false, false)).unwrap();
    assert!(h.batch.work_once().unwrap());
    let shared = h.shared.clone();
    let engine = h.engine.clone();
    let add = move || batch_submit(&shared, &[11], &request(1), &SubmitOptions::new()).unwrap();
    add();
    // Each refused turn has a replacement ready before its reply. Bound the producer, not the worker.
    let mut remaining = 2 * super::super::batch::WAITING_LIMIT;
    h.link.respond(move |cmd| {
        if cmd.get("op").and_then(Value::as_str) == Some("open") {
            if remaining > 0 {
                remaining -= 1;
                add();
            }
            return vec![v(r#"{"event":"error","error":"refused","recoverable":true}"#), end("open")];
        }
        lock(&engine).respond(cmd)
    });
    assert!(h.batch.work_once().unwrap());
    assert_eq!(h.link.ops().last().unwrap(), "step");
    assert!(h.shared.pending_tokens() > 0, "the decoder waited for the producer to stop");
}

#[test]
fn pending_open_reserves_the_budget_until_the_reply() {
    let mut h = Harness::new(4, &MIXED);
    h.submit(4, 4, None, (1, false, false)).unwrap();
    let shared = h.shared.clone();
    let engine = h.engine.clone();
    h.link.respond(move |command| {
        // The HTTP thread can submit while the worker waits for the first open.
        let _peer = batch_submit(&shared, &[7; 4], &request(1), &SubmitOptions::new());
        lock(&engine).respond(command)
    });
    assert!(h.batch.admit().unwrap());
    assert_eq!(h.shared.pending_tokens(), 4);
    assert!(h.shared.jobs.is_empty());
}

#[test]
fn rejected_opens_release_their_payloads_without_a_later_prefill() {
    let mut h = Harness::new(64, &MIXED);
    let mut released = vec![];
    for _ in 0..64 {
        let job = h.submit(32, 2, None, (0, true, false)).unwrap();
        let tracked = h.jobs.pop().unwrap();
        assert!(h.batch.admit().unwrap());
        lock(&h.engine).jobs.remove(&tracked.tag);
        released.push(Arc::downgrade(&job));
    }
    assert_eq!(released.iter().filter(|job| job.strong_count() > 0).count(), 0);
}

fn field<'a>(state: &'a Value, key: &str) -> &'a Value {
    state.get("s").unwrap().get(key).unwrap()
}

fn number(state: &Value, key: &str) -> i64 {
    field(state, key).get("#bigint").unwrap().as_str().unwrap().parse().unwrap()
}

fn action(state: &Value) -> &str {
    state.get("mbt::actionTaken").unwrap().as_str().unwrap()
}

fn trace_open(h: &mut Harness, states: &[Value]) {
    let shared = h.shared.clone();
    let engine = h.engine.clone();
    let opening = number(&states[0], "pending");
    let submit = states.get(1).filter(|s| action(s) == "submit").cloned();
    let result = states.last().unwrap();
    let mut fake = lock(&engine);
    match action(result) {
        "retry" => {
            fake.pending.insert(1000, 1);
        }
        "reply" if field(result, "phase").as_str() == Some("refused") => {
            fake.rejected.insert(1000);
        }
        "reply" => {}
        other => panic!("incomplete open: {other}"),
    }
    drop(fake);
    // ScriptLink calls this after send and before next(). Only the admission lock is visible to a submitter.
    h.link.respond(move |cmd| {
        if cmd.get("op").and_then(Value::as_str) == Some("open") {
            assert_eq!(shared.pending_tokens(), opening);
            if let Some(s) = &submit {
                let n = number(s, "probe");
                let mut options = SubmitOptions::new();
                if field(s, "follow").truthy() {
                    options.after = Some(SchedJob::new(crate::sched::job::payload(&[7], 4)));
                }
                let peer = batch_submit(&shared, &vec![7; n as usize], &request(4), &options);
                assert_eq!(peer.is_ok(), number(s, "peer") == n);
                assert_eq!(shared.pending_tokens(), number(s, "pending"));
            }
        }
        lock(&engine).respond(cmd)
    });
    h.clock.advance(1.0);
    assert!(h.batch.admit().unwrap());
}

fn replay(states: &[Value], index: usize) {
    let mut h = Harness::new(3, &[5, 3]);
    let first = batch_submit(&h.shared, &[1000; 2], &request(2), &SubmitOptions::new()).unwrap();
    let weak = Arc::downgrade(&first);
    drop(first);
    let shared = h.shared.clone();
    let mut building = None;
    let mut i = 0;
    while i < states.len() {
        match action(&states[i]) {
            "init" => {}
            "reserve" => building = Some(Reservation::new(&shared, 1).unwrap()),
            "finishBuild" => {
                let slot = building.take().unwrap();
                if field(&states[i], "build").as_str() == Some("published") {
                    let job = build_job(&shared, &[8], &request(4), &SubmitOptions::new()).unwrap();
                    enqueue(&shared, &job, Some(slot)).unwrap();
                }
            }
            "beginOpen" => {
                let end = i + 1 + usize::from(action(&states[i + 1]) == "submit");
                trace_open(&mut h, &states[i..=end]);
                i = end;
            }
            "cancelActive" => {
                weak.upgrade().unwrap().cancel_job();
                assert!(h.batch.cancelled().unwrap());
            }
            "" => break, // Terminal stutter.
            other => panic!("trace {index} step {i}: {other}"),
        }
        let state = &states[i];
        let phase = field(state, "phase").as_str().unwrap();
        assert_eq!(h.shared.pending_tokens(), number(state, "pending"), "trace {index} step {i}");
        assert_eq!(building.is_some(), field(state, "build").as_str() == Some("building"));
        // Check the private reserved count through the public admission decision, including after a failed build.
        let available = 3 - number(state, "pending") - i64::from(building.is_some());
        for n in 1..=3 {
            assert_eq!(Reservation::new(&shared, n).is_ok(), n <= available, "trace {index} step {i} cost {n}");
        }
        assert_eq!(h.batch.free_contexts.len() as i64, number(state, "free"));
        assert_eq!(h.batch.active.len(), usize::from(phase == "active"));
        assert_eq!(lock(&h.engine).active.len(), h.batch.active.len());
        if phase == "active" {
            assert_eq!(h.batch.free_contexts, vec![5]);
        } else if phase != "queued" {
            assert_eq!(weak.strong_count() > 0, field(state, "retained").truthy());
        }
        i += 1;
    }
}

#[test]
fn replay_admission_traces() {
    use std::io::{BufRead, BufReader};
    let traces = include_bytes!("../../../../../tests/formal/admission/traces.itf.jsonl.gz");
    let reader = BufReader::new(flate2::read::GzDecoder::new(&traces[..]));
    let mut count = 0;
    for line in reader.lines() {
        let trace = v(&line.unwrap());
        replay(trace.get("states").unwrap().as_list().unwrap(), count);
        count += 1;
    }
    assert_eq!(count, 132);
}

// Cancel after the command has run, before the reply reaches publish. Vary slot pressure and prompt order.
#[test]
fn mixed_slots_drain_after_inflight_cancellation() {
    for bits in 0..16 {
        for victim in 0..4 {
            for phase in ["prefill", "step"] {
                let mut h = Harness::new(256, &[16, 8]);
                h.batch.pack_enter = 3;
                for i in 0..4 {
                    let len = if bits & (1 << i) == 0 { 5 } else { 13 };
                    h.submit(len, 4, None, (0, false, false)).unwrap();
                }
                let job = h.jobs[victim].job.clone();
                let tag = h.jobs[victim].tag;
                let engine = h.engine.clone();
                h.link.respond(move |cmd| {
                    let mut fake = lock(&engine);
                    let ids = if phase == "prefill" {
                        vec![int_of(cmd.get("request_id")).unwrap_or(-1)]
                    } else {
                        ints(cmd.get("request_ids"))
                    };
                    let cancel = cmd.get("op").and_then(Value::as_str) == Some(phase)
                        && ids.iter().any(|id| fake.active.get(id).is_some_and(|lease| lease.tag == tag));
                    let result = fake.respond(cmd);
                    if cancel {
                        job.cancel_job();
                    }
                    result
                });
                h.jobs[victim].left = true;
                h.settle();
                assert!(h.jobs[victim].job.is_cancelled());
                assert_eq!(h.jobs[victim].events.len(), usize::from(phase == "step"));
                assert!(h.link.commands().len() <= 4 * (1 + 4 + 3 + 1));
            }
        }
    }
}
