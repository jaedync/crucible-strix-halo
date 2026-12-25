use super::*;

#[path = "batch_pd_tests/fork_pd_model.rs"]
mod fork_pd_model;

#[test]
fn stale_hint_retry_restages_disk_prefix_before_reopen() {
    use crate::sched::testkit::{job, scripted};

    // The stale local open has already closed. The remote helper just returned.
    // Both a missing handoff and a ticket that expired while queued need the
    // original disk-read path before the worker can reopen the prompt.
    for ticket in [false, true] {
        let mut s = scripted();
        s.clock.set(0.0);
        s.batch.state_disk = true;
        s.batch.stage_min_tokens = 3;
        s.batch.free_contexts.push(128);
        let job = job(r#"{"ids":[1,2,3],"cache_control":"auto","max_tokens":8}"#);
        s.batch.shared.add_pending(job.ids_len());
        s.batch.waiting.push_back(job.clone());
        let (tx, rx) = mpsc::channel();
        let prepared = ticket.then(|| {
            let fields = crate::dict! {"pd_ticket" => "a".repeat(64), "cache_control" => "refresh"};
            Payload::prepare(fields, &[1, 2, 3]).0
        });
        assert!(tx.send(prepared).is_ok());
        s.batch.pd_retries.insert(job.key(), PdRetry::Preparing(rx));
        let mut reads = 0;
        s.batch.stage_stub = Some(Box::new(move |request, position, read, _| {
            assert_eq!(request.contains_key("pd_ticket"), ticket);
            assert_eq!(position, 0);
            assert!(read);
            reads += 1;
            StageReply::state(if reads == 1 { "reading" } else { "ready" })
        }));
        s.batch.open_stub = Some(Box::new(|job, _| {
            assert_eq!(job.turn_get("state_disk").as_ref().and_then(Value::as_str), Some("ready"));
            true
        }));
        assert!(!s.batch.admit().unwrap());
        assert_eq!(s.batch.shared.pending_tokens(), 3);
        assert!(s.batch.pd_retries.contains_key(&job.key()));
        s.clock.set(2.0 * STAGE_POLL_SECONDS);
        assert!(s.batch.admit().unwrap());
        assert_eq!(s.batch.shared.pending_tokens(), 0);
        assert!(s.batch.waiting.is_empty() && s.batch.pd_retries.is_empty());
    }
}

#[test]
fn abandoned_retry_never_reopens_or_stages_a_local_prompt() {
    use crate::sched::testkit::{job, scripted};

    for shutdown in [false, true] {
        let mut s = scripted();
        s.batch.state_disk = true;
        s.batch.stage_min_tokens = 3;
        s.batch.free_contexts.push(128);
        let job = job(r#"{"ids":[1,2,3],"cache_control":"auto","max_tokens":8}"#);
        s.batch.shared.add_pending(job.ids_len());
        s.batch.waiting.push_back(job.clone());
        let (tx, rx) = mpsc::channel();
        s.batch.pd_retries.insert(job.key(), PdRetry::Preparing(rx));
        if shutdown {
            s.batch.shared.closed.set();
        } else {
            job.cancel_job();
        }
        // The retry thread converted a failed lease attachment into None.
        assert!(tx.send(None).is_ok());
        s.batch.stage_stub = Some(Box::new(|_, _, _, _| panic!("abandoned disk read")));
        s.batch.open_stub = Some(Box::new(|_, _| panic!("abandoned local prefill")));
        assert!(s.batch.admit().unwrap());
        assert_eq!(s.batch.shared.pending_tokens(), 0);
        assert!(s.batch.waiting.is_empty() && s.batch.pd_retries.is_empty());
    }
}

#[test]
fn lifo_pause_resume_strips_consumed_pd_ticket_and_full_logits() {
    use crate::sched::testkit::{job, scripted, v};

    let mut s = scripted();
    s.batch.free_contexts = vec![];
    let ticket = "a".repeat(64);
    let raw = format!(
        r#"{{"ids":[1,2,3],"max_tokens":4,"cache_control":"auto","pd_ticket":"{ticket}","pd_full_logits":1}}"#
    );
    let pd_job = job(&raw);
    let mut entry = LiveRequest::new(pd_job);
    entry.generation = 1;
    entry.slot_context = 128;
    entry.ready = true;
    s.batch.active.insert(1, entry);

    // Emit one token, then pause LIFO under KV pressure.
    s.link.respond(|_| {
        vec![
            v(r#"{"event":"token","request_id":1,"slot_generation":1,"id":42,"text":"x"}"#),
            v(r#"{"event":"paused","request_id":1,"slot_generation":1,"reason":"kv_pool_lifo"}"#),
            v(r#"{"event":"batch_end","op":"step"}"#),
        ]
    });
    s.batch
        .command(crate::dict! {"op" => "step", "request_ids" => Value::List(vec![Value::Int(1)])}, None)
        .expect("LIFO pause accepted");
    assert_eq!(s.batch.paused.len(), 1);
    assert_eq!(s.batch.paused[0].generated_tokens, vec![42]);

    // Advance completion_epoch so the paused job is eligible to resume.
    s.batch.completion_epoch += 1;
    s.batch.kv_pool_blocked = false;

    let seen_open = std::sync::Arc::new(std::sync::Mutex::new(None::<Value>));
    let seen_open_cb = seen_open.clone();
    s.link.respond(move |cmd| {
        *seen_open_cb.lock().unwrap() = Some(cmd.clone());
        let rid = int_of(cmd.get("request_id")).unwrap();
        vec![
            v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":2,"slot_context":128,"cached_tokens":3}}"#)),
            v(r#"{"event":"batch_end","op":"open"}"#),
        ]
    });
    assert!(s.batch.admit().expect("paused PD job resumes cleanly"));
    assert!(s.batch.paused.is_empty());

    let open_cmd = seen_open.lock().unwrap().clone().expect("resumed open sent");
    let req = open_cmd.get("request").expect("open has request");
    assert!(req.get("pd_ticket").is_none(), "resumed payload must strip consumed pd_ticket");
    assert!(req.get("pd_full_logits").is_none(), "resumed payload must strip pd_full_logits");
    assert_eq!(int_of(req.get("max_tokens")), Some(3));
}

#[test]
fn prefix_cache_logging_reports_pd_wire_refresh_override() {
    use crate::sched::testkit::{job, scripted, v};

    let mut s = scripted();
    s.batch.shared.config_mut().log_prefix_cache = true;
    s.batch.free_contexts = vec![128];
    let j = job(r#"{"ids":[1,2,3,4],"cache_control":"auto","max_tokens":1}"#);
    s.batch.shared.add_pending(j.ids_len());
    s.batch.waiting.push_back(j.clone());
    let (tx, rx) = mpsc::channel();
    let fields = crate::dict! {"pd_ticket" => "a".repeat(64), "cache_control" => "refresh", "max_tokens" => 1i64};
    assert!(tx.send(Some(Payload::prepare(fields, &[1, 2, 3, 4]).0)).is_ok());
    s.batch.pd_retries.insert(j.key(), PdRetry::Preparing(rx));
    s.link.respond(|cmd| match cmd.get("op").and_then(Value::as_str) {
        Some("open") => vec![
            v(r#"{"event":"opened","request_id":1,"slot_generation":1,"slot_context":128,"cached_tokens":4}"#),
            v(r#"{"event":"batch_end","op":"open"}"#),
        ],
        _ => vec![
            v(r#"{"event":"token","request_id":1,"slot_generation":1,"id":5}"#),
            v(r#"{"event":"done","request_id":1,"slot_generation":1,"prompt_tokens":4,"completion_tokens":1,"finish_reason":"length","cached_tokens":4,"restore_seconds":0.002}"#),
            v(r#"{"event":"batch_end","op":"prefill"}"#),
        ],
    });

    assert!(s.batch.admit().expect("admit prepared PD retry"));
    s.batch.command(crate::dict! {"op" => "prefill", "request_id" => 1i64}, Some(0)).expect("prefill+done");

    let lines: Vec<String> =
        s.sink.lines().into_iter().filter(|l| l.starts_with("crucible_prefix_cache ")).collect();
    assert_eq!(lines.len(), 1, "expected 1 prefix cache line, got {lines:?}");
    assert_eq!(
        lines[0],
        r#"crucible_prefix_cache {"request_id": 1, "prompt_tokens": 4, "cached_tokens": 4, "hit_pct": 100.0, "prefill_tokens": 0, "restore_ms": 2.0, "cache_control": "refresh"}"#
    );
}

#[test]
fn pd_retry_preserves_prepared_payload_across_failed_opens_and_checks_backoff_and_banks() {
    use crate::sched::testkit::{job, scripted, v};

    let mut s = scripted();
    s.clock.set(1.0);
    s.batch.free_contexts = vec![128];
    s.batch.loop_pass_banks = 2;

    // An earlier waiting job that needs a larger slot sits at waiting.front(), so arrival-order requeue
    // places the PD retry behind it rather than at waiting.front().
    let big_earlier = job(r#"{"ids":[1,2,3],"max_tokens":512}"#);
    s.batch.stamp(&big_earlier);
    s.batch.shared.add_pending(big_earlier.ids_len());
    s.batch.waiting.push_back(big_earlier);

    let j = job(r#"{"ids":[1,2,3,4],"cache_control":"auto","max_tokens":2,"loop_passes":2}"#);
    s.batch.stamp(&j);
    s.batch.shared.add_pending(j.ids_len());
    s.batch.waiting.push_back(j.clone());

    let ticket = "b".repeat(64);
    let fields = crate::dict! {
        "pd_ticket" => ticket.as_str(),
        "cache_control" => "refresh",
        "max_tokens" => 2i64,
        "loop_passes" => 2i64,
    };
    let prepared = Payload::prepare(fields, &[1, 2, 3, 4]).0;
    s.batch.pd_retries.insert(j.key(), PdRetry::Staging(Some(Box::new(prepared))));

    // 1. Insufficient loop banks must skip WITHOUT popping pd_retries.
    let holder = job(r#"{"ids":[9],"max_tokens":2,"loop_passes":3}"#);
    s.batch.active.insert(99, LiveRequest::new(holder));
    assert!(!s.batch.admit().unwrap());
    assert!(s.batch.pd_retries.contains_key(&j.key()), "pd_retries must stay intact when loop banks are busy");
    s.batch.active.shift_remove(&99);

    // 2. First open fails with kv_pool_busy: prepared payload must be re-inserted into pd_retries.
    let opens = std::sync::Arc::new(std::sync::Mutex::new(Vec::<Value>::new()));
    let opens_cb = opens.clone();
    let attempt = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let attempt_cb = attempt.clone();
    s.link.respond(move |cmd| {
        opens_cb.lock().unwrap().push(cmd.clone());
        let n = attempt_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let rid = int_of(cmd.get("request_id")).unwrap();
        match n {
            0 => vec![
                v(&format!(r#"{{"event":"error","request_id":{rid},"error":"kv_pool_busy: no pages","recoverable":true}}"#)),
                v(r#"{"event":"batch_end","op":"open"}"#),
            ],
            1 => vec![
                v(&format!(r#"{{"event":"error","request_id":{rid},"error":"constraint_pending: compiling","recoverable":true}}"#)),
                v(r#"{"event":"batch_end","op":"open"}"#),
            ],
            _ => vec![
                v(&format!(r#"{{"event":"opened","request_id":{rid},"slot_generation":1,"slot_context":128,"cached_tokens":4}}"#)),
                v(r#"{"event":"batch_end","op":"open"}"#),
            ],
        }
    });

    assert!(!s.batch.admit().unwrap(), "kv_pool_busy open yields false");
    assert!(s.batch.pd_retries.contains_key(&j.key()), "kv_pool_busy must preserve PdRetry::Staging payload");

    // 3. Second open fails with compile_pending: prepared payload must be re-inserted and compile_waits backoff respected.
    s.batch.kv_pool_blocked = false;
    assert!(s.batch.admit().unwrap(), "compile_pending open returns Ok(true) after requeue");
    assert!(s.batch.pd_retries.contains_key(&j.key()), "compile_pending must preserve PdRetry::Staging payload");
    assert!(s.batch.compile_waits.contains_key(&j.key()));

    // Before backoff expires, admit must not pop pd_retries or send another open.
    assert!(!s.batch.admit().unwrap());
    assert_eq!(opens.lock().unwrap().len(), 2);
    assert!(s.batch.pd_retries.contains_key(&j.key()));

    // 4. Advance past compile backoff: final open succeeds and STILL sends the preserved pd_ticket.
    s.clock.set(1.0 + crate::sched::constraint::COMPILE_POLL_SECONDS + 0.1);
    assert!(s.batch.admit().unwrap());
    let sent = opens.lock().unwrap();
    assert_eq!(sent.len(), 3);
    for (i, cmd) in sent.iter().enumerate() {
        let req = cmd.get("request").expect("open has request");
        assert_eq!(req.get("pd_ticket").and_then(Value::as_str), Some(ticket.as_str()), "open attempt {i}");
    }
}
