use super::*;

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
