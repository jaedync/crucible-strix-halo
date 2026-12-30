//! A lane must help an eligible peer before the scheduler gives up a live lease.
use super::{Batch, LiveRequest, PdRetry};
use crate::sched::job::{JobParts, SchedJob};
use crate::sched::testkit::{d, job, scripted, v, Scripted};
use std::sync::{mpsc, Arc};

fn contended() -> Scripted {
    let mut s = scripted();
    s.batch.kv_pool_op = true;
    s.batch.free_contexts.clear();
    let mut entry = LiveRequest::new(job(r#"{"ids":[3],"max_tokens":64}"#));
    entry.slot_context = 128;
    entry.count = 8;
    entry.ready = true;
    s.batch.active.insert(1, entry);
    s.link.respond(|cmd| {
        assert_eq!(cmd.get("op").unwrap().as_str(), Some("close"));
        vec![v(r#"{"event":"batch_end","op":"close"}"#)]
    });
    s
}

fn wait(batch: &mut Batch, j: &Arc<SchedJob>) {
    batch.stamp(j);
    batch.shared.add_pending(j.ids_len());
    batch.waiting.push_back(j.clone());
}

#[test]
fn cancelled_waiter_does_not_strand_a_pressure_pause() {
    let mut s = contended();
    let peer = job(r#"{"ids":[4],"max_tokens":64}"#);
    let mut victim = LiveRequest::new(peer.clone());
    victim.slot_context = 128;
    s.batch.active.insert(2, victim);
    s.batch.park_lease(2, 0.0, 0, None).unwrap();
    let stale = job(r#"{"ids":[5],"max_tokens":40}"#);
    wait(&mut s.batch, &stale);
    stale.cancel_job();
    assert!(s.batch.sweep_cancelled());
    assert!(!s.batch.kv_pool_blocked);
    assert!(!s.batch.admit().unwrap());
    assert!(s.batch.rotate_paged().unwrap());
    assert!(s.batch.completion_epoch > s.batch.paused[0].paused_epoch);
    assert!(Arc::ptr_eq(&s.batch.paused[0].job, &peer));
    s.link.respond(|cmd| {
        assert_eq!(cmd.get("op").unwrap().as_str(), Some("open"));
        vec![
            v(r#"{"event":"opened","request_id":1,"slot_generation":3,"slot_context":128,"cached_tokens":0}"#),
            v(r#"{"event":"batch_end","op":"open"}"#),
        ]
    });
    assert!(s.batch.admit().unwrap());
    assert!(s.batch.running(&peer));
}

#[test]
fn pending_prefix_only_rotates_after_the_cut() {
    for cached in [false, true] {
        let mut s = contended();
        s.batch.prefix_grid = Some(1);
        let mut owner = LiveRequest::new(job(r#"{"ids":[1,2,3],"max_tokens":40}"#));
        owner.prefix_cut = 2;
        s.batch.active.insert(2, owner);
        let consumer = job(r#"{"ids":[1,2,4],"max_tokens":40}"#);
        wait(&mut s.batch, &consumer);
        if cached {
            assert!(s.batch.wait_for_prefix(&consumer));
        }
        assert!(!s.batch.rotate_paged().unwrap());
        s.batch.active.get_mut(&2).unwrap().prefilled = 2;
        assert!(s.batch.rotate_paged().unwrap());
    }
}

#[test]
fn pending_remote_prefill_must_finish_before_rotation() {
    let mut s = contended();
    let retry = job(r#"{"ids":[4],"max_tokens":40}"#);
    let (tx, rx) = mpsc::channel();
    wait(&mut s.batch, &retry);
    s.batch.pd_retries.insert(retry.key(), PdRetry::Preparing(rx));
    assert!(!s.batch.rotate_paged().unwrap());
    assert!(tx.send(Some(retry.payload.with_shared_prefix(1))).is_ok());
    assert!(s.batch.rotate_paged().unwrap());
    assert!(matches!(s.batch.pd_retries.get(&retry.key()), Some(PdRetry::Staging(Some(_)))));
}

#[test]
fn dspark_position_counts_cover_both_leases() {
    let mut s = contended();
    let entry = s.batch.active.get_mut(&1).unwrap();
    let mut tally = super::draft_tally::DraftTally::new(true);
    tally.round(&[1, 2, 3]);
    entry.prior_drafts = Some([3, 2, 1]);
    tally.round(&[4, 5]);
    let mut done = d(r#"{"spec_steps":1,"draft_proposed":2,"draft_accepted":1}"#);
    entry.finish_lease_drafts(&mut done);
    let detail = tally.finish(&mut done, 3).unwrap();
    assert_eq!(super::int_of(detail.get("draft_proposed")), Some(5));
    assert_eq!(super::int_of(detail.get("draft_accepted")), Some(3));
    let positions = done["draft_pos_accepted"].as_list().unwrap();
    assert_eq!(super::int_of(positions.first()), Some(2));
    assert_eq!(super::int_of(positions.get(1)), Some(1));
    let mut prefill_end = d(r#"{"finish_reason":"length"}"#);
    entry.finish_lease_drafts(&mut prefill_end);
    assert_eq!(super::int_of(prefill_end.get("draft_proposed")), Some(3));
}

#[test]
fn pause_counters_complete_the_previous_draft_snapshot() {
    let mut s = contended();
    let j = s.batch.active[&1].job.clone();
    s.batch.active.get_mut(&1).unwrap().prior_drafts = Some([4, 3, 1]);
    let pause = v(
        r#"{"event":"paused","request_id":1,"slot_generation":1,"draft_proposed":5,"draft_accepted":2,"spec_steps":2}"#,
    );
    s.batch.publish([pause], &Default::default(), &Default::default()).unwrap();
    let live = j.turn_get("draft_live").unwrap();
    assert_eq!(super::int_of(live.get("draft_proposed")), Some(9));
    assert_eq!(super::int_of(live.get("draft_accepted")), Some(5));
    assert_eq!(super::int_of(live.get("spec_steps")), Some(3));
}

#[test]
fn running_predecessor_blocks_rotation_for_its_continuation() {
    let mut s = contended();
    let parent = job(r#"{"ids":[7],"max_tokens":40}"#);
    s.batch.active.insert(2, LiveRequest::new(parent.clone()));
    let mut parts = JobParts::new(d(r#"{"ids":[7,9],"max_tokens":35}"#), 0.0);
    parts.after = Some(parent);
    wait(&mut s.batch, &SchedJob::from_parts(parts));
    assert!(!s.batch.rotate_paged().unwrap());
    s.batch.active.shift_remove(&2);
    assert!(s.batch.rotate_paged().unwrap());
}
