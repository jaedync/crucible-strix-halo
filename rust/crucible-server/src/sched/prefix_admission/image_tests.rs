use super::*;
use crate::pyval::ints;
use crate::sched::testkit::scripted;
use crate::vision::IMAGE_PAD;
use proptest::prelude::*;

fn image(start: usize, rows: usize, suffix: usize, digest: &str, file: &str) -> Arc<SchedJob> {
    let mut ids = vec![2; start];
    ids.extend(std::iter::repeat_n(IMAGE_PAD, rows));
    ids.extend(std::iter::repeat_n(3, suffix));
    let fields = crate::dict! {
        "offset" => start as i64, "height" => 32_i64, "width" => (rows * 32) as i64,
        "digest" => digest, "path" => file
    };
    SchedJob::new(crate::dict! {"ids" => ints(&ids), "max_tokens" => 8_i64,
    "images" => Value::List(vec![Value::Dict(fields)])})
}

fn paged() -> Batch {
    let mut b = scripted().batch;
    b.free_contexts = vec![1024; 4];
    b.prefix_grid = Some(64);
    b.prefix_min_cut = 256;
    b.command_stub = Some(Box::new(|_, _| (0.0, 0.0)));
    b
}

#[test]
fn matching_images_ignore_file_names_but_compare_the_entire_digest() {
    let a = image(300, 32, 90, &"a".repeat(64), "one");
    let b = image(300, 32, 90, &"A".repeat(64), "two");
    let c = image(300, 32, 90, &format!("{}b", "a".repeat(63)), "one");
    assert_eq!(common_rows(&a, &b, 420, 64), 384);
    assert_eq!(common_rows(&a, &c, 420, 64), 256);
    for bad in ["", "a", &"x".repeat(64)] {
        let malformed = image(300, 32, 90, bad, "one");
        assert_eq!(common_rows(&malformed, &malformed, 420, 64), 0);
    }
}

#[test]
fn image_pioneer_opens_before_unrelated_work_and_releases_peers_at_cut() {
    let mut b = paged();
    let unrelated = SchedJob::new(crate::dict! {"ids" => ints(&[3,4]), "max_tokens" => 8_i64});
    let producer = image(240, 32, 90, &"b".repeat(64), "a");
    let peer = image(240, 32, 90, &"b".repeat(64), "b");
    for j in [&unrelated, &producer, &peer] {
        b.shared.add_pending(j.reserved_tokens());
        b.accept(j.clone());
    }
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&1].job, &producer));
    assert_eq!(b.active[&1].prefix_cut, 320);
    assert!(b.wait_for_prefix(&peer));
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&2].job, &unrelated));
    assert!(!b.admit().unwrap());
    b.active.get_mut(&1).unwrap().prefilled = 320;
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&3].job, &peer));
    assert_eq!(b.shared.pending_tokens(), 0);
}

#[test]
fn queued_image_return_uses_the_idle_ancestor_before_a_cold_turn() {
    use crate::sched::slot_lru::SlotFinishReason;
    let mut b = paged();
    b.free_contexts = vec![1024];
    b.slot_lru.configure_slots(&[1024], 0.0);
    let old = image(300, 32, 70, &"d".repeat(64), "old");
    b.slot_lru
        .acquire_in_class_with_prefix(1024, 9, Batch::job_session_key(&old), 402, &Batch::job_prefix_tokens(&old), 0.0)
        .unwrap();
    b.slot_lru.finish_request(9, SlotFinishReason::Stop, Some(402), 1.0);
    let cold = image(300, 32, 90, &"e".repeat(64), "cold");
    let returning = image(300, 32, 90, &"d".repeat(64), "new");
    b.accept(cold);
    b.accept(returning.clone());
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&1].job, &returning));
}

#[test]
fn review_blocked_image_cluster_does_not_hide_a_ready_cluster() {
    for returning in [false, true] {
        let mut b = paged();
        let a = || image(240, 32, 90, &"a".repeat(64), "a");
        let other = || image(240, 32, 90, &"b".repeat(64), "b");
        let text = || SchedJob::new(crate::dict! {"ids" => ints(&[5,6]), "max_tokens" => 1_i64});
        let first = a();
        let blocked = a();
        let ready = other();
        for job in [text(), text(), first.clone(), blocked.clone(), a(), ready.clone(), other()] {
            b.shared.add_pending(job.reserved_tokens());
            b.accept(job);
        }
        assert!(b.admit().unwrap());
        assert!(Arc::ptr_eq(&b.active[&1].job, &first));
        assert_eq!(b.active[&1].prefix_cut, 320);
        if returning {
            use crate::sched::slot_lru::SlotFinishReason;
            b.slot_lru.configure_slots(&[1024; 4], 0.0);
            let key = Batch::job_session_key(&blocked);
            let ids = Batch::job_prefix_tokens(&blocked);
            b.slot_lru.acquire_in_class_with_prefix(1024, 9, key, 362, &ids, 0.0).unwrap();
            b.slot_lru.finish_request(9, SlotFinishReason::Stop, Some(362), 1.0);
            assert!(b.wait_for_prefix(&blocked));
        }
        let waits = b.prefix_waits.clone();
        assert!(b.admit().unwrap());
        assert!(Arc::ptr_eq(&b.active[&2].job, &ready), "returning={returning}");
        assert_eq!(b.active[&2].prefix_cut, 320);
        assert_eq!(b.prefix_waits, waits);
    }
}

#[test]
fn review_muse_prefix_requires_the_complete_ordered_image_list() {
    let mut b = paged();
    b.shared.config_mut().model.arch = "muse_glimmer".into();
    let make = |second: &str| {
        let mut ids = vec![8; 410];
        let mut spans = Vec::new();
        for (at, digest) in [(224_usize, "a"), (336, second)] {
            ids[at..at + 16].fill(crate::vision::MUSE_GLIMMER_VISION.pad);
            spans.push(Value::Dict(crate::dict! {"offset" => at as i64, "height" => 112_i64,
            "width" => 112_i64, "digest" => digest.repeat(64)}));
        }
        SchedJob::new(crate::dict! {"ids" => ints(&ids), "images" => Value::List(spans), "max_tokens" => 1_i64})
    };
    let a = make("b");
    let other = make("c");
    b.accept(other.clone());
    assert_eq!(b.plan_prefix(&a), (0, None));
    assert_eq!(b.image_pioneer(&[a.clone(), other.clone()]), None);
    b.accept(make("B"));
    assert_eq!(b.plan_prefix(&a), (384, Some(384)));
    b.open(&a, 1024).unwrap();
    b.active.get_mut(&1).unwrap().prefix_cut = 256;
    assert!(!b.wait_for_prefix(&other));
}

#[test]
fn short_image_consumer_never_switches_to_a_small_row_tail() {
    let mut b = paged();
    let producer = image(240, 32, 138, &"e".repeat(64), "one");
    let short = image(240, 32, 52, &"e".repeat(64), "two");
    b.accept(short.clone());
    assert_eq!(b.plan_prefix(&producer), (0, None));
    // A second consumer can justify the checkpoint, but the short one must not wait for it.
    b.accept(image(240, 32, 58, &"e".repeat(64), "three"));
    assert_eq!(b.plan_prefix(&producer), (320, Some(320)));
    b.open(&producer, 1024).unwrap();
    assert!(!b.wait_for_prefix(&short));
}

#[test]
fn text_before_the_first_image_cannot_create_an_unsafe_shared_cut() {
    let mut b = paged();
    let a = image(330, 32, 48, &"a".repeat(64), "one");
    let text = SchedJob::new(crate::dict! {"ids" => ints(&[2;324]), "max_tokens" => 8_i64});
    let different = image(330, 32, 48, &"b".repeat(64), "two");
    b.accept(text.clone());
    assert_eq!(b.plan_prefix(&a), (0, None));
    b.accept(different);
    assert_eq!(b.plan_prefix(&a), (0, None));
    b.accept(image(330, 32, 48, &"a".repeat(64), "three"));
    b.prefill_rows = Some(4097);
    assert_eq!(b.plan_prefix(&a), (0, None));
    b.prefill_rows = Some(4096);
    assert_eq!(b.plan_prefix(&a), (384, Some(384)));
    b.open(&a, 1024).unwrap();
    assert!(!b.wait_for_prefix(&text));
}

#[test]
fn route_override_with_a_private_grid_cannot_produce_or_wait_for_an_image_cut() {
    let mut b = paged();
    let mut fields = image(240, 32, 90, &"d".repeat(64), "one").payload.fields.clone();
    fields.insert("think_moe_top_k".into(), Value::Int(25));
    fields.insert("in_thinking".into(), Value::Int(1));
    fields.insert("think_end_id".into(), Value::Int(99));
    let a = SchedJob::new(fields.clone());
    let peer = SchedJob::new(fields);
    b.accept(peer.clone());
    assert_eq!(b.plan_prefix(&a), (0, None));
    assert_eq!(b.image_pioneer(&[a.clone(), peer.clone()]), None);
    b.open(&a, 1024).unwrap();
    b.active.get_mut(&1).unwrap().prefix_cut = 320;
    assert!(!b.wait_for_prefix(&peer));
}

#[test]
fn marks_and_exact_mode_do_not_split_images() {
    let base = image(240, 32, 90, &"c".repeat(64), "one");
    let mut fields = base.payload.fields.clone();
    fields.insert("shared_prefix_tokens".into(), Value::Int(256));
    let mut b = paged();
    assert_eq!(b.plan_prefix(&SchedJob::new(fields.clone())), (0, None));
    b.accept(base);
    fields.insert("exact".into(), Value::Bool(true));
    assert_eq!(b.plan_prefix(&SchedJob::new(fields)), (0, None));
}

#[test]
fn multiple_images_match_up_to_the_first_changed_span() {
    let make = |off: i64, color: &str| {
        let mut tokens = vec![2; 730];
        tokens[252..268].fill(154854);
        tokens[510..526].fill(154854);
        let span = |offset: i64, digest: &str| {
            Value::Dict(crate::dict! {
                "offset" => offset, "height" => 112_i64, "width" => 112_i64, "digest" => digest.repeat(64)
            })
        };
        SchedJob::new(
            crate::dict! {"ids" => ints(&tokens), "images" => Value::List(vec![span(252, "a"), span(off, color)])},
        )
    };
    let first = make(510, "b");
    assert_eq!(common_rows(&first, &make(510, "B"), 729, 64), 704);
    assert_eq!(common_rows(&first, &make(510, "a"), 729, 64), 448);
    assert_eq!(common_rows(&first, &make(260, "b"), 729, 64), 0);
    assert_eq!(common_rows(&first, &first, 512, 64), 448);
}

#[test]
fn a_second_image_over_the_first_grid_point_moves_the_pioneer_cut_past_both() {
    let mut b = paged();
    let make = || {
        let mut tokens = vec![2; 410];
        let mut spans = Vec::new();
        for start in [240_usize, 300] {
            tokens[start..start + 32].fill(IMAGE_PAD);
            spans.push(Value::Dict(crate::dict! {
                "offset" => start as i64, "height" => 128_i64, "width" => 256_i64, "digest" => "d".repeat(64)
            }));
        }
        SchedJob::new(crate::dict! {"ids" => ints(&tokens), "max_tokens" => 1_i64, "images" => Value::List(spans)})
    };
    let pioneer = make();
    b.accept(SchedJob::new(crate::dict! {"ids" => ints(&[12]), "max_tokens" => 8_i64}));
    b.accept(pioneer.clone());
    b.accept(make());
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&1].job, &pioneer));
    assert_eq!(b.active[&1].prefix_cut, 384);
}

#[test]
fn cancelled_image_pioneer_does_not_keep_a_slot_or_a_wait() {
    let mut b = paged();
    let a = image(240, 32, 90, &"a".repeat(64), "producer");
    let c = image(240, 32, 90, &"a".repeat(64), "peer");
    for j in [&a, &c] {
        b.shared.add_pending(j.reserved_tokens());
        b.accept(j.clone());
    }
    assert!(b.admit().unwrap());
    assert!(!b.admit().unwrap());
    a.cancel_job();
    assert!(b.cancelled().unwrap());
    assert!(b.admit().unwrap());
    assert!(Arc::ptr_eq(&b.active[&2].job, &c));
    assert!(b.prefix_waits.is_empty());
    assert_eq!(b.shared.pending_tokens(), 0);
}

proptest! {
    #[test]
    fn prefix_probes_leave_waits_unchanged_during_progress(
        steps in prop::collection::vec((0_i64..=160, any::<bool>()), 1..16),
    ) {
        let mut b = paged();
        let producer = image(240, 32, 90, &"a".repeat(64), "one");
        let peer = image(240, 32, 90, &"a".repeat(64), "two");
        b.accept(peer.clone());
        b.open(&producer, 1024).unwrap();
        let mut rows = 0;
        for (delta, register) in steps {
            rows += delta;
            b.active.get_mut(&1).unwrap().prefilled = rows;
            let before = b.prefix_waits.clone();
            prop_assert_eq!(b.prefix_blocked(&peer), rows < 320);
            prop_assert_eq!(&b.prefix_waits, &before);
            if register {
                prop_assert_eq!(b.wait_for_prefix(&peer), rows < 320);
            }
        }
        b.active.shift_remove(&1);
        prop_assert!(!b.prefix_blocked(&peer));
    }

    #[test]
    fn aligned_prefix_never_splits_an_image(start in 0usize..512, span in 1usize..64,
        grid in 1usize..80, bound in 0usize..700) {
        let a = image(start, span, 80, &"c".repeat(64), "one");
        let b = image(start, span, 100, &"c".repeat(64), "two");
        let last = bound.min(start + span + 79);
        let expected = (0..=last).rev().find(|&p| p % grid == 0 && (p <= start || p >= start + span)).unwrap();
        prop_assert_eq!(common_rows(&a,&b,bound,grid),expected);
        prop_assert_eq!(common_rows(&b,&a,bound,grid),expected);
    }
}
