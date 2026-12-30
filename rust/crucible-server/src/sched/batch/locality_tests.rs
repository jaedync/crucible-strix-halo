//! Exercise the real admission loop. The model sees only prompt tokens, never the replay's decode routes.
use super::{Batch, WAITING_LIMIT};
use crate::sched::job::SchedJob;
use crate::sched::testkit::scripted;
use proptest::prelude::*;
use std::fmt::Write;
use std::sync::Arc;

const WIDTH: usize = 32;
const EXPERTS: usize = 256;
const LAYERS: usize = 8;

fn job(domain: usize, turn: usize) -> Arc<SchedJob> {
    let ids = (0..48)
        .map(|i| {
            // A common header, domain markers and request-specific noise.
            if i < 16 {
                5
            } else if i % 3 == 0 {
                800 + (turn * i) % 200
            } else {
                10 + 8 * domain + (turn + i) % 8
            }
        })
        .map(|n| n as i64)
        .collect::<Vec<_>>();
    SchedJob::new(crate::dict! {"ids" => crate::pyval::ints(&ids), "max_tokens" => 32_i64})
}

fn batch(profile: bool) -> Batch {
    let mut b = scripted().batch;
    b.streams = WIDTH as i64;
    b.command_stub = Some(Box::new(|_, _| (0.0, 0.0)));
    if profile {
        let mut calibration = String::new();
        for domain in 0..4 {
            for token in 0..8 {
                for layer in 0..LAYERS {
                    let expert = domain * 56 + (token + layer) % 4;
                    writeln!(calibration, "{} {layer} {expert} 12", 10 + domain * 8 + token).unwrap();
                }
            }
        }
        b.install_expert_profile(&calibration).unwrap();
    }
    b
}

fn enqueue(b: &mut Batch, job: Arc<SchedJob>) {
    b.shared.add_pending(job.reserved_tokens());
    b.accept(job);
}

fn admit(b: &mut Batch) -> usize {
    b.free_contexts.push(512);
    assert!(b.admit().unwrap());
    b.active.last().unwrap().1.job.arrived() as usize - 1
}

#[test]
fn locality_follows_measured_experts_and_defaults_to_fifo() {
    for enabled in [false, true] {
        let mut b = batch(enabled);
        for (i, domain) in [2, 0, 2].into_iter().enumerate() {
            enqueue(&mut b, job(domain, i));
        }
        assert_eq!(admit(&mut b), 0);
        assert_eq!(admit(&mut b), if enabled { 2 } else { 1 });
        assert_eq!(admit(&mut b), if enabled { 1 } else { 2 });
        assert_eq!(b.shared.pending_tokens(), 0);
    }
}

#[test]
fn compact_prompts_keep_ids_seed_and_sampling_settings_in_each_order() {
    use crate::sched::backend::{build_job, SubmitOptions};
    use crate::sched::testkit::{request_kind, Scratch};
    use crucible_chat::value::py_eq;
    use crucible_chat::Value;
    let root = Scratch::new();
    let mut b = batch(false);
    b.load_expert_profile(&root.0).unwrap();
    assert!(b.expert_profile.is_none());
    std::fs::write(root.file("expert_locality.tsv"), "42\t2\t4\t127\n43\t2\t70\t32\n44\t2\t4\t255\n").unwrap();
    b.load_expert_profile(&root.0).unwrap();
    let mut expected = Vec::new();
    for token in [42, 43, 44] {
        let req = request_kind(
            &format!(r#"{{"prompt":"x","max_tokens":12,"spec":0,"seed":{token},"temperature":0.7}}"#),
            "completion",
        );
        let job = build_job(&b.shared, &[1, 2, token], &req, &SubmitOptions::new()).unwrap();
        assert!(job.payload.prompt.is_some());
        expected.push(Value::Dict((*job.payload).clone()));
        enqueue(&mut b, job);
    }
    b.command_stub = Some(Box::new(move |cmd, _| {
        let Value::Int(id) = cmd["request_id"] else { panic!("expected a small request ID") };
        assert!(py_eq(&cmd["request"], &expected[[0, 2, 1][id as usize - 1]]));
        (0.0, 0.0)
    }));
    for arrival in [0, 2, 1] {
        assert_eq!(admit(&mut b), arrival);
    }
}

#[test]
fn tenant_and_compiler_barriers_preserve_the_queue() {
    for barrier in ["tenant", "pd_ticket", "compile"] {
        let mut b = batch(true);
        enqueue(&mut b, job(0, 0));
        enqueue(&mut b, job(1, 1));
        let last = job(0, 2);
        if barrier != "compile" {
            let mut fields = last.payload.fields.clone();
            fields.insert(barrier.into(), crucible_chat::Value::Str("a".repeat(64)));
            enqueue(&mut b, SchedJob::new(fields));
        } else {
            b.compile_waits.insert(last.key(), (0.0, 1.0));
            enqueue(&mut b, last);
        }
        assert_eq!(admit(&mut b), 0);
        assert_eq!(admit(&mut b), 1);
    }
}

#[test]
fn review_expert_scores_skip_blocked_prefixes_including_the_head() {
    for head_blocked in [false, true] {
        let mut b = batch(true);
        b.prefix_grid = Some(4);
        b.prefix_min_cut = 16;
        let turn = |domain, first| {
            let mut fields = job(domain, 0).payload.fields.clone();
            let Some(crucible_chat::Value::List(ids)) = fields.get_mut("ids") else { unreachable!() };
            ids[0] = crucible_chat::Value::Int(first);
            SchedJob::new(fields)
        };
        let blocked = turn(0, 7);
        let other = turn(1, 8);
        enqueue(&mut b, turn(0, 7));
        for j in if head_blocked { [blocked, other] } else { [other, blocked] } {
            enqueue(&mut b, j);
        }
        enqueue(&mut b, turn(0, 9));
        assert_eq!(admit(&mut b), 0);
        assert_eq!(b.active[&1].prefix_cut, 44);
        assert_eq!(admit(&mut b), 3, "head_blocked={head_blocked}");
        assert!(b.prefix_waits.is_empty());
    }
}

#[test]
fn review_mixed_slots_only_count_lanes_in_the_current_class() {
    let mut b = batch(true);
    for (i, domain) in [0, 1, 0].into_iter().enumerate() {
        enqueue(&mut b, job(domain, i));
    }
    assert_eq!(admit(&mut b), 0);
    b.free_contexts = vec![32, 32];
    assert_eq!(admit(&mut b), 2);
    assert_eq!(b.free_contexts, vec![32, 32]);
}

#[test]
fn invalid_expert_profiles_fail_closed() {
    for line in ["-1 0 0 1", "1 0 0 0", "1 48 0 2", "1 0 0 1 1", "248320 0 0 1", "1 0 0 256", "1 0 0", ""] {
        assert!(batch(false).install_expert_profile(line).is_err(), "{line}");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn new_arrivals_cannot_starve_a_minority(domains in prop::collection::vec(0usize..4, 65..144)) {
        let mut b = batch(true);
        let mut seen = vec![false; domains.len()];
        for (i, &domain) in domains.iter().enumerate() {
            enqueue(&mut b, job(domain, i));
            if b.waiting.len() >= 12 {
                let admitted = admit(&mut b);
                prop_assert!(!seen[admitted]);
                prop_assert_eq!(admitted / WAITING_LIMIT, (i - 11) / WAITING_LIMIT);
                seen[admitted] = true;
                if b.active.len() == WIDTH { b.active.clear(); }
            }
        }
    }
}

fn random(seed: &mut u64) -> usize {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed as usize
}

// Eight unique decode routes. Five follow the domain and three are background experts.
fn routes(domain: usize, rng: &mut u64) -> [usize; 8] {
    let mut route = [0; 8];
    for i in 0..8 {
        loop {
            let expert = if i < 5 { domain * 56 + random(rng) % 56 } else { random(rng) % EXPERTS };
            if !route[..i].contains(&expert) {
                route[i] = expert;
                break;
            }
        }
    }
    route
}

fn replay(enabled: bool, reverse: bool) -> (f64, usize) {
    let mut rng = 0x51a7_51db_1308;
    let mut ttft = Vec::new();
    let mut counts = Vec::new();
    let mut b = batch(enabled);
    for wave in 0..24 {
        let mut turns = Vec::new();
        let mut now = 0;
        for i in 0..WAITING_LIMIT {
            let domain = random(&mut rng) % 4;
            let arrival = i * 400;
            let prefill = 400 + random(&mut rng) % 2000;
            turns.push((arrival, prefill, std::array::from_fn::<_, LAYERS, _>(|_| routes(domain, &mut rng))));
            enqueue(&mut b, job(domain, i));
            now = arrival;
        }
        if reverse {
            // A LIFO control must breach the same TTFT gate. A burst with identical arrivals could not detect delay.
            b.waiting.make_contiguous().reverse();
        }
        for _ in 0..WAITING_LIMIT / WIDTH {
            let mut unique = [[false; EXPERTS]; LAYERS];
            b.free_contexts = vec![512; WIDTH];
            for _ in 0..WIDTH {
                assert!(b.admit().unwrap());
                let turn = b.active.last().unwrap().1.job.arrived() as usize - 1 - wave * WAITING_LIMIT;
                let (arrival, prefill, routes) = &turns[turn];
                now += prefill;
                ttft.push(now - arrival);
                for (used, route) in unique.iter_mut().zip(routes) {
                    for &expert in route {
                        used[expert] = true;
                    }
                }
            }
            counts.extend(unique.map(|used| used.into_iter().filter(|&v| v).count()));
            // Fixed decode cost: do not credit the proposed speedup to TTFT.
            now += 80_000;
            b.active.clear();
        }
    }
    ttft.sort_unstable();
    (counts.iter().sum::<usize>() as f64 / counts.len() as f64, ttft[(95 * ttft.len()).div_ceil(100) - 1])
}

#[test]
fn locality_replay_at_32() {
    let (fifo, before) = replay(false, false);
    let (grouped, after) = replay(true, false);
    let (_, lifo) = replay(false, true);
    eprintln!("LIFO P95={lifo}; B=32 mean distinct experts {fifo:.2} -> {grouped:.2}; simulated P95 TTFT (us) {before} -> {after}");
    assert!(grouped <= 0.90 * fifo);
    assert!(lifo * 100 > before * 105);
    assert!(after * 100 <= before * 105);
}
