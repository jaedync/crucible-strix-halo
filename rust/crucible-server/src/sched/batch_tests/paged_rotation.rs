//! The engine accepts only a small batch. Check the entire lease protocol, not just the choice of a victim.
use super::state_order_tests::{answer_open, events, queue, Answer, POOL_BUSY};
use super::*;
use proptest::prelude::*;

fn engine(width: usize, capacity: usize) -> Scripted {
    let mut s = scripted();
    s.batch.kv_pool_op = true;
    s.batch.model_vocab = 1000;
    s.batch.prefill_rows = Some(128);
    s.batch.streams = width as i64;
    s.batch.free_contexts = vec![128; width];
    s.batch.expected_contexts = s.batch.free_contexts.clone();
    s.batch.slot_lru.configure_slots(&s.batch.free_contexts, 0.0);
    let mut leases = IndexMap::new();
    let mut drafting = false;
    s.link.respond(move |cmd| {
        let op = cmd.get("op").unwrap().as_str().unwrap();
        let single = as_id(cmd.get("request_id"));
        if op == "open" {
            if leases.len() == capacity {
                return answer_open(cmd, Answer::Refuses(POOL_BUSY));
            }
            let request = cmd.get("request").unwrap();
            drafting = int_of(request.get("spec")).is_some_and(|n| n > 0);
            let prompt = request.get("ids").unwrap().as_list().unwrap();
            let rows = prompt.len() as i64;
            if rows > 1 {
                assert_eq!(int_of(request.get("penalty_prompt")), Some(1));
            }
            for (i, t) in prompt[1..].iter().enumerate() {
                assert_eq!(int_of(Some(t)), Some(i as i64 + 100));
            }
            let limit = int_of(request.get("max_tokens")).unwrap();
            assert_eq!(limit + rows, 41);
            assert!(leases.insert(single.unwrap(), (rows, limit, 0)).is_none());
            assert!(leases.len() <= width);
            return answer_open(cmd, Answer::Opens);
        }
        let mut out = vec![];
        if op == "close" {
            assert!(leases.shift_remove(&single.unwrap()).is_some());
        } else {
            assert!(matches!(op, "prefill" | "step" | "verify_step" | "spec_step"));
            let ids = cmd.get("request_ids").and_then(Value::as_list).unwrap_or_default();
            for id in single.into_iter().chain(ids.iter().map(|v| as_id(Some(v)).unwrap())) {
                let (rows, limit, n) = leases.get_mut(&id).unwrap();
                let mut emitted = token(id, id, 99 + *rows + *n);
                if drafting && *n > 0 {
                    let Value::Dict(e) = &mut emitted else { unreachable!() };
                    e.extend(crate::dict! {"spec_steps" => *n, "draft_proposed" => 2 * *n, "draft_accepted" => 0i64});
                }
                out.push(emitted);
                *n += 1;
                if *n == *limit {
                    out.push(v(&format!(r#"{{"event":"done","request_id":{id},"slot_generation":{id},"prompt_tokens":{rows},"completion_tokens":{n},"finish_reason":"length","decode_seconds":0.7,"prefill_seconds":0.1}}"#)));
                    if drafting {
                        let Some(Value::Dict(done)) = out.last_mut() else { unreachable!() };
                        // A QSA completion contains position details for this lease, not the preceding leases.
                        done.insert("draft_pos_proposed".into(), crate::pyval::ints(&[7, 7, 0, 0, 0, 0, 0]));
                        done.extend(crate::dict! {"spec_steps" => *n - 1, "draft_proposed" => 2 * (*n - 1), "draft_accepted" => 0i64});
                    }
                    leases.shift_remove(&id);
                }
            }
        }
        out.push(Value::Dict(crate::dict! {"event" => "batch_end", "op" => op, "engine_s" => 0.1f64}));
        out
    });
    s
}

fn submit(s: &mut Scripted, index: usize) -> Arc<SchedJob> {
    let j = job_with(d(&format!(r#"{{"ids":[{index}],"spec":0,"max_tokens":40}}"#)), 64);
    queue(s, &j);
    j
}

#[test]
fn two_rounds_before_any_reply_finishes() {
    for (width, capacity) in [(1, 1), (4, 4), (8, 8), (16, 16), (4, 1)] {
        let mut s = engine(width, capacity);
        let jobs: Vec<_> = (0..33).map(|i| submit(&mut s, i)).collect();
        for _ in 0..2000 {
            if !s.batch.work_once().unwrap() {
                break;
            }
            let counts: Vec<_> = jobs.iter().map(|j| j.events.qsize()).collect();
            if counts.contains(&41) {
                assert!(counts.iter().all(|&n| n >= 16), "width={width}, capacity={capacity}: {counts:?}");
            }
        }
        assert!(s.batch.active.is_empty() && s.batch.paused.is_empty());
        assert_eq!(s.batch.free_contexts.len(), width);
        assert_eq!(s.batch.slot_lru.busy_count(), 0);
        for job in jobs {
            let mut reply = events(&job);
            let done = reply.pop().unwrap();
            assert_eq!(int_of(done.get("prompt_tokens")), Some(1));
            assert_eq!(int_of(done.get("completion_tokens")), Some(40));
            assert_eq!(
                reply.iter().map(|e| int_of(e.get("id")).unwrap()).collect::<Vec<_>>(),
                (100..140).collect::<Vec<_>>()
            );
        }
    }
}

#[test]
fn long_turn_amortizes_replay_under_pressure() {
    const PROMPT: usize = 200_000;
    let mut s = engine(2, 1);
    s.batch.free_contexts = vec![262144; 2];
    s.batch.expected_contexts = s.batch.free_contexts.clone();
    s.batch.slot_lru.configure_slots(&s.batch.free_contexts, 0.0);
    s.batch.prefill_rows = Some(262144);
    let mut active = None;
    let mut replay_rows = 0;
    s.link.respond(move |cmd| {
        let op = cmd.get("op").unwrap().as_str().unwrap();
        if op == "open" {
            if active.is_some() {
                return answer_open(cmd, Answer::Refuses(POOL_BUSY));
            }
            let req = cmd.get("request").unwrap();
            let rows = req.get("ids").unwrap().as_list().unwrap().len();
            if rows > PROMPT {
                replay_rows += rows;
                // Two clients, at most two cold replays per reply, including the generated prefix.
                assert!(replay_rows <= 4 * (PROMPT + 4096), "replayed {replay_rows} rows");
            }
            let id = as_id(cmd.get("request_id")).unwrap();
            active = Some((id, rows, 0));
            let mut opened = answer_open(cmd, Answer::Opens);
            let Value::Dict(event) = &mut opened[0] else { unreachable!() };
            event.insert("slot_context".into(), Value::Int(262144));
            return opened;
        }
        if op == "close" {
            active = None;
            return vec![batch_end(op)];
        }
        let (id, rows, count) = active.unwrap();
        let count = count + 1;
        let mut events = vec![token(id, id, 50)];
        active = if rows + count == PROMPT + 4096 {
            events.push(v(&format!(r#"{{"event":"done","request_id":{id},"slot_generation":{id},"prompt_tokens":{rows},"completion_tokens":{count},"finish_reason":"length"}}"#)));
            None
        } else {
            Some((id, rows, count))
        };
        events.push(batch_end(op));
        events
    });
    let make = |id| {
        job_with(
            crate::dict! {"ids" => Value::List(vec![Value::Int(id); PROMPT]), "max_tokens" => 4096i64, "spec" => 0i64},
            8192,
        )
    };
    let (a, b) = (make(1), make(2));
    queue(&mut s, &a);
    queue(&mut s, &b);
    for _ in 0..260 {
        assert!(s.batch.work_once().unwrap());
        if b.events.qsize() > 0 {
            break;
        }
    }
    assert_eq!(b.events.qsize(), 1);
    assert!((128..=256).contains(&a.events.qsize()), "turn: {} tokens", a.events.qsize());
    for _ in 0..8192 {
        if !s.batch.work_once().unwrap() {
            break;
        }
    }
    assert_eq!((a.events.qsize(), b.events.qsize()), (4097, 4097));
}

#[test]
fn draft_counts_include_earlier_leases() {
    let mut s = engine(1, 1);
    let first = job_with(d(r#"{"ids":[1],"spec":2,"max_tokens":40}"#), 64);
    queue(&mut s, &first);
    let _peer = submit(&mut s, 2);
    for _ in 0..80 {
        assert!(s.batch.work_once().unwrap());
    }
    let done = events(&first).pop().unwrap();
    assert_eq!(int_of(done.get("draft_proposed")), Some(70));
    assert_eq!(int_of(done.get("spec_steps")), Some(35));
    assert!(done.get("draft_pos_proposed").is_none());
}

#[test]
fn paused_turns_contribute_to_decode_time() {
    let mut s = engine(1, 1);
    s.clock.set(0.0);
    let first = submit(&mut s, 1);
    let _peer = submit(&mut s, 2);
    for _ in 0..80 {
        s.clock.advance(0.1);
        assert!(s.batch.work_once().unwrap());
    }
    let done = events(&first).pop().unwrap();
    let time = |key| crate::pyval::as_f64(first.turn_get(key).as_ref()).unwrap();
    assert_eq!(time("t_prefill_end"), time("t_first_token"));
    assert!(matches!(done.get("decode_seconds"), Some(Value::Float(t)) if (t - 3.5).abs() < 1e-6), "{done:?}");
    assert!(matches!(done.get("prefill_seconds"), Some(Value::Float(t)) if (t - 0.5).abs() < 1e-6), "{done:?}");
}

#[test]
fn a_blocked_client_yields_early_and_keeps_its_deadline() {
    let mut s = engine(1, 1);
    s.clock.set(0.0);
    let blocked = job_with(d(r#"{"ids":[1],"spec":0,"max_tokens":40}"#), 4);
    queue(&mut s, &blocked);
    let peer = submit(&mut s, 2);
    for _ in 0..3 {
        assert!(s.batch.work_once().unwrap());
    }
    assert_eq!(s.batch.paused[0].generated_tokens, [100, 101]);
    for _ in 0..10 {
        assert!(s.batch.work_once().unwrap());
    }
    assert_eq!(peer.events.qsize(), 10);
    assert_eq!(s.link.ops().iter().filter(|op| *op == "close").count(), 1);
    s.clock.advance(s.batch.output_timeout + 1.0);
    assert!(s.batch.work_once().unwrap());
    assert!(blocked.is_cancelled() && s.batch.paused.is_empty());
    assert_eq!(events(&blocked).last().unwrap().get("event").unwrap().as_str(), Some("error"));
}

#[test]
fn a_short_free_lane_cannot_run_a_waiting_long_request() {
    let mut s = engine(2, 2);
    s.batch.free_contexts[1] = 32;
    s.batch.expected_contexts[1] = 32;
    s.batch.slot_lru.configure_slots(&s.batch.free_contexts, 0.0);
    let first = submit(&mut s, 1);
    let peer = submit(&mut s, 2);
    for _ in 0..9 {
        assert!(s.batch.work_once().unwrap());
    }
    assert_eq!(first.events.qsize(), 8);
    assert_eq!(peer.events.qsize(), 1);
}

#[test]
fn a_static_engine_keeps_the_original_lease() {
    let mut s = engine(1, 1);
    s.batch.kv_pool_op = false;
    let first = submit(&mut s, 1);
    let peer = submit(&mut s, 2);
    for _ in 0..40 {
        assert!(s.batch.work_once().unwrap());
    }
    assert_eq!(first.events.qsize(), 41);
    assert_eq!(peer.events.qsize(), 0);
    assert!(s.batch.paused.is_empty());
}

// Build the paged_rotation_engine target with CMake, then set CRUCIBLE_PAGED_TEST_ENGINE to its path.
#[test]
#[ignore = "requires the C++ host fixture paged_rotation_engine"]
fn real_pool_rotation_and_spill() {
    use crate::traits::Backend;
    // The disk tier requires a private ancestor even on a shared build mount.
    let dir = std::env::temp_dir().join(format!("crucible-rotation-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let scratch = Scratch(dir);
    let opts = BatchOptions {
        executable: std::env::var("CRUCIBLE_PAGED_TEST_ENGINE").unwrap(),
        streams: 4,
        context: 256,
        prefill: Some(64),
        paged_kv_pool: true,
        session_replay: true,
        state_dir: Some(scratch.0.canonicalize().unwrap().join("state").to_str().unwrap().to_owned()),
        ..BatchOptions::default()
    };
    let server = start(opts);
    assert_eq!(server.backend.choice_slots(), crate::api::MAX_CHOICES);
    assert_eq!(server.backend.health_load().sessions, None);
    let req = request_kind(r#"{"prompt":"x","temperature":0,"spec":0,"max_tokens":24}"#, "completion");
    let jobs: Vec<_> = server
        .with_state(|_| (1..=33).map(|i| server.submit_job(&[i; 128], &req, &SubmitOptions::new()).unwrap()).collect());
    // The peer drains real SSD writes at the pressure boundary. Use a disk wait here,
    // not the five-second deadline for the in-memory protocol tests.
    const DISK_WAIT_SECONDS: f64 = 180.0;
    for (i, job) in jobs.iter().enumerate() {
        let (tokens, done) = collect_done_with_timeout(job, DISK_WAIT_SECONDS);
        let expected: Vec<i64> = (1..=24).map(|n| (i as i64 + 1 + n) % 16).collect();
        assert_eq!(tokens, expected);
        assert_eq!(int_of(done.get("prompt_tokens")), Some(128));
    }
    assert_eq!(server.pending_tokens(), 0);
    assert!(std::path::Path::new(&scratch.file("state/kv_pages_v1")).is_dir());
    server.close().unwrap();
    let evidence = scratch.read("state/rotation.txt");
    let counts: Vec<usize> = evidence.split_whitespace().map(|n| n.parse().unwrap()).collect();
    assert!(
        matches!(&counts[..], [33, before, after, spills] if before > after && *after > 0 && *spills > 0),
        "{evidence}"
    );
    eprintln!("first round, segments before and after pressure, writes: {evidence}");
}

fn number(value: &Value) -> i64 {
    value.get("#bigint").unwrap().as_str().unwrap().parse().unwrap()
}

fn check_turn(s: &Scripted, jobs: &[Arc<SchedJob>], state: &Value) {
    let position = |j: &Arc<SchedJob>| jobs.iter().position(|other| Arc::ptr_eq(other, j)).unwrap() as i64;
    let current = s.batch.active.values().next();
    assert_eq!(current.map_or(-1, |e| position(&e.job)), number(state.get("lane").unwrap()));
    assert_eq!(current.map_or(0, |e| e.count), number(state.get("used").unwrap()));
    assert_eq!(s.batch.active.len() + s.batch.free_contexts.len(), 1);
    let mut next: Vec<_> = s.batch.waiting.iter().map(|j| (j.arrived(), position(j))).collect();
    next.extend(s.batch.paused.iter().map(|p| (p.turn.unwrap(), position(&p.job))));
    next.sort_unstable();
    let line = current.into_iter().map(|e| position(&e.job)).chain(next.into_iter().map(|(_, id)| id));
    assert!(line.eq(state.get("line").unwrap().as_list().unwrap().iter().map(number)));
    for pair in state.get("sent").unwrap().get("#map").unwrap().as_list().unwrap() {
        let data = pair.as_list().unwrap();
        let sent = number(&data[1]) as usize;
        let count = jobs.get(number(&data[0]) as usize).map_or(0, |j| j.events.qsize());
        assert_eq!(count, sent + usize::from(sent == 40));
    }
}

#[test]
fn replay_paged_rotation() {
    use std::io::{BufRead, BufReader};
    let bytes = include_bytes!("../../../../../tests/formal/sched-fairness/rotation.itf.jsonl.gz");
    let lines = BufReader::new(flate2::read::MultiGzDecoder::new(&bytes[..])).lines();
    let mut count = 0;
    for line in lines {
        let mut s = engine(1, 1);
        let mut jobs = vec![submit(&mut s, 0), submit(&mut s, 1)];
        for state in v(&line.unwrap()).get("states").unwrap().as_list().unwrap() {
            let model = state.get("s").unwrap();
            let picks = state.get("mbt::nondetPicks").unwrap();
            let picked = |name: &str| matches!(picks.get(name).unwrap().get("value"), Some(Value::Bool(true)));
            if state.get("mbt::actionTaken").unwrap().as_str() == Some("pass") {
                if picked("arrive") {
                    jobs.push(submit(&mut s, 2));
                }
                if picked("dropHead") {
                    jobs[number(model.get("cancelled").unwrap()) as usize].cancel_job();
                }
                assert!(s.batch.work_once().unwrap());
            }
            check_turn(&s, &jobs, model);
        }
        count += 1;
    }
    assert_eq!(count, 100);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]
    #[test]
    fn interleaved_arrival_cancel_and_resume(width in 1..=4usize, actions in prop::collection::vec(0..16usize, 20..64)) {
        let mut s = engine(width, width);
        let mut jobs = vec![submit(&mut s, 0)];
        for a in actions {
            if a < 5 { jobs.push(submit(&mut s, jobs.len())); }
            else if a < 8 { jobs[a % jobs.len()].cancel_job(); }
            s.batch.work_once().unwrap();
            prop_assert_eq!(s.batch.active.len() + s.batch.free_contexts.len(), width);
        }
        for _ in 0..jobs.len() * 50 {
            if !s.batch.work_once().unwrap() { break; }
        }
        prop_assert_eq!(s.batch.free_contexts.len(), width);
        prop_assert!(s.batch.waiting.is_empty() && s.batch.paused.is_empty());
        for j in jobs.iter().filter(|j| !j.is_cancelled()) {
            prop_assert_eq!(j.events.qsize(), 41);
        }
    }
}
