//! Port of `server/tests/test_start_fuzz.py`: start-fuzz named seeds (L12, L15, L15-control) and random event seeds
//! checking F1 (no silent loss), F2 (exact tokens), and F5 (closed fields on crucible_turn lines) using the 4-constant
//! `BatchTimings` seam on `BatchedEngineBackend` against `server/tests/fake_batch_engine.py` in FAKE_TIERS mode.
use super::backend::SubmitOptions;
use super::batch_backend::{BatchOptions, BatchTimings, BatchedEngineBackend};
use super::job::SchedJob;
use super::lines::{int_of, CaptureSink, STAGE_STATES};
use super::testkit::{fake_options, request};
use crate::metrics_turn::{CLOSEST_OUTCOMES, MISS_REASONS};
use crucible_chat::{pyjson, Value};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

const CONTEXT: i64 = 4096;
const MARGIN: i64 = 4;
const READ_DELAY_S: &str = "1.5";
const CONTROL_READ_DELAY_S: &str = "0.05";

const SCALE: BatchTimings =
    BatchTimings { stage_min_tokens: 64, stage_wait_seconds: 0.3, keep_seconds: 0.2, stage_cold_tokens_per_s: 100.0 };

fn block() -> Vec<i64> {
    (1000..1064).collect()
}

fn ids_of(seed: u64, size: usize) -> Vec<i64> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
    (0..size)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            2000 + ((state >> 33) % 198_000) as i64
        })
        .collect()
}

fn is_word(s: &str) -> bool {
    s == "-"
        || ((1..=32).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_'))
}

fn wait_for(pred: impl Fn() -> bool, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !pred() {
        assert!(Instant::now() <= deadline, "timed out waiting for predicate");
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct TurnRecord {
    order: String,
    cached: i64,
}

struct Failure {
    order: String,
    prop: &'static str,
    cached: i64,
    expected: i64,
}

struct Harness {
    folder: PathBuf,
    slots: i64,
    read_delay_s: String,
    sink: Arc<CaptureSink>,
    backend: Option<Arc<BatchedEngineBackend>>,
    expected: HashSet<Vec<i64>>,
    failures: Vec<Failure>,
    turns: Vec<TurnRecord>,
}

impl Harness {
    fn new(tag: &str, slots: i64, read_delay_s: &str) -> Harness {
        let folder = std::env::temp_dir().join(format!(
            "crucible-start-fuzz-{}-{tag}-{}",
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&folder).expect("create temp dir");
        Harness {
            folder,
            slots,
            read_delay_s: read_delay_s.to_string(),
            sink: Arc::new(CaptureSink::default()),
            backend: None,
            expected: HashSet::new(),
            failures: vec![],
            turns: vec![],
        }
    }

    fn start(&mut self) {
        let contexts = (0..self.slots).map(|_| CONTEXT.to_string()).collect::<Vec<_>>().join(",");
        let tier_file = self.folder.join("points.json").to_string_lossy().into_owned();
        let state_dir = self.folder.join("states").to_string_lossy().into_owned();
        let mut opts: BatchOptions = fake_options(&[
            ("FAKE_TIERS", "1"),
            ("FAKE_STATE_DISK", "1"),
            ("FAKE_TIER_FILE", &tier_file),
            ("FAKE_SLOT_CONTEXTS", &contexts),
            ("FAKE_PREFILL_ROWS", "16"),
            ("FAKE_DELAY", "0.002"),
            ("FAKE_READ_DELAY_S", &self.read_delay_s),
        ]);
        opts.context = CONTEXT;
        opts.streams = self.slots;
        opts.output_timeout = 30.0;
        opts.conversation_cache_mib = 64;
        opts.session_replay = true;
        opts.state_dir = Some(state_dir);
        opts.sink = Some(self.sink.clone());
        opts.timings = Some(SCALE);
        let backend = BatchedEngineBackend::start(opts).expect("start backend");
        self.backend = Some(backend);
    }

    fn stop(&mut self) {
        if let Some(b) = self.backend.take() {
            b.shared.config_mut().flush_seconds = 30.0;
            b.close().expect("close backend");
        }
    }

    fn submit(&self, ids: &[i64], max_tokens: i64, think_cap: Option<i64>) -> Arc<SchedJob> {
        let opts = SubmitOptions {
            cache_prefix_tokens: Some(Value::Int(block().len() as i64)),
            think_cap,
            ..SubmitOptions::new()
        };
        self.backend.as_ref().expect("backend").submit_job(ids, &request(max_tokens), &opts).expect("submit")
    }

    fn expect_before(&self, ids: &[i64]) -> i64 {
        self.expected
            .iter()
            .filter(|point| point.len() < ids.len() && ids.starts_with(point.as_slice()))
            .map(|point| point.len() as i64)
            .max()
            .unwrap_or(0)
    }

    fn took(&mut self, ids: &[i64]) {
        self.expected.insert(ids.to_vec());
        if ids.len() > 1 {
            self.expected.insert(ids[..ids.len() - 1].to_vec());
        }
        let b = block().len();
        if ids.len() >= b {
            self.expected.insert(ids[..b].to_vec());
        }
    }

    fn finish(&mut self, job: &Arc<SchedJob>, ids: &[i64], expected: i64, order: &str) {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut tokens: Vec<i64> = vec![];
        let done = loop {
            let now = Instant::now();
            if now >= deadline {
                panic!("{order}: timed out");
            }
            let left = deadline.saturating_duration_since(now).as_secs_f64();
            let event = job.events.get_timeout(left).unwrap_or_else(|| panic!("{order}: timed out"));
            match event.get("event").and_then(Value::as_str) {
                Some("token") => tokens.push(int_of(event.get("id")).expect("token id")),
                Some("done") => break event,
                Some("error") => panic!("{order}: unexpected error event {event:?}"),
                _ => {}
            }
        };
        let cached = int_of(done.get("cached_tokens"))
            .or_else(|| job.turn_get("opened_cached").and_then(|v| int_of(Some(&v))))
            .unwrap_or(0);
        self.turns.push(TurnRecord { order: order.to_string(), cached });
        if cached < expected - MARGIN {
            self.failures.push(Failure { order: order.to_string(), prop: "F1", cached, expected });
        }
        let want_tokens: Vec<i64> = (0..tokens.len() as i64).map(|idx| ids[ids.len() - 1] + 1 + idx).collect();
        if tokens != want_tokens {
            self.failures.push(Failure { order: order.to_string(), prop: "F2", cached, expected });
        }
        self.took(ids);
    }

    fn run(&mut self, ids: &[i64], order: &str, max_tokens: i64) {
        let expected = self.expect_before(ids);
        let job = self.submit(ids, max_tokens, None);
        self.finish(&job, ids, expected, order);
    }

    fn closed_fields(&self) -> Vec<(String, String)> {
        let mut bad = vec![];
        for line in self.sink.lines() {
            let Some(body) = line.strip_prefix("crucible_turn ") else { continue };
            let Ok(Value::Dict(fields)) = pyjson::loads(body) else {
                bad.push(("<json>".into(), body.chars().take(40).collect()));
                continue;
            };
            for (key, value) in fields {
                match &value {
                    Value::Null | Value::Bool(_) | Value::Int(_) | Value::Float(_) => {}
                    Value::List(items) if items.iter().all(|i| matches!(i, Value::Int(_) | Value::Float(_))) => {}
                    Value::Str(s) => {
                        let ok = match key.as_str() {
                            "miss_reason" => MISS_REASONS.contains(&s.as_str()),
                            "closest_outcome" => CLOSEST_OUTCOMES.contains(&s.as_str()),
                            "state_disk" => STAGE_STATES.contains(&s.as_str()),
                            _ => is_word(s),
                        };
                        if !ok {
                            bad.push((key, s.chars().take(40).collect()));
                        }
                    }
                    other => bad.push((key, format!("{other:?}").chars().take(40).collect())),
                }
            }
        }
        bad
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

#[test]
fn test_l12_a_late_continuation_resumes_from_its_point() {
    let mut h = Harness::new("l12", 2, READ_DELAY_S);
    h.start();
    let mut a = block();
    a.extend(ids_of(120, 300));
    let first = h.submit(&a, 8, Some(3));
    let mut tokens = vec![];
    while tokens.len() < 3 {
        let ev = first.events.get_timeout(10.0).expect("token event");
        if ev.get("event").and_then(Value::as_str) == Some("token") {
            tokens.push(int_of(ev.get("id")).expect("id"));
        }
    }
    h.took(&a);
    let mut blocker = block();
    blocker.extend(ids_of(121, 200));
    let other = h.submit(&blocker, 200, None);
    first.cancel_job();
    let mut b = block();
    b.extend(ids_of(122, 200));
    let taker = h.submit(&b, 4, None);
    std::thread::sleep(Duration::from_secs_f64(2.0 * SCALE.keep_seconds));
    let mut continuation = a.clone();
    continuation.extend(&tokens);
    let follow = h.submit(&continuation, 5, None);
    let exp_b = h.expect_before(&b);
    h.finish(&taker, &b, exp_b, "L12-taker");
    let exp_cont = h.expect_before(&continuation);
    h.finish(&follow, &continuation, exp_cont, "L12");
    let exp_blk = h.expect_before(&blocker);
    h.finish(&other, &blocker, exp_blk, "L12-blocker");
    h.stop();
    assert!(h.closed_fields().is_empty(), "bad F5 fields: {:?}", h.closed_fields());
    let l12_fails: Vec<_> = h.failures.iter().filter(|f| f.order == "L12").collect();
    assert!(
        l12_fails.is_empty(),
        "L12 failed: {:?}",
        l12_fails.iter().map(|f| (f.prop, f.cached, f.expected)).collect::<Vec<_>>()
    );
}

#[test]
fn test_l15_a_slow_disk_read_is_not_dropped() {
    let mut h = Harness::new("l15", 2, READ_DELAY_S);
    h.start();
    let mut ids = block();
    ids.extend(ids_of(150, 300));
    h.run(&ids, "L15-first", 4);
    h.stop();
    h.start();
    let mut next = ids.clone();
    next.extend(ids_of(151, 40));
    h.run(&next, "L15", 4);
    h.stop();
    assert!(h.closed_fields().is_empty(), "bad F5 fields: {:?}", h.closed_fields());
    let l15_fails: Vec<_> = h.failures.iter().filter(|f| f.order == "L15").collect();
    assert!(
        l15_fails.is_empty(),
        "L15 failed: {:?}",
        l15_fails.iter().map(|f| (f.prop, f.cached, f.expected)).collect::<Vec<_>>()
    );
}

#[test]
fn test_l15_control_a_read_inside_the_bound_resumes_from_the_disk() {
    let mut h = Harness::new("l15-ctrl", 2, CONTROL_READ_DELAY_S);
    h.start();
    let mut ids = block();
    ids.extend(ids_of(150, 300));
    h.run(&ids, "L15-first", 4);
    h.stop();
    h.start();
    let mut next = ids.clone();
    next.extend(ids_of(151, 40));
    h.run(&next, "L15", 4);
    h.stop();
    assert!(h.closed_fields().is_empty(), "bad F5 fields: {:?}", h.closed_fields());
    assert!(h.failures.iter().all(|f| f.order != "L15"));
    let l15_cached: Vec<i64> = h.turns.iter().filter(|t| t.order == "L15").map(|t| t.cached).collect();
    assert_eq!(l15_cached, vec![(block().len() + 300) as i64]);
}

#[test]
fn test_random_seeds_keep_tokens_and_closed_fields() {
    let kinds = ["turn", "turn", "turn", "undo", "new", "together", "cancel", "restart"];
    for seed in 0u64..4 {
        let mut rng = seed.wrapping_mul(2_685_821_657_736_338_717).wrapping_add(17);
        let mut draw = |n: usize| -> usize {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((rng >> 33) as usize) % n
        };
        let slots = [2i64, 3, 4][draw(3)];
        let mut h = Harness::new(&format!("rand-{seed}"), slots, "0");
        h.start();
        let mut sessions: Vec<Vec<Vec<i64>>> = vec![];
        for index in 0..14u64 {
            let event = kinds[draw(kinds.len())];
            if event == "new" || sessions.is_empty() {
                let mut ids = block();
                ids.extend(ids_of(seed * 1000 + index, 50 + draw(350)));
                h.run(&ids, "new", 4);
                sessions.push(vec![ids]);
            } else if event == "turn" {
                let s = draw(sessions.len());
                let mut ids = sessions[s].last().unwrap().clone();
                ids.extend(ids_of(seed * 1000 + index * 10 + 1, 5 + draw(195)));
                h.run(&ids, "turn", 4);
                sessions[s].push(ids);
            } else if event == "undo" {
                let s = draw(sessions.len());
                let back_steps = 1 + draw(2);
                let idx = sessions[s].len().saturating_sub(1 + back_steps);
                let mut ids = sessions[s][idx].clone();
                ids.extend(ids_of(seed * 1000 + index * 10 + 2, 20));
                h.run(&ids, "undo", 4);
                sessions[s].push(ids);
            } else if event == "together" {
                let count = sessions.len().min((slots + 1) as usize);
                let mut jobs = vec![];
                for k in 0..count {
                    let s = draw(sessions.len());
                    let mut ids = sessions[s].last().unwrap().clone();
                    ids.extend(ids_of(seed * 1000 + index * 100 + 30 + k as u64, 5 + draw(95)));
                    sessions[s].push(ids.clone());
                    let expected = h.expect_before(&ids);
                    let job = h.submit(&ids, 4, None);
                    jobs.push((job, ids, expected));
                }
                for (job, ids, expected) in jobs {
                    h.finish(&job, &ids, expected, "together");
                }
            } else if event == "cancel" {
                let mut ids = block();
                ids.extend(ids_of(seed * 1000 + index * 10 + 4, 300));
                let job = h.submit(&ids, 4, None);
                wait_for(
                    || {
                        job.turn_get("chunk_count").and_then(|v| int_of(Some(&v))).unwrap_or(0) >= 3
                            || job.turn_get("t_done").is_some_and(|v| !v.is_null())
                    },
                    Duration::from_secs(10),
                );
                job.cancel_job();
                let b = h.backend.as_ref().unwrap().clone();
                wait_for(|| b.with_state(|s| s.active.is_empty() && s.waiting.is_empty()), Duration::from_secs(10));
            } else if event == "restart" {
                h.stop();
                h.start();
            }
        }
        h.stop();
        let non_f1: Vec<_> = h.failures.iter().filter(|f| f.prop != "F1").collect();
        assert!(non_f1.is_empty(), "seed {seed} non-F1 failure");
        assert!(h.closed_fields().is_empty(), "seed {seed} bad F5 fields: {:?}", h.closed_fields());
    }
}
