//! proptest property tests of the batch scheduler state (server/batch_backend.py). The worker state (Batch) runs on
//! one thread against a Rust fake engine (the open, prefill, step, verify_step and close rules of
//! server/tests/fake_batch_engine.py) on a ScriptLink, with a fake clock. A case is a random list of events: open,
//! cancel, ticks of the worker (done, token), engine errors (an open refusal and a dead end), constraint_pending
//! refusals, continuations and an engine death. After each worker pass the test checks:
//!
//! - slots: free + active + kept slots are the configured slots (no slot is freed twice, none is lost), and the
//!   engine holds the same leases as the server;
//! - terminal events: a job gets at most one terminal event, and no event after it;
//! - admission: the pending tokens are the tokens of the queued turns, within the limit; submit refuses exactly when
//!   the Python rule does;
//! - work conservation: no queued turn that fits a free slot waits, except a turn whose grammar compile wait has
//!   not ended (it never blocks another turn: risk 4) and the turns behind a continuation whose first job runs;
//! - at the end (the clock runs on): every job that the client did not leave has exactly one terminal event, and
//!   the worker is idle with all slots free.
use super::backend::{EngineConfig, Shared, SubmitOptions};
use super::batch::{Batch, WORKER_FAILED};
use super::batch_backend::batch_submit;
use super::clock::FakeClock;
use super::constraint;
use super::error::SchedError;
use super::job::SchedJob;
use super::lines::{int_of, CaptureSink};
use super::link::{EngineLink, LinkObserver, ScriptLink, ENGINE_STOPPED};
use super::sync::lock;
use super::testkit::{request, v};
use crucible_chat::Value;
use proptest::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// The engine slots of the mixed layout (one full slot and two short ones: the slot classes of --short-streams).
const MIXED: [i64; 3] = [64, 32, 32];
/// One slot class: the layout of the cases with continuations (see python_bug_a_continuation_of_a_full_slot_...).
const UNIFORM: [i64; 3] = [64, 64, 64];
/// FAKE_PREFILL_ROWS
const ROWS: i64 = 4;
const TICK: f64 = 0.01;

mod admission_model;

struct Lease {
    tag: i64,
    len: i64,
    max_tokens: i64,
    count: i64,
    token: i64,
    generation: i64,
    slot: usize,
    cursor: i64,
}

/// The rules of fake_batch_engine.py that the scheduler meets, and the faults that a case arms per job tag.
#[derive(Default)]
struct FakeEngine {
    contexts: Vec<i64>,
    active: HashMap<i64, Lease>,
    generation: i64,
    /// tag -> constraint_pending refusals left (FAKE_PENDING_TOKEN, FAKE_PENDING_OPENS)
    pending: HashMap<i64, i64>,
    /// tags whose open the engine rejects (FAKE_REJECT_TOKEN with op open)
    rejected: HashSet<i64>,
    /// tags that reach a dead end after their first token (FAKE_DEAD_END)
    dead_end: HashSet<i64>,
    /// the engine has exited: no more events
    dead: bool,
    /// protocol breaks of the server that the engine saw
    violations: Vec<String>,
    /// tag -> job: the engine checks that the server opens no job that the client has left
    jobs: HashMap<i64, Arc<SchedJob>>,
}

fn end(op: &str) -> Value {
    v(&format!(r#"{{"event": "batch_end", "op": "{op}"}}"#))
}

fn ints(value: Option<&Value>) -> Vec<i64> {
    value.and_then(Value::as_list).map(|l| l.iter().filter_map(|x| int_of(Some(x))).collect()).unwrap_or_default()
}

impl FakeEngine {
    fn advance(&mut self, id: i64, op: &str, events: &mut Vec<Value>) {
        let Some(lease) = self.active.get_mut(&id) else {
            self.violations.push(format!("{op} of request {id}, which holds no lease"));
            return;
        };
        if self.dead_end.contains(&lease.tag) && lease.count >= 1 {
            let generation = lease.generation;
            self.active.remove(&id);
            events.push(v(&format!(
                r#"{{"event": "error", "request_id": {id}, "slot_generation": {generation}, "error": "{}", "recoverable": true}}"#,
                constraint::DEAD_END_TEXT
            )));
            return;
        }
        lease.token += 1;
        lease.count += 1;
        events.push(v(&format!(
            r#"{{"event": "token", "request_id": {id}, "slot_generation": {}, "id": {}}}"#,
            lease.generation, lease.token
        )));
        if lease.count == lease.max_tokens {
            events.push(v(&format!(
                r#"{{"event": "done", "request_id": {id}, "slot_generation": {}, "prompt_tokens": {}, "completion_tokens": {}, "finish_reason": "length", "prefill_seconds": 0, "decode_seconds": 0}}"#,
                lease.generation, lease.len, lease.count
            )));
            self.active.remove(&id);
        }
    }

    fn respond(&mut self, command: &Value) -> Vec<Value> {
        if self.dead {
            return vec![];
        }
        let op = command.get("op").and_then(Value::as_str).unwrap_or("").to_string();
        let id = int_of(command.get("request_id")).unwrap_or(-1);
        let mut events = vec![];
        match op.as_str() {
            "ping" => {}
            "open" => {
                let request = command.get("request");
                let ids = ints(request.and_then(|r| r.get("ids")));
                let max_tokens = int_of(request.and_then(|r| r.get("max_tokens"))).unwrap_or(0);
                let tag = ids.first().copied().unwrap_or(0);
                if self.jobs.get(&tag).is_some_and(|job| job.is_cancelled()) {
                    self.violations.push(format!("open of request {id}, whose client has left"));
                }
                if let Some(left) = self.pending.get_mut(&tag).filter(|left| **left > 0) {
                    *left -= 1;
                    events.push(v(r#"{"event": "error", "error": "constraint_pending: the grammar is not compiled yet", "recoverable": true}"#));
                    events.push(end(&op));
                    return events;
                }
                if self.rejected.contains(&tag) {
                    events.push(v(r#"{"event": "error", "error": "fixture request rejected", "recoverable": true}"#));
                    events.push(end(&op));
                    return events;
                }
                self.generation += 1;
                let need = ids.len() as i64 + max_tokens - 1;
                let used: HashSet<usize> = self.active.values().map(|l| l.slot).collect();
                let contexts = &self.contexts;
                let slot = (0..contexts.len())
                    .filter(|s| !used.contains(s) && contexts[*s] >= need)
                    .min_by_key(|s| (contexts[*s], *s));
                let Some(slot) = slot else {
                    self.violations.push(format!("open of request {id} (needs {need}) without a free slot"));
                    events.push(v(r#"{"event": "error", "error": "no free sequence slot holds this request"}"#));
                    events.push(end(&op));
                    return events;
                };
                if self.active.contains_key(&id) {
                    self.violations.push(format!("a second open of request {id}"));
                }
                let lease = Lease {
                    tag,
                    len: ids.len() as i64,
                    max_tokens,
                    count: 0,
                    token: ids.last().copied().unwrap_or(0),
                    generation: self.generation,
                    slot,
                    cursor: 0,
                };
                self.active.insert(id, lease);
                events.push(v(&format!(
                    r#"{{"event": "opened", "request_id": {id}, "slot_generation": {}, "slot_context": {}, "cached_tokens": 0}}"#,
                    self.generation, self.contexts[slot]
                )));
            }
            "close" => {
                if self.active.remove(&id).is_none() {
                    self.violations.push(format!("close of request {id}, which holds no lease"));
                }
            }
            "prefill" => {
                let Some(lease) = self.active.get_mut(&id) else {
                    self.violations.push(format!("prefill of request {id}, which holds no lease"));
                    return vec![end(&op)];
                };
                if lease.cursor + ROWS < lease.len {
                    lease.cursor += ROWS;
                    let cursor = lease.cursor;
                    return vec![v(&format!(r#"{{"event": "batch_end", "op": "prefill", "cursor": {cursor}}}"#))];
                }
                lease.cursor = lease.len;
                let cursor = lease.len;
                self.advance(id, &op, &mut events);
                events.push(v(&format!(r#"{{"event": "batch_end", "op": "prefill", "cursor": {cursor}}}"#)));
                return events;
            }
            "step" | "verify_step" => {
                for id in ints(command.get("request_ids")) {
                    self.advance(id, &op, &mut events);
                }
            }
            other => self.violations.push(format!("unexpected op {other}")),
        }
        events.push(end(&op));
        events
    }
}

#[derive(Clone, Debug)]
enum Op {
    /// A new turn: prompt length, max_tokens, constraint_pending refusals, engine rejection, dead end.
    Open { prompt: i64, max_tokens: i64, pending: i64, rejected: bool, dead_end: bool },
    /// The client leaves job index % jobs.
    Cancel(usize),
    /// The client leaves job index % jobs during the next worker pass, after its cancel sweep (the HTTP thread
    /// races the worker loop).
    CancelInPass(usize),
    /// continue_job(job index % jobs, ...): the continuation, then the cancel of the first job.
    Continue { index: usize, extra: i64, max_tokens: i64 },
    /// Worker passes, TICK seconds apart.
    Tick(usize),
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (1i64..=40, 1i64..=6, prop_oneof![6 => Just(0i64), 1 => 1i64..=3], prop::bool::weighted(0.1), prop::bool::weighted(0.15))
            .prop_map(|(prompt, max_tokens, pending, rejected, dead_end)| Op::Open { prompt, max_tokens, pending, rejected, dead_end }),
        1 => any::<usize>().prop_map(Op::Cancel),
        // usize::MAX: the newest job (often a continuation that the client leaves at once)
        1 => prop_oneof![any::<usize>(), Just(usize::MAX)].prop_map(Op::CancelInPass),
        1 => (any::<usize>(), 1i64..=6, 1i64..=4).prop_map(|(index, extra, max_tokens)| Op::Continue { index, extra, max_tokens }),
        5 => (1usize..=4).prop_map(Op::Tick),
    ]
}

struct Tracked {
    job: Arc<SchedJob>,
    events: Vec<Value>,
    /// the client left (a cancel or a continuation)
    left: bool,
    tag: i64,
    max_tokens: i64,
    rejected: bool,
    dead_end: bool,
}

struct Harness {
    batch: Batch,
    shared: Arc<Shared>,
    link: Arc<ScriptLink>,
    engine: Arc<Mutex<FakeEngine>>,
    clock: Arc<FakeClock>,
    contexts: Vec<i64>,
    jobs: Vec<Tracked>,
    limit: i64,
    /// a job that the client leaves inside the next pass
    cancel_in_pass: Option<usize>,
    died: bool,
    failed: Option<SchedError>,
    next_tag: i64,
}

impl Harness {
    fn new(limit: i64, contexts: &[i64]) -> Harness {
        let clock = Arc::new(FakeClock::at(100.0));
        let config = EngineConfig {
            context: 64,
            bounds_think_cap: false,
            counts_stall: true,
            event_capacity: 32,
            ..Default::default()
        };
        let shared = Arc::new(Shared::new(config, clock.clone(), Arc::new(CaptureSink::default())));
        lock(&shared.admission).limit = limit;
        let link = ScriptLink::new();
        let engine = Arc::new(Mutex::new(FakeEngine { contexts: contexts.to_vec(), ..FakeEngine::default() }));
        let responder = engine.clone();
        link.respond(move |command| lock(&responder).respond(command));
        let mut batch = Batch::new(shared.clone(), link.clone());
        batch.slot_lru.configure_slots(contexts, 100.0);
        batch.expected_contexts = contexts.to_vec();
        batch.free_contexts = contexts.to_vec();
        batch.streams = contexts.len() as i64;
        batch.prefill_rows = Some(ROWS);
        batch.output_timeout = 30.0;
        Harness {
            batch,
            shared,
            link,
            engine,
            clock,
            contexts: contexts.to_vec(),
            jobs: vec![],
            limit,
            cancel_in_pass: None,
            died: false,
            failed: None,
            next_tag: 1000,
        }
    }

    /// submit, with the expected refusal of the Python rule (503 when the queue or the token budget is full, or
    /// when the engine is not available).
    fn submit(
        &mut self,
        prompt: i64,
        max_tokens: i64,
        after: Option<Arc<SchedJob>>,
        faults: (i64, bool, bool),
    ) -> Option<Arc<SchedJob>> {
        let tag = self.next_tag;
        self.next_tag += 10;
        let ids = vec![tag; prompt as usize];
        let (pending, rejected, dead_end) = faults;
        {
            let mut engine = lock(&self.engine);
            if pending > 0 {
                engine.pending.insert(tag, pending);
            }
            if rejected {
                engine.rejected.insert(tag);
            }
            if dead_end {
                engine.dead_end.insert(tag);
            }
        }
        let before = self.shared.pending_tokens();
        let refuse = self.shared.jobs.full()
            || prompt > self.limit - before
            || self.shared.closed.is_set()
            || self.shared.fatal().is_some();
        let options = SubmitOptions { after, ..SubmitOptions::new() };
        match batch_submit(&self.shared, &ids, &request(max_tokens), &options) {
            Ok(job) => {
                assert!(!refuse, "submit took a turn that the Python rule refuses");
                assert_eq!(self.shared.pending_tokens(), before + prompt);
                lock(&self.engine).jobs.insert(tag, job.clone());
                self.jobs.push(Tracked {
                    job: job.clone(),
                    events: vec![],
                    left: false,
                    tag,
                    max_tokens,
                    rejected,
                    dead_end,
                });
                Some(job)
            }
            Err(SchedError::Api(e)) => {
                assert!(refuse, "submit refused a turn that the Python rule takes: {}", e.message);
                assert_eq!(e.status, 503);
                assert_eq!(self.shared.pending_tokens(), before);
                None
            }
            Err(other) => panic!("submit: {other}"),
        }
    }

    fn apply(&mut self, op: &Op) {
        match op {
            Op::Open { prompt, max_tokens, pending, rejected, dead_end } => {
                self.submit(*prompt, *max_tokens, None, (*pending, *rejected, *dead_end));
            }
            Op::Cancel(index) => {
                if !self.jobs.is_empty() {
                    let n = index % self.jobs.len();
                    self.jobs[n].left = true;
                    self.jobs[n].job.cancel_job();
                }
            }
            Op::CancelInPass(index) => {
                if !self.jobs.is_empty() {
                    self.cancel_in_pass =
                        Some(if *index == usize::MAX { self.jobs.len() - 1 } else { index % self.jobs.len() });
                    self.round();
                }
            }
            Op::Continue { index, extra, max_tokens } => {
                if !self.jobs.is_empty() {
                    let n = index % self.jobs.len();
                    let first = self.jobs[n].job.clone();
                    let prompt = (first.ids_len() + extra).min(48);
                    if self.submit(prompt, *max_tokens, Some(first.clone()), (0, false, false)).is_some() {
                        self.jobs[n].left = true;
                        first.cancel_job();
                    }
                }
            }
            Op::Tick(n) => {
                for _ in 0..*n {
                    self.round();
                }
            }
        }
    }

    /// The engine exits: the reader sees the end of stdout and sets the fatal text (backend.py _read).
    fn die(&mut self) {
        lock(&self.engine).dead = true;
        *lock(&self.link.exit) = Some(1);
        if !self.shared.closed.is_set() {
            self.shared.set_fatal_if_unset(ENGINE_STOPPED);
        }
        self.died = true;
    }

    /// One pass of _work, then the clients read their queues, then the checks.
    fn round(&mut self) {
        self.clock.advance(TICK);
        if self.failed.is_none() {
            // work_once in its parts, so the work-conservation check runs after the admissions and before the
            // scheduled command (a command may free a slot that the next pass takes).
            let late = self.cancel_in_pass.take();
            let pass = (|| {
                self.batch.cancelled()?;
                if let Some(n) = late {
                    self.jobs[n].left = true;
                    self.jobs[n].job.cancel_job();
                }
                while self.batch.admit()? {}
                self.batch.sync_count();
                self.check_admitted();
                self.batch.schedule()
            })();
            if let Err(error) = pass {
                assert!(
                    self.died,
                    "the worker failed without an engine death: {error}; engine: {:?}",
                    lock(&self.engine).violations
                );
                // _work: the error fails the backend and closes it; the finally block clears the worker state.
                if !self.shared.closed.is_set() {
                    self.shared.set_fatal(WORKER_FAILED);
                    self.shared.close_jobs();
                    if let Err(e) = self.link.shutdown(0.0, self.shared.sink.as_ref()) {
                        panic!("shutdown: {e}");
                    }
                }
                self.batch.finish();
                self.failed = Some(error);
            }
        }
        for tracked in &mut self.jobs {
            while let Some(event) = tracked.job.events.get_nowait() {
                tracked.events.push(event);
            }
        }
        self.check();
    }

    fn check(&self) {
        let engine = lock(&self.engine);
        assert!(engine.violations.is_empty(), "engine saw protocol breaks: {:?}", engine.violations);
        let b = &self.batch;
        // Slots: none freed twice, none lost.
        let mut slots: Vec<i64> = b.free_contexts.clone();
        slots.extend(b.active.values().map(|e| e.slot_context));
        slots.extend(b.kept.values().map(|(_, slot, _)| *slot));
        slots.sort();
        let mut expected = self.contexts.clone();
        expected.sort();
        assert_eq!(
            slots,
            expected,
            "free {:?}, active {:?}, kept {}",
            b.free_contexts,
            b.active.keys().collect::<Vec<_>>(),
            b.kept.len()
        );
        if self.failed.is_none() && !self.died {
            assert_eq!(b.slot_lru.stats().opens, engine.generation as u64, "only accepted leases count as opens");
            assert_eq!(b.slot_lru.busy_count(), b.active.len());
            for (&id, entry) in &b.active {
                let slot = &b.slot_lru.slots()[entry.slot_id.expect("tracked lease")];
                assert_eq!(slot.active_request_id, Some(id));
                assert_eq!(slot.slot_context, entry.slot_context);
            }
            let mut server: Vec<(i64, i64)> = b.active.iter().map(|(id, e)| (*id as i64, e.slot_context)).collect();
            let mut leases: Vec<(i64, i64)> =
                engine.active.iter().map(|(id, l)| (*id, engine.contexts[l.slot])).collect();
            server.sort();
            leases.sort();
            assert_eq!(server, leases, "the server and the engine disagree on the leases or slot classes");
            let used: HashSet<usize> = engine.active.values().map(|l| l.slot).collect();
            let mut engine_free: Vec<i64> =
                (0..engine.contexts.len()).filter(|s| !used.contains(s)).map(|s| engine.contexts[s]).collect();
            engine_free.sort();
            let mut server_free_and_kept: Vec<i64> = b.free_contexts.clone();
            server_free_and_kept.extend(b.kept.values().map(|(_, slot, _)| *slot));
            server_free_and_kept.sort();
            assert_eq!(
                server_free_and_kept, engine_free,
                "server free + kept slots disagree with engine FreeSlot pool"
            );
        }
        // Terminal events: at most one, and nothing after it.
        for tracked in &self.jobs {
            let terminal: Vec<usize> = tracked
                .events
                .iter()
                .enumerate()
                .filter(|(_, e)| matches!(e.get("event").and_then(Value::as_str), Some("done" | "error")))
                .map(|(i, _)| i)
                .collect();
            assert!(
                terminal.len() <= 1,
                "job {} got {} terminal events: {:?}",
                tracked.tag,
                terminal.len(),
                tracked.events
            );
            if let Some(at) = terminal.first() {
                assert_eq!(*at, tracked.events.len() - 1, "job {} got events after its terminal event", tracked.tag);
            }
        }
        // Admission: the pending tokens are the tokens of the queued turns.
        let queued: i64 = b.waiting.iter().map(|j| j.ids_len()).sum::<i64>()
            + self.shared.jobs.with_items(|q| q.iter().map(|j| j.ids_len()).sum::<i64>());
        assert_eq!(self.shared.pending_tokens(), queued, "pending tokens");
        let load = self.shared.request_load();
        assert_eq!(load, (b.active.len(), b.waiting.len() + self.shared.jobs.qsize()), "HTTP load");
        assert!(self.shared.pending_tokens() <= self.limit);
        assert!(b.active.len() <= self.contexts.len());
    }

    /// Work conservation after the admissions: a queued turn that fits a free slot does not wait. A turn in its
    /// compile wait is skipped and blocks nobody (risk 4); a continuation whose first job runs holds the turns behind
    /// it (the Python rule).
    fn check_admitted(&self) {
        let b = &self.batch;
        // A kept slot waits only for a live continuation, and for KEEP_SECONDS at most.
        let now = self.clock.monotonic_now();
        for (first, _, since) in b.kept.values() {
            assert!(
                first.successor().is_some_and(|f| !f.is_cancelled()),
                "a kept slot waits for a continuation that is gone"
            );
            assert!(now - since <= super::batch::KEEP_SECONDS, "a kept slot outlived KEEP_SECONDS");
        }
        {
            let now = self.clock.monotonic_now();
            for job in &b.waiting {
                if job.is_cancelled() {
                    continue;
                }
                if job.after.as_ref().is_some_and(|after| b.running(after)) {
                    break;
                }
                if b.compile_waits.get(&job.key()).is_some_and(|w| now < w.1) {
                    continue;
                }
                assert!(
                    b.slot_for(job).is_none(),
                    "a turn ({} + {} tokens) waits while slot {:?} is free",
                    job.ids_len(),
                    job.max_tokens(),
                    b.slot_for(job)
                );
            }
            assert!(self.shared.jobs.is_empty() || b.waiting.len() >= super::batch::WAITING_LIMIT);
        }
    }

    /// The clock runs on until every job has ended; then the end checks.
    fn settle(&mut self) {
        for _ in 0..2000 {
            let open = self.jobs.iter().any(|t| {
                !t.left
                    && !t
                        .events
                        .iter()
                        .any(|e| matches!(e.get("event").and_then(Value::as_str), Some("done" | "error")))
            });
            let busy = !self.batch.active.is_empty()
                || !self.batch.waiting.is_empty()
                || !self.batch.kept.is_empty()
                || !self.shared.jobs.is_empty();
            if !open && !busy {
                break;
            }
            self.round();
        }
        for tracked in &self.jobs {
            let terminal: Vec<&Value> = tracked
                .events
                .iter()
                .filter(|e| matches!(e.get("event").and_then(Value::as_str), Some("done" | "error")))
                .collect();
            if tracked.left {
                continue; // at most one: checked in each round
            }
            assert_eq!(terminal.len(), 1, "job {} ended {} times: {:?}", tracked.tag, terminal.len(), tracked.events);
            let terminal = terminal[0];
            let tokens: Vec<i64> = tracked
                .events
                .iter()
                .filter(|e| e.get("event").and_then(Value::as_str) == Some("token"))
                .filter_map(|e| int_of(e.get("id")))
                .collect();
            let expected: Vec<i64> = (1..=tokens.len() as i64).map(|k| tracked.tag + k).collect();
            assert_eq!(tokens, expected, "job {} token order", tracked.tag);
            match terminal.get("event").and_then(Value::as_str) {
                Some("done") => {
                    assert!(!tracked.rejected, "a rejected open ended with done");
                    assert!(!(tracked.dead_end && tracked.max_tokens > 1), "a dead end ended with done");
                    assert_eq!(int_of(terminal.get("completion_tokens")), Some(tracked.max_tokens));
                    assert_eq!(tokens.len() as i64, tracked.max_tokens);
                }
                _ => assert!(
                    self.died || tracked.rejected || (tracked.dead_end && tracked.max_tokens > 1),
                    "job {} failed without a cause: {terminal:?}",
                    tracked.tag
                ),
            }
        }
        if self.failed.is_none() {
            assert!(
                self.batch.active.is_empty() && self.batch.waiting.is_empty() && self.batch.kept.is_empty(),
                "the worker did not settle"
            );
            assert_eq!(self.shared.pending_tokens(), 0);
            assert!(lock(&self.shared.owned).is_empty(), "owned jobs remain");
        } else {
            assert!(lock(&self.shared.owned).is_empty(), "a closed backend owns jobs");
        }
        let mut free = self.batch.free_contexts.clone();
        free.sort();
        let mut expected = self.contexts.clone();
        expected.sort();
        assert_eq!(free, expected);
    }
}

fn run_case(limit: i64, contexts: &[i64], ops: &[Op], death_at: Option<usize>) {
    let mut h = Harness::new(limit, contexts);
    for (index, op) in ops.iter().enumerate() {
        if death_at == Some(index) {
            h.die();
        }
        h.apply(op);
    }
    h.settle();
}

proptest! {
    // No regression file: it would be written outside src/sched (the failing case prints its minimal input).
    #![proptest_config(ProptestConfig { cases: 512, failure_persistence: None, ..ProptestConfig::default() })]

    /// Two slot classes, no continuations.
    #[test]
    fn scheduler_state_invariants_with_slot_classes(
        limit in prop_oneof![2 => Just(1_000_000i64), 1 => 40i64..=120],
        ops in prop::collection::vec(op_strategy().prop_filter("no continuation", |op| !matches!(op, Op::Continue { .. })), 1..60),
        death_at in prop::option::weighted(0.2, 0usize..60),
    ) {
        run_case(limit, &MIXED, &ops, death_at);
    }

    /// One slot class, with continuations (kept slots).
    #[test]
    fn scheduler_state_invariants_with_continuations(
        limit in prop_oneof![2 => Just(1_000_000i64), 1 => 40i64..=120],
        ops in prop::collection::vec(op_strategy(), 1..60),
        death_at in prop::option::weighted(0.2, 0usize..60),
    ) {
        run_case(limit, &UNIFORM, &ops, death_at);
    }

    /// Mixed slot classes (--short-streams), with continuations (kept slots): matches engine FreeSlot and never
    /// starves (every non-left job finishes when settle() advances the clock past KEEP_SECONDS).
    #[test]
    fn scheduler_state_invariants_mixed_with_continuations(
        limit in prop_oneof![2 => Just(1_000_000i64), 1 => 40i64..=120],
        ops in prop::collection::vec(op_strategy(), 1..60),
        death_at in prop::option::weighted(0.2, 0usize..60),
    ) {
        run_case(limit, &MIXED, &ops, death_at);
    }
}

#[test]
fn tool_heat_is_independent_of_http_and_engine_finish_order() {
    use super::slot_lru::SlotFinishReason;

    for early in [false, true] {
        let mut h = Harness::new(128, &[64]);
        let job = h.submit(4, 2, None, (0, false, false)).unwrap();
        h.round();
        let id = job.get_session_key().unwrap();
        assert!(h.batch.running(&job));
        // A client stop string can finish a parsed call while the engine still has a token to emit.
        if early {
            h.shared.push_slot_outcome(id, SlotFinishReason::ToolCalls);
        }
        h.settle();
        if !early {
            h.shared.push_slot_outcome(id, SlotFinishReason::ToolCalls);
        }
        h.batch.apply_pending_slot_outcomes();
        assert_eq!(h.batch.slot_lru.slots()[0].heat, 1, "early={early}");
    }
}

#[test]
fn a_late_tool_outcome_cannot_reheat_a_cancelled_lease() {
    use super::slot_lru::SlotFinishReason;

    for early in [true, false] {
        let mut h = Harness::new(128, &[64]);
        let job = h.submit(4, 2, None, (0, false, false)).unwrap();
        h.round();
        let id = job.get_session_key().unwrap();
        h.shared.push_slot_outcome(id, SlotFinishReason::ToolCalls);
        job.cancel_job();
        // The worker can already be past its first drain when HTTP queues the outcome.
        if early {
            h.batch.apply_pending_slot_outcomes();
        }
        assert!(h.batch.cancelled().unwrap());
        h.batch.apply_pending_slot_outcomes();
        let slot = &h.batch.slot_lru.slots()[0];
        assert_eq!(slot.heat, 0, "early={early}");
        assert_eq!(slot.last_outcome, Some(SlotFinishReason::Cancelled));
    }
}

#[test]
fn refused_and_pending_opens_preserve_the_resident_tool_session() {
    use super::slot_lru::SlotFinishReason;

    let mut h = Harness::new(1_000_000, &[262_144]);
    let tracker = &mut h.batch.slot_lru;
    tracker.acquire_slot(0, 42, 17, 200_000, 1.0).unwrap();
    tracker.finish_request(42, SlotFinishReason::ToolCalls, None, 2.0);
    let resident = tracker.slots()[0].clone();
    let stats = tracker.stats();
    h.submit(4, 4, None, (1, true, false)).unwrap();
    for _ in 0..2 {
        assert!(h.batch.admit().unwrap());
        assert!(lock(&h.engine).active.is_empty());
        assert_eq!(h.batch.slot_lru.slots()[0], resident);
        assert_eq!(h.batch.slot_lru.stats(), stats);
        h.clock.advance(constraint::COMPILE_POLL_SECONDS);
    }
    assert_eq!(h.shared.pending_tokens(), 0);
}

/// Risk 4 as a fixed case: the head turn's grammar compiles (three constraint_pending refusals) while two later
/// turns take the free slots at once.
#[test]
fn a_pending_constraint_does_not_block_other_slots() {
    let mut h = Harness::new(1_000_000, &MIXED);
    let head = h.submit(4, 4, None, (3, false, false)).expect("head");
    let peers: Vec<_> = (0..2).map(|_| h.submit(4, 4, None, (0, false, false)).expect("peer")).collect();
    h.round();
    assert!(h.batch.compile_waits.contains_key(&head.key()));
    for peer in &peers {
        assert!(h.batch.running(peer), "a peer waits behind the compiling head");
    }
    h.settle();
}

/// Fixed invariant from d4f49945b: with --short-streams, a continuation of a full-slot job whose prompt fits a free
/// short slot opens on the engine's FreeSlot pick (32) with no ProtocolError lease mismatch.
#[test]
fn a_continuation_of_a_full_slot_takes_a_short_slot_without_lease_mismatch() {
    // A first job on the full slot (need 33), and a continuation that fits a short slot (need 31).
    let mut h = Harness::new(1_000_000, &MIXED);
    let first = h.submit(30, 4, None, (0, false, false)).expect("first");
    h.round();
    h.round();
    assert!(h.batch.running(&first));
    let follow = h.submit(31, 1, Some(first.clone()), (0, false, false)).expect("follow");
    first.cancel_job();
    h.jobs[0].left = true;
    h.round();
    assert!(h.failed.is_none(), "unexpected worker failure: {:?}", h.failed);
    assert!(
        h.batch.running(&follow)
            || h.jobs[1].events.iter().any(|e| e.get("event").and_then(Value::as_str) == Some("done"))
    );
    h.settle();
    let done = h.jobs[1].events.last().expect("follow terminal event");
    assert_eq!(done.get("event").and_then(Value::as_str), Some("done"));
    assert_eq!(int_of(done.get("slot_context")), Some(32));
}

/// Mirror of test_regular_short_job_does_not_steal_kept_short_slot_while_full_slot_free plus no-starvation check:
/// slot_for returns None while a smaller kept slot fits, and once KEEP_SECONDS passes, the regular job opens and finishes.
#[test]
fn regular_short_job_waits_for_kept_short_slot_and_does_not_starve() {
    let mut h = Harness::new(1_000_000, &[128, 16]);
    let first_short = h.submit(2, 4, None, (0, false, false)).expect("first_short");
    h.round();
    assert!(h.batch.running(&first_short));
    // Give first_short a live unqueued successor so cancelling it keeps the 16-token slot.
    let unqueued_follow =
        SchedJob::new(crate::dict! {"ids" => Value::List(vec![Value::Int(1); 3]), "max_tokens" => Value::Int(4)});
    first_short.set_successor(&unqueued_follow);
    first_short.cancel_job();
    h.jobs[0].left = true;
    h.batch.cancelled().expect("cancelled");
    assert_eq!(h.batch.free_contexts, vec![128]);
    assert_eq!(h.batch.kept.len(), 1);

    let regular_short = h.submit(2, 4, None, (0, false, false)).expect("regular_short");
    let regular_long =
        SchedJob::new(crate::dict! {"ids" => Value::List(vec![Value::Int(2); 20]), "max_tokens" => Value::Int(4)});
    assert_eq!(h.batch.slot_for(&regular_short), None);
    assert_eq!(h.batch.slot_for(&regular_long), Some(128));
    assert!(!h.batch.admit().expect("admit"));
    assert!(!h.batch.running(&regular_short));

    // Advance past KEEP_SECONDS: the kept slot expires and regular_short opens and finishes without starving.
    h.settle();
    let done = h.jobs[1].events.last().expect("regular_short terminal event");
    assert_eq!(done.get("event").and_then(Value::as_str), Some("done"));
    assert_eq!(int_of(done.get("slot_context")), Some(16));
}

/// Mirror of test_kept_full_successor_stealing_smaller_kept_slot_preserves_multiset:
/// when a full-slot continuation fits a smaller kept slot, admit_successor swaps that kept entry to the full slot.
#[test]
fn kept_full_successor_stealing_smaller_kept_slot_preserves_multiset() {
    let mut h = Harness::new(1_000_000, &[128, 16]);
    let first_full = h.submit(20, 30, None, (0, false, false)).expect("first_full");
    let first_short = h.submit(2, 4, None, (0, false, false)).expect("first_short");
    h.round();
    assert!(h.batch.running(&first_full));
    assert!(h.batch.running(&first_short));

    let unqueued_short_follow =
        SchedJob::new(crate::dict! {"ids" => Value::List(vec![Value::Int(1); 3]), "max_tokens" => Value::Int(4)});
    first_short.set_successor(&unqueued_short_follow);
    first_short.cancel_job();
    h.jobs[1].left = true;

    let follow_full = h.submit(3, 4, Some(first_full.clone()), (0, false, false)).expect("follow_full");
    first_full.cancel_job();
    h.jobs[0].left = true;

    h.batch.cancelled().expect("cancelled");
    assert!(h.batch.free_contexts.is_empty());
    assert_eq!(h.batch.kept.len(), 2);

    assert!(h.batch.admit().expect("admit"));
    assert!(h.batch.running(&follow_full));
    assert!(h.batch.free_contexts.is_empty());
    let kept_slots: Vec<i64> = h.batch.kept.values().map(|(_, c, _)| *c).collect();
    assert_eq!(kept_slots, vec![128]);
    let active_slot = h.batch.active.values().next().expect("active").slot_context;
    assert_eq!(active_slot, 16);

    h.settle();
    let done = h.jobs[2].events.last().expect("follow_full terminal event");
    assert_eq!(done.get("event").and_then(Value::as_str), Some("done"));
    assert_eq!(int_of(done.get("slot_context")), Some(16));
}

/// If a queued continuation needs a slot larger than every free and kept slot, admit_successor frees the kept slot
/// and leaves the continuation waiting until a large slot frees.
#[test]
fn kept_successor_exceeding_free_and_kept_slots_releases_kept_slot() {
    let mut h = Harness::new(1_000_000, &[128, 16]);
    let busy_full = h.submit(20, 4, None, (0, false, false)).expect("busy_full");
    let first_short = h.submit(2, 4, None, (0, false, false)).expect("first_short");
    h.round();
    assert!(h.batch.running(&busy_full));
    assert!(h.batch.running(&first_short));

    // Continuation of the short job grew too large for 16 (needs 23), while 128 is busy.
    let follow_big = h.submit(20, 4, Some(first_short.clone()), (0, false, false)).expect("follow_big");
    first_short.cancel_job();
    h.jobs[1].left = true;

    h.batch.cancelled().expect("cancelled");
    assert_eq!(h.batch.kept.len(), 1);
    assert!(h.batch.admit().expect("admit frees kept slot"));
    assert!(h.batch.kept.is_empty());
    assert_eq!(h.batch.free_contexts, vec![16]);
    assert!(!h.batch.running(&follow_big));

    h.settle();
    let done = h.jobs[2].events.last().expect("follow_big terminal event");
    assert_eq!(done.get("event").and_then(Value::as_str), Some("done"));
    assert_eq!(int_of(done.get("slot_context")), Some(128));
}
