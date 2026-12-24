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
//! - held slots: a request stops at its think cap, runs no pass while the engine holds it, and an append only extends
//!   the tokens of a held slot;
//! - n > 1 groups: a fork copies a lease that just ended its prompt and that kept its output for the forks, and a parked
//!   sibling waits only for a leader that still comes;
//! - at the end (the clock runs on): every job that the client did not leave has exactly one terminal event, and
//!   the worker is idle with all slots free.
use super::backend::{EngineConfig, Shared, SubmitOptions};
use super::batch::{Batch, WORKER_FAILED};
use super::batch_backend::{batch_continue, batch_submit, batch_submit_choices};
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
    /// the prompt, then the output
    ids: Vec<i64>,
    pause_at: Option<i64>,
    held: bool,
    /// the age of the lease: the engine preempts the newest one
    order: i64,
    /// the forks that the open announced
    children: i64,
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
    /// appends that the engine still refuses
    refused_appends: usize,
    /// accepted appends
    appends: usize,
    /// forks that open as an ordinary request, and forks that find no free page
    cold_forks: usize,
    busy_forks: usize,
    /// opens that copied a lease
    forks: usize,
    /// the next decode pass preempts the newest lease (a full KV pool)
    preempt: bool,
    preemptions_of_holds: usize,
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
        if lease.held {
            self.violations.push(format!("{op} of request {id}, which is held"));
            return;
        }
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
        lease.ids.push(lease.token);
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
        } else if lease.pause_at == Some(lease.count) {
            lease.held = true;
            events.push(v(&format!(
                r#"{{"event": "held", "request_id": {id}, "slot_generation": {}}}"#,
                lease.generation
            )));
        }
    }

    /// Lift the pause, or continue the slot with a longer token list.
    fn append(&mut self, id: i64, request: Option<&Value>, events: &mut Vec<Value>) {
        let Some(lease) = self.active.get_mut(&id).filter(|lease| lease.held) else {
            self.violations.push(format!("append of request {id}, which is not held"));
            return;
        };
        let Some(request) = request else {
            lease.held = false;
            lease.pause_at = None;
            return;
        };
        if self.refused_appends > 0 {
            self.refused_appends -= 1;
            events.push(v(r#"{"event": "error", "error": "kv_pool_busy: unified KV pool active pages full", "recoverable": true}"#));
            return;
        }
        let ids = ints(request.get("ids"));
        let max_tokens = int_of(request.get("max_tokens")).unwrap_or(0);
        if ids.len() <= lease.ids.len()
            || !ids.starts_with(&lease.ids)
            || ids.len() as i64 + max_tokens - 1 > self.contexts[lease.slot]
        {
            self.violations.push(format!("append to request {id} does not extend its slot"));
            return;
        }
        let live = lease.ids.len() as i64 - 1;
        *lease = Lease {
            tag: ids.last().copied().unwrap_or(0),
            len: ids.len() as i64,
            max_tokens,
            count: 0,
            token: ids.last().copied().unwrap_or(0),
            generation: lease.generation,
            slot: lease.slot,
            cursor: live,
            ids,
            pause_at: None,
            held: false,
            order: lease.order,
            children: 0,
        };
        self.appends += 1;
        events.push(v(&format!(
            r#"{{"event": "opened", "request_id": {id}, "slot_generation": {}, "slot_context": {}, "cached_tokens": {live}}}"#,
            lease.generation, self.contexts[lease.slot]
        )));
    }

    /// The rows that an open with fork_from starts with, or None when the engine is full.
    fn fork(&mut self, id: i64, donor: i64, ids: &[i64]) -> Option<i64> {
        let Some(lease) = self.active.get_mut(&donor) else {
            self.violations.push(format!("fork {id} of request {donor}, which holds no lease"));
            return Some(0);
        };
        if lease.count != 1 || lease.cursor != lease.len || lease.held || lease.ids[..lease.len as usize] != *ids {
            self.violations.push(format!("fork {id} of request {donor}, which is not at the end of the same prompt"));
        }
        lease.children -= 1;
        if lease.children < 0 {
            self.violations.push(format!("fork {id} of request {donor}, which did not expect it"));
        }
        if self.busy_forks > 0 {
            self.busy_forks -= 1;
            return None;
        }
        if self.cold_forks > 0 {
            self.cold_forks -= 1;
            return Some(0);
        }
        self.forks += 1;
        Some(ids.len() as i64)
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
                // The prompt of a preempted request ends with its output: tag + 1, tag + 2, ... (less than 10 tokens).
                let tag = ids.last().copied().unwrap_or(0) / 10 * 10;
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
                let cached = match int_of(command.get("fork_from")) {
                    None => 0,
                    Some(donor) => match self.fork(id, donor, &ids) {
                        Some(rows) => rows,
                        None => {
                            events.push(v(r#"{"event": "error", "error": "kv_pool_busy: unified KV pool active pages full", "recoverable": true}"#));
                            events.push(end(&op));
                            return events;
                        }
                    },
                };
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
                    cursor: cached,
                    ids,
                    pause_at: int_of(request.and_then(|r| r.get("pause_at"))),
                    held: false,
                    order: self.generation,
                    children: int_of(command.get("fork_children")).unwrap_or(0),
                };
                self.active.insert(id, lease);
                events.push(v(&format!(
                    r#"{{"event": "opened", "request_id": {id}, "slot_generation": {}, "slot_context": {}, "cached_tokens": {cached}}}"#,
                    self.generation, self.contexts[slot]
                )));
            }
            "append" => self.append(id, command.get("request"), &mut events),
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
                if self.active.len() > 1 && std::mem::take(&mut self.preempt) {
                    let id = *self.active.iter().max_by_key(|(_, lease)| lease.order).expect("a lease").0;
                    let lease = self.active.remove(&id).expect("a lease");
                    self.preemptions_of_holds += usize::from(lease.held);
                    events.push(v(&format!(
                        r#"{{"event": "paused", "request_id": {id}, "slot_generation": {}, "reason": "kv_pool_lifo"}}"#,
                        lease.generation
                    )));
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
    /// A turn whose thinking the client bounds: prompt length, cap, max_tokens.
    Think { prompt: i64, cap: i64, max_tokens: i64 },
    /// An n > 1 request.
    Group { prompt: i64, max_tokens: i64, n: usize },
    /// The next fork opens as an ordinary request (true), or finds no free page (false).
    RefuseFork(bool),
    /// The client closes the thinking of held job index % held jobs. Not strict: the history before the close changed.
    Answer { index: usize, extra: i64, max_tokens: i64, strict: bool },
    /// The model closed the thinking itself.
    Closed(usize),
    /// The engine refuses the next append.
    RefuseAppend,
    /// The KV pool of the engine is full: the next decode pass preempts the newest lease.
    Preempt,
    /// The client leaves job index % jobs.
    Cancel(usize),
    /// The client leaves job index % jobs during the next worker pass, after its cancel sweep (the HTTP thread
    /// races the worker loop).
    CancelInPass(usize),
    /// continue_job(job index % jobs, ...): the continuation, then the cancel of the first job. Its grammar gets
    /// `pending` refusals.
    Continue { index: usize, extra: i64, max_tokens: i64, pending: i64 },
    /// One command takes longer than KEEP_SECONDS (a large prefill on the real device).
    LongCommand,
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
        2 => (any::<usize>(), 1i64..=6, 1i64..=4, prop_oneof![1 => Just(0i64), 1 => 1i64..=9])
            .prop_map(|(index, extra, max_tokens, pending)| Op::Continue { index, extra, max_tokens, pending }),
        1 => Just(Op::LongCommand),
        3 => (1i64..=20, 1i64..=5, 2i64..=9)
            .prop_map(|(prompt, cap, max_tokens)| Op::Think { prompt, cap, max_tokens }),
        3 => (any::<usize>(), 1i64..=9, 1i64..=6, prop::bool::weighted(0.8))
            .prop_map(|(index, extra, max_tokens, strict)| Op::Answer { index, extra, max_tokens, strict }),
        1 => any::<usize>().prop_map(Op::Closed),
        3 => (1i64..=20, 1i64..=6, 2usize..=5).prop_map(|(prompt, max_tokens, n)| Op::Group { prompt, max_tokens, n }),
        1 => any::<bool>().prop_map(Op::RefuseFork),
        1 => Just(Op::RefuseAppend),
        2 => Just(Op::Preempt),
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
    long_commands: usize,
    /// the continuations that compiled with a kept slot
    kept_compiles: HashSet<usize>,
    next_tag: i64,
}

impl Harness {
    fn new(limit: i64, contexts: &[i64]) -> Harness {
        Harness::with_fork(limit, contexts, true)
    }

    fn with_fork(limit: i64, contexts: &[i64], fork_op: bool) -> Harness {
        let clock = Arc::new(FakeClock::at(100.0));
        let config = EngineConfig {
            context: 64,
            bounds_think_cap: false,
            counts_stall: true,
            event_capacity: 32,
            append_op: true,
            fork_op,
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
            long_commands: 0,
            kept_compiles: HashSet::new(),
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
        self.submit_capped(prompt, max_tokens, after, faults, None)
    }

    /// Job n got the last token below its think cap, and nobody answered yet.
    fn at_cap(&self, n: usize) -> bool {
        let t = &self.jobs[n];
        let tokens = t.events.iter().filter(|e| e.get("id").is_some()).count() as i64;
        let ended = t.events.iter().any(|e| matches!(e.get("event").and_then(Value::as_str), Some("done" | "error")));
        !t.left && !ended && t.job.think_cap_value().is_some_and(|cap| cap == tokens && cap < t.max_tokens)
    }

    /// The answer phase of a held job, as the handler sends it.
    fn answer(&mut self, n: usize, extra: i64, max_tokens: i64, strict: bool) -> Option<Arc<SchedJob>> {
        let first = self.jobs[n].job.clone();
        let tag = self.next_tag;
        self.next_tag += 10;
        let mut ids = first.payload.prompt.as_ref().expect("prompt").ids().to_vec();
        ids.extend(self.jobs[n].events.iter().filter_map(|e| int_of(e.get("id"))));
        if !strict {
            *ids.last_mut().expect("a token") += 1;
        }
        ids.extend(vec![tag; extra as usize]);
        let before = self.shared.pending_tokens();
        let held = first.is_held();
        let result = batch_continue(&self.shared, &first, &ids, &request(max_tokens), &SubmitOptions::new());
        let closed = self.shared.closed.is_set() || self.shared.fatal().is_some();
        let Ok(job) = result else {
            assert!(closed || (!held && self.shared.jobs.full()), "the answer of a held job was refused");
            return None;
        };
        assert!(!closed);
        assert_eq!(self.shared.pending_tokens(), before + if held { 0 } else { ids.len() as i64 });
        self.jobs[n].left = true;
        lock(&self.engine).jobs.insert(tag, job.clone());
        self.jobs.push(Tracked {
            job: job.clone(),
            events: vec![],
            left: false,
            tag,
            max_tokens,
            rejected: false,
            dead_end: false,
        });
        Some(job)
    }

    fn submit_capped(
        &mut self,
        prompt: i64,
        max_tokens: i64,
        after: Option<Arc<SchedJob>>,
        faults: (i64, bool, bool),
        think_cap: Option<i64>,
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
            || (after.is_none() && prompt > self.limit - before)
            || self.shared.closed.is_set()
            || self.shared.fatal().is_some();
        let options = SubmitOptions { after, think_cap, ..SubmitOptions::new() };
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

    /// An n > 1 request. Its choices have one prompt, so the engine cannot name the job of an open: jobs has none.
    fn submit_group(&mut self, prompt: i64, max_tokens: i64, n: usize) {
        let tag = self.next_tag;
        self.next_tag += 10;
        let ids = vec![tag; prompt as usize];
        let before = self.shared.pending_tokens();
        let refuse = self.shared.jobs.full()
            || prompt > self.limit - before
            || self.shared.closed.is_set()
            || self.shared.fatal().is_some();
        let requests = vec![request(max_tokens); n];
        let result = batch_submit_choices(&self.shared, &ids, &requests, &SubmitOptions::new(), &mut || false);
        assert_eq!(result.is_err(), refuse);
        assert_eq!(self.shared.pending_tokens(), before + if refuse { 0 } else { prompt }, "one prompt");
        for job in result.unwrap_or_default() {
            self.jobs.push(Tracked {
                job,
                events: vec![],
                left: false,
                tag,
                max_tokens,
                rejected: false,
                dead_end: false,
            });
        }
    }

    fn apply(&mut self, op: &Op) {
        match op {
            Op::Group { prompt, max_tokens, n } => self.submit_group(*prompt, *max_tokens, *n),
            Op::RefuseFork(cold) => {
                let mut engine = lock(&self.engine);
                if *cold {
                    engine.cold_forks = 1;
                } else {
                    engine.busy_forks = 1;
                }
            }
            Op::Open { prompt, max_tokens, pending, rejected, dead_end } => {
                self.submit(*prompt, *max_tokens, None, (*pending, *rejected, *dead_end));
            }
            Op::Think { prompt, cap, max_tokens } => {
                self.submit_capped(*prompt, *max_tokens, None, (0, false, false), Some(*cap));
            }
            Op::Answer { index, extra, max_tokens, strict } => {
                // The handler sees the token of the cap, not the hold. A preemption can end the hold before the answer.
                let held: Vec<usize> = (0..self.jobs.len()).filter(|n| self.at_cap(*n)).collect();
                if !held.is_empty() {
                    self.answer(held[index % held.len()], *extra, *max_tokens, *strict);
                }
            }
            Op::Closed(index) => {
                if !self.jobs.is_empty() {
                    self.jobs[index % self.jobs.len()].job.set_think_cap(None);
                }
            }
            Op::RefuseAppend => lock(&self.engine).refused_appends = 1,
            Op::Preempt => lock(&self.engine).preempt = true,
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
            // Fewer than output_timeout seconds in one case.
            Op::LongCommand if self.long_commands < 8 => {
                self.long_commands += 1;
                self.clock.advance(super::batch::KEEP_SECONDS + 0.5);
                self.round();
            }
            Op::LongCommand => self.round(),
            Op::Continue { index, extra, max_tokens, pending } => {
                if !self.jobs.is_empty() {
                    let n = index % self.jobs.len();
                    let first = self.jobs[n].job.clone();
                    let prompt = (first.ids_len() + extra).min(48);
                    if self.submit(prompt, *max_tokens, Some(first.clone()), (*pending, false, false)).is_some() {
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
                self.batch.serve_held()?;
                self.batch.cancelled()?;
                if let Some(n) = late {
                    self.jobs[n].left = true;
                    self.jobs[n].job.cancel_job();
                }
                loop {
                    let forked = self.batch.fork_siblings()?;
                    if !self.batch.admit()? && !forked {
                        break;
                    }
                }
                self.batch.sync_count();
                self.check_admitted();
                self.check_compiling();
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
                    self.shared.set_fatal_if_unset(WORKER_FAILED);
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
        // Every held slot has a request that a client can still answer, and both sides agree on it.
        if self.failed.is_none() && !self.died {
            for (id, entry) in &b.active {
                let lease = &engine.active[&(*id as i64)];
                assert_eq!(entry.held.is_some(), lease.held, "hold state of request {id}");
                assert!(!lease.held || entry.job.is_held());
            }
            for (n, tracked) in self.jobs.iter().enumerate() {
                let job = &tracked.job;
                assert!(
                    !job.is_held() || b.active.values().any(|e| e.held.is_some() && Arc::ptr_eq(&e.job, job)),
                    "job {} has no slot, but it counts as held",
                    tracked.tag
                );
                // The clock of a case stays below output_timeout until settle() clears the caps.
                let tokens = tracked.events.iter().filter(|e| e.get("id").is_some()).count() as i64;
                assert!(job.think_cap_value().is_none_or(|cap| tokens <= cap), "job {n} decoded past its think cap");
            }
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
        let order: Vec<u64> = b.waiting.iter().map(|j| j.arrival.load(std::sync::atomic::Ordering::Relaxed)).collect();
        assert!(order.is_sorted(), "the queue keeps the arrival order: {order:?}");
        // Admission: the pending tokens are the tokens of the queued turns.
        let queued: i64 = b.waiting.iter().map(|j| j.reserved_tokens()).sum::<i64>()
            + self.shared.jobs.with_items(|q| q.iter().map(|j| j.reserved_tokens()).sum::<i64>());
        assert_eq!(self.shared.pending_tokens(), queued, "pending tokens");
        let load = self.shared.request_load();
        let arriving = self.shared.jobs.with_items(|q| q.iter().map(|j| 1 + j.siblings().len()).sum::<usize>());
        let waiting = b.waiting.len() + b.siblings.len() + b.paused.len() + arriving;
        assert_eq!(load, (b.active.len(), waiting), "HTTP load");
        // FV2-F6: continuations of accepted requests may pass the pending-token and waiting-queue limits,
        // while their tokens still count toward pending and block ordinary new requests over the limit.
        let cont_tokens: i64 = b.waiting.iter().filter(|j| j.after.is_some()).map(|j| j.reserved_tokens()).sum::<i64>()
            + self
                .shared
                .jobs
                .with_items(|q| q.iter().filter(|j| j.after.is_some()).map(|j| j.reserved_tokens()).sum::<i64>());
        assert!(self.shared.pending_tokens() - cont_tokens <= self.limit);
        if b.kept.is_empty() {
            let non_cont_waiting = b.waiting.iter().filter(|j| j.after.is_none()).count();
            assert!(non_cont_waiting <= super::batch::WAITING_LIMIT);
        }
        assert!(b.active.len() <= self.contexts.len());
    }

    /// Work conservation after the admissions: a queued turn that fits a free slot does not wait. A turn in its
    /// compile wait is skipped and blocks nobody (risk 4); a continuation whose first job runs holds the turns behind
    /// it (the Python rule).
    fn check_admitted(&self) {
        let b = &self.batch;
        for job in &b.siblings {
            let leader = job.fork_of.as_ref().and_then(std::sync::Weak::upgrade).expect("a leader");
            let prefills = b.active.values().any(|e| Arc::ptr_eq(&e.job, &leader) && !e.ready);
            // A leader that paused in its prompt runs the prompt again, and its siblings copy it then.
            let paused = b.paused.iter().any(|p| Arc::ptr_eq(&p.job, &leader) && p.generated_tokens.is_empty());
            let waits = b.waiting.iter().any(|j| Arc::ptr_eq(j, &leader));
            assert!(prefills || paused || waits, "a sibling waits for nobody");
        }
        // A preempted request goes first, but one that waits for its answer stops nobody.
        let stopped = b.paused.iter().any(|p| p.job.think_cap_value() != Some(p.generated_tokens.len() as i64));
        // A kept slot waits only for a live continuation, for KEEP_SECONDS or for the limit of its compile at most.
        let now = self.clock.monotonic_now();
        for (first, _, since) in b.kept.values() {
            let follow = first.successor().filter(|f| !f.is_cancelled());
            assert!(follow.is_some(), "a kept slot waits for a continuation that is gone");
            match follow.and_then(|f| b.compile_waits.get(&f.key())) {
                Some((start, _)) => assert!(
                    now - start <= constraint::COMPILE_WAIT_SECONDS + constraint::COMPILE_POLL_SECONDS,
                    "a kept slot outlived the limit of a compile"
                ),
                None => assert!(now - since <= super::batch::KEEP_SECONDS, "a kept slot outlived KEEP_SECONDS"),
            }
        }
        if !stopped && !(b.kv_pool_blocked && !b.active.is_empty()) {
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

    /// A continuation that has the slot of its first job when its grammar compiles does not lose it to the clock.
    fn check_compiling(&mut self) {
        let b = &self.batch;
        for job in b.waiting.iter().filter(|j| !j.is_cancelled() && b.compile_waits.contains_key(&j.key())) {
            // The kept slot is for the newest continuation of its first job.
            let newest = |first: &&Arc<SchedJob>| first.successor().is_some_and(|f| Arc::ptr_eq(&f, job));
            let Some(first) = job.after.as_ref().filter(newest) else { continue };
            if b.kept.contains_key(&first.key()) {
                self.kept_compiles.insert(job.key());
            } else {
                assert!(!self.kept_compiles.contains(&job.key()), "a compiling continuation lost its slot");
            }
        }
    }

    /// The clock runs on until every job has ended; then the end checks.
    fn settle(&mut self) {
        for tracked in &self.jobs {
            tracked.job.set_think_cap(None);
        }
        for _ in 0..2000 {
            let open = self.jobs.iter().any(|t| {
                !t.left
                    && !t
                        .events
                        .iter()
                        .any(|e| matches!(e.get("event").and_then(Value::as_str), Some("done" | "error")))
            });
            let busy = !self.batch.siblings.is_empty()
                || !self.batch.active.is_empty()
                || !self.batch.waiting.is_empty()
                || !self.batch.paused.is_empty()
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
                self.batch.active.is_empty()
                    && self.batch.waiting.is_empty()
                    && self.batch.siblings.is_empty()
                    && self.batch.kept.is_empty(),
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

fn run_case(limit: i64, contexts: &[i64], ops: &[Op], death_at: Option<usize>, fork: bool) {
    let mut h = Harness::with_fork(limit, contexts, fork);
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
        fork in any::<bool>(),
    ) {
        run_case(limit, &MIXED, &ops, death_at, fork);
    }

    /// One slot class, with continuations (kept slots).
    #[test]
    fn scheduler_state_invariants_with_continuations(
        limit in prop_oneof![2 => Just(1_000_000i64), 1 => 40i64..=120],
        ops in prop::collection::vec(op_strategy(), 1..60),
        death_at in prop::option::weighted(0.2, 0usize..60),
        fork in any::<bool>(),
    ) {
        run_case(limit, &UNIFORM, &ops, death_at, fork);
    }

    /// Mixed slot classes (--short-streams), with continuations (kept slots): matches engine FreeSlot and never
    /// starves (every non-left job finishes when settle() advances the clock past KEEP_SECONDS).
    #[test]
    fn scheduler_state_invariants_mixed_with_continuations(
        limit in prop_oneof![2 => Just(1_000_000i64), 1 => 40i64..=120],
        ops in prop::collection::vec(op_strategy(), 1..60),
        death_at in prop::option::weighted(0.2, 0usize..60),
        fork in any::<bool>(),
    ) {
        run_case(limit, &MIXED, &ops, death_at, fork);
    }
}

/// Two continuations of one job, and both grammars compile. The kept slot is for the newest one, so the other one opens as
/// a usual request.
#[test]
fn an_older_continuation_does_not_wait_for_the_kept_slot() {
    let open = Op::Open { prompt: 1, max_tokens: 5, pending: 0, rejected: false, dead_end: false };
    let next = |index, pending| Op::Continue { index, extra: 1, max_tokens: 1, pending };
    run_case(1_000_000, &MIXED, &[open, Op::Tick(1), next(0, 1), next(0, 2)], None, false);
}

/// Two continuations outgrow their short slots, and only one full slot exists. The first one has it while its grammar
/// compiles, so the other one must not take it.
#[test]
fn a_continuation_does_not_take_the_slot_of_one_that_compiles() {
    let open = |prompt| Op::Open { prompt, max_tokens: 1, pending: 0, rejected: false, dead_end: false };
    let next = |index, extra, max_tokens, pending| Op::Continue { index, extra, max_tokens, pending };
    let think = Op::Think { prompt: 1, cap: 1, max_tokens: 2 };
    let ops = [open(27), open(26), Op::Tick(1), think, next(1, 6, 2, 0), next(0, 4, 3, 1)];
    run_case(1_000_000, &MIXED, &ops, None, false);
}

/// The prompt rows that the engine ran for a request: its prefill commands less the ones that ran no row.
fn prefills(h: &Harness) -> usize {
    h.link.ops().iter().filter(|op| *op == "prefill").count()
}

#[test]
fn a_group_runs_its_prompt_once() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit_group(12, 5, 3);
    h.settle();
    assert_eq!(lock(&h.engine).forks, 2);
    // Three chunks of the leader, and one command without a row for each fork.
    assert_eq!(prefills(&h), 5);
}

/// More choices than free slots: the last ones open later, and no choice is lost.
#[test]
fn a_group_without_enough_slots_ends_all_its_choices() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit(8, 9, None, (0, false, false)).expect("peer");
    h.round();
    h.submit_group(12, 5, 3);
    h.settle();
    assert_eq!((h.jobs.len(), lock(&h.engine).forks), (4, 1));
}

/// Two groups that together need more slots than the engine has: each one goes on, and neither waits for the other.
#[test]
fn two_groups_on_too_few_slots_end_all_their_choices() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit(8, 6, None, (0, false, false)).expect("peer");
    h.round();
    h.submit_group(12, 5, 3);
    h.submit_group(12, 5, 3);
    h.settle();
    assert_eq!(h.jobs.len(), 7);
}

/// The rounds until a request opens that waits for the large slot while requests for the small slots keep coming.
fn rounds_until_old_job_opens(n: usize, max_tokens: i64, fork: bool) -> Option<usize> {
    let mut h = Harness::with_fork(1_000_000, &[64, 16, 16], fork);
    h.submit(40, 20, None, (0, false, false)).expect("the large slot");
    for _ in 0..12 {
        h.round();
    }
    h.submit(40, 5, None, (0, false, false)).expect("the old job");
    h.round();
    (0..800).find(|_| {
        if h.batch.waiting.len() + h.batch.siblings.len() + h.shared.jobs.qsize() < 2 {
            h.submit_group(4, max_tokens, n);
        }
        h.round();
        !h.jobs[1].events.is_empty()
    })
}

/// The siblings that open as ordinary requests keep the place of their request.
#[test]
fn a_stream_of_groups_does_not_starve_an_older_request() {
    for (n, max_tokens) in [(2, 6), (3, 2), (3, 6), (3, 12)] {
        for fork in [true, false] {
            let rounds = rounds_until_old_job_opens(n, max_tokens, fork);
            assert!(rounds.is_some_and(|r| r < 200), "n={n} max_tokens={max_tokens} fork={fork}: {rounds:?}");
        }
    }
}

/// An older request that cannot open yet (its grammar compiles) keeps one slot. The siblings fork into the others.
#[test]
fn a_request_that_waits_does_not_stop_forks_into_other_slots() {
    for (contexts, n) in [(&[64; 8][..], 4), (&[64; 3][..], 2)] {
        let mut h = Harness::with_fork(1_000_000, contexts, true);
        h.submit(4, 4, None, (3, false, false)).expect("the grammar compiles");
        h.submit_group(20, 6, n);
        h.settle();
        assert_eq!(lock(&h.engine).forks, n - 1, "{} slots", contexts.len());
    }
}

/// The pool refuses the fork of a sibling while an older request waits. The sibling goes behind that request.
#[test]
fn a_refused_fork_stays_behind_an_older_request() {
    let mut h = Harness::with_fork(1_000_000, &[64, 16, 16, 16], true);
    h.submit(40, 12, None, (0, false, false)).expect("the large slot");
    h.round();
    let old = h.submit(40, 5, None, (0, false, false)).expect("the old job");
    lock(&h.engine).busy_forks = 1;
    h.submit_group(4, 6, 3);
    let mut behind = false;
    while h.jobs[1].events.is_empty() {
        h.round(); // Each round checks the order and the pending tokens.
        behind |= h.batch.waiting.len() > 1 && Arc::ptr_eq(&h.batch.waiting[0], &old);
    }
    assert!(behind && lock(&h.engine).busy_forks == 0);
    h.settle();
}

/// The donor leaves right after the forks. Its children go on.
#[test]
fn a_cancelled_leader_does_not_stop_its_siblings() {
    for early in [true, false] {
        let mut h = Harness::new(1_000_000, &UNIFORM);
        h.submit_group(12, 6, 3);
        while h.jobs[0].events.is_empty() {
            h.round();
        }
        if !early {
            h.round();
            assert_eq!(h.batch.active.len(), 3);
        }
        h.jobs[0].left = true;
        h.jobs[0].job.cancel_job();
        h.settle();
        assert_eq!(lock(&h.engine).forks, if early { 0 } else { 2 }, "early={early}");
    }
}

#[test]
fn a_client_that_leaves_ends_each_choice_in_one_pass() {
    for rounds in 0..8 {
        let mut h = Harness::new(1_000_000, &UNIFORM);
        h.submit(4, 4, None, (0, false, false)).expect("peer");
        h.submit_group(12, 40, 4);
        for _ in 0..rounds {
            h.round();
        }
        for tracked in &mut h.jobs[1..] {
            tracked.left = true;
            tracked.job.cancel_job();
        }
        h.round();
        let b = &h.batch;
        assert!(b.siblings.is_empty() && b.waiting.is_empty(), "rounds={rounds}");
        assert!(b.active.values().all(|e| Arc::ptr_eq(&e.job, &h.jobs[0].job)), "rounds={rounds}");
        h.settle();
    }
}

/// The engine preempts a choice of the group. It resumes and ends with the same tokens.
#[test]
fn a_preempted_choice_resumes() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit_group(12, 9, 3);
    while h.batch.active.len() < 3 {
        h.round();
    }
    lock(&h.engine).preempt = true;
    while h.batch.paused.is_empty() {
        h.round();
    }
    h.settle();
}

/// The continuation of a held slot runs only the last output token and the new tokens: no close, no open.
#[test]
fn an_answer_goes_on_in_the_held_slot() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit_capped(30, 12, None, (0, false, false), Some(5)).expect("first");
    while !h.jobs[0].job.is_held() {
        h.round();
    }
    assert_eq!(h.jobs[0].events.len(), 5);
    let peer = h.submit(3, 6, None, (0, false, false)).expect("peer");
    // For CAP_HOLD_SECONDS, the device waits for the answer of the capped job.
    h.clock.advance(super::batch::CAP_HOLD_SECONDS);
    for _ in 0..20 {
        h.round();
    }
    assert!(!h.batch.running(&peer), "a held slot stops the other slots");
    assert_eq!(h.jobs[1].events.iter().filter(|e| e.get("id").is_some()).count(), 6);
    let sent = h.link.ops().len();
    let follow = h.answer(0, 3, 4, true).expect("answer");
    h.settle();
    let ops = h.link.ops().split_off(sent);
    assert_eq!(ops.iter().filter(|op| *op == "append").count(), 1);
    assert!(!ops.iter().any(|op| op == "open" || op == "close"), "{ops:?}");
    // 34 live rows, then the last token and 3 new ones in one chunk.
    assert_eq!(follow.turn_get("opened_cached").and_then(|v| int_of(Some(&v))), Some(34));
    assert_eq!(ops.iter().filter(|op| *op == "prefill").count(), 1);
    assert_eq!(h.batch.slot_lru.stats().opens, 2);
}

/// A full KV pool takes the held slot. The answer then opens a new request, and the first job decodes no token more.
#[test]
fn an_answer_after_a_preempted_hold_opens_again() {
    let mut h = Harness::new(1_000_000, &UNIFORM);
    h.submit(3, 30, None, (0, false, false)).expect("peer");
    h.round();
    h.submit_capped(30, 12, None, (0, false, false), Some(2)).expect("first");
    while !h.jobs[1].job.is_held() {
        h.round();
    }
    h.clock.advance(super::batch::CAP_HOLD_SECONDS);
    lock(&h.engine).preempt = true;
    while h.batch.paused.is_empty() {
        h.round();
    }
    assert_eq!(lock(&h.engine).preemptions_of_holds, 1);
    for _ in 0..5 {
        h.round();
    }
    assert_eq!(h.jobs[1].events.len(), 2, "no token after the cap");
    let sent = h.link.ops().len();
    let follow = h.answer(1, 3, 4, true).expect("answer");
    h.settle();
    let ops = h.link.ops().split_off(sent);
    assert_eq!(ops.iter().filter(|op| *op == "open").count(), 1);
    assert!(!ops.iter().any(|op| op == "append"), "{ops:?}");
    let answer = h.jobs.iter().find(|t| Arc::ptr_eq(&t.job, &follow)).expect("tracked");
    assert_eq!(answer.events.iter().filter(|e| e.get("id").is_some()).count(), 4);
}

/// Refused, rewritten and late answers use the usual path, and no slot is lost.
#[test]
fn an_answer_that_cannot_append_opens_again() {
    for case in ["refused", "rewritten", "lifted", "cancelled"] {
        let mut h = Harness::new(1_000_000, &UNIFORM);
        h.submit_capped(8, 12, None, (0, false, false), Some(2)).expect("first");
        while !h.jobs[0].job.is_held() {
            h.round();
        }
        match case {
            "refused" => lock(&h.engine).refused_appends = 1,
            // The client does not answer the hold in time.
            "lifted" => h.clock.advance(31.0),
            _ => {}
        }
        let follow = h.answer(0, 3, 4, case != "rewritten").expect("answer");
        if case == "lifted" {
            // The worker lifts the hold before it reads the queue.
            let queued = lock(&h.shared.appends).pop_front().expect("queued");
            assert!(h.batch.serve_held().unwrap());
            assert!(!h.jobs[0].job.is_held());
            lock(&h.shared.appends).push_back(queued);
        }
        if case == "cancelled" {
            follow.cancel_job();
            h.jobs[1].left = true;
        }
        h.settle();
        assert_eq!(lock(&h.engine).appends, 0, "{case}");
        assert_eq!(h.batch.slot_lru.stats().opens, if case == "cancelled" { 1 } else { 2 }, "{case}");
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
