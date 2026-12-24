//! The engine side of the batch-v1 protocol: leases on slots, a full KV pool that pauses the newest lease, forks, holds
//! and appends. It records each command that breaks the protocol.
use super::model::{mix, Script};
use crucible_server::sched::lines::int_of;
use crucible_server::{dict, Value};
use std::collections::{HashMap, HashSet};

const PENDING: &str = "constraint_pending: the grammar is not compiled yet";
const BUSY: &str = "kv_pool_busy: unified KV pool active pages full";
pub const ROWS: i64 = 256;
const GRID: i64 = 64;

struct Lease {
    seed: u64,
    ids: Vec<i64>,
    prompt: i64,
    max_tokens: i64,
    count: i64,
    cursor: i64,
    generation: i64,
    slot: usize,
    pause_at: Option<i64>,
    held: bool,
    /// The forks that the open announced.
    children: i64,
}

/// A lease that the pool paused.
struct Paused {
    ids: Vec<i64>,
    /// The ends of leases before the last answer about this lease.
    ends: usize,
    /// The scheduler kept a slot for a continuation. The return of that slot is an end too.
    kept: bool,
}

#[derive(Default)]
pub struct Counts {
    pub pauses: usize,
    pub paused_holds: usize,
    pub resumes: usize,
    pub forks: usize,
    pub appends: usize,
    pub refused: usize,
    pub marked: usize,
}

/// One open: its prompt and its cache breakpoints.
pub struct Opened {
    pub ids: Vec<i64>,
    pub breakpoints: Vec<i64>,
}

#[derive(Default)]
pub struct Engine {
    contexts: Vec<i64>,
    active: HashMap<i64, Lease>,
    paused: HashMap<u64, Paused>,
    generation: i64,
    ends: usize,
    pub scripts: HashMap<u64, Script>,
    /// The length of the first prompt of each request.
    base: HashMap<u64, usize>,
    /// Opens that wait for a grammar, by request.
    pub pending: HashMap<u64, i64>,
    pub busy_opens: usize,
    pub refused_appends: usize,
    pub cold_forks: usize,
    pub busy_forks: usize,
    /// The next pass finds the pool full.
    pub preempt: bool,
    /// The pool paused a lease, and no page came back since then.
    full: bool,
    pub violations: Vec<String>,
    pub counts: Counts,
    pub opens: Vec<Opened>,
}

fn ints(value: Option<&Value>) -> Vec<i64> {
    value.and_then(Value::as_list).map(|l| l.iter().filter_map(|v| int_of(Some(v))).collect()).unwrap_or_default()
}

fn end(op: &str) -> Value {
    Value::Dict(dict! {"event" => "batch_end", "op" => op})
}

fn refusal(text: &str) -> Value {
    Value::Dict(dict! {"event" => "error", "error" => text, "recoverable" => true})
}

impl Engine {
    pub fn new(contexts: Vec<i64>) -> Engine {
        Engine { contexts, ..Engine::default() }
    }

    pub fn idle(&self) -> bool {
        self.active.is_empty()
    }

    /// The scheduler can give a kept slot back in this pass, so its end comes later than the close of the lease.
    pub fn kept_slot_returns(&mut self) {
        self.paused.values_mut().for_each(|p| p.kept = true);
        self.full = false;
    }

    /// A client left, so the scheduler tries the queue again.
    pub fn queue_moves(&mut self) {
        self.full = false;
    }

    fn lease_ends(&mut self) {
        self.ends += 1;
        self.full = false;
    }

    fn violation(&mut self, text: String) {
        self.violations.push(text);
    }

    fn advance(&mut self, id: i64, op: &str, events: &mut Vec<Value>) {
        let Some(lease) = self.active.get_mut(&id).filter(|lease| !lease.held) else {
            return self.violation(format!("{op} of request {id}, which has no running lease"));
        };
        let script = &self.scripts[&lease.seed];
        let token = script.next(&lease.ids[self.base[&lease.seed]..]);
        let stopped = script.is_stop(token);
        lease.ids.push(token);
        lease.count += 1;
        let generation = lease.generation;
        events.push(Value::Dict(
            dict! {"event" => "token", "request_id" => id, "slot_generation" => generation, "id" => token},
        ));
        if stopped || lease.count == lease.max_tokens {
            events.push(Value::Dict(dict! {
                "event" => "done", "request_id" => id, "slot_generation" => generation,
                "prompt_tokens" => lease.prompt, "completion_tokens" => lease.count,
                "finish_reason" => if stopped { "stop" } else { "length" },
                "prefill_seconds" => 0i64, "decode_seconds" => 0i64,
            }));
            self.active.remove(&id);
            self.lease_ends();
        } else if lease.pause_at == Some(lease.count) {
            lease.held = true;
            events.push(Value::Dict(dict! {"event" => "held", "request_id" => id, "slot_generation" => generation}));
        }
    }

    fn append(&mut self, id: i64, request: Option<&Value>, events: &mut Vec<Value>) {
        let Some(lease) = self.active.get_mut(&id).filter(|lease| lease.held) else {
            return self.violation(format!("append of request {id}, which is not held"));
        };
        let Some(request) = request else {
            (lease.held, lease.pause_at) = (false, None);
            return;
        };
        if self.refused_appends > 0 {
            self.refused_appends -= 1;
            self.counts.refused += 1;
            events.push(refusal(BUSY));
            return;
        }
        let ids = ints(request.get("ids"));
        let max_tokens = int_of(request.get("max_tokens")).unwrap_or(0);
        let context = self.contexts[lease.slot];
        if ids.len() <= lease.ids.len() || !ids.starts_with(&lease.ids) || ids.len() as i64 + max_tokens - 1 > context {
            return self.violation(format!("append to request {id} does not extend its slot"));
        }
        let live = lease.ids.len() as i64 - 1;
        (lease.prompt, lease.ids, lease.max_tokens) = (ids.len() as i64, ids, max_tokens);
        (lease.count, lease.cursor, lease.held, lease.pause_at) = (0, live, false, None);
        self.counts.appends += 1;
        events.push(Value::Dict(dict! {
            "event" => "opened", "request_id" => id, "slot_generation" => lease.generation,
            "slot_context" => context, "cached_tokens" => live,
        }));
    }

    /// The rows that a fork starts with, or None when the pool is full.
    fn fork(&mut self, id: i64, donor: i64, ids: &[i64]) -> Option<i64> {
        let ready = |l: &Lease| {
            l.count == 1 && l.cursor == l.prompt && !l.held && l.children > 0 && l.ids[..l.prompt as usize] == *ids
        };
        match self.active.get_mut(&donor).filter(|lease| ready(lease)) {
            Some(lease) => lease.children -= 1,
            None => self.violation(format!("fork {id} of request {donor}, which cannot give its prompt")),
        }
        if self.busy_forks > 0 {
            self.busy_forks -= 1;
            return None;
        }
        if self.cold_forks > 0 {
            self.cold_forks -= 1;
            return Some(0);
        }
        self.counts.forks += 1;
        Some(ids.len() as i64)
    }

    /// A paused lease comes back only after another lease gave its pages back, or when it is alone.
    fn check_resume(&mut self, seed: u64, ids: &[i64]) {
        let Some(paused) = self.paused.get(&seed).filter(|p| p.ids == ids) else { return };
        if !paused.kept && !self.active.is_empty() && paused.ends == self.ends {
            self.violation(format!("request seed {seed} came back while the leases that filled the pool still run"));
        }
        self.counts.resumes += 1;
    }

    fn check_breakpoints(&mut self, seed: u64, ids: &[i64], marks: &[i64]) {
        let inside = marks.iter().all(|m| *m > 0 && *m < ids.len() as i64 && m % GRID == 0);
        if !inside || !marks.is_sorted_by(|a, b| a < b) || marks.len() > 16 {
            self.violation(format!("request seed {seed} has cache breakpoints {marks:?} in {} tokens", ids.len()));
        }
        self.counts.marked += usize::from(!marks.is_empty());
    }

    fn open(&mut self, id: i64, command: &Value) -> Value {
        let null = Value::Null;
        let request = command.get("request").unwrap_or(&null);
        let ids = ints(request.get("ids"));
        let seed = int_of(request.get("seed")).unwrap_or(0) as u64;
        let max_tokens = int_of(request.get("max_tokens")).unwrap_or(0);
        if self.full && !self.active.is_empty() && !self.base.contains_key(&seed) {
            self.violation(format!("new request seed {seed} opened while the pool is full"));
        }
        self.base.entry(seed).or_insert(ids.len());
        self.check_resume(seed, &ids);
        if let Some(left) = self.pending.get_mut(&seed).filter(|left| **left > 0) {
            *left -= 1;
            return refusal(PENDING);
        }
        let mut cached = 0;
        let mut busy = !self.active.is_empty() && self.busy_opens > 0;
        self.busy_opens -= usize::from(busy);
        if let Some(donor) = int_of(command.get("fork_from")).filter(|_| !busy) {
            let rows = self.fork(id, donor, &ids);
            busy = rows.is_none();
            cached = rows.unwrap_or(0);
        }
        if busy {
            self.counts.refused += 1;
            if let Some(paused) = self.paused.get_mut(&seed) {
                paused.ends = self.ends;
            }
            return refusal(BUSY);
        }
        let need = ids.len() as i64 + max_tokens - 1;
        let used: HashSet<usize> = self.active.values().map(|l| l.slot).collect();
        let slot = (0..self.contexts.len()).find(|s| !used.contains(s) && self.contexts[*s] >= need);
        let Some(slot) = slot.filter(|_| !self.active.contains_key(&id)) else {
            self.violation(format!("open of request {id} (needs {need}) without a free slot"));
            return refusal("no free sequence slot holds this request");
        };
        let breakpoints = ints(request.get("cache_breakpoints"));
        self.check_breakpoints(seed, &ids, &breakpoints);
        self.opens.push(Opened { ids: ids.clone(), breakpoints });
        self.paused.remove(&seed);
        self.full = false;
        self.generation += 1;
        self.active.insert(
            id,
            Lease {
                seed,
                prompt: ids.len() as i64,
                ids,
                max_tokens,
                count: 0,
                cursor: cached,
                generation: self.generation,
                slot,
                pause_at: int_of(request.get("pause_at")),
                held: false,
                children: int_of(command.get("fork_children")).unwrap_or(0),
            },
        );
        Value::Dict(dict! {
            "event" => "opened", "request_id" => id, "slot_generation" => self.generation,
            "slot_context" => self.contexts[slot], "cached_tokens" => cached,
        })
    }

    /// The pool is full: the newest lease loses its pages.
    fn pause_newest(&mut self, events: &mut Vec<Value>) {
        if self.active.len() < 2 || !std::mem::take(&mut self.preempt) {
            return;
        }
        let Some(id) = self.active.iter().max_by_key(|(_, l)| l.generation).map(|(id, _)| *id) else { return };
        let Some(lease) = self.active.remove(&id) else { return };
        self.full = true;
        self.counts.pauses += 1;
        self.counts.paused_holds += usize::from(lease.held);
        events.push(Value::Dict(dict! {
            "event" => "paused", "request_id" => id, "slot_generation" => lease.generation, "reason" => "kv_pool_lifo",
        }));
        self.paused.insert(lease.seed, Paused { ids: lease.ids, ends: self.ends, kept: false });
    }

    fn prefill(&mut self, id: i64) -> Vec<Value> {
        let Some(lease) = self.active.get_mut(&id).filter(|lease| lease.count == 0) else {
            self.violation(format!("prefill of request {id}, which has no prompt to run"));
            return vec![end("prefill")];
        };
        let mut events = vec![];
        lease.cursor = (lease.cursor + ROWS).min(lease.prompt);
        let cursor = lease.cursor;
        if cursor == lease.prompt {
            self.advance(id, "prefill", &mut events);
        }
        events.push(Value::Dict(dict! {"event" => "batch_end", "op" => "prefill", "cursor" => cursor}));
        events
    }

    pub fn respond(&mut self, command: &Value) -> Vec<Value> {
        let op = command.get("op").and_then(Value::as_str).unwrap_or("");
        let id = int_of(command.get("request_id")).unwrap_or(-1);
        let mut events = vec![];
        match op {
            "ping" => {}
            "open" => events.push(self.open(id, command)),
            "append" => self.append(id, command.get("request"), &mut events),
            "prefill" => return self.prefill(id),
            "close" => match self.active.remove(&id) {
                Some(_) => self.lease_ends(),
                None => self.violation(format!("close of request {id}, which holds no lease")),
            },
            // A draft window publishes up to four tokens, and stops at a hold or an end.
            "spec_step" => {
                for _ in 0..1 + mix(id as u64, self.generation as u64) % 4 {
                    if self.active.get(&id).is_some_and(|lease| !lease.held) {
                        self.advance(id, op, &mut events);
                    }
                }
                self.pause_newest(&mut events);
            }
            "step" | "verify_step" => {
                for id in ints(command.get("request_ids")) {
                    self.advance(id, op, &mut events);
                }
                self.pause_newest(&mut events);
            }
            other => self.violation(format!("unexpected op {other}")),
        }
        events.push(end(op));
        events
    }
}
