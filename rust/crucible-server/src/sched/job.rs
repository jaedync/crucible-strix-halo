//! server/backend.py: Job. One engine request: its payload, its bounded client event queue, its cancel flag, and the
//! scheduler's turn record (metrics.new_turn).
use super::lines;
use super::payload::{Payload, Prompt};
use super::sync::{lock, BoundedQueue, Event};
use crate::error::Res;
use crate::traits::{JobPhase, JobProgress};
use crucible_chat::{Dict, Value};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// The pixel files of one image request (server/pixel_files.py PixelFiles). remove() is idempotent.
pub trait PixelFiles: Send + Sync {
    fn paths(&self) -> Vec<String>;
    fn remove(&self);
    /// The same files for one more job. They stay until each owner removed them. None: write new files.
    fn share(&self) -> Option<Box<dyn PixelFiles>> {
        None
    }
}

/// Match ConfidenceTracker::Summary, including its partial first window. A job survives a pool
/// pause and replay, so its window must not live on a replaceable GPU slot.
const CONFIDENCE_WINDOW: usize = 128;
const REFRESH_INTERVAL: usize = 1024;

#[derive(Default)]
struct ConfidenceWindow {
    rows: std::collections::VecDeque<f64>,
    sum: f64,
    since_refresh: usize,
    minimum: Option<f64>,
    incomplete: bool,
}

impl ConfidenceWindow {
    fn record(&mut self, score: Option<f64>) -> f64 {
        let Some(value) = score.filter(|v| v.is_finite() && *v > 0.0 && *v <= f32::MAX as f64) else {
            self.incomplete = true;
            return 0.0;
        };
        if self.incomplete {
            return 0.0;
        }
        if self.rows.len() == CONFIDENCE_WINDOW {
            self.sum -= self.rows.pop_front().expect("full confidence window");
        }
        self.rows.push_back(value);
        self.sum += value;
        self.since_refresh += 1;
        if self.since_refresh == REFRESH_INTERVAL {
            // Bound cancellation drift without losing earlier minima across scheduler pauses.
            self.sum = self.rows.iter().sum();
            self.since_refresh = 0;
        }
        let mean = self.sum / self.rows.len() as f64;
        if self.rows.len() == CONFIDENCE_WINDOW {
            self.minimum = Some(mean.min(self.minimum.unwrap_or(mean)));
        }
        self.minimum.unwrap_or(mean)
    }
}

/// server/backend.py: Job
pub struct SchedJob {
    confidence: Option<Box<Mutex<ConfidenceWindow>>>,
    pub payload: Payload,
    pub events: BoundedQueue<Value>,
    pub cancelled: Event,
    pub turn: Mutex<Dict>,
    pub(super) muse: Option<Box<Mutex<crate::metrics_load::muse::Counter>>>,
    /// A think-cap continuation names the job whose end state it resumes (job.after).
    pub after: Option<Arc<SchedJob>>,
    /// That job names it (job.successor). Weak: the continuation holds its first job, not the other way round. A
    /// successor that nobody holds any more can never open, so it reads as cancelled (see successor_cancelled).
    successor: Mutex<Option<Weak<SchedJob>>>,
    pub pixels: Option<Box<dyn PixelFiles>>,
    think_cap: Mutex<Option<i64>>,
    /// The engine holds this request at its think cap. The worker sets it before the client sees the last token.
    held: AtomicBool,
    pub bounded_at: Option<i64>,
    pub markers: [i64; 3],
    pub tool_seqs: Option<(Vec<i64>, Vec<i64>)>,
    /// The first choice of the same n > 1 request (fork.rs). Weak: the leader holds its siblings until the worker
    /// takes them.
    pub(super) fork_of: Option<Weak<SchedJob>>,
    siblings: Mutex<Vec<Arc<SchedJob>>>,
    /// The place of the request in the order in which the worker took the requests. A group has one place.
    pub(super) arrival: AtomicU64,
    /// True when the loaded engine runs fresh prompt prefill with native experts (`think_moe_start` ready).
    pub native_think_prefill: bool,
    pub tool_match: Mutex<usize>,
    session_key: AtomicU64,
    /// Nonzero only for a warm estimate that can be corrected once at open.
    pub(super) pd_threshold: AtomicUsize,
    pub(super) pd_lease: Mutex<Option<Box<super::pd::Lease>>>,
    /// The ID of the request in the list, in the log lines and in a cancel (SubmitOptions::request_id).
    request_id: Option<u64>,
    /// The first open of the job uses request_id as the engine ID too. 0: that open is done.
    unused_id: AtomicU64,
    /// What GET /v1/requests shows. The worker writes these two, and the HTTP threads read them without a lock.
    phase: AtomicU8,
    prefilled: AtomicI64,
    /// Effective wire `cache_control` sent on the latest open (captures PD `"refresh"` overrides across resume).
    wire_cache_control: Mutex<Option<String>>,
    /// The client did not ask for the constraint of the payload, so the job can open without it.
    implicit_constraint: bool,
    constraint_dropped: AtomicBool,
}

/// Options of a new job (the dataclass fields that a caller sets).
pub struct JobParts {
    pub(super) muse_chat: bool,
    pub payload: Dict,
    pub capacity: usize,
    pub turn: Dict,
    pub after: Option<Arc<SchedJob>>,
    pub pixels: Option<Box<dyn PixelFiles>>,
    pub think_cap: Option<i64>,
    pub bounded_at: Option<i64>,
    pub markers: [i64; 3],
    pub tool_seqs: Option<(Vec<i64>, Vec<i64>)>,
    pub native_think_prefill: bool,
    pub(super) fork_of: Option<Weak<SchedJob>>,
    pub request_id: Option<u64>,
    pub(super) implicit_constraint: bool,
}

impl JobParts {
    pub fn new(payload: Dict, now: f64) -> JobParts {
        JobParts {
            muse_chat: false,
            payload,
            capacity: 32,
            turn: lines::new_turn_at(Value::Null, now),
            after: None,
            pixels: None,
            think_cap: None,
            bounded_at: None,
            markers: lines::MARKERS,
            tool_seqs: None,
            native_think_prefill: false,
            fork_of: None,
            request_id: None,
            implicit_constraint: false,
        }
    }
}

impl SchedJob {
    pub fn from_parts(parts: JobParts) -> Arc<SchedJob> {
        Self::with_prompt(parts, None)
    }

    pub(super) fn with_prompt(mut parts: JobParts, prompt: Option<Prompt>) -> Arc<SchedJob> {
        let tool_match = lines::int_of(parts.payload.get("tool_match_len")).unwrap_or(0) as usize;
        let confidence = (lines::int_of(parts.payload.get("crucible_confidence")) == Some(1)).then(Box::default);
        let muse = parts.muse_chat.then(|| {
            let counter = crate::metrics_load::muse::Counter::new(&mut parts.turn);
            Box::new(Mutex::new(counter))
        });
        let job = Arc::new(SchedJob {
            confidence,
            payload: Payload { fields: parts.payload, prompt },
            events: BoundedQueue::new(parts.capacity),
            cancelled: Event::new(),
            muse,
            turn: Mutex::new(parts.turn),
            after: parts.after,
            successor: Mutex::new(None),
            pixels: parts.pixels,
            think_cap: Mutex::new(parts.think_cap),
            held: AtomicBool::new(false),
            bounded_at: parts.bounded_at,
            markers: parts.markers,
            tool_seqs: parts.tool_seqs,
            fork_of: parts.fork_of,
            siblings: Mutex::new(vec![]),
            arrival: AtomicU64::new(0),
            native_think_prefill: parts.native_think_prefill,
            tool_match: Mutex::new(tool_match),
            session_key: AtomicU64::new(0),
            pd_threshold: AtomicUsize::new(0),
            pd_lease: Mutex::new(None),
            request_id: parts.request_id,
            unused_id: AtomicU64::new(parts.request_id.unwrap_or(0)),
            phase: AtomicU8::new(JobPhase::Waiting as u8),
            prefilled: AtomicI64::new(0),
            wire_cache_control: Mutex::new(None),
            implicit_constraint: parts.implicit_constraint,
            constraint_dropped: AtomicBool::new(false),
        });
        if let Some(first) = &job.after {
            *lock(&first.successor) = Some(Arc::downgrade(&job));
        }
        job
    }

    pub(super) fn has_implicit_constraint(&self) -> bool {
        self.implicit_constraint && !self.constraint_dropped()
    }

    /// Each later open goes without the implicit constraint. False: the job has none, so a refusal is final.
    pub(super) fn drop_implicit_constraint(&self) -> bool {
        self.implicit_constraint && !self.constraint_dropped.swap(true, Ordering::Relaxed)
    }

    /// A continuation and a sibling go without the implicit constraint too. Their first job wrote output without it.
    pub(super) fn constraint_dropped(&self) -> bool {
        self.constraint_dropped.load(Ordering::Relaxed)
            || self.implicit_constraint
                && [self.after.clone(), self.leader()].iter().flatten().any(|first| first.constraint_dropped())
    }

    /// The payload of the next open or append, if it differs from the payload of the job.
    pub(super) fn bare_payload(&self) -> Option<Payload> {
        self.constraint_dropped().then(|| self.payload.without_constraint())
    }

    /// Job(payload) with the defaults (a test job).
    pub fn new(payload: Dict) -> Arc<SchedJob> {
        Self::from_parts(JobParts::new(payload, crate::pyval::monotonic()))
    }

    /// id(job): the key of the owned_jobs, kept, staging and compile_waits maps.
    pub fn key(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as usize
    }

    /// job.successor
    pub fn successor(&self) -> Option<Arc<SchedJob>> {
        lock(&self.successor).as_ref().and_then(Weak::upgrade)
    }

    /// job.successor is not None (also a successor that nobody holds any more).
    pub fn has_successor(&self) -> bool {
        lock(&self.successor).is_some()
    }

    /// first.successor = job (a test links a job that it never submits).
    pub fn set_successor(&self, job: &Arc<SchedJob>) {
        *lock(&self.successor) = Some(Arc::downgrade(job));
    }

    pub(super) fn set_siblings(&self, siblings: Vec<Arc<SchedJob>>) {
        *lock(&self.siblings) = siblings;
    }

    pub(super) fn siblings(&self) -> Vec<Arc<SchedJob>> {
        lock(&self.siblings).clone()
    }

    pub(super) fn take_siblings(&self) -> Vec<Arc<SchedJob>> {
        std::mem::take(&mut *lock(&self.siblings))
    }

    /// The queue tokens that this job reserves. The leader of an n > 1 request reserves the one shared prompt.
    pub(super) fn reserved_tokens(&self) -> i64 {
        if self.fork_of.is_some() {
            0
        } else {
            self.ids_len()
        }
    }

    pub fn think_cap_value(&self) -> Option<i64> {
        *lock(&self.think_cap)
    }

    pub fn set_think_cap(&self, cap: Option<i64>) {
        *lock(&self.think_cap) = cap;
    }

    pub(super) fn request_id(&self) -> Option<u64> {
        self.request_id
    }

    pub(super) fn take_unused_id(&self) -> Option<u64> {
        match self.unused_id.swap(0, Ordering::Relaxed) {
            0 => None,
            id => Some(id),
        }
    }

    fn show(&self, phase: JobPhase) {
        self.phase.store(phase as u8, Ordering::Relaxed);
    }

    /// The job has no engine slot, or no longer has one. Its next slot starts the prompt again.
    pub(super) fn show_waiting(&self) {
        self.show_prefilled(0);
        self.show(JobPhase::Waiting);
    }

    pub(super) fn show_admitted(&self, prefilled: i64) {
        self.show_prefilled(prefilled);
        self.show(JobPhase::Prefilling);
    }

    pub(super) fn show_prefilled(&self, rows: i64) {
        self.prefilled.store(rows, Ordering::Relaxed);
    }

    pub(super) fn show_decoding(&self) {
        self.show(JobPhase::Decoding);
    }

    pub(super) fn show_ended(&self) {
        self.show(JobPhase::Ended);
    }

    pub(super) fn is_held(&self) -> bool {
        self.held.load(Ordering::Acquire)
    }

    pub(super) fn set_held(&self, held: bool) {
        self.held.store(held, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.is_set()
    }

    pub fn cancel_job(&self) {
        self.cancelled.set();
    }

    pub(super) fn note_confidence(&self, turn: &mut Dict, event: &Dict) {
        if let Some(window) = &self.confidence {
            let value = lock(window).record(crate::pyval::as_f64(event.get("tok_conf")));
            turn.insert("min_win_conf".into(), Value::Float(value));
        }
    }

    /// job.turn.get(key) (a copy)
    pub fn turn_get(&self, key: &str) -> Option<Value> {
        lock(&self.turn).get(key).cloned()
    }

    pub fn turn_set(&self, key: &str, value: Value) {
        lock(&self.turn).insert(key.to_string(), value);
    }

    pub fn with_turn<R>(&self, f: impl FnOnce(&mut Dict) -> R) -> R {
        f(&mut lock(&self.turn))
    }

    // ---- payload reads (the worker's own payload, so a missing key reads as the Python default of the test jobs)

    pub fn ids_len(&self) -> i64 {
        if let Some(prompt) = &self.payload.prompt {
            return prompt.len();
        }
        match self.payload.fields.get("ids") {
            Some(Value::List(ids)) => ids.len() as i64,
            _ => 0,
        }
    }

    pub fn max_tokens(&self) -> i64 {
        lines::int_of(self.payload.fields.get("max_tokens")).unwrap_or(0)
    }

    pub fn spec(&self) -> i64 {
        lines::int_of(self.payload.fields.get("spec")).unwrap_or(0)
    }

    /// Routing that alters the prompt KV prefix. Sampling alone does not.
    /// Matches `NemoSession::PromptRouteFor`: when `think_moe_start >= prompt_len` (without a
    /// malformed end before it) or when the engine uses native prompt prefill on fresh turns
    /// (`native_think_prefill && start < 0 && end <= 0`), prompt prefill runs with native experts
    /// and shares KV prefixes, slot affinity, and prefill batches with stock turns.
    pub(super) fn thinking_routes(&self) -> Option<[i64; 6]> {
        let field = |key: &str| lines::int_of(self.payload.fields.get(key));
        let k = match field("think_moe_top_k") {
            Some(k) => k,
            None if field("think_moe_start").is_some() || field("think_moe_end").is_some() => 0,
            None => return None,
        };
        let start = field("think_moe_start").unwrap_or(-1);
        let end = field("think_moe_end").unwrap_or(-1);
        let prompt_len = self.ids_len();
        let native_start = start >= prompt_len && (end < 0 || end == start);
        let native_fresh = self.native_think_prefill && start < 0 && end <= 0;
        if prompt_len > 0 && (native_start || native_fresh) {
            return None;
        }
        Some([
            k,
            field("think_moe_alpha_norm").unwrap_or(0),
            field("in_thinking").unwrap_or(0),
            field("think_end_id").unwrap_or(-1),
            end,
            start,
        ])
    }

    pub fn loop_passes(&self) -> i64 {
        lines::int_of(self.payload.fields.get(crate::looped::ENGINE_FIELD)).unwrap_or(0)
    }

    pub fn loop_banks_needed(&self) -> i64 {
        crate::looped::passes_to_banks(self.loop_passes())
    }

    pub fn set_session_key(&self, key: u64) {
        self.session_key.store(key, Ordering::Relaxed);
    }

    pub fn get_session_key(&self) -> Option<u64> {
        match self.session_key.load(Ordering::Relaxed) {
            0 => None,
            k => Some(k),
        }
    }

    pub fn set_wire_cache_control(&self, mode: Option<&str>) {
        *lock(&self.wire_cache_control) = mode.map(str::to_string);
    }

    pub fn wire_cache_control(&self) -> Option<String> {
        lock(&self.wire_cache_control)
            .clone()
            .or_else(|| self.payload.fields.get("cache_control").and_then(Value::as_str).map(str::to_string))
    }

    /// token in payload["stop_ids"]
    pub fn is_stop(&self, token: i64) -> bool {
        match self.payload.fields.get("stop_ids") {
            Some(Value::List(ids)) => ids.iter().any(|v| lines::int_of(Some(v)) == Some(token)),
            _ => false,
        }
    }
}

impl crate::traits::Job for SchedJob {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        Ok(self.events.get_timeout(timeout))
    }
    fn cancel(&self) {
        self.cancelled.set();
    }
    fn turn(&self) -> Value {
        Value::Dict(lock(&self.turn).clone())
    }
    fn set_turn(&self, key: &str, value: Value) {
        self.turn_set(key, value);
    }
    fn think_cap(&self) -> Value {
        self.think_cap_value().map(Value::Int).unwrap_or(Value::Null)
    }
    fn clear_think_cap(&self) {
        self.set_think_cap(None);
    }
    fn bounded_at(&self) -> Value {
        self.bounded_at.map(Value::Int).unwrap_or(Value::Null)
    }
    fn session_key(&self) -> Option<u64> {
        self.get_session_key()
    }
    fn capture_session(&self) -> u64 {
        if self.ids_len() == 0 {
            0
        } else {
            super::batch::Batch::job_session_key(self)
        }
    }
    fn progress(&self) -> Option<JobProgress> {
        const PHASES: [JobPhase; 4] = [JobPhase::Waiting, JobPhase::Prefilling, JobPhase::Decoding, JobPhase::Ended];
        let phase = PHASES[usize::from(self.phase.load(Ordering::Relaxed))];
        Some(JobProgress { phase, prefilled: self.prefilled.load(Ordering::Relaxed) })
    }
}

/// A test payload: dict(ids=..., max_tokens=..., stop_ids=..., spec=...).
pub fn payload(ids: &[i64], max_tokens: i64) -> Dict {
    crate::dict! {"ids" => crate::pyval::ints(ids), "max_tokens" => max_tokens}
}

#[cfg(test)]
mod confidence_tests {
    use super::*;
    use crate::dict;

    #[test]
    fn refresh_bounds_drift_without_resetting_the_minimum() {
        let mut window = ConfidenceWindow::default();
        for i in 1..=8192 {
            let value = if i <= 128 { 0.125 } else { 1.0 + (i % 37) as f64 / 10.0 };
            assert_eq!(window.record(Some(value)), 0.125);
            if i % 1024 == 0 {
                assert_eq!(window.sum, window.rows.iter().sum::<f64>());
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn only_complete_windows_control_the_minimum(scores in proptest::collection::vec(1u16..=1000, 1..520)) {
            let job = crate::sched::job::SchedJob::new(dict! {"crucible_confidence" => 1i64});
            let mut turn = Dict::new();
            let values: Vec<f64> = scores.into_iter().map(|s| f64::from(s) / 64.0).collect();
            for value in &values {
                job.note_confidence(&mut turn, &dict! {"tok_conf" => *value});
            }
            let n = values.len().min(128);
            let expected = values.windows(n).map(|w| w.iter().sum::<f64>() / n as f64).reduce(f64::min);
            proptest::prop_assert_eq!(crate::pyval::as_f64(turn.get("min_win_conf")), expected);
            job.note_confidence(&mut turn, &Dict::new());
            job.note_confidence(&mut turn, &dict! {"tok_conf" => 7.0});
            proptest::prop_assert_eq!(crate::pyval::as_f64(turn.get("min_win_conf")), Some(0.0));
        }
    }
}
