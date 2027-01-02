//! server/batch_backend.py: one command worker controls prefill, packed decode, cancellation, and output
//! backpressure over the batch-v1 protocol. Batch is the worker's own state (the attributes that only _work
//! touches); BatchedEngineBackend (batch_backend.rs) is the object that the HTTP threads see.
mod admit;
mod command;
mod dispatch;
mod draft_tally;
mod events;
pub(super) mod locality;
#[cfg(test)]
mod locality_tests;
mod rotation;
#[cfg(test)]
mod rotation_tests;
mod stage;

use super::backend::{ActiveSlotDiag, InFlightSnapshot, Shared};
use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, int_of, TraceEntry};
use super::link::EngineLink;
use super::payload::Payload;
use super::scheduler::{ENCODER_SLICE_SECONDS, INTERLEAVE_MIN_ROWS, PACK_ENTER};
use super::slot_lru::{SlotEvictionTracker, SlotFinishReason};
use super::sync::lock;
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc};

/// server/batch_backend.py: SMALL_ROW_CHUNK
pub const SMALL_ROW_CHUNK: i64 = 8;

// A short Nano tail can release the full prefill grid. Bound its extra turns by both work and elapsed time.
const NANO_FULL_ROWS: i64 = 4096;
pub(crate) const NANO_CONTENDED_ROWS: i64 = 512;
const NANO_TAIL_TOKENS: i64 = 512;
const NANO_BURST_STEPS: u8 = 32;
const NANO_BURST_SECONDS: f64 = 0.75;

pub(super) const DFLY_MAX_DRAFT: i64 = 7;

/// server/batch_backend.py: SPEC_SPAN_MAX (kSpecSpanMax of engine/runtime/spec_span.h)
pub const SPEC_SPAN_MAX: usize = 16;
/// server/batch_backend.py: PASS_ROWS, DEFAULT_PACKED_ROWS, PACKED_ROWS, WIDE_DECODERS, AR_DECODERS (engine/runtime/packed_rows_option.h)
pub const PASS_ROWS: i64 = 8;
pub const DEFAULT_PACKED_ROWS: i64 = 16;
pub const PACKED_ROWS: i64 = 32;
pub const WIDE_DECODERS: i64 = 4;
pub const AR_DECODERS: i64 = 8;
/// server/batch_backend.py: KEEP_SECONDS
pub const KEEP_SECONDS: f64 = 2.0;
/// server/batch_backend.py: CAP_HOLD_SECONDS
pub const CAP_HOLD_SECONDS: f64 = 0.25;
/// server/batch_backend.py: WAITING_LIMIT
pub const WAITING_LIMIT: usize = 64;
/// server/batch_backend.py: the disk tier constants
pub const STAGE_MIN_TOKENS: i64 = 16384;
pub const STAGE_POLL_SECONDS: f64 = 0.05;
pub const STAGE_WAIT_SECONDS: f64 = 30.0;
pub const STAGE_COLD_TOKENS_PER_S: f64 = 1500.0;
pub const STAGE_WAIT_CAP_SECONDS: f64 = 180.0;
pub const STAGE_AHEAD: usize = 4;
pub const STAGE_AHEAD_POLL_SECONDS: f64 = 0.5;
pub const STAGE_REFRESH_SECONDS: f64 = 20.0;
pub const STAGE_NONE_POLL_SECONDS: f64 = 5.0;
pub const STAGE_STATES: [&str; 4] = ["none", "reading", "ready", "failed"];
/// server/batch_backend.py: STATE_FLUSH_SECONDS
pub const STATE_FLUSH_SECONDS: f64 = 85.0;
/// server/batch_backend.py: PING_IDLE_SECONDS
pub const PING_IDLE_SECONDS: f64 = 10.0;
/// server/batch_backend.py: _fail_all
pub const WORKER_FAILED: &str = "The batch worker failed. Restart the server and check its stderr log.";

/// The verify span that the engine runs with (CRUCIBLE_SPEC_SPAN; engine/runtime/spec_span.h). Unset is 16 rows.
pub fn spec_span_rows(setting: &str) -> usize {
    match (PASS_ROWS..=SPEC_SPAN_MAX as i64).find(|n| n.to_string() == setting) {
        Some(n) => n as usize,
        None => SPEC_SPAN_MAX,
    }
}

/// server/batch_backend.py: pass_row_cap. The most rows that a pass of this many decoders holds.
/// Automatic mode (setting empty): 8 rows below WIDE_DECODERS (4), 16 rows for 4..7 decoders,
/// and pure AR (1 row per decoder) at AR_DECODERS (8+) decoders.
pub fn pass_row_cap(setting: &str, decoders: i64, slots: i64) -> i64 {
    if setting.is_empty() {
        if decoders >= AR_DECODERS && slots >= WIDE_DECODERS {
            return decoders;
        }
        return if decoders >= WIDE_DECODERS && slots >= WIDE_DECODERS { DEFAULT_PACKED_ROWS } else { PASS_ROWS };
    }
    if setting.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(n) = setting.parse::<i64>() {
            if (PASS_ROWS..=PACKED_ROWS).contains(&n) {
                return n;
            }
        }
    }
    PASS_ROWS
}

/// Architecture-aware mirror of C++ `PackedPassRowCap` for telemetry (`rows_per_pass`).
pub fn pass_row_cap_for_arch(arch: &str, setting: &str, decoders: i64, slots: i64) -> i64 {
    super::family_policy::SchedFamilyPolicy::from_arch(arch).pass_row_cap(setting, decoders, slots)
}

/// A logical request between engine leases.
#[derive(Clone)]
pub struct PausedJob {
    pub job: Arc<SchedJob>,
    pub original_prompt_len: i64,
    pub original_max_tokens: i64,
    pub generated_tokens: Vec<i64>,
    pub paused_at: f64,
    pub paused_count: u32,
    pub paused_epoch: u64,
    /// A voluntary yield takes a new place behind current waiters. Pool pauses keep priority.
    pub turn: Option<u64>,
    pub(super) tally: Option<Box<draft_tally::DraftTally>>,
    pub original_request_id: u64,
    /// The lease that paused. The engine keeps its state history under this ID.
    pub paused_generation: u64,
    /// Backpressure clock carried across LIFO pause/resume so output_timeout never resets.
    pub paused_since: Option<f64>,
}

/// server/batch_backend.py: LiveRequest
#[derive(Clone)]
pub struct LiveRequest {
    pub job: Arc<SchedJob>,
    /// 0: no lease yet
    pub generation: u64,
    pub ready: bool,
    pub count: i64,
    pub already_emitted: i64,
    pub original_prompt_len: i64,
    pub resumed_prompt_len: Option<i64>,
    pub resumed_max_tokens: Option<i64>,
    pub generated_tokens: Vec<i64>,
    tally: Option<Box<draft_tally::DraftTally>>,
    lease_seconds: [f64; 2],
    prior_drafts: Option<[i64; 3]>,
    pub paused_count: u32,
    pub original_request_id: Option<u64>,
    resumed_cached: i64,
    pub paused_since: Option<f64>,
    pub admitted_at: f64,
    /// Initial uncached prefill rows (tokens + encoder rows) captured on opened.
    pub initial_prefill_rows: Option<i64>,
    /// Seconds of own prefill/open progress or owner-scoped non-prefill commands since admission.
    pub prefill_credit_s: f64,
    /// Monotonic time of this entry's most recent own prefill chunk.
    pub last_prefill_at: Option<f64>,
    /// Seconds of owner-scoped non-prefill commands since last_prefill_at.
    pub credit_since_prefill_s: f64,
    pub prefilled: i64,
    pub(super) prefix_cut: usize,
    pub slot_context: i64,
    pub slot_id: Option<usize>,
    http_outcome: Option<SlotFinishReason>,
    pub restored: bool,
    pub vision_slices: i64,
    pub last_step: Option<f64>,
    pub stepped: bool,
    pub capped_at: Option<f64>,
    /// The engine output count at which this lease pauses.
    pub(super) pause_at: Option<i64>,
    /// The time of the pause. A held request has no decode step until the worker lifts or appends.
    pub(super) held: Option<f64>,
}

impl LiveRequest {
    /// The ID of the request in the list, in its log lines and in the pool snapshot. The engine knows the request by
    /// another ID after a second open.
    pub(super) fn shown_id(&self, engine_id: u64) -> u64 {
        let turn_id = || as_id(self.job.turn_get("request_id").as_ref());
        self.original_request_id.or_else(turn_id).unwrap_or(engine_id)
    }

    /// Move the prompt cursor, here and in the list of the active requests.
    pub(super) fn set_prefilled(&mut self, rows: i64) {
        self.prefilled = rows;
        self.job.show_prefilled(rows);
    }

    pub fn effective_prompt_len(&self) -> i64 {
        self.resumed_prompt_len.unwrap_or_else(|| self.job.ids_len())
    }

    pub fn effective_max_tokens(&self) -> i64 {
        self.resumed_max_tokens.unwrap_or_else(|| self.job.max_tokens())
    }

    pub fn new(job: Arc<SchedJob>) -> LiveRequest {
        let prompt_len = job.ids_len();
        let pause_at = int_of(job.payload.fields.get("pause_at"));
        LiveRequest {
            pause_at,
            held: None,
            job,
            generation: 0,
            ready: false,
            count: 0,
            already_emitted: 0,
            original_prompt_len: prompt_len,
            resumed_prompt_len: None,
            resumed_max_tokens: None,
            generated_tokens: Vec::new(),
            tally: None,
            lease_seconds: [0.0; 2],
            prior_drafts: None,
            paused_count: 0,
            original_request_id: None,
            resumed_cached: 0,
            paused_since: None,
            admitted_at: 0.0,
            initial_prefill_rows: None,
            prefill_credit_s: 0.0,
            last_prefill_at: None,
            credit_since_prefill_s: 0.0,
            prefilled: 0,
            prefix_cut: 0,
            slot_context: 0,
            slot_id: None,
            http_outcome: None,
            restored: false,
            vision_slices: 0,
            last_step: None,
            stepped: false,
            capped_at: None,
        }
    }
}

/// server/batch_backend.py: StageReply
#[derive(Clone, Debug, PartialEq)]
pub struct StageReply {
    pub state: String,
    pub reason: String,
    pub tokens: i64,
    pub tag: i64,
    pub best: Option<i64>,
    pub wait: Option<String>,
}

impl StageReply {
    pub fn state(state: &str) -> StageReply {
        StageReply { state: state.into(), reason: "-".into(), tokens: 0, tag: 0, best: None, wait: None }
    }
}

/// One disk read record of self.staging.
#[derive(Clone, Debug)]
pub struct StageRecord {
    pub state: String,
    pub since: f64,
    pub polled: f64,
    pub wait_from: f64,
    pub reason: String,
    pub slot_from: Option<f64>,
}

/// A request ID as an engine value (an int; above i64 the decimal text of a Python int).
pub fn id_value(id: u64) -> Value {
    i64::try_from(id).map(Value::Int).unwrap_or_else(|_| Value::Big(id.to_string()))
}

/// type(v) is int and v > 0, as an ID or generation (below 2**64)
pub fn as_id(v: Option<&Value>) -> Option<u64> {
    match v {
        Some(Value::Int(i)) if *i > 0 => Some(*i as u64),
        Some(Value::Big(text)) => text.parse::<u64>().ok(),
        _ => None,
    }
}

fn ids_value(ids: &[u64]) -> Value {
    Value::List(ids.iter().map(|id| id_value(*id)).collect())
}

fn sorted(ids: impl IntoIterator<Item = u64>) -> Vec<Value> {
    let mut v: Vec<u64> = ids.into_iter().collect();
    v.sort_unstable();
    v.into_iter().map(id_value).collect()
}

fn str_of<'a>(event: &'a Value, key: &str) -> Option<&'a str> {
    event.get(key).and_then(Value::as_str)
}

fn is_true(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Bool(true)))
}

fn protocol<T>(text: &str) -> SchedResult<T> {
    Err(SchedError::protocol(text))
}

fn key_error(at: &str) -> SchedError {
    SchedError::Other { kind: "KeyError".into(), at: at.into() }
}

const STEP_OPS: [&str; 3] = ["step", "spec_step", "verify_step"];

enum PdRetry {
    Preparing(mpsc::Receiver<Option<Payload>>),
    Staging(Option<Box<Payload>>),
}

enum PausedAdmit {
    Admitted,
    Busy,
    None,
}

/// The worker state of server/batch_backend.py BatchedEngineBackend.
pub struct Batch {
    pub shared: Arc<Shared>,
    pub link: Arc<dyn EngineLink>,
    pub active: IndexMap<u64, LiveRequest>,
    pub waiting: VecDeque<Arc<SchedJob>>,
    /// Choices 1.. of n > 1 requests whose leader has no first token yet (fork.rs).
    pub(super) siblings: VecDeque<Arc<SchedJob>>,
    /// The requests that the worker took from the queue.
    pub(super) arrivals: u64,
    pub paused: VecDeque<PausedJob>,
    pub completion_epoch: u64,
    /// Temporary holder while resuming a paused job across `open_resumed` -> `run_command`.
    pub(super) resuming_job: Option<PausedJob>,
    // These jobs stay in waiting, with pending-token reservations but no device lease.
    pd_retries: HashMap<usize, PdRetry>,
    // Only the scheduler grants permits. A cancelled worker holds its permit
    // until its socket closes, even after the waiter leaves admission.
    pd_workers: Option<Arc<()>>,
    pub free_contexts: Vec<i64>,
    pub expected_contexts: Vec<i64>,
    /// Size-aware and heat-aware slot eviction tracker synchronized with physical slots.
    pub slot_lru: SlotEvictionTracker,
    expert_profile: Option<locality::ExpertProfile>,
    /// id(first job) -> (first job, slot class, time)
    pub kept: IndexMap<usize, (Arc<SchedJob>, i64, f64)>,
    pub staging: HashMap<usize, StageRecord>,
    /// id(job) -> (first refusal, next open)
    pub compile_waits: HashMap<usize, (f64, f64)>,
    /// An implicit grammar did not compile in IMPLICIT_WAIT_SECONDS, and no grammar opened since then.
    pub(super) grammars_are_slow: bool,
    pub kv_pool_blocked: bool,
    pub queued_polls: HashMap<usize, f64>,
    pub next_id: u128,
    pub prefill_rows: Option<i64>,
    pub(super) prefix_grid: Option<usize>,
    pub(super) prefix_min_cut: usize,
    pub(super) prefix_waits: HashMap<usize, u64>,
    pub prefill_batch_op: bool,
    pub prefill_batch_rows: Option<i64>,
    pub prefill_rate: f64,
    pub prefill_cursor: Option<i64>,
    pub prefill_copied: i64,
    pub last_step: f64,
    /// The last decode round ran while a prompt waited, and no prefill ran since: the end of that round
    /// counts for all decoders.
    pub(super) prompt_waited: bool,
    last_prefill_id: Option<u64>,
    nano_burst: Option<(f64, u8)>,
    pub pack_enter: usize,
    pub packed: bool,
    pub packed_op: String,
    pub prefill_interleave: i64,
    /// Smallest adaptive contended chunk in rows (`CRUCIBLE_PREFILL_ADAPT`). 0 is off.
    pub prefill_adapt: i64,
    pub interleave_min_rows: i64,
    pub encoder_slice_seconds: f64,
    pub spec_span: usize,
    pub packed_rows: String,
    pub streams: i64,
    pub loop_pass_banks: i64,
    pub output_timeout: f64,
    pub state_disk: bool,
    pub stage_job: bool,
    pub stage_jobs: i64,
    pub ping_op: bool,
    pub kv_pool_op: bool,
    pub kv_pool_release_op: bool,
    pub ping_idle_seconds: f64,
    /// metrics.py: DECODE_LINE_SECONDS (a field, so a test can change it as the Python tests patch it)
    pub decode_line_seconds: f64,
    /// Scheduler timing seams (patched in server/tests/test_start_fuzz.py SCALE).
    pub stage_min_tokens: i64,
    pub stage_wait_seconds: f64,
    pub keep_seconds: f64,
    pub stage_cold_tokens_per_s: f64,
    pub model_vocab: i64,
    pub model_layers: i64,
    /// Test seams: the backend._command, backend._open and backend._stage patches of the Python tests.
    pub command_stub: Option<CommandStub>,
    pub open_stub: Option<OpenStub>,
    pub stage_stub: Option<StageStub>,
}

pub type CommandStub = Box<dyn FnMut(&Dict, Option<i64>) -> (f64, f64) + Send>;
pub type OpenStub = Box<dyn FnMut(&Arc<SchedJob>, i64) -> bool + Send>;
pub type StageStub = Box<dyn FnMut(&Dict, i64, bool, i64) -> StageReply + Send>;

/// Clears `Shared::watch.in_flight` automatically when `Batch::run_command` returns or unwinds.
pub(super) struct InFlightGuard(Arc<Shared>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        lock(&self.0.watch).in_flight = None;
    }
}

impl Batch {
    /// A worker state with the class defaults of BatchedEngineBackend (object.__new__ in the Python tests).
    pub fn new(shared: Arc<Shared>, link: Arc<dyn EngineLink>) -> Batch {
        let (vocab, layers, ping, loop_pass_banks) = {
            let config = shared.config();
            (config.model.vocab, config.model.layers, config.ping_op, config.loop_pass_banks)
        };
        Batch {
            shared,
            link,
            active: IndexMap::new(),
            waiting: VecDeque::new(),
            siblings: VecDeque::new(),
            arrivals: 0,
            paused: VecDeque::new(),
            completion_epoch: 0,
            resuming_job: None,
            pd_retries: HashMap::new(),
            pd_workers: None,
            free_contexts: vec![],
            expected_contexts: vec![],
            slot_lru: SlotEvictionTracker::default(),
            expert_profile: None,
            kept: IndexMap::new(),
            staging: HashMap::new(),
            compile_waits: HashMap::new(),
            grammars_are_slow: false,
            kv_pool_blocked: false,
            queued_polls: HashMap::new(),
            next_id: 1,
            prefill_rows: None,
            prefix_grid: None,
            prefix_min_cut: 0,
            prefix_waits: HashMap::new(),
            prefill_batch_op: false,
            prefill_batch_rows: None,
            prefill_rate: 1000.0,
            prefill_cursor: None,
            prefill_copied: 0,
            last_step: f64::NEG_INFINITY,
            prompt_waited: false,
            last_prefill_id: None,
            nano_burst: None,
            pack_enter: PACK_ENTER,
            packed: false,
            packed_op: "verify_step".into(),
            prefill_interleave: 0,
            prefill_adapt: 0,
            interleave_min_rows: INTERLEAVE_MIN_ROWS,
            encoder_slice_seconds: ENCODER_SLICE_SECONDS,
            spec_span: PASS_ROWS as usize,
            packed_rows: String::new(),
            streams: PASS_ROWS,
            loop_pass_banks,
            output_timeout: 30.0,
            state_disk: false,
            stage_job: false,
            stage_jobs: 0,
            ping_op: ping,
            kv_pool_op: false,
            kv_pool_release_op: false,
            ping_idle_seconds: PING_IDLE_SECONDS,
            decode_line_seconds: lines::DECODE_LINE_SECONDS,
            stage_min_tokens: STAGE_MIN_TOKENS,
            stage_wait_seconds: STAGE_WAIT_SECONDS,
            keep_seconds: KEEP_SECONDS,
            stage_cold_tokens_per_s: STAGE_COLD_TOKENS_PER_S,
            model_vocab: vocab,
            model_layers: layers,
            command_stub: None,
            open_stub: None,
            stage_stub: None,
        }
    }

    pub(super) fn mono(&self) -> f64 {
        self.shared.clock.monotonic()
    }

    pub(super) fn now(&self) -> f64 {
        self.shared.clock.now()
    }

    /// Maximum events (tokens plus done) that one decode pass can publish for a request.
    pub fn pass_event_budget(&self) -> usize {
        // DFlash limits proposals independently of the target's CRUCIBLE_SPEC_SPAN.
        let cfg = self.shared.config();
        if cfg.policy().packed_row_cap == super::family_policy::PackedRowCapPolicy::Dfly {
            // DFly2-LC has its own verify width, independent of CRUCIBLE_SPEC_SPAN.
            return DFLY_MAX_DRAFT as usize + 2;
        }
        // The event parser permits a full pass when an older DFlash engine omits its depth.
        if cfg.has_dflash && cfg.max_spec == 0 {
            return SPEC_SPAN_MAX + 1;
        }
        let proposals = cfg.max_spec.clamp(0, SPEC_SPAN_MAX as i64 - 1) as usize;
        self.spec_span.max(proposals + 1) + 1
    }

    fn emit(&self, line: &str) {
        self.shared.emit(line);
    }

    /// session_counts: len(self.active)
    pub fn sync_count(&self) {
        self.shared.active_count.store(self.active.len(), std::sync::atomic::Ordering::Relaxed);
    }

    fn entry(&self, id: u64) -> SchedResult<&LiveRequest> {
        self.active.get(&id).ok_or_else(|| key_error("batch_backend.py: self.active[id]"))
    }

    fn entry_mut(&mut self, id: u64) -> SchedResult<&mut LiveRequest> {
        self.active.get_mut(&id).ok_or_else(|| key_error("batch_backend.py: self.active[id]"))
    }

    /// self.process.stdin.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    fn send(&self, payload: &Value) -> SchedResult<()> {
        let line = super::backend::dumps_line(payload, false).ok_or_else(|| SchedError::Other {
            kind: "ValueError".into(),
            at: "batch_backend.py: json.dumps".into(),
        })?;
        self.link.send_owned(line)
    }

    fn next(&self) -> SchedResult<Value> {
        self.shared.next_event(self.link.as_ref())
    }

    pub(super) fn trace(&self, start: f64, end: f64, op: &str, ids: Vec<Value>, rows: Option<i64>, engine_s: Option<f64>) {
        self.shared.trace.add(TraceEntry {
            t_start: start,
            t_end: end,
            op: op.into(),
            request_ids: ids,
            rows,
            engine_s,
        });
    }

    /// server/batch_backend.py: _deliver. The reserved room of the client queue must hold the event.
    fn deliver(&self, job: &Arc<SchedJob>, event: Value) -> SchedResult<()> {
        if !self.shared.try_deliver(job, event) {
            return protocol("The batch output queue exceeded its reserved capacity.");
        }
        Ok(())
    }

    /// server/batch_backend.py: _ping. The idle ping: one batch_end of op ping; anything else is fatal.
    pub fn ping(&mut self) -> SchedResult<()> {
        self.link.send("{\"op\":\"ping\"}")?;
        let reply = self.next()?;
        if !(matches!(reply, Value::Dict(_))
            && str_of(&reply, "event") == Some("batch_end")
            && str_of(&reply, "op") == Some("ping"))
        {
            return protocol("The engine returned an unexpected ping reply.");
        }
        Ok(())
    }

    /// Record the command that the engine runs now for the silence log, until the guard drops.
    pub(super) fn note_in_flight(&self, op: &str, started_at: f64, in_cmd: impl Fn(u64) -> bool) -> InFlightGuard {
        let active = self
            .active
            .iter()
            .map(|(&engine_id, entry)| {
                let cid = lock(&entry.job.turn)
                    .get("client_request_id")
                    .and_then(|v| lines::client_request_id(Some(v)))
                    .map(str::to_string);
                ActiveSlotDiag {
                    engine_id,
                    client_request_id: cid,
                    phase: if entry.ready { "decode" } else { "prefill" },
                    prompt_tokens: entry.job.ids_len(),
                    prefilled: entry.prefilled,
                    generated: entry.count,
                    slot_context: entry.slot_context,
                    in_cmd: in_cmd(engine_id),
                }
            })
            .collect();
        lock(&self.shared.watch).in_flight = Some(InFlightSnapshot { op: op.to_string(), started_at, active });
        InFlightGuard(Arc::clone(&self.shared))
    }

    pub fn apply_pending_slot_outcomes(&mut self) {
        for (id, outcome, at) in self.shared.drain_slot_outcomes() {
            // A client stop string can finish the HTTP response before the engine emits done.
            if let Some(entry) = self.active.get_mut(&id) {
                entry.http_outcome = Some(outcome);
            } else {
                self.slot_lru.apply_session_outcome(id, outcome, at);
            }
        }
    }

    fn image_token_key(digest: &str, height: i64, width: i64, token_idx: i64) -> i64 {
        // Negative 31-bit content-dependent key matching Glm5NextImageTokenKey (never collides with vocab IDs >= 0).
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, byte: u8| {
            *h ^= u64::from(byte);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for b in digest.bytes() {
            mix(&mut h, b.to_ascii_lowercase());
        }
        for v in [height as u32, width as u32, token_idx as u32] {
            for b in v.to_le_bytes() {
                mix(&mut h, b);
            }
        }
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 32;
        i64::from((0x8000_0000u32 | (h as u32 & 0x7FFF_FFFFu32)) as i32)
    }

    fn image_tail_key(offset: i64, height: i64, width: i64, digest: &str) -> i64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&mut h, b"I:");
        mix(&mut h, &offset.to_le_bytes());
        mix(&mut h, &height.to_le_bytes());
        mix(&mut h, &width.to_le_bytes());
        for b in digest.bytes() {
            mix(&mut h, &[b.to_ascii_lowercase()]);
        }
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 32;
        i64::from((0x8000_0000u32 | (h as u32 & 0x7FFF_FFFFu32)) as i32)
    }

    fn parsed_image_spans(job: &SchedJob) -> Vec<(usize, i64, i64, &str)> {
        let Some(Value::List(images)) = job.payload.fields.get("images") else {
            return Vec::new();
        };
        if images.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(images.len());
        for item in images {
            let Some(offset) = int_of(item.get("offset")).filter(|&o| o >= 0) else {
                continue;
            };
            let Some(digest) = item.get("digest").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
                continue;
            };
            let height = int_of(item.get("height")).unwrap_or(0);
            let width = int_of(item.get("width")).unwrap_or(0);
            out.push((offset as usize, height, width, digest));
        }
        out.sort_unstable_by_key(|s| s.0);
        out
    }

    pub fn job_prefix_tokens(job: &SchedJob) -> Vec<i64> {
        let mut prefix: Vec<i64> = if let Some(prompt) = &job.payload.prompt {
            prompt.ids().iter().take(256).copied().collect()
        } else if let Some(Value::List(ids)) = job.payload.fields.get("ids") {
            ids.iter().take(256).filter_map(|v| int_of(Some(v))).collect()
        } else {
            return Vec::new();
        };
        let spans = Self::parsed_image_spans(job);
        if spans.is_empty() {
            return prefix;
        }
        let head_len = prefix.len();
        let mut tail_added = 0usize;
        for (idx, &(offset, height, width, digest)) in spans.iter().enumerate() {
            if offset < head_len {
                let pad_id = prefix[offset];
                let next_start = spans.get(idx + 1).map_or(head_len, |n| n.0.min(head_len));
                let is_nemochonk_span = pad_id == i64::from(crucible_chat::nemochonk::IMAGE)
                    && height > 0
                    && width > 0
                    && height % 28 == 0
                    && width % 28 == 0;
                if is_nemochonk_span {
                    // Tekken v15 encodes each image row as [IMG]*w + [IMG_BREAK] (12) and ends with [IMG_END] (13).
                    let img = i64::from(crucible_chat::nemochonk::IMAGE);
                    let img_break = i64::from(crucible_chat::nemochonk::IMAGE_BREAK);
                    let img_end = i64::from(crucible_chat::nemochonk::IMAGE_END);
                    let span_len = (height / 28).saturating_mul((width / 28).saturating_add(1)) as usize;
                    let limit = next_start.min(offset.saturating_add(span_len));
                    let mut k = 0usize;
                    while offset + k < limit {
                        let tok = prefix[offset + k];
                        if tok != img && tok != img_break && tok != img_end {
                            break;
                        }
                        prefix[offset + k] = Self::image_token_key(digest, height, width, k as i64);
                        k += 1;
                        if tok == img_end {
                            break;
                        }
                    }
                } else {
                    let mut k = 0usize;
                    while offset + k < next_start && prefix[offset + k] == pad_id {
                        prefix[offset + k] = Self::image_token_key(digest, height, width, k as i64);
                        k += 1;
                    }
                }
            } else if head_len == 256 && tail_added < 16 {
                prefix.push(Self::image_tail_key(offset as i64, height, width, digest));
                tail_added += 1;
            }
        }
        prefix
    }

    fn fnv_mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x100000001b3);
        }
    }

    fn fnv_mix_len_bytes(h: &mut u64, tag: u8, bytes: &[u8]) {
        Self::fnv_mix(h, &[tag]);
        Self::fnv_mix(h, &(bytes.len() as u64).to_le_bytes());
        Self::fnv_mix(h, bytes);
    }

    fn fnv_mix_value(h: &mut u64, value: &Value) {
        match value {
            Value::Null => Self::fnv_mix(h, b"n"),
            Value::Bool(b) => Self::fnv_mix(h, &[b'b', u8::from(*b)]),
            Value::Int(i) => {
                Self::fnv_mix(h, b"i");
                Self::fnv_mix(h, &i.to_le_bytes());
            }
            Value::Float(f) => {
                Self::fnv_mix(h, b"f");
                Self::fnv_mix(h, &f.to_bits().to_le_bytes());
            }
            Value::Str(s) => Self::fnv_mix_len_bytes(h, b's', s.as_bytes()),
            Value::List(items) => {
                Self::fnv_mix(h, b"l");
                Self::fnv_mix(h, &(items.len() as u64).to_le_bytes());
                for item in items {
                    Self::fnv_mix_value(h, item);
                }
            }
            Value::Dict(map) => {
                Self::fnv_mix(h, b"d");
                Self::fnv_mix(h, &(map.len() as u64).to_le_bytes());
                for (k, v) in map {
                    Self::fnv_mix_len_bytes(h, b'k', k.as_bytes());
                    Self::fnv_mix_value(h, v);
                }
            }
            Value::Big(_) => {
                let encoded = crucible_chat::pyjson::dumps(value);
                Self::fnv_mix_len_bytes(h, b'g', encoded.as_bytes());
            }
        }
    }

    pub(super) fn bind_lora(job: &SchedJob, lora: &crate::traits::LoraIdentity) {
        if lora.active_modules > 0 {
            // Same framing as nemo_lora_detail::RuntimeDigest. A batch already
            // has one fixed family, so this also separates legacy adapters.
            use sha2::{Digest, Sha256};
            let digest = crate::cli::http_fetch::hex_digest(&lora.sha256);
            let hash = Sha256::new()
                .chain_update(b"crucible_nemochonk_peft_lora_runtime_v1")
                .chain_update(digest.as_bytes())
                .chain_update(lora.scale.to_le_bytes())
                .finalize();
            let fp = crate::cli::http_fetch::hex_digest(&hash);
            job.turn_set("startup_lora", Value::Str(fp));
        }
    }

    pub(super) fn startup_lora(job: &SchedJob) -> Option<String> {
        match job.turn_get("startup_lora") {
            Some(Value::Str(fp)) => Some(fp),
            _ => None,
        }
    }

    pub fn job_session_key(job: &SchedJob) -> u64 {
        // FNV-1a with domain tags, length framing, and SplitMix64 finalization over tenant,
        // mode overrides, and the first 64 tokens (image-aware when images are present).
        let mut h: u64 = 0xcbf29ce484222325;
        let fields = &job.payload.fields;
        if let Some(tenant) = fields.get("tenant").and_then(Value::as_str) {
            Self::fnv_mix_len_bytes(&mut h, 1, tenant.as_bytes());
        }
        if let Some(ablate) = int_of(fields.get("ablate")).filter(|&v| v != 0) {
            Self::fnv_mix(&mut h, &[2]);
            Self::fnv_mix(&mut h, &ablate.to_le_bytes());
        }
        if let Some(route) = job.thinking_routes() {
            Self::fnv_mix(&mut h, &[3]);
            for value in route {
                Self::fnv_mix(&mut h, &value.to_le_bytes());
            }
        }
        let loop_passes = job.loop_passes();
        if loop_passes != 0 {
            Self::fnv_mix(&mut h, &[4]);
            Self::fnv_mix(&mut h, &loop_passes.to_le_bytes());
        }
        if let Some(rope) = fields.get("rope").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            Self::fnv_mix_len_bytes(&mut h, 5, rope.as_bytes());
        }
        if let Some(lora) = fields.get("lora_ids").filter(|v| v.truthy()) {
            Self::fnv_mix(&mut h, &[6]);
            Self::fnv_mix_value(&mut h, lora);
        }
        if let Some(steer) = fields.get("steer_ids").filter(|v| v.truthy()) {
            Self::fnv_mix(&mut h, &[7]);
            Self::fnv_mix_value(&mut h, steer);
        }
        if let Some(mtp_prefix) = int_of(fields.get("mtp_prefix")) {
            Self::fnv_mix(&mut h, &[8]);
            Self::fnv_mix(&mut h, &mtp_prefix.to_le_bytes());
        }
        if let Some(model) = fields.get("model").filter(|v| v.truthy()) {
            Self::fnv_mix(&mut h, &[9]);
            Self::fnv_mix_value(&mut h, model);
        }
        if fields.get("exact").is_some_and(Value::truthy) {
            Self::fnv_mix(&mut h, &[10, 1]);
        }
        if let Some(fp) = Self::startup_lora(job) {
            Self::fnv_mix_len_bytes(&mut h, 11, fp.as_bytes());
        }
        Self::fnv_mix(&mut h, &[0]);
        let mut hashed_tokens = 0usize;
        let has_images = fields.get("images").is_some_and(Value::truthy);
        if has_images {
            for tok in Self::job_prefix_tokens(job).into_iter().take(64) {
                Self::fnv_mix(&mut h, &tok.to_le_bytes());
                hashed_tokens += 1;
            }
        } else if let Some(prompt) = &job.payload.prompt {
            for &tok in prompt.ids().iter().take(64) {
                Self::fnv_mix(&mut h, &tok.to_le_bytes());
                hashed_tokens += 1;
            }
        } else if let Some(Value::List(ids)) = fields.get("ids") {
            for v in ids.iter().take(64) {
                if let Some(tok) = int_of(Some(v)) {
                    Self::fnv_mix(&mut h, &tok.to_le_bytes());
                    hashed_tokens += 1;
                }
            }
        }
        if hashed_tokens == 0 {
            Self::fnv_mix(&mut h, &[255]);
            Self::fnv_mix(&mut h, &(job as *const SchedJob as usize).to_le_bytes());
        }
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 32;
        if h == 0 { 1 } else { h }
    }

    fn capacity_commands(&self) -> SchedResult<()> {
        use super::pd::Control;
        let Some(router) = &self.shared.pd else { return Ok(()) };
        for _ in 0..8 {
            let Some(control) = router.control() else { break };
            let (op, reply) = match control {
                Control::Cancel(ticket) => {
                    self.send(&Value::Dict(crate::dict! {"op"=>"pd_cancel","ticket"=>ticket}))?;
                    ("pd_cancel", None)
                }
                Control::Reserve { ticket, rows, mtp, local_need, reply } => {
                    self.send(&Value::Dict(crate::dict! {"op"=>"pd_reserve","ticket"=>ticket,
                    "rows"=>rows as i64,"mtp"=>i64::from(mtp)}))?;
                    let event = self.next()?;
                    let accepted = match str_of(&event, "event") {
                        Some("pd_capacity") => match event.get("accepted") {
                            Some(Value::Bool(value)) => Some(*value),
                            _ => return protocol("The engine returned an invalid PD capacity response."),
                        },
                        // The worker still owns the next boundary. Drain it
                        // before waking the submitter to use local prefill.
                        Some("error") if matches!(event.get("recoverable"), Some(Value::Bool(true))) => {
                            router.reservation_refused(str_of(&event, "error"));
                            None
                        }
                        _ => return protocol("The engine returned an invalid PD capacity response."),
                    };
                    // Only a repeated full reply may bypass remote prefill.
                    // No credit was granted. Use ordinary local admission
                    // after the command boundary, without a link cooldown.
                    let use_local = accepted == Some(false)
                        && local_need.and_then(|need| self.slot_for_need(need)).is_some_and(|slot| {
                            !router.earlier_grant_fits(|prior| prior <= slot && self.slot_for_need(prior).is_some())
                        });
                    if use_local {
                        self.emit(&format!("pd_capacity_local rows={rows}"));
                    }
                    ("pd_reserve", Some((reply, if use_local { None } else { accepted })))
                }
            };
            let end = self.next()?;
            if str_of(&end, "event") != Some("batch_end") || str_of(&end, "op") != Some(op) {
                return protocol("The engine returned the wrong PD boundary.");
            }
            if let Some((tx, accepted)) = reply {
                let _ = tx.try_send(accepted);
                break;
            }
        }
        Ok(())
    }

    /// One pass of the _work loop: cancellations, admissions, one scheduled command. True when it made progress.
    pub fn work_once(&mut self) -> SchedResult<bool> {
        self.apply_pending_slot_outcomes();
        // Enforce output_timeout on active (including held) and paused slow consumers before
        // serving holds or closing cancelled leases so timed-out jobs leave `active` immediately.
        let mut progress = self.expire_output_timeouts()?;
        // A cancelled request gives back its active pages before a release and before the telemetry.
        progress = self.serve_held()? || progress;
        progress = self.cancelled()? || progress;
        let released = self.release_kv_pool()?;
        let requested =
            self.kv_pool_op && self.shared.kv_pool_requested.swap(false, std::sync::atomic::Ordering::AcqRel);
        // The next telemetry poll must show the released segments.
        if released || requested {
            self.refresh_kv_pool()?;
        }
        self.capacity_commands()?;
        // Bound admissions per pass so a refusal stream cannot starve active decoders or shutdown.
        for _ in 0..WAITING_LIMIT {
            // An admission can also end a leader, and its siblings are then the next ones to open.
            let forked = self.fork_siblings()?;
            if !self.admit()? && !forked {
                break;
            }
            progress = true;
            if let Some(wait) = self.cold_burst_wait() {
                if let Some(job) = self.shared.jobs.get_timeout(wait) {
                    self.accept(job);
                }
            }
        }
        // Re-check after admissions (open commands advance the clock) so timed-out jobs leave
        // `active` before `schedule()` inspects them.
        if self.expire_output_timeouts()? {
            progress = true;
            progress = self.cancelled()? || progress;
        }
        self.sync_count();
        progress = self.schedule()? || progress;
        progress = self.rotate_paged()? || progress;
        if self.active.values().any(|entry| entry.job.is_cancelled()) {
            progress = self.cancelled()? || progress;
        }
        Ok(progress)
    }

    /// The idle step of the _work loop: the ping when the engine was silent for ping_idle_seconds.
    pub fn ping_due(&self) -> bool {
        self.ping_op && self.mono() - lock(&self.shared.watch).last_event_at >= self.ping_idle_seconds
    }

    /// The finally block of _work: only this worker mutates leases and waiters; close() owns client terminal events.
    pub fn finish(&mut self) {
        let mut admission = lock(&self.shared.admission);
        self.active.clear();
        self.last_prefill_id = None;
        self.waiting.clear();
        self.siblings.clear();
        self.paused.clear();
        self.resuming_job = None;
        self.pd_retries.clear();
        self.shared.jobs.drain();
        lock(&self.shared.appends).clear();
        lock(&self.shared.kv_pool_releases).clear();
        admission.pending = 0;
        drop(admission);
        self.kept.clear();
        self.free_contexts = self.expected_contexts.clone();
        self.slot_lru.configure_slots(&self.expected_contexts, self.mono());
        self.sync_count();
    }
}

#[cfg(test)]
#[path = "batch_pd_tests.rs"]
mod pd_tests;

#[cfg(test)]
mod session_key_tests {
    use super::super::slot_lru::SlotFinishReason;
    use super::super::testkit::scripted;
    use super::*;
    use proptest::prelude::*;
    use std::sync::Mutex;

    fn job_with_overrides(ids: &[i64], overrides: &[(&str, Value)]) -> Arc<SchedJob> {
        let mut fields = crate::dict! {"ids" => crate::pyval::ints(ids), "max_tokens" => 64i64};
        for (k, v) in overrides {
            fields.insert((*k).into(), v.clone());
        }
        SchedJob::new(fields)
    }

    #[test]
    fn mode_overrides_produce_distinct_session_keys_and_cannot_bypass_hot_large_protection() {
        let mut ids: Vec<i64> = (1..=260).collect();
        ids.resize(120_000, 7);
        let pfx: Vec<i64> = ids[..256].to_vec();
        let stock = job_with_overrides(&ids, &[]);
        let stock_key = Batch::job_session_key(&stock);

        let variants: Vec<(&str, Vec<(&str, Value)>)> = vec![
            ("loop_passes=2", vec![("loop_passes", Value::Int(2))]),
            ("loop_passes=1", vec![("loop_passes", Value::Int(1))]),
            ("rope=yarn2", vec![("rope", Value::str("yarn2"))]),
            ("rope=yarn4", vec![("rope", Value::str("yarn4"))]),
            ("lora_ids=[math]", vec![("lora_ids", Value::List(vec![Value::str("math")]))]),
            ("lora_ids=[1]", vec![("lora_ids", Value::List(vec![Value::Int(1)]))]),
            ("steer_ids=[concise]", vec![("steer_ids", Value::List(vec![Value::str("concise")]))]),
            ("steer_ids=[2]", vec![("steer_ids", Value::List(vec![Value::Int(2)]))]),
            ("mtp_prefix=0", vec![("mtp_prefix", Value::Int(0))]),
            ("mtp_prefix=4096", vec![("mtp_prefix", Value::Int(4096))]),
            ("model=other", vec![("model", Value::str("other"))]),
            ("exact=true", vec![("exact", Value::Bool(true))]),
        ];

        let mut seen = std::collections::HashSet::new();
        seen.insert(stock_key);

        for (label, overrides) in &variants {
            let mode_job = job_with_overrides(&ids, overrides);
            let mode_key = Batch::job_session_key(&mode_job);
            assert_ne!(mode_key, stock_key, "{label} must not collide with stock session_key");
            assert!(seen.insert(mode_key), "{label} collided with another mode session_key");

            // Seed a hot >=100K-token stock slot and verify this mode request cannot bypass would_evict_hot_large
            // or jump ahead of a returning hot stock turn during admit().
            let mut s = scripted();
            s.batch.free_contexts = vec![262_144];
            s.batch.expected_contexts = vec![262_144];
            s.batch.slot_lru.configure_slots(&[262_144], 0.0);
            let s0 = s
                .batch
                .slot_lru
                .acquire_in_class_with_prefix(262_144, 1, stock_key, 120_000, &pfx, 1.0)
                .unwrap();
            assert_eq!(s0, 0);
            s.batch.slot_lru.finish_request(1, SlotFinishReason::Stop, Some(120_100), 2.0);
            s.batch.shared.push_slot_outcome(stock_key, SlotFinishReason::ToolCalls);
            s.batch.apply_pending_slot_outcomes();
            assert_eq!(s.batch.slot_lru.slots()[0].heat, 1);

            assert!(
                s.batch.slot_lru.would_evict_hot_large(262_144, 120_000, mode_key, &pfx, 3.0),
                "{label} must trigger would_evict_hot_large on hot stock slot"
            );

            let returning_stock = job_with_overrides(&ids, &[]);
            s.batch.waiting.push_back(mode_job.clone());
            s.batch.waiting.push_back(returning_stock.clone());
            let opened = Arc::new(Mutex::new(Vec::<usize>::new()));
            let rec = opened.clone();
            s.batch.open_stub = Some(Box::new(move |job, _| {
                lock(&rec).push(job.key());
                true
            }));
            s.clock.set(3.0);
            assert!(s.batch.admit().expect("admit"), "{label}");
            assert_eq!(
                lock(&opened).as_slice(),
                &[returning_stock.key()],
                "{label} must not evict hot stock slot when returning stock turn is queued"
            );
        }
    }

    #[test]
    fn session_key_length_framing_prevents_cross_field_and_list_collisions() {
        let ids: Vec<i64> = (1..=64).collect();
        let stock = job_with_overrides(&ids, &[]);
        // Stock-equivalent defaults keep stock key.
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&job_with_overrides(&ids, &[("loop_passes", Value::Int(0))])));
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&job_with_overrides(&ids, &[("exact", Value::Bool(false))])));
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&job_with_overrides(&ids, &[("lora_ids", Value::List(vec![]))])));
        assert_eq!(Batch::job_session_key(&stock), Batch::job_session_key(&job_with_overrides(&ids, &[("steer_ids", Value::List(vec![]))])));

        // Cross-field framing collisions must not happen.
        let a = job_with_overrides(&ids, &[("tenant", Value::str("ab")), ("model", Value::str("cd"))]);
        let b = job_with_overrides(&ids, &[("tenant", Value::str("a")), ("model", Value::str("bcd"))]);
        let c = job_with_overrides(&ids, &[("tenant", Value::str("abM:cd"))]);
        assert_ne!(Batch::job_session_key(&a), Batch::job_session_key(&b));
        assert_ne!(Batch::job_session_key(&a), Batch::job_session_key(&c));

        // List element framing and type separation must not collide.
        let l_split = job_with_overrides(&ids, &[("lora_ids", Value::List(vec![Value::str("a"), Value::str("b")]))]);
        let l_joined = job_with_overrides(&ids, &[("lora_ids", Value::List(vec![Value::str("ab")]))]);
        let l_int = job_with_overrides(&ids, &[("lora_ids", Value::List(vec![Value::Int(1)]))]);
        let l_str = job_with_overrides(&ids, &[("lora_ids", Value::List(vec![Value::str("1")]))]);
        let s_same = job_with_overrides(&ids, &[("steer_ids", Value::List(vec![Value::str("ab")]))]);
        assert_ne!(Batch::job_session_key(&l_split), Batch::job_session_key(&l_joined));
        assert_ne!(Batch::job_session_key(&l_int), Batch::job_session_key(&l_str));
        assert_ne!(Batch::job_session_key(&l_joined), Batch::job_session_key(&s_same));
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ModeConfig {
        tenant: Option<String>,
        ablate: i64,
        loop_passes: i64,
        rope: Option<String>,
        lora_ids: Vec<String>,
        steer_ids: Vec<String>,
        mtp_prefix: Option<i64>,
        model: Option<String>,
        exact: bool,
    }

    impl ModeConfig {
        fn to_job(&self, ids: &[i64]) -> Arc<SchedJob> {
            let mut fields = crate::dict! {"ids" => crate::pyval::ints(ids), "max_tokens" => 64i64};
            if let Some(t) = &self.tenant {
                fields.insert("tenant".into(), Value::str(t));
            }
            if self.ablate != 0 {
                fields.insert("ablate".into(), Value::Int(self.ablate));
            }
            if self.loop_passes != 0 {
                fields.insert("loop_passes".into(), Value::Int(self.loop_passes));
            }
            if let Some(r) = &self.rope {
                fields.insert("rope".into(), Value::str(r));
            }
            if !self.lora_ids.is_empty() {
                fields.insert("lora_ids".into(), Value::List(self.lora_ids.iter().map(Value::str).collect()));
            }
            if !self.steer_ids.is_empty() {
                fields.insert("steer_ids".into(), Value::List(self.steer_ids.iter().map(Value::str).collect()));
            }
            if let Some(m) = self.mtp_prefix {
                fields.insert("mtp_prefix".into(), Value::Int(m));
            }
            if let Some(m) = &self.model {
                fields.insert("model".into(), Value::str(m));
            }
            if self.exact {
                fields.insert("exact".into(), Value::Bool(true));
            }
            SchedJob::new(fields)
        }
    }

    fn mode_strategy() -> impl Strategy<Value = ModeConfig> {
        let tag = prop::sample::select(vec!["a", "b", "ab", "yarn2", "yarn4", "plain", "M:", "L:"]);
        (
            prop::option::of(tag.clone().prop_map(str::to_string)),
            prop::sample::select(vec![0i64, 1]),
            prop::sample::select(vec![0i64, 1, 2, 4]),
            prop::option::of(prop::sample::select(vec!["plain", "yarn2", "yarn4"]).prop_map(str::to_string)),
            prop::collection::vec(tag.clone().prop_map(str::to_string), 0..3),
            prop::collection::vec(tag.clone().prop_map(str::to_string), 0..3),
            prop::option::of(prop::sample::select(vec![0i64, 32, 4096])),
            prop::option::of(tag.prop_map(str::to_string)),
            any::<bool>(),
        )
            .prop_map(|(tenant, ablate, loop_passes, rope, lora_ids, steer_ids, mtp_prefix, model, exact)| ModeConfig {
                tenant,
                ablate,
                loop_passes,
                rope,
                lora_ids,
                steer_ids,
                mtp_prefix,
                model,
                exact,
            })
    }

    proptest! {
        #[test]
        fn distinct_mode_configurations_produce_distinct_keys_and_identical_produce_equal(
            a in mode_strategy(),
            b in mode_strategy(),
        ) {
            let ids: Vec<i64> = (1..=64).collect();
            let ja1 = a.to_job(&ids);
            let ja2 = a.to_job(&ids);
            let jb = b.to_job(&ids);
            prop_assert_eq!(Batch::job_session_key(&ja1), Batch::job_session_key(&ja2));
            if a == b {
                prop_assert_eq!(Batch::job_session_key(&ja1), Batch::job_session_key(&jb));
            } else {
                prop_assert_ne!(Batch::job_session_key(&ja1), Batch::job_session_key(&jb));
            }
        }
    }
}
