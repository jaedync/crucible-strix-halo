//! server/batch_backend.py: one command worker controls prefill, packed decode, cancellation, and output
//! backpressure over the batch-v1 protocol. Batch is the worker's own state (the attributes that only _work
//! touches); BatchedEngineBackend (batch_backend.rs) is the object that the HTTP threads see.
use super::backend::{
    error_event, ActiveSlotDiag, InFlightSnapshot, Shared, OUTPUT_TIMED_OUT, QUEUED_SECONDS,
};
use super::constraint;
use super::engine_messages::{ENGINE_REJECTED, IMAGE_FAILED};
use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, int_of, TraceEntry};
use super::link::EngineLink;
use super::payload::Payload;
use super::scheduler::{
    choose_with, encoder_rows, interleave_passes, packed_mode, Action, ChooseOptions, PendingPrefill,
    BURST_SHORT_ROWS, ENCODER_SLICE_BAND, ENCODER_SLICE_SECONDS, INTERLEAVE_MIN_ROWS, PACK_ENTER, PASS_EVENTS,
};
use super::slot_lru::{SlotEvictionTracker, SlotFinishReason};
use super::sync::lock;
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use indexmap::{IndexMap, IndexSet};
use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc};

/// server/batch_backend.py: SMALL_ROW_CHUNK
pub const SMALL_ROW_CHUNK: i64 = 8;

// A short Nano tail can release the full prefill grid. Bound its extra turns by both work and elapsed time.
const NANO_FULL_ROWS: i64 = 4096;
const NANO_CONTENDED_ROWS: i64 = 512;
const NANO_TAIL_TOKENS: i64 = 512;
const NANO_BURST_STEPS: u8 = 32;
const NANO_BURST_SECONDS: f64 = 0.75;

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
    if setting.is_empty() && slots >= WIDE_DECODERS && decoders >= WIDE_DECODERS {
        match arch {
            "qwen4_moe" | "qwen4_dense" => {
                return (decoders * 4).clamp(DEFAULT_PACKED_ROWS, PACKED_ROWS);
            }
            "qwen4_exp" if decoders == AR_DECODERS => return PACKED_ROWS,
            _ => {}
        }
    }
    pass_row_cap(setting, decoders, slots)
}

/// Mid-generation LIFO-paused request waiting to resume once KV pool pages free up.
#[derive(Clone)]
pub struct PausedJob {
    pub job: Arc<SchedJob>,
    pub original_prompt_len: i64,
    pub original_max_tokens: i64,
    pub generated_tokens: Vec<i64>,
    pub paused_at: f64,
    pub paused_count: u32,
    pub paused_epoch: u64,
    pub original_request_id: u64,
    /// The lease that paused. The engine keeps its state history under this ID.
    pub paused_generation: u64,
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
    /// id(first job) -> (first job, slot class, time)
    pub kept: IndexMap<usize, (Arc<SchedJob>, i64, f64)>,
    pub staging: HashMap<usize, StageRecord>,
    /// id(job) -> (first refusal, next open)
    pub compile_waits: HashMap<usize, (f64, f64)>,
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
    last_prefill_id: Option<u64>,
    nano_burst: Option<(f64, u8)>,
    pub pack_enter: usize,
    pub packed: bool,
    pub packed_op: String,
    pub prefill_interleave: i64,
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
            kept: IndexMap::new(),
            staging: HashMap::new(),
            compile_waits: HashMap::new(),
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
            last_prefill_id: None,
            nano_burst: None,
            pack_enter: PACK_ENTER,
            packed: false,
            packed_op: "verify_step".into(),
            prefill_interleave: 0,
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
                    let span_len =
                        (height / 28).saturating_mul((width / 28).saturating_add(1)) as usize;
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

    pub fn job_session_key(job: &SchedJob) -> u64 {
        // FNV-1a over tenant, model overrides and the first 64 tokens (image-aware when images are present).
        // Keep the stock hash unchanged for text-only requests.
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        if let Some(tenant) = job.payload.fields.get("tenant").and_then(Value::as_str) {
            mix(&mut h, b"T:");
            mix(&mut h, tenant.as_bytes());
        }
        if let Some(ablate) = job.payload.fields.get("ablate").and_then(|v| int_of(Some(v))) {
            mix(&mut h, b"A:");
            mix(&mut h, &ablate.to_le_bytes());
        }
        if let Some(route) = job.thinking_routes() {
            mix(&mut h, b"R:");
            for value in route {
                mix(&mut h, &value.to_le_bytes());
            }
        }
        let mut hashed_tokens = 0usize;
        let has_images = job.payload.fields.get("images").is_some_and(Value::truthy);
        if has_images {
            for tok in Self::job_prefix_tokens(job).into_iter().take(64) {
                mix(&mut h, &tok.to_le_bytes());
                hashed_tokens += 1;
            }
        } else if let Some(prompt) = &job.payload.prompt {
            for &tok in prompt.ids().iter().take(64) {
                mix(&mut h, &tok.to_le_bytes());
                hashed_tokens += 1;
            }
        } else if let Some(Value::List(ids)) = job.payload.fields.get("ids") {
            for v in ids.iter().take(64) {
                if let Some(tok) = int_of(Some(v)) {
                    mix(&mut h, &tok.to_le_bytes());
                    hashed_tokens += 1;
                }
            }
        }
        if hashed_tokens == 0 {
            mix(&mut h, &(job as *const SchedJob as usize).to_le_bytes());
        }
        if h == 0 { 1 } else { h }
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

    pub(super) fn now(&self) -> f64 {
        self.shared.clock.now()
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

    // ---- delivery

    /// server/batch_backend.py: _deliver. The reserved room of the client queue must hold the event.
    fn deliver(&self, job: &Arc<SchedJob>, event: Value) -> SchedResult<()> {
        if !self.shared.try_deliver(job, event) {
            return protocol("The batch output queue exceeded its reserved capacity.");
        }
        Ok(())
    }

    // ---- the engine protocol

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

    /// Non-blocking refresh of live unified KV pool telemetry (`kv_pool_status` batch-v1 op).
    pub fn refresh_kv_pool(&mut self) -> SchedResult<()> {
        if !self.kv_pool_op {
            return Ok(());
        }
        self.link.send(r#"{"op":"kv_pool_status"}"#)?;
        let mut snapshot: Option<Dict> = None;
        loop {
            let reply = self.next()?;
            if !matches!(reply, Value::Dict(_)) {
                return protocol("The engine returned a non-object kv_pool_status reply.");
            }
            match str_of(&reply, "event") {
                Some("kv_pool") => {
                    if let Some(Value::Dict(d)) = reply.get("data").cloned() {
                        snapshot = Some(d);
                    } else {
                        return protocol("The engine returned an invalid kv_pool payload.");
                    }
                }
                Some("batch_end") if str_of(&reply, "op") == Some("kv_pool_status") => break,
                _ => return protocol("The engine returned an unexpected kv_pool_status reply."),
            }
        }
        if let Some(mut snap) = snapshot {
            // Merge Rust-side FIFO queue depth, LIFO-paused sessions, and active resume counts.
            if let Some(Value::Dict(sessions)) = snap.get_mut("sessions") {
                let paused_count = self.paused.len() as i64;
                let fifo_depth = self.waiting.len() as i64;
                sessions.insert("paused_count".into(), Value::Int(paused_count));
                sessions.insert("fifo_queue_depth".into(), Value::Int(fifo_depth));
                let mono = self.mono();
                if let Some(Value::List(items)) = sessions.get_mut("items") {
                    // Patch active session paused_count & prompt/generated totals when resumed.
                    for item in items.iter_mut() {
                        if let Value::Dict(d) = item {
                            let id_num = d
                                .get("id")
                                .and_then(Value::as_str)
                                .and_then(|s| s.strip_prefix("req-"))
                                .and_then(|s| s.parse::<u64>().ok());
                            if let Some(entry) = id_num.and_then(|id| self.active.get(&id)) {
                                d.insert("paused_count".into(), Value::Int(i64::from(entry.paused_count)));
                                if entry.already_emitted > 0 {
                                    d.insert("prompt_tokens".into(), Value::Int(entry.original_prompt_len));
                                    d.insert(
                                        "generated_tokens".into(),
                                        Value::Int(entry.already_emitted + entry.count),
                                    );
                                }
                            }
                        }
                    }
                    for pj in &self.paused {
                        let wait_s = (mono - pj.paused_at).max(0.0);
                        items.push(Value::Dict(crate::dict! {
                            "id" => format!("req-{}", pj.original_request_id),
                            "state" => "paused",
                            "prompt_tokens" => pj.original_prompt_len,
                            "generated_tokens" => pj.generated_tokens.len() as i64,
                            "private_pages" => 0i64,
                            "shared_prefix_pages" => 0i64,
                            "spilled_pages" => 0i64,
                            "age_s" => wait_s,
                            "queue_wait_s" => wait_s,
                            "paused_count" => i64::from(pj.paused_count),
                        }));
                    }
                }
            }
            *lock(&self.shared.kv_pool_cache) = Some((self.mono(), snap));
            self.shared.kv_pool_ready.set();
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

    /// Run the queued segment releases (`kv_pool_release` batch-v1 op) and answer their HTTP handlers. True when one ran.
    fn release_kv_pool(&mut self) -> SchedResult<bool> {
        if !self.kv_pool_release_op {
            return Ok(false);
        }
        // Take one release at a time, so that the queue limit counts the ones that still wait.
        let waiting = lock(&self.shared.kv_pool_releases).len();
        let mut released = false;
        for _ in 0..waiting {
            let Some(release) = lock(&self.shared.kv_pool_releases).pop_front() else {
                break;
            };
            if release.is_cancelled() {
                continue;
            }
            let _in_flight_guard = self.note_in_flight("kv_pool_release", self.mono(), |_| false);
            let target = i64::from(release.target_segments);
            self.send(&Value::Dict(crate::dict! {"op" => "kv_pool_release", "target_segments" => target}))?;
            let event = self.next()?;
            let data = match (str_of(&event, "event"), event.get("data")) {
                (Some("kv_pool_release"), Some(Value::Dict(data))) => data.clone(),
                _ => return protocol("The engine returned an unexpected kv_pool_release reply."),
            };
            let end = self.next()?;
            if str_of(&end, "event") != Some("batch_end") || str_of(&end, "op") != Some("kv_pool_release") {
                return protocol("The engine returned an unexpected kv_pool_release reply.");
            }
            released = true;
            // The handler may have timed out.
            let _ = release.reply.try_send(data);
        }
        Ok(released)
    }

    /// server/batch_backend.py: _validate_event
    pub fn validate_event(
        &self,
        event: &Value,
        op: &str,
        selected: &[u64],
        tokens: &mut IndexMap<u64, Vec<i64>>,
    ) -> SchedResult<()> {
        let kind = str_of(event, "event");
        let id = match as_id(event.get("request_id")) {
            Some(id) if selected.contains(&id) && self.active.contains_key(&id) => id,
            _ => return protocol("The engine returned an event for an unselected request."),
        };
        let entry = &self.active[&id];
        let Some(generation) = as_id(event.get("slot_generation")) else {
            return protocol("The engine returned an invalid sequence generation.");
        };
        if kind == Some("opened") {
            if op != "open"
                || entry.generation != 0
                || !event.get("slot_context").is_some_and(|c| py_eq(c, &Value::Int(entry.slot_context)))
            {
                return protocol("The engine returned an unexpected sequence lease.");
            }
        } else if generation != entry.generation {
            return protocol("The engine returned a stale sequence event.");
        } else if kind == Some("token") {
            let token = int_of(event.get("id"));
            let seen = tokens.entry(id).or_default();
            let invalid = !["step", "prefill", "prefill_batch", "spec_step", "verify_step"].contains(&op)
                || (!seen.is_empty() && !["spec_step", "verify_step"].contains(&op))
                || seen.len() >= SPEC_SPAN_MAX
                || !token.is_some_and(|t| (0..self.model_vocab).contains(&t))
                || entry.count + seen.len() as i64 >= entry.run_limit()
                || seen.last().is_some_and(|last| entry.job.is_stop(*last));
            if invalid {
                return protocol("The engine returned an invalid batch token.");
            }
            seen.push(token.unwrap_or_default());
        } else if kind == Some("done") {
            let seen = tokens.get(&id).map_or(&[][..], Vec::as_slice);
            let stopped = seen.last().is_some_and(|last| entry.job.is_stop(*last));
            let done = entry.count + seen.len() as i64;
            let pool_limit = is_true(event.get("pool_limit")) && !stopped && done <= entry.effective_max_tokens();
            let invalid = seen.is_empty()
                || int_of(event.get("prompt_tokens")) != Some(entry.effective_prompt_len())
                || int_of(event.get("completion_tokens")) != Some(done)
                || !(stopped || done == entry.effective_max_tokens() || pool_limit)
                || str_of(event, "finish_reason") != Some(if stopped { "stop" } else { "length" });
            if invalid {
                return protocol("The engine returned an invalid batch completion.");
            }
        } else {
            return protocol("The engine returned an unexpected batch event.");
        }
        Ok(())
    }

    /// server/batch_backend.py: _dead_end. A recoverable per-request failure (grammar dead end or
    /// decode-time unified KV pool exhaustion) in a command that publishes tokens.
    fn dead_end(event: &Value, op: &str) -> bool {
        if !is_true(event.get("recoverable")) {
            return false;
        }
        let Some(error) = str_of(event, "error") else {
            return false;
        };
        if ["step", "spec_step", "verify_step", "prefill", "prefill_batch"].contains(&op)
            && error == constraint::DEAD_END_TEXT
        {
            return true;
        }
        ["step", "spec_step", "verify_step", "prefill"].contains(&op) && error.starts_with("kv_pool_busy:")
    }

    /// server/batch_backend.py: _check_dead
    fn check_dead(&self, event: &Value, finished: &IndexSet<u64>, selected: &[u64]) -> SchedResult<u64> {
        match as_id(event.get("request_id")) {
            Some(id)
                if selected.contains(&id)
                    && !finished.contains(&id)
                    && self.active.get(&id).is_some_and(|e| {
                        event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(e.generation)))
                    }) =>
            {
                Ok(id)
            }
            _ => protocol("The engine returned an invalid dead end."),
        }
    }

    /// Validate a mid-generation LIFO pause event (may target a peer active slot not in `selected`).
    fn check_paused(&self, event: &Value, finished: &IndexSet<u64>) -> SchedResult<u64> {
        match as_id(event.get("request_id")) {
            Some(id)
                if !finished.contains(&id)
                    && self.active.get(&id).is_some_and(|e| {
                        event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(e.generation)))
                    }) =>
            {
                Ok(id)
            }
            _ => protocol("The engine returned an invalid pause event."),
        }
    }

    /// A request stops at its pause: every token up to it came, and no stop token ended the request.
    fn check_held(&self, event: &Value, selected: &[u64], tokens: &IndexMap<u64, Vec<i64>>) -> SchedResult<u64> {
        let id = self.check_dead(event, &IndexSet::new(), selected)?;
        let entry = self.entry(id)?;
        let seen = tokens.get(&id).map_or(&[][..], Vec::as_slice);
        let last = seen.last().copied();
        if entry.pause_at != Some(entry.count + seen.len() as i64) || last.is_none_or(|t| entry.job.is_stop(t)) {
            return protocol("The engine returned an invalid hold event.");
        }
        Ok(id)
    }

    /// server/batch_backend.py: _check_complete
    fn check_complete(
        &self,
        op: &str,
        selected: &[u64],
        tokens: &IndexMap<u64, Vec<i64>>,
        outcomes: [&IndexSet<u64>; 5],
    ) -> SchedResult<()> {
        let [finished, dead, paused, pool_limited, held] = outcomes;
        // validate_event, check_dead, and check_paused already rejected invalid IDs.
        if (STEP_OPS.contains(&op) || op == "prefill_batch")
            && selected.iter().any(|id| !tokens.contains_key(id) && !dead.contains(id) && !paused.contains(id))
        {
            return protocol("The engine omitted a batch token.");
        }
        let mut terminal = 0;
        for (id, seen) in tokens {
            if dead.contains(id) || paused.contains(id) {
                continue;
            }
            let entry = self.entry(*id)?;
            let last = seen.last().copied().unwrap_or(-1);
            if entry.job.is_stop(last)
                || entry.count + seen.len() as i64 == entry.effective_max_tokens()
                || pool_limited.contains(id)
            {
                if !finished.contains(id) {
                    return protocol("The engine omitted a required completion event.");
                }
                terminal += 1;
            } else if (entry.pause_at == Some(entry.count + seen.len() as i64)) != held.contains(id) {
                return protocol("The engine omitted a required hold event.");
            }
        }
        if finished.len() != terminal {
            return protocol("The engine omitted a required completion event.");
        }
        Ok(())
    }

    /// server/batch_backend.py: _speculative
    fn speculative(entry: &LiveRequest) -> bool {
        entry.job.spec() > 0 && entry.job.max_tokens() > 1
    }

    /// server/batch_backend.py: _count_rounds. One decode round per request that a step or pass served.
    pub(super) fn count_rounds(
        &self,
        tokens: &IndexMap<u64, Vec<i64>>,
        op: &str,
        reported_rows: Option<&Value>,
    ) -> SchedResult<Vec<(u64, Arc<SchedJob>)>> {
        let (nano_rows, nano_dflash, nano_dflash_max_spec) = {
            let cfg = self.shared.config();
            let nr = reported_rows.is_some() && cfg.model.arch == "nemochonk";
            let max_spec = if cfg.max_spec > 0 { cfg.max_spec } else { SPEC_SPAN_MAX as i64 - 1 };
            (nr, nr && cfg.has_dflash, max_spec)
        };
        // Mirror the native per-slot split of the 32-row target buffer.
        const NANO_ROWS: i64 = 32;
        let lookup_limit = NANO_ROWS / tokens.len().max(1) as i64 - 1;
        let asked: i64 = tokens
            .keys()
            .map(|id| match self.active.get(id) {
                Some(entry) if op != "step" && Self::speculative(entry) => {
                    let lookup =
                        if nano_rows { int_of(entry.job.payload.fields.get("lookup")).unwrap_or(0) } else { 0 };
                    // A single active Nano decoder can verify two lateral leaves (TreeRows(3..=5) = 1 + depth + 2)
                    // regardless of configured stream count. Multi-decoder passes cap MTP depth at 3.
                    // With DFlash2 active, C=1 allows up to max_spec (15) proposals and C>1 shares the 32-row buffer.
                    let depth = entry.job.spec();
                    let proposals = if nano_dflash {
                        if tokens.len() == 1 {
                            depth.min(nano_dflash_max_spec)
                        } else {
                            depth.min(lookup_limit.min(nano_dflash_max_spec))
                        }
                    } else {
                        match (nano_rows, tokens.len(), depth) {
                            (true, 1, 3..=5) => depth + 2,
                            (true, _, _) => depth.min(3),
                            _ => depth,
                        }
                    };
                    1 + proposals.max(lookup.min(lookup_limit))
                }
                _ => 1,
            })
            .sum();
        // A lookup replaces the MTP chain. Rejected proposals use rows but emit no tokens.
        let rows = if nano_rows {
            let emitted = tokens.values().map(|seen| seen.len() as i64).sum::<i64>();
            match int_of(reported_rows) {
                Some(rows) if (emitted..=asked).contains(&rows) => rows,
                _ => return protocol("The engine returned an invalid decode row count."),
            }
        } else {
            let arch = self.shared.config().model.arch.clone();
            pass_row_cap_for_arch(arch.as_str(), &self.packed_rows, tokens.len() as i64, self.streams).min(asked)
        };
        let mut stepped = Vec::new();
        for (id, seen) in tokens {
            let job = &self.entry(*id)?.job;
            let log_decode = job.with_turn(|turn| {
                for (key, increment) in [("spec_rounds", 1), ("round_tokens", seen.len() as i64)] {
                    if let Some(value) = turn.get_mut(key) {
                        *value = Value::Int(int_of(Some(value)).unwrap_or(0) + increment);
                    } else {
                        turn.insert(key.into(), Value::Int(increment));
                    }
                }
                lines::count_pass(turn, tokens.len() as i64, rows);
                true
            });
            if log_decode {
                stepped.push((*id, job.clone()));
            }
        }
        Ok(stepped)
    }

    /// server/batch_backend.py: _decode_lines. The live crucible_decode lines after a step or pass.
    /// Speculative turns with engine step counters keep the draft-counter line. Every other decoding turn
    /// writes a progress line (tokens, elapsed time, tok/s, active decoders).
    fn decode_lines(&self, stepped: &[(u64, Arc<SchedJob>)], finished: &IndexSet<u64>, dead: &IndexSet<u64>) {
        let mut t = None;
        let active_decoders = self.active.values().filter(|e| e.ready && !e.job.is_cancelled()).count() as i64;
        for (id, job) in stepped {
            if finished.contains(id) || dead.contains(id) || job.is_cancelled() {
                continue;
            }
            let owner = job.after.as_ref().unwrap_or(job);
            let now = *t.get_or_insert_with(|| self.now());
            let cap = job.think_cap_value();
            let speculative = owner.turn_get("speculative").is_some_and(|v| v.truthy())
                || job.turn_get("speculative").is_some_and(|v| v.truthy());
            let live_drafts = owner.with_turn(|o| lines::has_live_drafts(o))
                || (job.after.is_some() && job.with_turn(|c| lines::has_live_drafts(c)));
            let use_drafts = speculative && live_drafts;
            let due = owner.with_turn(|o| lines::decode_line_due(o, use_drafts, now, self.decode_line_seconds));
            if !due {
                continue;
            }
            let line = match &job.after {
                Some(first) => {
                    let cont = lock(&job.turn).clone();
                    first.with_turn(|o| {
                        if use_drafts {
                            lines::decode_line(o, Some(&cont), cap, now, self.decode_line_seconds)
                        } else {
                            lines::progress_decode_line(
                                o,
                                Some(&cont),
                                cap,
                                now,
                                self.decode_line_seconds,
                                active_decoders,
                            )
                        }
                    })
                }
                None => job.with_turn(|o| {
                    if use_drafts {
                        lines::decode_line(o, None, cap, now, self.decode_line_seconds)
                    } else {
                        lines::progress_decode_line(o, None, cap, now, self.decode_line_seconds, active_decoders)
                    }
                }),
            };
            if let Some(line) = line {
                self.emit(&line);
            }
        }
    }

    // The last engine lease reports the replay prompt, not the client's prompt. Only the
    // original opened count is known: the engine supplies the cache class at completion.
    fn restore_prompt_counts(job: &SchedJob, prompt: i64, done: &mut Dict) {
        for key in ["cache_class", "session_replay", "replay_rows"] {
            done.shift_remove(key);
        }
        done.insert("cache_class_unknown".into(), Value::Bool(true));
        let cached = int_of(job.turn_get("opened_cached").as_ref()).unwrap_or(0);
        done.insert("cached_tokens".into(), Value::Int(cached));
        done.insert("cache_hit".into(), Value::Bool(cached > 0));
        done.insert("prefill_tokens".into(), Value::Int(prompt - cached));
    }

    /// server/batch_backend.py: _publish. Deliver one command's (or one pass's) events; release its finished and
    /// dead turns.
    fn publish(
        &mut self,
        events: impl IntoIterator<Item = Value>,
        finished: &IndexSet<u64>,
        dead: &IndexSet<u64>,
    ) -> SchedResult<()> {
        let events: Vec<Value> = events.into_iter().collect();
        // The client thread can answer the last token at once, so it must find the hold already set.
        for event in events.iter().filter(|e| str_of(e, "event") == Some("held")) {
            if let Some(entry) = as_id(event.get("request_id")).and_then(|id| self.active.get(&id)) {
                entry.job.set_held(true);
            }
        }
        for event in events {
            let id = as_id(event.get("request_id")).ok_or_else(|| key_error("batch_backend.py: _publish"))?;
            let kind = str_of(&event, "event").unwrap_or_default();
            let mono = self.mono();
            let entry = self.active.get_mut(&id).ok_or_else(|| key_error("batch_backend.py: self.active[id]"))?;
            match kind {
                "opened" => {
                    // A pending grammar or refused open never takes a lease or evicts the previous resident.
                    let job = &entry.job;
                    job.set_session_key(id);
                    entry.slot_id = self.slot_lru.acquire_in_class_with_prefix(
                        entry.slot_context,
                        id,
                        Self::job_session_key(job),
                        job.ids_len().max(0) as u64,
                        &Self::job_prefix_tokens(job),
                        mono,
                    );
                    entry.generation = as_id(event.get("slot_generation")).unwrap_or_default();
                    if let Some(cached) = int_of(event.get("cached_tokens")) {
                        if (0..=entry.effective_prompt_len()).contains(&cached) {
                            // A pause can precede the first token. Replay rows belong only to this lease.
                            if entry.original_request_id.is_some() {
                                entry.resumed_cached = cached;
                            } else {
                                entry.job.turn_set("opened_cached", Value::Int(cached));
                            }
                            entry.prefilled = cached;
                            entry.restored = cached > 0;
                        }
                    }
                    if let Some(slices) = int_of(event.get("vision_slices")) {
                        if (0..=1 << 20).contains(&slices)
                            && entry.job.payload.fields.get("images").is_some_and(Value::truthy)
                        {
                            entry.vision_slices = slices;
                        }
                    }
                    let enc = if entry.vision_slices > 0 {
                        encoder_rows(entry.vision_slices, self.encoder_slice_seconds, self.prefill_rate)
                    } else {
                        0
                    };
                    entry.initial_prefill_rows = Some((entry.effective_prompt_len() - entry.prefilled).max(0) + enc);
                }
                "token" => {
                    entry.ready = true;
                    entry.count += 1;
                    if let Some(token) = int_of(event.get("id")) {
                        entry.generated_tokens.push(token);
                    }
                    if entry.last_step.is_none() {
                        entry.last_step = Some(mono);
                    }
                    if entry.job.think_cap_value() == Some(entry.already_emitted + entry.count) {
                        entry.capped_at = Some(mono);
                    }
                    let job = entry.job.clone();
                    let total_tokens = (entry.effective_prompt_len() + entry.count).max(0) as u64;
                    self.slot_lru.record_progress(id, total_tokens, mono);
                    let stamped = self.shared.stamp(&job, event);
                    self.deliver(&job, stamped)?;
                }
                "held" => entry.held = Some(mono),
                "paused" => {
                    // Mid-generation LIFO pause: keep the client SchedJob open (SSE keepalive continues)
                    // and move this lease into `self.paused` for transparent FIFO resume with zero lost tokens.
                    let entry =
                        self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
                    if self.last_prefill_id == Some(id) {
                        self.last_prefill_id = None;
                    }
                    self.slot_lru.release_if_busy(id, SlotFinishReason::Cancelled, mono);
                    self.free_contexts.push(entry.slot_context);
                    self.kv_pool_blocked = true;
                    // The preemption took the slot of a hold too. An answer now opens a new request with a reservation.
                    entry.job.set_held(false);
                    let orig_max = entry.already_emitted + entry.effective_max_tokens();
                    let orig_id = entry.original_request_id.unwrap_or(id);
                    let pj = PausedJob {
                        job: entry.job,
                        original_prompt_len: entry.original_prompt_len,
                        original_max_tokens: orig_max,
                        generated_tokens: entry.generated_tokens,
                        paused_at: mono,
                        paused_count: entry.paused_count.saturating_add(1),
                        paused_epoch: self.completion_epoch,
                        original_request_id: orig_id,
                        paused_generation: entry.generation,
                    };
                    self.insert_paused(pj);
                    self.sync_count();
                }
                "error" => {
                    let job = entry.job.clone();
                    self.slot_lru.finish_request(id, SlotFinishReason::Cancelled, None, mono);
                    let message = if str_of(&event, "error").is_some_and(|e| e.starts_with("kv_pool_busy:")) {
                        "The unified KV pool reached capacity during decode. Retry once active requests finish."
                    } else {
                        constraint::DEAD_END
                    };
                    let error = crate::dict! {"event" => "error", "error" => message, "status" => 503i64};
                    self.deliver(&job, Value::Dict(error))?;
                }
                _ => {
                    let job = entry.job.clone();
                    let slot_context = entry.slot_context;
                    let already_emitted = entry.already_emitted;
                    let original_prompt_len = entry.original_prompt_len;
                    let orig_id = entry.original_request_id.unwrap_or(id);
                    let total_tokens = (entry.effective_prompt_len() + entry.count).max(0) as u64;
                    let Value::Dict(mut done) = event else {
                        return protocol("The engine returned a non-object batch event.");
                    };
                    if entry.original_request_id.is_some() {
                        let engine_comp = int_of(done.get("completion_tokens")).unwrap_or(entry.count);
                        done.insert("prompt_tokens".into(), Value::Int(original_prompt_len));
                        done.insert("completion_tokens".into(), Value::Int(already_emitted + engine_comp));
                        Self::restore_prompt_counts(&job, original_prompt_len, &mut done);
                    }
                    if let Some(router) = &self.shared.pd {
                        router.remember(&job, &entry.generated_tokens);
                    }
                    let finish_reason = done.get("finish_reason").and_then(Value::as_str);
                    let outcome = entry.http_outcome.unwrap_or_else(|| {
                        let has_tool_calls = job.turn_get("tool_calls").is_some_and(|v| v.truthy());
                        SlotFinishReason::from_finish_reason(finish_reason, has_tool_calls)
                    });
                    self.slot_lru.finish_request(id, outcome, Some(total_tokens), mono);
                    done.insert("slot_context".into(), Value::Int(slot_context));
                    let done_val = Value::Dict(done);
                    if self.shared.config().log_prefix_cache {
                        let prompt_tokens = int_of(done_val.get("prompt_tokens"))
                            .filter(|&p| p >= 0)
                            .unwrap_or(original_prompt_len);
                        let raw_cached = int_of(done_val.get("cached_tokens"))
                            .or_else(|| int_of(job.turn_get("opened_cached").as_ref()));
                        let cached_tokens =
                            raw_cached.filter(|&c| c >= 0).map(|c| c.clamp(0, prompt_tokens)).unwrap_or(0);
                        let restore_s = lines::restore_seconds_of(&done_val);
                        let cache_control = job.wire_cache_control();
                        let crid = job.turn_get("client_request_id");
                        let line = lines::prefix_cache_line(
                            &id_value(orig_id),
                            crid.as_ref(),
                            prompt_tokens,
                            cached_tokens,
                            restore_s,
                            cache_control.as_deref(),
                        );
                        self.shared.emit(&line);
                    }
                    let stamped = self.shared.stamp(&job, done_val);
                    self.deliver(&job, stamped)?;
                }
            }
        }
        let mut ends: Vec<u64> = finished.iter().chain(dead.iter()).copied().collect();
        ends.sort_unstable();
        ends.dedup();
        for id in ends {
            self.release(id)?;
        }
        Ok(())
    }

    /// server/batch_backend.py: _copied_rows
    fn copied_rows(&mut self, id: u64, restored: Option<&Value>, cursor: bool) -> SchedResult<i64> {
        let entry = self.entry_mut(id)?;
        let rest = entry.effective_prompt_len() - entry.prefilled;
        match int_of(restored) {
            Some(r) if 0 < r && r <= rest && (cursor || r == rest) => {
                entry.prefilled += r;
                // A twin copy advances the cursor without computing rows. Attribute it to
                // this lease, never to the client's original prompt on a replay.
                if entry.original_request_id.is_some() {
                    entry.resumed_cached += r;
                } else {
                    let cached = int_of(entry.job.turn_get("opened_cached").as_ref()).unwrap_or(0);
                    entry.job.turn_set("opened_cached", Value::Int(cached + r));
                }
                Ok(r)
            }
            _ => protocol("The engine returned invalid restored rows."),
        }
    }

    /// server/batch_backend.py: _reported_rows
    fn reported_rows(&mut self, id: u64, cursor: Option<&Value>, emitted: bool) -> SchedResult<i64> {
        let entry = self.entry(id)?;
        match int_of(cursor) {
            // An exact cache hit can emit the first token from saved logits without computing a row.
            Some(c) if entry.restored && emitted && c == entry.prefilled && c == entry.effective_prompt_len() => {
                self.prefill_cursor = Some(c);
                Ok(0)
            }
            Some(c) if entry.prefilled < c && c <= entry.effective_prompt_len() => {
                let rows = c - entry.prefilled;
                self.prefill_cursor = Some(c);
                Ok(rows)
            }
            _ => protocol("The engine returned an invalid prefill cursor."),
        }
    }

    /// server/batch_backend.py: _command. Run one engine command and return its (start, end) server times. An
    /// interleaved prefill first returns verify passes for its decoders, each ended by a batch_part event.
    pub fn command(&mut self, payload: Dict, rows: Option<i64>) -> SchedResult<(f64, f64)> {
        self.run_command(payload, rows, None)
    }

    fn credit_pending_prefills(&mut self, op: &str, selected: &[u64], elapsed: f64, now: f64, rejected: bool) {
        let credit = if elapsed.is_finite() && elapsed > 0.0 { elapsed } else { 0.0 };
        match op {
            "prefill" | "prefill_batch" => {
                if !rejected {
                    for &id in selected {
                        if let Some(entry) = self.active.get_mut(&id) {
                            if !entry.ready && !entry.job.is_cancelled() {
                                entry.prefill_credit_s += credit;
                                entry.last_prefill_at = Some(now);
                                entry.credit_since_prefill_s = 0.0;
                            }
                        }
                    }
                }
                self.last_prefill_id = if op == "prefill" && !rejected && selected.len() == 1 {
                    let id = selected[0];
                    self.active.get(&id).is_some_and(|e| !e.ready && !e.job.is_cancelled()).then_some(id)
                } else {
                    None
                };
            }
            "open" => {
                // Opens (accepted KV restores or rejected validations) never credit waiting peers.
                // Only an accepted peer open clears last_prefill_id so rejected polls do not strip
                // decode credit from an actively progressing prompt.
                if !rejected {
                    for &id in selected {
                        if let Some(entry) = self.active.get_mut(&id) {
                            if !entry.ready && !entry.job.is_cancelled() {
                                entry.prefill_credit_s += credit;
                                if entry.last_prefill_at.is_some() {
                                    entry.credit_since_prefill_s += credit;
                                }
                            }
                        }
                    }
                    if self.last_prefill_id.is_some_and(|owner| !selected.contains(&owner)) {
                        self.last_prefill_id = None;
                    }
                }
            }
            _ => {
                // Non-prefill ops (decode steps, close) credit only the actively progressing prefill
                // owner so slow decode steps never push a progressing prompt overdue and never amplify
                // starvation for prompts stalled behind short follow-ups.
                if let Some(owner) = self.last_prefill_id {
                    if op == "close" && selected.contains(&owner) {
                        self.last_prefill_id = None;
                    } else if let Some(entry) = self.active.get_mut(&owner) {
                        if !entry.ready && !entry.job.is_cancelled() {
                            entry.prefill_credit_s += credit;
                            if entry.last_prefill_at.is_some() {
                                entry.credit_since_prefill_s += credit;
                            }
                        } else {
                            self.last_prefill_id = None;
                        }
                    } else {
                        self.last_prefill_id = None;
                    }
                }
            }
        }
    }

    fn run_command(
        &mut self,
        payload: Dict,
        rows: Option<i64>,
        open: Option<&super::payload::Prompt>,
    ) -> SchedResult<(f64, f64)> {
        if let Some(stub) = self.command_stub.as_mut() {
            let op = payload.get("op").and_then(Value::as_str).unwrap_or_default().to_string();
            let selected: Vec<u64> = if op == "step" || op == "verify_step" || op == "prefill_batch" {
                payload
                    .get("request_ids")
                    .and_then(Value::as_list)
                    .map(|l| l.iter().filter_map(|v| as_id(Some(v))).collect())
                    .unwrap_or_default()
            } else {
                as_id(payload.get("request_id")).into_iter().collect()
            };
            let (start, end) = stub(&payload, rows);
            let now = self.mono();
            self.credit_pending_prefills(&op, &selected, (end - start).max(0.0), now, false);
            return Ok((start, end));
        }
        let payload = Value::Dict(payload);
        let op = payload.get("op").and_then(Value::as_str).unwrap_or_default();
        let list = |key: &str| -> Vec<u64> {
            payload
                .get(key)
                .and_then(Value::as_list)
                .map(|l| l.iter().filter_map(|v| as_id(Some(v))).collect())
                .unwrap_or_default()
        };
        let request_id = as_id(payload.get("request_id"));
        let selected: Vec<u64> = if op == "step" || op == "verify_step" || op == "prefill_batch" {
            list("request_ids")
        } else {
            request_id.into_iter().collect()
        };
        let mut decoders: Vec<u64> = if op == "prefill" { list("request_ids") } else { vec![] };
        let start = self.now();
        let in_flight_now = self.mono();
        let _in_flight_guard = self.note_in_flight(op, in_flight_now, |id| selected.contains(&id) || decoders.contains(&id));
        if let Some(prompt) = open {
            let id = request_id.expect("open has a request ID");
            let mut line = format!(r#"{{"op":"open","request_id":{id}"#);
            for key in ["fork_from", "fork_children"] {
                if let Some(value) = payload.get(key).and_then(|v| as_id(Some(v))) {
                    line.push_str(&format!(r#","{key}":{value}"#));
                }
            }
            line.push_str(r#","request":"#);
            line.push_str(prompt.line());
            line.push('}');
            self.link.send_owned(line)?;
        } else {
            self.send(&payload)?;
        }
        let mut events: Vec<Value> = vec![];
        let mut tokens: IndexMap<u64, Vec<i64>> = IndexMap::new();
        let (mut finished, mut dead, mut paused, mut pool_limited, mut paused_ever, mut held) =
            (IndexSet::new(), IndexSet::new(), IndexSet::new(), IndexSet::new(), IndexSet::new(), IndexSet::new());
        let mut part: Vec<Value> = vec![];
        let mut part_tokens: IndexMap<u64, Vec<i64>> = IndexMap::new();
        let (mut part_finished, mut part_dead, mut part_paused, mut part_pool_limited, mut part_held) =
            (IndexSet::new(), IndexSet::new(), IndexSet::new(), IndexSet::new(), IndexSet::new());
        let mut part_start = start;
        let mut opened = false;
        let mut prefill_paused_in_part = false;
        let mut rejection: Option<Value> = None;
        let mut passes = 0;
        let (boundary, engine_s) = loop {
            let event = self.next()?;
            if !matches!(event, Value::Dict(_)) {
                return protocol("The engine returned a non-object batch event.");
            }
            let kind = str_of(&event, "event");
            if kind == Some("batch_end") {
                if str_of(&event, "op") != Some(op) {
                    return protocol("The engine returned the wrong batch boundary.");
                }
                if !part.is_empty() {
                    return protocol("The engine left a decode pass without its boundary.");
                }
                let engine_s = match event.get("engine_s") {
                    Some(Value::Float(f)) => Some(*f),
                    _ => None,
                };
                break (event, engine_s);
            }
            if kind == Some("batch_part") {
                if decoders.is_empty() || !events.is_empty() || str_of(&event, "op") != Some("verify_step") {
                    return protocol("The engine returned an unexpected decode pass boundary.");
                }
                self.check_complete(
                    "verify_step",
                    &decoders,
                    &part_tokens,
                    [&part_finished, &part_dead, &part_paused, &part_pool_limited, &part_held],
                )?;
                let stepped = self.count_rounds(&part_tokens, "verify_step", event.get("pass_rows"))?;
                self.publish(part.drain(..), &part_finished, &part_dead)?;
                self.decode_lines(&stepped, &part_finished, &part_dead);
                let end = self.now();
                self.trace(part_start, end, "verify_step", sorted(decoders.iter().copied()), None, None);
                self.last_step = self.mono();
                for id in part_tokens.keys() {
                    let last_step = self.last_step;
                    if let Some(entry) = self.active.get_mut(id) {
                        entry.last_step = Some(last_step);
                        entry.stepped = true;
                    }
                }
                decoders.retain(|id| {
                    ![&part_finished, &part_dead, &part_paused, &part_held].iter().any(|ended| ended.contains(id))
                });
                if request_id.is_some_and(|rid| part_paused.contains(&rid)) {
                    prefill_paused_in_part = true;
                }
                part_tokens.clear();
                part_finished.clear();
                part_dead.clear();
                part_paused.clear();
                part_pool_limited.clear();
                part_held.clear();
                part_start = end;
                passes += 1;
                continue;
            }
            if rejection.is_some() {
                return protocol("The engine returned output after a rejected open.");
            }
            let id = as_id(event.get("request_id"));
            if id.is_some_and(|id| {
                dead.contains(&id)
                    || part_dead.contains(&id)
                    || paused.contains(&id)
                    || part_paused.contains(&id)
                    || paused_ever.contains(&id)
            }) {
                return protocol("The engine returned output after a dead end.");
            }
            if kind == Some("paused") && ["step", "spec_step", "verify_step", "prefill"].contains(&op) {
                // C1: During interleaved prefill, route any paused event before batch_part (including the
                // prefilling request_id or a third peer outside `decoders`) into `part` / `part_paused`.
                let in_part = op == "prefill" && !decoders.is_empty() && events.is_empty();
                let paused_id = if in_part {
                    self.check_paused(&event, &part_finished)?
                } else {
                    self.check_paused(&event, &finished)?
                };
                paused_ever.insert(paused_id);
                if in_part {
                    part_paused.insert(paused_id);
                    part.push(event);
                } else {
                    paused.insert(paused_id);
                    events.push(event);
                }
                continue;
            }
            if kind == Some("held") {
                let in_part = id.is_some_and(|id| decoders.contains(&id)) && events.is_empty();
                let (batch, seen, set, out) = if in_part {
                    (&decoders, &part_tokens, &mut part_held, &mut part)
                } else {
                    (&selected, &tokens, &mut held, &mut events)
                };
                if !set.insert(self.check_held(&event, batch, seen)?) {
                    return protocol("The engine returned an invalid hold event.");
                }
                out.push(event);
                continue;
            }
            if kind == Some("error") && Self::dead_end(&event, op) {
                // A grammar with no legal token ends only its own request; the peers of the command go on.
                let in_part = id.is_some_and(|id| decoders.contains(&id)) && events.is_empty();
                let dead_id = if in_part {
                    self.check_dead(&event, &part_finished, &decoders)?
                } else {
                    self.check_dead(&event, &finished, &selected)?
                };
                let error = event.get("error").cloned();
                self.emit(&lines::engine_error_line_now(
                    event.get("request_id").unwrap_or(&Value::Null),
                    op,
                    error.as_ref(),
                    true,
                ));
                if in_part {
                    part_dead.insert(dead_id);
                    part.push(event);
                } else {
                    dead.insert(dead_id);
                    events.push(event);
                }
                continue;
            }
            if kind == Some("error") {
                let error = event.get("error");
                // A pending compile or kv_pool_busy FIFO wait is not an engine error: no log line.
                let is_kv_busy = op == "open"
                    && error.and_then(Value::as_str).is_some_and(|e| e.starts_with("kv_pool_busy:"));
                if !(op == "open" && (constraint::pending(error.and_then(Value::as_str)) || is_kv_busy)) {
                    let request =
                        payload.get("request_id").or(payload.get("request_ids")).cloned().unwrap_or(Value::Null);
                    self.emit(&lines::engine_error_line_now(&request, op, error, is_true(event.get("recoverable"))));
                }
                // An open may be refused before it leases a slot; a prefill may end its own request when an image
                // file fails its check (before any decode pass of the command).
                let own = op == "prefill"
                    && request_id.is_some()
                    && as_id(event.get("request_id")) == request_id
                    && part.is_empty()
                    && passes == 0
                    && match request_id.and_then(|r| self.active.get(&r)) {
                        Some(entry) => {
                            event.get("slot_generation").is_some_and(|g| py_eq(g, &id_value(entry.generation)))
                        }
                        None => return Err(key_error("batch_backend.py: _command own")),
                    };
                if (op != "open" && !own)
                    || !events.is_empty()
                    || !is_true(event.get("recoverable"))
                    || !matches!(error, Some(Value::Str(_)))
                {
                    return protocol("The engine rejected the batch command. Check its stderr log.");
                }
                rejection = Some(event);
                continue;
            }
            if id.is_some_and(|id| decoders.contains(&id)) && events.is_empty() {
                self.validate_event(&event, "verify_step", &decoders, &mut part_tokens)?;
                if kind == Some("done") {
                    let id = id.unwrap_or_default();
                    if is_true(event.get("pool_limit")) {
                        part_pool_limited.insert(id);
                    }
                    if !part_finished.insert(id) {
                        return protocol("The engine returned duplicate completion events.");
                    }
                }
                part.push(event);
                continue;
            }
            self.validate_event(&event, op, &selected, &mut tokens)?;
            if kind == Some("opened") {
                if opened {
                    return protocol("The engine returned duplicate lease events.");
                }
                opened = true;
            }
            if kind == Some("done") {
                let did = id.unwrap_or_default();
                if is_true(event.get("pool_limit")) {
                    pool_limited.insert(did);
                }
                if !finished.insert(did) {
                    return protocol("The engine returned duplicate completion events.");
                }
            }
            events.push(event);
        };
        let end = self.now();
        if let Some(rejection) = rejection {
            // Native validation promises no lease or device write; consume the boundary before recycling the slot.
            if let Some(fatal) = self.shared.fatal() {
                return Err(SchedError::Protocol(fatal));
            }
            self.trace(start, end, op, sorted(selected.iter().copied()), rows, engine_s);
            let mono_now = self.mono();
            let cmd_elapsed = (mono_now - in_flight_now).max(0.0);
            self.credit_pending_prefills(op, &selected, cmd_elapsed, mono_now, true);
            let id = request_id.ok_or_else(|| key_error("batch_backend.py: payload request_id"))?;
            let error = rejection.get("error").and_then(Value::as_str);
            if op == "open" && constraint::pending(error) {
                let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
                let resumed = self.resuming_job.take();
                self.compile_pending(entry, resumed)?;
                self.sync_count();
                return Ok((start, end));
            }
            if op == "open" && error.is_some_and(|e| e.starts_with("kv_pool_busy:")) {
                let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
                self.free_contexts.push(entry.slot_context);
                if let Some(mut pj) = self.resuming_job.take() {
                    pj.paused_epoch = self.completion_epoch;
                    self.insert_paused(pj);
                } else {
                    self.requeue(entry.job);
                }
                self.kv_pool_blocked = true;
                self.sync_count();
                return Ok((start, end));
            }
            self.resuming_job = None;
            let refused = if op == "open" { constraint::engine_refusal(error) } else { None };
            let status = constraint::refusal_status(error);
            let job = self.entry(id)?.job.clone();
            let reply = match refused {
                Some(text) => {
                    Value::Dict(crate::dict! {"event" => "error", "error" => text, "status" => status as i64})
                }
                None => error_event(if op == "prefill" { IMAGE_FAILED } else { ENGINE_REJECTED }),
            };
            self.deliver(&job, reply)?;
            self.release(id)?;
            return Ok((start, end));
        }
        if op == "open" && !opened {
            return protocol("The engine omitted a sequence lease.");
        }
        self.resuming_job = None;
        self.check_complete(op, &selected, &tokens, [&finished, &dead, &paused, &pool_limited, &held])?;
        let stepped = if STEP_OPS.contains(&op) {
            self.count_rounds(&tokens, op, boundary.get("pass_rows"))?
        } else {
            Vec::new()
        };
        if op == "close" && !events.is_empty() {
            return protocol("The engine returned output after cancellation.");
        }
        let mut rows = rows;
        let prefill_was_paused =
            op == "prefill" && (prefill_paused_in_part || request_id.is_some_and(|rid| paused.contains(&rid)));
        if op == "prefill" && !prefill_was_paused {
            let id = request_id.ok_or_else(|| key_error("batch_backend.py: payload request_id"))?;
            self.prefill_copied = if boundary.get("restored").is_some() {
                self.copied_rows(id, boundary.get("restored"), boundary.get("cursor").is_some())?
            } else {
                0
            };
            if boundary.get("cursor").is_some() {
                rows = Some(self.reported_rows(id, boundary.get("cursor"), tokens.contains_key(&id))?);
            } else if self.prefill_copied != 0 || self.entry(id)?.vision_slices != 0 {
                rows = Some(0);
            }
        }
        self.trace(start, end, op, sorted(selected.iter().copied()), rows, engine_s);
        if op == "prefill" && !prefill_was_paused {
            let id = request_id.unwrap_or_default();
            let job = self.entry(id)?.job.clone();
            job.with_turn(|turn| {
                lines::add_chunk(turn, start, end, rows);
                if !tokens.is_empty() {
                    turn.insert("t_prefill_end".into(), Value::Float(end));
                }
            });
        } else if op == "prefill_batch" {
            for &id in &selected {
                let (job, req_rows) = {
                    let entry = self.entry(id)?;
                    (entry.job.clone(), (entry.effective_prompt_len() - entry.prefilled).max(0))
                };
                job.with_turn(|turn| {
                    lines::add_chunk(turn, start, end, Some(req_rows));
                    if tokens.contains_key(&id) {
                        turn.insert("t_prefill_end".into(), Value::Float(end));
                    }
                });
            }
        }
        self.publish(events, &finished, &dead)?;
        let mono_now = self.mono();
        self.credit_pending_prefills(op, &selected, (mono_now - in_flight_now).max(0.0), mono_now, false);
        self.decode_lines(&stepped, &finished, &dead);
        Ok((start, end))
    }

    /// server/batch_backend.py: _release
    pub fn release(&mut self, id: u64) -> SchedResult<()> {
        let entry = self.active.shift_remove(&id).ok_or_else(|| key_error("batch_backend.py: _release"))?;
        if self.last_prefill_id == Some(id) {
            self.last_prefill_id = None;
        }
        self.slot_lru.release_if_busy(id, SlotFinishReason::Stop, self.mono());
        self.forget_job(&entry.job);
        self.free_contexts.push(entry.slot_context);
        self.kv_pool_blocked = false;
        self.completion_epoch = self.completion_epoch.saturating_add(1);
        Ok(())
    }

    /// server/batch_backend.py: _slot_for. The engine's rule: the smallest free slot that holds the prompt and every
    /// requested token. A kept slot is already closed in the engine, so opening a regular turn that fits a smaller
    /// kept slot would make the engine lease that kept slot instead of a larger free slot. Wait for the kept slot
    /// to clear first.
    pub fn slot_for(&self, job: &SchedJob) -> Option<i64> {
        self.slot_for_need(job.ids_len() + job.max_tokens() - 1)
    }

    fn slot_for_need(&self, need: i64) -> Option<i64> {
        let best = self.free_contexts.iter().copied().filter(|c| *c >= need).min()?;
        if self.kept.values().any(|(_, context, _)| need <= *context && *context < best) {
            return None;
        }
        Some(best)
    }

    // ---- admission

    fn take_waiting(&mut self, job: &Arc<SchedJob>) {
        if let Some(index) = self.waiting.iter().position(|j| Arc::ptr_eq(j, job)) {
            self.waiting.remove(index);
        }
    }

    /// Free pooled loop pass banks available for a new looped turn.
    /// Kept think-cap continuations reserve their pass banks until admitted, cancelled, or expired.
    pub fn free_loop_banks(&self) -> i64 {
        if self.loop_pass_banks <= 0 {
            return i64::MAX;
        }
        let active_used: i64 = self.active.values().map(|e| e.job.loop_banks_needed()).sum();
        let kept_used: i64 = self.kept.values().map(|(first, _, _)| first.loop_banks_needed()).sum();
        (self.loop_pass_banks - active_used - kept_used).max(0)
    }

    /// server/batch_backend.py: _admit. FIFO among turns that fit a free slot.
    /// Stock turns (0 loop banks) bypass a bank-blocked looped head; looped turns stay FIFO behind the head looped
    /// turn so wide requests (such as T=4) never starve behind smaller T=2 turns.
    pub fn admit(&mut self) -> SchedResult<bool> {
        while self.waiting.len() < WAITING_LIMIT || (!self.kept.is_empty() && self.successors().is_empty()) {
            match self.shared.jobs.get_nowait() {
                Some(job) => self.accept(job),
                None => break,
            }
        }
        if !self.kept.is_empty() && self.admit_successor()? {
            return Ok(true);
        }
        // Cancelled turns behind a head that waits for its disk read leave here and give back their tokens.
        if self.sweep_cancelled() {
            return Ok(true);
        }
        // Resume LIFO-paused sessions ahead of brand-new waiting sessions as soon as pages free up.
        match self.admit_paused()? {
            PausedAdmit::Admitted => return Ok(true),
            PausedAdmit::Busy => return Ok(false),
            PausedAdmit::None => {}
        }
        if self.state_disk {
            self.stage_ahead()?;
        }
        self.apply_pending_slot_outcomes();
        if self.kv_pool_blocked && !self.active.is_empty() {
            return Ok(false);
        }
        self.kv_pool_blocked = false;
        let mut looped_blocked = false;
        let snapshot: Vec<Arc<SchedJob>> = self.waiting.iter().cloned().collect();
        for (idx, job) in snapshot.iter().enumerate() {
            // continue_job queues the continuation before it cancels the first job: wait for that close.
            if let Some(after) = &job.after {
                if !job.is_cancelled() && self.running(after) {
                    return Ok(false);
                }
            }
            let slot_context;
            let mut prepared = None;
            if job.is_cancelled() {
                slot_context = None;
            } else if self.pd_retries.contains_key(&job.key()) {
                if self.compile_waits.get(&job.key()).is_some_and(|w| self.mono() < w.1) {
                    continue;
                }
                let need_banks = job.loop_banks_needed();
                if need_banks > 0 && (looped_blocked || need_banks > self.free_loop_banks()) {
                    looped_blocked = true;
                    continue;
                }
                let Some(slot) = self.slot_for(job) else { continue };
                if self.paused_blocks_slot(slot) {
                    continue;
                }
                let retry = self.pd_retries.remove(&job.key()).expect("retry is owned by the worker");
                prepared = match retry {
                    PdRetry::Preparing(rx) => match rx.try_recv() {
                        Ok(result) => result,
                        Err(mpsc::TryRecvError::Empty) => {
                            self.pd_retries.insert(job.key(), PdRetry::Preparing(rx));
                            continue;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => None,
                    },
                    PdRetry::Staging(result) => result.map(|p| *p),
                };
                // The retry can observe a disconnect after our first check.
                // A failed attachment must not start a local read or prefill.
                if job.is_cancelled() || self.shared.closed.is_set() {
                    self.take_waiting(job);
                    self.shared.add_pending(-job.reserved_tokens());
                    self.forget_job(job);
                    return Ok(true);
                }
                if self.state_disk && job.ids_len() >= self.stage_min_tokens {
                    let request = prepared.as_ref().unwrap_or(&job.payload);
                    if !self.poll_stage(job, request, STAGE_POLL_SECONDS, true, 0, true)? {
                        self.pd_retries.insert(job.key(), PdRetry::Staging(prepared.map(Box::new)));
                        return Ok(false);
                    }
                }
                slot_context = Some(slot);
            } else if let Some(wait) = self.compile_waits.get(&job.key()).copied() {
                // A turn whose grammar compiles opens again at its time; until then a later turn may take a free slot.
                if self.mono() < wait.1 {
                    continue;
                }
                let need_banks = job.loop_banks_needed();
                if need_banks > 0 && (looped_blocked || need_banks > self.free_loop_banks()) {
                    looped_blocked = true;
                    continue;
                }
                match self.slot_for(job) {
                    Some(slot) if !self.paused_blocks_slot(slot) => slot_context = Some(slot),
                    _ => continue,
                }
            } else {
                let need_banks = job.loop_banks_needed();
                if need_banks > 0 && (looped_blocked || need_banks > self.free_loop_banks()) {
                    looped_blocked = true;
                    continue;
                }
                match self.slot_for(job) {
                    Some(slot) if !self.paused_blocks_slot(slot) => slot_context = Some(slot),
                    _ => continue,
                }
                // Size/heat-aware slot protection: if admitting this cold/helper job would evict a hot large
                // resident slot (>= 100K tokens, heat > 0) AND a queued returning turn of that hot session is
                // ready for the same slot class, let the hot session reclaim its slot first.
                if let Some(slot) = slot_context {
                    if !self.slot_lru.slots().is_empty() {
                        let mono = self.mono();
                        let sk = Self::job_session_key(job);
                        let pfx = Self::job_prefix_tokens(job);
                        let ptok = job.ids_len().max(0) as u64;
                        if self.slot_lru.would_evict_hot_large(slot, ptok, sk, &pfx, mono) {
                            let hot_waiter_ready = snapshot[idx + 1..].iter().any(|other| {
                                !other.is_cancelled()
                                    && !self.compile_waits.contains_key(&other.key())
                                    && other.after.as_ref().is_none_or(|a| !self.running(a))
                                    && (other.loop_banks_needed() == 0
                                        || (!looped_blocked && other.loop_banks_needed() <= self.free_loop_banks()))
                                    && self.slot_for(other) == Some(slot)
                                    && !self.wait_for_prefix(other)
                                    && self.slot_lru.matches_hot_large_slot(
                                        slot,
                                        other.ids_len().max(0) as u64,
                                        Self::job_session_key(other),
                                        &Self::job_prefix_tokens(other),
                                    )
                            });
                            if hot_waiter_ready {
                                continue;
                            }
                        }
                    }
                }
                if self.wait_for_prefix(job) {
                    continue;
                }
                // The disk read runs before the open, so the open restores from memory (FIFO: later turns wait too).
                let position = self.position(job);
                if self.state_disk && !self.staged(job, STAGE_POLL_SECONDS, true, position, true)? {
                    return Ok(false);
                }
            }
            if self.state_disk {
                self.staging.remove(&job.key());
                self.queued_polls.remove(&job.key());
            }
            self.take_waiting(job);
            let Some(slot) = slot_context else {
                self.shared.add_pending(-job.reserved_tokens());
                self.forget_job(job);
                return Ok(true);
            };
            return self.open_waiting(job, slot, prepared);
        }
        Ok(false)
    }

    /// server/batch_backend.py: _sweep_cancelled. Remove the cancelled waiting and paused turns and give back their tokens.
    pub fn sweep_cancelled(&mut self) -> bool {
        let mut removed_any = false;
        let mut kept_paused = VecDeque::with_capacity(self.paused.len());
        while let Some(pj) = self.paused.pop_front() {
            if pj.job.is_cancelled() {
                self.forget_job(&pj.job);
                self.kv_pool_blocked = false;
                removed_any = true;
            } else {
                kept_paused.push_back(pj);
            }
        }
        self.paused = kept_paused;

        let cancelled: Vec<Arc<SchedJob>> = self.waiting.iter().filter(|j| j.is_cancelled()).cloned().collect();
        if cancelled.is_empty() {
            return removed_any;
        }
        self.waiting.retain(|j| !j.is_cancelled() || !cancelled.iter().any(|c| Arc::ptr_eq(c, j)));
        self.kv_pool_blocked = false;
        self.shared.add_pending(-cancelled.iter().map(|j| j.reserved_tokens()).sum::<i64>());
        for job in &cancelled {
            self.forget_job(job);
        }
        true
    }

    /// The preempted job got the last token below its think cap. Its client answers with a continuation, so a resume would
    /// decode past the cap. As in a held slot (append.rs), the wait ends after output_timeout or when the thought closed.
    fn waits_at_cap(&self, pj: &PausedJob) -> bool {
        let generated = pj.generated_tokens.len() as i64;
        !pj.job.is_cancelled()
            && generated < pj.original_max_tokens
            && pj.job.think_cap_value() == Some(generated)
            && self.mono() - pj.paused_at < self.output_timeout
    }

    /// True if any resumable paused job can use `slot` (anti-starvation without blocking smaller slots or
    /// unrelated jobs behind a paused job waiting at its cap or in grammar compilation backoff).
    pub(super) fn paused_blocks_slot(&self, slot: i64) -> bool {
        let now = self.mono();
        self.paused.iter().any(|pj| {
            !pj.job.is_cancelled()
                && !self.waits_at_cap(pj)
                && !self.compile_waits.get(&pj.job.key()).is_some_and(|w| now < w.1)
                && pj.original_prompt_len + pj.original_max_tokens - 1 <= slot
        })
    }

    /// Ascending by original_request_id: the strict arrival order of the resumes (M4).
    fn insert_paused(&mut self, pj: PausedJob) {
        let later = |other: &PausedJob| other.original_request_id > pj.original_request_id;
        let pos = self.paused.iter().position(later).unwrap_or(self.paused.len());
        self.paused.insert(pos, pj);
    }

    /// Re-admit the oldest eligible LIFO-paused session as soon as an older session completes or a fitting slot opens.
    /// Scans in arrival order so a paused head waiting on `compile_waits` or a larger slot class never deadlocks a
    /// smaller free slot, while preserving strict FIFO among paused jobs competing for the same slot class.
    fn admit_paused(&mut self) -> SchedResult<PausedAdmit> {
        let now = self.mono();
        let mut blocked_min_need: Option<i64> = None;
        let mut chosen: Option<(usize, i64)> = None;
        for (idx, pj) in self.paused.iter().enumerate() {
            if pj.job.is_cancelled() {
                let pj = self.paused.remove(idx).expect("checked index");
                self.forget_job(&pj.job);
                self.kv_pool_blocked = false;
                return Ok(PausedAdmit::Admitted);
            }
            if self.waits_at_cap(pj) {
                continue;
            }
            // Respect grammar compilation backoff if a resumed constrained job hit compile_pending (M1).
            if self.compile_waits.get(&pj.job.key()).is_some_and(|w| now < w.1) {
                continue;
            }
            let need = pj.original_prompt_len + pj.original_max_tokens - 1;
            let Some(slot_context) = self.slot_for_need(need) else {
                continue;
            };
            // Prevent thrash re-admission until at least one active session finishes/cancels or zero remain.
            if !self.active.is_empty() && self.completion_epoch <= pj.paused_epoch {
                blocked_min_need = Some(blocked_min_need.map_or(need, |m| m.min(need)));
                continue;
            }
            if blocked_min_need.is_some_and(|min_need| slot_context >= min_need) {
                continue;
            }
            chosen = Some((idx, slot_context));
            break;
        }
        let Some((index, slot_context)) = chosen else {
            return Ok(PausedAdmit::None);
        };
        let pj = self.paused.remove(index).expect("checked index");
        let already = pj.generated_tokens.len() as i64;
        let remaining = pj.original_max_tokens - already;
        if remaining <= 0 {
            let mut done = crate::dict! {
                "event" => "done",
                "finish_reason" => "length",
                "prompt_tokens" => pj.original_prompt_len,
                "completion_tokens" => already,
                "slot_context" => slot_context,
            };
            Self::restore_prompt_counts(&pj.job, pj.original_prompt_len, &mut done);
            if self.shared.config().log_prefix_cache {
                let prompt_tokens = pj.original_prompt_len.max(0);
                let cached_tokens = int_of(done.get("cached_tokens")).unwrap_or(0);
                let cache_control = pj.job.wire_cache_control();
                let crid = pj.job.turn_get("client_request_id");
                let line = lines::prefix_cache_line(
                    &id_value(pj.original_request_id),
                    crid.as_ref(),
                    prompt_tokens,
                    cached_tokens,
                    None,
                    cache_control.as_deref(),
                );
                self.shared.emit(&line);
            }
            let stamped = self.shared.stamp(&pj.job, Value::Dict(done));
            self.deliver(&pj.job, stamped)?;
            self.forget_job(&pj.job);
            return Ok(PausedAdmit::Admitted);
        }
        let config = self.shared.config();
        let resumed_payload = pj
            .job
            .payload
            .with_resumed_tokens(
                &pj.generated_tokens,
                remaining,
                pj.original_prompt_len,
                int_of(pj.job.turn_get("optional_think_start").as_ref()),
                &config,
            )
            .with_pause_id(pj.paused_generation, &config);
        drop(config);
        self.open_resumed(pj, slot_context, resumed_payload)
    }

    fn open_resumed(&mut self, pj: PausedJob, slot_context: i64, resumed_payload: Payload) -> SchedResult<PausedAdmit> {
        if self.next_id >= 1u128 << 64 {
            return protocol("The request ID limit was reached. Restart the worker.");
        }
        let id = self.next_id as u64;
        self.next_id += 1;
        let index = self.free_contexts.iter().position(|c| *c == slot_context).ok_or_else(|| SchedError::Other {
            kind: "ValueError".into(),
            at: "batch_backend.py: free_contexts.remove".into(),
        })?;
        self.free_contexts.remove(index);
        let already = pj.generated_tokens.len() as i64;
        let mut entry = LiveRequest::new(pj.job.clone());
        entry.already_emitted = already;
        entry.original_prompt_len = pj.original_prompt_len;
        entry.resumed_prompt_len = Some(pj.original_prompt_len + already);
        entry.resumed_max_tokens = Some(pj.original_max_tokens - already);
        entry.pause_at = int_of(resumed_payload.fields.get("pause_at"));
        entry.generated_tokens = pj.generated_tokens.clone();
        entry.paused_count = pj.paused_count;
        entry.original_request_id = Some(pj.original_request_id);
        entry.admitted_at = self.mono();
        entry.slot_context = slot_context;
        pj.job.set_wire_cache_control(resumed_payload.fields.get("cache_control").and_then(Value::as_str));
        self.active.insert(id, entry);
        self.resuming_job = Some(pj);
        self.sync_count();
        let mut payload = crate::dict! {"op" => "open", "request_id" => id_value(id)};
        let prompt = resumed_payload.prompt.as_ref().filter(|_| self.command_stub.is_none());
        if prompt.is_none() {
            payload.insert("request".into(), Value::Dict((*resumed_payload).clone()));
        }
        self.run_command(payload, None, prompt)?;
        // A spill can finish after the last peer closes. A successful retry then
        // clears the capacity block without another completion to advance the epoch.
        if self.active.contains_key(&id) {
            self.kv_pool_blocked = false;
            return Ok(PausedAdmit::Admitted);
        }
        Ok(if self.kv_pool_blocked { PausedAdmit::Busy } else { PausedAdmit::Admitted })
    }

    /// server/batch_backend.py: _compile_pending. The engine refused the open because the grammar still compiles:
    /// the turn holds no slot meanwhile, goes back to its place in the line and opens again after
    /// COMPILE_POLL_SECONDS. Other turns may take the free slot. After COMPILE_WAIT_SECONDS it ends with
    /// COMPILE_TIMEOUT.
    fn compile_pending(&mut self, entry: LiveRequest, resumed: Option<PausedJob>) -> SchedResult<()> {
        let job = entry.job.clone();
        self.free_contexts.push(entry.slot_context);
        let now = self.mono();
        let first = self.compile_waits.get(&job.key()).map_or(now, |w| w.0);
        if now - first > constraint::COMPILE_WAIT_SECONDS {
            self.deliver(&job, error_event(constraint::COMPILE_TIMEOUT))?;
            self.forget_job(&job);
            return Ok(());
        }
        self.compile_waits.insert(job.key(), (first, now + constraint::COMPILE_POLL_SECONDS));
        if let Some(pj) = resumed {
            // M1: Preserve paused resume state (already_emitted + generated_tokens) instead of downgrading to waiting.
            self.insert_paused(pj);
        } else {
            self.requeue(job);
        }
        Ok(())
    }

    /// server/batch_backend.py: _forget_job
    pub fn forget_job(&mut self, job: &Arc<SchedJob>) {
        job.set_held(false);
        if self.shared.pd.is_some() {
            lock(&job.pd_lease).take();
        }
        self.pd_retries.remove(&job.key());
        self.compile_waits.remove(&job.key());
        self.prefix_waits.remove(&job.key());
        if self.state_disk {
            self.staging.remove(&job.key());
            self.queued_polls.remove(&job.key());
        }
        self.shared.forget_job(job);
        self.sync_count();
    }

    // ---- the disk tier

    /// server/batch_backend.py: _stageable
    fn stageable(&self, job: &Arc<SchedJob>) -> bool {
        !self.pd_retries.contains_key(&job.key())
            && !job.is_cancelled()
            && job.payload.fields.get("cache_control").and_then(Value::as_str) == Some("auto")
            && job.ids_len() >= self.stage_min_tokens
    }

    /// server/batch_backend.py: _stage_ahead. Start the disk read of the turn next in line; the later long turns of
    /// the first STAGE_AHEAD poll only a read that they hold, and say that they wait (read=0).
    fn stage_ahead(&mut self) -> SchedResult<()> {
        let mut position = 0;
        let now = self.mono();
        let head: Vec<Arc<SchedJob>> = self.waiting.iter().take(STAGE_AHEAD).cloned().collect();
        for job in head {
            if !self.stageable(&job) {
                continue;
            }
            let holds = self.staging.get(&job.key()).is_some_and(|r| r.state == "reading" || r.state == "ready");
            if position == 0 || holds {
                self.staged(&job, STAGE_AHEAD_POLL_SECONDS, false, position, position == 0)?;
            } else if now - self.queued_polls.get(&job.key()).copied().unwrap_or(-STAGE_REFRESH_SECONDS)
                >= STAGE_REFRESH_SECONDS
            {
                let tag = self.job_tag(&job);
                let reply = self.stage_request(&job.payload, position, false, tag)?;
                if reply.tag != 0 {
                    job.turn_set("state_disk_tag", Value::Int(reply.tag));
                }
                self.queued_polls.insert(job.key(), now);
            }
            position += 1;
        }
        Ok(())
    }

    /// server/batch_backend.py: _position. The turn's place among the waiting long turns.
    pub(super) fn position(&self, job: &Arc<SchedJob>) -> i64 {
        let mut position = 0;
        for other in &self.waiting {
            if Arc::ptr_eq(other, job) {
                return position;
            }
            if self.stageable(other) {
                position += 1;
            }
        }
        position
    }

    /// server/batch_backend.py: _staged. True when the job may open: no disk read, a finished read, or a read that
    /// took too long.
    pub fn staged(
        &mut self,
        job: &Arc<SchedJob>,
        poll_seconds: f64,
        opening: bool,
        position: i64,
        read: bool,
    ) -> SchedResult<bool> {
        // Only probe a remote ticket at admission. The engine skips live
        // imports and stages a local disk prefix if the ticket expired.
        let ticket = opening && job.payload.fields.contains_key("pd_ticket") && job.ids_len() >= self.stage_min_tokens;
        if !ticket && !self.stageable(job) {
            return Ok(true);
        }
        self.poll_stage(job, &job.payload, poll_seconds, opening, position, read)
    }

    fn poll_stage(
        &mut self,
        job: &Arc<SchedJob>,
        request: &Payload,
        poll_seconds: f64,
        opening: bool,
        position: i64,
        read: bool,
    ) -> SchedResult<bool> {
        let now = self.mono();
        let key = job.key();
        let none_poll = if opening { STAGE_POLL_SECONDS } else { STAGE_NONE_POLL_SECONDS };
        let due = match self.staging.get(&key) {
            None => true,
            Some(r) => {
                (r.state == "reading" && now - r.polled >= poll_seconds)
                    || (r.state == "ready" && now - r.polled >= STAGE_REFRESH_SECONDS)
                    || (r.state == "none" && now - r.polled >= none_poll)
            }
        };
        if due {
            let tag = self.job_tag(job);
            let reply = self.stage_request(request, position, read, tag)?;
            if let Some(best) = reply.best {
                job.turn_set("stage_best_tokens", Value::Int(best));
            }
            if let Some(wait) = &reply.wait {
                job.turn_set("stage_wait_cause", Value::str(wait));
            }
            let record = match self.staging.get_mut(&key) {
                None => {
                    let record = StageRecord {
                        state: reply.state.clone(),
                        since: now,
                        polled: now,
                        wait_from: now,
                        reason: reply.reason.clone(),
                        slot_from: None,
                    };
                    self.staging.insert(key, record);
                    &self.staging[&key]
                }
                Some(record) => {
                    // The engine dropped the ready read and reads it again: a new wait.
                    if reply.state == "reading"
                        && (record.state == "ready" || now - record.polled >= STAGE_REFRESH_SECONDS)
                    {
                        record.since = now;
                        record.wait_from = now;
                    }
                    // Card 546: a new reply reason is progress.
                    if reply.state != "reading" || record.state != "reading" || record.reason != reply.reason {
                        record.wait_from = now;
                    }
                    record.state = reply.state.clone();
                    record.polled = now;
                    record.reason = reply.reason.clone();
                    &*record
                }
            };
            let since = record.since;
            job.with_turn(|turn| {
                turn.insert("state_disk".into(), Value::str(&reply.state));
                turn.insert("state_disk_wait_s".into(), Value::Float(now - since));
                turn.insert("state_disk_reason".into(), Value::str(&reply.reason));
                let polls = int_of(turn.get("state_disk_polls")).unwrap_or(0);
                turn.insert("state_disk_polls".into(), Value::Int(polls + 1));
                turn.insert("state_disk_tokens".into(), Value::Int(reply.tokens));
                if reply.tag != 0 {
                    turn.insert("state_disk_tag".into(), Value::Int(reply.tag));
                }
            });
        }
        let bound = self.read_bound_of(job);
        let record = self.staging.get_mut(&key).ok_or_else(|| key_error("batch_backend.py: staging"))?;
        if opening && record.slot_from.is_none() && record.state == "reading" {
            record.slot_from = Some(now);
            record.wait_from = now;
        }
        if record.state != "reading" {
            return Ok(true);
        }
        if let Some(slot_from) = record.slot_from {
            return Ok(now - slot_from > bound);
        }
        Ok(now - record.wait_from > self.stage_wait_seconds)
    }

    /// server/batch_backend.py: _read_bound. How long a turn with a free slot waits for its read.
    pub fn read_bound(job: &SchedJob) -> f64 {
        let tokens = job.turn_get("state_disk_tokens").and_then(|v| int_of(Some(&v))).unwrap_or(0);
        STAGE_WAIT_CAP_SECONDS.min((2.0 * STAGE_WAIT_SECONDS).max(tokens as f64 / STAGE_COLD_TOKENS_PER_S))
    }

    fn read_bound_of(&self, job: &SchedJob) -> f64 {
        let tokens = job.turn_get("state_disk_tokens").and_then(|v| int_of(Some(&v))).unwrap_or(0);
        STAGE_WAIT_CAP_SECONDS.min((2.0 * self.stage_wait_seconds).max(tokens as f64 / self.stage_cold_tokens_per_s))
    }

    /// server/batch_backend.py: _job_tag. The turn's tag on the engine's stage lines; 0 without stage_job.
    pub(super) fn job_tag(&mut self, job: &SchedJob) -> i64 {
        if !self.stage_job {
            return 0;
        }
        if let Some(tag) = job.turn_get("state_disk_job").and_then(|v| int_of(Some(&v))) {
            return tag;
        }
        self.stage_jobs += 1;
        job.turn_set("state_disk_job", Value::Int(self.stage_jobs));
        self.stage_jobs
    }

    fn stage_request(
        &mut self,
        request: &super::payload::Payload,
        position: i64,
        read: bool,
        job: i64,
    ) -> SchedResult<StageReply> {
        use std::fmt::Write;
        if let Some(prompt) = request.prompt.as_ref().filter(|_| self.stage_stub.is_none()) {
            let mut line = String::with_capacity(prompt.line().len() + 128);
            write!(line, r#"{{"op":"stage","request":{}"#, prompt.line()).expect("string write");
            if position != 0 {
                write!(line, r#","position":{position}"#).expect("string write");
            }
            if !read {
                line.push_str(r#","read":0"#);
            }
            if job != 0 {
                write!(line, r#","job":{job}"#).expect("string write");
            }
            line.push('}');
            self.link.send_owned(line)?;
            return self.stage_reply();
        }
        self.stage(request, position, read, job)
    }

    /// server/batch_backend.py: _stage. One stage command (no device work).
    pub fn stage(&mut self, request: &Dict, position: i64, read: bool, job: i64) -> SchedResult<StageReply> {
        if let Some(stub) = self.stage_stub.as_mut() {
            return Ok(stub(request, position, read, job));
        }
        let mut command = crate::dict! {"op" => "stage", "request" => Value::Dict(request.clone())};
        if position != 0 {
            command.insert("position".into(), Value::Int(position));
        }
        if !read {
            command.insert("read".into(), Value::Int(0));
        }
        if job != 0 {
            command.insert("job".into(), Value::Int(job));
        }
        self.send(&Value::Dict(command))?;
        self.stage_reply()
    }

    fn stage_reply(&mut self) -> SchedResult<StageReply> {
        let mut staged: Option<StageReply> = None;
        loop {
            let event = self.next()?;
            if !matches!(event, Value::Dict(_)) {
                return protocol("The engine returned a non-object batch event.");
            }
            if str_of(&event, "event") == Some("batch_end") {
                return match (str_of(&event, "op"), staged) {
                    (Some("stage"), Some(reply)) => Ok(reply),
                    _ => protocol("The engine returned the wrong stage boundary."),
                };
            }
            let state = str_of(&event, "state").filter(|s| STAGE_STATES.contains(s));
            let tokens = int_of(event.get("tokens"));
            let (Some(state), Some(tokens), None, Some("staged")) =
                (state, tokens, staged.as_ref(), str_of(&event, "event"))
            else {
                return protocol("The engine returned an invalid stage event.");
            };
            let reason = match event.get("reason") {
                None => "-".to_string(),
                Some(Value::Str(r))
                    if r == "-"
                        || ((1..=24).contains(&r.len())
                            && r.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')) =>
                {
                    r.clone()
                }
                Some(_) => "other".to_string(),
            };
            let tag = match event.get("tag") {
                None => 0,
                v => match int_of(v) {
                    Some(t) if t >= 0 => t,
                    _ => return protocol("The engine returned an invalid stage event."),
                },
            };
            let best = match event.get("best") {
                None | Some(Value::Null) => None,
                v => match int_of(v) {
                    Some(b) if b >= 0 => Some(b),
                    _ => return protocol("The engine returned an invalid stage event."),
                },
            };
            let wait = str_of(&event, "wait").filter(|w| lines::STAGE_WAIT_CAUSES.contains(w)).map(String::from);
            staged = Some(StageReply { state: state.into(), reason, tokens, tag, best, wait });
        }
    }

    /// server/batch_backend.py: _open
    fn open_waiting(&mut self, job: &Arc<SchedJob>, slot_context: i64, prepared: Option<Payload>) -> SchedResult<bool> {
        // A submitter can run while open waits on the engine. Keep the reservation until we know
        // whether the engine put this job back in the queue. Never hold the lock over I/O.
        let result = self.open_with(job, slot_context, prepared, None);
        if !self.waiting.iter().any(|waiting| Arc::ptr_eq(waiting, job)) {
            self.shared.add_pending(-job.reserved_tokens());
        }
        result
    }

    pub fn open(&mut self, job: &Arc<SchedJob>, slot_context: i64) -> SchedResult<bool> {
        self.open_with(job, slot_context, None, None)
    }

    /// fork_from: the lease that this job copies (fork.rs).
    pub(super) fn open_with(
        &mut self,
        job: &Arc<SchedJob>,
        slot_context: i64,
        prepared: Option<Payload>,
        fork_from: Option<u64>,
    ) -> SchedResult<bool> {
        if let Some(stub) = self.open_stub.as_mut() {
            return Ok(stub(job, slot_context));
        }
        if self.next_id >= 1u128 << 64 {
            return protocol("The request ID limit was reached. Restart the worker.");
        }
        let id = self.next_id as u64;
        self.next_id += 1;
        let index = self.free_contexts.iter().position(|c| *c == slot_context).ok_or_else(|| SchedError::Other {
            kind: "ValueError".into(),
            at: "batch_backend.py: free_contexts.remove".into(),
        })?;
        self.free_contexts.remove(index);
        self.prefix_waits.remove(&job.key());
        // A copied slot has the whole prompt, so no peer waits for a part of it.
        let (cut, upgraded_shared) = if fork_from.is_some() { (0, None) } else { self.plan_prefix(job) };
        let mut entry = LiveRequest::new(job.clone());
        entry.prefix_cut = cut;
        entry.admitted_at = self.mono();
        entry.slot_context = slot_context;
        self.apply_pending_slot_outcomes();
        self.active.insert(id, entry);
        let now = self.now();
        job.with_turn(|turn| {
            turn.insert("request_id".into(), id_value(id));
            turn.insert("t_admit".into(), Value::Float(now));
            turn.insert("t_first_gpu".into(), Value::Float(now));
            let submit = turn.get("t_submit").and_then(|v| {
                lines::int_of(Some(v)).map(|i| i as f64).or(match v {
                    Value::Float(f) => Some(*f),
                    _ => None,
                })
            });
            turn.insert("queued".into(), Value::Bool(submit.is_some_and(|s| now - s > QUEUED_SECONDS)));
        });
        self.sync_count();
        let mut payload = crate::dict! {"op" => "open", "request_id" => id_value(id)};
        if let Some(leader) = fork_from {
            payload.insert("fork_from".into(), id_value(leader));
        }
        let children = self.fork_children(job);
        if children != 0 {
            payload.insert("fork_children".into(), Value::Int(children as i64));
        }
        let upgraded = if prepared.is_none() {
            upgraded_shared.map(|n| job.payload.with_shared_prefix(n))
        } else {
            None
        };
        let request = prepared.as_ref().or(upgraded.as_ref()).unwrap_or(&job.payload);
        job.set_wire_cache_control(request.fields.get("cache_control").and_then(Value::as_str));
        let prompt = request.prompt.as_ref().filter(|_| self.command_stub.is_none());
        if prompt.is_none() {
            payload.insert("request".into(), Value::Dict((**request).clone()));
        }
        self.run_command(payload, None, prompt)?;
        if !self.active.contains_key(&id) {
            if let Some(p) = prepared {
                if self.waiting.iter().any(|w| Arc::ptr_eq(w, job)) {
                    self.pd_retries.insert(job.key(), PdRetry::Staging(Some(Box::new(p))));
                }
            }
            if self.kv_pool_blocked {
                // Requeued to waiting due to kv_pool_busy; yield so the worker loop sleeps instead of spinning.
                return Ok(false);
            }
        }
        if let (Some(router), Some(entry)) = (&self.shared.pd, self.active.get(&id)) {
            if let Some(lease) = lock(&job.pd_lease).take() {
                if entry.prefilled < job.ids_len() {
                    self.emit(&format!("pd_duplicate rows={} cached={}", job.ids_len(), entry.prefilled));
                }
                lease.claim();
            }
            let threshold = job.pd_threshold.swap(0, std::sync::atomic::Ordering::Relaxed);
            let cached = entry.prefilled as usize;
            if threshold != 0 && (job.ids_len() as usize).saturating_sub(cached) >= threshold && !job.is_cancelled() {
                if let Some(task) = router.prepare_miss(job, cached) {
                    const MAX_PD_WORKERS: usize = 16;
                    let workers = self.pd_workers.get_or_insert_with(|| Arc::new(()));
                    // One permanent owner plus up to one permit per helper.
                    if Arc::strong_count(workers) > MAX_PD_WORKERS {
                        return Ok(true); // Saturated: keep the current local lease.
                    }
                    let permit = workers.clone();
                    // Open reported fewer cached rows than the hint predicted. Close
                    // before prefill, keeping job ownership, cancellation and the queue
                    // reservation. Only the worker can reopen the job or touch a slot.
                    self.command(crate::dict! {"op" => "close", "request_id" => id_value(id)}, None)?;
                    self.active.shift_remove(&id);
                    if self.last_prefill_id == Some(id) {
                        self.last_prefill_id = None;
                    }
                    self.slot_lru.release_if_busy(id, SlotFinishReason::Cancelled, self.mono());
                    self.free_contexts.push(slot_context);
                    self.requeue(job.clone());
                    let (tx, rx) = mpsc::channel();
                    self.pd_retries.insert(job.key(), PdRetry::Preparing(rx));
                    let job = job.clone();
                    let shared = self.shared.clone();
                    // A failed spawn disconnects the channel and falls back locally.
                    let _ = std::thread::Builder::new().name("pd-retry".into()).spawn(move || {
                        let _permit = permit;
                        let mut gone = || job.is_cancelled() || shared.closed.is_set();
                        let prepared = if gone() { None } else { task.run(&mut gone).ok().flatten() };
                        let _ = tx.send(prepared);
                        shared.work_ready.set();
                    });
                    self.sync_count();
                }
            }
        }
        Ok(true)
    }

    /// server/batch_backend.py: _cancelled. Close the cancelled leases; a first job whose continuation is queued
    /// keeps its slot for it.
    pub fn cancelled(&mut self) -> SchedResult<bool> {
        let mut progress = false;
        let ids: Vec<u64> = self.active.keys().copied().collect();
        for request_id in ids {
            let Some(entry) = self.active.get(&request_id) else { continue };
            if !entry.job.is_cancelled() {
                continue;
            }
            let job = entry.job.clone();
            if !entry.ready {
                // Start plan B1a: the prompt rows that this prefill computed and nobody uses.
                let prefilled = entry.prefilled;
                job.with_turn(|turn| {
                    let opened = if entry.original_request_id.is_some() {
                        entry.resumed_cached
                    } else {
                        int_of(turn.get("opened_cached")).unwrap_or(0)
                    };
                    turn.insert("cancel_prefill_tokens".into(), Value::Int((prefilled - opened).max(0)));
                });
            }
            self.command(crate::dict! {"op" => "close", "request_id" => id_value(request_id)}, None)?;
            let follow = job.successor();
            match follow {
                Some(follow) if !follow.is_cancelled() && !self.running(&follow) => {
                    let entry = self
                        .active
                        .shift_remove(&request_id)
                        .ok_or_else(|| key_error("batch_backend.py: active.pop"))?;
                    let now = self.mono();
                    self.slot_lru.finish_request(request_id, SlotFinishReason::Length, None, now);
                    self.forget_job(&job);
                    self.kept.insert(job.key(), (job.clone(), entry.slot_context, now));
                }
                _ => {
                    let now = self.mono();
                    self.slot_lru.finish_request(request_id, SlotFinishReason::Cancelled, None, now);
                    self.release(request_id)?;
                }
            }
            progress = true;
        }
        self.sync_count();
        Ok(progress)
    }

    /// server/batch_backend.py: _running
    pub fn running(&self, job: &Arc<SchedJob>) -> bool {
        self.active.values().any(|entry| Arc::ptr_eq(&entry.job, job))
    }

    /// server/batch_backend.py: _successors
    fn successors(&self) -> Vec<Arc<SchedJob>> {
        self.waiting
            .iter()
            .filter(|j| j.after.as_ref().is_some_and(|a| self.kept.contains_key(&a.key())))
            .cloned()
            .collect()
    }

    /// server/batch_backend.py: _admit_successor. Open the continuation of a kept slot first. A cancelled
    /// continuation, or one that never arrives within KEEP_SECONDS, frees the slot.
    fn admit_successor(&mut self) -> SchedResult<bool> {
        let now = self.mono();
        // Admitting smaller kept classes first avoids a larger kept successor taking a smaller kept slot.
        let mut kept: Vec<(usize, Arc<SchedJob>, i64, f64)> =
            self.kept.iter().map(|(k, (first, slot, since))| (*k, first.clone(), *slot, *since)).collect();
        kept.sort_by_key(|(_, _, slot, _)| *slot);
        for (key, first, slot_context, since) in kept {
            // A successor that nobody holds any more can never open: it counts as cancelled.
            let follow = first.successor();
            let gone = follow.as_ref().is_none_or(|f| f.is_cancelled());
            let queued = follow.as_ref().is_some_and(|f| self.waiting.iter().any(|j| Arc::ptr_eq(j, f)));
            if gone || now - since > self.keep_seconds {
                self.kept.shift_remove(&key);
                self.free_contexts.push(slot_context);
                self.kv_pool_blocked = false;
                self.completion_epoch = self.completion_epoch.saturating_add(1);
                if let (true, true, Some(follow)) = (gone, queued, follow.as_ref()) {
                    self.take_waiting(follow);
                    self.shared.add_pending(-follow.ids_len());
                    self.forget_job(follow);
                }
                return Ok(true);
            }
            if let (true, Some(follow)) = (queued, follow) {
                let reserved = first.loop_banks_needed();
                let need_banks = follow.loop_banks_needed();
                if self.loop_pass_banks > 0 && need_banks > reserved.saturating_add(self.free_loop_banks()) {
                    continue;
                }
                let need = follow.ids_len() + follow.max_tokens() - 1;
                let chosen = self
                    .free_contexts
                    .iter()
                    .copied()
                    .chain(self.kept.values().map(|(_, context, _)| *context))
                    .filter(|c| *c >= need)
                    .min();
                let Some(chosen) = chosen else {
                    self.kept.shift_remove(&key);
                    self.free_contexts.push(slot_context);
                    self.kv_pool_blocked = false;
                    self.completion_epoch = self.completion_epoch.saturating_add(1);
                    return Ok(true);
                };
                self.kept.shift_remove(&key);
                self.take_waiting(&follow);
                self.free_contexts.push(slot_context);
                if !self.free_contexts.contains(&chosen) {
                    // Engine FreeSlot picks a kept slot of another class; swap that kept entry to slot_context.
                    if let Some((_, (_, other_ctx, _))) = self.kept.iter_mut().find(|(_, (_, ctx, _))| *ctx == chosen) {
                        if let Some(pos) = self.free_contexts.iter().position(|c| *c == slot_context) {
                            self.free_contexts.remove(pos);
                        }
                        *other_ctx = slot_context;
                        self.free_contexts.push(chosen);
                    }
                }
                return self.open_waiting(&follow, chosen, None);
            }
        }
        Ok(false)
    }

    // ---- scheduling

    /// server/batch_backend.py: _ready. The ready decoders with output room; a paused client that stays full for
    /// output_timeout gets the terminal error and its job is cancelled.
    pub fn ready(&mut self) -> SchedResult<Vec<u64>> {
        let mut ready = Vec::with_capacity(self.active.len());
        let now = self.mono();
        for (&id, entry) in &mut self.active {
            if entry.job.is_cancelled() || entry.held.is_some() {
                continue;
            }
            // Room for one step's tokens plus done; a speculative step can publish the engine's span (8 by default).
            let room = if Self::speculative(entry) { self.spec_span + 1 } else { 3 };
            let events = &entry.job.events;
            if events.qsize() + room <= events.maxsize() {
                entry.paused_since = None;
                if entry.ready {
                    ready.push(id);
                }
            } else if entry.paused_since.is_none() {
                entry.paused_since = Some(now);
            } else if entry.paused_since.is_some_and(|since| now - since >= self.output_timeout) {
                // Two slots stay free while paused, so the terminal error needs no network wait.
                if !self.shared.try_deliver(&entry.job, error_event(OUTPUT_TIMED_OUT)) {
                    return protocol("The batch output queue exceeded its reserved capacity.");
                }
                entry.job.cancel_job();
            }
        }
        Ok(ready)
    }

    /// server/batch_backend.py: _pending_prefills
    pub fn pending_prefills(&self) -> Vec<PendingPrefill> {
        self.active
            .iter()
            .filter(|(_, entry)| !entry.ready && !entry.job.is_cancelled())
            .map(|(id, entry)| {
                let rem = entry.effective_prompt_len() - entry.prefilled + self.encoder_rows_of(entry);
                let init = entry.initial_prefill_rows.map_or(rem, |v| v.max(rem));
                PendingPrefill {
                    initial_remaining: init,
                    credit_s: entry.prefill_credit_s,
                    last_progress_at: entry.last_prefill_at,
                    progress_credit_s: entry.credit_since_prefill_s,
                    continuation: entry.job.after.is_some() || entry.already_emitted > 0,
                    ..PendingPrefill::new(*id, rem, entry.admitted_at)
                }
            })
            .collect()
    }

    /// server/batch_backend.py: _encoder_rows
    fn encoder_rows_of(&self, entry: &LiveRequest) -> i64 {
        if entry.vision_slices == 0 {
            return 0;
        }
        encoder_rows(entry.vision_slices, self.encoder_slice_seconds, self.prefill_rate)
    }

    /// server/batch_backend.py: _prefill. One prompt chunk (or one encoder slice), with the decoders that can decode
    /// inside it.
    pub fn prefill(&mut self, id: u64) -> SchedResult<()> {
        // A terminal reply releases its job immediately. Only these scalars feed the rate estimate.
        let (total, prefilled, head, vision_slices) = {
            let entry = self.entry(id)?;
            (entry.effective_prompt_len(), entry.prefilled, entry.restored, entry.vision_slices)
        };
        let mut rows = 0;
        if let Some(grid) = self.prefill_rows {
            // Rows 0 is the engine's small-row path, which uses kMaxRows chunks.
            let chunk = if grid == 0 { SMALL_ROW_CHUNK } else { grid };
            rows = chunk.min(total - prefilled).max(0);
        }
        let mut payload = crate::dict! {"op" => "prefill", "request_id" => id_value(id)};
        let decoders = self.interleave_decoders(id, rows)?;
        if !decoders.is_empty() {
            payload.insert("request_ids".into(), ids_value(&decoders));
            payload.insert("every".into(), Value::Int(self.prefill_interleave));
        }
        self.prefill_cursor = None;
        self.prefill_copied = 0;
        // Decoders that this chunk holds back (not the ones that decode inside it): they wait for the whole chunk.
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| {
                **other_id != id && other.ready && !decoders.contains(other_id) && !other.job.is_cancelled()
            })
            .map(|(_, other)| other.job.clone())
            .collect();
        let (start, end) = self.command(payload, self.prefill_rows.map(|_| rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        let measured = self.prefill_cursor.is_some();
        let alive = self.active.contains_key(&id);
        if let Some(cursor) = self.prefill_cursor {
            rows = cursor - prefilled - self.prefill_copied;
        } else if self.prefill_copied != 0 {
            rows = 0; // the copy already moved the progress (_copied_rows)
        } else if vision_slices != 0 {
            // A command without a cursor ran one encoder slice and no prompt row.
            if let Some(entry) = self.active.get_mut(&id) {
                entry.vision_slices -= 1;
            }
            rows = 0;
            // One slice, about 76 ms. A command with decoders attached or a failed slice is no slice time (review-vs).
            if elapsed > 0.0 && decoders.is_empty() && alive {
                let sample = elapsed.clamp(ENCODER_SLICE_BAND.0, ENCODER_SLICE_BAND.1);
                self.encoder_slice_seconds = 0.7 * self.encoder_slice_seconds + 0.3 * sample;
            }
        }
        if let Some(entry) = self.active.get_mut(&id) {
            entry.prefilled += rows;
            entry.restored = false;
            let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
            // Without an engine cursor, rows are scheduled prompt rows: a restored tail's head chunk runs fewer.
            let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
            let chunk_rows = (measured || self.prefill_copied != 0 || vision_slices != 0).then_some(rows);
            let line =
                lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), chunk_rows);
            self.emit(&line);
        }
        // The rate feeds aging deadlines for bulk chunks. A small head chunk, or a head chunk of unknown size,
        // would skew it (an 8-row head counted as 4096 rows reads as 40K tok/s).
        let small = rows <= SMALL_ROW_CHUNK && self.prefill_rows.is_some_and(|r| r != 0);
        if alive && rows > 0 && elapsed > 0.0 && !small && (measured || !head) {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    /// server/batch_backend.py: _step_clock. The last step of the ready decoder that waited longest: decode_max
    /// counts from there (train 13 audit L2).
    pub fn step_clock(&self, ready: &[u64]) -> f64 {
        let clocks: Vec<f64> = ready.iter().filter_map(|id| self.active.get(id).and_then(|e| e.last_step)).collect();
        if clocks.is_empty() {
            return self.last_step;
        }
        clocks.into_iter().fold(f64::INFINITY, f64::min)
    }

    /// server/batch_backend.py: _interleave_decoders. Ready decoders that can decode inside this chunk, each with
    /// output room for every pass of it.
    pub fn interleave_decoders(&mut self, id: u64, rows: i64) -> SchedResult<Vec<u64>> {
        if self.prefill_interleave == 0 || rows <= SMALL_ROW_CHUNK || rows < self.interleave_min_rows {
            return Ok(vec![]);
        }
        // Multi-pass layer-boundary interleave needs queue room for every pass of this chunk.
        // Only the legacy 512-row exact/fallback Nano grid runs a single pre-chunk verify pass.
        let nano_single_pass = self.shared.config().model.arch == "nemochonk"
            && self.prefill_rows.is_some_and(|r| r <= NANO_CONTENDED_ROWS);
        let need = if nano_single_pass {
            PASS_EVENTS
        } else {
            PASS_EVENTS * interleave_passes(self.prefill_interleave, self.model_layers)
        };
        let ready = self.ready()?;
        let decoders: Vec<u64> = ready
            .into_iter()
            .filter(|r| *r != id)
            .filter(|r| {
                let events = &self.active[r].job.events;
                events.qsize() + need <= events.maxsize()
            })
            .take(SMALL_ROW_CHUNK as usize)
            .collect();
        Ok(decoders)
    }

    fn prefill_batch_eligible(&self, entry: &LiveRequest) -> Option<i64> {
        if entry.ready
            || entry.job.is_cancelled()
            || entry.prefilled != 0
            || entry.restored
            || entry.vision_slices != 0
            || entry.already_emitted > 0
            || entry.prefix_cut != 0
            || entry.job.after.is_some()
            // BatchSession runs routed prompts and non-stock addons in individual passes.
            || entry.job.thinking_routes().is_some()
            || entry.job.loop_passes() != 0
            || entry.job.payload.fields.get(crate::ablation::ENGINE_FIELD).is_some_and(Value::truthy)
            || entry.job.payload.fields.get("lora_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("steer_ids").is_some_and(Value::truthy)
            || entry.job.payload.fields.get("images").is_some_and(Value::truthy)
        {
            return None;
        }
        let rem = entry.effective_prompt_len() - entry.prefilled;
        (rem > SMALL_ROW_CHUNK && rem <= BURST_SHORT_ROWS).then_some(rem)
    }

    fn prefill_batch_budget(&self) -> Option<i64> {
        if !self.prefill_batch_op {
            return None;
        }
        let grid = self.prefill_rows.filter(|g| *g >= 64)?;
        Some(self.prefill_batch_rows.filter(|r| *r >= grid).unwrap_or_else(|| grid.min(4096)))
    }

    /// Packs short cold pending prefills starting with `target` into one engine prefill_batch command when at least
    /// two fit inside the engine's prefill launch row budget and no decode interleave is due.
    pub fn prefill_batch_candidates(&mut self, target: u64, pending: &[PendingPrefill]) -> SchedResult<Vec<u64>> {
        let Some(mut row_budget) = self.prefill_batch_budget() else { return Ok(vec![]) };
        let Some(target_rows) = self.active.get(&target).and_then(|e| self.prefill_batch_eligible(e)) else {
            return Ok(vec![]);
        };
        // A multi-slot prefill cannot run decode passes. Bound the whole command, even when a peer
        // has room for one step but not for all the passes of an interleaved chunk.
        if self.prefill_interleave != 0 && !self.ready()?.is_empty() {
            row_budget = row_budget.min(self.interleave_min_rows - 1);
        }
        if target_rows >= row_budget {
            return Ok(vec![]);
        }
        let slot_cap = (self.streams.max(1) as usize).min(32);
        let mut others: Vec<(i64, f64, u64)> = pending
            .iter()
            .filter(|item| item.request_id != target && !item.continuation)
            .filter_map(|item| {
                let rem = self.active.get(&item.request_id).and_then(|e| self.prefill_batch_eligible(e))?;
                Some((rem, item.admitted_at, item.request_id))
            })
            .collect();
        others.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
        let mut ids = vec![target];
        let mut total = target_rows;
        for (rem, _, id) in others {
            if ids.len() >= slot_cap {
                break;
            }
            if total + rem <= row_budget {
                ids.push(id);
                total += rem;
            }
        }
        if ids.len() < 2 { Ok(vec![]) } else { Ok(ids) }
    }

    /// Runs one multi-slot short-prefill batch command over `ids` (all single-chunk cold short prompts).
    pub fn prefill_batch(&mut self, ids: &[u64]) -> SchedResult<()> {
        let mut planned: Vec<(u64, i64)> = Vec::with_capacity(ids.len());
        let mut total_rows = 0i64;
        for &id in ids {
            let entry = self.entry(id)?;
            let rows = (entry.effective_prompt_len() - entry.prefilled).max(0);
            planned.push((id, rows));
            total_rows += rows;
        }
        let waiting: Vec<Arc<SchedJob>> = self
            .active
            .iter()
            .filter(|(other_id, other)| !ids.contains(other_id) && other.ready && !other.job.is_cancelled())
            .map(|(_, other)| other.job.clone())
            .collect();
        let payload = crate::dict! {"op" => "prefill_batch", "request_ids" => ids_value(ids)};
        let (start, end) = self.command(payload, Some(total_rows))?;
        let elapsed = end - start;
        for job in &waiting {
            job.with_turn(|turn| {
                let before = match turn.get("stall_s") {
                    Some(Value::Float(f)) => *f,
                    Some(Value::Int(i)) => *i as f64,
                    _ => 0.0,
                };
                turn.insert("stall_s".into(), Value::Float(before + elapsed));
            });
        }
        for (id, rows) in planned {
            if let Some(entry) = self.active.get_mut(&id) {
                entry.prefilled += rows;
                entry.restored = false;
                let (job, done, eff_total) = (entry.job.clone(), entry.prefilled, entry.effective_prompt_len());
                let first_id = job.after.as_ref().map(|first| first.turn_get("request_id").unwrap_or(Value::Null));
                let line =
                    lines::prefill_line_with_rows(&lock(&job.turn), done, eff_total, end, first_id.as_ref(), Some(rows));
                self.emit(&line);
            }
        }
        if total_rows > 0 && elapsed > 0.0 {
            self.prefill_rate = 0.7 * self.prefill_rate + 0.3 * (total_rows as f64 / elapsed).max(1.0);
        }
        Ok(())
    }

    // Let a short solo Nano decoder finish in a bounded burst so waiting long prompts can resume
    // uncontended 4096-row chunks, while rechecking cancellation, pauses, output room and new arrivals.
    fn nano_tail(&self, ready: &[u64], pending: &[PendingPrefill]) -> bool {
        let [id] = ready else { return false };
        if pending.is_empty()
            || self.prefill_interleave == 0
            || !matches!(self.prefill_rows, Some(NANO_CONTENDED_ROWS | 2048))
            || self.interleave_min_rows > self.prefill_rows.unwrap_or(0)
            || self.shared.config().model.arch != "nemochonk"
            // A decoder with a full output queue still keeps the engine on the contended grid.
            || self.active.iter().any(|(peer, entry)| peer != id && entry.ready)
            || pending.iter().any(|p| p.continuation || p.remaining <= NANO_FULL_ROWS)
        {
            return false;
        }
        let entry = &self.active[id];
        (1..=NANO_TAIL_TOKENS).contains(&(entry.effective_max_tokens() - entry.count))
    }

    fn take_nano_step(&mut self, now: f64) -> bool {
        let (deadline, left) = self.nano_burst.get_or_insert((now + NANO_BURST_SECONDS, NANO_BURST_STEPS));
        if now >= *deadline || *left == 0 {
            return false;
        }
        *left -= 1;
        true
    }

    /// server/batch_backend.py: _schedule. One command: a prefill chunk or a decode step.
    pub fn schedule(&mut self) -> SchedResult<bool> {
        let mut ready = self.ready()?;
        let pending = self.pending_prefills();
        let burst_fresh = !ready.is_empty() && ready.iter().all(|id| !self.active[id].stepped);
        let burst_short_rows = self.prefill_rows.filter(|g| *g >= 64).map_or(0, |g| g.min(BURST_SHORT_ROWS));
        let options = ChooseOptions { burst_fresh, burst_short_rows, ..Default::default() };
        let now = self.mono();
        let nano_tail = self.nano_tail(&ready, &pending);
        // A slow step can exceed the normal decode deadline. The interleaved chunk already gives
        // this decoder a pass, so do not let that deadline postpone the chunk past the burst limit.
        let last_step = if nano_tail { now } else { self.step_clock(&ready) };
        let action = choose_with(now, &ready, &pending, last_step, self.prefill_rate, options);
        let Some(mut action) = action else { return Ok(false) };
        if let Action::Prefill(target) = action {
            if self.entry(target)?.job.after.is_none() && self.awaiting_continuation() {
                // A held chunk leaves the device to the ready decoders; the capped job does not step.
                ready.retain(|id| !self.holding(&self.active[id]));
                if ready.is_empty() {
                    return Ok(false);
                }
                action = Action::Step(ready);
            } else if nano_tail && self.take_nano_step(now) {
                action = Action::Step(ready);
            }
        }
        match action {
            Action::Prefill(target) => {
                self.nano_burst = None;
                let batch = self.prefill_batch_candidates(target, &pending)?;
                if batch.len() >= 2 {
                    self.prefill_batch(&batch)?;
                } else {
                    self.prefill(target)?;
                }
            }
            Action::Step(target) => {
                self.last_step = self.mono();
                for id in &target {
                    let last = self.last_step;
                    let entry = self.entry_mut(*id)?;
                    entry.last_step = Some(last);
                    entry.stepped = true;
                }
                let decoders =
                    self.active.values().filter(|e| e.ready && e.held.is_none() && !e.job.is_cancelled()).count();
                self.packed = packed_mode(self.packed, decoders, self.pack_enter);
                if self.packed {
                    let op = self.packed_op.clone();
                    self.command(crate::dict! {"op" => op, "request_ids" => ids_value(&target)}, None)?;
                    self.sync_count();
                    return Ok(true);
                }
                // Plain decoders share one packed pass; each speculative decoder runs its own solo step.
                let plain: Vec<u64> =
                    target.iter().copied().filter(|id| !Self::speculative(&self.active[id])).collect();
                if !plain.is_empty() {
                    self.command(crate::dict! {"op" => "step", "request_ids" => ids_value(&plain)}, None)?;
                }
                for id in target {
                    if self.active.get(&id).is_some_and(Self::speculative) {
                        self.command(crate::dict! {"op" => "spec_step", "request_id" => id_value(id)}, None)?;
                    }
                }
            }
        }
        self.sync_count();
        Ok(true)
    }

    /// server/batch_backend.py: _awaiting_continuation
    pub fn awaiting_continuation(&self) -> bool {
        self.active.values().any(|e| self.holding(e))
    }

    /// server/batch_backend.py: _holding
    pub fn holding(&self, entry: &LiveRequest) -> bool {
        entry.capped_at.is_some_and(|c| self.mono() - c < CAP_HOLD_SECONDS) && entry.job.think_cap_value().is_some()
    }

    // Starting one cold prefill just before its peers arrive makes the rest wait
    // for that command. Once a decoder is ready, the interleave budget also limits
    // each subsequent batch. Bound the entire gather from the first admission.
    pub(super) fn cold_burst_wait(&self) -> Option<f64> {
        const PROBE_SECONDS: f64 = 0.001;
        const BURST_SECONDS: f64 = 0.008;
        if self.streams <= AR_DECODERS
            || self.free_contexts.is_empty()
            || !self.waiting.is_empty()
            || !self.kept.is_empty()
            || self.shared.closed.is_set()
        {
            return None;
        }
        let first = self.active.first()?.1.admitted_at;
        let mut room = self.prefill_batch_budget()?;
        for entry in self.active.values() {
            room -= self.prefill_batch_eligible(entry)?;
        }
        if room <= SMALL_ROW_CHUNK {
            return None;
        }
        let limit = if self.active.len() == 1 { PROBE_SECONDS } else { BURST_SECONDS };
        let left = limit - (self.mono() - first);
        (left > 0.0).then_some(left)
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
        // A cancelled request gives back its active pages before a release and before the telemetry.
        let mut progress = self.serve_held()?;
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
        self.sync_count();
        progress = self.schedule()? || progress;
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
