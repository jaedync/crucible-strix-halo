//! The duck-typed collaborators of server/http.py Service: the backend, its jobs, and the tokenizer.
//!
//! The Python Service asks hasattr and getattr(..., default) of them. Each trait method here is one such access,
//! with the Python default as its default, so the native types and the test seam (rpc.rs) answer the same way.
use crate::error::{ApiError, Res};
use crate::request::Request;
use crucible_chat::{Dict, Value};
use std::sync::Arc;

/// Where a job is on its way through the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobPhase {
    /// It holds no engine slot.
    Waiting,
    Prefilling,
    Decoding,
    /// The engine is done with it.
    Ended,
}

/// What GET /v1/requests shows of a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobProgress {
    pub phase: JobPhase,
    pub prefilled: i64,
}

/// An engine job (backend.Job): its events, its cancel flag, and the scheduler's turn record.
pub trait Job: Send + Sync {
    /// job.events.get(timeout=...): None when no event came in time (queue.Empty).
    fn next_event(&self, timeout: f64) -> Res<Option<Value>>;
    /// job.cancelled.set()
    fn cancel(&self);
    /// getattr(job, "turn", None) as a value (a dict, or None).
    fn turn(&self) -> Value {
        Value::Null
    }
    /// job.turn[key] = value, when the turn is a dict.
    fn set_turn(&self, _key: &str, _value: Value) {}
    /// getattr(job, "think_cap", None)
    fn think_cap(&self) -> Value {
        Value::Null
    }
    /// job.think_cap = None
    fn clear_think_cap(&self) {}
    /// getattr(job, "bounded_at", None)
    fn bounded_at(&self) -> Value {
        Value::Null
    }
    /// Session key assigned by the batched slot LRU tracker, if any.
    fn session_key(&self) -> Option<u64> {
        None
    }
    /// Only a logical conversation ID can override zero. Neither a lease nor a
    /// shared KV prefix establishes that two turns belong to the same conversation.
    fn capture_session(&self) -> u64 {
        0
    }
    /// The progress of the job, without a lock of the scheduler. None: the backend does not report it.
    fn progress(&self) -> Option<JobProgress> {
        None
    }
}

pub type JobRef = Arc<dyn Job>;

/// Reported by the loaded engine, independent of the public model ID.
#[derive(Clone, Default)]
pub struct SamplingLimits {
    pub arch: Option<String>,
    pub tool_sampling: bool,
    pub tool_sampling_multi: bool,
    pub think_moe_top_k_max: i64,
}

#[derive(Default)]
pub struct Load {
    pub active: usize,
    pub queued: usize,
    pub sessions: Option<i64>,
}

/// A validated, path-free snapshot of the adapter the engine actually loaded.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraIdentity {
    pub sha256: [u8; 32],
    pub scale: f32,
    pub rank: i64,
    pub registered_modules: i64,
    pub active_modules: i64,
}

/// Static engine identity reported for `GET /v1/identity` without acquiring scheduler locks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EngineIdentity {
    pub arch: String,
    pub vocab: i64,
    pub layers: i64,
    pub hidden: i64,
    pub context: i64,
    pub streams: i64,
    pub prefill_rows: Option<i64>,
    pub engine_id: Option<String>,
    pub kv_pool_op: bool,
    pub append_op: bool,
    pub constraint_ready: bool,
    pub state_disk: bool,
    pub lora: Option<LoraIdentity>,
    pub load_seconds: Option<f64>,
}

/// The backend (EngineBackend, BatchedEngineBackend, or a test fake).
pub trait Backend: Send + Sync {
    /// Reserve the ID of the next request, before its first job exists. The handler gives it back in the option
    /// "request_id" of that job. None: the backend has no request IDs.
    fn reserve_request_id(&self) -> Option<u64> {
        None
    }
    /// backend.submit(ids, request, **options)
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef>;
    /// A remote prefill can take seconds during submit. Let the caller interrupt that wait.
    /// The default does not look at the client. A backend that queues its jobs must override it.
    fn submit_checked(
        &self,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        _gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        self.submit(ids, request, options)
    }
    /// The choices of one n > 1 request: the same prompt and options, one request for each choice. A backend can share
    /// the prompt work between them.
    fn submit_choices(
        &self,
        ids: &[i64],
        requests: &[Request],
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        let mut jobs: Vec<JobRef> = vec![];
        for request in requests {
            match self.submit_checked(ids, request, options, gone) {
                Ok(job) => jobs.push(job),
                Err(error) => {
                    jobs.iter().for_each(|job| job.cancel());
                    return Err(error);
                }
            }
        }
        Ok(jobs)
    }
    /// The sessions that the backend decodes at the same time (--streams). They limit n.
    fn choice_slots(&self) -> i64 {
        self.health_load().sessions.unwrap_or(1)
    }
    /// getattr(backend, "continue_job", None) is not None
    fn has_continue_job(&self) -> bool {
        false
    }
    /// backend.continue_job(first, ids, request, **options)
    fn continue_job(&self, _first: &JobRef, _ids: &[i64], _request: &Request, _options: &Dict) -> Res<JobRef> {
        Err(ApiError::status("continue_job is not supported", 500).into())
    }
    /// continue_job for a client that can leave. The default does not look at the client: a batch engine can cancel the
    /// job later. A backend that cannot, or that wraps another one, must override it.
    fn continue_job_checked(
        &self,
        first: &JobRef,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        _gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        self.continue_job(first, ids, request, options)
    }
    /// getattr(backend, "context", None)
    fn context(&self) -> Value {
        Value::Null
    }
    /// getattr(backend, "session_counts", None), called when callable: its result, or None.
    fn session_counts(&self) -> Option<Value> {
        None
    }
    /// Legacy backends report only busy and total sessions.
    fn health_load(&self) -> Load {
        let counts = self.session_counts();
        let pair = counts.as_ref().and_then(Value::as_list).unwrap_or_default();
        let active = match pair.first() {
            Some(Value::Int(n)) => usize::try_from(*n).unwrap_or(0),
            _ => 0,
        };
        let sessions = match pair.get(1) {
            Some(Value::Int(n)) => Some(*n),
            _ => None,
        };
        Load { active, queued: 0, sessions }
    }
    /// getattr(backend, "fatal", None)
    fn fatal(&self) -> Value {
        Value::Null
    }
    /// time.monotonic() when a silent engine last made disk progress (sched/engine_wait.rs). 0.0: never.
    fn disk_progress_at(&self) -> f64 {
        0.0
    }
    /// backend.trace.since(t)
    fn trace_since(&self, _since: f64) -> Res<Value> {
        Err(crate::error::Fail::unexpected("AttributeError", "backend.trace"))
    }
    /// getattr(backend, "ablate_request", False) is True
    fn ablate_request(&self) -> bool {
        false
    }
    /// getattr(backend, "loop_request", False) is True
    fn loop_request(&self) -> bool {
        false
    }
    /// getattr(backend, "loop_max_passes", 0)
    fn loop_max_passes(&self) -> i64 {
        0
    }
    /// getattr(backend, "loop_pass_banks", 0)
    fn loop_pass_banks(&self) -> i64 {
        0
    }
    /// getattr(backend, "loop_ctx", 0)
    fn loop_ctx(&self) -> i64 {
        0
    }
    /// getattr(backend, "constraint_ready", False) is True
    fn constraint_ready(&self) -> bool {
        false
    }
    /// getattr(backend, "output_sampling_ready", False) is True
    fn output_sampling_ready(&self) -> bool {
        false
    }
    fn sampling_limits(&self) -> SamplingLimits {
        SamplingLimits::default()
    }
    /// getattr(backend, "model", LEGACY_MODEL).vocab
    fn model_vocab(&self) -> Res<i64> {
        Ok(LEGACY_VOCAB)
    }
    /// getattr(getattr(backend, "model_info", None), "vocab", LEGACY_MODEL.vocab)
    fn model_info_vocab(&self) -> i64 {
        LEGACY_VOCAB
    }
    /// Reports a parsed HTTP turn finish_reason (e.g. "tool_calls", "stop", "length") to slot LRU tracking.
    fn record_finish_outcome(&self, _session_key: u64, _finish_reason: &str) {}
    /// Live unified KV pool telemetry snapshot (None on non-pooled backends).
    fn kv_pool_snapshot(&self) -> Option<Dict> {
        None
    }
    /// Tokens reserved by requests that wait for admission.
    fn pending_tokens(&self) -> i64 {
        0
    }
    /// Process-wide counters of completed engine jobs.
    fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
        crate::metrics_prom::CounterSnapshot::default()
    }
    /// Release idle KV segments down to target_segments and wait for the result (None on non-pooled backends).
    fn kv_pool_release(&self, _target_segments: u32) -> Res<Option<Dict>> {
        Ok(None)
    }
    /// Trusted startup data. HTTP parameters cannot opt the server into synthesis.
    fn experimental_pro(&self) -> Option<(&Dict, f64, bool)> {
        None
    }
    /// Static engine identity metadata for `GET /v1/identity`.
    fn engine_identity(&self) -> Option<EngineIdentity> {
        None
    }
}

pub const LEGACY_VOCAB: i64 = 248320;

/// The incremental decode state of tokenizer.stream(): either an RPC handle Value or a native RAII stream.
#[derive(Clone)]
pub enum StreamState {
    Value(Value),
    Custom(Arc<dyn std::any::Any + Send + Sync>),
}

impl StreamState {
    pub fn as_value(&self) -> Option<&Value> {
        match self {
            StreamState::Value(v) => Some(v),
            StreamState::Custom(_) => None,
        }
    }
}

impl From<Value> for StreamState {
    fn from(v: Value) -> StreamState {
        StreamState::Value(v)
    }
}

/// The tokenizer (server/tokenization.py ModelTokenizer, the Hy4 and Qwen4 ones, or a test fake).
/// render_prompt: the prompt text and the restore map of the replaced spans.
pub type RenderedPrompt = (String, Vec<(String, String)>);

pub trait Tokenizer: Send + Sync {
    /// hasattr(tokenizer, name) for the optional members that the server tests.
    fn has(&self, name: &str) -> bool;
    /// getattr(tokenizer, name, False) is True (hy4, qwen4)
    fn flag(&self, name: &str) -> bool;
    fn encode(&self, request: &Request) -> Res<Vec<i64>>;
    /// (ids, image offsets)
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)>;
    fn render_chat(&self, request: &Request) -> Res<String>;
    /// render_prompt(request) -> (text, restore map) when the tokenizer has it.
    fn render_prompt(&self, _request: &Request) -> Res<Option<RenderedPrompt>> {
        Ok(None)
    }
    fn stream(&self) -> Res<StreamState>;
    fn step(&self, stream: &StreamState, token: i64) -> Res<String>;
    fn decode(&self, ids: &[i64]) -> Res<String>;
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        Err(crate::error::Fail::unexpected("AttributeError", "tokenizer.think_close_ids"))
    }
    /// getattr(tokenizer, "closed_think_ids", None)(reasoning, ids); None without it.
    fn closed_think_ids(&self, _reasoning: &str, _ids: &[i64]) -> Res<Option<Vec<i64>>> {
        Ok(None)
    }
    /// getattr(tokenizer, "think_end_id", None)
    fn think_end_id(&self) -> Value {
        Value::Null
    }
    /// The DSML control inside a multi-token tag. Text-only tokenizers have no ID.
    fn deepseek_dsml_id(&self) -> Option<u32> {
        None
    }
    /// A missing single-token delimiter is an explicit null, not an inferred ID.
    fn tool_start_id(&self) -> Value {
        Value::Null
    }
    fn tool_end_id(&self) -> Value {
        Value::Null
    }
    /// Multi-token tool delimiter prefixes (e.g. DeepSeek-V4.1 DSML `<｜DSML｜ calls` / `</｜DSML｜ calls`,
    /// omitting trailing `>` so both `>` and BPE-merged `>\n` trigger phase transitions).
    fn tool_start_ids(&self) -> Value {
        Value::Null
    }
    fn tool_end_ids(&self) -> Value {
        Value::Null
    }
    fn cache_prefix_tokens(&self, _request: &Request, _ids: &[i64]) -> Res<Value> {
        Ok(Value::Int(0))
    }
    fn shared_prefix_tokens(&self, _request: &Request, _ids: &[i64]) -> Res<Value> {
        Ok(Value::Int(0))
    }
    /// Exact grid-aligned token offsets for structural `request.cache_breakpoints` (e.g. Anthropic
    /// `cache_control: {"type": "ephemeral"}`), verified against `ids` and capped at 16 entries.
    fn cache_breakpoint_tokens(&self, _request: &Request, _ids: &[i64]) -> Res<Vec<i64>> {
        Ok(Vec::new())
    }
    /// getattr(tokenizer, "prefix_marks", None)(request, ids, shared); None without it.
    fn prefix_marks(&self, _request: &Request, _ids: &[i64], _shared: &Value) -> Res<Value> {
        Ok(Value::Null)
    }
    /// getattr(tokenizer, "end_of_turn_text_ids", None)(token); None without it.
    fn end_of_turn_text_ids(&self, _token: i64) -> Res<Option<Vec<i64>>> {
        Ok(None)
    }
    fn is_stop(&self, token: i64) -> Res<bool> {
        Ok(self.stop_ids()?.contains(&token))
    }
    /// getattr(tokenizer, "stop_ids", STOP_IDS)
    fn stop_ids(&self) -> Res<Vec<i64>> {
        Ok(vec![248046, 248044])
    }
    /// tool_tail.next_prompt_ids: the IDs of the request rendered with no generation prompt (encode_chat for a Qwen4
    /// tokenizer, else encode_prompt(*render_prompt(...))).
    fn next_prompt_ids(&self, _request: &Request) -> Res<Vec<i64>> {
        Err(crate::error::Fail::unexpected("AttributeError", "tokenizer.render_prompt"))
    }
    /// getattr(tokenizer, "remember_output", None)(ids, message)
    fn remember_output(&self, _ids: &[i64], _message: &Value, _thinking_off_prefill: bool) -> Res<()> {
        Ok(())
    }
}
