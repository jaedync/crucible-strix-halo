//! server/http.py Service: the server's settings and the request plan (prompt, fit, thinking skip, think cap).
use crate::api::{ServerDefaults, SAMPLING_DEFAULT_FIELDS};
use crate::cli::family::{PositionLimit, RequestPolicy};
use crate::conn::Headers;
use crate::error::{ApiError, Fail, Res};
use crate::request::{Request, MTP_WINDOW};
use crate::traits::{Backend, Tokenizer, LEGACY_VOCAB};
use crucible_chat::thinking::{self, ThinkCap};
use crucible_chat::{Dict, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const DEFAULT_CLIENT_REQUEST_ID_HEADER: &str = "X-Client-Request-Id";
pub const SKIPPED_BY: &str = "min_thinking_tokens";
/// qwen4_format.MAX_POSITION_EMBEDDINGS of v0.42.11.
pub const MAX_POSITION_EMBEDDINGS: i64 = 1048576;
/// Default server-wide ceiling on simultaneous raw POST body bytes being read and parsed.
/// Mirrors the 512 MiB server memory reserve (`docs/SERVER.md`).
pub const DEFAULT_IN_FLIGHT_BODY_BYTES: u64 = 512 * 1024 * 1024;

/// Server-wide ceiling on simultaneous raw POST body bytes for a given `--max-body-mib`.
/// Caps concurrent uploads at `min(512 MiB, 16 * max_body_mib)` while always allowing at least
/// one full `--max-body-mib` request.
pub fn default_max_in_flight_body_bytes(max_body_mib: i64) -> u64 {
    let single = (max_body_mib.max(1) as u64).saturating_mul(1024 * 1024);
    single.saturating_mul(16).min(DEFAULT_IN_FLIGHT_BODY_BYTES).max(single)
}

/// Where the server's log lines go: metrics.emit (one line) and log_message (raw stderr text).
pub trait Log: Send + Sync {
    fn emit(&self, line: &str);
    fn stderr(&self, text: &str);
}

/// CRUCIBLE_EXACT=1: byte-exact greedy output. No guard may change it.
fn exact_mode() -> bool {
    std::env::var("CRUCIBLE_EXACT").is_ok_and(|value| value.trim() == "1")
}

/// The process stderr.
pub struct StderrLog;

impl Log for StderrLog {
    fn emit(&self, line: &str) {
        crate::conn::stderr_write(&format!("{line}\n"));
    }
    fn stderr(&self, text: &str) {
        crate::conn::stderr_write(text);
    }
}

/// api_key.KeyGate: the API key check of every route but /health.
pub trait KeyGate: Send + Sync {
    fn check(&self, headers: &Headers) -> Result<(), ApiError>;
}

pub struct CaptureTurn<'a> {
    pub service: &'a Service,
    pub meta: crate::draft_capture::TurnMetadata,
    pub tools: bool,
    pub thinking: bool,
    pub prompt_ids: &'a [i64],
    pub output_ids: &'a [i64],
}

/// draft_capture.DraftCapture as the handler uses it.
pub trait Capture: Send + Sync {
    fn record(&self, tools: bool, thinking: bool, prompt_ids: &[i64], output_ids: &[i64]) -> Res<()>;
    fn record_trace(&self, turn: CaptureTurn<'_>) -> Res<()> {
        self.record(turn.tools, turn.thinking, turn.prompt_ids, turn.output_ids)
    }
    fn has_stats(&self) -> bool;
    fn record_draft(&self, tools: bool, thinking: bool, events: &[Value]) -> Res<()>;
}

/// The keyword arguments of Service(...).
#[derive(Clone)]
pub struct ServiceOptions {
    pub model: String,
    pub clamp_max_tokens: bool,
    pub default_thinking: bool,
    pub max_body_mib: i64,
    pub thinking_answer_room: Option<i64>,
    pub max_thinking_tokens: Option<i64>,
    pub stream_tool_calls: bool,
    pub max_requests_per_client: i64,
    /// vision.VisionSettings or None (a value: the settings' fields).
    pub vision: Option<Value>,
    pub default_mtp_prefix: i64,
    pub allowed_hosts: Option<Vec<(String, Option<String>)>>,
    pub defaults: ServerDefaults,
    pub min_thinking_tokens: i64,
    pub client_request_id_header: String,
    pub end_of_turn_guard: bool,
    /// Two-stage thinking-only loop guard (Stage 1 DRY logit suppression + Stage 2 close_thinking safety net).
    pub thinking_loop_guard: bool,
    /// End a held tool call that only repeats itself (tool_loop.rs).
    pub tool_loop_guard: bool,
    /// Run a malformed call once more with a call grammar.
    pub tool_call_retry: bool,
    pub model_name: String,
    /// Backwards-compatible stock model aliases accepted on incoming requests (e.g. `"crucible"`
    /// when `--model-id` was omitted and defaulted to the detected `model_name`). Not listed in
    /// `GET /v1/models`.
    pub model_aliases: Vec<String>,
    pub rope_reserve: Option<i64>,
    pub rope_word: Option<String>,
    pub lenient_fields: bool,
    pub extend_tool_tails: bool,
}

impl Default for ServiceOptions {
    fn default() -> Self {
        ServiceOptions {
            model: "crucible".into(),
            clamp_max_tokens: false,
            default_thinking: false,
            max_body_mib: 1,
            thinking_answer_room: None,
            max_thinking_tokens: None,
            stream_tool_calls: true,
            max_requests_per_client: 0,
            vision: None,
            default_mtp_prefix: MTP_WINDOW,
            allowed_hosts: None,
            defaults: ServerDefaults::default(),
            min_thinking_tokens: 0,
            client_request_id_header: DEFAULT_CLIENT_REQUEST_ID_HEADER.into(),
            end_of_turn_guard: true,
            thinking_loop_guard: true,
            tool_loop_guard: true,
            tool_call_retry: false,
            model_name: String::new(),
            model_aliases: vec![],
            rope_reserve: None,
            rope_word: None,
            lenient_fields: true,
            extend_tool_tails: false,
        }
    }
}

pub struct Service {
    pub backend: Arc<dyn Backend>,
    pub tokenizer: Arc<dyn Tokenizer>,
    pub opt: ServiceOptions,
    pub api_key: Option<Arc<dyn KeyGate>>,
    pub capture: Option<Arc<dyn Capture>>,
    pub log: Arc<dyn Log>,
    pub ablated_names: Vec<String>,
    pub looped_names: Vec<String>,
    pub(crate) sampling_limits: crate::traits::SamplingLimits,
    pub(crate) canon: Option<crate::canon::Recipe>,
    client_requests: Mutex<HashMap<Option<String>, i64>>,
    body_budget: ByteBudget,
    /// The generation requests in work, for GET /v1/requests and the cancel route.
    pub active_requests: crate::active_requests::ActiveRequests,
    /// Python reads service.default_thinking at each request, and a caller can set it on a running service.
    default_thinking: AtomicBool,
    pub tail_extensions: Arc<dyn crate::tool_tail::TailPending>,
    /// Startup identity metadata and Tier 2 weight-digest coordinator for `GET /v1/identity`.
    identity: OnceLock<Arc<crate::identity::IdentityState>>,
    /// The adapter mode of the test seam: a reply header that proves the Rust server answered.
    pub canary_header: bool,
}

/// RAII permit holding one open request slot for a normalized client address (`--max-requests-per-client`).
pub struct ClientPermit<'s> {
    service: &'s Service,
    key: Option<String>,
}

impl std::fmt::Debug for ClientPermit<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientPermit").field("key", &self.key).finish()
    }
}

impl Drop for ClientPermit<'_> {
    fn drop(&mut self) {
        self.service.release_key(&self.key);
    }
}

/// Concurrent allocations must fit the same limit even when requests use different connections.
#[derive(Debug)]
pub(crate) struct ByteBudget {
    used: AtomicU64,
    limit: u64,
    purpose: &'static str,
}

impl ByteBudget {
    pub(crate) const fn new(limit: u64, purpose: &'static str) -> Self {
        Self { used: AtomicU64::new(0), limit, purpose }
    }

    pub(crate) fn empty_permit(&self) -> BytePermit<'_> {
        BytePermit { budget: self, bytes: 0 }
    }

    pub(crate) fn reserve(&self, bytes: u64) -> Result<BytePermit<'_>, ApiError> {
        let mut permit = self.empty_permit();
        permit.grow(bytes)?;
        Ok(permit)
    }
}

#[derive(Debug)]
pub struct BytePermit<'a> {
    budget: &'a ByteBudget,
    bytes: u64,
}

pub type BodyBytesPermit<'a> = BytePermit<'a>;

impl BytePermit<'_> {
    pub(crate) fn ensure(&mut self, bytes: u64) -> Result<(), ApiError> {
        if bytes > self.bytes {
            self.grow(bytes - self.bytes)?;
        }
        Ok(())
    }

    pub(crate) fn grow(&mut self, bytes: u64) -> Result<(), ApiError> {
        let used = &self.budget.used;
        let mut current = used.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(bytes).filter(|&n| n <= self.budget.limit) else {
                let message = format!("The server is at its {} memory limit. Try again later.", self.budget.purpose);
                let mut err = ApiError::status(message, 503);
                err.headers.push(("Retry-After".into(), "1".into()));
                return Err(err);
            };
            match used.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        self.bytes += bytes;
        Ok(())
    }
}

impl Drop for BytePermit<'_> {
    fn drop(&mut self) {
        self.budget.used.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

// A byte-level tokenizer can allocate hundreds of bytes per input byte. Splitting text
// at arbitrary offsets would change the token IDs at the boundaries.
pub(crate) const MAX_PROMPT_BYTES: usize = 4 << 20;

pub(crate) fn check_prompt_bytes(bytes: usize) -> Result<(), ApiError> {
    if bytes > MAX_PROMPT_BYTES {
        return Err(ApiError::status("Reduce the prompt to at most 4 MiB of text.", 413));
    }
    Ok(())
}

fn text_bytes(value: &Value) -> usize {
    match value {
        Value::Str(s) | Value::Big(s) => s.len(),
        Value::List(items) => items.iter().map(text_bytes).sum(),
        Value::Dict(map) => map.iter().map(|(k, v)| k.len() + text_bytes(v)).sum(),
        _ => 0,
    }
}

fn client_key(address: &Option<String>) -> Option<String> {
    address.as_deref().map(|a| crate::listener::address_key(Some(a)))
}

/// The Python type name of a failure, for the lines that name only the type.
pub fn fail_kind(fail: &Fail) -> String {
    match fail {
        Fail::Unexpected { kind, .. } => kind.clone(),
        Fail::Api(_) => "ApiError".into(),
        Fail::Gone(kind) => (*kind).into(),
    }
}

/// The plan of a request: (request, prompt IDs, image offsets).
pub type Plan = (Request, Vec<i64>, Vec<i64>);

/// The text with each character that is a key of restore replaced by its string. The last of two equal keys counts.
fn restore_spans(text: &str, restore: &[(String, String)]) -> String {
    let map: HashMap<&str, &str> = restore.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let lowest = restore.iter().filter_map(|(k, _)| k.chars().next()).min();
    let mut out = String::with_capacity(text.len());
    let mut copied = 0;
    for (at, c) in text.char_indices().filter(|&(_, c)| lowest.is_some_and(|lowest| c >= lowest)) {
        let end = at + c.len_utf8();
        if let Some(original) = map.get(&text[at..end]) {
            out.push_str(&text[copied..at]);
            out.push_str(original);
            copied = end;
        }
    }
    out.push_str(&text[copied..]);
    out
}

impl Service {
    pub fn new(
        backend: Arc<dyn Backend>,
        tokenizer: Arc<dyn Tokenizer>,
        opt: ServiceOptions,
        api_key: Option<Arc<dyn KeyGate>>,
        capture: Option<Arc<dyn Capture>>,
        log: Arc<dyn Log>,
    ) -> Service {
        let ablated_names = crate::ablation::ablated_names(&opt.model, &opt.model_name);
        let looped_names = crate::looped::looped_names(&opt.model, &opt.model_name);
        let default_thinking = AtomicBool::new(opt.default_thinking);
        let sampling_limits = backend.sampling_limits();
        let canon = crate::canon::verified(&sampling_limits, backend.as_ref(), tokenizer.as_ref());
        let max_in_flight_body_bytes = default_max_in_flight_body_bytes(opt.max_body_mib);
        Service {
            backend,
            tokenizer,
            opt,
            api_key,
            capture,
            log,
            ablated_names,
            looped_names,
            sampling_limits,
            canon,
            client_requests: Mutex::new(HashMap::new()),
            body_budget: ByteBudget::new(max_in_flight_body_bytes, "in-flight request body"),
            active_requests: Default::default(),
            default_thinking,
            tail_extensions: Arc::new(crate::tool_tail::Pending::default()),
            identity: OnceLock::new(),
            canary_header: false,
        }
    }

    pub fn set_identity(&self, state: Arc<crate::identity::IdentityState>) {
        let _ = self.identity.set(state);
    }

    pub fn identity(&self) -> Option<&Arc<crate::identity::IdentityState>> {
        self.identity.get()
    }

    /// Service.validate_event: check one engine event (ids: the output IDs so far). A continuation job starts at output
    /// position first_id. The token ID of a token event, None for a valid done event.
    pub fn validate_event(
        &self,
        event: &Dict,
        ids_len: usize,
        prompt_count: usize,
        request: &Request,
        first_id: usize,
    ) -> Res<Option<i64>> {
        use crate::pyval::int_eq;
        if event.get("event").and_then(Value::as_str) == Some("token") {
            let vocab = self.vocab()?;
            let token = match event.get("id") {
                Some(Value::Int(t)) => *t,
                _ => return Err(ApiError::status("The engine returned an invalid token event.", 500).into()),
            };
            if !(0..vocab).contains(&token) || ids_len as i64 >= request.max_tokens {
                return Err(ApiError::status("The engine returned an invalid token event.", 500).into());
            }
            return Ok(Some(token));
        }
        let ok = event.get("event").and_then(Value::as_str) == Some("done")
            && int_eq(event.get("prompt_tokens"), prompt_count as i64)
            && int_eq(event.get("completion_tokens"), ids_len as i64 - first_id as i64)
            && matches!(event.get("finish_reason").and_then(Value::as_str), Some("stop") | Some("length"));
        if !ok {
            return Err(ApiError::status("The engine returned an invalid completion event.", 500).into());
        }
        Ok(None)
    }

    /// Service.capture_turn: give a finished turn to the draft capture, if any. A capture fault never fails the turn;
    /// its line names only the exception type.
    pub fn capture_turn(&self, tools: bool, thinking: bool, prompt_ids: &[i64], output_ids: &[i64]) {
        let Some(capture) = &self.capture else { return };
        self.capture_trace(capture.as_ref(), tools, thinking, prompt_ids, output_ids, Default::default());
    }

    pub(crate) fn capture_trace(
        &self,
        capture: &dyn Capture,
        tools: bool,
        thinking: bool,
        prompt_ids: &[i64],
        output_ids: &[i64],
        meta: crate::draft_capture::TurnMetadata,
    ) {
        let turn = CaptureTurn { service: self, meta, tools, thinking, prompt_ids, output_ids };
        if let Err(fail) = capture.record_trace(turn) {
            self.log.stderr(&format!("draft capture: turn not recorded ({})\n", fail_kind(&fail)));
        }
    }

    /// Service.capture_draft: the draft counters of the turn's jobs (their turn dicts) to the day file.
    pub fn capture_draft(&self, tools: bool, thinking: bool, turns: &[Value]) {
        let Some(capture) = &self.capture else { return };
        if !capture.has_stats() {
            return;
        }
        let events: Vec<Value> = turns
            .iter()
            .filter_map(|turn| match turn {
                Value::Dict(d) => d.get("draft_event").cloned(),
                _ => None,
            })
            .collect();
        if events.is_empty() {
            return;
        }
        if let Err(fail) = capture.record_draft(tools, thinking, &events) {
            self.log.stderr(&format!("draft stats: turn not recorded ({})\n", fail_kind(&fail)));
        }
    }

    /// Service.client_requests: the open request count of each client address.
    pub fn client_requests(&self) -> Vec<(Option<String>, i64)> {
        let map = self.client_requests.lock().unwrap_or_else(|e| e.into_inner());
        let mut items: Vec<(Option<String>, i64)> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
        items.sort();
        items
    }

    pub fn emit(&self, line: &str) {
        self.log.emit(line);
    }

    pub fn default_thinking(&self) -> bool {
        self.default_thinking.load(Ordering::Relaxed)
    }

    pub fn set_default_thinking(&self, on: bool) {
        self.default_thinking.store(on, Ordering::Relaxed);
    }

    pub fn ablate_available(&self) -> bool {
        self.backend.ablate_request()
    }

    pub fn canon_available(&self) -> bool {
        self.canon.is_some()
    }

    pub fn loop_available(&self) -> bool {
        self.backend.loop_request()
    }

    /// The modes that `/v1/models` lists for this start.
    pub(crate) fn advertised_modes(&self) -> impl Iterator<Item = crate::modifiers::Modifiers> {
        crate::modifiers::Modifiers::advertised(self.canon_available(), self.loop_available(), self.ablate_available())
    }

    /// The model IDs that `/v1/models` lists, for the ready line.
    pub fn advertised_models(&self) -> Vec<String> {
        self.advertised_modes().map(|mode| mode.id(&self.opt.model)).collect()
    }

    pub fn loop_max_passes(&self) -> i64 {
        self.backend.loop_max_passes()
    }

    pub fn loop_pass_banks(&self) -> i64 {
        self.backend.loop_pass_banks()
    }

    pub fn loop_ctx(&self) -> i64 {
        self.backend.loop_ctx()
    }

    pub(crate) fn loop_context(&self, base_context: i64) -> i64 {
        let limit = self.loop_ctx();
        if limit > 0 {
            base_context.min(limit)
        } else {
            base_context
        }
    }

    fn context_for(&self, request: &Request, base_context: i64) -> i64 {
        if request.loop_passes >= crate::looped::DEFAULT_LOOP_PASSES {
            self.loop_context(base_context)
        } else {
            base_context
        }
    }

    pub fn structured(&self) -> bool {
        self.backend.constraint_ready()
    }

    /// The request planning facts of the tokenizer's family.
    fn policy(&self) -> RequestPolicy {
        RequestPolicy::from_tokenizer_flag(|name| self.tokenizer.flag(name))
    }

    pub fn call_form(&self) -> Option<&'static str> {
        self.policy().call_form
    }

    /// Service.vocab: getattr(backend, "model", LEGACY_MODEL).vocab
    pub fn vocab(&self) -> Res<i64> {
        self.backend.model_vocab()
    }

    /// Override the server-wide in-flight request body byte budget (primarily for tests).
    pub fn with_max_in_flight_body_bytes(mut self, bytes: u64) -> Self {
        self.body_budget.limit = bytes;
        self
    }

    pub fn max_in_flight_body_bytes(&self) -> u64 {
        self.body_budget.limit
    }

    pub fn in_flight_body_bytes(&self) -> u64 {
        self.body_budget.used.load(Ordering::Acquire)
    }

    /// The permit covers storage from the first body bytes through JSON parsing.
    pub fn reserve_body_bytes(&self, bytes: u64) -> Result<BodyBytesPermit<'_>, ApiError> {
        self.body_budget.reserve(bytes)
    }

    /// Service.admit_client: count one open request of this normalized address, or 429.
    /// Returns an RAII `ClientPermit` when `--max-requests-per-client` is enabled, or `None` when disabled.
    pub fn admit_client(&self, address: &Option<String>) -> Result<Option<ClientPermit<'_>>, ApiError> {
        if self.opt.max_requests_per_client == 0 {
            return Ok(None);
        }
        let key = client_key(address);
        let mut map = self.client_requests.lock().unwrap_or_else(|e| e.into_inner());
        let open = map.get(&key).copied().unwrap_or(0);
        if open >= self.opt.max_requests_per_client {
            let mut err = ApiError::status("This client has too many open requests. Try again later.", 429)
                .with_code("rate_limit_exceeded");
            err.headers.push(("Retry-After".into(), "1".into()));
            return Err(err);
        }
        map.insert(key.clone(), open + 1);
        Ok(Some(ClientPermit { service: self, key }))
    }

    fn release_key(&self, key: &Option<String>) {
        let mut map = self.client_requests.lock().unwrap_or_else(|e| e.into_inner());
        let left = map.get(key).copied().unwrap_or(1) - 1;
        if left > 0 {
            map.insert(key.clone(), left);
        } else {
            map.remove(key);
        }
    }

    /// (prompt IDs, image offsets) as the engine prefills them.
    pub fn prompt_ids(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        // Image parts have become placeholders by this point. Do not count base64 or token IDs as text.
        let tools: &[Value] = if request.tool_choice.as_str() == Some("none") {
            &[]
        } else {
            request.render_tools.as_deref().unwrap_or(&request.tools)
        };
        let chat_bytes: usize = request.messages.iter().chain(tools).map(text_bytes).sum();
        check_prompt_bytes(chat_bytes + request.prompt.as_str().map_or(0, str::len))?;
        if !request.images.is_empty() {
            return self.tokenizer.encode_images(request);
        }
        Ok((self.tokenizer.encode(request)?, vec![]))
    }

    /// The rendered chat prompt that prompt_ids() encodes, with the sentinels restored.
    pub fn prompt_text(&self, request: &Request) -> Res<String> {
        if !self.tokenizer.has("render_prompt") {
            return self.tokenizer.render_chat(request);
        }
        match self.tokenizer.render_prompt(request)? {
            None => self.tokenizer.render_chat(request),
            Some((text, restore)) if !restore.is_empty() => Ok(restore_spans(&text, &restore)),
            Some((text, _)) => Ok(text),
        }
    }

    fn context_int(&self) -> Option<i64> {
        match self.backend.context() {
            Value::Int(i) => Some(i),
            _ => None,
        }
    }

    /// backend.context as Python reads it (an attribute that must exist here).
    fn context_required(&self) -> Res<i64> {
        match self.backend.context() {
            Value::Int(i) => Ok(i),
            Value::Float(f) => Ok(f as i64),
            _ => Err(crate::error::Fail::unexpected("TypeError", "http.py:fit")),
        }
    }

    /// Service.fit
    pub fn fit(&self, request: &Request, prompt_count: i64) -> Res<Request> {
        // Native slots do not use the Flash-Next position limit or its YaRN reserve.
        let policy = self.policy();
        if self.opt.rope_reserve.is_some() && policy.uses_rope_reserve {
            return self.fit_reserve(request, prompt_count);
        }
        if !(request.max_tokens_all || self.opt.clamp_max_tokens) {
            return Ok(request.clone());
        }
        let context = self.context_for(request, self.context_required()?);
        let room = context - prompt_count + 1;
        if request.max_tokens_all {
            let native = match policy.position_limit {
                PositionLimit::Context => context,
                PositionLimit::MaxPositions => MAX_POSITION_EMBEDDINGS,
                PositionLimit::RopeNative => crate::rope::ROPE_NATIVE_POSITIONS,
            };
            let room = crate::rope::max_room(context, prompt_count, native);
            let mut out = request.clone();
            out.max_tokens = room.max(1);
            out.max_tokens_all = false;
            return Ok(out);
        }
        if 1 <= room && room < request.max_tokens {
            let mut out = request.clone();
            out.max_tokens = room;
            return Ok(out);
        }
        Ok(request.clone())
    }

    /// Service.fit_reserve
    pub fn fit_reserve(&self, request: &Request, prompt_count: i64) -> Res<Request> {
        let context = self.context_for(request, self.context_required()?);
        let room = context - prompt_count + 1;
        let mut count = request.max_tokens;
        if request.max_tokens_all {
            count = room.max(1);
        } else if self.opt.clamp_max_tokens && 1 <= room && room < count {
            count = room;
        }
        let reserve = self.opt.rope_reserve.unwrap_or(0);
        let plain = crate::rope::plain_max_tokens(prompt_count, count, reserve);
        let clamped_from = match plain {
            Some(p) if p < count => count,
            _ => 0,
        };
        if let Some(p) = plain {
            count = p;
        }
        let mode = if plain.is_some() {
            Some("plain".to_string())
        } else {
            crate::rope::request_mode(self.opt.rope_word.as_deref().unwrap_or("auto:2"), prompt_count, count)
        };
        let mut out = request.clone();
        out.max_tokens = count;
        out.max_tokens_all = false;
        out.rope_clamped_from = clamped_from;
        out.rope_mode = mode;
        Ok(out)
    }

    /// Service.plan
    pub fn plan(&self, request: &Request) -> Res<Plan> {
        let (ids, offsets) = self.prompt_ids(request)?;
        let fitted = self.fit(request, ids.len() as i64)?;
        // One reasoning token, the close and an answer need at least three positions.
        // For smaller GLM replies, close in the prompt and refit it before submission,
        // keeping the original plan if appending </think> would exceed the context limit.
        if fitted.max_tokens < 3
            && self.policy().closes_short_replies_in_prompt
            && self.think_cap(&fitted).is_some()
            && self.fits(&ids, &fitted)
        {
            let mut closed = request.clone();
            closed.in_thinking = Some(false);
            let (closed_ids, closed_offsets) = self.prompt_ids(&closed)?;
            let closed_fitted = self.fit(&closed, closed_ids.len() as i64)?;
            if self.fits(&closed_ids, &closed_fitted) {
                return Ok((closed_fitted, closed_ids, closed_offsets));
            }
        }
        if self.skips_thinking(&fitted) && self.fits(&ids, &fitted) {
            let mut off = request.clone();
            off.enable_thinking = false;
            off.thinking_skipped_by = Some(SKIPPED_BY.into());
            if request.output_sampling.is_some() && !request.supplied_output_sampling {
                off.output_sampling = None;
            }
            if let Some(nt) = &self.opt.defaults.non_thinking {
                let vocab = self.backend.model_info_vocab();
                for name in SAMPLING_DEFAULT_FIELDS {
                    if request.supplied_sampling.iter().any(|s| s == name) {
                        continue;
                    }
                    match name {
                        "temperature" => off.temperature = nt.temperature,
                        "top_k" => off.top_k = nt.top_k.min(vocab),
                        "top_p" => off.top_p = nt.top_p,
                        "min_p" => off.min_p = nt.min_p,
                        "presence_penalty" => off.presence_penalty = nt.penalties(off.temperature)[0],
                        _ => {}
                    }
                }
            }
            off.rebase_phase_sampling();
            off.apply_phase_penalties(self.opt.defaults.for_mode(false));
            let (off_ids, off_offsets) = self.prompt_ids(&off)?;
            let off_fitted = self.fit(&off, off_ids.len() as i64)?;
            if self.fits(&off_ids, &off_fitted) {
                return Ok((off_fitted, off_ids, off_offsets));
            }
        }
        Ok((fitted, ids, offsets))
    }

    /// Service.fits: the backend's own context check.
    pub fn fits(&self, ids: &[i64], request: &Request) -> bool {
        match self.backend.context() {
            Value::Null => true,
            Value::Int(context) => {
                let effective = self.context_for(request, context);
                !ids.is_empty() && ids.len() as i64 + request.max_tokens - 1 <= effective
            }
            Value::Float(context) => {
                let effective = if request.loop_passes >= crate::looped::DEFAULT_LOOP_PASSES {
                    let limit = self.loop_ctx();
                    if limit > 0 { context.min(limit as f64) } else { context }
                } else {
                    context
                };
                !ids.is_empty() && (ids.len() as i64 + request.max_tokens - 1) as f64 <= effective
            }
            _ => true,
        }
    }

    fn budget(&self, request: &Request) -> Option<i64> {
        request.thinking_budget.filter(|b| *b != 0).or(self.opt.max_thinking_tokens)
    }

    fn effective_answer_room(&self) -> Option<i64> {
        // A positive reserve must fit the close token and at least one answer token on all close-capable families.
        match self.opt.thinking_answer_room {
            Some(1) => Some(2),
            room => room,
        }
    }

    pub fn skips_thinking(&self, request: &Request) -> bool {
        // GLM maps off to low effort and still opens a think block.
        if request.kind != "chat"
            || !request.enable_thinking
            || request.ignore_eos
            || self.policy().always_thinks
            || !self.tokenizer.has("think_close_ids")
            // Auto keeps 75% for the thinking, so a client that asked for thinking gets it at every max_tokens.
            || (request.thinking_requested && self.opt.thinking_answer_room.is_none())
        {
            return false;
        }
        thinking::skips_thinking(
            request.max_tokens,
            self.budget(request),
            self.effective_answer_room(),
            self.opt.min_thinking_tokens,
        )
    }

    /// True when the two-stage thinking-only loop guard is active for this request.
    /// Strictly disabled under `CRUCIBLE_EXACT=1`, `--thinking-loop-guard off`, non-chat, or closed thinking.
    pub fn thinking_loop_guard_active(&self, request: &Request) -> bool {
        if !self.opt.thinking_loop_guard || request.kind != "chat" || request.top_logprobs != 0 {
            return false;
        }
        if exact_mode() {
            return false;
        }
        crate::response::opens_thinking(request, self.policy().always_thinks)
    }

    /// The tool loop guard reads the calls of this request. `ignore_eos` asks for a fixed number of tokens.
    pub fn tool_loop_guard_active(&self, request: &Request) -> bool {
        self.opt.tool_loop_guard && request.kind == "chat" && !request.ignore_eos && !exact_mode()
    }

    /// Use the same phase markers on initial submissions, continuations and tool-tail extensions.
    pub(crate) fn phase_options(&self, request: &Request, options: &mut Dict) {
        if request.phased() && self.tokenizer.has("think_end_id") {
            options.insert("think_end_id".into(), self.tokenizer.think_end_id());
        }
        // Without a close text the guard cannot end a loop, so neither stage acts.
        let guarded = self.thinking_loop_guard_active(request) && self.tokenizer.has("think_close_ids");
        if guarded && self.tokenizer.has("think_end_id") {
            let end_id = self.tokenizer.think_end_id();
            if matches!(end_id, Value::Int(_)) {
                options.entry("think_end_id".into()).or_insert(end_id);
                options.insert("thinking_dry".into(), crate::thinking_loop::thinking_dry_spec());
            }
        }
        // A call can end an open thought (SchedFamilyPolicy::tool_start_closes_thinking), also without tool_sampling.
        if request.tool_sampling.is_some() || (options.contains_key("think_end_id") && request.offers_tools()) {
            if self.tokenizer.has("tool_start_id") {
                options.insert("tool_start_id".into(), self.tokenizer.tool_start_id());
            }
            if self.tokenizer.has("tool_end_id") {
                options.insert("tool_end_id".into(), self.tokenizer.tool_end_id());
            }
            if self.tokenizer.has("tool_start_ids") {
                let ids = self.tokenizer.tool_start_ids();
                if !ids.is_null() {
                    options.insert("tool_start_ids".into(), ids);
                }
            }
            if self.tokenizer.has("tool_end_ids") {
                let ids = self.tokenizer.tool_end_ids();
                if !ids.is_null() {
                    options.insert("tool_end_ids".into(), ids);
                }
            }
        }
    }

    /// Service.think_cap: where the server closes the think block, or None.
    pub fn think_cap(&self, request: &Request) -> Option<ThinkCap> {
        if !crate::response::opens_thinking(request, self.policy().always_thinks) || !self.tokenizer.has("think_close_ids") {
            return None;
        }
        let room = if request.ignore_eos { Some(0) } else { self.effective_answer_room() };
        let budget = if request.ignore_eos {
            request.thinking_budget.filter(|b| *b != 0)
        } else {
            self.budget(request)
        };
        thinking::think_cap(request.max_tokens, budget, room)
    }

    /// The legacy vocabulary of a backend without model fields.
    pub fn legacy_vocab() -> i64 {
        LEGACY_VOCAB
    }

    pub fn context(&self) -> Option<i64> {
        self.context_int()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn incremental_reservations_release_only_acquired_bytes(
            changes in prop::collection::vec((0usize..4, 0u64..80, any::<bool>()), 1..80)
        ) {
            let budget = ByteBudget::new(100, "test");
            let mut permits: [_; 4] = std::array::from_fn(|_| budget.reserve(0).unwrap());
            let mut sizes = [0u64; 4];
            for (i, bytes, reset) in changes {
                if reset {
                    permits[i] = budget.reserve(0).unwrap();
                    sizes[i] = 0;
                }
                let fits = sizes.iter().sum::<u64>() + bytes <= 100;
                prop_assert_eq!(permits[i].grow(bytes).is_ok(), fits);
                if fits {
                    sizes[i] += bytes;
                }
                prop_assert_eq!(budget.used.load(Ordering::Acquire), sizes.iter().sum::<u64>());
            }
            drop(permits);
            prop_assert_eq!(budget.used.load(Ordering::Acquire), 0);
        }

        #[test]
        fn restored_spans_match_a_character_loop(
            text in "[a-c\u{100000}-\u{100003}\u{2063}雪]{0,24}",
            restore in prop::collection::vec(("[b\u{100000}-\u{100003}\u{2063}]{0,2}", ".{0,3}"), 0..5),
        ) {
            let map: HashMap<&str, &str> = restore.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
            let slow: String =
                text.chars().map(|c| c.to_string()).map(|c| map.get(c.as_str()).map_or(c.clone(), |s| s.to_string())).collect();
            prop_assert_eq!(restore_spans(&text, &restore), slow);
        }
    }
}
