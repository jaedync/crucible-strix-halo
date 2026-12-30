//! server/http.py handler_for(service).Handler: the routes, the request checks, the reply loop with its think cap
//! and end-of-turn guard, and the error replies.
use crate::conn::Headers;
use crate::dict;
use crate::error::{ApiError, Fail, Res};
use crate::metrics;
use crate::pyval::{ints, monotonic};
use crate::request::Request;
use crate::response::{CompletionResponse, KEPT_REASONING, KEPT_TOOL_CALL};
use crate::sched::engine_wait::deadline;
use crate::service::Service;
use crate::structured::implicit::requested;
use crate::traits::JobRef;
use crate::wire::{Adapter, Wire};
use crucible_chat::thinking::ThinkCap;
use crucible_chat::{Dict, Value};
use std::ops::ControlFlow;
use std::sync::Arc;

mod choices;
mod pro;
mod query;
pub(crate) mod queue_wait;
mod requests;
mod retry;
#[cfg(test)]
mod tests;
mod tool_loop;

pub use query::{identity_full_digest, trace_since};
pub(crate) use requests::logged_path;
pub use requests::{REQUESTS_PATH, REQUEST_CANCEL_PATH};
pub use retry::RETRY_ROOM_FLOOR;

pub const END_OF_TURN_KEPT: [i64; 2] = [16, 4];
pub const COUNT_TOKENS_PATH: &str = "/v1/messages/count_tokens";
pub const DRAIN_LIMIT_BYTES: u64 = 64 * 1024;
pub const DRAIN_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(500);
pub const MESSAGES_PATH: &str = "/v1/messages";
pub const RESPONSES_PATH: &str = "/v1/responses";
pub const LOGGED_PATHS: [&str; 16] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/models",
    "/v1/identity",
    "/v1/crucible/trace",
    "/v1/crucible/version",
    KV_POOL_RELEASE_PATH,
    COUNT_TOKENS_PATH,
    "/tokenize",
    "/v1/tokenize",
    "/apply-template",
    "/health",
    MESSAGES_PATH,
    RESPONSES_PATH,
    REQUESTS_PATH,
    REQUEST_CANCEL_PATH,
];
/// Release idle KV segments, so another process can use the memory (#297).
pub const KV_POOL_RELEASE_PATH: &str = "/v1/crucible/kv-pool/release";
/// Dashboards poll these at 1 Hz: a successful response writes no access line. Errors still log.
pub const QUIET_PATHS: [&str; 2] = ["/v1/crucible/kv-pool", "/metrics"];
pub const REFUSED_HOST: &str = crate::hosts::REFUSED;

/// The fixed client texts of the protocol errors (PROTOCOL_ERRORS).
pub fn protocol_error_text(code: u16) -> &'static str {
    match code {
        400 => "The request line or headers are malformed.",
        414 => "The request line is too long.",
        431 => "The request headers are too large or too many.",
        501 => "This method is not supported. Use GET or POST.",
        505 => "Use HTTP/1.1.",
        _ => "The request could not be processed.",
    }
}

/// OpenAI-wire error type for HTTP error envelopes.
pub(crate) fn openai_error_type(error: &ApiError) -> &str {
    if let Some(kind) = error.kind.as_deref() {
        kind
    } else if error.status == 429 {
        "rate_limit_error"
    } else if error.status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    }
}

/// OpenAI-wire error code: preserves ApiError.code, maps context_length -> context_length_exceeded,
/// and supplies rate_limit_exceeded on HTTP 429 when no code is set.
pub(crate) fn openai_error_code(error: &ApiError) -> Option<&str> {
    match error.code.as_deref() {
        Some("context_length") => Some("context_length_exceeded"),
        Some(code) => Some(code),
        None if error.status == 429 => Some("rate_limit_exceeded"),
        None => None,
    }
}

/// http.error_body: the OpenAI error object (with the Anthropic envelope for an AuthError).
pub fn error_body(error: &ApiError) -> Value {
    let inner = dict! {
        "message" => error.message.as_str(),
        "type" => openai_error_type(error),
        "param" => error.param.clone().map(Value::Str).unwrap_or(Value::Null),
        "code" => openai_error_code(error).map(Value::str).unwrap_or(Value::Null),
    };
    if error.kind.is_some() {
        Value::Dict(dict! {"type" => "error", "error" => Value::Dict(inner)})
    } else {
        Value::Dict(dict! {"error" => Value::Dict(inner)})
    }
}

/// http.declared_length
pub fn declared_length(headers: Option<&Headers>) -> Option<u64> {
    let headers = headers?;
    let lengths = headers.get_all("Content-Length");
    if !headers.get_all("Transfer-Encoding").is_empty() || lengths.len() != 1 {
        return None;
    }
    let l = lengths[0];
    if !l.is_ascii() || l.is_empty() || !l.bytes().all(|b| b.is_ascii_digit()) || l.len() > 10 {
        return None;
    }
    l.parse().ok()
}

/// The request as the handler sees it.
pub struct Incoming {
    pub command: String,
    pub path: String,
    pub headers: Option<Headers>,
}

/// http.continuation_request
pub fn continuation_request(request: &Request, room: i64, prompt_ids: &[i64], in_thinking: Option<bool>) -> Request {
    let mut follow = request.clone();
    follow.max_tokens = room;
    if request.penalized() {
        follow.penalty_prompt = Some(prompt_ids.len() as i64);
    }
    if request.phased() || in_thinking == Some(true) {
        follow.phase_prompt = Some(prompt_ids.len() as i64);
    }
    if let Some(thinking) = in_thinking {
        follow.in_thinking = Some(thinking);
    }
    follow
}

/// http.constraint_start
fn constraint_start(request: &Request, prompt_ids: &[i64], options: &mut Dict) {
    if request.constraint.is_some() {
        options.insert("constraint_from".into(), Value::Int(prompt_ids.len() as i64));
    }
}

fn concat(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut v = a.to_vec();
    v.extend_from_slice(b);
    v
}

/// What the request's adapter is.
pub fn adapter_for(route: &str) -> Option<Arc<dyn Adapter>> {
    match route {
        MESSAGES_PATH | COUNT_TOKENS_PATH => Some(crate::messages_api::adapter()),
        RESPONSES_PATH => Some(crate::responses_api::adapter()),
        _ => None,
    }
}

/// Service.next_event (a static method in Python): the job's next event. idle() runs between polls while none comes;
/// it may fail to end the wait. `disk_progress_at` moves the deadline while a silent engine reads the disk.
pub fn next_event(
    job: &dyn crate::traits::Job,
    timeout: f64,
    idle: Option<&mut dyn FnMut() -> Res<()>>,
    disk_progress_at: &dyn Fn() -> f64,
) -> Res<Dict> {
    let event = match idle {
        None => job.next_event(timeout)?,
        Some(idle) => {
            let start = monotonic();
            loop {
                let remaining = deadline(start, timeout, disk_progress_at()) - monotonic();
                if remaining <= 0.0 {
                    break None;
                }
                match job.next_event(crate::tunables::get().poll_seconds.min(remaining))? {
                    Some(e) => break Some(e),
                    None => idle()?,
                }
            }
        }
    };
    let Some(event) = event else {
        return Err(ApiError::status("The queued request timed out. Try again later.", 503).into());
    };
    let Value::Dict(event) = event else {
        return Err(Fail::unexpected("AttributeError", "http.py:next_event"));
    };
    if event.get("event").and_then(Value::as_str) == Some("error") {
        let message = match event.get("error") {
            Some(Value::Str(s)) => s.clone(),
            Some(other) => crate::api::py_str(other),
            None => "The engine request failed.".into(),
        };
        // event.get("status") == 400: an int, a float or a big int of that value.
        let status = if event.get("status").and_then(|v| crate::pyval::as_f64(Some(v))) == Some(400.0)
            && !matches!(event.get("status"), Some(Value::Bool(_)))
        {
            400
        } else {
            503
        };
        return Err(ApiError::status(message, status).into());
    }
    Ok(event)
}

pub struct Handler<'s> {
    pub service: &'s Service,
    /// Declared before `wire` so `Tracked::drop` cancels jobs while `wire.jobs` still owns strong `JobRef`s.
    tracked: requests::Tracked<'s>,
    pub wire: Wire,
    pub req: Incoming,
    pub output: Option<CompletionResponse>,
    pub adapter: Option<Arc<dyn Adapter>>,
    pub body_read: bool,
    pub api_body: Value,
    /// The unkeyed pool: the key check passed (Handler.authorize calls unkeyed.keyed).
    pub on_keyed: Option<Box<dyn FnMut() + 's>>,
    /// The read deadline: the head and body are in (Handler.request_read).
    pub on_read: Option<Box<dyn FnMut() + 's>>,
    /// The last check of the client while events come.
    client_checked: f64,
    /// The tokens of the choices of an n > 1 request.
    choice_tokens: usize,
    /// The request of this choice (n > 1).
    group: Option<Arc<choices::Group>>,
    pro_ready: Option<crate::pro::recipe::Ready>,
    pro_worker: bool,
    /// The thoughts that the server closed.
    closed_thoughts: usize,
    /// The tokens that the server wrote for its closes.
    forced_tokens: usize,
}

/// NemoChonk can open a thought again after a close, and each close starts a job. After this many closes, the next
/// thought that reaches a limit ends the reply.
const MAX_CLOSED_THOUGHTS: usize = 4;

enum Outcome {
    Ended,
    Continued,
}

impl<'s> Handler<'s> {
    pub fn new(service: &'s Service, wire: Wire, req: Incoming) -> Handler<'s> {
        let handler = Handler {
            service,
            tracked: Default::default(),
            wire,
            req,
            output: None,
            adapter: None,
            body_read: false,
            api_body: Value::Null,
            on_keyed: None,
            on_read: None,
            client_checked: monotonic(),
            choice_tokens: 0,
            group: None,
            pro_ready: None,
            pro_worker: false,
            closed_thoughts: 0,
            forced_tokens: 0,
        };
        match service.backend.experimental_pro() {
            Some((event, high, exact)) => handler.with_pro_ready(event, high, exact),
            None => handler,
        }
    }

    fn push_job(&mut self, job: JobRef) {
        if let Some(group) = &self.group {
            group.add(&job);
        }
        self.tracked.add(&job);
        self.wire.jobs.push(job);
    }

    fn headers(&self) -> Headers {
        self.req.headers.clone().unwrap_or_default()
    }

    /// Handler.client_request_id
    pub fn client_request_id(&self) -> Option<String> {
        let headers = self.req.headers.as_ref()?;
        metrics::client_request_id(headers.get(&self.service.opt.client_request_id_header)).map(str::to_string)
    }

    fn request_read(&mut self) {
        if let Some(f) = self.on_read.as_mut() {
            f();
        }
    }

    /// send_error of a protocol error before a method handler runs.
    pub fn send_error(&mut self, code: u16) {
        let error = ApiError::status(protocol_error_text(code), code);
        let crid = self.client_request_id();
        self.service.emit(&metrics::client_error_line(&Value::Null, code, &error, false, crid.as_deref()));
        let _ = self.wire.send_json(code, &error_body(&error), &[]);
    }

    /// handle_one_request after the parse: the method, and the last resort for an unexpected failure.
    pub fn dispatch(&mut self) {
        // The block of the lone surrogates of this request's body (crucible_chat::surrogates) ends with it.
        let _surrogates = crucible_chat::surrogates::Scope::request();
        self.wire.client_request_id = self.client_request_id();
        let result = match self.req.command.as_str() {
            _ if self.is_requests_route() => self.serve_requests_route(),
            "GET" => self.do_get(),
            "POST" => self.do_post(),
            _ => {
                self.send_error(501);
                Ok(())
            }
        };
        if let Err(fail) = result {
            self.last_resort(fail);
        }
        self.output = None;
        self.wire.jobs.clear();
    }

    /// The method alone, as an invoke() test calls do_POST: an unexpected failure goes to the caller.
    pub fn dispatch_raising(&mut self) -> Res<()> {
        let _surrogates = crucible_chat::surrogates::Scope::request();
        self.wire.client_request_id = self.client_request_id();
        let result = match self.req.command.as_str() {
            _ if self.is_requests_route() => self.serve_requests_route(),
            "GET" => self.do_get(),
            "POST" => self.do_post(),
            _ => Err(Fail::unexpected("AttributeError", "no such method")),
        };
        self.output = None;
        self.wire.jobs.clear();
        result
    }

    fn last_resort(&mut self, fail: Fail) {
        self.wire.close_connection = true;
        let message = match &fail {
            Fail::Unexpected { kind, at, .. } if at.is_empty() => format!("unexpected {kind}"),
            Fail::Unexpected { kind, at, .. } => format!("unexpected {kind} at {at}"),
            Fail::Api(e) => format!("unexpected ApiError at {}", e.message),
            Fail::Gone(kind) => format!("unexpected {kind}"),
        };
        let request_id = self.wire.request_id();
        let crid = self.wire.client_request_id.clone();
        self.service.emit(&metrics::error_line(
            &request_id,
            500,
            &message,
            self.wire.response_started,
            crid.as_deref(),
        ));
        let failure = ApiError::status("The server could not process the request.", 500);
        if !self.wire.response_started {
            let body = self.error_body(&failure);
            let _ = self.wire.send_json(500, &body, &[]);
        } else if self.output.as_ref().is_some_and(|o| o.headers_sent) {
            let _ = self.stream_error(&failure);
        }
    }

    fn local_host(&self) -> Result<(), ApiError> {
        let headers = self.headers();
        if self.service.opt.allowed_hosts.is_some() && headers.get_all("Host").len() > 1 {
            return Err(ApiError::status("Send one Host header.", 400));
        }
        if !crate::hosts::host_allowed(headers.get("Host"), self.service.opt.allowed_hosts.as_deref()) {
            return Err(ApiError::status(REFUSED_HOST, 403));
        }
        Ok(())
    }

    fn authorize(&mut self) -> Result<(), ApiError> {
        if let Some(gate) = &self.service.api_key {
            gate.check(&self.headers())?;
            if let Some(f) = self.on_keyed.as_mut() {
                f();
            }
        }
        Ok(())
    }

    fn reject_transfer_encoding(&self) -> Result<(), ApiError> {
        if !self.headers().get_all("Transfer-Encoding").is_empty() {
            return Err(ApiError::new("Use Content-Length. Chunked request bodies are not supported."));
        }
        Ok(())
    }

    fn error_body(&self, error: &ApiError) -> Value {
        match &self.adapter {
            Some(a) => a.error_body(error),
            None => error_body(error),
        }
    }

    fn stream_error(&mut self, error: &ApiError) -> Res<()> {
        if let Some(a) = self.adapter.clone() {
            return a.stream_error(&mut self.wire, error);
        }
        self.wire.sse(&error_body(error))?;
        self.wire.sse(&Value::str("[DONE]"))
    }

    fn send_api_error(&mut self, error: ApiError, started: bool) {
        let request_id = self.wire.request_id();
        let crid = self.wire.client_request_id.clone();
        if error.status < 500 {
            self.service.emit(&metrics::client_error_line(&request_id, error.status, &error, started, crid.as_deref()));
        } else {
            self.service.emit(&metrics::error_line(
                &request_id,
                error.status,
                &error.message,
                started,
                crid.as_deref(),
            ));
        }
        let result = if started {
            self.stream_error(&error)
        } else if !self.wire.response_started {
            let body = self.error_body(&error);
            let mut headers = error.headers;
            if error.status == 429 && !headers.iter().any(|(k, _)| k.eq_ignore_ascii_case("retry-after")) {
                headers.push(("Retry-After".into(), "1".into()));
            }
            let r = self.wire.send_json(error.status, &body, &headers);
            if r.is_ok() && !matches!(error.status, 401 | 403) {
                self.discard_sent_body();
            }
            r
        } else {
            Ok(())
        };
        // Error output has the same disconnect semantics as successful output.
        let _ = result;
        self.wire.close_connection = true;
    }

    fn do_get(&mut self) -> Res<()> {
        self.request_read();
        match self.get_route() {
            Ok(()) => Ok(()),
            Err(Fail::Api(e)) => {
                self.send_api_error(e, false);
                Ok(())
            }
            Err(other) => Err(other),
        }
    }

    fn get_route(&mut self) -> Res<()> {
        self.local_host()?;
        let full = self.req.path.clone();
        let (path, query) = full.split_once('?').unwrap_or((full.as_str(), ""));
        if path != "/health" {
            self.authorize()?;
        }
        self.reject_transfer_encoding()?;
        let service = self.service;
        if path == "/v1/crucible/trace" {
            let since = trace_since(query)?;
            let data = service.backend.trace_since(since)?;
            return self.wire.send_json(200, &Value::Dict(dict! {"object" => "crucible.trace", "data" => data}), &[]);
        }
        if path == "/v1/crucible/version" {
            let body = dict! {"object" => "crucible.version", "version" => crate::version::server_version(),
            "commit" => crate::version::server_commit()};
            return self.wire.send_json(200, &Value::Dict(body), &[]);
        }
        if path == "/v1/identity" {
            let full = identity_full_digest(query)?;
            let body = match service.identity() {
                Some(state) => state.to_response_dict(service, full),
                None => crate::identity::fallback_response_dict(service),
            };
            return self.wire.send_json(200, &Value::Dict(body), &[]);
        }
        if path == "/v1/crucible/kv-pool" {
            let body = match service.backend.kv_pool_snapshot() {
                Some(mut snapshot) => {
                    snapshot.insert("object".into(), Value::str("crucible.kv_pool"));
                    snapshot.insert("schema_version".into(), Value::Int(1));
                    snapshot.insert("supported".into(), Value::Bool(true));
                    snapshot.insert("model".into(), Value::str(&service.opt.model));
                    snapshot
                }
                None => dict! {
                    "object" => "crucible.kv_pool",
                    "schema_version" => 1i64,
                    "supported" => false,
                },
            };
            return self.wire.send_json(200, &Value::Dict(body), &[]);
        }
        if path == "/health" {
            if service.backend.fatal().truthy() {
                return Err(ApiError::status("The engine stopped.", 503).into());
            }
            let mut body = dict! {"status" => "ok", "sampling_defaults" => sampling_defaults(service)};
            body.extend(health_counts(service));
            return self.wire.send_json(200, &Value::Dict(body), &[]);
        }
        if path == "/metrics" {
            let body = crate::metrics_prom::render(service.backend.as_ref());
            return self.wire.send_text(200, &body, "text/plain; version=0.0.4; charset=utf-8");
        }
        if path != "/v1/models" {
            return Err(ApiError::status("This endpoint is not supported.", 404).into());
        }
        self.models()
    }

    fn models(&mut self) -> Res<()> {
        let service = self.service;
        let version = crate::version::server_version();
        let context = service.context().filter(|&n| n > 0);
        let canon = service.canon_available();
        let looping = service.loop_available();
        let ablate = service.ablate_available();
        let defaults = sampling_defaults(service);
        let capabilities = dict! {
            "phase_sampling" => service.backend.output_sampling_ready(),
            "think_moe_top_k" => service.sampling_limits.think_moe_top_k_max > 0,
            "ablate" => ablate, "loop" => looping, "prime" => canon, "canon" => canon, "vision" => service.opt.vision.is_some(),
        };
        let mut data = Vec::new();
        for mode in service.advertised_modes() {
            let active = mode.names().map(Value::str).collect();
            let mut caps = capabilities.clone();
            caps.insert("active_modifiers".into(), Value::List(active));
            let mut entry = dict! {
                "id" => mode.id(&service.opt.model), "object" => "model", "created" => 0i64, "owned_by" => "crucible",
                "crucible_version" => version.as_str(), "sampling_defaults" => defaults.clone(),
                "capabilities" => caps,
            };
            if let Some(tokens) = context {
                let limit = if mode.passes > 0 { service.loop_context(tokens) } else { tokens };
                entry.insert("max_model_len".into(), Value::Int(limit));
                entry.insert("context_length".into(), Value::Int(limit));
            }
            data.push(Value::Dict(entry));
        }
        let body = dict! {"object" => "list", "crucible_version" => version.as_str(), "data" => data};
        self.wire.send_json(200, &Value::Dict(body), &[])
    }

    /// GET already released its read deadline. A refused Expect client will not send a body.
    fn discard_sent_body(&mut self) {
        let expect = self.req.headers.as_ref().and_then(|h| h.get("Expect"));
        if self.req.command == "POST" && !expect.is_some_and(|value| value.eq_ignore_ascii_case("100-continue")) {
            self.discard_body();
        }
    }

    /// SH-2: read the rest of a refused body before the close, bounded by size and time.
    fn discard_body(&mut self) {
        if self.body_read {
            return;
        }
        self.body_read = true;
        let Some(length) = declared_length(self.req.headers.as_ref()) else { return };
        if length > DRAIN_LIMIT_BYTES {
            return;
        }
        self.wire.conn.drain_body(length as usize, DRAIN_TIMEOUT);
    }

    fn read_body(&mut self) -> Res<Value> {
        self.local_host()?;
        self.authorize()?;
        self.reject_transfer_encoding()?;
        let headers = self.headers();
        let lengths = headers.get_all("Content-Length");
        if lengths.len() != 1 || !lengths[0].is_ascii() || !crate::api::py_isdecimal(lengths[0]) {
            return Err(ApiError::status("A valid ASCII Content-Length is required.", 411).into());
        }
        let limit = format!("The request body must fit the {} MiB limit.", self.service.opt.max_body_mib);
        if lengths[0].len() > 10 {
            return Err(ApiError::status(limit, 413).into());
        }
        let length: u64 = lengths[0].parse().unwrap_or(0);
        if length == 0 {
            return Err(ApiError::new("The request body is empty. Send a JSON object.").into());
        }
        if length > (self.service.opt.max_body_mib as u64) * 1024 * 1024 {
            return Err(ApiError::status(limit, 413).into());
        }
        if headers.content_type() != "application/json" {
            return Err(ApiError::status("Use Content-Type: application/json.", 415).into());
        }
        let _body_permit = self.service.reserve_body_bytes(length)?;
        let raw = self.wire.conn.read_body(length as usize)?;
        self.body_read = true;
        self.request_read();
        if raw.len() as u64 != length {
            return Err(ApiError::new("The request body is incomplete.").into());
        }
        crate::api::parse_body(&raw).map_err(Fail::Api)
    }

    fn idle(&mut self) -> Res<()> {
        self.tracked.check()?;
        if self.wire.conn.client_gone() {
            return Err(Fail::Gone("ConnectionResetError"));
        }
        self.keepalive(crate::tunables::get().keepalive_seconds)
    }

    /// idle() runs only when no event comes. Tokens can come faster than its poll, so read the client here too.
    fn check_client(&mut self) -> Res<()> {
        self.tracked.check()?;
        let now = monotonic();
        if now - self.client_checked < crate::tunables::get().poll_seconds {
            return Ok(());
        }
        self.client_checked = now;
        if self.wire.conn.client_gone() {
            return Err(Fail::Gone("ConnectionResetError"));
        }
        Ok(())
    }

    fn keepalive(&mut self, interval: f64) -> Res<()> {
        // The choices of one reply share a wire. Their request keeps it alive.
        if self.output.as_ref().is_some_and(|o| o.headers_sent && !o.is_choice())
            && monotonic() - self.wire.last_write >= interval {
            self.wire.write(b": keepalive\n\n")?;
            self.wire.last_write = monotonic();
        }
        Ok(())
    }

    /// Service.next_event with idle polls.
    fn wait_event(&mut self, job: &JobRef, first: bool) -> Res<Dict> {
        let t = crate::tunables::get();
        let timeout = if first { t.first_event_seconds } else { t.next_event_seconds };
        // The first event already has an hour. A later one shares the engine with a prompt that waits for the disk.
        let backend = &self.service.backend;
        let disk_progress_at = || if first { 0.0 } else { backend.disk_progress_at() };
        let mut idle = || self.idle();
        let event = next_event(job.as_ref(), timeout, Some(&mut idle), &disk_progress_at)?;
        self.check_client()?;
        // A busy queue can still leave the wire silent while the tool parser buffers arguments.
        self.keepalive(t.keepalive_seconds)?;
        Ok(event)
    }

    fn count_tokens(&mut self) -> Res<()> {
        let body = self.read_body()?;
        let chat = crate::anthropic::chat_body(&body)?;
        let request = self.chat_request(chat, Some(crate::anthropic::FORMAT_FIELD), crate::anthropic::RENDER_STRICT)?;
        let (_, ids, _) = self.service.plan(&request)?;
        self.tracked.release_permit();
        self.wire.send_json(200, &Value::Dict(dict! {"input_tokens" => ids.len()}), &[])
    }

    fn chat_request(&mut self, body: Value, format_field: Option<&str>, render_strict: bool) -> Res<Request> {
        let crid = self.client_request_id();
        let body = crate::lenient::request_body(self.service, body, crid.as_deref())?;
        let options = self.validate_options(format_field, render_strict)?;
        Ok(crate::api::validate_with_recipe(&body, "chat", &options, self.service.canon.as_ref())?.0)
    }

    fn validate_options(&self, format_field: Option<&str>, render_strict: bool) -> Res<crate::api::ValidateOptions> {
        let s = self.service;
        Ok(crate::api::ValidateOptions {
            model: s.opt.model.clone(),
            model_aliases: s.opt.model_aliases.clone(),
            default_thinking: s.default_thinking(),
            vision: s.opt.vision.clone(),
            vocab: s.vocab()?,
            default_mtp_prefix: s.opt.default_mtp_prefix,
            defaults: s.opt.defaults.clone(),
            ablated_names: Some(s.ablated_names.clone()),
            ablate_available: s.ablate_available(),
            looped_names: Some(s.looped_names.clone()),
            loop_available: s.loop_available(),
            loop_max_passes: s.loop_max_passes(),
            loop_pass_banks: s.loop_pass_banks(),
            structured: s.structured(),
            format_field: format_field.unwrap_or("response_format").to_string(),
            render_strict,
            call_form: s.call_form().map(str::to_string),
            allow_numeric_reasoning_effort: s.tokenizer.flag("deepseekv41"),
            choices: self
                .adapter
                .is_none()
                .then(|| crate::api::ChoiceLimit { streams: s.backend.choice_slots() }),
            max_stop_sequences: self.adapter.as_ref().map_or(crate::stop::MAX_SEQUENCES, |a| a.max_stop_sequences()),
        })
    }

    fn kv_pool_release(&mut self) -> Res<()> {
        let Value::Dict(body) = self.read_body()? else {
            return Err(ApiError::new("The request must be a JSON object.").into());
        };
        if let Some(name) = body.keys().find(|k| k.as_str() != "target_segments") {
            return Err(ApiError::new(format!("Unknown field: {name}.")).into());
        }
        let target = match body.get("target_segments") {
            None => 0,
            Some(Value::Int(n)) if (0..=256).contains(n) => *n as u32,
            Some(_) => {
                let text = "target_segments must be an integer from 0 to 256.";
                return Err(ApiError::param(text, "target_segments").into());
            }
        };
        let released = self.service.backend.kv_pool_release(target)?;
        let mut reply = released.unwrap_or_default();
        // An engine without a pool answers too.
        let supported = matches!(reply.get("supported"), Some(Value::Bool(true)));
        reply.insert("object".into(), Value::str("crucible.kv_pool.release"));
        reply.insert("schema_version".into(), Value::Int(1));
        reply.insert("supported".into(), Value::Bool(supported));
        reply.insert("model".into(), Value::str(&self.service.opt.model));
        self.tracked.release_permit();
        self.wire.send_json(200, &Value::Dict(reply), &[])
    }

    fn tokenize(&mut self) -> Res<()> {
        let body = self.read_body()?;
        let Value::Dict(mut d) = body else {
            return Err(ApiError::new("The request must be a JSON object.").into());
        };
        if d.get("with_pieces").is_some_and(|v| v.truthy()) {
            return Err(ApiError::param("with_pieces is not supported.", "with_pieces").into());
        }
        for name in ["add_special", "parse_special", "with_pieces"] {
            if let Some(v) = d.get(name) {
                if !matches!(v, Value::Bool(_)) {
                    return Err(ApiError::param(format!("{name} must be true or false."), name).into());
                }
            }
        }
        d.retain(|k, _| !["add_special", "parse_special", "with_pieces"].contains(&k.as_str()));
        if d.contains_key("messages") && d.contains_key("content") {
            return Err(ApiError::param("Send content or messages, not both.", "content").into());
        }
        let ids: Vec<i64>;
        if d.contains_key("messages") {
            let request = self.chat_request(Value::Dict(d), None, true)?;
            ids = self.service.plan(&request)?.1;
        } else if d.contains_key("content") && d.keys().any(|k| k != "content" && k != "model") {
            let mut extra: Vec<&String> = d.keys().filter(|k| *k != "content" && *k != "model").collect();
            extra.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
            let field = extra[0].clone();
            return Err(ApiError::param(format!("{field} is not supported with content."), &field).into());
        } else if matches!(d.get("content"), Some(Value::Str(s)) if s.is_empty()) {
            ids = vec![];
        } else if let Some(content) = d.get("content") {
            if !matches!(content, Value::Str(_) | Value::List(_)) {
                return Err(ApiError::param("content must be text or a list of token IDs.", "content").into());
            }
            let mut body = dict! {"prompt" => content.clone()};
            if let Some(m) = d.get("model") {
                body.insert("model".into(), m.clone());
            }
            let mut options = self.validate_options(None, true)?;
            options.default_thinking = false;
            options.vision = None;
            options.default_mtp_prefix = crate::request::MTP_WINDOW;
            options.defaults = crate::api::ServerDefaults::default();
            options.call_form = None;
            let (request, _) = crate::api::validate_with_recipe(
                &Value::Dict(body),
                "completion",
                &options,
                self.service.canon.as_ref(),
            )?;
            ids = self.service.prompt_ids(&request)?.0;
        } else {
            return Err(ApiError::param("Send content (text or token IDs) or messages.", "content").into());
        }
        self.tracked.release_permit();
        self.wire.send_json(200, &Value::Dict(dict! {"tokens" => ints(&ids)}), &[])
    }

    fn apply_template(&mut self) -> Res<()> {
        let body = self.read_body()?;
        if let Value::Dict(d) = &body {
            if !d.contains_key("messages") {
                return Err(ApiError::param("messages must be a nonempty list.", "messages").into());
            }
        }
        let request = self.chat_request(body, None, true)?;
        let (request, _, _) = self.service.plan(&request)?;
        let text = self.service.prompt_text(&request)?;
        self.tracked.release_permit();
        self.wire.send_json(200, &Value::Dict(dict! {"prompt" => text}), &[])
    }

    fn do_post(&mut self) -> Res<()> {
        self.wire.jobs.clear();
        self.output = None;
        self.body_read = false;
        self.choice_tokens = 0;
        self.wire.last_write = monotonic();
        let address = self.wire.conn.client_address();
        let route = self.req.path.split('?').next().unwrap_or("").to_string();
        self.adapter = adapter_for(&route);
        let mut started = false;
        let mut finished: Option<(Request, Vec<i64>)> = None;
        let result = self.post_body(&address, &route, &mut started, &mut finished);
        let started = started || self.output.as_ref().is_some_and(|o| o.headers_sent);
        let cancelled = result.is_err() && self.tracked.settle().is_err();
        let outcome = match result {
            Ok(()) => Ok(()),
            Err(fail) if cancelled => self.end_cancelled(fail, started),
            Err(Fail::Api(error)) => {
                self.send_api_error(error, started);
                Ok(())
            }
            Err(Fail::Gone(_)) => {
                self.wire.close_connection = true;
                if !self.wire.jobs.is_empty() {
                    let request_id = self.wire.request_id();
                    let count = self.output.as_ref().map_or(0, |o| o.ids.len()) + self.choice_tokens;
                    let crid = self.wire.client_request_id.clone();
                    self.service.emit(&metrics::cancel_line(&request_id, count as i64, started, crid.as_deref()));
                }
                Ok(())
            }
            Err(other) => Err(other),
        };
        for job in &self.wire.jobs {
            job.cancel();
        }
        self.tracked.finish();
        self.api_body = Value::Null;
        if let Some((request, prompt_ids)) = finished {
            self.capture(&request, &prompt_ids);
        }
        outcome
    }

    fn capture(&mut self, request: &Request, prompt_ids: &[i64]) {
        self.capture_turn(request, prompt_ids);
        let service = self.service;
        let output_ids = self.output.as_ref().map(|o| o.ids.as_slice()).unwrap_or_default();
        if service.opt.extend_tool_tails {
            if let Some(message) = self.output.as_ref().and_then(|o| o.message.as_ref()) {
                if message.truthy() {
                    crate::tool_tail::extend(service, request, prompt_ids, output_ids, message);
                }
            }
        }
    }

    fn capture_turn(&self, request: &Request, prompt_ids: &[i64]) {
        let service = self.service;
        let Some(capture) = &service.capture else { return };
        let output_ids = self.output.as_ref().map(|o| o.ids.as_slice()).unwrap_or_default();
        let (tools, thinking) = (!request.tools.is_empty(), request.enable_thinking);
        let kept_end = self.output.as_ref().is_some_and(|o| o.end_of_turn_kept.iter().any(|&n| n > 0));
        let meta = crate::draft_capture::TurnMetadata {
            finish_reason: self.output.as_ref().map_or(0, |o| o.capture_finish),
            flags: u16::from(request.stream)
                | (u16::from(request.spec > 0) << 1)
                | (u16::from(!request.images.is_empty()) << 2)
                | (u16::from(self.forced_tokens > 0 || kept_end) << 3),
            session: self.wire.jobs.first().map_or(0, |job| job.capture_session()),
        };
        service.capture_trace(capture.as_ref(), tools, thinking, prompt_ids, output_ids, meta);
        if !capture.has_stats() {
            return;
        }
        let turns: Vec<Value> = self.wire.jobs.iter().map(|job| job.turn()).collect();
        service.capture_draft(tools, thinking, &turns);
    }

    /// Drop heavy input payloads from `api_body` once chat conversion and prompt_request finish, keeping only small
    /// response-echo and sink settings while the request waits in the queue or runs pro synthesis.
    fn trim_api_body(&mut self) {
        if let Value::Dict(d) = &mut self.api_body {
            d.shift_remove("input");
            d.shift_remove("messages");
            d.shift_remove("system");
        }
    }

    fn post_body(
        &mut self,
        address: &Option<String>,
        route: &str,
        started: &mut bool,
        finished: &mut Option<(Request, Vec<i64>)>,
    ) -> Res<()> {
        let service = self.service;
        self.local_host()?;
        self.authorize()?;
        self.reject_transfer_encoding()?;
        let permit = service.admit_client(address)?;
        self.tracked.set_permit(permit);
        match route {
            COUNT_TOKENS_PATH => return self.count_tokens(),
            "/tokenize" | "/v1/tokenize" => return self.tokenize(),
            "/apply-template" => return self.apply_template(),
            KV_POOL_RELEASE_PATH => return self.kv_pool_release(),
            _ => {}
        }
        let (kind, body, format_field, render_strict) = if let Some(adapter) = self.adapter.clone() {
            self.api_body = self.read_body()?;
            let mut body = adapter.chat_body(&self.api_body)?;
            adapter.strict_default(&mut body, service.structured(), service.call_form())?;
            ("chat", body, Some(adapter.format_field()), adapter.render_strict())
        } else if route == "/v1/chat/completions" || route == "/v1/completions" {
            let kind = if route == "/v1/chat/completions" { "chat" } else { "completion" };
            let raw = self.read_body()?;
            let crid = self.client_request_id();
            (kind, crate::lenient::request_body(service, raw, crid.as_deref())?, None, true)
        } else {
            return Err(ApiError::status("This endpoint is not supported.", 404).into());
        };
        let options = self.validate_options(format_field, render_strict)?;
        let (mut request, mut rules) = crate::api::validate_with_recipe(&body, kind, &options, service.canon.as_ref())?;
        if route == RESPONSES_PATH
            && self
                .api_body
                .get("tools")
                .and_then(Value::as_list)
                .is_some_and(|tools| tools.iter().any(crate::responses_api::cached_web_search))
        {
            rules.push("responses:cached_web_search_omitted".into());
        }
        let adapted = (!rules.is_empty()).then(|| rules.join(", "));
        if let Some(names) = &adapted {
            let mut record = dict! {"rules" => names};
            if let Some(id) = self.client_request_id() {
                record.insert("client_request_id".into(), Value::Str(id));
            }
            service.emit(&format!("crucible_adapted {}", crate::pyval::dumps_log(&Value::Dict(record))));
        }
        if let Some(adapter) = self.adapter.clone() {
            request = adapter.prompt_request(request, &self.api_body)?;
        }
        let pro = self.pro_recipe(&request, &body, &options)?;
        drop(body);
        self.trim_api_body();
        self.track(route, &request);
        if let Some(recipe) = pro {
            return self.serve_pro(&request, recipe, adapted);
        }
        let (request, prompt_ids, offsets) = service.plan(&request)?;
        self.tracked.set_prompt_tokens(prompt_ids.len());
        let mut options = Dict::new();
        if let Some(crid) = self.client_request_id() {
            options.insert("client_request_id".into(), Value::Str(crid));
        }
        let cap = service.think_cap(&request);
        let loop_guard_armed =
            service.thinking_loop_guard_active(&request) && service.tokenizer.has("think_close_ids");
        if cap.is_some() || loop_guard_armed {
            options.insert("log_turn".into(), Value::Bool(false));
        }
        if !offsets.is_empty() {
            options.insert("image_offsets".into(), ints(&offsets));
        }
        service.phase_options(&request, &mut options);
        if service.tokenizer.has("cache_prefix_tokens") {
            let prefix = service.tokenizer.cache_prefix_tokens(&request, &prompt_ids)?;
            let shared = if service.tokenizer.has("shared_prefix_tokens") {
                service.tokenizer.shared_prefix_tokens(&request, &prompt_ids)?
            } else {
                Value::Int(0)
            };
            options.insert("cache_prefix_tokens".into(), prefix);
            if shared.truthy() {
                options.insert("shared_prefix_tokens".into(), shared.clone());
            }
            if service.tokenizer.has("prefix_marks") {
                let marks = service.tokenizer.prefix_marks(&request, &prompt_ids, &shared)?;
                if marks.truthy() {
                    options.insert("prefix_marks".into(), marks);
                }
            }
        }
        if !request.cache_breakpoints.is_empty()
            && request.cache_control != "bypass"
            && service.tokenizer.has("cache_breakpoint_tokens")
        {
            let bps = service.tokenizer.cache_breakpoint_tokens(&request, &prompt_ids)?;
            if !bps.is_empty() {
                options.insert("cache_breakpoints".into(), ints(&bps));
            }
        }
        if service.opt.extend_tool_tails && crate::tool_tail::running(service.tail_extensions.as_ref(), &prompt_ids)? {
            let tails = service.tail_extensions.clone();
            crate::tool_tail::wait(tails.as_ref(), &prompt_ids, service.log.as_ref(), &mut || self.idle())?;
        }
        let mut first_options = options.clone();
        self.tracked.start(&mut first_options)?;
        if let Some(c) = &cap {
            first_options.insert("think_cap".into(), Value::Int(c.tokens));
        }
        if !request.choice_seeds.is_empty() {
            let shared = choices::Shared { prompt_ids: &prompt_ids, options: &options, cap: &cap };
            return self.serve_choices(&request, &first_options, shared, adapted, started);
        }
        let job = service
            .backend
            .submit_checked(&prompt_ids, &request, &first_options, &mut || self.caller_gone())?;
        self.push_job(job);
        let sink = self.adapter.as_ref().map(|a| a.sink(&request, &self.api_body));
        self.api_body = Value::Null;
        let mut output = CompletionResponse::new(service, &request, &prompt_ids, sink)?;
        output.adapted = adapted;
        self.output = Some(output);
        // Entry::add cancels a late job. Check again after output setup, before the stream can start.
        self.tracked.check()?;
        if requested(&request).is_none() {
            let mut output = self.output.take().unwrap();
            let r = output.headers(&mut self.wire);
            self.output = Some(output);
            r?;
        }
        *started = request.stream && self.output.as_ref().unwrap().headers_sent;
        self.wire.last_write = monotonic();
        let job = self.wire.jobs.last().unwrap().clone();
        let first = self.wait_event(&job, true)?;
        self.complete(&request, &prompt_ids, first, &options, cap)?;
        *finished = Some((request, prompt_ids));
        Ok(())
    }

    fn with_output<T>(&mut self, f: impl FnOnce(&mut CompletionResponse, &mut Wire, &Service) -> Res<T>) -> Res<T> {
        let mut output = self.output.take().expect("an output");
        let r = f(&mut output, &mut self.wire, self.service);
        self.tracked.count(output.ids.len());
        self.output = Some(output);
        r
    }

    fn out(&self) -> &CompletionResponse {
        self.output.as_ref().expect("an output")
    }

    fn complete(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        first: Dict,
        options: &Dict,
        cap: Option<ThinkCap>,
    ) -> Res<()> {
        self.with_output(|o, w, _| o.start(w))?;
        let mut job = self.wire.jobs.last().unwrap().clone();
        let mut first_id = if self.wire.jobs.len() > 1 { self.out().ids.len() } else { 0 };
        let mut prompt_count = prompt_ids.len() + first_id;
        let mut event = first;
        let loop_guard_armed = self.guard_active(request);
        let mut loop_guard = loop_guard_armed.then(crate::thinking_loop::ThinkingLoopGuard::new);
        let mut tool_guard = self.tool_loop_guard(request);
        loop {
            let token = self.service.validate_event(&event, self.out().ids.len(), prompt_count, request, first_id)?;
            let Some(token) = token else {
                let resumed = self.resume_bounded(request, prompt_ids, &job, first_id, &event, options)?;
                match resumed {
                    None => break,
                    Some(prompt) => {
                        job = self.wire.jobs.last().unwrap().clone();
                        prompt_count = prompt.len();
                        first_id = self.out().ids.len();
                        event = self.wait_event(&job, true)?;
                        continue;
                    }
                }
            };
            let is_stop = !request.ignore_eos && self.service.tokenizer.is_stop(token)?;
            let outcome = if is_stop {
                self.keep_end_of_turn(
                    request,
                    prompt_ids,
                    prompt_count,
                    &job,
                    token,
                    first_id,
                    options,
                    cap.as_ref(),
                )?
            } else {
                None
            };
            match outcome {
                Some(Outcome::Ended) => return self.end_early("stop", cap.as_ref(), loop_guard_armed, prompt_ids),
                Some(Outcome::Continued) => {
                    job = self.wire.jobs.last().unwrap().clone();
                    prompt_count = prompt_ids.len() + self.out().ids.len();
                    first_id = self.out().ids.len();
                    event = self.wait_event(&job, true)?;
                    continue;
                }
                None => {}
            }
            let was_thinking = self.out().continues_thought(token);
            let crucible_t = event.get("crucible_t").cloned().unwrap_or(Value::Null);
            self.with_output(|o, w, s| o.token(w, s, token, crucible_t))?;
            if request.top_logprobs != 0 {
                if let Some(lp) = event.get("logprobs") {
                    self.output.as_mut().unwrap().scores = Some(lp.clone());
                }
            }
            let now_thinking = self.out().thinking();
            if now_thinking && !was_thinking {
                // A thought opens, and NemoChonk can open more than one. Each has its own guard.
                loop_guard = loop_guard_armed.then(crate::thinking_loop::ThinkingLoopGuard::new);
            }
            if cap.is_some() && !now_thinking && !job.think_cap().is_null() {
                job.clear_think_cap();
            }
            if self.out().stopped() {
                return self.end_early("stop", cap.as_ref(), loop_guard_armed, prompt_ids);
            }
            // The model ended its turn. A close after its stop token would start a second answer.
            let mut closed_now = false;
            if let Some(c) = cap.as_ref().filter(|_| !is_stop && self.can_close_thought(request)) {
                let n = self.out().ids.len() as i64;
                // A thought that opens after the cap is above it at once.
                if now_thinking && n >= c.tokens {
                    closed_now = true;
                    let c = ThinkCap { tokens: n, by: c.by };
                    match self.close_thinking(request, prompt_ids, &c, options)? {
                        ControlFlow::Break(reason) => {
                            return self.end_early(reason, cap.as_ref(), loop_guard_armed, prompt_ids)
                        }
                        ControlFlow::Continue(prompt) => {
                            prompt_count = prompt.len();
                            job = self.wire.jobs.last().unwrap().clone();
                            first_id = self.out().ids.len();
                        }
                    }
                }
            }
            // Stage 2 safety net: active only while thinking is open; never intervenes outside thinking.
            if !closed_now && !is_stop && was_thinking && now_thinking && self.can_close_thought(request) {
                if let Some(trigger) = loop_guard.as_mut().and_then(|g| g.observe(token)) {
                    let n = self.out().ids.len() as i64;
                    let request_id = self.wire.request_id();
                    self.service.emit(&metrics::thinking_loop_guard_line(
                        &request_id,
                        n,
                        trigger.period,
                        trigger.repeats,
                        trigger.window_dup,
                    ));
                    if !job.think_cap().is_null() {
                        job.clear_think_cap();
                    }
                    let loop_cap = ThinkCap { tokens: n, by: "loop_guard" };
                    let mut close_opts = options.clone();
                    close_opts.insert("log_turn".into(), Value::Bool(false));
                    match self.close_thinking(request, prompt_ids, &loop_cap, &close_opts)? {
                        ControlFlow::Break(reason) => {
                            return self.end_early(reason, cap.as_ref(), loop_guard_armed, prompt_ids)
                        }
                        ControlFlow::Continue(prompt) => {
                            prompt_count = prompt.len();
                            job = self.wire.jobs.last().unwrap().clone();
                            first_id = self.out().ids.len();
                        }
                    }
                }
            }
            if !is_stop {
                if let Some(done) = self.end_tool_loop(&mut tool_guard, request, &job, token) {
                    event = done;
                    break;
                }
            }
            let first_wait = first_id != 0 && self.out().ids.len() == first_id;
            event = self.wait_event(&job, first_wait)?;
        }
        let mut end = self.with_output(|o, _, s| o.conclude(s, &event));
        if let Ok(first) = &end {
            if let Some((done, retried)) = self.retry_tool_call(request, prompt_ids, options, &event, first)? {
                (event, end) = (done, Ok(retried));
                first_id = self.out().ids.len();
            }
        }
        self.tracked.settle()?;
        self.log_turn(cap.as_ref(), loop_guard_armed, prompt_ids, &event);
        let end = end?;
        if first_id != 0 || self.out().looped {
            event = self.opened_count(event, prompt_ids);
        }
        self.with_output(|o, w, s| o.deliver(w, s, &event, end))
    }

    fn resume_bounded(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        job: &JobRef,
        first_id: usize,
        event: &Dict,
        options: &Dict,
    ) -> Res<Option<Vec<i64>>> {
        let n = self.out().ids.len() as i64;
        let room = request.max_tokens - n;
        let bounded = match job.bounded_at() {
            Value::Int(b) => Some(b),
            _ => None,
        };
        let Some(bounded) = bounded else { return Ok(None) };
        if first_id as i64 + bounded != n
            || room < 1
            || self.out().thinking()
            || event.get("finish_reason").and_then(Value::as_str) != Some("length")
        {
            return Ok(None);
        }
        let continuation = concat(prompt_ids, &self.out().ids);
        let mut opts = options.clone();
        opts.shift_remove("thinking_dry");
        constraint_start(request, prompt_ids, &mut opts);
        let next = self.service.backend.submit(
            &continuation,
            &continuation_request(request, room, prompt_ids, Some(false)),
            &opts,
        )?;
        self.push_job(next);
        Ok(Some(continuation))
    }

    /// End the reply before the engine does.
    fn end_early(&mut self, reason: &str, cap: Option<&ThinkCap>, log_here: bool, prompt_ids: &[i64]) -> Res<()> {
        self.tracked.settle()?;
        self.log_turn(cap, log_here, prompt_ids, &dict! {"finish_reason" => reason});
        let ev = self.opened_count(dict! {"finish_reason" => reason}, prompt_ids);
        self.with_output(|o, w, s| o.finish(w, s, &ev))
    }

    #[allow(clippy::too_many_arguments)]
    fn keep_end_of_turn(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        prompt_count: usize,
        job: &JobRef,
        token: i64,
        first_id: usize,
        options: &Dict,
        cap: Option<&ThinkCap>,
    ) -> Res<Option<Outcome>> {
        let service = self.service;
        if !service.opt.end_of_turn_guard || request.kind != "chat" {
            return Ok(None);
        }
        let has_text_ids = service.tokenizer.has("end_of_turn_text_ids");
        let where_ = if self.out().think.thinking {
            Some(KEPT_REASONING)
        } else if self.out().tools.is_some() && self.out().open_call()? {
            Some(KEPT_TOOL_CALL)
        } else {
            None
        };
        if where_ != Some(KEPT_TOOL_CALL) {
            let calls = self.output.as_mut().unwrap().calls_from_reasoning()?;
            if calls {
                return Ok(None);
            }
        }
        let Some(w) = where_ else { return Ok(None) };
        if !has_text_ids || self.out().end_of_turn_kept[w] >= END_OF_TURN_KEPT[w] {
            return Ok(None);
        }
        if self.out().end_of_turn_at == Some(self.out().ids.len()) {
            return Ok(None);
        }
        let Some(text) = service.tokenizer.end_of_turn_text_ids(token)? else { return Ok(None) };
        let n = self.out().ids.len() as i64;
        let room = request.max_tokens - n - text.len() as i64;
        let thinking = self.out().think.thinking;
        if room < 1 || (cap.is_some() && thinking && n + text.len() as i64 >= cap.unwrap().tokens) {
            return Ok(None);
        }
        let done = self.wait_event(job, false)?;
        if service.validate_event(&done, self.out().ids.len() + 1, prompt_count, request, first_id)?.is_some() {
            return Err(ApiError::status("The engine returned a token after an end-of-turn token.", 500).into());
        }
        for piece in &text {
            let piece = *piece;
            self.with_output(|o, wi, s| o.token(wi, s, piece, Value::Null))?;
        }
        let output = self.output.as_mut().unwrap();
        output.end_of_turn_kept[w] += 1;
        output.end_of_turn_at = Some(output.ids.len());
        let kept = output.end_of_turn_kept[w];
        let count = output.ids.len() as i64;
        let stopped = output.stopped();
        let thinking_now = output.think.thinking;
        let where_name = if w == KEPT_REASONING { "reasoning" } else { "tool_call" };
        let request_id = self.wire.request_id();
        service.emit(&metrics::end_of_turn_kept_line(&request_id, where_name, count, kept));
        if stopped {
            return Ok(Some(Outcome::Ended));
        }
        let follow = continuation_request(request, room, prompt_ids, Some(thinking_now));
        let left = match cap {
            Some(c) if thinking_now => c.tokens - count,
            _ => 0,
        };
        let mut opts = options.clone();
        if !thinking_now {
            opts.shift_remove("thinking_dry");
        }
        if left > 0 {
            opts.insert("think_cap".into(), Value::Int(left));
        }
        constraint_start(request, prompt_ids, &mut opts);
        let ids = concat(prompt_ids, &self.out().ids);
        let next = service.backend.submit(&ids, &follow, &opts)?;
        self.push_job(next);
        Ok(Some(Outcome::Continued))
    }

    fn opened_count(&self, mut event: Dict, prompt_ids: &[i64]) -> Dict {
        event.shift_remove("cached_tokens");
        if let Value::Dict(turn) = self.wire.first_turn() {
            if let Some(Value::Int(opened)) = turn.get("opened_cached") {
                if (0..=prompt_ids.len() as i64).contains(opened) {
                    event.insert("cached_tokens".into(), Value::Int(*opened));
                }
            }
        }
        event
    }

    fn log_turn(&self, cap: Option<&ThinkCap>, log_here: bool, prompt_ids: &[i64], event: &Dict) {
        if cap.is_none() && !log_here {
            return;
        }
        let service = self.service;
        // getattr(job, "turn", None) or metrics.new_turn(): an empty turn is falsy too.
        let (first, own_turn) = match self.wire.first_turn() {
            Value::Dict(d) if !d.is_empty() => (d, true),
            _ => (metrics::new_turn(), false),
        };
        let n = self.out().ids.len() as i64;
        let mut counts = dict! {"prompt_tokens" => prompt_ids.len(), "completion_tokens" => n,
        "finish_reason" => event.get("finish_reason").cloned().unwrap_or(Value::Null)};
        if self.closed_thoughts > 0 {
            counts.insert("forced_tokens".into(), Value::Int(self.forced_tokens as i64));
            // The turns of the first and the last job hold all token classes only when there is no job between them.
            let two_jobs = self.closed_thoughts == 1 && self.wire.jobs.len() == 2;
            counts.insert("classes_known".into(), Value::Bool(two_jobs));
        }
        let line = if let (1, Some(closed)) = (self.wire.jobs.len(), self.out().closed.as_ref()) {
            // The close took the last token, so no job follows it.
            counts.insert("think_closed_at".into(), Value::Int(closed.tokens));
            counts.insert("think_closed_by".into(), Value::str(closed.by));
            metrics::request_line(&first, &counts, None, None, None)
        } else if self.wire.jobs.len() == 1 {
            let done = if event.get("event").and_then(Value::as_str) == Some("done") { event } else { &counts };
            metrics::request_line(&first, done, None, None, None)
        } else if self.out().closed.is_none() {
            metrics::request_line(&first, &counts, None, None, None)
        } else {
            let cont = match self.wire.jobs.last().map(|j| j.turn()) {
                Some(Value::Dict(d)) if !d.is_empty() => d,
                _ => metrics::new_turn(),
            };
            let closed = self.out().closed.clone().or(cap.cloned());
            metrics::request_line(&first, &counts, closed.as_ref(), Some(&cont), Some(event))
        };
        let active = service.backend.health_load().active as i64;
        let decode = metrics::final_decode_or_progress(&line, &first, active);
        if let Some(decode) = decode {
            // emit_turn: owner["decode_final"] = True on the first job's turn (a new_turn stand-in is not kept).
            if let Some(job) = self.wire.jobs.first().filter(|_| own_turn) {
                job.set_turn("decode_final", Value::Bool(true));
            }
            service.emit(&decode);
        }
        service.emit(&line);
    }

    fn can_close_thought(&self, request: &Request) -> bool {
        !request.ignore_eos || self.closed_thoughts < MAX_CLOSED_THOUGHTS
    }

    fn close_thinking(
        &mut self,
        request: &Request,
        prompt_ids: &[i64],
        cap: &ThinkCap,
        options: &Dict,
    ) -> Res<ControlFlow<&'static str, Vec<i64>>> {
        let service = self.service;
        let first = self.wire.jobs.last().unwrap().clone();
        if self.closed_thoughts == MAX_CLOSED_THOUGHTS {
            // Another close would start another job for a model that only thinks. End as at max_tokens.
            first.cancel();
            return Ok(ControlFlow::Break("length"));
        }
        self.closed_thoughts += 1;
        let close = service.tokenizer.think_close_ids()?;
        let n = self.out().ids.len() as i64;
        let keep = (request.max_tokens - n).max(0) as usize;
        let end_id = match service.tokenizer.think_end_id() {
            Value::Int(id) => Some(id),
            _ => None,
        };
        let close = shortest_close(close, keep, end_id);
        for &token in close.iter().take(keep) {
            self.with_output(|o, w, s| o.token(w, s, token, Value::Null))?;
            self.forced_tokens += 1;
            // Text after the end marker can match a client stop before the last forced token.
            if self.out().stopped() {
                break;
            }
        }
        if close.len() <= keep {
            self.output.as_mut().unwrap().closed = Some(cap.clone());
        }
        let n = self.out().ids.len() as i64;
        let room = request.max_tokens - n;
        if first.turn().as_dict().is_some() {
            first.set_turn("closed_count", Value::Int(n));
        }
        if self.out().stopped() || room < 1 {
            first.cancel();
            return Ok(ControlFlow::Break(if self.out().stopped() { "stop" } else { "length" }));
        }
        let mut continuation = concat(prompt_ids, &self.out().ids);
        // A pro worker keeps the private cue in the held prefix but not in the visible thought.
        // Re-encoding that text would drop the cue and force a cold open instead of an append.
        if !self.pro_worker && self.out().closed.is_some() && service.tokenizer.has("closed_think_ids") {
            let out = self.out();
            if let Some(canonical) = service.tokenizer.closed_think_ids(&out.think.reasoning, &out.ids)? {
                let rendered = concat(prompt_ids, &canonical);
                if rendered.len() <= continuation.len() {
                    continuation = rendered;
                }
            }
        }
        let follow = continuation_request(request, room, prompt_ids, Some(false));
        let mut opts = options.clone();
        opts.shift_remove("thinking_dry");
        constraint_start(request, prompt_ids, &mut opts);
        let next = if service.backend.has_continue_job() {
            service.backend.continue_job(&first, &continuation, &follow, &opts)?
        } else {
            first.cancel();
            service.backend.submit(&continuation, &follow, &opts)?
        };
        self.push_job(next);
        Ok(ControlFlow::Continue(continuation))
    }
}

/// The close text may use half of the room. In a smaller room the end token alone lands the thought, so the reserve
/// goes to the answer.
fn shortest_close(mut close: Vec<i64>, room: usize, end_id: Option<i64>) -> Vec<i64> {
    if close.len() > 1 && close.len() * 2 > room {
        if let Some(pos) = end_id.and_then(|e| close.iter().rposition(|&id| id == e)) {
            return vec![close[pos]];
        }
        close.drain(..close.len() - 1);
    }
    close
}

fn sampling_defaults(service: &Service) -> Value {
    service.opt.defaults.sampling_info(service.default_thinking(), service.backend.model_info_vocab())
}

/// http.health_counts
pub fn health_counts(service: &Service) -> Dict {
    let load = service.backend.health_load();
    let mut counts = dict! {"active" => load.active, "queued" => load.queued};
    if let Value::Int(context) = service.backend.context() {
        if let Some(sessions) = load.sessions {
            counts.insert("sessions".into(), Value::Int(sessions));
        } else if !service.backend.engine_identity().is_some_and(|e| e.kv_pool_op) {
            return counts;
        }
        counts.insert("context".into(), Value::Int(context));
    }
    counts
}
