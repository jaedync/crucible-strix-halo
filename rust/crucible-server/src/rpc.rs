//! The test seam of the parity suite (server/tests/rust_parity): the Python tests keep their own fake backends,
//! tokenizers and handler objects, and this server calls them over a Unix socket.
//!
//! Two sockets: the control socket (the test process asks this server to make a Service, to answer one request, or
//! to listen on a port) and the RPC socket (this server calls the test's objects). Each line is one JSON object.
//! Only a binary started with --test-rpc opens either socket; the product server never does.
use crate::conn::{Conn, Headers};
use crate::error::{ApiError, Fail, Res};
use crate::handler::{Handler, Incoming};
use crate::listener::Server;
use crate::pyval::monotonic;
use crate::request::Request;
use crate::service::{Capture, KeyGate, Log, Service, ServiceOptions};
use crate::traits::{Backend, Job, JobRef, StreamState, Tokenizer};
use crate::wire::Wire;
use crate::{dict, Dict, Value};
use base64::Engine as _;
use crucible_chat::pyjson;
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::{Arc, Mutex, OnceLock};

static RPC_PATH: OnceLock<String> = OnceLock::new();

/// Requests that this binary handled (invoke calls and listener requests): the adapter reports it per test.
pub static SERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn count_request() {
    SERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static RPC: RefCell<Option<(BufReader<UnixStream>, UnixStream)>> = const { RefCell::new(None) };
}

// A parity frame can carry a full vision body as base64 plus its JSON envelope.
const MAX_FRAME_BYTES: usize = 2 * (crate::vision::VISION_BODY_MIB_MAX as usize) * (1 << 20);

fn read_frame(reader: &mut impl BufRead, limit: usize) -> std::io::Result<Vec<u8>> {
    let line = crate::conn::read_line(reader, limit)?;
    if !line.ends_with(b"\n") {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "incomplete or oversized RPC line"));
    }
    Ok(line)
}

/// One call into the test process. A lost RPC socket ends this server: the test process is gone.
pub fn call(op: Dict) -> Dict {
    let line = pyjson::dumps_with(&Value::Dict(op), &pyjson::DumpOptions::compact()).expect("finite values") + "\n";
    // A lone surrogate of the request goes as its surrogatepass bytes, and comes back so (crucible_chat::surrogates).
    let line = crucible_chat::surrogates::utf8_surrogatepass(&line);
    RPC.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let path = RPC_PATH.get().expect("the RPC socket path");
            let stream = UnixStream::connect(path).unwrap_or_else(|e| fatal(&format!("rpc connect: {e}")));
            let reader = BufReader::new(stream.try_clone().unwrap());
            *slot = Some((reader, stream));
        }
        let (reader, stream) = slot.as_mut().unwrap();
        if stream.write_all(&line).is_err() {
            fatal("rpc write");
        }
        let reply = read_frame(reader, MAX_FRAME_BYTES).unwrap_or_else(|e| fatal(&format!("rpc read: {e}")));
        let Some(reply) = crucible_chat::surrogates::from_utf8_surrogatepass(reply) else { fatal("rpc reply text") };
        match pyjson::loads(&reply) {
            Ok(Value::Dict(d)) => d,
            _ => fatal("rpc reply"),
        }
    })
}

fn fatal(text: &str) -> ! {
    eprintln!("crucible-server --test-rpc: {text}");
    std::process::exit(70);
}

/// A failure reply as the Python exception it was.
fn reply_fail(reply: &Dict) -> Fail {
    let err = reply.get("err").cloned().unwrap_or(Value::Null);
    if let Some(Value::Dict(api)) = err.get("api") {
        let s = |k: &str| api.get(k).and_then(Value::as_str).map(str::to_string);
        return Fail::Api(ApiError {
            message: s("message").unwrap_or_default(),
            param: s("param"),
            status: api.get("status").and_then(|v| crate::pyval::as_int(Some(v))).unwrap_or(400) as u16,
            code: s("code"),
            counts: api.get("counts").cloned().filter(|v| !v.is_null()),
            kind: s("kind"),
            headers: match api.get("headers") {
                Some(Value::List(h)) => h
                    .iter()
                    .filter_map(|p| {
                        let l = p.as_list()?;
                        Some((l.first()?.as_str()?.to_string(), l.get(1)?.as_str()?.to_string()))
                    })
                    .collect(),
                _ => vec![],
            },
        });
    }
    let kind = err.get("type").and_then(Value::as_str).unwrap_or("Exception").to_string();
    match kind.as_str() {
        "BrokenPipeError" | "ConnectionResetError" | "TimeoutError" => Fail::Gone(match kind.as_str() {
            "BrokenPipeError" => "BrokenPipeError",
            "ConnectionResetError" => "ConnectionResetError",
            _ => "TimeoutError",
        }),
        _ => {
            let at = err.get("at").and_then(Value::as_str).unwrap_or("").to_string();
            let handle = err.get("handle").and_then(|v| crate::pyval::as_int(Some(v))).unwrap_or(0);
            Fail::Unexpected { kind, at, handle }
        }
    }
}

fn ok(reply: Dict) -> Res<Value> {
    if reply.contains_key("err") {
        return Err(reply_fail(&reply));
    }
    Ok(reply.get("ok").cloned().unwrap_or(Value::Null))
}

/// A named helper of the adapter (server/tests/rust_parity/rpc.py HELPERS) on one object.
fn helper(name: &str, obj: i64, args: Vec<Value>) -> Res<Value> {
    ok(call(dict! {"op" => "helper", "name" => name, "obj" => obj, "args" => args}))
}

fn request_arg(r: &Request) -> Value {
    Value::Dict(dict! {"__request__" => r.to_value()})
}

fn obj_arg(h: i64) -> Value {
    Value::Dict(dict! {"__obj__" => h})
}

fn handle_of(v: &Value) -> Option<i64> {
    v.get("__obj__").and_then(|h| crate::pyval::as_int(Some(h)))
}

fn ids_of(v: &Value) -> Res<Vec<i64>> {
    match v {
        Value::List(l) => l
            .iter()
            .map(|x| match x {
                Value::Int(i) => Ok(*i),
                Value::Bool(b) => Ok(*b as i64),
                _ => Err(Fail::unexpected("TypeError", "rpc ids")),
            })
            .collect(),
        _ => Err(Fail::unexpected("TypeError", "rpc ids")),
    }
}

fn ints(ids: &[i64]) -> Value {
    crate::pyval::ints(ids)
}

pub struct RpcJob(pub i64);

impl Job for RpcJob {
    fn next_event(&self, timeout: f64) -> Res<Option<Value>> {
        let reply = call(dict! {"op" => "next_event", "obj" => self.0, "timeout" => timeout});
        if reply.contains_key("empty") {
            return Ok(None);
        }
        ok(reply).map(Some)
    }
    fn cancel(&self) {
        let _ = helper("cancel", self.0, vec![]);
    }
    fn turn(&self) -> Value {
        helper("turn", self.0, vec![]).unwrap_or(Value::Null)
    }
    fn set_turn(&self, key: &str, value: Value) {
        let _ = helper("set_turn", self.0, vec![Value::str(key), value]);
    }
    fn think_cap(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("think_cap")]).unwrap_or(Value::Null)
    }
    fn clear_think_cap(&self) {
        let _ = helper("setattr_none", self.0, vec![Value::str("think_cap")]);
    }
    fn bounded_at(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("bounded_at")]).unwrap_or(Value::Null)
    }
}

fn job_of(v: Value) -> Res<JobRef> {
    match handle_of(&v) {
        Some(h) => Ok(Arc::new(RpcJob(h))),
        None => Err(Fail::unexpected("AttributeError", "rpc submit returned no job")),
    }
}

pub struct RpcBackend(pub i64);

impl Backend for RpcBackend {
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        job_of(helper("submit", self.0, vec![ints(ids), request_arg(request), Value::Dict(options.clone())])?)
    }
    fn has_continue_job(&self) -> bool {
        matches!(helper("not_none", self.0, vec![Value::str("continue_job")]), Ok(Value::Bool(true)))
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let first = first_handle(first)?;
        job_of(helper(
            "continue_job",
            self.0,
            vec![obj_arg(first), ints(ids), request_arg(request), Value::Dict(options.clone())],
        )?)
    }
    fn context(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("context")]).unwrap_or(Value::Null)
    }
    fn session_counts(&self) -> Option<Value> {
        let reply =
            call(dict! {"op" => "helper", "name" => "session_counts", "obj" => self.0, "args" => Vec::<Value>::new()});
        if reply.contains_key("missing") {
            return None;
        }
        ok(reply).ok()
    }
    fn fatal(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("fatal")]).unwrap_or(Value::Null)
    }
    fn trace_since(&self, since: f64) -> Res<Value> {
        helper("trace_since", self.0, vec![Value::Float(since)])
    }
    fn ablate_request(&self) -> bool {
        matches!(helper("is_true", self.0, vec![Value::str("ablate_request")]), Ok(Value::Bool(true)))
    }
    fn loop_request(&self) -> bool {
        matches!(helper("is_true", self.0, vec![Value::str("loop_request")]), Ok(Value::Bool(true)))
    }
    fn loop_max_passes(&self) -> i64 {
        match helper("getattr_none", self.0, vec![Value::str("loop_max_passes")]) {
            Ok(Value::Int(i)) => i,
            _ => 0,
        }
    }
    fn loop_pass_banks(&self) -> i64 {
        match helper("getattr_none", self.0, vec![Value::str("loop_pass_banks")]) {
            Ok(Value::Int(i)) => i,
            _ => 0,
        }
    }
    fn loop_ctx(&self) -> i64 {
        match helper("getattr_none", self.0, vec![Value::str("loop_ctx")]) {
            Ok(Value::Int(i)) => i,
            _ => 0,
        }
    }
    fn constraint_ready(&self) -> bool {
        matches!(helper("is_true", self.0, vec![Value::str("constraint_ready")]), Ok(Value::Bool(true)))
    }
    fn output_sampling_ready(&self) -> bool {
        matches!(helper("is_true", self.0, vec![Value::str("output_sampling_ready")]), Ok(Value::Bool(true)))
    }
    fn model_vocab(&self) -> Res<i64> {
        match helper("model_vocab", self.0, vec![])? {
            Value::Int(i) => Ok(i),
            _ => Err(Fail::unexpected("TypeError", "rpc model_vocab")),
        }
    }
    fn model_info_vocab(&self) -> i64 {
        match helper("model_info_vocab", self.0, vec![]) {
            Ok(Value::Int(i)) => i,
            _ => crate::traits::LEGACY_VOCAB,
        }
    }
}

fn first_handle(job: &JobRef) -> Res<i64> {
    // Only RPC jobs reach an RPC backend.
    let any: &dyn Job = job.as_ref();
    let ptr = any as *const dyn Job as *const RpcJob;
    // SAFETY: an RPC backend only ever receives the RpcJob values that it made (job_of).
    Ok(unsafe { (*ptr).0 })
}

pub struct RpcTokenizer(pub i64);

impl Tokenizer for RpcTokenizer {
    fn has(&self, name: &str) -> bool {
        matches!(helper("has", self.0, vec![Value::str(name)]), Ok(Value::Bool(true)))
    }
    fn flag(&self, name: &str) -> bool {
        matches!(helper("is_true", self.0, vec![Value::str(name)]), Ok(Value::Bool(true)))
    }
    fn encode(&self, request: &Request) -> Res<Vec<i64>> {
        ids_of(&helper("encode", self.0, vec![request_arg(request)])?)
    }
    fn encode_images(&self, request: &Request) -> Res<(Vec<i64>, Vec<i64>)> {
        let v = helper("encode_images", self.0, vec![request_arg(request)])?;
        let l = v.as_list().ok_or_else(|| Fail::unexpected("TypeError", "rpc encode_images"))?;
        Ok((ids_of(&l[0])?, ids_of(&l[1])?))
    }
    fn render_chat(&self, request: &Request) -> Res<String> {
        match helper("render_chat", self.0, vec![request_arg(request)])? {
            Value::Str(s) => Ok(s),
            _ => Err(Fail::unexpected("TypeError", "rpc render_chat")),
        }
    }
    fn render_prompt(&self, request: &Request) -> Res<Option<crate::traits::RenderedPrompt>> {
        let v = helper("render_prompt", self.0, vec![request_arg(request)])?;
        let Some(l) = v.as_list() else { return Ok(None) };
        let text = l[0].as_str().unwrap_or("").to_string();
        let restore = match &l[1] {
            Value::Dict(d) => d.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect(),
            _ => vec![],
        };
        Ok(Some((text, restore)))
    }
    fn stream(&self) -> Res<StreamState> {
        helper("call0", self.0, vec![Value::str("stream")]).map(StreamState::Value)
    }
    fn step(&self, stream: &StreamState, token: i64) -> Res<String> {
        let Some(handle) = stream.as_value() else {
            return Err(Fail::unexpected("TypeError", "rpc step: expected RPC stream handle"));
        };
        match helper("step", self.0, vec![handle.clone(), Value::Int(token)])? {
            Value::Str(s) => Ok(s),
            _ => Err(Fail::unexpected("TypeError", "rpc step")),
        }
    }
    fn decode(&self, ids: &[i64]) -> Res<String> {
        match helper("decode", self.0, vec![ints(ids)])? {
            Value::Str(s) => Ok(s),
            _ => Err(Fail::unexpected("TypeError", "rpc decode")),
        }
    }
    fn think_close_ids(&self) -> Res<Vec<i64>> {
        ids_of(&helper("list_call", self.0, vec![Value::str("think_close_ids")])?)
    }
    fn closed_think_ids(&self, reasoning: &str, ids: &[i64]) -> Res<Option<Vec<i64>>> {
        match helper("closed_think_ids", self.0, vec![Value::str(reasoning), ints(ids)])? {
            Value::Null => Ok(None),
            v => Ok(Some(ids_of(&v)?)),
        }
    }
    fn think_end_id(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("think_end_id")]).unwrap_or(Value::Null)
    }
    fn tool_start_id(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("tool_start_id")]).unwrap_or(Value::Null)
    }
    fn tool_end_id(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("tool_end_id")]).unwrap_or(Value::Null)
    }
    fn tool_start_ids(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("tool_start_ids")]).unwrap_or(Value::Null)
    }
    fn tool_end_ids(&self) -> Value {
        helper("getattr_none", self.0, vec![Value::str("tool_end_ids")]).unwrap_or(Value::Null)
    }
    fn cache_prefix_tokens(&self, request: &Request, ids: &[i64]) -> Res<Value> {
        helper("cache_prefix_tokens", self.0, vec![request_arg(request), ints(ids)])
    }
    fn shared_prefix_tokens(&self, request: &Request, ids: &[i64]) -> Res<Value> {
        helper("shared_prefix_tokens", self.0, vec![request_arg(request), ints(ids)])
    }
    fn prefix_marks(&self, request: &Request, ids: &[i64], shared: &Value) -> Res<Value> {
        helper("prefix_marks", self.0, vec![request_arg(request), ints(ids), shared.clone()])
    }
    fn end_of_turn_text_ids(&self, token: i64) -> Res<Option<Vec<i64>>> {
        match helper("end_of_turn_text_ids", self.0, vec![Value::Int(token)])? {
            Value::Null => Ok(None),
            v => Ok(Some(ids_of(&v)?)),
        }
    }
    fn stop_ids(&self) -> Res<Vec<i64>> {
        ids_of(&helper("stop_ids", self.0, vec![])?)
    }
    fn next_prompt_ids(&self, request: &Request) -> Res<Vec<i64>> {
        ids_of(&helper("next_prompt_ids", self.0, vec![request_arg(request)])?)
    }
    fn remember_output(&self, ids: &[i64], message: &Value, _thinking_off_prefill: bool) -> Res<()> {
        helper("remember_output", self.0, vec![ints(ids), message.clone()]).map(|_| ())
    }
}

/// A tool_tail.Pending object of the test (it patched tool_tail.Pending before it built the Service).
pub struct RpcPending(pub i64);
pub struct RpcEntry(pub i64);

impl crate::tool_tail::PendingEntry for RpcEntry {
    fn set(&self) {
        let _ = helper("entry_set", self.0, vec![]);
    }
    fn is_set(&self) -> bool {
        matches!(helper("entry_is_set", self.0, vec![]), Ok(Value::Bool(true)))
    }
    fn wait(&self, seconds: f64) -> bool {
        matches!(helper("entry_wait", self.0, vec![Value::Float(seconds)]), Ok(Value::Bool(true)))
    }
    fn handle(&self) -> i64 {
        self.0
    }
}

fn entries(v: Value) -> Res<Vec<crate::tool_tail::Entry>> {
    let items = v.as_list().map(<[Value]>::to_vec).unwrap_or_default();
    items
        .iter()
        .map(|e| handle_of(e).map(|h| Arc::new(RpcEntry(h)) as crate::tool_tail::Entry))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| Fail::unexpected("TypeError", "rpc pending entries"))
}

impl crate::tool_tail::TailPending for RpcPending {
    fn add(&self, ids: &[i64]) -> Res<crate::tool_tail::Entry> {
        let v = helper("pending_add", self.0, vec![ints(ids)])?;
        let h = handle_of(&v).ok_or_else(|| Fail::unexpected("TypeError", "rpc pending add"))?;
        Ok(Arc::new(RpcEntry(h)))
    }
    fn finish(&self, entry: &crate::tool_tail::Entry) {
        let _ = helper("pending_finish", self.0, vec![obj_arg(entry.handle())]);
    }
    fn found(&self, prompt_ids: &[i64]) -> Res<Vec<crate::tool_tail::Entry>> {
        entries(helper("pending_running", self.0, vec![ints(prompt_ids)])?)
    }
}

pub struct RpcCapture(pub i64);

impl Capture for RpcCapture {
    fn record(&self, tools: bool, thinking: bool, prompt_ids: &[i64], output_ids: &[i64]) -> Res<()> {
        helper(
            "capture_record",
            self.0,
            vec![Value::Bool(tools), Value::Bool(thinking), ints(prompt_ids), ints(output_ids)],
        )
        .map(|_| ())
    }
    fn has_stats(&self) -> bool {
        matches!(helper("not_none", self.0, vec![Value::str("stats")]), Ok(Value::Bool(true)))
    }
    fn record_draft(&self, tools: bool, thinking: bool, events: &[Value]) -> Res<()> {
        helper("capture_draft", self.0, vec![Value::Bool(tools), Value::Bool(thinking), Value::List(events.to_vec())])
            .map(|_| ())
    }
}

pub struct RpcKeyGate(pub i64);

impl KeyGate for RpcKeyGate {
    fn check(&self, headers: &Headers) -> Result<(), ApiError> {
        let pairs: Vec<Value> =
            headers.items.iter().map(|(k, v)| Value::List(vec![Value::str(k), Value::str(v)])).collect();
        match helper("key_check", self.0, vec![Value::List(pairs)]) {
            Ok(_) => Ok(()),
            Err(Fail::Api(e)) => Err(e),
            Err(_) => Err(ApiError::status("The server could not check the key.", 500)),
        }
    }
}

/// The log of a service in the test process: metrics.emit and sys.stderr there.
pub struct RpcLog;

impl Log for RpcLog {
    fn emit(&self, line: &str) {
        call(dict! {"op" => "emit", "line" => line});
    }
    fn stderr(&self, text: &str) {
        call(dict! {"op" => "stderr", "text" => text});
    }
}

/// The handler object of an invoke() test: its send_* methods, wfile, rfile and connection.
pub struct RpcConn {
    pub conn: i64,
    pub address: Option<String>,
    pub port: u16,
}

impl RpcConn {
    fn op(&self, method: &str, args: Vec<Value>) -> Res<Value> {
        ok(call(dict! {"op" => "conn", "conn" => self.conn, "method" => method, "args" => args}))
    }
}

impl Conn for RpcConn {
    fn send_response(&mut self, code: u16) {
        let _ = self.op("send_response", vec![Value::Int(code as i64)]);
    }
    fn send_header(&mut self, name: &str, value: &str) {
        let _ = self.op("send_header", vec![Value::str(name), Value::str(value)]);
    }
    fn end_headers(&mut self) -> Res<()> {
        self.op("end_headers", vec![]).map(|_| ())
    }
    fn write(&mut self, data: &[u8]) -> Res<()> {
        let b64 = base64::engine::general_purpose::STANDARD.encode(data);
        self.op("write", vec![Value::Str(b64)]).map(|_| ())
    }
    fn client_gone(&mut self) -> bool {
        matches!(self.op("client_gone", vec![]), Ok(Value::Bool(true)))
    }
    fn read_body(&mut self, n: usize) -> Res<Vec<u8>> {
        match self.op("read", vec![Value::Int(n as i64)])? {
            Value::Str(s) => base64::engine::general_purpose::STANDARD
                .decode(s)
                .map_err(|_| Fail::unexpected("ValueError", "rpc read")),
            _ => Ok(vec![]),
        }
    }
    fn client_address(&self) -> Option<String> {
        self.address.clone()
    }
    fn log(&self, text: &str) {
        RpcLog.stderr(text);
    }
    fn local_port(&self) -> u16 {
        self.port
    }
    fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
        self
    }
}

/// The Service settings that a test gave Service(...).
fn options_of(d: &Dict) -> Result<ServiceOptions, String> {
    let mut o = ServiceOptions::default();
    for (k, v) in d {
        let int = || crate::pyval::as_int(Some(v)).ok_or(format!("{k}: an int"));
        let opt_int = || -> Result<Option<i64>, String> {
            if v.is_null() {
                Ok(None)
            } else {
                int().map(Some)
            }
        };
        let boolean = || match v {
            Value::Bool(b) => Ok(*b),
            _ => Err(format!("{k}: a bool")),
        };
        match k.as_str() {
            "model" => o.model = v.as_str().ok_or("model: a str")?.to_string(),
            "clamp_max_tokens" => o.clamp_max_tokens = v.truthy(),
            "default_thinking" => o.default_thinking = v.truthy(),
            "max_body_mib" => o.max_body_mib = int()?,
            "thinking_answer_room" => o.thinking_answer_room = opt_int()?,
            "max_thinking_tokens" => o.max_thinking_tokens = opt_int()?,
            "stream_tool_calls" => o.stream_tool_calls = v.truthy(),
            "max_requests_per_client" => o.max_requests_per_client = int()?,
            "vision" => {
                o.vision = if v.is_null() {
                    None
                } else {
                    crate::vision::VisionSettings::from_value(v)?;
                    Some(v.clone())
                }
            }
            "default_mtp_prefix" => o.default_mtp_prefix = int()?,
            "allowed_hosts" => {
                o.allowed_hosts = match v {
                    Value::Null => None,
                    Value::List(items) => Some(
                        items
                            .iter()
                            .map(|p| match p.as_list() {
                                Some([Value::Str(host)] | [Value::Str(host), Value::Null]) => Ok((host.clone(), None)),
                                Some([Value::Str(host), Value::Str(port)]) => Ok((host.clone(), Some(port.clone()))),
                                _ => Err("allowed_hosts: expected a host and optional port"),
                            })
                            .collect::<Result<_, _>>()?,
                    ),
                    _ => return Err("allowed_hosts".into()),
                }
            }
            "defaults" => o.defaults = defaults_of(v)?,
            "min_thinking_tokens" => o.min_thinking_tokens = int()?,
            "client_request_id_header" => o.client_request_id_header = v.as_str().ok_or("header")?.to_string(),
            "end_of_turn_guard" => o.end_of_turn_guard = v.truthy(),
            "thinking_loop_guard" => o.thinking_loop_guard = v.truthy(),
            "tool_loop_guard" => o.tool_loop_guard = v.truthy(),
            "tool_call_retry" => o.tool_call_retry = v.truthy(),
            "model_name" => o.model_name = v.as_str().unwrap_or("").to_string(),
            "model_aliases" => {
                o.model_aliases = match v {
                    Value::Null => vec![],
                    Value::List(items) => items.iter().filter_map(|i| i.as_str().map(str::to_string)).collect(),
                    _ => return Err("model_aliases: a list of str".into()),
                }
            }
            "rope_reserve" => o.rope_reserve = opt_int()?,
            "rope_word" => o.rope_word = v.as_str().map(str::to_string),
            "lenient_fields" => o.lenient_fields = boolean().or_else(|_| Ok::<bool, String>(v.truthy()))?,
            "extend_tool_tails" => o.extend_tool_tails = v.truthy(),
            other => return Err(format!("the Service option {other} is not mapped")),
        }
    }
    Ok(o)
}

fn defaults_of(v: &Value) -> Result<crate::api::ServerDefaults, String> {
    let Value::Dict(d) = v else { return Err("defaults: a dict".into()) };
    let f = |k: &str, dflt: f64| crate::pyval::as_f64(d.get(k)).unwrap_or(dflt);
    let i = |k: &str, dflt: i64| crate::pyval::as_int(d.get(k)).unwrap_or(dflt);
    Ok(crate::api::ServerDefaults {
        temperature: f("temperature", 0.0),
        top_k: i("top_k", 0),
        top_p: f("top_p", 1.0),
        min_p: f("min_p", 0.0),
        max_tokens: match d.get("max_tokens") {
            Some(Value::Str(s)) if s == "max" => crate::api::MaxDefault::All,
            _ => crate::api::MaxDefault::Count(i("max_tokens", 128)),
        },
        spec: i("spec", 7),
        max_spec: i("max_spec", 7),
        sampled_spec_cap: crate::pyval::as_int(d.get("sampled_spec_cap")),
        refuses_logprobs: matches!(d.get("refuses_logprobs"), Some(Value::Bool(true))),
        presence_penalty: f("presence_penalty", 0.0),
        frequency_penalty: f("frequency_penalty", 0.0),
        repetition_penalty: f("repetition_penalty", 1.0),
        greedy_penalties: match d.get("greedy_penalties") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let Some([p, f, r]) = value.as_list() else {
                    return Err("greedy_penalties requires three numbers".into());
                };
                let read = |v: &Value, min| crate::api::number(Some(v), "greedy_penalties", min, "2")
                    .map_err(|e| e.message);
                Some([read(p, "-2")?, read(f, "-2")?, read(r, "0.01")?])
            }
        },
        non_thinking: match d.get("non_thinking") {
            None | Some(Value::Null) => None,
            Some(nt) => Some(Box::new(defaults_of(nt)?)),
        },
        output_sampling_preset: d
            .get("output_sampling_preset")
            .and_then(Value::as_str)
            .unwrap_or("none")
            .to_string(),
    })
}

fn request_from(v: Option<&Value>) -> Result<Request, Dict> {
    match v.and_then(|v| v.get("__request__")) {
        Some(Value::Dict(d)) => Request::from_value(d).map_err(|e| dict! {"err" => e}),
        _ => Err(dict! {"err" => "a request"}),
    }
}

/// A Service method that a unit-level test calls on the service object (Service.fit, prompt_text, ...).
fn service_call(service: &Service, op: &Dict) -> Dict {
    let int = |k: &str| crate::pyval::as_int(op.get(k)).unwrap_or(0);
    let ids = |k: &str| op.get(k).map(ids_of).unwrap_or(Ok(vec![]));
    let result: Res<Value> = (|| match op.get("method").and_then(Value::as_str) {
        Some("fit") => {
            let request = match request_from(op.get("request")) {
                Ok(r) => r,
                Err(e) => return Ok(Value::Dict(dict! {"__err__" => Value::Dict(e)})),
            };
            Ok(request_arg(&service.fit(&request, int("prompt_count"))?))
        }
        Some("prompt_text") => match request_from(op.get("request")) {
            Ok(r) => Ok(Value::Str(service.prompt_text(&r)?)),
            Err(e) => Ok(Value::Dict(dict! {"__err__" => Value::Dict(e)})),
        },
        Some("validate_event") => {
            let request = match request_from(op.get("request")) {
                Ok(r) => r,
                Err(e) => return Ok(Value::Dict(dict! {"__err__" => Value::Dict(e)})),
            };
            let Some(Value::Dict(event)) = op.get("event") else {
                return Err(Fail::unexpected("AttributeError", "event.get"));
            };
            let token = service.validate_event(
                event,
                ids("ids")?.len(),
                int("prompt_count") as usize,
                &request,
                int("first_id") as usize,
            )?;
            Ok(token.map(Value::Int).unwrap_or(Value::Null))
        }
        Some("capture_turn") => {
            let flag = |k: &str| op.get(k).is_some_and(Value::truthy);
            service.capture_turn(flag("tools"), flag("thinking"), &ids("prompt_ids")?, &ids("output_ids")?);
            Ok(Value::Null)
        }
        Some("client_requests") => Ok(Value::List(
            service
                .client_requests()
                .into_iter()
                .map(|(k, v)| Value::List(vec![k.map(Value::Str).unwrap_or(Value::Null), Value::Int(v)]))
                .collect(),
        )),
        _ => Ok(Value::Dict(dict! {"__err__" => Value::Dict(dict! {"err" => "unknown service method"})})),
    })();
    match result {
        Ok(Value::Dict(d)) if d.contains_key("__err__") => match d.get("__err__") {
            Some(Value::Dict(e)) => e.clone(),
            _ => dict! {"err" => "service_call"},
        },
        Ok(v) => dict! {"ok" => v},
        Err(fail) => fail_reply(fail),
    }
}

/// A failure as the test process raises it again: an ApiError by value, a Python exception by its handle.
fn fail_reply(fail: Fail) -> Dict {
    match fail {
        Fail::Unexpected { kind, at, handle } => {
            dict! {"raise" => kind.as_str(), "at" => at.as_str(), "handle" => handle}
        }
        Fail::Api(e) => dict! {"raise" => "ApiError", "at" => e.message.as_str(), "handle" => 0i64,
        "status" => e.status as i64, "param" => e.param.map(Value::Str).unwrap_or(Value::Null)},
        Fail::Gone(kind) => dict! {"raise" => kind, "at" => "", "handle" => 0i64},
    }
}

struct State {
    services: HashMap<i64, Arc<Service>>,
    servers: HashMap<u16, (Arc<Server>, std::thread::JoinHandle<()>)>,
    next: i64,
}

/// The control loop of --test-rpc: one thread per control connection.
pub fn serve(rpc_path: &str, control_path: &str) -> ! {
    RPC_PATH.set(rpc_path.to_string()).expect("set once");
    let _ = std::fs::remove_file(control_path);
    // Both --test-rpc entry points call serve before starting threads. Restore the process mask
    // before dispatch, even if bind fails. A chmod after bind would leave a public socket briefly.
    // SAFETY: umask has no pointer arguments and the process is still single-threaded.
    let previous = unsafe { libc::umask(0o177) };
    let bound = UnixListener::bind(control_path);
    // SAFETY: restore the mask returned above before any other file creation.
    unsafe { libc::umask(previous) };
    let listener = bound.unwrap_or_else(|e| fatal(&format!("bind {control_path}: {e}")));
    let state = Arc::new(Mutex::new(State { services: HashMap::new(), servers: HashMap::new(), next: 1 }));
    // The test process watches for this line before it connects.
    println!("crucible-server test-rpc ready");
    let _ = std::io::stdout().flush();
    for stream in listener.incoming() {
        let Ok(stream) = stream else { continue };
        let state = state.clone();
        std::thread::spawn(move || control(stream, state));
    }
    std::process::exit(0)
}

fn peer_matches(stream: &UnixStream, uid: libc::uid_t) -> bool {
    let mut peer = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let size = std::mem::size_of_val(&peer) as libc::socklen_t;
    let mut len = size;
    // SAFETY: stream owns the descriptor. The output buffer matches the supplied size and type.
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::from_mut(&mut peer).cast(),
            &mut len,
        )
    };
    rc == 0 && len == size && peer.uid == uid
}

fn control(stream: UnixStream, state: Arc<Mutex<State>>) {
    // SAFETY: geteuid has no preconditions.
    if !peer_matches(&stream, unsafe { libc::geteuid() }) {
        return;
    }
    let Ok(input) = stream.try_clone() else { return };
    let mut reader = BufReader::new(input);
    let mut writer = stream;
    loop {
        let Ok(line) = read_frame(&mut reader, MAX_FRAME_BYTES) else { return };
        let Ok(line) = std::str::from_utf8(&line) else { return };
        let reply = match pyjson::loads(line) {
            // server/__main__.py main(): the collaborator calls go back over this connection (cli/rpc_startup.rs).
            Ok(Value::Dict(op)) if op.get("op").and_then(Value::as_str) == Some("main") => {
                crate::cli::rpc_startup::main(&op, &mut reader, &mut writer)
            }
            Ok(Value::Dict(op)) => control_op(&op, &state),
            _ => dict! {"err" => "bad control line"},
        };
        let text = pyjson::dumps_with(&Value::Dict(reply), &pyjson::DumpOptions::compact()).unwrap_or_default() + "\n";
        if writer.write_all(text.as_bytes()).is_err() {
            return;
        }
    }
}

fn control_op(op: &Dict, state: &Arc<Mutex<State>>) -> Dict {
    if let Some(Value::Dict(values)) = op.get("tunables") {
        if let Err(e) = crate::tunables::apply(values) {
            return dict! {"err" => e};
        }
    }
    let get_i = |k: &str| crate::pyval::as_int(op.get(k));
    match op.get("op").and_then(Value::as_str) {
        Some("service") => {
            let options = match op.get("options") {
                Some(Value::Dict(d)) => match options_of(d) {
                    Ok(o) => o,
                    Err(e) => return dict! {"err" => e},
                },
                _ => ServiceOptions::default(),
            };
            let Some(backend) = get_i("backend") else { return dict! {"err" => "backend"} };
            let Some(tokenizer) = get_i("tokenizer") else { return dict! {"err" => "tokenizer"} };
            let api_key: Option<Arc<dyn KeyGate>> =
                get_i("api_key").map(|h| Arc::new(RpcKeyGate(h)) as Arc<dyn KeyGate>);
            let capture: Option<Arc<dyn Capture>> =
                get_i("capture").map(|h| Arc::new(RpcCapture(h)) as Arc<dyn Capture>);
            let mut service = Service::new(
                Arc::new(RpcBackend(backend)),
                Arc::new(RpcTokenizer(tokenizer)),
                options,
                api_key,
                capture,
                Arc::new(RpcLog),
            );
            if let Some(h) = get_i("tail_pending") {
                service.tail_extensions = Arc::new(RpcPending(h));
            }
            let mut s = state.lock().unwrap();
            let sid = s.next;
            s.next += 1;
            s.services.insert(sid, Arc::new(service));
            dict! {"ok" => sid}
        }
        Some("request") => {
            let Some(service) = get_i("sid").and_then(|sid| state.lock().unwrap().services.get(&sid).cloned()) else {
                return dict! {"err" => "no such service"};
            };
            let headers = match op.get("headers") {
                Some(Value::List(items)) => Some(Headers::new(
                    items
                        .iter()
                        .filter_map(|p| {
                            let l = p.as_list()?;
                            Some((l.first()?.as_str()?.to_string(), l.get(1)?.as_str()?.to_string()))
                        })
                        .collect(),
                )),
                _ => None,
            };
            let conn = RpcConn {
                conn: get_i("conn").unwrap_or(0),
                address: op.get("client").and_then(Value::as_str).map(str::to_string),
                port: get_i("port").unwrap_or(8790) as u16,
            };
            let wire = Wire {
                conn: Box::new(conn),
                response_started: false,
                close_connection: true,
                last_write: monotonic(),
                jobs: vec![],
                client_request_id: None,
                log: service.log.clone(),
                canary: true,
            };
            let incoming = Incoming {
                command: op.get("method").and_then(Value::as_str).unwrap_or("POST").to_string(),
                path: op.get("path").and_then(Value::as_str).unwrap_or("/").to_string(),
                headers,
            };
            let mut handler = Handler::new(&service, wire, incoming);
            count_request();
            let result = handler.dispatch_raising();
            let close = handler.wire.close_connection;
            match result {
                Ok(()) => dict! {"ok" => true, "close" => close},
                Err(fail) => fail_reply(fail),
            }
        }
        Some("served") => dict! {"ok" => SERVED.load(std::sync::atomic::Ordering::Relaxed) as i64},
        Some("access_line") => {
            let s = |k: &str| op.get(k).and_then(Value::as_str);
            let text = |k: &str| op.get(k).map(crate::api::py_str).unwrap_or_else(|| "-".into());
            let line = crate::conn::access_line(
                s("command"),
                s("path"),
                s("version"),
                s("address").unwrap_or(""),
                &text("code"),
                &text("size"),
            );
            dict! {"ok" => line}
        }
        Some("service_call") => {
            let Some(service) = get_i("sid").and_then(|sid| state.lock().unwrap().services.get(&sid).cloned()) else {
                return dict! {"err" => "no such service"};
            };
            service_call(&service, op)
        }
        Some("set_option") => {
            let Some(service) = get_i("sid").and_then(|sid| state.lock().unwrap().services.get(&sid).cloned()) else {
                return dict! {"err" => "no such service"};
            };
            // Only the options that Python reads at each request can change on a running service.
            match (op.get("name").and_then(Value::as_str), op.get("value")) {
                (Some("default_thinking"), Some(value)) => {
                    service.set_default_thinking(value.truthy());
                    dict! {"ok" => Value::Null}
                }
                (name, _) => dict! {"err" => format!("set_option {}", name.unwrap_or("?"))},
            }
        }
        Some("next_event") => {
            let Some(job) = get_i("job") else { return dict! {"err" => "job"} };
            let timeout = crate::pyval::as_f64(op.get("timeout")).unwrap_or(crate::tunables::get().next_event_seconds);
            match crate::handler::next_event(&RpcJob(job), timeout, None, &crate::handler::Progress::NONE) {
                Ok(event) => dict! {"ok" => Value::Dict(event)},
                Err(fail) => fail_reply(fail),
            }
        }
        Some("listen") => {
            let Some(service) = get_i("sid").and_then(|sid| state.lock().unwrap().services.get(&sid).cloned()) else {
                return dict! {"err" => "no such service"};
            };
            let host = op.get("host").and_then(Value::as_str).unwrap_or("127.0.0.1").to_string();
            let port = get_i("port").unwrap_or(0) as u16;
            let listener = match std::net::TcpListener::bind((host.as_str(), port)) {
                Ok(l) => l,
                Err(e) => return dict! {"err" => e.to_string()},
            };
            let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
            let server = Server::new(service);
            let serving = server.clone();
            let thread = std::thread::spawn(move || serving.serve(listener));
            state.lock().unwrap().servers.insert(port, (server, thread));
            dict! {"ok" => port as i64}
        }
        Some("unlisten") => {
            let port = get_i("port").unwrap_or(0) as u16;
            let entry = state.lock().unwrap().servers.remove(&port);
            if let Some((server, thread)) = entry {
                server.stop.store(true, std::sync::atomic::Ordering::SeqCst);
                // server_close: the listening socket is closed when this returns (a test binds the port next).
                if thread.join().is_err() {
                    return dict! {"err" => "the listener thread panicked"};
                }
            }
            dict! {"ok" => true}
        }
        Some("drop") => {
            if let Some(sid) = get_i("sid") {
                state.lock().unwrap().services.remove(&sid);
            }
            dict! {"ok" => true}
        }
        _ => dict! {"err" => "unknown op"},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::io::Read;

    #[test]
    fn rpc_preserves_greedy_penalties_in_both_profiles() {
        let v = pyjson::loads(r#"{"presence_penalty":1.5,"greedy_penalties":[0,0.2,1],
            "non_thinking":{"greedy_penalties":[0.5,0,1.1]}}"#).unwrap();
        let defaults = defaults_of(&v).unwrap();
        assert_eq!(defaults.penalties(0.05), [0.0, 0.2, 1.0]);
        assert_eq!(defaults.for_mode(false).penalties(0.0), [0.5, 0.0, 1.1]);
        for invalid in ["1", "[]", "[0,0,0]", "[1,true,1]", "[0,0,1,2]"] {
            assert!(defaults_of(&Value::Dict(dict! {"greedy_penalties" => pyjson::loads(invalid).unwrap()})).is_err());
        }
    }

    proptest! {
        #[test]
        fn rpc_json_frames_survive_fragmentation(value in ".{0,48}", capacity in 1usize..32) {
            let obj = Value::Dict(dict! {"ok" => format!("{value}\n\r{value}")});
            let line = pyjson::dumps_compact(&obj).unwrap() + "\n";
            let input = format!("{line}{{}}\n");
            let mut reader = BufReader::with_capacity(capacity, input.as_bytes());
            let frame = read_frame(&mut reader, line.len()).unwrap();
            let decoded = pyjson::loads(std::str::from_utf8(&frame).unwrap()).unwrap();
            prop_assert_eq!(decoded.get("ok").and_then(Value::as_str), obj.get("ok").and_then(Value::as_str));
            prop_assert_eq!(read_frame(&mut reader, 3).unwrap(), b"{}\n");
        }

        #[test]
        fn rpc_limit_includes_the_line_terminator(size in 0usize..512, room in 1usize..520) {
            let line = format!("\"{}\"\n", "a".repeat(size));
            let mut input = line.as_bytes();
            let result = read_frame(&mut input, room);
            prop_assert_eq!(result.is_ok(), line.len() <= room);
            prop_assert_eq!(input.len(), line.len().saturating_sub(room));
        }
    }

    #[test]
    fn empty_host_entry_is_an_option_error() {
        let options = dict! {"allowed_hosts" => Value::List(vec![Value::List(vec![])])};
        assert!(options_of(&options).is_err());
    }

    #[test]
    fn rpc_options_keep_optional_host_ports() {
        let options = pyjson::loads(r#"{"allowed_hosts":[["a"],["b",null],["c","8000"]]}"#).unwrap();
        let parsed = options_of(options.as_dict().unwrap()).unwrap();
        assert_eq!(
            parsed.allowed_hosts,
            Some(vec![("a".into(), None), ("b".into(), None), ("c".into(), Some("8000".into()))])
        );
    }

    #[test]
    fn io_hardening_control_verifies_peer_uid_on_the_socket() {
        let (_client, server) = UnixStream::pair().unwrap();
        // SAFETY: geteuid has no preconditions.
        let uid = unsafe { libc::geteuid() };
        assert!(peer_matches(&server, uid));
        assert!(!peer_matches(&server, uid.wrapping_add(1)));
    }

    #[test]
    fn control_dispatches_only_complete_lines() {
        let (mut client, server) = UnixStream::pair().unwrap();
        client.write_all(b"{\"op\":\"served\"}\n{\"op\":\"served\"}").unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        let state = State { services: HashMap::new(), servers: HashMap::new(), next: 1 };
        control(server, Arc::new(Mutex::new(state)));
        let mut replies = String::new();
        client.read_to_string(&mut replies).unwrap();
        assert_eq!(replies.lines().count(), 1);
    }
}
