//! server/messages_api.py: POST /v1/messages (Anthropic Messages API) on the chat path.
//!
//! The request maps to a chat request body (server/anthropic.py for messages, system, tools, tool_choice and thinking;
//! this module for the generation fields), so validate_request, the prompt and the tokens are those of
//! /v1/chat/completions. The reply maps back: reasoning_content -> a thinking block, content -> a text block, tool
//! calls -> tool_use blocks, finish reasons -> stop reasons, usage -> Anthropic usage. A stream is the Anthropic event
//! sequence: message_start, ping, content_block_start, content_block_delta, content_block_stop, message_delta,
//! message_stop.
use crate::anthropic;
use crate::dict;
use crate::error::{ApiError, Fail, Res};
use crate::pyval::{as_int, uuid4_hex};
use crate::request::Request;
use crate::wire::{Adapter, OutView, Part, Sink, Wire};
use crucible_chat::{pyjson, Dict, Value};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

pub const PATH: &str = "/v1/messages";
/// The field that maps to response_format (server/anthropic.py output_format).
pub const FORMAT_FIELD: &str = anthropic::FORMAT_FIELD;
pub const RENDER_STRICT: bool = anthropic::RENDER_STRICT;
/// GENERATION: the generation fields that this module maps. seed is a Crucible extension (Anthropic has none) for
/// repeatable sampling.
pub const GENERATION: [&str; 10] = [
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "stream",
    "seed",
    "crucible_ablate",
    "crucible_loop",
    "crucible_loop_passes",
];
/// HINTS: client hints with no effect on the reply: account, routing and speed hints of the hosted API, and prompt
/// caching (Crucible caches by itself).
pub const HINTS: [&str; 7] =
    ["metadata", "service_tier", "cache_control", "inference_geo", "speed", "user_profile_id", "workspace_id"];
/// CONVERTED (FIELDS = GENERATION | HINTS | CONVERTED).
pub const CONVERTED: [&str; 7] = anthropic::CONVERTED;
pub const BLOCKS: [&str; 6] = ["text", "image", "tool_use", "tool_result", "thinking", "redacted_thinking"];
/// BLOCK_LIST: errors never repeat the client's value.
pub const BLOCK_LIST: &str = "text, image, tool_use, tool_result, thinking, and redacted_thinking";
pub const MAX_STOP_SEQUENCES: usize = 64;

type R<T> = Result<T, ApiError>;

/// key in FIELDS
pub fn is_field(key: &str) -> bool {
    GENERATION.contains(&key)
        || HINTS.contains(&key)
        || CONVERTED.contains(&key)
        || crate::api::sampling::adapter_field(key)
}

/// STOP_REASONS.get(reason, "end_turn")
fn stop_reason(reason: &Value) -> &'static str {
    match reason.as_str() {
        Some("length") => "max_tokens",
        Some("tool_calls") => "tool_use",
        _ => "end_turn",
    }
}

/// ERROR_TYPES.get(status)
fn error_type(status: u16) -> Option<&'static str> {
    match status {
        401 => Some("authentication_error"),
        403 => Some("permission_error"),
        404 => Some("not_found_error"),
        413 => Some("request_too_large"),
        429 => Some("rate_limit_error"),
        503 => Some("overloaded_error"),
        _ => None,
    }
}

/// refuse_blocks(messages): a content block type that the chat path cannot take is refused here with its place in
/// the request and the supported types, never the client's value.
pub fn refuse_blocks(messages: Option<&Value>) -> R<()> {
    let Some(Value::List(messages)) = messages else { return Ok(()) };
    for (i, message) in messages.iter().enumerate() {
        let Some(Value::List(content)) = message.get("content") else { continue };
        for (j, block) in content.iter().enumerate() {
            // a list or an object as the type is a 400, not a 500
            let known = matches!(block.get("type"), Some(Value::Str(kind)) if BLOCKS.contains(&kind.as_str()));
            if !known {
                return Err(ApiError::param(
                    format!("messages[{i}].content[{j}].type must be one of {BLOCK_LIST}."),
                    "messages",
                ));
            }
        }
    }
    Ok(())
}

/// chat_body(body): the chat request body for one Anthropic Messages generation body. validate_request checks the
/// result.
pub fn chat_body(body: &Value) -> R<Value> {
    let Value::Dict(api) = body else {
        return Err(ApiError::new("The request must be a JSON object."));
    };
    if let Some(first) = anthropic::unknown_fields(api, is_field).first() {
        return Err(ApiError::param(format!("{first} is not supported by /v1/messages."), first));
    }
    let Some(max_tokens) = api.get("max_tokens").filter(|value| !value.is_null()) else {
        return Err(ApiError::param("max_tokens is required.", "max_tokens"));
    };
    refuse_blocks(api.get("messages"))?;
    let converted: Dict =
        api.iter().filter(|(k, _)| anthropic::is_field(k)).map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut result = anthropic::chat_dict(&converted)?;
    result.insert("max_tokens".into(), max_tokens.clone());
    crate::api::sampling::copy_controls(api, &mut result)?;
    for name in ["crucible_ablate", "crucible_loop", "crucible_loop_passes"] {
        if let Some(value) = api.get(name).filter(|v| !v.is_null()) {
            result.insert(name.into(), value.clone());
        }
    }
    if let Some(stops) = api.get("stop_sequences").filter(|v| !v.is_null()) {
        anthropic::validate_stop_sequences(stops)?;
        result.insert("stop".into(), stops.clone());
    }
    if let Some(stream) = api.get("stream").filter(|v| !v.is_null()) {
        result.insert("stream".into(), stream.clone());
        if matches!(stream, Value::Bool(true)) {
            // the counts of message_delta
            result.insert("stream_options".into(), Value::Dict(dict! {"include_usage" => true}));
        }
    }
    Ok(Value::Dict(result))
}

/// error_body(error)
pub fn error_body(error: &ApiError) -> Value {
    let kind = match error.kind.as_deref().filter(|k| !k.is_empty()).or_else(|| error_type(error.status)) {
        Some(kind) => kind,
        None if error.status < 500 => "invalid_request_error",
        None => "api_error",
    };
    Value::Dict(dict! {"type" => "error", "error" => dict! {"type" => kind, "message" => error.message.as_str()}})
}

/// stream_error(handler, error)
pub fn stream_error(wire: &mut Wire, error: &ApiError) -> Res<()> {
    wire.event("error", &error_body(error))
}

/// usage(chat_usage): Anthropic usage. input_tokens leaves out the cached prompt tokens (cache_read_input_tokens).
pub fn usage(chat_usage: &Value) -> Value {
    let prompt = as_int(chat_usage.get("prompt_tokens")).unwrap_or(0);
    let cached = match chat_usage.get("prompt_tokens_details") {
        Some(details) if details.truthy() => as_int(details.get("cached_tokens")).unwrap_or(0),
        _ => 0,
    };
    let output = as_int(chat_usage.get("completion_tokens")).unwrap_or(0);
    let mut counts = usage_counts(prompt, cached, output);
    crate::response::copy_fallback(chat_usage, &mut counts);
    counts
}

fn usage_counts(prompt: i64, cached: i64, output: i64) -> Value {
    let cached = if (0..=prompt).contains(&cached) { cached } else { 0 };
    Value::Dict(dict! {"input_tokens" => prompt - cached, "output_tokens" => output,
    "cache_read_input_tokens" => cached, "cache_creation_input_tokens" => 0i64})
}

/// stop_fields(reason, output): (stop_reason, stop_sequence).
fn stop_fields(reason: &Value, out: &OutView) -> (&'static str, Value) {
    match &out.matched {
        Some(matched) if reason.as_str() == Some("stop") => ("stop_sequence", Value::Str(matched.clone())),
        _ => (stop_reason(reason), Value::Null),
    }
}

/// output_sink.call_input(arguments): a chat tool call's arguments (JSON text of an object) as an object.
pub fn call_input(arguments: &Value) -> Value {
    match arguments.as_str().map(pyjson::loads) {
        Some(Ok(value @ Value::Dict(_))) => value,
        _ => Value::Dict(Dict::new()),
    }
}

/// The kind of a content block that MessagesSink has open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlockKind {
    Thinking,
    Text,
    ToolUse,
}

/// MessagesSink(Sink)
pub struct MessagesSink {
    model: String,
    id: String,
    /// The blocks so far.
    count: i64,
    /// (kind, index) of the open block.
    open: Option<(BlockKind, i64)>,
    /// The chat call index -> its block index.
    calls: HashMap<i64, i64>,
    omit_thinking: bool,
    buffered_tools: HashSet<String>,
    /// A standalone sink also accepts partial chat deltas without a tool parser.
    parser_buffers_input: bool,
    pending_input: Option<String>,
    started: bool,
    reason: Value,
    counts: Value,
}

impl MessagesSink {
    pub fn new(model: &str) -> MessagesSink {
        MessagesSink {
            model: model.to_string(),
            id: format!("msg_{}", uuid4_hex()),
            count: 0,
            open: None,
            calls: HashMap::new(),
            omit_thinking: false,
            buffered_tools: HashSet::new(),
            parser_buffers_input: false,
            pending_input: None,
            started: false,
            reason: Value::Null,
            counts: Value::Dict(Dict::new()),
        }
    }

    // Chat stores reasoning and text separately. The sites are byte offsets in the original, unredacted strings.
    fn leading_blocks(&self, message: &Value, out: &OutView) -> (Vec<Value>, usize) {
        let mut blocks = vec![];
        let Some(thought) = message.get("reasoning_content").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
            return (blocks, 0);
        };
        let thinking = |part: &str| {
            let shown = if self.omit_thinking { "" } else { part };
            Value::Dict(dict! {"type" => "thinking", "thinking" => shown, "signature" => ""})
        };
        let text = message.get("content").and_then(Value::as_str).unwrap_or("");
        let (mut text_at, mut thought_at) = (0, 0);
        for &(next_text, next_thought) in &out.reasoning_sites {
            if thought_at < next_thought {
                blocks.push(thinking(&thought[thought_at..next_thought]));
            }
            blocks.push(Value::Dict(dict! {"type" => "text", "text" => &text[text_at..next_text]}));
            (text_at, thought_at) = (next_text, next_thought);
        }
        if thought_at < thought.len() {
            blocks.push(thinking(&thought[thought_at..]));
        }
        (blocks, text_at)
    }

    fn start(&mut self, wire: &mut Wire, out: &OutView) -> Res<()> {
        if self.started {
            return Ok(());
        }
        self.started = true;
        // Clients that only read message_start need the same split as the final cumulative usage.
        let turn = wire.first_turn();
        let cached = match turn.get("opened_cached") {
            Some(Value::Int(n)) => *n,
            _ => 0,
        };
        let message = dict! {"id" => self.id.as_str(), "type" => "message", "role" => "assistant",
        "model" => self.model.as_str(), "content" => Vec::<Value>::new(), "stop_reason" => Value::Null,
        "stop_sequence" => Value::Null, "usage" => usage_counts(out.prompt_count, cached, 0)};
        wire.event("message_start", &Value::Dict(dict! {"type" => "message_start", "message" => message}))?;
        wire.event("ping", &Value::Dict(dict! {"type" => "ping"}))
    }

    fn open_block(&mut self, wire: &mut Wire, kind: BlockKind, block: Dict) -> Res<i64> {
        self.close_block(wire)?;
        let index = self.count;
        self.open = Some((kind, index));
        self.count += 1;
        let event = dict! {"type" => "content_block_start", "index" => index, "content_block" => block};
        wire.event("content_block_start", &Value::Dict(event))?;
        Ok(index)
    }

    fn close_block(&mut self, wire: &mut Wire) -> Res<()> {
        if let Some((kind, index)) = self.open.take() {
            if kind == BlockKind::Thinking {
                // Local reasoning is unsigned. Match the empty signature in the non-streaming reply.
                self.delta(wire, index, dict! {"type" => "signature_delta", "signature" => ""})?;
            }
            if let Some(arguments) = self.pending_input.take().filter(|s| !s.is_empty()) {
                self.delta(wire, index, dict! {"type" => "input_json_delta", "partial_json" => arguments})?;
            }
            wire.event("content_block_stop", &Value::Dict(dict! {"type" => "content_block_stop", "index" => index}))?;
        }
        Ok(())
    }

    fn delta(&self, wire: &mut Wire, index: i64, delta: Dict) -> Res<()> {
        let event = dict! {"type" => "content_block_delta", "index" => index, "delta" => delta};
        wire.event("content_block_delta", &Value::Dict(event))
    }

    fn block(&mut self, wire: &mut Wire, kind: BlockKind, block: Dict) -> Res<i64> {
        match self.open {
            Some((open, index)) if open == kind => Ok(index),
            _ => self.open_block(wire, kind, block),
        }
    }
}

impl Sink for MessagesSink {
    fn delegate_input_buffering(&mut self) -> Option<&HashSet<String>> {
        self.parser_buffers_input = true;
        (!self.buffered_tools.is_empty()).then_some(&self.buffered_tools)
    }

    fn chunk(&mut self, wire: &mut Wire, body: &Dict, out: &OutView) -> Res<()> {
        self.start(wire, out)?;
        let choice = match body.get("choices") {
            Some(Value::List(choices)) if !choices.is_empty() => &choices[0],
            Some(choices) if choices.truthy() => {
                return Err(Fail::unexpected("TypeError", "messages_api.py:MessagesSink.chunk"));
            }
            _ => {
                if let Some(counts) = body.get("usage").filter(|v| v.truthy()) {
                    self.counts = counts.clone();
                }
                return Ok(());
            }
        };
        let empty = Value::Dict(Dict::new());
        let delta = choice.get("delta").filter(|v| v.truthy()).unwrap_or(&empty);
        if let Some(reasoning) = delta.get("reasoning_content").filter(|v| v.truthy()) {
            let first = !matches!(self.open, Some((BlockKind::Thinking, _)));
            let index = self.block(
                wire,
                BlockKind::Thinking,
                dict! {"type" => "thinking", "thinking" => "",
                "signature" => ""},
            )?;
            if !self.omit_thinking || first {
                let text = if self.omit_thinking { Value::str("") } else { reasoning.clone() };
                self.delta(wire, index, dict! {"type" => "thinking_delta", "thinking" => text})?;
            }
        }
        if let Some(content) = delta.get("content").filter(|v| v.truthy()) {
            let index = self.block(wire, BlockKind::Text, dict! {"type" => "text", "text" => ""})?;
            self.delta(wire, index, dict! {"type" => "text_delta", "text" => content.clone()})?;
        }
        let calls = match delta.get("tool_calls") {
            Some(Value::List(calls)) => calls.as_slice(),
            _ => &[],
        };
        for call in calls {
            let Some(call_index) = as_int(call.get("index")) else {
                return Err(Fail::unexpected("KeyError", "messages_api.py:MessagesSink.chunk"));
            };
            let function = call.get("function").filter(|v| v.truthy()).unwrap_or(&empty);
            if let Some(id) = call.get("id") {
                let name = function.get("name").cloned().unwrap_or(Value::Null);
                let buffered =
                    !self.parser_buffers_input && name.as_str().is_some_and(|n| self.buffered_tools.contains(n));
                let block = dict! {"type" => "tool_use", "id" => id.clone(), "name" => name, "input" => Dict::new(),
                "caller" => dict! {"type" => "direct"}};
                let index = self.open_block(wire, BlockKind::ToolUse, block)?;
                self.pending_input = buffered.then(String::new);
                self.calls.insert(call_index, index);
            }
            if let Some(arguments) = function.get("arguments").filter(|v| v.truthy()) {
                if let Some(&index) = self.calls.get(&call_index) {
                    if self.open != Some((BlockKind::ToolUse, index)) {
                        return Err(
                            ApiError::status("The server received arguments for a closed tool call.", 500).into()
                        );
                    }
                    if let Some(input) = &mut self.pending_input {
                        input.push_str(
                            arguments.as_str().ok_or_else(|| Fail::unexpected("TypeError", "tool arguments"))?,
                        );
                    } else {
                        self.delta(
                            wire,
                            index,
                            dict! {"type" => "input_json_delta", "partial_json" => arguments.clone()},
                        )?;
                    }
                }
            }
        }
        if let Some(reason) = choice.get("finish_reason").filter(|v| v.truthy()) {
            self.reason = reason.clone();
        }
        Ok(())
    }

    fn done(&mut self, wire: &mut Wire, out: &OutView) -> Res<()> {
        self.start(wire, out)?;
        self.close_block(wire)?;
        let (reason, matched) = stop_fields(&self.reason, out);
        let event = dict! {"type" => "message_delta", "delta" => dict! {"stop_reason" => reason,
        "stop_sequence" => matched}, "usage" => usage(&self.counts)};
        wire.event("message_delta", &Value::Dict(event))?;
        wire.event("message_stop", &Value::Dict(dict! {"type" => "message_stop"}))
    }

    fn reply(&mut self, body: &Value, out: &OutView) -> Value {
        let null = Value::Null;
        let choice = body.get("choices").and_then(Value::as_list).and_then(|l| l.first()).unwrap_or(&null);
        let message = choice.get("message").unwrap_or(&null);
        let (mut content, from) = self.leading_blocks(message, out);
        for part in out.parts_from(message, from) {
            content.push(Value::Dict(match part {
                Part::Text(text) => dict! {"type" => "text", "text" => text},
                Part::Call(call) => {
                    let function = call.get("function").unwrap_or(&null);
                    dict! {"type" => "tool_use",
                    "id" => call.get("id").cloned().unwrap_or(Value::Null),
                    "name" => function.get("name").cloned().unwrap_or(Value::Null),
                    "input" => call_input(function.get("arguments").unwrap_or(&null)),
                    "caller" => dict! {"type" => "direct"}}
                }
            }));
        }
        let (reason, matched) = stop_fields(choice.get("finish_reason").unwrap_or(&null), out);
        let chat_usage = body.get("usage").unwrap_or(&null);
        Value::Dict(dict! {"id" => self.id.as_str(), "type" => "message", "role" => "assistant",
        "model" => self.model.as_str(), "content" => content, "stop_reason" => reason, "stop_sequence" => matched,
        "usage" => usage(chat_usage)})
    }
}

/// The messages_api module as the handler's adapter (http.ADAPTERS[PATH]).
struct Messages;

impl Adapter for Messages {
    fn format_field(&self) -> &'static str {
        FORMAT_FIELD
    }
    fn render_strict(&self) -> bool {
        RENDER_STRICT
    }
    fn chat_body(&self, body: &Value) -> Result<Value, ApiError> {
        chat_body(body)
    }
    fn prompt_request(&self, mut request: Request, api_body: &Value) -> Result<Request, ApiError> {
        request.cache_breakpoints =
            anthropic::try_extract_cache_breakpoints_with_messages(api_body, &request.messages)?;
        Ok(request)
    }
    /// output(handler, service, request, prompt_ids): the sink of the request's CompletionResponse.
    fn sink(&self, request: &Request, api_body: &Value) -> Box<dyn Sink> {
        let mut sink = MessagesSink::new(&request.model);
        sink.omit_thinking =
            api_body.get("thinking").and_then(|t| t.get("display")).and_then(Value::as_str) == Some("omitted");
        if let Some(Value::List(tools)) = api_body.get("tools") {
            for tool in tools {
                if matches!(tool.get("eager_input_streaming"), Some(Value::Bool(false))) {
                    if let Some(name) = tool.get("name").and_then(Value::as_str) {
                        sink.buffered_tools.insert(name.to_owned());
                    }
                }
            }
        }
        Box::new(sink)
    }
    fn error_body(&self, error: &ApiError) -> Value {
        error_body(error)
    }
    fn max_stop_sequences(&self) -> usize {
        MAX_STOP_SEQUENCES
    }
    fn stream_error(&self, wire: &mut Wire, error: &ApiError) -> Res<()> {
        stream_error(wire, error)
    }
}

pub fn adapter() -> Arc<dyn Adapter> {
    Arc::new(Messages)
}

#[cfg(test)]
mod tests {
    //! The scenarios of server/tests/test_messages_api.py and test_anthropic_sdk.py on the converter, the error body
    //! and the sink (the reply shapes and the SSE event bytes).
    use super::*;
    use crate::conn::Conn;
    use crate::service::Log;
    use crucible_chat::value::py_eq;
    use std::sync::Mutex;

    fn j(text: &str) -> Value {
        pyjson::loads(text).expect("test JSON")
    }

    fn base(extra: &str) -> Value {
        j(&format!(
            r#"{{"model": "crucible", "max_tokens": 16, "messages": [{{"role": "user", "content": "hello"}}]{extra}}}"#
        ))
    }

    fn refused(body: &Value) -> ApiError {
        chat_body(body).expect_err("an ApiError")
    }

    #[derive(Clone, Default)]
    struct Written(Arc<Mutex<Vec<u8>>>);

    impl Conn for Written {
        fn send_response(&mut self, _code: u16) {}
        fn send_header(&mut self, _name: &str, _value: &str) {}
        fn end_headers(&mut self) -> Res<()> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> Res<()> {
            self.0.lock().expect("lock").extend_from_slice(data);
            Ok(())
        }
        fn client_gone(&mut self) -> bool {
            false
        }
        fn read_body(&mut self, _n: usize) -> Res<Vec<u8>> {
            Ok(vec![])
        }
        fn client_address(&self) -> Option<String> {
            None
        }
        fn log(&self, _text: &str) {}
        fn local_port(&self) -> u16 {
            0
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            self
        }
    }

    struct NoLog;

    impl Log for NoLog {
        fn emit(&self, _line: &str) {}
        fn stderr(&self, _text: &str) {}
    }

    fn wire() -> (Wire, Written) {
        let written = Written::default();
        let wire = Wire {
            conn: Box::new(written.clone()),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: Arc::new(NoLog),
            canary: false,
        };
        (wire, written)
    }

    fn text(written: &Written) -> String {
        String::from_utf8(written.0.lock().expect("lock").clone()).expect("UTF-8")
    }

    /// The (event name, data) pairs of a stream (test_messages_api.events).
    fn events(written: &Written) -> Vec<(String, Value)> {
        text(written)
            .split("\n\n")
            .filter(|part| !part.is_empty())
            .map(|part| {
                let (name, data) = part.split_once('\n').expect("two lines");
                (name.trim_start_matches("event: ").to_string(), j(data.trim_start_matches("data: ")))
            })
            .collect()
    }

    fn view(prompt_count: i64, matched: Option<&str>) -> OutView {
        OutView { prompt_count, matched: matched.map(str::to_string), ..Default::default() }
    }

    fn chunk(text: &str) -> Dict {
        j(text).as_dict().expect("a dict").clone()
    }

    #[test]
    fn fields_reach_the_chat_body() {
        let body = chat_body(&base(
            r#", "temperature": 0.5, "top_p": 0.9, "top_k": 20, "stop_sequences": ["xyz"], "seed": 7, "max_tokens": 7"#,
        ))
        .expect("a chat body");
        assert_eq!(
            pyjson::dumps(&body),
            r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}], "model": "crucible", "max_tokens": 7, "temperature": 0.5, "top_p": 0.9, "top_k": 20, "seed": 7, "stop": ["xyz"]}"#
        );
    }

    #[test]
    fn max_tokens_is_required() {
        let null = refused(&j(r#"{"messages":[{"role":"user","content":"x"}],"max_tokens":null}"#));
        assert_eq!(null.param.as_deref(), Some("max_tokens"));
        let error = refused(&j(r#"{"messages": [{"role": "user", "content": "x"}]}"#));
        assert_eq!((error.message.as_str(), error.param.as_deref()), ("max_tokens is required.", Some("max_tokens")));
        assert_eq!(
            pyjson::dumps(&error_body(&error)),
            r#"{"type": "error", "error": {"type": "invalid_request_error", "message": "max_tokens is required."}}"#
        );
    }

    #[test]
    fn stream_and_thinking_budget_fields() {
        let body = chat_body(&base(r#", "stream": true, "thinking": {"type": "enabled", "budget_tokens": 2048}"#))
            .expect("body");
        assert!(py_eq(body.get("stream_options").expect("stream_options"), &j(r#"{"include_usage": true}"#)));
        assert!(matches!(body.get("max_thinking_tokens"), Some(Value::Int(2048))));
        assert!(matches!(body.get("enable_thinking"), Some(Value::Bool(true))));
        let body = chat_body(&base(r#", "stream": false, "thinking": {"type": "disabled"}"#)).expect("body");
        assert!(body.get("stream_options").is_none() && body.get("max_thinking_tokens").is_none());
        assert!(matches!(body.get("stream"), Some(Value::Bool(false))));
    }

    #[test]
    fn unknown_fields_are_refused_by_name_and_hints_are_accepted() {
        for field in ["container", "mcp_servers", "frequency", "diagnostics"] {
            let error = refused(&base(&format!(r#", "{field}": {{}}"#)));
            assert_eq!(error.message, format!("{field} is not supported by /v1/messages."));
            assert_eq!(error.param.as_deref(), Some(field));
        }
        let hints = r#", "metadata": {"user_id": "u"}, "service_tier": "auto", "cache_control": {"type": "ephemeral"}, "inference_geo": "us", "speed": "standard", "user_profile_id": "p", "workspace_id": "w""#;
        let body = chat_body(&base(hints)).expect("hints are accepted");
        assert!(body.get("metadata").is_none() && body.get("speed").is_none());
        let error = chat_body(&j("[]")).expect_err("not an object");
        assert_eq!((error.message.as_str(), error.param.as_deref()), ("The request must be a JSON object.", None));
    }

    #[test]
    fn stop_sequences_take_at_most_64() {
        let stops = |count: usize| {
            let list: Vec<String> = (0..count).map(|i| format!("\"s{i}\"")).collect();
            base(&format!(r#", "stop_sequences": [{}]"#, list.join(",")))
        };
        let error = refused(&stops(65));
        assert_eq!(error.message, "stop_sequences takes at most 64 strings.");
        assert_eq!(chat_body(&stops(64)).unwrap().get("stop").and_then(Value::as_list).map(<[Value]>::len), Some(64));
    }

    #[test]
    fn unsupported_blocks_are_refused_by_place_without_the_value() {
        for block in [
            r#"{"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "x"}}"#,
            r#"{"type": "search_result", "source": "s", "title": "t", "content": []}"#,
            r#"{"type": []}"#,
            r#"{"type": {}}"#,
            r#"{"type": 1}"#,
            r#"{"type": "canary_request_content"}"#,
        ] {
            let body = j(&format!(
                r#"{{"model": "crucible", "max_tokens": 16, "messages": [{{"role": "user", "content": "Q"}}, {{"role": "assistant", "content": [{block}]}}]}}"#
            ));
            let error = refused(&body);
            assert_eq!(error.message, format!("messages[1].content[0].type must be one of {BLOCK_LIST}."));
            assert_eq!(error.param.as_deref(), Some("messages"));
        }
        let image = base("");
        let mut image = image.as_dict().expect("dict").clone();
        image.insert(
            "messages".into(),
            j(r#"[{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]"#),
        );
        assert!(chat_body(&Value::Dict(image)).is_ok(), "an image goes on to the chat path");
    }

    #[test]
    fn error_types_follow_the_status() {
        for (status, kind) in [
            (400, "invalid_request_error"),
            (401, "authentication_error"),
            (403, "permission_error"),
            (404, "not_found_error"),
            (413, "request_too_large"),
            (429, "rate_limit_error"),
            (500, "api_error"),
            (503, "overloaded_error"),
            (422, "invalid_request_error"),
        ] {
            let body = error_body(&ApiError::status("m", status));
            assert_eq!(body.get("error").and_then(|e| e.get("type")).and_then(Value::as_str), Some(kind), "{status}");
        }
        let auth = ApiError { kind: Some("authentication_error".into()), ..ApiError::status("No key.", 400) };
        assert_eq!(
            pyjson::dumps(&error_body(&auth)),
            r#"{"type": "error", "error": {"type": "authentication_error", "message": "No key."}}"#
        );
    }

    #[test]
    fn usage_leaves_out_the_cached_tokens() {
        let counts =
            j(r#"{"prompt_tokens": 5, "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 2}}"#);
        assert_eq!(
            pyjson::dumps(&usage(&counts)),
            r#"{"input_tokens": 3, "output_tokens": 3, "cache_read_input_tokens": 2, "cache_creation_input_tokens": 0}"#
        );
        assert_eq!(
            pyjson::dumps(&usage(&j("{}"))),
            r#"{"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}"#
        );
    }

    #[test]
    fn call_input_is_an_object_or_empty() {
        assert!(py_eq(&call_input(&Value::str(r#"{"a": 17}"#)), &j(r#"{"a": 17}"#)));
        assert!(py_eq(&call_input(&Value::str("[1]")), &j("{}")));
        assert!(py_eq(&call_input(&Value::str("{")), &j("{}")));
        assert!(py_eq(&call_input(&Value::Null), &j("{}")));
    }

    #[test]
    fn a_text_reply_maps_to_one_text_block() {
        let mut sink = MessagesSink::new("crucible");
        let body =
            j(r#"{"choices": [{"message": {"role": "assistant", "content": "Hello there"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 3}}"#);
        let reply = sink.reply(&body, &view(1, None));
        let id = reply.get("id").and_then(Value::as_str).expect("an id").to_string();
        assert!(id.starts_with("msg_") && id.len() == 36);
        assert_eq!(
            pyjson::dumps(&reply),
            format!(
                r#"{{"id": "{id}", "type": "message", "role": "assistant", "model": "crucible", "content": [{{"type": "text", "text": "Hello there"}}], "stop_reason": "end_turn", "stop_sequence": null, "usage": {{"input_tokens": 1, "output_tokens": 3, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}}}"#
            )
        );
    }

    #[test]
    fn reply_reasons_thinking_and_tool_use() {
        let mut sink = MessagesSink::new("crucible");
        let body = j(r#"{"choices": [{"message": {"content": "one "}, "finish_reason": "stop"}], "usage": {}}"#);
        let reply = sink.reply(&body, &view(1, Some("STOP")));
        assert_eq!(reply.get("stop_reason").and_then(Value::as_str), Some("stop_sequence"));
        assert_eq!(reply.get("stop_sequence").and_then(Value::as_str), Some("STOP"));
        let body = j(r#"{"choices": [{"message": {"content": "ab"}, "finish_reason": "length"}], "usage": {}}"#);
        let reply = sink.reply(&body, &view(1, None));
        assert_eq!(reply.get("stop_reason").and_then(Value::as_str), Some("max_tokens"));
        let body = j(r#"{"choices": [{"message": {"content": "", "reasoning_content": "I add.",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 17, \"b\": 25}"}}]},
            "finish_reason": "tool_calls"}], "usage": {}}"#);
        let reply = sink.reply(&body, &view(1, None));
        let expected = j(r#"[{"type": "thinking", "thinking": "I add.", "signature": ""},
            {"type": "tool_use", "id": "call_1", "name": "add", "input": {"a": 17, "b": 25}, "caller": {"type": "direct"}}]"#);
        assert!(py_eq(reply.get("content").expect("content"), &expected));
        assert_eq!(reply.get("stop_reason").and_then(Value::as_str), Some("tool_use"));
    }

    #[test]
    fn thinking_display_controls_both_replies_and_closes_with_a_signature() {
        let req = Request::new("chat", "m", 16, 0);
        for (mode, visible) in [("summarized", "plan"), ("omitted", "")] {
            let raw = base(&format!(r#", "thinking": {{"type":"adaptive","display":"{mode}"}}"#));
            for converted in [chat_body(&raw), anthropic::chat_body(&raw)] {
                assert!(matches!(converted.unwrap().get("enable_thinking"), Some(Value::Bool(true))));
            }
            let mut sink = adapter().sink(&req, &raw);
            let out = view(2, None);
            let reply =
                sink.reply(&j(r#"{"choices":[{"message":{"reasoning_content":"plan","content":"ok"}}]}"#), &out);
            let blocks = reply.get("content").unwrap().as_list().unwrap();
            assert_eq!(blocks[0].get("thinking").and_then(Value::as_str), Some(visible));
            assert_eq!(blocks[1].get("text").and_then(Value::as_str), Some("ok"));
            let (mut wire, written) = wire();
            for part in [r#"{"reasoning_content":"pl"}"#, r#"{"reasoning_content":"an"}"#, r#"{"content":"ok"}"#] {
                sink.chunk(&mut wire, &chunk(&format!(r#"{{"choices":[{{"delta":{part}}}]}}"#)), &out).unwrap();
            }
            sink.done(&mut wire, &out).unwrap();
            let ev = events(&written);
            let deltas: Vec<_> = ev
                .iter()
                .filter(|(_, d)| as_int(d.get("index")) == Some(0))
                .filter_map(|(_, d)| d.get("delta"))
                .collect();
            let text: Vec<_> = deltas.iter().filter_map(|d| d.get("thinking").and_then(Value::as_str)).collect();
            assert_eq!(text.concat(), visible);
            assert_eq!(text.len(), if visible.is_empty() { 1 } else { 2 });
            assert!(py_eq(deltas.last().unwrap(), &j(r#"{"type":"signature_delta","signature":""}"#)));
        }
        assert!(
            chat_body(&base(r#", "thinking":{"type":"enabled","budget_tokens":1024,"display":"summarized"}"#)).is_ok()
        );
        for choice in [r#"{"type":"disabled","display":"omitted"}"#, r#"{"type":"adaptive","display":"bad"}"#] {
            assert_eq!(refused(&base(&format!(r#", "thinking":{choice}"#))).param.as_deref(), Some("thinking"));
        }
    }

    #[test]
    fn eager_input_streaming_is_per_tool_and_never_enters_the_prompt() {
        let raw = base(
            r#", "tools":[{"name":"one","eager_input_streaming":false},{"name":"two","eager_input_streaming":true}]"#,
        );
        let plain = base(r#", "tools":[{"name":"one"},{"name":"two"}]"#);
        for convert in [chat_body, anthropic::chat_body] {
            assert!(py_eq(&convert(&raw).unwrap(), &convert(&plain).unwrap()));
        }
        let bad = base(r#", "tools":[{"name":"one","eager_input_streaming":1}]"#);
        assert_eq!(refused(&bad).param.as_deref(), Some("tools"));
        let (mut wire, written) = wire();
        let mut sink = adapter().sink(&Request::new("chat", "m", 16, 0), &raw);
        let out = view(2, None);
        for (index, name) in ["one", "two"].into_iter().enumerate() {
            for args in ["{", "}"] {
                let mut function = dict! {"arguments" => args};
                let mut call = dict! {"index" => index};
                if args == "{" {
                    function.insert("name".into(), Value::str(name));
                    call.insert("id".into(), Value::str(name));
                }
                call.insert("function".into(), Value::Dict(function));
                let delta = dict! {"tool_calls" => vec![Value::Dict(call)]};
                let body = dict! {"choices" => vec![Value::Dict(dict! {"delta" => delta})]};
                sink.chunk(&mut wire, &body, &out).unwrap();
                if index == 0 && args == "{" {
                    assert!(!text(&written).contains("input_json_delta"));
                }
            }
        }
        sink.done(&mut wire, &out).unwrap();
        let ev = events(&written);
        let fragments: Vec<_> = ev.iter().filter_map(|(_, d)| d.get("delta")?.get("partial_json")?.as_str()).collect();
        assert_eq!(fragments, ["{}", "{", "}"]);
    }

    #[test]
    fn counts_accept_generation_hints_without_changing_the_prompt() {
        let raw = base(
            r#", "service_tier":"auto", "speed":"standard", "inference_geo":"us",
                         "workspace_id":"local", "user_profile_id":"local", "cache_control":{"type":"ephemeral"}"#,
        );
        assert!(py_eq(&anthropic::chat_body(&raw).unwrap(), &anthropic::chat_body(&base("")).unwrap()));
        // ANTHROPIC-06: generation fields like seed are validated and forwarded without changing messages.
        let seeded = base(r#", "seed":5"#);
        let converted = anthropic::chat_body(&seeded).unwrap();
        assert!(py_eq(converted.get("messages").unwrap(), anthropic::chat_body(&base("")).unwrap().get("messages").unwrap()));
        assert!(matches!(converted.get("seed"), Some(Value::Int(5))));
    }

    #[test]
    fn stop_sequences_must_be_a_list_of_strings() {
        for stops in [r#""END""#, "{}", "[1]", r#"[""]"#] {
            let error = refused(&base(&format!(r#", "stop_sequences":{stops}"#)));
            assert_eq!(error.param.as_deref(), Some("stop_sequences"));
            assert!(error.message.contains("stop_sequences"));
        }
    }

    #[test]
    fn stream_start_uses_the_first_jobs_cache_split() {
        use crate::sched::job::SchedJob;
        for cached in [0, 2, 5] {
            let (mut wire, written) = wire();
            for opened in [cached, 8] {
                let job = SchedJob::new(Dict::new());
                job.turn_set("opened_cached", Value::Int(opened));
                wire.jobs.push(job);
            }
            let mut sink = MessagesSink::new("m");
            let out = view(5, None);
            sink.chunk(&mut wire, &chunk(r#"{"choices":[{"delta":{"role":"assistant"}}]}"#), &out).unwrap();
            let counts = dict! {"prompt_tokens" => 5, "completion_tokens" => 2,
            "prompt_tokens_details" => dict! {"cached_tokens" => cached}};
            sink.chunk(&mut wire, &dict! {"choices" => Vec::<Value>::new(), "usage" => counts}, &out).unwrap();
            sink.done(&mut wire, &out).unwrap();
            let ev = events(&written);
            let first = ev[0].1.get("message").unwrap().get("usage").unwrap();
            let last = ev[ev.len() - 2].1.get("usage").unwrap();
            for u in [first, last] {
                assert_eq!(as_int(u.get("input_tokens")), Some(5 - cached));
                assert_eq!(as_int(u.get("cache_read_input_tokens")), Some(cached));
                assert_eq!(as_int(u.get("cache_creation_input_tokens")), Some(0));
            }
        }
    }

    #[test]
    fn stream_text_event_sequence() {
        let (mut wire, written) = wire();
        let mut sink = MessagesSink::new("crucible");
        let out = view(1, None);
        sink.chunk(
            &mut wire,
            &chunk(
                r#"{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}"#,
            ),
            &out,
        )
        .expect("chunk");
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": null}]}"#),
            &out,
        )
        .expect("chunk");
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": null}]}"#),
            &out,
        )
        .expect("chunk");
        sink.chunk(&mut wire, &chunk(r#"{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}"#), &out)
            .expect("chunk");
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 3}}"#),
            &out,
        )
        .expect("chunk");
        sink.done(&mut wire, &out).expect("done");
        let id = sink.id.clone();
        let expected = format!(
            "event: message_start\ndata: {{\"type\": \"message_start\", \"message\": {{\"id\": \"{id}\", \"type\": \"message\", \"role\": \"assistant\", \"model\": \"crucible\", \"content\": [], \"stop_reason\": null, \"stop_sequence\": null, \"usage\": {{\"input_tokens\": 1, \"output_tokens\": 0, \"cache_read_input_tokens\": 0, \"cache_creation_input_tokens\": 0}}}}}}\n\n\
event: ping\ndata: {{\"type\": \"ping\"}}\n\n\
event: content_block_start\ndata: {{\"type\": \"content_block_start\", \"index\": 0, \"content_block\": {{\"type\": \"text\", \"text\": \"\"}}}}\n\n\
event: content_block_delta\ndata: {{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {{\"type\": \"text_delta\", \"text\": \"Hel\"}}}}\n\n\
event: content_block_delta\ndata: {{\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {{\"type\": \"text_delta\", \"text\": \"lo\"}}}}\n\n\
event: content_block_stop\ndata: {{\"type\": \"content_block_stop\", \"index\": 0}}\n\n\
event: message_delta\ndata: {{\"type\": \"message_delta\", \"delta\": {{\"stop_reason\": \"end_turn\", \"stop_sequence\": null}}, \"usage\": {{\"input_tokens\": 1, \"output_tokens\": 3, \"cache_read_input_tokens\": 0, \"cache_creation_input_tokens\": 0}}}}\n\n\
event: message_stop\ndata: {{\"type\": \"message_stop\"}}\n\n"
        );
        assert_eq!(text(&written), expected);
    }

    #[test]
    fn stream_thinking_then_text_then_tool() {
        let (mut wire, written) = wire();
        let mut sink = MessagesSink::new("crucible");
        let out = view(1, None);
        for c in [
            r#"{"choices": [{"delta": {"reasoning_content": "Plan."}}]}"#,
            r#"{"choices": [{"delta": {"content": "Calling."}}]}"#,
            r#"{"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "add", "arguments": ""}}]}}]}"#,
            r#"{"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\": 17, "}}]}}]}"#,
            r#"{"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"b\": 25}"}}]}}]}"#,
            r#"{"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(c), &out).expect("chunk");
        }
        sink.done(&mut wire, &out).expect("done");
        let events = events(&written);
        let starts: Vec<&Value> = events
            .iter()
            .filter(|(n, _)| n == "content_block_start")
            .map(|(_, d)| d.get("content_block").expect("block"))
            .collect();
        let kinds: Vec<&str> = starts.iter().filter_map(|b| b.get("type").and_then(Value::as_str)).collect();
        assert_eq!(kinds, ["thinking", "text", "tool_use"]);
        let first_stop = events.iter().position(|(kind, _)| kind == "content_block_stop").unwrap();
        let (kind, signature) = &events[first_stop - 1];
        assert_eq!(kind, "content_block_delta");
        assert_eq!(as_int(signature.get("index")), Some(0));
        assert!(py_eq(signature.get("delta").unwrap(), &j(r#"{"type":"signature_delta","signature":""}"#)));
        assert!(py_eq(
            starts[2],
            &j(r#"{"type": "tool_use", "id": "call_1", "name": "add", "input": {}, "caller": {"type": "direct"}}"#)
        ));
        let partial: String = events
            .iter()
            .filter_map(|(_, d)| d.get("delta").and_then(|x| x.get("partial_json")).and_then(Value::as_str))
            .collect();
        assert!(py_eq(&j(&partial), &j(r#"{"a": 17, "b": 25}"#)));
        let stops: Vec<i64> = events
            .iter()
            .filter(|(n, _)| n == "content_block_stop")
            .filter_map(|(_, d)| as_int(d.get("index")))
            .collect();
        assert_eq!(stops, [0, 1, 2]);
        let last = &events[events.len() - 2].1;
        assert_eq!(last.get("delta").and_then(|d| d.get("stop_reason")).and_then(Value::as_str), Some("tool_use"));
    }

    #[test]
    fn a_stream_with_no_chunks_still_starts_and_ends() {
        let (mut wire, written) = wire();
        let mut sink = MessagesSink::new("m");
        sink.done(&mut wire, &view(4, Some("END"))).expect("done");
        let names: Vec<String> = events(&written).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["message_start", "ping", "message_delta", "message_stop"]);
    }

    #[test]
    fn a_stream_error_is_an_anthropic_error_event() {
        let (mut wire, written) = wire();
        stream_error(&mut wire, &ApiError::status("The engine request failed.", 503)).expect("event");
        assert_eq!(
            text(&written),
            "event: error\ndata: {\"type\": \"error\", \"error\": {\"type\": \"overloaded_error\", \"message\": \"The engine request failed.\"}}\n\n"
        );
    }

    #[test]
    fn the_adapter_names_the_path_and_format_field() {
        let adapter = adapter();
        assert_eq!(PATH, crate::handler::MESSAGES_PATH);
        assert_eq!(adapter.format_field(), "output_config.format");
        assert!(!adapter.render_strict());
    }

    #[test]
    fn prompt_request_populates_cache_breakpoints_without_polluting_chat_body() {
        let body = j(r#"{
            "model": "m",
            "max_tokens": 16,
            "system": [
                {"type": "text", "text": "Static rules. ", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Dynamic tail."}
            ],
            "messages": [{"role": "user", "content": "hi"}]
        }"#);
        let converted = chat_body(&body).expect("chat_body");
        let serialized = pyjson::dumps(&converted);
        assert!(!serialized.contains("cache_control"));
        assert!(!serialized.contains("cache_breakpoints"));
        let req = adapter().prompt_request(Request::new("chat", "m", 16, 0), &body).expect("prompt_request");
        assert_eq!(
            req.cache_breakpoints,
            vec![crate::request::CacheBreakpoint::MessagePart {
                msg_idx: 0,
                part_idx: 0,
                text_byte_end: Some("Static rules. ".len()),
            }]
        );
    }

    #[test]
    fn prompt_request_aligns_reordered_multimodal_tool_result_breakpoints() {
        // M1: when vision.reorder_tool_results == true (Qwen4/GLM), parallel multimodal tool_results
        // arriving out of assistant tool_calls order are reordered by tool_requests::chat_messages.
        // Breakpoint indices must follow tool_call_id into the normalized request.messages.
        let tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
        let body = j(&format!(
            r#"{{
                "model": "m",
                "max_tokens": 16,
                "messages": [
                    {{"role": "user", "content": "inspect both"}},
                    {{"role": "assistant", "content": [
                        {{"type": "tool_use", "id": "call_a", "name": "view", "input": {{}}}},
                        {{"type": "tool_use", "id": "call_b", "name": "view", "input": {{}}}}
                    ]}},
                    {{"role": "user", "content": [
                        {{"type": "tool_result", "tool_use_id": "call_b", "content": [
                            {{"type": "text", "text": "B caption", "cache_control": {{"type": "ephemeral"}}}},
                            {{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{tiny_png_b64}"}}}}
                        ], "cache_control": {{"type": "ephemeral"}}}},
                        {{"type": "tool_result", "tool_use_id": "call_a", "content": [
                            {{"type": "text", "text": "A caption", "cache_control": {{"type": "ephemeral"}}}},
                            {{"type": "image", "source": {{"type": "base64", "media_type": "image/png", "data": "{tiny_png_b64}"}}}}
                        ], "cache_control": {{"type": "ephemeral"}}}}
                    ]}}
                ]
            }}"#
        ));
        let converted = chat_body(&body).expect("chat_body");
        let vision = crate::vision::VisionSettings { reorder_tool_results: true, ..crate::vision::VisionSettings::default() };
        let mut opts = crate::api::ValidateOptions::new("m");
        opts.vision = Some(vision.to_value());
        let validated = crate::api::validate_request(&converted, "chat", &opts).expect("validate_request");
        // Reordered: 0=user, 1=assistant, 2=tool(call_a), 3=tool(call_b).
        assert_eq!(validated.messages[2].get("tool_call_id").and_then(Value::as_str), Some("call_a"));
        assert_eq!(validated.messages[3].get("tool_call_id").and_then(Value::as_str), Some("call_b"));

        let req = adapter().prompt_request(validated, &body).expect("prompt_request");
        assert_eq!(
            req.cache_breakpoints,
            vec![
                // The client sent call_a after the marks of call_b, and it is in front of call_b now. So these marks end
                // the prefix before call_a.
                crate::request::CacheBreakpoint::Message(1),
                crate::request::CacheBreakpoint::Message(1),
                crate::request::CacheBreakpoint::MessagePart { msg_idx: 2, part_idx: 0, text_byte_end: None },
                crate::request::CacheBreakpoint::Message(2),
            ]
        );
    }

    #[test]
    fn prompt_request_handles_large_reordered_tool_results_and_rejects_overflow() {
        use crate::request::CacheBreakpoint::Message;
        const RESULTS: usize = 4_096;
        let body = |marked: &[usize]| {
            let mut blocks: Vec<Value> = (0..RESULTS)
                .map(|i| Value::Dict(dict! {"type" => "tool_result", "tool_use_id" => format!("call_{i}")}))
                .collect();
            for &at in marked {
                let Value::Dict(block) = &mut blocks[at] else { unreachable!("a block is a dict") };
                block.insert("cache_control".into(), Value::Dict(dict! {"type" => "ephemeral"}));
            }
            let turn = |content: Value| Value::Dict(dict! {"role" => "user", "content" => content});
            Value::Dict(dict! {"messages" => vec![turn(Value::str("start")), turn(Value::List(blocks))]})
        };
        let mut request = Request::new("chat", "m", 16, 0);
        request.messages.push(Value::Dict(dict! {"role" => "user", "content" => "start"}));
        request.messages.extend(
            (0..RESULTS)
                .rev()
                .map(|i| Value::Dict(dict! {"role" => "tool", "tool_call_id" => format!("call_{i}"), "content" => ""})),
        );
        let run = |marked: &[usize]| adapter().prompt_request(request.clone(), &body(marked));

        let marked = run(&[0, RESULTS / 2, RESULTS - 1]).expect("three marks");
        assert_eq!(marked.cache_breakpoints, [Message(0), Message(0), Message(1)]);
        let sixteen: Vec<usize> = (RESULTS - 16..RESULTS).collect();
        assert_eq!(run(&sixteen).expect("sixteen marks").cache_breakpoints.len(), 16);
        let Err(error) = run(&[&[0], &sixteen[..]].concat()) else { panic!("the seventeenth mark must fail") };
        assert_eq!((error.status, error.param.as_deref()), (400, Some("cache_control")));
    }
}
