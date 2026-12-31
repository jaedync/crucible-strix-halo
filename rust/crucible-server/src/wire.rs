//! The output side of one request handler (BaseHTTPRequestHandler's send_* and wfile, server/http.py send_json and
//! sse), and the Sink of the other APIs (server/output_sink.py).
use crate::conn::Conn;
use crate::error::{ApiError, Res};
use crate::pyval::{dumps_reply, monotonic};
use crate::service::Log;
use crate::traits::JobRef;
use crucible_chat::{Dict, Value};
use std::sync::Arc;

pub struct Wire {
    pub conn: Box<dyn Conn>,
    pub response_started: bool,
    pub close_connection: bool,
    pub last_write: f64,
    pub jobs: Vec<JobRef>,
    pub client_request_id: Option<String>,
    pub log: Arc<dyn Log>,
    /// Test seam: add the canary header to every reply.
    pub canary: bool,
}

pub const CANARY_HEADER: &str = "X-Crucible-Rust";
pub const QUEUE_WAIT_HEADER: &str = "X-Crucible-Queue-Wait-Ms";

impl Wire {
    pub fn send_response(&mut self, code: u16) {
        self.response_started = true;
        self.conn.send_response(code);
        if self.canary {
            self.conn.send_header(CANARY_HEADER, "1");
        }
    }

    pub fn send_header(&mut self, name: &str, value: &str) {
        if name.eq_ignore_ascii_case("connection") && value.eq_ignore_ascii_case("close") {
            self.close_connection = true;
        }
        self.conn.send_header(name, value);
    }

    pub fn end_headers(&mut self) -> Res<()> {
        self.conn.end_headers()
    }

    pub fn write(&mut self, data: &[u8]) -> Res<()> {
        self.conn.write(data)
    }

    /// Handler.send_json
    pub fn send_json(&mut self, status: u16, body: &Value, headers: &[(String, String)]) -> Res<()> {
        let encoded = dumps_reply(body)?;
        self.send_response(status);
        self.send_header("Content-Type", "application/json");
        for (name, value) in headers {
            self.send_header(name, value);
        }
        self.send_header("Content-Length", &encoded.len().to_string());
        self.send_header("Connection", "close");
        self.end_headers()?;
        self.write(encoded.as_bytes())?;
        self.close_connection = true;
        Ok(())
    }

    /// Prometheus text exposition.
    pub fn send_text(&mut self, status: u16, body: &str, content_type: &str) -> Res<()> {
        self.send_response(status);
        self.send_header("Content-Type", content_type);
        self.send_header("Content-Length", &body.len().to_string());
        self.send_header("Connection", "close");
        self.end_headers()?;
        self.write(body.as_bytes())?;
        self.close_connection = true;
        Ok(())
    }

    /// Handler.sse: one data event (a dict, or the text "[DONE]").
    pub fn sse(&mut self, body: &Value) -> Res<()> {
        let encoded = match body {
            Value::Str(s) => s.clone(),
            other => dumps_reply(other)?,
        };
        self.write_sse(format!("data: {encoded}\n\n").as_bytes())
    }

    /// Sink.event: one named SSE event.
    pub fn event(&mut self, name: &str, data: &Value) -> Res<()> {
        let encoded = dumps_reply(data)?;
        self.write_sse(format!("event: {name}\ndata: {encoded}\n\n").as_bytes())
    }

    pub(crate) fn write_sse(&mut self, frame: &[u8]) -> Res<()> {
        self.write(frame)?;
        self.last_write = monotonic();
        Ok(())
    }

    /// The first job's turn record (a dict) or None.
    pub fn first_turn(&self) -> Value {
        self.jobs.first().map(|job| job.turn()).unwrap_or(Value::Null)
    }

    /// turn.get("request_id") of the first job when the turn is a dict.
    pub fn request_id(&self) -> Value {
        match self.first_turn() {
            Value::Dict(d) => d.get("request_id").cloned().unwrap_or(Value::Null),
            _ => Value::Null,
        }
    }
}

/// A part of a reply that holds text and calls.
pub enum Part<'a> {
    Text(&'a str),
    Call(&'a Value),
}

/// What a sink reads of its CompletionResponse.
#[derive(Default)]
pub struct OutView {
    pub prompt_count: i64,
    /// The client stop string that ended the reply (output_sink.stop_sequence), or None.
    pub matched: Option<String>,
    /// Where each call of a whole reply stands in its text (byte offsets). A call without a site follows the text.
    pub call_sites: Vec<usize>,
    /// For thoughts after prose, the byte lengths of content and reasoning that preceded each thought.
    pub reasoning_sites: Vec<(usize, usize)>,
    /// The thoughts of a whole reply as a stream sends them. Chat can strip whitespace at their ends.
    pub reasoning: Option<String>,
    /// Whether max_tokens actually ended generation (None lets unit tests infer from finish_reason).
    pub max_tokens_truncated: Option<bool>,
    /// True when constrained streamed tool calls fell back after at least one call delta went out.
    pub streamed_tool_fallback: bool,
}

impl OutView {
    /// The text and the calls of a whole reply in the order in which the model wrote them.
    pub fn parts<'a>(&self, message: &'a Value) -> Vec<Part<'a>> {
        self.parts_from(message, 0)
    }

    pub(crate) fn parts_from<'a>(&self, message: &'a Value, mut from: usize) -> Vec<Part<'a>> {
        let text = message.get("content").and_then(Value::as_str).unwrap_or("");
        let calls = message.get("tool_calls").and_then(Value::as_list).unwrap_or_default();
        let mut parts = vec![];
        for (index, call) in calls.iter().enumerate() {
            let at = self.call_sites.get(index).map_or(text.len(), |&at| at.clamp(from, text.len()));
            if at > from {
                parts.push(Part::Text(&text[from..at]));
            }
            parts.push(Part::Call(call));
            from = at;
        }
        if from < text.len() {
            parts.push(Part::Text(&text[from..]));
        }
        parts
    }
}

/// The writer of another API's shapes in place of the chat chunks (output_sink.Sink).
pub trait Sink: Send {
    /// Hand off buffering to the parser so the response only counts deltas that reach the client.
    fn delegate_input_buffering(&mut self) -> Option<&std::collections::HashSet<String>> {
        None
    }
    fn chunk(&mut self, wire: &mut Wire, body: &Dict, out: &OutView) -> Res<()>;
    fn done(&mut self, wire: &mut Wire, out: &OutView) -> Res<()>;
    fn reply(&mut self, body: &Value, out: &OutView) -> Value;
}

/// A route of another API on the chat path (messages_api, responses_api).
pub trait Adapter: Send + Sync {
    fn format_field(&self) -> &'static str;
    fn render_strict(&self) -> bool;
    fn chat_body(&self, body: &Value) -> Result<Value, ApiError>;
    /// The strict default of a tool with none (responses_api.strict_default); false when the API has none.
    fn strict_default(&self, _body: &mut Value, _structured: bool, _call_form: Option<&str>) -> Result<bool, ApiError> {
        Ok(false)
    }
    /// The most stop sequences that the API takes.
    fn max_stop_sequences(&self) -> usize {
        crate::stop::MAX_SEQUENCES
    }
    /// The adapter's prompt rule (responses_api.prompt_request).
    fn prompt_request(
        &self,
        request: crate::request::Request,
        _api_body: &Value,
    ) -> Result<crate::request::Request, ApiError> {
        Ok(request)
    }
    fn sink(&self, request: &crate::request::Request, api_body: &Value) -> Box<dyn Sink>;
    fn error_body(&self, error: &ApiError) -> Value;
    fn stream_error(&self, wire: &mut Wire, error: &ApiError) -> Res<()>;
}
