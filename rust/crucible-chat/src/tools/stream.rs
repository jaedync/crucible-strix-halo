//! server/tool_stream.py ToolCallStream and qwen4_format.Qwen4ToolCallStream: stream tool calls while the model
//! writes them. For a valid call, the joined argument deltas are byte-equal to the arguments that
//! ToolOutput.finish returns. Once the stream finds a problem it sends nothing more.
use super::frame::{
    find_counted, raw_string, Definitions, JsonValueCursor, Scan, END, FUNCTION_CLOSE, FUNCTION_OPEN, PARAMETER_CLOSE,
    PARAMETER_OPEN, START,
};
use super::output::{argument_value, parse_function, tool_calls_delta, Flavor, SentCall, ToolRequest, CHECKPOINT};
use super::schema::{resolve, WorkBudget};
use super::{dict_get, held_suffix, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use crate::pyjson;
use crate::pystr;
use crate::value::{Dict, Value};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

// hy4_stream.Hy4CallStream: a child module, so it reads the stream's private state as the Python subclass does.
#[path = "hy4_stream.rs"]
mod hy4_stream;

/// A string with any of these rules is checked whole before it goes out.
const STRING_RULES: [&str; 9] = ["enum", "const", "minLength", "maxLength", "anyOf", "allOf", "oneOf", "not", "$ref"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The Hy4 states open, key and done (hy4_stream.Hy4CallStream).
    Open,
    Key,
    Done,
    Between,
    Function,
    Parameters,
    Str,
    Val,
    /// The value of a parameter that the call already has.
    Repeat,
    CallEnd,
    Closed,
}

/// A buffered call must remain replaceable until it closes, including its ID and name.
struct BufferedCalls {
    names: HashSet<String>,
    pending: bool,
}

pub struct ToolCallStream {
    buffered: Option<Box<BufferedCalls>>,
    flavor: Flavor,
    request: Rc<ToolRequest>,
    definitions: Arc<Definitions>,
    whole: bool,
    /// The calls with the argument text already sent.
    pub calls: Vec<SentCall>,
    pos: usize,
    state: State,
    pub stopped: bool,
    budget: WorkBudget,
    call_start: usize,
    name: String,
    strict: bool,
    keys: HashSet<String>,
    /// Where the raw value of each closed parameter of the current call is in the text.
    spans: HashMap<String, (usize, usize)>,
    key: String,
    value_start: usize,
    value_sent: usize,
    raw: Option<bool>,
    cursor: StreamCursor,
    dsml: crate::deepseekv41::dsml::DsmlStreamState,
}

fn dumps(value: &Value) -> ToolResult<String> {
    pyjson::dumps_compact(value).map_err(|e| ToolError::Value(e.to_string()))
}

fn dumps_str(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    pyjson::write_string(&mut out, text, false);
    out
}

impl ToolCallStream {
    pub fn new(flavor: Flavor, request: Rc<ToolRequest>, definitions: Arc<Definitions>, whole: bool) -> Self {
        ToolCallStream {
            buffered: None,
            flavor,
            request,
            definitions,
            whole,
            calls: Vec::new(),
            pos: 0,
            state: if flavor == Flavor::Hy4 { State::Open } else { State::Between },
            stopped: false,
            budget: WorkBudget::new(),
            call_start: 0,
            name: String::new(),
            strict: false,
            keys: HashSet::new(),
            spans: HashMap::new(),
            key: String::new(),
            value_start: 0,
            value_sent: 0,
            raw: None,
            cursor: StreamCursor::default(),
            dsml: crate::deepseekv41::dsml::DsmlStreamState::default(),
        }
    }

    /// Set the tools that emit one complete call instead of live deltas.
    pub fn buffer_tools(&mut self, names: &HashSet<String>) {
        self.buffered = Some(Box::new(BufferedCalls { names: names.clone(), pending: false }));
    }

    fn buffering(&self) -> bool {
        self.buffered.as_ref().is_some_and(|b| b.pending)
    }

    /// The final parse must reconcile only the calls that actually went out.
    pub(super) fn sent_calls(&self) -> &[SentCall] {
        &self.calls[..self.calls.len() - usize::from(self.buffering())]
    }

    /// One step can open or close a call. One token can contain several such steps.
    fn buffer_step(&mut self, deltas: &mut Vec<Value>, before: usize, calls: usize) {
        let Some(buffer) = &mut self.buffered else { return };
        if self.calls.len() != calls {
            buffer.pending = buffer.names.contains(&self.name);
        }
        if !buffer.pending {
            return;
        }
        deltas.truncate(before);
        let closed = match self.flavor {
            Flavor::DeepseekV41 => !self.dsml.in_invoke,
            _ => self.state == State::Between,
        };
        if closed {
            buffer.pending = false;
            let index = self.calls.len() - 1;
            deltas.push(self.calls[index].delta(index));
        }
    }

    /// EOF closes the cursor without changing whether the live parse stopped early.
    pub(super) fn close(&mut self) {
        self.state = State::Closed;
    }

    /// Deltas for the new part of text (everything from the first "<tool_call>").
    pub fn advance(&mut self, text: &str) -> ToolResult<Vec<Value>> {
        self.advance_marked(text, crate::deepseekv41::dsml::Markers::default())
    }

    pub(crate) fn advance_marked(
        &mut self,
        text: &str,
        markers: crate::deepseekv41::dsml::Markers<'_>,
    ) -> ToolResult<Vec<Value>> {
        let mut deltas = Vec::new();
        if self.stopped {
            return Ok(deltas);
        }
        loop {
            let (before, calls) = (deltas.len(), self.calls.len());
            let step = match self.state {
                State::Closed => break,
                // The Hy4 and Glm5Next streams have their own state steps; the flavor matches of the states below
                // read them as Checkpoint only to stay exhaustive.
                _ if self.flavor == Flavor::Hy4 => self.hy4_step(text, &mut deltas),
                _ if self.flavor == Flavor::Glm5Next => self.glm5next_step(text, &mut deltas),
                _ if self.flavor == Flavor::DeepseekV41 => self.dsml.step(
                    text,
                    markers,
                    &self.request,
                    &self.definitions,
                    &mut self.calls,
                    &mut self.name,
                    &mut self.strict,
                    &mut self.keys,
                    &mut self.budget,
                    &mut deltas,
                ),
                State::Open | State::Key | State::Done => unreachable!("only the Hy4 stream has these states"),
                State::Between => self.between(text),
                State::Function => self.function(text, &mut deltas),
                State::Parameters => self.parameters(text, &mut deltas),
                State::Str => self.string(text, &mut deltas),
                State::Val => self.value(text, &mut deltas),
                State::Repeat => self.repeat(text),
                State::CallEnd => self.call_end(text, &mut deltas),
            };
            if self.buffered.is_some() && deltas.len() != before {
                self.buffer_step(&mut deltas, before, calls);
            }
            match step {
                Ok(true) => continue,
                Ok(false) => break,
                Err(ToolError::Escape(message)) => return Err(ToolError::Escape(message)),
                Err(_) => {
                    self.stopped = true;
                    break;
                }
            }
        }
        Ok(deltas)
    }

    fn between(&mut self, text: &str) -> ToolResult<bool> {
        let rest = &text[self.pos..];
        let stripped = pystr::lstrip(rest);
        // Keep the full transcript for validation, but revisit only a partial tag.
        self.pos = text.len() - stripped.len();
        if stripped.starts_with(START) {
            self.pos += START.len();
            self.call_start = self.pos;
            self.state = State::Function;
            return Ok(true);
        }
        if START.starts_with(stripped) {
            return Ok(false);
        }
        Err(ToolError::Stopped)
    }

    fn function(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let rest = &text[self.pos..];
        let stripped = pystr::lstrip(rest);
        if stripped.is_empty() {
            return Ok(false);
        }
        if !stripped.starts_with(FUNCTION_OPEN) {
            if FUNCTION_OPEN.starts_with(stripped) {
                return Ok(false);
            }
            return Err(ToolError::Stopped);
        }
        let Some(close) = stripped.find('>') else {
            if stripped[FUNCTION_OPEN.len()..].contains(['<', '\r', '\n']) {
                return Err(ToolError::Stopped);
            }
            return Ok(false);
        };
        let name = &stripped[FUNCTION_OPEN.len()..close];
        if name.is_empty() || name.contains(['<', '\r', '\n']) {
            return Err(ToolError::Stopped);
        }
        self.check_policy(name)?;
        let definition = &self.definitions[name];
        self.strict = matches!(definition.get("strict"), Some(Value::Bool(true)));
        self.name = name.to_string();
        let definitions = self.definitions.clone();
        let schema = dict_get(&definitions[name], "parameters", &EMPTY_DICT)?;
        resolve(schema, schema, 0, &mut self.budget)?;
        self.keys.clear();
        self.spans.clear();
        let id = new_call_id();
        let call = SentCall { id, name: name.to_string(), sent: String::new() };
        deltas.push(call.delta(self.calls.len()));
        self.calls.push(call);
        self.pos += rest.len() - stripped.len() + close + 1;
        self.state = State::Parameters;
        Ok(true)
    }

    /// The checks that can fail before the first delta: the name and the request's tool policy.
    fn check_policy(&self, name: &str) -> ToolResult<()> {
        let choice = &self.request.tool_choice;
        let named_other = matches!(choice, Value::Dict(_)) && self.request.choice_name() != Some(name);
        if !self.definitions.contains_key(name)
            || choice.as_str() == Some("none")
            || self.calls.len() >= 128
            || named_other
            || (!self.request.parallel_tool_calls && !self.calls.is_empty())
        {
            return Err(ToolError::Stopped);
        }
        Ok(())
    }

    /// The resolved properties of the current call's schema ({} when it has none). The original resolves them once
    /// at the function tag (function() does the same on the request's budget), so this second resolve, which gives
    /// the same result, runs on a budget of its own and leaves the request's work count as in the original.
    fn properties<'d>(definitions: &'d Definitions, name: &str) -> ToolResult<&'d Value> {
        let schema = dict_get(&definitions[name], "parameters", &EMPTY_DICT)?;
        let resolved = resolve(schema, schema, 0, &mut WorkBudget::new())?;
        Ok(match resolved {
            Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
            _ => &EMPTY_DICT,
        })
    }

    fn parameters(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let rest = &text[self.pos..];
        let stripped = pystr::lstrip(rest);
        if stripped.is_empty() {
            return Ok(false);
        }
        let skip = rest.len() - stripped.len();
        if stripped.starts_with(FUNCTION_CLOSE) {
            self.pos += skip + FUNCTION_CLOSE.len();
            self.state = State::CallEnd;
            return Ok(true);
        }
        if !stripped.starts_with(PARAMETER_OPEN) {
            if PARAMETER_OPEN.starts_with(stripped) || FUNCTION_CLOSE.starts_with(stripped) {
                return Ok(false);
            }
            return Err(ToolError::Stopped);
        }
        let Some(close) = stripped.find('>') else {
            if stripped[PARAMETER_OPEN.len()..].contains(['<', '\r', '\n']) {
                return Err(ToolError::Stopped);
            }
            return Ok(false);
        };
        let key = &stripped[PARAMETER_OPEN.len()..close];
        let repeat = self.keys.contains(key);
        if key.is_empty() || key.contains(['<', '\r', '\n']) || (repeat && self.strict) {
            return Err(ToolError::Stopped);
        }
        self.key = key.to_string();
        self.pos += skip + close + 1;
        self.value_start = self.pos;
        self.cursor.reset();
        if repeat {
            self.raw = None;
            self.state = State::Repeat;
            return Ok(true);
        }
        self.keys.insert(key.to_string());
        self.value_sent = 0;
        let definitions = self.definitions.clone();
        let schema = dict_get(&definitions[self.name.as_str()], "parameters", &EMPTY_DICT)?;
        let properties = Self::properties(&definitions, &self.name)?;
        // A strict value in the grammar's form: raw is its reader's mode; cursor tracks incremental scans.
        self.raw = match properties.get(key) {
            Some(property) if self.strict => Some(raw_string(property, schema, &mut self.budget)?),
            _ => None,
        };
        self.state = if self.streams_as_string(properties, schema, key)? { State::Str } else { State::Val };
        if self.state == State::Str {
            let head = if self.keys.len() == 1 { "{" } else { "," };
            self.send(deltas, &format!("{head}{}:\"", dumps_str(key)));
        }
        Ok(true)
    }

    fn streams_as_string(&mut self, properties: &Value, schema: &Value, key: &str) -> ToolResult<bool> {
        // A held string uses the whole-value reader. Do not escape and discard a delta on every token.
        if self.buffering() {
            return Ok(false);
        }
        let Some(value @ Value::Dict(property)) = properties.get(key) else { return Ok(false) };
        if STRING_RULES.iter().any(|rule| property.contains_key(*rule)) {
            return Ok(false);
        }
        // Strict framing already checked this type. A second lookup also consumes schema work.
        match self.raw {
            Some(raw) => Ok(raw),
            None => raw_string(value, schema, &mut self.budget),
        }
    }

    /// Where the value ends, or None while open.
    fn value_end(&mut self, raw: &str) -> ToolResult<Option<usize>> {
        match self.raw {
            Some(true) => {
                let start = raw.floor_char_boundary(self.cursor.scan.saturating_sub(PARAMETER_CLOSE.len() - 1));
                let found = find_counted(&raw[start..], PARAMETER_CLOSE).map(|rel| start + rel);
                if found.is_none() {
                    self.cursor.scan = raw.len();
                }
                return Ok(found);
            }
            Some(false) => match self.cursor.json.advance(raw, PARAMETER_CLOSE) {
                Scan::At(close) => return Ok(Some(close)),
                Scan::Open => return Ok(None),
                Scan::Off | Scan::Broken => {
                    self.raw = None;
                    self.cursor.scan = 0;
                }
            },
            None => {}
        }
        const MAX_CLOSE: usize = if PARAMETER_CLOSE.len() > END.len() { PARAMETER_CLOSE.len() } else { END.len() };
        let start = raw.floor_char_boundary(self.cursor.scan.saturating_sub(MAX_CLOSE - 1));
        let close = find_counted(&raw[start..], PARAMETER_CLOSE).map(|rel| start + rel);
        let end = find_counted(&raw[start..close.unwrap_or(raw.len())], END).map(|rel| start + rel);
        if end.is_some() {
            return Err(ToolError::Stopped);
        }
        if close.is_none() {
            self.cursor.scan = raw.len();
        }
        Ok(close)
    }

    fn string(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let raw = &text[self.value_start..];
        let close = self.value_end(raw)?;
        let slice = match close {
            None => {
                let ready = &raw[..raw.len() - held_suffix(raw, &[PARAMETER_CLOSE, END])];
                match self.flavor {
                    Flavor::Qwen4 => ready
                        .strip_suffix("\r\n")
                        .or_else(|| ready.strip_suffix(['\n', '\r']))
                        .unwrap_or(ready),
                    Flavor::Checkpoint | Flavor::Hy4 | Flavor::Glm5Next | Flavor::DeepseekV41 => {
                        ready.strip_suffix('\n').unwrap_or(ready)
                    }
                }
            }
            Some(c) => {
                let full = &raw[..c];
                match self.flavor {
                    Flavor::Qwen4 => {
                        full.strip_suffix("\r\n").or_else(|| full.strip_suffix('\n')).unwrap_or(full)
                    }
                    Flavor::Checkpoint | Flavor::Hy4 | Flavor::Glm5Next | Flavor::DeepseekV41 => {
                        full.strip_suffix('\n').unwrap_or(full)
                    }
                }
            }
        };
        if self.value_sent == 0 {
            if slice.is_empty() && close.is_none() {
                return Ok(false);
            }
            self.value_sent = match self.flavor {
                Flavor::Qwen4 if slice.starts_with("\r\n") => 2,
                Flavor::Qwen4 if slice.starts_with('\n') => 1,
                _ if slice.starts_with('\n') => 1,
                _ => 0,
            };
        }
        if slice.len() > self.value_sent {
            let delta = &slice[self.value_sent..];
            let normalized = if self.flavor == Flavor::Qwen4 && delta.contains("\r\n") {
                std::borrow::Cow::Owned(delta.replace("\r\n", "\n"))
            } else {
                std::borrow::Cow::Borrowed(delta)
            };
            let piece = dumps_str(&normalized);
            self.send(deltas, &piece[1..piece.len() - 1]);
            self.value_sent = slice.len();
        }
        let Some(close) = close else { return Ok(false) };
        self.send(deltas, "\"");
        self.close_value(close);
        Ok(true)
    }

    /// The current value ends at `close` (counted from value_start): keep its place and go on after its end tag.
    fn close_value(&mut self, close: usize) {
        let end = self.value_start + close;
        self.spans.insert(self.key.clone(), (self.value_start, end));
        self.pos = end + PARAMETER_CLOSE.len();
        self.state = State::Parameters;
    }

    /// As the final parser: the same value again adds nothing, and another value for the same name is a conflict.
    fn repeat(&mut self, text: &str) -> ToolResult<bool> {
        let raw = &text[self.value_start..];
        let Some(close) = self.value_end(raw)? else { return Ok(false) };
        let (start, end) = self.spans[&self.key];
        if raw[..close] != text[start..end] {
            return Err(ToolError::Stopped);
        }
        self.close_value(close);
        Ok(true)
    }

    fn value(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let raw = &text[self.value_start..];
        let Some(close) = self.value_end(raw)? else { return Ok(false) };
        // The whole-call parse checks held values. Checking each twice can exhaust the budget for later tools.
        if self.buffering() {
            self.close_value(close);
            return Ok(true);
        }
        let definitions = self.definitions.clone();
        let schema = dict_get(&definitions[self.name.as_str()], "parameters", &EMPTY_DICT)?;
        let properties = Self::properties(&definitions, &self.name)?;
        let property = dict_get(properties, &self.key, &EMPTY_DICT)?;
        // As the final parser: a schema-only failure keeps the value (UNCHECKED), so the stream goes on.
        let mut soft = Vec::new();
        let soft = if self.strict { None } else { Some(&mut soft) };
        let parsed = match self.flavor {
            Flavor::Checkpoint | Flavor::Hy4 | Flavor::Glm5Next | Flavor::DeepseekV41 => {
                argument_value(&raw[..close], property, schema, &mut self.budget, soft, self.whole)?
            }
            Flavor::Qwen4 => {
                super::qwen4::qwen4_argument_value(&raw[..close], property, schema, &mut self.budget, soft, self.whole)?
            }
        };
        let head = if self.keys.len() == 1 { "{" } else { "," };
        let piece = format!("{head}{}:{}", dumps_str(&self.key), dumps(&parsed)?);
        self.send(deltas, &piece);
        self.close_value(close);
        Ok(true)
    }

    fn call_end(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        let rest = &text[self.pos..];
        let Some(end) = rest.find(END) else {
            let stripped = pystr::strip(rest);
            if !stripped.is_empty() && !END.starts_with(stripped) {
                return Err(ToolError::Stopped);
            }
            return Ok(false);
        };
        if !pystr::strip(&rest[..end]).is_empty() {
            return Err(ToolError::Stopped);
        }
        let block = &text[self.call_start..self.pos + end];
        let definitions = self.definitions.clone();
        let mut soft = Vec::new();
        let call = match self.flavor {
            Flavor::Checkpoint | Flavor::Hy4 | Flavor::Glm5Next | Flavor::DeepseekV41 => {
                parse_function(block, &definitions, &mut self.budget, Some(&mut soft), &CHECKPOINT, self.whole)?
            }
            Flavor::Qwen4 => {
                super::qwen4::parse_qwen4_function(block, &definitions, &mut self.budget, Some(&mut soft), self.whole)?
            }
        };
        let arguments = call.get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str);
        let arguments = arguments.expect("a parsed call has arguments text");
        let sent = &self.calls.last().expect("a call is open").sent;
        if !arguments.starts_with(sent.as_str()) {
            return Err(ToolError::Stopped);
        }
        let piece = arguments[sent.len()..].to_string();
        self.send(deltas, &piece);
        self.pos += end + END.len();
        self.state = State::Between;
        Ok(true)
    }

    fn glm5next_step(&mut self, text: &str, deltas: &mut Vec<Value>) -> ToolResult<bool> {
        match self.state {
            State::Between => {
                let rest = &text[self.pos..];
                let stripped = pystr::lstrip(rest);
                if stripped.is_empty() {
                    return Ok(false);
                }
                self.pos += rest.len() - stripped.len();
                let rest = &text[self.pos..];
                if rest.starts_with(START) {
                    self.pos += START.len();
                    self.call_start = self.pos;
                    self.cursor.reset();
                    self.state = State::Function;
                    return Ok(true);
                }
                if START.starts_with(rest) {
                    return Ok(false);
                }
                Err(ToolError::Stopped)
            }
            State::Function => {
                if self.cursor.scan == 0 {
                    let rest = &text[self.pos..];
                    let stripped = pystr::lstrip(rest);
                    self.pos += rest.len() - stripped.len();
                }
                let rest = &text[self.pos..];
                const MAX_BOUND: usize = if crate::glm5next::ARG_KEY_START.len() > END.len() {
                    crate::glm5next::ARG_KEY_START.len()
                } else {
                    END.len()
                };
                let start = rest.floor_char_boundary(self.cursor.scan.saturating_sub(MAX_BOUND - 1));
                let key_pos = find_counted(&rest[start..], crate::glm5next::ARG_KEY_START).map(|i| start + i);
                let end_pos = find_counted(&rest[start..], END).map(|i| start + i);
                let boundary = match (key_pos, end_pos) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let Some(rel) = boundary else {
                    self.cursor.scan = rest.len();
                    let longest = self.definitions.keys().map(String::len).max().unwrap_or(0);
                    let mut prefix = 0usize;
                    for ch in rest.chars() {
                        if ch.is_whitespace() || ch == '<' {
                            break;
                        }
                        prefix += ch.len_utf8();
                        if prefix > longest {
                            return Err(ToolError::Stopped);
                        }
                    }
                    return Ok(false);
                };
                let name = pystr::strip(&rest[..rel]);
                if name.is_empty() {
                    return Err(ToolError::Stopped);
                }
                self.check_policy(name)?;
                let name_end = (self.pos - self.call_start) + rel;
                let cursor = crate::glm5next::Glm5NextCallCursor::new(
                    name,
                    &self.definitions,
                    &mut self.budget,
                    name_end,
                )?;
                let id = new_call_id();
                self.name = name.to_string();
                let call = SentCall { id, name: name.to_string(), sent: String::new() };
                deltas.push(call.delta(self.calls.len()));
                self.calls.push(call);
                self.cursor.glm5 = Some(cursor);
                self.pos += rel;
                self.state = State::CallEnd;
                Ok(true)
            }
            State::CallEnd => {
                let rest = &text[self.call_start..];
                let Some(cursor) = self.cursor.glm5.as_mut() else {
                    return Err(ToolError::Stopped);
                };
                let Scan::At(rel) = cursor.advance(rest, &self.definitions, &mut self.budget)? else {
                    return Ok(false);
                };
                self.cursor.glm5 = None;
                let block = &rest[..rel];
                let definitions = self.definitions.clone();
                let mut soft = Vec::new();
                let call = crate::glm5next::parse_glm5next_function(
                    block,
                    &definitions,
                    &mut self.budget,
                    Some(&mut soft),
                    self.whole,
                )?;
                let arguments = call
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .and_then(Value::as_str)
                    .expect("a parsed call has arguments text");
                self.send(deltas, arguments);
                self.pos = self.call_start + rel + END.len();
                self.state = State::Between;
                Ok(true)
            }
            _ => Err(ToolError::Stopped),
        }
    }

    fn send(&mut self, deltas: &mut Vec<Value>, piece: &str) {
        if piece.is_empty() {
            return;
        }
        let index = self.calls.len() as i64 - 1;
        let call = self.calls.last_mut().expect("a call is open");
        call.sent.push_str(piece);
        let mut function = Dict::with_capacity(1);
        function.insert("arguments".into(), Value::str(piece));
        let mut item = Dict::with_capacity(2);
        item.insert("index".into(), Value::Int(index));
        item.insert("function".into(), Value::Dict(function));
        deltas.push(tool_calls_delta(item));
    }
}

/// Incremental scan cursors for `ToolCallStream` (defined after `buffer_step` to preserve line citations).
#[derive(Default)]
struct StreamCursor {
    scan: usize,
    json: JsonValueCursor,
    glm5: Option<crate::glm5next::Glm5NextCallCursor>,
}

impl StreamCursor {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
#[path = "stream_tests.rs"]
mod stream_tests;
