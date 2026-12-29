//! Inkling 2 Mini (`inkling2_loop`) chat template preparation, special token constants, and streaming output parser.
//!
//! Matches upstream `thinkingmachines/Inkling-2-Mini` `chat_template.jinja`, `tokenizer_config.json`, and
//! `processor_config.json`:
//! - Special tokens (`<|content_model_end_sampling|>` 200006 EOS, `<|endoftext|>` 199999 pad, `<|content_thinking|>`
//!   200008, `<|end_message|>` 200010, `<|content_invoke_tool_json|>` 200049, `<|unused_200054|>` 200054 image).
//! - Reasoning effort mapping (`none | minimal | low | medium | high | xhigh | max` or finite float in `[0.0, 0.99]`).
//! - Canonicalization of OpenAI assistant `tool_calls[].function.arguments` JSON strings to parsed `Value::Dict`
//!   objects before Jinja rendering.
//! - Chunk-split invariant streaming parser matching `tokenizer_config.json`'s `response_template`.
use crate::pyjson::{self, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::call_object::call_object;
use crate::tools::output::tool_calls_delta;
use crate::tools::{held_suffix, new_call_id, CallForms};
use crate::value::{Dict, Value};
use crate::{Error, Result};

pub const MODEL_TYPE: &str = "inkling2_loop";

pub const PAD_TOKEN: &str = "<|endoftext|>";
pub const PAD_TOKEN_ID: u32 = 199_999;

pub const MESSAGE_USER: &str = "<|message_user|>";
pub const MESSAGE_USER_ID: u32 = 200_000;

pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const MESSAGE_MODEL_ID: u32 = 200_001;

pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const MESSAGE_SYSTEM_ID: u32 = 200_002;

pub const MESSAGE_TOOL: &str = "<|message_tool|>";
pub const MESSAGE_TOOL_ID: u32 = 200_003;

pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_TEXT_ID: u32 = 200_004;

pub const CONTENT_IMAGE: &str = "<|content_image|>";
pub const CONTENT_IMAGE_ID: u32 = 200_005;

pub const EOS_TOKEN: &str = "<|content_model_end_sampling|>";
pub const EOS_TOKEN_ID: u32 = 200_006;

pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const CONTENT_THINKING_ID: u32 = 200_008;

pub const END_MESSAGE: &str = "<|end_message|>";
pub const END_MESSAGE_ID: u32 = 200_010;

pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_TOOL_ERROR_ID: u32 = 200_022;

pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_XML_ID: u32 = 200_024;

pub const BEGIN_OF_TEXT: &str = "<|begin_of_text|>";
pub const BEGIN_OF_TEXT_ID: u32 = 200_028;

pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_JSON_ID: u32 = 200_049;

pub const IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
pub const IMAGE_PLACEHOLDER_ID: u32 = 200_054;

pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const CONTENT_INVOKE_TOOL_TEXT_ID: u32 = 200_057;

pub const STOP_TOKEN_IDS: [u32; 1] = [EOS_TOKEN_ID];

/// Known Inkling 2 special tokens and their exact vocabulary IDs from `tokenizer_config.json`.
pub const SPECIAL_IDS: [(&str, u32); 16] = [
    (PAD_TOKEN, PAD_TOKEN_ID),
    (MESSAGE_USER, MESSAGE_USER_ID),
    (MESSAGE_MODEL, MESSAGE_MODEL_ID),
    (MESSAGE_SYSTEM, MESSAGE_SYSTEM_ID),
    (MESSAGE_TOOL, MESSAGE_TOOL_ID),
    (CONTENT_TEXT, CONTENT_TEXT_ID),
    (CONTENT_IMAGE, CONTENT_IMAGE_ID),
    (EOS_TOKEN, EOS_TOKEN_ID),
    (CONTENT_THINKING, CONTENT_THINKING_ID),
    (END_MESSAGE, END_MESSAGE_ID),
    (CONTENT_TOOL_ERROR, CONTENT_TOOL_ERROR_ID),
    (CONTENT_XML, CONTENT_XML_ID),
    (BEGIN_OF_TEXT, BEGIN_OF_TEXT_ID),
    (CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_JSON_ID),
    (IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER_ID),
    (CONTENT_INVOKE_TOOL_TEXT, CONTENT_INVOKE_TOOL_TEXT_ID),
];

/// Upstream named reasoning_effort levels from `chat_template.jinja`.
pub const EFFORT_MAP: [(&str, f64); 7] =
    [("none", 0.0), ("minimal", 0.1), ("low", 0.2), ("medium", 0.7), ("high", 0.9), ("xhigh", 0.99), ("max", 0.99)];

pub const DEFAULT_REASONING_EFFORT: f64 = 0.9;
pub const MIN_REASONING_EFFORT: f64 = 0.0;
pub const MAX_REASONING_EFFORT: f64 = 0.99;

/// Upper bound on `<|message_model|><name>` header text before falling back to plain content so pathological
/// generations without `<` stay memory-bounded while remaining chunk-split invariant.
const MAX_HEADER_NAME_BYTES: usize = 256;

const CONTENT_OPEN_TAGS: [&str; 5] =
    [CONTENT_THINKING, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_INVOKE_TOOL_TEXT, CONTENT_INVOKE_TOOL_JSON];

const BETWEEN_TAGS: [&str; 8] = [
    MESSAGE_MODEL,
    CONTENT_THINKING,
    CONTENT_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_INVOKE_TOOL_JSON,
    END_MESSAGE,
    EOS_TOKEN,
];

const BODY_CLOSE_TAGS: [&str; 2] = [END_MESSAGE, EOS_TOKEN];
const BODY_CLOSE_MAX_LEN: usize = if END_MESSAGE.len() > EOS_TOKEN.len() { END_MESSAGE.len() } else { EOS_TOKEN.len() };

/// Start of a trailing incomplete special tag in truncated header prose, if one is at the end.
fn partial_special_tag_start(text: &str) -> Option<usize> {
    text.match_indices('<').find_map(|(index, _)| {
        let suffix = &text[index..];
        BETWEEN_TAGS.iter().any(|tag| tag.starts_with(suffix)).then_some(index)
    })
}

/// Whether `text` could be a partial tool header name (`[A-Za-z0-9_.-]+`, up to `MAX_HEADER_NAME_BYTES`).
fn is_plausible_header_name(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= MAX_HEADER_NAME_BYTES
        && text.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Look up an Inkling 2 special token's vocabulary ID.
pub fn special_token_id(token: &str) -> Option<u32> {
    SPECIAL_IDS.iter().find_map(|&(name, id)| (name == token).then_some(id))
}

/// Map `RenderOptions` thinking switch and effort string to the validated float value expected by
/// Inkling 2's `chat_template.jinja` (`[0.0, 0.99]`). Always validates the supplied effort string even when
/// `enable_thinking` is false.
pub fn map_reasoning_effort(enable_thinking: bool, effort_word: Option<&str>, reasoning_effort: &str) -> Result<Value> {
    let parsed = parse_effort_str(effort_word.unwrap_or(reasoning_effort))?;
    if !enable_thinking {
        return Ok(Value::Float(0.0));
    }
    Ok(parsed)
}

fn parse_effort_str(raw: &str) -> Result<Value> {
    let raw = raw.trim();
    if raw.is_empty() {
        return Ok(Value::Float(DEFAULT_REASONING_EFFORT));
    }
    if raw == "off" {
        return Ok(Value::Float(0.0));
    }
    if let Some((_, num)) = EFFORT_MAP.iter().find(|&&(k, _)| k == raw) {
        return Ok(Value::Float(*num));
    }
    if let Ok(num) = raw.parse::<f64>() {
        return validate_effort_float(num);
    }
    Err(Error::Value(format!("Unknown reasoning_effort: {raw}")))
}

/// Validate and normalize a raw JSON `reasoning_effort` value (null, named string, numeric string, or number).
pub fn canonicalize_reasoning_effort(value: &Value) -> Result<Value> {
    match value {
        Value::Null => Ok(Value::Float(DEFAULT_REASONING_EFFORT)),
        Value::Float(f) => validate_effort_float(*f),
        Value::Int(i) => validate_effort_float(*i as f64),
        Value::Big(s) => {
            if s == "0" {
                Ok(Value::Float(0.0))
            } else {
                Err(Error::Value("reasoning_effort must be in [0.0, 0.99]".into()))
            }
        }
        Value::Str(s) => map_reasoning_effort(true, Some(s), ""),
        other => Err(Error::Value(format!("reasoning_effort must be a string or number, got {}", other.type_name()))),
    }
}

fn validate_effort_float(num: f64) -> Result<Value> {
    if !num.is_finite() || !(MIN_REASONING_EFFORT..=MAX_REASONING_EFFORT).contains(&num) {
        return Err(Error::Value("reasoning_effort must be in [0.0, 0.99]".into()));
    }
    Ok(Value::Float(if num == 0.0 { 0.0 } else { num }))
}

/// Return a copy of `messages` with assistant `tool_calls[].function.arguments` JSON strings parsed into `Value::Dict`
/// objects, as required by Inkling 2's `chat_template.jinja`.
pub fn canonicalize_messages(messages: &[Value]) -> Result<Vec<Value>> {
    messages.iter().map(canonicalize_message).collect()
}

fn canonicalize_message(message: &Value) -> Result<Value> {
    let Some(map) = message.as_dict() else {
        return Ok(message.clone());
    };
    if map.get("role").and_then(Value::as_str) != Some("assistant") {
        return Ok(message.clone());
    }
    let Some(Value::List(calls)) = map.get("tool_calls") else {
        return Ok(message.clone());
    };
    let mut new_calls = Vec::with_capacity(calls.len());
    for tc in calls {
        new_calls.push(canonicalize_tool_call(tc)?);
    }
    let mut out = map.clone();
    out.insert("tool_calls".into(), Value::List(new_calls));
    Ok(Value::Dict(out))
}

fn canonicalize_tool_call(tc: &Value) -> Result<Value> {
    let Some(tc_map) = tc.as_dict() else {
        return Ok(tc.clone());
    };
    let Some(Value::Dict(fn_map)) = tc_map.get("function") else {
        return Ok(tc.clone());
    };
    // A client can leave out the arguments of a function that takes none.
    let raw_args = fn_map.get("arguments").unwrap_or(&Value::Null);
    let parsed_args = match raw_args {
        Value::Null => Value::Dict(Dict::new()),
        Value::Dict(_) => {
            check_finite_json(raw_args).map_err(Error::Value)?;
            return Ok(tc.clone());
        }
        Value::Str(s) => {
            let trimmed = pystr::strip(s);
            if trimmed.is_empty() {
                Value::Dict(Dict::new())
            } else {
                match pyjson::loads_with(trimmed, strict_json_options()) {
                    Ok(v @ Value::Dict(_)) => {
                        check_finite_json(&v).map_err(Error::Value)?;
                        v
                    }
                    Ok(_) => return Err(Error::Value("tool call arguments must be an object".into())),
                    Err(e) => return Err(Error::Value(format!("tool call arguments must be valid JSON: {e}"))),
                }
            }
        }
        _ => return Err(Error::Value("tool call arguments must be an object".into())),
    };
    let mut new_fn = fn_map.clone();
    new_fn.insert("arguments".into(), parsed_args);
    let mut new_tc = tc_map.clone();
    new_tc.insert("function".into(), Value::Dict(new_fn));
    Ok(Value::Dict(new_tc))
}

/// Incremental deltas emitted by one `feed` or `feed_token` call on [`Inkling2StreamParser`].
#[derive(Clone, Debug, Default)]
pub struct Inkling2Delta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, "id": ..., "type": "function", "function": ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// The description in `malformed` of a call that the output end cut.
pub const UNTERMINATED_CALL: &str = "unterminated <|content_invoke_tool_json|> block";

/// Final accumulated result returned by [`Inkling2StreamParser::finish`].
#[derive(Clone, Debug)]
pub struct Inkling2Finished {
    pub reasoning_content: String,
    pub content: String,
    /// Final OpenAI assistant `tool_calls` array entries (`{"id": ..., "type": "function", "function": ...}`).
    pub tool_calls: Vec<Value>,
    /// Any trailing deltas flushed at EOF (`finish` called mid-segment).
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    /// Explicit descriptions of any malformed or unterminated `<|content_invoke_tool_json|>` blocks.
    pub malformed: Vec<String>,
    /// All text from the first tool block, in order: the payloads as the model wrote them and the prose between and
    /// after them. A reply that cannot use the calls shows it.
    pub group_text: String,
    pub finish_reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Between,
    Thinking,
    Content,
    ToolJson,
    Stopped,
}

/// Incremental, chunk-split invariant streaming parser for Inkling 2 Mini assistant outputs.
#[derive(Clone, Debug)]
pub struct Inkling2StreamParser {
    state: ParserState,
    eos_seen: bool,
    finish_reason: Option<String>,
    buf: String,
    tool_scan_from: usize,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<Value>,
    malformed: Vec<String>,
    /// The length of content when the first tool block started.
    group_at: Option<usize>,
    group_text: String,
    /// The length of content at the end of the latest payload.
    run_at: usize,
    /// group_text ends with a payload. A newline then separates the next payload.
    after_payload: bool,
    forms: CallForms,
    ignore_eos: bool,
}

impl Default for Inkling2StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl Inkling2StreamParser {
    pub fn new() -> Self {
        Inkling2StreamParser {
            state: ParserState::Between,
            eos_seen: false,
            finish_reason: None,
            buf: String::new(),
            tool_scan_from: 0,
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            malformed: Vec::new(),
            group_at: None,
            group_text: String::new(),
            run_at: 0,
            after_payload: false,
            forms: CallForms::default(),
            ignore_eos: false,
        }
    }

    pub fn with_forms(self, forms: CallForms) -> Self {
        Inkling2StreamParser { forms, ..self }
    }

    /// Keep the reply open after an end token. The text of the end marker from other tokens is then part of the output.
    pub fn with_ignore_eos(self, ignore_eos: bool) -> Self {
        Inkling2StreamParser { ignore_eos, ..self }
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    /// The number of the open call. It changes with each call.
    pub fn held_call(&self) -> Option<usize> {
        (self.state == ParserState::ToolJson).then(|| self.tool_calls.len() + self.malformed.len())
    }

    /// Feed a decoded text piece (arbitrary UTF-8 chunking) and return incremental deltas.
    pub fn feed(&mut self, text: &str) -> Inkling2Delta {
        self.feed_token(None, text)
    }

    /// Feed a decoded text piece together with its optional vocabulary token ID.
    ///
    /// If `token_id == Some(EOS_TOKEN_ID)` (`200006`) and `text` does not already contain `<|content_model_end_sampling|>`,
    /// EOS is injected so callers using `skip_special_tokens=true` still stop deterministically. With `ignore_eos`, the
    /// marker is removed instead. Text in front of it stays: it can be the rest of a UTF-8 character.
    pub fn feed_token(&mut self, token_id: Option<u32>, text: &str) -> Inkling2Delta {
        let mut delta = Inkling2Delta::default();
        if self.state == ParserState::Stopped {
            return delta;
        }
        let is_eos = token_id == Some(EOS_TOKEN_ID);
        if self.ignore_eos && is_eos {
            self.buf.push_str(text.strip_suffix(EOS_TOKEN).unwrap_or(text));
        } else {
            self.buf.push_str(text);
            if is_eos && !text.contains(EOS_TOKEN) {
                self.buf.push_str(EOS_TOKEN);
            }
        }
        self.pump(&mut delta);
        delta
    }

    /// Finalize the stream at generation end, flushing any buffered text and computing the OpenAI `finish_reason`.
    /// Idempotent: subsequent calls return the same cached `finish_reason` and final state with empty `tail_*` fields.
    pub fn finish(&mut self, upstream_reason: &str) -> Inkling2Finished {
        let mut tail_reasoning = String::new();
        let mut tail_content = String::new();
        if self.finish_reason.is_none() {
            let truncated = upstream_reason == "length" && !self.stopped();
            let remaining = std::mem::take(&mut self.buf);
            self.tool_scan_from = 0;
            if !remaining.is_empty() {
                match self.state {
                    ParserState::Thinking => {
                        self.reasoning_content.push_str(&remaining);
                        tail_reasoning.push_str(&remaining);
                    }
                    // Between messages, pump retains a possible header or partial tag. On length truncation,
                    // flush non-tag prose after a complete <|message_model|> header, hold plausible tool header
                    // names, and never leak a partial tag.
                    ParserState::Between if truncated => {
                        if let Some(rest) = remaining.strip_prefix(MESSAGE_MODEL) {
                            let end = partial_special_tag_start(rest).unwrap_or(rest.len());
                            let prose = &rest[..end];
                            if !prose.is_empty() && !is_plausible_header_name(prose) {
                                self.keep_content(prose);
                                tail_content.push_str(prose);
                            }
                        }
                    }
                    ParserState::Between | ParserState::Content => {
                        self.keep_content(&remaining);
                        tail_content.push_str(&remaining);
                    }
                    ParserState::ToolJson => {
                        self.keep_payload(&remaining);
                        self.malformed.push(UNTERMINATED_CALL.into());
                    }
                    ParserState::Stopped => {}
                }
            } else if self.state == ParserState::ToolJson {
                self.malformed.push(UNTERMINATED_CALL.into());
            }
            self.state = ParserState::Stopped;

            let reason = if truncated {
                "length".to_string()
            } else if !self.tool_calls.is_empty() {
                "tool_calls".to_string()
            } else if self.eos_seen {
                "stop".to_string()
            } else {
                upstream_reason.to_string()
            };
            self.finish_reason = Some(reason);
        }

        Inkling2Finished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            tail_reasoning_content: tail_reasoning,
            tail_content,
            tail_tool_calls: Vec::new(),
            malformed: self.malformed.clone(),
            group_text: self.group_text.clone(),
            finish_reason: self.finish_reason.clone().expect("resolved above"),
        }
    }

    /// Split the latest content at the first tool block. Prose after it can only go out when the group's result is known.
    pub fn split_at_group<'a>(&self, latest: &'a str) -> (&'a str, &'a str) {
        let start = self.content.len() - latest.len();
        latest.split_at(self.group_at.map_or(latest.len(), |at| at.saturating_sub(start).min(latest.len())))
    }

    /// Where the content after the latest tool block starts, and that content.
    pub fn latest_run(&self) -> (usize, &str) {
        (self.run_at, &self.content[self.run_at..])
    }

    fn keep_payload(&mut self, payload: &str) {
        self.run_at = self.content.len();
        if self.after_payload {
            self.group_text.push('\n');
        }
        self.group_text.push_str(payload);
        self.after_payload = true;
    }

    fn keep_content(&mut self, piece: &str) {
        self.content.push_str(piece);
        if self.group_at.is_some() {
            self.group_text.push_str(piece);
            self.after_payload = false;
        }
    }

    fn pump(&mut self, delta: &mut Inkling2Delta) {
        loop {
            let progressed = match self.state {
                ParserState::Between => self.step_between(delta),
                ParserState::Thinking => self.step_body(delta, true),
                ParserState::Content => self.step_body(delta, false),
                ParserState::ToolJson => self.step_tool_json(delta),
                ParserState::Stopped => false,
            };
            if !progressed {
                break;
            }
        }
    }

    /// The tags that end a message body.
    fn body_close_tags(&self) -> &'static [&'static str] {
        if self.ignore_eos {
            &[END_MESSAGE]
        } else {
            &BODY_CLOSE_TAGS
        }
    }

    fn step_between(&mut self, delta: &mut Inkling2Delta) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if !self.ignore_eos && self.buf.starts_with(EOS_TOKEN) {
            self.stop_on_eos();
            return false;
        }
        if self.buf.starts_with(END_MESSAGE) {
            self.buf.drain(..END_MESSAGE.len());
            return true;
        }
        if let Some((tag, next_state)) = match_content_open(&self.buf) {
            self.buf.drain(..tag.len());
            self.enter_state(next_state);
            return true;
        }
        if self.buf.starts_with(MESSAGE_MODEL) {
            return self.step_message_model_header(delta);
        }
        let mut tags = BETWEEN_TAGS.iter().filter(|tag| !(self.ignore_eos && **tag == EOS_TOKEN));
        if tags.any(|tag| tag.starts_with(self.buf.as_str())) {
            return false;
        }
        let first_len = self.buf.chars().next().map_or(0, char::len_utf8);
        let cut = self.buf[first_len..].find('<').map_or(self.buf.len(), |i| i + first_len);
        self.emit_content(delta, cut);
        true
    }

    fn step_message_model_header(&mut self, delta: &mut Inkling2Delta) -> bool {
        let header_len = MESSAGE_MODEL.len();
        let rest = &self.buf[header_len..];
        let Some(lt_idx) = rest.find('<') else {
            if rest.len() > MAX_HEADER_NAME_BYTES {
                // Release only `<|message_model|>` so the rule behaves identically whether `<` arrives later or not.
                self.emit_content(delta, header_len);
                return true;
            }
            return false;
        };
        if lt_idx > MAX_HEADER_NAME_BYTES {
            self.emit_content(delta, header_len);
            return true;
        }
        let after = &rest[lt_idx..];
        if let Some((tag, next_state)) = match_content_open(after) {
            self.buf.drain(..header_len + lt_idx + tag.len());
            self.enter_state(next_state);
            return true;
        }
        let may_end = !self.ignore_eos && lt_idx == 0;
        if may_end && after.starts_with(EOS_TOKEN) {
            self.stop_on_eos();
            return false;
        }
        let partial_open = CONTENT_OPEN_TAGS.iter().any(|tag| tag.starts_with(after))
            || (may_end && EOS_TOKEN.starts_with(after))
            || BETWEEN_TAGS.iter().any(|tag| tag.len() > after.len() && tag.starts_with(after));
        if partial_open {
            return false;
        }
        // Not a valid content tag after `<|message_model|><name>`: strip `<|message_model|>` when the prefix
        // is ordinary prose (non-empty and not a plausible tool header name), otherwise keep raw fallback.
        let prefix = &rest[..lt_idx];
        if !prefix.is_empty() && !is_plausible_header_name(prefix) {
            self.buf.drain(..header_len);
            self.emit_content(delta, lt_idx);
        } else {
            self.emit_content(delta, header_len + lt_idx);
        }
        true
    }

    fn step_body(&mut self, delta: &mut Inkling2Delta, is_thinking: bool) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let close_tags = self.body_close_tags();
        if let Some((pos, tag)) = find_earliest(&self.buf, close_tags) {
            if pos > 0 {
                if is_thinking {
                    self.emit_reasoning(delta, pos);
                } else {
                    self.emit_content(delta, pos);
                }
            }
            self.buf.drain(..tag.len());
            if tag == EOS_TOKEN {
                self.stop_on_eos();
                return false;
            }
            self.state = ParserState::Between;
            return true;
        }
        let hold = held_suffix(&self.buf, close_tags);
        let emit_len = self.buf.len() - hold;
        if emit_len > 0 {
            if is_thinking {
                self.emit_reasoning(delta, emit_len);
            } else {
                self.emit_content(delta, emit_len);
            }
        }
        false
    }

    fn step_tool_json(&mut self, delta: &mut Inkling2Delta) -> bool {
        let scan_start = self.tool_scan_from.min(self.buf.len());
        let Some((rel_pos, tag)) = find_earliest(&self.buf[scan_start..], self.body_close_tags()) else {
            let mut next = self.buf.len().saturating_sub(BODY_CLOSE_MAX_LEN - 1);
            while next > 0 && !self.buf.is_char_boundary(next) {
                next -= 1;
            }
            self.tool_scan_from = next;
            return false;
        };
        let pos = scan_start + rel_pos;
        let payload = self.buf[..pos].to_string();
        self.buf.drain(..pos + tag.len());
        self.tool_scan_from = 0;
        self.keep_payload(&payload);
        match parse_tool_call_payload(&payload, &self.forms) {
            Ok((name, arguments)) => self.record_tool_call(delta, name, arguments),
            Err(reason) => self.malformed.push(reason),
        }
        if tag == EOS_TOKEN {
            self.stop_on_eos();
            return false;
        }
        self.state = ParserState::Between;
        true
    }

    fn enter_state(&mut self, next_state: ParserState) {
        if next_state == ParserState::ToolJson {
            self.tool_scan_from = 0;
            self.group_at.get_or_insert(self.content.len());
        }
        self.state = next_state;
    }

    fn stop_on_eos(&mut self) {
        self.buf.clear();
        self.tool_scan_from = 0;
        self.eos_seen = true;
        self.state = ParserState::Stopped;
    }

    fn emit_reasoning(&mut self, delta: &mut Inkling2Delta, len: usize) {
        let piece = &self.buf[..len];
        self.reasoning_content.push_str(piece);
        delta.reasoning_content.push_str(piece);
        self.buf.drain(..len);
    }

    fn emit_content(&mut self, delta: &mut Inkling2Delta, len: usize) {
        let piece: String = self.buf.drain(..len).collect();
        self.keep_content(&piece);
        delta.content.push_str(&piece);
    }

    fn record_tool_call(&mut self, delta: &mut Inkling2Delta, name: String, arguments: String) {
        let index = self.tool_calls.len() as i64;
        let id = new_call_id();

        let mut function = Dict::new();
        function.insert("name".into(), Value::Str(name));
        function.insert("arguments".into(), Value::Str(arguments));

        let mut final_call = Dict::new();
        final_call.insert("id".into(), Value::Str(id.clone()));
        final_call.insert("type".into(), Value::str("function"));
        final_call.insert("function".into(), Value::Dict(function.clone()));
        self.tool_calls.push(Value::Dict(final_call));

        let mut delta_item = Dict::new();
        delta_item.insert("index".into(), Value::Int(index));
        delta_item.insert("id".into(), Value::Str(id));
        delta_item.insert("type".into(), Value::str("function"));
        delta_item.insert("function".into(), Value::Dict(function));
        delta.tool_calls.push(tool_calls_delta(delta_item));
    }
}

fn match_content_open(text: &str) -> Option<(&'static str, ParserState)> {
    if text.starts_with(CONTENT_THINKING) {
        Some((CONTENT_THINKING, ParserState::Thinking))
    } else if text.starts_with(CONTENT_TEXT) {
        Some((CONTENT_TEXT, ParserState::Content))
    } else if text.starts_with(CONTENT_TOOL_ERROR) {
        Some((CONTENT_TOOL_ERROR, ParserState::Content))
    } else if text.starts_with(CONTENT_INVOKE_TOOL_TEXT) {
        Some((CONTENT_INVOKE_TOOL_TEXT, ParserState::Content))
    } else if text.starts_with(CONTENT_INVOKE_TOOL_JSON) {
        Some((CONTENT_INVOKE_TOOL_JSON, ParserState::ToolJson))
    } else {
        None
    }
}

fn find_earliest<'a>(text: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    tags.iter().filter_map(|&tag| text.find(tag).map(|pos| (pos, tag))).min_by_key(|&(pos, _)| pos)
}

fn strict_json_options() -> LoadOptions {
    LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false }
}

fn check_finite_json(value: &Value) -> std::result::Result<(), String> {
    match value {
        Value::Float(f) if !f.is_finite() => Err("non-finite float is not valid JSON".into()),
        Value::List(items) => {
            for item in items {
                check_finite_json(item)?;
            }
            Ok(())
        }
        Value::Dict(map) => {
            for item in map.values() {
                check_finite_json(item)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The argument field of the template, and the names that models take from other APIs.
const ARGUMENT_FIELDS: [&str; 3] = ["args", "arguments", "parameters"];

/// Whether the payload has the form of the template. Another field can hold an argument in the wrong place, which must
/// not get lost, so it makes the payload another form.
fn template_form(obj: &Dict) -> bool {
    obj.iter().all(|(key, value)| match key.as_str() {
        "name" | "args" | "id" => true,
        "type" => value.is_null() || value.as_str() == Some("function"),
        _ => value.is_null(),
    })
}

fn parse_tool_call_payload(payload: &str, forms: &CallForms) -> std::result::Result<(String, String), String> {
    let parsed =
        pyjson::loads_with(payload, strict_json_options()).map_err(|e| format!("invalid tool call JSON: {e}"))?;
    check_finite_json(&parsed)?;
    let Some(obj) = parsed.as_dict() else {
        return Err(format!("tool call JSON must be an object, got {}", parsed.type_name()));
    };
    let (name, args) = match call_object(&parsed, &ARGUMENT_FIELDS) {
        Some((name, args)) if forms.any_for(name) => (name, args),
        _ if template_form(obj) => {
            (obj.get("name").and_then(Value::as_str).unwrap_or(""), obj.get("args").unwrap_or(&Value::Null))
        }
        _ => return Err("tool call JSON has unknown argument fields".into()),
    };
    if name.is_empty() {
        return Err("tool call JSON missing non-empty string field 'name'".into());
    }
    let text = args.as_str().filter(|_| forms.any_for(name)).map(pystr::strip);
    let args = match (args, text) {
        (Value::Null, _) | (_, Some("")) => Value::Dict(Dict::new()),
        (_, Some(text)) => {
            pyjson::loads_with(text, strict_json_options()).map_err(|e| format!("invalid tool call JSON: {e}"))?
        }
        (args, None) => args.clone(),
    };
    check_finite_json(&args)?;
    if args.as_dict().is_none() {
        return Err(format!("tool call JSON field 'args' must be an object, got {}", args.type_name()));
    }
    let args = pyjson::dumps_compact(&args).map_err(|e| format!("tool call args dump failed: {e}"))?;
    Ok((name.to_string(), args))
}
