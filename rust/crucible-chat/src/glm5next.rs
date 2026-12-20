//! GLM-5.3-Flash (`glm5_next` / `Glm5NextForConditionalGeneration`) chat template preparation,
//! multimodal special token constants, and chunk-split invariant streaming `<think>` + `<tool_call>` parser.
//!
//! Verified against `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw` (`config.json`, `tokenizer_config.json`,
//! and `chat_template.jinja`):
//! - Model types: `glm5_next`, `glm5_next_text`, `glm5_next_vision`.
//! - Vocabulary size: `154880`; EOS token IDs: `[154820, 154827, 154829]`; pad token ID: `154820`.
//! - Prompt markers: `[gMASK]<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`.
//! - Multimodal markers: `<|begin_of_image|>` (`154830`), image pad (`154854`), `<|end_of_image|>` (`154831`),
//!   `<|begin_of_video|>` (`154832`), video pad (`154855`), `<|end_of_video|>` (`154833`).
//! - Reasoning and tool-call format: `<think>...</think>` and
//!   `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...</tool_call>`.
use crate::pyjson::{self, DumpOptions, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::frame::{json_end, skip, Definitions};
use crate::tools::output::{argument_value, call_value, pass_name, tool_calls_delta, unchecked, Soft};
use crate::tools::schema::{matches, resolve, WorkBudget};
use crate::tools::{dict_get, held_suffix, malformed, new_call_id, ToolResult, EMPTY_DICT};
use crate::value::{Dict, Value};
use crate::{Error, Result};

pub const MODEL_TYPE: &str = "glm5_next";
pub const TEXT_MODEL_TYPE: &str = "glm5_next_text";
pub const VISION_MODEL_TYPE: &str = "glm5_next_vision";
pub const ARCHITECTURE: &str = "Glm5NextForConditionalGeneration";

pub const VOCAB_SIZE: usize = 154_880;
pub const PAD_TOKEN_ID: u32 = 154_820;
pub const EOS_TOKEN_IDS: [u32; 3] = [154_820, 154_827, 154_829];

pub const IMAGE_START_TOKEN_ID: u32 = 154_830;
pub const IMAGE_END_TOKEN_ID: u32 = 154_831;
pub const VIDEO_START_TOKEN_ID: u32 = 154_832;
pub const VIDEO_END_TOKEN_ID: u32 = 154_833;
pub const IMAGE_TOKEN_ID: u32 = 154_854;
pub const VIDEO_TOKEN_ID: u32 = 154_855;

pub const ENDOFTEXT_TOKEN: &str = "<|endoftext|>";
pub const GMASK_TOKEN: &str = "[gMASK]";
pub const SOP_TOKEN: &str = "<sop>";
pub const EOP_TOKEN: &str = "<eop>";
pub const SYSTEM_TOKEN: &str = "<|system|>";
pub const USER_TOKEN: &str = "<|user|>";
pub const ASSISTANT_TOKEN: &str = "<|assistant|>";
pub const OBSERVATION_TOKEN: &str = "<|observation|>";
pub const BEGIN_OF_IMAGE: &str = "<|begin_of_image|>";
pub const END_OF_IMAGE: &str = "<|end_of_image|>";
pub const IMAGE_PLACEHOLDER: &str = "<|image|>";
pub const BEGIN_OF_VIDEO: &str = "<|begin_of_video|>";
pub const END_OF_VIDEO: &str = "<|end_of_video|>";
pub const VIDEO_PLACEHOLDER: &str = "<|video|>";

pub const THINK_START: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const TOOL_CALL_START: &str = "<tool_call>";
pub const TOOL_CALL_END: &str = "</tool_call>";
pub const ARG_KEY_START: &str = "<arg_key>";
pub const ARG_KEY_END: &str = "</arg_key>";
pub const ARG_VALUE_START: &str = "<arg_value>";
pub const ARG_VALUE_END: &str = "</arg_value>";
pub const TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOOL_RESPONSE_END: &str = "</tool_response>";

const STOP_TAGS: [&str; 3] = [ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];
const THINK_DELIMS: [&str; 4] = [THINK_END, ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];
const CONTENT_DELIMS: [&str; 5] = [TOOL_CALL_START, THINK_START, ENDOFTEXT_TOKEN, USER_TOKEN, OBSERVATION_TOKEN];

/// GLM emits both raw text and JSON. A tag in a JSON string is data. If the
/// apparent JSON never closes, EOF disambiguates raw text such as an unmatched quote.
fn value_end(raw: &str, eof: bool) -> Option<(usize, bool)> {
    let first = raw.find(ARG_VALUE_END)?;
    let plain = Some((first, false));
    let start = skip(raw, 0);
    if !matches!(raw.as_bytes().get(start), Some(b'{' | b'[' | b'"')) {
        return plain;
    }
    let Some(end) = json_end(raw, start) else { return if eof { plain } else { None } };
    let close = skip(raw, end);
    if !raw[close..].starts_with(ARG_VALUE_END) {
        return if !eof && ARG_VALUE_END.starts_with(&raw[close..]) { None } else { plain };
    }
    // Two raw fragments can look like one JSON value. Do not read past a
    // new argument after either delimiter, even if the first value was cut.
    let boundary = raw[..close].find(TOOL_CALL_END).map_or(first, |end| first.min(end));
    if boundary == close {
        return plain;
    }
    let next_argument = raw[boundary..close].split(ARG_KEY_START).skip(1).any(|arg| {
        arg.split_once(ARG_KEY_END).is_some_and(|(_, tail)| pystr::lstrip(tail).starts_with(ARG_VALUE_START))
    });
    if next_argument {
        return plain;
    }
    if pyjson::loads(&raw[start..end]).is_ok() {
        Some((close, true))
    } else {
        plain
    }
}

pub(crate) fn call_end(body: &str, eof: bool) -> Option<usize> {
    let mut cursor = 0;
    let mut end = body.find(TOOL_CALL_END)?;
    while let Some(open) = body[cursor..end].find(ARG_VALUE_START) {
        let start = cursor + open + ARG_VALUE_START.len();
        let (len, json) = value_end(&body[start..], eof)?;
        let close = start + len;
        // A missing raw terminator must not consume the next call's value.
        if !json && close > end && body[end..close].contains(TOOL_CALL_START) {
            return Some(end);
        }
        cursor = close + ARG_VALUE_END.len();
        if cursor > end {
            end = cursor + body[cursor..].find(TOOL_CALL_END)?;
        }
    }
    Some(end)
}

/// True when `model_type` identifies a GLM-5.3-Flash (`glm5_next` or `glm5_next_text`) checkpoint.
pub fn is_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

/// Map `RenderOptions` thinking switch and effort string to the effort value expected by
/// GLM-5.3-Flash's `chat_template.jinja` (`"low"`, `"high"`, or `"max"`).
pub fn map_reasoning_effort(enable_thinking: bool, effort_word: Option<&str>, reasoning_effort: &str) -> Result<Value> {
    let raw = effort_word.unwrap_or(reasoning_effort).trim();
    let mapped = match raw {
        "" | "xhigh" | "max" => "max",
        "medium" | "high" => "high",
        "none" | "minimal" | "off" | "low" => "low",
        other => return Err(Error::Value(format!("Unknown reasoning_effort: {other}"))),
    };
    if !enable_thinking {
        return Ok(Value::str("low"));
    }
    Ok(Value::str(mapped))
}

fn strict_json_options() -> LoadOptions {
    LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: true }
}

fn check_finite_json(value: &Value) -> std::result::Result<(), String> {
    match value {
        Value::Float(f) if !f.is_finite() => Err("tool call arguments must contain only finite JSON numbers".into()),
        Value::List(items) => {
            for item in items {
                check_finite_json(item)?;
            }
            Ok(())
        }
        Value::Dict(map) => {
            for (_, v) in map {
                check_finite_json(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Return a copy of `messages` ready for GLM-5.3-Flash's `chat_template.jinja`:
/// - Parses OpenAI assistant `tool_calls[].function.arguments` JSON strings into `Value::Dict` objects
///   (required by `_args.items()` in `chat_template.jinja`).
/// - When `vision_enabled` is true, rewrites `image`/`image_url` content parts into
///   `<|begin_of_image|><|image|><|end_of_image|>` text parts so the multimodal image token (`154854`)
///   reaches the tokenizer instead of the text-only `<reminder>` fallback.
pub fn canonicalize_messages(messages: &[Value], vision_enabled: bool) -> Result<Vec<Value>> {
    messages.iter().map(|m| canonicalize_message(m, vision_enabled)).collect()
}

fn canonicalize_message(message: &Value, vision_enabled: bool) -> Result<Value> {
    let Some(map) = message.as_dict() else {
        return Ok(message.clone());
    };
    let role = map.get("role").and_then(Value::as_str);
    let mut out = map.clone();
    let mut changed = false;

    if role == Some("assistant") {
        if let Some(Value::List(calls)) = map.get("tool_calls") {
            let mut new_calls = Vec::with_capacity(calls.len());
            for tc in calls {
                new_calls.push(canonicalize_tool_call(tc)?);
            }
            out.insert("tool_calls".into(), Value::List(new_calls));
            changed = true;
        }
    }

    if vision_enabled {
        if let Some(Value::List(parts)) = map.get("content") {
            let mut new_parts = Vec::with_capacity(parts.len());
            let mut parts_changed = false;
            for item in parts {
                if let Some(item_map) = item.as_dict() {
                    match item_map.get("type").and_then(Value::as_str) {
                        Some("image" | "image_url") => {
                            let mut text_part = Dict::new();
                            text_part.insert("type".into(), Value::str("text"));
                            text_part.insert(
                                "text".into(),
                                Value::Str(format!("{BEGIN_OF_IMAGE}{IMAGE_PLACEHOLDER}{END_OF_IMAGE}")),
                            );
                            new_parts.push(Value::Dict(text_part));
                            parts_changed = true;
                            continue;
                        }
                        Some("video" | "video_url") => {
                            let mut text_part = Dict::new();
                            text_part.insert("type".into(), Value::str("text"));
                            text_part.insert(
                                "text".into(),
                                Value::Str(format!("{BEGIN_OF_VIDEO}{VIDEO_PLACEHOLDER}{END_OF_VIDEO}")),
                            );
                            new_parts.push(Value::Dict(text_part));
                            parts_changed = true;
                            continue;
                        }
                        _ => {}
                    }
                }
                new_parts.push(item.clone());
            }
            if parts_changed {
                out.insert("content".into(), Value::List(new_parts));
                changed = true;
            }
        }
    }

    if changed { Ok(Value::Dict(out)) } else { Ok(message.clone()) }
}

fn canonicalize_tool_call(tc: &Value) -> Result<Value> {
    let Some(tc_map) = tc.as_dict() else {
        return Ok(tc.clone());
    };
    let Some(Value::Dict(fn_map)) = tc_map.get("function") else {
        return Ok(tc.clone());
    };
    let Some(raw_args) = fn_map.get("arguments") else {
        return Ok(tc.clone());
    };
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

/// Parsed `<tool_call>` function name and raw `(key, value)` pairs.
pub type RawToolCall<'a> = (&'a str, Vec<(&'a str, &'a str)>);

/// Split `<tool_call>` inner body `{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value>...`
/// into `(name, [(key, raw_value)])`.
pub fn split_tool_call_body(body: &str) -> std::result::Result<RawToolCall<'_>, String> {
    let body = pystr::strip(body);
    let (name_raw, mut rest) = match body.find(ARG_KEY_START) {
        Some(idx) => (&body[..idx], &body[idx..]),
        None => (body, ""),
    };
    let name = pystr::strip(name_raw);
    if name.is_empty() {
        return Err("missing function name inside <tool_call>".into());
    }
    let mut pairs = Vec::new();
    while !rest.is_empty() {
        rest = pystr::lstrip(rest);
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with(ARG_KEY_START) {
            return Err("unexpected text between <arg_key> tags inside <tool_call>".into());
        }
        let after_key_open = &rest[ARG_KEY_START.len()..];
        let Some(key_end) = after_key_open.find(ARG_KEY_END) else {
            return Err("missing </arg_key> inside <tool_call>".into());
        };
        let key = &after_key_open[..key_end];
        let after_key = pystr::lstrip(&after_key_open[key_end + ARG_KEY_END.len()..]);
        if !after_key.starts_with(ARG_VALUE_START) {
            return Err("missing <arg_value> after </arg_key> inside <tool_call>".into());
        }
        let after_val_open = &after_key[ARG_VALUE_START.len()..];
        let Some((val_end, _)) = value_end(after_val_open, true) else {
            return Err("missing </arg_value> inside <tool_call>".into());
        };
        let raw_val = &after_val_open[..val_end];
        pairs.push((key, raw_val));
        rest = &after_val_open[val_end + ARG_VALUE_END.len()..];
    }
    Ok((name, pairs))
}

/// Schema-aware parser for `ToolOutput(Flavor::Glm5Next)` inside `crucible-server`.
pub fn parse_glm5next_function(
    block: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let (name, pairs) = split_tool_call_body(block).map_err(|msg| malformed(&msg, "parameter_tag"))?;
    let definition = definitions.get(name);
    let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
    let mut soft = if strict { None } else { soft };
    if definition.is_none() {
        if pass_name(name) {
            unchecked(&mut soft, "unknown_function", "the function is not advertised.")?;
        } else {
            unchecked(&mut None, "unknown_function", "the function is not advertised.")?;
        }
    }
    let root = match definition {
        Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
        None => &EMPTY_DICT,
    };
    let resolved = resolve(root, root, 0, b)?;
    let properties = match resolved {
        Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
        _ => &EMPTY_DICT,
    };
    let first = soft.as_ref().map_or(0, |s| s.len());
    let mut args = Dict::new();
    for (key, raw) in pairs {
        if args.contains_key(key) {
            return Err(malformed(&format!("duplicate argument {key:?}."), "duplicate_parameter"));
        }
        let schema = dict_get(properties, key, &EMPTY_DICT)?;
        // argument_value strips one framing newline at each end (Qwen form); wrap GLM-5 values so
        // intentional leading or trailing newlines inside <arg_value>...</arg_value> are preserved verbatim.
        let value = argument_value(&format!("\n{raw}\n"), schema, root, b, soft.as_deref_mut(), whole)?;
        args.insert(key.to_string(), value);
    }
    if !matches(&Value::Dict(args.clone()), root, root, b)? && soft.as_ref().is_none_or(|s| s.len() == first) {
        unchecked(&mut soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
    }
    call_value(new_call_id(), name, &args)
}

fn coerce_unschematized_arg(raw: &str) -> Value {
    let trimmed = pystr::strip(raw);
    if trimmed.is_empty() {
        return Value::Str(raw.to_string());
    }
    match pyjson::loads_with(trimmed, strict_json_options()) {
        Ok(v) if check_finite_json(&v).is_ok() => v,
        _ => Value::Str(raw.to_string()),
    }
}

fn parse_unschematized_call(body: &str) -> std::result::Result<(String, String), String> {
    let (name, pairs) = split_tool_call_body(body)?;
    let mut args = Dict::new();
    for (k, raw_v) in pairs {
        if args.contains_key(k) {
            return Err(format!("duplicate argument {k:?} inside <tool_call>"));
        }
        args.insert(k.to_string(), coerce_unschematized_arg(raw_v));
    }
    let json = pyjson::dumps_with(&Value::Dict(args), &DumpOptions::compact()).map_err(|e| e.to_string())?;
    Ok((name.to_string(), json))
}

/// Incremental deltas emitted by one `feed` or `feed_token` call on [`Glm5NextStreamParser`].
#[derive(Clone, Debug, Default)]
pub struct Glm5NextDelta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, "id": ..., "type": "function", "function": ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// Final accumulated result returned by [`Glm5NextStreamParser::finish`].
#[derive(Clone, Debug)]
pub struct Glm5NextFinished {
    pub reasoning_content: String,
    pub content: String,
    /// Final OpenAI assistant `tool_calls` array entries (`{"id": ..., "type": "function", "function": ...}`).
    pub tool_calls: Vec<Value>,
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    pub malformed: Vec<String>,
    pub finish_reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Thinking,
    Content,
    ToolCall,
    Stopped,
}

/// Incremental, chunk-split invariant streaming parser for GLM-5.3-Flash assistant outputs
/// (`<think>...</think>` reasoning + `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`).
#[derive(Clone, Debug)]
pub struct Glm5NextStreamParser {
    state: ParserState,
    eos_seen: bool,
    finish_reason: Option<String>,
    buf: String,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<Value>,
    malformed: Vec<String>,
}

impl Default for Glm5NextStreamParser {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Glm5NextStreamParser {
    /// Create a new streaming parser. Pass `starts_in_thinking = true` when the generation prompt ended with
    /// `<|assistant|><think>` (the default in GLM-5.3-Flash's `chat_template.jinja`).
    pub fn new(starts_in_thinking: bool) -> Self {
        Glm5NextStreamParser {
            state: if starts_in_thinking { ParserState::Thinking } else { ParserState::Content },
            eos_seen: false,
            finish_reason: None,
            buf: String::new(),
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            malformed: Vec::new(),
        }
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    pub fn feed(&mut self, text: &str) -> Glm5NextDelta {
        self.feed_token(None, text)
    }

    pub fn feed_token(&mut self, token_id: Option<u32>, text: &str) -> Glm5NextDelta {
        let mut delta = Glm5NextDelta::default();
        if self.state == ParserState::Stopped {
            return delta;
        }
        self.buf.push_str(text);
        if let Some(id) = token_id {
            if EOS_TOKEN_IDS.contains(&id) && !STOP_TAGS.iter().any(|t| text.contains(t)) {
                self.buf.push_str(ENDOFTEXT_TOKEN);
            }
        }
        self.pump(&mut delta, false);
        delta
    }

    pub fn finish(&mut self, upstream_reason: &str) -> Glm5NextFinished {
        let mut tail = Glm5NextDelta::default();
        if self.finish_reason.is_none() {
            self.pump(&mut tail, true);
            let remaining = std::mem::take(&mut self.buf);
            match self.state {
                ParserState::Thinking if !remaining.is_empty() => {
                    self.reasoning_content.push_str(&remaining);
                    tail.reasoning_content.push_str(&remaining);
                }
                ParserState::Content if !remaining.is_empty() => {
                    self.content.push_str(&remaining);
                    tail.content.push_str(&remaining);
                }
                ParserState::ToolCall => {
                    // Always diagnose an open <tool_call> at EOF even when zero body bytes followed it.
                    self.malformed.push("unterminated <tool_call> block at end of generation".into());
                }
                ParserState::Thinking | ParserState::Content | ParserState::Stopped => {}
            }
            self.state = ParserState::Stopped;
            let reason = if !self.tool_calls.is_empty() && matches!(upstream_reason, "stop" | "eos" | "") {
                "tool_calls".to_string()
            } else if upstream_reason.is_empty() || upstream_reason == "eos" {
                "stop".to_string()
            } else {
                upstream_reason.to_string()
            };
            self.finish_reason = Some(reason);
        }
        Glm5NextFinished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            tail_reasoning_content: tail.reasoning_content,
            tail_content: tail.content,
            tail_tool_calls: tail.tool_calls,
            malformed: self.malformed.clone(),
            finish_reason: self.finish_reason.clone().unwrap_or_else(|| "stop".into()),
        }
    }

    fn earliest_tag<'a>(haystack: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
        let mut best: Option<(usize, &'a str)> = None;
        for &tag in tags {
            if let Some(pos) = haystack.find(tag) {
                if best.is_none_or(|(bpos, _)| pos < bpos) {
                    best = Some((pos, tag));
                }
            }
        }
        best
    }

    fn pump(&mut self, delta: &mut Glm5NextDelta, eof: bool) {
        loop {
            match self.state {
                ParserState::Stopped => return,
                ParserState::Thinking => {
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, &THINK_DELIMS) {
                        if pos > 0 {
                            let chunk = &self.buf[..pos];
                            self.reasoning_content.push_str(chunk);
                            delta.reasoning_content.push_str(chunk);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == THINK_END {
                            self.state = ParserState::Content;
                            continue;
                        }
                        self.eos_seen = true;
                        self.buf.clear();
                        self.state = ParserState::Stopped;
                        return;
                    }
                    let keep = held_suffix(&self.buf, &THINK_DELIMS);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        let chunk = &self.buf[..emit];
                        self.reasoning_content.push_str(chunk);
                        delta.reasoning_content.push_str(chunk);
                        self.buf.drain(..emit);
                    }
                    return;
                }
                ParserState::Content => {
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, &CONTENT_DELIMS) {
                        if pos > 0 {
                            let chunk = &self.buf[..pos];
                            self.content.push_str(chunk);
                            delta.content.push_str(chunk);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TOOL_CALL_START {
                            self.state = ParserState::ToolCall;
                            continue;
                        }
                        if tag == THINK_START {
                            self.state = ParserState::Thinking;
                            continue;
                        }
                        self.eos_seen = true;
                        self.buf.clear();
                        self.state = ParserState::Stopped;
                        return;
                    }
                    let keep = held_suffix(&self.buf, &CONTENT_DELIMS);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        let chunk = &self.buf[..emit];
                        self.content.push_str(chunk);
                        delta.content.push_str(chunk);
                        self.buf.drain(..emit);
                    }
                    return;
                }
                ParserState::ToolCall => {
                    let stop = Self::earliest_tag(&self.buf, &STOP_TAGS);
                    let body = stop.map_or(self.buf.as_str(), |(pos, _)| &self.buf[..pos]);
                    let end = call_end(body, eof || stop.is_some()).map(|i| (i, TOOL_CALL_END));
                    if let Some((pos, tag)) = stop.into_iter().chain(end).min_by_key(|(i, _)| *i) {
                        let body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + tag.len());
                        if tag == TOOL_CALL_END {
                            self.record_tool_call(&body, delta);
                            self.state = ParserState::Content;
                            continue;
                        }
                        self.malformed.push("unterminated <tool_call> before end-of-turn token".into());
                        self.eos_seen = true;
                        self.buf.clear();
                        self.state = ParserState::Stopped;
                        return;
                    }
                    return;
                }
            }
        }
    }

    fn record_tool_call(&mut self, body: &str, delta: &mut Glm5NextDelta) {
        match parse_unschematized_call(body) {
            Ok((name, args_json)) => {
                let index = self.tool_calls.len() as i64;
                let id = new_call_id();
                let mut func = Dict::new();
                func.insert("name".into(), Value::Str(name));
                func.insert("arguments".into(), Value::Str(args_json));

                let mut entry = Dict::new();
                entry.insert("id".into(), Value::Str(id.clone()));
                entry.insert("type".into(), Value::str("function"));
                entry.insert("function".into(), Value::Dict(func.clone()));
                self.tool_calls.push(Value::Dict(entry));

                let mut item = Dict::new();
                item.insert("index".into(), Value::Int(index));
                item.insert("id".into(), Value::Str(id));
                item.insert("type".into(), Value::str("function"));
                item.insert("function".into(), Value::Dict(func));
                delta.tool_calls.push(tool_calls_delta(item));
            }
            Err(err) => {
                self.malformed.push(err);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_glm5next_model_types_and_constants() {
        assert!(is_model_type(Some("glm5_next")));
        assert!(is_model_type(Some("glm5_next_text")));
        assert!(!is_model_type(Some("glm5_next_vision")));
        assert!(!is_model_type(Some("qwen4_moe")));
        assert!(!is_model_type(None));
        assert_eq!(EOS_TOKEN_IDS, [154_820, 154_827, 154_829]);
        assert_eq!(IMAGE_TOKEN_ID, 154_854);
        assert_eq!(VIDEO_TOKEN_ID, 154_855);
    }
}
