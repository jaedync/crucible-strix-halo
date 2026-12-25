//! Meta Muse-Glimmer-1.5-30B (`muse_glimmer` / `muse_glimmer_text`) chat template preparation,
//! special token constants, ATEM XML tool-call renderer/parser, and streaming output parser.
//!
//! Verified against `meta-models/Muse-Glimmer-1.5-30B` (`config.json`, `tokenizer_config.json`,
//! `generation_config.json`, and `chat_template.jinja`):
//! - Model types: `muse_glimmer`, `muse_glimmer_text`.
//! - Vocabulary size: `202048`; BOS `200000` (`<|begin_of_text|>`), EOS `[200001, 200008]`
//!   (`<|end_of_text|>`, `<|eot|>`), EOM `200007` (`<|eom|>`), pad `200018` (`<|finetune_right_pad|>`),
//!   DFlash2 mask `201818`.
//! - Reasoning effort ladder: `low` (8), `medium` (32), `high` (256), `xhigh` (512; default).
//! - Recipient framing: `<|start|>assistant to=self|commentary|user|<tool_name><|message|>...<|eom|>/<|eot|>`.
//! - Tool calls: ATEM XML `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">...</atem:parameter></atem:invoke></atem:function_calls>`.
use crate::pyjson::{self, DumpOptions, Duplicates, LoadOptions};
use crate::pystr;
use crate::tools::output::tool_calls_delta;
use crate::tools::{held_suffix, new_call_id};
use crate::value::{Dict, Value};
use crate::{Error, Result};
use regex::Regex;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::sync::{LazyLock, Mutex, PoisonError};

pub const MODEL_TYPE: &str = "muse_glimmer";
pub const TEXT_MODEL_TYPE: &str = "muse_glimmer_text";
pub const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";

pub const VOCAB_SIZE: usize = 202_048;

pub const BOS_TOKEN: &str = "<|begin_of_text|>";
pub const BOS_TOKEN_ID: u32 = 200_000;

pub const EOS_TOKEN: &str = "<|end_of_text|>";
pub const EOS_TOKEN_ID: u32 = 200_001;

pub const EOM_TOKEN: &str = "<|eom|>";
pub const EOM_TOKEN_ID: u32 = 200_007;

pub const EOT_TOKEN: &str = "<|eot|>";
pub const EOT_TOKEN_ID: u32 = 200_008;

pub const PAD_TOKEN: &str = "<|finetune_right_pad|>";
pub const PAD_TOKEN_ID: u32 = 200_018;

pub const START_TOKEN: &str = "<|start|>";
pub const START_TOKEN_ID: u32 = 200_022;

pub const MESSAGE_TOKEN: &str = "<|message|>";
pub const MESSAGE_TOKEN_ID: u32 = 200_023;

pub const IMAGE_START_TOKEN: &str = "<|image_start|>";
pub const IMAGE_START_TOKEN_ID: u32 = 200_080;

pub const IMAGE_END_TOKEN: &str = "<|image_end|>";
pub const IMAGE_END_TOKEN_ID: u32 = 200_081;

pub const VID_START_TOKEN: &str = "<|vid_start|>";
pub const VID_START_TOKEN_ID: u32 = 200_082;

pub const VID_END_TOKEN: &str = "<|vid_end|>";
pub const VID_END_TOKEN_ID: u32 = 200_083;

pub const IMAGE_TOKEN: &str = "<|image|>";
pub const IMAGE_TOKEN_ID: u32 = 200_090;

pub const VIDEO_TOKEN: &str = "<|video|>";
pub const VIDEO_TOKEN_ID: u32 = 200_091;

pub const PATCH_TOKEN: &str = "<|patch|>";
pub const PATCH_TOKEN_ID: u32 = 200_092;

pub const MASK_TOKEN_ID: u32 = 201_818;

pub const STOP_TOKEN_IDS: [u32; 2] = [EOS_TOKEN_ID, EOT_TOKEN_ID];

pub const ATEM_CALLS_OPEN: &str = "<atem:function_calls>";
pub const ATEM_CALLS_CLOSE: &str = "</atem:function_calls>";
pub const ATEM_INVOKE_CLOSE: &str = "</atem:invoke>";
pub const ATEM_PARAM_CLOSE: &str = "</atem:parameter>";

pub const UNTERMINATED_CALL: &str = "unterminated ATEM tool call block";

/// Known Muse-Glimmer special tokens and their exact vocabulary IDs from `tokenizer_config.json`.
pub const SPECIAL_IDS: [(&str, u32); 14] = [
    (BOS_TOKEN, BOS_TOKEN_ID),
    (EOS_TOKEN, EOS_TOKEN_ID),
    (EOM_TOKEN, EOM_TOKEN_ID),
    (EOT_TOKEN, EOT_TOKEN_ID),
    (PAD_TOKEN, PAD_TOKEN_ID),
    (START_TOKEN, START_TOKEN_ID),
    (MESSAGE_TOKEN, MESSAGE_TOKEN_ID),
    (IMAGE_START_TOKEN, IMAGE_START_TOKEN_ID),
    (IMAGE_END_TOKEN, IMAGE_END_TOKEN_ID),
    (VID_START_TOKEN, VID_START_TOKEN_ID),
    (VID_END_TOKEN, VID_END_TOKEN_ID),
    (IMAGE_TOKEN, IMAGE_TOKEN_ID),
    (VIDEO_TOKEN, VIDEO_TOKEN_ID),
    (PATCH_TOKEN, PATCH_TOKEN_ID),
];

/// Upstream `reasoning_effort` ladder from `chat_template.jinja`.
pub const EFFORT_MAP: [(&str, i64); 4] = [("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512)];
pub const DEFAULT_REASONING_EFFORT: &str = "xhigh";

const START_ASSISTANT: &str = "<|start|>assistant";
const MAX_HEADER_BYTES: usize = 256;

const BETWEEN_PREFIX_TAGS: [&str; 7] =
    [EOS_TOKEN, EOT_TOKEN, EOM_TOKEN, START_ASSISTANT, " to=", "to=", ATEM_CALLS_OPEN];

const SEGMENT_CLOSE_TAGS: [&str; 4] = [EOM_TOKEN, EOT_TOKEN, EOS_TOKEN, START_ASSISTANT];
const SEGMENT_CLOSE_MAX_LEN: usize = START_ASSISTANT.len();

static INVOKE_OPEN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"<atem:invoke\b[^>]*?\bname=(?:"([^"]*)"|'([^']*)')[^>]*>"#).expect("invoke regex"));

static PARAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?s)<atem:parameter\b[^>]*?\bname=(?:"([^"]*)"|'([^']*)')[^>]*>(.*?)</atem:parameter>"#)
        .expect("param regex")
});

/// Return true if `model_type` identifies Muse-Glimmer.
pub fn is_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

/// Look up a Muse-Glimmer special token's vocabulary ID.
pub fn special_token_id(token: &str) -> Option<u32> {
    SPECIAL_IDS.iter().find_map(|&(name, id)| (name == token).then_some(id))
}

/// Map Crucible `enable_thinking`, optional client `effort_word`, and default `reasoning_effort`
/// onto Muse-Glimmer's validated `reasoning_effort` string (`low | medium | high | xhigh`).
pub fn map_reasoning_effort(enable_thinking: bool, effort_word: Option<&str>, reasoning_effort: &str) -> Result<Value> {
    let raw = effort_word.unwrap_or(reasoning_effort).trim();
    if raw.is_empty() {
        return Ok(Value::str(if enable_thinking { DEFAULT_REASONING_EFFORT } else { "low" }));
    }
    let normalized = match raw {
        "low" | "medium" | "high" | "xhigh" => raw,
        "max" => "xhigh",
        "none" | "off" | "minimal" if !enable_thinking => "low",
        other => {
            return Err(Error::Value(format!(
                "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."
            )));
        }
    };
    if !enable_thinking && effort_word.is_none() {
        return Ok(Value::str("low"));
    }
    Ok(Value::str(normalized))
}

/// Return a copy of `messages` with assistant `tool_calls[].function.arguments` JSON strings parsed
/// into `Value::Dict` objects, as required by Muse-Glimmer's `chat_template.jinja`. A reply that this process returned
/// becomes the messages that the model wrote (see `MuseGlimmerStreamParser::remember_frames`).
pub fn canonicalize_messages(messages: &[Value]) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        out.extend(split_frames(canonicalize_message(message)?));
    }
    Ok(out)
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

fn esc_control(text: &str) -> String {
    text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

fn esc_attr(text: &str) -> String {
    esc_control(text)
        .replace(['\r', '\n'], " ")
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn unescape_xml_attr(text: &str) -> String {
    text.replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

/// Render one tool call into an ATEM XML block matching `chat_template.jinja`'s `render_atem` macro.
pub fn render_atem_tool_call(name: &str, arguments: &Dict) -> Result<String> {
    let mut out = String::new();
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"");
    out.push_str(&esc_attr(name));
    out.push_str("\">\n");
    for (k, v) in arguments {
        out.push_str("<atem:parameter name=\"");
        out.push_str(&esc_attr(k));
        out.push_str("\">");
        match v {
            Value::Bool(true) => out.push_str("true"),
            Value::Bool(false) => out.push_str("false"),
            Value::Null => out.push_str("null"),
            Value::Dict(_) | Value::List(_) => {
                check_finite_json(v).map_err(Error::Value)?;
                let dumped = pyjson::dumps_with(v, &DumpOptions::python(false))
                    .map_err(|e| Error::Value(e.to_string()))?;
                out.push_str(&esc_control(&dumped));
            }
            Value::Str(s) => out.push_str(&esc_control(s)),
            Value::Int(i) => out.push_str(&i.to_string()),
            Value::Big(s) => out.push_str(&esc_control(s)),
            Value::Float(f) => {
                if !f.is_finite() {
                    return Err(Error::Value("non-finite float is not valid JSON".into()));
                }
                let s = crate::qwen4::py_str(v);
                out.push_str(&esc_control(&s));
            }
        }
        out.push_str("</atem:parameter>\n");
    }
    out.push_str("</atem:invoke>\n</atem:function_calls>");
    Ok(out)
}

/// Decode one ATEM parameter value following `tokenizer_config.json`'s `json` value parser
/// (`allow_non_json: true, strip: false`). Leading or trailing whitespace stays raw string text.
fn decode_atem_value(raw: &str) -> Value {
    if raw.is_empty() || raw != raw.trim() {
        return Value::Str(raw.to_string());
    }
    match pyjson::loads_with(raw, strict_json_options()) {
        Ok(v) if check_finite_json(&v).is_ok() => v,
        _ => Value::Str(raw.to_string()),
    }
}

/// Parse one or more `<atem:invoke name="...">...</atem:invoke>` tool calls from an ATEM payload.
/// Returns `(name, compact_json_arguments)` pairs, or an explicit error string on malformed XML.
pub fn parse_atem_invokes(payload: &str) -> std::result::Result<Vec<(String, String)>, String> {
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err("empty ATEM tool call block".into());
    }
    if let Some(open_pos) = trimmed.find(ATEM_CALLS_OPEN) {
        if trimmed[open_pos + ATEM_CALLS_OPEN.len()..].find(ATEM_CALLS_CLOSE).is_none() {
            return Err(UNTERMINATED_CALL.into());
        }
    }

    let mut calls = Vec::new();
    let mut cursor = 0usize;
    while let Some(m) = INVOKE_OPEN_RE.find_at(trimmed, cursor) {
        let caps = INVOKE_OPEN_RE
            .captures(&trimmed[m.start()..m.end()])
            .ok_or_else(|| "malformed <atem:invoke> opening tag".to_string())?;
        let raw_name = caps.get(1).or_else(|| caps.get(2)).map_or("", |c| c.as_str());
        let name = unescape_xml_attr(raw_name);
        if name.trim().is_empty() {
            return Err("ATEM <atem:invoke> missing non-empty name attribute".into());
        }
        let body_start = m.end();
        let Some(rel_close) = trimmed[body_start..].find(ATEM_INVOKE_CLOSE) else {
            return Err(UNTERMINATED_CALL.into());
        };
        let body = &trimmed[body_start..body_start + rel_close];
        // Guard against an unclosed <atem:parameter ...> tag inside this invoke block.
        let mut param_count = 0usize;
        let mut args = Dict::new();
        for pcaps in PARAM_RE.captures_iter(body) {
            let raw_key = pcaps.get(1).or_else(|| pcaps.get(2)).map_or("", |c| c.as_str());
            let key = unescape_xml_attr(raw_key);
            if key.is_empty() {
                return Err("ATEM <atem:parameter> missing non-empty name attribute".into());
            }
            let raw_val = pcaps.get(3).map_or("", |c| c.as_str());
            args.insert(key, decode_atem_value(raw_val));
            param_count += 1;
        }
        let open_param_tags = body.matches("<atem:parameter").count();
        if open_param_tags != param_count {
            return Err("malformed or unterminated <atem:parameter> block".into());
        }
        let args_json =
            pyjson::dumps_compact(&Value::Dict(args)).map_err(|e| format!("tool call args dump failed: {e}"))?;
        calls.push((name, args_json));
        cursor = body_start + rel_close + ATEM_INVOKE_CLOSE.len();
    }

    if trimmed.matches("<atem:invoke").count() != calls.len() {
        return Err("malformed or incomplete <atem:invoke> block".into());
    }
    if calls.is_empty() {
        return Err("missing <atem:invoke> block in tool call segment".into());
    }
    Ok(calls)
}

/// One content message of a reply: the byte of the joined content where it starts, and its recipient.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Frame {
    start: usize,
    commentary: bool,
}

/// The message frames of the last replies. A chat API returns one content string, which loses them. The key is a digest,
/// so no reply text stays here, and only a request with the exact reply finds an entry.
#[derive(Default)]
struct FrameMemory {
    by_reply: HashMap<[u8; 32], Vec<Frame>>,
    oldest: VecDeque<[u8; 32]>,
}

const MAX_FRAMED_REPLIES: usize = 4096;
static FRAMES: LazyLock<Mutex<FrameMemory>> = LazyLock::new(Mutex::default);

impl FrameMemory {
    fn insert(&mut self, reply: &str, frames: Vec<Frame>) {
        let key = Sha256::digest(reply).into();
        if self.by_reply.insert(key, frames).is_some() {
            return;
        }
        self.oldest.push_back(key);
        if self.oldest.len() > MAX_FRAMED_REPLIES {
            let key = self.oldest.pop_front().expect("one entry or more");
            self.by_reply.remove(&key);
        }
    }

    fn get(&self, reply: &str) -> Option<Vec<Frame>> {
        self.by_reply.get(Sha256::digest(reply).as_slice()).cloned()
    }
}

/// Split an assistant message that is an exact earlier reply into the messages that the model wrote.
fn split_frames(message: Value) -> Vec<Value> {
    let Some(map) = message.as_dict().filter(|m| m.get("role").and_then(Value::as_str) == Some("assistant")) else {
        return vec![message];
    };
    let has_calls = map.get("tool_calls").and_then(Value::as_list).is_some_and(|calls| !calls.is_empty());
    let Some(text) = map.get("content").and_then(only_text).filter(|t| !t.is_empty()) else {
        return vec![message];
    };
    if has_calls || map.contains_key("recipient") {
        return vec![message];
    }
    let Some(frames) = FRAMES.lock().unwrap_or_else(PoisonError::into_inner).get(text) else {
        return vec![message];
    };
    let ends = frames.iter().skip(1).map(|f| f.start).chain([text.len()]);
    let split = frames.iter().zip(ends).map(|(frame, end)| {
        let mut part = map.clone();
        if frame.start > 0 {
            // The first message carries the reasoning.
            part.shift_remove("reasoning_content");
            part.shift_remove("reasoning");
        }
        part.insert("content".into(), Value::str(&text[frame.start..end]));
        part.insert("recipient".into(), Value::str(if frame.commentary { "commentary" } else { "user" }));
        Value::Dict(part)
    });
    split.collect()
}

/// The text of a content string, or of a content list with one text part.
fn only_text(content: &Value) -> Option<&str> {
    match content {
        Value::Str(text) => Some(text),
        Value::List(parts) => match parts.as_slice() {
            [part] => part.as_dict()?.get("text")?.as_str(),
            _ => None,
        },
        _ => None,
    }
}

/// Incremental deltas emitted by one `feed` or `feed_token` call on [`MuseGlimmerStreamParser`].
#[derive(Clone, Debug, Default)]
pub struct MuseGlimmerDelta {
    pub reasoning_content: String,
    pub content: String,
    /// OpenAI streaming delta objects: `{"tool_calls": [{"index": i, "id": ..., "type": "function", "function": ...}]}`.
    pub tool_calls: Vec<Value>,
}

/// Final accumulated result returned by [`MuseGlimmerStreamParser::finish`].
#[derive(Clone, Debug)]
pub struct MuseGlimmerFinished {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<Value>,
    pub tail_reasoning_content: String,
    pub tail_content: String,
    pub tail_tool_calls: Vec<Value>,
    pub malformed: Vec<String>,
    pub group_text: String,
    pub finish_reason: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParserState {
    Between,
    Reasoning,
    Content,
    ToolAtem,
    Stopped,
}

/// Incremental, chunk-split invariant streaming parser for Muse-Glimmer-1.5 assistant outputs.
#[derive(Clone, Debug)]
pub struct MuseGlimmerStreamParser {
    state: ParserState,
    eos_seen: bool,
    finish_reason: Option<String>,
    buf: String,
    tool_scan_from: usize,
    reasoning_content: String,
    content: String,
    tool_calls: Vec<Value>,
    malformed: Vec<String>,
    group_at: Option<usize>,
    group_text: String,
    run_at: usize,
    after_payload: bool,
    frames: Vec<Frame>,
    late_thought: bool,
}

impl Default for MuseGlimmerStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl MuseGlimmerStreamParser {
    pub fn new() -> Self {
        MuseGlimmerStreamParser {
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
            frames: Vec::new(),
            late_thought: false,
        }
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    /// Feed a decoded text piece (arbitrary UTF-8 chunking) and return incremental deltas.
    pub fn feed(&mut self, text: &str) -> MuseGlimmerDelta {
        self.feed_token(None, text)
    }

    /// Feed a decoded text piece together with its optional vocabulary token ID.
    ///
    /// If `token_id` is `<|end_of_text|>` (`200001`) or `<|eot|>` (`200008`) and `text` does not already
    /// include that stop marker, injects it so callers using `skip_special_tokens=true` still stop cleanly.
    pub fn feed_token(&mut self, token_id: Option<u32>, text: &str) -> MuseGlimmerDelta {
        let mut delta = MuseGlimmerDelta::default();
        if self.state == ParserState::Stopped {
            return delta;
        }
        self.buf.push_str(text);
        if token_id == Some(EOT_TOKEN_ID) && !text.contains(EOT_TOKEN) {
            self.buf.push_str(EOT_TOKEN);
        } else if token_id == Some(EOS_TOKEN_ID) && !text.contains(EOS_TOKEN) {
            self.buf.push_str(EOS_TOKEN);
        }
        self.pump(&mut delta);
        delta
    }

    /// Remember where each message of a finished reply starts, so that `canonicalize_messages` can render the reply that a
    /// client sends back as the same messages. A plain `to=user` reply needs no record. The template has its own order
    /// for reasoning and tool calls, so a reply with a late thought or a call gets no record.
    pub fn remember_frames(&self) {
        let bounds = self.frames.iter().map(|f| f.start).chain([self.content.len()]);
        let empty = bounds.clone().zip(bounds.skip(1)).any(|(a, b)| a >= b);
        let Some((last, updates)) = self.frames.split_last() else { return };
        // The template ends each `to=user` message with <|eot|>, so only commentary can come before the last message.
        let framed = updates.iter().all(|f| f.commentary) && (last.commentary || !updates.is_empty());
        if empty || !framed || self.late_thought || self.group_at.is_some() || self.frames[0].start != 0 {
            return;
        }
        FRAMES.lock().unwrap_or_else(PoisonError::into_inner).insert(&self.content, self.frames.clone());
    }

    /// Finalize the stream at generation end, flushing any buffered text and resolving `finish_reason`.
    pub fn finish(&mut self, upstream_reason: &str) -> MuseGlimmerFinished {
        let mut tail_reasoning = String::new();
        let mut tail_content = String::new();
        let mut tail_tool_calls = Vec::new();
        if self.finish_reason.is_none() {
            let truncated = upstream_reason == "length" && !self.stopped();
            let remaining = std::mem::take(&mut self.buf);
            self.tool_scan_from = 0;
            if !remaining.is_empty() {
                match self.state {
                    ParserState::Reasoning => {
                        self.reasoning_content.push_str(&remaining);
                        tail_reasoning.push_str(&remaining);
                    }
                    ParserState::Between if truncated => {}
                    ParserState::Between | ParserState::Content => {
                        self.keep_content(&remaining);
                        tail_content.push_str(&remaining);
                    }
                    ParserState::ToolAtem => {
                        self.keep_payload(&remaining);
                        if truncated {
                            self.malformed.push(UNTERMINATED_CALL.into());
                        } else {
                            let mut delta = MuseGlimmerDelta::default();
                            match parse_atem_invokes(&remaining) {
                                Ok(calls) => {
                                    for (name, args) in calls {
                                        self.record_tool_call(&mut delta, name, args);
                                    }
                                    tail_tool_calls = delta.tool_calls;
                                }
                                Err(reason) => self.malformed.push(reason),
                            }
                        }
                    }
                    ParserState::Stopped => {}
                }
            } else if self.state == ParserState::ToolAtem {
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

        MuseGlimmerFinished {
            reasoning_content: self.reasoning_content.clone(),
            content: self.content.clone(),
            tool_calls: self.tool_calls.clone(),
            tail_reasoning_content: tail_reasoning,
            tail_content,
            tail_tool_calls,
            malformed: self.malformed.clone(),
            group_text: self.group_text.clone(),
            finish_reason: self.finish_reason.clone().expect("resolved above"),
        }
    }

    pub fn split_at_group<'a>(&self, latest: &'a str) -> (&'a str, &'a str) {
        let start = self.content.len() - latest.len();
        latest.split_at(self.group_at.map_or(latest.len(), |at| at.saturating_sub(start).min(latest.len())))
    }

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

    fn pump(&mut self, delta: &mut MuseGlimmerDelta) {
        loop {
            let progressed = match self.state {
                ParserState::Between => self.step_between(delta),
                ParserState::Reasoning => self.step_body(delta, true),
                ParserState::Content => self.step_body(delta, false),
                ParserState::ToolAtem => self.step_tool_atem(delta),
                ParserState::Stopped => false,
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_between(&mut self, delta: &mut MuseGlimmerDelta) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(EOS_TOKEN) || self.buf.starts_with(EOT_TOKEN) {
            self.stop_on_eos();
            return false;
        }
        if self.buf.starts_with(EOM_TOKEN) {
            self.buf.drain(..EOM_TOKEN.len());
            return true;
        }
        if self.buf.starts_with(START_ASSISTANT) {
            self.buf.drain(..START_ASSISTANT.len());
            return true;
        }
        if self.buf.starts_with(" to=") || self.buf.starts_with("to=") {
            let prefix_len = if self.buf.starts_with(" to=") { 4 } else { 3 };
            return self.step_recipient_header(delta, prefix_len);
        }
        if self.buf.starts_with(ATEM_CALLS_OPEN) {
            self.enter_state(ParserState::ToolAtem);
            return true;
        }
        if BETWEEN_PREFIX_TAGS.iter().any(|tag| tag.starts_with(self.buf.as_str())) {
            return false;
        }
        // Not a structured framing prefix: enter plain content state so later chunks cannot hijack into a header.
        self.enter_state(ParserState::Content);
        true
    }

    fn step_recipient_header(&mut self, delta: &mut MuseGlimmerDelta, prefix_len: usize) -> bool {
        let rest = &self.buf[prefix_len..];
        if let Some(nl) = rest.find('\n') {
            if rest[..nl].find(MESSAGE_TOKEN).is_none() {
                self.enter_state(ParserState::Content);
                self.emit_content(delta, prefix_len);
                return true;
            }
        }
        let Some(lt_idx) = rest.find('<') else {
            if rest.len() > MAX_HEADER_BYTES {
                self.enter_state(ParserState::Content);
                self.emit_content(delta, prefix_len);
                return true;
            }
            return false;
        };
        if lt_idx > MAX_HEADER_BYTES {
            self.enter_state(ParserState::Content);
            self.emit_content(delta, prefix_len);
            return true;
        }
        let after = &rest[lt_idx..];
        if after.starts_with(MESSAGE_TOKEN) {
            let recipient = rest[..lt_idx].trim().to_string();
            self.buf.drain(..prefix_len + lt_idx + MESSAGE_TOKEN.len());
            match recipient.as_str() {
                "self" => self.late_thought |= !self.frames.is_empty(),
                "user" | "commentary" => {
                    self.frames.push(Frame { start: self.content.len(), commentary: recipient == "commentary" });
                }
                _ => {}
            }
            let next_state = match recipient.as_str() {
                "self" => ParserState::Reasoning,
                "user" | "commentary" | "" => ParserState::Content,
                _ => ParserState::ToolAtem,
            };
            self.enter_state(next_state);
            return true;
        }
        if MESSAGE_TOKEN.starts_with(after) {
            return false;
        }
        // Not `<|message|>` after `to=<recipient>`: fall back to plain content mode and emit `prefix_len` bytes.
        self.enter_state(ParserState::Content);
        self.emit_content(delta, prefix_len);
        true
    }

    fn step_body(&mut self, delta: &mut MuseGlimmerDelta, is_reasoning: bool) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        if let Some((pos, tag)) = find_earliest(&self.buf, &SEGMENT_CLOSE_TAGS) {
            if pos > 0 {
                if is_reasoning {
                    self.emit_reasoning(delta, pos);
                } else {
                    self.emit_content(delta, pos);
                }
            }
            self.buf.drain(..tag.len());
            if tag == EOS_TOKEN || tag == EOT_TOKEN {
                self.stop_on_eos();
                return false;
            }
            self.state = ParserState::Between;
            return true;
        }
        let hold = held_suffix(&self.buf, &SEGMENT_CLOSE_TAGS);
        let emit_len = self.buf.len() - hold;
        if emit_len > 0 {
            if is_reasoning {
                self.emit_reasoning(delta, emit_len);
            } else {
                self.emit_content(delta, emit_len);
            }
        }
        false
    }

    fn step_tool_atem(&mut self, delta: &mut MuseGlimmerDelta) -> bool {
        let scan_start = self.tool_scan_from.min(self.buf.len());
        let Some((rel_pos, tag)) = find_earliest(&self.buf[scan_start..], &SEGMENT_CLOSE_TAGS) else {
            let mut next = self.buf.len().saturating_sub(SEGMENT_CLOSE_MAX_LEN - 1);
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
        match parse_atem_invokes(&payload) {
            Ok(calls) => {
                for (name, arguments) in calls {
                    self.record_tool_call(delta, name, arguments);
                }
            }
            Err(reason) => self.malformed.push(reason),
        }
        if tag == EOS_TOKEN || tag == EOT_TOKEN {
            self.stop_on_eos();
            return false;
        }
        self.state = ParserState::Between;
        true
    }

    fn enter_state(&mut self, next_state: ParserState) {
        if next_state == ParserState::ToolAtem {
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

    fn emit_reasoning(&mut self, delta: &mut MuseGlimmerDelta, len: usize) {
        let piece = &self.buf[..len];
        self.reasoning_content.push_str(piece);
        delta.reasoning_content.push_str(piece);
        self.buf.drain(..len);
    }

    fn emit_content(&mut self, delta: &mut MuseGlimmerDelta, len: usize) {
        let piece: String = self.buf.drain(..len).collect();
        self.keep_content(&piece);
        delta.content.push_str(&piece);
    }

    fn record_tool_call(&mut self, delta: &mut MuseGlimmerDelta, name: String, arguments: String) {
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
