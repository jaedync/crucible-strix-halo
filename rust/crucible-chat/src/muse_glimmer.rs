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
use crate::reply_marks::{reply_text, Marks, ReplyMemory};
use crate::tools::frame::{raw_string, Definitions};
use crate::tools::output::tool_calls_delta;
use crate::tools::schema::{resolve, WorkBudget};
use crate::tools::{held_suffix, new_call_id};
use crate::value::{Dict, Value};
use crate::{Error, Result};
use std::borrow::Cow;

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

pub const START_ASSISTANT: &str = "<|start|>assistant";
pub const MAX_HEADER_BYTES: usize = 256;

const BETWEEN_OPEN_TAGS: [&str; 3] = [" to=", "to=", ATEM_CALLS_OPEN];

const SEGMENT_CLOSE_TAGS: [&str; 4] = [EOM_TOKEN, EOT_TOKEN, EOS_TOKEN, START_ASSISTANT];
const SEGMENT_CLOSE_MAX_LEN: usize = START_ASSISTANT.len();

/// Byte offset right after the earliest segment close tag in `text`, or `text.len()`.
pub fn next_segment_end(text: &str) -> usize {
    find_earliest(text, &SEGMENT_CLOSE_TAGS).map_or(text.len(), |(at, tag)| at + tag.len())
}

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
        "none" | "off" | "minimal" => "low",
        other => {
            return Err(Error::Value(format!(
                "Unsupported reasoning_effort: {other}. Expected one of: low, medium, high, xhigh."
            )));
        }
    };
    if !enable_thinking {
        return Ok(Value::str("low"));
    }
    Ok(Value::str(normalized))
}

/// Return a copy of `messages` with assistant `tool_calls[].function.arguments` JSON strings parsed
/// into `Value::Dict` objects, as required by Muse-Glimmer's `chat_template.jinja`.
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
    parse_atem_with_schema(payload, None)
}

fn skip_xml_ws(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    pos
}

fn parse_atem_open_tag(text: &str, pos: usize, tag: &str) -> std::result::Result<(usize, String), &'static str> {
    if !text[pos..].starts_with(tag) {
        return Err("malformed ATEM opening tag");
    }
    let bytes = text.as_bytes();
    let mut i = pos + tag.len();
    if i >= bytes.len() {
        return Err(UNTERMINATED_CALL);
    }
    if !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
        return Err("malformed ATEM opening tag");
    }
    let mut name: Option<String> = None;
    loop {
        i = skip_xml_ws(text, i);
        if i >= bytes.len() {
            return Err(UNTERMINATED_CALL);
        }
        if bytes[i] == b'>' {
            return name.map(|n| (i + 1, n)).ok_or("ATEM opening tag missing name attribute");
        }
        let attr_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-' | b':')) {
            i += 1;
        }
        if i == attr_start {
            return Err("malformed ATEM attribute");
        }
        let attr_name = &text[attr_start..i];
        i = skip_xml_ws(text, i);
        if i >= bytes.len() {
            return Err(UNTERMINATED_CALL);
        }
        if bytes[i] != b'=' {
            return Err("malformed ATEM attribute");
        }
        i = skip_xml_ws(text, i + 1);
        if i >= bytes.len() {
            return Err(UNTERMINATED_CALL);
        }
        let quote = bytes[i];
        if quote != b'"' && quote != b'\'' {
            return Err("malformed ATEM attribute value");
        }
        let val_start = i + 1;
        let Some(rel) = text[val_start..].find(quote as char) else {
            return Err(UNTERMINATED_CALL);
        };
        if attr_name == "name" {
            if name.is_some() {
                return Err("duplicate name attribute on ATEM tag");
            }
            name = Some(unescape_xml_attr(&text[val_start..val_start + rel]));
        }
        i = val_start + rel + 1;
        if i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
            return Err("malformed ATEM attribute");
        }
    }
}

fn is_atem_param_open(s: &str) -> bool {
    s.starts_with("<atem:parameter")
        && s.as_bytes().get("<atem:parameter".len()).is_none_or(|b| b.is_ascii_whitespace() || *b == b'>')
}

/// True when `close_pos` (at `ATEM_PARAM_CLOSE`) is followed by optional whitespace and a sibling
/// ATEM parameter, invoke close, or calls close tag.
fn is_atem_sibling_boundary(text: &str, close_pos: usize) -> bool {
    let after = skip_xml_ws(text, close_pos + ATEM_PARAM_CLOSE.len());
    let tail = &text[after..];
    is_atem_param_open(tail) || tail.starts_with(ATEM_INVOKE_CLOSE) || tail.starts_with(ATEM_CALLS_CLOSE)
}

fn spans_atem_boundary(text: &str, start: usize, end: usize) -> bool {
    let mut scan = start;
    while scan < end {
        let Some(rel) = text[scan..end].find(ATEM_PARAM_CLOSE) else {
            return false;
        };
        let pos = scan + rel;
        if is_atem_sibling_boundary(text, pos) {
            return true;
        }
        scan = pos + ATEM_PARAM_CLOSE.len();
    }
    false
}

/// Accept a strict JSON span past `first_close` only when the full slice parses as finite strict
/// JSON and does not cross a sibling `</atem:parameter>` boundary.
fn atem_json_value_close(text: &str, val_start: usize, first_close: usize) -> Option<(usize, Value)> {
    if !text[val_start..].starts_with(['{', '[', '"']) || is_atem_sibling_boundary(text, first_close) {
        return None;
    }
    let crate::glm5next::JsonScan::At(jend) = crate::glm5next::json_end_strict(text, val_start) else {
        return None;
    };
    if jend <= first_close || !text[jend..].starts_with(ATEM_PARAM_CLOSE) {
        return None;
    }
    if spans_atem_boundary(text, first_close, jend) {
        return None;
    }
    let after = skip_xml_ws(text, jend + ATEM_PARAM_CLOSE.len());
    let tail = &text[after..];
    let tail_ok = tail.is_empty()
        || is_atem_param_open(tail)
        || tail.starts_with(ATEM_INVOKE_CLOSE)
        || "<atem:parameter".starts_with(tail)
        || ATEM_INVOKE_CLOSE.starts_with(tail);
    if !tail_ok {
        return None;
    }
    let val = pyjson::loads_with(&text[val_start..jend], strict_json_options()).ok()?;
    check_finite_json(&val).ok()?;
    Some((jend, val))
}

fn parse_atem_param(
    text: &str,
    pos: usize,
    root: Option<&Value>,
    props: Option<&Value>,
    budget: &mut WorkBudget,
    args: &mut Dict,
) -> std::result::Result<usize, String> {
    let (val_start, key) = parse_atem_open_tag(text, pos, "<atem:parameter").map_err(str::to_string)?;
    if key.is_empty() {
        return Err("ATEM <atem:parameter> missing non-empty name attribute".into());
    }
    if args.contains_key(&key) {
        return Err(format!("duplicate ATEM parameter {key:?}"));
    }
    let is_string = match (root, props.and_then(|p| p.get(&key))) {
        (Some(root), Some(schema)) => raw_string(schema, root, budget).map_err(|e| e.to_string())?,
        _ => false,
    };
    let Some(first_close) = text[val_start..].find(ATEM_PARAM_CLOSE).map(|r| val_start + r) else {
        let rem = &text[val_start..];
        if rem.contains(ATEM_INVOKE_CLOSE) || rem.contains(ATEM_CALLS_CLOSE) {
            return Err("malformed or unterminated <atem:parameter> block".into());
        }
        return Err(UNTERMINATED_CALL.into());
    };
    let (close, value) = if !is_string {
        if let Some((jend, val)) = atem_json_value_close(text, val_start, first_close) {
            (jend, val)
        } else {
            (first_close, decode_atem_value(&text[val_start..first_close]))
        }
    } else {
        (first_close, Value::str(&text[val_start..first_close]))
    };
    args.insert(key, value);
    Ok(close + ATEM_PARAM_CLOSE.len())
}

fn parse_atem_invoke(
    text: &str,
    pos: usize,
    definitions: Option<&Definitions>,
    budget: &mut WorkBudget,
) -> std::result::Result<(usize, (String, String)), String> {
    let (mut i, name) = parse_atem_open_tag(text, pos, "<atem:invoke").map_err(str::to_string)?;
    if name.trim().is_empty() {
        return Err("ATEM <atem:invoke> missing non-empty name attribute".into());
    }
    let root = definitions.and_then(|defs| defs.get(&name)).and_then(|f| f.get("parameters"));
    let props = root
        .map(|schema| resolve(schema, schema, 0, budget))
        .transpose()
        .map_err(|e| e.to_string())?
        .and_then(|schema| schema.get("properties"));
    let mut args = Dict::new();
    loop {
        i += text[i..].len() - text[i..].trim_start().len();
        if i >= text.len() {
            return Err(UNTERMINATED_CALL.into());
        }
        let rest = &text[i..];
        if rest.starts_with(ATEM_INVOKE_CLOSE) {
            let args_json =
                pyjson::dumps_compact(&Value::Dict(args)).map_err(|e| format!("tool call args dump failed: {e}"))?;
            return Ok((i + ATEM_INVOKE_CLOSE.len(), (name, args_json)));
        }
        if is_atem_param_open(rest) {
            i = parse_atem_param(text, i, root, props, budget, &mut args)?;
        } else if "<atem:parameter".starts_with(rest) || ATEM_INVOKE_CLOSE.starts_with(rest) {
            return Err(UNTERMINATED_CALL.into());
        } else {
            return Err("unexpected text inside <atem:invoke> block".into());
        }
    }
}

fn parse_atem_with_schema(
    payload: &str,
    definitions: Option<&Definitions>,
) -> std::result::Result<Vec<(String, String)>, String> {
    let mut budget = WorkBudget::new();
    let trimmed = payload.trim();
    if trimmed.is_empty() {
        return Err("empty ATEM tool call block".into());
    }
    let (wrapped, mut i) = if trimmed.starts_with(ATEM_CALLS_OPEN) {
        (true, ATEM_CALLS_OPEN.len())
    } else if ATEM_CALLS_OPEN.starts_with(trimmed) {
        return Err(UNTERMINATED_CALL.into());
    } else {
        (false, 0)
    };
    let mut calls = Vec::new();
    loop {
        i += trimmed[i..].len() - trimmed[i..].trim_start().len();
        if i >= trimmed.len() {
            if wrapped {
                return Err(UNTERMINATED_CALL.into());
            }
            break;
        }
        let rest = &trimmed[i..];
        if wrapped && rest.starts_with(ATEM_CALLS_CLOSE) {
            i += ATEM_CALLS_CLOSE.len();
            if !trimmed[i..].trim().is_empty() {
                return Err("unexpected trailing text after </atem:function_calls>".into());
            }
            break;
        }
        if rest.starts_with("<atem:invoke") {
            let (next, call) = parse_atem_invoke(trimmed, i, definitions, &mut budget)?;
            calls.push(call);
            i = next;
        } else if "<atem:invoke".starts_with(rest) || (wrapped && ATEM_CALLS_CLOSE.starts_with(rest)) {
            return Err(UNTERMINATED_CALL.into());
        } else if wrapped && calls.is_empty() {
            let Some(rel) = rest.find("<atem:invoke") else {
                let err = if rest.contains(ATEM_CALLS_CLOSE) {
                    "malformed or incomplete <atem:invoke> block"
                } else {
                    UNTERMINATED_CALL
                };
                return Err(err.into());
            };
            let gap = &rest[..rel];
            if gap.contains("<atem:") || gap.contains("</atem:") {
                return Err("malformed or incomplete <atem:invoke> block".into());
            }
            i += rel;
        } else {
            return Err("malformed or incomplete <atem:invoke> block".into());
        }
    }
    if calls.is_empty() {
        return Err("missing <atem:invoke> block in tool call segment".into());
    }
    Ok(calls)
}

/// The recipient of a content message that the model wrote. A mark of this type starts a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recipient {
    Commentary,
    User,
}

/// Semantics of a complete Muse header, shared with turn accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRecipient {
    Thinking,
    Content(Option<Recipient>),
    Tool,
}

pub fn classify_recipient(name: &str) -> FrameRecipient {
    match name.trim() {
        "self" => FrameRecipient::Thinking,
        "user" => FrameRecipient::Content(Some(Recipient::User)),
        "commentary" => FrameRecipient::Content(Some(Recipient::Commentary)),
        "" => FrameRecipient::Content(None),
        _ => FrameRecipient::Tool,
    }
}

/// The messages of the earlier replies in the history. A chat API returns the messages of one reply as one content
/// string, so an assistant message that is an exact earlier reply becomes the messages that the model wrote.
pub fn split_replies<'a>(messages: &'a [Value], replies: &ReplyMemory<Recipient>) -> Cow<'a, [Value]> {
    let split: Vec<Option<Vec<Value>>> = messages.iter().map(|message| split_reply(message, replies)).collect();
    if split.iter().all(Option::is_none) {
        return messages.into();
    }
    messages.iter().zip(split).flat_map(|(message, parts)| parts.unwrap_or_else(|| vec![message.clone()])).collect()
}

/// The messages that a remembered reply had when the model wrote it; None: the message stays.
pub fn split_reply(message: &Value, replies: &ReplyMemory<Recipient>) -> Option<Vec<Value>> {
    let map = message.as_dict().filter(|map| !map.contains_key("recipient"))?;
    let text = reply_text(message)?;
    let marks = replies.find(&text);
    if marks.is_empty() {
        return None;
    }
    let ends = marks.iter().skip(1).map(|(at, _)| *at).chain([text.len()]);
    let parts = marks.iter().zip(ends).map(|(&(start, recipient), end)| {
        let mut part = map.clone();
        if start > 0 {
            // The first message carries the reasoning.
            part.shift_remove("reasoning_content");
            part.shift_remove("reasoning");
        }
        part.insert("content".into(), Value::str(&text[start..end]));
        let recipient = if recipient == Recipient::Commentary { "commentary" } else { "user" };
        part.insert("recipient".into(), Value::str(recipient));
        Value::Dict(part)
    });
    Some(parts.collect())
}

/// The messages of a finished reply without calls, from its generated text. None if the client got another content,
/// for example because of a stop string.
pub fn reply_marks(generated: &str, content: &str) -> Option<Marks<Recipient>> {
    let mut parser = MuseGlimmerStreamParser::new();
    let _ = parser.feed(generated);
    let _ = parser.finish("stop");
    (parser.content == content).then(|| parser.marks())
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
    definitions: Option<std::sync::Arc<Definitions>>,
    state: ParserState,
    ignore_eos: bool,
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
    messages: Marks<Recipient>,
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
            definitions: None,
            state: ParserState::Between,
            ignore_eos: false,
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
            messages: Marks::new(),
            late_thought: false,
        }
    }

    pub fn with_definitions(mut self, definitions: std::sync::Arc<Definitions>) -> Self {
        self.definitions = Some(definitions);
        self
    }

    /// Ignore stop IDs and keep literal stop markers as text. Message framing stays active.
    pub fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self
    }

    pub fn stopped(&self) -> bool {
        self.eos_seen
    }

    /// The number of the open call. It changes with each call.
    pub fn held_call(&self) -> Option<usize> {
        (self.state == ParserState::ToolAtem).then(|| self.tool_calls.len() + self.malformed.len())
    }

    /// Feed a decoded text piece (arbitrary UTF-8 chunking) and return incremental deltas.
    pub fn feed(&mut self, text: &str) -> MuseGlimmerDelta {
        self.feed_token(None, text)
    }

    /// Feed a decoded text piece together with its optional vocabulary token ID.
    ///
    /// By default, inject missing stop markers for decoders that skip special tokens.
    /// In ignore mode, remove only the matching suffix so any decoded prefix survives.
    pub fn feed_token(&mut self, token_id: Option<u32>, text: &str) -> MuseGlimmerDelta {
        let mut delta = MuseGlimmerDelta::default();
        if self.state == ParserState::Stopped {
            return delta;
        }
        let stop = match token_id {
            Some(EOS_TOKEN_ID) => Some(EOS_TOKEN),
            Some(EOT_TOKEN_ID) => Some(EOT_TOKEN),
            _ => None,
        };
        match stop {
            Some(tag) if self.ignore_eos => self.buf.push_str(text.strip_suffix(tag).unwrap_or(text)),
            Some(tag) if !text.contains(tag) => {
                self.buf.push_str(text);
                self.buf.push_str(tag);
            }
            _ => self.buf.push_str(text),
        }
        self.pump(&mut delta);
        delta
    }

    /// Where each message of a finished reply starts. Empty if one `to=user` message gives the same prompt, or if the
    /// template cannot give these messages: it has its own order for reasoning and calls, and it ends each `to=user`
    /// message with <|eot|>, so only commentary can come before the last message.
    fn marks(&self) -> Marks<Recipient> {
        let ends = self.messages.iter().skip(1).map(|(at, _)| *at).chain([self.content.len()]);
        let no_empty = self.messages.iter().zip(ends).all(|((start, _), end)| *start < end);
        let Some((last, updates)) = self.messages.split_last() else { return Marks::new() };
        let updates_only = updates.iter().all(|(_, recipient)| *recipient == Recipient::Commentary);
        let plain = updates.is_empty() && last.1 == Recipient::User;
        let from_start = self.messages[0].0 == 0;
        if plain || !(updates_only && no_empty && from_start) || self.late_thought || self.group_at.is_some() {
            return Marks::new();
        }
        self.messages.clone()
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
                            match parse_atem_with_schema(&remaining, self.definitions.as_deref()) {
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
        if !self.ignore_eos && (self.buf.starts_with(EOS_TOKEN) || self.buf.starts_with(EOT_TOKEN)) {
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
        let mut prefixes = self.segment_close_tags().iter().chain(&BETWEEN_OPEN_TAGS);
        if prefixes.any(|tag| tag.starts_with(self.buf.as_str())) {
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
            let recipient = classify_recipient(&rest[..lt_idx]);
            self.buf.drain(..prefix_len + lt_idx + MESSAGE_TOKEN.len());
            let next_state = match recipient {
                FrameRecipient::Thinking => {
                    self.late_thought |= !self.messages.is_empty();
                    ParserState::Reasoning
                }
                FrameRecipient::Content(mark) => {
                    if let Some(mark) = mark {
                        self.messages.push((self.content.len(), mark));
                    }
                    ParserState::Content
                }
                FrameRecipient::Tool => ParserState::ToolAtem,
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

    fn segment_close_tags(&self) -> &'static [&'static str] {
        if self.ignore_eos {
            &[EOM_TOKEN, START_ASSISTANT]
        } else {
            &SEGMENT_CLOSE_TAGS
        }
    }

    fn step_body(&mut self, delta: &mut MuseGlimmerDelta, is_reasoning: bool) -> bool {
        if self.buf.is_empty() {
            return false;
        }
        let tags = self.segment_close_tags();
        if let Some((pos, tag)) = find_earliest(&self.buf, tags) {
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
        let hold = held_suffix(&self.buf, tags);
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
        let Some((rel_pos, tag)) = find_earliest(&self.buf[scan_start..], self.segment_close_tags()) else {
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
        match parse_atem_with_schema(&payload, self.definitions.as_deref()) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_stops_on_token_ids_and_literal_markers() {
        for (id, tag) in [(EOS_TOKEN_ID, EOS_TOKEN), (EOT_TOKEN_ID, EOT_TOKEN)] {
            for (token, text) in [(Some(id), ""), (Some(id), tag), (None, tag)] {
                for prefix in ["", "before"] {
                    let mut parser = MuseGlimmerStreamParser::new();
                    parser.feed(prefix);
                    parser.feed_token(token, text);
                    assert!(parser.stopped());
                    assert!(parser.feed("after").content.is_empty());
                    let result = parser.finish("length");
                    assert_eq!(result.content, prefix);
                    assert_eq!(result.finish_reason, "stop");
                }
            }
        }
    }

    #[test]
    fn ignored_stop_prefixes_stream_as_soon_as_they_are_unambiguous() {
        for partial in ["<|end", "<|eot"] {
            let mut parser = MuseGlimmerStreamParser::new().with_ignore_eos(true);
            assert_eq!(parser.feed(partial).content, partial);
            assert_eq!(parser.feed(partial).content, partial);
            assert_eq!(parser.finish("length").content, partial.repeat(2));
        }
    }

    fn check_stream(id: Option<u32>, text: &str, kept: &str, width: usize) {
        let mut parser = MuseGlimmerStreamParser::new().with_ignore_eos(true);
        let mut stream = MuseGlimmerDelta::default();
        let mut feed = |token, piece: &str| {
            let delta = parser.feed_token(token, piece);
            assert!(!parser.stopped());
            stream.content.push_str(&delta.content);
            stream.reasoning_content.push_str(&delta.reasoning_content);
            stream.tool_calls.extend(delta.tool_calls);
        };
        let open = r#"c<|eom|> to=f<|message|><atem:function_calls><atem:invoke name="f"><atem:parameter name="x">X"#;
        let close = "x</atem:parameter></atem:invoke></atem:function_calls><|start|>assistant to=user<|message|>done";
        let parts = ["B<|eom|> to=self<|message|>R", "r<|start|>assistant to=user<|message|>C", open, close];
        // A decoded token is atomic. The literal ASCII stream can split at any byte.
        let mut feed_part = |piece: &str| {
            if id.is_some() {
                feed(id, text);
            }
            for chunk in piece.as_bytes().chunks(width) {
                feed(None, std::str::from_utf8(chunk).unwrap());
            }
        };
        if id.is_some() {
            parts.into_iter().for_each(feed_part);
        } else {
            feed_part(&format!("{text}{}", parts.join(text)));
        }
        let result = parser.finish("length");
        assert!(!parser.stopped());
        assert_eq!(result.finish_reason, "length");
        assert!(result.malformed.is_empty(), "{:?}", result.malformed);
        assert_eq!(result.content, format!("{kept}BC{kept}cdone"));
        assert_eq!(result.reasoning_content, format!("R{kept}r"));
        assert_eq!(stream.content, result.content);
        assert_eq!(stream.reasoning_content, result.reasoning_content);
        assert_eq!(result.tool_calls.len(), 1);
        assert_eq!(stream.tool_calls.len(), 1);
        let delta = &stream.tool_calls[0].get("tool_calls").unwrap().as_list().unwrap()[0];
        for call in [&result.tool_calls[0], delta] {
            let f = call.get("function").unwrap();
            assert_eq!(f.get("name").unwrap().as_str(), Some("f"));
            assert_eq!(f.get("arguments").unwrap().as_str().unwrap(), format!(r#"{{"x":"X{kept}x"}}"#));
        }
    }

    #[test]
    fn ignore_eos_preserves_frames_in_every_state() {
        for width in [1, usize::MAX] {
            for (id, tag) in [(EOS_TOKEN_ID, EOS_TOKEN), (EOT_TOKEN_ID, EOT_TOKEN)] {
                check_stream(Some(id), "", "", width);
                check_stream(Some(id), tag, "", width);
                check_stream(Some(id), &format!("\u{FFFD}{tag}"), "\u{FFFD}", width);
                check_stream(None, tag, tag, width);
            }
        }
    }

    proptest::proptest! {
        #[test]
        fn ignore_eos_strips_only_the_matching_suffix(width in 1usize..100, eos in proptest::bool::ANY) {
            let (id, tag, other) = if eos {
                (EOS_TOKEN_ID, EOS_TOKEN, EOT_TOKEN)
            } else {
                (EOT_TOKEN_ID, EOT_TOKEN, EOS_TOKEN)
            };
            check_stream(Some(id), other, other, width);
            check_stream(Some(id), &format!("{tag}{tag}"), tag, width);
        }
    }
}
