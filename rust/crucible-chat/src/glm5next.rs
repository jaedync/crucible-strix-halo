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
use crate::tools::frame::{delimited_end, skip, strict_parameters, Definitions, Scan};
use crate::tools::output::{argument_value, call_value, pass_name, tool_calls_delta, unchecked, Soft};
use crate::tools::schema::{matches, resolve, types, TypeSet, WorkBudget};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JsonScan {
    At(usize),
    /// Reached end of input inside a JSON string with no pending escape sequence.
    OpenInString,
    /// Reached end of input outside a string or mid-escape (any next byte may finish or invalidate).
    OpenOutside,
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CallWait {
    Ready,
    Tag,
    StringOrTag,
}

enum ValueScan {
    At(usize, bool),
    Cut,
    Wait(CallWait),
}

enum CallScan {
    At(usize),
    Wait(CallWait),
}

fn lstrip_pos(text: &str, pos: usize) -> usize {
    pos + (text[pos..].len() - pystr::lstrip(&text[pos..]).len())
}

/// Strict RFC 8259 structural scan for an object, array, or string starting at `text[pos]`.
/// Rejecting invalid escapes, control bytes inside strings, mismatched delimiters, and non-JSON
/// bytes outside strings prevents unclosed raw values from scanning linearly across later arguments.
pub(crate) fn json_end_strict(text: &str, pos: usize) -> JsonScan {
    let bytes = text.as_bytes();
    let mut stack: Vec<u8> = Vec::new();
    let mut string = false;
    let mut index = pos;
    while index < bytes.len() {
        let c = bytes[index];
        if string {
            if c == b'\\' {
                let Some(&esc) = bytes.get(index + 1) else { return JsonScan::OpenOutside };
                if esc == b'u' {
                    for k in 0..4 {
                        let Some(&h) = bytes.get(index + 2 + k) else { return JsonScan::OpenOutside };
                        if !h.is_ascii_hexdigit() {
                            return JsonScan::Invalid;
                        }
                    }
                    index += 6;
                    continue;
                }
                if !matches!(esc, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                    return JsonScan::Invalid;
                }
                index += 2;
                continue;
            }
            if c < 0x20 {
                return JsonScan::Invalid;
            }
            if c == b'"' {
                string = false;
                if stack.is_empty() {
                    return JsonScan::At(index + 1);
                }
            }
        } else {
            match c {
                b'"' => string = true,
                b'{' => stack.push(b'}'),
                b'[' => stack.push(b']'),
                b'}' | b']' => {
                    if stack.pop() != Some(c) {
                        return JsonScan::Invalid;
                    }
                    if stack.is_empty() {
                        return JsonScan::At(index + 1);
                    }
                }
                b' ' | b'\t' | b'\n' | b'\r' | b':' | b',' | b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E' | b't'
                | b'r' | b'u' | b'f' | b'a' | b'l' | b's' | b'n' => {}
                _ => return JsonScan::Invalid,
            }
        }
        index += 1;
    }
    if string { JsonScan::OpenInString } else { JsonScan::OpenOutside }
}

fn has_next_argument(slice: &str) -> bool {
    slice.split(ARG_KEY_START).skip(1).any(|arg| {
        arg.split_once(ARG_KEY_END).is_some_and(|(_, tail)| pystr::lstrip(tail).starts_with(ARG_VALUE_START))
    })
}

/// GLM emits both raw text and JSON. A tag in a JSON string is data. If the
/// apparent JSON never closes, EOF disambiguates raw text such as an unmatched quote.
fn value_end(raw: &str, eof: bool, need_call_end: bool) -> ValueScan {
    let plain_scan = if need_call_end {
        find_bounded_close(raw, 0)
    } else {
        raw.find(ARG_VALUE_END).map_or(Scan::Open, Scan::At)
    };
    let plain = match plain_scan {
        Scan::At(first) => ValueScan::At(first, false),
        Scan::Off => ValueScan::Cut,
        Scan::Open | Scan::Broken => ValueScan::Wait(CallWait::Tag),
    };
    let start = skip(raw, 0);
    if !matches!(raw.as_bytes().get(start), Some(b'{' | b'[' | b'"')) {
        return plain;
    }
    let boundary = match plain_scan {
        Scan::At(first) => raw[..first].find(TOOL_CALL_END).unwrap_or(first),
        Scan::Off | Scan::Open | Scan::Broken => raw.find(TOOL_CALL_END).unwrap_or(raw.len()),
    };
    let end = match json_end_strict(raw, start) {
        JsonScan::At(end) => end,
        JsonScan::Invalid => return plain,
        JsonScan::OpenInString => {
            return if eof || has_next_argument(&raw[boundary..]) {
                plain
            } else {
                ValueScan::Wait(CallWait::StringOrTag)
            };
        }
        JsonScan::OpenOutside => {
            return if eof || has_next_argument(&raw[boundary..]) {
                plain
            } else {
                ValueScan::Wait(CallWait::Ready)
            };
        }
    };
    let close = skip(raw, end);
    if !raw[close..].starts_with(ARG_VALUE_END) {
        return if !eof && ARG_VALUE_END.starts_with(&raw[close..]) {
            ValueScan::Wait(CallWait::Ready)
        } else {
            plain
        };
    }
    // Two raw fragments can look like one JSON value. Do not read past a
    // new argument after either delimiter, even if the first value was cut.
    let bound = match plain_scan {
        Scan::At(first) => {
            let b = raw[..close].find(TOOL_CALL_END).map_or(first, |end| first.min(end));
            if close <= b {
                return plain;
            }
            b
        }
        Scan::Off | Scan::Open | Scan::Broken => raw[..close].find(TOOL_CALL_END).unwrap_or(close),
    };
    if has_next_argument(&raw[bound..close]) {
        return plain;
    }
    // Extending past an inner delimiter requires a valid outer call tag right after `</arg_value>`
    // so an unclosed raw quote cannot absorb trailing prose into a synthetic JSON string.
    let after = lstrip_pos(raw, close + ARG_VALUE_END.len());
    let tail = &raw[after..];
    if need_call_end {
        if tail.starts_with(TOOL_CALL_END) {
            // Immediate call terminator after this value.
        } else if tail.starts_with(ARG_KEY_START) {
            // Another argument can only close the call if a later `</tool_call>` exists.
            if !tail.contains(TOOL_CALL_END) {
                return if eof { plain } else { ValueScan::Wait(CallWait::Tag) };
            }
        } else if !eof && (ARG_KEY_START.starts_with(tail) || TOOL_CALL_END.starts_with(tail)) {
            return ValueScan::Wait(CallWait::Ready);
        } else {
            return plain;
        }
    } else if !(tail.is_empty() || tail.starts_with(ARG_KEY_START) || tail.starts_with(TOOL_CALL_END)) {
        return plain;
    }
    if pyjson::loads_with(&raw[start..end], strict_json_options()).is_ok() {
        ValueScan::At(close, true)
    } else {
        plain
    }
}

fn call_end(body: &str, eof: bool) -> CallScan {
    let mut cursor = 0;
    let Some(mut end) = body.find(TOOL_CALL_END) else { return CallScan::Wait(CallWait::Tag) };
    while let Some(open) = body[cursor..end].find(ARG_VALUE_START) {
        let start = cursor + open + ARG_VALUE_START.len();
        let (len, json) = match value_end(&body[start..], eof, true) {
            ValueScan::At(len, json) => (len, json),
            ValueScan::Cut => return CallScan::At(end),
            ValueScan::Wait(wait) => return CallScan::Wait(wait),
        };
        let close = start + len;
        // A missing raw terminator must not consume the next call's value.
        if !json && close > end && body[end..close].contains(TOOL_CALL_START) {
            return CallScan::At(end);
        }
        cursor = close + ARG_VALUE_END.len();
        if cursor > end {
            let Some(next) = body[cursor..].find(TOOL_CALL_END) else { return CallScan::Wait(CallWait::Tag) };
            end = cursor + next;
        }
    }
    CallScan::At(end)
}

/// Find the closing `</arg_value>` of a raw value without scanning past a later `<tool_call>`
/// after `</tool_call>`, keeping repeated cut calls strictly O(N).
fn find_bounded_close(text: &str, pos: usize) -> Scan {
    let slice = &text[pos..];
    let Some(ce) = slice.find(TOOL_CALL_END) else {
        return slice.find(ARG_VALUE_END).map_or(Scan::Open, |rel| Scan::At(pos + rel));
    };
    if let Some(rel) = slice[..ce].find(ARG_VALUE_END) {
        return Scan::At(pos + rel);
    }
    let next_call = slice[ce..].find(TOOL_CALL_START).map(|i| ce + i);
    let limit = next_call.unwrap_or(slice.len());
    if let Some(rel) = slice[ce..limit].find(ARG_VALUE_END) {
        return Scan::At(pos + ce + rel);
    }
    if next_call.is_some() { Scan::Off } else { Scan::Open }
}

fn strict_value_close(text: &str, pos: usize, declared: TypeSet, eof: bool) -> Scan {
    if declared == TypeSet::STRING {
        return find_bounded_close(text, pos);
    }
    let start = skip(text, pos);
    if start == text.len() {
        return Scan::Open;
    }
    let raw_allowed = declared.is_empty() || declared.has("string");
    let bytes = text.as_bytes();
    let end = match bytes[start] {
        b'{' if declared.is_empty() || declared.has("object") => match json_end_strict(text, start) {
            JsonScan::At(end) => end,
            JsonScan::OpenInString | JsonScan::OpenOutside => {
                return if raw_allowed && eof { find_bounded_close(text, pos) } else { Scan::Open };
            }
            JsonScan::Invalid => return if raw_allowed { find_bounded_close(text, pos) } else { Scan::Off },
        },
        b'[' if declared.is_empty() || declared.has("array") => match json_end_strict(text, start) {
            JsonScan::At(end) => end,
            JsonScan::OpenInString | JsonScan::OpenOutside => {
                return if raw_allowed && eof { find_bounded_close(text, pos) } else { Scan::Open };
            }
            JsonScan::Invalid => return if raw_allowed { find_bounded_close(text, pos) } else { Scan::Off },
        },
        b'"' if raw_allowed => match json_end_strict(text, start) {
            JsonScan::At(end) => end,
            JsonScan::OpenInString | JsonScan::OpenOutside => {
                return if eof { find_bounded_close(text, pos) } else { Scan::Open };
            }
            JsonScan::Invalid => return find_bounded_close(text, pos),
        },
        b'{' | b'[' | b'"' => return if raw_allowed { find_bounded_close(text, pos) } else { Scan::Off },
        _ => {
            let mut end = start;
            while end < bytes.len() && b"0123456789+-.eEtruefalsn".contains(&bytes[end]) {
                end += 1;
            }
            if end == start {
                return if raw_allowed { find_bounded_close(text, pos) } else { Scan::Off };
            }
            end
        }
    };
    let close = skip(text, end);
    if text[close..].starts_with(ARG_VALUE_END) {
        if raw_allowed {
            let first = text[pos..].find(ARG_VALUE_END).map_or(close, |r| pos + r);
            let bound = text[pos..close].find(TOOL_CALL_END).map_or(first, |r| first.min(pos + r));
            if close > bound && has_next_argument(&text[bound..close]) {
                return find_bounded_close(text, pos);
            }
        }
        return Scan::At(close);
    }
    if ARG_VALUE_END.starts_with(&text[close..]) {
        if raw_allowed && eof { find_bounded_close(text, pos) } else { Scan::Open }
    } else if raw_allowed {
        find_bounded_close(text, pos)
    } else {
        Scan::Off
    }
}

fn strict_name_end(body: &str) -> Option<(usize, &'static str)> {
    [ARG_KEY_START, TOOL_CALL_END].iter().filter_map(|tag| body.find(tag).map(|i| (i, *tag))).min()
}

fn strict_call_end(body: &str, definitions: &Definitions, b: &mut WorkBudget, eof: bool) -> ToolResult<Scan> {
    let Some((mut index, _)) = strict_name_end(body) else { return Ok(Scan::Off) };
    let name = pystr::strip(&body[..index]);
    let Some((properties, root)) = strict_parameters(name, definitions, b)? else {
        return Ok(Scan::Off);
    };
    loop {
        index = lstrip_pos(body, index);
        if body[index..].starts_with(TOOL_CALL_END) {
            return Ok(Scan::At(index));
        }
        if !body[index..].starts_with(ARG_KEY_START) {
            let rest = &body[index..];
            return Ok(if ARG_KEY_START.starts_with(rest) || TOOL_CALL_END.starts_with(rest) {
                Scan::Open
            } else {
                Scan::Off
            });
        }
        let key_start = index + ARG_KEY_START.len();
        let Some(key_end) = body[key_start..].find(ARG_KEY_END).map(|i| key_start + i) else {
            // Match against declared property keys directly so keys containing `<` stay Open until `</arg_key>`.
            let rem = &body[key_start..];
            let partial = properties.as_dict().is_some_and(|p| {
                p.keys().any(|k| {
                    k.starts_with(rem) || rem.strip_prefix(k.as_str()).is_some_and(|tail| ARG_KEY_END.starts_with(tail))
                })
            });
            return Ok(if partial { Scan::Open } else { Scan::Off });
        };
        let key = &body[key_start..key_end];
        let value = lstrip_pos(body, key_end + ARG_KEY_END.len());
        if !body[value..].starts_with(ARG_VALUE_START) {
            return Ok(if ARG_VALUE_START.starts_with(&body[value..]) { Scan::Open } else { Scan::Off });
        }
        let Some(schema) = properties.get(key) else { return Ok(Scan::Off) };
        let declared = types(schema, root, 0, b)?;
        match strict_value_close(body, value + ARG_VALUE_START.len(), declared, eof) {
            Scan::At(close) => index = close + ARG_VALUE_END.len(),
            other => return Ok(other),
        }
    }
}

/// Schema-aware end of one `<tool_call>` body (starting right after `<tool_call>`).
/// Mirrors `tools::frame::call_end` and `tools::hy4_frame::call_end`.
pub(crate) fn tool_call_end(body: &str, definitions: &Definitions, b: &mut WorkBudget, eof: bool) -> ToolResult<Scan> {
    match strict_call_end(body, definitions, b, eof)? {
        Scan::Off => Ok(delimited_end(body, ARG_VALUE_START, ARG_VALUE_END).map_or(Scan::Open, Scan::At)),
        other => Ok(other),
    }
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
        let ValueScan::At(val_end, _) = value_end(after_val_open, true, false) else {
            return Err("missing </arg_value> inside <tool_call>".into());
        };
        let raw_val = &after_val_open[..val_end];
        pairs.push((key, raw_val));
        rest = &after_val_open[val_end + ARG_VALUE_END.len()..];
    }
    Ok((name, pairs))
}

fn split_tool_call_body_for<'a>(
    body: &'a str,
    definitions: &Definitions,
    b: &mut WorkBudget,
) -> ToolResult<RawToolCall<'a>> {
    let body = pystr::strip(body);
    let (name_raw, mut rest) = match body.find(ARG_KEY_START) {
        Some(idx) => (&body[..idx], &body[idx..]),
        None => (body, ""),
    };
    let name = pystr::strip(name_raw);
    if name.is_empty() {
        return Err(malformed("missing function name inside <tool_call>", "parameter_tag"));
    }
    let strict_props = strict_parameters(name, definitions, b)?;
    let mut pairs = Vec::new();
    while !rest.is_empty() {
        rest = pystr::lstrip(rest);
        if rest.is_empty() {
            break;
        }
        if !rest.starts_with(ARG_KEY_START) {
            return Err(malformed("unexpected text between <arg_key> tags inside <tool_call>", "parameter_tag"));
        }
        let after_key_open = &rest[ARG_KEY_START.len()..];
        let Some(key_end) = after_key_open.find(ARG_KEY_END) else {
            return Err(malformed("missing </arg_key> inside <tool_call>", "parameter_tag"));
        };
        let key = &after_key_open[..key_end];
        let after_key = pystr::lstrip(&after_key_open[key_end + ARG_KEY_END.len()..]);
        if !after_key.starts_with(ARG_VALUE_START) {
            return Err(malformed("missing <arg_value> after </arg_key> inside <tool_call>", "parameter_tag"));
        }
        let after_val_open = &after_key[ARG_VALUE_START.len()..];
        let val_end = if let Some((properties, root)) = strict_props {
            if let Some(schema) = properties.get(key) {
                let declared = types(schema, root, 0, b)?;
                match strict_value_close(after_val_open, 0, declared, true) {
                    Scan::At(end) => end,
                    Scan::Open => return Err(malformed("missing </arg_value> inside <tool_call>", "parameter_tag")),
                    Scan::Off => after_val_open
                        .find(ARG_VALUE_END)
                        .ok_or_else(|| malformed("missing </arg_value> inside <tool_call>", "parameter_tag"))?,
                    Scan::Broken => unreachable!("strict_value_close does not return Broken"),
                }
            } else {
                match value_end(after_val_open, true, false) {
                    ValueScan::At(end, _) => end,
                    ValueScan::Cut | ValueScan::Wait(_) => {
                        return Err(malformed("missing </arg_value> inside <tool_call>", "parameter_tag"))
                    }
                }
            }
        } else {
            match value_end(after_val_open, true, false) {
                ValueScan::At(end, _) => end,
                ValueScan::Cut | ValueScan::Wait(_) => {
                    return Err(malformed("missing </arg_value> inside <tool_call>", "parameter_tag"))
                }
            }
        };
        pairs.push((key, &after_val_open[..val_end]));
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
    let (name, pairs) = split_tool_call_body_for(block, definitions, b)?;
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
    ignore_eos: bool,
    eos_seen: bool,
    finish_reason: Option<String>,
    buf: String,
    call_wait: CallWait,
    call_checked_len: usize,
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
            ignore_eos: false,
            eos_seen: false,
            finish_reason: None,
            buf: String::new(),
            call_wait: CallWait::Ready,
            call_checked_len: 0,
            reasoning_content: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            malformed: Vec::new(),
        }
    }

    pub fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self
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
        let is_eos = token_id.is_some_and(|id| EOS_TOKEN_IDS.contains(&id));
        if self.ignore_eos && is_eos {
            let trimmed = STOP_TAGS.iter().find_map(|tag| text.strip_suffix(tag)).unwrap_or(text);
            self.buf.push_str(trimmed);
        } else {
            self.buf.push_str(text);
            if is_eos && !STOP_TAGS.iter().any(|t| text.contains(t)) {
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
                    let delims: &[&str] = if self.ignore_eos { &[THINK_END] } else { &THINK_DELIMS };
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, delims) {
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
                    let keep = held_suffix(&self.buf, delims);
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
                    let delims: &[&str] =
                        if self.ignore_eos { &[TOOL_CALL_START, THINK_START] } else { &CONTENT_DELIMS };
                    if let Some((pos, tag)) = Self::earliest_tag(&self.buf, delims) {
                        if pos > 0 {
                            let chunk = &self.buf[..pos];
                            self.content.push_str(chunk);
                            delta.content.push_str(chunk);
                        }
                        self.buf.drain(..pos + tag.len());
                        if tag == TOOL_CALL_START {
                            self.state = ParserState::ToolCall;
                            self.call_wait = CallWait::Ready;
                            self.call_checked_len = 0;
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
                    let keep = held_suffix(&self.buf, delims);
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
                    let stop = (!self.ignore_eos).then(|| Self::earliest_tag(&self.buf, &STOP_TAGS)).flatten();
                    let body = stop.map_or(self.buf.as_str(), |(pos, _)| &self.buf[..pos]);
                    let at_eof = eof || stop.is_some();
                    if !at_eof && self.call_wait != CallWait::Ready && body.len() >= self.call_checked_len {
                        let added = &body.as_bytes()[self.call_checked_len..];
                        let wake = match self.call_wait {
                            CallWait::Ready => true,
                            CallWait::Tag => added.iter().any(|&b| b == b'<' || b == b'>'),
                            CallWait::StringOrTag => {
                                added.iter().any(|&b| matches!(b, b'"' | b'\\' | b'<' | b'>' | 0..0x20))
                            }
                        };
                        if !wake {
                            self.call_checked_len = body.len();
                            return;
                        }
                    }
                    let end = match call_end(body, at_eof) {
                        CallScan::At(i) => Some((i, TOOL_CALL_END)),
                        CallScan::Wait(wait) => {
                            self.call_wait = wait;
                            self.call_checked_len = body.len();
                            None
                        }
                    };
                    if let Some((pos, tag)) = stop.into_iter().chain(end).min_by_key(|(i, _)| *i) {
                        let body = self.buf[..pos].to_string();
                        self.buf.drain(..pos + tag.len());
                        self.call_wait = CallWait::Ready;
                        self.call_checked_len = 0;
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

    #[test]
    fn stream_parser_with_ignore_eos_continues_past_eos_tokens() {
        for eos in EOS_TOKEN_IDS {
            let mut normal = Glm5NextStreamParser::new(false);
            let _ = normal.feed_token(Some(100), "hi");
            let _ = normal.feed_token(Some(eos), "");
            let after = normal.feed_token(Some(101), " dropped");
            assert!(normal.stopped(), "eos={eos}");
            assert!(after.content.is_empty(), "eos={eos}");
        }

        let mut parser = Glm5NextStreamParser::new(true).with_ignore_eos(true);
        let mut reasoning = String::new();
        let mut content = String::new();
        for (id, text) in [
            (Some(100), "plan"),
            (Some(EOS_TOKEN_IDS[0]), ""),
            (Some(101), " more"),
            (Some(EOS_TOKEN_IDS[0]), ENDOFTEXT_TOKEN),
            (Some(102), " still"),
            (Some(EOS_TOKEN_IDS[1]), USER_TOKEN),
            (Some(103), "</think>Hello"),
            (Some(EOS_TOKEN_IDS[0]), "\u{FFFD}<|endoftext|>"),
            (Some(104), " world"),
            (Some(EOS_TOKEN_IDS[2]), OBSERVATION_TOKEN),
            (Some(105), "!"),
        ] {
            let delta = parser.feed_token(id, text);
            reasoning.push_str(&delta.reasoning_content);
            content.push_str(&delta.content);
        }
        // Literal stop-tag text without an EOS token ID stays literal content and does not stop.
        let lit = parser.feed(ENDOFTEXT_TOKEN);
        content.push_str(&lit.content);
        // Open <tool_call> block with decoded and empty EOS tokens must complete without malformed errors.
        let mut tool_calls = Vec::new();
        for (id, text) in [
            (Some(106), "<tool_call>read<arg_key>path</arg_key><arg_value>foo"),
            (Some(EOS_TOKEN_IDS[0]), ENDOFTEXT_TOKEN),
            (Some(EOS_TOKEN_IDS[1]), ""),
            (Some(107), ".txt</arg_value></tool_call>"),
            (Some(108), " done"),
        ] {
            let delta = parser.feed_token(id, text);
            content.push_str(&delta.content);
            tool_calls.extend(delta.tool_calls);
        }
        assert!(!parser.stopped());
        let done = parser.finish("length");
        reasoning.push_str(&done.tail_reasoning_content);
        content.push_str(&done.tail_content);
        assert_eq!(done.finish_reason, "length");
        assert!(done.malformed.is_empty(), "unexpected malformed: {:?}", done.malformed);
        assert_eq!(reasoning, "plan more still");
        assert_eq!(content, format!("Hello\u{FFFD} world!{ENDOFTEXT_TOKEN} done"));
        assert_eq!(done.reasoning_content, "plan more still");
        assert_eq!(done.content, format!("Hello\u{FFFD} world!{ENDOFTEXT_TOKEN} done"));
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(done.tool_calls.len(), 1);
        assert_eq!(
            done.tool_calls[0].get("function").and_then(|f| f.get("name")).and_then(Value::as_str),
            Some("read")
        );
        assert_eq!(
            done.tool_calls[0].get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str),
            Some(r#"{"path":"foo.txt"}"#)
        );
    }
}
