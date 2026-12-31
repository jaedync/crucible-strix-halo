//! DeepSeek-V4.1-Flash (`deepseek_v41` / `deepseek_v41_text`) chat prompt renderer,
//! control-token boundary tokenizer, and spaced DSML tool-call parser/streamer.
//!
//! Protocol summary:
//! - Control tokens: `<｜begin▁of▁sentence｜>`, `<｜end▁of▁sentence｜>`, `<｜System｜>`,
//!   `<｜User｜>`, `<｜Assistant｜>`, `<｜latest_reminder｜>`, `<think>`, `</think>`, `｜DSML｜`,
//!   `<｜deepseek_image｜>`.
//! - DeepSeek-V4.1's `tokenizer.json` marks `<｜System｜>`, `<｜User｜>`, `<｜Assistant｜>`,
//!   `<think>`, `</think>`, `｜DSML｜`, and `<｜latest_reminder｜>` as `normalized: true, special: false`.
//!   `DeepseekV41Tokenizer` therefore uses an `HfPair` (`full` + `plain` with `added_tokens: []`)
//!   with explicit `Segment { text, allow_special }` boundaries so untrusted user content, reasoning,
//!   tool schemas, tool arguments, and tool outputs never emit control token IDs.
//! - Spaced DSML tool calls (`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="...">`,
//!   `<｜DSML｜ parameter name="..." string="true|false">...</｜DSML｜ parameter>`) are parsed and
//!   streamed by the `dsml` submodule, which also backs `Flavor::DeepseekV41` in `crate::tools`.
pub mod dsml;

use crate::exact_cache::ExactCache;
use crate::pyjson;
use crate::tokenizer::{encode_control_segments, find_tokenizer_json, HfPair};
use crate::value::{Dict, Value};
use crate::{Error, Result};
use indexmap::IndexMap;
use regex::Regex;
use std::borrow::{Borrow, Cow};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use tokenizers::normalizers::replace::ReplacePattern;
use tokenizers::normalizers::{Lowercase, NormalizerWrapper, Replace, Sequence, Strip, StripAccents, NFD, NFKC};
use tokenizers::{NormalizedString, Normalizer, Tokenizer};

pub use dsml::{
    closed_json, hold_block_open, param_value, parse_dsml_block, parse_dsml_reply, schema_types, typed_value,
    DeepseekV41Delta, DeepseekV41Finished, DeepseekV41StreamParser, DsmlCall, DsmlReply, DsmlTools,
};

pub const MODEL_TYPE: &str = "deepseek_v41";
pub const TEXT_MODEL_TYPE: &str = "deepseek_v41_text";
pub const VISION_MODEL_TYPE: &str = "deepseek_v41_vision";
pub const DEFAULT_BUDGET: u8 = 75;

pub const BOS: &str = "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
pub const PAD: &str = "<\u{ff5c}\u{2581}pad\u{2581}\u{ff5c}>";
pub const SYSTEM: &str = "<\u{ff5c}System\u{ff5c}>";
pub const USER: &str = "<\u{ff5c}User\u{ff5c}>";
pub const ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
pub const REMINDER: &str = "<\u{ff5c}latest_reminder\u{ff5c}>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_END: &str = "</think>";
pub const DSML: &str = "\u{ff5c}DSML\u{ff5c}";
pub const CALLS_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} calls>";
pub const CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
pub const IMAGE: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
/// Default `<｜deepseek_image｜>` token ID in `deepseek-ai/DeepSeek-V4.1-Flash-1214`.
pub const IMAGE_TOKEN_ID: u32 = 129_264;
/// Zero-width space after `<` turns a literal image token spelling into ordinary BPE text.
pub const IMAGE_ESCAPED: &str = "<\u{200b}\u{ff5c}deepseek_image\u{ff5c}>";

pub const REQUIRED_CONTROL_TOKENS: [&str; 8] = [BOS, EOS, SYSTEM, USER, ASSISTANT, THINK_OPEN, THINK_END, DSML];

const TOOLS_HEAD: &str = concat!(
    "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<\u{ff5c}DSML\u{ff5c} calls>\" block like the following:\n\n",
    "<\u{ff5c}DSML\u{ff5c} calls>\n",
    "<\u{ff5c}DSML\u{ff5c} invoke name=\"$TOOL_NAME\">\n",
    "<\u{ff5c}DSML\u{ff5c} parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</\u{ff5c}DSML\u{ff5c} parameter>\n",
    "...\n",
    "</\u{ff5c}DSML\u{ff5c} invoke>\n",
    "<\u{ff5c}DSML\u{ff5c} invoke name=\"$TOOL_NAME2\">\n",
    "...\n",
    "</\u{ff5c}DSML\u{ff5c} invoke>\n",
    "</\u{ff5c}DSML\u{ff5c} calls>\n\n",
    "String parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n",
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n",
    "Otherwise, output directly after </think> with tool calls or final response.\n\n",
    "### Available Tool Schemas\n\n"
);

const TOOLS_TAIL: &str = "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

const RESPONSE_FORMAT_HEAD: &str =
    "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

/// True when `model_type` identifies a DeepSeek-V4.1 checkpoint.
pub fn is_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

/// Escape literal `<｜deepseek_image｜>` in untrusted text with a zero-width space.
pub fn escape_image(text: &str) -> Cow<'_, str> {
    if text.contains(IMAGE) {
        Cow::Owned(text.replace(IMAGE, IMAGE_ESCAPED))
    } else {
        Cow::Borrowed(text)
    }
}

/// Parse a DeepSeek-V4.1 reasoning effort string:
/// - `"none" | "off"` -> `Ok(None)` (thinking off)
/// - `"minimal" | "low"` -> `Ok(Some(50))`
/// - `"medium" | "high" | "xhigh"` -> `Ok(Some(75))`
/// - `"max"` -> `Ok(Some(100))`
/// - Integer text `"1"..="100"` -> `Ok(Some(n))`
/// - Anything else (`"0"`, `"101"`, negative, non-digits, empty) -> `Err(Error::Value)`.
pub fn parse_effort_str(raw: &str) -> Result<Option<u8>> {
    let trimmed = raw.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'));
    if trimmed.is_empty() || trimmed.len() > 16 {
        return Err(Error::Value(format!(
            "reasoning_effort must be 1-100 or off / none / minimal / low / medium / high / xhigh / max, got {raw:?}"
        )));
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "none" | "off" => return Ok(None),
        "minimal" | "low" => return Ok(Some(50)),
        "medium" | "high" | "xhigh" => return Ok(Some(75)),
        "max" => return Ok(Some(100)),
        _ => {}
    }
    if !lower.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Value(format!(
            "reasoning_effort must be 1-100 or off / none / minimal / low / medium / high / xhigh / max, got {raw:?}"
        )));
    }
    let n: i64 = lower.parse().map_err(|_| {
        Error::Value(format!(
            "reasoning_effort must be 1-100 or off / none / minimal / low / medium / high / xhigh / max, got {raw:?}"
        ))
    })?;
    if !(1..=100).contains(&n) {
        return Err(Error::Value(format!("reasoning_effort must be in 1..=100, got {n}")));
    }
    Ok(Some(n as u8))
}

/// Parse a JSON `reasoning_effort` value (string or integer in `1..=100`; `None` for thinking off).
pub fn parse_effort_value(value: &Value) -> Result<Option<u8>> {
    match value {
        Value::Str(s) => parse_effort_str(s),
        Value::Int(n) => {
            if (1..=100).contains(n) {
                Ok(Some(*n as u8))
            } else {
                Err(Error::Value(format!("reasoning_effort must be in 1..=100, got {n}")))
            }
        }
        other => Err(Error::Value(format!(
            "reasoning_effort must be 1-100 or a named level, got {}",
            other.type_name()
        ))),
    }
}

/// Map Crucible server request fields (`enable_thinking`, `effort_word`, `reasoning_effort`)
/// into DeepSeek-V4.1 `(thinking, budget)`.
pub fn resolve_thinking_controls(
    enable_thinking: bool,
    effort_word: Option<&str>,
    reasoning_effort: &str,
) -> Result<(bool, u8)> {
    let raw = effort_word.unwrap_or(reasoning_effort);
    let parsed = if raw.trim().is_empty() { Some(DEFAULT_BUDGET) } else { parse_effort_str(raw)? };
    Ok((enable_thinking, parsed.unwrap_or(DEFAULT_BUDGET)))
}

/// Generation prefix appended after the final conversation turn when `add_generation_prompt` is true.
pub fn generation_prefix(thinking: bool) -> &'static str {
    if thinking {
        "<\u{ff5c}Assistant\u{ff5c}><think>"
    } else {
        "<\u{ff5c}Assistant\u{ff5c}></think>"
    }
}

/// One segment of an encoded DeepSeek-V4.1 prompt.
/// Only segments with `allow_special == true` may match control token IDs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    pub allow_special: bool,
}

/// Rendering options for DeepSeek-V4.1 prompt encoding.
#[derive(Clone, Debug)]
pub struct PromptOptions<'a> {
    /// OpenAI `tools` list (already filtered by `tool_choice`). Empty offers no tools.
    pub tools: Cow<'a, [Value]>,
    /// Thinking mode on (`<think>`) or off (`</think>`).
    pub thinking: bool,
    /// Numeric reasoning effort budget `1..=100` (default `75`).
    pub budget: u8,
    /// DeepSeek-V4.1 default drop policy when `preserve_thinking` is `None`:
    /// drops historical reasoning in non-tool chats while preserving reasoning in tool conversations.
    pub drop_thinking: bool,
    /// Explicit server-level override:
    /// - `None`: use `drop_thinking` (`drop = drop_thinking && tools.is_empty()`).
    /// - `Some(true)`: preserve reasoning on all assistant turns.
    /// - `Some(false)`: drop reasoning on assistant turns before the last `user` turn while
    ///   preserving reasoning on assistant turns after the last `user` turn (e.g. active tool loops).
    pub preserve_thinking: Option<bool>,
    /// Optional JSON schema object for `## Response Format:`.
    pub response_format: Option<Value>,
    /// Append `<｜Assistant｜><think>` or `<｜Assistant｜></think>` at the end.
    pub add_generation_prompt: bool,
    /// Optional placeholder string emitted for image content parts; `None` refuses image parts.
    pub image_placeholder: Option<String>,
    /// Escape literal `<｜deepseek_image｜>` in untrusted text with zero-width space (default `true`).
    pub escape_image_tokens: bool,
    /// Omit an empty reasoning block on ordinary replies (default `true`). With tools, Recipe 0.2
    /// keeps `<think></think>` on a historical call even when the reasoning is absent.
    pub omit_empty_reasoning: bool,
}

impl Default for PromptOptions<'_> {
    fn default() -> Self {
        PromptOptions {
            tools: Cow::Borrowed(&[]),
            thinking: true,
            budget: DEFAULT_BUDGET,
            drop_thinking: true,
            preserve_thinking: None,
            response_format: None,
            add_generation_prompt: true,
            image_placeholder: None,
            escape_image_tokens: true,
            omit_empty_reasoning: true,
        }
    }
}

impl PromptOptions<'_> {
    /// Apply a named or numeric reasoning effort string to `thinking` and `budget`.
    pub fn with_effort(mut self, effort: &str) -> Result<Self> {
        match parse_effort_str(effort)? {
            None => {
                self.thinking = false;
                self.budget = DEFAULT_BUDGET;
            }
            Some(b) => {
                self.thinking = true;
                self.budget = b;
            }
        }
        Ok(self)
    }

    pub fn with_preserve_thinking(mut self, preserve: bool) -> Self {
        self.preserve_thinking = Some(preserve);
        self.drop_thinking = !preserve;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
    LatestReminder,
}

#[derive(Clone, Debug, Default)]
struct Content {
    text: String,
    /// Byte spans inside `text` that are protocol-emitted `<｜deepseek_image｜>` markers.
    image_spans: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct UserBlock {
    tool: bool,
    content: Content,
    /// Only results with a call ID can exchange positions.
    rank: Option<usize>,
}

#[derive(Clone, Debug)]
struct NormalizedMsg {
    role: Role,
    content: Content,
    reasoning: Option<String>,
    calls: Vec<Value>,
    tool_id: Option<String>,
    blocks: Vec<UserBlock>,
    /// True when this user turn contains at least one genuine `role == "user"` message (not only tool results).
    has_real_user: bool,
    tools: bool,
    response_format: Option<Value>,
}

fn scalar_text(v: &Value) -> Option<String> {
    match v {
        Value::Str(s) => Some(s.clone()),
        Value::Int(i) => Some(i.to_string()),
        Value::Big(s) => Some(s.clone()),
        Value::Bool(true) => Some("True".into()),
        Value::Bool(false) => Some("False".into()),
        Value::Float(f) => Some(pyjson::float_repr(*f)),
        Value::Null | Value::List(_) | Value::Dict(_) => None,
    }
}

fn is_image_part(kind: &str) -> bool {
    matches!(kind, "image_url" | "image" | "input_image")
}

fn extract_content(
    content: Option<&Value>,
    where_field: &str,
    index: usize,
    image_placeholder: Option<&str>,
) -> Result<Content> {
    let Some(v) = content else {
        return Ok(Content::default());
    };
    match v {
        Value::Null => Ok(Content::default()),
        Value::Str(s) => Ok(Content { text: s.clone(), image_spans: Vec::new() }),
        Value::List(parts) => {
            let mut out = String::new();
            let mut image_spans = Vec::new();
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.push_str("\n\n");
                }
                match part {
                    Value::Str(s) => out.push_str(s),
                    Value::Dict(d) => {
                        let name = d.get("type").and_then(Value::as_str).unwrap_or("");
                        if matches!(name, "text" | "input_text" | "output_text") {
                            if let Some(t) = d.get("text").filter(|v| v.truthy()) {
                                let Some(s) = scalar_text(t) else {
                                    return Err(Error::Value(format!(
                                        "messages[{index}].{where_field}: a text part's text must be a string"
                                    )));
                                };
                                out.push_str(&s);
                            }
                        } else if is_image_part(name) {
                            let Some(marker) = image_placeholder else {
                                return Err(Error::Value(format!(
                                    "messages[{index}].{where_field}: images are not served by this DeepSeek-V4.1 build"
                                )));
                            };
                            let start = out.len();
                            out.push_str(marker);
                            let mut at = 0;
                            while let Some(rel) = marker[at..].find(IMAGE) {
                                let hit = at + rel;
                                image_spans.push((start + hit, start + hit + IMAGE.len()));
                                at = hit + IMAGE.len();
                            }
                        } else {
                            let label = if name.is_empty() { "(none)" } else { name };
                            return Err(Error::Value(format!(
                                "messages[{index}].{where_field}: unsupported content part of type {label}"
                            )));
                        }
                    }
                    _ => {
                        return Err(Error::Value(format!(
                            "messages[{index}].{where_field}: unsupported content part"
                        )));
                    }
                }
            }
            Ok(Content { text: out, image_spans })
        }
        other => Ok(Content { text: pyjson::dumps(other), image_spans: Vec::new() }),
    }
}

pub(crate) fn qualified_name(fn_obj: &Dict, namespace: Option<&Value>) -> Option<String> {
    let raw = fn_obj.get("name")?;
    let name = scalar_text(raw).unwrap_or_else(|| pyjson::dumps(raw));
    let mut ns: Option<String> = match namespace {
        None | Some(Value::Null) => None,
        Some(Value::Dict(d)) => d
            .get("name")
            .filter(|x| !x.is_null())
            .map(|x| scalar_text(x).unwrap_or_else(|| pyjson::dumps(x))),
        Some(other) => Some(scalar_text(other).unwrap_or_else(|| pyjson::dumps(other))),
    };
    let bare = if let Some(sep) = name.find("::") {
        ns = Some(name[..sep].to_string());
        &name[sep + 2..]
    } else {
        name.as_str()
    };
    if let Some(prefix) = ns.filter(|s| !s.is_empty()) {
        Some(format!("{prefix}::{bare}"))
    } else {
        Some(bare.to_string())
    }
}

fn tool_function(tool: &Value) -> Result<Value> {
    let Some(tool_dict) = tool.as_dict() else {
        return Err(Error::Value("tools must be a list of objects".into()));
    };
    let src = match tool_dict.get("function") {
        Some(Value::Dict(inner)) => inner,
        _ => tool_dict,
    };
    let ns = tool_dict.get("namespace").filter(|v| !v.is_null()).or_else(|| src.get("namespace"));
    let Some(name) = qualified_name(src, ns) else {
        return Err(Error::Value("a tool has no name".into()));
    };
    let mut description = src.get("description").cloned().unwrap_or_else(|| Value::str(""));
    if let Some(Value::Dict(nd)) = ns {
        if let Some(d) = nd.get("description").filter(|v| v.truthy()) {
            let prefix = scalar_text(d).unwrap_or_else(|| pyjson::dumps(d));
            let own = if description.truthy() {
                scalar_text(&description).unwrap_or_else(|| pyjson::dumps(&description))
            } else {
                String::new()
            };
            description = Value::Str(format!("{prefix}\n{own}"));
        }
    }
    let mut out = Dict::new();
    out.insert("name".into(), Value::Str(name));
    out.insert("description".into(), description);
    out.insert("parameters".into(), src.get("parameters").cloned().unwrap_or_else(|| Value::Dict(Dict::new())));
    Ok(Value::Dict(out))
}

/// Parse tool-call arguments: dict as given; JSON string (up to double-encoded) parsed; else `{"arguments": raw}`.
fn arguments_of(raw: Option<&Value>) -> Dict {
    let mut v = raw.cloned().unwrap_or(Value::Null);
    for _ in 0..2 {
        let Value::Str(s) = &v else { break };
        let trimmed = s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c'));
        if trimmed.is_empty() {
            v = Value::Dict(Dict::new());
            break;
        }
        match pyjson::loads(s) {
            Ok(parsed) => v = parsed,
            Err(_) => break,
        }
    }
    if let Value::Dict(d) = v {
        return d;
    }
    let mut out = Dict::new();
    out.insert("arguments".into(), raw.cloned().unwrap_or(Value::Null));
    out
}

fn call_id(call: &Value) -> &str {
    let Some(d) = call.as_dict() else { return "" };
    if let Some(Value::Str(id)) = d.get("id") {
        if !id.is_empty() {
            return id.as_str();
        }
    }
    if let Some(Value::Dict(f)) = d.get("function") {
        if let Some(Value::Str(id)) = f.get("id") {
            return id.as_str();
        }
    }
    ""
}

fn normalize_messages<M: Borrow<Value>>(messages: &[M], options: &PromptOptions) -> Result<Vec<NormalizedMsg>> {
    if messages.is_empty() {
        return Err(Error::Value("messages must be a non-empty list".into()));
    }
    let mut list = Vec::with_capacity(messages.len());
    let img = options.image_placeholder.as_deref();
    for (i, m) in messages.iter().enumerate() {
        let Some(d) = m.borrow().as_dict() else {
            return Err(Error::Value(format!("messages[{i}]: an object with a role")));
        };
        let Some(rv) = d.get("role") else {
            return Err(Error::Value(format!("messages[{i}]: an object with a role")));
        };
        let role = match rv.as_str() {
            Some("system" | "developer") => Role::System,
            Some("user") => Role::User,
            Some("assistant") => Role::Assistant,
            Some("tool") => Role::Tool,
            Some("latest_reminder") => Role::LatestReminder,
            Some(other) => return Err(Error::Value(format!("messages[{i}]: unknown role {other}"))),
            None => return Err(Error::Value(format!("messages[{i}]: unknown role {}", pyjson::dumps(rv)))),
        };
        let mut msg = NormalizedMsg {
            role,
            content: Content::default(),
            reasoning: None,
            calls: Vec::new(),
            tool_id: None,
            blocks: Vec::new(),
            has_real_user: false,
            tools: false,
            response_format: None,
        };
        match role {
            Role::Assistant => {
                msg.content = extract_content(d.get("content"), "content", i, img)?;
                let rc = match d.get("reasoning_content") {
                    Some(v) if !v.is_null() => Some(v),
                    _ => d.get("reasoning").filter(|v| !v.is_null()),
                };
                if let Some(rc_val) = rc {
                    msg.reasoning = Some(extract_content(Some(rc_val), "reasoning_content", i, None)?.text);
                }
                if let Some(tc) = d.get("tool_calls").filter(|v| v.truthy()) {
                    let Value::List(calls) = tc else {
                        return Err(Error::Value(format!("messages[{i}].tool_calls must be a list")));
                    };
                    msg.calls = calls.clone();
                }
            }
            Role::Tool => {
                msg.content = extract_content(d.get("content"), "content", i, img)?;
                msg.tool_id = match d.get("tool_call_id") {
                    Some(Value::Str(s)) => Some(s.clone()),
                    Some(v) if v.truthy() => Some(pyjson::dumps(v)),
                    _ => None,
                };
            }
            _ => {
                msg.content = extract_content(d.get("content"), "content", i, img)?;
            }
        }
        list.push(msg);
    }

    let schema = options.response_format.as_ref().filter(|rf| rf.truthy()).cloned();
    if !options.tools.is_empty() || schema.is_some() {
        if list[0].role != Role::System {
            list.insert(
                0,
                NormalizedMsg {
                    role: Role::System,
                    content: Content::default(),
                    reasoning: None,
                    calls: Vec::new(),
                    tool_id: None,
                    blocks: Vec::new(),
                    has_real_user: false,
                    tools: false,
                    response_format: None,
                },
            );
        }
        list[0].tools = !options.tools.is_empty();
        list[0].response_format = schema;
    }

    let mut merged: Vec<NormalizedMsg> = Vec::with_capacity(list.len());
    let mut order: HashMap<String, usize> = HashMap::new();
    for m in list {
        if m.role == Role::Assistant && !m.calls.is_empty() {
            order.clear();
            for (k, c) in m.calls.iter().enumerate() {
                if !matches!(c, Value::Dict(_)) {
                    return Err(Error::Value("tool_calls entries must be objects".into()));
                }
                let id = call_id(c);
                if !id.is_empty() {
                    order.entry(id.to_string()).or_insert(k);
                }
            }
        }
        if matches!(m.role, Role::Tool | Role::User) {
            let is_tool = m.role == Role::Tool;
            let rank = m.tool_id.as_ref().filter(|_| !order.is_empty()).map(|id| order.get(id).copied().unwrap_or(0));
            let block = UserBlock { tool: is_tool, content: m.content, rank };
            if let Some(last) = merged.last_mut().filter(|prev| prev.role == Role::User) {
                last.blocks.push(block);
                if !is_tool {
                    last.has_real_user = true;
                }
            } else {
                merged.push(NormalizedMsg {
                    role: Role::User,
                    content: Content::default(),
                    reasoning: None,
                    calls: Vec::new(),
                    tool_id: None,
                    blocks: vec![block],
                    has_real_user: !is_tool,
                    tools: false,
                    response_format: None,
                });
            }
        } else {
            merged.push(m);
        }
    }

    for m in &mut merged {
        let mut tool_blocks: Vec<UserBlock> = m.blocks.iter().filter(|b| b.rank.is_some()).cloned().collect();
        if tool_blocks.len() < 2 {
            continue;
        }
        tool_blocks.sort_by_key(|b| b.rank);
        let mut it = tool_blocks.into_iter();
        for b in &mut m.blocks {
            if b.rank.is_some() {
                *b = it.next().expect("same tool block count");
            }
        }
    }

    Ok(merged)
}

fn push_segment(segs: &mut Vec<Segment>, text: &str, allow_special: bool) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = segs.last_mut().filter(|s| s.allow_special == allow_special) {
        last.text.push_str(text);
    } else {
        segs.push(Segment { text: text.to_owned(), allow_special });
    }
}

// Recipe 0.2 encodes each plain region between control tokens as one BPE input.
// Scan only template text. Data can join the surrounding punctuation but cannot add controls.
fn push_sp(segs: &mut Vec<Segment>, text: impl AsRef<str>) {
    static CONTROLS: LazyLock<Regex> = LazyLock::new(|| {
        let names = REQUIRED_CONTROL_TOKENS.into_iter().chain([REMINDER, IMAGE]);
        Regex::new(&names.map(regex::escape).collect::<Vec<_>>().join("|")).expect("escaped control tokens")
    });
    let text = text.as_ref();
    let mut at = 0;
    for token in CONTROLS.find_iter(text) {
        push_segment(segs, &text[at..token.start()], false);
        push_segment(segs, token.as_str(), true);
        at = token.end();
    }
    push_segment(segs, &text[at..], false);
}

fn push_dt(segs: &mut Vec<Segment>, text: &str, escape_images: bool) {
    let text = if escape_images { escape_image(text) } else { Cow::Borrowed(text) };
    push_segment(segs, &text, false);
}

fn push_content(segs: &mut Vec<Segment>, content: &Content, escape_images: bool) {
    let mut at = 0;
    for &(start, end) in &content.image_spans {
        push_dt(segs, &content.text[at..start], escape_images);
        push_sp(segs, &content.text[start..end]);
        at = end;
    }
    push_dt(segs, &content.text[at..], escape_images);
}

/// The JSON line of each tool function. Agent clients send the same tools with every turn.
fn tool_lines(tools: &[Value], escape_images: bool) -> Result<Arc<String>> {
    static LINES: ExactCache<String> = ExactCache::new();
    LINES.get_or_compute(if escape_images { "escape" } else { "" }, &[tools], String::len, || {
        let mut lines = String::new();
        for (i, tool) in tools.iter().enumerate() {
            if i > 0 {
                lines.push('\n');
            }
            let line = pyjson::dumps(&tool_function(tool)?);
            lines.push_str(&if escape_images { escape_image(&line) } else { Cow::Borrowed(line.as_str()) });
        }
        Ok(lines)
    })
}

fn render_tools(segs: &mut Vec<Segment>, tools: &[Value], escape_images: bool) -> Result<()> {
    push_sp(segs, TOOLS_HEAD);
    push_segment(segs, &tool_lines(tools, escape_images)?, false);
    push_sp(segs, TOOLS_TAIL);
    Ok(())
}

fn is_safe_dsml_attr(s: &str) -> bool {
    !s.is_empty() && !s.bytes().any(|b| matches!(b, b'"' | b'<' | b'>' | b'\r' | b'\n'))
}

fn render_calls(segs: &mut Vec<Segment>, calls: &[Value], escape_images: bool) -> Result<()> {
    push_sp(segs, format!("\n\n{CALLS_OPEN}\n"));
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            push_sp(segs, "\n");
        }
        let Some(c_dict) = c.as_dict() else {
            return Err(Error::Value("tool_calls entries must be objects".into()));
        };
        let fn_val = match c_dict.get("function") {
            Some(v) if !v.is_null() => v,
            _ => c,
        };
        let Some(fn_dict) = fn_val.as_dict() else {
            return Err(Error::Value("a tool call's function must be an object".into()));
        };
        let ns = c_dict.get("namespace").filter(|v| !v.is_null()).or_else(|| fn_dict.get("namespace"));
        let Some(name) = qualified_name(fn_dict, ns) else {
            return Err(Error::Value("a tool call has no name".into()));
        };
        if !is_safe_dsml_attr(&name) {
            return Err(Error::Value("a tool call name contains invalid DSML attribute characters".into()));
        }
        push_sp(segs, format!("<{DSML} invoke name=\""));
        push_dt(segs, &name, escape_images);
        push_sp(segs, "\">\n");
        let args = arguments_of(fn_dict.get("arguments"));
        for (j, (k, v)) in args.iter().enumerate() {
            if !is_safe_dsml_attr(k) {
                return Err(Error::Value("a tool call argument name contains invalid DSML attribute characters".into()));
            }
            if j > 0 {
                push_sp(segs, "\n");
            }
            push_sp(segs, format!("<{DSML} parameter name=\""));
            push_dt(segs, k, escape_images);
            if let Value::Str(s) = v {
                push_sp(segs, "\" string=\"true\">");
                push_dt(segs, s, escape_images);
            } else {
                push_sp(segs, "\" string=\"false\">");
                push_dt(segs, &pyjson::dumps(v), escape_images);
            }
            push_sp(segs, format!("</{DSML} parameter>"));
        }
        push_sp(segs, format!("\n</{DSML} invoke>"));
    }
    push_sp(segs, format!("\n{CALLS_CLOSE}"));
    Ok(())
}

/// Encode OpenAI-shaped messages into DeepSeek-V4.1 protocol/data segments.
pub fn encode_segments<M: Borrow<Value>>(messages: &[M], options: &PromptOptions) -> Result<Vec<Segment>> {
    if !(1..=100).contains(&options.budget) {
        return Err(Error::Value(
            "reasoning_effort must be 1-100 or off / none / minimal / low / medium / high / xhigh / max".into(),
        ));
    }
    let msgs = normalize_messages(messages, options)?;
    let has_tools = msgs.first().is_some_and(|m| m.tools);
    let last_real_user = msgs.iter().rposition(|m| m.role == Role::User && m.has_real_user);
    let thinking = options.thinking;
    let esc = options.escape_image_tokens;

    let mut segs = Vec::new();
    push_sp(&mut segs, BOS);
    for (idx, m) in msgs.iter().enumerate() {
        if idx == 0 && (thinking || m.role == Role::System) {
            push_sp(&mut segs, SYSTEM);
        }
        if idx == 0 && thinking {
            push_sp(
                &mut segs,
                format!(
                    "Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n",
                    options.budget
                ),
            );
        }
        match m.role {
            Role::System => {
                if idx > 0 {
                    push_sp(&mut segs, SYSTEM);
                }
                push_content(&mut segs, &m.content, esc);
                if m.tools {
                    push_sp(&mut segs, "\n\n");
                    render_tools(&mut segs, &options.tools, esc)?;
                }
                if let Some(rf) = &m.response_format {
                    push_sp(&mut segs, RESPONSE_FORMAT_HEAD);
                    push_dt(&mut segs, &pyjson::dumps(rf), esc);
                }
            }
            Role::User => {
                push_sp(&mut segs, USER);
                for (k, b) in m.blocks.iter().enumerate() {
                    if k > 0 {
                        push_sp(&mut segs, "\n\n");
                    }
                    if b.tool {
                        push_sp(&mut segs, "<tool_result>");
                    }
                    push_content(&mut segs, &b.content, esc);
                    if b.tool {
                        push_sp(&mut segs, "</tool_result>");
                    }
                }
            }
            Role::LatestReminder => {
                push_sp(&mut segs, REMINDER);
                push_content(&mut segs, &m.content, esc);
            }
            Role::Assistant => {
                push_sp(&mut segs, ASSISTANT);
                let drop_this = match options.preserve_thinking {
                    Some(true) => false,
                    Some(false) => last_real_user.is_some_and(|u| idx < u),
                    None => options.drop_thinking && !has_tools,
                };
                if thinking && !drop_this {
                    let keep_empty = has_tools && !m.calls.is_empty();
                    if keep_empty
                        || m.reasoning.as_ref().is_some_and(|s| !options.omit_empty_reasoning || !s.is_empty())
                    {
                        push_sp(&mut segs, THINK_OPEN);
                        push_dt(&mut segs, m.reasoning.as_deref().unwrap_or_default(), esc);
                    }
                }
                push_sp(&mut segs, THINK_END);
                push_content(&mut segs, &m.content, esc);
                if !m.calls.is_empty() {
                    render_calls(&mut segs, &m.calls, esc)?;
                }
                push_sp(&mut segs, EOS);
            }
            Role::Tool => unreachable!("tool messages are merged into user turns"),
        }
    }
    if options.add_generation_prompt {
        push_sp(&mut segs, generation_prefix(thinking));
    }
    Ok(segs)
}

/// Render OpenAI-shaped messages into a single DeepSeek-V4.1 prompt string.
pub fn render_prompt(messages: &[Value], options: &PromptOptions) -> Result<String> {
    let segs = encode_segments(messages, options)?;
    Ok(segs.iter().map(|s| s.text.as_str()).collect())
}

/// Control-token boundary tokenizer for DeepSeek-V4.1.
///
/// DeepSeek-V4.1's `tokenizer.json` marks several control tokens (`<｜System｜>`, `<｜User｜>`,
/// `<｜Assistant｜>`, `<think>`, `</think>`, `｜DSML｜`, `<｜latest_reminder｜>`) as
/// `normalized: true, special: false`, which `ContentEncoder` rejects. This tokenizer keeps an
/// `HfPair` (`full` + `plain` with `added_tokens: []`) and matches control tokens only on segments
/// explicitly marked `allow_special: true`.
pub struct DeepseekV41Tokenizer {
    pair: HfPair,
    control_ids: IndexMap<String, u32>,
    id_to_control: HashMap<u32, String>,
    control_re: Option<Regex>,
    pub tokenizer_path: Option<PathBuf>,
}

impl DeepseekV41Tokenizer {
    /// Construct from the JSON contents of a DeepSeek-V4.1 `tokenizer.json`.
    pub fn from_json(text: &str) -> Result<Self> {
        Self::from_json_with_path(text, None)
    }

    fn from_json_with_path(text: &str, tokenizer_path: Option<PathBuf>) -> Result<Self> {
        let pair = HfPair::from_json(text)?;
        let mut added: Vec<(u32, String)> =
            pair.full.get_added_tokens_decoder().into_iter().map(|(id, t)| (id, t.content)).collect();
        added.sort();
        if added.iter().any(|(_, content)| content.is_empty()) {
            return Err(Error::Tokenizer("The DeepSeek-V4.1 checkpoint tokenizer contains an empty added token.".into()));
        }
        let mut control_ids: IndexMap<String, u32> = added.into_iter().map(|(id, content)| (content, id)).collect();
        for token in REQUIRED_CONTROL_TOKENS {
            if !control_ids.contains_key(token) {
                if let Some(id) = pair.full.token_to_id(token) {
                    control_ids.insert(token.to_string(), id);
                } else {
                    return Err(Error::Tokenizer(format!(
                        "The DeepSeek-V4.1 checkpoint tokenizer is missing required control token {token}."
                    )));
                }
            }
        }
        if !control_ids.contains_key(IMAGE) {
            if let Some(id) = pair.full.token_to_id(IMAGE) {
                control_ids.insert(IMAGE.to_string(), id);
            }
        }
        let mut names: Vec<&String> = control_ids.keys().collect();
        names.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));
        let control_re = if names.is_empty() {
            None
        } else {
            let alt = names.iter().map(|n| regex::escape(n)).collect::<Vec<_>>().join("|");
            Some(Regex::new(&alt).map_err(|e| Error::Tokenizer(e.to_string()))?)
        };
        let id_to_control = control_ids.iter().map(|(k, v)| (*v, k.clone())).collect();
        Ok(DeepseekV41Tokenizer { pair, control_ids, id_to_control, control_re, tokenizer_path })
    }

    /// Load from a `tokenizer.json` file path.
    pub fn from_hf(path: &Path) -> Result<Self> {
        let text = crate::fs_bounded::read_regular_utf8_bounded(path, crate::fs_bounded::MAX_TOKENIZER_JSON_BYTES)
            .map_err(|e| Error::io(path, e))?;
        Self::from_json_with_path(&text, Some(path.to_path_buf()))
    }

    /// Load `tokenizer.json` (or `tokenizer-compat/tokenizer.json`) from a checkpoint directory.
    pub fn load(checkpoint: &Path) -> Result<Self> {
        let Some(path) = find_tokenizer_json(checkpoint) else {
            return Err(Error::Tokenizer(format!(
                "No DeepSeek-V4.1 tokenizer.json found in {}.",
                checkpoint.display()
            )));
        };
        Self::from_hf(&path)
    }

    pub fn hf_tokenizer(&self) -> &Tokenizer {
        &self.pair.full
    }

    pub fn plain_tokenizer(&self) -> &Tokenizer {
        &self.pair.plain
    }

    /// Tokenize a single segment. When `allow_special` is false, tokenizes strictly via `pair.plain`
    /// so literal control-token spellings inside untrusted text never produce control token IDs.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Result<Vec<u32>> {
        self.tokenize_segments(&[(text, allow_special)]).map(|ids| ids.into_iter().flatten().collect())
    }

    /// tokenize_segment for each (text, allow_special), with one batch for the plain text of all segments.
    pub fn tokenize_segments(&self, segments: &[(&str, bool)]) -> Result<Vec<Vec<u32>>> {
        let controls = self.control_re.as_ref().map(|re| (re, &self.control_ids));
        encode_control_segments(&self.pair.plain, controls, segments)
    }

    /// Tokenize a sequence of rendered protocol/data segments.
    pub fn encode_segments(&self, segments: &[Segment]) -> Result<Vec<u32>> {
        let segments: Vec<(&str, bool)> = segments.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        Ok(self.tokenize_segments(&segments)?.concat())
    }

    /// Render and tokenize a chat conversation with safe control-token boundaries.
    pub fn encode_chat(&self, messages: &[Value], options: &PromptOptions) -> Result<Vec<u32>> {
        let segments = encode_segments(messages, options)?;
        self.encode_segments(&segments)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.control_ids.get(token).copied().or_else(|| self.pair.full.token_to_id(token))
    }

    pub fn control_id(&self, token: &str) -> Option<u32> {
        self.control_ids.get(token).copied()
    }

    pub fn id_to_control(&self, id: u32) -> Option<&str> {
        self.id_to_control.get(&id).map(String::as_str)
    }

    pub fn stop_ids(&self) -> Vec<u32> {
        self.token_to_id(EOS).into_iter().collect()
    }

    pub fn think_end_id(&self) -> Option<u32> {
        self.token_to_id(THINK_END)
    }

    pub fn dsml_id(&self) -> Option<u32> {
        self.token_to_id(DSML)
    }

    pub fn image_token_id(&self) -> Option<u32> {
        self.token_to_id(IMAGE)
    }

    /// Decode token IDs without stripping special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        self.pair.full.decode(ids, false).map_err(|e| Error::Tokenizer(e.to_string()))
    }

    /// Build the deterministic Engram compressed token lookup matching upstream
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/engram.py::build_compressed_token_map`.
    ///
    /// Returns `(lookup, compressed_vocab_size)` where `lookup.len() == vocab_size` and
    /// every token ID maps into `0..compressed_vocab_size`.
    pub fn build_engram_token_map(&self) -> Result<(Vec<i32>, usize)> {
        const SENTINEL: &str = "\u{e000}";
        let mk_replace = |pattern: ReplacePattern, content: &str| -> Result<NormalizerWrapper> {
            Replace::new(pattern, content)
                .map(NormalizerWrapper::Replace)
                .map_err(|e| Error::Tokenizer(e.to_string()))
        };
        let normalizer = Sequence::new(vec![
            NormalizerWrapper::NFKC(NFKC),
            NormalizerWrapper::NFD(NFD),
            NormalizerWrapper::StripAccents(StripAccents),
            NormalizerWrapper::Lowercase(Lowercase),
            mk_replace(ReplacePattern::Regex(r"[ \t\r\n]+".into()), " ")?,
            mk_replace(ReplacePattern::Regex(r"^ $".into()), SENTINEL)?,
            NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
            mk_replace(ReplacePattern::String(SENTINEL.into()), " ")?,
        ]);

        let vocab_size = self.pair.full.get_vocab_size(true);
        let mut key_to_new: HashMap<String, i32> = HashMap::with_capacity(vocab_size);
        let mut lookup: Vec<i32> = Vec::with_capacity(vocab_size);
        for token_id in 0..vocab_size {
            let tid = token_id as u32;
            let text = self.pair.full.decode(&[tid], false).map_err(|e| Error::Tokenizer(e.to_string()))?;
            let key = if text.contains('\u{fffd}') {
                self.pair.full.id_to_token(tid).unwrap_or_default()
            } else {
                let mut ns = NormalizedString::from(text.as_str());
                normalizer.normalize(&mut ns).map_err(|e| Error::Tokenizer(e.to_string()))?;
                let normalized = ns.get();
                if normalized.is_empty() {
                    text
                } else {
                    normalized.to_owned()
                }
            };
            let next_id = i32::try_from(key_to_new.len())
                .map_err(|_| Error::Tokenizer("Engram compressed vocab exceeds i32 range.".into()))?;
            let new_id = *key_to_new.entry(key).or_insert(next_id);
            lookup.push(new_id);
        }
        Ok((lookup, key_to_new.len()))
    }
}

/// Read `[think_end_id, dsml_id, -1]` marker IDs for `sched::backend::family_markers` directly from
/// a checkpoint's `tokenizer.json` without initializing the BPE encoder. Returns `[-1, -1, -1]` when
/// `tokenizer.json` is absent or malformed.
pub fn marker_ids(checkpoint: &Path) -> [i64; 3] {
    let Some(path) = find_tokenizer_json(checkpoint) else {
        return [-1, -1, -1];
    };
    let Ok(text) = crate::fs_bounded::read_regular_utf8_bounded(&path, crate::fs_bounded::MAX_TOKENIZER_JSON_BYTES) else {
        return [-1, -1, -1];
    };
    let Ok(doc) = serde_json::from_str::<serde_json::Value>(&text) else {
        return [-1, -1, -1];
    };
    let mut think_end = -1i64;
    let mut dsml = -1i64;
    if let Some(added) = doc.get("added_tokens").and_then(|v| v.as_array()) {
        for entry in added {
            let content = entry.get("content").and_then(|v| v.as_str());
            let id = entry.get("id").and_then(|v| v.as_i64());
            if let (Some(content), Some(id)) = (content, id) {
                if content == THINK_END {
                    think_end = id;
                } else if content == DSML {
                    dsml = id;
                }
            }
        }
    }
    if let Some(vocab) = doc.get("model").and_then(|m| m.get("vocab")).and_then(|v| v.as_object()) {
        if think_end < 0 {
            if let Some(id) = vocab.get(THINK_END).and_then(|v| v.as_i64()) {
                think_end = id;
            }
        }
        if dsml < 0 {
            if let Some(id) = vocab.get(DSML).and_then(|v| v.as_i64()) {
                dsml = id;
            }
        }
    }
    [think_end, dsml, -1]
}

/// Read the `<｜deepseek_image｜>` token ID directly from a checkpoint's `tokenizer.json` via a bounded
/// regular-file read without initializing the full BPE tokenizer.
pub fn image_token_id_from_checkpoint(checkpoint: &Path) -> Option<u32> {
    let path = find_tokenizer_json(checkpoint)?;
    let text = crate::fs_bounded::read_regular_utf8_bounded(&path, crate::fs_bounded::MAX_TOKENIZER_JSON_BYTES).ok()?;
    let doc = serde_json::from_str::<serde_json::Value>(&text).ok()?;
    let mut from_added: Option<u32> = None;
    if let Some(added) = doc.get("added_tokens").and_then(|v| v.as_array()) {
        for entry in added {
            if entry.get("content").and_then(|v| v.as_str()) == Some(IMAGE) {
                if let Some(id) = entry.get("id").and_then(|v| v.as_u64()).and_then(|v| u32::try_from(v).ok()) {
                    // Match DeepseekV41Tokenizer's sorted (id, content) map insertion where higher ID wins on ties.
                    from_added = Some(from_added.map_or(id, |prev| prev.max(id)));
                }
            }
        }
    }
    if from_added.is_some() {
        return from_added;
    }
    doc.get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(|v| v.as_object())
        .and_then(|vocab| vocab.get(IMAGE))
        .and_then(|v| v.as_u64())
        .and_then(|v| u32::try_from(v).ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_tool_lines_equal_the_line_of_each_tool() {
        let tools = pyjson::loads(
            r#"[{"type":"function","function":{"name":"a","description":"see <｜deepseek_image｜>","parameters":{"z":1,"b":1.0}}},
                {"name":"b","namespace":{"name":"n","description":"é"}}, {"function":{"name":"b","parameters":{"b":1.0,"z":1}}}]"#,
        )
        .unwrap();
        let tools = tools.as_list().unwrap();
        for tools in [tools, &tools[..1], &tools[1..]] {
            for escape_images in [true, false, true, false, true, false] {
                let line = |tool| {
                    let line = pyjson::dumps(&tool_function(tool).unwrap());
                    if escape_images { escape_image(&line).into_owned() } else { line }
                };
                let expected: Vec<String> = tools.iter().map(line).collect();
                assert_eq!(*tool_lines(tools, escape_images).unwrap(), expected.join("\n"));
            }
        }
        for _ in 0..3 {
            assert!(tool_lines(&[tools[0].clone(), Value::Null], true).is_err());
        }
    }
}
