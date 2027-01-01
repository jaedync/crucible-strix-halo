//! The Qwen4 chat encoder (server/qwen4_format.py Qwen4ChatEncoder, prepare_chat_inputs, template_effort): the
//! conversation becomes an ordered list of segments; a data segment is client text (plain BPE), a control segment
//! holds the protocol's control tokens. Inputs are [Value]s as json.loads made them, so every type rule of the
//! Python original (what is skipped, what is an error) holds here too.
use crate::exact_cache::ExactCache;
use crate::pyjson;
use crate::pystr;
use crate::segment_text::SegmentText;
use crate::tokenizer::SegmentTokenizer;
use crate::value::{Dict, Value};
use crate::{Error, Result};
use std::borrow::{Borrow, Cow};
use std::fmt::Write as _;
use std::sync::Arc;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const IGNORE_INDEX: i64 = -100;
pub const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
pub const SUPPORTED_REASONING_EFFORTS: [&str; 4] = ["xhigh", "high", "low", "off"];

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub text: SegmentText,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: String,
}

/// The keyword arguments of Qwen4ChatEncoder.encode. Value::Null stands for Python None.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Value,
    pub reasoning_effort: Value,
    pub preserve_thinking: Value,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions {
            add_generation_prompt: false,
            enable_thinking: Value::Null,
            reasoning_effort: Value::Null,
            preserve_thinking: Value::Bool(true),
        }
    }
}

fn type_err<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Type(what.into()))
}

fn value_err<T>(what: impl Into<String>) -> Result<T> {
    Err(Error::Value(what.into()))
}

/// Error returned by [py_repr_with_limit] and [py_str_with_limit] when output exceeds size or nesting bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyReprLimitError {
    OutputTooLarge,
    TooDeep,
}

impl PyReprLimitError {
    pub const fn is_output_too_large(self) -> bool {
        matches!(self, Self::OutputTooLarge)
    }

    pub const fn is_too_deep(self) -> bool {
        matches!(self, Self::TooDeep)
    }
}

impl std::fmt::Display for PyReprLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutputTooLarge => f.write_str("repr output exceeds byte limit"),
            Self::TooDeep => f.write_str("repr value exceeds maximum nesting depth"),
        }
    }
}

impl std::error::Error for PyReprLimitError {}

struct BoundedReprWriter {
    out: String,
    max_bytes: usize,
}

impl BoundedReprWriter {
    fn check_grow(&self, add: usize) -> std::result::Result<(), PyReprLimitError> {
        match self.out.len().checked_add(add) {
            Some(total) if total <= self.max_bytes => Ok(()),
            _ => Err(PyReprLimitError::OutputTooLarge),
        }
    }

    fn push_str(&mut self, s: &str) -> std::result::Result<(), PyReprLimitError> {
        self.check_grow(s.len())?;
        self.out.push_str(s);
        Ok(())
    }

    fn push_char(&mut self, c: char) -> std::result::Result<(), PyReprLimitError> {
        self.check_grow(c.len_utf8())?;
        self.out.push(c);
        Ok(())
    }

    fn write_py_string(&mut self, s: &str) -> std::result::Result<(), PyReprLimitError> {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
        self.push_char(quote)?;
        for c in s.chars() {
            match c {
                '\\' => self.push_str("\\\\")?,
                '\n' => self.push_str("\\n")?,
                '\r' => self.push_str("\\r")?,
                '\t' => self.push_str("\\t")?,
                c if c == quote => {
                    self.check_grow(2)?;
                    self.out.push('\\');
                    self.out.push(c);
                }
                c if (c as u32) < 0x20 || (0x7f..=0x9f).contains(&(c as u32)) => {
                    let b = c as u32 as u8;
                    self.check_grow(4)?;
                    self.out.push_str("\\x");
                    self.out.push(HEX[(b >> 4) as usize] as char);
                    self.out.push(HEX[(b & 0x0f) as usize] as char);
                }
                c => self.push_char(c)?,
            }
        }
        self.push_char(quote)
    }

    fn write_value(&mut self, v: &Value, depth: usize, max_depth: usize) -> std::result::Result<(), PyReprLimitError> {
        if depth > max_depth {
            return Err(PyReprLimitError::TooDeep);
        }
        match v {
            Value::Null => self.push_str("None"),
            Value::Bool(true) => self.push_str("True"),
            Value::Bool(false) => self.push_str("False"),
            Value::Int(i) => self.push_str(&i.to_string()),
            Value::Big(s) => self.push_str(s),
            Value::Float(f) => self.push_str(&pyjson::float_repr(*f)),
            Value::Str(s) => self.write_py_string(s),
            Value::List(items) => {
                self.push_char('[')?;
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        self.push_str(", ")?;
                    }
                    self.write_value(item, depth + 1, max_depth)?;
                }
                self.push_char(']')
            }
            Value::Dict(d) => {
                self.push_char('{')?;
                for (idx, (k, item)) in d.iter().enumerate() {
                    if idx > 0 {
                        self.push_str(", ")?;
                    }
                    self.write_py_string(k)?;
                    self.push_str(": ")?;
                    self.write_value(item, depth + 1, max_depth)?;
                }
                self.push_char('}')
            }
        }
    }
}

/// Streaming single-buffer Python repr bounded by `max_bytes` (checked before every push) and `max_depth`.
pub fn py_repr_with_limit(
    v: &Value,
    max_bytes: usize,
    max_depth: usize,
) -> std::result::Result<String, PyReprLimitError> {
    let mut writer = BoundedReprWriter { out: String::new(), max_bytes };
    writer.write_value(v, 0, max_depth)?;
    Ok(writer.out)
}

/// Streaming single-buffer Python str bounded by `max_bytes` and `max_depth`.
pub fn py_str_with_limit(
    v: &Value,
    max_bytes: usize,
    max_depth: usize,
) -> std::result::Result<String, PyReprLimitError> {
    match v {
        Value::Str(s) => {
            if s.len() > max_bytes {
                Err(PyReprLimitError::OutputTooLarge)
            } else {
                Ok(s.clone())
            }
        }
        _ => py_repr_with_limit(v, max_bytes, max_depth),
    }
}

/// Python str(value): the text of a scalar; containers as repr (only compared with each other, see
/// _tool_call_id_index).
pub fn py_str(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        _ => py_repr(v),
    }
}

/// Python repr of a JSON-like value (str repr: single quotes unless the text holds one and no double quote).
pub fn py_repr(v: &Value) -> String {
    py_repr_with_limit(v, usize::MAX, usize::MAX).expect("unbounded py_repr cannot hit limit")
}

/// template_effort: Crucible's thinking switch and the client's effort word to Qwen4's word.
pub fn template_effort(thinking: &Value, word: &Value, level: &Value) -> &'static str {
    if !thinking.truthy() {
        return "off";
    }
    match word.as_str() {
        Some("xhigh" | "max") => "xhigh",
        Some("low" | "minimal") => "low",
        _ if word.is_null() && level.as_str() == Some("low") => "low",
        _ => "high",
    }
}

/// The prompt instruction of tool_choice, in the first system message. wrap makes a list item of a new message; the
/// other messages stay as they are.
pub fn with_tool_choice_instruction<M: Borrow<Value>>(
    mut messages: Vec<M>,
    tool_choice: &Value,
    wrap: impl Fn(Value) -> M,
) -> Result<Vec<M>> {
    let instruction = if tool_choice.as_str() == Some("required") {
        "Call one of the available tools. Do not give a text-only answer.".to_string()
    } else if let Some(choice) = tool_choice.as_dict() {
        let Some(function) = choice.get("function") else { return type_err("KeyError: 'function'") };
        let Some(function) = function.as_dict() else { return type_err("tool_choice function is not a dict") };
        let Some(name) = function.get("name") else { return type_err("KeyError: 'name'") };
        let Some(name) = name.as_str() else { return type_err("can only concatenate str (not a name)") };
        format!("Call the function {name}. Do not call another function.")
    } else {
        return Ok(messages);
    };
    let system = match messages.first().map(Borrow::borrow) {
        None => None,
        Some(Value::Dict(m)) => match m.get("role") {
            Some(role) => (role.as_str() == Some("system")).then_some(m),
            None => return type_err("KeyError: 'role'"),
        },
        Some(_) => return type_err("messages[0] is not a dict"),
    };
    if let Some(first) = system {
        let Some(content) = first.get("content") else { return type_err("KeyError: 'content'") };
        let Some(content) = content.as_str() else {
            return type_err("can only concatenate str (not the content) to str");
        };
        let mut merged = first.clone();
        merged.insert("content".into(), Value::Str(format!("{content}\n\n{instruction}")));
        messages[0] = wrap(Value::Dict(merged));
    } else {
        let mut system = Dict::new();
        system.insert("role".into(), Value::str("system"));
        system.insert("content".into(), Value::Str(instruction));
        messages.insert(0, wrap(Value::Dict(system)));
    }
    Ok(messages)
}

/// prepare_chat_inputs: tool_choice's prompt instruction, and the tools that the prompt advertises.
pub fn prepare_chat_inputs(messages: &[Value], tools: &Value, tool_choice: &Value) -> Result<(Vec<Value>, Value)> {
    let prepared = with_tool_choice_instruction(messages.to_vec(), tool_choice, |message| message)?;
    let available = if tool_choice.as_str() == Some("none") { Value::List(Vec::new()) } else { tools.clone() };
    Ok((prepared, available))
}

pub struct Qwen4ChatEncoder {
    pub strict_arguments: bool,
    pub reorder_tool_results: bool,
}

impl Default for Qwen4ChatEncoder {
    fn default() -> Self {
        Qwen4ChatEncoder { strict_arguments: true, reorder_tool_results: true }
    }
}

/// THINKING_MAPPING after the checks: None for a conflict.
fn thinking_mapping(enable: Option<bool>, effort: Option<&str>) -> Option<&'static str> {
    match (enable, effort) {
        (None | Some(true), None) => Some("high"),
        (None, Some("off")) | (Some(false), None | Some("off")) => Some("off"),
        (None | Some(true), Some("low")) => Some("low"),
        (None | Some(true), Some("high")) => Some("high"),
        (None | Some(true), Some("xhigh")) => Some("xhigh"),
        _ => None,
    }
}

impl Qwen4ChatEncoder {
    pub fn normalize_thinking_controls(enable_thinking: &Value, reasoning_effort: &Value) -> Result<&'static str> {
        let enable = match enable_thinking {
            Value::Null => None,
            Value::Bool(b) => Some(*b),
            other => {
                return value_err(format!(
                    "unsupported enable_thinking value: {}, expected True, False, or None",
                    py_repr(other)
                ))
            }
        };
        let effort = match reasoning_effort {
            Value::Null => None,
            Value::Str(s) if s == "none" => Some("off"),
            Value::Str(s) if SUPPORTED_REASONING_EFFORTS.contains(&s.as_str()) => Some(s.as_str()),
            other => {
                return value_err(format!(
                    "unsupported reasoning_effort value: {}, expected one of ('xhigh', 'high', 'low', 'off')",
                    py_repr(other)
                ))
            }
        };
        thinking_mapping(enable, effort).ok_or_else(|| {
            Error::Value(format!(
                "conflict thinking settings: enable_thinking={} reasoning_effort={}",
                py_repr(enable_thinking),
                // After the "none" to "off" mapping, as the original prints its local variable.
                effort.map_or_else(|| "None".to_string(), |e| py_repr(&Value::str(e)))
            ))
        })
    }

    /// normalize_messages: roles, the reasoning alias, preserve_thinking and the tool result order.
    fn normalize_messages<'a, M: Borrow<Value>>(
        &self,
        messages: &'a [M],
        preserve_thinking: &Value,
    ) -> Result<Vec<Cow<'a, Dict>>> {
        let preserve = match preserve_thinking {
            Value::Null => true,
            Value::Bool(b) => *b,
            other => {
                return value_err(format!(
                    "unsupported preserve_thinking value: {}, expected True, False, or None",
                    py_repr(other)
                ))
            }
        };
        let mut msgs = Vec::with_capacity(messages.len());
        for m in messages {
            let Some(m) = m.borrow().as_dict() else { return type_err("a message is not a dict ('get')") };
            let mut m = Cow::Borrowed(m);
            if m.get("role").and_then(Value::as_str) == Some("developer") {
                m.to_mut().insert("role".into(), Value::str("system"));
            }
            let role = m.get("role").and_then(Value::as_str);
            if !role.is_some_and(|r| SUPPORTED_ROLES.contains(&r)) {
                return value_err(format!(
                    "unsupported message role: {}, expected ('system', 'user', 'assistant', 'tool')",
                    py_repr(m.get("role").unwrap_or(&Value::Null))
                ));
            }
            if !m.contains_key("reasoning_content") && m.contains_key("reasoning") {
                let m = m.to_mut();
                if let Some(reasoning) = m.shift_remove("reasoning") {
                    m.insert("reasoning_content".into(), reasoning);
                }
            }
            msgs.push(m);
        }
        if !preserve {
            let last_user = msgs.iter().rposition(|m| m.get("role").and_then(Value::as_str) == Some("user"));
            if let Some(last_user) = last_user {
                for m in msgs.iter_mut().take(last_user) {
                    if m.get("role").and_then(Value::as_str) == Some("assistant") {
                        m.to_mut().insert("reasoning_content".into(), Value::List(Vec::new()));
                    }
                }
            }
        }
        if self.reorder_tool_results {
            msgs = reorder_tool_results(msgs);
        }
        Ok(msgs)
    }

    /// encode: the ordered segments of a conversation.
    pub fn encode(&self, messages: &[Value], tools: &Value, options: &EncodeOptions) -> Result<Vec<Segment>> {
        self.encode_with(messages, || tool_list(tools), options)
    }

    /// encode for a list of tools and messages that can be borrowed.
    pub fn encode_messages<M: Borrow<Value>>(
        &self,
        messages: &[M],
        tools: &[Value],
        options: &EncodeOptions,
    ) -> Result<Vec<Segment>> {
        self.encode_with(messages, || Ok(tools), options)
    }

    fn encode_with<'a, M: Borrow<Value>>(
        &self,
        messages: &[M],
        tools: impl FnOnce() -> Result<&'a [Value]>,
        options: &EncodeOptions,
    ) -> Result<Vec<Segment>> {
        let effort = Self::normalize_thinking_controls(&options.enable_thinking, &options.reasoning_effort)?;
        let mut msgs = self.normalize_messages(messages, &options.preserve_thinking)?;
        let mut segs = Vec::new();
        let tool_lines = tool_lines(tools()?)?;
        let mut system = Dict::new();
        system.insert("role".into(), Value::str("system"));
        system.insert("content".into(), Value::Str(format!("Reasoning effort is set to {effort}.")));
        msgs.insert(0, Cow::Owned(system));
        // The effort line is always the first system message, so the tools block always goes into it.
        let tools_target = if tool_lines.is_empty() { None } else { Some(0) };
        for (i, m) in msgs.iter().enumerate() {
            match m.get("role").and_then(Value::as_str) {
                Some("system") => {
                    let tools = if tools_target == Some(i) { Some(tool_lines.as_slice()) } else { None };
                    self.render_system(&mut segs, m, tools)?;
                }
                Some("user") => render_turn(&mut segs, m, "user", &format!("{IM_END}\n"))?,
                Some("assistant") => self.render_assistant(&mut segs, m, effort == "off")?,
                Some("tool") => render_turn(&mut segs, m, "tool", &format!("\n{IM_END}\n"))?,
                _ => return value_err("unsupported message role"),
            }
        }
        if options.add_generation_prompt {
            segs.extend(Self::generation_segments(effort));
        }
        Ok(segs)
    }

    /// The segments that add_generation_prompt appends to a conversation. effort: a word of template_effort.
    pub fn generation_segments(effort: &str) -> Vec<Segment> {
        let mut segs = Vec::new();
        sp(&mut segs, &format!("{IM_START}assistant\n"), "gen", false);
        sp(&mut segs, THINK_OPEN, "gen", false);
        if effort == "off" {
            sp(&mut segs, THINK_CLOSE, "gen", false);
        }
        segs
    }

    pub fn render_string(&self, messages: &[Value], tools: &Value, options: &EncodeOptions) -> Result<String> {
        Ok(self.encode(messages, tools, options)?.iter().map(|s| s.text.as_str()).collect())
    }

    fn render_system(&self, segs: &mut Vec<Segment>, m: &Dict, tools: Option<&[Arc<str>]>) -> Result<()> {
        sp(segs, &format!("{IM_START}system\n"), "sys/role", false);
        let mut content = Vec::new();
        render_content(&mut content, m.get("content"), "sys/content", false)?;
        let has_text = !content.is_empty();
        segs.extend(content);
        if let Some(tools) = tools.filter(|t| !t.is_empty()) {
            if has_text {
                sp(segs, "\n\n", "sys/sep", false);
            }
            render_tools_block(segs, tools);
        }
        sp(segs, &format!("{IM_END}\n"), "sys/role", false);
        Ok(())
    }

    fn render_assistant(&self, segs: &mut Vec<Segment>, m: &Dict, thinking_off: bool) -> Result<()> {
        sp(segs, &format!("{IM_START}assistant\n"), "asst/role", false);
        let mut block = Vec::new();
        render_content(&mut block, m.get("content"), "asst/content", true)?;
        for seg in block.iter_mut() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = pystr::lstrip(&seg.text).into();
            if !seg.text.is_empty() {
                break;
            }
        }
        for seg in block.iter_mut().rev() {
            if seg.text.is_empty() {
                continue;
            }
            if seg.allow_special {
                break;
            }
            seg.text = pystr::rstrip(&seg.text).into();
            if !seg.text.is_empty() {
                break;
            }
        }
        let reasoning = reasoning_to_text(m.get("reasoning_content"))?;
        let reasoning = pystr::strip(&reasoning);
        sp(segs, THINK_OPEN, "asst/think", false);
        dt(segs, reasoning, "asst/think", true);
        sp(segs, THINK_CLOSE, "asst/think", !(thinking_off && reasoning.is_empty()));
        segs.extend(block);
        match m.get("tool_calls") {
            Some(Value::List(calls)) => {
                for tc in calls {
                    segs.extend(self.tool_call_segments(tc)?);
                }
            }
            Some(v) if v.truthy() => return type_err("tool_calls must be a list of dicts"),
            _ => {}
        }
        sp(segs, IM_END, "asst/role", true);
        sp(segs, "\n", "asst/role", false);
        Ok(())
    }

    fn tool_call_segments(&self, tc: &Value) -> Result<Vec<Segment>> {
        let Some(tc) = tc.as_dict() else { return type_err("a tool call is not a dict") };
        let (name, arguments) = match tc.get("function") {
            Some(Value::Dict(f)) => (f.get("name"), f.get("arguments")),
            _ => (tc.get("name"), tc.get("arguments")),
        };
        let name = match name {
            None => "",
            Some(Value::Str(s)) => s.as_str(),
            Some(_) => return type_err("sequence item 1: expected str instance"),
        };
        let pairs = self.normalize_arguments(arguments.unwrap_or(&Value::Null))?;
        let mut body = format!("<function={name}>\n");
        for (k, v) in &pairs {
            let _ = write!(body, "<parameter={k}>\n{}\n</parameter>\n", as_text(v));
        }
        body.push_str("</function>\n");
        Ok(vec![
            Segment {
                text: format!("{TOOL_CALL_OPEN}\n").into(),
                allow_special: true,
                trainable: true,
                tag: "tc/open".into(),
            },
            Segment { text: body.into(), allow_special: false, trainable: true, tag: "tc/body".into() },
            Segment { text: TOOL_CALL_CLOSE.into(), allow_special: true, trainable: true, tag: "tc/close".into() },
        ])
    }

    fn normalize_arguments(&self, arguments: &Value) -> Result<Vec<(String, Value)>> {
        let parsed;
        let arguments = match arguments {
            Value::Null => return Ok(Vec::new()),
            Value::Str(s) => {
                let s = pystr::strip(s);
                if s.is_empty() {
                    return Ok(Vec::new());
                }
                match pyjson::loads(s) {
                    Ok(v) => {
                        parsed = v;
                        &parsed
                    }
                    Err(_) if self.strict_arguments => {
                        return value_err(format!("tool arguments not valid JSON: {}", py_repr(arguments)))
                    }
                    Err(_) => return Ok(vec![(String::new(), arguments.clone())]),
                }
            }
            other => other,
        };
        match arguments {
            Value::Dict(d) => Ok(d.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
            Value::List(items) => {
                let mut pairs = Vec::new();
                for item in items {
                    match item {
                        Value::Dict(d) => pairs.extend(d.iter().map(|(k, v)| (k.clone(), v.clone()))),
                        _ if self.strict_arguments => {
                            return value_err(format!("list argument element must be dict, got {}", py_repr(item)))
                        }
                        _ => {}
                    }
                }
                Ok(pairs)
            }
            _ if self.strict_arguments => {
                value_err(format!("unsupported arguments type: <class '{}'>", arguments.type_name()))
            }
            other => Ok(vec![(String::new(), other.clone())]),
        }
    }

    pub fn to_tokens(&self, tok: &SegmentTokenizer, segments: &[Segment]) -> Result<Vec<u32>> {
        let segments: Vec<(&str, bool)> = segments.iter().map(|s| (s.text.as_str(), s.allow_special)).collect();
        Ok(tok.tokenize_segments(&segments)?.concat())
    }

    pub fn to_tokens_and_labels(&self, tok: &SegmentTokenizer, segments: &[Segment]) -> Result<(Vec<u32>, Vec<i64>)> {
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        for s in segments {
            let t = tok.tokenize_segment(&s.text, s.allow_special)?;
            if s.trainable {
                labels.extend(t.iter().map(|&x| i64::from(x)));
            } else {
                labels.extend(std::iter::repeat_n(IGNORE_INDEX, t.len()));
            }
            ids.extend(t);
        }
        Ok((ids, labels))
    }
}

fn sp(segs: &mut Vec<Segment>, text: &str, tag: &str, trainable: bool) {
    if !text.is_empty() {
        segs.push(Segment { text: text.into(), allow_special: true, trainable, tag: tag.into() });
    }
}

fn dt(segs: &mut Vec<Segment>, text: impl Into<SegmentText>, tag: &str, trainable: bool) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(Segment { text, allow_special: false, trainable, tag: tag.into() });
    }
}

/// _as_text: a str as it is, anything else as json.dumps(ensure_ascii=False).
pub fn as_text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.clone(),
        other => pyjson::dumps(other),
    }
}

fn render_turn(segs: &mut Vec<Segment>, m: &Dict, role: &str, end: &str) -> Result<()> {
    sp(segs, &format!("{IM_START}{role}\n"), &format!("{role}/role"), false);
    render_content(segs, m.get("content"), &format!("{role}/content"), false)?;
    sp(segs, end, &format!("{role}/role"), false);
    Ok(())
}

/// _render_content. A part's "text" that is not a str: a falsy value is skipped (the empty check), any other one
/// fails later in Python (the join), so it is an error here.
fn render_content(segs: &mut Vec<Segment>, content: Option<&Value>, tag: &str, trainable: bool) -> Result<()> {
    match content {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Str(s)) => {
            dt(segs, s.as_str(), tag, trainable);
            Ok(())
        }
        Some(Value::List(parts)) => {
            for part in parts {
                if let Value::Str(s) = part {
                    dt(segs, s.as_str(), tag, trainable);
                    continue;
                }
                let Some(part) = part.as_dict() else { return type_err("a content part has no attribute 'get'") };
                match part.get("type").and_then(Value::as_str) {
                    Some("text") => match part.get("text") {
                        None => {}
                        Some(Value::Str(s)) => dt(segs, s.as_str(), tag, trainable),
                        Some(v) if !v.truthy() => {}
                        Some(_) => return type_err("a text part's text is not a str"),
                    },
                    Some("image" | "image_url") => {
                        sp(segs, "<|vision_start|><|image_pad|><|vision_end|>", &format!("{tag}/image"), false)
                    }
                    Some("video" | "video_url") => {
                        sp(segs, "<|vision_start|><|video_pad|><|vision_end|>", &format!("{tag}/video"), false)
                    }
                    Some("audio" | "audio_url") => {
                        sp(segs, "<|audio_start|><|audio_pad|><|audio_end|>", &format!("{tag}/audio"), false)
                    }
                    _ => {
                        return value_err(format!(
                            "unsupported content part type: {}",
                            py_repr(part.get("type").unwrap_or(&Value::Null))
                        ))
                    }
                }
            }
            Ok(())
        }
        Some(other) => {
            dt(segs, as_text(other), tag, trainable);
            Ok(())
        }
    }
}

/// _reasoning_to_text.
fn reasoning_to_text(reasoning: Option<&Value>) -> Result<String> {
    match reasoning {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::List(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::Str(s) => out.push_str(s),
                    Value::Dict(d)
                        if matches!(d.get("type"), None | Some(Value::Null))
                            || d.get("type").and_then(Value::as_str) == Some("text") =>
                    {
                        match d.get("text") {
                            None => {}
                            Some(Value::Str(s)) => out.push_str(s),
                            Some(_) => return type_err("sequence item: expected str instance"),
                        }
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            Ok(out)
        }
        Some(other) => Ok(as_text(other)),
    }
}

/// _normalize_tools.
fn tool_list(tools: &Value) -> Result<&[Value]> {
    if !tools.truthy() {
        return Ok(&[]);
    }
    match tools {
        Value::List(items) => Ok(items),
        Value::Dict(_) | Value::Str(_) => value_err("unsupported tool spec"),
        _ => type_err("tools is not iterable"),
    }
}

fn normalize_tools(tools: &[Value]) -> Result<Vec<Cow<'_, Value>>> {
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let Some(d) = t.as_dict() else { return value_err(format!("unsupported tool spec: {}", py_repr(t))) };
        if d.get("type").and_then(Value::as_str) == Some("function") && d.contains_key("function") {
            out.push(Cow::Borrowed(t));
        } else {
            let function = d.get("function").cloned().unwrap_or_else(|| t.clone());
            let mut wrapped = Dict::new();
            wrapped.insert("type".into(), Value::str("function"));
            wrapped.insert("function".into(), function);
            out.push(Cow::Owned(Value::Dict(wrapped)));
        }
    }
    Ok(out)
}

/// The memory of the lines: for each one the pointer, and the strong and weak counts that are next to its text.
fn tool_lines_bytes(lines: &[Arc<str>]) -> usize {
    const LINE_BYTES: usize = size_of::<Arc<str>>() + 2 * size_of::<usize>();
    lines.iter().map(|line| LINE_BYTES + line.len()).sum()
}

/// The JSON line of each normalized tool. Agent clients send the same tools with every turn.
fn tool_lines(tools: &[Value]) -> Result<Arc<Vec<Arc<str>>>> {
    static LINES: ExactCache<Vec<Arc<str>>> = ExactCache::new();
    if tools.is_empty() {
        return Ok(Arc::default());
    }
    LINES.get_or_compute("", &[tools], |lines| tool_lines_bytes(lines), || {
        Ok(normalize_tools(tools)?.iter().map(|tool| pyjson::dumps(tool).into()).collect())
    })
}

fn render_tools_block(segs: &mut Vec<Segment>, tools: &[Arc<str>]) {
    sp(
        segs,
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function \
         signatures within <tools></tools> XML tags:\n<tools>\n",
        "tools/prose",
        false,
    );
    for tool in tools {
        dt(segs, Arc::clone(tool), "tools/schema", false);
        sp(segs, "\n", "tools/sep", false);
    }
    sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n", "tools/prose2", false);
    sp(segs, &format!("{TOOL_CALL_OPEN}\n"), "tools/ex", false);
    dt(
        segs,
        "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        "tools/ex",
        false,
    );
    sp(segs, TOOL_CALL_CLOSE, "tools/ex", false);
}

/// _tool_call_id_index: str(id) to (1-based position, name); the first call with an id wins.
fn tool_call_id_index(tool_calls: Option<&Value>) -> indexmap::IndexMap<String, (usize, Value)> {
    let mut index = indexmap::IndexMap::new();
    let Some(Value::List(calls)) = tool_calls else { return index };
    for (position, call) in calls.iter().enumerate() {
        let Some(call) = call.as_dict() else { continue };
        let Some(id) = call.get("id").filter(|v| !v.is_null()) else { continue };
        let key = py_str(id);
        if index.contains_key(&key) {
            continue;
        }
        let name = match call.get("function") {
            Some(Value::Dict(f)) => f.get("name").cloned().unwrap_or(Value::Null),
            _ => call.get("name").cloned().unwrap_or(Value::Null),
        };
        index.insert(key, (position + 1, name));
    }
    index
}

/// _reorder_tool_results: a run of tool messages goes in the order of the calls they answer, when every message
/// of the run names a call of the assistant message before it.
fn reorder_tool_results(messages: Vec<Cow<'_, Dict>>) -> Vec<Cow<'_, Dict>> {
    fn role(m: &Dict) -> Option<&str> {
        m.get("role").and_then(Value::as_str)
    }
    let mut order = Vec::with_capacity(messages.len());
    let mut id_index = indexmap::IndexMap::new();
    let mut i = 0;
    let n = messages.len();
    while i < n {
        let m = &messages[i];
        match role(m) {
            Some("assistant") => {
                id_index = tool_call_id_index(m.get("tool_calls"));
                order.push(i);
                i += 1;
                continue;
            }
            Some("tool") => {}
            _ => {
                order.push(i);
                i += 1;
                continue;
            }
        }
        let mut run: Vec<(Option<usize>, usize)> = Vec::new();
        let mut unresolved = false;
        while i < n && role(&messages[i]) == Some("tool") {
            let tm = &messages[i];
            let cid = tm.get("tool_call_id").or_else(|| tm.get("id")).filter(|v| !v.is_null());
            let matched = cid.and_then(|c| id_index.get(&py_str(c)));
            match matched {
                None => {
                    unresolved = true;
                    run.push((None, i));
                }
                Some((pos, _)) => run.push((Some(*pos), i)),
            }
            i += 1;
        }
        if !unresolved {
            run.sort_unstable();
        }
        order.extend(run.into_iter().map(|(_, at)| at));
    }
    let mut messages: Vec<Option<Cow<'_, Dict>>> = messages.into_iter().map(Some).collect();
    order.into_iter().filter_map(|at| messages[at].take()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn kept_tool_lines_equal_the_dump_of_each_normalized_tool() {
        let tools = pyjson::loads(
            r#"[{"type":"function","function":{"name":"a","parameters":{"z":1,"b":1.0}}}, {"name":"é \"b\""},
                {"type":"function","function":{"name":"a","parameters":{"b":1.0,"z":1}}}, {"function":{"name":"c"}}]"#,
        )
        .unwrap();
        let tools = tools.as_list().unwrap();
        for tools in [tools, &tools[..2], &tools[2..], &[]] {
            let expected: Vec<Arc<str>> = normalize_tools(tools).unwrap().iter().map(|t| pyjson::dumps(t).into()).collect();
            for _ in 0..3 {
                assert_eq!(*tool_lines(tools).unwrap(), expected);
            }
        }
        for _ in 0..3 {
            assert!(tool_lines(&[tools[0].clone(), Value::Null]).is_err());
        }
    }

    /// The cache limits hold for the memory that a line takes: its pointer, and the two counts and the text that it owns.
    #[test]
    fn the_bytes_of_kept_tool_lines_include_their_reference_counts() {
        let counts = std::alloc::Layout::new::<[usize; 2]>();
        for texts in [&[][..], &[""], &["12345678"], &["é", "a longer line of a tool"]] {
            let lines: Vec<Arc<str>> = texts.iter().map(|&text| text.into()).collect();
            let heap = |line: &Arc<str>| counts.extend(std::alloc::Layout::for_value(&**line)).unwrap().0.size();
            let expected: usize = lines.iter().map(|line| size_of_val(line) + heap(line)).sum();
            assert_eq!(tool_lines_bytes(&lines), expected);
        }
    }

    /// _reorder_tool_results of server/qwen4_format.py on copies of the messages.
    fn reorder_copies(messages: &[Dict]) -> Vec<Dict> {
        let role = |m: &Dict| m.get("role").and_then(Value::as_str).map(str::to_string);
        let mut out = Vec::new();
        let mut id_index = indexmap::IndexMap::new();
        let mut i = 0;
        while i < messages.len() {
            if role(&messages[i]).as_deref() != Some("tool") {
                if role(&messages[i]).as_deref() == Some("assistant") {
                    id_index = tool_call_id_index(messages[i].get("tool_calls"));
                }
                out.push(messages[i].clone());
                i += 1;
                continue;
            }
            let mut run = Vec::new();
            while i < messages.len() && role(&messages[i]).as_deref() == Some("tool") {
                let id = messages[i].get("tool_call_id").or_else(|| messages[i].get("id")).filter(|v| !v.is_null());
                let at = id.and_then(|id| id_index.get(&py_str(id))).map(|(at, _)| *at);
                run.push((at, messages[i].clone()));
                i += 1;
            }
            if run.iter().all(|(at, _)| at.is_some()) {
                run.sort_by_key(|(at, _)| *at);
            }
            out.extend(run.into_iter().map(|(_, m)| m));
        }
        out
    }

    fn message() -> impl Strategy<Value = Value> {
        let roles = prop::sample::select(&["system", "developer", "user", "assistant", "tool", "tool", "tool"][..]);
        let ids = || prop::collection::vec(prop::sample::select(&["a", "b", "c", "d"][..]), 0..5);
        let reasoning = prop::sample::select(&["reasoning", "reasoning_content", "none"][..]);
        (roles, ids(), ids(), reasoning, "[a-c]{0,3}").prop_map(|(role, calls, id, reasoning, content)| {
            let mut m = Dict::new();
            m.insert("role".into(), Value::str(role));
            m.insert("content".into(), Value::Str(content));
            if role == "assistant" {
                let call = |id: &&str| {
                    let text = format!(r#"{{"id": "{id}", "function": {{"name": "f", "arguments": {{"x": 1}}}}}}"#);
                    pyjson::loads(&text).unwrap()
                };
                m.insert("tool_calls".into(), Value::List(calls.iter().map(call).collect()));
                m.insert(reasoning.into(), Value::str("thought"));
            }
            if let (true, Some(id)) = (role == "tool", id.first()) {
                m.insert("tool_call_id".into(), Value::str(*id));
            }
            Value::Dict(m)
        })
    }

    proptest! {
        #[test]
        fn borrowed_messages_reorder_and_render_as_copies_do(messages in prop::collection::vec(message(), 0..14)) {
            let dicts: Vec<Dict> = messages.iter().map(|m| m.as_dict().unwrap().clone()).collect();
            let reordered = reorder_tool_results(dicts.iter().map(Cow::Borrowed).collect());
            prop_assert_eq!(format!("{reordered:?}"), format!("{:?}", reorder_copies(&dicts)));

            let encoder = Qwen4ChatEncoder::default();
            let tools = pyjson::loads(r#"[{"type": "function", "function": {"name": "f"}}, {"name": "g"}]"#).unwrap();
            for preserve in [Value::Null, Value::Bool(false)] {
                let options = EncodeOptions { preserve_thinking: preserve, ..EncodeOptions::default() };
                let owned = encoder.encode(&messages, &tools, &options);
                let borrowed: Vec<Cow<'_, Value>> = messages.iter().map(Cow::Borrowed).collect();
                let borrowed = encoder.encode_messages(&borrowed, tools.as_list().unwrap(), &options);
                prop_assert_eq!(format!("{owned:?}"), format!("{borrowed:?}"));
            }
        }
    }
}
