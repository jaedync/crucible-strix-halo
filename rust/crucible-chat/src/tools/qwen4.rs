//! The Qwen4 tool-call parsers of server/qwen4_format.py: schema-aware parameter typing (_schema_type,
//! decode_parameter_value), the final parser of Qwen4ToolOutput (parse_qwen4_function), the standalone detector
//! (Qwen4ToolParser) and parse_assistant_response_ids.
use super::frame::{
    count_scan, find_counted, match_at, Definitions, FUNCTION, FUNCTION_CLOSE, FUNCTION_OPEN, PARAMETER,
    PARAMETER_CLOSE, PARAMETER_OPEN,
};
use super::output::{checked_value, parse_parameters_loop, strict_json, unchecked, Soft, CHECKPOINT};
use super::schema::{nested_past_limit, resolve, types, WorkBudget};
use super::{malformed, ToolError, ToolResult};
use crate::pyjson;
use crate::pystr;
use crate::qwen4::{py_str, IM_END, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN};
use crate::tokenizer::SegmentTokenizer;
use crate::value::{Dict, Value};
use crate::{Error, Result};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

/// _strip_param_newlines: CRLF to LF, then one leading and one trailing newline off.
pub fn strip_param_newlines(raw: &str) -> String {
    let value = raw.replace("\r\n", "\n");
    let value = value.strip_prefix('\n').unwrap_or(&value);
    value.strip_suffix('\n').unwrap_or(value).to_string()
}

/// Infer the Qwen4 parameter type with one budget for the entire schema walk.
pub fn schema_type(
    schema: Option<&Value>,
    root: Option<&Value>,
    budget: Option<&mut WorkBudget>,
) -> ToolResult<Option<String>> {
    let Some(schema) = schema.filter(|s| matches!(s, Value::Dict(_))) else { return Ok(None) };
    let d = schema.as_dict().expect("a dict");
    // Simple non-recursive leaves need no memo table or extra budget steps, preserving per-reply stream budgets.
    if !d.contains_key("$ref") && !d.contains_key("anyOf") && !d.contains_key("oneOf") {
        return schema_type_body(d, |_| Ok(None));
    }
    let b = match budget {
        Some(b) => b,
        None => &mut WorkBudget::new(),
    };
    let mut memo = HashMap::new();
    let mut active = HashSet::new();
    let mut max_depth = 0;
    schema_type_in(Some(schema), root, b, 0, &mut memo, &mut active, &mut max_depth)
}

fn schema_type_in(
    schema: Option<&Value>,
    root: Option<&Value>,
    b: &mut WorkBudget,
    depth: usize,
    memo: &mut HashMap<usize, (Option<String>, usize)>,
    active: &mut HashSet<usize>,
    max_depth: &mut usize,
) -> ToolResult<Option<String>> {
    b.visit(depth)?;
    *max_depth = (*max_depth).max(depth);
    let Some(mut schema) = schema.filter(|s| matches!(s, Value::Dict(_))) else { return Ok(None) };
    if let Some(root) = root.filter(|r| matches!(r, Value::Dict(_))) {
        if schema.get("$ref").is_some() {
            let resolved = resolve(schema, root, 0, b)?;
            if matches!(resolved, Value::Dict(_)) && !std::ptr::eq(resolved, schema) {
                schema = resolved;
            }
        }
    }
    // Distinct references can reach the same node at different depths in this immutable schema.
    let key = schema as *const Value as usize;
    if let Some((cached, height)) = memo.get(&key) {
        b.visit(depth + *height)?;
        *max_depth = (*max_depth).max(depth + *height);
        return Ok(cached.clone());
    }
    if !active.insert(key) {
        return Err(ToolError::Value("cyclic schema references are not supported".into()));
    }
    let mut node_max = depth;
    let result = schema_type_body(schema.as_dict().expect("a dict"), |choice| {
        schema_type_in(Some(choice), root, b, depth + 1, memo, active, &mut node_max)
    });
    active.remove(&key);
    let result = result?;
    memo.insert(key, (result.clone(), node_max - depth));
    *max_depth = (*max_depth).max(node_max);
    Ok(result)
}

fn schema_type_body(
    d: &Dict,
    mut infer: impl FnMut(&Value) -> ToolResult<Option<String>>,
) -> ToolResult<Option<String>> {
    match d.get("type") {
        Some(Value::Str(t)) => return Ok(Some(t.to_lowercase())),
        Some(Value::List(items)) => {
            let first = items.iter().find(|item| item.as_str() != Some("null"));
            return Ok(Some(first.map_or("null".to_string(), |item| py_str(item).to_lowercase())));
        }
        _ => {}
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(Value::List(choices)) = d.get(union_key) {
            let mut first = None;
            for choice in choices {
                // Later choices can still contain cycles or exceed the budget.
                let kind = infer(choice)?;
                if first.is_none() {
                    first = kind.filter(|t| !t.is_empty() && t != "null");
                }
            }
            return Ok(first);
        }
    }
    if d.contains_key("properties") {
        return Ok(Some("object".into()));
    }
    if d.contains_key("items") {
        return Ok(Some("array".into()));
    }
    if let Some(constant) = d.get("const") {
        let kind = match constant {
            Value::Null => "null",
            Value::Str(_) => "string",
            Value::Bool(_) => "boolean",
            Value::Int(_) | Value::Big(_) => "integer",
            Value::Float(_) => "number",
            Value::Dict(_) => "object",
            Value::List(_) => "array",
        };
        return Ok(Some(kind.into()));
    }
    if let Some(Value::List(choices)) = d.get("enum") {
        let values: Vec<&Value> = choices.iter().filter(|v| !v.is_null()).collect();
        if values.is_empty() {
            return Ok(Some("null".into()));
        }
        let all = |test: fn(&Value) -> bool| values.iter().all(|v| test(v));
        if all(|v| matches!(v, Value::Str(_))) {
            return Ok(Some("string".into()));
        }
        if all(|v| matches!(v, Value::Bool(_))) {
            return Ok(Some("boolean".into()));
        }
        if all(|v| matches!(v, Value::Int(_) | Value::Big(_))) {
            return Ok(Some("integer".into()));
        }
        if all(|v| matches!(v, Value::Int(_) | Value::Big(_) | Value::Float(_))) {
            return Ok(Some("number".into()));
        }
    }
    Ok(None)
}

/// The result of decode_parameter_value: the raw text itself (Python returns the same object), or a decoded value
/// (tainted: it holds a lone surrogate, see pyjson::loads_report).
#[derive(Clone, Debug)]
pub enum Decoded {
    Raw,
    Value(Value, bool),
    /// JSON that nests deeper than pyjson reads (pyjson::JsonError::is_too_deep), of a kind that keeps the value:
    /// Python has the value, and json_value refuses it later. The detector (into_value) takes the raw text.
    TooDeep {
        dict: bool,
    },
}

impl Decoded {
    pub fn into_value(self, raw: &str) -> Value {
        match self {
            Decoded::Raw => Value::str(raw),
            Decoded::Value(v, _) => v,
            Decoded::TooDeep { .. } => Value::str(raw),
        }
    }
}

/// Python int(f) of an integral float: exact, also above i64.
pub fn float_to_int(f: f64) -> Value {
    // [-2^63, 2^63): the i64 range (Value::Big holds only ints outside it).
    if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&f) {
        return Value::Int(f as i64);
    }
    // f = mantissa * 2^exponent with exponent > 0: double a decimal digit vector.
    let bits = f.abs().to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i64 - 1075;
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let mut digits: Vec<u8> = mantissa.to_string().bytes().rev().map(|d| d - b'0').collect();
    for _ in 0..exponent {
        let mut carry = 0u8;
        for d in digits.iter_mut() {
            let x = *d * 2 + carry;
            *d = x % 10;
            carry = x / 10;
        }
        if carry > 0 {
            digits.push(carry);
        }
    }
    let mut text: String = digits.iter().rev().map(|d| char::from(b'0' + d)).collect();
    if f < 0.0 {
        text.insert(0, '-');
    }
    Value::Big(text)
}

/// decode_parameter_value: a string schema keeps the raw text; other types parse JSON and fall back to the raw
/// text when it does not parse or has another type.
pub fn decode_parameter_value(
    raw: &str,
    schema: Option<&Value>,
    root: Option<&Value>,
    budget: Option<&mut WorkBudget>,
) -> ToolResult<Decoded> {
    let kind = schema_type(schema, root, budget)?;
    Ok(decode_parameter_value_with_kind(raw, kind.as_deref()))
}

fn decode_parameter_value_with_kind(raw: &str, kind: Option<&str>) -> Decoded {
    if kind == Some("string") {
        return Decoded::Raw;
    }
    let (value, tainted) = match pyjson::loads_report(raw, strict_json()) {
        Ok(result) => result,
        Err(error) if error.is_too_deep() => {
            let dict = raw.trim_start().starts_with('{');
            return match kind {
                Some("object") if dict => Decoded::TooDeep { dict },
                Some("array") if !dict => Decoded::TooDeep { dict },
                Some("integer" | "number" | "boolean" | "null" | "object" | "array") => Decoded::Raw,
                _ => Decoded::TooDeep { dict },
            };
        }
        Err(_) => return Decoded::Raw,
    };
    let keep = |ok: bool, value: Value| if ok { Decoded::Value(value, tainted) } else { Decoded::Raw };
    match kind {
        Some("integer") => match value {
            Value::Int(_) | Value::Big(_) => Decoded::Value(value, false),
            Value::Float(f) if f.is_finite() && f.fract() == 0.0 => Decoded::Value(float_to_int(f), false),
            _ => Decoded::Raw,
        },
        Some("number") => keep(matches!(value, Value::Int(_) | Value::Big(_) | Value::Float(_)), value),
        Some("boolean") => keep(matches!(value, Value::Bool(_)), value),
        Some("object") => keep(matches!(value, Value::Dict(_)), value),
        Some("array") => keep(matches!(value, Value::List(_)), value),
        Some("null") => keep(value.is_null(), value),
        _ => Decoded::Value(value, tainted),
    }
}

/// qwen4_argument_value: one parameter with schema-aware typing and the soft or strict checks.
pub fn qwen4_argument_value(
    raw: &str,
    schema: &Value,
    root: &Value,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let value = strip_param_newlines(raw);
    let kind = schema_type(Some(schema), Some(root), Some(b))?;
    let decoded = decode_parameter_value_with_kind(&value, kind.as_deref());
    let declared = types(schema, root, 0, b)?;
    let is_raw = matches!(decoded, Decoded::Raw);
    let not_json = match kind.as_deref() {
        Some(kind) => kind != "string" && !declared.has("string") && is_raw,
        None => !declared.has("string") && !declared.is_empty() && is_raw,
    };
    if not_json {
        unchecked(&mut soft, "parameter_json", "a parameter is not valid JSON for its declared type.")?;
        return Ok(Value::Str(value));
    }
    let (parsed, tainted) = match decoded {
        Decoded::Raw => (Value::str(&value), false),
        Decoded::Value(v, tainted) => (v, tainted),
        Decoded::TooDeep { dict } => (nested_past_limit(dict), false),
    };
    checked_value(parsed, tainted, &value, schema, root, b, soft, whole)
}

/// parse_qwen4_function: one "<function=NAME>...</function>" block with Qwen4 typing and CRLF normalization.
pub fn parse_qwen4_function(
    block: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let normalized = block.replace("\r\n", "\n");
    let body = pystr::lstrip(&normalized);
    let Some((function_end, name)) = match_at(&FUNCTION, body, 0) else {
        return Err(malformed("expected a function tag.", "function_tag"));
    };
    let name = pystr::strip(name);
    if name.is_empty() {
        return Err(malformed("expected a function name.", "function_tag"));
    }
    parse_parameters_loop(body, function_end, name, &CHECKPOINT, definitions, b, soft, whole, qwen4_argument_value)
}

static TOOLCALL_HEAD: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<tool_call>(?:\r?\n)?<function=[^<>\r\n]*>").expect("pattern"));
/// The tags that can come next in a call: a parameter, the end tags, or the next call.
static TOOLCALL_TAG: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"<parameter=|</function>(?:\r?\n)?</tool_call>|<tool_call>(?:\r?\n)?<function=[^<>\r\n]*>")
        .expect("pattern")
});
/// A value that holds this ran into the next call.
static CALL_IN_VALUE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"<function=[^<>\r\n]*>\s*<parameter=").expect("pattern"));
static TOOLCALL_FULL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?s)\A<tool_call>(?:\r?\n<function=(?P<name>[^<>\r\n]*?)>(?:\r?\n(?P<body>.*?))?\r?\n</function>\r?\n</tool_call>|(?:\r?\n)?<function=(?P<name2>[^<>\r\n]*?)>(?:\r?\n)?(?P<body2>.*?)</function>(?:\r?\n)?</tool_call>)\z",
    )
    .expect("pattern")
});
static PARAMETER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?s)(?:(?:\A|\r?\n)<parameter=(?P<key>[^<>\r\n]*?)>(?:\r?\n(?P<value>.*?))?\r?\n</parameter>|<parameter=(?P<key2>[^<>\r\n]*?)>(?P<value2>.*?)</parameter>)",
    )
    .expect("pattern")
});

fn capture_pair<'a>(caps: &'a regex::Captures<'a>, first: &str, second: &str) -> (&'a str, &'a str) {
    if let Some(a) = caps.name(first) {
        let b = caps.name(second).map_or("", |m| m.as_str());
        return (a.as_str(), b);
    }
    let a = caps.name(&format!("{first}2")).map_or("", |m| m.as_str());
    let b = caps.name(&format!("{second}2")).map_or("", |m| m.as_str());
    (a, b)
}

/// _get: dict.get, or getattr (None) for any other value.
fn get<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key)
}

/// _tool_properties: (properties, parameters) of the named function among the tools ({} when absent).
fn tool_properties<'t>(name: &str, tools: &'t [Value]) -> (Option<&'t Value>, Option<&'t Value>) {
    for tool in tools {
        if get(tool, "type").and_then(Value::as_str) != Some("function") {
            continue;
        }
        let Some(function) = get(tool, "function") else { continue };
        if get(function, "name").and_then(Value::as_str) != Some(name) {
            continue;
        }
        let parameters = get(function, "parameters").filter(|p| p.truthy());
        let properties = parameters.and_then(|p| get(p, "properties")).filter(|p| p.truthy());
        let properties = properties.filter(|p| matches!(p, Value::Dict(_)));
        let parameters = parameters.filter(|p| matches!(p, Value::Dict(_)));
        return (properties, parameters);
    }
    (None, None)
}

/// _parse_parameters: the detector's arguments ({key: decoded value}; a repeated key keeps its first position).
fn parse_parameters(body: &str, schemas: Option<&Value>, root: Option<&Value>) -> ToolResult<Dict> {
    let mut args = Dict::new();
    let mut budget = WorkBudget::new();
    let root = root.or(Some(&super::EMPTY_DICT));
    for caps in PARAMETER_RE.captures_iter(body) {
        let (key, value) = capture_pair(&caps, "key", "value");
        let schema = schemas.and_then(|s| s.get(key));
        let decoded = decode_parameter_value(value, schema, root, Some(&mut budget))?;
        args.insert(key.to_string(), decoded.into_value(value));
    }
    Ok(args)
}

fn decode_detector_call(name: &str, body: &str, tools: &[Value]) -> ToolResult<Option<(String, Dict)>> {
    let body = body.replace("\r\n", "\n");
    let name = pystr::strip(name);
    if name.is_empty() {
        return Ok(None);
    }
    let (schemas, root) = tool_properties(name, tools);
    Ok(Some((name.to_string(), parse_parameters(&body, schemas, root)?)))
}

/// What follows the function tag of a call.
enum CallEnd {
    /// The index after its end tags. joined: a cut value ran into the next call, so its text is of two calls.
    At { end: usize, joined: bool },
    /// The next call starts here, and this one has no end tags.
    Next(usize),
    Open,
}

/// The end of the call whose body starts at text[read..]. Tags in a parameter value are data. A value that starts with
/// a line end also ends with one, so an end tag inside its lines is data. finished: no more text comes.
fn detector_call_end(text: &str, mut read: usize, finished: bool) -> CallEnd {
    let mut joined = false;
    while let Some(tag) = TOOLCALL_TAG.find_at(text, read) {
        if tag.as_str().starts_with(TOOL_CALL_OPEN) {
            return CallEnd::Next(tag.start());
        }
        if tag.as_str() != PARAMETER_OPEN {
            return CallEnd::At { end: tag.end(), joined };
        }
        let Some((value, _)) = match_at(&PARAMETER, text, tag.start()) else {
            read = tag.end();
            continue;
        };
        let close = |tag: &str| text[value..].find(tag).map(|at| value + at);
        let runs_on = |end: usize| CALL_IN_VALUE.is_match(&text[value..end]);
        let lines = value == text.len() || text[value..].starts_with(['\r', '\n']);
        read = match close("\n</parameter>").filter(|_| lines) {
            Some(end) if !runs_on(end) => end,
            None if lines && !finished => return CallEnd::Open,
            _ => {
                let Some(end) = close(PARAMETER_CLOSE) else { return CallEnd::Open };
                joined |= runs_on(end);
                end
            }
        };
    }
    CallEnd::Open
}

fn detector_calls(text: &str, tools: &[Value], finished: bool) -> ToolResult<Vec<(String, Dict)>> {
    let (mut calls, mut from) = (Vec::new(), 0);
    while let Some(head) = TOOLCALL_HEAD.find_at(text, from) {
        from = match detector_call_end(text, head.end(), finished) {
            CallEnd::Open => break,
            CallEnd::Next(next) => next,
            CallEnd::At { end, joined: true } => end,
            CallEnd::At { end, joined: false } => {
                if let Some(caps) = TOOLCALL_FULL.captures(&text[head.start()..end]) {
                    let (name, body) = capture_pair(&caps, "name", "body");
                    calls.extend(decode_detector_call(name, body, tools)?);
                }
                end
            }
        };
    }
    Ok(calls)
}

/// A parsed assistant turn of parse_assistant_response_ids.
#[derive(Clone, Debug)]
pub struct AssistantResponse {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    /// (name, arguments) of each call.
    pub tool_calls: Vec<(String, Dict)>,
}

fn tool_error(error: ToolError) -> Error {
    match error {
        ToolError::Type(m) => Error::Type(m),
        other => Error::Value(other.to_string()),
    }
}

/// parse_assistant_response_ids: a generated assistant body, split at its control token IDs.
pub fn parse_assistant_response_ids(ids: &[u32], tok: &SegmentTokenizer, tools: &[Value]) -> Result<AssistantResponse> {
    let tags = [THINK_OPEN, THINK_CLOSE, TOOL_CALL_OPEN, TOOL_CALL_CLOSE, IM_END];
    let mut controls = [0u32; 5];
    for (slot, tag) in controls.iter_mut().zip(tags) {
        let encoded = tok.tokenize_segment(tag, true)?;
        if encoded.len() != 1 {
            return Err(Error::Value(format!("'{tag}' must encode to one control token ID")));
        }
        *slot = encoded[0];
    }
    let distinct: std::collections::HashSet<u32> = controls.iter().copied().collect();
    if distinct.len() != controls.len() {
        return Err(Error::Value("protocol control token IDs must be distinct".into()));
    }
    let [think_open, think_close, call_open, call_close, im_end] = controls;
    let ids = match ids.iter().position(|&t| t == im_end) {
        Some(end) => &ids[..end],
        None => ids,
    };
    let decode = |a: usize, b: usize| tok.decode(&ids[a..b]);
    let close_after = |id: u32, tag: &str, start: usize| {
        ids[start..]
            .iter()
            .position(|&t| t == id)
            .map(|i| start + i)
            .ok_or_else(|| Error::Value(format!("incomplete assistant block: missing {tag} control ID")))
    };
    let mut reasoning = None;
    let mut start = 0;
    if ids.first() == Some(&think_open) {
        let close = close_after(think_close, THINK_CLOSE, 1)?;
        reasoning = Some(decode(1, close)?);
        start = close + 1;
    } else {
        // Generated Qwen4 turns start after the prompt's <think> token and can emit </think><tool_call>
        // directly with no intervening newline.
        let before_call = ids.iter().position(|&t| t == call_open).unwrap_or(ids.len());
        if let Some(close) = ids[..before_call].iter().position(|&t| t == think_close) {
            reasoning = Some(decode(0, close)?);
            start = close + 1;
        }
    }
    let next_open = |from: usize| ids[from..].iter().position(|&t| t == call_open).map_or(ids.len(), |i| from + i);
    let first = next_open(start);
    let prefix = decode(start, first)?;
    let mut result = AssistantResponse {
        reasoning_content: reasoning,
        content: (!prefix.is_empty()).then_some(prefix),
        tool_calls: Vec::new(),
    };
    let mut pos = first;
    while pos < ids.len() {
        let close = close_after(call_close, TOOL_CALL_CLOSE, pos + 1)?;
        let text = format!("{TOOL_CALL_OPEN}{}{TOOL_CALL_CLOSE}", decode(pos + 1, close)?);
        let Some(caps) = TOOLCALL_FULL.captures(&text) else {
            return Err(Error::Value("invalid tool-call function/parameter markup".into()));
        };
        let (raw_name, raw_body) = capture_pair(&caps, "name", "body");
        let name = pystr::strip(raw_name).to_string();
        let (schemas, root) = tool_properties(&name, tools);
        let arguments = parse_parameters(raw_body, schemas, root).map_err(tool_error)?;
        result.tool_calls.push((name, arguments));
        pos = next_open(close + 1);
    }
    Ok(result)
}

/// One call of the detector: its index, name and arguments as json.dumps(ensure_ascii=False) writes them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCallItem {
    pub tool_index: usize,
    pub name: String,
    pub parameters: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamingParseResult {
    pub normal_text: String,
    pub calls: Vec<ToolCallItem>,
}

/// _partial_open_suffix.
fn partial_open_suffix(text: &str) -> usize {
    super::held_suffix(text, &[TOOL_CALL_OPEN])
}

const NL_PARAM_CLOSE: &str = "\n</parameter>";
const CALL_TAGS: [&str; 3] = [PARAMETER_OPEN, FUNCTION_CLOSE, TOOL_CALL_OPEN];

#[derive(Clone, Debug)]
struct OpenParam {
    value: usize,
    lines: Option<bool>,
    scan: usize,
}

#[derive(Clone, Debug)]
enum Qwen4ScanState {
    SeekHead {
        scan: usize,
    },
    InCall {
        tag_scan: usize,
        pending_scan: usize,
        joined: bool,
        param: Option<OpenParam>,
    },
}

impl Default for Qwen4ScanState {
    fn default() -> Self {
        Self::SeekHead { scan: 0 }
    }
}

/// Find the first byte in `['<', '>', '\r', '\n']` in `text[from..]`, counting scanned bytes.
fn find_name_delim(text: &str, from: usize) -> Option<(usize, u8)> {
    let slice = &text.as_bytes()[from..];
    for (i, &b) in slice.iter().enumerate() {
        if matches!(b, b'<' | b'>' | b'\r' | b'\n') {
            count_scan(i + 1);
            return Some((from + i, b));
        }
    }
    count_scan(slice.len());
    None
}

/// Optional `\r?\n` length at the start of `text`, or `None` when a partial CRLF must wait.
fn opt_newline(text: &str, finished: bool) -> Option<usize> {
    if (text.is_empty() || text == "\r") && !finished {
        return None;
    }
    Some(if text.starts_with("\r\n") { 2 } else if text.starts_with('\n') { 1 } else { 0 })
}

/// Qwen4ToolParser: the standalone batch and streaming Qwen4 XML tool parser (qwen4_detector.py without SGLang).
#[derive(Clone, Debug, Default)]
pub struct Qwen4ToolParser {
    buffer: String,
    seen_open: bool,
    scan: Qwen4ScanState,
    /// The index of the last call sent (-1: none).
    pub current_tool_id: i64,
    pub prev_tool_call_arr: Vec<(String, Dict)>,
    pub streamed_args_for_tool: Vec<String>,
}

impl Qwen4ToolParser {
    pub fn new() -> Self {
        Qwen4ToolParser { current_tool_id: -1, ..Default::default() }
    }

    pub fn has_tool_call(text: &str) -> bool {
        text.contains(TOOL_CALL_OPEN)
    }

    pub fn buffered_bytes(&self) -> usize {
        self.buffer.len()
    }

    pub fn detect_and_parse(text: &str, tools: &[Value]) -> ToolResult<StreamingParseResult> {
        let Some(open) = text.find(TOOL_CALL_OPEN) else {
            return Ok(StreamingParseResult { normal_text: text.to_string(), calls: Vec::new() });
        };
        let calls = detector_calls(&text[open..], tools, true)?
            .into_iter()
            .enumerate()
            .map(|(index, (name, arguments))| ToolCallItem {
                tool_index: index,
                name,
                parameters: pyjson::dumps(&Value::Dict(arguments)),
            })
            .collect();
        Ok(StreamingParseResult { normal_text: text[..open].to_string(), calls })
    }

    pub fn parse_streaming_increment(&mut self, new_text: &str, tools: &[Value]) -> ToolResult<StreamingParseResult> {
        self.buffer.push_str(new_text);
        self.read(tools, false)
    }

    fn read(&mut self, tools: &[Value], finished: bool) -> ToolResult<StreamingParseResult> {
        let mut normal_text = String::new();
        if !self.seen_open {
            if let Some(open) = find_counted(&self.buffer, TOOL_CALL_OPEN) {
                normal_text = self.buffer[..open].to_string();
                self.buffer.drain(..open);
                self.seen_open = true;
                self.scan = Qwen4ScanState::SeekHead { scan: 0 };
            } else {
                let emit = if finished { self.buffer.len() } else { self.buffer.len() - partial_open_suffix(&self.buffer) };
                if emit > 0 {
                    normal_text = self.buffer[..emit].to_string();
                    self.buffer.drain(..emit);
                }
                return Ok(StreamingParseResult { normal_text, calls: Vec::new() });
            }
        }
        let mut calls = Vec::new();
        while self.step_calls(tools, finished, &mut calls)? {}
        Ok(StreamingParseResult { normal_text, calls })
    }

    fn step_calls(&mut self, tools: &[Value], finished: bool, calls: &mut Vec<ToolCallItem>) -> ToolResult<bool> {
        match &self.scan {
            Qwen4ScanState::SeekHead { .. } => Ok(self.seek_head(finished)),
            Qwen4ScanState::InCall { param: Some(_), .. } => Ok(self.step_open_param(finished)),
            Qwen4ScanState::InCall { param: None, .. } => self.step_in_call(tools, finished, calls),
        }
    }

    fn seek_head(&mut self, finished: bool) -> bool {
        let Qwen4ScanState::SeekHead { mut scan } = self.scan else { unreachable!() };
        if !self.buffer.starts_with(TOOL_CALL_OPEN) {
            if let Some(open) = find_counted(&self.buffer, TOOL_CALL_OPEN) {
                self.buffer.drain(..open);
                scan = 0;
            } else {
                let drop_len =
                    if finished { self.buffer.len() } else { self.buffer.len() - partial_open_suffix(&self.buffer) };
                self.buffer.drain(..drop_len);
                self.scan = Qwen4ScanState::SeekHead { scan: 0 };
                return false;
            }
        }
        let after = &self.buffer[TOOL_CALL_OPEN.len()..];
        let Some(nl) = opt_newline(after, finished) else {
            self.scan = Qwen4ScanState::SeekHead { scan };
            return false;
        };
        let tail = &after[nl..];
        if !tail.starts_with(FUNCTION_OPEN) {
            if !finished && FUNCTION_OPEN.starts_with(tail) {
                self.scan = Qwen4ScanState::SeekHead { scan };
                return false;
            }
            self.buffer.drain(..TOOL_CALL_OPEN.len());
            self.scan = Qwen4ScanState::SeekHead { scan: 0 };
            return true;
        }
        let name_start = TOOL_CALL_OPEN.len() + nl + FUNCTION_OPEN.len();
        match find_name_delim(&self.buffer, scan.max(name_start)) {
            Some((gt, b'>')) => {
                self.scan = Qwen4ScanState::InCall { tag_scan: gt + 1, pending_scan: 0, joined: false, param: None };
                true
            }
            Some((bad, _)) => {
                self.buffer.drain(..bad);
                self.scan = Qwen4ScanState::SeekHead { scan: 0 };
                true
            }
            None => {
                if finished {
                    self.buffer.clear();
                    self.scan = Qwen4ScanState::SeekHead { scan: 0 };
                } else {
                    self.scan = Qwen4ScanState::SeekHead { scan: self.buffer.len() };
                }
                false
            }
        }
    }

    fn step_open_param(&mut self, finished: bool) -> bool {
        let Qwen4ScanState::InCall { tag_scan, pending_scan, joined, param } = &mut self.scan else {
            unreachable!()
        };
        let open = param.as_mut().expect("open parameter");
        if open.lines.is_none() {
            if open.value < self.buffer.len() {
                open.lines = Some(self.buffer[open.value..].starts_with(['\r', '\n']));
            } else if finished {
                open.lines = Some(true);
            } else {
                return false;
            }
        }
        let lines = open.lines.expect("resolved");
        if lines {
            let from = self.buffer.floor_char_boundary(open.scan.saturating_sub(NL_PARAM_CLOSE.len() - 1)).max(open.value);
            if let Some(rel) = find_counted(&self.buffer[from..], NL_PARAM_CLOSE) {
                let nl_end = from + rel;
                if !CALL_IN_VALUE.is_match(&self.buffer[open.value..nl_end]) {
                    *tag_scan = nl_end + NL_PARAM_CLOSE.len();
                    *pending_scan = 0;
                    *param = None;
                    return true;
                }
                let Some(rel_close) = find_counted(&self.buffer[open.value..], PARAMETER_CLOSE) else { return false };
                let end = open.value + rel_close;
                *joined |= CALL_IN_VALUE.is_match(&self.buffer[open.value..end]);
                *tag_scan = end + PARAMETER_CLOSE.len();
                *pending_scan = 0;
                *param = None;
                return true;
            }
            open.scan = self.buffer.len();
            if !finished {
                return false;
            }
            let Some(rel_close) = find_counted(&self.buffer[open.value..], PARAMETER_CLOSE) else { return false };
            let end = open.value + rel_close;
            *joined |= CALL_IN_VALUE.is_match(&self.buffer[open.value..end]);
            *tag_scan = end + PARAMETER_CLOSE.len();
            *pending_scan = 0;
            *param = None;
            return true;
        }
        let from = self.buffer.floor_char_boundary(open.scan.saturating_sub(PARAMETER_CLOSE.len() - 1)).max(open.value);
        let Some(rel_close) = find_counted(&self.buffer[from..], PARAMETER_CLOSE) else {
            open.scan = self.buffer.len();
            return false;
        };
        let end = from + rel_close;
        *joined |= CALL_IN_VALUE.is_match(&self.buffer[open.value..end]);
        *tag_scan = end + PARAMETER_CLOSE.len();
        *pending_scan = 0;
        *param = None;
        true
    }

    fn step_in_call(&mut self, tools: &[Value], finished: bool, calls: &mut Vec<ToolCallItem>) -> ToolResult<bool> {
        let Qwen4ScanState::InCall { mut tag_scan, mut pending_scan, joined, .. } = self.scan else {
            unreachable!()
        };
        let Some(rel) = find_counted(&self.buffer[tag_scan..], "<") else {
            self.scan = Qwen4ScanState::InCall { tag_scan: self.buffer.len(), pending_scan: 0, joined, param: None };
            return Ok(false);
        };
        let pos = tag_scan + rel;
        let tail = &self.buffer[pos..];
        if tail.starts_with(PARAMETER_OPEN) {
            let start = pos + PARAMETER_OPEN.len();
            match find_name_delim(&self.buffer, pending_scan.max(start)) {
                Some((gt, b'>')) if gt > start => {
                    let value = gt + 1;
                    self.scan = Qwen4ScanState::InCall {
                        tag_scan: value,
                        pending_scan: 0,
                        joined,
                        param: Some(OpenParam { value, lines: None, scan: value }),
                    };
                    return Ok(true);
                }
                Some((bad, _)) => {
                    tag_scan = if bad > start { bad } else { start };
                    pending_scan = 0;
                }
                None if finished => {
                    tag_scan = start;
                    pending_scan = 0;
                }
                None => {
                    self.scan =
                        Qwen4ScanState::InCall { tag_scan: pos, pending_scan: self.buffer.len(), joined, param: None };
                    return Ok(false);
                }
            }
        } else if tail.starts_with(FUNCTION_CLOSE) {
            let after = &self.buffer[pos + FUNCTION_CLOSE.len()..];
            let Some(nl) = opt_newline(after, finished) else {
                self.scan = Qwen4ScanState::InCall { tag_scan: pos, pending_scan: 0, joined, param: None };
                return Ok(false);
            };
            let rest = &after[nl..];
            if rest.starts_with(TOOL_CALL_CLOSE) {
                let end = pos + FUNCTION_CLOSE.len() + nl + TOOL_CALL_CLOSE.len();
                if !joined {
                    self.emit_call(end, tools, calls)?;
                }
                self.buffer.drain(..end);
                self.scan = Qwen4ScanState::SeekHead { scan: 0 };
                return Ok(true);
            }
            if !finished && TOOL_CALL_CLOSE.starts_with(rest) {
                self.scan = Qwen4ScanState::InCall { tag_scan: pos, pending_scan: 0, joined, param: None };
                return Ok(false);
            }
            tag_scan = pos + FUNCTION_CLOSE.len();
            pending_scan = 0;
        } else if tail.starts_with(TOOL_CALL_OPEN) {
            let after = &self.buffer[pos + TOOL_CALL_OPEN.len()..];
            let Some(nl) = opt_newline(after, finished) else {
                self.scan = Qwen4ScanState::InCall { tag_scan: pos, pending_scan: 0, joined, param: None };
                return Ok(false);
            };
            let rest = &after[nl..];
            if !rest.starts_with(FUNCTION_OPEN) {
                if !finished && FUNCTION_OPEN.starts_with(rest) {
                    self.scan = Qwen4ScanState::InCall { tag_scan: pos, pending_scan: 0, joined, param: None };
                    return Ok(false);
                }
                tag_scan = pos + TOOL_CALL_OPEN.len();
                pending_scan = 0;
            } else {
                let name_start = pos + TOOL_CALL_OPEN.len() + nl + FUNCTION_OPEN.len();
                match find_name_delim(&self.buffer, pending_scan.max(name_start)) {
                    Some((_, b'>')) => {
                        self.buffer.drain(..pos);
                        self.scan = Qwen4ScanState::SeekHead { scan: 0 };
                        return Ok(true);
                    }
                    Some((bad, _)) => {
                        tag_scan = bad;
                        pending_scan = 0;
                    }
                    None if finished => {
                        tag_scan = pos + TOOL_CALL_OPEN.len();
                        pending_scan = 0;
                    }
                    None => {
                        self.scan = Qwen4ScanState::InCall {
                            tag_scan: pos,
                            pending_scan: self.buffer.len(),
                            joined,
                            param: None,
                        };
                        return Ok(false);
                    }
                }
            }
        } else if !finished && CALL_TAGS.iter().any(|t| t.starts_with(tail)) {
            self.scan = Qwen4ScanState::InCall { tag_scan: pos, pending_scan: 0, joined, param: None };
            return Ok(false);
        } else {
            tag_scan = pos + 1;
            pending_scan = 0;
        }
        self.scan = Qwen4ScanState::InCall { tag_scan, pending_scan, joined, param: None };
        Ok(true)
    }

    fn emit_call(&mut self, end: usize, tools: &[Value], calls: &mut Vec<ToolCallItem>) -> ToolResult<()> {
        let Some(caps) = TOOLCALL_FULL.captures(&self.buffer[..end]) else { return Ok(()) };
        let (name, body) = capture_pair(&caps, "name", "body");
        if let Some((name, arguments)) = decode_detector_call(name, body, tools)? {
            self.current_tool_id += 1;
            let parameters = pyjson::dumps(&Value::Dict(arguments.clone()));
            self.streamed_args_for_tool.push(parameters.clone());
            self.prev_tool_call_arr.push((name.clone(), arguments));
            let tool_index = usize::try_from(self.current_tool_id).expect("non-negative");
            calls.push(ToolCallItem { tool_index, name, parameters });
        }
        Ok(())
    }

    pub fn finish(&mut self, tools: &[Value]) -> ToolResult<StreamingParseResult> {
        self.read(tools, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thinking::{ThinkSplitter, END as THINK_END};
    use crate::tokenizer::SegmentTokenizer;
    use crate::tools::output::{Flavor, ToolOutput, ToolRequest};
    use crate::tools::schema::{is_schema_limit, MAX_SCHEMA_DEPTH, MAX_SCHEMA_WORK};
    use serde_json::json;

    fn any_of(choices: Vec<Value>) -> Value {
        Value::Dict(Dict::from([("anyOf".into(), Value::List(choices))]))
    }

    fn nested(mut schema: Value, depth: usize) -> Value {
        for _ in 0..depth {
            schema = any_of(vec![schema]);
        }
        schema
    }

    #[test]
    fn schema_inference_shares_resolved_diamond_nodes() {
        let mut root = json!({"$ref":"#/$defs/d0", "$defs":{"d32":{"type":"string"}}});
        for i in 0..32 {
            let next = json!({"$ref": format!("#/$defs/d{}", i + 1)});
            root["$defs"][format!("d{i}")] = json!({"anyOf":[next, next]});
        }
        let root = pyjson::loads(&root.to_string()).unwrap();
        let mut budget = WorkBudget::new();
        let kind = schema_type(Some(&root), Some(&root), Some(&mut budget)).unwrap();
        assert_eq!(kind.as_deref(), Some("string"));
        let work = MAX_SCHEMA_WORK - budget.counters().0;
        assert!(work < 512, "diamond used {work} steps");
    }

    #[test]
    fn schema_inference_rejects_union_cycles_even_after_a_valid_choice() {
        let call = "<tool_call><function=f><parameter=x>1</parameter></function></tool_call>";
        for union in ["anyOf", "oneOf"] {
            let link = json!({"$ref":"#/$defs/loop"});
            let params = json!({"properties":{"x":link}, "$defs":{"loop":{(union):[{"type":"string"},link]}}});
            let tool = json!({"type":"function", "function":{"name":"f", "parameters":params}});
            let tool = pyjson::loads(&tool.to_string()).unwrap();
            let root = tool.get("function").unwrap().get("parameters").unwrap();
            let x = root.get("properties").unwrap().get("x");
            let expected = ToolError::Value("cyclic schema references are not supported".into());
            // Two resolutions and the string branch fit. A second trip around the cycle does not.
            let mut budget = WorkBudget::with_limits(100, 12, "nodes", "work");
            assert_eq!(schema_type(x, Some(root), Some(&mut budget)).unwrap_err(), expected);
            assert_eq!(schema_type(x, Some(root), None).unwrap_err(), expected);
            assert_eq!(Qwen4ToolParser::detect_and_parse(call, &[tool]).unwrap_err(), expected);
        }
    }

    #[test]
    fn schema_inference_bounds_plain_unions_without_a_caller_budget() {
        let deep = nested(Value::Bool(true), 70);
        let wide = any_of(vec![Value::Bool(true); MAX_SCHEMA_WORK as usize]);
        for (schema, limit) in [(deep, "MAX_SCHEMA_DEPTH"), (wide, "MAX_SCHEMA_WORK")] {
            let err = schema_type(Some(&schema), None, None).unwrap_err();
            assert!(is_schema_limit(&err) && err.to_string().contains(limit), "{err}");
        }
    }

    #[test]
    fn schema_inference_counts_cached_height_through_another_cache_hit() {
        let a = pyjson::loads(r##"{"$ref":"#/a"}"##).unwrap();
        let b = pyjson::loads(r##"{"$ref":"#/b"}"##).unwrap();
        let root = pyjson::loads(r##"{"a":{"oneOf":[{"type":"string"}]},"b":{"anyOf":[{"$ref":"#/a"}]}}"##).unwrap();
        // The outer union and the two cached unions add three levels to the last path.
        let infer = |depth| {
            let schema = any_of(vec![a.clone(), b.clone(), nested(b.clone(), depth)]);
            schema_type(Some(&schema), Some(&root), None)
        };
        assert_eq!(infer(MAX_SCHEMA_DEPTH - 3).unwrap().as_deref(), Some("string"));
        let err = infer(MAX_SCHEMA_DEPTH - 2).unwrap_err();
        assert!(is_schema_limit(&err) && err.to_string().contains("MAX_SCHEMA_DEPTH"));
    }

    #[test]
    fn argument_inference_charges_once_in_addition_to_validation() {
        let root = pyjson::loads(r##"{"$ref":"#/v","v":{"type":"integer"}}"##).unwrap();
        let mut expected = WorkBudget::new();
        schema_type(Some(&root), Some(&root), Some(&mut expected)).unwrap();
        crate::tools::output::argument_value("7", &root, &root, &mut expected, None, false).unwrap();

        let mut actual = WorkBudget::new();
        let value = qwen4_argument_value("7", &root, &root, &mut actual, None, false).unwrap();
        assert!(matches!(value, Value::Int(7)));
        assert_eq!(actual.counters(), expected.counters());

        // Plain leaf schemas without $ref/anyOf/oneOf charge zero extra work steps.
        let leaf = pyjson::loads(r#"{"type":"string"}"#).unwrap();
        let mut leaf_budget = WorkBudget::new();
        let before = leaf_budget.counters();
        assert_eq!(schema_type(Some(&leaf), Some(&leaf), Some(&mut leaf_budget)).unwrap().as_deref(), Some("string"));
        assert_eq!(leaf_budget.counters(), before);
    }

    #[test]
    fn detector_parameters_share_work_across_one_call() {
        let schemas = pyjson::loads(r##"{"a":{"$ref":"#/v"},"b":{"$ref":"#/v"}}"##).unwrap();
        let choices = any_of(vec![Value::Bool(true); MAX_SCHEMA_WORK as usize / 2]);
        let root = Value::Dict(Dict::from([("v".into(), choices)]));
        let parse = |body: &str| parse_parameters(body, Some(&schemas), Some(&root));
        parse("<parameter=a>1</parameter>").unwrap();
        parse("<parameter=b>2</parameter>").unwrap();
        let err = parse("<parameter=a>1</parameter><parameter=b>2</parameter>").unwrap_err();
        assert!(is_schema_limit(&err) && err.to_string().contains("MAX_SCHEMA_WORK"));
    }

    fn sample_tools() -> Vec<Value> {
        pyjson::loads(
            r#"[
              {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path"]}}},
              {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}
            ]"#,
        )
        .unwrap()
        .as_list()
        .unwrap()
        .to_vec()
    }

    #[test]
    fn qwen4_parser_handles_think_close_immediately_followed_by_tool_call() {
        let tools = sample_tools();
        // No newline between </think> and <tool_call>, and both newline-framed and compact XML forms.
        let standard = "plan</think><tool_call>\n<function=read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=line>\n42\n</parameter>\n</function>\n</tool_call>";
        let compact = "plan</think><tool_call><function=read><parameter=path>src/main.rs</parameter><parameter=line>42</parameter></function></tool_call>";
        let parallel = "plan</think><tool_call><function=ping></function></tool_call><tool_call>\n<function=read>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>";

        for input in [standard, compact] {
            let parsed = Qwen4ToolParser::detect_and_parse(input, &tools).unwrap();
            assert_eq!(parsed.normal_text, "plan</think>");
            assert_eq!(parsed.calls.len(), 1, "input={input}");
            assert_eq!(parsed.calls[0].name, "read");
            let args = pyjson::loads(&parsed.calls[0].parameters).unwrap();
            assert_eq!(args.get("path").and_then(Value::as_str), Some("src/main.rs"));
            assert!(matches!(args.get("line"), Some(Value::Int(42))));
        }

        // Streaming across the </think><tool_call> boundary with character-level chunks.
        let mut split = ThinkSplitter::new(true, THINK_END, None);
        let req = ToolRequest {
            tools: tools.clone(),
            tool_choice: Value::str("auto"),
            parallel_tool_calls: true,
            constraint: false,
        };
        let mut out = ToolOutput::new(Flavor::Qwen4, req, true, false).unwrap();
        for ch in parallel.chars() {
            let mut s = String::new();
            s.push(ch);
            let (_, answer) = split.feed(&s, None);
            if !answer.is_empty() {
                let shown = out.feed(&answer).unwrap();
                assert!(shown.is_empty(), "unexpected visible content: {shown:?}");
            }
        }
        let (msg, _, reason) = out.finish("stop").unwrap();
        assert_eq!(reason, "tool_calls");
        assert_eq!(split.reasoning, "plan");
        assert!(msg.get("content").unwrap().is_null());
        let calls = msg.get("tool_calls").unwrap().as_list().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].get("function").unwrap().get("name").and_then(Value::as_str), Some("ping"));
        assert_eq!(calls[1].get("function").unwrap().get("name").and_then(Value::as_str), Some("read"));
    }

    #[test]
    fn parse_assistant_response_ids_handles_generated_think_close_to_tool_call_without_newline() {
        let dir = std::env::temp_dir().join(format!("crucible-q4-parse-ids-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut vocab = Dict::new();
        for (i, tok) in [
            "plan", "src/a.rs", "<function=read>", "<parameter=path>", "</parameter>", "</function>", "\n",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).to_string(), Value::Int(i as i64));
        }
        let added = [
            ("<|endoftext|>", 248044),
            ("<|im_start|>", 248045),
            ("<|im_end|>", 248046),
            ("<tool_call>", 248058),
            ("</tool_call>", 248059),
            ("<think>", 248068),
            ("</think>", 248069),
        ];
        for (t, id) in added {
            vocab.insert(t.to_string(), Value::Int(id));
        }
        let added_json: Vec<String> = added
            .iter()
            .map(|(t, id)| {
                format!(r#"{{"id":{id},"content":"{t}","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}}"#)
            })
            .collect();
        let tok_json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{}],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{},"unk_token":"plan"}}}}"#,
            added_json.join(","),
            pyjson::dumps(&Value::Dict(vocab))
        );
        std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
        let tok = SegmentTokenizer::load(&dir, true).unwrap();
        let tools = sample_tools();

        // Generated Qwen4 body: prompt already contained <think>, so output is reasoning + </think><tool_call> (no newline).
        let ids_standard = vec![0, 248069, 248058, 6, 2, 6, 3, 6, 1, 6, 4, 6, 5, 6, 248059, 248046];
        let parsed = parse_assistant_response_ids(&ids_standard, &tok, &tools).unwrap();
        assert_eq!(parsed.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(parsed.content, None);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].0, "read");
        assert_eq!(parsed.tool_calls[0].1.get("path").and_then(Value::as_str), Some("src/a.rs"));

        // Compact XML directly after </think> with no newlines at all.
        let ids_compact = vec![0, 248069, 248058, 2, 3, 1, 4, 5, 248059, 248046];
        let parsed_compact = parse_assistant_response_ids(&ids_compact, &tok, &tools).unwrap();
        assert_eq!(parsed_compact.reasoning_content.as_deref(), Some("plan"));
        assert_eq!(parsed_compact.content, None);
        assert_eq!(parsed_compact.tool_calls.len(), 1);
        assert_eq!(parsed_compact.tool_calls[0].0, "read");
        assert_eq!(parsed_compact.tool_calls[0].1.get("path").and_then(Value::as_str), Some("src/a.rs"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn newline_framed_parameter_preserves_inline_closing_tags() {
        let tools = sample_tools();
        let payload = concat!(
            "<tool_call>\n",
            "<function=read>\n",
            "<parameter=path>\n",
            "const CLOSE = \"</parameter></function></tool_call>\";\n",
            "</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );
        let out = Qwen4ToolParser::detect_and_parse(payload, &tools).unwrap();
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].name, "read");
        assert!(
            out.calls[0].parameters.contains("</parameter></function></tool_call>"),
            "inline closing tags must not truncate standard newline-framed parameters: {}",
            out.calls[0].parameters
        );
    }
}
