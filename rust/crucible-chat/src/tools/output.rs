//! server/tool_output.py: parse the checkpoint's typed XML-like calls into strict OpenAI tool calls, with the
//! content fallback, and the Qwen4 subclass (qwen4_format.Qwen4ToolOutput). One struct serves both: [Flavor]
//! selects the overridden methods. The Hy4 subclass (hy4_format.Hy4ToolOutput) has its methods in tools/hy4.rs.
use super::frame::{
    self, block_end, call_end, match_at, strict_value_close, Definitions, Scan, END, FUNCTION, INVOKE_END,
    INVOKE_START, OPEN_TAG, PARAMETER, PARAMETER_CLOSE, PARAMETER_TAG, START,
};
use super::schema::{json_value, matches, nested_past_limit, resolve, types, whole_numbers, TypeSet, WorkBudget};
use super::stream::ToolCallStream;
use super::{dict_get, held_suffix, malformed, new_call_id, ToolError, ToolResult, EMPTY_DICT};
use crate::exact_cache::{value_bytes, ExactCache};
use crate::pyjson::{self, Duplicates, LoadOptions};
use crate::pystr;
use crate::value::{Dict, Value};
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::{Arc, LazyLock};

#[path = "lenient.rs"]
mod lenient;

/// A tool-call output of a model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flavor {
    /// The checkpoint's form (Flash-Next): "<tool_call>" and "<invoke>" blocks, tool_output.ToolOutput.
    Checkpoint,
    /// Qwen4: "<tool_call>" only, CRLF normalization and schema-aware typing (Qwen4ToolOutput).
    Qwen4,
    /// Hy4-flash: the "<tool_calls:opensource>" tag form (hy4_format.Hy4ToolOutput, tools/hy4.rs). Its
    /// open_call, parse_calls and stream states are specific to this flavor.
    Hy4,
    /// GLM-5.3-Flash: `<tool_call>{name}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`.
    Glm5Next,
    /// DeepSeek-V4.1: spaced DSML `<｜DSML｜ calls><｜DSML｜ invoke ...><｜DSML｜ parameter ...>`.
    DeepseekV41,
}

/// The fields of api.Request that the tool output reads.
#[derive(Clone, Debug)]
pub struct ToolRequest {
    /// The request's tools as validated: {"type": "function", "function": {...}} each.
    pub tools: Vec<Value>,
    pub tool_choice: Value,
    pub parallel_tool_calls: bool,
    /// A call grammar is armed (request.constraint is not None).
    pub constraint: bool,
}

impl ToolRequest {
    /// {name: function} of the request's tools.
    pub fn definitions(&self) -> ToolResult<Definitions> {
        let mut definitions = Definitions::new();
        for tool in &self.tools {
            let function = tool.get("function").ok_or_else(|| ToolError::Escape("KeyError: 'function'".into()))?;
            let name = function.get("name").and_then(Value::as_str);
            let name = name.ok_or_else(|| ToolError::Escape("KeyError: 'name'".into()))?;
            let stated = if self.constraint { definition_as_written(function) } else { None };
            definitions.insert(name.to_string(), stated.unwrap_or_else(|| function.clone()));
        }
        Ok(definitions)
    }

    /// definitions, shared with the earlier requests that had the same tools.
    pub fn shared_definitions(&self) -> ToolResult<Arc<Definitions>> {
        static DEFINITIONS: ExactCache<Definitions> = ExactCache::new();
        if self.tools.is_empty() {
            return self.definitions().map(Arc::new);
        }
        let options = if self.constraint { "constraint" } else { "" };
        let bytes = |definitions: &Definitions| {
            definitions.iter().map(|(name, function)| name.len() + value_bytes(function)).sum()
        };
        DEFINITIONS.get_or_compute(options, &[&self.tools], bytes, || self.definitions())
    }

    pub fn choice_name(&self) -> Option<&str> {
        self.tool_choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str)
    }
}

/// A strict function whose parameters state how the call grammar writes them: raw text for a parameter that is only a
/// string, JSON for every other one. The parsers read the type at the root's `properties`. A type behind a root union,
/// an `allOf`, a union with null or a literal is not there, and then "123" and 123 are the same characters. None: the
/// function states its types, or the server has no grammar for it.
fn definition_as_written(function: &Value) -> Option<Value> {
    if !matches!(function.get("strict"), Some(Value::Bool(true))) {
        return None;
    }
    let root = function.get("parameters")?;
    let mut b = WorkBudget::new();
    let resolved = resolve(root, root, 0, &mut b).ok()?.as_dict()?;
    let mut changed = COMBINATORS.iter().any(|key| resolved.contains_key(*key));
    let mut properties = declared_properties(root, root, 0, &mut b).ok()?;
    for schema in properties.values_mut() {
        if let Some(stated) = stated_type(schema, root, &mut b).ok()? {
            *schema = stated;
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    let mut parameters = root.as_dict()?.clone();
    if let Some(reference) = parameters.shift_remove("$ref") {
        // resolve does not read the fields beside a $ref.
        parameters.insert("allOf".into(), Value::List(vec![one_field("$ref", reference)]));
    }
    parameters.insert("properties".into(), Value::Dict(properties));
    let mut function = function.as_dict()?.clone();
    function.insert("parameters".into(), Value::Dict(parameters));
    Some(Value::Dict(function))
}

const COMBINATORS: [&str; 3] = ["allOf", "anyOf", "oneOf"];

fn one_field(key: &str, value: Value) -> Value {
    Value::Dict([(key.to_string(), value)].into_iter().collect())
}

fn branches<'a>(d: &'a Dict, key: &str) -> &'a [Value] {
    d.get(key).and_then(Value::as_list).unwrap_or_default()
}

/// True when `schema` accepts no value: `false`, a `$ref` to it, an `allOf` with an unsatisfiable branch,
/// or a nonempty `anyOf` or `oneOf` whose branches are all unsatisfiable.
fn unsatisfiable(
    schema: &Value,
    root: &Value,
    depth: usize,
    b: &mut WorkBudget,
    seen: &mut HashSet<usize>,
) -> ToolResult<bool> {
    let resolved = resolve(schema, root, depth, b)?;
    if matches!(resolved, Value::Bool(false)) {
        return Ok(true);
    }
    let Some(d) = resolved.as_dict() else {
        return Ok(false);
    };
    let key = resolved as *const Value as usize;
    if !seen.insert(key) {
        return Ok(false);
    }
    let result = (|| -> ToolResult<bool> {
        for branch in branches(d, "allOf") {
            if unsatisfiable(branch, root, depth + 1, b, seen)? {
                return Ok(true);
            }
        }
        for combinator in ["anyOf", "oneOf"] {
            let list = branches(d, combinator);
            if !list.is_empty() {
                let mut all_dead = true;
                for branch in list {
                    if !unsatisfiable(branch, root, depth + 1, b, seen)? {
                        all_dead = false;
                        break;
                    }
                }
                if all_dead {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    })();
    seen.remove(&key);
    result
}

/// The properties of an object schema and of the branches of its combinators.
fn declared_properties(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<Dict> {
    let Some(d) = resolve(schema, root, depth, b)?.as_dict() else { return Ok(Dict::new()) };
    let mut out = d.get("properties").and_then(Value::as_dict).cloned().unwrap_or_default();
    let empty = |schema: &Value| matches!(schema, Value::Bool(true)) || schema.as_dict().is_some_and(Dict::is_empty);
    for branch in branches(d, "allOf") {
        for (name, own) in declared_properties(branch, root, depth + 1, b)? {
            // {} beside a typed declaration of the same name adds nothing.
            if out.get(&name).is_none_or(empty) {
                out.insert(name, own);
            }
        }
    }
    let mut choices = Dict::new();
    let mut seen = HashSet::new();
    for branch in branches(d, "anyOf").iter().chain(branches(d, "oneOf")) {
        for (name, own) in declared_properties(branch, root, depth + 1, b)? {
            // Skip unreachable property schemas (matches structured.rs::one_reading_per_name).
            if unsatisfiable(&own, root, depth + 1, b, &mut seen)? {
                continue;
            }
            if let Value::List(all) = choices.entry(name).or_insert_with(|| Value::List(vec![])) {
                all.push(own);
            }
        }
    }
    for (name, all) in choices {
        out.entry(name).or_insert_with(|| one_field("anyOf", all));
    }
    Ok(out)
}

/// A schema for the values of `schema` that states raw text or JSON; None when `schema` states it.
fn stated_type(schema: &Value, root: &Value, b: &mut WorkBudget) -> ToolResult<Option<Value>> {
    let Some(d) = resolve(schema, root, 0, b)?.as_dict() else { return Ok(None) };
    let hidden = ["const", "enum"].iter().chain(&COMBINATORS).any(|key| d.contains_key(*key));
    if matches!(d.get("type"), Some(Value::Str(_))) || !(hidden || d.contains_key("type")) {
        return Ok(None);
    }
    let mut stated = Dict::new();
    if only_text(schema, root, 0, b)? {
        stated.insert("type".into(), Value::str("string"));
    }
    stated.insert("allOf".into(), Value::List(vec![schema.clone()]));
    Ok(Some(Value::Dict(stated)))
}

/// True when the call grammar writes a value of `schema` as raw text (crucible-server structured.raw_string). That
/// grammar has an allOf only for one branch that limits the value, or for objects.
fn only_text(schema: &Value, root: &Value, depth: usize, b: &mut WorkBudget) -> ToolResult<bool> {
    let Some(d) = resolve(schema, root, depth, b)?.as_dict() else { return Ok(false) };
    if d.contains_key("type") {
        return Ok(types(schema, root, 0, b)? == TypeSet::STRING);
    }
    for branch in branches(d, "allOf") {
        if only_text(branch, root, depth + 1, b)? {
            return Ok(true);
        }
    }
    let choices = if d.contains_key("anyOf") { branches(d, "anyOf") } else { branches(d, "oneOf") };
    for branch in choices {
        if !only_text(branch, root, depth + 1, b)? {
            return Ok(false);
        }
    }
    Ok(!choices.is_empty())
}

/// The schema-only failure codes of calls that may pass through (UNCHECKED).
pub type Soft<'a> = Option<&'a mut Vec<&'static str>>;

/// tool_output.unchecked: record a schema-only failure when the call may pass through, else raise it.
pub fn unchecked(soft: &mut Soft<'_>, code: &'static str, message: &str) -> ToolResult<()> {
    match soft {
        None => Err(malformed(message, code)),
        Some(list) => {
            list.push(code);
            Ok(())
        }
    }
}

static PASS_NAME: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\A[A-Za-z0-9_.-]{1,128}\z").expect("pattern"));

pub fn pass_name(name: &str) -> bool {
    PASS_NAME.is_match(name)
}

pub fn strict_json() -> LoadOptions {
    LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: true }
}

/// tool_output.argument_value.
pub fn argument_value(
    raw: &str,
    schema: &Value,
    root: &Value,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    let value = raw.strip_prefix('\n').unwrap_or(raw);
    let value = value.strip_suffix('\n').unwrap_or(value);
    let declared = types(schema, root, 0, b)?;
    let (parsed, tainted) = if declared == TypeSet::STRING {
        (Value::str(value), false)
    } else {
        match pyjson::loads_report(value, strict_json()) {
            Ok(result) => result,
            Err(error) if error.is_too_deep() => (nested_past_limit(value.trim_start().starts_with('{')), false),
            Err(_) => {
                if !declared.has("string") && !declared.is_empty() {
                    unchecked(&mut soft, "parameter_json", "a parameter is not valid JSON for its declared type.")?;
                    return Ok(Value::str(value));
                }
                (Value::str(value), false)
            }
        }
    };
    checked_value(parsed, tainted, value, schema, root, b, soft, whole)
}

/// The tail of argument_value and qwen4_argument_value: json_value, whole_numbers and the schema match.
#[allow(clippy::too_many_arguments)]
pub fn checked_value(
    parsed: Value,
    tainted: bool,
    value: &str,
    schema: &Value,
    root: &Value,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    whole: bool,
) -> ToolResult<Value> {
    // Depth 1: the value sits inside the arguments object, as the next request's history check counts it.
    let parsed = match json_value(&parsed, tainted, 1) {
        Ok(()) if whole => whole_numbers(&parsed),
        Ok(()) => parsed,
        Err(error) => {
            let Some(list) = soft.as_deref_mut() else { return Err(error) };
            // For example 1e999: JSON, but not a finite value; the raw text goes out.
            list.push("parameter_json");
            return Ok(Value::str(value));
        }
    };
    if !matches(&parsed, schema, root, b)? {
        unchecked(&mut soft, "schema_mismatch", "a parameter does not match its advertised schema.")?;
    }
    Ok(parsed)
}

/// The tags of one call form (tool_invoke.Form).
pub struct Form {
    pub function: &'static LazyLock<Regex>,
    pub parameter: &'static LazyLock<Regex>,
    pub close: &'static str,
}

pub static CHECKPOINT: Form = Form { function: &FUNCTION, parameter: &PARAMETER, close: "</function>" };
pub static INVOKE: Form = Form { function: &OPEN_TAG, parameter: &PARAMETER_TAG, close: INVOKE_END };

/// The call dict of the original: {"id", "type": "function", "function": {"name", "arguments"}}.
pub fn call_value(id: String, name: &str, arguments: &Dict) -> ToolResult<Value> {
    let arguments =
        pyjson::dumps_compact(&Value::Dict(arguments.clone())).map_err(|e| ToolError::Value(e.to_string()))?;
    let mut function = Dict::new();
    function.insert("name".into(), Value::str(name));
    function.insert("arguments".into(), Value::Str(arguments));
    let mut call = Dict::new();
    call.insert("id".into(), Value::Str(id));
    call.insert("type".into(), Value::str("function"));
    call.insert("function".into(), Value::Dict(function));
    Ok(Value::Dict(call))
}

/// The value reader of a parse: argument_value or qwen4_argument_value.
type ValueReader = fn(&str, &Value, &Value, &mut WorkBudget, Soft<'_>, bool) -> ToolResult<Value>;

/// The common loop of tool_output.parse_function and qwen4_format.parse_qwen4_function over the body after the
/// function tag.
#[allow(clippy::too_many_arguments)]
pub fn parse_parameters_loop(
    body: &str,
    mut position: usize,
    name: &str,
    form: &Form,
    definitions: &Definitions,
    b: &mut WorkBudget,
    mut soft: Soft<'_>,
    whole: bool,
    read: ValueReader,
) -> ToolResult<Value> {
    let definition = definitions.get(name);
    let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
    if definition.is_none() {
        if !pass_name(name) {
            soft = None;
        }
        unchecked(&mut soft, "unknown_function", "the function is not advertised.")?;
    } else if strict {
        soft = None;
    }
    let schema = match definition {
        Some(d) => dict_get(d, "parameters", &EMPTY_DICT)?,
        None => &EMPTY_DICT,
    };
    let resolved = resolve(schema, schema, 0, b)?;
    let properties = match resolved {
        Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
        _ => &EMPTY_DICT,
    };
    let first = soft.as_ref().map_or(0, |s| s.len());
    let mut arguments = Dict::new();
    let mut raws: HashMap<&str, &str> = HashMap::new();
    let mut repeats = false;
    while !pystr::lstrip(&body[position..]).starts_with(form.close) {
        position += body[position..].len() - pystr::lstrip(&body[position..]).len();
        let Some((parameter_end, key)) = match_at(form.parameter, body, position) else {
            return Err(malformed("expected a parameter tag or function end.", "parameter_tag"));
        };
        if strict && raws.contains_key(key) {
            return Err(malformed("parameter names must be unique.", "duplicate_parameter"));
        }
        let mut close = Scan::Off;
        if strict {
            if let Some(property) = properties.as_dict().and_then(|p| p.get(key)) {
                // A strict value can hold the tag inside a JSON string (tool_frame.py).
                close = strict_value_close(body, parameter_end, property, schema, b)?;
            }
        }
        if close == Scan::Off {
            close = body[parameter_end..].find(PARAMETER_CLOSE).map_or(Scan::Open, |i| Scan::At(parameter_end + i));
        }
        let Scan::At(close) = close else {
            return Err(malformed("a parameter end tag is missing.", "incomplete_call"));
        };
        let raw = &body[parameter_end..close];
        position = close + PARAMETER_CLOSE.len();
        if let Some(earlier) = raws.insert(key, raw) {
            // The model can close a long call with a parameter that it already wrote. The same text again adds
            // nothing, so the call stays valid. Two texts for one name are a conflict that only the model can solve.
            if earlier != raw {
                return Err(malformed("parameter names must be unique.", "duplicate_parameter"));
            }
            repeats = true;
            continue;
        }
        let property = dict_get(properties, key, &EMPTY_DICT)?;
        let value = read(raw, property, schema, b, soft.as_deref_mut(), whole)?;
        arguments.insert(key.to_string(), value);
    }
    let rest = &pystr::lstrip(&body[position..])[form.close.len()..];
    if !pystr::strip(rest).is_empty() {
        return Err(malformed("unexpected text after the function end.", "unexpected_text"));
    }
    // A parameter that already failed also fails the object; one code per cause.
    if !matches(&Value::Dict(arguments.clone()), schema, schema, b)? && soft.as_ref().is_none_or(|s| s.len() == first) {
        unchecked(&mut soft, "schema_mismatch", "arguments do not match the advertised object schema.")?;
    }
    if repeats {
        unchecked(&mut soft, "duplicate_parameter", "parameter names must be unique.")?;
    }
    call_value(new_call_id(), name, &arguments)
}

/// tool_output.parse_function: one call in the checkpoint form (the text between the call tags) or the <invoke>
/// form (the whole block).
pub fn parse_function(
    block: &str,
    definitions: &Definitions,
    b: &mut WorkBudget,
    soft: Soft<'_>,
    form: &Form,
    whole: bool,
) -> ToolResult<Value> {
    let body = pystr::lstrip(block);
    let Some((function_end, name)) = match_at(form.function, body, 0) else {
        return Err(malformed("expected a function tag.", "function_tag"));
    };
    parse_parameters_loop(body, function_end, name, form, definitions, b, soft, whole, argument_value)
}

/// One streamed call: its id, name and the argument text already sent.
#[derive(Clone, Debug)]
pub struct SentCall {
    pub id: String,
    pub name: String,
    pub sent: String,
}

impl SentCall {
    pub(super) fn delta(&self, index: usize) -> Value {
        let mut function = Dict::new();
        function.insert("name".into(), Value::str(&self.name));
        function.insert("arguments".into(), Value::str(&self.sent));
        let mut item = Dict::new();
        item.insert("index".into(), Value::Int(index as i64));
        item.insert("id".into(), Value::str(&self.id));
        item.insert("type".into(), Value::str("function"));
        item.insert("function".into(), Value::Dict(function));
        tool_calls_delta(item)
    }
}

/// tool_output.ToolOutput and qwen4_format.Qwen4ToolOutput.
pub struct ToolOutput {
    pub flavor: Flavor,
    pub request: Rc<ToolRequest>,
    pub whole: bool,
    pub definitions: Arc<Definitions>,
    pub pending: String,
    dsml_prose: crate::deepseekv41::dsml::DsmlProse,
    pub content: String,
    pub calls_text: Option<String>,
    /// The output did not parse as valid calls and is returned as content.
    pub fallback: bool,
    /// The fixed reason code of a fallback.
    pub invalid: Option<String>,
    /// Reason codes of calls that went out with a schema-only failure (UNCHECKED).
    pub unchecked: Vec<&'static str>,
    pub stream: Option<ToolCallStream>,
    pub deltas: Vec<Value>,
    /// The length of calls_text (in characters) at the last prose check (release).
    checked: usize,
    pub free_text: bool,
    pub free_calls: usize,
    /// A stop string cut the output: a call without its end tags is not complete.
    pub stopped: bool,
    lenient: lenient::Lenient,
    /// Cache the result, not the deltas. A second parse could allocate new call IDs.
    finished: Option<Box<ToolResult<(Value, String)>>>,
}

/// RECHECK: prose that starts with "<invoke" is checked again while it is at most this long, then each time it
/// doubles.
const RECHECK: usize = 256;

/// tool_output.first_start: the index of the first call start tag in text[start..].
pub fn first_start(text: &str, start: usize) -> Option<usize> {
    let is_start = |i: &usize| text[*i..].starts_with(START) || text[*i..].starts_with(INVOKE_START);
    text[start..].match_indices('<').map(|(i, _)| start + i).find(is_start)
}

impl ToolOutput {
    pub fn new(flavor: Flavor, request: ToolRequest, stream: bool, whole: bool) -> ToolResult<ToolOutput> {
        let definitions = request.shared_definitions()?;
        let request = Rc::new(request);
        let lenient = !request.constraint;
        let stream = stream.then(|| ToolCallStream::new(flavor, request.clone(), definitions.clone(), whole));
        Ok(ToolOutput {
            flavor,
            request,
            whole,
            definitions,
            pending: String::new(),
            dsml_prose: crate::deepseekv41::dsml::DsmlProse::new(lenient),
            content: String::new(),
            calls_text: None,
            fallback: false,
            invalid: None,
            unchecked: Vec::new(),
            stream,
            deltas: Vec::new(),
            checked: 0,
            free_text: false,
            free_calls: 0,
            stopped: false,
            lenient: lenient::Lenient::default(),
            finished: None,
        })
    }

    /// Turn streaming on (a new stream) or off, as a caller that sets ToolOutput.stream does.
    pub fn set_stream(&mut self, on: bool) {
        self.stream = on.then(|| self.new_stream());
    }

    fn new_stream(&self) -> ToolCallStream {
        ToolCallStream::new(self.flavor, self.request.clone(), self.definitions.clone(), self.whole)
    }

    fn held(&self, text: &str) -> usize {
        match self.flavor {
            Flavor::Checkpoint => held_suffix(text, &[START, INVOKE_START]),
            Flavor::Qwen4 | Flavor::Glm5Next => held_suffix(text, &[START]),
            Flavor::Hy4 => super::hy4::held(text),
            Flavor::DeepseekV41 => crate::deepseekv41::hold_block_open(text),
        }
    }

    fn first_call(&self, text: &str, start: usize) -> Option<usize> {
        match self.flavor {
            Flavor::Checkpoint => first_start(text, start),
            Flavor::Qwen4 | Flavor::Glm5Next => text[start..].find(START).map(|i| start + i),
            Flavor::Hy4 => text[start..].find(super::hy4::CALLS).map(|i| start + i),
            Flavor::DeepseekV41 => crate::deepseekv41::dsml::block_tag(text, start, text.len(), false).map(|s| s.start),
        }
    }

    /// True inside a call block that the model has not closed yet (the structure of parse_calls).
    pub fn open_call(&self) -> ToolResult<bool> {
        if self.is_lenient() {
            return self.lenient_open_call();
        }
        if self.flavor == Flavor::Hy4 {
            return self.hy4_open_call();
        }
        if self.flavor == Flavor::DeepseekV41 {
            return Ok(self
                .calls_text
                .as_deref()
                .is_some_and(|text| crate::deepseekv41::dsml::block_is_open(text, self.dsml_prose.markers())));
        }
        let Some(text) = &self.calls_text else { return Ok(false) };
        let (mut pos, mut free) = (0, self.flavor == Flavor::Checkpoint);
        loop {
            pos += text[pos..].len() - pystr::lstrip(&text[pos..]).len();
            if pos == text.len() {
                return Ok(false);
            }
            if text[pos..].starts_with(START) {
                if self.flavor == Flavor::Glm5Next {
                    match crate::glm5next::tool_call_end(
                        &text[pos + START.len()..],
                        &self.definitions,
                        &mut WorkBudget::new(),
                        true,
                    )? {
                        Scan::At(rel) => {
                            pos += START.len() + rel + END.len();
                            free = false;
                            continue;
                        }
                        _ => return Ok(true),
                    }
                }
                match call_end(text, pos, &self.definitions, &mut WorkBudget::new())? {
                    Scan::At(end) => {
                        pos = end + END.len();
                        free = false;
                        continue;
                    }
                    _ => return Ok(true),
                }
            }
            if free && text[pos..].starts_with(INVOKE_START) {
                match block_end(text, pos, &self.definitions, &mut WorkBudget::new(), false)? {
                    Scan::At(end) => {
                        pos = end + INVOKE_END.len();
                        continue;
                    }
                    // Off: prose that names the tag; Broken: a malformed call.
                    other => return Ok(other == Scan::Open),
                }
            }
            // Between calls: text that is not a start tag may still be a partial start tag.
            let rest = &text[pos..];
            return Ok(START.starts_with(rest) || (free && INVOKE_START.starts_with(rest)));
        }
    }

    /// Only white space comes before the call that failed.
    pub fn failed_first(&self) -> bool {
        // With a grammar, the text from the first call on stays out of the content.
        let before = if self.is_lenient() { self.lenient.before_failure(&self.content) } else { &self.content };
        pystr::strip(before).is_empty()
    }

    /// The output is in a call (with a grammar: in the calls) whose text did not go out as content. The number changes
    /// when a call closes without a grammar.
    pub fn held_call(&self) -> Option<usize> {
        if self.is_lenient() {
            return self.lenient.held_call();
        }
        self.calls_text.as_ref().map(|_| 0)
    }

    /// Tool-call deltas that are ready to send now (stream mode).
    pub fn take_deltas(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.deltas)
    }

    fn advance(&mut self) -> ToolResult<()> {
        let text = self.calls_text.as_deref().expect("advance runs with calls text");
        // The stream reads the checkpoint form only. Calls in the <invoke> form go out whole when the output ends.
        if self.flavor == Flavor::Checkpoint && text.starts_with(INVOKE_START) {
            return Ok(());
        }
        if let Some(stream) = &mut self.stream {
            let deltas = stream.advance_marked(text, self.dsml_prose.markers())?;
            self.deltas.extend(deltas);
        }
        Ok(())
    }

    /// release: prose at the start of calls_text that opens no call goes back to the content.
    fn release(&mut self, fin: bool) -> ToolResult<String> {
        let mut released = String::new();
        while let Some(text) = self.calls_text.as_deref() {
            if self.flavor != Flavor::Checkpoint || !text.starts_with(INVOKE_START) {
                break;
            }
            let chars = text.chars().count();
            if !fin && RECHECK < chars && chars < 2 * self.checked {
                break;
            }
            self.checked = chars;
            if block_end(text, 0, &self.definitions, &mut WorkBudget::new(), fin)? != Scan::Off {
                break;
            }
            let text = self.calls_text.take().expect("checked above");
            let marker = match self.first_call(&text, 1) {
                Some(marker) => {
                    self.calls_text = Some(text[marker..].to_string());
                    marker
                }
                None => {
                    let keep = self.held(&text);
                    let marker = text.len() - keep;
                    self.calls_text = None;
                    self.pending = text[marker..].to_string();
                    marker
                }
            };
            released.push_str(&text[..marker]);
            self.checked = 0;
        }
        Ok(released)
    }

    /// One piece of model text: the content delta that is ready to send.
    pub fn feed(&mut self, text: &str) -> ToolResult<String> {
        if self.finished.is_some() {
            return Ok(String::new());
        }
        if self.is_lenient() {
            return self.lenient_feed(text);
        }
        if self.flavor == Flavor::DeepseekV41 {
            return self.deepseekv41_feed(text);
        }
        let mut delta = String::new();
        if let Some(calls) = &mut self.calls_text {
            calls.push_str(text);
        } else {
            let combined = format!("{}{}", self.pending, text);
            match self.first_call(&combined, 0) {
                None => {
                    let keep = self.held(&combined);
                    let ready = &combined[..combined.len() - keep];
                    self.content.push_str(ready);
                    let ready = ready.to_string();
                    self.pending = combined[combined.len() - keep..].to_string();
                    return Ok(ready);
                }
                Some(marker) => {
                    delta.push_str(&combined[..marker]);
                    self.calls_text = Some(combined[marker..].to_string());
                    self.pending.clear();
                }
            }
        }
        delta.push_str(&self.release(false)?);
        if self.calls_text.is_some() {
            self.advance()?;
        }
        self.content.push_str(&delta);
        Ok(delta)
    }

    /// Split a decoded V4.1 token before stop filtering. Feed only the returned answer to `feed`.
    /// The filter can delay that answer, but it must not rewrite its bytes.
    pub fn deepseek_token(
        &mut self,
        think: &mut crate::thinking::ThinkSplitter,
        text: &str,
        token: Option<u32>,
        dsml_id: u32,
        finished: bool,
    ) -> (String, String) {
        self.dsml_prose.record(text, token, dsml_id, think.end_id);
        if !think.thinking {
            think.answer.push_str(text);
            return (String::new(), text.to_string());
        }
        self.pending.push_str(text);
        let offered = self.request.tool_choice.as_str() != Some("none");
        let (reasoning, answer) = self.dsml_prose.reasoning(&mut self.pending, offered, finished);
        think.reasoning.push_str(&reasoning);
        if let Some(answer) = answer {
            think.thinking = false;
            think.answer.push_str(&answer);
            (reasoning, answer)
        } else {
            (reasoning, String::new())
        }
    }

    fn deepseekv41_feed(&mut self, text: &str) -> ToolResult<String> {
        if let Some(calls) = &mut self.calls_text {
            calls.push_str(text);
            self.advance()?;
            return Ok(String::new());
        }
        self.pending.push_str(text);
        let (delta, opened) = self.dsml_prose.answer(&mut self.pending, false);
        if opened {
            self.calls_text = Some(std::mem::take(&mut self.pending));
            self.advance()?;
        }
        self.content.push_str(&delta);
        Ok(delta)
    }

    fn deepseekv41_parse_calls(&mut self) -> ToolResult<Vec<Value>> {
        let Some(text) = self.calls_text.as_deref() else {
            let (tail, _) = self.dsml_prose.answer(&mut self.pending, true);
            self.content.push_str(&tail);
            return Ok(Vec::new());
        };
        crate::deepseekv41::dsml::parse_marked_block(
            text,
            &self.definitions,
            &mut WorkBudget::new(),
            Some(&mut self.unchecked),
            self.dsml_prose.markers(),
            crate::deepseekv41::dsml::Ends::All,
            false,
        )
    }

    /// The stop filter can release the end of a call just before final validation. No live delta can go out
    /// then. Let the final parse finish any open call, so a failed parse still returns its unsent text.
    pub fn feed_tail(&mut self, tail: &str) -> ToolResult<()> {
        if self.finished.is_some() {
            return Ok(());
        }
        if let Some(stream) = &mut self.stream {
            stream.stopped = true;
        }
        self.feed(tail)?;
        Ok(())
    }

    /// True when at least one tool-call delta has already been emitted to the stream.
    pub fn streamed_calls_started(&self) -> bool {
        self.stream.as_ref().is_some_and(|s| !s.sent_calls().is_empty())
    }

    /// The prose content before any tool-call block.
    pub fn content_prefix(&self) -> &str {
        &self.content
    }

    /// The message, its tool-call deltas and the finish reason. Output that does not parse as valid calls under the
    /// request's tool policy is the answer text. Err: an error that the original does not catch.
    pub fn finish(&mut self, reason: &str) -> ToolResult<(Value, Vec<Value>, String)> {
        if let Some(done) = self.finished.as_deref() {
            return done.clone().map(|(message, why)| (message, Vec::new(), why));
        }
        let result = self.finish_once(reason);
        if let Some(stream) = &mut self.stream {
            stream.close();
        }
        self.finished = Some(Box::new(match &result {
            Ok((message, _, why)) => Ok((message.clone(), why.clone())),
            Err(error) => Err(error.clone()),
        }));
        result
    }

    fn finish_once(&mut self, reason: &str) -> ToolResult<(Value, Vec<Value>, String)> {
        if self.is_lenient() {
            return self.lenient_finish(reason);
        }
        let text = format!("{}{}{}", self.content, self.calls_text.as_deref().unwrap_or(""), self.pending);
        let result = self.checked_calls().and_then(|calls| self.streamed(calls));
        let (calls, deltas) = match result {
            Ok(done) => done,
            Err(ToolError::Malformed { code, .. }) => {
                self.fallback = true;
                self.invalid = Some(code.to_string());
                // The fallback text already contains any incomplete opener.
                self.pending.clear();
                // Deltas of a call already went out: the reason is "length", so clients do not run a cut call.
                let started = self.streamed_calls_started();
                let mut message = Dict::new();
                message.insert("role".into(), Value::str("assistant"));
                message.insert("content".into(), Value::Str(text));
                return Ok((Value::Dict(message), Vec::new(), if started { "length".into() } else { reason.into() }));
            }
            Err(other) => return Err(other),
        };
        let has_calls = !calls.is_empty();
        Ok((self.message(calls), deltas, if has_calls { "tool_calls".into() } else { reason.into() }))
    }

    /// The assistant message of the content and the calls.
    fn message(&self, calls: Vec<Value>) -> Value {
        let mut message = Dict::new();
        message.insert("role".into(), Value::str("assistant"));
        let content = if !self.content.is_empty() {
            Value::Str(self.content.clone())
        } else if calls.is_empty() {
            Value::str("")
        } else {
            Value::Null
        };
        message.insert("content".into(), content);
        if !calls.is_empty() {
            message.insert("tool_calls".into(), Value::List(calls));
        }
        Value::Dict(message)
    }

    /// The calls with their streamed ids, and the deltas that complete them.
    fn streamed(&mut self, calls: Vec<Value>) -> ToolResult<(Vec<Value>, Vec<Value>)> {
        let mut deltas = self.take_deltas();
        let sent = self.stream.as_ref().map(ToolCallStream::sent_calls).unwrap_or_default();
        if sent.len() > calls.len() {
            return Err(malformed("the streamed calls differ from the output.", "stream_mismatch"));
        }
        let mut result = Vec::with_capacity(calls.len());
        for (index, call) in calls.into_iter().enumerate() {
            let Some(done) = sent.get(index) else {
                let mut item = Dict::new();
                item.insert("index".into(), Value::Int(index as i64));
                if let Value::Dict(fields) = &call {
                    item.extend(fields.iter().map(|(k, v)| (k.clone(), v.clone())));
                }
                deltas.push(tool_calls_delta(item));
                result.push(call);
                continue;
            };
            let function = call.get("function").expect("a call has a function");
            let arguments = function.get("arguments").and_then(Value::as_str).expect("arguments text").to_string();
            let name = function.get("name").and_then(Value::as_str).expect("a name");
            if done.name != name || !arguments.starts_with(&done.sent) {
                return Err(malformed("the streamed calls differ from the output.", "stream_mismatch"));
            }
            let Value::Dict(mut fields) = call else { unreachable!("a call is a dict") };
            fields.insert("id".into(), Value::Str(done.id.clone()));
            result.push(Value::Dict(fields));
            if arguments.len() > done.sent.len() {
                let mut function = Dict::new();
                function.insert("arguments".into(), Value::str(&arguments[done.sent.len()..]));
                let mut item = Dict::new();
                item.insert("index".into(), Value::Int(index as i64));
                item.insert("function".into(), Value::Dict(function));
                deltas.push(tool_calls_delta(item));
            }
        }
        Ok((result, deltas))
    }

    /// ToolOutput.checked_calls: the calls under the request's tool policy, or the failure.
    pub fn checked_calls(&mut self) -> ToolResult<Vec<Value>> {
        if self.is_lenient() {
            return self.lenient_calls(false);
        }
        let calls = match self.parse_calls() {
            Ok(calls) => calls,
            Err(error @ (ToolError::Malformed { .. } | ToolError::Escape(_))) => return Err(error),
            Err(ToolError::Stopped) => unreachable!("only the stream stops"),
            Err(ToolError::Api(_) | ToolError::Value(_) | ToolError::Type(_)) => {
                return Err(malformed("invalid JSON value or parameter schema.", "parameter_json"))
            }
        };
        // A policy fault below counts the calls from the free text.
        self.free_text = self.free_calls > 0;
        self.check_policy(&calls)?;
        Ok(calls)
    }

    /// A parser that reads the reasoning of a turn again. constraint: the request has a grammar, which the reasoning
    /// did not follow. Only the exact form of an advertised call then counts.
    pub fn for_reasoning(mut self, constraint: bool) -> Self {
        self.lenient.for_reasoning(constraint);
        self
    }

    /// The length of the content, also of a part that is held.
    pub fn content_len(&self) -> usize {
        self.content.len()
    }

    /// Where each call stands in the content (byte offsets). Empty for the outputs that keep no order.
    pub fn call_sites(&self) -> &[usize] {
        self.lenient.sites()
    }

    /// The turn holds calls and nothing else from its first call on.
    pub fn only_calls_at_the_end(&self) -> bool {
        self.lenient.only_calls()
    }

    /// A native JSON block already has a name and arguments. Apply the same request policy
    /// as the tag parsers before exposing any call to a streaming client.
    pub fn checked_json_calls(&mut self, calls: Vec<Value>) -> ToolResult<(Vec<Value>, Vec<Value>)> {
        self.check_policy(&calls)?;
        let mut budget = WorkBudget::new();
        for call in &calls {
            let definition = call_name(call)
                .and_then(|name| self.definitions.get(name))
                .ok_or_else(|| malformed("the function is not advertised.", "unknown_function"))?;
            let strict = matches!(definition.get("strict"), Some(Value::Bool(true)));
            let parameters = dict_get(definition, "parameters", &EMPTY_DICT)?;
            let args = call
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .ok_or_else(|| malformed("missing function arguments.", "parameter_json"))?;
            let args = pyjson::loads_with(args, strict_json())
                .map_err(|_| malformed("invalid function arguments.", "parameter_json"))?;
            json_value(&args, false, 0)
                .map_err(|_| malformed("invalid JSON value or parameter schema.", "parameter_json"))?;
            if !matches!(args, Value::Dict(_)) {
                return Err(malformed("function arguments must be a JSON object.", "parameter_json"));
            }
            let matched = match matches(&args, parameters, parameters, &mut budget) {
                Ok(matched) => matched,
                Err(error @ (ToolError::Malformed { .. } | ToolError::Escape(_))) => return Err(error),
                Err(ToolError::Stopped) => unreachable!("only the stream stops"),
                Err(ToolError::Api(_) | ToolError::Value(_) | ToolError::Type(_)) => {
                    return Err(malformed("invalid JSON value or parameter schema.", "parameter_json"))
                }
            };
            if !matched {
                if strict {
                    return Err(malformed("the arguments do not match the advertised schema.", "schema_mismatch"));
                }
                self.unchecked.push("schema_mismatch");
            }
        }
        self.streamed(calls)
    }

    fn check_policy(&self, calls: &[Value]) -> ToolResult<()> {
        if calls.len() > 128 {
            return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
        }
        let choice = &self.request.tool_choice;
        let choice_dict = matches!(choice, Value::Dict(_));
        if !calls.is_empty() && choice.as_str() == Some("none") {
            return Err(malformed("tool_choice none forbids calls.", "tool_choice"));
        }
        if calls.is_empty() && (choice.as_str() == Some("required") || choice_dict) {
            return Err(malformed("the required tool call is missing.", "tool_choice"));
        }
        if choice_dict {
            let wanted = self.request.choice_name();
            if calls.iter().any(|call| call_name(call) != wanted) {
                return Err(malformed("the model did not use the selected function.", "tool_choice"));
            }
        }
        if !self.request.parallel_tool_calls && calls.len() > 1 {
            return Err(malformed("parallel_tool_calls false permits one call only.", "parallel_calls"));
        }
        Ok(())
    }

    fn parse_calls(&mut self) -> ToolResult<Vec<Value>> {
        if self.flavor == Flavor::Hy4 {
            return self.hy4_parse_calls();
        }
        if self.flavor == Flavor::DeepseekV41 {
            return self.deepseekv41_parse_calls();
        }
        let released = self.release(true)?;
        self.content.push_str(&released);
        let Some(text) = self.calls_text.clone() else {
            if self.pending.starts_with("<tool") {
                return Err(malformed("the tool-call start tag is incomplete.", "incomplete_call"));
            }
            let pending = std::mem::take(&mut self.pending);
            self.content.push_str(&pending);
            return Ok(Vec::new());
        };
        let mut calls = Vec::new();
        let mut remaining: &str = &text;
        // Only the auto grammar has free text before its calls; required and named start with <tool_call>.
        if self.flavor == Flavor::Checkpoint {
            self.free_text = remaining.starts_with(INVOKE_START) && self.request.tool_choice.as_str() == Some("auto");
        }
        let mut b = WorkBudget::new();
        while !pystr::strip(remaining).is_empty() {
            remaining = pystr::lstrip(remaining);
            if remaining.starts_with(START) {
                self.free_text = false;
                let end = if self.flavor == Flavor::Glm5Next {
                    let Scan::At(rel) =
                        crate::glm5next::tool_call_end(&remaining[START.len()..], &self.definitions, &mut b, true)?
                    else {
                        return Err(malformed("the tool-call end tag is missing.", "incomplete_call"));
                    };
                    START.len() + rel
                } else {
                    let Scan::At(end) = call_end(remaining, 0, &self.definitions, &mut b)? else {
                        return Err(malformed("the tool-call end tag is missing.", "incomplete_call"));
                    };
                    end
                };
                let block = &remaining[START.len()..end];
                calls.push(match self.flavor {
                    Flavor::Checkpoint | Flavor::Hy4 | Flavor::DeepseekV41 => parse_function(
                        block,
                        &self.definitions,
                        &mut b,
                        Some(&mut self.unchecked),
                        &CHECKPOINT,
                        self.whole,
                    )?,
                    Flavor::Qwen4 => super::qwen4::parse_qwen4_function(
                        block,
                        &self.definitions,
                        &mut b,
                        Some(&mut self.unchecked),
                        self.whole,
                    )?,
                    Flavor::Glm5Next => crate::glm5next::parse_glm5next_function(
                        block,
                        &self.definitions,
                        &mut b,
                        Some(&mut self.unchecked),
                        self.whole,
                    )?,
                });
                remaining = &remaining[end + END.len()..];
            } else if self.flavor == Flavor::Checkpoint && remaining.starts_with(INVOKE_START) {
                let end = match block_end(remaining, 0, &self.definitions, &mut b, true)? {
                    Scan::At(end) => end + INVOKE_END.len(),
                    Scan::Broken => return Err(malformed("the invoke block is malformed or cut.", "parameter_tag")),
                    _ => return Err(malformed("unexpected suffix after a tool call.", "unexpected_text")),
                };
                let block = &remaining[..end];
                calls.push(parse_function(
                    block,
                    &self.definitions,
                    &mut b,
                    Some(&mut self.unchecked),
                    &INVOKE,
                    self.whole,
                )?);
                self.free_calls += usize::from(self.free_text);
                remaining = &remaining[end..];
            } else {
                return Err(malformed("unexpected suffix after a tool call.", "unexpected_text"));
            }
            if calls.len() > 128 {
                return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
            }
        }
        Ok(calls)
    }
}

fn call_name(call: &Value) -> Option<&str> {
    call.get("function").and_then(|f| f.get("name")).and_then(Value::as_str)
}

/// dict(tool_calls=[item]).
pub fn tool_calls_delta(item: Dict) -> Value {
    let mut delta = Dict::new();
    delta.insert("tool_calls".into(), Value::List(vec![Value::Dict(item)]));
    Value::Dict(delta)
}

/// The frame module's names that the output also uses.
pub use frame::FUNCTION_CLOSE;

#[cfg(test)]
mod tests {
    use super::super::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};
    use super::*;

    /// The arguments of one strict call `f(id=TEXT)` with these parameters.
    fn arguments(flavor: Flavor, parameters: &str, text: &str) -> String {
        let tool = format!(
            r#"{{"type":"function","function":{{"name":"f","strict":true,"parameters":{parameters}}}}}"#
        );
        let request = ToolRequest {
            tools: vec![pyjson::loads(&tool).expect("a tool")],
            tool_choice: Value::str("required"),
            parallel_tool_calls: true,
            constraint: true,
        };
        let call = if flavor == Flavor::Hy4 {
            format!("{CALLS}{CALL}f{ARG_KEY}id{ARG_KEY_END}{ARG_VALUE}{text}{ARG_VALUE_END}{CALL_END}{CALLS_END}")
        } else {
            format!("<tool_call>\n<function=f>\n<parameter=id>\n{text}\n</parameter>\n</function>\n</tool_call>")
        };
        let mut out = ToolOutput::new(flavor, request, false, false).expect("an output");
        out.feed(&call).expect("text");
        let (message, _, reason) = out.finish("stop").expect("a message");
        assert_eq!(reason, "tool_calls", "{flavor:?} {parameters}: {:?}", out.invalid);
        let calls = message.get("tool_calls").and_then(Value::as_list).expect("calls");
        let arguments = calls[0].get("function").and_then(|f| f.get("arguments")).and_then(Value::as_str);
        pyjson::dumps(&pyjson::loads(arguments.expect("arguments")).expect("JSON arguments"))
    }

    const FLAVORS: [Flavor; 3] = [Flavor::Checkpoint, Flavor::Qwen4, Flavor::Hy4];

    /// The call grammar writes these parameters as raw text, so digits stay text.
    #[test]
    fn text_parameters_of_a_strict_union_or_wrapper_stay_text() {
        let defs = r##""$defs":{"Id":{"type":"string","maxLength":4},"Get":{"type":"object","properties":{"id":{"$ref":"#/$defs/Id"}},"required":["id"]}}"##;
        for parameters in [
            r##"{"anyOf":[{"$ref":"#/$defs/Get"},{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}],"##,
            r##"{"oneOf":[{"$ref":"#/$defs/Get"}],"##,
            r##"{"allOf":[{"$ref":"#/$defs/Get"},{"type":"object","properties":{"n":{"type":"integer"}}}],"##,
            r##"{"type":"object","properties":{"id":{"allOf":[{"$ref":"#/$defs/Id"}],"description":"d"}},"required":["id"],"##,
            r##"{"type":"object","properties":{"id":{"oneOf":[{"type":"string","enum":["123"]},{"type":"string","enum":["a"]}]}},"##,
        ] {
            for flavor in FLAVORS {
                assert_eq!(arguments(flavor, &format!("{parameters}{defs}}}"), "123"), r#"{"id": "123"}"#, "{flavor:?} {parameters}");
            }
        }
    }

    #[test]
    fn false_property_branch_in_strict_root_union_keeps_raw_string() {
        for parameters in [
            r#"{"anyOf":[{"type":"object","properties":{"id":{"type":"string"},"other":false},"required":["id"]},
                {"type":"object","properties":{"other":{"type":"string"},"id":false},"required":["other"]}]}"#,
            r##"{"$defs":{"Never":false},"anyOf":[
                {"type":"object","properties":{"id":{"type":"string"},"other":false},"required":["id"]},
                {"type":"object","properties":{"other":{"type":"string"},"id":{"$ref":"#/$defs/Never"}},"required":["other"]}
            ]}"##,
        ] {
            for flavor in FLAVORS {
                assert_eq!(arguments(flavor, parameters, "123"), r#"{"id": "123"}"#, "{flavor:?} {parameters}");
            }
        }
    }

    #[test]
    fn unsatisfiable_combinator_property_branch_keeps_raw_string() {
        for dead in [
            r#"{"allOf":[false]}"#,
            r#"{"allOf":[{"type":"integer"},false]}"#,
            r#"{"oneOf":[false]}"#,
            r##"{"anyOf":[false,{"$ref":"#/$defs/Never"}]}"##,
        ] {
            let parameters = format!(
                r##"{{"$defs":{{"Never":false}},"anyOf":[
                    {{"type":"object","properties":{{"id":{{"type":"string"}},"other":false}},"required":["id"]}},
                    {{"type":"object","properties":{{"other":{{"type":"string"}},"id":{dead}}},"required":["other"]}}
                ]}}"##
            );
            for flavor in FLAVORS {
                assert_eq!(arguments(flavor, &parameters, "123"), r#"{"id": "123"}"#, "{flavor:?} {dead}");
            }
        }
    }

    #[test]
    fn json_parameters_of_a_strict_union_stay_json() {
        let parameters = r#"{"anyOf":[{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]},
            {"type":"object","properties":{"id":{"type":"boolean"}},"required":["id"]}]}"#;
        for flavor in FLAVORS {
            assert_eq!(arguments(flavor, parameters, "123"), r#"{"id": 123}"#, "{flavor:?}");
        }
    }

    /// The grammar writes JSON for a string that can also be null and for a literal with no type.
    #[test]
    fn json_strings_of_a_strict_call_lose_their_quotes() {
        for (schema, text, expected) in [
            (r#"{"type":["string","null"]}"#, r#""a""#, r#"{"id": "a"}"#),
            (r#"{"type":["string","null"]}"#, "null", r#"{"id": null}"#),
            (r#"{"anyOf":[{"type":"string"},{"type":"null"}]}"#, r#""12""#, r#"{"id": "12"}"#),
            (r#"{"type":["integer","null"]}"#, "null", r#"{"id": null}"#),
            (r#"{"const":"add"}"#, r#""add""#, r#"{"id": "add"}"#),
            (r#"{"enum":["add","list"]}"#, r#""list""#, r#"{"id": "list"}"#),
            (r#"{"type":"string","enum":["1","2"]}"#, "1", r#"{"id": "1"}"#),
        ] {
            let parameters = format!(r#"{{"type":"object","properties":{{"id":{schema}}},"required":["id"]}}"#);
            for flavor in FLAVORS {
                assert_eq!(arguments(flavor, &parameters, text), expected, "{flavor:?} {schema}");
            }
        }
    }

    #[test]
    fn a_function_name_has_1_to_128_letters_digits_underscores_periods_or_hyphens() {
        for name in ["a", "mcp.server-1__read_file", &"a".repeat(128)] {
            assert!(pass_name(name), "{name}");
        }
        for name in ["", "a b", "a/b", "é", "a\n", &"a".repeat(129)] {
            assert!(!pass_name(name), "{name:?}");
        }
    }
}
