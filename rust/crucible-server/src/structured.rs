//! server/structured.py: structured output (response_format, strict tools and enforced tool_choice). The server only
//! checks the request and builds the engine's constraint object; the engine compiles and enforces the grammar.
//!
//! The tool-call grammar is written here: its bytes must equal what tool_output parses (`<tool_call>\n<function=NAME>\n`,
//! then `<parameter=KEY>\nVALUE\n</parameter>\n` for each argument in schema order, then `</function>\n</tool_call>`).
//! A string parameter is raw text; every other type is JSON.
pub mod deepseekv41;
pub mod format_grammar;
pub mod grammar_limits;
pub mod hy4;
pub mod implicit;
pub mod nemochonk;
pub mod pattern_grammar;
pub mod retry;
pub mod schema_exact;
mod schema_path;
mod canonicalize;
mod triggered_suffix;

#[cfg(test)]
mod properties;

use crate::dict;
use crate::error::ApiError;
use crate::request::Request;
use crucible_chat::exact_cache::{value_bytes, ExactCache};
use crucible_chat::pyjson;
use crucible_chat::tools::schema::{
    check_schema, is_schema_limit, resolve, types, TypeSet, WorkBudget, MAX_GRAMMAR_SCHEMA_NODES,
    MAX_GRAMMAR_SCHEMA_WORK,
};
use crucible_chat::tools::ToolError;
use crucible_chat::{Dict, Value};
pub(crate) use canonicalize::canonicalize;
use format_grammar::{grammar_schema, raw_format_regex, raw_length_regex, raw_pattern_regex};
use grammar_limits::GrammarBudget;
use schema_exact::check_exact;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The longest run of JSON whitespace inside a tool call value.
pub const MAX_WHITESPACE: i64 = 16;
/// The keywords of a raw text parameter that become a regex.
const RAW_TEXT_KEYWORDS: [&str; 4] = ["pattern", "format", "minLength", "maxLength"];
/// Root keywords of a strict tool's parameters that the call grammar does not encode (review H2).
pub const TOOL_ROOT_REFUSED: [&str; 2] = ["const", "enum"];
/// The chat field of an answer format.
pub const FORMAT_FIELD: &str = "response_format";
/// json_schema strict: the server enforces the schema at every value of strict.
pub const STRICT_DEFAULT: bool = true;

/// A Python exception other than ApiError (TypeError, ValueError) that the original lets reach the handler's last
/// resort: the client gets the handler's 500. The server log line of the original names the exception; this one is a
/// client error line (see the report of the port).
pub fn crash(_kind: &str, _message: &str) -> ApiError {
    ApiError::status("The server could not process the request.", 500)
}

/// structured.refuse: a 400 constraint_keyword that names the keyword.
fn refuse(keyword: &str, field: &str) -> ApiError {
    ApiError::param(format!("Structured output does not support the JSON schema keyword {keyword}."), field)
        .with_code("constraint_keyword")
}

/// structured.compact: compact JSON text without NaN.
pub fn compact(value: &Value) -> Result<String, ApiError> {
    pyjson::dumps_compact(value).map_err(|e| crash("ValueError", &e.to_string()))
}

/// The text of a ToolError as str(exc) gives it.
fn error_text(error: &ToolError) -> String {
    match error {
        ToolError::Value(m) | ToolError::Type(m) | ToolError::Api(m) | ToolError::Escape(m) => m.clone(),
        other => other.to_string(),
    }
}

/// \`except SchemaLimitError as exc: raise ApiError(str(exc), field, code="constraint_limit")\`; any other exception of
/// the schema code goes on to the handler (a crash).
pub(crate) fn limit_only(field: &str) -> impl Fn(ToolError) -> ApiError + '_ {
    move |error| {
        if is_schema_limit(&error) {
            ApiError::param(error_text(&error), field).with_code("constraint_limit")
        } else {
            crash("ValueError", &error_text(&error))
        }
    }
}

/// The checked schemas of json_schema answers.
static SCHEMAS: ExactCache<Value> = ExactCache::new();

/// A JSON answer or a terminal choice after free text.
#[derive(Clone, Debug)]
pub enum Answer {
    JsonObject,
    JsonSchema(Value),
    TriggeredSuffix(Value),
}

/// structured.response_format: the constraint of a response_format field: None for text. field: the place that the
/// client's error names.
pub fn response_format(value: Option<&Value>, kind: &str, field: &str) -> Result<Option<Answer>, ApiError> {
    let value = match value {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let format_type = value.get("type").and_then(Value::as_str);
    let Some(d) = value
        .as_dict()
        .filter(|_| matches!(format_type, Some("text" | "json_object" | "json_schema" | "triggered_suffix")))
    else {
        return Err(ApiError::param(
            format!("{field} type must be text, json_object, json_schema, or triggered_suffix."),
            field,
        ));
    };
    if kind != "chat" {
        return Err(ApiError::param(format!("{field} is supported by chat completions only."), field));
    }
    let only_type = d.len() == 1;
    match format_type {
        Some("text") => {
            if !only_type {
                return Err(ApiError::param(format!("{field} text takes no other field."), field));
            }
            Ok(None)
        }
        Some("json_object") => {
            if !only_type {
                return Err(ApiError::param(format!("{field} json_object takes no other field."), field));
            }
            Ok(Some(Answer::JsonObject))
        }
        Some("triggered_suffix") => Ok(Some(Answer::TriggeredSuffix(triggered_suffix::format(d, field)?))),
        _ => match d.get("json_schema") {
            Some(json_schema @ Value::Dict(spec)) if d.len() == 2 => {
                // An agent can send one schema with other tools or another tool choice in each request. field names
                // the place of an error only, and an error is not kept.
                let input = [std::slice::from_ref(json_schema)];
                let schema = SCHEMAS.get_or_compute("", &input, value_bytes, || answer_schema(spec, field))?;
                Ok(Some(Answer::JsonSchema(Arc::unwrap_or_clone(schema))))
            }
            _ => Err(ApiError::param(format!("{field} json_schema needs a json_schema object."), field)),
        },
    }
}

/// structured.grammar_work_budget: the WorkBudget of the schemas that reach the grammar compiler.
pub fn grammar_work_budget() -> WorkBudget {
    WorkBudget::with_limits(
        MAX_GRAMMAR_SCHEMA_NODES,
        MAX_GRAMMAR_SCHEMA_WORK,
        "MAX_GRAMMAR_SCHEMA_NODES",
        "MAX_GRAMMAR_SCHEMA_WORK",
    )
}

/// structured.answer_schema: the schema of a json_schema answer (name, description, schema, strict), after the checks
/// of every schema.
pub fn answer_schema(spec: &Dict, field: &str) -> Result<Value, ApiError> {
    if spec.keys().any(|k| !["name", "description", "schema", "strict"].contains(&k.as_str())) {
        return Err(ApiError::param(
            format!("{field} json_schema supports name, description, schema, and strict only."),
            field,
        ));
    }
    if spec.get("name").is_some_and(|v| !matches!(v, Value::Str(_))) {
        return Err(ApiError::param(format!("{field} json_schema name must be text."), field));
    }
    if spec.get("description").is_some_and(|v| !matches!(v, Value::Str(_))) {
        return Err(ApiError::param(format!("{field} json_schema description must be text."), field));
    }
    if spec.get("strict").is_some_and(|v| !matches!(v, Value::Bool(_) | Value::Null)) {
        return Err(ApiError::param(format!("{field} json_schema strict must be true or false."), field));
    }
    let empty = Value::Dict(Dict::new());
    let schema = spec.get("schema").unwrap_or(&empty);
    if !matches!(schema, Value::Dict(_)) {
        return Err(ApiError::param(format!("{field} json_schema schema must be a JSON object."), field));
    }
    let mut budget = grammar_work_budget();
    let checked = budget.inspect(schema).and_then(|()| check_schema(schema, schema, 0, &mut budget));
    if let Err(error) = checked {
        if is_schema_limit(&error) {
            return Err(ApiError::param(error_text(&error), field).with_code("constraint_limit"));
        }
        return Err(ApiError::param(
            "The JSON schema is invalid or exceeds its size, depth, reference, or work limit.",
            field,
        ));
    }
    let schema = canonicalize(schema, field)?;
    GrammarBudget::new().check(&schema, field)?;
    check_exact(&schema, field, false)?;
    Ok(schema.into_owned())
}

/// structured.raw_string: true when the parser keeps this parameter as raw text.
pub(crate) fn raw_string(schema: &Value, root: &Value, budget: &mut WorkBudget) -> Result<bool, ToolError> {
    Ok(types(schema, root, 0, budget)? == TypeSet::STRING)
}

/// structured.const: a const_string format.
pub fn const_string(value: &str) -> Value {
    Value::Dict(dict! {"type" => "const_string", "value" => value})
}

// engine/runtime/constraint_helper.h: kMaxSpecBytes applies to compact UTF-8, including tag syntax.
pub(crate) const MAX_SPEC_BYTES: usize = 1 << 20;
/// Exact compact JSON wrapper bytes of `{"type":"const_string","value":...}`.
const CONST_STRING_OVERHEAD_BYTES: usize = 32;
/// Exact compact JSON wrapper bytes of `{"type":"regex","pattern":...}`.
const REGEX_OVERHEAD_BYTES: usize = 27;
/// Exact compact JSON wrapper bytes of `{"type":"or","elements":[]}`.
const OR_OVERHEAD_BYTES: usize = 27;

fn spec_limit(field: &str) -> ApiError {
    grammar_limits::over("kMaxSpecBytes", MAX_SPEC_BYTES, field, "bytes of compact grammar JSON")
}

fn const_string_bytes(value: &str) -> usize {
    CONST_STRING_OVERHEAD_BYTES + pyjson::string_len(value)
}

fn regex_bytes(pattern: &str) -> usize {
    REGEX_OVERHEAD_BYTES + pyjson::string_len(pattern)
}

/// The bytes of compact(value).
pub(crate) fn compact_bytes(value: &Value) -> Result<usize, ApiError> {
    pyjson::compact_len(value).map_err(|e| crash("ValueError", &e.to_string()))
}

fn compact_spec(value: &Value, field: &str) -> Result<String, ApiError> {
    match pyjson::dumps_with_limit(value, &pyjson::DumpOptions::compact(), MAX_SPEC_BYTES, usize::MAX) {
        // The writer stops at the limit. A number after it that JSON cannot hold is the first fault.
        Err(error) if error.is_output_too_large() => compact_bytes(value).and_then(|_| Err(spec_limit(field))),
        text => text.map_err(|e| crash("ValueError", &e.to_string())),
    }
}

// Count standalone parameter schemas separately from the source document. Each one carries its
// own reachable definitions. Check formats before grammar_schema rewrites them as engine regexes.
#[derive(Clone, Default)]
pub(crate) struct TagBudget {
    pub(crate) grammar: GrammarBudget,
    bytes: usize,
    raw_bytes: usize,
    raw_work: i64,
    pub(crate) repeat: bool,
}

impl TagBudget {
    pub(crate) fn new(repeat: bool, grammar: GrammarBudget) -> Self {
        Self { grammar, bytes: 0, raw_bytes: 0, raw_work: 0, repeat }
    }

    fn copies(&self) -> usize {
        if self.repeat { 2 } else { 1 }
    }

    fn reserve_bytes(&mut self, bytes: usize, field: &str) -> Result<(), ApiError> {
        let add = bytes.saturating_mul(self.copies());
        self.raw_bytes = self.raw_bytes.saturating_add(add);
        if self.raw_bytes > MAX_SPEC_BYTES {
            return Err(spec_limit(field));
        }
        Ok(())
    }

    fn charge_raw_work(&mut self, steps: i64, field: &str) -> Result<(), ApiError> {
        self.raw_work = self.raw_work.saturating_add(steps);
        if self.raw_work > MAX_GRAMMAR_SCHEMA_WORK {
            return Err(grammar_limits::over(
                "MAX_GRAMMAR_SCHEMA_WORK",
                MAX_GRAMMAR_SCHEMA_WORK,
                field,
                "raw-text schema expansion steps",
            ));
        }
        Ok(())
    }

    fn charge(&mut self, item: &Value) -> Result<(), ApiError> {
        self.bytes = self.bytes.saturating_add(compact_bytes(item)?.saturating_mul(self.copies()));
        if self.bytes > MAX_SPEC_BYTES {
            return Err(spec_limit("tools"));
        }
        Ok(())
    }
}

/// The call-tag wire form of a checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallForm {
    Qwen,
    Hy4,
    DeepSeekV41,
    NemoChonk,
}

/// The structural shape selected by tool_choice (excluding "none", which builds no call grammar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChoiceKind {
    Auto,
    Required,
    Named,
}

/// Exact compact UTF-8 byte accounting for the final structural_tag envelope in [constraint].
#[derive(Clone, Debug)]
pub(crate) struct SpecBudget {
    form: CallForm,
    choice: ChoiceKind,
    parallel: bool,
    answer_bytes: Option<usize>,
    tag_count: usize,
    tag_bytes: usize,
    strict_count: usize,
    strict_bodies_bytes: usize,
    loose_count: usize,
    loose_names_bytes: usize,
}

fn slot_bytes(template: &Value, slots: usize, inner: usize) -> Result<usize, ApiError> {
    Ok(compact_bytes(template)? - 4 * slots + inner)
}

fn list_bytes(template: &Value, count: usize, items: usize) -> Result<usize, ApiError> {
    Ok(compact_bytes(template)? + items + count.saturating_sub(1))
}

fn one_of_bytes(count: usize, items: usize) -> Result<usize, ApiError> {
    if count <= 1 {
        return Ok(items);
    }
    list_bytes(&Value::Dict(dict! {"type" => "or", "elements" => Vec::<Value>::new()}), count, items)
}

fn pair_bytes(kind: &str, a: usize, b: usize) -> Result<usize, ApiError> {
    slot_bytes(&Value::Dict(dict! {"type" => kind, "elements" => vec![Value::Null, Value::Null]}), 2, a + b)
}

fn nemo_tool_calls_token() -> Value {
    Value::Dict(dict! {"type" => "token", "token" => i64::from(crucible_chat::nemochonk::TOOL_CALLS)})
}

fn nemo_body_bytes(call_tag: &Value) -> Result<usize, ApiError> {
    let prefix = compact_bytes(&nemo_tool_calls_token())? + 1;
    Ok(compact_bytes(call_tag)?.saturating_sub(prefix))
}

pub(crate) fn call_format_for(
    form: CallForm,
    tool: &Value,
    strict: bool,
    tags: &mut TagBudget,
) -> Result<Value, ApiError> {
    match form {
        CallForm::Qwen => call_format_with(tool, strict, tags),
        CallForm::Hy4 => hy4::call_format_with(tool, strict, tags),
        CallForm::DeepSeekV41 => deepseekv41::call_format_with(tool, strict, tags),
        CallForm::NemoChonk => nemochonk::call_format(tool, strict),
    }
}

pub(crate) fn answer_format_bytes(answer: &Answer) -> Result<usize, ApiError> {
    compact_bytes(&answer_format(answer))
}

impl SpecBudget {
    pub(crate) fn new(form: CallForm, choice: ChoiceKind, parallel: bool, answer_bytes: Option<usize>) -> Self {
        Self {
            form,
            choice,
            parallel,
            answer_bytes,
            tag_count: 0,
            tag_bytes: 0,
            strict_count: 0,
            strict_bodies_bytes: 0,
            loose_count: 0,
            loose_names_bytes: 0,
        }
    }

    pub(crate) fn add_loose(&mut self, tool: &Value) -> Result<(), ApiError> {
        if self.form == CallForm::NemoChonk {
            self.loose_count += 1;
            self.loose_names_bytes += compact_bytes(&const_string(function_name(tool)))?;
            return Ok(());
        }
        let mut unused = TagBudget::default();
        self.tag_count += 1;
        self.tag_bytes += compact_bytes(&call_format_for(self.form, tool, false, &mut unused)?)?;
        Ok(())
    }

    pub(crate) fn add_strict(&mut self, call_tag: &Value) -> Result<(), ApiError> {
        if self.form == CallForm::NemoChonk {
            self.strict_count += 1;
            self.strict_bodies_bytes += nemo_body_bytes(call_tag)?;
            return Ok(());
        }
        self.tag_count += 1;
        self.tag_bytes += compact_bytes(call_tag)?;
        Ok(())
    }

    pub(crate) fn promote_to_strict(&mut self, tool: &Value, call_tag: &Value) -> Result<(), ApiError> {
        if self.form == CallForm::NemoChonk {
            let name_bytes = compact_bytes(&const_string(function_name(tool)))?;
            self.loose_count = self.loose_count.saturating_sub(1);
            self.loose_names_bytes = self.loose_names_bytes.saturating_sub(name_bytes);
            self.strict_count += 1;
            self.strict_bodies_bytes += nemo_body_bytes(call_tag)?;
            return Ok(());
        }
        let mut unused = TagBudget::default();
        let old = compact_bytes(&call_format_for(self.form, tool, false, &mut unused)?)?;
        let new = compact_bytes(call_tag)?;
        self.tag_bytes = self.tag_bytes.saturating_sub(old) + new;
        Ok(())
    }

    pub(crate) fn strict_floor_exceeds_limit(&self) -> bool {
        if self.answer_bytes.is_some_and(|bytes| bytes > MAX_SPEC_BYTES) {
            return true;
        }
        if self.form == CallForm::NemoChonk {
            let copies = if self.choice != ChoiceKind::Named && self.parallel { 2 } else { 1 };
            return self.strict_bodies_bytes.saturating_mul(copies) > MAX_SPEC_BYTES;
        }
        false
    }

    pub(crate) fn fits(&self) -> Result<bool, ApiError> {
        Ok(self.spec_bytes()? <= MAX_SPEC_BYTES)
    }

    pub(crate) fn spec_bytes(&self) -> Result<usize, ApiError> {
        let format_bytes = match self.form {
            CallForm::Qwen => self.qwen_format_bytes()?,
            CallForm::Hy4 => self.block_format_bytes(
                "",
                crucible_chat::tools::hy4::CALLS,
                crucible_chat::tools::hy4::CALLS,
                crucible_chat::tools::hy4::CALLS_END,
            )?,
            CallForm::DeepSeekV41 => {
                let open = format!("{}\n", crucible_chat::deepseekv41::CALLS_OPEN);
                let close = format!("\n{}", crucible_chat::deepseekv41::CALLS_CLOSE);
                self.block_format_bytes("\n", crucible_chat::deepseekv41::CALLS_OPEN, &open, &close)?
            }
            CallForm::NemoChonk => self.nemo_format_bytes()?,
        };
        let Some(format_bytes) = format_bytes else {
            return Ok(0);
        };
        slot_bytes(&Value::Dict(dict! {"type" => "structural_tag", "format" => Value::Null}), 1, format_bytes)
    }

    fn qwen_format_bytes(&self) -> Result<Option<usize>, ApiError> {
        if self.tag_count == 0 {
            return Ok(None);
        }
        let one = one_of_bytes(self.tag_count, self.tag_bytes)?;
        let star = |inner| slot_bytes(&star_after_newline(Value::Null), 1, inner);
        let format = match self.choice {
            ChoiceKind::Named => self.tag_bytes,
            ChoiceKind::Required if self.parallel => pair_bytes("sequence", one, star(one)?)?,
            ChoiceKind::Required => one,
            ChoiceKind::Auto => {
                let first_tpl = Value::Dict(dict! {
                    "type" => "triggered_tags", "triggers" => vec![Value::str("<tool_call>")],
                    "tags" => Vec::<Value>::new(), "at_least_one" => self.answer_bytes.is_some(),
                    "stop_after_first" => true,
                });
                let first = list_bytes(&first_tpl, self.tag_count, self.tag_bytes)?;
                let calls = if self.parallel { pair_bytes("sequence", first, star(one)?)? } else { first };
                match self.answer_bytes {
                    Some(answer) => pair_bytes("or", answer, calls)?,
                    None => calls,
                }
            }
        };
        Ok(Some(format))
    }

    fn block_format_bytes(
        &self,
        separator: &str,
        trigger: &str,
        open: &str,
        close: &str,
    ) -> Result<Option<usize>, ApiError> {
        if self.tag_count == 0 {
            return Ok(None);
        }
        let calls_tpl = Value::Dict(dict! {
            "type" => "tags_with_separator", "tags" => Vec::<Value>::new(), "separator" => separator,
            "at_least_one" => true, "stop_after_first" => self.choice == ChoiceKind::Named || !self.parallel,
        });
        let calls = list_bytes(&calls_tpl, self.tag_count, self.tag_bytes)?;
        let format = if self.choice == ChoiceKind::Auto {
            let block_tpl = Value::Dict(dict! {"type" => "tag", "begin" => open, "content" => Value::Null, "end" => close});
            let block = slot_bytes(&block_tpl, 1, calls)?;
            let trig_tpl = Value::Dict(dict! {
                "type" => "triggered_tags", "triggers" => vec![Value::str(trigger)],
                "tags" => vec![Value::Null], "at_least_one" => self.answer_bytes.is_some(),
                "stop_after_first" => true,
            });
            let trig = slot_bytes(&trig_tpl, 1, block)?;
            match self.answer_bytes {
                Some(answer) => pair_bytes("or", answer, trig)?,
                None => trig,
            }
        } else {
            let seq_tpl = Value::Dict(dict! {
                "type" => "sequence", "elements" => vec![const_string(open), Value::Null, const_string(close)],
            });
            slot_bytes(&seq_tpl, 1, calls)?
        };
        Ok(Some(format))
    }

    fn nemo_format_bytes(&self) -> Result<Option<usize>, ApiError> {
        let total_bodies = self.strict_count + usize::from(self.loose_count > 0);
        if total_bodies == 0 {
            return Ok(None);
        }
        let tok_args = Value::Dict(dict! {"type" => "token", "token" => i64::from(crucible_chat::nemochonk::ARGS)});
        let loose_body = if self.loose_count == 0 {
            0
        } else {
            let names = one_of_bytes(self.loose_count, self.loose_names_bytes)?;
            let any_obj = Value::Dict(dict! {
                "type" => "json_schema", "json_schema" => dict! {"type" => "object"},
                "max_whitespace_cnt" => MAX_WHITESPACE,
            });
            let body_tpl = Value::Dict(dict! {"type" => "sequence", "elements" => vec![Value::Null, tok_args, any_obj]});
            slot_bytes(&body_tpl, 1, names)?
        };
        let one_body = one_of_bytes(total_bodies, self.strict_bodies_bytes + loose_body)?;
        let one_call_tpl =
            Value::Dict(dict! {"type" => "sequence", "elements" => vec![nemo_tool_calls_token(), Value::Null]});
        let one_call = slot_bytes(&one_call_tpl, 1, one_body)?;
        let allow_more = self.choice != ChoiceKind::Named && self.parallel;
        let star_call = slot_bytes(&Value::Dict(dict! {"type" => "star", "content" => Value::Null}), 1, one_call)?;
        let calls_seq = if allow_more { pair_bytes("sequence", one_call, star_call)? } else { one_call };
        let format = match (self.choice, self.answer_bytes) {
            (ChoiceKind::Auto, Some(answer)) => pair_bytes("or", answer, calls_seq)?,
            (ChoiceKind::Auto, None) => {
                let after = if allow_more { pair_bytes("sequence", one_body, star_call)? } else { one_body };
                let dispatch_tpl = Value::Dict(dict! {
                    "type" => "token_dispatch",
                    "rules" => vec![Value::List(vec![
                        Value::Int(i64::from(crucible_chat::nemochonk::TOOL_CALLS)),
                        Value::Null,
                    ])],
                    "loop" => false,
                    "exclude_tokens" => vec![Value::Int(i64::from(crucible_chat::nemochonk::ARGS))],
                });
                slot_bytes(&dispatch_tpl, 1, after)?
            }
            _ => calls_seq,
        };
        Ok(Some(format))
    }
}

// Strict tools permit definitions only at the root. Retain the enclosing entry for a pointer
// into a definition, and follow its schema children, never $ref-shaped literals or annotations.
fn parameter_schema<'a>(schema: &'a Value, root: &Value) -> Cow<'a, Value> {
    const MAPS: [&str; 2] = ["$defs", "definitions"];
    let mut selected = MAPS.map(|_| std::collections::BTreeMap::new());
    let mut pending = vec![schema];
    while let Some(node) = pending.pop() {
        let Some(d) = node.as_dict() else { continue };
        if let Some(Value::Dict(properties)) = d.get("properties") {
            pending.extend(properties.values());
        }
        for key in ["anyOf", "prefixItems"] {
            if let Some(Value::List(children)) = d.get(key) {
                pending.extend(children);
            }
        }
        pending.extend([d.get("items"), d.get("additionalProperties")].into_iter().flatten());
        let Some(reference) = d.get("$ref").and_then(Value::as_str).filter(|r| r.starts_with("#/")) else { continue };
        let path: Vec<String> = schema_path::ref_tokens(reference).collect();
        let [map, name, ..] = path.as_slice() else { continue };
        let Some(i) = MAPS.iter().position(|key| key == map) else { continue };
        let Some(defs) = root.get(map).and_then(Value::as_dict) else { continue };
        if let Some((index, key, target)) = defs.get_full(name) {
            // The original index preserves document order and bounds cycles and shared branches.
            if selected[i].insert(index, (key, target)).is_none() {
                pending.push(target);
            }
        }
    }
    if selected.iter().all(|defs| defs.is_empty()) {
        return Cow::Borrowed(schema);
    }
    let mut sub = schema.as_dict().cloned().unwrap_or_default();
    for (key, defs) in MAPS.into_iter().zip(selected) {
        if !defs.is_empty() {
            let entries = defs.into_values().map(|(name, value)| (name.clone(), value.clone())).collect();
            sub.insert(key.into(), Value::Dict(entries));
        }
    }
    Cow::Owned(Value::Dict(sub))
}

/// structured.parameter_value: the grammar of one parameter value; None for raw text. end_tag: the tag that ends a raw
/// string value in the call form.
pub fn parameter_value(
    schema: &Value,
    root: &Value,
    field: &str,
    budget: &mut WorkBudget,
    end_tag: &str,
) -> Result<Option<Value>, ApiError> {
    parameter_value_with(schema, root, field, budget, end_tag, &mut TagBudget::default(), false)
}

struct RawTextCtx<'a> {
    root: &'a Value,
    field: &'a str,
    end_tag: &'a str,
    budget: &'a mut WorkBudget,
    tags: &'a mut TagBudget,
    expanded_branches: usize,
}

fn invalid_string_enum_error(field: &str) -> ApiError {
    ApiError::param("A string tool parameter enum must hold text without a parameter end tag.", field)
        .with_code("constraint_keyword")
}

fn raw_string_choices(
    choices: &[Value],
    field: &str,
    end_tag: &str,
    tags: &mut TagBudget,
) -> Result<Option<Value>, ApiError> {
    if choices.is_empty() {
        return Err(
            ApiError::param("A string tool parameter enum must be nonempty.", field)
                .with_code("constraint_impossible"),
        );
    }
    if choices.len() == 1 {
        tags.charge_raw_work(1, field)?;
        return match &choices[0] {
            Value::Str(text) if !text.contains(end_tag) => {
                tags.reserve_bytes(const_string_bytes(text), field)?;
                Ok(Some(const_string(text)))
            }
            // The call form cannot hold the value; the other values can still match (not constraint_impossible).
            _ => Err(invalid_string_enum_error(field)),
        };
    }
    tags.reserve_bytes(OR_OVERHEAD_BYTES, field)?;
    let mut seen: HashSet<&str> = HashSet::with_capacity(choices.len());
    let mut elements: Vec<Value> = Vec::new();
    for item in choices {
        tags.charge_raw_work(1, field)?;
        let Value::Str(text) = item else {
            return Err(invalid_string_enum_error(field));
        };
        if !seen.insert(text.as_str()) {
            continue;
        }
        if text.contains(end_tag) {
            return Err(invalid_string_enum_error(field));
        }
        tags.reserve_bytes(const_string_bytes(text) + usize::from(!elements.is_empty()), field)?;
        elements.push(const_string(text));
    }
    Ok(Some(Value::Dict(dict! {"type" => "or", "elements" => elements})))
}

fn parameter_value_with(
    schema: &Value,
    root: &Value,
    field: &str,
    budget: &mut WorkBudget,
    end_tag: &str,
    tags: &mut TagBudget,
    via_ref: bool,
) -> Result<Option<Value>, ApiError> {
    let mut ctx = RawTextCtx { root, field, end_tag, budget, tags, expanded_branches: 1 };
    parameter_value_inner(schema, via_ref, 0, &mut ctx)
}

fn parameter_value_inner(
    schema: &Value,
    via_ref: bool,
    depth: usize,
    ctx: &mut RawTextCtx<'_>,
) -> Result<Option<Value>, ApiError> {
    ctx.budget.visit(depth).map_err(limit_only(ctx.field))?;
    let fresh;
    let schema = if matches!(schema, Value::Bool(true)) || matches!(schema, Value::Dict(d) if d.is_empty()) {
        fresh = Value::Dict(Dict::new());
        &fresh
    } else {
        schema
    };
    let via_ref = via_ref || schema.get("$ref").is_some();
    let resolved = resolve(schema, ctx.root, 0, ctx.budget).map_err(limit_only(ctx.field))?;
    if raw_string(schema, ctx.root, ctx.budget).map_err(limit_only(ctx.field))? {
        let choices: Option<Cow<'_, [Value]>> = match resolved {
            Value::Dict(d) if d.contains_key("const") => Some(Cow::Borrowed(std::slice::from_ref(&d["const"]))),
            Value::Dict(d) if d.contains_key("enum") => Some(match &d["enum"] {
                Value::List(items) => Cow::Borrowed(items.as_slice()),
                other => crucible_chat::tools::py_items(other).map_err(limit_only(ctx.field))?,
            }),
            _ => None,
        };
        let Some(choices) = choices else {
            let Value::Dict(node) = resolved else { return Ok(None) };
            return raw_text_format(node, via_ref, depth, ctx);
        };
        return raw_string_choices(choices.as_ref(), ctx.field, ctx.end_tag, ctx.tags);
    }
    let sub = parameter_schema(schema, ctx.root);
    ctx.tags.grammar.check(&sub, ctx.field)?;
    // Inline arguments consume one schema slot each. For a reference expansion, also
    // count the separate copy in the parallel Qwen star.
    if ctx.tags.repeat && (via_ref || sub.get("$defs").is_some() || sub.get("definitions").is_some()) {
        ctx.tags.grammar.check(&sub, ctx.field)?;
    }
    Ok(Some(Value::Dict(dict! {
        "type" => "json_schema",
        "json_schema" => grammar_schema(&sub),
        "max_whitespace_cnt" => MAX_WHITESPACE,
    })))
}

/// The grammar of a raw text parameter with no const or enum; None for any text (the tag's any_text content). `node` is
/// `schema` after its references. check_exact refuses a node with two of a length, a pattern and a builtin format.
fn raw_text_format(
    node: &Dict,
    via_ref: bool,
    depth: usize,
    ctx: &mut RawTextCtx<'_>,
) -> Result<Option<Value>, ApiError> {
    if let Some(Value::List(branches)) = node.get("anyOf") {
        ctx.expanded_branches = ctx.expanded_branches.saturating_add(branches.len().saturating_sub(1));
        if ctx.expanded_branches > grammar_limits::MAX_ANYOF_BRANCHES {
            return Err(grammar_limits::over(
                "MAX_ANYOF_BRANCHES",
                grammar_limits::MAX_ANYOF_BRANCHES,
                ctx.field,
                "expanded anyOf branches in one parameter",
            ));
        }
        if branches.len() > 1 {
            ctx.tags.reserve_bytes(OR_OVERHEAD_BYTES + branches.len() - 1, ctx.field)?;
        }
        // Read every branch, so an error does not depend on the others. A branch for any text is the whole union.
        let mut formats = Vec::with_capacity(branches.len());
        for branch in branches {
            ctx.tags.charge_raw_work(1, ctx.field)?;
            formats.push(parameter_value_inner(branch, via_ref, depth + 1, ctx)?);
        }
        return Ok(formats.into_iter().collect::<Option<Vec<_>>>().map(one_of));
    }
    // The regex is in the spec once for each use of the node, and twice when the call form repeats an argument.
    let keywords = RAW_TEXT_KEYWORDS.iter().filter_map(|key| node.get(*key).map(|v| (key.to_string(), v.clone())));
    let keywords = Value::Dict(keywords.collect());
    ctx.tags.grammar.check(&keywords, ctx.field)?;
    if ctx.tags.repeat && via_ref {
        ctx.tags.grammar.check(&keywords, ctx.field)?;
    }
    let text = |key: &str| node.get(key).and_then(Value::as_str);
    let bound = |key: &str| crate::pyval::as_int(node.get(key));
    let regex = if let Some(regex) = text("format").and_then(raw_format_regex) {
        regex.to_string()
    } else if let Some(pattern) = text("pattern") {
        raw_pattern_regex(pattern).map_err(|why| refuse(&format!("pattern ({why})"), ctx.field))?
    } else {
        match (bound("minLength").unwrap_or(0), bound("maxLength")) {
            (0, None) => return Ok(None),
            (low, high) => {
                // Length bounds emit a regex branch in the structural tag; charge MAX_PATTERNS per copy.
                let copies = if ctx.tags.repeat && via_ref { 2 } else { 1 };
                ctx.tags.grammar.charge_patterns(copies, ctx.field)?;
                raw_length_regex(low, high)
            }
        }
    };
    ctx.tags.reserve_bytes(regex_bytes(&regex), ctx.field)?;
    Ok(Some(Value::Dict(dict! {"type" => "regex", "pattern" => regex})))
}

/// structured.has_ref.
pub fn has_ref(schema: &Value) -> bool {
    match schema {
        Value::Dict(d) => d.contains_key("$ref") || d.values().any(has_ref),
        Value::List(items) => items.iter().any(has_ref),
        _ => false,
    }
}

/// Text up to a tag.
fn any_text(exclude: &str) -> Value {
    Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str(exclude)]})
}

/// The text of `format` and then `next`; None for a format that is not text or a regex.
fn with_next(format: &Value, next: &str) -> Option<Value> {
    let text = |key: &str| format.get(key).and_then(Value::as_str);
    match text("type")? {
        "const_string" => Some(const_string(&format!("{}{next}", text("value")?))),
        "regex" => {
            let next = if next == "\n" { r"\n" } else { next };
            Some(Value::Dict(dict! {"type" => "regex", "pattern" => format!("(?:{}){next}", text("pattern")?)}))
        }
        "or" => {
            let elements = format.get("elements")?.as_list()?;
            elements.iter().map(|element| with_next(element, next)).collect::<Option<Vec<_>>>().map(one_of)
        }
        _ => None,
    }
}

fn has_regex(format: &Value) -> bool {
    format.get("type").and_then(Value::as_str) == Some("regex")
        || format.get("elements").and_then(Value::as_list).is_some_and(|elements| elements.iter().any(has_regex))
}

/// An argument whose value has a grammar, between its tags. The engine keeps a bounded repetition as one counted edge
/// only when the same regex has the character after it. Otherwise it writes out each position, and a maxLength of 1000
/// takes more than its compile deadline (kHelperDeadlineMs). So a regex also reads the first character of the end.
fn closed_argument(begin: &str, value: Value, end: &str) -> Value {
    let (next, rest) = end.split_at(1);
    let (value, end) = match has_regex(&value).then(|| with_next(&value, next)).flatten() {
        Some(value) => (value, rest),
        None => (value, end),
    };
    Value::Dict(dict! {"type" => "sequence", "elements" => vec![const_string(begin), value, const_string(end)]})
}

/// structured.parameter_tag.
fn parameter_tag(key: &str, value: Option<Value>) -> Value {
    let (begin, end) = (format!("<parameter={key}>\n"), "\n</parameter>\n");
    match value {
        None => Value::Dict(dict! {
            "type" => "tag", "begin" => begin,
            "content" => Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str("</parameter>")]}),
            "end" => end,
        }),
        Some(value) => closed_argument(&begin, value, end),
    }
}

/// structured.tool_root: the object schema of a strict tool's arguments (its root reference resolved), after the
/// keyword checks.
pub fn tool_root<'a>(parameters: &'a Value, budget: &mut WorkBudget) -> Result<Cow<'a, Value>, ApiError> {
    let resolved = resolve(parameters, parameters, 0, budget).map_err(limit_only("tools"))?;
    let resolved = match resolved {
        Value::Bool(false) => {
            return Err(ApiError::param("A strict tool's parameters schema is false: no call matches it.", "tools")
                .with_code("constraint_impossible"))
        }
        Value::Bool(true) => Cow::Owned(Value::Dict(Dict::new())),
        other => Cow::Borrowed(other),
    };
    GrammarBudget::new().check(parameters, "tools")?;
    check_exact(parameters, "tools", true)?;
    for schema in [parameters, resolved.as_ref()] {
        for keyword in TOOL_ROOT_REFUSED {
            if schema.as_dict().is_some_and(|d| d.contains_key(keyword)) {
                return Err(refuse(&format!("{keyword} (strict tool parameters root)"), "tools"));
            }
        }
    }
    let declared = types(resolved.as_ref(), parameters, 0, budget).map_err(limit_only("tools"))?;
    let object_only = TypeSet::of("object").expect("object type");
    if !declared.is_empty() && declared != object_only {
        return Err(not_an_object());
    }
    Ok(resolved)
}

fn default_parameters() -> Value {
    Value::Dict(dict! {"type" => "object", "properties" => Dict::new()})
}

fn function_name(tool: &Value) -> &str {
    tool.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("")
}

fn is_strict(tool: &Value) -> bool {
    matches!(tool.get("function").and_then(|f| f.get("strict")), Some(Value::Bool(true)))
}

fn not_an_object() -> ApiError {
    ApiError::param("A strict tool's parameters schema must describe a JSON object.", "tools")
        .with_code("constraint_impossible")
}

/// The arguments of a strict call between its tags: the sequence of the parameters, or one sequence for each branch
/// when the root is an anyOf of objects. element: the format of one argument, from its name, its schema and the root.
pub(crate) fn strict_call_content(
    parameters: &Value,
    tags: &mut TagBudget,
    mut element: impl FnMut(&str, &Value, &Value, &mut WorkBudget, &mut TagBudget, bool) -> Result<Value, ApiError>,
) -> Result<Value, ApiError> {
    let parameters = canonicalize(parameters, "tools")?;
    let root = parameters.as_ref();
    let mut budget = grammar_work_budget();
    let root_via_ref = root.get("$ref").is_some();
    let resolved = tool_root(root, &mut budget)?;
    let mut objects = vec![];
    if resolved.get("anyOf").is_some() {
        let mut expanded_branches = 1usize;
        union_objects(&resolved, root, 0, root_via_ref, &mut budget, &mut objects, &mut expanded_branches)?;
        one_reading_per_name(&objects, root, &mut budget)?;
    } else {
        objects.push((resolved.as_ref(), root_via_ref));
    }
    if objects.is_empty() {
        return Err(ApiError::param("Each branch of a strict tool's parameters schema is false: no call matches it.", "tools")
            .with_code("constraint_impossible"));
    }
    let mut branches = Vec::with_capacity(objects.len());
    for (object, via_ref) in objects {
        let elements = strict_object_elements(object, root, via_ref, &mut budget, tags, &mut element)?;
        branches.push(if elements.is_empty() {
            let empty = const_string("");
            tags.charge(&empty)?;
            empty
        } else {
            Value::Dict(dict! {"type" => "sequence", "elements" => elements})
        });
    }
    Ok(one_of(branches))
}

/// The object schemas of a root anyOf, in order, with whether each branch was reached via `$ref`. A false branch takes no call.
fn union_objects<'a>(
    schema: &'a Value,
    root: &'a Value,
    depth: usize,
    via_ref: bool,
    budget: &mut WorkBudget,
    objects: &mut Vec<(&'a Value, bool)>,
    expanded_branches: &mut usize,
) -> Result<(), ApiError> {
    let via_ref = via_ref || schema.get("$ref").is_some();
    let resolved = resolve(schema, root, depth, budget).map_err(limit_only("tools"))?;
    let node = match resolved {
        Value::Bool(false) => return Ok(()),
        Value::Dict(node) => node,
        _ => return Err(not_an_object()),
    };
    if let Some(keyword) = TOOL_ROOT_REFUSED.iter().find(|key| node.contains_key(**key)) {
        return Err(refuse(&format!("{keyword} (branch of the strict tool parameters root)"), "tools"));
    }
    if let Some(Value::List(branches)) = node.get("anyOf") {
        *expanded_branches = expanded_branches.saturating_add(branches.len().saturating_sub(1));
        if *expanded_branches > grammar_limits::MAX_ANYOF_BRANCHES {
            return Err(grammar_limits::over(
                "MAX_ANYOF_BRANCHES",
                grammar_limits::MAX_ANYOF_BRANCHES,
                "tools",
                "expanded anyOf branches in strict tool root",
            ));
        }
        return branches
            .iter()
            .try_for_each(|branch| union_objects(branch, root, depth + 1, via_ref, budget, objects, expanded_branches));
    }
    let object_only = TypeSet::of("object").expect("object type");
    if types(resolved, root, 0, budget).map_err(limit_only("tools"))? != object_only {
        return Err(not_an_object());
    }
    objects.push((resolved, via_ref));
    Ok(())
}

/// Refuse a parameter that is raw text in one branch and JSON in another: the parser reads one type for each name.
fn one_reading_per_name(objects: &[(&Value, bool)], root: &Value, budget: &mut WorkBudget) -> Result<(), ApiError> {
    let mut readings: HashMap<&str, bool> = HashMap::new();
    for properties in objects.iter().filter_map(|(object, _)| object.get("properties").and_then(Value::as_dict)) {
        for (key, schema) in properties {
            if matches!(resolve(schema, root, 0, budget).map_err(limit_only("tools"))?, Value::Bool(false)) {
                continue;
            }
            let text = raw_string(schema, root, budget).map_err(limit_only("tools"))?;
            if readings.insert(key, text).is_some_and(|other| other != text) {
                return Err(refuse(
                    &format!("anyOf (strict tool parameters root: {key} is text in one branch and JSON in another)"),
                    "tools",
                ));
            }
        }
    }
    Ok(())
}

/// The formats of the parameters of one object schema, as call_format reads them, with the checks of the shared part of
/// structured.call_format and hy4_structured.call_format.
fn strict_object_elements(
    resolved: &Value,
    parameters: &Value,
    via_ref: bool,
    budget: &mut WorkBudget,
    tags: &mut TagBudget,
    element: &mut impl FnMut(&str, &Value, &Value, &mut WorkBudget, &mut TagBudget, bool) -> Result<Value, ApiError>,
) -> Result<Vec<Value>, ApiError> {
    if let Some(extra) = resolved.get("additionalProperties") {
        let extra = resolve(extra, parameters, 0, budget).map_err(limit_only("tools"))?;
        if !matches!(extra, Value::Bool(false)) {
            return Err(refuse("additionalProperties (strict tool parameters root)", "tools"));
        }
    }
    let empty = Dict::new();
    let properties = resolved.get("properties").and_then(Value::as_dict).unwrap_or(&empty);
    let names = match resolved.get("required") {
        Some(names) => crucible_chat::tools::py_items(names).map_err(limit_only("tools"))?,
        None => Cow::Borrowed(&[][..]),
    };
    let required = grammar_limits::Required::of(properties, names.iter().filter_map(Value::as_str));
    if required.unknown {
        // The call grammar writes only the defined parameters, but such a call can match (not constraint_impossible).
        return Err(ApiError::param("A strict tool requires a parameter that it does not define.", "tools")
            .with_code("constraint_keyword"));
    }
    let mut elements = vec![];
    let mut optional = Dict::new();
    for ((key, schema), &is_required) in properties.iter().zip(&required.properties) {
        // The boolean schema false forbids the parameter: the call never holds it.
        if matches!(resolve(schema, parameters, 0, budget).map_err(limit_only("tools"))?, Value::Bool(false)) {
            if is_required {
                return Err(ApiError::param("A strict tool requires a parameter whose schema is false.", "tools")
                    .with_code("constraint_impossible"));
            }
            continue;
        }
        let item = element(key, schema, parameters, budget, tags, via_ref)?;
        let item = if is_required {
            item
        } else {
            // Count the wrapper as an optional property, without charging its schema twice.
            optional.insert(key.clone(), Value::Bool(true));
            Value::Dict(dict! {"type" => "optional", "content" => item})
        };
        tags.charge(&item)?;
        elements.push(item);
    }
    if !optional.is_empty() {
        let wrappers = Value::Dict(dict! {"properties" => optional});
        tags.grammar.check(&wrappers, "tools")?;
        if tags.repeat && via_ref {
            tags.grammar.check(&wrappers, "tools")?;
        }
    }
    Ok(elements)
}

/// structured.call_format: one call of \`tool\` in the checkpoint's form. A tool that is not strict takes any parameter
/// text.
pub fn call_format(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    call_format_with(tool, strict, &mut TagBudget::default())
}

pub(crate) fn call_format_with(tool: &Value, strict: bool, tags: &mut TagBudget) -> Result<Value, ApiError> {
    let name = function_name(tool);
    let (begin, end) = (format!("<tool_call>\n<function={name}>\n"), "</function>\n</tool_call>");
    if !strict {
        return Ok(Value::Dict(dict! {
            "type" => "tag", "begin" => begin,
            "content" => Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str("</tool_call>")]}),
            "end" => end,
        }));
    }
    let default = default_parameters();
    let parameters = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&default);
    let content = strict_call_content(parameters, tags, |key, schema, root, budget, tags, via_ref| {
        Ok(parameter_tag(key, parameter_value_with(schema, root, "tools", budget, "</parameter>", tags, via_ref)?))
    })?;
    Ok(Value::Dict(dict! {"type" => "tag", "begin" => begin, "content" => content, "end" => end}))
}

/// structured.enforced.
pub fn enforced(tools: &[Value]) -> bool {
    tools.iter().any(is_strict)
}

/// structured.violation: true when a tool-call fallback of \`request\` is an engine fault (log code
/// constraint_violation): the grammar is on and every tool that it lets the model call is strict.
pub fn violation(request: &Request) -> bool {
    if request.constraint.is_none() || request.tools.is_empty() || request.tool_choice.as_str() == Some("none") {
        return false;
    }
    let named = request.tool_choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    let tools: Vec<&Value> = request.tools.iter().filter(|t| named.is_none_or(|n| function_name(t) == n)).collect();
    !tools.is_empty() && tools.iter().all(|t| is_strict(t))
}

/// The result of structured.tool_format: the call grammar, or the triggered calls of tool_choice auto.
pub enum Calls {
    Format(Value),
    Auto(Vec<Value>),
}

// Retry builders can supply their own call formatter. Bound the combined tags there too,
// before making a second copy for parallel calls.
fn collect_tags<'a>(
    tools: impl Iterator<Item = &'a Value>,
    repeat: bool,
    mut format: impl FnMut(&Value) -> Result<Value, ApiError>,
) -> Result<Vec<Value>, ApiError> {
    let mut size = TagBudget { repeat, ..TagBudget::default() };
    tools
        .map(|tool| {
            let tag = format(tool)?;
            size.charge(&tag)?;
            Ok(tag)
        })
        .collect()
}

fn one_of(mut calls: Vec<Value>) -> Value {
    if calls.len() == 1 {
        calls.remove(0)
    } else {
        Value::Dict(dict! {"type" => "or", "elements" => calls})
    }
}

fn star_after_newline(one: Value) -> Value {
    Value::Dict(dict! {
        "type" => "star",
        "content" => Value::Dict(dict! {"type" => "sequence", "elements" => vec![const_string("\n"), one]}),
    })
}

/// structured.tool_format: the call grammar for tool_choice required or named, or the triggered calls for auto; None
/// when not enforced.
pub fn tool_format(tools: &[Value], choice: &Value, parallel: bool) -> Result<Option<Calls>, ApiError> {
    tool_format_limited(tools, choice, parallel, &mut TagBudget::default())
}

fn tool_format_limited(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    budget: &mut TagBudget,
) -> Result<Option<Calls>, ApiError> {
    // Only unnamed parallel Qwen calls duplicate their tag tree in star_after_newline.
    budget.repeat = parallel && choice.as_str().is_some();
    tool_format_with(tools, choice, parallel, |tool| call_format_with(tool, is_strict(tool), budget))
}

/// tool_format with another format of one call.
fn tool_format_with(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    mut format: impl FnMut(&Value) -> Result<Value, ApiError>,
) -> Result<Option<Calls>, ApiError> {
    if tools.is_empty() || choice.as_str() == Some("none") {
        return Ok(None);
    }
    if let Some(name) = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) {
        let Some(tool) = tools.iter().find(|t| function_name(t) == name) else {
            return Err(crash("StopIteration", ""));
        };
        return Ok(Some(Calls::Format(format(tool)?)));
    }
    let calls = collect_tags(tools.iter(), parallel, format)?;
    if choice.as_str() != Some("required") {
        return Ok(Some(Calls::Auto(calls)));
    }
    let one = one_of(calls);
    if !parallel {
        return Ok(Some(Calls::Format(one)));
    }
    let more = star_after_newline(one.clone());
    Ok(Some(Calls::Format(Value::Dict(dict! {"type" => "sequence", "elements" => vec![one, more]}))))
}

/// The json_schema format of an answer inside a structural tag.
fn answer_format(answer: &Answer) -> Value {
    let object = Value::Dict(dict! {"type" => "object"});
    let schema = match answer {
        Answer::JsonObject => &object,
        Answer::JsonSchema(schema) => schema,
        Answer::TriggeredSuffix(format) => return format.clone(),
    };
    Value::Dict(dict! {
        "type" => "json_schema", "json_schema" => grammar_schema(schema), "max_whitespace_cnt" => MAX_WHITESPACE,
    })
}

/// structured.constraint: the engine constraint of a request: None, or dict(kind=..., spec=JSON text). field: the
/// place that an error of body's response_format names. form "hy4": Hy4-flash call tags; "deepseekv41": spaced DSML
/// call tags; None: the Qwen form.
pub fn constraint(
    body: &Dict,
    kind: &str,
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    field: &str,
    form: Option<&str>,
) -> Result<Option<Value>, ApiError> {
    static CONSTRAINTS: ExactCache<Option<Value>> = ExactCache::new();
    let format = body.get("response_format");
    let strict = enforced(tools);
    let options = (kind, parallel, field, form);
    let build = || build_constraint(format, tools, strict, choice, options);
    // Without one of these the result needs no schema work.
    if format.is_none_or(Value::is_null) && choice.as_str() == Some("auto") && !strict {
        if !has_implicit_syntax(form) || tools.is_empty() {
            return build();
        }
        return implicit::call_syntax(tools, &format!("{options:?}"), build);
    }
    let options = format!("{options:?}");
    let lists = [format.map(std::slice::from_ref).unwrap_or_default(), std::slice::from_ref(choice), tools];
    let bytes = |constraint: &Option<Value>| constraint.as_ref().map_or(0, value_bytes);
    CONSTRAINTS.get_or_compute(&options, &lists, bytes, build).map(Arc::unwrap_or_clone)
}

/// Only NemoChonk has an implicit call syntax: its calls start at the control token [TOOL_CALLS]. Prose never holds that
/// token, so the grammar cannot turn prose into a call, and the engine keeps its GPU draws. Qwen, Hy4 and DeepSeek mark
/// a call with text. Prose can name that text (`the <tool_call> tag`), and a grammar with a text trigger then forces a
/// call. These engines also leave their GPU shortlist or head screen for a grammar.
fn has_implicit_syntax(form: Option<&str>) -> bool {
    form == Some("nemochonk")
}

/// constraint without its cache. strict: enforced(tools). The last argument: kind, parallel, field and form.
fn build_constraint(
    format: Option<&Value>,
    tools: &[Value],
    strict: bool,
    choice: &Value,
    (kind, parallel, field, form): (&str, bool, &str, Option<&str>),
) -> Result<Option<Value>, ApiError> {
    let answer = response_format(format, kind, field)?;
    let require_answer = matches!(answer, Some(Answer::TriggeredSuffix(_)));
    if require_answer && !tools.is_empty() {
        return Err(ApiError::param(format!("{field} triggered_suffix cannot be used with tools."), field));
    }
    let requested = answer.is_some() || choice.as_str() != Some("auto") || strict;
    let nemochonk = has_implicit_syntax(form);
    let need_calls = kind == "chat"
        && !tools.is_empty()
        && choice.as_str() != Some("none")
        && (requested || nemochonk);
    let named = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    let empty = Value::Dict(Dict::new());
    // Bound all input schemas before exact matching. Count imported definitions separately
    // in each generated tag. Only auto includes both the answer and the calls in the output.
    let mut grammar_nodes = grammar_work_budget();
    let mut source = GrammarBudget::new();
    let mut tags = TagBudget::default();
    if let Some(Answer::JsonSchema(schema)) = &answer {
        grammar_nodes.inspect(schema).map_err(limit_only(field))?;
        source.check(schema, field)?;
        if choice.as_str() == Some("auto") {
            tags.grammar = source.clone();
        }
    }
    if need_calls {
        let selected = tools.iter().filter(|t| is_strict(t) && named.is_none_or(|n| function_name(t) == n));
        for tool in selected {
            let parameters = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&empty);
            let parameters = canonicalize(parameters, "tools")?;
            grammar_nodes.inspect(&parameters).map_err(limit_only("tools"))?;
            source.check(&parameters, "tools")?;
        }
    }
    enum Built {
        Qwen(Calls),
        Block(Value),
        NemoAuto(Value),
    }
    let calls = if !need_calls {
        None
    } else if form == Some("hy4") {
        hy4::tool_format_limited(tools, choice, parallel, &mut tags)?.map(Built::Block)
    } else if form == Some("deepseekv41") {
        deepseekv41::tool_format_limited(tools, choice, parallel, &mut tags)?.map(Built::Block)
    } else if nemochonk {
        nemochonk::tool_format(tools, choice, parallel, answer.is_some())?.map(|built| match built {
            nemochonk::BuiltCalls::Block(format) => Built::Block(format),
            nemochonk::BuiltCalls::AutoWithAnswer(calls) => Built::NemoAuto(calls),
        })
    } else {
        tool_format_limited(tools, choice, parallel, &mut tags)?.map(Built::Qwen)
    };
    let format = match (calls, &answer) {
        (None, None) => return Ok(None),
        (None, Some(Answer::JsonObject)) => {
            return Ok(Some(Value::Dict(dict! {"kind" => "json_object", "spec" => ""})));
        }
        (None, Some(Answer::JsonSchema(schema))) => {
            let spec = compact_spec(&format_grammar::response_grammar_schema(schema), field)?;
            return Ok(Some(Value::Dict(dict! {"kind" => "json_schema", "spec" => spec})));
        }
        (None, Some(suffix @ Answer::TriggeredSuffix(_))) => answer_format(suffix),
        (Some(Built::Block(mut format)), answer) => {
            if let Some(answer) =
                answer.as_ref().filter(|_| format.get("type").and_then(Value::as_str) == Some("triggered_tags"))
            {
                // auto with an answer format: the JSON answer, or text and then at least one tool block.
                if let Value::Dict(d) = &mut format {
                    d.insert("at_least_one".into(), Value::Bool(true));
                }
                format = Value::Dict(dict! {"type" => "or", "elements" => vec![answer_format(answer), format]});
            }
            format
        }
        (Some(Built::Qwen(Calls::Auto(tags))), answer) => {
            // auto: free text (or the JSON answer), then calls that open at <tool_call>.
            let more = parallel.then(|| star_after_newline(one_of(tags.clone())));
            let first = Value::Dict(dict! {
                "type" => "triggered_tags", "triggers" => vec![Value::str("<tool_call>")], "tags" => tags,
                "at_least_one" => answer.is_some(), "stop_after_first" => true,
            });
            let calls = match more {
                Some(more) => Value::Dict(dict! {"type" => "sequence", "elements" => vec![first, more]}),
                None => first,
            };
            match answer {
                Some(answer) => Value::Dict(dict! {
                    "type" => "or", "elements" => vec![answer_format(answer), calls],
                }),
                None => calls,
            }
        }
        (Some(Built::NemoAuto(calls)), Some(answer)) => {
            Value::Dict(dict! {"type" => "or", "elements" => vec![answer_format(answer), calls]})
        }
        (Some(Built::NemoAuto(calls)), None) => calls,
        (Some(Built::Qwen(Calls::Format(format))), _) => format,
    };
    let spec = compact_spec(
        &Value::Dict(dict! {"type" => "structural_tag", "format" => format}),
        if need_calls { "tools" } else { field },
    )?;
    let mut constraint = dict! {"kind" => "structural_tag", "spec" => spec};
    if require_answer {
        constraint.insert("require_answer".into(), Value::Int(1));
    }
    if !requested {
        constraint.insert(implicit::MARK.into(), Value::Int(1));
    }
    Ok(Some(Value::Dict(constraint)))
}

/// structured.engine_constraint: the constraint object of the engine line, with the phase: a chat request with
/// thinking on starts in reasoning, unless the constraint names its own phase (a retry after the thought).
pub fn engine_constraint(request: &Request) -> Option<Value> {
    let constraint = request.constraint.as_ref()?;
    let reasoning = i64::from(request.kind == "chat" && request.enable_thinking);
    let mut wire = dict! {
        "kind" => constraint.get("kind").cloned().unwrap_or(Value::Null),
        "spec" => constraint.get("spec").cloned().unwrap_or(Value::Null),
        "reasoning" => constraint.get("reasoning").cloned().unwrap_or(Value::Int(reasoning)),
    };
    for key in ["require_answer", implicit::MARK] {
        if let Some(flag) = constraint.get(key) {
            wire.insert(key.into(), flag.clone());
        }
    }
    Some(Value::Dict(wire))
}

/// Fixed engine refusals of a constrained open and the client's 400 message.
pub const ENGINE_CODES: [(&str, &str); 9] = [
    ("constraint_compile", "The response format or strict tool schema does not compile to a grammar."),
    ("constraint_kind", "The structured output kind is not supported."),
    ("constraint_spec", "The structured output spec is invalid."),
    ("constraint_unsupported", "This engine has no structured output."),
    ("constraint_stop", "A structured output request must stop on the end-of-turn token."),
    ("constraint_replay", "The output so far does not match the structured output constraint."),
    ("constraint_from", "The structured output start is outside the prompt."),
    ("constraint_vocab", "The engine could not read the tokenizer for structured output."),
    ("constraint_scoring", "logprobs is not supported with structured output."),
];

/// The compile helper's refusals (engine/runtime/constraint_helper.h HelperMessage).
pub const ENGINE_TEXTS: [(&str, &str); 7] = [
    (
        "unknown constraint field; check the serve protocol documentation",
        "This engine does not support the requested output constraint. Update the engine to match the server.",
    ),
    (
        "constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000",
        "The response format or strict tool schema exceeds the grammar compile time limit (5 s).",
    ),
    (
        "constraint_limit: the grammar compile exceeds kHelperMemoryBytes = 2 GiB",
        "The response format or strict tool schema exceeds the grammar compile memory limit (2 GiB).",
    ),
    (
        "constraint_limit: the compiled grammar exceeds kMaxGrammarBytes = 128 MiB",
        "The response format or strict tool schema exceeds the compiled grammar size limit (128 MiB).",
    ),
    (
        "constraint_compile: the grammar compiler stopped on this schema",
        "The grammar compiler stopped on this response format or strict tool schema.",
    ),
    (
        "constraint_spec: the spec exceeds kMaxSpecBytes = 1 MiB",
        "The structured output spec exceeds its size limit (1 MiB).",
    ),
    (
        "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)",
        "The engine is compiling too many structured output grammars. Retry the request.",
    ),
];
/// An open of a spec that the engine still compiles is refused with this code.
pub const PENDING_CODE: &str = "constraint_pending";
pub const COMPILE_POLL_SECONDS: f64 = 0.02;
pub const COMPILE_WAIT_SECONDS: f64 = 120.0;
pub const COMPILE_TIMEOUT: &str =
    "The engine did not compile the structured output grammar in time. Retry the request.";
/// A grammar with no legal token in the middle of an output (engine/runtime/constraint.h kConstraintDeadEndMessage).
pub const DEAD_END_TEXT: &str = "constraint_dead_end: the grammar has no legal token";
pub const DEAD_END: &str =
    "The structured output grammar has no legal next token. Check the schema, or retry the request.";
/// A full compile queue is load, not a client fault: 503, so the client retries.
pub const BUSY_CODE: &str = "constraint_busy";

/// message.split(":", 1)[0]
fn code_of(message: &str) -> &str {
    message.split(':').next().unwrap_or("")
}

/// structured.engine_refusal: the client's message for an engine refusal that names a constraint code, else None.
pub fn engine_refusal(message: Option<&str>) -> Option<&'static str> {
    let message = message?;
    if let Some((_, text)) = ENGINE_TEXTS.iter().find(|(m, _)| *m == message) {
        return Some(text);
    }
    let code = code_of(message);
    ENGINE_CODES.iter().find(|(c, _)| *c == code).map(|(_, text)| *text)
}

/// structured.refusal_status: the HTTP status of an engine refusal of a constrained open.
pub fn refusal_status(message: Option<&str>) -> u16 {
    if message.is_some_and(|m| code_of(m) == BUSY_CODE) {
        503
    } else {
        400
    }
}

/// structured.pending: true for the engine's refusal of an open whose grammar still compiles.
pub fn pending(message: Option<&str>) -> bool {
    message.is_some_and(|m| code_of(m) == PENDING_CODE)
}

/// Request builders of the Python tests (test_structured_exact.answer_request, tool_request, wrap; test_structured.chat).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub fn v(text: &str) -> Value {
        pyjson::loads(text).unwrap_or_else(|e| panic!("test JSON {text}: {e}"))
    }

    /// a | b of two dicts.
    pub fn merge(a: &Value, b: &Value) -> Value {
        let mut out = a.as_dict().cloned().expect("a dict");
        for (k, x) in b.as_dict().expect("a dict") {
            out.insert(k.clone(), x.clone());
        }
        Value::Dict(out)
    }

    /// A schema with one required property x: the node under test sits at #/properties/x on both paths.
    pub fn wrap(x: &Value) -> Value {
        Value::Dict(dict! {
            "type" => "object", "properties" => Value::Dict(dict! {"x" => x.clone()}),
            "required" => vec![Value::str("x")], "additionalProperties" => false,
        })
    }

    /// The constraint of a chat body (validate_request's tool checks, then structured.constraint).
    pub fn chat_form(body: &Value, form: Option<&str>) -> Result<Option<Value>, ApiError> {
        let body = body.as_dict().expect("a body");
        let tools = match body.get("tools") {
            Some(t) if !t.is_null() => crate::validation::validate_tools(t)?,
            _ => vec![],
        };
        let auto = Value::str("auto");
        let choice = crate::tool_requests::validate_choice(body.get("tool_choice").unwrap_or(&auto), &tools)?;
        let parallel = !matches!(body.get("parallel_tool_calls"), Some(Value::Bool(false)));
        constraint(body, "chat", &tools, &choice, parallel, FORMAT_FIELD, form)
    }

    pub fn chat(body: &Value) -> Result<Option<Value>, ApiError> {
        chat_form(body, None)
    }

    pub fn answer_request(schema: &Value) -> Result<Option<Value>, ApiError> {
        let format = dict! {"type" => "json_schema", "json_schema" => Value::Dict(dict! {"name" => "a", "schema" => schema.clone()})};
        chat(&Value::Dict(dict! {"response_format" => format}))
    }

    pub fn strict_tool(parameters: &Value) -> Value {
        Value::List(vec![Value::Dict(dict! {
            "type" => "function",
            "function" => Value::Dict(dict! {"name" => "f", "strict" => true, "parameters" => parameters.clone()}),
        })])
    }

    pub fn tool_request(parameters: &Value) -> Result<Option<Value>, ApiError> {
        chat(&Value::Dict(dict! {"tools" => strict_tool(parameters), "tool_choice" => "required"}))
    }

    /// The spec of a constraint, parsed.
    pub fn spec(constraint: &Option<Value>) -> Value {
        let text = constraint.as_ref().and_then(|c| c.get("spec")).and_then(Value::as_str).expect("a constraint");
        v(text)
    }
}

/// server/tests/test_structured.py, test_structured_strict.py and test_structured_pending.py (the server side).
#[cfg(test)]
mod tests {
    use super::testing::{answer_request, chat, merge, spec, tool_request, v};
    use super::*;
    use crucible_chat::pyjson::dumps;

    const STRICT_REFUSED_ROOT: &str = r###"{"const": {"x": 1}, "enum": [{"x": 1}], "anyOf": [{"properties": {"x": {"const": 1}}}], "oneOf": [{"properties": {"x": {"const": 1}}}], "allOf": [{"properties": {"x": {"const": 1}}}], "not": {"properties": {"x": {"const": 2}}}, "if": {"properties": {"x": {"const": 2}}}, "then": {"properties": {"x": {"const": 1}}}, "else": {"properties": {"x": {"const": 1}}}, "dependentRequired": {"x": ["y"]}, "dependentSchemas": {"x": {"required": ["y"]}}, "dependencies": {"x": ["y"]}, "patternProperties": {"^x$": {"const": 1}}, "propertyNames": {"maxLength": 0}, "unevaluatedProperties": false, "minProperties": 2, "maxProperties": 0}"###;

    const SCHEMA: &str = r#"{"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"], "additionalProperties": false}"#;
    const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]},
        "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}},
        {"type": "function", "function": {"name": "search", "parameters": {"type": "object",
        "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]"#;
    const BASE: &str = r#"{"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false}"#;

    fn body(pairs: &[(&str, Value)]) -> Value {
        Value::Dict(pairs.iter().map(|(k, x)| (k.to_string(), x.clone())).collect())
    }

    fn format(fields: &[(&str, Value)]) -> Value {
        body(fields)
    }

    fn tag(constraint: Option<Value>) -> Value {
        assert_eq!(constraint.as_ref().and_then(|c| c.get("kind")).and_then(Value::as_str), Some("structural_tag"));
        spec(&constraint).get("format").cloned().expect("a format")
    }

    fn at<'a>(value: &'a Value, path: &[&str]) -> &'a Value {
        let mut node = value;
        for part in path {
            node = match (node, part.parse::<usize>()) {
                (Value::List(items), Ok(i)) => &items[i],
                _ => node.get(part).unwrap_or_else(|| panic!("no {part} in {}", dumps(node))),
            };
        }
        node
    }

    fn kind(value: &Value) -> &str {
        value.get("type").and_then(Value::as_str).unwrap_or("")
    }

    #[test]
    fn response_format_shapes() {
        assert!(chat(&body(&[])).unwrap().is_none());
        assert!(chat(&body(&[("response_format", format(&[("type", Value::str("text"))]))])).unwrap().is_none());
        let object = chat(&body(&[("response_format", format(&[("type", Value::str("json_object"))]))])).unwrap();
        assert_eq!(dumps(&object.unwrap()), r#"{"kind": "json_object", "spec": ""}"#);
        for strict in [Some(true), Some(false), None] {
            let mut spec_fields = vec![("name", Value::str("w")), ("schema", v(SCHEMA))];
            if let Some(s) = strict {
                spec_fields.push(("strict", Value::Bool(s)));
            }
            let answer = format(&[("type", Value::str("json_schema")), ("json_schema", body(&spec_fields))]);
            let constraint = chat(&body(&[("response_format", answer)])).unwrap().unwrap();
            assert_eq!(constraint.get("kind").and_then(Value::as_str), Some("json_schema"));
            assert_eq!(constraint.get("spec").and_then(Value::as_str).unwrap(), compact(&v(SCHEMA)).unwrap());
        }
    }

    #[test]
    fn bad_shapes() {
        for value in [
            r#""json""#,
            r#"{"type": "xml"}"#,
            r#"{"type": "json_object", "schema": {}}"#,
            r#"{"type": "json_schema"}"#,
            r#"{"type": "json_schema", "json_schema": {"schema": []}}"#,
            r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object"}, "extra": 1}}"#,
        ] {
            let error = chat(&body(&[("response_format", v(value))])).unwrap_err();
            assert_eq!((error.status, error.param.as_deref()), (400, Some("response_format")), "{value}");
        }
        let error =
            response_format(Some(&v(r#"{"type": "json_object"}"#)), "completion", "response_format").unwrap_err();
        assert_eq!(error.message, "response_format is supported by chat completions only.");
        let error = response_format(Some(&v(r#"{"type": "xml"}"#)), "chat", "text.format").unwrap_err();
        assert_eq!(
            (error.message.as_str(), error.param.as_deref()),
            ("text.format type must be text, json_object, json_schema, or triggered_suffix.", Some("text.format"))
        );
    }

    #[test]
    fn refused_keywords_name_the_keyword() {
        for (keyword, value) in [
            ("allOf", r#"[{"type": "object"}]"#),
            ("oneOf", r#"[{"type": "string"}]"#),
            ("not", "{}"),
            ("if", "{}"),
            ("patternProperties", "{}"),
            ("uniqueItems", "true"),
            ("multipleOf", "2"),
            ("minProperties", "1"),
            ("contains", "{}"),
            ("propertyNames", "{}"),
        ] {
            let schema = v(&format!(
                r#"{{"type": "object", "properties": {{"a": {{"type": "array", "{keyword}": {value}}}}}}}"#
            ));
            let error = answer_request(&schema).unwrap_err();
            assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_keyword")), "{keyword}");
            assert!(error.message.contains(keyword));
        }
    }

    #[test]
    fn impossible_schemas() {
        for schema in [
            r#"{"type": "array", "minItems": 3, "maxItems": 1}"#,
            r#"{"enum": []}"#,
            r#"{"type": "string", "minLength": 4, "maxLength": 2}"#,
        ] {
            assert_eq!(answer_request(&v(schema)).unwrap_err().status, 400, "{schema}");
        }
    }

    #[test]
    fn auto_without_strict_tools_has_no_constraint() {
        let tools = v(TOOLS);
        let loose = Value::List(vec![tools.as_list().unwrap()[1].clone()]);
        assert!(chat(&body(&[("tools", loose)])).unwrap().is_none());
        assert!(chat(&body(&[("tools", tools), ("tool_choice", Value::str("none"))])).unwrap().is_none());
    }

    #[test]
    fn auto_with_a_strict_tool() {
        let whole = tag(chat(&body(&[("tools", v(TOOLS))])).unwrap());
        assert_eq!(kind(&whole), "sequence");
        let (fmt, more) = (at(&whole, &["elements", "0"]), at(&whole, &["elements", "1"]));
        assert_eq!(kind(more), "star");
        assert_eq!(kind(fmt), "triggered_tags");
        assert_eq!(dumps(at(fmt, &["triggers"])), r#"["<tool_call>"]"#);
        assert!(matches!(fmt.get("stop_after_first"), Some(Value::Bool(true))));
        let single = tag(chat(&body(&[("tools", v(TOOLS)), ("parallel_tool_calls", Value::Bool(false))])).unwrap());
        assert_eq!(kind(&single), "triggered_tags");
        let (strict, loose) = (at(fmt, &["tags", "0"]), at(fmt, &["tags", "1"]));
        assert_eq!(at(strict, &["begin"]).as_str(), Some("<tool_call>\n<function=get_weather>\n"));
        assert_eq!(at(strict, &["end"]).as_str(), Some("</function>\n</tool_call>"));
        let city = at(strict, &["content", "elements", "0"]);
        let expected = v(r#"{"type": "tag", "begin": "<parameter=city>\n",
            "content": {"type": "any_text", "excludes": ["</parameter>"]}, "end": "\n</parameter>\n"}"#);
        assert_eq!(dumps(city), dumps(&expected));
        let unit = at(strict, &["content", "elements", "1", "elements", "1"]);
        let expected = v(
            r#"{"type": "or", "elements": [{"type": "const_string", "value": "c"}, {"type": "const_string", "value": "f"}]}"#,
        );
        assert_eq!(dumps(unit), dumps(&expected));
        let days = at(strict, &["content", "elements", "2"]);
        assert_eq!(kind(days), "optional");
        assert_eq!(kind(at(days, &["content", "elements", "1"])), "json_schema");
        assert_eq!(kind(loose), "tag");
    }

    #[test]
    fn required_and_named() {
        let required = tag(chat(&body(&[("tools", v(TOOLS)), ("tool_choice", Value::str("required"))])).unwrap());
        assert_eq!(kind(&required), "sequence");
        assert_eq!(kind(at(&required, &["elements", "0"])), "or");
        let one = tag(chat(&body(&[
            ("tools", v(TOOLS)),
            ("tool_choice", Value::str("required")),
            ("parallel_tool_calls", Value::Bool(false)),
        ]))
        .unwrap());
        assert_eq!(kind(&one), "or");
        for name in ["get_weather", "search"] {
            let choice = v(&format!(r#"{{"type": "function", "function": {{"name": "{name}"}}}}"#));
            let named = tag(chat(&body(&[("tools", v(TOOLS)), ("tool_choice", choice)])).unwrap());
            assert_eq!(at(&named, &["begin"]).as_str(), Some(format!("<tool_call>\n<function={name}>\n").as_str()));
        }
    }

    #[test]
    fn response_format_with_tools() {
        let fmt =
            tag(chat(&body(&[("tools", v(TOOLS)), ("response_format", v(r#"{"type": "json_object"}"#))])).unwrap());
        assert_eq!(kind(&fmt), "or");
        assert_eq!(kind(at(&fmt, &["elements", "0"])), "json_schema");
    }

    #[test]
    fn strict_string_keywords_have_a_grammar() {
        let tools = v(r#"[{"type": "function", "function": {"name": "f", "strict": true, "parameters": {
            "type": "object", "properties": {"a": {"type": "string", "maxLength": 4}}}}}]"#);
        let grammar = spec(&chat(&body(&[("tools", tools)])).unwrap());
        assert!(dumps(&grammar).contains(r#"{"type": "regex", "pattern": "(?:[^\\n\\r<]{0,4})\\n"}"#), "{}", dumps(&grammar));
    }

    const TAG_FORMS: [Option<&str>; 3] = [None, Some("hy4"), Some("deepseekv41")];

    fn referenced(count: usize, target: Value) -> Value {
        let names: Vec<_> = (0..count).map(|i| format!("p{i}")).collect();
        let properties: Dict = names.iter().map(|k| (k.clone(), v(r##"{"$ref":"#/$defs/a"}"##))).collect();
        Value::Dict(dict! {
            "type" => "object", "properties" => properties,
            "required" => names.into_iter().map(Value::str).collect::<Vec<_>>(),
            "$defs" => dict! {"a" => target},
        })
    }

    fn tag_spec(parameters: &Value, form: Option<&str>, choice: &str, parallel: bool) -> Result<String, ApiError> {
        let req = Value::Dict(dict! {
            "tools" => testing::strict_tool(parameters), "tool_choice" => choice, "parallel_tool_calls" => parallel,
        });
        let constraint = testing::chat_form(&req, form)?.unwrap();
        Ok(constraint.get("spec").unwrap().as_str().unwrap().to_owned())
    }

    fn check_limit(error: ApiError, param: &str, limit: &str) {
        assert_eq!(
            (error.status, error.code.as_deref(), error.param.as_deref()),
            (400, Some("constraint_limit"), Some(param)),
            "{}",
            error.message
        );
        assert!(error.message.contains(limit), "{limit}: {}", error.message);
    }

    #[test]
    fn emitted_schemas_keep_only_reachable_definitions() {
        let target = v(r##"{"type":"array","items":{"$ref":"#/definitions/b~1c~0"}}"##);
        for count in [2, 500] {
            let mut parameters = referenced(count, target.clone());
            let Value::Dict(root) = &mut parameters else { unreachable!() };
            let Value::Dict(defs) = root.get_mut("$defs").unwrap() else { unreachable!() };
            defs.insert("unused".into(), Value::Dict(dict! {"description" => "x".repeat(110 * 1024)}));
            defs.insert("n".into(), v(r#"{"type":"integer"}"#));
            root.insert("definitions".into(), v(r##"{"b/c~":{"$ref":"#/$defs/n"},"unused":true}"##));
            for form in TAG_FORMS {
                let spec = tag_spec(&parameters, form, "required", true).unwrap();
                assert!(!spec.contains("unused"));
                assert!(spec.len() < 512 * 1024, "{form:?}: {} bytes", spec.len());
                let copies = if form.is_none() { 2 } else { 1 };
                assert_eq!(spec.matches(r#""b/c~":"#).count(), count * copies);
                assert_eq!(spec.matches(r#""n":{"type":"integer"}"#).count(), count * copies);
            }
        }
    }

    #[test]
    fn emitted_schemas_do_not_follow_refs_in_literal_data() {
        let root = v(r##"{"$defs":{"unused":true},"properties":{"v":{"const":{"$ref":"#/$defs/unused"}}}}"##);
        let spec = tag_spec(&root, None, "required", false).unwrap();
        assert!(spec.contains(r##""const":{"$ref":"#/$defs/unused"}"##));
        assert!(!spec.contains(r#""$defs":"#));
    }

    #[test]
    fn emitted_schemas_charge_pattern_and_format_limits() {
        for (keyword, text, limit, at) in [
            ("pattern", "a", "MAX_PATTERNS", 64),
            ("pattern", "(abcdefghijklmnop){128}", "MAX_PATTERN_TOTAL_EXPANSION", 4),
            ("format", "ipv6", "MAX_FORMATS", 32),
        ] {
            let leaf = Value::Dict(dict! {"type" => "string", keyword => text});
            let target = Value::Dict(dict! {"type" => "array", "items" => leaf});
            for form in TAG_FORMS {
                assert!(tag_spec(&referenced(at, target.clone()), form, "required", false).is_ok());
                for count in [at + 1, 500] {
                    let result = tag_spec(&referenced(count, target.clone()), form, "required", false);
                    check_limit(result.expect_err("each schema must count"), "tools", limit);
                }
            }
        }
    }

    #[test]
    fn emitted_schemas_count_real_parallel_copies() {
        let target = v(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let parameters = referenced(17, target);
        for choice in ["auto", "required"] {
            let result = tag_spec(&parameters, None, choice, true);
            check_limit(result.expect_err("two copies of 17 formats"), "tools", "MAX_FORMATS");
            for form in [Some("hy4"), Some("deepseekv41")] {
                assert!(tag_spec(&parameters, form, choice, true).is_ok());
            }
        }
    }

    #[test]
    fn emitted_schemas_stop_at_the_spec_byte_limit() {
        let target = Value::Dict(dict! {"type" => "integer", "description" => "x".repeat(110 * 1024)});
        for count in [10, 500] {
            let parameters = referenced(count, target.clone());
            for form in TAG_FORMS {
                let result = tag_spec(&parameters, form, "required", true);
                check_limit(result.expect_err("oversized spec"), "tools", "kMaxSpecBytes");
            }
        }
        let parameters = referenced(5, target);
        for choice in ["auto", "required"] {
            assert!(tag_spec(&parameters, None, choice, false).is_ok());
            let result = tag_spec(&parameters, None, choice, true);
            check_limit(result.expect_err("oversized parallel spec"), "tools", "kMaxSpecBytes");
        }
    }

    #[test]
    fn emitted_schemas_check_enum_limits_before_finite_matching() {
        let values = vec![Value::Bool(false); grammar_limits::MAX_ENUM_VALUES + 1];
        let schema = Value::Dict(dict! {"type" => "integer", "enum" => values});
        check_limit(answer_request(&schema).unwrap_err(), FORMAT_FIELD, "MAX_ENUM_VALUES");
        check_limit(tool_request(&testing::wrap(&schema)).unwrap_err(), "tools", "MAX_ENUM_VALUES");
    }

    #[test]
    fn tag_limits_include_the_final_envelope_and_exact_json_escapes() {
        let build = |each: usize, tail: usize| {
            let desc = format!("雪\n{}", "x".repeat(each));
            let mut parameters = referenced(10, Value::Dict(dict! {"type" => "integer", "description" => desc}));
            let Value::Dict(root) = &mut parameters else { unreachable!() };
            let Some(Value::Dict(props)) = root.get_mut("properties") else { unreachable!() };
            let Some(Value::Dict(first)) = props.get_mut("p0") else { unreachable!() };
            first.insert("title".into(), Value::str("x".repeat(tail)));
            tag_spec(&parameters, None, "auto", false)
        };
        let room = MAX_SPEC_BYTES - build(0, 0).unwrap().len();
        assert_eq!(build(room / 10, room % 10).unwrap().len(), MAX_SPEC_BYTES);
        check_limit(build(room / 10, room % 10 + 1).unwrap_err(), "tools", "kMaxSpecBytes");
    }

    #[test]
    fn tag_limits_include_the_answer_and_all_selected_tools() {
        let target = v(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let tool = |name, count| {
            Value::Dict(dict! {
                "type" => "function", "function" => dict! {
                    "name" => name, "strict" => true, "parameters" => referenced(count, target.clone()),
                },
            })
        };
        let answer = dict! {"type" => "json_schema", "json_schema" => dict! {"schema" => target.clone()}};
        let mut request = dict! {
            "tools" => vec![tool("f", 17), tool("g", 15)], "parallel_tool_calls" => false, "response_format" => answer,
        };
        for form in TAG_FORMS {
            let result = testing::chat_form(&Value::Dict(request.clone()), form);
            check_limit(result.unwrap_err(), "tools", "MAX_FORMATS");
        }
        request.insert("tool_choice".into(), v(r#"{"type":"function","function":{"name":"f"}}"#));
        request.insert("parallel_tool_calls".into(), Value::Bool(true));
        assert!(chat(&Value::Dict(request)).unwrap().is_some());
    }

    #[test]
    fn emitted_budget_omits_an_answer_outside_the_call_grammar() {
        let target = v(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let parameters = referenced(32, target.clone());
        let request = Value::Dict(dict! {
            "tools" => testing::strict_tool(&parameters), "parallel_tool_calls" => false, "tool_choice" => "required",
            "response_format" => dict! {"type" => "json_schema", "json_schema" => dict! {"schema" => target}},
        });
        for form in TAG_FORMS {
            let constraint = testing::chat_form(&request, form).unwrap().unwrap();
            let spec = constraint.get("spec").and_then(Value::as_str).unwrap();
            assert_eq!(spec.matches(r#""pattern":"#).count(), 32);
        }
    }

    #[test]
    fn emitted_budget_includes_optional_parameter_wrappers() {
        let target = v(r#"{"type":"object","properties":{"a":{},"b":{},"c":{},"d":{},"e":{}}}"#);
        let parameters = merge(&referenced(100, target), &v(r#"{"required":[]}"#));
        for form in TAG_FORMS {
            // 100 optional parameters plus 500 optional properties in their separate schemas.
            let result = tag_spec(&parameters, form, "auto", false);
            check_limit(result.expect_err("600 optional properties"), "tools", "MAX_OPTIONAL_PROPERTIES_TOTAL");
        }
    }

    #[test]
    fn tag_limits_stop_before_building_later_parameters() {
        let mut parameters =
            referenced(10, Value::Dict(dict! {"type" => "integer", "description" => "x".repeat(110 * 1024)}));
        let Value::Dict(root) = &mut parameters else { unreachable!() };
        let Some(Value::Dict(props)) = root.get_mut("properties") else { unreachable!() };
        // The raw text rule would give constraint_keyword if construction reached this argument.
        props.insert("last".into(), v(r#"{"type":"string","pattern":"a<"}"#));
        for form in TAG_FORMS {
            let result = tag_spec(&parameters, form, "required", false);
            check_limit(result.expect_err("parameter limit"), "tools", "kMaxSpecBytes");
        }
    }

    #[test]
    fn definition_walk_keeps_shared_targets_once_and_terminates_on_cycles() {
        // Direct callers can skip check_schema, which rejects cycles on the request path.
        let root = v(r##"{"$defs":{"z":{"$ref":"#/$defs/a"},"a":{"type":"object",
            "properties":{"x":{"$ref":"#/$defs/z"}}},"skip":true}}"##);
        let schema = v(r##"{"anyOf":[{"$ref":"#/$defs/a/properties/x"},
            {"type":"array","prefixItems":[{"$ref":"#/$defs/z"}],"items":true}]}"##);
        let sub = parameter_schema(&schema, &root);
        let defs = sub.get("$defs").unwrap().as_dict().unwrap();
        assert_eq!(defs.keys().map(String::as_str).collect::<Vec<_>>(), ["z", "a"]);
    }

    #[test]
    fn parameter_schema_ignores_non_local_references() {
        let root = v(r#"{"$defs":{"a":{"type":"integer"}},"definitions":{"b":{"type":"boolean"}}}"#);
        for reference in ["xx$defs/a", "http://example.com/$defs/a", "yydefinitions/b", "#$defs/a"] {
            let schema = Value::Dict(dict! {"$ref" => reference});
            let sub = parameter_schema(&schema, &root);
            assert!(sub.get("$defs").is_none(), "non-local ref pulled $defs: {reference}");
            assert!(sub.get("definitions").is_none(), "non-local ref pulled definitions: {reference}");
        }
    }

    #[test]
    fn spec_budget_matches_serialized_constraint_across_all_forms() {
        let mk_tool = |name: &str, strict: bool, empty: bool| {
            let params = if empty {
                v(r#"{"type":"object","properties":{}}"#)
            } else {
                v(r#"{"type":"object","properties":{"n":{"type":"integer","description":"雪\n1"}},"required":["n"]}"#)
            };
            Value::Dict(dict! {
                "type" => "function",
                "function" => dict! {"name" => name, "strict" => strict, "parameters" => params},
            })
        };
        let tool_sets = vec![
            vec![mk_tool("t0", true, false)],
            vec![mk_tool("t0", true, true), mk_tool("t1", false, false)],
            vec![mk_tool("t0", true, false), mk_tool("t1", true, true)],
            vec![mk_tool("t0", true, false), mk_tool("t1", false, false), mk_tool("t2", false, false)],
            vec![
                mk_tool("t0", true, false),
                mk_tool("t1", true, false),
                mk_tool("t2", false, false),
                mk_tool("t3", false, false),
            ],
        ];
        let ans_schema = v(r#"{"type":"object","properties":{"ip":{"type":"string","format":"ipv6","title":"雪"}},"additionalProperties":false}"#);
        let answers: Vec<(Option<Value>, Option<Answer>)> = vec![
            (None, None),
            (Some(v(r#"{"type":"json_object"}"#)), Some(Answer::JsonObject)),
            (
                Some(Value::Dict(dict! {
                    "type" => "json_schema",
                    "json_schema" => dict! {"name" => "a", "schema" => ans_schema.clone()},
                })),
                Some(Answer::JsonSchema(ans_schema)),
            ),
        ];
        let choices = [
            (ChoiceKind::Auto, Value::str("auto")),
            (ChoiceKind::Required, Value::str("required")),
            (ChoiceKind::Named, v(r#"{"type":"function","function":{"name":"t0"}}"#)),
        ];
        let forms = [
            (CallForm::Qwen, None),
            (CallForm::Hy4, Some("hy4")),
            (CallForm::DeepSeekV41, Some("deepseekv41")),
            (CallForm::NemoChonk, Some("nemochonk")),
        ];
        for (call_form, form_name) in forms {
            for (kind, choice_val) in &choices {
                for parallel in [false, true] {
                    for (ans_json, ans_val) in &answers {
                        for tools in &tool_sets {
                            let mut req = dict! {
                                "tools" => tools.clone(),
                                "tool_choice" => choice_val.clone(),
                                "parallel_tool_calls" => parallel,
                            };
                            if let Some(rf) = ans_json {
                                req.insert("response_format".into(), rf.clone());
                            }
                            let built = testing::chat_form(&Value::Dict(req), form_name).unwrap().unwrap();
                            let actual_len = built.get("spec").unwrap().as_str().unwrap().len();
                            let answer_bytes = if *kind == ChoiceKind::Auto {
                                ans_val.as_ref().map(|a| answer_format_bytes(a).unwrap())
                            } else {
                                None
                            };
                            // Build SpecBudget both directly and via promote_to_strict from all-loose.
                            let mut direct = SpecBudget::new(call_form, *kind, parallel, answer_bytes);
                            let mut promoted = SpecBudget::new(call_form, *kind, parallel, answer_bytes);
                            let selected: Vec<&Value> = tools
                                .iter()
                                .filter(|t| *kind != ChoiceKind::Named || function_name(t) == "t0")
                                .collect();
                            for tool in &selected {
                                promoted.add_loose(tool).unwrap();
                                if is_strict(tool) {
                                    let mut tags = TagBudget::default();
                                    let tag = call_format_for(call_form, tool, true, &mut tags).unwrap();
                                    direct.add_strict(&tag).unwrap();
                                } else {
                                    direct.add_loose(tool).unwrap();
                                }
                            }
                            for tool in &selected {
                                if is_strict(tool) {
                                    let mut tags = TagBudget::default();
                                    let tag = call_format_for(call_form, tool, true, &mut tags).unwrap();
                                    promoted.promote_to_strict(tool, &tag).unwrap();
                                }
                            }
                            assert_eq!(
                                direct.spec_bytes().unwrap(),
                                actual_len,
                                "direct mismatch: {call_form:?} {kind:?} parallel={parallel} ans={} tools={}",
                                ans_val.is_some(),
                                tools.len()
                            );
                            assert_eq!(
                                promoted.spec_bytes().unwrap(),
                                actual_len,
                                "promoted mismatch: {call_form:?} {kind:?} parallel={parallel} ans={} tools={}",
                                ans_val.is_some(),
                                tools.len()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn refs_keep_definitions() {
        let tools = v(r##"[{"type": "function", "function": {"name": "f", "strict": true, "parameters": {
            "type": "object", "$defs": {"p": {"type": "object", "properties": {"x": {"type": "integer"}}}},
            "properties": {"a": {"$ref": "#/$defs/p"}}, "required": ["a"]}}}]"##);
        let fmt = tag(chat(&body(&[("tools", tools)])).unwrap());
        let value = at(&fmt, &["elements", "0", "tags", "0", "content", "elements", "0", "elements", "1"]);
        assert_eq!(at(value, &["json_schema", "$defs", "p", "properties", "x", "type"]).as_str(), Some("integer"));
    }

    fn strict_refused(parameters: &Value, code: &str, word: &str) {
        let error = tool_request(parameters).unwrap_err();
        assert_eq!((error.status, error.code.as_deref()), (400, Some(code)), "{}", error.message);
        assert!(error.message.contains(word), "{word} not in {}", error.message);
    }

    #[test]
    fn strict_review_repros_are_refused() {
        strict_refused(
            &v(r#"{"type": "object", "properties": {"x": false}, "required": ["x"], "additionalProperties": false}"#),
            "constraint_impossible",
            "false",
        );
        strict_refused(&merge(&v(BASE), &v(r#"{"const": {"x": 1}}"#)), "constraint_keyword", "const");
        strict_refused(
            &merge(&v(BASE), &v(r#"{"anyOf": [{"properties": {"x": {"const": 1}}}]}"#)),
            "constraint_keyword",
            "anyOf",
        );
    }

    #[test]
    fn every_root_keyword_that_is_not_encoded_is_refused() {
        for (keyword, value) in v(STRICT_REFUSED_ROOT).as_dict().unwrap() {
            let schema = merge(&v(BASE), &Value::Dict([(keyword.clone(), value.clone())].into_iter().collect()));
            strict_refused(&schema, "constraint_keyword", keyword);
        }
    }

    #[test]
    fn strict_root_refusals() {
        let base = v(BASE);
        let beside = Value::Dict(crate::dict! {
            "$ref" => "#/$defs/P", "$defs" => Value::Dict(crate::dict! {"P" => base}), "const" => v(r#"{"x": 1}"#),
        });
        strict_refused(&beside, "constraint_keyword", "const");
        strict_refused(&v(r##"{"$ref": "#/$defs/N", "$defs": {"N": false}}"##), "constraint_impossible", "false");
        strict_refused(
            &v(r##"{"$ref": "#/$defs/S", "$defs": {"S": {"type": "string"}}}"##),
            "constraint_impossible",
            "object",
        );
        strict_refused(
            &v(
                r##"{"type": "object", "properties": {"x": {"$ref": "#/$defs/N"}}, "required": ["x"], "$defs": {"N": false}}"##,
            ),
            "constraint_impossible",
            "false",
        );
        strict_refused(
            &v(r##"{"type": "object", "properties": {"w": {"type": "integer"}, "x": {"type": "object",
                "properties": {"w": {"type": "string"}, "z": {"$ref": "#/properties/w"}}}}}"##),
            "constraint_keyword",
            "$ref",
        );
    }

    #[test]
    fn a_false_parameter_that_is_not_required_is_never_emitted() {
        let fmt =
            tag(tool_request(&v(r#"{"type": "object", "properties": {"x": false, "y": {"type": "integer"}}}"#))
                .unwrap());
        let elements = at(&fmt, &["elements", "0", "content", "elements"]).as_list().unwrap();
        assert_eq!(elements.len(), 1);
        assert_eq!(at(&elements[0], &["content", "elements", "0", "value"]).as_str(), Some("<parameter=y>\n"));
        let empty = tag(tool_request(&v(r#"{"type": "object", "properties": {}}"#)).unwrap());
        assert_eq!(dumps(at(&empty, &["elements", "0", "content"])), r#"{"type": "const_string", "value": ""}"#);
    }

    #[test]
    fn engine_refusals() {
        assert_eq!(
            engine_refusal(Some("constraint_compile: the schema does not compile to a grammar")),
            Some("The response format or strict tool schema does not compile to a grammar.")
        );
        assert_eq!(engine_refusal(Some("all sequence slots are in use")), None);
        assert_eq!(engine_refusal(None), None);
        let busy = "constraint_busy: the grammar compile queue is full (kCompileQueue = 8)";
        assert!(engine_refusal(Some(busy)).unwrap().contains("Retry"));
        assert_eq!(
            (refusal_status(Some(busy)), refusal_status(Some("constraint_compile: x")), refusal_status(None)),
            (503, 400, 400)
        );
        assert!(pending(Some("constraint_pending: compiling")) && !pending(Some("constraint_busy")) && !pending(None));
        let limit = "constraint_limit: the grammar compile exceeds kHelperDeadlineMs = 5000";
        assert!(engine_refusal(Some(limit)).unwrap().contains("(5 s)"));
        const { assert!(0.0 < COMPILE_POLL_SECONDS && COMPILE_POLL_SECONDS <= 0.05 && COMPILE_WAIT_SECONDS >= 60.0) };
    }

    #[test]
    fn a_repeated_request_gets_the_constraint_of_the_first_one() {
        let loose = crate::validation::validate_tools(&v(TOOLS)).unwrap();
        let mut strict = loose.clone();
        for tool in &mut strict {
            let Value::Dict(tool) = tool else { unreachable!() };
            let Some(Value::Dict(function)) = tool.get_mut("function") else { unreachable!() };
            function.insert("strict".into(), Value::Bool(true));
        }
        let name = function_name(&loose[0]);
        let choices = [r#""auto""#, r#""none""#, r#""required""#, &format!(r#"{{"function": {{"name": "{name}"}}}}"#)];
        let formats = [
            r#"{}"#,
            r#"{"response_format": null}"#,
            r#"{"response_format": {"type": "text"}}"#,
            r#"{"response_format": {"type": "json_object"}}"#,
            r#"{"response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}}}"#,
            r#"{"response_format": {"type": "wrong"}}"#,
        ];
        for _ in 0..3 {
            for (tools, choice, format) in
                [&loose, &strict].into_iter().flat_map(|tools| choices.iter().flat_map(move |c| formats.map(|f| (tools, c, f))))
            {
                for (parallel, form) in [(true, None), (false, None), (true, Some("hy4")), (true, Some("nemochonk"))] {
                    let (body, choice) = (v(format), v(choice));
                    let body = body.as_dict().unwrap();
                    let format = body.get("response_format");
                    let expected = build_constraint(format, tools, enforced(tools), &choice, ("chat", parallel, "field", form));
                    let got = constraint(body, "chat", tools, &choice, parallel, "field", form);
                    assert_eq!(format!("{got:?}"), format!("{expected:?}"));
                }
            }
        }
    }

    /// The implicit call syntax reads the names of the tools, their order and parallel only.
    #[test]
    fn a_repeated_implicit_call_syntax_follows_the_names_of_the_tools() {
        let tools = |names: &[&str], properties: &str| -> Vec<Value> {
            let tool = |name: &&str| {
                v(&format!(
                    r#"{{"type": "function", "function": {{"name": "{name}", "parameters": {{"type": "object", "properties": {properties}}}}}}}"#
                ))
            };
            names.iter().map(tool).collect()
        };
        let none = Dict::new();
        let auto = Value::str("auto");
        let mut specs = HashSet::new();
        for _ in 0..3 {
            for names in [&["read", "ls"][..], &["ls", "read"], &["read"], &["read", "ls", "run"], &["readls"]] {
                for (properties, parallel) in [("{}", true), (r#"{"a": {"type": "integer"}}"#, true), ("{}", false)] {
                    let tools = tools(names, properties);
                    let options = ("chat", parallel, "field", Some("nemochonk"));
                    let expected = build_constraint(None, &tools, false, &auto, options).unwrap();
                    let got = constraint(&none, "chat", &tools, &auto, parallel, "field", Some("nemochonk")).unwrap();
                    assert!(got.as_ref().is_some_and(implicit::is_implicit));
                    assert_eq!(format!("{got:?}"), format!("{expected:?}"));
                    specs.insert(format!("{got:?}"));
                }
                // Only a chat has calls.
                let prompt = constraint(&none, "completion", &tools(names, "{}"), &auto, true, "field", Some("nemochonk"));
                assert!(prompt.unwrap().is_none());
            }
        }
        assert_eq!(specs.len(), 5 * 2, "one for each list of names and each value of parallel");
    }

    /// The other tests use these caches at the same time and can remove an entry, so one hit in many rounds is enough.
    #[test]
    fn a_schema_and_a_list_of_tool_names_are_computed_twice_at_most() {
        let schema = v(r#"{"name": "kept", "schema": {"type": "object", "properties": {"kept": {"type": "null"}}}}"#);
        let format = Value::Dict(dict! {"type" => "json_schema", "json_schema" => schema.clone()});
        let input = [std::slice::from_ref(&schema)];
        let tools = [v(r#"{"type": "function", "function": {"name": "kept", "parameters": {}}}"#)];
        let names = [Value::str("kept")];
        let options = format!("{:?}", ("chat", true, "field", Some("nemochonk")));
        let auto = Value::str("auto");
        let missed = |hit: Result<_, ()>| hit.is_err();
        assert!(!(0..100).all(|_| {
            for field in [FORMAT_FIELD, "text.format"] {
                response_format(Some(&format), "chat", field).unwrap();
            }
            missed(SCHEMAS.get_or_compute("", &input, value_bytes, || Err(())).map(drop))
        }));
        assert!(!(0..100).all(|_| {
            for _ in 0..2 {
                constraint(&Dict::new(), "chat", &tools, &auto, true, "field", Some("nemochonk")).unwrap();
            }
            missed(implicit::CALLS.get_or_compute(&options, &[&names], |_| 0, || Err(())).map(drop))
        }));
    }

    #[test]
    fn a_repeated_answer_schema_equals_the_checked_schema_and_an_error_names_its_own_field() {
        let formats = [
            r#"{"name": "a", "schema": {"type": "object", "properties": {"x": {"type": "string"}, "y": {"type": "null"}}}}"#,
            r#"{"name": "a", "schema": {"type": "object", "properties": {"y": {"type": "null"}, "x": {"type": "string"}}}}"#,
            r#"{"name": "a", "schema": {"oneOf": [{"type": "string"}, {"type": "integer"}]}}"#,
            r#"{"name": "a", "schema": {"type": "integer", "minimum": 1}}"#,
            r#"{"name": "a", "schema": {"type": "integer", "minimum": 1.0}}"#,
            r#"{"name": "a", "schema": {"type": "string", "pattern": "(?=a)b"}}"#,
            r#"{"name": 1, "schema": {"type": "string"}}"#,
            r#"{"name": "a", "schema": {"not": {}}}"#,
            r#"{}"#,
        ];
        let mut errors = 0;
        for _ in 0..3 {
            for (format, field) in formats.iter().flat_map(|format| [FORMAT_FIELD, "text.format"].map(|f| (format, f))) {
                let schema = v(format);
                let value = Value::Dict(dict! {"type" => "json_schema", "json_schema" => schema.clone()});
                match (response_format(Some(&value), "chat", field), answer_schema(schema.as_dict().unwrap(), field)) {
                    (Ok(Some(Answer::JsonSchema(got))), Ok(expected)) => {
                        assert_eq!(format!("{got:?}"), format!("{expected:?}"));
                    }
                    (Err(got), Err(expected)) => {
                        errors += 1;
                        assert_eq!(format!("{got:?}"), format!("{expected:?}"));
                        assert!(got.message.contains(field) || got.param.as_deref() == Some(field), "{got:?}");
                    }
                    other => panic!("{format}: {other:?}"),
                }
            }
        }
        assert_eq!(errors, 3 * 2 * 3, "three formats have an error");
    }

    #[test]
    fn engine_constraint_has_the_phase() {
        let mut request = Request::new("chat", "crucible", 1, 0);
        assert!(engine_constraint(&request).is_none());
        request.constraint = Some(Value::Dict(crate::dict! {"kind" => "json_object", "spec" => ""}));
        request.enable_thinking = true;
        assert_eq!(
            dumps(&engine_constraint(&request).unwrap()),
            r#"{"kind": "json_object", "spec": "", "reasoning": 1}"#
        );
        request.enable_thinking = false;
        assert_eq!(
            dumps(&engine_constraint(&request).unwrap()),
            r#"{"kind": "json_object", "spec": "", "reasoning": 0}"#
        );
    }

    #[test]
    fn violation_needs_the_grammar_and_strict_tools_only() {
        let mut request = Request::new("chat", "crucible", 1, 0);
        request.tools = crate::validation::validate_tools(&v(TOOLS)).unwrap();
        request.tool_choice = Value::str("auto");
        assert!(!violation(&request));
        request.constraint = Some(Value::Dict(Dict::new()));
        assert!(!violation(&request));
        request.tool_choice = v(r#"{"type": "function", "function": {"name": "get_weather"}}"#);
        assert!(violation(&request));
        request.tool_choice = Value::str("none");
        assert!(!violation(&request));
        assert!(enforced(&request.tools));
    }

    #[test]
    fn a_limit_of_the_grammar_node_cap_names_the_field() {
        let props: Vec<String> = (0..=MAX_GRAMMAR_SCHEMA_NODES / 2).map(|i| format!(r#""p{i}":true"#)).collect();
        let schema = v(&format!(r#"{{"type": "object", "properties": {{{}}}}}"#, props.join(",")));
        let error = answer_request(&schema).unwrap_err();
        assert_eq!(
            (error.code.as_deref(), error.param.as_deref()),
            (Some("constraint_limit"), Some("response_format"))
        );
        assert!(error.message.contains("MAX_GRAMMAR_SCHEMA_NODES = 4096"), "{}", error.message);
    }
}

#[cfg(test)]
mod compact_spec_tests {
    use super::*;

    #[test]
    fn the_limit_holds_for_the_last_byte_and_a_bad_number_is_the_first_fault() {
        // ["...",1.5] has 8 bytes around the text.
        let spec = |bytes: usize, last: f64| Value::List(vec![Value::str("a".repeat(bytes - 8)), Value::Float(last)]);
        let at_limit = spec(MAX_SPEC_BYTES, 1.5);
        let text = compact_spec(&at_limit, "tools").unwrap();
        assert_eq!((text.len(), &text), (MAX_SPEC_BYTES, &compact(&at_limit).unwrap()));
        let fault = |spec: &Value| compact_spec(spec, "tools").unwrap_err().message;
        assert_eq!(fault(&spec(MAX_SPEC_BYTES + 1, 1.5)), spec_limit("tools").message);
        let not_compliant = compact(&Value::Float(f64::NAN)).unwrap_err().message;
        for bytes in [100, 2 * MAX_SPEC_BYTES] {
            assert_eq!(fault(&spec(bytes, f64::NAN)), not_compliant);
        }
    }
}

/// The string keywords of a raw text parameter and a union at the root of a strict tool.
#[cfg(test)]
mod raw_string_tests {
    use super::schema_exact::BUILTIN_FORMATS;
    use super::testing::{chat_form, spec, strict_tool, tool_request, v, wrap};
    use super::*;
    use crucible_chat::pyjson::dumps;
    use crucible_chat::tools::hy4::ARG_VALUE_END;

    /// The three forms that hold a string as raw text.
    const TAG_FORMS: [Option<&str>; 3] = [None, Some("hy4"), Some("deepseekv41")];

    fn call(parameters: &Value, form: Option<&str>) -> Result<Value, ApiError> {
        let body = Value::Dict(
            dict! {"tools" => strict_tool(parameters), "tool_choice" => "required", "parallel_tool_calls" => false},
        );
        chat_form(&body, form).map(|constraint| spec(&constraint))
    }

    /// Every dict of a spec whose type is `kind`.
    fn formats<'a>(node: &'a Value, kind: &str, out: &mut Vec<&'a Value>) {
        match node {
            Value::Dict(d) => {
                if d.get("type").and_then(Value::as_str) == Some(kind) {
                    out.push(node);
                }
                d.values().for_each(|x| formats(x, kind, out));
            }
            Value::List(items) => items.iter().for_each(|x| formats(x, kind, out)),
            _ => {}
        }
    }

    fn regexes(parameters: &Value, form: Option<&str>) -> Vec<String> {
        let spec = call(parameters, form).unwrap_or_else(|e| panic!("{parameters:?}: {}", e.message));
        let mut found = vec![];
        formats(&spec, "regex", &mut found);
        let end = format!("){}", if form.is_none() { r"\n" } else { "<" });
        found
            .iter()
            .map(|d| d.get("pattern").and_then(Value::as_str).expect("a pattern"))
            .map(|p| {
                p.strip_prefix("(?:").and_then(|p| p.strip_suffix(&end)).expect("a group and the next character").into()
            })
            .collect()
    }

    fn regex(node: &str) -> String {
        let mut all: Vec<String> = TAG_FORMS.iter().flat_map(|form| regexes(&wrap(&v(node)), *form)).collect();
        all.dedup();
        assert_eq!(all.len(), 1, "one regex for the three forms: {node}: {all:?}");
        all.remove(0)
    }

    #[test]
    fn raw_text_takes_length_bounds() {
        for (bounds, expected) in [
            (r#""maxLength": 4"#, r"[^\n\r<]{0,4}"),
            (r#""minLength": 2"#, r"[^\n\r<]{2,}"),
            (r#""minLength": 2, "maxLength": 9"#, r"[^\n\r<]{2,9}"),
            (r#""minLength": 1, "format": "made-up""#, r"[^\n\r<]{1,}"),
        ] {
            assert_eq!(regex(&format!(r#"{{"type": "string", {bounds}}}"#)), expected);
        }
    }

    #[test]
    fn raw_text_takes_patterns_that_cannot_write_a_tag() {
        for (pattern, expected) in [
            ("^[a-z]+-[0-9]{2}$", "^[a-z]+-[0-9]{2}$"),
            (r"a.c", r"a[^\n\r<]c"),
            (r"a\.c", r"a\.c"),
            (r"[^/-]+", r"[^\n\r<\u{2F}\u{2D}]+"),
            (r"[ -~]", r"[\u{20}-\u{3B}\u{3D}-\u{7E}]"),
            (r"[\w.-]+@\S", r"[0-9A-Z\u{5F}a-z\u{2E}\u{2D}]+@[^\s<\n\r]"),
            (r"(?:ab|cd)?", r"(?:ab|cd)?"),
            (r"(?<year>\d{4})", r"(?:\d{4})"),
            (r"(?P<year>\d{4})", r"(?:\d{4})"),
        ] {
            assert_eq!(
                regex(&dumps(&Value::Dict(dict! {"type" => "string", "pattern" => pattern}))),
                expected,
                "{pattern}"
            );
        }
    }

    #[test]
    fn raw_text_keeps_caret_positive_classes_from_inverting() {
        for (pattern, expected) in [
            (r"[\^b]+", r"[b\u{5E}]+"),
            (r"[\^]", r"\^"),
            (r"[\^]+", r"\^+"),
            (r"[\^\^]", r"\^"),
            (r"[\^-a]", r"[\u{5F}-a\u{5E}]"),
            (r"^[\^~]?[0-9]+\.[0-9]+\.[0-9]+$", r"^[\u{7E}\u{5E}]?[0-9]+\.[0-9]+\.[0-9]+$"),
        ] {
            assert_eq!(
                regex(&dumps(&Value::Dict(dict! {"type" => "string", "pattern" => pattern}))),
                expected,
                "{pattern}"
            );
        }
    }

    #[test]
    fn raw_text_refuses_non_ascii_repeats_and_reversed_ranges() {
        for pattern in ["a{\u{0663}}", "a{1,\u{0663}}", "a{\u{0661},2}", "[a-Z]", "[^a-Z]", r"[\^-A]"] {
            let parameters = wrap(&Value::Dict(dict! {"type" => "string", "pattern" => pattern}));
            for form in TAG_FORMS {
                let error = call(&parameters, form).expect_err(pattern);
                assert_eq!(
                    (error.status, error.code.as_deref(), error.param.as_deref()),
                    (400, Some("constraint_keyword"), Some("tools")),
                    "{pattern} {form:?}: {}",
                    error.message
                );
                assert!(error.message.contains("pattern"), "{}", error.message);
            }
            // responses_strict::strict_default must not promote these to strict:true.
            let mut chat = Value::Dict(dict! {
                "tools" => vec![Value::Dict(dict! {
                    "type" => "function",
                    "function" => dict! {"name" => "f", "parameters" => parameters}
                })]
            });
            crate::responses_strict::strict_default(&mut chat, true, None);
            let strict = chat
                .get("tools")
                .and_then(Value::as_list)
                .and_then(|t| t[0].get("function"))
                .and_then(|f| f.get("strict"));
            assert!(matches!(strict, Some(Value::Bool(false))), "strict_default promoted {pattern}: {strict:?}");
        }
    }

    #[test]
    fn a_pattern_that_needs_an_angle_bracket_or_a_flag_is_refused() {
        for pattern in ["a<b", r"a\<b", "[a<]", "</parameter>", "(?i)abc"] {
            let parameters = wrap(&Value::Dict(dict! {"type" => "string", "pattern" => pattern}));
            for form in TAG_FORMS {
                let error = call(&parameters, form).expect_err(pattern);
                assert_eq!(
                    (error.status, error.code.as_deref(), error.param.as_deref()),
                    (400, Some("constraint_keyword"), Some("tools"))
                );
                assert!(error.message.contains("pattern"), "{}", error.message);
            }
        }
    }

    #[test]
    fn raw_text_takes_every_builtin_format() {
        for format in BUILTIN_FORMATS {
            let pattern = regex(&format!(r#"{{"type": "string", "format": "{format}"}}"#));
            assert!(!pattern.contains('<') && !pattern.starts_with('^') && !pattern.ends_with('$'), "{format}: {pattern}");
        }
        // A format that the server does not know is an annotation.
        for form in TAG_FORMS {
            assert!(regexes(&wrap(&v(r#"{"type": "string", "format": "made-up"}"#)), form).is_empty());
        }
    }

    /// The engine keeps a bounded repetition as one counted edge only when the regex has the character after it.
    #[test]
    fn a_regex_reads_the_first_character_of_the_end_tag() {
        let argument = |node: &str, form| {
            let spec = call(&wrap(&v(node)), form).unwrap_or_else(|e| panic!("{node}: {}", e.message));
            let mut all = vec![];
            formats(&spec, "sequence", &mut all);
            let own = |d: &&Value| {
                let first = d.get("elements").and_then(|e| e.as_list()?.first()?.get("value")?.as_str());
                first.is_some_and(|begin| begin.contains('x'))
            };
            let found = all.into_iter().find(own).expect("the argument");
            found.get("elements").and_then(Value::as_list).expect("elements")[1..].iter().map(dumps).collect::<Vec<_>>()
        };
        for (form, next, rest, end) in [
            (None, r"\\n", "</parameter>\\n", "\\n</parameter>\\n"),
            (Some("hy4"), "<", &ARG_VALUE_END[1..], ARG_VALUE_END),
            (Some("deepseekv41"), "<", "/｜DSML｜ parameter>\\n", "</｜DSML｜ parameter>\\n"),
        ] {
            let text = |value: &str| format!(r#"{{"type": "const_string", "value": "{value}"}}"#);
            assert_eq!(
                argument(r#"{"type": "string", "maxLength": 4}"#, form),
                [format!(r#"{{"type": "regex", "pattern": "(?:[^\\n\\r<]{{0,4}}){next}"}}"#), text(rest)]
            );
            // Without a regex the end tag stays whole.
            assert_eq!(argument(r#"{"type": "string", "enum": ["a"]}"#, form), [text("a"), text(end)]);
        }
    }

    #[test]
    fn raw_text_takes_a_union_of_strings() {
        let node = v(
            r##"{"anyOf": [{"type": "string", "enum": ["auto", "none"]}, {"$ref": "#/$defs/Id"}, {"type": "string", "format": "date"}]}"##,
        );
        let mut parameters = wrap(&node);
        if let Value::Dict(d) = &mut parameters {
            d.insert("$defs".into(), v(r#"{"Id": {"type": "string", "pattern": "id-[0-9]+"}}"#));
        }
        for form in TAG_FORMS {
            assert_eq!(regexes(&parameters, form).len(), 2, "{form:?}");
            let spec = call(&parameters, form).unwrap();
            let (mut choices, mut texts) = (vec![], vec![]);
            formats(&spec, "or", &mut choices);
            formats(&spec, "const_string", &mut texts);
            assert_eq!(choices.len(), 2, "the union and its enum");
            for text in ["auto", "none"] {
                let text = format!("{text}{}", if form.is_none() { "\n" } else { "<" });
                assert!(texts.iter().any(|t| t.get("value").and_then(Value::as_str) == Some(&text)), "{text:?}");
            }
        }
        // A branch that takes every text is the whole union, but the other branches keep their errors.
        let free = wrap(&v(r#"{"anyOf": [{"type": "string", "maxLength": 3}, {"type": "string"}]}"#));
        let plain = wrap(&v(r#"{"type": "string"}"#));
        let hidden = wrap(&v(r#"{"anyOf": [{"type": "string"}, {"type": "string", "pattern": "<"}]}"#));
        for form in TAG_FORMS {
            assert_eq!(dumps(&call(&free, form).unwrap()), dumps(&call(&plain, form).unwrap()));
            assert_eq!(call(&hidden, form).unwrap_err().code.as_deref(), Some("constraint_keyword"));
        }
    }

    const UNION: &str = r##"{"anyOf": [
    {"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}, "required": ["path"]},
    {"$ref": "#/$defs/Query"}, {"type": "object", "properties": {}}, false],
    "$defs": {"Query": {"type": "object", "properties": {"query": {"type": "string", "maxLength": 9}}, "required": ["query"],
                        "additionalProperties": false}}}"##;

    #[test]
    fn a_union_of_objects_at_the_root_has_one_sequence_for_each_branch() {
        let alone = [
            r#"{"type": "object", "properties": {"path": {"type": "string"}, "line": {"type": "integer"}}, "required": ["path"]}"#,
            r#"{"type": "object", "properties": {"query": {"type": "string", "maxLength": 9}}, "required": ["query"]}"#,
            r#"{"type": "object", "properties": {}}"#,
        ];
        for form in TAG_FORMS {
            // The arguments sit between the constant begin and end of the one call.
            let content = |parameters: &str| {
                let spec = call(&v(parameters), form).unwrap_or_else(|e| panic!("{form:?}: {}", e.message));
                let mut tags = vec![];
                formats(&spec, "tag", &mut tags);
                let call = tags.iter().find(|t| {
                    let begin = t.get("begin").and_then(Value::as_str).unwrap_or("");
                    begin.contains('f') && !begin.contains("calls") && t.get("content").is_some()
                });
                call.expect("a call tag").get("content").cloned().expect("content")
            };
            let expected: Vec<Value> = alone.iter().map(|p| content(p)).collect();
            assert_eq!(
                dumps(&content(UNION)),
                dumps(&Value::Dict(dict! {"type" => "or", "elements" => expected})),
                "{form:?}"
            );
        }
    }

    #[test]
    fn a_union_at_the_root_that_is_not_all_objects_is_refused() {
        for (parameters, code, text) in [
            (r#"{"anyOf": [{"type": "object", "properties": {}}, {"type": "string"}]}"#, "constraint_impossible", "object"),
            (r#"{"anyOf": [false, false]}"#, "constraint_impossible", "no finite value"),
            (r#"{"anyOf": [{"type": "object", "properties": {}}], "required": ["a"]}"#, "constraint_keyword", "anyOf"),
            (r#"{"anyOf": [{"const": {"a": 1}}, {"type": "object", "properties": {}}]}"#, "constraint_keyword", "const"),
            // The parser reads one type for each name: text and JSON need different readings of the same characters.
            (
                r#"{"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                       {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}]}"#,
                "constraint_keyword",
                "anyOf",
            ),
        ] {
            for form in TAG_FORMS {
                let error = call(&v(parameters), form).expect_err(parameters);
                assert_eq!(
                    (error.status, error.code.as_deref(), error.param.as_deref()),
                    (400, Some(code), Some("tools")),
                    "{parameters}: {}",
                    error.message
                );
                assert!(error.message.contains(text), "{}", error.message);
            }
        }
    }

    #[test]
    fn a_disjoint_one_of_at_the_root_is_a_union() {
        let one = r#"{"oneOf": [
        {"type": "object", "properties": {"op": {"const": "add"}, "n": {"type": "integer"}}, "required": ["op", "n"]},
        {"type": "object", "properties": {"op": {"const": "list"}}, "required": ["op"]}]}"#;
        let constraint = |text: &str| dumps(&spec(&tool_request(&v(text)).unwrap_or_else(|e| panic!("{}", e.message))));
        assert_eq!(constraint(one), constraint(&one.replace("oneOf", "anyOf")));
    }

    fn string_anyof_dag(levels: &[usize], leaf: Value) -> Value {
        let mut defs = Dict::new();
        for (i, &fanout) in levels.iter().enumerate() {
            let next = if i + 1 < levels.len() { format!("#/$defs/l{}", i + 1) } else { "#/$defs/leaf".to_string() };
            let branches: Vec<Value> = (0..fanout).map(|_| Value::Dict(dict! {"$ref" => next.clone()})).collect();
            defs.insert(format!("l{i}"), Value::Dict(dict! {"anyOf" => branches}));
        }
        defs.insert("leaf".into(), leaf);
        Value::Dict(dict! {
            "type" => "object",
            "properties" => dict! {"x" => Value::Dict(dict! {"$ref" => "#/$defs/l0"})},
            "required" => vec![Value::str("x")],
            "additionalProperties" => false,
            "$defs" => defs,
        })
    }

    #[test]
    fn raw_text_anyof_dag_charges_tag_budget_before_building_tree() {
        // First check incremental TagBudget enforcement directly on a modest 4x10 DAG (40 * 64 KiB = 2.5 MiB)
        // so the test fails fast without gigabyte allocation when unfixed.
        let modest = string_anyof_dag(&[4, 10], Value::Dict(dict! {"type" => "string", "const" => "a".repeat(64 * 1024)}));
        let prop = modest.get("properties").unwrap().get("x").unwrap();
        let mut budget = grammar_work_budget();
        let mut tags = TagBudget::default();
        let err = parameter_value_with(prop, &modest, "tools", &mut budget, "</parameter>", &mut tags, false)
            .expect_err("raw_text_format must enforce kMaxSpecBytes during recursion");
        assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));
        assert!(err.message.contains("kMaxSpecBytes"), "{}", err.message);

        // Even when paired with a plain string branch that collapses the union to None, the oversized branch must fail.
        let mut collapsed = modest.clone();
        if let Value::Dict(root) = &mut collapsed {
            if let Some(Value::Dict(props)) = root.get_mut("properties") {
                props.insert(
                    "x".into(),
                    v(r##"{"anyOf": [{"$ref": "#/$defs/l0"}, {"type": "string"}]}"##),
                );
            }
        }
        for form in TAG_FORMS {
            let err = call(&collapsed, form).expect_err("oversized branch beside plain string must fail");
            assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));
            assert!(err.message.contains("kMaxSpecBytes"), "{form:?}: {}", err.message);
        }

        // Full 3-level 5x20x20 DAG with a 490 KiB const (would allocate > 1 GiB without incremental byte capping).
        let huge = string_anyof_dag(&[5, 20, 20], Value::Dict(dict! {"type" => "string", "const" => "a".repeat(490 * 1024)}));
        for form in TAG_FORMS {
            let err = call(&huge, form).expect_err("490 KiB 5x20x20 const DAG must hit kMaxSpecBytes");
            assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));
            assert!(err.message.contains("kMaxSpecBytes"), "{form:?}: {}", err.message);
        }
    }

    #[test]
    fn raw_text_anyof_dag_bounds_enum_work_and_preserves_order() {
        // Deduplication must preserve insertion order deterministically.
        let ordered = wrap(&v(r#"{"type": "string", "enum": ["z", "a", "z", "m", "a"]}"#));
        let mut budget = grammar_work_budget();
        let mut tags = TagBudget::default();
        let prop = ordered.get("properties").unwrap().get("x").unwrap();
        let built = parameter_value_with(prop, &ordered, "tools", &mut budget, "</parameter>", &mut tags, false)
            .unwrap()
            .unwrap();
        let values: Vec<&str> = built
            .get("elements")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(|e| e.get("value").unwrap().as_str().unwrap())
            .collect();
        assert_eq!(values, ["z", "a", "m"]);

        // 1,000-item enum in a 4x10 DAG must fail inside parameter_value_with before building the full tree.
        let items: Vec<Value> = (0..1000).map(|i| Value::str(format!("v{i:04}"))).collect();
        let modest = string_anyof_dag(&[4, 10], Value::Dict(dict! {"type" => "string", "enum" => items.clone()}));
        let prop = modest.get("properties").unwrap().get("x").unwrap();
        let mut budget = grammar_work_budget();
        let mut tags = TagBudget::default();
        let err = parameter_value_with(prop, &modest, "tools", &mut budget, "</parameter>", &mut tags, false)
            .expect_err("4x10 1000-item enum DAG must hit constraint_limit inside parameter_value_with");
        assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));

        // Full 5x20x20 1,000-item enum DAG (both unique and duplicate strings) must fail fast with constraint_limit.
        let full_unique = string_anyof_dag(&[5, 20, 20], Value::Dict(dict! {"type" => "string", "enum" => items}));
        let dup_items = vec![Value::str("a".repeat(200)); 1000];
        let full_dups = string_anyof_dag(&[5, 20, 20], Value::Dict(dict! {"type" => "string", "enum" => dup_items}));
        for (name, params) in [("unique", &full_unique), ("duplicates", &full_dups)] {
            for form in TAG_FORMS {
                let err = call(params, form).expect_err(name);
                assert_eq!(
                    (err.status, err.code.as_deref(), err.param.as_deref()),
                    (400, Some("constraint_limit"), Some("tools")),
                    "{name} {form:?}: {}",
                    err.message
                );
            }
        }
    }

    #[test]
    fn raw_text_anyof_dag_counts_length_regexes_and_expanded_branches() {
        // Repro: 5x20x20 DAG with {type: "string", minLength: 1, maxLength: 1000} must hit MAX_PATTERNS.
        let length_dag = string_anyof_dag(&[5, 20, 20], v(r#"{"type": "string", "minLength": 1, "maxLength": 1000}"#));
        for form in TAG_FORMS {
            let err = call(&length_dag, form).expect_err("length regex DAG must hit MAX_PATTERNS");
            assert_eq!(
                (err.status, err.code.as_deref(), err.param.as_deref()),
                (400, Some("constraint_limit"), Some("tools")),
                "{form:?}: {}",
                err.message
            );
            assert!(err.message.contains("MAX_PATTERNS"), "{form:?}: {}", err.message);
        }

        // 64 inline length-bounded raw string properties still fit MAX_PATTERNS; 65 exceed it.
        let make_inline_lengths = |n: usize| {
            let props: Dict = (0..n)
                .map(|i| (format!("p{i}"), v(r#"{"type": "string", "minLength": 1, "maxLength": 10}"#)))
                .collect();
            Value::Dict(dict! {"type" => "object", "properties" => props, "additionalProperties" => false})
        };
        for form in TAG_FORMS {
            assert!(call(&make_inline_lengths(64), form).is_ok(), "{form:?}: 64 inline length props");
            let err = call(&make_inline_lengths(65), form).expect_err("65 inline length props");
            assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_limit")));
            assert!(err.message.contains("MAX_PATTERNS"), "{form:?}: {}", err.message);
        }

        // Parallel Qwen duplicates referenced anyOf subtrees; count both copies for inline length leaves behind a $ref.
        let ref_lengths = Value::Dict(dict! {
            "type" => "object",
            "properties" => dict! {"x" => v(r##"{"$ref": "#/$defs/u"}"##)},
            "required" => vec![Value::str("x")],
            "additionalProperties" => false,
            "$defs" => dict! {
                "u" => Value::Dict(dict! {
                    "anyOf" => vec![v(r#"{"type": "string", "minLength": 1, "maxLength": 10}"#); 33],
                }),
            },
        });
        let parallel_req = Value::Dict(dict! {
            "tools" => strict_tool(&ref_lengths),
            "tool_choice" => "required",
            "parallel_tool_calls" => true,
        });
        let err = chat_form(&parallel_req, None).expect_err("parallel Qwen 2 * 33 length regexes must hit MAX_PATTERNS");
        assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_limit")));
        assert!(err.message.contains("MAX_PATTERNS"), "{}", err.message);
        for form in [Some("hy4"), Some("deepseekv41")] {
            assert!(chat_form(&parallel_req, form).is_ok(), "{form:?}: 33 length regexes fit without duplication");
        }

        // Tiny const and plain string 5x20x20 DAGs must hit MAX_ANYOF_BRANCHES rather than expanding 2,000 leaves.
        for leaf in [v(r#"{"type": "string", "const": "a"}"#), v(r#"{"type": "string"}"#)] {
            let dag = string_anyof_dag(&[5, 20, 20], leaf);
            for form in TAG_FORMS {
                let err = call(&dag, form).expect_err("5x20x20 DAG must hit MAX_ANYOF_BRANCHES");
                assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_limit")));
                assert!(err.message.contains("MAX_ANYOF_BRANCHES"), "{form:?}: {}", err.message);
            }
        }

        // Root anyOf DAG of empty objects (5x20x20) must also hit MAX_ANYOF_BRANCHES.
        let mut root_defs = Dict::new();
        root_defs.insert("leaf".into(), v(r#"{"type": "object", "properties": {}, "additionalProperties": false}"#));
        root_defs.insert("l2".into(), Value::Dict(dict! {"anyOf" => vec![v(r##"{"$ref": "#/$defs/leaf"}"##); 20]}));
        root_defs.insert("l1".into(), Value::Dict(dict! {"anyOf" => vec![v(r##"{"$ref": "#/$defs/l2"}"##); 20]}));
        let root_dag = Value::Dict(dict! {
            "anyOf" => vec![v(r##"{"$ref": "#/$defs/l1"}"##); 5],
            "$defs" => root_defs,
        });
        for form in TAG_FORMS {
            let err = call(&root_dag, form).expect_err("root anyOf DAG must hit MAX_ANYOF_BRANCHES");
            assert_eq!((err.status, err.code.as_deref()), (400, Some("constraint_limit")));
            assert!(err.message.contains("MAX_ANYOF_BRANCHES"), "{form:?}: {}", err.message);
        }
    }

    #[test]
    fn strict_tool_root_rejects_open_additional_properties_and_typeless_constraints() {
        let refused_cases = [
            (r#"{"type": "object", "additionalProperties": {"type": "string"}}"#, "constraint_keyword", "additionalProperties"),
            (r#"{"type": "object", "additionalProperties": true}"#, "constraint_keyword", "additionalProperties"),
            (r#"{"type": "object", "additionalProperties": {}}"#, "constraint_keyword", "additionalProperties"),
            (
                r#"{"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": true}"#,
                "constraint_keyword",
                "additionalProperties",
            ),
            (
                r#"{"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": {"type": "integer"}}"#,
                "constraint_keyword",
                "additionalProperties",
            ),
            (
                r##"{"$ref": "#/$defs/Open", "$defs": {"Open": {"type": "object", "additionalProperties": {"type": "string"}}}}"##,
                "constraint_keyword",
                "additionalProperties",
            ),
            (
                r#"{"anyOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"type": "object", "additionalProperties": {"type": "string"}}]}"#,
                "constraint_keyword",
                "additionalProperties",
            ),
            (r#"{"minimum": 3}"#, "constraint_keyword", "minimum"),
            (r#"{"minLength": 3}"#, "constraint_keyword", "minLength"),
            (r#"{"items": {"type": "integer"}}"#, "constraint_keyword", "items"),
            (r#"{"additionalProperties": false}"#, "constraint_keyword", "additionalProperties"),
            (
                r##"{"$ref": "#/$defs/U", "$defs": {"U": {"type": ["object", "string"], "properties": {"a": {"type": "integer"}}}}}"##,
                "constraint_impossible",
                "object",
            ),
        ];
        for (schema_text, code, keyword) in refused_cases {
            let schema = v(schema_text);
            for form in TAG_FORMS {
                let err = call(&schema, form).expect_err(schema_text);
                assert_eq!(
                    (err.status, err.code.as_deref(), err.param.as_deref()),
                    (400, Some(code), Some("tools")),
                    "{schema_text} {form:?}: {}",
                    err.message
                );
                assert!(err.message.contains(keyword), "{schema_text} {form:?}: {}", err.message);
            }
        }

        // Closed roots, $ref-to-false additionalProperties, and nested open-dictionary properties remain allowed.
        for allowed in [
            r#"{"type": "object", "additionalProperties": false}"#,
            r##"{"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": {"$ref": "#/$defs/No"}, "$defs": {"No": false}}"##,
            r#"{"type": "object", "properties": {"meta": {"type": "object", "additionalProperties": {"type": "string"}}}, "required": ["meta"], "additionalProperties": false}"#,
        ] {
            let schema = v(allowed);
            for form in TAG_FORMS {
                assert!(call(&schema, form).is_ok(), "{allowed} {form:?}");
            }
        }
    }

    #[test]
    fn collapsed_raw_anyof_charges_monotonic_raw_bytes_across_properties_and_branches() {
        let collapsed_union = |half_bytes: usize, props_count: usize, root_copies: usize| {
            let mut props = Dict::new();
            let mut req = Vec::with_capacity(props_count);
            for i in 0..props_count {
                let name = format!("p{i}");
                props.insert(name.clone(), v(r##"{"$ref": "#/$defs/u"}"##));
                req.push(Value::Str(name));
            }
            let obj = Value::Dict(dict! {
                "type" => "object",
                "properties" => props,
                "required" => req,
                "additionalProperties" => false,
            });
            let mut defs = dict! {
                "c" => Value::Dict(dict! {"type" => "string", "const" => "a".repeat(half_bytes)}),
                "u" => v(r##"{"anyOf": [{"$ref": "#/$defs/c"}, {"$ref": "#/$defs/c"}, {"type": "string"}]}"##),
            };
            if root_copies == 1 {
                let mut root = obj.as_dict().unwrap().clone();
                root.insert("$defs".into(), Value::Dict(defs));
                Value::Dict(root)
            } else {
                defs.insert("obj".into(), obj);
                Value::Dict(dict! {
                    "anyOf" => vec![v(r##"{"$ref": "#/$defs/obj"}"##); root_copies],
                    "$defs" => defs,
                })
            }
        };

        // Check modest 2-property collapsed union first so RED fails fast without hundreds of MiB of transient churn.
        let two_props = collapsed_union(490 * 1024, 2, 1);
        for form in TAG_FORMS {
            let err = call(&two_props, form).expect_err("2 x 980 KiB collapsed raw unions must hit kMaxSpecBytes");
            assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));
            assert!(err.message.contains("kMaxSpecBytes"), "{form:?}: {}", err.message);
        }

        // Full R1 H1 Repro B: 12 required props referencing a 980 KiB collapsed union across 35 root anyOf $ref copies.
        let churn = collapsed_union(490 * 1024, 12, 35);
        for form in TAG_FORMS {
            let err = call(&churn, form).expect_err("35 x 12 x 980 KiB collapsed union must fail early with kMaxSpecBytes");
            assert_eq!((err.status, err.code.as_deref(), err.param.as_deref()), (400, Some("constraint_limit"), Some("tools")));
            assert!(err.message.contains("kMaxSpecBytes"), "{form:?}: {}", err.message);
        }

        // A single valid non-collapsed union under 1 MiB (2 x 450 KiB = 900 KiB) still succeeds.
        let valid_union = Value::Dict(dict! {
            "type" => "object",
            "properties" => dict! {"x" => v(r##"{"anyOf": [{"$ref": "#/$defs/c"}, {"$ref": "#/$defs/c"}]}"##)},
            "required" => vec![Value::str("x")],
            "additionalProperties" => false,
            "$defs" => dict! {"c" => Value::Dict(dict! {"type" => "string", "const" => "a".repeat(450 * 1024)})},
        });
        for form in TAG_FORMS {
            assert!(call(&valid_union, form).is_ok(), "{form:?}: single 900 KiB non-collapsed union must pass");
        }
    }

    #[test]
    fn parallel_qwen_root_anyof_ref_branches_charge_both_copies_for_all_grammar_limits() {
        let root_ref_union = |count: usize, branch: Value| {
            Value::Dict(dict! {
                "anyOf" => vec![v(r##"{"$ref": "#/$defs/b"}"##); count],
                "$defs" => dict! {"b" => branch},
            })
        };
        let run_req = |params: &Value, form: Option<&str>, parallel: bool| {
            let req = Value::Dict(dict! {
                "tools" => strict_tool(params),
                "tool_choice" => "required",
                "parallel_tool_calls" => parallel,
            });
            chat_form(&req, form)
        };

        let cases: [(&str, usize, Value); 5] = [
            (
                "MAX_PATTERNS",
                64,
                v(r#"{"type": "object", "properties": {"x": {"type": "string", "minLength": 1, "maxLength": 1000}}, "required": ["x"], "additionalProperties": false}"#),
            ),
            (
                "MAX_FORMATS",
                32,
                v(r#"{"type": "object", "properties": {"x": {"type": "string", "format": "ipv6"}}, "required": ["x"], "additionalProperties": false}"#),
            ),
            (
                "MAX_FORMATS",
                17,
                v(r#"{"type": "object", "properties": {"x": {"type": "array", "items": {"type": "string", "format": "ipv6"}}}, "required": ["x"], "additionalProperties": false}"#),
            ),
            (
                "MAX_PATTERN_TOTAL_EXPANSION",
                4,
                v(r#"{"type": "object", "properties": {"x": {"type": "string", "pattern": "(abcdefghijklmnop){128}"}}, "required": ["x"], "additionalProperties": false}"#),
            ),
            (
                "MAX_OPTIONAL_PROPERTIES_TOTAL",
                256,
                v(r#"{"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "additionalProperties": false}"#),
            ),
        ];

        for (limit, count, branch) in cases {
            let params = root_ref_union(count, branch);
            let err = run_req(&params, None, true).expect_err(limit);
            assert_eq!(
                (err.status, err.code.as_deref(), err.param.as_deref()),
                (400, Some("constraint_limit"), Some("tools")),
                "{limit}: {}",
                err.message
            );
            assert!(err.message.contains(limit), "{limit}: {}", err.message);
            // Sequential Qwen and non-duplicating tag families fit the single-copy limit.
            assert!(run_req(&params, None, false).is_ok(), "{limit}: sequential Qwen must pass");
            for form in [Some("hy4"), Some("deepseekv41")] {
                assert!(run_req(&params, form, true).is_ok(), "{limit} {form:?}: parallel non-duplicating form must pass");
            }
        }
    }
}
