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
mod triggered_suffix;

#[cfg(test)]
mod properties;

use crate::dict;
use crate::error::ApiError;
use crate::request::Request;
use crucible_chat::pyjson;
use crucible_chat::tools::schema::{
    check_schema, is_schema_limit, resolve, types, TypeSet, WorkBudget, MAX_GRAMMAR_SCHEMA_NODES,
    MAX_GRAMMAR_SCHEMA_WORK,
};
use crucible_chat::tools::ToolError;
use crucible_chat::{Dict, Value};
use format_grammar::grammar_schema;
use grammar_limits::GrammarBudget;
use schema_exact::check_exact;
use std::borrow::Cow;

/// The longest run of JSON whitespace inside a tool call value.
pub const MAX_WHITESPACE: i64 = 16;
/// Raw string parameters of a tool call take only these string keywords, unless the parameter is a const or an enum.
pub const RAW_STRING_REFUSED: [&str; 5] = ["pattern", "format", "minLength", "maxLength", "anyOf"];
/// Root keywords of a strict tool's parameters that the call grammar does not encode (review H2).
pub const TOOL_ROOT_REFUSED: [&str; 3] = ["const", "enum", "anyOf"];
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
            Some(Value::Dict(spec)) if d.len() == 2 => Ok(Some(Answer::JsonSchema(answer_schema(spec, field)?))),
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
    GrammarBudget::new().check(schema, field)?;
    check_exact(schema, field, false)?;
    Ok(schema.clone())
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

fn spec_limit(field: &str) -> ApiError {
    grammar_limits::over("kMaxSpecBytes", MAX_SPEC_BYTES, field, "bytes of compact grammar JSON")
}

// Measure before serializing the full spec. Use the wire encoder for escapes, numbers and Unicode.
pub(crate) fn compact_bytes(value: &Value) -> Result<usize, ApiError> {
    let mut pending = vec![value];
    let mut bytes = 0;
    let mut quoted = String::new();
    let mut string_bytes = |s: &str| {
        quoted.clear();
        pyjson::write_string(&mut quoted, s, false);
        quoted.len()
    };
    while let Some(node) = pending.pop() {
        bytes += match node {
            Value::Dict(d) => {
                pending.extend(d.values());
                let keys = d.keys().map(|k| string_bytes(k) + 1).sum::<usize>();
                2 + keys + d.len().saturating_sub(1)
            }
            Value::List(items) => {
                pending.extend(items);
                2 + items.len().saturating_sub(1)
            }
            Value::Str(text) => string_bytes(text),
            scalar => compact(scalar)?.len(),
        };
    }
    Ok(bytes)
}

fn compact_spec(value: &Value, field: &str) -> Result<String, ApiError> {
    if compact_bytes(value)? > MAX_SPEC_BYTES {
        return Err(spec_limit(field));
    }
    compact(value)
}

// Count standalone parameter schemas separately from the source document. Each one carries its
// own reachable definitions. Check formats before grammar_schema rewrites them as engine regexes.
#[derive(Clone, Default)]
pub(crate) struct TagBudget {
    pub(crate) grammar: GrammarBudget,
    bytes: usize,
    pub(crate) repeat: bool,
}

impl TagBudget {
    pub(crate) fn new(repeat: bool, grammar: GrammarBudget) -> Self {
        Self { grammar, bytes: 0, repeat }
    }

    fn charge(&mut self, item: &Value) -> Result<(), ApiError> {
        let copies = if self.repeat { 2 } else { 1 };
        self.bytes += compact_bytes(item)? * copies;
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
        let path = schema_exact::ref_path(reference);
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
    parameter_value_with(schema, root, field, budget, end_tag, &mut TagBudget::default())
}

fn parameter_value_with(
    schema: &Value,
    root: &Value,
    field: &str,
    budget: &mut WorkBudget,
    end_tag: &str,
    tags: &mut TagBudget,
) -> Result<Option<Value>, ApiError> {
    let fresh;
    let schema = if matches!(schema, Value::Bool(true)) || matches!(schema, Value::Dict(d) if d.is_empty()) {
        fresh = Value::Dict(Dict::new());
        &fresh
    } else {
        schema
    };
    let resolved = resolve(schema, root, 0, budget).map_err(limit_only(field))?;
    if raw_string(schema, root, budget).map_err(limit_only(field))? {
        let choices: Option<Vec<Value>> = match resolved {
            Value::Dict(d) if d.contains_key("const") => Some(vec![d["const"].clone()]),
            Value::Dict(d) if d.contains_key("enum") => Some(match &d["enum"] {
                Value::List(items) => items.clone(),
                other => crucible_chat::tools::py_items(other).map_err(limit_only(field))?.into_owned(),
            }),
            _ => None,
        };
        let Some(choices) = choices else {
            if let Value::Dict(d) = resolved {
                if let Some(keyword) = RAW_STRING_REFUSED.iter().find(|k| d.contains_key(**k)) {
                    return Err(refuse(&format!("{keyword} (string tool parameter)"), field));
                }
            }
            return Ok(None); // raw text: the tag's any_text content
        };
        let mut texts: Vec<&str> = vec![];
        for item in &choices {
            match item {
                Value::Str(text) if !text.contains(end_tag) => texts.push(text),
                // The call form cannot hold the value; the other values can still match (not constraint_impossible).
                _ => {
                    return Err(ApiError::param(
                        "A string tool parameter enum must hold text without a parameter end tag.",
                        field,
                    )
                    .with_code("constraint_keyword"))
                }
            }
        }
        if choices.len() > 1 {
            let mut unique: Vec<&str> = vec![];
            for text in texts {
                if !unique.contains(&text) {
                    unique.push(text);
                }
            }
            let elements: Vec<Value> = unique.into_iter().map(const_string).collect();
            return Ok(Some(Value::Dict(dict! {"type" => "or", "elements" => elements})));
        }
        return Ok(Some(const_string(texts[0])));
    }
    let sub = parameter_schema(schema, root);
    tags.grammar.check(&sub, field)?;
    // Inline arguments consume one schema slot each. For a reference expansion, also
    // count the separate copy in the parallel Qwen star.
    if tags.repeat && (sub.get("$defs").is_some() || sub.get("definitions").is_some()) {
        tags.grammar.check(&sub, field)?;
    }
    Ok(Some(Value::Dict(dict! {
        "type" => "json_schema",
        "json_schema" => grammar_schema(&sub),
        "max_whitespace_cnt" => MAX_WHITESPACE,
    })))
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

/// structured.parameter_tag.
fn parameter_tag(key: &str, value: Option<Value>) -> Value {
    let (begin, end) = (format!("<parameter={key}>\n"), "\n</parameter>\n");
    match value {
        None => Value::Dict(dict! {
            "type" => "tag", "begin" => begin,
            "content" => Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str("</parameter>")]}),
            "end" => end,
        }),
        Some(value) => Value::Dict(dict! {
            "type" => "sequence", "elements" => vec![const_string(&begin), value, const_string(end)],
        }),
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
    if !declared.is_empty() && !declared.has("object") {
        return Err(ApiError::param("A strict tool's parameters schema must describe a JSON object.", "tools")
            .with_code("constraint_impossible"));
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

/// The properties and the required names of a strict tool's root, as call_format reads them, with the checks of the
/// shared part of structured.call_format and hy4_structured.call_format.
fn strict_arguments(
    parameters: &Value,
    tags: &mut TagBudget,
    mut element: impl FnMut(&str, &Value, &mut WorkBudget, &mut TagBudget) -> Result<Value, ApiError>,
) -> Result<Vec<Value>, ApiError> {
    let mut budget = grammar_work_budget();
    let resolved = tool_root(parameters, &mut budget)?;
    let empty = Dict::new();
    let properties = resolved.get("properties").and_then(Value::as_dict).unwrap_or(&empty);
    let required: Vec<String> = match resolved.get("required") {
        Some(names) => crucible_chat::tools::py_items(names)
            .map_err(limit_only("tools"))?
            .iter()
            .filter_map(|n| n.as_str().map(str::to_string))
            .collect(),
        None => vec![],
    };
    if required.iter().any(|name| !properties.contains_key(name)) {
        // The call grammar writes only the defined parameters, but such a call can match (not constraint_impossible).
        return Err(ApiError::param("A strict tool requires a parameter that it does not define.", "tools")
            .with_code("constraint_keyword"));
    }
    let mut elements = vec![];
    let mut optional = Dict::new();
    for (key, schema) in properties {
        // The boolean schema false forbids the parameter: the call never holds it.
        if matches!(resolve(schema, parameters, 0, &mut budget).map_err(limit_only("tools"))?, Value::Bool(false)) {
            if required.contains(key) {
                return Err(ApiError::param("A strict tool requires a parameter whose schema is false.", "tools")
                    .with_code("constraint_impossible"));
            }
            continue;
        }
        let item = element(key, schema, &mut budget, tags)?;
        let item = if required.contains(key) {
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
        tags.grammar.check(&Value::Dict(dict! {"properties" => optional}), "tools")?;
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
    let elements = strict_arguments(parameters, tags, |key, schema, budget, tags| {
        Ok(parameter_tag(key, parameter_value_with(schema, parameters, "tools", budget, "</parameter>", tags)?))
    })?;
    let content = if elements.is_empty() {
        const_string("")
    } else {
        Value::Dict(dict! {"type" => "sequence", "elements" => elements})
    };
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
    let answer = response_format(body.get("response_format"), kind, field)?;
    let require_answer = matches!(answer, Some(Answer::TriggeredSuffix(_)));
    if require_answer && !tools.is_empty() {
        return Err(ApiError::param(format!("{field} triggered_suffix cannot be used with tools."), field));
    }
    let requested = answer.is_some() || choice.as_str() != Some("auto") || enforced(tools);
    let nemochonk = form == Some("nemochonk");
    // Only NemoChonk has an implicit call syntax: its calls start at the control token [TOOL_CALLS]. Prose never holds
    // that token, so the grammar cannot turn prose into a call, and the engine keeps its GPU draws. Qwen, Hy4 and
    // DeepSeek mark a call with text. Prose can name that text (`the <tool_call> tag`), and a grammar with a text
    // trigger then forces a call. These engines also leave their GPU shortlist or head screen for a grammar.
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
            grammar_nodes.inspect(parameters).map_err(limit_only("tools"))?;
            source.check(parameters, "tools")?;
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
    fn strict_string_keywords_refused() {
        let tools = v(r#"[{"type": "function", "function": {"name": "f", "strict": true, "parameters": {
            "type": "object", "properties": {"a": {"type": "string", "maxLength": 4}}}}}]"#);
        assert!(chat(&body(&[("tools", tools)])).unwrap_err().message.contains("maxLength"));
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
        // The raw string rule would give constraint_keyword if construction reached this argument.
        props.insert("last".into(), v(r#"{"type":"string","pattern":"a"}"#));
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
            &v(r#"{"type": "object", "properties": {"x": {"anyOf": [{"type": "string", "enum": ["a"]},
                {"type": "string", "enum": ["b"]}]}}, "required": ["x"]}"#),
            "constraint_keyword",
            "anyOf",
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
