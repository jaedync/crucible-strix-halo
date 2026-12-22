//! The JSON part of the reader in lenient.rs: call objects, and arrays of them, between the call tags.
use super::super::super::frame::{END, START};
use super::super::super::schema::{json_value, matches, whole_numbers, WorkBudget};
use super::super::super::{dict_get, malformed, new_call_id, ToolResult, EMPTY_DICT};
use super::super::{call_value, pass_name, strict_json, unchecked, ToolOutput};
use super::{blank, cut, off, End, Form, Step, MAX_CALLS};
use crate::glm5next::{self, JsonScan};
use crate::pyjson;
use crate::pystr;
use crate::value::{Dict, Value};

/// Skip the separators between JSON calls. Models can write extra or trailing commas.
fn skip_commas(text: &str) -> &str {
    text.trim_start_matches([',', ' ', '\t', '\r', '\n'])
}

/// The items of a complete JSON array of calls, or the one object.
fn json_items(span: &str) -> ToolResult<Vec<&str>> {
    let Some(mut rest) = span.strip_prefix('[').and_then(|s| s.strip_suffix(']')) else { return Ok(vec![span]) };
    let mut items = Vec::new();
    loop {
        rest = skip_commas(rest);
        if rest.is_empty() {
            return Ok(items);
        }
        match glm5next::json_end_strict(rest, 0) {
            JsonScan::At(close) if rest.starts_with('{') => items.push(&rest[..close]),
            _ => return Err(malformed("the call is not valid JSON.", "invalid_json")),
        }
        rest = &rest[items[items.len() - 1].len()..];
    }
}

impl ToolOutput {
    /// JSON call objects, or arrays of them, between the call tags.
    pub(super) fn read_json(&self, text: &str, from: usize, end: End) -> ToolResult<Step> {
        let (mut at, mut spans) = (from, Vec::new());
        let (stop, form) = loop {
            let rest = skip_commas(&text[at..]);
            at = text.len() - rest.len();
            if rest.starts_with(END) {
                break (at + END.len(), Form::Other);
            }
            if rest.starts_with(['{', '[']) {
                match glm5next::json_end_strict(text, at) {
                    JsonScan::At(close) => spans.push(&text[at..close]),
                    JsonScan::Invalid => return Ok(off(text, from, "invalid_json", end)),
                    JsonScan::OpenInString | JsonScan::OpenOutside => return Ok(cut(end)),
                }
                at += spans.last().expect("pushed above").len();
                continue;
            }
            if rest.starts_with(START) && !spans.is_empty() && self.starts_call(rest, end) {
                break (at, Form::Unended);
            }
            if END.starts_with(rest) {
                if end != End::Turn || spans.is_empty() {
                    return Ok(cut(end));
                }
                break (text.len(), Form::Unended);
            }
            if START.starts_with(rest) {
                return Ok(cut(end));
            }
            return Ok(off(text, from, "unexpected_text", end));
        };
        let (mut soft, mut b) = (Vec::new(), WorkBudget::new());
        self.calls_step(self.json_calls(&spans, &mut soft, &mut b), soft, stop, form)
    }

    fn json_calls(&self, spans: &[&str], soft: &mut Vec<&'static str>, b: &mut WorkBudget) -> ToolResult<Vec<Value>> {
        let mut calls = Vec::new();
        for span in spans {
            for item in json_items(span)? {
                if calls.len() == MAX_CALLS {
                    return Err(malformed("at most 128 calls are supported.", "too_many_calls"));
                }
                let (value, tainted) = pyjson::loads_report(item, strict_json())
                    .map_err(|_| malformed("the call is not valid JSON.", "invalid_json"))?;
                calls.push(self.json_call(&value, tainted, soft, b)?);
            }
        }
        if calls.is_empty() {
            return Err(malformed("the tool block holds no call.", "function_tag"));
        }
        Ok(calls)
    }

    fn json_call(
        &self,
        item: &Value,
        tainted: bool,
        soft: &mut Vec<&'static str>,
        b: &mut WorkBudget,
    ) -> ToolResult<Value> {
        let not_a_call = || malformed("expected a JSON object with a name and arguments.", "function_tag");
        // An unknown field can be an argument in the wrong place. The server does not drop it.
        let checked = |call: &'_ Dict, known: &[&str]| {
            let kind = call.get("type").is_none_or(|t| t.is_null() || t.as_str() == Some("function"));
            kind && call.keys().all(|key| known.contains(&key.as_str()))
        };
        let outer = item.as_dict().ok_or_else(not_a_call)?;
        let fields = match outer.get("function") {
            Some(Value::Dict(function)) if checked(outer, &["type", "id", "function"]) => function,
            Some(_) => return Err(not_a_call()),
            None => outer,
        };
        if !checked(fields, &["name", "arguments", "parameters", "id", "type"]) {
            return Err(not_a_call());
        }
        let name = fields.get("name").and_then(Value::as_str).map(pystr::strip).ok_or_else(not_a_call)?;
        let arguments = match (fields.get("arguments"), fields.get("parameters")) {
            (Some(_), Some(_)) => return Err(not_a_call()),
            (given, other) => given.or(other).unwrap_or(&Value::Null),
        };
        let not_an_object = || malformed("function arguments must be a JSON object.", "non_object_args");
        let (arguments, tainted) = match arguments {
            Value::Null => (Value::Dict(Dict::new()), false),
            Value::Str(text) if blank(text) => (Value::Dict(Dict::new()), false),
            Value::Str(text) => {
                let (value, inner) = pyjson::loads_report(text, strict_json()).map_err(|_| not_an_object())?;
                (value, tainted || inner)
            }
            other => (other.clone(), tainted),
        };
        json_value(&arguments, tainted, 0)?;
        let arguments = if self.whole { whole_numbers(&arguments) } else { arguments };
        let Value::Dict(fields) = &arguments else { return Err(not_an_object()) };
        let definition = self.definitions.get(name);
        let strict = definition.is_some_and(|d| matches!(d.get("strict"), Some(Value::Bool(true))));
        let mut pass = (!strict && (definition.is_some() || pass_name(name))).then_some(soft);
        match definition {
            None => unchecked(&mut pass, "unknown_function", "the function is not advertised.")?,
            Some(definition) => {
                let schema = dict_get(definition, "parameters", &EMPTY_DICT)?;
                if !matches(&arguments, schema, schema, b)? {
                    unchecked(&mut pass, "schema_mismatch", "arguments do not match the advertised object schema.")?;
                }
            }
        }
        call_value(new_call_id(), name, fields)
    }
}
