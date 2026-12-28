//! DeepSeek-V4.1 DSML tool-call grammar (`xgrammar` structural tags).
//!
//! Matches the exact spaced DSML wire form rendered by `crucible_chat::deepseekv41` and parsed by
//! `crucible_chat::deepseekv41::dsml`:
//! `<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>`.
//! A pure string parameter uses `string="true"` with raw text; every other type (including unions) uses
//! `string="false"` with JSON matching its schema.
use super::{
    const_string, crash, function_name, is_strict, limit_only, parameter_value_with, raw_string, strict_arguments,
    TagBudget,
};
use crate::dict;
use crate::error::ApiError;
use crucible_chat::deepseekv41::{CALLS_CLOSE, CALLS_OPEN, DSML};
use crucible_chat::{Dict, Value};

const MAX_ATTR_NAME_CHARS: usize = 256;

fn is_safe_dsml_attr(s: &str) -> bool {
    !s.is_empty()
        && s.chars().count() <= MAX_ATTR_NAME_CHARS
        && !s.bytes().any(|b| matches!(b, b'"' | b'<' | b'>' | b'\r' | b'\n'))
}

fn tag(begin: &str, content: Value, end: &str) -> Value {
    Value::Dict(dict! {"type" => "tag", "begin" => begin, "content" => content, "end" => end})
}

fn any_text_many(excludes: &[&str]) -> Value {
    let list: Vec<Value> = excludes.iter().map(|s| Value::str(*s)).collect();
    Value::Dict(dict! {"type" => "any_text", "excludes" => list})
}

fn mark_close() -> String {
    format!("</{DSML}")
}

fn param_end_nl() -> String {
    format!("</{DSML} parameter>\n")
}

fn invoke_end() -> String {
    format!("</{DSML} invoke>")
}

fn invoke_end_compact() -> String {
    format!("</{DSML}invoke>")
}

fn calls_open_nl() -> String {
    format!("{CALLS_OPEN}\n")
}

fn calls_close_nl() -> String {
    format!("\n{CALLS_CLOSE}")
}

fn argument_tag(key: &str, is_string: bool, value: Option<Value>, close_prefix: &str, end_nl: &str) -> Value {
    let flag = if is_string { "true" } else { "false" };
    let begin = format!("<{DSML} parameter name=\"{key}\" string=\"{flag}\">");
    match value {
        // Exclude `</｜DSML｜` (covers spaced `</｜DSML｜ parameter>`, compact `</｜DSML｜parameter>`, and any other
        // DSML closing tag that dsml::marked_param_close could match early).
        None => tag(&begin, any_text_many(&[close_prefix]), end_nl),
        Some(value) => Value::Dict(dict! {
            "type" => "sequence", "elements" => vec![const_string(&begin), value, const_string(end_nl)],
        }),
    }
}

/// One DeepSeek-V4.1 DSML invoke call for `tool`. Non-strict tools accept any inner text up to `</｜DSML｜ invoke>`.
pub fn call_format(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    call_format_with(tool, strict, &mut TagBudget::default())
}

pub(crate) fn call_format_with(tool: &Value, strict: bool, tags: &mut TagBudget) -> Result<Value, ApiError> {
    let name = function_name(tool);
    if !is_safe_dsml_attr(name) {
        return Err(
            ApiError::param("A DSML tool name contains invalid attribute characters.", "tools")
                .with_code("constraint_keyword"),
        );
    }
    let begin = format!("<{DSML} invoke name=\"{name}\">\n");
    let end = invoke_end();
    if !strict {
        let compact = invoke_end_compact();
        return Ok(tag(&begin, any_text_many(&[&end, &compact]), &end));
    }
    let default = Value::Dict(dict! {"type" => "object", "properties" => Dict::new()});
    let root = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&default);
    let close_prefix = mark_close();
    let p_end_nl = param_end_nl();
    let elements = strict_arguments(root, tags, |key, schema, budget, tags| {
        if !is_safe_dsml_attr(key) {
            return Err(ApiError::param(
                "A strict DSML tool parameter name contains invalid attribute characters.",
                "tools",
            )
            .with_code("constraint_keyword"));
        }
        let is_str = raw_string(schema, root, budget).map_err(limit_only("tools"))?;
        let val = parameter_value_with(schema, root, "tools", budget, &close_prefix, tags)?;
        Ok(argument_tag(key, is_str, val, &close_prefix, &p_end_nl))
    })?;
    let content = if elements.is_empty() {
        const_string("")
    } else {
        Value::Dict(dict! {"type" => "sequence", "elements" => elements})
    };
    Ok(tag(&begin, content, &end))
}

/// The syntax of one invoke call: known parameter names, raw text for a string and any JSON value for the other types.
pub(super) fn frame(tool: &Value) -> Result<Value, ApiError> {
    let name = function_name(tool);
    let Some(properties) = super::retry::declared(tool).filter(|p| {
        is_safe_dsml_attr(name) && p.keys().all(|key| is_safe_dsml_attr(key))
    }) else {
        return call_format(tool, false);
    };
    let root = tool.get("function").and_then(|f| f.get("parameters")).expect("declared parameters");
    let mut budget = super::grammar_work_budget();
    let tags = properties
        .iter()
        .map(|(key, schema)| {
            let is_string = raw_string(schema, root, &mut budget).unwrap_or(false);
            let json = Value::Dict(dict! {
                "type" => "json_schema", "json_schema" => Dict::new(), "max_whitespace_cnt" => super::MAX_WHITESPACE,
            });
            argument_tag(key, is_string, (!is_string).then_some(json), &mark_close(), &param_end_nl())
        })
        .collect();
    Ok(tag(&format!("<{DSML} invoke name=\"{name}\">\n"), super::retry::arguments(tags), &invoke_end()))
}

/// DeepSeek-V4.1 DSML structural-tag format for `auto`, `required`, or named `tool_choice`; `None` for `none`/empty.
pub fn tool_format(tools: &[Value], choice: &Value, parallel: bool) -> Result<Option<Value>, ApiError> {
    tool_format_limited(tools, choice, parallel, &mut TagBudget::default())
}

pub(super) fn tool_format_limited(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    budget: &mut TagBudget,
) -> Result<Option<Value>, ApiError> {
    tool_format_with(tools, choice, parallel, |tool| call_format_with(tool, is_strict(tool), budget))
}

/// tool_format with another format of one call.
pub(super) fn tool_format_with(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    format: impl FnMut(&Value) -> Result<Value, ApiError>,
) -> Result<Option<Value>, ApiError> {
    if tools.is_empty() || choice.as_str() == Some("none") {
        return Ok(None);
    }
    let named = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    if matches!(choice, Value::Dict(_)) && named.is_none() {
        return Err(crash("TypeError", "the named tool choice has no name"));
    }
    let selected = tools.iter().filter(|tool| named.is_none_or(|n| function_name(tool) == n));
    let tags = super::collect_tags(selected, false, format)?;
    if tags.is_empty() {
        return Err(crash("StopIteration", ""));
    }
    let calls = Value::Dict(dict! {
        "type" => "tags_with_separator", "tags" => tags, "separator" => "\n", "at_least_one" => true,
        "stop_after_first" => named.is_some() || !parallel,
    });
    let open = calls_open_nl();
    let close = calls_close_nl();
    if choice.as_str() == Some("auto") {
        let block = tag(&open, calls, &close);
        return Ok(Some(Value::Dict(dict! {
            "type" => "triggered_tags", "triggers" => vec![Value::str(CALLS_OPEN)], "tags" => vec![block],
            "at_least_one" => false, "stop_after_first" => true,
        })));
    }
    Ok(Some(Value::Dict(dict! {
        "type" => "sequence", "elements" => vec![const_string(&open), calls, const_string(&close)],
    })))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::testing::{chat_form, spec, v};
    use crucible_chat::deepseekv41::{parse_dsml_reply, DsmlTools};
    use crucible_chat::pyjson::dumps;

    const READ: &str = r#"{"type": "function", "function": {"name": "read", "strict": true, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}"#;
    const LOOSE: &str =
        r#"{"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}"#;

    fn at<'a>(value: &'a Value, path: &[&str]) -> &'a Value {
        path.iter().fold(value, |node, part| match (node, part.parse::<usize>()) {
            (Value::List(items), Ok(i)) => &items[i],
            _ => node.get(part).unwrap_or_else(|| panic!("no {part}")),
        })
    }

    #[test]
    fn strict_call_uses_dsml_tags_and_string_flag() {
        let tag = call_format(&v(READ), true).unwrap();
        assert_eq!(at(&tag, &["type"]).as_str(), Some("tag"));
        assert_eq!(at(&tag, &["begin"]).as_str(), Some(format!("<{DSML} invoke name=\"read\">\n").as_str()));
        assert_eq!(at(&tag, &["end"]).as_str(), Some(invoke_end().as_str()));
        let path = at(&tag, &["content", "elements", "0"]);
        assert_eq!(
            at(path, &["begin"]).as_str(),
            Some(format!("<{DSML} parameter name=\"path\" string=\"true\">").as_str())
        );
        assert_eq!(dumps(at(path, &["content"])), dumps(&any_text_many(&[&mark_close()])));
        assert_eq!(at(path, &["end"]).as_str(), Some(param_end_nl().as_str()));
        let limit = at(&tag, &["content", "elements", "1"]);
        assert_eq!(at(limit, &["type"]).as_str(), Some("optional"));
        let limit_begin = at(limit, &["content", "elements", "0", "value"]).as_str().unwrap();
        assert_eq!(limit_begin, format!("<{DSML} parameter name=\"limit\" string=\"false\">"));
        let limit_val = at(limit, &["content", "elements", "1"]);
        assert_eq!(at(limit_val, &["type"]).as_str(), Some("json_schema"));
        assert_eq!(at(limit_val, &["json_schema", "type"]).as_str(), Some("integer"));
    }

    #[test]
    fn dsml_request_constraint_never_emits_qwen_tool_call_tags() {
        for fields in [
            "",
            r#", "tool_choice": "required""#,
            r#", "tool_choice": {"type": "function", "function": {"name": "read"}}"#,
            r#", "response_format": {"type": "json_object"}"#,
        ] {
            let body = v(&format!(r#"{{"tools": [{READ}, {LOOSE}]{fields}}}"#));
            let c = chat_form(&body, Some("deepseekv41")).unwrap().unwrap();
            let text = c.get("spec").and_then(Value::as_str).unwrap();
            assert!(!text.contains("<tool_call>"), "unexpected Qwen tag in DSML spec: {text}");
            assert!(text.contains(CALLS_OPEN), "missing DSML open tag in spec: {text}");
            assert!(text.contains(CALLS_CLOSE), "missing DSML close tag in spec: {text}");
        }
        let body = v(&format!(r#"{{"tools": [{READ}], "response_format": {{"type": "json_object"}}}}"#));
        let both = spec(&chat_form(&body, Some("deepseekv41")).unwrap());
        assert_eq!(at(&both, &["format", "type"]).as_str(), Some("or"));
        assert_eq!(
            dumps(at(&both, &["format", "elements", "1", "triggers"])),
            dumps(&Value::List(vec![Value::str(CALLS_OPEN)]))
        );
        assert!(matches!(at(&both, &["format", "elements", "1", "at_least_one"]), Value::Bool(true)));
    }

    #[test]
    fn unsafe_dsml_attr_parameter_name_and_compact_close_enum_are_refused() {
        let bad = v(r#"{"type": "function", "function": {"name": "f", "strict": true, "parameters": {
            "type": "object", "properties": {"a\"b": {"type": "string"}}, "required": ["a\"b"]}}}"#);
        let err = call_format(&bad, true).unwrap_err();
        assert_eq!(err.code.as_deref(), Some("constraint_keyword"));
        // Regression R2-M1: both spaced `</｜DSML｜ parameter>` and compact `</｜DSML｜parameter>` must be refused.
        for bad_val in [format!("a</{DSML} parameter>b"), format!("a</{DSML}parameter>b")] {
            let enum_tool = v(&format!(
                r#"{{"type": "function", "function": {{"name": "f", "strict": true, "parameters": {{
                    "type": "object", "properties": {{"x": {{"type": "string", "enum": ["ok", "{bad_val}"]}}}}}}}}}}"#
            ));
            let e = call_format(&enum_tool, true).unwrap_err();
            assert_eq!(e.code.as_deref(), Some("constraint_keyword"));
        }
    }

    #[test]
    fn grammar_output_round_trips_through_dsml_parser() {
        let tools = [v(READ)];
        let catalog = DsmlTools::from_tools(&tools);
        let sample = format!(
            "{CALLS_OPEN}\n<{DSML} invoke name=\"read\">\n\
             <{DSML} parameter name=\"path\" string=\"true\">src/main.rs</{DSML} parameter>\n\
             <{DSML} parameter name=\"limit\" string=\"false\">42</{DSML} parameter>\n\
             </{DSML} invoke>\n{CALLS_CLOSE}"
        );
        let reply = parse_dsml_reply(&sample, false, &catalog);
        assert_eq!(reply.calls.len(), 1);
        assert_eq!(reply.calls[0].name, "read");
        let parsed = crucible_chat::pyjson::loads(&reply.calls[0].arguments).unwrap();
        assert_eq!(parsed.get("path").and_then(Value::as_str), Some("src/main.rs"));
        assert!(matches!(parsed.get("limit"), Some(Value::Int(42))));
    }
}
