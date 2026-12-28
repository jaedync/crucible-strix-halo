//! server/hy4_structured.py: the Hy4-flash call grammar, xgrammar structural tags in the Hy4 tag form
//! (server/hy4_format.py). The calls sit back-to-back with no separator inside <tool_calls>...</tool_calls>. A strict
//! tool's value gets its schema's grammar: raw text for a string, JSON for another type.
use super::{const_string, crash, function_name, is_strict, parameter_value_with, strict_arguments, TagBudget};
use crate::dict;
use crate::error::ApiError;
use crucible_chat::{Dict, Value};

// The server/hy4_format.py tags.
#[cfg(test)]
use crucible_chat::tools::hy4::SUFFIX;
use crucible_chat::tools::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};

fn tag(begin: &str, content: Value, end: &str) -> Value {
    Value::Dict(dict! {"type" => "tag", "begin" => begin, "content" => content, "end" => end})
}

fn any_text(exclude: &str) -> Value {
    Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str(exclude)]})
}

/// hy4_structured.argument_tag.
fn argument_tag(key: &str, value: Option<Value>) -> Value {
    let begin = format!("{ARG_KEY}{key}{ARG_KEY_END}{ARG_VALUE}");
    match value {
        None => tag(&begin, any_text(ARG_VALUE_END), ARG_VALUE_END),
        Some(value) => Value::Dict(dict! {
            "type" => "sequence", "elements" => vec![const_string(&begin), value, const_string(ARG_VALUE_END)],
        }),
    }
}

/// hy4_structured.call_format: one call of \`tool\`. A tool that is not strict takes any argument text.
pub fn call_format(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    call_format_with(tool, strict, &mut TagBudget::default())
}

pub(crate) fn call_format_with(tool: &Value, strict: bool, tags: &mut TagBudget) -> Result<Value, ApiError> {
    let begin = format!("{CALL}{}", function_name(tool));
    if !strict {
        return Ok(tag(&begin, any_text(CALL_END), CALL_END));
    }
    let default = Value::Dict(dict! {"type" => "object", "properties" => Dict::new()});
    let root = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&default);
    let elements = strict_arguments(root, tags, |key, schema, budget, tags| {
        Ok(argument_tag(key, parameter_value_with(schema, root, "tools", budget, ARG_VALUE_END, tags)?))
    })?;
    let content = if elements.is_empty() {
        const_string("")
    } else {
        Value::Dict(dict! {"type" => "sequence", "elements" => elements})
    };
    Ok(tag(&begin, content, CALL_END))
}

/// hy4_structured.tool_format: the format for tool_choice auto, required or named; None for none or no tools.
pub fn tool_format(tools: &[Value], choice: &Value, parallel: bool) -> Result<Option<Value>, ApiError> {
    tool_format_limited(tools, choice, parallel, &mut TagBudget::default())
}

pub(super) fn tool_format_limited(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    budget: &mut TagBudget,
) -> Result<Option<Value>, ApiError> {
    if tools.is_empty() || choice.as_str() == Some("none") {
        return Ok(None);
    }
    let named = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    if matches!(choice, Value::Dict(_)) && named.is_none() {
        return Err(crash("TypeError", "the named tool choice has no name"));
    }
    let selected = tools.iter().filter(|tool| named.is_none_or(|n| function_name(tool) == n));
    let tags = super::collect_tags(selected, false, |tool| call_format_with(tool, is_strict(tool), budget))?;
    if tags.is_empty() {
        return Err(crash("StopIteration", ""));
    }
    let calls = Value::Dict(dict! {
        "type" => "tags_with_separator", "tags" => tags, "separator" => "", "at_least_one" => true,
        "stop_after_first" => named.is_some() || !parallel,
    });
    if choice.as_str() == Some("auto") {
        let block = tag(CALLS, calls, CALLS_END);
        return Ok(Some(Value::Dict(dict! {
            "type" => "triggered_tags", "triggers" => vec![Value::str(CALLS)], "tags" => vec![block],
            "at_least_one" => false, "stop_after_first" => true,
        })));
    }
    Ok(Some(Value::Dict(dict! {
        "type" => "sequence", "elements" => vec![const_string(CALLS), calls, const_string(CALLS_END)],
    })))
}

/// server/tests/test_hy4_structured.py.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::testing::{chat_form, spec, v};
    use crucible_chat::pyjson::dumps;

    const READ: &str = r#"{"type": "function", "function": {"name": "read", "strict": true, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}}}"#;
    const LOOSE: &str =
        r#"{"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}"#;

    #[test]
    fn tags_have_the_suffix() {
        for (tag, name) in [(CALLS, "<tool_calls"), (CALL_END, "</tool_call"), (ARG_VALUE_END, "</arg_value")] {
            assert_eq!(tag, format!("{name}{SUFFIX}>"));
        }
    }

    /// Every const string of a format tree, in order (test_hy4_structured.flatten).
    fn flatten(node: &Value) -> Vec<String> {
        match node {
            Value::Dict(d) => {
                let mut out = vec![];
                if d.get("type").and_then(Value::as_str) == Some("const_string") {
                    out.push(d["value"].as_str().unwrap().to_string());
                }
                for key in ["begin", "content", "elements", "tags", "end"] {
                    match d.get(key) {
                        Some(Value::Str(s)) => out.push(s.clone()),
                        Some(other) => out.extend(flatten(other)),
                        None => {}
                    }
                }
                out
            }
            Value::List(items) => items.iter().flat_map(flatten).collect(),
            _ => vec![],
        }
    }

    fn at<'a>(value: &'a Value, path: &[&str]) -> &'a Value {
        path.iter().fold(value, |node, part| match (node, part.parse::<usize>()) {
            (Value::List(items), Ok(i)) => &items[i],
            _ => node.get(part).unwrap_or_else(|| panic!("no {part}")),
        })
    }

    #[test]
    fn a_strict_call_has_the_hy4_tags_and_typed_values() {
        let tag = call_format(&v(READ), true).unwrap();
        assert_eq!(at(&tag, &["type"]).as_str(), Some("tag"));
        assert_eq!(at(&tag, &["begin"]).as_str(), Some(format!("{CALL}read").as_str()));
        assert_eq!(at(&tag, &["end"]).as_str(), Some(CALL_END));
        let path = at(&tag, &["content", "elements", "0"]);
        assert_eq!(at(path, &["begin"]).as_str(), Some(format!("{ARG_KEY}path{ARG_KEY_END}{ARG_VALUE}").as_str()));
        assert_eq!(dumps(at(path, &["content"])), dumps(&any_text(ARG_VALUE_END)));
        let limit = at(&tag, &["content", "elements", "1"]);
        assert_eq!(at(limit, &["type"]).as_str(), Some("optional"));
        let value = at(limit, &["content", "elements", "1"]);
        assert_eq!(at(value, &["type"]).as_str(), Some("json_schema"));
        assert_eq!(at(value, &["json_schema", "type"]).as_str(), Some("integer"));
    }

    #[test]
    fn a_loose_call_takes_any_argument_text() {
        let tag = call_format(&v(LOOSE), false).unwrap();
        assert_eq!(dumps(at(&tag, &["content"])), dumps(&any_text(CALL_END)));
    }

    fn enum_tool(values: &[&str]) -> Value {
        let items: Vec<Value> = values.iter().map(|s| Value::str(*s)).collect();
        let a = Value::Dict(crate::dict! {"type" => "string", "enum" => items});
        let parameters =
            Value::Dict(crate::dict! {"type" => "object", "properties" => Value::Dict(crate::dict! {"a" => a})});
        Value::Dict(crate::dict! {
            "type" => "function",
            "function" => Value::Dict(crate::dict! {"name" => "x", "strict" => true, "parameters" => parameters}),
        })
    }

    #[test]
    fn a_string_enum_with_the_end_tag_is_refused_and_the_qwen_end_tag_is_text() {
        assert!(call_format(&enum_tool(&["ok", &format!("no{ARG_VALUE_END}")]), true).is_err());
        let tag = call_format(&enum_tool(&["ok", "a</parameter>b"]), true).unwrap();
        assert!(flatten(&tag).contains(&"a</parameter>b".to_string()));
    }

    #[test]
    fn required_wraps_the_calls_in_the_block_tags() {
        let fmt = tool_format(&[v(READ), v(LOOSE)], &Value::str("required"), true).unwrap().unwrap();
        let strings = flatten(&fmt);
        assert_eq!((strings[0].as_str(), strings[strings.len() - 1].as_str()), (CALLS, CALLS_END));
        assert_eq!(at(&fmt, &["elements", "1", "type"]).as_str(), Some("tags_with_separator"));
        assert_eq!(at(&fmt, &["elements", "1", "separator"]).as_str(), Some(""));
    }

    #[test]
    fn a_named_choice_has_one_call() {
        let choice = v(r#"{"type": "function", "function": {"name": "read"}}"#);
        let fmt = tool_format(&[v(READ), v(LOOSE)], &choice, true).unwrap().unwrap();
        let middle = at(&fmt, &["elements", "1"]);
        let begins: Vec<&str> =
            at(middle, &["tags"]).as_list().unwrap().iter().map(|t| at(t, &["begin"]).as_str().unwrap()).collect();
        assert_eq!(begins, vec![format!("{CALL}read")]);
        assert!(matches!(middle.get("stop_after_first"), Some(Value::Bool(true))));
    }

    #[test]
    fn auto_and_the_parallel_flag() {
        let fmt = tool_format(&[v(READ)], &Value::str("auto"), true).unwrap().unwrap();
        assert_eq!(at(&fmt, &["type"]).as_str(), Some("triggered_tags"));
        assert_eq!(dumps(at(&fmt, &["triggers"])), dumps(&Value::List(vec![Value::str(CALLS)])));
        assert_eq!(at(&fmt, &["tags", "0", "begin"]).as_str(), Some(CALLS));
        let one = tool_format(&[v(READ)], &Value::str("required"), false).unwrap().unwrap();
        assert!(matches!(at(&one, &["elements", "1", "stop_after_first"]), Value::Bool(true)));
        assert!(tool_format(&[v(READ)], &Value::str("none"), true).unwrap().is_none());
    }

    fn hy4_spec(fields: &str) -> Value {
        let body = v(&format!(r#"{{"tools": [{READ}]{fields}}}"#));
        spec(&chat_form(&body, Some("hy4")).unwrap())
    }

    #[test]
    fn the_request_constraint_uses_the_hy4_form() {
        let required = hy4_spec(r#", "tool_choice": "required""#);
        assert_eq!(dumps(at(&required, &["format", "elements", "0"])), dumps(&crate::structured::const_string(CALLS)));
        assert_eq!(dumps(at(&hy4_spec(""), &["format", "triggers"])), dumps(&Value::List(vec![Value::str(CALLS)])));
        let both = hy4_spec(r#", "response_format": {"type": "json_object"}"#);
        assert_eq!(at(&both, &["format", "type"]).as_str(), Some("or"));
        assert_eq!(
            dumps(at(&both, &["format", "elements", "1", "triggers"])),
            dumps(&Value::List(vec![Value::str(CALLS)]))
        );
        assert!(matches!(at(&both, &["format", "elements", "1", "at_least_one"]), Value::Bool(true)));
        let body = v(&format!(r#"{{"tools": [{READ}], "tool_choice": "required"}}"#));
        let qwen = chat_form(&body, None).unwrap().unwrap();
        let text = qwen.get("spec").and_then(Value::as_str).unwrap();
        assert!(text.contains("<tool_call>") && !text.contains(CALLS));
    }

    #[test]
    fn missing_named_choice_is_refused_instead_of_empty_tags() {
        let missing = v(r#"{"type": "function", "function": {"name": "missing"}}"#);
        assert!(tool_format(&[v(READ)], &missing, true).is_err());
    }
}
