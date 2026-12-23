//! Mistral v15 (NemoChonk) native token-delimited tool-call grammar (`xgrammar` structural tags).
//!
//! Matches the exact wire form rendered by `crucible_chat::nemochonk::prompt` and parsed by
//! `crucible_chat::nemochonk::Parser`:
//! `[TOOL_CALLS]` (token 9) `<name>` `[ARGS]` (token 32) `<json_object>`.
//! Control tokens are matched by exact Tekken token ID (`{"type": "token", "token": id}`), never by
//! literal text spelling, so `"[TOOL_CALLS]"` inside a JSON string remains ordinary text.
use super::format_grammar::grammar_schema;
use super::schema_exact::check_exact;
use super::{const_string, crash, function_name, grammar_work_budget, is_strict, limit_only, MAX_WHITESPACE};
use crate::dict;
use crate::error::ApiError;
use crucible_chat::nemochonk::{ARGS, TOOL_CALLS};
use crucible_chat::tools::schema::{resolve, types, TypeSet, WorkBudget};
use crucible_chat::tools::ToolError;
use crucible_chat::{Dict, Value};

fn token(id: u32) -> Value {
    Value::Dict(dict! {"type" => "token", "token" => i64::from(id)})
}

/// True iff every value permitted by `schema` (after `check_exact`) is a JSON object.
fn only_objects(schema: &Value, root: &Value, depth: usize, budget: &mut WorkBudget) -> Result<bool, ToolError> {
    budget.visit(depth)?;
    let resolved = resolve(schema, root, 0, budget)?;
    let Value::Dict(d) = resolved else {
        return Ok(false);
    };
    if let Some(value) = d.get("const") {
        return Ok(matches!(value, Value::Dict(_)));
    }
    if let Some(Value::List(items)) = d.get("enum") {
        return Ok(!items.is_empty() && items.iter().all(|v| matches!(v, Value::Dict(_))));
    }
    if let Some(Value::List(branches)) = d.get("anyOf") {
        if branches.is_empty() {
            return Ok(false);
        }
        for branch in branches {
            if !only_objects(branch, root, depth + 1, budget)? {
                return Ok(false);
            }
        }
        return Ok(true);
    }
    let object_only = TypeSet::of("object").expect("object type");
    let declared = types(resolved, root, depth, budget)?;
    Ok(declared == object_only)
}

fn args_schema_for(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    let default_object = Value::Dict(dict! {"type" => "object"});
    if !strict {
        return Ok(Value::Dict(dict! {
            "type" => "json_schema",
            "json_schema" => default_object,
            "max_whitespace_cnt" => MAX_WHITESPACE,
        }));
    }
    let default_params = Value::Dict(dict! {"type" => "object", "properties" => Dict::new()});
    let parameters = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&default_params);
    let mut budget = grammar_work_budget();
    let resolved = resolve(parameters, parameters, 0, &mut budget).map_err(limit_only("tools"))?;
    if matches!(resolved, Value::Bool(false)) {
        return Err(ApiError::param("A strict tool's parameters schema is false: no call matches it.", "tools")
            .with_code("constraint_impossible"));
    }
    check_exact(parameters, "tools", false)?;
    let unconstrained_root = matches!(resolved, Value::Bool(true))
        || matches!(resolved, Value::Dict(d) if !["type", "$ref", "anyOf", "oneOf", "allOf", "const", "enum", "properties"]
            .iter()
            .any(|k| d.contains_key(*k)));
    let schema = if unconstrained_root {
        default_object
    } else {
        if !only_objects(parameters, parameters, 0, &mut budget).map_err(limit_only("tools"))? {
            return Err(ApiError::param("A strict tool's parameters schema must describe a JSON object.", "tools")
                .with_code("constraint_impossible"));
        }
        let mut s = grammar_schema(parameters);
        if let Value::Dict(d) = &mut s {
            let has_combinator = ["type", "$ref", "anyOf", "oneOf", "allOf", "const", "enum"]
                .iter()
                .any(|k| d.contains_key(*k));
            if !has_combinator {
                d.insert("type".into(), Value::str("object"));
            }
        }
        s
    };
    Ok(Value::Dict(dict! {
        "type" => "json_schema",
        "json_schema" => schema,
        "max_whitespace_cnt" => MAX_WHITESPACE,
    }))
}

/// One NemoChonk tool call body after the leading `[TOOL_CALLS]` token: `<name> [ARGS] <json_object>`.
pub fn call_body(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    let name = function_name(tool);
    let args = args_schema_for(tool, strict)?;
    Ok(Value::Dict(dict! {
        "type" => "sequence",
        "elements" => vec![const_string(name), token(ARGS), args],
    }))
}

/// One complete NemoChonk tool call: `[TOOL_CALLS] <name> [ARGS] <json_object>`.
pub fn call_format(tool: &Value, strict: bool) -> Result<Value, ApiError> {
    let name = function_name(tool);
    let args = args_schema_for(tool, strict)?;
    Ok(Value::Dict(dict! {
        "type" => "sequence",
        "elements" => vec![token(TOOL_CALLS), const_string(name), token(ARGS), args],
    }))
}

/// Structural-tag constraint that allows any regular token (and EOS) while excluding NemoChonk's
/// native tool-call control tokens (`[TOOL_CALLS]` and `[ARGS]`) at sampling time.
pub fn forbid_tool_tokens() -> Result<Value, ApiError> {
    let format = Value::Dict(dict! {
        "type" => "any_tokens",
        "exclude_tokens" => vec![Value::Int(i64::from(TOOL_CALLS)), Value::Int(i64::from(ARGS))],
    });
    let spec = super::compact(&Value::Dict(dict! {"type" => "structural_tag", "format" => format}))?;
    Ok(Value::Dict(dict! {"kind" => "structural_tag", "spec" => spec}))
}

/// True when `constraint` matches [`forbid_tool_tokens`] (a token-exclusion mask that still permits free text
/// and user `stop` strings).
pub(crate) fn is_tool_token_mask(constraint: &Value) -> bool {
    static MASK: std::sync::OnceLock<Option<Value>> = std::sync::OnceLock::new();
    MASK.get_or_init(|| forbid_tool_tokens().ok())
        .as_ref()
        .is_some_and(|mask| crucible_chat::value::py_eq(constraint, mask))
}

/// Built NemoChonk tool-call grammar: either a complete call block (for `required`, named, or `auto`
/// without `response_format`) or a `calls_sequence` that `structured::constraint` pairs with
/// `answer_format` under `or` when `response_format` is also set.
pub enum BuiltCalls {
    Block(Value),
    AutoWithAnswer(Value),
}

/// NemoChonk structural-tag format for `auto`, `required`, or named `tool_choice`; `None` for `none`/empty.
pub fn tool_format(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    has_answer: bool,
) -> Result<Option<BuiltCalls>, ApiError> {
    if tools.is_empty() || choice.as_str() == Some("none") {
        return Ok(None);
    }
    let named = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    if matches!(choice, Value::Dict(_)) && named.is_none() {
        return Err(crash("TypeError", "the named tool choice has no name"));
    }
    let bodies = tools
        .iter()
        .filter(|tool| named.is_none_or(|n| function_name(tool) == n))
        .map(|tool| call_body(tool, is_strict(tool)))
        .collect::<Result<Vec<_>, _>>()?;
    if bodies.is_empty() {
        return Err(crash("StopIteration", ""));
    }
    let one_body = if bodies.len() == 1 {
        bodies.into_iter().next().expect("nonempty")
    } else {
        Value::Dict(dict! {"type" => "or", "elements" => bodies})
    };
    let one_call = Value::Dict(dict! {
        "type" => "sequence",
        "elements" => vec![token(TOOL_CALLS), one_body.clone()],
    });
    let allow_more = named.is_none() && parallel;
    let calls_sequence = if allow_more {
        Value::Dict(dict! {
            "type" => "sequence",
            "elements" => vec![one_call.clone(), Value::Dict(dict! {"type" => "star", "content" => one_call.clone()})],
        })
    } else {
        one_call.clone()
    };
    if choice.as_str() == Some("auto") {
        if has_answer {
            return Ok(Some(BuiltCalls::AutoWithAnswer(calls_sequence)));
        }
        // Free prose with strict tool enforcement: trigger on exact token 9 ([TOOL_CALLS]), forbid stray
        // token 32 ([ARGS]) in prose, and stop after the tool call group (matching nemochonk::Parser).
        let after_trigger = if allow_more {
            Value::Dict(dict! {
                "type" => "sequence",
                "elements" => vec![one_body, Value::Dict(dict! {"type" => "star", "content" => one_call})],
            })
        } else {
            one_body
        };
        let dispatch = Value::Dict(dict! {
            "type" => "token_dispatch",
            "rules" => vec![Value::List(vec![Value::Int(i64::from(TOOL_CALLS)), after_trigger])],
            "loop" => false,
            "exclude_tokens" => vec![Value::Int(i64::from(ARGS))],
        });
        return Ok(Some(BuiltCalls::Block(dispatch)));
    }
    Ok(Some(BuiltCalls::Block(calls_sequence)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::testing::{chat_form, spec, v};

    const READ: &str = r#"{"type": "function", "function": {"name": "read", "strict": true, "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"], "additionalProperties": false}}}"#;
    const LOOSE: &str =
        r#"{"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}"#;

    #[test]
    fn json_schema_and_json_object_without_tools_build_direct_constraints() {
        let obj = chat_form(&v(r#"{"response_format": {"type": "json_object"}}"#), Some("nemochonk")).unwrap().unwrap();
        assert_eq!(obj.get("kind").and_then(Value::as_str), Some("json_object"));
        let schema = chat_form(
            &v(r#"{"response_format": {"type": "json_schema", "json_schema": {"name": "r", "strict": true, "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": false}}}}"#),
            Some("nemochonk"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(schema.get("kind").and_then(Value::as_str), Some("json_schema"));
    }

    #[test]
    fn tools_with_json_schema_build_or_with_token_id_calls_never_qwen_tags() {
        let body = v(&format!(
            r#"{{"tools": [{READ}, {LOOSE}], "response_format": {{"type": "json_schema", "json_schema": {{"name": "ans", "strict": true, "schema": {{"type": "object", "properties": {{"answer": {{"type": "string"}}}}, "required": ["answer"], "additionalProperties": false}}}}}}}}"#
        ));
        let c = chat_form(&body, Some("nemochonk")).unwrap().unwrap();
        assert_eq!(c.get("kind").and_then(Value::as_str), Some("structural_tag"));
        let raw = c.get("spec").and_then(Value::as_str).unwrap().to_string();
        assert!(!raw.contains("<tool_call>"), "unexpected Qwen tag in NemoChonk spec: {raw}");
        let parsed = spec(&Some(c));
        let fmt = parsed.get("format").unwrap();
        assert_eq!(fmt.get("type").and_then(Value::as_str), Some("or"));
        let elems = fmt.get("elements").unwrap().as_list().unwrap();
        assert_eq!(elems.len(), 2);
        assert_eq!(elems[0].get("type").and_then(Value::as_str), Some("json_schema"));
        assert!(raw.contains(r#""token":9"#));
        assert!(raw.contains(r#""token":32"#));
    }

    #[test]
    fn auto_non_strict_tools_without_response_format_stays_unconstrained() {
        let body = v(&format!(r#"{{"tools": [{LOOSE}]}}"#));
        assert!(chat_form(&body, Some("nemochonk")).unwrap().is_none());
    }

    #[test]
    fn auto_strict_tool_uses_token_dispatch_and_required_uses_sequence() {
        let auto = chat_form(&v(&format!(r#"{{"tools": [{READ}]}}"#)), Some("nemochonk")).unwrap().unwrap();
        let auto_fmt = spec(&Some(auto)).get("format").cloned().unwrap();
        assert_eq!(auto_fmt.get("type").and_then(Value::as_str), Some("token_dispatch"));

        let req = chat_form(&v(&format!(r#"{{"tools": [{READ}], "tool_choice": "required"}}"#)), Some("nemochonk"))
            .unwrap()
            .unwrap();
        let req_fmt = spec(&Some(req)).get("format").cloned().unwrap();
        assert_eq!(req_fmt.get("type").and_then(Value::as_str), Some("sequence"));
    }

    #[test]
    fn strict_tool_refuses_any_non_object_root_branch() {
        for bad_params in [
            r#"{"anyOf": [{"type": "object", "properties": {"a": {"type": "integer"}}}, {"type": "string"}]}"#,
            r#"{"anyOf": [{"type": "object", "properties": {"a": {"type": "integer"}}}, {}]}"#,
            r#"{"oneOf": [{"type": "object"}, {"type": "integer"}]}"#,
            r#"{"type": ["object", "string"]}"#,
            r#"{"const": "not-an-object"}"#,
            r#"{"enum": [{"a": 1}, "not-an-object"]}"#,
        ] {
            let body = v(&format!(
                r#"{{"tools": [{{"type": "function", "function": {{"name": "f", "strict": true, "parameters": {bad_params}}}}}]}}"#
            ));
            let err = chat_form(&body, Some("nemochonk")).unwrap_err();
            assert_eq!(err.status, 400, "expected 400 for {bad_params}, got {err:?}");
        }
        let all_obj = v(r#"{"tools": [{"type": "function", "function": {"name": "f", "strict": true, "parameters": {"anyOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false}, {"type": "object", "properties": {"b": {"type": "string"}}, "required": ["b"], "additionalProperties": false}]}}}]}"#);
        assert!(chat_form(&all_obj, Some("nemochonk")).unwrap().is_some());
    }

    #[test]
    fn forbid_tool_tokens_excludes_tool_calls_and_args() {
        let c = forbid_tool_tokens().unwrap();
        assert_eq!(c.get("kind").and_then(Value::as_str), Some("structural_tag"));
        let parsed = spec(&Some(c));
        let fmt = parsed.get("format").unwrap();
        assert_eq!(fmt.get("type").and_then(Value::as_str), Some("any_tokens"));
        let ids: Vec<i64> = fmt
            .get("exclude_tokens")
            .and_then(Value::as_list)
            .unwrap()
            .iter()
            .filter_map(|x| match x {
                Value::Int(i) => Some(*i),
                _ => None,
            })
            .collect();
        assert_eq!(ids, vec![i64::from(TOOL_CALLS), i64::from(ARGS)]);
    }
}
