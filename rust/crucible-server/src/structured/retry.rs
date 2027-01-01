//! The grammar of a tool-call retry: the model already chose to call, so the calls are forced. The request passed its
//! checks before the first job, so a schema that has no grammar must never fail it here. Such a tool keeps only the
//! syntax of its call form.
use super::{
    any_text, deepseekv41, function_name, grammar_limits::GrammarBudget, grammar_work_budget, hy4, is_strict,
    nemochonk, tool_format_with,
};
use crate::dict;
use crate::error::ApiError;
use crucible_chat::glm5next::{
    ARG_KEY_END, ARG_KEY_START, ARG_VALUE_END, ARG_VALUE_START, TOOL_CALL_END, TOOL_CALL_START,
};
use crucible_chat::{Dict, Value};

/// The call form of GLM. Its request grammar is not available, so only a retry uses this name.
pub const GLM: &str = "glm5next";

/// The declared parameters of a tool, when a call can hold no other ones and each name fits in a tag.
pub(super) fn declared(tool: &Value) -> Option<&Dict> {
    let parameters = tool.get("function")?.get("parameters")?;
    let open = parameters.get("additionalProperties").is_some_and(|v| !matches!(v, Value::Bool(false)));
    let safe = |key: &String| !key.is_empty() && !key.contains(['"', '\'', '<', '>', '\r', '\n']);
    let properties = parameters.get("properties")?.as_dict()?;
    (!open && !properties.is_empty() && properties.keys().all(safe)).then_some(properties)
}

/// Any number of these parameter tags. The parser finds a missing or repeated parameter.
pub(super) fn arguments(mut tags: Vec<Value>) -> Value {
    let one = if tags.len() == 1 { tags.remove(0) } else { Value::Dict(dict! {"type" => "or", "elements" => tags}) };
    Value::Dict(dict! {"type" => "star", "content" => one})
}

fn tag(begin: String, content: Value, end: &str) -> Value {
    Value::Dict(dict! {"type" => "tag", "begin" => begin, "content" => content, "end" => end})
}

/// The syntax of a Qwen call: known parameter names with raw text.
fn qwen_frame(tool: &Value) -> Result<Value, ApiError> {
    let Some(properties) = declared(tool) else { return super::call_format(tool, false) };
    let tags = properties.keys().map(|key| super::parameter_tag(key, None)).collect();
    let begin = format!("<tool_call>\n<function={}>\n", function_name(tool));
    Ok(tag(begin, arguments(tags), "</function>\n</tool_call>"))
}

fn glm_frame(tool: &Value) -> Value {
    let begin = format!("{TOOL_CALL_START}{}", function_name(tool));
    let Some(properties) = declared(tool) else { return tag(begin, any_text(TOOL_CALL_END), TOOL_CALL_END) };
    let argument = |key: &String| {
        tag(format!("{ARG_KEY_START}{key}{ARG_KEY_END}{ARG_VALUE_START}"), any_text(ARG_VALUE_END), ARG_VALUE_END)
    };
    tag(begin, arguments(properties.keys().map(argument).collect()), TOOL_CALL_END)
}

/// The format of a strict tool in the form of the family.
fn strict_call(tool: &Value, form: Option<&str>) -> Result<Value, ApiError> {
    match form {
        Some("hy4") => hy4::call_format(tool, true),
        Some("deepseekv41") => deepseekv41::call_format(tool, true),
        Some("nemochonk") => nemochonk::call_format(tool, true),
        _ => super::call_format(tool, true),
    }
}

fn loosened(tool: &Value) -> Value {
    let mut tool = tool.clone();
    if let Value::Dict(d) = &mut tool {
        if let Some(Value::Dict(function)) = d.get_mut("function") {
            function.insert("strict".into(), Value::Bool(false));
        }
    }
    tool
}

/// The tools with strict only where the schema has a grammar inside the limits of one request.
fn supported(tools: &[Value], form: Option<&str>) -> Vec<Value> {
    let empty = Value::Dict(Dict::new());
    let (mut nodes, mut budget) = (grammar_work_budget(), GrammarBudget::new());
    let mut fits = |tool: &Value| {
        let parameters = tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&empty);
        // A schema that fails is not in the grammar, so its part of the limits stays free.
        let (mut trial_nodes, mut trial_budget) = (nodes.clone(), budget.clone());
        let fits = strict_call(tool, form).is_ok()
            && trial_nodes.inspect(parameters).is_ok()
            && trial_budget.check(parameters, "tools").is_ok();
        if fits {
            (nodes, budget) = (trial_nodes, trial_budget);
        }
        fits
    };
    tools.iter().map(|tool| if is_strict(tool) && !fits(tool) { loosened(tool) } else { tool.clone() }).collect()
}

/// The constraint that makes the output one or more calls of the request's tools, or None without such a grammar.
/// tool_choice auto becomes required. A named choice and parallel_tool_calls keep their effect.
pub fn forced_call(tools: &[Value], choice: &Value, parallel: bool, form: Option<&str>) -> Option<Value> {
    let named = choice.get("function").and_then(|f| f.get("name")).and_then(Value::as_str);
    let choice = if named.is_some() { choice.clone() } else { Value::str("required") };
    let tools: Vec<Value> =
        tools.iter().filter(|tool| named.is_none_or(|name| function_name(tool) == name)).cloned().collect();
    if tools.is_empty() {
        return None;
    }
    let tools = supported(&tools, form);
    let format = match form {
        Some("hy4") => hy4::tool_format(&tools, &choice, parallel).ok()??,
        Some("deepseekv41") => deepseekv41::tool_format_with(&tools, &choice, parallel, |tool| {
            if is_strict(tool) {
                deepseekv41::call_format(tool, true)
            } else {
                deepseekv41::frame(tool)
            }
        })
        .ok()??,
        Some("nemochonk") => match nemochonk::tool_format(&tools, &choice, parallel, false).ok()?? {
            nemochonk::BuiltCalls::Block(format) | nemochonk::BuiltCalls::AutoWithAnswer(format) => format,
        },
        _ => {
            let calls = tool_format_with(&tools, &choice, parallel, |tool| match form {
                Some(GLM) => Ok(glm_frame(tool)),
                _ if is_strict(tool) => super::call_format(tool, true),
                _ => qwen_frame(tool),
            });
            match calls.ok()?? {
                super::Calls::Format(format) => format,
                super::Calls::Auto(_) => return None,
            }
        }
    };
    let spec =
        super::compact_spec(&Value::Dict(dict! {"type" => "structural_tag", "format" => format}), "tools").ok()?;
    // The thought is closed in the prompt, so the grammar starts at the first token.
    Some(Value::Dict(dict! {"kind" => "structural_tag", "spec" => spec, "reasoning" => 0i64}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structured::testing::{spec, v};

    const FORMS: [Option<&str>; 5] = [None, Some("hy4"), Some("deepseekv41"), Some("nemochonk"), Some(GLM)];

    fn tool(name: &str, strict: bool, parameters: &str) -> Value {
        v(&format!(
            r#"{{"type":"function","function":{{"name":"{name}","strict":{strict},"parameters":{parameters}}}}}"#
        ))
    }

    #[test]
    fn an_oversized_named_retry_is_skipped_for_this_request_only() {
        let choice = v(r#"{"type":"function","function":{"name":"read"}}"#);
        let entries = (0..8300).map(|n| format!(r#""p{n:04}":{{}}"#)).collect::<Vec<_>>().join(",");
        let large = tool("read", false, &format!(r#"{{"type":"object","properties":{{{entries}}}}}"#));
        assert!(forced_call(&[large], &choice, false, None).is_none());
        let small = tool("read", false, r#"{"type":"object","properties":{"path":{}}}"#);
        assert!(forced_call(&[small], &choice, false, None).is_some());
    }

    fn text(tools: &[Value], choice: &Value, parallel: bool, form: Option<&str>) -> String {
        let constraint =
            forced_call(tools, choice, parallel, form).unwrap_or_else(|| panic!("no grammar for {form:?}"));
        assert!(matches!(constraint.get("reasoning"), Some(Value::Int(0))));
        crucible_chat::pyjson::dumps(&spec(&Some(constraint)))
    }

    /// CRUCIBLE_RETRY_SPECS names a file that gets one spec for each line, for a check with the grammar compiler.
    #[test]
    fn each_family_forces_a_call_in_its_own_form() {
        let path =
            r#"{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"}},"required":["path"]}"#;
        let marks = [
            "<function=read>",
            "<tool_call:opensource>read",
            "invoke name=\\\"read\\\"",
            "\"token\": 9",
            "<tool_call>read",
        ];
        let mut specs = vec![];
        for (form, mark) in FORMS.into_iter().zip(marks) {
            for strict in [false, true] {
                for (tools, parallel) in [
                    (vec![tool("read", strict, path)], false),
                    (vec![tool("read", strict, path), tool("ls", false, r#"{"type":"object"}"#)], true),
                ] {
                    let spec = text(&tools, &Value::str("auto"), parallel, form);
                    assert!(spec.contains(mark), "{form:?} {spec}");
                    assert!(!spec.contains("triggered_tags") && !spec.contains("token_dispatch"), "{form:?} {spec}");
                    specs.push(format!(
                        r#"{{"form":"{}","strict":{strict},"parallel":{parallel},"spec":{spec}}}"#,
                        form.unwrap_or("qwen")
                    ));
                }
            }
        }
        if let Some(path) = std::env::var_os("CRUCIBLE_RETRY_SPECS") {
            std::fs::write(path, specs.join("\n")).unwrap();
        }
    }

    #[test]
    fn a_named_choice_forces_only_its_tool() {
        let tools = [tool("read", false, "{}"), tool("ls", false, "{}")];
        let named = v(r#"{"type":"function","function":{"name":"ls"}}"#);
        for form in FORMS {
            let spec = text(&tools, &named, true, form);
            assert!(spec.contains("ls") && !spec.contains("read"), "{form:?} {spec}");
        }
        let unknown = v(r#"{"type":"function","function":{"name":"rm"}}"#);
        assert!(FORMS.into_iter().all(|form| forced_call(&tools, &unknown, true, form).is_none()));
    }

    #[test]
    fn a_schema_without_a_grammar_keeps_only_the_syntax() {
        let good = r#"{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}"#;
        for bad in [
            r#"{"type":"object","properties":{"x":{"type":"string","not":{"const":"a"}}}}"#,
            r#"{"type":"object","properties":{"x":{"type":"integer","multipleOf":3}},"required":["x"]}"#,
            r#"{"type":"object","properties":{},"required":["x"],"patternProperties":{"^a":{}}}"#,
            r#"{"type":"object","properties":{"x":{"type":"string","pattern":"^(a|b){1,9999}$"}}}"#,
        ] {
            let tools = [tool("odd", true, bad), tool("read", true, good)];
            for form in FORMS {
                let spec = text(&tools, &Value::str("auto"), true, form);
                assert!(spec.contains("odd") && spec.contains("read"), "{form:?} {spec}");
                assert!(!spec.contains("multipleOf") && !spec.contains("9999"), "{form:?} {spec}");
            }
        }
    }

    /// A schema over a limit is not in the grammar, so it takes nothing from the limits of the next tool.
    #[test]
    fn a_tool_over_a_limit_takes_no_room_from_the_next_tool() {
        // The JSON form of the arguments takes a pattern.
        let form = Some("nemochonk");
        let field = |i: usize| format!(r#""f{i}":{{"type":"string","pattern":"^a$"}}"#);
        let fields: Vec<String> = (0..65).map(field).collect();
        let odd = format!(
            r#"{{"type":"object","properties":{{{}}},"required":["f0"],"additionalProperties":false}}"#,
            fields.join(",")
        );
        let good = r#"{"type":"object","properties":{"code":{"type":"string","pattern":"^[A-Z]{3}$"}},"required":["code"],"additionalProperties":false}"#;
        let tools = supported(&[tool("odd", true, &odd), tool("good", true, good)], form);
        assert_eq!(tools.iter().map(is_strict).collect::<Vec<_>>(), [false, true]);
        let spec = text(&tools, &Value::str("auto"), true, form);
        assert!(spec.contains("[A-Z]{3}") && !spec.contains("^a$"), "{spec}");
    }

    #[test]
    fn open_or_unsafe_parameters_stay_free_text() {
        for parameters in [
            r#"{"type":"object","properties":{"a":{}},"additionalProperties":true}"#,
            r#"{"type":"object","properties":{"a>b":{}}}"#,
            r#"{"type":"object"}"#,
            "{}",
        ] {
            assert!(declared(&tool("read", false, parameters)).is_none(), "{parameters}");
        }
    }
}
