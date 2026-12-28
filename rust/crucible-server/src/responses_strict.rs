//! server/responses_strict.py: the strict flag of a /v1/responses function tool that has none, as OpenAI's Responses
//! API does.
//!
//! A tool with no strict (absent or null) gets strict true when the chat path's strict checks accept it: the tool
//! checks (tool_requests.validate_tools), the strict call grammar (structured.call_format) and the grammar limits of
//! the whole request (grammar_limits.GrammarBudget: the answer format and the explicit strict tools first, then the
//! tools with no strict in list order). Else it gets strict false and no grammar, with no error. On an engine with no
//! structured output no grammar can hold a tool, so each one falls back. An explicit strict keeps its value and errors.
//! On an engine with no structured output the template renders only the strict flags that the client sent
//! (prompt_request), so the prompt there stays the prompt before this default.
use crate::request::Request;
use crate::responses_api::MAX_TOOLS;
use crate::structured::{call_format, grammar_limits::GrammarBudget, grammar_work_budget};
use crate::tool_requests::function_name;
use crucible_chat::tools::schema::{
    check_schema, json_value, WorkBudget, MAX_GRAMMAR_SCHEMA_NODES, MAX_SCHEMA_BYTES, MAX_SCHEMA_NODES,
};
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use std::collections::BTreeSet;

/// The (GrammarBudget, WorkBudget) pair of the grammar limits.
type Budget = (GrammarBudget, WorkBudget);

/// Minimum WorkBudget footprint of an empty object schema `{}`.
const MIN_SCHEMA_NODES: usize = 1;
const MIN_SCHEMA_BYTES: usize = 2;
const MIN_INSPECT_WORK: i64 = 1;
const MIN_VALIDATE_WORK: i64 = 5;

fn can_fit_minimal(budget: &WorkBudget, max_nodes: usize, min_work: i64) -> bool {
    let (remaining, nodes, bytes, _) = budget.counters();
    remaining >= min_work && nodes + MIN_SCHEMA_NODES <= max_nodes && bytes + MIN_SCHEMA_BYTES <= MAX_SCHEMA_BYTES
}

fn is_named_choice(choice: Option<&Value>) -> bool {
    choice.and_then(|c| c.get("function")).and_then(|f| f.get("name")).is_some_and(|n| !n.is_null())
}

/// {"type": "object", "properties": {}}: the parameters of a function with none.
fn empty_parameters() -> Value {
    Value::Dict(crate::dict! {"type" => "object", "properties" => Dict::new()})
}

/// responses_strict.answer_schema: the schema of a chat response_format that the grammar limits count, or None.
fn answer_schema(answer: Option<&Value>) -> Option<Value> {
    let answer = answer?.as_dict()?;
    if answer.get("type").and_then(Value::as_str) != Some("json_schema") {
        return None;
    }
    let spec = answer.get("json_schema")?.as_dict()?;
    Some(spec.get("schema").cloned().unwrap_or_else(|| Value::Dict(Dict::new())))
}

/// responses_strict.counted: true when structured.constraint counts this strict tool in the grammar limits:
/// tool_choice none builds no grammar, and a named choice counts its tool only.
fn counted(function: &Dict, choice: Option<&Value>) -> bool {
    let Some(choice) = choice else {
        return true;
    };
    if choice.as_str() == Some("none") {
        return false;
    }
    let named = choice.get("function").and_then(|f| f.get("name"));
    match named {
        None | Some(Value::Null) => true,
        Some(named) => py_eq(named, function.get("name").unwrap_or(&Value::Null)),
    }
}

/// Validate and normalize one function tool with `strict = true` against the shared request-wide WorkBudget.
fn validate_strict_tool(function: &Dict, parameters: &Value, work: &mut WorkBudget) -> Option<Value> {
    if !function.keys().all(|k| ["name", "description", "parameters", "strict"].contains(&k.as_str())) {
        return None;
    }
    function_name(function.get("name"), "tools").ok()?;
    if function.get("description").is_some_and(|d| !matches!(d, Value::Str(_) | Value::Null)) {
        return None;
    }
    let object = matches!(parameters, Value::Dict(p) if p.get("type").is_none_or(|t| t.as_str() == Some("object")));
    if !object {
        return None;
    }
    match parameters.get("properties") {
        None => {}
        Some(Value::Dict(props)) => {
            for (key, schema) in props {
                let bad_key = key.is_empty() || key.chars().count() > 256 || key.chars().any(|c| "<>\r\n".contains(c));
                if bad_key || !matches!(schema, Value::Dict(_) | Value::Bool(_)) {
                    return None;
                }
            }
        }
        Some(_) => return None,
    }
    // Clone clears pointer-keyed caches while keeping counters; always sync back so rejected tools spend budget too.
    let mut trial = work.clone();
    let result = (|| -> Option<Value> {
        trial.inspect(parameters).ok()?;
        let mut f = Dict::with_capacity(function.len() + 2);
        let mut had_params = false;
        for (k, v) in function {
            if (k == "strict" || k == "description") && v.is_null() {
                continue;
            }
            if k == "parameters" {
                f.insert(k.clone(), parameters.clone());
                had_params = true;
            } else if k == "strict" {
                f.insert(k.clone(), Value::Bool(true));
            } else {
                f.insert(k.clone(), v.clone());
            }
        }
        if !had_params {
            f.insert("parameters".into(), parameters.clone());
        }
        if !f.contains_key("strict") {
            f.insert("strict".into(), Value::Bool(true));
        }
        let tool = Value::Dict(crate::dict! {"type" => "function", "function" => Value::Dict(f)});
        json_value(&tool, false, 0).ok()?;
        let root = tool.get("function").and_then(|f| f.get("parameters"))?;
        check_schema(root, root, 0, &mut trial).ok()?;
        Some(tool)
    })();
    *work = trial.clone();
    result
}

/// responses_strict.fits: the budgets after one tool with strict true, or None when strict checks refuse it. The
/// Python code catches ApiError and SchemaLimitError here: a refusal is the fallback, not an error of the request.
fn fits(
    function: &Dict,
    budget: &Budget,
    work: &mut WorkBudget,
    choice: Option<&Value>,
    call_form: Option<&str>,
) -> Option<Budget> {
    let default_params;
    let parameters = match function.get("parameters").filter(|p| !p.is_null()) {
        Some(p) => p,
        None => {
            default_params = empty_parameters();
            &default_params
        }
    };
    let (grammar, nodes) = budget;
    let mut trial_grammar = grammar.clone();
    let mut trial_nodes = nodes.clone();
    if counted(function, choice) {
        trial_nodes.inspect(parameters).ok()?;
        trial_grammar.check(parameters, "tools").ok()?;
    }
    let tool = validate_strict_tool(function, parameters, work)?;
    match call_form {
        Some("deepseekv41") => crate::structured::deepseekv41::call_format(&tool, true).ok()?,
        Some("hy4") => crate::structured::hy4::call_format(&tool, true).ok()?,
        Some("nemochonk") => crate::structured::nemochonk::call_format(&tool, true).ok()?,
        _ => call_format(&tool, true).ok()?,
    };
    Some((trial_grammar, trial_nodes))
}

/// responses_strict.strict_budget: the grammar and schema-node budgets after the answer format and every explicit
/// strict true tool, or None when they alone go over a limit (validate_request then gives its own 400). A tool with
/// no strict never takes the room of a tool that the client marked strict.
fn strict_budget(
    tools: &[Value],
    unset: &BTreeSet<usize>,
    answer: Option<&Value>,
    choice: Option<&Value>,
) -> Option<Budget> {
    let mut grammar = GrammarBudget::new();
    let mut nodes = grammar_work_budget();
    if let Some(schema) = answer_schema(answer) {
        nodes.inspect(&schema).ok()?;
        grammar.check(&schema, "text.format").ok()?;
    }
    for (i, tool) in tools.iter().enumerate() {
        let Some(function) = tool.get("function").and_then(Value::as_dict) else {
            continue;
        };
        if !unset.contains(&i) && matches!(function.get("strict"), Some(Value::Bool(true))) && counted(function, choice)
        {
            let parameters =
                function.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or_else(empty_parameters);
            nodes.inspect(&parameters).ok()?;
            grammar.check(&parameters, "tools").ok()?;
        }
    }
    Some((grammar, nodes))
}

/// responses_strict.apply_default: set strict on each chat function tool whose index is in unset, in place, in list
/// order with the budget that the explicit strict tools leave. answer: the chat response_format; choice: the chat
/// tool_choice. structured: false for an engine with no structured output (each tool falls back there).
fn apply_default(
    tools: &mut [Value],
    unset: &BTreeSet<usize>,
    answer: Option<&Value>,
    choice: Option<&Value>,
    structured: bool,
    call_form: Option<&str>,
) -> usize {
    let named = is_named_choice(choice);
    let mut budget = if structured { strict_budget(tools, unset, answer, choice) } else { None };
    if !named
        && budget.as_ref().is_some_and(|(_, nodes)| !can_fit_minimal(nodes, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK))
    {
        budget = None;
    }
    let mut work = WorkBudget::new();
    let mut probes = 0usize;
    for &i in unset {
        // tools[i]["function"]: chat_tools makes every tool a dict with a function dict.
        let Some(Value::Dict(function)) = function_mut(&mut tools[i]) else {
            continue;
        };
        if budget.is_some() && !can_fit_minimal(&work, MAX_SCHEMA_NODES, MIN_VALIDATE_WORK) {
            budget = None;
        }
        let after = match budget.as_ref() {
            Some(b)
                if counted(function, choice)
                    && !can_fit_minimal(&b.1, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK) =>
            {
                None
            }
            Some(b) => {
                probes += 1;
                fits(function, b, &mut work, choice, call_form)
            }
            None => None,
        };
        function.insert("strict".into(), Value::Bool(after.is_some()));
        if let Some(next) = after {
            budget = if !named && !can_fit_minimal(&next.1, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK) {
                None
            } else {
                Some(next)
            };
        }
    }
    probes
}

/// tool["function"] of a chat tool, mutable.
fn function_mut(tool: &mut Value) -> Option<&mut Value> {
    match tool {
        Value::Dict(tool) => tool.get_mut("function"),
        _ => None,
    }
}

/// responses_strict.strict_default: http.py calls this with the chat body of a Responses request before
/// validate_request. It sets strict on each function tool that has none (chat_tools leaves the key out).
pub fn strict_default(chat: &mut Value, structured: bool, call_form: Option<&str>) {
    let Value::Dict(chat) = chat else {
        return;
    };
    let answer = chat.get("response_format").cloned();
    let choice = chat.get("tool_choice").cloned();
    if choice.as_ref().and_then(Value::as_str) == Some("none") {
        return;
    }
    let Some(Value::List(tools)) = chat.get_mut("tools") else {
        return;
    };
    if tools.is_empty() || tools.len() > MAX_TOOLS {
        return;
    }
    let unset: BTreeSet<usize> = tools
        .iter()
        .enumerate()
        .filter(|(_, tool)| tool.get("function").and_then(Value::as_dict).is_some_and(|f| !f.contains_key("strict")))
        .map(|(i, _)| i)
        .collect();
    if unset.is_empty() {
        return;
    }
    apply_default(tools, &unset, answer.as_ref(), choice.as_ref(), structured, call_form);
}

/// responses_strict.prompt_request: the request with the template's tools when the template renders strict flags (an
/// engine with no structured output: render_tools None, RENDER_STRICT). A strict that the server set is left out of
/// the prompt.
pub fn prompt_request(mut request: Request, body: &Value) -> Request {
    let Some(Value::List(tools)) = body.get("tools") else {
        return request;
    };
    if request.render_tools.is_some() || request.tools.is_empty() {
        return request;
    }
    // Match chat_tools' flattened order. A namespace has no strict flag of its own.
    let sent: Vec<bool> = tools
        .iter()
        .filter(|tool| !crate::responses_api::cached_web_search(tool))
        .flat_map(|tool| tool.get("tools").and_then(Value::as_list).unwrap_or_else(|| std::slice::from_ref(tool)))
        .map(|tool| !matches!(tool.get("strict"), None | Some(Value::Null)))
        .collect();
    if sent.iter().all(|&s| s) || sent.len() != request.tools.len() {
        return request;
    }
    let rendered = request
        .tools
        .iter()
        .zip(&sent)
        .map(|(tool, &keep)| {
            if keep {
                return tool.clone();
            }
            let mut tool = tool.as_dict().cloned().unwrap_or_default();
            if let Some(Value::Dict(function)) = tool.get("function") {
                let function: Dict =
                    function.iter().filter(|(key, _)| *key != "strict").map(|(k, v)| (k.clone(), v.clone())).collect();
                tool.insert("function".into(), Value::Dict(function));
            }
            Value::Dict(tool)
        })
        .collect();
    request.render_tools = Some(rendered);
    request
}

#[cfg(test)]
mod tests {
    //! Mirrors the scenarios of server/tests/test_responses_strict_default.py that do not need the strict call grammar
    //! (the engine with no structured output, the prompt rule, the counted and answer_schema helpers).
    use super::*;
    use crate::pyval::dumps_ascii;

    fn json(text: &str) -> Value {
        crucible_chat::pyjson::loads(text).expect("test JSON")
    }

    const ADD: &str = r#"{"type": "function", "function": {"name": "add", "description": "Add.", "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}"#;

    fn chat(tools: &[String]) -> Value {
        json(&format!(r#"{{"messages": [], "tools": [{}]}}"#, tools.join(", ")))
    }

    fn with_strict(strict: &str) -> String {
        let mut tool = json(ADD);
        if let Value::Dict(t) = &mut tool {
            if let Some(Value::Dict(f)) = t.get_mut("function") {
                f.insert("strict".into(), json(strict));
            }
        }
        dumps_ascii(&tool)
    }

    fn strict_flags(chat: &Value) -> Vec<String> {
        chat.get("tools")
            .and_then(Value::as_list)
            .expect("tools")
            .iter()
            .map(|t| t.get("function").and_then(|f| f.get("strict")).map(dumps_ascii).unwrap_or_else(|| "-".into()))
            .collect()
    }

    #[test]
    fn test_an_engine_without_structured_output_runs_the_tool_without_a_grammar() {
        let mut body = chat(&[ADD.to_string(), with_strict("true"), with_strict("false")]);
        strict_default(&mut body, false, None);
        assert_eq!(strict_flags(&body), ["false", "true", "false"]);
        // The server's strict goes at the end of the function, as the Python dict assignment puts it.
        let keys: Vec<String> = body.get("tools").and_then(Value::as_list).expect("tools")[0]
            .get("function")
            .and_then(Value::as_dict)
            .expect("function")
            .keys()
            .cloned()
            .collect();
        assert_eq!(keys, ["name", "description", "parameters", "strict"]);
    }

    #[test]
    fn test_no_tools_change_nothing() {
        let mut body = json(r#"{"messages": [], "tools": []}"#);
        strict_default(&mut body, true, None);
        assert_eq!(dumps_ascii(&body), r#"{"messages": [], "tools": []}"#);
        let mut body = json(r#"{"messages": []}"#);
        strict_default(&mut body, false, None);
        assert_eq!(dumps_ascii(&body), r#"{"messages": []}"#);
    }

    #[test]
    fn test_explicit_strict_keeps_its_value() {
        let mut body = chat(&[with_strict("true"), with_strict("false")]);
        strict_default(&mut body, true, None);
        assert_eq!(strict_flags(&body), ["true", "false"]);
    }

    #[test]
    fn null_tool_parameters_reserve_the_same_grammar_budget_as_absent() {
        // The second schema fits with a one-node null, but not with the normalized five-node default.
        let count = crucible_chat::tools::schema::MAX_GRAMMAR_SCHEMA_NODES - 6;
        let examples = vec!["{}"; count].join(",");
        for extra in ["", r#","parameters":null"#] {
            let api = json(&format!(
                r#"{{"input":"Read","tools":[
                {{"type":"function","name":"a","strict":true{extra}}},
                {{"type":"function","name":"b","parameters":{{"type":"object","examples":[{examples}]}}}}
            ]}}"#
            ));
            let mut body = crate::responses_api::chat_body(&api).unwrap();
            let mut options = crate::api::ValidateOptions::new("test");
            options.call_form = Some("nemochonk".into());
            strict_default(&mut body, true, options.call_form.as_deref());
            crate::api::validate_request(&body, "chat", &options).unwrap();
            assert_eq!(strict_flags(&body), ["true", "false"]);
        }
    }

    #[test]
    fn nemochonk_defaults_use_native_json_parameters() {
        let api = json(
            r#"{"input":"test","tools":[{"type":"function","name":"find",
            "parameters":{"type":"object","properties":{"term":{"type":"string","maxLength":8}},
                          "required":["term"],"additionalProperties":false}}]}"#,
        );
        let mut body = crate::responses_api::chat_body(&api).unwrap();
        let mut options = crate::api::ValidateOptions::new("test");
        options.call_form = Some("nemochonk".into());
        strict_default(&mut body, true, options.call_form.as_deref());
        let request = crate::api::validate_request(&body, "chat", &options).unwrap();
        assert_eq!(strict_flags(&body), ["true"]);
        assert!(request.constraint.is_some());
    }

    #[test]
    fn test_deepseekv41_call_form_falls_back_on_dsml_unsafe_tools_and_accepts_qwen_end_tag_text() {
        // Repro R2-H1 A: a parameter name containing `"` is valid in JSON/Qwen but invalid as a DSML attribute.
        // With strict omitted on DeepSeek-V4.1, strict_default must fall back to strict=false so chat validation passes.
        let quote_param = r#"{"type": "function", "function": {"name": "query", "parameters": {"type": "object", "properties": {"col\"1": {"type": "string"}}, "required": ["col\"1"], "additionalProperties": false}}}"#;
        // Repro R2-H1 B: a string enum holding a DSML close tag must fall back on DeepSeek-V4.1, while a string enum
        // holding Qwen's `</parameter>` stays strict=true on DeepSeek-V4.1.
        let dsml_enum = format!(
            r#"{{"type": "function", "function": {{"name": "mark", "parameters": {{"type": "object", "properties": {{"m": {{"type": "string", "enum": ["ok", "</{} parameter>"]}}}}, "required": ["m"], "additionalProperties": false}}}}}}"#,
            crucible_chat::deepseekv41::DSML
        );
        let qwen_enum = r#"{"type": "function", "function": {"name": "qmark", "parameters": {"type": "object", "properties": {"m": {"type": "string", "enum": ["ok", "</parameter>"]}}, "required": ["m"], "additionalProperties": false}}}"#;
        let mut body = chat(&[quote_param.to_string(), dsml_enum, qwen_enum.to_string()]);
        strict_default(&mut body, true, Some("deepseekv41"));
        assert_eq!(strict_flags(&body), ["false", "false", "true"]);
        // Downstream structured::constraint with call_form="deepseekv41" must accept the defaulted body without error.
        let body_dict = body.as_dict().unwrap();
        let tools = body_dict.get("tools").unwrap().as_list().unwrap();
        let choice = Value::str("auto");
        let built = crate::structured::constraint(
            body_dict,
            "chat",
            tools,
            &choice,
            true,
            "text.format",
            Some("deepseekv41"),
        );
        assert!(built.is_ok(), "strict_default produced a tool rejected by deepseekv41 constraint: {built:?}");
    }

    fn request(tools: &[String]) -> Request {
        let mut request = Request::new("chat", "crucible", 9, 7);
        request.tools = tools.iter().map(|t| json(t)).collect();
        request
    }

    /// test_an_engine_without_structured_output_keeps_the_prompt_of_the_client_flags
    #[test]
    fn test_prompt_request_renders_only_the_client_flags() {
        let api = json(
            r#"{"tools": [{"type": "function", "name": "add"}, {"type": "function", "name": "sum", "strict": true}]}"#,
        );
        let result = prompt_request(request(&[with_strict("false"), with_strict("true")]), &api);
        let rendered = result.render_tools.expect("render_tools");
        assert_eq!(dumps_ascii(&rendered[0]), ADD);
        assert_eq!(dumps_ascii(&rendered[1]), with_strict("true"));
        assert_eq!(
            strict_flags(&json(&format!(r#"{{"tools": [{}, {}]}}"#, with_strict("false"), with_strict("true")))),
            ["false", "true"]
        );
    }

    #[test]
    fn test_prompt_request_keeps_the_request_when_every_flag_was_sent() {
        let api = json(r#"{"tools": [{"type": "function", "name": "add", "strict": false}]}"#);
        assert!(prompt_request(request(&[with_strict("false")]), &api).render_tools.is_none());
        let api = json(r#"{"tools": [{"type": "function", "name": "add", "strict": null}]}"#);
        assert!(prompt_request(request(&[with_strict("false")]), &api).render_tools.is_some());
        // A request that already has render_tools (an engine with structured output) stays as it is.
        let mut done = request(&[with_strict("false")]);
        done.render_tools = Some(vec![json(ADD), json(ADD)]);
        let api = json(r#"{"tools": [{"type": "function", "name": "add"}]}"#);
        assert_eq!(prompt_request(done, &api).render_tools.map(|t| t.len()), Some(2));
        // A length that differs from the request's tools keeps the request.
        let api = json(r#"{"tools": [{"type": "function", "name": "add"}, {"type": "function", "name": "b"}]}"#);
        assert!(prompt_request(request(&[with_strict("false")]), &api).render_tools.is_none());
    }

    #[test]
    fn test_counted_follows_the_tool_choice() {
        let function = json(r#"{"name": "add"}"#);
        let function = function.as_dict().expect("dict");
        assert!(counted(function, None));
        assert!(counted(function, Some(&json(r#""auto""#))));
        assert!(!counted(function, Some(&json(r#""none""#))));
        assert!(counted(function, Some(&json(r#"{"type": "function", "function": {"name": "add"}}"#))));
        assert!(!counted(function, Some(&json(r#"{"type": "function", "function": {"name": "sum"}}"#))));
    }

    #[test]
    fn test_answer_schema_of_a_json_schema_format_only() {
        assert!(answer_schema(None).is_none());
        assert!(answer_schema(Some(&json(r#"{"type": "json_object"}"#))).is_none());
        let schema = answer_schema(Some(&json(r#"{"type": "json_schema", "json_schema": {"name": "a"}}"#)));
        assert_eq!(schema.map(|s| dumps_ascii(&s)), Some("{}".to_string()));
        let schema =
            answer_schema(Some(&json(r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}"#)));
        assert_eq!(schema.map(|s| dumps_ascii(&s)), Some(r#"{"type": "object"}"#.to_string()));
    }

    #[test]
    fn strict_default_short_circuits_past_max_tools_and_on_tool_choice_none() {
        // > 128 tools: returns early without probing or mutating strict flags.
        let many: Vec<String> = (0..129)
            .map(|i| format!(r#"{{"type":"function","function":{{"name":"f{i}","parameters":{{"type":"object"}}}}}}"#))
            .collect();
        let mut body = chat(&many);
        strict_default(&mut body, true, None);
        assert!(strict_flags(&body).iter().all(|f| f == "-"));

        // tool_choice == "none": returns early without running per-tool validation or setting strict on unset tools.
        let sum_strict =
            r#"{"type":"function","function":{"name":"sum","strict":true,"parameters":{"type":"object"}}}"#;
        let mut body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"hi"}}],"tool_choice":"none","tools":[{ADD},{sum_strict}]}}"#
        ));
        strict_default(&mut body, true, None);
        assert_eq!(strict_flags(&body), ["-", "true"]);
        // Downstream chat validation still succeeds with no grammar constraint.
        let options = crate::api::ValidateOptions::new("test");
        let req = crate::api::validate_request(&body, "chat", &options).unwrap();
        assert!(req.constraint.is_none());
    }

    #[test]
    fn strict_default_shares_work_budget_and_stops_when_budget_exhausted() {
        // Under a named tool_choice, other tools are uncounted by GrammarBudget/grammar_nodes, so only a shared
        // request-wide WorkBudget caps total validation nodes across all fits() calls.
        let per_tool_examples = vec!["{}"; 3000].join(",");
        let mut tools = vec![
            r#"{"type":"function","function":{"name":"target","parameters":{"type":"object"}}}"#.to_string(),
        ];
        for i in 0..8 {
            tools.push(format!(
                r#"{{"type":"function","function":{{"name":"u{i}","parameters":{{"type":"object","examples":[{per_tool_examples}]}}}}}}"#
            ));
        }
        let mut body = json(&format!(
            r#"{{"messages":[],"tool_choice":{{"type":"function","function":{{"name":"target"}}}},"tools":[{}]}}"#,
            tools.join(",")
        ));
        strict_default(&mut body, true, None);
        let flags = strict_flags(&body);
        assert_eq!(flags[0], "true");
        // 8 tools * ~3000 nodes = ~24,000 nodes > MAX_SCHEMA_NODES (16,384), so later tools must stop fitting.
        assert!(flags.iter().any(|f| f == "false"), "shared WorkBudget must stop later tools: {flags:?}");

        // When the grammar node budget is completely full (4,096 nodes), remaining unset tools stop probing cleanly.
        // {"type":"object","examples":[...]} has 5 + N nodes; N = MAX_GRAMMAR_SCHEMA_NODES - 6 leaves 1 node for `{}`.
        let fill_count = MAX_GRAMMAR_SCHEMA_NODES - 6;
        let fill_examples = vec!["{}"; fill_count].join(",");
        let mut fill_tools = vec![
            json(&format!(
                r#"{{"type":"function","function":{{"name":"explicit","strict":true,"parameters":{{"type":"object","examples":[{fill_examples}]}}}}}}"#
            )),
            json(r#"{"type":"function","function":{"name":"exact_fit","parameters":{}}}"#),
        ];
        for i in 0..20 {
            fill_tools.push(json(&format!(
                r#"{{"type":"function","function":{{"name":"extra{i}","parameters":{{}}}}}}"#
            )));
        }
        let unset: BTreeSet<usize> = (1..fill_tools.len()).collect();
        let probes = apply_default(&mut fill_tools, &unset, None, None, true, None);
        assert_eq!(probes, 1, "probing must stop once grammar budget cannot hold even {{}}");
        assert!(matches!(fill_tools[1].get("function").and_then(|f| f.get("strict")), Some(Value::Bool(true))));
        for tool in &fill_tools[2..] {
            assert!(matches!(tool.get("function").and_then(|f| f.get("strict")), Some(Value::Bool(false))));
        }

        // When explicit strict tools already consume all 4,096 grammar nodes, zero unset tools are probed.
        let full_examples = vec!["{}"; MAX_GRAMMAR_SCHEMA_NODES - 5].join(",");
        let mut already_full = vec![
            json(&format!(
                r#"{{"type":"function","function":{{"name":"explicit","strict":true,"parameters":{{"type":"object","examples":[{full_examples}]}}}}}}"#
            )),
            json(r#"{"type":"function","function":{"name":"never_probed","parameters":{}}}"#),
        ];
        let unset_full: BTreeSet<usize> = [1].into_iter().collect();
        assert_eq!(apply_default(&mut already_full, &unset_full, None, None, true, None), 0);
        assert!(matches!(already_full[1].get("function").and_then(|f| f.get("strict")), Some(Value::Bool(false))));

        // An oversized tool rejected cheaply by trial_nodes must not block a later small valid tool.
        let oversized = vec!["{}"; MAX_GRAMMAR_SCHEMA_NODES].join(",");
        let mut mixed = chat(&[
            format!(
                r#"{{"type":"function","function":{{"name":"huge","parameters":{{"type":"object","examples":[{oversized}]}}}}}}"#
            ),
            ADD.to_string(),
        ]);
        strict_default(&mut mixed, true, None);
        assert_eq!(strict_flags(&mixed), ["false", "true"]);
    }
}
