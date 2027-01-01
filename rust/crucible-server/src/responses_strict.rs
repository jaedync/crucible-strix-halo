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
use crate::responses_api::tools::{functions, AllowedTools};
use crate::responses_api::MAX_TOOLS;
use crate::structured::{
    answer_format_bytes, call_format_for, canonicalize, grammar_limits::GrammarBudget, grammar_work_budget, Answer,
    CallForm, ChoiceKind, SpecBudget, TagBudget,
};
use crate::tool_requests::function_name;
use crucible_chat::exact_cache::ExactCache;
use crucible_chat::tools::schema::{
    check_schema, json_value, WorkBudget, MAX_GRAMMAR_SCHEMA_NODES, MAX_SCHEMA_BYTES, MAX_SCHEMA_NODES,
};
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use std::collections::BTreeSet;
use std::convert::Infallible;
use std::sync::Arc;

/// The request-wide source, emitted-tag, and final structural-tag envelope budgets.
#[derive(Clone)]
struct Budget {
    grammar: GrammarBudget,
    nodes: WorkBudget,
    tags: TagBudget,
    spec: SpecBudget,
}

fn parse_call_form(call_form: Option<&str>) -> CallForm {
    match call_form {
        Some("deepseekv41") => CallForm::DeepSeekV41,
        Some("hy4") => CallForm::Hy4,
        Some("nemochonk") => CallForm::NemoChonk,
        _ => CallForm::Qwen,
    }
}

fn choice_kind(choice: Option<&Value>) -> ChoiceKind {
    if is_named_choice(choice) {
        ChoiceKind::Named
    } else if choice.is_none()
        || choice.is_some_and(Value::is_null)
        || choice.and_then(Value::as_str) == Some("auto")
    {
        ChoiceKind::Auto
    } else {
        ChoiceKind::Required
    }
}

fn normalized_strict_tool(function: &Dict, parameters: &Value) -> Value {
    let mut f = function.clone();
    f.insert("parameters".into(), parameters.clone());
    f.insert("strict".into(), Value::Bool(true));
    Value::Dict(crate::dict! {"type" => "function", "function" => Value::Dict(f)})
}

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
    parameters: &Value,
    budget: &Budget,
    work: &mut WorkBudget,
    choice: Option<&Value>,
    form: CallForm,
) -> Option<Budget> {
    let is_counted = counted(function, choice);
    let mut trial = budget.clone();
    if is_counted {
        let counted = canonicalize(parameters, "tools").ok()?;
        trial.nodes.inspect(&counted).ok()?;
        trial.grammar.check(&counted, "tools").ok()?;
    }
    let tool = validate_strict_tool(function, parameters, work)?;
    if is_counted {
        let call_tag = call_format_for(form, &tool, true, &mut trial.tags).ok()?;
        trial.spec.promote_to_strict(&tool, &call_tag).ok()?;
        if !trial.spec.fits().ok()? {
            return None;
        }
        return Some(trial);
    }
    let mut uncounted_tags = TagBudget::default();
    call_format_for(form, &tool, true, &mut uncounted_tags).ok()?;
    Some(budget.clone())
}

/// responses_strict.strict_budget: the source, emitted-tag, and spec-envelope budgets after the answer format, every
/// explicit strict true tool, and the baseline loose tags of remaining selected tools, or None when the explicit
/// schemas alone go over a limit (validate_request then gives its own 400). A tool with no strict never takes the room
/// of a tool that the client marked strict.
fn strict_budget(
    tools: &[Value],
    unset: &BTreeSet<usize>,
    answer: Option<&Value>,
    choice: Option<&Value>,
    parallel: bool,
    form: CallForm,
) -> Option<Budget> {
    let kind = choice_kind(choice);
    let mut grammar = GrammarBudget::new();
    let mut nodes = grammar_work_budget();
    let mut answer_bytes = None;
    let mut emitted_answer_grammar = GrammarBudget::new();
    if let Some(answer_dict) = answer.and_then(Value::as_dict) {
        match answer_dict.get("type").and_then(Value::as_str) {
            Some("triggered_suffix") => return None,
            Some("json_object") if answer_dict.len() == 1 => {
                if kind == ChoiceKind::Auto {
                    answer_bytes = Some(answer_format_bytes(&Answer::JsonObject).ok()?);
                }
            }
            Some("json_schema") => {
                if let Some(schema) = answer_schema(answer) {
                    grammar_work_budget().inspect(&schema).ok()?;
                    let schema = canonicalize(&schema, "text.format").ok()?.into_owned();
                    nodes.inspect(&schema).ok()?;
                    grammar.check(&schema, "text.format").ok()?;
                    if kind == ChoiceKind::Auto {
                        emitted_answer_grammar = grammar.clone();
                        answer_bytes = Some(answer_format_bytes(&Answer::JsonSchema(schema)).ok()?);
                    }
                }
            }
            _ => {}
        }
    }
    let repeat = form == CallForm::Qwen && parallel && kind != ChoiceKind::Named;
    let mut tags = TagBudget::new(repeat, emitted_answer_grammar);
    let mut spec = SpecBudget::new(form, kind, parallel, answer_bytes);
    for (i, tool) in tools.iter().enumerate() {
        let Some(function) = tool.get("function").and_then(Value::as_dict) else {
            continue;
        };
        if !counted(function, choice) {
            continue;
        }
        if !unset.contains(&i) && matches!(function.get("strict"), Some(Value::Bool(true))) {
            let parameters =
                function.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or_else(empty_parameters);
            grammar_work_budget().inspect(&parameters).ok()?;
            let counted = canonicalize(&parameters, "tools").ok()?;
            nodes.inspect(&counted).ok()?;
            grammar.check(&counted, "tools").ok()?;
            let normalized = normalized_strict_tool(function, &parameters);
            let call_tag = call_format_for(form, &normalized, true, &mut tags).ok()?;
            spec.add_strict(&call_tag).ok()?;
        } else {
            spec.add_loose(tool).ok()?;
        }
    }
    if spec.strict_floor_exceeds_limit() {
        return None;
    }
    Some(Budget { grammar, nodes, tags, spec })
}

/// responses_strict.apply_default: set strict on each chat function tool whose index is in unset, in place, in list
/// order with the budget that the explicit strict tools leave. answer: the chat response_format; choice: the chat
/// tool_choice; parallel: parallel_tool_calls (default true). structured: false for an engine with no structured
/// output (each tool falls back there).
fn apply_default(
    tools: &mut [Value],
    unset: &BTreeSet<usize>,
    answer: Option<&Value>,
    choice: Option<&Value>,
    parallel: bool,
    structured: bool,
    call_form: Option<&str>,
) -> usize {
    let form = parse_call_form(call_form);
    let named = is_named_choice(choice);
    let mut budget = if structured { strict_budget(tools, unset, answer, choice, parallel, form) } else { None };
    if !named
        && budget.as_ref().is_some_and(|b| !can_fit_minimal(&b.nodes, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK))
    {
        budget = None;
    }
    let mut work = WorkBudget::new();
    let default_params = empty_parameters();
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
                    && !can_fit_minimal(&b.nodes, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK) =>
            {
                None
            }
            Some(b) => {
                // Rejected rewrites spend source work too. A bulk inspect can refuse a large list
                // while enough space remains to validate a later, smaller tool.
                let parameters = function.get("parameters").filter(|p| !p.is_null()).unwrap_or(&default_params);
                if work.inspect(parameters).is_ok() {
                    probes += 1;
                    fits(function, parameters, b, &mut work, choice, form)
                } else {
                    None
                }
            }
            None => None,
        };
        function.insert("strict".into(), Value::Bool(after.is_some()));
        if let Some(next) = after {
            budget = if !named && !can_fit_minimal(&next.nodes, MAX_GRAMMAR_SCHEMA_NODES, MIN_INSPECT_WORK) {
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
    /// The strict flag of each tool that had none, in list order.
    static STRICT_FLAGS: ExactCache<Vec<Option<bool>>> = ExactCache::new();
    let Value::Dict(chat) = chat else {
        return;
    };
    let answer = chat.get("response_format").cloned();
    let choice = chat.get("tool_choice").cloned();
    if choice.as_ref().and_then(Value::as_str) == Some("none") {
        return;
    }
    let parallel = !matches!(chat.get("parallel_tool_calls"), Some(Value::Bool(false)));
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
    if !structured {
        apply_default(tools, &unset, answer.as_ref(), choice.as_ref(), parallel, structured, call_form);
        return;
    }
    let options = format!("{:?}", (parallel, call_form));
    let flags = STRICT_FLAGS.get_or_compute(&options, &[answer.as_slice(), choice.as_slice(), tools], Vec::len, || {
        let mut tools = tools.clone();
        apply_default(&mut tools, &unset, answer.as_ref(), choice.as_ref(), parallel, structured, call_form);
        let strict = |tool: &Value| tool.get("function")?.get("strict").map(Value::truthy);
        Ok::<_, Infallible>(unset.iter().map(|&i| strict(&tools[i])).collect())
    });
    let Ok(flags) = flags;
    for (&i, strict) in unset.iter().zip(flags.iter()) {
        if let (Some(Value::Dict(function)), Some(strict)) = (function_mut(&mut tools[i]), strict) {
            function.insert("strict".into(), Value::Bool(*strict));
        }
    }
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
    // The functions that chat_body sent, in its order. A namespace has no strict flag of its own.
    let allowed = AllowedTools::of(body.get("tool_choice"));
    let sent: Vec<bool> = functions(tools)
        .filter(|(namespace, tool)| allowed.as_ref().is_none_or(|only| only.takes(*namespace, tool)))
        .map(|(_, tool)| !matches!(tool.get("strict"), None | Some(Value::Null)))
        .collect();
    if sent.iter().all(|&s| s) || sent.len() != request.tools.len() {
        return request;
    }
    let rendered = request
        .tools
        .iter()
        .zip(&sent)
        .map(|(tool, &keep)| if keep { tool.clone() } else { crate::api::without_strict(tool) })
        .collect();
    request.render_tools = Some(Arc::new(rendered));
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
    fn a_tool_for_the_prompt_loses_only_the_strict_key_of_its_function() {
        for (tool, expected) in [
            (
                r#"{"type": "function", "function": {"name": "a", "strict": true, "description": "d", "parameters": {"strict": 1}}}"#,
                r#"{"type": "function", "function": {"name": "a", "description": "d", "parameters": {"strict": 1}}}"#,
            ),
            (
                r#"{"function": {"strict": false, "z": 1, "name": "b"}, "strict": 2, "type": "function"}"#,
                r#"{"function": {"z": 1, "name": "b"}, "strict": 2, "type": "function"}"#,
            ),
            (r#"{"function": {"name": "c"}}"#, r#"{"function": {"name": "c"}}"#),
            (r#"{"function": 1}"#, r#"{"function": 1}"#),
            ("[]", "{}"),
        ] {
            assert_eq!(dumps_ascii(&crate::api::without_strict(&json(tool))), dumps_ascii(&json(expected)));
        }
        let tools = [json(ADD), json(&with_strict("null"))];
        assert!(crate::api::rendered_tools(&tools[..1]).is_none());
        let rendered = crate::api::rendered_tools(&tools).unwrap();
        assert_eq!(dumps_ascii(&Value::List(rendered)), dumps_ascii(&Value::List(vec![json(ADD); 2])));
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
    fn a_repeated_tool_list_gets_the_flags_of_the_checks() {
        let refused = r#"{"type": "function", "function": {"name": "bad", "parameters": {"type": "object", "properties": {"a": {"not": {}}}}}}"#;
        let lists = [
            vec![ADD.to_string()],
            vec![with_strict("true"), ADD.replace("add", "b"), refused.to_string()],
            vec![refused.to_string(), with_strict("false"), ADD.replace("add", "c")],
        ];
        for tools in lists.iter().chain(&lists).chain(&lists) {
            for (extra, form) in [("", None), (r#"{"tool_choice": "required"}"#, Some("hy4")), (r#"{"parallel_tool_calls": false}"#, None)] {
                let mut body = chat(tools);
                if let (Value::Dict(body), false) = (&mut body, extra.is_empty()) {
                    body.extend(json(extra).as_dict().unwrap().clone());
                }
                let mut expected = body.clone();
                let choice = body.get("tool_choice").cloned();
                let parallel = body.get("parallel_tool_calls").is_none();
                let Some(Value::List(list)) = expected.as_dict().unwrap().get("tools").cloned() else { unreachable!() };
                let mut list = list;
                let unset = (0..list.len()).filter(|&i| !list[i].get("function").unwrap().as_dict().unwrap().contains_key("strict"));
                let unset: BTreeSet<usize> = unset.collect();
                apply_default(&mut list, &unset, None, choice.as_ref(), parallel, true, form);
                if let Value::Dict(expected) = &mut expected {
                    expected.insert("tools".into(), Value::List(list));
                }
                strict_default(&mut body, true, form);
                assert_eq!(dumps_ascii(&body), dumps_ascii(&expected));
            }
        }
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
        done.render_tools = Some(Arc::new(vec![json(ADD), json(ADD)]));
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
        // > 256 tools: returns early without probing or mutating strict flags.
        let many: Vec<String> = (0..257)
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
    fn refused_one_of_probes_spend_the_request_budget() {
        let mut tools = vec![];
        for i in 0..24 {
            let params = Value::Dict(crate::dict! {
                "type" => "object", "examples" => vec![Value::Null; 3500],
                "oneOf" => vec![Value::Bool(true), Value::Bool(true)],
            });
            let function = Value::Dict(crate::dict! {"name" => format!("tool{i}"), "parameters" => params});
            tools.push(Value::Dict(crate::dict! {"type" => "function", "function" => function}));
        }
        // This otherwise valid tool no longer fits after the rejected candidates.
        let examples = vec!["{}"; 3500].join(",");
        tools.push(json(&format!(
            r#"{{"type":"function","function":{{"name":"last","parameters":{{"type":"object","examples":[{examples}]}}}}}}"#
        )));
        let unset = (0..tools.len()).collect();
        let probes = apply_default(&mut tools, &unset, None, None, true, true, None);
        let last = tools.last().unwrap().get("function").unwrap();
        assert!(matches!(last.get("strict"), Some(Value::Bool(false))));
        assert!((1..tools.len()).contains(&probes), "{probes} probes");
    }

    #[test]
    fn strict_default_shares_work_budget_and_stops_when_budget_exhausted() {
        // Under a named tool_choice, other tools are uncounted by GrammarBudget/grammar_nodes, so only a shared
        // request-wide WorkBudget caps total validation nodes across all fits() calls.
        let per_tool_examples = vec!["{}"; 3500].join(",");
        let mut tools = vec![
            r#"{"type":"function","function":{"name":"target","parameters":{"type":"object"}}}"#.to_string(),
        ];
        for i in 0..24 {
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
        // 24 tools * ~3500 nodes = ~84,000 nodes > MAX_SCHEMA_NODES (65,536), so later tools must stop fitting.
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
        let probes = apply_default(&mut fill_tools, &unset, None, None, true, true, None);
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
        assert_eq!(apply_default(&mut already_full, &unset_full, None, None, true, true, None), 0);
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

    fn referenced_params(count: usize, target: Value) -> Value {
        let names: Vec<String> = (0..count).map(|i| format!("p{i}")).collect();
        let properties: Dict = names
            .iter()
            .map(|k| (k.clone(), Value::Dict(crate::dict! {"$ref" => "#/$defs/a"})))
            .collect();
        Value::Dict(crate::dict! {
            "type" => "object",
            "properties" => properties,
            "required" => names.into_iter().map(Value::str).collect::<Vec<_>>(),
            "$defs" => crate::dict! {"a" => target},
        })
    }

    fn responses_fn_tool(name: &str, parameters: Value, strict: Option<bool>) -> Value {
        let mut tool = crate::dict! {"type" => "function", "name" => name, "parameters" => parameters};
        if let Some(flag) = strict {
            tool.insert("strict".into(), Value::Bool(flag));
        }
        Value::Dict(tool)
    }

    fn run_responses_default(api: &Value, form: Option<&str>) -> (Value, Request) {
        let mut body = crate::responses_api::chat_body(api).expect("valid responses body");
        let mut options = crate::api::ValidateOptions::new("test");
        options.call_form = form.map(str::to_owned);
        strict_default(&mut body, true, options.call_form.as_deref());
        let request = crate::api::validate_request(&body, "chat", &options)
            .unwrap_or_else(|e| panic!("validate_request failed for {form:?}: {e:?}"));
        (body, request)
    }

    #[test]
    fn strict_default_respects_parallel_qwen_expansion_limits() {
        let ipv6_target = json(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let ipv6_tool = responses_fn_tool("f", referenced_params(17, ipv6_target), None);
        // Trace 1A: parallel_tool_calls omitted (defaults to true) -> 17 * 2 = 34 > 32 on Qwen -> fallback.
        let parallel_api = Value::Dict(crate::dict! {"input" => "hi", "tools" => vec![ipv6_tool.clone()]});
        let (body, _) = run_responses_default(&parallel_api, None);
        assert_eq!(strict_flags(&body), ["false"]);
        // Hy4 and DeepSeek-V4.1 do not duplicate calls in parallel mode -> 17 <= 32 -> strict true.
        for form in [Some("hy4"), Some("deepseekv41")] {
            let (body, _) = run_responses_default(&parallel_api, form);
            assert_eq!(strict_flags(&body), ["true"], "{form:?}");
        }
        // Sequential Qwen -> 17 <= 32 -> strict true.
        let seq_api = Value::Dict(
            crate::dict! {"input" => "hi", "parallel_tool_calls" => false, "tools" => vec![ipv6_tool]},
        );
        let (body, _) = run_responses_default(&seq_api, None);
        assert_eq!(strict_flags(&body), ["true"]);

        // Trace 1B: 5 refs to a ~110 KiB $defs/a -> ~550 KiB single, ~1,100 KiB parallel on Qwen -> fallback.
        let big_target = Value::Dict(crate::dict! {"type" => "integer", "description" => "x".repeat(110 * 1024)});
        let big_tool = responses_fn_tool("f", referenced_params(5, big_target), None);
        let big_parallel = Value::Dict(crate::dict! {"input" => "hi", "tools" => vec![big_tool.clone()]});
        let (body, _) = run_responses_default(&big_parallel, None);
        assert_eq!(strict_flags(&body), ["false"]);
        let big_seq =
            Value::Dict(crate::dict! {"input" => "hi", "parallel_tool_calls" => false, "tools" => vec![big_tool]});
        let (body, _) = run_responses_default(&big_seq, None);
        assert_eq!(strict_flags(&body), ["true"]);
    }

    #[test]
    fn strict_default_accumulates_emitted_tag_budget_across_unset_tools() {
        let ipv6_target = json(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let fmt_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "tools" => vec![
                responses_fn_tool("f", referenced_params(17, ipv6_target.clone()), None),
                responses_fn_tool("g", referenced_params(16, ipv6_target), None),
            ],
        });
        let big_target = Value::Dict(crate::dict! {"type" => "integer", "description" => "x".repeat(55 * 1024)});
        let bytes_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "tools" => vec![
                responses_fn_tool("f", referenced_params(10, big_target.clone()), None),
                responses_fn_tool("g", referenced_params(10, big_target), None),
            ],
        });
        for form in [None, Some("hy4"), Some("deepseekv41")] {
            let (body, _) = run_responses_default(&fmt_api, form);
            assert_eq!(strict_flags(&body), ["true", "false"], "formats {form:?}");
            let (body, _) = run_responses_default(&bytes_api, form);
            assert_eq!(strict_flags(&body), ["true", "false"], "bytes {form:?}");
        }
    }

    #[test]
    fn strict_default_seeds_tag_budget_from_answer_and_explicit_strict_tools() {
        let ipv6_target = json(r#"{"type":"array","items":{"type":"string","format":"ipv6"}}"#);
        let answer_props: Dict = (0..20)
            .map(|i| (format!("a{i}"), json(r#"{"type":"string","format":"ipv6"}"#)))
            .collect();
        let answer_schema = Value::Dict(crate::dict! {
            "type" => "object",
            "properties" => answer_props,
            "additionalProperties" => false,
        });
        let text = Value::Dict(crate::dict! {
            "format" => crate::dict! {"type" => "json_schema", "name" => "ans", "schema" => answer_schema},
        });
        let auto_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "text" => text.clone(),
            "tools" => vec![responses_fn_tool("f", referenced_params(13, ipv6_target.clone()), None)],
        });
        let required_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "tool_choice" => "required",
            "text" => text,
            "tools" => vec![responses_fn_tool("f", referenced_params(13, ipv6_target), None)],
        });
        let big_target = Value::Dict(crate::dict! {"type" => "integer", "description" => "x".repeat(55 * 1024)});
        let explicit_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "tools" => vec![
                responses_fn_tool("f", referenced_params(16, big_target.clone()), Some(true)),
                responses_fn_tool("g", referenced_params(4, big_target), None),
            ],
        });
        for form in [None, Some("hy4"), Some("deepseekv41")] {
            let (body, _) = run_responses_default(&auto_api, form);
            assert_eq!(strict_flags(&body), ["false"], "answer auto {form:?}");
            let (body, _) = run_responses_default(&required_api, form);
            assert_eq!(strict_flags(&body), ["true"], "answer required {form:?}");
            let (body, _) = run_responses_default(&explicit_api, form);
            assert_eq!(strict_flags(&body), ["true", "false"], "explicit strict {form:?}");
        }
    }

    #[test]
    fn strict_default_enforces_exact_envelope_bytes_across_all_call_forms() {
        const MAX_SPEC: usize = 1 << 20;
        let build_tag_api = |each: usize, tail: usize| {
            let mut params = referenced_params(
                10,
                Value::Dict(crate::dict! {"type" => "integer", "description" => "x".repeat(each)}),
            );
            if let Value::Dict(root) = &mut params {
                if let Some(Value::Dict(props)) = root.get_mut("properties") {
                    if let Some(Value::Dict(first)) = props.get_mut("p0") {
                        first.insert("title".into(), Value::str("x".repeat(tail)));
                    }
                }
            }
            Value::Dict(crate::dict! {
                "input" => "hi",
                "parallel_tool_calls" => false,
                "tools" => vec![responses_fn_tool("f", params, None)],
            })
        };
        for form in [None, Some("hy4"), Some("deepseekv41")] {
            let (_, base_req) = run_responses_default(&build_tag_api(0, 0), form);
            let base_len = base_req.constraint.as_ref().unwrap().get("spec").unwrap().as_str().unwrap().len();
            let room = MAX_SPEC - base_len;
            let (fit_body, fit_req) = run_responses_default(&build_tag_api(room / 10, room % 10), form);
            assert_eq!(strict_flags(&fit_body), ["true"], "exact fit {form:?}");
            assert_eq!(
                fit_req.constraint.as_ref().unwrap().get("spec").unwrap().as_str().unwrap().len(),
                MAX_SPEC,
                "exact spec len {form:?}"
            );
            let (over_body, _) = run_responses_default(&build_tag_api(room / 10, room % 10 + 1), form);
            assert_eq!(strict_flags(&over_body), ["false"], "1 byte over {form:?}");
        }

        // NemoChonk: 7 nested `{2,}` groups double 128x in engine_pattern (~20 KiB each) while source stays tiny.
        let wide_pat = format!("{0}[{1}]{2}", "(".repeat(7), "a".repeat(150), "){2,}".repeat(7));
        let build_nemo_api = |count: usize, extra_desc: usize, parallel: bool| {
            let mut props = Dict::new();
            for i in 0..count {
                props.insert(format!("p{i}"), Value::Dict(crate::dict! {"type" => "string", "pattern" => &wide_pat}));
            }
            let mut params = crate::dict! {"type" => "object", "properties" => props};
            if extra_desc > 0 {
                params.insert("description".into(), Value::str("x".repeat(extra_desc)));
            }
            Value::Dict(crate::dict! {
                "input" => "hi",
                "parallel_tool_calls" => parallel,
                "tools" => vec![responses_fn_tool("f", Value::Dict(params), None)],
            })
        };
        // Exact 1 MiB vs 1 MiB + 1 boundary for sequential NemoChonk.
        let (_, nemo_base) = run_responses_default(&build_nemo_api(50, 0, false), Some("nemochonk"));
        let nemo_base_len = nemo_base.constraint.as_ref().unwrap().get("spec").unwrap().as_str().unwrap().len();
        let nemo_room = MAX_SPEC - nemo_base_len;
        // Adding `"description":""` adds 17 bytes (`,"description":""`), so tune exact extra_desc.
        let extra = nemo_room - 17;
        let (nemo_fit, nemo_fit_req) = run_responses_default(&build_nemo_api(50, extra, false), Some("nemochonk"));
        assert_eq!(strict_flags(&nemo_fit), ["true"], "nemochonk exact fit");
        assert_eq!(
            nemo_fit_req.constraint.as_ref().unwrap().get("spec").unwrap().as_str().unwrap().len(),
            MAX_SPEC,
            "nemochonk exact spec len"
        );
        let (nemo_over, _) = run_responses_default(&build_nemo_api(50, extra + 1, false), Some("nemochonk"));
        assert_eq!(strict_flags(&nemo_over), ["false"], "nemochonk 1 byte over");

        // Parallel NemoChonk duplicates the body (2 copies): 26 ~20 KiB patterns fit 1 copy, exceed 1 MiB for 2.
        let (nemo_par, _) = run_responses_default(&build_nemo_api(26, 0, true), Some("nemochonk"));
        assert_eq!(strict_flags(&nemo_par), ["false"], "nemochonk parallel fallback");
        let (nemo_seq, _) = run_responses_default(&build_nemo_api(26, 0, false), Some("nemochonk"));
        assert_eq!(strict_flags(&nemo_seq), ["true"], "nemochonk sequential fit");
    }

    #[test]
    fn strict_default_falls_back_on_open_dictionary_typeless_root_and_dag_limits() {
        let open_dict = json(r#"{"type":"object","additionalProperties":{"type":"string"}}"#);
        let open_bool = json(r#"{"type":"object","additionalProperties":true}"#);
        let props_plus_open =
            json(r#"{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":{"type":"string"}}"#);
        let typeless = json(r#"{"minimum":3}"#);
        let length_dag = json(r##"{
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/l0"}},
            "required": ["x"],
            "additionalProperties": false,
            "$defs": {
                "l0": {"anyOf": [{"$ref": "#/$defs/l1"},{"$ref": "#/$defs/l1"},{"$ref": "#/$defs/l1"},{"$ref": "#/$defs/l1"},{"$ref": "#/$defs/l1"}]},
                "l1": {"anyOf": [{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"},{"$ref": "#/$defs/l2"}]},
                "l2": {"anyOf": [{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"},{"$ref": "#/$defs/leaf"}]},
                "leaf": {"type": "string", "minLength": 1, "maxLength": 1000}
            }
        }"##);

        for form in [None, Some("hy4"), Some("deepseekv41")] {
            for (name, params) in [
                ("open_dict", &open_dict),
                ("open_bool", &open_bool),
                ("props_plus_open", &props_plus_open),
                ("typeless", &typeless),
                ("length_dag", &length_dag),
            ] {
                let api = Value::Dict(crate::dict! {
                    "input" => "hi",
                    "tools" => vec![responses_fn_tool("f", params.clone(), None)],
                });
                let (body, req) = run_responses_default(&api, form);
                assert_eq!(strict_flags(&body), ["false"], "{name} {form:?}");
                assert!(req.constraint.is_none(), "{name} {form:?} must not compile a broken strict grammar");
            }
        }

        // NemoChonk uses native JSON schema for tool arguments, so open-dictionary schemas stay strict while typeless roots fall back.
        let nemo_open = Value::Dict(crate::dict! {
            "input" => "hi",
            "tools" => vec![responses_fn_tool("f", open_dict, None)],
        });
        let (body, req) = run_responses_default(&nemo_open, Some("nemochonk"));
        assert_eq!(strict_flags(&body), ["true"]);
        assert!(req.constraint.is_some());

        let nemo_typeless = Value::Dict(crate::dict! {
            "input" => "hi",
            "tools" => vec![responses_fn_tool("f", typeless, None)],
        });
        let (body, _) = run_responses_default(&nemo_typeless, Some("nemochonk"));
        assert_eq!(strict_flags(&body), ["false"]);
    }

    #[test]
    fn strict_default_is_order_invariant_with_collapsed_raw_unions_and_parallel_root_refs() {
        // R1 H1 Repro A: tools[0] unset (~200.5 KiB strict tag) + tools[1] explicit strict (~900 KiB collapsed anyOf).
        // Keep combined source schema bytes well below MAX_SCHEMA_BYTES (512 KiB) via $defs references.
        // strict_default evaluates explicit strict tools first while structured::constraint evaluates list order.
        let mut collapsed_branches: Vec<Value> = (0..9).map(|_| json(r##"{"$ref":"#/$defs/c"}"##)).collect();
        collapsed_branches.push(json(r#"{"type":"string"}"#));
        let collapsed_900k = Value::Dict(crate::dict! {
            "type" => "object",
            "properties" => crate::dict! {"x" => Value::Dict(crate::dict! {"anyOf" => collapsed_branches})},
            "required" => vec![Value::str("x")],
            "additionalProperties" => false,
            "$defs" => crate::dict! {"c" => Value::Dict(crate::dict! {"type" => "string", "const" => "a".repeat(100 * 1024)})},
        });
        let unset_json_200k = referenced_params(
            4,
            Value::Dict(crate::dict! {"type" => "integer", "description" => "x".repeat(52 * 1024)}),
        );
        let unset_raw_200k = referenced_params(
            4,
            Value::Dict(crate::dict! {"type" => "string", "const" => "b".repeat(52 * 1024)}),
        );
        for form in [None, Some("hy4"), Some("deepseekv41")] {
            // Non-raw tools[0] (~200.5 KiB bytes) + collapsed raw tools[1] (~900 KiB raw_bytes): both stay strict and pass validation.
            let api_json = Value::Dict(crate::dict! {
                "input" => "hi",
                "parallel_tool_calls" => false,
                "tools" => vec![
                    responses_fn_tool("first", unset_json_200k.clone(), None),
                    responses_fn_tool("second", collapsed_900k.clone(), Some(true)),
                ],
            });
            let (body, _) = run_responses_default(&api_json, form);
            assert_eq!(strict_flags(&body), ["true", "true"], "json+collapsed {form:?}");

            // Raw tools[0] (~200.5 KiB raw_bytes) + collapsed raw tools[1] (~900 KiB raw_bytes): > 1 MiB raw_bytes -> first falls back cleanly.
            let api_raw = Value::Dict(crate::dict! {
                "input" => "hi",
                "parallel_tool_calls" => false,
                "tools" => vec![
                    responses_fn_tool("first", unset_raw_200k.clone(), None),
                    responses_fn_tool("second", collapsed_900k.clone(), Some(true)),
                ],
            });
            let (body, _) = run_responses_default(&api_raw, form);
            assert_eq!(strict_flags(&body), ["false", "true"], "raw+collapsed {form:?}");
        }

        // R1 H2: parallel Qwen root anyOf $ref branches over 2x limit fall back cleanly in strict_default.
        let root_ref_formats = Value::Dict(crate::dict! {
            "anyOf" => vec![json(r##"{"$ref":"#/$defs/b"}"##); 32],
            "$defs" => crate::dict! {
                "b" => json(r#"{"type":"object","properties":{"x":{"type":"string","format":"ipv6"}},"required":["x"],"additionalProperties":false}"#),
            },
        });
        let parallel_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "tools" => vec![responses_fn_tool("f", root_ref_formats.clone(), None)],
        });
        let (body, _) = run_responses_default(&parallel_api, None);
        assert_eq!(strict_flags(&body), ["false"], "parallel Qwen root anyOf $ref formats must fall back");
        let seq_api = Value::Dict(crate::dict! {
            "input" => "hi",
            "parallel_tool_calls" => false,
            "tools" => vec![responses_fn_tool("f", root_ref_formats, None)],
        });
        let (body, _) = run_responses_default(&seq_api, None);
        assert_eq!(strict_flags(&body), ["true"], "sequential Qwen root anyOf $ref formats fits");
    }
}
