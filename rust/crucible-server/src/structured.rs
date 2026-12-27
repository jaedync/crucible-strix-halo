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

/// structured.parameter_value: the grammar of one parameter value; None for raw text. end_tag: the tag that ends a raw
/// string value in the call form.
pub fn parameter_value(
    schema: &Value,
    root: &Value,
    field: &str,
    budget: &mut WorkBudget,
    end_tag: &str,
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
    let mut sub = schema.as_dict().cloned().unwrap_or_default();
    // References resolve against the tool's parameters object: keep its definitions beside the value's schema. Only
    // a value with a reference gets them.
    for key in ["$defs", "definitions"] {
        if let Some(defs) = root.get(key) {
            if !sub.contains_key(key) && has_ref(&Value::Dict(sub.clone())) {
                sub.insert(key.to_string(), defs.clone());
            }
        }
    }
    Ok(Some(Value::Dict(dict! {
        "type" => "json_schema",
        "json_schema" => grammar_schema(&Value::Dict(sub)),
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
pub(crate) fn strict_arguments(
    parameters: &Value,
    budget: &mut WorkBudget,
    mut element: impl FnMut(&str, &Value, &mut WorkBudget) -> Result<Value, ApiError>,
) -> Result<Vec<Value>, ApiError> {
    let resolved = tool_root(parameters, budget)?;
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
    for (key, schema) in properties {
        // The boolean schema false forbids the parameter: the call never holds it.
        if matches!(resolve(schema, parameters, 0, budget).map_err(limit_only("tools"))?, Value::Bool(false)) {
            if required.contains(key) {
                return Err(ApiError::param("A strict tool requires a parameter whose schema is false.", "tools")
                    .with_code("constraint_impossible"));
            }
            continue;
        }
        let item = element(key, schema, budget)?;
        elements.push(if required.contains(key) {
            item
        } else {
            Value::Dict(dict! {"type" => "optional", "content" => item})
        });
    }
    Ok(elements)
}

/// structured.call_format: one call of \`tool\` in the checkpoint's form. A tool that is not strict takes any parameter
/// text.
pub fn call_format(tool: &Value, strict: bool) -> Result<Value, ApiError> {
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
    let mut budget = grammar_work_budget();
    let elements = strict_arguments(parameters, &mut budget, |key, schema, budget| {
        Ok(parameter_tag(key, parameter_value(schema, parameters, "tools", budget, "</parameter>")?))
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

fn star_after_newline(one: &Value) -> Value {
    Value::Dict(dict! {
        "type" => "star",
        "content" => Value::Dict(dict! {"type" => "sequence", "elements" => vec![const_string("\n"), one.clone()]}),
    })
}

/// structured.tool_format: the call grammar for tool_choice required or named, or the triggered calls for auto; None
/// when not enforced.
pub fn tool_format(tools: &[Value], choice: &Value, parallel: bool) -> Result<Option<Calls>, ApiError> {
    tool_format_with(tools, choice, parallel, |tool| call_format(tool, is_strict(tool)))
}

/// tool_format with another format of one call.
fn tool_format_with(
    tools: &[Value],
    choice: &Value,
    parallel: bool,
    format: impl Fn(&Value) -> Result<Value, ApiError>,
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
    let calls = tools.iter().map(format).collect::<Result<Vec<_>, _>>()?;
    let one = if calls.len() == 1 {
        calls[0].clone()
    } else {
        Value::Dict(dict! {"type" => "or", "elements" => calls.clone()})
    };
    if choice.as_str() == Some("required") {
        if !parallel {
            return Ok(Some(Calls::Format(one)));
        }
        let more = star_after_newline(&one);
        return Ok(Some(Calls::Format(Value::Dict(dict! {"type" => "sequence", "elements" => vec![one, more]}))));
    }
    Ok(Some(Calls::Auto(calls)))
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
    let strict_parameters = || -> Vec<&Value> {
        tools
            .iter()
            .filter(|tool| is_strict(tool) && named.is_none_or(|n| function_name(tool) == n))
            .map(|tool| tool.get("function").and_then(|f| f.get("parameters")).unwrap_or(&empty))
            .collect()
    };
    // Bound every schema that reaches the grammar compiler at the shared node cap before building tags.
    let mut grammar_nodes = grammar_work_budget();
    if let Some(Answer::JsonSchema(schema)) = &answer {
        grammar_nodes.inspect(schema).map_err(limit_only(field))?;
    }
    if need_calls {
        for parameters in strict_parameters() {
            grammar_nodes.inspect(parameters).map_err(limit_only("tools"))?;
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
        hy4::tool_format(tools, choice, parallel)?.map(Built::Block)
    } else if form == Some("deepseekv41") {
        deepseekv41::tool_format(tools, choice, parallel)?.map(Built::Block)
    } else if nemochonk {
        nemochonk::tool_format(tools, choice, parallel, answer.is_some())?.map(|built| match built {
            nemochonk::BuiltCalls::Block(format) => Built::Block(format),
            nemochonk::BuiltCalls::AutoWithAnswer(calls) => Built::NemoAuto(calls),
        })
    } else {
        tool_format(tools, choice, parallel)?.map(Built::Qwen)
    };
    // The grammar limits of every schema that goes into this request's grammar.
    let mut budget = GrammarBudget::new();
    if let Some(Answer::JsonSchema(schema)) = &answer {
        budget.check(schema, field)?;
    }
    if calls.is_some() {
        for parameters in strict_parameters() {
            budget.check(parameters, "tools")?;
        }
    }
    let format = match (calls, &answer) {
        (None, None) => return Ok(None),
        (None, Some(Answer::JsonObject)) => {
            return Ok(Some(Value::Dict(dict! {"kind" => "json_object", "spec" => ""})));
        }
        (None, Some(Answer::JsonSchema(schema))) => {
            let spec = compact(&format_grammar::response_grammar_schema(schema))?;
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
            let one = if tags.len() == 1 {
                tags[0].clone()
            } else {
                Value::Dict(dict! {"type" => "or", "elements" => tags.clone()})
            };
            let more: Vec<Value> = if parallel { vec![star_after_newline(&one)] } else { vec![] };
            let text_then_calls = |at_least_one: bool| -> Value {
                let first = Value::Dict(dict! {
                    "type" => "triggered_tags", "triggers" => vec![Value::str("<tool_call>")], "tags" => tags.clone(),
                    "at_least_one" => at_least_one, "stop_after_first" => true,
                });
                if more.is_empty() {
                    first
                } else {
                    let mut elements = vec![first];
                    elements.extend(more.iter().cloned());
                    Value::Dict(dict! {"type" => "sequence", "elements" => elements})
                }
            };
            match answer {
                Some(answer) => Value::Dict(dict! {
                    "type" => "or", "elements" => vec![answer_format(answer), text_then_calls(true)],
                }),
                None => text_then_calls(false),
            }
        }
        (Some(Built::NemoAuto(calls)), Some(answer)) => {
            Value::Dict(dict! {"type" => "or", "elements" => vec![answer_format(answer), calls]})
        }
        (Some(Built::NemoAuto(calls)), None) => calls,
        (Some(Built::Qwen(Calls::Format(format))), _) => format,
    };
    let spec = compact(&Value::Dict(dict! {"type" => "structural_tag", "format" => format}))?;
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
