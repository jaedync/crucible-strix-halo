//! Request value checks: server/tool_requests.py validate_tools (with tool_schema.check_schema and the schema limits
//! of server/schema_limits.py) and server/json_values.py (json_value, history_arguments, json_arguments).
use crate::error::ApiError;
use crucible_chat::pyjson::{self, Duplicates, LoadOptions};
use crucible_chat::tools::schema::{self, check_schema, is_schema_limit, WorkBudget};
use crucible_chat::tools::{ToolError, ToolResult};
use crucible_chat::{Dict, Value};

/// json_values.json_value(value, field): the value when it is plain JSON within the limits.
pub fn json_value(value: &Value, field: &str) -> Result<Value, ApiError> {
    schema::json_value(value, false, 0).map(|_| value.clone()).map_err(|e| tool_api_error(e, field))
}

/// The ApiError of a failed json_value (it raises ApiError only).
fn tool_api_error(error: ToolError, field: &str) -> ApiError {
    match error {
        ToolError::Api(m) => ApiError::param(m, field),
        other => ApiError::param(other.to_string(), field),
    }
}

/// json_values.json_arguments: the arguments (JSON text or a value) as a JSON object.
pub fn json_arguments(value: &Value, field: &str) -> Result<Value, ApiError> {
    let (parsed, tainted) = match value {
        Value::Str(text) => {
            let options = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: true };
            match pyjson::loads_report(text, options) {
                Ok(result) => result,
                // Python reads the deeper text (its C scanner goes much deeper), and json_value refuses the value.
                Err(error) if error.is_too_deep() => {
                    (schema::nested_past_limit(text.trim_start().starts_with('{')), false)
                }
                Err(_) => {
                    return Err(ApiError::param(
                        "Tool arguments must contain valid JSON without duplicate fields.",
                        field,
                    ))
                }
            }
        }
        other => (other.clone(), false),
    };
    schema::json_value(&parsed, tainted, 0).map_err(|e| tool_api_error(e, field))?;
    if !matches!(parsed, Value::Dict(_)) {
        return Err(ApiError::param("Tool arguments must be a JSON object.", field));
    }
    Ok(parsed)
}

/// json_values.history_arguments: the arguments of an assistant tool call in the history. A streamed call that the
/// server later judged invalid reaches the client as a prefix of its JSON object: "", or a cut after a value or
/// inside a string value. This closes exactly these prefixes; anything else still needs valid JSON.
pub fn history_arguments(value: &Value, field: &str) -> Result<Value, ApiError> {
    if let Value::Str(text) = value {
        if !text.is_empty() && !text.starts_with('{') {
            return json_arguments(value, field);
        }
        if text.is_empty() {
            return Ok(Value::Dict(Dict::new()));
        }
    }
    let error = match json_arguments(value, field) {
        Ok(parsed) => return Ok(parsed),
        Err(error) => error,
    };
    let Value::Str(text) = value else { return Err(error) };
    for suffix in ["}", "\"}"] {
        if let Ok(parsed) = json_arguments(&Value::Str(format!("{text}{suffix}")), field) {
            return Ok(parsed);
        }
    }
    Err(error)
}

const TOOL_SCHEMA_INVALID: &str = "The tool schema is invalid or exceeds its size, depth, reference, or work limit.";

/// tool_requests.validate_tools: the request's function tools, normalized, with their parameter schemas checked
/// against one shared WorkBudget.
pub fn validate_tools(value: &Value) -> Result<Vec<Value>, ApiError> {
    let items = match value {
        Value::List(items) if items.len() <= 128 => items,
        _ => return Err(ApiError::param("tools must be a list of at most 128 functions.", "tools")),
    };
    let mut normalized: Vec<Value> = vec![];
    let mut names: Vec<String> = vec![];
    let mut budget = WorkBudget::new();
    for item in items {
        let ok = matches!(item, Value::Dict(d) if d.keys().all(|k| k == "type" || k == "function")
            && d.get("type").and_then(Value::as_str) == Some("function"));
        if !ok {
            return Err(ApiError::param("Each tool must have type function and a function object.", "tools"));
        }
        let function = match item.get("function") {
            Some(Value::Dict(f))
                if f.keys().all(|k| ["name", "description", "parameters", "strict"].contains(&k.as_str())) =>
            {
                f
            }
            _ => {
                return Err(ApiError::param(
                    "A function supports name, description, parameters, and strict only.",
                    "tools",
                ))
            }
        };
        let name = crate::tool_requests::function_name(function.get("name"), "tools")?;
        if names.contains(&name) {
            return Err(ApiError::param("Tool function names must be unique.", "tools"));
        }
        names.push(name);
        if function.get("description").is_some_and(|d| !matches!(d, Value::Str(_))) {
            return Err(ApiError::param("A tool description must be text.", "tools"));
        }
        if function.get("strict").is_some_and(|d| !matches!(d, Value::Bool(_) | Value::Null)) {
            return Err(ApiError::param("A tool strict flag must be true or false.", "tools"));
        }
        let default_params;
        let parameters = match function.get("parameters") {
            Some(p) => p,
            None => {
                default_params = default_parameters();
                &default_params
            }
        };
        let object =
            matches!(parameters, Value::Dict(p) if p.get("type").is_none_or(|t| t.as_str() == Some("object")));
        if !object {
            return Err(ApiError::param("Function parameters must describe a JSON object.", "tools"));
        }
        match parameters.get("properties") {
            None => {}
            Some(Value::Dict(props)) => {
                for (key, schema) in props {
                    let bad_key =
                        key.is_empty() || key.chars().count() > 256 || key.chars().any(|c| "<>\r\n".contains(c));
                    if bad_key || !matches!(schema, Value::Dict(_) | Value::Bool(_)) {
                        return Err(ApiError::param(
                            "Parameter names must fit a template tag; each schema must be an object or boolean.",
                            "tools",
                        ));
                    }
                }
            }
            Some(_) => return Err(ApiError::param("Function parameter properties must be an object.", "tools")),
        }
        let tool = checked_tool(function, parameters, &mut budget).map_err(|error| {
            if is_schema_limit(&error) {
                ApiError::param(error_text(&error), "tools")
            } else {
                ApiError::param(TOOL_SCHEMA_INVALID, "tools")
            }
        })?;
        // The cache of the budget keys on the addresses of this tool's schema values: the tool stays alive (and its
        // nested values stay in place) until the budget is gone.
        normalized.push(tool);
    }
    Ok(normalized)
}

/// The text of a ValueError (str(exc)).
fn error_text(error: &ToolError) -> String {
    match error {
        ToolError::Value(m) | ToolError::Type(m) | ToolError::Api(m) | ToolError::Escape(m) => m.clone(),
        other => other.to_string(),
    }
}

fn default_parameters() -> Value {
    let mut d = Dict::new();
    d.insert("type".into(), Value::str("object"));
    d.insert("properties".into(), Value::Dict(Dict::new()));
    Value::Dict(d)
}

/// The try block of validate_tools: inspect the parameters before cloning, copy the tool (preserving key order)
/// and check its schema.
fn checked_tool(function: &Dict, parameters: &Value, budget: &mut WorkBudget) -> ToolResult<Value> {
    budget.inspect(parameters)?;
    let mut f = Dict::with_capacity(function.len() + 1);
    let mut had_params = false;
    for (k, v) in function {
        // A null strict flag has the same prompt and grammar as an omitted flag.
        if k == "strict" && v.is_null() {
            continue;
        }
        if k == "parameters" {
            f.insert(k.clone(), parameters.clone());
            had_params = true;
        } else {
            f.insert(k.clone(), v.clone());
        }
    }
    if !had_params {
        f.insert("parameters".into(), parameters.clone());
    }
    let mut tool = Dict::new();
    tool.insert("type".into(), Value::str("function"));
    tool.insert("function".into(), Value::Dict(f));
    let tool = Value::Dict(tool);
    schema::json_value(&tool, false, 0)?;
    let root = tool.get("function").and_then(|f| f.get("parameters")).expect("inserted above");
    check_schema(root, root, 0, budget)?;
    Ok(tool)
}

/// server/tests/test_tools.py (the tool fields), test_tool_schema_budget.py (the request side) and the history
/// prefixes of test_tool_stream.py (train-13 soak S5).
#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{validate_request, ValidateOptions};
    use crate::dict;
    use crucible_chat::pyjson::dumps;
    use proptest::{prelude::*, sample::select};
    proptest! {
        #[test]
        fn argument_object_and_json_text_are_equivalent(
            key in "[a-z水]{1,10}",
            value in ".{0,18}",
            n in any::<i64>(),
        ) {
            let args = Value::Dict(dict! {&key => vec![Value::str(value), Value::Dict(dict! {"n" => n})]});
            let encoded = dumps(&args);
            for input in [args, Value::str(&encoded)] {
                prop_assert_eq!(&dumps(&json_arguments(&input, "tools").unwrap()), &encoded);
                prop_assert_eq!(&dumps(&history_arguments(&input, "messages").unwrap()), &encoded);
            }
        }

        #[test]
        fn duplicate_arguments_stay_invalid_after_history_repair(key in "[a-z]{1,10}", number in any::<i64>()) {
            let prefix = format!(r#"{{"{key}":null,"{key}":{number}"#);
            for text in [format!("{prefix}}}"), prefix] {
                let arg = Value::str(text);
                let invalid = json_arguments(&arg, "messages").unwrap_err();
                let history = history_arguments(&arg, "messages").unwrap_err();
                prop_assert_eq!(
                    (history.status, history.param, history.message),
                    (400, Some("messages".into()), invalid.message)
                );
            }
        }
    }

    fn v(text: &str) -> Value {
        pyjson::loads(text).expect("test JSON")
    }

    const TOOLS: &str = r#"[{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {
        "type": "object", "properties": {"path": {"type": "string"}, "offset": {"type": "integer"},
        "flags": {"type": "object"}}, "required": ["path"], "additionalProperties": false}}}]"#;

    fn tools_error(value: &Value) -> String {
        let error = validate_tools(value).expect_err("refused");
        assert_eq!((error.status, error.param.as_deref()), (400, Some("tools")));
        error.message
    }

    fn one(parameters: &Value) -> Value {
        Value::List(vec![Value::Dict(crucible_chat::Dict::from_iter([
            ("type".to_string(), Value::str("function")),
            (
                "function".to_string(),
                Value::Dict(crucible_chat::Dict::from_iter([
                    ("name".to_string(), Value::str("f")),
                    ("parameters".to_string(), parameters.clone()),
                ])),
            ),
        ]))])
    }

    proptest! {
        #[test]
        fn only_history_closes_streamed_json_strings(key in ".{0,12}", text in ".{0,24}") {
            let object = Value::Dict(dict! { &key => format!("{text}\n\"\\雪") });
            let full = dumps(&object);
            for cut in [1, 2] {
                let prefix = Value::str(&full[..full.len() - cut]);
                prop_assert!(json_arguments(&prefix, "messages").is_err());
                prop_assert_eq!(dumps(&history_arguments(&prefix, "messages").unwrap()), full.as_str());
            }
            let key = dumps(&Value::str(key));
            for bad in [format!("{{{key}:1,{key}:2"), format!(r#"{{{key}:"\"#), format!("{{{key}:NaN")] {
                let error = history_arguments(&Value::str(bad), "messages").unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some("messages")));
            }
        }

        #[test]
        fn tools_require_unique_names_and_at_most_128_entries(
            count in prop_oneof![8 => 0usize..8, 1 => 127usize..=129],
            duplicate in any::<bool>(),
        ) {
            let tools = (0..count).map(|i| {
                let n = if duplicate && i + 1 == count { 0 } else { i };
                Value::Dict(dict! { "type" => "function", "function" => dict! { "name" => format!("f{n}") } })
            }).collect();
            let input = Value::List(tools);
            if count > 128 || duplicate && count > 1 {
                prop_assert!(!tools_error(&input).is_empty());
            } else {
                let out = validate_tools(&input).unwrap();
                prop_assert_eq!(out.len(), count);
                for tool in out {
                    let params = tool.get("function").unwrap().get("parameters").unwrap();
                    prop_assert_eq!(dumps(params), r#"{"type": "object", "properties": {}}"#);
                }
            }
        }

        #[test]
        fn tool_names_count_ascii_and_parameter_names_count_characters(
            size in select(&[0usize, 1, 63, 64, 65]),
            first in select(&['a', '_', '-', '9', '.', 'é']),
            width in select(&[0usize, 1, 255, 256, 257]),
            ch in select(&['x', 'é', '雪', '🚀', '<', '>', '\n', '\r']),
            strict in prop::option::of(any::<bool>()),
        ) {
            let name = first.to_string().repeat(size);
            let key = ch.to_string().repeat(width);
            let params = dict! { "properties" => dict! { key => true } };
            let function = dict! { "name" => name, "strict" => strict, "parameters" => params };
            let input = Value::List(vec![Value::Dict(dict! { "type" => "function", "function" => function })]);
            let valid = (1..=64).contains(&size) && !matches!(first, '.' | 'é')
                && (1..=256).contains(&width) && !"<>\n\r".contains(ch);
            if valid {
                let tools = validate_tools(&input).unwrap();
                let function = tools[0].get("function").unwrap();
                prop_assert_eq!(function.get("strict").is_some(), strict.is_some());
                let normalized = Value::List(tools);
                prop_assert_eq!(dumps(&Value::List(validate_tools(&normalized).unwrap())), dumps(&normalized));
            } else {
                prop_assert!(!tools_error(&input).is_empty());
            }
        }

        #[test]
        fn stop_limits_count_utf8_bytes_and_list_entries(
            bytes in select(&[0usize, 1, 4095, 4096, 4097]),
            ch in any::<char>(),
            count in 0usize..=5,
            single in any::<bool>(),
            non_text in any::<bool>(),
        ) {
            let text = ch.to_string().repeat(bytes / ch.len_utf8()) + &"a".repeat(bytes % ch.len_utf8());
            let mut values = vec![Value::str("end"); count];
            let item = if non_text { Value::Int(1) } else { Value::str(&text) };
            let stop = if single {
                item
            } else {
                if let Some(last) = values.last_mut() { *last = item; }
                Value::List(values)
            };
            let body = Value::Dict(dict! { "prompt" => "x", "seed" => 0, "stop" => stop });
            let request = validate_request(&body, "completion", &ValidateOptions::new("m"));
            if !single && count == 0 {
                prop_assert!(request.unwrap().stop.is_empty());
            } else if non_text || !(1..=4096).contains(&bytes) || !single && count > 4 {
                let error = request.unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some("stop")));
            } else {
                let mut expected = vec!["end".to_string(); if single { 0 } else { count - 1 }];
                expected.push(text);
                prop_assert_eq!(request.unwrap().stop, expected);
            }
        }

        #[test]
        fn response_format_respects_route_shape_and_engine_support(
            kind in select(&["completion", "chat"]),
            format in select(&["text", "json_object", "json_schema", "json"]),
            structured in any::<bool>(),
            extra in any::<bool>(),
            strict in select(vec![Value::Null, Value::Bool(false), Value::Bool(true), Value::Int(1)]),
        ) {
            let mut fields = dict! { "type" => format };
            let bad_strict = format == "json_schema" && matches!(strict, Value::Int(_));
            if format == "json_schema" {
                let spec = dict! { "schema" => dict! { "type" => "object" }, "strict" => strict };
                fields.insert("json_schema".into(), Value::Dict(spec));
            }
            if extra { fields.insert("unknown".into(), Value::Null); }
            let mut body = if kind == "chat" {
                dict! { "messages" => vec![v(r#"{"role":"user","content":"hi"}"#)] }
            } else {
                dict! { "prompt" => "hi" }
            };
            body.insert("response_format".into(), Value::Dict(fields));
            body.insert("seed".into(), Value::Int(0));
            let mut options = ValidateOptions::new("m");
            options.structured = structured;
            let result = validate_request(&Value::Dict(body), kind, &options);
            if kind == "chat" && format != "json" && !extra && !bad_strict && (structured || format == "text") {
                let request = result.unwrap();
                let actual = request.constraint.as_ref().and_then(|v| v.get("kind")).and_then(Value::as_str);
                prop_assert_eq!(actual, (format != "text").then_some(format));
            } else {
                let error = result.unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some("response_format")));
            }
        }
    }

    #[test]
    fn tools_are_normalized() {
        let tools = validate_tools(&v(TOOLS)).unwrap();
        assert_eq!(dumps(&Value::List(tools)), dumps(&v(TOOLS)));
        let bare = validate_tools(&v(r#"[{"type": "function", "function": {"name": "f"}}]"#)).unwrap();
        assert_eq!(
            dumps(&bare[0]),
            r#"{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}"#
        );
    }

    #[test]
    fn bad_tools_are_refused() {
        let read = v(TOOLS).as_list().unwrap()[0].clone();
        for (value, message) in [
            (Value::List(vec![read.clone(), read]), "Tool function names must be unique."),
            (
                v(r#"[{"type": "function", "function": {"name": "bad>name"}}]"#),
                "Function names must use 1 to 64 letters, digits, underscores, or hyphens.",
            ),
            (v(r#"{"type": "function"}"#), "tools must be a list of at most 128 functions."),
            (
                v(r#"[{"type": "other", "function": {"name": "f"}}]"#),
                "Each tool must have type function and a function object.",
            ),
            (
                v(r#"[{"type": "function", "function": {"name": "f", "x": 1}}]"#),
                "A function supports name, description, parameters, and strict only.",
            ),
            (
                v(r#"[{"type": "function", "function": {"name": "f", "description": 1}}]"#),
                "A tool description must be text.",
            ),
            (
                v(r#"[{"type": "function", "function": {"name": "f", "strict": 1}}]"#),
                "A tool strict flag must be true or false.",
            ),
            (one(&v(r#"{"type": "array"}"#)), "Function parameters must describe a JSON object."),
            (one(&v(r#"{"properties": []}"#)), "Function parameter properties must be an object."),
            (
                one(&v(r#"{"properties": {"a<b": {}}}"#)),
                "Parameter names must fit a template tag; each schema must be an object or boolean.",
            ),
            (
                one(&v(r#"{"properties": {"a": 1}}"#)),
                "Parameter names must fit a template tag; each schema must be an object or boolean.",
            ),
            (one(&v(r#"{"properties": {"a": {"type": "wrong"}}}"#)), TOOL_SCHEMA_INVALID),
        ] {
            assert_eq!(tools_error(&value), message, "{}", dumps(&value));
        }
        let many = Value::List(
            (0..129).map(|i| v(&format!(r#"{{"type": "function", "function": {{"name": "f{i}"}}}}"#))).collect(),
        );
        assert_eq!(tools_error(&many), "tools must be a list of at most 128 functions.");
    }

    /// test_tool_schema_budget.py test_limits_rejected_before_submit and test_input_budget_is_shared_across_functions.
    #[test]
    fn schema_limits_are_named_and_shared_across_functions() {
        let bytes = v(&format!(r#"{{"type": "object", "description": "{}"}}"#, "x".repeat(131073)));
        assert!(tools_error(&one(&bytes)).contains("MAX_SCHEMA_BYTES = 131072"));
        let names: Vec<String> = (0..=schema::MAX_SCHEMA_NODES / 2).map(|i| format!(r#""p{i}": true"#)).collect();
        let wide = v(&format!(r#"{{"type": "object", "properties": {{{}}}}}"#, names.join(",")));
        assert!(tools_error(&one(&wide)).contains("MAX_SCHEMA_NODES = 16384"));
        let refs = vec![r##"{"$ref": "#/$defs/d"}"##; 513].join(",");
        let many_refs = v(&format!(r#"{{"type": "object", "$defs": {{"d": true}}, "allOf": [{refs}]}}"#));
        assert!(tools_error(&one(&many_refs)).contains("MAX_SCHEMA_REFERENCES = 512"));
        let looped = v(
            r##"{"type": "object", "$defs": {"loop": {"$ref": "#/$defs/loop"}}, "allOf": [{"$ref": "#/$defs/loop"}]}"##,
        );
        assert!(tools_error(&one(&looped)).contains("schema"));
        let mut deep = String::from("true");
        for _ in 0..65 {
            deep = format!(r#"{{"items": {deep}}}"#);
        }
        let deep = v(&format!(r#"{{"type": "object", "properties": {{"value": {deep}}}}}"#));
        assert!(tools_error(&one(&deep)).contains("MAX_SCHEMA_DEPTH = 64"));
        let props: Vec<String> = (0..1000).map(|i| format!(r#""p{i}": {{"type": "integer"}}"#)).collect();
        let schema = format!(r#"{{"type": "object", "properties": {{{}}}}}"#, props.join(","));
        let shared = |count: usize| {
            let tools: Vec<String> = (0..count)
                .map(|i| format!(r#"{{"type": "function", "function": {{"name": "f{i}", "parameters": {schema}}}}}"#))
                .collect();
            v(&format!("[{}]", tools.join(",")))
        };
        assert!(validate_tools(&shared(1)).is_ok());
        assert!(tools_error(&shared(5)).contains("MAX_SCHEMA_NODES"));
    }

    /// A json_value fault inside the try block is a ValueError there: the generic message.
    #[test]
    fn a_nesting_fault_of_the_tool_copy_is_the_generic_message() {
        let mut deep = String::from("1");
        for _ in 0..63 {
            deep = format!("[{deep}]");
        }
        let schema = v(&format!(r#"{{"type": "object", "default": {deep}}}"#));
        assert_eq!(tools_error(&one(&schema)), TOOL_SCHEMA_INVALID);
    }

    #[test]
    fn validate_tools_preserves_key_order_without_double_cloning() {
        let input = v(
            r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"string"}}},"strict":true}}]"#,
        );
        let out = validate_tools(&input).expect("valid tool");
        let keys: Vec<&str> = out[0]
            .get("function")
            .and_then(Value::as_dict)
            .expect("function dict")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, vec!["name", "parameters", "strict"]);
    }

    #[test]
    fn history_arguments_close_the_streamed_prefixes() {
        let ok = |text: &str| dumps(&history_arguments(&Value::str(text), "messages").unwrap());
        assert_eq!(ok(""), "{}");
        assert_eq!(ok(r#"{"path":"a.py""#), r#"{"path": "a.py"}"#);
        assert_eq!(ok(r#"{"path":"a."#), r#"{"path": "a."}"#);
        assert_eq!(ok(r#"{"a":1}"#), r#"{"a": 1}"#);
        assert_eq!(dumps(&history_arguments(&v(r#"{"a": 1}"#), "messages").unwrap()), r#"{"a": 1}"#);
        let bad = |value: &Value| history_arguments(value, "messages").unwrap_err().message;
        assert_eq!(
            bad(&Value::str(r#"{"path":"a","path":"b"}"#)),
            "Tool arguments must contain valid JSON without duplicate fields."
        );
        assert_eq!(
            bad(&Value::str(r#"{"path":NaN}"#)),
            "Tool arguments must contain valid JSON without duplicate fields."
        );
        assert_eq!(bad(&Value::str("[1]")), "Tool arguments must be a JSON object.");
        assert_eq!(bad(&Value::str(r#"{"a":"#)), "Tool arguments must contain valid JSON without duplicate fields.");
        assert_eq!(bad(&Value::Int(1)), "Tool arguments must be a JSON object.");
        assert_eq!(bad(&Value::str(r#"{"a":"\ud800"}"#)), "Text must contain valid Unicode.");
        let deep = format!(r#"{{"a":{}{}}}"#, "[".repeat(1000), "]".repeat(1000));
        assert_eq!(bad(&Value::str(&deep)), "JSON nesting must not exceed 64 levels.");
    }
}
