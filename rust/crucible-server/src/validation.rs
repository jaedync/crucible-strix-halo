//! Request value checks: server/tool_requests.py validate_tools (with tool_schema.check_schema and the schema limits
//! of server/schema_limits.py) and server/json_values.py (json_value, history_arguments, json_arguments).
use crate::error::ApiError;
use crucible_chat::exact_cache::{list_bytes, ExactCache};
use crucible_chat::pyjson::{self, Duplicates, LoadBudget, LoadOptions};
use crucible_chat::tools::schema::{self, check_schema, is_schema_limit, WorkBudget};
use crucible_chat::tools::{ToolError, ToolResult};
use crucible_chat::{Dict, Value};
use std::sync::Arc;

/// json_values.json_value(value, field): the value when it is plain JSON within the limits.
pub fn json_value(value: &Value, field: &str) -> Result<Value, ApiError> {
    schema::json_value(value, false, 0).map(|_| value.clone()).map_err(|e| tool_api_error(e, field))
}

/// json_value of a value that the caller gives away: no copy.
pub(crate) fn checked_json(value: Value, field: &str) -> Result<Value, ApiError> {
    schema::json_value(&value, false, 0).map_err(|e| tool_api_error(e, field))?;
    Ok(value)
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
    let mut budget = LoadBudget::new(crate::api::REQUEST_JSON_LIMITS);
    json_arguments_with_budget(value, field, &mut budget)
}

/// Same as [json_arguments], enforcing a shared request-wide [LoadBudget].
pub fn json_arguments_with_budget(value: &Value, field: &str, budget: &mut LoadBudget) -> Result<Value, ApiError> {
    let (parsed, tainted) = match value {
        Value::Str(text) => {
            let options = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: true };
            match pyjson::loads_report_with_budget(text, options, budget) {
                Ok(result) => result,
                Err(error) if error.is_too_many_nodes() => {
                    return Err(
                        ApiError::param("The tool arguments exceed the maximum JSON node limit.", field)
                            .with_code("json_node_limit"),
                    );
                }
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

/// json_values.history_arguments: the arguments of an assistant tool call in the history. A client keeps the prefix of
/// a call that a token limit cut, and sends null or "" for a call without arguments. This closes a cut JSON object at
/// any depth and drops its last member if that has no value yet. All other text needs valid JSON.
pub fn history_arguments(value: &Value, field: &str) -> Result<Value, ApiError> {
    let mut budget = LoadBudget::new(crate::api::REQUEST_JSON_LIMITS);
    history_arguments_with_budget(value, field, &mut budget)
}

/// Same as [history_arguments], debiting every parse attempt against one shared request-wide [LoadBudget].
pub fn history_arguments_with_budget(value: &Value, field: &str, budget: &mut LoadBudget) -> Result<Value, ApiError> {
    let text = match value {
        Value::Null => return Ok(Value::Dict(Dict::new())),
        Value::Str(text) if crate::api::py_strip(text).is_empty() => return Ok(Value::Dict(Dict::new())),
        Value::Str(text) => text,
        _ => return json_arguments_with_budget(value, field, budget),
    };
    let error = match json_arguments_with_budget(value, field, budget) {
        Ok(parsed) => return Ok(parsed),
        Err(error) if error.code.as_deref() == Some("json_node_limit") => return Err(error),
        Err(error) => error,
    };
    let Some(closed) = close_json_prefix(text) else { return Err(error) };
    // A name that the object already has is a duplicate field, also when its value is cut.
    if let Some(probe) = closed.probe {
        if let Err(probe_err) = json_arguments_with_budget(&Value::Str(probe), field, budget) {
            if probe_err.code.as_deref() == Some("json_node_limit") {
                return Err(probe_err);
            }
            return Err(error);
        }
    }
    json_arguments_with_budget(&Value::Str(closed.text), field, budget).map_err(|close_err| {
        if close_err.code.as_deref() == Some("json_node_limit") {
            close_err
        } else {
            error
        }
    })
}

struct ClosedPrefix {
    text: String,
    /// The text with null for the value that the closed text leaves out.
    probe: Option<String>,
}

fn json_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

/// Where a scalar ends, or that the text cuts it. None: no JSON scalar starts like this.
enum Scalar {
    Ends(usize),
    Cut,
}

fn json_string(bytes: &[u8]) -> Option<Scalar> {
    let mut index = 1;
    while let Some(&byte) = bytes.get(index) {
        match byte {
            b'"' => return Some(Scalar::Ends(index + 1)),
            0..0x20 => return None,
            b'\\' => match bytes.get(index + 1) {
                None => return Some(Scalar::Cut),
                Some(b'u') => {
                    let hex = &bytes[index + 2..bytes.len().min(index + 6)];
                    if !hex.iter().all(u8::is_ascii_hexdigit) {
                        return None;
                    }
                    if hex.len() < 4 {
                        return Some(Scalar::Cut);
                    }
                    index += 6;
                }
                Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => index += 2,
                Some(_) => return None,
            },
            _ => index += 1,
        }
    }
    Some(Scalar::Cut)
}

/// A number at the end of the text counts as complete if it is one.
fn json_number(bytes: &[u8]) -> Option<Scalar> {
    let digits = |from: usize| from + bytes[from..].iter().take_while(|b| b.is_ascii_digit()).count();
    let start = usize::from(bytes[0] == b'-');
    let mut end = if bytes.get(start) == Some(&b'0') { start + 1 } else { digits(start) };
    if end == start {
        return (end == bytes.len()).then_some(Scalar::Cut);
    }
    for exponent in [false, true] {
        let mut from = match bytes.get(end) {
            Some(b'.') if !exponent => end + 1,
            Some(b'e' | b'E') if exponent => end + 1,
            _ => continue,
        };
        if exponent && matches!(bytes.get(from), Some(b'+' | b'-')) {
            from += 1;
        }
        end = digits(from);
        if end == from {
            return (end == bytes.len()).then_some(Scalar::Cut);
        }
    }
    Some(Scalar::Ends(end))
}

fn json_scalar(bytes: &[u8]) -> Option<Scalar> {
    match bytes[0] {
        b'"' => json_string(bytes),
        b'-' | b'0'..=b'9' => json_number(bytes),
        _ => {
            let word = [&b"true"[..], b"false", b"null"].into_iter().find(|word| word[0] == bytes[0])?;
            if bytes.starts_with(word) {
                Some(Scalar::Ends(word.len()))
            } else {
                word.starts_with(bytes).then_some(Scalar::Cut)
            }
        }
    }
}

/// What can come next in the open array or object.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    /// An item, or the end of a new container.
    First,
    Item,
    Colon,
    Value,
    /// A comma or the end of the container.
    More,
}

/// Close the open strings, arrays and objects of a cut JSON object. None: no JSON object starts like this.
fn close_json_prefix(text: &str) -> Option<ClosedPrefix> {
    let bytes = text.as_bytes();
    let mut index = bytes.iter().position(|&b| !json_space(b))?;
    if bytes[index] != b'{' {
        return None;
    }
    index += 1;
    let mut open = vec![b'}'];
    // The end of the last complete item, and of the name that has no value yet.
    let (mut next, mut complete, mut name) = (Next::First, index, None);
    let ends = |open: &[u8]| open.iter().rev().map(|&c| char::from(c)).collect::<String>();
    while let Some(&byte) = bytes.get(index) {
        let end = *open.last()?;
        match (byte, next) {
            _ if json_space(byte) => index += 1,
            (_, Next::First | Next::More) if byte == end => {
                open.pop();
                if open.is_empty() {
                    return None;
                }
                index += 1;
                (next, complete) = (Next::More, index);
            }
            (b',', Next::More) => (next, index) = (Next::Item, index + 1),
            (b':', Next::Colon) => (next, index) = (Next::Value, index + 1),
            (_, Next::More | Next::Colon) => return None,
            (_, Next::First | Next::Item) if end == b'}' => {
                if byte != b'"' {
                    return None;
                }
                match json_string(&bytes[index..])? {
                    Scalar::Ends(length) => index += length,
                    Scalar::Cut => break,
                }
                (next, name) = (Next::Colon, Some(index));
            }
            (b'{' | b'[', _) => {
                open.push(if byte == b'{' { b'}' } else { b']' });
                index += 1;
                (next, complete, name) = (Next::First, index, None);
            }
            _ => match json_scalar(&bytes[index..])? {
                Scalar::Ends(length) => {
                    index += length;
                    (next, complete, name) = (Next::More, index, None);
                }
                Scalar::Cut if byte == b'"' => {
                    let kept = &text[..text.len() - cut_escape(&text[index..])];
                    return Some(ClosedPrefix { text: format!("{kept}\"{}", ends(&open)), probe: None });
                }
                Scalar::Cut => break,
            },
        }
    }
    let ends = ends(&open);
    let probe = name.map(|name| format!("{}:null{ends}", &text[..name]));
    Some(ClosedPrefix { text: format!("{}{ends}", &text[..complete]), probe })
}

/// The length of the escape that the end of a JSON string cuts. A high surrogate without its pair is cut too.
fn cut_escape(string: &str) -> usize {
    let bytes = string.as_bytes();
    let (mut index, mut high) = (0, None);
    while index < bytes.len() {
        if bytes[index] != b'\\' {
            (index, high) = (index + 1, None);
            continue;
        }
        let length = if bytes.get(index + 1) == Some(&b'u') { 6 } else { 2 };
        if index + length > bytes.len() {
            return bytes.len() - high.unwrap_or(index);
        }
        let unit = string.get(index + 2..index + length).and_then(|hex| u16::from_str_radix(hex, 16).ok());
        high = (length == 6 && unit.is_some_and(|u| (0xd800..0xdc00).contains(&u)) && high.is_none()).then_some(index);
        index += length;
    }
    high.map_or(0, |at| bytes.len() - at)
}

/// The most function tools of one request.
pub const MAX_TOOLS: usize = 256;

const TOOL_SCHEMA_INVALID: &str = "The tool schema is invalid or exceeds its size, depth, reference, or work limit.";

/// tool_requests.validate_tools: the request's function tools, normalized, with their parameter schemas checked
/// against one shared WorkBudget.
pub fn validate_tools(value: &Value) -> Result<Vec<Value>, ApiError> {
    static VALIDATED: ExactCache<Vec<Value>> = ExactCache::new();
    match value {
        Value::List(items) if items.is_empty() => Ok(vec![]),
        Value::List(items) if items.len() <= MAX_TOOLS => VALIDATED
            .get_or_compute("", &[items], |tools| list_bytes(tools), || checked_tools(items))
            .map(Arc::unwrap_or_clone),
        _ => Err(ApiError::param(format!("tools must be a list of at most {MAX_TOOLS} functions."), "tools")),
    }
}

fn checked_tools(items: &[Value]) -> Result<Vec<Value>, ApiError> {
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
        if function.get("description").is_some_and(|d| !matches!(d, Value::Str(_) | Value::Null)) {
            return Err(ApiError::param("A tool description must be text.", "tools"));
        }
        if function.get("strict").is_some_and(|d| !matches!(d, Value::Bool(_) | Value::Null)) {
            return Err(ApiError::param("A tool strict flag must be true or false.", "tools"));
        }
        let default_params;
        let parameters = match function.get("parameters").filter(|p| !p.is_null()) {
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
        // A null strict flag has the same prompt and grammar as an omitted flag. The same applies to a description.
        if (k == "strict" || k == "description") && v.is_null() {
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
        fn history_closes_every_prefix_of_an_object(
            keys in prop::collection::btree_set("[a-z雪\"\\\\]{0,4}", 1..4), text in "[a-z雪🚀\"\\\\\n]{0,8}",
            n in prop_oneof![any::<f64>().prop_filter("finite", |n| n.is_finite()), (-20i32..20).prop_map(f64::from)],
            ascii in any::<bool>(), compact in any::<bool>(),
        ) {
            let leaf = |i: usize| match i % 4 {
                0 => Value::str(&text),
                1 => Value::Float(n),
                2 => Value::List(vec![Value::Bool(true), Value::Null, Value::Dict(dict! {"k" => text.as_str(), "z" => false})]),
                _ => Value::Dict(dict! {"deep" => vec![Value::str(&text), Value::List(vec![])]}),
            };
            let object = Value::Dict(keys.iter().enumerate().map(|(i, key)| (key.clone(), leaf(i + text.len()))).collect());
            let mut full = if compact { pyjson::dumps_compact(&object).unwrap() } else { dumps(&object) };
            if ascii {
                full = pyjson::dumps_with(&object, &pyjson::DumpOptions::python(true)).unwrap();
            }
            let mut previous = 0;
            for (cut, _) in full.char_indices().skip(1) {
                let spaced = history_arguments(&Value::Str(format!(" \n{}", &full[..cut])), "messages");
                prop_assert_eq!(spaced.map(|v| dumps(&v)).ok(), history_arguments(&Value::str(&full[..cut]), "messages").map(|v| dumps(&v)).ok());
                let closed = history_arguments(&Value::str(&full[..cut]), "messages")
                    .map_err(|e| TestCaseError::fail(format!("{} {:?}", e.message, &full[..cut])))?;
                // The names keep their order. Only the last one can go again: "0" has a value, and "0." has none.
                let names: Vec<_> = closed.as_dict().unwrap().keys().cloned().collect();
                prop_assert!(object.as_dict().unwrap().keys().zip(&names).all(|(a, b)| a == b));
                prop_assert!(names.len() + 1 >= previous);
                previous = previous.max(names.len());
            }
            prop_assert_eq!(dumps(&history_arguments(&Value::str(&full), "messages").unwrap()), dumps(&object));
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
            for bad in [format!(r#"{{{key}:"x\uZZ"#), format!("{{{key}:1oops-"), format!(r#"{{{key}:1,{key} "x"#),
                format!("{{{key}:tru3"), format!("{{{key}:01"), format!("{{{key}:-e"), format!("{{{key}:1,,"),
                format!("{{{key}:[1 2"), format!("{{{key}:[,"), format!("{{,{key}"), format!("{{{key}:1,}}"),
                format!("{{{key}:{{1"), format!("{{{key}::1"), format!("{{{key}:.5"), format!("{{{key}:1.e")] {
                let error = history_arguments(&Value::str(&bad), "messages").map(|v| dumps(&v));
                prop_assert_eq!(error.map_err(|e| e.status), Err(400), "{}", bad);
            }
            for bad in [format!("{{{key}:1,{key}:2"), format!("{{{key}:1,{key}:"), format!(r#"{{{key}:"\x"#),
                format!("{{{key}:NaN"), format!("{{{key}:1]"), format!("{{{key}:1}}}}"), format!("{{{key} 1")] {
                let error = history_arguments(&Value::str(bad), "messages").unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some("messages")));
            }
        }

        #[test]
        fn a_repeated_tool_list_gives_the_result_of_the_checks(
            lists in prop::collection::vec(prop::collection::vec((0usize..3, 0usize..3, prop::option::of(any::<bool>())), 0..4), 1..12),
        ) {
            const PARAMETERS: [&str; 3] = ["null", r#"{"properties": {"a": {"type": "string"}}}"#, r#"{"type": "array"}"#];
            for list in lists {
                let tool = |(name, parameters, strict): &(usize, usize, Option<bool>)| Value::Dict(dict! {
                    "type" => "function",
                    "function" => dict! {
                        "name" => format!("f{name}"), "parameters" => v(PARAMETERS[*parameters]), "strict" => *strict,
                    },
                });
                let items: Vec<Value> = list.iter().map(tool).collect();
                let expected = format!("{:?}", checked_tools(&items));
                for _ in 0..3 {
                    prop_assert_eq!(format!("{:?}", validate_tools(&Value::List(items.clone()))), expected.as_str());
                }
            }
        }

        #[test]
        fn tools_require_unique_names_and_at_most_256_entries(
            count in prop_oneof![8 => 0usize..8, 1 => 255usize..=257],
            duplicate in any::<bool>(),
        ) {
            let tools = (0..count).map(|i| {
                let n = if duplicate && i + 1 == count { 0 } else { i };
                Value::Dict(dict! { "type" => "function", "function" => dict! { "name" => format!("f{n}") } })
            }).collect();
            let input = Value::List(tools);
            if count > 256 || duplicate && count > 1 {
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
            size in select(&[0usize, 1, 64, 65, 127, 128, 129]),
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
            let valid = (1..=128).contains(&size) && first != 'é'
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
                "Function names must use 1 to 128 letters, digits, underscores, periods, or hyphens.",
            ),
            (v(r#"{"type": "function"}"#), "tools must be a list of at most 256 functions."),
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
            (0..257).map(|i| v(&format!(r#"{{"type": "function", "function": {{"name": "f{i}"}}}}"#))).collect(),
        );
        assert_eq!(tools_error(&many), "tools must be a list of at most 256 functions.");
    }

    /// test_tool_schema_budget.py test_limits_rejected_before_submit and test_input_budget_is_shared_across_functions.
    #[test]
    fn schema_limits_are_named_and_shared_across_functions() {
        let bytes = v(&format!(r#"{{"type": "object", "description": "{}"}}"#, "x".repeat(524289)));
        assert!(tools_error(&one(&bytes)).contains("MAX_SCHEMA_BYTES = 524288"));
        let names: Vec<String> = (0..=schema::MAX_SCHEMA_NODES / 2).map(|i| format!(r#""p{i}": true"#)).collect();
        let wide = v(&format!(r#"{{"type": "object", "properties": {{{}}}}}"#, names.join(",")));
        assert!(tools_error(&one(&wide)).contains("MAX_SCHEMA_NODES = 65536"));
        // Beside the limit a loose tool is served, and a strict tool still has the grammar limit.
        let names: Vec<String> = (0..30_000).map(|i| format!(r#""p{i}": true"#)).collect();
        let large = v(&format!(r#"{{"type": "object", "properties": {{{}}}}}"#, names.join(",")));
        assert_eq!(validate_tools(&one(&large)).expect("a loose tool").len(), 1);
        let error = crate::structured::testing::tool_request(&large).unwrap_err();
        assert!(error.message.contains("MAX_GRAMMAR_SCHEMA_NODES = 4096"), "{}", error.message);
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
        assert!(validate_tools(&shared(16)).is_ok());
        assert!(tools_error(&shared(17)).contains("MAX_SCHEMA_NODES"));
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
        assert_eq!(ok(r#"{"a":"#), "{}");
        assert_eq!(dumps(&history_arguments(&Value::Null, "messages").unwrap()), "{}");
        assert_eq!(bad(&Value::str(r#"{"a":1,"a":"#)), "Tool arguments must contain valid JSON without duplicate fields.");
        assert_eq!(bad(&Value::Int(1)), "Tool arguments must be a JSON object.");
        assert_eq!(bad(&Value::str(r#"{"a":"\ud800"}"#)), "Text must contain valid Unicode.");
        let deep = format!(r#"{{"a":{}{}}}"#, "[".repeat(1000), "]".repeat(1000));
        assert_eq!(bad(&Value::str(&deep)), "JSON nesting must not exceed 64 levels.");
    }
}
