//! server/tool_requests.py: normalize the OpenAI tool fields and history before the template sees them.
use crate::api::text_content;
use crate::dict;
use crate::error::ApiError;
use crate::validation::checked_json;
use crucible_chat::exact_cache::ProcessTextState;
use crucible_chat::pyjson::LoadBudget;
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::collections::HashSet;

/// The longest function name. crucible_chat::tools::output::pass_name has the same rule for the model's calls.
pub const MAX_FUNCTION_NAME_BYTES: usize = 128;
pub(crate) const FUNCTION_NAME_RULE: &str = "1 to 128 letters, digits, underscores, periods, or hyphens";

fn name_ok(s: &str) -> bool {
    (1..=MAX_FUNCTION_NAME_BYTES).contains(&s.len())
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

pub fn function_name(value: Option<&Value>, field: &str) -> Result<String, ApiError> {
    match value {
        Some(Value::Str(s)) if name_ok(s) => Ok(s.clone()),
        _ => Err(ApiError::param(format!("Function names must use {FUNCTION_NAME_RULE}."), field)),
    }
}

/// validate_tools
pub fn validate_tools(value: &Value) -> Result<Vec<Value>, ApiError> {
    crate::validation::validate_tools(value)
}

/// validate_choice
pub fn validate_choice(value: &Value, tools: &[Value]) -> Result<Value, ApiError> {
    if let Value::Str(s) = value {
        if ["auto", "none", "required"].contains(&s.as_str()) {
            if s == "required" && tools.is_empty() {
                return Err(ApiError::param("tool_choice required needs at least one tool.", "tool_choice"));
            }
            return Ok(value.clone());
        }
    }
    if let Value::Dict(d) = value {
        let keys_ok = d.len() == 2 && d.contains_key("type") && d.contains_key("function");
        if keys_ok && d.get("type").and_then(Value::as_str) == Some("function") {
            if let Some(Value::Dict(f)) = d.get("function") {
                if f.len() == 1 && f.contains_key("name") {
                    let name = function_name(f.get("name"), "tool_choice")?;
                    let advertised = tools.iter().any(|t| {
                        t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str) == Some(name.as_str())
                    });
                    if advertised {
                        return Ok(Value::Dict(
                            dict! {"type" => "function", "function" => Value::Dict(dict! {"name" => name})},
                        ));
                    }
                }
            }
        }
    }
    Err(ApiError::param("tool_choice must be auto, none, required, or one advertised function.", "tool_choice"))
}

fn history_calls(value: &Value, budget: &mut LoadBudget) -> Result<Vec<Value>, ApiError> {
    checked_history_calls(value, budget).map_err(|e| {
        if e.code.as_deref() == Some("json_node_limit") {
            e
        } else {
            e.with_code("invalid_tool_call_history")
        }
    })
}

fn checked_history_calls(value: &Value, budget: &mut LoadBudget) -> Result<Vec<Value>, ApiError> {
    let Value::List(calls) = value else {
        return Err(ApiError::param("Assistant tool_calls must be a list of at most 128 calls.", "messages"));
    };
    if calls.len() > 128 {
        return Err(ApiError::param("Assistant tool_calls must be a list of at most 128 calls.", "messages"));
    }
    let mut result = vec![];
    for call in calls {
        let ok = match call {
            Value::Dict(d) => {
                // Open WebUI keeps the index of the stream delta in its history.
                let index = usize::from(matches!(d.get("index"), Some(Value::Int(_) | Value::Null)));
                d.len() == 3 + index
                    && d.contains_key("id")
                    && d.contains_key("type")
                    && d.contains_key("function")
                    && d.get("type").and_then(Value::as_str) == Some("function")
                    && matches!(d.get("id"), Some(Value::Str(s)) if (1..=256).contains(&s.chars().count()))
            }
            _ => false,
        };
        if !ok {
            return Err(ApiError::param(
                "Each assistant tool call needs id, type function, and a function object.",
                "messages",
            ));
        }
        let function = call.get("function").unwrap();
        let fok = matches!(function, Value::Dict(f) if f.contains_key("name") && f.contains_key("arguments")
            && f.iter().all(|(key, value)| matches!(key.as_str(), "name" | "arguments") || value.is_null()));
        if !fok {
            return Err(ApiError::param("Each tool call function needs name and arguments.", "messages"));
        }
        let id = crate::validation::json_value(call.get("id").unwrap(), "messages")?;
        let name = function_name(function.get("name"), "messages")?;
        let arguments =
            crate::validation::history_arguments_with_budget(function.get("arguments").unwrap(), "messages", budget)?;
        result.push(Value::Dict(dict! {"id" => id, "type" => "function",
        "function" => Value::Dict(dict! {"name" => name, "arguments" => arguments})}));
    }
    Ok(result)
}

const ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

fn message_content(
    content: Option<&Value>,
    role: &str,
    vision: Option<&Value>,
    images: &mut Vec<crate::vision::VisionImage>,
    png_text_budget: &mut usize,
) -> Result<Value, ApiError> {
    let Some(Value::List(parts)) = content else {
        return Ok(Value::Str(text_content(content)?));
    };
    // The first fault of a part comes before the other checks.
    let mut urls = Vec::new();
    for (at, part) in parts.iter().enumerate() {
        if let Some(url) = crate::vision_input::image_url_of(part)? {
            urls.push((at, url));
        }
    }
    if urls.is_empty() {
        return Ok(Value::Str(text_content(content)?));
    }
    let Some(vision) = vision else {
        return Err(ApiError::param(
            "This server runs without image input. Start it with --vision to send images.",
            "messages",
        ));
    };
    if role != "user" && role != "tool" {
        return Err(ApiError::param("Images are supported in user and tool messages only.", "messages"));
    }
    let mut out = vec![];
    let mut urls = urls.into_iter().peekable();
    for (at, part) in parts.iter().enumerate() {
        match urls.next_if(|(image, _)| *image == at) {
            None => out.push(Value::Dict(
                dict! {"type" => "text", "text" => text_content(Some(&Value::List(vec![part.clone()])))?},
            )),
            Some((_, url)) => {
                images.push(crate::vision_input::decode_url_with_png_budget(&url, vision, images, png_text_budget)?);
                out.push(Value::Dict(dict! {"type" => "image"}));
            }
        }
    }
    Ok(Value::List(out))
}

/// A tool result can hold the text parts of the Responses API, as Open WebUI keeps its results in that form.
fn tool_text_parts(content: Option<&Value>) -> Option<Value> {
    let parts = content?.as_list()?;
    let kind = |part: &Value| matches!(part.get("type").and_then(Value::as_str), Some("input_text" | "output_text"));
    if !parts.iter().any(kind) {
        return None;
    }
    let text = |part: &Value| match part {
        Value::Dict(fields) if kind(part) => {
            let mut fields = fields.clone();
            fields.insert("type".into(), Value::str("text"));
            Value::Dict(fields)
        }
        _ => part.clone(),
    };
    Some(Value::List(parts.iter().map(text).collect()))
}

/// The fields that a role accepts, in the order of an error message (sorted).
fn allowed_fields(role: Option<&str>) -> &'static [&'static str] {
    match role {
        Some("assistant") => &["content", "reasoning", "reasoning_content", "role", "tool_calls"],
        Some("tool") => &["content", "name", "reasoning", "reasoning_content", "role", "tool_call_id"],
        _ => &["content", "reasoning", "reasoning_content", "role"],
    }
}

/// tool_requests.normalize_message
pub fn normalize_message(
    item: &Value,
    index: usize,
    vision: Option<&Value>,
    images: &mut Vec<crate::vision::VisionImage>,
) -> Result<Value, ApiError> {
    let mut arg_budget = LoadBudget::new(crate::api::REQUEST_JSON_LIMITS);
    let mut png_text_budget = crate::vision::MAX_REQUEST_PNG_TEXT_BYTES;
    normalize_message_with_budget(item, index, vision, images, &mut arg_budget, &mut png_text_budget)
}

fn normalize_message_with_budget(
    item: &Value,
    index: usize,
    vision: Option<&Value>,
    images: &mut Vec<crate::vision::VisionImage>,
    arg_budget: &mut LoadBudget,
    png_text_budget: &mut usize,
) -> Result<Value, ApiError> {
    let place = || format!("messages[{index}]");
    let Value::Dict(item) = item else {
        return Err(ApiError::param(format!("{} must be an object.", place()), "messages"));
    };
    let role_value = item.get("role");
    let role = role_value.and_then(Value::as_str);
    let allowed = allowed_fields(role);
    // Client libraries write each field of their message type: null, or an empty list of annotations or tool_calls.
    let empty = |key: &str, value: &Value| {
        value.is_null()
            || (matches!(key, "annotations" | "tool_calls") && value.as_list().is_some_and(|list| list.is_empty()))
    };
    let mut extra: Vec<&String> =
        item.iter().filter(|(k, v)| !allowed.contains(&k.as_str()) && !empty(k, v)).map(|(k, _)| k).collect();
    if !extra.is_empty() {
        extra.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
        let mut names: Vec<String> = extra.iter().take(8).map(|n| n.chars().take(64).collect()).collect();
        let mut joined = names.join(", ");
        if extra.len() > 8 {
            joined.push_str(", ...");
        }
        names.clear();
        let label = match role {
            Some(r) if ROLES.contains(&r) => format!(" ({r})"),
            _ => String::new(),
        };
        return Err(ApiError::param(
            format!("{}{label} has unsupported fields: {joined}. This role accepts: {}.", place(), allowed.join(", ")),
            "messages",
        ));
    }
    // The templates render a system message at its place. They have no developer role.
    let role = if role == Some("developer") { Some("system") } else { role };
    let Some(role) = role.filter(|r| ROLES.contains(r)) else {
        return Err(ApiError::param(
            format!("{}: use system first, then user, assistant, or tool messages.", place()),
            "messages",
        ));
    };
    let thought = |key: &str| match item.get(key) {
        None | Some(Value::Null) => Ok(""),
        Some(Value::Str(s)) => Ok(s.as_str()),
        Some(_) => Err(ApiError::param(format!("{} {key} must be a string.", place()), "messages")),
    };
    let reasoning = match (thought("reasoning_content")?, thought("reasoning")?) {
        ("", only) | (only, "") => only,
        (first, second) if first == second => first,
        _ => return Err(ApiError::param(
            format!("{} has reasoning and reasoning_content with different text. Send one of them, or the same text in both.", place()),
            "messages",
        )),
    };
    let calls = match item.get("tool_calls") {
        None | Some(Value::Null) => None,
        Some(v) => Some(history_calls(v, arg_budget)?),
    };
    let empty = match item.get("content") {
        None | Some(Value::Null) => role == "assistant" || role == "tool",
        Some(Value::List(parts)) => role == "tool" && parts.is_empty(),
        _ => false,
    };
    let content = if empty {
        Value::str("")
    } else {
        let parts = if role == "tool" { tool_text_parts(item.get("content")) } else { None };
        message_content(parts.as_ref().or(item.get("content")), role, vision, images, png_text_budget)?
    };
    let mut result = dict! {"role" => role, "content" => checked_json(content, "messages")?,
    "reasoning_content" => checked_json(Value::str(reasoning), "messages")?};
    if let Some(c) = calls.filter(|c| !c.is_empty()) {
        result.insert("tool_calls".into(), Value::List(c));
    }
    if role == "tool" {
        match item.get("tool_call_id") {
            Some(Value::Str(s)) if !s.is_empty() => {
                result.insert("tool_call_id".into(), checked_json(Value::str(s), "messages")?);
            }
            _ => return Err(ApiError::param(format!("{} (tool) needs a tool_call_id.", place()), "messages")),
        }
        if let Some(name) = item.get("name").filter(|name| !name.is_null()) {
            result.insert("name".into(), Value::Str(function_name(Some(name), "messages")?));
        }
    }
    Ok(Value::Dict(result))
}

/// The calls of one assistant message that have no result yet: the ID and the function name, in the order of the calls
/// until the first result.
type Pending<'a> = IndexMap<&'a str, &'a str, ProcessTextState>;

/// Qwen4 and GLM render parallel replies in call order. Visit intact replies in that order before
/// message_content splits the images from their captions. Keep original indices for validation errors.
/// Only reorder a complete group: the validated call IDs are unique, so a match for every ID is a permutation.
fn tool_image_order(items: &[Value], start: usize, pending: &Pending) -> Option<Vec<usize>> {
    let results = items.get(start..start + pending.len())?;
    if !results.iter().any(|r| {
        r.get("content")
            .and_then(Value::as_list)
            .is_some_and(|parts| parts.iter().any(|p| p.get("image_url").is_some() || p.get("image").is_some()))
    }) {
        return None;
    }
    pending
        .iter()
        .rev()
        .map(|(id, _)| {
            results
                .iter()
                .position(|r| {
                    r.get("role").and_then(Value::as_str) == Some("tool")
                        && r.get("tool_call_id").and_then(Value::as_str) == Some(*id)
                })
                .map(|i| start + i)
        })
        .collect()
}

/// chat_messages
pub fn chat_messages(
    value: Option<&Value>,
    vision: Option<&Value>,
    images: &mut Vec<crate::vision::VisionImage>,
) -> Result<Vec<Value>, ApiError> {
    let Some(Value::List(items)) = value else {
        return Err(ApiError::param("messages must be a nonempty list.", "messages"));
    };
    if items.is_empty() {
        return Err(ApiError::param("messages must be a nonempty list.", "messages"));
    }
    let mut messages = vec![];
    let mut pending = Pending::default();
    let mut seen: HashSet<&str, ProcessTextState> = HashSet::default();
    let order_images =
        vision.is_some_and(|v| crate::vision::VisionSettings::from_value(v).is_ok_and(|s| s.reorder_tool_results));
    let mut arg_budget = LoadBudget::new(crate::api::REQUEST_JSON_LIMITS);
    let mut png_text_budget = crate::vision::MAX_REQUEST_PNG_TEXT_BYTES;
    let mut replies = Vec::new();
    for pos in 0..items.len() {
        let index = replies.pop().unwrap_or(pos);
        let message =
            normalize_message_with_budget(&items[index], index, vision, images, &mut arg_budget, &mut png_text_budget)?;
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            let expected = message.get("tool_call_id").and_then(Value::as_str).and_then(|id| pending.swap_remove(id));
            let name = message.get("name").and_then(Value::as_str);
            if !expected.is_some_and(|expected| name.is_none_or(|name| name == expected)) {
                return Err(ApiError::param("A tool result must match one pending assistant tool call.", "messages"));
            }
        } else if !pending.is_empty() {
            return Err(ApiError::param(
                "Return all pending tool results before the next conversation message.",
                "messages",
            ));
        }
        // The checks above keep each ID and name as the client sent it, and accept an empty list for each role.
        let calls = items[index].get("tool_calls").and_then(Value::as_list).filter(|calls| !calls.is_empty());
        if let Some(calls) = calls {
            for call in calls {
                let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                if !seen.insert(id) {
                    return Err(ApiError::param("Tool call IDs must be unique in the conversation.", "messages"));
                }
                let name = call.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
                pending.insert(id, name);
            }
            if order_images && pending.len() > 1 {
                replies = tool_image_order(items, pos + 1, &pending).unwrap_or_default();
            }
        }
        messages.push(message);
    }
    if !pending.is_empty() {
        return Err(ApiError::param("The conversation has tool calls without tool results.", "messages"));
    }
    if !messages.iter().any(|m| m.get("role").and_then(Value::as_str) == Some("user")) {
        return Err(ApiError::param("messages must contain a user query.", "messages"));
    }
    Ok(messages)
}

pub fn _unused(_: Dict) {}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn named(name: &str) -> Value {
        Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => name}})
    }

    proptest! {
        #[test]
        fn choices_must_name_an_advertised_function(name in "[a-z_-]{1,20}", advertised in any::<bool>()) {
            let tools = if advertised { validate_tools(&Value::List(vec![named(&name)])).unwrap() } else { vec![] };
            for (choice, ok) in [
                (named(&name), advertised),
                (named("other1"), false),
                (Value::str("required"), advertised),
                (Value::str("auto"), true),
                (Value::str("none"), true),
            ] {
                match validate_choice(&choice, &tools) {
                    Ok(v) => {
                        prop_assert!(ok);
                        prop_assert!(crucible_chat::value::py_eq(&v, &choice));
                    }
                    Err(e) => {
                        prop_assert!(!ok);
                        prop_assert_eq!((e.status, e.param.as_deref()), (400, Some("tool_choice")));
                    }
                }
            }
        }

        #[test]
        fn each_pending_call_needs_one_result(n in 1usize..7, reverse in any::<bool>(), bad in 0u8..4) {
            let calls = (0..n)
                .map(|k| {
                    Value::Dict(dict! {"id" => k.to_string(), "type" => "function",
                    "function" => dict! {"name" => "get", "arguments" => "{}"}})
                })
                .collect::<Vec<_>>();
            let mut items = vec![
                Value::Dict(dict! {"role" => "user", "content" => "query"}),
                Value::Dict(dict! {"role" => "assistant", "tool_calls" => calls}),
            ];
            let result = |id: usize, name: &str| {
                Value::Dict(
                    dict! {"role" => "tool", "tool_call_id" => id.to_string(), "name" => name, "content" => "水"},
                )
            };
            items.extend((0..n).map(|k| result(if reverse { n - 1 - k } else { k }, "get")));
            let normalize = |items| chat_messages(Some(&Value::List(items)), None, &mut vec![]);
            let valid = normalize(items.clone()).unwrap();
            let again = normalize(valid.clone()).unwrap();
            prop_assert!(crucible_chat::value::py_eq(&Value::List(valid), &Value::List(again)));
            match bad {
                0 => {
                    items.pop();
                }
                1 => items.push(result(0, "get")),
                2 => items[2] = result(n, "get"),
                _ => items[2] = result(if reverse { n - 1 } else { 0 }, "put"),
            }
            let e = normalize(items).unwrap_err();
            prop_assert_eq!((e.status, e.param.as_deref()), (400, Some("messages")));
        }
    }

    /// The rules of the calls and their results, with a search of a list for each ID.
    fn expected_error(messages: &[Value]) -> Option<&'static str> {
        let text = |value: &Value, key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
        let (mut pending, mut seen): (Vec<(String, String)>, Vec<String>) = (vec![], vec![]);
        for message in messages {
            if text(message, "role").as_deref() == Some("tool") {
                let id = text(message, "tool_call_id").unwrap();
                let at = pending.iter().position(|(call, _)| *call == id);
                match at.filter(|&at| text(message, "name").is_none_or(|name| name == pending[at].1)) {
                    Some(at) => drop(pending.remove(at)),
                    None => return Some("A tool result must match one pending assistant tool call."),
                }
            } else if !pending.is_empty() {
                return Some("Return all pending tool results before the next conversation message.");
            }
            for call in message.get("tool_calls").and_then(Value::as_list).unwrap_or_default() {
                let id = text(call, "id").unwrap();
                if seen.contains(&id) {
                    return Some("Tool call IDs must be unique in the conversation.");
                }
                seen.push(id.clone());
                pending.push((id, text(call.get("function").unwrap(), "name").unwrap()));
            }
        }
        (!pending.is_empty()).then_some("The conversation has tool calls without tool results.")
    }

    proptest! {
        #[test]
        fn random_histories_follow_the_rules_of_pending_calls(
            groups in prop::collection::vec((1usize..5, any::<bool>()), 1..5),
            // A fault: the place of a message, and what happens to it.
            faults in prop::collection::vec((any::<prop::sample::Index>(), 0u8..5), 0..2),
            named in any::<bool>(),
        ) {
            let result = |id: &str, name: &str| {
                let mut message = dict! {"role" => "tool", "tool_call_id" => id, "content" => id};
                if named {
                    message.insert("name".into(), Value::str(name));
                }
                Value::Dict(message)
            };
            let mut messages = vec![Value::Dict(dict! {"role" => "user", "content" => "go"})];
            for (turn, (calls, reverse)) in groups.iter().enumerate() {
                let ids: Vec<String> = (0..*calls).map(|k| format!("{turn}-{k}")).collect();
                let call = |id: &String| Value::Dict(dict! {
                    "id" => id, "type" => "function", "function" => dict! {"name" => "get", "arguments" => "{}"}});
                messages.push(Value::Dict(dict! {
                    "role" => "assistant", "content" => "", "tool_calls" => ids.iter().map(call).collect::<Vec<_>>()}));
                let results = ids.iter().map(|id| result(id, "get"));
                if *reverse { messages.extend(results.rev()) } else { messages.extend(results) }
            }
            for (at, fault) in &faults {
                let at = 1 + at.index(messages.len() - 1);
                match fault {
                    0 => drop(messages.remove(at)),
                    1 => messages.insert(at, messages[at].clone()),
                    2 => messages.insert(at, messages[0].clone()),
                    3 => messages[at] = result("0-0", "put"),
                    _ => messages[at] = result("none", "get"),
                }
            }
            let got = chat_messages(Some(&Value::List(messages.clone())), None, &mut vec![]);
            prop_assert_eq!(got.as_ref().err().map(|e| e.message.as_str()), expected_error(&messages));
            if let Ok(got) = got {
                let content = |list: &[Value]| list.iter().map(|m| m.get("content").cloned()).collect::<Vec<_>>();
                prop_assert_eq!(format!("{:?}", content(&got)), format!("{:?}", content(&messages)));
            }
        }
    }

    #[test]
    fn images_of_parallel_results_come_in_the_order_of_the_calls() {
        use base64::Engine;
        let image = |gray: u8| {
            // A BMP with one pixel of 24 bits.
            let mut bmp = b"BM".to_vec();
            for field in [58u32, 0, 54, 40, 1, 1, 1 | 24 << 16, 0, 4, 0, 0, 0, 0] {
                bmp.extend(field.to_le_bytes());
            }
            bmp.extend([gray, gray, gray, 0]);
            let url = format!("data:image/bmp;base64,{}", base64::engine::general_purpose::STANDARD.encode(bmp));
            Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}})
        };
        let call = |id: &str| Value::Dict(dict! {
            "id" => id, "type" => "function", "function" => dict! {"name" => "look", "arguments" => "{}"}});
        // Each role can send an empty list of calls. It must not start a new order in the middle of the results.
        let result = |id: &str, gray: u8| Value::Dict(dict! {
            "role" => "tool", "tool_call_id" => id, "content" => vec![image(gray)], "tool_calls" => Vec::<Value>::new()});
        let messages = Value::List(vec![
            Value::Dict(dict! {"role" => "user", "content" => "look"}),
            Value::Dict(dict! {"role" => "assistant", "tool_calls" => vec![call("a"), call("b"), call("c"), call("d")]}),
            result("d", 40), result("b", 20), result("a", 10), result("c", 30),
        ]);
        let vision = crate::vision::VisionSettings { reorder_tool_results: true, ..Default::default() }.to_value();
        let mut images = vec![];
        chat_messages(Some(&messages), Some(&vision), &mut images).unwrap();
        assert_eq!(images.iter().map(|image| image.rgb[0]).collect::<Vec<_>>(), [10, 20, 30, 40]);
    }

    #[test]
    fn assistant_null_content_without_calls_and_empty_tool_calls_are_accepted() {
        let msgs = Value::List(vec![
            Value::Dict(dict! {"role" => "user", "content" => "hi", "tool_calls" => Vec::<Value>::new()}),
            Value::Dict(dict! {"role" => "assistant", "content" => Value::Null, "reasoning_content" => "thinking"}),
            Value::Dict(dict! {"role" => "user", "content" => "next"}),
            Value::Dict(dict! {"role" => "assistant", "content" => Value::Null, "tool_calls" => Vec::<Value>::new()}),
            Value::Dict(dict! {"role" => "user", "content" => "final"}),
        ]);
        let normalized = chat_messages(Some(&msgs), None, &mut vec![]).expect("valid OpenAI history");
        assert_eq!(normalized[1].get("content").and_then(Value::as_str), Some(""));
        assert_eq!(normalized[1].get("reasoning_content").and_then(Value::as_str), Some("thinking"));
        assert_eq!(normalized[3].get("content").and_then(Value::as_str), Some(""));
        assert!(normalized[0].get("tool_calls").is_none());
        assert!(normalized[3].get("tool_calls").is_none());

        // Malformed guards stay active: user content: null and non-empty user tool_calls still fail.
        let bad_user = Value::List(vec![Value::Dict(dict! {"role" => "user", "content" => Value::Null})]);
        assert!(chat_messages(Some(&bad_user), None, &mut vec![]).is_err());
        let bad_calls = Value::List(vec![Value::Dict(dict! {
            "role" => "user",
            "content" => "hi",
            "tool_calls" => vec![Value::Dict(dict! {
                "id" => "c1", "type" => "function", "function" => dict! {"name" => "f", "arguments" => "{}"}
            })]
        })]);
        assert!(chat_messages(Some(&bad_calls), None, &mut vec![]).is_err());
    }

    #[test]
    fn system_and_developer_messages_stand_anywhere_except_before_a_pending_result() {
        let message = |role: &str| Value::Dict(dict! {"role" => role, "content" => role});
        let roles = ["system", "developer", "user", "developer", "system", "user"];
        let list = Value::List(roles.iter().map(|role| message(role)).collect());
        let normalized = chat_messages(Some(&list), None, &mut vec![]).expect("a valid history");
        let read = |key: &str| -> Vec<&str> { normalized.iter().map(|m| m.get(key).unwrap().as_str().unwrap()).collect() };
        assert_eq!(read("role"), ["system", "system", "user", "system", "system", "user"]);
        assert_eq!(read("content"), roles);

        // A conversation still needs a user message, and a call still needs its result first.
        let alone = Value::List(vec![message("system"), message("developer")]);
        assert_eq!(chat_messages(Some(&alone), None, &mut vec![]).unwrap_err().status, 400);
        let call = Value::Dict(dict! {"role" => "assistant", "content" => Value::Null, "tool_calls" => vec![Value::Dict(dict! {
            "id" => "c1", "type" => "function", "function" => dict! {"name" => "f", "arguments" => "{}"}})]});
        let result = Value::Dict(dict! {"role" => "tool", "tool_call_id" => "c1", "content" => "ok"});
        let early = Value::List(vec![message("user"), call.clone(), message("system"), result.clone()]);
        assert_eq!(chat_messages(Some(&early), None, &mut vec![]).unwrap_err().status, 400);
        let after = Value::List(vec![message("user"), call, result, message("system")]);
        assert_eq!(chat_messages(Some(&after), None, &mut vec![]).expect("a valid history").len(), 4);

        let unknown = Value::List(vec![message("critic")]);
        let error = chat_messages(Some(&unknown), None, &mut vec![]).unwrap_err();
        assert_eq!(error.message, "messages[0]: use system first, then user, assistant, or tool messages.");
    }

    #[test]
    fn m2_large_tool_call_history_validates_and_rejects_tail_duplicate() {
        // 100 assistant turns x 128 calls = 12,800 unique tool calls + 12,800 tool results.
        let turns = 100usize;
        let per_turn = 128usize;
        let mut items = Vec::with_capacity(1 + turns * (1 + per_turn) + 2);
        items.push(Value::Dict(dict! {"role" => "user", "content" => "run batch"}));
        let mut seq = 0usize;
        for _ in 0..turns {
            let mut calls = Vec::with_capacity(per_turn);
            let mut ids = Vec::with_capacity(per_turn);
            for _ in 0..per_turn {
                let id = format!("call_{seq}");
                seq += 1;
                calls.push(Value::Dict(dict! {
                    "id" => id.as_str(),
                    "type" => "function",
                    "function" => dict! {"name" => "ping", "arguments" => "{}"}
                }));
                ids.push(id);
            }
            items.push(Value::Dict(dict! {"role" => "assistant", "content" => "", "tool_calls" => calls}));
            for id in ids {
                items.push(Value::Dict(dict! {
                    "role" => "tool",
                    "tool_call_id" => id.as_str(),
                    "name" => "ping",
                    "content" => "ok"
                }));
            }
        }
        let valid = chat_messages(Some(&Value::List(items.clone())), None, &mut vec![]).expect("12,800 unique calls");
        assert_eq!(valid.len(), items.len());

        // Appending a duplicate of the very first call ID at the tail must be rejected with HTTP 400.
        items.push(Value::Dict(dict! {
            "role" => "assistant",
            "content" => "",
            "tool_calls" => vec![Value::Dict(dict! {
                "id" => "call_0",
                "type" => "function",
                "function" => dict! {"name" => "ping", "arguments" => "{}"}
            })]
        }));
        items.push(Value::Dict(dict! {
            "role" => "tool",
            "tool_call_id" => "call_0",
            "name" => "ping",
            "content" => "dup"
        }));
        let err = chat_messages(Some(&Value::List(items)), None, &mut vec![]).unwrap_err();
        assert_eq!(err.status, 400);
        assert_eq!(err.message, "Tool call IDs must be unique in the conversation.");
    }

    #[test]
    fn sec05_shared_request_png_metadata_cap_bounds_repeated_iccp_images() {
        use base64::Engine;
        use flate2::{write::ZlibEncoder, Compression};
        use std::io::Write;

        let crc32 = |data: &[u8]| -> u32 {
            let mut crc = 0xffff_ffffu32;
            for &b in data {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
                }
            }
            !crc
        };
        let chunk = |id: &[u8; 4], data: &[u8]| -> Vec<u8> {
            let mut crc_in = Vec::with_capacity(4 + data.len());
            crc_in.extend_from_slice(id);
            crc_in.extend_from_slice(data);
            let mut out = (data.len() as u32).to_be_bytes().to_vec();
            out.extend_from_slice(&crc_in);
            out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
            out
        };
        let compress = |data: &[u8]| -> Vec<u8> {
            let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
            enc.write_all(data).unwrap();
            enc.finish().unwrap()
        };
        let make_png_url = |pre_chunks: usize, post_chunks: usize| -> String {
            // Each iCCP chunk charges "profile" (7 bytes) + (1 MiB - 7) = exactly 1 MiB.
            let profile = compress(&vec![0u8; (1 << 20) - 7]);
            let iccp = chunk(b"iCCP", &[&b"profile\0\0"[..], &profile].concat());
            let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
            let png = [
                &b"\x89PNG\r\n\x1a\n"[..],
                &chunk(b"IHDR", &ihdr),
                &iccp.repeat(pre_chunks),
                &chunk(b"IDAT", &compress(&[0, 73])),
                &iccp.repeat(post_chunks),
                &chunk(b"IEND", b""),
            ]
            .concat();
            format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(png))
        };

        let vision = crate::vision::VisionSettings::default().to_value();
        let run = |url: &str, copies: usize| {
            let parts: Vec<Value> = (0..copies)
                .map(|_| Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}}))
                .collect();
            let msgs = Value::List(vec![Value::Dict(dict! {"role" => "user", "content" => parts})]);
            let mut images = Vec::new();
            chat_messages(Some(&msgs), Some(&vision), &mut images).map(|_| images.len())
        };

        // 4 MiB pre-IDAT metadata per PNG: 4 copies (16 MiB) fit; 5 copies (20 MiB) and 256 copies fail.
        let url_pre4 = make_png_url(4, 0);
        assert_eq!(run(&url_pre4, 4).unwrap(), 4);
        let err5 = run(&url_pre4, 5).unwrap_err();
        assert_eq!((err5.status, err5.message.as_str()), (400, crate::vision::DECODE_ERROR));
        let err256 = run(&url_pre4, 256).unwrap_err();
        assert_eq!((err256.status, err256.message.as_str()), (400, crate::vision::DECODE_ERROR));

        // 2 MiB pre-IDAT + 2 MiB post-IDAT per PNG: 4 copies (16 MiB) fit; 5th copy fails.
        let url_split = make_png_url(2, 2);
        assert_eq!(run(&url_split, 4).unwrap(), 4);
        let err_split = run(&url_split, 5).unwrap_err();
        assert_eq!((err_split.status, err_split.message.as_str()), (400, crate::vision::DECODE_ERROR));
    }
}
