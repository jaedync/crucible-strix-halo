//! server/responses_api.py: POST /v1/responses (OpenAI Responses API) on the chat path, with no server-side state.
//!
//! The request maps to a chat request body, so validate_request, the prompt and the tokens are those of
//! /v1/chat/completions: instructions and leading system or developer items -> one system message, message items ->
//! chat messages, reasoning items -> the next assistant message's reasoning_content (or a reasoning-only assistant
//! turn), function_call items -> its tool_calls, function_call_output items -> tool messages. The reply maps back to
//! reasoning, message and function_call output items. Crucible keeps no conversation store, so previous_response_id,
//! conversation, store true and background are refused.
use crate::dict;
use crate::error::{ApiError, Res};
use crate::pyval::{dumps_ascii, uuid4_hex, wall_time};
use crate::request::Request;
use crate::tool_requests::{FUNCTION_NAME_RULE, MAX_FUNCTION_NAME_BYTES};
use crate::wire::{Adapter, OutView, Part, Sink, Wire};
use crucible_chat::value::py_eq;
use crucible_chat::{Dict, Value};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use tools::{prepare_tools, AllowedTools};

pub(crate) mod tools;

/// responses_api.PATH
pub const PATH: &str = "/v1/responses";
/// Maximum flattened function tools in one request (matches `validation::validate_tools`).
pub(crate) const MAX_TOOLS: usize = crate::validation::MAX_TOOLS;
/// responses_api.FORMAT_FIELD: text.format maps to the chat field response_format; its errors name this place.
pub const FORMAT_FIELD: &str = "text.format";
/// responses_api.RENDER_STRICT: on an engine with no structured output, the template renders a function tool's strict
/// flag, as chat does.
pub const RENDER_STRICT: bool = true;
/// structured.STRICT_DEFAULT: the strict of a json_schema answer with none.
const STRICT_DEFAULT: bool = true;
const FORMAT_TYPES: &str = "text, json_object, json_schema, or triggered_suffix";
const SCHEMA_KEYS: [&str; 4] = ["name", "schema", "description", "strict"];
/// responses_api.HINTS: hints with no effect on the reply (account, cache and routing hints of the hosted API).
const HINTS: [&str; 8] = [
    "metadata",
    "client_metadata",
    "user",
    "safety_identifier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "service_tier",
    "stream_options",
];
/// responses_api.FIELDS without the HINTS.
const FIELDS: [&str; 27] = [
    "model",
    "input",
    "instructions",
    "max_output_tokens",
    "temperature",
    "top_p",
    "stream",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "text",
    "store",
    "previous_response_id",
    "conversation",
    "background",
    "include",
    "truncation",
    "top_logprobs",
    "max_tool_calls",
    "prompt",
    "top_k",
    "min_p",
    "seed",
    "crucible_ablate",
    "crucible_loop",
    "crucible_loop_passes",
];
/// responses_api.STATE: fields that need server-side state; they must be absent or null.
const STATE: [&str; 3] = ["previous_response_id", "conversation", "prompt"];
/// responses_api.INCLUDE: Crucible returns no encrypted reasoning; asking for it changes nothing.
const INCLUDE: &str = "reasoning.encrypted_content";
const SYSTEM_ROLES: [&str; 2] = ["system", "developer"];
const TEXT_FIELDS: &str = "text supports format and verbosity low, medium, or high only.";

/// responses_api.fail
fn fail(message: impl Into<String>, param: &str) -> ApiError {
    ApiError::param(message, param)
}

/// body.get(key) is None: the key is missing or null.
fn absent(value: Option<&Value>) -> bool {
    matches!(value, None | Some(Value::Null))
}

/// A Python value or None (a missing key) as a Value.
fn or_null(value: Option<&Value>) -> Value {
    value.cloned().unwrap_or(Value::Null)
}

/// The keys of a dict, in insertion order.
fn keys_within(d: &Dict, allowed: &[&str]) -> bool {
    d.keys().all(|key| allowed.contains(&key.as_str()))
}

/// responses_api.check_fields
fn check_fields(body: &Dict) -> Result<(), ApiError> {
    let mut unknown: Vec<&String> = body
        .keys()
        .filter(|key| {
            !HINTS.contains(&key.as_str())
                && !FIELDS.contains(&key.as_str())
                && !crate::api::sampling::adapter_field(key)
        })
        .collect();
    unknown.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
    if let Some(first) = unknown.first() {
        return Err(fail(format!("{first} is not supported by /v1/responses."), first));
    }
    crate::api::check_client_metadata(body)?;
    match body.get("metadata") {
        None | Some(Value::Null) | Some(Value::Dict(_)) => {}
        Some(_) => return Err(fail("metadata must be an object.", "metadata")),
    }
    for field in STATE {
        if !absent(body.get(field)) {
            return Err(fail(
                format!("{field} is not supported: Crucible keeps no conversation state. Send the whole input."),
                field,
            ));
        }
    }
    for field in ["store", "background"] {
        // body.get(field) not in (None, False): 0 and 0.0 equal False in Python.
        let value = body.get(field);
        if !absent(value) && !value.is_some_and(|v| py_eq(v, &Value::Bool(false))) {
            return Err(fail(format!("{field} must be false: Crucible keeps no conversation state."), field));
        }
    }
    match body.get("include") {
        None | Some(Value::Null) => {}
        Some(Value::List(values)) if values.iter().all(|v| v.as_str() == Some(INCLUDE)) => {}
        Some(_) => return Err(fail("include supports reasoning.encrypted_content only.", "include")),
    }
    let truncation = body.get("truncation");
    if !absent(truncation) && truncation.and_then(Value::as_str) != Some("disabled") {
        return Err(fail("truncation must be disabled.", "truncation"));
    }
    let top = body.get("top_logprobs");
    if !absent(top) && !top.is_some_and(|v| py_eq(v, &Value::Int(0))) {
        return Err(fail("top_logprobs is not supported by /v1/responses.", "top_logprobs"));
    }
    if !absent(body.get("max_tool_calls")) {
        return Err(fail("max_tool_calls is not supported.", "max_tool_calls"));
    }
    match body.get("text") {
        None | Some(Value::Null) => {}
        Some(Value::Dict(text)) => {
            let verbosity = text.get("verbosity");
            let verbosity_ok =
                absent(verbosity) || matches!(verbosity.and_then(Value::as_str), Some("low" | "medium" | "high"));
            if !keys_within(text, &["format", "verbosity"]) || !verbosity_ok {
                return Err(fail(TEXT_FIELDS, "text"));
            }
        }
        Some(_) => return Err(fail(TEXT_FIELDS, "text")),
    }
    Ok(())
}

/// responses_api.text_format: text.format -> the chat response_format, or None for text. The chat path checks the
/// values and the schema (server/structured.py response_format).
fn text_format(value: Option<&Value>) -> Result<Option<Value>, ApiError> {
    let format = value.and_then(Value::as_dict);
    let kind = format.and_then(|d| d.get("type")).and_then(Value::as_str);
    let only_type = format.is_some_and(|d| d.len() == 1 && d.contains_key("type"));
    if absent(value) || (kind == Some("text") && only_type) {
        return Ok(None);
    }
    if kind == Some("triggered_suffix") {
        // Bound the label list and reject nested values before copying them into the chat body.
        crate::structured::response_format(value, "chat", FORMAT_FIELD)?;
        return Ok(value.cloned());
    }
    if kind == Some("json_object") && only_type {
        return Ok(Some(Value::Dict(dict! {"type" => "json_object"})));
    }
    let (Some(format), Some(kind @ ("text" | "json_schema" | "json_object"))) = (format, kind) else {
        return Err(fail(format!("{FORMAT_FIELD} type must be {FORMAT_TYPES}."), FORMAT_FIELD));
    };
    if kind != "json_schema" {
        return Err(fail(format!("{FORMAT_FIELD} {kind} takes no other field."), FORMAT_FIELD));
    }
    if !format.keys().all(|key| key == "type" || SCHEMA_KEYS.contains(&key.as_str())) {
        return Err(fail(
            format!("{FORMAT_FIELD} json_schema supports name, schema, description, and strict only."),
            FORMAT_FIELD,
        ));
    }
    // A null description or strict counts as absent, as for a function tool (chat_tools).
    let mut spec = Dict::new();
    for key in SCHEMA_KEYS {
        if let Some(v) = format.get(key) {
            if key == "name" || !v.is_null() {
                spec.insert(key.into(), v.clone());
            }
        }
    }
    Ok(Some(Value::Dict(dict! {"type" => "json_schema", "json_schema" => spec})))
}

/// The reply's text: the format, and the verbosity when the client sent one.
fn echo_text(body: &Dict) -> Dict {
    let mut text = dict! {"format" => echo_format(body)};
    if let Some(verbosity) = body.get("text").and_then(|t| t.get("verbosity")).filter(|v| !v.is_null()) {
        text.insert("verbosity".into(), verbosity.clone());
    }
    text
}

/// responses_api.echo_format: the reply's text.format, with strict at the value that the server applied.
fn echo_format(body: &Dict) -> Value {
    let value = match body.get("text") {
        Some(Value::Dict(text)) => text.get("format"),
        _ => None,
    };
    let Some(Value::Dict(format)) = value else {
        return Value::Dict(dict! {"type" => "text"});
    };
    match format.get("type").and_then(Value::as_str) {
        Some("triggered_suffix") => Value::Dict(format.clone()),
        Some("json_object") => Value::Dict(dict! {"type" => "json_object"}),
        Some("json_schema") => {
            let mut echo = Dict::new();
            for key in ["type", "name", "schema", "description", "strict"] {
                if let Some(v) = format.get(key).filter(|v| !v.is_null()) {
                    echo.insert(key.into(), v.clone());
                }
            }
            let strict = match format.get("strict") {
                Some(Value::Bool(b)) => *b,
                _ => STRICT_DEFAULT,
            };
            echo.insert("strict".into(), Value::Bool(strict));
            Value::Dict(echo)
        }
        _ => Value::Dict(dict! {"type" => "text"}),
    }
}

/// responses_api.text_parts: a string, or a part list of the given text kinds (and input_image) -> chat content.
/// place: the place of the content (input[0].content). An error names the place and the supported types, never the
/// client's value.
fn text_parts(content: Option<&Value>, place: &str, kinds: &[&str]) -> Result<Value, ApiError> {
    let parts = match content {
        Some(Value::Str(s)) => return Ok(Value::Str(s.clone())),
        Some(Value::List(parts)) => parts,
        _ => return Err(fail(format!("{place} must be text or a list of parts."), place)),
    };
    let mut out = Vec::with_capacity(parts.len());
    for (j, part) in parts.iter().enumerate() {
        let kind = part.get("type").and_then(Value::as_str);
        let Some(kind) = kind.filter(|k| kinds.contains(k)) else {
            let at = format!("{place}[{j}].type");
            return Err(fail(format!("{at} must be {}.", kinds.join(" or ")), &at));
        };
        if kind == "input_image" {
            let Some(Value::Str(url)) = part.get("image_url") else {
                return Err(fail(
                    format!("{place}[{j}]: an input_image part needs an image_url string."),
                    &format!("{place}[{j}].image_url"),
                ));
            };
            out.push(Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}}));
        } else {
            let Some(Value::Str(text)) = part.get("text") else {
                return Err(fail(
                    format!("{place}[{j}]: a {kind} part needs a text string."),
                    &format!("{place}[{j}].text"),
                ));
            };
            out.push(Value::Dict(dict! {"type" => "text", "text" => text}));
        }
    }
    Ok(Value::List(out))
}

/// responses_api.joined: the text of chat content (text parts only).
fn joined(content: &Value) -> String {
    let mut text = String::new();
    append_joined(&mut text, content);
    text
}

/// Add the text of chat content to the end of text, in place.
fn append_joined(text: &mut String, content: &Value) {
    match content {
        Value::Str(s) => text.push_str(s),
        Value::List(parts) => text.extend(parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str))),
        _ => {}
    }
}

/// responses_api.reasoning_text: summary and encrypted_content do not reach the prompt.
fn reasoning_text(item: &Dict, place: &str) -> Result<String, ApiError> {
    let refused = || fail(format!("{place}: reasoning content must be reasoning_text parts."), "input");
    let parts = match item.get("content") {
        Some(v) if v.truthy() => match v {
            Value::List(parts) => parts.as_slice(),
            _ => return Err(refused()),
        },
        _ => &[],
    };
    let mut text = String::new();
    for part in parts {
        let is_reasoning = part.get("type").and_then(Value::as_str) == Some("reasoning_text");
        match part.get("text") {
            Some(Value::Str(s)) if is_reasoning => text.push_str(s),
            _ => return Err(refused()),
        }
    }
    Ok(text)
}

/// responses_api.History: Responses input items -> chat messages, in order. A reasoning item waits for the assistant
/// message or the function_call after it. A user, system or developer item, or the end of the input, first ends the
/// waiting reasoning as its own assistant turn with an empty content: the message of a reasoning-only chat reply.
#[derive(Default)]
struct History {
    messages: Vec<Dict>,
    reasoning: String,
}

impl History {
    /// History.assistant: the assistant message that the next function_call joins: the last message, if it is an
    /// assistant one and no reasoning waits. Reasoning after a message starts a new assistant turn.
    fn assistant(&mut self) -> &mut Dict {
        let reuse = self.reasoning.is_empty()
            && self.messages.last().is_some_and(|m| m.get("role").and_then(Value::as_str) == Some("assistant"));
        if !reuse {
            let mut message = dict! {"role" => "assistant", "content" => Value::Null};
            self.take_reasoning(&mut message);
            self.messages.push(message);
        }
        let last = self.messages.len() - 1;
        &mut self.messages[last]
    }

    /// History.take_reasoning
    fn take_reasoning(&mut self, message: &mut Dict) {
        if !self.reasoning.is_empty() {
            message.insert("reasoning_content".into(), Value::Str(std::mem::take(&mut self.reasoning)));
        }
    }

    /// History.end_reasoning: waiting reasoning with no assistant message or function_call after it -> a
    /// reasoning-only assistant turn.
    fn end_reasoning(&mut self) {
        if !self.reasoning.is_empty() {
            let reasoning = std::mem::take(&mut self.reasoning);
            self.messages.push(dict! {"role" => "assistant", "content" => "", "reasoning_content" => reasoning});
        }
    }

    /// History.add
    fn add(&mut self, item: &Value, i: usize, system: &mut Vec<String>, names: &mut ToolNames) -> Result<(), ApiError> {
        let place = format!("input[{i}]");
        let Value::Dict(item) = item else {
            return Err(fail(format!("{place} must be an object."), "input"));
        };
        let kind = match item.get("type") {
            None | Some(Value::Null) => Some("message"),
            Some(v) => v.as_str(),
        };
        match kind {
            Some("message") => {
                let role = item.get("role").and_then(Value::as_str);
                let system_role = role.filter(|r| SYSTEM_ROLES.contains(r));
                if system_role.is_some() || role == Some("user") {
                    self.end_reasoning();
                }
                if system_role.is_some() {
                    let content = text_parts(item.get("content"), &format!("{place}.content"), &["input_text"])?;
                    if self.messages.is_empty() {
                        system.push(joined(&content));
                    } else {
                        self.messages.push(dict! {"role" => "system", "content" => joined(&content)});
                    }
                } else if role == Some("user") {
                    let content =
                        text_parts(item.get("content"), &format!("{place}.content"), &["input_text", "input_image"])?;
                    self.messages.push(dict! {"role" => "user", "content" => content});
                } else if role == Some("assistant") {
                    let content = text_parts(item.get("content"), &format!("{place}.content"), &["output_text"])?;
                    // Text after a call belongs to the turn of the call: the tool result follows that turn.
                    let calls = self.reasoning.is_empty()
                        && self.messages.last().is_some_and(|m| m.contains_key("tool_calls"));
                    if calls {
                        // Append in place: a copy of the text for each item would take quadratic time.
                        let last = self.messages.len() - 1;
                        if let Some(Value::Str(before)) = self.messages[last].get_mut("content") {
                            append_joined(before, &content);
                        } else {
                            self.messages[last].insert("content".into(), Value::Str(joined(&content)));
                        }
                    } else {
                        let mut message = dict! {"role" => "assistant", "content" => joined(&content)};
                        self.take_reasoning(&mut message);
                        self.messages.push(message);
                    }
                } else {
                    return Err(fail(format!("{place}: role must be user, assistant, system, or developer."), "input"));
                }
            }
            Some("reasoning") => {
                let text = reasoning_text(item, &place)?;
                self.reasoning.push_str(&text);
            }
            Some("function_call") => {
                let field = |key: &str| item.get(key).and_then(Value::as_str);
                let arguments = match item.get("arguments") {
                    Some(Value::Null) => Some(""), // a call without arguments
                    _ => field("arguments"),
                };
                let (Some(call_id), Some(name), Some(arguments)) = (field("call_id"), field("name"), arguments) else {
                    return Err(fail(format!("{place}: a function_call needs call_id, name, and arguments."), "input"));
                };
                let name = if absent(item.get("namespace")) {
                    name.to_owned()
                } else {
                    let namespace = checked_name(item.get("namespace"), &format!("{place}.namespace"))?;
                    let name = checked_name(item.get("name"), &format!("{place}.name"))?;
                    names.qualify(&namespace, &name)
                };
                let call = dict! {
                    "id" => call_id,
                    "type" => "function",
                    "function" => dict! {"name" => name, "arguments" => arguments},
                };
                let message = self.assistant();
                let calls = message.entry("tool_calls".to_string()).or_insert_with(|| Value::List(vec![]));
                if let Value::List(calls) = calls {
                    calls.push(Value::Dict(call));
                }
            }
            Some("function_call_output") => {
                let Some(Value::Str(call_id)) = item.get("call_id") else {
                    return Err(fail(format!("{place}: a function_call_output needs a call_id."), "input"));
                };
                if !self.reasoning.is_empty() {
                    return Err(fail(
                        format!(
                            "{place}: a function_call_output cannot follow a reasoning item. Put the reasoning item \
                             before its function_call."
                        ),
                        "input",
                    ));
                }
                let empty = Value::str("");
                let output = item.get("output").map(|v| if v.is_null() { &empty } else { v });
                let output = text_parts(output, &format!("{place}.output"), &["input_text", "input_image"])?;
                self.messages.push(dict! {"role" => "tool", "tool_call_id" => call_id, "content" => output});
            }
            _ => {
                return Err(fail(
                    format!("{place}.type must be message, reasoning, function_call, or function_call_output."),
                    &format!("{place}.type"),
                ))
            }
        }
        Ok(())
    }
}

/// responses_api.chat_messages
fn chat_messages(body: &Dict, names: &mut ToolNames) -> Result<Vec<Value>, ApiError> {
    let mut system = vec![];
    match body.get("instructions") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) => system.push(s.clone()),
        Some(_) => return Err(fail("instructions must be text.", "instructions")),
    }
    let single;
    let items = match body.get("input") {
        Some(Value::Str(s)) => {
            single = [Value::Dict(dict! {"role" => "user", "content" => s})];
            &single[..]
        }
        Some(Value::List(items)) if !items.is_empty() => items.as_slice(),
        _ => return Err(fail("input must be text or a nonempty list of items.", "input")),
    };
    let mut history = History::default();
    for (i, item) in items.iter().enumerate() {
        history.add(item, i, &mut system, names)?;
    }
    history.end_reasoning();
    let mut messages = vec![];
    if !system.is_empty() {
        messages.push(Value::Dict(dict! {"role" => "system", "content" => system.join("\n\n")}));
    }
    messages.extend(history.messages.into_iter().map(Value::Dict));
    Ok(messages)
}

/// Names are local to this request. Reserve plain names first, even when they appear after a namespace or only
/// in history. Both components may contain `__`, and their combination may exceed chat's MAX_FUNCTION_NAME_BYTES.
#[derive(Default)]
struct ToolNames {
    used: HashSet<String>,
    aliases: HashMap<(String, String), String>,
    next: usize,
}

impl ToolNames {
    fn new(body: &Dict) -> Self {
        let mut names = Self::default();
        let list = |key: &str| body.get(key).and_then(Value::as_list).unwrap_or_default();
        // Bound reservation on `tools` to MAX_TOOLS so oversized payloads fail in chat_tools without huge sets.
        let mut tool_functions = 0usize;
        for item in list("tools") {
            if item.get("type").and_then(Value::as_str) == Some("function") && absent(item.get("namespace")) {
                tool_functions += 1;
                if tool_functions > MAX_TOOLS {
                    break;
                }
                if let Some(Value::Str(name)) = item.get("name") {
                    names.used.insert(name.clone());
                }
            }
        }
        for item in list("input") {
            if item.get("type").and_then(Value::as_str) == Some("function_call") && absent(item.get("namespace")) {
                if let Some(Value::Str(name)) = item.get("name") {
                    names.used.insert(name.clone());
                }
            }
        }
        names
    }

    fn qualify(&mut self, namespace: &str, name: &str) -> String {
        let key = (namespace.to_owned(), name.to_owned());
        if let Some(alias) = self.aliases.get(&key) {
            return alias.clone();
        }
        let mut alias = format!("{namespace}__{name}");
        while alias.len() > MAX_FUNCTION_NAME_BYTES || !self.used.insert(alias.clone()) {
            self.next += 1;
            let suffix = format!("__{}", self.next);
            // Both inputs passed the chat name check, so every byte is an ASCII character.
            alias = format!("{}__{name}", &namespace[..namespace.len().min(MAX_FUNCTION_NAME_BYTES / 2)]);
            alias.truncate(MAX_FUNCTION_NAME_BYTES - suffix.len());
            alias.push_str(&suffix);
        }
        self.aliases.insert(key, alias.clone());
        alias
    }
}

fn checked_name(value: Option<&Value>, at: &str) -> Result<String, ApiError> {
    crate::tool_requests::function_name(value, at)
        .map_err(|_| fail(format!("{at} must use {FUNCTION_NAME_RULE}."), at))
}

/// Leave out null strict flags: strict_default applies the same grammar budget to all functions.
fn chat_function(
    tool: &Value,
    place: &str,
    namespace: Option<&str>,
    intro: Option<&str>,
    names: &mut ToolNames,
) -> Result<Value, ApiError> {
    let tool = match tool {
        Value::Dict(t) if t.get("type").and_then(Value::as_str) == Some("function") => t,
        _ => {
            let at = format!("{place}.type");
            let types = if namespace.is_some() { "function" } else { "function or namespace" };
            return Err(fail(format!("{at} must be {types}."), &at));
        }
    };
    // Crucible has no tool search that could load a deferred tool later. So the tool stays in the prompt, where the
    // model can call it, as on /v1/messages.
    if !matches!(tool.get("defer_loading"), None | Some(Value::Null | Value::Bool(_))) {
        let at = format!("{place}.defer_loading");
        return Err(fail(format!("{at} must be true or false."), &at));
    }
    if !keys_within(tool, &["type", "name", "description", "parameters", "strict", "defer_loading"]) {
        return Err(fail(
            format!("{place}: use only name, description, parameters, strict, and defer_loading for a function."),
            place,
        ));
    }
    let mut function = Dict::new();
    if let Some(namespace) = namespace {
        let name = checked_name(tool.get("name"), &format!("{place}.name"))?;
        function.insert("name".into(), Value::Str(names.qualify(namespace, &name)));
    } else if let Some(name) = tool.get("name") {
        function.insert("name".into(), name.clone());
    }
    let description = tool.get("description").filter(|v| !v.is_null());
    if let Some(intro) = intro {
        let text = match description {
            Some(Value::Str(text)) => format!("{intro}\n{text}"),
            None => intro.to_owned(),
            Some(_) => {
                let at = format!("{place}.description");
                return Err(fail(format!("{at} must be text."), &at));
            }
        };
        function.insert("description".into(), Value::Str(text));
    } else if let Some(description) = description {
        function.insert("description".into(), description.clone());
    }
    for key in ["parameters", "strict"] {
        if let Some(v) = tool.get(key).filter(|v| key == "parameters" || !v.is_null()) {
            function.insert(key.into(), v.clone());
        }
    }
    Ok(Value::Dict(dict! {"type" => "function", "function" => function}))
}

/// Codex advertises this optional hosted tool even on a custom provider with an unknown model.
/// Do not treat live search, filters, or other search options as the implicit cached default.
pub(crate) fn cached_web_search(tool: &Value) -> bool {
    tool.get("type").and_then(Value::as_str) == Some("web_search")
        && matches!(tool.get("external_web_access"), Some(Value::Bool(false)))
        && tool.as_dict().is_some_and(|fields| fields.len() == 2)
}

fn too_many_tools() -> ApiError {
    fail(format!("tools must be a list of at most {MAX_TOOLS} functions."), "tools")
}

/// `only_functions`: the choice is allowed_tools, which names functions only.
fn chat_tools(
    value: &Value,
    choice: Option<&Value>,
    only_functions: bool,
    names: &mut ToolNames,
) -> Result<Vec<Value>, ApiError> {
    let Value::List(items) = value else {
        return Err(fail("tools must be a list.", "tools"));
    };
    let mut tools = Vec::with_capacity(items.len().min(MAX_TOOLS));
    for (i, tool) in items.iter().enumerate() {
        let place = format!("tools[{i}]");
        if tool.get("type").and_then(Value::as_str) == Some("web_search") {
            if cached_web_search(tool)
                && (absent(choice) || only_functions || matches!(choice.and_then(Value::as_str), Some("auto" | "none")))
            {
                // The handler reports this omission in X-Crucible-Adapted and in the server log.
                continue;
            }
            let at = format!("{place}.type");
            return Err(fail(
                format!("{at}: Crucible has no hosted web search. Remove this tool or disable web search in Codex."),
                &at,
            ));
        }
        let Some(group) = tool.as_dict().filter(|t| t.get("type").and_then(Value::as_str) == Some("namespace")) else {
            if tools.len() >= MAX_TOOLS {
                return Err(too_many_tools());
            }
            tools.push(chat_function(tool, &place, None, None, names)?);
            continue;
        };
        if !keys_within(group, &["type", "name", "description", "tools"]) {
            return Err(fail(format!("{place}: a namespace supports name, description, and tools only."), &place));
        }
        let namespace = checked_name(group.get("name"), &format!("{place}.name"))?;
        if !matches!(group.get("description"), None | Some(Value::Str(_))) {
            let at = format!("{place}.description");
            return Err(fail(format!("{at} must be text."), &at));
        }
        let Some(members) = group.get("tools").and_then(Value::as_list).filter(|v| !v.is_empty()) else {
            let at = format!("{place}.tools");
            return Err(fail(format!("{at} must be a nonempty list of function tools."), &at));
        };
        if members.len() > MAX_TOOLS - tools.len() {
            return Err(too_many_tools());
        }
        // Keep the group description in the prompt once, without copying it into every member.
        let mut intro = group.get("description").and_then(Value::as_str).filter(|s| !s.is_empty());
        for (j, member) in members.iter().enumerate() {
            tools.push(chat_function(member, &format!("{place}.tools[{j}]"), Some(&namespace), intro.take(), names)?);
        }
    }
    Ok(tools)
}

/// responses_api.chat_choice
fn chat_choice(value: &Value, names: &mut ToolNames) -> Result<Value, ApiError> {
    match value {
        Value::Str(s) if matches!(s.as_str(), "auto" | "none" | "required") => Ok(value.clone()),
        Value::Dict(d)
            if d.contains_key("name")
                && d.get("type").and_then(Value::as_str) == Some("function")
                && keys_within(d, &["type", "name", "namespace"]) =>
        {
            let name = if absent(d.get("namespace")) {
                or_null(d.get("name"))
            } else {
                let namespace = checked_name(d.get("namespace"), "tool_choice.namespace")?;
                let name = checked_name(d.get("name"), "tool_choice.name")?;
                Value::Str(names.qualify(&namespace, &name))
            };
            Ok(Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => name}}))
        }
        _ => Err(fail(
            "tool_choice must be auto, none, required, a function by name, or allowed_tools.",
            "tool_choice",
        )),
    }
}

/// responses_api.chat_body: the chat request body for one Responses body. validate_request checks the result.
pub fn chat_body(body: &Value) -> Result<Value, ApiError> {
    let Value::Dict(body) = body else {
        return Err(ApiError::new("The request must be a JSON object."));
    };
    check_fields(body)?;
    let mut names = ToolNames::new(body);
    let allowed = AllowedTools::read(body.get("tool_choice"))?;
    let mut tools = body
        .get("tools")
        .filter(|v| !v.is_null())
        .map(|v| chat_tools(v, body.get("tool_choice"), allowed.is_some(), &mut names))
        .transpose()?;
    if let Some(allowed) = &allowed {
        let all = Value::List(tools.unwrap_or_default());
        crate::validation::validate_tools(&all)?;
        let Value::List(all) = all else { return Err(fail("tools must be a list.", "tools")) };
        let sent = body.get("tools").and_then(Value::as_list).unwrap_or_default();
        tools = Some(allowed.filter(sent, all)?);
    }
    let mut result = dict! {"messages" => chat_messages(body, &mut names)?};
    crate::api::sampling::copy_controls(body, &mut result)?;
    for name in ["model", "parallel_tool_calls", "crucible_ablate", "crucible_loop", "crucible_loop_passes"] {
        if let Some(v) = body.get(name).filter(|v| !v.is_null()) {
            result.insert(name.into(), v.clone());
        }
    }
    if let Some(v) = body.get("max_output_tokens").filter(|v| !v.is_null()) {
        result.insert("max_tokens".into(), v.clone());
    }
    if let Some(tools) = tools {
        result.insert("tools".into(), Value::List(tools));
    }
    if let Some(v) = body.get("tool_choice").filter(|v| !v.is_null()) {
        let choice = match &allowed {
            Some(allowed) => Value::str(allowed.mode),
            None => chat_choice(v, &mut names)?,
        };
        result.insert("tool_choice".into(), choice);
    }
    // (body.get("text") or {}).get("format"): check_fields let only a dict or None through.
    let format = body.get("text").and_then(|t| t.get("format"));
    if let Some(answer) = text_format(format)? {
        result.insert("response_format".into(), answer);
    }
    match body.get("reasoning") {
        None | Some(Value::Null) => {}
        Some(Value::Dict(reasoning)) if keys_within(reasoning, &["effort", "summary", "generate_summary"]) => {
            if let Some(effort) = reasoning.get("effort").filter(|v| !v.is_null()) {
                // validate_request maps it (server/api.py EFFORTS).
                crate::api::sampling::insert(&mut result, "reasoning_effort", effort)?;
            }
        }
        Some(_) => return Err(fail("reasoning supports effort and summary only.", "reasoning")),
    }
    if let Some(stream) = body.get("stream").filter(|v| !v.is_null()) {
        result.insert("stream".into(), stream.clone());
        if matches!(stream, Value::Bool(true)) {
            // The counts of the final event.
            result.insert("stream_options".into(), Value::Dict(dict! {"include_usage" => true}));
        }
    }
    Ok(Value::Dict(result))
}

/// responses_api.error_body
pub fn error_body(error: &ApiError) -> Value {
    let kind = crate::handler::openai_error_type(error);
    let code = crate::handler::openai_error_code(error).map(Value::str).unwrap_or(Value::Null);
    Value::Dict(dict! {
        "error" => dict! {
            "message" => error.message.as_str(),
            "type" => kind,
            "param" => error.param.clone(),
            "code" => code,
        },
    })
}

/// a + b of two JSON numbers (Python int or float addition).
fn add(a: &Value, b: &Value) -> Value {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => match x.checked_add(*y) {
            Some(sum) => Value::Int(sum),
            None => Value::Big((*x as i128 + *y as i128).to_string()),
        },
        _ => match (crate::pyval::as_f64(Some(a)), crate::pyval::as_f64(Some(b))) {
            (Some(x), Some(y)) => Value::Float(x + y),
            _ => Value::Null,
        },
    }
}

/// responses_api.usage
fn usage(chat_usage: &Value) -> Value {
    let get = |v: &Value, key: &str| v.get(key).cloned().unwrap_or(Value::Int(0));
    let details = |key: &str| chat_usage.get(key).filter(|v| v.truthy()).cloned().unwrap_or(Value::Dict(Dict::new()));
    let prompt = get(chat_usage, "prompt_tokens");
    let completion = get(chat_usage, "completion_tokens");
    let cached = get(&details("prompt_tokens_details"), "cached_tokens");
    let reasoning = get(&details("completion_tokens_details"), "reasoning_tokens");
    let total = add(&prompt, &completion);
    let mut counts = Value::Dict(dict! {
        "input_tokens" => prompt,
        "input_tokens_details" => dict! {"cached_tokens" => cached},
        "output_tokens" => completion,
        "output_tokens_details" => dict! {"reasoning_tokens" => reasoning},
        "total_tokens" => total,
    });
    crate::response::copy_fallback(chat_usage, &mut counts);
    counts
}

/// responses_api.new_id
fn new_id(prefix: &str) -> String {
    format!("{prefix}{}", uuid4_hex())
}

/// responses_api.reasoning_item
fn reasoning_item(text: Option<&str>, status: &str, item_id: Option<&Value>) -> Dict {
    let content = match text {
        Some(text) => vec![Value::Dict(dict! {"type" => "reasoning_text", "text" => text})],
        None => vec![],
    };
    dict! {
        "type" => "reasoning",
        "id" => item_id.cloned().unwrap_or_else(|| Value::Str(new_id("rs_"))),
        "summary" => Value::List(vec![]),
        "content" => content,
        "status" => status,
    }
}

/// responses_api.message_item
fn message_item(text: Option<&str>, status: &str, item_id: Option<&Value>) -> Dict {
    let content = match text {
        Some(text) => vec![Value::Dict(dict! {
            "type" => "output_text",
            "text" => text,
            "annotations" => Value::List(vec![]),
            "logprobs" => Value::List(vec![]),
        })],
        None => vec![],
    };
    dict! {
        "type" => "message",
        "id" => item_id.cloned().unwrap_or_else(|| Value::Str(new_id("msg_"))),
        "status" => status,
        "role" => "assistant",
        "content" => content,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Reasoning,
    Message,
    FunctionCall,
}

/// When an output item may emit its terminal events. A pending close waits for all lower `output_index`
/// items so `response.output_item.done` events stay in order while parallel calls remain open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Open,
    Pending(&'static str),
    Closed,
}

/// One output item of the stream (the dict(kind, index, item, text) of ResponsesSink.states).
struct State {
    kind: Kind,
    index: usize,
    item: Dict,
    text: String,
    stage: Stage,
}

impl State {
    fn is_open(&self) -> bool {
        self.stage == Stage::Open
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StartStage {
    NotStarted,
    Created,
    InProgress,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IncompleteReason {
    MaxOutputTokens,
    ContentFilter,
}

impl IncompleteReason {
    fn as_str(self) -> &'static str {
        match self {
            IncompleteReason::MaxOutputTokens => "max_output_tokens",
            IncompleteReason::ContentFilter => "content_filter",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TerminalOutcome {
    /// The parser accepted every call of the reply, so the end of the output did not cut a call.
    whole_calls: bool,
    reason: Option<IncompleteReason>,
    status: &'static str,
    event: &'static str,
}

impl TerminalOutcome {
    fn is_incomplete(self) -> bool {
        self.reason.is_some()
    }
}

/// The top-level terminal status, event name and incomplete reason shared by streaming and non-streaming replies.
fn terminal_outcome(finish_reason: Option<&str>, out: &OutView) -> TerminalOutcome {
    let length = finish_reason == Some("length");
    let max_tokens = out.max_tokens_truncated.unwrap_or(length);
    let reason = if max_tokens {
        Some(IncompleteReason::MaxOutputTokens)
    } else if out.streamed_tool_fallback || length || finish_reason == Some("content_filter") {
        Some(IncompleteReason::ContentFilter)
    } else {
        None
    };
    let whole_calls = finish_reason == Some("tool_calls");
    if reason.is_some() {
        TerminalOutcome { whole_calls, reason, status: "incomplete", event: "response.incomplete" }
    } else {
        TerminalOutcome { whole_calls, reason: None, status: "completed", event: "response.completed" }
    }
}

fn is_malformed_call(arguments: &str) -> bool {
    crucible_chat::pyjson::loads(arguments).is_err()
}

/// The final status of one output item, shared by streaming `done()` and non-streaming `reply()`.
fn item_done_status(kind: Kind, arguments: Option<&str>, is_last: bool, outcome: TerminalOutcome) -> &'static str {
    let malformed = kind == Kind::FunctionCall && arguments.is_some_and(is_malformed_call);
    // The limit can come right after a whole call. A client must still see that it can run the call.
    let cut = is_last && outcome.is_incomplete() && !(kind == Kind::FunctionCall && outcome.whole_calls);
    if malformed || cut { "incomplete" } else { "completed" }
}

/// Write one SSE event at the next sequence number, advancing only after a successful write.
fn emit_sequenced(sequence: &AtomicI64, write: impl FnOnce(i64) -> Res<()>) -> Res<()> {
    let number = sequence.load(Ordering::SeqCst);
    write(number)?;
    sequence.fetch_add(1, Ordering::SeqCst);
    Ok(())
}

/// responses_api.ResponsesSink: the Responses shapes of the chat chunks and the chat reply.
pub struct ResponsesSink {
    request: Request,
    body: Dict,
    aliases: HashMap<String, (String, String)>,
    id: String,
    created: i64,
    /// The sequence number of the next event; shared with the adapter for stream_error.
    sequence: Arc<AtomicI64>,
    items: Vec<Value>,
    /// Every state that the stream opened; active slots and calls index it (Python shares the dicts).
    states: Vec<State>,
    reasoning: Option<usize>,
    message: Option<usize>,
    calls: HashMap<String, usize>,
    reason: Value,
    counts: Value,
    start_stage: StartStage,
}

/// Only these fields of the original Responses request are echoed by `ResponsesSink`; omitting `input` avoids
/// retaining large prompt histories and base64 vision payloads during generation.
const RESPONSE_ECHO_FIELDS: [&str; 8] = [
    "instructions",
    "max_output_tokens",
    "metadata",
    "reasoning",
    "reasoning_effort",
    "text",
    "tool_choice",
    "tools",
];

impl ResponsesSink {
    pub fn new(request: &Request, body: &Value, sequence: Arc<AtomicI64>) -> ResponsesSink {
        let mut body = body
            .as_dict()
            .map(|d| {
                RESPONSE_ECHO_FIELDS
                    .iter()
                    .filter_map(|&k| d.get(k).map(|v| (k.to_string(), v.clone())))
                    .collect()
            })
            .unwrap_or_default();
        let aliases = prepare_tools(&mut body, request);
        ResponsesSink {
            request: request.clone(),
            body,
            aliases,
            id: new_id("resp_"),
            created: wall_time() as i64,
            sequence,
            items: vec![],
            states: vec![],
            reasoning: None,
            message: None,
            calls: HashMap::new(),
            reason: Value::Null,
            counts: Value::Dict(Dict::new()),
            start_stage: StartStage::NotStarted,
        }
    }

    fn call_item(&self, call_id: Value, name: Value, arguments: Value, status: &str) -> Dict {
        let mut item = dict! {
            "type" => "function_call",
            "id" => new_id("fc_"),
            "call_id" => call_id,
        };
        if let Some((namespace, bare)) = name.as_str().and_then(|n| self.aliases.get(n)) {
            item.insert("name".into(), Value::str(bare));
            item.insert("namespace".into(), Value::str(namespace));
        } else {
            item.insert("name".into(), name);
        }
        item.insert("arguments".into(), arguments);
        item.insert("status".into(), Value::str(status));
        item
    }

    /// Chat collects each channel in one string. Restore the same item boundaries as the stream before
    /// assigning the final status, so a token limit marks the channel that was actually cut.
    fn leading_items(message: &Value, out: &OutView) -> (Vec<Value>, usize) {
        let mut items = Vec::new();
        // The original thoughts, so that the items have the text of the stream and the sites fit.
        let original = out.reasoning.as_deref().filter(|thought| !thought.is_empty());
        let Some(thought) = original.or_else(|| text_of(message, "reasoning_content")) else { return (items, 0) };
        let text = text_of(message, "content").unwrap_or("");
        let (mut content_at, mut thought_at) = (0, 0);
        for &(next_text, next_thought) in &out.reasoning_sites {
            if thought_at < next_thought {
                items.push(Value::Dict(reasoning_item(Some(&thought[thought_at..next_thought]), "completed", None)));
            }
            items.push(Value::Dict(message_item(Some(&text[content_at..next_text]), "completed", None)));
            (content_at, thought_at) = (next_text, next_thought);
        }
        items.push(Value::Dict(reasoning_item(Some(&thought[thought_at..]), "completed", None)));
        (items, content_at)
    }

    /// ResponsesSink.response
    fn response(
        &self,
        status: &str,
        output: Vec<Value>,
        counts: Option<&Value>,
        incomplete_reason: Option<IncompleteReason>,
    ) -> Value {
        let (request, body) = (&self.request, &self.body);
        let incomplete = match incomplete_reason {
            Some(reason) => Value::Dict(dict! {"reason" => Value::str(reason.as_str())}),
            None => Value::Null,
        };
        let effort = body
            .get("reasoning")
            .and_then(|r| r.get("effort"))
            .filter(|v| !v.is_null())
            .or_else(|| body.get("reasoning_effort").filter(|v| !v.is_null()))
            .cloned()
            .unwrap_or(Value::Null);
        let metadata = body
            .get("metadata")
            .filter(|v| matches!(v, Value::Dict(_)))
            .cloned()
            .unwrap_or_else(|| Value::Dict(Dict::new()));
        Value::Dict(dict! {
            "id" => self.id.as_str(),
            "object" => "response",
            "created_at" => self.created,
            "status" => status,
            "model" => request.model.as_str(),
            "output" => output,
            "error" => Value::Null,
            "incomplete_details" => incomplete,
            "instructions" => or_null(body.get("instructions")),
            "max_output_tokens" => or_null(body.get("max_output_tokens")),
            "parallel_tool_calls" => request.parallel_tool_calls,
            "temperature" => request.temperature,
            "top_p" => request.top_p,
            "tool_choice" => body.get("tool_choice").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| Value::str("auto")),
            "tools" => body.get("tools").filter(|v| !v.is_null()).cloned().unwrap_or_else(|| Value::List(vec![])),
            "reasoning" => dict! {"effort" => effort, "summary" => Value::Null},
            "text" => echo_text(body),
            "store" => false,
            "previous_response_id" => Value::Null,
            "truncation" => "disabled",
            "metadata" => metadata,
            "usage" => counts.map(usage).unwrap_or(Value::Null),
        })
    }

    /// ResponsesSink.emit
    fn emit(&mut self, wire: &mut Wire, event_type: &str, fields: Dict) -> Res<()> {
        emit_sequenced(&self.sequence, |sequence_number| {
            let mut data = dict! {"type" => event_type, "sequence_number" => sequence_number};
            data.extend(fields);
            wire.event(event_type, &Value::Dict(data))
        })
    }

    /// ResponsesSink.start
    fn start(&mut self, wire: &mut Wire) -> Res<()> {
        if self.start_stage == StartStage::NotStarted {
            let created = self.response("in_progress", vec![], None, None);
            self.emit(wire, "response.created", dict! {"response" => created})?;
            self.start_stage = StartStage::Created;
        }
        if self.start_stage == StartStage::Created {
            let progress = self.response("in_progress", vec![], None, None);
            self.emit(wire, "response.in_progress", dict! {"response" => progress})?;
            self.start_stage = StartStage::InProgress;
        }
        Ok(())
    }

    /// ResponsesSink.open_item: the index of the new state.
    fn open_item(&mut self, wire: &mut Wire, kind: Kind, item: Dict) -> Res<usize> {
        let index = self.items.len();
        let item_id = or_null(item.get("id"));
        self.items.push(Value::Dict(item.clone()));
        self.states.push(State { kind, index, item: item.clone(), text: String::new(), stage: Stage::Open });
        let state = self.states.len() - 1;
        match kind {
            Kind::Reasoning => self.reasoning = Some(state),
            Kind::Message => self.message = Some(state),
            Kind::FunctionCall => {}
        }
        self.emit(wire, "response.output_item.added", dict! {"output_index" => index, "item" => item})?;
        let part = match kind {
            Kind::Reasoning => Some(dict! {"type" => "reasoning_text", "text" => ""}),
            Kind::Message => Some(dict! {"type" => "output_text", "text" => "", "annotations" => Value::List(vec![])}),
            Kind::FunctionCall => None,
        };
        if let Some(part) = part {
            self.emit(
                wire,
                "response.content_part.added",
                dict! {"item_id" => item_id, "output_index" => index, "content_index" => 0, "part" => part},
            )?;
        }
        Ok(state)
    }

    /// Close open non-call items (reasoning or message) before switching to a new item.
    fn close_non_call(&mut self, wire: &mut Wire) -> Res<()> {
        let mut active = [self.reasoning.take(), self.message.take()];
        active.sort_unstable();
        for state in active.into_iter().flatten() {
            if self.states.get(state).is_some_and(State::is_open) {
                self.close_item(wire, state, "completed")?;
            }
        }
        Ok(())
    }

    /// Mark an item ready to close and emit terminal events once all lower `output_index` items close.
    fn close_item(&mut self, wire: &mut Wire, state: usize, status: &'static str) -> Res<()> {
        if let Some(entry) = self.states.get_mut(state) {
            if entry.is_open() {
                entry.stage = Stage::Pending(status);
            }
        }
        self.flush_closed(wire)
    }

    /// Emit pending closes strictly in `output_index` order, stopping at the first open item.
    fn flush_closed(&mut self, wire: &mut Wire) -> Res<()> {
        loop {
            let Some(state) = self.states.iter().position(|s| s.stage != Stage::Closed) else {
                return Ok(());
            };
            let Stage::Pending(status) = self.states[state].stage else {
                return Ok(());
            };
            self.emit_closed(wire, state, status)?;
        }
    }

    /// Emit the done events for one item state at its `output_index`.
    fn emit_closed(&mut self, wire: &mut Wire, state: usize, status: &'static str) -> Res<()> {
        let (kind, index, item, text) = {
            let entry = &mut self.states[state];
            entry.stage = Stage::Closed;
            (entry.kind, entry.index, entry.item.clone(), entry.text.clone())
        };
        match kind {
            Kind::Reasoning if self.reasoning == Some(state) => self.reasoning = None,
            Kind::Message if self.message == Some(state) => self.message = None,
            _ => {}
        }
        let item_id = or_null(item.get("id"));
        let first_part = |done: &Dict| done.get("content").and_then(|c| c.as_list()?.first().cloned());
        let done = match kind {
            Kind::Reasoning => {
                let done = reasoning_item(Some(&text), status, Some(&item_id));
                self.emit(
                    wire,
                    "response.reasoning_text.done",
                    dict! {"item_id" => item_id.clone(), "output_index" => index, "content_index" => 0, "text" => text},
                )?;
                let part = first_part(&done).unwrap_or(Value::Null);
                self.emit(
                    wire,
                    "response.content_part.done",
                    dict! {"item_id" => item_id, "output_index" => index, "content_index" => 0, "part" => part},
                )?;
                done
            }
            Kind::Message => {
                let done = message_item(Some(&text), status, Some(&item_id));
                self.emit(
                    wire,
                    "response.output_text.done",
                    dict! {
                        "item_id" => item_id.clone(),
                        "output_index" => index,
                        "content_index" => 0,
                        "text" => text,
                        "logprobs" => Value::List(vec![]),
                    },
                )?;
                let part = first_part(&done).unwrap_or(Value::Null);
                self.emit(
                    wire,
                    "response.content_part.done",
                    dict! {"item_id" => item_id, "output_index" => index, "content_index" => 0, "part" => part},
                )?;
                done
            }
            Kind::FunctionCall => {
                let name = or_null(item.get("name"));
                let mut done = item;
                done.insert("arguments".into(), Value::Str(text.clone()));
                done.insert("status".into(), Value::str(status));
                self.emit(
                    wire,
                    "response.function_call_arguments.done",
                    dict! {"item_id" => item_id, "output_index" => index, "name" => name, "arguments" => text},
                )?;
                done
            }
        };
        self.items[index] = Value::Dict(done.clone());
        self.emit(wire, "response.output_item.done", dict! {"output_index" => index, "item" => done})
    }

    /// ResponsesSink.current: the open state of this kind, or a new one.
    fn current(&mut self, wire: &mut Wire, kind: Kind, make: impl FnOnce() -> Dict) -> Res<usize> {
        let active = match kind {
            Kind::Reasoning => self.reasoning,
            Kind::Message => self.message,
            Kind::FunctionCall => None,
        };
        if let Some(state) = active.filter(|&s| self.states.get(s).is_some_and(State::is_open)) {
            return Ok(state);
        }
        self.close_non_call(wire)?;
        self.open_item(wire, kind, make())
    }

    /// Add a delta to a state's text and emit its delta event.
    fn delta(&mut self, wire: &mut Wire, state: usize, event: &str, delta: &str, logprobs: bool) -> Res<()> {
        self.states[state].text.push_str(delta);
        let s = &self.states[state];
        let mut fields = dict! {"item_id" => or_null(s.item.get("id")), "output_index" => s.index};
        if s.kind != Kind::FunctionCall {
            fields.insert("content_index".into(), Value::Int(0));
        }
        fields.insert("delta".into(), Value::str(delta));
        if logprobs {
            fields.insert("logprobs".into(), Value::List(vec![]));
        }
        self.emit(wire, event, fields)
    }
}

/// A non-empty str of a delta (delta.get(key) is truthy; the chat chunks hold text there).
fn text_of<'a>(d: &'a Value, key: &str) -> Option<&'a str> {
    d.get(key).and_then(Value::as_str).filter(|s| !s.is_empty())
}

impl Sink for ResponsesSink {
    /// ResponsesSink.chunk
    fn chunk(&mut self, wire: &mut Wire, body: &Dict, _out: &OutView) -> Res<()> {
        self.start(wire)?;
        let choice = match body.get("choices") {
            Some(Value::List(choices)) if !choices.is_empty() => &choices[0],
            _ => {
                if let Some(counts) = body.get("usage").filter(|v| v.truthy()) {
                    self.counts = counts.clone();
                }
                return Ok(());
            }
        };
        let empty = Value::Dict(Dict::new());
        let delta = choice.get("delta").filter(|v| v.truthy()).unwrap_or(&empty);
        if let Some(text) = text_of(delta, "reasoning_content") {
            let state = self.current(wire, Kind::Reasoning, || reasoning_item(None, "in_progress", None))?;
            self.delta(wire, state, "response.reasoning_text.delta", text, false)?;
        }
        if let Some(text) = text_of(delta, "content") {
            let state = self.current(wire, Kind::Message, || message_item(None, "in_progress", None))?;
            self.delta(wire, state, "response.output_text.delta", text, true)?;
        }
        if let Some(Value::List(calls)) = delta.get("tool_calls") {
            for call in calls {
                let function = call.get("function").filter(|v| v.truthy()).unwrap_or(&empty);
                let key = dumps_ascii(&or_null(call.get("index")));
                if let Some(call_id) = call.get("id") {
                    let same_open = self.calls.get(&key).is_some_and(|&state| {
                        self.states[state].is_open()
                            && self.states[state]
                                .item
                                .get("call_id")
                                .is_some_and(|existing| py_eq(existing, call_id))
                    });
                    if !same_open {
                        self.close_non_call(wire)?;
                        let item =
                            self.call_item(call_id.clone(), or_null(function.get("name")), Value::str(""), "in_progress");
                        let state = self.open_item(wire, Kind::FunctionCall, item)?;
                        if let Some(previous) = self.calls.insert(key.clone(), state) {
                            if previous != state && self.states[previous].is_open() {
                                let status = if is_malformed_call(&self.states[previous].text) {
                                    "incomplete"
                                } else {
                                    "completed"
                                };
                                self.close_item(wire, previous, status)?;
                            }
                        }
                    }
                }
                if let (Some(arguments), Some(&state)) = (text_of(function, "arguments"), self.calls.get(&key)) {
                    if self.states[state].is_open() {
                        self.delta(wire, state, "response.function_call_arguments.delta", arguments, false)?;
                    }
                }
            }
        }
        if let Some(reason) = choice.get("finish_reason").filter(|v| v.truthy()) {
            self.reason = reason.clone();
        }
        Ok(())
    }

    /// ResponsesSink.done
    fn done(&mut self, wire: &mut Wire, out: &OutView) -> Res<()> {
        self.start(wire)?;
        let outcome = terminal_outcome(self.reason.as_str(), out);
        let last_index = self.items.len().saturating_sub(1);
        for state in 0..self.states.len() {
            if !self.states[state].is_open() {
                continue;
            }
            let (kind, index, text) = {
                let entry = &self.states[state];
                (entry.kind, entry.index, entry.text.clone())
            };
            let arguments = (kind == Kind::FunctionCall).then_some(text.as_str());
            let status = item_done_status(kind, arguments, index == last_index, outcome);
            self.close_item(wire, state, status)?;
        }
        self.flush_closed(wire)?;
        let response = self.response(outcome.status, self.items.clone(), Some(&self.counts), outcome.reason);
        self.emit(wire, outcome.event, dict! {"response" => response})
    }

    /// ResponsesSink.reply
    fn reply(&mut self, body: &Value, out: &OutView) -> Value {
        let choice = or_null(body.get("choices").and_then(Value::as_list).and_then(|c| c.first()));
        let message = or_null(choice.get("message"));
        let (mut output, from) = Self::leading_items(&message, out);
        for part in out.parts_from(&message, from) {
            output.push(Value::Dict(match part {
                Part::Text(text) => message_item(Some(text), "completed", None),
                Part::Call(call) => {
                    let function = call.get("function");
                    self.call_item(
                        or_null(call.get("id")),
                        or_null(function.and_then(|f| f.get("name"))),
                        or_null(function.and_then(|f| f.get("arguments"))),
                        "completed",
                    )
                }
            }));
        }
        let reason = or_null(choice.get("finish_reason"));
        let outcome = terminal_outcome(reason.as_str(), out);
        let last_index = output.len().saturating_sub(1);
        for (i, item) in output.iter_mut().enumerate() {
            if let Value::Dict(dict) = item {
                let kind = match dict.get("type").and_then(Value::as_str) {
                    Some("reasoning") => Kind::Reasoning,
                    Some("function_call") => Kind::FunctionCall,
                    _ => Kind::Message,
                };
                let arguments = (kind == Kind::FunctionCall)
                    .then(|| dict.get("arguments").and_then(Value::as_str).unwrap_or(""));
                let status = item_done_status(kind, arguments, i == last_index, outcome);
                dict.insert("status".into(), Value::str(status));
            }
        }
        self.response(outcome.status, output, Some(&or_null(body.get("usage"))), outcome.reason)
    }
}

/// responses_api.stream_error: an error event after the stream started, at the sink's next sequence number.
fn stream_error(wire: &mut Wire, error: &ApiError, sequence: &AtomicI64) -> Res<()> {
    let fallback = if error.status >= 500 { "server_error" } else { "invalid_request" };
    let code = crate::handler::openai_error_code(error).unwrap_or(fallback);
    emit_sequenced(sequence, |sequence_number| {
        let data = dict! {
            "type" => "error",
            "code" => code,
            "message" => error.message.as_str(),
            "param" => error.param.clone(),
            "sequence_number" => sequence_number,
        };
        wire.event("error", &Value::Dict(data))
    })
}

/// The responses_api module as the handler's adapter (http.py ADAPTERS). One adapter serves one request: it shares
/// the sequence number of its sink, as stream_error reads handler.output.handler.sequence.
struct Responses {
    sequence: Arc<AtomicI64>,
}

impl Adapter for Responses {
    fn format_field(&self) -> &'static str {
        FORMAT_FIELD
    }
    fn render_strict(&self) -> bool {
        RENDER_STRICT
    }
    fn chat_body(&self, body: &Value) -> Result<Value, ApiError> {
        chat_body(body)
    }
    fn strict_default(&self, body: &mut Value, structured: bool, call_form: Option<&str>) -> Result<bool, ApiError> {
        crate::responses_strict::strict_default(body, structured, call_form);
        Ok(true)
    }
    fn prompt_request(&self, request: Request, api_body: &Value) -> Result<Request, ApiError> {
        Ok(crate::responses_strict::prompt_request(request, api_body))
    }
    fn sink(&self, request: &Request, api_body: &Value) -> Box<dyn Sink> {
        Box::new(ResponsesSink::new(request, api_body, self.sequence.clone()))
    }
    fn error_body(&self, error: &ApiError) -> Value {
        error_body(error)
    }
    fn stream_error(&self, wire: &mut Wire, error: &ApiError) -> Res<()> {
        stream_error(wire, error, &self.sequence)
    }
}

/// The adapter of one /v1/responses request.
pub fn adapter() -> Arc<dyn Adapter> {
    Arc::new(Responses { sequence: Arc::new(AtomicI64::new(0)) })
}

#[cfg(test)]
mod tests {
    //! Mirrors server/tests/test_responses_api.py (the scenarios that test this module directly).
    use super::*;
    use crate::conn::Conn;
    use crate::error::Fail;
    use crate::service::Log;
    use std::sync::Mutex;

    fn json(text: &str) -> Value {
        crucible_chat::pyjson::loads(text).expect("test JSON")
    }

    fn dumps(value: &Value) -> String {
        dumps_ascii(value)
    }

    /// body(**options) of the Python tests.
    fn body(extra: &str) -> Value {
        let mut base = json(r#"{"model": "crucible", "input": "hello", "max_output_tokens": 16}"#);
        if let (Value::Dict(base), Value::Dict(extra)) = (&mut base, json(extra)) {
            base.extend(extra);
        }
        base
    }

    fn refused(extra: &str) -> ApiError {
        chat_body(&body(extra)).expect_err("a 400")
    }

    struct MemConn(Arc<Mutex<Vec<u8>>>);

    impl Conn for MemConn {
        fn send_response(&mut self, _code: u16) {}
        fn send_header(&mut self, _name: &str, _value: &str) {}
        fn end_headers(&mut self) -> Result<(), Fail> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
            self.0.lock().expect("test lock").extend_from_slice(data);
            Ok(())
        }
        fn client_gone(&mut self) -> bool {
            false
        }
        fn read_body(&mut self, _n: usize) -> Result<Vec<u8>, Fail> {
            Ok(vec![])
        }
        fn client_address(&self) -> Option<String> {
            None
        }
        fn log(&self, _text: &str) {}
        fn local_port(&self) -> u16 {
            0
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            Box::new(())
        }
    }

    struct NoLog;

    impl Log for NoLog {
        fn emit(&self, _line: &str) {}
        fn stderr(&self, _text: &str) {}
    }

    fn wire() -> (Wire, Arc<Mutex<Vec<u8>>>) {
        let out = Arc::new(Mutex::new(vec![]));
        let wire = Wire {
            conn: Box::new(MemConn(out.clone())),
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: Arc::new(NoLog),
            canary: false,
        };
        (wire, out)
    }

    fn view() -> OutView {
        OutView { prompt_count: 1, ..Default::default() }
    }

    fn request(tools: &[Value]) -> Request {
        let mut request = Request::new("chat", "crucible", 16, 7);
        request.tools = tools.to_vec();
        request
    }

    /// The (event name, data) pairs of a stream (test_messages_api.events).
    fn events(out: &Arc<Mutex<Vec<u8>>>) -> Vec<(String, Value)> {
        let text = String::from_utf8(out.lock().expect("test lock").clone()).expect("UTF-8");
        text.split("\n\n")
            .filter(|part| !part.is_empty())
            .map(|part| {
                let (event, data) = part.split_once('\n').expect("two lines");
                let name = event.strip_prefix("event: ").expect("event line").to_string();
                (name, json(data.strip_prefix("data: ").expect("data line")))
            })
            .collect()
    }

    fn chunk(text: &str) -> Dict {
        json(text).as_dict().cloned().expect("a dict")
    }

    fn usage_chunk(prompt: i64, completion: i64, reasoning: i64) -> Dict {
        chunk(&format!(
            r#"{{"choices": [], "usage": {{"prompt_tokens": {prompt}, "completion_tokens": {completion},
               "completion_tokens_details": {{"reasoning_tokens": {reasoning}}}}}}}"#
        ))
    }

    fn reply_of(message: &str, reason: &str, tools: &[Value], api_body: &Value) -> Value {
        let mut sink = ResponsesSink::new(&request(tools), api_body, Arc::new(AtomicI64::new(0)));
        let chat = json(&format!(
            r#"{{"choices": [{{"index": 0, "message": {message}, "finish_reason": "{reason}"}}],
               "usage": {{"prompt_tokens": 1, "completion_tokens": 3, "total_tokens": 4,
                          "completion_tokens_details": {{"reasoning_tokens": 2}}}}}}"#
        ));
        sink.reply(&chat, &view())
    }

    #[test]
    fn test_text_reply() {
        let result = reply_of(r#"{"role": "assistant", "content": "Hello there"}"#, "stop", &[], &body("{}"));
        assert_eq!(result.get("object").and_then(Value::as_str), Some("response"));
        assert!(result.get("id").and_then(Value::as_str).is_some_and(|id| id.starts_with("resp_")));
        assert_eq!(result.get("status").and_then(Value::as_str), Some("completed"));
        let output = result.get("output").and_then(Value::as_list).expect("output");
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].get("type").and_then(Value::as_str), Some("message"));
        assert_eq!(
            dumps(output[0].get("content").expect("content")),
            r#"[{"type": "output_text", "text": "Hello there", "annotations": [], "logprobs": []}]"#
        );
        assert_eq!(
            dumps(result.get("usage").expect("usage")),
            r#"{"input_tokens": 1, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 3, "output_tokens_details": {"reasoning_tokens": 2}, "total_tokens": 4}"#
        );
        assert!(result.get("incomplete_details").is_some_and(Value::is_null));
        assert!(matches!(result.get("store"), Some(Value::Bool(false))));
    }

    #[test]
    fn test_reply_key_order_and_echo() {
        let api = body(
            r#"{"instructions": "Be brief.", "metadata": {"k": "v"}, "reasoning": {"effort": "high"},
                          "tool_choice": "auto", "text": {"format": {"type": "json_object"}}}"#,
        );
        let result = reply_of(r#"{"role": "assistant", "content": "x"}"#, "stop", &[], &api);
        let keys: Vec<&str> = result.as_dict().expect("dict").keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "id",
                "object",
                "created_at",
                "status",
                "model",
                "output",
                "error",
                "incomplete_details",
                "instructions",
                "max_output_tokens",
                "parallel_tool_calls",
                "temperature",
                "top_p",
                "tool_choice",
                "tools",
                "reasoning",
                "text",
                "store",
                "previous_response_id",
                "truncation",
                "metadata",
                "usage"
            ]
        );
        assert_eq!(dumps(result.get("reasoning").expect("reasoning")), r#"{"effort": "high", "summary": null}"#);
        assert_eq!(dumps(result.get("text").expect("text")), r#"{"format": {"type": "json_object"}}"#);
        assert_eq!(dumps(result.get("metadata").expect("metadata")), r#"{"k": "v"}"#);
        assert_eq!(dumps(result.get("temperature").expect("temperature")), "0.0");
    }

    #[test]
    fn test_echo_format_sets_the_applied_strict() {
        let api = body(r#"{"text": {"format": {"type": "json_schema", "schema": {}, "name": "a", "strict": null}}}"#);
        let echo = echo_format(api.as_dict().expect("dict"));
        assert_eq!(dumps(&echo), r#"{"type": "json_schema", "name": "a", "schema": {}, "strict": true}"#);
    }

    #[test]
    fn token_limit_marks_only_the_unfinished_item_incomplete() {
        for (message, count) in [
            (r#"{"role":"assistant","reasoning_content":"start"}"#, 1),
            (r#"{"role":"assistant","reasoning_content":"start","content":"partial"}"#, 2),
        ] {
            let reply = reply_of(message, "length", &[], &body("{}"));
            let output = reply.get("output").unwrap().as_list().unwrap();
            assert_eq!(output.len(), count);
            let (mut wire, out) = wire();
            let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
            let text = format!(r#"{{"choices":[{{"delta":{message},"finish_reason":"length"}}]}}"#);
            sink.chunk(&mut wire, &chunk(&text), &view()).unwrap();
            sink.done(&mut wire, &view()).unwrap();
            let stream = events(&out);
            let items: Vec<_> = stream
                .iter()
                .filter(|(kind, _)| kind == "response.output_item.done")
                .map(|(_, event)| event.get("item").unwrap())
                .collect();
            let terminal = stream.last().unwrap().1.get("response").unwrap().get("output").unwrap().as_list().unwrap();
            assert_eq!(items.len(), count);
            for i in 0..count {
                let status = if i + 1 == count { "incomplete" } else { "completed" };
                for item in [&output[i], items[i], &terminal[i]] {
                    assert_eq!(item.get("status").and_then(Value::as_str), Some(status));
                }
            }
        }
    }

    #[test]
    fn test_length_is_incomplete() {
        let result = reply_of(r#"{"role": "assistant", "content": "ab"}"#, "length", &[], &body("{}"));
        assert_eq!(result.get("status").and_then(Value::as_str), Some("incomplete"));
        assert_eq!(dumps(result.get("incomplete_details").expect("details")), r#"{"reason": "max_output_tokens"}"#);
    }

    #[test]
    fn test_reasoning_item_and_effort() {
        let api = body(r#"{"reasoning": {"effort": "high", "summary": "auto"}}"#);
        let chat = chat_body(&api).expect("a chat body");
        assert_eq!(chat.get("reasoning_effort").and_then(Value::as_str), Some("high"));
        let message = r#"{"role": "assistant", "content": "4", "reasoning_content": "Add."}"#;
        let result = reply_of(message, "stop", &[], &api);
        let output = result.get("output").and_then(Value::as_list).expect("output");
        let kinds: Vec<_> = output.iter().map(|item| item.get("type").and_then(Value::as_str)).collect();
        assert_eq!(kinds, [Some("reasoning"), Some("message")]);
        assert_eq!(
            dumps(output[0].get("content").expect("content")),
            r#"[{"type": "reasoning_text", "text": "Add."}]"#
        );
        assert_eq!(dumps(output[0].get("summary").expect("summary")), "[]");
    }

    #[test]
    fn test_function_call_reply() {
        let message = r#"{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
                          "function": {"name": "add", "arguments": "{\"a\": 17, \"b\": 25}"}}]}"#;
        let result = reply_of(message, "tool_calls", &[], &body("{}"));
        let output = result.get("output").and_then(Value::as_list).expect("output");
        assert_eq!(output.len(), 1);
        let call = output[0].as_dict().expect("dict");
        let keys: Vec<&str> = call.keys().map(String::as_str).collect();
        assert_eq!(keys, ["type", "id", "call_id", "name", "arguments", "status"]);
        assert!(call.get("id").and_then(Value::as_str).is_some_and(|id| id.starts_with("fc_")));
        assert_eq!(call.get("call_id").and_then(Value::as_str), Some("call_1"));
        assert_eq!(call.get("status").and_then(Value::as_str), Some("completed"));
    }

    const CODEX_TOOLS: &str = r#"{"tools":[{"type":"namespace","name":"mcp__codex_tui",
        "description":"Tools in the mcp__codex_tui namespace.","tools":[
          {"type":"function","name":"read","description":"Read a file.","strict":false,
           "parameters":{"type":"object","properties":{"path":{"type":"string"}}}},
          {"type":"function","name":"list","description":"List files.","parameters":{"type":"object"}}
        ]}]}"#;

    fn flat_tools(api: &Value) -> Vec<Value> {
        let mut chat = chat_body(api).expect("Responses request");
        crate::responses_strict::strict_default(&mut chat, false, None);
        let tools = crate::tool_requests::validate_tools(chat.get("tools").unwrap()).expect("valid chat tools");
        if let Some(choice) = chat.get("tool_choice") {
            crate::tool_requests::validate_choice(choice, &tools).expect("valid chat choice");
        }
        tools
    }

    fn flat_name(tool: &Value) -> &str {
        tool.get("function").unwrap().get("name").unwrap().as_str().unwrap()
    }

    #[test]
    fn namespace_tools_flatten_and_echo_applied_strict_per_function() {
        let api = body(CODEX_TOOLS);
        let tools = flat_tools(&api);
        assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["mcp__codex_tui__read", "mcp__codex_tui__list"]);
        let read = tools[0].get("function").unwrap();
        assert!(read.get("description").unwrap().as_str().unwrap().contains("Read a file."));
        assert!(py_eq(
            read.get("parameters").unwrap(),
            &json(r#"{"type":"object","properties":{"path":{"type":"string"}}}"#)
        ));
        let rendered = crate::responses_strict::prompt_request(request(&tools), &api).render_tools.unwrap();
        assert!(matches!(rendered[0].get("function").unwrap().get("strict"), Some(Value::Bool(false))));
        assert!(rendered[1].get("function").unwrap().get("strict").is_none());

        let message = r#"{"tool_calls":[{"id":"call_1","function":{"name":"mcp__codex_tui__read","arguments":"{\"path\":\"a\"}"}},
            {"id":"call_2","function":{"name":"mcp__codex_tui__list","arguments":"{}"}}]}"#;
        let reply = reply_of(message, "tool_calls", &tools, &api);
        let group = &reply.get("tools").unwrap().as_list().unwrap()[0];
        assert!(group.get("strict").is_none());
        let members = group.get("tools").unwrap().as_list().unwrap();
        let output = reply.get("output").unwrap().as_list().unwrap();
        for (i, name) in ["read", "list"].iter().enumerate() {
            assert_eq!(members[i].get("name").and_then(Value::as_str), Some(*name));
            assert!(matches!(members[i].get("strict"), Some(Value::Bool(false))));
            assert_eq!(output[i].get("type").and_then(Value::as_str), Some("function_call"));
            assert_eq!(output[i].get("namespace").and_then(Value::as_str), Some("mcp__codex_tui"));
            assert_eq!(output[i].get("name").and_then(Value::as_str), Some(*name));
        }
    }

    #[test]
    fn namespace_call_round_trips_with_result_even_without_current_tools() {
        let api = body(CODEX_TOOLS);
        let message = r#"{"tool_calls":[{"id":"call_1","function":{"name":"mcp__codex_tui__read","arguments":"{\"path\":\"a\"}"}}]}"#;
        let reply = reply_of(message, "tool_calls", &flat_tools(&api), &api);
        let call = &reply.get("output").unwrap().as_list().unwrap()[0];
        assert_eq!(call.get("call_id").and_then(Value::as_str), Some("call_1"));
        assert_eq!(call.get("arguments").and_then(Value::as_str), Some(r#"{"path":"a"}"#));
        let input = json(&format!(
            r#"[{{"role":"user","content":"Read a"}}, {},
            {{"type":"function_call_output","call_id":"call_1","output":"file contents"}}]"#,
            dumps(call)
        ));
        for mut next in [api, body("{}")] {
            if let Value::Dict(next) = &mut next {
                next.insert("input".into(), input.clone());
            }
            let chat = chat_body(&next).unwrap();
            let messages = crate::tool_requests::chat_messages(chat.get("messages"), None, &mut vec![]).unwrap();
            let replay = &messages[1].get("tool_calls").unwrap().as_list().unwrap()[0];
            assert_eq!(flat_name(replay), "mcp__codex_tui__read");
            assert_eq!(replay.get("id").and_then(Value::as_str), Some("call_1"));
            assert_eq!(messages[2].get("tool_call_id").and_then(Value::as_str), Some("call_1"));
            assert_eq!(messages[2].get("content").and_then(Value::as_str), Some("file contents"));
        }
    }

    #[test]
    fn namespace_collisions_do_not_rename_plain_tools_or_confuse_dispatch() {
        let api = body(
            r#"{"tools":[
            {"type":"namespace","name":"a","tools":[{"type":"function","name":"read"},{"type":"function","name":"b__read"}]},
            {"type":"namespace","name":"a__b","tools":[{"type":"function","name":"read"}]},
            {"type":"function","name":"read","defer_loading":false},{"type":"function","name":"a__read"}],
            "tool_choice":{"type":"function","name":"a__read"}}"#,
        );
        let tools = flat_tools(&api);
        assert_eq!(flat_name(&tools[3]), "read");
        assert_eq!(flat_name(&tools[4]), "a__read");
        let calls: Vec<_> = tools
            .iter()
            .enumerate()
            .map(|(i, tool)| {
                format!(r#"{{"id":"call_{i}","function":{{"name":"{}","arguments":"{{}}"}}}}"#, flat_name(tool))
            })
            .collect();
        let reply = reply_of(&format!(r#"{{"tool_calls":[{}]}}"#, calls.join(",")), "tool_calls", &tools, &api);
        let identities: Vec<_> = reply
            .get("output")
            .unwrap()
            .as_list()
            .unwrap()
            .iter()
            .map(|item| (item.get("namespace").and_then(Value::as_str), item.get("name").unwrap().as_str().unwrap()))
            .collect();
        assert_eq!(
            identities,
            [(Some("a"), "read"), (Some("a"), "b__read"), (Some("a__b"), "read"), (None, "read"), (None, "a__read")]
        );
    }

    #[test]
    fn cached_web_search_does_not_shift_namespace_calls_or_strict_flags() {
        let api = body(
            r#"{"tools":[{"type":"web_search","external_web_access":false},
            {"type":"namespace","name":"files","tools":[{"type":"function","name":"read"}]},
            {"type":"function","name":"list","strict":false}]}"#,
        );
        let tools = flat_tools(&api);
        assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["files__read", "list"]);
        let rendered = crate::responses_strict::prompt_request(request(&tools), &api).render_tools.unwrap();
        assert!(rendered[0].get("function").unwrap().get("strict").is_none());
        assert!(matches!(rendered[1].get("function").unwrap().get("strict"), Some(Value::Bool(false))));
        let message = r#"{"tool_calls":[{"id":"call_1","function":{"name":"files__read","arguments":"{}"}}]}"#;
        let response = reply_of(message, "tool_calls", &tools, &api);
        assert_eq!(response.get("tools").unwrap().as_list().unwrap().len(), 2);
        let call = &response.get("output").unwrap().as_list().unwrap()[0];
        assert_eq!(call.get("namespace").and_then(Value::as_str), Some("files"));
        assert_eq!(call.get("name").and_then(Value::as_str), Some("read"));
    }

    #[test]
    fn live_configured_or_required_web_search_is_not_dropped() {
        for extra in [
            r#"{"tools":[{"type":"web_search","external_web_access":true}]}"#,
            r#"{"tools":[{"type":"web_search","external_web_access":false,"filters":{}}]}"#,
            r#"{"tools":[{"type":"web_search","external_web_access":false}],"tool_choice":"required"}"#,
            r#"{"tools":[{"type":"web_search","external_web_access":false}],"tool_choice":{"type":"web_search"}}"#,
        ] {
            let error = refused(extra);
            assert_eq!(error.status, 400);
            assert_eq!(error.param.as_deref(), Some("tools[0].type"));
            assert!(error.message.contains("web search"));
        }
    }

    #[test]
    fn a_deferred_tool_stays_in_the_prompt_like_any_other_tool() {
        for flag in ["true", "false", "null"] {
            let api = body(&format!(
                r#"{{"tools":[{{"type":"function","name":"list","defer_loading":{flag}}},
                {{"type":"namespace","name":"demo","tools":[{{"type":"function","name":"read","defer_loading":{flag}}}]}}]}}"#
            ));
            let tools = flat_tools(&api);
            assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["list", "demo__read"]);
            assert!(!dumps(&Value::List(tools)).contains("defer_loading"));
        }
    }

    const ALLOWED: &str = r#""tools":[{"type":"web_search","external_web_access":false},{"type":"function","name":"list"},
        {"type":"namespace","name":"files","tools":[{"type":"function","name":"read","strict":true,
            "parameters":{"type":"object","properties":{}}},{"type":"function","name":"write"}]},
        {"type":"function","name":"stat","strict":true,"parameters":{"type":"object","properties":{}}}]"#;

    #[test]
    fn allowed_tools_filter_the_chat_tools_and_keep_the_echo() {
        for mode in ["auto", "required"] {
            let api = body(&format!(
                r#"{{{ALLOWED},"tool_choice":{{"type":"allowed_tools","mode":"{mode}","tools":[
                {{"type":"function","name":"stat"}},{{"type":"function","namespace":"files","name":"read"}}]}}}}"#
            ));
            let chat = chat_body(&api).expect("a chat body");
            assert_eq!(chat.get("tool_choice").and_then(Value::as_str), Some(mode));
            let tools = flat_tools(&api);
            assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["files__read", "stat"], "the declared order");

            let message = r#"{"tool_calls":[{"id":"call_1","function":{"name":"files__read","arguments":"{}"}}]}"#;
            let reply = reply_of(message, "tool_calls", &tools, &api);
            let call = &reply.get("output").unwrap().as_list().unwrap()[0];
            assert_eq!(call.get("namespace").and_then(Value::as_str), Some("files"));
            assert_eq!(call.get("name").and_then(Value::as_str), Some("read"));
            assert!(py_eq(reply.get("tool_choice").unwrap(), api.get("tool_choice").unwrap()));
            // Every function of the request comes back, each with its own flag.
            let echoed = reply.get("tools").unwrap().as_list().unwrap();
            let strict = |tool: &Value| matches!(tool.get("strict"), Some(Value::Bool(true)));
            assert_eq!(echoed.len(), 3);
            assert_eq!((strict(&echoed[0]), strict(&echoed[2])), (false, true));
            let members = echoed[1].get("tools").unwrap().as_list().unwrap();
            assert_eq!(members.iter().map(strict).collect::<Vec<_>>(), [true, false]);
        }
    }

    #[test]
    fn allowed_tools_keep_the_client_strict_flags_out_of_the_prompt() {
        let api = body(
            r#"{"tools":[{"type":"function","name":"a"},{"type":"function","name":"b"},{"type":"function","name":"c","strict":false}],
            "tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"b"},{"type":"function","name":"c"}]}}"#,
        );
        let tools = flat_tools(&api);
        assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["b", "c"]);
        let rendered = crate::responses_strict::prompt_request(request(&tools), &api).render_tools.expect("tools");
        assert!(rendered[0].get("function").unwrap().get("strict").is_none());
        assert!(matches!(rendered[1].get("function").unwrap().get("strict"), Some(Value::Bool(false))));
    }

    #[test]
    fn allowed_tools_validates_non_selected_functions_before_filtering() {
        let good = r#"{"type":"function","name":"good","parameters":{"type":"object","properties":{}}}"#;
        let choice = r#""tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"good"}]}"#;
        for invalid in [
            r#"{"type":"function","name":"bad>name"}"#,
            r#"{"type":"function","name":"other","description":123}"#,
            r#"{"type":"function","name":"other","parameters":{"type":"string"}}"#,
            r#"{"type":"function","name":"other","strict":"yes"}"#,
            r#"{"type":"function","name":"dup"},{"type":"function","name":"dup"}"#,
            r#"{"type":"namespace","name":"ns","tools":[{"type":"function","name":"a"},{"type":"function","name":"b","description":123}]}"#,
        ] {
            let error = refused(&format!(r#"{{"tools":[{good},{invalid}],{choice}}}"#));
            assert_eq!((error.status, error.param.as_deref()), (400, Some("tools")), "{invalid}: {}", error.message);
        }
    }

    #[test]
    fn malformed_allowed_tools_are_refused_by_place() {
        for (choice, param) in [
            (r#""mode":"none","tools":[{"type":"function","name":"list"}]"#, "tool_choice.mode"),
            (r#""tools":[{"type":"function","name":"list"}]"#, "tool_choice.mode"),
            (r#""mode":"auto","tools":[]"#, "tool_choice.tools"),
            (r#""mode":"auto""#, "tool_choice.tools"),
            (r#""mode":"auto","tools":{"canary":1}"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":["canary"]"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":[{"type":"function","name":"canary"}]"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":[{"type":"function","name":"read"}]"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":[{"type":"function","namespace":"files","name":"list"}]"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":[{"type":"mcp","server_label":"canary"}]"#, "tool_choice.tools"),
            (r#""mode":"auto","tools":[{"type":"function","name":"list"}],"canary":1"#, "tool_choice"),
        ] {
            let error = refused(&format!(r#"{{{ALLOWED},"tool_choice":{{"type":"allowed_tools",{choice}}}}}"#));
            assert_eq!((error.status, error.param.as_deref()), (400, Some(param)), "{choice}: {}", error.message);
            assert!(!error.message.contains("canary"), "{}", error.message);
        }
        let none = refused(r#"{"tool_choice":{"type":"allowed_tools","mode":"auto","tools":[{"type":"function","name":"list"}]}}"#);
        assert_eq!(none.param.as_deref(), Some("tool_choice.tools"));
    }

    #[test]
    fn dotted_names_and_256_tools_reach_chat() {
        let name = format!("mcp.{}", "x".repeat(124));
        let members: Vec<String> = (0..255).map(|i| format!(r#"{{"type":"function","name":"t.{i}"}}"#)).collect();
        let api = |extra: &str| body(&format!(
            r#"{{"tools":[{{"type":"function","name":"{name}"}},{{"type":"namespace","name":"{name}","tools":[{}{extra}]}}]}}"#, members.join(",")
        ));
        let tools = flat_tools(&api(""));
        assert_eq!(tools.len(), 256);
        assert!(tools.iter().all(|tool| flat_name(tool).len() <= 128));
        let error = chat_body(&api(r#",{"type":"function","name":"one-more"}"#)).unwrap_err();
        assert_eq!(error.message, "tools must be a list of at most 256 functions.");
    }

    #[test]
    fn namespace_long_names_fit_chat_and_do_not_collide() {
        let prefix = "m".repeat(128);
        let api = body(&format!(
            r#"{{"tools":[{{"type":"namespace","name":"{prefix}","tools":[
            {{"type":"function","name":"read"}},{{"type":"function","name":"list"}}]}}]}}"#
        ));
        let tools = flat_tools(&api);
        assert_eq!(tools.len(), 2);
        assert_ne!(flat_name(&tools[0]), flat_name(&tools[1]));
    }

    #[test]
    fn namespace_stream_uses_the_wire_identity_from_added_to_completed() {
        let api = body(CODEX_TOOLS);
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&flat_tools(&api)), &api, Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"mcp__codex_tui__list","arguments":"{"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]},"finish_reason":"tool_calls"}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(text), &view()).unwrap();
        }
        sink.done(&mut wire, &view()).unwrap();
        let pairs = events(&out);
        let event = |kind: &str| &pairs.iter().find(|(name, _)| name == kind).unwrap().1;
        let added = event("response.output_item.added").get("item").unwrap();
        let done = event("response.output_item.done").get("item").unwrap();
        let args = event("response.function_call_arguments.done");
        assert_eq!(args.get("name").and_then(Value::as_str), Some("list"));
        assert_eq!(args.get("arguments").and_then(Value::as_str), Some("{}"));
        for item in [added, done] {
            assert_eq!(item.get("namespace").and_then(Value::as_str), Some("mcp__codex_tui"));
            assert_eq!(item.get("name").and_then(Value::as_str), Some("list"));
            assert_eq!(item.get("call_id").and_then(Value::as_str), Some("call_1"));
            assert!(py_eq(item.get("id").unwrap(), args.get("item_id").unwrap()));
        }
        let completed = event("response.completed").get("response").unwrap();
        assert!(py_eq(done, &completed.get("output").unwrap().as_list().unwrap()[0]));
    }

    #[test]
    fn namespace_invalid_members_report_their_path_without_echoing_values() {
        for (tool, path) in [
            (r#"{"type":"namespace","tools":[]}"#, "tools[0].name"),
            (r#"{"type":"namespace","name":"demo","tools":[]}"#, "tools[0].tools"),
            (
                r#"{"type":"namespace","name":"demo","tools":[{"type":"custom","name":"canary"}]}"#,
                "tools[0].tools[0].type",
            ),
            (r#"{"type":"namespace","name":"demo","tools":[{"type":"namespace"}]}"#, "tools[0].tools[0].type"),
            (
                r#"{"type":"namespace","name":"demo","tools":[{"type":"function","name":"canary!"}]}"#,
                "tools[0].tools[0].name",
            ),
            (
                r#"{"type":"namespace","name":"demo","tools":[{"type":"function","name":"read","defer_loading":1}]}"#,
                "tools[0].tools[0].defer_loading",
            ),
            (r#"{"type":"function","name":"read","defer_loading":"true"}"#, "tools[0].defer_loading"),
            (r#"{"type":"tool_search"}"#, "tools[0].type"),
            (r#"{"type":"local_shell"}"#, "tools[0].type"),
        ] {
            let error = refused(&format!(r#"{{"tools":[{tool}]}}"#));
            assert_eq!(error.status, 400);
            assert_eq!(error.param.as_deref(), Some(path));
            assert!(error.message.contains(path) && !error.message.contains("canary"));
        }
        let error = refused(
            r#"{"input":[{"type":"function_call","namespace":[],"call_id":"c","name":"read","arguments":"{}"}]}"#,
        );
        assert_eq!(error.param.as_deref(), Some("input[0].namespace"));
    }

    #[test]
    fn test_stream_text_events() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in ["Hel", "lo"] {
            let delta =
                format!(r#"{{"choices": [{{"index": 0, "delta": {{"content": "{text}"}}, "finish_reason": null}}]}}"#);
            sink.chunk(&mut wire, &chunk(&delta), &view()).expect("chunk");
        }
        sink.chunk(&mut wire, &chunk(r#"{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}"#), &view())
            .expect("chunk");
        sink.chunk(&mut wire, &usage_chunk(1, 3, 0), &view()).expect("usage");
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        let names: Vec<&str> = pairs.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed"
            ]
        );
        for (i, (name, data)) in pairs.iter().enumerate() {
            assert_eq!(data.get("type").and_then(Value::as_str), Some(name.as_str()));
            assert!(matches!(data.get("sequence_number"), Some(Value::Int(n)) if *n == i as i64));
        }
        let first = pairs[0].1.get("response").expect("response");
        assert_eq!(first.get("status").and_then(Value::as_str), Some("in_progress"));
        assert_eq!(pairs[6].1.get("text").and_then(Value::as_str), Some("Hello"));
        let delta = pairs[4].1.as_dict().expect("dict");
        let keys: Vec<&str> = delta.keys().map(String::as_str).collect();
        assert_eq!(keys, ["type", "sequence_number", "item_id", "output_index", "content_index", "delta", "logprobs"]);
        let last = pairs[9].1.get("response").expect("response");
        let text = last
            .get("output")
            .and_then(|o| o.as_list()?.first()?.get("content")?.as_list()?.first()?.get("text").cloned());
        assert_eq!(text.as_ref().and_then(Value::as_str), Some("Hello"));
        assert!(matches!(last.get("usage").and_then(|u| u.get("output_tokens")), Some(Value::Int(3))));
    }

    #[test]
    fn test_stream_reasoning_then_call() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        let chunks = [
            r#"{"choices": [{"index": 0, "delta": {"reasoning_content": "Plan."}, "finish_reason": null}]}"#,
            r#"{"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "add", "arguments": ""}}]}, "finish_reason": null}]}"#,
            r#"{"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\": 17"}}]},
                "finish_reason": null}]}"#,
            r#"{"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ", \"b\": 25}"}}]},
                "finish_reason": "tool_calls"}]}"#,
        ];
        for text in chunks {
            sink.chunk(&mut wire, &chunk(text), &view()).expect("chunk");
        }
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        let added: Vec<_> = pairs
            .iter()
            .filter(|(name, _)| name == "response.output_item.added")
            .map(|(_, data)| data.get("item").and_then(|i| i.get("type")).and_then(Value::as_str).map(str::to_string))
            .collect();
        assert_eq!(added, [Some("reasoning".to_string()), Some("function_call".to_string())]);
        let arguments: String = pairs
            .iter()
            .filter(|(name, _)| name == "response.function_call_arguments.delta")
            .filter_map(|(_, data)| data.get("delta").and_then(Value::as_str))
            .collect();
        assert_eq!(arguments, r#"{"a": 17, "b": 25}"#);
        let done = pairs.iter().find(|(name, _)| name == "response.function_call_arguments.done").expect("done");
        assert_eq!(done.1.get("arguments").and_then(Value::as_str), Some(r#"{"a": 17, "b": 25}"#));
        let (name, last) = pairs.last().expect("events");
        assert_eq!(name, "response.completed");
        let kinds: Vec<_> = last
            .get("response")
            .and_then(|r| r.get("output"))
            .and_then(Value::as_list)
            .expect("output")
            .iter()
            .map(|item| item.get("type").and_then(Value::as_str).map(str::to_string))
            .collect();
        assert_eq!(kinds, [Some("reasoning".to_string()), Some("function_call".to_string())]);
    }

    #[test]
    fn a_truncated_call_is_not_a_completed_item_when_fallback_text_starts() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"file\":\"cut"}}]}}]}"#,
            r#"{"choices":[{"delta":{"content":"<tool_call>partial"}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(text), &view()).unwrap();
        }
        sink.done(&mut wire, &view()).unwrap();
        let stream = events(&out);
        let call = stream.iter().find(|(kind, _)| kind == "response.output_item.done").unwrap().1.get("item").unwrap();
        assert_eq!(call.get("type").and_then(Value::as_str), Some("function_call"));
        assert_eq!(call.get("status").and_then(Value::as_str), Some("incomplete"));
        let output = stream.last().unwrap().1.get("response").unwrap().get("output").unwrap().as_list().unwrap();
        assert!(py_eq(&output[0], call));
    }

    #[test]
    fn test_stream_incomplete() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices": [{"index": 0, "delta": {"content": "ab"}, "finish_reason": "length"}]}"#),
            &view(),
        )
        .expect("chunk");
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        let (name, data) = pairs.last().expect("events");
        assert_eq!(name, "response.incomplete");
        let details = data.get("response").and_then(|r| r.get("incomplete_details")).expect("details");
        assert_eq!(dumps(details), r#"{"reason": "max_output_tokens"}"#);
    }

    #[test]
    fn test_stream_error_after_start() {
        let adapter = adapter();
        let (mut wire, out) = wire();
        let mut sink = adapter.sink(&request(&[]), &body(r#"{"stream": true}"#));
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices": [{"index": 0, "delta": {"content": "a"}, "finish_reason": null}]}"#),
            &view(),
        )
        .expect("chunk");
        let error = ApiError::status("The engine request failed.", 503);
        adapter.stream_error(&mut wire, &error).expect("error event");
        let pairs = events(&out);
        let (name, data) = pairs.last().expect("events");
        assert_eq!(name, "error");
        assert_eq!(
            dumps(data),
            r#"{"type": "error", "code": "server_error", "message": "The engine request failed.", "param": null, "sequence_number": 5}"#
        );
    }

    #[test]
    fn test_state_fields_are_refused_by_name() {
        for (field, value) in [
            ("previous_response_id", r#""resp_1""#),
            ("store", "true"),
            ("conversation", r#""conv_1""#),
            ("background", "true"),
        ] {
            let error = refused(&format!(r#"{{"{field}": {value}}}"#));
            assert_eq!(error.param.as_deref(), Some(field));
            assert!(error.message.contains(field));
        }
    }

    #[test]
    fn test_accepted_fields() {
        for extra in [
            r#"{"store": false}"#,
            r#"{"store": 0}"#,
            r#"{"previous_response_id": null}"#,
            r#"{"metadata": {"k": "v"}}"#,
            r#"{"user": "u"}"#,
            r#"{"safety_identifier": "s"}"#,
            r#"{"prompt_cache_key": "k"}"#,
            r#"{"service_tier": "auto"}"#,
            r#"{"truncation": "disabled"}"#,
            r#"{"include": ["reasoning.encrypted_content"]}"#,
            r#"{"text": {"format": {"type": "text"}}}"#,
            r#"{"stream_options": {"include_obfuscation": false}}"#,
            r#"{"parallel_tool_calls": true}"#,
            r#"{"top_logprobs": 0.0}"#,
        ] {
            assert!(chat_body(&body(extra)).is_ok(), "{extra}");
        }
    }

    #[test]
    fn test_unsupported_fields_are_refused_by_name() {
        for (extra, param) in [
            (r#"{"text": {"format": {"type": "grammar"}}}"#, "text.format"),
            (r#"{"text": {"verbosity": "max"}}"#, "text"),
            (r#"{"truncation": "auto"}"#, "truncation"),
            (r#"{"include": ["message.output_text.logprobs"]}"#, "include"),
            (r#"{"top_logprobs": 3}"#, "top_logprobs"),
            (r#"{"tools": [{"type": "web_search"}]}"#, "tools[0].type"),
            (r#"{"max_tool_calls": 2}"#, "max_tool_calls"),
            (r#"{"prompt": {"id": "p"}}"#, "prompt"),
            (r#"{"frequency": 1}"#, "frequency"),
        ] {
            let error = refused(extra);
            assert_eq!(error.param.as_deref(), Some(param), "{extra}");
            assert!(error.message.contains(param), "{extra}");
        }
        assert_eq!(refused(r#"{"zeta": 1, "alpha": 2}"#).message, "alpha is not supported by /v1/responses.");
    }

    #[test]
    fn test_unsupported_items_are_refused_by_place() {
        for (item, place, kind) in [
            (r#"{"type": "item_reference", "id": "x"}"#, "input[0].type", "item_reference"),
            (r#"{"type": "web_search_call", "id": "x"}"#, "input[0].type", "web_search_call"),
            (
                r#"{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}"#,
                "input[0].content[0].type",
                "input_file",
            ),
        ] {
            let error = refused(&format!(r#"{{"input": [{item}, {{"role": "user", "content": "hi"}}]}}"#));
            assert_eq!(error.param.as_deref(), Some(place));
            assert!(error.message.contains(place) && !error.message.contains(kind));
        }
    }

    #[test]
    fn test_malformed_discriminators_are_a_400() {
        for value in ["[]", "{}", "1"] {
            for (extra, param) in [
                (format!(r#"{{"include": [{value}]}}"#), "include"),
                (format!(r#"{{"include": ["reasoning.encrypted_content", {value}]}}"#), "include"),
                (format!(r#"{{"input": [{{"type": {value}}}]}}"#), "input[0].type"),
                (
                    format!(r#"{{"input": [{{"role": "user", "content": [{{"type": {value}, "text": "x"}}]}}]}}"#),
                    "input[0].content[0].type",
                ),
                (
                    format!(
                        r#"{{"input": [{{"type": "function_call_output", "call_id": "c", "output": [{{"type": {value}}}]}}]}}"#
                    ),
                    "input[0].output[0].type",
                ),
                (format!(r#"{{"tools": [{{"type": {value}}}]}}"#), "tools[0].type"),
            ] {
                let error = refused(&extra);
                assert_eq!(
                    (error.param.as_deref(), error.status, error.kind.is_none()),
                    (Some(param), 400, true),
                    "{extra}"
                );
                assert!(dumps(&error_body(&error)).contains(r#""type": "invalid_request_error""#));
            }
        }
    }

    #[test]
    fn test_errors_name_the_place_and_never_echo_the_value() {
        let canary = "canary_request_content";
        for (extra, place) in [
            (format!(r#"{{"input": [{{"type": "{canary}"}}]}}"#), "input[0].type"),
            (format!(r#"{{"input": [{{"type": "{}"}}]}}"#, canary.to_uppercase()), "input[0].type"),
            (
                format!(r#"{{"input": [{{"role": "user", "content": [{{"type": "{canary}", "text": "x"}}]}}]}}"#),
                "input[0].content[0].type",
            ),
            (
                format!(
                    r#"{{"input": [{{"type": "function_call_output", "call_id": "c", "output": [{{"type": "{canary}"}}]}}]}}"#
                ),
                "input[0].output[0].type",
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": "Q"}}, {{"type": "message", "role": "assistant", "content": [{{"type": "{canary}"}}]}}]}}"#
                ),
                "input[1].content[0].type",
            ),
            (format!(r#"{{"tools": [{{"type": "{canary}"}}]}}"#), "tools[0].type"),
            (format!(r#"{{"include": ["{canary}"]}}"#), "include"),
        ] {
            let error = refused(&extra);
            let text = dumps(&error_body(&error)).to_lowercase();
            assert!(error.message.contains(place) && !text.contains(canary), "{extra}");
        }
    }

    #[test]
    fn test_error_body_keeps_the_openai_form_for_an_auth_error() {
        let mut error = ApiError::status("A valid API key is required.", 401);
        error.kind = Some("authentication_error".into());
        assert_eq!(
            dumps(&error_body(&error)),
            r#"{"error": {"message": "A valid API key is required.", "type": "authentication_error", "param": null, "code": null}}"#
        );
        let failure = ApiError::status("The server could not process the request.", 500);
        assert!(dumps(&error_body(&failure)).contains(r#""type": "server_error""#));
    }

    fn messages(responses: &str) -> String {
        let chat = chat_body(&json(responses)).expect("a chat body");
        dumps(&chat)
    }

    /// test_the_prompt_and_request_equal_the_chat_path: the chat body of each corpus case.
    #[test]
    fn test_corpus_maps_to_the_chat_body() {
        let add = r#"{"type": "function", "name": "add", "description": "Add.", "parameters": {"type": "object"}}"#;
        let add_chat = r#"{"type": "function", "function": {"name": "add", "description": "Add.", "parameters": {"type": "object"}}}"#;
        let call = r#"{"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{}"}}"#;
        let think = |text: &str| {
            format!(
                r#"{{"type": "reasoning", "summary": [], "content": [{{"type": "reasoning_text", "text": "{text}"}}]}}"#
            )
        };
        let cases: Vec<(String, String)> = vec![
            (r#"{"input": "Hi"}"#.into(), r#"{"messages": [{"role": "user", "content": "Hi"}]}"#.into()),
            (
                r#"{"instructions": "A.", "input": [{"role": "developer", "content": "B."},
                   {"role": "system", "content": [{"type": "input_text", "text": "C."}]}, {"role": "user", "content": "Hi"}]}"#
                    .into(),
                r#"{"messages": [{"role": "system", "content": "A.\n\nB.\n\nC."}, {"role": "user", "content": "Hi"}]}"#.into(),
            ),
            (
                r#"{"input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "One. "},
                   {"type": "input_image", "image_url": "data:x"}]}]}"#
                    .into(),
                r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "One. "}, {"type": "image_url", "image_url": {"url": "data:x"}}]}]}"#
                    .into(),
            ),
            (
                format!(
                    r#"{{"tools": [{add}], "input": [{{"role": "user", "content": "Add"}}, {},
                       {{"type": "message", "role": "assistant", "content": [{{"type": "output_text", "text": "Calling."}}]}},
                       {{"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "add", "arguments": "{{}}"}},
                       {{"type": "function_call_output", "call_id": "call_1", "output": "3"}}]}}"#,
                    think("Use add.")
                ),
                format!(
                    r#"{{"messages": [{{"role": "user", "content": "Add"}}, {{"role": "assistant", "content": "Calling.", "reasoning_content": "Use add.", "tool_calls": [{call}]}}, {{"role": "tool", "tool_call_id": "call_1", "content": "3"}}], "tools": [{add_chat}]}}"#
                ),
            ),
            (
                format!(
                    r#"{{"tools": [{add}], "input": [{{"role": "user", "content": "Add"}},
                       {{"type": "function_call", "call_id": "call_1", "name": "add", "arguments": "{{}}"}},
                       {{"type": "function_call_output", "call_id": "call_1", "output": [{{"type": "input_text", "text": "3"}}]}}]}}"#
                ),
                format!(
                    r#"{{"messages": [{{"role": "user", "content": "Add"}}, {{"role": "assistant", "content": null, "tool_calls": [{call}]}}, {{"role": "tool", "tool_call_id": "call_1", "content": [{{"type": "text", "text": "3"}}]}}], "tools": [{add_chat}]}}"#
                ),
            ),
            (
                format!(r#"{{"tools": [{add}], "tool_choice": {{"type": "function", "name": "add"}}, "parallel_tool_calls": false, "input": "Hi"}}"#),
                format!(
                    r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "parallel_tool_calls": false, "tools": [{add_chat}], "tool_choice": {{"type": "function", "function": {{"name": "add"}}}}}}"#
                ),
            ),
            (
                r#"{"reasoning": {"effort": "none"}, "input": "Hi", "stream": true}"#.into(),
                r#"{"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none", "stream": true, "stream_options": {"include_usage": true}}"#
                    .into(),
            ),
            (
                format!(r#"{{"input": [{{"role": "user", "content": "Q"}}, {}, {{"role": "user", "content": "Continue"}}]}}"#, think("Think.")),
                r#"{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "reasoning_content": "Think."}, {"role": "user", "content": "Continue"}]}"#
                    .into(),
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": "Q"}}, {}, {{"role": "user", "content": "Q2"}}, {},
                       {{"type": "message", "role": "assistant", "content": [{{"type": "output_text", "text": "A"}}]}}]}}"#,
                    think("R1"),
                    think("R2")
                ),
                r#"{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "reasoning_content": "R1"}, {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A", "reasoning_content": "R2"}]}"#
                    .into(),
            ),
            (
                format!(r#"{{"input": [{{"role": "user", "content": "Q"}}, {}]}}"#, think("Think.")),
                r#"{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "reasoning_content": "Think."}]}"#
                    .into(),
            ),
            (
                format!(
                    r#"{{"input": [{{"role": "user", "content": "Add"}},
                       {{"type": "message", "role": "assistant", "content": [{{"type": "output_text", "text": "Calling."}}]}}, {},
                       {{"type": "function_call", "call_id": "call_1", "name": "add", "arguments": "{{}}"}}]}}"#,
                    think("Use add.")
                ),
                format!(
                    r#"{{"messages": [{{"role": "user", "content": "Add"}}, {{"role": "assistant", "content": "Calling."}}, {{"role": "assistant", "content": null, "reasoning_content": "Use add.", "tool_calls": [{call}]}}]}}"#
                ),
            ),
        ];
        for (responses, chat) in cases {
            assert_eq!(messages(&responses), chat, "{responses}");
        }
    }

    #[test]
    fn test_reasoning_before_a_tool_result_is_refused() {
        let error = refused(
            r#"{"input": [{"role": "user", "content": "Add"},
                {"type": "function_call", "call_id": "c", "name": "add", "arguments": "{}"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Wait."}]},
                {"type": "function_call_output", "call_id": "c", "output": "3"}]}"#,
        );
        assert_eq!(
            error.message,
            "input[3]: a function_call_output cannot follow a reasoning item. Put the reasoning item before its function_call."
        );
    }

    #[test]
    fn text_verbosity_is_accepted_and_echoed() {
        let message = r#"{"content": "Hi"}"#;
        let text = |extra: &str| {
            let api = body(extra);
            chat_body(&api).expect("a chat body");
            dumps(reply_of(message, "stop", &[], &api).get("text").expect("text"))
        };
        for verbosity in ["low", "medium", "high"] {
            assert_eq!(
                text(&format!(r#"{{"text": {{"verbosity": "{verbosity}"}}}}"#)),
                format!(r#"{{"format": {{"type": "text"}}, "verbosity": "{verbosity}"}}"#)
            );
        }
        for absent in [r#"{"text": {"verbosity": null}}"#, r#"{"text": null}"#, "{}"] {
            assert_eq!(text(absent), r#"{"format": {"type": "text"}}"#);
        }
        for verbosity in [r#""max""#, r#""""#, "1", "true", "[]"] {
            let error = refused(&format!(r#"{{"text": {{"verbosity": {verbosity}}}}}"#));
            assert_eq!(error.param.as_deref(), Some("text"));
            assert_eq!(error.message, "text supports format and verbosity low, medium, or high only.");
        }
    }

    #[test]
    fn a_late_system_message_keeps_its_place() {
        assert_eq!(
            messages(
                r#"{"instructions": "A.", "input": [{"role": "developer", "content": "B."}, {"role": "user", "content": "Hi"},
                    {"role": "developer", "content": "C."}, {"role": "system", "content": [{"type": "input_text", "text": "D."}]},
                    {"role": "user", "content": "Go"}]}"#
            ),
            r#"{"messages": [{"role": "system", "content": "A.\n\nB."}, {"role": "user", "content": "Hi"}, {"role": "system", "content": "C."}, {"role": "system", "content": "D."}, {"role": "user", "content": "Go"}]}"#
        );
    }

    #[test]
    fn test_text_format_maps_to_response_format() {
        let chat = chat_body(&body(
            r#"{"text": {"format": {"type": "json_schema", "strict": null, "name": "a", "description": null, "schema": {}}}}"#,
        ))
        .expect("a chat body");
        assert_eq!(
            dumps(chat.get("response_format").expect("format")),
            r#"{"type": "json_schema", "json_schema": {"name": "a", "schema": {}}}"#
        );
        assert_eq!(
            refused(r#"{"text": {"format": {"type": "text", "x": 1}}}"#).message,
            "text.format text takes no other field."
        );
        assert_eq!(
            refused(r#"{"text": {"format": 5}}"#).message,
            "text.format type must be text, json_object, json_schema, or triggered_suffix."
        );
    }

    #[test]
    fn triggered_suffix_rejects_oversize_input_before_copying_to_chat() {
        let choices = vec![Value::str("X"); 4096];
        let format = dict! {"type" => "triggered_suffix", "trigger" => "Result: ", "choices" => choices};
        let request = Value::Dict(dict! {"input" => "Review", "text" => dict! {"format" => format}});
        let Err(error) = chat_body(&request) else { panic!("oversize list reached the chat body") };
        assert_eq!((error.status, error.param.as_deref()), (400, Some(FORMAT_FIELD)));
        assert!(error.message.contains("choices"));
    }

    #[test]
    fn test_the_module_names_the_path() {
        assert_eq!(PATH, "/v1/responses");
        assert_eq!(crate::handler::adapter_for(PATH).map(|a| a.format_field()), Some(FORMAT_FIELD));
    }

    #[test]
    fn test_error_body_and_stream_error_preserve_codes_and_rate_limit() {
        let ctx = ApiError::param("too long", "max_tokens").with_code("context_length");
        assert_eq!(
            error_body(&ctx).get("error").and_then(|e| e.get("code")).and_then(Value::as_str),
            Some("context_length_exceeded")
        );
        let kw = ApiError::param("bad keyword", "text.format").with_code("constraint_keyword");
        assert_eq!(
            error_body(&kw).get("error").and_then(|e| e.get("code")).and_then(Value::as_str),
            Some("constraint_keyword")
        );
        let rate = ApiError::status("too many", 429);
        let rate_err = error_body(&rate);
        assert_eq!(rate_err.get("error").and_then(|e| e.get("type")).and_then(Value::as_str), Some("rate_limit_error"));
        assert_eq!(
            rate_err.get("error").and_then(|e| e.get("code")).and_then(Value::as_str),
            Some("rate_limit_exceeded")
        );
        let (mut wire, out) = wire();
        stream_error(&mut wire, &ctx, &AtomicI64::new(3)).expect("stream error");
        let pairs = events(&out);
        assert_eq!(pairs[0].1.get("code").and_then(Value::as_str), Some("context_length_exceeded"));
        assert!(matches!(pairs[0].1.get("sequence_number"), Some(Value::Int(3))));
    }

    #[test]
    fn test_disc06_tool_choice_null_top_level_reasoning_effort_and_metadata_validation() {
        // Non-object metadata is rejected cleanly with 400.
        for bad in [r#""text""#, "[1, 2]", "42", "true"] {
            let err = refused(&format!(r#"{{"metadata": {bad}}}"#));
            assert_eq!((err.status, err.param.as_deref()), (400, Some("metadata")), "{bad}");
        }
        assert!(chat_body(&body(r#"{"metadata": null}"#)).is_ok());

        // tool_choice: null echoes "auto", top-level reasoning_effort echoes in reasoning.effort.
        let raw = body(r#"{"tool_choice": null, "reasoning_effort": "high", "metadata": {"k": "v"}}"#);
        assert!(chat_body(&raw).is_ok());
        let mut sink = ResponsesSink::new(&request(&[]), &raw, Arc::new(AtomicI64::new(0)));
        let chat_reply = json(
            r#"{"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}"#,
        );
        let resp = sink.reply(&chat_reply, &view());
        assert_eq!(resp.get("tool_choice").and_then(Value::as_str), Some("auto"));
        assert_eq!(resp.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str), Some("high"));
        assert_eq!(resp.get("metadata").and_then(|m| m.get("k")).and_then(Value::as_str), Some("v"));
    }

    #[test]
    fn ttts_h3_named_tool_choice_selects_namespaced_tool_by_qualified_name() {
        let api = body(
            r#"{"tools":[{"type":"namespace","name":"fs","tools":[{"type":"function","name":"read"}]}],
            "tool_choice":{"type":"function","name":"fs__read"}}"#,
        );
        let tools = flat_tools(&api);
        assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["fs__read"]);
        let chat = chat_body(&api).expect("chat body");
        assert_eq!(
            dumps(chat.get("tool_choice").expect("tool_choice")),
            r#"{"type": "function", "function": {"name": "fs__read"}}"#
        );
    }

    #[test]
    fn ttts_h3_named_tool_choice_accepts_explicit_namespace_and_disambiguates_collisions() {
        let api = body(
            r#"{"tools":[{"type":"namespace","name":"fs","tools":[{"type":"function","name":"read"}]}],
            "tool_choice":{"type":"function","namespace":"fs","name":"read"}}"#,
        );
        let tools = flat_tools(&api);
        assert_eq!(tools.iter().map(flat_name).collect::<Vec<_>>(), ["fs__read"]);
        let chat = chat_body(&api).expect("chat body");
        assert_eq!(
            dumps(chat.get("tool_choice").expect("tool_choice")),
            r#"{"type": "function", "function": {"name": "fs__read"}}"#
        );

        // When both a plain tool `a__read` and a namespaced tool `(a, read)` exist, explicit namespace
        // resolves to the namespaced alias (`a__read__1`) while plain name resolves to `a__read`.
        let colliding_ns = body(
            r#"{"tools":[
                {"type":"namespace","name":"a","tools":[{"type":"function","name":"read"}]},
                {"type":"function","name":"a__read"}
            ],"tool_choice":{"type":"function","namespace":"a","name":"read"}}"#,
        );
        let ns_tools = flat_tools(&colliding_ns);
        let ns_chat = chat_body(&colliding_ns).expect("colliding namespace choice");
        assert_eq!(flat_name(&ns_tools[0]), "a__read__1");
        assert_eq!(flat_name(&ns_tools[1]), "a__read");
        assert_eq!(
            dumps(ns_chat.get("tool_choice").expect("tool_choice")),
            r#"{"type": "function", "function": {"name": "a__read__1"}}"#
        );

        // Long >64-byte namespaces truncate consistently between chat_tools and chat_choice.
        let prefix = "m".repeat(64);
        let long_api = body(&format!(
            r#"{{"tools":[{{"type":"namespace","name":"{prefix}","tools":[{{"type":"function","name":"read"}}]}}],
            "tool_choice":{{"type":"function","namespace":"{prefix}","name":"read"}}}}"#
        ));
        let long_tools = flat_tools(&long_api);
        let long_chat = chat_body(&long_api).expect("long namespace choice");
        assert_eq!(
            long_chat.get("tool_choice").and_then(|c| c.get("function")).and_then(|f| f.get("name")).and_then(Value::as_str),
            Some(flat_name(&long_tools[0]))
        );

        // Unadvertised (namespace, name) must not collide with an advertised plain tool of the same joined name.
        let unadvertised = body(
            r#"{"tools":[{"type":"function","name":"fs__missing"}],
            "tool_choice":{"type":"function","namespace":"fs","name":"missing"}}"#,
        );
        let chat = chat_body(&unadvertised).expect("chat body builds before validate_choice");
        let tools = crate::tool_requests::validate_tools(chat.get("tools").unwrap()).unwrap();
        assert!(crate::tool_requests::validate_choice(chat.get("tool_choice").unwrap(), &tools).is_err());

        // Invalid namespace reports tool_choice.namespace without echoing the value.
        let err = refused(r#"{"tool_choice":{"type":"function","namespace":"canary!","name":"read"}}"#);
        assert_eq!(err.status, 400);
        assert_eq!(err.param.as_deref(), Some("tool_choice.namespace"));
        assert!(!err.message.contains("canary"));
    }

    #[test]
    fn chat_tools_enforces_max_tools_for_direct_and_namespaced_tools() {
        let make_fn = |i: usize| format!(r#"{{"type":"function","name":"f{i}"}}"#);
        let direct_256 = (0..256).map(make_fn).collect::<Vec<_>>().join(",");
        let ok_direct = body(&format!(r#"{{"tools":[{direct_256}]}}"#));
        assert_eq!(flat_tools(&ok_direct).len(), 256);

        // Omitted cached web_search does not consume one of the 256 tool slots.
        let ok_with_search = body(&format!(
            r#"{{"tools":[{{"type":"web_search","external_web_access":false}},{direct_256}]}}"#
        ));
        assert_eq!(flat_tools(&ok_with_search).len(), 256);

        // 257 direct tools fail fast in chat_tools with HTTP 400.
        let direct_257 = (0..257).map(make_fn).collect::<Vec<_>>().join(",");
        let err = refused(&format!(r#"{{"tools":[{direct_257}]}}"#));
        assert_eq!((err.status, err.param.as_deref()), (400, Some("tools")));
        assert!(err.message.contains("256"), "{}", err.message);

        // Flattened namespace members count toward the 256 limit as they accumulate.
        let ns_257 = format!(r#"{{"tools":[{{"type":"namespace","name":"ns","tools":[{direct_257}]}}]}}"#);
        let err = refused(&ns_257);
        assert_eq!((err.status, err.param.as_deref()), (400, Some("tools")));
        assert!(err.message.contains("256"), "{}", err.message);

        // Mixed direct + namespace: 200 + 56 passes, 200 + 57 fails with HTTP 400.
        let direct_200 = (0..200).map(make_fn).collect::<Vec<_>>().join(",");
        let members_56 = (0..56).map(|i| format!(r#"{{"type":"function","name":"m{i}"}}"#)).collect::<Vec<_>>().join(",");
        let members_57 = (0..57).map(|i| format!(r#"{{"type":"function","name":"m{i}"}}"#)).collect::<Vec<_>>().join(",");
        let ok_mixed = body(&format!(
            r#"{{"tools":[{direct_200},{{"type":"namespace","name":"ns","tools":[{members_56}]}}]}}"#
        ));
        assert_eq!(flat_tools(&ok_mixed).len(), 256);
        let err = refused(&format!(
            r#"{{"tools":[{direct_200},{{"type":"namespace","name":"ns","tools":[{members_57}]}}]}}"#
        ));
        assert_eq!((err.status, err.param.as_deref()), (400, Some("tools")));
    }

    #[test]
    fn history_add_many_assistant_messages_after_function_call_stays_linear_and_exact() {
        const COUNT: usize = 20_000;
        let texts: Vec<String> = (0..COUNT).map(|i| format!("{i:064}")).collect();
        let call = json(r#"{"type":"function_call","call_id":"c","name":"f","arguments":"{}"}"#);
        let assistant = |content: Value| Value::Dict(dict! {"role" => "assistant", "content" => content});
        let part = |text: &str| Value::Dict(dict! {"type" => "output_text", "text" => text});
        for parts in [false, true] {
            for before in ["", "Before."] {
                let mut items = vec![call.clone()];
                if !before.is_empty() {
                    items.insert(0, assistant(Value::str(before)));
                }
                items.extend(texts.iter().map(|text| {
                    let (left, right) = text.split_at(40);
                    assistant(if parts { Value::List(vec![part(left), part(right)]) } else { Value::str(text) })
                }));
                let expected = format!("{before}{}", texts.concat());
                assert_eq!(expected.len(), before.len() + 1_280_000);

                let (mut history, mut system, mut names) = (History::default(), vec![], ToolNames::default());
                let (mut buffer, mut moves) = (None, 0);
                for (i, item) in items.iter().enumerate() {
                    history.add(item, i, &mut system, &mut names).expect("a valid item");
                    if let Some(Value::Str(text)) = history.messages[0].get("content") {
                        let now = Some((text.as_ptr(), text.capacity()));
                        moves += usize::from(std::mem::replace(&mut buffer, now) != now);
                    }
                    // Each move copies the whole text. Doubling needs about 20 moves for this length.
                    assert!(moves <= 32, "item {i} moved the text again");
                }
                assert_eq!(history.messages.len(), 1);
                let content = history.messages[0].get("content").and_then(Value::as_str);
                assert!(content == Some(expected.as_str()), "parts {parts}, before {before:?}");

                let request = Value::Dict(dict! {"model" => "m", "input" => items});
                let chat = chat_body(&request).expect("a chat body");
                let message = &chat.get("messages").and_then(Value::as_list).expect("messages")[0];
                assert!(message.get("content").and_then(Value::as_str) == Some(expected.as_str()));
                assert_eq!(message.get("tool_calls").and_then(Value::as_list).map(<[Value]>::len), Some(1));
            }
        }
    }

    fn int_of(value: &Value) -> Option<i64> {
        match value {
            Value::Int(n) => Some(*n),
            _ => None,
        }
    }

    fn stream_sequence(pairs: &[(String, Value)]) {
        for (i, (name, data)) in pairs.iter().enumerate() {
            assert_eq!(
                data.get("sequence_number").and_then(int_of),
                Some(i as i64),
                "event {i} ({name})"
            );
        }
    }

    #[test]
    fn interleaved_content_reasoning_and_parallel_tool_call_deltas_are_balanced() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"reasoning_content":"plan "}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"add","arguments":"{\"a\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_1","type":"function","function":{"name":"add","arguments":"{\"b\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"content":"between "}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" 1}"}}]}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"more "}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"arguments":" 2}"}}],"finish_reason":"tool_calls"}}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(text), &view()).expect("interleaved chunk must not fail");
        }
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        stream_sequence(&pairs);
        let added: Vec<i64> = pairs
            .iter()
            .filter(|(name, _)| name == "response.output_item.added")
            .map(|(_, data)| data.get("output_index").and_then(int_of).expect("output_index"))
            .collect();
        let done_indexes: Vec<i64> = pairs
            .iter()
            .filter(|(name, _)| name == "response.output_item.done")
            .map(|(_, data)| data.get("output_index").and_then(int_of).expect("output_index"))
            .collect();
        assert_eq!(added, (0..added.len() as i64).collect::<Vec<_>>());
        assert_eq!(done_indexes, added);
        let mut deltas: HashMap<i64, String> = HashMap::new();
        for (name, data) in &pairs {
            if name == "response.function_call_arguments.delta" {
                let index = data.get("output_index").and_then(int_of).expect("output_index");
                deltas
                    .entry(index)
                    .or_default()
                    .push_str(data.get("delta").and_then(Value::as_str).expect("delta"));
            }
        }
        let mut values: Vec<String> = deltas.into_values().collect();
        values.sort();
        assert_eq!(values, [r#"{"a": 1}"#, r#"{"b": 2}"#]);
        let terminal = pairs.last().expect("terminal").1.get("response").expect("response");
        assert_eq!(terminal.get("status").and_then(Value::as_str), Some("completed"));
        let output = terminal.get("output").and_then(Value::as_list).expect("output");
        let calls: Vec<&Value> = output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("function_call"))
            .collect();
        assert_eq!(calls.len(), 2);
        let mut arguments: Vec<String> = calls
            .iter()
            .map(|call| call.get("arguments").and_then(Value::as_str).expect("arguments").to_string())
            .collect();
        arguments.sort();
        assert_eq!(arguments, [r#"{"a": 1}"#, r#"{"b": 2}"#]);
        for call in calls {
            assert_eq!(call.get("status").and_then(Value::as_str), Some("completed"));
        }
    }

    #[test]
    fn partial_function_call_followed_by_reasoning_is_incomplete() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"add","arguments":"{\"a\":"}}]}}]}"#,
            r#"{"choices":[{"delta":{"reasoning_content":"thought"}}]}"#,
            r#"{"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(text), &view()).expect("chunk");
        }
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        stream_sequence(&pairs);
        let call = pairs
            .iter()
            .find(|(name, data)| {
                name == "response.output_item.done"
                    && data.get("item").and_then(|item| item.get("type")).and_then(Value::as_str)
                        == Some("function_call")
            })
            .expect("function call done")
            .1
            .get("item")
            .expect("item");
        assert_eq!(call.get("status").and_then(Value::as_str), Some("incomplete"));
        let terminal = pairs.last().expect("terminal").1.get("response").expect("response");
        let output = terminal.get("output").and_then(Value::as_list).expect("output");
        assert!(py_eq(&output[0], call));
    }

    #[test]
    fn streaming_and_reply_outcome_match_for_the_same_out_view() {
        for (max_tokens, fallback) in [(Some(false), true), (Some(true), false), (Some(false), false)] {
            let out_view = OutView {
                prompt_count: 1,
                max_tokens_truncated: max_tokens,
                streamed_tool_fallback: fallback,
                ..Default::default()
            };
            let message = r#"{"role":"assistant","content":"fallback"}"#;
            let mut reply_sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
            let chat = json(&format!(
                r#"{{"choices":[{{"index":0,"message":{message},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":1,"completion_tokens":1}}}}"#
            ));
            let reply = reply_sink.reply(&chat, &out_view);
            let (mut wire, out) = wire();
            let mut stream_sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
            stream_sink
                .chunk(
                    &mut wire,
                    &chunk(r#"{"choices":[{"delta":{"content":"fallback"},"finish_reason":"stop"}]}"#),
                    &out_view,
                )
                .expect("chunk");
            stream_sink.done(&mut wire, &out_view).expect("done");
            let pairs = events(&out);
            stream_sequence(&pairs);
            let terminal = pairs.last().expect("terminal").1.get("response").expect("response");
            let reply_status = reply.get("status").and_then(Value::as_str);
            let stream_status = terminal.get("status").and_then(Value::as_str);
            assert_eq!(reply_status, stream_status, "max_tokens={max_tokens:?} fallback={fallback}");
            assert!(
                py_eq(
                    reply.get("incomplete_details").expect("reply details"),
                    terminal.get("incomplete_details").expect("stream details")
                ),
                "max_tokens={max_tokens:?} fallback={fallback}"
            );
            let statuses = |response: &Value| -> Vec<Option<String>> {
                response
                    .get("output")
                    .and_then(Value::as_list)
                    .expect("output")
                    .iter()
                    .map(|item| item.get("status").and_then(Value::as_str).map(str::to_string))
                    .collect()
            };
            assert_eq!(statuses(&reply), statuses(terminal), "max_tokens={max_tokens:?} fallback={fallback}");
            if stream_status == Some("incomplete") {
                let reason = terminal
                    .get("incomplete_details")
                    .and_then(|details| details.get("reason"))
                    .and_then(Value::as_str)
                    .expect("incomplete_details.reason");
                assert!(
                    matches!(reason, "max_output_tokens" | "content_filter"),
                    "unexpected reason {reason}"
                );
                assert_eq!(statuses(terminal).last(), Some(&Some("incomplete".to_string())));
            }
        }
    }

    struct FlakyConn {
        out: Arc<Mutex<Vec<u8>>>,
        writes: Arc<std::sync::atomic::AtomicUsize>,
        fail_at: usize,
    }

    impl Conn for FlakyConn {
        fn send_response(&mut self, _code: u16) {}
        fn send_header(&mut self, _name: &str, _value: &str) {}
        fn end_headers(&mut self) -> Result<(), Fail> {
            Ok(())
        }
        fn write(&mut self, data: &[u8]) -> Result<(), Fail> {
            let count = self.writes.fetch_add(1, Ordering::SeqCst) + 1;
            if count == self.fail_at {
                return Err(Fail::Gone("test"));
            }
            self.out.lock().expect("test lock").extend_from_slice(data);
            Ok(())
        }
        fn client_gone(&mut self) -> bool {
            false
        }
        fn read_body(&mut self, _n: usize) -> Result<Vec<u8>, Fail> {
            Ok(vec![])
        }
        fn client_address(&self) -> Option<String> {
            None
        }
        fn log(&self, _text: &str) {}
        fn local_port(&self) -> u16 {
            0
        }
        fn into_any(self: Box<Self>) -> Box<dyn std::any::Any> {
            Box::new(())
        }
    }

    fn wire_with(conn: Box<dyn Conn>) -> (Wire, Arc<Mutex<Vec<u8>>>) {
        let out = Arc::new(Mutex::new(Vec::new()));
        let wire = Wire {
            conn,
            response_started: false,
            close_connection: false,
            last_write: 0.0,
            jobs: vec![],
            client_request_id: None,
            log: Arc::new(NoLog),
            canary: false,
        };
        (wire, out)
    }

    #[test]
    fn partial_start_retries_missing_initial_events_in_order() {
        for fail_at in [1usize, 2] {
            let out = Arc::new(Mutex::new(Vec::new()));
            let conn = Box::new(FlakyConn {
                out: out.clone(),
                writes: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                fail_at,
            });
            let (mut wire, _) = wire_with(conn);
            let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
            let first = sink.chunk(
                &mut wire,
                &chunk(r#"{"choices":[{"delta":{"content":"a"}}]}"#),
                &view(),
            );
            assert!(first.is_err(), "fail_at={fail_at}");
            sink.chunk(
                &mut wire,
                &chunk(r#"{"choices":[{"delta":{"content":"b"},"finish_reason":"stop"}]}"#),
                &view(),
            )
            .expect("retry");
            sink.done(&mut wire, &view()).expect("done");
            let pairs = events(&out);
            stream_sequence(&pairs);
            let names: Vec<&str> = pairs.iter().map(|(name, _)| name.as_str()).collect();
            assert_eq!(names[0], "response.created", "fail_at={fail_at}: {names:?}");
            assert_eq!(names[1], "response.in_progress", "fail_at={fail_at}: {names:?}");
            assert_eq!(names.iter().filter(|name| **name == "response.created").count(), 1);
            assert_eq!(names.iter().filter(|name| **name == "response.in_progress").count(), 1);
        }
    }

    #[test]
    fn stream_error_sequence_number_advances_for_later_events() {
        let adapter = adapter();
        let (mut wire, out) = wire();
        let mut sink = adapter.sink(&request(&[]), &body(r#"{"stream": true}"#));
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}"#),
            &view(),
        )
        .expect("chunk");
        let error = ApiError::status("The engine request failed.", 503);
        adapter.stream_error(&mut wire, &error).expect("error");
        sink.chunk(
            &mut wire,
            &chunk(r#"{"choices":[{"index":0,"delta":{"content":"b"},"finish_reason":"stop"}]}"#),
            &view(),
        )
        .expect("after error");
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        stream_sequence(&pairs);
        assert_eq!(pairs.iter().filter(|(name, _)| name == "error").count(), 1);
    }

    #[test]
    fn malformed_function_call_is_incomplete_in_stream_and_reply_across_positions() {
        // 1. Lone malformed call with finish_reason "stop": both stream and reply mark the item incomplete.
        let (mut wire_lone, out_lone) = wire();
        let mut sink_lone = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        sink_lone
            .chunk(
                &mut wire_lone,
                &chunk(r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"a\":"}}]},"finish_reason":"stop"}]}"#),
                &view(),
            )
            .expect("chunk");
        sink_lone.done(&mut wire_lone, &view()).expect("done");
        let lone_pairs = events(&out_lone);
        stream_sequence(&lone_pairs);
        let lone_stream_resp = lone_pairs.last().expect("terminal").1.get("response").expect("response");
        let lone_reply = reply_of(
            r#"{"role":"assistant","content":null,"tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"a\":"}}]}"#,
            "stop",
            &[],
            &body("{}"),
        );
        for resp in [lone_stream_resp, &lone_reply] {
            assert_eq!(resp.get("status").and_then(Value::as_str), Some("completed"));
            assert!(resp.get("incomplete_details").is_some_and(Value::is_null));
            let output = resp.get("output").and_then(Value::as_list).expect("output");
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].get("type").and_then(Value::as_str), Some("function_call"));
            assert_eq!(output[0].get("status").and_then(Value::as_str), Some("incomplete"));
        }

        // 2. Malformed call after Reasoning with finish_reason "stop": Reasoning completed, call incomplete.
        let (mut wire_after, out_after) = wire();
        let mut sink_after = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"reasoning_content":"plan"}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"a\":"}}]},"finish_reason":"stop"}]}"#,
        ] {
            sink_after.chunk(&mut wire_after, &chunk(text), &view()).expect("chunk");
        }
        sink_after.done(&mut wire_after, &view()).expect("done");
        let after_pairs = events(&out_after);
        stream_sequence(&after_pairs);
        let after_stream_resp = after_pairs.last().expect("terminal").1.get("response").expect("response");
        let after_reply = reply_of(
            r#"{"role":"assistant","reasoning_content":"plan","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"a\":"}}]}"#,
            "stop",
            &[],
            &body("{}"),
        );
        for resp in [after_stream_resp, &after_reply] {
            assert_eq!(resp.get("status").and_then(Value::as_str), Some("completed"));
            assert!(resp.get("incomplete_details").is_some_and(Value::is_null));
            let statuses: Vec<Option<&str>> = resp
                .get("output")
                .and_then(Value::as_list)
                .expect("output")
                .iter()
                .map(|item| item.get("status").and_then(Value::as_str))
                .collect();
            assert_eq!(statuses, [Some("completed"), Some("incomplete")]);
        }
    }

    #[test]
    fn content_filter_finish_reason_maps_to_incomplete_in_stream_and_reply() {
        let out_view = view();
        let (mut wire_cf, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        sink.chunk(
            &mut wire_cf,
            &chunk(r#"{"choices":[{"delta":{"content":"filtered"},"finish_reason":"content_filter"}]}"#),
            &out_view,
        )
        .expect("chunk");
        sink.done(&mut wire_cf, &out_view).expect("done");
        let pairs = events(&out);
        stream_sequence(&pairs);
        let (event_name, event_data) = pairs.last().expect("terminal");
        assert_eq!(event_name, "response.incomplete");
        let stream_resp = event_data.get("response").expect("response");
        let reply = reply_of(r#"{"role":"assistant","content":"filtered"}"#, "content_filter", &[], &body("{}"));
        for resp in [stream_resp, &reply] {
            assert_eq!(resp.get("status").and_then(Value::as_str), Some("incomplete"));
            assert_eq!(
                dumps(resp.get("incomplete_details").expect("details")),
                r#"{"reason": "content_filter"}"#
            );
            let output = resp.get("output").and_then(Value::as_list).expect("output");
            assert_eq!(output.len(), 1);
            assert_eq!(output[0].get("status").and_then(Value::as_str), Some("incomplete"));
        }
        // Clean EOS fallback with finish_reason="length" and max_tokens_truncated=Some(false) must not claim max_output_tokens.
        let eos_fallback = OutView {
            prompt_count: 1,
            max_tokens_truncated: Some(false),
            streamed_tool_fallback: true,
            ..Default::default()
        };
        let (mut wire_eos, out_eos) = wire();
        let mut sink_eos = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        sink_eos
            .chunk(
                &mut wire_eos,
                &chunk(r#"{"choices":[{"delta":{"content":"filtered"},"finish_reason":"length"}]}"#),
                &eos_fallback,
            )
            .expect("chunk");
        sink_eos.done(&mut wire_eos, &eos_fallback).expect("done");
        let eos_pairs = events(&out_eos);
        stream_sequence(&eos_pairs);
        let eos_stream_resp = eos_pairs.last().expect("terminal").1.get("response").expect("response");
        let mut eos_reply_sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        let eos_chat = json(
            r#"{"choices":[{"index":0,"message":{"role":"assistant","content":"filtered"},"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#,
        );
        let eos_reply_resp = eos_reply_sink.reply(&eos_chat, &eos_fallback);
        for resp in [eos_stream_resp, &eos_reply_resp] {
            assert_eq!(resp.get("status").and_then(Value::as_str), Some("incomplete"));
            assert_eq!(
                dumps(resp.get("incomplete_details").expect("details")),
                r#"{"reason": "content_filter"}"#
            );
        }
    }

    #[test]
    fn completed_non_call_items_close_incrementally_in_output_index_order() {
        let (mut wire, out) = wire();
        let mut sink = ResponsesSink::new(&request(&[]), &body("{}"), Arc::new(AtomicI64::new(0)));
        for text in [
            r#"{"choices":[{"delta":{"reasoning_content":"plan"}}]}"#,
            r#"{"choices":[{"delta":{"content":"answer"}}]}"#,
            r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"read","arguments":"{\"a\":1}"}}]},"finish_reason":"tool_calls"}]}"#,
        ] {
            sink.chunk(&mut wire, &chunk(text), &view()).expect("chunk");
        }
        sink.done(&mut wire, &view()).expect("done");
        let pairs = events(&out);
        stream_sequence(&pairs);
        let pos = |kind: &str, idx: i64| {
            pairs
                .iter()
                .position(|(name, data)| {
                    name == kind && data.get("output_index").and_then(int_of) == Some(idx)
                })
                .unwrap_or_else(|| panic!("missing {kind} for output_index {idx}"))
        };
        assert!(pos("response.output_item.done", 0) < pos("response.output_item.added", 1));
        assert!(pos("response.output_item.done", 1) < pos("response.output_item.added", 2));
        assert!(pos("response.output_item.added", 2) < pos("response.output_item.done", 2));
    }

}
