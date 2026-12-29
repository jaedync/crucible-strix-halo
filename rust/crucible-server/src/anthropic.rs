//! server/anthropic.py: an Anthropic Messages request -> the server's chat request body, for POST
//! /v1/messages/count_tokens (and the request side of POST /v1/messages, server/messages_api.py).
//!
//! The result goes through validate_request and the chat path's prompt-ID function, so the count is the number of IDs
//! that /v1/chat/completions prefills for the same conversation with the same server flags.
use crate::dict;
use crate::error::ApiError;
use crate::request::{CacheBreakpoint, MAX_CACHE_BREAKPOINTS};
use crate::validation::MAX_TOOLS;
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use std::collections::HashMap;

/// IGNORED: known Anthropic fields that do not change this server's prompt. They are accepted so that a client can
/// send its generation body as it is. Aligned with /v1/messages (container and mcp_servers are refused).
pub const IGNORED: [&str; 17] = [
    "seed",
    "speed",
    "inference_geo",
    "workspace_id",
    "user_profile_id",
    "max_tokens",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "metadata",
    "service_tier",
    "cache_control",
    "crucible_ablate",
    "crucible_loop",
    "crucible_loop_passes",
];
/// The fields of FIELDS that this module converts (FIELDS = IGNORED | these).
pub const CONVERTED: [&str; 7] = ["model", "messages", "system", "tools", "tool_choice", "thinking", "output_config"];
/// CHECKED: fields that chat_dict checks and that change nothing in the prompt. is_field and unknown_fields read this
/// list for both routes, so /v1/messages and count_tokens accept the same bodies.
const CHECKED: [&str; 1] = ["context_management"];
/// The most context_management edits that one request may list. The hosted API has three kinds of edit.
const MAX_CONTEXT_EDITS: usize = 16;
/// REFERENCE_LINE: the start of the prompt line of a tool_reference. The tool's name and a newline follow.
const REFERENCE_LINE: &str = "Tool loaded: ";
/// BLOCK_HINTS: cache_control and citations are client hints with no prompt text.
const BLOCK_HINTS: [&str; 2] = ["cache_control", "citations"];
/// FORMAT_FIELD: output_config.format maps to the chat field response_format (server/structured.py); its errors
/// name this place.
pub const FORMAT_FIELD: &str = "output_config.format";
/// RENDER_STRICT: the template never renders a tool's strict flag (api.validate_request render_strict), also on an
/// engine with no structured output: an Anthropic tool never had the flag in its prompt.
pub const RENDER_STRICT: bool = false;

type R<T> = Result<T, ApiError>;

/// key in FIELDS
pub fn is_field(key: &str) -> bool {
    IGNORED.contains(&key)
        || CONVERTED.contains(&key)
        || CHECKED.contains(&key)
        || crate::api::sampling::adapter_field(key)
}

/// fail(message, param="messages")
fn fail<T>(message: &str) -> R<T> {
    fail_at(message, "messages")
}

/// fail(message, param)
fn fail_at<T>(message: impl Into<String>, param: &str) -> R<T> {
    Err(ApiError::param(message, param))
}

/// d.get(key), and null is absent: the Python SDK writes null for each optional field that has no value.
fn given<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    value.get(key).filter(|v| !v.is_null())
}

/// value == text for a str value (Python == of a JSON value and a str).
fn str_is(value: Option<&Value>, text: &str) -> bool {
    matches!(value, Some(Value::Str(s)) if s == text)
}

/// (block.get("type") if isinstance(block, dict) else None) == kind
fn kind_is(block: &Value, kind: &str) -> bool {
    str_is(block.get("type"), kind)
}

/// set(d) <= allowed
fn keys_within(d: &Dict, allowed: &[&str]) -> bool {
    d.keys().all(|k| allowed.contains(&k.as_str()))
}

/// dict(type="text", text=text)
fn text_part(text: impl Into<String>) -> Value {
    Value::Dict(dict! {"type" => "text", "text" => Value::Str(text.into())})
}

/// block_fields(block, allowed)
fn block_fields(block: &Value, allowed: &[&str]) -> R<()> {
    let ok = match block {
        Value::Dict(d) => {
            d.keys().all(|k| allowed.contains(&k.as_str()) || BLOCK_HINTS.contains(&k.as_str()) || k == "type")
        }
        _ => false,
    };
    if !ok {
        return fail("A content block has unsupported fields."); // a fixed text: the block type is client data
    }
    Ok(())
}

/// text_of(block)
fn text_of(block: &Value) -> R<String> {
    if !kind_is(block, "text") {
        return fail("This content supports text blocks only.");
    }
    block_fields(block, &["text"])?;
    match block.get("text") {
        Some(Value::Str(s)) => Ok(s.clone()),
        _ => fail("A text block needs text."),
    }
}

/// image_part(block): an image block -> an OpenAI image_url part. The chat validation decodes it, or refuses it
/// without --vision.
fn image_part(block: &Value) -> R<Value> {
    block_fields(block, &["source"])?;
    let Some(Value::Dict(source)) = block.get("source") else {
        return fail("An image block needs a source.");
    };
    let image_url = |url: String| Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}});
    if str_is(source.get("type"), "base64") && keys_within(source, &["type", "media_type", "data"]) {
        let (Some(Value::Str(media_type)), Some(Value::Str(data))) = (source.get("media_type"), source.get("data"))
        else {
            return fail("A base64 image source needs media_type and data.");
        };
        return Ok(image_url(format!("data:{media_type};base64,{data}")));
    }
    if str_is(source.get("type"), "url") && source.len() == 2 && source.contains_key("url") {
        if let Some(Value::Str(url)) = source.get("url") {
            return Ok(image_url(url.clone()));
        }
    }
    fail("An image source must be base64 or url.")
}

/// blocks(content): string content -> one text block, so every role reads blocks.
fn blocks(content: &Value) -> R<Vec<Value>> {
    match content {
        Value::Str(s) => Ok(vec![text_part(s.as_str())]),
        Value::List(l) => Ok(l.clone()),
        _ => fail("Message content must be text or a list of content blocks."),
    }
}

/// reference_text(block): a tool_reference is the result of a client's own tool search. Every declared tool is in the
/// prompt already, deferred or not (chat_tools), so one line with the tool's name is enough. The name has the form of a
/// declared tool's name, so it cannot add a line of its own.
fn reference_text(block: &Value) -> R<String> {
    block_fields(block, &["tool_name"])?;
    let name = crate::tool_requests::function_name(block.get("tool_name"), "messages")?;
    Ok(format!("{REFERENCE_LINE}{name}\n"))
}

/// The length of reference_text(block) for a checked block.
fn reference_text_len(block: &Value) -> usize {
    let name = block.get("tool_name").and_then(Value::as_str).unwrap_or_default();
    REFERENCE_LINE.len() + name.len() + 1
}

/// tool_result(block)
fn tool_result(block: &Value) -> R<Value> {
    block_fields(block, &["tool_use_id", "content", "is_error", "toolset_name"])?;
    if given(block, "toolset_name").is_some() {
        return fail("Toolsets are not supported.");
    }
    let id = match block.get("tool_use_id") {
        Some(Value::Str(s)) if !s.is_empty() => s.clone(),
        _ => return fail("A tool_result block needs a tool_use_id."),
    };
    let is_error = given(block, "is_error");
    if is_error.is_some_and(|v| !matches!(v, Value::Bool(_))) {
        return fail("tool_result is_error must be true or false.");
    }
    let content = given(block, "content").cloned().unwrap_or_else(|| Value::str(""));
    let mut parts = vec![];
    for item in blocks(&content)? {
        if kind_is(&item, "text") {
            parts.push(text_part(text_of(&item)?));
        } else if kind_is(&item, "image") {
            parts.push(image_part(&item)?);
        } else if kind_is(&item, "tool_reference") {
            parts.push(text_part(reference_text(&item)?));
        } else {
            return fail("tool_result content supports text, image, and tool_reference blocks.");
        }
    }
    if is_error.is_some_and(Value::truthy) {
        // The chat template has no error field, so the flag is kept as text.
        parts.insert(0, text_part("Error: "));
    }
    let images = parts.iter().any(|part| kind_is(part, "image_url"));
    let content = if images {
        Value::List(parts)
    } else {
        Value::Str(parts.iter().filter_map(|part| part.get("text").and_then(Value::as_str)).collect())
    };
    Ok(Value::Dict(dict! {"role" => "tool", "tool_call_id" => id, "content" => content}))
}

/// user_messages(content): tool results become tool messages, in order, before the user's own text and images.
fn user_messages(content: &Value) -> R<Vec<Value>> {
    let (mut results, mut parts) = (vec![], vec![]);
    for block in blocks(content)? {
        if kind_is(&block, "tool_result") {
            results.push(tool_result(&block)?);
        } else if kind_is(&block, "text") {
            parts.push(text_part(text_of(&block)?));
        } else if kind_is(&block, "image") {
            parts.push(image_part(&block)?);
        } else {
            return fail("User content supports text, image, and tool_result blocks.");
        }
    }
    if !parts.is_empty() {
        results.push(Value::Dict(dict! {"role" => "user", "content" => parts}));
    }
    Ok(results)
}

/// assistant_message(content)
fn assistant_message(content: &Value) -> R<Value> {
    let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), vec![]);
    let (mut any_text, mut any_reasoning) = (false, false);
    for block in blocks(content)? {
        if kind_is(&block, "text") {
            text.push_str(&text_of(&block)?);
            any_text = true;
        } else if kind_is(&block, "thinking") {
            block_fields(&block, &["thinking", "signature"])?;
            let Some(Value::Str(thinking)) = block.get("thinking") else {
                return fail("A thinking block needs thinking text.");
            };
            reasoning.push_str(thinking);
            any_reasoning = true;
        } else if kind_is(&block, "redacted_thinking") {
            block_fields(&block, &["data"])?; // encrypted text that this model cannot read
        } else if kind_is(&block, "tool_use") {
            block_fields(&block, &["id", "name", "input", "caller", "toolset_name"])?;
            if given(&block, "toolset_name").is_some()
                || given(&block, "caller")
                    .is_some_and(|v| !matches!(v, Value::Dict(d) if d.len() == 1 && kind_is(v, "direct")))
            {
                return fail("Only direct tool calls are supported.");
            }
            let (Some(Value::Str(id)), Some(input @ Value::Dict(_))) = (block.get("id"), block.get("input")) else {
                return fail("A tool_use block needs an id, a name, and an input object.");
            };
            let options = DumpOptions { allow_nan: false, ..DumpOptions::python(false) };
            // The request JSON has no NaN or Infinity (api.parse_body refuses them), so this dump cannot fail. Python
            // would raise ValueError there, which the handler's last resort answers with a 500.
            let arguments = pyjson::dumps_with(input, &options)
                .map_err(|_| ApiError::status("The server could not process the request.", 500))?;
            let name = block.get("name").cloned().unwrap_or(Value::Null);
            calls.push(Value::Dict(dict! {"id" => id, "type" => "function",
            "function" => dict! {"name" => name, "arguments" => arguments}}));
        } else {
            return fail("Assistant content supports text, thinking, and tool_use blocks.");
        }
    }
    let content = if any_text || calls.is_empty() { Value::Str(text) } else { Value::Null };
    let mut message = dict! {"role" => "assistant", "content" => content};
    if any_reasoning {
        message.insert("reasoning_content".into(), Value::Str(reasoning));
    }
    if !calls.is_empty() {
        message.insert("tool_calls".into(), Value::List(calls));
    }
    Ok(Value::Dict(message))
}

/// The system content: a str as it is, else a list of text blocks.
fn system_content(content: &Value) -> R<Value> {
    if let Value::Str(_) = content {
        return Ok(content.clone());
    }
    let parts: R<Vec<Value>> = blocks(content)?.iter().map(|block| text_of(block).map(text_part)).collect();
    Ok(Value::List(parts?))
}

/// chat_messages(body)
fn chat_messages(body: &Dict) -> R<Vec<Value>> {
    let mut messages = vec![];
    if let Some(system) = body.get("system").filter(|v| !v.is_null()) {
        messages.push(Value::Dict(dict! {"role" => "system", "content" => system_content(system)?}));
    }
    let list = match body.get("messages") {
        Some(Value::List(l)) if !l.is_empty() => l,
        _ => return fail("messages must be a nonempty list."),
    };
    for message in list {
        let message = match message {
            Value::Dict(m) if keys_within(m, &["role", "content"]) && m.contains_key("content") => m,
            _ => return fail("Each message needs role and content only."),
        };
        let role = message.get("role");
        let content = &message["content"];
        if str_is(role, "system") {
            messages.push(Value::Dict(dict! {"role" => "system", "content" => system_content(content)?}));
        } else if str_is(role, "user") {
            messages.extend(user_messages(content)?);
        } else if str_is(role, "assistant") {
            messages.push(assistant_message(content)?);
        } else {
            return fail("Message roles must be system, user, or assistant.");
        }
    }
    Ok(messages)
}

/// chat_tools(value)
fn chat_tools(value: &Value) -> R<Vec<Value>> {
    let Value::List(list) = value else {
        return fail_at("tools must be a list.", "tools");
    };
    if list.len() > MAX_TOOLS {
        return fail_at(format!("tools must be a list of at most {MAX_TOOLS} functions."), "tools");
    }
    let mut tools = vec![];
    for (i, tool) in list.iter().enumerate() {
        let tool = match tool {
            Value::Dict(t)
                if keys_within(
                    t,
                    &[
                        "name",
                        "description",
                        "input_schema",
                        "type",
                        "cache_control",
                        "strict",
                        "eager_input_streaming",
                        "defer_loading",
                        "allowed_callers",
                    ],
                ) && given(tool, "type").is_none_or(|kind| str_is(Some(kind), "custom")) =>
            {
                t
            }
            _ => {
                return fail_at(
                    "Each tool needs name, description, and input_schema. Server tools are not supported.",
                    "tools",
                )
            }
        };
        if !matches!(tool.get("eager_input_streaming"), None | Some(Value::Null | Value::Bool(_))) {
            return fail_at("eager_input_streaming must be true or false.", "tools");
        }
        // Crucible has no server-side tool search that could load a deferred tool later. So the tool stays in the
        // prompt, where the model can call it, and the chat path applies the same limits to it as to any other tool.
        if !matches!(tool.get("defer_loading"), None | Some(Value::Null | Value::Bool(_))) {
            let at = format!("tools[{i}].defer_loading");
            return fail_at(format!("{at} must be true or false."), &at);
        }
        // The model is the only caller here: Crucible has no code execution that could call a tool.
        let direct = match tool.get("allowed_callers").filter(|v| !v.is_null()) {
            None => true,
            Some(Value::List(callers)) => {
                callers.iter().all(|c| c.as_str().is_some()) && callers.iter().any(|c| c.as_str() == Some("direct"))
            }
            Some(_) => false,
        };
        if !direct {
            let at = format!("tools[{i}].allowed_callers");
            return fail_at(format!("{at} must be a list of strings with direct in it."), &at);
        }
        // The template renders each tool as JSON, so the keys keep the usual OpenAI order: name, description,
        // parameters.
        let mut function = dict! {"name" => tool.get("name").cloned().unwrap_or(Value::Null)};
        if let Some(description) = tool.get("description").filter(|v| !v.is_null()) {
            function.insert("description".into(), description.clone());
        }
        let parameters = tool
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| Value::Dict(dict! {"type" => "object", "properties" => Dict::new()}));
        function.insert("parameters".into(), parameters);
        // strict: true is the strict call grammar of a chat function tool (server/structured.py); null is absent.
        // The template never renders the flag (RENDER_STRICT, Request.render_tools).
        match tool.get("strict") {
            None | Some(Value::Null) => {}
            Some(strict @ Value::Bool(_)) => {
                function.insert("strict".into(), strict.clone());
            }
            Some(_) => return fail_at("A tool's strict must be true or false.", "tools"),
        }
        tools.push(Value::Dict(dict! {"type" => "function", "function" => function}));
    }
    Ok(tools)
}

/// chat_choice(value, body): the chat tool_choice; disable_parallel_tool_use sets body["parallel_tool_calls"].
fn chat_choice(value: &Value, body: &mut Dict) -> R<Value> {
    let choice = match value {
        Value::Dict(v) if keys_within(v, &["type", "name", "disable_parallel_tool_use"]) => v,
        _ => return fail_at("tool_choice must be an object with a type.", "tool_choice"),
    };
    if let Some(disable) = given(value, "disable_parallel_tool_use") {
        let Value::Bool(disable) = disable else {
            return fail_at("disable_parallel_tool_use must be true or false.", "tool_choice");
        };
        body.insert("parallel_tool_calls".into(), Value::Bool(!disable));
    }
    let kind = choice.get("type");
    let named = given(value, "name").is_some();
    for word in ["auto", "none"] {
        if str_is(kind, word) && !named {
            return Ok(Value::str(word));
        }
    }
    if str_is(kind, "any") && !named {
        return Ok(Value::str("required"));
    }
    if str_is(kind, "tool") {
        let name = choice.get("name").cloned().unwrap_or(Value::Null);
        return Ok(Value::Dict(dict! {"type" => "function", "function" => dict! {"name" => name}}));
    }
    fail_at("tool_choice type must be auto, none, any, or tool.", "tool_choice")
}

/// thinking_switch(value, body)
fn thinking_switch(value: &Value, body: &mut Dict) -> R<()> {
    let thinking = match value {
        Value::Dict(v) if ["enabled", "disabled", "adaptive"].iter().any(|w| str_is(v.get("type"), w)) => v,
        _ => return fail_at("thinking type must be enabled, disabled, or adaptive.", "thinking"),
    };
    let enabled = str_is(thinking.get("type"), "enabled");
    if let Some(display) = thinking.get("display") {
        if str_is(thinking.get("type"), "disabled")
            || !(display.is_null() || matches!(display.as_str(), Some("summarized" | "omitted")))
        {
            return fail_at("Use display summarized or omitted with enabled or adaptive thinking.", "thinking");
        }
    }
    if !keys_within(thinking, &["type", "budget_tokens", "display"])
        || (thinking.contains_key("budget_tokens") && !enabled)
    {
        return fail_at("Use type, display for active thinking, and budget_tokens for enabled thinking.", "thinking");
    }
    if enabled {
        if let Some(budget) = thinking.get("budget_tokens").filter(|v| !v.is_null()) {
            crate::api::integer(Some(budget), "max_thinking_tokens", 1, crate::api::MAX_COUNT)?;
            crate::api::sampling::insert(body, "max_thinking_tokens", budget)?;
        }
    }
    body.insert("enable_thinking".into(), Value::Bool(!str_is(thinking.get("type"), "disabled")));
    Ok(())
}

/// The form of a context_management edit type: 1 to 128 ASCII letters, digits, underscores, periods, or hyphens.
fn edit_type_ok(kind: &str) -> bool {
    (1..=128).contains(&kind.len())
        && kind.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// check_context_management(value): the shape of the field is checked and no edit is applied, so the prompt keeps the
/// whole conversation of the request. An unknown edit type is accepted too: it has the same effect as a known one.
fn check_context_management(value: &Value) -> R<()> {
    const FIELD: &str = "context_management";
    if !matches!(value, Value::Dict(d) if keys_within(d, &["edits"])) {
        return fail_at(format!("{FIELD} must be an object with edits only."), FIELD);
    }
    let Some(edits) = given(value, "edits") else { return Ok(()) };
    let Some(edits) = edits.as_list().filter(|l| l.len() <= MAX_CONTEXT_EDITS) else {
        return fail_at(format!("{FIELD}.edits must be a list of at most {MAX_CONTEXT_EDITS} edits."), FIELD);
    };
    match edits.iter().position(|edit| !edit.get("type").and_then(Value::as_str).is_some_and(edit_type_ok)) {
        Some(i) => fail_at(
            format!("{FIELD}.edits[{i}] needs a type of 1 to 128 letters, digits, underscores, periods, or hyphens."),
            FIELD,
        ),
        None => Ok(()),
    }
}

/// The fields of a dict that FIELDS does not hold, sorted (sorted(set(body) - FIELDS)).
pub fn unknown_fields(body: &Dict, known: impl Fn(&str) -> bool) -> Vec<&String> {
    let mut unknown: Vec<&String> = body.keys().filter(|k| !known(k) && !CHECKED.contains(&k.as_str())).collect();
    unknown.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
    unknown
}

/// True when an Anthropic tool or content block carries `cache_control: {"type": "ephemeral", ...}`.
/// Empty objects (`{}`) or other types are clean no-ops.
fn is_ephemeral_cache_control(obj: &Value) -> bool {
    matches!(
        obj.get("cache_control"),
        Some(Value::Dict(d)) if matches!(d.get("type"), Some(Value::Str(t)) if t == "ephemeral")
    )
}

fn push_breakpoint(out: &mut Vec<CacheBreakpoint>, bp: CacheBreakpoint, reject_overflow: bool) -> R<bool> {
    if out.len() >= MAX_CACHE_BREAKPOINTS {
        if reject_overflow {
            return fail_at(
                format!("At most {MAX_CACHE_BREAKPOINTS} cache_control breakpoints are supported."),
                "cache_control",
            );
        }
        return Ok(false);
    }
    out.push(bp);
    Ok(true)
}

fn push_text_list_breakpoints(
    parts: &[Value],
    msg_idx: usize,
    out: &mut Vec<CacheBreakpoint>,
    reject_overflow: bool,
) -> R<bool> {
    let mut byte_end = 0usize;
    for (part_idx, block) in parts.iter().enumerate() {
        if let Some(Value::Str(s)) = block.get("text") {
            byte_end += s.len();
        }
        if is_ephemeral_cache_control(block) {
            let bp = if part_idx + 1 == parts.len() {
                CacheBreakpoint::Message(msg_idx)
            } else {
                CacheBreakpoint::MessagePart { msg_idx, part_idx, text_byte_end: Some(byte_end) }
            };
            if !push_breakpoint(out, bp, reject_overflow)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The first tool message of each call ID in the normalized messages. One request can hold thousands of results, so a
/// search of the messages for each result would take quadratic time.
fn tool_message_index(normalized_messages: &[Value]) -> HashMap<&str, usize> {
    let mut index = HashMap::new();
    for (i, message) in normalized_messages.iter().enumerate() {
        if str_is(message.get("role"), "tool") {
            if let Some(id) = message.get("tool_call_id").and_then(Value::as_str) {
                index.entry(id).or_insert(i);
            }
        }
    }
    index
}

/// For each result, the first message of the results after it.
fn first_message_after(results: &[(&Value, usize)]) -> Vec<Option<usize>> {
    let mut after = vec![None; results.len()];
    let mut first: Option<usize> = None;
    for (slot, &(_, at)) in after.iter_mut().zip(results).rev() {
        *slot = first;
        first = Some(first.map_or(at, |first| first.min(at)));
    }
    after
}

fn push_user_breakpoints(
    content: &Value,
    tool_messages: &HashMap<&str, usize>,
    msg_idx: &mut usize,
    out: &mut Vec<CacheBreakpoint>,
    reject_overflow: bool,
) -> R<bool> {
    let raw_blocks = match content {
        Value::Str(_) => {
            *msg_idx += 1;
            return Ok(true);
        }
        Value::List(l) => l.as_slice(),
        _ => return Ok(true),
    };
    // Pass 1: tool_result blocks become individual tool messages first, in order.
    let results: Vec<(&Value, usize)> = raw_blocks
        .iter()
        .filter(|block| kind_is(block, "tool_result"))
        .zip(*msg_idx..)
        .map(|(block, at)| {
            let id = given(block, "tool_use_id").and_then(Value::as_str);
            (block, id.and_then(|id| tool_messages.get(id).copied()).unwrap_or(at))
        })
        .collect();
    *msg_idx += results.len();
    for (&(block, resolved_msg_idx), after) in results.iter().zip(first_message_after(&results)) {
        // A result that the client sent after this one can be in front of it now. A mark then ends the prefix
        // before that result.
        let overtaken = after.filter(|first| *first < resolved_msg_idx);
        let wrap = |mark: CacheBreakpoint| {
            overtaken.map_or(mark, |first| CacheBreakpoint::Message(first.saturating_sub(1)))
        };
        let is_error = given(block, "is_error").is_some_and(Value::truthy);
        if let Some(Value::List(inner)) = given(block, "content") {
            let has_img = inner.iter().any(|item| kind_is(item, "image"));
            let mut byte_end = if is_error { "Error: ".len() } else { 0 };
            let part_offset = usize::from(is_error);
            for (j, item) in inner.iter().enumerate() {
                if !has_img {
                    if let Some(Value::Str(s)) = item.get("text") {
                        byte_end += s.len();
                    } else if kind_is(item, "tool_reference") {
                        byte_end += reference_text_len(item);
                    }
                }
                if is_ephemeral_cache_control(item) {
                    let mark = if j + 1 == inner.len() {
                        CacheBreakpoint::Message(resolved_msg_idx)
                    } else {
                        CacheBreakpoint::MessagePart {
                            msg_idx: resolved_msg_idx,
                            part_idx: j + part_offset,
                            text_byte_end: (!has_img).then_some(byte_end),
                        }
                    };
                    if !push_breakpoint(out, wrap(mark), reject_overflow)? {
                        return Ok(false);
                    }
                }
            }
        }
        if is_ephemeral_cache_control(block)
            && !push_breakpoint(out, wrap(CacheBreakpoint::Message(resolved_msg_idx)), reject_overflow)?
        {
            return Ok(false);
        }
    }
    // Pass 2: remaining text/image blocks form a single trailing user message.
    let user_blocks: Vec<&Value> = raw_blocks.iter().filter(|b| !kind_is(b, "tool_result")).collect();
    if !user_blocks.is_empty() {
        let has_img = user_blocks.iter().any(|b| kind_is(b, "image"));
        let mut byte_end = 0usize;
        for (part_idx, block) in user_blocks.iter().enumerate() {
            if !has_img {
                if let Some(Value::Str(s)) = block.get("text") {
                    byte_end += s.len();
                }
            }
            if is_ephemeral_cache_control(block) {
                let mark = if part_idx + 1 == user_blocks.len() {
                    CacheBreakpoint::Message(*msg_idx)
                } else {
                    CacheBreakpoint::MessagePart {
                        msg_idx: *msg_idx,
                        part_idx,
                        text_byte_end: (!has_img).then_some(byte_end),
                    }
                };
                if !push_breakpoint(out, mark, reject_overflow)? {
                    return Ok(false);
                }
            }
        }
        *msg_idx += 1;
    }
    Ok(true)
}

fn push_assistant_breakpoints(
    content: &Value,
    msg_idx: usize,
    out: &mut Vec<CacheBreakpoint>,
    reject_overflow: bool,
) -> R<bool> {
    let Value::List(parts) = content else {
        return Ok(true);
    };
    let total_text = parts.iter().filter(|b| kind_is(b, "text")).count();
    let has_tool_use = parts.iter().any(|b| kind_is(b, "tool_use"));
    let mut seen_text = 0usize;
    let mut byte_end = 0usize;
    for (j, block) in parts.iter().enumerate() {
        let is_last = j + 1 == parts.len();
        if kind_is(block, "text") {
            if let Some(Value::Str(s)) = block.get("text") {
                byte_end += s.len();
            }
            seen_text += 1;
            if is_ephemeral_cache_control(block) {
                let bp = if is_last || (!has_tool_use && seen_text == total_text) {
                    CacheBreakpoint::Message(msg_idx)
                } else {
                    CacheBreakpoint::MessagePart { msg_idx, part_idx: seen_text - 1, text_byte_end: Some(byte_end) }
                };
                if !push_breakpoint(out, bp, reject_overflow)? {
                    return Ok(false);
                }
            }
        } else if is_ephemeral_cache_control(block)
            && (is_last || kind_is(block, "tool_use"))
            && !push_breakpoint(out, CacheBreakpoint::Message(msg_idx), reject_overflow)?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn extract_cache_breakpoints_dict(
    body: &Dict,
    normalized_messages: &[Value],
    reject_overflow: bool,
) -> R<Vec<CacheBreakpoint>> {
    let mut out = Vec::new();
    if let Some(Value::List(tools)) = body.get("tools").filter(|v| !v.is_null()) {
        for (tool_idx, tool) in tools.iter().enumerate() {
            if is_ephemeral_cache_control(tool)
                && !push_breakpoint(&mut out, CacheBreakpoint::Tool(tool_idx), reject_overflow)?
            {
                return Ok(out);
            }
        }
    }
    let mut msg_idx = 0usize;
    if let Some(system) = body.get("system").filter(|v| !v.is_null()) {
        if let Value::List(parts) = system {
            if !push_text_list_breakpoints(parts, msg_idx, &mut out, reject_overflow)? {
                return Ok(out);
            }
        }
        msg_idx += 1;
    }
    let Some(Value::List(list)) = body.get("messages") else {
        return Ok(out);
    };
    let tool_messages = tool_message_index(normalized_messages);
    for message in list {
        let Some(m) = message.as_dict() else {
            continue;
        };
        let role = m.get("role").and_then(Value::as_str);
        let Some(content) = m.get("content") else {
            continue;
        };
        let keep_going = match role {
            Some("system") => {
                let ok = match content {
                    Value::List(parts) => push_text_list_breakpoints(parts, msg_idx, &mut out, reject_overflow)?,
                    _ => true,
                };
                msg_idx += 1;
                ok
            }
            Some("user") => push_user_breakpoints(content, &tool_messages, &mut msg_idx, &mut out, reject_overflow)?,
            Some("assistant") => {
                let ok = push_assistant_breakpoints(content, msg_idx, &mut out, reject_overflow)?;
                msg_idx += 1;
                ok
            }
            _ => true,
        };
        if !keep_going {
            return Ok(out);
        }
    }
    Ok(out)
}

/// Extract structural `CacheBreakpoint` descriptors from a validated Anthropic `/v1/messages` body.
/// Mirrors `chat_messages` / `user_messages` / `assistant_message` / `chat_tools` index layout exactly
/// (including `system` prepend at message index 0 and `user_messages()` expanding `tool_result` blocks
/// ahead of trailing user `text`/`image` blocks) without mutating or injecting keys into the chat dict.
pub fn extract_cache_breakpoints(body: &Value) -> Vec<CacheBreakpoint> {
    extract_cache_breakpoints_with_messages(body, &[])
}

/// Same as `extract_cache_breakpoints`, resolving `tool_result` breakpoints by `tool_call_id` against
/// already-normalized `request.messages` so out-of-order multimodal parallel `tool_result` reordering
/// (`reorder_tool_results == true`) keeps exact post-reorder message indices.
pub fn extract_cache_breakpoints_with_messages(body: &Value, normalized_messages: &[Value]) -> Vec<CacheBreakpoint> {
    let Some(body) = body.as_dict() else {
        return Vec::new();
    };
    extract_cache_breakpoints_dict(body, normalized_messages, false).unwrap_or_default()
}

/// Same as `extract_cache_breakpoints_with_messages`, failing with HTTP 400 if more than
/// `MAX_CACHE_BREAKPOINTS` ephemeral `cache_control` marks appear in `body`.
pub fn try_extract_cache_breakpoints_with_messages(
    body: &Value,
    normalized_messages: &[Value],
) -> R<Vec<CacheBreakpoint>> {
    let Some(body) = body.as_dict() else {
        return Ok(Vec::new());
    };
    extract_cache_breakpoints_dict(body, normalized_messages, true)
}

/// Validate Anthropic stop_sequences (at most MAX_STOP_SEQUENCES nonempty UTF-8 strings).
pub(crate) fn validate_stop_sequences(stops: &Value) -> R<()> {
    use crate::messages_api::MAX_STOP_SEQUENCES;
    if stops.as_list().is_some_and(|l| l.len() > MAX_STOP_SEQUENCES) {
        let message = format!("stop_sequences takes at most {MAX_STOP_SEQUENCES} strings.");
        return Err(ApiError::param(message, "stop_sequences"));
    }
    if stops.as_list().is_none() || crate::stop::validate_stop_with_max(Some(stops), MAX_STOP_SEQUENCES).is_err() {
        return Err(ApiError::param(
            "stop_sequences must be a list of nonempty UTF-8 strings, each at most 4096 bytes.",
            "stop_sequences",
        ));
    }
    Ok(())
}

/// chat_body(body): the server's chat request body for one Anthropic Messages body. validate_request checks the
/// result, including generation controls and thinking budgets.
pub fn chat_body(body: &Value) -> R<Value> {
    let Value::Dict(body) = body else {
        return Err(ApiError::new("The request must be a JSON object."));
    };
    let mut result = chat_dict(body)?;
    if let Some(max_tokens) = body.get("max_tokens").filter(|v| !v.is_null()) {
        result.insert("max_tokens".into(), max_tokens.clone());
    }
    crate::api::sampling::copy_controls(body, &mut result)?;
    for name in ["crucible_ablate", "crucible_loop", "crucible_loop_passes"] {
        if let Some(value) = body.get(name).filter(|v| !v.is_null()) {
            result.insert(name.into(), value.clone());
        }
    }
    if let Some(stops) = body.get("stop_sequences").filter(|v| !v.is_null()) {
        validate_stop_sequences(stops)?;
        result.insert("stop".into(), stops.clone());
    }
    if let Some(stream) = body.get("stream").filter(|v| !v.is_null()) {
        result.insert("stream".into(), stream.clone());
    }
    Ok(Value::Dict(result))
}

/// chat_body(body) after its JSON object check: the chat body as a dict, for server/messages_api.py chat_body.
pub fn chat_dict(body: &Dict) -> R<Dict> {
    if let Some(first) = unknown_fields(body, is_field).first() {
        return fail_at(format!("{first} is not supported by count_tokens."), first);
    }
    let mut result = dict! {"messages" => chat_messages(body)?};
    if let Some(context) = body.get("context_management").filter(|v| !v.is_null()) {
        check_context_management(context)?;
    }
    if let Some(model) = body.get("model") {
        result.insert("model".into(), model.clone());
    }
    if let Some(tools) = body.get("tools").filter(|v| !v.is_null()) {
        result.insert("tools".into(), Value::List(chat_tools(tools)?));
    }
    if let Some(choice) = body.get("tool_choice").filter(|v| !v.is_null()) {
        let choice = chat_choice(choice, &mut result)?;
        result.insert("tool_choice".into(), choice);
    }
    if let Some(thinking) = body.get("thinking").filter(|v| !v.is_null()) {
        thinking_switch(thinking, &mut result)?;
    }
    if let Some(config) = body.get("output_config").filter(|v| !v.is_null()) {
        let config = match config {
            Value::Dict(c) if keys_within(c, &["effort", "format"]) => c,
            _ => return fail_at("output_config supports effort and format only.", "output_config"),
        };
        if let Some(effort) = config.get("effort") {
            // validate_request maps the level (server/api.py EFFORTS)
            result.insert("reasoning_effort".into(), effort.clone());
        }
        if let Some(format) = config.get("format").filter(|v| !v.is_null()) {
            result.insert("response_format".into(), output_format(format)?);
        }
    }
    extract_cache_breakpoints_dict(body, &[], true)?;
    Ok(result)
}

/// output_format(value): output_config.format -> the chat response_format. The chat path checks the schema
/// (server/structured.py response_format), so the grammar, the refused keywords and the limits are the same.
fn output_format(value: &Value) -> R<Value> {
    if !kind_is(value, "json_schema") {
        return fail_at(format!("{FORMAT_FIELD} type must be json_schema."), FORMAT_FIELD);
    }
    let Some(schema @ Value::Dict(_)) = value.get("schema") else {
        return fail_at(format!("{FORMAT_FIELD} json_schema needs a schema object."), FORMAT_FIELD);
    };
    if value.as_dict().is_none_or(|v| v.len() != 2) {
        return fail_at(format!("{FORMAT_FIELD} json_schema supports type and schema only."), FORMAT_FIELD);
    }
    Ok(Value::Dict(dict! {"type" => "json_schema", "json_schema" => dict! {"schema" => schema.clone()}}))
}

#[cfg(test)]
mod tests {
    //! The scenarios of server/tests/test_count_tokens.py (the corpus and the refused bodies) and the converter parts
    //! of test_messages_api.py and test_structured_anthropic_strict.py, on the converter alone.
    use super::*;
    use crucible_chat::value::py_eq;
    use proptest::prelude::*;

    fn j(text: &str) -> Value {
        pyjson::loads(text).expect("test JSON")
    }

    fn convert(text: &str) -> Value {
        chat_body(&j(text)).expect("a chat body")
    }

    fn refused(text: &str) -> (String, Option<String>) {
        let error = chat_body(&j(text)).expect_err("an ApiError");
        assert_eq!(error.status, 400);
        (error.message, error.param)
    }

    trait At {
        fn k(&self, key: &str) -> &Value;
        fn n(&self, index: usize) -> &Value;
    }

    impl At for Value {
        fn k(&self, key: &str) -> &Value {
            self.get(key).unwrap_or_else(|| panic!("no key {key}"))
        }
        fn n(&self, index: usize) -> &Value {
            &self.as_list().expect("a list")[index]
        }
    }

    const USER: &str = r#"[{"role": "user", "content": "Hello"}]"#;

    #[test]
    fn string_content_and_system_forms() {
        let body = convert(&format!(r#"{{"messages": {USER}}}"#));
        assert_eq!(
            pyjson::dumps(&body),
            r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]}"#
        );
        let body = convert(&format!(r#"{{"system": "Be brief.", "messages": {USER}}}"#));
        assert!(py_eq(body.k("messages").n(0), &j(r#"{"role": "system", "content": "Be brief."}"#)));
        let body = convert(&format!(
            r#"{{"system": [{{"type": "text", "text": "A. "}}, {{"type": "text", "text": "B.", "cache_control": {{"type": "ephemeral"}}}}], "messages": {USER}}}"#
        ));
        let expected =
            j(r#"{"role": "system", "content": [{"type": "text", "text": "A. "}, {"type": "text", "text": "B."}]}"#);
        assert!(py_eq(body.k("messages").n(0), &expected));
        let body =
            convert(r#"{"messages": [{"role": "system", "content": "Rules."}, {"role": "user", "content": "x"}]}"#);
        assert!(py_eq(body.k("messages").n(0), &j(r#"{"role": "system", "content": "Rules."}"#)));
    }

    #[test]
    fn tools_keep_the_openai_key_order_and_a_default_schema() {
        let body = convert(&format!(
            r#"{{"messages": {USER}, "tools": [{{"input_schema": {{"type": "object"}}, "description": "Read.", "name": "read", "cache_control": {{}}}}, {{"name": "bash"}}]}}"#
        ));
        assert_eq!(
            pyjson::dumps(body.k("tools")),
            r#"[{"type": "function", "function": {"name": "read", "description": "Read.", "parameters": {"type": "object"}}}, {"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {}}}}]"#
        );
    }

    #[test]
    fn replay_accepts_direct_callers_but_not_server_tools() {
        let history = r#"{"messages":[{"role":"user","content":"test"},
            {"role":"assistant","content":[{"type":"tool_use","id":"t","name":"ping","input":{},
                "caller":{"type":"direct"},"toolset_name":null}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":"ok","toolset_name":null}]}]}"#;
        let chat = convert(history);
        let call = chat.k("messages").n(1).k("tool_calls").n(0);
        assert_eq!(call.k("function").k("arguments").as_str(), Some("{}"));
        assert_eq!(chat.k("messages").n(2).k("content").as_str(), Some("ok"));
        for invalid in [history.replace("direct", "code_execution"), history.replace("null", r#""computer""#)] {
            assert_eq!(refused(&invalid).1.as_deref(), Some("messages"));
        }
    }

    #[test]
    fn a_null_system_is_absent_and_does_not_move_a_cache_mark() {
        let request = |system: &str| {
            format!(
                r#"{{{system}"messages": [{{"role": "user", "content": [{{"type": "text", "text": "a", "cache_control": {{"type": "ephemeral"}}}}]}},
                {{"role": "assistant", "content": "b"}}, {{"role": "user", "content": [{{"type": "text", "text": "c", "cache_control": {{"type": "ephemeral"}}}}]}}]}}"#
            )
        };
        let (absent, null) = (request(""), request(r#""system": null, "#));
        assert_eq!(crate::pyval::dumps_ascii(&convert(&null)), crate::pyval::dumps_ascii(&convert(&absent)));
        assert_eq!(extract_cache_breakpoints(&j(&null)), extract_cache_breakpoints(&j(&absent)));
        assert_eq!(extract_cache_breakpoints(&j(&null)).len(), 2);
    }

    #[test]
    fn allowed_callers_needs_the_direct_caller() {
        let tool = |callers: &str| {
            format!(
                r#"{{"messages": [{{"role": "user", "content": "Hi"}}], "tools": [{{"name": "read"}},
                {{"name": "bash", "input_schema": {{"type": "object"}}, "allowed_callers": {callers}}}]}}"#
            )
        };
        for callers in ["null", r#"["direct"]"#, r#"["direct", "code_execution_20250825"]"#] {
            let chat = convert(&tool(callers));
            assert!(!crate::pyval::dumps_ascii(&chat).contains("allowed_callers"));
        }
        for callers in ["[]", r#""direct""#, "{}", "true", r#"["direct", 1]"#, r#"["code_execution_20250825"]"#] {
            let (message, param) = refused(&tool(callers));
            assert_eq!(param.as_deref(), Some("tools[1].allowed_callers"), "{callers}");
            assert!(message.contains("direct") && !message.contains("20250825"), "{message}");
        }
    }

    #[test]
    fn a_tool_round_maps_to_tool_messages_before_the_user_text() {
        let body = convert(
            r#"{"messages": [{"role": "user", "content": "Read a.py."},
            {"role": "assistant", "content": [{"type": "text", "text": "I will read it."},
              {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {"path": "a.py"}},
              {"type": "tool_use", "id": "toolu_2", "name": "bash", "input": {"command": "ls -la"}}]},
            {"role": "user", "content": [
              {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "line 1\n"}, {"type": "text", "text": "line 2"}]},
              {"type": "tool_result", "tool_use_id": "toolu_2", "is_error": true, "content": [{"type": "text", "text": "not found"}], "cache_control": {"type": "ephemeral"}},
              {"type": "text", "text": "Explain it."}]}]}"#,
        );
        let expected = j(r#"[{"role": "user", "content": [{"type": "text", "text": "Read a.py."}]},
            {"role": "assistant", "content": "I will read it.", "tool_calls": [
              {"id": "toolu_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}},
              {"id": "toolu_2", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls -la\"}"}}]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "line 1\nline 2"},
            {"role": "tool", "tool_call_id": "toolu_2", "content": "Error: not found"},
            {"role": "user", "content": [{"type": "text", "text": "Explain it."}]}]"#);
        assert!(py_eq(body.k("messages"), &expected), "{}", pyjson::dumps(&body));
    }

    #[test]
    fn tool_use_arguments_keep_non_ascii_text() {
        let body = convert(
            r#"{"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "a", "input": {"x": "\u00e9"}}]}]}"#,
        );
        let call = body.k("messages").n(0).k("tool_calls").n(0);
        assert_eq!(call.k("function").k("arguments").as_str(), Some("{\"x\": \"\u{e9}\"}"));
        assert!(call.k("function").k("name").is_null() && body.k("messages").n(0).k("content").is_null());
    }

    #[test]
    fn thinking_history_and_switches() {
        let body = convert(
            r#"{"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": [
              {"type": "thinking", "thinking": "Add them.", "signature": "sig"}, {"type": "redacted_thinking", "data": "zz"},
              {"type": "text", "text": "4"}]}], "thinking": {"type": "disabled"}}"#,
        );
        assert!(py_eq(
            body.k("messages").n(1),
            &j(r#"{"role": "assistant", "content": "4", "reasoning_content": "Add them."}"#)
        ));
        assert!(matches!(body.k("enable_thinking"), Value::Bool(false)));
        let body =
            convert(&format!(r#"{{"messages": {USER}, "thinking": {{"type": "enabled", "budget_tokens": 2048}}}}"#));
        assert!(matches!(body.k("enable_thinking"), Value::Bool(true)));
        let body = convert(&format!(r#"{{"messages": {USER}, "thinking": {{"type": "adaptive"}}}}"#));
        assert!(matches!(body.k("enable_thinking"), Value::Bool(true)));
    }

    #[test]
    fn a_thinking_only_assistant_turn_has_empty_content() {
        let body =
            convert(r#"{"messages": [{"role": "assistant", "content": [{"type": "thinking", "thinking": "T."}]}]}"#);
        assert!(py_eq(
            body.k("messages").n(0),
            &j(r#"{"role": "assistant", "content": "", "reasoning_content": "T."}"#)
        ));
    }

    #[test]
    fn tool_choice_forms_and_parallel_flag() {
        for (choice, expected) in [
            (r#"{"type": "auto"}"#, r#""auto""#),
            (r#"{"type": "none"}"#, r#""none""#),
            (r#"{"type": "any"}"#, r#""required""#),
            (r#"{"type": "tool", "name": "bash"}"#, r#"{"type": "function", "function": {"name": "bash"}}"#),
        ] {
            let body = convert(&format!(r#"{{"messages": {USER}, "tool_choice": {choice}}}"#));
            assert!(py_eq(body.k("tool_choice"), &j(expected)), "{choice}");
        }
        let body = convert(&format!(
            r#"{{"messages": {USER}, "tool_choice": {{"type": "auto", "disable_parallel_tool_use": true}}}}"#
        ));
        let keys: Vec<&String> = body.as_dict().expect("dict").keys().collect();
        assert_eq!(keys, ["messages", "parallel_tool_calls", "tool_choice"]);
        assert!(matches!(body.k("parallel_tool_calls"), Value::Bool(false)));
    }

    #[test]
    fn effort_and_ignored_fields() {
        // ANTHROPIC-06: metadata/service hints are ignored; generation controls are forwarded for validation;
        // container, mcp_servers, frequency and diagnostics are refused to match /v1/messages.
        let body = convert(&format!(
            r#"{{"messages": {USER}, "output_config": {{"effort": "max"}}, "max_tokens": 4096, "stream": false, "temperature": 0.7, "top_p": 0.9, "metadata": {{"user_id": "u"}}}}"#
        ));
        assert!(body.get("metadata").is_none());
        assert_eq!(body.k("reasoning_effort").as_str(), Some("max"));
        assert!(matches!(body.k("max_tokens"), Value::Int(4096)));
        assert!(matches!(body.k("stream"), Value::Bool(false)));
        for field in ["container", "mcp_servers", "frequency", "diagnostics"] {
            let (_, param) = refused(&format!(r#"{{"messages": {USER}, "{field}": {{}}}}"#));
            assert_eq!(param.as_deref(), Some(field));
        }
    }

    /// The converters of both routes: /v1/messages/count_tokens and /v1/messages.
    const ROUTES: [fn(&Value) -> R<Value>; 2] = [chat_body, crate::messages_api::chat_body];

    fn request(extra: &str) -> Value {
        j(&format!(r#"{{"messages": {USER}, "max_tokens": 16{extra}}}"#))
    }

    #[test]
    fn context_management_is_checked_and_changes_no_chat_field() {
        let limit = vec![r#"{"type": "clear_tool_uses_20250919"}"#; MAX_CONTEXT_EDITS].join(",");
        for route in ROUTES {
            let plain = route(&request("")).expect("a chat body");
            for value in [
                "null",
                "{}",
                r#"{"edits": null}"#,
                r#"{"edits": []}"#,
                r#"{"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}"#,
                r#"{"edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 2}},
                    {"type": "clear_tool_uses_20250919", "trigger": {"type": "input_tokens", "value": 30000},
                     "keep": {"type": "tool_uses", "value": 3}, "clear_tool_inputs": true, "exclude_tools": ["read"]}]}"#,
                r#"{"edits": [{"type": "compact_20260112", "instructions": null}]}"#,
                r#"{"edits": [{"type": "an_edit_of_a_later_api_version-2.0"}]}"#,
                &format!(r#"{{"edits": [{{"type": "{}"}}]}}"#, "e".repeat(128)),
                &format!(r#"{{"edits": [{limit}]}}"#),
            ] {
                let body = request(&format!(r#", "context_management": {value}"#));
                assert!(py_eq(&route(&body).expect("a chat body"), &plain), "{value}");
            }
        }
    }

    #[test]
    fn malformed_context_management_is_refused_by_place() {
        let list = format!("context_management.edits must be a list of at most {MAX_CONTEXT_EDITS} edits.");
        let edit = |i: usize| {
            format!(
                "context_management.edits[{i}] needs a type of 1 to 128 letters, digits, underscores, periods, or hyphens."
            )
        };
        let object = || "context_management must be an object with edits only.".to_string();
        let over = vec![r#"{"type": "clear_tool_uses_20250919"}"#; MAX_CONTEXT_EDITS + 1].join(",");
        for (value, message) in [
            (r#""private_value""#, object()),
            ("[]", object()),
            ("7", object()),
            ("false", object()),
            (r#"{"edit": [{"type": "clear_thinking_20251015"}]}"#, object()),
            (r#"{"edits": [], "private_key": null}"#, object()),
            (r#"{"edits": {}}"#, list.clone()),
            (r#"{"edits": "private_value"}"#, list.clone()),
            (&format!(r#"{{"edits": [{over}]}}"#), list),
            (r#"{"edits": ["private_value"]}"#, edit(0)),
            (r#"{"edits": [null]}"#, edit(0)),
            (r#"{"edits": [{}]}"#, edit(0)),
            (r#"{"edits": [{"type": ""}]}"#, edit(0)),
            (r#"{"edits": [{"type": "  "}]}"#, edit(0)),
            (r#"{"edits": [{"type": "clear\nthinking"}]}"#, edit(0)),
            (r#"{"edits": [{"type": "clear\u0000"}]}"#, edit(0)),
            (r#"{"edits": [{"type": "\u00e9dit"}]}"#, edit(0)),
            (&format!(r#"{{"edits": [{{"type": "{}"}}]}}"#, "e".repeat(129)), edit(0)),
            (r#"{"edits": [{"type": "clear_thinking_20251015"}, {"type": 1}]}"#, edit(1)),
        ] {
            for route in ROUTES {
                let error = route(&request(&format!(r#", "context_management": {value}"#))).expect_err(value);
                assert_eq!((error.status, error.param.as_deref()), (400, Some("context_management")), "{value}");
                assert_eq!(error.message, message, "{value}");
            }
        }
    }

    /// The count comes first: no entry of a list that is too long is read or converted.
    #[test]
    fn more_than_256_tools_are_refused_before_any_is_read() {
        let list = |first: &str, count: usize| {
            let rest = (1..count).map(|i| format!(r#"{{"name": "t{i}"}}"#)).collect::<Vec<_>>().join(", ");
            request(&format!(r#", "tools": [{first}, {rest}]"#))
        };
        for route in ROUTES {
            let body = route(&list(r#"{"name": "t0"}"#, 256)).expect("a chat body");
            assert_eq!(body.get("tools").and_then(Value::as_list).map(<[Value]>::len), Some(256));
            for first in [r#"{"name": "t0"}"#, r#"{"canary": 1}"#, "null"] {
                let error = route(&list(first, 257)).expect_err("a 400");
                assert_eq!((error.status, error.param.as_deref()), (400, Some("tools")), "{first}");
                assert_eq!(error.message, "tools must be a list of at most 256 functions.", "{first}");
            }
        }
    }

    #[test]
    fn a_deferred_tool_is_converted_like_any_other_tool() {
        let tools = |flag: &str| {
            request(&format!(
                r#", "tools": [{{"name": "read", "strict": true, "input_schema": {{"type": "object"}}{flag}}}, {{"name": "bash"{flag}}}]"#
            ))
        };
        for route in ROUTES {
            let plain = route(&tools("")).expect("a chat body");
            for flag in ["true", "false", "null"] {
                let body = route(&tools(&format!(r#", "defer_loading": {flag}"#))).expect("a chat body");
                assert!(py_eq(&body, &plain), "{flag}: the chat path applies the same tool and grammar limits");
            }
            for flag in [r#""private_value""#, "1", "0", "{}", "[]"] {
                let body = format!(r#", "tools": [{{"name": "read"}}, {{"name": "bash", "defer_loading": {flag}}}]"#);
                let error = route(&request(&body)).expect_err(flag);
                assert_eq!((error.status, error.param.as_deref()), (400, Some("tools[1].defer_loading")), "{flag}");
                assert_eq!(error.message, "tools[1].defer_loading must be true or false.", "{flag}");
            }
            // The search tool of the hosted API stays refused, so its deferred tools cannot wait for a search.
            let search = r#", "tools": [{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}, {"name": "bash", "defer_loading": true}]"#;
            assert_eq!(route(&request(search)).expect_err("a server tool").param.as_deref(), Some("tools"));
        }
    }

    fn search_result(content: &str) -> String {
        format!(
            r#"{{"max_tokens": 16, "messages": [{{"role": "user", "content": "Q"}}, {{"role": "assistant", "content": [{{"type": "tool_use", "id": "t", "name": "ToolSearch", "input": {{}}}}]}},
            {{"role": "user", "content": [{{"type": "tool_result", "tool_use_id": "t", "content": {content}}}]}}]}}"#
        )
    }

    #[test]
    fn a_tool_reference_names_the_loaded_tool() {
        for route in ROUTES {
            let body = search_result(
                r#"[{"type": "tool_reference", "tool_name": "mcp__demo__ping"}, {"type": "tool_reference", "tool_name": "WebFetch", "cache_control": null}, {"type": "text", "text": "2 of 9"}]"#,
            );
            let chat = route(&j(&body)).expect("a chat body");
            assert_eq!(
                chat.k("messages").n(2).k("content").as_str(),
                Some("Tool loaded: mcp__demo__ping\nTool loaded: WebFetch\n2 of 9")
            );
            let name = |name: &str| format!(r#"{{"type": "tool_reference", "tool_name": "{name}"}}"#);
            assert!(route(&j(&search_result(&format!("[{}]", name(&"n".repeat(128)))))).is_ok());
            for block in [
                r#"{"type": "tool_reference"}"#.to_string(),
                r#"{"type": "tool_reference", "tool_name": 1}"#.into(),
                r#"{"type": "tool_reference", "tool_name": "a", "other": 1}"#.into(),
                name(""),
                name(" "),
                name("two words"),
                name(r"ping\nTool loaded: other"),
                name(r"ping\u0000"),
                name(r"p\u00efng"),
                name(&"n".repeat(129)),
            ] {
                let error = route(&j(&search_result(&format!("[{block}]")))).expect_err(&block);
                assert_eq!((error.status, error.param.as_deref()), (400, Some("messages")), "{block}");
                assert!(!error.message.contains("Tool loaded"), "the error repeats no client value: {}", error.message);
            }
            // A tool_reference is a part of a tool result, never of a message.
            let message = r#"{"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "tool_reference", "tool_name": "a"}]}]}"#;
            assert_eq!(route(&j(message)).expect_err("a message block").param.as_deref(), Some("messages"));
        }
    }

    #[test]
    fn a_cache_mark_after_a_tool_reference_counts_the_reference_text() {
        let marked = j(&search_result(
            r#"[{"type": "tool_reference", "tool_name": "a"}, {"type": "tool_reference", "tool_name": "mcp__demo__ping"}, {"type": "text", "text": "bc", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "tail"}]"#,
        ));
        let chat = chat_body(&marked).expect("a chat body");
        let end = chat.k("messages").n(2).k("content").as_str().and_then(|text| text.find("tail"));
        let expected = CacheBreakpoint::MessagePart { msg_idx: 2, part_idx: 2, text_byte_end: end };
        assert!(end.is_some());
        assert_eq!(extract_cache_breakpoints(&marked), [expected]);
    }

    #[test]
    fn strict_maps_to_the_function_and_null_is_absent() {
        let body = convert(&format!(r#"{{"messages": {USER}, "tools": [{{"name": "add", "strict": true}}]}}"#));
        assert!(matches!(body.k("tools").n(0).k("function").k("strict"), Value::Bool(true)));
        let body = convert(&format!(r#"{{"messages": {USER}, "tools": [{{"name": "add", "strict": null}}]}}"#));
        assert!(body.k("tools").n(0).k("function").get("strict").is_none());
        for value in [r#""secret""#, "1", "[true]"] {
            let (message, param) =
                refused(&format!(r#"{{"messages": {USER}, "tools": [{{"name": "add", "strict": {value}}}]}}"#));
            assert_eq!((message.as_str(), param.as_deref()), ("A tool's strict must be true or false.", Some("tools")));
        }
    }

    #[test]
    fn output_format_maps_to_response_format() {
        let body = convert(&format!(
            r#"{{"messages": {USER}, "output_config": {{"format": {{"type": "json_schema", "schema": {{"type": "object"}}}}}}}}"#
        ));
        assert_eq!(
            pyjson::dumps(body.k("response_format")),
            r#"{"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}"#
        );
    }

    #[test]
    fn images_map_to_image_url_parts() {
        let body = convert(
            r#"{"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
              {"type": "image", "source": {"type": "url", "url": "http://x/a.png"}}]}]}"#,
        );
        let expected = j(r#"[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "image_url", "image_url": {"url": "http://x/a.png"}}]"#);
        assert!(py_eq(body.k("messages").n(0).k("content"), &expected));
        let body = convert(
            r#"{"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": true, "content": [
              {"type": "image", "source": {"type": "url", "url": "u"}}]}]}]}"#,
        );
        let expected = j(r#"[{"type": "text", "text": "Error: "}, {"type": "image_url", "image_url": {"url": "u"}}]"#);
        assert!(py_eq(body.k("messages").n(0).k("content"), &expected));
    }

    /// test_count_refuses_bad_requests_with_the_server_error_object and
    /// test_system_blocks_need_type_text_and_errors_echo_no_block_type, at the converter.
    #[test]
    fn refused_bodies_name_the_field_and_never_the_client_value() {
        let cases: [(&str, &str, Option<&str>); 22] = [
            (r#"{"messages": []}"#, "messages must be a nonempty list.", Some("messages")),
            (
                r#"{"messages": [{"role": "tool", "content": "x"}]}"#,
                "Message roles must be system, user, or assistant.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]}"#,
                "User content supports text, image, and tool_result blocks.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "hi"}], "unknown_field": 1, "a_field": 2}"#,
                "a_field is not supported by count_tokens.",
                Some("a_field"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "web_search_20250305", "name": "w"}]}"#,
                "Each tool needs name, description, and input_schema. Server tools are not supported.",
                Some("tools"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "maybe"}}"#,
                "thinking type must be enabled, disabled, or adaptive.",
                Some("thinking"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled", "budget_tokens": 1}}"#,
                "Use type, display for active thinking, and budget_tokens for enabled thinking.",
                Some("thinking"),
            ),
            ("[]", "The request must be a JSON object.", None),
            (
                r#"{"system": [{"type": "image", "text": "hi"}], "messages": [{"role": "user", "content": "hi"}]}"#,
                "This content supports text blocks only.",
                Some("messages"),
            ),
            (
                r#"{"system": [{"text": "hi"}], "messages": [{"role": "user", "content": "hi"}]}"#,
                "This content supports text blocks only.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "text", "text": "x", "extra": 1}]}]}"#,
                "A content block has unsupported fields.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "assistant", "content": [{"type": "COUNTCANARY", "text": "hi"}]}]}"#,
                "Assistant content supports text, thinking, and tool_use blocks.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": 5}]}"#,
                "Message content must be text or a list of content blocks.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": ""}]}]}"#,
                "A tool_result block needs a tool_use_id.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "is_error": 1}]}]}"#,
                "tool_result is_error must be true or false.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "A"}}]}]}"#,
                "A base64 image source needs media_type and data.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": 5}}]}]}"#,
                "An image source must be base64 or url.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "x", "name": "n"}]}"#,
                "Each message needs role and content only.",
                Some("messages"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "auto", "name": "n"}}"#,
                "tool_choice type must be auto, none, any, or tool.",
                Some("tool_choice"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "x"}], "tool_choice": {"type": "auto", "disable_parallel_tool_use": 0}}"#,
                "disable_parallel_tool_use must be true or false.",
                Some("tool_choice"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "x"}], "output_config": {"effort": "low", "x": 1}}"#,
                "output_config supports effort and format only.",
                Some("output_config"),
            ),
            (
                r#"{"messages": [{"role": "user", "content": "x"}], "output_config": {"format": {"type": "json_schema", "schema": {}, "name": "n"}}}"#,
                "output_config.format json_schema supports type and schema only.",
                Some("output_config.format"),
            ),
        ];
        for (body, message, param) in cases {
            let (got, got_param) = refused(body);
            assert_eq!((got.as_str(), got_param.as_deref()), (message, param), "{body}");
            assert!(!got.contains("COUNTCANARY"));
        }
    }

    #[test]
    fn count_tokens_matches_messages_when_think_false_combines_with_effort_or_thinking() {
        use crate::api::{validate_request, ValidateOptions};
        let opts = ValidateOptions { default_thinking: true, ..ValidateOptions::new("m") };

        // think: false alongside output_config.effort must keep thinking enabled on both endpoints.
        for extra in [
            r#""output_config": {"effort": "high"}, "think": false"#,
            r#""output_config": {"effort": "high"}, "extra_body": {"think": false}"#,
        ] {
            let count_raw = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#);
            let msg_raw = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 16, {extra}}}"#);
            let count_body = chat_body(&j(&count_raw)).unwrap();
            let msg_body = crate::messages_api::chat_body(&j(&msg_raw)).unwrap();
            let count_req = validate_request(&count_body, "chat", &opts).unwrap();
            let msg_req = validate_request(&msg_body, "chat", &opts).unwrap();
            assert_eq!(count_req.enable_thinking, msg_req.enable_thinking, "{extra}");
            assert!(count_req.enable_thinking, "{extra}");
            assert_eq!(count_req.reasoning_effort, msg_req.reasoning_effort, "{extra}");
        }

        // think: false alongside thinking.type=enabled must conflict (400) on both endpoints.
        for extra in [
            r#""thinking": {"type": "enabled", "budget_tokens": 1024}, "think": false"#,
            r#""thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "high"}, "think": false"#,
        ] {
            let count_raw = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#);
            let msg_raw = format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 16, {extra}}}"#);
            let count_res = chat_body(&j(&count_raw)).and_then(|b| validate_request(&b, "chat", &opts));
            let msg_res = crate::messages_api::chat_body(&j(&msg_raw)).and_then(|b| validate_request(&b, "chat", &opts));
            assert!(count_res.is_err(), "count_tokens should refuse conflict: {extra}");
            assert!(msg_res.is_err(), "messages should refuse conflict: {extra}");
            assert_eq!(count_res.unwrap_err().status, msg_res.unwrap_err().status);
        }

        // think: false alongside thinking.type=disabled must agree (thinking disabled) on both endpoints.
        let extra = r#""thinking": {"type": "disabled"}, "output_config": {"effort": "high"}, "think": false"#;
        let count_body = chat_body(&j(&format!(r#"{{"messages": [{{"role": "user", "content": "hi"}}], {extra}}}"#))).unwrap();
        let msg_body = crate::messages_api::chat_body(&j(&format!(
            r#"{{"messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 16, {extra}}}"#
        )))
        .unwrap();
        let count_req = validate_request(&count_body, "chat", &opts).unwrap();
        let msg_req = validate_request(&msg_body, "chat", &opts).unwrap();
        assert_eq!(count_req.enable_thinking, msg_req.enable_thinking);
        assert!(!count_req.enable_thinking);
    }

    #[test]
    fn extract_cache_breakpoints_aligns_system_tools_and_expanded_tool_results() {
        let raw = j(r#"{
            "model": "m",
            "system": [
                {"type": "text", "text": "Static prefix. ", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Dynamic date: 2026-12-23", "cache_control": {}}
            ],
            "tools": [
                {"name": "read", "description": "Read", "input_schema": {"type": "object"}},
                {"name": "write", "description": "Write", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral", "ttl": "5m"}}
            ],
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "plan"},
                    {"type": "text", "text": "calling", "cache_control": {"type": "ephemeral"}},
                    {"type": "tool_use", "id": "t1", "name": "read", "input": {}},
                    {"type": "tool_use", "id": "t2", "name": "write", "input": {}, "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "is_error": true, "content": [
                        {"type": "text", "text": "fail ", "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": "details"}
                    ]},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "ok", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Part A. ", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Part B."}
                ]}
            ]
        }"#);
        let converted = chat_body(&raw).expect("valid body");
        let msgs = converted.get("messages").and_then(Value::as_list).unwrap();
        // 0: system, 1: user("start"), 2: assistant, 3: tool(t1), 4: tool(t2), 5: user("Part A. Part B.")
        assert_eq!(msgs.len(), 6);
        assert_eq!(msgs[0].get("role").and_then(Value::as_str), Some("system"));
        assert_eq!(msgs[3].get("role").and_then(Value::as_str), Some("tool"));
        assert_eq!(msgs[4].get("role").and_then(Value::as_str), Some("tool"));
        assert_eq!(msgs[5].get("role").and_then(Value::as_str), Some("user"));

        let bps = extract_cache_breakpoints(&raw);
        assert_eq!(
            bps,
            vec![
                CacheBreakpoint::Tool(1),
                CacheBreakpoint::MessagePart { msg_idx: 0, part_idx: 0, text_byte_end: Some("Static prefix. ".len()) },
                CacheBreakpoint::MessagePart { msg_idx: 2, part_idx: 0, text_byte_end: Some("calling".len()) },
                CacheBreakpoint::Message(2),
                CacheBreakpoint::MessagePart {
                    msg_idx: 3,
                    part_idx: 1, // shifted by prepended "Error: "
                    text_byte_end: Some("Error: fail ".len()),
                },
                CacheBreakpoint::Message(4),
                CacheBreakpoint::MessagePart { msg_idx: 5, part_idx: 0, text_byte_end: Some("Part A. ".len()) },
            ]
        );
    }

    #[test]
    fn sec03_cache_control_breakpoints_capped_at_16_across_routes_and_extractor() {
        let make_body = |n: usize| {
            let blocks: Vec<Value> = (0..n)
                .map(|i| {
                    Value::Dict(dict! {
                        "type" => "text",
                        "text" => format!("part {i} "),
                        "cache_control" => dict! {"type" => "ephemeral"}
                    })
                })
                .collect();
            Value::Dict(dict! {
                "max_tokens" => 16i64,
                "messages" => vec![Value::Dict(dict! {"role" => "user", "content" => blocks})]
            })
        };

        // 16 marks pass on both /v1/messages/count_tokens and /v1/messages.
        let body16 = make_body(16);
        for route in ROUTES {
            assert!(route(&body16).is_ok());
        }
        assert_eq!(extract_cache_breakpoints(&body16).len(), 16);
        assert_eq!(try_extract_cache_breakpoints_with_messages(&body16, &[]).unwrap().len(), 16);

        // 17 and 1,000 marks fail with 400 on param "cache_control", and extractor caps at 16.
        for n in [17usize, 1000usize] {
            let over = make_body(n);
            for route in ROUTES {
                let err = route(&over).expect_err("over 16 breakpoints must fail");
                assert_eq!((err.status, err.param.as_deref()), (400, Some("cache_control")), "n={n}");
                assert_eq!(err.message, "At most 16 cache_control breakpoints are supported.");
            }
            assert_eq!(
                try_extract_cache_breakpoints_with_messages(&over, &[]).expect_err("strict extractor must fail").param.as_deref(),
                Some("cache_control")
            );
            assert_eq!(extract_cache_breakpoints(&over).len(), 16, "extractor must cap at 16 for n={n}");
        }

        // Mixed marks spread across tools (4) + system (4) + assistant (4) + user tool_result & text (5) = 17 -> fail.
        let tools: Vec<Value> = (0..4)
            .map(|i| {
                Value::Dict(dict! {
                    "name" => format!("t{i}"),
                    "input_schema" => dict! {"type" => "object"},
                    "cache_control" => dict! {"type" => "ephemeral"}
                })
            })
            .collect();
        let system: Vec<Value> = (0..4)
            .map(|i| {
                Value::Dict(dict! {
                    "type" => "text",
                    "text" => format!("sys {i}"),
                    "cache_control" => dict! {"type" => "ephemeral"}
                })
            })
            .collect();
        let asst_blocks: Vec<Value> = (0..4)
            .map(|i| {
                Value::Dict(dict! {
                    "type" => "tool_use",
                    "id" => format!("id_{i}"),
                    "name" => format!("t{i}"),
                    "input" => Dict::new(),
                    "cache_control" => dict! {"type" => "ephemeral"}
                })
            })
            .collect();
        let mut user_blocks: Vec<Value> = (0..4)
            .map(|i| {
                Value::Dict(dict! {
                    "type" => "tool_result",
                    "tool_use_id" => format!("id_{i}"),
                    "content" => "ok",
                    "cache_control" => dict! {"type" => "ephemeral"}
                })
            })
            .collect();
        let mixed16 = Value::Dict(dict! {
            "max_tokens" => 16i64,
            "tools" => tools.clone(),
            "system" => system.clone(),
            "messages" => vec![
                Value::Dict(dict! {"role" => "user", "content" => "go"}),
                Value::Dict(dict! {"role" => "assistant", "content" => asst_blocks.clone()}),
                Value::Dict(dict! {"role" => "user", "content" => user_blocks.clone()}),
            ]
        });
        assert!(chat_body(&mixed16).is_ok());
        user_blocks.push(Value::Dict(dict! {
            "type" => "text",
            "text" => "17th mark",
            "cache_control" => dict! {"type" => "ephemeral"}
        }));
        let mixed17 = Value::Dict(dict! {
            "max_tokens" => 16i64,
            "tools" => tools,
            "system" => system,
            "messages" => vec![
                Value::Dict(dict! {"role" => "user", "content" => "go"}),
                Value::Dict(dict! {"role" => "assistant", "content" => asst_blocks}),
                Value::Dict(dict! {"role" => "user", "content" => user_blocks}),
            ]
        });
        let err = chat_body(&mixed17).expect_err("17 mixed marks must fail");
        assert_eq!((err.status, err.param.as_deref()), (400, Some("cache_control")));
    }

    /// One user turn after a short one, with a tool result for each ID. The results at `marked` carry a cache mark.
    fn result_turn(ids: &[String], marked: &[usize]) -> Value {
        let mut blocks: Vec<Value> = ids
            .iter()
            .map(|id| Value::Dict(dict! {"type" => "tool_result", "tool_use_id" => id.as_str(), "content" => "ok"}))
            .collect();
        for &at in marked {
            let Value::Dict(block) = &mut blocks[at] else { unreachable!("a block is a dict") };
            block.insert("cache_control".into(), Value::Dict(dict! {"type" => "ephemeral"}));
        }
        let turn = |content: Value| Value::Dict(dict! {"role" => "user", "content" => content});
        Value::Dict(dict! {
            "max_tokens" => 16i64, "messages" => vec![turn(Value::str("start")), turn(Value::List(blocks))]
        })
    }

    fn message_of(id: &str, role: &str) -> Value {
        Value::Dict(dict! {"role" => role, "tool_call_id" => id, "content" => "ok"})
    }

    #[test]
    fn anthropic_prevalidation_many_tool_results_is_linear_and_matches_reordered_suffix_min() {
        const COUNT: usize = 10_000;
        const HALF: usize = COUNT / 2;
        let ids: Vec<String> = (0..COUNT).map(|i| format!("call_{i}")).collect();
        for route in ROUTES {
            assert!(route(&result_turn(&ids, &[])).is_ok());
        }
        let marks = [0, HALF, COUNT - 1];
        let body = result_turn(&ids, &marks);
        for route in ROUTES {
            assert!(route(&body).is_ok());
        }
        let client_order: Vec<_> = marks.iter().map(|at| CacheBreakpoint::Message(1 + at)).collect();
        assert_eq!(extract_cache_breakpoints(&body), client_order);

        let messages = |order: &mut dyn Iterator<Item = usize>| {
            let results = order.map(|i| message_of(&ids[i], "tool"));
            std::iter::once(message_of("", "user")).chain(results).collect::<Vec<_>>()
        };
        // Reversed: the last result comes first, so each mark before it ends the prefix at the first user turn.
        let reversed = messages(&mut (0..COUNT).rev());
        let expected = [0, 0, 1].map(CacheBreakpoint::Message);
        assert_eq!(extract_cache_breakpoints_with_messages(&body, &reversed), expected);
        // Rotated by one half: only the marks of the second half keep their own message.
        let rotated = messages(&mut (HALF..COUNT).chain(0..HALF));
        let expected = [0, 1, HALF].map(CacheBreakpoint::Message);
        assert_eq!(extract_cache_breakpoints_with_messages(&body, &rotated), expected);

        let over = result_turn(&ids, &(COUNT - 17..COUNT).collect::<Vec<_>>());
        for route in ROUTES {
            let error = route(&over).expect_err("17 marks");
            assert_eq!((error.status, error.param.as_deref()), (400, Some("cache_control")));
        }
        assert!(try_extract_cache_breakpoints_with_messages(&over, &reversed).is_err());
    }

    proptest! {
        /// The first tool message with the ID of a result holds that result. Without one, the order of the client
        /// applies. A later result in front of it moves the mark to the message before the first such result.
        #[test]
        fn a_mark_on_a_result_follows_a_direct_search(
            blocks in prop::collection::vec(0..6usize, 1..14),
            messages in prop::collection::vec((0..8usize, prop::bool::weighted(0.8)), 0..14),
        ) {
            let ids: Vec<String> = blocks.iter().map(|id| format!("call_{id}")).collect();
            let body = result_turn(&ids, &(0..ids.len()).collect::<Vec<_>>());
            let results = messages.iter().map(|&(id, tool)| {
                message_of(&format!("call_{id}"), if tool { "tool" } else { "assistant" })
            });
            let normalized: Vec<Value> = std::iter::once(message_of("", "user")).chain(results).collect();
            let places: Vec<usize> = blocks
                .iter()
                .enumerate()
                .map(|(n, id)| 1 + messages.iter().position(|m| *m == (*id, true)).unwrap_or(n))
                .collect();
            let expected: Vec<CacheBreakpoint> = (0..places.len())
                .map(|n| match places[n + 1..].iter().min() {
                    Some(&first) if first < places[n] => CacheBreakpoint::Message(first - 1),
                    _ => CacheBreakpoint::Message(places[n]),
                })
                .collect();
            prop_assert_eq!(extract_cache_breakpoints_with_messages(&body, &normalized), expected);
        }
    }
}
