use super::arguments::Declarations;
use super::render::{invalid, json, Writer};
use super::{json_type, strict_value};
use crate::{Result, Value};
use std::collections::{HashMap, HashSet};

type Calls<'a> = HashMap<&'a str, (usize, &'a str)>;

fn field<'a>(object: &'a Value, key: &str) -> Result<&'a str> {
    object.get(key).and_then(Value::as_str).ok_or_else(|| invalid(&format!("Expected string field: {key}")))
}

fn content(w: &mut Writer<'_>, msg: &Value, index: usize, assistant: bool) -> Result<()> {
    let Some(value) = msg.get("content").filter(|v| !v.is_null()) else {
        return if assistant { Ok(()) } else { Err(invalid("Missing message content")) };
    };
    if let Some(text) = value.as_str() {
        return w.text(text);
    }
    let parts = value.as_list().ok_or_else(|| invalid("Expected text or content parts"))?;
    // Adjacent parts form a single text run. Only typed media interrupts BPE.
    let mut run = String::new();
    for (part_index, part) in parts.iter().enumerate() {
        match field(part, "type")? {
            "text" => run.push_str(field(part, "text")?),
            // The server removes the URL after it decodes an image.
            kind @ ("image_url" | "image") if matches!(field(msg, "role")?, "user" | "tool") => {
                if kind == "image_url" {
                    let image = part.get("image_url").ok_or_else(|| invalid("Missing image reference"))?;
                    if image.get("url").unwrap_or(image).as_str().is_none_or(str::is_empty) {
                        return Err(invalid("Invalid image reference"));
                    }
                }
                w.text(&run)?;
                run.clear();
                w.image(index, part_index)?;
            }
            _ => return Err(invalid("Unsupported content part")),
        }
    }
    w.text(&run)
}

fn arguments(w: &mut Writer<'_>, function: &Value) -> Result<()> {
    let parsed;
    let value = match function.get("arguments") {
        Some(Value::Str(s)) => {
            parsed = strict_value(s)?;
            &parsed
        }
        Some(value) => value,
        None => return Err(invalid("Missing tool arguments")),
    };
    let args = value.as_dict().ok_or_else(|| invalid("Tool arguments must form an object"))?;
    for (key, arg) in args {
        w.open("argument", &[("key", key), ("type", json_type(arg))])?;
        match arg {
            Value::Str(s) => w.text(s)?,
            other => w.text(&json(other, false)?)?,
        }
        w.close("argument")?;
    }
    Ok(())
}

fn assistant<'a>(w: &mut Writer<'_>, msg: &'a Value, index: usize, seen: &mut HashSet<&'a str>) -> Result<Calls<'a>> {
    w.open("message", &[("role", "assistant")])?;
    if w.thinking() {
        w.open("think", &[])?;
        if let Some(reason) = msg.get("reasoning_content").filter(|v| !v.is_null()) {
            let text = reason.as_str().ok_or_else(|| invalid("Expected reasoning text"))?;
            if !text.trim().is_empty() {
                w.text(text)?;
            }
        }
        w.close("think")?;
    }
    w.open("response", &[])?;
    content(w, msg, index, true)?;
    w.close("response")?;
    let mut pending = Calls::new();
    if let Some(list) = msg.get("tool_calls").filter(|v| !v.is_null()) {
        let calls = list.as_list().ok_or_else(|| invalid("Expected a tool call list"))?;
        if !calls.is_empty() {
            w.open("tools", &[])?;
        }
        for (i, call) in calls.iter().enumerate() {
            let id = field(call, "id")?;
            let function = call.get("function").ok_or_else(|| invalid("Missing function"))?;
            let name = field(function, "name")?;
            if id.is_empty() || name.is_empty() || !seen.insert(id) {
                return Err(invalid("Empty or ambiguous tool call identity"));
            }
            pending.insert(id, (i + 1, name));
            if call.get("type").is_some_and(|v| v.as_str() != Some("function")) {
                return Err(invalid("Expected a function call"));
            }
            w.open("call", &[("tool", name), ("index", &(i + 1).to_string())])?;
            arguments(w, function)?;
            w.close("call")?;
        }
        if !calls.is_empty() {
            w.close("tools")?;
        }
    }
    w.close("message")?;
    Ok(pending)
}

fn results(w: &mut Writer<'_>, messages: &[Value], mut pending: Calls<'_>, mut index: usize) -> Result<usize> {
    let mut sorted = Vec::new();
    while let Some(msg) = messages.get(index).filter(|m| m.get("role").and_then(Value::as_str) == Some("tool")) {
        let id = field(msg, "tool_call_id")?;
        let (position, name) = pending.remove(id).ok_or_else(|| invalid("Unknown or repeated tool result ID"))?;
        if msg.get("name").is_some_and(|n| n.as_str() != Some(name)) {
            return Err(invalid("Tool result name does not match the call"));
        }
        sorted.push((position, name, index));
        index += 1;
    }
    if !pending.is_empty() {
        return Err(invalid("Missing tool result for a preceding call"));
    }
    sorted.sort_unstable_by_key(|entry| entry.0);
    for (position, name, source) in sorted {
        w.open("message", &[("role", "tool"), ("tool", name), ("index", &position.to_string())])?;
        content(w, &messages[source], source, false)?;
        w.close("message")?;
    }
    Ok(index)
}

pub(super) fn write<'a>(w: &mut Writer<'_>, messages: &'a [Value], declared: &mut Declarations<'a>) -> Result<()> {
    let mut index = 0;
    let mut seen = HashSet::new();
    while let Some(msg) = messages.get(index) {
        let role = match field(msg, "role")? {
            "assistant" => {
                let calls = assistant(w, msg, index, &mut seen)?;
                index = results(w, messages, calls, index + 1)?;
                continue;
            }
            "system" | "developer" => "system",
            "user" => "user",
            _ => return Err(invalid("Unsupported role or unmatched tool result")),
        };
        if let Some(tools) = msg.get("tools").filter(|v| !v.is_null()) {
            if role != "system" {
                return Err(invalid("Tools require a system message"));
            }
            let list = tools.as_list().ok_or_else(|| invalid("Expected tool declarations"))?;
            declared.add(list).map_err(|e| invalid(&e.to_string()))?;
            w.declare(tools, true)?;
            w.extend_tools(list);
            if msg.get("content").is_none_or(Value::is_null) {
                index += 1;
                continue;
            }
        }
        w.open("message", &[("role", role)])?;
        content(w, msg, index, false)?;
        w.close("message")?;
        index += 1;
    }
    Ok(())
}
