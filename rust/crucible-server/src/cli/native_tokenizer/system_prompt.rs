//! `--system-prompt-file`: prepend fixed text to the first system message of a chat request.
use super::*;
use std::borrow::Cow;

/// Prepend the --system-prompt-file text to the first system message, or add a leading system message.
/// A whitespace-only leading system message is replaced; a list of text parts gets a leading text part.
pub(super) fn with_system_prompt<'a>(
    mut messages: Vec<Cow<'a, Value>>,
    system_prompt: Option<&str>,
) -> Vec<Cow<'a, Value>> {
    let Some(prompt) = system_prompt else {
        return messages;
    };
    let alone = || Cow::Owned(Value::Dict(crate::dict! {"role" => "system", "content" => prompt}));
    let first = messages.first().and_then(|first| first.as_dict());
    let Some(first) = first.filter(|m| m.get("role").and_then(Value::as_str) == Some("system")) else {
        messages.insert(0, alone());
        return messages;
    };
    let content = match first.get("content") {
        None | Some(Value::Null) => Value::str(prompt),
        Some(Value::Str(text)) if text.trim().is_empty() => Value::str(prompt),
        Some(Value::Str(text)) => Value::str(format!("{prompt}\n\n{text}")),
        Some(Value::List(parts)) => {
            let has_text =
                parts.iter().any(|p| p.get("text").and_then(Value::as_str).is_some_and(|t| !t.trim().is_empty()));
            if has_text {
                let mut merged_parts = Vec::with_capacity(parts.len() + 1);
                merged_parts.push(Value::Dict(crate::dict! {
                    "type" => "text",
                    "text" => format!("{prompt}\n\n")
                }));
                merged_parts.extend(parts.iter().cloned());
                Value::List(merged_parts)
            } else {
                Value::str(prompt)
            }
        }
        Some(_) => {
            messages.insert(0, alone());
            return messages;
        }
    };
    let mut merged = first.clone();
    merged.insert("content".into(), content);
    messages[0] = Cow::Owned(Value::Dict(merged));
    messages
}

pub(super) fn from_call(call: &Call<NativeObj>) -> Option<String> {
    match call.get("system_prompt") {
        Some(A::V(Value::Str(s))) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}
