//! `--system-prompt-file`: prepend fixed text to the first system message of a chat request.
use super::*;
use std::borrow::Cow;

/// Prepend the --system-prompt-file text to the first system message, or add a leading system message.
/// A whitespace-only leading system message is replaced; a list of text parts gets a leading text part.
pub(super) fn with_system_prompt<'a>(messages: &'a [Value], system_prompt: Option<&str>) -> Cow<'a, [Value]> {
    let Some(prompt) = system_prompt else {
        return Cow::Borrowed(messages);
    };
    let mut out = Vec::with_capacity(messages.len() + 1);
    let mut iter = messages.iter();
    match iter.next() {
        Some(Value::Dict(first)) if first.get("role").and_then(Value::as_str) == Some("system") => {
            let mut merged = first.clone();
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
                    out.push(Value::Dict(crate::dict! {"role" => "system", "content" => prompt}));
                    out.push(Value::Dict(first.clone()));
                    out.extend(iter.cloned());
                    return Cow::Owned(out);
                }
            };
            merged.insert("content".into(), content);
            out.push(Value::Dict(merged));
            out.extend(iter.cloned());
        }
        first => {
            out.push(Value::Dict(crate::dict! {"role" => "system", "content" => prompt}));
            if let Some(first) = first {
                out.push(first.clone());
            }
            out.extend(iter.cloned());
        }
    }
    Cow::Owned(out)
}

pub(super) fn from_call(call: &Call<NativeObj>) -> Option<String> {
    match call.get("system_prompt") {
        Some(A::V(Value::Str(s))) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}
