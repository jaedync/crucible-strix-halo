//! Mistral v15 text framing. Inputs are the server's normalized OpenAI messages.
use super::{control, ARGS, END_THINK, EOS, IMAGE, THINK, TOOL_CALLS};
use crate::exact_cache::ExactCache;
use crate::pyjson::{self, DumpOptions};
use crate::reply_marks::{reply_text, Marks, ReplyMemory};
use crate::segment_text::SegmentText;
use crate::{Error, Result, Value};
use std::borrow::Borrow;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Debug, PartialEq, Eq)]
pub enum Segment {
    Control(u32),
    Text(SegmentText),
}
use Segment::{Control, Text};

/// For display only. Encoding this string would lose the distinction between text and controls.
pub fn render(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| match s {
            Control(id) => control(*id).unwrap_or_default(),
            Text(text) => text.as_str(),
        })
        .collect()
}

fn json(value: &Value) -> Result<String> {
    pyjson::dumps_with(value, &DumpOptions::python(false)).map_err(|e| Error::Value(e.to_string()))
}

fn field<'a>(message: &'a Value, key: &str) -> Result<&'a str> {
    message.get(key).and_then(Value::as_str).ok_or_else(|| Error::Value(format!("Missing {key} in chat history.")))
}

fn content(message: &Value) -> Result<String> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::List(parts)) => parts.iter().map(|p| field(p, "text")).collect(),
        _ => Err(Error::Value("NemoChonk requires text messages.".into())),
    }
}

fn is_image_part(part: &Value) -> bool {
    match part.get("type") {
        Some(Value::Str(t)) => matches!(t.as_str(), "image" | "image_url"),
        None | Some(Value::Null) => {
            matches!(part.get("image"), Some(v) if !matches!(v, Value::Null))
                || matches!(part.get("image_url"), Some(v) if !matches!(v, Value::Null))
        }
        _ => false,
    }
}

/// Emit text and image placeholders from one message. Consecutive non-empty text chunks across
/// merged user messages are separated by `\n\n` while image parts emit `Control(IMAGE)` in order.
fn emit_message_content(
    out: &mut Vec<Segment>,
    message: &Value,
    text: &mut String,
    had_content: &mut bool,
    allow_images: bool,
) -> Result<()> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Str(s)) => {
            if !s.is_empty() {
                if *had_content && !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(s);
                *had_content = true;
            }
            Ok(())
        }
        Some(Value::List(parts)) => {
            let mut need_sep = *had_content && !text.is_empty();
            for part in parts {
                if is_image_part(part) {
                    if !allow_images {
                        return Err(Error::Value("Images are supported in user and tool messages only.".into()));
                    }
                    if !text.is_empty() {
                        out.push(Text(std::mem::take(text).into()));
                    }
                    out.push(Control(IMAGE));
                    *had_content = true;
                    need_sep = false;
                } else {
                    let piece = field(part, "text")?;
                    if !piece.is_empty() {
                        if need_sep {
                            text.push_str("\n\n");
                            need_sep = false;
                        }
                        text.push_str(piece);
                        *had_content = true;
                    }
                }
            }
            Ok(())
        }
        _ => Err(Error::Value("NemoChonk requires text or image messages.".into())),
    }
}

/// The JSON text of the tool definitions. Agent clients send the same tools with every turn.
fn available(tools: &[Value]) -> Result<Arc<Arc<str>>> {
    static DEFINITIONS: ExactCache<Arc<str>> = ExactCache::new();
    DEFINITIONS.get_or_compute("", &[tools], |text| text.len(), || definitions_json(tools).map(Arc::from))
}

/// json.dumps of [{"type": "function", "function": {"name", "description", "parameters"}}, ...], without a copy of the
/// schemas.
fn definitions_json(tools: &[Value]) -> Result<String> {
    let options = DumpOptions::python(false);
    let mut out = String::from("[");
    for (at, tool) in tools.iter().enumerate() {
        let f = tool.get("function").ok_or_else(|| Error::Value("Missing function definition.".into()))?;
        if at > 0 {
            out.push_str(", ");
        }
        out.push_str(r#"{"type": "function", "function": {"name": "#);
        pyjson::write_string(&mut out, field(f, "name")?, false);
        out.push_str(r#", "description": "#);
        pyjson::write_string(&mut out, f.get("description").and_then(Value::as_str).unwrap_or_default(), false);
        out.push_str(r#", "parameters": "#);
        match f.get("parameters").filter(|p| !p.is_null()) {
            Some(schema) => pyjson::dumps_append(&mut out, schema, &options).map_err(|e| Error::Value(e.to_string()))?,
            None => out.push_str("{}"),
        }
        out.push_str("}}");
    }
    out.push(']');
    Ok(out)
}

fn emit_call(out: &mut Vec<Segment>, call: &Value) -> Result<()> {
    let f = call.get("function").ok_or_else(|| Error::Value("Missing function in tool call.".into()))?;
    let args = match f.get("arguments") {
        // A client can leave out the arguments of a function that takes none.
        None | Some(Value::Null) => Some(Value::Dict(Default::default())),
        Some(Value::Str(s)) if s.trim().is_empty() => Some(Value::Dict(Default::default())),
        Some(Value::Str(s)) => pyjson::loads_with(s, crate::tools::output::strict_json()).ok(),
        other => other.cloned(),
    }
    .filter(|v| v.as_dict().is_some())
    .ok_or_else(|| Error::Value("Tool arguments must be a JSON object.".into()))?;
    out.extend([Control(TOOL_CALLS), Text(field(f, "name")?.into()), Control(ARGS), Text(json(&args)?.into())]);
    Ok(())
}

/// Emit an earlier reply with the call controls that the model wrote in it.
fn emit_marked_reply(out: &mut Vec<Segment>, reply: &str, controls: Marks<u32>, text: &mut String) {
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    let mut from = 0;
    for (at, id) in controls {
        text.push_str(&reply[from..at]);
        if !text.is_empty() {
            out.push(Text(std::mem::take(text).into()));
        }
        out.push(Control(id));
        from = at;
    }
    text.push_str(&reply[from..]);
}

pub fn prompt(
    messages: &[Value],
    tools: &[Value],
    effort: Option<&str>,
    preserve_thinking: bool,
) -> Result<Vec<Segment>> {
    prompt_with_replies(messages, tools, effort, preserve_thinking, None)
}

/// Append an empty `[THINK][/THINK]` close pair after `[/INST]` (4) or `[/TOOL_RESULTS]` (8)
/// so a generation prompt with thinking disabled answers directly.
pub fn append_empty_think(segments: &mut Vec<Segment>) {
    if matches!(segments.last(), Some(Control(4 | 8))) {
        segments.extend([Control(THINK), Control(END_THINK)]);
    }
}

/// Insert the definitions and settings only at the first user turn. The model generates its own
/// optional [THINK] token. Generation with thinking disabled appends `[THINK][/THINK]` after
/// `[/INST]` (4) or `[/TOOL_RESULTS]` (8) via [`append_empty_think`].
/// `replies` gives the call controls of the earlier replies.
pub fn prompt_with_replies<M: Borrow<Value>>(
    messages: &[M],
    tools: &[Value],
    effort: Option<&str>,
    preserve_thinking: bool,
    replies: Option<&ReplyMemory<u32>>,
) -> Result<Vec<Segment>> {
    let effort = effort.unwrap_or("high");
    if !matches!(effort, "low" | "high" | "max") {
        return Err(Error::Value("NemoChonk reasoning_effort must be low, high, or max.".into()));
    }
    let mut out = vec![Control(1)];
    let mut first = true;
    let mut pending = Vec::new();
    let messages: Vec<&Value> = messages.iter().map(Borrow::borrow).collect();
    for group in
        messages.chunk_by(|a, b| a.get("role").and_then(Value::as_str) == b.get("role").and_then(Value::as_str))
    {
        let role = field(group[0], "role")?;
        match role {
            "system" => {
                for m in group {
                    out.extend([Control(17), Text(content(m)?.into()), Control(18)]);
                }
            }
            "user" | "assistant" => {
                if role == "user" {
                    if first {
                        if !tools.is_empty() {
                            out.extend([Control(5), Text(Arc::clone(&*available(tools)?).into()), Control(6)]);
                        }
                        let settings = format!(r#"{{"reasoning_effort": "{effort}"}}"#);
                        out.extend([Control(36), Text(settings.into()), Control(37)]);
                        first = false;
                    }
                    out.push(Control(3));
                }
                let mut text = String::new();
                let mut had_content = false;
                for m in group {
                    let mut thought = false;
                    if role == "assistant" && preserve_thinking {
                        if let Some(s) = m
                            .get("reasoning_content")
                            .or_else(|| m.get("reasoning"))
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            if !text.is_empty() {
                                out.push(Text(std::mem::take(&mut text).into()));
                            }
                            out.extend([Control(THINK), Text(s.into()), Control(END_THINK)]);
                            thought = true;
                        }
                    }
                    // Responses can split one reply around a thought. A fragment is not a complete remembered reply.
                    let reply = replies.filter(|_| group.len() == 1).and_then(|replies| {
                        let reply = reply_text(m)?;
                        let mut controls = replies.find(&reply);
                        if controls.is_empty() {
                            return None;
                        }
                        if thought {
                            // The think block above already opens and closes the thought, so a remembered leading
                            // [THINK][/THINK] pair would render a duplicate empty thought before the reply.
                            let leading = controls
                                .iter()
                                .take_while(|(at, id)| *at == 0 && matches!(*id, THINK | END_THINK))
                                .count();
                            controls.drain(..leading);
                        }
                        Some((reply, controls))
                    });
                    if let Some((reply, controls)) = reply {
                        emit_marked_reply(&mut out, &reply, controls, &mut text);
                        had_content = true;
                        continue;
                    }
                    emit_message_content(&mut out, m, &mut text, &mut had_content, role == "user")?;
                }
                if !text.is_empty() {
                    out.push(Text(text.into()));
                }
                if role == "user" {
                    out.push(Control(4));
                } else {
                    for call in group.iter().filter_map(|m| m.get("tool_calls")?.as_list()).flatten() {
                        pending.push(field(call, "id")?);
                        emit_call(&mut out, call)?;
                    }
                    out.push(Control(EOS));
                }
            }
            "tool" => {
                // In v15 neither calls nor results carry IDs. Preserve the pairing by sorting results.
                let mut by_id = HashMap::new();
                for m in group {
                    by_id.insert(field(m, "tool_call_id")?, m);
                }
                if group.len() != pending.len() {
                    return Err(Error::Value("Incomplete tool results.".into()));
                }
                for id in pending.drain(..) {
                    let m =
                        by_id.remove(id).ok_or_else(|| Error::Value("Tool result does not match a call.".into()))?;
                    out.push(Control(7));
                    let mut text = String::new();
                    let mut had_content = false;
                    emit_message_content(&mut out, m, &mut text, &mut had_content, true)?;
                    if !text.is_empty() {
                        out.push(Text(text.into()));
                    }
                    out.push(Control(8));
                }
            }
            _ => return Err(Error::Value("Unsupported role in NemoChonk chat.".into())),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dict;
    use proptest::prelude::*;

    /// The definitions as values, then their JSON text.
    fn copied_definitions(tools: &[Value]) -> Result<String> {
        let definition = |tool: &Value| -> Result<Value> {
            let f = tool.get("function").ok_or_else(|| Error::Value("Missing function definition.".into()))?;
            let function = Dict::from([
                ("name".into(), Value::str(field(f, "name")?)),
                ("description".into(), Value::str(f.get("description").and_then(Value::as_str).unwrap_or_default())),
                (
                    "parameters".into(),
                    f.get("parameters").filter(|p| !p.is_null()).cloned().unwrap_or_else(|| Value::Dict(Dict::new())),
                ),
            ]);
            let tool = [("type".into(), Value::str("function")), ("function".into(), Value::Dict(function))];
            Ok(Value::Dict(tool.into()))
        };
        json(&Value::List(tools.iter().map(definition).collect::<Result<_>>()?))
    }

    proptest! {
        #[test]
        fn definitions_equal_the_dump_of_their_values(tools in prop::collection::vec(prop::sample::select(&[
            r#"{"type":"function","function":{"name":"a"}}"#,
            r#"{"type":"function","function":{"name":"b","description":null,"parameters":null}}"#,
            r#"{"function":{"parameters":{"b":[1,1.0,true,null,-0.0],"a":{}},"description":"é \"q\"\n","name":"c","strict":true}}"#,
            r#"{"function":{"name":"c","description":"é","parameters":{"a":{},"b":[1,1.0]}}}"#,
            r#"{"function":{"name":"d","description":7,"parameters":[]}}"#,
            r#"{"function":{"description":"no name"}}"#,
            r#"{"type":"function"}"#,
        ][..]), 0..5)) {
            let tools: Vec<Value> = tools.into_iter().map(|text| pyjson::loads(text).unwrap()).collect();
            let expected = copied_definitions(&tools).map_err(|e| e.to_string());
            // The first request leaves no entry, the second one fills it, and the third one reads it.
            for _ in 0..3 {
                prop_assert_eq!(available(&tools).map(|text| text.to_string()).map_err(|e| e.to_string()), expected.clone());
            }
        }
    }
}
