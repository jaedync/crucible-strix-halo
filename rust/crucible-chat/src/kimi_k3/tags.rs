use crate::tools::{malformed, ToolError, ToolResult};

pub(super) enum Tag {
    Unknown,
    Think,
    EndThink,
    Response,
    EndResponse,
    Tools,
    EndTools,
    EndMessage,
    Call { name: String, position: usize },
    EndCall,
    Argument { key: String, kind: String },
    EndArgument,
    Json,
    EndJson,
}

pub(super) fn invalid() -> ToolError {
    malformed("Invalid XTML tag or channel order.", "parameter_tag")
}

// The lexer supplies the bytes between two dedicated controls. A literal
// spelling of a delimiter inside a quoted attribute stays ordinary text.
fn attributes(mut text: &str) -> ToolResult<Vec<(&str, String)>> {
    let mut items = Vec::new();
    while !text.is_empty() {
        if items.len() == 2 {
            return Err(invalid());
        }
        let rest = text.strip_prefix(' ').ok_or_else(invalid)?;
        let (key, value) = rest.split_once("=\"").ok_or_else(invalid)?;
        let (value, tail) = value.split_once('"').ok_or_else(invalid)?;
        items.push((key, value.replace("&quot;", "\"").replace("&amp;", "&")));
        text = tail;
    }
    Ok(items)
}

pub(super) fn parse(close: bool, text: &str) -> ToolResult<Tag> {
    if close {
        return Ok(match text {
            "message" => Tag::EndMessage,
            "think" => Tag::EndThink,
            "response" => Tag::EndResponse,
            "tools" => Tag::EndTools,
            "call" => Tag::EndCall,
            "argument" => Tag::EndArgument,
            "json" => Tag::EndJson,
            _ => Tag::Unknown,
        });
    }
    let split = text.find(' ').unwrap_or(text.len());
    let (name, rest) = text.split_at(split);
    // Unknown tags in a thought need not use the tool attribute grammar.
    if !matches!(name, "argument" | "call" | "think" | "response" | "tools" | "json" | "message") {
        return Ok(Tag::Unknown);
    }
    let attrs = attributes(rest)?;
    match (name, attrs.as_slice()) {
        ("think", []) => Ok(Tag::Think),
        ("response", []) => Ok(Tag::Response),
        ("tools", []) => Ok(Tag::Tools),
        ("json", []) => Ok(Tag::Json),
        ("json", [("type", t)]) if t == "object" => Ok(Tag::Json),
        ("call", [("tool", name), ("index", raw)]) if !name.is_empty() => {
            let position = raw.parse::<usize>().map_err(|_| invalid())?;
            if position == 0 || position.to_string() != *raw {
                return Err(invalid());
            }
            Ok(Tag::Call { name: name.clone(), position })
        }
        ("argument", [("key", key)]) => Ok(Tag::Argument { key: key.clone(), kind: "string".into() }),
        ("argument", [("key", key), ("type", kind)]) => Ok(Tag::Argument { key: key.clone(), kind: kind.clone() }),
        _ => Err(invalid()),
    }
}
