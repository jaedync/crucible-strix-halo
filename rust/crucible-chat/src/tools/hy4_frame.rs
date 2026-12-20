//! server/hy4_frame.py: read a Hy4-flash tool block by its structure (the Hy4 form of server/tool_frame.py).
//!
//! The call grammar of a strict tool (server/hy4_structured.py) gives a JSON value its schema's grammar, and a JSON
//! string can hold any tag. So the end of a strict value is its closing bracket or quote, and the end of a strict call
//! is not its first "</tool_call>". A raw string ends at its first "</arg_value>". A call that is not strict, or not
//! in the grammar's form, ends at its first "</tool_call>", as vLLM hy_v4_tool_parser reads it.
//!
//! Positions are byte offsets. Every Hy4 tool tag is ASCII, so each position falls on a character boundary.
use super::frame::{json_end, raw_string, skip, strict_parameters, Definitions, Scan};
use super::hy4::{ARG_KEY, ARG_KEY_END, ARG_VALUE, ARG_VALUE_END, CALL, CALLS, CALLS_END, CALL_END};
use super::schema::WorkBudget;
use super::ToolResult;
use crate::pystr;

/// hy4_frame.value_close: the "</arg_value>" that closes the value at text[pos..], Open, or Off when the text is
/// not in the grammar's form. raw: the value is raw text (tool_frame.raw_string). A raw value with no end tag is
/// Open (Python: find gives -1, which every caller reads as OPEN).
pub fn value_close(text: &str, pos: usize, raw: bool) -> Scan {
    if raw {
        return text[pos..].find(ARG_VALUE_END).map_or(Scan::Open, |i| Scan::At(pos + i));
    }
    let start = skip(text, pos);
    if start == text.len() {
        return Scan::Open;
    }
    let bytes = text.as_bytes();
    let end = if matches!(bytes[start], b'"' | b'[' | b'{') {
        match json_end(text, start) {
            Some(end) => end,
            None => return Scan::Open,
        }
    } else {
        // A number, true, false or null: it holds no tag.
        let mut end = start;
        while end < bytes.len() && b"0123456789+-.eEtruefalsn".contains(&bytes[end]) {
            end += 1;
        }
        end
    };
    let close = skip(text, end);
    if text[close..].starts_with(ARG_VALUE_END) {
        return Scan::At(close);
    }
    if ARG_VALUE_END.starts_with(&text[close..]) {
        Scan::Open
    } else {
        Scan::Off
    }
}

/// hy4_frame.name_end: (index, tag) of the first "<arg_key>" or "</tool_call>" after the name at text[pos..].
pub fn name_end(text: &str, pos: usize) -> Option<(usize, &'static str)> {
    [ARG_KEY, CALL_END].iter().filter_map(|tag| text[pos..].find(tag).map(|i| (pos + i, *tag))).min()
}

/// hy4_frame.strict_end: the "</tool_call>" that closes a strict call whose name is at text[pos..], Open, or Off
/// when the call is not a strict call in the grammar's form.
pub fn strict_end(text: &str, pos: usize, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
    let Some((mut index, _)) = name_end(text, pos) else { return Ok(Scan::Off) };
    let Some((properties, root)) = strict_parameters(pystr::strip(&text[pos..index]), definitions, b)? else {
        return Ok(Scan::Off);
    };
    loop {
        index = skip(text, index);
        if text[index..].starts_with(CALL_END) {
            return Ok(Scan::At(index));
        }
        if !text[index..].starts_with(ARG_KEY) {
            let rest = &text[index..];
            return Ok(if ARG_KEY.starts_with(rest) || CALL_END.starts_with(rest) { Scan::Open } else { Scan::Off });
        }
        let key_start = index + ARG_KEY.len();
        let Some(key_end) = text[key_start..].find(ARG_KEY_END).map(|i| key_start + i) else {
            // Match against declared property keys directly so keys containing `<` stay Open until `</arg_key>`.
            let rem = &text[key_start..];
            let partial = properties.as_dict().is_some_and(|p| {
                p.keys().any(|k| {
                    k.starts_with(rem) || rem.strip_prefix(k.as_str()).is_some_and(|tail| ARG_KEY_END.starts_with(tail))
                })
            });
            return Ok(if partial { Scan::Open } else { Scan::Off });
        };
        let key = &text[key_start..key_end];
        let value = key_end + ARG_KEY_END.len();
        if !text[value..].starts_with(ARG_VALUE) {
            return Ok(if ARG_VALUE.starts_with(&text[value..]) { Scan::Open } else { Scan::Off });
        }
        let Some(schema) = properties.get(key) else { return Ok(Scan::Off) };
        match value_close(text, value + ARG_VALUE.len(), raw_string(schema, root, b)?) {
            Scan::At(close) => index = close + ARG_VALUE_END.len(),
            other => return Ok(other),
        }
    }
}

/// hy4_frame.call_end: the "</tool_call>" that closes the call at text[start..] (it starts with "<tool_call>"), or
/// Open.
pub fn call_end(text: &str, start: usize, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
    let from = start + CALL.len();
    match strict_end(text, from, definitions, b)? {
        Scan::Off => Ok(text[from..].find(CALL_END).map_or(Scan::Open, |i| Scan::At(from + i))),
        other => Ok(other),
    }
}

/// hy4_frame.block_end: for a tool block (text starts with "<tool_calls>"), the index of its "</tool_calls>", Open
/// while the text can still become a block, or Off for other text between the calls.
pub fn block_end(text: &str, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
    let mut pos = skip(text, CALLS.len());
    loop {
        if text[pos..].starts_with(CALLS_END) {
            return Ok(Scan::At(pos));
        }
        if !text[pos..].starts_with(CALL) {
            let rest = &text[pos..];
            return Ok(if CALLS_END.starts_with(rest) || CALL.starts_with(rest) { Scan::Open } else { Scan::Off });
        }
        match call_end(text, pos, definitions, b)? {
            Scan::At(end) => pos = skip(text, end + CALL_END.len()),
            _ => return Ok(Scan::Open),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pyjson;

    fn strict_tools() -> Definitions {
        let text = r#"{"put": {"name": "put", "strict": true, "parameters": {"type": "object",
            "properties": {"text": {"type": "string"}, "obj": {"type": "object"}, "n": {"type": "integer"}}}},
            "read": {"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}"#;
        match pyjson::loads(text).expect("json") {
            crate::Value::Dict(d) => d.into_iter().collect(),
            _ => unreachable!("a dict"),
        }
    }

    fn pair(key: &str, value: &str) -> String {
        format!("{ARG_KEY}{key}{ARG_KEY_END}{ARG_VALUE}{value}{ARG_VALUE_END}")
    }

    #[test]
    fn value_close_reads_json_and_raw_values() {
        let soup = format!("\"a{ARG_VALUE_END}\"");
        assert_eq!(value_close(&format!("{soup} {ARG_VALUE_END}"), 0, false), Scan::At(soup.len() + 1));
        assert_eq!(value_close(" [1, 2", 0, false), Scan::Open);
        assert_eq!(value_close("12</arg_va", 0, false), Scan::Open);
        assert_eq!(value_close("12 x</arg_value:opensource>", 0, false), Scan::Off);
        assert_eq!(value_close(&format!("a{ARG_VALUE_END}"), 0, true), Scan::At(1));
        assert_eq!(value_close("a", 0, true), Scan::Open);
    }

    #[test]
    fn a_strict_call_ends_after_its_values() {
        let defs = strict_tools();
        let mut b = WorkBudget::new();
        let body = format!(
            "{CALL}put{}{}{CALL_END}",
            pair("text", &format!("t{CALL_END}")),
            pair("obj", &format!("{{\"s\": \"{CALL_END}\"}}"))
        );
        assert_eq!(call_end(&body, 0, &defs, &mut b).unwrap(), Scan::At(body.len() - CALL_END.len()));
        // The same text for a tool that is not strict ends at the first end tag.
        let loose = body.replacen("put", "read", 1);
        assert_eq!(call_end(&loose, 0, &defs, &mut b).unwrap(), Scan::At(loose.find(CALL_END).unwrap()));
        // A cut strict call is open; an unknown key leaves the grammar's form.
        let cut = format!("{CALL}put{ARG_KEY}obj{ARG_KEY_END}{ARG_VALUE}{{\"s\": \"{CALL_END}");
        assert_eq!(call_end(&cut, 0, &defs, &mut b).unwrap(), Scan::Open);
        let off = format!("{CALL}put{}{CALL_END}", pair("zzz", "1"));
        assert_eq!(strict_end(&off, CALL.len(), &defs, &mut b).unwrap(), Scan::Off);
    }

    #[test]
    fn block_end_reads_the_block_structure() {
        let defs = strict_tools();
        let mut b = WorkBudget::new();
        let call = format!("{CALL}read{}{CALL_END}", pair("path", "a"));
        let text = format!("{CALLS}\n{call} {CALLS_END}");
        assert_eq!(block_end(&text, &defs, &mut b).unwrap(), Scan::At(text.len() - CALLS_END.len()));
        assert_eq!(block_end(&format!("{CALLS}{call}</tool_ca"), &defs, &mut b).unwrap(), Scan::Open);
        assert_eq!(block_end(&format!("{CALLS}{CALL}read"), &defs, &mut b).unwrap(), Scan::Open);
        assert_eq!(block_end(&format!("{CALLS}{call}junk"), &defs, &mut b).unwrap(), Scan::Off);
    }
}
