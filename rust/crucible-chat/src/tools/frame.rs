//! server/tool_frame.py (read a strict call by its structure) and server/tool_invoke.py (the <invoke> form).
//! Positions are byte offsets into the text; every tag is ASCII, so they fall on character boundaries.
use super::schema::{resolve, types, TypeSet, WorkBudget};
use super::{dict_get, ToolResult, EMPTY_DICT, PY_SPACE};
use crate::value::Value;
use indexmap::IndexMap;
use regex::Regex;
use std::sync::LazyLock;

pub const START: &str = "<tool_call>";
pub const END: &str = "</tool_call>";
pub const FUNCTION_OPEN: &str = "<function=";
pub const FUNCTION_CLOSE: &str = "</function>";
pub const PARAMETER_OPEN: &str = "<parameter=";
pub const PARAMETER_CLOSE: &str = "</parameter>";
pub const INVOKE_START: &str = "<invoke";
pub const INVOKE_END: &str = "</invoke>";

/// The result of a structure scan: the index of the closing tag, or one of these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scan {
    At(usize),
    /// OPEN (-1): the text ends inside the structure.
    Open,
    /// None: the text is not in the form.
    Off,
    /// BROKEN (-2, tool_invoke): a block that has a parameter tag and then leaves the form.
    Broken,
}

pub type Definitions = IndexMap<String, Value>;

/// A pattern whose \s is the white space of Python. Every reader of tags needs it, or two readers can disagree.
pub(super) fn re(pattern: &str) -> Regex {
    Regex::new(&pattern.replace(r"\s", PY_SPACE)).expect("a valid pattern")
}

pub static FUNCTION: LazyLock<Regex> = LazyLock::new(|| re(r"\A<function=([^<>\r\n]+)>\s*"));
pub static PARAMETER: LazyLock<Regex> = LazyLock::new(|| re(r"\A<parameter=([^<>\r\n]+)>"));
const NAME: &str = r#""([^"<>\r\n]+)""#;
pub static OPEN_TAG: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"\A<invoke\s+name={NAME}\s*>")));
pub static PARAMETER_TAG: LazyLock<Regex> = LazyLock::new(|| re(&format!(r"\A<parameter\s+name={NAME}\s*>")));
static SPACE: LazyLock<Regex> = LazyLock::new(|| re(r"\A\s*"));

/// A tag match at text[pos..]: (end index, name).
pub fn match_at<'t>(tag: &Regex, text: &'t str, pos: usize) -> Option<(usize, &'t str)> {
    let caps = tag.captures(&text[pos..])?;
    let name = caps.get(1).expect("one group");
    Some((pos + caps.get(0).expect("the match").end(), &text[pos + name.start()..pos + name.end()]))
}

/// tool_invoke.SPACE.match(text, pos).end(): the end of the white space (Python's \s) at pos.
pub fn space_end(text: &str, pos: usize) -> usize {
    pos + SPACE.find(&text[pos..]).map_or(0, |m| m.end())
}

/// tool_frame.skip: JSON white space only.
pub fn skip(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\n' | b'\r') {
        pos += 1;
    }
    pos
}

/// tool_frame.json_end: the index after the JSON array, object or string at text[pos], or None (OPEN).
pub fn json_end(text: &str, pos: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let (mut depth, mut string, mut index) = (0i64, false, pos);
    while index < bytes.len() {
        let c = bytes[index];
        if string {
            if c == b'\\' {
                // Skip the escaped character (one byte is enough: no byte of a multibyte character is ASCII).
                index += 1;
            } else if c == b'"' {
                string = false;
                if depth == 0 {
                    return Some(index + 1);
                }
            }
        } else if c == b'"' {
            string = true;
        } else if c == b'[' || c == b'{' {
            depth += 1;
        } else if c == b']' || c == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(index + 1);
            }
        }
        index += 1;
    }
    None
}

/// tool_frame.raw_string: true for a parameter that the parser keeps as raw text.
pub fn raw_string(schema: &Value, root: &Value, b: &mut WorkBudget) -> ToolResult<bool> {
    Ok(types(schema, root, 0, b)? == TypeSet::STRING)
}

#[cfg(test)]
pub(crate) mod scan_meter {
    use std::cell::Cell;

    thread_local! {
        static BYTES: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn reset() {
        BYTES.with(|b| b.set(0));
    }

    pub(crate) fn get() -> usize {
        BYTES.with(Cell::get)
    }

    pub(crate) fn record(n: usize) {
        BYTES.with(|b| b.set(b.get().saturating_add(n)));
    }
}

#[inline]
pub(crate) fn count_scan(_n: usize) {
    #[cfg(test)]
    scan_meter::record(_n);
}

#[inline]
pub(crate) fn find_counted(haystack: &str, needle: &str) -> Option<usize> {
    let hit = haystack.find(needle);
    count_scan(hit.map_or(haystack.len(), |i| i + needle.len()));
    hit
}

/// Incremental strict-JSON value scanner matching `value_close(raw, 0, false)` in O(1) amortized work per byte.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum JsonCursorPhase {
    #[default]
    LeadSpace,
    Json {
        depth: i64,
        in_string: bool,
        escaped: bool,
    },
    Primitive,
    TailSpace,
    Done(usize),
    Off,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct JsonValueCursor {
    pos: usize,
    phase: JsonCursorPhase,
}

impl JsonValueCursor {
    fn advance_json(&mut self, bytes: &[u8], mut depth: i64, mut in_string: bool, mut escaped: bool) -> bool {
        let start = self.pos;
        let mut closed = false;
        while self.pos < bytes.len() {
            let c = bytes[self.pos];
            self.pos += 1;
            if in_string {
                if escaped {
                    escaped = false;
                } else if c == b'\\' {
                    escaped = true;
                } else if c == b'"' {
                    in_string = false;
                    if depth == 0 {
                        closed = true;
                        break;
                    }
                }
            } else if c == b'"' {
                in_string = true;
            } else if c == b'[' || c == b'{' {
                depth += 1;
            } else if c == b']' || c == b'}' {
                depth -= 1;
                if depth == 0 {
                    closed = true;
                    break;
                }
            }
        }
        count_scan(self.pos - start);
        self.phase = if closed {
            JsonCursorPhase::TailSpace
        } else {
            JsonCursorPhase::Json { depth, in_string, escaped }
        };
        closed
    }

    pub(crate) fn advance(&mut self, raw: &str, close_tag: &str) -> Scan {
        let bytes = raw.as_bytes();
        loop {
            match self.phase {
                JsonCursorPhase::Done(at) => return Scan::At(at),
                JsonCursorPhase::Off => return Scan::Off,
                JsonCursorPhase::LeadSpace => {
                    let start = self.pos;
                    while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
                        self.pos += 1;
                    }
                    count_scan(self.pos - start);
                    if self.pos == bytes.len() {
                        return Scan::Open;
                    }
                    self.phase = match bytes[self.pos] {
                        b'"' => {
                            self.pos += 1;
                            count_scan(1);
                            JsonCursorPhase::Json { depth: 0, in_string: true, escaped: false }
                        }
                        b'[' | b'{' => {
                            self.pos += 1;
                            count_scan(1);
                            JsonCursorPhase::Json { depth: 1, in_string: false, escaped: false }
                        }
                        _ => JsonCursorPhase::Primitive,
                    };
                }
                JsonCursorPhase::Json { depth, in_string, escaped } => {
                    if !self.advance_json(bytes, depth, in_string, escaped) {
                        return Scan::Open;
                    }
                }
                JsonCursorPhase::Primitive => {
                    let start = self.pos;
                    while self.pos < bytes.len() && b"0123456789+-.eEtruefalsn".contains(&bytes[self.pos]) {
                        self.pos += 1;
                    }
                    count_scan(self.pos - start);
                    if self.pos == bytes.len() {
                        return Scan::Open;
                    }
                    self.phase = JsonCursorPhase::TailSpace;
                }
                JsonCursorPhase::TailSpace => {
                    let start = self.pos;
                    while self.pos < bytes.len() && matches!(bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
                        self.pos += 1;
                    }
                    count_scan(self.pos - start);
                    let tail = &raw[self.pos..];
                    count_scan(tail.len().min(close_tag.len()));
                    if tail.starts_with(close_tag) {
                        let at = self.pos;
                        self.phase = JsonCursorPhase::Done(at);
                        return Scan::At(at);
                    }
                    if close_tag.starts_with(tail) {
                        return Scan::Open;
                    }
                    self.phase = JsonCursorPhase::Off;
                    return Scan::Off;
                }
            }
        }
    }
}

/// tool_frame.value_close. A raw value with no end tag gives Off here (Python: find gives -1, which callers read
/// as OPEN); strict_value_close maps it.
pub fn value_close(text: &str, pos: usize, raw: bool) -> Scan {
    if raw {
        return find_counted(&text[pos..], PARAMETER_CLOSE).map_or(Scan::Off, |i| Scan::At(pos + i));
    }
    let start = skip(text, pos);
    if start == text.len() {
        count_scan(start - pos);
        return Scan::Open;
    }
    let bytes = text.as_bytes();
    let end = if matches!(bytes[start], b'"' | b'[' | b'{') {
        match json_end(text, start) {
            Some(end) => {
                count_scan(end - pos);
                end
            }
            None => {
                count_scan(text.len() - pos);
                return Scan::Open;
            }
        }
    } else {
        // A number, true, false or null: it holds no tag.
        let mut end = start;
        while end < bytes.len() && b"0123456789+-.eEtruefalsn".contains(&bytes[end]) {
            end += 1;
        }
        count_scan(end - pos);
        end
    };
    let close = skip(text, end);
    if text[close..].starts_with(PARAMETER_CLOSE) {
        return Scan::At(close);
    }
    if PARAMETER_CLOSE.starts_with(&text[close..]) {
        Scan::Open
    } else {
        Scan::Off
    }
}

/// The strict tool's (properties, root) for tool_frame.strict_parameters, by reference into the definitions.
pub fn strict_parameters<'d>(
    name: &str,
    definitions: &'d Definitions,
    b: &mut WorkBudget,
) -> ToolResult<Option<(&'d Value, &'d Value)>> {
    let Some(definition) = definitions.get(name) else { return Ok(None) };
    if !matches!(definition.get("strict"), Some(Value::Bool(true))) {
        return Ok(None);
    }
    let root = dict_get(definition, "parameters", &EMPTY_DICT)?;
    let resolved = resolve(root, root, 0, b)?;
    let properties = match resolved {
        Value::Dict(_) => dict_get(resolved, "properties", &EMPTY_DICT)?,
        _ => &EMPTY_DICT,
    };
    Ok(Some((properties, root)))
}

/// value_close of one parameter of a strict tool: a raw value with no end tag is OPEN (find gives -1).
pub fn strict_value_close(
    text: &str,
    pos: usize,
    schema: &Value,
    root: &Value,
    b: &mut WorkBudget,
) -> ToolResult<Scan> {
    let raw = raw_string(schema, root, b)?;
    let scan = value_close(text, pos, raw);
    Ok(if raw && scan == Scan::Off { Scan::Open } else { scan })
}

/// tool_frame.strict_end: the "</tool_call>" that closes a strict call whose function tag is at text[pos..].
pub fn strict_end(text: &str, pos: usize, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
    let Some((function_end, name)) = match_at(&FUNCTION, text, skip(text, pos)) else { return Ok(Scan::Off) };
    let Some((properties, root)) = strict_parameters(name, definitions, b)? else { return Ok(Scan::Off) };
    let mut index = function_end;
    loop {
        index = skip(text, index);
        let rest = &text[index..];
        if rest.starts_with(FUNCTION_CLOSE) {
            index = skip(text, index + FUNCTION_CLOSE.len());
            if text[index..].starts_with(END) {
                return Ok(Scan::At(index));
            }
            return Ok(if END.starts_with(&text[index..]) { Scan::Open } else { Scan::Off });
        }
        let Some((parameter_end, key)) = match_at(&PARAMETER, text, index) else {
            let name = rest.strip_prefix(PARAMETER_OPEN);
            let partial = PARAMETER_OPEN.starts_with(rest)
                || FUNCTION_CLOSE.starts_with(rest)
                || name.is_some_and(|n| !n.contains(['<', '>', '\r', '\n']));
            return Ok(if partial { Scan::Open } else { Scan::Off });
        };
        let Some(schema) = properties.get(key) else { return Ok(Scan::Off) };
        match strict_value_close(text, parameter_end, schema, root, b)? {
            Scan::At(close) => index = close + PARAMETER_CLOSE.len(),
            other => return Ok(other),
        }
    }
}

/// A code argument can contain the outer end tag. Do not look for its value terminator in a later call.
pub(crate) fn delimited_end(body: &str, open: &str, close: &str) -> Option<usize> {
    let mut cursor = 0;
    let mut end = body.find(END)?;
    loop {
        let Some(start) = body[cursor..end].find(open) else { return Some(end) };
        let value = cursor + start + open.len();
        if let Some(rel) = body[value..end].find(close) {
            cursor = value + rel + close.len();
            continue;
        }
        // Bound the scan past `end` at the next `<tool_call>` so repeated cut calls stay O(N).
        let next_call = body[end..].find(START).map(|i| end + i);
        let limit = next_call.unwrap_or(body.len());
        if let Some(rel) = body[end..limit].find(close) {
            cursor = end + rel + close.len();
            end = cursor + body[cursor..].find(END)?;
        } else if next_call.is_some() {
            return Some(end);
        } else {
            return None;
        }
    }
}

/// tool_frame.call_end: the "</tool_call>" that closes the call at text[start..] (it starts with "<tool_call>").
pub fn call_end(text: &str, start: usize, definitions: &Definitions, b: &mut WorkBudget) -> ToolResult<Scan> {
    match strict_end(text, start + START.len(), definitions, b)? {
        Scan::Off => {
            let from = start + START.len();
            Ok(delimited_end(&text[from..], PARAMETER_OPEN, PARAMETER_CLOSE).map_or(Scan::Open, |i| Scan::At(from + i)))
        }
        other => Ok(other),
    }
}

static GROWING_INVOKE: LazyLock<Regex> = LazyLock::new(|| growing_pattern("invoke"));
static GROWING_PARAMETER: LazyLock<Regex> = LazyLock::new(|| growing_pattern("parameter"));

fn growing_pattern(word: &str) -> Regex {
    re(&format!(
        r#"\A(?:{}\s+(?:n|na|nam|name|name=|name="[^"<>\r\n]*|name={NAME}\s*)?)\z"#,
        regex::escape(&format!("<{word}"))
    ))
}

/// tool_invoke.growing: rest (it holds no complete tag) can still grow into the tag of word with a name.
pub fn growing(rest: &str, word: &str) -> bool {
    let tag = format!("<{word}");
    if tag.starts_with(rest) {
        return true;
    }
    match word {
        "invoke" => GROWING_INVOKE.is_match(rest),
        "parameter" => GROWING_PARAMETER.is_match(rest),
        _ => growing_pattern(word).is_match(rest),
    }
}

/// tool_invoke.block_end: the "</invoke>" that closes the block at text[pos..] (it starts with "<invoke").
pub fn block_end(text: &str, pos: usize, definitions: &Definitions, b: &mut WorkBudget, fin: bool) -> ToolResult<Scan> {
    let Some((open_end, name)) = match_at(&OPEN_TAG, text, pos) else {
        return Ok(if growing(&text[pos..], "invoke") && !fin { Scan::Open } else { Scan::Off });
    };
    let strict = strict_parameters(name, definitions, b)?;
    let (mut index, mut prose) = (open_end, Scan::Off);
    loop {
        index = space_end(text, index);
        if text[index..].starts_with(INVOKE_END) {
            return Ok(Scan::At(index));
        }
        let Some((parameter_end, key)) = match_at(&PARAMETER_TAG, text, index) else {
            let rest = &text[index..];
            let open = (INVOKE_END.starts_with(rest) || growing(rest, "parameter")) && !fin;
            return Ok(if open { Scan::Open } else { prose });
        };
        prose = Scan::Broken;
        let mut close = Scan::Off;
        if let Some((properties, root)) = strict {
            if let Some(schema) = properties.get(key) {
                close = strict_value_close(text, parameter_end, schema, root, b)?;
            }
        }
        if close == Scan::Off {
            close = text[parameter_end..].find(PARAMETER_CLOSE).map_or(Scan::Open, |i| Scan::At(parameter_end + i));
        }
        match close {
            Scan::At(at) => index = at + PARAMETER_CLOSE.len(),
            _ => return Ok(if fin { Scan::Broken } else { Scan::Open }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_close_reads_json_and_raw_values() {
        assert_eq!(value_close("\n\"a</parameter>\"\n</parameter>", 0, false), Scan::At(17));
        assert_eq!(value_close("\n[1, 2", 0, false), Scan::Open);
        assert_eq!(value_close("\n12\n</para", 0, false), Scan::Open);
        assert_eq!(value_close("\n12 x</parameter>", 0, false), Scan::Off);
        assert_eq!(value_close("a</parameter>", 0, true), Scan::At(1));
    }

    #[test]
    fn json_value_cursor_matches_value_close_across_splits() {
        for sample in [
            "\n\"a</parameter>\\\"b\"\n</parameter>",
            "\n[1, {\"k\": \"</parameter>\"}]\n</parameter>",
            "\n123.45e-6 </parameter>",
            "true</parameter>",
            "\n[1, 2",
            "\n12\n</para",
            "\n12 x</parameter>",
            "</parameter>",
            "   ",
            "\"esc\\雪\"</parameter>",
        ] {
            let expected = value_close(sample, 0, false);
            let mut whole = JsonValueCursor::default();
            assert_eq!(whole.advance(sample, PARAMETER_CLOSE), expected, "whole {sample:?}");
            let mut stepped = JsonValueCursor::default();
            let mut last = Scan::Open;
            for (i, ch) in sample.char_indices() {
                let end = i + ch.len_utf8();
                last = stepped.advance(&sample[..end], PARAMETER_CLOSE);
                assert_eq!(last, value_close(&sample[..end], 0, false), "prefix {:?} of {sample:?}", &sample[..end]);
            }
            assert_eq!(last, expected, "stepped {sample:?}");
        }
    }

    #[test]
    fn growing_tags() {
        assert!(growing("<inv", "invoke"));
        assert!(growing("<invoke na", "invoke"));
        assert!(growing("<invoke name=\"x", "invoke"));
        assert!(!growing("<invoke>", "invoke"));
        assert!(growing("<invoke\u{1c}name", "invoke"));
    }
}
