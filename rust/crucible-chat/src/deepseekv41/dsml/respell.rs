//! DSML tags with small faults: single quotes, no quotes around true or false, and white space in a tag.
//! respell gives a block in the template's form, with the places of its control tokens, to the parser in block.rs.
use super::markup::{
    mark_at, skip_spaces, spaced_word, Markers, Probe, Span, BLOCK_NAMES, MARK, MARK_CLOSE, MAX_ATTR_NAME_CHARS,
};
use crate::pystr;
use std::ops::Range;

/// The longest word of a tag, "function_calls".
const MAX_WORD: usize = 14;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Tag {
    Calls,
    CallsEnd,
    Invoke(String),
    InvokeEnd,
    Param(Param),
    ParamEnd,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Param {
    pub(super) name: String,
    string: Option<bool>,
    /// A colon stands in place of the string attribute and the ">".
    colon: bool,
}

/// Why there is no tag: the text ends in it, or it is another text.
enum Miss {
    No,
    More,
}

type Read<T> = Result<T, Miss>;

fn spaces(t: &str, at: usize) -> Read<usize> {
    match skip_spaces(t, at) {
        None => Err(Miss::No),
        Some(end) if end >= t.len() => Err(Miss::More),
        Some(end) => Ok(end),
    }
}

fn word(t: &str, at: usize) -> Read<(&str, usize)> {
    let rest = &t[at..];
    let end = rest.find(|c: char| !c.is_ascii_lowercase() && c != '_').unwrap_or(rest.len());
    if end > MAX_WORD {
        return Err(Miss::No);
    }
    if end == rest.len() {
        return Err(Miss::More);
    }
    Ok((&rest[..end], at + end))
}

fn byte(t: &str, at: usize, want: u8) -> Read<usize> {
    if t.as_bytes()[at] == want {
        Ok(at + 1)
    } else {
        Err(Miss::No)
    }
}

/// An attribute value in quotes (or a bare word), the index after it, and if it had quotes.
fn attribute(t: &str, at: usize) -> Read<(&str, usize, bool)> {
    let Some(quote) = t[at..].chars().next().filter(|c| matches!(c, '"' | '\'')) else {
        return word(t, at).map(|(value, end)| (value, end, false));
    };
    for (count, (i, c)) in t[at + 1..].char_indices().enumerate() {
        if c == quote {
            return Ok((&t[at + 1..at + 1 + i], at + 2 + i, true));
        }
        if matches!(c, '<' | '>' | '\r' | '\n') || count == MAX_ATTR_NAME_CHARS {
            return Err(Miss::No);
        }
    }
    Err(Miss::More)
}

/// The name and string attributes of a tag, in any order, and the index after the tag.
fn attributes(t: &str, mut at: usize, param: bool) -> Read<(Param, usize)> {
    let (mut name, mut string) = (None, None);
    loop {
        let start = spaces(t, at)?;
        let colon = param && t.as_bytes()[start] == b':' && string.is_none();
        if t.as_bytes()[start] == b'>' || colon {
            // The template's form quotes a name with ", so a name that holds one has no such form.
            let name = name.filter(|name: &String| !name.is_empty() && !name.contains('"')).ok_or(Miss::No)?;
            return Ok((Param { name, string, colon }, start + 1));
        }
        if start == at {
            return Err(Miss::No);
        }
        let (key, end) = word(t, start)?;
        let equals = byte(t, spaces(t, end)?, b'=')?;
        let (value, next, quoted) = attribute(t, spaces(t, equals)?)?;
        match (key, value) {
            ("name", _) if quoted && name.is_none() => name = Some(value.to_string()),
            ("string", "true" | "false") if param && string.is_none() => string = Some(value == "true"),
            _ => return Err(Miss::No),
        }
        at = next;
    }
}

fn read_tag(t: &str, at: usize) -> Read<(Tag, usize)> {
    let rest = &t[at..];
    let close = rest.starts_with(MARK_CLOSE);
    let Some(start) = mark_at(t, at, close) else {
        let open = MARK.starts_with(rest) || MARK_CLOSE.starts_with(rest);
        return Err(if open { Miss::More } else { Miss::No });
    };
    let (name, end) = word(t, spaces(t, start)?)?;
    let tag = match name {
        "invoke" if close => Tag::InvokeEnd,
        "parameter" if close => Tag::ParamEnd,
        "invoke" | "parameter" => {
            let (param, end) = attributes(t, end, name == "parameter")?;
            return Ok((if name == "invoke" { Tag::Invoke(param.name) } else { Tag::Param(param) }, end));
        }
        _ if !BLOCK_NAMES.contains(&name) => return Err(Miss::No),
        _ if close => Tag::CallsEnd,
        _ => Tag::Calls,
    };
    Ok((tag, byte(t, spaces(t, end)?, b'>')?))
}

pub(super) fn tag_at(t: &str, at: usize) -> Probe<(Tag, usize)> {
    match read_tag(t, at) {
        Ok(found) => Probe::Ok(found),
        Err(Miss::More) => Probe::More,
        Err(Miss::No) => Probe::No,
    }
}

/// The text at the end of t[at..] can become an opening tag with one of these names.
fn grows(t: &str, at: usize, names: &[&str]) -> bool {
    let Some(start) = mark_at(t, at, false) else { return MARK.starts_with(&t[at..]) };
    let rest = pystr::lstrip(&t[start..]);
    names.iter().any(|name| name.starts_with(rest) || rest.starts_with(name))
}

/// The opening tag of a block at t[at..].
pub(crate) fn opener_at(t: &str, at: usize) -> Probe<Span> {
    match tag_at(t, at) {
        Probe::Ok((Tag::Calls, end)) => Probe::Ok(Span { start: at, end }),
        Probe::More if grows(t, at, &BLOCK_NAMES) => Probe::More,
        _ => Probe::No,
    }
}

/// The index after the opening tag of a parameter at t[at..].
pub(crate) fn param_at(t: &str, at: usize) -> Probe<usize> {
    match tag_at(t, at) {
        Probe::Ok((Tag::Param(_), end)) => Probe::Ok(end),
        Probe::More if grows(t, at, &["parameter"]) => Probe::More,
        _ => Probe::No,
    }
}

/// The index after the last block close tag of text.
pub(crate) fn last_block_close(text: &str) -> Option<usize> {
    text.rmatch_indices(MARK_CLOSE).find_map(|(at, _)| match tag_at(text, at) {
        Probe::Ok((Tag::CallsEnd, end)) => Some(end),
        _ => None,
    })
}

/// The end tag of a value, and false if the text after it can still show that the tag is data. A tag with a fault
/// counts only where the tags of the block go on after it. A second end tag can be a copy: respell then has no block.
pub(crate) fn value_end(text: &str, from: usize, markers: Markers<'_>) -> Option<(Span, bool)> {
    let real = |(i, _): &(usize, &str)| markers.at(from + i + 2);
    text[from..].match_indices(MARK_CLOSE).filter(real).find_map(|(i, _)| {
        let start = from + i;
        if let Some(end) = spaced_word(text, start + MARK_CLOSE.len(), &["parameter>"]) {
            return Some((Span { start, end }, true));
        }
        let Probe::Ok((Tag::ParamEnd, end)) = tag_at(text, start) else { return None };
        let next = text.len() - pystr::lstrip(&text[end..]).len();
        let sure = match tag_at(text, next) {
            Probe::Ok((Tag::Calls, _)) | Probe::No => next == text.len(),
            Probe::Ok((tag, _))
                if !markers.at(next + if matches!(tag, Tag::Invoke(_) | Tag::Param(_)) { 1 } else { 2 }) =>
            {
                return None
            }
            Probe::Ok(_) => return Some((Span { start, end }, true)),
            Probe::More => true,
        };
        sure.then_some((Span { start, end }, false))
    })
}

/// True if the tag at raw[at..] is a parameter end tag with a fault, and the next tag follows it.
pub(super) fn runs_into_tag(raw: &str, at: usize) -> bool {
    let Probe::Ok((Tag::ParamEnd, end)) = tag_at(raw, at) else { return false };
    let next = raw.len() - pystr::lstrip(&raw[end..]).len();
    next < raw.len() && matches!(tag_at(raw, next), Probe::Ok((Tag::Param(_) | Tag::Invoke(_), _)))
}

/// A block in the template's form.
pub(crate) struct Block {
    pub(crate) text: String,
    /// The places of the control tokens in text.
    controls: Option<Vec<usize>>,
    /// The index after the block in the original. None: the text ends before the end of the block.
    pub(crate) stop: Option<usize>,
    /// The text ends in a value or in an opening tag.
    pub(crate) cut: bool,
}

impl Block {
    pub(crate) fn markers(&self) -> Markers<'_> {
        Markers { controls: self.controls.as_deref(), base: 0, respelled: true }
    }

    /// Add a tag of the template. mark: the index of its marker in the tag.
    fn tag(&mut self, tag: &str, mark: usize) {
        if let Some(controls) = &mut self.controls {
            controls.push(self.text.len() + mark);
        }
        self.text.push_str(tag);
    }

    fn value(&mut self, text: &str, range: Range<usize>, markers: Markers<'_>) {
        if let (Some(controls), Some(all)) = (&mut self.controls, markers.controls) {
            let (start, end) = (markers.base + range.start, markers.base + range.end);
            let first = all.partition_point(|&at| at < start);
            let inside = all[first..].iter().take_while(|&&at| at < end);
            controls.extend(inside.map(|at| self.text.len() + at - start));
        }
        self.text.push_str(&text[range]);
    }
}

fn param_tag(param: &Param) -> String {
    let Param { name, string, colon } = param;
    let end = match string {
        Some(value) => format!(" string=\"{value}\">"),
        None if *colon => ":".into(),
        None => ">".into(),
    };
    format!("{MARK}parameter name=\"{name}\"{end}")
}

/// The block at the start of text (after newlines) in the template's form. None: the text is no such block.
pub(crate) fn respell(text: &str, markers: Markers<'_>) -> Option<Block> {
    let mut block =
        Block { text: String::new(), controls: markers.controls.map(|_| Vec::new()), stop: None, cut: false };
    let mut at = text.len() - text.trim_start_matches('\n').len();
    loop {
        let rest = &text[at..];
        let (tag, end) = match tag_at(text, at) {
            Probe::Ok(found) => found,
            Probe::No if rest.is_empty() => return Some(block),
            Probe::No => return None,
            Probe::More => {
                block.cut = block.text.is_empty() || !(rest.starts_with(MARK_CLOSE) || MARK_CLOSE.starts_with(rest));
                return Some(block);
            }
        };
        let mark = if rest.starts_with(MARK_CLOSE) { 2 } else { 1 };
        if !markers.at(at + mark) || (tag == Tag::Calls) != block.text.is_empty() {
            return None;
        }
        at = end;
        match tag {
            Tag::Calls => block.tag(&format!("{MARK}tool_calls>"), mark),
            Tag::Invoke(name) => block.tag(&format!("{MARK}invoke name=\"{name}\">"), mark),
            Tag::InvokeEnd => block.tag(&format!("{MARK_CLOSE}invoke>"), mark),
            Tag::ParamEnd => return None,
            Tag::CallsEnd => {
                block.tag(&format!("{MARK_CLOSE}tool_calls>"), mark);
                block.stop = Some(end);
                return Some(block);
            }
            Tag::Param(param) => {
                block.tag(&param_tag(&param), mark);
                let Some((close, _)) = value_end(text, end, markers) else {
                    block.cut = true;
                    return Some(block);
                };
                block.value(text, end..close.start, markers);
                block.tag(&format!("{MARK_CLOSE}parameter>"), 2);
                at = close.end;
            }
        }
        at = text.len() - pystr::lstrip(&text[at..]).len();
    }
}

/// Find the end offset (relative to `text`) of the respelled block at `text[at..]` without copying parameter values.
/// Returns `None` if `text[at..]` is not a respelled block, `Some(None)` if open or cut, or `Some(Some(end))`.
pub(crate) fn stop_at(
    text: &str,
    at: usize,
    next_close: &mut impl FnMut(usize) -> Option<(Span, bool)>,
    tail: &mut std::collections::HashMap<usize, Option<Option<usize>>>,
) -> Option<Option<usize>> {
    let mut pos = text.len() - text[at..].trim_start_matches('\n').len();
    match tag_at(text, pos) {
        Probe::Ok((Tag::Calls, end)) => pos = text.len() - pystr::lstrip(&text[end..]).len(),
        Probe::No if pos == text.len() => return Some(None),
        Probe::More => return Some(None),
        _ => return None,
    }
    let mut visited = Vec::new();
    let result = loop {
        if let Some(&cached) = tail.get(&pos) {
            break cached;
        }
        let rest = &text[pos..];
        let (tag, end) = match tag_at(text, pos) {
            Probe::Ok(found) => found,
            Probe::No if rest.is_empty() => break Some(None),
            Probe::No => break None,
            Probe::More => break Some(None),
        };
        match tag {
            Tag::Calls | Tag::ParamEnd => break None,
            Tag::Invoke(_) | Tag::InvokeEnd => pos = text.len() - pystr::lstrip(&text[end..]).len(),
            Tag::CallsEnd => break Some(Some(end)),
            Tag::Param(_) => {
                let Some((close, _)) = next_close(end) else {
                    break Some(None);
                };
                pos = text.len() - pystr::lstrip(&text[close.end..]).len();
                visited.push(pos);
            }
        }
    };
    for p in visited {
        tail.insert(p, result);
    }
    result
}
