//! Bounded, fuel-metered `minijinja-contrib::pycompat` method dispatch and string-transform filters.
//!
//! Companion modules: `crate::template_format` (format specs) and `crate::template_collections` (collections,
//! comparisons, containment, and globals).

use crate::pyjson::DumpOptions;
use crate::template::{
    byte_limit_error, dumps_tojson_fueled, from_jinja_fueled, output_byte_budget, py_text, py_text_bounded,
};
use crate::template_collections::{self, bounded_jvalue_eq, charge_key_lookup, resolve_dotted_path};
use crate::template_format::{printf_format_filter, str_format_fueled, MAX_FORMAT_WIDTH};
use minijinja::value::{from_args, Kwargs, Rest, StringInput, Value as JValue, ValueKind, ValueOrKwargs};
use minijinja::{AutoEscape, Environment, ErrorKind, State};
use std::cell::RefCell;
use std::collections::HashSet;

/// Maximum pieces/elements returned by a single `split`, `splitlines`, `lines`, `chain`, `zip`, or list `sum`.
pub(crate) const MAX_COLLECTION_ITEMS: usize = 250_000;

#[derive(Clone, Copy)]
pub(crate) enum StripSide {
    Both,
    Left,
    Right,
}

#[derive(Clone, Copy)]
enum CaseOp {
    Upper,
    Lower,
    Title,
    Capitalize,
}

/// Register bounded `pycompat` method dispatch and all guarded built-in filters, tests, and globals.
pub(crate) fn install(env: &mut Environment<'static>) {
    env.set_unknown_method_callback(pycompat_method_callback);

    env.add_filter("join", join_filter);
    env.add_filter("pprint", pprint_filter);
    env.add_filter("e", escape_filter);
    env.add_filter("escape", escape_filter);
    env.add_filter("safe", safe_filter);
    env.add_filter("format", printf_format_filter);
    env.add_filter("upper", |state: &State, v: JValue| case_filter(state, v, CaseOp::Upper));
    env.add_filter("lower", |state: &State, v: JValue| case_filter(state, v, CaseOp::Lower));
    env.add_filter("title", |state: &State, v: JValue| case_filter(state, v, CaseOp::Title));
    env.add_filter("capitalize", |state: &State, v: JValue| case_filter(state, v, CaseOp::Capitalize));
    env.add_filter("replace", replace_filter);
    env.add_filter("indent", indent_filter);
    env.add_filter("split", split_filter);
    env.add_filter("lines", lines_filter);

    env.add_test("startingwith", |state: &State, v: JValue, other: JValue| -> Result<bool, minijinja::Error> {
        Ok(py_text(state, &v)?.starts_with(&py_text(state, &other)?))
    });
    env.add_test("endingwith", |state: &State, v: JValue, other: JValue| -> Result<bool, minijinja::Error> {
        Ok(py_text(state, &v)?.ends_with(&py_text(state, &other)?))
    });
    env.add_test("lower", |state: &State, v: JValue| -> Result<bool, minijinja::Error> {
        if v.kind() == ValueKind::String {
            if let Some(s) = v.as_str() {
                state.consume_fuel((s.len() as u64 / 64).max(1))?;
            }
        }
        Ok(minijinja::tests::is_lower(&v))
    });
    env.add_test("upper", |state: &State, v: JValue| -> Result<bool, minijinja::Error> {
        if v.kind() == ValueKind::String {
            if let Some(s) = v.as_str() {
                state.consume_fuel((s.len() as u64 / 64).max(1))?;
            }
        }
        Ok(minijinja::tests::is_upper(&v))
    });

    template_collections::install(env);
}

pub(crate) fn merge_pos_kw<T>(name: &str, pos: Option<T>, kw: Option<T>) -> Result<Option<T>, minijinja::Error> {
    match (pos, kw) {
        (Some(_), Some(_)) => Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("got multiple values for argument '{name}'"),
        )),
        (a, b) => Ok(a.or(b)),
    }
}

fn pycompat_method_callback(
    state: &mut State,
    value: &JValue,
    method: &str,
    args: &[JValue],
) -> Result<JValue, minijinja::Error> {
    match value.kind() {
        ValueKind::String => guarded_string_method(state, value, method, args),
        ValueKind::Seq => match method {
            "count" => seq_count_fueled(state, value, args),
            _ => Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
        },
        ValueKind::Map => guarded_map_method(state, value, method, args),
        _ => Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
    }
}

fn guarded_map_method(
    state: &mut State,
    value: &JValue,
    method: &str,
    args: &[JValue],
) -> Result<JValue, minijinja::Error> {
    match method {
        "get" => {
            let (key, _default): (&JValue, Option<JValue>) = from_args(args)?;
            state.consume_fuel(1)?;
            charge_key_lookup(state, key)?;
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        }
        "keys" | "values" | "items" => {
            state.consume_fuel(1)?;
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        }
        _ => Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
    }
}

fn guarded_string_method(
    state: &mut State,
    value: &JValue,
    method: &str,
    args: &[JValue],
) -> Result<JValue, minijinja::Error> {
    let Some(s) = value.as_str() else {
        return Err(minijinja::Error::from(ErrorKind::UnknownMethod));
    };
    match method {
        "join" => {
            let (values,): (&JValue,) = from_args(args)?;
            join_iter_fueled(state, values, s, None).map(JValue::from)
        }
        "format" => str_format_fueled(state, s, args).map(JValue::from),
        "startswith" => str_affix_fueled(state, s, args, true),
        "endswith" => str_affix_fueled(state, s, args, false),
        "replace" => {
            let (old, new, count): (&str, &str, Option<i32>) = from_args(args)?;
            bounded_str_replace(state, s, old, new, count.map(i64::from)).map(JValue::from)
        }
        "upper" => {
            let () = from_args(args)?;
            bounded_case_transform(state, s, CaseOp::Upper).map(JValue::from)
        }
        "lower" => {
            let () = from_args(args)?;
            bounded_case_transform(state, s, CaseOp::Lower).map(JValue::from)
        }
        "title" => {
            let () = from_args(args)?;
            bounded_case_transform(state, s, CaseOp::Title).map(JValue::from)
        }
        "capitalize" => {
            let () = from_args(args)?;
            bounded_case_transform(state, s, CaseOp::Capitalize).map(JValue::from)
        }
        "split" => {
            let (sep, maxsplits): (Option<&str>, Option<i64>) = from_args(args)?;
            bounded_split(state, s, sep, maxsplits, false)
        }
        "splitlines" => {
            let (keepends,): (Option<bool>,) = from_args(args)?;
            bounded_splitlines(state, s, keepends.unwrap_or(false), false)
        }
        "strip" | "lstrip" | "rstrip" => {
            let (chars,): (Option<&str>,) = from_args(args)?;
            let side = match method {
                "lstrip" => StripSide::Left,
                "rstrip" => StripSide::Right,
                _ => StripSide::Both,
            };
            bounded_strip(state, s, chars, side).map(JValue::from)
        }
        "count" | "find" | "rfind" => {
            let (what,): (&str,) = from_args(args)?;
            state.consume_fuel(((s.len().saturating_add(what.len())) as u64 / 64).max(1))?;
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        }
        "islower" | "isupper" | "isspace" | "isdigit" | "isnumeric" | "isalnum" | "isalpha" | "isascii" => {
            state.consume_fuel((s.len() as u64 / 64).max(1))?;
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
        }
        _ => Err(minijinja::Error::from(ErrorKind::UnknownMethod)),
    }
}

/// Linear-time O(|s| + |chars|) strip backed by an ASCII lookup table plus non-ASCII HashSet.
pub(crate) fn bounded_strip(
    state: &State,
    s: &str,
    chars: Option<&str>,
    side: StripSide,
) -> Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let char_len = chars.map_or(0, str::len);
    if s.len() > max_bytes || char_len > max_bytes {
        return Err(byte_limit_error(state, "string strip exceeds byte limit"));
    }
    state.consume_fuel(((s.len().saturating_add(char_len)) as u64 / 64).max(1))?;
    let trimmed = match chars {
        None => match side {
            StripSide::Both => s.trim(),
            StripSide::Left => s.trim_start(),
            StripSide::Right => s.trim_end(),
        },
        Some(set) => {
            let mut ascii = [false; 128];
            let mut non_ascii: Option<HashSet<char>> = None;
            for ch in set.chars() {
                if (ch as u32) < 128 {
                    ascii[ch as usize] = true;
                } else {
                    non_ascii.get_or_insert_with(HashSet::new).insert(ch);
                }
            }
            let pred = |ch: char| -> bool {
                if (ch as u32) < 128 {
                    ascii[ch as usize]
                } else {
                    non_ascii.as_ref().is_some_and(|m| m.contains(&ch))
                }
            };
            match side {
                StripSide::Both => s.trim_matches(pred),
                StripSide::Left => s.trim_start_matches(pred),
                StripSide::Right => s.trim_end_matches(pred),
            }
        }
    };
    Ok(trimmed.to_string())
}

fn str_affix_fueled(state: &State, s: &str, args: &[JValue], is_start: bool) -> Result<JValue, minijinja::Error> {
    let name = if is_start { "startswith" } else { "endswith" };
    let (affix,): (&JValue,) = from_args(args)?;
    if let Some(p) = affix.as_str() {
        state.consume_fuel((s.len().min(p.len()) as u64 / 64).max(1))?;
        return Ok(JValue::from(if is_start { s.starts_with(p) } else { s.ends_with(p) }));
    }
    if matches!(affix.kind(), ValueKind::Iterable | ValueKind::Seq) {
        for item in affix.try_iter()?.checked() {
            state.consume_fuel(1)?;
            let item = item?;
            let p = item.as_str().ok_or_else(|| {
                minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("tuple for {name} must contain only strings, not {}", item.kind()),
                )
            })?;
            let extra = (s.len().min(p.len()) as u64) / 64;
            if extra > 0 {
                state.consume_fuel(extra)?;
            }
            if if is_start { s.starts_with(p) } else { s.ends_with(p) } {
                return Ok(JValue::from(true));
            }
        }
        return Ok(JValue::from(false));
    }
    Err(minijinja::Error::new(
        ErrorKind::InvalidOperation,
        format!("{name} argument must be string or a tuple of strings, not {}", affix.kind()),
    ))
}

fn seq_count_fueled(state: &State, value: &JValue, args: &[JValue]) -> Result<JValue, minijinja::Error> {
    if value.as_object().is_none() {
        return Err(minijinja::Error::from(ErrorKind::UnknownMethod));
    }
    let (what,): (&JValue,) = from_args(args)?;
    let mut count = 0usize;
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        if bounded_jvalue_eq(state, &item?, what, 0)? {
            count += 1;
        }
    }
    Ok(JValue::from(count))
}

fn join_iter_fueled(
    state: &State,
    values: &JValue,
    sep: &str,
    attribute: Option<&str>,
) -> Result<String, minijinja::Error> {
    let iter = values.try_iter().map_err(|err| {
        minijinja::Error::new(ErrorKind::InvalidOperation, format!("cannot join value of type {}", values.kind()))
            .with_source(err)
    })?;
    let mut out = String::new();
    for (idx, item) in iter.checked().enumerate() {
        state.consume_fuel(1)?;
        let item = item?;
        let item = match attribute {
            Some(attr) => resolve_dotted_path(state, &item, attr)?,
            None => item,
        };
        let (_, _, max_bytes) = output_byte_budget(state);
        if idx > 0 && !sep.is_empty() {
            if out.len().checked_add(sep.len()).is_none_or(|n| n > max_bytes) {
                return Err(byte_limit_error(state, "join output exceeds byte limit"));
            }
            if sep.len() >= 64 {
                state.consume_fuel((sep.len() as u64) / 64)?;
            }
            out.push_str(sep);
        }
        let piece = py_text_bounded(state, &item, max_bytes.saturating_sub(out.len()))?;
        if out.len().checked_add(piece.len()).is_none_or(|n| n > max_bytes) {
            return Err(byte_limit_error(state, "join output exceeds byte limit"));
        }
        out.push_str(&piece);
    }
    Ok(out)
}

fn join_filter(
    state: &State,
    value: JValue,
    d: Option<JValue>,
    attribute: Option<JValue>,
    kwargs: Kwargs,
) -> Result<JValue, minijinja::Error> {
    let sep_val = merge_pos_kw("d", d, kwargs.get("d")?)?;
    let attr_val = merge_pos_kw("attribute", attribute, kwargs.get("attribute")?)?;
    kwargs.assert_all_used()?;
    let sep = match sep_val {
        Some(v) => py_text(state, &v)?,
        None => String::new(),
    };
    let attr = match attr_val {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(py_text(state, &v)?),
        _ => None,
    };
    join_iter_fueled(state, &value, &sep, attr.as_deref()).map(JValue::from)
}

fn pprint_filter(state: &State, value: JValue) -> Result<String, minijinja::Error> {
    let converted = from_jinja_fueled(state, &value)?;
    let mut opts = DumpOptions::python(false);
    opts.indent = Some("  ".into());
    opts.item_separator = ",".into();
    opts.allow_nan = true;
    dumps_tojson_fueled(state, &converted, &opts)
}

pub(crate) fn escape_filter(state: &mut State, value: JValue) -> Result<JValue, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    if value.is_safe() {
        if let Some(s) = value.as_str() {
            if s.len() > max_bytes {
                return Err(byte_limit_error(state, "escape output exceeds byte limit"));
            }
            state.consume_fuel((s.len() as u64 / 64).max(1))?;
        }
        return Ok(value);
    }
    let text = py_text(state, &value)?;
    let (_, _, max_bytes) = output_byte_budget(state);
    if text.len().saturating_mul(6) > max_bytes {
        let exact: usize = text
            .bytes()
            .map(|b| match b {
                b'&' => 5,
                b'<' | b'>' => 4,
                b'"' | b'\'' | b'/' => 6,
                _ => 1,
            })
            .sum();
        if exact > max_bytes {
            return Err(byte_limit_error(state, "escape output exceeds byte limit"));
        }
    }
    let escaped = minijinja::filters::escape(state, &JValue::from(text))?;
    if let Some(out) = escaped.as_str() {
        state.consume_fuel((out.len() as u64 / 64).max(1))?;
    }
    Ok(escaped)
}

fn safe_filter(state: &State, value: JValue) -> Result<JValue, minijinja::Error> {
    Ok(JValue::from_safe_string(py_text(state, &value)?))
}

fn bounded_case_transform(state: &State, s: &str, op: CaseOp) -> Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    if s.len() > max_bytes {
        return Err(byte_limit_error(state, "string transform output exceeds byte limit"));
    }
    if !s.is_ascii() && s.len().saturating_mul(3) > max_bytes {
        let exact: usize = match op {
            CaseOp::Upper => s.chars().flat_map(char::to_uppercase).map(char::len_utf8).sum(),
            CaseOp::Lower => s.chars().flat_map(char::to_lowercase).map(char::len_utf8).sum(),
            CaseOp::Title | CaseOp::Capitalize => s
                .chars()
                .map(|c| {
                    c.to_uppercase()
                        .map(char::len_utf8)
                        .sum::<usize>()
                        .max(c.to_lowercase().map(char::len_utf8).sum::<usize>())
                        .max(c.len_utf8())
                })
                .sum(),
        };
        if exact > max_bytes {
            return Err(byte_limit_error(state, "string transform output exceeds byte limit"));
        }
    }
    state.consume_fuel((s.len() as u64 / 64).max(1))?;
    let out = match op {
        CaseOp::Upper => s.to_uppercase(),
        CaseOp::Lower => s.to_lowercase(),
        CaseOp::Title => minijinja::filters::title(s.into()),
        CaseOp::Capitalize => {
            let v = JValue::from(s);
            minijinja::filters::capitalize(StringInput::new(state, &v)?).as_str().unwrap_or_default().to_string()
        }
    };
    if out.len() > max_bytes {
        return Err(byte_limit_error(state, "string transform output exceeds byte limit"));
    }
    Ok(out)
}

fn case_filter(state: &State, value: JValue, op: CaseOp) -> Result<JValue, minijinja::Error> {
    let is_safe = value.is_safe();
    let out = bounded_case_transform(state, &py_text(state, &value)?, op)?;
    Ok(if is_safe { JValue::from_safe_string(out) } else { JValue::from(out) })
}

fn bounded_str_replace(
    state: &State,
    s: &str,
    old: &str,
    new: &str,
    count: Option<i64>,
) -> Result<String, minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let limit = count.and_then(|c| usize::try_from(c).ok()).unwrap_or(usize::MAX);
    state.consume_fuel((s.len() as u64 / 64).max(1))?;
    let projected = if new.len() > old.len() {
        let max_matches = (s.len() / old.len().max(1) + 1).min(limit);
        let upper = max_matches.saturating_mul(new.len() - old.len()).saturating_add(s.len());
        if upper > max_bytes {
            s.matches(old).take(limit).count().saturating_mul(new.len() - old.len()).saturating_add(s.len())
        } else {
            upper
        }
    } else {
        s.len()
    };
    if projected > max_bytes {
        return Err(byte_limit_error(state, "replace output exceeds byte limit"));
    }
    let out = if limit == usize::MAX { s.replace(old, new) } else { s.replacen(old, new, limit) };
    state.consume_fuel((out.len() as u64 / 64).max(1))?;
    Ok(out)
}

fn replace_filter(state: &mut State, args: Rest<ValueOrKwargs>) -> Result<JValue, minijinja::Error> {
    let raw = args.into_values();
    let (value, from, to, count, kwargs): (JValue, JValue, JValue, Option<i64>, Kwargs) = from_args(&raw)?;
    let count = merge_pos_kw("count", count, kwargs.get("count")?)?;
    kwargs.assert_all_used()?;
    let safety_aware =
        !matches!(state.auto_escape(), AutoEscape::None) && (value.is_safe() || from.is_safe() || to.is_safe());
    let (text, from_text, to_text) = (py_text(state, &value)?, py_text(state, &from)?, py_text(state, &to)?);
    if safety_aware {
        let esc_text = if value.is_safe() {
            text
        } else {
            escape_filter(state, JValue::from(text))?.as_str().unwrap_or_default().to_string()
        };
        let esc_to = if to.is_safe() {
            to_text
        } else {
            escape_filter(state, JValue::from(to_text))?.as_str().unwrap_or_default().to_string()
        };
        Ok(JValue::from_safe_string(bounded_str_replace(state, &esc_text, &from_text, &esc_to, count)?))
    } else {
        bounded_str_replace(state, &text, &from_text, &to_text, count).map(JValue::from)
    }
}

fn indent_filter(state: &State, args: Rest<ValueOrKwargs>) -> Result<JValue, minijinja::Error> {
    let raw = args.into_values();
    let (value, width, first, blank, kwargs): (JValue, Option<usize>, Option<bool>, Option<bool>, Kwargs) =
        from_args(&raw)?;
    let width = merge_pos_kw("width", width, kwargs.get("width")?)?.unwrap_or(4);
    let indent_first = merge_pos_kw("first", first, kwargs.get("first")?)?.unwrap_or(false);
    let indent_blank = merge_pos_kw("blank", blank, kwargs.get("blank")?)?.unwrap_or(false);
    kwargs.assert_all_used()?;
    if width > MAX_FORMAT_WIDTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("indent width exceeds maximum of {MAX_FORMAT_WIDTH}"),
        ));
    }
    let is_safe = value.is_safe();
    let text = py_text(state, &value)?;
    fn strip_nl(mut s: &str) -> &str {
        if let Some(t) = s.strip_suffix('\n') {
            s = t;
        }
        if let Some(t) = s.strip_suffix('\r') {
            s = t;
        }
        s
    }
    let input = strip_nl(&text);
    let lines = input.bytes().filter(|&b| b == b'\n').count() + 1;
    let (_, _, max_bytes) = output_byte_budget(state);
    if width.checked_mul(lines).and_then(|n| n.checked_add(input.len())).is_none_or(|n| n > max_bytes) {
        return Err(byte_limit_error(state, "indent output exceeds byte limit"));
    }
    let pad = " ".repeat(width);
    let mut out = String::new();
    let mut iter = input.split('\n');
    if !indent_first {
        if let Some(first_line) = iter.next() {
            out.push_str(first_line);
            out.push('\n');
        }
    }
    for line in iter {
        state.consume_fuel(1)?;
        if !(line.is_empty() || line == "\r") || indent_blank {
            out.push_str(&pad);
        }
        out.push_str(line);
        out.push('\n');
    }
    out.truncate(strip_nl(&out).len());
    state.consume_fuel((out.len() as u64 / 64).max(1))?;
    Ok(if is_safe { JValue::from_safe_string(out) } else { JValue::from(out) })
}

fn push_bounded_piece(
    state: &State,
    pieces: &mut Vec<JValue>,
    chunk: &str,
    preserve_safety: bool,
    op_name: &str,
) -> Result<(), minijinja::Error> {
    state.consume_fuel(1)?;
    if pieces.len() >= MAX_COLLECTION_ITEMS {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("{op_name} output exceeds maximum of {MAX_COLLECTION_ITEMS} pieces"),
        ));
    }
    pieces.push(if preserve_safety { JValue::from_safe_string(chunk.to_string()) } else { JValue::from(chunk) });
    Ok(())
}

fn bounded_split(
    state: &State,
    s: &str,
    sep: Option<&str>,
    maxsplits: Option<i64>,
    preserve_safety: bool,
) -> Result<JValue, minijinja::Error> {
    state.consume_fuel((s.len() as u64 / 64).max(1))?;
    let limit = maxsplits.and_then(|x| if x >= 0 { Some(x as usize) } else { None });
    let mut pieces = Vec::new();
    match (sep, limit) {
        (None, None) => {
            for p in s.split_whitespace() {
                push_bounded_piece(state, &mut pieces, p, preserve_safety, "split")?;
            }
        }
        (Some(sep), None) => {
            for p in s.split(sep) {
                push_bounded_piece(state, &mut pieces, p, preserve_safety, "split")?;
            }
        }
        (None, Some(n)) => {
            let mut rest = s.trim_start();
            while !rest.is_empty() {
                if pieces.len() == n {
                    push_bounded_piece(state, &mut pieces, rest, preserve_safety, "split")?;
                    break;
                }
                let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
                push_bounded_piece(state, &mut pieces, &rest[..end], preserve_safety, "split")?;
                rest = rest[end..].trim_start();
            }
        }
        (Some(sep), Some(n)) => {
            for p in s.splitn(n.saturating_add(1), sep) {
                push_bounded_piece(state, &mut pieces, p, preserve_safety, "split")?;
            }
        }
    }
    Ok(JValue::from(pieces))
}

fn bounded_splitlines(
    state: &State,
    s: &str,
    keepends: bool,
    preserve_safety: bool,
) -> Result<JValue, minijinja::Error> {
    state.consume_fuel((s.len() as u64 / 64).max(1))?;
    let mut pieces = Vec::new();
    if !keepends {
        for line in s.lines() {
            push_bounded_piece(state, &mut pieces, line, preserve_safety, "splitlines")?;
        }
        return Ok(JValue::from(pieces));
    }
    let mut rest = s;
    while let Some(offset) = rest.find('\n') {
        push_bounded_piece(state, &mut pieces, &rest[..offset + 1], preserve_safety, "splitlines")?;
        rest = &rest[offset + 1..];
    }
    if !rest.is_empty() {
        push_bounded_piece(state, &mut pieces, rest, preserve_safety, "splitlines")?;
    }
    Ok(JValue::from(pieces))
}

fn split_filter(
    state: &State,
    value: JValue,
    sep: Option<JValue>,
    maxsplits: Option<i64>,
) -> Result<JValue, minijinja::Error> {
    let preserve_safety = value.kind() == ValueKind::String && value.is_safe();
    let text = py_text(state, &value)?;
    let sep_text = match sep {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(py_text(state, &v)?),
        _ => None,
    };
    bounded_split(state, &text, sep_text.as_deref(), maxsplits, preserve_safety)
}

fn lines_filter(state: &State, value: JValue) -> Result<JValue, minijinja::Error> {
    let preserve_safety = value.kind() == ValueKind::String && value.is_safe();
    bounded_splitlines(state, &py_text(state, &value)?, false, preserve_safety)
}

thread_local! {
    static RENDER_NAMESPACES: RefCell<Vec<Vec<JValue>>> = const { RefCell::new(Vec::new()) };
}

/// Breaks any `minijinja::Namespace` reference cycles created during a single render when dropped.
pub(crate) struct NamespaceCleanupGuard;

impl NamespaceCleanupGuard {
    pub(crate) fn enter() -> Self {
        RENDER_NAMESPACES.with(|stack| stack.borrow_mut().push(Vec::new()));
        Self
    }
}

impl Drop for NamespaceCleanupGuard {
    fn drop(&mut self) {
        let tracked = RENDER_NAMESPACES.with(|stack| stack.borrow_mut().pop()).unwrap_or_default();
        if !tracked.is_empty() {
            break_namespace_cycles(&tracked);
        }
    }
}

/// Record a freshly created `Namespace` for end-of-render cycle cleanup.
pub(crate) fn track_render_namespace(ns: &JValue) {
    RENDER_NAMESPACES.with(|stack| {
        if let Some(frame) = stack.borrow_mut().last_mut() {
            frame.push(ns.clone());
        }
    });
}

fn is_valid_attr_ident(s: &str) -> bool {
    let mut chars = s.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

fn value_reaches_namespace(val: &JValue, tracked: &[JValue], depth: usize, steps: &mut usize) -> bool {
    if depth == 0 || *steps == 0 {
        return true;
    }
    *steps -= 1;
    if val.as_object().is_some() && tracked.iter().any(|t| minijinja::tests::is_sameas(val, t)) {
        return true;
    }
    match val.kind() {
        ValueKind::Seq | ValueKind::Iterable => val
            .try_iter()
            .map(|it| it.into_iter().any(|item| value_reaches_namespace(&item, tracked, depth - 1, steps)))
            .unwrap_or(true),
        ValueKind::Map => val
            .try_iter()
            .map(|it| {
                it.into_iter().any(|k| {
                    value_reaches_namespace(&k, tracked, depth - 1, steps)
                        || val
                            .get_item(&k)
                            .map(|v| value_reaches_namespace(&v, tracked, depth - 1, steps))
                            .unwrap_or(true)
                })
            })
            .unwrap_or(true),
        _ => false,
    }
}

fn clear_namespace_keys(ns: &JValue, keys: &[String]) {
    let mut src = String::new();
    for key in keys {
        src.push_str("{% set __ns.");
        src.push_str(key);
        src.push_str(" = none %}");
    }
    let ctx = JValue::from_pairs([("__ns", ns.clone())]);
    let mut env = Environment::new();
    if env.add_template("clear", &src).is_ok() {
        if let Ok(tpl) = env.get_template("clear") {
            let _ = tpl.render(ctx);
            return;
        }
    }
    for key in keys {
        let one = format!("{{% set __ns.{key} = none %}}");
        let mut single_env = Environment::new();
        if single_env.add_template("clear", &one).is_ok() {
            if let Ok(tpl) = single_env.get_template("clear") {
                let _ = tpl.render(ctx.clone());
            }
        }
    }
}

fn break_namespace_cycles(tracked: &[JValue]) {
    for ns in tracked {
        let Ok(iter) = ns.try_iter() else { continue };
        let mut keys_to_clear = Vec::new();
        for key in iter {
            let Some(name) = key.as_str() else { continue };
            if !is_valid_attr_ident(name) {
                continue;
            }
            let mut steps = 1024usize;
            let reaches = ns
                .get_item(&key)
                .map(|v| value_reaches_namespace(&v, tracked, 64, &mut steps))
                .unwrap_or(true);
            if reaches {
                keys_to_clear.push(name.to_owned());
            }
        }
        if !keys_to_clear.is_empty() {
            clear_namespace_keys(ns, &keys_to_clear);
        }
    }
}
