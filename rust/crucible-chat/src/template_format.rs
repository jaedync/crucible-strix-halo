//! Bounded, fuel-metered `str.format` and printf-style `| format` helpers for chat templates.
//!
//! Enforces `MAX_FORMAT_WIDTH` on explicit widths/precisions, caps nested field paths at `MAX_JINJA_DEPTH`,
//! validates UTF-8 boundaries before slicing, and routes non-scalar arguments through `py_text_bounded`.

use crate::template::{byte_limit_error, output_byte_budget, py_text_bounded, MAX_JINJA_DEPTH};
use crate::template_collections::bounded_get_item;
use crate::template_guards::escape_filter;
use minijinja::formatting::{format as mj_format, FormatStyle};
use minijinja::value::{from_args, Kwargs, Rest, Value as JValue, ValueKind, ValueOrKwargs};
use minijinja::{ErrorKind, State};

/// Maximum explicit width or precision accepted by `str.format`, `| format`, and `| indent`.
pub(crate) const MAX_FORMAT_WIDTH: usize = 65_536;

fn parse_bounded_decimal(digits: &str, kind: &str) -> Result<usize, minijinja::Error> {
    let n = digits.parse::<usize>().map_err(|_| {
        minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("format {kind} exceeds maximum of {MAX_FORMAT_WIDTH}"),
        )
    })?;
    if n > MAX_FORMAT_WIDTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("format {kind} exceeds maximum of {MAX_FORMAT_WIDTH}"),
        ));
    }
    Ok(n)
}

/// Inspect a `str.format` spec (text after `:`) and return the worst-case padding + precision byte bound.
fn validate_str_format_spec(spec: &str) -> Result<usize, minijinja::Error> {
    let mut rest = spec;
    let mut chars = rest.chars();
    let mut fill_bytes = 1usize;
    match (chars.next(), chars.next()) {
        (Some(fill), Some('<' | '>' | '^')) => {
            fill_bytes = fill.len_utf8();
            rest = chars.as_str();
        }
        (Some('<' | '>' | '^'), _) => {
            rest = &rest[1..];
        }
        _ => {}
    }
    if rest.starts_with(['+', '-', ' ']) {
        rest = &rest[1..];
    }
    if let Some(t) = rest.strip_prefix('#') {
        rest = t;
    }
    if let Some(t) = rest.strip_prefix('0') {
        rest = t;
    }
    let w_digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let width = if w_digits > 0 { parse_bounded_decimal(&rest[..w_digits], "width")? } else { 0 };
    rest = &rest[w_digits..];
    if rest.starts_with([',', '_']) {
        rest = &rest[1..];
    }
    let precision = if let Some(after_dot) = rest.strip_prefix('.') {
        let p_digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if p_digits > 0 { parse_bounded_decimal(&after_dot[..p_digits], "precision")? } else { 0 }
    } else {
        0
    };
    Ok(width.saturating_mul(fill_bytes).saturating_add(precision))
}

/// Scan `{field[:spec]}` starting right after `{`, respecting `[...]` keys and `}` fill characters after `:`.
/// Returns `(field, spec, next_index_after_closing_brace)`.
fn scan_str_format_token(fmt_str: &str, open_brace: usize) -> Result<(&str, &str, usize), minijinja::Error> {
    let bytes = fmt_str.as_bytes();
    let start = open_brace + 1;
    let mut pos = start;
    let mut in_bracket = false;
    let mut colon_pos: Option<usize> = None;

    while pos < bytes.len() {
        match bytes[pos] {
            b'[' if !in_bracket => {
                in_bracket = true;
                pos += 1;
            }
            b']' if in_bracket => {
                in_bracket = false;
                pos += 1;
            }
            b':' if !in_bracket => {
                colon_pos = Some(pos);
                break;
            }
            b'}' if !in_bracket => {
                return Ok((&fmt_str[start..pos], "", pos + 1));
            }
            _ => pos += 1,
        }
    }
    let Some(colon) = colon_pos else {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("missing closing '}}' in format spec at offset {open_brace}"),
        ));
    };
    let spec_start = colon + 1;
    let mut spec_scan = spec_start;
    let mut chars = fmt_str[spec_start..].chars();
    if let (Some(fill), Some('<' | '>' | '^')) = (chars.next(), chars.next()) {
        spec_scan += fill.len_utf8() + 1;
    }
    let Some(rel_end) = fmt_str[spec_scan..].find('}') else {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("missing closing '}}' in format spec at offset {open_brace}"),
        ));
    };
    let close = spec_scan + rel_end;
    Ok((&fmt_str[start..colon], &fmt_str[spec_start..close], close + 1))
}

fn resolve_str_format_field(
    state: &State,
    field: &str,
    pos_args: &[JValue],
    kwargs: &Kwargs,
    arg_index: &mut usize,
    auto_numbering: &mut bool,
    manual_numbering: &mut bool,
) -> Result<JValue, minijinja::Error> {
    if field.is_empty() {
        *auto_numbering = true;
        if *manual_numbering {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "cannot switch from manual field specification to automatic numbering",
            ));
        }
        let val = pos_args.get(*arg_index).ok_or_else(|| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "argument not found for format field")
        })?;
        *arg_index += 1;
        return Ok(val.clone());
    }
    let head_end = field.find(['.', '[']).unwrap_or(field.len());
    let (head, mut tail) = field.split_at(head_end);
    if tail.split(['.', '[']).nth(MAX_JINJA_DEPTH + 1).is_some() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("format field path exceeds maximum depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    let mut curr = if head.bytes().all(|b| b.is_ascii_digit()) && !head.is_empty() {
        *manual_numbering = true;
        if *auto_numbering {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "cannot switch from automatic numbering to manual field specification",
            ));
        }
        let idx = head.parse::<usize>().map_err(|_| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "invalid positional index in format field")
        })?;
        pos_args
            .get(idx)
            .ok_or_else(|| minijinja::Error::new(ErrorKind::InvalidOperation, "argument not found for format field"))?
            .clone()
    } else {
        kwargs.peek::<JValue>(head).map_err(|e| {
            minijinja::Error::new(ErrorKind::InvalidOperation, "argument not found for format field").with_source(e)
        })?
    };
    let mut depth = 0usize;
    while !tail.is_empty() {
        depth += 1;
        if depth > MAX_JINJA_DEPTH {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("format field path exceeds maximum depth of {MAX_JINJA_DEPTH}"),
            ));
        }
        state.consume_fuel(1)?;
        if let Some(after_dot) = tail.strip_prefix('.') {
            let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            let attr = &after_dot[..end];
            if attr.is_empty() {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing attribute name after '.'"));
            }
            curr = bounded_get_item(state, &curr, &JValue::from(attr))?;
            tail = &after_dot[end..];
        } else if let Some(after_br) = tail.strip_prefix('[') {
            let close = after_br.find(']').ok_or_else(|| {
                minijinja::Error::new(ErrorKind::InvalidOperation, "missing closing ']' in format field")
            })?;
            let key = &after_br[..close];
            curr = if let Ok(num) = key.parse::<usize>() {
                bounded_get_item(state, &curr, &JValue::from(num))?
            } else {
                bounded_get_item(state, &curr, &JValue::from(key))?
            };
            tail = &after_br[close + 1..];
        } else {
            return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "invalid path in format field"));
        }
    }
    if curr.is_undefined() {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "argument not found for format field"));
    }
    Ok(curr)
}

fn prepare_format_arg(state: &State, arg: &JValue, room: usize) -> Result<JValue, minijinja::Error> {
    match arg.kind() {
        ValueKind::Bool | ValueKind::Number => Ok(arg.clone()),
        ValueKind::String => {
            let s = arg.as_str().unwrap_or_default();
            if s.len() > room {
                return Err(byte_limit_error(state, "format output exceeds byte limit"));
            }
            state.consume_fuel((s.len() as u64 / 64).max(1))?;
            Ok(arg.clone())
        }
        _ => py_text_bounded(state, arg, room).map(JValue::from),
    }
}

fn append_bounded(state: &State, out: &mut String, piece: &str) -> Result<(), minijinja::Error> {
    let (_, _, max_bytes) = output_byte_budget(state);
    let Some(next) = out.len().checked_add(piece.len()) else {
        return Err(byte_limit_error(state, "format output exceeds byte limit"));
    };
    if next > max_bytes {
        return Err(byte_limit_error(state, "format output exceeds byte limit"));
    }
    let fuel = (piece.len() as u64) / 64;
    if fuel > 0 {
        state.consume_fuel(fuel)?;
    }
    out.push_str(piece);
    Ok(())
}

pub(crate) fn str_format_fueled(state: &State, fmt_str: &str, args: &[JValue]) -> Result<String, minijinja::Error> {
    let (pos_args, kwargs): (&[JValue], Kwargs) = from_args(args)?;
    let bytes = fmt_str.as_bytes();
    let mut i = 0usize;
    let mut out = String::new();
    let mut arg_index = 0usize;
    let mut auto_num = false;
    let mut manual_num = false;

    while i < bytes.len() {
        state.consume_fuel(1)?;
        match bytes[i] {
            b'{' => {
                if bytes.get(i + 1) == Some(&b'{') {
                    append_bounded(state, &mut out, "{")?;
                    i += 2;
                    continue;
                }
                let (field, spec, next_i) = scan_str_format_token(fmt_str, i)?;
                i = next_i;
                let min_growth = validate_str_format_spec(spec)?;
                let (_, _, max_bytes) = output_byte_budget(state);
                if out.len().saturating_add(min_growth) > max_bytes {
                    return Err(byte_limit_error(state, "format output exceeds byte limit"));
                }
                let raw_arg = resolve_str_format_field(
                    state,
                    field,
                    pos_args,
                    &kwargs,
                    &mut arg_index,
                    &mut auto_num,
                    &mut manual_num,
                )?;
                let room = max_bytes.saturating_sub(out.len());
                let safe_arg = prepare_format_arg(state, &raw_arg, room)?;
                let single_fmt = if spec.is_empty() { "{}".to_string() } else { format!("{{:{spec}}}") };
                let piece = mj_format(FormatStyle::StrFormat, &single_fmt, &[safe_arg])?;
                append_bounded(state, &mut out, &piece)?;
            }
            b'}' => {
                if bytes.get(i + 1) == Some(&b'}') {
                    append_bounded(state, &mut out, "}")?;
                    i += 2;
                } else {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("invalid single '}}' in format string at offset {i}"),
                    ));
                }
            }
            _ => {
                let start = i;
                i += 1;
                while i < bytes.len() && bytes[i] != b'{' && bytes[i] != b'}' {
                    i += 1;
                }
                append_bounded(state, &mut out, &fmt_str[start..i])?;
            }
        }
    }
    Ok(out)
}

fn parse_printf_spec(rest: &str) -> Result<(Option<&str>, &str, usize, u8, usize), minijinja::Error> {
    let mut pos = 0usize;
    let bytes = rest.as_bytes();
    let key = if bytes.get(pos) == Some(&b'(') {
        pos += 1;
        let k_start = pos;
        let Some(rel_close) = rest[pos..].find(')') else {
            return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing closing ')' in printf key"));
        };
        pos += rel_close + 1;
        Some(&rest[k_start..k_start + rel_close])
    } else {
        None
    };
    let spec_start = pos;
    while matches!(bytes.get(pos), Some(b'#' | b'0' | b'-' | b' ' | b'+')) {
        pos += 1;
    }
    let w_start = pos;
    while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
        pos += 1;
    }
    let width = if pos > w_start { parse_bounded_decimal(&rest[w_start..pos], "width")? } else { 0 };
    let precision = if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let p_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos > p_start { parse_bounded_decimal(&rest[p_start..pos], "precision")? } else { 0 }
    } else {
        0
    };
    if matches!(bytes.get(pos), Some(b'h' | b'l' | b'L')) {
        pos += 1;
    }
    let ty_char = rest[pos..].chars().next().ok_or_else(|| {
        minijinja::Error::new(ErrorKind::InvalidOperation, "incomplete format spec; missing conversion type")
    })?;
    if !ty_char.is_ascii() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("invalid conversion type '{ty_char}' in format spec"),
        ));
    }
    let ty = ty_char as u8;
    pos += 1;
    Ok((key, &rest[spec_start..pos], width.saturating_add(precision), ty, pos))
}

pub(crate) fn printf_format_filter(
    state: &mut State,
    fmt_val: JValue,
    format_args: Rest<ValueOrKwargs>,
) -> Result<JValue, minijinja::Error> {
    let args = format_args.into_values();
    let fmt_str = fmt_val
        .as_str()
        .ok_or_else(|| minijinja::Error::new(ErrorKind::InvalidOperation, "value is not a string"))?;
    let bytes = fmt_str.as_bytes();
    let mut i = 0usize;
    let mut arg_index = 0usize;
    let mut out = String::new();

    while i < bytes.len() {
        state.consume_fuel(1)?;
        if bytes[i] != b'%' {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i] != b'%' {
                i += 1;
            }
            append_bounded(state, &mut out, &fmt_str[start..i])?;
            continue;
        }
        if bytes.get(i + 1) == Some(&b'%') {
            append_bounded(state, &mut out, "%")?;
            i += 2;
            continue;
        }
        let (key, spec_tail, min_growth, ty, consumed) = parse_printf_spec(&fmt_str[i + 1..])?;
        i += 1 + consumed;
        let (_, _, max_bytes) = output_byte_budget(state);
        if out.len().saturating_add(min_growth) > max_bytes {
            return Err(byte_limit_error(state, "format output exceeds byte limit"));
        }
        let raw_arg = if let Some(k) = key {
            let Some(map) = args.first() else {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing an argument for format spec"));
            };
            if map.kind() != ValueKind::Map {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "format argument must be a mapping"));
            }
            match map.get_attr(k).ok() {
                Some(v) if !v.is_undefined() => v,
                _ => {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        "missing an argument for format spec",
                    ));
                }
            }
        } else if let Some(v) = args.get(arg_index) {
            arg_index += 1;
            v.clone()
        } else {
            return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing an argument for format spec"));
        };
        if fmt_val.is_safe() && ty == b'c' {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "character formatting is not supported for safe format strings",
            ));
        }
        let room = max_bytes.saturating_sub(out.len());
        let safe_arg = if fmt_val.is_safe()
            && !raw_arg.is_safe()
            && !matches!(raw_arg.kind(), ValueKind::Bool | ValueKind::Number)
        {
            let text = py_text_bounded(state, &raw_arg, room)?;
            let escaped = escape_filter(state, JValue::from(text))?;
            JValue::from(escaped.as_str().unwrap_or_default())
        } else {
            prepare_format_arg(state, &raw_arg, room)?
        };
        let single_fmt = format!("%{spec_tail}");
        let piece = mj_format(FormatStyle::Printf, &single_fmt, &[safe_arg])?;
        append_bounded(state, &mut out, &piece)?;
    }
    Ok(if fmt_val.is_safe() { JValue::from_safe_string(out) } else { JValue::from(out) })
}
