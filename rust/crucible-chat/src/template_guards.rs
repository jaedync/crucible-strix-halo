//! Bounded, fuel-metered guards for `minijinja-contrib::pycompat` methods and built-in MiniJinja filters/tests.
//!
//! Every entry point converts non-scalar template values through depth- and fuel-bounded `from_jinja_fueled` /
//! `py_text_bounded` before invoking formatting or string transforms, and checks output byte ceilings before
//! allocating so cyclic `Namespace` graphs, shared-`Arc` DAGs, and oversized format widths fail closed cleanly.

use crate::pyjson::DumpOptions;
use crate::template::{
    byte_limit_error, dumps_tojson_fueled, fold_sort_key, from_jinja_fueled, output_byte_budget, py_cmp_value,
    py_repr_fueled, py_text, py_text_bounded, stable_merge_sort, MAX_JINJA_DEPTH,
};
use crate::value::Value;
use minijinja::formatting::{format as mj_format, FormatStyle};
use minijinja::value::{from_args, Enumerator, Kwargs, Object, ObjectRepr, Rest, StringInput, Value as JValue, ValueKind, ValueOrKwargs};
use minijinja::{AutoEscape, Environment, ErrorKind, State};
use std::cmp::Ordering;
use std::sync::Arc;

/// Maximum explicit width or precision accepted by `str.format`, `| format`, and `| indent`.
const MAX_FORMAT_WIDTH: usize = 65_536;
/// Maximum pieces returned by a single `split` / `splitlines` / `lines` call.
const MAX_SPLIT_PIECES: usize = 250_000;

/// Register bounded `pycompat` method dispatch and guarded built-in filters, tests, and `debug` global.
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
    env.add_filter("min", |state: &State, v: JValue, kw: Kwargs| min_max_filter(state, v, kw, Ordering::Less));
    env.add_filter("max", |state: &State, v: JValue, kw: Kwargs| min_max_filter(state, v, kw, Ordering::Greater));
    env.add_filter("groupby", groupby_filter);

    env.add_test("startingwith", |state: &State, v: JValue, other: JValue| -> Result<bool, minijinja::Error> {
        let a = py_text(state, &v)?;
        let b = py_text(state, &other)?;
        Ok(a.starts_with(&b))
    });
    env.add_test("endingwith", |state: &State, v: JValue, other: JValue| -> Result<bool, minijinja::Error> {
        let a = py_text(state, &v)?;
        let b = py_text(state, &other)?;
        Ok(a.ends_with(&b))
    });
    for name in ["eq", "equalto", "=="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| bounded_jvalue_eq(state, &a, &b, 0));
    }
    for name in ["ne", "!="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| Ok(!bounded_jvalue_eq(state, &a, &b, 0)?));
    }
    env.add_function("debug", debug_function);
}

#[derive(Clone, Copy)]
enum CaseOp {
    Upper,
    Lower,
    Title,
    Capitalize,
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
            validate_jvalue_bounded(state, key, 0)?;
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
            let (_, _, max_bytes) = output_byte_budget(state);
            let char_len = chars.map_or(0, str::len);
            if s.len() > max_bytes || char_len > max_bytes {
                return Err(byte_limit_error(state, "string strip exceeds byte limit"));
            }
            state.consume_fuel(((s.len().saturating_add(char_len)) as u64 / 64).max(1))?;
            minijinja_contrib::pycompat::unknown_method_callback(state, value, method, args)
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
        let item = item?;
        if bounded_jvalue_eq(state, &item, what, 0)? {
            count += 1;
        }
    }
    Ok(JValue::from(count))
}

fn is_scalar_jvalue(v: &JValue) -> bool {
    matches!(
        v.kind(),
        ValueKind::Undefined | ValueKind::None | ValueKind::Bool | ValueKind::Number | ValueKind::String | ValueKind::Bytes | ValueKind::Plain
    )
}

fn validate_jvalue_bounded(state: &State, v: &JValue, depth: usize) -> Result<(), minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(1)?;
    match v.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            for item in v.try_iter()?.checked() {
                validate_jvalue_bounded(state, &item?, depth + 1)?;
            }
        }
        ValueKind::Map => {
            for key in v.try_iter()?.checked() {
                let key = key?;
                validate_jvalue_bounded(state, &key, depth + 1)?;
                let item = v.get_item(&key)?;
                validate_jvalue_bounded(state, &item, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn bounded_jvalue_eq(state: &State, a: &JValue, b: &JValue, depth: usize) -> Result<bool, minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(1)?;
    if is_scalar_jvalue(a) && is_scalar_jvalue(b) {
        if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
            if sa.len() == sb.len() {
                let extra = (sa.len() as u64) / 64;
                if extra > 0 {
                    state.consume_fuel(extra)?;
                }
            }
            return Ok(sa == sb);
        }
        return Ok(a == b);
    }
    match (a.kind(), b.kind()) {
        (ValueKind::Seq, ValueKind::Seq) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            let mut ia = a.try_iter()?.checked();
            let mut ib = b.try_iter()?.checked();
            while let (Some(xa), Some(xb)) = (ia.next(), ib.next()) {
                if !bounded_jvalue_eq(state, &xa?, &xb?, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(ia.next().is_none() && ib.next().is_none())
        }
        (ValueKind::Map, ValueKind::Map) => {
            if a.len() != b.len() {
                return Ok(false);
            }
            for key in a.try_iter()?.checked() {
                let key = key?;
                if !is_scalar_jvalue(&key) {
                    validate_jvalue_bounded(state, &key, depth + 1)?;
                }
                let av = a.get_item(&key)?;
                let bv = b.get_item(&key)?;
                if bv.is_undefined() || !bounded_jvalue_eq(state, &av, &bv, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (ValueKind::Iterable, ValueKind::Iterable) => {
            let mut ia = a.try_iter()?.checked();
            let mut ib = b.try_iter()?.checked();
            while let (Some(xa), Some(xb)) = (ia.next(), ib.next()) {
                if !bounded_jvalue_eq(state, &xa?, &xb?, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(ia.next().is_none() && ib.next().is_none())
        }
        _ => Ok(false),
    }
}

fn resolve_dotted_path(item: &JValue, attr: &str) -> JValue {
    let mut curr = item.clone();
    for seg in attr.split('.') {
        let next = if curr.kind() == ValueKind::Seq {
            if let Ok(idx) = seg.parse::<usize>() {
                curr.get_item_by_index(idx).ok()
            } else {
                curr.get_attr(seg).ok()
            }
        } else {
            curr.get_attr(seg).ok()
        };
        match next {
            Some(v) if !v.is_undefined() => curr = v,
            _ => return JValue::UNDEFINED,
        }
    }
    curr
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
            Some(attr) => resolve_dotted_path(&item, attr),
            None => item,
        };
        let (_, _, max_bytes) = output_byte_budget(state);
        if idx > 0 && !sep.is_empty() {
            let Some(next_len) = out.len().checked_add(sep.len()) else {
                return Err(byte_limit_error(state, "join output exceeds byte limit"));
            };
            if next_len > max_bytes {
                return Err(byte_limit_error(state, "join output exceeds byte limit"));
            }
            let sep_fuel = (sep.len() as u64) / 64;
            if sep_fuel > 0 {
                state.consume_fuel(sep_fuel)?;
            }
            out.push_str(sep);
        }
        let room = max_bytes.saturating_sub(out.len());
        let piece = py_text_bounded(state, &item, room)?;
        let Some(next_len) = out.len().checked_add(piece.len()) else {
            return Err(byte_limit_error(state, "join output exceeds byte limit"));
        };
        if next_len > max_bytes {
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
    attribute: Option<String>,
    kwargs: Kwargs,
) -> Result<JValue, minijinja::Error> {
    let kw_d: Option<JValue> = kwargs.get("d")?;
    let kw_attr: Option<String> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let sep_val = match (d, kw_d) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "join got multiple values for argument 'd'",
            ));
        }
        (Some(v), None) | (None, Some(v)) => Some(v),
        (None, None) => None,
    };
    let attr = match (attribute, kw_attr) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "join got multiple values for argument 'attribute'",
            ));
        }
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    };
    let sep = match sep_val {
        Some(v) => py_text(state, &v)?,
        None => String::new(),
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

fn escape_filter(state: &mut State, value: JValue) -> Result<JValue, minijinja::Error> {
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
    let text = py_text(state, &value)?;
    Ok(JValue::from_safe_string(text))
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
            CaseOp::Title | CaseOp::Capitalize => {
                s.chars().map(|c| c.to_uppercase().map(char::len_utf8).sum::<usize>().max(c.len_utf8())).sum()
            }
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
            let res = minijinja::filters::capitalize(StringInput::new(state, &v)?);
            res.as_str().unwrap_or_default().to_string()
        }
    };
    if out.len() > max_bytes {
        return Err(byte_limit_error(state, "string transform output exceeds byte limit"));
    }
    Ok(out)
}

fn case_filter(state: &State, value: JValue, op: CaseOp) -> Result<JValue, minijinja::Error> {
    let is_safe = value.is_safe();
    let text = py_text(state, &value)?;
    let out = bounded_case_transform(state, &text, op)?;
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
            let matches = s.matches(old).take(limit).count();
            matches.saturating_mul(new.len() - old.len()).saturating_add(s.len())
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
    let count = match (count, kwargs.get::<Option<i64>>("count")?) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "replace got multiple values for argument 'count'",
            ));
        }
        (Some(c), None) | (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    kwargs.assert_all_used()?;
    let safety_aware =
        !matches!(state.auto_escape(), AutoEscape::None) && (value.is_safe() || from.is_safe() || to.is_safe());
    let text = py_text(state, &value)?;
    let from_text = py_text(state, &from)?;
    let to_text = py_text(state, &to)?;
    if safety_aware {
        let escaped_text = if value.is_safe() {
            text
        } else {
            escape_filter(state, JValue::from(text))?.as_str().unwrap_or_default().to_string()
        };
        let escaped_to = if to.is_safe() {
            to_text
        } else {
            escape_filter(state, JValue::from(to_text))?.as_str().unwrap_or_default().to_string()
        };
        let out = bounded_str_replace(state, &escaped_text, &from_text, &escaped_to, count)?;
        Ok(JValue::from_safe_string(out))
    } else {
        bounded_str_replace(state, &text, &from_text, &to_text, count).map(JValue::from)
    }
}

fn indent_filter(state: &State, args: Rest<ValueOrKwargs>) -> Result<JValue, minijinja::Error> {
    let raw = args.into_values();
    let (value, width, first, blank, kwargs): (JValue, Option<usize>, Option<bool>, Option<bool>, Kwargs) =
        from_args(&raw)?;
    let width = match (width, kwargs.get::<Option<usize>>("width")?) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "indent got multiple values for argument 'width'",
            ));
        }
        (Some(w), None) | (None, Some(w)) => w,
        (None, None) => 4,
    };
    let indent_first = match (first, kwargs.get::<Option<bool>>("first")?) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "indent got multiple values for argument 'first'",
            ));
        }
        (Some(b), None) | (None, Some(b)) => b,
        (None, None) => false,
    };
    let indent_blank = match (blank, kwargs.get::<Option<bool>>("blank")?) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "indent got multiple values for argument 'blank'",
            ));
        }
        (Some(b), None) | (None, Some(b)) => b,
        (None, None) => false,
    };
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
    let total = width.checked_mul(lines).and_then(|n| n.checked_add(input.len()));
    if total.is_none_or(|n| n > max_bytes) {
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
        if line.is_empty() || line == "\r" {
            if indent_blank {
                out.push_str(&pad);
            }
            out.push_str(line);
        } else {
            out.push_str(&pad);
            out.push_str(line);
        }
        out.push('\n');
    }
    let trimmed_len = strip_nl(&out).len();
    out.truncate(trimmed_len);
    state.consume_fuel((out.len() as u64 / 64).max(1))?;
    Ok(if is_safe { JValue::from_safe_string(out) } else { JValue::from(out) })
}

fn collect_bounded_pieces<'a>(
    state: &State,
    iter: impl Iterator<Item = &'a str>,
    preserve_safety: bool,
) -> Result<JValue, minijinja::Error> {
    let mut pieces = Vec::new();
    for piece in iter {
        state.consume_fuel(1)?;
        if pieces.len() >= MAX_SPLIT_PIECES {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("split output exceeds maximum of {MAX_SPLIT_PIECES} pieces"),
            ));
        }
        pieces.push(if preserve_safety {
            JValue::from_safe_string(piece.to_string())
        } else {
            JValue::from(piece)
        });
    }
    Ok(JValue::from(pieces))
}

fn splitn_whitespace_bounded(
    state: &State,
    s: &str,
    maxsplits: usize,
    preserve_safety: bool,
) -> Result<JValue, minijinja::Error> {
    let mut pieces = Vec::new();
    let mut rest = s.trim_start();
    while !rest.is_empty() {
        state.consume_fuel(1)?;
        if pieces.len() >= MAX_SPLIT_PIECES {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("split output exceeds maximum of {MAX_SPLIT_PIECES} pieces"),
            ));
        }
        if pieces.len() == maxsplits {
            pieces.push(if preserve_safety {
                JValue::from_safe_string(rest.to_string())
            } else {
                JValue::from(rest)
            });
            break;
        }
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let piece = &rest[..end];
        pieces.push(if preserve_safety {
            JValue::from_safe_string(piece.to_string())
        } else {
            JValue::from(piece)
        });
        rest = rest[end..].trim_start();
    }
    Ok(JValue::from(pieces))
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
    match (sep, limit) {
        (None, None) => collect_bounded_pieces(state, s.split_whitespace(), preserve_safety),
        (Some(sep), None) => collect_bounded_pieces(state, s.split(sep), preserve_safety),
        (None, Some(n)) => splitn_whitespace_bounded(state, s, n, preserve_safety),
        (Some(sep), Some(n)) => collect_bounded_pieces(state, s.splitn(n.saturating_add(1), sep), preserve_safety),
    }
}

fn bounded_splitlines(
    state: &State,
    s: &str,
    keepends: bool,
    preserve_safety: bool,
) -> Result<JValue, minijinja::Error> {
    state.consume_fuel((s.len() as u64 / 64).max(1))?;
    if !keepends {
        return collect_bounded_pieces(state, s.lines(), preserve_safety);
    }
    let mut pieces = Vec::new();
    let mut rest = s;
    while let Some(offset) = rest.find('\n') {
        state.consume_fuel(1)?;
        if pieces.len() >= MAX_SPLIT_PIECES {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("splitlines output exceeds maximum of {MAX_SPLIT_PIECES} pieces"),
            ));
        }
        let chunk = &rest[..offset + 1];
        pieces.push(if preserve_safety {
            JValue::from_safe_string(chunk.to_string())
        } else {
            JValue::from(chunk)
        });
        rest = &rest[offset + 1..];
    }
    if !rest.is_empty() {
        state.consume_fuel(1)?;
        pieces.push(if preserve_safety {
            JValue::from_safe_string(rest.to_string())
        } else {
            JValue::from(rest)
        });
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
        None => None,
        Some(v) if v.is_none() || v.is_undefined() => None,
        Some(v) => Some(py_text(state, &v)?),
    };
    bounded_split(state, &text, sep_text.as_deref(), maxsplits, preserve_safety)
}

fn lines_filter(state: &State, value: JValue) -> Result<JValue, minijinja::Error> {
    let preserve_safety = value.kind() == ValueKind::String && value.is_safe();
    let text = py_text(state, &value)?;
    bounded_splitlines(state, &text, false, preserve_safety)
}

fn parse_bounded_decimal(digits: &str, kind: &str) -> Result<usize, minijinja::Error> {
    let n = digits.parse::<usize>().map_err(|_| {
        minijinja::Error::new(ErrorKind::InvalidOperation, format!("format {kind} exceeds maximum of {MAX_FORMAT_WIDTH}"))
    })?;
    if n > MAX_FORMAT_WIDTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("format {kind} exceeds maximum of {MAX_FORMAT_WIDTH}"),
        ));
    }
    Ok(n)
}

/// Inspect a `str.format` spec (text after `:`) and return `(width_bound, fill_char_bytes)`.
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
    let w_digits: usize = rest.bytes().take_while(u8::is_ascii_digit).count();
    let width = if w_digits > 0 { parse_bounded_decimal(&rest[..w_digits], "width")? } else { 0 };
    rest = &rest[w_digits..];
    if rest.starts_with([',', '_']) {
        rest = &rest[1..];
    }
    let precision = if let Some(after_dot) = rest.strip_prefix('.') {
        let p_digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if p_digits > 0 {
            parse_bounded_decimal(&after_dot[..p_digits], "precision")?
        } else {
            0
        }
    } else {
        0
    };
    Ok(width.saturating_mul(fill_bytes).saturating_add(precision))
}

fn resolve_str_format_field(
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
    while !tail.is_empty() {
        if let Some(after_dot) = tail.strip_prefix('.') {
            let end = after_dot.find(['.', '[']).unwrap_or(after_dot.len());
            let attr = &after_dot[..end];
            if attr.is_empty() {
                return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing attribute name after '.'"));
            }
            curr = curr.get_attr(attr)?;
            tail = &after_dot[end..];
        } else if let Some(after_br) = tail.strip_prefix('[') {
            let close = after_br.find(']').ok_or_else(|| {
                minijinja::Error::new(ErrorKind::InvalidOperation, "missing closing ']' in format field")
            })?;
            let key = &after_br[..close];
            curr = if let Ok(num) = key.parse::<usize>() {
                curr.get_item_by_index(num)?
            } else {
                curr.get_attr(key)?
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

fn str_format_fueled(state: &State, fmt_str: &str, args: &[JValue]) -> Result<String, minijinja::Error> {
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
                let start = i + 1;
                let Some(rel_end) = fmt_str[start..].find('}') else {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("missing closing '}}' in format spec at offset {i}"),
                    ));
                };
                let body = &fmt_str[start..start + rel_end];
                i = start + rel_end + 1;
                let (field, spec) = match body.split_once(':') {
                    Some((f, s)) => (f, s),
                    None => (body, ""),
                };
                let min_growth = validate_str_format_spec(spec)?;
                let (_, _, max_bytes) = output_byte_budget(state);
                if out.len().saturating_add(min_growth) > max_bytes {
                    return Err(byte_limit_error(state, "format output exceeds byte limit"));
                }
                let raw_arg =
                    resolve_str_format_field(field, pos_args, &kwargs, &mut arg_index, &mut auto_num, &mut manual_num)?;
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
    let &ty = bytes.get(pos).ok_or_else(|| {
        minijinja::Error::new(ErrorKind::InvalidOperation, "incomplete format spec; missing conversion type")
    })?;
    pos += 1;
    Ok((key, &rest[spec_start..pos], width.saturating_add(precision), ty, pos))
}

fn printf_format_filter(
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
                _ => return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "missing an argument for format spec")),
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

fn min_max_filter(
    state: &State,
    value: JValue,
    kwargs: Kwargs,
    wanted: Ordering,
) -> Result<JValue, minijinja::Error> {
    let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
    let attribute: Option<String> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let mut best: Option<(Value, JValue)> = None;
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let key_j = match attribute.as_deref() {
            Some(attr) => resolve_dotted_path(&item, attr),
            None => item.clone(),
        };
        let key_v = fold_sort_key(state, from_jinja_fueled(state, &key_j)?, case_sensitive)?;
        let take = match &best {
            None => true,
            Some((best_key, _)) => py_cmp_value(state, &key_v, best_key, 0)? == wanted,
        };
        if take {
            best = Some((key_v, item));
        }
    }
    Ok(best.map_or(JValue::UNDEFINED, |(_, item)| item))
}

#[derive(Debug)]
struct GuardedGroupTuple {
    grouper: JValue,
    list: Vec<JValue>,
}

impl Object for GuardedGroupTuple {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &JValue) -> Option<JValue> {
        match (key.as_usize(), key.as_str()) {
            (Some(0), None) | (None, Some("grouper")) => Some(self.grouper.clone()),
            (Some(1), None) | (None, Some("list")) => Some(JValue::make_object_iterable(self.clone(), |this| {
                Box::new(this.list.iter().cloned()) as Box<dyn Iterator<Item = _> + Send + Sync>
            })),
            _ => None,
        }
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(2)
    }
}

fn groupby_filter(
    state: &State,
    value: JValue,
    attribute: Option<String>,
    kwargs: Kwargs,
) -> Result<JValue, minijinja::Error> {
    let default: JValue = kwargs.get::<Option<JValue>>("default")?.unwrap_or(JValue::UNDEFINED);
    let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
    let kw_attr: Option<String> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let attr = match (attribute, kw_attr) {
        (Some(_), Some(_)) => {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                "groupby got multiple values for argument 'attribute'",
            ));
        }
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => {
            return Err(minijinja::Error::new(
                ErrorKind::MissingArgument,
                "groupby requires 'attribute' argument",
            ));
        }
    };
    let mut entries: Vec<(JValue, JValue, Value)> = Vec::new();
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let raw_key = resolve_dotted_path(&item, &attr);
        let key_j = if raw_key.is_undefined() { default.clone() } else { raw_key };
        let key_v = fold_sort_key(state, from_jinja_fueled(state, &key_j)?, case_sensitive)?;
        entries.push((item, key_j, key_v));
    }
    let sorted = stable_merge_sort(state, entries, false)?;
    let mut groups: Vec<JValue> = Vec::new();
    let mut current: Option<(JValue, Value, Vec<JValue>)> = None;
    for (item, key_j, key_v) in sorted {
        let same = match &current {
            Some((_, cur_v, _)) => py_cmp_value(state, cur_v, &key_v, 0)? == Ordering::Equal,
            None => false,
        };
        if same {
            if let Some((_, _, list)) = &mut current {
                list.push(item);
            }
        } else if let Some((grouper, _, list)) = current.replace((key_j, key_v, vec![item])) {
            groups.push(JValue::from_object(GuardedGroupTuple { grouper, list }));
        }
    }
    if let Some((grouper, _, list)) = current {
        groups.push(JValue::from_object(GuardedGroupTuple { grouper, list }));
    }
    Ok(JValue::from_object(groups))
}

fn debug_function(state: &State, args: Rest<JValue>) -> Result<String, minijinja::Error> {
    state.consume_fuel(1)?;
    if args.is_empty() {
        return Ok("<template state>".to_string());
    }
    if args.len() == 1 {
        let val = from_jinja_fueled(state, &args.0[0])?;
        return py_repr_fueled(state, &val);
    }
    let mut items = Vec::with_capacity(args.len());
    for arg in &args.0 {
        items.push(from_jinja_fueled(state, arg)?);
    }
    py_repr_fueled(state, &Value::List(items))
}
