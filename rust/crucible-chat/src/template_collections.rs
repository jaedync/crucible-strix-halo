//! Bounded, fuel-metered collection filters, comparison/containment tests, and globals for chat templates.
//!
//! Companion to `crate::template_guards` (string/pycompat guards) and `crate::template_format` (format guards).

use crate::template::{
    byte_limit_error, fold_sort_key, from_jinja_fueled, output_byte_budget, py_cmp_value, py_repr_fueled, py_text,
    stable_merge_sort, FROM_JINJA_NODE_FUEL, MAX_JINJA_DEPTH,
};
use crate::template_guards::{merge_pos_kw, MAX_COLLECTION_ITEMS};
use crate::value::Value;
use indexmap::IndexMap;
use minijinja::value::{
    from_args, Enumerator, Kwargs, Object, ObjectRepr, Rest, Tuple, Value as JValue, ValueKind, ValueOrKwargs,
};
use minijinja::{Environment, ErrorKind, State};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::sync::Arc;

/// Maximum total cells produced by a single `zip` call across all rows and columns.
const MAX_ZIP_CELLS: usize = 1_000_000;

/// Register guarded collection filters, comparison/containment tests, and global functions.
pub(crate) fn install(env: &mut Environment<'static>) {
    env.add_filter("min", |state: &State, v: JValue, kw: Kwargs| min_max_filter(state, v, kw, Ordering::Less));
    env.add_filter("max", |state: &State, v: JValue, kw: Kwargs| min_max_filter(state, v, kw, Ordering::Greater));
    env.add_filter("groupby", groupby_filter);
    env.add_filter("chain", chain_filter);
    env.add_filter("zip", zip_filter);
    env.add_filter("attr", attr_filter);
    env.add_filter("map", map_filter);
    env.add_filter("sum", sum_filter);
    env.add_filter("select", |state: &mut State, v: JValue, tn: Option<JValue>, args: Rest<ValueOrKwargs>| {
        select_or_reject_filter(state, false, v, tn, args)
    });
    env.add_filter("reject", |state: &mut State, v: JValue, tn: Option<JValue>, args: Rest<ValueOrKwargs>| {
        select_or_reject_filter(state, true, v, tn, args)
    });
    env.add_filter(
        "selectattr",
        |state: &mut State, v: JValue, attr: JValue, tn: Option<JValue>, args: Rest<ValueOrKwargs>| {
            select_or_reject_attr_filter(state, false, v, attr, tn, args)
        },
    );
    env.add_filter(
        "rejectattr",
        |state: &mut State, v: JValue, attr: JValue, tn: Option<JValue>, args: Rest<ValueOrKwargs>| {
            select_or_reject_attr_filter(state, true, v, attr, tn, args)
        },
    );

    for name in ["eq", "equalto", "=="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| bounded_jvalue_eq(state, &a, &b, 0));
    }
    for name in ["ne", "!="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| Ok(!bounded_jvalue_eq(state, &a, &b, 0)?));
    }
    for name in ["lt", "lessthan", "<"] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| {
            Ok(bounded_jvalue_cmp(state, &a, &b, 0)? == Ordering::Less)
        });
    }
    for name in ["le", "<="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| {
            Ok(bounded_jvalue_cmp(state, &a, &b, 0)? != Ordering::Greater)
        });
    }
    for name in ["gt", "greaterthan", ">"] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| {
            Ok(bounded_jvalue_cmp(state, &a, &b, 0)? == Ordering::Greater)
        });
    }
    for name in ["ge", ">="] {
        env.add_test(name, |state: &State, a: JValue, b: JValue| {
            Ok(bounded_jvalue_cmp(state, &a, &b, 0)? != Ordering::Less)
        });
    }
    env.add_test("in", bounded_in_test);
    env.add_test("iterable", |state: &State, v: JValue| -> Result<bool, minijinja::Error> {
        state.consume_fuel(1)?;
        match v.kind() {
            ValueKind::String | ValueKind::Undefined | ValueKind::None => Ok(true),
            _ => Ok(minijinja::tests::is_iterable(&v)),
        }
    });
    env.add_test("sameas", |state: &State, a: JValue, b: JValue| -> Result<bool, minijinja::Error> {
        state.consume_fuel(1)?;
        if a.kind() == b.kind() {
            if a.kind() == ValueKind::String {
                if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
                    if sa.len() == sb.len() && sa.len() >= 64 {
                        state.consume_fuel((sa.len() as u64) / 64)?;
                    }
                }
            } else if a.kind() == ValueKind::Bytes {
                if let (Some(ba), Some(bb)) = (a.as_bytes(), b.as_bytes()) {
                    if ba.len() == bb.len() && ba.len() >= 64 {
                        state.consume_fuel((ba.len() as u64) / 64)?;
                    }
                }
            }
        }
        Ok(minijinja::tests::is_sameas(&a, &b))
    });

    env.add_function("debug", debug_function);
    env.add_function("dict", dict_function);
    env.add_function("namespace", namespace_function);
}

pub(crate) fn is_scalar_jvalue(v: &JValue) -> bool {
    matches!(
        v.kind(),
        ValueKind::Undefined
            | ValueKind::None
            | ValueKind::Bool
            | ValueKind::Number
            | ValueKind::String
            | ValueKind::Bytes
            | ValueKind::Plain
    )
}

pub(crate) fn validate_jvalue_bounded(state: &State, v: &JValue, depth: usize) -> Result<(), minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(if depth == 0 { 1 } else { FROM_JINJA_NODE_FUEL })?;
    match v.kind() {
        ValueKind::String => {
            if let Some(s) = v.as_str() {
                if s.len() >= 64 {
                    state.consume_fuel((s.len() as u64) / 64)?;
                }
            }
        }
        ValueKind::Bytes => {
            if let Some(b) = v.as_bytes() {
                if b.len() >= 64 {
                    state.consume_fuel((b.len() as u64) / 64)?;
                }
            }
        }
        ValueKind::Seq | ValueKind::Iterable => {
            for item in v.try_iter()?.checked() {
                validate_jvalue_bounded(state, &item?, depth + 1)?;
            }
        }
        ValueKind::Map => {
            for key in v.try_iter()?.checked() {
                let key = key?;
                validate_jvalue_bounded(state, &key, depth + 1)?;
                validate_jvalue_bounded(state, &v.get_item(&key)?, depth + 1)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Charge lookup fuel for scalar string/bytes keys and bound-check container keys before map/item lookup.
pub(crate) fn charge_key_lookup(state: &State, key: &JValue) -> Result<(), minijinja::Error> {
    match key.kind() {
        ValueKind::String => {
            if let Some(s) = key.as_str() {
                if s.len() >= 64 {
                    state.consume_fuel((s.len() as u64) / 64)?;
                }
            }
            Ok(())
        }
        ValueKind::Bytes => {
            if let Some(b) = key.as_bytes() {
                if b.len() >= 64 {
                    state.consume_fuel((b.len() as u64) / 64)?;
                }
            }
            Ok(())
        }
        _ if is_scalar_jvalue(key) => Ok(()),
        _ => validate_jvalue_bounded(state, key, 0),
    }
}

/// Fuel-metered item lookup matching `minijinja::Value::get_item` without unbounded `Iterable`/`String` scans.
pub(crate) fn bounded_get_item(state: &State, container: &JValue, key: &JValue) -> Result<JValue, minijinja::Error> {
    state.consume_fuel(1)?;
    charge_key_lookup(state, key)?;
    if container.is_undefined() {
        return container.get_item(key);
    }
    match container.kind() {
        ValueKind::String => {
            let len = container.as_str().map_or(0, str::len);
            state.consume_fuel((len as u64 / 64).max(1))?;
            container.get_item(key)
        }
        ValueKind::Iterable => {
            if let Some(rv) = container.as_object().and_then(|o| o.get_value(key)) {
                return Ok(rv);
            }
            let Some(raw_i) = key.as_i64().and_then(|v| isize::try_from(v).ok()) else {
                return Ok(JValue::UNDEFINED);
            };
            if let Some(len) = container.len() {
                let target = if raw_i < 0 {
                    let Some(idx) = len.checked_sub(raw_i.unsigned_abs()) else {
                        return Ok(JValue::UNDEFINED);
                    };
                    idx
                } else {
                    raw_i as usize
                };
                let steps = target.min(len) as u64;
                if steps > 0 {
                    state.consume_fuel(steps)?;
                }
                return container.get_item(key);
            }
            if raw_i < 0 {
                return Ok(JValue::UNDEFINED);
            }
            let target = raw_i as usize;
            for (idx, item) in container.try_iter()?.checked().enumerate() {
                state.consume_fuel(1)?;
                let item = item?;
                if idx == target {
                    return Ok(item);
                }
            }
            Ok(JValue::UNDEFINED)
        }
        _ => container.get_item(key),
    }
}

/// Depth- and fuel-bounded equality matching `minijinja::Value::PartialEq` (tuples, iterables, and undefined map values).
pub(crate) fn bounded_jvalue_eq(state: &State, a: &JValue, b: &JValue, depth: usize) -> Result<bool, minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(if depth == 0 { 1 } else { FROM_JINJA_NODE_FUEL })?;
    if is_scalar_jvalue(a) && is_scalar_jvalue(b) {
        if a.kind() == ValueKind::String && b.kind() == ValueKind::String {
            if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
                if sa.len() == sb.len() && sa.len() >= 64 {
                    state.consume_fuel((sa.len() as u64) / 64)?;
                }
                return Ok(sa == sb);
            }
        } else if a.kind() == ValueKind::Bytes && b.kind() == ValueKind::Bytes {
            if let (Some(ba), Some(bb)) = (a.as_bytes(), b.as_bytes()) {
                if ba.len() == bb.len() && ba.len() >= 64 {
                    state.consume_fuel((ba.len() as u64) / 64)?;
                }
                return Ok(ba == bb);
            }
        }
        return Ok(a == b);
    }
    if a.is_tuple() != b.is_tuple() {
        return Ok(false);
    }
    match (a.kind(), b.kind()) {
        (ValueKind::Seq | ValueKind::Iterable, ValueKind::Seq | ValueKind::Iterable) => {
            if let (Some(la), Some(lb)) = (a.len(), b.len()) {
                if la != lb {
                    return Ok(false);
                }
            }
            let mut ia = a.try_iter()?.checked();
            let mut ib = b.try_iter()?.checked();
            loop {
                match (ia.next(), ib.next()) {
                    (Some(xa), Some(xb)) => {
                        if !bounded_jvalue_eq(state, &xa?, &xb?, depth + 1)? {
                            return Ok(false);
                        }
                    }
                    (None, None) => return Ok(true),
                    (Some(xa), None) => {
                        let _xa = xa?;
                        return Ok(false);
                    }
                    (None, Some(xb)) => {
                        let _xb = xb?;
                        return Ok(false);
                    }
                }
            }
        }
        (ValueKind::Map, ValueKind::Map) => {
            let mut need_len_check = true;
            if let (Some(la), Some(lb)) = (a.len(), b.len()) {
                if la != lb {
                    return Ok(false);
                }
                need_len_check = false;
            }
            let Some(b_obj) = b.as_object() else {
                return Ok(false);
            };
            let mut a_count = 0usize;
            for key in a.try_iter()?.checked() {
                let key = key?;
                a_count += 1;
                if !is_scalar_jvalue(&key) {
                    validate_jvalue_bounded(state, &key, depth + 1)?;
                }
                let Some(bv) = b_obj.get_value(&key) else {
                    return Ok(false);
                };
                if !bounded_jvalue_eq(state, &a.get_item(&key)?, &bv, depth + 1)? {
                    return Ok(false);
                }
            }
            if !need_len_check {
                return Ok(true);
            }
            let mut b_count = 0usize;
            for k in b.try_iter()?.checked() {
                state.consume_fuel(1)?;
                let _k = k?;
                b_count += 1;
            }
            Ok(a_count == b_count)
        }
        _ => Ok(false),
    }
}

/// Depth- and fuel-bounded ordering matching `minijinja::Value::Ord` semantics.
fn bounded_jvalue_cmp(state: &State, a: &JValue, b: &JValue, depth: usize) -> Result<Ordering, minijinja::Error> {
    if depth > MAX_JINJA_DEPTH {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("template value exceeds maximum nesting depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    state.consume_fuel(if depth == 0 { 1 } else { FROM_JINJA_NODE_FUEL })?;
    if is_scalar_jvalue(a) && is_scalar_jvalue(b) {
        if a.kind() == ValueKind::String && b.kind() == ValueKind::String {
            if let (Some(sa), Some(sb)) = (a.as_str(), b.as_str()) {
                let min_len = sa.len().min(sb.len());
                if min_len >= 64 {
                    state.consume_fuel((min_len as u64) / 64)?;
                }
                return Ok(sa.cmp(sb));
            }
        } else if a.kind() == ValueKind::Bytes && b.kind() == ValueKind::Bytes {
            if let (Some(ba), Some(bb)) = (a.as_bytes(), b.as_bytes()) {
                let min_len = ba.len().min(bb.len());
                if min_len >= 64 {
                    state.consume_fuel((min_len as u64) / 64)?;
                }
                return Ok(ba.cmp(bb));
            }
        }
        return Ok(a.cmp(b));
    }
    let kind_ord = a.kind().cmp(&b.kind());
    if kind_ord != Ordering::Equal {
        return Ok(kind_ord);
    }
    let tuple_ord = a.is_tuple().cmp(&b.is_tuple());
    if tuple_ord != Ordering::Equal {
        return Ok(tuple_ord);
    }
    match a.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            let mut ia = a.try_iter()?.checked();
            let mut ib = b.try_iter()?.checked();
            loop {
                match (ia.next(), ib.next()) {
                    (Some(xa), Some(xb)) => {
                        let ord = bounded_jvalue_cmp(state, &xa?, &xb?, depth + 1)?;
                        if ord != Ordering::Equal {
                            return Ok(ord);
                        }
                    }
                    (None, None) => return Ok(Ordering::Equal),
                    (None, Some(_)) => return Ok(Ordering::Less),
                    (Some(_), None) => return Ok(Ordering::Greater),
                }
            }
        }
        ValueKind::Map => {
            let mut ia = a.try_iter()?.checked();
            let mut ib = b.try_iter()?.checked();
            loop {
                match (ia.next(), ib.next()) {
                    (Some(ka), Some(kb)) => {
                        let (ka, kb) = (ka?, kb?);
                        let kord = bounded_jvalue_cmp(state, &ka, &kb, depth + 1)?;
                        if kord != Ordering::Equal {
                            return Ok(kord);
                        }
                        let vord = bounded_jvalue_cmp(state, &a.get_item(&ka)?, &b.get_item(&kb)?, depth + 1)?;
                        if vord != Ordering::Equal {
                            return Ok(vord);
                        }
                    }
                    (None, None) => return Ok(Ordering::Equal),
                    (None, Some(_)) => return Ok(Ordering::Less),
                    (Some(_), None) => return Ok(Ordering::Greater),
                }
            }
        }
        _ => Ok(Ordering::Equal),
    }
}

fn bounded_in_test(state: &State, value: JValue, container: JValue) -> Result<bool, minijinja::Error> {
    if container.is_undefined() {
        return Ok(false);
    }
    if let Some(hay) = container.as_str() {
        let needle = py_text(state, &value)?;
        state.consume_fuel(((hay.len().saturating_add(needle.len())) as u64 / 64).max(1))?;
        return Ok(hay.contains(&needle));
    }
    match container.kind() {
        ValueKind::Plain => Ok(false),
        ValueKind::Map => {
            state.consume_fuel(1)?;
            charge_key_lookup(state, &value)?;
            Ok(container.as_object().is_some_and(|obj| obj.get_value(&value).is_some()))
        }
        ValueKind::Seq | ValueKind::Iterable => {
            for item in container.try_iter()?.checked() {
                state.consume_fuel(1)?;
                if bounded_jvalue_eq(state, &item?, &value, 0)? {
                    return Ok(true);
                }
            }
            Ok(false)
        }
        _ => Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            "cannot perform a containment check on this value",
        )),
    }
}

pub(crate) fn resolve_dotted_path(state: &State, item: &JValue, attr: &str) -> Result<JValue, minijinja::Error> {
    if attr.split('.').nth(MAX_JINJA_DEPTH).is_some() {
        return Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("attribute path exceeds maximum depth of {MAX_JINJA_DEPTH}"),
        ));
    }
    let mut curr = item.clone();
    for seg in attr.split('.') {
        state.consume_fuel(1)?;
        if curr.is_undefined() {
            return Ok(JValue::UNDEFINED);
        }
        let next = if matches!(curr.kind(), ValueKind::Seq | ValueKind::Iterable | ValueKind::String | ValueKind::Bytes)
        {
            match seg.parse::<usize>() {
                Ok(idx) => bounded_get_item(state, &curr, &JValue::from(idx))?,
                Err(_) => bounded_get_item(state, &curr, &JValue::from(seg))?,
            }
        } else {
            bounded_get_item(state, &curr, &JValue::from(seg))?
        };
        if next.is_undefined() {
            return Ok(JValue::UNDEFINED);
        }
        curr = next;
    }
    Ok(curr)
}

fn chain_filter(state: &State, value: JValue, others: Rest<JValue>) -> Result<JValue, minijinja::Error> {
    let mut sources = Vec::with_capacity(1 + others.0.len());
    sources.push(value);
    sources.extend(others.0);
    state.consume_fuel(sources.len().max(1) as u64)?;

    if sources.iter().all(|v| v.kind() == ValueKind::Map) {
        let mut merged: IndexMap<JValue, JValue> = IndexMap::new();
        for src in sources {
            for key in src.try_iter()?.checked() {
                state.consume_fuel(1)?;
                let key = key?;
                charge_key_lookup(state, &key)?;
                if !merged.contains_key(&key) && merged.len() >= MAX_COLLECTION_ITEMS {
                    return Err(minijinja::Error::new(
                        ErrorKind::InvalidOperation,
                        format!("chain output exceeds maximum of {MAX_COLLECTION_ITEMS} entries"),
                    ));
                }
                merged.insert(key.clone(), src.get_item(&key)?);
            }
        }
        return Ok(JValue::from_pairs(merged));
    }

    let mut out = Vec::new();
    for src in sources {
        for item in src.try_iter()?.checked() {
            state.consume_fuel(1)?;
            if out.len() >= MAX_COLLECTION_ITEMS {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("chain output exceeds maximum of {MAX_COLLECTION_ITEMS} elements"),
                ));
            }
            out.push(item?);
        }
    }
    Ok(JValue::from(out))
}

fn zip_filter(state: &State, value: JValue, others: Rest<JValue>) -> Result<JValue, minijinja::Error> {
    let mut sources = Vec::with_capacity(1 + others.0.len());
    sources.push(value);
    sources.extend(others.0);
    state.consume_fuel(sources.len().max(1) as u64)?;

    let mut iters = Vec::with_capacity(sources.len());
    for val in &sources {
        let iter = val.try_iter().map_err(|_| {
            minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("zip filter argument must be iterable, got {}", val.kind()),
            )
        })?;
        iters.push(iter.checked());
    }
    let mut rows = Vec::new();
    let mut total_cells = 0usize;
    loop {
        let mut tuple = Vec::with_capacity(iters.len());
        for iter in &mut iters {
            match iter.next() {
                Some(item) => {
                    state.consume_fuel(1)?;
                    total_cells += 1;
                    if total_cells > MAX_ZIP_CELLS {
                        return Err(minijinja::Error::new(
                            ErrorKind::InvalidOperation,
                            format!("zip output exceeds maximum of {MAX_ZIP_CELLS} elements"),
                        ));
                    }
                    tuple.push(item?);
                }
                None => return Ok(JValue::from(rows)),
            }
        }
        if rows.len() >= MAX_COLLECTION_ITEMS {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("zip output exceeds maximum of {MAX_COLLECTION_ITEMS} rows"),
            ));
        }
        rows.push(JValue::from(Tuple::from(tuple)));
    }
}

fn attr_filter(state: &State, value: JValue, key: JValue) -> Result<JValue, minijinja::Error> {
    bounded_get_item(state, &value, &key)
}

fn map_filter(state: &mut State, value: JValue, args: Rest<ValueOrKwargs>) -> Result<Vec<JValue>, minijinja::Error> {
    let raw: Vec<JValue> = args.0.iter().map(|v| (**v).clone()).collect();
    let (pos_args, kwargs): (&[JValue], Kwargs) = from_args(&raw)?;
    if kwargs.has("attribute") {
        if !pos_args.is_empty() {
            return Err(minijinja::Error::from(ErrorKind::TooManyArguments));
        }
        let attr: JValue = kwargs.get("attribute")?;
        let default: JValue = if kwargs.has("default") { kwargs.get("default")? } else { JValue::UNDEFINED };
        kwargs.assert_all_used()?;
        charge_key_lookup(state, &attr)?;
        let attr_path = if attr.kind() == ValueKind::String { attr.as_str().map(str::to_string) } else { None };
        let mut rv = Vec::new();
        for item in value.try_iter()?.checked() {
            state.consume_fuel(1)?;
            let item = item?;
            let sub = match attr_path.as_deref() {
                Some(path) => Ok(resolve_dotted_path(state, &item, path)?),
                None => bounded_get_item(state, &item, &attr),
            };
            rv.push(match (sub, &default) {
                (Ok(v), _) if !v.is_undefined() => v,
                (Ok(_), d) => d.clone(),
                (Err(e), d) if e.kind() == ErrorKind::UndefinedError && !d.is_undefined() => d.clone(),
                (Err(e), _) => return Err(e),
            });
        }
        return Ok(rv);
    }
    let filter_name = pos_args
        .first()
        .ok_or_else(|| minijinja::Error::new(ErrorKind::InvalidOperation, "filter name is required"))?;
    if filter_name.as_str().is_none() {
        return Err(minijinja::Error::new(ErrorKind::InvalidOperation, "filter name must be a string"));
    }
    minijinja::filters::map(state, value, args)
}

fn select_or_reject_filter(
    state: &mut State,
    invert: bool,
    value: JValue,
    test_name: Option<JValue>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<JValue>, minijinja::Error> {
    let test_str = match test_name {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(Cow::Owned(py_text(state, &v)?)),
        _ => None,
    };
    if invert {
        minijinja::filters::reject(state, value, test_str, args)
    } else {
        minijinja::filters::select(state, value, test_str, args)
    }
}

fn select_or_reject_attr_filter(
    state: &mut State,
    invert: bool,
    value: JValue,
    attr: JValue,
    test_name: Option<JValue>,
    args: Rest<ValueOrKwargs>,
) -> Result<Vec<JValue>, minijinja::Error> {
    let attr_str = py_text(state, &attr)?;
    let test_str = match test_name {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(Cow::Owned(py_text(state, &v)?)),
        _ => None,
    };
    if test_str.is_none() {
        let mut rv = Vec::new();
        for item in value.try_iter()?.checked() {
            state.consume_fuel(1)?;
            let item = item?;
            if resolve_dotted_path(state, &item, &attr_str)?.is_true() != invert {
                rv.push(item);
            }
        }
        return Ok(rv);
    }
    if let Some(ref name) = test_str {
        if !minijinja::tests::is_test(state, name) {
            return Err(minijinja::Error::from(ErrorKind::UnknownTest));
        }
    }
    let mut pairs = Vec::new();
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let extracted = resolve_dotted_path(state, &item, &attr_str)?;
        pairs.push(JValue::from(vec![item, extracted]));
    }
    let filtered = if invert {
        minijinja::filters::rejectattr(state, JValue::from(pairs), Cow::Borrowed("1"), test_str, args)?
    } else {
        minijinja::filters::selectattr(state, JValue::from(pairs), Cow::Borrowed("1"), test_str, args)?
    };
    let mut out = Vec::with_capacity(filtered.len());
    for pair in filtered {
        state.consume_fuel(1)?;
        out.push(pair.get_item_by_index(0)?);
    }
    Ok(out)
}

fn sum_strings(state: &State, values: &JValue, attr: Option<&str>, start: &JValue) -> Result<JValue, minijinja::Error> {
    let s0 = start.as_str().unwrap_or_default();
    let (_, _, max_bytes) = output_byte_budget(state);
    if s0.len() > max_bytes {
        return Err(byte_limit_error(state, "sum output exceeds byte limit"));
    }
    let mut all_safe = start.is_safe();
    let mut out = s0.to_string();
    for item in values.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let val = match attr {
            Some(p) => resolve_dotted_path(state, &item, p)?,
            None => item,
        };
        if val.is_undefined() {
            continue;
        }
        let Some(piece) = val.as_str() else {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("tried to use + operator on unsupported types string and {}", val.kind()),
            ));
        };
        let (_, _, budget) = output_byte_budget(state);
        if out.len().checked_add(piece.len()).is_none_or(|n| n > budget) {
            return Err(byte_limit_error(state, "sum output exceeds byte limit"));
        }
        if piece.len() >= 64 {
            state.consume_fuel((piece.len() as u64) / 64)?;
        }
        all_safe &= val.is_safe();
        out.push_str(piece);
    }
    Ok(if all_safe { JValue::from_safe_string(out) } else { JValue::from(out) })
}

fn sum_seqs(state: &State, values: &JValue, attr: Option<&str>, start: &JValue) -> Result<JValue, minijinja::Error> {
    let is_tuple = start.is_tuple();
    let mut acc = Vec::new();
    for x in start.try_iter()?.checked() {
        state.consume_fuel(1)?;
        if acc.len() >= MAX_COLLECTION_ITEMS {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("sum output exceeds maximum of {MAX_COLLECTION_ITEMS} elements"),
            ));
        }
        acc.push(x?);
    }
    for item in values.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let val = match attr {
            Some(p) => resolve_dotted_path(state, &item, p)?,
            None => item,
        };
        if val.is_undefined() {
            continue;
        }
        if is_tuple != val.is_tuple() || !matches!(val.kind(), ValueKind::Seq | ValueKind::Iterable) {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("cannot sum sequence with {}", val.kind()),
            ));
        }
        for x in val.try_iter()?.checked() {
            state.consume_fuel(1)?;
            if acc.len() >= MAX_COLLECTION_ITEMS {
                return Err(minijinja::Error::new(
                    ErrorKind::InvalidOperation,
                    format!("sum output exceeds maximum of {MAX_COLLECTION_ITEMS} elements"),
                ));
            }
            acc.push(x?);
        }
    }
    Ok(if is_tuple { JValue::from(Tuple::from(acc)) } else { JValue::from(acc) })
}

fn sum_numbers(state: &State, values: &JValue, attr: Option<&str>, start: JValue) -> Result<JValue, minijinja::Error> {
    let mut acc_i: Option<i128> = if start.kind() == ValueKind::Bool {
        Some(i128::from(start.is_true()))
    } else if start.is_integer() {
        i128::try_from(start.clone()).ok()
    } else {
        None
    };
    let mut acc_f: f64 = if acc_i.is_none() { f64::try_from(start)? } else { 0.0 };
    for item in values.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let val = match attr {
            Some(p) => resolve_dotted_path(state, &item, p)?,
            None => item,
        };
        if val.is_undefined() {
            continue;
        }
        if !matches!(val.kind(), ValueKind::Number | ValueKind::Bool) {
            return Err(minijinja::Error::new(
                ErrorKind::InvalidOperation,
                format!("can only sum numbers, got {}", val.kind()),
            ));
        }
        if let Some(ai) = acc_i {
            if val.kind() == ValueKind::Bool {
                let bi = i128::from(val.is_true());
                acc_i = ai.checked_add(bi);
                if acc_i.is_none() {
                    acc_f = (ai as f64) + (bi as f64);
                }
            } else if val.is_integer() {
                if let Ok(bi) = i128::try_from(val.clone()) {
                    acc_i = ai.checked_add(bi);
                    if acc_i.is_none() {
                        acc_f = (ai as f64) + (bi as f64);
                    }
                } else {
                    acc_i = None;
                    acc_f = (ai as f64) + f64::try_from(val)?;
                }
            } else {
                acc_i = None;
                acc_f = (ai as f64) + f64::try_from(val)?;
            }
        } else {
            let b = if val.kind() == ValueKind::Bool { f64::from(u8::from(val.is_true())) } else { f64::try_from(val)? };
            acc_f += b;
        }
    }
    Ok(match acc_i {
        Some(i) => i64::try_from(i).map_or_else(|_| JValue::from(i), JValue::from),
        None => JValue::from(acc_f),
    })
}

fn sum_filter(
    state: &State,
    values: JValue,
    attribute: Option<JValue>,
    start: Option<JValue>,
    kwargs: Kwargs,
) -> Result<JValue, minijinja::Error> {
    let attr_val = merge_pos_kw("attribute", attribute, kwargs.get("attribute")?)?;
    let start = merge_pos_kw("start", start, kwargs.get("start")?)?.unwrap_or_else(|| JValue::from(0));
    kwargs.assert_all_used()?;
    let attr = match attr_val {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(py_text(state, &v)?),
        _ => None,
    };
    if start.as_str().is_some() {
        sum_strings(state, &values, attr.as_deref(), &start)
    } else if matches!(start.kind(), ValueKind::Seq | ValueKind::Iterable) {
        sum_seqs(state, &values, attr.as_deref(), &start)
    } else if matches!(start.kind(), ValueKind::Number | ValueKind::Bool) {
        sum_numbers(state, &values, attr.as_deref(), start)
    } else {
        Err(minijinja::Error::new(
            ErrorKind::InvalidOperation,
            format!("can only sum numbers, sequences, or strings, got {}", start.kind()),
        ))
    }
}

fn min_max_filter(state: &State, value: JValue, kwargs: Kwargs, wanted: Ordering) -> Result<JValue, minijinja::Error> {
    let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
    let attribute: Option<JValue> = kwargs.get("attribute")?;
    kwargs.assert_all_used()?;
    let attr = match attribute {
        Some(v) if !v.is_none() && !v.is_undefined() => Some(py_text(state, &v)?),
        _ => None,
    };
    let mut best: Option<(Value, JValue)> = None;
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let key_j = match attr.as_deref() {
            Some(a) => resolve_dotted_path(state, &item, a)?,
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
    attribute: Option<JValue>,
    kwargs: Kwargs,
) -> Result<JValue, minijinja::Error> {
    let default: JValue = kwargs.get::<Option<JValue>>("default")?.unwrap_or(JValue::UNDEFINED);
    let case_sensitive: bool = kwargs.get::<Option<bool>>("case_sensitive")?.unwrap_or(false);
    let attr_val = merge_pos_kw("attribute", attribute, kwargs.get("attribute")?)?.ok_or_else(|| {
        minijinja::Error::new(ErrorKind::MissingArgument, "groupby requires 'attribute' argument")
    })?;
    kwargs.assert_all_used()?;
    let attr = py_text(state, &attr_val)?;
    let mut entries: Vec<(JValue, JValue, Value)> = Vec::new();
    for item in value.try_iter()?.checked() {
        state.consume_fuel(1)?;
        let item = item?;
        let raw_key = resolve_dotted_path(state, &item, &attr)?;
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

fn dict_function(state: &State, value: Option<JValue>, update_with: Kwargs) -> Result<JValue, minijinja::Error> {
    state.consume_fuel(1)?;
    if let Some(ref v) = value {
        if v.kind() == ValueKind::Map {
            for k in v.try_iter()?.checked() {
                state.consume_fuel(1)?;
                let k = k?;
                charge_key_lookup(state, &k)?;
            }
        }
    }
    for _key in update_with.args() {
        state.consume_fuel(1)?;
    }
    minijinja::functions::dict(value, update_with)
}

fn namespace_function(state: &State, defaults: Option<ValueOrKwargs>) -> Result<JValue, minijinja::Error> {
    state.consume_fuel(1)?;
    if let Some(ref d) = defaults {
        if d.kind() == ValueKind::Map {
            for k in d.try_iter()?.checked() {
                state.consume_fuel(1)?;
                let _k = k?;
            }
        }
    }
    let ns = minijinja::functions::namespace(defaults)?;
    crate::template_guards::track_render_namespace(&ns);
    Ok(ns)
}
