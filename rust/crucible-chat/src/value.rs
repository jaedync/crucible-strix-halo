//! A JSON-like value with Python's semantics: the server (server/) works on Python objects that json.loads made, so
//! an int and a float stay apart (1 and 1.0 render differently), a float can be NaN or infinite, and a dict keeps
//! its insertion order.
use crate::exact_cache::ProcessTextState;
use indexmap::{map, IndexMap};
use std::ops::{Deref, DerefMut};

type Entries = IndexMap<String, Value, ProcessTextState>;

/// A Python dict with str keys. Clients choose the keys: the hash starts at a secret value of this process.
#[derive(Clone, Default)]
pub struct Dict(Entries);

impl Dict {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(entries: usize) -> Self {
        Self(Entries::with_capacity_and_hasher(entries, ProcessTextState))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn keys(&self) -> map::Keys<'_, String, Value> {
        self.0.keys()
    }
}

impl std::fmt::Debug for Dict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl Deref for Dict {
    type Target = Entries;

    #[inline]
    fn deref(&self) -> &Entries {
        &self.0
    }
}

impl DerefMut for Dict {
    #[inline]
    fn deref_mut(&mut self) -> &mut Entries {
        &mut self.0
    }
}

impl<const N: usize> From<[(String, Value); N]> for Dict {
    fn from(entries: [(String, Value); N]) -> Self {
        entries.into_iter().collect()
    }
}

impl FromIterator<(String, Value)> for Dict {
    fn from_iter<I: IntoIterator<Item = (String, Value)>>(entries: I) -> Self {
        Self(entries.into_iter().collect())
    }
}

impl Extend<(String, Value)> for Dict {
    fn extend<I: IntoIterator<Item = (String, Value)>>(&mut self, entries: I) {
        self.0.extend(entries);
    }
}

impl IntoIterator for Dict {
    type Item = (String, Value);
    type IntoIter = map::IntoIter<String, Value>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

impl<'a> IntoIterator for &'a Dict {
    type Item = (&'a String, &'a Value);
    type IntoIter = map::Iter<'a, String, Value>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<'a> IntoIterator for &'a mut Dict {
    type Item = (&'a String, &'a mut Value);
    type IntoIter = map::IterMut<'a, String, Value>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}

#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    /// A Python int. Big holds the decimal text of an int outside i64 (normalized: no "+", no leading zeros, no "-0").
    Int(i64),
    Big(String),
    Float(f64),
    Str(String),
    List(Vec<Value>),
    Dict(Dict),
}

impl Value {
    pub fn str(text: impl Into<String>) -> Value {
        Value::Str(text.into())
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_dict(&self) -> Option<&Dict> {
        match self {
            Value::Dict(d) => Some(d),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(l) => Some(l),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// dict.get(key) of a dict; None for a missing key or a value that is not a dict.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_dict().and_then(|d| d.get(key))
    }

    /// Python truthiness (bool(value)).
    pub fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Big(_) => true,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Dict(d) => !d.is_empty(),
        }
    }

    /// Python type name, for error text.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) | Value::Big(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) => "str",
            Value::List(_) => "list",
            Value::Dict(_) => "dict",
        }
    }
}

/// Python == on JSON-like values: 1 == 1.0 == True, dict equality ignores order.
pub fn py_eq(a: &Value, b: &Value) -> bool {
    use Value::*;
    match (a, b) {
        (Null, Null) => true,
        (Str(x), Str(y)) => x == y,
        (List(x), List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q)),
        (Dict(x), Dict(y)) => x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w))),
        (Big(x), Big(y)) => x == y,
        (Big(x), Float(f)) | (Float(f), Big(x)) => f.is_finite() && f.fract() == 0.0 && float_int_text(*f) == *x,
        _ => match (number(a), number(b)) {
            (Some(Num::I(x)), Some(Num::I(y))) => x == y,
            (Some(Num::I(x)), Some(Num::F(y))) | (Some(Num::F(y)), Some(Num::I(x))) => int_eq_float(x, y),
            (Some(Num::F(x)), Some(Num::F(y))) => x == y,
            _ => false,
        },
    }
}

enum Num {
    I(i64),
    F(f64),
}

fn number(v: &Value) -> Option<Num> {
    match v {
        Value::Bool(b) => Some(Num::I(i64::from(*b))),
        Value::Int(i) => Some(Num::I(*i)),
        Value::Float(f) => Some(Num::F(*f)),
        _ => None,
    }
}

/// Exact int == float, as Python compares them (no rounding of the int).
pub fn int_eq_float(i: i64, f: f64) -> bool {
    if !f.is_finite() || f.fract() != 0.0 || f.abs() >= 9.3e18 {
        return false;
    }
    (f as i128) == i128::from(i)
}

/// Python's ordering of two numbers (int, float or bool), None when either is not a number or a NaN is involved.
pub fn py_cmp_num(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    match (number(a), number(b)) {
        (Some(Num::I(x)), Some(Num::I(y))) => Some(x.cmp(&y)),
        (Some(Num::F(x)), Some(Num::F(y))) => x.partial_cmp(&y),
        (Some(Num::I(x)), Some(Num::F(y))) => cmp_int_float(x, y),
        (Some(Num::F(x)), Some(Num::I(y))) => cmp_int_float(y, x).map(|o| o.reverse()),
        _ => match (a, b) {
            (Value::Big(_), _) | (_, Value::Big(_)) => cmp_exact(a, b),
            _ => None,
        },
    }
}

/// The decimal text of an integral finite float, exact (Rust's fixed-precision formatting does not round it).
fn float_int_text(f: f64) -> String {
    if f == 0.0 {
        "0".into()
    } else {
        format!("{f:.0}")
    }
}

/// Numeric order of two normalized integer texts (see Value::Big).
fn cmp_int_text(a: &str, b: &str) -> std::cmp::Ordering {
    let (an, bn) = (a.starts_with('-'), b.starts_with('-'));
    let magnitude = |s: &str| {
        let digits = s.trim_start_matches('-');
        (digits.len(), digits.to_string())
    };
    match (an, bn) {
        (false, true) => std::cmp::Ordering::Greater,
        (true, false) => std::cmp::Ordering::Less,
        (false, false) => magnitude(a).cmp(&magnitude(b)),
        (true, true) => magnitude(b).cmp(&magnitude(a)),
    }
}

/// Python's exact order of numbers when one is a big int: int texts compare as integers; a float compares by its
/// integral part, then by its fraction (Python does not round the int to a float).
fn cmp_exact(a: &Value, b: &Value) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    let int_text = |v: &Value| match v {
        Value::Big(s) => Some(s.clone()),
        Value::Int(i) => Some(i.to_string()),
        Value::Bool(b) => Some(u8::from(*b).to_string()),
        _ => None,
    };
    match (int_text(a), int_text(b), a, b) {
        (Some(x), Some(y), _, _) => Some(cmp_int_text(&x, &y)),
        (Some(x), None, _, Value::Float(f)) => cmp_int_text_float(&x, *f),
        (None, Some(y), Value::Float(f), _) => cmp_int_text_float(&y, *f).map(Ordering::reverse),
        _ => None,
    }
}

fn cmp_int_text_float(i: &str, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if f.is_nan() {
        return None;
    }
    if f.is_infinite() {
        return Some(if f > 0.0 { Ordering::Less } else { Ordering::Greater });
    }
    match cmp_int_text(i, &float_int_text(f.trunc())) {
        Ordering::Equal => 0.0f64.partial_cmp(&f.fract()),
        order => Some(order),
    }
}

fn cmp_int_float(i: i64, f: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if f.is_nan() {
        return None;
    }
    if f >= 9.3e18 {
        return Some(Ordering::Less);
    }
    if f <= -9.3e18 {
        return Some(Ordering::Greater);
    }
    // |f| < 2^63.1: compare in i128 with the fraction.
    let floor = f.floor();
    let fi = floor as i128;
    let ii = i128::from(i);
    if ii != fi {
        return Some(ii.cmp(&fi));
    }
    Some(if f > floor { Ordering::Less } else { Ordering::Equal })
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// A dict with the seeded hash gives the entries, the order and the text of a map with the default hash.
        #[test]
        fn a_dict_equals_a_map_with_the_default_hash(
            steps in prop::collection::vec(("[a-dé\x00]{0,10}", any::<i64>(), any::<bool>()), 0..80),
        ) {
            let mut dict = Dict::new();
            let mut map: IndexMap<String, Value> = IndexMap::new();
            for (key, number, insert) in steps {
                if insert {
                    let old = dict.insert(key.clone(), Value::Int(number)).is_some();
                    prop_assert_eq!(old, map.insert(key, Value::Int(number)).is_some());
                } else {
                    prop_assert_eq!(dict.shift_remove(&key).is_some(), map.shift_remove(&key).is_some());
                }
                prop_assert_eq!(format!("{dict:?} {dict:#?}"), format!("{map:?} {map:#?}"));
            }
            for (key, value) in &map {
                prop_assert!(dict.get(key).is_some_and(|other| py_eq(value, other)));
            }
            let copy: Dict = map.into_iter().collect();
            prop_assert_eq!(format!("{copy:?}"), format!("{dict:?}"));
        }
    }
}
