//! The Python semantics that server/metrics.py relies on: number arithmetic on JSON-like values (int, float, bool),
//! the builtin sum() of CPython 3.14, round(value, 4) (metrics._round) and the type checks of the module.
//!
//! metrics.py catches the TypeError and ValueError of its counters in some functions and lets them out in others.
//! [PyErr] stands for such an exception, so each port maps it as its Python original does.
use crucible_chat::value::{py_cmp_num, py_eq};
use crucible_chat::{Dict, Value};
use std::cmp::Ordering;

/// A TypeError or ValueError of a Python expression (or an int outside i64, which Python would still hold).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PyErr;

pub type Py<T> = Result<T, PyErr>;

/// The numbers of Python arithmetic: bool is an int, Big (outside i64) is not supported.
enum Num {
    I(i64),
    F(f64),
}

fn num(v: &Value) -> Py<Num> {
    match v {
        Value::Bool(b) => Ok(Num::I(i64::from(*b))),
        Value::Int(i) => Ok(Num::I(*i)),
        Value::Float(f) => Ok(Num::F(*f)),
        _ => Err(PyErr),
    }
}

fn arith(a: &Value, b: &Value, int: fn(i64, i64) -> Option<i64>, float: fn(f64, f64) -> f64) -> Py<Value> {
    Ok(match (num(a)?, num(b)?) {
        (Num::I(x), Num::I(y)) => Value::Int(int(x, y).ok_or(PyErr)?),
        (Num::I(x), Num::F(y)) => Value::Float(float(x as f64, y)),
        (Num::F(x), Num::I(y)) => Value::Float(float(x, y as f64)),
        (Num::F(x), Num::F(y)) => Value::Float(float(x, y)),
    })
}

/// a + b
pub fn add(a: &Value, b: &Value) -> Py<Value> {
    arith(a, b, i64::checked_add, |x, y| x + y)
}

/// a - b
pub fn sub(a: &Value, b: &Value) -> Py<Value> {
    arith(a, b, i64::checked_sub, |x, y| x - y)
}

/// a * b
pub fn mul(a: &Value, b: &Value) -> Py<Value> {
    arith(a, b, i64::checked_mul, |x, y| x * y)
}

/// a / b (true division; ZeroDivisionError is a [PyErr] too).
pub fn div(a: &Value, b: &Value) -> Py<Value> {
    let (x, y) = (as_float(a)?, as_float(b)?);
    if y == 0.0 {
        return Err(PyErr);
    }
    Ok(Value::Float(x / y))
}

/// float(value) of a number.
pub fn as_float(v: &Value) -> Py<f64> {
    match num(v)? {
        Num::I(i) => Ok(i as f64),
        Num::F(f) => Ok(f),
    }
}

/// Python a < b, a >= b ... of two numbers: the ordering, or a [PyErr] for a value that is not a number. A NaN
/// compares false with everything ([None]).
pub fn cmp(a: &Value, b: &Value) -> Py<Option<Ordering>> {
    num(a)?;
    num(b)?;
    Ok(py_cmp_num(a, b))
}

/// a < b
pub fn lt(a: &Value, b: &Value) -> Py<bool> {
    Ok(cmp(a, b)? == Some(Ordering::Less))
}

/// a >= b
pub fn ge(a: &Value, b: &Value) -> Py<bool> {
    Ok(matches!(cmp(a, b)?, Some(Ordering::Greater | Ordering::Equal)))
}

/// a == b
pub fn eq(a: &Value, b: &Value) -> bool {
    py_eq(a, b)
}

/// max(a, b): b only when b > a (Python keeps the first of equal values).
pub fn max2(a: Value, b: Value) -> Py<Value> {
    Ok(if cmp(&b, &a)? == Some(Ordering::Greater) { b } else { a })
}

/// min(a, b): b only when b < a.
pub fn min2(a: Value, b: Value) -> Py<Value> {
    Ok(if cmp(&b, &a)? == Some(Ordering::Less) { b } else { a })
}

/// The builtin sum(items) of CPython 3.14 (start 0): exact i64 sums while every item is an int, then a float sum with
/// Neumaier compensation (bltinmodule.c builtin_sum_impl). An int after the first float is compensated as its double.
pub fn sum<'a, I: IntoIterator<Item = &'a Value>>(items: I) -> Py<Value> {
    let mut items = items.into_iter();
    let mut total: i64 = 0;
    let mut f = loop {
        match items.next() {
            None => return Ok(Value::Int(total)),
            Some(item) => match num(item)? {
                Num::I(b) => total = total.checked_add(b).ok_or(PyErr)?,
                Num::F(x) => break total as f64 + x,
            },
        }
    };
    let mut c = 0.0f64;
    for item in items {
        let x = match num(item)? {
            Num::I(i) => i as f64,
            Num::F(x) => x,
        };
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    Ok(Value::Float(f))
}

/// _span(end, start): None when either is None, else end - start.
pub fn span(end: Option<&Value>, start: Option<&Value>) -> Py<Value> {
    match (end, start) {
        (None | Some(Value::Null), _) | (_, None | Some(Value::Null)) => Ok(Value::Null),
        (Some(e), Some(s)) => sub(e, s),
    }
}

/// round(x, 4): the float nearest to x rounded half-even to 4 decimal places on its exact binary value (Python's
/// correctly rounded float_round). Rust's fixed-precision formatting is exact with the same tie rule.
pub fn round_float(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().unwrap_or(x)
}

/// _round(value): round(value, 4) for a float, any other value unchanged.
pub fn round4(v: &Value) -> Value {
    match v {
        Value::Float(f) => Value::Float(round_float(*f, 4)),
        other => other.clone(),
    }
}

/// type(value) is int (no bool).
pub fn is_int(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Int(_) | Value::Big(_)))
}

/// type(value) is int and value >= 0.
pub fn is_count(v: Option<&Value>) -> bool {
    match v {
        Some(Value::Int(i)) => *i >= 0,
        Some(Value::Big(b)) => !b.starts_with('-'),
        _ => false,
    }
}

/// type(value) is float.
pub fn is_float(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Float(_)))
}

/// type(value) in (int, float) (no bool).
pub fn is_number(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Int(_) | Value::Big(_) | Value::Float(_)))
}

/// d.get(key) as a value (None for a missing key).
pub fn get(d: &Dict, key: &str) -> Value {
    d.get(key).cloned().unwrap_or(Value::Null)
}

/// d[key]: a KeyError for a missing key.
pub fn item<'a>(d: &'a Dict, key: &str) -> Py<&'a Value> {
    d.get(key).ok_or(PyErr)
}

/// d.get(key) is True
pub fn is_true(d: &Dict, key: &str) -> bool {
    matches!(d.get(key), Some(Value::Bool(true)))
}

/// bool(d.get(key))
pub fn truthy(d: &Dict, key: &str) -> bool {
    d.get(key).is_some_and(Value::truthy)
}

/// value in words, for a frozenset of str: an unhashable value (list or dict) raises TypeError.
pub fn in_words(value: Option<&Value>, words: &[&str]) -> Py<bool> {
    match value {
        Some(Value::List(_) | Value::Dict(_)) => Err(PyErr),
        Some(Value::Str(s)) => Ok(words.contains(&s.as_str())),
        _ => Ok(false),
    }
}

/// list(value) of an iterable: a list copies, a str gives its characters, a dict its keys.
pub fn list_of(v: &Value) -> Py<Vec<Value>> {
    match v {
        Value::List(items) => Ok(items.clone()),
        Value::Str(s) => Ok(s.chars().map(|c| Value::Str(c.to_string())).collect()),
        Value::Dict(d) => Ok(d.keys().map(|k| Value::Str(k.clone())).collect()),
        _ => Err(PyErr),
    }
}

/// re.fullmatch("[<class>]{min,max}", text) for a class of ASCII bytes.
pub fn fullmatch_class(text: &str, min: usize, max: usize, class: impl Fn(u8) -> bool) -> bool {
    (min..=max).contains(&text.len()) && text.bytes().all(class)
}

/// A lowercase hex digit ([0-9a-f]).
pub fn is_hex(b: u8) -> bool {
    b.is_ascii_digit() || (b'a'..=b'f').contains(&b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn arithmetic_matches_wide_reference(a in any::<i64>(), b in any::<i64>()) {
            let (x, y) = (Value::Int(a), Value::Int(b));
            let (a, b) = (i128::from(a), i128::from(b));
            for (result, expected) in
                [(add(&x, &y), a + b), (sub(&x, &y), a - b), (mul(&x, &y), a * b), (sum([&x, &y]), a + b)]
            {
                let got = result.map(|n| match n {
                    Value::Int(i) => i,
                    _ => panic!("expected integer"),
                });
                prop_assert_eq!(got, i64::try_from(expected).map_err(|_| PyErr));
            }
        }

        #[test]
        fn division_rejects_signed_zero_and_false(n in any::<i64>(), divisor in -10i64..11) {
            let x = Value::Int(n);
            for zero in [Value::Float(-0.0), Value::Float(0.0), Value::Bool(false), Value::Int(0)] {
                prop_assert!(div(&x, &zero).is_err());
            }
            let quotient = div(&x, &Value::Int(divisor));
            prop_assert_eq!(quotient.is_ok(), divisor != 0);
            if let Ok(y) = quotient {
                prop_assert_eq!(as_float(&y).unwrap(), n as f64 / divisor as f64);
            }
        }

        #[test]
        fn compensated_sum_preserves_small_residual(n in -10000i64..10000, exp in 56i32..100) {
            let huge = 2.0_f64.powi(exp);
            let values = [Value::Float(huge), Value::Int(n), Value::Float(-huge)];
            prop_assert_eq!(as_float(&sum(&values).unwrap()).unwrap(), n as f64);
        }
    }

    include!("metrics_py_vectors.rs");

    #[test]
    fn round4_matches_python_round() {
        for &(x, want) in ROUND_VECTORS {
            let got = round_float(f64::from_bits(x), 4);
            assert_eq!(got.to_bits(), want, "round({}, 4)", f64::from_bits(x));
        }
    }

    #[test]
    fn round4_keeps_non_floats_and_special_values() {
        assert!(matches!(round4(&Value::Int(3)), Value::Int(3)));
        assert!(matches!(round4(&Value::Bool(true)), Value::Bool(true)));
        assert!(matches!(round4(&Value::Float(f64::INFINITY)), Value::Float(f) if f == f64::INFINITY));
        assert!(matches!(round4(&Value::Float(f64::NAN)), Value::Float(f) if f.is_nan()));
        assert!(matches!(round4(&Value::Float(-0.00001)), Value::Float(f) if f == 0.0 && f.is_sign_negative()));
    }

    #[test]
    fn sum_matches_cpython() {
        for (items, want) in sum_vectors() {
            let got = sum(items.iter()).expect("numbers");
            match (&got, &want) {
                (Value::Float(a), Value::Float(b)) => assert_eq!(a.to_bits(), b.to_bits(), "sum({items:?})"),
                (Value::Int(a), Value::Int(b)) => assert_eq!(a, b, "sum({items:?})"),
                _ => panic!("sum({items:?}) = {got:?}, want {want:?}"),
            }
        }
    }

    #[test]
    fn sum_of_ints_stays_int_and_a_str_is_a_type_error() {
        assert!(matches!(sum([Value::Int(2), Value::Bool(true)].iter()), Ok(Value::Int(3))));
        assert!(matches!(sum(std::iter::empty()), Ok(Value::Int(0))));
        assert_eq!(sum([Value::Int(1), Value::str("x")].iter()).err(), Some(PyErr));
    }

    #[test]
    fn span_is_none_for_a_missing_end() {
        assert!(span(None, Some(&Value::Float(1.0))).unwrap().is_null());
        assert!(span(Some(&Value::Null), Some(&Value::Float(1.0))).unwrap().is_null());
        assert!(matches!(span(Some(&Value::Float(3.5)), Some(&Value::Int(1))), Ok(Value::Float(f)) if f == 2.5));
        assert!(matches!(span(Some(&Value::Int(3)), Some(&Value::Int(1))), Ok(Value::Int(2))));
        assert_eq!(span(Some(&Value::str("a")), Some(&Value::Int(1))).err(), Some(PyErr));
    }

    #[test]
    fn max2_keeps_the_first_of_equal_values() {
        assert!(matches!(max2(Value::Float(0.0), Value::Int(0)), Ok(Value::Float(_))));
        assert!(matches!(max2(Value::Float(0.0), Value::Int(2)), Ok(Value::Int(2))));
        assert!(matches!(max2(Value::Float(0.0), Value::Float(f64::NAN)), Ok(Value::Float(f)) if f == 0.0));
    }

    #[test]
    fn in_words_refuses_an_unhashable_value() {
        assert_eq!(in_words(Some(&Value::List(vec![])), &["a"]), Err(PyErr));
        assert_eq!(in_words(Some(&Value::str("a")), &["a"]), Ok(true));
        assert_eq!(in_words(Some(&Value::Int(1)), &["a"]), Ok(false));
    }
}
