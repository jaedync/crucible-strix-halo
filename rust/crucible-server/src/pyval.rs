//! Small helpers for Python-shaped values: dict building, the JSON forms that the server writes, type checks.
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};

/// A dict literal in insertion order: `dict! { "a" => Value::Int(1) }`.
#[macro_export]
macro_rules! dict {
    () => { $crate::Dict::new() };
    ($($k:expr => $v:expr),+ $(,)?) => {{
        let mut d = $crate::Dict::new();
        $( d.insert(String::from($k), $crate::pyval::IntoValue::into_value($v)); )+
        d
    }};
}

/// Conversion into [Value] for the dict! macro.
pub trait IntoValue {
    fn into_value(self) -> Value;
}

impl IntoValue for Value {
    fn into_value(self) -> Value {
        self
    }
}
impl IntoValue for &str {
    fn into_value(self) -> Value {
        Value::Str(self.to_string())
    }
}
impl IntoValue for String {
    fn into_value(self) -> Value {
        Value::Str(self)
    }
}
impl IntoValue for &String {
    fn into_value(self) -> Value {
        Value::Str(self.clone())
    }
}
impl IntoValue for i64 {
    fn into_value(self) -> Value {
        Value::Int(self)
    }
}
impl IntoValue for usize {
    fn into_value(self) -> Value {
        (self as u64).into_value()
    }
}
impl IntoValue for i32 {
    fn into_value(self) -> Value {
        Value::Int(self as i64)
    }
}
impl IntoValue for u64 {
    fn into_value(self) -> Value {
        if self <= i64::MAX as u64 {
            Value::Int(self as i64)
        } else {
            Value::Big(self.to_string())
        }
    }
}
impl IntoValue for f64 {
    fn into_value(self) -> Value {
        Value::Float(self)
    }
}
impl IntoValue for bool {
    fn into_value(self) -> Value {
        Value::Bool(self)
    }
}
impl IntoValue for Dict {
    fn into_value(self) -> Value {
        Value::Dict(self)
    }
}
impl IntoValue for Vec<Value> {
    fn into_value(self) -> Value {
        Value::List(self)
    }
}
impl<T: IntoValue> IntoValue for Option<T> {
    fn into_value(self) -> Value {
        match self {
            Some(v) => v.into_value(),
            None => Value::Null,
        }
    }
}

pub fn ints(ids: &[i64]) -> Value {
    Value::List(ids.iter().map(|&i| Value::Int(i)).collect())
}

/// json.dumps(body, ensure_ascii=True, allow_nan=False): the bytes of every JSON reply and SSE chunk.
pub fn dumps_ascii(value: &Value) -> String {
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    // A NaN never reaches a reply: Python raises ValueError there (the handler's last resort answers 500).
    pyjson::dumps_with(value, &options).unwrap_or_else(|_| "null".into())
}

/// json.dumps(body, ensure_ascii=True, allow_nan=False) of a reply (send_json, sse, Sink.event): a NaN or an
/// infinity raises ValueError before any write, as in Python, and the handler's last resort answers.
pub fn dumps_reply(value: &Value) -> crate::error::Res<String> {
    let options = DumpOptions { allow_nan: false, ..DumpOptions::python(true) };
    pyjson::dumps_with(value, &options)
        .map_err(|_| crate::error::Fail::unexpected("ValueError", "json.dumps allow_nan"))
}

/// json.dumps(value) (ensure_ascii=True, allow_nan=True): the log lines.
pub fn dumps_log(value: &Value) -> String {
    pyjson::dumps_with(value, &DumpOptions::python(true)).expect("allow_nan: no error")
}

/// type(value) is int (bool is not an int here).
pub fn is_int(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Int(_)) | Some(Value::Big(_)))
}

pub fn as_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(i)) => Some(*i),
        _ => None,
    }
}

/// type(value) in (int, float) (no bool).
pub fn is_number(v: Option<&Value>) -> bool {
    matches!(v, Some(Value::Int(_)) | Some(Value::Big(_)) | Some(Value::Float(_)))
}

pub fn as_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Int(i)) => Some(*i as f64),
        Some(Value::Float(f)) => Some(*f),
        Some(Value::Big(b)) => b.parse().ok(),
        _ => None,
    }
}

/// The value of dict.get(key) as a str.
pub fn get_str<'a>(d: &'a Value, key: &str) -> Option<&'a str> {
    d.get(key).and_then(|v| v.as_str())
}

/// Python len() of a str: code points.
pub fn py_len(s: &str) -> usize {
    s.chars().count()
}

/// s[start:] by code points.
pub fn py_slice_from(s: &str, start: usize) -> &str {
    match s.char_indices().nth(start) {
        Some((i, _)) => &s[i..],
        None => "",
    }
}

/// Random bytes from the kernel (secrets, uuid4).
pub fn random_bytes<const N: usize>() -> [u8; N] {
    let mut out = [0u8; N];
    let mut filled = 0;
    while filled < N {
        // SAFETY: the buffer is valid for N - filled bytes.
        let got = unsafe { libc::getrandom(out[filled..].as_mut_ptr().cast(), N - filled, 0) };
        if got > 0 {
            filled += got as usize;
        } else if std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted {
            panic!("getrandom failed: {}", std::io::Error::last_os_error());
        }
    }
    out
}

/// uuid.uuid4().hex
pub fn uuid4_hex() -> String {
    let mut b = random_bytes::<16>();
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// secrets.randbits(64)
pub fn randbits64() -> u64 {
    u64::from_le_bytes(random_bytes::<8>())
}

/// time.time()
pub fn wall_time() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

#[cfg(test)]
thread_local! {
    // A scripted job advances the clock for both its handler and wire, never for another thread.
    pub(crate) static TEST_MONOTONIC: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

/// time.monotonic(): CLOCK_MONOTONIC in seconds, the clock of the Python server (and of its fakes).
pub fn monotonic() -> f64 {
    #[cfg(test)]
    if let Some(now) = TEST_MONOTONIC.get() {
        return now;
    }
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid out pointer.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

/// value == n in Python for a JSON value: an int, a float or a bool of that value.
pub fn int_eq(v: Option<&Value>, n: i64) -> bool {
    match v {
        Some(Value::Int(i)) => *i == n,
        Some(Value::Float(f)) => crucible_chat::value::int_eq_float(n, *f),
        Some(Value::Bool(b)) => (*b as i64) == n,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn ascii_reply_round_trips_nested_values(
            key in ".{0,12}",
            text in ".{0,16}",
            n in any::<usize>(),
            signed in any::<i64>(),
        ) {
            let object = Value::Dict(
                crate::dict! {&key => vec![text.into_value(), n.into_value(), signed.into_value(), None::<i64>.into_value()]},
            );
            let wire = dumps_reply(&object).unwrap();
            prop_assert!(wire.is_ascii());
            let decoded = pyjson::loads(&wire).unwrap();
            prop_assert_eq!(dumps_log(&decoded), wire);
            let values = decoded.get(&key).unwrap().as_list().unwrap();
            prop_assert_eq!(dumps_log(&values[1]), n.to_string());
            prop_assert_eq!(as_int(Some(&values[2])), Some(signed));
            prop_assert!(values[3].is_null());
        }

        #[test]
        fn exact_integer_float_comparison(n in any::<i64>()) {
            let rounded = n as f64;
            prop_assert_eq!(int_eq(Some(&Value::Float(rounded)), n), rounded as i128 == i128::from(n));
        }

        #[test]
        fn unicode_offsets_count_scalars(text in ".{0,40}", offset in 0usize..50) {
            let chars: Vec<_> = text.chars().collect();
            prop_assert_eq!(py_len(&text), chars.len());
            prop_assert_eq!(
                py_slice_from(&text, offset),
                chars[offset.min(chars.len())..].iter().collect::<String>()
            );
        }
    }

    #[test]
    fn float_equality_does_not_round_the_integer() {
        assert!(!int_eq(Some(&Value::Float(9007199254740992.0)), 9007199254740993));
    }

    #[test]
    fn usize_preserves_the_full_unsigned_range() {
        assert_eq!(dumps_reply(&usize::MAX.into_value()).unwrap(), usize::MAX.to_string());
    }
}
