//! The tool-call side of the server: schema checks (tool_schema.py, schema_limits.py, json_values.py), the call
//! frame (tool_frame.py, tool_invoke.py), the output parser and its stream (tool_output.py, tool_stream.py) and the
//! Qwen4 variants and detector (qwen4_format.py), and the Hy4-flash output side (hy4_format.py, hy4_frame.py,
//! hy4_stream.py).
pub(crate) mod call_object;
pub(crate) mod fences;
pub mod frame;
pub mod hy4;
pub mod hy4_frame;
pub mod output;
pub mod qwen4;
pub mod schema;
pub mod stream;

pub use call_object::CallForms;

use crate::value::Value;
use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::LazyLock;

/// A failure of the tool code, by the Python exception that the original raises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolError {
    /// ApiError with status 502 (tool_output.malformed): a fixed reason code and server text.
    Malformed { code: &'static str, message: String },
    /// ApiError with status 400 (json_values.json_value).
    Api(String),
    /// ValueError (a schema limit or an unsupported schema).
    Value(String),
    /// TypeError (a schema value of the wrong type).
    Type(String),
    /// tool_stream.Stopped.
    Stopped,
    /// AttributeError or KeyError: the original catches neither, so the request fails. Request validation
    /// (api.py check_schema) keeps the schemas that cause them out.
    Escape(String),
}

impl std::fmt::Display for ToolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ToolError::Malformed { code, message } => write!(f, "Malformed model tool call: {message} ({code})"),
            ToolError::Api(m) => write!(f, "ApiError: {m}"),
            ToolError::Value(m) => write!(f, "ValueError: {m}"),
            ToolError::Type(m) => write!(f, "TypeError: {m}"),
            ToolError::Stopped => f.write_str("Stopped"),
            ToolError::Escape(m) => write!(f, "uncaught: {m}"),
        }
    }
}

impl std::error::Error for ToolError {}

pub type ToolResult<T> = Result<T, ToolError>;

pub fn malformed(message: &str, code: &'static str) -> ToolError {
    ToolError::Malformed { code, message: message.to_string() }
}

/// Python's {} and True as default values: one fixed object each, as the schema caches key on identity.
pub static EMPTY_DICT: LazyLock<Value> = LazyLock::new(|| Value::Dict(Default::default()));
pub static TRUE: Value = Value::Bool(true);

/// Python iteration over a value: a list's items, a dict's keys, a str's characters; TypeError for others.
pub fn py_items(v: &Value) -> ToolResult<Cow<'_, [Value]>> {
    match v {
        Value::List(items) => Ok(Cow::Borrowed(items.as_slice())),
        Value::Dict(d) => Ok(Cow::Owned(d.keys().map(|k| Value::Str(k.clone())).collect())),
        Value::Str(s) => Ok(Cow::Owned(s.chars().map(|c| Value::Str(c.to_string())).collect())),
        other => Err(ToolError::Type(format!("'{}' object is not iterable", other.type_name()))),
    }
}

/// dict.get(key, default) of a value that must be a dict (AttributeError for others, as in the original).
pub fn dict_get<'a>(v: &'a Value, key: &str, default: &'a Value) -> ToolResult<&'a Value> {
    match v {
        Value::Dict(d) => Ok(d.get(key).unwrap_or(default)),
        other => Err(ToolError::Escape(format!("'{}' object has no attribute 'get'", other.type_name()))),
    }
}

/// "call_" and 32 hex digits, as "call_" + uuid.uuid4().hex. The ids only need to be unique in a process.
pub fn new_call_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    static SEED: LazyLock<std::collections::hash_map::RandomState> = LazyLock::new(Default::default);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut words = [0u64; 2];
    for (i, word) in words.iter_mut().enumerate() {
        let mut h = SEED.build_hasher();
        h.write_u64(n);
        h.write_usize(i);
        *word = h.finish();
    }
    format!("call_{:016x}{:016x}", words[0], words[1])
}

/// Length in bytes of the longest suffix of text that can still grow into one of the tags (ASCII tags): Python's
/// held, with the cap max(len(tag)) - 1. A suffix that matches is ASCII, so bytes and characters agree.
pub fn held_suffix(text: &str, tags: &[&str]) -> usize {
    let cap = tags.iter().map(|t| t.len()).max().unwrap_or(1) - 1;
    for length in (1..=cap.min(text.len())).rev() {
        let start = text.len() - length;
        if !text.is_char_boundary(start) {
            continue;
        }
        let suffix = &text[start..];
        if tags.iter().any(|tag| tag.starts_with(suffix)) {
            return length;
        }
    }
    0
}

/// The text of Python's "\s" and str.isspace(): Unicode White_Space and U+001C..U+001F.
pub const PY_SPACE: &str = r"[\s\x1c-\x1f]";
