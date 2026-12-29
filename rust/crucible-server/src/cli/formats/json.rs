//! Checkpoint JSON reads with Python's error texts, and the field checks that the config parsers share.
use crucible_chat::{pyjson, Dict, Value};
use std::path::Path;

/// C++ kMaxDenseDim (INT32_MAX - 128 + 1).
pub(super) const MAX_DENSE_INT: i64 = 2_147_483_520;

/// A Python exception of a checkpoint read: (class name, text).
#[derive(Clone, Debug, PartialEq)]
pub struct PyError {
    pub kind: &'static str,
    pub text: String,
}

impl PyError {
    pub(super) fn value(text: impl Into<String>) -> PyError {
        PyError { kind: "ValueError", text: text.into() }
    }
    pub fn is_value_error(&self) -> bool {
        matches!(self.kind, "ValueError" | "JSONDecodeError" | "UnicodeDecodeError")
    }
}

/// Path.read_text(encoding="utf-8")
pub(super) fn read_text(path: &Path) -> Result<String, PyError> {
    let bytes = crate::cli::mtp_fetch::read_bounded_file(path, crate::cli::mtp_fetch::MAX_INDEX_BYTES).map_err(|e| PyError {
        kind: crate::cli::sd_notify::os_error_name(e.raw_os_error()),
        text: format!(
            "[Errno {}] {}: {}",
            e.raw_os_error().unwrap_or(0),
            crate::cli::api_key::strerror(e.raw_os_error().unwrap_or(0)),
            crucible_chat::qwen4::py_repr(&Value::str(path.to_string_lossy().as_ref()))
        ),
    })?;
    String::from_utf8(bytes.clone()).map_err(|e| {
        let at = e.utf8_error().valid_up_to();
        PyError {
            kind: "UnicodeDecodeError",
            text: format!("'utf-8' codec can't decode byte 0x{:02x} in position {at}: invalid start byte", bytes[at]),
        }
    })
}

/// json.loads(text), with the JSONDecodeError text "msg: line L column C (char P)".
pub(super) fn loads(text: &str) -> Result<Value, PyError> {
    pyjson::loads(text).map_err(|e| {
        let message = e.to_string();
        let full = match message.rsplit_once(": char ") {
            Some((msg, pos)) if pos.bytes().all(|b| b.is_ascii_digit()) && !pos.is_empty() => {
                let pos: usize = pos.parse().unwrap_or(0);
                let before: Vec<char> = text.chars().take(pos).collect();
                let line = before.iter().filter(|c| **c == '\n').count() + 1;
                let column = match before.iter().rposition(|c| *c == '\n') {
                    Some(nl) => pos - nl,
                    None => pos + 1,
                };
                format!("{msg}: line {line} column {column} (char {pos})")
            }
            _ => message,
        };
        PyError { kind: "JSONDecodeError", text: full }
    })
}

/// json.loads(path.read_text(encoding="utf-8")); any failure is an OSError or a ValueError in Python.
pub(super) fn read_json(path: &Path) -> Result<Value, PyError> {
    loads(&read_text(path)?)
}

pub(super) fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Int(_) | Value::Big(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "str",
        Value::List(_) => "list",
        Value::Dict(_) => "dict",
    }
}

/// config.json of a checkpoint with one of the top-level model types. kind: the model name of the error, with its
/// article.
pub(super) fn config_of_type(checkpoint: &Path, model_types: &[&str], kind: &str) -> Result<Dict, String> {
    match read_json(&checkpoint.join("config.json")) {
        Ok(Value::Dict(config))
            if config.get("model_type").and_then(Value::as_str).is_some_and(|t| model_types.contains(&t)) =>
        {
            Ok(config)
        }
        _ => Err(not_a_model(checkpoint, kind)),
    }
}

pub(super) fn not_a_model(checkpoint: &Path, kind: &str) -> String {
    format!("checkpoint {} is not {kind} model", checkpoint.display())
}

/// The text_config object, or the whole config when it has none.
pub(super) fn text_config<'a>(config: &'a Dict, label: &str) -> Result<&'a Dict, String> {
    match config.get("text_config") {
        None | Some(Value::Null) => Ok(config),
        Some(Value::Dict(text)) => Ok(text),
        Some(_) => Err(format!("{label} text_config must be an object or null")),
    }
}

/// Refuse a value of key that is not one of the names. A missing or null field passes.
pub(super) fn expect_name(cfg: &Dict, key: &str, names: &[&str], fault: &str) -> Result<(), String> {
    match cfg.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Str(name)) if names.contains(&name.as_str()) => Ok(()),
        Some(other) => Err(format!("{fault}: {other:?}")),
    }
}

/// An integer in 0..=[`MAX_DENSE_INT`], or the default for a missing field.
pub(super) fn require_int(cfg: &Dict, label: &str, key: &str, default: i64) -> Result<i64, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Int(i) if (0..=MAX_DENSE_INT).contains(i) => Ok(*i),
        Value::Int(i) => Err(format!("{label} field {key} out of range: {i}")),
        Value::Big(s) => Err(format!("{label} field {key} out of range: {s}")),
        other => Err(format!("{label} field {key} must be an integer, got {}", value_type_name(other))),
    }
}

/// eos_token_id of the text config, else of the whole config: one ID or a list of IDs below vocab_size.
pub(super) fn eos_token_ids(
    config: &Dict,
    text: &Dict,
    label: &str,
    vocab_size: i64,
    default: &[i64],
) -> Result<Vec<i64>, String> {
    match text.get("eos_token_id").or_else(|| config.get("eos_token_id")) {
        None | Some(Value::Null) => Ok(default.to_vec()),
        Some(Value::Int(i)) if *i >= 0 && *i < vocab_size => Ok(vec![*i]),
        Some(Value::List(arr)) if !arr.is_empty() => arr
            .iter()
            .map(|v| match v {
                Value::Int(id) if *id >= 0 && *id < vocab_size => Ok(*id),
                Value::Int(id) => Err(format!("{label} eos_token_id {id} out of vocab range")),
                _ => Err(format!("{label} eos_token_id list must contain integers")),
            })
            .collect(),
        Some(other) => Err(format!("{label} invalid eos_token_id: {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use std::fs::{self, File, OpenOptions};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn vtf09_read_text_rejects_fifo_and_oversized_file() {
        let dir = std::env::temp_dir().join(format!("crucible-vtf09-fmtjson-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. FIFO must fail immediately without blocking.
        let fifo = dir.join("config.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let fifo_clone = fifo.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(read_text(&fifo_clone));
        });
        let fifo_res = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("formats::json::read_text blocked on FIFO");
            }
        };
        let err = fifo_res.expect_err("FIFO must fail");
        assert_eq!(err.kind, "OSError");
        fs::remove_file(&fifo).unwrap();

        // 2. 9 MiB JSON succeeds (<= 64 MiB cap); > MAX_INDEX_BYTES fails with EFBIG (OSError).
        let nine = dir.join("nine.json");
        let mut nine_bytes = Vec::with_capacity(9 << 20);
        nine_bytes.extend_from_slice(br#"{"ok":true}"#);
        nine_bytes.resize(9 << 20, b' ');
        fs::write(&nine, &nine_bytes).unwrap();
        assert_eq!(read_text(&nine).expect("9 MiB file must succeed").len(), 9 << 20);

        let big = dir.join("big.json");
        let f = File::create(&big).unwrap();
        f.set_len(crate::cli::mtp_fetch::MAX_INDEX_BYTES + 1).unwrap();
        drop(f);
        let err = read_text(&big).expect_err("oversized file must fail");
        assert_eq!(err.kind, "OSError");
        assert!(err.text.contains(&format!("[Errno {}]", libc::EFBIG)), "err={err:?}");

        let _ = fs::remove_dir_all(&dir);
    }
}
