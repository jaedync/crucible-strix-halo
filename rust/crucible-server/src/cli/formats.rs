//! The checkpoint reads of main() at start: server/hy4_format.py (is_k4mc, config_path, is_hy4, generation_defaults),
//! server/qwen4_format.py (is_qwen4 and the vendor sampling), and the start facts of server/vision.py (tower_fault, the
//! family pixel limits, the request limits). Pure file reads, so the native and the RPC start use the same code.
//!
//! The vision facts duplicate a few constants of server/vision.py: crate::vision (m2-vision) owns the full port, and
//! the merge replaces this module's vision part with it.
use crucible_chat::pyjson;
use crucible_chat::Value;
use std::path::{Path, PathBuf};

// ---- hy4_format ----
pub const HY4_MODEL_TYPE: &str = "hy_v4_flash";
pub const HY4_ENGINE_NAME: &str = "crucible-hy4";
pub const HY4_MODEL_NAME: &str = "hy4-flash";
pub const K4MC_FORMAT: &str = "hy4-exl3-mc";
pub const K4MC_VIEWS: [&str; 2] = ["k8-compact", "k6-compact"];
/// GENERATION_SAMPLING
pub const GENERATION_SAMPLING: [&str; 4] = ["temperature", "top_k", "top_p", "min_p"];
/// GENERATION_OTHER
pub const GENERATION_OTHER: [&str; 6] =
    ["bos_token_id", "eos_token_id", "pad_token_id", "do_sample", "transformers_version", "_from_model_config"];

// ---- qwen4_format ----
pub const QWEN4_ENGINE_NAME: &str = "crucible-qwen4";
pub const QWEN4_MODEL_NAME: &str = "qwen4-35b-a3b";
pub const QWEN4_MODEL_TYPES: [&str; 2] = ["qwen4_moe", "qwen4_moe_text"];
pub const QWEN4_HIDDEN_SIZE: i64 = 2048;
pub const QWEN4_MAX_POSITION_EMBEDDINGS: i64 = 1048576;

/// A number of a sampling dict, with its Python type (int or float).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Num {
    Int(i64),
    Float(f64),
}

impl Num {
    pub fn f64(self) -> f64 {
        match self {
            Num::Int(i) => i as f64,
            Num::Float(f) => f,
        }
    }
}

/// VENDOR_THINKING
pub const VENDOR_THINKING: [(&str, Num); 5] = [
    ("temperature", Num::Float(1.0)),
    ("top_p", Num::Float(0.95)),
    ("top_k", Num::Int(20)),
    ("min_p", Num::Float(0.0)),
    ("presence_penalty", Num::Float(0.0)),
];
/// VENDOR_NON_THINKING
pub const VENDOR_NON_THINKING: [(&str, Num); 5] = [
    ("temperature", Num::Float(0.7)),
    ("top_p", Num::Float(0.8)),
    ("top_k", Num::Int(20)),
    ("min_p", Num::Float(0.0)),
    ("presence_penalty", Num::Float(1.5)),
];

/// A Python exception of a checkpoint read: (class name, text).
#[derive(Clone, Debug, PartialEq)]
pub struct PyError {
    pub kind: &'static str,
    pub text: String,
}

impl PyError {
    fn value(text: impl Into<String>) -> PyError {
        PyError { kind: "ValueError", text: text.into() }
    }
    pub fn is_value_error(&self) -> bool {
        matches!(self.kind, "ValueError" | "JSONDecodeError" | "UnicodeDecodeError")
    }
}

/// Path.read_text(encoding="utf-8")
fn read_text(path: &Path) -> Result<String, PyError> {
    let bytes = std::fs::read(path).map_err(|e| PyError {
        kind: super::sd_notify::os_error_name(e.raw_os_error()),
        text: format!(
            "[Errno {}] {}: {}",
            e.raw_os_error().unwrap_or(0),
            super::api_key::strerror(e.raw_os_error().unwrap_or(0)),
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
fn loads(text: &str) -> Result<Value, PyError> {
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
fn read_json(path: &Path) -> Result<Value, PyError> {
    loads(&read_text(path)?)
}

/// is_k4mc: crucible_pack.json names the K4-MC pack form hy4-exl3-mc.
pub fn is_k4mc(checkpoint: &Path) -> bool {
    match read_json(&checkpoint.join("crucible_pack.json")) {
        Ok(Value::Dict(d)) => d.get("format").and_then(Value::as_str) == Some(K4MC_FORMAT),
        _ => false,
    }
}

/// config_path: config.json, or for a K4-MC pack the config.kN.json of the view.
pub fn config_path(checkpoint: &Path, view: Option<&str>) -> PathBuf {
    if !is_k4mc(checkpoint) {
        return checkpoint.join("config.json");
    }
    checkpoint.join(if view == Some("k6-compact") { "config.k6.json" } else { "config.k8.json" })
}

/// is_hy4: the checkpoint's config names model_type hy_v4_flash.
pub fn is_hy4(checkpoint: &Path) -> bool {
    match read_json(&config_path(checkpoint, None)) {
        Ok(Value::Dict(d)) => d.get("model_type").and_then(Value::as_str) == Some(HY4_MODEL_TYPE),
        _ => false,
    }
}

/// is_qwen4: config.json identifies Qwen4-35B-A3B (qwen4_moe / qwen4_moe_text, hidden_size 2048).
pub fn is_qwen4(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    if !config.get("model_type").and_then(Value::as_str).is_some_and(|t| QWEN4_MODEL_TYPES.contains(&t)) {
        return false;
    }
    let hidden = match config.get("text_config") {
        Some(Value::Dict(t)) if t.contains_key("hidden_size") => t.get("hidden_size").cloned(),
        _ => config.get("hidden_size").cloned(),
    };
    match hidden {
        Some(Value::Int(i)) => i == QWEN4_HIDDEN_SIZE,
        Some(Value::Float(f)) => f == QWEN4_HIDDEN_SIZE as f64,
        _ => false,
    }
}

/// generation_defaults: the server sampling defaults of generation_config.json. No file gives []. A bad file gives
/// the ValueError; another read failure gives its OSError.
pub fn generation_defaults(checkpoint: &Path) -> Result<Vec<(String, Num)>, PyError> {
    let path = checkpoint.join("generation_config.json");
    let text = match read_text(&path) {
        Err(e) if e.kind == "FileNotFoundError" => return Ok(vec![]),
        other => other?,
    };
    let config = loads(&text)?;
    let Value::Dict(config) = config else {
        return Err(PyError::value("generation_config.json must hold one JSON object"));
    };
    let mut unknown: Vec<&String> = config
        .keys()
        .filter(|k| !GENERATION_SAMPLING.contains(&k.as_str()) && !GENERATION_OTHER.contains(&k.as_str()))
        .collect();
    unknown.sort();
    if let Some(first) = unknown.first() {
        return Err(PyError::value(format!(
            "generation_config.json field {first} has no server default; set it with a serve flag or remove it"
        )));
    }
    if config.get("do_sample").is_some_and(|v| !matches!(v, Value::Bool(_))) {
        return Err(PyError::value("generation_config.json do_sample must be true or false"));
    }
    if matches!(config.get("do_sample"), Some(Value::Bool(false))) {
        return Ok(vec![("temperature".into(), Num::Int(0))]);
    }
    let mut defaults = vec![];
    for name in GENERATION_SAMPLING {
        let Some(value) = config.get(name) else { continue };
        let mut value = match value {
            Value::Int(i) => Num::Int(*i),
            Value::Float(f) => Num::Float(*f),
            _ => return Err(PyError::value(format!("generation_config.json {name} must be a number"))),
        };
        if name == "top_k" {
            let whole = match value {
                Num::Int(i) => i,
                Num::Float(f) if f.is_nan() => return Err(PyError::value("cannot convert float NaN to integer")),
                Num::Float(f) if f.is_infinite() => {
                    return Err(PyError {
                        kind: "OverflowError",
                        text: "cannot convert float infinity to integer".into(),
                    })
                }
                Num::Float(f) => {
                    if f != f.trunc() {
                        return Err(PyError::value("generation_config.json top_k must be an integer"));
                    }
                    f as i64
                }
            };
            value = Num::Int(whole.max(0));
        }
        defaults.push((name.to_string(), value));
    }
    Ok(defaults)
}

// ---- vision (the start facts) ----
pub const VISION_MAX_IMAGES: i64 = 256;
pub const VISION_MAX_IMAGE_BYTES: i64 = 16 << 20;
pub const VISION_BODY_MIB: i64 = 256;
pub const VISION_BODY_MIB_MAX: i64 = 1024;
pub const QWEN_MAX_PIXELS: i64 = 2560 * 1440;
pub const HY4_MAX_PIXELS: i64 = 2048 * 2048;
pub const HY4_TOWER_MISSING: &str = "the engine does not run the Hy4-flash vision tower yet";
pub const TOWER_MISSING: &str = "this checkpoint stores the vision tower as plain BF16 tensors (for example \
model.visual.blocks.0.attn.qkv.weight), and the engine runs the EXL3 tower. Put the file vision_k6.safetensors in the \
model folder: hf download turboderp/Qwen3.8-Flash-Next-exl3 vision_k6.safetensors --revision 4.05bpw_h6_ng6 \
--local-dir <model folder>. The images are exact only when the weights of the HF tower are the stock weights; the \
engine does not compare them";

/// vision.tower_fault: TOWER_MISSING when --vision cannot run on this folder, else None.
pub fn tower_fault(checkpoint: &Path) -> Option<&'static str> {
    if is_hy4(checkpoint) {
        return Some(HY4_TOWER_MISSING);
    }
    if checkpoint.join("vision_k6.safetensors").exists() {
        return None;
    }
    let Ok(Value::Dict(index)) = read_json(&checkpoint.join("model.safetensors.index.json")) else { return None };
    let has = |name: &str| match index.get("weight_map") {
        Some(Value::Dict(m)) => m.contains_key(name),
        Some(Value::List(l)) => l.iter().any(|v| v.as_str() == Some(name)),
        Some(Value::Str(s)) => s.contains(name),
        _ => false,
    };
    if !matches!(index.get("weight_map"), Some(Value::Dict(_) | Value::List(_) | Value::Str(_))) {
        return None;
    }
    (has("model.visual.blocks.0.attn.qkv.weight") && !has("model.visual.blocks.0.attn.q_proj.trellis"))
        .then_some(TOWER_MISSING)
}

/// http.context_body_mib: the smallest whole MiB that holds 16 bytes for each context token (at least 1).
pub fn context_body_mib(context: i64) -> i64 {
    let bytes = context.saturating_mul(16);
    1.max(-((-bytes).div_euclid(1 << 20)))
}

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_hy4_start.py (GenerationDefaultsTest, K4McStartTest's reads).
    use super::*;

    fn folder(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crs-fmt-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    const VENDOR: &str = r#"{"bos_token_id": 120000, "do_sample": true, "eos_token_id": 120025, "pad_token_id": 120002, "temperature": 0.9, "top_k": -1, "top_p": 1, "transformers_version": "5.23.0"}"#;

    fn checkpoint(d: &Path, generation: Option<&str>, model_type: &str) {
        std::fs::write(d.join("config.json"), format!(r#"{{"model_type": "{model_type}", "vocab_size": 120832}}"#))
            .unwrap();
        match generation {
            Some(g) => std::fs::write(d.join("generation_config.json"), g).unwrap(),
            None => {
                let _ = std::fs::remove_file(d.join("generation_config.json"));
            }
        }
    }

    #[test]
    fn the_vendor_file_gives_temperature_and_top_p() {
        let d = folder("vendor");
        checkpoint(&d, Some(VENDOR), HY4_MODEL_TYPE);
        assert_eq!(
            generation_defaults(&d).unwrap(),
            [("temperature".into(), Num::Float(0.9)), ("top_k".into(), Num::Int(0)), ("top_p".into(), Num::Int(1))]
        );
        assert!(is_hy4(&d));
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn greedy_and_other_fields() {
        let d = folder("greedy");
        checkpoint(&d, Some(r#"{"do_sample": false, "temperature": 0.7}"#), HY4_MODEL_TYPE);
        assert_eq!(generation_defaults(&d).unwrap(), [("temperature".into(), Num::Int(0))]);
        checkpoint(&d, Some(r#"{"top_k": 20, "min_p": 0.05}"#), HY4_MODEL_TYPE);
        assert_eq!(
            generation_defaults(&d).unwrap(),
            [("top_k".into(), Num::Int(20)), ("min_p".into(), Num::Float(0.05))]
        );
        checkpoint(&d, Some(r#"{"eos_token_id": [120025]}"#), HY4_MODEL_TYPE);
        assert_eq!(generation_defaults(&d).unwrap(), []);
        checkpoint(&d, None, HY4_MODEL_TYPE);
        assert_eq!(generation_defaults(&d).unwrap(), []);
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn a_bad_file_stops_the_start() {
        let d = folder("bad");
        for bad in ["{", "[]", r#"{"temperature": "hot"}"#, r#"{"top_p": true}"#, r#"{"repetition_penalty": 1.1}"#] {
            checkpoint(&d, Some(bad), HY4_MODEL_TYPE);
            assert!(generation_defaults(&d).unwrap_err().is_value_error(), "{bad}");
        }
        checkpoint(&d, Some("{"), HY4_MODEL_TYPE);
        assert_eq!(
            generation_defaults(&d).unwrap_err().text,
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
        );
        std::fs::remove_dir_all(d).unwrap();
    }

    #[test]
    fn the_pack_is_hy4_through_the_config_of_its_view() {
        let d = folder("k4mc");
        std::fs::write(d.join("crucible_pack.json"), r#"{"format": "hy4-exl3-mc", "codebook": "mul1"}"#).unwrap();
        for view in ["k8", "k6"] {
            std::fs::write(d.join(format!("config.{view}.json")), format!(r#"{{"model_type": "{HY4_MODEL_TYPE}"}}"#))
                .unwrap();
        }
        assert!(is_hy4(&d));
        assert!(is_k4mc(&d));
        assert_eq!(config_path(&d, None).file_name().unwrap(), "config.k8.json");
        assert_eq!(config_path(&d, Some("k6-compact")).file_name().unwrap(), "config.k6.json");
        let plain = folder("plain");
        checkpoint(&plain, None, HY4_MODEL_TYPE);
        assert!(!is_k4mc(&plain));
        std::fs::remove_dir_all(d).unwrap();
        std::fs::remove_dir_all(plain).unwrap();
    }

    #[test]
    fn qwen4_detection_and_body_size() {
        let d = folder("qwen4");
        std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#).unwrap();
        assert!(is_qwen4(&d));
        std::fs::write(
            d.join("config.json"),
            r#"{"model_type": "qwen4_moe", "text_config": {"hidden_size": 2560}, "hidden_size": 2048}"#,
        )
        .unwrap();
        assert!(!is_qwen4(&d));
        std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_exp", "hidden_size": 2048}"#).unwrap();
        assert!(!is_qwen4(&d));
        std::fs::remove_dir_all(d).unwrap();
        assert_eq!(
            (context_body_mib(262144), context_body_mib(32768), context_body_mib(524288), context_body_mib(1)),
            (4, 1, 8, 1)
        );
    }
}
