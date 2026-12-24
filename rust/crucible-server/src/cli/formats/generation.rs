//! The sampling defaults of generation_config.json and the vendor sampling profiles.
use super::json::{loads, read_text, PyError};
use crucible_chat::Value;
use std::path::Path;

/// GENERATION_SAMPLING
pub const GENERATION_SAMPLING: [&str; 7] = crate::api::OUTPUT_SAMPLING_FIELDS;
/// GENERATION_OTHER
pub const GENERATION_OTHER: [&str; 10] = [
    "bos_token_id", "eos_token_id", "pad_token_id", "do_sample", "transformers_version", "_from_model_config",
    "max_length", "max_new_tokens", "use_cache", "decoder_start_token_id",
];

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
        let Some(value) = config.get(name).filter(|v| !v.is_null()) else { continue };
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
