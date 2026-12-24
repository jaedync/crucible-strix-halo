//! Flash-Next and Qwen4 constants and detection.
use super::json::read_json;
use crucible_chat::Value;
use std::path::Path;

pub const FLASHNEXT_MODEL_NAME: &str = "qwen3.8-flash-next";
pub const FLASHNEXT_MODEL_TYPES: [&str; 2] = ["qwen4_exp", "qwen4_exp_text"];
pub const QWEN4_ENGINE_NAME: &str = "crucible-qwen4";
pub const QWEN4_MODEL_NAME: &str = "qwen4-35b-a3b";
pub const QWEN4_DENSE_MODEL_NAME: &str = "qwen4-27b";
pub const QWEN4_MOE_MODEL_TYPES: [&str; 2] = ["qwen4_moe", "qwen4_moe_text"];
pub const QWEN4_DENSE_MODEL_TYPES: [&str; 2] = ["qwen4", "qwen4_text"];
pub const QWEN4_MODEL_TYPES: [&str; 4] = ["qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"];
pub const QWEN4_HIDDEN_SIZE: i64 = 2048;
pub const QWEN4_DENSE_INTERMEDIATE_SIZE: i64 = 12288;
pub const QWEN4_MAX_POSITION_EMBEDDINGS: i64 = 1048576;

/// is_flashnext: config.json identifies Qwen3.8-Flash-Next (model_type qwen4_exp / qwen4_exp_text).
pub fn is_flashnext(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    config.get("model_type").and_then(Value::as_str).is_some_and(|t| FLASHNEXT_MODEL_TYPES.contains(&t))
}

/// is_qwen4_moe: config.json identifies Qwen4-35B-A3B (qwen4_moe / qwen4_moe_text, hidden_size 2048).
pub fn is_qwen4_moe(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    if !config.get("model_type").and_then(Value::as_str).is_some_and(|t| QWEN4_MOE_MODEL_TYPES.contains(&t)) {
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

/// is_qwen4_dense: config.json identifies Qwen4 dense (model_type qwen4 / qwen4_text).
pub fn is_qwen4_dense(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    config.get("model_type").and_then(Value::as_str).is_some_and(|t| QWEN4_DENSE_MODEL_TYPES.contains(&t))
}

/// is_qwen4: config.json identifies a Qwen4 MoE (35B-A3B) or Qwen4 dense (27B) model.
pub fn is_qwen4(checkpoint: &Path) -> bool {
    is_qwen4_moe(checkpoint) || is_qwen4_dense(checkpoint)
}
