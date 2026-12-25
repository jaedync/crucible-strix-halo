//! Meta Muse-Glimmer-1.5 (muse_glimmer): constants, detection and the validated config.
use super::json::{not_a_model, read_json, require_int, text_config};
use crucible_chat::Value;
use std::path::Path;

pub const MUSE_GLIMMER_MODEL_TYPE: &str = "muse_glimmer";
pub const MUSE_GLIMMER_TEXT_MODEL_TYPE: &str = "muse_glimmer_text";
pub const MUSE_GLIMMER_ENGINE_NAME: &str = "crucible-muse-glimmer";
pub const MUSE_GLIMMER_MODEL_NAME: &str = "muse-glimmer-1.5-30b";
pub const MUSE_GLIMMER_HIDDEN_SIZE: i64 = 6656;
pub const MUSE_GLIMMER_INTERMEDIATE_SIZE: i64 = 19968;
pub const MUSE_GLIMMER_NUM_LAYERS: i64 = 52;
pub const MUSE_GLIMMER_Q_HEADS: i64 = 32;
pub const MUSE_GLIMMER_KV_HEADS: i64 = 2;
pub const MUSE_GLIMMER_HEAD_DIM: i64 = 128;
pub const MUSE_GLIMMER_VOCAB_SIZE: i64 = 202048;
pub const MUSE_GLIMMER_SLIDING_WINDOW: i64 = 2048;
pub const MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS: i64 = 1_048_576;

/// Validated Meta Muse-Glimmer-1.5-30B (`muse_glimmer`) config.json fields for CLI discovery and UMA fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseGlimmerConfig {
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: i64,
    pub total_full_layers: i64,
    pub total_sliding_layers: i64,
    pub q_heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub vocab_size: i64,
    pub sliding_window: i64,
    pub max_position_embeddings: i64,
}

impl MuseGlimmerConfig {
    pub fn model_15_30b() -> Self {
        MuseGlimmerConfig {
            hidden_size: MUSE_GLIMMER_HIDDEN_SIZE,
            intermediate_size: MUSE_GLIMMER_INTERMEDIATE_SIZE,
            num_hidden_layers: MUSE_GLIMMER_NUM_LAYERS,
            total_full_layers: 13,
            total_sliding_layers: 39,
            q_heads: MUSE_GLIMMER_Q_HEADS,
            kv_heads: MUSE_GLIMMER_KV_HEADS,
            head_dim: MUSE_GLIMMER_HEAD_DIM,
            vocab_size: MUSE_GLIMMER_VOCAB_SIZE,
            sliding_window: MUSE_GLIMMER_SLIDING_WINDOW,
            max_position_embeddings: MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS,
        }
    }
}

/// is_muse_glimmer: config.json names top-level or text_config model_type `"muse_glimmer"` / `"muse_glimmer_text"`.
pub fn is_muse_glimmer(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    if let Some(mt) = config.get("model_type").and_then(Value::as_str) {
        if mt == MUSE_GLIMMER_MODEL_TYPE || mt == MUSE_GLIMMER_TEXT_MODEL_TYPE {
            return true;
        }
    }
    config
        .get("text_config")
        .and_then(Value::as_dict)
        .and_then(|t| t.get("model_type"))
        .and_then(Value::as_str)
        .is_some_and(|mt| mt == MUSE_GLIMMER_MODEL_TYPE || mt == MUSE_GLIMMER_TEXT_MODEL_TYPE)
}

/// Parse and validate Muse-Glimmer-1.5 config.json fields for CLI startup and UMA memory fit.
pub fn muse_glimmer_config(checkpoint: &Path) -> Result<MuseGlimmerConfig, String> {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else {
        return Err(not_a_model(checkpoint, "a muse_glimmer"));
    };
    if !is_muse_glimmer(checkpoint) {
        return Err(not_a_model(checkpoint, "a muse_glimmer"));
    }
    let text = text_config(&config, "muse_glimmer")?;
    // The integer errors of this parser start with "inkling2", and the golden test pins them.
    let int = |key: &str, default: i64| require_int(text, "inkling2", key, default);
    let hidden_size = int("hidden_size", MUSE_GLIMMER_HIDDEN_SIZE)?;
    let intermediate_size = int("intermediate_size", MUSE_GLIMMER_INTERMEDIATE_SIZE)?;
    let num_layers = int("num_hidden_layers", MUSE_GLIMMER_NUM_LAYERS)?;
    let q_heads = int("num_attention_heads", MUSE_GLIMMER_Q_HEADS)?;
    let kv_heads = int("num_key_value_heads", MUSE_GLIMMER_KV_HEADS)?;
    let head_dim = int("head_dim", MUSE_GLIMMER_HEAD_DIM)?;
    let vocab_size = int("vocab_size", MUSE_GLIMMER_VOCAB_SIZE)?;
    let sliding_window = int("sliding_window", MUSE_GLIMMER_SLIDING_WINDOW)?;
    let max_pos = int("max_position_embeddings", MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS)?;
    if hidden_size <= 0
        || intermediate_size <= 0
        || !(1..=1024).contains(&num_layers)
        || q_heads <= 0
        || kv_heads <= 0
        || head_dim <= 0
        || vocab_size <= 0
    {
        return Err("muse_glimmer text_config dimensions must be positive".into());
    }
    if sliding_window <= 0 || max_pos <= 0 || max_pos > MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS {
        return Err(format!(
            "muse_glimmer requires sliding_window > 0 and max_position_embeddings in [1, 1048576], got {max_pos}"
        ));
    }
    let total_full = if let Some(Value::List(types)) = text.get("layer_types") {
        types.iter().filter(|v| v.as_str() == Some("full_attention")).count() as i64
    } else {
        num_layers / 4
    };
    let total_sliding = (num_layers - total_full).max(0);
    Ok(MuseGlimmerConfig {
        hidden_size,
        intermediate_size,
        num_hidden_layers: num_layers,
        total_full_layers: total_full,
        total_sliding_layers: total_sliding,
        q_heads,
        kv_heads,
        head_dim,
        vocab_size,
        sliding_window,
        max_position_embeddings: max_pos,
    })
}
