//! Hy4-flash (hy_v4_flash) and its K4-MC packs: constants, detection and the config of a pack view.
use super::json::read_json;
use crucible_chat::Value;
use std::path::{Path, PathBuf};

pub const HY4_MODEL_TYPE: &str = "hy_v4_flash";
pub const HY4_ENGINE_NAME: &str = "crucible-hy4";
pub const HY4_MODEL_NAME: &str = "hy4-flash";
pub const K4MC_FORMAT: &str = "hy4-exl3-mc";
pub const K4MC_VIEWS: [&str; 2] = ["k8-compact", "k6-compact"];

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
