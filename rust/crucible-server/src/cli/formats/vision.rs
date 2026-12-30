//! The vision facts of the start: request limits, tower checks and the body size of a context.
use super::json::read_json;
use super::{deepseekv41_config, glm5next_config, is_deepseekv41, is_glm5next, is_hy4, is_inkling2, is_muse_glimmer};
use crucible_chat::Value;
use std::path::Path;

pub const VISION_MAX_IMAGES: i64 = 256;
pub const VISION_MAX_IMAGE_BYTES: i64 = 16 << 20;
pub const TEXT_BODY_MIB_FLOOR: i64 = 16;
pub const VISION_BODY_MIB: i64 = 256;
pub const VISION_BODY_MIB_MAX: i64 = 1024;
pub const VISION_DEGRADED_NOTE: &str =
    "crucible: vision off (UMA memory cannot fit the vision tower); serving text-only. Use --no-vision to skip this check.";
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
    if super::is_hy4flash(checkpoint) {
        return (!super::hy4flash_vision(checkpoint)).then_some("Hy4.1 requires the packed vit. vision tensors");
    }
    if is_hy4(checkpoint) {
        return Some(HY4_TOWER_MISSING);
    }
    if is_inkling2(checkpoint) {
        return Some(crate::vision::INKLING2_TOWER_MISSING);
    }
    if is_muse_glimmer(checkpoint) {
        return (!muse_glimmer_vision(checkpoint)).then_some(crate::vision::MUSE_GLIMMER_TOWER_MISSING);
    }
    if is_deepseekv41(checkpoint) {
        return match deepseekv41_config(checkpoint) {
            Ok(cfg) if cfg.has_vision => None,
            _ => Some(crate::vision::DEEPSEEKV41_TOWER_MISSING),
        };
    }
    if crate::cli::nemochonk::is_nano(checkpoint) {
        return None;
    }
    if crate::cli::nemochonk::is_flash(checkpoint) {
        return (!crate::cli::nemochonk::flash::has_tower(checkpoint))
            .then_some(crate::vision::NEMOCHONK_FLASH_TOWER_MISSING);
    }
    if is_glm5next(checkpoint) {
        return match glm5next_config(checkpoint) {
            Ok(cfg) if cfg.vision.is_some() => None,
            _ => Some(crate::vision::GLM5NEXT_TOWER_MISSING),
        };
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

/// Inspect `model.safetensors.index.json` (`weight_map`) or single-shard `model.safetensors` header.
/// Returns `Some(true)` if any key in `keys` is present, `Some(false)` if a weight map or header exists
/// without any matching key, or `None` when neither shard inventory is present.
fn checkpoint_has_any_tensor(checkpoint: &Path, keys: &[&str]) -> Option<bool> {
    if let Ok(Value::Dict(index)) = read_json(&checkpoint.join("model.safetensors.index.json")) {
        if let Some(Value::Dict(wm)) = index.get("weight_map") {
            return Some(keys.iter().any(|k| wm.contains_key(*k)));
        }
    }
    if let Some((_, header)) = crate::cli::mtp_fetch::read_safetensors_header(&checkpoint.join("model.safetensors")) {
        if let Some(map) = header.as_dict() {
            return Some(keys.iter().any(|k| map.contains_key(*k)));
        }
    }
    None
}

/// Check the fixed token and grid contract here. The plugin validates every tensor at load time.
pub fn muse_glimmer_vision(checkpoint: &Path) -> bool {
    let Ok(cfg) = read_json(&checkpoint.join("config.json")) else { return false };
    let Some(tower) = cfg.get("vision_config").and_then(Value::as_dict) else { return false };
    cfg.get("model_type").and_then(Value::as_str) == Some(super::MUSE_GLIMMER_MODEL_TYPE)
        && cfg.get("image_token_id").is_none_or(|id| {
            matches!(id, Value::Int(n) if *n == crate::vision::MUSE_GLIMMER_VISION.pad)
        })
        && tower.get("model_type").and_then(Value::as_str) == Some("muse_glimmer_vision")
        && matches!(tower.get("patch_size"), Some(Value::Int(14)))
        && matches!(tower.get("merge_size"), Some(Value::Int(2)))
        && checkpoint_has_any_tensor(checkpoint, &["model.vision_tower.patch_embedder.patch_embedding.weight"])
            .unwrap_or(true)
}

/// True when `checkpoint` has a probed runnable vision tower for its detected family.
pub fn has_runnable_vision_tower(checkpoint: &Path) -> bool {
    if super::is_hy4flash(checkpoint) {
        return super::hy4flash_vision(checkpoint);
    }
    if is_muse_glimmer(checkpoint) {
        return muse_glimmer_vision(checkpoint);
    }
    if !checkpoint.is_dir() || is_hy4(checkpoint) || is_inkling2(checkpoint) {
        return false;
    }
    if crate::cli::nemochonk::is_nano(checkpoint) {
        return true;
    }
    if crate::cli::nemochonk::is_flash(checkpoint) {
        return crate::cli::nemochonk::flash::has_tower(checkpoint);
    }
    if is_deepseekv41(checkpoint) {
        if !deepseekv41_config(checkpoint).is_ok_and(|cfg| cfg.has_vision) {
            return false;
        }
        return checkpoint_has_any_tensor(
            checkpoint,
            &["vision.patch_embed.proj.weight", "model.vision.patch_embed.proj.weight"],
        )
        .unwrap_or(true);
    }
    if is_glm5next(checkpoint) {
        if !glm5next_config(checkpoint).is_ok_and(|cfg| cfg.vision.is_some()) {
            return false;
        }
        return checkpoint_has_any_tensor(checkpoint, &["model.visual.patch_embed.proj.weight"]).unwrap_or(true);
    }
    if tower_fault(checkpoint).is_some() {
        return false;
    }
    if checkpoint.join("vision_k6.safetensors").is_file() {
        return true;
    }
    if let Ok(Value::Dict(index)) = read_json(&checkpoint.join("model.safetensors.index.json")) {
        if let Some(Value::Dict(wm)) = index.get("weight_map") {
            return wm.contains_key("model.visual.patch_embed.proj.weight")
                && wm.contains_key("model.visual.blocks.0.attn.q_proj.trellis");
        }
    }
    if let Some((_, header)) = crate::cli::mtp_fetch::read_safetensors_header(&checkpoint.join("model.safetensors")) {
        if let Some(map) = header.as_dict() {
            return map.contains_key("model.visual.patch_embed.proj.weight")
                && map.contains_key("model.visual.blocks.0.attn.q_proj.trellis");
        }
    }
    false
}

/// http.context_body_mib: the smallest whole MiB that holds 16 bytes for each context token (at least 1).
pub fn context_body_mib(context: i64) -> i64 {
    let bytes = context.saturating_mul(16);
    1.max(-((-bytes).div_euclid(1 << 20)))
}
