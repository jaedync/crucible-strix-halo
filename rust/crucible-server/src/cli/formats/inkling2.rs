//! Inkling 2 (inkling2_loop): constants, detection and the validated config.
use super::json::{config_of_type, expect_name, read_json, require_int, text_config};
use crucible_chat::{Dict, Value};
use std::path::Path;

const LABEL: &str = "inkling2";
const MAX_LOOP_PASSES: i64 = 64;

pub const INKLING2_MODEL_TYPE: &str = "inkling2_loop";
pub const INKLING2_TEXT_MODEL_TYPE: &str = "inkling2_loop_text";
pub const INKLING2_ENGINE_NAME: &str = "crucible-inkling2";
pub const INKLING2_MODEL_NAME: &str = "inkling2-mini";
pub const INKLING2_HIDDEN_SIZE: i64 = 2304;
pub const INKLING2_NUM_LAYERS: i64 = 24;
pub const INKLING2_KV_HEADS: i64 = 8;
pub const INKLING2_HEAD_DIM: i64 = 128;
pub const INKLING2_SLIDING_WINDOW: i64 = 1024;
pub const INKLING2_SCONV_KERNEL: i64 = 4;
pub const INKLING2_MAX_POSITION_EMBEDDINGS: i64 = 1_048_576;
pub const INKLING2_MTP_SLIDING_LAYERS: i64 = 2;
pub const INKLING2_MTP_FULL_LAYERS: i64 = 1;
pub const INKLING2_MTP_BLOCK_SIZE: i64 = 8;

/// Validated Inkling 2 Mini (`inkling2_loop`) config.json fields used by CLI discovery and 1M UMA memory fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inkling2Config {
    pub hidden_size: i64,
    pub num_hidden_layers: i64,
    pub logical_apps: i64,
    pub total_full_apps: i64,
    pub total_sliding_apps: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    pub sliding_window: i64,
    pub sconv_kernel: i64,
    pub max_position_embeddings: i64,
    pub has_mtp: bool,
    pub mtp_full_layers: i64,
    pub mtp_sliding_layers: i64,
    pub mtp_sliding_window: i64,
    pub mtp_kv_heads: i64,
    pub mtp_head_dim: i64,
    pub mtp_block_size: i64,
}

impl Inkling2Config {
    /// Canonical Inkling 2 Mini geometry (`thinkingmachines/Inkling-2-Mini`).
    pub fn mini(has_mtp: bool) -> Self {
        Inkling2Config {
            hidden_size: INKLING2_HIDDEN_SIZE,
            num_hidden_layers: INKLING2_NUM_LAYERS,
            logical_apps: 48,
            total_full_apps: 8,
            total_sliding_apps: 40,
            kv_heads: INKLING2_KV_HEADS,
            head_dim: INKLING2_HEAD_DIM,
            sliding_window: INKLING2_SLIDING_WINDOW,
            sconv_kernel: INKLING2_SCONV_KERNEL,
            max_position_embeddings: INKLING2_MAX_POSITION_EMBEDDINGS,
            has_mtp,
            mtp_full_layers: INKLING2_MTP_FULL_LAYERS,
            mtp_sliding_layers: INKLING2_MTP_SLIDING_LAYERS,
            mtp_sliding_window: INKLING2_SLIDING_WINDOW,
            mtp_kv_heads: INKLING2_KV_HEADS,
            mtp_head_dim: INKLING2_HEAD_DIM,
            mtp_block_size: INKLING2_MTP_BLOCK_SIZE,
        }
    }
}

/// is_inkling2: config.json names top-level model_type `"inkling2_loop"`.
pub fn is_inkling2(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    config.get("model_type").and_then(Value::as_str) == Some(INKLING2_MODEL_TYPE)
}

/// Parse and fail-closed validate an Inkling 2 (`inkling2_loop`) config.json for CLI startup and 1M UMA memory fit.
pub fn inkling2_config(checkpoint: &Path) -> Result<Inkling2Config, String> {
    let config = config_of_type(checkpoint, &[INKLING2_MODEL_TYPE], "an inkling2_loop")?;
    let text = text_config(&config, LABEL)?;
    let names = [INKLING2_TEXT_MODEL_TYPE, INKLING2_MODEL_TYPE];
    expect_name(text, "model_type", &names, "unsupported inkling2 text model_type")?;

    let int = |key: &str, default: i64| require_int(text, LABEL, key, default);
    let hidden_size = int("hidden_size", INKLING2_HIDDEN_SIZE)?;
    let num_layers = int("num_hidden_layers", INKLING2_NUM_LAYERS)?;
    let kv_heads = int("num_key_value_heads", INKLING2_KV_HEADS)?;
    let head_dim = int("head_dim", INKLING2_HEAD_DIM)?;
    let sliding_window = int("sliding_window_size", INKLING2_SLIDING_WINDOW)?;
    let sconv_kernel = int("sconv_kernel_size", INKLING2_SCONV_KERNEL)?;
    let max_pos = int("model_max_length", INKLING2_MAX_POSITION_EMBEDDINGS)?;
    if hidden_size <= 0
        || hidden_size > i32::MAX as i64 / 2
        || !(1..=1024).contains(&num_layers)
        || kv_heads <= 0
        || head_dim <= 0
        || kv_heads.checked_mul(head_dim).is_none_or(|w| w > i32::MAX as i64)
    {
        return Err("inkling2 text_config dimensions must be positive".into());
    }
    if sliding_window <= 0
        || sliding_window > INKLING2_MAX_POSITION_EMBEDDINGS
        || sconv_kernel <= 0
        || kv_heads.checked_mul(sconv_kernel).is_none_or(|w| w > i32::MAX as i64)
        || max_pos <= 0
        || max_pos > INKLING2_MAX_POSITION_EMBEDDINGS
    {
        return Err(format!(
            "inkling2 requires sliding_window/sconv > 0 and model_max_length in [1, 1048576], got {max_pos}"
        ));
    }

    let layer_loop = LayerLoop::read(text, num_layers)?;
    let loop_len = layer_loop.end - layer_loop.start;
    let extra_apps = (layer_loop.passes - 1)
        .checked_mul(loop_len)
        .ok_or_else(|| "inkling2 loop_config application count overflow".to_string())?;
    let logical_apps = num_layers
        .checked_add(extra_apps)
        .filter(|&n| n <= i32::MAX as i64)
        .ok_or_else(|| "inkling2 loop_config application count overflow".to_string())?;
    let is_local = local_layers(text, num_layers)?;
    let mut full_layers = (0i64..).zip(&is_local).filter(|(_, local)| !**local);
    let total_full_apps = full_layers
        .try_fold(0i64, |acc, (layer, _)| acc.checked_add(layer_loop.applications(layer)))
        .ok_or_else(|| "inkling2 full-attention application count overflow".to_string())?;

    let trunk = MtpLayout {
        present: checkpoint.join("mtp.safetensors").is_file(),
        full_layers: INKLING2_MTP_FULL_LAYERS,
        sliding_layers: INKLING2_MTP_SLIDING_LAYERS,
        sliding_window,
        kv_heads,
        head_dim,
        block_size: INKLING2_MTP_BLOCK_SIZE,
    };
    let mtp = MtpLayout::read(&config, trunk)?;
    Ok(Inkling2Config {
        hidden_size,
        num_hidden_layers: num_layers,
        logical_apps,
        total_full_apps,
        total_sliding_apps: logical_apps - total_full_apps,
        kv_heads,
        head_dim,
        sliding_window,
        sconv_kernel,
        max_position_embeddings: max_pos,
        has_mtp: mtp.present,
        mtp_full_layers: mtp.full_layers,
        mtp_sliding_layers: mtp.sliding_layers,
        mtp_sliding_window: mtp.sliding_window,
        mtp_kv_heads: mtp.kv_heads,
        mtp_head_dim: mtp.head_dim,
        mtp_block_size: mtp.block_size,
    })
}

/// The layers start..end that run passes times.
struct LayerLoop {
    start: i64,
    end: i64,
    passes: i64,
}

impl LayerLoop {
    fn read(text: &Dict, num_layers: i64) -> Result<Self, String> {
        let found = match text.get("loop_config") {
            None | Some(Value::Null) if num_layers == INKLING2_NUM_LAYERS => Self { start: 6, end: 18, passes: 3 },
            None | Some(Value::Null) => {
                return Err(format!(
                    "inkling2 requires explicit loop_config when num_hidden_layers ({num_layers}) != 24"
                ));
            }
            Some(Value::Dict(lc)) => Self {
                start: require_int(lc, LABEL, "core_start", 6)?,
                end: require_int(lc, LABEL, "core_end", 18)?,
                passes: require_int(lc, LABEL, "num_passes", 3)?,
            },
            Some(_) => return Err("inkling2 loop_config must be an object or null".into()),
        };
        let Self { start, end, passes } = found;
        if !(1..=MAX_LOOP_PASSES).contains(&passes) || start <= 0 || start >= end || end > num_layers {
            return Err(format!(
                "inkling2 invalid loop_config: core=[{start}, {end}), passes={passes}, layers={num_layers}"
            ));
        }
        Ok(found)
    }

    fn applications(&self, layer: i64) -> i64 {
        if (self.start..self.end).contains(&layer) {
            self.passes
        } else {
            1
        }
    }
}

/// One flag for each layer: true for a sliding-window layer.
fn local_layers(text: &Dict, num_layers: i64) -> Result<Vec<bool>, String> {
    let ids = match text.get("local_layer_ids") {
        None | Some(Value::Null) => return Ok((0..num_layers).map(|l| (l + 1) % 6 != 0).collect()),
        Some(Value::List(ids)) => ids,
        Some(_) => return Err("inkling2 local_layer_ids must be a list of integers".into()),
    };
    let mut is_local = vec![false; num_layers as usize];
    for entry in ids {
        let Value::Int(idx) = entry else {
            return Err("inkling2 local_layer_ids entries must be integers".into());
        };
        if *idx < 0 || *idx >= num_layers {
            return Err(format!("inkling2 local_layer_ids index out of range: {idx}"));
        }
        if std::mem::replace(&mut is_local[*idx as usize], true) {
            return Err(format!("inkling2 duplicate local_layer_ids entry: {idx}"));
        }
    }
    Ok(is_local)
}

/// The draft head geometry.
struct MtpLayout {
    present: bool,
    full_layers: i64,
    sliding_layers: i64,
    sliding_window: i64,
    kv_heads: i64,
    head_dim: i64,
    block_size: i64,
}

impl MtpLayout {
    /// mtp_config, with the trunk layout for the fields that it leaves out.
    fn read(config: &Dict, trunk: Self) -> Result<Self, String> {
        let mc = match config.get("mtp_config") {
            None | Some(Value::Null) => return Ok(trunk),
            Some(Value::Dict(mc)) => mc,
            Some(_) => return Err("inkling2 mtp_config must be an object or null".into()),
        };
        let int = |key: &str, default: i64| require_int(mc, LABEL, key, default);
        let layers = int("num_hidden_layers", 3)?;
        let kv_heads = int("num_key_value_heads", trunk.kv_heads)?;
        let head_dim = int("head_dim", trunk.head_dim)?;
        let sliding_window = int("sliding_window_size", trunk.sliding_window)?;
        let block_size = int("block_size", INKLING2_MTP_BLOCK_SIZE)?;
        if !(1..=8).contains(&layers)
            || kv_heads <= 0
            || head_dim <= 0
            || kv_heads.checked_mul(head_dim).is_none_or(|w| w > i32::MAX as i64)
            || sliding_window <= 0
            || sliding_window > INKLING2_MAX_POSITION_EMBEDDINGS
            || !(2..=64).contains(&block_size)
        {
            return Err(
                "inkling2 mtp_config requires num_hidden_layers in 1..=8, positive dims, and block_size in 2..=64"
                    .into(),
            );
        }
        let sliding_layers = match mc.get("local_layer_ids") {
            // ParseMtpConfigJson starts with zero local layers. Only the explicit IDs use rings.
            None | Some(Value::Null) => 0,
            Some(Value::List(ids)) => count_mtp_layers(ids, layers)?,
            Some(_) => return Err("inkling2 mtp_config local_layer_ids must be a list".into()),
        };
        let full_layers = layers - sliding_layers;
        Ok(Self { present: true, full_layers, sliding_layers, sliding_window, kv_heads, head_dim, block_size })
    }
}

/// The number of layer IDs, after the check that each one is a different layer.
fn count_mtp_layers(ids: &[Value], layers: i64) -> Result<i64, String> {
    let mut seen = vec![false; layers as usize];
    for entry in ids {
        let Value::Int(idx) = entry else {
            return Err("inkling2 mtp_config local_layer_ids must be integers".into());
        };
        if *idx < 0 || *idx >= layers {
            return Err(format!("inkling2 mtp_config local_layer_ids out of range: {idx}"));
        }
        if std::mem::replace(&mut seen[*idx as usize], true) {
            return Err(format!("inkling2 mtp_config duplicate local_layer_ids entry: {idx}"));
        }
    }
    Ok(ids.len() as i64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::TestDir;

    #[test]
    fn cru_h4_inkling2_config_rejects_excessive_loop_passes_and_overflowing_dims() {
        let dir = TestDir::new("cru-h4-inkling2");
        let bad_configs = [
            r#"{"model_type":"inkling2_loop","loop_config":{"core_start":6,"core_end":18,"num_passes":4611686018427387904}}"#,
            r#"{"model_type":"inkling2_loop","loop_config":{"core_start":6,"core_end":18,"num_passes":2147483520}}"#,
            r#"{"model_type":"inkling2_loop","loop_config":{"core_start":6,"core_end":18,"num_passes":65}}"#,
            r#"{"model_type":"inkling2_loop","hidden_size":2147483520}"#,
            r#"{"model_type":"inkling2_loop","num_key_value_heads":2147483520,"head_dim":2147483520}"#,
            r#"{"model_type":"inkling2_loop","mtp_config":{"num_key_value_heads":2147483520,"head_dim":2147483520}}"#,
        ];
        for cfg in bad_configs {
            dir.write("config.json", cfg);
            assert!(inkling2_config(&dir.0).is_err(), "expected Err for {cfg}");
        }
        dir.write("config.json", r#"{"model_type":"inkling2_loop","loop_config":{"core_start":6,"core_end":18,"num_passes":64}}"#);
        let ok = inkling2_config(&dir.0).expect("64 loop passes should be accepted");
        assert_eq!(ok.logical_apps, 24 + 63 * 12);
    }
}
