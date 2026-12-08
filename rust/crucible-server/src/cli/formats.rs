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

// ---- inkling2_format ----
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

// ---- qwen4_format ----
pub const QWEN4_ENGINE_NAME: &str = "crucible-qwen4";
pub const QWEN4_MODEL_NAME: &str = "qwen4-35b-a3b";
pub const QWEN4_DENSE_MODEL_NAME: &str = "qwen4-27b";
pub const QWEN4_MOE_MODEL_TYPES: [&str; 2] = ["qwen4_moe", "qwen4_moe_text"];
pub const QWEN4_DENSE_MODEL_TYPES: [&str; 2] = ["qwen4", "qwen4_text"];
pub const QWEN4_MODEL_TYPES: [&str; 4] = ["qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"];
pub const QWEN4_HIDDEN_SIZE: i64 = 2048;
pub const QWEN4_DENSE_INTERMEDIATE_SIZE: i64 = 12288;
pub const QWEN4_MAX_POSITION_EMBEDDINGS: i64 = 1048576;
// Match C++ kMaxDenseDim (INT32_MAX - 128 + 1), INT32 range, and IEEE-754 float32 max.
const MAX_DENSE_INT: i64 = 2_147_483_520;
const MAX_INT32: i64 = 2_147_483_647;
const MIN_INT32: i64 = -2_147_483_648;
const MAX_FLOAT32: f64 = 3.4028234663852886e38;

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

/// Validated Qwen4 dense (qwen4 / qwen4_text) config.json fields (matches engine/model/flashnext/qwen4_dense.h).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4DenseConfig {
    pub model_type: String,
    pub vocab_size: i64,
    pub hidden_size: i64,
    pub num_hidden_layers: i64,
    pub intermediate_size: i64,
    pub hc_count: i64,
    pub hc_lowrank: i64,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub head_dim: i64,
    pub linear_num_key_heads: i64,
    pub linear_num_value_heads: i64,
    pub linear_key_head_dim: i64,
    pub linear_value_head_dim: i64,
    pub linear_conv_kernel_dim: i64,
    pub indexer_n_heads: i64,
    pub indexer_kv_heads: i64,
    pub indexer_head_dim: i64,
    pub indexer_budget: i64,
    pub indexer_compress_ratio: i64,
    pub output_gate_type: String,
    pub layer_types: Vec<String>,
    pub max_position_embeddings: i64,
    pub has_ple: bool,
}

impl Qwen4DenseConfig {
    pub fn qsa_layer_count(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "indexed_attention").count()
    }

    pub fn gdn_layer_count(&self) -> usize {
        self.layer_types.len().saturating_sub(self.qsa_layer_count())
    }

    fn qsa_layer_slot_bytes(&self, rows: i64, qsa_pool_bf16: bool, compact_raw: bool) -> u64 {
        const RAW_SLOTS: u64 = 16;
        let rows_u = rows as u64;
        let qsa_kv_width = (self.num_key_value_heads as u64).saturating_mul(self.head_dim as u64);
        let kv = 2u64.saturating_mul(rows_u).saturating_mul(qsa_kv_width).saturating_mul(2);
        let raw_rows = if compact_raw { RAW_SLOTS } else { rows_u };
        let raw = raw_rows.saturating_mul(self.indexer_head_dim as u64).saturating_mul(4);
        let pool_grain = 32u64.saturating_mul(self.indexer_compress_ratio as u64).max(1);
        let pool_tiles = rows_u.saturating_add(pool_grain - 1) / pool_grain;
        let pool_elem = if qsa_pool_bf16 { 2u64 } else { 4u64 };
        let pool =
            pool_tiles.saturating_mul(32).saturating_mul(self.indexer_head_dim as u64).saturating_mul(pool_elem);
        kv.saturating_add(raw).saturating_add(pool)
    }

    /// Exact per-slot KV, QSA indexer raw/pool (plus optional MTP QSA cache), and GDN state/ghist/gpend bytes
    /// (matches C++ EstimateQwen4DenseSlotBytes).
    pub fn slot_state_bytes(&self, ctx: i64, qsa_pool_bf16: bool, compact_raw: bool, mtp_rows: i64) -> u64 {
        if ctx <= 0 {
            return 0;
        }
        const GDN_SCALE_MIN_FLOATS: u64 = 64;
        const GDN_HIST_ROWS: u64 = 16;
        const GDN_PEND_ROWS: u64 = 16;
        let mut qsa_total = (self.qsa_layer_count() as u64)
            .saturating_mul(self.qsa_layer_slot_bytes(ctx, qsa_pool_bf16, compact_raw));
        if mtp_rows > 0 {
            let eff_mtp = ctx.min(mtp_rows);
            qsa_total = qsa_total.saturating_add(self.qsa_layer_slot_bytes(eff_mtp, qsa_pool_bf16, compact_raw));
        }

        let scale_floats = GDN_SCALE_MIN_FLOATS.max(self.linear_num_value_heads as u64);
        let gdn_state_elems = (self.linear_num_value_heads as u64)
            .saturating_mul(self.linear_key_head_dim as u64)
            .saturating_mul(self.linear_value_head_dim as u64)
            .saturating_add(scale_floats);
        let gdn_state = gdn_state_elems.saturating_mul(4);
        let gdn_qkv_width = 2u64
            .saturating_mul(self.linear_num_key_heads as u64)
            .saturating_mul(self.linear_key_head_dim as u64)
            .saturating_add((self.linear_num_value_heads as u64).saturating_mul(self.linear_value_head_dim as u64));
        let gdn_hist = GDN_HIST_ROWS.saturating_mul(gdn_qkv_width).saturating_mul(4);
        let pend_cols = (self.linear_key_head_dim as u64)
            .saturating_add(self.linear_value_head_dim as u64)
            .saturating_add(2);
        let gdn_pend = (self.linear_num_value_heads as u64)
            .saturating_mul(GDN_PEND_ROWS)
            .saturating_mul(pend_cols)
            .saturating_mul(4);
        let gdn_total = (self.gdn_layer_count() as u64)
            .saturating_mul(gdn_state.saturating_add(gdn_hist).saturating_add(gdn_pend));
        qsa_total.saturating_add(gdn_total)
    }
}

fn check_dense_dim_range(val: Option<i64>, name: &str) -> Result<(), String> {
    match val {
        Some(v) if (1..=MAX_DENSE_INT).contains(&v) => Ok(()),
        _ => Err(format!("qwen4 dense derived dimension overflow or non-positive: {name}")),
    }
}

fn require_dense_int(cfg: &crucible_chat::Dict, key: &str, default: i64) -> Result<i64, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Int(i) => {
            if !(MIN_INT32..=MAX_INT32).contains(i) {
                return Err(format!("qwen4 dense field {key} out of int32 range: {i}"));
            }
            Ok(*i)
        }
        Value::Big(s) => Err(format!("qwen4 dense field {key} out of int32 range: {s}")),
        other => Err(format!("qwen4 dense field {key} must be an integer, got {}", value_type_name(other))),
    }
}

fn value_type_name(v: &Value) -> &'static str {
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

/// Parse and fail-closed validate a Qwen4 dense (qwen4 / qwen4_text) config.json.
pub fn qwen4_dense_config(checkpoint: &Path) -> Result<Qwen4DenseConfig, String> {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else {
        return Err(format!("checkpoint {} is not a qwen4 dense model", checkpoint.display()));
    };
    let Some(outer_type) = config.get("model_type").and_then(Value::as_str) else {
        return Err(format!("checkpoint {} is not a qwen4 dense model", checkpoint.display()));
    };
    if !QWEN4_DENSE_MODEL_TYPES.contains(&outer_type) {
        return Err(format!("checkpoint {} is not a qwen4 dense model", checkpoint.display()));
    }
    let text_cfg = match config.get("text_config") {
        None | Some(Value::Null) => &config,
        Some(Value::Dict(t)) => t,
        Some(_) => return Err("qwen4 dense text_config must be an object or null".into()),
    };
    match text_cfg.get("model_type") {
        None | Some(Value::Null) => {}
        Some(Value::Str(t)) if QWEN4_DENSE_MODEL_TYPES.contains(&t.as_str()) => {}
        Some(other) => return Err(format!("unsupported qwen4 text model_type: {other:?}")),
    }

    for scope in [&config, text_cfg] {
        if let Some(raw_experts) = scope.get("num_experts").filter(|v| !v.is_null()) {
            if !matches!(raw_experts, Value::Int(0)) {
                return Err(format!("qwen4 dense forbids num_experts={raw_experts:?}"));
            }
        }
        if let Some(raw_ple) = scope.get("ple_layer_ids").filter(|v| !v.is_null()) {
            if !matches!(raw_ple, Value::List(l) if l.is_empty()) {
                return Err(format!("qwen4 dense forbids ple_layer_ids={raw_ple:?}"));
            }
        }
    }

    let vocab_size = require_dense_int(text_cfg, "vocab_size", 248320)?;
    let hidden_size = require_dense_int(text_cfg, "hidden_size", QWEN4_HIDDEN_SIZE)?;
    let num_layers = require_dense_int(text_cfg, "num_hidden_layers", 40)?;
    let intermediate_size = require_dense_int(text_cfg, "intermediate_size", QWEN4_DENSE_INTERMEDIATE_SIZE)?;
    let hc_count = require_dense_int(text_cfg, "hc_count", 4)?;
    let hc_lowrank = require_dense_int(text_cfg, "hc_lowrank", 320)?;
    let num_attention_heads = require_dense_int(text_cfg, "num_attention_heads", 16)?;
    let num_key_value_heads = require_dense_int(text_cfg, "num_key_value_heads", 2)?;
    let head_dim = require_dense_int(text_cfg, "head_dim", 256)?;
    let linear_num_key_heads = require_dense_int(text_cfg, "linear_num_key_heads", 16)?;
    let linear_num_value_heads = require_dense_int(text_cfg, "linear_num_value_heads", 32)?;
    let linear_key_head_dim = require_dense_int(text_cfg, "linear_key_head_dim", 128)?;
    let linear_value_head_dim = require_dense_int(text_cfg, "linear_value_head_dim", 128)?;
    let linear_conv_kernel_dim = require_dense_int(text_cfg, "linear_conv_kernel_dim", 4)?;
    let max_pos = require_dense_int(text_cfg, "max_position_embeddings", QWEN4_MAX_POSITION_EMBEDDINGS)?;
    if vocab_size <= 0 || vocab_size > MAX_DENSE_INT {
        return Err(format!("qwen4 dense requires vocab_size in [1, {MAX_DENSE_INT}], got {vocab_size}"));
    }
    if hidden_size <= 0 || hidden_size > MAX_DENSE_INT {
        return Err(format!("qwen4 dense requires hidden_size in [1, {MAX_DENSE_INT}], got {hidden_size}"));
    }
    if !(1..=1024).contains(&num_layers) {
        return Err(format!("qwen4 dense requires num_hidden_layers in [1, 1024], got {num_layers}"));
    }
    if intermediate_size <= 0 || intermediate_size > MAX_DENSE_INT {
        return Err(format!("qwen4 dense requires intermediate_size in [1, {MAX_DENSE_INT}], got {intermediate_size}"));
    }
    if hc_count <= 1 {
        return Err(format!("qwen4 dense requires hc_count > 1, got {hc_count}"));
    }
    if hc_lowrank <= 0 || hc_lowrank > MAX_DENSE_INT {
        return Err(format!("qwen4 dense requires hc_lowrank in [1, {MAX_DENSE_INT}], got {hc_lowrank}"));
    }
    if num_attention_heads <= 0 || num_key_value_heads <= 0 || num_attention_heads % num_key_value_heads != 0 {
        return Err(format!(
            "qwen4 dense requires positive num_attention_heads divisible by num_key_value_heads, got {num_attention_heads}/{num_key_value_heads}"
        ));
    }
    if head_dim <= 0 {
        return Err(format!("qwen4 dense requires head_dim > 0, got {head_dim}"));
    }
    if linear_num_key_heads <= 0
        || linear_num_value_heads <= 0
        || linear_num_value_heads % linear_num_key_heads != 0
        || linear_key_head_dim <= 0
        || linear_value_head_dim <= 0
    {
        return Err(format!(
            "qwen4 dense requires positive linear_num_value_heads divisible by linear_num_key_heads, got {linear_num_value_heads}/{linear_num_key_heads}"
        ));
    }
    if linear_conv_kernel_dim <= 0 {
        return Err(format!("qwen4 dense requires linear_conv_kernel_dim > 0, got {linear_conv_kernel_dim}"));
    }
    if max_pos <= 0 {
        return Err(format!("qwen4 dense requires max_position_embeddings > 0, got {max_pos}"));
    }

    let indexer_n_heads = require_dense_int(text_cfg, "indexer_n_heads", 16)?;
    let indexer_kv_heads = require_dense_int(text_cfg, "indexer_kv_heads", 1)?;
    let indexer_head_dim = require_dense_int(text_cfg, "indexer_head_dim", 256)?;
    let indexer_budget = require_dense_int(text_cfg, "indexer_budget", 2048)?;
    let indexer_compress_ratio = require_dense_int(text_cfg, "indexer_compress_ratio", 4)?;
    if indexer_kv_heads != 1 {
        return Err(format!("qwen4 dense requires indexer_kv_heads=1, got {indexer_kv_heads}"));
    }
    if indexer_n_heads <= 0 || indexer_head_dim <= 0 || indexer_budget <= 0 || indexer_compress_ratio <= 0 {
        return Err("qwen4 dense QSA indexer fields must be positive".into());
    }
    if indexer_budget % indexer_compress_ratio != 0 {
        return Err("qwen4 dense requires indexer_budget divisible by indexer_compress_ratio".into());
    }

    let rope_params = match text_cfg.get("rope_parameters") {
        None | Some(Value::Null) => None,
        Some(Value::Dict(d)) => Some(d),
        Some(_) => return Err("qwen4 dense rope_parameters must be an object or null".into()),
    };
    let rope_theta_val = rope_params.and_then(|d| d.get("rope_theta")).or_else(|| text_cfg.get("rope_theta"));
    let rope_theta = match rope_theta_val {
        None => 10_000_000.0,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Big(s)) => s.parse::<f64>().unwrap_or(f64::INFINITY),
        Some(Value::Float(f)) => *f,
        Some(other) => {
            return Err(format!("qwen4 dense requires finite rope_theta in (0, float32_max], got {other:?}"))
        }
    };
    if !rope_theta.is_finite() || rope_theta <= 0.0 || rope_theta > MAX_FLOAT32 {
        return Err(format!("qwen4 dense requires finite rope_theta in (0, float32_max], got {rope_theta:?}"));
    }
    let prf_val = rope_params
        .and_then(|d| d.get("partial_rotary_factor"))
        .or_else(|| text_cfg.get("partial_rotary_factor"));
    let prf = match prf_val {
        None => 0.25,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Float(f)) => *f,
        Some(other) => {
            return Err(format!("qwen4 dense requires partial_rotary_factor in (0, 1], got {other:?}"))
        }
    };
    if !prf.is_finite() || prf <= 0.0 || prf > 1.0 {
        return Err(format!("qwen4 dense requires partial_rotary_factor in (0, 1], got {prf:?}"));
    }
    let rotary_dim = ((head_dim as f64) * prf).floor() as i64;
    if rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim || rotary_dim > indexer_head_dim {
        return Err(format!(
            "qwen4 dense requires positive even rotary_dim <= head_dim and indexer_head_dim, got {rotary_dim}"
        ));
    }

    let hidden_act = match text_cfg.get("hidden_act") {
        None => "silu",
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => return Err(format!("qwen4 dense hidden_act must be a string, got {}", value_type_name(other))),
    };
    let gate = match text_cfg.get("output_gate_type") {
        None | Some(Value::Null) => hidden_act,
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => return Err(format!("unsupported qwen4 dense output_gate_type: {other:?}")),
    };
    if gate != "sigmoid" && gate != "silu" {
        return Err(format!("unsupported qwen4 dense output_gate_type: {gate:?}"));
    }

    let layer_types = match text_cfg.get("layer_types") {
        None | Some(Value::Null) => {
            let interval = require_dense_int(text_cfg, "full_attention_interval", 4)?;
            if interval <= 0 {
                return Err("qwen4 dense full_attention_interval must be positive".into());
            }
            (0..num_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        "indexed_attention".to_string()
                    } else {
                        "linear_attention".to_string()
                    }
                })
                .collect()
        }
        Some(Value::List(raw_layers)) if raw_layers.len() == num_layers as usize => {
            let mut out = Vec::with_capacity(raw_layers.len());
            for entry in raw_layers {
                match entry.as_str() {
                    Some("linear_attention") => out.push("linear_attention".to_string()),
                    Some("indexed_attention" | "full_attention") => out.push("indexed_attention".to_string()),
                    _ => return Err(format!("unsupported qwen4 dense layer_types entry: {entry:?}")),
                }
            }
            out
        }
        Some(_) => return Err("qwen4 dense layer_types must be a list of length num_hidden_layers".into()),
    };

    check_dense_dim_range(hc_count.checked_mul(hidden_size), "Wide")?;
    let gdn_key = linear_num_key_heads.checked_mul(linear_key_head_dim);
    let gdn_val = linear_num_value_heads.checked_mul(linear_value_head_dim);
    check_dense_dim_range(gdn_key, "GdnKeyWidth")?;
    check_dense_dim_range(gdn_val, "GdnValueWidth")?;
    check_dense_dim_range(gdn_key.and_then(|k| k.checked_mul(2)).and_then(|k2| gdn_val.and_then(|v| k2.checked_add(v))), "GdnQkvWidth")?;
    check_dense_dim_range(num_attention_heads.checked_mul(2).and_then(|h| h.checked_mul(head_dim)), "QsaQWidth")?;
    check_dense_dim_range(num_key_value_heads.checked_mul(head_dim), "QsaKvWidth")?;
    check_dense_dim_range(indexer_n_heads.checked_add(indexer_kv_heads).and_then(|h| h.checked_mul(indexer_head_dim)), "QsaIdxWidth")?;
    check_dense_dim_range(num_attention_heads.checked_mul(head_dim), "QsaOutWidth")?;

    let model_type = text_cfg
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or(outer_type)
        .to_string();
    Ok(Qwen4DenseConfig {
        model_type,
        vocab_size,
        hidden_size,
        num_hidden_layers: num_layers,
        intermediate_size,
        hc_count,
        hc_lowrank,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_conv_kernel_dim,
        indexer_n_heads,
        indexer_kv_heads,
        indexer_head_dim,
        indexer_budget,
        indexer_compress_ratio,
        output_gate_type: gate.to_string(),
        layer_types,
        max_position_embeddings: max_pos,
        has_ple: false,
    })
}

/// is_qwen4: config.json identifies a Qwen4 MoE (35B-A3B) or Qwen4 dense (27B) model.
pub fn is_qwen4(checkpoint: &Path) -> bool {
    is_qwen4_moe(checkpoint) || is_qwen4_dense(checkpoint)
}

/// is_inkling2: config.json names top-level model_type `"inkling2_loop"`.
pub fn is_inkling2(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    config.get("model_type").and_then(Value::as_str) == Some(INKLING2_MODEL_TYPE)
}

fn require_inkling2_int(cfg: &crucible_chat::Dict, key: &str, default: i64) -> Result<i64, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Int(i) if (0..=MAX_DENSE_INT).contains(i) => Ok(*i),
        Value::Int(i) => Err(format!("inkling2 field {key} out of range: {i}")),
        Value::Big(s) => Err(format!("inkling2 field {key} out of range: {s}")),
        other => Err(format!("inkling2 field {key} must be an integer, got {}", value_type_name(other))),
    }
}

/// Parse and fail-closed validate an Inkling 2 (`inkling2_loop`) config.json for CLI startup and 1M UMA memory fit.
pub fn inkling2_config(checkpoint: &Path) -> Result<Inkling2Config, String> {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else {
        return Err(format!("checkpoint {} is not an inkling2_loop model", checkpoint.display()));
    };
    if config.get("model_type").and_then(Value::as_str) != Some(INKLING2_MODEL_TYPE) {
        return Err(format!("checkpoint {} is not an inkling2_loop model", checkpoint.display()));
    }
    let text_cfg = match config.get("text_config") {
        None | Some(Value::Null) => &config,
        Some(Value::Dict(t)) => t,
        Some(_) => return Err("inkling2 text_config must be an object or null".into()),
    };
    match text_cfg.get("model_type") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == INKLING2_TEXT_MODEL_TYPE || s == INKLING2_MODEL_TYPE => {}
        Some(other) => return Err(format!("unsupported inkling2 text model_type: {other:?}")),
    }

    let hidden_size = require_inkling2_int(text_cfg, "hidden_size", INKLING2_HIDDEN_SIZE)?;
    let num_layers = require_inkling2_int(text_cfg, "num_hidden_layers", INKLING2_NUM_LAYERS)?;
    let kv_heads = require_inkling2_int(text_cfg, "num_key_value_heads", INKLING2_KV_HEADS)?;
    let head_dim = require_inkling2_int(text_cfg, "head_dim", INKLING2_HEAD_DIM)?;
    let sliding_window = require_inkling2_int(text_cfg, "sliding_window_size", INKLING2_SLIDING_WINDOW)?;
    let sconv_kernel = require_inkling2_int(text_cfg, "sconv_kernel_size", INKLING2_SCONV_KERNEL)?;
    let max_pos = require_inkling2_int(text_cfg, "model_max_length", INKLING2_MAX_POSITION_EMBEDDINGS)?;
    if hidden_size <= 0 || !(1..=1024).contains(&num_layers) || kv_heads <= 0 || head_dim <= 0 {
        return Err("inkling2 text_config dimensions must be positive".into());
    }
    if sliding_window <= 0 || sconv_kernel <= 0 || max_pos <= 0 || max_pos > INKLING2_MAX_POSITION_EMBEDDINGS {
        return Err(format!("inkling2 requires sliding_window/sconv > 0 and model_max_length in [1, 1048576], got {max_pos}"));
    }

    let (core_start, core_end, num_passes) = match text_cfg.get("loop_config") {
        None | Some(Value::Null) if num_layers == INKLING2_NUM_LAYERS => (6, 18, 3),
        None | Some(Value::Null) => {
            return Err(format!("inkling2 requires explicit loop_config when num_hidden_layers ({num_layers}) != 24"));
        }
        Some(Value::Dict(lc)) => (
            require_inkling2_int(lc, "core_start", 6)?,
            require_inkling2_int(lc, "core_end", 18)?,
            require_inkling2_int(lc, "num_passes", 3)?,
        ),
        Some(_) => return Err("inkling2 loop_config must be an object or null".into()),
    };
    if num_passes < 1 || core_start <= 0 || core_start >= core_end || core_end > num_layers {
        return Err(format!("inkling2 invalid loop_config: core=[{core_start}, {core_end}), passes={num_passes}, layers={num_layers}"));
    }
    let loop_len = core_end - core_start;
    let logical_apps = num_layers + (num_passes - 1) * loop_len;

    let mut is_local = vec![false; num_layers as usize];
    match text_cfg.get("local_layer_ids") {
        None | Some(Value::Null) => {
            for (l, flag) in is_local.iter_mut().enumerate() {
                *flag = (l + 1) % 6 != 0;
            }
        }
        Some(Value::List(ids)) => {
            for entry in ids {
                let Value::Int(idx) = entry else {
                    return Err("inkling2 local_layer_ids entries must be integers".into());
                };
                if *idx < 0 || *idx >= num_layers {
                    return Err(format!("inkling2 local_layer_ids index out of range: {idx}"));
                }
                if is_local[*idx as usize] {
                    return Err(format!("inkling2 duplicate local_layer_ids entry: {idx}"));
                }
                is_local[*idx as usize] = true;
            }
        }
        Some(_) => return Err("inkling2 local_layer_ids must be a list of integers".into()),
    }
    let mut total_full_apps: i64 = 0;
    for (l, &local) in is_local.iter().enumerate() {
        if !local {
            let in_loop = (l as i64) >= core_start && (l as i64) < core_end;
            total_full_apps += if in_loop { num_passes } else { 1 };
        }
    }
    let total_sliding_apps = logical_apps - total_full_apps;

    let mtp_file_present = checkpoint.join("mtp.safetensors").is_file();
    let (has_mtp, mtp_full_layers, mtp_sliding_layers, mtp_sliding_window, mtp_kv_heads, mtp_head_dim, mtp_block_size) =
        match config.get("mtp_config") {
            None | Some(Value::Null) => (
                mtp_file_present,
                INKLING2_MTP_FULL_LAYERS,
                INKLING2_MTP_SLIDING_LAYERS,
                sliding_window,
                kv_heads,
                head_dim,
                INKLING2_MTP_BLOCK_SIZE,
            ),
            Some(Value::Dict(mc)) => {
                let ml = require_inkling2_int(mc, "num_hidden_layers", 3)?;
                let mkv = require_inkling2_int(mc, "num_key_value_heads", kv_heads)?;
                let mhd = require_inkling2_int(mc, "head_dim", head_dim)?;
                let mwin = require_inkling2_int(mc, "sliding_window_size", sliding_window)?;
                let mbs = require_inkling2_int(mc, "block_size", INKLING2_MTP_BLOCK_SIZE)?;
                if !(1..=8).contains(&ml) || mkv <= 0 || mhd <= 0 || mwin <= 0 || !(2..=64).contains(&mbs) {
                    return Err(
                        "inkling2 mtp_config requires num_hidden_layers in 1..=8, positive dims, and block_size in 2..=64"
                            .into(),
                    );
                }
                let m_local = match mc.get("local_layer_ids") {
                    None | Some(Value::Null) => (ml - 1).max(0),
                    Some(Value::List(ids)) => {
                        let mut seen = vec![false; ml as usize];
                        for entry in ids {
                            let Value::Int(idx) = entry else {
                                return Err("inkling2 mtp_config local_layer_ids must be integers".into());
                            };
                            if *idx < 0 || *idx >= ml {
                                return Err(format!("inkling2 mtp_config local_layer_ids out of range: {idx}"));
                            }
                            if seen[*idx as usize] {
                                return Err(format!("inkling2 mtp_config duplicate local_layer_ids entry: {idx}"));
                            }
                            seen[*idx as usize] = true;
                        }
                        seen.into_iter().filter(|&b| b).count() as i64
                    }
                    Some(_) => return Err("inkling2 mtp_config local_layer_ids must be a list".into()),
                };
                (true, ml - m_local, m_local, mwin, mkv, mhd, mbs)
            }
            Some(_) => return Err("inkling2 mtp_config must be an object or null".into()),
        };

    Ok(Inkling2Config {
        hidden_size,
        num_hidden_layers: num_layers,
        logical_apps,
        total_full_apps,
        total_sliding_apps,
        kv_heads,
        head_dim,
        sliding_window,
        sconv_kernel,
        max_position_embeddings: max_pos,
        has_mtp,
        mtp_full_layers,
        mtp_sliding_layers,
        mtp_sliding_window,
        mtp_kv_heads,
        mtp_head_dim,
        mtp_block_size,
    })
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
