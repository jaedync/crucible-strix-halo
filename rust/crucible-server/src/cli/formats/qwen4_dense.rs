//! Qwen4 dense (qwen4 / qwen4_text): the validated config and its slot sizes.
use super::json::{config_of_type, expect_name, text_config, value_type_name, MAX_DENSE_INT};
use super::qwen4::{
    QWEN4_DENSE_INTERMEDIATE_SIZE, QWEN4_DENSE_MODEL_TYPES, QWEN4_HIDDEN_SIZE, QWEN4_MAX_POSITION_EMBEDDINGS,
};
use crucible_chat::{Dict, Value};
use std::path::Path;

const LABEL: &str = "qwen4 dense";
// The INT32 range and the IEEE-754 float32 maximum of the C++ config.
const MAX_INT32: i64 = 2_147_483_647;
const MIN_INT32: i64 = -2_147_483_648;
const MAX_FLOAT32: f64 = 3.4028234663852886e38;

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
        let pool = pool_tiles.saturating_mul(32).saturating_mul(self.indexer_head_dim as u64).saturating_mul(pool_elem);
        kv.saturating_add(raw).saturating_add(pool)
    }

    /// Exact per-slot KV, QSA indexer raw/pool (plus optional MTP QSA cache), and GDN state/ghist/gpend bytes
    /// (matches C++ EstimateQwen4DenseSlotBytes).
    pub fn slot_state_bytes(&self, ctx: i64, qsa_pool_bf16: bool, compact_raw: bool, mtp_rows: i64) -> u64 {
        if ctx <= 0 {
            return 0;
        }
        self.trunk_bytes(ctx, qsa_pool_bf16, compact_raw).saturating_add(self.private_slot_bytes(
            qsa_pool_bf16,
            compact_raw,
            ctx.min(mtp_rows),
        ))
    }

    pub(in crate::cli) fn trunk_bytes(&self, ctx: i64, pool_bf16: bool, compact: bool) -> u64 {
        (self.qsa_layer_count() as u64).saturating_mul(self.qsa_layer_slot_bytes(ctx, pool_bf16, compact))
    }

    pub(in crate::cli) fn private_slot_bytes(&self, pool_bf16: bool, compact: bool, mtp_rows: i64) -> u64 {
        const GDN_SCALE_MIN_FLOATS: u64 = 64;
        const GDN_HIST_ROWS: u64 = 16;
        const GDN_PEND_ROWS: u64 = 16;
        let mtp = if mtp_rows > 0 { self.qsa_layer_slot_bytes(mtp_rows, pool_bf16, compact) } else { 0 };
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
        let pend_cols =
            (self.linear_key_head_dim as u64).saturating_add(self.linear_value_head_dim as u64).saturating_add(2);
        let gdn_pend = (self.linear_num_value_heads as u64)
            .saturating_mul(GDN_PEND_ROWS)
            .saturating_mul(pend_cols)
            .saturating_mul(4);
        let gdn_total =
            (self.gdn_layer_count() as u64).saturating_mul(gdn_state.saturating_add(gdn_hist).saturating_add(gdn_pend));
        mtp.saturating_add(gdn_total)
    }
}

fn check_dense_dim_range(val: Option<i64>, name: &str) -> Result<(), String> {
    match val {
        Some(v) if (1..=MAX_DENSE_INT).contains(&v) => Ok(()),
        _ => Err(format!("qwen4 dense derived dimension overflow or non-positive: {name}")),
    }
}

fn require_dense_int(cfg: &Dict, key: &str, default: i64) -> Result<i64, String> {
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

/// Parse and fail-closed validate a Qwen4 dense (qwen4 / qwen4_text) config.json.
pub fn qwen4_dense_config(checkpoint: &Path) -> Result<Qwen4DenseConfig, String> {
    let config = config_of_type(checkpoint, &QWEN4_DENSE_MODEL_TYPES, "a qwen4 dense")?;
    let text = text_config(&config, LABEL)?;
    expect_name(text, "model_type", &QWEN4_DENSE_MODEL_TYPES, "unsupported qwen4 text model_type")?;
    refuse_moe_and_ple(&config)?;
    refuse_moe_and_ple(text)?;

    let mut parsed = read_trunk(text)?;
    check_trunk(&parsed)?;
    read_indexer(text, &mut parsed)?;
    check_rotary(text, &parsed)?;
    parsed.output_gate_type = output_gate_type(text)?;
    parsed.layer_types = layer_types(text, parsed.num_hidden_layers)?;
    check_widths(&parsed)?;
    let model_type = [text, &config].into_iter().find_map(|cfg| cfg.get("model_type").and_then(Value::as_str));
    parsed.model_type = model_type.unwrap_or_default().to_string();
    Ok(parsed)
}

fn refuse_moe_and_ple(scope: &Dict) -> Result<(), String> {
    if let Some(experts) = scope.get("num_experts").filter(|v| !v.is_null()) {
        if !matches!(experts, Value::Int(0)) {
            return Err(format!("qwen4 dense forbids num_experts={experts:?}"));
        }
    }
    if let Some(ple) = scope.get("ple_layer_ids").filter(|v| !v.is_null()) {
        if !matches!(ple, Value::List(l) if l.is_empty()) {
            return Err(format!("qwen4 dense forbids ple_layer_ids={ple:?}"));
        }
    }
    Ok(())
}

/// The trunk fields. The indexer, gate and layer fields stay empty: their checks come after check_trunk.
fn read_trunk(text: &Dict) -> Result<Qwen4DenseConfig, String> {
    let int = |key: &str, default: i64| require_dense_int(text, key, default);
    Ok(Qwen4DenseConfig {
        model_type: String::new(),
        vocab_size: int("vocab_size", 248320)?,
        hidden_size: int("hidden_size", QWEN4_HIDDEN_SIZE)?,
        num_hidden_layers: int("num_hidden_layers", 40)?,
        intermediate_size: int("intermediate_size", QWEN4_DENSE_INTERMEDIATE_SIZE)?,
        hc_count: int("hc_count", 4)?,
        hc_lowrank: int("hc_lowrank", 320)?,
        num_attention_heads: int("num_attention_heads", 16)?,
        num_key_value_heads: int("num_key_value_heads", 2)?,
        head_dim: int("head_dim", 256)?,
        linear_num_key_heads: int("linear_num_key_heads", 16)?,
        linear_num_value_heads: int("linear_num_value_heads", 32)?,
        linear_key_head_dim: int("linear_key_head_dim", 128)?,
        linear_value_head_dim: int("linear_value_head_dim", 128)?,
        linear_conv_kernel_dim: int("linear_conv_kernel_dim", 4)?,
        max_position_embeddings: int("max_position_embeddings", QWEN4_MAX_POSITION_EMBEDDINGS)?,
        indexer_n_heads: 0,
        indexer_kv_heads: 0,
        indexer_head_dim: 0,
        indexer_budget: 0,
        indexer_compress_ratio: 0,
        output_gate_type: String::new(),
        layer_types: vec![],
        has_ple: false,
    })
}

fn check_trunk(c: &Qwen4DenseConfig) -> Result<(), String> {
    let dense_size = |name: &str, value: i64| {
        if (1..=MAX_DENSE_INT).contains(&value) {
            return Ok(());
        }
        Err(format!("qwen4 dense requires {name} in [1, {MAX_DENSE_INT}], got {value}"))
    };
    dense_size("vocab_size", c.vocab_size)?;
    dense_size("hidden_size", c.hidden_size)?;
    if !(1..=1024).contains(&c.num_hidden_layers) {
        return Err(format!("qwen4 dense requires num_hidden_layers in [1, 1024], got {}", c.num_hidden_layers));
    }
    dense_size("intermediate_size", c.intermediate_size)?;
    if c.hc_count <= 1 {
        return Err(format!("qwen4 dense requires hc_count > 1, got {}", c.hc_count));
    }
    dense_size("hc_lowrank", c.hc_lowrank)?;
    let (heads, kv_heads) = (c.num_attention_heads, c.num_key_value_heads);
    if heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 {
        return Err(format!(
            "qwen4 dense requires positive num_attention_heads divisible by num_key_value_heads, got {heads}/{kv_heads}"
        ));
    }
    if c.head_dim <= 0 {
        return Err(format!("qwen4 dense requires head_dim > 0, got {}", c.head_dim));
    }
    let (key_heads, value_heads) = (c.linear_num_key_heads, c.linear_num_value_heads);
    if key_heads <= 0
        || value_heads <= 0
        || value_heads % key_heads != 0
        || c.linear_key_head_dim <= 0
        || c.linear_value_head_dim <= 0
    {
        return Err(format!(
            "qwen4 dense requires positive linear_num_value_heads divisible by linear_num_key_heads, got {value_heads}/{key_heads}"
        ));
    }
    if c.linear_conv_kernel_dim <= 0 {
        return Err(format!("qwen4 dense requires linear_conv_kernel_dim > 0, got {}", c.linear_conv_kernel_dim));
    }
    if c.max_position_embeddings <= 0 {
        return Err(format!("qwen4 dense requires max_position_embeddings > 0, got {}", c.max_position_embeddings));
    }
    Ok(())
}

fn read_indexer(text: &Dict, c: &mut Qwen4DenseConfig) -> Result<(), String> {
    c.indexer_n_heads = require_dense_int(text, "indexer_n_heads", 16)?;
    c.indexer_kv_heads = require_dense_int(text, "indexer_kv_heads", 1)?;
    c.indexer_head_dim = require_dense_int(text, "indexer_head_dim", 256)?;
    c.indexer_budget = require_dense_int(text, "indexer_budget", 2048)?;
    c.indexer_compress_ratio = require_dense_int(text, "indexer_compress_ratio", 4)?;
    if c.indexer_kv_heads != 1 {
        return Err(format!("qwen4 dense requires indexer_kv_heads=1, got {}", c.indexer_kv_heads));
    }
    if c.indexer_n_heads <= 0 || c.indexer_head_dim <= 0 || c.indexer_budget <= 0 || c.indexer_compress_ratio <= 0 {
        return Err("qwen4 dense QSA indexer fields must be positive".into());
    }
    if c.indexer_budget % c.indexer_compress_ratio != 0 {
        return Err("qwen4 dense requires indexer_budget divisible by indexer_compress_ratio".into());
    }
    Ok(())
}

/// rope_theta and partial_rotary_factor, from rope_parameters or the text config, and the rotary width they give.
fn check_rotary(text: &Dict, c: &Qwen4DenseConfig) -> Result<(), String> {
    let rope = match text.get("rope_parameters") {
        None | Some(Value::Null) => None,
        Some(Value::Dict(d)) => Some(d),
        Some(_) => return Err("qwen4 dense rope_parameters must be an object or null".into()),
    };
    let field = |key: &str| rope.and_then(|d| d.get(key)).or_else(|| text.get(key));
    let theta_fault = |got: &dyn std::fmt::Debug| {
        Err(format!("qwen4 dense requires finite rope_theta in (0, float32_max], got {got:?}"))
    };
    let theta = match field("rope_theta") {
        None => 10_000_000.0,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Big(s)) => s.parse::<f64>().unwrap_or(f64::INFINITY),
        Some(Value::Float(f)) => *f,
        Some(other) => return theta_fault(other),
    };
    if !theta.is_finite() || theta <= 0.0 || theta > MAX_FLOAT32 {
        return theta_fault(&theta);
    }
    let factor_fault =
        |got: &dyn std::fmt::Debug| Err(format!("qwen4 dense requires partial_rotary_factor in (0, 1], got {got:?}"));
    let factor = match field("partial_rotary_factor") {
        None => 0.25,
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Float(f)) => *f,
        Some(other) => return factor_fault(other),
    };
    if !factor.is_finite() || factor <= 0.0 || factor > 1.0 {
        return factor_fault(&factor);
    }
    let rotary_dim = ((c.head_dim as f64) * factor).floor() as i64;
    if rotary_dim <= 0 || rotary_dim % 2 != 0 || rotary_dim > c.head_dim || rotary_dim > c.indexer_head_dim {
        return Err(format!(
            "qwen4 dense requires positive even rotary_dim <= head_dim and indexer_head_dim, got {rotary_dim}"
        ));
    }
    Ok(())
}

/// output_gate_type, or hidden_act when the config has none.
fn output_gate_type(text: &Dict) -> Result<String, String> {
    let hidden_act = match text.get("hidden_act") {
        None => "silu",
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => return Err(format!("qwen4 dense hidden_act must be a string, got {}", value_type_name(other))),
    };
    let gate = match text.get("output_gate_type") {
        None | Some(Value::Null) => hidden_act,
        Some(Value::Str(s)) => s.as_str(),
        Some(other) => return Err(format!("unsupported qwen4 dense output_gate_type: {other:?}")),
    };
    if gate != "sigmoid" && gate != "silu" {
        return Err(format!("unsupported qwen4 dense output_gate_type: {gate:?}"));
    }
    Ok(gate.to_string())
}

/// layer_types with one name for each attention kind, or the pattern of full_attention_interval.
fn layer_types(text: &Dict, num_layers: i64) -> Result<Vec<String>, String> {
    match text.get("layer_types") {
        None | Some(Value::Null) => {
            let interval = require_dense_int(text, "full_attention_interval", 4)?;
            if interval <= 0 {
                return Err("qwen4 dense full_attention_interval must be positive".into());
            }
            let name = |i: i64| if (i + 1) % interval == 0 { "indexed_attention" } else { "linear_attention" };
            Ok((0..num_layers).map(|i| name(i).to_string()).collect())
        }
        Some(Value::List(layers)) if layers.len() == num_layers as usize => layers
            .iter()
            .map(|entry| match entry.as_str() {
                Some("linear_attention") => Ok("linear_attention".to_string()),
                Some("indexed_attention" | "full_attention") => Ok("indexed_attention".to_string()),
                _ => Err(format!("unsupported qwen4 dense layer_types entry: {entry:?}")),
            })
            .collect(),
        Some(_) => Err("qwen4 dense layer_types must be a list of length num_hidden_layers".into()),
    }
}

/// The products that the C++ config holds in 32-bit widths.
fn check_widths(c: &Qwen4DenseConfig) -> Result<(), String> {
    let gdn_key = c.linear_num_key_heads.checked_mul(c.linear_key_head_dim);
    let gdn_value = c.linear_num_value_heads.checked_mul(c.linear_value_head_dim);
    let gdn_qkv = gdn_key.and_then(|k| k.checked_mul(2)).and_then(|k2| gdn_value.and_then(|v| k2.checked_add(v)));
    let index_heads = c.indexer_n_heads.checked_add(c.indexer_kv_heads);
    for (width, name) in [
        (c.hc_count.checked_mul(c.hidden_size), "Wide"),
        (gdn_key, "GdnKeyWidth"),
        (gdn_value, "GdnValueWidth"),
        (gdn_qkv, "GdnQkvWidth"),
        (c.num_attention_heads.checked_mul(2).and_then(|h| h.checked_mul(c.head_dim)), "QsaQWidth"),
        (c.num_key_value_heads.checked_mul(c.head_dim), "QsaKvWidth"),
        (index_heads.and_then(|h| h.checked_mul(c.indexer_head_dim)), "QsaIdxWidth"),
        (c.num_attention_heads.checked_mul(c.head_dim), "QsaOutWidth"),
    ] {
        check_dense_dim_range(width, name)?;
    }
    Ok(())
}
