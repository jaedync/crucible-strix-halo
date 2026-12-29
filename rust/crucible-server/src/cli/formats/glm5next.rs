//! GLM-5.3-Flash (glm5_next): constants, detection and the validated config.
use super::json::{config_of_type, eos_token_ids, expect_name, read_json, require_int, text_config, value_type_name};
use crucible_chat::{Dict, Value};
use std::path::Path;

const LABEL: &str = "glm5_next";
/// MLA rows of the C++ Glm5NextKvSegTables.
const MAX_MLA_LAYERS: i64 = 32;

pub const GLM5NEXT_MODEL_TYPE: &str = "glm5_next";
pub const GLM5NEXT_TEXT_MODEL_TYPE: &str = "glm5_next_text";
pub const GLM5NEXT_VISION_MODEL_TYPE: &str = "glm5_next_vision";
pub const GLM5NEXT_ENGINE_NAME: &str = "crucible-glm5next";
pub const GLM5NEXT_MODEL_NAME: &str = "glm-5.3-flash";
pub const GLM5NEXT_HIDDEN_SIZE: i64 = 4096;
pub const GLM5NEXT_NUM_LAYERS: i64 = 45;
pub const GLM5NEXT_KDA_LAYERS: i64 = 34;
pub const GLM5NEXT_MLA_LAYERS: i64 = 11;
pub const GLM5NEXT_KDA_HEADS: i64 = 64;
pub const GLM5NEXT_KDA_HEAD_DIM: i64 = 128;
pub const GLM5NEXT_KDA_CONV_KERNEL: i64 = 4;
pub const GLM5NEXT_KV_LORA_RANK: i64 = 512;
pub const GLM5NEXT_INDEX_HEAD_DIM: i64 = 128;
pub const GLM5NEXT_INDEX_KPOOL: i64 = 4;
pub const GLM5NEXT_MAX_POSITION_EMBEDDINGS: i64 = 1_048_576;

/// Validated `glm5_next_vision` vision tower geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm5NextVisionConfig {
    pub depth: i64,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_heads: i64,
    pub image_size: i64,
    pub patch_size: i64,
    pub in_channels: i64,
    pub temporal_patch_size: i64,
    pub spatial_merge_size: i64,
    pub out_hidden_size: i64,
    pub projection_intermediate_size: i64,
}

/// Validated GLM-5.3-Flash (`glm5_next`) config.json fields used by CLI discovery and 128 GB UMA memory fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Glm5NextConfig {
    pub hidden_size: i64,
    pub num_hidden_layers: i64,
    pub num_attention_heads: i64,
    pub qk_head_dim: i64,
    pub v_head_dim: i64,
    pub intermediate_size: i64,
    pub moe_intermediate_size: i64,
    pub max_kda_rank: i64,
    pub num_kda_layers: i64,
    pub num_mla_layers: i64,
    pub first_k_dense_replace: i64,
    pub kda_num_heads: i64,
    pub kda_head_dim: i64,
    pub kda_short_conv_kernel: i64,
    pub kv_lora_rank: i64,
    pub q_lora_rank: i64,
    pub index_n_heads: i64,
    pub index_head_dim: i64,
    pub index_kpool: i64,
    pub index_kpool_compress: bool,
    pub index_kpool_always_select_tail: bool,
    pub index_topk: i64,
    pub index_share_for_mtp_iteration: bool,
    pub hc_mult: i64,
    pub hc_sinkhorn_iters: i64,
    pub n_routed_experts: i64,
    pub num_experts_per_tok: i64,
    pub n_shared_experts: i64,
    pub num_nextn_predict_layers: i64,
    pub max_position_embeddings: i64,
    pub vocab_size: i64,
    pub eos_token_ids: Vec<i64>,
    pub vision: Option<Glm5NextVisionConfig>,
}

impl Glm5NextConfig {
    /// Canonical GLM-5.3-Flash geometry (`turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw`).
    pub fn flash_53(with_vision: bool) -> Self {
        Glm5NextConfig {
            hidden_size: GLM5NEXT_HIDDEN_SIZE,
            num_hidden_layers: GLM5NEXT_NUM_LAYERS,
            num_attention_heads: 64,
            qk_head_dim: 256,
            v_head_dim: 256,
            intermediate_size: 12288,
            moe_intermediate_size: 2048,
            max_kda_rank: 128,
            num_kda_layers: GLM5NEXT_KDA_LAYERS,
            num_mla_layers: GLM5NEXT_MLA_LAYERS,
            first_k_dense_replace: 3,
            kda_num_heads: GLM5NEXT_KDA_HEADS,
            kda_head_dim: GLM5NEXT_KDA_HEAD_DIM,
            kda_short_conv_kernel: GLM5NEXT_KDA_CONV_KERNEL,
            kv_lora_rank: GLM5NEXT_KV_LORA_RANK,
            q_lora_rank: 1536,
            index_n_heads: 32,
            index_head_dim: GLM5NEXT_INDEX_HEAD_DIM,
            index_kpool: GLM5NEXT_INDEX_KPOOL,
            index_kpool_compress: true,
            index_kpool_always_select_tail: true,
            index_topk: 2048,
            index_share_for_mtp_iteration: true,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            n_routed_experts: 288,
            num_experts_per_tok: 8,
            n_shared_experts: 1,
            num_nextn_predict_layers: 1,
            max_position_embeddings: GLM5NEXT_MAX_POSITION_EMBEDDINGS,
            vocab_size: 154_880,
            eos_token_ids: vec![154_820, 154_827, 154_829],
            vision: with_vision.then_some(Glm5NextVisionConfig {
                depth: 24,
                hidden_size: 1024,
                intermediate_size: 4096,
                num_heads: 16,
                image_size: 448,
                patch_size: 14,
                in_channels: 3,
                temporal_patch_size: 2,
                spatial_merge_size: 2,
                out_hidden_size: 4096,
                projection_intermediate_size: 10240,
            }),
        }
    }
}

/// is_glm5next: config.json names top-level model_type `"glm5_next"` or `"glm5_next_text"`.
pub fn is_glm5next(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    matches!(config.get("model_type").and_then(Value::as_str), Some(GLM5NEXT_MODEL_TYPE | GLM5NEXT_TEXT_MODEL_TYPE))
}

fn require_bool(cfg: &Dict, key: &str, default: bool) -> Result<bool, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Bool(b) => Ok(*b),
        other => Err(format!("glm5_next field {key} must be a bool, got {}", value_type_name(other))),
    }
}

/// Parse and fail-closed validate a GLM-5.3-Flash (`glm5_next`) config.json for CLI startup and 128 GB UMA memory fit.
pub fn glm5next_config(checkpoint: &Path) -> Result<Glm5NextConfig, String> {
    let config = config_of_type(checkpoint, &[GLM5NEXT_MODEL_TYPE, GLM5NEXT_TEXT_MODEL_TYPE], "a glm5_next")?;
    let text = text_config(&config, LABEL)?;
    let names = [GLM5NEXT_TEXT_MODEL_TYPE, GLM5NEXT_MODEL_TYPE];
    expect_name(text, "model_type", &names, "unsupported glm5_next text model_type")?;

    let mut parsed = read_core(text)?;
    expect_name(text, "hidden_act", &["silu"], "glm5_next unsupported hidden_act")?;
    expect_name(text, "scoring_func", &["sigmoid"], "glm5_next unsupported scoring_func")?;
    expect_name(text, "topk_method", &["noaux_tc"], "glm5_next unsupported topk_method")?;
    read_attention_layers(text, &mut parsed)?;
    check_indexer_types(text, parsed.num_hidden_layers)?;
    check_mlp_layer_types(text, &parsed)?;
    parsed.eos_token_ids = eos_token_ids(&config, text, LABEL, parsed.vocab_size, &[154_820, 154_827, 154_829])?;
    check_quantization(&config)?;
    parsed.vision = read_vision(&config, parsed.hidden_size)?;
    Ok(parsed)
}

/// Text fields that the checks need and the config does not keep.
struct UnkeptFields {
    qk_nope_head_dim: i64,
    qk_rope_head_dim: i64,
    mla_use_nope: bool,
    mhc: bool,
}

/// The checked scalar fields. The layer counts, KDA sizes, EOS IDs and the vision tower stay empty: their checks come
/// later.
fn read_core(text: &Dict) -> Result<Glm5NextConfig, String> {
    let int = |key: &str, default: i64| require_int(text, LABEL, key, default);
    let flag = |key: &str| require_bool(text, key, true);
    let hidden_size = int("hidden_size", GLM5NEXT_HIDDEN_SIZE)?;
    let num_hidden_layers = int("num_hidden_layers", GLM5NEXT_NUM_LAYERS)?;
    let first_k_dense_replace = int("first_k_dense_replace", 3)?;
    let kv_lora_rank = int("kv_lora_rank", GLM5NEXT_KV_LORA_RANK)?;
    let q_lora_rank = int("q_lora_rank", 1536)?;
    let num_attention_heads = int("num_attention_heads", 64)?;
    let v_head_dim = int("v_head_dim", 256)?;
    let intermediate_size = int("intermediate_size", 12288)?;
    let moe_intermediate_size = int("moe_intermediate_size", 2048)?;
    let qk_head_dim = int("qk_head_dim", 256)?;
    if num_attention_heads == 0
        || v_head_dim == 0
        || intermediate_size == 0
        || num_attention_heads.checked_mul(v_head_dim).is_none_or(|w| w > i32::MAX as i64)
        || num_attention_heads.checked_mul(qk_head_dim).is_none_or(|w| w > i32::MAX as i64)
    {
        return Err("glm5_next invalid workspace dimensions".into());
    }
    let qk_nope_head_dim = int("qk_nope_head_dim", 256)?;
    let qk_rope_head_dim = int("qk_rope_head_dim", 0)?;
    let mla_use_nope = flag("mla_use_nope")?;
    let index_n_heads = int("index_n_heads", 32)?;
    let index_head_dim = int("index_head_dim", GLM5NEXT_INDEX_HEAD_DIM)?;
    let index_kpool = int("index_kpool", GLM5NEXT_INDEX_KPOOL)?;
    let index_kpool_compress = flag("index_kpool_compress")?;
    let index_kpool_always_select_tail = flag("index_kpool_always_select_tail")?;
    let index_topk = int("index_topk", 2048)?;
    let index_share_for_mtp_iteration = flag("index_share_for_mtp_iteration")?;
    let mhc = flag("mhc")?;
    let parsed = Glm5NextConfig {
        hidden_size,
        num_hidden_layers,
        num_attention_heads,
        qk_head_dim,
        v_head_dim,
        intermediate_size,
        moe_intermediate_size,
        max_kda_rank: 128,
        num_kda_layers: 0,
        num_mla_layers: 0,
        first_k_dense_replace,
        kda_num_heads: 0,
        kda_head_dim: 0,
        kda_short_conv_kernel: 0,
        kv_lora_rank,
        q_lora_rank,
        index_n_heads,
        index_head_dim,
        index_kpool,
        index_kpool_compress,
        index_kpool_always_select_tail,
        index_topk,
        index_share_for_mtp_iteration,
        hc_mult: int("hc_mult", if mhc { 4 } else { 1 })?,
        hc_sinkhorn_iters: int("hc_sinkhorn_iters", 20)?,
        n_routed_experts: int("n_routed_experts", 288)?,
        num_experts_per_tok: int("num_experts_per_tok", 8)?,
        n_shared_experts: int("n_shared_experts", 1)?,
        num_nextn_predict_layers: int("num_nextn_predict_layers", 1)?,
        max_position_embeddings: int("max_position_embeddings", GLM5NEXT_MAX_POSITION_EMBEDDINGS)?,
        vocab_size: int("vocab_size", 154_880)?,
        eos_token_ids: vec![],
        vision: None,
    };
    check_core(&parsed, &UnkeptFields { qk_nope_head_dim, qk_rope_head_dim, mla_use_nope, mhc })?;
    Ok(parsed)
}

fn check_core(c: &Glm5NextConfig, unkept: &UnkeptFields) -> Result<(), String> {
    let UnkeptFields { qk_nope_head_dim, qk_rope_head_dim, mla_use_nope, mhc } = *unkept;
    let (num_layers, first_dense) = (c.num_hidden_layers, c.first_k_dense_replace);
    if c.hidden_size <= 0
        || c.hidden_size > i32::MAX as i64 / 2
        || !(1..=1024).contains(&num_layers)
        || c.vocab_size <= 0
    {
        return Err("glm5_next text_config core dimensions must be positive".into());
    }
    if first_dense < 0 || first_dense > num_layers {
        return Err(format!("glm5_next first_k_dense_replace ({first_dense}) out of range for {num_layers} layers"));
    }
    if c.kv_lora_rank <= 0
        || c.q_lora_rank <= 0
        || c.qk_head_dim <= 0
        || qk_nope_head_dim + qk_rope_head_dim != c.qk_head_dim
    {
        return Err("glm5_next invalid MLA dimensions".into());
    }
    if !mla_use_nope || qk_rope_head_dim != 0 {
        return Err(format!(
            "glm5_next requires mla_use_nope=true and qk_rope_head_dim=0, got mla_use_nope={mla_use_nope} qk_rope_head_dim={qk_rope_head_dim}"
        ));
    }
    // Compressed groups must fit entirely inside one paged KV block.
    if !(1..=64).contains(&c.index_kpool) || 64 % c.index_kpool != 0 {
        return Err(format!("glm5_next index_kpool must divide 64, got {}", c.index_kpool));
    }
    if c.index_n_heads <= 0
        || c.index_head_dim <= 0
        || c.index_head_dim % 2 != 0
        || c.index_n_heads.checked_mul(c.index_head_dim).is_none_or(|w| w > i32::MAX as i64)
        || c.index_topk <= 0
        || c.index_topk > i32::MAX as i64 - 67
        || c.index_topk % c.index_kpool != 0
    {
        return Err("glm5_next invalid DSA indexer dimensions".into());
    }
    if mhc {
        if !(2..=16).contains(&c.hc_mult)
            || !(1..=256).contains(&c.hc_sinkhorn_iters)
            || c.hc_mult.checked_mul(c.hidden_size).is_none_or(|w| w > i32::MAX as i64)
        {
            return Err("glm5_next invalid mHC configuration".into());
        }
    } else if c.hc_mult != 1 {
        return Err(format!("glm5_next requires hc_mult=1 when mhc=false, got {}", c.hc_mult));
    }
    let max_pos = c.max_position_embeddings;
    if max_pos <= 0 || max_pos > GLM5NEXT_MAX_POSITION_EMBEDDINGS {
        return Err(format!(
            "glm5_next max_position_embeddings must be in [1, {GLM5NEXT_MAX_POSITION_EMBEDDINGS}], got {max_pos}"
        ));
    }
    // Glm5NextKvSegTables has four draft rows.
    if !(0..=4).contains(&c.num_nextn_predict_layers) {
        return Err(format!("glm5_next num_nextn_predict_layers must be in 0..=4, got {}", c.num_nextn_predict_layers));
    }
    if first_dense < num_layers
        && (c.n_routed_experts <= 0
            || c.num_experts_per_tok <= 0
            || c.num_experts_per_tok > c.n_routed_experts
            || c.moe_intermediate_size <= 0
            || c.n_shared_experts.checked_mul(c.moe_intermediate_size).is_none_or(|w| w > i32::MAX as i64))
    {
        return Err("glm5_next invalid MoE expert counts".into());
    }
    Ok(())
}

/// The KDA sizes of linear_attn_config, and the KDA and MLA layer counts of layer_types. The layer lists of
/// linear_attn_config must agree with layer_types.
fn read_attention_layers(text: &Dict, c: &mut Glm5NextConfig) -> Result<(), String> {
    let empty = Dict::new();
    let linear = match text.get("linear_attn_config") {
        None | Some(Value::Null) => &empty,
        Some(Value::Dict(linear)) => linear,
        Some(_) => return Err("glm5_next linear_attn_config must be an object or null".into()),
    };
    c.kda_num_heads = require_int(linear, LABEL, "num_heads", GLM5NEXT_KDA_HEADS)?;
    c.kda_head_dim = require_int(linear, LABEL, "head_dim", GLM5NEXT_KDA_HEAD_DIM)?;
    c.kda_short_conv_kernel = require_int(linear, LABEL, "short_conv_kernel_size", GLM5NEXT_KDA_CONV_KERNEL)?;
    if c.kda_num_heads <= 0
        || c.kda_head_dim <= 0
        || !(1..=32).contains(&c.kda_short_conv_kernel)
        || c.kda_num_heads
            .checked_mul(c.kda_head_dim)
            .and_then(|kw| kw.checked_mul(3))
            .is_none_or(|qkv| qkv > i32::MAX as i64)
    {
        return Err("glm5_next invalid linear_attn_config dimensions".into());
    }
    let layer_is_mla = mla_layers(text, c.num_hidden_layers)?;
    c.num_mla_layers = layer_is_mla.iter().filter(|&&mla| mla).count() as i64;
    if c.num_mla_layers > MAX_MLA_LAYERS {
        return Err(format!("glm5_next supports at most {MAX_MLA_LAYERS} MLA layers, got {}", c.num_mla_layers));
    }
    c.num_kda_layers = c.num_hidden_layers - c.num_mla_layers;
    check_layer_list(linear, "kda_layers", &layer_is_mla, false)?;
    check_layer_list(linear, "full_attn_layers", &layer_is_mla, true)
}

/// One flag for each layer: true for MLA/DSA, false for KDA.
fn mla_layers(text: &Dict, num_layers: i64) -> Result<Vec<bool>, String> {
    match text.get("layer_types") {
        None | Some(Value::Null) => Ok((0..num_layers).map(|i| (i + 1) % 4 == 0).collect()),
        Some(Value::List(list)) if list.len() == num_layers as usize => list
            .iter()
            .map(|entry| match entry.as_str() {
                Some("linear_attention") => Ok(false),
                Some("deepseek_sparse_attention") => Ok(true),
                _ => Err(format!("glm5_next unsupported layer_types entry: {entry:?}")),
            })
            .collect(),
        Some(_) => Err("glm5_next layer_types must be a list of length num_hidden_layers".into()),
    }
}

/// An optional list of linear_attn_config names each layer of one kind exactly once.
fn check_layer_list(linear: &Dict, key: &str, layer_is_mla: &[bool], mla: bool) -> Result<(), String> {
    let Some(raw) = linear.get(key) else { return Ok(()) };
    let Value::List(items) = raw else {
        return Err(format!("glm5_next linear_attn_config.{key} must be a list"));
    };
    let mut seen = vec![false; layer_is_mla.len()];
    for entry in items {
        let Value::Int(idx) = entry else {
            return Err(format!("glm5_next linear_attn_config.{key} entries must be integers"));
        };
        if *idx < 0 || *idx >= layer_is_mla.len() as i64 {
            return Err(format!("glm5_next linear_attn_config.{key} index out of range: {idx}"));
        }
        if std::mem::replace(&mut seen[*idx as usize], true) {
            return Err(format!("glm5_next linear_attn_config.{key} duplicate index: {idx}"));
        }
        if layer_is_mla[*idx as usize] != mla {
            return Err(format!("glm5_next linear_attn_config.{key} disagrees with layer_types at {idx}"));
        }
    }
    if items.len() != layer_is_mla.iter().filter(|&&kind| kind == mla).count() {
        return Err(format!("glm5_next linear_attn_config.{key} count disagrees with layer_types"));
    }
    Ok(())
}

fn check_indexer_types(text: &Dict, num_layers: i64) -> Result<(), String> {
    match text.get("indexer_types") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::List(list)) if list.len() == num_layers as usize => {
            match list.iter().find(|entry| entry.as_str() != Some("full")) {
                Some(entry) => Err(format!("glm5_next unsupported indexer_types entry: {entry:?}")),
                None => Ok(()),
            }
        }
        Some(_) => Err("glm5_next indexer_types must be a list of length num_hidden_layers".into()),
    }
}

fn check_mlp_layer_types(text: &Dict, c: &Glm5NextConfig) -> Result<(), String> {
    let list = match text.get("mlp_layer_types") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::List(list)) if list.len() == c.num_hidden_layers as usize => list,
        Some(_) => return Err("glm5_next mlp_layer_types must be a list of length num_hidden_layers".into()),
    };
    for (i, entry) in list.iter().enumerate() {
        let is_dense = match entry.as_str() {
            Some("dense") => true,
            Some("sparse") => false,
            _ => return Err(format!("glm5_next unsupported mlp_layer_types entry: {entry:?}")),
        };
        if is_dense != ((i as i64) < c.first_k_dense_replace) {
            return Err("glm5_next mlp_layer_types disagrees with first_k_dense_replace".into());
        }
    }
    Ok(())
}

fn check_quantization(config: &Dict) -> Result<(), String> {
    let quant = match config.get("quantization_config") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Dict(quant)) => quant,
        Some(_) => return Err("glm5_next quantization_config must be an object or null".into()),
    };
    expect_name(quant, "quant_method", &["exl3", "fp8"], "glm5_next unsupported quant_method")?;
    if quant.get("quant_method").and_then(Value::as_str) != Some("exl3") {
        return Ok(());
    }
    expect_name(quant, "codebook", &["mul1"], "glm5_next unsupported EXL3 codebook")?;
    for key in ["head_bits", "vision_bits", "mtp_bits"] {
        let bits = require_int(quant, LABEL, key, 0)?;
        if !(0..=8).contains(&bits) {
            return Err(format!("glm5_next quantization_config.{key} out of range: {bits}"));
        }
    }
    Ok(())
}

fn read_vision(config: &Dict, hidden_size: i64) -> Result<Option<Glm5NextVisionConfig>, String> {
    let vc = match config.get("vision_config") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Dict(vc)) => vc,
        Some(_) => return Err("glm5_next vision_config must be an object or null".into()),
    };
    expect_name(vc, "model_type", &[GLM5NEXT_VISION_MODEL_TYPE], "glm5_next unsupported vision_config.model_type")?;
    expect_name(vc, "hidden_act", &["silu"], "glm5_next unsupported vision_config.hidden_act")?;
    let int = |key: &str, default: i64| require_int(vc, LABEL, key, default);
    let v = Glm5NextVisionConfig {
        depth: int("depth", 24)?,
        hidden_size: int("hidden_size", 1024)?,
        intermediate_size: int("intermediate_size", 4096)?,
        num_heads: int("num_heads", 16)?,
        image_size: int("image_size", 448)?,
        patch_size: int("patch_size", 14)?,
        in_channels: int("in_channels", 3)?,
        temporal_patch_size: int("temporal_patch_size", 2)?,
        spatial_merge_size: int("spatial_merge_size", 2)?,
        out_hidden_size: int("out_hidden_size", hidden_size)?,
        projection_intermediate_size: int("projection_intermediate_size", 10240)?,
    };
    let merged_ok = v
        .hidden_size
        .checked_mul(v.spatial_merge_size)
        .and_then(|w| w.checked_mul(v.spatial_merge_size))
        .is_some_and(|w| w <= i32::MAX as i64);
    let qkv_ok = v.hidden_size.checked_mul(3).is_some_and(|w| w <= i32::MAX as i64);
    let patch_ok = v
        .in_channels
        .checked_mul(v.temporal_patch_size)
        .and_then(|w| w.checked_mul(v.patch_size))
        .and_then(|w| w.checked_mul(v.patch_size))
        .is_some_and(|w| w <= i32::MAX as i64);
    if !(1..=256).contains(&v.depth)
        || v.hidden_size <= 0
        || v.intermediate_size <= 0
        || v.num_heads <= 0
        || v.hidden_size % v.num_heads != 0
        || (v.hidden_size / v.num_heads) % 4 != 0
        || v.image_size <= 0
        || v.patch_size <= 0
        || v.image_size % v.patch_size != 0
        || v.in_channels <= 0
        || v.temporal_patch_size <= 0
        || v.spatial_merge_size <= 0
        || (v.image_size / v.patch_size) % v.spatial_merge_size != 0
        || v.projection_intermediate_size <= 0
        || !merged_ok
        || !qkv_ok
        || !patch_ok
    {
        return Err("glm5_next invalid vision_config geometry".into());
    }
    if v.out_hidden_size != hidden_size {
        return Err(format!(
            "glm5_next vision_config.out_hidden_size ({}) must match hidden_size ({hidden_size})",
            v.out_hidden_size
        ));
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::TestDir;

    #[test]
    fn cru_h4_glm5next_config_rejects_overflowing_dimensions() {
        let dir = TestDir::new("cru-h4-glm5next");
        let bad_configs = [
            r#"{"model_type":"glm5_next","linear_attn_config":{"num_heads":2147483520,"head_dim":2147483520,"short_conv_kernel_size":2}}"#,
            r#"{"model_type":"glm5_next","linear_attn_config":{"num_heads":3074457345618258603,"head_dim":9223372036854775807,"short_conv_kernel_size":2}}"#,
            r#"{"model_type":"glm5_next","hidden_size":2147483520}"#,
            r#"{"model_type":"glm5_next","index_n_heads":2147483520,"index_head_dim":2147483520}"#,
            r#"{"model_type":"glm5_next","moe_intermediate_size":0}"#,
            r#"{"model_type":"glm5_next","n_shared_experts":100000,"moe_intermediate_size":100000}"#,
            r#"{"model_type":"glm5_next","vision_config":{"depth":257}}"#,
            r#"{"model_type":"glm5_next","vision_config":{"hidden_size":715827884,"num_heads":4,"image_size":448,"patch_size":14,"spatial_merge_size":1,"out_hidden_size":4096}}"#,
            r#"{"model_type":"glm5_next","vision_config":{"in_channels":2147483520}}"#,
        ];
        for cfg in bad_configs {
            dir.write("config.json", cfg);
            assert!(glm5next_config(&dir.0).is_err(), "expected Err for {cfg}");
        }
    }
}
