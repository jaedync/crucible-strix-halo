//! DeepSeek-V4.1-Flash (deepseek_v41): constants, detection and the validated config.
use super::json::{config_of_type, eos_token_ids, expect_name, read_json, require_int, text_config};
use crucible_chat::{Dict, Value};
use std::path::Path;

const LABEL: &str = "deepseek_v41";
/// KV source rows of the C++ Dsv41KvSegTables.
const MAX_KV_SOURCES: usize = 8;

pub const DEEPSEEKV41_MODEL_TYPE: &str = "deepseek_v41";
pub const DEEPSEEKV41_TEXT_MODEL_TYPE: &str = "deepseek_v41_text";
pub const DEEPSEEKV41_VISION_MODEL_TYPE: &str = "deepseek_v41_vision";
pub const DEEPSEEKV41_ENGINE_NAME: &str = "crucible-deepseekv41";
pub const DEEPSEEKV41_MODEL_NAME: &str = "deepseek-v4.1-flash";
pub const DEEPSEEKV41_HIDDEN_SIZE: i64 = 5120;
pub const DEEPSEEKV41_NUM_LAYERS: i64 = 40;
pub const DEEPSEEKV41_HEAD_DIM: i64 = 512;
pub const DEEPSEEKV41_INDEX_HEAD_DIM: i64 = 128;
pub const DEEPSEEKV41_SLIDING_WINDOW: i64 = 128;
pub const DEEPSEEKV41_MAX_POSITION_EMBEDDINGS: i64 = 1_048_576;
pub const DEEPSEEKV41_ENGRAM_MAX_NGRAM_SIZE: i64 = 4;
pub const DEEPSEEKV41_ENGRAM_N_HEADS: i64 = 8;
pub const DEEPSEEKV41_ENGRAM_HEAD_DIM: i64 = 256;

/// Validated `deepseek_v41_vision` vision tower geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepseekV41VisionConfig {
    pub num_hidden_layers: i64,
    pub hidden_size: i64,
    pub num_attention_heads: i64,
    pub intermediate_size: i64,
    pub patch_size: i64,
    pub downsample_ratio: i64,
    pub max_image_tokens: i64,
    pub min_pixels: i64,
}

impl DeepseekV41VisionConfig {
    /// Canonical DeepSeek-V4.1-Flash vision tower (`deepseek-ai/DeepSeek-V4.1-Flash-1214`).
    pub fn flash_41() -> Self {
        DeepseekV41VisionConfig {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: crate::vision::DEEPSEEKV41_PATCH,
            downsample_ratio: crate::vision::DEEPSEEKV41_DOWNSAMPLE,
            max_image_tokens: crate::vision::DEEPSEEKV41_MAX_IMAGE_TOKENS,
            min_pixels: crate::vision::DEEPSEEKV41_MIN_PIXELS,
        }
    }

    pub fn patch_dim(&self) -> u64 {
        3u64.saturating_mul(self.patch_size.max(0) as u64).saturating_mul(self.patch_size.max(0) as u64)
    }

    pub fn aligner_in_dim(&self) -> u64 {
        (self.hidden_size.max(0) as u64)
            .saturating_mul(self.downsample_ratio.max(0) as u64)
            .saturating_mul(self.downsample_ratio.max(0) as u64)
    }

    pub fn max_vit_patches(&self) -> u64 {
        if self.max_image_tokens < 4 || self.downsample_ratio <= 0 {
            return 0;
        }
        ((self.max_image_tokens - 3) as u64)
            .saturating_mul(self.downsample_ratio as u64)
            .saturating_mul(self.downsample_ratio as u64)
    }
}

/// Validated DeepSeek-V4.1-Flash (`deepseek_v41`) config.json fields used by CLI discovery and 128 GiB UMA memory fit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeepseekV41Config {
    pub hidden_size: i64,
    pub num_hidden_layers: i64,
    pub num_attention_heads: i64,
    pub head_dim: i64,
    pub q_lora_rank: i64,
    pub o_lora_rank: i64,
    pub o_groups: i64,
    pub qk_rope_head_dim: i64,
    pub sliding_window: i64,
    pub index_n_heads: i64,
    pub index_head_dim: i64,
    pub index_topk: i64,
    pub candidate_topk_blocks: i64,
    pub candidate_block_size: i64,
    pub hc_mult: i64,
    pub hc_sinkhorn_iters: i64,
    pub n_routed_experts: i64,
    pub num_experts_per_tok: i64,
    pub n_shared_experts: i64,
    pub moe_intermediate_size: i64,
    pub num_nextn_predict_layers: i64,
    pub max_position_embeddings: i64,
    pub vocab_size: i64,
    pub compress_ratios: Vec<i64>,
    pub kv_source_layer_ids: Vec<i64>,
    pub engram_layer_ids: Vec<i64>,
    pub engram_max_ngram_size: i64,
    pub engram_n_heads: i64,
    pub engram_head_dim: i64,
    pub engram_compressed_vocab_size: i64,
    pub eos_token_ids: Vec<i64>,
    pub image_token_id: i64,
    pub has_vision: bool,
    pub vision: Option<DeepseekV41VisionConfig>,
}

impl DeepseekV41Config {
    /// Canonical DeepSeek-V4.1-Flash geometry (`deepseek-ai/DeepSeek-V4.1-Flash-1214` / `1017-exl3@1.68bpw`).
    pub fn flash_41(with_vision: bool) -> Self {
        let mut compress_ratios = vec![0i64; 43];
        for r in &mut compress_ratios[2..20] {
            *r = 2;
        }
        for r in &mut compress_ratios[20..40] {
            *r = 1;
        }
        DeepseekV41Config {
            hidden_size: DEEPSEEKV41_HIDDEN_SIZE,
            num_hidden_layers: DEEPSEEKV41_NUM_LAYERS,
            num_attention_heads: 64,
            head_dim: DEEPSEEKV41_HEAD_DIM,
            q_lora_rank: 1280,
            o_lora_rank: 1024,
            o_groups: 8,
            qk_rope_head_dim: 64,
            sliding_window: DEEPSEEKV41_SLIDING_WINDOW,
            index_n_heads: 32,
            index_head_dim: DEEPSEEKV41_INDEX_HEAD_DIM,
            index_topk: 512,
            candidate_topk_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            n_routed_experts: 384,
            num_experts_per_tok: 6,
            n_shared_experts: 1,
            moe_intermediate_size: 2304,
            num_nextn_predict_layers: 3,
            max_position_embeddings: DEEPSEEKV41_MAX_POSITION_EMBEDDINGS,
            vocab_size: 129_280,
            compress_ratios,
            kv_source_layer_ids: vec![2, 8, 14, 20],
            engram_layer_ids: vec![1, 14],
            engram_max_ngram_size: DEEPSEEKV41_ENGRAM_MAX_NGRAM_SIZE,
            engram_n_heads: DEEPSEEKV41_ENGRAM_N_HEADS,
            engram_head_dim: DEEPSEEKV41_ENGRAM_HEAD_DIM,
            engram_compressed_vocab_size: 99_092,
            eos_token_ids: vec![1],
            image_token_id: crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64,
            has_vision: with_vision,
            vision: with_vision.then(DeepseekV41VisionConfig::flash_41),
        }
    }

    /// Vision family parameters for this checkpoint (production Flash 4.1 or custom synthetic test config).
    pub fn vision_family(&self) -> crate::vision::VisionFamily {
        let Some(v) = &self.vision else {
            return crate::vision::DEEPSEEKV41_VISION;
        };
        crate::vision::VisionFamily {
            layout: crate::vision::VisionLayout::DeepseekV41,
            start: self.image_token_id,
            pad: self.image_token_id,
            end: self.image_token_id,
            unit: v.patch_size,
            min_pixels: v.min_pixels,
            max_pixels: crate::vision::DEEPSEEKV41_MAX_PIXELS,
            row_end: true,
            downsample_ratio: v.downsample_ratio,
            per_image_max_tokens: v.max_image_tokens,
        }
    }

    pub fn compress_ratio(&self, layer_id: i64) -> i64 {
        if layer_id < 0 || (layer_id as usize) >= self.compress_ratios.len() {
            return 0;
        }
        self.compress_ratios[layer_id as usize]
    }

    /// Concatenated Engram embedding width per token matching `DeepseekV41Geometry::EngramConcatDim`.
    pub fn engram_concat_dim(&self) -> u64 {
        if self.engram_max_ngram_size > 1 && self.engram_n_heads > 0 && self.engram_head_dim > 0 {
            ((self.engram_max_ngram_size - 1) as u64)
                .saturating_mul(self.engram_n_heads as u64)
                .saturating_mul(self.engram_head_dim as u64)
        } else {
            0
        }
    }
}

/// is_deepseekv41: config.json names top-level model_type `"deepseek_v41"` or `"deepseek_v41_text"`.
pub fn is_deepseekv41(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    matches!(
        config.get("model_type").and_then(Value::as_str),
        Some(DEEPSEEKV41_MODEL_TYPE | DEEPSEEKV41_TEXT_MODEL_TYPE)
    )
}

fn int_list(cfg: &Dict, key: &str, default: Vec<i64>) -> Result<Vec<i64>, String> {
    match cfg.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::List(items)) => items
            .iter()
            .map(|entry| match entry {
                Value::Int(v) => Ok(*v),
                _ => Err(format!("deepseek_v41 field {key} entries must be integers")),
            })
            .collect(),
        Some(_) => Err(format!("deepseek_v41 field {key} must be a list of integers")),
    }
}

/// Parse and fail-closed validate a DeepSeek-V4.1-Flash (`deepseek_v41`) config.json for CLI startup and 128 GiB UMA fit.
pub fn deepseekv41_config(checkpoint: &Path) -> Result<DeepseekV41Config, String> {
    let names = [DEEPSEEKV41_MODEL_TYPE, DEEPSEEKV41_TEXT_MODEL_TYPE];
    let config = config_of_type(checkpoint, &names, "a deepseek_v41")?;
    let text = text_config(&config, LABEL)?;
    expect_name(text, "model_type", &names, "unsupported deepseek_v41 text model_type")?;

    let mut parsed = read_core(text)?;
    check_core(&parsed)?;
    expect_name(text, "scoring_func", &["sqrtsoftplus"], "deepseek_v41 unsupported scoring_func")?;
    expect_name(text, "topk_method", &["noaux_tc"], "deepseek_v41 unsupported topk_method")?;
    expect_name(text, "hidden_act", &["silu"], "deepseek_v41 unsupported hidden_act")?;
    parsed.compress_ratios = compress_ratios(text, &parsed)?;
    parsed.kv_source_layer_ids = kv_source_layers(text, &parsed)?;
    read_engram(text, &mut parsed)?;
    parsed.eos_token_ids = eos_token_ids(&config, text, LABEL, parsed.vocab_size, &[1])?;
    check_quantization(&config)?;
    parsed.image_token_id = image_token_id(&config, text, parsed.vocab_size)?;
    parsed.vision = read_vision(&config, &parsed)?;
    parsed.has_vision = parsed.vision.is_some();
    Ok(parsed)
}

/// The scalar text fields. The layer lists, Engram, token and vision fields stay empty: their checks come after
/// check_core.
fn read_core(text: &Dict) -> Result<DeepseekV41Config, String> {
    let int = |key: &str, default: i64| require_int(text, LABEL, key, default);
    Ok(DeepseekV41Config {
        hidden_size: int("hidden_size", DEEPSEEKV41_HIDDEN_SIZE)?,
        num_hidden_layers: int("num_hidden_layers", DEEPSEEKV41_NUM_LAYERS)?,
        num_attention_heads: int("num_attention_heads", 64)?,
        head_dim: int("head_dim", DEEPSEEKV41_HEAD_DIM)?,
        q_lora_rank: int("q_lora_rank", 1280)?,
        o_lora_rank: int("o_lora_rank", 1024)?,
        o_groups: int("o_groups", 8)?,
        qk_rope_head_dim: int("qk_rope_head_dim", 64)?,
        sliding_window: int("sliding_window", DEEPSEEKV41_SLIDING_WINDOW)?,
        index_n_heads: int("index_n_heads", 32)?,
        index_head_dim: int("index_head_dim", DEEPSEEKV41_INDEX_HEAD_DIM)?,
        index_topk: int("index_topk", 512)?,
        candidate_topk_blocks: int("candidate_topk_blocks", 2048)?,
        candidate_block_size: int("candidate_block_size", 8)?,
        hc_mult: int("hc_mult", 4)?,
        hc_sinkhorn_iters: int("hc_sinkhorn_iters", 20)?,
        n_routed_experts: int("n_routed_experts", 384)?,
        num_experts_per_tok: int("num_experts_per_tok", 6)?,
        n_shared_experts: int("n_shared_experts", 1)?,
        moe_intermediate_size: int("moe_intermediate_size", 2304)?,
        num_nextn_predict_layers: int("num_nextn_predict_layers", 3)?,
        max_position_embeddings: int("max_position_embeddings", DEEPSEEKV41_MAX_POSITION_EMBEDDINGS)?,
        vocab_size: int("vocab_size", 129_280)?,
        compress_ratios: vec![],
        kv_source_layer_ids: vec![],
        engram_layer_ids: vec![],
        engram_max_ngram_size: 0,
        engram_n_heads: 0,
        engram_head_dim: 0,
        engram_compressed_vocab_size: 0,
        eos_token_ids: vec![],
        image_token_id: 0,
        has_vision: false,
        vision: None,
    })
}

fn check_core(c: &DeepseekV41Config) -> Result<(), String> {
    if c.hidden_size <= 0
        || !(1..=1024).contains(&c.num_hidden_layers)
        || c.vocab_size <= 0
        || c.num_attention_heads <= 0
        || c.head_dim <= 0
        || c.head_dim % 32 != 0
        || c.q_lora_rank <= 0
        || c.o_lora_rank <= 0
        || c.o_groups <= 0
        || c.num_attention_heads % c.o_groups != 0
        || c.qk_rope_head_dim <= 0
        || c.qk_rope_head_dim % 2 != 0
        || c.qk_rope_head_dim > c.head_dim
        || c.sliding_window <= 0
    {
        return Err("deepseek_v41 invalid core attention dimensions".into());
    }
    if c.index_n_heads <= 0
        || c.index_head_dim <= 0
        || c.index_head_dim % 32 != 0
        || c.qk_rope_head_dim > c.index_head_dim
        || c.index_topk <= 0
        || c.candidate_topk_blocks <= 0
        || c.candidate_block_size <= 0
    {
        return Err("deepseek_v41 invalid sparse indexer dimensions".into());
    }
    if !(1..=16).contains(&c.hc_mult) || !(1..=256).contains(&c.hc_sinkhorn_iters) {
        return Err("deepseek_v41 invalid HC configuration".into());
    }
    if c.n_routed_experts <= 0
        || c.num_experts_per_tok <= 0
        || c.num_experts_per_tok > c.n_routed_experts
        || c.n_shared_experts < 0
        || c.moe_intermediate_size <= 0
    {
        return Err("deepseek_v41 invalid MoE configuration".into());
    }
    let max_pos = c.max_position_embeddings;
    if max_pos <= 0 || max_pos > DEEPSEEKV41_MAX_POSITION_EMBEDDINGS {
        return Err(format!("deepseek_v41 max_position_embeddings out of range: {max_pos}"));
    }
    if !(0..=8).contains(&c.num_nextn_predict_layers) {
        return Err(format!("deepseek_v41 num_nextn_predict_layers out of range: {}", c.num_nextn_predict_layers));
    }
    Ok(())
}

fn compress_ratios(text: &Dict, c: &DeepseekV41Config) -> Result<Vec<i64>, String> {
    let num_layers = c.num_hidden_layers;
    let default = if num_layers == DEEPSEEKV41_NUM_LAYERS {
        DeepseekV41Config::flash_41(false).compress_ratios
    } else {
        vec![0; num_layers as usize]
    };
    let ratios = int_list(text, "compress_ratios", default)?;
    let with_mtp = (num_layers + c.num_nextn_predict_layers) as usize;
    if ratios.len() != num_layers as usize && ratios.len() != with_mtp {
        return Err(
            "deepseek_v41 compress_ratios length must equal num_hidden_layers or num_hidden_layers + num_nextn_predict_layers"
                .into(),
        );
    }
    if let Some(ratio) = ratios.iter().find(|ratio| !(0..=16).contains(*ratio)) {
        return Err(format!("deepseek_v41 invalid compress_ratio: {ratio}"));
    }
    Ok(ratios)
}

fn is_increasing(ids: &[i64]) -> bool {
    ids.windows(2).all(|pair| pair[0] < pair[1])
}

/// kv_source_layer_ids, checked together with index_source_layer_ids and the compress ratios of c.
fn kv_source_layers(text: &Dict, c: &DeepseekV41Config) -> Result<Vec<i64>, String> {
    let (num_layers, ratios) = (c.num_hidden_layers, &c.compress_ratios);
    let default = if num_layers == DEEPSEEKV41_NUM_LAYERS { vec![2, 8, 14, 20] } else { vec![] };
    let sources = int_list(text, "kv_source_layer_ids", default)?;
    // Small uncompressed configs used for standalone expert accounting have no KV sources.
    if sources.len() > MAX_KV_SOURCES || (sources.is_empty() && ratios.iter().any(|&r| r > 0)) {
        return Err("deepseek_v41 kv_source_layer_ids must contain 1 to 8 layers".into());
    }
    if !is_increasing(&sources) {
        return Err("deepseek_v41 kv_source_layer_ids must be strictly increasing".into());
    }
    if text.contains_key("index_source_layer_ids") {
        let index = int_list(text, "index_source_layer_ids", vec![])?;
        if !is_increasing(&index)
            || index.iter().any(|&id| !(0..num_layers).contains(&id) || ratios[id as usize] == 0)
            || sources.iter().any(|id| !index.contains(id))
        {
            return Err(
                "deepseek_v41 index_source_layer_ids must be increasing compressed layers including all KV sources"
                    .into(),
            );
        }
    }
    for &lid in &sources {
        if lid < 0 || lid >= num_layers {
            return Err(format!("deepseek_v41 kv_source_layer_id out of range: {lid}"));
        }
        // Each page must contain whole groups.
        let ratio = ratios[lid as usize];
        if ratio == 0 || 64 % ratio != 0 {
            return Err(format!("deepseek_v41 kv_source_layer_id {lid} compress_ratio must divide 64, got {ratio}"));
        }
    }
    Ok(sources)
}

fn read_engram(text: &Dict, c: &mut DeepseekV41Config) -> Result<(), String> {
    let default = if c.num_hidden_layers == DEEPSEEKV41_NUM_LAYERS { vec![1, 14] } else { vec![] };
    let layers = int_list(text, "engram_layer_ids", default)?;
    for (i, lid) in layers.iter().enumerate() {
        if !(0..c.num_hidden_layers).contains(lid) {
            return Err(format!("deepseek_v41 engram_layer_id out of range: {lid}"));
        }
        if layers[..i].contains(lid) {
            return Err(format!("deepseek_v41 duplicate engram_layer_id: {lid}"));
        }
    }
    let int = |key: &str, default: i64| require_int(text, LABEL, key, default);
    let ngram = int("engram_max_ngram_size", DEEPSEEKV41_ENGRAM_MAX_NGRAM_SIZE)?;
    let heads = int("engram_n_heads", DEEPSEEKV41_ENGRAM_N_HEADS)?;
    let head_dim = int("engram_head_dim", DEEPSEEKV41_ENGRAM_HEAD_DIM)?;
    if !(1..=8).contains(&ngram) || !(0..=128).contains(&heads) || !(0..=4096).contains(&head_dim) {
        return Err("deepseek_v41 invalid engram geometry".into());
    }
    if !layers.is_empty() && (ngram <= 1 || heads <= 0) {
        return Err("deepseek_v41 engram_layer_ids requires engram_max_ngram_size > 1 and engram_n_heads > 0".into());
    }
    if ngram > 1 && heads > 0 && (head_dim <= 0 || head_dim % 32 != 0) {
        return Err(format!("deepseek_v41 invalid engram_head_dim: {head_dim}"));
    }
    let vocab = int("engram_compressed_vocab_size", 99_092)?;
    if vocab <= 0 {
        return Err(format!("deepseek_v41 engram_compressed_vocab_size out of range: {vocab}"));
    }
    c.engram_layer_ids = layers;
    c.engram_max_ngram_size = ngram;
    c.engram_n_heads = heads;
    c.engram_head_dim = head_dim;
    c.engram_compressed_vocab_size = vocab;
    Ok(())
}

fn check_quantization(config: &Dict) -> Result<(), String> {
    let quant = match config.get("quantization_config") {
        None | Some(Value::Null) => return Ok(()),
        Some(Value::Dict(quant)) => quant,
        Some(_) => return Err("deepseek_v41 quantization_config must be an object or null".into()),
    };
    expect_name(quant, "quant_method", &["exl3", "fp8"], "deepseek_v41 unsupported quant_method")?;
    if quant.get("quant_method").and_then(Value::as_str) != Some("exl3") {
        return Ok(());
    }
    expect_name(quant, "codebook", &["mul1"], "deepseek_v41 unsupported EXL3 codebook")?;
    for key in ["head_bits", "vision_bits", "mtp_bits"] {
        let bits = match quant.get(key) {
            None | Some(Value::Null) => 0.0,
            Some(Value::Int(v)) => *v as f64,
            Some(Value::Float(v)) if v.is_finite() => *v,
            Some(other) => return Err(format!("deepseek_v41 quantization_config.{key} invalid: {other:?}")),
        };
        if !(0.0..=16.0).contains(&bits) {
            return Err(format!("deepseek_v41 quantization_config.{key} out of range: {bits}"));
        }
    }
    Ok(())
}

fn image_token_id(config: &Dict, text: &Dict, vocab_size: i64) -> Result<i64, String> {
    match text.get("image_token_id").or_else(|| config.get("image_token_id")) {
        None | Some(Value::Null) => Ok(crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64),
        Some(Value::Int(id)) if *id >= 0 && *id < vocab_size => Ok(*id),
        Some(other) => Err(format!("deepseek_v41 invalid image_token_id: {other:?}")),
    }
}

fn read_vision(config: &Dict, c: &DeepseekV41Config) -> Result<Option<DeepseekV41VisionConfig>, String> {
    let vc = match config.get("vision_config") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Dict(vc)) => vc,
        Some(_) => return Err("deepseek_v41 vision_config must be an object or null".into()),
    };
    let names = [DEEPSEEKV41_VISION_MODEL_TYPE];
    expect_name(vc, "model_type", &names, "deepseek_v41 unsupported vision_config.model_type")?;
    let int = |key: &str, default: i64| require_int(vc, LABEL, key, default);
    let defaults = DeepseekV41VisionConfig::flash_41();
    let v = DeepseekV41VisionConfig {
        num_hidden_layers: int("num_hidden_layers", defaults.num_hidden_layers)?,
        hidden_size: int("hidden_size", defaults.hidden_size)?,
        num_attention_heads: int("num_attention_heads", defaults.num_attention_heads)?,
        intermediate_size: int("intermediate_size", defaults.intermediate_size)?,
        patch_size: int("patch_size", defaults.patch_size)?,
        downsample_ratio: int("downsample_ratio", defaults.downsample_ratio)?,
        max_image_tokens: int("max_image_tokens", defaults.max_image_tokens)?,
        min_pixels: int("min_pixels", defaults.min_pixels)?,
    };
    let head_dim = v.hidden_size.checked_div(v.num_attention_heads).unwrap_or(0);
    if !(1..=256).contains(&v.num_hidden_layers)
        || !(1..=16384).contains(&v.hidden_size)
        || !(1..=256).contains(&v.num_attention_heads)
        || v.hidden_size % v.num_attention_heads != 0
        || head_dim > 128
        || head_dim % 4 != 0
        || !(1..=65536).contains(&v.intermediate_size)
        || !(1..=128).contains(&v.patch_size)
        || !(1..=16).contains(&v.downsample_ratio)
        || !(4..=4096).contains(&v.max_image_tokens)
        || !(1..=16_777_216).contains(&v.min_pixels)
        || v.hidden_size.saturating_mul(v.downsample_ratio).saturating_mul(v.downsample_ratio) < c.hidden_size
    {
        return Err("deepseek_v41 invalid vision_config geometry".into());
    }
    // The default ID can lie outside a small vocabulary.
    let (id, vocab_size) = (c.image_token_id, c.vocab_size);
    if id < 0 || id >= vocab_size {
        return Err(format!("deepseek_v41 image_token_id {id} out of vocab range {vocab_size}"));
    }
    Ok(Some(v))
}
