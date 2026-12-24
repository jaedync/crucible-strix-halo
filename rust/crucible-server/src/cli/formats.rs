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
pub const GENERATION_SAMPLING: [&str; 7] = crate::api::OUTPUT_SAMPLING_FIELDS;
/// GENERATION_OTHER
pub const GENERATION_OTHER: [&str; 10] = [
    "bos_token_id", "eos_token_id", "pad_token_id", "do_sample", "transformers_version", "_from_model_config",
    "max_length", "max_new_tokens", "use_cache", "decoder_start_token_id",
];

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

// ---- muse_glimmer_format ----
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

// ---- deepseekv41_format ----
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

// ---- glm5next_format ----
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

// ---- qwen4_format ----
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
        self.trunk_bytes(ctx, qsa_pool_bf16, compact_raw)
            .saturating_add(self.private_slot_bytes(qsa_pool_bf16, compact_raw, ctx.min(mtp_rows)))
    }

    pub(super) fn trunk_bytes(&self, ctx: i64, pool_bf16: bool, compact: bool) -> u64 {
        (self.qsa_layer_count() as u64).saturating_mul(self.qsa_layer_slot_bytes(ctx, pool_bf16, compact))
    }

    pub(super) fn private_slot_bytes(&self, pool_bf16: bool, compact: bool, mtp_rows: i64) -> u64 {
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
        let pend_cols = (self.linear_key_head_dim as u64)
            .saturating_add(self.linear_value_head_dim as u64)
            .saturating_add(2);
        let gdn_pend = (self.linear_num_value_heads as u64)
            .saturating_mul(GDN_PEND_ROWS)
            .saturating_mul(pend_cols)
            .saturating_mul(4);
        let gdn_total = (self.gdn_layer_count() as u64)
            .saturating_mul(gdn_state.saturating_add(gdn_hist).saturating_add(gdn_pend));
        mtp.saturating_add(gdn_total)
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
        return Err(format!("checkpoint {} is not a muse_glimmer model", checkpoint.display()));
    };
    if !is_muse_glimmer(checkpoint) {
        return Err(format!("checkpoint {} is not a muse_glimmer model", checkpoint.display()));
    }
    let text_cfg = match config.get("text_config") {
        None | Some(Value::Null) => &config,
        Some(Value::Dict(t)) => t,
        Some(_) => return Err("muse_glimmer text_config must be an object or null".into()),
    };
    let hidden_size = require_inkling2_int(text_cfg, "hidden_size", MUSE_GLIMMER_HIDDEN_SIZE)?;
    let intermediate_size = require_inkling2_int(text_cfg, "intermediate_size", MUSE_GLIMMER_INTERMEDIATE_SIZE)?;
    let num_layers = require_inkling2_int(text_cfg, "num_hidden_layers", MUSE_GLIMMER_NUM_LAYERS)?;
    let q_heads = require_inkling2_int(text_cfg, "num_attention_heads", MUSE_GLIMMER_Q_HEADS)?;
    let kv_heads = require_inkling2_int(text_cfg, "num_key_value_heads", MUSE_GLIMMER_KV_HEADS)?;
    let head_dim = require_inkling2_int(text_cfg, "head_dim", MUSE_GLIMMER_HEAD_DIM)?;
    let vocab_size = require_inkling2_int(text_cfg, "vocab_size", MUSE_GLIMMER_VOCAB_SIZE)?;
    let sliding_window = require_inkling2_int(text_cfg, "sliding_window", MUSE_GLIMMER_SLIDING_WINDOW)?;
    let max_pos = require_inkling2_int(text_cfg, "max_position_embeddings", MUSE_GLIMMER_MAX_POSITION_EMBEDDINGS)?;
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
    let total_full = if let Some(Value::List(types)) = text_cfg.get("layer_types") {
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

/// is_glm5next: config.json names top-level model_type `"glm5_next"` or `"glm5_next_text"`.
pub fn is_glm5next(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    matches!(config.get("model_type").and_then(Value::as_str), Some(GLM5NEXT_MODEL_TYPE | GLM5NEXT_TEXT_MODEL_TYPE))
}

fn require_glm5next_int(cfg: &crucible_chat::Dict, key: &str, default: i64) -> Result<i64, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Int(i) if (0..=MAX_DENSE_INT).contains(i) => Ok(*i),
        Value::Int(i) => Err(format!("glm5_next field {key} out of range: {i}")),
        Value::Big(s) => Err(format!("glm5_next field {key} out of range: {s}")),
        other => Err(format!("glm5_next field {key} must be an integer, got {}", value_type_name(other))),
    }
}

fn require_glm5next_bool(cfg: &crucible_chat::Dict, key: &str, default: bool) -> Result<bool, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Bool(b) => Ok(*b),
        other => Err(format!("glm5_next field {key} must be a bool, got {}", value_type_name(other))),
    }
}

/// Parse and fail-closed validate a GLM-5.3-Flash (`glm5_next`) config.json for CLI startup and 128 GB UMA memory fit.
pub fn glm5next_config(checkpoint: &Path) -> Result<Glm5NextConfig, String> {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else {
        return Err(format!("checkpoint {} is not a glm5_next model", checkpoint.display()));
    };
    let Some(outer_type) = config.get("model_type").and_then(Value::as_str) else {
        return Err(format!("checkpoint {} is not a glm5_next model", checkpoint.display()));
    };
    if outer_type != GLM5NEXT_MODEL_TYPE && outer_type != GLM5NEXT_TEXT_MODEL_TYPE {
        return Err(format!("checkpoint {} is not a glm5_next model", checkpoint.display()));
    }
    let text_cfg = match config.get("text_config") {
        None | Some(Value::Null) => &config,
        Some(Value::Dict(t)) => t,
        Some(_) => return Err("glm5_next text_config must be an object or null".into()),
    };
    match text_cfg.get("model_type") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == GLM5NEXT_TEXT_MODEL_TYPE || s == GLM5NEXT_MODEL_TYPE => {}
        Some(other) => return Err(format!("unsupported glm5_next text model_type: {other:?}")),
    }

    let hidden_size = require_glm5next_int(text_cfg, "hidden_size", GLM5NEXT_HIDDEN_SIZE)?;
    let num_layers = require_glm5next_int(text_cfg, "num_hidden_layers", GLM5NEXT_NUM_LAYERS)?;
    let first_k_dense_replace = require_glm5next_int(text_cfg, "first_k_dense_replace", 3)?;
    let kv_lora_rank = require_glm5next_int(text_cfg, "kv_lora_rank", GLM5NEXT_KV_LORA_RANK)?;
    let q_lora_rank = require_glm5next_int(text_cfg, "q_lora_rank", 1536)?;
    let num_attention_heads = require_glm5next_int(text_cfg, "num_attention_heads", 64)?;
    let v_head_dim = require_glm5next_int(text_cfg, "v_head_dim", 256)?;
    let intermediate_size = require_glm5next_int(text_cfg, "intermediate_size", 12288)?;
    let moe_intermediate_size = require_glm5next_int(text_cfg, "moe_intermediate_size", 2048)?;
    let qk_head_dim = require_glm5next_int(text_cfg, "qk_head_dim", 256)?;
    if num_attention_heads == 0 || v_head_dim == 0 || intermediate_size == 0
        || num_attention_heads * v_head_dim > i32::MAX as i64 || num_attention_heads * qk_head_dim > i32::MAX as i64 {
        return Err("glm5_next invalid workspace dimensions".into());
    }
    let qk_nope_head_dim = require_glm5next_int(text_cfg, "qk_nope_head_dim", 256)?;
    let qk_rope_head_dim = require_glm5next_int(text_cfg, "qk_rope_head_dim", 0)?;
    let mla_use_nope = require_glm5next_bool(text_cfg, "mla_use_nope", true)?;
    let index_n_heads = require_glm5next_int(text_cfg, "index_n_heads", 32)?;
    let index_head_dim = require_glm5next_int(text_cfg, "index_head_dim", GLM5NEXT_INDEX_HEAD_DIM)?;
    let index_kpool = require_glm5next_int(text_cfg, "index_kpool", GLM5NEXT_INDEX_KPOOL)?;
    let index_kpool_compress = require_glm5next_bool(text_cfg, "index_kpool_compress", true)?;
    let index_kpool_always_select_tail = require_glm5next_bool(text_cfg, "index_kpool_always_select_tail", true)?;
    let index_topk = require_glm5next_int(text_cfg, "index_topk", 2048)?;
    let index_share_for_mtp_iteration = require_glm5next_bool(text_cfg, "index_share_for_mtp_iteration", true)?;
    let mhc = require_glm5next_bool(text_cfg, "mhc", true)?;
    let hc_mult = require_glm5next_int(text_cfg, "hc_mult", if mhc { 4 } else { 1 })?;
    let hc_sinkhorn_iters = require_glm5next_int(text_cfg, "hc_sinkhorn_iters", 20)?;
    let n_routed_experts = require_glm5next_int(text_cfg, "n_routed_experts", 288)?;
    let num_experts_per_tok = require_glm5next_int(text_cfg, "num_experts_per_tok", 8)?;
    let n_shared_experts = require_glm5next_int(text_cfg, "n_shared_experts", 1)?;
    let num_nextn_predict_layers = require_glm5next_int(text_cfg, "num_nextn_predict_layers", 1)?;
    let max_pos = require_glm5next_int(text_cfg, "max_position_embeddings", GLM5NEXT_MAX_POSITION_EMBEDDINGS)?;
    let vocab_size = require_glm5next_int(text_cfg, "vocab_size", 154_880)?;

    if hidden_size <= 0 || !(1..=1024).contains(&num_layers) || vocab_size <= 0 {
        return Err("glm5_next text_config core dimensions must be positive".into());
    }
    if first_k_dense_replace < 0 || first_k_dense_replace > num_layers {
        return Err(format!("glm5_next first_k_dense_replace ({first_k_dense_replace}) out of range for {num_layers} layers"));
    }
    if kv_lora_rank <= 0 || q_lora_rank <= 0 || qk_head_dim <= 0 || qk_nope_head_dim + qk_rope_head_dim != qk_head_dim {
        return Err("glm5_next invalid MLA dimensions".into());
    }
    if !mla_use_nope || qk_rope_head_dim != 0 {
        return Err(format!(
            "glm5_next requires mla_use_nope=true and qk_rope_head_dim=0, got mla_use_nope={mla_use_nope} qk_rope_head_dim={qk_rope_head_dim}"
        ));
    }
    // Compressed groups must fit entirely inside one paged KV block.
    if !(1..=64).contains(&index_kpool) || 64 % index_kpool != 0 {
        return Err(format!("glm5_next index_kpool must divide 64, got {index_kpool}"));
    }
    if index_n_heads <= 0
        || index_head_dim <= 0
        || index_head_dim % 2 != 0
        || index_topk <= 0
        || index_topk % index_kpool != 0
    {
        return Err("glm5_next invalid DSA indexer dimensions".into());
    }
    if mhc {
        if !(2..=16).contains(&hc_mult) || !(1..=256).contains(&hc_sinkhorn_iters) {
            return Err("glm5_next invalid mHC configuration".into());
        }
    } else if hc_mult != 1 {
        return Err(format!("glm5_next requires hc_mult=1 when mhc=false, got {hc_mult}"));
    }
    if max_pos <= 0 || max_pos > GLM5NEXT_MAX_POSITION_EMBEDDINGS {
        return Err(format!("glm5_next max_position_embeddings must be in [1, {GLM5NEXT_MAX_POSITION_EMBEDDINGS}], got {max_pos}"));
    }
    // Glm5NextKvSegTables has four draft rows and 32 MLA rows.
    if !(0..=4).contains(&num_nextn_predict_layers) {
        return Err(format!("glm5_next num_nextn_predict_layers must be in 0..=4, got {num_nextn_predict_layers}"));
    }
    if first_k_dense_replace < num_layers
        && (n_routed_experts <= 0 || num_experts_per_tok <= 0 || num_experts_per_tok > n_routed_experts)
    {
        return Err("glm5_next invalid MoE expert counts".into());
    }
    match text_cfg.get("hidden_act") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "silu" => {}
        Some(other) => return Err(format!("glm5_next unsupported hidden_act: {other:?}")),
    }
    match text_cfg.get("scoring_func") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "sigmoid" => {}
        Some(other) => return Err(format!("glm5_next unsupported scoring_func: {other:?}")),
    }
    match text_cfg.get("topk_method") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "noaux_tc" => {}
        Some(other) => return Err(format!("glm5_next unsupported topk_method: {other:?}")),
    }

    let lac_dict = match text_cfg.get("linear_attn_config") {
        None | Some(Value::Null) => None,
        Some(Value::Dict(lac)) => Some(lac),
        Some(_) => return Err("glm5_next linear_attn_config must be an object or null".into()),
    };
    let (kda_num_heads, kda_head_dim, kda_short_conv_kernel) = match lac_dict {
        None => (GLM5NEXT_KDA_HEADS, GLM5NEXT_KDA_HEAD_DIM, GLM5NEXT_KDA_CONV_KERNEL),
        Some(lac) => (
            require_glm5next_int(lac, "num_heads", GLM5NEXT_KDA_HEADS)?,
            require_glm5next_int(lac, "head_dim", GLM5NEXT_KDA_HEAD_DIM)?,
            require_glm5next_int(lac, "short_conv_kernel_size", GLM5NEXT_KDA_CONV_KERNEL)?,
        ),
    };
    if kda_num_heads <= 0 || kda_head_dim <= 0 || !(1..=32).contains(&kda_short_conv_kernel) {
        return Err("glm5_next invalid linear_attn_config dimensions".into());
    }

    // Track per-layer kind (true = MLA/DSA, false = KDA) so kda_layers/full_attn_layers can be cross-checked.
    let layer_is_mla: Vec<bool> = match text_cfg.get("layer_types") {
        None | Some(Value::Null) => (0..num_layers).map(|i| (i + 1) % 4 == 0).collect(),
        Some(Value::List(list)) if list.len() == num_layers as usize => {
            let mut flags = Vec::with_capacity(list.len());
            for entry in list {
                match entry.as_str() {
                    Some("linear_attention") => flags.push(false),
                    Some("deepseek_sparse_attention") => flags.push(true),
                    _ => return Err(format!("glm5_next unsupported layer_types entry: {entry:?}")),
                }
            }
            flags
        }
        Some(_) => return Err("glm5_next layer_types must be a list of length num_hidden_layers".into()),
    };
    let num_mla_layers = layer_is_mla.iter().filter(|&&b| b).count() as i64;
    if num_mla_layers > 32 {
        return Err(format!("glm5_next supports at most 32 MLA layers, got {num_mla_layers}"));
    }
    let num_kda_layers = num_layers - num_mla_layers;

    if let Some(lac) = lac_dict {
        let check_layer_list = |key: &str, expect_mla: bool, expect_count: i64| -> Result<(), String> {
            let Some(raw) = lac.get(key) else { return Ok(()) };
            let Value::List(items) = raw else {
                return Err(format!("glm5_next linear_attn_config.{key} must be a list"));
            };
            let mut seen = vec![false; num_layers as usize];
            for entry in items {
                let Value::Int(idx) = entry else {
                    return Err(format!("glm5_next linear_attn_config.{key} entries must be integers"));
                };
                if *idx < 0 || *idx >= num_layers {
                    return Err(format!("glm5_next linear_attn_config.{key} index out of range: {idx}"));
                }
                if seen[*idx as usize] {
                    return Err(format!("glm5_next linear_attn_config.{key} duplicate index: {idx}"));
                }
                seen[*idx as usize] = true;
                if layer_is_mla[*idx as usize] != expect_mla {
                    return Err(format!("glm5_next linear_attn_config.{key} disagrees with layer_types at {idx}"));
                }
            }
            if items.len() as i64 != expect_count {
                return Err(format!("glm5_next linear_attn_config.{key} count disagrees with layer_types"));
            }
            Ok(())
        };
        check_layer_list("kda_layers", false, num_kda_layers)?;
        check_layer_list("full_attn_layers", true, num_mla_layers)?;
    }

    match text_cfg.get("indexer_types") {
        None | Some(Value::Null) => {}
        Some(Value::List(list)) if list.len() == num_layers as usize => {
            for entry in list {
                match entry.as_str() {
                    Some("full") => {}
                    _ => return Err(format!("glm5_next unsupported indexer_types entry: {entry:?}")),
                }
            }
        }
        Some(_) => return Err("glm5_next indexer_types must be a list of length num_hidden_layers".into()),
    }

    match text_cfg.get("mlp_layer_types") {
        None | Some(Value::Null) => {}
        Some(Value::List(list)) if list.len() == num_layers as usize => {
            for (i, entry) in list.iter().enumerate() {
                let is_dense = match entry.as_str() {
                    Some("dense") => true,
                    Some("sparse") => false,
                    _ => return Err(format!("glm5_next unsupported mlp_layer_types entry: {entry:?}")),
                };
                if is_dense != ((i as i64) < first_k_dense_replace) {
                    return Err("glm5_next mlp_layer_types disagrees with first_k_dense_replace".into());
                }
            }
        }
        Some(_) => return Err("glm5_next mlp_layer_types must be a list of length num_hidden_layers".into()),
    }

    let eos_val = text_cfg.get("eos_token_id").or_else(|| config.get("eos_token_id"));
    let eos_token_ids = match eos_val {
        None | Some(Value::Null) => vec![154_820, 154_827, 154_829],
        Some(Value::Int(i)) if *i >= 0 && *i < vocab_size => vec![*i],
        Some(Value::List(arr)) if !arr.is_empty() => {
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                let Value::Int(id) = v else {
                    return Err("glm5_next eos_token_id list must contain integers".into());
                };
                if *id < 0 || *id >= vocab_size {
                    return Err(format!("glm5_next eos_token_id {id} out of vocab range"));
                }
                ids.push(*id);
            }
            ids
        }
        Some(other) => return Err(format!("glm5_next invalid eos_token_id: {other:?}")),
    };

    match config.get("quantization_config") {
        None | Some(Value::Null) => {}
        Some(Value::Dict(qc)) => {
            match qc.get("quant_method") {
                None | Some(Value::Null) => {}
                Some(Value::Str(m)) if m == "exl3" => {
                    match qc.get("codebook") {
                        None | Some(Value::Null) => {}
                        Some(Value::Str(cb)) if cb == "mul1" => {}
                        Some(other) => return Err(format!("glm5_next unsupported EXL3 codebook: {other:?}")),
                    }
                    for key in ["head_bits", "vision_bits", "mtp_bits"] {
                        let bits = require_glm5next_int(qc, key, 0)?;
                        if !(0..=8).contains(&bits) {
                            return Err(format!("glm5_next quantization_config.{key} out of range: {bits}"));
                        }
                    }
                }
                Some(Value::Str(m)) if m == "fp8" => {}
                Some(other) => return Err(format!("glm5_next unsupported quant_method: {other:?}")),
            }
        }
        Some(_) => return Err("glm5_next quantization_config must be an object or null".into()),
    }

    let vision = match config.get("vision_config") {
        None | Some(Value::Null) => None,
        Some(Value::Dict(vc)) => {
            match vc.get("model_type") {
                None | Some(Value::Null) => {}
                Some(Value::Str(vt)) if vt == GLM5NEXT_VISION_MODEL_TYPE => {}
                Some(other) => return Err(format!("glm5_next unsupported vision_config.model_type: {other:?}")),
            }
            match vc.get("hidden_act") {
                None | Some(Value::Null) => {}
                Some(Value::Str(act)) if act == "silu" => {}
                Some(other) => return Err(format!("glm5_next unsupported vision_config.hidden_act: {other:?}")),
            }
            let depth = require_glm5next_int(vc, "depth", 24)?;
            let v_hidden = require_glm5next_int(vc, "hidden_size", 1024)?;
            let v_inter = require_glm5next_int(vc, "intermediate_size", 4096)?;
            let v_heads = require_glm5next_int(vc, "num_heads", 16)?;
            let image_size = require_glm5next_int(vc, "image_size", 448)?;
            let patch_size = require_glm5next_int(vc, "patch_size", 14)?;
            let in_channels = require_glm5next_int(vc, "in_channels", 3)?;
            let temporal_patch_size = require_glm5next_int(vc, "temporal_patch_size", 2)?;
            let spatial_merge_size = require_glm5next_int(vc, "spatial_merge_size", 2)?;
            let out_hidden_size = require_glm5next_int(vc, "out_hidden_size", hidden_size)?;
            let projection_intermediate_size = require_glm5next_int(vc, "projection_intermediate_size", 10240)?;
            if depth <= 0
                || v_hidden <= 0
                || v_inter <= 0
                || v_heads <= 0
                || v_hidden % v_heads != 0
                || (v_hidden / v_heads) % 4 != 0
                || image_size <= 0
                || patch_size <= 0
                || image_size % patch_size != 0
                || in_channels <= 0
                || temporal_patch_size <= 0
                || spatial_merge_size <= 0
                || (image_size / patch_size) % spatial_merge_size != 0
                || projection_intermediate_size <= 0
            {
                return Err("glm5_next invalid vision_config geometry".into());
            }
            if out_hidden_size != hidden_size {
                return Err(format!(
                    "glm5_next vision_config.out_hidden_size ({out_hidden_size}) must match hidden_size ({hidden_size})"
                ));
            }
            Some(Glm5NextVisionConfig {
                depth,
                hidden_size: v_hidden,
                intermediate_size: v_inter,
                num_heads: v_heads,
                image_size,
                patch_size,
                in_channels,
                temporal_patch_size,
                spatial_merge_size,
                out_hidden_size,
                projection_intermediate_size,
            })
        }
        Some(_) => return Err("glm5_next vision_config must be an object or null".into()),
    };

    Ok(Glm5NextConfig {
        hidden_size,
        num_hidden_layers: num_layers,
        num_attention_heads,
        qk_head_dim,
        v_head_dim,
        intermediate_size,
        moe_intermediate_size,
        max_kda_rank: 128,
        num_kda_layers,
        num_mla_layers,
        first_k_dense_replace,
        kda_num_heads,
        kda_head_dim,
        kda_short_conv_kernel,
        kv_lora_rank,
        q_lora_rank,
        index_n_heads,
        index_head_dim,
        index_kpool,
        index_kpool_compress,
        index_kpool_always_select_tail,
        index_topk,
        index_share_for_mtp_iteration,
        hc_mult,
        hc_sinkhorn_iters,
        n_routed_experts,
        num_experts_per_tok,
        n_shared_experts,
        num_nextn_predict_layers,
        max_position_embeddings: max_pos,
        vocab_size,
        eos_token_ids,
        vision,
    })
}

/// is_deepseekv41: config.json names top-level model_type `"deepseek_v41"` or `"deepseek_v41_text"`.
pub fn is_deepseekv41(checkpoint: &Path) -> bool {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else { return false };
    matches!(config.get("model_type").and_then(Value::as_str), Some(DEEPSEEKV41_MODEL_TYPE | DEEPSEEKV41_TEXT_MODEL_TYPE))
}

fn require_dsv41_int(cfg: &crucible_chat::Dict, key: &str, default: i64) -> Result<i64, String> {
    let Some(val) = cfg.get(key) else { return Ok(default) };
    match val {
        Value::Int(i) if (0..=MAX_DENSE_INT).contains(i) => Ok(*i),
        Value::Int(i) => Err(format!("deepseek_v41 field {key} out of range: {i}")),
        Value::Big(s) => Err(format!("deepseek_v41 field {key} out of range: {s}")),
        other => Err(format!("deepseek_v41 field {key} must be an integer, got {}", value_type_name(other))),
    }
}

fn parse_dsv41_int_list(cfg: &crucible_chat::Dict, key: &str, default: Vec<i64>) -> Result<Vec<i64>, String> {
    let Some(raw) = cfg.get(key) else { return Ok(default) };
    if raw.is_null() {
        return Ok(default);
    }
    let Value::List(items) = raw else {
        return Err(format!("deepseek_v41 field {key} must be a list of integers"));
    };
    let mut out = Vec::with_capacity(items.len());
    for entry in items {
        let Value::Int(v) = entry else {
            return Err(format!("deepseek_v41 field {key} entries must be integers"));
        };
        out.push(*v);
    }
    Ok(out)
}

/// Parse and fail-closed validate a DeepSeek-V4.1-Flash (`deepseek_v41`) config.json for CLI startup and 128 GiB UMA fit.
pub fn deepseekv41_config(checkpoint: &Path) -> Result<DeepseekV41Config, String> {
    let Ok(Value::Dict(config)) = read_json(&checkpoint.join("config.json")) else {
        return Err(format!("checkpoint {} is not a deepseek_v41 model", checkpoint.display()));
    };
    let Some(outer_type) = config.get("model_type").and_then(Value::as_str) else {
        return Err(format!("checkpoint {} is not a deepseek_v41 model", checkpoint.display()));
    };
    if outer_type != DEEPSEEKV41_MODEL_TYPE && outer_type != DEEPSEEKV41_TEXT_MODEL_TYPE {
        return Err(format!("checkpoint {} is not a deepseek_v41 model", checkpoint.display()));
    }
    let text_cfg = match config.get("text_config") {
        None | Some(Value::Null) => &config,
        Some(Value::Dict(t)) => t,
        Some(_) => return Err("deepseek_v41 text_config must be an object or null".into()),
    };
    match text_cfg.get("model_type") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == DEEPSEEKV41_TEXT_MODEL_TYPE || s == DEEPSEEKV41_MODEL_TYPE => {}
        Some(other) => return Err(format!("unsupported deepseek_v41 text model_type: {other:?}")),
    }

    let hidden_size = require_dsv41_int(text_cfg, "hidden_size", DEEPSEEKV41_HIDDEN_SIZE)?;
    let num_layers = require_dsv41_int(text_cfg, "num_hidden_layers", DEEPSEEKV41_NUM_LAYERS)?;
    let num_attention_heads = require_dsv41_int(text_cfg, "num_attention_heads", 64)?;
    let head_dim = require_dsv41_int(text_cfg, "head_dim", DEEPSEEKV41_HEAD_DIM)?;
    let q_lora_rank = require_dsv41_int(text_cfg, "q_lora_rank", 1280)?;
    let o_lora_rank = require_dsv41_int(text_cfg, "o_lora_rank", 1024)?;
    let o_groups = require_dsv41_int(text_cfg, "o_groups", 8)?;
    let qk_rope_head_dim = require_dsv41_int(text_cfg, "qk_rope_head_dim", 64)?;
    let sliding_window = require_dsv41_int(text_cfg, "sliding_window", DEEPSEEKV41_SLIDING_WINDOW)?;
    let index_n_heads = require_dsv41_int(text_cfg, "index_n_heads", 32)?;
    let index_head_dim = require_dsv41_int(text_cfg, "index_head_dim", DEEPSEEKV41_INDEX_HEAD_DIM)?;
    let index_topk = require_dsv41_int(text_cfg, "index_topk", 512)?;
    let candidate_topk_blocks = require_dsv41_int(text_cfg, "candidate_topk_blocks", 2048)?;
    let candidate_block_size = require_dsv41_int(text_cfg, "candidate_block_size", 8)?;
    let hc_mult = require_dsv41_int(text_cfg, "hc_mult", 4)?;
    let hc_sinkhorn_iters = require_dsv41_int(text_cfg, "hc_sinkhorn_iters", 20)?;
    let n_routed_experts = require_dsv41_int(text_cfg, "n_routed_experts", 384)?;
    let num_experts_per_tok = require_dsv41_int(text_cfg, "num_experts_per_tok", 6)?;
    let n_shared_experts = require_dsv41_int(text_cfg, "n_shared_experts", 1)?;
    let moe_intermediate_size = require_dsv41_int(text_cfg, "moe_intermediate_size", 2304)?;
    let num_nextn_predict_layers = require_dsv41_int(text_cfg, "num_nextn_predict_layers", 3)?;
    let max_pos = require_dsv41_int(text_cfg, "max_position_embeddings", DEEPSEEKV41_MAX_POSITION_EMBEDDINGS)?;
    let vocab_size = require_dsv41_int(text_cfg, "vocab_size", 129_280)?;

    if hidden_size <= 0
        || !(1..=1024).contains(&num_layers)
        || vocab_size <= 0
        || num_attention_heads <= 0
        || head_dim <= 0
        || head_dim % 32 != 0
        || q_lora_rank <= 0
        || o_lora_rank <= 0
        || o_groups <= 0
        || num_attention_heads % o_groups != 0
        || qk_rope_head_dim <= 0
        || qk_rope_head_dim % 2 != 0
        || qk_rope_head_dim > head_dim
        || sliding_window <= 0
    {
        return Err("deepseek_v41 invalid core attention dimensions".into());
    }
    if index_n_heads <= 0
        || index_head_dim <= 0
        || index_head_dim % 32 != 0
        || qk_rope_head_dim > index_head_dim
        || index_topk <= 0
        || candidate_topk_blocks <= 0
        || candidate_block_size <= 0
    {
        return Err("deepseek_v41 invalid sparse indexer dimensions".into());
    }
    if !(1..=16).contains(&hc_mult) || !(1..=256).contains(&hc_sinkhorn_iters) {
        return Err("deepseek_v41 invalid HC configuration".into());
    }
    if n_routed_experts <= 0
        || num_experts_per_tok <= 0
        || num_experts_per_tok > n_routed_experts
        || n_shared_experts < 0
        || moe_intermediate_size <= 0
    {
        return Err("deepseek_v41 invalid MoE configuration".into());
    }
    if max_pos <= 0 || max_pos > DEEPSEEKV41_MAX_POSITION_EMBEDDINGS {
        return Err(format!("deepseek_v41 max_position_embeddings out of range: {max_pos}"));
    }
    if !(0..=8).contains(&num_nextn_predict_layers) {
        return Err(format!("deepseek_v41 num_nextn_predict_layers out of range: {num_nextn_predict_layers}"));
    }

    match text_cfg.get("scoring_func") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "sqrtsoftplus" => {}
        Some(other) => return Err(format!("deepseek_v41 unsupported scoring_func: {other:?}")),
    }
    match text_cfg.get("topk_method") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "noaux_tc" => {}
        Some(other) => return Err(format!("deepseek_v41 unsupported topk_method: {other:?}")),
    }
    match text_cfg.get("hidden_act") {
        None | Some(Value::Null) => {}
        Some(Value::Str(s)) if s == "silu" => {}
        Some(other) => return Err(format!("deepseek_v41 unsupported hidden_act: {other:?}")),
    }

    let default_ratios = if num_layers == DEEPSEEKV41_NUM_LAYERS {
        DeepseekV41Config::flash_41(false).compress_ratios
    } else {
        vec![0; num_layers as usize]
    };
    let compress_ratios = parse_dsv41_int_list(text_cfg, "compress_ratios", default_ratios)?;
    let expected_with_mtp = (num_layers + num_nextn_predict_layers) as usize;
    if compress_ratios.len() != num_layers as usize && compress_ratios.len() != expected_with_mtp {
        return Err(
            "deepseek_v41 compress_ratios length must equal num_hidden_layers or num_hidden_layers + num_nextn_predict_layers"
                .into(),
        );
    }
    for &r in &compress_ratios {
        if !(0..=16).contains(&r) {
            return Err(format!("deepseek_v41 invalid compress_ratio: {r}"));
        }
    }

    let default_kv_sources = if num_layers == DEEPSEEKV41_NUM_LAYERS {
        vec![2, 8, 14, 20]
    } else {
        vec![]
    };
    let kv_source_layer_ids = parse_dsv41_int_list(text_cfg, "kv_source_layer_ids", default_kv_sources)?;
    // Dsv41KvSegTables has space for eight sources. Each page must contain whole groups.
    // Small uncompressed configs used for standalone expert accounting have no KV sources.
    if kv_source_layer_ids.len() > 8 || (kv_source_layer_ids.is_empty() && compress_ratios.iter().any(|&r| r > 0)) {
        return Err("deepseek_v41 kv_source_layer_ids must contain 1 to 8 layers".into());
    }
    if kv_source_layer_ids.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("deepseek_v41 kv_source_layer_ids must be strictly increasing".into());
    }
    if text_cfg.contains_key("index_source_layer_ids") {
        let index = parse_dsv41_int_list(text_cfg, "index_source_layer_ids", vec![])?;
        if index.windows(2).any(|pair| pair[0] >= pair[1])
            || index.iter().any(|&id| !(0..num_layers).contains(&id) || compress_ratios[id as usize] == 0)
            || kv_source_layer_ids.iter().any(|id| !index.contains(id))
        {
            return Err("deepseek_v41 index_source_layer_ids must be increasing compressed layers including all KV sources".into());
        }
    }
    for &lid in &kv_source_layer_ids {
        if lid < 0 || lid >= num_layers {
            return Err(format!("deepseek_v41 kv_source_layer_id out of range: {lid}"));
        }
        let ratio = compress_ratios[lid as usize];
        if ratio == 0 || 64 % ratio != 0 {
            return Err(format!("deepseek_v41 kv_source_layer_id {lid} compress_ratio must divide 64, got {ratio}"));
        }
    }

    let default_engram = if num_layers == DEEPSEEKV41_NUM_LAYERS { vec![1, 14] } else { vec![] };
    let engram_layer_ids = parse_dsv41_int_list(text_cfg, "engram_layer_ids", default_engram)?;
    let mut seen_engram = std::collections::HashSet::with_capacity(engram_layer_ids.len());
    for &lid in &engram_layer_ids {
        if lid < 0 || lid >= num_layers {
            return Err(format!("deepseek_v41 engram_layer_id out of range: {lid}"));
        }
        if !seen_engram.insert(lid) {
            return Err(format!("deepseek_v41 duplicate engram_layer_id: {lid}"));
        }
    }
    let engram_max_ngram_size =
        require_dsv41_int(text_cfg, "engram_max_ngram_size", DEEPSEEKV41_ENGRAM_MAX_NGRAM_SIZE)?;
    let engram_n_heads = require_dsv41_int(text_cfg, "engram_n_heads", DEEPSEEKV41_ENGRAM_N_HEADS)?;
    let engram_head_dim = require_dsv41_int(text_cfg, "engram_head_dim", DEEPSEEKV41_ENGRAM_HEAD_DIM)?;
    if !(1..=8).contains(&engram_max_ngram_size)
        || !(0..=128).contains(&engram_n_heads)
        || !(0..=4096).contains(&engram_head_dim)
    {
        return Err("deepseek_v41 invalid engram geometry".into());
    }
    if !engram_layer_ids.is_empty() && (engram_max_ngram_size <= 1 || engram_n_heads <= 0) {
        return Err(
            "deepseek_v41 engram_layer_ids requires engram_max_ngram_size > 1 and engram_n_heads > 0".into(),
        );
    }
    if engram_max_ngram_size > 1 && engram_n_heads > 0 && (engram_head_dim <= 0 || engram_head_dim % 32 != 0) {
        return Err(format!("deepseek_v41 invalid engram_head_dim: {engram_head_dim}"));
    }
    let engram_compressed_vocab_size = require_dsv41_int(text_cfg, "engram_compressed_vocab_size", 99_092)?;
    if engram_compressed_vocab_size <= 0 {
        return Err(format!("deepseek_v41 engram_compressed_vocab_size out of range: {engram_compressed_vocab_size}"));
    }

    let eos_val = text_cfg.get("eos_token_id").or_else(|| config.get("eos_token_id"));
    let eos_token_ids = match eos_val {
        None | Some(Value::Null) => vec![1],
        Some(Value::Int(i)) if *i >= 0 && *i < vocab_size => vec![*i],
        Some(Value::List(arr)) if !arr.is_empty() => {
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                let Value::Int(id) = v else {
                    return Err("deepseek_v41 eos_token_id list must contain integers".into());
                };
                if *id < 0 || *id >= vocab_size {
                    return Err(format!("deepseek_v41 eos_token_id {id} out of vocab range"));
                }
                ids.push(*id);
            }
            ids
        }
        Some(other) => return Err(format!("deepseek_v41 invalid eos_token_id: {other:?}")),
    };

    match config.get("quantization_config") {
        None | Some(Value::Null) => {}
        Some(Value::Dict(qc)) => match qc.get("quant_method") {
            None | Some(Value::Null) => {}
            Some(Value::Str(m)) if m == "exl3" => {
                match qc.get("codebook") {
                    None | Some(Value::Null) => {}
                    Some(Value::Str(cb)) if cb == "mul1" => {}
                    Some(other) => return Err(format!("deepseek_v41 unsupported EXL3 codebook: {other:?}")),
                }
                for key in ["head_bits", "vision_bits", "mtp_bits"] {
                    let bits = match qc.get(key) {
                        None | Some(Value::Null) => 0.0,
                        Some(Value::Int(v)) => *v as f64,
                        Some(Value::Float(v)) if v.is_finite() => *v,
                        Some(other) => {
                            return Err(format!("deepseek_v41 quantization_config.{key} invalid: {other:?}"));
                        }
                    };
                    if !(0.0..=16.0).contains(&bits) {
                        return Err(format!("deepseek_v41 quantization_config.{key} out of range: {bits}"));
                    }
                }
            }
            Some(Value::Str(m)) if m == "fp8" => {}
            Some(other) => return Err(format!("deepseek_v41 unsupported quant_method: {other:?}")),
        },
        Some(_) => return Err("deepseek_v41 quantization_config must be an object or null".into()),
    }

    let explicit_img_id = text_cfg.get("image_token_id").or_else(|| config.get("image_token_id"));
    let image_token_id = match explicit_img_id {
        None | Some(Value::Null) => crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64,
        Some(Value::Int(id)) if *id >= 0 && *id < vocab_size => *id,
        Some(other) => return Err(format!("deepseek_v41 invalid image_token_id: {other:?}")),
    };

    let vision = match config.get("vision_config") {
        None | Some(Value::Null) => None,
        Some(Value::Dict(vc)) => {
            match vc.get("model_type") {
                None | Some(Value::Null) => {}
                Some(Value::Str(vt)) if vt == DEEPSEEKV41_VISION_MODEL_TYPE => {}
                Some(other) => return Err(format!("deepseek_v41 unsupported vision_config.model_type: {other:?}")),
            }
            let defaults = DeepseekV41VisionConfig::flash_41();
            let v_layers = require_dsv41_int(vc, "num_hidden_layers", defaults.num_hidden_layers)?;
            let v_hidden = require_dsv41_int(vc, "hidden_size", defaults.hidden_size)?;
            let v_heads = require_dsv41_int(vc, "num_attention_heads", defaults.num_attention_heads)?;
            let v_inter = require_dsv41_int(vc, "intermediate_size", defaults.intermediate_size)?;
            let v_patch = require_dsv41_int(vc, "patch_size", defaults.patch_size)?;
            let v_downsample = require_dsv41_int(vc, "downsample_ratio", defaults.downsample_ratio)?;
            let v_max_tok = require_dsv41_int(vc, "max_image_tokens", defaults.max_image_tokens)?;
            let v_min_px = require_dsv41_int(vc, "min_pixels", defaults.min_pixels)?;
            if !(1..=256).contains(&v_layers)
                || !(1..=16384).contains(&v_hidden)
                || !(1..=256).contains(&v_heads)
                || v_hidden % v_heads != 0
                || (v_hidden / v_heads) > 128
                || (v_hidden / v_heads) % 4 != 0
                || !(1..=65536).contains(&v_inter)
                || !(1..=128).contains(&v_patch)
                || !(1..=16).contains(&v_downsample)
                || !(4..=4096).contains(&v_max_tok)
                || !(1..=16_777_216).contains(&v_min_px)
                || v_hidden.saturating_mul(v_downsample).saturating_mul(v_downsample) < hidden_size
            {
                return Err("deepseek_v41 invalid vision_config geometry".into());
            }
            if image_token_id < 0 || image_token_id >= vocab_size {
                return Err(format!("deepseek_v41 image_token_id {image_token_id} out of vocab range {vocab_size}"));
            }
            Some(DeepseekV41VisionConfig {
                num_hidden_layers: v_layers,
                hidden_size: v_hidden,
                num_attention_heads: v_heads,
                intermediate_size: v_inter,
                patch_size: v_patch,
                downsample_ratio: v_downsample,
                max_image_tokens: v_max_tok,
                min_pixels: v_min_px,
            })
        }
        Some(_) => return Err("deepseek_v41 vision_config must be an object or null".into()),
    };
    let has_vision = vision.is_some();

    Ok(DeepseekV41Config {
        hidden_size,
        num_hidden_layers: num_layers,
        num_attention_heads,
        head_dim,
        q_lora_rank,
        o_lora_rank,
        o_groups,
        qk_rope_head_dim,
        sliding_window,
        index_n_heads,
        index_head_dim,
        index_topk,
        candidate_topk_blocks,
        candidate_block_size,
        hc_mult,
        hc_sinkhorn_iters,
        n_routed_experts,
        num_experts_per_tok,
        n_shared_experts,
        moe_intermediate_size,
        num_nextn_predict_layers,
        max_position_embeddings: max_pos,
        vocab_size,
        compress_ratios,
        kv_source_layer_ids,
        engram_layer_ids,
        engram_max_ngram_size,
        engram_n_heads,
        engram_head_dim,
        engram_compressed_vocab_size,
        eos_token_ids,
        image_token_id,
        has_vision,
        vision,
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

// ---- vision (the start facts) ----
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
    if is_hy4(checkpoint) {
        return Some(HY4_TOWER_MISSING);
    }
    if is_inkling2(checkpoint) {
        return Some(crate::vision::INKLING2_TOWER_MISSING);
    }
    if is_muse_glimmer(checkpoint) {
        return Some(crate::vision::MUSE_GLIMMER_TOWER_MISSING);
    }
    if is_deepseekv41(checkpoint) {
        return match deepseekv41_config(checkpoint) {
            Ok(cfg) if cfg.has_vision => None,
            _ => Some(crate::vision::DEEPSEEKV41_TOWER_MISSING),
        };
    }
    if super::nemochonk::is_nano(checkpoint) {
        return None;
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
    if let Some((_, header)) = super::mtp_fetch::read_safetensors_header(&checkpoint.join("model.safetensors")) {
        if let Some(map) = header.as_dict() {
            return Some(keys.iter().any(|k| map.contains_key(*k)));
        }
    }
    None
}

/// True when `checkpoint` has a probed runnable vision tower for its detected family.
/// Used by automatic vision-by-default resolution when neither `--vision` nor `--no-vision` is passed.
pub fn has_runnable_vision_tower(checkpoint: &Path) -> bool {
    if !checkpoint.is_dir() || is_hy4(checkpoint) || is_inkling2(checkpoint) {
        return false;
    }
    if super::nemochonk::is_nano(checkpoint) {
        return true;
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
    if let Some((_, header)) = super::mtp_fetch::read_safetensors_header(&checkpoint.join("model.safetensors")) {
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

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_hy4_start.py (GenerationDefaultsTest, K4McStartTest's reads).
    use super::*;

    use proptest::prelude::*;

    proptest! {
        #[test]
        fn family_and_projector_follow_metadata_not_folder_names(
            kind in 0usize..6, text: bool, nested: bool, valid_hidden: bool,
            tower: bool, patch: bool, trellis: bool, sidecar: bool, noise in prop::collection::vec(any::<u8>(), 0..64),
        ) {
            let dir = folder("family");
            let model = ["qwen4_moe", "qwen4", "qwen4_exp", "glm5_next", "deepseek_v41", "inkling2_loop"][kind];
            let suffix = if text && kind != 5 { "_text" } else { "" };
            let hidden = if valid_hidden { 2048 } else { 0 };
            let fields = match (kind, nested) {
                (0, true) => format!(r#", "text_config":{{"hidden_size":{hidden}}}"#),
                (0, false) => format!(r#", "hidden_size":{hidden}"#),
                (3 | 4, _) if tower => r#", "vision_config":{}"#.to_string(),
                _ => String::new(),
            };
            std::fs::write(dir.join("config.json"), format!(r#"{{"model_type":"{model}{suffix}"{fields}}}"#)).unwrap();
            std::fs::write(dir.join("pack.json"), noise).unwrap();
            let mut wm = crucible_chat::Dict::new();
            if patch {
                let name = if kind == 4 { "vision.patch_embed.proj.weight" } else { "model.visual.patch_embed.proj.weight" };
                wm.insert(name.into(), Value::str("vision.safetensors"));
            }
            if trellis {
                wm.insert("model.visual.blocks.0.attn.q_proj.trellis".into(), Value::str("vision.safetensors"));
            }
            let index = Value::Dict(crate::dict! {"weight_map" => Value::Dict(wm)});
            std::fs::write(dir.join("model.safetensors.index.json"), crucible_chat::pyjson::dumps(&index)).unwrap();
            if sidecar { std::fs::write(dir.join("vision_k6.safetensors"), [0]).unwrap(); }
            let flags = || [is_qwen4_moe(&dir), is_qwen4_dense(&dir), is_flashnext(&dir), is_glm5next(&dir),
                is_deepseekv41(&dir), is_inkling2(&dir)];
            let mut expected = [false; 6];
            expected[kind] = kind != 0 || valid_hidden;
            prop_assert_eq!(flags(), expected);
            let runnable = match kind { 3 | 4 => tower && patch, 5 => false, _ => sidecar || (patch && trellis) };
            prop_assert_eq!(has_runnable_vision_tower(&dir), runnable);
            prop_assert_eq!(flags(), expected);
            std::fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn invalid_dimensions_and_broken_documents_fail_closed(
            dimension in prop_oneof![Just("null".to_string()), Just("1.5".into()), Just("false".into()),
                Just("[]".into()), Just("1e999".into()), Just("18446744073709551616".into()),
                any::<i64>().prop_map(|n| n.to_string())], bytes in prop::collection::vec(any::<u8>(), 0..128),
        ) {
            let dir = folder("bad-dimensions");
            for model in ["qwen4", "glm5_next", "deepseek_v41", "inkling2_loop"] {
                let config = format!(r#"{{"model_type":"{model}","num_hidden_layers":{dimension}}}"#);
                std::fs::write(dir.join("config.json"), config).unwrap();
                let error = match model {
                    "qwen4" => qwen4_dense_config(&dir).err(),
                    "glm5_next" => glm5next_config(&dir).err(),
                    "deepseek_v41" => deepseekv41_config(&dir).err(),
                    _ => inkling2_config(&dir).err(),
                };
                if !dimension.parse::<i64>().is_ok_and(|n| (1..=1024).contains(&n)) {
                    let family = model.trim_end_matches("_loop");
                    prop_assert!(error.is_some_and(|msg| msg.contains(family)));
                }
            }
            let bytes = [bytes.as_slice(), b"!"].concat();
            std::fs::write(dir.join("tekken.json"), "{}").unwrap();
            for file in ["config.json", "crucible_pack.json", "params.json"] {
                std::fs::write(dir.join(file), &bytes).unwrap();
            }
            prop_assert!(!is_k4mc(&dir) && !crate::cli::nemochonk::is_nano(&dir));
            prop_assert!(!is_qwen4(&dir) && !is_inkling2(&dir) && !is_glm5next(&dir) && !is_deepseekv41(&dir));
            std::fs::remove_dir_all(dir).unwrap();
        }

        #[test]
        fn exl3_widths_and_sidecar_precedence(
            key in prop::sample::select(vec!["vision_bits", "head_bits", "mtp_bits"]),
            bits in -2i64..=18, mul1: bool, indexed: bool, raw: bool, quant: bool, mtp: bool, mc: bool,
        ) {
            let dir = folder("exl3");
            let codebook = if mul1 { "mul1" } else { "unknown" };
            for model in ["glm5_next", "deepseek_v41"] {
                let config = format!(r#"{{"model_type":"{model}","quantization_config":{{"quant_method":"exl3","codebook":"{codebook}","{key}":{bits}}}}}"#);
                std::fs::write(dir.join("config.json"), config).unwrap();
                let (err, max) = if model == "glm5_next" { (glm5next_config(&dir).err(), 8) }
                    else { (deepseekv41_config(&dir).err(), 16) };
                prop_assert_eq!(err.is_none(), mul1 && (0..=max).contains(&bits));
                if let Some(msg) = err {
                    let field = if mul1 { key } else { "codebook" };
                    prop_assert!(msg.contains(field));
                }
            }
            let pack = if mc { K4MC_FORMAT } else { "other" };
            std::fs::write(dir.join("crucible_pack.json"), format!(r#"{{"format":"{pack}"}}"#)).unwrap();
            let expected = if mc { "config.k6.json" } else { "config.json" };
            prop_assert_eq!(config_path(&dir, Some("k6-compact")), dir.join(expected));
            std::fs::write(dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
            if mtp { std::fs::write(dir.join("mtp.safetensors"), [1]).unwrap(); }
            prop_assert_eq!(inkling2_config(&dir).unwrap().has_mtp, mtp);
            if indexed {
                std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"mtp.fc_hidden.trellis":"trunk.safetensors"}}"#).unwrap();
            }
            let mut fields = crucible_chat::Dict::new();
            if raw { fields.insert("mtp.fc_hidden.weight".into(), Value::Null); }
            if quant { fields.insert("mtp.fc_hidden.trellis".into(), Value::Null); }
            let header = crucible_chat::pyjson::dumps(&Value::Dict(fields));
            let mut shard = (header.len() as u64).to_le_bytes().to_vec();
            shard.extend(header.as_bytes());
            std::fs::write(dir.join("mtp4.safetensors"), shard).unwrap();
            prop_assert_eq!(crate::cli::mtp_fetch::has_quantized_mtp_fc_hidden(&dir), !raw && (quant || indexed));
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn reject_geometry_outside_paged_kv_tables() {
        // engine/model/{glm5next,deepseekv41}/kv_pool_layout.h: compressed groups cannot span pages.
        let dir = folder("paged-geometry");
        let invalid = [
            ("glm5_next", r#""index_kpool":3,"index_topk":2046"#, "index_kpool"),
            ("glm5_next", r#""num_nextn_predict_layers":5"#, "num_nextn_predict_layers"),
            ("glm5_next", r#""num_hidden_layers":132"#, "MLA"),
            ("deepseek_v41", r#""kv_source_layer_ids":[]"#, "kv_source_layer_ids"),
            ("deepseek_v41", r#""kv_source_layer_ids":[8,2,14,20]"#, "kv_source_layer_ids"),
            ("deepseek_v41", r#""index_source_layer_ids":[2,8,14]"#, "index_source_layer_ids"),
            ("deepseek_v41", r#""kv_source_layer_ids":[2,3,4,5,6,7,8,9,10]"#, "kv_source_layer_ids"),
            ("deepseek_v41", r#""num_hidden_layers":1,"compress_ratios":[3],"kv_source_layer_ids":[0]"#, "compress_ratio"),
        ];
        let mut missed = Vec::new();
        for (model, fields, field) in invalid {
            let config = format!(r#"{{"model_type":"{model}",{fields}}}"#);
            std::fs::write(dir.join("config.json"), config).unwrap();
            let error = if model == "glm5_next" { glm5next_config(&dir).err() } else { deepseekv41_config(&dir).err() };
            if !error.as_ref().is_some_and(|msg| msg.contains(field)) {
                missed.push((fields, error));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
        assert!(missed.is_empty(), "{missed:?}");
    }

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
        for bad in ["{", "[]", r#"{"temperature": "hot"}"#, r#"{"top_p": true}"#, r#"{"repetition_penalty": false}"#] {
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
        assert!(is_flashnext(&d));
        std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_exp_text", "hidden_size": 2560}"#).unwrap();
        assert!(is_flashnext(&d));
        std::fs::write(d.join("config.json"), r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#).unwrap();
        assert!(!is_flashnext(&d));
        std::fs::remove_dir_all(d).unwrap();
        assert_eq!(
            (context_body_mib(262144), context_body_mib(32768), context_body_mib(524288), context_body_mib(1)),
            (4, 1, 8, 1)
        );
    }

    #[test]
    fn has_runnable_vision_tower_covers_all_families_and_faults() {
        // 1. Qwen4 MoE: text-only, HF BF16 fault, embedded EXL3, and vision_k6 sidecar.
        let q4 = folder("vis-q4");
        std::fs::write(q4.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        assert!(!has_runnable_vision_tower(&q4));
        std::fs::write(
            q4.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.blocks.0.attn.qkv.weight":"s.safetensors"}}"#,
        )
        .unwrap();
        assert!(!has_runnable_vision_tower(&q4));
        assert_eq!(tower_fault(&q4), Some(TOWER_MISSING));
        std::fs::write(
            q4.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.visual.patch_embed.proj.weight":"s.safetensors","model.visual.blocks.0.attn.q_proj.trellis":"s.safetensors"}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&q4));
        assert_eq!(tower_fault(&q4), None);

        // 2. Flash-Next with vision_k6.safetensors sidecar.
        let fn_dir = folder("vis-fn");
        std::fs::write(fn_dir.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2560}"#).unwrap();
        assert!(!has_runnable_vision_tower(&fn_dir));
        std::fs::write(fn_dir.join("vision_k6.safetensors"), b"tower").unwrap();
        assert!(has_runnable_vision_tower(&fn_dir));
        assert_eq!(tower_fault(&fn_dir), None);

        // 3. GLM-5.3-Flash: with vs without vision_config.
        let glm = folder("vis-glm");
        std::fs::write(glm.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        assert!(!has_runnable_vision_tower(&glm));
        assert_eq!(tower_fault(&glm), Some(crate::vision::GLM5NEXT_TOWER_MISSING));
        std::fs::write(
            glm.join("config.json"),
            r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&glm));
        assert_eq!(tower_fault(&glm), None);

        // 4. DeepSeek-V4.1-Flash: with vs without vision_config.
        let dsv = folder("vis-dsv");
        std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        assert!(!has_runnable_vision_tower(&dsv));
        assert_eq!(tower_fault(&dsv), Some(crate::vision::DEEPSEEKV41_TOWER_MISSING));
        std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        assert!(has_runnable_vision_tower(&dsv));
        assert_eq!(tower_fault(&dsv), None);

        // 5. NemoChonk Nano Preview: always has runnable Pixtral vision tower.
        let nemo = folder("vis-nemo");
        std::fs::write(nemo.join("tekken.json"), "{}").unwrap();
        std::fs::write(
            nemo.join("params.json"),
            r#"{"dim":3072,"n_layers":72,"vocab_size":262144,"gdp":{"num_householder":3},"converted":{"PackMxfp4RoutedExperts":true},"moe":{"num_experts":512}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&nemo));
        assert_eq!(tower_fault(&nemo), None);

        // 6. Inkling 2 Mini and Hy4: text-only, fail closed on explicit --vision.
        let ink = folder("vis-ink");
        std::fs::write(ink.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        assert!(!has_runnable_vision_tower(&ink));
        assert_eq!(tower_fault(&ink), Some(crate::vision::INKLING2_TOWER_MISSING));
        assert_eq!(crate::vision::tower_fault(&ink), Some(crate::vision::INKLING2_TOWER_MISSING));

        let hy = folder("vis-hy4");
        std::fs::write(hy.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
        assert!(!has_runnable_vision_tower(&hy));
        assert_eq!(tower_fault(&hy), Some(HY4_TOWER_MISSING));

        for d in [q4, fn_dir, glm, dsv, nemo, ink, hy] {
            let _ = std::fs::remove_dir_all(d);
        }
    }

    #[test]
    fn has_runnable_vision_tower_verifies_glm_and_deepseek_tensor_keys_when_index_or_shard_present() {
        let write_single_shard = |path: &Path, keys: &[&str]| {
            let entries: Vec<String> = keys
                .iter()
                .map(|k| format!("\"{k}\":{{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}}"))
                .collect();
            let hdr = format!("{{{}}}", entries.join(","));
            let mut blob = Vec::new();
            blob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            blob.extend_from_slice(hdr.as_bytes());
            blob.extend_from_slice(&[0u8; 2]);
            std::fs::write(path, blob).unwrap();
        };

        // 1. DeepSeek-V4.1 text-only pack that kept stock vision_config in config.json.
        let dsv = folder("m3-dsv-idx");
        std::fs::write(dsv.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        std::fs::write(
            dsv.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors"}}"#,
        )
        .unwrap();
        assert!(!has_runnable_vision_tower(&dsv));
        std::fs::write(
            dsv.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","vision.patch_embed.proj.weight":"s2.safetensors"}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&dsv));
        std::fs::write(
            dsv.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","model.vision.patch_embed.proj.weight":"s2.safetensors"}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&dsv));

        // Single-shard DeepSeek-V4.1 model.safetensors without vs with vision key.
        let dsv_single = folder("m3-dsv-single");
        std::fs::write(dsv_single.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        write_single_shard(&dsv_single.join("model.safetensors"), &["model.embed_tokens.weight"]);
        assert!(!has_runnable_vision_tower(&dsv_single));
        write_single_shard(
            &dsv_single.join("model.safetensors"),
            &["model.embed_tokens.weight", "vision.patch_embed.proj.weight"],
        );
        assert!(has_runnable_vision_tower(&dsv_single));

        // 2. GLM-5.3-Flash text-only pack that kept stock vision_config in config.json.
        let glm = folder("m3-glm-idx");
        let glm_cfg = r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#;
        std::fs::write(glm.join("config.json"), glm_cfg).unwrap();
        std::fs::write(
            glm.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors"}}"#,
        )
        .unwrap();
        assert!(!has_runnable_vision_tower(&glm));
        std::fs::write(
            glm.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.embed_tokens.weight":"s1.safetensors","model.visual.patch_embed.proj.weight":"s2.safetensors"}}"#,
        )
        .unwrap();
        assert!(has_runnable_vision_tower(&glm));

        // Single-shard GLM-5.3 model.safetensors without vs with vision key.
        let glm_single = folder("m3-glm-single");
        std::fs::write(glm_single.join("config.json"), glm_cfg).unwrap();
        write_single_shard(&glm_single.join("model.safetensors"), &["model.embed_tokens.weight"]);
        assert!(!has_runnable_vision_tower(&glm_single));
        write_single_shard(
            &glm_single.join("model.safetensors"),
            &["model.embed_tokens.weight", "model.visual.patch_embed.proj.weight"],
        );
        assert!(has_runnable_vision_tower(&glm_single));

        for d in [dsv, dsv_single, glm, glm_single] {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}
