//! GLM-5.3-Flash (`glm5_next` / `Glm5NextForConditionalGeneration`) family constants and multimodal token IDs.
//!
//! Verified against `turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw/config.json`:
//! - Model types: `glm5_next`, `glm5_next_text`, `glm5_next_vision`.
//! - Vocabulary size: `154880`; EOS token IDs: `[154820, 154827, 154829]`; pad token ID: `154820`.
//! - Multimodal token IDs: image (`154854`), video (`154855`), image start/end (`154830`/`154831`),
//!   video start/end (`154832`/`154833`).

pub const MODEL_TYPE: &str = "glm5_next";
pub const TEXT_MODEL_TYPE: &str = "glm5_next_text";
pub const VISION_MODEL_TYPE: &str = "glm5_next_vision";
pub const ARCHITECTURE: &str = "Glm5NextForConditionalGeneration";

pub const VOCAB_SIZE: usize = 154_880;
pub const PAD_TOKEN_ID: u32 = 154_820;
pub const EOS_TOKEN_IDS: [u32; 3] = [154_820, 154_827, 154_829];

pub const IMAGE_START_TOKEN_ID: u32 = 154_830;
pub const IMAGE_END_TOKEN_ID: u32 = 154_831;
pub const VIDEO_START_TOKEN_ID: u32 = 154_832;
pub const VIDEO_END_TOKEN_ID: u32 = 154_833;
pub const IMAGE_TOKEN_ID: u32 = 154_854;
pub const VIDEO_TOKEN_ID: u32 = 154_855;

/// True when `model_type` identifies a GLM-5.3-Flash (`glm5_next` or `glm5_next_text`) checkpoint.
pub fn is_model_type(model_type: Option<&str>) -> bool {
    matches!(model_type, Some(MODEL_TYPE | TEXT_MODEL_TYPE))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_glm5next_model_types_and_constants() {
        assert!(is_model_type(Some("glm5_next")));
        assert!(is_model_type(Some("glm5_next_text")));
        assert!(!is_model_type(Some("glm5_next_vision")));
        assert!(!is_model_type(Some("qwen4_moe")));
        assert!(!is_model_type(None));
        assert_eq!(EOS_TOKEN_IDS, [154_820, 154_827, 154_829]);
        assert_eq!(IMAGE_TOKEN_ID, 154_854);
        assert_eq!(VIDEO_TOKEN_ID, 154_855);
    }
}
