//! server/vision.py: image parts -> resized RGB, the prompt placeholder expansion and the engine payload.
//!
//! Pixel limits and the resize rule follow Halogen 0.15.3 and the transformers qwen2_vl smart_resize. The decode runs
//! the port of Pillow in pil/, so the RGB bytes (and their digest, the key of the engine's conversation cache) are
//! the bytes that the Python server sends.

mod b64;
mod muse;
pub mod pil;
pub mod pixel_files;

pub use b64::b64decode;
pub use muse::{MAX_PROMPT_PATCHES as MUSE_MAX_PROMPT_PATCHES, MUSE_GLIMMER_VISION};

use crate::error::ApiError;
use crucible_chat::{Dict, Value};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::Path;
use std::sync::Arc;

pub const IMAGE_PAD: i64 = 248056;
pub const VIDEO_PAD: i64 = 248057;
pub const VISION_START: i64 = 248053;
pub const VISION_END: i64 = 248054;
/// patch 16 x spatial merge 2
pub const UNIT: i64 = 32;
/// GLM-5.3-Flash: patch 14 x spatial merge 2.
pub const GLM_UNIT: i64 = 28;
/// NemoChonk Nano (Mistral 5 Nano Pixtral): patch 14 x spatial merge 2, max_image_size = 1540 (55x55 merged grid).
pub const NEMOCHONK_UNIT: i64 = 28;
pub const NEMOCHONK_MAX_IMAGE_SIZE: i64 = 1540;
/// DeepSeek-V4.1-Flash (`deepseek_v41_vision`): patch 14, 3x3 aligner downsample, centered gray (127, 127, 127)
/// padding, `<｜deepseek_image｜>` (129264) single-delimiter placeholder, up to 1024 tokens per image.
pub const DEEPSEEKV41_PATCH: i64 = 14;
pub const DEEPSEEKV41_DOWNSAMPLE: i64 = 3;
pub const DEEPSEEKV41_MIN_PIXELS: i64 = 295_936;
pub const DEEPSEEKV41_MAX_PIXELS: i64 = 2048 * 2048;
pub const DEEPSEEKV41_MAX_IMAGE_TOKENS: i64 = 1024;
pub const DEEPSEEKV41_TOWER_MISSING: &str = "this DeepSeek-V4.1 checkpoint has no vision_config";
pub const GLM5NEXT_TOWER_MISSING: &str = "this GLM-5.3-Flash checkpoint has no vision_config";
pub const INKLING2_TOWER_MISSING: &str = "Inkling 2 Mini is a text-only checkpoint and has no vision tower";
pub const MUSE_GLIMMER_TOWER_MISSING: &str = "Muse-Glimmer-1.5 image input requires a compatible vision_config and vision tower";
pub const MIN_PIXELS: i64 = 256 * 256;
pub const MAX_PIXELS: i64 = 2560 * 1440;

/// Explicit vision layout for placeholder expansion, span extraction, and image resizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionLayout {
    /// Bracketed `<|vision_start|><|image_pad|><|vision_end|>` with `smart_resize` (Qwen4 / Flash-Next / Hy4).
    Qwen,
    /// Bracketed `<|begin_of_image|>...<|end_of_image|>` with `glm_resize` (GLM-5.3-Flash).
    Glm5Next,
    /// Single-delimiter `<｜deepseek_image｜>` with aligner downsampling (DeepSeek-V4.1).
    DeepseekV41,
    /// Tekken v15 `[IMG]` -> `([IMG]*w + [IMG_BREAK]/[IMG_END])` with `nemochonk_resize` (NemoChonk).
    NemoChonk,
    /// Bare `<|patch|>` wrapped in `<|start|>`/`<|end|>` with `muse::canvas` (Muse-Glimmer).
    MuseGlimmer,
}

impl VisionLayout {
    const fn as_wire(self) -> &'static str {
        match self {
            Self::Qwen => "qwen_grid",
            Self::Glm5Next => "glm_canvas",
            Self::DeepseekV41 => "deepseek_aligner",
            Self::NemoChonk => "pixtral_rows",
            Self::MuseGlimmer => "muse_patches",
        }
    }

    fn from_wire(raw: &str) -> Result<Self, String> {
        match raw {
            "qwen_grid" => Ok(Self::Qwen),
            "glm_canvas" => Ok(Self::Glm5Next),
            "deepseek_aligner" => Ok(Self::DeepseekV41),
            "pixtral_rows" => Ok(Self::NemoChonk),
            "muse_patches" => Ok(Self::MuseGlimmer),
            _ => Err(format!("vision: unknown family layout {raw:?}")),
        }
    }
}

/// The image placeholder of a model family. row_end: each merged row has one more pad.
/// downsample_ratio > 0 selects the DeepSeek-V4.1 patch + aligner grid formula (`ceil((h/u)/r) * (ceil((w/u)/r) + 1) + 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionFamily {
    pub layout: VisionLayout,
    pub start: i64,
    pub pad: i64,
    pub end: i64,
    pub unit: i64,
    pub min_pixels: i64,
    pub max_pixels: i64,
    pub row_end: bool,
    pub downsample_ratio: i64,
    pub per_image_max_tokens: i64,
}

impl VisionFamily {
    pub(crate) fn bare_placeholder(self) -> bool {
        matches!(self.layout, VisionLayout::MuseGlimmer | VisionLayout::DeepseekV41 | VisionLayout::NemoChonk)
            || (self.start == self.pad && self.end == self.pad)
    }
}

pub const QWEN_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::Qwen,
    start: VISION_START,
    pad: IMAGE_PAD,
    end: VISION_END,
    unit: UNIT,
    min_pixels: MIN_PIXELS,
    max_pixels: MAX_PIXELS,
    row_end: false,
    downsample_ratio: 0,
    per_image_max_tokens: 0,
};
/// Hy4-flash: patch 16, merge 2, 512 x 512 to 2048 x 2048 pixels, one more pad per merged row.
pub const HY4_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::Qwen,
    start: 120118,
    pad: 120120,
    end: 120119,
    unit: UNIT,
    min_pixels: 512 * 512,
    max_pixels: 2048 * 2048,
    row_end: true,
    downsample_ratio: 0,
    per_image_max_tokens: 0,
};
/// GLM-5.3-Flash (`glm5_next_vision`): patch 14, merge 2, 448 x 448 native grid, `<|begin_of_image|>` (154830),
/// image pad (154854), `<|end_of_image|>` (154831).
pub const GLM5NEXT_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::Glm5Next,
    start: crucible_chat::glm5next::IMAGE_START_TOKEN_ID as i64,
    pad: crucible_chat::glm5next::IMAGE_TOKEN_ID as i64,
    end: crucible_chat::glm5next::IMAGE_END_TOKEN_ID as i64,
    unit: GLM_UNIT,
    min_pixels: 16 * GLM_UNIT * GLM_UNIT,
    max_pixels: 1792 * 1792,
    row_end: false,
    downsample_ratio: 0,
    per_image_max_tokens: 0,
};
/// DeepSeek-V4.1-Flash (`deepseek_v41_vision`): patch 14, 3x3 aligner downsample, `<｜deepseek_image｜>` (129264).
pub const DEEPSEEKV41_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::DeepseekV41,
    start: crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64,
    pad: crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64,
    end: crucible_chat::deepseekv41::IMAGE_TOKEN_ID as i64,
    unit: DEEPSEEKV41_PATCH,
    min_pixels: DEEPSEEKV41_MIN_PIXELS,
    max_pixels: DEEPSEEKV41_MAX_PIXELS,
    row_end: true,
    downsample_ratio: DEEPSEEKV41_DOWNSAMPLE,
    per_image_max_tokens: DEEPSEEKV41_MAX_IMAGE_TOKENS,
};
/// NemoChonk Nano and Flash (Pixtral): patch 14, merge 2, max 1540x1540, `[IMG]` (10) / `[IMG_BREAK]` (12) / `[IMG_END]` (13).
pub const NEMOCHONK_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::NemoChonk,
    start: crucible_chat::nemochonk::IMAGE as i64,
    pad: crucible_chat::nemochonk::IMAGE as i64,
    end: crucible_chat::nemochonk::IMAGE as i64,
    unit: NEMOCHONK_UNIT,
    min_pixels: NEMOCHONK_UNIT * NEMOCHONK_UNIT,
    max_pixels: NEMOCHONK_MAX_IMAGE_SIZE * NEMOCHONK_MAX_IMAGE_SIZE,
    row_end: true,
    downsample_ratio: 0,
    per_image_max_tokens: 0,
};
pub const NEMOCHONK_FLASH_TOWER_MISSING: &str =
    "this NemoChonk Flash checkpoint has no vision-tower.safetensors (give the file with --vision-tower)";
pub const HY4_TOWER_MISSING: &str = "the engine does not run the Hy4-flash vision tower yet";
pub const MAX_ASPECT: i64 = 200;
/// Decoding cost is bounded before the resize, as Halogen does.
pub const DECODE_FACTOR: i64 = 4;
/// The engine's kMaxImages (engine/model/flashnext/multimodal.h).
pub const MAX_IMAGES: i64 = 256;
pub const MAX_IMAGE_BYTES: i64 = 16 << 20;
pub const MAX_IMAGE_TOKENS: i64 = 262144;
/// Cumulative uncompressed RGB byte cap across all images in one request (256 MiB).
pub const MAX_REQUEST_RGB_BYTES: i64 = 256 << 20;
/// Up to 16 MiB of PNG metadata. NemoChonk also charges one byte per eight source pixels
/// because resizing narrow strips produces few output tokens.
pub const MAX_REQUEST_PNG_TEXT_BYTES: usize = 16 << 20;
const SOURCE_PIXELS_PER_BYTE: usize = 8;
const MAX_DECODE_BYTES: u64 = 512 << 20;
static DECODE_MEMORY: crate::service::ByteBudget = crate::service::ByteBudget::new(MAX_DECODE_BYTES, "image decode");
pub const VISION_BODY_MIB: i64 = 256;
pub const VISION_BODY_MIB_MAX: i64 = 1024;
pub const TOWER_MISSING: &str = concat!(
    "this checkpoint stores the vision tower as plain BF16 tensors (for example model.visual.blocks.0.attn.qkv.weight), ",
    "and the engine runs the EXL3 tower. Put the file vision_k6.safetensors in the model folder: ",
    "hf download turboderp/Qwen3.8-Flash-Next-exl3 vision_k6.safetensors --revision 4.05bpw_h6_ng6 --local-dir <model folder>. ",
    "The images are exact only when the weights of the HF tower are the stock weights; the engine does not compare them"
);
pub const QWEN4_TOWER_MISSING: &str = concat!(
    "this checkpoint stores the vision tower as plain BF16 tensors (for example model.visual.blocks.0.attn.qkv.weight), ",
    "and the engine runs the EXL3 tower. Put the EXL3 tower of this model in the model folder as vision_k6.safetensors: ",
    "docs/QWEN4.md shows how to make the file for Qwen4-35B-A3B. The Qwen3.8-Flash-Next tower does not fit. ",
    "The images are exact only when the weights of the HF tower are the stock weights; the engine does not compare them"
);
pub const DECODE_ERROR: &str = "The image could not be decoded.";

const VISION_INDEX_JSON_LIMITS: crucible_chat::pyjson::LoadLimits =
    crucible_chat::pyjson::LoadLimits::bounded(1_500_000, 192 << 20);

fn read_json_with_limits(path: &Path, limits: crucible_chat::pyjson::LoadLimits) -> Option<Value> {
    let text =
        crucible_chat::fs_bounded::read_regular_utf8_bounded(path, crate::cli::mtp_fetch::MAX_INDEX_BYTES).ok()?;
    crucible_chat::pyjson::loads_with_limits(&text, crucible_chat::pyjson::LoadOptions::default(), limits).ok()
}

/// hy4_format.is_hy4: the config (config.json, or config.k8.json of a K4-MC pack) names model_type hy_v4_flash.
pub fn is_hy4(folder: &Path) -> bool {
    let k4mc = read_json_with_limits(&folder.join("crucible_pack.json"), crucible_chat::fs_bounded::CONFIG_JSON_LIMITS)
        .is_some_and(|pack| pack.get("format").and_then(Value::as_str) == Some("hy4-exl3-mc"));
    let config = folder.join(if k4mc { "config.k8.json" } else { "config.json" });
    read_json_with_limits(&config, crucible_chat::fs_bounded::CONFIG_JSON_LIMITS)
        .is_some_and(|config| config.get("model_type").and_then(Value::as_str) == Some("hy_v4_flash"))
}

/// The text for a checkpoint with a plain HF tower and no vision_k6.safetensors. The Flash-Next tower does not fit Qwen4.
pub fn hf_tower_missing(checkpoint: &Path) -> &'static str {
    if crate::cli::formats::is_qwen4(checkpoint) {
        QWEN4_TOWER_MISSING
    } else {
        TOWER_MISSING
    }
}

/// tower_fault: the family's missing-tower text when --vision cannot run on this folder, else None. Reads the config and
/// the index only.
pub fn tower_fault(checkpoint: &Path) -> Option<&'static str> {
    if is_hy4(checkpoint) {
        return Some(HY4_TOWER_MISSING);
    }
    if crate::cli::formats::is_inkling2(checkpoint) {
        return Some(INKLING2_TOWER_MISSING);
    }
    if crate::cli::formats::is_muse_glimmer(checkpoint) {
        return crate::cli::formats::tower_fault(checkpoint);
    }
    if crate::cli::formats::is_deepseekv41(checkpoint) {
        return match crate::cli::formats::deepseekv41_config(checkpoint) {
            Ok(cfg) if cfg.has_vision => None,
            _ => Some(DEEPSEEKV41_TOWER_MISSING),
        };
    }
    if crucible_chat::nemochonk::is_nemochonk(checkpoint) {
        return crate::cli::formats::tower_fault(checkpoint);
    }
    if crate::cli::formats::is_glm5next(checkpoint) {
        return match crate::cli::formats::glm5next_config(checkpoint) {
            Ok(cfg) if cfg.vision.is_some() => None,
            _ => Some(GLM5NEXT_TOWER_MISSING),
        };
    }
    if checkpoint.join("vision_k6.safetensors").exists() {
        return None;
    }
    let index = read_json_with_limits(&checkpoint.join("model.safetensors.index.json"), VISION_INDEX_JSON_LIMITS)?;
    let names = index.get("weight_map")?.as_dict()?;
    if names.contains_key("model.visual.blocks.0.attn.qkv.weight")
        && !names.contains_key("model.visual.blocks.0.attn.q_proj.trellis")
    {
        return Some(hf_tower_missing(checkpoint));
    }
    None
}

/// One decoded image: the resized RGB pixels and their digest. Clones share the pixels.
#[derive(Clone, PartialEq, Eq)]
pub struct VisionImage {
    pub height: i64,
    pub width: i64,
    pub rgb: Arc<[u8]>,
    pub digest: String,
    pub unit: i64,
    pub row_end: bool,
    pub downsample_ratio: i64,
}

fn image_tokens(height: i64, width: i64, unit: i64, row_end: bool, downsample_ratio: i64) -> i64 {
    if downsample_ratio > 0 {
        let cells = |side: i64| {
            let patches = side / unit;
            patches / downsample_ratio + i64::from(patches % downsample_ratio != 0)
        };
        let (nh, nw) = (cells(height), cells(width));
        return nh * (nw + 1) + 2;
    }
    (height / unit) * (width / unit + i64::from(row_end))
}

fn max_rgb_bytes_per_token(family: VisionFamily) -> i128 {
    // Each output token covers at most one (unit * downsample_ratio)^2 pixel cell of 3-channel RGB.
    let cell = i128::from(family.unit.max(0)).saturating_mul(i128::from(family.downsample_ratio.max(1)));
    cell.saturating_mul(cell).saturating_mul(3)
}

impl VisionImage {
    pub fn tokens(&self) -> i64 {
        image_tokens(self.height, self.width, self.unit, self.row_end, self.downsample_ratio)
    }
}

impl fmt::Debug for VisionImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VisionImage")
            .field("height", &self.height)
            .field("width", &self.width)
            .field("rgb_len", &self.rgb.len())
            .field("digest", &self.digest)
            .field("unit", &self.unit)
            .field("row_end", &self.row_end)
            .field("downsample_ratio", &self.downsample_ratio)
            .finish()
    }
}

/// vision.VisionSettings
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionSettings {
    pub max_pixels: i64,
    pub max_images: i64,
    pub max_image_bytes: i64,
    pub max_image_tokens: i64,
    /// Whether the chat template renders parallel tool replies in call order.
    pub reorder_tool_results: bool,
    pub family: VisionFamily,
}

impl Default for VisionSettings {
    fn default() -> VisionSettings {
        VisionSettings {
            max_pixels: MAX_PIXELS,
            max_images: MAX_IMAGES,
            max_image_bytes: MAX_IMAGE_BYTES,
            max_image_tokens: MAX_IMAGE_TOKENS,
            reorder_tool_results: true,
            family: QWEN_VISION,
        }
    }
}

impl VisionSettings {
    /// The settings from dataclasses.asdict(VisionSettings(...)): the family is a nested dict. A missing field
    /// keeps its default.
    pub fn from_value(value: &Value) -> Result<VisionSettings, String> {
        let d = value.as_dict().ok_or("vision: a dict of the VisionSettings fields")?;
        let known =
            ["max_pixels", "max_images", "max_image_bytes", "max_image_tokens", "family", "reorder_tool_results"];
        if let Some(key) = d.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("vision: unknown field {key}"));
        }
        let int = |d: &Dict, key: &str, default: i64| -> Result<i64, String> {
            match d.get(key) {
                None => Ok(default),
                Some(v) => crate::pyval::as_int(Some(v)).ok_or(format!("vision: {key} must be an int")),
            }
        };
        let mut settings = VisionSettings::default();
        settings.max_pixels = int(d, "max_pixels", settings.max_pixels)?;
        settings.max_images = int(d, "max_images", settings.max_images)?;
        settings.max_image_bytes = int(d, "max_image_bytes", settings.max_image_bytes)?;
        settings.max_image_tokens = int(d, "max_image_tokens", settings.max_image_tokens)?;
        if settings.max_pixels < 0
            || settings.max_images < 0
            || settings.max_image_bytes < 0
            || settings.max_image_tokens < 0
        {
            return Err("vision: limits must be nonnegative".into());
        }
        if let Some(reorder) = d.get("reorder_tool_results") {
            let Value::Bool(reorder) = reorder else {
                return Err("vision: reorder_tool_results must be a bool".into());
            };
            settings.reorder_tool_results = *reorder;
        }
        if let Some(family) = d.get("family") {
            let f = family.as_dict().ok_or("vision: family must be a dict")?;
            let known_family = [
                "layout",
                "start",
                "pad",
                "end",
                "unit",
                "min_pixels",
                "max_pixels",
                "row_end",
                "downsample_ratio",
                "per_image_max_tokens",
            ];
            if let Some(key) = f.keys().find(|k| !known_family.contains(&k.as_str())) {
                return Err(format!("vision: unknown family field {key}"));
            }
            let explicit_layout = match f.get("layout") {
                None => None,
                Some(Value::Str(s)) => Some(VisionLayout::from_wire(s)?),
                Some(_) => return Err("vision: family.layout must be a string".into()),
            };
            let pad = int(f, "pad", IMAGE_PAD)?;
            let explicit_ds = match f.get("downsample_ratio") {
                None => None,
                Some(v) => Some(crate::pyval::as_int(Some(v)).ok_or("vision: family.downsample_ratio must be an int")?),
            };
            if explicit_ds.is_some_and(|ds| ds < 0) {
                return Err("vision: family downsample_ratio and per_image_max_tokens must be nonnegative".into());
            }
            let base = match explicit_layout {
                Some(VisionLayout::Qwen) => QWEN_VISION,
                Some(VisionLayout::Glm5Next) => GLM5NEXT_VISION,
                Some(VisionLayout::DeepseekV41) => DEEPSEEKV41_VISION,
                Some(VisionLayout::NemoChonk) => NEMOCHONK_VISION,
                Some(VisionLayout::MuseGlimmer) => MUSE_GLIMMER_VISION,
                None if explicit_ds.is_some_and(|ds| ds > 0) || pad == DEEPSEEKV41_VISION.pad => DEEPSEEKV41_VISION,
                None if pad == NEMOCHONK_VISION.pad => NEMOCHONK_VISION,
                None if pad == MUSE_GLIMMER_VISION.pad => MUSE_GLIMMER_VISION,
                None if pad == GLM5NEXT_VISION.pad => GLM5NEXT_VISION,
                None => QWEN_VISION,
            };
            let downsample_ratio = explicit_ds.unwrap_or(base.downsample_ratio);
            let per_image_max_tokens = int(f, "per_image_max_tokens", base.per_image_max_tokens)?;
            let unit = int(f, "unit", base.unit)?;
            if downsample_ratio < 0 || per_image_max_tokens < 0 {
                return Err("vision: family downsample_ratio and per_image_max_tokens must be nonnegative".into());
            }
            if downsample_ratio == 0 {
                if base.layout == VisionLayout::DeepseekV41 {
                    return Err("vision: deepseekv41 layout requires positive downsample_ratio".into());
                }
                if unit != base.unit {
                    return Err("vision: family.unit does not match the image token".into());
                }
            } else if base.layout != VisionLayout::DeepseekV41 {
                return Err("vision: only deepseekv41 layout supports positive downsample_ratio".into());
            } else if unit <= 0 || per_image_max_tokens < 4 {
                return Err("vision: deepseekv41 family requires positive unit and per_image_max_tokens >= 4".into());
            }
            settings.family = VisionFamily {
                layout: base.layout,
                start: int(f, "start", base.start)?,
                pad,
                end: int(f, "end", base.end)?,
                unit,
                min_pixels: int(f, "min_pixels", base.min_pixels)?,
                max_pixels: int(f, "max_pixels", base.max_pixels)?,
                row_end: match f.get("row_end") {
                    None => base.row_end,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => return Err("vision: family.row_end must be a bool".into()),
                },
                downsample_ratio,
                per_image_max_tokens,
            };
        }
        Ok(settings.bounded())
    }

    fn bounded(mut self) -> Self {
        if self.family.layout == VisionLayout::MuseGlimmer {
            self.max_images = self.max_images.min(MAX_IMAGES);
            self.max_image_tokens = self.max_image_tokens.min(MUSE_MAX_PROMPT_PATCHES);
            self.max_pixels = self.max_pixels.min(MUSE_GLIMMER_VISION.max_pixels);
        }
        self
    }

    /// The asdict value that from_value reads (ServiceOptions.vision holds it).
    pub fn to_value(&self) -> Value {
        let f = &self.family;
        let mut family = Dict::new();
        family.insert("layout".into(), Value::str(f.layout.as_wire()));
        family.insert("start".into(), Value::Int(f.start));
        family.insert("pad".into(), Value::Int(f.pad));
        family.insert("end".into(), Value::Int(f.end));
        let deepseek = f.layout == VisionLayout::DeepseekV41 || f.downsample_ratio > 0;
        if f.unit != UNIT || deepseek {
            family.insert("unit".into(), Value::Int(f.unit));
        }
        family.insert("min_pixels".into(), Value::Int(f.min_pixels));
        family.insert("max_pixels".into(), Value::Int(f.max_pixels));
        family.insert("row_end".into(), Value::Bool(f.row_end));
        if deepseek {
            family.insert("downsample_ratio".into(), Value::Int(f.downsample_ratio));
        }
        if f.per_image_max_tokens > 0 || deepseek {
            family.insert("per_image_max_tokens".into(), Value::Int(f.per_image_max_tokens));
        }
        let mut d = Dict::new();
        d.insert("max_pixels".into(), Value::Int(self.max_pixels));
        d.insert("max_images".into(), Value::Int(self.max_images));
        d.insert("max_image_bytes".into(), Value::Int(self.max_image_bytes));
        d.insert("max_image_tokens".into(), Value::Int(self.max_image_tokens));
        if !self.reorder_tool_results {
            d.insert("reorder_tool_results".into(), Value::Bool(false));
        }
        d.insert("family".into(), Value::Dict(family));
        Value::Dict(d)
    }
}

fn error(message: impl Into<String>) -> ApiError {
    ApiError::param(message, "messages")
}

fn check_dimensions(height: i64, width: i64) -> Result<(), ApiError> {
    if height.min(width) <= 0 {
        return Err(error("The image has a zero dimension."));
    }
    if height.max(width) as f64 / height.min(width) as f64 > MAX_ASPECT as f64 {
        return Err(error(format!("The image aspect ratio must be below {MAX_ASPECT}:1.")));
    }
    Ok(())
}

/// smart_resize(height, width, min_pixels, max_pixels) with Python's float rules (round half to even).
pub fn smart_resize(height: i64, width: i64, min_pixels: i64, max_pixels: i64) -> Result<(i64, i64), ApiError> {
    check_dimensions(height, width)?;
    if max_pixels < UNIT * UNIT {
        return Err(error("The image pixel limit must fit one vision patch."));
    }
    let unit = UNIT as f64;
    let nearest = |side: i64| UNIT.max(((side as f64 / unit).round_ties_even() as i64).saturating_mul(UNIT));
    let (mut h_bar, mut w_bar) = (nearest(height), nearest(width));
    let area = |h: i64, w: i64| i128::from(h) * i128::from(w);
    if area(h_bar, w_bar) < i128::from(min_pixels) {
        let beta = (min_pixels as f64 / area(height, width) as f64).sqrt();
        h_bar = (height as f64 * beta / unit).ceil() as i64 * UNIT;
        w_bar = (width as f64 * beta / unit).ceil() as i64 * UNIT;
    }
    if area(h_bar, w_bar) > i128::from(max_pixels) {
        let beta = (area(height, width) as f64 / max_pixels as f64).sqrt();
        h_bar = UNIT.max((height as f64 / beta / unit).floor() as i64 * UNIT);
        w_bar = UNIT.max((width as f64 / beta / unit).floor() as i64 * UNIT);
        if area(h_bar, w_bar) > i128::from(max_pixels) {
            if h_bar >= w_bar {
                h_bar = UNIT.max((max_pixels / w_bar / UNIT) * UNIT);
            } else {
                w_bar = UNIT.max((max_pixels / h_bar / UNIT) * UNIT);
            }
        }
    }
    Ok((h_bar, w_bar))
}

struct ResizedCanvas {
    height: i64,
    width: i64,
    content_h: i64,
    content_w: i64,
    pad_color: [u8; 3],
    offset_x: usize,
    offset_y: usize,
}

impl ResizedCanvas {
    /// The resized image fills the canvas.
    fn full((height, width): (i64, i64)) -> Self {
        Self { height, width, content_h: height, content_w: width, pad_color: [0, 0, 0], offset_x: 0, offset_y: 0 }
    }
}

/// Mistral mistral-common ImageEncoder._image_to_num_tokens: scale longest side to <= 1540,
/// round each side up to a multiple of 28 (patch_size * spatial_merge_size), and respect max_pixels.
pub fn nemochonk_resize(h0: i64, w0: i64, max_pixels: i64) -> Result<(i64, i64), ApiError> {
    check_dimensions(h0, w0)?;
    if max_pixels < NEMOCHONK_UNIT * NEMOCHONK_UNIT {
        return Err(error("The image pixel limit must fit one vision patch."));
    }
    let max_side = NEMOCHONK_MAX_IMAGE_SIZE as f64;
    let ratio = (h0 as f64 / max_side).max(w0 as f64 / max_side);
    let (mut w, mut h) = if ratio > 1.0 {
        (
            ((w0 as f64 / ratio).round_ties_even() as i64).max(1),
            ((h0 as f64 / ratio).round_ties_even() as i64).max(1),
        )
    } else {
        (w0, h0)
    };
    let mut w_tok = (w - 1) / NEMOCHONK_UNIT + 1;
    let mut h_tok = (h - 1) / NEMOCHONK_UNIT + 1;
    while (h_tok * NEMOCHONK_UNIT) * (w_tok * NEMOCHONK_UNIT) > max_pixels && (h_tok > 1 || w_tok > 1) {
        let cur = ((h_tok * NEMOCHONK_UNIT) * (w_tok * NEMOCHONK_UNIT)) as f64;
        let scale = (max_pixels as f64 / cur).sqrt();
        w = ((w as f64 * scale).floor() as i64).max(1);
        h = ((h as f64 * scale).floor() as i64).max(1);
        let nw = ((w - 1) / NEMOCHONK_UNIT + 1).min(w_tok);
        let nh = ((h - 1) / NEMOCHONK_UNIT + 1).min(h_tok);
        if nw == w_tok && nh == h_tok {
            if w_tok >= h_tok && w_tok > 1 {
                w_tok -= 1;
            } else if h_tok > 1 {
                h_tok -= 1;
            } else {
                break;
            }
        } else {
            w_tok = nw;
            h_tok = nh;
        }
    }
    Ok((h_tok * NEMOCHONK_UNIT, w_tok * NEMOCHONK_UNIT))
}

/// Transformers Glm5NextImageProcessor: align the canvas upward, fit the content without stretching,
/// then pad on the right and bottom. For a still image the temporal factor cancels out of both budgets.
fn glm_resize(h: i64, w: i64, min: i64, max: i64) -> Result<ResizedCanvas, ApiError> {
    check_dimensions(h, w)?;
    if max < GLM_UNIT * GLM_UNIT {
        return Err(error("The image pixel limit must fit one GLM patch."));
    }
    let align = |n: i64| ((n + GLM_UNIT - 1) / GLM_UNIT) * GLM_UNIT;
    let mut canvas = (align(h), align(w));
    if canvas.0 * canvas.1 < min {
        let scale = (min as f64 / (h * w) as f64).sqrt();
        canvas = (align((h as f64 * scale).ceil() as i64), align((w as f64 * scale).ceil() as i64));
    }
    if canvas.0 * canvas.1 > max {
        // Find the largest proportional content height whose aligned canvas fits the pixel cap.
        let (mut low, mut high) = (1, h);
        canvas = (GLM_UNIT, GLM_UNIT);
        while low <= high {
            let mid = (low + high) / 2;
            let candidate = (align(mid), align((w * mid / h).max(1)));
            if candidate.0 * candidate.1 <= max {
                canvas = candidate;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
    }
    let mut scale = (canvas.0 as f64 / h as f64).min(canvas.1 as f64 / w as f64);
    if h * w >= min {
        scale = scale.min(1.0);
    }
    let content = |n: i64, limit| ((n as f64 * scale) as i64).clamp(1, limit);
    Ok(ResizedCanvas {
        height: canvas.0,
        width: canvas.1,
        content_h: content(h, canvas.0),
        content_w: content(w, canvas.1),
        pad_color: [0, 0, 0],
        offset_x: 0,
        offset_y: 0,
    })
}

/// DeepSeek-V4.1-Flash (`inference/image_processor.py`): align to `patch_size`, shrink via `solve_resize_ratio`
/// when LLM tokens exceed `max_n_token`, and match Pillow `ImageOps.pad(..., color=(127, 127, 127))`.
fn solve_dsv41_resize_ratio(height: i64, width: i64, patch_size: i64, downsample_ratio: i64, max_n_token: i64) -> (i64, i64) {
    let aspect = height as f64 / width as f64;
    let max_w_float = ((max_n_token - 2) as f64 / aspect + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * aspect;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, (max_n_token - 3).max(1) * cell);
    }
    let beta = (max_w_float.floor() * cell as f64 / width as f64).min(max_h_float.floor() * cell as f64 / height as f64);
    let best_h = patch_size.max((height as f64 * beta / patch_size as f64).floor() as i64 * patch_size);
    let best_w = patch_size.max((width as f64 * beta / patch_size as f64).floor() as i64 * patch_size);
    (best_h, best_w)
}

fn deepseekv41_resize(
    h0: i64,
    w0: i64,
    min_pixels: i64,
    max_pixels: i64,
    patch_size: i64,
    downsample_ratio: i64,
    max_n_token: i64,
) -> Result<ResizedCanvas, ApiError> {
    check_dimensions(h0, w0)?;
    if patch_size <= 0 || downsample_ratio <= 0 || max_n_token < 4 || max_pixels / patch_size < patch_size {
        return Err(error("The image pixel limit must fit one vision patch."));
    }
    let mut w = w0;
    let mut h = h0;
    if w * h > 0 && w * h < min_pixels {
        let ratio = (min_pixels as f64 / (w * h) as f64).sqrt();
        w = ((w as f64 * ratio) as i64).max(1);
        h = ((h as f64 * ratio) as i64).max(1);
    }
    let align = |n: i64| ((n + patch_size - 1) / patch_size) * patch_size;
    let mut best_w = align(w);
    let mut best_h = align(h);
    if image_tokens(best_h, best_w, patch_size, true, downsample_ratio) > max_n_token {
        let (sh, sw) = solve_dsv41_resize_ratio(h, w, patch_size, downsample_ratio, max_n_token);
        best_h = sh;
        best_w = sw;
    }
    if best_h * best_w > max_pixels {
        let beta = (max_pixels as f64 / (best_h as f64 * best_w as f64)).sqrt();
        best_h = patch_size.max((best_h as f64 * beta / patch_size as f64).floor() as i64 * patch_size);
        best_w = patch_size.max((best_w as f64 * beta / patch_size as f64).floor() as i64 * patch_size);
        while best_h * best_w > max_pixels && (best_h > patch_size || best_w > patch_size) {
            if best_h >= best_w && best_h > patch_size {
                best_h -= patch_size;
            } else if best_w > patch_size {
                best_w -= patch_size;
            } else {
                break;
            }
        }
    }
    // Mirror Pillow ImageOps.contain + ImageOps.pad(..., color=(127, 127, 127), centering=(0.5, 0.5)).
    let im_ratio = w0 as f64 / h0 as f64;
    let dest_ratio = best_w as f64 / best_h as f64;
    let mut content_w = best_w;
    let mut content_h = best_h;
    if im_ratio != dest_ratio {
        if im_ratio > dest_ratio {
            let new_h = ((h0 as f64 / w0 as f64 * best_w as f64).round_ties_even() as i64).clamp(1, best_h);
            if new_h != best_h {
                content_h = new_h;
            }
        } else {
            let new_w = ((w0 as f64 / h0 as f64 * best_h as f64).round_ties_even() as i64).clamp(1, best_w);
            if new_w != best_w {
                content_w = new_w;
            }
        }
    }
    let offset_x = if content_w != best_w {
        ((best_w - content_w) as f64 * 0.5).round_ties_even() as usize
    } else {
        0
    };
    let offset_y = if content_w == best_w && content_h != best_h {
        ((best_h - content_h) as f64 * 0.5).round_ties_even() as usize
    } else {
        0
    };
    Ok(ResizedCanvas {
        height: best_h,
        width: best_w,
        content_h,
        content_w,
        pad_color: [127, 127, 127],
        offset_x,
        offset_y,
    })
}

/// image_digest: sha256 of struct.pack("<II", height, width) + rgb, in hex.
pub fn image_digest(height: i64, width: i64, rgb: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update((height as u32).to_le_bytes());
    hasher.update((width as u32).to_le_bytes());
    hasher.update(rgb);
    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// decode_url: a data: URL or bare base64 -> VisionImage. The server never fetches remote URLs.
pub fn decode_url(url: &str, settings: &VisionSettings, used_tokens: i64) -> Result<VisionImage, ApiError> {
    let mut png_text_budget = MAX_REQUEST_PNG_TEXT_BYTES;
    decode_url_with_png_budget(url, settings, used_tokens, &mut png_text_budget)
}

pub fn decode_url_with_png_budget(
    url: &str,
    settings: &VisionSettings,
    used_tokens: i64,
    png_text_budget: &mut usize,
) -> Result<VisionImage, ApiError> {
    if url.is_empty() {
        return Err(error("image_url.url must be a nonempty string."));
    }
    let starts_with = |prefix: &str| url.get(..prefix.len()).is_some_and(|s| s.eq_ignore_ascii_case(prefix));
    if starts_with("http://") || starts_with("https://") {
        return Err(error(
            "This server does not fetch image URLs. Send the image as a data: URL (data:image/png;base64,...).",
        ));
    }
    let mut payload = url;
    if starts_with("data:") {
        let (head, rest) = url.split_once(',').unwrap_or((url, ""));
        if !head.rsplit_once(';').is_some_and(|(_, flag)| flag.eq_ignore_ascii_case("base64")) {
            return Err(error("Only base64 data: URLs are supported for images."));
        }
        payload = rest;
    }
    // len() of a Python str counts code points.
    let length = payload.chars().count() as i64;
    if length * 3 / 4 > settings.max_image_bytes {
        return Err(error(format!("The encoded image is larger than {} bytes.", settings.max_image_bytes)));
    }
    let Some(raw) = b64decode(payload) else { return Err(error("The image data is not valid base64.")) };
    if raw.is_empty() {
        return Err(error("The image data is empty."));
    }
    decode_bytes_with_png_budget(&raw, settings, used_tokens, png_text_budget)
}

/// flatten_rgb: RGB of a loaded image. Transparent pixels go onto opaque white; images without transparency take
/// the plain convert path.
pub fn flatten_rgb(loaded: &pil::Loaded) -> pil::Res<pil::Im> {
    use pil::Mode;
    let keyed = matches!(loaded.mode, Mode::One | Mode::L | Mode::P | Mode::Rgb) && loaded.transparency.is_some();
    if !matches!(loaded.mode, Mode::Rgba | Mode::LA) && !keyed {
        return pil::convert::convert(&loaded.im, Mode::Rgb);
    }
    let converted;
    let rgba = if loaded.im.mode == Mode::Rgba {
        &loaded.im
    } else {
        converted = pil::convert::to_rgba(&loaded.im, loaded.mode, loaded.transparency.as_ref())?;
        &converted
    };
    // Both core modes use four bytes per pixel. Compositing already set every alpha byte to 255.
    let mut white = pil::convert::composite_on_white(rgba)?;
    white.mode = Mode::Rgb;
    Ok(white)
}

/// decode_bytes: the decode, the size and token checks, flatten_rgb, the resize and the digest.
pub fn decode_bytes(raw: &[u8], settings: &VisionSettings, used_tokens: i64) -> Result<VisionImage, ApiError> {
    let mut png_text_budget = MAX_REQUEST_PNG_TEXT_BYTES;
    decode_bytes_with_png_budget(raw, settings, used_tokens, &mut png_text_budget)
}

pub fn decode_bytes_with_png_budget(
    raw: &[u8],
    settings: &VisionSettings,
    used_tokens: i64,
    png_text_budget: &mut usize,
) -> Result<VisionImage, ApiError> {
    decode_with_budget(raw, settings, used_tokens, png_text_budget, &DECODE_MEMORY)
}

fn decode_with_budget(
    raw: &[u8],
    settings: &VisionSettings,
    used_tokens: i64,
    png_text_budget: &mut usize,
    memory: &crate::service::ByteBudget,
) -> Result<VisionImage, ApiError> {
    let settings = settings.bounded();
    let limit = settings.max_pixels.max(0).saturating_mul(DECODE_FACTOR);
    let too_large = || error(format!("The image is too large. The limit before resizing is {limit} pixels."));
    let failed = |e: pil::PilError| match e {
        pil::PilError::Bomb => too_large(),
        pil::PilError::Fail(_) => error(DECODE_ERROR),
    };
    let opened = pil::open_with_text_budget(raw, limit.max(0) as u64, png_text_budget).map_err(failed)?;
    let family = settings.family;
    let muse = family.layout == VisionLayout::MuseGlimmer;
    let orientation = if muse { opened.orientation(raw) } else { Default::default() };
    let (width, height) = orientation.size(opened.width, opened.height);
    let (width0, height0) = (width as i64, height as i64);
    if (width0 as i128) * (height0 as i128) > limit as i128 {
        return Err(error(format!("The image is {width0}x{height0}. The limit before resizing is {limit} pixels.")));
    }
    if muse && opened.is_animated(raw) {
        return Err(error("Muse-Glimmer accepts still images only."));
    }
    let ResizedCanvas { height, width, content_h, content_w, pad_color, offset_x, offset_y } = match family.layout {
        VisionLayout::DeepseekV41 if family.downsample_ratio > 0 => {
            let per_image_cap = if family.per_image_max_tokens > 0 {
                family.per_image_max_tokens
            } else {
                DEEPSEEKV41_MAX_IMAGE_TOKENS
            };
            deepseekv41_resize(
                height0,
                width0,
                family.min_pixels,
                settings.max_pixels,
                family.unit,
                family.downsample_ratio,
                per_image_cap,
            )?
        }
        VisionLayout::MuseGlimmer => muse::canvas(height0, width0, settings.max_pixels)?,
        VisionLayout::NemoChonk => ResizedCanvas::full(nemochonk_resize(height0, width0, settings.max_pixels)?),
        VisionLayout::Glm5Next => glm_resize(height0, width0, family.min_pixels, settings.max_pixels)?,
        VisionLayout::Qwen | VisionLayout::DeepseekV41 => {
            ResizedCanvas::full(smart_resize(height0, width0, family.min_pixels, settings.max_pixels)?)
        }
    };
    let tokens =
        used_tokens.saturating_add(image_tokens(height, width, family.unit, family.row_end, family.downsample_ratio));
    if tokens > settings.max_image_tokens {
        return Err(error(format!(
            "The images of this request need at least {tokens} tokens, which exceeds the context window of {} tokens. Send fewer or smaller images.",
            settings.max_image_tokens
        )));
    }
    let used_rgb_bytes = i128::from(used_tokens.max(0)).saturating_mul(max_rgb_bytes_per_token(family));
    let image_rgb_bytes = i128::from(height).saturating_mul(i128::from(width)).saturating_mul(3);
    if used_rgb_bytes.saturating_add(image_rgb_bytes) > i128::from(MAX_REQUEST_RGB_BYTES) {
        return Err(error(format!(
            "The images of this request exceed the decoded RGB memory limit of {} MiB. Send fewer or smaller images.",
            MAX_REQUEST_RGB_BYTES >> 20
        )));
    }
    let pixels = (width0 * height0) as usize;
    if family.layout == VisionLayout::NemoChonk {
        let charge = pixels.div_ceil(SOURCE_PIXELS_PER_BYTE);
        *png_text_budget = png_text_budget.checked_sub(charge).ok_or_else(|| {
            error("The images exceed the limit for source pixels and PNG metadata. Send fewer or smaller images.")
        })?;
    }
    // Allow three four-byte source buffers, the horizontal pass, the canvas, and two packed RGB copies.
    // The intermediate width and height can come from different grids.
    let scratch = 12 * pixels as i128
        + 4 * i128::from(content_w) * i128::from(height0)
        + 10 * i128::from(width) * i128::from(height);
    if scratch > i128::from(MAX_DECODE_BYTES) {
        return Err(too_large());
    }
    let _permit = memory.reserve(scratch as u64)?;
    let loaded = opened.load_with_text_budget(png_text_budget).map_err(failed)?;
    let mut image = if muse {
        pil::convert::convert(&loaded.im, pil::Mode::Rgb).and_then(|image| orientation.apply(image))
    } else {
        flatten_rgb(&loaded)
    }
    .map_err(failed)?;
    drop(loaded);
    if (content_w, content_h) != (width0, height0) {
        let resize = if muse { pil::resample::resize_lanczos } else { pil::resample::resize_bicubic };
        image = resize(&image, content_w as usize, content_h as usize).map_err(failed)?;
    }
    if (content_h, content_w) != (height, width) {
        let [r, g, b] = pad_color;
        image = image.pad(width as usize, height as usize, (offset_x, offset_y), [r, g, b, 255]).map_err(failed)?;
    }
    let rgb = pil::convert::rgb_bytes(&image).map_err(failed)?;
    if rgb.len() as i64 != height * width * 3 {
        return Err(error("The decoded image is not 3-channel RGB."));
    }
    let digest = image_digest(height, width, &rgb);
    Ok(VisionImage {
        height,
        width,
        rgb: rgb.into(),
        digest,
        unit: family.unit,
        row_end: family.row_end,
        downsample_ratio: family.downsample_ratio,
    })
}

/// image_url_of(item): the URL of one image content part, Some("") for a part whose URL is not a string, or None
/// for other parts.
pub fn image_url_of(item: &Dict) -> Result<Option<String>, ApiError> {
    let kind = item.get("type");
    let as_url = |value: Option<&Value>| match value {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    };
    // kind == name, or no type (a missing key or JSON null) and the key is present.
    let no_type = matches!(kind, None | Some(Value::Null));
    let is = |name: &str| matches!(kind, Some(Value::Str(s)) if s == name) || (no_type && item.contains_key(name));
    if is("image_url") {
        let mut value = item.get("image_url");
        if let Some(Value::Dict(inner)) = value {
            if inner.keys().any(|k| k != "url" && k != "detail") {
                return Err(error("image_url supports url and detail only."));
            }
            value = inner.get("url");
        }
        return Ok(Some(as_url(value)));
    }
    if is("image") {
        return Ok(Some(as_url(item.get("image"))));
    }
    Ok(None)
}

/// expand_pads on the token counts of the images: one template placeholder per image becomes that many pads.
/// Returns (expanded IDs, first-token offset of each image).
pub fn expand_pads_tokens(
    ids: &[i64],
    tokens: &[i64],
    family: &VisionFamily,
) -> Result<(Vec<i64>, Vec<i64>), ApiError> {
    if tokens.is_empty() {
        return Ok((ids.to_vec(), vec![]));
    }
    let muse = family.layout == VisionLayout::MuseGlimmer;
    if muse {
        muse::check_counts(tokens)?;
    }
    let pads: Vec<usize> = if family.bare_placeholder() {
        ids.iter().enumerate().filter_map(|(i, &id)| (id == family.pad).then_some(i)).collect()
    } else {
        (1..ids.len().saturating_sub(1))
            .filter(|&i| ids[i] == family.pad && ids[i - 1] == family.start && ids[i + 1] == family.end)
            .collect()
    };
    if pads.len() != tokens.len() {
        if muse {
            return Err(error("The Muse-Glimmer template must write one <|patch|> for each image."));
        }
        return Err(error(format!(
            "The chat template wrote {} image placeholders for {} images. Do not type <|vision_start|><|image_pad|><|vision_end|> in a message with images.",
            pads.len(),
            tokens.len()
        )));
    }
    let (mut out, mut offsets, mut previous) = (vec![], vec![], 0);
    for (&index, &count) in pads.iter().zip(tokens) {
        out.extend_from_slice(&ids[previous..index]);
        if muse {
            out.push(family.start);
        }
        offsets.push(out.len() as i64);
        out.extend(std::iter::repeat_n(family.pad, count.max(0) as usize));
        if muse {
            out.push(family.end);
        }
        previous = index + 1;
    }
    out.extend_from_slice(&ids[previous..]);
    Ok((out, offsets))
}

/// expand_pads(ids, images, family)
pub fn expand_pads(
    ids: &[i64],
    images: &[VisionImage],
    family: &VisionFamily,
) -> Result<(Vec<i64>, Vec<i64>), ApiError> {
    if family.layout == VisionLayout::NemoChonk {
        return expand_nemochonk_pads(ids, images);
    }
    let tokens: Vec<i64> = images.iter().map(VisionImage::tokens).collect();
    expand_pads_tokens(ids, &tokens, family)
}

/// Tekken v15 image layout: each `[IMG]` (10) placeholder expands to `([10]*w + [12])*h` with final `13`.
fn expand_nemochonk_pads(ids: &[i64], images: &[VisionImage]) -> Result<(Vec<i64>, Vec<i64>), ApiError> {
    if images.is_empty() {
        return Ok((ids.to_vec(), vec![]));
    }
    let img_id = i64::from(crucible_chat::nemochonk::IMAGE);
    let break_id = i64::from(crucible_chat::nemochonk::IMAGE_BREAK);
    let end_id = i64::from(crucible_chat::nemochonk::IMAGE_END);
    let pads: Vec<usize> = ids.iter().enumerate().filter_map(|(i, &id)| (id == img_id).then_some(i)).collect();
    if pads.len() != images.len() {
        return Err(error(format!(
            "The chat template wrote {} image placeholders for {} images.",
            pads.len(),
            images.len()
        )));
    }
    let (mut out, mut offsets, mut previous) = (vec![], vec![], 0);
    for (&index, img) in pads.iter().zip(images) {
        out.extend_from_slice(&ids[previous..index]);
        offsets.push(out.len() as i64);
        let h_tok = (img.height / NEMOCHONK_UNIT).max(1) as usize;
        let w_tok = (img.width / NEMOCHONK_UNIT).max(1) as usize;
        for r in 0..h_tok {
            out.extend(std::iter::repeat_n(img_id, w_tok));
            out.push(if r + 1 == h_tok { end_id } else { break_id });
        }
        previous = index + 1;
    }
    out.extend_from_slice(&ids[previous..]);
    Ok((out, offsets))
}

/// engine_images: one object per image, in prompt order. zip(strict=True) refuses lists of different lengths.
pub fn engine_images(images: &[VisionImage], offsets: &[i64], paths: &[String]) -> Result<Vec<Value>, String> {
    if images.len() != offsets.len() || images.len() != paths.len() {
        return Err("zip() arguments have different lengths".into());
    }
    Ok(images
        .iter()
        .zip(offsets)
        .zip(paths)
        .map(|((image, offset), path)| {
            let mut d = Dict::new();
            d.insert("offset".into(), Value::Int(*offset));
            d.insert("height".into(), Value::Int(image.height));
            d.insert("width".into(), Value::Int(image.width));
            d.insert("digest".into(), Value::Str(image.digest.clone()));
            d.insert("path".into(), Value::Str(path.clone()));
            Value::Dict(d)
        })
        .collect())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod vtf09_tests {
    use super::*;
    use std::ffi::CString;
    use std::fs::{self, OpenOptions};
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::OpenOptionsExt;
    use std::sync::mpsc;
    use std::time::Duration;

    #[test]
    fn vtf09_vision_read_json_rejects_fifo_and_oversized_config() {
        let dir = std::env::temp_dir().join(format!("crucible-vtf09-vision-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. FIFO at config.json must not block is_hy4 / read_json.
        let fifo = dir.join("config.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let dir_clone = dir.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(is_hy4(&dir_clone));
        });
        let got = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("vision::read_json blocked on FIFO");
            }
        };
        assert!(!got);
        fs::remove_file(&fifo).unwrap();

        // 2. 9 MiB valid JSON config.json succeeds (<= 64 MiB cap); > MAX_INDEX_BYTES is rejected.
        let prefix = br#"{"model_type":"hy_v4_flash"}"#;
        let mut nine = Vec::with_capacity(9 << 20);
        nine.extend_from_slice(prefix);
        nine.resize(9 << 20, b' ');
        fs::write(&fifo, &nine).unwrap();
        assert!(is_hy4(&dir), "9 MiB config.json (<= 64 MiB) must be parsed");

        let mut big_f = fs::File::create(&fifo).unwrap();
        std::io::Write::write_all(&mut big_f, prefix).unwrap();
        big_f.set_len(crate::cli::mtp_fetch::MAX_INDEX_BYTES + 1).unwrap();
        drop(big_f);
        assert!(!is_hy4(&dir), "oversized config.json (> MAX_INDEX_BYTES) must not be parsed");

        let _ = fs::remove_dir_all(&dir);
    }
}
