//! The image calls of server/tool_requests.py message_content: image_url_of on the dict parts, and decode_url with the
//! request's image count limit. The port of server/vision.py is in crate::vision.
use crate::error::ApiError;
use crate::vision::{self, VisionImage, VisionSettings};
use crucible_chat::Value;

/// image_url_of(part) if isinstance(part, dict) else None
pub fn image_url_of(part: &Value) -> Result<Option<String>, ApiError> {
    match part.as_dict() {
        Some(item) => vision::image_url_of(item),
        None => Ok(None),
    }
}

/// The max_images check, then decode_url(url, vision, sum(image.tokens for image in images)).
/// vision: the Service option (VisionSettings::to_value); rpc.rs checks it when the service starts.
pub fn decode_url(url: &str, vision: &Value, images: &[VisionImage]) -> Result<VisionImage, ApiError> {
    let mut png_text_budget = vision::MAX_REQUEST_PNG_TEXT_BYTES;
    decode_url_with_png_budget(url, vision, images, &mut png_text_budget)
}

pub fn decode_url_with_png_budget(
    url: &str,
    vision: &Value,
    images: &[VisionImage],
    png_text_budget: &mut usize,
) -> Result<VisionImage, ApiError> {
    let settings = VisionSettings::from_value(vision).map_err(|message| ApiError::status(message, 500))?;
    if images.len() as i64 >= settings.max_images {
        return Err(ApiError::param(
            format!("A request can contain at most {} images.", settings.max_images),
            "messages",
        ));
    }
    let used: i64 = images.iter().map(VisionImage::tokens).sum();
    vision::decode_url_with_png_budget(url, &settings, used, png_text_budget)
}

/// The key of a VisionImage in the Request value that the test adapter reads (server/tests/rust_parity/codec.py).
pub const IMAGE_KEY: &str = "__vision_image__";

/// A VisionImage as a value: {"__vision_image__": {height, width, digest, row_end, rgb (base64)}}.
pub fn image_value(image: &VisionImage) -> Value {
    use base64::Engine;
    let mut fields = crucible_chat::Dict::new();
    fields.insert("height".into(), Value::Int(image.height));
    fields.insert("width".into(), Value::Int(image.width));
    fields.insert("digest".into(), Value::Str(image.digest.clone()));
    fields.insert("row_end".into(), Value::Bool(image.row_end));
    if image.unit != vision::UNIT {
        fields.insert("unit".into(), Value::Int(image.unit));
    }
    if image.downsample_ratio > 0 {
        fields.insert("downsample_ratio".into(), Value::Int(image.downsample_ratio));
    }
    fields.insert("rgb".into(), Value::Str(base64::engine::general_purpose::STANDARD.encode(&image.rgb)));
    let mut outer = crucible_chat::Dict::new();
    outer.insert(IMAGE_KEY.into(), Value::Dict(fields));
    Value::Dict(outer)
}

/// The VisionImage of image_value, or None for any other value.
pub fn image_of_value(value: &Value) -> Option<VisionImage> {
    use base64::Engine;
    let fields = value.get(IMAGE_KEY)?;
    let int = |key: &str| crate::pyval::as_int(fields.get(key));
    let rgb = base64::engine::general_purpose::STANDARD.decode(fields.get("rgb")?.as_str()?).ok()?;
    let downsample_ratio = match fields.get("downsample_ratio") {
        None => 0,
        Some(v) => crate::pyval::as_int(Some(v)).filter(|&r| r >= 0)?,
    };
    let unit = match fields.get("unit") {
        None | Some(Value::Int(vision::UNIT)) => vision::UNIT,
        Some(Value::Int(vision::GLM_UNIT)) => vision::GLM_UNIT,
        Some(Value::Int(u)) if downsample_ratio > 0 && *u > 0 => *u,
        _ => return None,
    };
    Some(VisionImage {
        height: int("height")?,
        width: int("width")?,
        rgb: rgb.into(),
        digest: fields.get("digest")?.as_str()?.to_string(),
        unit,
        row_end: matches!(fields.get("row_end"), Some(Value::Bool(true))),
        downsample_ratio,
    })
}
