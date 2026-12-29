//! Muse-Glimmer uses the merged grid to select the resize, before the encoder sees RGB8.
use super::{error, ApiError, ResizedCanvas, VisionFamily, VisionLayout, MAX_ASPECT, MAX_IMAGES};
use crucible_chat::muse_glimmer as tokens;

const UNIT: i64 = 28;
/// The encoder maps 0..=255 to -1..=1, so this gray is about zero.
const PAD_COLOR: [u8; 3] = [128; 3];
pub const MAX_PROMPT_PATCHES: i64 = 16_384;
pub const MUSE_GLIMMER_VISION: VisionFamily = VisionFamily {
    layout: VisionLayout::MuseGlimmer,
    start: tokens::IMAGE_START_TOKEN_ID as i64,
    pad: tokens::PATCH_TOKEN_ID as i64,
    end: tokens::IMAGE_END_TOKEN_ID as i64,
    unit: UNIT,
    min_pixels: UNIT * UNIT,
    max_pixels: 4096 * UNIT * UNIT,
    row_end: false,
    downsample_ratio: 0,
    per_image_max_tokens: 4096,
};

pub(super) fn check_counts(counts: &[i64]) -> Result<(), ApiError> {
    if counts.len() > MAX_IMAGES as usize
        || counts.iter().any(|n| !(1..=MUSE_GLIMMER_VISION.per_image_max_tokens).contains(n))
        || counts.iter().sum::<i64>() > MAX_PROMPT_PATCHES
    {
        return Err(error("Use at most 256 still images, 4096 patches per image and 16384 patches per prompt."));
    }
    Ok(())
}

// HF takes min() over a Python set of four pairs. Equal errors are common for squares.
// Reproduce the 64-bit CPython tuple hash and the initial eight slots, including collisions.
fn candidate_order(y: f64, x: f64) -> [Option<(i64, i64)>; 8] {
    const PRIME1: u64 = 11_400_714_785_074_694_791;
    const PRIME2: u64 = 14_029_467_366_897_019_727;
    const PRIME5: u64 = 2_870_177_450_012_600_261;
    let mut slots = [None; 8];
    for h in [y.floor() as i64, y.ceil() as i64] {
        for w in [x.floor() as i64, x.ceil() as i64] {
            let mut hash = PRIME5;
            for side in [h, w] {
                hash = hash.wrapping_add((side as u64).wrapping_mul(PRIME2)).rotate_left(31).wrapping_mul(PRIME1);
            }
            hash = hash.wrapping_add(2 ^ (PRIME5 ^ 3_527_539));
            let mut index = hash as usize & 7;
            while slots[index].is_some() && slots[index] != Some((h, w)) {
                hash >>= 5;
                index = (index * 5 + 1 + hash as usize) & 7;
            }
            slots[index] = Some((h, w));
        }
    }
    slots
}

fn patch_cap(max_pixels: i64) -> Result<i64, ApiError> {
    let cap = (max_pixels / (UNIT * UNIT)).min(MUSE_GLIMMER_VISION.per_image_max_tokens);
    if cap < 1 {
        return Err(error("The image pixel limit must fit one vision patch."));
    }
    Ok(cap)
}

pub(super) fn resize(height: i64, width: i64, max_pixels: i64) -> Result<(i64, i64), ApiError> {
    if height <= 0 || width <= 0 {
        return Err(error("The image has a zero dimension."));
    }
    let cap = patch_cap(max_pixels)?;
    let (mut y, mut x) = (height as f64 / UNIT as f64, width as f64 / UNIT as f64);
    if y * x > cap as f64 {
        let ratio = x / y;
        y = (cap as f64 / ratio).sqrt();
        x = y * ratio;
    }
    let aspect = height as f64 / width as f64;
    let (h, w) = candidate_order(y, x)
        .into_iter()
        .flatten()
        .filter(|&(h, w)| h > 0 && w > 0 && h <= cap / w)
        .min_by(|&(h, w), &(a, b)| {
            (h as f64 / w as f64 - aspect).abs().total_cmp(&(a as f64 / b as f64 - aspect).abs())
        })
        // For a sub-cell side, HF's round-to-one fallback can overflow the engine limit.
        .unwrap_or(if height > width { (cap, 1) } else { (1, cap) });
    Ok((h * UNIT, w * UNIT))
}

/// The processor's resize for an aspect ratio up to MAX_ASPECT:1. A longer strip goes to the center of a gray canvas of
/// at most MAX_ASPECT:1. If it does not fit, it shrinks with its aspect ratio, to a short side of at least one pixel.
pub(super) fn canvas(height: i64, width: i64, max_pixels: i64) -> Result<ResizedCanvas, ApiError> {
    let (long, short) = (height.max(width), height.min(width));
    if short <= 0 || long <= short.saturating_mul(MAX_ASPECT) {
        return Ok(ResizedCanvas::full(resize(height, width, max_pixels)?));
    }
    let cap = patch_cap(max_pixels)?;
    let long_cells = long / UNIT + i64::from(long % UNIT != 0);
    // The longest grid keeps the most detail. The first grid of that length uses the fewest tokens.
    let (mut cells, mut rows) = (0, 0);
    for candidate in 1..=cap {
        let fit = long_cells.min(MAX_ASPECT * candidate).min(cap / candidate);
        if fit > cells {
            (cells, rows) = (fit, candidate);
        }
    }
    let content_long = long.min(cells * UNIT);
    let content_short = ((short as f64 * content_long as f64 / long as f64).round() as i64).max(1);
    let (height, width, content_h, content_w) = if width > height {
        (rows * UNIT, cells * UNIT, content_short, content_long)
    } else {
        (cells * UNIT, rows * UNIT, content_long, content_short)
    };
    Ok(ResizedCanvas {
        height,
        width,
        content_h,
        content_w,
        pad_color: PAD_COLOR,
        offset_x: ((width - content_w) / 2) as usize,
        offset_y: ((height - content_h) / 2) as usize,
    })
}
