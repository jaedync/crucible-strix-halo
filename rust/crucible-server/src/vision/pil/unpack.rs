//! The unpackers of Pillow's Unpack.c that the five formats use: raw file bytes -> one row of image pixels.
use super::{fail, Mode, Res};

/// A shuffle function: write pixels pixels to out from input.
pub type Unpacker = fn(&mut [u8], &[u8], usize);

/// ImagingFindUnpacker(mode, rawmode): (bits per pixel, function), or ValueError.
pub fn find(mode: Mode, rawmode: &str) -> Res<(usize, Unpacker)> {
    let found: Option<(usize, Unpacker)> = match (mode, rawmode) {
        (Mode::One, "1") => Some((1, bits1)),
        (Mode::L, "L;2") => Some((2, l2)),
        (Mode::L, "L;4") => Some((4, l4)),
        (Mode::L, "L") | (Mode::P, "P") | (Mode::P, "L") => Some((8, copy1)),
        (Mode::LA, "LA") | (Mode::Rgba, "LA") => Some((16, la)),
        (Mode::P, "P;1") => Some((1, p1)),
        (Mode::P, "P;2") => Some((2, p2)),
        (Mode::P, "P;4") => Some((4, p4)),
        (Mode::Rgb, "RGB") => Some((24, rgb)),
        (Mode::Rgb, "RGB;16B") => Some((48, rgb16b)),
        (Mode::Rgb, "BGR") | (Mode::Rgba, "BGR") => Some((24, bgr)),
        (Mode::Rgb, "BGR;15") => Some((16, bgr15)),
        (Mode::Rgb, "BGR;16") => Some((16, bgr16)),
        (Mode::Rgb, "RGBX") | (Mode::Rgba, "RGBA") | (Mode::Cmyk, "CMYK") => Some((32, copy4)),
        (Mode::Rgb, "BGRX") => Some((32, bgrx)),
        (Mode::Rgb, "BGXR") => Some((32, bgxr)),
        (Mode::Rgb, "XBGR") => Some((32, xbgr)),
        (Mode::Rgba, "LA;16B") => Some((32, la16b)),
        (Mode::Rgba, "RGBA;16B") => Some((64, rgba16b)),
        (Mode::Rgba, "BGRA") => Some((32, bgra)),
        (Mode::Rgba, "BGAR") => Some((32, bgar)),
        (Mode::Rgba, "ABGR") => Some((32, abgr)),
        (Mode::Cmyk, "CMYK;I") => Some((32, cmyk_i)),
        (Mode::I16, "I;16B") => Some((16, i16b)),
        _ => None,
    };
    match found {
        Some(entry) => Ok(entry),
        None => fail(format!("unknown raw mode {rawmode} for {}", mode.name())),
    }
}

/// Packed pixels, most significant bits first: each value of "bits" bits goes through map.
fn packed(out: &mut [u8], input: &[u8], pixels: usize, bits: usize, map: impl Fn(u8) -> u8) {
    let per_byte = 8 / bits;
    let mask = ((1u16 << bits) - 1) as u8;
    for i in 0..pixels {
        let byte = input[i / per_byte];
        let shift = 8 - bits * (i % per_byte + 1);
        out[i] = map((byte >> shift) & mask);
    }
}

/// unpack1: bits, white is non-zero.
pub fn bits1(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 1, |v| if v != 0 { 255 } else { 0 });
}

pub fn l2(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 2, |v| v * 0x55);
}

pub fn l4(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 4, |v| v * 0x11);
}

pub fn p1(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 1, |v| v);
}

pub fn p2(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 2, |v| v);
}

pub fn p4(out: &mut [u8], input: &[u8], pixels: usize) {
    packed(out, input, pixels, 4, |v| v);
}

pub fn copy1(out: &mut [u8], input: &[u8], pixels: usize) {
    out[..pixels].copy_from_slice(&input[..pixels]);
}

pub fn copy4(out: &mut [u8], input: &[u8], pixels: usize) {
    out[..4 * pixels].copy_from_slice(&input[..4 * pixels]);
}

/// Four output bytes per pixel from "step" input bytes: f maps the input pixel to the output pixel.
fn quads(out: &mut [u8], input: &[u8], pixels: usize, step: usize, f: impl Fn(&[u8]) -> [u8; 4]) {
    for i in 0..pixels {
        out[i * 4..i * 4 + 4].copy_from_slice(&f(&input[i * step..i * step + step]));
    }
}

/// unpackLA and unpackRGBALA: gray, gray, gray, alpha.
pub fn la(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 2, |p| [p[0], p[0], p[0], p[1]]);
}

pub fn la16b(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[0], p[0], p[0], p[2]]);
}

/// ImagingUnpackRGB: the fourth byte is 255.
pub fn rgb(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 3, |p| [p[0], p[1], p[2], 255]);
}

pub fn rgb16b(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 6, |p| [p[0], p[2], p[4], 255]);
}

pub fn bgr(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 3, |p| [p[2], p[1], p[0], 255]);
}

pub fn bgr15(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 2, |p| {
        let pixel = u32::from(p[0]) + (u32::from(p[1]) << 8);
        let b = (pixel & 31) * 255 / 31;
        let g = ((pixel >> 5) & 31) * 255 / 31;
        let r = ((pixel >> 10) & 31) * 255 / 31;
        [r as u8, g as u8, b as u8, 255]
    });
}

pub fn bgr16(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 2, |p| {
        let pixel = u32::from(p[0]) + (u32::from(p[1]) << 8);
        let b = (pixel & 31) * 255 / 31;
        let g = ((pixel >> 5) & 63) * 255 / 63;
        let r = ((pixel >> 11) & 31) * 255 / 31;
        [r as u8, g as u8, b as u8, 255]
    });
}

pub fn bgrx(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[2], p[1], p[0], 255]);
}

pub fn bgxr(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[3], p[1], p[0], 255]);
}

pub fn xbgr(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[3], p[2], p[1], 255]);
}

pub fn rgba16b(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 8, |p| [p[0], p[2], p[4], p[6]]);
}

pub fn bgra(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[2], p[1], p[0], p[3]]);
}

pub fn bgar(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[3], p[1], p[0], p[2]]);
}

pub fn abgr(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [p[3], p[2], p[1], p[0]]);
}

/// unpackCMYKI: inverted bytes.
pub fn cmyk_i(out: &mut [u8], input: &[u8], pixels: usize) {
    quads(out, input, pixels, 4, |p| [!p[0], !p[1], !p[2], !p[3]]);
}

/// unpackI16B_I16: big-endian file values, little-endian in memory.
pub fn i16b(out: &mut [u8], input: &[u8], pixels: usize) {
    for i in 0..pixels {
        out[i * 2] = input[i * 2 + 1];
        out[i * 2 + 1] = input[i * 2];
    }
}
