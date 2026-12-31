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

/// The PIXELS pixels of one packed byte, most significant bits first: each value is multiplied by scale.
#[inline(always)]
const fn spread<const PIXELS: usize>(byte: u8, scale: u8) -> [u8; PIXELS] {
    let bits = 8 / PIXELS;
    let mut pixels = [0; PIXELS];
    let mut at = 0;
    while at < PIXELS {
        let value = byte << (bits * at) >> (8 - bits);
        pixels[at] = value * scale;
        at += 1;
    }
    pixels
}

/// spread of every byte.
const fn spread_table<const PIXELS: usize>(scale: u8) -> [[u8; PIXELS]; 256] {
    let mut table = [[0; PIXELS]; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = spread(byte as u8, scale);
        byte += 1;
    }
    table
}

/// Packed pixels: pixels_of gives the PIXELS pixels of one input byte. The last byte can hold fewer pixels.
#[inline(always)]
fn packed<const PIXELS: usize>(
    out: &mut [u8],
    input: &[u8],
    pixels: usize,
    pixels_of: impl Fn(u8) -> [u8; PIXELS],
) {
    let input = &input[..pixels.div_ceil(PIXELS)];
    let (groups, rest) = out[..pixels].as_chunks_mut::<PIXELS>();
    for (group, &byte) in groups.iter_mut().zip(input) {
        *group = pixels_of(byte);
    }
    if let Some(&last) = input.last().filter(|_| !rest.is_empty()) {
        rest.copy_from_slice(&pixels_of(last)[..rest.len()]);
    }
}

/// unpack1: bits, white is non-zero.
pub fn bits1(out: &mut [u8], input: &[u8], pixels: usize) {
    static TABLE: [[u8; 8]; 256] = spread_table(0xff);
    packed(out, input, pixels, |byte| TABLE[usize::from(byte)]);
}

pub fn l2(out: &mut [u8], input: &[u8], pixels: usize) {
    static TABLE: [[u8; 4]; 256] = spread_table(0x55);
    packed(out, input, pixels, |byte| TABLE[usize::from(byte)]);
}

/// With two pixels in a byte, the compiler makes vector code that is faster than a table.
pub fn l4(out: &mut [u8], input: &[u8], pixels: usize) {
    packed::<2>(out, input, pixels, |byte| spread(byte, 0x11));
}

pub fn p1(out: &mut [u8], input: &[u8], pixels: usize) {
    static TABLE: [[u8; 8]; 256] = spread_table(1);
    packed(out, input, pixels, |byte| TABLE[usize::from(byte)]);
}

pub fn p2(out: &mut [u8], input: &[u8], pixels: usize) {
    static TABLE: [[u8; 4]; 256] = spread_table(1);
    packed(out, input, pixels, |byte| TABLE[usize::from(byte)]);
}

pub fn p4(out: &mut [u8], input: &[u8], pixels: usize) {
    packed::<2>(out, input, pixels, |byte| spread(byte, 1));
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

/// The source of an output byte that is always 255.
pub const FULL: i8 = -1;

/// Four output bytes per pixel from STEP input bytes. R, G, B and A name the input byte of each output byte, or FULL.
pub fn reorder<const STEP: usize, const R: i8, const G: i8, const B: i8, const A: i8>(
    out: &mut [u8],
    input: &[u8],
    pixels: usize,
) {
    let (out, input) = (&mut out[..4 * pixels], &input[..STEP * pixels]);
    let done = reorder_vector::<STEP, R, G, B, A>(out, input);
    quads(&mut out[4 * done..], &input[STEP * done..], pixels - done, STEP, |p| {
        [R, G, B, A].map(|from| if from == FULL { 255 } else { p[from as usize] })
    });
}

/// The first pixels with vector code when the CPU has it. Returns the number of pixels that it wrote.
fn reorder_vector<const STEP: usize, const R: i8, const G: i8, const B: i8, const A: i8>(
    out: &mut [u8],
    input: &[u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { reorder_avx2::<STEP, R, G, B, A>(out, input) };
    }
    let _ = (out, input);
    0
}

/// The input pixels that one 128-bit lane takes.
#[cfg(target_arch = "x86_64")]
const fn lane_pixels(step: usize) -> usize {
    if step <= 4 { 4 } else { 2 }
}

/// The shuffle of the pixels in each 128-bit lane. A negative index gives 0.
#[cfg(target_arch = "x86_64")]
const fn lane_shuffle(step: usize, from: [i8; 4]) -> [i8; 32] {
    let mut shuffle = [-1; 32];
    let mut at = 0;
    while at < 32 {
        let first = at % 16 / 4 * step;
        if from[at % 4] != FULL && at % 16 / 4 < lane_pixels(step) {
            shuffle[at] = first as i8 + from[at % 4];
        }
        at += 1;
    }
    shuffle
}

/// Eight pixels at a time. Returns the number of pixels that it wrote.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn reorder_avx2<const STEP: usize, const R: i8, const G: i8, const B: i8, const A: i8>(
    out: &mut [u8],
    input: &[u8],
) -> usize {
    use std::arch::x86_64::*;
    const PIXELS: usize = 8;
    const { assert!(STEP <= 8, "two pixels do not fit in one lane") };
    let lane = const { lane_pixels(STEP) };
    let shuffle: &[i8; 32] = const { &lane_shuffle(STEP, [R, G, B, A]) };
    let full = [R, G, B, A].map(|from| if from == FULL { 255 } else { 0 });
    // SAFETY: the array has 32 bytes and the load needs no alignment.
    let shuffle = unsafe { _mm256_loadu_si256(shuffle.as_ptr().cast()) };
    let full = _mm256_set1_epi32(i32::from_le_bytes(full));
    let mut done = 0;
    for quads in out.as_chunks_mut::<{ 4 * PIXELS }>().0 {
        // Loads of 16 bytes, one lane of pixels apart: the last pixels of a row can be too near the end of the input.
        let Some(bytes) = input.get(STEP * done..STEP * (done + PIXELS - lane) + 16) else { break };
        // The four output pixels from pixel "first" on, and the four after them. With two pixels in a lane, they are in
        // the low half of each lane.
        let shuffled = |first: usize| {
            // SAFETY: first is at most PIXELS - 4 - lane, so both loads are inside the bytes. They need no alignment.
            let (low, high) = unsafe {
                let at = |pixel: usize| _mm_loadu_si128(bytes.as_ptr().add(STEP * pixel).cast());
                (at(first), at(first + 4))
            };
            _mm256_shuffle_epi8(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high), shuffle)
        };
        let pixels = if lane == 4 { shuffled(0) } else { _mm256_unpacklo_epi64(shuffled(0), shuffled(2)) };
        // SAFETY: the store is inside the 32 bytes and needs no alignment.
        unsafe { _mm256_storeu_si256(quads.as_mut_ptr().cast(), _mm256_or_si256(pixels, full)) };
        done += PIXELS;
    }
    done
}

/// unpackLA and unpackRGBALA: gray, gray, gray, alpha.
pub fn la(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<2, 0, 0, 0, 1>(out, input, pixels);
}

pub fn la16b(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 0, 0, 0, 2>(out, input, pixels);
}

/// ImagingUnpackRGB: the fourth byte is 255.
pub fn rgb(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<3, 0, 1, 2, FULL>(out, input, pixels);
}

pub fn rgb16b(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<6, 0, 2, 4, FULL>(out, input, pixels);
}

pub fn bgr(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<3, 2, 1, 0, FULL>(out, input, pixels);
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
    reorder::<4, 2, 1, 0, FULL>(out, input, pixels);
}

pub fn bgxr(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 3, 1, 0, FULL>(out, input, pixels);
}

pub fn xbgr(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 3, 2, 1, FULL>(out, input, pixels);
}

pub fn rgba16b(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<8, 0, 2, 4, 6>(out, input, pixels);
}

pub fn bgra(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 2, 1, 0, 3>(out, input, pixels);
}

pub fn bgar(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 3, 1, 0, 2>(out, input, pixels);
}

pub fn abgr(out: &mut [u8], input: &[u8], pixels: usize) {
    reorder::<4, 3, 2, 1, 0>(out, input, pixels);
}

/// unpackCMYKI: inverted bytes.
pub fn cmyk_i(out: &mut [u8], input: &[u8], pixels: usize) {
    for (out, byte) in out[..4 * pixels].iter_mut().zip(&input[..4 * pixels]) {
        *out = !byte;
    }
}

/// unpackI16B_I16: big-endian file values, little-endian in memory.
pub fn i16b(out: &mut [u8], input: &[u8], pixels: usize) {
    let input = input[..2 * pixels].as_chunks::<2>().0;
    for (out, [high, low]) in out[..2 * pixels].as_chunks_mut::<2>().0.iter_mut().zip(input) {
        *out = [*low, *high];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Order = fn(&[u8]) -> [u8; 4];

    /// The byte orders of Unpack.c, one pixel at a time.
    const ORDERS: [(Mode, &str, Order); 14] = [
        (Mode::Rgb, "RGB;16B", |p| [p[0], p[2], p[4], 255]),
        (Mode::Rgba, "RGBA;16B", |p| [p[0], p[2], p[4], p[6]]),
        (Mode::Cmyk, "CMYK;I", |p| [!p[0], !p[1], !p[2], !p[3]]),
        (Mode::Rgb, "RGB", |p| [p[0], p[1], p[2], 255]),
        (Mode::Rgb, "BGR", |p| [p[2], p[1], p[0], 255]),
        (Mode::Rgba, "BGR", |p| [p[2], p[1], p[0], 255]),
        (Mode::Rgb, "BGRX", |p| [p[2], p[1], p[0], 255]),
        (Mode::Rgb, "BGXR", |p| [p[3], p[1], p[0], 255]),
        (Mode::Rgb, "XBGR", |p| [p[3], p[2], p[1], 255]),
        (Mode::Rgba, "BGRA", |p| [p[2], p[1], p[0], p[3]]),
        (Mode::Rgba, "BGAR", |p| [p[3], p[1], p[0], p[2]]),
        (Mode::Rgba, "ABGR", |p| [p[3], p[2], p[1], p[0]]),
        (Mode::LA, "LA", |p| [p[0], p[0], p[0], p[1]]),
        (Mode::Rgba, "LA;16B", |p| [p[0], p[0], p[0], p[2]]),
    ];

    #[test]
    fn each_byte_order_equals_the_scalar_code_for_each_width() {
        for (mode, rawmode, order) in ORDERS {
            let (bits, unpacker) = find(mode, rawmode).unwrap();
            for pixels in 0..=70 {
                // Slices of the exact size: a read past the last pixel has no bytes to find.
                let input: Vec<u8> = (0..bits / 8 * pixels).map(|i| (i * 37 + i / 256 + 11) as u8).collect();
                // The bytes after the row stay as they were.
                let mut out = vec![7; 4 * pixels + 32];
                unpacker(&mut out, &input, pixels);
                let expected: Vec<u8> = input.chunks_exact(bits / 8).flat_map(order).collect();
                assert_eq!(out[..4 * pixels], expected, "{rawmode} {pixels} pixels");
                assert_eq!(out[4 * pixels..], [7; 32], "{rawmode} {pixels} pixels");
            }
        }
    }

    /// The value of each pixel from its bits, one pixel at a time.
    #[test]
    fn each_packed_mode_equals_the_scalar_code_for_each_byte_and_width() {
        let modes = [
            (Mode::One, "1", 255),
            (Mode::L, "L;2", 0x55),
            (Mode::L, "L;4", 0x11),
            (Mode::P, "P;1", 1),
            (Mode::P, "P;2", 1),
            (Mode::P, "P;4", 1),
        ];
        for (mode, rawmode, scale) in modes {
            let (bits, unpacker) = find(mode, rawmode).unwrap();
            // The last width reads each byte value.
            for pixels in (0..=70).chain([256 * 8 / bits]) {
                let input: Vec<u8> = (0..(pixels * bits).div_ceil(8)).map(|i| (i * 37 + 11) as u8).collect();
                let mut out = vec![7; pixels + 32];
                unpacker(&mut out, &input, pixels);
                let expected: Vec<u8> = (0..pixels)
                    .map(|i| {
                        let shift = 8 - bits * (i % (8 / bits) + 1);
                        ((input[i * bits / 8] >> shift) & ((1 << bits) - 1) as u8) * scale
                    })
                    .collect();
                assert_eq!(out[..pixels], expected, "{rawmode} {pixels} pixels");
                assert_eq!(out[pixels..], [7; 32], "{rawmode} {pixels} pixels");
            }
        }
    }

    #[test]
    fn a_big_endian_value_changes_its_byte_order() {
        for pixels in 0..=70 {
            let input: Vec<u8> = (0..2 * pixels).map(|i| (i * 37 + 11) as u8).collect();
            let mut out = vec![7; 2 * pixels + 32];
            i16b(&mut out, &input, pixels);
            let expected: Vec<u8> = input.chunks(2).flat_map(|pair| [pair[1], pair[0]]).collect();
            assert_eq!(out, [&expected[..], &[7; 32]].concat(), "{pixels} pixels");
        }
    }

    /// Without AVX2 the scalar code writes the whole row.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn the_vector_code_leaves_only_the_end_of_a_row() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for (pixels, bgr, bgrx) in [(0, 0, 0), (7, 0, 0), (8, 0, 8), (10, 8, 8), (16, 8, 16), (70, 64, 64)] {
            let mut out = vec![0; 4 * pixels];
            assert_eq!(reorder_vector::<3, 2, 1, 0, FULL>(&mut out, &vec![1; 3 * pixels]), bgr);
            assert_eq!(reorder_vector::<4, 2, 1, 0, FULL>(&mut out, &vec![1; 4 * pixels]), bgrx);
        }
        for (pixels, rgb16, rgba16) in [(7, 0, 0), (8, 0, 8), (9, 8, 8), (16, 8, 16), (70, 64, 64)] {
            let mut out = vec![0; 4 * pixels];
            assert_eq!(reorder_vector::<6, 0, 2, 4, FULL>(&mut out, &vec![1; 6 * pixels]), rgb16);
            assert_eq!(reorder_vector::<8, 0, 2, 4, 6>(&mut out, &vec![1; 8 * pixels]), rgba16);
        }
    }
}
