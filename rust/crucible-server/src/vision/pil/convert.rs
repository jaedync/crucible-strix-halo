//! Image.convert, Image.alpha_composite and tobytes for the conversions that flatten_rgb runs (Pillow Convert.c,
//! AlphaComposite.c, Pack.c and the transparency rules of Image.convert in Image.py).
use super::unpack::{reorder, FULL};
use super::{fail, Im, Mode, PilError, PixelFn, Res, Transparency};

/// The bytes of one pixel of the modes RGB and RGBA.
const PIXEL: usize = 4;

/// The converters table of Convert.c for the targets RGB and RGBA: each writes four bytes per pixel.
fn converter(from: Mode) -> Option<PixelFn> {
    match from {
        Mode::One => Some(|out, input, n| {
            quad(out, input, n, 1, |p| {
                let v = if p[0] != 0 { 255 } else { 0 };
                [v, v, v, 255]
            })
        }),
        Mode::L => Some(reorder::<1, 0, 0, 0, FULL>),
        Mode::LA => Some(reorder::<4, 0, 0, 0, 3>),
        Mode::I16 => Some(|out, input, n| {
            quad(out, input, n, 2, |p| {
                let v = if p[1] == 0 { p[0] } else { 255 };
                [v, v, v, 255]
            })
        }),
        Mode::Cmyk => Some(|out, input, n| {
            quad(out, input, n, 4, |p| {
                let nk = 255 - i32::from(p[3]);
                let channel = |c: u8| clip8(nk - muldiv255(i32::from(c), nk));
                [channel(p[0]), channel(p[1]), channel(p[2]), 255]
            })
        }),
        Mode::Rgb | Mode::Rgba => Some(reorder::<4, 0, 1, 2, FULL>),
        Mode::P => None,
    }
}

fn quad(out: &mut [u8], input: &[u8], pixels: usize, step: usize, f: impl Fn(&[u8]) -> [u8; 4]) {
    for i in 0..pixels {
        out[i * 4..i * 4 + 4].copy_from_slice(&f(&input[i * step..i * step + step]));
    }
}

/// MULDIV255 of ImagingUtils.h
fn muldiv255(a: i32, b: i32) -> i32 {
    let tmp = a * b + 128;
    ((tmp >> 8) + tmp) >> 8
}

/// CLIP8 of ImagingUtils.h
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// A new image of four bytes per pixel. fill(first, out) writes the pixels from "first" on, one part at a time in a
/// buffer that stays in the L1 cache. So the memory of the image is written once: Im::new fills it with zeros first, and
/// a large image has left every cache when the pixels come.
fn from_parts(mode: Mode, im: &Im, mut fill: impl FnMut(usize, &mut [u8])) -> Res<Im> {
    debug_assert_eq!(mode.pixelsize(), PIXEL);
    let mut out = Im { mode, xsize: im.xsize, ysize: im.ysize, data: vec![], palette: None };
    let size = im.xsize.checked_mul(im.ysize).and_then(|n| n.checked_mul(PIXEL));
    let size = size.ok_or_else(|| PilError::Fail("image too large".into()))?;
    out.data.try_reserve_exact(size).map_err(|_| PilError::Fail("out of memory".into()))?;
    let mut part = [0; 16 << 10];
    while out.data.len() < size {
        let part = &mut part[..(size - out.data.len()).min(16 << 10)];
        fill(out.data.len() / PIXEL, part);
        out.data.extend_from_slice(part);
    }
    Ok(out)
}

/// im.convert(mode) of Convert.c convert() for mode RGB or RGBA.
pub fn convert(im: &Im, to: Mode) -> Res<Im> {
    debug_assert!(matches!(to, Mode::Rgb | Mode::Rgba));
    if im.mode == to {
        return im.try_clone();
    }
    if im.mode == Mode::P {
        // frompalette: p2rgb writes alpha 255, p2rgba the palette alpha.
        let Some(palette) = im.palette.as_ref() else { return fail("no palette") };
        // One table of whole pixels: each output pixel is one load and one store, and no index is out of bounds.
        let mut pixels = [[0; 4]; 256];
        for (pixel, entry) in pixels.iter_mut().zip(palette.entries.as_chunks::<4>().0) {
            let alpha = if to == Mode::Rgba { entry[3] } else { 255 };
            *pixel = [entry[0], entry[1], entry[2], alpha];
        }
        return from_parts(to, im, |first, out| {
            for (o, &index) in out.as_chunks_mut::<4>().0.iter_mut().zip(&im.data[first..]) {
                *o = pixels[usize::from(index)];
            }
        });
    }
    // rgba2rgb and rgb2rgba copy the colour bytes and write alpha 255.
    let Some(function) = converter(im.mode) else {
        return fail(format!("conversion from {} to {} not supported", im.mode.name(), to.name()));
    };
    from_parts(to, im, |first, out| {
        let pixels = out.len() / PIXEL;
        function(out, &im.data[first * im.mode.pixelsize()..], pixels);
    })
}

/// im.convert_transparent("RGBA", transparency) (ImagingConvertTransparent and rgbT2a).
pub fn convert_transparent(im: &Im, transparency: &Transparency) -> Res<Im> {
    // _convert_transparent parses (mode, (r, g, b)) or (mode, int).
    let (r, mut g, mut b) = match *transparency {
        Transparency::Rgb(r, g, b) => (r, g, b),
        Transparency::Int(v) => (v, 0, 0),
        Transparency::Bytes(_) | Transparency::Other => return fail("TypeError: convert_transparent"),
    };
    for v in [r, g, b] {
        if v < i64::from(i32::MIN) || v > i64::from(i32::MAX) {
            return fail("OverflowError: signed integer is greater than maximum");
        }
    }
    match im.mode {
        Mode::Rgb => {}
        Mode::One | Mode::I16 | Mode::L => {
            g = r;
            b = r;
        }
        _ => return fail("conversion not supported in convert_transparent"),
    }
    // bit2rgb, l2rgb, I16_RGB and rgb2rgba: alpha 255 before the key test.
    let mut out = convert(im, Mode::Rgba)?;
    let key = [(r & 0xff) as u8, (g & 0xff) as u8, (b & 0xff) as u8, 255];
    for pixel in out.data.as_chunks_mut::<4>().0 {
        if *pixel == key {
            pixel[3] = 0;
        }
    }
    Ok(out)
}

/// ImagingAlphaComposite over opaque white. The alpha of the result is always 255, so the two weights of Pillow are
/// alpha and 255 - alpha, and the sum of each channel fits in 16 bits.
fn pixel_on_white(pixel: [u8; 4]) -> [u8; 4] {
    let alpha = u16::from(pixel[3]);
    let channel = |c: u8| {
        let sum = u16::from(c) * alpha + 255 * (255 - alpha) + 0x80;
        (((sum >> 8) + sum) >> 8) as u8
    };
    [channel(pixel[0]), channel(pixel[1]), channel(pixel[2]), 255]
}

/// The first pixels with vector code when the CPU has it. Returns the number of pixels that it wrote.
fn on_white_vector(out: &mut [u8], input: &[u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return unsafe { on_white_avx2(out, input) };
    }
    let _ = (out, input);
    0
}

/// pixel_on_white for eight pixels at a time. Returns the number of pixels that it wrote.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn on_white_avx2(out: &mut [u8], input: &[u8]) -> usize {
    use std::arch::x86_64::*;
    const BYTES: usize = 32;
    // The alpha of each of the two pixels in a 128-bit lane, for all four 16-bit channels.
    #[rustfmt::skip]
    let alphas = _mm256_setr_epi8(
        6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15,
        6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15,
    );
    let zero = _mm256_setzero_si256();
    let full = _mm256_set1_epi16(255);
    let opaque = _mm256_set1_epi32(0xff00_0000_u32 as i32);
    // c * alpha + 255 * (255 - alpha) + 0x80 is white - (255 - c) * alpha: one product, and the unsigned 16-bit sum
    // cannot wrap.
    let white = _mm256_set1_epi16((255 * 255 + 0x80_u16) as i16);
    let on_white = |channels: __m256i| {
        let alpha = _mm256_shuffle_epi8(channels, alphas);
        let sum = _mm256_sub_epi16(white, _mm256_mullo_epi16(_mm256_xor_si256(channels, full), alpha));
        _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_srli_epi16::<8>(sum), sum))
    };
    let mut done = 0;
    for (o, i) in out.as_chunks_mut::<BYTES>().0.iter_mut().zip(input.as_chunks::<BYTES>().0) {
        // SAFETY: the load and the store are inside the 32 bytes and need no alignment.
        unsafe {
            let pixels = _mm256_loadu_si256(i.as_ptr().cast());
            let low = on_white(_mm256_unpacklo_epi8(pixels, zero));
            let high = on_white(_mm256_unpackhi_epi8(pixels, zero));
            // The pack undoes the unpacks inside each lane.
            let bytes = _mm256_or_si256(_mm256_packus_epi16(low, high), opaque);
            _mm256_storeu_si256(o.as_mut_ptr().cast(), bytes);
        }
        done += BYTES / 4;
    }
    done
}

/// Image.alpha_composite(white RGBA, im) (ImagingAlphaComposite with an opaque white destination).
pub fn composite_on_white(im: &Im) -> Res<Im> {
    if im.mode != Mode::Rgba {
        return fail("image has wrong mode");
    }
    from_parts(Mode::Rgba, im, |first, out| {
        let input = &im.data[first * PIXEL..];
        let done = PIXEL * on_white_vector(out, input);
        for (o, s) in out[done..].as_chunks_mut::<PIXEL>().0.iter_mut().zip(input[done..].as_chunks::<PIXEL>().0) {
            *o = pixel_on_white(*s);
        }
    })
}

/// Image.convert("RGBA") of a loaded image with its info["transparency"] (Image.py convert). mode: the mode of
/// the Python image object, which picks the branch; the core image im does the conversion.
pub fn to_rgba(im: &Im, mode: Mode, transparency: Option<&Transparency>) -> Res<Im> {
    if let Some(t) = transparency {
        if matches!(mode, Mode::One | Mode::L | Mode::I16 | Mode::Rgb) {
            return convert_transparent(im, t);
        }
        if mode == Mode::P {
            let mut copy = im.try_clone()?;
            match t {
                Transparency::Bytes(values) => copy.putpalettealphas(values)?,
                Transparency::Int(index) => copy.putpalettealpha(*index, 0)?,
                Transparency::Rgb(..) | Transparency::Other => {
                    return fail("Transparency for P mode should be bytes or int")
                }
            }
            return convert(&copy, Mode::Rgba);
        }
    }
    convert(im, Mode::Rgba)
}

/// tobytes() of an RGB image: three bytes per pixel.
pub fn rgb_bytes(im: &Im) -> Res<Vec<u8>> {
    let size = im
        .xsize
        .checked_mul(im.ysize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| super::PilError::Fail("image too large".into()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(size).map_err(|_| super::PilError::Fail("out of memory".into()))?;
    for pixel in im.data.as_chunks::<4>().0 {
        out.extend_from_slice(&pixel[..3]);
    }
    Ok(out)
}
