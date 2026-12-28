//! Image.convert, Image.alpha_composite and tobytes for the conversions that flatten_rgb runs (Pillow Convert.c,
//! AlphaComposite.c, Pack.c and the transparency rules of Image.convert in Image.py).
use super::{fail, Im, Mode, PixelFn, Res, Transparency};

/// The converters table of Convert.c for the targets RGB and RGBA: each writes four bytes per pixel.
fn converter(from: Mode) -> Option<PixelFn> {
    match from {
        Mode::One => Some(|out, input, n| {
            quad(out, input, n, 1, |p| {
                let v = if p[0] != 0 { 255 } else { 0 };
                [v, v, v, 255]
            })
        }),
        Mode::L => Some(|out, input, n| quad(out, input, n, 1, |p| [p[0], p[0], p[0], 255])),
        Mode::LA => Some(|out, input, n| quad(out, input, n, 4, |p| [p[0], p[0], p[0], p[3]])),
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
        Mode::Rgb | Mode::Rgba => Some(|out, input, n| quad(out, input, n, 4, |p| [p[0], p[1], p[2], 255])),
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

/// im.convert(mode) of Convert.c convert() for mode RGB or RGBA.
pub fn convert(im: &Im, to: Mode) -> Res<Im> {
    debug_assert!(matches!(to, Mode::Rgb | Mode::Rgba));
    if im.mode == to {
        return im.try_clone();
    }
    let mut out = Im::new(to, im.xsize, im.ysize)?;
    if im.mode == Mode::P {
        // frompalette: p2rgb writes alpha 255, p2rgba the palette alpha.
        let Some(palette) = im.palette.as_ref() else { return fail("no palette") };
        for (o, &index) in out.data.as_chunks_mut::<4>().0.iter_mut().zip(&im.data) {
            let entry = &palette.entries[index as usize * 4..index as usize * 4 + 4];
            o[..3].copy_from_slice(&entry[..3]);
            o[3] = if to == Mode::Rgba { entry[3] } else { 255 };
        }
        return Ok(out);
    }
    // rgba2rgb and rgb2rgba copy the colour bytes and write alpha 255.
    let Some(function) = converter(im.mode) else {
        return fail(format!("conversion from {} to {} not supported", im.mode.name(), to.name()));
    };
    let pixels = im.xsize * im.ysize;
    function(&mut out.data, &im.data, pixels);
    Ok(out)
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

/// Image.alpha_composite(white RGBA, im) (ImagingAlphaComposite with an opaque white destination).
pub fn composite_on_white(im: &Im) -> Res<Im> {
    if im.mode != Mode::Rgba {
        return fail("image has wrong mode");
    }
    const PRECISION_BITS: u32 = 7;
    let shift = |a: u32| ((a >> 8) + a) >> 8;
    let mut out = Im::new(Mode::Rgba, im.xsize, im.ysize)?;
    let dst = [255u32, 255, 255, 255];
    for (o, s) in out.data.as_chunks_mut::<4>().0.iter_mut().zip(im.data.as_chunks::<4>().0) {
        let sa = u32::from(s[3]);
        if sa == 0 {
            o.copy_from_slice(&[255, 255, 255, 255]);
            continue;
        }
        let blend = dst[3] * (255 - sa);
        let outa255 = sa * 255 + blend;
        let coef1 = sa * 255 * 255 * (1 << PRECISION_BITS) / outa255;
        let coef2 = 255 * (1 << PRECISION_BITS) - coef1;
        for c in 0..3 {
            let tmp = u32::from(s[c]) * coef1 + dst[c] * coef2;
            o[c] = (shift(tmp + (0x80 << PRECISION_BITS)) >> PRECISION_BITS) as u8;
        }
        o[3] = shift(outa255 + 0x80) as u8;
    }
    Ok(out)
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
