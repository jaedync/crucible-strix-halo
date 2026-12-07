//! Image.resize(size, Image.BICUBIC) of an RGB image: Pillow's Resample.c (8 bits per channel) and the
//! tall-image rule of Image.resize in Image.py.
use super::{Im, Mode, Res};

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn bicubic_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = if x < 0.0 { -x } else { x };
    if x < 1.0 {
        return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    }
    if x < 2.0 {
        return (((x - 5.0) * x + 8.0) * x - 4.0) * A;
    }
    0.0
}

const BICUBIC_SUPPORT: f64 = 2.0;

/// clip8 of Resample.c: the lookup table maps (value >> PRECISION_BITS) in [-640, 639] to [0, 255].
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// precompute_coeffs: (ksize, bounds [xmin, xmax] per output pixel, fixed-point coefficients).
fn precompute_coeffs(in_size: usize, in0: f32, in1: f32, out_size: usize) -> (usize, Vec<i64>, Vec<i32>) {
    let mut filterscale = f64::from(in1 - in0) / out_size as f64;
    let scale = filterscale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = BICUBIC_SUPPORT * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    let mut kk = vec![0f64; out_size * ksize];
    let mut bounds = vec![0i64; out_size * 2];
    let inv_filterscale = 1.0 / filterscale;
    for xx in 0..out_size {
        let center = f64::from(in0) + (xx as f64 + 0.5) * scale;
        let mut ww = 0.0;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        xmax -= xmin;
        let k = &mut kk[xx * ksize..(xx + 1) * ksize];
        for (x, value) in k.iter_mut().enumerate().take(xmax.max(0) as usize) {
            let w = bicubic_filter(((x as i64 + xmin) as f64 - center + 0.5) * inv_filterscale);
            *value = w;
            ww += w;
        }
        if ww != 0.0 {
            for value in k.iter_mut().take(xmax.max(0) as usize) {
                *value /= ww;
            }
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    // normalize_coeffs_8bpc
    let scale_bits = f64::from(1u32 << PRECISION_BITS);
    let fixed = kk
        .iter()
        .map(|&v| if v < 0.0 { (-0.5 + v * scale_bits) as i32 } else { (0.5 + v * scale_bits) as i32 })
        .collect();
    (ksize, bounds, fixed)
}

/// ImagingResample(imIn, xsize, ysize, BICUBIC, box) for a four-byte image (RGB: three bands).
fn resample(im: &Im, xsize: usize, ysize: usize, bx: [f32; 4]) -> Res<Im> {
    let need_horizontal = xsize != im.xsize || bx[0] != 0.0 || bx[2] != xsize as f32;
    let need_vertical = ysize != im.ysize || bx[1] != 0.0 || bx[3] != ysize as f32;
    let (ksize_vert, mut bounds_vert, kk_vert) = precompute_coeffs(im.ysize, bx[1], bx[3], ysize);
    let ybox_first = bounds_vert[0];
    let ybox_last = bounds_vert[ysize * 2 - 2] + bounds_vert[ysize * 2 - 1];
    let mut current: Option<Im> = None;
    if need_horizontal {
        let (ksize_horiz, bounds_horiz, kk_horiz) = precompute_coeffs(im.xsize, bx[0], bx[2], xsize);
        for i in 0..ysize {
            bounds_vert[i * 2] -= ybox_first;
        }
        let rows = (ybox_last - ybox_first).max(0) as usize;
        let mut temp = Im::new(im.mode, xsize, rows)?;
        for yy in 0..rows {
            let line_in = im.row(yy + ybox_first as usize);
            let line_out = temp.row_mut(yy);
            for xx in 0..xsize {
                let xmin = bounds_horiz[xx * 2] as usize;
                let xmax = bounds_horiz[xx * 2 + 1] as usize;
                let k = &kk_horiz[xx * ksize_horiz..(xx + 1) * ksize_horiz];
                let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                for x in 0..xmax {
                    let p = &line_in[(x + xmin) * 4..(x + xmin) * 4 + 3];
                    for c in 0..3 {
                        ss[c] = ss[c].wrapping_add(i32::from(p[c]).wrapping_mul(k[x]));
                    }
                }
                line_out[xx * 4..xx * 4 + 4].copy_from_slice(&[clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), 0]);
            }
        }
        current = Some(temp);
    }
    if need_vertical {
        let source = current.as_ref().unwrap_or(im);
        let mut out = Im::new(source.mode, source.xsize, ysize)?;
        for yy in 0..ysize {
            let k = &kk_vert[yy * ksize_vert..(yy + 1) * ksize_vert];
            let ymin = bounds_vert[yy * 2] as usize;
            let ymax = bounds_vert[yy * 2 + 1] as usize;
            let width = source.xsize;
            let line_out = out.row_mut(yy);
            for xx in 0..width {
                let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                for (y, weight) in k.iter().enumerate().take(ymax) {
                    let p = &source.row(y + ymin)[xx * 4..xx * 4 + 3];
                    for c in 0..3 {
                        ss[c] = ss[c].wrapping_add(i32::from(p[c]).wrapping_mul(*weight));
                    }
                }
                line_out[xx * 4..xx * 4 + 4].copy_from_slice(&[clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), 0]);
            }
        }
        return Ok(out);
    }
    Ok(current.unwrap_or_else(|| im.clone()))
}

/// image.resize((width, height), Image.BICUBIC) of an RGB image.
pub fn resize_bicubic(im: &Im, width: usize, height: usize) -> Res<Im> {
    debug_assert_eq!(im.mode, Mode::Rgb);
    if (im.xsize, im.ysize) == (width, height) {
        return Ok(im.clone());
    }
    let (w0, h0) = (im.xsize, im.ysize);
    if h0 > w0 * 100 && height < h0 {
        let first = resample(im, w0, height, [0.0, 0.0, w0 as f32, h0 as f32])?;
        return resample(&first, width, height, [0.0, 0.0, w0 as f32, height as f32]);
    }
    resample(im, width, height, [0.0, 0.0, w0 as f32, h0 as f32])
}
