//! Bicubic and Lanczos resize of an RGB image: Pillow's Resample.c (8 bits per channel) and the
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

#[derive(Clone, Copy)]
struct Filter {
    radius: f64,
    weight: fn(f64) -> f64,
}

fn lanczos_filter(x: f64) -> f64 {
    fn sinc(t: f64) -> f64 {
        if t == 0.0 {
            return 1.0;
        }
        let t = t * std::f64::consts::PI;
        t.sin() / t
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// clip8 of Resample.c: the lookup table maps (value >> PRECISION_BITS) in [-640, 639] to [0, 255].
fn clip8(v: i32) -> u8 {
    (v >> PRECISION_BITS).clamp(0, 255) as u8
}

/// precompute_coeffs: (ksize, bounds [xmin, xmax] per output pixel, fixed-point coefficients).
fn precompute_coeffs(
    in_size: usize,
    in0: f32,
    in1: f32,
    out_size: usize,
    filter: Filter,
) -> (usize, Vec<i64>, Vec<i32>) {
    let mut filterscale = f64::from(in1 - in0) / out_size as f64;
    let scale = filterscale;
    if filterscale < 1.0 {
        filterscale = 1.0;
    }
    let support = filter.radius * filterscale;
    let ksize = support.ceil() as usize * 2 + 1;
    // Reuse a single column of floats. Very thin source images can need many taps per output pixel.
    let mut k = vec![0f64; ksize];
    let mut fixed = vec![0i32; out_size * ksize];
    let scale_bits = f64::from(1u32 << PRECISION_BITS);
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
        for (x, value) in k.iter_mut().enumerate().take(xmax.max(0) as usize) {
            let w = (filter.weight)(((x as i64 + xmin) as f64 - center + 0.5) * inv_filterscale);
            *value = w;
            ww += w;
        }
        for (i, &value) in k.iter().take(xmax.max(0) as usize).enumerate() {
            let v = if ww != 0.0 { value / ww } else { value };
            fixed[xx * ksize + i] = (v * scale_bits).round() as i32;
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    (ksize, bounds, fixed)
}

/// ImagingResample(imIn, xsize, ysize, filter, box) for a four-byte image (RGB: three bands).
fn resample(im: &Im, xsize: usize, ysize: usize, bx: [f32; 4], filter: Filter) -> Res<Im> {
    let need_horizontal = xsize != im.xsize || bx[0] != 0.0 || bx[2] != xsize as f32;
    let need_vertical = ysize != im.ysize || bx[1] != 0.0 || bx[3] != ysize as f32;
    let (ksize_vert, mut bounds_vert, kk_vert) = precompute_coeffs(im.ysize, bx[1], bx[3], ysize, filter);
    let ybox_first = bounds_vert[0];
    let ybox_last = bounds_vert[ysize * 2 - 2] + bounds_vert[ysize * 2 - 1];
    let mut current: Option<Im> = None;
    if need_horizontal {
        let (ksize_horiz, bounds_horiz, kk_horiz) = precompute_coeffs(im.xsize, bx[0], bx[2], xsize, filter);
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
    resize(im, width, height, Filter { radius: 2.0, weight: bicubic_filter })
}

pub fn resize_lanczos(im: &Im, width: usize, height: usize) -> Res<Im> {
    resize(im, width, height, Filter { radius: 3.0, weight: lanczos_filter })
}

fn resize(im: &Im, width: usize, height: usize, filter: Filter) -> Res<Im> {
    debug_assert_eq!(im.mode, Mode::Rgb);
    if (im.xsize, im.ysize) == (width, height) {
        return Ok(im.clone());
    }
    let (w0, h0) = (im.xsize, im.ysize);
    if h0 > w0 * 100 && height < h0 {
        let first = resample(im, w0, height, [0.0, 0.0, w0 as f32, h0 as f32], filter)?;
        return resample(&first, width, height, [0.0, 0.0, w0 as f32, height as f32], filter);
    }
    resample(im, width, height, [0.0, 0.0, w0 as f32, h0 as f32], filter)
}
