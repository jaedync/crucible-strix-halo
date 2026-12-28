//! Bicubic and Lanczos resize of an RGB image: Pillow's Resample.c (8 bits per channel) and the
//! tall-image rule of Image.resize in Image.py.
use super::{Im, Mode, Res};

const PRECISION_BITS: u32 = 32 - 8 - 2;
/// The most coefficients in memory at one time (4 MiB), unless one output pixel needs more. A downscale needs up to
/// six per source pixel for each axis, so the table of a long strip would be larger than the image.
const COEFFICIENT_BUDGET: usize = 1 << 20;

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

const BICUBIC: Filter = Filter { radius: 2.0, weight: bicubic_filter };
const LANCZOS: Filter = Filter { radius: 3.0, weight: lanczos_filter };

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

/// One axis of a resize: precompute_coeffs of Resample.c, but the coefficients come in blocks.
struct Axis {
    in_size: usize,
    out_size: usize,
    start: f64,
    scale: f64,
    support: f64,
    inv_filterscale: f64,
    weight: fn(f64) -> f64,
}

/// The fixed-point coefficients of consecutive output pixels.
struct Block {
    first: usize,
    /// The row length of `fixed`.
    taps: usize,
    /// The first source pixel and the number of source pixels of each output pixel.
    bounds: Vec<(usize, usize)>,
    fixed: Vec<i32>,
}

impl Block {
    /// (output pixel, first source pixel, one coefficient per source pixel)
    fn pixels(&self) -> impl Iterator<Item = (usize, usize, &[i32])> {
        let rows = self.bounds.iter().zip(self.fixed.chunks_exact(self.taps));
        rows.enumerate().map(|(i, (&(min, count), row))| (self.first + i, min, &row[..count]))
    }
}

impl Axis {
    fn new(in_size: usize, in0: f32, in1: f32, out_size: usize, filter: Filter) -> Axis {
        let scale = f64::from(in1 - in0) / out_size as f64;
        let filterscale = if scale < 1.0 { 1.0 } else { scale };
        Axis {
            in_size,
            out_size,
            start: f64::from(in0),
            scale,
            support: filter.radius * filterscale,
            inv_filterscale: 1.0 / filterscale,
            weight: filter.weight,
        }
    }

    fn center(&self, xx: usize) -> f64 {
        self.start + (xx as f64 + 0.5) * self.scale
    }

    /// The first source pixel and the number of source pixels of output pixel xx.
    fn bounds(&self, xx: usize) -> (usize, usize) {
        let center = self.center(xx);
        let min = ((center - self.support + 0.5) as i64).max(0);
        let max = ((center + self.support + 0.5) as i64).min(self.in_size as i64);
        (min as usize, (max - min).max(0) as usize)
    }

    /// Writes the coefficients of output pixel xx. `weights` is scratch space.
    fn coefficients(&self, xx: usize, (min, count): (usize, usize), weights: &mut [f64], fixed: &mut [i32]) {
        let center = self.center(xx);
        let mut sum = 0.0;
        for (x, value) in weights[..count].iter_mut().enumerate() {
            let w = (self.weight)(((x + min) as f64 - center + 0.5) * self.inv_filterscale);
            *value = w;
            sum += w;
        }
        let scale_bits = f64::from(1u32 << PRECISION_BITS);
        for (out, &value) in fixed.iter_mut().zip(&weights[..count]) {
            let v = if sum != 0.0 { value / sum } else { value };
            *out = (v * scale_bits).round() as i32;
        }
    }

    /// Calls apply for blocks of output pixels, in order. A block has at least one output pixel, and as many as fit
    /// in `budget` coefficients.
    fn for_each_block(&self, budget: usize, mut apply: impl FnMut(&Block)) -> Res<()> {
        let taps = (self.support.ceil() as usize).saturating_mul(2).saturating_add(1).min(self.in_size.max(1));
        let len = (budget / taps).clamp(1, self.out_size);
        let fixed_len = len.checked_mul(taps).ok_or_else(|| super::PilError::Fail("image too large".into()))?;
        let mut weights = Vec::new();
        weights.try_reserve_exact(taps).map_err(|_| super::PilError::Fail("out of memory".into()))?;
        weights.resize(taps, 0.0);
        let mut bounds = Vec::new();
        bounds.try_reserve_exact(len).map_err(|_| super::PilError::Fail("out of memory".into()))?;
        let mut fixed = Vec::new();
        fixed.try_reserve_exact(fixed_len).map_err(|_| super::PilError::Fail("out of memory".into()))?;
        fixed.resize(fixed_len, 0);
        let mut block = Block { first: 0, taps, bounds, fixed };
        for first in (0..self.out_size).step_by(len) {
            block.first = first;
            block.bounds.clear();
            let pixels = first..self.out_size.min(first + len);
            for (xx, fixed) in pixels.zip(block.fixed.chunks_exact_mut(taps)) {
                let bounds = self.bounds(xx);
                self.coefficients(xx, bounds, &mut weights, fixed);
                block.bounds.push(bounds);
            }
            apply(&block);
        }
        Ok(())
    }
}

/// ImagingResample(imIn, xsize, ysize, filter, box) for a four-byte image (RGB: three bands).
fn resample(im: &Im, xsize: usize, ysize: usize, bx: [f32; 4], filter: Filter, budget: usize) -> Res<Im> {
    let need_horizontal = xsize != im.xsize || bx[0] != 0.0 || bx[2] != xsize as f32;
    let need_vertical = ysize != im.ysize || bx[1] != 0.0 || bx[3] != ysize as f32;
    let vertical = Axis::new(im.ysize, bx[1], bx[3], ysize, filter);
    // The source row that is row 0 of the vertical pass.
    let mut ybox_first = 0;
    let mut current: Option<Im> = None;
    if need_horizontal {
        ybox_first = vertical.bounds(0).0;
        let (last_min, last_count) = vertical.bounds(ysize - 1);
        // Only source rows that the vertical pass reads: at most im.ysize.
        let rows = (last_min + last_count).saturating_sub(ybox_first);
        let mut temp = Im::new(im.mode, xsize, rows)?;
        Axis::new(im.xsize, bx[0], bx[2], xsize, filter).for_each_block(budget, |block| {
            for yy in 0..rows {
                let line_in = im.row(yy + ybox_first).as_chunks::<4>().0;
                let line_out = temp.row_mut(yy);
                for (xx, xmin, k) in block.pixels() {
                    let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                    for (p, weight) in line_in[xmin..xmin + k.len()].iter().zip(k) {
                        for c in 0..3 {
                            ss[c] = ss[c].wrapping_add(i32::from(p[c]).wrapping_mul(*weight));
                        }
                    }
                    line_out[xx * 4..xx * 4 + 4].copy_from_slice(&[clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), 0]);
                }
            }
        })?;
        current = Some(temp);
    }
    if need_vertical {
        let source = current.as_ref().unwrap_or(im);
        let mut out = Im::new(source.mode, source.xsize, ysize)?;
        vertical.for_each_block(budget, |block| {
            for (yy, ymin, k) in block.pixels() {
                let width = source.xsize;
                let line_out = out.row_mut(yy);
                for xx in 0..width {
                    let mut ss = [1i32 << (PRECISION_BITS - 1); 3];
                    for (y, weight) in k.iter().enumerate() {
                        let p = &source.row(y + ymin - ybox_first)[xx * 4..xx * 4 + 3];
                        for c in 0..3 {
                            ss[c] = ss[c].wrapping_add(i32::from(p[c]).wrapping_mul(*weight));
                        }
                    }
                    line_out[xx * 4..xx * 4 + 4].copy_from_slice(&[clip8(ss[0]), clip8(ss[1]), clip8(ss[2]), 0]);
                }
            }
        })?;
        return Ok(out);
    }
    match current {
        Some(out) => Ok(out),
        None => im.try_clone(),
    }
}

/// image.resize((width, height), Image.BICUBIC) of an RGB image.
pub fn resize_bicubic(im: &Im, width: usize, height: usize) -> Res<Im> {
    resize(im, width, height, BICUBIC, COEFFICIENT_BUDGET)
}

pub fn resize_lanczos(im: &Im, width: usize, height: usize) -> Res<Im> {
    resize(im, width, height, LANCZOS, COEFFICIENT_BUDGET)
}

fn resize(im: &Im, width: usize, height: usize, filter: Filter, budget: usize) -> Res<Im> {
    debug_assert_eq!(im.mode, Mode::Rgb);
    if (im.xsize, im.ysize) == (width, height) {
        return im.try_clone();
    }
    let (w0, h0) = (im.xsize, im.ysize);
    if h0 > w0 * 100 && height < h0 {
        let first = resample(im, w0, height, [0.0, 0.0, w0 as f32, h0 as f32], filter, budget)?;
        return resample(&first, width, height, [0.0, 0.0, w0 as f32, height as f32], filter, budget);
    }
    resample(im, width, height, [0.0, 0.0, w0 as f32, h0 as f32], filter, budget)
}

#[cfg(test)]
mod tests;
