//! The two passes of a resize with AVX2. The sums are the 32-bit wrapping sums of the scalar code.
//!
//! A coefficient has up to 24 bits, and VPMADDWD multiplies 16-bit lanes. So each coefficient is split into
//! high * 2^12 + low with 0 <= low < 2^12. The two sums of products together are the scalar sum, modulo 2^32.
use super::{Block, PRECISION_BITS};
use std::arch::x86_64::*;

const LOW_BITS: i32 = 12;
const PIXEL: usize = 4;
/// The bytes of one vertical step: eight pixels.
const STRIP: usize = 32;

/// The split coefficients of a block. Each row is in groups of four coefficients, with zeros at its end: the four low
/// parts, then the four high parts.
pub struct Split {
    groups: usize,
    parts: Vec<[i16; 8]>,
}

impl Split {
    /// None: a coefficient does not fit, or there is no memory for the table.
    pub fn new(block: &Block) -> Option<Split> {
        let groups = block.taps.div_ceil(4);
        let size = groups.checked_mul(block.bounds.len())?;
        let mut parts = Vec::new();
        parts.try_reserve_exact(size).ok()?;
        for (index, (_, _, row)) in block.pixels().enumerate() {
            for four in row.chunks(4) {
                let mut group = [0; 8];
                for (at, &value) in four.iter().enumerate() {
                    group[at] = (value & ((1 << LOW_BITS) - 1)) as i16;
                    group[at + 4] = i16::try_from(value >> LOW_BITS).ok()?;
                }
                parts.push(group);
            }
            parts.resize((index + 1) * groups, [0; 8]);
        }
        Some(Split { groups, parts })
    }

    /// The coefficient groups of output pixel `index` of the block.
    fn row(&self, index: usize) -> &[[i16; 8]] {
        &self.parts[index * self.groups..(index + 1) * self.groups]
    }
}

/// Four source pixels from `at`. Pixels past the end of the line are 0: their coefficients are 0 too.
#[inline]
#[target_feature(enable = "avx2")]
fn four_pixels(line: &[[u8; PIXEL]], at: usize) -> __m128i {
    let mut end = [[0; PIXEL]; 4];
    let four = match line[at..].first_chunk::<4>() {
        Some(whole) => whole,
        None => {
            end[..line.len() - at].copy_from_slice(&line[at..]);
            &end
        }
    };
    // SAFETY: the array has 16 bytes and the load needs no alignment.
    unsafe { _mm_loadu_si128(four.as_ptr().cast()) }
}

/// The horizontal pass of LINES rows: the rows of one step share the loads of the coefficients. Each output row gets
/// R, G, B and 0 for the pixels of the block.
#[target_feature(enable = "avx2")]
pub fn horizontal<const LINES: usize>(
    lines_in: [&[[u8; PIXEL]]; LINES],
    lines_out: [&mut [[u8; PIXEL]]; LINES],
    block: &Block,
    split: &Split,
) {
    // Pixels 0 and 1 (low lane) or 2 and 3 (high lane) as 16-bit pairs R R, G G, B B, 0 0.
    #[rustfmt::skip]
    let pairs = _mm256_setr_epi8(
        0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, -1, -1, -1, -1,
        8, -1, 12, -1, 9, -1, 13, -1, 10, -1, 14, -1, -1, -1, -1, -1,
    );
    let half = _mm_set1_epi32(1 << (PRECISION_BITS - 1));
    // Coefficients 0 and 1 for each band in the low lane, 2 and 3 in the high lane.
    let low_parts = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
    let high_parts = _mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3);
    for (index, (&(first, count), row)) in block.bounds.iter().zip(split.parts.chunks_exact(split.groups)).enumerate() {
        let xx = block.first + index;
        let (mut low, mut high) = ([_mm256_setzero_si256(); LINES], [_mm256_setzero_si256(); LINES]);
        for (group, k) in row[..count.div_ceil(4)].iter().enumerate() {
            // SAFETY: the array has 16 bytes and the load needs no alignment.
            let k = _mm256_castsi128_si256(unsafe { _mm_loadu_si128(k.as_ptr().cast()) });
            let k_low = _mm256_permutevar8x32_epi32(k, low_parts);
            let k_high = _mm256_permutevar8x32_epi32(k, high_parts);
            for line in 0..LINES {
                let pixels = four_pixels(lines_in[line], first + group * 4);
                let bands = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(pixels), pairs);
                low[line] = _mm256_add_epi32(low[line], _mm256_madd_epi16(bands, k_low));
                high[line] = _mm256_add_epi32(high[line], _mm256_madd_epi16(bands, k_high));
            }
        }
        for line in 0..LINES {
            let sum = _mm256_add_epi32(low[line], _mm256_slli_epi32::<LOW_BITS>(high[line]));
            let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
            let value = _mm_srai_epi32::<{ PRECISION_BITS as i32 }>(_mm_add_epi32(sum, half));
            // The packs clamp to [0, 255], as clip8 does.
            let words = _mm_packs_epi32(value, value);
            lines_out[line][xx] = _mm_cvtsi128_si32(_mm_packus_epi16(words, words)).to_le_bytes();
        }
    }
}

/// The vertical pass of output pixel row `index` of the block. `row(i)` is the source row of tap i. False, with nothing
/// written, when the row is shorter than one strip.
#[target_feature(enable = "avx2")]
pub fn vertical<'a>(
    row: impl Fn(usize) -> &'a [u8],
    taps: usize,
    line_out: &mut [u8],
    index: usize,
    split: &Split,
) -> bool {
    let size = line_out.len();
    if size < STRIP {
        return false;
    }
    let zeros = [0u8; STRIP];
    let rgb = _mm256_set1_epi32(0x00ff_ffff);
    let half = _mm256_set1_epi32(1 << (PRECISION_BITS - 1));
    // The last strip can overlap the one before: it writes the same bytes again.
    for at in (0..size - STRIP).step_by(STRIP).chain([size - STRIP]) {
        let strip = |tap: usize| -> __m256i {
            let bytes: &[u8; STRIP] =
                if tap < taps { row(tap)[at..].first_chunk().expect("a strip inside the row") } else { &zeros };
            // SAFETY: the array has 32 bytes and the load needs no alignment. The enclosing function has AVX2.
            unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) }
        };
        let zero = _mm256_setzero_si256();
        let (mut low, mut high) = ([zero; 4], [zero; 4]);
        for (group, k) in split.row(index).iter().enumerate().take(taps.div_ceil(4)) {
            for half_group in 0..2 {
                let tap = group * 4 + half_group * 2;
                if tap >= taps {
                    break;
                }
                let pair = |at: usize| {
                    let (a, b) = (k[at] as u16, k[at + 1] as u16);
                    _mm256_set1_epi32((u32::from(a) | u32::from(b) << 16) as i32)
                };
                let (k_low, k_high) = (pair(half_group * 2), pair(4 + half_group * 2));
                let (top, bottom) = (strip(tap), strip(tap + 1));
                let (front, back) = (_mm256_unpacklo_epi8(top, bottom), _mm256_unpackhi_epi8(top, bottom));
                let words = [
                    _mm256_unpacklo_epi8(front, zero),
                    _mm256_unpackhi_epi8(front, zero),
                    _mm256_unpacklo_epi8(back, zero),
                    _mm256_unpackhi_epi8(back, zero),
                ];
                for (lane, word) in words.into_iter().enumerate() {
                    low[lane] = _mm256_add_epi32(low[lane], _mm256_madd_epi16(word, k_low));
                    high[lane] = _mm256_add_epi32(high[lane], _mm256_madd_epi16(word, k_high));
                }
            }
        }
        let mut value = [zero; 4];
        for lane in 0..4 {
            let sum = _mm256_add_epi32(low[lane], _mm256_slli_epi32::<LOW_BITS>(high[lane]));
            value[lane] = _mm256_srai_epi32::<{ PRECISION_BITS as i32 }>(_mm256_add_epi32(sum, half));
        }
        // The packs clamp to [0, 255] and undo the unpacks inside each 128-bit lane.
        let bytes = _mm256_packus_epi16(_mm256_packs_epi32(value[0], value[1]), _mm256_packs_epi32(value[2], value[3]));
        let out: &mut [u8; STRIP] = line_out[at..].first_chunk_mut().expect("a strip inside the row");
        // SAFETY: the array has 32 bytes and the store needs no alignment.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_and_si256(bytes, rgb)) };
    }
    true
}
