//! CRC-32 with carry-less multiplication: fold a long text to 16 bytes that have the same remainder.
//!
//! The bits of the text are the coefficients of a polynomial over GF(2), and the CRC is its remainder modulo P. So a
//! part that stands D bits before the end can move to the end as a product with x^D mod P. PNG reads the bits of a byte
//! from the low one up, so bit k of a 128-bit register holds the coefficient of x^(127-k). The product of two 64-bit
//! halves in this order has one factor x too many, and the exponents below are one less for it. All constants follow
//! from the polynomial of the PNG specification (annex D) at compile time.
use std::arch::x86_64::*;

const BLOCK: usize = 16;
const LANES: usize = 4;
/// The shortest text that fold takes: one block for each lane.
pub const MIN_BYTES: usize = LANES * BLOCK;

/// P without x^32, the coefficient of x^31 in bit 0.
const POLYNOMIAL: u32 = 0xedb8_8320;

/// x^n mod P as a 64-bit half of a register: the coefficient of x^d in bit 63-d.
const fn power(n: usize) -> i64 {
    let mut remainder = 1u32 << 31;
    let mut i = 0;
    while i < n {
        remainder = (remainder >> 1) ^ if remainder & 1 == 1 { POLYNOMIAL } else { 0 };
        i += 1;
    }
    ((remainder as u64) << 32) as i64
}

/// The factors that move a block over the distance (bytes): for its low half, which stands 64 bits earlier, and its
/// high half.
const fn factors(distance: usize) -> [i64; 2] {
    [power(8 * distance + 63), power(8 * distance - 1)]
}

const OVER_LANES: [i64; 2] = factors(LANES * BLOCK);
const OVER_BLOCK: [i64; 2] = factors(BLOCK);

#[inline]
#[target_feature(enable = "pclmulqdq")]
fn load(block: &[u8; BLOCK]) -> __m128i {
    // SAFETY: the array has 16 bytes and the load needs no alignment.
    unsafe { _mm_loadu_si128(block.as_ptr().cast()) }
}

/// The block moved over the distance of the factors, plus the block that is there.
#[inline]
#[target_feature(enable = "pclmulqdq")]
fn advance(block: __m128i, factors: __m128i, next: __m128i) -> __m128i {
    let low = _mm_clmulepi64_si128::<0x00>(block, factors);
    let high = _mm_clmulepi64_si128::<0x11>(block, factors);
    _mm_xor_si128(_mm_xor_si128(low, high), next)
}

/// Fold the whole blocks of the text into one. With a CRC register of 0, the block and then the tail give the same
/// register as the text gives with `register`. None: the text is shorter than MIN_BYTES.
#[target_feature(enable = "pclmulqdq")]
pub fn fold(register: u32, text: &[u8]) -> Option<([u8; BLOCK], &[u8])> {
    let (blocks, tail) = text.as_chunks::<BLOCK>();
    let (first, blocks) = blocks.split_first_chunk::<LANES>()?;
    let mut lanes = [load(&first[0]), load(&first[1]), load(&first[2]), load(&first[3])];
    lanes[0] = _mm_xor_si128(lanes[0], _mm_cvtsi32_si128(register as i32));
    let over_lanes = _mm_set_epi64x(OVER_LANES[1], OVER_LANES[0]);
    let (groups, blocks) = blocks.as_chunks::<LANES>();
    for group in groups {
        for (lane, block) in lanes.iter_mut().zip(group) {
            *lane = advance(*lane, over_lanes, load(block));
        }
    }
    let over_block = _mm_set_epi64x(OVER_BLOCK[1], OVER_BLOCK[0]);
    let mut last = lanes[0];
    for &lane in &lanes[1..] {
        last = advance(last, over_block, lane);
    }
    for block in blocks {
        last = advance(last, over_block, load(block));
    }
    let mut out = [0; BLOCK];
    // SAFETY: the array has 16 bytes and the store needs no alignment.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), last) };
    Some((out, tail))
}

#[cfg(test)]
mod tests;
