//! base64 of image data URLs: CPython's lenient decoder, with an AVX2 path for runs of alphabet characters.
//!
//! The AVX2 path takes only whole quads of alphabet characters at a quad boundary. The state of the scalar decoder is
//! the same before and after such a run, so the scalar rules alone decide about every other character.

/// The characters that one AVX2 step reads.
const BLOCK: usize = 32;

/// base64.b64decode(payload, validate=False) of CPython 3.14 (binascii.a2b_base64, not strict): characters outside
/// the alphabet are skipped, "=" counts only after two data characters of a quad, and a quad left open is an error
/// unless a complete pad sequence closed it. Data after a pad sequence goes on in the same quad.
pub fn b64decode(payload: &str) -> Option<Vec<u8>> {
    decode_with(payload, simd_runs())
}

/// Decodes a run of whole quads at the start of the input and returns the number of characters that it took.
type Runs = fn(&[u8], &mut Vec<u8>) -> usize;

fn simd_runs() -> Option<Runs> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        return Some(|input, out| unsafe { avx2::decode_run(input, out) });
    }
    None
}

fn decode_with(payload: &str, runs: Option<Runs>) -> Option<Vec<u8>> {
    if !payload.is_ascii() {
        return None;
    }
    let value = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let input = payload.as_bytes();
    let cap = input.len() / 4 * 3 + 3;
    let mut out = Vec::new();
    out.try_reserve_exact(cap).ok()?;
    let (mut quad_pos, mut leftchar, mut pads, mut padded) = (0u8, 0u8, 0u32, false);
    let (mut at, mut next_run) = (0, 0);
    while at < input.len() {
        if let (0, Some(runs)) = (quad_pos, runs.filter(|_| at >= next_run)) {
            let taken = runs(&input[at..], &mut out);
            at += taken;
            // A block with another character goes through the scalar rules before the next try.
            next_run = at + BLOCK;
            if taken > 0 {
                (pads, padded) = (0, false);
                continue;
            }
        }
        let c = input[at];
        at += 1;
        if c == b'=' {
            if quad_pos >= 2 {
                pads += 1;
                if u32::from(quad_pos) + pads >= 4 {
                    padded = true;
                }
            }
            continue;
        }
        let Some(v) = value(c) else { continue };
        pads = 0;
        padded = false;
        match quad_pos {
            0 => {
                quad_pos = 1;
                leftchar = v;
            }
            1 => {
                quad_pos = 2;
                out.push((leftchar << 2) | (v >> 4));
                leftchar = v & 0x0f;
            }
            2 => {
                quad_pos = 3;
                out.push((leftchar << 4) | (v >> 2));
                leftchar = v & 0x03;
            }
            _ => {
                quad_pos = 0;
                out.push((leftchar << 6) | v);
                leftchar = 0;
            }
        }
    }
    if quad_pos != 0 && !padded {
        return None;
    }
    Some(out)
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::BLOCK;
    use std::arch::x86_64::*;

    /// The bytes that one step makes, and the bytes that its store writes.
    const MADE: usize = BLOCK / 4 * 3;
    const STORED: usize = 32;

    /// The vector lookup of W. Mula and D. Lemire, "Faster Base64 Encoding and Decoding Using AVX2 Instructions"
    /// (arXiv 1704.00605). Stops at the first block that has a character outside the alphabet, and before the store
    /// could pass the reserved capacity.
    #[target_feature(enable = "avx2")]
    pub fn decode_run(input: &[u8], out: &mut Vec<u8>) -> usize {
        let both = |lane: [i8; 16]| {
            // SAFETY: the array has 16 bytes and the load needs no alignment.
            _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(lane.as_ptr().cast()) })
        };
        let low_class =
            both([0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a]);
        let high_class =
            both([0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10]);
        let offsets = both([0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0]);
        let big_endian = both([2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1]);
        let slash = _mm256_set1_epi8(0x2f);
        let mut taken = 0;
        for block in input.as_chunks::<BLOCK>().0 {
            let len = out.len();
            if out.capacity() - len < STORED {
                break;
            }
            // SAFETY: the block has 32 bytes and the load needs no alignment.
            let chars = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            let high = _mm256_and_si256(_mm256_srli_epi32::<4>(chars), slash);
            let low = _mm256_and_si256(chars, slash);
            let classes = (_mm256_shuffle_epi8(low_class, low), _mm256_shuffle_epi8(high_class, high));
            if _mm256_testz_si256(classes.0, classes.1) == 0 {
                break;
            }
            let row = _mm256_add_epi8(_mm256_cmpeq_epi8(chars, slash), high);
            let sextets = _mm256_add_epi8(chars, _mm256_shuffle_epi8(offsets, row));
            let pairs = _mm256_maddubs_epi16(sextets, _mm256_set1_epi32(0x0140_0140));
            let triples = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x0001_1000));
            let lanes = _mm256_shuffle_epi8(triples, big_endian);
            let bytes = _mm256_permutevar8x32_epi32(lanes, _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 7, 7));
            // SAFETY: the vector has STORED bytes of capacity after len (checked above), and the first MADE of them
            // are written before set_len counts them.
            unsafe {
                _mm256_storeu_si256(out.as_mut_ptr().add(len).cast(), bytes);
                out.set_len(len + MADE);
            }
            taken += BLOCK;
        }
        taken
    }
}

#[cfg(test)]
mod tests;
