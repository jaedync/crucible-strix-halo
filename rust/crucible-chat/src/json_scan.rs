//! The search for the bytes that a JSON string escapes, 16 bytes at a time where the CPU has SSE2 (every x86-64 has it).

/// True for a byte that a JSON string cannot hold as it is: a control character below 0x20, the quote, the backslash and,
/// with ASCII only, every byte above 0x7e.
#[inline(always)]
fn escaped(byte: u8, ensure_ascii: bool) -> bool {
    byte < 0x20 || byte == b'"' || byte == b'\\' || (ensure_ascii && byte > 0x7e)
}

/// The number of bytes before the first one that needs an escape.
#[inline]
pub(crate) fn plain_len(text: &[u8], ensure_ascii: bool) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if text.len() >= sse2::BLOCK {
        return sse2::plain_len(text, ensure_ascii);
    }
    text.iter().position(|&byte| escaped(byte, ensure_ascii)).unwrap_or(text.len())
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod sse2 {
    use std::arch::x86_64::*;

    pub(super) const BLOCK: usize = 16;

    /// One bit for each byte that needs an escape.
    #[inline(always)]
    fn escaped_bits(block: &[u8; BLOCK], ensure_ascii: bool) -> u32 {
        // SAFETY: this module exists only with SSE2, and the load reads the 16 bytes of the block with no alignment.
        unsafe {
            let bytes = _mm_loadu_si128(block.as_ptr().cast());
            let equal = |byte: u8| _mm_cmpeq_epi8(bytes, _mm_set1_epi8(byte as i8));
            // An unsigned "at most" and "at least": the smaller or the larger one of the two is the byte itself.
            let control = _mm_cmpeq_epi8(_mm_min_epu8(bytes, _mm_set1_epi8(0x1f)), bytes);
            let mut found = _mm_or_si128(control, _mm_or_si128(equal(b'"'), equal(b'\\')));
            if ensure_ascii {
                let above = _mm_cmpeq_epi8(_mm_max_epu8(bytes, _mm_set1_epi8(0x7f)), bytes);
                found = _mm_or_si128(found, above);
            }
            _mm_movemask_epi8(found) as u32
        }
    }

    /// text has 16 bytes or more.
    pub(super) fn plain_len(text: &[u8], ensure_ascii: bool) -> usize {
        let (blocks, rest) = text.as_chunks::<BLOCK>();
        for (at, block) in blocks.iter().enumerate() {
            let bits = escaped_bits(block, ensure_ascii);
            if bits != 0 {
                return at * BLOCK + bits.trailing_zeros() as usize;
            }
        }
        // The last 16 bytes again: the ones before the rest are plain.
        match text.last_chunk::<BLOCK>().filter(|_| !rest.is_empty()) {
            Some(block) => match escaped_bits(block, ensure_ascii) {
                0 => text.len(),
                bits => text.len() - BLOCK + bits.trailing_zeros() as usize,
            },
            None => text.len(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(text: &[u8], ensure_ascii: bool) -> usize {
        text.iter().position(|&byte| escaped(byte, ensure_ascii)).unwrap_or(text.len())
    }

    /// Each byte value at each place of each length, with plain bytes before it and a second escape after it.
    #[test]
    fn the_first_escape_is_found_at_each_place() {
        for ensure_ascii in [false, true] {
            for len in 0..=50 {
                let plain = vec![b'a'; len];
                assert_eq!(plain_len(&plain, ensure_ascii), len);
                for at in 0..len {
                    for byte in 0..=255 {
                        let mut text = plain.clone();
                        text[at] = byte;
                        assert_eq!(plain_len(&text, ensure_ascii), scalar(&text, ensure_ascii), "{len} {at} {byte}");
                        text[len - 1] = b'"';
                        assert_eq!(plain_len(&text, ensure_ascii), scalar(&text, ensure_ascii), "{len} {at} {byte}");
                    }
                }
            }
        }
    }
}
