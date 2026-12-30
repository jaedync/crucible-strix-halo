//! The PNG row filters of Pillow's ZipDecode.c, with AVX2 for the pixel sizes 3, 4, 6 and 8 bytes.

/// Undoes the filter of one row in place. `previous` is the row above without its filter (zeros above the first row),
/// and `bpp` is the filter distance. False: the filter type is unknown.
pub fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], bpp: usize) -> bool {
    let previous = &previous[..row.len()];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU has AVX2.
        if unsafe { avx2::unfilter(filter, row, previous, bpp) } {
            return true;
        }
    }
    scalar(filter, row, previous, bpp)
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a16, b16, c16) = (i32::from(a), i32::from(b), i32::from(c));
    let pa = (b16 - c16).abs();
    let pb = (a16 - c16).abs();
    let pc = (a16 + b16 - 2 * c16).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn scalar(filter: u8, row: &mut [u8], previous: &[u8], bpp: usize) -> bool {
    // The pixels left of the row are zero.
    let first = bpp.min(row.len());
    match filter {
        0 => {}
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        2 => {
            for (byte, up) in row.iter_mut().zip(previous) {
                *byte = byte.wrapping_add(*up);
            }
        }
        3 => {
            for (byte, up) in row[..first].iter_mut().zip(previous) {
                *byte = byte.wrapping_add(up / 2);
            }
            for i in bpp..row.len() {
                let average = (u16::from(row[i - bpp]) + u16::from(previous[i])) / 2;
                row[i] = row[i].wrapping_add(average as u8);
            }
        }
        4 => {
            for (byte, up) in row[..first].iter_mut().zip(previous) {
                *byte = byte.wrapping_add(*up);
            }
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(paeth(row[i - bpp], previous[i], previous[i - bpp]));
            }
        }
        _ => return false,
    }
    true
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    /// False, with the row unchanged, when the scalar code must do the row.
    #[target_feature(enable = "avx2")]
    pub fn unfilter(filter: u8, row: &mut [u8], previous: &[u8], bpp: usize) -> bool {
        if filter == 2 {
            up(row, previous);
            return true;
        }
        match bpp {
            3 => pixels::<3>(filter, row, previous),
            4 => pixels::<4>(filter, row, previous),
            6 => pixels::<6>(filter, row, previous),
            8 => pixels::<8>(filter, row, previous),
            _ => false,
        }
    }

    #[target_feature(enable = "avx2")]
    fn pixels<const BPP: usize>(filter: u8, row: &mut [u8], previous: &[u8]) -> bool {
        if !row.len().is_multiple_of(BPP) {
            return false;
        }
        match filter {
            1 => sub::<BPP>(row),
            3 => average::<BPP>(row, previous),
            4 => paeth::<BPP>(row, previous),
            _ => return false,
        }
        true
    }

    #[target_feature(enable = "avx2")]
    fn up(row: &mut [u8], previous: &[u8]) {
        let (blocks, rest) = row.as_chunks_mut::<32>();
        let (above, above_rest) = previous.as_chunks::<32>();
        for (block, above) in blocks.iter_mut().zip(above) {
            // SAFETY: both blocks have 32 bytes, and the loads and the store need no alignment.
            unsafe {
                let sum = _mm256_add_epi8(
                    _mm256_loadu_si256(block.as_ptr().cast()),
                    _mm256_loadu_si256(above.as_ptr().cast()),
                );
                _mm256_storeu_si256(block.as_mut_ptr().cast(), sum);
            }
        }
        for (byte, above) in rest.iter_mut().zip(above_rest) {
            *byte = byte.wrapping_add(*above);
        }
    }

    #[target_feature(enable = "avx2")]
    fn load16(bytes: &[u8; 16]) -> __m128i {
        // SAFETY: the array has 16 bytes and the load needs no alignment.
        unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) }
    }

    /// A shuffle that moves every byte `pixels` pixels up and puts zeros below.
    const fn shift(distance: usize) -> [u8; 16] {
        let mut table = [0x80; 16];
        let mut i = distance;
        while i < 16 {
            table[i] = (i - distance) as u8;
            i += 1;
        }
        table
    }

    /// Whole pixels that fit in 16 bytes, in bytes.
    const fn group(bpp: usize) -> usize {
        16 / bpp * bpp
    }

    /// Sub: a running sum over the pixels, as a prefix sum inside each group of pixels plus the last pixel before it.
    #[target_feature(enable = "avx2")]
    fn sub<const BPP: usize>(row: &mut [u8]) {
        let shifts = [load16(&shift(BPP)), load16(&shift(2 * BPP)), load16(&shift(4 * BPP))];
        let (mut last_table, mut keep_table) = ([0u8; 16], [0u8; 16]);
        for i in 0..16 {
            last_table[i] = (group(BPP) - BPP + i % BPP) as u8;
            keep_table[i] = if i < group(BPP) { 0xff } else { 0 };
        }
        let (last, keep) = (load16(&last_table), load16(&keep_table));
        let mut carry = _mm_setzero_si128();
        let mut at = 0;
        while let Some(bytes) = row[at..].first_chunk_mut::<16>() {
            let raw = load16(bytes);
            let mut sum = raw;
            for table in shifts {
                sum = _mm_add_epi8(sum, _mm_shuffle_epi8(sum, table));
            }
            sum = _mm_add_epi8(sum, carry);
            carry = _mm_shuffle_epi8(sum, last);
            // SAFETY: the array has 16 bytes and the store needs no alignment. The bytes after the group stay raw.
            unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), _mm_blendv_epi8(raw, sum, keep)) };
            at += group(BPP);
        }
        for i in at.max(BPP)..row.len() {
            row[i] = row[i].wrapping_add(row[i - BPP]);
        }
    }

    /// One pixel in the low bytes, zeros above.
    #[target_feature(enable = "avx2")]
    fn load<const BPP: usize>(pixel: &[u8; BPP]) -> __m128i {
        if BPP == 4 {
            return _mm_cvtsi32_si128(i32::from_le_bytes(std::array::from_fn(|i| pixel[i])));
        }
        if BPP == 3 {
            let low = u32::from(u16::from_le_bytes([pixel[0], pixel[1]]));
            return _mm_cvtsi32_si128((low | u32::from(pixel[2]) << 16) as i32);
        }
        let mut bytes = [0; 8];
        bytes[..BPP].copy_from_slice(pixel);
        _mm_cvtsi64_si128(i64::from_le_bytes(bytes))
    }

    #[target_feature(enable = "avx2")]
    fn store<const BPP: usize>(pixel: &mut [u8; BPP], value: __m128i) {
        pixel.copy_from_slice(&_mm_cvtsi128_si64(value).to_le_bytes()[..BPP]);
    }

    /// Average: PAVGB rounds up, so the low bit of a ^ b comes off again.
    #[target_feature(enable = "avx2")]
    fn average<const BPP: usize>(row: &mut [u8], previous: &[u8]) {
        let one = _mm_set1_epi8(1);
        let mut a = _mm_setzero_si128();
        for (pixel, above) in row.as_chunks_mut::<BPP>().0.iter_mut().zip(previous.as_chunks::<BPP>().0) {
            let b = load(above);
            let round = _mm_and_si128(_mm_xor_si128(a, b), one);
            let mean = _mm_sub_epi8(_mm_avg_epu8(a, b), round);
            a = _mm_add_epi8(load(pixel), mean);
            store(pixel, a);
        }
    }

    /// Paeth in 16-bit lanes. The order of the two blends keeps the tie order a, b, c.
    #[target_feature(enable = "avx2")]
    fn paeth<const BPP: usize>(row: &mut [u8], previous: &[u8]) {
        let (mut a, mut c) = (_mm_setzero_si128(), _mm_setzero_si128());
        for (pixel, above) in row.as_chunks_mut::<BPP>().0.iter_mut().zip(previous.as_chunks::<BPP>().0) {
            let b = _mm_cvtepu8_epi16(load(above));
            let (to_a, to_b) = (_mm_sub_epi16(b, c), _mm_sub_epi16(a, c));
            let pc = _mm_abs_epi16(_mm_add_epi16(to_a, to_b));
            let (pa, pb) = (_mm_abs_epi16(to_a), _mm_abs_epi16(to_b));
            let least = _mm_min_epi16(pc, _mm_min_epi16(pa, pb));
            let b_or_c = _mm_blendv_epi8(c, b, _mm_cmpeq_epi16(least, pb));
            let nearest = _mm_blendv_epi8(b_or_c, a, _mm_cmpeq_epi16(least, pa));
            let sum = _mm_add_epi8(load(pixel), _mm_packus_epi16(nearest, nearest));
            store(pixel, sum);
            a = _mm_cvtepu8_epi16(sum);
            c = b;
        }
    }
}

#[cfg(test)]
mod tests;
