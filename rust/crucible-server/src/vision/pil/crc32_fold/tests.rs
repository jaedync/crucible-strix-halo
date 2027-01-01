//! The CRC with folding against zlib's own, and against the definition.
use super::super::zlib::{crc32, crc32_folded, crc32_scalar};
use super::*;
use proptest::prelude::*;

fn text(size: usize) -> Vec<u8> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let word = || {
        state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
        (state >> 32) as u8
    };
    std::iter::repeat_with(word).take(size).collect()
}

/// One bit at a time, as the PNG specification defines it.
fn by_definition(crc: u32, data: &[u8]) -> u32 {
    let step = |register: u32, _| (register >> 1) ^ if register & 1 == 1 { POLYNOMIAL } else { 0 };
    !data.iter().fold(!crc, |register, &byte| (0..8).fold(register ^ u32::from(byte), step))
}

/// The scalar path gives the same CRC, so only this test shows that a CPU with the instruction uses it.
#[test]
fn a_long_text_is_folded_when_the_cpu_has_the_instruction() {
    let data = text(MIN_BYTES + 1);
    for size in [0, MIN_BYTES - 1, MIN_BYTES, MIN_BYTES + 1] {
        let folded = size >= MIN_BYTES && is_x86_feature_detected!("pclmulqdq");
        assert_eq!(crc32_folded(0, &data[..size]), folded.then(|| crc32_scalar(0, &data[..size])), "{size} bytes");
    }
}

#[test]
fn the_folded_block_has_the_crc_of_the_text() {
    if !is_x86_feature_detected!("pclmulqdq") {
        return;
    }
    let data = text(400);
    for size in 0..data.len() {
        for register in [0, !0, 0x1234_5678] {
            // SAFETY: the CPU has the feature.
            let folded = unsafe { fold(register, &data[..size]) };
            assert_eq!(folded.is_some(), size >= MIN_BYTES, "{size} bytes");
            let Some((block, tail)) = folded else { continue };
            assert_eq!(tail.len(), size % BLOCK);
            let whole = by_definition(by_definition(!0, &block), tail);
            assert_eq!(whole, by_definition(!register, &data[..size]), "{size} bytes, register {register:x}");
        }
    }
}

#[test]
fn the_crc_equals_that_of_zlib_for_each_short_length_and_alignment() {
    let data = text(4096 + 16);
    for size in 0..=4096 {
        let at = size % 16;
        assert_eq!(crc32(0, &data[at..at + size]), crc32_scalar(0, &data[at..at + size]), "{size} bytes");
    }
    for size in [63, 64, 65, 127, 128, 143, 144, 1000] {
        for at in 0..16 {
            let part = &data[at..at + size];
            assert_eq!(crc32(size as u32, part), crc32_scalar(size as u32, part), "{size} bytes at {at}");
        }
    }
}

#[test]
fn the_crc_equals_that_of_zlib_up_to_16_mib() {
    let data = text((16 << 20) + 15);
    let sizes = (12..=24).flat_map(|power| [(1usize << power) - 1, 1 << power, (1 << power) + 15]);
    for size in sizes {
        assert_eq!(crc32(0, &data[..size]), crc32_scalar(0, &data[..size]), "{size} bytes");
    }
}

proptest! {
    #[test]
    fn a_text_in_parts_has_the_crc_of_the_whole(
        data in prop::collection::vec(any::<u8>(), 0..2048), start in any::<u32>(), cut in any::<prop::sample::Index>(),
    ) {
        let (first, second) = data.split_at(cut.index(data.len() + 1));
        let whole = crc32_scalar(start, &data);
        prop_assert_eq!(crc32(start, &data), whole);
        prop_assert_eq!(crc32(crc32(start, first), second), whole);
    }
}
