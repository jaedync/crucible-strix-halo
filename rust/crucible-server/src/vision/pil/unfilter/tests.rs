//! The AVX2 rows must be the rows of the scalar code, which follows the PNG specification.
use super::*;
use proptest::prelude::*;

#[test]
fn paeth_takes_every_predictor() {
    // Every (a, b, c), one per row: the second pixel sees a on its left, b above and c above on the left.
    for bpp in [3, 4, 6, 8] {
        for a in 0..=255u8 {
            for b in 0..=255u8 {
                for c in (0..=255u8).step_by(bpp) {
                    let above: [u8; 8] = std::array::from_fn(|i| c.wrapping_add(i as u8));
                    let mut previous = [b; 16];
                    previous[..bpp].copy_from_slice(&above[..bpp]);
                    // Filter 4 with zero raw bytes copies the predictor, so set the left pixel to a first.
                    let mut row = [7u8; 16];
                    for (raw, up) in row.iter_mut().zip(&above[..bpp]) {
                        *raw = a.wrapping_sub(*up);
                    }
                    let mut expected = row;
                    let previous = &previous[..2 * bpp];
                    assert!(scalar(4, &mut expected[..2 * bpp], previous, bpp));
                    assert!(unfilter(4, &mut row[..2 * bpp], previous, bpp));
                    assert_eq!(row, expected, "bpp {bpp} a {a} b {b} c {c}");
                    assert!(expected[..bpp].iter().all(|&v| v == a));
                }
            }
        }
    }
}

#[test]
fn unknown_filters_are_refused() {
    for bpp in 1..=8 {
        for filter in 5..=255 {
            assert!(!unfilter(filter, &mut [1; 24], &[2; 24], bpp));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(4096))]
    #[test]
    fn rows_match_the_scalar_code(
        bpp in 1usize..=8,
        filter in 0u8..=4,
        bytes in proptest::collection::vec(any::<(u8, u8)>(), 0..700),
        whole in any::<bool>(),
        extra in 0usize..3,
    ) {
        let len = if whole { bytes.len() / bpp * bpp } else { bytes.len() };
        let mut row: Vec<u8> = bytes[..len].iter().map(|b| b.0).collect();
        // The buffer of the row above can be longer than the row (interlaced passes).
        let mut previous: Vec<u8> = bytes[..len].iter().map(|b| b.1).collect();
        previous.extend(std::iter::repeat_n(0xaa, extra));
        let mut expected = row.clone();
        prop_assert!(scalar(filter, &mut expected, &previous, bpp));
        prop_assert!(unfilter(filter, &mut row, &previous, bpp));
        prop_assert_eq!(row, expected);
    }
}
