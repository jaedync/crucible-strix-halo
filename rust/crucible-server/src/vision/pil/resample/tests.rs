//! The block size of the coefficients must not change a pixel.
use super::*;
use crate::vision::{image_digest, pil::convert::rgb_bytes};
use proptest::prelude::*;

/// The bytes of (index * 2654435761) mod 2^32: every pixel has its own color.
fn noise(xsize: usize, ysize: usize) -> Im {
    let mut im = Im::new(Mode::Rgb, xsize, ysize).expect("image");
    for (i, pixel) in im.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let [r, g, b, _] = (i as u32).wrapping_mul(2_654_435_761).to_be_bytes();
        *pixel = [r, g, b, 0];
    }
    im
}

#[test]
fn blocks_match_pillow_on_strips_and_on_both_axes() {
    // sha256 of the RGB bytes of Pillow 12.3.0, Image.resize((width, height), BICUBIC and LANCZOS).
    // The whole tables of the strips have 1.2 million (BICUBIC) and 1.8 million (LANCZOS) coefficients, so the default
    // budget splits them.
    for ((xsize, ysize), (width, height), bicubic, lanczos) in [
        (
            (300_000, 1),
            (28, 28),
            "77f090a579a9a0a1093f9fc5cd61f8ba3db0213f63810825fb0931f09dd13418",
            "e9ea3c006929b2a767799e12cb0de02c1bb883c40cab6f7b41ccfc2a67952a74",
        ),
        (
            (1, 300_000),
            (28, 28),
            "33c7b8f956370e6d7a76224d96affd785774732a4985ef4b4b2c6425013b8f35",
            "1ebb54da24427db278332f32e9f3dea9abf729749b84a5cdf0ba05c361f63c26",
        ),
        (
            (640, 3),
            (84, 28),
            "851cbc893997f7a7f4452d74062a204ee1c668bf5f72e15c36c67051586126a7",
            "bdd0368652354027761848bb070bd78c858ac12178bc337bfadc2d512788a828",
        ),
        (
            (97, 141),
            (56, 84),
            "9e1424bf50033089c0dbac17aa4efa62af46d46b14239cea55cf80fd8fd73bb4",
            "82b482f3dda94da38b40f08362c9d66e47eeafc05c2537ca95b07bd7e95a58fd",
        ),
        (
            (13, 9),
            (40, 27),
            "a7fb7737f24d3cb33690d6f0d425ea87bdaac45708ef2b28509892998b1aa0c1",
            "6e7896784a4d94714a974cb0045d7847346c05d2dfe15bcc78982e83f6a63cfc",
        ),
    ] {
        let im = noise(xsize, ysize);
        for (filter, digest) in [(BICUBIC, bicubic), (LANCZOS, lanczos)] {
            for budget in [1, 97, COEFFICIENT_BUDGET, usize::MAX] {
                let out = resize(&im, width, height, filter, budget).expect("resize");
                let actual = image_digest(height as i64, width as i64, &rgb_bytes(&out).expect("rgb"));
                assert_eq!(actual, digest, "{xsize}x{ysize} to {width}x{height}, budget {budget}");
            }
        }
    }
}

proptest! {
    #[test]
    fn any_budget_gives_the_pixels_of_one_table(
        (xsize, ysize) in prop_oneof![(1usize..=90, 1usize..=90), (300usize..=4000, 1usize..=3), (1usize..=3, 300usize..=4000)],
        width in 1usize..=90,
        height in 1usize..=90,
        budget in 1usize..=5000,
    ) {
        let im = noise(xsize, ysize);
        for filter in [BICUBIC, LANCZOS] {
            let whole = resize(&im, width, height, filter, usize::MAX).expect("resize");
            prop_assert!(resize(&im, width, height, filter, budget).expect("resize") == whole);
        }
    }
}
