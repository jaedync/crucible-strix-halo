//! Im::pad against a canvas that gets its color first and the image after that.
use super::*;
use proptest::prelude::*;

/// An image of a mode with 1, 2 or 4 bytes for each pixel. A P image has a palette that is not the default one.
fn image(mode: Mode, xsize: usize, ysize: usize) -> Im {
    let mut im = Im::new(mode, xsize, ysize).expect("image");
    im.data = sample_bytes(im.data.len());
    if mode == Mode::P {
        im.putpalette("RGB", &sample_bytes(3 * 256)).expect("palette");
    }
    im
}

proptest! {
    #[test]
    fn a_padded_image_equals_the_image_over_a_filled_canvas(
        mode in prop::sample::select(vec![Mode::L, Mode::P, Mode::I16, Mode::Rgb]),
        (xsize, ysize) in (0usize..40, 0usize..40),
        (left, right) in (0usize..20, 0usize..20),
        (above, below) in (0usize..20, 0usize..20),
        color in any::<[u8; 4]>(),
    ) {
        let im = image(mode, xsize, ysize);
        let size = mode.pixelsize();
        let mut canvas = Im::new(mode, left + xsize + right, above + ysize + below).expect("canvas");
        canvas.palette = im.palette.clone();
        canvas.data.chunks_exact_mut(size).for_each(|pixel| pixel.copy_from_slice(&color[..size]));
        for y in 0..ysize {
            canvas.row_mut(above + y)[size * left..size * (left + xsize)].copy_from_slice(im.row(y));
        }
        prop_assert_eq!(im.pad(canvas.xsize, canvas.ysize, (left, above), color), Ok(canvas));
    }
}

#[test]
fn an_image_that_does_not_fit_the_canvas_is_an_error() {
    let im = image(Mode::Rgb, 4, 3);
    assert_eq!(im.pad(4, 3, (0, 0), [0; 4]), Ok(im.clone()));
    for (xsize, ysize, at) in [(3, 3, (0, 0)), (4, 2, (0, 0)), (4, 3, (1, 0)), (4, 3, (0, 1)), (8, 8, (usize::MAX, 0))]
    {
        assert!(im.pad(xsize, ysize, at, [0; 4]).is_err(), "{xsize}x{ysize} at {at:?}");
    }
}

/// No row and no column needs memory, and a canvas that is too large is an error, not a panic or an abort.
#[test]
fn a_canvas_without_pixels_or_with_too_many_of_them_does_not_panic() {
    let empty = image(Mode::Rgb, 0, 0);
    for (xsize, ysize) in [(5, 0), (1 << 60, 0), (0, 5), (0, usize::MAX)] {
        let canvas = empty.pad(xsize, ysize, (0, 0), [7; 4]).expect("a canvas without pixels");
        assert_eq!((canvas.xsize, canvas.ysize, canvas.data.capacity()), (xsize, ysize, 0));
    }
    let too_large = |xsize, ysize| empty.pad(xsize, ysize, (0, 0), [7; 4]);
    // The bytes of one row do not fit a usize, also when there is no row.
    assert_eq!(too_large(usize::MAX, 0), fail("image too large"));
    assert_eq!(too_large(usize::MAX, 3), fail("image too large"));
    assert_eq!(too_large(1 << 40, 1 << 40), fail("image too large"));
    // They fit a usize, but no allocation can have them.
    assert_eq!(too_large(1 << 61, 1), fail("out of memory"));
}
