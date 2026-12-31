//! Im::pad against a canvas that gets its color first and the image after that.
use super::*;
use proptest::prelude::*;

fn image(xsize: usize, ysize: usize) -> Im {
    let mut im = Im::new(Mode::Rgb, xsize, ysize).expect("image");
    im.data = sample_bytes(im.data.len());
    im
}

proptest! {
    #[test]
    fn a_padded_image_equals_the_image_over_a_filled_canvas(
        (xsize, ysize) in (1usize..40, 1usize..40),
        (left, right) in (0usize..20, 0usize..20),
        (above, below) in (0usize..20, 0usize..20),
        color in any::<[u8; 4]>(),
    ) {
        let im = image(xsize, ysize);
        let mut canvas = Im::new(Mode::Rgb, left + xsize + right, above + ysize + below).expect("canvas");
        canvas.data.as_chunks_mut::<4>().0.fill(color);
        for y in 0..ysize {
            canvas.row_mut(above + y)[4 * left..4 * (left + xsize)].copy_from_slice(im.row(y));
        }
        prop_assert_eq!(im.pad(canvas.xsize, canvas.ysize, (left, above), color), Ok(canvas));
    }
}

#[test]
fn an_image_that_does_not_fit_the_canvas_is_an_error() {
    let im = image(4, 3);
    assert_eq!(im.pad(4, 3, (0, 0), [0; 4]), Ok(im.clone()));
    for (xsize, ysize, at) in [(3, 3, (0, 0)), (4, 2, (0, 0)), (4, 3, (1, 0)), (4, 3, (0, 1)), (8, 8, (usize::MAX, 0))]
    {
        assert!(im.pad(xsize, ysize, at, [0; 4]).is_err(), "{xsize}x{ysize} at {at:?}");
    }
    assert!(im.pad(usize::MAX, 3, (0, 0), [0; 4]).is_err());
}
