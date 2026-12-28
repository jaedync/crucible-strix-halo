use super::*;
use crate::cli::native_tokenizer::tests::vision::{image, settings};
use proptest::prelude::*;

#[test]
fn python_candidate_order_breaks_equal_aspect_ties() {
    // HF smart_resize on CPython (64-bit), all floor pairs from 0 to 63 plus one source pixel.
    let mut digest = Sha256::new();
    for h in (1..1793).step_by(28) {
        for w in (1..1793).step_by(28) {
            let (height, width) = muse::resize(h, w, 4096 * 784).unwrap();
            digest.update((height as u32).to_le_bytes());
            digest.update((width as u32).to_le_bytes());
        }
    }
    assert_eq!(format!("{:x}", digest.finalize()), "74c8fc29e09c65d3d0a4867ce7a278e03e84c842f9f5a0fd044126b0d732be12");
}

proptest! {
    #[test]
    fn grid_minimizes_aspect_error(h in 1..=200_000i64, w in 1..=200_000i64, limit in 1..=5000i64) {
        let (height, width) = muse::resize(h, w, limit * 784).unwrap();
        let cap = limit.min(4096);
        prop_assert!(height > 0 && width > 0 && height * width <= cap * 784);
        prop_assert_eq!((height % 28, width % 28), (0, 0));
        let ratio = h as f64 / w as f64;
        let actual = (height as f64 / width as f64 - ratio).abs();
        let scale = ((cap * 784) as f64 / (h * w) as f64).sqrt().min(1.0) / 28.0;
        let (y, x) = (h as f64 * scale, w as f64 * scale);
        for a in [y.floor(), y.ceil()] {
            for b in [x.floor(), x.ceil()] {
                if a > 0. && b > 0. && a * b <= cap as f64 {
                    prop_assert!(actual <= (a / b - ratio).abs() + 1e-10);
                }
            }
        }
    }
}

#[test]
fn thin_grid_and_explicit_pixel_cap_stay_in_budget() {
    assert_eq!(muse::resize(200_000, 1, 4096 * 784).unwrap(), (4096 * 28, 28));
    assert_eq!(muse::resize(281, 691, 65536).unwrap(), (140, 392));
    assert!(muse::resize(0, 1, 784).is_err());
    assert!(muse::resize(1, 2, 783).is_err());
}

#[test]
fn lanczos_downsample_matches_pillow_on_both_axes() {
    let mut im = pil::Im::new(pil::Mode::Rgb, 102, 61).unwrap();
    for (i, pixel) in im.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        pixel.copy_from_slice(&[(i * 97 + 11) as u8, (i * 53 + 127) as u8, (i * 13 + 1) as u8, 255]);
    }
    let out = pil::resample::resize_lanczos(&im, 84, 56).unwrap();
    assert_eq!(
        image_digest(56, 84, &pil::convert::rgb_bytes(&out).expect("rgb")),
        "c30a1639727c45054dcc2bc7a3dd5d96553fe988c154ae7bce64e3e6bbc42c6b"
    );
}

#[test]
fn resize_matches_the_processor_for_tiny_tall_square_and_oversized_images() {
    let settings = settings("muse_glimmer");
    for ((h, w), expected) in [
        ((1, 1), (28, 28)),
        ((24, 4800), (28, 4816)),
        ((8000, 40), (8008, 56)),
        ((64, 64), (84, 84)),
        ((864, 864), (840, 840)),
        ((445, 701), (448, 700)),
        ((1792, 1792), (1792, 1792)),
        ((1793, 1793), (1792, 1792)),
        ((2743, 1889), (2156, 1484)),
    ] {
        let part = image(h, w, [5, 6, 7]);
        let im = decode_url(part.get("image_url").unwrap().as_str().unwrap(), &settings, 0).unwrap();
        assert_eq!((im.height, im.width), expected, "{h} x {w}");
        assert_eq!(im.tokens(), expected.0 * expected.1 / 784);
    }
}

/// A 24-bit BMP of the noise that made the Pillow digests: the bytes of (index * 2654435761) mod 2^32.
fn noise_bmp(height: usize, width: usize) -> Vec<u8> {
    let stride = (width * 3).next_multiple_of(4);
    let mut bmp = b"BM".to_vec();
    for field in [54 + stride * height, 0, 54, 40, width, height, 1 | 24 << 16, 0, stride * height, 0, 0, 0, 0] {
        bmp.extend((field as u32).to_le_bytes());
    }
    for y in (0..height).rev() {
        for x in 0..width {
            let v = ((y * width + x) as u32).wrapping_mul(2_654_435_761);
            bmp.extend([(v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8]);
        }
        bmp.resize(54 + stride * (height - y), 0);
    }
    bmp
}

#[test]
fn an_aspect_of_exactly_200_to_1_fills_the_grid() {
    for (h, w) in [(1, 200), (200, 1), (100, 20_000), (20_000, 100), (7, 1400)] {
        let (height, width) = muse::resize(h, w, 4096 * 784).unwrap();
        let c = muse::canvas(h, w, 4096 * 784).unwrap();
        assert_eq!((c.height, c.width, c.content_h, c.content_w), (height, width, height, width), "{h} x {w}");
        assert_eq!((c.offset_y, c.offset_x), (0, 0));
    }
    let im = decode_bytes(&noise_bmp(100, 20_000), &settings("muse_glimmer"), 0).unwrap();
    assert_eq!((im.height, im.width), (112, 20_020));
    assert_eq!(im.digest, "387fad8802de49c7af01fbcfb4506446a75ec480ac6523464c1472644da2c698");
}

#[test]
fn a_strip_over_200_to_1_is_centered_on_gray() {
    // Digests from Pillow 12.3.0: Image.new("RGB", size, (128, 128, 128)), then paste the LANCZOS resize.
    for ((h, w), size, content, digest) in [
        (
            (100, 20_100),
            (112, 20_104),
            (6..106, 2..20_102),
            "64ff2a91d8f53741f89ad41b1c3da72f3cc624989e6523df1cede0eea6fb7df6",
        ),
        (
            (24_000, 3),
            (22_932, 140),
            (0..22_932, 68..71),
            "751506f39db2a3462ae6f678e1c680a6e76dde7ee40f4f36d920d81d8cf3f3cf",
        ),
    ] {
        let im = decode_bytes(&noise_bmp(h, w), &settings("muse_glimmer"), 0).unwrap();
        assert_eq!((im.height, im.width), size, "{h} x {w}");
        for (i, pixel) in im.rgb.as_chunks::<3>().0.iter().enumerate() {
            let (y, x) = (i as i64 / im.width, i as i64 % im.width);
            assert!(*pixel == [128; 3] || (content.0.contains(&y) && content.1.contains(&x)), "{y}, {x}");
        }
        assert_eq!(im.digest, digest, "{h} x {w}");
        let tokens = im.tokens();
        assert_eq!((tokens * 784 * 3) as usize, im.rgb.len());
        let (ids, offsets) = expand_pads(&[2, 200092, 9], &[im], &MUSE_GLIMMER_VISION).unwrap();
        assert_eq!(offsets, [2]);
        assert_eq!(ids.iter().filter(|&&id| id == 200092).count() as i64, tokens);
    }
}

#[test]
fn a_strip_that_fits_keeps_its_pixels_inside_a_gray_border() {
    for (h, w, size) in [
        (1, 201, (28, 224)),
        (201, 1, (224, 28)),
        (10, 2001, (28, 2016)),
        (2001, 10, (2016, 28)),
        (1, 4800, (28, 4816)),
        (8000, 2, (8008, 56)),
    ] {
        let part = image(h, w, [5, 6, 7]);
        let im = decode_url(part.get("image_url").unwrap().as_str().unwrap(), &settings("muse_glimmer"), 0).unwrap();
        assert_eq!((im.height, im.width, im.tokens()), (size.0, size.1, size.0 * size.1 / 784));
        let pixels = im.rgb.as_chunks::<3>().0;
        assert_eq!(pixels.iter().filter(|&&p| p == [5, 6, 7]).count() as u32, h * w);
        assert_eq!(pixels.iter().filter(|&&p| p == [128; 3]).count() as i64, size.0 * size.1 - i64::from(h * w));
    }
}

proptest! {
    #[test]
    fn strip_canvas_stays_in_budget(short in 1i64..=300, extra in 1..=13_000_000i64, limit in 1..=5000i64) {
        let long = MAX_ASPECT * short + extra;
        let c = muse::canvas(short, long, limit * 784).unwrap();
        prop_assert_eq!((c.height % 28, c.width % 28), (0, 0));
        prop_assert!(c.height * c.width <= limit.min(4096) * 784);
        prop_assert!(c.width >= c.height && c.width <= MAX_ASPECT * c.height);
        prop_assert!(c.content_w == long.min(c.width) && (1..=c.height).contains(&c.content_h));
        // The short side keeps the source aspect to the nearest pixel, with a minimum of one.
        let exact = short as f64 * c.content_w as f64 / long as f64;
        prop_assert!((c.content_h as f64 - exact).abs() <= 0.5 || (c.content_h == 1 && exact < 1.0));
        prop_assert!((0..=1).contains(&(c.height - c.content_h - 2 * c.offset_y as i64)));
        prop_assert!((0..=1).contains(&(c.width - c.content_w - 2 * c.offset_x as i64)));
        // No other grid of these limits gives the content a longer side.
        for rows in 1..=8 {
            prop_assert!(c.content_w >= long.min(28 * (MAX_ASPECT * rows).min(limit.min(4096) / rows)));
        }
        let t = muse::canvas(long, short, limit * 784).unwrap();
        prop_assert_eq!((t.height, t.width, t.content_h, t.content_w), (c.width, c.height, c.content_w, c.content_h));
        prop_assert_eq!((t.offset_y, t.offset_x), (c.offset_x, c.offset_y));
    }

    #[test]
    fn images_up_to_200_to_1_keep_the_processor_grid(h in 1..=20_000i64, w in 1..=20_000i64, limit in 1..=5000i64) {
        prop_assume!(h.max(w) <= MAX_ASPECT * h.min(w));
        let c = muse::canvas(h, w, limit * 784).unwrap();
        let grid = muse::resize(h, w, limit * 784).unwrap();
        prop_assert_eq!((c.height, c.width), grid);
        prop_assert_eq!((c.content_h, c.content_w, c.offset_y, c.offset_x), (grid.0, grid.1, 0, 0));
    }
}

#[test]
fn processor_rgb_and_lanczos_match_pillow() {
    // Six RGBA pixels, including transparent color. Pillow convert("RGB") discards alpha before resize.
    let raw = b64(concat!(
        "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAYAAACddGYaAAAAI0lEQVR4nGPgrmdkyNnCF3z2",
        "pfQyFuX56j+Vr/AGK1/h/QkAca4Jvvu9YJkAAAAASUVORK5CYII="
    ));
    let im = decode_bytes(&raw, &settings("muse_glimmer"), 0).unwrap();
    assert_eq!((im.height, im.width, im.tokens(), im.rgb.len()), (28, 28, 1, 2352));
    assert_eq!(im.digest, "9e918a1b2471d1cbaef090f5f25b467f97ac1529c90c81fae353d62b1449621b");
}

const ORIENTED_PNG: &str = concat!(
    "iVBORw0KGgoAAAANSUhEUgAAAHAAAABECAAAAAB8YO4sAAAAGmVYSWZNTQAqAAAACAABARIAAwAAAAEABgAAAAAAANZnS2kA",
    "AAA/SURBVHja7c0xEQAwDMSwbxmEP6lAKocMWSrvPp3KrB5+N8sBgUAgEAgEAoFAIBAIBAKBQCAQCAQCgUDgP+ADTDUBabFM",
    "6UAAAAAASUVORK5CYII=",
);

#[test]
fn exif_orientation_precedes_aspect_selection_for_url_images() {
    // A 112 x 68 frame with a light right half. EXIF 6 puts the light half at the bottom.
    for encoded in [
        // JPEG
        concat!(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAAIBAQEBAQIBAQEC",
            "AgICAgQDAgICAgUEBAMEBgUGBgYFBgYGBwkIBgcJBwYGCAsICQoKCgoKBggLDAsKDAkKCgr/wAALCABEAHABAREA/8QAFgAB",
            "AQEAAAAAAAAAAAAAAAAAAAoJ/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQAAPwDEMABaAAAi/AAWgAAIvwAFoAACL8AB",
            "aAAAi/AAWgAAIvwAFoAACL8ABaAAAi/AAWgAAIvwAFoAAD//2Q==",
        ),
        ORIENTED_PNG,
        // WEBP
        concat!(
            "UklGRmIAAABXRUJQVlA4WAoAAAAIAAAAbwAAQwAAVlA4TCIAAAAvb8AQAA/wCOhHQD8Cev4DD2raNmDKn/Rm0Cei/xOAzf1U",
            "RVhJRhoAAABNTQAqAAAACAABARIAAwAAAAEABgAAAAAAAA==",
        ),
    ] {
        let im = decode_url(encoded, &settings("muse_glimmer"), 0).unwrap();
        assert_eq!((im.height, im.width, im.tokens()), (112, 84, 12));
        assert_eq!(im.digest, "c072f02ad1b0d8f3661c66b54384bfd045b0cfb2c477b4c9033350596a3bcadf");
    }
}

#[test]
fn muse_vision_png_exif_after_image_data_precedes_grid_selection() {
    // The PNG specification permits eXIf after IDAT. Move the complete chunk, including its CRC.
    let mut raw = b64(ORIENTED_PNG);
    raw[33..146].rotate_left(38);
    let im = decode_bytes(&raw, &settings("muse_glimmer"), 0).unwrap();
    assert_eq!((im.height, im.width, im.tokens()), (112, 84, 12));
    assert_eq!(im.digest, "c072f02ad1b0d8f3661c66b54384bfd045b0cfb2c477b4c9033350596a3bcadf");
}

#[test]
fn still_images_only() {
    for animation in [
        "R0lGODdhAQABAIEAAP8AAAAAAAAAAAAAACwAAAAAAQABAAAIBAABBAQAIfkEAQAAAQAsAAAAAAEAAQCBAAD/AAAAAAAAAAAACAQAAQQEADs=",
        concat!(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAACGFjVEwAAAACAAAAAPONk3AAAAAaZmNUTAAAAAAA",
            "AAABAAAAAQAAAAAAAAAAAAAAAQAAa0r2gQAAAAxJREFUeJxj+M/AAAADAQEAyf6S7wAAABpmY1RMAAAAAQAAAAEAAAABAAAA",
            "AAAAAAAAAAABAADwORxVAAAAEGZkQVQAAAACeJxjYGD4DwABAwEAaL/t9AAAAABJRU5ErkJggg=="
        ),
        concat!(
            "UklGRoQAAABXRUJQVlA4WAoAAAACAAAAAAAAAAAAQU5JTQYAAAAAAAAAAABBTk1GKAAAAAAAAAAAAAAAAAAAAAAAAAJWUDhM",
            "DwAAAC8AAAAABxD9j/4HIqL/AQBBTk1GKAAAAAAAAAAAAAAAAAAAAAAAAABWUDhMDwAAAC8AAAAABxDR//4HIqL/AQA="
        ),
    ] {
        let err = decode_url(animation, &settings("muse_glimmer"), 0).unwrap_err();
        assert!(err.message.contains("still"), "{}", err.message);
    }
}

#[test]
fn prompt_limits_apply_before_loading_the_next_image() {
    let settings = settings("muse_glimmer");
    let part = image(1, 1, [11, 22, 33]);
    let url = part.get("image_url").unwrap().as_str().unwrap();
    let im = decode_url(url, &settings, 16383).unwrap();
    assert_eq!(im.tokens(), 1);
    assert!(decode_url(url, &settings, 16384).is_err());
    assert!(decode_url(url, &VisionSettings { max_image_tokens: 12, ..settings }, 12).is_err());
    let all = vec![im; 256];
    assert!(crate::vision_input::decode_url(url, &settings.to_value(), &all[..255]).is_ok());
    assert!(crate::vision_input::decode_url(url, &settings.to_value(), &all).is_err());
    let raw = crate::vision::VisionSettings { max_images: 257, max_image_tokens: 65536, ..settings };
    assert!(decode_url(url, &raw, 16384).is_err());
    assert!(crate::vision_input::decode_url(url, &raw.to_value(), &all).is_err());
}

#[test]
fn bare_patches_expand_in_place_without_row_separators() {
    let family = settings("muse_glimmer").family;
    let (ids, offsets) = expand_pads_tokens(&[2, 200092, 7, 200092, 9], &[2, 3], &family).unwrap();
    assert_eq!(ids, [2, 200080, 200092, 200092, 200081, 7, 200080, 200092, 200092, 200092, 200081, 9]);
    assert_eq!(offsets, [2, 7]);
    for (n, rows, ok) in [(4, 4096, true), (5, 4096, false), (1, 4097, false), (256, 1, true), (257, 1, false)] {
        assert_eq!(expand_pads_tokens(&vec![200092; n], &vec![rows; n], &family).is_ok(), ok);
    }
    assert!(expand_pads_tokens(&[200092], &[1, 1], &family).is_err());
}
