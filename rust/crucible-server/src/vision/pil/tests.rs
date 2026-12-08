//! Tests of the libImaging pieces that the fixture tests in vision/tests.rs do not isolate: the zlib FFI calls, the
//! bomb check and the resample and convert rules.
use super::zlib::{crc32, decompress_bounded, Bounded, Inflater};
use super::*;

#[test]
fn crc32_is_the_zlib_value() {
    assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xCBF4_3926);
    assert_eq!(crc32(0, b""), 0);
}

// zlib.compress(b"hello hello hello hello")
const HELLO: &[u8] = &[120, 156, 203, 72, 205, 201, 201, 87, 200, 64, 39, 1, 104, 3, 8, 177];

#[test]
fn inflater_and_bounded_decompress() {
    let mut stream = Inflater::new().expect("zlib stream");
    let mut out = [0u8; 64];
    let (_, used, made) = stream.inflate(HELLO, &mut out, true);
    assert_eq!((used, &out[..made]), (HELLO.len(), b"hello hello hello hello".as_slice()));
    assert!(matches!(decompress_bounded(HELLO, 100), Bounded::Data(d) if d == b"hello hello hello hello"));
    assert!(matches!(decompress_bounded(HELLO, 5), Bounded::TooLarge));
    assert!(matches!(decompress_bounded(b"\x00\x01garbage", 100), Bounded::Error));
}

#[test]
fn open_refuses_a_decompression_bomb_and_unknown_data() {
    // A PNG header of 6000x6000 pixels (36,000,000): more than twice the limit is a bomb, as in Image._decompression_bomb_check.
    let chunk = |id: &[u8], data: &[u8]| {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(id);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(crc32(0, id), data).to_be_bytes());
        out
    };
    let ihdr = [&6000u32.to_be_bytes()[..], &6000u32.to_be_bytes()[..], &[8, 2, 0, 0, 0]].concat();
    let png =
        [&b"\x89PNG\r\n\x1a\n"[..], &chunk(b"IHDR", &ihdr), &chunk(b"IDAT", HELLO), &chunk(b"IEND", b"")].concat();
    assert_eq!(open(&png, 17_999_999).err(), Some(PilError::Bomb));
    assert!(open(&png, 18_000_000).is_ok());
    assert!(matches!(open(b"not an image", 1000).err(), Some(PilError::Fail(_))));
}

#[test]
fn resize_keeps_a_flat_image_flat() {
    let mut im = Im::new(Mode::Rgb, 13, 9).expect("image");
    for pixel in im.data.chunks_mut(4) {
        pixel[..3].copy_from_slice(&[200, 30, 60]);
    }
    let out = resample::resize_bicubic(&im, 40, 27).expect("resize");
    assert_eq!((out.xsize, out.ysize), (40, 27));
    assert!(convert::rgb_bytes(&out).chunks(3).all(|p| p == [200, 30, 60]));
}

#[test]
fn transparent_pixels_go_onto_white() {
    let mut im = Im::new(Mode::Rgba, 2, 1).expect("image");
    im.data.copy_from_slice(&[10, 20, 30, 0, 10, 20, 30, 255]);
    let white = convert::composite_on_white(&im).expect("composite");
    assert_eq!(convert::rgb_bytes(&convert::convert(&white, Mode::Rgb).expect("rgb")), vec![255, 255, 255, 10, 20, 30]);
}
