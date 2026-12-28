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
    assert!(matches!(decompress_bounded(b"\x00\x01garbage", 100), Bounded::Error(0)));
}

fn chunk(id: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(id);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(crc32(0, id), data).to_be_bytes());
    out
}

fn compress(data: &[u8]) -> Vec<u8> {
    use flate2::{write::ZlibEncoder, Compression};
    use std::io::Write;
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
    encoder.write_all(data).expect("compress");
    encoder.finish().expect("zlib stream")
}

fn gray_png(before: &[u8], after: &[u8]) -> Vec<u8> {
    let ihdr = [0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0];
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &chunk(b"IHDR", &ihdr),
        before,
        &chunk(b"IDAT", &compress(&[0, 73])),
        after,
        &chunk(b"IEND", b""),
    ]
    .concat()
}

fn check_metadata_budget(id: &[u8], header: &[u8], compressed: &[u8]) {
    let metadata = chunk(id, &[header, compressed].concat());
    let png = gray_png(&metadata.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));
}

#[test]
fn png_counts_repeated_profiles() {
    check_metadata_budget(b"iCCP", b"profile\0\0", &compress(&vec![0; SAFEBLOCK]));
}

#[test]
fn png_counts_text_without_a_keyword() {
    check_metadata_budget(b"zTXt", b"\0\0", &compress(&vec![b'x'; SAFEBLOCK]));
}

#[test]
fn png_counts_invalid_utf8() {
    check_metadata_budget(b"iTXt", b"key\0\x01\0\0\0", &compress(&vec![0xff; SAFEBLOCK]));
}

#[test]
fn png_counts_bytes_in_multibyte_text() {
    check_metadata_budget(b"iTXt", b"key\0\x01\0\0\0", &compress(&"é".repeat(SAFEBLOCK / 2).into_bytes()));
}

#[test]
fn png_counts_output_before_a_zlib_error() {
    let mut stream = compress(&vec![b'x'; SAFEBLOCK]);
    *stream.last_mut().expect("checksum") ^= 1;
    check_metadata_budget(b"zTXt", b"key\0\0", &stream);
}

#[test]
fn png_metadata_shares_one_budget_across_idat_and_preserves_pixels() {
    let text = chunk(b"zTXt", &[&b"key\0\0"[..], &compress(&vec![b'x'; SAFEBLOCK])].concat());
    let more = chunk(b"iTXt", &[&b"more\0\x01\0\0\0"[..], &compress(b"y")].concat());
    let decode = |png: &[u8]| open(png, 1)?.load();
    let plain = decode(&gray_png(&[], &[])).expect("plain PNG");
    assert_eq!(plain.im.data, [73]);
    assert_eq!(decode(&gray_png(&text, &more)), Ok(plain.clone()));
    let utf8 = compress("é".repeat(SAFEBLOCK / 2).as_bytes());
    let international = chunk(b"iTXt", &[&b"note\0\x01\0\0\0"[..], &utf8].concat());
    let full = [text.repeat(32), international.repeat(32)].concat();
    assert_eq!(decode(&gray_png(&full, &[])), Ok(plain));
    assert_eq!(decode(&gray_png(&full, &more)), fail("Too much memory used in text chunks"));
}

#[test]
fn open_refuses_a_decompression_bomb_and_unknown_data() {
    // A PNG header of 6000x6000 pixels (36,000,000): more than twice the limit is a bomb, as in Image._decompression_bomb_check.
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
