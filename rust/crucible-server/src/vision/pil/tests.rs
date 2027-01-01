//! Tests of the libImaging pieces that the fixture tests in vision/tests.rs do not isolate: the zlib FFI calls, the
//! bomb check and the resample and convert rules.
use super::zlib::{crc32, decompress_bounded, Bounded, Inflater};
use super::*;

mod canvas;
mod input;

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
fn empty_compressed_text_chunks_cannot_bypass_the_text_budget() {
    for payload in [&[][..], b"\0\0", &[&b"\0\0"[..], &compress(b"")].concat()] {
        let png = gray_png(&chunk(b"zTXt", payload).repeat(2), &[]);
        let mut budget = 1;
        assert!(open_with_text_budget(&png, 1, &mut budget).is_err());
    }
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
fn sec05_png_charges_keywords_profile_names_and_uncompressed_itxt_before_utf8() {
    let big_key = vec![b'k'; SAFEBLOCK - 1];
    // 1. tEXt keyword length must be charged even when value is empty.
    let text_kw = chunk(b"tEXt", &[big_key.as_slice(), b"\0"].concat());
    let png = gray_png(&text_kw.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));

    // 2. zTXt keyword length must be charged even with minimal compressed value.
    let ztxt_kw = chunk(b"zTXt", &[big_key.as_slice(), b"\0\0", &compress(b"")].concat());
    let png = gray_png(&ztxt_kw.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));

    // 3. iCCP profile name length must be charged even with minimal compressed profile.
    let iccp_name = chunk(b"iCCP", &[big_key.as_slice(), b"\0\0", &compress(b"")].concat());
    let png = gray_png(&iccp_name.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));

    // 4. iTXt keyword + lang + translated keyword lengths must be charged.
    let itxt_kw = chunk(b"iTXt", &[big_key.as_slice(), b"\0\0\0\0\0"].concat());
    let png = gray_png(&itxt_kw.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));

    let itxt_lang = chunk(b"iTXt", &[b"k\0\0\0", big_key.as_slice(), b"\0\0"].concat());
    let png = gray_png(&itxt_lang.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));

    // 5. Uncompressed iTXt with invalid UTF-8 payload must still charge v.len().
    let bad_utf8 = vec![0xffu8; SAFEBLOCK];
    let itxt_bad = chunk(b"iTXt", &[b"k\0\0\0\0\0", bad_utf8.as_slice()].concat());
    let png = gray_png(&itxt_bad.repeat(65), &[]);
    assert_eq!(open(&png, 1).err(), Some(PilError::Fail("Too much memory used in text chunks".into())));
}

#[test]
fn png_metadata_shares_one_budget_across_idat_and_preserves_pixels() {
    let text = chunk(b"zTXt", &[&b"key\0\0"[..], &compress(&vec![b'x'; SAFEBLOCK - 3])].concat());
    let more = chunk(b"iTXt", &[&b"more\0\x01\0\0\0"[..], &compress(b"y")].concat());
    let decode = |png: &[u8]| open(png, 1)?.load();
    let plain = decode(&gray_png(&[], &[])).expect("plain PNG");
    assert_eq!(plain.im.data, [73]);
    assert_eq!(decode(&gray_png(&text, &more)), Ok(plain.clone()));
    let utf8 = compress("é".repeat((SAFEBLOCK - 4) / 2).as_bytes());
    let international = chunk(b"iTXt", &[&b"note\0\x01\0\0\0"[..], &utf8].concat());
    let full = [text.repeat(32), international.repeat(32)].concat();
    assert_eq!(decode(&gray_png(&full, &[])), Ok(plain));
    assert_eq!(decode(&gray_png(&full, &more)), fail("Too much memory used in text chunks"));
}

#[test]
fn sec05_open_and_load_with_text_budget_deduct_across_phases_and_on_too_large_error() {
    // Pre-IDAT (100 bytes) + post-IDAT (100 bytes) deducts 200 bytes from shared budget.
    let pre = chunk(b"zTXt", &[&b"k\0\0"[..], &compress(&[b'a'; 99])].concat());
    let post = chunk(b"zTXt", &[&b"k\0\0"[..], &compress(&[b'b'; 99])].concat());
    let png = gray_png(&pre, &post);
    let mut budget = 250usize;
    let opened = open_with_text_budget(&png, 1, &mut budget).expect("pre fits");
    assert_eq!(budget, 150);
    let _loaded = opened.load_with_text_budget(&mut budget).expect("post fits");
    assert_eq!(budget, 50);

    // Bounded::TooLarge on a chunk > MAX_TEXT_CHUNK must still deduct cap (MAX_TEXT_CHUNK) from budget.
    let huge = chunk(b"zTXt", &[&b"\0\0"[..], &compress(&vec![b'z'; SAFEBLOCK + 16])].concat());
    let png_huge = gray_png(&huge, &[]);
    let mut big_budget = 2 * SAFEBLOCK;
    assert_eq!(
        open_with_text_budget(&png_huge, 1, &mut big_budget).err(),
        Some(PilError::Fail("Decompressed data too large for PngImagePlugin.MAX_TEXT_CHUNK".into()))
    );
    assert_eq!(big_budget, SAFEBLOCK, "TooLarge must charge cap to shared text budget");

    // Bounded::TooLarge when remaining < MAX_TEXT_CHUNK reports text-memory limit and drains budget to 0.
    let medium = chunk(b"zTXt", &[&b"\0\0"[..], &compress(&[b'm'; 1000])].concat());
    let png_med = gray_png(&medium, &[]);
    let mut small_budget = 50usize;
    assert_eq!(
        open_with_text_budget(&png_med, 1, &mut small_budget).err(),
        Some(PilError::Fail("Too much memory used in text chunks".into()))
    );
    assert_eq!(small_budget, 0, "over-budget TooLarge must charge cap and exhaust remaining budget");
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
    assert!(convert::rgb_bytes(&out).expect("rgb").chunks(3).all(|p| p == [200, 30, 60]));
}

#[test]
fn transparent_pixels_go_onto_white() {
    let mut im = Im::new(Mode::Rgba, 2, 1).expect("image");
    im.data.copy_from_slice(&[10, 20, 30, 0, 10, 20, 30, 255]);
    let white = convert::composite_on_white(&im).expect("composite");
    assert_eq!(
        convert::rgb_bytes(&convert::convert(&white, Mode::Rgb).expect("rgb")).expect("rgb_bytes"),
        vec![255, 255, 255, 10, 20, 30]
    );
}

/// The fixed-point arithmetic of ImagingAlphaComposite (libImaging/AlphaComposite.c) for one pixel over opaque white.
fn pillow_composite_on_white(pixel: [u8; 4]) -> [u8; 4] {
    const PRECISION_BITS: u32 = 7;
    let shift = |a: u32| ((a >> 8) + a) >> 8;
    let alpha = u32::from(pixel[3]);
    if alpha == 0 {
        return [255; 4];
    }
    let outa255 = alpha * 255 + 255 * (255 - alpha);
    let coef1 = alpha * 255 * 255 * (1 << PRECISION_BITS) / outa255;
    let coef2 = 255 * (1 << PRECISION_BITS) - coef1;
    let channel = |c: u8| {
        let sum = u32::from(c) * coef1 + 255 * coef2;
        (shift(sum + (0x80 << PRECISION_BITS)) >> PRECISION_BITS) as u8
    };
    [channel(pixel[0]), channel(pixel[1]), channel(pixel[2]), shift(outa255 + 0x80) as u8]
}

#[test]
fn composite_on_white_equals_pillow_for_every_channel_and_alpha() {
    let mut im = Im::new(Mode::Rgba, 256, 256).expect("image");
    for (i, pixel) in im.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (value, alpha) = ((i % 256) as u8, (i / 256) as u8);
        *pixel = [value, 255 - value, value.wrapping_mul(7), alpha];
    }
    let white = convert::composite_on_white(&im).expect("composite");
    for (out, pixel) in white.data.as_chunks::<4>().0.iter().zip(im.data.as_chunks::<4>().0) {
        assert_eq!(*out, pillow_composite_on_white(*pixel), "{pixel:?}");
    }
}

/// Bytes with no period that a vector width divides.
fn sample_bytes(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i * 167 + i / 251 * 13 + 5) as u8).collect()
}

/// The rows of 0 to 70 pixels end at each place inside a vector. The longer ones end near the end of a part.
#[test]
fn conversions_equal_the_scalar_rules_for_each_width() {
    type Rule = fn(&[u8]) -> [u8; 4];
    let rules: [(Mode, Mode, Rule); 6] = [
        (Mode::L, Mode::Rgb, |p| [p[0], p[0], p[0], 255]),
        (Mode::L, Mode::Rgba, |p| [p[0], p[0], p[0], 255]),
        (Mode::LA, Mode::Rgb, |p| [p[0], p[0], p[0], p[3]]),
        (Mode::LA, Mode::Rgba, |p| [p[0], p[0], p[0], p[3]]),
        (Mode::Rgba, Mode::Rgb, |p| [p[0], p[1], p[2], 255]),
        (Mode::Rgb, Mode::Rgba, |p| [p[0], p[1], p[2], 255]),
    ];
    for width in (0..=70).chain([4095, 4096, 4097, 9001]) {
        for (from, to, rule) in rules {
            let mut im = Im::new(from, width, 1).expect("image");
            im.data = sample_bytes(im.data.len());
            let expected: Vec<u8> = im.data.chunks_exact(from.pixelsize()).flat_map(rule).collect();
            assert_eq!(convert::convert(&im, to).expect("convert").data, expected, "{from:?} {to:?} {width}");
        }
        let mut im = Im::new(Mode::Rgba, width, 1).expect("image");
        im.data = sample_bytes(im.data.len());
        let expected: Vec<u8> = im.data.as_chunks::<4>().0.iter().flat_map(|p| pillow_composite_on_white(*p)).collect();
        assert_eq!(convert::composite_on_white(&im).expect("composite").data, expected, "{width}");
    }
}

/// The image has more than one part, and its indexes do not repeat from part to part.
#[test]
fn a_palette_image_gets_the_entry_of_each_index() {
    let mut im = Im::new(Mode::P, 9001, 1).expect("image");
    im.data = (0..9001).map(|i| (i * 29 + i / 251) as u8).collect();
    let entries = sample_bytes(1024);
    im.palette.as_mut().expect("palette").entries.copy_from_slice(&entries);
    for (to, opaque) in [(Mode::Rgb, true), (Mode::Rgba, false)] {
        let expected: Vec<u8> = im
            .data
            .iter()
            .flat_map(|&index| {
                let entry = &entries[usize::from(index) * 4..][..4];
                [entry[0], entry[1], entry[2], if opaque { 255 } else { entry[3] }]
            })
            .collect();
        assert_eq!(convert::convert(&im, to).expect("convert").data, expected, "{to:?}");
    }
}

/// Builds a 92-byte valid VP8X animated WebP declaring the requested 24-bit canvas dimensions.
fn vp8x_webp(canvas_width: u32, canvas_height: u32) -> Vec<u8> {
    let wm1 = canvas_width.checked_sub(1).expect("positive width");
    let hm1 = canvas_height.checked_sub(1).expect("positive height");
    // 1x1 lossless VP8L frame (15 bytes payload + 1 RIFF pad byte).
    const VP8L_1X1: [u8; 15] =
        [0x2f, 0x00, 0x00, 0x00, 0x00, 0x07, 0x10, 0xfd, 0x8f, 0xfe, 0x07, 0x22, 0xa2, 0xff, 0x01];
    let mut anmf = vec![0u8; 16];
    anmf[15] = 0x02; // no alpha blending
    anmf.extend_from_slice(b"VP8L");
    anmf.extend_from_slice(&(VP8L_1X1.len() as u32).to_le_bytes());
    anmf.extend_from_slice(&VP8L_1X1);
    anmf.push(0); // RIFF word-alignment pad
    let mut vp8x = [0u8; 10];
    vp8x[0] = 0x02; // animation flag
    vp8x[4..7].copy_from_slice(&wm1.to_le_bytes()[..3]);
    vp8x[7..10].copy_from_slice(&hm1.to_le_bytes()[..3]);
    let mut body = Vec::new();
    body.extend_from_slice(b"WEBP");
    body.extend_from_slice(b"VP8X");
    body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
    body.extend_from_slice(&vp8x);
    body.extend_from_slice(b"ANIM");
    body.extend_from_slice(&6u32.to_le_bytes());
    body.extend_from_slice(&[0u8; 6]);
    body.extend_from_slice(b"ANMF");
    body.extend_from_slice(&(anmf.len() as u32).to_le_bytes());
    body.extend_from_slice(&anmf);
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn webp_vp8x_bomb_is_rejected_before_canvas_allocation() {
    // Valid 1x1 animated VP8X still decodes cleanly.
    let small = vp8x_webp(1, 1);
    let loaded = open(&small, 1000).expect("1x1 animated webp").load().expect("load 1x1");
    assert_eq!((loaded.im.xsize, loaded.im.ysize), (1, 1));
    // Huge RFC-9649 VP8X canvases (w * h < 2^32, 2-32 GiB in WebPAnimDecoderNew) must hit bomb_check
    // without calling WebPAnimDecoderNew.
    for (w, h) in [(16_384, 16_384), (65_535, 65_535), (16_000_000, 268)] {
        let bomb = vp8x_webp(w, h);
        assert!(bomb.len() < 128);
        assert_eq!(open(&bomb, 1000).err(), Some(PilError::Bomb), "{w}x{h}");
        // Defense in depth: even calling WebpFile::open -> load directly refuses in shim.c before WebPAnimDecoderNew.
        let file = webp::WebpFile::open(&bomb, 1000).expect("probe bomb dims");
        assert_eq!((file.width, file.height), (w as usize, h as usize));
        assert!(matches!(file.load(), Err(PilError::Fail(_))), "C guard must reject {w}x{h}");
    }
    // Canvases with w * h >= 2^32 are rejected directly by WebPDemux without allocating.
    for (w, h) in [(65_536, 65_536), (16_000_000, 16_000_000)] {
        let invalid = vp8x_webp(w, h);
        assert!(matches!(open(&invalid, 1000).err(), Some(PilError::Fail(_))), "{w}x{h}");
    }
}

#[test]
fn fallible_allocations_reject_overflowing_image_dimensions() {
    let bogus = Im { mode: Mode::Rgb, xsize: usize::MAX, ysize: 2, data: Vec::new(), palette: None };
    assert!(matches!(convert::rgb_bytes(&bogus), Err(PilError::Fail(_))));
    assert!(matches!(convert::convert(&bogus, Mode::Rgba), Err(PilError::Fail(_))));
    assert!(matches!(convert::composite_on_white(&Im { mode: Mode::Rgba, ..bogus }), Err(PilError::Fail(_))));
}

/// Builds a spec-compliant 1x1 grayscale progressive JPEG (SOF2) with `num_scans` SOS markers (1..=253).
fn progressive_jpeg(num_scans: usize) -> Vec<u8> {
    assert!((1..=253).contains(&num_scans));
    let mut out = Vec::new();
    out.extend_from_slice(&[0xFF, 0xD8]); // SOI
    out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]); // DQT table 0
    out.extend_from_slice(&[1u8; 64]);
    out.extend_from_slice(&[0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x00]); // SOF2 1x1
    // DHT DC table 0: single 1-bit code `0` -> symbol 0x00 (zero DC diff).
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00, 1]);
    out.extend_from_slice(&[0u8; 15]);
    out.push(0x00);
    // DHT AC table 0: single 1-bit code `0` -> symbol 0x00 (EOB0).
    out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 1]);
    out.extend_from_slice(&[0u8; 15]);
    out.push(0x00);
    // Scan 1: DC initial scan (Ss=0, Se=0, Ah=0, Al=0).
    out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x7F]);
    let mut scans = 1;
    'outer: for k in 1u8..=63 {
        for (ah, al) in [(0u8, 3u8), (3, 2), (2, 1), (1, 0)] {
            if scans >= num_scans {
                break 'outer;
            }
            out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, k, k, (ah << 4) | al, 0x7F]);
            scans += 1;
        }
    }
    out.extend_from_slice(&[0xFF, 0xD9]); // EOI
    out
}

#[test]
fn progressive_jpeg_scan_bomb_is_rejected() {
    // Normal progressive JPEGs (and up to the 128-scan ceiling) still decode cleanly.
    for scans in [1, 10, 128] {
        let jpeg = progressive_jpeg(scans);
        let loaded = open(&jpeg, 1000).expect("open").load().expect("decode within scan cap");
        assert_eq!((loaded.im.xsize, loaded.im.ysize, loaded.im.data[0]), (1, 1, 128), "scans={scans}");
    }
    // Progressive JPEGs exceeding the scan ceiling must fail cleanly.
    for scans in [129, 250] {
        let jpeg = progressive_jpeg(scans);
        let opened = open(&jpeg, 1000).expect("open header");
        assert!(matches!(opened.load(), Err(PilError::Fail(_))), "scans={scans} must fail");
    }
}

/// The Adam7 passes of the PNG specification: the first column and row, then the steps between columns and rows.
const ADAM7: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

/// A PNG with the raw samples of `pixel` ("bits" bits, in the low end of the number).
fn png_of(size: (usize, usize), depth: u8, color: u8, interlaced: bool, pixel: impl Fn(usize, usize) -> u64) -> Vec<u8> {
    let channels = [1, 0, 3, 1, 2, 0, 4][usize::from(color)];
    let bits = usize::from(depth) * channels;
    let passes = if interlaced { &ADAM7[..] } else { &[(0, 0, 1, 1)] };
    let mut raw = vec![];
    for &(left, top, right, down) in passes {
        for y in (top..size.1).step_by(down).filter(|_| left < size.0) {
            raw.push(0);
            let mut row = vec![];
            for x in (left..size.0).step_by(right) {
                row.extend((0..bits).rev().map(|bit| pixel(x, y) >> bit & 1));
            }
            raw.extend(row.chunks(8).map(|byte| byte.iter().enumerate().fold(0, |out, (i, bit)| out | (*bit as u8) << (7 - i))));
        }
    }
    let ihdr = [&(size.0 as u32).to_be_bytes()[..], &(size.1 as u32).to_be_bytes(), &[depth, color, 0, 0, u8::from(interlaced)]];
    let palette: Vec<u8> = (0..3usize << depth.min(8)).map(|i| (i * 37) as u8).collect();
    let palette = if color == 3 { chunk(b"PLTE", &palette) } else { vec![] };
    [&b"\x89PNG\r\n\x1a\n"[..], &chunk(b"IHDR", &ihdr.concat()), &palette, &chunk(b"IDAT", &compress(&raw)), &chunk(b"IEND", b"")]
        .concat()
}

/// One image has the same pixels with and without the seven passes, for each color type, depth and narrow width.
#[test]
fn an_interlaced_png_equals_the_same_image_in_rows() {
    let formats =
        [(0, &[1, 2, 4, 8, 16][..]), (2, &[8, 16][..]), (3, &[1, 2, 4, 8][..]), (4, &[8, 16][..]), (6, &[8, 16][..])];
    for (color, depths) in formats {
        for &depth in depths {
            for size in (1..=17).flat_map(|w| [(w, 1), (w, 5), (w, 9)]).chain([(33, 16), (70, 8)]) {
                let pixel = |x: usize, y: usize| ((x + 131 * y + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let load = |interlaced| open(&png_of(size, depth, color, interlaced, pixel), 1 << 20).unwrap().load().unwrap();
                assert_eq!(load(true), load(false), "color type {color}, depth {depth}, size {size:?}");
            }
        }
    }
}

/// Builds a 6x5 interlaced APNG whose first fcTL frame is 3x3 at (x_offset=2, y_offset=1).
fn interlaced_offset_apng(bit_depth: u8, color_type: u8, idat_raw: &[u8]) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&6u32.to_be_bytes());
    ihdr.extend_from_slice(&5u32.to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 1]); // interlace = 1 (Adam7)
    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&2u32.to_be_bytes()); // num_frames = 2
    actl.extend_from_slice(&0u32.to_be_bytes()); // num_plays = 0
    let mut fctl = Vec::with_capacity(26);
    fctl.extend_from_slice(&0u32.to_be_bytes()); // seq = 0
    fctl.extend_from_slice(&3u32.to_be_bytes()); // width = 3
    fctl.extend_from_slice(&3u32.to_be_bytes()); // height = 3
    fctl.extend_from_slice(&2u32.to_be_bytes()); // x_offset = 2
    fctl.extend_from_slice(&1u32.to_be_bytes()); // y_offset = 1
    fctl.extend_from_slice(&[0, 1, 0, 10, 0, 0]); // delay 1/10, dispose=0, blend=0
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &chunk(b"IHDR", &ihdr),
        &chunk(b"acTL", &actl),
        &chunk(b"fcTL", &fctl),
        &chunk(b"IDAT", &compress(idat_raw)),
        &chunk(b"IEND", b""),
    ]
    .concat()
}

#[test]
fn interlaced_apng_applies_frame_offsets() {
    // 8-bit RGB (bits >= 8 branch): distinct RGB for each (x, y) in 0..3 x 0..3.
    let rgb = |x: u8, y: u8| [10 + x * 30, 20 + y * 40, 200];
    let mut raw_rgb = Vec::new();
    // Pass 0: (0,0); Pass 3: (2,0); Pass 4: (0,2),(2,2); Pass 5: (1,0) then (1,2); Pass 6: (0,1),(1,1),(2,1).
    for row in [
        vec![rgb(0, 0)],
        vec![rgb(2, 0)],
        vec![rgb(0, 2), rgb(2, 2)],
        vec![rgb(1, 0)],
        vec![rgb(1, 2)],
        vec![rgb(0, 1), rgb(1, 1), rgb(2, 1)],
    ] {
        raw_rgb.push(0); // filter None
        for px in row {
            raw_rgb.extend_from_slice(&px);
        }
    }
    let apng_rgb = interlaced_offset_apng(8, 2, &raw_rgb);
    let loaded = open(&apng_rgb, 1000).expect("open rgb apng").load().expect("load rgb apng");
    for y in 0..5usize {
        for x in 0..6usize {
            let px = &loaded.im.row(y)[x * 4..x * 4 + 3];
            let expected = if (2..5).contains(&x) && (1..4).contains(&y) {
                rgb((x - 2) as u8, (y - 1) as u8)
            } else {
                [0, 0, 0]
            };
            assert_eq!(px, expected, "rgb at ({x}, {y})");
        }
    }

    // 4-bit grayscale (bits < 8 branch): nibbles 1..=9 expand via *0x11.
    let gray = |x: u8, y: u8| 1 + y * 3 + x;
    let raw_l4 = vec![
        0,
        gray(0, 0) << 4,
        0,
        gray(2, 0) << 4,
        0,
        (gray(0, 2) << 4) | gray(2, 2),
        0,
        gray(1, 0) << 4,
        0,
        gray(1, 2) << 4,
        0,
        (gray(0, 1) << 4) | gray(1, 1),
        gray(2, 1) << 4,
    ];
    let apng_l4 = interlaced_offset_apng(4, 0, &raw_l4);
    let loaded = open(&apng_l4, 1000).expect("open l4 apng").load().expect("load l4 apng");
    for y in 0..5usize {
        for x in 0..6usize {
            let actual = loaded.im.row(y)[x];
            let expected = if (2..5).contains(&x) && (1..4).contains(&y) {
                gray((x - 2) as u8, (y - 1) as u8) * 0x11
            } else {
                0
            };
            assert_eq!(actual, expected, "l4 at ({x}, {y})");
        }
    }
}
