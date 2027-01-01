//! Mirrors of server/tests/test_vision.py (ResizeTests, ExpandTests, the decode parts of RequestTests and
//! InputLimitTests), and fixtures that Pillow decoded: each format goes through the C shim (libjpeg, zlib, libwebp).
use super::*;
use base64::Engine;
use pixel_files::tests::Scratch;

mod fixtures;
mod muse_vision;
mod properties;

#[test]
fn explicit_deepseek_grid_settings_survive_serialization() {
    let settings = VisionSettings {
        family: VisionFamily { unit: UNIT, ..DEEPSEEKV41_VISION },
        ..VisionSettings::default()
    };
    assert_eq!(VisionSettings::from_value(&settings.to_value()), Ok(settings));

    let zero_ds = VisionSettings {
        family: VisionFamily { downsample_ratio: 0, per_image_max_tokens: 0, ..DEEPSEEKV41_VISION },
        ..VisionSettings::default()
    };
    assert!(VisionSettings::from_value(&zero_ds.to_value()).is_err());
}

#[test]
fn data_url_requires_a_complete_base64_flag() {
    let url = png_rgb_url().replace(";base64,", ";base64=0,");
    let err = decode_url(&url, &VisionSettings::default(), 0).unwrap_err();
    assert_eq!(err.message, "Only base64 data: URLs are supported for images.");
}

#[test]
fn data_url_scheme_and_flag_ignore_ascii_case() {
    let settings = VisionSettings::default();
    let url = png_rgb_url().replace("data:", "DATA:").replace(";base64,", ";BASE64,");
    assert_eq!(decode_url(&url, &settings, 0).unwrap(), decode_bytes(&fixtures::png_rgb(), &settings, 0).unwrap());
}

#[test]
fn qwen_scales_large_square_dimensions_before_narrowing() {
    let side = i64::from(u32::MAX);
    assert_eq!(smart_resize(side, side, 0, 1024 * 1024).unwrap(), (1024, 1024));
}

#[test]
fn deepseek_one_cell_survives_large_downsampling() {
    assert_eq!(image_tokens(28, 42, 14, true, i64::MAX), 4);
}

#[test]
fn deepseek_refuses_a_patch_larger_than_the_pixel_budget() {
    assert!(deepseekv41_resize(64, 64, 0, MAX_PIXELS, i64::MAX, 3, 1024).is_err());
}

fn b64(data: &str) -> Vec<u8> {
    base64::engine::general_purpose::STANDARD.decode(data).expect("fixture base64")
}

fn png_rgb_url() -> String {
    format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(fixtures::png_rgb()))
}

#[test]
fn smart_resize_follows_the_reference_engine_rule() {
    let r = |h, w| smart_resize(h, w, MIN_PIXELS, MAX_PIXELS).expect("valid size");
    assert_eq!(r(1080, 1920), (1088, 1920));
    assert_eq!(r(10, 10), (256, 256));
    assert_eq!(r(2160, 3840), (1440, 2560));
    // Python results of smart_resize for these sizes.
    assert_eq!(r(9, 13), (224, 320));
    assert_eq!(r(1000, 1000), (992, 992));
    assert_eq!(r(3000, 4000), (1632, 2208));
    assert_eq!(r(10, 1999), (32, 3648));
    assert_eq!(r(4000, 30), (4000, 32));
    assert_eq!(r(768, 255), (768, 256));
}

#[test]
fn smart_resize_refuses_zero_and_aspect() {
    for (h, w, text) in [(0, 4, "zero dimension"), (1, 300, "aspect ratio must be below 200:1")] {
        let error = smart_resize(h, w, MIN_PIXELS, MAX_PIXELS).expect_err("refused");
        assert_eq!(error.status, 400);
        assert!(error.message.contains(text), "{}", error.message);
    }
    let error = smart_resize(64, 64, MIN_PIXELS, UNIT * UNIT - 1).expect_err("refused");
    assert_eq!(error.status, 400);
    assert!(error.message.contains("one vision patch"), "{}", error.message);
}

#[test]
fn smart_resize_honors_low_max_pixels_without_distortion() {
    // Small image upscaled by min_pixels must still respect max_pixels.
    let (h, w) = smart_resize(9, 13, MIN_PIXELS, MIN_PIXELS).expect("valid");
    assert_eq!((h, w), (192, 288));
    assert!(h * w <= MIN_PIXELS);
    // Prime patch budget with max_pixels < min_pixels preserves 1:1 aspect ratio.
    let prime_cap = 67 * UNIT * UNIT;
    assert_eq!(smart_resize(100, 100, HY4_VISION.min_pixels, prime_cap).expect("valid"), (256, 256));
    // Thin images clamped to UNIT on the short side still respect max_pixels.
    for (ih, iw) in [(3200, 16), (16, 3200)] {
        let (h, w) = smart_resize(ih, iw, MIN_PIXELS, MIN_PIXELS).expect("valid");
        assert!(h * w <= MIN_PIXELS, "{ih}x{iw} -> {h}x{w}");
        assert_eq!(h % UNIT, 0);
        assert_eq!(w % UNIT, 0);
    }
}

#[test]
fn b64decode_matches_cpython_non_strict_mode() {
    let ok: &[(&str, &[u8])] = &[
        ("YWJj", b"abc"),
        ("YW Jj\n", b"abc"),
        ("YWI=", b"ab"),
        ("YQ==YQ==", &[97, 6, 16]),
        ("abc=d", &[105, 183, 29]),
        ("@@YWJj@@", b"abc"),
        ("ab==", &[105]),
        ("ab===", &[105]),
        ("abcd=", &[105, 183, 29]),
    ];
    for (text, bytes) in ok {
        assert_eq!(b64decode(text).as_deref(), Some(*bytes), "{text:?}");
    }
    for text in ["YWI", "ab==x", "a=bc", "ab=c", "ab=", "abcd==x", "é"] {
        assert_eq!(b64decode(text), None, "{text:?}");
    }
}

#[test]
fn expand_pads_writes_template_pads_in_order() {
    let (s, p, e) = (VISION_START, IMAGE_PAD, VISION_END);
    let (out, offsets) = expand_pads_tokens(&[1, s, p, e, 2, s, p, e], &[3, 2], &QWEN_VISION).expect("expands");
    assert_eq!(out, vec![1, s, p, p, p, e, 2, s, p, p, e]);
    assert_eq!(offsets, vec![2, 8]);
}

#[test]
fn expand_pads_keeps_a_mention_as_one_token() {
    let (s, p, e) = (VISION_START, IMAGE_PAD, VISION_END);
    let (out, offsets) = expand_pads_tokens(&[p, 5, s, p, e, p], &[4], &QWEN_VISION).expect("expands");
    assert_eq!(out, vec![p, 5, s, p, p, p, p, e, p]);
    assert_eq!(offsets, vec![3]);
}

#[test]
fn expand_pads_count_mismatch_is_400_and_no_images_is_identity() {
    let (s, p, e) = (VISION_START, IMAGE_PAD, VISION_END);
    let error = expand_pads_tokens(&[s, p, e, s, p, e], &[1], &QWEN_VISION).expect_err("mismatch");
    assert_eq!(error.status, 400);
    assert!(error.message.starts_with("The chat template wrote 2 image placeholders for 1 images."));
    assert_eq!(expand_pads_tokens(&[1, p, 2], &[], &QWEN_VISION).expect("identity"), (vec![1, p, 2], vec![]));
}

#[test]
fn every_fixture_decodes_to_the_pillow_bytes() {
    let settings = VisionSettings::default();
    let corpus = fixtures::pillow_corpus();
    assert_eq!(corpus.files.len(), 17);
    for entry in &corpus.files {
        let image =
            decode_bytes(&b64(&entry.base64), &settings, 0).unwrap_or_else(|e| panic!("{}: {}", entry.name, e.message));
        assert_eq!((image.height, image.width), (entry.height, entry.width), "{}", entry.name);
        assert_eq!(image.rgb.len() as i64, entry.height * entry.width * 3, "{}", entry.name);
        assert_eq!(image.digest, entry.digest, "{}", entry.name);
        assert_eq!(image.digest, image_digest(image.height, image.width, &image.rgb), "{}", entry.name);
    }
}

#[test]
fn hy4_settings_change_the_size_and_add_a_pad_per_row() {
    let settings =
        VisionSettings { family: HY4_VISION, max_pixels: HY4_VISION.max_pixels, ..VisionSettings::default() };
    let corpus = fixtures::pillow_corpus();
    let png_rgb = corpus.files.iter().find(|f| f.name == "png_rgb").expect("png_rgb");
    let image = decode_bytes(&b64(&png_rgb.base64), &settings, 0).expect("decodes");
    assert_eq!((image.height, image.width, image.row_end, image.tokens()), (448, 640, true, 294));
    assert_eq!(image.digest, corpus.hy4_digest);
}

#[test]
fn broken_files_give_the_fixed_decode_error() {
    let png = fixtures::png_rgb();
    let jpeg = fixtures::truncated_jpeg();
    for raw in [&png[..60], b"not an image".as_slice(), jpeg.as_slice()] {
        let error = decode_bytes(raw, &VisionSettings::default(), 0).expect_err("refused");
        assert_eq!((error.status, error.message.as_str()), (400, DECODE_ERROR));
    }
}

#[test]
fn decode_url_rejections() {
    let settings = VisionSettings::default();
    let cases = [
        ("https://example.com/a.png", "does not fetch image URLs"),
        ("data:image/png,abc", "Only base64 data: URLs"),
        ("data:image/png;base64,", "The image data is empty."),
        ("data:image/png;base64,bm90IGFuIGltYWdl", DECODE_ERROR),
        ("data:image/png;base64,YWI", "not valid base64"),
        ("", "nonempty string"),
    ];
    for (text, expected) in cases {
        let error = decode_url(text, &settings, 0).expect_err(text);
        assert_eq!(error.status, 400);
        assert!(error.message.contains(expected), "{text}: {}", error.message);
    }
}

#[test]
fn encoded_size_is_checked_before_the_base64_decode() {
    let settings = VisionSettings { max_image_bytes: 16, ..VisionSettings::default() };
    // Not base64 at all: the size check must refuse it first.
    let error = decode_url(&format!("data:image/png;base64,{}", "@".repeat(40)), &settings, 0).expect_err("refused");
    assert_eq!(error.message, "The encoded image is larger than 16 bytes.");
}

#[test]
fn pixel_limit_and_token_limit_hold_before_the_pixels_decode() {
    // 13x9 = 117 pixels: over a limit of 25 * DECODE_FACTOR = 100.
    let small = VisionSettings { max_pixels: 25, ..VisionSettings::default() };
    let error = decode_url(&png_rgb_url(), &small, 0).expect_err("too large");
    assert_eq!(error.message, "The image is 13x9. The limit before resizing is 100 pixels.");
    // The image is 224x320: 70 tokens.
    let tokens = VisionSettings { max_image_tokens: 100, ..VisionSettings::default() };
    assert_eq!(decode_url(&png_rgb_url(), &tokens, 30).expect("fits").tokens(), 70);
    let error = decode_url(&png_rgb_url(), &tokens, 31).expect_err("over");
    assert!(error.message.starts_with(
        "The images of this request need at least 101 tokens, which exceeds the context window of 100 tokens."
    ));
}

#[test]
fn image_url_of_reads_the_part_forms() {
    let parse = |text: &str| crucible_chat::pyjson::loads(text).expect("json");
    let of = |text: &str| image_url_of(parse(text).as_dict().expect("dict"));
    assert_eq!(
        of(r#"{"type": "image_url", "image_url": {"url": "u", "detail": "low"}}"#).expect("ok"),
        Some("u".into())
    );
    assert_eq!(of(r#"{"type": "image_url", "image_url": "u"}"#).expect("ok"), Some("u".into()));
    assert_eq!(of(r#"{"image_url": {"url": "u"}}"#).expect("ok"), Some("u".into()));
    assert_eq!(of(r#"{"type": null, "image": "v"}"#).expect("ok"), Some("v".into()));
    assert_eq!(of(r#"{"type": "image_url", "image_url": {"url": 5}}"#).expect("ok"), Some(String::new()));
    assert_eq!(of(r#"{"type": "text", "text": "a"}"#).expect("ok"), None);
    let error = of(r#"{"type": "image_url", "image_url": {"url": "u", "x": 1}}"#).expect_err("extra key");
    assert_eq!(error.message, "image_url supports url and detail only.");
}

#[test]
fn engine_images_lists_one_entry_per_image() {
    let image = decode_bytes(&fixtures::png_rgb(), &VisionSettings::default(), 0).expect("decodes");
    let entries = engine_images(std::slice::from_ref(&image), &[7], &["/dev/shm/x/0a".into()]).expect("same lengths");
    let text = crucible_chat::pyjson::dumps(&entries[0]);
    let expected = format!(
        r#"{{"offset": 7, "height": 224, "width": 320, "digest": "{}", "path": "/dev/shm/x/0a"}}"#,
        image.digest
    );
    assert_eq!(text, expected);
    assert!(engine_images(&[image], &[], &[]).is_err());
}

#[test]
fn settings_round_trip_through_the_asdict_value() {
    let settings = VisionSettings { family: HY4_VISION, max_images: 3, ..VisionSettings::default() };
    assert_eq!(VisionSettings::from_value(&settings.to_value()), Ok(settings));
    let parse = |text: &str| crucible_chat::pyjson::loads(text).expect("json");
    assert_eq!(VisionSettings::from_value(&parse("{}")), Ok(VisionSettings::default()));
    assert!(VisionSettings::from_value(&parse(r#"{"max_line_bytes": 1}"#)).is_err());
    assert!(VisionSettings::from_value(&parse(r#"{"max_images": "2"}"#)).is_err());
    // Regression H4 + L3: explicit downsample_ratio: 0 keeps Qwen family intact; unknown family fields and negative limits fail.
    assert_eq!(
        VisionSettings::from_value(&parse(r#"{"family": {"pad": 248056, "unit": 32, "downsample_ratio": 0}}"#)),
        Ok(VisionSettings::default())
    );
    assert_eq!(
        VisionSettings::from_value(&parse(r#"{"family": {"pad": 248056, "downsample_ratio": 0}}"#)),
        Ok(VisionSettings::default())
    );
    assert!(VisionSettings::from_value(&parse(r#"{"family": {"bogus": 1}}"#)).is_err());
    assert!(VisionSettings::from_value(&parse(r#"{"max_pixels": -1}"#)).is_err());
    // Regression H4: huge max_pixels saturates instead of overflowing in decode_bytes.
    let huge = VisionSettings { max_pixels: i64::MAX, ..VisionSettings::default() };
    assert!(decode_bytes(b"not-an-image", &huge, 0).is_err());
}

#[test]
fn tower_fault_reads_the_index() {
    let scratch = Scratch::new();
    let root = scratch.dir("tower");
    let index = r#"{"weight_map": {"model.visual.blocks.0.attn.qkv.weight": "a"}}"#;
    std::fs::write(root.join("model.safetensors.index.json"), index).expect("write the index");
    assert_eq!(tower_fault(&root), Some(TOWER_MISSING));
    // Only Flash-Next can use the Flash-Next tower file. The MoE and dense Qwen4 models have another output width.
    for (config, text) in [
        (r#"{"model_type": "qwen4_exp", "hidden_size": 2560}"#, TOWER_MISSING),
        (r#"{"model_type": "qwen4_moe", "hidden_size": 2048}"#, QWEN4_TOWER_MISSING),
        (r#"{"model_type": "qwen4", "hidden_size": 4096}"#, QWEN4_TOWER_MISSING),
    ] {
        std::fs::write(root.join("config.json"), config).expect("write the config");
        assert_eq!(tower_fault(&root), Some(text), "{config}");
    }
    assert!(TOWER_MISSING.contains("hf download turboderp/Qwen3.8-Flash-Next-exl3 vision_k6.safetensors"));
    assert!(QWEN4_TOWER_MISSING.contains("docs/QWEN4.md") && !QWEN4_TOWER_MISSING.contains("hf download"));
    std::fs::write(root.join("vision_k6.safetensors"), b"").expect("write the tower");
    assert_eq!(tower_fault(&root), None);
    std::fs::write(root.join("config.json"), r#"{"model_type": "hy_v4_flash"}"#).expect("write the config");
    assert_eq!(tower_fault(&root), Some(HY4_TOWER_MISSING));
}

#[test]
fn glm5next_tower_fault_accepts_bf16_vision_and_rejects_text_only() {
    let scratch = Scratch::new();
    let with_vis = scratch.dir("glm5-vis");
    std::fs::write(
        with_vis.join("config.json"),
        r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"},"vision_config":{"model_type":"glm5_next_vision"}}"#,
    )
    .expect("write glm5 vis config");
    // Plain BF16 vision tensors in model.safetensors.index.json must NOT trigger Qwen's TOWER_MISSING.
    std::fs::write(
        with_vis.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.visual.blocks.0.attn.qkv.weight":"model-00014.safetensors"}}"#,
    )
    .expect("write glm5 index");
    assert_eq!(tower_fault(&with_vis), None);
    assert_eq!(crate::cli::formats::tower_fault(&with_vis), None);

    let text_only = scratch.dir("glm5-text");
    std::fs::write(
        text_only.join("config.json"),
        r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#,
    )
    .expect("write glm5 text config");
    assert_eq!(tower_fault(&text_only), Some(GLM5NEXT_TOWER_MISSING));
    assert_eq!(crate::cli::formats::tower_fault(&text_only), Some(GLM5NEXT_TOWER_MISSING));
}

fn png_header_only_invalid_idat(width: u32, height: u32) -> Vec<u8> {
    fn chunk(cid: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(cid);
        out.extend_from_slice(data);
        let mut crc = 0xffff_ffffu32;
        for &b in cid.iter().chain(data) {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
            }
        }
        out.extend_from_slice(&(!crc).to_be_bytes());
        out
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    [&b"\x89PNG\r\n\x1a\n"[..], &chunk(b"IHDR", &ihdr), &chunk(b"IDAT", b"not-zlib"), &chunk(b"IEND", b"")].concat()
}

#[test]
fn concurrent_decode_permits_refuse_before_load_and_release_on_failure() {
    let memory = crate::service::ByteBudget::new(2 << 20, "image decode");
    let held = memory.reserve(2 << 20).unwrap();
    let bogus = png_header_only_invalid_idat(256, 256);
    let decode = || {
        let mut remaining = MAX_REQUEST_PNG_TEXT_BYTES;
        decode_with_budget(&bogus, &VisionSettings::default(), 0, &mut remaining, &memory).unwrap_err()
    };
    let busy = std::thread::scope(|scope| scope.spawn(decode).join().unwrap());
    assert_eq!(busy.status, 503);
    assert_eq!(busy.headers, [("Retry-After".into(), "1".into())]);
    drop(held);
    assert_eq!(decode().message, DECODE_ERROR);
    assert!(memory.reserve(2 << 20).is_ok());
}

#[test]
fn strip_source_pixels_spend_the_shared_decode_budget_before_load() {
    let settings = VisionSettings {
        family: NEMOCHONK_VISION,
        max_pixels: NEMOCHONK_VISION.max_pixels,
        ..VisionSettings::default()
    };
    let png = png_header_only_invalid_idat(16_000, 100);
    let mut remaining = 1024;
    let error = decode_bytes_with_png_budget(&png, &settings, 56, &mut remaining).unwrap_err();
    assert!(error.message.contains("source pixels"), "{}", error.message);
}

#[test]
fn cumulative_decoded_rgb_cap_rejects_before_loading() {
    // Qwen: 2560x1440 = 3,600 tokens and 11,059,200 RGB bytes (~10.55 MiB).
    // 24 images = 86,400 tokens (~253.1 MiB) fits; the 25th (~263.7 MiB) must reject before load().
    let qwen = VisionSettings::default();
    let bogus_2560 = png_header_only_invalid_idat(2560, 1440);
    // At 24 prior images (86,400 tokens), the 25th hits the cumulative RGB cap before load() sees bad IDAT.
    let err = decode_bytes(&bogus_2560, &qwen, 24 * 3600).expect_err("over 256 MiB RGB cap");
    assert_eq!(err.status, 400);
    assert!(err.message.contains("decoded RGB memory limit"), "{}", err.message);

    // Through vision_input::decode_url (the request accumulation path), 24 prior images + 25th rejects with 400.
    let prior_img = VisionImage {
        height: 1440,
        width: 2560,
        rgb: Arc::from([]),
        digest: String::new(),
        unit: QWEN_VISION.unit,
        row_end: QWEN_VISION.row_end,
        downsample_ratio: QWEN_VISION.downsample_ratio,
    };
    let prior = vec![prior_img; 24];
    let url = format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(&bogus_2560));
    let err = crate::vision_input::decode_url(&url, &qwen.to_value(), &prior).expect_err("25th image over cap");
    assert_eq!(err.status, 400);
    assert!(err.message.contains("decoded RGB memory limit"), "{}", err.message);

    // Normal multi-image request (e.g. 24 x 1920x1080 = ~143.4 MiB) stays well under the cap and decodes normally.
    let small_url = png_rgb_url();
    let ok = decode_url(&small_url, &qwen, 24 * 2040).expect("normal 24 HD photos + 1 small fits");
    assert_eq!(ok.tokens(), 70);

    // DeepSeek-V4.1: 1302x1302 = 994 tokens (~4.85 MiB actual, <= 5.02 MiB upper bound).
    // 51 prior images (~255 MiB) + 52nd (~260 MiB) must reject before load(), well below 256 images / 1.3 GiB.
    let deepseek = VisionSettings {
        family: DEEPSEEKV41_VISION,
        max_pixels: DEEPSEEKV41_VISION.max_pixels,
        ..VisionSettings::default()
    };
    let bogus_ds = png_header_only_invalid_idat(1302, 1302);
    let err = decode_bytes(&bogus_ds, &deepseek, 51 * 994).expect_err("deepseek over 256 MiB RGB cap");
    assert_eq!(err.status, 400);
    assert!(err.message.contains("decoded RGB memory limit"), "{}", err.message);
}

#[test]
fn webp_vp8x_bomb_returns_too_large_error_in_decode_bytes() {
    const VP8L_1X1: [u8; 15] =
        [0x2f, 0x00, 0x00, 0x00, 0x00, 0x07, 0x10, 0xfd, 0x8f, 0xfe, 0x07, 0x22, 0xa2, 0xff, 0x01];
    let mut anmf = vec![0u8; 16];
    anmf[15] = 0x02;
    anmf.extend_from_slice(b"VP8L");
    anmf.extend_from_slice(&(VP8L_1X1.len() as u32).to_le_bytes());
    anmf.extend_from_slice(&VP8L_1X1);
    anmf.push(0);
    let mut vp8x = [0u8; 10];
    vp8x[0] = 0x02;
    // 65,535 x 65,535 (max valid < 2^32 WebP canvas = 32 GiB in WebPAnimDecoderNew).
    vp8x[4..7].copy_from_slice(&65_534u32.to_le_bytes()[..3]);
    vp8x[7..10].copy_from_slice(&65_534u32.to_le_bytes()[..3]);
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
    let mut bomb = Vec::with_capacity(8 + body.len());
    bomb.extend_from_slice(b"RIFF");
    bomb.extend_from_slice(&(body.len() as u32).to_le_bytes());
    bomb.extend_from_slice(&body);

    let err = decode_bytes(&bomb, &VisionSettings::default(), 0).expect_err("bomb rejected");
    assert_eq!(err.status, 400);
    assert!(err.message.contains("too large"), "{}", err.message);
}
