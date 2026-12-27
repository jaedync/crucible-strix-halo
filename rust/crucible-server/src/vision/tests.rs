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
    for family in [
        VisionFamily { unit: UNIT, ..DEEPSEEKV41_VISION },
        VisionFamily { downsample_ratio: 0, per_image_max_tokens: 0, ..DEEPSEEKV41_VISION },
    ] {
        let settings = VisionSettings { family, ..VisionSettings::default() };
        assert_eq!(VisionSettings::from_value(&settings.to_value()), Ok(settings));
    }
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
