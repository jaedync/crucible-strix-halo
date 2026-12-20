use super::*;
use crate::cli::formats;
use crate::vision::{self, DEEPSEEKV41_TOWER_MISSING, DEEPSEEKV41_VISION};
use crucible_chat::deepseekv41::{
    ASSISTANT, BOS, DSML, EOS, IMAGE, IMAGE_TOKEN_ID, PAD, REMINDER, SYSTEM, THINK_END, THINK_OPEN, USER,
};

pub(in crate::cli::native_tokenizer::tests) fn dsv41_tokenizer(tag: &str) -> NativeTokenizer {
    // Use high IDs for BOS/EOS/PAD so they do not collide with synthetic_hf_tokenizer_json's ASCII IDs 0..95.
    let added = [
        (BOS, 128_000),
        (EOS, 128_001),
        (PAD, 128_002),
        (THINK_OPEN, 128_798),
        (THINK_END, 128_799),
        (SYSTEM, 128_801),
        (USER, 128_802),
        (ASSISTANT, 128_803),
        (DSML, 128_806),
        (REMINDER, 128_810),
        (IMAGE, IMAGE_TOKEN_ID),
    ];
    let cfg = r#"{
        "model_type": "deepseek_v41",
        "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 129280, "eos_token_id": 128001},
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 32,
            "hidden_size": 1024,
            "num_attention_heads": 16,
            "intermediate_size": 2816,
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
        }
    }"#;
    let dir = make_temp_ckpt(tag, cfg, &synthetic_hf_tokenizer_json(&added));
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    tok
}

#[test]
fn deepseekv41_vision_settings_round_trip_and_budget() {
    let settings = settings("deepseekv41");
    assert_eq!(settings.family, DEEPSEEKV41_VISION);
    assert!(settings.reorder_tool_results);
    assert_eq!(VisionSettings::from_value(&settings.to_value()), Ok(settings));

    // 448x448 upscales to min_pixels -> 546x546 -> 39x39 patches -> 13x13 LLM grid -> 13*(13+1)+2 = 184 tokens.
    let part = image(448, 448, COLORS[0]);
    let url = part.get("image_url").unwrap().as_str().unwrap();
    let limited = VisionSettings { max_image_tokens: 367, ..settings };
    let first = vision::decode_url(url, &limited, 0).unwrap();
    assert_eq!((first.height, first.width, first.tokens()), (546, 546, 184));
    let restored = crate::vision_input::image_of_value(&crate::vision_input::image_value(&first)).unwrap();
    assert_eq!(restored.tokens(), 184);
    assert_eq!(restored.downsample_ratio, 3);
    let err = crate::vision_input::decode_url(url, &limited.to_value(), &[restored]).unwrap_err();
    assert!(err.message.contains("at least 368 tokens"), "err={}", err.message);
}

#[test]
fn deepseekv41_resize_and_centered_gray_pad_match_upstream_digests() {
    let settings = settings("deepseekv41");
    // Exact reference dimensions, token counts, and SHA-256 prefixes from
    // deepseek-ai/DeepSeek-V4.1-Flash-1214/inference/image_processor.py + Pillow ImageOps.pad(..., color=(127, 127, 127)).
    let cases = [
        ((16, 16), (546, 546, 184), "c15184a251aab6c8"),
        ((256, 256), (546, 546, 184), "c15184a251aab6c8"),
        ((448, 448), (546, 546, 184), "c15184a251aab6c8"),
        ((544, 544), (546, 546, 184), "c15184a251aab6c8"),
        ((600, 400), (672, 448, 194), "65e1ee1593927acc"),
        ((445, 701), (448, 714, 200), "830bbbecf1b1fbfd"),
        ((1080, 1920), (966, 1708, 968), "a580a55d431cba62"),
        ((1920, 1080), (1708, 966, 986), "f6ab9249796a6b1f"),
        ((2160, 3840), (966, 1708, 968), "a580a55d431cba62"),
        ((3840, 2160), (1708, 966, 986), "f6ab9249796a6b1f"),
        ((50, 4000), (70, 4872, 236), "5bd9b52734982bc8"),
        ((4000, 50), (4872, 70, 350), "b0149969cdc51cdd"),
    ];
    for ((h, w), expected, want_digest) in cases {
        let part = image(h, w, COLORS[0]);
        let url = part.get("image_url").unwrap().as_str().unwrap();
        let im = vision::decode_url(url, &settings, 0).unwrap();
        assert_eq!((im.height, im.width, im.tokens()), expected, "case ({h},{w})");
        assert_eq!(&im.digest[..16], want_digest, "digest mismatch for ({h},{w})");
    }

    // Verify centered RGB(127, 127, 127) padding on horizontal-padded (445x701 -> 448x714, content 448x706, x_off=4).
    let horiz_part = image(445, 701, COLORS[0]);
    let horiz = vision::decode_url(horiz_part.get("image_url").unwrap().as_str().unwrap(), &settings, 0).unwrap();
    let row0 = &horiz.rgb[..horiz.width as usize * 3];
    assert_eq!(&row0[0..12], &[127u8; 12], "4px left gray border");
    assert_eq!(&row0[12..15], &COLORS[0], "content starts at x=4");
    assert_eq!(&row0[row0.len() - 12..], &[127u8; 12], "4px right gray border");

    // Verify user --vision-max-pixels cap clamps below default pixel area (input must stay under 4x decode bomb cap).
    let cap_in = image(448, 448, COLORS[0]);
    let capped = VisionSettings { max_pixels: 65536, ..settings };
    let small = vision::decode_url(cap_in.get("image_url").unwrap().as_str().unwrap(), &capped, 0).unwrap();
    assert!(small.height * small.width <= 65536);
    assert_eq!(small.height % 14, 0);
    assert_eq!(small.width % 14, 0);
}

#[test]
fn deepseekv41_single_delimiter_expand_escaping_and_tool_reorder() {
    let tok = dsv41_tokenizer("dsv41-vision-tok");
    let settings = settings("deepseekv41");
    let pad_id = i64::from(IMAGE_TOKEN_ID);

    // 1. User message containing BOTH a literal `<｜deepseek_image｜>` spoofing attempt AND a real image.
    let spoof = format!("Literal {IMAGE} before image");
    let content = Value::List(vec![
        Value::Dict(dict! {"type" => "text", "text" => spoof}),
        image(445, 701, COLORS[0]),
    ]);
    let body = Value::Dict(dict! {
        "messages" => Value::List(vec![Value::Dict(dict! {"role" => "user", "content" => content})])
    });
    let req = request(&body, &settings);
    let (ids, offsets) = tok.encode_images(&req).unwrap();
    assert_eq!(offsets.len(), 1);
    let start = offsets[0] as usize;
    let expected_tokens = req.images[0].tokens() as usize;
    assert_eq!(expected_tokens, 200);
    // Exact count of IMAGE_TOKEN_ID equals expected_tokens (literal text was escaped and emitted 0 extra IDs).
    assert_eq!(ids.iter().filter(|&&id| id == pad_id).count(), expected_tokens);
    assert!(ids[start..start + expected_tokens].iter().all(|&id| id == pad_id));
    // cache_prefix_tokens covers past the expanded image span up to right before `<｜Assistant｜>`.
    let Value::Int(prefix) = tok.cache_prefix_tokens(&req, &ids).unwrap() else {
        panic!("expected int cache_prefix_tokens");
    };
    assert!(prefix as usize >= start + expected_tokens);
    assert!((prefix as usize) < ids.len());

    // 2. Parallel tool results arriving out of call order ([0, 1] and [1, 0]) match call order for both text and images.
    for order in [[0, 1], [1, 0]] {
        let results: Vec<_> = (0..2)
            .map(|i| {
                Value::List(vec![
                    Value::Dict(dict! {"type" => "text", "text" => format!("Panel {i}:")}),
                    image(448, 448, COLORS[i]),
                ])
            })
            .collect();
        let req = request(&history(Value::str("Compare"), &results, &order), &settings);
        let (ids, offsets) = tok.encode_images(&req).unwrap();
        assert_eq!(offsets.len(), 2);
        for (i, offset) in offsets.into_iter().enumerate() {
            let s = offset as usize;
            assert!(tok.decode(&ids[..s]).unwrap().ends_with(&format!("Panel {i}:\n\n")));
            assert_eq!(ids[s..].iter().take_while(|&&id| id == pad_id).count(), 184);
            assert!(req.images[i].rgb.as_chunks::<3>().0.iter().all(|p| *p == COLORS[i]));
        }
    }
}

#[test]
fn deepseekv41_tower_fault_accepts_bf16_vision_and_rejects_text_only() {
    let with_vis = make_temp_ckpt(
        "dsv41-tf-vis",
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"},"vision_config":{"model_type":"deepseek_v41_vision"}}"#,
        "{}",
    );
    // Plain BF16 vision tensors in model.safetensors.index.json must NOT trigger Qwen's TOWER_MISSING.
    std::fs::write(
        with_vis.join("model.safetensors.index.json"),
        r#"{"weight_map":{"model.vision_tower.layers.0.attn.qkv_proj.weight":"model-00018.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(vision::tower_fault(&with_vis), None);
    assert_eq!(formats::tower_fault(&with_vis), None);
    std::fs::remove_dir_all(&with_vis).unwrap();

    let text_only = make_temp_ckpt(
        "dsv41-tf-text",
        r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
        "{}",
    );
    assert_eq!(vision::tower_fault(&text_only), Some(DEEPSEEKV41_TOWER_MISSING));
    assert_eq!(formats::tower_fault(&text_only), Some(DEEPSEEKV41_TOWER_MISSING));
    std::fs::remove_dir_all(&text_only).unwrap();
}

#[test]
fn deepseekv41_vision_settings_reads_checkpoint_vision_config() {
    let added = [(BOS, 0), (EOS, 1), (PAD, 2), (IMAGE, 250)];
    let cfg = r#"{
        "model_type": "deepseek_v41",
        "image_token_id": 250,
        "text_config": {"model_type": "deepseek_v41_text", "vocab_size": 256, "eos_token_id": 1},
        "vision_config": {
            "model_type": "deepseek_v41_vision",
            "hidden_size": 1536,
            "num_attention_heads": 16,
            "patch_size": 4,
            "downsample_ratio": 2,
            "max_image_tokens": 64,
            "min_pixels": 256
        }
    }"#;
    let dir = make_temp_ckpt("dsv41-custom-vis", cfg, &synthetic_hf_tokenizer_json(&added));
    assert!(formats::deepseekv41_config(&dir).is_ok());
    let mut startup = crate::cli::native::NativeStartup::new(vec![]);
    let call = crate::cli::startup::Call::new(vec![])
        .kw("checkpoint", crate::cli::startup::A::str(dir.to_str().unwrap()));
    let crate::cli::native::NativeObj::Vision(v) =
        crate::cli::startup::Startup::vision_settings(&mut startup, call, "deepseekv41").unwrap()
    else {
        panic!("expected Vision");
    };
    let got = VisionSettings::from_value(&v).unwrap();
    assert_eq!(got.family.unit, 4);
    assert_eq!(got.family.downsample_ratio, 2);
    assert_eq!(got.family.per_image_max_tokens, 64);
    assert_eq!(got.family.min_pixels, 256);
    assert_eq!((got.family.start, got.family.pad, got.family.end), (250, 250, 250));
    std::fs::remove_dir_all(&dir).unwrap();
}
