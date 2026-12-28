use super::*;
use crate::vision::{self, GLM5NEXT_VISION};

pub(super) fn glm(tag: &str) -> NativeTokenizer {
    let mut added = GLM5NEXT_REQUIRED.to_vec();
    added.push((crucible_chat::glm5next::IMAGE_PLACEHOLDER, 154854));
    let dir = make_temp_ckpt(tag, r#"{"model_type":"glm5_next"}"#, &synthetic_hf_tokenizer_json(&added));
    std::fs::write(
        dir.join("chat_template.jinja"),
        concat!(
            "{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}",
            "{% for part in m.content %}{{ part.text }}{% endfor %}{% endif %}{% endfor %}",
            "{% if add_generation_prompt %}answer{% endif %}"
        ),
    )
    .unwrap();
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    tok
}

#[test]
fn glm_vision_settings_and_image_budget() {
    let settings = settings("glm5next");
    assert_eq!(settings.family, GLM5NEXT_VISION);
    let part = image(448, 448, COLORS[0]);
    let url = part.get("image_url").unwrap().as_str().unwrap();
    let limited = VisionSettings { max_image_tokens: 511, ..settings };
    let first = vision::decode_url(url, &limited, 0).unwrap();
    assert_eq!(first.tokens(), 256);
    let restored = crate::vision_input::image_of_value(&crate::vision_input::image_value(&first)).unwrap();
    let error = crate::vision_input::decode_url(url, &limited.to_value(), &[restored]).unwrap_err();
    assert!(error.message.contains("at least 512 tokens"));
}

#[test]
fn glm_respects_minimum_patch_count_and_user_pixel_cap() {
    for ((h, w), expected) in [((16, 16), (112, 112, 16)), ((448, 448), (252, 252, 81)), ((224, 448), (168, 336, 72))] {
        let input = image(h, w, COLORS[0]);
        let url = input.get("image_url").unwrap().as_str().unwrap();
        let limited = VisionSettings { family: GLM5NEXT_VISION, max_pixels: 65536, ..VisionSettings::default() };
        let im = vision::decode_url(url, &limited, 0).unwrap();
        assert_eq!((im.height, im.width, im.tokens()), expected);
        assert!(im.rgb.as_chunks::<3>().0.iter().all(|p| *p == COLORS[0]));
    }
}

#[test]
fn glm_padded_canvas_and_qwen4_unchanged() {
    let tok = glm("glm-photos");
    let settings = settings("glm5next");
    // Transformers Glm5NextImageProcessor.smart_resize (228fb4590c2b), versus Qwen's smart_resize.
    let cases = [
        ((224, 224), (224, 224, 64), (256, 256, 64)),
        ((256, 256), (280, 280, 100), (256, 256, 64)),
        ((448, 448), (448, 448, 256), (448, 448, 196)),
        ((1080, 1920), (1092, 1932, 2691), (1088, 1920, 2040)),
        ((445, 701), (448, 728, 416), (448, 704, 308)),
    ];
    let mut observed = Vec::new();
    for ((h, w), expected, qwen) in cases {
        let content = Value::List(vec![image(h, w, COLORS[0])]);
        let msg = Value::Dict(dict! {"role" => "user", "content" => content});
        let body = Value::Dict(dict! {"messages" => Value::List(vec![msg])});
        let q = request(&body, &VisionSettings::default());
        let im = &q.images[0];
        assert_eq!((im.height, im.width, im.tokens()), qwen);
        let req = request(&body, &settings);
        let im = &req.images[0];
        let (ids, offsets) = tok.encode_images(&req).unwrap();
        let start = offsets[0] as usize;
        let pads = ids[start..].iter().take_while(|&&id| id == 154854).count();
        assert_eq!((ids[start - 1], ids[start + pads]), (154830, 154831));
        assert_eq!(im.tokens(), pads as i64);
        observed.push((im.height, im.width, im.tokens()));
        if observed.last() == Some(&expected) {
            for (y, row) in im.rgb.chunks_exact(im.width as usize * 3).enumerate() {
                let pixels = if y < h as usize { w as usize * 3 } else { 0 };
                assert!(row[..pixels].as_chunks::<3>().0.iter().all(|p| *p == COLORS[0]));
                assert!(row[pixels..].iter().all(|&v| v == 0));
            }
        }
    }
    assert_eq!(observed, cases.map(|(_, glm, _)| glm));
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
            let start = offset as usize;
            assert!(tok.decode(&ids[..start - 1]).unwrap().ends_with(&format!("Panel {i}:")));
            assert_eq!(ids[start..].iter().take_while(|&&id| id == 154854).count(), 256);
            assert!(req.images[i].rgb.as_chunks::<3>().0.iter().all(|p| *p == COLORS[i]));
        }
    }
}

#[test]
fn glm_multimodal_cache_prefix_and_image_aware_job_keys() {
    use crate::sched::batch::Batch;

    let tok = glm("glm-imgcache");
    let settings = settings("glm5next");
    let red = image(224, 224, COLORS[0]);
    let blue = image(224, 224, COLORS[2]);
    let pixel_root = std::env::temp_dir().join(format!("crucible-glm-imgcache-pix-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&pixel_root);
    std::fs::create_dir_all(&pixel_root).unwrap();

    let make_job = |messages: Vec<Value>| {
        let body = Value::Dict(dict! {"messages" => Value::List(messages), "max_tokens" => 32});
        let req = request(&body, &settings);
        let (ids, offsets) = tok.encode_images(&req).unwrap();
        let prefix = tok.cache_prefix_tokens(&req, &ids).unwrap();
        let options = SubmitOptions {
            image_offsets: offsets.iter().copied().map(Value::Int).collect(),
            cache_prefix_tokens: Some(prefix.clone()),
            ..SubmitOptions::new()
        };
        let mut shared = Shared::new(
            EngineConfig { context: 8192, ..Default::default() },
            Arc::new(FakeClock::at(0.0)),
            Arc::new(CaptureSink::default()),
        );
        shared.pixels = Arc::new(PixelStore::new(Some(pixel_root.clone()), Some(pixel_root.clone())));
        let job = build_job(&shared, &ids, &req, &options).unwrap();
        shared.pixels.close();
        (ids, offsets, int_of(Some(&prefix)).unwrap(), job)
    };

    let t1_msgs = vec![Value::Dict(dict! {
        "role" => "user",
        "content" => Value::List(vec![Value::Dict(dict! {"type" => "text", "text" => "Look:"}), red.clone()])
    })];
    let t2_msgs = vec![
        t1_msgs[0].clone(),
        Value::Dict(dict! {"role" => "assistant", "content" => "Red square."}),
        Value::Dict(dict! {"role" => "user", "content" => "More?"}),
    ];
    let t1_blue_msgs = vec![Value::Dict(dict! {
        "role" => "user",
        "content" => Value::List(vec![Value::Dict(dict! {"type" => "text", "text" => "Look:"}), blue])
    })];

    let (ids1, off1, pfx1, job1) = make_job(t1_msgs);
    let (_ids2, off2, pfx2, job2) = make_job(t2_msgs);
    let (ids_blue, off_blue, pfx_blue, job_blue) = make_job(t1_blue_msgs);

    // Same-size red and blue images expand to identical raw token IDs and offsets, with cache_prefix_tokens past the image.
    assert_eq!(ids1, ids_blue);
    assert_eq!(off1, off_blue);
    assert_eq!(off1, off2);
    assert!(pfx1 > off1[0] + 64, "Turn 1 cache_prefix_tokens must cover past the 64-token image span: {pfx1}");
    assert!(pfx2 > pfx1, "Turn 2 cache_prefix_tokens must grow past Turn 1: {pfx2} <= {pfx1}");
    assert_eq!(pfx1, pfx_blue);

    // Image-aware scheduler keys match Turn 1 -> Turn 2 (same image) and isolate distinct same-size images!
    assert_eq!(Batch::job_session_key(&job1), Batch::job_session_key(&job2));
    assert_ne!(Batch::job_session_key(&job1), Batch::job_session_key(&job_blue));
    let jp1 = Batch::job_prefix_tokens(&job1);
    let jp2 = Batch::job_prefix_tokens(&job2);
    let jp_blue = Batch::job_prefix_tokens(&job_blue);
    let common = jp1.len().min(jp2.len());
    // Turn 1 ends with the generation prompt (`answer`), while Turn 2 continues after Turn 1's user message.
    // Every position up to and including the full 64-token image span must match identically!
    let img_end = (off1[0] as usize) + 64;
    assert!(common > img_end);
    assert_eq!(jp1[..=img_end], jp2[..=img_end]);
    assert_ne!(jp1[..=img_end], jp_blue[..=img_end]);
    let _ = std::fs::remove_dir_all(&pixel_root);
}
