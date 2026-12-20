use super::*;
use proptest::prelude::*;

fn dimensions() -> impl Strategy<Value = (i64, i64)> {
    (1i64..=8192, 1i64..=8192).prop_filter("supported aspect", |&(h, w)| h.max(w) <= MAX_ASPECT * h.min(w))
}

fn grid_image(family: VisionFamily, rows: i64, cols: i64) -> VisionImage {
    VisionImage {
        height: rows * family.unit,
        width: cols * family.unit,
        rgb: Arc::from([]),
        digest: String::new(),
        unit: family.unit,
        row_end: family.row_end,
        downsample_ratio: family.downsample_ratio,
    }
}

proptest! {
    #[test]
    fn qwen_pixels_fit_the_grid_in_both_orientations((h, w) in dimensions(), cap in UNIT * UNIT..=MAX_PIXELS) {
        let (y, x) = smart_resize(h, w, MIN_PIXELS, cap).unwrap();
        prop_assert!(y > 0 && x > 0 && y * x <= cap);
        prop_assert_eq!((y % UNIT, x % UNIT), (0, 0));
        prop_assert_eq!(smart_resize(w, h, MIN_PIXELS, cap).unwrap(), (x, y));
    }

    #[test]
    fn qwen_half_patches_round_to_even(n in 1i64..=100, m in 1i64..=100) {
        let half = |v| v * UNIT + UNIT / 2;
        let even = |v| (v + v % 2) * UNIT;
        prop_assert_eq!(smart_resize(half(n), half(m), 0, i64::MAX).unwrap(), (even(n), even(m)));
    }

    #[test]
    fn aspect_limit_includes_exactly_two_hundred_to_one(short in 1i64..=200, extra in 0i64..=5) {
        let long = MAX_ASPECT * short + extra;
        prop_assert_eq!(smart_resize(long, short, MIN_PIXELS, MAX_PIXELS).is_ok(), extra == 0);
        prop_assert_eq!(nemochonk_resize(short, long, MAX_PIXELS).is_ok(), extra == 0);
    }

    #[test]
    fn nemo_respects_both_side_and_area_limits((h, w) in dimensions(), cap in 784i64..=MAX_PIXELS) {
        let (y, x) = nemochonk_resize(h, w, cap).unwrap();
        prop_assert!(y.min(x) > 0 && y.max(x) <= NEMOCHONK_MAX_IMAGE_SIZE && y * x <= cap);
        prop_assert_eq!((y % NEMOCHONK_UNIT, x % NEMOCHONK_UNIT), (0, 0));
        prop_assert_eq!(nemochonk_resize(y, x, cap).unwrap(), (y, x));
    }

    #[test]
    fn glm_content_fits_the_aligned_canvas((h, w) in dimensions(), cap in 784i64..=MAX_PIXELS) {
        let c = glm_resize(h, w, GLM5NEXT_VISION.min_pixels, cap).unwrap();
        prop_assert!((1..=c.height).contains(&c.content_h) && (1..=c.width).contains(&c.content_w));
        prop_assert_eq!((c.height % GLM_UNIT, c.width % GLM_UNIT), (0, 0));
        prop_assert!(c.height * c.width <= cap);
        prop_assert_eq!((c.offset_x, c.offset_y), (0, 0));
    }

    #[test]
    fn deepseek_centers_content_within_both_budgets(
        (h, w) in dimensions(), cap in 196i64..=DEEPSEEKV41_MAX_PIXELS, tokens in 4i64..=1024,
    ) {
        let c = deepseekv41_resize(h, w, DEEPSEEKV41_MIN_PIXELS, cap, 14, 3, tokens).unwrap();
        prop_assert_eq!((c.height % 14, c.width % 14), (0, 0));
        prop_assert!(c.height * c.width <= cap);
        let cells = |side: i64| (side + 41) / 42;
        prop_assert!(cells(c.height) * (cells(c.width) + 1) + 2 <= tokens);
        for (side, content, offset) in [(c.width, c.content_w, c.offset_x), (c.height, c.content_h, c.offset_y)] {
            prop_assert!((1..=side).contains(&content));
            prop_assert!((side - content - 2 * offset as i64).abs() <= 1);
        }
    }

    #[test]
    fn expanded_offsets_preserve_ordinary_tokens(
        counts in prop::collection::vec(1i64..=64, 1..12), single in any::<bool>(),
    ) {
        let f = if single { DEEPSEEKV41_VISION } else { QWEN_VISION };
        let mut ids = vec![7];
        let mut expected = vec![7];
        let mut starts = vec![];
        for &count in &counts {
            if !single {
                ids.extend([f.pad, f.start]);
                expected.extend([f.pad, f.start]);
            }
            ids.push(f.pad);
            starts.push(expected.len() as i64);
            expected.extend(vec![f.pad; count as usize]);
            if !single {
                ids.push(f.end);
                expected.push(f.end);
            }
        }
        prop_assert_eq!(expand_pads_tokens(&ids, &counts, &f).unwrap(), (expected, starts));
    }

    #[test]
    fn nemo_pad_rows_and_offsets_match_image_tokens(grids in prop::collection::vec((1i64..=12, 1i64..=12), 1..6)) {
        let f = NEMOCHONK_VISION;
        let images: Vec<_> = grids.iter().map(|&(h, w)| grid_image(f, h, w)).collect();
        let (ids, offsets) = expand_pads(&vec![f.pad; grids.len()], &images, &f).unwrap();
        let mut at = 0;
        prop_assert_eq!(offsets.len(), grids.len());
        for ((&(h, w), image), start) in grids.iter().zip(&images).zip(offsets) {
            prop_assert_eq!(start, at as i64);
            for row in 1..=h {
                prop_assert!(ids[at..at + w as usize].iter().all(|&id| id == 10));
                at += w as usize;
                prop_assert_eq!(ids[at], if row == h { 13 } else { 12 });
                at += 1;
            }
            prop_assert_eq!(at as i64 - start, image.tokens());
        }
        prop_assert_eq!(at, ids.len());
    }

    #[test]
    fn base64_preserves_bytes_across_line_breaks(bytes in prop::collection::vec(any::<u8>(), 0..256), n in 1usize..32) {
        let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let wrapped = encoded.as_bytes().chunks(n).map(|part| std::str::from_utf8(part).unwrap())
            .collect::<Vec<_>>().join("\r\n");
        prop_assert_eq!(b64decode(&wrapped), Some(bytes));
    }

    #[test]
    fn data_url_metadata_preserves_png_bytes(label in "[a-z]{1,12}", split in 0usize..128) {
        let settings = VisionSettings { max_pixels: UNIT * UNIT, ..VisionSettings::default() };
        let png = fixtures::png_rgb();
        let mut payload = base64::engine::general_purpose::STANDARD.encode(&png);
        payload.insert(split.min(payload.len()), ' ');
        let url = format!("data:image/png;name={label};base64,{payload}");
        let image = crate::vision_input::decode_url(&url, &settings.to_value(), &[]).unwrap();
        let wire = crate::vision_input::image_value(&image);
        let restored = crate::vision_input::image_of_value(&wire);
        prop_assert_eq!(restored.as_ref(), Some(&image));
        prop_assert_eq!(image, decode_bytes(&png, &settings, 0).unwrap());
    }
}
