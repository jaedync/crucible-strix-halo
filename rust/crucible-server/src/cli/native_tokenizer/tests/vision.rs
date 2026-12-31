//! Check both halves of a native vision request: prompt IDs and the RGB files that the engine reads.
use super::*;
use crate::api::{validate_request, ValidateOptions};
use crate::cli::{native::NativeStartup, startup::Startup};
use crate::dict;
use crate::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
use crate::sched::clock::FakeClock;
use crate::sched::lines::{int_of, CaptureSink};
use crate::vision::{pixel_files::PixelStore, VisionSettings};
use base64::Engine;
use flate2::{write::ZlibEncoder, Compression, Crc};
use std::io::Write;

pub(super) mod deepseekv41;
mod glm;
mod split_control;

pub(crate) fn muse_tokenizer(dir: &crate::sched::testkit::Scratch) -> NativeTokenizer {
    std::fs::write(dir.file("config.json"), r#"{"model_type":"muse_glimmer","text_config":{}}"#).unwrap();
    std::fs::write(dir.file("tokenizer.json"), synthetic_hf_tokenizer_json(&muse_glimmer::SPECIAL_IDS)).unwrap();
    std::fs::write(dir.file("tokenizer_config.json"), "{}").unwrap();
    std::fs::write(
        dir.file("chat_template.jinja"),
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../crucible-chat/tests/fixtures/muse_glimmer_chat_template.jinja")),
    ).unwrap();
    NativeTokenizer::load(&dir.0, "text").unwrap()
}

pub(crate) fn settings(family: &str) -> VisionSettings {
    let mut startup = NativeStartup::new(vec![]);
    let NativeObj::Vision(v) = startup.vision_settings(Call::new(vec![]), family).unwrap() else { panic!() };
    VisionSettings::from_value(&v).unwrap()
}

pub(crate) fn image(height: u32, width: u32, color: [u8; 3]) -> Value {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        let mut crc = Crc::new();
        crc.update(kind);
        crc.update(data);
        png.extend((data.len() as u32).to_be_bytes());
        png.extend(kind);
        png.extend(data);
        png.extend(crc.sum().to_be_bytes());
    };
    let mut header = width.to_be_bytes().to_vec();
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(b"IHDR", &header);
    let mut row = vec![0]; // no filter
    row.extend(color.repeat(width as usize));
    let mut compressed = ZlibEncoder::new(Vec::new(), Compression::fast());
    for _ in 0..height {
        compressed.write_all(&row).unwrap();
    }
    chunk(b"IDAT", &compressed.finish().unwrap());
    chunk(b"IEND", &[]);
    let encoded = base64::engine::general_purpose::STANDARD.encode(png);
    Value::Dict(dict! {"type" => "image_url", "image_url" => format!("data:image/png;base64,{encoded}")})
}

const COLORS: [[u8; 3]; 4] = [[250, 20, 20], [20, 250, 20], [20, 20, 250], [250, 250, 20]];

fn panel(i: usize, varied: bool) -> Vec<Value> {
    let width = if varied { 256 + 32 * i as u32 } else { 256 };
    vec![Value::Dict(dict! {"type" => "text", "text" => format!("Panel {i}:")}), image(256, width, COLORS[i])]
}

fn history(user: Value, results: &[Value], order: &[usize]) -> Value {
    let call_id = |i: usize| format!("call_{}", 10 - i); // call order is not lexical order
    let calls = (0..results.len()).map(|i| {
        let function = Value::Dict(dict! {"name" => "view", "arguments" => Value::Dict(dict! {"id" => i})});
        Value::Dict(dict! {"type" => "function", "id" => call_id(i), "function" => function})
    });
    let mut messages = vec![
        Value::Dict(dict! {"role" => "user", "content" => user}),
        Value::Dict(dict! {"role" => "assistant", "tool_calls" => Value::List(calls.collect())}),
    ];
    for &i in order {
        messages
            .push(Value::Dict(dict! {"role" => "tool", "tool_call_id" => call_id(i), "content" => results[i].clone()}));
    }
    Value::Dict(dict! {"messages" => Value::List(messages), "max_tokens" => 32})
}

fn qwen4(tag: &str) -> NativeTokenizer {
    let mut added = flash_added();
    added.extend([("<|vision_start|>", 248053), ("<|image_pad|>", 248056), ("<|vision_end|>", 248054)]);
    let dir =
        make_temp_ckpt(tag, r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, &synthetic_hf_tokenizer_json(&added));
    let tok = NativeTokenizer::load(&dir, "text").unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    tok
}

fn request(body: &Value, vision: &VisionSettings) -> Request {
    let mut options = ValidateOptions::new("crucible");
    options.vision = Some(vision.to_value());
    validate_request(body, "chat", &options).unwrap()
}

#[test]
fn muse_vision_keeps_tool_images_in_reply_order_in_cache_prefixes() {
    let tok = muse_tokenizer(&crate::sched::testkit::Scratch::new());
    let settings = settings("muse_glimmer");
    let panels: Vec<_> = (0..2).map(|i| Value::List(vec![image(28, 28 * (i as u32 + 1), COLORS[i])])).collect();
    for order in [[0, 1], [1, 0]] {
        let req = request(&history(Value::str("Compare"), &panels, &order), &settings);
        let (ids, offsets) = tok.encode_images(&req).unwrap();
        let prefix = int_of(Some(&tok.cache_prefix_tokens(&req, &ids).unwrap())).unwrap();
        for (j, i) in order.into_iter().enumerate() {
            assert!(req.images[j].rgb.starts_with(&COLORS[i]));
            let pos = offsets[j] as usize;
            assert_eq!(ids[pos - 1], 200080);
            assert_eq!(ids[pos + i + 1], 200081);
            assert!(prefix > (pos + i + 1) as i64);
            let raw = tok.encode_chat_ids(&req, false, Some(&ProbeChat::of(&req.messages[..3 + j]))).unwrap();
            let expanded = tok.expand_prefix_images(&req, raw).unwrap();
            assert_eq!(&expanded[..pos + i + 2], &ids[..pos + i + 2]);
        }
    }
}

fn mismatches(tok: &NativeTokenizer, body: &Value, expected: &[usize]) -> usize {
    let req = request(body, &settings("qwen"));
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
    let root = std::env::temp_dir();
    shared.pixels = Arc::new(PixelStore::new(Some(root.clone()), Some(root)));
    let job = build_job(&shared, &ids, &req, &options).unwrap();
    let images = job.payload["images"].as_list().unwrap();
    assert_eq!(images.len(), expected.len());
    let mut wrong = 0;
    for (entry, &i) in images.iter().zip(expected) {
        let start = int_of(entry.get("offset")).unwrap() as usize;
        assert_eq!(ids[start - 1], tok.vision.start);
        assert!(tok.decode(&ids[..start - 1]).unwrap().ends_with(&format!("Panel {i}:")));
        let pads = ids[start..].iter().take_while(|&&id| id == tok.vision.pad).count();
        assert_eq!(ids[start + pads], tok.vision.end);
        assert!(int_of(Some(&prefix)).unwrap() > (start + pads) as i64);
        let raw = std::fs::read(entry.get("path").unwrap().as_str().unwrap()).unwrap();
        assert_eq!(raw.len(), pads * 32 * 32 * 3);
        wrong += usize::from(!raw.as_chunks::<3>().0.iter().all(|pixel| *pixel == COLORS[i]));
    }
    shared.pixels.close();
    wrong
}

fn permutations(order: &mut [usize], pos: usize, visit: &mut impl FnMut(&[usize])) {
    if pos == order.len() {
        visit(order);
    }
    for i in pos..order.len() {
        order.swap(pos, i);
        permutations(order, pos + 1, visit);
        order.swap(pos, i);
    }
}

#[test]
fn qwen4_tool_images_follow_captions_in_all_reply_orders() {
    let tok = qwen4("tool-photos");
    let mut wrong = [0; 2];
    for varied in [false, true] {
        let replies: Vec<_> = (0..4).map(|i| Value::List(panel(i, varied))).collect();
        let mut checked = 0;
        permutations(&mut [0, 1, 2, 3], 0, &mut |order| {
            let body = history(Value::str("Compare"), &replies, order);
            wrong[usize::from(varied)] += mismatches(&tok, &body, &[0, 1, 2, 3]);
            checked += 4;
        });
        assert_eq!(checked, 96);
    }
    assert_eq!(wrong, [0, 0], "wrong RGB files per 96 captions (equal, unequal sizes)");
}

#[test]
fn flash_keeps_arrival_order_and_text_only_history_is_unchanged() {
    let messages = [Value::List(panel(0, false)), Value::List(panel(1, false))];
    let body = history(Value::str("Compare"), &messages, &[1, 0]);
    let flash = request(&body, &settings("flashnext"));
    assert!(flash.images[0].rgb.starts_with(&COLORS[1]));
    assert_eq!(flash.messages[2].get("tool_call_id").unwrap().as_str(), Some("call_9"));
    let body = history(Value::str("Compare"), &[Value::str("one"), Value::str("two")], &[1, 0]);
    let qwen = request(&body, &settings("qwen"));
    assert_eq!(qwen.messages[2].get("tool_call_id").unwrap().as_str(), Some("call_9"));
}

#[test]
fn qwen4_keeps_user_image_and_multiple_images_in_one_tool_reply() {
    let tok = qwen4("grouped-photos");
    let pair = Value::List([panel(1, true), panel(2, true)].concat());
    let replies = [pair, Value::str("no image"), Value::List(panel(3, true))];
    let body = history(Value::List(panel(0, true)), &replies, &[2, 1, 0]);
    assert_eq!(mismatches(&tok, &body, &[0, 1, 2, 3]), 0);
}
