//! Exercise the real template, handler, scheduler and batch-v1 wire on a CPU fixture.
use super::*;
use crate::cli::native_tokenizer::tests::vision::{image, muse_tokenizer, settings};
use crate::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crate::sched::link::ScriptLink;
use crate::sched::testkit::{wait_for, Scratch};
use crate::vision::pixel_files::PixelStore;
use sha2::{Digest, Sha256};
use std::path::Path;

const PANELS: [(u32, u32, [u8; 3]); 2] = [(56, 84, [240, 3, 20]), (28, 56, [0, 1, 224])];

fn body(path: &str, count: usize) -> Value {
    let mut parts = vec![];
    for &(h, w, rgb) in &PANELS[..count] {
        parts.push(json(r#"{"type":"text","text":"Panel: "}"#));
        let part = image(h, w, rgb);
        let url = part.get("image_url").unwrap().as_str().unwrap();
        parts.push(if path == CHAT {
            Value::Dict(dict! {"type" => "image_url", "image_url" => dict! {"url" => url}})
        } else {
            let data = url.split_once(',').unwrap().1;
            Value::Dict(dict! {"type" => "image", "source" => dict! {
                "type" => "base64", "media_type" => "image/png", "data" => data
            }})
        });
    }
    let user = Value::Dict(dict! {"role" => "user", "content" => Value::List(parts)});
    Value::Dict(dict! {"model"=>"crucible", "max_tokens"=>1i64, "messages"=>Value::List(vec![user])})
}

fn options(dir: &Scratch, enabled: bool) -> BatchOptions {
    BatchOptions {
        checkpoint: dir.file(""),
        context: 4096,
        streams: 1,
        prefill: Some(2048),
        engine_options: vec!["--vision".into(), i32::from(enabled).to_string()],
        pixels: Some(Arc::new(PixelStore::new(Some(dir.0.clone()), Some(dir.0.clone())))),
        ..BatchOptions::default()
    }
}

fn link(vision: &str) -> Arc<ScriptLink> {
    let link = ScriptLink::new();
    link.push([json(&format!(
        r#"{{"event":"ready","protocol":"batch-v1","context":4096,
        "streams":1,"prefill_rows":2048,"slot_contexts":[4096],"model":{{"arch":"muse_glimmer",
        "vocab":202048,"eos":200001,"layers":52,"hidden":6656}}{vision}}}"#
    ))]);
    link
}

#[test]
fn explicit_vision_requires_confirmation_in_ready() {
    let dir = Scratch::new();
    let _tok = muse_tokenizer(&dir);
    for flag in ["", r#", "has_vision":false"#, r#", "has_vision":1"#] {
        let engine = link(flag);
        match BatchedEngineBackend::start_with_link(options(&dir, true), move |_, _, _| Ok(engine)) {
            Err(e) => assert!(e.to_string().contains("has_vision"), "{e}"),
            Ok(server) => {
                server.close().unwrap();
                panic!("unconfirmed vision: {flag}");
            }
        }
    }
}

fn observe_open(req: &Value, opened: &mut Vec<Vec<u8>>) -> usize {
    for image in req.get("images").unwrap().as_list().unwrap() {
        let path = Path::new(image.get("path").unwrap().as_str().unwrap());
        assert!(path.is_absolute() && path.symlink_metadata().unwrap().is_file());
        opened.push(std::fs::read(path).unwrap());
    }
    req.get("ids").unwrap().as_list().unwrap().len()
}

fn answer(engine: &ScriptLink, opened: Arc<Mutex<Vec<Vec<u8>>>>, reject: bool) {
    let mut prompt = 0;
    engine.respond(move |cmd| {
        let op = cmd.get("op").unwrap().as_str().unwrap();
        let id = cmd.get("request_id").cloned().unwrap_or(Value::Null);
        let mut events = vec![];
        if op == "open" {
            prompt = observe_open(cmd.get("request").unwrap(), &mut opened.lock().unwrap());
            events.push(if reject {
                json(r#"{"event":"error","error":"invalid request","recoverable":true}"#)
            } else {
                Value::Dict(dict! {"event"=>"opened", "request_id"=>id, "slot_generation"=>1i64,
                "slot_context"=>4096i64, "cached_tokens"=>0i64})
            });
        } else if op == "prefill" {
            events.push(Value::Dict(dict! {"event"=>"token", "request_id"=>id.clone(),
            "slot_generation"=>1i64, "index"=>1i64, "id"=>34i64}));
            events.push(Value::Dict(dict! {"event"=>"done", "request_id"=>id, "slot_generation"=>1i64,
            "finish_reason"=>"length", "prompt_tokens"=>prompt, "completion_tokens"=>1i64, "cached_tokens"=>0i64}));
        }
        events.push(Value::Dict(dict! {"event"=>"batch_end", "op"=>op}));
        events
    });
}

fn check_open(req: &Value, pixels: &[Vec<u8>], count: usize) {
    let ids: Vec<_> = req
        .get("ids")
        .unwrap()
        .as_list()
        .unwrap()
        .iter()
        .map(|id| crate::sched::lines::int_of(Some(id)).unwrap())
        .collect();
    let images = req.get("images").unwrap().as_list().unwrap();
    assert_eq!((images.len(), pixels.len()), (count, count));
    let mut end = 0;
    for (i, item) in images.iter().enumerate() {
        let (h, w, rgb) = PANELS[i];
        assert_eq!(item.as_dict().unwrap().len(), 5);
        let int = |name| crate::sched::lines::int_of(item.get(name)).unwrap() as usize;
        assert_eq!((int("height"), int("width")), (h as usize, w as usize));
        let offset = int("offset");
        assert!(offset > end && ids[offset - 1] == 200080);
        let n = (h * w / (28 * 28)) as usize;
        end = offset + n;
        assert_eq!(&ids[offset..end], vec![200092; n]);
        assert_eq!(ids[end], 200081);
        assert_eq!(pixels[i], rgb.repeat((h * w) as usize));
        let digest = Sha256::new()
            .chain_update(h.to_le_bytes())
            .chain_update(w.to_le_bytes())
            .chain_update(&pixels[i])
            .finalize();
        assert_eq!(item.get("digest").unwrap().as_str().unwrap(), format!("{digest:x}"));
        let path = Path::new(item.get("path").unwrap().as_str().unwrap());
        wait_for("pixel file removal", || !path.exists());
    }
}

fn image_submission(
    dir: &Scratch,
    enabled: bool,
) -> (Arc<BatchedEngineBackend>, crate::request::Request, Vec<i64>, crate::sched::backend::SubmitOptions) {
    use crate::api::{validate_request, ValidateOptions};
    use crate::sched::backend::SubmitOptions;
    let tok = muse_tokenizer(dir);
    let engine = link(r#", "has_vision":true"#);
    let backend = BatchedEngineBackend::start_with_link(options(dir, enabled), move |_, _, _| Ok(engine)).unwrap();
    let mut opt = ValidateOptions::new("crucible");
    opt.vision = Some(settings("muse_glimmer").to_value());
    let req = validate_request(&body(CHAT, 2), "chat", &opt).unwrap();
    let (ids, offsets) = tok.encode_images(&req).unwrap();
    let submit = SubmitOptions { image_offsets: offsets.into_iter().map(Value::Int).collect(), ..SubmitOptions::new() };
    (backend, req, ids, submit)
}

#[test]
fn image_submit_requires_the_switch_even_if_the_engine_reports_a_tower() {
    let dir = Scratch::new();
    let (backend, req, ids, submit) = image_submission(&dir, false);
    let result = backend.submit_job(&ids, &req, &submit);
    assert!(matches!(result, Err(crate::sched::error::SchedError::Api(e)) if e.status == 400));
    backend.close().unwrap();
}

#[test]
fn cancellation_before_open_releases_the_staged_pixels() {
    let dir = Scratch::new();
    let (backend, req, ids, submit) = image_submission(&dir, true);
    let job = backend.with_state(|_| {
        let job = backend.submit_job(&ids, &req, &submit).unwrap();
        assert!(job.pixels.as_ref().unwrap().paths().iter().all(|p| Path::new(p).is_file()));
        job.cancel_job();
        job
    });
    let paths = job.pixels.as_ref().unwrap().paths();
    wait_for("cancelled file removal", || paths.iter().all(|p| !Path::new(p).exists()));
    backend.close().unwrap();
}

#[test]
fn both_handlers_send_ordered_rgb_and_release_files_on_completion_or_error() {
    let dir = Scratch::new();
    let tokenizer = Arc::new(muse_tokenizer(&dir));
    for path in [CHAT, "/v1/messages"] {
        for (enabled, count, reject) in [(false, 1, false), (true, 1, false), (true, 2, false), (true, 2, true)] {
            let engine = link(if enabled { r#", "has_vision":true"# } else { "" });
            let opened = Arc::new(Mutex::new(Vec::new()));
            answer(&engine, opened.clone(), reject);
            let wire = engine.clone();
            let backend =
                BatchedEngineBackend::start_with_link(options(&dir, enabled), move |_, _, _| Ok(wire)).unwrap();
            let vision = enabled.then(|| settings("muse_glimmer").to_value());
            let opt = ServiceOptions { vision, ..Default::default() };
            let trace = serve_pair(path, &body(path, count), opt, Arc::default(), backend.clone(), tokenizer.clone());
            let commands = engine.commands();
            let open = commands.iter().find_map(|cmd| cmd.get("request"));
            if enabled {
                assert_eq!(trace.status == [200], !reject, "{path} {:?} {:?}", trace.status, trace.writes);
                check_open(open.expect("open"), &opened.lock().unwrap(), count);
            } else {
                assert_eq!(trace.status, [400], "{:?}", trace.writes);
                assert!(open.is_none());
            }
            backend.close().unwrap();
        }
    }
}
