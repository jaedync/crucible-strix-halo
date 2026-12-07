//! vision_decode: the Rust image decode of server/vision.py decode_bytes for the differential test
//! (server/tests/rust_parity/vision_diff.py).
//!
//! Usage: vision_decode [--settings JSON] [--dump DIR] [--urls JSON_FILE] FILE...
//! --urls: a JSON list of strings, each decoded with decode_url (the "file" field is its index).
//! Prints one JSON line per file: {"file", "height", "width", "digest"} or {"file", "error"}. --dump writes the RGB
//! bytes of each decoded file to DIR/<index>.rgb.
use crucible_server::error::ApiError;
use crucible_server::vision::{decode_bytes, decode_url, VisionImage, VisionSettings};
use crucible_server::{Dict, Value};
use std::io::Write;

fn main() {
    let mut args = std::env::args().skip(1);
    let mut settings = VisionSettings::default();
    let mut dump: Option<String> = None;
    let mut files = vec![];
    let mut urls: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--settings" => {
                let text = args.next().expect("--settings needs a JSON value");
                let value = crucible_chat::pyjson::loads(&text).expect("--settings: JSON");
                settings = VisionSettings::from_value(&value).expect("--settings: VisionSettings fields");
            }
            "--dump" => dump = Some(args.next().expect("--dump needs a folder")),
            "--urls" => urls = Some(args.next().expect("--urls needs a file")),
            _ => files.push(arg),
        }
    }
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut results: Vec<(String, Result<VisionImage, ApiError>)> = vec![];
    if let Some(path) = urls {
        let text = std::fs::read_to_string(path).expect("read the URL list");
        let list = crucible_chat::pyjson::loads(&text).expect("the URL list: JSON");
        for (index, url) in list.as_list().expect("a JSON list").iter().enumerate() {
            let url = url.as_str().expect("a list of strings");
            results.push((index.to_string(), decode_url(url, &settings, 0)));
        }
    }
    for file in &files {
        let raw = std::fs::read(file).expect("read the image file");
        results.push((file.clone(), decode_bytes(&raw, &settings, 0)));
    }
    for (index, (file, result)) in results.into_iter().enumerate() {
        let mut line = Dict::new();
        line.insert("file".into(), Value::Str(file));
        match result {
            Ok(image) => {
                line.insert("height".into(), Value::Int(image.height));
                line.insert("width".into(), Value::Int(image.width));
                line.insert("digest".into(), Value::Str(image.digest.clone()));
                if let Some(folder) = &dump {
                    std::fs::write(format!("{folder}/{index}.rgb"), &image.rgb).expect("write the dump");
                }
            }
            Err(error) => {
                line.insert("error".into(), Value::Str(error.message));
            }
        }
        writeln!(out, "{}", crucible_chat::pyjson::dumps(&Value::Dict(line))).expect("write stdout");
    }
}
