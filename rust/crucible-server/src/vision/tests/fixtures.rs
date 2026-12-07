//! Programmatic vision test fixtures (no binary blobs committed in source).
//!
//! - `png_rgb()` builds a valid 13x9 RGB PNG in pure Rust (uncompressed zlib stored block) for standalone unit tests.
//! - `pillow_corpus()` invokes `server/tests/rust_parity/vision_fixtures.py --json` once to check all 17 Pillow
//!   image formats (PNG RGB/RGBA/P+tRNS/L/1/I16, JPEG/progressive/gray/CMYK, WebP lossy/lossless+alpha, GIF, BMP).
use crucible_chat::Value;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

pub struct PillowFixture {
    pub name: String,
    pub base64: String,
    pub height: i64,
    pub width: i64,
    pub digest: String,
}

pub struct PillowCorpus {
    pub files: Vec<PillowFixture>,
    pub hy4_digest: String,
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut s1, mut s2): (u32, u32) = (1, 0);
    for &b in bytes {
        s1 = (s1 + u32::from(b)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn png_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let crc = crc32(&out[4..]);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// A valid 13x9 RGB PNG written in pure Rust (zlib stored block, no external encoder).
pub fn png_rgb() -> Vec<u8> {
    let (w, h) = (13u32, 9u32);
    let mut raw = Vec::with_capacity((h * (1 + w * 3)) as usize);
    let mut state: u32 = 0x1234_5678;
    for _y in 0..h {
        raw.push(0); // filter type None
        for _x in 0..w {
            for _c in 0..3 {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                raw.push((state >> 24) as u8);
            }
        }
    }
    assert!(raw.len() <= u16::MAX as usize);
    let len = raw.len() as u16;
    let mut zlib = Vec::with_capacity(raw.len() + 11);
    zlib.extend_from_slice(&[0x78, 0x01, 0x01]);
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&raw);
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);

    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    png.extend_from_slice(&png_chunk(b"IDAT", &zlib));
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

/// Minimal truncated JPEG bytes (SOI + APP0 header, cut short before SOS) for error-path tests.
pub fn truncated_jpeg() -> Vec<u8> {
    vec![0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, b'J', b'F', b'I', b'F', 0x00, 0x01, 0x01, 0x00, 0x00, 0x01]
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap().to_path_buf()
}

pub fn pillow_corpus() -> &'static PillowCorpus {
    static CORPUS: OnceLock<PillowCorpus> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let root = repo_root();
        let python = std::env::var("PYTHON").unwrap_or_else(|_| "python3".into());
        let output = Command::new(&python)
            .args(["-m", "server.tests.rust_parity.vision_fixtures", "--json"])
            .current_dir(&root)
            .env("PYTHONPATH", &root)
            .env_remove("LD_PRELOAD")
            .env_remove("ASAN_OPTIONS")
            .env_remove("UBSAN_OPTIONS")
            .output()
            .unwrap_or_else(|e| panic!("cannot run {python} vision_fixtures: {e}"));
        assert!(
            output.status.success(),
            "vision_fixtures.py --json failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let parsed = crucible_chat::pyjson::loads(&String::from_utf8(output.stdout).expect("utf8"))
            .expect("valid json from vision_fixtures.py");
        let hy4_digest = parsed.get("hy4_digest").and_then(Value::as_str).expect("hy4_digest").to_string();
        let files = parsed
            .get("files")
            .and_then(Value::as_list)
            .expect("files")
            .iter()
            .map(|row| {
                let items = row.as_list().expect("row");
                PillowFixture {
                    name: items[0].as_str().expect("name").to_string(),
                    base64: items[1].as_str().expect("base64").to_string(),
                    height: match items[2] {
                        Value::Int(i) => i,
                        _ => panic!("height"),
                    },
                    width: match items[3] {
                        Value::Int(i) => i,
                        _ => panic!("width"),
                    },
                    digest: items[4].as_str().expect("digest").to_string(),
                }
            })
            .collect();
        PillowCorpus { files, hy4_digest }
    })
}
