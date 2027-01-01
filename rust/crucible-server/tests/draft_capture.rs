//! Native mirror of v0.42.13 `server/tests/test_draft_capture.py`, `test_draft_capture_leak.py`,
//! `test_draft_stats.py`, plus `NativeStartup::draft_capture()` / `close()` end-to-end wiring tests.
use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use crucible_server::cli::native::NativeStartup;
use crucible_server::cli::run;
use crucible_server::cli::startup::{Call, Flow, Startup, A};
use crucible_server::draft_capture::canary::{canary, canary_bytes, day_start_epoch, format_utc_day, git_root_of};
use crucible_server::draft_capture::stats::{parse_detail, read_doc, ROWS_MAX};
use crucible_server::draft_capture::{
    read_spool, spool_header, valid_counts, without_canary, DraftCapture, BLOCKS, RECORD_HEADER_SIZE, SPOOL_MAGIC,
};
use crucible_server::service::Capture;
use sha2::{Digest, Sha256};
use std::fs;
use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const DAY: f64 = 1_760_400_000.0; // 2025-10-14 00:00:00 UTC
const SECRET: &[i64] = &[248_045, 77, 88, 99, 123_456, 248_046];
const PINNED_CANARY_SHA256: &str = "8294a84ecb9b205fa42ee9d696d20eda7f78fda87255e89506b0cf5f3299a6aa";

static DIR_SEQ: AtomicU64 = AtomicU64::new(0);

/// Create an isolated temp directory OUTSIDE any git work tree (under `/tmp`).
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = PathBuf::from("/tmp").join(format!("crucible-dc-test-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn fixed_clock(ts: f64) -> Arc<dyn Fn() -> f64 + Send + Sync> {
    Arc::new(move || ts)
}

#[test]
fn dct3_private_spool_matches_python_and_refuses_corruption() {
    let s = Scratch::new("dct3-python");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let capture = DraftCapture::with_clock(s.0.clone(), "tokens", 4096, false, fixed_clock(DAY)).unwrap();
    use crucible_server::draft_capture::{CaptureModel, TurnMetadata};
    let model = CaptureModel { vocab_size: 262_144, model_fingerprint: [42; 16] };
    capture.bind_model(model).unwrap();
    let meta = TurnMetadata { finish_reason: 3, flags: 0x1234, session: 0xfedc_ba98_7654_3210 };
    capture.record_with_metadata(true, true, &[1, 257], &[2, 262_143], meta).unwrap();
    assert!(capture.record_turn(false, false, &[262_144], &[]).is_err());
    assert!(capture.bind_model(CaptureModel::default()).is_err());
    capture.close().unwrap();
    let data = fs::read(&path).unwrap();
    let python = std::process::Command::new("python3")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
        .args(["-B", "-c", r#"
import sys
from pathlib import Path
from tools.leak_canary import CANARY_BYTES
from tools.spec_train import dct
private = Path(sys.argv[1]).read_bytes()
try:
    dct.decode(private)
except ValueError:
    pass
else:
    raise AssertionError('public decoder accepted a private spool')
trace = dct.Trace([1, 257], [2, 262143], kind=3, public=True, model_fingerprint=bytes([42])*16,
                  vocab_size=262144, finish_reason=3, flags=0x1234, session=0xfedcba9876543210)
assert private == b'DCT3' + CANARY_BYTES + dct.encode(trace)[len(dct.MAGIC):]
"#])
        .arg(&path)
        .status().unwrap();
    assert!(python.success());
    assert_eq!(read_spool(&path).unwrap(), vec![("tool+think".into(), vec![1, 257], vec![2, 262_143])]);
    let start = 4 + canary_bytes().len();
    for offset in [4, start + 20, start + 24, start + 32, start + 40, start + 56, data.len() - 1] {
        let mut corrupt = data.clone();
        corrupt[offset] ^= 0x80;
        fs::write(&path, corrupt).unwrap();
        assert!(read_spool(&path).is_err(), "accepted corruption at {offset}");
    }
}

#[test]
fn dct3_never_appends_private_ids_to_an_unmarked_or_public_spool() {
    let s = Scratch::new("dct3-unmarked");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let capture = DraftCapture::with_clock(s.0.clone(), "tokens", 4096, false, fixed_clock(DAY)).unwrap();
    for header in [b"DCT3PUB1".as_slice(), b"DCT3", b"DCT2bad", b"other"] {
        fs::write(&path, header).unwrap();
        assert!(capture.record_turn(false, false, &[1], &[2]).is_err());
        assert_eq!(fs::read(&path).unwrap(), header);
    }
}

#[test]
fn io_hardening_spool_checks_counts_and_remaining_bytes_before_allocation() {
    let scratch = Scratch::new("record-limit");
    let path = scratch.0.join("records.bin");
    // Check the cap with a small sparse file before trying maximum counts.
    for (prompt, output) in [(1_u32 << 20, 1_u32), (u32::MAX, u32::MAX), (0, u32::MAX)] {
        let mut header = b"DCT1\0".to_vec();
        header.extend_from_slice(&prompt.to_le_bytes());
        header.extend_from_slice(&output.to_le_bytes());
        fs::write(&path, header).unwrap();
        if output == 1 {
            fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(13 + 4 * (u64::from(prompt) + 1)).unwrap();
        }
        assert!(read_spool(&path).is_err_and(|e| e.message.contains("record")));
    }
    for mut data in [SPOOL_MAGIC.to_vec(), spool_header()] {
        if data == SPOOL_MAGIC {
            data.extend_from_slice(&[0; 9]);
        }
        data.extend_from_slice(&[0, 1, 0, 0, 0, 1, 0, 0, 0, 7, 0, 0, 0]);
        fs::write(&path, data).unwrap();
        assert_eq!(read_spool(&path).unwrap_err().message, "truncated draft token spool");
    }
}

#[test]
fn io_hardening_private_directory_rejects_a_link_without_changing_its_target() {
    let s = Scratch::new("private-dir");
    let dir = s.0.join("parent/capture");
    DraftCapture::new(dir.clone(), "counts", 1024, false).unwrap().close().unwrap();
    assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o700);
    let link = s.0.join("link");
    symlink(&dir, &link).unwrap();
    for path in [link.clone(), link.join(""), link.join(".")] {
        assert!(DraftCapture::new(path.clone(), "counts", 1024, false).is_err(), "{path:?}");
    }
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o750)).unwrap();
    assert!(DraftCapture::new(dir.clone(), "counts", 1024, false).is_err());
    assert_eq!(fs::metadata(&dir).unwrap().mode() & 0o777, 0o750);
}

#[test]
fn io_hardening_live_upgrade_preserves_the_entire_dct1_body() {
    let s = Scratch::new("live-upgrade");
    let capture = DraftCapture::with_clock(s.0.clone(), "tokens", 8 << 30, false, fixed_clock(DAY)).unwrap();
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let mut legacy = SPOOL_MAGIC.to_vec();
    let record = [2, 1, 0, 0, 0, 1, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0];
    legacy.extend_from_slice(&record.repeat(8192));
    fs::write(&path, &legacy).unwrap();
    capture.record_turn(true, false, &[5], &[6]).unwrap();
    capture.close().unwrap();
    let mut expected = b"DCT2".to_vec();
    expected.extend_from_slice(canary_bytes());
    expected.extend_from_slice(&legacy[4..]);
    assert!(fs::read(&path).unwrap() == expected);
    assert_eq!(read_spool(&path).unwrap().len(), 8192);
    let new = s.0.join("draft-tokens-2025-10-14-v3.bin");
    assert_eq!(read_spool(&new).unwrap(), vec![("tool".into(), vec![5], vec![6])]);
}

fn reject_unsafe_day_files(stats: bool) {
    use std::os::unix::ffi::OsStrExt;
    let kind = if stats { "stats" } else { "counts" };
    let s = Scratch::new(kind);
    let cap = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, stats, fixed_clock(DAY)).unwrap();
    let path = s.0.join(format!("draft-{kind}-2025-10-14.json"));
    let target = s.0.join("other");
    fs::write(&target, b"{}").unwrap();
    let record = || {
        if stats {
            cap.record_draft_events(false, false, &[make_event(&[[70, 1, 2, 1]], &[], 2, 0, 0)])
        } else {
            cap.record_turn(false, false, &[1], &[2])
        }
    };
    symlink(&target, &path).unwrap();
    assert!(record().is_err());
    assert!(path.is_symlink());
    fs::remove_file(&path).unwrap();
    let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: the test owns the directory and name is a NUL-terminated path.
    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        scope.spawn(move || tx.send(record()).unwrap());
        match rx.recv_timeout(std::time::Duration::from_secs(5)) {
            Ok(result) => assert!(result.is_err()),
            Err(e) => {
                // Unblock a regressed FIFO open before joining the test thread.
                drop(fs::File::options().read(true).write(true).open(&path).unwrap());
                panic!("the {kind} reader failed to reject the FIFO: {e}");
            }
        }
    });
    fs::remove_file(&path).unwrap();
    fs::File::create(&path).unwrap().set_len(1 << 30).unwrap();
    assert!(record().is_err());
    assert_eq!(fs::metadata(&path).unwrap().len(), 1 << 30);
    cap.close().unwrap();
}

#[test]
fn io_hardening_counts_reject_links_fifos_and_oversized_files() {
    reject_unsafe_day_files(false);
}

#[test]
fn io_hardening_stats_reject_links_fifos_and_oversized_files() {
    reject_unsafe_day_files(true);
}

#[test]
fn restart_repairs_each_torn_private_header_and_record_boundary() {
    let s = Scratch::new("torn-spool");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let size = RECORD_HEADER_SIZE + 10;
    let header = spool_header().len();
    let open = || {
        DraftCapture::with_clock(s.0.clone(), "tokens", (header + 2 * size) as u64, false, fixed_clock(DAY)).unwrap()
    };
    let capture = open();
    capture.record_turn(false, false, &[1], &[2]).unwrap();
    capture.record_turn(true, false, &[3], &[4]).unwrap();
    capture.close().unwrap();
    let complete = fs::read(&path).unwrap();
    for end in (header + size + 1..complete.len()).chain(1..header + size) {
        fs::write(&path, &complete[..end]).unwrap();
        let capture = open();
        capture.record_turn(true, true, &[5], &[6]).unwrap();
        capture.close().unwrap();
        let mut expected = vec![];
        if end >= header + size {
            expected.push(("chat".into(), vec![1], vec![2]));
        }
        expected.push(("tool+think".into(), vec![5], vec![6]));
        assert_eq!(read_spool(&path).unwrap(), expected, "cut at {end}");
    }
}

#[test]
fn reopening_after_midnight_recovers_the_previous_day_without_an_append() {
    let s = Scratch::new("prior-day");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let open = |day| DraftCapture::with_clock(s.0.clone(), "tokens", 4096, false, fixed_clock(day)).unwrap();
    let cap = open(DAY);
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    cap.record_turn(true, true, &[3], &[4]).unwrap();
    cap.close().unwrap();
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(file.metadata().unwrap().len() - 1).unwrap();
    let mtime = file.metadata().unwrap().modified().unwrap();
    drop(file);
    open(DAY + 86_400.0).close().unwrap();
    assert_eq!(read_spool(&path).unwrap(), vec![("chat".into(), vec![1], vec![2])]);
    assert_eq!(fs::metadata(&path).unwrap().modified().unwrap(), mtime);
}

#[test]
fn repairing_a_full_spool_keeps_midnight_when_the_next_record_does_not_fit() {
    use std::io::Write;
    let s = Scratch::new("full-tail");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let size = (spool_header().len() + RECORD_HEADER_SIZE + 10) as u64;
    let cap = DraftCapture::with_clock(s.0.clone(), "tokens", size, false, fixed_clock(DAY + 60.0)).unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(&[0; 20]).unwrap();
    cap.record_turn(false, false, &[3], &[4]).unwrap();
    assert_eq!(cap.dropped(), 1);
    let meta = fs::metadata(&path).unwrap();
    assert_eq!(meta.len(), size);
    assert_eq!((meta.mtime(), meta.mtime_nsec()), (DAY as i64, 0));
    cap.close().unwrap();
}

#[test]
fn a_live_append_recovers_a_short_tail_without_discarding_complete_records() {
    use std::io::Write;
    let s = Scratch::new("live-tail");
    let path = s.0.join("draft-tokens-2025-10-14.bin");
    let cap = DraftCapture::with_clock(s.0.clone(), "tokens", 4096, false, fixed_clock(DAY)).unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    fs::OpenOptions::new().append(true).open(&path).unwrap().write_all(&[0; 20]).unwrap();
    cap.record_turn(true, true, &[3], &[4]).unwrap();
    cap.close().unwrap();
    assert_eq!(
        read_spool(&path).unwrap(),
        vec![("chat".into(), vec![1], vec![2]), ("tool+think".into(), vec![3], vec![4])]
    );
}

#[test]
fn empty_spool_recovers_with_one_header_within_budget() {
    let scratch = Scratch::new("empty-spool");
    let path = scratch.0.join(format!("draft-tokens-{}.bin", format_utc_day(DAY)));
    fs::write(&path, b"").unwrap();
    let budget = (spool_header().len() + RECORD_HEADER_SIZE + 10) as u64;
    let cap = DraftCapture::with_clock(scratch.0.clone(), "tokens", budget, false, fixed_clock(DAY)).unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    cap.record_turn(true, true, &[3], &[4]).unwrap();
    cap.close().unwrap();
    assert_eq!(cap.dropped(), 1);
    assert_eq!(read_spool(&path).unwrap(), vec![("chat".into(), vec![1], vec![2])]);
    assert_eq!(fs::metadata(path).unwrap().len(), budget);
}

fn doc_numbers_only(value: &Value, key: Option<&str>) -> bool {
    match value {
        Value::Dict(map) => map.iter().all(|(k, v)| doc_numbers_only(v, Some(k.as_str()))),
        Value::List(items) => items.iter().all(|v| matches!(v, Value::Int(_))),
        Value::Str(s) => matches!(key, Some("day" | "granularity")) || (key == Some("canary") && s == canary()),
        Value::Int(_) | Value::Float(_) => true,
        _ => false,
    }
}

fn stats_numbers_only(value: &Value, key: Option<&str>) -> bool {
    match value {
        Value::Dict(map) => map.iter().all(|(k, v)| stats_numbers_only(v, Some(k.as_str()))),
        Value::List(items) => items.iter().all(|v| stats_numbers_only(v, key)),
        Value::Str(s) => key == Some("day") || (key == Some("canary") && s == canary()),
        Value::Int(_) => true,
        _ => false,
    }
}

fn make_event(rows: &[[i64; 4]], misses: &[[i64; 4]], tokens: i64, cut: i64, lookup: i64) -> Value {
    let mut d = Dict::new();
    d.insert("event".into(), Value::Str("done".into()));
    d.insert("completion_tokens".into(), Value::Int(tokens));
    d.insert(
        "draft_tally".into(),
        Value::List(rows.iter().map(|r| Value::List(r.iter().copied().map(Value::Int).collect())).collect()),
    );
    d.insert(
        "draft_miss".into(),
        Value::List(misses.iter().map(|m| Value::List(m.iter().copied().map(Value::Int).collect())).collect()),
    );
    d.insert("draft_detail_cut".into(), Value::Int(cut));
    d.insert("draft_lookup_rounds".into(), Value::Int(lookup));
    d.insert("draft_pos_proposed".into(), Value::List([11, 9, 7, 5, 4, 2, 2].into_iter().map(Value::Int).collect()));
    d.insert("draft_pos_tested".into(), Value::List([11, 9, 6, 4, 2, 1, 0].into_iter().map(Value::Int).collect()));
    d.insert("draft_pos_accepted".into(), Value::List([9, 6, 4, 2, 1, 0, 0].into_iter().map(Value::Int).collect()));
    d.insert("draft_len_hist".into(), Value::List([0, 2, 2, 2, 1, 2, 0, 2].into_iter().map(Value::Int).collect()));
    Value::Dict(d)
}

fn as_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(n)) => Some(*n),
        _ => None,
    }
}

fn int_list(v: Option<&Value>) -> Vec<i64> {
    v.and_then(Value::as_list)
        .unwrap()
        .iter()
        .map(|x| as_int(Some(x)).unwrap())
        .collect()
}

fn visible_files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n != ".lock" && n != ".gitignore")
        .collect();
    names.sort();
    names
}

#[test]
fn canary_matches_pinned_sha256_and_utc_day_math() {
    let digest = Sha256::digest(canary_bytes());
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    assert_eq!(hex, PINNED_CANARY_SHA256);
    assert_eq!(format_utc_day(DAY + 60.0), "2025-10-14");
    assert_eq!(format_utc_day(DAY + 86_400.0 + 10.0), "2025-10-15");
    assert_eq!(day_start_epoch("2025-10-14").unwrap(), DAY as i64);
    assert_eq!(day_start_epoch("2025-10-15").unwrap(), (DAY as i64) + 86_400);
}

#[test]
fn r1_dct3_stats_enforce_counts_limit_even_in_token_mode() {
    use crucible_server::draft_capture::CaptureModel;
    let s = Scratch::new("stats-limit");
    let large = CaptureModel { vocab_size: (1 << 20) + 1, model_fingerprint: [3; 16] };
    for (mode, stats) in [("tokens", true), ("counts", false), ("counts", true), ("tokens", false)] {
        let cap = DraftCapture::new(s.0.clone(), mode, 4096, stats).unwrap();
        assert_eq!(cap.bind_model(large).is_ok(), mode == "tokens" && !stats);
        cap.close().unwrap();
    }
}

#[test]
fn r1_dct3_unbound_stats_do_not_pin_the_legacy_model_or_mix_vocabs() {
    use crucible_server::draft_capture::CaptureModel;
    let s = Scratch::new("early-stats");
    let cap = DraftCapture::with_clock(s.0.clone(), "counts", 0, true, fixed_clock(DAY)).unwrap();
    cap.record_draft_events(false, false, &[]).unwrap();
    cap.record_turn(false, false, &[], &[42]).unwrap();
    cap.record_draft_events(false, false, &[make_event(&[[42, 1, 1, 1]], &[], 2, 0, 0)]).unwrap();
    let model = CaptureModel { vocab_size: 262_144, model_fingerprint: [4; 16] };
    cap.bind_model(model).unwrap();
    cap.bind_model(model).unwrap();
    assert!(cap.bind_model(CaptureModel::default()).is_err());
    cap.record_turn(false, false, &[], &[262_143]).unwrap();
    cap.record_draft_events(false, false, &[make_event(&[[262_143, 1, 1, 1]], &[], 3, 0, 0)]).unwrap();
    cap.close().unwrap();
    for (suffix, id) in [("", "42"), ("-v262144", "262143")] {
        let path = |kind| s.0.join(format!("draft-{kind}-2025-10-14{suffix}.json"));
        let stats = read_doc(&fs::read_to_string(path("stats")).unwrap(), "2025-10-14").unwrap();
        assert_eq!(stats["chat"].tok.len(), 1);
        assert!(stats["chat"].tok.contains_key(id));
        let counts = pyjson::loads(&fs::read_to_string(path("counts")).unwrap()).unwrap();
        assert_eq!(as_int(counts.get("categories").unwrap().get("chat").unwrap().get("tokens")), Some(1));
    }
}

#[test]
fn dct3_counts_and_stats_follow_the_bound_model_across_restarts() {
    use crucible_server::draft_capture::CaptureModel;
    let s = Scratch::new("model-counts");
    for vocab_size in [129_281, 262_144, 129_281] {
        let cap = DraftCapture::with_clock(s.0.clone(), "counts", 0, true, fixed_clock(DAY)).unwrap();
        cap.bind_model(CaptureModel { vocab_size, model_fingerprint: [1; 16] }).unwrap();
        let last = i64::from(vocab_size) - 1;
        cap.record_turn(false, false, &[-1], &[last]).unwrap();
        assert!(cap.record_turn(false, false, &[], &[last + 1]).is_err());
        let events = [make_event(&[[last, 1, 3, 2]], &[[last, 1, last - 1, 1]], 3, 0, 0),
                      make_event(&[[last + 1, 1, 1, 0]], &[], 4, 0, 0),
                      make_event(&[], &[[last, 1, last + 1, 1]], 5, 0, 0)];
        cap.record_draft_events(false, false, &events).unwrap();
        cap.close().unwrap();
    }
    for (vocab, turns) in [(129_281_i64, 2), (262_144, 1)] {
        let doc = |kind| {
            let path = s.0.join(format!("draft-{kind}-2025-10-14-v{vocab}.json"));
            let doc = pyjson::loads(&fs::read_to_string(path).unwrap()).unwrap();
            assert_eq!(as_int(doc.get("vocab")), Some(vocab));
            assert_eq!(doc.get("canary").and_then(Value::as_str), Some(canary()));
            doc
        };
        let counts = doc("counts");
        let blocks = counts.get("categories").unwrap().get("chat").unwrap().get("counts").unwrap().as_list().unwrap();
        assert_eq!(blocks.len(), ((vocab + 127) / 128) as usize);
        assert_eq!(as_int(blocks.last()), Some(turns));
        let stats = doc("stats");
        let chat = stats.get("classes").unwrap().get("chat").unwrap();
        assert_eq!(as_int(chat.get("tokens")), Some(turns * 3));
        assert!(chat.get("tok").unwrap().get(&(vocab - 1).to_string()).is_some());
    }
}

#[test]
fn counts_are_numbers_only_by_class_and_day() {
    let s = Scratch::new("counts");
    let root = s.0.join("cap");
    let cap = DraftCapture::with_clock(root.clone(), "counts", 8 << 30, false, fixed_clock(DAY + 60.0)).unwrap();
    cap.record_turn(true, false, SECRET, &[248_058, 1, 129, 248_059]).unwrap();
    cap.record_turn(false, true, SECRET, &[5, 6]).unwrap();
    cap.close().unwrap();

    assert_eq!(visible_files(&root), vec!["draft-counts-2025-10-14.json"]);
    assert_eq!(fs::metadata(&root).unwrap().permissions().mode() & 0o777, 0o700);
    let file = root.join("draft-counts-2025-10-14.json");
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
    let text = fs::read_to_string(&file).unwrap();
    let doc = pyjson::loads(&text).unwrap();
    assert!(doc_numbers_only(&doc, None));
    let Value::Dict(ref map) = doc else { panic!("expected dict") };
    let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
    keys.sort();
    assert_eq!(keys, vec!["block", "canary", "categories", "day", "granularity", "vocab"]);

    let cats = map.get("categories").unwrap().as_dict().unwrap();
    let tool = cats.get("tool").unwrap().as_dict().unwrap();
    assert_eq!(as_int(tool.get("sequences")), Some(1));
    assert_eq!(as_int(tool.get("tokens")), Some(4));
    let counts = int_list(tool.get("counts"));
    assert_eq!(counts.len(), BLOCKS);
    assert_eq!((counts[0], counts[1], counts[1937]), (1, 1, 2));
    assert_eq!(as_int(cats.get("chat+think").unwrap().as_dict().unwrap().get("tokens")), Some(2));
    assert!(!text.contains("123456"));
}

fn exercise_failed_flush(kind: &str, rollover: bool) {
    let s = Scratch::new("write-interval");
    let now = Arc::new(Mutex::new(DAY));
    let clock = now.clone();
    let cap =
        DraftCapture::with_clock(s.0.clone(), "counts", 4096, true, Arc::new(move || *clock.lock().unwrap())).unwrap();
    let record = || {
        if kind == "counts" {
            cap.record_turn(false, false, &[], &[1])
        } else {
            cap.record_draft_events(false, false, &[make_event(&[[70, 1, 3, 2]], &[], 40, 0, 0)])
        }
    };
    record().unwrap();
    let target = s.0.join(format!("draft-{kind}-2025-10-14.json"));
    fs::rename(&target, s.0.join("saved")).unwrap();
    // A directory at the target makes the atomic rename fail even when tests run as root.
    fs::create_dir(&target).unwrap();
    let interval = crucible_server::draft_capture::WRITE_SECONDS;
    *now.lock().unwrap() += if rollover { 86_400.0 } else { interval };
    assert!(record().is_err());
    *now.lock().unwrap() += interval - 1.0;
    record().expect("no second write during the retry interval");
    fs::rename(&target, s.0.join("obstruction")).unwrap();
    *now.lock().unwrap() += 1.0;
    record().unwrap();
    assert!(target.is_file());
    cap.close().unwrap();
    let doc = pyjson::loads(&fs::read_to_string(target).unwrap()).unwrap();
    let (group, field) = if kind == "counts" { ("categories", "sequences") } else { ("classes", "turns") };
    assert_eq!(as_int(doc.get(group).unwrap().get("chat").unwrap().get(field)), Some(if rollover { 1 } else { 4 }));
}

#[test]
fn failed_counts_flush_waits_one_interval() {
    exercise_failed_flush("counts", false);
}

#[test]
fn failed_counts_rollover_waits_one_interval() {
    exercise_failed_flush("counts", true);
}

#[test]
fn failed_stats_rollover_waits_one_interval() {
    exercise_failed_flush("stats", true);
}

#[test]
fn new_day_starts_new_file_and_restart_adds_to_day() {
    let s = Scratch::new("days");
    let now = Arc::new(Mutex::new(DAY + 10.0));
    let clk = {
        let now = now.clone();
        Arc::new(move || *now.lock().unwrap()) as Arc<dyn Fn() -> f64 + Send + Sync>
    };
    for _ in 0..2 {
        let cap = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, clk.clone()).unwrap();
        cap.record_turn(false, false, &[], &[1, 2, 3]).unwrap();
        cap.close().unwrap();
    }
    *now.lock().unwrap() = DAY + 86_400.0 + 10.0;
    let cap = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, clk).unwrap();
    cap.record_turn(false, false, &[], &[1]).unwrap();
    cap.close().unwrap();

    let d14 = pyjson::loads(&fs::read_to_string(s.0.join("draft-counts-2025-10-14.json")).unwrap()).unwrap();
    let d15 = pyjson::loads(&fs::read_to_string(s.0.join("draft-counts-2025-10-15.json")).unwrap()).unwrap();
    assert_eq!(
        as_int(d14.as_dict().unwrap().get("categories").unwrap().as_dict().unwrap().get("chat").unwrap().as_dict().unwrap().get("tokens")),
        Some(6)
    );
    assert_eq!(
        as_int(d15.as_dict().unwrap().get("categories").unwrap().as_dict().unwrap().get("chat").unwrap().as_dict().unwrap().get("tokens")),
        Some(1)
    );
}

#[test]
fn bad_ids_modes_and_paths_are_refused() {
    let s = Scratch::new("bad");
    let cap = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap();
    assert!(cap.record_turn(false, false, &[], &[248_320]).is_err());
    assert!(cap.record_turn(false, false, &[], &[-1]).is_err());
    // Counts mode ignores invalid prompt IDs because it never reads prompts.
    assert!(cap.record_turn(false, false, &[-999, 999_999], &[3]).is_ok());
    cap.close().unwrap();

    assert!(DraftCapture::new(PathBuf::from("relative"), "counts", 8 << 30, false).is_err());
    for bad_mode in ["text", "token", "Tokens", "tokens ", ""] {
        assert!(DraftCapture::new(s.0.clone(), bad_mode, 8 << 30, false).is_err());
    }
}

#[test]
fn bad_day_file_moves_aside_with_canary_and_day_starts_empty() {
    let bad_inputs = [
        "{not json".to_string(),
        r#"{"day":"2025-10-14","granularity":"block","categories":{"chat":{"sequences":1,"tokens":1,"counts":[1,2]}}}"#.to_string(),
        format!(
            r#"{{"day":"2025-10-14","granularity":"block","vocab":248320,"block":128,"categories":{{"text":{{"sequences":1,"tokens":1,"counts":[{}]}}}}"#,
            vec!["0"; BLOCKS].join(",")
        ),
    ];
    for (idx, bad) in bad_inputs.iter().enumerate() {
        let s = Scratch::new(&format!("badday-{idx}"));
        fs::write(s.0.join("draft-counts-2025-10-14.json"), bad).unwrap();
        let cap = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap();
        cap.record_turn(false, false, &[], &[1]).unwrap();
        cap.close().unwrap();

        let doc = pyjson::loads(&fs::read_to_string(s.0.join("draft-counts-2025-10-14.json")).unwrap()).unwrap();
        assert_eq!(
            as_int(doc.as_dict().unwrap().get("categories").unwrap().as_dict().unwrap().get("chat").unwrap().as_dict().unwrap().get("tokens")),
            Some(1)
        );
        let aside = fs::read_to_string(s.0.join("draft-counts-2025-10-14.json.bad")).unwrap();
        assert!(aside.contains(canary()));
    }
}

#[test]
fn without_canary_drops_only_canary_key() {
    let s = Scratch::new("nocan");
    let cap = DraftCapture::with_clock(s.0.join("cap"), "counts", 8 << 30, false, fixed_clock(DAY + 60.0)).unwrap();
    cap.record_turn(false, false, &[], &[1]).unwrap();
    cap.close().unwrap();

    let doc = pyjson::loads(&fs::read_to_string(s.0.join("cap/draft-counts-2025-10-14.json")).unwrap()).unwrap();
    assert!(doc.as_dict().unwrap().contains_key("canary"));
    assert!(!valid_counts(&doc, "2025-10-14"));
    let body = without_canary(&doc);
    assert!(doc.as_dict().unwrap().contains_key("canary"));
    assert!(!body.as_dict().unwrap().contains_key("canary"));
    assert!(valid_counts(&body, "2025-10-14"));

    let mut extra = doc.as_dict().unwrap().clone();
    extra.insert("extra".into(), Value::Int(1));
    assert!(!valid_counts(&without_canary(&Value::Dict(extra)), "2025-10-14"));
    assert_eq!(pyjson::dumps(&without_canary(&Value::List(vec![Value::Int(1)]))), "[1]");
    assert!(matches!(without_canary(&Value::Null), Value::Null));
}

#[test]
fn one_writer_per_directory_and_unsafe_dirs_refused() {
    let s = Scratch::new("lock");
    let first = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap();
    let err = DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, fixed_clock(DAY))
        .err()
        .expect("second writer must fail");
    assert_eq!(err.kind, "RuntimeError");
    first.close().unwrap();
    DraftCapture::with_clock(s.0.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap().close().unwrap();

    let open_dir = s.0.join("open");
    fs::create_dir(&open_dir).unwrap();
    fs::set_permissions(&open_dir, fs::Permissions::from_mode(0o750)).unwrap();
    assert!(DraftCapture::new(open_dir, "counts", 8 << 30, false).is_err());

    let priv_dir = s.0.join("private");
    fs::create_dir(&priv_dir).unwrap();
    fs::set_permissions(&priv_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let link = s.0.join("link");
    symlink(&priv_dir, &link).unwrap();
    assert!(DraftCapture::new(link, "counts", 8 << 30, false).is_err());

    let bad_uid = unsafe { libc::geteuid() }.wrapping_add(1);
    assert!(DraftCapture::with_clock_and_uid(priv_dir, "counts", 8 << 30, false, fixed_clock(DAY), bad_uid).is_err());
}

#[test]
fn file_times_are_day_start_for_counts_and_spool() {
    let s = Scratch::new("times");
    let cdir = s.0.join("c");
    let cap = DraftCapture::with_clock(cdir.clone(), "counts", 8 << 30, false, fixed_clock(DAY + 3.0 * 3600.0 + 17.0))
        .unwrap();
    cap.record_turn(false, false, &[], &[1]).unwrap();
    cap.close().unwrap();
    let meta = fs::metadata(cdir.join("draft-counts-2025-10-14.json")).unwrap();
    assert_eq!((meta.mtime(), meta.atime()), (DAY as i64, DAY as i64));

    let tdir = s.0.join("t");
    let cap = DraftCapture::with_clock(tdir.clone(), "tokens", 8 << 30, false, fixed_clock(DAY + 7000.0)).unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    cap.close().unwrap();
    let smeta = fs::metadata(tdir.join("draft-tokens-2025-10-14.bin")).unwrap();
    assert_eq!(smeta.mtime(), DAY as i64);
}

#[test]
fn tokens_spool_cap_counts_all_files_and_upgrades_old_dct1() {
    let s = Scratch::new("spool");
    let root = s.0.join("spool");
    let cap = DraftCapture::with_clock(root.clone(), "tokens", 200, false, fixed_clock(DAY + 5.0)).unwrap();
    cap.record_turn(true, true, SECRET, &[1, 2]).unwrap();
    cap.record_turn(false, false, &vec![3; 60], &[4]).unwrap(); // over 200-byte cap: dropped
    assert_eq!(cap.dropped(), 1);
    cap.close().unwrap();

    let sp = root.join("draft-tokens-2025-10-14.bin");
    assert_eq!(fs::metadata(&sp).unwrap().permissions().mode() & 0o777, 0o600);
    let data = fs::read(&sp).unwrap();
    assert_eq!(data.len(), spool_header().len() + RECORD_HEADER_SIZE + 5 * 8);
    assert_eq!(read_spool(&sp).unwrap(), vec![("tool+think".to_string(), SECRET.to_vec(), vec![1, 2])]);

    // Multi-file cap check
    let s2 = Scratch::new("spool-cap");
    fs::write(s2.0.join("draft-tokens-2025-10-13.bin"), vec![b'x'; 500]).unwrap();
    let cap2 = DraftCapture::with_clock(s2.0.clone(), "tokens", 600, false, fixed_clock(DAY)).unwrap();
    cap2.record_turn(false, false, &vec![1; 40], &[2]).unwrap();
    assert_eq!(cap2.dropped(), 1);
    cap2.close().unwrap();

    // Old DCT1 spool upgrades to DCT2 + canary while preserving records
    let s3 = Scratch::new("dct1");
    let old_sp = s3.0.join("draft-tokens-2025-10-14.bin");
    let mut raw = Vec::new();
    raw.extend_from_slice(SPOOL_MAGIC);
    raw.push(0);
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&1u32.to_le_bytes());
    raw.extend_from_slice(&7u32.to_le_bytes());
    raw.extend_from_slice(&8u32.to_le_bytes());
    fs::write(&old_sp, &raw).unwrap();
    fs::set_permissions(&old_sp, fs::Permissions::from_mode(0o600)).unwrap();
    assert_eq!(read_spool(&old_sp).unwrap(), vec![("chat".to_string(), vec![7], vec![8])]);

    let cap3 = DraftCapture::with_clock(s3.0.clone(), "tokens", 8 << 30, false, fixed_clock(DAY + 5.0)).unwrap();
    cap3.record_turn(false, false, &[9], &[10]).unwrap();
    cap3.close().unwrap();
    let upgraded = fs::read(&old_sp).unwrap();
    assert!(upgraded.windows(canary_bytes().len()).any(|w| w == canary_bytes()));
    assert_eq!(read_spool(&old_sp).unwrap(), vec![("chat".into(), vec![7], vec![8])]);
    let new = s3.0.join("draft-tokens-2025-10-14-v3.bin");
    assert_eq!(read_spool(&new).unwrap(), vec![("chat".into(), vec![9], vec![10])]);

    // Wrong canary in DCT2 is refused
    let bad_sp = s3.0.join("wrong.bin");
    let mut bad_raw = b"DCT2".to_vec();
    bad_raw.extend(vec![b'x'; canary_bytes().len()]);
    bad_raw.extend_from_slice(&raw[4..]);
    fs::write(&bad_sp, &bad_raw).unwrap();
    assert!(read_spool(&bad_sp).is_err());
}

#[test]
fn canary_present_in_every_file_and_git_worktree_refused() {
    let s = Scratch::new("leak");
    let cap_dir = s.0.join("cap");
    let cap = DraftCapture::with_clock(cap_dir.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    cap.record_turn(false, false, &[1], &[2, 3]).unwrap();
    cap.record_draft_events(false, false, &[make_event(&[[70, 1, 3, 2]], &[], 40, 0, 0)]).unwrap();
    cap.close().unwrap();

    let files: Vec<PathBuf> = fs::read_dir(&cap_dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .collect();
    assert!(files.len() >= 3); // .lock, .gitignore, draft-counts-*, draft-stats-*
    for p in files {
        let bytes = fs::read(&p).unwrap();
        assert!(bytes.windows(canary_bytes().len()).any(|w| w == canary_bytes()), "missing canary in {}", p.display());
    }

    // Refuse inside a git repo (.git directory)
    let repo = s.0.join("repo");
    fs::create_dir_all(repo.join(".git")).unwrap();
    for sub in ["cap", "a/b/cap", "."] {
        let err = DraftCapture::new(repo.join(sub), "counts", 8 << 30, false).err().expect("git tree must fail");
        assert!(err.message.to_lowercase().contains("git"));
    }
    assert_eq!(
        fs::read_dir(&repo).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect::<Vec<_>>(),
        vec![".git"]
    );

    // Refuse inside a linked git worktree (.git file)
    let wt = s.0.join("wt");
    fs::create_dir(&wt).unwrap();
    fs::write(wt.join(".git"), "gitdir: /elsewhere\n").unwrap();
    assert!(DraftCapture::new(wt.join("deep/cap"), "tokens", 8 << 30, false).is_err());
    assert!(!wt.join("deep").exists());

    // Refuse symlinked parent into a git tree
    let link = s.0.join("link");
    symlink(&repo, &link).unwrap();
    assert!(DraftCapture::new(link.join("cap"), "counts", 8 << 30, false).is_err());
}

#[test]
fn dspark_tally_stays_separate_from_tested_counts_and_survives_restart() {
    use crucible_server::draft_capture::CaptureModel;
    let s = Scratch::new("dspark-stats");
    let event = |id: i64| pyjson::loads(&format!(r#"{{"draft_accepted_tally":[[1,1,2],[{id},2,1]],
        "draft_accepted_hist":[1,1,1,0,0,0,0,0],"draft_detail_cut":0,"completion_tokens":7,
        "spec_steps":3,"draft_accepted":3,"draft_proposed":9}}"#)).unwrap();
    for _ in 0..2 {
        let cap = DraftCapture::with_clock(s.0.clone(), "counts", 0, true, fixed_clock(DAY)).unwrap();
        cap.bind_model(CaptureModel { vocab_size: 129_280, model_fingerprint: [2; 16] }).unwrap();
        cap.set_stats_limits_for_test(1, 1);
        cap.record_draft_events(false, true, &[event(129_279), event(129_280)]).unwrap();
        cap.close().unwrap();
    }
    let path = s.0.join("draft-stats-2025-10-14-v129280.json");
    let text = fs::read_to_string(&path).unwrap();
    let classes = read_doc(&text, "2025-10-14").unwrap();
    let row = &classes["chat+think"];
    assert_eq!((row.turns, row.rounds, row.tokens, row.detail_cut), (2, 6, 14, 2));
    assert!(row.tok.is_empty() && row.miss.is_empty());
    let doc = pyjson::loads(&text).unwrap();
    assert!(stats_numbers_only(&doc, None));
    let totals = doc.get("classes").unwrap().get("chat+think").unwrap().get("acceptance_only").unwrap();
    assert_eq!(as_int(totals.get("proposed")), Some(18));
    assert_eq!(as_int(totals.get("accepted")), Some(6));
    assert_eq!(int_list(totals.get("accepted_hist")), [2, 2, 2, 0, 0, 0, 0, 0]);
    assert_eq!(int_list(totals.get("tok").unwrap().get("1")), [4, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn draft_stats_parse_accumulate_bounds_and_migration() {
    assert!(parse_detail(&make_event(&[[70, 1, 3, 2]], &[[70, 2, 99, 1]], 40, 0, 0)).is_some());
    assert!(parse_detail(&make_event(&[[248_320, 1, 1, 1]], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[[1, 0, 1, 1]], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[[1, 8, 1, 1]], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[[1, 1, 1, 2]], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[[1, 1, -1, 0]], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[], &[[1, 1, 248_320, 1]], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&[], &[[1, 1, 2, 0]], 40, 0, 0)).is_none());
    assert!(parse_detail(&make_event(&vec![[1, 1, 1, 1]; ROWS_MAX + 1], &[], 40, 0, 0)).is_none());
    assert!(parse_detail(&Value::Null).is_none());

    let s = Scratch::new("stats");
    let root = s.0.join("cap");
    let cap = DraftCapture::with_clock(root.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    assert!(cap.has_stats());
    cap.record_draft_events(true, false, &[make_event(&[[70, 1, 3, 2], [71, 2, 1, 0]], &[[71, 2, 99, 1]], 40, 0, 0)])
        .unwrap();
    cap.record_draft_events(true, false, &[make_event(&[[70, 1, 1, 1]], &[[70, 3, 5, 2]], 40, 1, 3)]).unwrap();
    cap.record_draft_events(false, true, &[make_event(&[], &[], 40, 0, 0)]).unwrap();
    cap.close().unwrap();

    let sf = root.join("draft-stats-2025-10-14.json");
    assert_eq!(fs::metadata(&sf).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(fs::metadata(&sf).unwrap().mtime(), DAY as i64);
    let text = fs::read_to_string(&sf).unwrap();
    let doc = pyjson::loads(&text).unwrap();
    assert!(stats_numbers_only(&doc, None));
    assert!(read_doc(&text, "2025-10-14").is_some());

    let tool = doc.as_dict().unwrap().get("classes").unwrap().as_dict().unwrap().get("tool").unwrap().as_dict().unwrap();
    assert_eq!(as_int(tool.get("turns")), Some(2));
    assert_eq!(as_int(tool.get("rounds")), Some(22));
    assert_eq!(as_int(tool.get("tokens")), Some(80));
    assert_eq!(as_int(tool.get("lookup_rounds")), Some(3));
    assert_eq!(as_int(tool.get("detail_cut")), Some(1));
    assert_eq!(
        int_list(tool.get("tok").unwrap().as_dict().unwrap().get("70")),
        vec![4, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0]
    );

    // Table bounds and overflow counting
    let s2 = Scratch::new("stats-cap");
    let cap2 = DraftCapture::with_clock(s2.0.join("cap"), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    cap2.set_stats_limits_for_test(2, 2);
    cap2.record_draft_events(
        true,
        false,
        &[make_event(
            &[[1, 1, 1, 1], [2, 1, 1, 1], [3, 1, 1, 1]],
            &[[1, 1, 9, 1], [2, 2, 9, 1], [3, 3, 9, 4], [1, 1, 9, 2]],
            40,
            0,
            0,
        )],
    )
    .unwrap();
    cap2.close().unwrap();
    let doc2 = pyjson::loads(&fs::read_to_string(s2.0.join("cap/draft-stats-2025-10-14.json")).unwrap()).unwrap();
    let t2 = doc2.as_dict().unwrap().get("classes").unwrap().as_dict().unwrap().get("tool").unwrap().as_dict().unwrap();
    assert_eq!(t2.get("tok").unwrap().as_dict().unwrap().len(), 2);
    assert_eq!(as_int(t2.get("detail_cut")), Some(1));
    assert_eq!(t2.get("miss").unwrap().as_list().unwrap().len(), 2);
    assert_eq!(int_list(t2.get("overflow")), vec![0, 0, 4, 0, 0, 0, 0]);
    assert_eq!(as_int(t2.get("miss").unwrap().as_list().unwrap()[0].as_list().unwrap().get(2)), Some(3));

    // Non-UTF-8 existing stats file moves to .bad and turn is counted
    let s3 = Scratch::new("stats-nonutf8");
    let cap3 = DraftCapture::with_clock(s3.0.join("cap"), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    fs::write(s3.0.join("cap/draft-stats-2025-10-14.json"), [0xffu8]).unwrap();
    cap3.record_draft_events(false, false, &[make_event(&[[70, 1, 3, 2]], &[], 40, 0, 0)]).unwrap();
    cap3.close().unwrap();
    assert_eq!(fs::read(s3.0.join("cap/draft-stats-2025-10-14.json.bad")).unwrap(), vec![0xffu8]);
    let doc3 = pyjson::loads(&fs::read_to_string(s3.0.join("cap/draft-stats-2025-10-14.json")).unwrap()).unwrap();
    assert_eq!(
        as_int(
            doc3.as_dict().unwrap().get("classes").unwrap().as_dict().unwrap().get("chat").unwrap().as_dict().unwrap()
                .get("tok").unwrap().as_dict().unwrap().get("70").unwrap().as_list().unwrap().first()
        ),
        Some(3)
    );
}

#[test]
fn native_startup_wires_draft_capture_and_stops_on_held_lock_or_git_tree() {
    let s = Scratch::new("native");
    let cap_dir = s.0.join("cap");

    // 1. Direct NativeStartup::draft_capture() + capture_mode() + close() releases flock
    let mut ns = NativeStartup::new(vec!["crucible".into()]);
    let call = Call::new(vec![A::Path(cap_dir.to_string_lossy().into_owned())])
        .kw("mode", A::str("counts"))
        .kw("max_bytes", A::int(8i64 << 30))
        .kw("draft_stats", A::bool(true));
    let obj = ns.draft_capture(call).expect("native draft_capture must succeed");
    assert_eq!(ns.capture_mode(&obj).unwrap(), "counts");

    // While held, cli::run::main with --draft-capture exits 2 cleanly before loading tokenizer.
    let ckpt = s.0.join("ckpt");
    fs::create_dir(&ckpt).unwrap();
    let mut ns2 = NativeStartup::new(vec![
        "crucible".into(),
        ckpt.to_string_lossy().into_owned(),
        "--streams".into(),
        "2".into(),
        "--draft-capture".into(),
        cap_dir.to_string_lossy().into_owned(),
        "--draft-stats".into(),
    ]);
    assert_eq!(run::main(&mut ns2), Flow::Return(2));

    // Closing obj via NativeStartup::close releases the lock so a new DraftCapture succeeds.
    ns.close(&obj).unwrap();
    DraftCapture::new(cap_dir, "counts", 8 << 30, true).unwrap().close().unwrap();

    // 2. Directory inside a git work tree stops cli::run::main with exit 2 and leaves repo clean.
    let repo = s.0.join("repo");
    fs::create_dir_all(repo.join(".git")).unwrap();
    let target = repo.join("cap");
    let mut ns3 = NativeStartup::new(vec![
        "crucible".into(),
        ckpt.to_string_lossy().into_owned(),
        "--streams".into(),
        "2".into(),
        "--draft-capture".into(),
        target.to_string_lossy().into_owned(),
    ]);
    assert_eq!(run::main(&mut ns3), Flow::Return(2));
    assert!(!target.exists());
}

#[test]
fn failed_write_releases_lock_and_leaves_no_temp_file() {
    let s = Scratch::new("failwrite");
    let cap_dir = s.0.join("cap");
    let cap = DraftCapture::with_clock(cap_dir.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    cap.record_turn(false, false, &[], &[1, 2]).unwrap();
    cap.record_draft_events(false, false, &[make_event(&[[70, 1, 1, 1]], &[], 40, 0, 0)]).unwrap();
    // Make directory read-only so flush fails on temp file creation; close() must still release .lock.
    fs::set_permissions(&cap_dir, fs::Permissions::from_mode(0o500)).unwrap();
    assert!(cap.flush_stats().is_err());
    assert!(cap.close().is_err());
    fs::set_permissions(&cap_dir, fs::Permissions::from_mode(0o700)).unwrap();
    let leftovers: Vec<_> = fs::read_dir(&cap_dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty());
    // Lock must be free again for a new writer.
    DraftCapture::with_clock(cap_dir, "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap().close().unwrap();
}

#[test]
fn capture_trait_records_counts_and_stats_end_to_end() {
    let s = Scratch::new("trait");
    let cap_dir = s.0.join("cap");
    let cap = Arc::new(DraftCapture::with_clock(cap_dir.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap());
    let cap_dyn: Arc<dyn Capture> = cap.clone();
    assert!(cap_dyn.has_stats());
    cap_dyn.record(true, true, SECRET, &[12, 130]).unwrap();
    cap_dyn.record_draft(true, true, &[make_event(&[[70, 1, 2, 1]], &[[70, 1, 71, 1]], 20, 0, 1)]).unwrap();
    cap.close().unwrap();

    let counts = pyjson::loads(&fs::read_to_string(cap_dir.join("draft-counts-2025-10-14.json")).unwrap()).unwrap();
    assert_eq!(
        as_int(
            counts.as_dict().unwrap().get("categories").unwrap().as_dict().unwrap()
                .get("tool+think").unwrap().as_dict().unwrap().get("tokens")
        ),
        Some(2)
    );
    let stats = pyjson::loads(&fs::read_to_string(cap_dir.join("draft-stats-2025-10-14.json")).unwrap()).unwrap();
    assert_eq!(
        as_int(
            stats.as_dict().unwrap().get("classes").unwrap().as_dict().unwrap()
                .get("tool+think").unwrap().as_dict().unwrap().get("turns")
        ),
        Some(1)
    );
}

#[test]
fn drop_after_close_does_not_overwrite_newer_writer() {
    let s = Scratch::new("drop-idempotent");
    let cap_dir = s.0.join("cap");
    let first = DraftCapture::with_clock(cap_dir.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 5.0)).unwrap();
    first.record_turn(false, false, &[], &[10]).unwrap();
    first.close().unwrap();

    // A second writer takes over and appends a second turn before `first` is dropped.
    let second = DraftCapture::with_clock(cap_dir.clone(), "counts", 8 << 30, true, fixed_clock(DAY + 10.0)).unwrap();
    second.record_turn(false, false, &[], &[20, 30]).unwrap();
    second.close().unwrap();

    // Dropping `first` must be a no-op and must not clobber `second`'s flushed counts.
    drop(first);

    let counts = pyjson::loads(&fs::read_to_string(cap_dir.join("draft-counts-2025-10-14.json")).unwrap()).unwrap();
    assert_eq!(
        as_int(
            counts.as_dict().unwrap().get("categories").unwrap().as_dict().unwrap()
                .get("chat").unwrap().as_dict().unwrap().get("tokens")
        ),
        Some(3)
    );
}

#[test]
fn r1_symlink_dotdot_escapes_git_tree_refusal() {
    let s = Scratch::new("r1-dotdot");
    let repo = s.0.join("repo");
    fs::create_dir_all(repo.join(".git")).unwrap();
    fs::create_dir_all(repo.join("sub")).unwrap();
    symlink(repo.join("sub"), s.0.join("link")).unwrap();
    let arg = PathBuf::from(format!("{}/link/../cap", s.0.display()));
    assert!(git_root_of(&arg).is_some(), "git_root_of must resolve symlinks before ..");
    assert!(DraftCapture::with_clock(arg, "counts", 8 << 30, false, fixed_clock(DAY)).is_err());
    assert!(!repo.join("cap").exists(), "capture dir must not be created inside git work tree");
}

#[test]
fn r3_record_after_close_writes_without_lock() {
    let s = Scratch::new("r3-after-close");
    let dir = s.0.join("cap");
    let cap = DraftCapture::with_clock(dir.clone(), "tokens", 8 << 30, false, fixed_clock(DAY)).unwrap();
    cap.close().unwrap();
    let other = DraftCapture::with_clock(dir.clone(), "tokens", 8 << 30, false, fixed_clock(DAY)).unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    assert!(!dir.join("draft-tokens-2025-10-14.bin").exists());
    other.close().unwrap();

    let s2 = Scratch::new("r3-stats-after-close");
    let dir2 = s2.0.join("cap");
    let cap2 = DraftCapture::with_clock(dir2.clone(), "counts", 8 << 30, true, fixed_clock(DAY)).unwrap();
    cap2.close().unwrap();
    let other2 = DraftCapture::with_clock(dir2.clone(), "counts", 8 << 30, true, fixed_clock(DAY)).unwrap();
    cap2.record_draft_events(false, false, &[make_event(&[[70, 1, 1, 1]], &[], 40, 0, 0)]).unwrap();
    cap2.flush_stats().unwrap();
    assert!(!dir2.join("draft-stats-2025-10-14.json").exists());
    other2.close().unwrap();
}

#[test]
fn symlinks_refused_migrate_keeps_mtime_and_lock_cloexec() {
    let s = Scratch::new("f5-sec");
    let dir = s.0.join("cap");
    fs::create_dir(&dir).unwrap();
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();

    // Migration adds canary and keeps nanosecond mtime and 0600 mode.
    let old = dir.join("draft-counts-2020-01-01.json");
    fs::write(&old, "{\"a\":1}").unwrap();
    let t = libc::timespec { tv_sec: 1_000_000_000, tv_nsec: 123 };
    let cp = std::ffi::CString::new(old.to_str().unwrap()).unwrap();
    // SAFETY: valid NUL-terminated path and two-element timespec array.
    unsafe { libc::utimensat(libc::AT_FDCWD, cp.as_ptr(), [t, t].as_ptr(), 0) };
    let cap = DraftCapture::with_clock(dir.clone(), "tokens", 8 << 30, false, fixed_clock(DAY)).unwrap();
    cap.close().unwrap();
    let m = fs::metadata(&old).unwrap();
    assert_eq!((m.mtime(), m.mtime_nsec()), (1_000_000_000, 123));
    assert_eq!(m.mode() & 0o777, 0o600);
    assert!(fs::read_to_string(&old).unwrap().contains(canary()));

    // Symlinked spool, .gitignore, and .lock are refused without modifying target.
    let victim = s.0.join("victim");
    fs::write(&victim, b"keep").unwrap();
    symlink(&victim, dir.join("draft-tokens-2025-10-14.bin")).unwrap();
    let cap = DraftCapture::with_clock(dir.clone(), "tokens", 8 << 30, false, fixed_clock(DAY)).unwrap();
    assert!(cap.record_turn(false, false, &[1], &[2]).is_err());
    cap.close().unwrap();
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
    fs::remove_file(dir.join("draft-tokens-2025-10-14.bin")).unwrap();

    fs::remove_file(dir.join(".gitignore")).unwrap();
    symlink(&victim, dir.join(".gitignore")).unwrap();
    assert!(DraftCapture::with_clock(dir.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).is_err());
    assert_eq!(fs::read(&victim).unwrap(), b"keep");

    fs::remove_file(dir.join(".gitignore")).unwrap();
    fs::remove_file(dir.join(".lock")).unwrap();
    symlink(&victim, dir.join(".lock")).unwrap();
    assert!(DraftCapture::with_clock(dir.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).is_err());
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
}

#[test]
fn close_releases_flock_even_while_forked_child_holds_pre_exec_fd_copy() {
    struct ForkChildGuard {
        pid: libc::pid_t,
        stop_write: libc::c_int,
    }
    impl Drop for ForkChildGuard {
        fn drop(&mut self) {
            // SAFETY: owned pipe fd and child pid from fork().
            unsafe {
                if self.stop_write >= 0 {
                    libc::close(self.stop_write);
                }
                let mut status: libc::c_int = 0;
                while libc::waitpid(self.pid, &mut status, 0) < 0 {
                    if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                        break;
                    }
                }
            }
        }
    }

    let s = Scratch::new("fork-flock");
    let dir = s.0.join("cap");
    let cap = DraftCapture::with_clock(dir.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap();

    // Two CLOEXEC pipes synchronize a child paused before execve (the exact window where a
    // concurrent Command::spawn() child still holds a duplicate fd to .lock's open file description).
    let mut ready = [-1 as libc::c_int; 2];
    let mut stop = [-1 as libc::c_int; 2];
    // SAFETY: valid 2-element pipe arrays.
    unsafe {
        assert_eq!(libc::pipe2(ready.as_mut_ptr(), libc::O_CLOEXEC), 0);
        assert_eq!(libc::pipe2(stop.as_mut_ptr(), libc::O_CLOEXEC), 0);
    }

    // SAFETY: child executes strictly async-signal-safe syscalls (close, write, read, _exit).
    let pid = unsafe { libc::fork() };
    assert!(pid >= 0, "fork failed: {}", std::io::Error::last_os_error());
    if pid == 0 {
        unsafe {
            libc::close(ready[0]);
            libc::close(stop[1]);
            let b = 1u8;
            let _ = libc::write(ready[1], (&b as *const u8).cast(), 1);
            libc::close(ready[1]);
            let mut buf = 0u8;
            let _ = libc::read(stop[0], (&mut buf as *mut u8).cast(), 1);
            libc::close(stop[0]);
            libc::_exit(0);
        }
    }

    // SAFETY: parent closes child ends and keeps guard to release/reap the child even on panic.
    unsafe {
        libc::close(ready[1]);
        libc::close(stop[0]);
    }
    let child = ForkChildGuard { pid, stop_write: stop[1] };

    // Wait until the child is alive and holding its inherited copy of lock_fd.
    let mut ack = 0u8;
    // SAFETY: valid open read end of ready pipe.
    let n = unsafe {
        let mut r;
        loop {
            r = libc::read(ready[0], (&mut ack as *mut u8).cast(), 1);
            if r < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break r;
        }
    };
    unsafe { libc::close(ready[0]) };
    assert_eq!(n, 1, "child did not signal readiness");

    // Drop the lock in the parent while the forked child is still alive with the inherited fd copy.
    drop(cap);

    // Explicit flock(LOCK_UN) before close must release the lock immediately despite the live child.
    let cap2 = DraftCapture::with_clock(dir, "counts", 8 << 30, false, fixed_clock(DAY))
        .expect("lock must be released immediately even while a forked child still holds a pre-exec copy");
    cap2.close().unwrap();
    drop(child);
}

#[test]
fn close_releases_flock_while_spawned_child_is_alive() {
    let s = Scratch::new("spawn-flock");
    let dir = s.0.join("cap");
    let cap = DraftCapture::with_clock(dir.clone(), "counts", 8 << 30, false, fixed_clock(DAY)).unwrap();

    // Spawn a short-lived child while holding the draft capture lock, drop the lock in the parent,
    // and immediately re-acquire while the child is still alive.
    let mut child = std::process::Command::new("sleep").arg("5").spawn().expect("spawn sleep");
    drop(cap);
    let reacquired = DraftCapture::with_clock(dir, "counts", 8 << 30, false, fixed_clock(DAY));
    let _ = child.kill();
    let _ = child.wait();
    let cap2 = reacquired.expect("lock must be released while spawned child is alive");
    cap2.close().unwrap();
}

#[test]
fn empty_spool_recovers_during_live_append() {
    let s = Scratch::new("empty-spool-live");
    let path = s.0.join(format!("draft-tokens-{}.bin", format_utc_day(DAY)));
    let budget = (spool_header().len() + RECORD_HEADER_SIZE + 10) as u64;
    let cap = DraftCapture::with_clock(s.0.clone(), "tokens", budget, false, fixed_clock(DAY)).unwrap();
    // Simulate a 0-byte spool file left after O_CREAT + failed write_all on a live server.
    fs::write(&path, b"").unwrap();
    cap.record_turn(false, false, &[1], &[2]).unwrap();
    cap.close().unwrap();
    let raw = fs::read(&path).unwrap();
    assert!(raw.windows(canary_bytes().len()).any(|w| w == canary_bytes()));
    assert_eq!(read_spool(&path).unwrap(), vec![("chat".into(), vec![1], vec![2])]);
}

