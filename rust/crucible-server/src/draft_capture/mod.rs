//! Native draft vocabulary capture (`--draft-capture DIR`, `--draft-capture-mode`, `--draft-stats`).
//! Mirrors v0.42.13 `server/draft_capture.py` (counts mode, tokens spool mode, leak canary, flock, migration).
pub mod canary;
pub mod stats;

use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::{FromRawFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Fail, Res};
use crate::service::Capture;
use canary::{
    canary as canary_str, canary_bytes, create_temp_private, day_start_epoch, format_utc_day, open_nofollow,
    refuse_inside_git_tree, shield_folder, utime_ns_nofollow, write_day_file,
};
use stats::DraftStats;

pub const VOCAB: i64 = 248_320;
pub const BLOCK: i64 = 128;
pub const BLOCKS: usize = (VOCAB / BLOCK) as usize;
pub const WRITE_SECONDS: f64 = 600.0;
pub const SPOOL_MAGIC: &[u8; 4] = b"DCT1";
pub const SPOOL_V2_MAGIC: &[u8; 4] = b"DCT2";
pub const RECORD_HEADER_SIZE: usize = 9; // <BII: u8 class, u32 n_prompt, u32 n_output
pub const CLASSES: [&str; 4] = ["chat", "chat+think", "tool", "tool+think"];

// One turn can use up to 4 MiB of encoded IDs, independently of the daily spool budget.
const MAX_RECORD_TOKENS: usize = 1 << 20;
// Allow four classes, including full token and miss tables with 19-digit counters.
const MAX_COUNTS_BYTES: u64 = 256 << 10;
const MAX_STATS_BYTES: u64 = 256 << 20;

pub fn spool_header() -> Vec<u8> {
    let mut h = Vec::with_capacity(4 + canary_bytes().len());
    h.extend_from_slice(SPOOL_V2_MAGIC);
    h.extend_from_slice(canary_bytes());
    h
}

pub fn turn_class(tools: bool, thinking: bool) -> &'static str {
    match (tools, thinking) {
        (false, false) => "chat",
        (false, true) => "chat+think",
        (true, false) => "tool",
        (true, true) => "tool+think",
    }
}

fn class_index(cls: &str) -> u8 {
    CLASSES.iter().position(|&c| c == cls).unwrap_or(0) as u8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureMode {
    Counts,
    Tokens,
}

impl CaptureMode {
    pub fn parse(s: &str) -> Result<Self, CaptureErr> {
        match s {
            "counts" => Ok(Self::Counts),
            "tokens" => Ok(Self::Tokens),
            _ => Err(CaptureErr::value("the draft capture mode is counts or tokens")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Counts => "counts",
            Self::Tokens => "tokens",
        }
    }
}

#[derive(Debug)]
pub struct CaptureErr {
    pub kind: &'static str,
    pub message: String,
}

impl CaptureErr {
    pub fn value(msg: impl Into<String>) -> Self {
        Self { kind: "ValueError", message: msg.into() }
    }
    pub fn runtime(msg: impl Into<String>) -> Self {
        Self { kind: "RuntimeError", message: msg.into() }
    }
    pub fn io(err: io::Error) -> Self {
        Self { kind: "OSError", message: err.to_string() }
    }
}

impl fmt::Display for CaptureErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CaptureErr {}

impl From<CaptureErr> for Fail {
    fn from(err: CaptureErr) -> Self {
        Fail::unexpected(err.kind, &err.message)
    }
}

/// Remove only the `"canary"` key from a JSON dict (leaving input unchanged and non-dicts untouched).
pub fn without_canary(doc: &Value) -> Value {
    match doc {
        Value::Dict(map) => {
            let mut out = Dict::new();
            for (k, v) in map {
                if k != "canary" {
                    out.insert(k.clone(), v.clone());
                }
            }
            Value::Dict(out)
        }
        other => other.clone(),
    }
}

fn nonneg_int(v: Option<&Value>) -> Option<i64> {
    match v {
        Some(Value::Int(n)) if *n >= 0 => Some(*n),
        _ => None,
    }
}

/// True when `doc` is a valid counts document for `day` (numbers only, no `"canary"` key).
pub fn valid_counts(doc: &Value, day: &str) -> bool {
    let Value::Dict(map) = doc else { return false };
    let expected = ["day", "granularity", "vocab", "block", "categories"];
    if map.len() != expected.len() || !expected.iter().all(|k| map.contains_key(*k)) {
        return false;
    }
    if map.get("day").and_then(Value::as_str) != Some(day)
        || map.get("granularity").and_then(Value::as_str) != Some("block")
        || nonneg_int(map.get("vocab")) != Some(VOCAB)
        || nonneg_int(map.get("block")) != Some(BLOCK)
    {
        return false;
    }
    let Some(Value::Dict(cats)) = map.get("categories") else { return false };
    cats.iter().all(|(name, entry)| {
        if !CLASSES.contains(&name.as_str()) {
            return false;
        }
        let Value::Dict(e) = entry else { return false };
        if e.len() != 3 || !e.contains_key("sequences") || !e.contains_key("tokens") || !e.contains_key("counts") {
            return false;
        }
        if nonneg_int(e.get("sequences")).is_none() || nonneg_int(e.get("tokens")).is_none() {
            return false;
        }
        let Some(Value::List(counts)) = e.get("counts") else { return false };
        counts.len() == BLOCKS && counts.iter().all(|c| nonneg_int(Some(c)).is_some())
    })
}

fn check_ids(ids: &[i64]) -> Result<(), CaptureErr> {
    for &tok in ids {
        if !(0..VOCAB).contains(&tok) {
            return Err(CaptureErr::value("draft capture needs token IDs in [0, 248320)"));
        }
    }
    Ok(())
}

fn check_private_dir(dir: &Path, expected_uid: u32) -> Result<(), CaptureErr> {
    // A trailing slash or dot would make the kernel follow the leaf link despite O_NOFOLLOW.
    let dir = dir.components().as_path();
    let created = match fs::symlink_metadata(dir) {
        Ok(_) => false,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if let Some(parent) = dir.parent() {
                fs::DirBuilder::new().recursive(true).mode(0o700).create(parent).map_err(CaptureErr::io)?;
            }
            // Only change permissions if this call created the leaf, not if another creator won the race.
            fs::DirBuilder::new().mode(0o700).create(dir).map_err(CaptureErr::io)?;
            true
        }
        Err(e) => return Err(CaptureErr::io(e)),
    };
    let folder = File::options()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(dir)
        .map_err(|e| match e.raw_os_error() {
            Some(libc::ENOTDIR | libc::ELOOP) => {
                CaptureErr::value("the draft capture directory must be a directory, not a symlink")
            }
            _ => CaptureErr::io(e),
        })?;
    let meta = folder.metadata().map_err(CaptureErr::io)?;
    if meta.uid() != expected_uid {
        return Err(CaptureErr::value("the draft capture directory must belong to the server user"));
    }
    if (meta.mode() & 0o077) != 0 {
        return Err(CaptureErr::value("the draft capture directory must be closed to group and other (0700)"));
    }
    if created {
        folder.set_permissions(fs::Permissions::from_mode(0o700)).map_err(CaptureErr::io)?;
    }
    Ok(())
}

fn open_regular(path: &Path) -> io::Result<File> {
    let file =
        File::options().read(true).custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC).open(path)?;
    if !file.metadata()?.is_file() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "draft capture requires a regular file"));
    }
    Ok(file)
}

fn read_document(path: &Path, limit: u64) -> io::Result<Vec<u8>> {
    let file = open_regular(path)?;
    let too_large = || io::Error::new(io::ErrorKind::InvalidData, "draft capture document exceeds the size limit");
    if file.metadata()?.len() > limit {
        return Err(too_large());
    }
    // The file can grow after fstat. One extra byte distinguishes overflow from an exact fit.
    let mut data = Vec::new();
    file.take(limit + 1).read_to_end(&mut data)?;
    if data.len() as u64 > limit {
        return Err(too_large());
    }
    Ok(data)
}

fn load_day<T>(path: &Path, limit: u64, parse: impl FnOnce(&str) -> Option<T>) -> Result<Option<T>, CaptureErr> {
    let data = match read_document(path, limit) {
        Ok(data) => data,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(CaptureErr::io(e)),
    };
    let parsed = std::str::from_utf8(&data).ok().and_then(parse);
    if parsed.is_none() {
        // Only quarantine malformed regular files, never links, special files or failed reads.
        let bad = path.with_file_name(format!("{}.bad", path.file_name().unwrap_or_default().to_string_lossy()));
        fs::rename(path, bad).map_err(CaptureErr::io)?;
    }
    Ok(parsed)
}

fn release_lock_fd(fd: RawFd) {
    // Explicitly unlock the open file description before closing so a concurrent fork()->execve()
    // window in another thread (which temporarily holds a CLOEXEC duplicate fd to the same open
    // file description) cannot keep the flock held after close(fd).
    // SAFETY: owned open lock fd; EINTR is retried and close always runs.
    unsafe {
        while libc::flock(fd, libc::LOCK_UN) != 0
            && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR)
        {}
        libc::close(fd);
    }
}

fn current_euid() -> u32 {
    // SAFETY: POSIX geteuid has no failure mode.
    unsafe { libc::geteuid() }
}

fn system_clock() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn bytes_contain(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

#[derive(Clone)]
struct CountsEntry {
    sequences: i64,
    tokens: i64,
    counts: Vec<i64>,
}

impl CountsEntry {
    fn empty() -> Self {
        Self { sequences: 0, tokens: 0, counts: vec![0; BLOCKS] }
    }

    fn to_value(&self) -> Value {
        let mut d = Dict::new();
        d.insert("sequences".into(), Value::Int(self.sequences));
        d.insert("tokens".into(), Value::Int(self.tokens));
        d.insert("counts".into(), Value::List(self.counts.iter().copied().map(Value::Int).collect()));
        Value::Dict(d)
    }
}

struct CountsDoc {
    day: String,
    categories: BTreeMap<String, CountsEntry>,
}

impl CountsDoc {
    fn empty(day: String) -> Self {
        Self { day, categories: BTreeMap::new() }
    }

    fn from_validated(doc: &Value, day: &str) -> Option<Self> {
        if !valid_counts(doc, day) {
            return None;
        }
        let Value::Dict(map) = doc else { return None };
        let Value::Dict(cats) = map.get("categories")? else { return None };
        let mut out = BTreeMap::new();
        for (name, val) in cats {
            let Value::Dict(e) = val else { return None };
            let sequences = nonneg_int(e.get("sequences"))?;
            let tokens = nonneg_int(e.get("tokens"))?;
            let Value::List(raw_counts) = e.get("counts")? else { return None };
            let mut counts = Vec::with_capacity(BLOCKS);
            for c in raw_counts {
                counts.push(nonneg_int(Some(c))?);
            }
            out.insert(name.clone(), CountsEntry { sequences, tokens, counts });
        }
        Some(Self { day: day.to_string(), categories: out })
    }

    fn to_dict(&self) -> Dict {
        let mut cats = Dict::new();
        for (name, entry) in &self.categories {
            cats.insert(name.clone(), entry.to_value());
        }
        let mut d = Dict::new();
        d.insert("day".into(), Value::Str(self.day.clone()));
        d.insert("granularity".into(), Value::Str("block".into()));
        d.insert("vocab".into(), Value::Int(VOCAB));
        d.insert("block".into(), Value::Int(BLOCK));
        d.insert("categories".into(), Value::Dict(cats));
        d
    }
}

struct CaptureState {
    lock_fd: Option<RawFd>,
    day: Option<String>,
    doc: Option<CountsDoc>,
    last_write: f64,
    dropped: usize,
    stats: Option<DraftStats>,
}

pub struct DraftCapture {
    dir: PathBuf,
    mode: CaptureMode,
    max_bytes: u64,
    has_stats: bool,
    clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    state: Mutex<CaptureState>,
}

impl DraftCapture {
    pub fn new(dir: PathBuf, mode: &str, max_bytes: u64, draft_stats: bool) -> Result<Self, CaptureErr> {
        Self::with_clock_and_uid(dir, mode, max_bytes, draft_stats, Arc::new(system_clock), current_euid())
    }

    pub fn with_clock(
        dir: PathBuf,
        mode: &str,
        max_bytes: u64,
        draft_stats: bool,
        clock: Arc<dyn Fn() -> f64 + Send + Sync>,
    ) -> Result<Self, CaptureErr> {
        Self::with_clock_and_uid(dir, mode, max_bytes, draft_stats, clock, current_euid())
    }

    pub fn with_clock_and_uid(
        dir: PathBuf,
        mode: &str,
        max_bytes: u64,
        draft_stats: bool,
        clock: Arc<dyn Fn() -> f64 + Send + Sync>,
        expected_uid: u32,
    ) -> Result<Self, CaptureErr> {
        if !dir.is_absolute() {
            return Err(CaptureErr::value("the draft capture directory must be an absolute path"));
        }
        let mode = CaptureMode::parse(mode)?;
        refuse_inside_git_tree(&dir, "private capture text data")?;
        check_private_dir(&dir, expected_uid)?;
        refuse_inside_git_tree(&dir, "private capture text data")?;
        shield_folder(&dir)?;

        let lock_path = dir.join(".lock");
        let lock_fd = open_nofollow(&lock_path, libc::O_RDWR | libc::O_CREAT, 0o600)?;
        // SAFETY: valid open fd.
        let lock_rc = loop {
            let rc = unsafe { libc::flock(lock_fd, libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break rc;
        };
        if lock_rc != 0 {
            let err = io::Error::last_os_error();
            unsafe { libc::close(lock_fd) };
            if err.kind() == io::ErrorKind::WouldBlock {
                return Err(CaptureErr::runtime("another server writes this draft capture directory"));
            }
            return Err(CaptureErr::io(err));
        }
        let write_lock_res = (|| -> Result<(), CaptureErr> {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstat(lock_fd, &mut st) } != 0 {
                return Err(CaptureErr::io(io::Error::last_os_error()));
            }
            let cb = canary_bytes();
            if st.st_size as usize != cb.len() {
                if unsafe { libc::ftruncate(lock_fd, 0) } != 0 {
                    return Err(CaptureErr::io(io::Error::last_os_error()));
                }
                let mut written = 0usize;
                while written < cb.len() {
                    let n = unsafe {
                        libc::pwrite(
                            lock_fd,
                            cb[written..].as_ptr().cast(),
                            cb.len() - written,
                            written as libc::off_t,
                        )
                    };
                    if n < 0 {
                        return Err(CaptureErr::io(io::Error::last_os_error()));
                    }
                    written += n as usize;
                }
            }
            migrate_dir(&dir)?;
            Ok(())
        })();
        if let Err(err) = write_lock_res {
            release_lock_fd(lock_fd);
            return Err(err);
        }

        let stats = draft_stats.then(DraftStats::new);
        Ok(Self {
            dir,
            mode,
            max_bytes,
            has_stats: draft_stats,
            clock,
            state: Mutex::new(CaptureState {
                lock_fd: Some(lock_fd),
                day: None,
                doc: None,
                last_write: 0.0,
                dropped: 0,
                stats,
            }),
        })
    }

    pub fn mode(&self) -> &'static str {
        self.mode.as_str()
    }

    pub fn dropped(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).dropped
    }

    pub fn set_stats_limits_for_test(&self, token_ids_max: usize, miss_pairs_max: usize) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = st.stats.as_mut() {
            s.token_ids_max = token_ids_max;
            s.miss_pairs_max = miss_pairs_max;
        }
    }

    pub fn set_stats_last_write_for_test(&self, ts: f64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = st.stats.as_mut() {
            s.last_write = ts;
        }
    }

    fn flush_counts(&self, st: &mut CaptureState) -> Result<(), CaptureErr> {
        let Some(doc) = st.doc.as_ref() else { return Ok(()) };
        let path = self.dir.join(format!("draft-counts-{}.json", doc.day));
        let day_start = day_start_epoch(&doc.day)?;
        write_day_file(&self.dir, &path, doc.to_dict(), day_start)?;
        st.last_write = (self.clock)();
        Ok(())
    }

    fn load_counts(&self, day: &str) -> Result<CountsDoc, CaptureErr> {
        let path = self.dir.join(format!("draft-counts-{day}.json"));
        let doc = load_day(&path, MAX_COUNTS_BYTES, |text| {
            let parsed = pyjson::loads(text).ok()?;
            CountsDoc::from_validated(&without_canary(&parsed), day)
        })?;
        Ok(doc.unwrap_or_else(|| CountsDoc::empty(day.to_string())))
    }

    fn spool_bytes(&self) -> Result<u64, CaptureErr> {
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir).map_err(CaptureErr::io)? {
            let entry = entry.map_err(CaptureErr::io)?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("draft-tokens-") && name.ends_with(".bin") {
                if let Ok(meta) = entry.metadata() {
                    total = total.saturating_add(meta.len());
                }
            }
        }
        Ok(total)
    }

    fn upgrade_spool(&self, path: &Path, day: &str) -> Result<(), CaptureErr> {
        let mut f = open_regular(path).map_err(CaptureErr::io)?;
        let mut head = [0u8; 4];
        f.read_exact(&mut head).map_err(CaptureErr::io)?;
        if &head != SPOOL_MAGIC {
            return Ok(());
        }
        rewrite_preserving_times(&self.dir, path, |out| {
            out.write_all(&spool_header()).map_err(CaptureErr::io)?;
            io::copy(&mut f, out).map_err(CaptureErr::io)?;
            Ok(())
        })?;
        let start = day_start_epoch(day)?;
        utime_ns_nofollow(path, start, 0, start, 0)?;
        Ok(())
    }

    fn write_spool(
        &self,
        st: &mut CaptureState,
        day: &str,
        cls: u8,
        prompt_ids: &[i64],
        output_ids: &[i64],
    ) -> Result<(), CaptureErr> {
        if self.mode != CaptureMode::Tokens {
            return Err(CaptureErr::runtime("only the tokens mode writes token IDs"));
        }
        shield_folder(&self.dir)?;
        let path = self.dir.join(format!("draft-tokens-{day}.bin"));
        let is_new = match fs::symlink_metadata(&path) {
            Ok(meta) => {
                if !meta.is_file() {
                    return Err(CaptureErr::value("the draft token spool must be a regular file"));
                }
                meta.len() == 0
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => true,
            Err(err) => return Err(CaptureErr::io(err)),
        };
        if !is_new {
            self.upgrade_spool(&path, day)?;
        }
        let header = spool_header();
        let body_len = record_bytes(prompt_ids.len(), output_ids.len())?;
        let rec_bytes = (if is_new { header.len() } else { 0 }) + RECORD_HEADER_SIZE + body_len;
        if self.spool_bytes()?.saturating_add(rec_bytes as u64) > self.max_bytes {
            st.dropped += 1;
            return Ok(());
        }
        let mut buf = Vec::with_capacity(rec_bytes);
        if is_new {
            buf.extend_from_slice(&header);
        }
        buf.push(cls);
        buf.extend_from_slice(&(prompt_ids.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(output_ids.len() as u32).to_le_bytes());
        for &id in prompt_ids.iter().chain(output_ids.iter()) {
            buf.extend_from_slice(&(id as u32).to_le_bytes());
        }
        let fd = open_nofollow(&path, libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND | libc::O_NONBLOCK, 0o600)?;
        // SAFETY: fd ownership transfers to File.
        let mut file = unsafe { File::from_raw_fd(fd) };
        file.write_all(&buf).map_err(CaptureErr::io)?;
        file.flush().map_err(CaptureErr::io)?;
        file.sync_all().map_err(CaptureErr::io)?;
        drop(file);
        let start = day_start_epoch(day)?;
        utime_ns_nofollow(&path, start, 0, start, 0)?;
        Ok(())
    }

    pub fn record_turn(
        &self,
        tools: bool,
        thinking: bool,
        prompt_ids: &[i64],
        output_ids: &[i64],
    ) -> Result<(), CaptureErr> {
        check_ids(output_ids)?;
        if self.mode == CaptureMode::Tokens {
            check_ids(prompt_ids)?;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.lock_fd.is_none() {
            return Ok(());
        }
        let now = (self.clock)();
        let day = format_utc_day(now);
        let cls = turn_class(tools, thinking);
        if self.mode == CaptureMode::Tokens {
            return self.write_spool(&mut st, &day, class_index(cls), prompt_ids, output_ids);
        }
        if st.day.as_deref() != Some(day.as_str()) {
            self.flush_counts(&mut st)?;
            st.doc = Some(self.load_counts(&day)?);
            st.day = Some(day);
        }
        let doc = st.doc.as_mut().expect("loaded above");
        let entry = doc.categories.entry(cls.to_string()).or_insert_with(CountsEntry::empty);
        entry.sequences += 1;
        entry.tokens += output_ids.len() as i64;
        for &tok in output_ids {
            entry.counts[(tok / BLOCK) as usize] += 1;
        }
        if (self.clock)() - st.last_write >= WRITE_SECONDS {
            self.flush_counts(&mut st)?;
        }
        Ok(())
    }

    pub fn record_draft_events(&self, tools: bool, thinking: bool, events: &[Value]) -> Result<(), CaptureErr> {
        if !self.has_stats {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.lock_fd.is_none() {
            return Ok(());
        }
        let now = (self.clock)();
        let day = format_utc_day(now);
        let cls = turn_class(tools, thinking);
        if let Some(s) = st.stats.as_mut() {
            s.record(&self.dir, &day, now, cls, events)?;
        }
        Ok(())
    }

    pub fn flush_stats(&self) -> Result<(), CaptureErr> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.lock_fd.is_none() {
            return Ok(());
        }
        let now = (self.clock)();
        if let Some(s) = st.stats.as_mut() {
            s.flush(&self.dir, now)?;
        }
        Ok(())
    }

    /// Flush draft stats and counts, then ALWAYS release `.lock` even if a flush fails.
    /// Idempotent: a second call (e.g. from `Drop` after explicit `close()`) is a no-op so an
    /// already-closed handle never writes after releasing `.lock`.
    pub fn close(&self) -> Result<(), CaptureErr> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(fd) = st.lock_fd.take() else {
            return Ok(());
        };
        let now = (self.clock)();
        let stats_res = match st.stats.as_mut() {
            Some(s) => s.flush(&self.dir, now),
            None => Ok(()),
        };
        let counts_res = self.flush_counts(&mut st);
        st.doc = None;
        st.day = None;
        release_lock_fd(fd);
        stats_res?;
        counts_res
    }
}

impl Drop for DraftCapture {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl Capture for DraftCapture {
    fn record(&self, tools: bool, thinking: bool, prompt_ids: &[i64], output_ids: &[i64]) -> Res<()> {
        self.record_turn(tools, thinking, prompt_ids, output_ids).map_err(Fail::from)
    }

    fn has_stats(&self) -> bool {
        self.has_stats
    }

    fn record_draft(&self, tools: bool, thinking: bool, events: &[Value]) -> Res<()> {
        self.record_draft_events(tools, thinking, events).map_err(Fail::from)
    }
}

fn rewrite_preserving_times(dir: &Path, path: &Path, produce: impl FnOnce(&mut File) -> Result<(), CaptureErr>) -> Result<(), CaptureErr> {
    let meta = fs::symlink_metadata(path).map_err(CaptureErr::io)?;
    let (mut tmp, tmp_path) = create_temp_private(dir)?;
    let res = (|| -> Result<(), CaptureErr> {
        produce(&mut tmp)?;
        tmp.flush().map_err(CaptureErr::io)?;
        tmp.sync_all().map_err(CaptureErr::io)?;
        drop(tmp);
        fs::rename(&tmp_path, path).map_err(CaptureErr::io)?;
        Ok(())
    })();
    if let Err(err) = res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    utime_ns_nofollow(path, meta.atime(), meta.atime_nsec(), meta.mtime(), meta.mtime_nsec())?;
    Ok(())
}

fn append_canary_trailer(dir: &Path, path: &Path, data: &[u8]) -> Result<(), CaptureErr> {
    let needs_nl = !data.is_empty() && !data.ends_with(b"\n");
    rewrite_preserving_times(dir, path, |out| {
        out.write_all(data).map_err(CaptureErr::io)?;
        if needs_nl {
            out.write_all(b"\n").map_err(CaptureErr::io)?;
        }
        out.write_all(canary_bytes()).map_err(CaptureErr::io)?;
        out.write_all(b"\n").map_err(CaptureErr::io)?;
        Ok(())
    })
}

/// Stamp the leak canary onto every pre-existing regular file in `dir` (mirrors `DraftCapture._migrate`).
fn migrate_dir(dir: &Path) -> Result<(), CaptureErr> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(CaptureErr::io)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .collect();
    entries.sort();
    let header = spool_header();
    let cb = canary_bytes();
    for path in entries {
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        if name == ".lock" || name == ".gitignore" {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        if !meta.file_type().is_file() {
            continue;
        }
        if name.starts_with("draft-tokens-") && name.ends_with(".bin") {
            let mut f = open_regular(&path).map_err(CaptureErr::io)?;
            let mut head = Vec::with_capacity(header.len());
            Read::by_ref(&mut f).take(header.len() as u64).read_to_end(&mut head).map_err(CaptureErr::io)?;
            // A first write can stop after file creation. A bare canary trailer is not a spool header.
            if head.is_empty() {
                rewrite_preserving_times(dir, &path, |out| out.write_all(&header).map_err(CaptureErr::io))?;
                continue;
            }
            if head.get(..SPOOL_MAGIC.len()) != Some(SPOOL_MAGIC.as_slice()) {
                if !bytes_contain(&head, cb) {
                    let data = read_document(&path, MAX_STATS_BYTES).map_err(CaptureErr::io)?;
                    append_canary_trailer(dir, &path, &data)?;
                }
                continue;
            }
            rewrite_preserving_times(dir, &path, |out| {
                out.write_all(&header).map_err(CaptureErr::io)?;
                f.seek(SeekFrom::Start(SPOOL_MAGIC.len() as u64)).map_err(CaptureErr::io)?;
                io::copy(&mut f, out).map_err(CaptureErr::io)?;
                Ok(())
            })?;
            continue;
        }
        let limit = if name.starts_with("draft-counts-") { MAX_COUNTS_BYTES } else { MAX_STATS_BYTES };
        let data = read_document(&path, limit).map_err(CaptureErr::io)?;
        if bytes_contain(&data, cb) {
            continue;
        }
        let parsed = std::str::from_utf8(&data).ok().and_then(|s| pyjson::loads(s).ok());
        if let Some(Value::Dict(mut doc)) = parsed {
            doc.insert("canary".into(), Value::Str(canary_str().into()));
            let text = pyjson::dumps_compact(&Value::Dict(doc))
                .map_err(|e| CaptureErr::value(format!("json encode failed: {e}")))?;
            rewrite_preserving_times(dir, &path, |out| out.write_all(text.as_bytes()).map_err(CaptureErr::io))?;
        } else {
            append_canary_trailer(dir, &path, &data)?;
        }
    }
    Ok(())
}

fn record_bytes(prompt: usize, output: usize) -> Result<usize, CaptureErr> {
    prompt
        .checked_add(output)
        .filter(|&tokens| tokens <= MAX_RECORD_TOKENS)
        .and_then(|tokens| tokens.checked_mul(4))
        .ok_or_else(|| CaptureErr::value(format!("draft token record exceeds {MAX_RECORD_TOKENS} tokens")))
}

pub type SpoolRecord = (String, Vec<i64>, Vec<i64>);

/// Read all `(class, prompt_ids, output_ids)` records from a binary token spool (`DCT1` or `DCT2` + canary).
pub fn read_spool(path: &Path) -> Result<Vec<SpoolRecord>, CaptureErr> {
    let file = open_regular(path).map_err(CaptureErr::io)?;
    let size = file.metadata().map_err(CaptureErr::io)?.len();
    let mut f = file.take(size);
    let mut head = [0u8; 4];
    if f.read_exact(&mut head).is_err() {
        return Err(CaptureErr::value("not a draft token spool"));
    }
    if &head == SPOOL_V2_MAGIC {
        let cb = canary_bytes();
        let mut got = vec![0u8; cb.len()];
        if f.read_exact(&mut got).is_err() || got.as_slice() != cb {
            return Err(CaptureErr::value("not a draft token spool of this version (the canary is missing)"));
        }
    } else if &head != SPOOL_MAGIC {
        return Err(CaptureErr::value("not a draft token spool"));
    }
    let mut out = Vec::new();
    let mut rec = [0u8; RECORD_HEADER_SIZE];
    while f.limit() != 0 {
        if f.read_exact(&mut rec).is_err() {
            return Err(CaptureErr::value("truncated draft token spool"));
        }
        let cls = rec[0] as usize;
        let n_prompt = u32::from_le_bytes([rec[1], rec[2], rec[3], rec[4]]) as usize;
        let n_output = u32::from_le_bytes([rec[5], rec[6], rec[7], rec[8]]) as usize;
        let body_len = record_bytes(n_prompt, n_output)?;
        if cls >= CLASSES.len() || body_len as u64 > f.limit() {
            return Err(CaptureErr::value("truncated draft token spool"));
        }
        let mut body = vec![0u8; body_len];
        if f.read_exact(&mut body).is_err() {
            return Err(CaptureErr::value("truncated draft token spool"));
        }
        let (chunks, _) = body.as_chunks::<4>();
        let (prompt, output) = chunks.split_at(n_prompt);
        let decode = |ids: &[[u8; 4]]| ids.iter().map(|id| i64::from(u32::from_le_bytes(*id))).collect();
        out.push((CLASSES[cls].to_string(), decode(prompt), decode(output)));
    }
    Ok(out)
}
