//! Native draft vocabulary capture (`--draft-capture DIR`, `--draft-capture-mode`, `--draft-stats`).
//! Counts and per-token acceptance are separate from opt-in private token spools.
pub mod canary;
mod spool;
pub use spool::{
    read_spool, spool_header, CaptureModel, SpoolRecord, TurnMetadata, RECORD_HEADER_SIZE, SPOOL_MAGIC, SPOOL_V2_MAGIC,
    SPOOL_V3_MAGIC,
};
pub mod stats;

use crucible_chat::pyjson;
use crucible_chat::{Dict, Value};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::io::RawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{Fail, Res};
use crate::service::Capture;
use crate::traits::LEGACY_VOCAB;
use canary::{
    canary as canary_str, canary_bytes, create_temp_private, day_start_epoch, format_utc_day, open_nofollow,
    refuse_inside_git_tree, shield_folder, utime_ns_nofollow, write_day_file,
};
use stats::DraftStats;

pub const BLOCK: i64 = 128;
pub const BLOCKS: usize = (LEGACY_VOCAB / BLOCK) as usize;
pub const WRITE_SECONDS: f64 = 600.0;
pub const CLASSES: [&str; 4] = ["chat", "chat+think", "tool", "tool+think"];

// Four classes of block counters, with room for 19-digit totals.
const MAX_COUNTS_VOCAB: u32 = 1 << 20;
const MAX_COUNTS_BYTES: u64 = 1 << 20;
const MAX_STATS_BYTES: u64 = 256 << 20;

fn blocks(vocab: u32) -> usize {
    vocab.div_ceil(BLOCK as u32) as usize
}

// Preserve the original file names for legacy consumers. A second vocabulary
// on the same day must neither overwrite nor quarantine the first model's data.
fn day_file(dir: &Path, kind: &str, day: &str, vocab: u32) -> PathBuf {
    let suffix = if i64::from(vocab) == LEGACY_VOCAB { String::new() } else { format!("-v{vocab}") };
    dir.join(format!("draft-{kind}-{day}{suffix}.json"))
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
    let Some(vocab) = counts_vocab(map) else { return false };
    let expected = ["day", "granularity", "vocab", "block", "categories"];
    if map.len() != expected.len() || !expected.iter().all(|k| map.contains_key(*k)) {
        return false;
    }
    if map.get("day").and_then(Value::as_str) != Some(day)
        || map.get("granularity").and_then(Value::as_str) != Some("block")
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
        counts.len() == blocks(vocab) && counts.iter().all(|c| nonneg_int(Some(c)).is_some())
    })
}

fn counts_vocab(map: &Dict) -> Option<u32> {
    let vocab = u32::try_from(nonneg_int(map.get("vocab"))?).ok()?;
    (1..=MAX_COUNTS_VOCAB).contains(&vocab).then_some(vocab)
}

fn check_ids(ids: &[i64], vocab: u32) -> Result<(), CaptureErr> {
    if vocab == 0 || ids.iter().any(|id| !(0..i64::from(vocab)).contains(id)) {
        return Err(CaptureErr::value(format!("draft capture needs token IDs in [0, {vocab})")));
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
    fn empty(vocab: u32) -> Self {
        Self { sequences: 0, tokens: 0, counts: vec![0; blocks(vocab)] }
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
    vocab: u32,
    categories: BTreeMap<String, CountsEntry>,
}

impl CountsDoc {
    fn empty(day: String, vocab: u32) -> Self {
        Self { day, vocab, categories: BTreeMap::new() }
    }

    fn from_validated(doc: &Value, day: &str, vocab: u32) -> Option<Self> {
        if !valid_counts(doc, day) {
            return None;
        }
        let Value::Dict(map) = doc else { return None };
        if counts_vocab(map)? != vocab {
            return None;
        }
        let Value::Dict(cats) = map.get("categories")? else { return None };
        let mut out = BTreeMap::new();
        for (name, val) in cats {
            let Value::Dict(e) = val else { return None };
            let sequences = nonneg_int(e.get("sequences"))?;
            let tokens = nonneg_int(e.get("tokens"))?;
            let Value::List(raw_counts) = e.get("counts")? else { return None };
            let mut counts = Vec::with_capacity(blocks(vocab));
            for c in raw_counts {
                counts.push(nonneg_int(Some(c))?);
            }
            out.insert(name.clone(), CountsEntry { sequences, tokens, counts });
        }
        Some(Self { day: day.to_string(), vocab, categories: out })
    }

    fn to_dict(&self) -> Dict {
        let mut cats = Dict::new();
        for (name, entry) in &self.categories {
            cats.insert(name.clone(), entry.to_value());
        }
        let mut d = Dict::new();
        d.insert("day".into(), Value::Str(self.day.clone()));
        d.insert("granularity".into(), Value::Str("block".into()));
        d.insert("vocab".into(), Value::Int(i64::from(self.vocab)));
        d.insert("block".into(), Value::Int(BLOCK));
        d.insert("categories".into(), Value::Dict(cats));
        d
    }
}

struct CaptureState {
    lock_fd: Option<RawFd>,
    doc: Option<CountsDoc>,
    last_write: f64,
    write_failed: bool,
    spool_end: Option<spool::SpoolEnd>,
    dropped: usize,
    stats: Option<DraftStats>,
}

pub struct DraftCapture {
    dir: PathBuf,
    mode: CaptureMode,
    max_bytes: u64,
    has_stats: bool,
    model: OnceLock<CaptureModel>,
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
            migrate_dir(&dir, mode == CaptureMode::Tokens)?;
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
            model: OnceLock::new(),
            clock,
            state: Mutex::new(CaptureState {
                lock_fd: Some(lock_fd),
                doc: None,
                last_write: 0.0,
                write_failed: false,
                spool_end: None,
                dropped: 0,
                stats,
            }),
        })
    }

    /// Bind one writer to one engine. Concurrent first completions must agree.
    pub fn bind_model(&self, model: CaptureModel) -> Result<(), CaptureErr> {
        let needs_counts = self.mode == CaptureMode::Counts || self.has_stats;
        if model.vocab_size == 0 || (needs_counts && model.vocab_size > MAX_COUNTS_VOCAB) {
            return Err(CaptureErr::value("invalid vocabulary size for draft capture"));
        }
        if self.model.get_or_init(|| model) != &model {
            return Err(CaptureErr::value("draft capture model changed"));
        }
        Ok(())
    }

    fn model(&self) -> CaptureModel {
        // Early calls may use the legacy fallback, but only bind_model may commit the engine identity.
        self.model.get().copied().unwrap_or_default()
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
        let path = day_file(&self.dir, "counts", &doc.day, doc.vocab);
        let day_start = day_start_epoch(&doc.day)?;
        st.last_write = (self.clock)();
        let result = write_day_file(&self.dir, &path, doc.to_dict(), day_start);
        st.write_failed = result.is_err();
        result
    }

    fn load_counts(&self, day: &str, vocab: u32) -> Result<CountsDoc, CaptureErr> {
        let path = day_file(&self.dir, "counts", day, vocab);
        let doc = load_day(&path, MAX_COUNTS_BYTES, |text| {
            let parsed = pyjson::loads(text).ok()?;
            CountsDoc::from_validated(&without_canary(&parsed), day, vocab)
        })?;
        Ok(doc.unwrap_or_else(|| CountsDoc::empty(day.to_string(), vocab)))
    }

    fn spool_bytes(&self) -> Result<u64, CaptureErr> {
        let mut total = 0u64;
        for entry in fs::read_dir(&self.dir).map_err(CaptureErr::io)? {
            let entry = entry.map_err(CaptureErr::io)?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("draft-tokens-") && name.ends_with(".bin") {
                total = total.saturating_add(entry.metadata().map_err(CaptureErr::io)?.len());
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
            out.write_all(&spool::legacy_header()).map_err(CaptureErr::io)?;
            io::copy(&mut f, out).map_err(CaptureErr::io)?;
            Ok(())
        })?;
        let start = day_start_epoch(day)?;
        utime_ns_nofollow(path, start, 0, start, 0)?;
        Ok(())
    }

    pub fn record_turn(
        &self,
        tools: bool,
        thinking: bool,
        prompt_ids: &[i64],
        output_ids: &[i64],
    ) -> Result<(), CaptureErr> {
        self.record_with_metadata(tools, thinking, prompt_ids, output_ids, TurnMetadata::default())
    }

    pub fn record_with_metadata(
        &self,
        tools: bool,
        thinking: bool,
        prompt_ids: &[i64],
        output_ids: &[i64],
        meta: TurnMetadata,
    ) -> Result<(), CaptureErr> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let model = self.model();
        check_ids(output_ids, model.vocab_size)?;
        if self.mode == CaptureMode::Tokens {
            check_ids(prompt_ids, model.vocab_size)?;
        }
        if st.lock_fd.is_none() {
            return Ok(());
        }
        let now = (self.clock)();
        let day = format_utc_day(now);
        let cls = turn_class(tools, thinking);
        if self.mode == CaptureMode::Tokens {
            let record = spool::Record { model, meta, class: class_index(cls), prompt: prompt_ids, output: output_ids };
            return self.write_spool(&mut st, &day, record);
        }
        if st.doc.as_ref().is_none_or(|doc| doc.day != day || doc.vocab != model.vocab_size) {
            // Keep the unsaved document. Never mix a new day or vocabulary into its counters.
            if st.write_failed && now - st.last_write < WRITE_SECONDS {
                st.dropped += 1;
                return Ok(());
            }
            self.flush_counts(&mut st)?;
            st.doc = Some(self.load_counts(&day, model.vocab_size)?);
        }
        let doc = st.doc.as_mut().expect("loaded above");
        let entry = doc.categories.entry(cls.to_string()).or_insert_with(|| CountsEntry::empty(model.vocab_size));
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
            let vocab = self.model().vocab_size;
            if s.defer_transition(&day, vocab, now) {
                st.dropped += 1;
                return Ok(());
            }
            s.set_vocab(&self.dir, now, vocab)?;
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

    fn record_trace(&self, turn: crate::service::CaptureTurn<'_>) -> Res<()> {
        self.bind_model(CaptureModel::for_service(turn.service)?)?;
        self.record_with_metadata(turn.tools, turn.thinking, turn.prompt_ids, turn.output_ids, turn.meta)?;
        Ok(())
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
fn migrate_dir(dir: &Path, recover_tokens: bool) -> Result<(), CaptureErr> {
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
            // A crash can leave a prefix of the initial private header. Never adopt a foreign marker.
            if head.len() < header.len() && header.starts_with(&head) {
                rewrite_preserving_times(dir, &path, |out| out.write_all(&header).map_err(CaptureErr::io))?;
                continue;
            }
            if recover_tokens && head == header {
                spool::recover_on_open(&path, &f, header.len() as u64)?;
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
                out.write_all(&spool::legacy_header()).map_err(CaptureErr::io)?;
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
