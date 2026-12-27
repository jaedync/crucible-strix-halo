//! Cross-thread backend state (`Shared`), watchdog diagnostics, pixel store adapters, and KV pool release queues.
use super::config::EngineConfig;
use super::submit::SubmitOptions;
use super::OUTPUT_TIMED_OUT;
use crate::error::ApiError;
use crate::request::Request;
use crate::sched::admission::{Admission, Reservation};
use crate::sched::clock::Clock;
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::job::{PixelFiles, SchedJob};
use crate::sched::lines::{self, int_of, LineSink, Trace};
use crate::sched::link::LinkObserver;
use crate::sched::slot_lru::SlotFinishReason;
use crate::sched::sync::{lock, BoundedQueue, Event};
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// One active slot captured before an engine command runs, readable by the watchdog without locking `Batch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveSlotDiag {
    pub engine_id: u64,
    pub client_request_id: Option<String>,
    pub phase: &'static str,
    pub prompt_tokens: i64,
    pub prefilled: i64,
    pub generated: i64,
    pub slot_context: i64,
    pub in_cmd: bool,
}

/// Lock-safe snapshot of the command currently blocked in the engine, stored inside `Watch`.
#[derive(Clone, Debug, PartialEq)]
pub struct InFlightSnapshot {
    pub op: String,
    pub started_at: f64,
    pub active: Vec<ActiveSlotDiag>,
}

const MAX_SILENCE_SLOTS: usize = 16;

fn sanitize_diag_token(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_control() && !c.is_whitespace() && *c != '[' && *c != ']')
        .take(64)
        .collect()
}

impl InFlightSnapshot {
    pub fn format(&self, now: f64) -> String {
        let elapsed = (now - self.started_at).max(0.0).floor() as i64;
        let op = sanitize_diag_token(&self.op);
        let mut slots = Vec::with_capacity(self.active.len().min(MAX_SILENCE_SLOTS));
        for slot in self.active.iter().take(MAX_SILENCE_SLOTS) {
            let mark = if slot.in_cmd { "*" } else { "" };
            let cid = slot
                .client_request_id
                .as_deref()
                .map(sanitize_diag_token)
                .filter(|c| !c.is_empty())
                .map(|c| format!(" cid={c}"))
                .unwrap_or_default();
            slots.push(format!(
                "id={}{mark}{cid} phase={} prompt={} prefilled={} gen={} ctx={}",
                slot.engine_id, slot.phase, slot.prompt_tokens, slot.prefilled, slot.generated, slot.slot_context
            ));
        }
        let extra = if self.active.len() > MAX_SILENCE_SLOTS {
            format!(" (+{} more)", self.active.len() - MAX_SILENCE_SLOTS)
        } else {
            String::new()
        };
        format!("op={op} elapsed={elapsed}s active=[{}]{extra}", slots.join("; "))
    }
}

/// The watchdog attributes (sd_notify.py reads them): last_event_at, awaiting, awaiting_since, the busy gaps.
#[derive(Clone, Debug, Default)]
pub struct Watch {
    pub last_event_at: f64,
    /// The last look at which a silent engine made disk progress (engine_wait.rs). 0.0: never.
    pub disk_progress_at: f64,
    pub awaiting: bool,
    pub awaiting_since: f64,
    pub measure_gaps: bool,
    pub largest_busy_gap: f64,
    pub in_flight: Option<InFlightSnapshot>,
}

/// The pixel files of image requests (server/pixel_files.py PixelStore).
pub trait PixelStore: Send + Sync {
    /// PixelStore.write(images): the files of one request.
    fn write(&self, images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>>;
    /// PixelStore.close(): remove the server's pixel directory.
    fn close(&self) {}
}

impl PixelFiles for crate::vision::pixel_files::PixelFiles {
    fn paths(&self) -> Vec<String> {
        self.path_strings()
    }
    fn remove(&self) {
        if let Err(error) = crate::vision::pixel_files::PixelFiles::remove(self) {
            eprintln!("crucible: failed to remove staged pixels: {error}");
        }
    }
    fn share(&self) -> Option<Box<dyn PixelFiles>> {
        Some(Box::new(crate::vision::pixel_files::PixelFiles::share(self)))
    }
}

impl PixelStore for crate::vision::pixel_files::PixelStore {
    fn write(&self, images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>> {
        let files = crate::vision::pixel_files::PixelStore::write(self, images).map_err(|e| match e {
            crate::vision::pixel_files::PixelError::Api(api) => SchedError::Api(api),
            crate::vision::pixel_files::PixelError::Io(io) => SchedError::from(io),
        })?;
        Ok(Box::new(files))
    }
    fn close(&self) {
        crate::vision::pixel_files::PixelStore::close(self);
    }
}

/// No pixel store: an image request is refused before it reaches the engine (for unit tests).
pub struct NoPixels;

impl PixelStore for NoPixels {
    fn write(&self, _images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>> {
        Err(SchedError::Api(ApiError::status("This server has no image support.", 400)))
    }
}

const ENGINE_STOPPED: &str = "The engine stopped.";
/// The most release calls that can wait at the same time.
pub const MAX_KV_POOL_RELEASES: usize = 8;

/// A queued KV segment release.
pub struct KvPoolRelease {
    pub target_segments: u32,
    pub reply: mpsc::SyncSender<Dict>,
    cancelled: Arc<AtomicBool>,
}

impl KvPoolRelease {
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// The caller's side of a KvPoolRelease. Its drop cancels a release that did not start.
pub struct KvPoolReleaseWaiter {
    pub reply: mpsc::Receiver<Dict>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for KvPoolReleaseWaiter {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

/// The state that the HTTP threads, the worker, the reader and the watchdog share (the EngineBackend attributes
/// that more than one thread reads).
pub struct Shared {
    pub(crate) muse_pieces: std::sync::OnceLock<crate::metrics_load::muse::Pieces>,
    pub(in crate::sched) pd: Option<Box<crate::sched::pd::Router>>,
    /// The EngineConfig; the start fills it from the ready event before any other thread reads it.
    pub config: std::sync::RwLock<EngineConfig>,
    pub closed: Event,
    pub fatal: Mutex<Option<String>>,
    /// self.jobs (queue.Queue(maxsize=64))
    pub jobs: BoundedQueue<Arc<SchedJob>>,
    /// Continuations of held jobs (append.rs). At most one for each slot.
    pub(in crate::sched) appends: Mutex<VecDeque<Arc<SchedJob>>>,
    /// self.owned_jobs under self.ownership_lock: id(job) -> job.
    pub owned: Mutex<IndexMap<usize, Arc<SchedJob>>>,
    pub admission: Mutex<Admission>,
    pub work_ready: Arc<Event>,
    pub trace: Trace,
    pub watch: Mutex<Watch>,
    /// The worker counts jobs that hold an engine slot, not idle slots kept for a continuation.
    pub active_count: AtomicUsize,
    /// From enqueue to forget, including jobs in the worker's private waiting list.
    /// Unlike owned.len(), this includes jobs that just sent a terminal event but still hold a slot.
    outstanding: AtomicUsize,
    /// The next request ID. The HTTP threads reserve from it, and the worker takes from it at an open.
    request_ids: AtomicU64,
    pub clock: Arc<dyn Clock>,
    pub sink: Arc<dyn LineSink>,
    pub pixels: Arc<dyn PixelStore>,
    /// Every job that submit made: the continue_job lookup of a JobRef (Python passes the object itself).
    pub made: Mutex<IndexMap<usize, std::sync::Weak<SchedJob>>>,
    /// Pending finish_reason notifications from HTTP handlers for size/heat-aware slot LRU heat tracking.
    pub slot_outcomes: Mutex<Vec<(u64, SlotFinishReason, f64)>>,
    /// Cached live unified KV pool snapshot for non-blocking GET /v1/crucible/kv-pool polling.
    pub kv_pool_cache: Mutex<Option<(f64, Dict)>>,
    pub kv_pool_requested: AtomicBool,
    pub kv_pool_ready: Arc<Event>,
    /// Completed engine-job counters for GET /metrics.
    pub prom: crate::metrics_prom::Counters,
    /// Waiting POST /v1/crucible/kv-pool/release calls, at most MAX_KV_POOL_RELEASES live ones.
    pub kv_pool_releases: Mutex<VecDeque<KvPoolRelease>>,
}

impl Shared {
    pub fn new(config: EngineConfig, clock: Arc<dyn Clock>, sink: Arc<dyn LineSink>) -> Shared {
        let now = clock.monotonic();
        // A single 1 Mi-token prompt must fit even when the queue is empty.
        // Keep the decimal-million budget for smaller contexts.
        let pending_limit = config.context.clamp(1_000_000, 1_048_576);
        Shared {
            muse_pieces: Default::default(),
            pd: None,
            config: std::sync::RwLock::new(config),
            closed: Event::new(),
            fatal: Mutex::new(None),
            jobs: BoundedQueue::new(64),
            appends: Mutex::new(VecDeque::new()),
            owned: Mutex::new(IndexMap::new()),
            admission: Mutex::new(Admission::new(pending_limit)),
            work_ready: Arc::new(Event::new()),
            trace: Trace::default(),
            watch: Mutex::new(Watch { last_event_at: now, ..Watch::default() }),
            active_count: AtomicUsize::new(0),
            outstanding: AtomicUsize::new(0),
            request_ids: AtomicU64::new(1),
            clock,
            sink,
            pixels: Arc::new(crate::vision::pixel_files::PixelStore::new(None, None)),
            made: Mutex::new(IndexMap::new()),
            slot_outcomes: Mutex::new(Vec::new()),
            kv_pool_cache: Mutex::new(None),
            kv_pool_requested: AtomicBool::new(false),
            kv_pool_ready: Arc::new(Event::new()),
            prom: crate::metrics_prom::Counters::default(),
            kv_pool_releases: Mutex::new(VecDeque::new()),
        }
    }

    /// Queue a KV segment release for the worker. A stopped worker drops the sender.
    pub fn request_kv_pool_release(&self, target_segments: u32) -> Result<KvPoolReleaseWaiter, ApiError> {
        let mut releases = lock(&self.kv_pool_releases);
        // close_jobs sets `closed` before it takes this lock, so no call can enter the queue after its clear.
        if self.closed.is_set() {
            return Err(ApiError::status(ENGINE_STOPPED, 503));
        }
        releases.retain(|release| !release.is_cancelled());
        if releases.len() >= MAX_KV_POOL_RELEASES {
            return Err(ApiError::status("Too many KV segment releases are waiting. Try again.", 503));
        }
        let (reply, waiter) = mpsc::sync_channel(1);
        let cancelled = Arc::new(AtomicBool::new(false));
        releases.push_back(KvPoolRelease { target_segments, reply, cancelled: cancelled.clone() });
        drop(releases);
        self.work_ready.set();
        Ok(KvPoolReleaseWaiter { reply: waiter, cancelled })
    }

    /// Queue a KV segment release and wait for its reply. A caller that gives up cancels a release that did not start.
    pub fn release_kv_pool(&self, target_segments: u32, timeout: std::time::Duration) -> Result<Dict, ApiError> {
        let waiter = self.request_kv_pool_release(target_segments)?;
        waiter.reply.recv_timeout(timeout).map_err(|error| {
            let text = match error {
                mpsc::RecvTimeoutError::Timeout => "The engine did not release KV segments in time. Try again.",
                mpsc::RecvTimeoutError::Disconnected => ENGINE_STOPPED,
            };
            ApiError::status(text, 503)
        })
    }

    pub fn push_slot_outcome(&self, session_key: u64, outcome: SlotFinishReason) {
        const MAX_PENDING_SLOT_OUTCOMES: usize = 1024;
        let now = self.clock.monotonic();
        let mut q = lock(&self.slot_outcomes);
        if q.len() >= MAX_PENDING_SLOT_OUTCOMES {
            q.remove(0);
        }
        q.push((session_key, outcome, now));
    }

    pub fn drain_slot_outcomes(&self) -> Vec<(u64, SlotFinishReason, f64)> {
        std::mem::take(&mut *lock(&self.slot_outcomes))
    }

    pub fn fatal(&self) -> Option<String> {
        lock(&self.fatal).clone()
    }

    /// The engine configuration (read lock).
    pub fn config(&self) -> std::sync::RwLockReadGuard<'_, EngineConfig> {
        self.config.read().unwrap_or_else(|e| e.into_inner())
    }

    /// The engine configuration (write lock; the start only).
    pub fn config_mut(&self) -> std::sync::RwLockWriteGuard<'_, EngineConfig> {
        self.config.write().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set_fatal(&self, text: &str) {
        *lock(&self.fatal) = Some(text.to_string());
    }

    pub fn emit(&self, line: &str) {
        self.sink.emit(line);
    }

    /// Take a request ID that no other request has: the next one, but not below least.
    pub(in crate::sched) fn claim_request_id(&self, least: u64) -> u64 {
        self.request_ids.fetch_max(least, Ordering::Relaxed);
        self.request_ids.fetch_add(1, Ordering::Relaxed)
    }

    pub fn request_load(&self) -> (usize, usize) {
        let active = self.active_count.load(Ordering::Relaxed);
        let total = self.outstanding.load(Ordering::Relaxed);
        // A slot can finish between the two reads. Never report a negative queue depth.
        (active.min(total), total.saturating_sub(active))
    }

    /// pending_tokens (under the admission lock)
    pub fn pending_tokens(&self) -> i64 {
        lock(&self.admission).pending
    }

    pub fn add_pending(&self, tokens: i64) {
        lock(&self.admission).pending += tokens;
    }

    /// server/backend.py: _note_event. While the worker waits for the engine, the silence since the last line (or
    /// since the wait began) is a busy gap; a new largest one of 1 s or more is logged.
    pub(crate) fn note_event_line_at(&self, now: f64) -> Option<String> {
        let mut w = lock(&self.watch);
        let mut line = None;
        if w.measure_gaps && w.awaiting {
            let gap = now - w.last_event_at.max(w.awaiting_since);
            if gap >= 1.0 && (gap * 10.0).round() > (w.largest_busy_gap * 10.0).round() {
                w.largest_busy_gap = gap;
                line = Some(match w.in_flight.as_ref().map(|snap| snap.format(now)) {
                    Some(detail) => format!("watchdog: largest busy engine gap {gap:.1} s ({detail})"),
                    None => format!("watchdog: largest busy engine gap {gap:.1} s"),
                });
            }
        }
        w.last_event_at = now;
        line
    }

    pub fn note_event_at(&self, now: f64) {
        if let Some(line) = self.note_event_line_at(now) {
            eprintln!("{line}");
        }
    }

    /// Format the currently blocked engine command and active slots without taking the scheduler mutex.
    pub fn silence_detail(&self, now: f64) -> Option<String> {
        lock(&self.watch).in_flight.as_ref().map(|snap| snap.format(now))
    }

    /// The job that submit made for this JobRef (Python passes the Job object itself to continue_job).
    pub fn find_job(&self, job: &crate::traits::JobRef) -> Option<Arc<SchedJob>> {
        let key = Arc::as_ptr(job) as *const () as usize;
        lock(&self.made).get(&key).and_then(std::sync::Weak::upgrade)
    }

    /// Own a job that the queue function accepts. A refused job loses its pixel files.
    pub(in crate::sched) fn own(&self, job: &Arc<SchedJob>, queue: impl FnOnce() -> bool) -> SchedResult<()> {
        // The worker can take the siblings as soon as the queue has the job.
        let jobs = crate::sched::fork::group(job);
        let mut owned = lock(&self.owned);
        let refusal = if self.closed.is_set() || self.fatal().is_some() {
            Some("The engine is not available. Check its stderr log.")
        } else if !queue() {
            Some("The request queue is full. Try again later.")
        } else {
            None
        };
        if let Some(text) = refusal {
            crate::sched::fork::remove_pixels(job);
            return Err(SchedError::Api(ApiError::status(text, 503)));
        }
        for job in &jobs {
            owned.insert(job.key(), job.clone());
        }
        self.outstanding.fetch_add(jobs.len(), Ordering::Relaxed);
        drop(owned);
        for job in &jobs {
            self.remember(job);
        }
        Ok(())
    }

    fn remember(&self, job: &Arc<SchedJob>) {
        let mut made = lock(&self.made);
        made.retain(|_, weak| weak.strong_count() > 0);
        made.insert(Arc::as_ptr(job) as *const () as usize, Arc::downgrade(job));
    }

    /// server/backend.py: _forget_job (base). The engine has finished with this job: its pixel files go now.
    pub fn forget_job(&self, job: &Arc<SchedJob>) {
        {
            let mut owned = lock(&self.owned);
            owned.shift_remove(&job.key());
            // All writers hold the ownership lock. Shutdown can reset the count before the final forget.
            self.outstanding.store(self.outstanding.load(Ordering::Relaxed).saturating_sub(1), Ordering::Relaxed);
        }
        job.show_ended();
        if let Some(pixels) = &job.pixels {
            pixels.remove();
        }
    }

    /// server/backend.py: _try_deliver. Publication and shutdown share one lock, so no token follows a shutdown
    /// error. False when the client queue is full.
    pub fn try_deliver(&self, job: &Arc<SchedJob>, event: Value) -> bool {
        let mut owned = lock(&self.owned);
        let terminal = matches!(event.get("event").and_then(Value::as_str), Some("done" | "error"));
        if !self.closed.is_set() && !job.is_cancelled() && job.events.put_nowait(event).is_err() {
            return false;
        }
        if terminal {
            owned.shift_remove(&job.key());
        }
        true
    }

    /// server/backend.py: _stop_output. End a stalled client's output with a terminal error.
    pub fn stop_output(&self, job: &Arc<SchedJob>) {
        let mut owned = lock(&self.owned);
        job.cancel_job();
        job.events.drain();
        let _room = job.events.put_nowait(error_event(OUTPUT_TIMED_OUT));
        owned.shift_remove(&job.key());
    }

    /// server/backend.py: EngineBackend._deliver (the serial worker): wait up to OUTPUT_TIMEOUT_SECONDS for room.
    pub fn deliver_waiting(&self, job: &Arc<SchedJob>, event: Value) {
        let timeout = self.config().output_timeout_seconds;
        let deadline = self.clock.monotonic() + timeout;
        while !self.try_deliver(job, event.clone()) {
            if self.clock.monotonic() >= deadline {
                self.stop_output(job);
                return;
            }
            self.closed.wait(0.1);
        }
    }

    /// The first half of EngineBackend.close(): every owned job gets its terminal error, and the queue empties.
    pub fn close_jobs(&self) {
        let mut owned = lock(&self.owned);
        self.closed.set();
        lock(&self.kv_pool_releases).clear();
        self.work_ready.set();
        let text = self.fatal().unwrap_or_else(|| "The engine was stopped. Retry the request.".into());
        for job in owned.values() {
            let mut error = error_event(&text);
            // A full consumer queue must not prevent its terminal shutdown event.
            while let Err(back) = job.events.put_nowait(error) {
                error = back;
                job.events.get_nowait();
            }
            job.cancel_job();
        }
        owned.clear();
        self.outstanding.store(0, Ordering::Relaxed);
        self.jobs.drain();
        lock(&self.appends).clear();
    }

    pub(crate) fn init_muse_accounting(&self, decode: &dyn Fn(i64) -> String) {
        use crucible_chat::muse_glimmer::{EOM_TOKEN_ID, EOT_TOKEN_ID, MESSAGE_TOKEN_ID};
        // Both native backends set these via family_markers before accepting jobs.
        let (markers, vocab) = {
            let config = self.config();
            (config.markers, config.model.vocab)
        };
        if markers == [EOM_TOKEN_ID, MESSAGE_TOKEN_ID, EOT_TOKEN_ID].map(i64::from) {
            self.muse_pieces.get_or_init(|| crate::metrics_load::muse::Pieces::new(vocab, decode));
        }
    }

    /// server/backend.py: _stamp. Server timestamps for every turn, and one crucible_turn line when it ends.
    pub fn stamp(&self, job: &Arc<SchedJob>, event: Value) -> Value {
        let t = self.clock.now();
        let Value::Dict(mut event) = event else { return event };
        let kind = event.get("event").and_then(Value::as_str);
        let mut turn = lock(&job.turn);
        let enabled = turn.get("enabled").is_some_and(Value::truthy);
        match kind {
            Some("token") => {
                job.show_decoding();
                if turn.get("t_first_token").is_none_or(Value::is_null) {
                    turn.insert("t_first_token".into(), Value::Float(t));
                    if let Some(start) = int_of(turn.get("optional_think_start")) {
                        if int_of(event.get("id")) != Some(start) {
                            turn.insert("think_open".into(), Value::Bool(false));
                        }
                    }
                }
                if let Some(id) = int_of(event.get("id")) {
                    if let (Some(counter), Some(pieces)) = (&job.muse, self.muse_pieces.get()) {
                        lock(counter).token(&mut turn, id, pieces);
                    } else if let Some((ref start_seq, ref end_seq)) = job.tool_seqs {
                        let mut matched = lock(&job.tool_match);
                        lines::count_token_seqs(&mut turn, id, job.markers[0], start_seq, end_seq, &mut matched);
                    } else {
                        lines::count_token(&mut turn, id, job.markers);
                    }
                }
                job.note_confidence(&mut turn, &event);
                lines::note_token(&mut turn, &event);
                if enabled {
                    event.insert("crucible_t".into(), Value::Float(t));
                }
            }
            Some("done") => {
                turn.insert("t_done".into(), Value::Float(t));
                if event.contains_key("draft_tally") {
                    turn.insert("draft_event".into(), Value::Dict(event.clone()));
                }
                // A sink may read the completed turn. Release its mutex before formatting or I/O.
                let snapshot = turn.clone();
                drop(turn);
                let turn = snapshot;
                let summary = lines::finalize(&turn, &event);
                if turn.get("log").is_none_or(Value::truthy) {
                    let draft = lines::draft_fields(&[(Some(&turn), Some(&event))]);
                    let load = lines::load_fields(&[&turn]);
                    let text = lines::turn_line(summary.as_ref(), &event, draft.as_ref(), Some(&load));
                    let active = self.active_count.load(Ordering::Relaxed) as i64;
                    if let Some(decode) = lines::final_decode_or_progress(&text, &turn, active) {
                        job.turn_set("decode_final", Value::Bool(true));
                        self.emit(&decode);
                    }
                    self.emit(&text);
                }
                for line in lines::rope_done_lines(&turn, &event) {
                    self.emit(&line);
                }
                if enabled {
                    event.insert("crucible_metrics".into(), summary.map(Value::Dict).unwrap_or(Value::Null));
                }
                self.prom.note_done(&event);
            }
            _ => {}
        }
        Value::Dict(event)
    }
}

impl LinkObserver for Shared {
    fn note_event(&self) {
        self.note_event_at(self.clock.monotonic());
    }
    fn is_closed(&self) -> bool {
        self.closed.is_set()
    }
    fn set_fatal(&self, text: &str) {
        Shared::set_fatal(self, text);
    }
    fn set_fatal_if_unset(&self, text: &str) {
        lock(&self.fatal).get_or_insert_with(|| text.to_string());
    }
}

/// dict(event="error", error=text)
pub fn error_event(text: &str) -> Value {
    Value::Dict(crate::dict! {"event" => "error", "error" => text})
}

/// server/backend.py: the end of EngineBackend.submit: queue the job and own it, or refuse with 503.
pub(in crate::sched) fn enqueue(shared: &Shared, job: &Arc<SchedJob>, reservation: Option<Reservation<'_>>) -> SchedResult<()> {
    let publish = || shared.own(job, || shared.jobs.put_nowait(job.clone()).is_ok());
    match reservation {
        Some(slot) => slot.publish(publish),
        None => publish(),
    }
}

/// batch_submit on a Shared without an engine (the unit tests of the admission checks).
pub fn batch_submit_for_test(shared: &Shared, ids: &[i64], request: &Request) -> SchedResult<Arc<SchedJob>> {
    crate::sched::batch_backend::batch_submit(shared, ids, request, &SubmitOptions::new())
}
