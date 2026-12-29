//! Safe wrappers over the Crucible engine C ABI (engine/ffi/crucible_c_api.h).
//!
//! - [Engine] and [Session] are neither Send nor Sync: the thread that loads the engine owns it and its session, as
//!   the C ABI requires (the HIP device state belongs to that thread). A server runs them on one dedicated thread.
//! - A [Session] borrows its [Engine], so the engine outlives it. The C ABI allows one session per engine.
//! - Every call returns the events of that call in order. A failed call returns an [Error] with the C status and
//!   message; [Status::Poisoned] means the session state is uncertain: drop the session. [Status::Device] (a HIP
//!   failure) poisons the session and its engine: drop both and load again. [Status::Config] is a bad CRUCIBLE_*
//!   environment switch. Neither ends the process.
//! - [ServeLine] runs the whole batch-v1 loop of "crucible serve CKPT --streams N" in process (the serve line).
//!
//! Without the `engine` feature this crate links the CPU fake engine (engine/ffi/fake_backend.h) and the serve-line
//! relay to a child process (engine/ffi/serve_relay.cc).

pub mod plugin;
pub mod sys;

pub use plugin::{EnginePlugin, PluginServeLine};

use std::any::Any;
use std::ffi::{c_char, c_void};
#[cfg(any(feature = "static-fake", feature = "engine"))]
use std::ffi::{CStr, CString};
use std::fmt;
#[cfg(any(feature = "static-fake", feature = "engine"))]
use std::marker::PhantomData;
use std::panic::{self, AssertUnwindSafe};
use std::ptr::{self, NonNull};
use std::sync::atomic::{AtomicBool, Ordering};

/// The status of a failed call (the negative crucible_status_t values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    InvalidArgument,
    Abi,
    WrongThread,
    Reentrant,
    Busy,
    Refused,
    Poisoned,
    OutOfMemory,
    Engine,
    Unknown,
    /// A HIP runtime failure; the session and its engine are poisoned.
    Device,
    /// An invalid CRUCIBLE_* environment switch.
    Config,
    /// A code that this crate does not know (a newer library).
    Other(i32),
}

impl Status {
    pub fn from_code(code: i32) -> Status {
        match code {
            sys::CRUCIBLE_E_INVALID_ARGUMENT => Status::InvalidArgument,
            sys::CRUCIBLE_E_ABI => Status::Abi,
            sys::CRUCIBLE_E_WRONG_THREAD => Status::WrongThread,
            sys::CRUCIBLE_E_REENTRANT => Status::Reentrant,
            sys::CRUCIBLE_E_BUSY => Status::Busy,
            sys::CRUCIBLE_E_REFUSED => Status::Refused,
            sys::CRUCIBLE_E_POISONED => Status::Poisoned,
            sys::CRUCIBLE_E_OUT_OF_MEMORY => Status::OutOfMemory,
            sys::CRUCIBLE_E_ENGINE => Status::Engine,
            sys::CRUCIBLE_E_UNKNOWN => Status::Unknown,
            sys::CRUCIBLE_E_DEVICE => Status::Device,
            sys::CRUCIBLE_E_CONFIG => Status::Config,
            other => Status::Other(other),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    pub status: Status,
    pub code: i32,
    pub message: String,
}

impl Error {
    fn local(status: Status, code: i32, message: &str) -> Error {
        Error { status, code, message: message.to_owned() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "crucible engine error {} ({:?}): {}", self.code, self.status, self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

const MAX_LAST_ERROR_BYTES: usize = 1 << 20;

/// Reads a C ABI `crucible_last_error` message, clamping the allocation to 1 MiB and stopping at the first NUL byte.
pub(crate) fn read_last_error(query: sys::crucible_last_error_fn) -> String {
    // SAFETY: a NULL buffer with capacity 0 only asks for the length without writing.
    let reported = unsafe { query(ptr::null_mut(), 0) };
    let len = reported.min(MAX_LAST_ERROR_BYTES);
    let cap = len.checked_add(1).unwrap_or(MAX_LAST_ERROR_BYTES);
    let mut buf = vec![0u8; cap];
    // SAFETY: buf holds `cap` writable bytes; the C side writes at most `cap` bytes including the NUL.
    unsafe { query(buf.as_mut_ptr().cast::<c_char>(), buf.len()) };
    if let Some(last) = buf.last_mut() {
        *last = 0;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(len).min(len);
    buf.truncate(end);
    String::from_utf8_lossy(&buf).into_owned()
}

/// The message of this thread's last failed C call.
#[cfg(any(feature = "static-fake", feature = "engine"))]
pub fn last_error() -> String {
    read_last_error(sys::crucible_last_error)
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
fn check(code: i32) -> Result<()> {
    if code == sys::CRUCIBLE_OK {
        Ok(())
    } else {
        Err(Error { status: Status::from_code(code), code, message: last_error() })
    }
}

fn struct_size<T>() -> u32 {
    std::mem::size_of::<T>() as u32
}

/// Rows of a prefill command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillRows {
    /// The engine picks the GEMM prefill rows.
    Auto,
    /// Small-row prefill.
    Small,
    Rows(i32),
}

#[derive(Clone, Debug)]
pub struct LoadConfig {
    pub checkpoint: String,
    pub context: i32,
    pub prefill_rows: PrefillRows,
    /// None: the engine's default MTP window.
    pub mtp_window: Option<i32>,
}

impl LoadConfig {
    pub fn new(checkpoint: impl Into<String>, context: i32) -> LoadConfig {
        LoadConfig { checkpoint: checkpoint.into(), context, prefill_rows: PrefillRows::Auto, mtp_window: None }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineInfo {
    pub abi_version: u32,
    pub vocab: i32,
    pub context: i32,
    pub prefill_rows: i32,
    pub eos: i32,
    pub layers: i32,
    pub hidden: i32,
    pub is_fake: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionConfig {
    pub slots: i32,
    /// Must be 0 in ABI version 1.
    pub cache_mib: i32,
    /// Fit slots and context to the free memory, as serve does.
    pub fit: bool,
}

impl SessionConfig {
    pub fn new(slots: i32) -> SessionConfig {
        SessionConfig { slots, cache_mib: 0, fit: false }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionInfo {
    pub slots: i32,
    pub context: i32,
    pub pass_rows: i32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    /// The engine's stop IDs (EOS and the end-of-turn ID).
    Default,
    /// Exactly these IDs; an empty list runs to max_tokens.
    List(Vec<i32>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f64,
    pub top_k: i32,
    pub top_p: f64,
    pub min_p: f64,
    pub seed: u64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
}

impl Default for Sampling {
    fn default() -> Sampling {
        Sampling {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct OpenRequest {
    pub ids: Vec<i32>,
    pub max_tokens: i32,
    /// Draft depth 0..7; 0 is plain decode.
    pub spec: i32,
    pub stop: Stop,
    pub sampling: Sampling,
}

impl OpenRequest {
    /// A greedy plain request with no stop IDs (it runs to max_tokens), as `crucible gen --spec 0`.
    pub fn greedy(ids: Vec<i32>, max_tokens: i32) -> OpenRequest {
        OpenRequest { ids, max_tokens, spec: 0, stop: Stop::List(Vec::new()), sampling: Sampling::default() }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftStats {
    pub proposed: i64,
    pub accepted: i64,
    pub steps: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Opened {
        request_id: u64,
        slot_generation: u64,
        slot_context: i32,
        cached_tokens: u64,
    },
    Token {
        request_id: u64,
        slot_generation: u64,
        token: i32,
    },
    Done {
        request_id: u64,
        slot_generation: u64,
        /// True: a stop ID ended the request; false: max_tokens.
        stopped: bool,
        prompt_tokens: u64,
        completion_tokens: u64,
        cached_tokens: u64,
        slot_context: i32,
        prefill_seconds: f64,
        decode_seconds: f64,
        draft: Option<DraftStats>,
    },
    /// Only this request ended; its slot is free.
    Error {
        request_id: u64,
        slot_generation: u64,
        message: String,
    },
    /// Interleaved prefill: the end of one verify pass's events.
    PartEnd,
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Event {
    /// Converts a C event; None for a kind this crate does not know.
    fn from_c(e: &sys::crucible_event_t) -> Option<Event> {
        let (request_id, slot_generation) = (e.request_id, e.slot_generation);
        Some(match e.kind {
            sys::CRUCIBLE_EVENT_OPENED => Event::Opened {
                request_id,
                slot_generation,
                slot_context: e.slot_context,
                cached_tokens: e.cached_tokens,
            },
            sys::CRUCIBLE_EVENT_TOKEN => Event::Token { request_id, slot_generation, token: e.token },
            sys::CRUCIBLE_EVENT_DONE => Event::Done {
                request_id,
                slot_generation,
                stopped: e.stopped != 0,
                prompt_tokens: e.prompt_tokens,
                completion_tokens: e.completion_tokens,
                cached_tokens: e.cached_tokens,
                slot_context: e.slot_context,
                prefill_seconds: e.prefill_seconds,
                decode_seconds: e.decode_seconds,
                draft: (e.has_draft != 0).then_some(DraftStats {
                    proposed: e.draft_proposed,
                    accepted: e.draft_accepted,
                    steps: e.draft_steps,
                }),
            },
            sys::CRUCIBLE_EVENT_ERROR => {
                let message = if e.message.is_null() {
                    String::new()
                } else {
                    // SAFETY: the C ABI keeps a non-NULL message a valid NUL-terminated string during the callback.
                    unsafe { CStr::from_ptr(e.message) }.to_string_lossy().into_owned()
                };
                Event::Error { request_id, slot_generation, message }
            }
            sys::CRUCIBLE_EVENT_PART_END => Event::PartEnd,
            _ => return None,
        })
    }
}

/// Collects the events of one call. A panic inside the callback stops at the C boundary and resumes after the call.
#[cfg(any(feature = "static-fake", feature = "engine"))]
#[derive(Default)]
struct Sink {
    events: Vec<Event>,
    unknown_kind: Option<i32>,
    abi_error: Option<&'static str>,
    panic: Option<Box<dyn Any + Send>>,
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
unsafe extern "C" fn on_event(event: *const sys::crucible_event_t, user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    // SAFETY: user_data is the &mut Sink of the running call (Sink::call); no other reference to it exists meanwhile.
    let sink = unsafe { &mut *user_data.cast::<Sink>() };
    if sink.panic.is_some() || sink.abi_error.is_some() {
        return;
    }
    if event.is_null() {
        sink.abi_error = Some("event callback passed NULL event");
        return;
    }
    // SAFETY: `event` is non-NULL; reading only the leading `struct_size` via `read_unaligned` validates size before
    // assuming full alignment or creating a reference to `crucible_event_t`.
    let event_size = unsafe { ptr::addr_of!((*event).struct_size).read_unaligned() } as usize;
    if event_size < std::mem::size_of::<sys::crucible_event_t>() {
        sink.abi_error = Some("event callback passed truncated crucible_event_t");
        return;
    }
    if !(event as usize).is_multiple_of(std::mem::align_of::<sys::crucible_event_t>()) {
        sink.abi_error = Some("event callback passed misaligned event pointer");
        return;
    }
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `event` is non-NULL, properly aligned, and covers at least `sizeof(crucible_event_t)` for this call.
        let event = unsafe { &*event };
        match Event::from_c(event) {
            Some(converted) => sink.events.push(converted),
            None => {
                sink.unknown_kind.get_or_insert(event.kind);
            }
        }
    }));
    if let Err(payload) = result {
        sink.panic.get_or_insert(payload);
    }
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Sink {
    fn call(f: impl FnOnce(sys::crucible_event_cb, *mut c_void) -> i32) -> Result<Vec<Event>> {
        let mut sink = Sink::default();
        let code = f(Some(on_event), (&mut sink as *mut Sink).cast::<c_void>());
        if let Some(payload) = sink.panic {
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = sink.abi_error {
            return Err(Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err));
        }
        check(code)?;
        if let Some(kind) = sink.unknown_kind {
            return Err(Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, &format!("unknown event kind {kind}")));
        }
        Ok(sink.events)
    }
}

/// A loaded engine. Dropping it frees the engine (its session is gone first: the session borrows it).
#[cfg(any(feature = "static-fake", feature = "engine"))]
pub struct Engine {
    raw: NonNull<sys::crucible_engine_t>,
    _not_send: PhantomData<*mut ()>,
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Engine {
    pub fn load(config: &LoadConfig) -> Result<Engine> {
        // SAFETY: a plain function with no arguments.
        let version = unsafe { sys::crucible_abi_version() };
        if version != sys::CRUCIBLE_ABI_VERSION {
            return Err(Error::local(
                Status::Abi,
                sys::CRUCIBLE_E_ABI,
                &format!("the engine library has ABI version {version}, this crate {}", sys::CRUCIBLE_ABI_VERSION),
            ));
        }
        let checkpoint = CString::new(config.checkpoint.as_str()).map_err(|_| {
            Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, "checkpoint path holds a NUL byte")
        })?;
        let cfg = sys::crucible_load_cfg_t {
            struct_size: struct_size::<sys::crucible_load_cfg_t>(),
            checkpoint: checkpoint.as_ptr(),
            context: config.context,
            prefill_rows: match config.prefill_rows {
                PrefillRows::Auto => -1,
                PrefillRows::Small => 0,
                PrefillRows::Rows(rows) => rows,
            },
            mtp_window: config.mtp_window.unwrap_or(-1),
            reserved: 0,
        };
        let mut raw = ptr::null_mut();
        // SAFETY: cfg and checkpoint live across the call; raw is a valid out pointer.
        check(unsafe { sys::crucible_engine_load(&cfg, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| {
            Error::local(Status::Unknown, sys::CRUCIBLE_E_UNKNOWN, "engine load returned OK and no engine")
        })?;
        Ok(Engine { raw, _not_send: PhantomData })
    }

    /// The raw handle, for tests of the C ABI itself. The engine keeps ownership.
    pub fn as_ptr(&self) -> *mut sys::crucible_engine_t {
        self.raw.as_ptr()
    }

    pub fn info(&self) -> Result<EngineInfo> {
        let mut out = sys::crucible_engine_info_t {
            struct_size: struct_size::<sys::crucible_engine_info_t>(),
            ..Default::default()
        };
        // SAFETY: a live engine handle and a valid out struct.
        check(unsafe { sys::crucible_engine_get_info(self.raw.as_ptr(), &mut out) })?;
        Ok(EngineInfo {
            abi_version: out.abi_version,
            vocab: out.vocab,
            context: out.context,
            prefill_rows: out.prefill_rows,
            eos: out.eos,
            layers: out.layers,
            hidden: out.hidden,
            is_fake: out.is_fake != 0,
        })
    }

    /// Copies logit rows [first_row, first_row + rows) of the last forward pass into dst (rows * vocab floats).
    pub fn copy_logits(&self, first_row: i32, rows: i32, dst: &mut [f32]) -> Result<()> {
        let dst_ptr = if dst.is_empty() { ptr::null_mut() } else { dst.as_mut_ptr() };
        // SAFETY: dst is valid for dst.len() floats (or NULL when empty); the C side checks the length before writing.
        check(unsafe { sys::crucible_engine_copy_logits(self.raw.as_ptr(), first_row, rows, dst_ptr, dst.len()) })
    }

    pub fn session(&self, config: &SessionConfig) -> Result<Session<'_>> {
        let cfg = sys::crucible_session_cfg_t {
            struct_size: struct_size::<sys::crucible_session_cfg_t>(),
            slots: config.slots,
            cache_mib: config.cache_mib,
            fit: i32::from(config.fit),
        };
        let mut raw = ptr::null_mut();
        // SAFETY: a live engine handle, a valid cfg and out pointer.
        check(unsafe { sys::crucible_session_create(self.raw.as_ptr(), &cfg, &mut raw) })?;
        let raw = NonNull::new(raw).ok_or_else(|| {
            Error::local(Status::Unknown, sys::CRUCIBLE_E_UNKNOWN, "session create returned OK and no session")
        })?;
        Ok(Session { raw, _engine: PhantomData })
    }
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the handle is live and owned; no session exists (a session borrows the engine), and the engine never
        // left its thread (Engine is not Send), so the free cannot fail.
        let code = unsafe { sys::crucible_engine_free(self.raw.as_ptr()) };
        // CRUCIBLE_E_DEVICE: a HIP failure during the free (printed on stderr); the handle is freed all the same.
        debug_assert!(
            code == sys::CRUCIBLE_OK || code == sys::CRUCIBLE_E_DEVICE,
            "crucible_engine_free: {}",
            last_error()
        );
    }
}

/// A batch session over an engine (BatchSession<Engine> in the real library).
#[cfg(any(feature = "static-fake", feature = "engine"))]
pub struct Session<'e> {
    raw: NonNull<sys::crucible_session_t>,
    _engine: PhantomData<&'e Engine>,
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Session<'_> {
    pub fn info(&self) -> Result<SessionInfo> {
        let mut out = sys::crucible_session_info_t {
            struct_size: struct_size::<sys::crucible_session_info_t>(),
            ..Default::default()
        };
        // SAFETY: a live session handle and a valid out struct.
        check(unsafe { sys::crucible_session_get_info(self.raw.as_ptr(), &mut out) })?;
        Ok(SessionInfo { slots: out.slots, context: out.context, pass_rows: out.pass_rows })
    }

    /// Admits a request; request_id must be positive and not active.
    pub fn open(&mut self, request_id: u64, request: &OpenRequest) -> Result<Vec<Event>> {
        let (stop_mode, stop_ids): (i32, &[i32]) = match &request.stop {
            Stop::Default => (sys::CRUCIBLE_STOP_DEFAULT, &[]),
            Stop::List(ids) => (sys::CRUCIBLE_STOP_LIST, ids.as_slice()),
        };
        let s = &request.sampling;
        let req = sys::crucible_open_req_t {
            struct_size: struct_size::<sys::crucible_open_req_t>(),
            ids: if request.ids.is_empty() { ptr::null() } else { request.ids.as_ptr() },
            n_ids: request.ids.len(),
            max_tokens: request.max_tokens,
            spec: request.spec,
            stop_mode,
            stop_ids: if stop_ids.is_empty() { ptr::null() } else { stop_ids.as_ptr() },
            n_stop_ids: stop_ids.len(),
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
            seed: s.seed,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            repetition_penalty: s.repetition_penalty,
        };
        let raw = self.raw.as_ptr();
        // SAFETY: req and the slices it points to live across the call; the sink pointer is valid during it.
        Sink::call(|cb, user| unsafe { sys::crucible_session_open(raw, request_id, &req, cb, user) })
    }

    /// One prefill chunk of a request that waits for prefill.
    pub fn prefill(&mut self, request_id: u64) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        // SAFETY: no decoders (NULL, 0); the sink pointer is valid during the call.
        Sink::call(|cb, user| unsafe { sys::crucible_session_prefill(raw, request_id, ptr::null(), 0, 0, cb, user) })
    }

    /// One prefill chunk with verify passes for `decoders` every `every` layers; each pass's events end with
    /// [Event::PartEnd].
    pub fn prefill_interleaved(&mut self, request_id: u64, decoders: &[u64], every: i32) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        // An empty slice has a dangling, non-NULL pointer; the ABI takes NULL with a count of 0.
        let ptr = if decoders.is_empty() { ptr::null() } else { decoders.as_ptr() };
        // SAFETY: decoders lives across the call; the sink pointer is valid during it.
        Sink::call(|cb, user| unsafe {
            sys::crucible_session_prefill(raw, request_id, ptr, decoders.len(), every, cb, user)
        })
    }

    /// Multi-slot short-prefill batch over 1..16 unique active prefilling requests.
    pub fn prefill_batch(&mut self, request_ids: &[u64]) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        let ptr = if request_ids.is_empty() { ptr::null() } else { request_ids.as_ptr() };
        // SAFETY: request_ids lives across the call; the sink pointer is valid during it.
        Sink::call(|cb, user| unsafe {
            sys::crucible_session_prefill_batch(raw, ptr, request_ids.len(), cb, user)
        })
    }

    /// One batched plain decode step.
    pub fn step(&mut self, request_ids: &[u64]) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        let ptr = if request_ids.is_empty() { ptr::null() } else { request_ids.as_ptr() };
        // SAFETY: request_ids lives across the call (NULL when empty); the sink pointer is valid during it.
        Sink::call(|cb, user| unsafe { sys::crucible_session_step(raw, ptr, request_ids.len(), cb, user) })
    }

    /// One packed speculative verify pass.
    pub fn verify_step(&mut self, request_ids: &[u64]) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        let ptr = if request_ids.is_empty() { ptr::null() } else { request_ids.as_ptr() };
        // SAFETY: request_ids lives across the call (NULL when empty); the sink pointer is valid during it.
        Sink::call(|cb, user| unsafe { sys::crucible_session_verify_step(raw, ptr, request_ids.len(), cb, user) })
    }

    /// One draft-and-verify step of one speculative request.
    pub fn spec_step(&mut self, request_id: u64) -> Result<Vec<Event>> {
        let raw = self.raw.as_ptr();
        // SAFETY: the sink pointer is valid during the call.
        Sink::call(|cb, user| unsafe { sys::crucible_session_spec_step(raw, request_id, cb, user) })
    }

    /// Runs the deferred end of a published prompt now.
    pub fn settle(&mut self) -> Result<()> {
        // SAFETY: a live session handle.
        check(unsafe { sys::crucible_session_settle(self.raw.as_ptr()) })
    }

    /// Frees the request's slot; a request that is not active is a no-op.
    pub fn close(&mut self, request_id: u64) -> Result<()> {
        // SAFETY: a live session handle.
        check(unsafe { sys::crucible_session_close(self.raw.as_ptr(), request_id) })
    }
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Drop for Session<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is live and owned, on the engine's thread (Session is not Send).
        let code = unsafe { sys::crucible_session_free(self.raw.as_ptr()) };
        // CRUCIBLE_E_DEVICE: a HIP failure during the free (printed on stderr); the handle is freed all the same.
        debug_assert!(
            code == sys::CRUCIBLE_OK || code == sys::CRUCIBLE_E_DEVICE,
            "crucible_session_free: {}",
            last_error()
        );
    }
}

/// The CLI arguments of a serve line: "crucible serve CHECKPOINT ARGS...". `args` must hold "--streams".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeConfig {
    pub checkpoint: String,
    pub args: Vec<String>,
}

impl ServeConfig {
    pub fn new<I, S>(checkpoint: impl Into<String>, args: I) -> ServeConfig
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        ServeConfig { checkpoint: checkpoint.into(), args: args.into_iter().map(Into::into).collect() }
    }
}

/// The end of a serve line that failed: the C status and message, and the exit status that the CLI process would have
/// had (1: a poisoned session or an engine failure, 2: a bad option or switch, 4: admission refused).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServeExit {
    pub error: Error,
    pub exit_status: i32,
}

impl fmt::Display for ServeExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} (exit status {})", self.error, self.exit_status)
    }
}

impl std::error::Error for ServeExit {}

/// The host's line sink of a serve line.
type LineSink = Box<dyn FnMut(&[u8])>;

/// Lifecycle of the raw C serve handle owned by [`ServeLine`] and [`PluginServeLine`].
pub(crate) enum ServeHandle {
    /// Live handle owned by this wrapper; `Drop` invokes `serve_stop` once.
    Live(NonNull<sys::crucible_serve_t>),
    /// C returned a status where the handle may still be live (`REENTRANT`, `WRONG_THREAD`, or `OUT_OF_MEMORY`);
    /// do not retry `serve_stop`, and keep `LineState` (and `EnginePlugin`) retained.
    Retained,
    /// C freed the handle (or never returned one); safe to reclaim `LineState` via `Box::from_raw`.
    Freed,
}

pub(crate) fn stop_keeps_handle(code: i32) -> bool {
    code == sys::CRUCIBLE_E_REENTRANT
        || code == sys::CRUCIBLE_E_WRONG_THREAD
        || code == sys::CRUCIBLE_E_OUT_OF_MEMORY
}

/// The sink of a serve line, any panic that stopped at the C boundary, and any callback ABI violation.
///
/// Owned behind a raw pointer (`Box::into_raw`) so `&mut ServeLine` / `&mut PluginServeLine` never alias `user_data`
/// while C invokes [`on_line`].
pub(crate) struct LineState {
    sink: LineSink,
    panic: Option<Box<dyn Any + Send>>,
    /// Atomic so `Drop` can mute a retained handle without aliasing `sink` or racing across threads.
    panicked: AtomicBool,
    abi_error: Option<&'static str>,
}

impl LineState {
    pub(crate) fn into_raw(sink: impl FnMut(&[u8]) + 'static) -> NonNull<LineState> {
        let boxed = Box::new(LineState {
            sink: Box::new(sink),
            panic: None,
            panicked: AtomicBool::new(false),
            abi_error: None,
        });
        // SAFETY: `Box::into_raw` always returns a non-null, aligned pointer to the heap allocation.
        unsafe { NonNull::new_unchecked(Box::into_raw(boxed)) }
    }

    /// SAFETY: caller guarantees this runs on the owner thread while no C serve call is active on this handle.
    pub(crate) unsafe fn take_panic(ptr: NonNull<LineState>) -> Option<Box<dyn Any + Send>> {
        // SAFETY: no C callback is accessing `panic` while the handle is idle or freed.
        unsafe { (*ptr::addr_of_mut!((*ptr.as_ptr()).panic)).take() }
    }

    /// SAFETY: caller guarantees this runs on the owner thread while no C serve call is active on this handle.
    pub(crate) unsafe fn abi_error(ptr: NonNull<LineState>) -> Option<&'static str> {
        // SAFETY: no C callback is mutating `abi_error` while the handle is idle or freed.
        unsafe { *ptr::addr_of!((*ptr.as_ptr()).abi_error) }
    }

    /// Mutes future callbacks on a retained `LineState` without reclaiming the allocation.
    /// SAFETY: `ptr` came from [`LineState::into_raw`] and remains allocated.
    pub(crate) unsafe fn mute_retained(ptr: NonNull<LineState>) {
        // SAFETY: atomic store to `panicked` does not alias `sink` and is race-free across threads.
        unsafe {
            (*ptr::addr_of!((*ptr.as_ptr()).panicked)).store(true, Ordering::Release);
        }
    }
}

pub(crate) unsafe extern "C" fn on_line(line: *const c_char, length: usize, user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let ptr = user_data.cast::<LineState>();
    // SAFETY: `user_data` is the `Box::into_raw` pointer owned by the serve wrapper; atomic load avoids aliasing `sink`.
    if unsafe { (*ptr::addr_of!((*ptr).panicked)).load(Ordering::Acquire) } {
        return;
    }
    // SAFETY: C invokes `on_line` synchronously and non-reentrantly on one handle while no Rust `&mut LineState` exists.
    let stopped = unsafe { (*ptr::addr_of!((*ptr).panic)).is_some() || (*ptr::addr_of!((*ptr).abi_error)).is_some() };
    if stopped {
        return;
    }
    if length > isize::MAX as usize {
        // SAFETY: no other reference to `abi_error` exists during `on_line`.
        unsafe {
            *ptr::addr_of_mut!((*ptr).abi_error) = Some("line callback length exceeds isize::MAX");
        }
        return;
    }
    let bytes: &[u8] = if length == 0 {
        &[]
    } else if line.is_null() {
        // SAFETY: no other reference to `abi_error` exists during `on_line`.
        unsafe {
            *ptr::addr_of_mut!((*ptr).abi_error) = Some("line callback passed NULL line with nonzero length");
        }
        return;
    } else {
        // SAFETY: `line` is non-NULL and `length <= isize::MAX`; the C ABI passes `length` readable bytes during the call.
        unsafe { std::slice::from_raw_parts(line.cast::<u8>(), length) }
    };
    // Borrow only `sink` so a reentrant `Drop` muting `panicked` never aliases `&mut LineState`.
    let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `sink` is accessed only inside non-reentrant `on_line` calls until `Drop` reclaims `LineState`.
        let sink = unsafe { &mut *ptr::addr_of_mut!((*ptr).sink) };
        sink(bytes);
    }));
    if let Err(payload) = outcome {
        // SAFETY: `sink` borrow has ended; `panicked` is atomic and no other reference to `panic` exists here.
        unsafe {
            (*ptr::addr_of!((*ptr).panicked)).store(true, Ordering::Release);
            *ptr::addr_of_mut!((*ptr).panic) = Some(payload);
        }
    }
}

/// The batch-v1 loop of "crucible serve CKPT --streams N ..." in this process (the serve line of the C ABI).
///
/// - [ServeLine::start] runs the start of that process up to its ready event, [ServeLine::command] is one line of its
///   stdin, and the sink gets each line that it writes to stdout (without the newline, during the call that makes
///   it). [ServeLine::stop] is the end of its input (the state disk flush) and gives its exit status.
/// - Not Send: the starting thread owns the loop, as the C ABI requires. A server runs it on one engine thread.
/// - A panic in the sink stops at the C boundary; the call then completes and the panic resumes.
/// - Dropping a ServeLine stops it; call [ServeLine::stop] to see the exit status.
///
/// Without the `engine` feature (the CPU fake library) the loop runs in a child process: `/bin/sh` runs the shell
/// command in `FAKE_SERVE_COMMAND` with the arguments `serve CKPT ARGS...`, for example
/// `FAKE_SERVE_COMMAND="python3 server/tests/fake_batch_engine.py"` and its FAKE_* environment.
///
/// ```compile_fail
/// fn needs_send<T: Send>() {}
/// needs_send::<crucible_ffi::ServeLine>();
/// ```
#[cfg(any(feature = "static-fake", feature = "engine"))]
pub struct ServeLine {
    raw: ServeHandle,
    // Owns the heap-allocated `LineState` behind a raw pointer (`Box::into_raw`) so `&mut self` across C serve calls
    // never aliases `user_data`; `Drop` reclaims it only after C frees `raw`.
    state: Option<NonNull<LineState>>,
    _not_send: PhantomData<*mut ()>,
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl ServeLine {
    fn take_panic(&mut self) -> Option<Box<dyn Any + Send>> {
        let state = self.state?;
        // SAFETY: called only on the owner thread after a C serve call has returned (no callback active).
        unsafe { LineState::take_panic(state) }
    }

    fn abi_error(&self) -> Option<&'static str> {
        let state = self.state?;
        // SAFETY: called only on the owner thread after a C serve call has returned (no callback active).
        unsafe { LineState::abi_error(state) }
    }

    /// Starts the loop. Ok: the sink got the ready line. Err: the sink got the lines of the failed start (for example
    /// the admission_refused line), and the error has the CLI's exit status.
    pub fn start(config: &ServeConfig, sink: impl FnMut(&[u8]) + 'static) -> std::result::Result<ServeLine, ServeExit> {
        let bad = |message: &str| ServeExit {
            error: Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, message),
            exit_status: 2,
        };
        let checkpoint =
            CString::new(config.checkpoint.as_str()).map_err(|_| bad("checkpoint path holds a NUL byte"))?;
        let args = config
            .args
            .iter()
            .map(|arg| CString::new(arg.as_str()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| bad("an argument holds a NUL byte"))?;
        let pointers: Vec<*const c_char> = args.iter().map(|arg| arg.as_ptr()).collect();
        let cfg = sys::crucible_serve_cfg_t {
            struct_size: struct_size::<sys::crucible_serve_cfg_t>(),
            checkpoint: checkpoint.as_ptr(),
            args: if pointers.is_empty() { ptr::null() } else { pointers.as_ptr() },
            n_args: pointers.len(),
        };
        let state = LineState::into_raw(sink);
        let user_data = state.as_ptr().cast::<c_void>();
        let mut raw = ptr::null_mut();
        let mut exit_status = 0;
        // SAFETY: cfg, checkpoint, args and pointers live across the call; `state` is owned via raw pointer
        // (`Box::into_raw`) so moving `state` into `ServeLine` preserves `user_data` provenance for all callbacks.
        let code = unsafe { sys::crucible_serve_start(&cfg, Some(on_line), user_data, &mut raw, &mut exit_status) };
        let error = check(code).err();
        let handle = match NonNull::new(raw) {
            Some(ptr) => ServeHandle::Live(ptr),
            None => ServeHandle::Freed,
        };
        let mut serve = ServeLine { raw: handle, state: Some(state), _not_send: PhantomData };
        if let Some(payload) = serve.take_panic() {
            drop(serve); // stops a started loop first
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = serve.abi_error() {
            drop(serve); // stops a started loop first
            return Err(ServeExit {
                error: Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err),
                exit_status: if exit_status != 0 { exit_status } else { 1 },
            });
        }
        if let Some(error) = error {
            return Err(ServeExit { error, exit_status });
        }
        if !matches!(serve.raw, ServeHandle::Live(_)) {
            return Err(ServeExit {
                error: Error::local(Status::Unknown, sys::CRUCIBLE_E_UNKNOWN, "serve start returned OK and no handle"),
                exit_status: 1,
            });
        }
        Ok(serve)
    }

    /// One command line (no newline in it). Ok: the sink got the command's lines up to and including its batch_end
    /// line. [Status::Poisoned], [Status::Device], [Status::Config] or [Status::Engine]: the loop has ended (the CLI
    /// would have exited); stop it.
    pub fn command(&mut self, line: impl AsRef<[u8]>) -> Result<()> {
        let line = line.as_ref();
        let ServeHandle::Live(raw) = self.raw else {
            return Err(Error::local(Status::InvalidArgument, sys::CRUCIBLE_E_INVALID_ARGUMENT, "the loop is stopped"));
        };
        let ptr = if line.is_empty() { ptr::null() } else { line.as_ptr().cast::<c_char>() };
        // SAFETY: a live handle on its own thread (`!Send`); `self.state` is a raw pointer so `&mut self` never aliases
        // `user_data` during `on_line`; `line` is valid for `line.len()` bytes (or NULL).
        let code = unsafe { sys::crucible_serve_command(raw.as_ptr(), ptr, line.len()) };
        if let Some(payload) = self.take_panic() {
            panic::resume_unwind(payload);
        }
        if let Some(abi_err) = self.abi_error() {
            return Err(Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err));
        }
        check(code)
    }

    /// Ends the input and frees the loop. Ok: exit status 0. Err: the failure and the CLI's exit status.
    pub fn stop(mut self) -> std::result::Result<(), ServeExit> {
        let (code, exit_status) = self.stop_raw();
        if matches!(self.raw, ServeHandle::Freed) {
            if let Some(payload) = self.take_panic() {
                panic::resume_unwind(payload);
            }
            if let Some(abi_err) = self.abi_error() {
                return Err(ServeExit {
                    error: Error::local(Status::Abi, sys::CRUCIBLE_E_ABI, abi_err),
                    exit_status: if exit_status != 0 { exit_status } else { 1 },
                });
            }
        }
        match check(code) {
            Ok(()) if exit_status == 0 => Ok(()),
            Ok(()) => Err(ServeExit {
                error: Error::local(
                    Status::Unknown,
                    sys::CRUCIBLE_E_UNKNOWN,
                    "serve stop returned OK and an exit status",
                ),
                exit_status,
            }),
            Err(error) => Err(ServeExit { error, exit_status }),
        }
    }

    fn stop_raw(&mut self) -> (i32, i32) {
        let raw = match std::mem::replace(&mut self.raw, ServeHandle::Freed) {
            ServeHandle::Live(raw) => raw,
            ServeHandle::Retained => {
                self.raw = ServeHandle::Retained;
                return (sys::CRUCIBLE_OK, 0);
            }
            ServeHandle::Freed => return (sys::CRUCIBLE_OK, 0),
        };
        let mut exit_status = 0;
        // SAFETY: live handle; `self.state` is a raw pointer so `&mut self` never aliases `user_data`. If C may not
        // have freed the handle (`REENTRANT`, `WRONG_THREAD`, or `OUT_OF_MEMORY`), mark `Retained` so `Drop` preserves
        // `LineState` instead of freeing `user_data` while the C handle stays alive.
        let code = unsafe { sys::crucible_serve_stop(raw.as_ptr(), &mut exit_status) };
        if stop_keeps_handle(code) {
            self.raw = ServeHandle::Retained;
        }
        (code, exit_status)
    }
}

#[cfg(any(feature = "static-fake", feature = "engine"))]
impl Drop for ServeLine {
    fn drop(&mut self) {
        // The same stop as ServeLine::stop. Its status is not reported here: the C layer printed the cause on stderr,
        // and a caller who needs the exit status calls stop.
        let _ = self.stop_raw();
        if let Some(state) = self.state.take() {
            if matches!(self.raw, ServeHandle::Retained) {
                // The C handle may still be live; keep `LineState` allocated and muted so future C callbacks never
                // dereference freed memory.
                // SAFETY: `state` came from `LineState::into_raw` and remains allocated.
                unsafe {
                    LineState::mute_retained(state);
                }
            } else {
                // SAFETY: `self.raw` is `Freed`, so C has freed the handle and can invoke no further callbacks.
                // `state` came from `LineState::into_raw` and is reclaimed exactly once here.
                let mut boxed = unsafe { Box::from_raw(state.as_ptr()) };
                let pending = boxed.panic.take();
                drop(boxed);
                if let Some(payload) = pending {
                    if !std::thread::panicking() {
                        panic::resume_unwind(payload);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    #[cfg(any(feature = "static-fake", feature = "engine"))]
    use std::sync::Mutex;

    #[cfg(any(feature = "static-fake", feature = "engine"))]
    static SERVE_ENV_LOCK: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn huge_error_query(buf: *mut c_char, cap: usize) -> usize {
        if !buf.is_null() && cap > 0 {
            let msg = b"clamped error";
            let n = msg.len().min(cap - 1);
            // SAFETY: caller allocated `cap` writable bytes at `buf`.
            unsafe {
                ptr::copy_nonoverlapping(msg.as_ptr(), buf.cast::<u8>(), n);
                *buf.add(n) = 0;
            }
        }
        usize::MAX
    }

    unsafe extern "C" fn non_nul_error_query(buf: *mut c_char, cap: usize) -> usize {
        if !buf.is_null() && cap > 0 {
            // Deliberately fill every byte with 'A' and no NUL terminator.
            // SAFETY: caller allocated `cap` writable bytes at `buf`.
            unsafe {
                ptr::write_bytes(buf.cast::<u8>(), b'A', cap);
            }
        }
        16
    }

    #[test]
    fn read_last_error_clamps_huge_lengths_and_nul_terminates() {
        assert_eq!(read_last_error(huge_error_query), "clamped error");
        let filled = read_last_error(non_nul_error_query);
        assert_eq!(filled.len(), 16);
        assert!(filled.bytes().all(|b| b == b'A'));
    }

    #[test]
    fn on_line_guards_null_user_data_null_line_and_oversized_length() {
        // SAFETY: NULL user_data must return immediately without dereferencing.
        unsafe {
            on_line(ptr::null(), 5, ptr::null_mut());
        }
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = calls.clone();
        let state = LineState::into_raw(move |_| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
        });
        let ud = state.as_ptr().cast::<c_void>();

        // Empty slice with NULL pointer is valid and passes `&[]`.
        // SAFETY: `ud` points to `state`.
        unsafe {
            on_line(ptr::null(), 0, ud);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // SAFETY: `on_line` has returned; no callback is running.
        assert!(unsafe { LineState::abi_error(state) }.is_none());

        // Nonzero length with NULL pointer records ABI error and skips sink.
        // SAFETY: `ud` points to `state`.
        unsafe {
            on_line(ptr::null(), 5, ud);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // SAFETY: `on_line` has returned; no callback is running.
        assert!(unsafe { LineState::abi_error(state) }.is_some());
        // SAFETY: `state` came from `LineState::into_raw` and is no longer used.
        unsafe {
            drop(Box::from_raw(state.as_ptr()));
        }

        // Length > isize::MAX records ABI error and skips sink.
        let state2 = LineState::into_raw(|_| panic!("must not run"));
        let ud2 = state2.as_ptr().cast::<c_void>();
        let byte = b'x' as c_char;
        // SAFETY: `ud2` points to `state2`; `on_line` rejects the length before creating a slice.
        unsafe {
            on_line(&byte, (isize::MAX as usize) + 1, ud2);
        }
        // SAFETY: `on_line` has returned; no callback is running.
        assert!(unsafe { LineState::abi_error(state2) }.is_some());
        // SAFETY: `state2` came from `LineState::into_raw` and is no longer used.
        unsafe {
            drop(Box::from_raw(state2.as_ptr()));
        }
    }

    #[cfg(any(feature = "static-fake", feature = "engine"))]
    #[test]
    fn on_event_guards_null_truncated_and_misaligned_pointers() {
        // SAFETY: NULL user_data must be a no-op.
        unsafe {
            on_event(ptr::null(), ptr::null_mut());
        }

        // NULL event -> Status::Abi.
        let err = Sink::call(|cb, ud| {
            // SAFETY: testing on_event's NULL event guard.
            unsafe { cb.unwrap()(ptr::null(), ud) };
            sys::CRUCIBLE_OK
        })
        .unwrap_err();
        assert_eq!(err.status, Status::Abi);

        // Truncated struct_size (only 4 bytes available) -> Status::Abi via read_unaligned.
        let small: u32 = 4;
        let err = Sink::call(|cb, ud| {
            // SAFETY: `small` provides 4 readable bytes for `struct_size`; on_event must reject before reading more.
            unsafe { cb.unwrap()((&small as *const u32).cast::<sys::crucible_event_t>(), ud) };
            sys::CRUCIBLE_OK
        })
        .unwrap_err();
        assert_eq!(err.status, Status::Abi);

        // Misaligned pointer with full struct_size -> Status::Abi without creating `&*event`.
        let ev_size = std::mem::size_of::<sys::crucible_event_t>();
        let mut raw_buf = vec![0u8; ev_size + 16];
        let misaligned = unsafe { raw_buf.as_mut_ptr().add(1) };
        assert_ne!((misaligned as usize) % std::mem::align_of::<sys::crucible_event_t>(), 0);
        // SAFETY: `raw_buf` has `ev_size + 16` bytes so writing 4 bytes at offset 1 is in-bounds.
        unsafe {
            ptr::copy_nonoverlapping((ev_size as u32).to_ne_bytes().as_ptr(), misaligned, 4);
        }
        let err = Sink::call(|cb, ud| {
            // SAFETY: `misaligned` has `ev_size` readable bytes starting at offset 1.
            unsafe { cb.unwrap()(misaligned.cast::<sys::crucible_event_t>(), ud) };
            sys::CRUCIBLE_OK
        })
        .unwrap_err();
        assert_eq!(err.status, Status::Abi);
    }

    #[cfg(any(feature = "static-fake", feature = "engine"))]
    #[test]
    fn serve_line_drop_retains_state_when_stop_returns_wrong_thread() {
        let _env = SERVE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let script = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fake_batch_engine.py");
        let script = script.canonicalize().expect("tests/fake_batch_engine.py");
        let saved = std::env::var("FAKE_SERVE_COMMAND").ok();
        std::env::set_var("FAKE_SERVE_COMMAND", format!("python3 -I {}", script.display()));

        let ckpt = CString::new("/no/checkpoint").unwrap();
        let arg0 = CString::new("--streams").unwrap();
        let arg1 = CString::new("1").unwrap();
        let arg_ptrs = [arg0.as_ptr(), arg1.as_ptr()];
        let cfg = sys::crucible_serve_cfg_t {
            struct_size: struct_size::<sys::crucible_serve_cfg_t>(),
            checkpoint: ckpt.as_ptr(),
            args: arg_ptrs.as_ptr(),
            n_args: arg_ptrs.len(),
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_cb = calls.clone();
        let state = LineState::into_raw(move |_| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
        });
        let state_ptr: *mut LineState = state.as_ptr();
        let mut raw = ptr::null_mut();
        let mut exit_status = 0;
        // SAFETY: cfg, strings, and state stay valid across the start call.
        let rc = unsafe {
            sys::crucible_serve_start(&cfg, Some(on_line), state_ptr.cast::<c_void>(), &mut raw, &mut exit_status)
        };
        assert_eq!(rc, sys::CRUCIBLE_OK);
        assert!(!raw.is_null());
        let before_drop_calls = calls.load(Ordering::SeqCst);
        assert!(before_drop_calls >= 1);

        // Drop the ServeLine on a non-owner thread so crucible_serve_stop returns CRUCIBLE_E_WRONG_THREAD.
        let raw_addr = raw as usize;
        let state_addr = state_ptr as usize;
        std::thread::spawn(move || {
            let serve = ServeLine {
                raw: ServeHandle::Live(NonNull::new(raw_addr as *mut sys::crucible_serve_t).unwrap()),
                state: NonNull::new(state_addr as *mut LineState),
                _not_send: PhantomData,
            };
            let exit = serve.stop().expect_err("wrong-thread stop must fail");
            assert_eq!(exit.error.status, Status::WrongThread);
        })
        .join()
        .unwrap();

        // The live LineState was retained and marked panicked, so a C callback is sound and a no-op.
        // SAFETY: Drop retained `state_ptr` instead of freeing it.
        assert!(unsafe { (*ptr::addr_of!((*state_ptr).panicked)).load(Ordering::SeqCst) });
        let sample = b"{}\0";
        // SAFETY: `state_ptr` is still allocated and valid.
        unsafe {
            on_line(sample.as_ptr().cast::<c_char>(), 2, state_ptr.cast::<c_void>());
        }
        assert_eq!(calls.load(Ordering::SeqCst), before_drop_calls);

        // Cleanly stop on the owner thread and reclaim `state_ptr` so LeakSanitizer reports zero leaks.
        // SAFETY: back on the owner thread that called crucible_serve_start.
        assert_eq!(unsafe { sys::crucible_serve_stop(raw, &mut exit_status) }, sys::CRUCIBLE_OK);
        // SAFETY: C handle is now freed; reclaim the intentionally retained test Box.
        unsafe {
            drop(Box::from_raw(state_ptr));
        }
        match saved {
            Some(v) => std::env::set_var("FAKE_SERVE_COMMAND", v),
            None => std::env::remove_var("FAKE_SERVE_COMMAND"),
        }
    }

    #[cfg(any(feature = "static-fake", feature = "engine"))]
    #[test]
    fn serve_line_uses_raw_state_pointer_not_box() {
        let _env = SERVE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let script = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fake_batch_engine.py");
        let script = script.canonicalize().expect("tests/fake_batch_engine.py");
        let saved = std::env::var("FAKE_SERVE_COMMAND").ok();
        let saved_ping = std::env::var("FAKE_PING").ok();
        std::env::set_var("FAKE_SERVE_COMMAND", format!("python3 -I {}", script.display()));
        std::env::set_var("FAKE_PING", "1");

        let cfg = ServeConfig::new("/no/checkpoint", ["--streams", "1", "--ctx", "128"]);
        let seen = Arc::new(AtomicUsize::new(0));
        let seen_cb = seen.clone();
        let mut serve = ServeLine::start(&cfg, move |_| {
            seen_cb.fetch_add(1, Ordering::SeqCst);
        })
        .unwrap();
        assert!(
            !std::any::type_name_of_val(&serve.state).contains("Box<"),
            "ServeLine.state aliases user_data via {}",
            std::any::type_name_of_val(&serve.state)
        );
        serve.command(r#"{"op":"ping"}"#).unwrap();
        assert!(seen.load(Ordering::SeqCst) >= 2);
        serve.stop().unwrap();

        match saved {
            Some(v) => std::env::set_var("FAKE_SERVE_COMMAND", v),
            None => std::env::remove_var("FAKE_SERVE_COMMAND"),
        }
        match saved_ping {
            Some(v) => std::env::set_var("FAKE_PING", v),
            None => std::env::remove_var("FAKE_PING"),
        }
    }
}
