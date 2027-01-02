//! server/batch_backend.py: BatchedEngineBackend as the HTTP threads see it: the constructor checks and engine
//! options, the ready event, submit with the token admission, continue_job, session_counts, close(), and the worker
//! thread (_work) that runs Batch (batch.rs).
use super::admission::Reservation;
use super::backend::{
    check_lookup, engine_environment, enqueue, family_markers, family_stop_ids, os_environ, repo_root,
    validate_ready_base, with_private_runtime, EngineConfig, Environ, PixelStore, Shared, SubmitOptions,
    MAX_CONVERSATION_CACHE_MIB,
};
use super::batch::{spec_span_rows, Batch, STATE_FLUSH_SECONDS, WORKER_FAILED};
use super::clock::{Clock, SystemClock};
use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, int_of, LineSink, StderrSink};
use super::link::{stop_cause, EngineLink, LinkObserver, SubprocessLink};
use super::memory_fit::{self, MemoryFit};
use super::prefill_adapt;
use super::scheduler::{interleave_passes, INTERLEAVE_MIN_ROWS, MODEL_LAYERS};
use super::sync::{lock, Event};
use crate::error::{ApiError, Fail, Res};
use crate::request::{Request, MTP_WINDOW};
use crate::traits::{Backend, JobRef};
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Test timing overrides matching `server/tests/test_start_fuzz.py SCALE`.
#[derive(Clone, Copy, Debug)]
pub struct BatchTimings {
    pub stage_min_tokens: i64,
    pub stage_wait_seconds: f64,
    pub keep_seconds: f64,
    pub stage_cold_tokens_per_s: f64,
}

/// The keyword arguments of BatchedEngineBackend(...), with the Python defaults, and the start hooks of the Rust
/// port (the environment, a launcher in place of the engine executable, the clock and the log sink).
#[derive(Clone)]
pub struct BatchOptions {
    pub executable: String,
    pub checkpoint: String,
    pub context: i64,
    pub streams: i64,
    pub output_timeout: f64,
    pub prefill: Option<i64>,
    pub conversation_cache_mib: i64,
    /// True when the engine's paged KV pool supports session replay and prefix caching at
    /// `conversation_cache_mib == 0` (paged QSA, GLM-5.3, DeepSeek-V4.1; false for NemoChonk).
    pub paged_kv_pool: bool,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub packed_op: String,
    pub session_replay: bool,
    pub slot_resume: Option<i64>,
    pub slot_checkpoints: Option<i64>,
    pub prefill_interleave: i64,
    pub interleave_min_rows: i64,
    pub state_dir: Option<String>,
    pub state_disk_gib: Option<i64>,
    pub state_disk_max_temp_c: Option<i64>,
    pub cache_probation: Option<i64>,
    pub state_write_gib_per_day: Option<i64>,
    pub cache_idle_minutes: Option<i64>,
    pub engine_options: Vec<String>,
    pub lookup: i64,
    pub state_write_delay_ms: Option<i64>,
    pub mtp_window: i64,
    pub fit: String,
    /// backend.draft_detail (serve --draft-stats)
    pub draft_detail: bool,
    /// Opt-in per-request prefix-cache hit/miss stderr telemetry (`--log-prefix-cache` / `CRUCIBLE_LOG_PREFIX_CACHE=1`).
    pub log_prefix_cache: bool,
    /// os.environ (None: the process environment)
    pub environ: Option<Environ>,
    /// The test's Popen patch: this command in place of the executable (the engine arguments follow it).
    pub launcher: Option<Vec<String>>,
    pub clock: Option<Arc<dyn Clock>>,
    pub sink: Option<Arc<dyn LineSink>>,
    pub pixels: Option<Arc<dyn PixelStore>>,
    pub timings: Option<BatchTimings>,
}

pub(super) fn interleave_event_capacity(base: usize, every: i64, layers: i64, pass_events: usize) -> usize {
    if every <= 0 {
        return base;
    }
    base.max(32 + pass_events * interleave_passes(every, layers))
}

fn apply_interleave_event_capacity(shared: &Shared, batch: &Batch) {
    if batch.prefill_interleave != 0 {
        let every = match batch.adapt_floor() {
            0 => batch.prefill_interleave,
            _ => prefill_adapt::capacity_every(batch.prefill_interleave),
        };
        let pass_events = batch.pass_event_budget();
        let mut cfg = shared.config_mut();
        let layers = cfg.model.layers;
        cfg.event_capacity = interleave_event_capacity(cfg.event_capacity, every, layers, pass_events);
    }
}

impl Default for BatchOptions {
    fn default() -> Self {
        BatchOptions {
            executable: "unused".into(),
            checkpoint: "unused".into(),
            context: 32768,
            streams: 8,
            output_timeout: 30.0,
            prefill: None,
            conversation_cache_mib: 0,
            paged_kv_pool: false,
            short_streams: 0,
            short_ctx: 0,
            packed_op: "verify_step".into(),
            session_replay: false,
            slot_resume: None,
            slot_checkpoints: None,
            prefill_interleave: 0,
            interleave_min_rows: INTERLEAVE_MIN_ROWS,
            state_dir: None,
            state_disk_gib: None,
            state_disk_max_temp_c: None,
            cache_probation: None,
            state_write_gib_per_day: None,
            cache_idle_minutes: None,
            engine_options: vec![],
            lookup: super::backend::LOOKUP_DEPTH,
            state_write_delay_ms: None,
            mtp_window: MTP_WINDOW,
            fit: "auto".into(),
            draft_detail: false,
            log_prefix_cache: false,
            environ: None,
            launcher: None,
            clock: None,
            sink: None,
            pixels: None,
            timings: None,
        }
    }
}

/// What the constructor checks give: the engine options and the requested layout.
#[derive(Clone, Debug)]
pub struct Plan {
    pub engine_options: Vec<String>,
    pub expected_contexts: Vec<i64>,
    pub event_capacity: usize,
    pub pack_enter: usize,
    pub prefill_adapt: i64,
}

fn binary(value: Option<i64>) -> bool {
    value.is_none_or(|v| v == 0 || v == 1)
}

fn env_setting(o: &BatchOptions, name: &str) -> String {
    match &o.environ {
        Some(env) => env.get(name).cloned().unwrap_or_default(),
        None => std::env::var(name).unwrap_or_default(),
    }
}

fn prefill_adapt_setting(o: &BatchOptions) -> SchedResult<i64> {
    match prefill_adapt::parse_floor(&env_setting(o, prefill_adapt::ENV)) {
        Some(rows) => Ok(rows),
        None => {
            let text = "CRUCIBLE_PREFILL_ADAPT is 0 or a multiple of 128 rows within 512..2048.";
            Err(SchedError::value(text))
        }
    }
}

/// The checks and the option list of BatchedEngineBackend.__init__, in the Python order (ValueError texts).
pub fn plan(o: &BatchOptions) -> SchedResult<Plan> {
    let bad = |text: &str| Err(SchedError::value(text));
    if !(1..=16).contains(&o.streams) || !(o.output_timeout > 0.0 && o.output_timeout <= 300.0) {
        return bad("Use one to sixteen batch streams and an output timeout within 300 seconds.");
    }
    if o.prefill.is_some_and(|p| !(0..=4096).contains(&p)) {
        return bad("Use prefill rows within 0..4096.");
    }
    if !(0..=MAX_CONVERSATION_CACHE_MIB).contains(&o.conversation_cache_mib) {
        return Err(SchedError::value(format!(
            "Use a conversation cache budget within 0..{MAX_CONVERSATION_CACHE_MIB} MiB."
        )));
    }
    let short_ok = (0..o.streams).contains(&o.short_streams)
        && if o.short_streams != 0 { 0 < o.short_ctx && o.short_ctx < o.context } else { o.short_ctx == 0 };
    if !short_ok {
        return bad("Use 1..streams-1 short streams with a short context below the full context.");
    }
    let has_cache = o.conversation_cache_mib != 0 || o.paged_kv_pool;
    if o.session_replay && !has_cache {
        return bad("Session replay needs a conversation cache.");
    }
    if let Some(dir) = &o.state_dir {
        if !dir.starts_with('/')
            || dir.chars().count() > 4096
            || dir.chars().any(|c| (c as u32) < 32 || c as u32 == 127)
            || !o.session_replay
        {
            return bad("The state directory is an absolute path and needs session replay.");
        }
    }
    if o.state_disk_gib.is_some_and(|g| !(1..=65536).contains(&g) || o.state_dir.is_none()) {
        return bad("The state disk size is 1..65536 GiB and needs a state directory.");
    }
    if o.state_disk_max_temp_c.is_some_and(|t| !(0..=i64::from(i32::MAX)).contains(&t) || o.state_dir.is_none()) {
        return bad("The temperature limit needs a state directory and a non-negative 32-bit integer.");
    }
    use crate::cli::options::UNLIMITED_WRITE_GIB;
    if o.state_write_gib_per_day.is_some_and(|g| !(UNLIMITED_WRITE_GIB..=65536).contains(&g) || o.state_dir.is_none()) {
        return bad("The daily state write budget is 0..65536 GiB or unlimited and needs a state directory.");
    }
    if o.state_write_delay_ms.is_some_and(|d| !(0..=60000).contains(&d) || o.state_dir.is_none()) {
        return bad("The state write delay is 0..60000 ms and needs a state directory.");
    }
    if o.packed_op != "verify_step" && o.packed_op != "step" {
        return bad("Use the packed op verify_step or step.");
    }
    if !(0..MODEL_LAYERS).contains(&o.prefill_interleave) {
        return Err(SchedError::value(format!("Use a prefill interleave within 0..{} layers.", MODEL_LAYERS - 1)));
    }
    if !(0..=4096).contains(&o.interleave_min_rows) {
        return bad("Use interleave minimum rows within 0..4096.");
    }
    let prefill_adapt = prefill_adapt_setting(o)?;
    // The engine reports its draft depth only after launch.
    let pass_events = super::scheduler::PASS_EVENTS;
    let event_capacity = interleave_event_capacity(32, o.prefill_interleave, MODEL_LAYERS, pass_events);
    if o.fit != "auto" && o.fit != "off" {
        return bad("Use the memory fit auto or off.");
    }
    let mut expected = vec![o.context; (o.streams - o.short_streams) as usize];
    expected.extend(vec![o.short_ctx; o.short_streams as usize]);
    let mut options: Vec<String> = vec!["--streams".into(), o.streams.to_string()];
    let mut add = |items: &[&str]| options.extend(items.iter().map(|s| s.to_string()));
    if let Some(p) = o.prefill {
        add(&["--prefill", &p.to_string()]);
    }
    let policy = super::family_policy::SchedFamilyPolicy::from_checkpoint(Path::new(&o.checkpoint));
    let has_loop_adapter = match &o.environ {
        Some(env) => env.contains_key("CRUCIBLE_LOOP_ADAPTER"),
        None => std::env::var_os("CRUCIBLE_LOOP_ADAPTER").is_some(),
    };
    // MuseGlimmerHostServe defaults cache_mib to 2048 when omitted (unlike other backends that default
    // to 0), so forward explicit 0 to enforce UMA fit without breaking Hy4 (which rejects the flag).
    if o.conversation_cache_mib != 0
        || o.short_streams != 0
        || has_loop_adapter
        || policy.forwards_zero_conversation_cache
    {
        add(&["--conversation-cache-mib", &o.conversation_cache_mib.to_string()]);
    }
    if o.short_streams != 0 {
        add(&["--short-streams", &o.short_streams.to_string(), "--short-ctx", &o.short_ctx.to_string()]);
    }
    if o.session_replay {
        add(&["--session-replay", "1"]);
    }
    if let Some(v) = o.slot_resume {
        if !binary(Some(v)) || (!o.session_replay && !policy.allows_slot_resume_without_replay) {
            return bad("Slot resume is 0 or 1 and needs session replay.");
        }
        add(&["--slot-resume", &v.to_string()]);
    }
    if let Some(v) = o.slot_checkpoints {
        if !binary(Some(v)) || !o.session_replay {
            return bad("Slot checkpoints are 0 or 1 and need session replay.");
        }
        add(&["--slot-checkpoints", &v.to_string()]);
    }
    if let Some(v) = o.cache_probation {
        if !binary(Some(v)) || !has_cache {
            return bad("Cache probation is 0 or 1 and needs a conversation cache.");
        }
        add(&["--cache-probation", &v.to_string()]);
    }
    if let Some(v) = o.cache_idle_minutes {
        if !(0..=10080).contains(&v) || (!has_cache && v != 0) {
            return bad("The cache idle time is 0..10080 minutes and needs a conversation cache.");
        }
        if v != 0 {
            add(&["--cache-idle-minutes", &v.to_string()]);
        }
    }
    if !(0..=crate::api::MAX_MTP_WINDOW).contains(&o.mtp_window) {
        return Err(SchedError::value(format!("The MTP window is 0..{}.", crate::api::MAX_MTP_WINDOW)));
    }
    // An explicit 4096 is a bounded override on Qwen4, not the engine default.
    if policy.forwards_mtp_window_flag {
        add(&["--mtp-window", &o.mtp_window.to_string()]);
    }
    if let Some(dir) = &o.state_dir {
        add(&["--state-dir", dir]);
    }
    if let Some(g) = o.state_disk_gib {
        add(&["--state-disk-gib", &g.to_string()]);
    }
    if let Some(g) = o.state_write_gib_per_day {
        let value = if g == UNLIMITED_WRITE_GIB { "unlimited".into() } else { g.to_string() };
        add(&["--state-disk-write-gib-per-day", &value]);
    }
    if let Some(t) = o.state_disk_max_temp_c {
        add(&["--state-disk-max-temp-c", &t.to_string()]);
    }
    if let Some(d) = o.state_write_delay_ms.filter(|d| *d != 0) {
        add(&["--state-disk-write-delay-ms", &d.to_string()]);
    }
    if o.fit == "off" {
        add(&["--fit", "off"]);
    }
    options.extend(o.engine_options.iter().cloned());
    check_lookup(o.lookup)?;
    Ok(Plan {
        engine_options: options,
        prefill_adapt,
        expected_contexts: expected,
        event_capacity,
        pack_enter: if o.packed_op == "verify_step" { super::scheduler::PACK_ENTER } else { 3 },
    })
}

/// The ready-event state of the batch start (the attributes that BatchedEngineBackend._validate_ready reads and
/// sets).
#[derive(Clone, Debug, Default)]
pub struct ReadyCheck {
    pub streams: i64,
    pub requested_prefill: Option<i64>,
    pub expected_contexts: Vec<i64>,
    pub short_streams: i64,
    pub short_ctx: i64,
    /// (streams, context, conversation_cache_mib)
    pub requested_layout: (i64, i64, i64),
    pub requested_state_dir: Option<String>,
    /// The checkpoint is NemoChonk Flash, not Nano.
    pub nemochonk_flash: bool,
    // Results:
    pub memory_fit: Option<MemoryFit>,
    pub prefill_rows: Option<i64>,
    pub prefill_interleave: bool,
    pub prefill_batch: bool,
    pub prefill_batch_rows: Option<i64>,
    pub free_contexts: Vec<i64>,
    pub state_disk: bool,
    pub stage_job: bool,
}

impl BatchOptions {
    fn confirm_lora(&self, config: &EngineConfig) -> SchedResult<()> {
        let requested = self.engine_options.iter().any(|v| v == "--lora" || v.starts_with("--lora="));
        let mut scale = 1.0_f32;
        for (i, arg) in self.engine_options.iter().enumerate() {
            let raw = if arg == "--lora-scale" {
                self.engine_options.get(i + 1).map(String::as_str)
            } else if let Some(value) = arg.strip_prefix("--lora-scale=") {
                Some(value)
            } else {
                continue;
            };
            scale = raw.and_then(|s| s.parse::<f32>().ok()).filter(|v| requested && *v > 0.0 && *v <= 64.0)
                .ok_or_else(|| SchedError::value("Invalid --lora-scale or missing --lora."))?;
        }
        if config.lora.as_ref().map(|l| l.scale) != requested.then_some(scale) {
            return Err(SchedError::protocol("The engine did not confirm the requested LoRA adapter and scale."));
        }
        Ok(())
    }

    fn confirm_vision(&self, config: &mut EngineConfig, ready: &Value) -> SchedResult<()> {
        let enabled = self.engine_options.windows(2).rev().find(|args| args[0] == "--vision");
        if enabled.is_none_or(|args| args[1] != "1") {
            return Ok(());
        }
        // Older Muse plugins can accept a flag without providing the image path.
        let policy = super::family_policy::SchedFamilyPolicy::from_checkpoint(Path::new(&self.checkpoint));
        if policy.family.caps().vision_template == crate::cli::family::VisionTemplate::MuseGlimmer {
            if !matches!(ready.get("has_vision"), Some(Value::Bool(true))) {
                return Err(SchedError::protocol("Muse-Glimmer --vision requires has_vision: true in the ready event."));
            }
            config.vision_confirmed = true;
        }
        Ok(())
    }
}

impl ReadyCheck {
    fn for_plan(options: &BatchOptions, plan: &Plan) -> Self {
        Self {
            streams: options.streams,
            requested_prefill: options.prefill,
            expected_contexts: plan.expected_contexts.clone(),
            short_streams: options.short_streams,
            short_ctx: options.short_ctx,
            requested_layout: (options.streams, options.context, options.conversation_cache_mib),
            requested_state_dir: options.state_dir.clone(),
            nemochonk_flash: crate::cli::nemochonk::is_flash(Path::new(&options.checkpoint)),
            ..Self::default()
        }
    }

    /// server/batch_backend.py: _take_fit. The engine's memory fit: its slot count and --ctx.
    fn take_fit(&mut self, config: &mut EngineConfig, ready: &Value) -> SchedResult<()> {
        let fit = memory_fit::parse_fit(
            ready.get("fit").unwrap_or(&Value::Null),
            ready.get("streams"),
            ready.get("context"),
            self.requested_layout,
            self.short_streams,
        )
        .ok_or_else(|| SchedError::protocol("The engine returned an invalid memory fit."))?;
        self.streams = fit.streams;
        config.context = fit.context;
        self.expected_contexts = vec![fit.context; (fit.streams - self.short_streams).max(0) as usize];
        self.expected_contexts.extend(vec![self.short_ctx; self.short_streams as usize]);
        self.memory_fit = Some(fit);
        Ok(())
    }

    /// server/batch_backend.py: BatchedEngineBackend._validate_ready
    pub fn validate(&mut self, config: &mut EngineConfig, ready: &Value) -> SchedResult<()> {
        if ready.get("event").and_then(Value::as_str) == Some("ready") && ready.get("fit").is_some() {
            self.take_fit(config, ready)?;
        }
        validate_ready_base(config, ready)?;
        if ready.get("protocol").and_then(Value::as_str) != Some("batch-v1")
            || int_of(ready.get("context")).is_none()
            || int_of(ready.get("streams")) != Some(self.streams)
        {
            return Err(SchedError::protocol("The engine did not return the selected batch protocol."));
        }
        let policy = config.policy();
        let nano = policy.validates_nano_ready_layout;
        let rows = int_of(ready.get("prefill_rows"));
        if nano || config.markers == [35, 9, 2] {
            use crate::cli::nemochonk::{MAX_STREAMS, PREFILL};
            let model = &config.model;
            let (name, layers, hidden) = if self.nemochonk_flash { ("Flash", 92, 5632) } else { ("Nano", 72, 3072) };
            // One slot keeps the 16-row grid. Peers need the actual pass size for scheduling.
            let valid_rows = match self.streams {
                1 => rows == Some(PREFILL),
                2..=MAX_STREAMS => rows.is_some_and(|r| (PREFILL..=2048).contains(&r) && r % PREFILL == 0),
                _ => false,
            };
            if !nano
                || (self.nemochonk_flash && config.lora.is_some())
                || !config.model_reported
                || !valid_rows
                || self.short_streams != 0
                || (model.vocab, model.eos, model.layers, model.hidden) != (262144, 2, layers, hidden)
            {
                return Err(SchedError::protocol(&format!("The engine did not report a valid NemoChonk {name} layout.")));
            }
        }
        // These plugins resolve --prefill 0 to their default grids before reporting ready.
        let requested = policy.resolve_requested_prefill(self.requested_prefill, rows, config.context);
        match rows {
            Some(rows) if (0..=4096).contains(&rows) && requested.is_none_or(|p| p == rows) => {
                self.prefill_rows = Some(rows)
            }
            _ => return Err(SchedError::protocol("The engine did not return the selected prefill grid.")),
        }
        let want = crate::pyval::ints(&self.expected_contexts);
        if !ready.get("slot_contexts").is_some_and(|c| crucible_chat::value::py_eq(c, &want)) {
            return Err(SchedError::protocol("The engine did not return the selected slot contexts."));
        }
        self.free_contexts = self.expected_contexts.clone();
        // An engine can refuse the tier (another engine holds the directory); then it gets no stage command.
        let has_state_dir = self.requested_state_dir.as_ref().is_some_and(|d| !d.is_empty());
        self.state_disk = has_state_dir && matches!(ready.get("state_disk"), Some(Value::Bool(true)));
        config.kv_pool_op = matches!(ready.get("kv_pool"), Some(Value::Bool(true)));
        config.kv_pool_release_op = matches!(ready.get("kv_pool_release"), Some(Value::Bool(true)));
        config.cache_breakpoints_op = matches!(ready.get("cache_breakpoints"), Some(Value::Bool(true)));
        config.append_op = matches!(ready.get("append"), Some(Value::Bool(true)));
        config.fork_op = matches!(ready.get("fork"), Some(Value::Bool(true)));
        if self.state_disk || (config.kv_pool_op && has_state_dir) {
            config.flush_seconds = STATE_FLUSH_SECONDS;
        }
        self.stage_job = self.state_disk && matches!(ready.get("stage_job"), Some(Value::Bool(true)));
        self.prefill_interleave = matches!(ready.get("prefill_interleave"), Some(Value::Bool(true)));
        self.prefill_batch = matches!(ready.get("prefill_batch"), Some(Value::Bool(true)));
        self.prefill_batch_rows = if self.prefill_batch {
            int_of(ready.get("prefill_batch_rows")).filter(|r| (64..=32768).contains(r))
        } else {
            None
        };
        config.ping_op = matches!(ready.get("ping"), Some(Value::Bool(true)));
        Ok(())
    }
}

/// The longest wait of POST /v1/crucible/kv-pool/release for the end of the running engine command.
const KV_POOL_RELEASE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Select the shared-prefix admission grid and minimum shared prefix cut for a batched engine.
#[cfg(test)]
pub(super) fn prefix_admission_plan(
    arch: &str,
    conversation_cache_mib: i64,
    kv_pool_op: bool,
    streams: i64,
    prefill_rows: Option<i64>,
    exact_mode: bool,
) -> (Option<usize>, usize) {
    super::family_policy::SchedFamilyPolicy::from_arch(arch).prefix_admission_plan(
        conversation_cache_mib,
        kv_pool_op,
        streams,
        prefill_rows,
        exact_mode,
    )
}

/// The close() of the backend, shared with the worker thread (also the serial backend's).
pub(super) struct Closer {
    pub(super) shared: Arc<Shared>,
    pub(super) link: Arc<dyn EngineLink>,
    pub(super) worker: Mutex<Option<JoinHandle<()>>>,
}

impl Closer {
    pub(super) fn new(shared: Arc<Shared>, link: Arc<dyn EngineLink>) -> Closer {
        Closer { shared, link, worker: Mutex::new(None) }
    }

    /// server/backend.py: EngineBackend.close
    pub(super) fn close(&self) -> SchedResult<()> {
        self.shared.close_jobs();
        let flush = self.shared.config().flush_seconds;
        let shutdown_result = self.link.shutdown(flush, self.shared.sink.as_ref());
        // The engine has exited, so no request reads a pixel file any more.
        self.shared.pixels.close();
        let handle = lock(&self.worker).take();
        if let Some(handle) = handle {
            if handle.thread().id() == std::thread::current().id() {
                *lock(&self.worker) = Some(handle);
            } else if handle.join().is_err() {
                self.shared.emit(
                    "crucible_worker_error {\"type\": \"panic\", \"error\": \"other\", \"at\": \"batch worker\"}",
                );
            }
        }
        self.link.join_reader(10.0);
        shutdown_result
    }
}

fn serve_environment(environ: &Environ, checkpoint: &Path) -> Environ {
    let (environment, removed) = engine_environment(environ, Some(checkpoint));
    let environment = with_private_runtime(&environment, &repo_root(environ));
    if !removed.is_empty() {
        // The names only: a value can be a path that names a user.
        eprintln!(
            "crucible: serve ignores {} (not on the serve allow-list of engine switches)",
            removed.join(", ")
        );
    }
    environment
}

fn calibrated_host(env: &Environ, ready: &Value) -> Option<(Dict, f64, bool)> {
    let high = env.get("CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF")?.parse::<f64>().ok()?;
    if !high.is_finite() || high <= 0.0 {
        return None;
    }
    let exact = env.get("CRUCIBLE_EXACT").is_some_and(|v| v.trim() == "1");
    Some((ready.as_dict()?.clone(), high, exact))
}

/// Guarantees a backend worker thread sets fatal state, closes waiting jobs on unwind, and signals `worker_done`.
pub(super) struct WorkerDoneGuard {
    shared: Arc<Shared>,
    worker_done: Arc<Event>,
    cause: &'static str,
}

impl WorkerDoneGuard {
    pub(super) fn new(shared: Arc<Shared>, worker_done: Arc<Event>, cause: &'static str) -> Self {
        Self { shared, worker_done, cause }
    }
}

impl Drop for WorkerDoneGuard {
    fn drop(&mut self) {
        self.shared.active_count.store(0, std::sync::atomic::Ordering::Relaxed);
        if std::thread::panicking() && !self.shared.closed.is_set() {
            self.shared.set_fatal_if_unset(self.cause);
            self.shared.close_jobs();
        }
        self.worker_done.set();
    }
}

/// Spawns a backend worker thread, closing the engine link cleanly if thread creation fails.
pub(super) fn spawn_worker_or_close<F>(closer: &Closer, spawn: F) -> SchedResult<JoinHandle<()>>
where
    F: FnOnce() -> std::io::Result<JoinHandle<()>>,
{
    match spawn() {
        Ok(handle) => Ok(handle),
        Err(error) => {
            let _ = closer.close();
            Err(error.into())
        }
    }
}

/// server/batch_backend.py: BatchedEngineBackend
pub struct BatchedEngineBackend {
    pro: Option<(Dict, f64, bool)>,
    pub shared: Arc<Shared>,
    pub link: Arc<dyn EngineLink>,
    /// backend.process (Some when backed by SubprocessLink, None for an in-process ServeLine link)
    pub process: Option<Arc<SubprocessLink>>,
    pub state: Arc<Mutex<Batch>>,
    closer: Arc<Closer>,
    pub memory_fit: Option<MemoryFit>,
    pub streams: i64,
    pub prefill_rows: Option<i64>,
    pub state_disk: bool,
    pub load_seconds: Option<f64>,
    pub engine_arguments: Vec<String>,
    pub worker_done: Arc<Event>,
}

impl BatchedEngineBackend {
    /// BatchedEngineBackend(executable, checkpoint, ...): the checks, the engine process, the ready event and the
    /// worker thread.
    pub fn start(options: BatchOptions) -> SchedResult<Arc<BatchedEngineBackend>> {
        Self::start_inner(options, None)
    }

    /// Start a BatchedEngineBackend over a custom EngineLink (for example, an in-process `crucible_ffi::ServeLine`
    /// link or a test relay). The factory receives the engine argv, environment, and shared observer.
    pub fn start_with_link<F>(options: BatchOptions, make_link: F) -> SchedResult<Arc<BatchedEngineBackend>>
    where
        F: FnOnce(&[String], &Environ, Arc<Shared>) -> SchedResult<Arc<dyn EngineLink>> + 'static,
    {
        Self::start_inner(options, Some(Box::new(make_link)))
    }

    #[allow(clippy::type_complexity)]
    fn start_inner(
        options: BatchOptions,
        custom_link: Option<Box<dyn FnOnce(&[String], &Environ, Arc<Shared>) -> SchedResult<Arc<dyn EngineLink>>>>,
    ) -> SchedResult<Arc<BatchedEngineBackend>> {
        let load_start = std::time::Instant::now();
        let mut plan = plan(&options)?;
        let environ = options.environ.clone().unwrap_or_else(os_environ);
        let checkpoint = Path::new(&options.checkpoint);
        let clock = options.clock.clone().unwrap_or_else(|| Arc::new(SystemClock));
        let sink = options.sink.clone().unwrap_or_else(|| Arc::new(StderrSink));
        let config = EngineConfig {
            context: options.context,
            stop_ids: family_stop_ids(checkpoint),
            markers: family_markers(checkpoint),
            engine_id: lines::file_id(Path::new(&options.executable)),
            lookup: options.lookup,
            draft_detail: options.draft_detail,
            log_prefix_cache: super::backend::log_prefix_cache_enabled(
                options.log_prefix_cache,
                environ.get(super::backend::LOG_PREFIX_CACHE_ENV).map(String::as_str),
            ),
            event_capacity: plan.event_capacity,
            bounds_think_cap: false,
            counts_stall: true,
            ..EngineConfig::default()
        };
        let mut shared = Shared::new(config, clock, sink);
        let nano = plan.engine_options.iter().any(|arg| arg == "--lora" || arg.starts_with("--lora="))
            && crate::cli::nemochonk::is_nano(checkpoint);
        shared.pd = super::pd::Router::from_options_for_model(&mut plan.engine_options, &shared.work_ready, nano)?;
        if let Some(pixels) = &options.pixels {
            shared.pixels = pixels.clone();
        }
        let shared = Arc::new(shared);
        let mut arguments = vec![
            options.executable.clone(),
            "serve".into(),
            options.checkpoint.clone(),
            "--ctx".into(),
            options.context.to_string(),
        ];
        arguments.extend(plan.engine_options.iter().cloned());
        let environment = serve_environment(&environ, checkpoint);
        let argv = match &options.launcher {
            Some(prefix) => prefix.iter().cloned().chain(arguments.iter().skip(1).cloned()).collect(),
            None => arguments.clone(),
        };
        let streams = shared.pd.as_ref().and_then(|router| router.streams());
        if streams.is_some() && (custom_link.is_some() || options.launcher.is_some()) {
            return Err(SchedError::value("USB4 transport requires a direct subprocess engine"));
        }
        let (process, link): (Option<Arc<SubprocessLink>>, Arc<dyn EngineLink>) = match custom_link {
            Some(make) => (None, make(&argv, &environment, shared.clone())?),
            None => {
                let p = SubprocessLink::spawn_with_streams(&argv, &environment, shared.clone(), streams)?;
                let l: Arc<dyn EngineLink> = p.clone();
                (Some(p), l)
            }
        };
        let closer = Arc::new(Closer { shared: shared.clone(), link: link.clone(), worker: Mutex::new(None) });
        let mut check = ReadyCheck::for_plan(&options, &plan);
        let ready = shared
            .next_event(link.as_ref())
            .and_then(|ready| {
                let mut config = shared.config_mut();
                check.validate(&mut config, &ready)?;
                options.confirm_lora(&config)?;
                options.confirm_vision(&mut config, &ready)?;
                if shared.pd.is_some() {
                    super::pd::validate_model(&config)?;
                }
                Ok(ready)
            })
            .inspect_err(|_| {
                // Preserve the original startup error even if cleanup fails.
                let _ = closer.close();
            })?;
        let dsv41_wants_engram_map = matches!(ready.get("engram_token_map"), Some(Value::Bool(true)));
        if dsv41_wants_engram_map && shared.config().policy().requires_engram_map {
            if let Err(error) = Self::install_dsv41_engram_token_map(checkpoint, link.as_ref(), &shared) {
                let _ = closer.close();
                return Err(error);
            }
        }
        lock(&shared.watch).measure_gaps = true;
        let mut batch = Batch::new(shared.clone(), link.clone());
        batch.expected_contexts = check.expected_contexts.clone();
        batch.free_contexts = check.free_contexts.clone();
        batch.slot_lru.configure_slots(&check.free_contexts, shared.clock.monotonic());
        batch.prefill_rows = check.prefill_rows;
        batch.kv_pool_op = shared.config().kv_pool_op;
        batch.kv_pool_release_op = shared.config().kv_pool_release_op;
        let exact_mode = environ.get("CRUCIBLE_EXACT").is_some_and(|v| v == "1");
        let (prefix_grid, prefix_min_cut) = shared.config().policy().prefix_admission_plan(
            options.conversation_cache_mib,
            batch.kv_pool_op,
            check.streams,
            check.prefill_rows,
            exact_mode,
        );
        batch.prefix_grid = prefix_grid;
        batch.prefix_min_cut = prefix_min_cut;
        batch.prefill_batch_op = check.prefill_batch;
        batch.prefill_batch_rows = check.prefill_batch_rows;
        batch.streams = check.streams;
        batch.output_timeout = options.output_timeout;
        batch.packed_op = options.packed_op.clone();
        batch.pack_enter = plan.pack_enter;
        batch.packed_rows = environ.get("CRUCIBLE_PACKED_ROWS").cloned().unwrap_or_default();
        batch.spec_span = spec_span_rows(environ.get("CRUCIBLE_SPEC_SPAN").map(String::as_str).unwrap_or(""));
        batch.prefill_interleave = if check.prefill_interleave { options.prefill_interleave } else { 0 };
        batch.prefill_adapt = plan.prefill_adapt;
        batch.interleave_min_rows = options.interleave_min_rows;
        apply_interleave_event_capacity(&shared, &batch);
        batch.state_disk = check.state_disk;
        batch.stage_job = check.stage_job;
        if batch.kv_pool_op {
            // L1: Prime initial snapshot synchronously before server health goes 200 so early
            // GET /v1/crucible/kv-pool polls never race with a prefill and return supported: false.
            let _ = batch.refresh_kv_pool();
        }
        if let Some(t) = options.timings {
            batch.stage_min_tokens = t.stage_min_tokens;
            batch.stage_wait_seconds = t.stage_wait_seconds;
            batch.keep_seconds = t.keep_seconds;
            batch.stage_cold_tokens_per_s = t.stage_cold_tokens_per_s;
        }
        let state = Arc::new(Mutex::new(batch));
        let worker_done = Arc::new(Event::new());
        let load_seconds = Some(load_start.elapsed().as_secs_f64());
        let backend = Arc::new(BatchedEngineBackend {
            pro: calibrated_host(&environ, &ready),
            shared: shared.clone(),
            link,
            process,
            state: state.clone(),
            closer: closer.clone(),
            memory_fit: check.memory_fit.clone(),
            streams: check.streams,
            prefill_rows: check.prefill_rows,
            state_disk: check.state_disk,
            load_seconds,
            engine_arguments: arguments,
            worker_done: worker_done.clone(),
        });
        let handle = spawn_worker_or_close(&backend.closer, || {
            std::thread::Builder::new().name("batch-worker".into()).spawn(move || {
                work(&shared, &state, &closer, &worker_done);
            })
        })?;
        *lock(&backend.closer.worker) = Some(handle);
        Ok(backend)
    }

    /// Compute and install the tokenizer-derived compressed Engram token map for DeepSeek-V4.1 checkpoints
    /// before the first request runs so n-gram hashes match upstream `inference/engram.py`.
    fn install_dsv41_engram_token_map(checkpoint: &Path, link: &dyn EngineLink, shared: &Shared) -> SchedResult<()> {
        let Ok(cfg) = crate::cli::formats::deepseekv41_config(checkpoint) else {
            return Ok(());
        };
        if cfg.engram_layer_ids.is_empty() || crucible_chat::tokenizer::find_tokenizer_json(checkpoint).is_none() {
            return Ok(());
        }
        let tok = crucible_chat::deepseekv41::DeepseekV41Tokenizer::load(checkpoint)
            .map_err(|e| SchedError::protocol(&format!("DeepSeek-V4.1 tokenizer load failed for Engram map: {e}")))?;
        let (lookup, compressed_vocab) = tok
            .build_engram_token_map()
            .map_err(|e| SchedError::protocol(&format!("DeepSeek-V4.1 Engram token map build failed: {e}")))?;
        if lookup.len() as i64 != cfg.vocab_size || compressed_vocab as i64 != cfg.engram_compressed_vocab_size {
            return Err(SchedError::protocol(&format!(
                "DeepSeek-V4.1 Engram compressed vocab mismatch: tokenizer produced {compressed_vocab} (len {}), config expects {} (vocab {})",
                lookup.len(),
                cfg.engram_compressed_vocab_size,
                cfg.vocab_size
            )));
        }
        let mut line = String::with_capacity(lookup.len() * 6 + 48);
        line.push_str(r#"{"op":"set_engram_token_map","ids":["#);
        for (i, cid) in lookup.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            use std::fmt::Write as _;
            let _ = write!(&mut line, "{cid}");
        }
        line.push_str("]}");
        link.send_owned(line)?;
        let ev = shared.next_event(link)?;
        match ev.get("event").and_then(Value::as_str) {
            Some("batch_end") if ev.get("op").and_then(Value::as_str) == Some("set_engram_token_map") => Ok(()),
            Some("error") => {
                let msg = ev.get("error").and_then(Value::as_str).unwrap_or("set_engram_token_map failed");
                Err(SchedError::protocol(&format!("DeepSeek-V4.1 Engram map rejected: {msg}")))
            }
            other => Err(SchedError::protocol(&format!(
                "Unexpected event {other:?} while installing DeepSeek-V4.1 Engram token map."
            ))),
        }
    }

    /// server/batch_backend.py: BatchedEngineBackend.submit. Speculation checks, then the token admission of the
    /// queue (503 when full), then EngineBackend.submit.
    pub fn submit_job(&self, ids: &[i64], request: &Request, options: &SubmitOptions) -> SchedResult<Arc<SchedJob>> {
        batch_submit(&self.shared, ids, request, options)
    }

    /// server/backend.py: continue_job. A held job gives its slot to the continuation (append.rs). Otherwise queue the
    /// continuation (linked to job), then cancel job.
    pub fn continue_with(
        &self,
        job: &Arc<SchedJob>,
        ids: &[i64],
        request: &Request,
        options: &SubmitOptions,
    ) -> SchedResult<Arc<SchedJob>> {
        batch_continue(&self.shared, job, ids, request, options)
    }

    /// session_counts(): (busy sessions, sessions)
    pub fn counts(&self) -> (i64, i64) {
        (self.shared.active_count.load(std::sync::atomic::Ordering::Relaxed) as i64, self.streams)
    }

    /// close()
    pub fn close(&self) -> SchedResult<()> {
        self.closer.close()
    }

    /// The worker state, for a check (a test reads active, free_contexts, ...).
    pub fn with_state<R>(&self, f: impl FnOnce(&mut Batch) -> R) -> R {
        f(&mut lock(&self.state))
    }

    pub fn fatal_text(&self) -> Option<String> {
        self.shared.fatal()
    }

    pub fn pending_tokens(&self) -> i64 {
        self.shared.pending_tokens()
    }

    pub fn context_value(&self) -> i64 {
        self.shared.config().context
    }
}

/// server/batch_backend.py: BatchedEngineBackend.submit on the shared state.
pub fn batch_submit(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    batch_submit_checked(shared, ids, request, options, &mut || false)
}

// Keep startup identity in scheduler metadata only. Request fields go to the
// engine, which independently derives its tenant from the loaded weights.
fn build_job(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    let job = super::backend::build_job(shared, ids, request, options)?;
    if let Some(lora) = &shared.config().lora {
        Batch::bind_lora(&job, lora);
    }
    Ok(job)
}

/// BatchedEngineBackend.continue_with on the shared state.
pub fn batch_continue(
    shared: &Shared,
    job: &Arc<SchedJob>,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    let options = SubmitOptions { after: Some(job.clone()), ..options.clone() };
    if job.is_held() && !job.is_cancelled() {
        let follow = build_job(shared, ids, batched_request(request)?.as_ref(), &options)?;
        super::append::enqueue_append(shared, &follow)?;
        return Ok(follow);
    }
    let follow = batch_submit(shared, ids, request, &options)?;
    job.cancel_job();
    Ok(follow)
}

/// The speculation settings that the batched engine runs, or a 400 for the ones that only serial mode has.
fn batched_request(request: &Request) -> SchedResult<Cow<'_, Request>> {
    let mut request = Cow::Borrowed(request);
    if request.spec != 0 && request.max_tokens > 1 {
        // G6a: solo speculative steps with one fixed head; serial serve is the reference.
        let serial_only: Vec<(&str, &str)> = [
            ("draft_head full", "draft_head 64k", request.draft_head != "64k"),
            ("draft_adapt 1", "draft_adapt 0", request.draft_adapt == Some(1)),
            ("draft_q 0", "draft_q above 0", request.draft_q.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)),
        ]
        .iter()
        .filter(|(_, _, bad)| *bad)
        .map(|(n, f, _)| (*n, *f))
        .collect();
        if !serial_only.is_empty() {
            let names: Vec<&str> = serial_only.iter().map(|(n, _)| *n).collect();
            let fixes: Vec<&str> = serial_only.iter().map(|(_, f)| *f).collect();
            return Err(SchedError::Api(ApiError::param(
                format!("The batched server does not support {}. Use {}, or start the server with --serial (rollback only).", names.join(", "), fixes.join(", ")),
                "spec",
            )));
        }
        if request.draft_adapt != Some(0) {
            request.to_mut().draft_adapt = Some(0);
        }
    }
    Ok(request)
}

fn check_submission(gone: bool) -> SchedResult<()> {
    if gone {
        return Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe).into());
    }
    Ok(())
}

// Preparation can take time. Check again before the queue takes ownership of the jobs and their pixel files.
fn enqueue_checked(
    shared: &Shared,
    job: &Arc<SchedJob>,
    reservation: Reservation<'_>,
    gone: &mut dyn FnMut() -> bool,
) -> SchedResult<()> {
    let ticket_closed = job.payload.fields.contains_key("pd_ticket") && shared.closed.is_set();
    check_submission(ticket_closed || gone()).inspect_err(|_| super::fork::remove_pixels(job))?;
    enqueue(shared, job, Some(reservation))?;
    shared.work_ready.set();
    Ok(())
}

fn batch_submit_checked(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
    gone: &mut dyn FnMut() -> bool,
) -> SchedResult<Arc<SchedJob>> {
    check_submission(gone())?;
    let request = batched_request(request)?;
    let reservation = if options.after.is_some() {
        Reservation::for_continuation(shared, ids.len() as i64)?
    } else {
        Reservation::new(shared, ids.len() as i64)?
    };
    let mut job = build_job(shared, ids, &request, options)?;
    if let Some(router) = &shared.pd {
        router.dispatch(&mut job, ids, &request, options, &mut || shared.closed.is_set() || gone())?;
    }
    enqueue_checked(shared, &job, reservation, gone)?;
    Ok(job)
}

/// The choices of an n > 1 request as one queue entry: one leader and its siblings (fork.rs). They have the same prompt
/// and options.
pub fn batch_submit_choices(
    shared: &Shared,
    ids: &[i64],
    requests: &[Request],
    options: &SubmitOptions,
    gone: &mut dyn FnMut() -> bool,
) -> SchedResult<Vec<Arc<SchedJob>>> {
    check_submission(gone())?;
    let requests = requests.iter().map(batched_request).collect::<SchedResult<Vec<_>>>()?;
    let (first, rest) = requests.split_first().ok_or_else(|| SchedError::value("no choices"))?;
    let reservation = Reservation::new(shared, ids.len() as i64)?;
    let mut leader = build_job(shared, ids, first, options)?;
    if let Some(router) = &shared.pd {
        // Only the leader can use a remote prefill. The dispatch can replace the job.
        router.dispatch(&mut leader, ids, first, options, &mut || shared.closed.is_set() || gone())?;
    }
    // The ID of the request belongs to the leader. Each sibling gets its own at its open.
    let options = SubmitOptions { fork_of: Some(leader.clone()), request_id: None, ..options.clone() };
    let mut siblings = vec![];
    for request in rest {
        match build_job(shared, ids, request, &options) {
            Ok(job) => siblings.push(job),
            Err(error) => {
                leader.set_siblings(siblings);
                super::fork::remove_pixels(&leader);
                return Err(error);
            }
        }
    }
    leader.set_siblings(siblings.clone());
    enqueue_checked(shared, &leader, reservation, gone)?;
    siblings.insert(0, leader);
    Ok(siblings)
}

/// server/batch_backend.py: _work. The worker loop; an error fails the backend and closes it.
fn work(shared: &Arc<Shared>, state: &Arc<Mutex<Batch>>, closer: &Closer, worker_done: &Arc<Event>) {
    let _done = WorkerDoneGuard::new(shared.clone(), worker_done.clone(), WORKER_FAILED);
    let result = loop {
        if shared.closed.is_set() {
            break Ok(());
        }
        let mut batch = lock(state);
        match batch.work_once() {
            Err(error) => break Err(error),
            Ok(true) => {}
            Ok(false) => {
                if batch.ping_due() {
                    if let Err(error) = batch.ping() {
                        break Err(error);
                    }
                } else {
                    drop(batch);
                    // Retain the timer for disk polls, continuations and full output queues.
                    // A submit between the empty check and the wait leaves the event set.
                    shared.work_ready.wait(0.005);
                    shared.work_ready.clear();
                }
            }
        }
    };
    if let Err(error) = result {
        if !shared.closed.is_set() {
            shared.emit(&lines::worker_error_line(&error));
            stop_cause(shared, &error, WORKER_FAILED);
            if let Err(close_error) = closer.close() {
                // Python lets this escape the thread (threading.excepthook prints it); the log keeps its type.
                shared.emit(&lines::worker_error_line(&close_error));
            }
        }
    }
    lock(state).finish();
}

fn submission_error(shared: &Shared, error: SchedError, gone: &mut dyn FnMut() -> bool) -> Fail {
    match error {
        // Shutdown also interrupts a remote ticket wait. A connected caller still owns an HTTP reply.
        SchedError::Os { kind: "BrokenPipeError", .. } if shared.closed.is_set() && !gone() => {
            Fail::Api(ApiError::status("The engine is not available. Check its stderr log.", 503))
        }
        SchedError::Os { kind: "BrokenPipeError", .. } => Fail::Gone("BrokenPipeError"),
        other => other.into(),
    }
}

impl Backend for BatchedEngineBackend {
    fn reserve_request_id(&self) -> Option<u64> {
        Some(self.shared.claim_request_id(1))
    }
    fn experimental_pro(&self) -> Option<(&Dict, f64, bool)> {
        self.pro.as_ref().map(|(event, high, exact)| (event, *high, *exact))
    }

    fn submit_checked(
        &self,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        let job = batch_submit_checked(&self.shared, ids, request, &SubmitOptions::from_dict(options), gone)
            .map_err(|error| submission_error(&self.shared, error, gone))?;
        Ok(job)
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let job = self.submit_job(ids, request, &SubmitOptions::from_dict(options))?;
        Ok(job)
    }
    fn submit_choices(
        &self,
        ids: &[i64],
        requests: &[Request],
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<Vec<JobRef>> {
        let jobs = batch_submit_choices(&self.shared, ids, requests, &SubmitOptions::from_dict(options), gone)
            .map_err(|error| submission_error(&self.shared, error, gone))?;
        Ok(jobs.into_iter().map(|job| job as JobRef).collect())
    }
    fn has_continue_job(&self) -> bool {
        true
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let first = self.shared.find_job(first).ok_or_else(|| {
            crate::error::Fail::unexpected("AttributeError", "backend.continue_job: not a job of this backend")
        })?;
        let job = self.continue_with(&first, ids, request, &SubmitOptions::from_dict(options))?;
        Ok(job)
    }
    fn context(&self) -> Value {
        Value::Int(self.context_value())
    }
    fn session_counts(&self) -> Option<Value> {
        let (busy, total) = self.counts();
        Some(Value::List(vec![Value::Int(busy), Value::Int(total)]))
    }
    fn choice_slots(&self) -> i64 {
        if self.shared.config().kv_pool_op { crate::api::MAX_CHOICES } else { self.streams }
    }
    fn health_load(&self) -> crate::traits::Load {
        let (active, queued) = self.shared.request_load();
        let sessions = (!self.shared.config().kv_pool_op).then_some(self.streams);
        crate::traits::Load { active, queued, sessions }
    }
    fn fatal(&self) -> Value {
        self.shared.fatal().map(Value::Str).unwrap_or(Value::Null)
    }
    fn disk_progress_at(&self) -> f64 {
        lock(&self.shared.watch).disk_progress_at
    }
    fn trace_since(&self, since: f64) -> Res<Value> {
        Ok(Value::List(self.shared.trace.since(since).iter().map(|e| Value::Dict(e.to_dict())).collect()))
    }
    fn ablate_request(&self) -> bool {
        self.shared.config().ablate_request
    }
    fn loop_request(&self) -> bool {
        self.shared.config().loop_request
    }
    fn loop_max_passes(&self) -> i64 {
        self.shared.config().loop_max_passes
    }
    fn loop_pass_banks(&self) -> i64 {
        self.shared.config().loop_pass_banks
    }
    fn loop_ctx(&self) -> i64 {
        self.shared.config().loop_ctx
    }
    fn constraint_ready(&self) -> bool {
        self.shared.config().constraint_ready
    }
    fn sampling_limits(&self) -> crate::traits::SamplingLimits {
        self.shared.config().sampling_limits()
    }
    fn output_sampling_ready(&self) -> bool {
        self.shared.config().output_sampling_ready
    }
    fn model_vocab(&self) -> Res<i64> {
        Ok(self.shared.config().model.vocab)
    }
    fn model_info_vocab(&self) -> i64 {
        self.shared.config().model.vocab
    }
    fn record_finish_outcome(&self, session_key: u64, finish_reason: &str) {
        let outcome = super::slot_lru::SlotFinishReason::from_finish_reason(Some(finish_reason), false);
        self.shared.push_slot_outcome(session_key, outcome);
    }
    fn pending_tokens(&self) -> i64 {
        self.shared.pending_tokens()
    }
    fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
        self.shared.prom.snapshot()
    }
    fn engine_identity(&self) -> Option<crate::traits::EngineIdentity> {
        let cfg = self.shared.config();
        Some(crate::traits::EngineIdentity {
            arch: cfg.model.arch.clone(),
            vocab: cfg.model.vocab,
            layers: cfg.model.layers,
            hidden: cfg.model.hidden,
            context: cfg.context,
            streams: self.streams,
            prefill_rows: self.prefill_rows,
            engine_id: cfg.engine_id.clone(),
            lora: cfg.lora.clone(),
            kv_pool_op: cfg.kv_pool_op,
            append_op: cfg.append_op,
            constraint_ready: cfg.constraint_ready,
            state_disk: self.state_disk,
            load_seconds: self.load_seconds,
        })
    }
    fn kv_pool_snapshot(&self) -> Option<Dict> {
        if !self.shared.config().kv_pool_op || self.shared.closed.is_set() {
            return None;
        }
        let now = self.shared.clock.monotonic();
        if let Some((at, snap)) = lock(&self.shared.kv_pool_cache).as_ref() {
            if now - *at < 0.4 {
                return Some(snap.clone());
            }
        }
        // L1: Only clear kv_pool_ready when transitioning requested false -> true so concurrent
        // pollers do not race-clear an in-flight worker refresh wakeup.
        if !self.shared.kv_pool_requested.swap(true, std::sync::atomic::Ordering::AcqRel) {
            self.shared.kv_pool_ready.clear();
            self.shared.work_ready.set();
        }
        // Wait briefly for a fresh non-blocking worker tick, never stalling HTTP behind long prefills.
        self.shared.kv_pool_ready.wait(0.15);
        lock(&self.shared.kv_pool_cache).as_ref().map(|(_, snap)| snap.clone())
    }
    fn kv_pool_release(&self, target_segments: u32) -> Res<Option<Dict>> {
        if !self.shared.config().kv_pool_release_op {
            return Ok(None);
        }
        // The worker answers after the engine command that runs now, for example a prefill chunk.
        Ok(Some(self.shared.release_kv_pool(target_segments, KV_POOL_RELEASE_TIMEOUT)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lora_ready_must_match_the_requested_adapter_and_exact_scale() {
        let options = BatchOptions {
            engine_options: ["--lora", "adapter", "--lora-scale", "0.75"].map(String::from).to_vec(),
            ..Default::default()
        };
        let mut cfg = EngineConfig::default();
        assert!(options.confirm_lora(&cfg).is_err());
        cfg.lora = Some(crate::traits::LoraIdentity {
            sha256: [12; 32], scale: 0.75, rank: 32, registered_modules: 4, active_modules: 3,
        });
        assert!(options.confirm_lora(&cfg).is_ok());
        assert!(BatchOptions::default().confirm_lora(&cfg).is_err());
        cfg.lora.as_mut().unwrap().scale = 0.75_f32.next_up();
        assert!(options.confirm_lora(&cfg).is_err());
    }

    #[test]
    fn lora_startup_binding_reaches_all_batch_choices() {
        let shared = crate::sched::testkit::scripted().batch.shared;
        shared.config_mut().lora = Some(crate::traits::LoraIdentity {
            sha256: [3; 32], scale: 0.25, rank: 4, registered_modules: 2, active_modules: 1,
        });
        let request = Request::new("chat", "crucible", 8, 0);
        let opts = SubmitOptions::new();
        let ids = [1, 2, 3];
        let single = batch_submit(&shared, &ids, &request, &opts).unwrap();
        let jobs = batch_submit_choices(&shared, &ids, &[request.clone(), request], &opts, &mut || false).unwrap();
        assert!(Batch::startup_lora(&single).is_some());
        for job in jobs {
            assert_eq!(Batch::startup_lora(&job), Batch::startup_lora(&single));
            assert_eq!(Batch::job_session_key(&job), Batch::job_session_key(&single));
            assert!(!job.payload.fields.contains_key("startup_lora"));
        }
    }

    #[test]
    fn batched_request_borrows_unless_it_changes_the_draft_policy() {
        for (spec, max_tokens, adapt) in [(0, 8, None), (7, 1, Some(1)), (7, 8, Some(0)), (7, 8, None)] {
            let mut req = Request::new("chat", "crucible", max_tokens, spec);
            req.draft_adapt = adapt;
            req.messages.push(Value::Dict(crate::dict! {"role" => "user", "content" => "hello"}));
            req.tools.push(Value::Dict(crate::dict! {"type" => "function"}));
            req.images.push(crate::vision::VisionImage {
                height: 32,
                width: 32,
                unit: 32,
                row_end: false,
                downsample_ratio: 0,
                rgb: Arc::from([0; 32 * 32 * 3]),
                digest: "ab".repeat(32),
            });
            let checked = batched_request(&req).unwrap();
            let changed = spec != 0 && max_tokens > 1 && adapt.is_none();
            assert_eq!(checked.draft_adapt, if changed { Some(0) } else { adapt });
            assert_eq!(req.draft_adapt, adapt);
            if !changed {
                assert_eq!(checked.messages.as_ptr(), req.messages.as_ptr());
                assert_eq!(checked.tools.as_ptr(), req.tools.as_ptr());
                assert_eq!(checked.images.as_ptr(), req.images.as_ptr());
            }
        }
    }

    #[test]
    fn batched_request_choices_keep_wire_bytes_turns_and_order() {
        use crate::sched::testkit::scripted;
        use crucible_chat::pyjson::dumps;

        let state = scripted();
        state.clock.set(42.0);
        let shared = state.batch.shared;
        let ids = [11, 12, 13];
        let opts = SubmitOptions::new();
        for (spec, adapt) in [(0, None), (7, None), (7, Some(0))] {
            let mut req = Request::new("chat", "crucible", 8, spec);
            req.draft_adapt = adapt;
            req.choice_seeds = vec![89, 37, 91];
            let choices = req.choices();
            let jobs = batch_submit_choices(&shared, &ids, &choices, &opts, &mut || false).unwrap();
            assert_eq!(jobs.len(), choices.len());
            assert!(Arc::ptr_eq(&shared.jobs.get_nowait().unwrap(), &jobs[0]));
            assert!(shared.jobs.is_empty());
            for (job, mut expected) in jobs.iter().zip(choices) {
                if spec != 0 {
                    expected.draft_adapt = Some(0);
                }
                let reference = build_job(&shared, &ids, &expected, &opts).unwrap();
                let wire = reference.payload.prompt.as_ref().unwrap().line();
                assert_eq!(job.payload.prompt.as_ref().unwrap().line(), wire);
                let turn = |j: &SchedJob| dumps(&Value::Dict(lock(&j.turn).clone()));
                assert_eq!(turn(job), turn(&reference));
            }
        }
    }

    #[test]
    fn batched_request_checks_each_choice_before_admission() {
        let shared = crate::sched::testkit::scripted().batch.shared;
        lock(&shared.admission).limit = 0;
        let valid = Request::new("chat", "crucible", 8, 7);
        let invalid = Request { draft_head: "full".into(), draft_q: 0.0, draft_adapt: Some(1), ..valid.clone() };
        let choices = [valid, invalid];
        let result = batch_submit_choices(&shared, &[11], &choices, &SubmitOptions::new(), &mut || false);
        let Err(SchedError::Api(err)) = result else { panic!("expected a speculation error") };
        assert_eq!((err.status, err.param.as_deref()), (400, Some("spec")));
        assert_eq!(
            err.message,
            concat!(
                "The batched server does not support draft_head full, draft_adapt 1, draft_q 0. ",
                "Use draft_head 64k, draft_adapt 0, draft_q above 0, or start the server with --serial (rollback only)."
            )
        );
        assert!(shared.jobs.is_empty());
        assert_eq!(shared.pending_tokens(), 0);
    }

    #[test]
    fn cancelled_submission_never_enters_the_local_queue() {
        use crate::sched::testkit::{request, scripted};

        for choices in [1, 3] {
            for cancel_at in [1, 2] {
                let shared = scripted().batch.shared;
                let opts = SubmitOptions::new();
                let mut polls = 0;
                let mut gone = || {
                    polls += 1;
                    polls >= cancel_at
                };
                let result = if choices == 1 {
                    batch_submit_checked(&shared, &[42], &request(3), &opts, &mut gone).map(drop)
                } else {
                    batch_submit_choices(&shared, &[42], &vec![request(3); choices], &opts, &mut gone).map(drop)
                };
                assert_eq!(result.unwrap_err().type_name(), "BrokenPipeError");
                assert_eq!(shared.jobs.qsize(), 0);
                assert_eq!(shared.pending_tokens(), 0);
            }
        }
    }

    #[test]
    fn cancelled_submission_reports_a_disconnect_to_the_handler() {
        use crate::sched::testkit::{fake_options, request, start};

        let local = start(fake_options(&[]));
        let opts = Dict::new();
        let single = local.backend.submit_checked(&[42], &request(3), &opts, &mut || true);
        let choices = local.backend.submit_choices(&[42], &[request(3), request(3)], &opts, &mut || true);
        assert!(matches!(single, Err(crate::error::Fail::Gone(_))));
        assert!(matches!(choices, Err(crate::error::Fail::Gone(_))));
    }

    #[test]
    fn pd_disabled_uses_local_path_without_router_resources() {
        use crate::sched::testkit::{collect, fake_options, request, start, Scratch};

        let scratch = Scratch::new();
        let opts = fake_options(&[("FAKE_COMMAND_LOG", &scratch.file("commands"))]);
        let local = start(opts);
        // None means the router (including its key, socket path and history) is
        // never allocated. No producer or receiver thread can be started here.
        assert!(local.shared.pd.is_none());
        let job =
            batch_submit_checked(&local.shared, &[42], &request(3), &SubmitOptions::new(), &mut || false).unwrap();
        assert_eq!(collect(&job), [43, 44, 45]);
        let commands = scratch.read("commands");
        assert!(!commands.contains("pd_ticket"));
        assert!(local.shared.pd.is_none());
    }

    #[test]
    fn shutdown_interrupts_submit_waiting_on_producer() {
        use crate::sched::testkit::{fake_options, request_kind, start, Scratch};
        use std::io::Read;
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let scratch = Scratch::new();
        let key = scratch.file("key");
        std::fs::write(&key, [42; 32]).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let config = scratch.file("pd.json");
        let json = format!(
            r#"{{
            "role":"recv","control":"{addr}","bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","port":23450,"key-file":{},
            "identity":"{}","threshold":1
        }}"#,
            crucible_chat::pyjson::dumps(&Value::str(&key)),
            "a".repeat(64)
        );
        std::fs::write(&config, json).unwrap();
        let mut opts = fake_options(&[]);
        opts.engine_options = vec!["--pd-config".into(), config];
        let server = start(opts);
        let req = request_kind(r#"{"prompt":"x","temperature":0,"spec":0,"max_tokens":2}"#, "completion");
        std::thread::scope(|scope| {
            let submit = scope.spawn(|| server.submit_job(&[1, 2, 3], &req, &SubmitOptions::new()));
            let until = Instant::now() + Duration::from_secs(5);
            let mut socket = loop {
                match listener.accept() {
                    Ok((s, _)) => break s,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => {
                        std::thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("missing handshake: {e}"),
                }
            };
            socket.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
            socket.read_exact(&mut [0; 32]).unwrap();
            // No server reply and no HTTP disconnect. Only shutdown can wake
            // the submitter before the normal handshake timeout.
            let start = Instant::now();
            server.shared.closed.set();
            assert!(submit.join().unwrap().is_err());
            assert!(start.elapsed() < Duration::from_secs(1));
            assert_eq!(socket.read(&mut [0]).unwrap(), 0);
            // A connected caller still needs an HTTP reply if shutdown interrupts remote admission.
            let opts = Dict::new();
            let single = server.backend.submit_checked(&[1, 2, 3], &req, &opts, &mut || false);
            assert!(matches!(single, Err(Fail::Api(e)) if e.status == 503));
            let group = server.backend.submit_choices(&[1, 2, 3], &[req.clone(), req.clone()], &opts, &mut || false);
            assert!(matches!(group, Err(Fail::Api(e)) if e.status == 503));
            assert_eq!(server.pending_tokens(), 0);
        });
    }

    #[test]
    fn stale_pd_hint_closes_before_prefill_and_retries_once_without_blocking_peers() {
        use crate::sched::testkit::{collect, fake_options, request_kind, start, Scratch};
        use std::io::Read;
        use std::net::TcpListener;
        use std::time::{Duration, Instant};

        let scratch = Scratch::new();
        let key = scratch.file("key");
        std::fs::write(&key, [42; 32]).unwrap();
        std::fs::set_permissions(&key, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let config = scratch.file("pd.json");
        let json = format!(
            r#"{{
            "role":"recv","control":"{addr}","bind":"127.0.0.2,127.0.0.4",
            "peer":"127.0.0.1,127.0.0.3","port":23450,"key-file":{},
            "identity":"{}","threshold":4
        }}"#,
            crucible_chat::pyjson::dumps(&Value::str(&key)),
            "a".repeat(64)
        );
        std::fs::write(&config, json).unwrap();
        let mut opts = fake_options(&[("FAKE_COMMAND_LOG", &scratch.file("commands")), ("FAKE_SLOT_CONTEXTS", "128")]);
        opts.streams = 1;
        opts.engine_options = vec!["--pd-config".into(), config];
        let server = start(opts);
        let req = request_kind(r#"{"prompt":"x","temperature":0,"spec":0,"max_tokens":2}"#, "completion");
        let submit = |ids: &[i64]| server.submit_job(ids, &req, &SubmitOptions::new()).unwrap();

        // The fake engine never caches, but the completed turn populates the hint.
        assert_eq!(collect(&submit(&[1, 2, 3])), [4, 5]);
        let stale = submit(&[1, 2, 3, 6, 7]);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut socket = loop {
            match listener.accept() {
                Ok((s, _)) => break s,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(e) => panic!("missing remote retry: {e}"),
            }
        };
        socket.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        socket.read_exact(&mut [0; 32]).unwrap();
        // The producer is stalled. Another turn can use the only slot.
        assert_eq!(collect(&submit(&[10])), [11, 12]);
        drop(socket);
        assert_eq!(collect(&stale), [8, 9]);
        assert_eq!(server.pending_tokens(), 0);
        let commands = scratch.read("commands");
        let ops: Vec<_> = commands
            .lines()
            .map(|s| {
                let command = crucible_chat::pyjson::loads(s).unwrap();
                command.get("op").unwrap().as_str().unwrap().to_owned()
            })
            .collect();
        assert_eq!(
            ops,
            ["open", "prefill", "step", "open", "close", "open", "prefill", "step", "open", "prefill", "step"]
        );
        assert!(!commands.contains("pd_ticket"));
    }

    #[test]
    fn plan_accepts_up_to_16_streams_and_rejects_17() {
        for streams in [1, 4, 8, 12, 16] {
            let opts = BatchOptions { streams, ..BatchOptions::default() };
            let planned = plan(&opts).unwrap_or_else(|e| panic!("streams={streams} should plan: {e:?}"));
            assert_eq!(planned.expected_contexts.len(), streams as usize);
        }
        for bad in [0, 17] {
            let opts = BatchOptions { streams: bad, ..BatchOptions::default() };
            assert!(plan(&opts).is_err(), "streams={bad} must be rejected");
        }
    }

    #[test]
    fn muse_glimmer_ready_check_accepts_prefill_zero_default() {
        let ready_json = |ctx: i64, rows: i64| {
            crucible_chat::pyjson::loads(&format!(
                r#"{{"event":"ready","protocol":"batch-v1","context":{ctx},"streams":1,"prefill_rows":{rows},"slot_contexts":[{ctx}],"kv_pool":false,"kv_pool_release":false,"state_disk":false,"model":{{"arch":"muse_glimmer","vocab":202048,"eos":200001,"layers":52,"hidden":6656}}}}"#
            ))
            .unwrap()
        };
        for resolved in [256i64, 512, 2048] {
            let mut check = ReadyCheck {
                streams: 1,
                requested_prefill: Some(0),
                expected_contexts: vec![4096],
                requested_layout: (1, 4096, 0),
                ..ReadyCheck::default()
            };
            let mut config = EngineConfig { context: 4096, stop_ids: vec![200001], ..EngineConfig::default() };
            let ready = ready_json(4096, resolved);
            check.validate(&mut config, &ready).expect("muse_glimmer --prefill 0 should accept default grid");
            assert_eq!(check.prefill_rows, Some(resolved));
        }
        // Short contexts clamp the fast-mode default (2048) and exact-mode default (256) to ctx.
        for (ctx, resolved) in [(1024i64, 1024i64), (1024, 256), (128, 128)] {
            let mut check = ReadyCheck {
                streams: 1,
                requested_prefill: Some(0),
                expected_contexts: vec![ctx],
                requested_layout: (1, ctx, 0),
                ..ReadyCheck::default()
            };
            let mut config = EngineConfig { context: ctx, stop_ids: vec![200001], ..EngineConfig::default() };
            check
                .validate(&mut config, &ready_json(ctx, resolved))
                .unwrap_or_else(|e| panic!("ctx={ctx} resolved={resolved} should pass: {e:?}"));
            assert_eq!(check.prefill_rows, Some(resolved));
        }
        for (ctx, bad) in [(4096i64, 0i64), (4096, 1024), (4096, 4096), (1024, 2048)] {
            let mut check = ReadyCheck {
                streams: 1,
                requested_prefill: Some(0),
                expected_contexts: vec![ctx],
                requested_layout: (1, ctx, 0),
                ..ReadyCheck::default()
            };
            let mut config = EngineConfig { context: ctx, stop_ids: vec![200001], ..EngineConfig::default() };
            assert!(check.validate(&mut config, &ready_json(ctx, bad)).is_err(), "ctx={ctx} bad={bad} must fail");
        }
    }

    #[test]
    fn muse_glimmer_plan_forwards_zero_conversation_cache_mib_and_hy4_omits_it() {
        let root = std::env::temp_dir().join(format!("crucible-bb-mg-cache0-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mg = root.join("muse_glimmer");
        let hy4 = root.join("hy4");
        std::fs::create_dir_all(&mg).unwrap();
        std::fs::create_dir_all(&hy4).unwrap();
        std::fs::write(
            mg.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
        )
        .unwrap();
        std::fs::write(hy4.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();

        let mg_plan = plan(&BatchOptions {
            checkpoint: mg.to_string_lossy().into_owned(),
            streams: 1,
            context: 32768,
            conversation_cache_mib: 0,
            ..BatchOptions::default()
        })
        .expect("Muse-Glimmer plan with cache=0 must succeed");
        assert!(
            mg_plan.engine_options.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]),
            "Muse-Glimmer must forward --conversation-cache-mib 0: {:?}",
            mg_plan.engine_options
        );

        let hy4_plan = plan(&BatchOptions {
            checkpoint: hy4.to_string_lossy().into_owned(),
            streams: 1,
            context: 32768,
            conversation_cache_mib: 0,
            ..BatchOptions::default()
        })
        .expect("Hy4 plan with cache=0 must succeed");
        assert!(
            !hy4_plan.engine_options.iter().any(|a| a == "--conversation-cache-mib"),
            "Hy4 must not receive --conversation-cache-mib: {:?}",
            hy4_plan.engine_options
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ready_check_parses_cache_breakpoints_capability() {
        let with_cap = crucible_chat::pyjson::loads(
            r#"{"event":"ready","protocol":"batch-v1","context":4096,"streams":1,"prefill_rows":2048,"slot_contexts":[4096],"kv_pool":true,"cache_breakpoints":true,"model":{"arch":"qwen4_moe","vocab":248320,"eos":248044,"layers":40,"hidden":2048}}"#,
        )
        .unwrap();
        let without_cap = crucible_chat::pyjson::loads(
            r#"{"event":"ready","protocol":"batch-v1","context":4096,"streams":1,"prefill_rows":2048,"slot_contexts":[4096],"kv_pool":false,"model":{"arch":"qwen4_moe","vocab":248320,"eos":248044,"layers":40,"hidden":2048}}"#,
        )
        .unwrap();
        for (ready, expect_cap) in [(with_cap, true), (without_cap, false)] {
            let mut check = ReadyCheck {
                streams: 1,
                requested_prefill: Some(2048),
                expected_contexts: vec![4096],
                requested_layout: (1, 4096, 0),
                ..ReadyCheck::default()
            };
            let mut config = EngineConfig { context: 4096, stop_ids: vec![248044], ..EngineConfig::default() };
            check.validate(&mut config, &ready).unwrap();
            assert_eq!(config.cache_breakpoints_op, expect_cap);
        }
    }

    #[test]
    fn worker_spawn_error_closes_link_and_reaps_subprocess() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct SpyLink {
            shutdowns: AtomicUsize,
            joins: AtomicUsize,
        }

        impl EngineLink for SpyLink {
            fn send(&self, _line: &str) -> SchedResult<()> {
                Ok(())
            }
            fn recv(&self, _timeout: f64) -> Option<Value> {
                None
            }
            fn pid(&self) -> Option<u32> {
                None
            }
            fn poll(&self) -> Option<i64> {
                Some(0)
            }
            fn wait(&self, _timeout: f64) -> Option<i64> {
                Some(0)
            }
            fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
                self.shutdowns.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
            fn join_reader(&self, _timeout: f64) -> bool {
                self.joins.fetch_add(1, Ordering::SeqCst);
                true
            }
        }

        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(super::lines::CaptureSink::default()),
        ));
        let spy = Arc::new(SpyLink { shutdowns: AtomicUsize::new(0), joins: AtomicUsize::new(0) });
        let closer = Closer::new(shared.clone(), spy.clone());
        let err = spawn_worker_or_close(&closer, || Err(std::io::Error::from_raw_os_error(libc::EAGAIN)));
        assert!(err.is_err());
        assert!(shared.closed.is_set());
        assert_eq!(spy.shutdowns.load(Ordering::SeqCst), 1);
        assert_eq!(spy.joins.load(Ordering::SeqCst), 1);

        // Also verify with a live SubprocessLink that worker spawn failure terminates and reaps the child.
        let shared2 = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(super::lines::CaptureSink::default()),
        ));
        let process = SubprocessLink::spawn(
            &["/bin/sh".into(), "-c".into(), r#"printf '{"event":"ready"}\n'; exec sleep 60"#.into()],
            &os_environ(),
            shared2.clone(),
        )
        .expect("spawn");
        assert!(shared2.next_event(process.as_ref()).is_ok());
        process.set_term_seconds(0.2);
        let pid = process.pid().expect("pid") as libc::pid_t;
        let closer2 = Closer::new(shared2.clone(), process.clone());
        let err2 = spawn_worker_or_close(&closer2, || Err(std::io::Error::from_raw_os_error(libc::EAGAIN)));
        assert!(err2.is_err());
        assert!(shared2.closed.is_set());
        assert!(process.poll().is_some());
        assert!(process.stdin_closed());
        let mut status: libc::c_int = 0;
        // SAFETY: waitpid(WNOHANG) checks whether the child is already reaped.
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ECHILD));
    }

    #[test]
    fn batch_worker_panic_sets_fatal_notifies_waiting_job_and_signals_done() {
        use crate::sched::testkit::request;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct PanicOnSendLink {
            sent_ready: AtomicBool,
        }

        impl EngineLink for PanicOnSendLink {
            fn send(&self, _line: &str) -> SchedResult<()> {
                panic!("injected batch worker panic");
            }
            fn recv(&self, _timeout: f64) -> Option<Value> {
                if !self.sent_ready.swap(true, Ordering::SeqCst) {
                    return Some(
                        crucible_chat::pyjson::loads(
                            r#"{"event":"ready","protocol":"batch-v1","context":128,"streams":1,"prefill_rows":16,"slot_contexts":[128],"model":{"arch":"qwen4_moe","vocab":248320,"eos":248044,"layers":40,"hidden":2048}}"#,
                        )
                        .expect("ready json"),
                    );
                }
                None
            }
            fn pid(&self) -> Option<u32> {
                None
            }
            fn poll(&self) -> Option<i64> {
                Some(0)
            }
            fn wait(&self, _timeout: f64) -> Option<i64> {
                Some(0)
            }
            fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
                Ok(())
            }
            fn join_reader(&self, _timeout: f64) -> bool {
                true
            }
        }

        let opts = BatchOptions {
            context: 128,
            streams: 1,
            prefill: Some(16),
            sink: Some(Arc::new(super::lines::CaptureSink::default())),
            ..BatchOptions::default()
        };
        let backend = BatchedEngineBackend::start_with_link(opts, |_argv, _env, _shared| {
            Ok(Arc::new(PanicOnSendLink { sent_ready: AtomicBool::new(false) }))
        })
        .expect("start backend");
        let job = backend.submit_job(&[1, 2], &request(2), &SubmitOptions::new()).expect("submit job");

        let done = backend.worker_done.wait(2.0);
        let fatal = backend.fatal_text();
        let closed = backend.shared.closed.is_set();
        let ev = job.events.get_timeout(0.5);
        let _ = backend.close();

        assert!(done, "worker_done must be set when batch worker panics");
        assert_eq!(fatal.as_deref(), Some(WORKER_FAILED));
        assert!(closed, "shared.closed must be set when batch worker panics");
        let ev = ev.expect("waiting job must receive terminal error event");
        assert_eq!(ev.get("event").and_then(Value::as_str), Some("error"));
        assert_eq!(ev.get("error").and_then(Value::as_str), Some(WORKER_FAILED));
    }

    #[test]
    fn closer_runs_full_cleanup_and_returns_error_when_shutdown_fails() {
        use crate::sched::job::PixelFiles;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        struct SpyPixels {
            closes: AtomicUsize,
        }

        impl PixelStore for SpyPixels {
            fn write(&self, _images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>> {
                Err(SchedError::value("unused"))
            }
            fn close(&self) {
                self.closes.fetch_add(1, Ordering::SeqCst);
            }
        }

        struct FailingShutdownLink {
            joins: AtomicUsize,
        }

        impl EngineLink for FailingShutdownLink {
            fn send(&self, _line: &str) -> SchedResult<()> {
                Ok(())
            }
            fn recv(&self, _timeout: f64) -> Option<Value> {
                None
            }
            fn pid(&self) -> Option<u32> {
                None
            }
            fn poll(&self) -> Option<i64> {
                None
            }
            fn wait(&self, _timeout: f64) -> Option<i64> {
                None
            }
            fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
                Err(SchedError::Os { kind: "OSError", text: "injected shutdown failure".into() })
            }
            fn join_reader(&self, _timeout: f64) -> bool {
                self.joins.fetch_add(1, Ordering::SeqCst);
                true
            }
        }

        let pixels = Arc::new(SpyPixels { closes: AtomicUsize::new(0) });
        let mut shared = Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(super::lines::CaptureSink::default()),
        );
        shared.pixels = pixels.clone();
        let shared = Arc::new(shared);
        let link = Arc::new(FailingShutdownLink { joins: AtomicUsize::new(0) });
        let closer = Closer::new(shared.clone(), link.clone());

        let worker_exited = Arc::new(AtomicBool::new(false));
        let exited_flag = worker_exited.clone();
        let shared_w = shared.clone();
        let handle = std::thread::spawn(move || {
            shared_w.closed.wait(5.0);
            exited_flag.store(true, Ordering::SeqCst);
        });
        *lock(&closer.worker) = Some(handle);

        let result = closer.close();
        assert!(
            matches!(&result, Err(SchedError::Os { kind: "OSError", text }) if text.contains("injected shutdown failure")),
            "expected original shutdown error, got {result:?}"
        );
        assert_eq!(pixels.closes.load(Ordering::SeqCst), 1, "pixels.close() must run even when shutdown fails");
        assert!(worker_exited.load(Ordering::SeqCst), "worker thread must be joined even when shutdown fails");
        assert!(lock(&closer.worker).is_none(), "worker handle must be taken during close");
        assert_eq!(link.joins.load(Ordering::SeqCst), 1, "join_reader(10.0) must run even when shutdown fails");
    }
}
