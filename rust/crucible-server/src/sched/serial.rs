//! server/backend.py: EngineBackend, the serial worker (serve --serial): one request at a time over the JSON-line
//! protocol of the engine's plain serve mode. The shared parts (Job build, ownership, delivery, close, the reader and
//! _next) are in backend.rs and link.rs.
use super::backend::{
    build_job, engine_environment, enqueue, error_event, family_markers, family_stop_ids, os_environ, repo_root,
    validate_ready_base, with_private_runtime, EngineConfig, Environ, PixelStore, Shared, SubmitOptions, LOOKUP_DEPTH,
    QUEUED_SECONDS,
};
use super::batch_backend::{spawn_worker_or_close, Closer, WorkerDoneGuard};
use super::clock::{Clock, SystemClock};
use super::engine_messages::ENGINE_REJECTED;
use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, LineSink, StderrSink};
use super::link::{stop_cause, EngineLink, SubprocessLink};
use super::sync::{lock, Event};
use crate::error::{Fail, Res};
use crate::request::Request;
use crate::traits::{Backend, JobRef};
use crucible_chat::{Dict, Value};
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

/// The fatal text of a failed serial request (EngineBackend._work).
pub const SERIAL_FAILED: &str = "The engine request failed. Restart the test server and check its stderr log.";

/// The arguments of EngineBackend(executable, checkpoint, context, conversation_cache_mib, prefill, engine_options,
/// lookup), with the start hooks of the Rust port.
#[derive(Clone)]
pub struct SerialOptions {
    pub executable: String,
    pub checkpoint: String,
    pub context: i64,
    pub conversation_cache_mib: i64,
    pub prefill: Option<i64>,
    pub engine_options: Vec<String>,
    pub lookup: i64,
    pub log_prefix_cache: bool,
    pub environ: Option<Environ>,
    pub launcher: Option<Vec<String>>,
    pub clock: Option<Arc<dyn Clock>>,
    pub sink: Option<Arc<dyn LineSink>>,
    pub pixels: Option<Arc<dyn PixelStore>>,
}

impl Default for SerialOptions {
    fn default() -> Self {
        SerialOptions {
            executable: "unused".into(),
            checkpoint: "unused".into(),
            context: 32768,
            conversation_cache_mib: 0,
            prefill: None,
            engine_options: vec![],
            lookup: LOOKUP_DEPTH,
            log_prefix_cache: false,
            environ: None,
            launcher: None,
            clock: None,
            sink: None,
            pixels: None,
        }
    }
}

/// The engine command line of EngineBackend.__init__.
pub fn serial_arguments(o: &SerialOptions) -> Vec<String> {
    let mut arguments =
        vec![o.executable.clone(), "serve".into(), o.checkpoint.clone(), "--ctx".into(), o.context.to_string()];
    let checkpoint = std::path::Path::new(&o.checkpoint);
    if o.conversation_cache_mib != 0
        || crate::cli::formats::is_qwen4(checkpoint)
        || crate::cli::formats::is_flashnext(checkpoint)
    {
        arguments.extend(["--conversation-cache-mib".to_string(), o.conversation_cache_mib.to_string()]);
    }
    if let Some(prefill) = o.prefill {
        arguments.extend(["--prefill".to_string(), prefill.to_string()]);
    }
    arguments.extend(o.engine_options.iter().cloned());
    arguments
}

/// server/backend.py: EngineBackend
pub struct EngineBackend {
    pub shared: Arc<Shared>,
    pub link: Arc<dyn EngineLink>,
    /// backend.process
    pub process: Arc<SubprocessLink>,
    closer: Arc<Closer>,
    pub engine_arguments: Vec<String>,
    pub load_seconds: Option<f64>,
    pub worker_done: Arc<Event>,
}

impl EngineBackend {
    /// EngineBackend(...): the engine process, the ready event and the worker thread. A failed start stops the engine.
    pub fn start(options: SerialOptions) -> SchedResult<Arc<EngineBackend>> {
        Self::start_with_worker(options, |shared, link, worker_done| {
            std::thread::Builder::new().name("serial-worker".into()).spawn(move || {
                serial_work(&shared, link.as_ref(), &worker_done);
            })
        })
    }

    fn start_with_worker<F>(options: SerialOptions, spawn_worker: F) -> SchedResult<Arc<EngineBackend>>
    where
        F: FnOnce(Arc<Shared>, Arc<dyn EngineLink>, Arc<Event>) -> std::io::Result<std::thread::JoinHandle<()>>,
    {
        let load_start = std::time::Instant::now();
        let environ = options.environ.clone().unwrap_or_else(os_environ);
        let checkpoint = Path::new(&options.checkpoint);
        let clock = options.clock.clone().unwrap_or_else(|| Arc::new(SystemClock));
        let sink = options.sink.clone().unwrap_or_else(|| Arc::new(StderrSink));
        let config = EngineConfig {
            context: options.context,
            stop_ids: family_stop_ids(checkpoint),
            markers: family_markers(checkpoint),
            engine_id: lines::file_id(Path::new(&options.executable)),
            lookup: super::backend::check_lookup(options.lookup)?,
            log_prefix_cache: super::backend::log_prefix_cache_enabled(
                options.log_prefix_cache,
                environ.get(super::backend::LOG_PREFIX_CACHE_ENV).map(String::as_str),
            ),
            bounds_think_cap: true,
            counts_stall: false,
            ..EngineConfig::default()
        };
        let mut shared = Shared::new(config, clock, sink);
        if let Some(pixels) = &options.pixels {
            shared.pixels = pixels.clone();
        }
        let shared = Arc::new(shared);
        let arguments = serial_arguments(&options);
        let (environment, removed) = engine_environment(&environ, Some(checkpoint));
        let environment = with_private_runtime(&environment, &repo_root(&environ));
        if !removed.is_empty() {
            // The names only: a value can be a path that names a user.
            eprintln!(
                "crucible: serve ignores {} (not on the serve allow-list of engine switches)",
                removed.join(", ")
            );
        }
        let argv: Vec<String> = match &options.launcher {
            Some(prefix) => prefix.iter().cloned().chain(arguments.iter().skip(1).cloned()).collect(),
            None => arguments.clone(),
        };
        let process = SubprocessLink::spawn(&argv, &environment, shared.clone())?;
        let link: Arc<dyn EngineLink> = process.clone();
        let closer = Arc::new(Closer::new(shared.clone(), link.clone()));
        let ready =
            shared.next_event(link.as_ref()).and_then(|ready| validate_ready_base(&mut shared.config_mut(), &ready));
        if let Err(error) = ready {
            let _ = closer.close();
            return Err(error);
        }
        lock(&shared.watch).measure_gaps = true;
        let worker_done = Arc::new(Event::new());
        let load_seconds = Some(load_start.elapsed().as_secs_f64());
        let backend = Arc::new(EngineBackend {
            shared: shared.clone(),
            link: link.clone(),
            process,
            closer: closer.clone(),
            engine_arguments: arguments,
            load_seconds,
            worker_done: worker_done.clone(),
        });
        let handle = spawn_worker_or_close(&closer, || spawn_worker(shared, link, worker_done))?;
        *lock(&closer.worker) = Some(handle);
        Ok(backend)
    }

    /// server/backend.py: EngineBackend.submit
    pub fn submit_job(&self, ids: &[i64], request: &Request, options: &SubmitOptions) -> SchedResult<Arc<SchedJob>> {
        serial_submit(&self.shared, ids, request, options)
    }

    /// session_counts(): the serial worker serves one request at a time.
    pub fn counts(&self) -> (i64, i64) {
        (if lock(&self.shared.owned).is_empty() { 0 } else { 1 }, 1)
    }

    pub fn close(&self) -> SchedResult<()> {
        self.closer.close()
    }

    pub fn fatal_text(&self) -> Option<String> {
        self.shared.fatal()
    }
}

/// server/backend.py: EngineBackend.submit on the shared state: the Job, then the queue (503 when full or stopped).
pub fn serial_submit(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    let job = build_job(shared, ids, request, options)?;
    enqueue(shared, &job, None)?;
    Ok(job)
}

/// serial_submit for a client that can leave. Its job could wait long for the one session, so the queue must not get
/// it.
fn serial_submit_checked(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
    gone: &mut dyn FnMut() -> bool,
) -> Res<Arc<SchedJob>> {
    if gone() {
        return Err(Fail::Gone("BrokenPipeError"));
    }
    let job = build_job(shared, ids, request, options)?;
    // The build can take time. No worker removes the pixel files of a job that is not in the queue.
    if gone() {
        super::fork::remove_pixels(&job);
        return Err(Fail::Gone("BrokenPipeError"));
    }
    enqueue(shared, &job, None)?;
    Ok(job)
}

/// server/backend.py: EngineBackend._work. One job at a time: the payload line, then the events to done or error.
pub fn serial_work(shared: &Arc<Shared>, link: &dyn EngineLink, worker_done: &Arc<Event>) {
    let _done = WorkerDoneGuard::new(shared.clone(), worker_done.clone(), SERIAL_FAILED);
    while !shared.closed.is_set() {
        let Some(job) = shared.jobs.get_timeout(0.1) else { continue };
        if job.is_cancelled() {
            shared.forget_job(&job);
            continue;
        }
        shared.active_count.store(1, std::sync::atomic::Ordering::Relaxed);
        if let Err(error) = serial_run(shared, link, &job) {
            if !shared.closed.is_set() {
                shared.emit(&lines::worker_error_line(&error));
                let cause = stop_cause(shared, &error, SERIAL_FAILED);
                shared.deliver_waiting(&job, error_event(&cause));
            }
        }
        shared.forget_job(&job);
        shared.active_count.store(0, std::sync::atomic::Ordering::Relaxed);
    }
}

/// json.dumps(job.payload, separators=(",", ":")): allow_nan stays on, as in Python. A prepared prompt has its line.
pub(super) fn payload_line(job: &SchedJob) -> SchedResult<Cow<'_, str>> {
    if let Some(prompt) = &job.payload.prompt {
        return Ok(Cow::Borrowed(prompt.line()));
    }
    super::backend::dumps_line(&Value::Dict(job.payload.clone()), true)
        .map(Cow::Owned)
        .ok_or_else(|| SchedError::Other { kind: "ValueError".into(), at: "backend.py: json.dumps".into() })
}

/// The engine has no cancel line: it runs each request that it gets to the end. This is the last chance to stop.
pub(super) fn send_unless_cancelled(link: &dyn EngineLink, job: &SchedJob, line: Cow<'_, str>) -> SchedResult<bool> {
    if job.is_cancelled() {
        return Ok(false);
    }
    match line {
        Cow::Borrowed(line) => link.send(line)?,
        Cow::Owned(line) => link.send_owned(line)?,
    }
    Ok(true)
}

fn serial_run(shared: &Shared, link: &dyn EngineLink, job: &Arc<SchedJob>) -> SchedResult<()> {
    if let Some(fatal) = shared.fatal() {
        return Err(SchedError::Protocol(fatal));
    }
    let now = shared.clock.now();
    job.show_admitted(0);
    job.with_turn(|turn| {
        turn.insert("t_admit".into(), Value::Float(now));
        turn.insert("t_first_gpu".into(), Value::Float(now));
        let submit = match turn.get("t_submit") {
            Some(Value::Float(f)) => *f,
            Some(Value::Int(i)) => *i as f64,
            _ => now,
        };
        turn.insert("queued".into(), Value::Bool(now - submit > QUEUED_SECONDS));
    });
    if !send_unless_cancelled(link, job, payload_line(job)?)? {
        return Ok(());
    }
    loop {
        let mut event = shared.next_event(link)?;
        let kind = event.get("event").and_then(Value::as_str).map(String::from);
        if !matches!(event, Value::Dict(_)) || !matches!(kind.as_deref(), Some("token" | "done" | "error")) {
            return Err(SchedError::protocol("The engine returned an unexpected event."));
        }
        if kind.as_deref() == Some("error") {
            // RA-13: the engine text names internal limits; it goes to the server log only.
            let request_id = job.turn_get("request_id").unwrap_or(Value::Null);
            shared.emit(&lines::engine_error_line_now(&request_id, "generate", event.get("error"), true));
            event = error_event(ENGINE_REJECTED);
        }
        if kind.as_deref() == Some("done") && shared.config().log_prefix_cache {
            let prompt_tokens =
                lines::int_of(event.get("prompt_tokens")).filter(|&p| p >= 0).unwrap_or_else(|| job.ids_len());
            let cached_tokens = lines::int_of(event.get("cached_tokens"))
                .filter(|&c| c >= 0)
                .map(|c| c.clamp(0, prompt_tokens))
                .unwrap_or(0);
            let restore_s = lines::restore_seconds_of(&event);
            let cache_control = job.payload.fields.get("cache_control").and_then(Value::as_str);
            let req_id = event.get("request_id").cloned().or_else(|| job.turn_get("request_id")).unwrap_or(Value::Null);
            let crid = job.turn_get("client_request_id");
            shared.emit(&lines::prefix_cache_line(
                &req_id,
                crid.as_ref(),
                prompt_tokens,
                cached_tokens,
                restore_s,
                cache_control,
            ));
        }
        let stamped = shared.stamp(job, event);
        shared.deliver_waiting(job, stamped);
        if kind.as_deref() != Some("token") {
            return Ok(());
        }
    }
}

impl Backend for EngineBackend {
    fn reserve_request_id(&self) -> Option<u64> {
        Some(self.shared.claim_request_id(1))
    }
    fn submit(&self, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        let job = self.submit_job(ids, request, &SubmitOptions::from_dict(options))?;
        Ok(job)
    }
    fn submit_checked(
        &self,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        let job = serial_submit_checked(&self.shared, ids, request, &SubmitOptions::from_dict(options), gone)?;
        Ok(job)
    }
    fn has_continue_job(&self) -> bool {
        true
    }
    fn continue_job(&self, first: &JobRef, ids: &[i64], request: &Request, options: &Dict) -> Res<JobRef> {
        self.continue_job_checked(first, ids, request, options, &mut || false)
    }
    /// server/backend.py: continue_job. The serial worker runs jobs in order.
    fn continue_job_checked(
        &self,
        first: &JobRef,
        ids: &[i64],
        request: &Request,
        options: &Dict,
        gone: &mut dyn FnMut() -> bool,
    ) -> Res<JobRef> {
        let first = self.shared.find_job(first).ok_or_else(|| {
            crate::error::Fail::unexpected("AttributeError", "backend.continue_job: not a job of this backend")
        })?;
        let options = SubmitOptions { after: Some(first.clone()), ..SubmitOptions::from_dict(options) };
        let follow = serial_submit_checked(&self.shared, ids, request, &options, gone)?;
        first.cancel_job();
        Ok(follow)
    }
    fn context(&self) -> Value {
        Value::Int(self.shared.config().context)
    }
    fn session_counts(&self) -> Option<Value> {
        let (busy, total) = self.counts();
        Some(Value::List(vec![Value::Int(busy), Value::Int(total)]))
    }
    fn health_load(&self) -> crate::traits::Load {
        let (active, queued) = self.shared.request_load();
        crate::traits::Load { active, queued, sessions: Some(1) }
    }
    fn fatal(&self) -> Value {
        self.shared.fatal().map(Value::Str).unwrap_or(Value::Null)
    }
    fn disk_progress_at(&self) -> f64 {
        lock(&self.shared.watch).disk_progress_at
    }
    fn pending_tokens(&self) -> i64 {
        self.shared.pending_tokens()
    }
    fn prom_counters(&self) -> crate::metrics_prom::CounterSnapshot {
        self.shared.prom.snapshot()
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
    fn engine_identity(&self) -> Option<crate::traits::EngineIdentity> {
        let cfg = self.shared.config();
        Some(crate::traits::EngineIdentity {
            arch: cfg.model.arch.clone(),
            vocab: cfg.model.vocab,
            layers: cfg.model.layers,
            hidden: cfg.model.hidden,
            context: cfg.context,
            streams: 1,
            prefill_rows: None,
            engine_id: cfg.engine_id.clone(),
            lora: cfg.lora.clone(),
            kv_pool_op: false,
            append_op: false,
            constraint_ready: cfg.constraint_ready,
            state_disk: false,
            load_seconds: self.load_seconds,
        })
    }
}

#[cfg(test)]
mod worker_spawn_tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn serial_start_worker_spawn_failure_closes_and_reaps_engine() {
        let observed_pid = Arc::new(Mutex::new(None::<libc::pid_t>));
        let pid_slot = observed_pid.clone();
        let options = SerialOptions {
            executable: "/bin/sh".into(),
            checkpoint: "unused".into(),
            context: 32768,
            launcher: Some(vec![
                "/bin/sh".into(),
                "-c".into(),
                r#"printf '{"event":"ready","context":32768}\n'; exec sleep 60"#.into(),
            ]),
            sink: Some(Arc::new(lines::CaptureSink::default())),
            ..SerialOptions::default()
        };
        let result = EngineBackend::start_with_worker(options, |_shared, link, _done| {
            *lock(&pid_slot) = link.pid().map(|p| p as libc::pid_t);
            Err(std::io::Error::from_raw_os_error(libc::EAGAIN))
        });
        assert!(result.is_err(), "worker thread spawn error must fail EngineBackend::start");
        let pid = lock(&observed_pid).expect("subprocess pid captured before worker spawn");
        let mut status: libc::c_int = 0;
        // SAFETY: waitpid(WNOHANG) checks whether the subprocess was already reaped by closer.close().
        assert_eq!(unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) }, -1);
        assert_eq!(std::io::Error::last_os_error().raw_os_error(), Some(libc::ECHILD));
    }

    #[test]
    fn serial_worker_panic_sets_fatal_notifies_waiting_job_and_signals_done() {
        use super::super::testkit::request;

        struct PanicOnSendLink;

        impl EngineLink for PanicOnSendLink {
            fn send(&self, _line: &str) -> SchedResult<()> {
                panic!("injected serial worker panic");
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
                Ok(())
            }
            fn join_reader(&self, _timeout: f64) -> bool {
                true
            }
        }

        let shared = Arc::new(Shared::new(
            EngineConfig::default(),
            Arc::new(SystemClock),
            Arc::new(lines::CaptureSink::default()),
        ));
        let link: Arc<dyn EngineLink> = Arc::new(PanicOnSendLink);
        let worker_done = Arc::new(Event::new());
        let job = serial_submit(&shared, &[1, 2], &request(2), &SubmitOptions::new()).expect("submit");

        let shared_w = shared.clone();
        let link_w = link.clone();
        let done_w = worker_done.clone();
        let handle = std::thread::spawn(move || {
            serial_work(&shared_w, link_w.as_ref(), &done_w);
        });

        let done = worker_done.wait(2.0);
        let fatal = shared.fatal();
        let closed = shared.closed.is_set();
        let ev = job.events.get_timeout(0.5);
        shared.close_jobs();
        let _ = handle.join();

        assert!(done, "worker_done must be set when serial worker panics");
        assert_eq!(fatal.as_deref(), Some(SERIAL_FAILED));
        assert!(closed, "shared.closed must be set when serial worker panics");
        let ev = ev.expect("waiting job must receive terminal error event");
        assert_eq!(ev.get("event").and_then(Value::as_str), Some("error"));
        assert_eq!(ev.get("error").and_then(Value::as_str), Some(SERIAL_FAILED));
    }

    #[test]
    fn clean_serial_close_leaves_fatal_unset_and_logs_no_worker_error() {
        use super::super::testkit::request;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct BlockingSerialLink {
            sent: Event,
            stopped: Event,
            exited: AtomicBool,
        }

        impl EngineLink for BlockingSerialLink {
            fn send(&self, _line: &str) -> SchedResult<()> {
                self.sent.set();
                Ok(())
            }
            fn recv(&self, timeout: f64) -> Option<Value> {
                self.stopped.wait(timeout);
                None
            }
            fn pid(&self) -> Option<u32> {
                None
            }
            fn poll(&self) -> Option<i64> {
                self.exited.load(Ordering::Acquire).then_some(0)
            }
            fn wait(&self, _timeout: f64) -> Option<i64> {
                self.poll()
            }
            fn shutdown(&self, _flush_seconds: f64, _sink: &dyn LineSink) -> SchedResult<()> {
                self.exited.store(true, Ordering::Release);
                self.stopped.set();
                Ok(())
            }
            fn join_reader(&self, _timeout: f64) -> bool {
                true
            }
        }

        let sink = Arc::new(lines::CaptureSink::default());
        let shared = Arc::new(Shared::new(EngineConfig::default(), Arc::new(SystemClock), sink.clone()));
        let link = Arc::new(BlockingSerialLink {
            sent: Event::new(),
            stopped: Event::new(),
            exited: AtomicBool::new(false),
        });
        let closer = Closer::new(shared.clone(), link.clone());
        let worker_done = Arc::new(Event::new());

        let shared_w = shared.clone();
        let link_w = link.clone();
        let done_w = worker_done.clone();
        let handle = std::thread::spawn(move || {
            serial_work(&shared_w, link_w.as_ref(), &done_w);
        });
        *lock(&closer.worker) = Some(handle);

        let _job = serial_submit(&shared, &[1, 2], &request(2), &SubmitOptions::new()).expect("submit");
        assert!(link.sent.wait(2.0), "serial worker must send prompt before close");

        closer.close().expect("clean serial close");
        assert!(worker_done.wait(2.0), "serial worker must finish");
        assert_eq!(shared.fatal(), None, "clean serial close must leave fatal unset");
        assert!(
            sink.bodies("crucible_worker_error").is_empty(),
            "clean serial close must not emit crucible_worker_error"
        );
    }
}
