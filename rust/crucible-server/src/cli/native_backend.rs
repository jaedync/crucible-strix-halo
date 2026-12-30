//! Native engine backend factory for `crucible-server serve`: wires `sched::batch_backend::BatchedEngineBackend`
//! and `sched::serial::EngineBackend` into `cli::native::ServeBackend`.
use super::memory_fit::MemoryFit;
use super::native::{NativeObj, ServeBackend};
use super::startup::{Call, Class, Raised, A, R};
use crate::sched::batch_backend::{BatchOptions, BatchedEngineBackend};
use crate::sched::error::SchedError;
use crate::sched::memory_fit::MemoryFit as SchedFit;
use crate::sched::serial::{EngineBackend, SerialOptions};
use crate::sched::sync::lock;
use crucible_chat::Value;
use std::sync::Arc;

fn map_fit(fit: &SchedFit) -> MemoryFit {
    MemoryFit {
        step: fit.step.clone(),
        requested_streams: fit.requested_streams,
        requested_context: fit.requested_context,
        requested_cache_mib: fit.requested_cache_mib,
        streams: fit.streams,
        context: fit.context,
        cache_mib: fit.cache_mib,
        free_bytes: fit.free_bytes,
        need_bytes: fit.need_bytes,
    }
}

fn map_sched_error(err: SchedError) -> Raised {
    match err {
        SchedError::AdmissionRefused(text) => Raised {
            class: Class::AdmissionRefused,
            kind: "AdmissionRefused".into(),
            text,
            capture_error: false,
            handle: None,
        },
        other => Raised::native(other.type_name(), other.text()),
    }
}

impl ServeBackend for BatchedEngineBackend {
    fn init_muse_accounting(&self, decode: &dyn Fn(i64) -> String) {
        self.shared.init_muse_accounting(decode);
    }
    fn last_event_at(&self) -> f64 {
        lock(&self.shared.watch).last_event_at
    }
    fn ping_op(&self) -> bool {
        self.shared.config().ping_op
    }
    fn awaiting(&self) -> bool {
        lock(&self.shared.watch).awaiting
    }
    fn silence_detail(&self) -> Option<String> {
        self.shared.silence_detail(self.shared.clock.monotonic())
    }
    fn pid(&self) -> Option<i64> {
        self.link.pid().map(i64::from)
    }
    fn exit_code(&self, seconds: f64) -> Option<i64> {
        self.link.wait(seconds)
    }
    fn memory_fit(&self) -> Option<MemoryFit> {
        self.memory_fit.as_ref().map(map_fit)
    }
    fn session_pair(&self) -> Option<(i64, i64)> {
        Some(self.counts())
    }
    fn set_draft_detail(&self, on: bool) {
        self.shared.config_mut().draft_detail = on;
    }
    fn set_ping_idle_seconds(&self, seconds: f64) {
        self.with_state(|b| b.ping_idle_seconds = seconds);
    }
    fn close(&self) {
        let _ = BatchedEngineBackend::close(self);
    }
}

impl ServeBackend for EngineBackend {
    fn init_muse_accounting(&self, decode: &dyn Fn(i64) -> String) {
        self.shared.init_muse_accounting(decode);
    }
    fn last_event_at(&self) -> f64 {
        lock(&self.shared.watch).last_event_at
    }
    fn ping_op(&self) -> bool {
        false
    }
    fn awaiting(&self) -> bool {
        lock(&self.shared.watch).awaiting
    }
    fn silence_detail(&self) -> Option<String> {
        self.shared.silence_detail(self.shared.clock.monotonic())
    }
    fn pid(&self) -> Option<i64> {
        self.link.pid().map(i64::from)
    }
    fn exit_code(&self, seconds: f64) -> Option<i64> {
        self.link.wait(seconds)
    }
    fn memory_fit(&self) -> Option<MemoryFit> {
        None
    }
    fn session_pair(&self) -> Option<(i64, i64)> {
        Some(self.counts())
    }
    fn set_draft_detail(&self, on: bool) {
        self.shared.config_mut().draft_detail = on;
    }
    fn set_ping_idle_seconds(&self, _seconds: f64) {}
    fn close(&self) {
        let _ = EngineBackend::close(self);
    }
}

fn exact_profile_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|val| val.trim() == "1")
}

fn arg_str(a: Option<&A<NativeObj>>) -> Option<String> {
    match a {
        Some(A::Path(s)) => Some(s.clone()),
        Some(A::V(Value::Str(s))) => Some(s.clone()),
        _ => None,
    }
}

fn arg_int(a: Option<&A<NativeObj>>) -> Option<i64> {
    match a {
        Some(A::V(Value::Int(i))) => Some(*i),
        _ => None,
    }
}

fn arg_bool(a: Option<&A<NativeObj>>) -> Option<bool> {
    match a {
        Some(A::V(Value::Bool(b))) => Some(*b),
        _ => None,
    }
}

fn arg_strs(a: Option<&A<NativeObj>>) -> Vec<String> {
    match a {
        Some(A::Tuple(items)) => items.iter().filter_map(|item| arg_str(Some(item))).collect(),
        Some(A::V(Value::List(items))) => items.iter().filter_map(|v| v.as_str().map(str::to_string)).collect(),
        _ => vec![],
    }
}

/// Construct a native `BatchedEngineBackend` (default) or `EngineBackend` (`--serial`) from `cli::run::serve`.
pub fn build_native_backend(call: &Call<NativeObj>, serial: bool) -> R<Arc<dyn ServeBackend>> {
    build_native_backend_with_mode(call, serial, false)
}

/// Same as [`build_native_backend`], with explicit `--engine` tracking so an explicit standalone engine path under
/// `<repo_root>/build/engine/` is never silently replaced by an auto-discovered `.so` plugin.
pub fn build_native_backend_with_mode(
    call: &Call<NativeObj>,
    serial: bool,
    engine_explicit: bool,
) -> R<Arc<dyn ServeBackend>> {
    let executable = arg_str(call.args.first()).ok_or_else(|| Raised::native("TypeError", "missing executable"))?;
    let checkpoint = arg_str(call.args.get(1)).ok_or_else(|| Raised::native("TypeError", "missing checkpoint"))?;
    let context = arg_int(call.args.get(2)).ok_or_else(|| Raised::native("TypeError", "missing context"))?;
    if serial {
        if super::plugin_link::is_plugin_path(&executable) {
            return Err(Raised::native(
                "ValueError",
                "serial mode (--serial) does not support .so engine plugins; remove --serial or pass an engine binary",
            ));
        }
        let mut opts = SerialOptions {
            executable,
            checkpoint,
            context,
            conversation_cache_mib: arg_int(call.args.get(3)).unwrap_or(0),
            prefill: arg_int(call.args.get(4)),
            engine_options: arg_strs(call.get("engine_options")),
            ..SerialOptions::default()
        };
        if let Some(lookup) = arg_int(call.get("lookup")) {
            opts.lookup = lookup;
        }
        if let Some(v) = arg_bool(call.get("log_prefix_cache")) {
            opts.log_prefix_cache = v;
        }
        let backend = EngineBackend::start(opts).map_err(map_sched_error)?;
        return Ok(backend);
    }
    let mut opts = BatchOptions { executable, checkpoint, context, ..BatchOptions::default() };
    if let Some(v) = arg_int(call.get("streams")) {
        opts.streams = v;
    }
    opts.prefill = arg_int(call.get("prefill"));
    if let Some(v) = arg_int(call.get("conversation_cache_mib")) {
        opts.conversation_cache_mib = v;
    }
    if let Some(v) = arg_int(call.get("short_streams")) {
        opts.short_streams = v;
    }
    if let Some(v) = arg_int(call.get("short_ctx")) {
        opts.short_ctx = v;
    }
    if let Some(v) = arg_str(call.get("packed_op")) {
        opts.packed_op = v;
    }
    if let Some(v) = arg_bool(call.get("session_replay")) {
        opts.session_replay = v;
    }
    opts.slot_resume = arg_int(call.get("slot_resume"));
    opts.slot_checkpoints = arg_int(call.get("slot_checkpoints"));
    if let Some(v) = arg_int(call.get("prefill_interleave")) {
        opts.prefill_interleave = v;
    }
    if let Some(v) = arg_int(call.get("interleave_min_rows")) {
        opts.interleave_min_rows = v;
    }
    opts.state_dir = arg_str(call.get("state_dir"));
    opts.state_disk_gib = arg_int(call.get("state_disk_gib"));
    opts.state_disk_max_temp_c = arg_int(call.get("state_disk_max_temp_c"));
    opts.paged_kv_pool = arg_bool(call.get("paged_kv_pool")).unwrap_or(false);
    opts.cache_probation = arg_int(call.get("cache_probation"));
    opts.state_write_gib_per_day = arg_int(call.get("state_write_gib_per_day"));
    opts.state_write_delay_ms = arg_int(call.get("state_write_delay_ms"));
    opts.cache_idle_minutes = arg_int(call.get("cache_idle_minutes"));
    opts.engine_options = arg_strs(call.get("engine_options"));
    if let Some(v) = arg_int(call.get("lookup")) {
        opts.lookup = v;
    }
    if let Some(v) = arg_int(call.get("mtp_window")) {
        opts.mtp_window = v;
    }
    if let Some(v) = arg_str(call.get("fit")) {
        opts.fit = v;
    }
    if let Some(v) = arg_bool(call.get("log_prefix_cache")) {
        opts.log_prefix_cache = v;
    }
    let ckpt_path = std::path::PathBuf::from(&opts.checkpoint);
    // Read the server's mode before the plugin filters the environment. A profile can only reorder exact rows.
    let exact = exact_profile_enabled(std::env::var("CRUCIBLE_EXACT").ok().as_deref());
    let configure = |backend: Arc<BatchedEngineBackend>| -> R<Arc<dyn ServeBackend>> {
        if exact && backend.streams > 1 {
            if let Err(error) = backend.with_state(|batch| batch.load_expert_profile(&ckpt_path)) {
                backend.close().map_err(map_sched_error)?;
                return Err(map_sched_error(error));
            }
        }
        Ok(backend)
    };
    let detected_family = super::family::detect_family(&ckpt_path);
    let plugin_env = std::env::var("CRUCIBLE_PLUGIN_DIR").ok();
    let exe_path = std::env::current_exe().ok();
    let repo_root = crate::version::root();
    if let Some((plugin_path, explicit)) = super::plugin_link::resolve_plugin(
        &opts.executable,
        &ckpt_path,
        &repo_root,
        plugin_env.as_deref(),
        exe_path.as_deref(),
        engine_explicit,
    )
    .map_err(map_sched_error)?
    {
        // M3a M2: point opts.executable at the resolved plugin .so so engine_id logs the actual loaded file.
        opts.executable = plugin_path.to_string_lossy().into_owned();
        let expected = if explicit && detected_family != super::family::FamilyId::NemoChonk {
            None
        } else {
            Some(detected_family.caps().plugin_name)
        };
        let backend = BatchedEngineBackend::start_with_link(opts, move |argv, env, shared| {
            // M3a R2 H1: freeze server_version()/server_commit() OnceLocks before apply_filtered_env strips CRUCIBLE_ROOT.
            let _ = crate::version::server_version();
            let _ = crate::version::server_commit();
            // M3a H1: apply RA-15 filtered environment to the process before launching the in-process plugin thread.
            super::plugin_link::apply_filtered_env(env);
            let link = super::plugin_link::PluginServeLineLink::start(&plugin_path, expected, argv, shared)?;
            Ok(link)
        })
        .map_err(map_sched_error)?;
        return configure(backend);
    }
    if detected_family == super::family::FamilyId::NemoChonk {
        return Err(Raised::native("FileNotFoundError", "NemoChonk requires libcrucible_nemochonk.so."));
    }
    let backend = BatchedEngineBackend::start(opts).map_err(map_sched_error)?;
    configure(backend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn review_expert_profile_uses_trimmed_exact_mode() {
        for value in ["1", " 1 ", "\t1\n"] {
            assert!(exact_profile_enabled(Some(value)), "{value:?}");
        }
        for value in [None, Some(""), Some("0"), Some(" 11"), Some("true")] {
            assert!(!exact_profile_enabled(value));
        }
    }

    /// Review R2 C1: A::strs produces A::Tuple; arg_strs must extract every string element.
    #[test]
    fn arg_strs_extracts_tuple_from_a_strs() {
        let tuple = A::strs(&["--host-reserve-mib".into(), "11264".into(), "--vision".into(), "1".into()]);
        assert_eq!(arg_strs(Some(&tuple)), vec!["--host-reserve-mib", "11264", "--vision", "1"]);
        let list = A::V(Value::List(vec![Value::str("--flag"), Value::str("x")]));
        assert_eq!(arg_strs(Some(&list)), vec!["--flag", "x"]);
    }
}
