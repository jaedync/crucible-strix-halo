//! server/backend.py: the parts of EngineBackend that both workers share: the engine environment and command line,
//! the ready event, the job payload of submit, the client event delivery, the turn stamps, the engine reads and
//! close(). The batch worker (batch.rs) and the serial worker (serial.rs) build on these.
use super::admission::{Admission, Reservation};
use super::clock::Clock;
use super::error::{SchedError, SchedResult};
use super::job::{JobParts, PixelFiles, SchedJob};
use super::lines::{self, int_of, LineSink, Trace};
use super::link::{EngineLink, LinkObserver};
use super::slot_lru::SlotFinishReason;
use super::sync::{lock, BoundedQueue, Event};
use crate::error::ApiError;
use crate::request::{Request, MAX_THINK_MOE_TOP_K};
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use indexmap::IndexMap;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};

/// server/backend.py: QUEUED_SECONDS
pub const QUEUED_SECONDS: f64 = 0.01;
/// server/backend.py: MAX_CONVERSATION_CACHE_MIB
pub const MAX_CONVERSATION_CACHE_MIB: i64 = 131072;
/// server/backend.py: ENGINE_LINE_BYTES
pub const ENGINE_LINE_BYTES: i64 = 2 * 1024 * 1024;
/// server/backend.py: ENGINE_LINE_BYTES_RANGE
pub const ENGINE_LINE_BYTES_RANGE: (i64, i64) = (1024, 1 << 30);
/// server/backend.py: OUTPUT_TIMEOUT_SECONDS
pub const OUTPUT_TIMEOUT_SECONDS: f64 = 30.0;
/// server/backend.py: LINE_WRAPPER_BYTES
pub const LINE_WRAPPER_BYTES: i64 = 128;
/// server/backend.py: LOOKUP_DEPTH
pub const LOOKUP_DEPTH: i64 = 7;
/// server/backend.py: LOOKUP_MIN
pub const LOOKUP_MIN: i64 = 8;
/// server/api.py: STOP_IDS
pub const STOP_IDS: [i64; 2] = [248046, 248044];
/// server/hy4_format.py: STOP_IDS
pub const HY4_STOP_IDS: [i64; 1] = [120025];
/// Inkling 2 Mini default EOS stop token ID (kInkling2Mini.eos = 200006).
pub const INKLING2_STOP_IDS: [i64; 1] = [200006];
/// GLM-5.3-Flash default EOS stop token IDs (`turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw/config.json`).
pub const GLM5NEXT_STOP_IDS: [i64; 3] = [154820, 154827, 154829];
/// GLM-5.3-Flash: </think>, <tool_call>, </tool_call>.
pub const GLM5NEXT_MARKER_IDS: [i64; 3] = [154_842, 154_843, 154_844];
/// server/hy4_format.py: MARKER_IDS
pub const HY4_MARKER_IDS: [i64; 3] = [120030, 120035, 120036];
/// server/hy4_format.py: ALLOCATOR_ENV
pub const HY4_ALLOCATOR_ENV: [(&str, &str); 1] = [("HSA_DISABLE_FRAGMENT_ALLOCATOR", "1")];
/// Matches engine/gfx1151/runtime_memory_policy.h: disable SVM/userptr queue-stopping migration on gfx1151.
pub const RUNTIME_MEMORY_DEFAULTS_ENV: [(&str, &str); 3] = [
    ("HSA_USERPTR_FOR_PAGED_MEM", "0"),
    ("HSA_USE_SVM", "0"),
    ("GPU_PINNED_MIN_XFER_SIZE", "65536"),
];
/// The client text of an output timeout (backend._stop_output, batch_backend._ready).
pub const OUTPUT_TIMED_OUT: &str = "The output consumer timed out. Retry the request.";

/// server/backend.py: ENGINE_KEEP_SWITCHES (RA-15: the only CRUCIBLE_* engine switches that serve passes on)
pub const ENGINE_KEEP_SWITCHES: [&str; 56] = [
    "CRUCIBLE_ABLATE",
    "CRUCIBLE_ABLATE_MODE",
    "CRUCIBLE_COMPACT_STATE",
    "CRUCIBLE_DECODE_RING",
    "CRUCIBLE_DRAFT_CHAIN",
    "CRUCIBLE_DRAFT_HEAD",
    "CRUCIBLE_EXACT",
    "CRUCIBLE_EXACT_RESUME",
    "CRUCIBLE_FUSE",
    "CRUCIBLE_GDN_STATE_BF16",
    "CRUCIBLE_GDN_VERIFY",
    "CRUCIBLE_HC_MIX_HI",
    "CRUCIBLE_HC_WMMA",
    "CRUCIBLE_HEAD_SCREEN",
    "CRUCIBLE_LAZY_SHADOW",
    "CRUCIBLE_LOOKAHEAD",
    "CRUCIBLE_LOOKAHEAD_MIB",
    "CRUCIBLE_LOOP_ADAPTER",
    "CRUCIBLE_MOE_ALPHA_NORM",
    "CRUCIBLE_MOE_B128",
    "CRUCIBLE_MOE_TOP_K",
    "CRUCIBLE_MTP_SIDECAR",
    "CRUCIBLE_NEMO_REUSE_REPLY",
    "CRUCIBLE_NEMO_TRUNK",
    "CRUCIBLE_PACKED_ROWS",
    "CRUCIBLE_PERSISTENT_DECODE",
    "CRUCIBLE_PERSISTENT_GDN",
    "CRUCIBLE_PF_EXACT_SPLIT",
    "CRUCIBLE_PF_GDN_EAGER",
    "CRUCIBLE_PF_GDN_MICRO",
    "CRUCIBLE_PF_HC_FUSED",
    "CRUCIBLE_PF_LAUNCH_ROWS",
    "CRUCIBLE_PF_PAD_H",
    "CRUCIBLE_PF_PRUNE",
    "CRUCIBLE_PF_QSA_ROWS",
    "CRUCIBLE_PF_TILES",
    "CRUCIBLE_PLE_BF16",
    "CRUCIBLE_PLE_FETCH",
    "CRUCIBLE_PLE_HOST",
    "CRUCIBLE_PLE_TRACE",
    "CRUCIBLE_PROFILE",
    "CRUCIBLE_QSA_KV_QUANT",
    "CRUCIBLE_QSA_POOL_BF16",
    "CRUCIBLE_ROPE_MODE",
    "CRUCIBLE_ROUTER_BIAS",
    "CRUCIBLE_ROUTE_DUMP",
    "CRUCIBLE_SERVE_PROFILE",
    "CRUCIBLE_SPEC_SPAN",
    "CRUCIBLE_SPEC_STATS",
    "CRUCIBLE_STATE_CACHE",
    "CRUCIBLE_STATIC_CACHE",
    "CRUCIBLE_TUNE_ROWS",
    "CRUCIBLE_TWIN",
    "CRUCIBLE_UMA_OVERLAP",
    "CRUCIBLE_VERIFY_QSA_CHECK",
    "CRUCIBLE_WARMUP",
];
/// Opt-in server-only env var for per-request prefix-cache hit/miss telemetry logging (`--log-prefix-cache`).
pub const LOG_PREFIX_CACHE_ENV: &str = "CRUCIBLE_LOG_PREFIX_CACHE";
/// server/backend.py: SERVER_ONLY_VARIABLES (+ M3 plugin/root/re-exec/identity server-only vars).
pub const SERVER_ONLY_VARIABLES: [&str; 8] = [
    "CRUCIBLE_NO_UPDATE_CHECK",
    "CRUCIBLE_UPDATE_CHECK",
    "CRUCIBLE_CLIENT_REQUEST_ID_HEADER",
    LOG_PREFIX_CACHE_ENV,
    "CRUCIBLE_PLUGIN_DIR",
    "CRUCIBLE_ROOT",
    "CRUCIBLE_PRIVATE_RUNTIME_REEXEC",
    crate::identity::FULL_DIGEST_ENV,
];

/// Resolve opt-in prefix-cache telemetry logging from `--log-prefix-cache` or `CRUCIBLE_LOG_PREFIX_CACHE`.
/// Default off; explicit CLI flag wins over env value.
pub fn log_prefix_cache_enabled(flag: bool, env_value: Option<&str>) -> bool {
    flag || env_value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}
/// server/hosts.py: ALLOWED_HOSTS_ENV
pub const ALLOWED_HOSTS_ENV: &str = "CRUCIBLE_ALLOWED_HOSTS";
/// server/sd_notify.py: ENV_NAMES
pub const SERVICE_ENV_NAMES: [&str; 3] = ["NOTIFY_SOCKET", "WATCHDOG_USEC", "WATCHDOG_PID"];

pub type Environ = IndexMap<String, String>;

/// os.environ
pub fn os_environ() -> Environ {
    std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?))).collect()
}

/// Return `<repo_root>/.crucible/rocm-runtime/lib` when it exists and holds `libamdhip64.so*`.
pub fn private_runtime_lib_dir(repo_root: &Path) -> Option<std::path::PathBuf> {
    let lib = repo_root.join(".crucible").join("rocm-runtime").join("lib");
    let has_hip = lib.is_dir()
        && std::fs::read_dir(&lib).is_ok_and(|entries| {
            entries.flatten().any(|e| e.file_name().to_string_lossy().starts_with("libamdhip64.so"))
        });
    has_hip.then_some(lib)
}

/// server/backend.py: _with_private_runtime. Prepend .crucible/rocm-runtime/lib to LD_LIBRARY_PATH when it holds
/// libamdhip64.so*.
pub fn with_private_runtime(environ: &Environ, repo_root: &Path) -> Environ {
    let mut env = environ.clone();
    let Some(lib) = private_runtime_lib_dir(repo_root) else {
        return env;
    };
    let lib_str = lib.to_string_lossy().to_string();
    let existing = env.get("LD_LIBRARY_PATH").cloned().unwrap_or_default();
    if !existing.split(':').filter(|p| !p.is_empty()).any(|p| p == lib_str) {
        let value = if existing.is_empty() { lib_str } else { format!("{lib_str}:{existing}") };
        env.insert("LD_LIBRARY_PATH".into(), value);
    }
    env
}

/// server/hy4_format.py: is_k4mc and config_path and is_hy4.
pub fn is_hy4(checkpoint: &Path) -> bool {
    let read = |path: &Path| std::fs::read_to_string(path).ok().and_then(|t| pyjson::loads(&t).ok());
    let k4mc = read(&checkpoint.join("crucible_pack.json"))
        .is_some_and(|pack| pack.get("format").and_then(Value::as_str) == Some("hy4-exl3-mc"));
    let config = checkpoint.join(if k4mc { "config.k8.json" } else { "config.json" });
    read(&config).is_some_and(|c| c.get("model_type").and_then(Value::as_str) == Some("hy_v4_flash"))
}

/// server/backend.py: engine_environment. The engine's environment with only the allowed CRUCIBLE_* switches, and
/// the removed names to report (never CRUCIBLE_ALLOWED_HOSTS or a server-only name).
pub fn engine_environment(environ: &Environ, checkpoint: Option<&Path>) -> (Environ, Vec<String>) {
    let mut removed: Vec<String> = environ
        .keys()
        .filter(|name| name.starts_with("CRUCIBLE_") && !ENGINE_KEEP_SWITCHES.contains(&name.as_str()))
        .cloned()
        .collect();
    removed.sort();
    let removed_here = removed
        .iter()
        .filter(|name| name.as_str() != ALLOWED_HOSTS_ENV && !SERVER_ONLY_VARIABLES.contains(&name.as_str()))
        .cloned()
        .collect();
    let mut kept: Environ = environ
        .iter()
        .filter(|(name, _)| !removed.contains(name) && !SERVICE_ENV_NAMES.contains(&name.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    if checkpoint.is_some() {
        for (name, value) in RUNTIME_MEMORY_DEFAULTS_ENV {
            kept.entry(name.to_string()).or_insert_with(|| value.to_string());
        }
    }
    if checkpoint.is_some_and(is_hy4) {
        for (name, value) in HY4_ALLOCATOR_ENV {
            kept.entry(name.to_string()).or_insert_with(|| value.to_string());
        }
    }
    (kept, removed_here)
}

/// server/backend.py: family_stop_ids
pub fn family_stop_ids(checkpoint: &Path) -> Vec<i64> {
    if crucible_chat::nemochonk::is_nano(checkpoint) {
        vec![i64::from(crucible_chat::nemochonk::EOS)]
    } else if is_hy4(checkpoint) {
        HY4_STOP_IDS.to_vec()
    } else if crate::cli::formats::is_deepseekv41(checkpoint) {
        if let Ok(cfg) = crate::cli::formats::deepseekv41_config(checkpoint) {
            if !cfg.eos_token_ids.is_empty() {
                return cfg.eos_token_ids;
            }
        }
        vec![1]
    } else if crate::cli::formats::is_glm5next(checkpoint) {
        if let Ok(cfg) = crate::cli::formats::glm5next_config(checkpoint) {
            if !cfg.eos_token_ids.is_empty() {
                return cfg.eos_token_ids;
            }
        }
        GLM5NEXT_STOP_IDS.to_vec()
    } else if crate::cli::formats::is_inkling2(checkpoint) {
        if let Ok(text) = std::fs::read_to_string(checkpoint.join("config.json")) {
            if let Ok(Value::Dict(doc)) = crucible_chat::pyjson::loads(&text) {
                let eos = int_of(doc.get("eos_token_id")).or_else(|| {
                    doc.get("text_config").and_then(Value::as_dict).and_then(|tc| int_of(tc.get("eos_token_id")))
                });
                if let Some(id) = eos.filter(|v| *v >= 0) {
                    return vec![id];
                }
            }
        }
        INKLING2_STOP_IDS.to_vec()
    } else if crate::cli::formats::is_muse_glimmer(checkpoint) {
        crucible_chat::muse_glimmer::STOP_TOKEN_IDS.map(i64::from).to_vec()
    } else {
        STOP_IDS.to_vec()
    }
}

/// server/backend.py: family_markers
pub fn family_markers(checkpoint: &Path) -> [i64; 3] {
    if crucible_chat::nemochonk::is_nano(checkpoint) {
        use crucible_chat::nemochonk::{END_THINK, EOS, TOOL_CALLS};
        [END_THINK, TOOL_CALLS, EOS].map(i64::from)
    } else if is_hy4(checkpoint) {
        HY4_MARKER_IDS
    } else if crate::cli::formats::is_deepseekv41(checkpoint) {
        crucible_chat::deepseekv41::marker_ids(checkpoint)
    } else if crate::cli::formats::is_glm5next(checkpoint) {
        GLM5NEXT_MARKER_IDS
    } else if crate::cli::formats::is_inkling2(checkpoint) {
        use crucible_chat::inkling2::{CONTENT_INVOKE_TOOL_JSON_ID, END_MESSAGE_ID};
        [END_MESSAGE_ID, CONTENT_INVOKE_TOOL_JSON_ID, END_MESSAGE_ID].map(i64::from)
    } else if crate::cli::formats::is_muse_glimmer(checkpoint) {
        use crucible_chat::muse_glimmer::{EOM_TOKEN_ID, EOT_TOKEN_ID, MESSAGE_TOKEN_ID};
        [EOM_TOKEN_ID, MESSAGE_TOKEN_ID, EOT_TOKEN_ID].map(i64::from)
    } else {
        lines::MARKERS
    }
}

/// server/backend.py: EngineBackend.check_lookup
pub fn check_lookup(depth: i64) -> SchedResult<i64> {
    if !(0..=LOOKUP_DEPTH).contains(&depth) {
        return Err(SchedError::value(format!("Prompt lookup depth must be an integer in [0,{LOOKUP_DEPTH}].")));
    }
    Ok(depth)
}

/// server/api.py: ModelInfo (the model fields of the engine's ready event)
#[derive(Clone, Debug, PartialEq)]
pub struct ModelInfo {
    pub arch: String,
    pub vocab: i64,
    pub eos: i64,
    pub layers: i64,
    pub hidden: i64,
}

/// server/api.py: LEGACY_MODEL
pub fn legacy_model() -> ModelInfo {
    ModelInfo { arch: "qwen4_exp".into(), vocab: 248320, eos: 248044, layers: 48, hidden: 2560 }
}

/// server/backend.py: EngineBackend._ready_model
pub fn ready_model(fields: &Value, stop_ids: &[i64]) -> SchedResult<ModelInfo> {
    let bad = || SchedError::protocol("The engine did not return valid model fields.");
    let Value::Dict(d) = fields else { return Err(bad()) };
    let names = ["arch", "vocab", "eos", "layers", "hidden"];
    if d.len() != names.len() || !names.iter().all(|n| d.contains_key(*n)) {
        return Err(bad());
    }
    let arch = d["arch"].as_str().ok_or_else(bad)?.to_string();
    let size = |k: &str| int_of(d.get(k)).filter(|v| *v >= 1).ok_or_else(bad);
    let (vocab, layers, hidden) = (size("vocab")?, size("layers")?, size("hidden")?);
    let eos = int_of(d.get("eos")).ok_or_else(bad)?;
    if !(0..vocab).contains(&eos) || !stop_ids.contains(&eos) {
        return Err(bad());
    }
    Ok(ModelInfo { arch, vocab, eos, layers, hidden })
}

/// The EngineBackend attributes that submit, the stamps and the worker read; fixed once the engine is ready.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub context: i64,
    pub stop_ids: Vec<i64>,
    pub markers: [i64; 3],
    pub engine_id: Option<String>,
    pub lookup: i64,
    /// Batch mode with serve --draft-stats (#122)
    pub draft_detail: bool,
    /// Opt-in per-request prefix-cache hit/miss stderr telemetry (`--log-prefix-cache` / `CRUCIBLE_LOG_PREFIX_CACHE=1`).
    pub log_prefix_cache: bool,
    /// Client event queue size per job
    pub event_capacity: usize,
    /// The serial worker bounds a think cap; the batch worker pauses a job at its cap.
    pub bounds_think_cap: bool,
    pub counts_stall: bool,
    pub flush_seconds: f64,
    /// server/backend.py: OUTPUT_TIMEOUT_SECONDS for the serial worker (a field, so a test can lower it as the Python
    /// tests patch the module constant)
    pub output_timeout_seconds: f64,
    // From the ready event:
    pub cache_tail: bool,
    pub engine_line_bytes: Option<i64>,
    pub ablate_request: bool,
    pub loop_request: bool,
    pub loop_max_passes: i64,
    pub loop_pass_banks: i64,
    pub loop_ctx: i64,
    pub constraint_ready: bool,
    pub output_sampling_ready: bool,
    pub tool_sampling_ready: bool,
    pub tool_sampling_multi_ready: bool,
    pub tool_match_ready: bool,
    pub thinking_dry_ready: bool,
    pub think_moe_start_ready: bool,
    /// The engine tells apart paused requests with equal tokens by the `slot_generation` of the pause.
    pub pause_id_ready: bool,
    pub router_bias_ready: bool,
    pub route_dump_ready: bool,
    pub has_dflash: bool,
    pub max_spec: i64,
    pub think_moe_top_k_max: i64,
    pub model: ModelInfo,
    pub model_reported: bool,
    pub family_policy: super::family_policy::SchedFamilyPolicy,
    pub ping_op: bool,
    pub kv_pool_op: bool,
    pub kv_pool_release_op: bool,
    pub cache_breakpoints_op: bool,
    /// The engine holds a request at `pause_at` and takes the `append` op.
    pub append_op: bool,
    /// The engine can open a request as a copy of a slot that just ended its prompt (fork.rs).
    pub fork_op: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        EngineConfig {
            context: 32768,
            stop_ids: STOP_IDS.to_vec(),
            markers: lines::MARKERS,
            engine_id: None,
            lookup: LOOKUP_DEPTH,
            draft_detail: false,
            log_prefix_cache: false,
            event_capacity: 32,
            bounds_think_cap: true,
            counts_stall: false,
            flush_seconds: 0.0,
            output_timeout_seconds: OUTPUT_TIMEOUT_SECONDS,
            cache_tail: false,
            engine_line_bytes: None,
            ablate_request: false,
            loop_request: false,
            loop_max_passes: 0,
            loop_pass_banks: 0,
            loop_ctx: 0,
            constraint_ready: false,
            output_sampling_ready: false,
            tool_sampling_ready: false,
            tool_sampling_multi_ready: false,
            tool_match_ready: false,
            thinking_dry_ready: false,
            think_moe_start_ready: false,
            pause_id_ready: false,
            router_bias_ready: false,
            route_dump_ready: false,
            has_dflash: false,
            max_spec: 0,
            think_moe_top_k_max: 0,
            model: legacy_model(),
            model_reported: false,
            family_policy: super::family_policy::SchedFamilyPolicy::for_family(crate::cli::family::FamilyId::FlashNext),
            ping_op: false,
            kv_pool_op: false,
            kv_pool_release_op: false,
            cache_breakpoints_op: false,
            append_op: false,
            fork_op: false,
        }
    }
}

impl EngineConfig {
    /// Return the typed scheduler capability policy for `self.model.arch`.
    /// Uses the cached `family_policy` populated on `ready`, falling back to `from_arch` if a test
    /// mutates `self.model.arch` directly without re-running `validate_ready_base`.
    pub fn policy(&self) -> super::family_policy::SchedFamilyPolicy {
        let resolved = crate::cli::family::FamilyId::from_engine_arch(&self.model.arch);
        if self.family_policy.family == resolved {
            self.family_policy
        } else {
            super::family_policy::SchedFamilyPolicy::for_family(resolved)
        }
    }

    pub fn sampling_limits(&self) -> crate::traits::SamplingLimits {
        crate::traits::SamplingLimits {
            // A fallback vocabulary is not proof of a loaded family.
            arch: self.model_reported.then(|| self.model.arch.clone()),
            tool_sampling: self.tool_sampling_ready,
            tool_sampling_multi: self.tool_sampling_ready && self.tool_sampling_multi_ready,
            // A positive protocol limit alone cannot give a dense or fixed-route model an MoE override.
            think_moe_top_k_max: if self.model_reported && self.policy().supports_think_moe_override {
                self.think_moe_top_k_max
            } else {
                0
            },
        }
    }
}

/// server/backend.py: EngineBackend._validate_ready (the checks that every worker makes).
pub fn validate_ready_base(config: &mut EngineConfig, ready: &Value) -> SchedResult<()> {
    if ready.get("event").and_then(Value::as_str) == Some("admission_refused") {
        if let Some(Value::Str(error)) = ready.get("error") {
            return Err(SchedError::AdmissionRefused(error.clone()));
        }
    }
    let context_ok = ready.get("context").is_some_and(|c| crucible_chat::value::py_eq(c, &Value::Int(config.context)));
    if !matches!(ready, Value::Dict(_)) || ready.get("event").and_then(Value::as_str) != Some("ready") || !context_ok {
        return Err(SchedError::protocol("The engine did not return a valid ready event."));
    }
    config.cache_tail = matches!(ready.get("cache_tail"), Some(Value::Bool(true)));
    if let Some(value) = ready.get("line_bytes") {
        let (low, high) = ENGINE_LINE_BYTES_RANGE;
        match int_of(Some(value)) {
            Some(v) if (low..=high).contains(&v) => config.engine_line_bytes = Some(v),
            _ => return Err(SchedError::protocol("The engine did not return a valid line limit.")),
        }
    }
    config.ablate_request =
        ready.get(crate::ablation::READY_FIELD).is_some_and(|v| crucible_chat::value::py_eq(v, &Value::Int(1)));
    config.loop_request =
        ready.get(crate::looped::READY_FIELD).is_some_and(|v| crucible_chat::value::py_eq(v, &Value::Int(1)));
    config.loop_max_passes = if config.loop_request {
        match int_of(ready.get(crate::looped::READY_MAX_PASSES_FIELD)) {
            Some(v) if (crate::looped::DEFAULT_LOOP_PASSES..=crate::looped::MAX_LOOP_PASSES).contains(&v) => v,
            _ => return Err(SchedError::protocol("The engine did not return a valid loop_max_passes value.")),
        }
    } else {
        0
    };
    config.loop_pass_banks = if config.loop_request {
        match ready.get(crate::looped::READY_PASS_BANKS_FIELD) {
            None => 0,
            Some(v) => match int_of(Some(v)) {
                Some(n) if (1..=crate::looped::MAX_LOOP_PASS_BANKS).contains(&n) => n,
                _ => return Err(SchedError::protocol("The engine did not return a valid loop_pass_banks value.")),
            },
        }
    } else {
        0
    };
    config.loop_ctx = if config.loop_request {
        match ready.get(crate::looped::READY_CTX_FIELD) {
            None => 0,
            Some(v) => match int_of(Some(v)) {
                Some(n) if (crate::looped::MIN_LOOP_CTX..=crate::looped::MAX_LOOP_CTX).contains(&n) => n,
                _ => return Err(SchedError::protocol("The engine did not return a valid loop_ctx value.")),
            },
        }
    } else {
        0
    };
    config.constraint_ready = ready.get("constraint").is_some_and(|v| crucible_chat::value::py_eq(v, &Value::Int(1)));
    config.output_sampling_ready =
        ready.get("output_sampling").is_some_and(|v| crucible_chat::value::py_eq(v, &Value::Int(1)));
    config.tool_sampling_ready = int_of(ready.get("tool_sampling")) == Some(1);
    config.tool_sampling_multi_ready = int_of(ready.get("tool_sampling_multi")) == Some(1);
    config.tool_match_ready = config.tool_sampling_multi_ready && int_of(ready.get("tool_match_len")) == Some(1);
    config.thinking_dry_ready = int_of(ready.get("thinking_dry")) == Some(1);
    config.think_moe_top_k_max = match ready.get("think_moe_top_k_max") {
        None => 0,
        Some(Value::Int(n)) if (0..=MAX_THINK_MOE_TOP_K).contains(n) => *n,
        _ => return Err(SchedError::protocol("The engine did not return a valid think_moe_top_k_max value.")),
    };
    config.model_reported = ready.get("model").is_some();
    if let Some(model) = ready.get("model") {
        config.model = ready_model(model, &config.stop_ids)?;
    }
    config.family_policy = super::family_policy::SchedFamilyPolicy::from_arch(&config.model.arch);
    let policy = config.family_policy;
    config.think_moe_start_ready = config.model_reported
        && policy.supports_think_moe_start
        && matches!(ready.get("think_moe_start"), Some(Value::Int(1)));
    config.pause_id_ready = config.think_moe_start_ready && matches!(ready.get("pause_id"), Some(Value::Int(1)));
    config.router_bias_ready = config.model_reported
        && policy.supports_router_bias
        && matches!(ready.get("router_bias"), Some(Value::Int(1)));
    config.route_dump_ready = config.model_reported
        && policy.supports_route_dump
        && matches!(ready.get("route_dump"), Some(Value::Int(1)));
    config.has_dflash = matches!(ready.get("has_dflash"), Some(Value::Bool(true)));
    config.max_spec = match ready.get("max_spec") {
        None => 0,
        Some(Value::Int(n)) if (0..=super::batch::SPEC_SPAN_MAX as i64).contains(n) => *n,
        _ => return Err(SchedError::protocol("The engine did not return a valid max_spec value.")),
    };
    Ok(())
}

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
        let _ = crate::vision::pixel_files::PixelFiles::remove(self);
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
    pub(super) pd: Option<Box<super::pd::Router>>,
    /// The EngineConfig; the start fills it from the ready event before any other thread reads it.
    pub config: std::sync::RwLock<EngineConfig>,
    pub closed: Event,
    pub fatal: Mutex<Option<String>>,
    /// self.jobs (queue.Queue(maxsize=64))
    pub jobs: BoundedQueue<Arc<SchedJob>>,
    /// Continuations of held jobs (append.rs). At most one for each slot.
    pub(super) appends: Mutex<VecDeque<Arc<SchedJob>>>,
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
    pub(super) fn own(&self, job: &Arc<SchedJob>, queue: impl FnOnce() -> bool) -> SchedResult<()> {
        // The worker can take the siblings as soon as the queue has the job.
        let jobs = super::fork::group(job);
        let mut owned = lock(&self.owned);
        let refusal = if self.closed.is_set() || self.fatal().is_some() {
            Some("The engine is not available. Check its stderr log.")
        } else if !queue() {
            Some("The request queue is full. Try again later.")
        } else {
            None
        };
        if let Some(text) = refusal {
            super::fork::remove_pixels(job);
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

    /// server/backend.py: _next. The next engine event; fatal, closed or 300 s of silence end the wait.
    pub fn next_event(&self, link: &dyn EngineLink) -> SchedResult<Value> {
        {
            let mut w = lock(&self.watch);
            w.awaiting_since = self.clock.monotonic();
            w.awaiting = true;
        }
        let result = (|| {
            for _ in 0..3000 {
                if let Some(event) = link.recv(0.1) {
                    return Ok(event);
                }
                if let Some(fatal) = self.fatal() {
                    return Err(SchedError::Protocol(fatal));
                }
                if self.closed.is_set() {
                    return Err(SchedError::protocol("The engine was stopped."));
                }
            }
            Err(SchedError::protocol("The engine did not respond within 300 seconds."))
        })();
        lock(&self.watch).awaiting = false;
        result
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
                if turn.get("t_first_token").is_none_or(Value::is_null) {
                    turn.insert("t_first_token".into(), Value::Float(t));
                    if let Some(start) = int_of(turn.get("optional_think_start")) {
                        if int_of(event.get("id")) != Some(start) {
                            turn.insert("think_open".into(), Value::Bool(false));
                        }
                    }
                }
                if let Some(id) = int_of(event.get("id")) {
                    if let Some((ref start_seq, ref end_seq)) = job.tool_seqs {
                        let mut matched = lock(&job.tool_match);
                        lines::count_token_seqs(&mut turn, id, job.markers[0], start_seq, end_seq, &mut matched);
                    } else {
                        lines::count_token(&mut turn, id, job.markers);
                    }
                }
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

/// The keyword arguments of submit (and the options dict of the HTTP layer).
#[derive(Clone, Default)]
pub struct SubmitOptions {
    pub cache_prefix_tokens: Option<Value>,
    pub shared_prefix_tokens: Option<Value>,
    pub cache_breakpoints: Option<Value>,
    pub log_turn: bool,
    pub image_offsets: Vec<Value>,
    pub after: Option<Arc<SchedJob>>,
    /// The leader of the n > 1 request whose sibling this job is.
    pub fork_of: Option<Arc<SchedJob>>,
    pub think_cap: Option<i64>,
    pub client_request_id: Option<Value>,
    pub constraint_from: Option<Value>,
    pub prefix_marks: Option<Value>,
    /// Unset uses the family default. An explicit null means the tokenizer has no single-token marker.
    pub think_end_id: Option<Option<i64>>,
    pub tool_start_id: Option<Option<i64>>,
    pub tool_end_id: Option<Option<i64>>,
    pub tool_start_ids: Option<Option<Vec<i64>>>,
    pub tool_end_ids: Option<Option<Vec<i64>>>,
    pub thinking_dry: Option<Value>,
}

impl SubmitOptions {
    pub fn new() -> SubmitOptions {
        SubmitOptions { log_turn: true, ..Default::default() }
    }

    /// The options dict of crate::traits::Backend::submit.
    pub fn from_dict(options: &Dict) -> SubmitOptions {
        let some = |k: &str| options.get(k).filter(|v| !v.is_null()).cloned();
        let seq_of = |v: &Value| -> Option<Vec<i64>> {
            let list = v.as_list()?;
            list.iter().map(|item| int_of(Some(item))).collect()
        };
        SubmitOptions {
            cache_prefix_tokens: some("cache_prefix_tokens"),
            shared_prefix_tokens: some("shared_prefix_tokens"),
            cache_breakpoints: some("cache_breakpoints"),
            log_turn: options.get("log_turn").is_none_or(Value::truthy),
            image_offsets: options
                .get("image_offsets")
                .and_then(Value::as_list)
                .map(<[Value]>::to_vec)
                .unwrap_or_default(),
            after: None,
            fork_of: None,
            think_cap: int_of(options.get("think_cap")),
            client_request_id: some("client_request_id"),
            constraint_from: some("constraint_from"),
            prefix_marks: some("prefix_marks"),
            think_end_id: options.get("think_end_id").map(|v| int_of(Some(v))),
            tool_start_id: options.get("tool_start_id").map(|v| int_of(Some(v))),
            tool_end_id: options.get("tool_end_id").map(|v| int_of(Some(v))),
            tool_start_ids: options.get("tool_start_ids").map(seq_of),
            tool_end_ids: options.get("tool_end_ids").map(seq_of),
            thinking_dry: some("thinking_dry"),
        }
    }
}

/// server/backend.py: engine_penalties. The penalty fields that are not neutral; a continuation adds penalty_prompt.
pub fn engine_penalties(request: &Request) -> Dict {
    let mut fields = Dict::new();
    for (name, value, neutral) in [
        ("presence_penalty", request.presence_penalty, 0.0),
        ("frequency_penalty", request.frequency_penalty, 0.0),
        ("repetition_penalty", request.repetition_penalty, 1.0),
    ] {
        if value != neutral {
            fields.insert(name.into(), Value::Float(value));
        }
    }
    if request.penalized() {
        if let Some(prompt) = request.penalty_prompt {
            fields.insert("penalty_prompt".into(), Value::Int(prompt));
        }
    }
    fields
}

/// json.dumps(value, separators=(",", ":")) (ensure_ascii, allow_nan): the size check of submit.
pub fn dumps_line(value: &Value, allow_nan: bool) -> Option<String> {
    let options = DumpOptions { ensure_ascii: true, allow_nan, ..DumpOptions::compact() };
    pyjson::dumps_with(value, &options).ok()
}

const MAX_TOOL_DELIMITER_TOKENS: usize = 16;

/// Tekken v15 can emit an answer or a tool call directly after [/INST] or [/TOOL_RESULTS].
fn optional_think_start(config: &EngineConfig, prompt: &[i64]) -> Option<i64> {
    config.policy().optional_think_start(prompt.last().copied())
}

/// Replay only committed output in the actual continuation prompt, after any canonicalization.
/// The close token itself is the first row with native routing. Ignore tool tags before that token.
fn resume_phases(
    request: &Request,
    phase_prompt: Option<i64>,
    ids: &[i64],
    end: i64,
    config: &EngineConfig,
    policy: &mut Dict,
) -> Result<(), ApiError> {
    let Some(prompt) = phase_prompt else { return Ok(()) };
    let Some(generated) = usize::try_from(prompt).ok().and_then(|n| ids.get(n..)) else {
        return Err(ApiError::new("The original prompt exceeds the continuation length."));
    };
    let mut output = generated;
    let glm = config.markers == GLM5NEXT_MARKER_IDS;
    if crate::response::should_split_thinking(request.is_chat(), request.enable_thinking, glm) {
        let start = optional_think_start(config, &ids[..prompt as usize]);
        if let Some((index, tail)) = super::payload::thinking_boundary(generated, start, end) {
            if request.think_moe_top_k.is_some() || config.router_bias_ready {
                policy.insert("think_moe_end".into(), Value::Int(prompt + index as i64));
            }
            output = tail;
        }
    }
    super::payload::resume_tool_phase(policy, output, config.tool_match_ready);
    Ok(())
}

type PhaseDelimiters = ([i64; 3], Option<(Vec<i64>, Vec<i64>)>);

/// Resolve phase markers once for both the engine and the token counters. The tokenizer takes precedence.
fn phase_fields(
    config: &EngineConfig,
    request: &Request,
    options: &SubmitOptions,
    ids: &[i64],
    thinking: bool,
    policy: &mut Dict,
) -> Result<PhaseDelimiters, ApiError> {
    if request.think_moe_alpha_norm && request.think_moe_top_k.is_none() {
        return Err(ApiError::param("think_moe_alpha_norm requires think_moe_top_k.", "think_moe_alpha_norm"));
    }
    let marker = |explicit: Option<Option<i64>>, index: usize| {
        explicit.unwrap_or(Some(config.markers[index])).filter(|id| (0..config.model.vocab).contains(id))
    };
    let end = marker(options.think_end_id, 0);
    let want_thinking_dry = thinking
        && options.thinking_dry.is_some()
        && config.thinking_dry_ready
        && config.output_sampling_ready
        && request.top_logprobs == 0
        && end.is_some();
    let engine_phased = config.router_bias_ready || config.route_dump_ready;
    if !request.phased() && !engine_phased && !want_thinking_dry {
        return Ok((config.markers, None));
    }
    let effective_phase_prompt = request.phase_prompt.or_else(|| {
        config
            .router_bias_ready
            .then(|| {
                options
                    .after
                    .as_ref()
                    .map(|prev| int_of(prev.payload.fields.get("think_moe_start")).unwrap_or_else(|| prev.ids_len()))
            })
            .flatten()
    });
    let mut markers = config.markers;
    let mut tool_seqs: Option<(Vec<i64>, Vec<i64>)> = None;
    markers[0] = end.unwrap_or(-1);
    if want_thinking_dry {
        if let Some(dry) = &options.thinking_dry {
            policy.insert("thinking_dry".into(), dry.clone());
        }
        if let Some(prompt) = request.penalty_prompt.or(effective_phase_prompt) {
            policy.insert("penalty_prompt".into(), Value::Int(prompt));
        }
    }
    if let Some(output) = &request.output_sampling {
        if !config.output_sampling_ready {
            return Err(ApiError::param("This engine does not support output_sampling.", "output_sampling")
                .with_code("output_sampling_unsupported"));
        }
        policy.insert("output_sampling".into(), output.to_value());
    }
    if let Some(tool) = &request.tool_sampling {
        if !config.tool_sampling_ready {
            return Err(ApiError::param("This engine does not support tool_sampling.", "tool_sampling")
                .with_code("tool_sampling_unsupported"));
        }
        let valid_seq = |seq: &Option<Option<Vec<i64>>>| -> Option<Vec<i64>> {
            let v = seq.as_ref()?.as_ref()?;
            if (1..=MAX_TOOL_DELIMITER_TOKENS).contains(&v.len())
                && v.iter().all(|id| (0..config.model.vocab).contains(id))
            {
                Some(v.clone())
            } else {
                None
            }
        };
        let multi_requested = options.tool_start_ids.is_some() || options.tool_end_ids.is_some();
        let single_explicit =
            options.tool_start_id.flatten().is_some() || options.tool_end_id.flatten().is_some();
        if single_explicit && multi_requested {
            return Err(ApiError::param(
                "Specify either single-token or multi-token tool delimiters, not both.",
                "tool_sampling",
            )
            .with_code("tool_sampling_unsupported"));
        }
        let single_ids = marker(options.tool_start_id, 1).zip(marker(options.tool_end_id, 2));
        if let Some((start, stop)) = single_ids.filter(|(a, b)| !multi_requested && a != b && Some(*a) != end) {
            markers[1] = start;
            markers[2] = stop;
            policy.insert("tool_sampling".into(), tool.to_value());
            policy.insert("tool_start_id".into(), Value::Int(start));
            policy.insert("tool_end_id".into(), Value::Int(stop));
        } else if multi_requested {
            if !config.tool_sampling_multi_ready {
                return Err(ApiError::param(
                    "This engine does not support multi-token tool_sampling delimiters.",
                    "tool_sampling",
                )
                .with_code("tool_sampling_unsupported"));
            }
            let seqs = valid_seq(&options.tool_start_ids).zip(valid_seq(&options.tool_end_ids));
            let Some((start_seq, end_seq)) =
                seqs.filter(|(a, b)| a != b && end.is_none_or(|e| a.as_slice() != [e]))
            else {
                return Err(ApiError::param(
                    "tool_sampling requires distinct multi-token tool delimiters in the model vocabulary.",
                    "tool_sampling",
                )
                .with_code("tool_sampling_unsupported"));
            };
            markers[1] = -1;
            markers[2] = -1;
            policy.insert("tool_sampling".into(), tool.to_value());
            policy.insert("tool_start_ids".into(), crate::pyval::ints(&start_seq));
            policy.insert("tool_end_ids".into(), crate::pyval::ints(&end_seq));
            tool_seqs = Some((start_seq, end_seq));
        } else {
            return Err(ApiError::param(
                "tool_sampling requires distinct single-token tool delimiters in the model vocabulary.",
                "tool_sampling",
            )
            .with_code("tool_sampling_unsupported"));
        }
    }
    if let Some(k) = request.think_moe_top_k {
        let cap = config.think_moe_top_k_max;
        if cap == 0 {
            return Err(ApiError::param("This engine does not support think_moe_top_k.", "think_moe_top_k")
                .with_code("think_moe_top_k_unsupported"));
        }
        if !(1..=cap).contains(&k) {
            return Err(ApiError::param(
                format!("This engine requires think_moe_top_k in [1,{cap}]."),
                "think_moe_top_k",
            ));
        }
        if let Some(prompt) = request.phase_prompt.filter(|_| config.think_moe_start_ready) {
            policy.insert("think_moe_start".into(), Value::Int(prompt));
        }
        policy.insert("think_moe_top_k".into(), Value::Int(k));
        policy.insert("think_moe_alpha_norm".into(), Value::Int(i64::from(request.think_moe_alpha_norm)));
    }
    policy.insert("in_thinking".into(), Value::Int(i64::from(thinking)));
    if let Some(id) = end {
        policy.insert("think_end_id".into(), Value::Int(id));
    } else if thinking {
        let field = if request.output_sampling.is_some() {
            "output_sampling"
        } else if request.tool_sampling.is_some() {
            "tool_sampling"
        } else if request.think_moe_top_k.is_some() {
            "think_moe_top_k"
        } else if config.router_bias_ready {
            "router_bias"
        } else {
            "route_dump"
        };
        return Err(ApiError::param(format!("This model has no think-end token for {field}."), field));
    }
    if !thinking {
        resume_phases(request, effective_phase_prompt, ids, markers[0], config, policy)?;
        if request.think_moe_top_k.is_none()
            && config.router_bias_ready
            && config.think_moe_start_ready
            && policy.contains_key("think_moe_end")
        {
            if let Some(prompt) = effective_phase_prompt {
                policy.insert("think_moe_start".into(), Value::Int(prompt));
            }
        }
    } else {
        if request.think_moe_top_k.is_none() && config.router_bias_ready && config.think_moe_start_ready {
            if let Some(prompt) = effective_phase_prompt {
                policy.insert("think_moe_start".into(), Value::Int(prompt));
            }
        }
        if config.policy().penalty_prompt_when_thinking {
            // Nano also needs the original boundary for phase routing when penalties are neutral.
            if let Some(prompt) = effective_phase_prompt {
                policy.insert("penalty_prompt".into(), Value::Int(prompt));
            }
        }
    }
    Ok((markers, tool_seqs))
}

/// server/backend.py: EngineBackend.submit up to the queue: the checks, the engine payload and the job.
pub fn build_job(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    let config = shared.config().clone();
    let effective_context = if request.loop_passes >= crate::looped::DEFAULT_LOOP_PASSES && config.loop_ctx > 0 {
        config.context.min(config.loop_ctx)
    } else {
        config.context
    };
    let counts = Value::Dict(crate::dict! {"prompt_tokens" => ids.len(), "max_tokens" => request.max_tokens,
    "context" => effective_context});
    let context_error = |message: String| {
        let mut e = ApiError::param(message, "max_tokens").with_code("context_length");
        e.counts = Some(counts.clone());
        SchedError::Api(e)
    };
    if ids.is_empty() {
        return Err(context_error("The prompt and requested output must fit the configured context.".into()));
    }
    if ids.len() as i64 + request.max_tokens - 1 > effective_context {
        return Err(context_error(format!(
            "The prompt ({} tokens) plus max_tokens ({}) exceeds the context window of {} tokens.",
            ids.len(),
            request.max_tokens,
            effective_context
        )));
    }
    if request.loop_passes >= crate::looped::DEFAULT_LOOP_PASSES {
        if !config.loop_request {
            return Err(SchedError::Api(ApiError::param(
                crate::looped::NO_REQUEST_MODE,
                crate::looped::PASSES_FIELD,
            )));
        }
        if config.loop_max_passes > 0 && request.loop_passes > config.loop_max_passes {
            return Err(SchedError::Api(ApiError::param(
                format!(
                    "{} exceeds the engine limit of {} passes.",
                    crate::looped::PASSES_FIELD,
                    config.loop_max_passes
                ),
                crate::looped::PASSES_FIELD,
            )));
        }
        let need_banks = crate::looped::passes_to_banks(request.loop_passes);
        if config.loop_pass_banks > 0 && need_banks > config.loop_pass_banks {
            return Err(SchedError::Api(ApiError::param(
                format!(
                    "{} requires {} loop pass banks, exceeding the configured pool of {}.",
                    crate::looped::PASSES_FIELD,
                    need_banks,
                    config.loop_pass_banks
                ),
                crate::looped::PASSES_FIELD,
            )));
        }
    }
    let speculates = request.spec != 0 && request.max_tokens > 1;
    let mut policy = crate::dict! {"draft_q" => request.draft_q, "draft_head" => &request.draft_head,
    "mtp_prefix" => request.mtp_prefix};
    if let Some(adapt) = request.draft_adapt {
        policy.insert("draft_adapt".into(), Value::Int(adapt));
    }
    if config.lookup != 0 && speculates {
        policy.insert("lookup".into(), Value::Int(config.lookup));
        policy.insert("lookup_min".into(), Value::Int(LOOKUP_MIN));
    }
    if let Some(shared_prefix) = options.shared_prefix_tokens.as_ref().filter(|v| v.truthy()) {
        policy.insert("shared_prefix_tokens".into(), shared_prefix.clone());
    }
    if config.cache_breakpoints_op && request.cache_control != "bypass" {
        if let Some(bps) = options
            .cache_breakpoints
            .as_ref()
            .filter(|v| v.as_list().is_some_and(|list| !list.is_empty()))
        {
            policy.insert("cache_breakpoints".into(), bps.clone());
        }
    }
    if config.draft_detail && speculates {
        policy.insert("draft_detail".into(), Value::Int(1));
    }
    if let Some(mode) = request.rope_mode.as_ref().filter(|m| !m.is_empty()) {
        policy.insert("rope".into(), Value::str(mode));
    }
    if request.ablate {
        policy.insert(crate::ablation::ENGINE_FIELD.into(), Value::Int(1));
    }
    for (k, v) in crate::looped::engine_fields(request.loop_passes) {
        policy.insert(k, v);
    }
    if request.enable_thinking && config.cache_tail {
        policy.insert("cache_tail".into(), Value::str("guard"));
    }
    let think_open = request.in_thinking.unwrap_or_else(|| {
        options.after.is_none()
            && crate::response::opens_thinking(
                request,
                config.markers == GLM5NEXT_MARKER_IDS || config.policy().think_open_from_model,
            )
    });
    let (markers, tool_seqs) = phase_fields(&config, request, options, ids, think_open, &mut policy)?;
    let mut pixels = None;
    if !request.images.is_empty() {
        // The choices of one request have the same images.
        let files = match options.fork_of.as_ref().and_then(|leader| leader.pixels.as_ref()?.share()) {
            Some(files) => files,
            None => shared.pixels.write(&request.images)?,
        };
        let paths = files.paths();
        if options.image_offsets.len() != request.images.len() || paths.len() != request.images.len() {
            files.remove();
            return Err(SchedError::value("zip() arguments have different lengths"));
        }
        let int_offsets: Option<Vec<i64>> = options.image_offsets.iter().map(|v| int_of(Some(v))).collect();
        let images: Vec<Value> = match int_offsets {
            Some(offsets) => crate::vision::engine_images(&request.images, &offsets, &paths).map_err(|msg| {
                files.remove();
                SchedError::value(msg)
            })?,
            None => request
                .images
                .iter()
                .zip(options.image_offsets.iter())
                .zip(paths.iter())
                .map(|((image, offset), path)| {
                    Value::Dict(crate::dict! {"offset" => offset.clone(),
                    "height" => Value::Int(image.height),
                    "width" => Value::Int(image.width),
                    "digest" => Value::str(&image.digest), "path" => path})
                })
                .collect(),
        };
        policy.insert("images".into(), Value::List(images));
        pixels = Some(files);
    }
    let result = (|| {
        let mut scoring = Dict::new();
        if request.top_logprobs != 0 {
            scoring.insert("top_logprobs".into(), Value::Int(request.top_logprobs));
        }
        let constraint = if request.constraint.as_ref().is_some_and(Value::truthy) {
            super::constraint::engine_constraint(request)
        } else {
            None
        };
        if let Some(constraint) = constraint {
            if !config.constraint_ready {
                return Err(SchedError::Api(
                    ApiError::param("This engine has no structured output.", "response_format")
                        .with_code("constraint_unsupported"),
                ));
            }
            scoring.insert("constraint".into(), constraint);
            if let Some(from) = &options.constraint_from {
                scoring.insert("constraint_from".into(), from.clone());
            }
        }
        let bounded =
            config.bounds_think_cap && options.think_cap.is_some_and(|cap| 0 < cap && cap < request.max_tokens);
        let mut payload = crate::dict! {
            "max_tokens" => if bounded { options.think_cap.unwrap_or(request.max_tokens) } else { request.max_tokens },
            "spec" => request.spec,
            "stop_ids" => crate::pyval::ints(&config.stop_ids),
            "temperature" => request.temperature, "top_k" => request.top_k, "top_p" => request.top_p,
            "min_p" => request.min_p, "seed" => request.seed, "cache_control" => &request.cache_control,
            "cache_prefix_tokens" => options.cache_prefix_tokens.clone().unwrap_or(Value::Int(0)),
        };
        if let Some(cap) = options.think_cap.filter(|cap| config.append_op && !bounded && (1..request.max_tokens).contains(cap)) {
            payload.insert("pause_at".into(), Value::Int(cap));
        }
        payload.extend(policy);
        payload.extend(scoring);
        payload.extend(engine_penalties(request));
        let (payload, size) = super::payload::Payload::prepare(payload, ids);
        let limit = config.engine_line_bytes.unwrap_or(ENGINE_LINE_BYTES);
        if size > limit.saturating_sub(LINE_WRAPPER_BYTES).max(0) as usize {
            return Err(SchedError::Api(
                ApiError::status("The request is too large for the engine. Send a shorter prompt.", 413)
                    .with_code("line_too_large"),
            ));
        }
        let mut turn = lines::new_turn_at(Value::Null, shared.clock.now());
        turn.insert("enabled".into(), Value::Bool(request.crucible_metrics));
        turn.insert("log".into(), Value::Bool(options.log_turn));
        turn.insert("engine_id".into(), config.engine_id.clone().map(Value::Str).unwrap_or(Value::Null));
        turn.insert("max_tokens".into(), Value::Int(request.max_tokens));
        turn.insert(
            "sampled".into(),
            Value::Int(i64::from(
                request.temperature > 0.0
                    || request.output_sampling.as_ref().is_some_and(|o| o.temperature > 0.0)
                    || request.tool_sampling.as_ref().is_some_and(|o| o.temperature > 0.0),
            )),
        );
        if let Some(crid) = lines::client_request_id(options.client_request_id.as_ref()) {
            turn.insert("client_request_id".into(), Value::str(crid));
        }
        turn.insert("speculative".into(), Value::Bool(speculates));
        if config.counts_stall {
            turn.insert("stall_s".into(), Value::Float(0.0));
        }
        let shared_tokens = match &options.shared_prefix_tokens {
            Some(Value::Int(v)) => *v,
            Some(Value::Bool(b)) => i64::from(*b),
            Some(Value::Float(f)) => *f as i64,
            _ => 0,
        };
        turn.insert("shared_prefix_tokens".into(), Value::Int(shared_tokens));
        if let Some(marks) = options.prefix_marks.as_ref().filter(|m| m.truthy()) {
            turn.insert("prefix_marks".into(), marks.clone());
        }
        turn.insert("think_open".into(), Value::Bool(think_open));
        if think_open && request.phase_prompt.is_none() {
            if let Some(start) = optional_think_start(&config, ids) {
                turn.insert("optional_think_start".into(), Value::Int(start));
            }
        }
        if payload.fields.contains_key("in_tool_call") {
            turn.insert("in_tool".into(), Value::Bool(true));
        }
        if let Some(mode) = request.rope_mode.as_ref().filter(|m| !m.is_empty()) {
            turn.insert("rope_mode".into(), Value::str(mode));
        }
        let clamped_from = request.rope_clamped_from;
        if clamped_from != 0 && options.after.is_none() {
            turn.insert("rope_clamp".into(), crate::pyval::ints(&[ids.len() as i64, clamped_from, request.max_tokens]));
        }
        if clamped_from != 0 && !bounded {
            turn.insert("rope_cap".into(), Value::Int(request.max_tokens));
        }
        Ok((payload, turn, bounded))
    })();
    let (payload, turn, bounded) = match result {
        Ok(parts) => parts,
        Err(e) => {
            if let Some(p) = &pixels {
                p.remove();
            }
            return Err(e);
        }
    };
    let job = SchedJob::with_prompt(
        JobParts {
            payload: payload.fields,
            capacity: config.event_capacity,
            turn,
            after: options.after.clone(),
            pixels,
            think_cap: options.think_cap,
            bounded_at: if bounded { options.think_cap } else { None },
            markers,
            tool_seqs,
            native_think_prefill: config.think_moe_start_ready,
            fork_of: options.fork_of.as_ref().map(Arc::downgrade),
        },
        payload.prompt,
    );
    Ok(job)
}

/// server/backend.py: the end of EngineBackend.submit: queue the job and own it, or refuse with 503.
pub(super) fn enqueue(shared: &Shared, job: &Arc<SchedJob>, reservation: Option<Reservation<'_>>) -> SchedResult<()> {
    let publish = || shared.own(job, || shared.jobs.put_nowait(job.clone()).is_ok());
    match reservation {
        Some(slot) => slot.publish(publish),
        None => publish(),
    }
}

/// batch_submit on a Shared without an engine (the unit tests of the admission checks).
pub fn batch_submit_for_test(shared: &Shared, ids: &[i64], request: &Request) -> SchedResult<Arc<SchedJob>> {
    super::batch_backend::batch_submit(shared, ids, request, &SubmitOptions::new())
}

/// server/sd_notify.py: engine_stopped_line. The one log line of an engine death (E3): the fatal text, the exit
/// code or the signal of a killed engine, the port.
pub fn engine_stopped_line(fatal: Option<&str>, code: Option<i64>, port: Option<u16>, systemd: bool) -> String {
    let mut why: Vec<String> = vec![];
    if let Some(f) = fatal.filter(|f| !f.is_empty() && *f != super::link::ENGINE_STOPPED) {
        why.push(f.trim_end_matches('.').to_string());
    }
    match code {
        Some(c) if c < 0 => {
            let signal = -c;
            why.push(format!("killed by signal {signal}, {}", signal_name(signal)));
            if signal == i64::from(libc::SIGKILL) {
                why.push(
                    "the kernel out-of-memory killer sends this signal: see journalctl -k | grep -i 'out of memory'"
                        .into(),
                );
            }
        }
        Some(c) => why.push(format!("exit code {c}")),
        None => {}
    }
    let then = if systemd {
        "systemd starts it again. To keep it stopped, use the stop command of the launcher; do not kill the engine."
    } else {
        "Check the server log before you start it again."
    };
    let where_ = match port {
        Some(p) if p != 0 => format!(" frees port {p}"),
        _ => " frees its port".into(),
    };
    let reason = if why.is_empty() { "no reason given".to_string() } else { why.join("; ") };
    format!("The engine stopped ({reason}). The server exits with code 3 and{where_}. The engine lines above give the cause. {then}")
}

/// signal.Signals(n).name
fn signal_name(signal: i64) -> &'static str {
    const NAMES: [&str; 32] = [
        "unknown",
        "SIGHUP",
        "SIGINT",
        "SIGQUIT",
        "SIGILL",
        "SIGTRAP",
        "SIGABRT",
        "SIGBUS",
        "SIGFPE",
        "SIGKILL",
        "SIGUSR1",
        "SIGSEGV",
        "SIGUSR2",
        "SIGPIPE",
        "SIGALRM",
        "SIGTERM",
        "SIGSTKFLT",
        "SIGCHLD",
        "SIGCONT",
        "SIGSTOP",
        "SIGTSTP",
        "SIGTTIN",
        "SIGTTOU",
        "SIGURG",
        "SIGXCPU",
        "SIGXFSZ",
        "SIGVTALRM",
        "SIGPROF",
        "SIGWINCH",
        "SIGIO",
        "SIGPWR",
        "SIGSYS",
    ];
    usize::try_from(signal).ok().and_then(|i| NAMES.get(i)).copied().unwrap_or("unknown")
}

/// The JobRef of a job (the HTTP layer's handle).
pub fn job_ref(job: &Arc<SchedJob>) -> crate::traits::JobRef {
    job.clone()
}

/// The repository root of the server (Path(__file__).resolve().parents[1] in Python): non-empty CRUCIBLE_ROOT
/// from `environ`, else the normalized compile-time repository root (no ambient `std::env` lookup).
pub fn repo_root(environ: &Environ) -> std::path::PathBuf {
    environ
        .get("CRUCIBLE_ROOT")
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(crate::version::compile_root)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready(fields: &str) -> Value {
        pyjson::loads(fields).unwrap_or(Value::Null)
    }

    // server/tests/test_ready_model.py
    const MODEL: &str = r#"{"arch": "qwen4_exp", "vocab": 248100, "eos": 248044, "layers": 48, "hidden": 2560}"#;

    fn ready_config(model: Option<&str>) -> SchedResult<EngineConfig> {
        let mut config = EngineConfig { context: 64, ..Default::default() };
        let text = match model {
            Some(m) => format!(r#"{{"event": "ready", "context": 64, "cache_tail": true, "model": {m}}}"#),
            None => r#"{"event": "ready", "context": 64, "cache_tail": true}"#.into(),
        };
        validate_ready_base(&mut config, &ready(&text))?;
        Ok(config)
    }

    #[test]
    fn discovery_uses_the_reported_family_and_route_limit() {
        for (arch, max, supported) in [
            ("qwen4_moe", 32, true),
            ("qwen4_exp", 32, true),
            ("glm5_next", 8, true),
            ("inkling2_loop", 4, true),
            ("deepseek_v41", 0, false),
            ("qwen4_moe", 0, false),
            ("qwen4_dense", 32, false),
            ("deepseek_v41", 32, true),
            ("nemochonk", 32, true),
            ("nemochonk", 0, false),
            ("unknown", 32, false),
        ] {
            let model = MODEL.replace("qwen4_exp", arch);
            let mut config = EngineConfig { context: 64, ..Default::default() };
            let event = ready(&format!(
                r#"{{"event":"ready","context":64,"model":{model},
                "output_sampling":1,"tool_sampling":1,"tool_sampling_multi":1,"tool_match_len":1,"think_moe_start":1,"think_moe_top_k_max":{max}}}"#
            ));
            validate_ready_base(&mut config, &event).unwrap();
            assert!(config.output_sampling_ready && config.tool_sampling_ready && config.tool_match_ready);
            assert_eq!(config.think_moe_start_ready, arch == "nemochonk");
            let limits = config.sampling_limits();
            assert_eq!(limits.arch.as_deref(), Some(arch));
            assert_eq!(limits.think_moe_top_k_max > 0, supported, "{arch}");
        }
    }

    #[test]
    fn test_ready_event_sets_the_model() {
        let config = ready_config(Some(MODEL)).expect("ready");
        assert_eq!(
            config.model,
            ModelInfo { arch: "qwen4_exp".into(), vocab: 248100, eos: 248044, layers: 48, hidden: 2560 }
        );
        assert!(config.cache_tail);
        assert_eq!(config.sampling_limits().arch.as_deref(), Some("qwen4_exp"));
        assert!(ready_config(None).unwrap().sampling_limits().arch.is_none());
    }

    #[test]
    fn test_engine_before_issue_47_keeps_the_legacy_model() {
        let config = ready_config(None).expect("ready");
        assert_eq!(config.model, legacy_model());
        assert_eq!((config.model.vocab, config.model.eos), (248320, 248044));
    }

    #[test]
    fn test_invalid_model_fields_are_a_protocol_error() {
        let base = r#""arch": "qwen4_exp", "layers": 48, "hidden": 2560"#;
        for model in [
            "null".to_string(),
            "[]".into(),
            format!(r#"{{{base}, "vocab": true, "eos": 248044}}"#),
            format!(r#"{{{base}, "vocab": 0, "eos": 248044}}"#),
            format!(r#"{{{base}, "vocab": 248100, "eos": 248100}}"#),
            format!(r#"{{{base}, "vocab": 248100, "eos": 7}}"#),
            r#"{"arch": "qwen4_exp", "vocab": 248100, "eos": 248044, "layers": "48", "hidden": 2560}"#.into(),
            r#"{"arch": 3, "vocab": 248100, "eos": 248044, "layers": 48, "hidden": 2560}"#.into(),
            format!(r#"{{{base}, "vocab": 248100, "eos": 248044, "extra": 1}}"#),
            r#"{"arch": "qwen4_exp", "vocab": 248100, "eos": 248044, "layers": 48}"#.into(),
        ] {
            match ready_config(Some(&model)) {
                Err(SchedError::Protocol(_)) => {}
                other => panic!("{model}: {other:?}"),
            }
        }
    }

    #[test]
    fn ready_admission_refused_and_line_bytes() {
        let mut config = EngineConfig { context: 64, ..Default::default() };
        let refused = validate_ready_base(&mut config, &ready(r#"{"event": "admission_refused", "error": "no room"}"#));
        assert!(matches!(refused, Err(SchedError::AdmissionRefused(t)) if t == "no room"));
        assert!(validate_ready_base(&mut config, &ready(r#"{"event": "ready", "context": 63}"#)).is_err());
        assert!(
            validate_ready_base(&mut config, &ready(r#"{"event": "ready", "context": 64, "line_bytes": 10}"#)).is_err()
        );
        assert!(validate_ready_base(&mut config, &ready(r#"{"event": "ready", "context": 64, "line_bytes": 4096}"#))
            .is_ok());
        assert_eq!(config.engine_line_bytes, Some(4096));
    }

    #[test]
    fn engine_environment_keeps_the_allow_list() {
        let environ: Environ = [
            ("CRUCIBLE_FUSE", "1"),
            ("CRUCIBLE_NEMO_TRUNK", "trunk"),
            ("CRUCIBLE_DUMP", "x"),
            ("CRUCIBLE_ALLOWED_HOSTS", "h"),
            ("CRUCIBLE_NO_UPDATE_CHECK", "1"),
            ("NOTIFY_SOCKET", "/s"),
            ("PATH", "/bin"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let (kept, removed) = engine_environment(&environ, None);
        assert_eq!(removed, vec!["CRUCIBLE_DUMP".to_string()]);
        assert_eq!(kept.get("CRUCIBLE_NEMO_TRUNK").map(String::as_str), Some("trunk"));
        assert_eq!(
            kept.keys().cloned().collect::<Vec<_>>(),
            vec!["CRUCIBLE_FUSE".to_string(), "CRUCIBLE_NEMO_TRUNK".into(), "PATH".into()]
        );
    }

    #[test]
    fn engine_environment_sets_runtime_memory_defaults_for_checkpoints_and_preserves_overrides() {
        let dir = std::env::temp_dir().join("crucible-issue83-env-test");
        let environ: Environ = [("PATH", "/bin"), ("HSA_USE_SVM", "1")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let (kept, _) = engine_environment(&environ, Some(&dir));
        assert_eq!(kept.get("HSA_USERPTR_FOR_PAGED_MEM").map(String::as_str), Some("0"));
        assert_eq!(kept.get("HSA_USE_SVM").map(String::as_str), Some("1"), "explicit override preserved");
        assert_eq!(kept.get("GPU_PINNED_MIN_XFER_SIZE").map(String::as_str), Some("65536"));
    }

    #[test]
    fn in_flight_snapshot_formats_active_slots_and_sanitizes_control_chars() {
        let snap = InFlightSnapshot {
            op: "verify_step\nforged".into(),
            started_at: 100.0,
            active: vec![
                ActiveSlotDiag {
                    engine_id: 7,
                    client_request_id: Some("cid-42\n[bad]".into()),
                    phase: "decode",
                    prompt_tokens: 45766,
                    prefilled: 45766,
                    generated: 512,
                    slot_context: 131072,
                    in_cmd: true,
                },
                ActiveSlotDiag {
                    engine_id: 8,
                    client_request_id: None,
                    phase: "prefill",
                    prompt_tokens: 23736,
                    prefilled: 8192,
                    generated: 0,
                    slot_context: 131072,
                    in_cmd: false,
                },
            ],
        };
        let text = snap.format(150.7);
        assert!(!text.contains('\n'));
        assert_eq!(
            text,
            "op=verify_stepforged elapsed=50s active=[id=7* cid=cid-42bad phase=decode prompt=45766 prefilled=45766 gen=512 ctx=131072; id=8 phase=prefill prompt=23736 prefilled=8192 gen=0 ctx=131072]"
        );
    }

    #[test]
    fn test_engine_stopped_line_names_the_cause() {
        // server/tests/test_engine_death_cause.py (the line; the server exit is the service's part)
        let line = engine_stopped_line(Some(super::super::link::ENGINE_STOPPED), Some(1), Some(8080), false);
        assert!(line.starts_with("The engine stopped (exit code 1).") && line.contains("frees port 8080"));
        let killed = engine_stopped_line(None, Some(-9), None, false);
        assert!(
            killed.contains("signal 9, SIGKILL")
                && killed.contains("out-of-memory")
                && killed.contains("frees its port")
        );
        let other = engine_stopped_line(
            Some("The batch worker failed. Restart the server and check its stderr log."),
            None,
            Some(1),
            true,
        );
        assert!(
            other.contains("(The batch worker failed. Restart the server and check its stderr log)")
                && other.contains("systemd starts")
        );
    }

    /// Review R1 M2: mismatched image_offsets length must return an error and remove written pixel files.
    #[test]
    fn build_job_mismatched_image_offsets_fails_and_removes_pixel_files() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct TrackingFiles(Arc<AtomicBool>);
        impl PixelFiles for TrackingFiles {
            fn paths(&self) -> Vec<String> {
                vec!["/tmp/fake-px-0".into()]
            }
            fn remove(&self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        struct TrackingStore(Arc<AtomicBool>);
        impl PixelStore for TrackingStore {
            fn write(&self, _images: &[crate::vision::VisionImage]) -> SchedResult<Box<dyn PixelFiles>> {
                Ok(Box::new(TrackingFiles(self.0.clone())))
            }
            fn close(&self) {}
        }
        let removed = Arc::new(AtomicBool::new(false));
        let mut shared = Shared::new(
            EngineConfig::default(),
            Arc::new(super::super::clock::SystemClock),
            Arc::new(super::super::lines::CaptureSink::default()),
        );
        shared.pixels = Arc::new(TrackingStore(removed.clone()));
        let mut req = Request::new("chat", "crucible", 16, 0);
        req.images = vec![crate::vision::VisionImage {
            width: 32,
            height: 32,
            rgb: Arc::from(vec![0u8; 32 * 32 * 3]),
            digest: "abc".into(),
            unit: crate::vision::UNIT,
            row_end: false,
            downsample_ratio: 0,
        }];
        let opts = SubmitOptions::default(); // image_offsets is empty (len 0 != 1)
        let err =
            build_job(&shared, &[1, 2, 3], &req, &opts).err().expect("expected error on mismatched image_offsets");
        assert!(format!("{err:?}").contains("length") || format!("{err:?}").contains("zip"), "unexpected err: {err:?}");
        assert!(removed.load(Ordering::SeqCst), "pixel files were not removed on mismatch error");
    }

    /// Review R2 M1 + R3 L1: repo_root falls back to normalized compile_root() without reading ambient std::env.
    #[test]
    fn repo_root_defaults_to_version_root_without_env() {
        let empty = Environ::new();
        let fallback = repo_root(&empty);
        assert_eq!(fallback, crate::version::compile_root());
        assert!(!fallback.ends_with(".."), "compile_root should be normalized: {}", fallback.display());
        let mut with_env = Environ::new();
        with_env.insert("CRUCIBLE_ROOT".into(), "/custom/root".into());
        assert_eq!(repo_root(&with_env), std::path::PathBuf::from("/custom/root"));
    }

    #[test]
    fn note_event_line_at_includes_in_flight_detail_when_present() {
        let shared = Shared::new(
            EngineConfig::default(),
            Arc::new(super::super::clock::SystemClock),
            Arc::new(super::super::lines::CaptureSink::default()),
        );
        {
            let mut w = lock(&shared.watch);
            w.measure_gaps = true;
            w.awaiting = true;
            w.awaiting_since = 100.0;
            w.last_event_at = 100.0;
            w.in_flight = Some(InFlightSnapshot {
                op: "prefill".into(),
                started_at: 100.0,
                active: vec![ActiveSlotDiag {
                    engine_id: 22,
                    client_request_id: Some("req-22".into()),
                    phase: "prefill",
                    prompt_tokens: 127_072,
                    prefilled: 97_792,
                    generated: 0,
                    slot_context: 1_048_576,
                    in_cmd: true,
                }],
            });
        }
        let line = shared.note_event_line_at(149.4).expect("expected busy gap line");
        assert!(line.starts_with("watchdog: largest busy engine gap 49.4 s ("), "got: {line}");
        assert!(line.contains("op=prefill"), "got: {line}");
        assert!(line.contains("id=22*"), "got: {line}");
        assert!(line.contains("prefilled=97792"), "got: {line}");
        // Smaller gap does not emit a new line.
        assert!(shared.note_event_line_at(155.0).is_none());
        // Larger gap with no in_flight snapshot omits parenthesized detail.
        lock(&shared.watch).in_flight = None;
        let plain = shared.note_event_line_at(210.0).expect("expected plain busy gap line");
        assert_eq!(plain, "watchdog: largest busy engine gap 55.0 s");
    }

    #[test]
    fn engine_environment_treats_log_prefix_cache_as_server_only() {
        let environ: Environ = [
            ("CRUCIBLE_LOG_PREFIX_CACHE", "1"),
            ("CRUCIBLE_FUSE", "1"),
            ("CRUCIBLE_UNKNOWN_DEBUG", "x"),
            ("PATH", "/bin"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let (kept, removed) = engine_environment(&environ, None);
        assert_eq!(removed, vec!["CRUCIBLE_UNKNOWN_DEBUG".to_string()]);
        assert!(!kept.contains_key(LOG_PREFIX_CACHE_ENV));
        assert!(kept.contains_key("CRUCIBLE_FUSE"));
    }

    #[test]
    fn log_prefix_cache_enabled_respects_flag_and_env() {
        assert!(!log_prefix_cache_enabled(false, None));
        assert!(log_prefix_cache_enabled(true, None));
        assert!(log_prefix_cache_enabled(true, Some("0")));
        for truthy in ["1", "true", "TRUE", "yes", "on", " 1 "] {
            assert!(log_prefix_cache_enabled(false, Some(truthy)), "{truthy}");
        }
        for falsy in ["", "   ", "0", "false", "FALSE", "no", "off", "disabled", "2", "invalid"] {
            assert!(!log_prefix_cache_enabled(false, Some(falsy)), "{falsy}");
        }
    }

    #[test]
    fn build_job_gates_cache_breakpoints_on_ready_cap_and_bypass() {
        let make_shared = |cap: bool| {
            Shared::new(
                EngineConfig { cache_breakpoints_op: cap, ..EngineConfig::default() },
                Arc::new(super::super::clock::SystemClock),
                Arc::new(super::super::lines::CaptureSink::default()),
            )
        };
        let mut req = Request::new("chat", "crucible", 16, 0);
        let mut opts = SubmitOptions {
            cache_breakpoints: Some(Value::List(vec![Value::Int(128), Value::Int(256)])),
            ..SubmitOptions::default()
        };

        // Capability advertised + cache_control=auto -> emits cache_breakpoints.
        let job_on = build_job(&make_shared(true), &[1, 2, 3], &req, &opts).unwrap();
        let bps = job_on.payload.get("cache_breakpoints").and_then(Value::as_list).expect("cache_breakpoints present");
        let vals: Vec<i64> = bps
            .iter()
            .filter_map(|v| match v {
                Value::Int(n) => Some(*n),
                _ => None,
            })
            .collect();
        assert_eq!(vals, vec![128, 256]);

        // Capability NOT advertised -> omitted (backward compatible with older engines).
        let job_off = build_job(&make_shared(false), &[1, 2, 3], &req, &opts).unwrap();
        assert!(job_off.payload.get("cache_breakpoints").is_none());

        // cache_control=bypass -> omitted even when capability is advertised.
        req.cache_control = "bypass".into();
        let job_bypass = build_job(&make_shared(true), &[1, 2, 3], &req, &opts).unwrap();
        assert!(job_bypass.payload.get("cache_breakpoints").is_none());

        // Empty breakpoints list -> omitted even when capability is advertised.
        req.cache_control = "auto".into();
        opts.cache_breakpoints = Some(Value::List(Vec::new()));
        let job_empty = build_job(&make_shared(true), &[1, 2, 3], &req, &opts).unwrap();
        assert!(job_empty.payload.get("cache_breakpoints").is_none());
    }
}
