//! server/backend.py: the parts of EngineBackend that both workers share: the engine environment and command line,
//! the ready event, the job payload of submit, the client event delivery, the turn stamps, the engine reads and
//! close(). The batch worker (batch.rs) and the serial worker (serial.rs) build on these.
mod config;
mod shared;
mod submit;

pub use config::{legacy_model, ready_model, validate_ready_base, EngineConfig, ModelInfo};
pub(super) use shared::enqueue;
pub use shared::{
    batch_submit_for_test, error_event, ActiveSlotDiag, InFlightSnapshot, KvPoolRelease, KvPoolReleaseWaiter,
    NoPixels, PixelStore, Shared, Watch, MAX_KV_POOL_RELEASES,
};
pub use submit::{build_job, dumps_line, engine_penalties, SubmitOptions};

use super::error::{SchedError, SchedResult};
use super::job::SchedJob;
use super::lines::{self, int_of};
use crucible_chat::pyjson;
use crucible_chat::Value;
use indexmap::IndexMap;
use std::path::Path;
use std::sync::Arc;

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
pub const RUNTIME_MEMORY_DEFAULTS_ENV: [(&str, &str); 4] = [
    ("HSA_SVM_FOR_PAGED_MEM", "0"),
    ("HSA_USERPTR_FOR_PAGED_MEM", "0"),
    ("HSA_USE_SVM", "0"),
    ("GPU_PINNED_MIN_XFER_SIZE", "65536"),
];
/// The client text of an output timeout (backend._stop_output, batch_backend._ready).
pub const OUTPUT_TIMED_OUT: &str = "The output consumer timed out. Retry the request.";

/// server/backend.py: ENGINE_KEEP_SWITCHES (RA-15: the only CRUCIBLE_* engine switches that serve passes on)
pub const ENGINE_KEEP_SWITCHES: [&str; 60] = [
    "CRUCIBLE_ABLATE",
    "CRUCIBLE_ABLATE_FP16",
    "CRUCIBLE_ABLATE_MODE",
    "CRUCIBLE_COMPACT_STATE",
    "CRUCIBLE_DECODE_RING",
    "CRUCIBLE_DRAFT_CHAIN",
    "CRUCIBLE_DRAFT_HEAD",
    "CRUCIBLE_EXACT",
    "CRUCIBLE_EXACT_RESUME",
    "CRUCIBLE_EXPERIMENTAL_PRO_HIGH_CONF",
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
    "CRUCIBLE_MOE_DOWN_LIVE",
    "CRUCIBLE_MOE_TOP_K",
    "CRUCIBLE_MTP_SIDECAR",
    "CRUCIBLE_NEMO_REUSE_REPLY",
    "CRUCIBLE_NEMO_TRUNK",
    "CRUCIBLE_PACKED_ROWS",
    "CRUCIBLE_PAGED_CUT",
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
/// server/backend.py: SERVER_ONLY_VARIABLES (+ M3 plugin/root/re-exec/identity/banner/container/lenient server-only vars).
pub const SERVER_ONLY_VARIABLES: [&str; 12] = [
    "CRUCIBLE_PREFILL_ADAPT",
    "CRUCIBLE_NO_UPDATE_CHECK",
    "CRUCIBLE_UPDATE_CHECK",
    "CRUCIBLE_CLIENT_REQUEST_ID_HEADER",
    LOG_PREFIX_CACHE_ENV,
    "CRUCIBLE_PLUGIN_DIR",
    "CRUCIBLE_ROOT",
    "CRUCIBLE_PRIVATE_RUNTIME_REEXEC",
    crate::identity::FULL_DIGEST_ENV,
    crate::cli::banner::NO_BANNER_ENV,
    crate::cli::api_key::CONTAINER_SWITCH,
    crate::lenient::ENV,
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
        // Align TMPDIR with pixel_files::temp_dir so C++ temp_directory_path resolves the same staging directory.
        if crate::vision::pixel_files::TEMP_ENV_NAMES.iter().any(|name| environ.contains_key(*name)) {
            let resolved = crate::vision::pixel_files::temp_dir_from(environ).to_string_lossy().into_owned();
            if kept.get("TMPDIR").map(String::as_str) != Some(resolved.as_str()) {
                kept.insert("TMPDIR".into(), resolved);
            }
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
    if crucible_chat::nemochonk::is_nemochonk(checkpoint) {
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
    if crucible_chat::nemochonk::is_nemochonk(checkpoint) {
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
    use crate::request::Request;
    use crate::sched::job::PixelFiles;
    use crate::sched::sync::lock;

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
        assert_eq!(kept.get("HSA_SVM_FOR_PAGED_MEM").map(String::as_str), Some("0"));
        assert_eq!(kept.get("HSA_USERPTR_FOR_PAGED_MEM").map(String::as_str), Some("0"));
        assert_eq!(kept.get("HSA_USE_SVM").map(String::as_str), Some("1"), "explicit override preserved");
        assert_eq!(kept.get("GPU_PINNED_MIN_XFER_SIZE").map(String::as_str), Some("65536"));
        assert!(!kept.contains_key("TMPDIR"), "bare environment must stay unchanged");
    }

    #[test]
    fn engine_environment_aligns_tmpdir_with_pixel_files_temp_dir() {
        let base = std::env::temp_dir().join(format!("crucible-tmpdir-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let dir_a = base.join("temp_a");
        let dir_b = base.join("tmp_b");
        let dir_c = base.join("tempdir_c");
        let missing = base.join("does_not_exist");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();
        std::fs::create_dir_all(&dir_c).unwrap();
        let s_a = dir_a.to_string_lossy().into_owned();
        let s_b = dir_b.to_string_lossy().into_owned();
        let s_c = dir_c.to_string_lossy().into_owned();
        let s_missing = missing.to_string_lossy().into_owned();
        let make_env = |pairs: &[(&str, &str)]| -> Environ {
            pairs.iter().map(|(k, v)| ((*k).to_string(), (*v).to_string())).collect()
        };

        // (a) TMPDIR unset with TEMP and TMP set exports TEMP as TMPDIR.
        let (kept_a, _) = engine_environment(&make_env(&[("TEMP", &s_a), ("TMP", &s_b)]), Some(&base));
        assert_eq!(kept_a.get("TMPDIR").map(String::as_str), Some(s_a.as_str()));

        // (b) Invalid TMPDIR with valid TEMP exports TEMP as TMPDIR.
        let (kept_b, _) = engine_environment(&make_env(&[("TMPDIR", &s_missing), ("TEMP", &s_a)]), Some(&base));
        assert_eq!(kept_b.get("TMPDIR").map(String::as_str), Some(s_a.as_str()));

        // (b2) Only TEMPDIR set exports /tmp so C++ temp_directory_path matches pixel_files.
        let (kept_b2, _) = engine_environment(&make_env(&[("TEMPDIR", &s_c)]), Some(&base));
        assert_eq!(kept_b2.get("TMPDIR").map(String::as_str), Some("/tmp"));

        // (b3) Only invalid TMPDIR set exports /tmp.
        let (kept_b3, _) = engine_environment(&make_env(&[("TMPDIR", &s_missing)]), Some(&base));
        assert_eq!(kept_b3.get("TMPDIR").map(String::as_str), Some("/tmp"));

        // (c) Valid TMPDIR is preserved.
        let (kept_c, _) = engine_environment(&make_env(&[("TMPDIR", &s_a), ("TEMP", &s_b)]), Some(&base));
        assert_eq!(kept_c.get("TMPDIR").map(String::as_str), Some(s_a.as_str()));

        // (d) No temp vars set leaves TMPDIR unset.
        let (kept_d, _) = engine_environment(&make_env(&[("PATH", "/bin")]), Some(&base));
        assert!(!kept_d.contains_key("TMPDIR"));

        // (e) Without a checkpoint, TMPDIR is not added.
        let (kept_e, _) = engine_environment(&make_env(&[("TEMP", &s_a)]), None);
        assert!(!kept_e.contains_key("TMPDIR"));

        let _ = std::fs::remove_dir_all(&base);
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
    fn engine_environment_treats_no_banner_as_server_only() {
        let environ: Environ = [
            (crate::cli::banner::NO_BANNER_ENV, "1"),
            ("CRUCIBLE_FUSE", "1"),
            ("PATH", "/bin"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let (kept, removed) = engine_environment(&environ, None);
        assert!(!kept.contains_key(crate::cli::banner::NO_BANNER_ENV));
        assert!(removed.is_empty(), "server-only banner var must not be reported as ignored: {removed:?}");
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

    #[test]
    fn engine_environment_treats_container_open_bind_and_lenient_fields_as_server_only() {
        let environ: Environ = [
            (crate::cli::api_key::CONTAINER_SWITCH, "1"),
            (crate::lenient::ENV, "0"),
            ("CRUCIBLE_FUSE", "1"),
            ("CRUCIBLE_UNKNOWN_SWITCH", "x"),
            ("PATH", "/bin"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        let (kept, removed) = engine_environment(&environ, None);
        assert!(SERVER_ONLY_VARIABLES.contains(&crate::cli::api_key::CONTAINER_SWITCH));
        assert!(SERVER_ONLY_VARIABLES.contains(&crate::lenient::ENV));
        assert_eq!(removed, vec!["CRUCIBLE_UNKNOWN_SWITCH".to_string()]);
        assert!(!kept.contains_key(crate::cli::api_key::CONTAINER_SWITCH));
        assert!(!kept.contains_key(crate::lenient::ENV));
        assert!(kept.contains_key("CRUCIBLE_FUSE"));
    }
}
