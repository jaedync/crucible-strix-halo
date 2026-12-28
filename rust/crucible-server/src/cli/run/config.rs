//! Argument validation, sidecar/addon path checks, and memory/cache/state-dir layout resolution for `cli::run`.
use super::{
    decimal, extend_tool_tails, Family, Main, CTX_DEFAULT, DRAFT_BLOCKS_FILE_MAX, HOST_RESERVE_MIB_DEFAULT,
    INTERLEAVE_MIN_ROWS, MAX_ALL, MAX_CONVERSATION_CACHE_MIB, OTHER_BATCH_CACHE_MIB, SYSTEM_PROMPT_FILE_MAX,
    WATCHDOG_STALL_DEFAULT,
};
use crate::api::{MAX_COUNT, MAX_MTP_WINDOW};
use crate::cli::argparse::Arg;
use crate::cli::defaults::{Field, PyDefaults};
use crate::cli::family::{FamilyId, KvPoolKind};
use crate::cli::formats::{self, Num};
use crate::cli::options::{normalize_path, Args};
use crate::cli::sd_notify::Notifier;
use crate::cli::startup::{Flow, Startup};
use crate::cli::uma_fit::{self, Dsv41ExpertStream};
use crate::rope::{self, ROPE_ENV, YARN_REPLY_RESERVE};
use std::io::Read;
use std::os::unix::fs::OpenOptionsExt;
use std::sync::Arc;

pub(super) struct ModeSettings {
    pub notifier: Arc<Notifier>,
    pub systemd: bool,
    pub stall: i64,
    pub serial: bool,
    pub static_backend: bool,
    pub paged_pool: bool,
    pub paged_qsa: bool,
    pub has_cache_at_zero: bool,
    pub default_thinking: bool,
    pub room_count: Option<i64>,
    pub thinking_loop_guard: bool,
    pub tool_loop_guard: bool,
    pub defaults: PyDefaults,
    pub mtp_window: i64,
}

pub(super) struct SidecarFlags {
    pub draft_capture: Option<String>,
    pub capture_mode: String,
    pub draft_stats: bool,
    pub max_gib: Option<i64>,
    pub min_thinking: i64,
    pub max_thinking: Option<i64>,
    pub system_prompt: Option<String>,
}

fn load_system_prompt_file(path: &std::path::Path) -> Result<String, String> {
    // One open descriptor, then fstat and a bounded read on it: a path swap cannot turn the file
    // into a FIFO or another file after the check. O_NOFOLLOW refuses symbolic links.
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_CLOEXEC | libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| {
            if e.raw_os_error() == Some(libc::ELOOP) {
                format!("--system-prompt-file must be a regular file, not a symbolic link: {}", path.display())
            } else {
                format!("--system-prompt-file must be an existing regular file: {}: {e}", path.display())
            }
        })?;
    let meta =
        file.metadata().map_err(|e| format!("--system-prompt-file cannot be read: {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("--system-prompt-file must be a regular file: {}", path.display()));
    }
    if meta.len() == 0 || meta.len() > SYSTEM_PROMPT_FILE_MAX {
        return Err(format!("--system-prompt-file must be a file of 1 to {SYSTEM_PROMPT_FILE_MAX} bytes"));
    }
    let mut bytes = Vec::new();
    file.take(SYSTEM_PROMPT_FILE_MAX + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("--system-prompt-file cannot be read: {}: {e}", path.display()))?;
    if bytes.len() as u64 > SYSTEM_PROMPT_FILE_MAX {
        return Err(format!("--system-prompt-file must be a file of 1 to {SYSTEM_PROMPT_FILE_MAX} bytes"));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("--system-prompt-file must be valid UTF-8 text: {}", path.display()))?;
    let text = text.trim();
    if text.is_empty() {
        return Err("--system-prompt-file must not be empty or whitespace only".into());
    }
    Ok(text.to_string())
}

pub(super) struct MemoryLayout {
    pub ctx: i64,
    pub rope_reserve: Option<i64>,
    pub rope_word: Option<String>,
    pub prefill: Option<i64>,
    pub short_streams: i64,
    pub short_ctx: i64,
    pub streams: Option<i64>,
    pub conversation_cache_mib: i64,
    pub host_reserve: Option<i64>,
    pub admission: Option<i64>,
    pub uma_reserve_override: Option<i64>,
    pub session_replay: i64,
    pub extend_tool_tails: bool,
    pub state_dir: Option<String>,
    pub cache_idle: Option<i64>,
    pub probation: Option<i64>,
    pub per_day: Option<i64>,
    pub max_temp: Option<i64>,
    pub delay: Option<i64>,
    pub disk_gib: Option<i64>,
}

pub(super) fn resolve_dsv41_expert_stream<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    family: FamilyId,
) -> Result<(Option<Dsv41ExpertStream>, Option<String>), Flow> {
    if family != FamilyId::DeepseekV41 {
        if args.int("dsv41_expert_cache").is_some()
            || args.str("dsv41_expert_store").is_some()
            || args.flag("dsv41_expert_trace")
        {
            return Err(m.error(
                "--dsv41-expert-cache/--dsv41-expert-store/--dsv41-expert-trace are for DeepSeek-V4.1-Flash checkpoints only",
            ));
        }
        return Ok((None, None));
    }
    let checkpoint = m.fs(&args.str("checkpoint").unwrap_or_default());
    let expert_store = match args.str("dsv41_expert_store") {
        Some(raw) if raw.is_empty() => Some(String::new()),
        Some(raw) => {
            let expanded = m.expanduser(&raw).map_err(Flow::Raise)?;
            let resolved = normalize_path(&m.fs(&expanded).to_string_lossy());
            args.set("dsv41_expert_store", Arg::Str(resolved.clone()));
            Some(resolved)
        }
        None => None,
    };
    let mut stream = uma_fit::resolve_dsv41_expert_stream(
        args.int("dsv41_expert_cache"),
        expert_store.as_deref(),
        args.flag("dsv41_expert_trace"),
        &checkpoint,
    )
    .map_err(|e| m.error(&e))?;
    let mut fingerprint = None;
    if let Some(stream) = stream.as_mut() {
        let cfg = formats::deepseekv41_config(&checkpoint).map_err(|e| m.error(&e))?;
        let fp = uma_fit::validate_dsv41_expert_stream(&checkpoint, &cfg, stream).map_err(|e| m.error(&e))?;
        stream.fingerprint = Some(fp.clone());
        fingerprint = Some(fp);
    }
    Ok((stream, fingerprint))
}

struct StackMode {
    notifier: Arc<Notifier>,
    systemd: bool,
    stall: i64,
    serial: bool,
    static_backend: bool,
    paged_pool: bool,
    paged_qsa: bool,
    has_cache_at_zero: bool,
    default_thinking: bool,
}

fn resolve_systemd_and_stack_mode<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    family: &Family,
) -> Result<StackMode, Flow> {
    let caps = family.model.caps();
    let default_thinking = args.str("default_thinking").map_or_else(|| family.model.thinking(), |s| s == "on");
    // The three service names leave the environment here, so that no later child process inherits them.
    let pid = m.s.pid();
    let log = m.s.log();
    let mut notifier = {
        let s = &mut *m.s;
        Notifier::from_environ(&mut |name| s.env_pop(name), pid, log.clone())
    };
    let systemd = args.flag("systemd");
    if !systemd {
        // Without the flag nothing changes: the server sends nothing, whatever the environment holds.
        notifier = Notifier::disabled(log.clone());
    } else if !notifier.enabled() {
        let tail = notifier.refused.as_ref().map(|r| format!(": {r}")).unwrap_or_default();
        return Err(m.error(&format!("--systemd needs NOTIFY_SOCKET (run it from a systemd Type=notify unit){tail}")));
    }
    let notifier = Arc::new(notifier);
    if args.int("watchdog_stall_seconds").is_some() && !systemd {
        return Err(m.error("--watchdog-stall-seconds needs --systemd"));
    }
    let stall = args.int("watchdog_stall_seconds").unwrap_or(WATCHDOG_STALL_DEFAULT);
    if !(10..=600).contains(&stall) {
        return Err(m.error("--watchdog-stall-seconds must be in [10,600]"));
    }
    let serial = args.flag("serial");
    if serial && !args.get("fit").is_none() {
        return Err(m.error("--fit applies to the batched server only; remove it with --serial"));
    }
    if serial && !args.get("streams").is_none() {
        return Err(m.error("--serial runs one request at a time; do not use it with --streams"));
    }
    if !serial && args.get("streams").is_none() {
        args.set("streams", Arg::Int(1)); // #84: the batched stack is the default.
    }
    // Keep the native context unless auto-fit or the caller selected another size.
    if args.get("ctx").is_none() {
        args.set("ctx", Arg::Int(caps.default_ctx));
    }
    let qsa = family.model.is_qsa();
    let static_backend = serial || m.s.env_os("CRUCIBLE_LOOP_ADAPTER").is_some();
    let short_streams_initial = args.int("short_streams").unwrap_or(0);
    let paged_pool = match caps.kv_pool {
        KvPoolKind::QsaPaged => !static_backend && short_streams_initial == 0,
        KvPoolKind::AlwaysPaged => !serial,
        KvPoolKind::None => false,
    };
    let paged_qsa = qsa && paged_pool;
    let has_cache_at_zero = paged_pool && caps.has_cache_at_zero;
    if args.get("conversation_cache_mib").is_none() {
        let cache = if qsa {
            uma_fit::qsa_cache_mib(paged_qsa, args.str("pd_config").is_some())
        } else if !caps.supports_conversation_cache || serial {
            0
        } else {
            OTHER_BATCH_CACHE_MIB
        };
        args.set("conversation_cache_mib", Arg::Int(cache));
        if caps.supports_conversation_cache
            && !serial
            && args.get("host_reserve_mib").is_none()
            && args.get("memory_reserve_gib").is_none()
        {
            args.set("host_reserve_mib", Arg::Int(HOST_RESERVE_MIB_DEFAULT));
        }
    }
    Ok(StackMode {
        notifier,
        systemd,
        stall,
        serial,
        static_backend,
        paged_pool,
        paged_qsa,
        has_cache_at_zero,
        default_thinking,
    })
}

pub(super) fn resolve_mode_and_defaults<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    family: &Family,
) -> Result<ModeSettings, Flow> {
    let StackMode {
        notifier,
        systemd,
        stall,
        serial,
        static_backend,
        paged_pool,
        paged_qsa,
        has_cache_at_zero,
        default_thinking,
    } = resolve_systemd_and_stack_mode(m, args, family)?;
    // These options exist only in the batched stack: None means "not given", so that --serial can refuse them.
    for (flag, dest) in [
        ("--slot-resume", "slot_resume"),
        ("--slot-checkpoints", "slot_checkpoints"),
        ("--packed-op", "packed_op"),
        ("--prefill-interleave", "prefill_interleave"),
        ("--interleave-min-rows", "interleave_min_rows"),
        ("--draft-capture", "draft_capture"),
        ("--draft-blocks", "draft_blocks"),
        ("--memory-reserve-gib", "memory_reserve_gib"),
        ("--admission-reserve-mib", "admission_reserve_mib"),
        ("--prompt-cache-ram-margin-gib", "prompt_cache_ram_margin_gib"),
    ] {
        if serial && !args.get(dest).is_none() {
            return Err(m.error(&format!("{flag} needs the batched stack; do not use it with --serial")));
        }
    }
    let output_sampling_preset = args.str("output_sampling_preset").unwrap_or_else(|| "none".into());
    if serial && output_sampling_preset != "none" {
        return Err(m.error("--output-sampling-preset needs the batched stack; do not use it with --serial"));
    }
    if args.get("packed_op").is_none() {
        args.set("packed_op", Arg::Str("verify_step".into()));
    }
    if args.get("prefill_interleave").is_none() {
        args.set("prefill_interleave", Arg::Int(10));
    }
    if args.get("interleave_min_rows").is_none() {
        args.set("interleave_min_rows", Arg::Int(INTERLEAVE_MIN_ROWS));
    }
    let exact_mode = m.s.env("CRUCIBLE_EXACT").is_some_and(|v| v.trim() == "1");
    let room_count = match args.str("thinking_answer_room") {
        None => exact_mode.then_some(0),
        Some(room) if room == "auto" => None,
        Some(room) => {
            let n = decimal(&room);
            if n.is_none_or(|v| v > 262144) {
                return Err(m.error("--thinking-answer-room must be auto or a token count in [0,262144]"));
            }
            n
        }
    };
    let thinking_loop_guard = !exact_mode && args.str("thinking_loop_guard").as_deref() == Some("on");
    let tool_loop_guard = !exact_mode && args.str("tool_loop_guard").as_deref() == Some("on");
    let count_text = args.str("default_max_tokens").unwrap_or_default();
    let count = if count_text == MAX_ALL {
        Field::Max
    } else {
        let n = decimal(&count_text)
            .ok_or_else(|| m.error(&format!("--default-max-tokens must be a count in [1,{MAX_COUNT}] or {MAX_ALL}")))?;
        Field::Num(Num::Int(n))
    };
    let checkpoint_path = m.fs(&args.str("checkpoint").unwrap_or_default());
    let defaults = family
        .model
        .defaults(&checkpoint_path, args, count)
        .map_err(|error| m.error(&format!("{error} (server default)")))?;
    let mtp_window = args.int("mtp_window").expect("hy4_start resolves the server window");
    if !(0..=MAX_MTP_WINDOW).contains(&mtp_window) {
        return Err(m.error(&format!("--mtp-window must be in [0,{MAX_MTP_WINDOW}]")));
    }
    Ok(ModeSettings {
        notifier,
        systemd,
        stall,
        serial,
        static_backend,
        paged_pool,
        paged_qsa,
        has_cache_at_zero,
        default_thinking,
        room_count,
        thinking_loop_guard,
        tool_loop_guard,
        defaults,
        mtp_window,
    })
}

fn validate_addon_paths<S: Startup>(m: &mut Main<S>, args: &mut Args) -> Result<(), Flow> {
    if let Some(ablate_raw) = args.str("ablate") {
        let ablate = m.expanduser(&ablate_raw).map_err(Flow::Raise)?;
        if ablate.is_empty() || ablate.len() > 4096 || ablate.chars().any(char::is_control) {
            return Err(m.error("--ablate must be a valid file path"));
        }
        let ablate_fs = m.fs(&ablate);
        if !ablate_fs.is_file() {
            return Err(m.error(&format!("--ablate must be an existing file: {}", ablate_fs.display())));
        }
        args.set("ablate", Arg::Str(normalize_path(&ablate_fs.to_string_lossy())));
    }
    if args.str("ablate_mode").is_some()
        && args.str("ablate").is_none()
        && m.s.env("CRUCIBLE_ABLATE").is_none_or(|v| v.is_empty())
    {
        return Err(m.error("--ablate-mode requires --ablate PATH (or CRUCIBLE_ABLATE)"));
    }
    if let Some(dflash) = args.str("dflash") {
        let dflash = m.expanduser(&dflash).map_err(Flow::Raise)?;
        args.set("dflash", Arg::Str(dflash.clone()));
        if dflash.is_empty() || dflash.len() > 4096 || dflash.chars().any(char::is_control) || !m.fs(&dflash).is_dir() {
            return Err(m.error("--dflash must be an existing directory"));
        }
    }
    if let Some(lora_raw) = args.str("lora") {
        if lora_raw.is_empty() {
            return Err(m.error("--lora requires a directory path"));
        }
        if lora_raw.len() > 4096
            || lora_raw.bytes().any(|b| b < 0x20 || b == 0x7f)
            || lora_raw.split('/').any(|c| c == "..")
        {
            return Err(m.error("--lora must be a valid directory path without '..' traversal components"));
        }
        let expanded = m.expanduser(&lora_raw).map_err(Flow::Raise)?;
        if expanded.split('/').any(|c| c == "..") {
            return Err(m.error("--lora must be a valid directory path without '..' traversal components"));
        }
        let absolute = if expanded.starts_with('/') {
            normalize_path(&expanded)
        } else {
            normalize_path(&format!("{}/{expanded}", m.s.cwd().to_string_lossy()))
        };
        if !m.fs(&absolute).is_dir() {
            return Err(m.error("--lora must be an existing directory"));
        }
        args.set("lora", Arg::Str(absolute));
    }
    Ok(())
}

pub(super) fn validate_sidecar_and_path_flags<S: Startup>(
    m: &mut Main<S>,
    args: &mut Args,
    serial: bool,
) -> Result<SidecarFlags, Flow> {
    let draft_capture = args.str("draft_capture");
    if draft_capture.as_deref().is_some_and(|p| !p.starts_with('/')) {
        return Err(m.error("--draft-capture must be an absolute directory path"));
    }
    let capture_mode = args.str("draft_capture_mode").unwrap_or_default();
    let draft_stats = args.flag("draft_stats");
    if draft_stats && (draft_capture.is_none() || capture_mode != "counts" || serial) {
        return Err(m.error("--draft-stats needs --draft-capture in counts mode and the batch server"));
    }
    let max_gib = args.int("draft_capture_max_gib");
    if draft_capture.is_none() && (capture_mode != "counts" || max_gib.is_some()) {
        return Err(m.error("--draft-capture-mode and --draft-capture-max-gib need --draft-capture"));
    }
    if max_gib.is_some_and(|g| capture_mode != "tokens" || !(1..=1024).contains(&g)) {
        return Err(m.error("--draft-capture-max-gib needs --draft-capture-mode tokens and a value in [1,1024]"));
    }
    if let Some(blocks) = args.str("draft_blocks") {
        let meta = std::fs::metadata(m.fs(&blocks));
        if !blocks.starts_with('/') || !meta.as_ref().is_ok_and(|md| md.is_file()) {
            return Err(m.error("--draft-blocks must be an absolute path of an existing file"));
        }
        // The engine reads at most 64 KiB (kDraftBlocksFileMax).
        let size = meta.map(|md| md.len()).unwrap_or(0);
        if !(size > 0 && size <= DRAFT_BLOCKS_FILE_MAX) {
            return Err(m.error(&format!("--draft-blocks must be a file of 1 to {DRAFT_BLOCKS_FILE_MAX} bytes")));
        }
    }
    let system_prompt = match args.str("system_prompt_file") {
        Some(raw) => {
            let expanded = m.expanduser(&raw).map_err(Flow::Raise)?;
            if expanded.is_empty() || expanded.len() > 4096 || expanded.chars().any(char::is_control) {
                return Err(m.error("--system-prompt-file must be a valid file path"));
            }
            let path = m.fs(&expanded);
            match load_system_prompt_file(&path) {
                Ok(text) => Some(text),
                Err(message) => return Err(m.error(&message)),
            }
        }
        None => None,
    };
    validate_addon_paths(m, args)?;
    let min_thinking = args.int("min_thinking_tokens").unwrap_or(0);
    if !(0..=262144).contains(&min_thinking) {
        return Err(m.error("--min-thinking-tokens must be in [0,262144]"));
    }
    let max_thinking = args.int("max_thinking_tokens");
    if max_thinking.is_some_and(|v| !(1..=262144).contains(&v)) {
        return Err(m.error("--max-thinking-tokens must be in [1,262144]"));
    }
    if args.int("moe_top_k").is_some_and(|v| !(1..=32).contains(&v)) {
        return Err(m.error("--moe-top-k must be an integer in 1..=32"));
    }
    Ok(SidecarFlags { draft_capture, capture_mode, draft_stats, max_gib, min_thinking, max_thinking, system_prompt })
}

struct ReserveBudget {
    conversation_cache_mib: i64,
    host_reserve: Option<i64>,
    admission: Option<i64>,
    uma_reserve_override: Option<i64>,
}

fn resolve_reserves_and_ple_margin<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    mut conversation_cache_mib: i64,
) -> Result<ReserveBudget, Flow> {
    let caps = family.model.caps();
    let checkpoint_path = m.fs(&args.str("checkpoint").unwrap_or_default());
    let memory_reserve_gib = args.int("memory_reserve_gib");
    if memory_reserve_gib.is_some_and(|g| !(1..=128).contains(&g)) {
        return Err(m.error("--memory-reserve-gib must be in [1,128] GiB"));
    }
    let memory_reserve_mib = memory_reserve_gib.map(|g| g * 1024);
    let mut host_reserve = args.int("host_reserve_mib");
    let pool_uses_host_reserve = mode.paged_pool && caps.host_reserve_without_cache;
    if host_reserve.is_some_and(|h| {
        (conversation_cache_mib == 0 && !pool_uses_host_reserve) || !(1024..=MAX_CONVERSATION_CACHE_MIB).contains(&h)
    }) {
        return Err(m.error(&format!(
            "--host-reserve-mib needs --conversation-cache-mib or a paged KV pool and a value in [1024,{MAX_CONVERSATION_CACHE_MIB}]"
        )));
    }
    if host_reserve.is_none()
        && memory_reserve_mib.is_some()
        && (conversation_cache_mib != 0 || pool_uses_host_reserve)
    {
        host_reserve = memory_reserve_mib;
    }
    let prompt_cache_ram_margin_gib = args.int("prompt_cache_ram_margin_gib");
    if prompt_cache_ram_margin_gib
        .is_some_and(|g| !(0..=crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB).contains(&g))
    {
        return Err(m.error(&format!(
            "--prompt-cache-ram-margin-gib must be in [0,{}]",
            crate::sched::slot_lru::MAX_PROMPT_CACHE_RAM_MARGIN_GIB
        )));
    }
    if let Some(margin_gib) = prompt_cache_ram_margin_gib {
        if margin_gib > 0 && (conversation_cache_mib > 0 || mode.paged_qsa) {
            let ple_streaming = m.s.env("CRUCIBLE_PLE_HOST").as_deref() == Some("1")
                || (caps.has_ple_table && uma_fit::has_ple_sidecar(&checkpoint_path));
            if ple_streaming {
                let dec = crate::sched::slot_lru::guard_prompt_cache_ram_margin(
                    crate::sched::slot_lru::PromptCacheRamMarginRequest {
                        available_for_cache_and_reserve_mib: None,
                        requested_cache_mib: conversation_cache_mib,
                        host_reserve_mib: host_reserve.unwrap_or(8192),
                        explicit_host_reserve: host_reserve.is_some(),
                        ple_host_streaming: true,
                        prompt_cache_ram_margin_gib: margin_gib,
                        explicit_margin: true,
                    },
                );
                conversation_cache_mib = dec.effective_cache_mib;
                host_reserve = Some(dec.effective_host_reserve_mib.min(MAX_CONVERSATION_CACHE_MIB));
            }
        }
    }
    let explicit_host_reserve = host_reserve;
    let explicit_admission_reserve = args.int("admission_reserve_mib");
    let admission = explicit_admission_reserve.or(memory_reserve_mib);
    if admission.is_some_and(|a| !(1024..=1048576).contains(&a)) {
        return Err(m.error("--admission-reserve-mib must be in [1024,1048576] MiB"));
    }
    let uma_reserve_override = match (explicit_host_reserve, explicit_admission_reserve, memory_reserve_mib) {
        (Some(h), Some(a), _) => Some(h.max(a)),
        (None, Some(a), _) => Some(a),
        (Some(h), None, Some(mem)) => Some(h.max(mem)),
        (Some(h), None, None) => Some(h),
        (None, None, Some(mem)) => Some(mem),
        (None, None, None) => None,
    };
    Ok(ReserveBudget { conversation_cache_mib, host_reserve, admission, uma_reserve_override })
}

struct ReplayStateConfig {
    session_replay: i64,
    extend_tool_tails: bool,
    state_dir: Option<String>,
    cache_idle: Option<i64>,
    probation: Option<i64>,
    per_day: Option<i64>,
    max_temp: Option<i64>,
    delay: Option<i64>,
    disk_gib: Option<i64>,
}

#[allow(clippy::too_many_arguments)]
fn resolve_replay_and_state_dir<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    conversation_cache_mib: i64,
    env_word: Option<&str>,
    ctx: i64,
) -> Result<ReplayStateConfig, Flow> {
    let caps = family.model.caps();
    let has_cache = conversation_cache_mib != 0 || mode.has_cache_at_zero;
    if args.int("session_replay").is_some_and(|v| v != 0) && !has_cache {
        return Err(m.error("--session-replay needs --conversation-cache-mib or a paged KV pool"));
    }
    // User decision (Oct 4): replay is the default whenever a conversation cache exists.
    let session_replay = args.int("session_replay").unwrap_or(i64::from(has_cache));
    // Unified paged KV has no unpaged BatchPrefixCache tail store; running tool_tail::extend
    // prefills without saving a recurrent checkpoint and stalls Turn N+1 in tool_tail::wait.
    let default_extend_tool_tails = caps.default_extend_tool_tails && !mode.paged_qsa;
    let extend_tool_tails =
        extend_tool_tails(args.int("extend_tool_tails"), session_replay, default_extend_tool_tails)
            .map_err(|msg| m.error(msg))?;
    let mut state_dir = args.str("state_dir");
    if let Some(dir) = state_dir.clone() {
        if mode.serial || session_replay == 0 {
            return Err(m.error("--state-dir needs session replay (a conversation cache) and not --serial"));
        }
        if let Some(e) = rope::state_dir_error(env_word, ctx, family.native_positions) {
            return Err(m.error(&e));
        }
        let expanded = m.expanduser(&dir).map_err(Flow::Raise)?;
        let absolute = if expanded.starts_with('/') {
            expanded
        } else {
            normalize_path(&format!("{}/{expanded}", m.s.cwd().to_string_lossy()))
        };
        state_dir = Some(absolute);
    }
    let cache_idle = args.int("cache_idle_minutes");
    if cache_idle.is_some_and(|c| mode.serial || (!has_cache && c != 0) || !(0..=10080).contains(&c)) {
        return Err(m.error(
            "--cache-idle-minutes needs --conversation-cache-mib or a paged KV pool, a value in [0,10080], and not --serial",
        ));
    }
    let probation = args.int("cache_probation");
    if probation.is_some() && (mode.serial || !has_cache) {
        return Err(m.error("--cache-probation needs --conversation-cache-mib or a paged KV pool and not --serial"));
    }
    let per_day = args.int("state_disk_write_gib_per_day");
    if per_day.is_some() && state_dir.is_none() {
        return Err(m.error("--state-disk-write-gib-per-day needs --state-dir"));
    }
    let max_temp = args.int("state_disk_max_temp_c");
    if max_temp.is_some_and(|c| state_dir.is_none() || !(0..=i64::from(i32::MAX)).contains(&c)) {
        return Err(m.error("--state-disk-max-temp-c needs --state-dir and a non-negative 32-bit integer"));
    }
    let delay = args.int("state_disk_write_delay_ms");
    if delay.is_some_and(|d| state_dir.is_none() || !(0..=60000).contains(&d)) {
        return Err(m.error("--state-disk-write-delay-ms needs --state-dir and a value in [0,60000]"));
    }
    let disk_gib = args.int("state_disk_gib");
    if disk_gib.is_some_and(|g| state_dir.is_none() || !(1..=65536).contains(&g)) {
        return Err(m.error("--state-disk-gib needs --state-dir and a value in [1,65536]"));
    }
    Ok(ReplayStateConfig {
        session_replay,
        extend_tool_tails,
        state_dir,
        cache_idle,
        probation,
        per_day,
        max_temp,
        delay,
        disk_gib,
    })
}

pub(super) fn resolve_memory_and_cache_layout<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    kv_controls: (Option<f64>, Option<f64>, u64),
    prefill_checkpoint_interval: i64,
) -> Result<MemoryLayout, Flow> {
    let (kv_idle_seconds, kv_cold_seconds, kv_min_segments) = kv_controls;
    let caps = family.model.caps();
    let conversation_cache_mib = args.int("conversation_cache_mib").unwrap_or(0);
    // Y2: above native_positions the engine needs a YaRN word; at or below it every request stays plain.
    let native = family.native_positions;
    let ctx = args.int("ctx").unwrap_or(CTX_DEFAULT);
    let env_word = m.s.env(ROPE_ENV);
    if let Some(e) = rope::context_error(ctx, env_word.as_deref(), native) {
        return Err(m.error(&e));
    }
    let (mut rope_reserve, mut rope_word) = (None, None);
    let word = env_word
        .clone()
        .filter(|w| !w.is_empty())
        .or_else(|| rope::implied_word(ctx, env_word.as_deref(), native).map(str::to_string));
    let yarn_reply_reserve = args.int("yarn_reply_reserve");
    if rope::reserve_word(word.as_deref()) {
        rope_reserve = Some(yarn_reply_reserve.unwrap_or(YARN_REPLY_RESERVE));
        rope_word = word.clone();
    }
    if yarn_reply_reserve.is_some() && rope_reserve.is_none_or(|r| !(1..=MAX_COUNT).contains(&r)) {
        return Err(m.error(&format!(
            "--yarn-reply-reserve needs a count in [1,{MAX_COUNT}] and a YaRN context (--ctx above {native} or {ROPE_ENV}=auto:2 \
             or auto:4)"
        )));
    }
    let prefill = args.int("prefill");
    if !(0..=MAX_CONVERSATION_CACHE_MIB).contains(&conversation_cache_mib)
        || prefill.is_some_and(|p| !(0..=4096).contains(&p))
    {
        return Err(m.error(&format!(
            "The cache must fit 0..{MAX_CONVERSATION_CACHE_MIB} MiB. Prefill rows must fit 0..4096."
        )));
    }
    let short_streams = args.int("short_streams").unwrap_or(0);
    if (kv_idle_seconds.is_some() || kv_cold_seconds.is_some() || kv_min_segments != 0) && !mode.paged_pool {
        return Err(m.error(
            "--kv-idle-shrink-seconds, --kv-cold-max-idle-seconds and --kv-min-segments require a paged KV pool",
        ));
    }
    if prefill_checkpoint_interval > 0 {
        if !mode.paged_pool {
            return Err(m.error("--prefill-checkpoint-interval requires a paged KV pool"));
        }
        if m.s.env("CRUCIBLE_EXACT").as_deref().map(str::trim) == Some("1") {
            return Err(m.error("--prefill-checkpoint-interval cannot be enabled under CRUCIBLE_EXACT=1"));
        }
    }
    let short_ctx = args.int("short_ctx").unwrap_or(0);
    let streams = args.int("streams");
    if args.flag("dflash_tree") {
        let max_tree = caps.dflash_tree_max_streams;
        let ok = max_tree > 0 && args.str("dflash").is_some() && streams.is_some_and(|s| (1..=max_tree).contains(&s));
        if !ok {
            return Err(m.error(
                "--dflash-tree requires Inkling 2 (--streams 1), Muse-Glimmer (--streams 1..8), or NemoChonk (--streams 1..8) with --dflash",
            ));
        }
    }
    if (short_streams != 0 || short_ctx != 0)
        && (mode.serial || !(0 < short_streams && Some(short_streams) < streams) || !(0 < short_ctx && short_ctx < ctx))
    {
        return Err(m.error("--short-streams needs 1..streams-1 slots (not with --serial) and --short-ctx below --ctx"));
    }
    let reserves = resolve_reserves_and_ple_margin(m, args, family, mode, conversation_cache_mib)?;
    let replay =
        resolve_replay_and_state_dir(m, args, family, mode, reserves.conversation_cache_mib, env_word.as_deref(), ctx)?;
    Ok(MemoryLayout {
        ctx,
        rope_reserve,
        rope_word,
        prefill,
        short_streams,
        short_ctx,
        streams,
        conversation_cache_mib: reserves.conversation_cache_mib,
        host_reserve: reserves.host_reserve,
        admission: reserves.admission,
        uma_reserve_override: reserves.uma_reserve_override,
        session_replay: replay.session_replay,
        extend_tool_tails: replay.extend_tool_tails,
        state_dir: replay.state_dir,
        cache_idle: replay.cache_idle,
        probation: replay.probation,
        per_day: replay.per_day,
        max_temp: replay.max_temp,
        delay: replay.delay,
        disk_gib: replay.disk_gib,
    })
}
