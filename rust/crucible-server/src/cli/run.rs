//! server/__main__.py main(), line by line: the options and their checks, hy4_start, the start lines and notices,
//! the serial or batched stack, the api key file, the allowed hosts, the signal handling and the clean stop. Every
//! collaborator goes through the Startup trait; the Python names stay in the comments.
mod config;
mod family_init;
mod launch;
mod runtime;

use self::config::{
    resolve_dsv41_expert_stream, resolve_memory_and_cache_layout, resolve_mode_and_defaults,
    validate_sidecar_and_path_flags,
};
use self::family_init::hy4_start;
pub(super) use self::family_init::{validate_draft_overlay_preflight, validate_family_flags};
use self::launch::run_and_cleanup;
use self::runtime::{
    apply_env_and_startup_notices, build_engine_options, resolve_http_and_auth, resolve_vision_and_uma_fit,
};
use super::argparse::Parser;
use super::family::FamilyId;
use super::ip::Ip;
use super::options::{self, normalize_path, Args};
use super::sd_notify::Watchdog;
use super::startup::{Flow, Raised, Startup, Stream, A};
use crucible_chat::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// DRAFT_BLOCKS_FILE_MAX: the engine's file limit (draft_policy.h kDraftBlocksFileMax).
pub const DRAFT_BLOCKS_FILE_MAX: u64 = 64 * 1024;
/// SYSTEM_PROMPT_FILE_MAX: the maximum size of the file given to --system-prompt-file.
pub const SYSTEM_PROMPT_FILE_MAX: u64 = 64 * 1024;
/// WATCHDOG_STALL_DEFAULT
pub const WATCHDOG_STALL_DEFAULT: i64 = 50;
/// EXIT_ENGINE_STOPPED: the engine stopped or failed; the unit's Restart=on-failure starts the server again.
pub const EXIT_ENGINE_STOPPED: i32 = 3;
/// CTX_DEFAULT: the native RoPE context of Flash-Next; the default never turns YaRN on.
pub const CTX_DEFAULT: i64 = 262144;
/// Match kLegacyCacheMib for serial, short-slot and loop-adapter QSA runs.
pub const CONVERSATION_CACHE_MIB_DEFAULT: i64 = 2048;
pub(super) const OTHER_BATCH_CACHE_MIB: i64 = 9700;
/// HOST_RESERVE_MIB_DEFAULT: sent with the default cache only.
pub const HOST_RESERVE_MIB_DEFAULT: i64 = 11264;
/// HY4_CTX_DEFAULT: the one-slot Hy4-flash engine has no memory fit and no conversation cache.
pub const HY4_CTX_DEFAULT: i64 = 32768;
/// backend.MAX_CONVERSATION_CACHE_MIB
pub const MAX_CONVERSATION_CACHE_MIB: i64 = 131072;
/// batch_scheduler.INTERLEAVE_MIN_ROWS
pub const INTERLEAVE_MIN_ROWS: i64 = 300;
/// api.MAX_ALL
pub const MAX_ALL: &str = "max";
/// Default served model ID when no model name is detected or passed, and backwards-compatible
/// request alias when `--model-id` is omitted and defaults to the detected model name.
pub const DEFAULT_MODEL_ID: &str = "crucible";

/// Resolve `(model_id, model_aliases)` from an optional explicit `--model-id` and `model_name`.
/// When `--model-id` is omitted and a model name is known, serve that name and accept `"crucible"`
/// as a backwards-compatible request alias.
pub fn resolve_model_id(explicit: Option<&str>, model_name: &str) -> (String, Vec<String>) {
    match explicit {
        Some(id) => (id.to_string(), vec![]),
        None if !model_name.is_empty() => {
            let aliases = if model_name == DEFAULT_MODEL_ID { vec![] } else { vec![DEFAULT_MODEL_ID.into()] };
            (model_name.to_string(), aliases)
        }
        None => (DEFAULT_MODEL_ID.to_string(), vec![]),
    }
}

/// listen_url
pub fn listen_url(host: Ip, port: i64) -> String {
    match host {
        Ip::V6(_) => format!("http://[{host}]:{port}/v1"),
        Ip::V4(_) => format!("http://{host}:{port}/v1"),
    }
}

/// conversation_cache_notice: one line for stderr when the conversation cache is off, else None.
pub fn conversation_cache_notice(conversation_cache_mib: i64) -> Option<String> {
    if conversation_cache_mib != 0 {
        return None;
    }
    Some(format!(
        "NOTICE: the conversation cache is off (--conversation-cache-mib 0): every follow-up turn prefills the whole \
         conversation again. Use --conversation-cache-mib {CONVERSATION_CACHE_MIB_DEFAULT} --host-reserve-mib \
         {HOST_RESERVE_MIB_DEFAULT}, the default of the batched server and ./crucible start."
    ))
}

// A backend can cache prompt chunks without saving the exact end of a tool reply.
fn extend_tool_tails(explicit: Option<i64>, replay: i64, default_on: bool) -> Result<bool, &'static str> {
    if explicit.is_some_and(|v| v != 0) && replay == 0 {
        return Err("--extend-tool-tails needs session replay (a conversation cache)");
    }
    Ok(explicit.map_or(replay != 0 && default_on, |v| v != 0))
}

/// ngram_notice: warn before model loading when the table uses the engine's default GPU placement.
pub fn ngram_notice(ple_host: Option<&str>) -> Option<&'static str> {
    ngram_notice_for_family(ple_host, false)
}

/// Family-aware n-gram PLE notice: suppress the warning for families without a PLE table.
pub fn ngram_notice_for_family(ple_host: Option<&str>, no_ple_table: bool) -> Option<&'static str> {
    if no_ple_table || ple_host == Some("1") {
        return None;
    }
    Some(
        "WARNING: the n-gram table uses GPU memory because CRUCIBLE_PLE_HOST is not 1. This can leave too little memory \
         for the model and its sessions. Set CRUCIBLE_PLE_HOST=1 before you start the server to keep the table on the host.",
    )
}

/// request_id.resolve_client_request_id_header: the flag wins over the environment variable.
pub fn resolve_client_request_id_header(flag: Option<&str>, env: Option<&str>) -> Result<String, String> {
    const ENV: &str = "CRUCIBLE_CLIENT_REQUEST_ID_HEADER";
    const CREDENTIAL_HEADERS: [&str; 5] = ["authorization", "proxy-authorization", "x-api-key", "cookie", "set-cookie"];
    let (source, name) = match flag {
        Some(f) => ("--client-request-id-header", f.to_string()),
        None => {
            (ENV, env.filter(|v| !v.is_empty()).unwrap_or(crate::service::DEFAULT_CLIENT_REQUEST_ID_HEADER).to_string())
        }
    };
    let repr = |s: &str| crucible_chat::qwen4::py_repr(&Value::str(s));
    let count = name.chars().count();
    if !(1..=64).contains(&count) || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        let short: String = name.chars().take(40).collect();
        return Err(format!("{source}: {} is not a header name (1 to 64 letters, digits or hyphens)", repr(&short)));
    }
    if CREDENTIAL_HEADERS.contains(&name.to_lowercase().as_str()) {
        return Err(format!(
            "{source}: {} carries a credential, and the id is written to the log. Name another header, for example \
             X-Request-Id.",
            repr(&name)
        ));
    }
    Ok(name)
}

/// format(x, "g")
pub fn py_g(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let exp = format!("{x:.5e}");
    let (mantissa, e) = exp.split_once('e').unwrap_or((&exp, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    if (-4..6).contains(&e) {
        let decimals = (5 - e).max(0) as usize;
        let s = format!("{x:.decimals$}");
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
    } else {
        let m = if mantissa.contains('.') { mantissa.trim_end_matches('0').trim_end_matches('.') } else { mantissa };
        format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    }
}

/// version.build_label and startup_line
pub fn build_label(root: &Path) -> String {
    let version = crate::version::binary_version_from(root);
    let commit = crate::version::git_commit(root);
    match commit {
        None => format!("v{version}"),
        Some(_) if version != crate::version::UNKNOWN && at_release_tag(root, &version) => format!("v{version}"),
        Some(c) => format!("development build {c}, based on v{version}"),
    }
}

fn at_release_tag(root: &Path, version: &str) -> bool {
    let out = std::process::Command::new("git")
        .args(["-C", &root.to_string_lossy(), "tag", "--points-at", "HEAD", "--list", &format!("v{version}")])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output();
    match out {
        Ok(o) if o.status.success() => {
            String::from_utf8_lossy(&o.stdout).split_whitespace().collect::<Vec<_>>() == [format!("v{version}")]
        }
        _ => false,
    }
}

pub fn startup_line(root: &Path) -> String {
    let label = build_label(root);
    match crate::version::git_commit(root) {
        Some(c) if label.starts_with('v') => format!("Crucible {label} ({c})"),
        _ => format!("Crucible {label}"),
    }
}

/// A way out of main() before the try block: an exit (parser.error), a return, or an exception.
type Early = Flow;

struct Main<'a, S: Startup> {
    s: &'a mut S,
    parser: Parser,
}

impl<S: Startup> Main<'_, S> {
    fn say(&mut self, text: &str) {
        self.s.write(Stream::Stderr, &format!("{text}\n"));
    }

    /// parser.error(message)
    fn error(&mut self, message: &str) -> Early {
        let exit = self.parser.error(message);
        self.s.write(Stream::Stderr, &exit.stderr);
        Flow::Exit(exit.code)
    }

    /// A file system path of a (possibly relative) Path of the Python process.
    fn fs(&self, p: &str) -> PathBuf {
        if p.starts_with('/') {
            PathBuf::from(p)
        } else {
            self.s.cwd().join(p)
        }
    }

    /// Path.expanduser()
    fn expanduser(&self, p: &str) -> Result<String, Raised> {
        if !p.starts_with('~') {
            return Ok(p.to_string());
        }
        let (user, rest) = match p.find('/') {
            Some(i) => (&p[1..i], &p[i..]),
            None => (&p[1..], ""),
        };
        let home = if user.is_empty() { self.s.env("HOME").or_else(|| home_of(None)) } else { home_of(Some(user)) };
        match home {
            Some(h) => Ok(normalize_path(&format!("{}{rest}", h.trim_end_matches('/')))),
            None => Err(Raised::native("RuntimeError", "Could not determine home directory.")),
        }
    }
}

/// The home folder of a user (pwd.getpwnam or getpwuid).
pub(super) fn home_of(user: Option<&str>) -> Option<String> {
    // SAFETY: getpwnam/getpwuid return a pointer into static storage or null; it is read at once.
    unsafe {
        let entry = match user {
            Some(u) => {
                let c = std::ffi::CString::new(u).ok()?;
                libc::getpwnam(c.as_ptr())
            }
            None => libc::getpwuid(libc::getuid()),
        };
        if entry.is_null() || (*entry).pw_dir.is_null() {
            return None;
        }
        Some(std::ffi::CStr::from_ptr((*entry).pw_dir).to_string_lossy().into_owned())
    }
}

struct Family {
    model: FamilyId,
    hy4_engine_options: Vec<String>,
    hy4flash: Option<super::memory_fit::hy4flash::Arena>,
    native_positions: i64,
}

/// str.isdecimal() and int(): the value of a text of decimal digits (ASCII; a value beyond i64 is i64::MAX).
fn decimal(text: &str) -> Option<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(text.trim_start_matches('0').parse::<i64>().unwrap_or(if text.trim_start_matches('0').is_empty() {
        0
    } else {
        i64::MAX
    }))
}

struct Plan {
    serial: bool,
    systemd: bool,
    stall: i64,
    checkpoint: String,
    engine: String,
    ctx: i64,
    conversation_cache_mib: i64,
    prefill: Option<i64>,
    session_replay: i64,
    engine_options: Vec<String>,
    lookup: i64,
    streams: i64,
    short_streams: i64,
    short_ctx: i64,
    packed_op: String,
    slot_resume: Option<i64>,
    slot_checkpoints: Option<i64>,
    prefill_interleave: i64,
    interleave_min_rows: i64,
    state_dir: Option<String>,
    disk_gib: Option<i64>,
    probation: Option<i64>,
    per_day: Option<i64>,
    max_temp: Option<i64>,
    paged_kv_pool: bool,
    prefill_checkpoint_interval: i64,
    delay: Option<i64>,
    cache_idle: Option<i64>,
    mtp_window: i64,
    fit: String,
    draft_stats: bool,
    log_prefix_cache: bool,
    content_special_tokens: String,
    model_id: String,
    model_name: String,
    model_aliases: Vec<String>,
    clamp_max_tokens: bool,
    default_thinking: bool,
    max_body_mib: i64,
    room: Option<i64>,
    max_thinking: Option<i64>,
    min_thinking: i64,
    stream_tool_calls: bool,
    end_of_turn_guard: bool,
    thinking_loop_guard: bool,
    tool_loop_guard: bool,
    tool_call_retry: bool,
    max_requests_per_client: i64,
    allowed_hosts: Option<crate::hosts::Allowed>,
    request_id_header: String,
    rope_reserve: Option<i64>,
    rope_word: Option<String>,
    lenient_fields: bool,
    extend_tool_tails: bool,
    host: Ip,
    port: i64,
    api_key_file: Option<String>,
    open_in_container: bool,
    no_update_check: bool,
    system_prompt: Option<String>,
}

struct Held<O> {
    backend: Option<O>,
    server: Option<O>,
    watchdog: Option<Arc<Watchdog>>,
    exit_code: i32,
}

fn obj<O: Clone>(o: &Option<O>) -> A<O> {
    match o {
        Some(v) => A::Obj(v.clone()),
        None => A::none(),
    }
}

/// main(): what the process does, as the Python main() returns or raises.
pub fn main<S: Startup>(s: &mut S) -> Flow {
    let version = crate::version::binary_version_from(&s.root());
    let parser = options::parser(&s.prog(), &version, s.columns());
    let argv = s.argv();
    let parsed = parser.parse_args(argv.get(1..).unwrap_or(&[]));
    let mut m = Main { s, parser };
    let mut args = match parsed {
        Ok(ns) => Args(ns),
        Err(exit) => {
            if !exit.stdout.is_empty() {
                m.s.write(Stream::Stdout, &exit.stdout);
            }
            if !exit.stderr.is_empty() {
                m.s.write(Stream::Stderr, &exit.stderr);
            }
            return Flow::Exit(exit.code);
        }
    };
    match start(&mut m, &mut args) {
        Ok(flow) | Err(flow) => flow,
    }
}

fn start<S: Startup>(m: &mut Main<S>, args: &mut Args) -> Result<Flow, Flow> {
    let cwd = m.s.cwd();
    if let Err(msg) = super::temp_env::check_temp_env_os_in_with(&cwd, |name| m.s.env_os(name)) {
        return Err(m.error(&msg));
    }
    let kv_controls = args.kv_pool_controls().map_err(|msg| m.error(msg))?;
    let prefill_checkpoint_interval = args.prefill_checkpoint_interval().map_err(|msg| m.error(msg))?;
    let family = hy4_start(m, args)?;
    let caps = family.model.caps();
    let (expert_stream, expert_fingerprint) = resolve_dsv41_expert_stream(m, args, family.model)?;
    let mode = resolve_mode_and_defaults(m, args, &family)?;
    let sidecars = validate_sidecar_and_path_flags(m, args, mode.serial)?;
    let mem = resolve_memory_and_cache_layout(m, args, &family, &mode, kv_controls, prefill_checkpoint_interval)?;
    let vision_body =
        resolve_vision_and_uma_fit(m, args, &family, &mode, &mem, expert_stream.as_ref(), kv_controls.2)?;
    let engine_options = build_engine_options(
        m,
        args,
        &family,
        &mode,
        &mem,
        vision_body.vision_on,
        kv_controls,
        prefill_checkpoint_interval,
        expert_fingerprint.as_deref(),
    )?;
    let http = resolve_http_and_auth(m, args, &family)?;
    let proc = apply_env_and_startup_notices(m, args, &family, &mode, &mem, &sidecars)?;
    let plan = Plan {
        serial: mode.serial,
        systemd: mode.systemd,
        stall: mode.stall,
        checkpoint: args.str("checkpoint").unwrap_or_default(),
        engine: args.str("engine").unwrap_or_default(),
        ctx: mem.ctx,
        conversation_cache_mib: mem.conversation_cache_mib,
        prefill: mem.prefill,
        session_replay: mem.session_replay,
        engine_options,
        lookup: args.int("lookup").unwrap_or(caps.default_lookup),
        streams: args.int("streams").unwrap_or(1),
        short_streams: mem.short_streams,
        short_ctx: mem.short_ctx,
        packed_op: args.str("packed_op").unwrap_or_default(),
        slot_resume: args.int("slot_resume"),
        slot_checkpoints: args.int("slot_checkpoints"),
        prefill_interleave: args.int("prefill_interleave").unwrap_or(10),
        interleave_min_rows: args.int("interleave_min_rows").unwrap_or(INTERLEAVE_MIN_ROWS),
        state_dir: mem.state_dir,
        disk_gib: mem.disk_gib,
        probation: mem.probation,
        per_day: mem.per_day,
        max_temp: mem.max_temp,
        paged_kv_pool: mode.has_cache_at_zero,
        prefill_checkpoint_interval,
        delay: mem.delay,
        cache_idle: mem.cache_idle,
        mtp_window: mode.mtp_window,
        fit: args.str("fit").unwrap_or_else(|| "auto".into()),
        draft_stats: sidecars.draft_stats,
        log_prefix_cache: crate::sched::backend::log_prefix_cache_enabled(
            args.flag("log_prefix_cache"),
            m.s.env(crate::sched::backend::LOG_PREFIX_CACHE_ENV).as_deref(),
        ),
        content_special_tokens: args.str("content_special_tokens").unwrap_or_default(),
        model_id: http.model_id,
        model_name: http.model_name,
        model_aliases: http.model_aliases,
        clamp_max_tokens: args.flag("clamp_max_tokens"),
        default_thinking: mode.default_thinking,
        max_body_mib: vision_body.max_body_mib,
        room: mode.room_count,
        max_thinking: sidecars.max_thinking,
        min_thinking: sidecars.min_thinking,
        stream_tool_calls: args.str("stream_tool_calls").as_deref() == Some("on"),
        end_of_turn_guard: args.str("end_of_turn_guard").as_deref() == Some("on"),
        thinking_loop_guard: mode.thinking_loop_guard,
        tool_loop_guard: mode.tool_loop_guard,
        tool_call_retry: args.flag("tool_call_retry"),
        max_requests_per_client: args.int("max_requests_per_client").unwrap_or(0),
        allowed_hosts: http.allowed_hosts,
        request_id_header: http.request_id_header,
        rope_reserve: mem.rope_reserve,
        rope_word: mem.rope_word,
        lenient_fields: http.lenient_fields,
        extend_tool_tails: mem.extend_tool_tails,
        host: http.host,
        port: http.port,
        api_key_file: http.api_key_file,
        open_in_container: http.open_in_container,
        no_update_check: super::update_check::startup_disabled(
            args.flag("update_check"),
            args.flag("no_update_check"),
            m.s.env("CRUCIBLE_UPDATE_CHECK").as_deref(),
        ),
        system_prompt: sidecars.system_prompt,
    };
    run_and_cleanup(m, &plan, &mode.defaults, vision_body.vision, proc.capture, http.api_gate, &mode.notifier, &proc.old_handlers)
}

#[cfg(test)]
mod tests;
