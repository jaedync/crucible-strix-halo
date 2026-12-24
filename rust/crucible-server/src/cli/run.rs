//! server/__main__.py main(), line by line: the options and their checks, hy4_start, the start lines and notices,
//! the serial or batched stack, the api key file, the allowed hosts, the signal handling and the clean stop. Every
//! collaborator goes through the Startup trait; the Python names stay in the comments.
use super::api_key::{self, EXIT_BAD_KEY_FILE};
use super::argparse::{Arg, Parser};
use super::defaults::{Field, PyDefaults};
use super::family::{detect_family, format_family_list, FamilyId, KvPoolKind, VisionTemplate};
use super::formats::{self, Num};
use super::ip::Ip;
use super::memory_fit;
use super::options::{self, normalize_path, Args};
use super::sd_notify::{Notifier, Watchdog, WatchdogOptions};
use super::startup::{Call, Class, Flow, Raised, Startup, Stream, A, R};
use crate::api::{MAX_COUNT, MAX_MTP_WINDOW};
use crate::rope::{self, ROPE_ENV, YARN_REPLY_RESERVE};
use crucible_chat::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// DRAFT_BLOCKS_FILE_MAX: the engine's file limit (draft_policy.h kDraftBlocksFileMax).
pub const DRAFT_BLOCKS_FILE_MAX: u64 = 64 * 1024;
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
        let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
        s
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
    native_positions: i64,
}

/// Validate shared family-gated CLI flags against [`super::family::FAMILY_CAPABILITIES`].
pub(super) fn validate_family_flags(family: FamilyId, args: &Args) -> Result<(), String> {
    let caps = family.caps();
    if args.get("dflash").str().is_some() {
        if !caps.supports_dflash {
            let supported = format_family_list(|c| c.supports_dflash);
            return Err(format!("--dflash is only supported for {supported} checkpoints"));
        }
        if caps.dflash_batch_only && args.flag("serial") {
            return Err(format!("{} DFlash requires the batch plugin. Remove --serial.", family.display_name()));
        }
    }
    if args.get("lora").str().is_some() && !caps.supports_lora {
        return Err("--lora is only supported for Flash-Next and Qwen4 MoE checkpoints".into());
    }
    if (args.str("ablate").is_some() || args.str("ablate_mode").is_some()) && !caps.supports_ablate {
        return Err(format!("--ablate is not supported for {} checkpoints", family.display_name()));
    }
    if (args.int("moe_top_k").is_some() || args.flag("moe_alpha_norm")) && !caps.supports_startup_moe_override {
        return Err(format!(
            "--moe-top-k and --moe-alpha-norm are not supported for {} checkpoints",
            family.display_name()
        ));
    }
    if let Some(dt @ ("q8" | "q8-q4_1")) = args.str("kv_cache_dtype").as_deref() {
        if !caps.supports_kv_cache_quant {
            return Err(format!(
                "--kv-cache-dtype {dt} is only supported for Qwen4 MoE and Flash-Next checkpoints"
            ));
        }
    }
    if args.flag("serial") && !caps.supports_serial {
        return Err(format!("--serial is not supported for {} checkpoints", family.display_name()));
    }
    if args.str("state_dir").is_some() && !caps.supports_state_dir {
        return Err(format!("--state-dir is not supported for {} checkpoints", family.display_name()));
    }
    if family == FamilyId::Hy4 && args.int("mtp_window").is_some_and(|v| v != 0) {
        return Err("--mtp-window must be 0 or omitted for Hy4-flash checkpoints (Hy4-flash has no draft head)".into());
    }
    Ok(())
}

/// The absolute `--trunk` directory after the checks that need no engine.
fn check_trunk<S: Startup>(m: &mut Main<S>, raw: &str, is_nemo: bool) -> Result<String, Early> {
    if !is_nemo {
        return Err(m.error("--trunk is only supported for NemoChonk checkpoints"));
    }
    let trunk = m.expanduser(raw).map_err(Flow::Raise)?;
    let dir = m.fs(&trunk);
    let exact = m.s.env("CRUCIBLE_EXACT");
    if let Some(fault) = super::nemochonk::trunk_option_fault(&trunk, &dir, exact.as_deref()) {
        return Err(m.error(&fault));
    }
    Ok(normalize_path(&dir.to_string_lossy()))
}

fn hy4_start<S: Startup>(m: &mut Main<S>, args: &mut Args) -> Result<Family, Early> {
    m.s.set_engine_explicit(!args.get("engine").is_none());
    let build = m.s.root().join("build/engine");
    let checkpoint = args.str("checkpoint").unwrap_or_default();
    let ckpt = m.fs(&checkpoint);
    let family_id = detect_family(&ckpt);
    let caps = family_id.caps();
    // Direct crucible-server starts bypass zero_config. Resolve omitted --mtp-window from the family table.
    if args.int("mtp_window").is_none() {
        args.set("mtp_window", Arg::Int(caps.default_mtp_window));
    }
    let mut family = Family {
        model: family_id,
        hy4_engine_options: vec![],
        native_positions: caps.default_native_positions,
    };
    let k4mc = formats::is_k4mc(&ckpt);
    let engram = args.str("hy4_engram");
    let view = args.str("hy4_view");
    if (engram.is_some() || view.is_some()) && !(k4mc && family_id == FamilyId::Hy4) {
        return Err(
            m.error("--hy4-engram and --hy4-view are for a K4-MC pack (crucible_pack.json format hy4-exl3-mc) only")
        );
    }
    let path_text = |p: PathBuf| normalize_path(&p.to_string_lossy());
    let is_nemo = family_id == FamilyId::NemoChonk;
    if let Some(overlay_raw) = args.str("draft_overlay") {
        if !is_nemo {
            return Err(m.error("--draft-overlay is only supported for NemoChonk checkpoints"));
        }
        let overlay = m.expanduser(&overlay_raw).map_err(Flow::Raise)?;
        if overlay.is_empty() || overlay.len() > 4096 || overlay.chars().any(char::is_control) {
            return Err(m.error("--draft-overlay must be a valid file path"));
        }
        let overlay_fs = m.fs(&overlay);
        if !overlay_fs.is_file() {
            return Err(m.error(&format!("--draft-overlay must be an existing file: {}", overlay_fs.display())));
        }
        args.set("draft_overlay", Arg::Str(normalize_path(&overlay_fs.to_string_lossy())));
    }
    if let Some(sha_raw) = args.str("draft_overlay_sha256") {
        if !is_nemo {
            return Err(m.error("--draft-overlay-sha256 is only supported for NemoChonk checkpoints"));
        }
        if args.str("draft_overlay").is_none() {
            return Err(m.error("--draft-overlay-sha256 requires --draft-overlay PATH"));
        }
        if sha_raw.len() != 64 || !sha_raw.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(m.error("--draft-overlay-sha256 must be 64 hexadecimal characters"));
        }
        args.set("draft_overlay_sha256", Arg::Str(sha_raw.to_ascii_lowercase()));
    }
    if let Some(raw) = args.str("trunk") {
        let trunk = check_trunk(m, &raw, is_nemo)?;
        args.set("trunk", Arg::Str(trunk));
    }
    // Parse family-specific config.json before applying engine/name defaults.
    match family_id {
        FamilyId::DeepseekV41 => {
            let info = formats::deepseekv41_config(&ckpt).map_err(|msg| m.error(&msg))?;
            family.native_positions = info.max_position_embeddings;
        }
        FamilyId::Glm => {
            let info = formats::glm5next_config(&ckpt).map_err(|msg| m.error(&msg))?;
            family.native_positions = info.max_position_embeddings;
        }
        FamilyId::Inkling => {
            let info = formats::inkling2_config(&ckpt).map_err(|msg| m.error(&msg))?;
            family.native_positions = info.max_position_embeddings;
        }
        FamilyId::MuseGlimmer => {
            let info = formats::muse_glimmer_config(&ckpt).map_err(|msg| m.error(&msg))?;
            family.native_positions = info.max_position_embeddings;
        }
        FamilyId::Qwen4Dense => {
            let info = formats::qwen4_dense_config(&ckpt).map_err(|msg| m.error(&msg))?;
            family.native_positions = info.max_position_embeddings;
        }
        _ => {}
    }
    validate_family_flags(family_id, args).map_err(|msg| m.error(&msg))?;
    if args.get("engine").is_none() {
        args.set("engine", Arg::Str(path_text(build.join(caps.engine_binary))));
    }
    if args.str("model_name").unwrap_or_default().is_empty() {
        if let Some(default_name) = caps.default_model_name {
            args.set("model_name", Arg::Str(default_name.into()));
        }
    }
    match family_id {
        FamilyId::NemoChonk => {
            if let Some(dflash_raw) = args.str("dflash") {
                let dflash = m.expanduser(&dflash_raw).map_err(Flow::Raise)?;
                if dflash.is_empty() || dflash.len() > 4096 || dflash.chars().any(char::is_control) {
                    return Err(m.error("--dflash must be an existing directory"));
                }
                let dflash_fs = m.fs(&dflash);
                if !dflash_fs.is_dir() {
                    return Err(m.error("--dflash must be an existing directory"));
                }
                args.set("dflash", Arg::Str(normalize_path(&dflash_fs.to_string_lossy())));
            }
            // Direct crucible-server starts bypass zero_config. Check the final options and current free memory too.
            let meminfo =
                std::fs::read_to_string("/proc/meminfo").map_err(|e| m.error(&format!("/proc/meminfo: {e}")))?;
            let host = super::nemochonk::host_from_meminfo(&meminfo).map_err(|msg| m.error(&msg))?;
            let host = super::uma_fit::cap_host(host, Path::new("/proc"), Path::new("/sys"));
            let layout = super::nemochonk::preflight(&ckpt, args, &host).map_err(|msg| m.error(&msg))?;
            if layout.vision_degraded {
                m.say(formats::VISION_DEGRADED_NOTE);
            }
            args.set("vision", Arg::Bool(layout.vision));
            args.set("host_reserve_mib", Arg::Int(layout.reserve));
            args.set("ctx", Arg::Int(layout.ctx));
            if args.int("streams").is_none() {
                args.set("streams", Arg::Int(layout.streams));
            }
            if args.int("conversation_cache_mib").is_none() {
                args.set("conversation_cache_mib", Arg::Int(super::nemochonk::DEFAULT_CACHE_MIB));
            }
            args.set("prefill", Arg::Int(super::nemochonk::PREFILL));
            args.set("slot_checkpoints", Arg::None);
        }
        FamilyId::Inkling => {
            if let Some(rows) = args.int("prefill") {
                let env = m.s.env("CRUCIBLE_MOE_TOP_K");
                let k = super::moe_fit::routing_k(args.int("moe_top_k"), env.as_deref());
                args.set("prefill", Arg::Int(super::moe_fit::inkling_prefill(rows, k)));
            }
        }
        FamilyId::Hy4 => {
            if k4mc {
                let Some(engram) = engram else {
                    return Err(m.error(
                        "a K4-MC pack has no Engram tables: give --hy4-engram <the kusuriya pack folder>",
                    ));
                };
                family.hy4_engine_options = vec![
                    "--view".into(),
                    view.unwrap_or_else(|| formats::K4MC_VIEWS[0].into()),
                    "--engram".into(),
                    engram,
                ];
            }
            let set = |d: &str| !args.get(d).is_none();
            let refused = [
                ("--conversation-cache-mib", args.int("conversation_cache_mib").is_some_and(|v| v != 0)),
                ("--short-streams", args.int("short_streams").is_some_and(|v| v != 0)),
                ("--fit", set("fit")),
                ("--memory-reserve-gib", set("memory_reserve_gib")),
                ("--admission-reserve-mib", set("admission_reserve_mib")),
                ("--prompt-cache-ram-margin-gib", set("prompt_cache_ram_margin_gib")),
                ("--draft-blocks", set("draft_blocks")),
                ("--draft-capture", set("draft_capture")),
            ];
            for (flag, used) in refused {
                if used {
                    return Err(m.error(&format!(
                        "{flag} is an option of the Flash-Next engine; the Hy4-flash engine (step a) runs one slot with spec 0 and \
                         no conversation cache"
                    )));
                }
            }
            if !matches!(args.int("streams"), None | Some(1)) {
                return Err(m.error("the Hy4-flash engine runs one slot (step a): use --streams 1"));
            }
        }
        _ => {}
    }
    Ok(family)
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
    let (kv_idle_seconds, kv_cold_seconds, kv_min_segments) = args.kv_pool_controls().map_err(|msg| m.error(msg))?;
    let prefill_checkpoint_interval = args.prefill_checkpoint_interval().map_err(|msg| m.error(msg))?;
    let family = hy4_start(m, args)?;
    let caps = family.model.caps();
    let hy4 = family.model == FamilyId::Hy4;
    let mut expert_fingerprint: Option<String> = None;
    let expert_stream = if family.model == FamilyId::DeepseekV41 {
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
        let mut stream = super::uma_fit::resolve_dsv41_expert_stream(
            args.int("dsv41_expert_cache"),
            expert_store.as_deref(),
            args.flag("dsv41_expert_trace"),
            &checkpoint,
        )
        .map_err(|e| m.error(&e))?;
        if let Some(stream) = stream.as_mut() {
            let cfg = formats::deepseekv41_config(&checkpoint).map_err(|e| m.error(&e))?;
            let fp = super::uma_fit::validate_dsv41_expert_stream(&checkpoint, &cfg, stream)
                .map_err(|e| m.error(&e))?;
            stream.fingerprint = Some(fp.clone());
            expert_fingerprint = Some(fp);
        }
        stream
    } else {
        if args.int("dsv41_expert_cache").is_some()
            || args.str("dsv41_expert_store").is_some()
            || args.flag("dsv41_expert_trace")
        {
            return Err(m.error(
                "--dsv41-expert-cache/--dsv41-expert-store/--dsv41-expert-trace are for DeepSeek-V4.1-Flash checkpoints only",
            ));
        }
        None
    };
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
            super::uma_fit::qsa_cache_mib(paged_qsa, args.str("pd_config").is_some())
        } else if hy4 || serial {
            0
        } else {
            OTHER_BATCH_CACHE_MIB
        };
        args.set("conversation_cache_mib", Arg::Int(cache));
        if !hy4 && !serial && args.get("host_reserve_mib").is_none() && args.get("memory_reserve_gib").is_none() {
            args.set("host_reserve_mib", Arg::Int(HOST_RESERVE_MIB_DEFAULT));
        }
    }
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
    let conversation_cache_mib = args.int("conversation_cache_mib").unwrap_or(0);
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
    if (kv_idle_seconds.is_some() || kv_cold_seconds.is_some() || kv_min_segments != 0) && !paged_pool {
        return Err(m.error(
            "--kv-idle-shrink-seconds, --kv-cold-max-idle-seconds and --kv-min-segments require a paged KV pool",
        ));
    }
    if prefill_checkpoint_interval > 0 {
        if !paged_pool {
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
        && (serial || !(0 < short_streams && Some(short_streams) < streams) || !(0 < short_ctx && short_ctx < ctx))
    {
        return Err(m.error("--short-streams needs 1..streams-1 slots (not with --serial) and --short-ctx below --ctx"));
    }
    let memory_reserve_gib = args.int("memory_reserve_gib");
    if memory_reserve_gib.is_some_and(|g| !(1..=128).contains(&g)) {
        return Err(m.error("--memory-reserve-gib must be in [1,128] GiB"));
    }
    let memory_reserve_mib = memory_reserve_gib.map(|g| g * 1024);
    let mut host_reserve = args.int("host_reserve_mib");
    let pool_uses_host_reserve = paged_pool && caps.host_reserve_without_cache;
    if host_reserve.is_some_and(|h| (conversation_cache_mib == 0 && !pool_uses_host_reserve) || !(1024..=MAX_CONVERSATION_CACHE_MIB).contains(&h)) {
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
    let mut conversation_cache_mib = conversation_cache_mib;
    if let Some(margin_gib) = prompt_cache_ram_margin_gib {
        if margin_gib > 0 && (conversation_cache_mib > 0 || paged_qsa) {
            let ple_streaming = m.s.env("CRUCIBLE_PLE_HOST").as_deref() == Some("1")
                || (caps.has_ple_table && super::uma_fit::has_ple_sidecar(&checkpoint_path));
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
    let has_cache = conversation_cache_mib != 0 || has_cache_at_zero;
    if args.int("session_replay").is_some_and(|v| v != 0) && !has_cache {
        return Err(m.error("--session-replay needs --conversation-cache-mib or a paged KV pool"));
    }
    // User decision (Oct 4): replay is the default whenever a conversation cache exists.
    let session_replay = args.int("session_replay").unwrap_or(i64::from(has_cache));
    let extend_tool_tails =
        extend_tool_tails(args.int("extend_tool_tails"), session_replay, caps.default_extend_tool_tails)
            .map_err(|msg| m.error(msg))?;
    let mut state_dir = args.str("state_dir");
    if let Some(dir) = state_dir.clone() {
        if serial || session_replay == 0 {
            return Err(m.error("--state-dir needs session replay (a conversation cache) and not --serial"));
        }
        if let Some(e) = rope::state_dir_error(env_word.as_deref(), ctx, native) {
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
    if cache_idle.is_some_and(|c| serial || (!has_cache && c != 0) || !(0..=10080).contains(&c)) {
        return Err(
            m.error("--cache-idle-minutes needs --conversation-cache-mib or a paged KV pool, a value in [0,10080], and not --serial")
        );
    }
    let probation = args.int("cache_probation");
    if probation.is_some() && (serial || !has_cache) {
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
    let checkpoint = args.str("checkpoint").unwrap_or_default();
    let vision_mode = options::VisionMode::from_args(args);
    let mut vision_on = match vision_mode {
        options::VisionMode::On => true,
        options::VisionMode::Off => false,
        options::VisionMode::Auto => formats::has_runnable_vision_tower(&m.fs(&checkpoint)),
    };
    if vision_on {
        match m.s.tower_fault(&checkpoint) {
            Ok(Some(fault)) => {
                if vision_mode == options::VisionMode::On {
                    return Err(m.error(&format!("--vision: {fault}")));
                }
                vision_on = false;
            }
            Ok(None) => {}
            Err(raised) => return Err(Flow::Raise(raised)),
        }
    }
    if family.model != FamilyId::NemoChonk {
        if let Some(host) = m.s.host_memory() {
            let ckpt_path = m.fs(&checkpoint);
            let kv_dtype = args.str("kv_cache_dtype");
            let moe_base = super::moe_fit::MoeFit::resolve(
                args.int("moe_top_k"),
                prefill,
                args.str("dflash").is_some(),
            )
            .with_tree(args.flag("dflash_tree"));
            let ple_host_active = m.s.env("CRUCIBLE_PLE_HOST").as_deref() == Some("1");
            let check = super::uma_fit::ServeVisionCheck {
                checkpoint: &ckpt_path,
                host: &host,
                mtp_window,
                kv_cache_dtype: kv_dtype.as_deref(),
                moe_base,
                ple_host_active,
                static_backend,
                streams: if serial { 1 } else { streams.unwrap_or(1) },
                ctx,
                short_streams: if serial { 0 } else { short_streams },
                short_ctx: if serial { 0 } else { short_ctx },
                cache_mib: conversation_cache_mib,
                reserve_override_mib: uma_reserve_override,
                kv_min_segments,
                expert_stream: expert_stream.as_ref(),
            };
            if vision_on {
                let vision_required =
                    vision_mode == options::VisionMode::On || options::vision_required_by_flags(args);
                match super::uma_fit::check_serve_vision_uma(&check) {
                    super::uma_fit::VisionUmaOutcome::Fit => {}
                    super::uma_fit::VisionUmaOutcome::DegradeToText(msg) => {
                        if vision_required {
                            return Err(m.error(&msg));
                        }
                        vision_on = false;
                        m.say(formats::VISION_DEGRADED_NOTE);
                    }
                    super::uma_fit::VisionUmaOutcome::Refuse(msg) => {
                        return Err(m.error(&msg));
                    }
                }
            } else {
                match super::uma_fit::check_serve_text_uma(&check) {
                    super::uma_fit::VisionUmaOutcome::Fit => {}
                    super::uma_fit::VisionUmaOutcome::Refuse(msg)
                    | super::uma_fit::VisionUmaOutcome::DegradeToText(msg) => {
                        return Err(m.error(&msg));
                    }
                }
            }
        }
    }
    let max_pixels = args.int("vision_max_pixels");
    if max_pixels.is_some_and(|p| !vision_on || !(65536..=4194304).contains(&p)) {
        return Err(m.error("--vision-max-pixels needs --vision and a value in [65536,4194304]"));
    }
    for (flag, dest, high) in
        [("--vision-max-images", "vision_max_images", 256), ("--vision-max-image-mib", "vision_max_image_mib", 64)]
    {
        if args.int(dest).is_some_and(|v| !vision_on || !(1..=high).contains(&v)) {
            return Err(m.error(&format!("{flag} needs --vision and a value in [1,{high}]")));
        }
    }
    let mut vision = None;
    if vision_on {
        let dsv_vision_pixels = if family.model == FamilyId::DeepseekV41 {
            formats::deepseekv41_config(&m.fs(&checkpoint))
                .ok()
                .map(|c| c.vision_family().max_pixels)
                .unwrap_or(crate::vision::DEEPSEEKV41_VISION.max_pixels)
        } else {
            0
        };
        let (template, family_pixels) = match caps.vision_template {
            VisionTemplate::DeepseekV41 => ("deepseekv41", dsv_vision_pixels),
            VisionTemplate::NemoChonk => ("nemochonk", crate::vision::NEMOCHONK_VISION.max_pixels),
            VisionTemplate::Glm5Next => ("glm5next", crate::vision::GLM5NEXT_VISION.max_pixels),
            VisionTemplate::Hy4 => ("hy4", formats::HY4_MAX_PIXELS),
            VisionTemplate::Qwen => ("qwen", formats::QWEN_MAX_PIXELS),
            VisionTemplate::FlashNext | VisionTemplate::None => ("flashnext", formats::QWEN_MAX_PIXELS),
        };
        // The image tokens of one request must fit the context (review F2: no aggregate pixel cap otherwise).
        let mut call = Call::new(vec![])
            .kw("max_image_tokens", A::int(ctx))
            .kw("max_pixels", A::int(max_pixels.filter(|p| *p != 0).unwrap_or(family_pixels)))
            .kw(
                "max_images",
                A::int(args.int("vision_max_images").filter(|v| *v != 0).unwrap_or(formats::VISION_MAX_IMAGES)),
            )
            .kw(
                "max_image_bytes",
                A::int(match args.int("vision_max_image_mib").filter(|v| *v != 0) {
                    Some(mib) => mib << 20,
                    None => formats::VISION_MAX_IMAGE_BYTES,
                }),
            );
        if family.model == FamilyId::DeepseekV41 {
            call = call.kw("checkpoint", A::str(&checkpoint));
        }
        vision = Some(m.s.vision_settings(call, template).map_err(Flow::Raise)?);
    }
    let body_high = if vision_on { formats::VISION_BODY_MIB_MAX } else { 64 };
    let max_body = args.int("max_body_mib");
    if max_body.is_some_and(|b| !(1..=body_high).contains(&b)) {
        let tail = if vision_on { "" } else { " without --vision" };
        return Err(m.error(&format!("--max-body-mib must be in [1,{body_high}]{tail}")));
    }
    // Default body limit: 256 MiB when vision is active, or at least 16 MiB for text-only agentic payloads.
    let body_floor = if vision_on { formats::VISION_BODY_MIB } else { formats::TEXT_BODY_MIB_FLOOR };
    let max_body_mib = max_body.unwrap_or_else(|| body_high.min(body_floor.max(formats::context_body_mib(ctx))));
    let mut engine_options: Vec<String> = if vision_on { vec!["--vision".into(), "1".into()] } else { vec![] };
    if let Some(path) = args.str("pd_config") {
        if serial {
            return Err(m.error("remote prefill requires batch mode"));
        }
        engine_options.extend(["--pd-config".into(), path]);
    }
    // Both serve paths use crucible_serve_cfg_t.args. Omit defaults for older plugins.
    if let Some(seconds) = kv_idle_seconds {
        engine_options.extend(["--kv-idle-shrink-seconds".into(), seconds.to_string()]);
    }
    if let Some(seconds) = kv_cold_seconds {
        engine_options.extend(["--kv-cold-max-idle-seconds".into(), seconds.to_string()]);
    }
    if kv_min_segments != 0 {
        engine_options.extend(["--kv-min-segments".into(), kv_min_segments.to_string()]);
    }
    if prefill_checkpoint_interval > 0 {
        engine_options.extend(["--prefill-checkpoint-interval".into(), prefill_checkpoint_interval.to_string()]);
    }
    if let Some(h) = host_reserve {
        engine_options.extend(["--host-reserve-mib".into(), h.to_string()]);
    }
    if let Some(a) = admission.filter(|_| caps.accepts_admission_reserve_mib) {
        engine_options.extend(["--admission-reserve-mib".into(), a.to_string()]);
    }
    if let Some(b) = args.str("draft_blocks") {
        engine_options.extend(["--draft-blocks".into(), b]);
    }
    if let Some(d) = args.str("dflash") {
        engine_options.extend(["--dflash".into(), d]);
        if args.flag("dflash_tree") {
            engine_options.push("--dflash-tree".into());
        }
    }
    if let Some(l) = args.str("lora") {
        engine_options.extend(["--lora".into(), l]);
    }
    if let Some(p) = args.str("draft_overlay") {
        engine_options.extend(["--draft-overlay".into(), p]);
    }
    if let Some(h) = args.str("draft_overlay_sha256") {
        engine_options.extend(["--draft-overlay-sha256".into(), h]);
    }
    if let Some(mib) = args.int("dsv41_expert_cache") {
        engine_options.extend(["--dsv41-expert-cache".into(), mib.to_string()]);
    }
    if let Some(dir) = args.str("dsv41_expert_store") {
        engine_options.extend(["--dsv41-expert-store".into(), dir]);
    }
    if args.flag("dsv41_expert_trace") {
        engine_options.push("--dsv41-expert-trace".into());
    }
    if let Some(fp) = &expert_fingerprint {
        engine_options.extend(["--dsv41-expert-fingerprint".into(), fp.clone()]);
    }
    if serial && caps.serial_sends_mtp_prefix {
        engine_options.extend(["--mtp-prefix".into(), mtp_window.to_string()]);
    }
    engine_options.extend(family.hy4_engine_options.iter().cloned());
    let flags = match args.get("allowed_host") {
        Arg::List(l) => l.clone(),
        _ => vec![],
    };
    let mut allowed_hosts =
        match crate::hosts::resolve_allowed_hosts(&flags, m.s.env(crate::hosts::ALLOWED_HOSTS_ENV).as_deref()) {
            Ok(a) => a,
            Err(e) => return Err(m.error(&e)),
        };
    let request_id_header = match resolve_client_request_id_header(
        args.str("client_request_id_header").as_deref(),
        m.s.env("CRUCIBLE_CLIENT_REQUEST_ID_HEADER").as_deref(),
    ) {
        Ok(h) => h,
        Err(e) => return Err(m.error(&e)),
    };
    let lenient_fields =
        match crate::lenient::resolve(args.str("lenient_fields").as_deref(), m.s.env(crate::lenient::ENV).as_deref()) {
            Ok(l) => l,
            Err(e) => return Err(m.error(&e)),
        };
    let port = args.int("port").unwrap_or(8790);
    if !(1024..=65535).contains(&port) {
        return Err(m.error("--port must be in [1024,65535]"));
    }
    let model_name = args.str("model_name").unwrap_or_default();
    if model_name.chars().count() > 200 {
        return Err(m.error("--model-name must contain at most 200 characters"));
    }
    let explicit_id = args.str("model_id");
    let (model_id, mut model_aliases) = resolve_model_id(explicit_id.as_deref(), &model_name);
    // The checkpoint selects the alias, not --model-name, so a request for another family stays a 404.
    if let Some(alias) = family.model.catalog_alias().filter(|a| explicit_id.is_none() && *a != model_id) {
        model_aliases.push(alias.into());
    }
    if model_id.is_empty() || model_id.chars().count() > 200 {
        return Err(m.error("--model-id must contain 1 to 200 characters"));
    }
    let mut api_key_file = args.str("api_key_file");
    if let Some(p) = api_key_file.clone() {
        let p = m.expanduser(&p).map_err(Flow::Raise)?;
        if !p.starts_with('/') {
            return Err(m.error("--api-key-file must be an absolute path"));
        }
        api_key_file = Some(p);
    }
    let host = args.host();
    let markers = m.s.container_markers();
    let switch = m.s.env(api_key::CONTAINER_SWITCH);
    let open_in_container = api_key::container_open_bind(host, switch.as_deref(), &markers);
    if let Some(refusal) = api_key::bind_error(host, api_key_file.is_some(), open_in_container) {
        return Err(m.error(&refusal));
    }
    if api_key_file.is_none() && allowed_hosts.is_none() && !open_in_container {
        // An unkeyed server must not accept a DNS-rebinding Host, including on hand starts (owner answer 991).
        let mut names: Vec<String> = vec!["localhost".into(), "127.0.0.1".into(), "[::1]".into()];
        if !host.is_unspecified() {
            names.push(match host {
                Ip::V6(_) => format!("[{host}]"),
                Ip::V4(_) => host.to_string(),
            });
        }
        let mut unique: Vec<String> = vec![];
        for n in names {
            if !unique.contains(&n) {
                unique.push(n);
            }
        }
        allowed_hosts = crate::hosts::resolve_allowed_hosts(&unique, None).unwrap_or(None);
    }
    let mut api_gate = None;
    if let Some(path) = &api_key_file {
        match api_key::load_digest(Path::new(path), m.s.uid()) {
            Ok(digest) => api_gate = Some(m.s.key_gate(digest).map_err(Flow::Raise)?),
            Err(e) => {
                m.say(&format!("server error: {e}"));
                return Ok(Flow::Return(EXIT_BAD_KEY_FILE));
            }
        }
    }
    m.s.set_log_engine_text(args.flag("log_engine_errors")).map_err(Flow::Raise)?;
    // --ctx above 262,144 alone turns YaRN on. The engine reads the word.
    if let Some(word) = rope::implied_word(ctx, m.s.env(ROPE_ENV).as_deref(), native) {
        m.s.env_set(ROPE_ENV, word);
        m.say(&format!(
            "rope: --ctx {ctx} starts the engine with {ROPE_ENV}={word} (plain at or below {native} positions, YaRN above)"
        ));
    }
    if let Some(kv_dtype) = args.str("kv_cache_dtype") {
        m.s.env_set("CRUCIBLE_QSA_KV_QUANT", &kv_dtype);
    }
    if let Some(moe_top_k) = args.int("moe_top_k") {
        m.s.env_set("CRUCIBLE_MOE_TOP_K", &moe_top_k.to_string());
    }
    if args.flag("moe_alpha_norm") {
        m.s.env_set("CRUCIBLE_MOE_ALPHA_NORM", "1");
    }
    if let Some(trunk) = args.str("trunk") {
        m.s.env_set("CRUCIBLE_NEMO_TRUNK", &trunk);
    }
    if let Some(ablate) = args.str("ablate") {
        m.s.env_set("CRUCIBLE_ABLATE", &ablate);
        match args.str("ablate_mode").as_deref() {
            Some("all") => {
                m.s.env_pop("CRUCIBLE_ABLATE_MODE");
            }
            Some("request") | None => {
                m.s.env_set("CRUCIBLE_ABLATE_MODE", "request");
            }
            _ => unreachable!("argparse enforces choices"),
        }
    } else if let Some(mode) = args.str("ablate_mode") {
        match mode.as_str() {
            "all" => {
                m.s.env_pop("CRUCIBLE_ABLATE_MODE");
            }
            "request" => {
                m.s.env_set("CRUCIBLE_ABLATE_MODE", "request");
            }
            _ => unreachable!("argparse enforces choices"),
        }
    }
    // REPORT C #8: the first SIGTERM or SIGINT starts the stop; later ones are ignored.
    let old_handlers = m.s.install_stop().map_err(Flow::Raise)?;
    let mut capture = None;
    if let Some(dir) = &draft_capture {
        let call = Call::new(vec![A::Path(dir.clone())])
            .kw("mode", A::str(&capture_mode))
            .kw("max_bytes", A::int(max_gib.filter(|g| *g != 0).unwrap_or(8) << 30))
            .kw("draft_stats", A::bool(draft_stats));
        match m.s.draft_capture(call) {
            Ok(c) => capture = Some(c),
            Err(e) if e.capture_error => {
                m.say(&format!("draft capture: {}", e.text));
                return Ok(Flow::Return(2));
            }
            Err(e) => return Err(Flow::Raise(e)),
        }
        let mode = m.s.capture_mode(capture.as_ref().expect("made")).map_err(Flow::Raise)?;
        m.say(&format!("draft capture: {mode} mode{}", if draft_stats { ", per-token draft stats on" } else { "" }));
    }
    if per_day == Some(options::UNLIMITED_WRITE_GIB) {
        m.say("Warning: SSD daily write protection is disabled. Writes to --state-dir have no daily limit.");
    }
    // The paged pool can reuse prefixes without host snapshots.
    if !hy4 && !paged_pool {
        if let Some(notice) = conversation_cache_notice(conversation_cache_mib) {
            m.say(&notice);
        }
    }
    if let Some(notice) = ngram_notice_for_family(m.s.env("CRUCIBLE_PLE_HOST").as_deref(), !caps.has_ple_table) {
        m.say(notice);
    }
    notifier.send("STATUS=loading the model");
    if systemd {
        if let Some(w) = notifier.watchdog_seconds.filter(|w| *w != 0.0) {
            if stall as f64 + w > 90.0 {
                m.say(&format!(
                    "WARNING: stall {stall} s + WatchdogSec {} s is more than 90 s: a hung engine is found later than the target.",
                    py_g(w)
                ));
            }
        }
    }
    let plan = Plan {
        serial,
        systemd,
        stall,
        checkpoint,
        engine: args.str("engine").unwrap_or_default(),
        ctx,
        conversation_cache_mib,
        prefill,
        session_replay,
        engine_options,
        lookup: args.int("lookup").unwrap_or(caps.default_lookup),
        streams: args.int("streams").unwrap_or(1),
        short_streams,
        short_ctx,
        packed_op: args.str("packed_op").unwrap_or_default(),
        slot_resume: args.int("slot_resume"),
        slot_checkpoints: args.int("slot_checkpoints"),
        prefill_interleave: args.int("prefill_interleave").unwrap_or(10),
        interleave_min_rows: args.int("interleave_min_rows").unwrap_or(INTERLEAVE_MIN_ROWS),
        state_dir,
        disk_gib,
        probation,
        per_day,
        max_temp,
        paged_kv_pool: has_cache_at_zero,
        prefill_checkpoint_interval,
        delay,
        cache_idle,
        mtp_window,
        fit: args.str("fit").unwrap_or_else(|| "auto".into()),
        draft_stats,
        log_prefix_cache: crate::sched::backend::log_prefix_cache_enabled(
            args.flag("log_prefix_cache"),
            m.s.env(crate::sched::backend::LOG_PREFIX_CACHE_ENV).as_deref(),
        ),
        content_special_tokens: args.str("content_special_tokens").unwrap_or_default(),
        model_id,
        model_name,
        model_aliases,
        clamp_max_tokens: args.flag("clamp_max_tokens"),
        default_thinking,
        max_body_mib,
        room: room_count,
        max_thinking,
        min_thinking,
        stream_tool_calls: args.str("stream_tool_calls").as_deref() == Some("on"),
        end_of_turn_guard: args.str("end_of_turn_guard").as_deref() == Some("on"),
        thinking_loop_guard,
        tool_call_retry: args.flag("tool_call_retry"),
        max_requests_per_client: args.int("max_requests_per_client").unwrap_or(0),
        allowed_hosts,
        request_id_header,
        rope_reserve,
        rope_word,
        lenient_fields,
        extend_tool_tails,
        host,
        port,
        api_key_file,
        open_in_container,
        no_update_check: super::update_check::startup_disabled(
            args.flag("update_check"), args.flag("no_update_check"), m.s.env("CRUCIBLE_UPDATE_CHECK").as_deref(),
        ),
    };
    let mut held = Held { backend: None, server: None, watchdog: None, exit_code: 0 };
    let result = serve(m, &plan, &defaults, vision, capture.clone(), api_gate, &notifier, &mut held);
    let mut flow: Option<Flow> = match result {
        Ok(()) => None,
        Err(e) if e.class == Class::KeyboardInterrupt => {
            notifier.send("STOPPING=1\nSTATUS=stopping: saving conversation states (85 s at most)");
            None
        }
        Err(e) if e.class == Class::AdmissionRefused => {
            m.say(&format!("server error: {}", e.text));
            Some(Flow::Return(4))
        }
        Err(e) if e.class == Class::Exception => {
            m.say(&format!("server error: {}", e.text));
            Some(Flow::Return(1))
        }
        Err(e) => Some(Flow::Raise(e)),
    };
    // finally:
    if let Some(w) = &held.watchdog {
        w.stop();
    }
    if let Some(server) = &held.server {
        if let Err(e) = m.s.server_close(server) {
            return Ok(Flow::Raise(e));
        }
    }
    // The capture writes its last sums before the engine stops, and the engine stops even if that fails.
    let capture_closed = match &capture {
        Some(c) => m.s.close(c),
        None => Ok(()),
    };
    if let Some(backend) = &held.backend {
        if let Err(e) = m.s.close(backend) {
            return Ok(Flow::Raise(e));
        }
        notifier.close();
    }
    if let Err(e) = capture_closed {
        return Ok(Flow::Raise(e));
    }
    // The engine has exited: a caller in the same process (a test) gets its own handlers back.
    if let Err(e) = m.s.restore_stop(&old_handlers) {
        return Ok(Flow::Raise(e));
    }
    if flow.is_none() {
        flow = Some(Flow::Return(held.exit_code));
    }
    Ok(flow.unwrap_or(Flow::Return(0)))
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
}

impl Plan {
    /// Safe scalar and boolean runtime flags for `GET /v1/identity`.
    /// Never emits filesystem paths, API key files, credentials, or raw `allowed_hosts`.
    fn identity_flags(
        &self,
        vision_enabled: bool,
        capture_enabled: bool,
        api_key_required: bool,
        env: impl Fn(&str) -> Option<String>,
    ) -> Value {
        let opt_i64 = |v: Option<i64>| v.map(Value::Int).unwrap_or(Value::Null);
        let opt_str = |v: Option<&str>| v.map(Value::str).unwrap_or(Value::Null);
        let has_opt = |flag: &str| {
            let prefix = format!("{flag}=");
            self.engine_options.iter().any(|arg| arg == flag || arg.starts_with(&prefix))
        };
        let env_bool = |name: &str| env(name).is_some_and(|v| v.trim() == "1");
        let env_present = |name: &str| env(name).is_some_and(|v| !v.trim().is_empty());
        let env_i64 = |name: &str| env(name).and_then(|v| v.trim().parse::<i64>().ok()).map(Value::Int).unwrap_or(Value::Null);
        let kv_dtype = env("CRUCIBLE_KV_CACHE_DTYPE")
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v.len() <= 32 && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')))
            .map(Value::Str)
            .unwrap_or(Value::Null);
        Value::Dict(crate::dict! {
            "serial" => self.serial,
            "ctx" => self.ctx,
            "streams" => self.streams,
            "short_streams" => self.short_streams,
            "short_ctx" => self.short_ctx,
            "conversation_cache_mib" => self.conversation_cache_mib,
            "session_replay" => self.session_replay != 0,
            "paged_kv_pool" => self.paged_kv_pool,
            "prefill_checkpoint_interval" => self.prefill_checkpoint_interval,
            "lookup" => self.lookup,
            "mtp_window" => self.mtp_window,
            "packed_op" => self.packed_op.as_str(),
            "prefill_interleave" => self.prefill_interleave,
            "interleave_min_rows" => self.interleave_min_rows,
            "slot_resume" => opt_i64(self.slot_resume),
            "slot_checkpoints" => opt_i64(self.slot_checkpoints),
            "fit" => self.fit.as_str(),
            "default_thinking" => self.default_thinking,
            "thinking_answer_room" => opt_i64(self.room),
            "max_thinking_tokens" => opt_i64(self.max_thinking),
            "min_thinking_tokens" => self.min_thinking,
            "clamp_max_tokens" => self.clamp_max_tokens,
            "stream_tool_calls" => self.stream_tool_calls,
            "end_of_turn_guard" => self.end_of_turn_guard,
            "thinking_loop_guard" => self.thinking_loop_guard,
            "tool_call_retry" => self.tool_call_retry,
            "extend_tool_tails" => self.extend_tool_tails,
            "lenient_fields" => self.lenient_fields,
            "rope_word" => opt_str(self.rope_word.as_deref()),
            "rope_reserve" => opt_i64(self.rope_reserve),
            "content_special_tokens" => self.content_special_tokens.as_str(),
            "max_body_mib" => self.max_body_mib,
            "max_requests_per_client" => self.max_requests_per_client,
            "state_dir_enabled" => self.state_dir.is_some(),
            "allowed_hosts_enabled" => self.allowed_hosts.is_some(),
            "vision_enabled" => vision_enabled,
            "capture_enabled" => capture_enabled,
            "api_key_required" => api_key_required,
            "dflash_enabled" => has_opt("--dflash"),
            "dflash_tree" => has_opt("--dflash-tree"),
            "lora_enabled" => has_opt("--lora"),
            "crucible_exact" => env_bool("CRUCIBLE_EXACT"),
            "crucible_moe_top_k" => env_i64("CRUCIBLE_MOE_TOP_K"),
            "crucible_moe_alpha_norm" => env_bool("CRUCIBLE_MOE_ALPHA_NORM"),
            "crucible_kv_cache_dtype" => kv_dtype,
            "crucible_ple_host" => env_bool("CRUCIBLE_PLE_HOST"),
            "crucible_ablate_enabled" => env_present("CRUCIBLE_ABLATE"),
            "crucible_nemo_trunk_enabled" => env_present("CRUCIBLE_NEMO_TRUNK"),
            "crucible_pd_config_enabled" => env_present("CRUCIBLE_PD_CONFIG"),
        })
    }
}

struct Held<O> {
    backend: Option<O>,
    server: Option<O>,
    watchdog: Option<Arc<Watchdog>>,
    exit_code: i32,
}

fn obj<O>(o: &Option<O>) -> A<O>
where
    O: Clone,
{
    match o {
        Some(v) => A::Obj(v.clone()),
        None => A::none(),
    }
}

/// The try block of main(): load the model, start the engine, bind the port and serve.
#[allow(clippy::too_many_arguments)] // one argument per local of the Python try block
fn serve<S: Startup>(
    m: &mut Main<S>,
    p: &Plan,
    defaults: &PyDefaults,
    vision: Option<S::Obj>,
    capture: Option<S::Obj>,
    api_gate: Option<S::Obj>,
    notifier: &Arc<Notifier>,
    held: &mut Held<S::Obj>,
) -> R<()> {
    let load_start = std::time::Instant::now();
    let s = &mut *m.s;
    let tokenizer = s.tokenizer(
        Call::new(vec![A::Path(p.checkpoint.clone())])
            .kw("content_special_tokens", A::str(&p.content_special_tokens))
            .kw("conversation_cache_mib", A::int(p.conversation_cache_mib)),
    )?;
    let backend = if p.serial {
        let mut options: Vec<String> =
            if p.session_replay != 0 { vec!["--session-replay".into(), "1".into()] } else { vec![] };
        options.extend(p.engine_options.iter().cloned());
        let b = s.serial_backend(
            Call::new(vec![
                A::Path(p.engine.clone()),
                A::Path(p.checkpoint.clone()),
                A::int(p.ctx),
                A::int(p.conversation_cache_mib),
                A::opt_int(p.prefill),
            ])
            .kw("engine_options", A::strs(&options))
            .kw("lookup", A::int(p.lookup))
            .kw("log_prefix_cache", A::bool(p.log_prefix_cache)),
        )?;
        held.backend = Some(b.clone());
        b
    } else {
        let call = Call::new(vec![A::Path(p.engine.clone()), A::Path(p.checkpoint.clone()), A::int(p.ctx)])
            .kw("streams", A::int(p.streams))
            .kw("prefill", A::opt_int(p.prefill))
            .kw("conversation_cache_mib", A::int(p.conversation_cache_mib))
            .kw("short_streams", A::int(p.short_streams))
            .kw("short_ctx", A::int(p.short_ctx))
            .kw("packed_op", A::str(&p.packed_op))
            .kw("session_replay", A::bool(p.session_replay != 0))
            .kw("slot_resume", A::opt_int(p.slot_resume))
            .kw("slot_checkpoints", A::opt_int(p.slot_checkpoints))
            .kw("prefill_interleave", A::int(p.prefill_interleave))
            .kw("interleave_min_rows", A::int(p.interleave_min_rows))
            .kw("state_dir", p.state_dir.as_deref().map(A::str).unwrap_or_else(A::none))
            .kw("state_disk_gib", A::opt_int(p.disk_gib))
            .kw("cache_probation", A::opt_int(p.probation))
            .kw("state_write_gib_per_day", A::opt_int(p.per_day))
            .kw("state_disk_max_temp_c", A::opt_int(p.max_temp))
            .kw("paged_kv_pool", A::bool(p.paged_kv_pool))
            .kw("state_write_delay_ms", A::opt_int(p.delay))
            .kw("cache_idle_minutes", A::opt_int(p.cache_idle))
            .kw("engine_options", A::strs(&p.engine_options))
            .kw("lookup", A::int(p.lookup))
            .kw("mtp_window", A::int(p.mtp_window))
            .kw("fit", A::str(&p.fit))
            .kw("log_prefix_cache", A::bool(p.log_prefix_cache));
        let b = s.batched_backend(call)?;
        held.backend = Some(b.clone());
        s.set_attr(&b, "draft_detail", Value::Bool(p.draft_stats))?;
        // A ping must fit well inside the stall time (the default 50 s gives the design's 10 s).
        if p.systemd {
            s.set_attr(&b, "ping_idle_seconds", Value::Float(10.0f64.min(p.stall as f64 / 5.0)))?;
        }
        b
    };
    if matches!(defaults.get("output_sampling_preset"), Field::Str(ref preset) if preset != "none")
        && !s.backend_output_sampling_ready(&backend)?
    {
        m.say("server error: --output-sampling-preset requires an engine with output_sampling support");
        held.exit_code = 2;
        return Ok(());
    }
    let defaults_obj = s.server_defaults(defaults)?;
    let hosts = match &p.allowed_hosts {
        None => A::none(),
        Some(list) => A::Tuple(
            list.iter()
                .map(|(h, port)| A::Tuple(vec![A::str(h), port.as_deref().map(A::str).unwrap_or_else(A::none)]))
                .collect(),
        ),
    };
    let mut call = Call::new(vec![A::Obj(backend.clone()), A::Obj(tokenizer), A::str(&p.model_id)])
        .kw("model_name", A::str(&p.model_name))
        .kw("clamp_max_tokens", A::bool(p.clamp_max_tokens))
        .kw("default_thinking", A::bool(p.default_thinking))
        .kw("max_body_mib", A::int(p.max_body_mib))
        .kw("thinking_answer_room", A::opt_int(p.room))
        .kw("max_thinking_tokens", A::opt_int(p.max_thinking))
        .kw("min_thinking_tokens", A::int(p.min_thinking))
        .kw("stream_tool_calls", A::bool(p.stream_tool_calls))
        .kw("end_of_turn_guard", A::bool(p.end_of_turn_guard))
        .kw("thinking_loop_guard", A::bool(p.thinking_loop_guard))
        .kw("tool_call_retry", A::bool(p.tool_call_retry))
        .kw("max_requests_per_client", A::int(p.max_requests_per_client))
        .kw("vision", obj(&vision))
        .kw("default_mtp_prefix", A::int(p.mtp_window))
        .kw("capture", obj(&capture))
        .kw("allowed_hosts", hosts)
        .kw("defaults", A::Obj(defaults_obj))
        .kw("client_request_id_header", A::str(&p.request_id_header))
        .kw("rope_reserve", A::opt_int(p.rope_reserve))
        .kw("rope_word", p.rope_word.as_deref().map(A::str).unwrap_or_else(A::none))
        .kw("api_key", obj(&api_gate))
        .kw("lenient_fields", A::bool(p.lenient_fields))
        .kw("extend_tool_tails", A::bool(p.extend_tool_tails));
    if !p.model_aliases.is_empty() {
        call = call.kw("model_aliases", A::strs(&p.model_aliases));
    }
    let service = s.service(call)?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    let runtime_flags = p.identity_flags(vision.is_some(), capture.is_some(), api_gate.is_some(), |k| s.env(k));
    s.set_identity(&service, &p.checkpoint, load_seconds, runtime_flags)?;
    let handler = s.handler_for(&service)?;
    let server = s.bind_server(p.host, p.port, &handler)?;
    held.server = Some(server.clone());
    s.set_attr(&server, "daemon_threads", Value::Bool(true))?;
    let root = s.root();
    m.say(&startup_line(&root));
    let s = &mut *m.s;
    let fit = s.backend_fit(&backend)?;
    if let Some(f) = &fit {
        let holders = s.memory_holders_now(&backend)?;
        let line = memory_fit::fit_line(f, holders.as_deref());
        m.say(&line);
    }
    let (sessions, context) = m.s.session_facts(&backend)?;
    if let Some(line) = memory_fit::sessions_line(sessions, context, fit.as_ref()) {
        m.say(&line);
    }
    // The switch changes prompt IDs, so the startup line records it with the address.
    m.say(&format!(
        "Crucible is ready at {} (content special tokens: {})",
        listen_url(p.host, p.port),
        p.content_special_tokens
    ));
    let models = m.s.advertised_models(&service)?;
    if !models.is_empty() {
        m.say(&format!("Models: {}", models.join(", ")));
    }
    if p.lenient_fields {
        m.say("Lenient request fields: on (an allow-list of fields is ignored; see docs/OPENAI_CLIENTS.md).");
    }
    if api_gate.is_some() {
        m.say(&format!(
            "API key required for every request but GET /health (key file {}).",
            p.api_key_file.as_deref().unwrap_or("")
        ));
    }
    let host = p.host;
    if p.open_in_container && api_gate.is_none() {
        m.say(&format!(
            "WARNING: no API key, and {host} listens on every address of the container. A published port on all addresses \
             is an open server: publish only to 127.0.0.1 (-p 127.0.0.1:8790:8790), or use --api-key-file."
        ));
    } else if api_gate.is_none() && !api_key::is_loopback(host) {
        let address = match host {
            Ip::V6(_) => format!("[{host}]"),
            Ip::V4(_) => host.to_string(),
        };
        m.say(&format!(
            "WARNING: no API key on {address}:{}. Every device that can reach this server can send prompts and fill its \
             sessions. Make a key with ./crucible api-key, then add --api-key-file PATH.",
            p.port
        ));
    } else if !api_key::is_loopback(host) {
        m.say(&format!(
            "WARNING: listening on {host}, which is not loopback. Every machine that can reach this address can send \
             requests, and the API key is its only protection. Use --allowed-host (strict Host mode), a firewall and TLS \
             (a reverse proxy)."
        ));
    }
    match &p.allowed_hosts {
        Some(list) if !list.is_empty() => {
            let names: Vec<String> = list
                .iter()
                .map(|(h, port)| match port {
                    Some(pt) if !pt.is_empty() => format!("{h}:{pt}"),
                    _ => h.clone(),
                })
                .collect();
            m.say(&format!("Host check: only {}", names.join(", ")));
        }
        _ => m.say("Host check: off (any Host)"),
    }
    let native = defaults.native();
    let mode = if p.default_thinking { "on" } else { "off" };
    let active = native.sampling_info(p.default_thinking, m.s.backend_vocab(&backend)?);
    m.say(&format!("Sampling (thinking {mode}): {}", crate::pyval::dumps_log(&active)));
    let described = defaults.describe_limits();
    if !described.is_empty() {
        m.say(&format!("Request defaults: {described}"));
    }
    let root = m.s.root();
    m.s.update_check(&crate::version::binary_version_from(&root), &build_label(&root), p.no_update_check)?;
    let target = m.s.watch_target(&backend, &server);
    let watchdog = Watchdog::new(notifier.clone(), target, WatchdogOptions::new(p.stall as f64, m.s.log()));
    held.watchdog = Some(watchdog.clone());
    if p.systemd {
        notifier.send("READY=1\nSTATUS=ready");
    }
    watchdog.start();
    m.s.serve_forever(&server)?;
    if watchdog.fatal_exit() {
        held.exit_code = EXIT_ENGINE_STOPPED;
        notifier.send("STOPPING=1");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_ngram_notice.py, test_raw_start_defaults.py
    //! (conversation_cache_notice), test_client_request_id_header.py (the resolver) and test_host_flag.py (listen_url).
    use super::*;
    use crate::rope::ROPE_NATIVE_POSITIONS;

    #[test]
    fn replay_off_and_glm_prefix_reuse_skip_tool_tail_jobs_by_default() {
        assert_eq!(extend_tool_tails(None, 0, true), Ok(false));
        assert_eq!(extend_tool_tails(None, 1, false), Ok(false));
        assert_eq!(extend_tool_tails(Some(1), 1, false), Ok(true));
        assert_eq!(extend_tool_tails(None, 1, true), Ok(true));
        assert_eq!(extend_tool_tails(Some(0), 1, true), Ok(false));
        assert!(extend_tool_tails(Some(1), 0, false).is_err());
    }

    #[test]
    fn ngram_notice_follows_ple_host() {
        let expected = "WARNING: the n-gram table uses GPU memory because CRUCIBLE_PLE_HOST is not 1. This can leave too \
                        little memory for the model and its sessions. Set CRUCIBLE_PLE_HOST=1 before you start the server \
                        to keep the table on the host.";
        assert_eq!(ngram_notice(None), Some(expected));
        assert_eq!(ngram_notice(Some("0")), Some(expected));
        assert_eq!(ngram_notice(Some("1")), None);
    }

    #[test]
    fn the_notice_does_not_call_zero_the_default() {
        let line = conversation_cache_notice(0).unwrap();
        assert!(!line.contains("the default)"));
        assert!(line.contains("--conversation-cache-mib 2048 --host-reserve-mib 11264"));
        assert_eq!(conversation_cache_notice(32), None);
        assert_eq!(CTX_DEFAULT, ROPE_NATIVE_POSITIONS);
    }

    #[test]
    fn the_request_id_header_resolver() {
        assert_eq!(resolve_client_request_id_header(None, None).unwrap(), "X-Client-Request-Id");
        assert_eq!(resolve_client_request_id_header(None, Some("")).unwrap(), "X-Client-Request-Id");
        assert_eq!(resolve_client_request_id_header(Some("X-Trace"), Some("X-Other")).unwrap(), "X-Trace");
        assert_eq!(resolve_client_request_id_header(None, Some("X-Other")).unwrap(), "X-Other");
        let e = resolve_client_request_id_header(Some("a b"), None).unwrap_err();
        assert_eq!(e, "--client-request-id-header: 'a b' is not a header name (1 to 64 letters, digits or hyphens)");
        assert!(resolve_client_request_id_header(Some(""), Some("X-Ok")).is_err());
        let e = resolve_client_request_id_header(None, Some("Authorization")).unwrap_err();
        assert!(e.starts_with("CRUCIBLE_CLIENT_REQUEST_ID_HEADER: 'Authorization' carries a credential"));
    }

    #[test]
    fn listen_url_brackets_ipv6() {
        assert_eq!(listen_url(super::super::ip::ip_address("::1").unwrap(), 8790), "http://[::1]:8790/v1");
        assert_eq!(listen_url(super::super::ip::ip_address("127.0.0.1").unwrap(), 80), "http://127.0.0.1:80/v1");
    }

    /// A scratch folder for the tests of tests/test_version.py (removed on drop).
    struct Scratch(PathBuf);

    impl Scratch {
        fn new(name: &str) -> Scratch {
            let p = std::env::temp_dir().join(format!("crucible-cli-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&p);
            std::fs::create_dir_all(&p).unwrap();
            Scratch(p)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn git(root: &Path, args: &[&str]) -> String {
        let out = std::process::Command::new("git")
            .arg("-C")
            .arg(root)
            .args(args)
            .env_clear()
            .envs([
                ("GIT_AUTHOR_NAME", "t"),
                ("GIT_AUTHOR_EMAIL", "t@t"),
                ("GIT_COMMITTER_NAME", "t"),
                ("GIT_COMMITTER_EMAIL", "t@t"),
                ("PATH", "/usr/bin:/bin"),
                ("GIT_CONFIG_NOSYSTEM", "1"),
            ])
            .env("HOME", root)
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }

    fn checkout(root: &Path) -> PathBuf {
        std::fs::create_dir_all(root).unwrap();
        std::fs::write(root.join("VERSION"), "0.22.2\n").unwrap();
        git(root, &["init", "-q"]);
        git(root, &["add", "VERSION"]);
        git(root, &["commit", "-q", "-m", "x"]);
        root.to_path_buf()
    }

    fn commit(root: &Path) -> String {
        crate::version::git_commit(root).unwrap()
    }

    /// tests/test_version.py test_a_tree_without_git_is_the_release_of_its_version_file
    #[test]
    fn a_tree_without_git_is_the_release_of_its_version_file() {
        let s = Scratch::new("plain");
        std::fs::write(s.0.join("VERSION"), "0.22.2\n").unwrap();
        assert_eq!(build_label(&s.0), "v0.22.2");
    }

    /// tests/test_version.py test_a_checkout_of_the_release_tag_is_the_release (plain and annotated)
    #[test]
    fn a_checkout_of_the_release_tag_is_the_release() {
        for (i, annotated) in [false, true].into_iter().enumerate() {
            let s = Scratch::new(&format!("tag{i}"));
            let root = checkout(&s.0);
            if annotated {
                git(&root, &["tag", "-a", "-m", "v0.22.2", "v0.22.2"]);
            } else {
                git(&root, &["tag", "v0.22.2"]);
            }
            assert_eq!(build_label(&root), "v0.22.2");
        }
    }

    /// tests/test_version.py test_a_checkout_that_is_not_the_release_tag_is_a_development_build
    #[test]
    fn a_checkout_that_is_not_the_release_tag_is_a_development_build() {
        let s = Scratch::new("dev");
        let root = checkout(&s.0);
        assert_eq!(build_label(&root), format!("development build {}, based on v0.22.2", commit(&root)));
        git(&root, &["tag", "v0.22.2"]);
        git(&root, &["commit", "-q", "--allow-empty", "-m", "after the release"]);
        assert_eq!(build_label(&root), format!("development build {}, based on v0.22.2", commit(&root)));
    }

    /// tests/test_version.py test_a_tag_of_another_version_does_not_make_a_release
    #[test]
    fn a_tag_of_another_version_does_not_make_a_release() {
        let s = Scratch::new("other");
        let root = checkout(&s.0);
        git(&root, &["tag", "v0.22.1"]);
        assert!(build_label(&root).starts_with("development build "));
    }

    /// tests/test_version.py test_the_startup_line_of_a_release_and_of_a_development_build
    #[test]
    fn the_startup_line_of_a_release_and_of_a_development_build() {
        let s = Scratch::new("line");
        std::fs::write(s.0.join("VERSION"), "0.22.2\n").unwrap();
        assert_eq!(startup_line(&s.0), "Crucible v0.22.2");
        let root = checkout(&s.0.join("c"));
        git(&root, &["tag", "v0.22.2"]);
        assert_eq!(startup_line(&root), format!("Crucible v0.22.2 ({})", commit(&root)));
        git(&root, &["commit", "-q", "--allow-empty", "-m", "after the release"]);
        assert_eq!(startup_line(&root), format!("Crucible development build {}, based on v0.22.2", commit(&root)));
    }

    #[test]
    fn g_format() {
        for (x, want) in [
            (30.0, "30"),
            (3.5, "3.5"),
            (0.25, "0.25"),
            (1e-05, "1e-05"),
            (1234567.0, "1.23457e+06"),
            (100000.0, "100000"),
        ] {
            assert_eq!(py_g(x), want);
        }
    }

    #[test]
    fn mtp_policy_reaches_the_http_payload_and_keeps_request_overrides() {
        use crate::api::{validate_request, ValidateOptions};
        use crate::sched::backend::{build_job, EngineConfig, Shared, SubmitOptions};
        use crate::sched::{clock::SystemClock, lines::CaptureSink};
        use crucible_chat::Value;

        let dir = Scratch::new("mtp-window");
        let shared = Shared::new(
            EngineConfig { context: 262144, ..Default::default() },
            Arc::new(SystemClock),
            Arc::new(CaptureSink::default()),
        );
        for (model, flag, expected) in [
            ("qwen4_moe", None, 0),
            ("qwen4_moe", Some(4096), 4096),
            ("qwen4_moe", Some(0), 0),
            ("qwen4_exp", None, 4096),
            ("qwen4_exp", Some(0), 0),
        ] {
            let config = format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#);
            std::fs::write(dir.0.join("config.json"), config).unwrap();
            let mut argv = vec!["crucible-server".into(), dir.0.to_string_lossy().into_owned()];
            if let Some(n) = flag {
                argv.extend(["--mtp-window".into(), n.to_string()]);
            }
            let mut startup = super::super::native::NativeStartup::new(argv.clone());
            let parser = super::super::options::parser("crucible-server", "test", 80);
            let mut args = Args(parser.parse_args(&argv[1..]).unwrap());
            hy4_start(&mut Main { s: &mut startup, parser }, &mut args).unwrap();
            let mut options = ValidateOptions::new("crucible");
            options.default_mtp_prefix = args.int("mtp_window").unwrap();
            for prefix in [None, Some(0), Some(512), Some(4096)] {
                let mut body = crate::dict! {"prompt" => "x", "max_tokens" => 8};
                if let Some(n) = prefix {
                    body.insert("mtp_prefix".into(), Value::Int(n));
                }
                let request = validate_request(&Value::Dict(body), "completion", &options).unwrap();
                let job = build_job(&shared, &[1], &request, &SubmitOptions::new()).unwrap();
                assert!(matches!(job.payload["mtp_prefix"], Value::Int(n) if n == prefix.unwrap_or(expected)),
                    "{model} {flag:?}: {:?}", job.payload["mtp_prefix"]);
            }
        }
    }

    #[test]
    fn inkling_prefill_matches_the_grid_checked_at_ready() {
        let s = Scratch::new("inkling-grid");
        std::fs::write(s.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
        let cases = [(16, 2048, 1024), (24, 4096, 682), (8, 4096, 4096), (32, 0, 0), (16, 4097, 4097)];
        for (k, prefill, reported) in cases {
            let argv = vec![
                "crucible-server".to_owned(),
                s.0.to_string_lossy().into_owned(),
                format!("--moe-top-k={k}"),
                format!("--prefill={prefill}"),
            ];
            let mut startup = super::super::native::NativeStartup::new(argv.clone());
            let parser = super::super::options::parser("crucible-server", "test", 80);
            let mut args = Args(parser.parse_args(&argv[1..]).unwrap());
            let mut m = Main { s: &mut startup, parser };
            assert_eq!(hy4_start(&mut m, &mut args).unwrap().model, FamilyId::Inkling);
            assert_eq!(args.int("prefill"), Some(reported));
        }
    }

    #[test]
    fn hy4_start_selects_qwen4_27b_and_native_positions() {
        let s = Scratch::new("qwen4-dense-start");
        std::fs::write(
            s.0.join("config.json"),
            r#"{
                "model_type": "qwen4",
                "text_config": {
                    "model_type": "qwen4_text",
                    "hidden_size": 4096,
                    "num_hidden_layers": 4,
                    "intermediate_size": 12288,
                    "indexer_n_heads": 16,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 256,
                    "max_position_embeddings": 524288
                }
            }"#,
        )
        .unwrap();
        let argv = vec!["crucible-server".into(), s.0.to_string_lossy().into_owned()];
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "0.42.13", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
        let mut m = Main { s: &mut startup, parser };
        let family = hy4_start(&mut m, &mut args).expect("hy4_start");
        assert_eq!(family.model, FamilyId::Qwen4Dense);
        assert_eq!(family.native_positions, 524288);
        assert_eq!(args.int("mtp_window"), Some(0));
        assert_eq!(args.str("model_name").as_deref(), Some(formats::QWEN4_DENSE_MODEL_NAME));
        assert!(args.str("engine").unwrap().ends_with(formats::QWEN4_ENGINE_NAME));
    }

    #[test]
    fn hy4_start_accepts_omitted_mtp_window_default() {
        let s = Scratch::new("hy4-mtp-default");
        std::fs::write(s.0.join("config.json"), r#"{"model_type": "hy_v4_flash"}"#).unwrap();
        std::fs::write(s.0.join("generation_config.json"), r#"{"temperature": 0.6, "top_p": 0.9, "top_k": 40}"#)
            .unwrap();
        let argv = vec!["crucible-server".into(), s.0.to_string_lossy().into_owned()];
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "0.44.0", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
        let mut m = Main { s: &mut startup, parser };
        let family = hy4_start(&mut m, &mut args).expect("hy4_start must accept omitted --mtp-window");
        assert_eq!(family.model, FamilyId::Hy4);
    }

    #[test]
    fn inkling_accepts_dflash_for_batch_plugin_only() {
        let s = Scratch::new("inkling-dflash");
        std::fs::write(s.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006,"text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,"hidden_size":2304,"num_hidden_layers":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#).unwrap();
        let ckpt = s.0.to_string_lossy().into_owned();
        for serial in [false, true] {
            let mut argv = vec!["crucible-server".into(), ckpt.clone(), "--dflash".into(), ckpt.clone()];
            if serial {
                argv.push("--serial".into());
            }
            let mut startup = super::super::native::NativeStartup::new(argv.clone());
            let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
            let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
            let mut m = Main { s: &mut startup, parser };
            let result = hy4_start(&mut m, &mut args);
            if serial {
                assert!(result.is_err());
            } else {
                assert_eq!(result.expect("DFlash 2 plugin").model, FamilyId::Inkling);
                assert_eq!(args.str("dflash").as_deref(), Some(ckpt.as_str()));
            }
        }
    }

    #[test]
    fn hy4_start_rejects_kv_cache_dtype_q8_on_unsupported_families() {
        let cases: &[(&str, &str, Option<&str>)] = &[
            (
                "glm5next-q8-reject",
                r#"{"model_type":"glm5_next","hidden_size":2048,"num_hidden_layers":4,"max_position_embeddings":202752}"#,
                None,
            ),
            (
                "inkling2-q8-reject",
                r#"{"model_type":"inkling2_loop","eos_token_id":200006,"text_config":{"model_type":"inkling2_loop_text","model_max_length":1048576,"hidden_size":2304,"num_hidden_layers":24,"num_key_value_heads":8,"head_dim":128,"sliding_window_size":1024,"sconv_kernel_size":4,"local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],"loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}}}"#,
                None,
            ),
            (
                "qwen4-dense-q8-reject",
                r#"{"model_type":"qwen4","text_config":{"model_type":"qwen4_text","hidden_size":4096,"num_hidden_layers":4,"intermediate_size":12288,"indexer_n_heads":16,"indexer_kv_heads":1,"indexer_head_dim":256,"max_position_embeddings":524288}}"#,
                None,
            ),
            (
                "hy4-q8-reject",
                r#"{"model_type":"hy_v4_flash"}"#,
                Some(r#"{"temperature":0.6,"top_p":0.9,"top_k":40}"#),
            ),
        ];
        for &(name, cfg, gen_cfg) in cases {
            let s = Scratch::new(name);
            std::fs::write(s.0.join("config.json"), cfg).unwrap();
            if let Some(g) = gen_cfg {
                std::fs::write(s.0.join("generation_config.json"), g).unwrap();
            }
            for dt in ["q8", "q8-q4_1"] {
                let argv = vec![
                    "crucible-server".into(),
                    s.0.to_string_lossy().into_owned(),
                    "--kv-cache-dtype".into(),
                    dt.into(),
                ];
                let mut startup = super::super::native::NativeStartup::new(argv.clone());
                let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
                let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
                let mut m = Main { s: &mut startup, parser };
                assert!(
                    hy4_start(&mut m, &mut args).is_err(),
                    "{name}: expected --kv-cache-dtype {dt} to be rejected"
                );
            }
            // Same config with fp16 must succeed.
            let argv_fp16 = vec![
                "crucible-server".into(),
                s.0.to_string_lossy().into_owned(),
                "--kv-cache-dtype".into(),
                "fp16".into(),
            ];
            let mut startup2 = super::super::native::NativeStartup::new(argv_fp16.clone());
            let parser2 = super::super::options::parser("crucible-server", "0.44.13", 80);
            let mut args2 = Args(parser2.parse_args(&argv_fp16[1..]).expect("parse"));
            let mut m2 = Main { s: &mut startup2, parser: parser2 };
            assert!(
                hy4_start(&mut m2, &mut args2).is_ok(),
                "{name}: expected --kv-cache-dtype fp16 to succeed"
            );
        }
        // Supported families (Qwen4 MoE and Flash-Next) accept --kv-cache-dtype q8.
        let s_q4 = Scratch::new("qwen4-moe-q8-ok");
        std::fs::write(s_q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let argv = vec![
            "crucible-server".into(),
            s_q4.0.to_string_lossy().into_owned(),
            "--kv-cache-dtype".into(),
            "q8".into(),
        ];
        let mut startup = super::super::native::NativeStartup::new(argv.clone());
        let parser = super::super::options::parser("crucible-server", "0.44.13", 80);
        let mut args = Args(parser.parse_args(&argv[1..]).expect("parse"));
        let mut m = Main { s: &mut startup, parser };
        let fam = hy4_start(&mut m, &mut args).expect("qwen4 moe must accept --kv-cache-dtype q8");
        assert_eq!(fam.model, FamilyId::Qwen4Moe);
        let argv_q4 = vec![
            "crucible-server".into(),
            s_q4.0.to_string_lossy().into_owned(),
            "--kv-cache-dtype".into(),
            "q8-q4_1".into(),
        ];
        let mut startup_q4 = super::super::native::NativeStartup::new(argv_q4.clone());
        let parser_q4 = super::super::options::parser("crucible-server", "0.44.13", 80);
        let mut args_q4 = Args(parser_q4.parse_args(&argv_q4[1..]).expect("parse"));
        let mut m_q4 = Main { s: &mut startup_q4, parser: parser_q4 };
        let fam_q4 = hy4_start(&mut m_q4, &mut args_q4).expect("qwen4 moe must accept --kv-cache-dtype q8-q4_1");
        assert_eq!(fam_q4.model, FamilyId::Qwen4Moe);
    }

    #[test]
    fn prompt_cache_ram_margin_gib_rejects_serial_and_out_of_range() {
        let s = Scratch::new("prompt-cache-margin-cli");
        std::fs::write(s.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let ckpt = s.0.to_string_lossy().into_owned();
        for bad_args in [
            vec!["crucible-server".into(), ckpt.clone(), "--serial".into(), "--prompt-cache-ram-margin-gib".into(), "14".into()],
            vec!["crucible-server".into(), ckpt.clone(), "--prompt-cache-ram-margin-gib".into(), "-1".into()],
            vec!["crucible-server".into(), ckpt.clone(), "--prompt-cache-ram-margin-gib".into(), "129".into()],
        ] {
            let mut startup = super::super::native::NativeStartup::new(bad_args);
            let flow = main(&mut startup);
            assert!(matches!(flow, Flow::Exit(2)), "expected exit 2, got {flow:?}");
        }
    }

    struct SpyWatch;
    impl super::super::sd_notify::WatchTarget for SpyWatch {
        fn fatal(&self) -> Result<super::super::sd_notify::Fatal, super::super::sd_notify::Fault> {
            Ok(super::super::sd_notify::Fatal { truthy: false, text: String::new(), is_str: false })
        }
        fn ping_op(&self) -> Result<bool, super::super::sd_notify::Fault> { Ok(false) }
        fn awaiting(&self) -> Result<bool, super::super::sd_notify::Fault> { Ok(false) }
        fn process_state(&self) -> Result<Option<String>, super::super::sd_notify::Fault> { Ok(None) }
        fn last_event_at(&self) -> Result<f64, super::super::sd_notify::Fault> { Ok(0.0) }
        fn session_counts(&self) -> Result<(String, String), super::super::sd_notify::Fault> {
            Ok(("0".into(), "1".into()))
        }
        fn exit_code(&self, _seconds: f64) -> Option<i64> { None }
        fn server_port(&self) -> Option<String> { Some("8790".into()) }
        fn http_alive_at(&self) -> Result<Option<f64>, super::super::sd_notify::Fault> { Ok(None) }
        fn shutdown(&self) -> Result<(), super::super::sd_notify::Fault> { Ok(()) }
    }

    struct SpyStartup {
        argv: Vec<String>,
        stderr: String,
        engine_options: Vec<String>,
        updates_disabled: Option<bool>,
        answer_room: Option<i64>,
        thinking_loop_guard: Option<bool>,
        tool_call_retry: Option<bool>,
        cache_mib: Option<i64>,
        max_temp: Option<i64>,
        write_budget: Option<i64>,
        backend_log_prefix_cache: Option<bool>,
        backend_paged_kv_pool: Option<bool>,
        backend_session_replay: Option<bool>,
        vision_family: Option<String>,
        vision_max_pixels: Option<i64>,
        service_has_vision: Option<bool>,
        service_max_body_mib: Option<i64>,
        host_memory: Option<super::super::uma_fit::HostMemory>,
        home: Option<String>,
        env_extra: std::collections::HashMap<String, String>,
    }

    impl SpyStartup {
        fn new(argv: Vec<String>) -> Self {
            Self {
                argv,
                stderr: String::new(),
                engine_options: Vec::new(),
                updates_disabled: None,
                answer_room: None,
                thinking_loop_guard: None,
                tool_call_retry: None,
                cache_mib: None,
                max_temp: None,
                write_budget: None,
                backend_log_prefix_cache: None,
                backend_paged_kv_pool: None,
                backend_session_replay: None,
                vision_family: None,
                vision_max_pixels: None,
                service_has_vision: None,
                service_max_body_mib: None,
                host_memory: None,
                home: None,
                env_extra: std::collections::HashMap::new(),
            }
        }

        fn with_host_memory(mut self, host: super::super::uma_fit::HostMemory) -> Self {
            self.host_memory = Some(host);
            self
        }

        fn with_home(mut self, home: String) -> Self {
            self.home = Some(home);
            self
        }

        fn with_env(mut self, key: &str, value: &str) -> Self {
            self.env_extra.insert(key.to_string(), value.to_string());
            self
        }
    }

    impl Startup for SpyStartup {
        type Obj = &'static str;
        fn argv(&self) -> Vec<String> { self.argv.clone() }
        fn prog(&self) -> String { "crucible serve".into() }
        fn columns(&self) -> usize { 80 }
        fn pid(&self) -> i64 { 1 }
        fn cwd(&self) -> PathBuf { std::env::temp_dir() }
        fn uid(&self) -> u32 { 1000 }
        fn root(&self) -> PathBuf { std::env::temp_dir() }
        fn env(&self, name: &str) -> Option<String> {
            if let Some(v) = self.env_extra.get(name) {
                return Some(v.clone());
            }
            if name == "HOME" { self.home.clone() } else { None }
        }
        fn env_pop(&mut self, _name: &str) -> Option<String> { None }
        fn env_set(&mut self, _name: &str, _value: &str) {}
        fn write(&mut self, _stream: Stream, text: &str) { self.stderr.push_str(text); }
        fn log(&self) -> super::super::sd_notify::LogFn { Arc::new(|_| {}) }
        fn host_memory(&self) -> Option<super::super::uma_fit::HostMemory> { self.host_memory.clone() }
        fn container_markers(&mut self) -> Vec<String> { vec![] }
        fn tower_fault(&mut self, checkpoint: &str) -> R<Option<String>> {
            Ok(formats::tower_fault(Path::new(checkpoint)).map(str::to_string))
        }
        fn set_log_engine_text(&mut self, _on: bool) -> R<()> { Ok(()) }
        fn install_stop(&mut self) -> R<Self::Obj> { Ok("stop") }
        fn restore_stop(&mut self, _old: &Self::Obj) -> R<()> { Ok(()) }
        fn draft_capture(&mut self, _call: Call<Self::Obj>) -> R<Self::Obj> { Ok("cap") }
        fn capture_mode(&mut self, _capture: &Self::Obj) -> R<String> { Ok("counts".into()) }
        fn tokenizer(&mut self, _call: Call<Self::Obj>) -> R<Self::Obj> { Ok("tok") }
        fn serial_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> { self.batched_backend(call) }
        fn batched_backend(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> {
            let int = |v: Option<&A<Self::Obj>>| match v { Some(A::V(Value::Int(n))) => Some(*n), _ => None };
            self.cache_mib = int(call.get("conversation_cache_mib").or_else(|| call.args.get(3)));
            self.max_temp = int(call.get("state_disk_max_temp_c"));
            self.write_budget = int(call.get("state_write_gib_per_day"));
            if let Some(A::V(Value::Bool(v))) = call.get("log_prefix_cache") {
                self.backend_log_prefix_cache = Some(*v);
            }
            if let Some(A::V(Value::Bool(v))) = call.get("paged_kv_pool") {
                self.backend_paged_kv_pool = Some(*v);
            }
            if let Some(A::V(Value::Bool(v))) = call.get("session_replay") {
                self.backend_session_replay = Some(*v);
            }
            if let Some(A::Tuple(items)) = call.get("engine_options") {
                self.engine_options = items
                    .iter()
                    .filter_map(|a| match a {
                        A::V(Value::Str(s)) => Some(s.clone()),
                        _ => None,
                    })
                    .collect();
            }
            Ok("backend")
        }
        fn set_attr(&mut self, _obj: &Self::Obj, _name: &str, _value: Value) -> R<()> { Ok(()) }
        fn vision_settings(&mut self, call: Call<Self::Obj>, family: &str) -> R<Self::Obj> {
            self.vision_family = Some(family.to_string());
            if let Some(A::V(Value::Int(p))) = call.get("max_pixels") {
                self.vision_max_pixels = Some(*p);
            }
            Ok("vision")
        }
        fn server_defaults(&mut self, _defaults: &PyDefaults) -> R<Self::Obj> { Ok("defaults") }
        fn key_gate(&mut self, _digest: [u8; 32]) -> R<Self::Obj> { Ok("gate") }
        fn service(&mut self, call: Call<Self::Obj>) -> R<Self::Obj> {
            if let Some(A::V(Value::Int(v))) = call.get("thinking_answer_room") {
                self.answer_room = Some(*v);
            }
            if let Some(A::V(Value::Bool(v))) = call.get("thinking_loop_guard") {
                self.thinking_loop_guard = Some(*v);
            }
            if let Some(A::V(Value::Bool(v))) = call.get("tool_call_retry") {
                self.tool_call_retry = Some(*v);
            }
            self.service_has_vision = Some(matches!(call.get("vision"), Some(A::Obj("vision"))));
            if let Some(A::V(Value::Int(b))) = call.get("max_body_mib") {
                self.service_max_body_mib = Some(*b);
            }
            Ok("service")
        }
        fn handler_for(&mut self, _service: &Self::Obj) -> R<Self::Obj> { Ok("handler") }
        fn bind_server(&mut self, _host: Ip, _port: i64, _handler: &Self::Obj) -> R<Self::Obj> { Ok("server") }
        fn backend_fit(&mut self, _backend: &Self::Obj) -> R<Option<memory_fit::MemoryFit>> { Ok(None) }
        fn memory_holders_now(&mut self, _backend: &Self::Obj) -> R<Option<Vec<memory_fit::Holder>>> { Ok(None) }
        fn session_facts(&mut self, _backend: &Self::Obj) -> R<(Option<i64>, Option<i64>)> { Ok((None, None)) }
        fn update_check(&mut self, _version: &str, _label: &str, disabled: bool) -> R<()> {
            self.updates_disabled = Some(disabled);
            Ok(())
        }
        fn watch_target(&mut self, _backend: &Self::Obj, _server: &Self::Obj) -> Arc<dyn super::super::sd_notify::WatchTarget> {
            Arc::new(SpyWatch)
        }
        fn serve_forever(&mut self, _server: &Self::Obj) -> R<()> { Ok(()) }
        fn server_close(&mut self, _server: &Self::Obj) -> R<()> { Ok(()) }
        fn close(&mut self, _obj: &Self::Obj) -> R<()> { Ok(()) }
    }

    fn startup_options(extra: &[&str], env: &[(&str, &str)]) -> SpyStartup {
        let dir = Scratch::new(&format!("startup-options-{:?}", std::thread::current().id()));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let mut argv = vec!["crucible".into(), dir.0.to_string_lossy().into_owned()];
        argv.extend(extra.iter().map(|s| s.to_string()));
        let mut spy = SpyStartup::new(argv);
        for &(k, v) in env {
            spy = spy.with_env(k, v);
        }
        assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
        spy
    }

    #[test]
    fn opt_in_update_check() {
        for (flags, env, disabled) in [
            (vec![], vec![], true),
            (vec!["--update-check"], vec![], false),
            (vec![], vec![("CRUCIBLE_UPDATE_CHECK", "1")], false),
            (vec![], vec![("CRUCIBLE_UPDATE_CHECK", "0")], true),
            (vec!["--no-update-check"], vec![("CRUCIBLE_UPDATE_CHECK", "1")], true),
        ] {
            assert_eq!(startup_options(&flags, &env).updates_disabled, Some(disabled));
        }
    }

    #[test]
    fn opt_in_answer_room() {
        assert_eq!(startup_options(&[], &[]).answer_room, None);
        assert_eq!(startup_options(&[], &[("CRUCIBLE_EXACT", "1")]).answer_room, Some(0));
        assert_eq!(startup_options(&["--thinking-answer-room", "0"], &[]).answer_room, Some(0));
        assert_eq!(startup_options(&["--thinking-answer-room", "128"], &[]).answer_room, Some(128));
        assert_eq!(startup_options(&["--thinking-answer-room", "auto"], &[]).answer_room, None);
        assert_eq!(startup_options(&["--thinking-answer-room", "auto"], &[("CRUCIBLE_EXACT", "1")]).answer_room, None);
    }

    #[test]
    fn thinking_loop_guard_defaults_and_exact_bypass() {
        assert_eq!(startup_options(&[], &[]).thinking_loop_guard, Some(true));
        assert_eq!(startup_options(&["--thinking-loop-guard", "off"], &[]).thinking_loop_guard, Some(false));
        assert_eq!(startup_options(&["--thinking-loop-guard", "on"], &[]).thinking_loop_guard, Some(true));
        assert_eq!(startup_options(&[], &[("CRUCIBLE_EXACT", "1")]).thinking_loop_guard, Some(false));
        assert_eq!(
            startup_options(&["--thinking-loop-guard", "on"], &[("CRUCIBLE_EXACT", "1")]).thinking_loop_guard,
            Some(false)
        );
    }

    #[test]
    fn opt_in_tool_call_retry() {
        assert_eq!(startup_options(&[], &[]).tool_call_retry, Some(false));
        assert_eq!(startup_options(&["--tool-call-retry"], &[]).tool_call_retry, Some(true));
    }

    #[test]
    fn opt_in_disk_limits_and_warning() {
        let disk = ["--state-dir", "/cache/states", "--state-disk-max-temp-c", "75", "--cache-idle-minutes", "0"];
        for (value, expected) in [("0", 0), ("300", 300), ("65536", 65536), ("uNLimiTed", -1)] {
            let mut flags = disk.to_vec();
            flags.extend(["--state-disk-write-gib-per-day", value]);
            let spy = startup_options(&flags, &[]);
            assert_eq!(spy.write_budget, Some(expected));
            assert_eq!(spy.max_temp, Some(75));
            assert_eq!(spy.stderr.matches("SSD daily write protection is disabled").count(), usize::from(expected == -1));
        }
        for (flag, value) in [("--state-disk-write-gib-per-day", "-1"), ("--state-disk-write-gib-per-day", "-0"),
            ("--state-disk-write-gib-per-day", "Unlimited!"), ("--state-disk-write-gib-per-day", "65537"),
            ("--state-disk-max-temp-c", "-1"), ("--state-disk-max-temp-c", "-0")] {
            let mut spy = SpyStartup::new(["crucible", "/ckpt", "--state-dir", "/cache/states", flag, value].map(String::from).to_vec());
            assert_eq!(main(&mut spy), Flow::Exit(2), "{}", spy.stderr);
            assert!(spy.stderr.contains(flag), "{}", spy.stderr);
        }
    }

    #[test]
    fn opt_in_qsa_cache_layout() {
        assert_eq!(startup_options(&[], &[]).cache_mib, Some(0));
        assert_eq!(startup_options(&["--serial"], &[]).cache_mib, Some(2048));
        assert_eq!(startup_options(&[], &[("CRUCIBLE_LOOP_ADAPTER", "1")]).cache_mib, Some(2048));
        let short = ["--streams", "2", "--short-streams", "1", "--short-ctx", "32768"];
        assert_eq!(startup_options(&short, &[]).cache_mib, Some(2048));
        assert_eq!(startup_options(&["--conversation-cache-mib", "9700"], &[]).cache_mib, Some(9700));
    }

    #[test]
    fn vision_default_on_no_vision_opt_out_and_body_floor_across_families() {
        // 1. Qwen4 MoE with vision_k6.safetensors: vision auto-enabled, 256 MiB body limit; --no-vision -> 16 MiB floor.
        let q4 = Scratch::new("spy-q4-vis");
        std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(q4.0.join("vision_k6.safetensors"), b"tower").unwrap();
        let q4_s = q4.0.to_string_lossy().into_owned();

        let mut spy_auto = SpyStartup::new(vec!["crucible".into(), q4_s.clone(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_auto), Flow::Return(0));
        assert!(spy_auto.engine_options.windows(2).any(|w| w == ["--vision", "1"]), "{:?}", spy_auto.engine_options);
        assert_eq!(spy_auto.vision_family.as_deref(), Some("qwen"));
        assert_eq!(spy_auto.service_has_vision, Some(true));
        assert_eq!(spy_auto.service_max_body_mib, Some(256));

        // Explicit --vision remains a valid flag with identical behavior.
        let mut spy_explicit =
            SpyStartup::new(vec!["crucible".into(), q4_s.clone(), "--vision".into(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_explicit), Flow::Return(0));
        assert_eq!(spy_explicit.service_has_vision, Some(true));
        assert_eq!(spy_explicit.service_max_body_mib, Some(256));

        // Auto-vision accepts --vision-max-pixels without explicit --vision.
        let mut spy_px = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--vision-max-pixels".into(),
            "1000000".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut spy_px), Flow::Return(0));
        assert_eq!(spy_px.vision_max_pixels, Some(1_000_000));

        // --no-vision opts out cleanly and sets the text-only body floor to 16 MiB.
        let mut spy_off = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--no-vision".into(),
            "--ctx".into(),
            "32768".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut spy_off), Flow::Return(0));
        assert!(!spy_off.engine_options.iter().any(|s| s == "--vision"), "{:?}", spy_off.engine_options);
        assert_eq!(spy_off.service_has_vision, Some(false));
        assert_eq!(spy_off.service_max_body_mib, Some(16));

        // --no-vision rejects --vision-max-pixels and --max-body-mib > 64.
        let mut spy_bad_px = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--no-vision".into(),
            "--vision-max-pixels".into(),
            "1000000".into(),
        ]);
        assert_eq!(main(&mut spy_bad_px), Flow::Exit(2));
        let mut spy_bad_body = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--no-vision".into(),
            "--max-body-mib".into(),
            "65".into(),
        ]);
        assert_eq!(main(&mut spy_bad_body), Flow::Exit(2));

        // 2. Inkling 2 Mini and Hy4: silent text-only by default (16 MiB body floor); explicit --vision fails closed.
        let ink = Scratch::new("spy-ink");
        std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#).unwrap();
        let ink_s = ink.0.to_string_lossy().into_owned();
        let mut spy_ink = SpyStartup::new(vec!["crucible".into(), ink_s.clone(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_ink), Flow::Return(0));
        assert_eq!(spy_ink.service_has_vision, Some(false));
        assert_eq!(spy_ink.service_max_body_mib, Some(16));
        assert!(!spy_ink.stderr.contains("vision off"), "{}", spy_ink.stderr);
        let mut spy_ink_vis = SpyStartup::new(vec!["crucible".into(), ink_s, "--vision".into()]);
        assert_eq!(main(&mut spy_ink_vis), Flow::Exit(2));
        assert!(spy_ink_vis.stderr.contains("text-only"), "{}", spy_ink_vis.stderr);

        let hy = Scratch::new("spy-hy4");
        std::fs::write(hy.0.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
        std::fs::write(hy.0.join("generation_config.json"), r#"{"temperature":0.9,"top_p":1,"top_k":-1}"#).unwrap();
        let hy_s = hy.0.to_string_lossy().into_owned();
        let mut spy_hy = SpyStartup::new(vec!["crucible".into(), hy_s.clone(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_hy), Flow::Return(0));
        assert_eq!(spy_hy.service_has_vision, Some(false));
        assert_eq!(spy_hy.service_max_body_mib, Some(16));
        assert!(!spy_hy.stderr.contains("vision off"), "{}", spy_hy.stderr);
        let mut spy_hy_vis = SpyStartup::new(vec!["crucible".into(), hy_s, "--vision".into()]);
        assert_eq!(main(&mut spy_hy_vis), Flow::Exit(2));

        // 3. GLM-5.3-Flash and DeepSeek-V4.1-Flash with vision_config auto-enable vision with 256 MiB body limit.
        let glm = Scratch::new("spy-glm");
        std::fs::write(
            glm.0.join("config.json"),
            r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
        )
        .unwrap();
        let mut spy_glm = SpyStartup::new(vec!["crucible".into(), glm.0.to_string_lossy().into_owned(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_glm), Flow::Return(0));
        assert_eq!(spy_glm.vision_family.as_deref(), Some("glm5next"));
        assert_eq!(spy_glm.service_has_vision, Some(true));
        assert_eq!(spy_glm.service_max_body_mib, Some(256));

        let dsv = Scratch::new("spy-dsv");
        std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        let mut spy_dsv = SpyStartup::new(vec!["crucible".into(), dsv.0.to_string_lossy().into_owned(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_dsv), Flow::Return(0));
        assert_eq!(spy_dsv.vision_family.as_deref(), Some("deepseekv41"));
        assert_eq!(spy_dsv.service_has_vision, Some(true));
        assert_eq!(spy_dsv.service_max_body_mib, Some(256));
    }

    #[test]
    fn dsv41_expert_stream_options_forward_resolved_store_and_trace() {
        let s = Scratch::new("spy-dsv41-expert");
        std::fs::write(
            s.0.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
        )
        .unwrap();
        std::fs::write(s.0.join("model.safetensors.index.json"), r#"{"weight_map":{}}"#).unwrap();
        let cfg = formats::deepseekv41_config(&s.0).unwrap();
        super::super::uma_fit::write_dsv41_test_sidecar(&s.0, &s.0.join("sidecar"), &cfg, 512);
        let ckpt = s.0.to_string_lossy().into_owned();

        // Relative store path: m.fs anchors it at the process cwd and forwards the resolved path.
        let rel = format!("{}/sidecar", s.0.file_name().unwrap().to_string_lossy());
        let expected_rel = std::env::temp_dir().join(&rel).to_string_lossy().into_owned();
        let mut spy = SpyStartup::new(vec![
            "crucible".into(),
            ckpt.clone(),
            "--dsv41-expert-cache".into(),
            "512".into(),
            "--dsv41-expert-store".into(),
            rel,
            "--dsv41-expert-trace".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
        assert!(spy.engine_options.windows(2).any(|w| w == ["--dsv41-expert-cache", "512"]), "{:?}", spy.engine_options);
        assert!(
            spy.engine_options.windows(2).any(|w| w[0] == "--dsv41-expert-store" && w[1] == expected_rel),
            "{:?}",
            spy.engine_options
        );
        assert!(spy.engine_options.iter().any(|x| x == "--dsv41-expert-trace"), "{:?}", spy.engine_options);
        let fp_pos = spy
            .engine_options
            .iter()
            .position(|x| x == "--dsv41-expert-fingerprint")
            .expect("verified source fingerprint forwarded to plugin");
        assert_eq!(spy.engine_options[fp_pos + 1].len(), 64);

        // Tilde expansion uses HOME (m.expanduser) before m.fs and validation.
        let mut spy_home = SpyStartup::new(vec![
            "crucible".into(),
            ckpt,
            "--dsv41-expert-cache".into(),
            "512".into(),
            "--dsv41-expert-store".into(),
            "~/sidecar".into(),
            "--no-update-check".into(),
        ])
        .with_home(s.0.to_string_lossy().into_owned());
        assert_eq!(main(&mut spy_home), Flow::Return(0), "{}", spy_home.stderr);
        let expected_home = s.0.join("sidecar").to_string_lossy().into_owned();
        assert!(
            spy_home.engine_options.windows(2).any(|w| w[0] == "--dsv41-expert-store" && w[1] == expected_home),
            "{:?}",
            spy_home.engine_options
        );
    }

    fn dsv41_stream_fixture(s: &Scratch) -> formats::DeepseekV41Config {
        std::fs::write(
            s.0.join("config.json"),
            r#"{"model_type":"deepseek_v41","hidden_size":128,"num_hidden_layers":1,"n_routed_experts":1,"num_experts_per_tok":1,"moe_intermediate_size":128}"#,
        )
        .unwrap();
        std::fs::write(
            s.0.join("model.safetensors.index.json"),
            r#"{"weight_map":{"model.layers.0.ffn.experts.0.w1.weight":"model.safetensors","model.layers.0.attn_norm.weight":"model.safetensors"}}"#,
        )
        .unwrap();
        let header = r#"{"model.layers.0.ffn.experts.0.w1.weight":{"dtype":"BF16","shape":[128,128]},"model.layers.0.attn_norm.weight":{"dtype":"BF16","shape":[128]}}"#;
        let mut shard = (header.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(header.as_bytes());
        shard.extend([0, 0]);
        std::fs::write(s.0.join("model.safetensors"), shard).unwrap();
        formats::deepseekv41_config(&s.0).unwrap()
    }

    #[test]
    fn dsv41_zero_config_hashes_once_per_startup() {
        use super::super::uma_fit::{self, HostMemory, MemoryClass};
        use super::super::zero_config;
        let s = Scratch::new("spy-dsv41-single-pass");
        let cfg = dsv41_stream_fixture(&s);
        let store = s.0.join("sidecar");
        uma_fit::write_dsv41_test_sidecar(&s.0, &store, &cfg, 512);
        let expected = uma_fit::dsv41_checkpoint_fingerprint(&s.0);
        let host = HostMemory {
            mem_total_kb: Some(512 << 20),
            mem_available_kb: Some(512 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let argv = vec![
            "crucible".into(),
            s.0.display().to_string(),
            "--dsv41-expert-cache".into(),
            "512".into(),
            "--dsv41-expert-store".into(),
            store.display().to_string(),
            "--no-update-check".into(),
        ];
        let prepare = || zero_config::prepare_serve_with(&argv, None, &host, &Default::default(), &Default::default());
        uma_fit::DSV41_HASH_CALLS.set(0);
        let prepared = prepare().unwrap();
        // Auto-fit must not cache a source digest. Writes through a live shared mapping
        // can change the bytes without changing any of the file timestamps.
        assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 0);
        let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
        assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 1);
        assert!(spy.engine_options.windows(2).any(|w| w == ["--dsv41-expert-fingerprint", &expected]));

        // Same-length in-place changes between auto-fit and admission must invalidate the sidecar.
        let stale = prepare().unwrap();
        let path = s.0.join("model.safetensors");
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(path, bytes).unwrap();
        let mut spy = SpyStartup::new(stale.argv).with_host_memory(host.clone());
        assert_eq!(main(&mut spy), Flow::Exit(2));
        assert!(spy.stderr.contains("does not match the checkpoint"), "{}", spy.stderr);
        assert!(spy.engine_options.is_empty());
        assert_eq!(uma_fit::DSV41_HASH_CALLS.get(), 2);
    }

    #[test]
    fn direct_text_startup_enforces_uma_fit_and_default_store_strips_trailing_slash() {
        use super::super::uma_fit::{self, HostMemory, MemoryClass};
        let s = Scratch::new("spy-dsv41-text-uma");
        let cfg = dsv41_stream_fixture(&s);
        // Place the sidecar at the default sibling path; --dsv41-expert-store is omitted.
        let sidecar = std::path::PathBuf::from(format!("{}-expert-sidecar", s.0.to_string_lossy()));
        let _ = std::fs::remove_dir_all(&sidecar);
        uma_fit::write_dsv41_test_sidecar(&s.0, &sidecar, &cfg, 512);
        let ckpt = format!("{}/", s.0.to_string_lossy());

        let host = HostMemory {
            mem_total_kb: Some((110u64 << 30) / 1024),
            mem_available_kb: Some((110u64 << 30) / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        // A 256 GiB streaming cache exceeds 110 GiB available RAM and must be refused even text-only.
        let mut spy = SpyStartup::new(vec![
            "crucible".into(),
            ckpt.clone(),
            "--dsv41-expert-cache".into(),
            "262144".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(host);
        assert_eq!(main(&mut spy), Flow::Exit(2), "{}", spy.stderr);
        assert!(spy.stderr.contains("UMA memory fit refused"), "{}", spy.stderr);
        assert!(!spy.engine_options.iter().any(|o| o == "--dsv41-expert-store"), "{:?}", spy.engine_options);

        // The same trailing-slash checkpoint and 512 MiB cache pass with a generous host.
        let host = HostMemory {
            mem_total_kb: Some((512u64 << 30) / 1024),
            mem_available_kb: Some((512u64 << 30) / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Full128G,
        };
        let mut spy_ok = SpyStartup::new(vec![
            "crucible".into(),
            ckpt,
            "--dsv41-expert-cache".into(),
            "512".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(host);
        assert_eq!(main(&mut spy_ok), Flow::Return(0), "{}", spy_ok.stderr);
        let _ = std::fs::remove_dir_all(&sidecar);
    }

    #[test]
    fn kv_shrink_options_reach_the_engine_and_reject_invalid_values() {
        let q4 = Scratch::new("spy-kv-shrink");
        std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let spy = |extra: &[&str]| {
            let mut argv = vec!["crucible".into(), q4.0.to_string_lossy().into_owned(), "--no-update-check".into()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            SpyStartup::new(argv)
        };
        let idle = "--kv-idle-shrink-seconds";
        let floor = "--kv-min-segments";
        let cold = "--kv-cold-max-idle-seconds";
        let mut defaults = spy(&[]);
        assert_eq!(main(&mut defaults), Flow::Return(0));
        assert!(!defaults.engine_options.iter().any(|s| s == idle || s == floor || s == cold));
        let mut looped = spy(&[idle, "0"]).with_env("CRUCIBLE_LOOP_ADAPTER", "adapter");
        assert_ne!(main(&mut looped), Flow::Return(0));
        assert!(looped.stderr.contains("require a paged KV pool"));
        let mut auto = spy(&[floor, "0"]);
        assert_eq!(main(&mut auto), Flow::Return(0));
        assert_eq!(auto.engine_options, defaults.engine_options);
        for negative_zero in ["-0", "-0.0"] {
            let mut custom = spy(&[idle, negative_zero]);
            assert_eq!(main(&mut custom), Flow::Return(0), "{}", custom.stderr);
            assert!(custom.engine_options.windows(2).any(|w| w == [idle, "0"]), "{:?}", custom.engine_options);
        }
        for seconds in ["0", "3.25"] {
            let mut custom = spy(&[idle, seconds, floor, "4"]);
            assert_eq!(main(&mut custom), Flow::Return(0));
            assert!(custom.engine_options.windows(2).any(|w| w == [idle, seconds]));
            assert!(custom.engine_options.windows(2).any(|w| w == [floor, "4"]));
        }
        let mut aged = spy(&[cold, "600"]);
        assert_eq!(main(&mut aged), Flow::Return(0), "{}", aged.stderr);
        assert!(aged.engine_options.windows(2).any(|w| w == [cold, "600"]), "{:?}", aged.engine_options);
        // 0 is the default and stays out of the command line of older plugins.
        let mut off = spy(&[cold, "0", idle, "0"]);
        assert_eq!(main(&mut off), Flow::Return(0), "{}", off.stderr);
        assert!(!off.engine_options.iter().any(|s| s == cold));
        let mut no_contraction = spy(&[cold, "600", idle, "0"]);
        assert_ne!(main(&mut no_contraction), Flow::Return(0));
        assert!(no_contraction.stderr.contains("needs idle contraction"), "{}", no_contraction.stderr);
        for bad in [
            [cold, "-1"],
            [cold, "nan"],
            [idle, "-1"],
            [idle, "nan"],
            [idle, "inf"],
            [idle, "1e999"],
            [floor, "-1"],
            [floor, "4294967296"],
        ] {
            let mut invalid = spy(&bad);
            assert_ne!(main(&mut invalid), Flow::Return(0), "{bad:?}");
            assert!(invalid.engine_options.is_empty());
        }
    }

    #[test]
    fn serial_glm_rejects_paged_kv_controls() {
        let glm = Scratch::new("spy-serial-glm");
        std::fs::write(glm.0.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        for (flag, value) in
            [("--kv-idle-shrink-seconds", "0"), ("--kv-cold-max-idle-seconds", "600"), ("--kv-min-segments", "1")]
        {
            let mut spy = SpyStartup::new(vec![
                "crucible".into(), glm.0.to_string_lossy().into_owned(), "--no-update-check".into(),
                "--serial".into(), flag.into(), value.into(),
            ]);
            assert_ne!(main(&mut spy), Flow::Return(0));
            assert!(spy.stderr.contains("require a paged KV pool"), "{}", spy.stderr);
        }
    }

    #[test]
    fn memory_reserve_gib_sets_both_reserves_and_respects_specific_overrides() {
        let q4 = Scratch::new("spy-mem-res");
        std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let q4_s = q4.0.to_string_lossy().into_owned();

        let mut s1 = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--memory-reserve-gib".into(),
            "12".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut s1), Flow::Return(0));
        assert!(s1.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "12288"]), "{:?}", s1.engine_options);
        assert!(s1.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s1.engine_options);

        // Specific --host-reserve-mib / --admission-reserve-mib override --memory-reserve-gib individually.
        let mut s2 = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--memory-reserve-gib".into(),
            "12".into(),
            "--host-reserve-mib".into(),
            "10240".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut s2), Flow::Return(0));
        assert!(s2.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "10240"]), "{:?}", s2.engine_options);
        assert!(s2.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s2.engine_options);

        let mut s3 = SpyStartup::new(vec![
            "crucible".into(),
            q4_s.clone(),
            "--memory-reserve-gib".into(),
            "12".into(),
            "--conversation-cache-mib".into(),
            "0".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut s3), Flow::Return(0));
        assert!(s3.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "12288"]), "{:?}", s3.engine_options);
        assert!(s3.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]), "{:?}", s3.engine_options);

        // Out-of-range and --serial are rejected cleanly.
        for bad in [
            vec!["crucible".into(), q4_s.clone(), "--memory-reserve-gib".into(), "0".into()],
            vec!["crucible".into(), q4_s.clone(), "--memory-reserve-gib".into(), "129".into()],
            vec!["crucible".into(), q4_s, "--serial".into(), "--memory-reserve-gib".into(), "8".into()],
        ] {
            let mut sb = SpyStartup::new(bad);
            assert_eq!(main(&mut sb), Flow::Exit(2));
        }
    }

    fn qsa_checkpoint(tag: &str, model: &str, weights_gib: u64) -> Scratch {
        let dir = Scratch::new(tag);
        let config = format!(r#"{{"model_type":"{model}","hidden_size":2048}}"#);
        std::fs::write(dir.0.join("config.json"), config).unwrap();
        let index = format!(r#"{{"metadata":{{"total_size":{}}}}}"#, weights_gib << 30);
        std::fs::write(dir.0.join("model.safetensors.index.json"), index).unwrap();
        std::fs::File::create(dir.0.join("ngram_embedding.safetensors")).unwrap().set_len(10 << 30).unwrap();
        std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
        dir
    }

    #[test]
    fn opt_in_unknown_family_keeps_a_valid_preflight_layout() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let dir = qsa_checkpoint("fallback", "qwen3_next", 20);
        let host = HostMemory {
            mem_total_kb: Some(94 << 20), mem_available_kb: None, hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Mid96G,
        };
        replay_qsa(&dir.0, &host, &["--no-vision"]).unwrap();
    }

    fn replay_qsa(dir: &Path, host: &super::super::uma_fit::HostMemory, extra: &[&str]) -> Result<(), String> {
        let mut argv = ["crucible", "--offline", "--no-state-dir", dir.to_str().unwrap()].map(String::from).to_vec();
        argv.extend(extra.iter().map(|s| s.to_string()));
        let prepared = super::super::zero_config::prepare_serve_with(
            &argv, Some("1"), host, &Default::default(), &Default::default(),
        )?;
        let mut spy = SpyStartup::new(prepared.argv).with_env("CRUCIBLE_PLE_HOST", "1").with_host_memory(host.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "{:?}: {}", spy.argv, spy.stderr);
        Ok(())
    }

    proptest::proptest! {
        #[test]
        fn qsa_replay_admitted_layouts_across_host_and_device_limits(
            flash: bool, weights in 16u64..=92, total in 88u64..=128, free in 20u64..=128,
            cap in proptest::option::of(20u64..=128), vision: bool, streams in 1..=16i64,
            ctx in 4096..=262_144i64, reserve in 1..=20i64, floor in 0..=32u64,
        ) {
            use super::super::uma_fit::{classify_mem_kb, HostMemory};
            let model = if flash { "qwen4_exp" } else { "qwen4_moe" };
            let dir = qsa_checkpoint("qsa-replay-grid", model, weights);
            let total = Some(total << 20);
            let host = HostMemory {
                mem_total_kb: total, mem_available_kb: Some(free << 20), hard_cap_kb: cap.map(|gib| gib << 20),
                kfd_gfx: vec![], class: classify_mem_kb(total),
            };
            let result = replay_qsa(&dir.0, &host, &[
                if vision { "--vision" } else { "--no-vision" }, &format!("--streams={streams}"),
                &format!("--ctx={ctx}"), &format!("--admission-reserve-mib={}", reserve * 1024),
                &format!("--kv-min-segments={floor}"),
            ]);
            if let Err(error) = result {
                proptest::prop_assert!(error.contains("UMA memory fit"), "{}", error);
            }
        }
    }

    #[test]
    fn qsa_replay_flash_next_128g() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let host = HostMemory {
            mem_total_kb: Some(131_156_768), mem_available_kb: Some(120 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        for weights in 90..=92 {
            let dir = qsa_checkpoint("flash-next", "qwen4_exp", weights);
            replay_qsa(&dir.0, &host, &[]).unwrap();
        }
    }

    #[test]
    fn qsa_replay_flash_next_96g() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let host = HostMemory {
            mem_total_kb: Some(93 << 20), mem_available_kb: Some(88 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Mid96G,
        };
        let dir = qsa_checkpoint("flash-next-96g", "qwen4_exp", 70);
        replay_qsa(&dir.0, &host, &[]).unwrap();
    }

    #[test]
    fn dflash_and_no_ple_qsa_replay_match_both_phases_in_run_main() {
        use super::super::uma_fit::{HostMemory, MemoryClass};

        // Repro 1 (R2-H1): 96 GB Inkling 2 with --dflash and no --conversation-cache-mib must not self-refuse in run::main.
        let ink = Scratch::new("inkling-dflash-replay-96g");
        std::fs::write(ink.0.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        std::fs::write(ink.0.join("model.safetensors.index.json"), format!(r#"{{"metadata":{{"total_size":{}}}}}"#, 14u64 << 30)).unwrap();
        let host_96 = HostMemory {
            mem_total_kb: Some(93 << 20), mem_available_kb: Some(88 << 20),
            hard_cap_kb: None, kfd_gfx: vec!["gfx1151".into()], class: MemoryClass::Mid96G,
        };
        let ink_s = ink.0.to_str().unwrap();
        for streams in ["1", "2"] {
            let argv = [
                "crucible",
                "--offline",
                "--no-state-dir",
                ink_s,
                "--dflash",
                ink_s,
                "--dflash-tree",
                "--streams",
                streams,
            ]
            .map(String::from);
            let prepared = super::super::zero_config::prepare_serve_with(
                &argv,
                None,
                &host_96,
                &Default::default(),
                &Default::default(),
            )
            .unwrap();
            let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_96.clone());
            let flow = main(&mut spy);
            if streams == "1" {
                assert_eq!(flow, Flow::Return(0), "{}", spy.stderr);
                assert!(spy.engine_options.iter().any(|o| o == "--dflash-tree"));
            } else {
                assert_eq!(flow, Flow::Exit(2));
                assert!(spy.stderr.contains("--dflash-tree"));
            }
        }
        let argv = ["crucible", "--offline", "--no-state-dir", ink_s, "--dflash", ink_s].map(String::from);
        let prepared = super::super::zero_config::prepare_serve_with(&argv, None, &host_96, &Default::default(), &Default::default()).unwrap();
        assert!(prepared.argv.iter().any(|a| a == "--conversation-cache-mib"), "{:?}", prepared.argv);
        let mut spy = SpyStartup::new(prepared.argv).with_host_memory(host_96.clone());
        assert_eq!(main(&mut spy), Flow::Return(0), "{:?}: {}", spy.argv, spy.stderr);

        // Repro 3 (R2-H1): busy 96 GB Qwen4 MoE with --dflash and no --conversation-cache-mib must not self-refuse in run::main.
        let q4 = qsa_checkpoint("qwen4-dflash-replay-busy-96g", "qwen4_moe", 24);
        let host_busy_96 = HostMemory {
            mem_total_kb: Some(93 << 20), mem_available_kb: Some(42 << 20),
            hard_cap_kb: None, kfd_gfx: vec!["gfx1151".into()], class: MemoryClass::Mid96G,
        };
        let q4_s = q4.0.to_str().unwrap();
        replay_qsa(&q4.0, &host_busy_96, &["--dflash", q4_s]).unwrap();

        // Repro M1: 128 GB qwen4_exp 93 GiB without a PLE sidecar must step down cleanly instead of over-committing 2 full + 2 short.
        let fn_no_ple = Scratch::new("flash-next-93g-no-ple");
        std::fs::write(fn_no_ple.0.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2048}"#).unwrap();
        std::fs::write(
            fn_no_ple.0.join("model.safetensors.index.json"),
            format!(r#"{{"metadata":{{"total_size":{}}}}}"#, 93u64 << 30),
        ).unwrap();
        let host_128 = HostMemory {
            mem_total_kb: Some(131_156_768), mem_available_kb: Some(120 << 20),
            hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        replay_qsa(&fn_no_ple.0, &host_128, &[]).unwrap();
    }

    #[test]
    fn qsa_replay_colocated_vision() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let host = HostMemory {
            mem_total_kb: Some(128 << 20), mem_available_kb: Some(53 << 20),
            hard_cap_kb: None,
            kfd_gfx: vec![], class: MemoryClass::Full128G,
        };
        let dir = qsa_checkpoint("colocated-53", "qwen4_moe", 20);
        replay_qsa(&dir.0, &host, &["--streams=3", "--ctx=524288", "--vision", "--fit=off",
            "--admission-reserve-mib=20480"]).unwrap();
    }

    #[test]
    fn qsa_replay_hard_caps_limit_cache_and_reject_oversized_text() {
        use super::super::uma_fit;
        let dir = qsa_checkpoint("qsa-hard-cap", "qwen4_moe", 27);
        let root = &dir.0;
        std::fs::write(root.join("meminfo"), "MemTotal: 134217728 kB\nMemAvailable: 125829120 kB\n").unwrap();
        let group = root.join("fs/cgroup");
        let dev = root.join("class/drm/card0/device");
        for path in [root.join("self"), group.clone(), dev.clone()] {
            std::fs::create_dir_all(path).unwrap();
        }
        std::fs::write(root.join("self/cgroup"), "0::/\n").unwrap();
        for (max, gtt) in [(60u64, 90u64), (90, 60)] {
            std::fs::write(group.join("memory.max"), (max << 30).to_string()).unwrap();
            std::fs::write(group.join("memory.current"), (10u64 << 30).to_string()).unwrap();
            std::fs::write(dev.join("mem_info_gtt_total"), (gtt << 30).to_string()).unwrap();
            std::fs::write(dev.join("mem_info_gtt_used"), (10u64 << 30).to_string()).unwrap();
            let host = uma_fit::probe_host(root, root);
            replay_qsa(root, &host, &["--streams=2", "--ctx=262144"]).unwrap();
            let err = replay_qsa(root, &host, &["--no-vision", "--conversation-cache-mib=16384"]).unwrap_err();
            assert!(err.contains("50.0 GiB budget"), "{err}");
            assert_eq!(uma_fit::effective_budget_bytes(&host), Some(50 << 30));
        }
    }

    #[test]
    fn qsa_pool_admits_colocated_vision_but_static_slots_exceed_budget() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let dir = Scratch::new("qsa-colocated");
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        // Synthetic EXL3 index calibrated to the 73.9 GiB static estimate in #210, without loading weights.
        std::fs::write(
            dir.0.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":16299065344},"weight_map":{"model.language_model.layers.0.linear_attn.in_proj_qkv.trellis":"model.safetensors"}}"#,
        ).unwrap();
        std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
        std::fs::write(dir.0.join("ngram_embedding.safetensors"), [0; 64]).unwrap();
        let serve = |fit: &str, available: u64| {
            let argv = [
                "crucible-server", dir.0.to_str().unwrap(), "--ctx", "524288", "--streams", "3", "--vision",
                "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336", "--fit", fit, "--no-update-check",
            ];
            SpyStartup::new(argv.map(String::from).to_vec()).with_env("CRUCIBLE_PLE_HOST", "1").with_host_memory(HostMemory {
                mem_total_kb: Some(128 << 20), mem_available_kb: Some(available << 20),
                hard_cap_kb: None,
                kfd_gfx: vec![], class: MemoryClass::Full128G,
            })
        };
        // Exact mode uses the FP32 indexer pool and omits the EXL3 head screen.
        let (paged_need, static_need) = if std::env::var("CRUCIBLE_EXACT").as_deref() == Ok("1") {
            ("needs 53.6 GiB", "needs 74.8 GiB")
        } else {
            ("needs 53.3 GiB", "needs 73.9 GiB")
        };
        for fit in ["off", "auto"] {
            let mut spy = serve(fit, 64);
            assert_eq!(main(&mut spy), Flow::Return(0), "{}", spy.stderr);
            assert_eq!(spy.service_has_vision, Some(true));
            let mut tight = serve(fit, 49);
            assert_eq!(main(&mut tight), Flow::Exit(2));
            for part in [paged_need, "weights", "shared KV pool (1x ctx)", "cache 9700 MiB", "reserve 14336 MiB"] {
                assert!(tight.stderr.contains(part), "{}", tight.stderr);
            }
        }
        let mut fixed = serve("off", 64).with_env("CRUCIBLE_LOOP_ADAPTER", "adapter");
        assert_eq!(main(&mut fixed), Flow::Exit(2));
        assert!(fixed.stderr.contains(static_need) && fixed.stderr.contains("static KV"), "{}", fixed.stderr);
    }

    #[test]
    fn qsa_serial_and_short_slots_keep_static_kv_across_families() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        let dir = Scratch::new("qsa-backends");
        std::fs::write(dir.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":21474836480}}"#).unwrap();
        std::fs::write(dir.0.join("vision_k6.safetensors"), [0; 4096]).unwrap();
        let serve = |extra: &[&str], gib: u64| {
            let mut argv = vec!["crucible-server", dir.0.to_str().unwrap(), "--ctx", "524288", "--vision", "--no-update-check"];
            argv.extend_from_slice(extra);
            SpyStartup::new(argv.into_iter().map(String::from).collect()).with_host_memory(HostMemory {
                mem_total_kb: Some(gib << 20), mem_available_kb: None, hard_cap_kb: None, kfd_gfx: vec![], class: MemoryClass::Small,
            })
        };
        for config in [
            r#"{"model_type":"qwen4_moe","hidden_size":2048}"#,
            r#"{"model_type":"qwen4_exp","hidden_size":2560}"#,
            r#"{"model_type":"qwen4","num_hidden_layers":40,"indexer_head_dim":256}"#,
        ] {
            std::fs::write(dir.0.join("config.json"), config).unwrap();
            let mut paged = serve(&["--streams", "3", "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336"], 68);
            assert_eq!(main(&mut paged), Flow::Return(0), "{config}: {}", paged.stderr);
            let mut short = serve(&["--streams", "3", "--short-streams", "1", "--short-ctx", "262144",
                "--conversation-cache-mib", "9700", "--host-reserve-mib", "14336"], 68);
            let mut serial = serve(&["--serial"], 32);
            for fixed in [&mut short, &mut serial] {
                assert_eq!(main(fixed), Flow::Exit(2), "{config}: {}", fixed.stderr);
                assert!(fixed.stderr.contains("static KV"), "{config}: {}", fixed.stderr);
            }
        }
    }

    #[test]
    fn direct_run_main_degrades_auto_vision_across_non_nemochonk_families_and_serial() {
        use super::super::moe_fit::MoeFit;
        use super::super::uma_fit::{self, HostMemory, MemoryClass};
        let host_kb = |bytes: u64, class: MemoryClass| HostMemory {
            mem_total_kb: Some(bytes / 1024),
            mem_available_kb: Some(bytes / 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class,
        };

        // 1. Qwen4 MoE (batch + --serial): degrades gracefully on tight host, refuses explicit --vision / vision flags,
        //    and refuses without VISION_DEGRADED_NOTE when even text-only overflows.
        let q4 = Scratch::new("h2-q4");
        std::fs::write(q4.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        std::fs::write(q4.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#).unwrap();
        std::fs::write(q4.0.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
        let q4_s = q4.0.to_string_lossy().into_owned();
        let (fp_txt, st_txt, moe_txt) = uma_fit::measure_checkpoint_for_run(
            &q4.0,
            crate::request::default_mtp_window(true),
            None,
            MoeFit::resolve(None, None, false),
            false,
            None,
        )
        .unwrap();
        let text_need_1 = uma_fit::QsaLayout {
            streams: 1, ctx: 262_144, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
        }.budget(&q4.0, &fp_txt, st_txt, moe_txt).total();
        let tight_q4 = host_kb(text_need_1 + (64 << 20), MemoryClass::Small);
        let mut spy_q4 = SpyStartup::new(vec![
            "crucible-server".into(),
            q4_s.clone(),
            "--streams".into(),
            "1".into(),
            "--ctx".into(),
            "262144".into(),
            "--conversation-cache-mib".into(),
            "2048".into(),
            "--host-reserve-mib".into(),
            "8192".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(tight_q4.clone());
        assert_eq!(main(&mut spy_q4), Flow::Return(0));
        assert_eq!(spy_q4.service_has_vision, Some(false));
        assert!(spy_q4.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_q4.stderr);

        // One 262144-token stream already budgets 16 segments. The 17th exceeds the 64 MiB margin.
        let mut floor_args = spy_q4.argv.clone();
        floor_args.extend(["--kv-min-segments".into(), "17".into()]);
        let mut floor = SpyStartup::new(floor_args).with_host_memory(tight_q4.clone());
        assert_ne!(main(&mut floor), Flow::Return(0));
        assert!(floor.stderr.contains("UMA memory fit"), "{}", floor.stderr);

        // --serial mode also degrades auto-vision on tight UMA.
        let text_need_serial = uma_fit::QsaLayout {
            streams: 1, ctx: 262_144, static_backend: true, reserve_mib: 6144, cache_mib: 2048, ..Default::default()
        }.budget(&q4.0, &fp_txt, st_txt, moe_txt).total();
        let tight_serial = host_kb(text_need_serial + (64 << 20), MemoryClass::Small);
        let mut spy_ser = SpyStartup::new(vec![
            "crucible-server".into(),
            q4_s.clone(),
            "--serial".into(),
            "--ctx".into(),
            "262144".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(tight_serial);
        assert_eq!(main(&mut spy_ser), Flow::Return(0));
        assert_eq!(spy_ser.service_has_vision, Some(false));
        assert!(spy_ser.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_ser.stderr);

        // Explicit --vision, --vision-max-pixels, and --max-body-mib 128 fail closed with NO VISION_DEGRADED_NOTE (H1 + M1).
        for extra in [
            vec!["--vision"],
            vec!["--vision-max-pixels", "1000000"],
            vec!["--max-body-mib", "128"],
        ] {
            let mut argv = vec![
                "crucible-server",
                &q4_s,
                "--streams",
                "1",
                "--ctx",
                "262144",
                "--conversation-cache-mib",
                "2048",
                "--host-reserve-mib",
                "8192",
                "--no-update-check",
            ];
            argv.extend(extra);
            let mut spy_fail = SpyStartup::new(argv.into_iter().map(String::from).collect())
                .with_host_memory(tight_q4.clone());
            assert_eq!(main(&mut spy_fail), Flow::Exit(2));
            assert!(!spy_fail.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_fail.stderr);
        }

        // Impossible host (even text-only does not fit): fails closed with NO VISION_DEGRADED_NOTE (M2).
        let tiny = host_kb(16u64 << 30, MemoryClass::Small);
        let mut spy_tiny = SpyStartup::new(vec![
            "crucible-server".into(),
            q4_s,
            "--streams".into(),
            "1".into(),
            "--ctx".into(),
            "262144".into(),
            "--conversation-cache-mib".into(),
            "2048".into(),
            "--host-reserve-mib".into(),
            "8192".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(tiny);
        assert_eq!(main(&mut spy_tiny), Flow::Exit(2));
        assert!(!spy_tiny.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_tiny.stderr);

        // 2. Flash-Next direct start degrades auto-vision on tight host.
        let fn_dir = Scratch::new("h2-fn");
        std::fs::write(fn_dir.0.join("config.json"), r#"{"model_type":"qwen4_exp","hidden_size":2560}"#).unwrap();
        std::fs::write(fn_dir.0.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":32212254720}}"#)
            .unwrap();
        std::fs::write(fn_dir.0.join("vision_k6.safetensors"), vec![0u8; 4096]).unwrap();
        let (fp_fn, st_fn, moe_fn) = uma_fit::measure_checkpoint_for_run(
            &fn_dir.0,
            crate::request::default_mtp_window(false),
            None,
            MoeFit::resolve(None, None, false),
            false,
            None,
        )
        .unwrap();
        let fn_need = uma_fit::QsaLayout {
            streams: 1, ctx: 262_144, cache_mib: 2048, reserve_mib: 8192, ..Default::default()
        }.budget(&fn_dir.0, &fp_fn, st_fn, moe_fn).total();
        let mut spy_fn = SpyStartup::new(vec![
            "crucible-server".into(),
            fn_dir.0.to_string_lossy().into_owned(),
            "--streams".into(),
            "1".into(),
            "--ctx".into(),
            "262144".into(),
            "--conversation-cache-mib".into(),
            "2048".into(),
            "--host-reserve-mib".into(),
            "8192".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(host_kb(fn_need + (64 << 20), MemoryClass::Small));
        assert_eq!(main(&mut spy_fn), Flow::Return(0));
        assert_eq!(spy_fn.service_has_vision, Some(false));
        assert!(spy_fn.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_fn.stderr);

        // 3. GLM-5.3-Flash direct start degrades auto-vision when 2x524K fits text-only but not vision.
        let glm = Scratch::new("h2-glm");
        std::fs::write(
            glm.0.join("config.json"),
            r#"{"model_type":"glm5_next","vision_config":{"model_type":"glm5_next_vision","depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"image_size":448,"in_channels":3,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,"out_hidden_size":4096,"projection_intermediate_size":10240,"hidden_act":"silu"}}"#,
        )
        .unwrap();
        std::fs::write(
            glm.0.join("model.safetensors.index.json"),
            format!(
                r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors","model.visual.patch_embed.proj.weight":"missing.safetensors"}}}}"#,
                101_300_000_000u64
            ),
        )
        .unwrap();
        let glm_cfg = formats::glm5next_config(&glm.0).unwrap();
        let glm_text_need = memory_fit::glm5next_layout_fits_uma(
            u64::MAX,
            101_300_000_000u64,
            (uma_fit::reserve_mib_for_class(MemoryClass::Full128G) as u64) << 20,
            &glm_cfg,
            2,
            524_288,
            0,
            0,
            2048,
            memory_fit::GlmRun { prefill: 0, mtp: true, vision: false, ..Default::default() },
        )
        .unwrap();
        let mut spy_glm = SpyStartup::new(vec![
            "crucible-server".into(),
            glm.0.to_string_lossy().into_owned(),
            "--streams".into(),
            "2".into(),
            "--ctx".into(),
            "524288".into(),
            "--conversation-cache-mib".into(),
            "2048".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(host_kb(glm_text_need + (64 << 20), MemoryClass::Full128G));
        assert_eq!(main(&mut spy_glm), Flow::Return(0));
        assert_eq!(spy_glm.service_has_vision, Some(false));
        assert!(spy_glm.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_glm.stderr);

        // 4. DeepSeek-V4.1-Flash direct start degrades auto-vision on tight host where text-only fits.
        let dsv = Scratch::new("h2-dsv");
        std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41","vision_config":{}}"#).unwrap();
        std::fs::write(
            dsv.0.join("model.safetensors.index.json"),
            format!(
                r#"{{"metadata":{{"total_size":{}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors","vision.patch_embed.proj.weight":"missing.safetensors"}}}}"#,
                108u64 << 30
            ),
        )
        .unwrap();
        let dsv_cfg = formats::deepseekv41_config(&dsv.0).unwrap();
        let dsv_text_need = memory_fit::deepseekv41_layout_fits_uma_with_vision(
            u64::MAX,
            108u64 << 30,
            6144u64 << 20,
            &dsv_cfg,
            2,
            262_144,
            0,
            0,
            2048,
            0,
            true,
            false,
        )
        .unwrap();
        let mut spy_dsv = SpyStartup::new(vec![
            "crucible-server".into(),
            dsv.0.to_string_lossy().into_owned(),
            "--streams".into(),
            "2".into(),
            "--ctx".into(),
            "262144".into(),
            "--conversation-cache-mib".into(),
            "2048".into(),
            "--no-update-check".into(),
        ])
        .with_host_memory(host_kb(dsv_text_need + (64 << 20), MemoryClass::Full128G));
        assert_eq!(main(&mut spy_dsv), Flow::Return(0));
        assert_eq!(spy_dsv.service_has_vision, Some(false));
        assert!(spy_dsv.stderr.contains(formats::VISION_DEGRADED_NOTE), "{}", spy_dsv.stderr);

        // A single segment holds one 256K DeepSeek context. An explicit floor of one frees 222.5 MiB.
        let mut single = spy_dsv.argv.clone();
        single.extend(["--kv-min-segments".into(), "1".into(), "--no-vision".into()]);
        let mut single = SpyStartup::new(single)
            .with_host_memory(host_kb(dsv_text_need - (128 << 20), MemoryClass::Full128G));
        assert_eq!(main(&mut single), Flow::Return(0), "{}", single.stderr);

        // Both fits include the context floor already. One more segment exceeds the 64 MiB margin.
        for (mut spy, segments) in [(spy_glm, "17"), (spy_dsv, "3")] {
            spy.argv.extend(["--kv-min-segments".into(), segments.into()]);
            spy.stderr.clear();
            assert_ne!(main(&mut spy), Flow::Return(0));
            assert!(spy.stderr.contains("UMA memory fit"), "{}", spy.stderr);
        }
    }

    #[test]
    fn deepseekv41_host_reserve_allowed_with_zero_cache_and_injected_on_stepdown() {
        use super::super::uma_fit::{HostMemory, MemoryClass};
        use super::super::zero_config;

        let dsv = Scratch::new("r3-h1-dsv");
        std::fs::write(dsv.0.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        let weights_tight: u64 = 112u64 << 30; // Fits 1 x 1M at cache=0 (~121.5 GiB <= 121.6 GiB), exceeds at cache=1024
        std::fs::write(
            dsv.0.join("model.safetensors.index.json"),
            format!(
                r#"{{"metadata":{{"total_size":{weights_tight}}},"weight_map":{{"model.embed_tokens.weight":"missing.safetensors"}}}}"#,
            ),
        )
        .unwrap();

        // Repro A: explicit --streams 1 --ctx 1048576 --host-reserve-mib 6144 when cache steps down to 0.
        let host = HostMemory {
            mem_total_kb: Some(128 * 1024 * 1024),
            mem_available_kb: Some(124_500 * 1024),
            hard_cap_kb: None,
            class: MemoryClass::Full128G,
            kfd_gfx: vec![],
        };
        let argv_a = vec![
            "crucible-server".into(),
            dsv.0.to_string_lossy().into_owned(),
            "--streams".into(),
            "1".into(),
            "--ctx".into(),
            "1048576".into(),
            "--host-reserve-mib".into(),
            "6144".into(),
            "--no-update-check".into(),
        ];
        let hf_opts = super::super::hf_hub::HfOptions { offline: true, ..Default::default() };
        let mtp_opts = super::super::mtp_fetch::MtpFetchOptions { offline: true, ..Default::default() };
        let prep_a = zero_config::prepare_serve_with(&argv_a, None, &host, &hf_opts, &mtp_opts).unwrap();
        assert!(prep_a.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep_a.argv);
        let mut spy_a = SpyStartup::new(prep_a.argv.clone()).with_host_memory(host.clone());
        assert_eq!(main(&mut spy_a), Flow::Return(0), "stderr={}", spy_a.stderr);
        assert!(
            spy_a.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]),
            "{:?}",
            spy_a.engine_options
        );

        // Repro B: without explicit --host-reserve-mib, step-down to cache=0 must still inject --host-reserve-mib 6144.
        let argv_b = vec![
            "crucible-server".into(),
            dsv.0.to_string_lossy().into_owned(),
            "--streams".into(),
            "1".into(),
            "--ctx".into(),
            "1048576".into(),
            "--no-update-check".into(),
        ];
        let prep_b = zero_config::prepare_serve_with(&argv_b, None, &host, &hf_opts, &mtp_opts).unwrap();
        assert!(prep_b.argv.windows(2).any(|w| w == ["--conversation-cache-mib", "0"]), "{:?}", prep_b.argv);
        assert!(prep_b.argv.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]), "{:?}", prep_b.argv);
        let mut spy_b = SpyStartup::new(prep_b.argv.clone()).with_host_memory(host);
        assert_eq!(main(&mut spy_b), Flow::Return(0), "stderr={}", spy_b.stderr);
        assert!(
            spy_b.engine_options.windows(2).any(|w| w == ["--host-reserve-mib", "6144"]),
            "{:?}",
            spy_b.engine_options
        );
    }

    #[test]
    fn log_prefix_cache_wires_from_cli_flag_and_env_var() {
        let dir = Scratch::new("spy-pfx-log");
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();

        // Default off.
        let mut spy_off = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()]);
        assert_eq!(main(&mut spy_off), Flow::Return(0), "stderr={}", spy_off.stderr);
        assert_eq!(spy_off.backend_log_prefix_cache, Some(false));

        // CLI --log-prefix-cache enables batch backend logging.
        let mut spy_flag = SpyStartup::new(vec![
            "crucible".into(),
            ckpt.clone(),
            "--log-prefix-cache".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut spy_flag), Flow::Return(0), "stderr={}", spy_flag.stderr);
        assert_eq!(spy_flag.backend_log_prefix_cache, Some(true));

        // Env var CRUCIBLE_LOG_PREFIX_CACHE=1 enables logging without CLI flag.
        let mut spy_env = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()])
            .with_env("CRUCIBLE_LOG_PREFIX_CACHE", "1");
        assert_eq!(main(&mut spy_env), Flow::Return(0), "stderr={}", spy_env.stderr);
        assert_eq!(spy_env.backend_log_prefix_cache, Some(true));

        // Env var CRUCIBLE_LOG_PREFIX_CACHE=0 keeps logging off.
        let mut spy_env_off = SpyStartup::new(vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()])
            .with_env("CRUCIBLE_LOG_PREFIX_CACHE", "0");
        assert_eq!(main(&mut spy_env_off), Flow::Return(0), "stderr={}", spy_env_off.stderr);
        assert_eq!(spy_env_off.backend_log_prefix_cache, Some(false));

        // Serial mode forwards --log-prefix-cache too.
        let mut spy_serial = SpyStartup::new(vec![
            "crucible".into(),
            ckpt.clone(),
            "--serial".into(),
            "--log-prefix-cache".into(),
            "--no-update-check".into(),
        ]);
        assert_eq!(main(&mut spy_serial), Flow::Return(0), "stderr={}", spy_serial.stderr);
        assert_eq!(spy_serial.backend_log_prefix_cache, Some(true));

        // Zero-config wrapper treats --log-prefix-cache as a boolean flag before the positional checkpoint.
        let (scanned, ckpt_idx, _) = super::super::zero_config::scan_serve_argv(&[
            "crucible".into(),
            "--log-prefix-cache".into(),
            ckpt,
        ]);
        assert_eq!(ckpt_idx, Some(2), "scanned={scanned:?}");
    }

    #[test]
    fn deepseek_and_glm_zero_cache_thread_paged_kv_pool_to_batch_backend() {
        for (name, cfg) in [
            ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
            ("glm5", r#"{"model_type":"glm5_next","text_config":{"model_type":"glm5_next_text"}}"#),
        ] {
            let dir = Scratch::new(&format!("paged-zero-{name}"));
            std::fs::write(dir.0.join("config.json"), cfg).unwrap();
            let ckpt = dir.0.to_string_lossy().into_owned();
            let sd = dir.0.join("states").to_string_lossy().into_owned();
            for extra in [
                vec!["--conversation-cache-mib".into(), "0".into()],
                vec![
                    "--conversation-cache-mib".into(),
                    "0".into(),
                    "--host-reserve-mib".into(),
                    "6144".into(),
                    "--state-dir".into(),
                    sd.clone(),
                ],
            ] {
                let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into()];
                argv.extend(extra);
                let mut spy = SpyStartup::new(argv);
                assert_eq!(main(&mut spy), Flow::Return(0), "{name} stderr={}", spy.stderr);
                assert_eq!(spy.cache_mib, Some(0), "{name}");
                assert_eq!(spy.backend_paged_kv_pool, Some(true), "{name}");
                assert_eq!(spy.backend_session_replay, Some(true), "{name}");
                assert!(
                    !spy.stderr.contains("NOTICE: the conversation cache is off"),
                    "{name} must suppress conversation_cache_notice: {}",
                    spy.stderr
                );
            }
            let mut opts = crate::sched::batch_backend::BatchOptions {
                checkpoint: ckpt,
                context: 65536,
                conversation_cache_mib: 0,
                session_replay: true,
                state_dir: Some(sd),
                paged_kv_pool: false,
                ..Default::default()
            };
            assert!(crate::sched::batch_backend::plan(&opts).is_err(), "{name} must reject without paged_kv_pool");
            opts.paged_kv_pool = true;
            let plan = crate::sched::batch_backend::plan(&opts).expect("paged_kv_pool must accept zero cache");
            assert!(
                plan.engine_options.windows(2).any(|w| w == ["--session-replay", "1"]),
                "{:?}",
                plan.engine_options
            );
        }
        // NemoChonk keeps has_cache_at_zero = false (matching nemochonk_serve.cc:122) and rejects
        // --conversation-cache-mib 0 --session-replay 1.
        assert!(!FamilyId::NemoChonk.caps().has_cache_at_zero);
        let nemo_opts = crate::sched::batch_backend::BatchOptions {
            checkpoint: "nemo".into(),
            context: 65536,
            conversation_cache_mib: 0,
            session_replay: true,
            paged_kv_pool: FamilyId::NemoChonk.caps().has_cache_at_zero,
            ..Default::default()
        };
        assert!(crate::sched::batch_backend::plan(&nemo_opts).is_err());

        // End-to-end DeepSeek-V4.1 explicit --ctx 1048576 --state-dir through zero_config -> run::main.
        let dsv = Scratch::new("dsv41-1m-e2e");
        std::fs::write(
            dsv.0.join("config.json"),
            r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#,
        )
        .unwrap();
        std::fs::write(
            dsv.0.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":122782000000}}"#,
        )
        .unwrap();
        let sd = dsv.0.join("states");
        let host_128 = super::super::uma_fit::HostMemory {
            mem_total_kb: Some(125 << 20),
            mem_available_kb: Some((124 << 20) + (512 << 10)),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: super::super::uma_fit::MemoryClass::Full128G,
        };
        let raw_argv = [
            "crucible", "--offline", "--no-auto-mtp", "--no-update-check",
            dsv.0.to_str().unwrap(), "--ctx", "1048576", "--state-dir", sd.to_str().unwrap(),
        ]
        .map(String::from);
        let prep = super::super::zero_config::prepare_serve_with(
            &raw_argv,
            None,
            &host_128,
            &Default::default(),
            &Default::default(),
        )
        .expect("prepare_serve_with must succeed for DeepSeek-V4.1 1M with --state-dir");
        let mut spy = SpyStartup::new(prep.argv);
        assert_eq!(main(&mut spy), Flow::Return(0), "run::main e2e failed: {}", spy.stderr);
        assert_eq!(spy.cache_mib, Some(0));
        assert_eq!(spy.backend_paged_kv_pool, Some(true));
        assert_eq!(spy.backend_session_replay, Some(true));
    }

    #[test]
    fn muse_glimmer_dflash_tree_caps_streams_at_8() {
        let dir = Scratch::new("mg-dflash-tree-cap");
        std::fs::write(
            dir.0.join("config.json"),
            r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
        )
        .unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();
        let mut spy_ok = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(),
            "--dflash".into(), ckpt.clone(), "--dflash-tree".into(), "--streams".into(), "8".into(),
        ]);
        assert_eq!(main(&mut spy_ok), Flow::Return(0), "stderr={}", spy_ok.stderr);

        let mut spy_bad = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(),
            "--dflash".into(), ckpt, "--dflash-tree".into(), "--streams".into(), "9".into(),
        ]);
        assert_eq!(main(&mut spy_bad), Flow::Exit(2), "expected --streams 9 with --dflash-tree to be rejected");
        assert!(spy_bad.stderr.contains("--dflash-tree"), "stderr={}", spy_bad.stderr);
    }

    #[test]
    fn hy4_accepts_mtp_window_zero_and_rejects_nonzero() {
        let dir = Scratch::new("hy4-mtp-zero");
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"hy_v4_flash"}"#).unwrap();
        std::fs::write(dir.0.join("generation_config.json"), r#"{"temperature":0.9,"top_p":1}"#).unwrap();
        let ckpt = dir.0.to_string_lossy().into_owned();

        let mut spy_zero = SpyStartup::new(vec![
            "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--mtp-window".into(), "0".into(),
        ]);
        assert_eq!(main(&mut spy_zero), Flow::Return(0), "Hy4 must accept --mtp-window 0: {}", spy_zero.stderr);

        let mut spy_nonzero = SpyStartup::new(vec![
            "crucible".into(), ckpt, "--no-update-check".into(), "--mtp-window".into(), "16".into(),
        ]);
        assert_eq!(main(&mut spy_nonzero), Flow::Exit(2), "Hy4 must reject --mtp-window 16");
    }

    #[test]
    fn table_driven_flag_validation_moe_ablate_dflash_and_ple_notice() {
        let cases: &[(&str, &str, bool, bool, bool)] = &[
            // (tag, config.json, supports_moe_override, supports_ablate, supports_dflash)
            ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, true, true, true),
            ("flashnext", r#"{"model_type":"qwen4_exp"}"#, true, true, false),
            ("glm", r#"{"model_type":"glm5_next"}"#, true, true, false),
            ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#, true, true, true),
            ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#, false, false, true),
            ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#, false, false, false),
            ("qwen4_dense", r#"{"model_type":"qwen4"}"#, false, false, false),
            ("hy4", r#"{"model_type":"hy_v4_flash"}"#, false, false, false),
        ];
        for &(tag, cfg, moe_ok, ablate_ok, dflash_ok) in cases {
            let dir = Scratch::new(&format!("tbl-flags-{tag}"));
            std::fs::write(dir.0.join("config.json"), cfg).unwrap();
            let sidecar = dir.0.join("ablate.safetensors");
            std::fs::write(&sidecar, b"stub").unwrap();
            let ckpt = dir.0.to_string_lossy().into_owned();
            let ablate_s = sidecar.to_string_lossy().into_owned();

            // --moe-top-k 4 and --moe-alpha-norm
            for extra in [vec!["--moe-top-k", "4"], vec!["--moe-alpha-norm"]] {
                let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into()];
                argv.extend(extra.iter().map(|s| s.to_string()));
                let mut spy = SpyStartup::new(argv);
                let flow = main(&mut spy);
                if moe_ok {
                    assert_eq!(flow, Flow::Return(0), "{tag} {extra:?} should pass: {}", spy.stderr);
                } else {
                    assert_eq!(flow, Flow::Exit(2), "{tag} {extra:?} should be rejected");
                }
            }

            // --ablate
            let mut spy_ab = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--ablate".into(), ablate_s,
            ]);
            let flow_ab = main(&mut spy_ab);
            if ablate_ok {
                assert_eq!(flow_ab, Flow::Return(0), "{tag} --ablate should pass: {}", spy_ab.stderr);
            } else {
                assert_eq!(flow_ab, Flow::Exit(2), "{tag} --ablate should be rejected");
            }

            // --dflash error string lists all three supported families when unsupported
            if !dflash_ok {
                let mut spy_df = SpyStartup::new(vec![
                    "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                    "--dflash".into(), ckpt.clone(),
                ]);
                assert_eq!(main(&mut spy_df), Flow::Exit(2), "{tag} --dflash should be rejected");
                for name in ["Qwen4-35B-A3B", "Inkling 2 Mini", "Muse-Glimmer-1.5-30B"] {
                    assert!(spy_df.stderr.contains(name), "{tag} --dflash error missing {name}: {}", spy_df.stderr);
                }
            }
        }

        // NemoChonk flag validation via validate_family_flags (no 60 GB snapshot required):
        let parser = super::super::options::parser("crucible", "test", 80);
        let parse = |extra: &[&str]| {
            let mut argv = vec!["ckpt".to_string()];
            argv.extend(extra.iter().map(|s| s.to_string()));
            Args(parser.parse_args(&argv).unwrap())
        };
        assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--moe-top-k", "4"])).is_err());
        assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--moe-alpha-norm"])).is_err());
        assert!(validate_family_flags(FamilyId::NemoChonk, &parse(&["--ablate", "/tmp/x"])).is_ok());

        // ngram_notice_for_family: only FlashNext and Qwen4Moe have a PLE table.
        for family in FamilyId::ALL {
            let expected_some = matches!(family, FamilyId::FlashNext | FamilyId::Qwen4Moe);
            assert_eq!(
                ngram_notice_for_family(None, !family.caps().has_ple_table).is_some(),
                expected_some,
                "{family:?}"
            );
        }
    }

    #[test]
    fn admission_reserve_mib_forwards_only_to_supporting_backends() {
        let cases: &[(&str, &str, bool)] = &[
            ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#, true),
            ("qwen4_dense", r#"{"model_type":"qwen4"}"#, true),
            ("flashnext", r#"{"model_type":"qwen4_exp"}"#, true),
            ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#, true),
            ("glm", r#"{"model_type":"glm5_next"}"#, false),
            ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#, false),
            ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#, false),
        ];
        for &(tag, cfg, expect_forwarded) in cases {
            let dir = Scratch::new(&format!("adm-res-fwd-{tag}"));
            std::fs::write(dir.0.join("config.json"), cfg).unwrap();
            let ckpt = dir.0.to_string_lossy().into_owned();
            for extra in [&["--memory-reserve-gib", "12"][..], &["--admission-reserve-mib", "12288"][..]] {
                let mut argv = vec!["crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into()];
                argv.extend(extra.iter().map(|s| s.to_string()));
                let mut spy = SpyStartup::new(argv);
                assert_eq!(main(&mut spy), Flow::Return(0), "{tag} {extra:?} failed: {}", spy.stderr);
                let forwarded = spy.engine_options.windows(2).any(|w| w == ["--admission-reserve-mib", "12288"]);
                assert_eq!(
                    forwarded, expect_forwarded,
                    "{tag} {extra:?}: engine_options={:?}",
                    spy.engine_options
                );
            }
        }
    }

    #[test]
    fn identity_flags_emits_safe_scalars_only_and_never_leaks_paths_or_secrets() {
        let plan = Plan {
            serial: false,
            systemd: false,
            stall: 50,
            checkpoint: "/secret/user/checkpoint/dir".into(),
            engine: "/secret/user/engine/bin".into(),
            ctx: 32768,
            conversation_cache_mib: 2048,
            prefill: Some(2048),
            session_replay: 1,
            engine_options: vec![
                "--dflash".into(),
                "/secret/dflash/model".into(),
                "--dflash-tree".into(),
                "--lora=/secret/lora/adapter.safetensors".into(),
            ],
            lookup: 7,
            streams: 4,
            short_streams: 0,
            short_ctx: 0,
            packed_op: "auto".into(),
            slot_resume: None,
            slot_checkpoints: None,
            prefill_interleave: 0,
            interleave_min_rows: 1024,
            state_dir: Some("/secret/state/dir".into()),
            disk_gib: Some(20),
            probation: None,
            per_day: None,
            max_temp: None,
            paged_kv_pool: true,
            prefill_checkpoint_interval: 4096,
            delay: None,
            cache_idle: None,
            mtp_window: 4096,
            fit: "auto".into(),
            draft_stats: false,
            log_prefix_cache: false,
            content_special_tokens: "escape".into(),
            model_id: "qwen4-35b-a3b".into(),
            model_name: "qwen4-35b-a3b".into(),
            model_aliases: vec![],
            clamp_max_tokens: false,
            default_thinking: true,
            max_body_mib: 1,
            room: Some(1024),
            max_thinking: None,
            min_thinking: 256,
            stream_tool_calls: true,
            end_of_turn_guard: true,
            thinking_loop_guard: true,
            tool_call_retry: false,
            max_requests_per_client: 0,
            allowed_hosts: Some(vec![("private-proxy.internal".into(), Some("8443".into()))]),
            request_id_header: "X-Client-Request-Id".into(),
            rope_reserve: None,
            rope_word: None,
            lenient_fields: true,
            extend_tool_tails: true,
            host: Ip::V4(u32::from_be_bytes([127, 0, 0, 1])),
            port: 8790,
            api_key_file: Some("/secret/api_key.txt".into()),
            open_in_container: false,
            no_update_check: true,
        };
        let env = |k: &str| match k {
            "CRUCIBLE_EXACT" => Some("1".into()),
            "CRUCIBLE_MOE_TOP_K" => Some("12".into()),
            "CRUCIBLE_MOE_ALPHA_NORM" => Some("1".into()),
            "CRUCIBLE_KV_CACHE_DTYPE" => Some("bf16".into()),
            "CRUCIBLE_PLE_HOST" => Some("1".into()),
            "CRUCIBLE_ABLATE" => Some("/secret/ablate.bin".into()),
            "CRUCIBLE_NEMO_TRUNK" => Some("/secret/trunk/dir".into()),
            "CRUCIBLE_PD_CONFIG" => Some("/secret/pd.json".into()),
            _ => None,
        };
        let flags = plan.identity_flags(true, true, true, env);
        let serialized = crucible_chat::pyjson::dumps(&flags);
        for forbidden in [
            "/secret/",
            "private-proxy.internal",
            "api_key.txt",
            "ablate.bin",
            "trunk/dir",
            "pd.json",
            "adapter.safetensors",
            "dflash/model",
        ] {
            assert!(!serialized.contains(forbidden), "leaked {forbidden} in {serialized}");
        }
        assert!(matches!(flags.get("dflash_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("dflash_tree"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("lora_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("state_dir_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("allowed_hosts_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("api_key_required"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("crucible_exact"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("crucible_moe_top_k"), Some(Value::Int(12))));
        assert!(matches!(flags.get("crucible_kv_cache_dtype"), Some(Value::Str(s)) if s == "bf16"));
        assert!(matches!(flags.get("crucible_ablate_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("crucible_nemo_trunk_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("crucible_pd_config_enabled"), Some(Value::Bool(true))));
        assert!(matches!(flags.get("prefill_checkpoint_interval"), Some(Value::Int(4096))));
    }

    #[test]
    fn prefill_checkpoint_interval_cli_validation_and_forwarding() {
        let paged_cases: &[(&str, &str)] = &[
            ("qwen4_moe", r#"{"model_type":"qwen4_moe","hidden_size":2048}"#),
            ("flashnext", r#"{"model_type":"qwen4_exp"}"#),
            ("glm", r#"{"model_type":"glm5_next"}"#),
            ("dsv41", r#"{"model_type":"deepseek_v41","text_config":{"model_type":"deepseek_v41_text"}}"#),
        ];
        for &(tag, cfg) in paged_cases {
            let dir = Scratch::new(&format!("pf-ckpt-{tag}"));
            std::fs::write(dir.0.join("config.json"), cfg).unwrap();
            let ckpt = dir.0.to_string_lossy().into_owned();

            // Valid positive multiple of 64 forwards --prefill-checkpoint-interval 4096 and stays paged.
            let mut spy = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--prefill-checkpoint-interval".into(), "4096".into(),
            ]);
            assert_eq!(main(&mut spy), Flow::Return(0), "{tag} failed: {}", spy.stderr);
            assert!(
                spy.engine_options.windows(2).any(|w| w == ["--prefill-checkpoint-interval", "4096"]),
                "{tag} missing forwarded flag: {:?}",
                spy.engine_options
            );

            // Default (0) omits the flag.
            let mut spy0 = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
            ]);
            assert_eq!(main(&mut spy0), Flow::Return(0), "{tag} default failed: {}", spy0.stderr);
            assert!(!spy0.engine_options.iter().any(|a| a == "--prefill-checkpoint-interval"));

            // Non-64 multiple fails closed.
            let mut spy_bad = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--prefill-checkpoint-interval".into(), "100".into(),
            ]);
            assert_eq!(main(&mut spy_bad), Flow::Exit(2), "{tag} non-64 should fail");

            // CRUCIBLE_EXACT=1 fails closed.
            let mut spy_exact = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--prefill-checkpoint-interval".into(), "4096".into(),
            ])
            .with_env("CRUCIBLE_EXACT", "1");
            assert_eq!(main(&mut spy_exact), Flow::Exit(2), "{tag} CRUCIBLE_EXACT=1 should fail");
            assert!(spy_exact.stderr.contains("CRUCIBLE_EXACT=1"), "{}", spy_exact.stderr);

            // --serial fails closed.
            let mut spy_ser = SpyStartup::new(vec![
                "crucible".into(), ckpt.clone(), "--no-update-check".into(), "--no-vision".into(),
                "--serial".into(), "--prefill-checkpoint-interval".into(), "4096".into(),
            ]);
            assert_eq!(main(&mut spy_ser), Flow::Exit(2), "{tag} --serial should fail");
        }

        // QSA split streams (--short-streams 1) disables unified paged KV and rejects positive interval.
        let qwen_dir = Scratch::new("pf-ckpt-qsa-split");
        std::fs::write(qwen_dir.0.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        let mut spy_split = SpyStartup::new(vec![
            "crucible".into(), qwen_dir.0.to_string_lossy().into_owned(),
            "--no-update-check".into(), "--no-vision".into(),
            "--streams".into(), "2".into(), "--short-streams".into(), "1".into(),
            "--prefill-checkpoint-interval".into(), "4096".into(),
        ]);
        assert_eq!(main(&mut spy_split), Flow::Exit(2), "split QSA should fail");

        // Non-paged families (Inkling 2 Mini, Muse-Glimmer) reject positive interval.
        for &(tag, cfg) in &[
            ("inkling", r#"{"model_type":"inkling2_loop","eos_token_id":200006}"#),
            ("muse", r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#),
        ] {
            let dir = Scratch::new(&format!("pf-ckpt-nonpaged-{tag}"));
            std::fs::write(dir.0.join("config.json"), cfg).unwrap();
            let mut spy_np = SpyStartup::new(vec![
                "crucible".into(), dir.0.to_string_lossy().into_owned(),
                "--no-update-check".into(), "--no-vision".into(),
                "--prefill-checkpoint-interval".into(), "4096".into(),
            ]);
            assert_eq!(main(&mut spy_np), Flow::Exit(2), "{tag} non-paged should fail");
        }
    }
}
