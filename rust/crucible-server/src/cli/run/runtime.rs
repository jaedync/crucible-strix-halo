//! Vision settings, non-NemoChonk UMA fit, engine CLI options, HTTP/auth setup, and process env for `cli::run`.
use super::config::{MemoryLayout, ModeSettings, SidecarFlags};
use super::{
    conversation_cache_notice, ngram_notice_for_family, py_g, resolve_client_request_id_header, resolve_model_id,
    Family, Main,
};
use crate::cli::api_key::{self, EXIT_BAD_KEY_FILE};
use crate::cli::argparse::Arg;
use crate::cli::family::{FamilyId, VisionTemplate};
use crate::cli::formats;
use crate::cli::ip::Ip;
use crate::cli::options::{self, Args};
use crate::cli::startup::{Call, Flow, Startup, A};
use crate::cli::uma_fit::{self, Dsv41ExpertStream};
use crate::rope::{self, ROPE_ENV};
use std::path::Path;

pub(super) struct VisionAndBody<O> {
    pub vision_on: bool,
    pub vision: Option<O>,
    pub max_body_mib: i64,
}

pub(super) struct HttpAuth<O> {
    pub allowed_hosts: Option<crate::hosts::Allowed>,
    pub request_id_header: String,
    pub lenient_fields: bool,
    pub port: i64,
    pub model_id: String,
    pub model_name: String,
    pub model_aliases: Vec<String>,
    pub api_key_file: Option<String>,
    pub host: Ip,
    pub open_in_container: bool,
    pub api_gate: Option<O>,
}

pub(super) struct PreparedProcess<O> {
    pub old_handlers: O,
    pub capture: Option<O>,
}

#[allow(clippy::too_many_arguments)]
fn check_non_nano_uma_fit<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    checkpoint: &str,
    family: &Family,
    vision_mode: options::VisionMode,
    vision_on: &mut bool,
    mode: &ModeSettings,
    mem: &MemoryLayout,
    expert_stream: Option<&Dsv41ExpertStream>,
    kv_min_segments: u64,
) -> Result<(), Flow> {
    // A missing host memory probe disables sizing, not adapter validation.
    let lora = args.str("lora")
        .map(|path| uma_fit::lora::inspect(&m.fs(&path), family.model, 1.0))
        .transpose()
        .map_err(|msg| m.error(&msg))?;
    let Some(host) = m.s.host_memory() else { return Ok(()) };
    let ckpt_path = m.fs(checkpoint);
    let kv_dtype = args.str("kv_cache_dtype");
    let mut moe_base = crate::cli::moe_fit::MoeFit::resolve(
        args.int("moe_top_k"),
        mem.prefill,
        args.str("dflash").is_some(),
    )
    .with_tree(args.flag("dflash_tree"));
    moe_base.lora = lora;
    moe_base.serial = mode.serial;
    moe_base.hy4flash = family.hy4flash;
    if family.model.uma_policy().sizing == crate::cli::family::UmaSizing::MuseGlimmer {
        crate::cli::muse_fit::validate_prefill(moe_base.prefill).map_err(|msg| m.error(&msg))?;
        if let Some(path) = args.str("dflash") {
            moe_base.muse = Some(crate::cli::muse_fit::Draft::inspect(&m.fs(&path), moe_base.dflash_tree)
                .map_err(|msg| m.error(&msg))?);
        }
    }
    let ple_host_active = m.s.env("CRUCIBLE_PLE_HOST").as_deref() == Some("1");
    let draft_overlay_path = args.str("draft_overlay").map(|p| m.fs(&p));
    let check = uma_fit::ServeVisionCheck {
        checkpoint: &ckpt_path,
        host: &host,
        mtp_window: mode.mtp_window,
        kv_cache_dtype: kv_dtype.as_deref(),
        moe_base,
        ple_host_active,
        static_backend: mode.static_backend,
        streams: if mode.serial { 1 } else { mem.streams.unwrap_or(1) },
        ctx: mem.ctx,
        short_streams: if mode.serial { 0 } else { mem.short_streams },
        short_ctx: if mode.serial { 0 } else { mem.short_ctx },
        cache_mib: mem.conversation_cache_mib,
        reserve_override_mib: mem.uma_reserve_override,
        kv_min_segments,
        expert_stream,
        draft_overlay: draft_overlay_path.as_deref(),
    };
    if *vision_on {
        let vision_required = vision_mode == options::VisionMode::On || options::vision_required_by_flags(args);
        match uma_fit::check_serve_vision_uma(&check) {
            uma_fit::VisionUmaOutcome::Fit => {}
            uma_fit::VisionUmaOutcome::DegradeToText(msg) => {
                if vision_required {
                    return Err(m.error(&msg));
                }
                *vision_on = false;
                m.say(formats::VISION_DEGRADED_NOTE);
            }
            uma_fit::VisionUmaOutcome::Refuse(msg) => return Err(m.error(&msg)),
        }
    } else {
        match uma_fit::check_serve_text_uma(&check) {
            uma_fit::VisionUmaOutcome::Fit => {}
            uma_fit::VisionUmaOutcome::Refuse(msg) | uma_fit::VisionUmaOutcome::DegradeToText(msg) => {
                return Err(m.error(&msg));
            }
        }
    }
    Ok(())
}

fn build_vision_settings<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    checkpoint: &str,
    ctx: i64,
    max_pixels: Option<i64>,
) -> Result<S::Obj, Flow> {
    let template = family.model.caps().vision_template;
    let family_pixels = match template {
        VisionTemplate::DeepseekV41 => formats::deepseekv41_config(&m.fs(checkpoint))
            .map_or(crate::vision::DEEPSEEKV41_VISION, |c| c.vision_family())
            .max_pixels,
        VisionTemplate::NemoChonk | VisionTemplate::Glm5Next | VisionTemplate::MuseGlimmer => {
            template.vision_family().max_pixels
        }
        VisionTemplate::Hy4 => formats::HY4_MAX_PIXELS,
        VisionTemplate::Qwen | VisionTemplate::FlashNext | VisionTemplate::None => formats::QWEN_MAX_PIXELS,
    };
    // The image tokens of one request must fit the context (review F2: no aggregate pixel cap otherwise).
    let max_tokens = match template {
        VisionTemplate::MuseGlimmer => ctx.min(crate::vision::MUSE_MAX_PROMPT_PATCHES),
        _ => ctx,
    };
    let mut call = Call::new(vec![])
        .kw("max_image_tokens", A::int(max_tokens))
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
    if template == VisionTemplate::DeepseekV41 {
        call = call.kw("checkpoint", A::str(checkpoint));
    }
    m.s.vision_settings(call, template.name()).map_err(Flow::Raise)
}

pub(super) fn resolve_vision_and_uma_fit<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    mem: &MemoryLayout,
    expert_stream: Option<&Dsv41ExpertStream>,
    kv_min_segments: u64,
) -> Result<VisionAndBody<S::Obj>, Flow> {
    let checkpoint = args.str("checkpoint").unwrap_or_default();
    let vision_mode = options::VisionMode::from_args(args);
    let mut vision_on = match vision_mode {
        options::VisionMode::On => true,
        options::VisionMode::Off => false,
        options::VisionMode::Auto => family.model.caps().vision_template.auto_vision(&m.fs(&checkpoint)),
    };
    if vision_on {
        if family.model.caps().vision_template == VisionTemplate::MuseGlimmer && mode.serial {
            return Err(m.error("Muse-Glimmer image input requires batch mode. Use --streams 1 or more."));
        }
        // The Flash layout check already read the tower file.
        let fault = if args.str("vision_tower").is_some() { Ok(None) } else { m.s.tower_fault(&checkpoint) };
        match fault {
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
        check_non_nano_uma_fit(
            m,
            args,
            &checkpoint,
            family,
            vision_mode,
            &mut vision_on,
            mode,
            mem,
            expert_stream,
            kv_min_segments,
        )?;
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
    let vision = if vision_on {
        Some(build_vision_settings(m, args, family, &checkpoint, mem.ctx, max_pixels)?)
    } else {
        None
    };
    let body_high = if vision_on { formats::VISION_BODY_MIB_MAX } else { 64 };
    let max_body = args.int("max_body_mib");
    if max_body.is_some_and(|b| !(1..=body_high).contains(&b)) {
        let tail = if vision_on { "" } else { " without --vision" };
        return Err(m.error(&format!("--max-body-mib must be in [1,{body_high}]{tail}")));
    }
    // Default body limit: 256 MiB when vision is active, or at least 16 MiB for text-only agentic payloads.
    let body_floor = if vision_on { formats::VISION_BODY_MIB } else { formats::TEXT_BODY_MIB_FLOOR };
    let max_body_mib = max_body.unwrap_or_else(|| body_high.min(body_floor.max(formats::context_body_mib(mem.ctx))));
    Ok(VisionAndBody { vision_on, vision, max_body_mib })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_engine_options<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    mem: &MemoryLayout,
    vision_on: bool,
    kv_controls: (Option<f64>, Option<f64>, u64),
    prefill_checkpoint_interval: i64,
    expert_fingerprint: Option<&str>,
) -> Result<Vec<String>, Flow> {
    let caps = family.model.caps();
    let (kv_idle_seconds, kv_cold_seconds, kv_min_segments) = kv_controls;
    let mut engine_options: Vec<String> = if vision_on { vec!["--vision".into(), "1".into()] } else { vec![] };
    if let Some(path) = args.str("pd_config") {
        if mode.serial {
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
    if let Some(h) = mem.host_reserve {
        engine_options.extend(["--host-reserve-mib".into(), h.to_string()]);
    }
    if let Some(a) = mem.admission.filter(|_| caps.accepts_admission_reserve_mib) {
        engine_options.extend(["--admission-reserve-mib".into(), a.to_string()]);
    }
    if let Some(b) = args.str("draft_blocks") {
        engine_options.extend(["--draft-blocks".into(), b]);
    }
    if let Some(d) = args.str("dflash") {
        engine_options.extend(["--dflash".into(), d]);
        if args.flag("dflash_tree") {
            engine_options.push("--dflash-tree".into());
        } else if args.flag("dflash_adaptive") {
            engine_options.push("--dflash-adaptive".into());
        }
    }
    if let Some(l) = args.str("lora") {
        engine_options.extend(["--lora".into(), l]);
        if caps.uses_nano_lora() {
            let scale = args.get("lora_scale").float().unwrap_or(1.0) as f32;
            engine_options.extend(["--lora-scale".into(), scale.to_string()]);
        }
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
    if let Some(fp) = expert_fingerprint {
        engine_options.extend(["--dsv41-expert-fingerprint".into(), fp.to_string()]);
    }
    if mode.serial && caps.serial_sends_mtp_prefix {
        engine_options.extend(["--mtp-prefix".into(), mode.mtp_window.to_string()]);
    }
    engine_options.extend(family.hy4_engine_options.iter().cloned());
    Ok(engine_options)
}

pub(super) fn resolve_http_and_auth<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
) -> Result<HttpAuth<S::Obj>, Flow> {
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
    if api_key_file.is_none() && allowed_hosts.is_none() {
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
                return Err(Flow::Return(EXIT_BAD_KEY_FILE));
            }
        }
    }
    Ok(HttpAuth {
        allowed_hosts,
        request_id_header,
        lenient_fields,
        port,
        model_id,
        model_name,
        model_aliases,
        api_key_file,
        host,
        open_in_container,
        api_gate,
    })
}

fn apply_engine_env_vars<S: Startup>(m: &mut Main<S>, args: &Args, family: &Family, ctx: i64) -> Result<(), Flow> {
    m.s.set_log_engine_text(args.flag("log_engine_errors")).map_err(Flow::Raise)?;
    // --ctx above 262,144 alone turns YaRN on. The engine reads the word.
    let native = family.native_positions;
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
    Ok(())
}

pub(super) fn apply_env_and_startup_notices<S: Startup>(
    m: &mut Main<S>,
    args: &Args,
    family: &Family,
    mode: &ModeSettings,
    mem: &MemoryLayout,
    sidecars: &SidecarFlags,
) -> Result<PreparedProcess<S::Obj>, Flow> {
    let caps = family.model.caps();
    apply_engine_env_vars(m, args, family, mem.ctx)?;
    // REPORT C #8: the first SIGTERM or SIGINT starts the stop; later ones are ignored.
    let old_handlers = m.s.install_stop().map_err(Flow::Raise)?;
    let mut capture = None;
    if let Some(dir) = &sidecars.draft_capture {
        let call = Call::new(vec![A::Path(dir.clone())])
            .kw("mode", A::str(&sidecars.capture_mode))
            .kw("max_bytes", A::int(sidecars.max_gib.filter(|g| *g != 0).unwrap_or(8) << 30))
            .kw("draft_stats", A::bool(sidecars.draft_stats));
        match m.s.draft_capture(call) {
            Ok(c) => capture = Some(c),
            Err(e) if e.capture_error => {
                m.say(&format!("draft capture: {}", e.text));
                return Err(Flow::Return(2));
            }
            Err(e) => return Err(Flow::Raise(e)),
        }
        let mode_text = m.s.capture_mode(capture.as_ref().expect("made")).map_err(Flow::Raise)?;
        m.say(&format!(
            "draft capture: {mode_text} mode{}",
            if sidecars.draft_stats { ", per-token draft stats on" } else { "" }
        ));
    }
    if mem.per_day == Some(options::UNLIMITED_WRITE_GIB) {
        m.say("Warning: SSD daily write protection is disabled. Writes to --state-dir have no daily limit.");
    }
    // The paged pool can reuse prefixes without host snapshots; cacheless families never use a host cache.
    if caps.supports_conversation_cache && !mode.paged_pool {
        if let Some(notice) = conversation_cache_notice(mem.conversation_cache_mib) {
            m.say(&notice);
        }
    }
    if let Some(notice) = ngram_notice_for_family(m.s.env("CRUCIBLE_PLE_HOST").as_deref(), !caps.has_ple_table) {
        m.say(notice);
    }
    mode.notifier.send("STATUS=loading the model");
    if mode.systemd {
        if let Some(w) = mode.notifier.watchdog_seconds.filter(|w| *w != 0.0) {
            if mode.stall as f64 + w > 90.0 {
                m.say(&format!(
                    "WARNING: stall {} s + WatchdogSec {} s is more than 90 s: a hung engine is found later than the target.",
                    mode.stall,
                    py_g(w)
                ));
            }
        }
    }
    Ok(PreparedProcess { old_handlers, capture })
}
