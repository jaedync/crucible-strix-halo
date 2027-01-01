//! Engine startup, backend/service wiring, startup banner logging, and shutdown cleanup for `cli::run`.
use super::{build_label, listen_url, obj, startup_line, Held, Main, Plan, EXIT_ENGINE_STOPPED};
use crate::cli::api_key;
use crate::cli::defaults::{Field, PyDefaults};
use crate::cli::ip::Ip;
use crate::cli::memory_fit;
use crate::cli::sd_notify::{Notifier, Watchdog, WatchdogOptions};
use crate::cli::startup::{Call, Class, Flow, Raised, Startup, A, R};
use crucible_chat::Value;
use std::sync::Arc;

impl Plan {
    /// Safe scalar and boolean runtime flags for `GET /v1/identity`.
    /// Never emits filesystem paths, API key files, credentials, or raw `allowed_hosts`.
    pub(super) fn identity_flags(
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
        let exact = env_bool("CRUCIBLE_EXACT");
        let env_present = |name: &str| env(name).is_some_and(|v| !v.trim().is_empty());
        let env_i64 = |name: &str| {
            env(name).and_then(|v| v.trim().parse::<i64>().ok()).map(Value::Int).unwrap_or(Value::Null)
        };
        let kv_dtype = env("CRUCIBLE_QSA_KV_QUANT")
            .map(|v| v.trim().to_string())
            .filter(|v| {
                !v.is_empty()
                    && v.len() <= 32
                    && v.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            })
            .map(Value::Str)
            .unwrap_or(Value::Null);
        let mut flags = crate::dict! {
            "serial" => self.serial,
            "ctx" => self.ctx,
            "conversation_cache_mib" => self.conversation_cache_mib,
            "session_replay" => self.session_replay != 0,
            "paged_kv_pool" => self.paged_kv_pool,
            "prefill_checkpoint_interval" => self.prefill_checkpoint_interval,
            "lookup" => self.lookup,
            "mtp_window" => self.mtp_window,
            "packed_op" => self.packed_op.as_str(),
            "prefill_interleave" => self.prefill_interleave,
            "interleave_min_rows" => self.interleave_min_rows,
            "fit" => self.fit.as_str(),
            "default_thinking" => self.default_thinking,
            "thinking_answer_room" => opt_i64(self.room),
            "max_thinking_tokens" => opt_i64(self.max_thinking),
            "min_thinking_tokens" => self.min_thinking,
            "clamp_max_tokens" => self.clamp_max_tokens,
            "stream_tool_calls" => self.stream_tool_calls,
            "end_of_turn_guard" => self.end_of_turn_guard,
            "thinking_loop_guard" => self.thinking_loop_guard,
            "tool_loop_guard" => self.tool_loop_guard,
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
            "system_prompt_enabled" => self.system_prompt.is_some(),
            "dflash_enabled" => has_opt("--dflash"),
            "dflash_tree" => has_opt("--dflash-tree"),
            "dflash_ragged" => has_opt("--dflash-ragged") && !exact,
            "dflash_adaptive" => has_opt("--dflash-adaptive") && !exact,
            "lora_enabled" => has_opt("--lora"),
            "crucible_exact" => exact,
            "crucible_moe_top_k" => env_i64("CRUCIBLE_MOE_TOP_K"),
            "crucible_moe_alpha_norm" => env_bool("CRUCIBLE_MOE_ALPHA_NORM"),
            "crucible_kv_cache_dtype" => kv_dtype,
            "crucible_ple_host" => env_bool("CRUCIBLE_PLE_HOST"),
            "crucible_ablate_enabled" => env_present("CRUCIBLE_ABLATE"),
            "crucible_nemo_trunk_enabled" => env_present("CRUCIBLE_NEMO_TRUNK"),
            "crucible_pd_config_enabled" => env_present("CRUCIBLE_PD_CONFIG"),
        };
        if !self.paged_kv_pool {
            flags.extend(crate::dict! {
                "streams" => self.streams,
                "short_streams" => self.short_streams,
                "short_ctx" => self.short_ctx,
                "slot_resume" => opt_i64(self.slot_resume),
                "slot_checkpoints" => opt_i64(self.slot_checkpoints),
            });
        }
        Value::Dict(flags)
    }
}

fn start_backend<S: Startup>(s: &mut S, p: &Plan, held: &mut Held<S::Obj>) -> R<S::Obj> {
    if p.serial {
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
        return Ok(b);
    }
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
    Ok(b)
}

#[allow(clippy::too_many_arguments)]
fn build_service<S: Startup>(
    s: &mut S,
    p: &Plan,
    backend: &S::Obj,
    tokenizer: &S::Obj,
    defaults: &PyDefaults,
    vision: &Option<S::Obj>,
    capture: &Option<S::Obj>,
    api_gate: &Option<S::Obj>,
) -> R<S::Obj> {
    let defaults_obj = s.server_defaults(defaults)?;
    let hosts = match &p.allowed_hosts {
        None => A::none(),
        Some(list) => A::Tuple(
            list.iter()
                .map(|(h, port)| A::Tuple(vec![A::str(h), port.as_deref().map(A::str).unwrap_or_else(A::none)]))
                .collect(),
        ),
    };
    let mut call = Call::new(vec![A::Obj(backend.clone()), A::Obj(tokenizer.clone()), A::str(&p.model_id)])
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
        .kw("tool_loop_guard", A::bool(p.tool_loop_guard))
        .kw("tool_call_retry", A::bool(p.tool_call_retry))
        .kw("max_requests_per_client", A::int(p.max_requests_per_client))
        .kw("vision", obj(vision))
        .kw("default_mtp_prefix", A::int(p.mtp_window))
        .kw("capture", obj(capture))
        .kw("allowed_hosts", hosts)
        .kw("defaults", A::Obj(defaults_obj))
        .kw("client_request_id_header", A::str(&p.request_id_header))
        .kw("rope_reserve", A::opt_int(p.rope_reserve))
        .kw("rope_word", p.rope_word.as_deref().map(A::str).unwrap_or_else(A::none))
        .kw("api_key", obj(api_gate))
        .kw("lenient_fields", A::bool(p.lenient_fields))
        .kw("extend_tool_tails", A::bool(p.extend_tool_tails));
    if !p.model_aliases.is_empty() {
        call = call.kw("model_aliases", A::strs(&p.model_aliases));
    }
    s.service(call)
}

fn log_startup_banner<S: Startup>(
    m: &mut Main<S>,
    p: &Plan,
    backend: &S::Obj,
    service: &S::Obj,
    defaults: &PyDefaults,
    api_gate_present: bool,
) -> R<()> {
    let root = m.s.root();
    m.say(&startup_line(&root));
    let fit = m.s.backend_fit(backend)?;
    if let Some(f) = &fit {
        let holders = m.s.memory_holders_now(backend)?;
        let line = memory_fit::fit_line_for(f, holders.as_deref(), p.paged_kv_pool);
        m.say(&line);
    }
    let (sessions, context) = m.s.session_facts(backend)?;
    if p.paged_kv_pool {
        let limit = context.or_else(|| fit.as_ref().map(|f| f.context)).unwrap_or(p.ctx);
        m.say(&format!("Shared KV pool. Maximum context: {} tokens per request.", memory_fit::commas(limit)));
    } else if let Some(line) = memory_fit::sessions_line(sessions, context, fit.as_ref()) {
        m.say(&line);
    }
    // The switch changes prompt IDs, so the startup line records it with the address.
    m.say(&format!(
        "Crucible is ready at {} (content special tokens: {})",
        listen_url(p.host, p.port),
        p.content_special_tokens
    ));
    let models = m.s.advertised_models(service)?;
    if !models.is_empty() {
        m.say(&format!("Models: {}", models.join(", ")));
    }
    if p.lenient_fields {
        m.say("Lenient request fields: on (an allow-list of fields is ignored; see docs/OPENAI_CLIENTS.md).");
    }
    if p.system_prompt.is_some() {
        m.say("System prompt file: on (prepended to the first system message of every chat request).");
    }
    if api_gate_present {
        m.say(&format!(
            "API key required for every request but GET /health (key file {}).",
            p.api_key_file.as_deref().unwrap_or("")
        ));
    }
    let host = p.host;
    if p.open_in_container && !api_gate_present {
        m.say(&format!(
            "WARNING: no API key, and {host} listens on every address of the container. A published port on all addresses \
             is an open server: publish only to 127.0.0.1 (-p 127.0.0.1:8790:8790), or use --api-key-file."
        ));
    } else if !api_gate_present && !api_key::is_loopback(host) {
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
    let active = native.sampling_info(p.default_thinking, m.s.backend_vocab(backend)?);
    m.say(&format!("Sampling (thinking {mode}): {}", crate::pyval::dumps_log(&active)));
    let described = defaults.describe_limits();
    if !described.is_empty() {
        m.say(&format!("Request defaults: {described}"));
    }
    Ok(())
}

/// The try block of main(): load the model, start the engine, bind the port and serve.
#[allow(clippy::too_many_arguments)] // one argument per local of the Python try block
pub(super) fn serve<S: Startup>(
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
    if !p.systemd {
        if let Some(banner) = crate::cli::banner::render_for_env(
            m.s.stderr_is_tty(),
            |k| m.s.env_os(k),
            m.s.stderr_columns(),
        ) {
            m.s.write(crate::cli::startup::Stream::Stderr, &banner);
        }
    }
    let tokenizer = m.s.tokenizer(
        Call::new(vec![A::Path(p.checkpoint.clone())])
            .kw("content_special_tokens", A::str(&p.content_special_tokens))
            .kw("conversation_cache_mib", A::int(p.conversation_cache_mib))
            .kw("paged_kv_pool", A::bool(p.paged_kv_pool))
            .kw("system_prompt", p.system_prompt.as_deref().map(A::str).unwrap_or_else(A::none)),
    )?;
    let backend = start_backend(m.s, p, held)?;
    if matches!(defaults.get("output_sampling_preset"), Field::Str(ref preset) if preset != "none")
        && !m.s.backend_output_sampling_ready(&backend)?
    {
        m.say("server error: --output-sampling-preset requires an engine with output_sampling support");
        held.exit_code = 2;
        return Ok(());
    }
    let service = build_service(m.s, p, &backend, &tokenizer, defaults, &vision, &capture, &api_gate)?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    let runtime_flags = p.identity_flags(vision.is_some(), capture.is_some(), api_gate.is_some(), |k| m.s.env(k));
    m.s.set_identity(&service, &p.checkpoint, load_seconds, runtime_flags)?;
    let handler = m.s.handler_for(&service)?;
    let server = m.s.bind_server(p.host, p.port, &handler)?;
    held.server = Some(server.clone());
    m.s.set_attr(&server, "daemon_threads", Value::Bool(true))?;
    log_startup_banner(m, p, &backend, &service, defaults, api_gate.is_some())?;
    let root = m.s.root();
    m.s.update_check(&crate::version::binary_version_from(&root), &build_label(&root), p.no_update_check)?;
    let target = m.s.watch_target(&backend, &server);
    let watchdog = Watchdog::new(notifier.clone(), target, WatchdogOptions::new(p.stall as f64, m.s.log()));
    held.watchdog = Some(watchdog.clone());
    if p.systemd {
        notifier.send("READY=1\nSTATUS=ready");
    }
    if let Err(err) = watchdog.start() {
        if p.systemd {
            notifier.send("STOPPING=1");
        }
        return Err(Raised::native("OSError", format!("cannot start watchdog thread: {err}")));
    }
    m.s.serve_forever(&server)?;
    if watchdog.fatal_exit() {
        held.exit_code = EXIT_ENGINE_STOPPED;
        notifier.send("STOPPING=1");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_and_cleanup<S: Startup>(
    m: &mut Main<S>,
    plan: &Plan,
    defaults: &PyDefaults,
    vision: Option<S::Obj>,
    capture: Option<S::Obj>,
    api_gate: Option<S::Obj>,
    notifier: &Arc<Notifier>,
    old_handlers: &S::Obj,
) -> Result<Flow, Flow> {
    let mut held = Held { backend: None, server: None, watchdog: None, exit_code: 0 };
    let result = serve(m, plan, defaults, vision, capture.clone(), api_gate, notifier, &mut held);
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
    let server_closed = match &held.server {
        Some(server) => m.s.server_close(server),
        None => Ok(()),
    };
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
    if let Err(e) = server_closed {
        return Ok(Flow::Raise(e));
    }
    if let Err(e) = capture_closed {
        return Ok(Flow::Raise(e));
    }
    // The engine has exited: a caller in the same process (a test) gets its own handlers back.
    if let Err(e) = m.s.restore_stop(old_handlers) {
        return Ok(Flow::Raise(e));
    }
    if flow.is_none() {
        flow = Some(Flow::Return(held.exit_code));
    }
    Ok(flow.unwrap_or(Flow::Return(0)))
}
