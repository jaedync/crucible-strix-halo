//! Engine ready-event validation, model metadata, and immutable post-ready `EngineConfig`.
use super::{ENGINE_LINE_BYTES_RANGE, LOOKUP_DEPTH, OUTPUT_TIMEOUT_SECONDS, STOP_IDS};
use crate::request::MAX_THINK_MOE_TOP_K;
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::family_policy::SchedFamilyPolicy;
use crate::sched::lines::{self, int_of};
use crate::traits::LoraIdentity;
use crucible_chat::Value;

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
    pub lora: Option<LoraIdentity>,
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
    /// The engine takes `tool_start_closes_thinking` and `think_end_closes_tool`.
    pub thinking_tool_markers_ready: bool,
    pub think_moe_start_ready: bool,
    /// The engine tells apart paused requests with equal tokens by the `slot_generation` of the pause.
    pub pause_id_ready: bool,
    pub router_bias_ready: bool,
    pub route_dump_ready: bool,
    pub has_dflash: bool,
    pub vision_confirmed: bool,
    pub max_spec: i64,
    pub think_moe_top_k_max: i64,
    pub model: ModelInfo,
    pub model_reported: bool,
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
            lora: None,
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
            thinking_tool_markers_ready: false,
            think_moe_start_ready: false,
            pause_id_ready: false,
            router_bias_ready: false,
            route_dump_ready: false,
            has_dflash: false,
            vision_confirmed: false,
            max_spec: 0,
            think_moe_top_k_max: 0,
            model: legacy_model(),
            model_reported: false,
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
    pub fn policy(&self) -> SchedFamilyPolicy {
        SchedFamilyPolicy::from_arch(&self.model.arch)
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

fn ready_lora(ready: &Value) -> SchedResult<Option<LoraIdentity>> {
    let fields = ["lora_sha256", "lora_rank", "lora_registered_modules", "lora_active_modules"];
    let [sha, rank, registered, active] = fields.map(|key| ready.get(key));
    let bad = || SchedError::protocol("The engine did not return valid LoRA metadata.");
    match (sha, rank, registered, active) {
        (None, None, None, None) if ready.get("lora_scale").is_none() => Ok(None),
        (Some(Value::Str(sha)), Some(Value::Int(rank)), Some(Value::Int(registered)), Some(Value::Int(active)))
            if sha.len() == 64
                && sha.bytes().all(|b| b.is_ascii_hexdigit())
                && (1..=256).contains(rank)
                && (1..=i64::from(i32::MAX)).contains(registered)
                && (0..=*registered).contains(active) =>
        {
            let mut sha256 = [0; 32];
            for (i, byte) in sha256.iter_mut().enumerate() {
                *byte = u8::from_str_radix(&sha[2 * i..2 * i + 2], 16).map_err(|_| bad())?;
            }
            let scale = match ready.get("lora_scale") {
                None => 1.0, // Legacy engines have a fixed multiplier.
                Some(Value::Float(f)) => *f,
                Some(Value::Int(n)) => *n as f64,
                _ => return Err(bad()),
            };
            if !scale.is_finite() || scale > 64.0 || scale as f32 <= 0.0 {
                return Err(bad());
            }
            Ok(Some(LoraIdentity {
                sha256, scale: scale as f32, rank: *rank, registered_modules: *registered, active_modules: *active,
            }))
        }
        _ => Err(bad()),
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
    config.lora = ready_lora(ready)?;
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
    config.thinking_tool_markers_ready = int_of(ready.get("thinking_tool_markers")) == Some(1);
    config.think_moe_top_k_max = match ready.get("think_moe_top_k_max") {
        None => 0,
        Some(Value::Int(n)) if (0..=MAX_THINK_MOE_TOP_K).contains(n) => *n,
        _ => return Err(SchedError::protocol("The engine did not return a valid think_moe_top_k_max value.")),
    };
    config.model_reported = ready.get("model").is_some();
    if let Some(model) = ready.get("model") {
        config.model = ready_model(model, &config.stop_ids)?;
    }
    let policy = config.policy();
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
    let max_draft = if policy.packed_row_cap == crate::sched::family_policy::PackedRowCapPolicy::Dfly {
        crate::sched::batch::DFLY_MAX_DRAFT
    } else {
        crate::sched::batch::SPEC_SPAN_MAX as i64
    };
    config.max_spec = match ready.get("max_spec") {
        None => 0,
        Some(Value::Int(n)) if (0..=max_draft).contains(n) => *n,
        _ => return Err(SchedError::protocol("The engine did not return a valid max_spec value.")),
    };
    Ok(())
}
