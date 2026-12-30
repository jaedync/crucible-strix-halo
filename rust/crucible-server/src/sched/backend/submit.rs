//! Job submission options, phase delimiter resolution, and `build_job` payload construction.
use super::config::EngineConfig;
use super::shared::Shared;
use super::{ENGINE_LINE_BYTES, GLM5NEXT_MARKER_IDS, LINE_WRAPPER_BYTES, LOOKUP_MIN};
use crate::error::ApiError;
use crate::request::{OutputSampling, Request};
use crate::sched::batch::{as_id, id_value};
use crate::sched::error::{SchedError, SchedResult};
use crate::sched::job::{JobParts, PixelFiles, SchedJob};
use crate::sched::lines::{self, int_of};
use crate::sched::payload::{self, Payload, Thought};
use crate::structured::implicit::is_implicit;
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use std::sync::Arc;

/// The keyword arguments of submit (and the options dict of the HTTP layer).
#[derive(Clone, Default)]
pub struct SubmitOptions {
    pub cache_prefix_tokens: Option<Value>,
    pub shared_prefix_tokens: Option<Value>,
    pub cache_breakpoints: Option<Value>,
    pub cache_breakpoint_s: Option<f64>,
    pub log_turn: bool,
    pub crucible_confidence: bool,
    pub image_offsets: Vec<Value>,
    pub after: Option<Arc<SchedJob>>,
    /// The leader of the n > 1 request whose sibling this job is.
    pub fork_of: Option<Arc<SchedJob>>,
    pub think_cap: Option<i64>,
    pub client_request_id: Option<Value>,
    /// The ID that Backend::reserve_request_id gave for this request. Its first job only.
    pub request_id: Option<u64>,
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
            cache_breakpoint_s: crate::pyval::as_f64(options.get("cache_breakpoint_s")),
            log_turn: options.get("log_turn").is_none_or(Value::truthy),
            crucible_confidence: matches!(options.get("crucible_confidence"), Some(Value::Bool(true))),
            image_offsets: options
                .get("image_offsets")
                .and_then(Value::as_list)
                .map(<[Value]>::to_vec)
                .unwrap_or_default(),
            after: None,
            fork_of: None,
            think_cap: int_of(options.get("think_cap")),
            client_request_id: some("client_request_id"),
            request_id: as_id(options.get("request_id")),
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
/// The token that ends the thought is the first row with native routing. A tool tag before it is text, except in a family
/// where a call ends the thought (thinking_tool_markers).
fn resume_phases(
    request: &Request,
    phase_prompt: Option<i64>,
    ids: &[i64],
    thinking: bool,
    end: i64,
    config: &EngineConfig,
    policy: &mut Dict,
) -> Result<(), ApiError> {
    let Some(prompt) = phase_prompt else { return Ok(()) };
    let Some(generated) = usize::try_from(prompt).ok().and_then(|n| ids.get(n..)) else {
        return Err(ApiError::new("The original prompt exceeds the continuation length."));
    };
    let (mut in_tool, mut output) = (false, generated);
    let many_thoughts = config.policy().think_open_from_model;
    let always_thinks = config.markers == GLM5NEXT_MARKER_IDS;
    if crate::response::should_split_thinking(request.is_chat(), request.enable_thinking, always_thinks) {
        let start = optional_think_start(config, &ids[..prompt as usize]);
        match payload::replay_thought(policy, generated, start, end) {
            Thought::Open { matched } if thinking => payload::set_tool_match(policy, matched, config.tool_match_ready),
            Thought::Ended { index, in_tool: call, output: tail } if !thinking => {
                if request.think_moe_top_k.is_some() || config.router_bias_ready {
                    policy.insert("think_moe_end".into(), Value::Int(prompt + index as i64));
                }
                (in_tool, output) = (call, tail);
            }
            _ => {}
        }
        // Tool markers in a later thought are reasoning too. The route boundary stays at the end of the first thought.
        if many_thoughts {
            if let Some(last) = generated.iter().rposition(|&token| token == end) {
                (in_tool, output) = (false, &generated[last + 1..]);
            }
        }
    }
    if !thinking {
        payload::resume_after_thought(policy, in_tool, output, config.tool_match_ready);
    }
    Ok(())
}

/// Tell the engine how the reply parser of the family reads tool markers in a thought. The loop penalty and the routing
/// of the thought then end where its text ends.
fn thinking_tool_markers(
    config: &EngineConfig,
    request: &Request,
    options: &SubmitOptions,
    end: Option<i64>,
    policy: &mut Dict,
) {
    let family = config.policy();
    let start_closes = family.tool_start_closes_thinking && request.offers_tools();
    let end_closes = family.think_end_closes_tool && policy.contains_key("tool_sampling");
    let Some(end) = end.filter(|_| config.thinking_tool_markers_ready && (start_closes || end_closes)) else { return };
    // With tool_sampling, both delimiters are already in the request.
    let sent = payload::tool_delimiter(policy, "tool_start");
    let many = options.tool_start_ids.clone().flatten().filter(|_| config.tool_sampling_multi_ready);
    let start = sent
        .clone()
        .or(many)
        .or_else(|| resolve_marker(config, options.tool_start_id, 1).map(|id| vec![id]))
        .filter(|ids| (1..=MAX_TOOL_DELIMITER_TOKENS).contains(&ids.len()))
        .filter(|ids| ids.iter().all(|id| (0..config.model.vocab).contains(id) && *id != end));
    let Some(start) = start else { return };
    if sent.is_none() {
        match start[..] {
            [id] => policy.insert("tool_start_id".into(), Value::Int(id)),
            _ => policy.insert("tool_start_ids".into(), crate::pyval::ints(&start)),
        };
    }
    for (key, on) in [("tool_start_closes_thinking", start_closes), ("think_end_closes_tool", end_closes)] {
        if on {
            policy.insert(key.into(), Value::Int(1));
        }
    }
}

type ToolSeqPair = (Vec<i64>, Vec<i64>);
type PhaseDelimiters = ([i64; 3], Option<ToolSeqPair>);

fn resolve_marker(config: &EngineConfig, explicit: Option<Option<i64>>, index: usize) -> Option<i64> {
    explicit.unwrap_or(Some(config.markers[index])).filter(|id| (0..config.model.vocab).contains(id))
}

fn apply_tool_sampling_phase(
    config: &EngineConfig,
    tool: &OutputSampling,
    options: &SubmitOptions,
    end: Option<i64>,
    markers: &mut [i64; 3],
    policy: &mut Dict,
) -> Result<Option<ToolSeqPair>, ApiError> {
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
    let single_explicit = options.tool_start_id.flatten().is_some() || options.tool_end_id.flatten().is_some();
    if single_explicit && multi_requested {
        return Err(ApiError::param(
            "Specify either single-token or multi-token tool delimiters, not both.",
            "tool_sampling",
        )
        .with_code("tool_sampling_unsupported"));
    }
    let single_ids = resolve_marker(config, options.tool_start_id, 1).zip(resolve_marker(config, options.tool_end_id, 2));
    if let Some((start, stop)) = single_ids.filter(|(a, b)| !multi_requested && a != b && Some(*a) != end) {
        markers[1] = start;
        markers[2] = stop;
        policy.insert("tool_sampling".into(), tool.to_value());
        policy.insert("tool_start_id".into(), Value::Int(start));
        policy.insert("tool_end_id".into(), Value::Int(stop));
        return Ok(None);
    }
    if multi_requested {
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
        return Ok(Some((start_seq, end_seq)));
    }
    Err(ApiError::param(
        "tool_sampling requires distinct single-token tool delimiters in the model vocabulary.",
        "tool_sampling",
    )
    .with_code("tool_sampling_unsupported"))
}

fn apply_think_moe_phase(
    config: &EngineConfig,
    request: &Request,
    k: i64,
    policy: &mut Dict,
) -> Result<(), ApiError> {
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
    Ok(())
}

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
    let end = resolve_marker(config, options.think_end_id, 0);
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
        tool_seqs = apply_tool_sampling_phase(config, tool, options, end, &mut markers, policy)?;
    }
    if let Some(k) = request.think_moe_top_k {
        apply_think_moe_phase(config, request, k, policy)?;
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
    thinking_tool_markers(config, request, options, end, policy);
    resume_phases(request, effective_phase_prompt, ids, thinking, markers[0], config, policy)?;
    if !thinking {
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

fn validate_job_bounds(config: &EngineConfig, ids: &[i64], request: &Request) -> SchedResult<()> {
    if !request.images.is_empty()
        && !config.vision_confirmed
        && config.policy().family.caps().vision_template == crate::cli::family::VisionTemplate::MuseGlimmer
    {
        return Err(SchedError::Api(ApiError::param(
            "Start Muse-Glimmer with --vision and at least one batch stream to send images.",
            "messages",
        )));
    }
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
    Ok(())
}

fn build_policy_dict(config: &EngineConfig, request: &Request, options: &SubmitOptions, speculates: bool) -> Dict {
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
    policy
}

fn attach_request_images(
    shared: &Shared,
    request: &Request,
    options: &SubmitOptions,
    policy: &mut Dict,
) -> SchedResult<Option<Box<dyn PixelFiles>>> {
    if request.images.is_empty() {
        return Ok(None);
    }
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
    Ok(Some(files))
}

fn build_scoring_dict(config: &EngineConfig, request: &Request, options: &SubmitOptions) -> SchedResult<Dict> {
    let mut scoring = Dict::new();
    if request.top_logprobs != 0 {
        scoring.insert("top_logprobs".into(), Value::Int(request.top_logprobs));
    }
    let served = config.constraint_ready || !request.constraint.as_ref().is_some_and(is_implicit);
    let constraint = if served && request.constraint.as_ref().is_some_and(Value::truthy) {
        crate::sched::constraint::engine_constraint(request)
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
    Ok(scoring)
}

struct TurnFlags {
    speculates: bool,
    think_open: bool,
    bounded: bool,
}

fn build_turn_dict(
    shared: &Shared,
    config: &EngineConfig,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
    payload: &Payload,
    flags: TurnFlags,
) -> Dict {
    let mut turn = lines::new_turn_at(options.request_id.map_or(Value::Null, id_value), shared.clock.now());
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
    if let Some(seconds) = options.cache_breakpoint_s {
        turn.insert("cache_breakpoint_s".into(), Value::Float(seconds));
    }
    turn.insert("speculative".into(), Value::Bool(flags.speculates));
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
    turn.insert("think_open".into(), Value::Bool(flags.think_open));
    if flags.think_open && request.phase_prompt.is_none() {
        if let Some(start) = optional_think_start(config, ids) {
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
    if clamped_from != 0 && !flags.bounded {
        turn.insert("rope_cap".into(), Value::Int(request.max_tokens));
    }
    turn
}

/// server/backend.py: EngineBackend.submit up to the queue: the checks, the engine payload and the job.
pub fn build_job(
    shared: &Shared,
    ids: &[i64],
    request: &Request,
    options: &SubmitOptions,
) -> SchedResult<Arc<SchedJob>> {
    let config = shared.config().clone();
    validate_job_bounds(&config, ids, request)?;
    let speculates = request.spec != 0 && request.max_tokens > 1;
    let mut policy = build_policy_dict(&config, request, options, speculates);
    let think_open = request.in_thinking.unwrap_or_else(|| {
        options.after.is_none() && crate::response::opens_thinking(request, config.markers == GLM5NEXT_MARKER_IDS)
    });
    let (markers, tool_seqs) = phase_fields(&config, request, options, ids, think_open, &mut policy)?;
    let pixels = attach_request_images(shared, request, options, &mut policy)?;
    let result = (|| {
        let scoring = build_scoring_dict(&config, request, options)?;
        let bounded =
            config.bounds_think_cap && options.think_cap.is_some_and(|cap| 0 < cap && cap < request.max_tokens);
        let stop_ids: &[i64] = if request.ignore_eos { &[] } else { &config.stop_ids };
        let mut payload = crate::dict! {
            "max_tokens" => if bounded { options.think_cap.unwrap_or(request.max_tokens) } else { request.max_tokens },
            "spec" => request.spec,
            "stop_ids" => crate::pyval::ints(stop_ids),
            "temperature" => request.temperature, "top_k" => request.top_k, "top_p" => request.top_p,
            "min_p" => request.min_p, "seed" => request.seed, "cache_control" => &request.cache_control,
            "cache_prefix_tokens" => options.cache_prefix_tokens.clone().unwrap_or(Value::Int(0)),
        };
        if let Some(cap) = options.think_cap.filter(|cap| config.append_op && !bounded && (1..request.max_tokens).contains(cap)) {
            payload.insert("pause_at".into(), Value::Int(cap));
        }
        if options.crucible_confidence {
            payload.insert("crucible_confidence".into(), Value::Int(1));
            if request.think_moe_top_k.is_some() && !config.think_moe_start_ready {
                let boundary = request.phase_prompt.unwrap_or(ids.len() as i64);
                payload.insert("think_moe_start".into(), Value::Int(boundary));
            }
        }
        payload.extend(policy);
        payload.extend(scoring);
        payload.extend(engine_penalties(request));
        let (payload, size) = Payload::prepare(payload, ids);
        let limit = config.engine_line_bytes.unwrap_or(ENGINE_LINE_BYTES);
        if size > limit.saturating_sub(LINE_WRAPPER_BYTES).max(0) as usize {
            return Err(SchedError::Api(
                ApiError::status("The request is too large for the engine. Send a shorter prompt.", 413)
                    .with_code("line_too_large"),
            ));
        }
        let turn = build_turn_dict(
            shared,
            &config,
            ids,
            request,
            options,
            &payload,
            TurnFlags { speculates, think_open, bounded },
        );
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
    let implicit = request.constraint.as_ref().is_some_and(is_implicit) && payload.fields.contains_key("constraint");
    let job = SchedJob::with_prompt(
        JobParts {
            implicit_constraint: implicit,
            payload: payload.fields,
            capacity: config.event_capacity,
            turn,
            after: options.after.clone(),
            pixels,
            think_cap: options.think_cap,
            bounded_at: if bounded { options.think_cap } else { None },
            markers,
            muse_chat: request.kind == "chat" && shared.muse_pieces.get().is_some(),
            tool_seqs,
            native_think_prefill: config.think_moe_start_ready,
            fork_of: options.fork_of.as_ref().map(Arc::downgrade),
            request_id: options.request_id,
        },
        payload.prompt,
    );
    Ok(job)
}
