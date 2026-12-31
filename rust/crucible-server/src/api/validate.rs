//! validate_with_recipe: the checks of one chat or completion body. The first fault of a body decides its error, so the
//! order of the steps is part of the API.
use super::*;
use crate::modifiers::Modifiers;
use crate::request::MAX_THINK_MOE_TOP_K;
use crate::{ablation, looped};
use crucible_chat::exact_cache::{list_bytes, ExactCache};
use crucible_chat::tools::hy4;
use std::convert::Infallible;
use std::sync::Arc;

pub(crate) fn validate_with_recipe(
    body: &Value,
    kind: &str,
    o: &ValidateOptions,
    available: Option<&crate::canon::Recipe>,
) -> Result<(Request, Vec<String>), ApiError> {
    let Value::Dict(body) = body else {
        return Err(ApiError::new("The request must be a JSON object."));
    };
    check_field_names(body, kind)?;
    check_client_metadata(body)?;
    let (requested_name, mode) = crate::modifiers::resolve(body, o)?;
    let recipe = if mode.canon || mode.pro.is_some() {
        Some(available.ok_or_else(|| ApiError::param("This model has no verified prime recipe.", "model"))?)
    } else {
        None
    };
    let mut rules = mode.rules(body);
    let mut controls = sampling::generation_controls(body, recipe, &mut rules)?;
    if o.call_form.as_deref() == Some(hy4::FAMILY) {
        hy4_effort_alias(&mut controls);
        if let Some(Value::Dict(kwargs)) = controls.get_mut("chat_template_kwargs") {
            hy4_effort_alias(kwargs);
        }
    }
    let input = Input { body, controls: &controls, o, nemochonk: o.call_form.as_deref() == Some("nemochonk") };

    let mut r = Request::new(kind, requested_name, 0, 0);
    let penalties = input.explicit_penalties()?;
    r.stop = crate::stop::validate_stop_with_max(body.get("stop"), o.max_stop_sequences)?;
    r.ignore_eos = boolean(controls.get("ignore_eos").or(Some(&Value::Bool(false))), "ignore_eos")?;
    r.ablate = ablation_mode(body, &mode, o)?;
    r.loop_passes = loop_passes(body, &mode, o)?;
    input.read_thinking(&mut r, mode.pro.is_some())?;
    let defaults = o.defaults.for_mode(r.enable_thinking);
    input.read_sampling(&mut r, defaults, penalties)?;
    r.crucible_metrics = boolean(Some(get_or(body, "crucible_metrics", &Value::Bool(false))), "crucible_metrics")?;
    r.cache_control = cache_control(body)?;
    let choices = input.choice_count()?;
    (r.max_tokens, r.max_tokens_all) = input.token_limit(&defaults.max_tokens)?;
    input.read_drafting(&mut r, defaults)?;
    r.stream = boolean(input.optional("stream").or(Some(&Value::Bool(false))), "stream")?;
    r.thinking_budget = input.thinking_limit()?;
    r.return_token_ids = boolean(Some(get_or(body, "return_token_ids", &Value::Bool(false))), "return_token_ids")?;
    r.include_usage = include_usage(body)?;
    if r.is_chat() {
        input.read_chat(&mut r)?;
    } else {
        r.prompt = completion_prompt(body, o.vocab)?;
    }
    if o.defaults.refuses_logprobs && asks_scores(body) {
        return Err(ApiError::param("This model does not support logprobs.", "logprobs"));
    }
    r.top_logprobs = scoring_count(body, kind, r.max_tokens, r.temperature, r.stream)?;
    r.constraint = input.constraint(&r)?;
    if !r.is_chat() {
        refuse_chat_controls(&controls, recipe)?;
    }
    input.read_think_moe(&mut r)?;
    if r.constraint.is_some() && r.top_logprobs != 0 {
        return Err(ApiError::param("logprobs is not supported with structured output.", "logprobs"));
    }
    if r.constraint.is_some() && r.ignore_eos {
        return Err(ApiError::param("ignore_eos is not supported with structured output.", "ignore_eos"));
    }
    if mode.pro.is_some() {
        crate::pro::recipe::validate(&r, choices)?;
    }
    if choices > 1 {
        r.choice_seeds = choice_seeds(r.seed, choices, controls.contains_key("seed"));
    }
    r.render_tools = input.render_tools(&r.tools);
    resolve_phase_sampling(&mut r, &controls, o)?;
    Ok((r, rules))
}

/// A copy of the list, shared with the earlier requests that had an equal list.
fn shared_list(items: &[Value]) -> Arc<Vec<Value>> {
    static LISTS: ExactCache<Vec<Value>> = ExactCache::new();
    let copy = || Ok::<_, Infallible>(items.to_vec());
    LISTS.get_or_compute("", &[items], |list| list_bytes(list), copy).unwrap_or_else(|never| match never {})
}

/// Normalize the native word before the shared checks compare the two effort fields and select sampling defaults.
fn hy4_effort_alias(fields: &mut Dict) {
    if let Some(Value::Str(word)) = fields.get_mut("reasoning_effort") {
        if word == "no_think" {
            *word = "off".into();
        }
    }
}

fn check_field_names(body: &Dict, kind: &str) -> Result<(), ApiError> {
    let refused = |k: &&String| !is_request_field(k) || (kind != "chat" && *k == "client_metadata");
    // Python's str order (a lone surrogate)
    let first = body.keys().filter(refused).min_by(|a, b| crucible_chat::surrogates::py_cmp(a, b));
    match first {
        None => Ok(()),
        Some(field) => Err(ApiError::param(
            format!("{field} is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling."),
            field,
        )),
    }
}

/// True when the body or the model name asks for the ablated model.
fn ablation_mode(body: &Dict, mode: &Modifiers, o: &ValidateOptions) -> Result<bool, ApiError> {
    let mut ablate = mode.ablate;
    if body.contains_key(ablation::REQUEST_FIELD) {
        let ablated = boolean(body.get(ablation::REQUEST_FIELD), ablation::REQUEST_FIELD)?;
        if ablate && !ablated {
            return Err(ApiError::param(
                format!("{} false and the ablated model name disagree. Use one mode.", ablation::REQUEST_FIELD),
                ablation::REQUEST_FIELD,
            ));
        }
        ablate = ablate || ablated;
    }
    if ablate && !o.ablate_available {
        return Err(ApiError::param(ablation::NO_REQUEST_MODE, "model"));
    }
    Ok(ablate)
}

/// The loop passes of the body and the model name. 0: no loop.
fn loop_passes(body: &Dict, mode: &Modifiers, o: &ValidateOptions) -> Result<i64, ApiError> {
    let flag = if body.contains_key(looped::REQUEST_FIELD) {
        Some(boolean(body.get(looped::REQUEST_FIELD), looped::REQUEST_FIELD)?)
    } else {
        None
    };
    let is_looped_alias = mode.passes != 0;
    if is_looped_alias && !o.loop_available {
        return Err(ApiError::param(looped::NO_REQUEST_MODE, "model"));
    }
    if is_looped_alias && o.loop_max_passes > 0 && mode.passes > o.loop_max_passes {
        return Err(ApiError::param("The model ID exceeds the engine loop limit.", "model"));
    }
    if is_looped_alias && flag == Some(false) {
        return Err(ApiError::param(
            format!("{} false and the looped model name disagree. Use one mode.", looped::REQUEST_FIELD),
            looped::REQUEST_FIELD,
        ));
    }
    let passes = if body.contains_key(looped::PASSES_FIELD) {
        explicit_loop_passes(body, mode, flag)?
    } else if flag == Some(true) {
        looped::DEFAULT_LOOP_PASSES
    } else {
        mode.passes
    };
    if passes < looped::DEFAULT_LOOP_PASSES {
        return Ok(0);
    }
    check_loop_limits(body, passes, o)?;
    Ok(passes)
}

/// The value of the passes field, checked against the loop flag and the model name.
fn explicit_loop_passes(body: &Dict, mode: &Modifiers, flag: Option<bool>) -> Result<i64, ApiError> {
    let passes = integer(body.get(looped::PASSES_FIELD), looped::PASSES_FIELD, 0, looped::MAX_LOOP_PASSES)?;
    // The explicit -t1 ID and a one-pass body both mean stock execution.
    let same_single_pass = mode.passes == 1 && passes == 1 && flag.is_none();
    if (mode.passes != 0 || flag == Some(true)) && passes < looped::DEFAULT_LOOP_PASSES && !same_single_pass {
        return Err(ApiError::param(
            format!(
                "{} and the looped mode disagree. Use passes >= {} or disable looping.",
                looped::PASSES_FIELD,
                looped::DEFAULT_LOOP_PASSES
            ),
            looped::PASSES_FIELD,
        ));
    }
    if flag == Some(false) && passes >= looped::DEFAULT_LOOP_PASSES {
        return Err(ApiError::param(
            format!(
                "{} false and {} >= {} disagree. Use one mode.",
                looped::REQUEST_FIELD,
                looped::PASSES_FIELD,
                looped::DEFAULT_LOOP_PASSES
            ),
            looped::PASSES_FIELD,
        ));
    }
    Ok(passes)
}

fn check_loop_limits(body: &Dict, passes: i64, o: &ValidateOptions) -> Result<(), ApiError> {
    if !o.loop_available {
        let param = if body.contains_key(looped::PASSES_FIELD) {
            looped::PASSES_FIELD
        } else if body.contains_key(looped::REQUEST_FIELD) {
            looped::REQUEST_FIELD
        } else {
            "model"
        };
        return Err(ApiError::param(looped::NO_REQUEST_MODE, param));
    }
    if o.loop_max_passes > 0 && passes > o.loop_max_passes {
        return Err(ApiError::param(
            format!("{} exceeds the engine limit of {} passes.", looped::PASSES_FIELD, o.loop_max_passes),
            looped::PASSES_FIELD,
        ));
    }
    let need_banks = looped::passes_to_banks(passes);
    if o.loop_pass_banks > 0 && need_banks > o.loop_pass_banks {
        return Err(ApiError::param(
            format!(
                "{} requires {} loop pass banks, exceeding the configured pool of {}.",
                looped::PASSES_FIELD,
                need_banks,
                o.loop_pass_banks
            ),
            looped::PASSES_FIELD,
        ));
    }
    Ok(())
}

fn cache_control(body: &Dict) -> Result<String, ApiError> {
    match body.get("cache_control") {
        None => Ok("auto".to_string()),
        Some(Value::Str(s)) if ["auto", "bypass", "refresh"].contains(&s.as_str()) => Ok(s.clone()),
        Some(_) => Err(ApiError::param("cache_control must be auto, bypass, or refresh.", "cache_control")),
    }
}

/// The include_usage flag of stream_options.
fn include_usage(body: &Dict) -> Result<bool, ApiError> {
    let empty = Value::Dict(Dict::new());
    let options = body.get("stream_options").filter(|v| !v.is_null()).unwrap_or(&empty);
    let invalid_options =
        || ApiError::param("stream_options accepts include_usage and include_obfuscation: false.", "stream_options");
    let Value::Dict(options) = options else {
        return Err(invalid_options());
    };
    if options.get("include_obfuscation").is_some_and(|v| !matches!(v, Value::Bool(false))) {
        return Err(ApiError::param("Use include_obfuscation: false or omit it.", "stream_options"));
    }
    if options.keys().any(|k| !matches!(k.as_str(), "include_usage" | "include_obfuscation")) {
        return Err(invalid_options());
    }
    boolean(Some(options.get("include_usage").unwrap_or(&Value::Bool(false))), "include_usage")
}

/// The prompt of a completion body: text or one list of token IDs.
fn completion_prompt(body: &Dict, vocab: i64) -> Result<Value, ApiError> {
    if ["tools", "tool_choice", "parallel_tool_calls"].iter().any(|f| body.contains_key(*f)) {
        return Err(ApiError::param("Tool fields are supported by chat completions only.", "tools"));
    }
    if body.contains_key("messages") {
        return Err(ApiError::param("Use prompt for completion requests.", "messages"));
    }
    match body.get("prompt") {
        Some(Value::List(items)) if !items.is_empty() => {
            let ids: Result<Vec<Value>, ApiError> =
                items.iter().map(|item| integer(Some(item), "prompt", 0, vocab - 1).map(Value::Int)).collect();
            ids.map(Value::List)
        }
        Some(Value::Str(s)) if !s.is_empty() => Ok(Value::Str(s.clone())),
        _ => Err(ApiError::param(
            "prompt must be nonempty text or one token-ID list. Batches are not supported.",
            "prompt",
        )),
    }
}

fn refuse_chat_controls(controls: &Dict, recipe: Option<&crate::canon::Recipe>) -> Result<(), ApiError> {
    for name in ["output_sampling", "tool_sampling", "think_moe_top_k", "think_moe_alpha_norm"] {
        if controls.contains_key(name) && !recipe.is_some_and(|r| r.forces(name)) {
            return Err(ApiError::param(format!("{name} is supported by chat completions only."), name));
        }
    }
    Ok(())
}

/// The seed of each choice: consecutive from a client seed, else random after the first one.
fn choice_seeds(seed: u64, choices: i64, supplied: bool) -> Vec<u64> {
    let next = |i: u64| if supplied || i == 0 { seed.wrapping_add(i) } else { crate::pyval::randbits64() };
    (0..choices as u64).map(next).collect()
}

/// One body with its expanded generation controls and the options of the server.
struct Input<'a> {
    body: &'a Dict,
    controls: &'a Dict,
    o: &'a ValidateOptions,
    nemochonk: bool,
}

impl Input<'_> {
    /// A body field that is present and not null.
    fn optional(&self, key: &str) -> Option<&Value> {
        self.body.get(key).filter(|v| !v.is_null())
    }

    fn template_kwargs(&self) -> Option<&Dict> {
        self.controls.get("chat_template_kwargs").and_then(Value::as_dict)
    }

    /// The penalties of the body in PENALTY_FIELDS order. A field that is not in the body has its neutral value.
    fn explicit_penalties(&self) -> Result<[f64; 3], ApiError> {
        let mut penalties = [0.0; 3];
        for (i, (field, neutral)) in PENALTY_FIELDS.iter().enumerate() {
            penalties[i] = penalty(self.controls, field, field, *neutral)?;
        }
        Ok(penalties)
    }

    fn read_thinking(&self, r: &mut Request, pro: bool) -> Result<(), ApiError> {
        (r.enable_thinking, r.reasoning_effort, r.preserve_thinking, r.effort_word) =
            thinking_controls_with(self.controls, pro || self.o.default_thinking, self.o.allow_numeric_reasoning_effort)?;
        // A pro suffix also requests thinking. An explicit client switch still takes precedence.
        r.thinking_requested =
            r.enable_thinking && thinking_controls_with(self.controls, pro, self.o.allow_numeric_reasoning_effort)?.0;
        if self.nemochonk && r.is_chat() {
            let effort = self.nemochonk_effort(r.enable_thinking)?;
            r.reasoning_effort = effort.into();
            r.effort_word = Some(effort.into());
        }
        Ok(())
    }

    /// Generic effort normalization aliases high, xhigh and max. v15 treats high and max as
    /// distinct values, so map standard OpenAI effort words onto low, high, and max here.
    fn nemochonk_effort(&self, thinking: bool) -> Result<&'static str, ApiError> {
        let explicit = self.controls.get("reasoning_effort").and_then(Value::as_str);
        let nested = self.template_kwargs().and_then(|d| d.get("reasoning_effort")).and_then(Value::as_str);
        if explicit.zip(nested).is_some_and(|(a, b)| a != b) {
            return Err(ApiError::param("The two reasoning_effort values disagree.", "reasoning_effort"));
        }
        match explicit.or(nested).unwrap_or(if thinking { "high" } else { "low" }) {
            "off" | "none" | "minimal" | "low" => Ok("low"),
            "medium" | "high" => Ok("high"),
            "xhigh" | "max" => Ok("max"),
            _ => Err(ApiError::param(
                "NemoChonk reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
                "reasoning_effort",
            )),
        }
    }

    /// The single-phase sampling. A scoring request gets temperature 0 and no inherited penalties.
    fn read_sampling(
        &self,
        r: &mut Request,
        defaults: &ServerDefaults,
        mut penalties: [f64; 3],
    ) -> Result<(), ApiError> {
        let (controls, vocab) = (self.controls, self.o.vocab);
        // Phase rebasing also needs the two penalty overrides that do not vary with thinking mode.
        let fields: &[&str] = if controls.contains_key("output_sampling") || controls.contains_key("tool_sampling") {
            &OUTPUT_SAMPLING_FIELDS
        } else {
            &SAMPLING_DEFAULT_FIELDS
        };
        let supplied = fields.iter().filter(|k| controls.contains_key(**k));
        r.supplied_sampling = supplied.map(|s| s.to_string()).collect();
        let scoring = asks_scores(self.body);
        let temp_default = if scoring { Value::Int(0) } else { Value::Float(defaults.temperature) };
        r.temperature = number(Some(get_or(controls, "temperature", &temp_default)), "temperature", "0", "2")?;
        if !scoring {
            let inherited = defaults.penalties(r.temperature);
            for (i, (name, _)) in PENALTY_FIELDS.iter().enumerate() {
                if !controls.contains_key(*name) {
                    penalties[i] = inherited[i];
                }
            }
        }
        [r.presence_penalty, r.frequency_penalty, r.repetition_penalty] = penalties;
        let topk_default = Value::Int(defaults.top_k.min(vocab));
        r.top_k = integer(Some(get_or(controls, "top_k", &topk_default)), "top_k", 0, vocab)?;
        r.top_p = number(Some(get_or(controls, "top_p", &Value::Float(defaults.top_p))), "top_p", "0", "1")?;
        r.min_p = number(Some(get_or(controls, "min_p", &Value::Float(defaults.min_p))), "min_p", "0", "1")?;
        r.seed = match controls.get("seed") {
            None => crate::pyval::randbits64(),
            Some(v) => seed_integer(v)?,
        };
        Ok(())
    }

    fn choice_count(&self) -> Result<i64, ApiError> {
        match (self.optional("n"), self.o.choices) {
            (None, _) => Ok(1),
            (Some(n), None) => integer(Some(n), "n", 1, 1),
            (Some(n), Some(limit)) => limit.read(n),
        }
    }

    /// max_tokens, and true when the answer can fill the rest of the context.
    fn token_limit(&self, default: &MaxDefault) -> Result<(i64, bool), ApiError> {
        let read = |value: &Value, field: &str| Ok((integer(Some(value), field, 1, MAX_COUNT)?, false));
        match (self.optional("max_tokens"), self.optional("max_completion_tokens")) {
            (Some(_), Some(_)) => {
                Err(ApiError::param("Use max_tokens or max_completion_tokens, not both.", "max_tokens"))
            }
            (Some(v), None) => read(v, "max_tokens"),
            (None, Some(v)) => read(v, "max_completion_tokens"),
            (None, None) => match default {
                MaxDefault::Count(c) => read(&Value::Int(*c), "max_tokens"),
                MaxDefault::All => Ok((MAX_COUNT, true)),
            },
        }
    }

    fn read_drafting(&self, r: &mut Request, defaults: &ServerDefaults) -> Result<(), ApiError> {
        let body = self.body;
        // At positive temperatures the extra verification rows cost more than
        // the passes they save. Only change the fallback, not an explicit depth.
        let spec_default = Value::Int(if r.temperature > 0.0 {
            defaults.sampled_spec_cap.map_or(defaults.spec, |cap| defaults.spec.min(cap))
        } else {
            defaults.spec
        });
        let spec_value = get_or(body, "spec", &spec_default);
        if defaults.max_spec == 0 && matches!(spec_value, Value::Int(s) if *s > 0) {
            return Err(ApiError::param("spec: this model has no draft head. Send spec 0 or no spec.", "spec"));
        }
        r.spec = integer(Some(spec_value), "spec", 0, defaults.max_spec)?;
        r.draft_q = number(Some(get_or(body, "draft_q", &Value::Float(0.3))), "draft_q", "0", "1")?;
        r.draft_head = match body.get("draft_head") {
            None => "64k".to_string(),
            Some(Value::Str(s)) if s == "full" || s == "64k" => s.clone(),
            Some(_) => return Err(ApiError::param("draft_head must be full or 64k.", "draft_head")),
        };
        let prefix_default = Value::Int(self.o.default_mtp_prefix);
        r.mtp_prefix = integer(Some(get_or(body, "mtp_prefix", &prefix_default)), "mtp_prefix", 0, MAX_MTP_WINDOW)?;
        if body.contains_key("draft_adapt") {
            r.draft_adapt = Some(integer(body.get("draft_adapt"), "draft_adapt", 0, 1)?);
        }
        if self.nemochonk && r.draft_adapt == Some(1) {
            return Err(ApiError::param("NemoChonk does not support adaptive drafting.", "draft_adapt"));
        }
        if r.draft_adapt == Some(1) && r.draft_head != "64k" {
            return Err(ApiError::param("draft_adapt 1 requires the 64k head.", "draft_adapt"));
        }
        Ok(())
    }

    fn thinking_limit(&self) -> Result<Option<i64>, ApiError> {
        // NemoChonk closes its thought at the same cap as the tag families (budget sentence, then `[/THINK]`).
        // A budget closes it earlier than the answer room; `reasoning_effort` still selects the effort word.
        thinking_budget(self.controls)
    }

    /// The tools, the messages and the images of a chat body.
    fn read_chat(&self, r: &mut Request) -> Result<(), ApiError> {
        r.tools = self.optional("tools").map(crate::tool_requests::validate_tools).transpose()?.unwrap_or_default();
        let choice = self.optional("tool_choice").cloned().unwrap_or(Value::str("auto"));
        r.tool_choice = crate::tool_requests::validate_choice(&choice, &r.tools)?;
        r.parallel_tool_calls =
            boolean(self.optional("parallel_tool_calls").or(Some(&Value::Bool(true))), "parallel_tool_calls")?;
        if self.body.contains_key("prompt") {
            return Err(ApiError::param("Use messages for chat requests.", "prompt"));
        }
        let messages = self.body.get("messages");
        r.messages = crate::tool_requests::chat_messages(messages, self.o.vision.as_ref(), &mut r.images)?;
        Ok(())
    }

    /// The constraint of the answer. An engine without structured output refuses a format that is not text,
    /// and skips grammar checks on strict tools so they degrade cleanly to unconstrained calling.
    fn constraint(&self, r: &Request) -> Result<Option<Value>, ApiError> {
        let o = self.o;
        if !o.structured {
            if crate::structured::response_format(self.body.get("response_format"), &r.kind, &o.format_field)?.is_some()
            {
                return Err(ApiError::param("This engine has no structured output.", &o.format_field)
                    .with_code("constraint_unsupported"));
            }
            return Ok(None);
        }
        let constraint = crate::structured::constraint(
            self.body,
            &r.kind,
            &r.tools,
            &r.tool_choice,
            r.parallel_tool_calls,
            &o.format_field,
            o.call_form.as_deref(),
        )?;
        // These two modes refuse a constraint, so the server adds none by itself.
        let free = r.top_logprobs != 0 || r.ignore_eos;
        let hides_tools = self.nemochonk && r.is_chat() && r.tool_choice.as_str() == Some("none");
        if constraint.is_none() && hides_tools && !free {
            return Ok(Some(crate::structured::nemochonk::forbid_tool_tokens()?));
        }
        Ok(constraint.filter(|constraint| !(free && crate::structured::implicit::is_implicit(constraint))))
    }

    fn read_think_moe(&self, r: &mut Request) -> Result<(), ApiError> {
        let top_k = self.controls.get("think_moe_top_k");
        r.think_moe_top_k = top_k.map(|v| integer(Some(v), "think_moe_top_k", 1, MAX_THINK_MOE_TOP_K)).transpose()?;
        r.think_moe_alpha_norm = match self.controls.get("think_moe_alpha_norm") {
            None => false,
            Some(_) if r.think_moe_top_k.is_none() => {
                return Err(ApiError::param("think_moe_alpha_norm requires think_moe_top_k.", "think_moe_alpha_norm"));
            }
            Some(value) => boolean(Some(value), "think_moe_alpha_norm")?,
        };
        Ok(())
    }

    /// The tool definitions for the prompt, when they differ from the validated tools.
    fn render_tools(&self, tools: &[Value]) -> Option<Arc<Vec<Value>>> {
        if self.nemochonk {
            // Validation supplies a generic object schema for an omitted parameters field. Mistral v15
            // renders it as {} instead. Retain the original definitions only for prompt rendering.
            self.body.get("tools").and_then(Value::as_list).map(shared_list)
        } else if self.o.structured || !self.o.render_strict {
            rendered_tools(tools).map(Arc::new)
        } else {
            None
        }
    }
}
