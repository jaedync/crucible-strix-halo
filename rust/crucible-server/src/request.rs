//! server/api.py Request: one validated chat or completion request.
use crate::dict;
use crucible_chat::{Dict, Value};
use std::sync::Arc;

/// Flash-Next and the family-neutral API use a bounded window. GLM treats zero as MTP off.
pub const MTP_WINDOW: i64 = 4096;

/// The protocol limit for per-request thinking routes. Each engine can advertise a smaller limit.
pub const MAX_THINK_MOE_TOP_K: i64 = 32;

/// Maximum number of explicit cache breakpoints accepted on one request.
pub const MAX_CACHE_BREAKPOINTS: usize = 16;

/// Qwen4 needs full history for its default continuation policy (engine/runtime/decode_policy.h).
pub const fn default_mtp_window(qwen4: bool) -> i64 {
    if qwen4 { 0 } else { MTP_WINDOW }
}

/// Resolved output or tool sampling parameters, including inherited fields.
#[derive(Clone, Debug, PartialEq)]
pub struct OutputSampling {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub min_p: f64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
}

impl OutputSampling {
    pub fn penalized(&self) -> bool {
        self.presence_penalty != 0.0 || self.frequency_penalty != 0.0 || self.repetition_penalty != 1.0
    }

    /// Keep neutral overrides explicit. Otherwise the engine inherits penalties from the preceding phase.
    pub fn engine_dict(&self) -> Dict {
        dict! {
            "temperature" => self.temperature,
            "top_k" => self.top_k,
            "top_p" => self.top_p,
            "min_p" => self.min_p,
            "presence_penalty" => self.presence_penalty,
            "frequency_penalty" => self.frequency_penalty,
            "repetition_penalty" => self.repetition_penalty,
        }
    }

    pub fn to_value(&self) -> Value {
        Value::Dict(self.engine_dict())
    }

    pub fn from_value(d: &Dict) -> Result<OutputSampling, String> {
        use crate::pyval::{as_f64, as_int};
        let f = |k: &str, dflt: Option<f64>| match d.get(k) {
            None => dflt.ok_or_else(|| format!("OutputSampling.{k}: missing")),
            Some(v) => as_f64(Some(v)).ok_or_else(|| format!("OutputSampling.{k}: wrong type")),
        };
        let i = |k: &str| match d.get(k) {
            None => Err(format!("OutputSampling.{k}: missing")),
            Some(v) => as_int(Some(v)).ok_or_else(|| format!("OutputSampling.{k}: wrong type")),
        };
        Ok(OutputSampling {
            temperature: f("temperature", None)?,
            top_k: i("top_k")?,
            top_p: f("top_p", None)?,
            min_p: f("min_p", None)?,
            presence_penalty: f("presence_penalty", Some(0.0))?,
            frequency_penalty: f("frequency_penalty", Some(0.0))?,
            repetition_penalty: f("repetition_penalty", Some(1.0))?,
        })
    }
}

/// Structural cache breakpoint extracted during API conversion (for example Anthropic
/// `cache_control: {"type": "ephemeral"}`), indexing into the converted OpenAI messages or tools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheBreakpoint {
    Tool(usize),
    Message(usize),
    MessagePart {
        msg_idx: usize,
        part_idx: usize,
        text_byte_end: Option<usize>,
    },
}

impl CacheBreakpoint {
    pub fn to_value(&self) -> Value {
        match self {
            CacheBreakpoint::Tool(index) => Value::Dict(dict! {"kind" => "tool", "index" => *index as i64}),
            CacheBreakpoint::Message(index) => Value::Dict(dict! {"kind" => "message", "index" => *index as i64}),
            CacheBreakpoint::MessagePart { msg_idx, part_idx, text_byte_end } => Value::Dict(dict! {
                "kind" => "message_part",
                "msg_idx" => *msg_idx as i64,
                "part_idx" => *part_idx as i64,
                "text_byte_end" => text_byte_end.map(|n| Value::Int(n as i64)).unwrap_or(Value::Null),
            }),
        }
    }

    pub fn from_value(v: &Value) -> Result<CacheBreakpoint, String> {
        use crate::pyval::as_int;
        let bad = || "Request.cache_breakpoints: wrong type".to_string();
        let d = v.as_dict().ok_or_else(bad)?;
        let usize_at = |k: &str| -> Result<usize, String> {
            let n = as_int(d.get(k)).ok_or_else(bad)?;
            usize::try_from(n).map_err(|_| bad())
        };
        match d.get("kind").and_then(Value::as_str) {
            Some("tool") => Ok(CacheBreakpoint::Tool(usize_at("index")?)),
            Some("message") => Ok(CacheBreakpoint::Message(usize_at("index")?)),
            Some("message_part") => {
                let text_byte_end = match d.get("text_byte_end") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(usize::try_from(as_int(Some(v)).ok_or_else(bad)?).map_err(|_| bad())?),
                };
                Ok(CacheBreakpoint::MessagePart {
                    msg_idx: usize_at("msg_idx")?,
                    part_idx: usize_at("part_idx")?,
                    text_byte_end,
                })
            }
            _ => Err(bad()),
        }
    }
}

/// The fields of server/api.py Request, in its order. Value holds the fields whose Python type varies.
#[derive(Clone, Debug)]
pub struct Request {
    pub kind: String,
    pub model: String,
    pub max_tokens: i64,
    pub spec: i64,
    pub stream: bool,
    pub include_usage: bool,
    pub enable_thinking: bool,
    pub reasoning_effort: String,
    pub return_token_ids: bool,
    /// None, a str, or a tuple of token IDs (a list here).
    pub prompt: Value,
    pub messages: Vec<Value>,
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub min_p: f64,
    /// A Python int in [0, 2**64).
    pub seed: u64,
    pub draft_q: f64,
    pub draft_head: String,
    pub mtp_prefix: i64,
    pub draft_adapt: Option<i64>,
    pub cache_control: String,
    pub tools: Vec<Value>,
    pub tool_choice: Value,
    pub parallel_tool_calls: bool,
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub crucible_metrics: bool,
    pub preserve_thinking: Option<bool>,
    pub thinking_budget: Option<i64>,
    pub images: Vec<crate::vision::VisionImage>,
    pub top_logprobs: i64,
    pub max_tokens_all: bool,
    pub thinking_skipped_by: Option<String>,
    pub ablate: bool,
    pub loop_passes: i64,
    pub constraint: Option<Value>,
    pub render_tools: Option<Arc<Vec<Value>>>,
    pub effort_word: Option<String>,
    pub rope_clamped_from: i64,
    pub rope_mode: Option<String>,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
    pub penalty_prompt: Option<i64>,
    /// Explicit overrides to retain if planning skips thinking. Phase fields include the object name.
    pub supplied_sampling: Vec<String>,
    /// Phase-dependent output sampling applied after </think>. None keeps single-phase behavior unchanged.
    pub output_sampling: Option<OutputSampling>,
    /// True when the client sent an explicit output_sampling dict (false when filled by a preset).
    pub supplied_output_sampling: bool,
    /// True when the client itself turned thinking on (enable_thinking, thinking or an effort), not a server default.
    pub thinking_requested: bool,
    pub tool_sampling: Option<OutputSampling>,
    pub think_moe_top_k: Option<i64>,
    pub think_moe_alpha_norm: bool,
    /// The original prompt length on a continuation. Never scan user tokens for phase changes.
    pub phase_prompt: Option<i64>,
    /// Continuation phase override: None = infer from first job, Some(true/false) = explicit continuation state.
    pub in_thinking: Option<bool>,
    /// The seed of each choice when n > 1 (seed is the first one). Empty: the request has one choice.
    pub choice_seeds: Vec<u64>,
    /// Structural cache breakpoints extracted from API hints (e.g. Anthropic cache_control: ephemeral).
    pub cache_breakpoints: Vec<CacheBreakpoint>,
}

impl Request {
    /// The positional fields of Request(...) and the defaults of the rest.
    pub fn new(kind: &str, model: &str, max_tokens: i64, spec: i64) -> Request {
        Request {
            kind: kind.into(),
            model: model.into(),
            max_tokens,
            spec,
            stream: false,
            include_usage: false,
            enable_thinking: false,
            reasoning_effort: "xhigh".into(),
            return_token_ids: false,
            prompt: Value::Null,
            messages: vec![],
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: 0,
            draft_q: 0.3,
            draft_head: "64k".into(),
            mtp_prefix: MTP_WINDOW,
            draft_adapt: None,
            cache_control: "auto".into(),
            tools: vec![],
            tool_choice: Value::str("auto"),
            parallel_tool_calls: true,
            stop: vec![],
            ignore_eos: false,
            crucible_metrics: false,
            preserve_thinking: None,
            thinking_budget: None,
            images: vec![],
            top_logprobs: 0,
            max_tokens_all: false,
            thinking_skipped_by: None,
            ablate: false,
            loop_passes: 0,
            constraint: None,
            render_tools: None,
            effort_word: None,
            rope_clamped_from: 0,
            rope_mode: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            penalty_prompt: None,
            supplied_sampling: vec![],
            output_sampling: None,
            supplied_output_sampling: false,
            thinking_requested: false,
            tool_sampling: None,
            think_moe_top_k: None,
            think_moe_alpha_norm: false,
            phase_prompt: None,
            in_thinking: None,
            choice_seeds: vec![],
            cache_breakpoints: vec![],
        }
    }

    /// The request of each choice: a request with one choice and the seed of that choice.
    pub fn choices(&self) -> Vec<Request> {
        let one = Request { choice_seeds: vec![], ..self.clone() };
        self.choice_seeds.iter().map(|&seed| Request { seed, ..one.clone() }).collect()
    }

    pub fn is_chat(&self) -> bool {
        self.kind == "chat"
    }

    /// The reply parser reads calls. With `tool_choice` none, a call marker is text.
    pub(crate) fn offers_tools(&self) -> bool {
        self.is_chat() && !self.tools.is_empty() && self.tool_choice.as_str() != Some("none")
    }

    pub(crate) fn phased(&self) -> bool {
        self.output_sampling.is_some() || self.tool_sampling.is_some() || self.think_moe_top_k.is_some()
    }

    pub(crate) fn penalized(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || self.repetition_penalty != 1.0
            || self.output_sampling.as_ref().is_some_and(OutputSampling::penalized)
            || self.tool_sampling.as_ref().is_some_and(OutputSampling::penalized)
    }

    pub(crate) fn base_sampling(&self) -> OutputSampling {
        OutputSampling {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            repetition_penalty: self.repetition_penalty,
        }
    }

    /// Preserve explicit penalties from any preceding phase, even if they match a vendor default.
    pub(crate) fn apply_phase_penalties(&mut self, defaults: &crate::api::ServerDefaults) {
        if !self.phased() { return; }
        let implicit_preset = self.output_sampling.is_some() && !self.supplied_output_sampling;
        if defaults.greedy_penalties.is_none() && !implicit_preset { return; }
        let greedy = defaults.penalties(0.0);
        let supplied = |key: &str| self.supplied_sampling.iter().any(|s| s == key);
        let mut explicit = crate::api::PENALTY_FIELDS.map(|(name, _)| supplied(name));
        for (prefix, phase) in [("output_sampling", &mut self.output_sampling), ("tool_sampling", &mut self.tool_sampling)] {
            let Some(phase) = phase else { continue };
            let fields = [&mut phase.presence_penalty, &mut phase.frequency_penalty, &mut phase.repetition_penalty];
            for (i, field) in fields.into_iter().enumerate() {
                explicit[i] |= supplied(&format!("{prefix}.{}", crate::api::PENALTY_FIELDS[i].0));
                if !explicit[i] && phase.temperature <= crate::api::NEAR_GREEDY_TEMP_CEILING {
                    *field = greedy[i];
                }
            }
        }
    }

    /// The planner can replace the base defaults and remove the output preset together.
    /// Explicit overrides must win even if their values matched the previous defaults.
    pub(crate) fn rebase_phase_sampling(&mut self) {
        let mut active = self.base_sampling();
        for (prefix, phase) in
            [("output_sampling.", &mut self.output_sampling), ("tool_sampling.", &mut self.tool_sampling)]
        {
            let Some(phase) = phase else { continue };
            for key in self.supplied_sampling.iter().filter_map(|name| name.strip_prefix(prefix)) {
                match key {
                    "temperature" => active.temperature = phase.temperature,
                    "top_k" => active.top_k = phase.top_k,
                    "top_p" => active.top_p = phase.top_p,
                    "min_p" => active.min_p = phase.min_p,
                    "presence_penalty" => active.presence_penalty = phase.presence_penalty,
                    "frequency_penalty" => active.frequency_penalty = phase.frequency_penalty,
                    "repetition_penalty" => active.repetition_penalty = phase.repetition_penalty,
                    _ => {}
                }
            }
            *phase = active.clone();
        }
    }

    /// Preserve the legacy RPC field order and omit unused phase extensions.
    pub fn to_value(&self) -> Value {
        fn opt_i(v: Option<i64>) -> Value {
            v.map(Value::Int).unwrap_or(Value::Null)
        }
        fn opt_s(v: &Option<String>) -> Value {
            v.as_ref().map(|s| Value::Str(s.clone())).unwrap_or(Value::Null)
        }
        let mut d: Dict = dict! {
            "kind" => &self.kind,
            "model" => &self.model,
            "max_tokens" => self.max_tokens,
            "spec" => self.spec,
            "stream" => self.stream,
            "include_usage" => self.include_usage,
            "enable_thinking" => self.enable_thinking,
            "reasoning_effort" => &self.reasoning_effort,
            "return_token_ids" => self.return_token_ids,
            "prompt" => self.prompt.clone(),
            "messages" => Value::List(self.messages.clone()),
            "temperature" => self.temperature,
            "top_k" => self.top_k,
            "top_p" => self.top_p,
            "min_p" => self.min_p,
            "seed" => self.seed,
            "draft_q" => self.draft_q,
            "draft_head" => &self.draft_head,
            "mtp_prefix" => self.mtp_prefix,
            "draft_adapt" => opt_i(self.draft_adapt),
            "cache_control" => &self.cache_control,
            "tools" => Value::List(self.tools.clone()),
            "tool_choice" => self.tool_choice.clone(),
            "parallel_tool_calls" => self.parallel_tool_calls,
            "stop" => Value::List(self.stop.iter().map(|s| Value::Str(s.clone())).collect()),
            "crucible_metrics" => self.crucible_metrics,
            "preserve_thinking" => self.preserve_thinking.map(Value::Bool).unwrap_or(Value::Null),
            "thinking_budget" => opt_i(self.thinking_budget),
            "images" => Value::List(self.images.iter().map(crate::vision_input::image_value).collect()),
            "top_logprobs" => self.top_logprobs,
            "max_tokens_all" => self.max_tokens_all,
            "thinking_skipped_by" => opt_s(&self.thinking_skipped_by),
            "ablate" => self.ablate,
            "loop_passes" => self.loop_passes,
            "constraint" => self.constraint.clone().unwrap_or(Value::Null),
            "render_tools" => self.render_tools.as_ref().map_or(Value::Null, |tools| Value::List(tools.to_vec())),
            "effort_word" => opt_s(&self.effort_word),
            "rope_clamped_from" => self.rope_clamped_from,
            "rope_mode" => opt_s(&self.rope_mode),
            "presence_penalty" => self.presence_penalty,
            "frequency_penalty" => self.frequency_penalty,
            "repetition_penalty" => self.repetition_penalty,
            "penalty_prompt" => opt_i(self.penalty_prompt),
            "supplied_sampling" => Value::List(self.supplied_sampling.iter().map(|s| Value::Str(s.clone())).collect()),
            "output_sampling" => self.output_sampling.as_ref().map(OutputSampling::to_value).unwrap_or(Value::Null),
            "supplied_output_sampling" => self.supplied_output_sampling,
            "thinking_requested" => self.thinking_requested,
            "in_thinking" => self.in_thinking.map(Value::Bool).unwrap_or(Value::Null),
        };
        if let Some(prompt) = self.phase_prompt {
            d.insert("phase_prompt".into(), Value::Int(prompt));
        }
        if let Some(tool) = &self.tool_sampling {
            d.insert("tool_sampling".into(), tool.to_value());
        }
        if let Some(k) = self.think_moe_top_k {
            d.insert("think_moe_top_k".into(), Value::Int(k));
            d.insert("think_moe_alpha_norm".into(), Value::Bool(self.think_moe_alpha_norm));
        }
        if !self.choice_seeds.is_empty() {
            let seeds = self.choice_seeds.iter().map(|&seed| crate::pyval::IntoValue::into_value(seed)).collect();
            d.insert("choice_seeds".into(), Value::List(seeds));
        }
        if !self.cache_breakpoints.is_empty() {
            let bps = self.cache_breakpoints.iter().map(CacheBreakpoint::to_value).collect();
            d.insert("cache_breakpoints".into(), Value::List(bps));
        }
        if self.ignore_eos {
            d.insert("ignore_eos".into(), Value::Bool(true));
        }
        Value::Dict(d)
    }

    /// The reverse of to_value (the test seam sends a Python Request this way). A missing field keeps its default;
    /// a field of the wrong type is an error that names it.
    pub fn from_value(d: &Dict) -> Result<Request, String> {
        use crate::pyval::{as_f64, as_int};
        let mut r = Request::new("chat", "", 0, 0);
        for (k, v) in d {
            let bad = || format!("Request.{k}: wrong type");
            let int = || as_int(Some(v)).ok_or_else(bad);
            let float = || as_f64(Some(v)).ok_or_else(bad);
            let boolean = || match v {
                Value::Bool(b) => Ok(*b),
                _ => Err(bad()),
            };
            let string = || v.as_str().map(str::to_string).ok_or_else(bad);
            let opt_int = || if v.is_null() { Ok(None) } else { int().map(Some) };
            let opt_str = || if v.is_null() { Ok(None) } else { string().map(Some) };
            let list = || v.as_list().map(<[Value]>::to_vec).ok_or_else(bad);
            match k.as_str() {
                "kind" => r.kind = string()?,
                "model" => r.model = string()?,
                "max_tokens" => r.max_tokens = int()?,
                "spec" => r.spec = int()?,
                "stream" => r.stream = boolean()?,
                "include_usage" => r.include_usage = boolean()?,
                "enable_thinking" => r.enable_thinking = boolean()?,
                "reasoning_effort" => r.reasoning_effort = string()?,
                "return_token_ids" => r.return_token_ids = boolean()?,
                "prompt" => r.prompt = v.clone(),
                "messages" => r.messages = list()?,
                "temperature" => r.temperature = float()?,
                "top_k" => r.top_k = int()?,
                "top_p" => r.top_p = float()?,
                "min_p" => r.min_p = float()?,
                "seed" => {
                    r.seed = match v {
                        Value::Int(i) if *i >= 0 => *i as u64,
                        Value::Big(b) => b.parse().map_err(|_| bad())?,
                        _ => return Err(bad()),
                    }
                }
                "draft_q" => r.draft_q = float()?,
                "draft_head" => r.draft_head = string()?,
                "mtp_prefix" => r.mtp_prefix = int()?,
                "draft_adapt" => r.draft_adapt = opt_int()?,
                "cache_control" => r.cache_control = string()?,
                "tools" => r.tools = list()?,
                "tool_choice" => r.tool_choice = v.clone(),
                "parallel_tool_calls" => r.parallel_tool_calls = boolean()?,
                "stop" if matches!(v, Value::List(_)) => {
                    r.stop = crate::stop::validate_stop(Some(v)).map_err(|e| e.message)?;
                }
                "stop" => return Err(bad()),
                "ignore_eos" => r.ignore_eos = boolean()?,
                "crucible_metrics" => r.crucible_metrics = boolean()?,
                "preserve_thinking" => r.preserve_thinking = if v.is_null() { None } else { Some(boolean()?) },
                "thinking_budget" => r.thinking_budget = opt_int()?,
                "images" => {
                    r.images = list()?
                        .iter()
                        .map(|v| crate::vision_input::image_of_value(v).ok_or_else(bad))
                        .collect::<Result<_, _>>()?
                }
                "top_logprobs" => r.top_logprobs = int()?,
                "max_tokens_all" => r.max_tokens_all = boolean()?,
                "thinking_skipped_by" => r.thinking_skipped_by = opt_str()?,
                "ablate" => r.ablate = boolean()?,
                "loop_passes" => r.loop_passes = int()?,
                "constraint" => r.constraint = if v.is_null() { None } else { Some(v.clone()) },
                "render_tools" => r.render_tools = if v.is_null() { None } else { Some(Arc::new(list()?)) },
                "effort_word" => r.effort_word = opt_str()?,
                "rope_clamped_from" => r.rope_clamped_from = int()?,
                "rope_mode" => r.rope_mode = opt_str()?,
                "presence_penalty" => r.presence_penalty = float()?,
                "frequency_penalty" => r.frequency_penalty = float()?,
                "repetition_penalty" => r.repetition_penalty = float()?,
                "penalty_prompt" => r.penalty_prompt = opt_int()?,
                "supplied_sampling" => {
                    r.supplied_sampling = list()?
                        .iter()
                        .map(|s| s.as_str().map(str::to_string).ok_or_else(bad))
                        .collect::<Result<_, _>>()?
                }
                "output_sampling" | "tool_sampling" => {
                    let phase = if k == "output_sampling" { &mut r.output_sampling } else { &mut r.tool_sampling };
                    *phase = match v {
                        Value::Null => None,
                        Value::Dict(od) => Some(OutputSampling::from_value(od)?),
                        _ => return Err(bad()),
                    }
                }
                "phase_prompt" => r.phase_prompt = opt_int()?,
                "think_moe_top_k" => r.think_moe_top_k = opt_int()?,
                "think_moe_alpha_norm" => r.think_moe_alpha_norm = boolean()?,
                "supplied_output_sampling" => r.supplied_output_sampling = boolean()?,
                "thinking_requested" => r.thinking_requested = boolean()?,
                "in_thinking" => r.in_thinking = if v.is_null() { None } else { Some(boolean()?) },
                "choice_seeds" => {
                    r.choice_seeds = list()?
                        .iter()
                        .map(|seed| match seed {
                            Value::Int(i) => u64::try_from(*i).map_err(|_| bad()),
                            Value::Big(b) => b.parse().map_err(|_| bad()),
                            _ => Err(bad()),
                        })
                        .collect::<Result<_, _>>()?
                }
                "cache_breakpoints" => {
                    let items = v.as_list().ok_or_else(bad)?;
                    if items.len() > MAX_CACHE_BREAKPOINTS {
                        return Err(format!("Request.cache_breakpoints: at most {MAX_CACHE_BREAKPOINTS} entries"));
                    }
                    r.cache_breakpoints = items
                        .iter()
                        .map(CacheBreakpoint::from_value)
                        .collect::<Result<_, _>>()?
                }
                other => return Err(format!("Request has no field {other}")),
            }
        }
        Ok(r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{validate_request, ValidateOptions, OUTPUT_SAMPLING_FIELDS};
    use crucible_chat::pyjson::{dumps, loads};
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn rpc_seed_validates_unsigned_bounds(n in any::<u64>(), high in any::<bool>()) {
            let input = if high { u128::from(u64::MAX) + 1 + u128::from(n) } else { u128::from(n) };
            let fields = dict! {"seed" => loads(&input.to_string()).unwrap()};
            let decoded = Request::from_value(&fields);
            if high {
                prop_assert_eq!(decoded.unwrap_err(), "Request.seed: wrong type");
            } else {
                prop_assert_eq!(decoded.unwrap().seed, n);
            }
        }

        #[test]
        fn rpc_and_http_agree_on_stop_lists(stops in prop::collection::vec("[水🌍abc]{0,9}", 0..7)) {
            let stop = Value::List(stops.iter().map(Value::str).collect());
            let rpc = Request::from_value(&dict! {"stop" => stop.clone()});
            let body = Value::Dict(dict! {"prompt" => "abc", "stop" => stop, "seed" => 0});
            let http = validate_request(&body, "completion", &ValidateOptions::new("m"));
            prop_assert_eq!(rpc.is_ok(), http.is_ok());
            if let Ok(request) = rpc {
                prop_assert_eq!(&request.stop, &stops);
                prop_assert_eq!(http.unwrap().stop, stops);
            }
        }
    }

    fn phase_patch() -> impl Strategy<Value = Option<Dict>> {
        // A supplied neutral value must survive a rebase, unlike a missing or null field.
        prop::option::of(prop::array::uniform7(0..4u8).prop_map(|choices| {
            let mut fields = Dict::new();
            for (name, choice) in OUTPUT_SAMPLING_FIELDS.into_iter().zip(choices) {
                let value = match choice {
                    0 => continue,
                    1 => Value::Null,
                    2 => Value::Int(i64::from(matches!(name, "top_p" | "repetition_penalty"))),
                    _ => Value::Int(match name {
                        "top_p" => 0,
                        "repetition_penalty" => 2,
                        _ => 1,
                    }),
                };
                fields.insert(name.into(), value);
            }
            fields
        }))
    }

    fn overlay(active: &mut Dict, patch: Option<&Dict>) -> Option<OutputSampling> {
        for (key, value) in patch? {
            if !value.is_null() {
                active.insert(key.clone(), value.clone());
            }
        }
        Some(OutputSampling::from_value(active).unwrap())
    }

    proptest! {
        #[test]
        fn validated_phases_survive_rpc_and_rebase_in_order(
            output in phase_patch(), tool in phase_patch(), seed in any::<u64>(),
            k in prop::option::of(1..=MAX_THINK_MOE_TOP_K),
            phase_prompt in prop::option::of(0..=100_000i64), in_thinking in prop::option::of(any::<bool>()),
        ) {
            let user = Value::Dict(dict! { "role" => "user", "content" => "hi" });
            let body = Value::Dict(dict! {
                "messages" => vec![user], "seed" => seed, "think_moe_top_k" => k,
                "output_sampling" => output.clone(), "tool_sampling" => tool.clone(),
            });
            let mut r = validate_request(&body, "chat", &ValidateOptions::new("m")).unwrap();
            r.phase_prompt = phase_prompt;
            r.in_thinking = in_thinking;
            let wire = dumps(&r.to_value());
            let decoded = loads(&wire).unwrap();
            let mut r = Request::from_value(decoded.as_dict().unwrap()).unwrap();
            prop_assert_eq!(dumps(&r.to_value()), wire);
            prop_assert_eq!((r.seed, r.phase_prompt, r.in_thinking), (seed, phase_prompt, in_thinking));
            prop_assert_eq!(r.phased(), output.is_some() || tool.is_some() || k.is_some());
            prop_assert_eq!(r.supplied_output_sampling, output.is_some());
            for rebase in [false, true] {
                if rebase {
                    r.temperature = 0.75;
                    r.top_k = 17;
                    r.top_p = 0.95;
                    r.min_p = 0.1;
                    r.presence_penalty = -0.5;
                    r.frequency_penalty = -1.0;
                    r.repetition_penalty = 1.25;
                    r.rebase_phase_sampling();
                }
                let mut active = r.base_sampling().engine_dict();
                prop_assert_eq!(&r.output_sampling, &overlay(&mut active, output.as_ref()));
                prop_assert_eq!(&r.tool_sampling, &overlay(&mut active, tool.as_ref()));
            }
        }
    }

    #[test]
    fn from_value_reverses_to_value() {
        let mut r = Request::new("completion", "m", 9, 3);
        r.prompt = crate::pyval::ints(&[1, 2]);
        r.stop = vec!["x".into()];
        r.seed = u64::MAX;
        r.preserve_thinking = Some(true);
        r.supplied_sampling = vec!["top_k".into()];
        let Value::Dict(d) = r.to_value() else { panic!("a dict") };
        let back = Request::from_value(&d).expect("valid");
        let text = |v: &Value| crucible_chat::pyjson::dumps(v);
        assert_eq!(text(&back.to_value()), text(&r.to_value()));
    }

    #[test]
    fn from_value_names_a_bad_field() {
        let mut d = Dict::new();
        d.insert("max_tokens".into(), Value::str("x"));
        assert_eq!(Request::from_value(&d).unwrap_err(), "Request.max_tokens: wrong type");
        let mut d = Dict::new();
        d.insert("nope".into(), Value::Int(1));
        assert!(Request::from_value(&d).is_err());
    }

    #[test]
    fn rpc_rejects_an_empty_stop_before_filter_construction() {
        let d = dict! {"stop" => vec![Value::str("")]};
        assert!(Request::from_value(&d).is_err());
    }

    #[test]
    fn sec03_rpc_caps_cache_breakpoints_at_16() {
        let make = |n: usize| {
            let bps: Vec<Value> = (0..n).map(|i| CacheBreakpoint::Message(i).to_value()).collect();
            dict! {"cache_breakpoints" => Value::List(bps)}
        };
        let ok = Request::from_value(&make(16)).expect("16 breakpoints allowed");
        assert_eq!(ok.cache_breakpoints.len(), 16);
        let err17 = Request::from_value(&make(17)).expect_err("17 breakpoints refused");
        assert!(err17.contains("at most 16 entries"), "err={err17}");
        let err1000 = Request::from_value(&make(1000)).expect_err("1000 breakpoints refused");
        assert!(err1000.contains("at most 16 entries"), "err={err1000}");
    }
}
