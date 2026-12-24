//! server/api.py: validate the supported OpenAI request subset before any engine work.
#[cfg(test)]
mod golden_tests;
pub(crate) mod sampling;
use crate::ablation;
use crate::error::ApiError;
use crate::looped;
use crate::request::{OutputSampling, Request, MAX_THINK_MOE_TOP_K, MTP_WINDOW};
use crucible_chat::pyjson::{self, Duplicates, LoadOptions};
use crucible_chat::{Dict, Value};

pub const STOP_IDS: [i64; 2] = [248046, 248044];
pub const MAX_MTP_WINDOW: i64 = 262144;
pub const MAX_COUNT: i64 = 262144;
pub const VOCAB: i64 = 248320;
/// Only these defaults vary between thinking and non-thinking profiles. Service::plan
/// preserves explicit overrides when the answer budget forces a mode switch.
pub const SAMPLING_DEFAULT_FIELDS: [&str; 5] = ["temperature", "top_k", "top_p", "min_p", "presence_penalty"];
pub const OUTPUT_SAMPLING_PRESETS: [&str; 2] = ["none", "vendor-non-thinking"];
pub const OUTPUT_SAMPLING_FIELDS: [&str; 7] = [
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
];
pub const BUDGET_FIELDS: [&str; 4] =
    ["max_thinking_tokens", "thinking_budget_tokens", "thinking_budget", "thinking_token_budget"];
pub const PENALTY_FIELDS: [(&str, f64); 3] =
    [("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0)];
pub const EFFORT_WORDS: [&str; 8] = ["off", "none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// REQUEST_FIELDS: the top-level fields of a chat or completion body.
pub const REQUEST_FIELDS: [&str; 51] = [
    "model",
    "messages",
    "prompt",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "n",
    "stream",
    "stream_options",
    "spec",
    "enable_thinking",
    "think",
    "reasoning_effort",
    "chat_template_kwargs",
    "max_thinking_tokens",
    "thinking_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "return_token_ids",
    "logprobs",
    "top_logprobs",
    "top_k",
    "top_p",
    "min_p",
    "seed",
    "draft_q",
    "draft_head",
    "mtp_prefix",
    "draft_adapt",
    "cache_control",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "stop",
    "crucible_metrics",
    "response_format",
    "output_sampling",
    "tool_sampling",
    "think_moe_top_k",
    "think_moe_alpha_norm",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "crucible_ablate",
    "crucible_loop",
    "crucible_loop_passes",
    "extra_body",
    "repeat_penalty",
    "thinking",
    "reasoning",
    "client_metadata",
];

pub fn is_request_field(name: &str) -> bool {
    !name.is_empty() && REQUEST_FIELDS.contains(&name)
}

/// MaxTokens default: a count or "max".
#[derive(Clone, Debug, PartialEq)]
pub enum MaxDefault {
    Count(i64),
    All,
}

/// api.ServerDefaults
#[derive(Clone, Debug)]
pub struct ServerDefaults {
    pub temperature: f64,
    pub top_k: i64,
    pub top_p: f64,
    pub min_p: f64,
    pub max_tokens: MaxDefault,
    pub spec: i64,
    pub max_spec: i64,
    pub sampled_spec_cap: Option<i64>,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
    /// CLI-only values, in PENALTY_FIELDS order. Legacy explicit defaults apply to both modes.
    pub greedy_penalties: Option<[f64; 3]>,
    pub non_thinking: Option<Box<ServerDefaults>>,
    pub output_sampling_preset: String,
}

impl Default for ServerDefaults {
    fn default() -> Self {
        ServerDefaults {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            max_tokens: MaxDefault::Count(128),
            spec: 7,
            max_spec: 7,
            sampled_spec_cap: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            greedy_penalties: None,
            non_thinking: None,
            output_sampling_preset: "none".into(),
        }
    }
}

/// Near-greedy temperatures at or below this ceiling clear implicit vendor penalties (such as
/// Qwen4 non-thinking / Flash-Next `presence_penalty = 1.5`) unless the client supplied an explicit penalty.
pub const NEAR_GREEDY_TEMP_CEILING: f64 = 0.05;

impl ServerDefaults {
    pub(crate) fn penalties(&self, temperature: f64) -> [f64; 3] {
        if temperature <= NEAR_GREEDY_TEMP_CEILING {
            if let Some(explicit) = self.greedy_penalties {
                return explicit;
            }
        }
        [self.presence_penalty, self.frequency_penalty, self.repetition_penalty]
    }

    pub(crate) fn sampling_info(&self, thinking: bool, vocab: i64) -> Value {
        let d = self.for_mode(thinking);
        let [presence, frequency, repetition] = d.penalties(d.temperature);
        Value::Dict(crate::dict! {
            "enable_thinking" => thinking,
            "temperature" => d.temperature,
            "top_k" => d.top_k.min(vocab),
            "top_p" => d.top_p,
            "min_p" => d.min_p,
            "presence_penalty" => presence,
            "frequency_penalty" => frequency,
            "repetition_penalty" => repetition,
        })
    }

    pub fn for_mode(&self, thinking: bool) -> &ServerDefaults {
        match (&self.non_thinking, thinking) {
            (Some(nt), false) => nt,
            _ => self,
        }
    }
}

/// The most choices of one request. Each choice holds a stream until it ends.
pub const MAX_CHOICES: i64 = 16;

/// The sessions that the server decodes at the same time (--streams). They limit n.
#[derive(Clone, Copy, Debug)]
pub struct ChoiceLimit {
    pub streams: i64,
}

impl ChoiceLimit {
    /// The number of choices in n.
    fn read(self, n: &Value) -> Result<i64, ApiError> {
        let high = self.streams.clamp(1, MAX_CHOICES);
        integer(Some(n), "n", 1, high).map_err(|_| {
            let streams = self.streams.max(1);
            let reason = if high < MAX_CHOICES {
                format!(
                    "Each choice needs one stream, and this server runs with --streams {streams}. For more choices, \
                     restart it with a larger --streams value."
                )
            } else {
                format!("One request can have {MAX_CHOICES} choices or fewer. This server runs with --streams {streams}.")
            };
            ApiError::param(format!("n must be an integer in [1,{high}]. {reason}"), "n")
        })
    }
}

/// The keyword arguments of validate_request.
#[derive(Clone, Debug)]
pub struct ValidateOptions {
    pub model: String,
    pub model_aliases: Vec<String>,
    pub default_thinking: bool,
    pub vision: Option<Value>,
    pub vocab: i64,
    pub default_mtp_prefix: i64,
    pub defaults: ServerDefaults,
    pub ablated_names: Option<Vec<String>>,
    pub ablate_available: bool,
    pub looped_names: Option<Vec<String>>,
    pub loop_available: bool,
    pub loop_max_passes: i64,
    pub loop_pass_banks: i64,
    pub structured: bool,
    pub format_field: String,
    pub render_strict: bool,
    pub call_form: Option<String>,
    /// Allow numeric `reasoning_effort` (`1..=100` int or digit string); enabled only for DeepSeek-V4.1.
    pub allow_numeric_reasoning_effort: bool,
    /// The limit of n on the OpenAI routes. None: the route has one choice.
    pub choices: Option<ChoiceLimit>,
}

impl ValidateOptions {
    pub fn new(model: &str) -> ValidateOptions {
        ValidateOptions {
            model: model.into(),
            model_aliases: vec![],
            default_thinking: false,
            vision: None,
            vocab: VOCAB,
            default_mtp_prefix: MTP_WINDOW,
            defaults: ServerDefaults::default(),
            ablated_names: None,
            ablate_available: false,
            looped_names: None,
            loop_available: false,
            loop_max_passes: 0,
            loop_pass_banks: 0,
            structured: true,
            format_field: "response_format".into(),
            render_strict: true,
            call_form: None,
            allow_numeric_reasoning_effort: false,
            choices: None,
        }
    }
}

/// Python str.isspace for one character.
pub fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// str.strip()
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// str.isdecimal() for header text. Headers decode as latin-1, and latin-1 has no Nd digit outside ASCII, so the
/// ASCII check gives the Python result for every header value.
pub fn py_isdecimal(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// float(text) for the forms that Python accepts (decimal, exponent, inf, nan, underscores between digits).
pub fn py_float(text: &str) -> Option<f64> {
    let t = py_strip(text);
    let lower = t.to_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if ["inf", "infinity", "nan"].contains(&unsigned) {
        let neg = lower.starts_with('-');
        let v = if unsigned == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if neg { -v } else { v });
    }
    if t.contains("__") || t.starts_with('_') || t.ends_with('_') {
        return None;
    }
    let cleaned: String = t.chars().filter(|&c| c != '_').collect();
    if !cleaned.chars().all(|c| c.is_ascii_digit() || "+-.eE".contains(c)) {
        return None;
    }
    cleaned.parse::<f64>().ok()
}

/// str(value) of a JSON-like value.
pub fn py_str(v: &Value) -> String {
    crucible_chat::qwen4::py_str(v)
}

/// Text that holds a lone surrogate of the request body (crucible_chat::surrogates): Python's .encode("utf-8") raises.
pub fn tainted_text(s: &str) -> bool {
    crucible_chat::surrogates::has_surrogate(s)
}

/// The request body: json.loads with duplicate keys refused and no NaN or Infinity. A body that can hold a lone
/// surrogate takes the slower path of surrogate_body.rs.
pub fn parse_body(raw: &[u8]) -> Result<Value, ApiError> {
    let bad = || ApiError::new("The request body must contain valid UTF-8 JSON.");
    let options = LoadOptions { duplicates: Duplicates::Refuse, finite_only: true, replace_surrogates: false };
    match decode_json_bytes(raw) {
        Some(text) if !crucible_chat::surrogates::may_hold_escape(&text) => {
            pyjson::loads_with(&text, options).map_err(|_| bad())
        }
        _ => crate::surrogate_body::parse(raw, options).ok_or_else(bad),
    }
}

/// json.detect_encoding and the decode of json.loads(bytes).
fn decode_json_bytes(b: &[u8]) -> Option<String> {
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8(b[3..].to_vec()).ok();
    }
    let utf16 = |data: &[u8], le: bool| -> Option<String> {
        if !data.len().is_multiple_of(2) {
            return None;
        }
        let units: Vec<u16> = data
            .chunks(2)
            .map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) })
            .collect();
        String::from_utf16(&units).ok()
    };
    let utf32 = |data: &[u8], le: bool| -> Option<String> {
        if !data.len().is_multiple_of(4) {
            return None;
        }
        data.chunks(4)
            .map(|c| {
                let n = if le {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                char::from_u32(n)
            })
            .collect()
    };
    if b.starts_with(&[0xFF, 0xFE, 0, 0]) || b.starts_with(&[0, 0, 0xFE, 0xFF]) {
        return utf32(&b[4..], b[0] == 0xFF);
    }
    if b.starts_with(&[0xFF, 0xFE]) || b.starts_with(&[0xFE, 0xFF]) {
        return utf16(&b[2..], b[0] == 0xFF);
    }
    if b.len() >= 4 {
        if b[0] == 0 {
            return if b[1] == 0 { utf32(b, false) } else { utf16(b, false) };
        }
        if b[1] == 0 {
            return if b[2] == 0 && b[3] == 0 { utf32(b, true) } else { utf16(b, true) };
        }
    } else if b.len() == 2 {
        if b[0] == 0 {
            return utf16(b, false);
        }
        if b[1] == 0 {
            return utf16(b, true);
        }
    }
    String::from_utf8(b.to_vec()).ok()
}

pub fn integer(value: Option<&Value>, field: &str, low: i64, high: i64) -> Result<i64, ApiError> {
    match value {
        Some(Value::Int(i)) if (low..=high).contains(i) => Ok(*i),
        _ => Err(ApiError::param(format!("{field} must be an integer in [{low},{high}]."), field)),
    }
}

/// integer() for the seed range [0, 2**64 - 1].
fn seed_integer(value: &Value) -> Result<u64, ApiError> {
    let err = || ApiError::param(format!("seed must be an integer in [0,{}].", u64::MAX), "seed");
    match value {
        Value::Int(i) if *i >= 0 => Ok(*i as u64),
        Value::Big(b) => b.parse::<u64>().map_err(|_| err()),
        _ => Err(err()),
    }
}

/// number(): a finite number in [low, high] as a float. low and high print as Python prints them.
pub fn number(value: Option<&Value>, field: &str, low: &str, high: &str) -> Result<f64, ApiError> {
    let err = || ApiError::param(format!("{field} must be a finite number in [{low},{high}]."), field);
    let lo: f64 = low.parse().unwrap();
    let hi: f64 = high.parse().unwrap();
    let v = match value {
        Some(Value::Int(i)) => *i as f64,
        Some(Value::Float(f)) => *f,
        Some(Value::Big(_)) => return Err(err()),
        _ => return Err(err()),
    };
    if !(lo <= v && v <= hi) || !v.is_finite() {
        return Err(err());
    }
    Ok(v)
}

pub fn boolean(value: Option<&Value>, field: &str) -> Result<bool, ApiError> {
    match value {
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(ApiError::param(format!("{field} must be true or false."), field)),
    }
}

/// penalty(body, field, param): the float value, the neutral value for null or a missing field.
fn penalty(body: &Dict, field: &str, param: &str, neutral: f64) -> Result<f64, ApiError> {
    match body.get(field) {
        None | Some(Value::Null) => Ok(neutral),
        v if field == "repetition_penalty" => number(v, param, "0.01", "2"),
        v => Ok(number(v, param, "-2", "2")? + 0.0),
    }
}

/// A missing or null field inherits the preceding phase's value.
pub(crate) fn validate_phase_sampling(
    controls: &Dict,
    phase: &str,
    base: &OutputSampling,
    vocab: i64,
) -> Result<Option<OutputSampling>, ApiError> {
    let Some(raw) = controls.get(phase) else { return Ok(None) };
    let Value::Dict(raw) = raw else {
        return Err(ApiError::param(format!("{phase} must be a JSON object."), phase));
    };
    let mut unknown: Vec<&String> = raw.keys().filter(|k| !OUTPUT_SAMPLING_FIELDS.contains(&k.as_str())).collect();
    if !unknown.is_empty() {
        unknown.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b));
        let name = unknown[0];
        return Err(ApiError::param(format!("{phase}.{name} is not supported."), phase));
    }
    let optional = |key: &str, default: f64, high| match raw.get(key).filter(|v| !v.is_null()) {
        Some(v) => number(Some(v), &format!("{phase}.{key}"), "0", high),
        None => Ok(default),
    };
    let temperature = optional("temperature", base.temperature, "2")?;
    let top_k = match raw.get("top_k").filter(|v| !v.is_null()) {
        Some(v) => integer(Some(v), &format!("{phase}.top_k"), 0, vocab)?,
        None => base.top_k,
    };
    let top_p = optional("top_p", base.top_p, "1")?;
    let min_p = optional("min_p", base.min_p, "1")?;
    let phase_penalty = |key: &str, default| penalty(raw, key, &format!("{phase}.{key}"), default);
    let presence_penalty = phase_penalty("presence_penalty", base.presence_penalty)?;
    let frequency_penalty = phase_penalty("frequency_penalty", base.frequency_penalty)?;
    let repetition_penalty = phase_penalty("repetition_penalty", base.repetition_penalty)?;
    Ok(Some(OutputSampling {
        temperature,
        top_k,
        top_p,
        min_p,
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
    }))
}

fn resolve_phase_sampling(r: &mut Request, controls: &Dict, vocab: i64, preset: &str) -> Result<(), ApiError> {
    let base = r.base_sampling();
    r.output_sampling = validate_phase_sampling(controls, "output_sampling", &base, vocab)?;
    r.supplied_output_sampling = r.output_sampling.is_some();
    let client_set_sampling = OUTPUT_SAMPLING_FIELDS.iter().any(|name| controls.contains_key(*name));
    if !r.supplied_output_sampling
        && !client_set_sampling
        && r.temperature > 0.0
        && r.is_chat()
        && r.enable_thinking
        && preset == "vendor-non-thinking"
    {
        r.output_sampling = Some(OutputSampling {
            temperature: 0.7,
            top_k: 20_i64.min(vocab),
            top_p: 0.8,
            min_p: 0.0,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        });
    }
    let output = r.output_sampling.as_ref().unwrap_or(&base);
    r.tool_sampling = validate_phase_sampling(controls, "tool_sampling", output, vocab)?;
    for phase in ["output_sampling", "tool_sampling"] {
        if let Some(Value::Dict(patch)) = controls.get(phase) {
            r.supplied_sampling
                .extend(patch.iter().filter(|(_, v)| !v.is_null()).map(|(key, _)| format!("{phase}.{key}")));
        }
    }
    Ok(())
}

/// EFFORTS: the client word -> the template level (None: thinking off).
fn effort_level(word: &str) -> Option<Option<&'static str>> {
    Some(match word {
        "off" | "none" => None,
        "minimal" | "low" => Some("low"),
        "medium" => Some("medium"),
        "high" | "xhigh" | "max" => Some("xhigh"),
        _ => return None,
    })
}

fn budget_level(budget: u8) -> &'static str {
    if budget <= 50 {
        "low"
    } else if budget < 75 {
        "medium"
    } else {
        "xhigh"
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ParsedEffort {
    Word(String, Option<&'static str>),
    Budget(u8, &'static str),
}

impl ParsedEffort {
    fn parse(v: &Value, allow_numeric: bool) -> Option<Self> {
        match v {
            Value::Int(n) if allow_numeric && (1..=100).contains(n) => {
                let b = *n as u8;
                Some(ParsedEffort::Budget(b, budget_level(b)))
            }
            Value::Str(s) => {
                if let Some(level) = effort_level(s) {
                    return Some(ParsedEffort::Word(s.clone(), level));
                }
                if allow_numeric
                    && !s.is_empty()
                    && s.as_bytes()[0] != b'0'
                    && s.bytes().all(|b| b.is_ascii_digit())
                {
                    if let Ok(b) = s.parse::<u8>() {
                        if (1..=100).contains(&b) {
                            return Some(ParsedEffort::Budget(b, budget_level(b)));
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn level(&self) -> Option<&'static str> {
        match self {
            ParsedEffort::Word(_, l) => *l,
            ParsedEffort::Budget(_, l) => Some(*l),
        }
    }

    fn agrees(&self, other: &Self) -> bool {
        match (self, other) {
            (ParsedEffort::Word(_, a), ParsedEffort::Word(_, b)) => a == b,
            (ParsedEffort::Budget(a, _), ParsedEffort::Budget(b, _)) => a == b,
            _ => false,
        }
    }
}

/// thinking_controls: (enable_thinking, reasoning_effort, preserve_thinking, effort word).
pub fn thinking_controls(body: &Dict, default: bool) -> Result<(bool, String, Option<bool>, Option<String>), ApiError> {
    thinking_controls_with(body, default, false)
}

/// thinking_controls with explicit opt-in for numeric `1..=100` budgets (DeepSeek-V4.1 only).
pub fn thinking_controls_with(
    body: &Dict,
    default: bool,
    allow_numeric: bool,
) -> Result<(bool, String, Option<bool>, Option<String>), ApiError> {
    let empty = Dict::new();
    let kwargs = match body.get("chat_template_kwargs") {
        None => &empty,
        Some(Value::Dict(d)) => d,
        Some(_) => return Err(kwargs_error()),
    };
    if kwargs.keys().any(|k| {
        !matches!(k.as_str(), "enable_thinking" | "preserve_thinking" | "reasoning_effort")
            && !BUDGET_FIELDS.contains(&k.as_str())
    }) {
        return Err(kwargs_error());
    }
    let mut switches = vec![];
    for source in [body, kwargs] {
        if source.get("enable_thinking").is_some_and(|v| !v.is_null()) {
            switches.push(boolean(source.get("enable_thinking"), "enable_thinking")?);
        }
    }
    if switches.len() == 2 && switches[0] != switches[1] {
        return Err(ApiError::param(
            "enable_thinking and chat_template_kwargs.enable_thinking disagree.",
            "enable_thinking",
        ));
    }
    let mut efforts: Vec<ParsedEffort> = vec![];
    for source in [body, kwargs] {
        match source.get("reasoning_effort") {
            None | Some(Value::Null) => {}
            Some(v) => match ParsedEffort::parse(v, allow_numeric) {
                Some(parsed) => efforts.push(parsed),
                None => {
                    return Err(ApiError::param(
                        "reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
                        "reasoning_effort",
                    ))
                }
            },
        }
    }
    if efforts.len() == 2 && !efforts[0].agrees(&efforts[1]) {
        return Err(ApiError::param(
            "reasoning_effort and chat_template_kwargs.reasoning_effort disagree.",
            "reasoning_effort",
        ));
    }
    let level = efforts.first().map(ParsedEffort::level).unwrap_or(Some("xhigh"));
    let thinking = if let Some(s) = switches.first() {
        *s
    } else if !efforts.is_empty() {
        level.is_some()
    } else {
        default
    };
    let preserve = if kwargs.get("preserve_thinking").is_some_and(|v| !v.is_null()) {
        Some(boolean(kwargs.get("preserve_thinking"), "preserve_thinking")?)
    } else {
        None
    };
    let word = match efforts.first() {
        Some(ParsedEffort::Budget(b, _)) => Some(b.to_string()),
        Some(ParsedEffort::Word(..)) => efforts
            .iter()
            .filter_map(|e| match e {
                ParsedEffort::Word(w, _) => Some(w),
                ParsedEffort::Budget(..) => None,
            })
            .max_by_key(|e| EFFORT_WORDS.iter().position(|w| w == e))
            .cloned(),
        None => None,
    };
    Ok((thinking, level.unwrap_or("xhigh").to_string(), preserve, word))
}

fn kwargs_error() -> ApiError {
    ApiError::param(
        "chat_template_kwargs supports enable_thinking, preserve_thinking, reasoning_effort, and thinking budgets.",
        "chat_template_kwargs",
    )
}

pub fn thinking_budget(body: &Dict) -> Result<Option<i64>, ApiError> {
    let mut values: Vec<(&str, i64)> = vec![];
    let kwargs = body.get("chat_template_kwargs").and_then(Value::as_dict);
    for source in std::iter::once(body).chain(kwargs) {
        for name in BUDGET_FIELDS {
            if let Some(v) = source.get(name).filter(|v| !v.is_null()) {
                values.push((name, integer(Some(v), name, 1, 262144)?));
            }
        }
    }
    let mut distinct: Vec<i64> = values.iter().map(|(_, v)| *v).collect();
    distinct.sort();
    distinct.dedup();
    if distinct.len() > 1 {
        let mut names: Vec<&str> = values.iter().map(|(n, _)| *n).collect();
        names.sort();
        return Err(ApiError::param("The thinking budget fields disagree.", names[0]));
    }
    Ok(values.first().map(|(_, v)| *v))
}

/// text_content
pub fn text_content(content: Option<&Value>) -> Result<String, ApiError> {
    match content {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::List(items)) => {
            let mut out = String::new();
            for item in items {
                let ok = match item {
                    Value::Dict(d) => {
                        d.keys().all(|k| k == "type" || k == "text")
                            && d.get("type").and_then(Value::as_str) == Some("text")
                            && matches!(d.get("text"), Some(Value::Str(_)))
                    }
                    _ => false,
                };
                if !ok {
                    return Err(ApiError::param(
                        "Only text message content is supported. Images and video are not supported.",
                        "messages",
                    ));
                }
                out.push_str(item.get("text").and_then(Value::as_str).unwrap());
            }
            Ok(out)
        }
        _ => Err(ApiError::param("Message content must be text or a list of text blocks.", "messages")),
    }
}

fn asks_scores(body: &Dict) -> bool {
    !(matches!(body.get("logprobs"), None | Some(Value::Null) | Some(Value::Bool(false)))
        && body.get("top_logprobs").is_none_or(Value::is_null))
}

fn scoring_count(body: &Dict, kind: &str, count: i64, temperature: f64, stream: bool) -> Result<i64, ApiError> {
    if !asks_scores(body) {
        return Ok(0);
    }
    if kind != "completion" || count != 1 || temperature != 0.0 || stream {
        return Err(ApiError::param(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            "logprobs",
        ));
    }
    let top = body.get("top_logprobs");
    match top {
        None | Some(Value::Null) => Ok(integer(Some(&Value::Int(0)), "top_logprobs", 0, 20)?.max(1)),
        Some(Value::Int(_)) => Ok(integer(top, "top_logprobs", 0, 20)?.max(1)),
        _ => Err(ApiError::param("top_logprobs must be an integer in [0,20].", "top_logprobs")),
    }
}

/// The value as Python prints a ServerDefaults number in an error (repr of int or float).
fn get_or<'a>(body: &'a Dict, name: &str, default: &'a Value) -> &'a Value {
    body.get(name).unwrap_or(default)
}

/// rendered_tools: the tools without each function's strict key, or None when none has one.
pub fn rendered_tools(tools: &[Value]) -> Option<Vec<Value>> {
    if !tools.iter().any(|t| t.get("function").and_then(Value::as_dict).is_some_and(|f| f.contains_key("strict"))) {
        return None;
    }
    Some(
        tools
            .iter()
            .map(|tool| {
                let mut t = tool.as_dict().cloned().unwrap_or_default();
                if let Some(Value::Dict(f)) = t.get("function") {
                    let f: Dict =
                        f.iter().filter(|(k, _)| k.as_str() != "strict").map(|(k, v)| (k.clone(), v.clone())).collect();
                    t.insert("function".into(), Value::Dict(f));
                }
                Value::Dict(t)
            })
            .collect(),
    )
}

/// Codex sends this transport hint even with store:false. Never copy it into a Request or an error.
pub(crate) fn check_client_metadata(body: &Dict) -> Result<(), ApiError> {
    let Some(value) = body.get("client_metadata") else { return Ok(()) };
    if value.as_dict().is_some_and(|map| {
        map.len() <= 16 && map.iter().all(|(k, v)| k.len() <= 64 && v.as_str().is_some_and(|s| s.len() <= 4096))
    }) {
        return Ok(());
    }
    Err(ApiError::param(
        "client_metadata must be an object with at most 16 strings. Keys can have 64 bytes and values 4096 bytes each.",
        "client_metadata",
    ))
}

/// validate_request
pub fn validate_request(body: &Value, kind: &str, o: &ValidateOptions) -> Result<Request, ApiError> {
    validate_with_recipe(body, kind, o, None).map(|(request, _)| request)
}

pub(crate) fn validate_with_recipe(
    body: &Value,
    kind: &str,
    o: &ValidateOptions,
    available: Option<&crate::canon::Recipe>,
) -> Result<(Request, Vec<String>), ApiError> {
    let Value::Dict(body) = body else {
        return Err(ApiError::new("The request must be a JSON object."));
    };
    let mut unknown: Vec<&String> =
        body.keys().filter(|k| !is_request_field(k) || (kind != "chat" && *k == "client_metadata")).collect();
    if !unknown.is_empty() {
        unknown.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
        let field = unknown[0].clone();
        return Err(ApiError::param(
            format!("{field} is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling."),
            &field,
        ));
    }
    check_client_metadata(body)?;
    let (requested_name, mode) = crate::modifiers::resolve(body, o)?;
    let recipe = if mode.canon {
        Some(available.ok_or_else(|| ApiError::param("This model has no verified prime recipe.", "model"))?)
    } else {
        None
    };
    let mut rules = mode.rules(body);
    let controls = sampling::generation_controls(body, recipe, &mut rules)?;
    let mut penalties = [0.0; 3];
    for (i, (field, neutral)) in PENALTY_FIELDS.iter().enumerate() {
        penalties[i] = penalty(&controls, field, field, *neutral)?;
    }
    let stop = crate::stop::validate_stop(body.get("stop"))?;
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
    let loop_flag = if body.contains_key(looped::REQUEST_FIELD) {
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
    if is_looped_alias && loop_flag == Some(false) {
        return Err(ApiError::param(
            format!("{} false and the looped model name disagree. Use one mode.", looped::REQUEST_FIELD),
            looped::REQUEST_FIELD,
        ));
    }
    let loop_passes = if body.contains_key(looped::PASSES_FIELD) {
        let passes = integer(body.get(looped::PASSES_FIELD), looped::PASSES_FIELD, 0, looped::MAX_LOOP_PASSES)?;
        // The explicit -t1 ID and a one-pass body both mean stock execution.
        let same_single_pass = mode.passes == 1 && passes == 1 && loop_flag.is_none();
        if (is_looped_alias || loop_flag == Some(true)) && passes < looped::DEFAULT_LOOP_PASSES && !same_single_pass {
            return Err(ApiError::param(
                format!(
                    "{} and the looped mode disagree. Use passes >= {} or disable looping.",
                    looped::PASSES_FIELD,
                    looped::DEFAULT_LOOP_PASSES
                ),
                looped::PASSES_FIELD,
            ));
        }
        if loop_flag == Some(false) && passes >= looped::DEFAULT_LOOP_PASSES {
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
        if passes >= looped::DEFAULT_LOOP_PASSES { passes } else { 0 }
    } else if loop_flag == Some(true) {
        looped::DEFAULT_LOOP_PASSES
    } else if mode.passes >= looped::DEFAULT_LOOP_PASSES {
        mode.passes
    } else {
        0
    };
    if loop_passes >= looped::DEFAULT_LOOP_PASSES {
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
        if o.loop_max_passes > 0 && loop_passes > o.loop_max_passes {
            return Err(ApiError::param(
                format!("{} exceeds the engine limit of {} passes.", looped::PASSES_FIELD, o.loop_max_passes),
                looped::PASSES_FIELD,
            ));
        }
        let need_banks = looped::passes_to_banks(loop_passes);
        if o.loop_pass_banks > 0 && need_banks > o.loop_pass_banks {
            return Err(ApiError::param(
                format!(
                    "{} requires {} loop pass banks, exceeding the configured pool of {}.",
                    looped::PASSES_FIELD, need_banks, o.loop_pass_banks
                ),
                looped::PASSES_FIELD,
            ));
        }
    }
    let (thinking, mut effort, preserve, mut effort_word) =
        thinking_controls_with(&controls, o.default_thinking, o.allow_numeric_reasoning_effort)?;
    let nemochonk = o.call_form.as_deref() == Some("nemochonk");
    if nemochonk && kind == "chat" {
        // Generic effort normalization aliases high, xhigh and max. v15 treats high and max as
        // distinct values, so map standard OpenAI effort words onto low, high, and max here.
        let kwargs = controls.get("chat_template_kwargs").and_then(Value::as_dict);
        let explicit = controls.get("reasoning_effort").and_then(Value::as_str);
        let nested = kwargs.and_then(|d| d.get("reasoning_effort")).and_then(Value::as_str);
        if explicit.zip(nested).is_some_and(|(a, b)| a != b) {
            return Err(ApiError::param("The two reasoning_effort values disagree.", "reasoning_effort"));
        }
        let word = explicit.or(nested).unwrap_or(if thinking { "high" } else { "low" });
        let mapped = match word {
            "off" | "none" | "minimal" | "low" => "low",
            "medium" | "high" => "high",
            "xhigh" | "max" => "max",
            _ => {
                return Err(ApiError::param(
                    "NemoChonk reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
                    "reasoning_effort",
                ));
            }
        };
        effort = mapped.into();
        effort_word = Some(mapped.into());
    }
    let output_preset = o.defaults.output_sampling_preset.as_str();
    let defaults = o.defaults.for_mode(thinking);
    let supplied =
        SAMPLING_DEFAULT_FIELDS.iter().filter(|k| controls.contains_key(**k)).map(|s| s.to_string()).collect();
    let scoring = asks_scores(body);
    let temp_default = if scoring { Value::Int(0) } else { Value::Float(defaults.temperature) };
    let temperature = number(Some(get_or(&controls, "temperature", &temp_default)), "temperature", "0", "2")?;
    if !scoring {
        let inherited = defaults.penalties(temperature);
        for (i, (name, _)) in PENALTY_FIELDS.iter().enumerate() {
            if !controls.contains_key(*name) {
                penalties[i] = inherited[i];
            }
        }
    }
    let topk_default = Value::Int(defaults.top_k.min(o.vocab));
    let top_k = integer(Some(get_or(&controls, "top_k", &topk_default)), "top_k", 0, o.vocab)?;
    let top_p = number(Some(get_or(&controls, "top_p", &Value::Float(defaults.top_p))), "top_p", "0", "1")?;
    let min_p = number(Some(get_or(&controls, "min_p", &Value::Float(defaults.min_p))), "min_p", "0", "1")?;
    let seed = match controls.get("seed") {
        None => crate::pyval::randbits64(),
        Some(v) => seed_integer(v)?,
    };
    let crucible_metrics = boolean(Some(get_or(body, "crucible_metrics", &Value::Bool(false))), "crucible_metrics")?;
    let cache_control = match body.get("cache_control") {
        None => "auto".to_string(),
        Some(Value::Str(s)) if ["auto", "bypass", "refresh"].contains(&s.as_str()) => s.clone(),
        Some(_) => return Err(ApiError::param("cache_control must be auto, bypass, or refresh.", "cache_control")),
    };
    let optional = |key: &str| body.get(key).filter(|v| !v.is_null());
    let choices = match (optional("n"), o.choices) {
        (None, _) => 1,
        (Some(n), None) => integer(Some(n), "n", 1, 1)?,
        (Some(n), Some(limit)) => limit.read(n)?,
    };
    let (count, fill) = match (optional("max_tokens"), optional("max_completion_tokens")) {
        (Some(_), Some(_)) => {
            return Err(ApiError::param("Use max_tokens or max_completion_tokens, not both.", "max_tokens"));
        }
        (Some(v), None) => (integer(Some(v), "max_tokens", 1, MAX_COUNT)?, false),
        (None, Some(v)) => (integer(Some(v), "max_completion_tokens", 1, MAX_COUNT)?, false),
        (None, None) => match defaults.max_tokens {
            MaxDefault::Count(c) => (integer(Some(&Value::Int(c)), "max_tokens", 1, MAX_COUNT)?, false),
            MaxDefault::All => (MAX_COUNT, true),
        },
    };
    // At positive temperatures the extra verification rows cost more than
    // the passes they save. Only change the fallback, not an explicit depth.
    let spec_default = Value::Int(if temperature > 0.0 {
        defaults.sampled_spec_cap.map_or(defaults.spec, |cap| defaults.spec.min(cap))
    } else {
        defaults.spec
    });
    let spec_value = get_or(body, "spec", &spec_default);
    if defaults.max_spec == 0 && matches!(spec_value, Value::Int(s) if *s > 0) {
        return Err(ApiError::param("spec: this model has no draft head. Send spec 0 or no spec.", "spec"));
    }
    let spec = integer(Some(spec_value), "spec", 0, defaults.max_spec)?;
    let draft_q = number(Some(get_or(body, "draft_q", &Value::Float(0.3))), "draft_q", "0", "1")?;
    let draft_head = match body.get("draft_head") {
        None => "64k".to_string(),
        Some(Value::Str(s)) if s == "full" || s == "64k" => s.clone(),
        Some(_) => return Err(ApiError::param("draft_head must be full or 64k.", "draft_head")),
    };
    let mtp_prefix =
        integer(Some(get_or(body, "mtp_prefix", &Value::Int(o.default_mtp_prefix))), "mtp_prefix", 0, MAX_MTP_WINDOW)?;
    let draft_adapt = if body.contains_key("draft_adapt") {
        Some(integer(body.get("draft_adapt"), "draft_adapt", 0, 1)?)
    } else {
        None
    };
    if nemochonk && draft_adapt == Some(1) {
        return Err(ApiError::param("NemoChonk does not support adaptive drafting.", "draft_adapt"));
    }
    if draft_adapt == Some(1) && draft_head != "64k" {
        return Err(ApiError::param("draft_adapt 1 requires the 64k head.", "draft_adapt"));
    }
    let stream = boolean(optional("stream").or(Some(&Value::Bool(false))), "stream")?;
    let budget = thinking_budget(&controls)?;
    if nemochonk && budget.is_some() {
        let kwargs = controls.get("chat_template_kwargs").and_then(Value::as_dict);
        let field = std::iter::once(&controls).chain(kwargs).find_map(|source| {
            BUDGET_FIELDS.into_iter().find(|key| source.get(*key).is_some_and(|v| !v.is_null()))
        }).unwrap_or("max_thinking_tokens");
        return Err(ApiError::param("NemoChonk uses reasoning_effort instead of a thinking token limit.", field));
    }
    let token_ids = boolean(Some(get_or(body, "return_token_ids", &Value::Bool(false))), "return_token_ids")?;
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
    let usage = boolean(Some(options.get("include_usage").unwrap_or(&Value::Bool(false))), "include_usage")?;
    let mut messages = vec![];
    let mut prompt = Value::Null;
    let mut tools = vec![];
    let mut choice = Value::str("auto");
    let mut parallel = true;
    let mut images: Vec<crate::vision::VisionImage> = vec![];
    if kind == "chat" {
        let tools_value = body.get("tools").filter(|v| !v.is_null()).cloned().unwrap_or(Value::List(vec![]));
        tools = crate::tool_requests::validate_tools(&tools_value)?;
        let choice_value = body.get("tool_choice").filter(|v| !v.is_null()).cloned().unwrap_or(Value::str("auto"));
        choice = crate::tool_requests::validate_choice(&choice_value, &tools)?;
        parallel = boolean(optional("parallel_tool_calls").or(Some(&Value::Bool(true))), "parallel_tool_calls")?;
        if body.contains_key("prompt") {
            return Err(ApiError::param("Use messages for chat requests.", "prompt"));
        }
        messages = crate::tool_requests::chat_messages(body.get("messages"), o.vision.as_ref(), &mut images)?;
    } else {
        if ["tools", "tool_choice", "parallel_tool_calls"].iter().any(|f| body.contains_key(*f)) {
            return Err(ApiError::param("Tool fields are supported by chat completions only.", "tools"));
        }
        if body.contains_key("messages") {
            return Err(ApiError::param("Use prompt for completion requests.", "messages"));
        }
        match body.get("prompt") {
            Some(Value::List(items)) if !items.is_empty() => {
                let mut ids = vec![];
                for item in items {
                    ids.push(Value::Int(integer(Some(item), "prompt", 0, o.vocab - 1)?));
                }
                prompt = Value::List(ids);
            }
            Some(Value::Str(s)) if !s.is_empty() => prompt = Value::Str(s.clone()),
            _ => {
                return Err(ApiError::param(
                    "prompt must be nonempty text or one token-ID list. Batches are not supported.",
                    "prompt",
                ))
            }
        }
    }
    let top = scoring_count(body, kind, count, temperature, stream)?;
    let mut constraint =
        crate::structured::constraint(body, kind, &tools, &choice, parallel, &o.format_field, o.call_form.as_deref())?;
    if constraint.is_some() && !o.structured {
        let format_type = match body.get("response_format") {
            None | Some(Value::Null) => "text".to_string(),
            Some(v) if !v.truthy() => "text".to_string(),
            Some(Value::Dict(d)) => match d.get("type") {
                None => "text".to_string(),
                Some(Value::Str(s)) => s.clone(),
                Some(_) => "?".into(),
            },
            Some(_) => "?".into(),
        };
        if format_type != "text" {
            return Err(ApiError::param("This engine has no structured output.", &o.format_field)
                .with_code("constraint_unsupported"));
        }
        constraint = None;
    }
    if constraint.is_none()
        && nemochonk
        && kind == "chat"
        && o.structured
        && choice.as_str() == Some("none")
        && top == 0
    {
        constraint = Some(crate::structured::nemochonk::forbid_tool_tokens()?);
    }
    if kind != "chat" {
        for name in ["output_sampling", "tool_sampling", "think_moe_top_k", "think_moe_alpha_norm"] {
            if controls.contains_key(name) && !recipe.is_some_and(|r| r.forces(name)) {
                return Err(ApiError::param(format!("{name} is supported by chat completions only."), name));
            }
        }
    }
    let think_moe_top_k = controls
        .get("think_moe_top_k")
        .map(|v| integer(Some(v), "think_moe_top_k", 1, MAX_THINK_MOE_TOP_K))
        .transpose()?;
    let think_moe_alpha_norm = match controls.get("think_moe_alpha_norm") {
        None => false,
        Some(_) if think_moe_top_k.is_none() => {
            return Err(ApiError::param("think_moe_alpha_norm requires think_moe_top_k.", "think_moe_alpha_norm"));
        }
        Some(value) => boolean(Some(value), "think_moe_alpha_norm")?,
    };
    if constraint.is_some() && top != 0 {
        return Err(ApiError::param("logprobs is not supported with structured output.", "logprobs"));
    }
    let mut r = Request::new(kind, requested_name, count, spec);
    r.stream = stream;
    r.include_usage = usage;
    r.enable_thinking = thinking;
    r.reasoning_effort = effort;
    r.return_token_ids = token_ids;
    r.prompt = prompt;
    r.messages = messages;
    r.temperature = temperature;
    r.top_k = top_k;
    r.top_p = top_p;
    r.min_p = min_p;
    r.seed = seed;
    if choices > 1 {
        let supplied = controls.contains_key("seed");
        let next = |i: u64| if supplied || i == 0 { seed.wrapping_add(i) } else { crate::pyval::randbits64() };
        r.choice_seeds = (0..choices as u64).map(next).collect();
    }
    r.cache_control = cache_control;
    r.draft_q = draft_q;
    r.draft_head = draft_head;
    r.mtp_prefix = mtp_prefix;
    r.draft_adapt = draft_adapt;
    r.render_tools = if nemochonk {
        // Validation supplies a generic object schema for an omitted parameters field. Mistral v15
        // renders it as {} instead. Retain the original definitions only for prompt rendering.
        body.get("tools").and_then(Value::as_list).map(<[Value]>::to_vec)
    } else if o.structured || !o.render_strict {
        rendered_tools(&tools)
    } else {
        None
    };
    r.tools = tools;
    r.tool_choice = choice;
    r.parallel_tool_calls = parallel;
    r.stop = stop;
    r.crucible_metrics = crucible_metrics;
    r.preserve_thinking = preserve;
    r.effort_word = effort_word;
    r.thinking_budget = budget;
    r.images = images;
    r.top_logprobs = top;
    r.max_tokens_all = fill;
    r.ablate = ablate;
    r.loop_passes = loop_passes;
    r.constraint = constraint;
    r.supplied_sampling = supplied;
    r.think_moe_top_k = think_moe_top_k;
    r.think_moe_alpha_norm = think_moe_alpha_norm;
    r.presence_penalty = penalties[0];
    r.frequency_penalty = penalties[1];
    r.repetition_penalty = penalties[2];
    resolve_phase_sampling(&mut r, &controls, o.vocab, output_preset)?;
    Ok((r, rules))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_spec_cap_applies_without_family_boolean() {
        let mut options = ValidateOptions::new("generic-model");
        options.defaults = ServerDefaults {
            temperature: 1.0,
            spec: 5,
            max_spec: 5,
            sampled_spec_cap: Some(3),
            ..Default::default()
        };
        let check = |body| validate_request(&Value::Dict(body), "completion", &options).unwrap().spec;
        assert_eq!(check(crate::dict! {"prompt" => "a"}), 3);
        assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0}), 5);
        assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0.01}), 3);
        assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 1, "spec" => 5}), 5);
    }

    #[test]
    fn nemochonk_tool_choice_none_keeps_tool_mask_with_user_stop_strings() {
        let mut options = ValidateOptions::new("nemochonk");
        options.structured = true;
        options.call_form = Some("nemochonk".into());
        let body = crate::dict! {
            "messages" => vec![Value::Dict(crate::dict! {"role" => "user", "content" => "hi"})],
            "tool_choice" => "none",
            "stop" => vec![Value::str("END")],
        };
        let req = validate_request(&Value::Dict(body), "chat", &options).unwrap();
        assert_eq!(req.stop, vec!["END"]);
        let expected = crate::structured::nemochonk::forbid_tool_tokens().unwrap();
        assert!(
            req.constraint.as_ref().is_some_and(|c| crucible_chat::value::py_eq(c, &expected)),
            "expected forbid_tool_tokens mask even with stop strings, got {:?}",
            req.constraint
        );

        // When structured output is disabled on the engine, constraint stays None.
        let mut unstructured = options.clone();
        unstructured.structured = false;
        let body_unstructured = crate::dict! {
            "messages" => vec![Value::Dict(crate::dict! {"role" => "user", "content" => "hi"})],
            "tool_choice" => "none",
            "stop" => vec![Value::str("END")],
        };
        let req_unstructured = validate_request(&Value::Dict(body_unstructured), "chat", &unstructured).unwrap();
        assert!(req_unstructured.constraint.is_none());
    }

    #[test]
    fn near_greedy_temperature_clears_implicit_vendor_penalties_without_affecting_explicit_or_sampled() {
        let mut options = ValidateOptions::new("qwen4-35b-a3b");
        options.default_thinking = false;
        options.defaults = ServerDefaults {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.8,
            min_p: 0.0,
            presence_penalty: 1.5,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            greedy_penalties: Some([0.0, 0.0, 1.0]),
            ..Default::default()
        };

        let check = |body| validate_request(&Value::Dict(body), "completion", &options).unwrap();

        // Exact greedy and near-greedy coding-agent temperatures clear implicit vendor presence_penalty = 1.5.
        for temp in [0.0, 0.001, 0.01, 0.05] {
            let req = check(crate::dict! {"prompt" => "a", "temperature" => temp});
            assert_eq!(req.presence_penalty, 0.0, "temp={temp}");
            assert_eq!(req.frequency_penalty, 0.0, "temp={temp}");
            assert_eq!(req.repetition_penalty, 1.0, "temp={temp}");
        }

        // Explicit client presence_penalty at near-greedy temperature is preserved verbatim.
        let explicit = check(crate::dict! {"prompt" => "a", "temperature" => 0.01, "presence_penalty" => 0.5});
        assert_eq!(explicit.presence_penalty, 0.5);

        // Above the near-greedy ceiling and at normal vendor temperatures, vendor presence_penalty = 1.5 applies.
        for temp in [0.051, 0.7] {
            let req = check(crate::dict! {"prompt" => "a", "temperature" => temp});
            assert_eq!(req.presence_penalty, 1.5, "temp={temp}");
        }
        assert_eq!(check(crate::dict! {"prompt" => "a"}).presence_penalty, 1.5);

        // Explicit CLI greedy penalty is still respected at near-greedy temperatures.
        let mut cli_opts = options.clone();
        cli_opts.defaults.temperature = 0.01;
        cli_opts.defaults.greedy_penalties = Some([0.25, 0.0, 1.0]);
        let cli_req =
            validate_request(&Value::Dict(crate::dict! {"prompt" => "a"}), "completion", &cli_opts).unwrap();
        assert_eq!(cli_req.presence_penalty, 0.25);
        assert!(matches!(
            cli_opts.defaults.sampling_info(false, VOCAB).get("presence_penalty"),
            Some(Value::Float(v)) if *v == 0.25
        ));
    }
}
