//! server/lenient.py: --lenient-fields, the allow-list of request fields that cannot change the tokens.
use crate::api::REQUEST_FIELDS;
use crate::dict;
use crate::error::{ApiError, Res};
use crate::service::Service;
use crucible_chat::{Dict, Value};

pub const ENV: &str = "CRUCIBLE_LENIENT_FIELDS";
pub const DEFAULT: bool = true;

pub const IGNORED: [&str; 7] = [
    "user",
    "safety_identifier",
    "metadata",
    "service_tier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "cache_prompt",
];
pub const REFUSED: [&str; 18] = [
    "functions",
    "function_call",
    "n_predict",
    "grammar",
    "json_schema",
    "samplers",
    "prediction",
    "audio",
    "web_search_options",
    "allowed_token_ids",
    "stop_token_ids",
    "min_tokens",
    "guided_regex",
    "guided_json",
    "guided_choice",
    "guided_grammar",
    "structured_outputs",
    "bad_words",
];
pub const DEPENDENT: [&str; 8] = [
    "repeat_last_n",
    "mirostat_tau",
    "mirostat_eta",
    "dynatemp_exponent",
    "xtc_threshold",
    "dry_base",
    "dry_allowed_length",
    "dry_penalty_last_n",
];

/// NEUTRAL: field -> its neutral value.
pub fn neutral_value(field: &str) -> Option<Value> {
    Some(match field {
        "typical_p" | "tfs_z" | "best_of" => Value::Int(1),
        "mirostat" | "dynatemp_range" | "xtc_probability" | "dry_multiplier" | "n_probs" => Value::Int(0),
        "top_n_sigma" => Value::Int(-1),
        "logit_bias" => Value::Dict(Dict::new()),
        "ignore_eos" | "echo" | "store" => Value::Bool(false),
        "suffix" => Value::str(""),
        "modalities" => Value::List(vec![Value::str("text")]),
        _ => return None,
    })
}

fn allowed(field: &str) -> bool {
    IGNORED.contains(&field) || neutral_value(field).is_some() || DEPENDENT.contains(&field)
}

pub fn resolve(flag: Option<&str>, env: Option<&str>) -> Result<bool, String> {
    if let Some(f) = flag {
        return Ok(f == "on");
    }
    let value = crate::api::py_strip(env.unwrap_or("")).to_lowercase();
    if value.is_empty() {
        return Ok(DEFAULT);
    }
    match value.as_str() {
        "1" | "on" | "true" | "yes" => Ok(true),
        "0" | "off" | "false" | "no" => Ok(false),
        _ => Err(format!("{ENV} must be 1 or 0 (on, off, true, false).")),
    }
}

/// neutral(value, target)
fn neutral(value: &Value, target: &Value) -> bool {
    if value.is_null() {
        return true;
    }
    if matches!(target, Value::Bool(_)) || matches!(value, Value::Bool(_)) {
        return matches!((value, target), (Value::Bool(a), Value::Bool(b)) if a == b);
    }
    if matches!(target, Value::Int(_) | Value::Float(_)) {
        return matches!(value, Value::Int(_) | Value::Float(_) | Value::Big(_))
            && crucible_chat::value::py_eq(value, target);
    }
    std::mem::discriminant(value) == std::mem::discriminant(target) && crucible_chat::value::py_eq(value, target)
}

fn describe(target: &Value) -> String {
    crucible_chat::pyjson::dumps_with(target, &crucible_chat::pyjson::DumpOptions::python(true)).unwrap_or_default()
}

pub fn refusal(field: &str, value: &Value) -> Option<ApiError> {
    if REFUSED.contains(&field) {
        return Some(ApiError::param(
            format!("{field} is not supported, also with --lenient-fields: it changes the output."),
            field,
        ));
    }
    if let Some(target) = neutral_value(field) {
        if !neutral(value, &target) {
            return Some(ApiError::param(
                format!(
                    "{field} must be {} or null. Crucible cannot apply another value, and it does not change sampling silently.",
                    describe(&target)
                ),
                field,
            ));
        }
    }
    if DEPENDENT.contains(&field)
        && !value.is_null()
        && !matches!(value, Value::Int(_) | Value::Float(_) | Value::Big(_))
    {
        return Some(ApiError::param(format!("{field} must be a number or null."), field));
    }
    if !allowed(field) {
        return Some(ApiError::param(
            format!(
                "{field} is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md)."
            ),
            field,
        ));
    }
    None
}

pub fn window_refusal(body: &Dict) -> Option<ApiError> {
    if body.get("repeat_last_n").is_none_or(|v| v.is_null()) {
        return None;
    }
    let controls = match crate::api::sampling::controls(body) {
        Ok(controls) => controls,
        Err(e) => return Some(e),
    };
    let windowed = crate::api::PENALTY_FIELDS;
    let phases = [controls.get("output_sampling"), controls.get("tool_sampling")];
    let non_neutral = |v: Option<&Value>, n: f64| match v {
        Some(Value::Int(i)) => *i as f64 != n,
        Some(Value::Float(x)) => *x != n,
        Some(Value::Big(_)) => true,
        _ => false,
    };
    let active: Vec<&str> = windowed
        .iter()
        .filter(|(f, n)| {
            non_neutral(controls.get(*f), *n) || phases.iter().flatten().any(|phase| non_neutral(phase.get(f), *n))
        })
        .map(|(f, _)| *f)
        .collect();
    let first = active.first()?;
    Some(ApiError::param(
        format!(
            "repeat_last_n must be null when {first} is set: Crucible applies {first} over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently."
        ),
        "repeat_last_n",
    ))
}

/// lenient_body: (body without the ignored fields, their names in order).
pub fn lenient_body(body: Value) -> Result<(Value, Vec<String>), ApiError> {
    let Value::Dict(d) = body else { return Ok((body, vec![])) };
    if let Some(e) = window_refusal(&d) {
        return Err(e);
    }
    let mut unknown: Vec<&String> = d.keys().filter(|k| !REQUEST_FIELDS.contains(&k.as_str())).collect();
    unknown.sort_by(|a, b| crucible_chat::surrogates::py_cmp(a, b)); // Python's str order (a lone surrogate)
    let mut ignored = vec![];
    for field in unknown {
        if let Some(e) = refusal(field, &d[field.as_str()]) {
            return Err(e);
        }
        ignored.push(field.clone());
    }
    let kept: Dict = d.iter().filter(|(k, _)| !ignored.contains(k)).map(|(k, v)| (k.clone(), v.clone())).collect();
    Ok((Value::Dict(kept), ignored))
}

pub fn log_line(ignored: &[String], crid: Option<&str>) -> Option<String> {
    if ignored.is_empty() {
        return None;
    }
    let mut fields = dict! {"ignored" => ignored.iter().map(Value::str).collect::<Vec<_>>()};
    if let Some(v) = crate::metrics::client_request_id(crid) {
        fields.insert("client_request_id".into(), Value::str(v));
    }
    Some(format!("crucible_lenient {}", crate::pyval::dumps_log(&Value::Dict(fields))))
}

/// Service.request_body
pub fn request_body(service: &Service, body: Value, crid: Option<&str>) -> Res<Value> {
    if !service.opt.lenient_fields {
        return Ok(body);
    }
    let (body, ignored) = lenient_body(body)?;
    if let Some(line) = log_line(&ignored, crid) {
        service.emit(&line);
    }
    Ok(body)
}
