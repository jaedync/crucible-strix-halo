//! server/lenient.py: --lenient-fields, the allow-list of request fields that cannot change the tokens.
use crate::api::REQUEST_FIELDS;
use crate::dict;
use crate::error::{ApiError, Res};
use crate::service::Service;
use crucible_chat::{Dict, Value};

pub const ENV: &str = "CRUCIBLE_LENIENT_FIELDS";
pub const DEFAULT: bool = true;

pub const IGNORED: [&str; 8] = [
    "user",
    "safety_identifier",
    "metadata",
    "service_tier",
    "prompt_cache_key",
    "prompt_cache_retention",
    "cache_prompt",
    "keep_alive",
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
        "logit_bias" | "options" => Value::Dict(Dict::new()),
        "echo" | "store" => Value::Bool(false),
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
    let Value::Dict(mut d) = body else { return Ok((body, vec![])) };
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
    for field in &ignored {
        d.shift_remove(field);
    }
    Ok((Value::Dict(d), ignored))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{parse_body, validate_request, ValidateOptions};
    use crucible_chat::pyjson::dumps;
    use proptest::{prelude::*, sample::select};
    proptest! {
        #[test]
        fn leniency_cannot_hide_duplicate_json_fields(field in select(&IGNORED), n in any::<i64>()) {
            let raw = format!(r#"{{"prompt":"p","{field}":{n},"{field}":null}}"#);
            let parsed = parse_body(raw.as_bytes()).and_then(lenient_body);
            prop_assert_eq!(parsed.unwrap_err().status, 400);
        }

        #[test]
        fn neutral_fields_and_null_are_interchangeable(
            field in select(&["best_of", "suffix", "modalities", "echo", "logit_bias", "top_n_sigma"]),
            text in ".{1,14}",
        ) {
            let known = Value::Dict(dict! {"prompt" => &text});
            for value in [Value::Null, neutral_value(field).unwrap()] {
                let (body, ignored) = lenient_body(Value::Dict(dict! {field => value, "prompt" => &text})).unwrap();
                prop_assert_eq!(dumps(&body), dumps(&known));
                prop_assert_eq!(ignored, [field]);
            }
            let err = lenient_body(Value::Dict(dict! {field => text})).unwrap_err();
            prop_assert_eq!(err.param.as_deref(), Some(field));
        }
    }

    proptest! {
        #[test]
        fn lenient_fields_leave_the_validated_request_unchanged(
            hints in prop::collection::vec(select(&IGNORED), 0..10),
            text in ".{1,24}", seed in any::<u64>(), temperature in 0.0..=2.0,
            dependent in select(&DEPENDENT), number in any::<i64>(),
        ) {
            let known = dict! { "prompt" => &text, "seed" => seed, "temperature" => temperature };
            let mut fields = known.clone();
            let mut names = vec!["typical_p", "store", "modalities", dependent];
            fields.extend(dict! {
                "typical_p" => 1.0, "store" => false, "modalities" => vec![Value::str("text")], dependent => number,
            });
            for hint in hints {
                names.push(hint);
                fields.insert(hint.into(), Value::Dict(dict! { "value" => &text }));
            }
            names.sort_unstable();
            names.dedup();
            let parsed = parse_body(dumps(&Value::Dict(fields)).as_bytes()).unwrap();
            let (clean, ignored) = lenient_body(parsed).unwrap();
            prop_assert_eq!(ignored, names);
            let expected = Value::Dict(known);
            prop_assert_eq!(dumps(&clean), dumps(&expected));
            let validate = |v| validate_request(v, "completion", &ValidateOptions::new("m")).unwrap().to_value();
            prop_assert_eq!(dumps(&validate(&clean)), dumps(&validate(&expected)));
            prop_assert!(lenient_body(clean).unwrap().1.is_empty());
        }

        #[test]
        fn the_other_fields_keep_their_values_and_order(
            fields in prop::collection::vec((select(&REQUEST_FIELDS[..]), any::<i64>()), 0..12),
            hints in prop::collection::vec((0usize..12, select(&IGNORED)), 0..8),
        ) {
            let mut names: Vec<(&str, Value)> = fields.iter().map(|(k, n)| (*k, Value::Int(*n))).collect();
            for (at, hint) in &hints {
                names.insert((*at).min(names.len()), (hint, Value::str("x")));
            }
            let body: Dict = names.iter().map(|(k, v)| (k.to_string(), v.clone())).collect();
            let expected: Dict =
                body.iter().filter(|(k, _)| !IGNORED.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
            let (clean, _) = lenient_body(Value::Dict(body)).unwrap();
            prop_assert_eq!(dumps(&clean), dumps(&Value::Dict(expected)));
        }

        #[test]
        fn active_penalties_refuse_every_non_null_window(
            phase in select(&[None, Some("output_sampling"), Some("tool_sampling")]),
            name in select(&["presence_penalty", "frequency_penalty", "repetition_penalty"]),
            wrapped in any::<bool>(), alias in any::<bool>(),
            penalty in prop::option::of(select(&[-1.0, 0.0, 0.01, 1.0, 1.5, 2.0])),
            window in prop::option::of(any::<i64>()),
        ) {
            let repetition = name == "repetition_penalty";
            let key = if repetition && alias && phase.is_none() { "repeat_penalty" } else { name };
            let mut fields = dict! { key => penalty };
            if let Some(phase) = phase { fields = dict! { phase => fields }; }
            if wrapped { fields = dict! { "extra_body" => fields }; }
            let mut body = fields.clone();
            body.extend(dict! { "repeat_last_n" => window });
            let result = lenient_body(Value::Dict(body));
            let neutral = if repetition { 1.0 } else { 0.0 };
            if window.is_some() && penalty.is_some_and(|n| n != neutral) {
                let error = result.unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some("repeat_last_n")));
                prop_assert!(error.message.contains(name));
            } else {
                let (clean, ignored) = result.unwrap();
                prop_assert_eq!(ignored, ["repeat_last_n"]);
                prop_assert_eq!(dumps(&clean), dumps(&Value::Dict(fields)));
            }
        }

        #[test]
        fn leniency_does_not_coerce_booleans_or_hide_unsupported_fields(
            name in select(&["typical_p", "best_of", "mirostat", "dry_multiplier", "n_probs"]),
            flag in any::<bool>(), refused in select(&REFUSED), value in ".{0,16}",
        ) {
            let body = Value::Dict(dict! { refused => value, "user" => "x", name => flag });
            let error = lenient_body(body).unwrap_err();
            prop_assert_eq!((error.status, error.param.as_deref()), (400, Some(name.min(refused))));
        }
    }
}
