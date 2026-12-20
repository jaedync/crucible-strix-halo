//! Normalize only generation controls. Do not copy prompts or expand arbitrary fields from a proxy.
use super::{BUDGET_FIELDS, OUTPUT_SAMPLING_FIELDS};
use crate::error::ApiError;
use crucible_chat::{value::py_eq, Dict, Value};

fn is_control(key: &str) -> bool {
    OUTPUT_SAMPLING_FIELDS.contains(&key)
        || BUDGET_FIELDS.contains(&key)
        || matches!(
            key,
            "seed" | "repeat_penalty" | "enable_thinking" | "think" | "reasoning_effort" | "chat_template_kwargs"
        )
        || matches!(key, "output_sampling" | "tool_sampling" | "think_moe_top_k" | "think_moe_alpha_norm")
}

pub(crate) fn adapter_field(key: &str) -> bool {
    is_control(key) || matches!(key, "extra_body" | "n" | "logprobs")
}

pub(crate) fn insert(out: &mut Dict, key: &str, value: &Value) -> Result<(), ApiError> {
    if value.is_null() {
        return Ok(());
    }
    if let Some(old) = out.get(key).filter(|v| !v.is_null()) {
        // Accept 1 and 1.0 for a real-valued field, but never let true stand in for 1.
        let real = key == "repeat_penalty" || (OUTPUT_SAMPLING_FIELDS.contains(&key) && key != "top_k");
        let numeric = |v: &Value| matches!(v, Value::Int(_) | Value::Float(_));
        let same_type = match (old, value) {
            // Python equality also treats true and 1 as equal inside a control object.
            (Value::Dict(a), Value::Dict(b)) => {
                a.iter().all(|(k, v)| b.get(k).is_some_and(|w| v.type_name() == w.type_name()))
            }
            _ => std::mem::discriminant(old) == std::mem::discriminant(value),
        };
        if !(same_type || real && numeric(old) && numeric(value)) || !py_eq(old, value) {
            return Err(ApiError::param(format!("Conflicting values for {key}."), key));
        }
    } else {
        out.insert(key.into(), value.clone());
    }
    Ok(())
}

pub(crate) fn copy_controls(body: &Dict, out: &mut Dict) -> Result<(), ApiError> {
    for (key, value) in body {
        if adapter_field(key) {
            insert(out, key, value)?;
        }
    }
    Ok(())
}

/// OpenAI Python flattens extra_body. Some proxies forward the wrapper instead.
fn expanded(
    body: &Dict,
    include_top_objects: bool,
    recipe: Option<&crate::canon::Recipe>,
    rules: &mut Vec<String>,
) -> Result<Dict, ApiError> {
    let mut out = Dict::new();
    copy_controls(body, &mut out)?;
    // The adapters translate their own object schemas, including Responses reasoning.summary.
    const CHAT_OBJECTS: [&str; 2] = ["thinking", "reasoning"];
    if include_top_objects {
        for key in CHAT_OBJECTS {
            if let Some(value) = body.get(key) {
                insert(&mut out, key, value)?;
            }
        }
    }
    if let Some(recipe) = recipe {
        let has_tools = body.get("tools").and_then(Value::as_list).is_some_and(|t| !t.is_empty());
        recipe.apply(&mut out, has_tools, rules)?;
    }
    if let Some(extra) = out.shift_remove("extra_body") {
        let Value::Dict(fields) = extra else {
            return Err(ApiError::param("extra_body must be an object.", "extra_body"));
        };
        for (key, value) in fields {
            if !is_control(&key) && !CHAT_OBJECTS.contains(&key.as_str()) {
                return Err(ApiError::param("extra_body supports sampling and thinking controls only.", "extra_body"));
            }
            insert(&mut out, &key, &value)?;
        }
    }
    chat_objects(&mut out)?;
    if let Some(alias) = out.shift_remove("think") {
        let has_effort = out.get("reasoning_effort").is_some_and(|v| !v.is_null())
            || out
                .get("chat_template_kwargs")
                .and_then(Value::as_dict)
                .is_some_and(|kw| kw.get("reasoning_effort").is_some_and(|v| !v.is_null()));
        let has_enable = out.get("enable_thinking").is_some_and(|v| !v.is_null())
            || out
                .get("chat_template_kwargs")
                .and_then(Value::as_dict)
                .is_some_and(|kw| kw.get("enable_thinking").is_some_and(|v| !v.is_null()));
        match alias {
            Value::Null => {}
            // Open WebUI 0.14.2 leaks Ollama's default think: false alongside OpenAI
            // reasoning_effort. Do not silently disable thinking when reasoning_effort is set.
            Value::Bool(false) if has_effort && !has_enable => {}
            Value::Bool(enabled) => {
                insert(&mut out, "enable_thinking", &Value::Bool(enabled))?;
            }
            _ => {
                if let Some(level) = alias.as_str() {
                    let normalized = level.trim().to_ascii_lowercase();
                    if matches!(normalized.as_str(), "low" | "medium" | "high") {
                        insert(&mut out, "enable_thinking", &Value::Bool(true))?;
                        insert(&mut out, "reasoning_effort", &Value::str(normalized))?;
                    } else {
                        return Err(ApiError::param(
                            "think must be a boolean or one of low, medium, high.",
                            "think",
                        ));
                    }
                } else {
                    return Err(ApiError::param(
                        "think must be a boolean or one of low, medium, high.",
                        "think",
                    ));
                }
            }
        }
    }
    Ok(out)
}

/// Token counts depend on template switches, but never on sampling or token limits.
pub(crate) fn copy_prompt_controls(body: &Dict, out: &mut Dict) -> Result<(), ApiError> {
    let mut merged = Dict::new();
    for key in ["enable_thinking", "reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = out.get(key) {
            insert(&mut merged, key, value)?;
        }
    }
    copy_controls(body, &mut merged)?;
    let controls = expanded(&merged, false, None, &mut Vec::new())?;
    for key in ["enable_thinking", "reasoning_effort", "chat_template_kwargs"] {
        if let Some(value) = controls.get(key) {
            insert(out, key, value)?;
        }
    }
    Ok(())
}

pub(crate) fn controls(body: &Dict) -> Result<Dict, ApiError> {
    generation_controls(body, None, &mut Vec::new())
}

pub(super) fn generation_controls(
    body: &Dict,
    recipe: Option<&crate::canon::Recipe>,
    rules: &mut Vec<String>,
) -> Result<Dict, ApiError> {
    let mut out = expanded(body, true, recipe, rules)?;
    if let Some(alias) = out.shift_remove("repeat_penalty") {
        insert(&mut out, "repetition_penalty", &alias)?;
    }
    Ok(out)
}

fn chat_objects(out: &mut Dict) -> Result<(), ApiError> {
    if let Some(value) = out.shift_remove("reasoning") {
        let Some(reasoning) = value.as_dict().filter(|d| d.keys().all(|k| k == "effort")) else {
            return Err(ApiError::param("Use reasoning.effort for Chat Completions.", "reasoning"));
        };
        if let Some(effort) = reasoning.get("effort") {
            insert(out, "reasoning_effort", effort)?;
        }
    }
    if let Some(value) = out.shift_remove("thinking") {
        chat_switch(&value, out)?;
    }
    Ok(())
}

/// Pi's Z.AI transport sends the inverse of preserve_thinking.
fn chat_switch(value: &Value, out: &mut Dict) -> Result<(), ApiError> {
    let invalid = || {
        ApiError::param(
            "Use thinking.type enabled, adaptive, or disabled. Only enabled accepts budget_tokens. clear_thinking must be boolean.",
            "thinking",
        )
    };
    let fields = value.as_dict().ok_or_else(invalid)?;
    let mode = fields.get("type").and_then(Value::as_str);
    let enabled = match mode {
        Some("enabled" | "adaptive") => true,
        Some("disabled") => false,
        _ => return Err(invalid()),
    };
    if fields.keys().any(|k| !matches!(k.as_str(), "type" | "clear_thinking" | "budget_tokens")) {
        return Err(invalid());
    }
    if let Some(budget) = fields.get("budget_tokens") {
        if mode != Some("enabled") {
            return Err(invalid());
        }
        insert(out, "max_thinking_tokens", budget)?;
    }
    insert(out, "enable_thinking", &Value::Bool(enabled))?;
    if let Some(clear) = fields.get("clear_thinking").filter(|v| !v.is_null()) {
        let Value::Bool(clear) = clear else { return Err(invalid()) };
        let kwargs = out.entry("chat_template_kwargs".into()).or_insert_with(|| Value::Dict(Dict::new()));
        let Value::Dict(kwargs) = kwargs else { return Err(invalid()) };
        insert(kwargs, "preserve_thinking", &Value::Bool(!clear))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{validate_request, MaxDefault, ValidateOptions, MAX_COUNT};
    use crate::dict;
    use crate::request::{Request, MAX_THINK_MOE_TOP_K};
    use proptest::{prelude::*, sample::select};

    fn request(mut fields: Dict, kind: &str, options: &ValidateOptions) -> Result<Request, ApiError> {
        if kind == "chat" {
            let user = Value::Dict(dict! { "role" => "user", "content" => "hi" });
            fields.insert("messages".into(), Value::List(vec![user]));
        } else {
            fields.insert("prompt".into(), Value::str("hi"));
        }
        fields.insert("seed".into(), Value::Int(0));
        validate_request(&Value::Dict(fields), kind, options)
    }

    fn count(max: i64) -> impl Strategy<Value = Value> {
        prop_oneof![
            3 => Just(Value::Null),
            2 => (1..=max).prop_map(Value::Int),
            5 => select(vec![
                Value::Int(-1), Value::Int(0), Value::Int(1), Value::Int(max), Value::Int(max + 1),
                Value::Float(1.0), Value::Bool(true), Value::str("1"),
            ]),
        ]
    }

    fn sample() -> impl Strategy<Value = (&'static str, Value, bool)> {
        select(&[
            ("temperature", 0.0_f64, 2.0_f64),
            ("top_k", 0.0, 137.0),
            ("top_p", 0.0, 1.0),
            ("min_p", 0.0, 1.0),
            ("presence_penalty", -2.0, 2.0),
            ("frequency_penalty", -2.0, 2.0),
            ("repetition_penalty", 0.01, 2.0),
        ])
        .prop_flat_map(|(name, low, high)| {
            let candidates = prop_oneof![
                1 => (low..=high).prop_map(Value::Float),
                1 => (-3i64..=3).prop_map(Value::Int),
                6 => select(vec![
                    Value::Float(low), Value::Float(low.next_down()), Value::Float(high), Value::Float(high.next_up()),
                    Value::Int(high as i64), Value::Int(high as i64 + 1), Value::Float(f64::NAN),
                    Value::Float(f64::INFINITY), Value::Bool(false), Value::str("1"),
                ]),
            ];
            candidates.prop_map(move |v| {
                let valid = match v {
                    Value::Int(n) => (low..=high).contains(&(n as f64)),
                    Value::Float(x) => name != "top_k" && (low..=high).contains(&x),
                    _ => false,
                };
                (name, v, valid)
            })
        })
    }

    proptest! {
        #[test]
        fn all_phases_apply_the_same_sampling_limits((name, value, valid) in sample(), wrapped in any::<bool>()) {
            let mut options = ValidateOptions::new("m");
            options.vocab = 137;
            for phase in [None, Some("output_sampling"), Some("tool_sampling")] {
                let mut fields = dict! { name => value.clone() };
                if let Some(key) = phase { fields = dict! { key => fields }; }
                if wrapped { fields = dict! { "extra_body" => fields }; }
                let result = request(fields, "chat", &options);
                if valid {
                    let r = result.unwrap();
                    let base = r.base_sampling();
                    let active = match phase {
                        Some("output_sampling") => r.output_sampling.unwrap(),
                        Some("tool_sampling") => r.tool_sampling.unwrap(),
                        _ => base,
                    };
                    prop_assert!(py_eq(&active.engine_dict()[name], &value));
                } else {
                    let field = phase.map_or_else(|| name.into(), |p| format!("{p}.{name}"));
                    let error = result.unwrap_err();
                    prop_assert_eq!((error.status, error.param), (400, Some(field)));
                }
            }
        }

        #[test]
        fn max_tokens_aliases_are_exclusive_unless_null(
            old in count(MAX_COUNT), new in count(MAX_COUNT),
            fill in any::<bool>(), kind in select(&["chat", "completion"]),
        ) {
            let mut options = ValidateOptions::new("m");
            options.defaults.max_tokens = if fill { MaxDefault::All } else { MaxDefault::Count(7) };
            let fields = dict! { "max_tokens" => old.clone(), "max_completion_tokens" => new.clone() };
            let result = request(fields, kind, &options);
            let expected = match (old, new) {
                (Value::Null, Value::Null) => Ok((if fill { MAX_COUNT } else { 7 }, fill)),
                (Value::Int(n), Value::Null) | (Value::Null, Value::Int(n)) if (1..=MAX_COUNT).contains(&n) => {
                    Ok((n, false))
                }
                (Value::Null, _) => Err("max_completion_tokens"),
                _ => Err("max_tokens"),
            };
            match expected {
                Ok(tokens) => {
                    let r = result.unwrap();
                    prop_assert_eq!((r.max_tokens, r.max_tokens_all), tokens);
                }
                Err(field) => {
                    let error = result.unwrap_err();
                    prop_assert_eq!((error.status, error.param.as_deref()), (400, Some(field)));
                }
            }
        }

        #[test]
        fn moe_routes_require_chat_and_a_bounded_integer(
            k in count(MAX_THINK_MOE_TOP_K),
            norm in select(vec![Value::Null, Value::Bool(true), Value::Bool(false), Value::Int(0)]),
            kind in select(&["chat", "completion"]), wrapped in any::<bool>(),
        ) {
            let mut fields = dict! { "think_moe_top_k" => k.clone(), "think_moe_alpha_norm" => norm.clone() };
            if wrapped { fields = dict! { "extra_body" => fields }; }
            let result = request(fields, kind, &ValidateOptions::new("m"));
            let valid_k = matches!(k, Value::Int(1..=32)) && kind == "chat";
            let bad = if !k.is_null() && !valid_k {
                Some("think_moe_top_k")
            } else if !norm.is_null() && (!valid_k || !matches!(norm, Value::Bool(_))) {
                Some("think_moe_alpha_norm")
            } else {
                None
            };
            if let Some(field) = bad {
                let error = result.unwrap_err();
                prop_assert_eq!((error.status, error.param.as_deref()), (400, Some(field)));
            } else {
                let r = result.unwrap();
                prop_assert_eq!(r.think_moe_top_k, crate::pyval::as_int(Some(&k)));
                prop_assert_eq!(r.think_moe_alpha_norm, matches!(norm, Value::Bool(true)));
            }
        }

        #[test]
        fn penalty_aliases_merge_only_equal_numbers(
            flat in select(&["repeat_penalty", "repetition_penalty"]),
            nested in select(&["repeat_penalty", "repetition_penalty"]),
            n in 1i64..=2,
            duplicate in select(vec![Value::Float(1.0), Value::Int(2), Value::Bool(true), Value::Null]),
        ) {
            let body = dict! { flat => n, "extra_body" => dict! { nested => duplicate.clone() } };
            let result = request(body, "chat", &ValidateOptions::new("m"));
            if duplicate.is_null() || crate::pyval::as_f64(Some(&duplicate)) == Some(n as f64) {
                prop_assert_eq!(result.unwrap().repetition_penalty, n as f64);
            } else {
                let error = result.unwrap_err();
                prop_assert_eq!(error.status, 400);
                prop_assert!(matches!(error.param.as_deref(), Some("repeat_penalty" | "repetition_penalty")));
            }
        }
    }

    #[test]
    fn repeat_penalty_agrees_with_the_same_real_value_in_extra_body() {
        let body = dict! { "repeat_penalty" => 1, "extra_body" => dict! { "repeat_penalty" => 1.0 } };
        let merged = controls(&body).unwrap();
        assert!(matches!(merged["repetition_penalty"], Value::Int(1)));
    }
}
