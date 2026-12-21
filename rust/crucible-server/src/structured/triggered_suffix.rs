//! Literal-only suffixes keep the grammar size independent of any client-supplied pattern syntax.
use super::const_string;
use crate::dict;
use crate::error::ApiError;
use crucible_chat::{Dict, Value};

const MAX_TRIGGER_BYTES: usize = 64;
const MAX_CHOICES: usize = 16;
const MAX_CHOICE_BYTES: usize = 32;

pub(super) fn format(spec: &Dict, field: &str) -> Result<Value, ApiError> {
    let invalid = |why: &str| ApiError::param(format!("{field} triggered_suffix {why}"), field);
    if !spec.keys().all(|key| matches!(key.as_str(), "type" | "trigger" | "choices")) {
        return Err(invalid("takes only trigger and choices."));
    }
    let trigger = spec
        .get("trigger")
        .and_then(Value::as_str)
        .filter(|s| {
            (1..=MAX_TRIGGER_BYTES).contains(&s.len())
                && !s.starts_with(' ')
                && s.bytes().all(|b| (b' '..=b'~').contains(&b))
        })
        .ok_or_else(|| invalid("needs a trigger of 1 to 64 printable ASCII characters without a leading space."))?;
    // A shared prefix and suffix could hide an earlier marker across the prose/trigger boundary.
    if (1..trigger.len()).any(|i| trigger.ends_with(&trigger[..i])) {
        return Err(invalid("needs a trigger that cannot overlap itself."));
    }
    let choices = spec
        .get("choices")
        .and_then(Value::as_list)
        .filter(|a| (1..=MAX_CHOICES).contains(&a.len()))
        .ok_or_else(|| invalid("needs a choices array of 1 to 16 labels."))?;
    let mut labels: Vec<&str> = Vec::with_capacity(choices.len());
    for choice in choices {
        let label = choice
            .as_str()
            .filter(|s| {
                (1..=MAX_CHOICE_BYTES).contains(&s.len())
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
            })
            .ok_or_else(|| {
                invalid("choices must each contain 1 to 32 ASCII letters, digits, underscores or hyphens.")
            })?;
        if label.contains(trigger) || labels.iter().any(|other| label.starts_with(other) || other.starts_with(label)) {
            return Err(invalid(
                "choices must be distinct. A label cannot contain the trigger or start with another label.",
            ));
        }
        labels.push(label);
    }
    // In xgrammar 0.2.9, triggered_tags with both flags set requires the tag at byte zero.
    // An excluded literal followed by that same required literal commits at its first occurrence.
    let alternatives = labels.into_iter().map(const_string).collect::<Vec<_>>();
    let elements = vec![
        Value::Dict(dict! {"type" => "any_text", "excludes" => vec![Value::str(trigger)]}),
        const_string(trigger),
        Value::Dict(dict! {"type" => "or", "elements" => alternatives}),
    ];
    Ok(Value::Dict(dict! {"type" => "sequence", "elements" => elements}))
}

#[cfg(test)]
mod tests {
    use crate::api::{validate_request, ValidateOptions};
    use crate::dict;
    use crate::error::ApiError;
    use crate::responses_api;
    use crate::structured::{compact, engine_constraint, testing::v};
    use crucible_chat::Value;
    use proptest::prelude::*;

    const VERDICT: &str = r#"{"type":"triggered_suffix","trigger":"VERDICT: ","choices":["PASS","FAIL"]}"#;

    fn wire(format: &Value, responses: bool, thinking: bool) -> Result<Value, ApiError> {
        let mut options = ValidateOptions::new("crucible");
        options.default_thinking = thinking;
        let body = if responses {
            options.format_field = responses_api::FORMAT_FIELD.into();
            responses_api::chat_body(&Value::Dict(dict! {
                "input" => "Review", "text" => dict! {"format" => format.clone()},
            }))?
        } else {
            Value::Dict(dict! {
                "messages" => v(r#"[{"role":"user","content":"Review"}]"#), "response_format" => format.clone(),
            })
        };
        let request = validate_request(&body, "chat", &options)?;
        Ok(engine_constraint(&request).expect("an enforced suffix"))
    }

    fn refused(format: &Value, part: &str) {
        for (responses, field) in [(false, "response_format"), (true, "text.format")] {
            let e = wire(format, responses, false).unwrap_err();
            assert_eq!((e.status, e.param.as_deref()), (400, Some(field)));
            assert!(e.message.contains(part), "{}", e.message);
        }
    }

    #[test]
    fn triggered_suffix_rejects_ambiguous_or_unbounded_specs() {
        for (key, values) in [
            (
                "trigger",
                vec![
                    Value::Null,
                    Value::Int(1),
                    Value::str(""),
                    Value::str(" "),
                    Value::str("\nA"),
                    Value::str("A\0"),
                    Value::str("aba"),
                    Value::str("雪"),
                    Value::str("x".repeat(64) + ":"),
                ],
            ),
            (
                "choices",
                vec![
                    Value::Null,
                    Value::str("PASS|FAIL"),
                    v("[]"),
                    v("[1]"),
                    v(r#"[""]"#),
                    v(r#"["PASS","PASS"]"#),
                    v(r#"["PASSED","PASS"]"#),
                    v(r#"["PASS\n"]"#),
                    v(r#"["PASS|FAIL"]"#),
                    Value::List(vec![Value::str("x".repeat(33))]),
                    Value::List((0..17).map(|i| Value::str(format!("X{i:02}"))).collect()),
                ],
            ),
        ] {
            for value in values {
                let mut format = v(VERDICT).as_dict().unwrap().clone();
                format.insert(key.into(), value);
                refused(&Value::Dict(format), key);
            }
        }
        for extra in ["regex", "schema", "format", "strict"] {
            let mut format = v(VERDICT).as_dict().unwrap().clone();
            format.insert(extra.into(), Value::str("(a+)+"));
            refused(&Value::Dict(format), "triggered_suffix");
        }
        refused(&v(r#"{"type":"triggered_suffix","trigger":"A","choices":["PASS"]}"#), "choices");
        refused(&v(r#"{"type":"triggered_suffix","trigger":"A"}"#), "choices");
        refused(&v(r#"{"type":"triggered_suffix","choices":["X"]}"#), "trigger");
    }

    #[test]
    fn triggered_suffix_requires_structured_chat_without_tools() {
        let mut body =
            dict! {"messages" => v(r#"[{"role":"user","content":"Review"}]"#), "response_format" => v(VERDICT)};
        let mut options = ValidateOptions::new("crucible");
        options.structured = false;
        let error = validate_request(&Value::Dict(body.clone()), "chat", &options).unwrap_err();
        assert_eq!((error.status, error.code.as_deref()), (400, Some("constraint_unsupported")));
        options.structured = true;
        body.insert("tools".into(), v(r#"[{"type":"function","function":{"name":"f"}}]"#));
        for choice in ["auto", "none", "required"] {
            body.insert("tool_choice".into(), Value::str(choice));
            let e = validate_request(&Value::Dict(body.clone()), "chat", &options).unwrap_err();
            assert_eq!((e.status, e.param.as_deref()), (400, Some("response_format")));
            assert!(e.message.contains("tools"));
        }
        let completion = Value::Dict(dict! {"prompt" => "Review", "response_format" => v(VERDICT)});
        assert_eq!(validate_request(&completion, "completion", &options).unwrap_err().status, 400);
    }

    proptest! {
        #[test]
        fn triggered_suffix_literals_survive_both_adapters(
            marker in "[A-Za-z][ -9;-~]{0,61}", choices in prop::collection::btree_set("[a-zA-Z0-9_-]{8}", 1..=16),
            thinking in any::<bool>(),
        ) {
            let trigger = format!("{marker}: ");
            let choices = choices.into_iter().map(Value::str).collect::<Vec<_>>();
            let format = Value::Dict(dict! {"type" => "triggered_suffix", "trigger" => &trigger, "choices" => choices.clone()});
            let chat = wire(&format, false, thinking).unwrap();
            let resp = wire(&format, true, thinking).unwrap();
            prop_assert_eq!(compact(&chat).unwrap(), compact(&resp).unwrap());
            prop_assert_eq!(chat.get("reasoning").unwrap().truthy(), thinking);
            let tag = v(chat.get("spec").unwrap().as_str().unwrap());
            let parts = tag.get("format").unwrap().get("elements").unwrap().as_list().unwrap();
            prop_assert_eq!(parts[0].get("excludes").unwrap().as_list().unwrap()[0].as_str(), Some(trigger.as_str()));
            prop_assert_eq!(parts[1].get("value").unwrap().as_str(), Some(trigger.as_str()));
            let alternatives = parts[2].get("elements").unwrap().as_list().unwrap();
            prop_assert_eq!(alternatives.len(), choices.len());
            for (node, choice) in alternatives.iter().zip(&choices) {
                prop_assert_eq!(node.get("type").unwrap().as_str(), Some("const_string"));
                prop_assert_eq!(node.get("value").unwrap().as_str(), choice.as_str());
            }
        }

        #[test]
        fn triggered_suffix_refuses_prefix_choices(prefix in "[A-Z]{1,16}", rest in "[A-Z]{0,16}") {
            let longer = format!("{prefix}{rest}");
            let format = Value::Dict(dict! {"type" => "triggered_suffix", "trigger" => "Result: ",
                "choices" => vec![Value::str(prefix), Value::str(longer)]});
            refused(&format, "choices");
        }
    }
}
