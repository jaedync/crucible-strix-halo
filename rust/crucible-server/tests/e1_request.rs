//! E1 parity tests of rust/crucible-server/src/request.rs (Request::new, to_value and from_value) and error.rs (ApiError).
//! No Python unit test targets server/api.py Request or ApiError alone; the expected values are the Python dataclass
//! fields and the ApiError attributes (e1gen/gen_wire.py).
mod e1_common;
use crucible_server::error::ApiError;
use crucible_server::request::Request;
use crucible_server::Value;
#[allow(unused_imports)]
use e1_common::*;

/// server/api.py Request(kind, model, max_tokens, spec, False, False, False, 'xhigh', False): the defaults
#[test]
fn request_new_has_the_dataclass_defaults() {
    let r = Request::new("completion", "crucible", 16, 3);
    // Python == (the int defaults 0 and 1 of temperature, top_p and min_p equal the Rust floats).
    assert_request(
        &r,
        r#"{"kind": "completion", "model": "crucible", "max_tokens": 16, "spec": 3, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [], "temperature": 0, "top_k": 0, "top_p": 1, "min_p": 0, "seed": 0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "loop_passes": 0, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": [], "output_sampling": null, "supplied_output_sampling": false, "thinking_requested": false, "in_thinking": null}"#,
        false,
    );
}

/// dataclasses.fields(server.api.Request): the names in order
#[test]
fn request_to_value_has_the_python_field_order() {
    let Value::Dict(d) = Request::new("chat", "m", 1, 0).to_value() else { panic!() };
    assert_eq!(
        d.keys().map(String::as_str).collect::<Vec<_>>(),
        vec![
            "kind",
            "model",
            "max_tokens",
            "spec",
            "stream",
            "include_usage",
            "enable_thinking",
            "reasoning_effort",
            "return_token_ids",
            "prompt",
            "messages",
            "temperature",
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
            "preserve_thinking",
            "thinking_budget",
            "images",
            "top_logprobs",
            "max_tokens_all",
            "thinking_skipped_by",
            "ablate",
            "loop_passes",
            "constraint",
            "render_tools",
            "effort_word",
            "rope_clamped_from",
            "rope_mode",
            "presence_penalty",
            "frequency_penalty",
            "repetition_penalty",
            "penalty_prompt",
            "supplied_sampling",
            "output_sampling",
            "supplied_output_sampling",
            "thinking_requested",
            "in_thinking"
        ]
    );
}

/// validate_request(body) and the Request fields (to_value, then from_value back)
#[test]
fn request_to_value_of_validated_requests() {
    {
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 4, "stop": ["x"], "temperature": 0.5, "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}"#, "chat", &opts("crucible")).unwrap();
        assert_eq!(
            dumps(&r.to_value()),
            dumps(&j(
                r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.5, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 4, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}], "tool_choice": "auto", "parallel_tool_calls": true, "stop": ["x"], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "loop_passes": 0, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"], "output_sampling": null, "supplied_output_sampling": false, "thinking_requested": false, "in_thinking": null}"#
            ))
        );
        let Value::Dict(d) = r.to_value() else { panic!() };
        assert_eq!(dumps(&Request::from_value(&d).unwrap().to_value()), dumps(&r.to_value()));
    }
    {
        let r = validate(
            r#"{"prompt": [1, 2], "max_tokens": 1, "seed": 9, "top_logprobs": 3, "return_token_ids": true}"#,
            "completion",
            &opts("crucible"),
        )
        .unwrap();
        assert_eq!(
            dumps(&r.to_value()),
            dumps(&j(
                r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": true, "prompt": [1, 2], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 9, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 3, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "loop_passes": 0, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": [], "output_sampling": null, "supplied_output_sampling": false, "thinking_requested": false, "in_thinking": null}"#
            ))
        );
        let Value::Dict(d) = r.to_value() else { panic!() };
        assert_eq!(dumps(&Request::from_value(&d).unwrap().to_value()), dumps(&r.to_value()));
    }
    {
        let r = validate(
            r#"{"prompt": "x", "max_tokens": 4, "seed": 1, "stream": true, "stream_options": {"include_usage": true}}"#,
            "completion",
            &opts("crucible"),
        )
        .unwrap();
        assert_eq!(
            dumps(&r.to_value()),
            dumps(&j(
                r#"{"kind": "completion", "model": "crucible", "max_tokens": 4, "spec": 7, "stream": true, "include_usage": true, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "loop_passes": 0, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": [], "output_sampling": null, "supplied_output_sampling": false, "thinking_requested": false, "in_thinking": null}"#
            ))
        );
        let Value::Dict(d) = r.to_value() else { panic!() };
        assert_eq!(dumps(&Request::from_value(&d).unwrap().to_value()), dumps(&r.to_value()));
    }
}

/// server/api.py ApiError(message, param=None, status=400, code=None, counts=None)
#[test]
fn api_error_attributes() {
    {
        let e = ApiError::new("Bad.");
        assert_eq!((e.to_string(), e.param.clone(), e.status, e.code.clone()), ("Bad.".to_string(), None, 400, None));
        assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
    }
    {
        let e = ApiError::param("Bad.", "messages");
        assert_eq!(
            (e.to_string(), e.param.clone(), e.status, e.code.clone()),
            ("Bad.".to_string(), Some("messages".to_string()), 400, None)
        );
        assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
    }
    {
        let e = ApiError::status("Gone.", 503);
        assert_eq!((e.to_string(), e.param.clone(), e.status, e.code.clone()), ("Gone.".to_string(), None, 503, None));
        assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
    }
    {
        let e = ApiError::new("Bad.").with_code("c1");
        assert_eq!(
            (e.to_string(), e.param.clone(), e.status, e.code.clone()),
            ("Bad.".to_string(), None, 400, Some("c1".to_string()))
        );
        assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
    }
    {
        let e = ApiError::new("Bad.").with_status(429);
        assert_eq!((e.to_string(), e.param.clone(), e.status, e.code.clone()), ("Bad.".to_string(), None, 429, None));
        assert!(e.counts.is_none() && e.kind.is_none() && e.headers.is_empty());
    }
}
