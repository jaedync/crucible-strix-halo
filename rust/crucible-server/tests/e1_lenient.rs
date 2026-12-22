//! E1 mirror tests of server/lenient.py (rust/crucible-server/src/lenient.rs). The Python tests of
//! server/tests/test_lenient_fields.py send a body through the handler; here the same body goes through the two steps
//! that the handler runs (Service.request_body: lenient_body with the mode on, then validate_request). A 200 there is an
//! Ok here with the Python Request, a 400 is the Python ApiError. Expected values are the Python outputs
//! (e1gen/gen_lenient.py).
mod e1_common;
use crucible_server::api::validate_request;
use crucible_server::error::ApiError;
use crucible_server::lenient::{self, lenient_body, log_line, resolve};
use crucible_server::request::Request;
#[allow(unused_imports)]
use e1_common::*;

/// Service.request_body, then validate_request(body, kind, "crucible").
// ApiError is large; the crate allows this lint too (src/lib.rs:7).
#[allow(clippy::result_large_err)]
fn served(body: &str, kind: &str, lenient_on: bool) -> Result<Request, ApiError> {
    let mut body = j(body);
    if lenient_on {
        body = lenient_body(body)?.0;
    }
    validate_request(&body, kind, &opts("crucible"))
}

#[track_caller]
fn check_served(body: &str, kind: &str, lenient_on: bool, expect: Expect) {
    match expect {
        Expect::Err(message, param, status) => {
            let e = served(body, kind, lenient_on).map(|r| r.model).unwrap_err();
            assert_eq!((e.message.as_str(), e.param.as_deref(), e.status), (message, param, status), "body {body}");
        }
        other => {
            // The Ok outcome: the same check as validate_request on the lenient body.
            let body = if lenient_on { dumps(&lenient_body(j(body)).unwrap().0) } else { body.to_string() };
            check(&body, kind, &opts("crucible"), other);
        }
    }
}

/// server/tests/test_lenient_fields.py::test_default_is_lenient[user,repeat_penalty,cache_prompt,typical_p,repeat_last_n]
#[test]
fn lenient_default_is_lenient() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "user": "u1"}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_penalty": 1.0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "cache_prompt": true}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "typical_p": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_off_is_strict[5 cases]
#[test]
fn lenient_off_is_strict() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "user": "u1"}"#,
        "chat",
        false,
        Expect::Err(
            "user is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("user"),
            400,
        ),
    );
    let r = served(r#"{"prompt":"hi","repeat_penalty":1.25}"#, "completion", false).unwrap();
    assert_eq!(r.repetition_penalty, 1.25);
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "cache_prompt": true}"#,
        "chat",
        false,
        Expect::Err(
            "cache_prompt is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("cache_prompt"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "typical_p": 1}"#,
        "chat",
        false,
        Expect::Err(
            "typical_p is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("typical_p"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64}"#,
        "chat",
        false,
        Expect::Err(
            "repeat_last_n is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("repeat_last_n"),
            400,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_the_service_default_is_the_serve_default
#[test]
fn lenient_the_service_default_is_the_serve_default() {
    assert!(resolve(None, None).unwrap());
    assert!(crucible_server::service::ServiceOptions::default().lenient_fields);
    const { assert!(lenient::DEFAULT) };
}

/// server/tests/test_lenient_fields.py::test_allow_listed_fields_are_ignored[15 cases]
#[test]
fn lenient_allow_listed_fields_are_ignored() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "user": "someone"}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "cache_prompt": true}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "metadata": {"a": "b"}}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "service_tier": "auto"}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "safety_identifier": "s1"}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "prompt_cache_key": "k"}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "mirostat_tau": 5.0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "mirostat_eta": 0.1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dynatemp_exponent": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "xtc_threshold": 0.1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_base": 1.75}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_allowed_length": 2}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_penalty_last_n": -1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": null}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_neutral_sampling_values_are_accepted[14 cases]
#[test]
fn lenient_neutral_sampling_values_are_accepted() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_penalty": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_penalty": 1.0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_penalty": null}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "typical_p": 1.0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "tfs_z": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "mirostat": 0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dynatemp_range": 0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "xtc_probability": 0.0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_multiplier": 0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "top_n_sigma": -1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "logit_bias": {}}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "ignore_eos": false}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_probs": 0}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "store": false}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_a_sampling_field_that_crucible_cannot_apply_is_refused_by_name[15 cases]
#[test]
fn lenient_a_sampling_field_that_crucible_cannot_apply_is_refused_by_name() {
    for value in ["1.1", "2.0"] {
        let raw = format!(r#"{{"prompt":"hi","repeat_penalty":{value}}}"#);
        assert_eq!(served(&raw, "completion", true).unwrap().repetition_penalty, value.parse::<f64>().unwrap());
    }
    for value in ["true", r#""1""#, "0", "2.1"] {
        let raw = format!(r#"{{"prompt":"hi","repeat_penalty":{value}}}"#);
        let error = served(&raw, "completion", true).unwrap_err();
        assert_eq!(error.param.as_deref(), Some("repetition_penalty"));
    }
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "typical_p": 0.9}"#, "chat", true, Expect::Err("typical_p must be 1 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("typical_p"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "mirostat": 2}"#, "chat", true, Expect::Err("mirostat must be 0 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("mirostat"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "tfs_z": 0.5}"#,
        "chat",
        true,
        Expect::Err(
            "tfs_z must be 1 or null. Crucible cannot apply another value, and it does not change sampling silently.",
            Some("tfs_z"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "xtc_probability": 0.1}"#, "chat", true, Expect::Err("xtc_probability must be 0 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("xtc_probability"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_multiplier": 0.8}"#, "chat", true, Expect::Err("dry_multiplier must be 0 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("dry_multiplier"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "top_n_sigma": 1.0}"#, "chat", true, Expect::Err("top_n_sigma must be -1 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("top_n_sigma"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "logit_bias": {"42": -100}}"#, "chat", true, Expect::Err("logit_bias must be {} or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("logit_bias"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "ignore_eos": true}"#, "chat", true, Expect::Err("ignore_eos must be false or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("ignore_eos"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_probs": 5}"#,
        "chat",
        true,
        Expect::Err(
            "n_probs must be 0 or null. Crucible cannot apply another value, and it does not change sampling silently.",
            Some("n_probs"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "store": true}"#, "chat", true, Expect::Err("store must be false or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("store"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dynatemp_range": 0.5}"#, "chat", true, Expect::Err("dynatemp_range must be 0 or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("dynatemp_range"), 400));
}

/// server/tests/test_lenient_fields.py::test_fields_that_change_the_output_stay_refused[6 cases]
#[test]
fn lenient_fields_that_change_the_output_stay_refused() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "functions": []}"#,
        "chat",
        true,
        Expect::Err(
            "functions is not supported, also with --lenient-fields: it changes the output.",
            Some("functions"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "function_call": "auto"}"#,
        "chat",
        true,
        Expect::Err(
            "function_call is not supported, also with --lenient-fields: it changes the output.",
            Some("function_call"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_predict": 8}"#,
        "chat",
        true,
        Expect::Err(
            "n_predict is not supported, also with --lenient-fields: it changes the output.",
            Some("n_predict"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "grammar": "root ::= \"a\""}"#,
        "chat",
        true,
        Expect::Err(
            "grammar is not supported, also with --lenient-fields: it changes the output.",
            Some("grammar"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "json_schema": {}}"#,
        "chat",
        true,
        Expect::Err(
            "json_schema is not supported, also with --lenient-fields: it changes the output.",
            Some("json_schema"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "samplers": ["top_k"]}"#,
        "chat",
        true,
        Expect::Err(
            "samplers is not supported, also with --lenient-fields: it changes the output.",
            Some("samplers"),
            400,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_completion_echo_is_refused_and_false_is_accepted
#[test]
fn lenient_completion_echo_is_refused_and_false_is_accepted() {
    check_served(r#"{"prompt": "x", "max_tokens": 4, "seed": 1, "echo": true}"#, "completion", true, Expect::Err("echo must be false or null. Crucible cannot apply another value, and it does not change sampling silently.", Some("echo"), 400));
    check_served(
        r#"{"prompt": "x", "max_tokens": 4, "seed": 1, "echo": false}"#,
        "completion",
        true,
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 4, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_known_fields_keep_their_checks
#[test]
fn lenient_known_fields_keep_their_checks() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "temperature": 9, "user": "u"}"#,
        "chat",
        true,
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 2.5}"#,
        "chat",
        true,
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
}

/// server/tests/test_lenient_fields.py::test_nested_objects_stay_strict
#[test]
fn lenient_nested_objects_stay_strict() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "stream_options": {"include_usage": true, "other": 1}}"#,
        "chat",
        true,
        Expect::Err(
            "stream_options accepts include_usage and include_obfuscation: false.",
            Some("stream_options"),
            400,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_the_log_names_the_ignored_fields_once_never_their_values
#[test]
fn lenient_the_log_names_the_ignored_fields_once_never_their_values() {
    let (_, ignored) = lenient_body(j(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "user": "VALUECANARY8812", "prompt_cache_key": "VALUECANARY8812", "metadata": {"x": "VALUECANARY8812"}, "repeat_penalty": 1}"#)).unwrap();
    assert_eq!(
        ignored,
        ["metadata".to_string(), "prompt_cache_key".to_string(), "user".to_string()]
    );
    let line = log_line(&ignored, None).unwrap();
    assert_eq!(
        line,
        "crucible_lenient {\"ignored\": [\"metadata\", \"prompt_cache_key\", \"user\"]}"
    );
    assert!(!line.contains("VALUECANARY8812"));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "user": "VALUECANARY8812", "prompt_cache_key": "VALUECANARY8812", "metadata": {"x": "VALUECANARY8812"}, "repeat_penalty": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_a_field_name_that_is_not_a_plain_name_is_refused_and_not_logged
#[test]
fn lenient_a_field_name_that_is_not_a_plain_name_is_refused_and_not_logged() {
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx": 1, "user": "u"}"#, "chat", true, Expect::Err("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"), 400));
    assert!(lenient_body(j(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx": 1, "user": "u"}"#)).is_err(), "no ignored list, so no log line");
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "bad name\n": 1, "user": "u"}"#, "chat", true, Expect::Err("bad name\n is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("bad name\n"), 400));
    assert!(lenient_body(j(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "bad name\n": 1, "user": "u"}"#)).is_err(), "no ignored list, so no log line");
}

/// server/tests/test_lenient_fields.py::test_output_controls_are_refused_with_the_mode_on[4 cases]
#[test]
fn lenient_output_controls_are_refused_with_the_mode_on() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "return_token_ids": true, "allowed_token_ids": [21]}"#,
        "chat",
        true,
        Expect::Err(
            "allowed_token_ids is not supported, also with --lenient-fields: it changes the output.",
            Some("allowed_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "return_token_ids": true, "stop_token_ids": [20]}"#,
        "chat",
        true,
        Expect::Err(
            "stop_token_ids is not supported, also with --lenient-fields: it changes the output.",
            Some("stop_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "return_token_ids": true, "min_tokens": 10}"#,
        "chat",
        true,
        Expect::Err(
            "min_tokens is not supported, also with --lenient-fields: it changes the output.",
            Some("min_tokens"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "return_token_ids": true, "guided_regex": "[0-9]+"}"#,
        "chat",
        true,
        Expect::Err(
            "guided_regex is not supported, also with --lenient-fields: it changes the output.",
            Some("guided_regex"),
            400,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_every_field_outside_the_allow_list_is_refused_in_both_modes[150 cases: strict, default, lenient]
#[test]
fn lenient_every_field_outside_the_allow_list_is_refused_in_both_modes() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "allowed_token_ids": [21]}"#,
        "chat",
        false,
        Expect::Err(
            "allowed_token_ids is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("allowed_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "allowed_token_ids": [21]}"#,
        "chat",
        true,
        Expect::Err(
            "allowed_token_ids is not supported, also with --lenient-fields: it changes the output.",
            Some("allowed_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "stop_token_ids": [20]}"#,
        "chat",
        false,
        Expect::Err(
            "stop_token_ids is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("stop_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "stop_token_ids": [20]}"#,
        "chat",
        true,
        Expect::Err(
            "stop_token_ids is not supported, also with --lenient-fields: it changes the output.",
            Some("stop_token_ids"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_tokens": 10}"#,
        "chat",
        false,
        Expect::Err(
            "min_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("min_tokens"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_tokens": 10}"#,
        "chat",
        true,
        Expect::Err(
            "min_tokens is not supported, also with --lenient-fields: it changes the output.",
            Some("min_tokens"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_regex": "[0-9]+"}"#,
        "chat",
        false,
        Expect::Err(
            "guided_regex is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("guided_regex"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_regex": "[0-9]+"}"#,
        "chat",
        true,
        Expect::Err(
            "guided_regex is not supported, also with --lenient-fields: it changes the output.",
            Some("guided_regex"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_json": {}}"#,
        "chat",
        false,
        Expect::Err(
            "guided_json is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("guided_json"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_json": {}}"#,
        "chat",
        true,
        Expect::Err(
            "guided_json is not supported, also with --lenient-fields: it changes the output.",
            Some("guided_json"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_choice": ["a"]}"#,
        "chat",
        false,
        Expect::Err(
            "guided_choice is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("guided_choice"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_choice": ["a"]}"#,
        "chat",
        true,
        Expect::Err(
            "guided_choice is not supported, also with --lenient-fields: it changes the output.",
            Some("guided_choice"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_grammar": "root ::= \"a\""}"#,
        "chat",
        false,
        Expect::Err(
            "guided_grammar is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("guided_grammar"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_grammar": "root ::= \"a\""}"#,
        "chat",
        true,
        Expect::Err(
            "guided_grammar is not supported, also with --lenient-fields: it changes the output.",
            Some("guided_grammar"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_decoding_backend": "x"}"#,
        "chat",
        false,
        Expect::Err(
            "guided_decoding_backend is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("guided_decoding_backend"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "guided_decoding_backend": "x"}"#, "chat", true, Expect::Err("guided_decoding_backend is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("guided_decoding_backend"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "structured_outputs": {}}"#,
        "chat",
        false,
        Expect::Err(
            "structured_outputs is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("structured_outputs"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "structured_outputs": {}}"#,
        "chat",
        true,
        Expect::Err(
            "structured_outputs is not supported, also with --lenient-fields: it changes the output.",
            Some("structured_outputs"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "bad_words": ["x"]}"#,
        "chat",
        false,
        Expect::Err(
            "bad_words is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("bad_words"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "bad_words": ["x"]}"#,
        "chat",
        true,
        Expect::Err(
            "bad_words is not supported, also with --lenient-fields: it changes the output.",
            Some("bad_words"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "logits_processors": []}"#,
        "chat",
        false,
        Expect::Err(
            "logits_processors is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("logits_processors"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "logits_processors": []}"#, "chat", true, Expect::Err("logits_processors is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("logits_processors"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "include_stop_str_in_output": true}"#,
        "chat",
        false,
        Expect::Err(
            "include_stop_str_in_output is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("include_stop_str_in_output"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "include_stop_str_in_output": true}"#, "chat", true, Expect::Err("include_stop_str_in_output is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("include_stop_str_in_output"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "skip_special_tokens": false}"#,
        "chat",
        false,
        Expect::Err(
            "skip_special_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("skip_special_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "skip_special_tokens": false}"#, "chat", true, Expect::Err("skip_special_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("skip_special_tokens"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "spaces_between_special_tokens": false}"#, "chat", false, Expect::Err("spaces_between_special_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.", Some("spaces_between_special_tokens"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "spaces_between_special_tokens": false}"#, "chat", true, Expect::Err("spaces_between_special_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("spaces_between_special_tokens"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "length_penalty": 1.0}"#,
        "chat",
        false,
        Expect::Err(
            "length_penalty is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("length_penalty"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "length_penalty": 1.0}"#, "chat", true, Expect::Err("length_penalty is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("length_penalty"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "use_beam_search": false}"#,
        "chat",
        false,
        Expect::Err(
            "use_beam_search is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("use_beam_search"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "use_beam_search": false}"#, "chat", true, Expect::Err("use_beam_search is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("use_beam_search"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "truncate_prompt_tokens": 8}"#,
        "chat",
        false,
        Expect::Err(
            "truncate_prompt_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("truncate_prompt_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "truncate_prompt_tokens": 8}"#, "chat", true, Expect::Err("truncate_prompt_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("truncate_prompt_tokens"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "prompt_logprobs": 1}"#,
        "chat",
        false,
        Expect::Err(
            "prompt_logprobs is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("prompt_logprobs"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "prompt_logprobs": 1}"#, "chat", true, Expect::Err("prompt_logprobs is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("prompt_logprobs"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_keep": 0}"#,
        "chat",
        false,
        Expect::Err(
            "min_keep is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("min_keep"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_keep": 0}"#, "chat", true, Expect::Err("min_keep is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("min_keep"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_keep": 0}"#,
        "chat",
        false,
        Expect::Err(
            "n_keep is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("n_keep"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_keep": 0}"#, "chat", true, Expect::Err("n_keep is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("n_keep"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_indent": 0}"#,
        "chat",
        false,
        Expect::Err(
            "n_indent is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("n_indent"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_indent": 0}"#, "chat", true, Expect::Err("n_indent is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("n_indent"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "t_max_predict_ms": 100}"#,
        "chat",
        false,
        Expect::Err(
            "t_max_predict_ms is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("t_max_predict_ms"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "t_max_predict_ms": 100}"#, "chat", true, Expect::Err("t_max_predict_ms is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("t_max_predict_ms"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "t_max_prompt_ms": 100}"#,
        "chat",
        false,
        Expect::Err(
            "t_max_prompt_ms is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("t_max_prompt_ms"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "t_max_prompt_ms": 100}"#, "chat", true, Expect::Err("t_max_prompt_ms is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("t_max_prompt_ms"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "lora": []}"#,
        "chat",
        false,
        Expect::Err(
            "lora is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("lora"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "lora": []}"#, "chat", true, Expect::Err("lora is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("lora"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "id_slot": 0}"#,
        "chat",
        false,
        Expect::Err(
            "id_slot is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("id_slot"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "id_slot": 0}"#, "chat", true, Expect::Err("id_slot is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("id_slot"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "post_sampling_probs": false}"#,
        "chat",
        false,
        Expect::Err(
            "post_sampling_probs is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("post_sampling_probs"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "post_sampling_probs": false}"#, "chat", true, Expect::Err("post_sampling_probs is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("post_sampling_probs"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_sequence_breakers": ["\n"]}"#,
        "chat",
        false,
        Expect::Err(
            "dry_sequence_breakers is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("dry_sequence_breakers"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "dry_sequence_breakers": ["\n"]}"#, "chat", true, Expect::Err("dry_sequence_breakers is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("dry_sequence_breakers"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "samplers": ["top_k"]}"#,
        "chat",
        false,
        Expect::Err(
            "samplers is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("samplers"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "samplers": ["top_k"]}"#,
        "chat",
        true,
        Expect::Err(
            "samplers is not supported, also with --lenient-fields: it changes the output.",
            Some("samplers"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "grammar": "root ::= \"a\""}"#,
        "chat",
        false,
        Expect::Err(
            "grammar is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("grammar"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "grammar": "root ::= \"a\""}"#,
        "chat",
        true,
        Expect::Err(
            "grammar is not supported, also with --lenient-fields: it changes the output.",
            Some("grammar"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "json_schema": {}}"#,
        "chat",
        false,
        Expect::Err(
            "json_schema is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("json_schema"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "json_schema": {}}"#,
        "chat",
        true,
        Expect::Err(
            "json_schema is not supported, also with --lenient-fields: it changes the output.",
            Some("json_schema"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_predict": 8}"#,
        "chat",
        false,
        Expect::Err(
            "n_predict is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("n_predict"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "n_predict": 8}"#,
        "chat",
        true,
        Expect::Err(
            "n_predict is not supported, also with --lenient-fields: it changes the output.",
            Some("n_predict"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "functions": []}"#,
        "chat",
        false,
        Expect::Err(
            "functions is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("functions"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "functions": []}"#,
        "chat",
        true,
        Expect::Err(
            "functions is not supported, also with --lenient-fields: it changes the output.",
            Some("functions"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "function_call": "auto"}"#,
        "chat",
        false,
        Expect::Err(
            "function_call is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("function_call"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "function_call": "auto"}"#,
        "chat",
        true,
        Expect::Err(
            "function_call is not supported, also with --lenient-fields: it changes the output.",
            Some("function_call"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "prediction": {}}"#,
        "chat",
        false,
        Expect::Err(
            "prediction is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("prediction"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "prediction": {}}"#,
        "chat",
        true,
        Expect::Err(
            "prediction is not supported, also with --lenient-fields: it changes the output.",
            Some("prediction"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "audio": {}}"#,
        "chat",
        false,
        Expect::Err(
            "audio is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("audio"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "audio": {}}"#,
        "chat",
        true,
        Expect::Err("audio is not supported, also with --lenient-fields: it changes the output.", Some("audio"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "web_search_options": {}}"#,
        "chat",
        false,
        Expect::Err(
            "web_search_options is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("web_search_options"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "web_search_options": {}}"#,
        "chat",
        true,
        Expect::Err(
            "web_search_options is not supported, also with --lenient-fields: it changes the output.",
            Some("web_search_options"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "ebnf": "x"}"#,
        "chat",
        false,
        Expect::Err(
            "ebnf is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("ebnf"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "ebnf": "x"}"#, "chat", true, Expect::Err("ebnf is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("ebnf"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "regex": "x"}"#,
        "chat",
        false,
        Expect::Err(
            "regex is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("regex"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "regex": "x"}"#, "chat", true, Expect::Err("regex is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("regex"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "zeta": 1}"#,
        "chat",
        false,
        Expect::Err(
            "zeta is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("zeta"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "zeta": 1}"#, "chat", true, Expect::Err("zeta is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("zeta"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_new_tokens": 1}"#,
        "chat",
        false,
        Expect::Err(
            "min_new_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("min_new_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "min_new_tokens": 1}"#, "chat", true, Expect::Err("min_new_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("min_new_tokens"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "max_new_tokens": 4}"#,
        "chat",
        false,
        Expect::Err(
            "max_new_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("max_new_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "max_new_tokens": 4}"#, "chat", true, Expect::Err("max_new_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("max_new_tokens"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "do_sample": false}"#,
        "chat",
        false,
        Expect::Err(
            "do_sample is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("do_sample"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "do_sample": false}"#, "chat", true, Expect::Err("do_sample is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("do_sample"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "watermark": false}"#,
        "chat",
        false,
        Expect::Err(
            "watermark is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("watermark"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "watermark": false}"#, "chat", true, Expect::Err("watermark is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("watermark"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "decoder_input_details": false}"#,
        "chat",
        false,
        Expect::Err(
            "decoder_input_details is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("decoder_input_details"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "decoder_input_details": false}"#, "chat", true, Expect::Err("decoder_input_details is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("decoder_input_details"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "top_n_tokens": 1}"#,
        "chat",
        false,
        Expect::Err(
            "top_n_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("top_n_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "top_n_tokens": 1}"#, "chat", true, Expect::Err("top_n_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("top_n_tokens"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "verbosity": "low"}"#,
        "chat",
        false,
        Expect::Err(
            "verbosity is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("verbosity"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "verbosity": "low"}"#, "chat", true, Expect::Err("verbosity is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("verbosity"), 400));
    for lenient in [false, true] {
        let empty = served(r#"{"prompt":"hi","reasoning":{}}"#, "completion", lenient).unwrap();
        assert!(!empty.enable_thinking);
        let err = served(r#"{"prompt":"hi","reasoning":{"unknown":true}}"#, "completion", lenient).unwrap_err();
        assert_eq!(err.param.as_deref(), Some("reasoning"));
    }
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "instructions": "x"}"#,
        "chat",
        false,
        Expect::Err(
            "instructions is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("instructions"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "instructions": "x"}"#, "chat", true, Expect::Err("instructions is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("instructions"), 400));
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "max_output_tokens": 4}"#,
        "chat",
        false,
        Expect::Err(
            "max_output_tokens is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("max_output_tokens"),
            400,
        ),
    );
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "max_output_tokens": 4}"#, "chat", true, Expect::Err("max_output_tokens is not supported, also with --lenient-fields: the mode ignores only the fields that cannot change the output (docs/OPENAI_CLIENTS.md).", Some("max_output_tokens"), 400));
}

#[test]
fn pi_prompt_cache_retention_is_a_lenient_hint_only() {
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"prompt_cache_retention":"24h"}"#;
    let (clean, ignored) = lenient_body(j(body)).unwrap();
    assert_eq!(ignored, ["prompt_cache_retention"]);
    assert!(clean.get("prompt_cache_retention").is_none());
    assert_eq!(served(body, "chat", true).unwrap().cache_control, "auto");
    let err = served(body, "chat", false).unwrap_err();
    assert_eq!((err.status, err.param.as_deref()), (400, Some("prompt_cache_retention")));
}

/// server/tests/test_lenient_fields.py::test_the_allow_list_is_the_three_tables
#[test]
fn lenient_the_allow_list_is_the_three_tables() {
    // The Rust tables hold the Python names and values.
    assert_eq!(
        lenient::IGNORED.iter().copied().collect::<std::collections::BTreeSet<_>>(),
        [
            "cache_prompt",
            "keep_alive",
            "metadata",
            "prompt_cache_key",
            "prompt_cache_retention",
            "safety_identifier",
            "service_tier",
            "user",
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(
        lenient::DEPENDENT.iter().copied().collect::<std::collections::BTreeSet<_>>(),
        [
            "dry_allowed_length",
            "dry_base",
            "dry_penalty_last_n",
            "dynatemp_exponent",
            "mirostat_eta",
            "mirostat_tau",
            "repeat_last_n",
            "xtc_threshold"
        ]
        .into_iter()
        .collect()
    );
    assert_eq!(
        lenient::REFUSED.to_vec(),
        vec![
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
            "bad_words"
        ]
    );
    for (name, value) in [
        ("typical_p", r#"1"#),
        ("tfs_z", r#"1"#),
        ("mirostat", r#"0"#),
        ("dynatemp_range", r#"0"#),
        ("xtc_probability", r#"0"#),
        ("dry_multiplier", r#"0"#),
        ("top_n_sigma", r#"-1"#),
        ("n_probs", r#"0"#),
        ("best_of", r#"1"#),
        ("logit_bias", r#"{}"#),
        ("ignore_eos", r#"false"#),
        ("echo", r#"false"#),
        ("store", r#"false"#),
        ("suffix", r#""""#),
        ("modalities", r#"["text"]"#),
    ] {
        let neutral = lenient::neutral_value(name).unwrap_or_else(|| panic!("{name} is not NEUTRAL in Rust"));
        assert_eq!(dumps(&neutral), dumps(&j(value)), "{name}");
    }
    for name in lenient::REFUSED {
        assert!(
            lenient::neutral_value(name).is_none()
                && !lenient::IGNORED.contains(&name)
                && !lenient::DEPENDENT.contains(&name)
        );
    }
    for name in ["presence_penalty", "frequency_penalty", "repetition_penalty", "temperature", "user"] {
        assert!(lenient::neutral_value(name).is_none(), "{name}");
    }
}

/// server/tests/test_lenient_fields.py::test_a_dependent_field_must_be_a_number[4 cases]
#[test]
fn lenient_a_dependent_field_must_be_a_number() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": true}"#,
        "chat",
        true,
        Expect::Err("repeat_last_n must be a number or null.", Some("repeat_last_n"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": "64"}"#,
        "chat",
        true,
        Expect::Err("repeat_last_n must be a number or null.", Some("repeat_last_n"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": [64]}"#,
        "chat",
        true,
        Expect::Err("repeat_last_n must be a number or null.", Some("repeat_last_n"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": {"n": 64}}"#,
        "chat",
        true,
        Expect::Err("repeat_last_n must be a number or null.", Some("repeat_last_n"), 400),
    );
}

/// server/tests/test_lenient_fields.py::test_no_ignored_field_no_line
#[test]
fn lenient_no_ignored_field_no_line() {
    let (_, ignored) =
        lenient_body(j(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42}"#))
            .unwrap();
    assert!(ignored.is_empty());
    assert_eq!(log_line(&ignored, None), None);
}

/// server/tests/test_lenient_fields.py::test_flag_and_environment[13 cases]
#[test]
fn lenient_flag_and_environment() {
    assert_eq!(resolve(None, None), Ok(true));
    assert_eq!(resolve(None, Some("")), Ok(true));
    assert_eq!(resolve(None, Some(" ")), Ok(true));
    assert_eq!(resolve(None, Some("1")), Ok(true));
    assert_eq!(resolve(None, Some("on")), Ok(true));
    assert_eq!(resolve(None, Some("true")), Ok(true));
    assert_eq!(resolve(None, Some("0")), Ok(false));
    assert_eq!(resolve(None, Some("off")), Ok(false));
    assert_eq!(resolve(None, Some("no")), Ok(false));
    assert_eq!(resolve(None, Some("false")), Ok(false));
    assert_eq!(resolve(Some("on"), Some("0")), Ok(true));
    assert_eq!(resolve(Some("off"), Some("1")), Ok(false));
    assert_eq!(resolve(Some("off"), None), Ok(false));
}

/// server/tests/test_lenient_fields.py::test_a_bad_environment_value_is_an_error
#[test]
fn lenient_a_bad_environment_value_is_an_error() {
    assert_eq!(
        resolve(None, Some("maybe")),
        Err("CRUCIBLE_LENIENT_FIELDS must be 1 or 0 (on, off, true, false).".to_string())
    );
}

/// server/tests/test_lenient_fields.py::test_a_window_with_an_active_penalty_is_refused[24 cases: 3 penalties, 4 windows, default and lenient]
#[test]
fn lenient_a_window_with_an_active_penalty_is_refused() {
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": 0}"#, "chat", true, Expect::Err("repeat_last_n must be null when presence_penalty is set: Crucible applies presence_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": 64}"#, "chat", true, Expect::Err("repeat_last_n must be null when presence_penalty is set: Crucible applies presence_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": -1}"#, "chat", true, Expect::Err("repeat_last_n must be null when presence_penalty is set: Crucible applies presence_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": 4096.0}"#, "chat", true, Expect::Err("repeat_last_n must be null when presence_penalty is set: Crucible applies presence_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "frequency_penalty": -0.3, "repeat_last_n": 0}"#, "chat", true, Expect::Err("repeat_last_n must be null when frequency_penalty is set: Crucible applies frequency_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "frequency_penalty": -0.3, "repeat_last_n": 64}"#, "chat", true, Expect::Err("repeat_last_n must be null when frequency_penalty is set: Crucible applies frequency_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "frequency_penalty": -0.3, "repeat_last_n": -1}"#, "chat", true, Expect::Err("repeat_last_n must be null when frequency_penalty is set: Crucible applies frequency_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "frequency_penalty": -0.3, "repeat_last_n": 4096.0}"#, "chat", true, Expect::Err("repeat_last_n must be null when frequency_penalty is set: Crucible applies frequency_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repetition_penalty": 1.1, "repeat_last_n": 0}"#, "chat", true, Expect::Err("repeat_last_n must be null when repetition_penalty is set: Crucible applies repetition_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repetition_penalty": 1.1, "repeat_last_n": 64}"#, "chat", true, Expect::Err("repeat_last_n must be null when repetition_penalty is set: Crucible applies repetition_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repetition_penalty": 1.1, "repeat_last_n": -1}"#, "chat", true, Expect::Err("repeat_last_n must be null when repetition_penalty is set: Crucible applies repetition_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
    check_served(r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repetition_penalty": 1.1, "repeat_last_n": 4096.0}"#, "chat", true, Expect::Err("repeat_last_n must be null when repetition_penalty is set: Crucible applies repetition_penalty over the whole output (repetition_penalty also over the prompt), with no window, and it does not change sampling silently.", Some("repeat_last_n"), 400));
}

/// server/tests/test_lenient_fields.py::test_a_window_with_neutral_penalties_is_ignored[6 cases]
#[test]
fn lenient_a_window_with_neutral_penalties_is_ignored() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64, "presence_penalty": 0, "frequency_penalty": 0.0, "repetition_penalty": 1}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64, "presence_penalty": null, "repetition_penalty": null}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repeat_last_n": 64}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_a_null_window_with_an_active_penalty_is_accepted[2 cases]
#[test]
fn lenient_a_null_window_with_an_active_penalty_is_accepted() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": null}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
}

/// server/tests/test_lenient_fields.py::test_strict_mode_refuses_any_window[2 cases]
#[test]
fn lenient_strict_mode_refuses_any_window() {
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "presence_penalty": 0.5, "repeat_last_n": 64}"#,
        "chat",
        false,
        Expect::Err(
            "repeat_last_n is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("repeat_last_n"),
            400,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "repetition_penalty": 1.1, "repeat_last_n": 64}"#,
        "chat",
        false,
        Expect::Err(
            "repeat_last_n is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("repeat_last_n"),
            400,
        ),
    );
}

#[test]
fn open_webui_top_level_think_alias() {
    // Open WebUI 0.14.2 sends top-level "think": false alongside mirostat: 0 and reasoning_effort: high.
    // Explicit reasoning_effort takes precedence over leaked think: false so thinking stays enabled.
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": false, "mirostat": 0, "reasoning_effort": "high", "stream": true}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": true, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "high", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    // Standalone think: false disables thinking cleanly.
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": false, "stream": true}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": true, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    // think: false alongside reasoning: {"effort": "high"} also keeps thinking enabled.
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": false, "reasoning": {"effort": "high"}}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "high", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": "high", "stream": true}"#,
        "chat",
        true,
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 16, "spec": 7, "stream": true, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 42, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "high", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": "low", "reasoning_effort": "high"}"#,
        "chat",
        true,
        Expect::Err("Conflicting values for reasoning_effort.", Some("reasoning_effort"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": "bogus"}"#,
        "chat",
        true,
        Expect::Err("think must be a boolean or one of low, medium, high.", Some("think"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": true, "enable_thinking": false}"#,
        "chat",
        true,
        Expect::Err("Conflicting values for enable_thinking.", Some("enable_thinking"), 400),
    );
    check_served(
        r#"{"messages": [{"role": "user", "content": "hello"}], "max_tokens": 16, "seed": 42, "think": false, "enable_thinking": true}"#,
        "chat",
        true,
        Expect::Err("Conflicting values for enable_thinking.", Some("enable_thinking"), 400),
    );
}
