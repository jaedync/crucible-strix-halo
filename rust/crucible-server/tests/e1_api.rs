//! E1 mirror tests of server/api.py (rust/crucible-server/src/api.rs): validate_request, thinking_controls,
//! thinking_budget and ServerDefaults, as the Python unit tests call them. Each test names its Python original.
//! Every expected value is the Python output of the same call (e1gen/gen_api.py).
mod e1_common;
use crucible_server::api::{MaxDefault, ServerDefaults};
#[allow(unused_imports)]
use e1_common::*;

/// server/tests/test_api.py::ApiTests::test_greedy_and_defaults
#[test]
fn api_greedy_and_defaults() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_server_mtp_window_is_the_default_and_a_client_value_wins
#[test]
fn api_server_mtp_window_is_the_default_and_a_client_value_wins() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_mtp_prefix = 0;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 0, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_mtp_prefix = 256;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 256, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_mtp_prefix = 4096;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "mtp_prefix": 512}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_mtp_prefix = 0;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 512, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.default_mtp_prefix = 0;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 0, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_decode_off_switches
#[test]
fn api_decode_off_switches() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "spec": 0, "draft_head": "full", "draft_q": 0, "mtp_prefix": 0, "draft_adapt": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 0, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.0, "draft_head": "full", "mtp_prefix": 0, "draft_adapt": 0, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_tool_fields_and_decode_controls_coexist
#[test]
fn api_tool_fields_and_decode_controls_coexist() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0.7, "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}], "tool_choice": "required", "parallel_tool_calls": false, "seed": 97, "spec": 3, "draft_head": "full", "draft_q": 0, "mtp_prefix": 0, "draft_adapt": 0, "cache_control": "refresh", "stop": "END"}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 3, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hello", "reasoning_content": ""}], "temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 97, "draft_q": 0.0, "draft_head": "full", "mtp_prefix": 0, "draft_adapt": 0, "cache_control": "refresh", "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}], "tool_choice": "required", "parallel_tool_calls": false, "stop": ["END"], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": {"kind": "structural_tag", "spec": "{\"type\":\"structural_tag\",\"format\":{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=lookup>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</tool_call>\"]},\"end\":\"</function>\\n</tool_call>\"}}"}, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_decode_policy_limits
#[test]
fn api_decode_policy_limits() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_q": NaN}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_q must be a finite number in [0,1].", Some("draft_q"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_q": 1.00000001}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_q must be a finite number in [0,1].", Some("draft_q"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_q": -1}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_q must be a finite number in [0,1].", Some("draft_q"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_head": "bad"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_head must be full or 64k.", Some("draft_head"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "mtp_prefix": -1}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("mtp_prefix must be an integer in [0,262144].", Some("mtp_prefix"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "mtp_prefix": 262145}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("mtp_prefix must be an integer in [0,262144].", Some("mtp_prefix"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "mtp_prefix": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("mtp_prefix must be an integer in [0,262144].", Some("mtp_prefix"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_adapt": -1}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_adapt must be an integer in [0,1].", Some("draft_adapt"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_adapt": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_adapt must be an integer in [0,1].", Some("draft_adapt"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_adapt": null}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_adapt must be an integer in [0,1].", Some("draft_adapt"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_adapt": 1, "draft_head": "full"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("draft_adapt 1 requires the 64k head.", Some("draft_adapt"), 400),
    );
}

/// server/tests/test_api.py::ApiTests::test_engine_only_draft_fields_are_not_public
#[test]
fn api_engine_only_draft_fields_are_not_public() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "lookup": 7}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "lookup is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("lookup"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "lookup_min": 3}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "lookup_min is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("lookup_min"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "draft_value": 1}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "draft_value is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("draft_value"),
            400,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_unsupported_sampling_rejected
#[test]
fn api_unsupported_sampling_rejected() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "logit_bias": {"1": 2}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "logit_bias is not supported. Use temperature, top_k, top_p, min_p, and seed for sampling.",
            Some("logit_bias"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "repetition_penalty": 2.5}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "n": 2}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("n must be an integer in [1,1].", Some("n"), 400),
    );
}

/// server/tests/test_api.py::ApiTests::test_bad_content
#[test]
fn api_bad_content() {
    check(
        r#"{"model": "crucible", "messages": [], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("messages must be a nonempty list.", Some("messages"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "tool", "content": "x"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("messages[0] (tool) needs a tool_call_id.", Some("messages"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": "x"}]}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "This server runs without image input. Start it with --vision to send images.",
            Some("messages"),
            400,
        ),
    );
}

/// server/tests/test_api.py::ApiTests::test_bad_scalars
#[test]
fn api_bad_scalars() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 0, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("max_tokens must be an integer in [1,262144].", Some("max_tokens"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": true, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("max_tokens must be an integer in [1,262144].", Some("max_tokens"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "stream": "true"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("stream must be true or false.", Some("stream"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "spec": 8}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("spec must be an integer in [0,7].", Some("spec"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0, "enable_thinking": "false"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("enable_thinking must be true or false.", Some("enable_thinking"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": NaN}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
}

/// server/tests/test_api.py::ApiTests::test_wrong_model
#[test]
fn api_wrong_model() {
    check(
        r#"{"model": "other", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, "temperature": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("The loaded model is crucible.", Some("model"), 404),
    );
}

/// server/tests/test_api.py::ApiTests::test_completion
#[test]
fn api_completion() {
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_sampling_api.py::SamplingApiTests::test_all_sampling_fields
#[test]
fn sampling_all_sampling_fields() {
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7, "top_k": 50, "top_p": 0.9, "min_p": 0.05, "seed": 18446744073709551615}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.7, "top_k": 50, "top_p": 0.9, "min_p": 0.05, "seed": 18446744073709551615, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["min_p", "temperature", "top_k", "top_p"]}"#,
        ),
    );
}

/// server/tests/test_sampling_api.py::SamplingApiTests::test_greedy_default_is_unchanged
#[test]
fn sampling_greedy_default_is_unchanged() {
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    // type(request.seed) is int and 0 <= seed < 2**64: the Rust seed is a u64.
    let r = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8}"#, "completion", &opts("crucible"))
        .unwrap();
    let _: u64 = r.seed;
}

/// server/tests/test_sampling_api.py::SamplingApiTests::test_omitted_and_null_seeds_use_fresh_entropy
#[test]
fn sampling_omitted_and_null_seeds_use_fresh_entropy() {
    // Python patches secrets.randbits (123, 456, 789). Rust has no seam for it: the test checks that an omitted and a null
    // seed are both accepted and that three such requests draw fresh values (2**-64 chance of a false failure per pair).
    let o = opts("crucible");
    let first =
        validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7}"#, "completion", &o)
            .unwrap();
    let second =
        validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7}"#, "completion", &o)
            .unwrap();
    let third = validate(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0.7, "seed": null}"#,
        "completion",
        &o,
    )
    .unwrap();
    assert_ne!(first.seed, second.seed);
    assert_ne!(second.seed, third.seed);
    assert_ne!(first.seed, third.seed);
}

/// server/tests/test_sampling_api.py::SamplingApiTests::test_explicit_zero_seed_does_not_use_entropy
#[test]
fn sampling_explicit_zero_seed_does_not_use_entropy() {
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": 0}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_sampling_api.py::SamplingApiTests::test_invalid_sampling_fields
#[test]
fn sampling_invalid_sampling_fields() {
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 3}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": NaN}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 1{}}}"#,
            "0".repeat(1000)
        ),
        "completion",
        &opts("crucible"),
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "top_k": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_k must be an integer in [0,248320].", Some("top_k"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "top_k": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_k must be an integer in [0,248320].", Some("top_k"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "top_k": 248321}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_k must be an integer in [0,248320].", Some("top_k"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "top_p": 1.1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_p must be a finite number in [0,1].", Some("top_p"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "top_p": false}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_p must be a finite number in [0,1].", Some("top_p"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "min_p": -0.1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("min_p must be a finite number in [0,1].", Some("min_p"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "min_p": Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("min_p must be a finite number in [0,1].", Some("min_p"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("seed must be an integer in [0,18446744073709551615].", Some("seed"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("seed must be an integer in [0,18446744073709551615].", Some("seed"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": 1.5}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("seed must be an integer in [0,18446744073709551615].", Some("seed"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "seed": 18446744073709551616}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("seed must be an integer in [0,18446744073709551615].", Some("seed"), 400),
    );
}

/// server/tests/test_penalties.py::test_accepted_values_reach_the_request[chat,completion]
#[test]
fn penalties_accepted_values_reach_the_request() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -2}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": -2.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -0.5}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": -0.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 0.25}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.25, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 1}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 1.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 2.0}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 2.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": -2.0}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": -2.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": -1}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": -1.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": 0.5}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.5, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": 2}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 2.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 0.01}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 0.01, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 0.9}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 0.9, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1.1}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.1, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1.5}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.5, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 2}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 2.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1, "penalty_prompt": null, "supplied_sampling": ["presence_penalty"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -2}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": -2.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -0.5}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": -0.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 0.25}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.25, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 1}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 1.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 2.0}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 2.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": -2.0}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": -2.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": -1.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 0.5}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.5, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 2}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 2.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 0.01}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 0.01, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 0.9}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 0.9, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1.1}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.1, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1.5}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.5, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 2}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 2.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.1, "penalty_prompt": null, "supplied_sampling": ["presence_penalty", "temperature"]}"#,
        ),
    );
}

/// server/tests/test_penalties.py::test_neutral_and_null_are_the_request_without_the_field[chat,completion]
#[test]
fn penalties_neutral_and_null_are_the_request_without_the_field() {
    let o = opts("crucible");
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    let expected = eq_form(
        &validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7}"#,
            "chat",
            &o,
        )
        .unwrap(),
    );
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 0.0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -0.0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": null}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": 0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": 0.0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": -0.0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": null}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1.0}"#, "chat", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": null}"#, "chat", &o).unwrap()), &expected);
    let p = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -0.0}"#, "chat", &o).unwrap().presence_penalty;
    assert_eq!(p, 0.0);
    assert_eq!(p.signum(), 1.0, "math.copysign(1, presence_penalty) == 1");
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "hello", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    let expected = eq_form(
        &validate(
            r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7}"#,
            "completion",
            &o,
        )
        .unwrap(),
    );
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 0.0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -0.0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": null}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 0.0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": -0.0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": null}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1.0}"#, "completion", &o).unwrap()), &expected);
    assert_py_eq(&eq_form(&validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": null}"#, "completion", &o).unwrap()), &expected);
    let p = validate(r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -0.0}"#, "completion", &o).unwrap().presence_penalty;
    assert_eq!(p, 0.0);
    assert_eq!(p.signum(), 1.0, "math.copysign(1, presence_penalty) == 1");
}

/// server/tests/test_penalties.py::test_values_outside_the_range_are_refused[chat,completion]
#[test]
fn penalties_values_outside_the_range_are_refused() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": false}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": "0"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": ""}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": []}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": [0]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": {}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": NaN}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 8, "seed": 7, "presence_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": -2.01}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 2.5}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "presence_penalty": 100}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": false}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": "0"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": ""}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": []}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": [0]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": {}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": NaN}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": -Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 8, "seed": 7, "frequency_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": -3}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "frequency_penalty": 2.0001}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": false}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": "0"}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": ""}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": []}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": [0]}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": {}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": NaN}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": -Infinity}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "messages": [{{"role": "user", "content": "hi"}}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 0.0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": -0.0}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": -1}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 2.01}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 3}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1e-50}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 1e-38}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "seed": 7, "repetition_penalty": 0.0099}"#,
        "chat",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": false}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": "0"}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": ""}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": []}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": [0]}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": {}}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": NaN}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": -2.01}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 2.5}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "presence_penalty": 100}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("presence_penalty must be a finite number in [-2,2].", Some("presence_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": false}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": "0"}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": ""}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": []}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": [0]}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": {}}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": NaN}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": -Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": -3}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "frequency_penalty": 2.0001}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("frequency_penalty must be a finite number in [-2,2].", Some("frequency_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": false}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": "0"}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": ""}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": []}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": [0]}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": {}}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": NaN}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": -Infinity}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        &format!(
            r#"{{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1{}}}"#,
            "0".repeat(400)
        ),
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 0}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 0.0}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": -0.0}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 2.01}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 3}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1e-50}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 1e-38}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": "hello", "max_tokens": 8, "temperature": 0, "seed": 7, "repetition_penalty": 0.0099}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("repetition_penalty must be a finite number in [0.01,2].", Some("repetition_penalty"), 400),
    );
}

/// server/tests/test_logprobs.py::LogprobsApiTests::test_default_is_off
#[test]
fn logprobs_default_is_off() {
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": null, "top_logprobs": null}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
}

/// server/tests/test_logprobs.py::LogprobsApiTests::test_count_and_limits
#[test]
fn logprobs_count_and_limits() {
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 5, "seed": 3}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 3, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 5, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 0, "seed": 3}"#,
        "completion",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 3, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 1, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 21}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_logprobs must be an integer in [0,20].", Some("top_logprobs"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": -1}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_logprobs must be an integer in [0,20].", Some("top_logprobs"), 400),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 2, "temperature": 0, "logprobs": true, "top_logprobs": 5}"#,
        "completion",
        &opts("crucible"),
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": 5, "stream": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0.5, "logprobs": true, "top_logprobs": 5}"#,
        "completion",
        &opts("crucible"),
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0, "logprobs": true, "top_logprobs": true}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("top_logprobs must be an integer in [0,20].", Some("top_logprobs"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "x"}], "max_tokens": 1, "logprobs": true}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
}

/// server/tests/test_thinking.py::ThinkingControlsTest::test_server_default_applies_without_fields
#[test]
fn thinking_server_default_applies_without_fields() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = true;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_thinking.py::ThinkingControlsTest::test_every_client_shape
#[test]
fn thinking_every_client_shape() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": true}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": false}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "high"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "high", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "minimal"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "low", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "minimal", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "medium"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "medium", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "medium", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": null}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": false, "reasoning_effort": "high"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "high", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": false, "reasoning_effort": "low"}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "low", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": false, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "low", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = true;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": "none", "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": false}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = true;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_thinking.py::ThinkingControlsTest::test_invalid_and_conflicting_fields
#[test]
fn thinking_invalid_and_conflicting_fields() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "extreme"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err(
            "reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
            Some("reasoning_effort"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"add_vision_id": true}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err(
            "chat_template_kwargs supports enable_thinking, preserve_thinking, and reasoning_effort only.",
            Some("chat_template_kwargs"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": "on"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err(
            "chat_template_kwargs supports enable_thinking, preserve_thinking, and reasoning_effort only.",
            Some("chat_template_kwargs"),
            400,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "chat_template_kwargs": {"preserve_thinking": "yes"}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err("preserve_thinking must be true or false.", Some("preserve_thinking"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "chat_template_kwargs": {"enable_thinking": false}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err("enable_thinking and chat_template_kwargs.enable_thinking disagree.", Some("enable_thinking"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "high"}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o
        },
        Expect::Err(
            "reasoning_effort and chat_template_kwargs.reasoning_effort disagree.",
            Some("reasoning_effort"),
            400,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_the_served_ablated_name_selects_the_ablated_mode
#[test]
fn ablation_the_served_ablated_name_selects_the_ablated_mode() {
    check(
        r#"{"model": "crucible-abliterated", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible-abliterated", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": true, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_the_model_name_abhiterated_form_selects_the_ablated_mode
#[test]
fn ablation_the_model_name_abliterated_form_selects_the_ablated_mode() {
    check(
        r#"{"model": "qwen3.8-flash-next-abliterated", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "qwen3.8-flash-next-abliterated", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": true, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_the_body_field_selects_the_ablated_mode
#[test]
fn ablation_the_body_field_selects_the_ablated_mode() {
    check(
        r#"{"prompt": "x", "crucible_ablate": true}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": true, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_both_forms_together_select_the_ablated_mode
#[test]
fn ablation_both_forms_together_select_the_ablated_mode() {
    check(
        r#"{"model": "crucible-abliterated", "prompt": "x", "crucible_ablate": true}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible-abliterated", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": true, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_the_served_name_and_no_model_are_stock
#[test]
fn ablation_the_served_name_and_no_model_are_stock() {
    check(
        r#"{"model": "crucible", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"prompt": "x", "crucible_ablate": false}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_a_false_field_with_an_ablated_name_is_an_error
#[test]
fn ablation_a_false_field_with_an_ablated_name_is_an_error() {
    check(
        r#"{"model": "crucible-abliterated", "prompt": "x", "crucible_ablate": false}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err(
            "crucible_ablate false and the ablated model name disagree. Use one mode.",
            Some("crucible_ablate"),
            400,
        ),
    );
    check(
        r#"{"model": "qwen3.8-flash-next-abliterated", "prompt": "x", "crucible_ablate": false}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err(
            "crucible_ablate false and the ablated model name disagree. Use one mode.",
            Some("crucible_ablate"),
            400,
        ),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_the_field_must_be_a_boolean
#[test]
fn ablation_the_field_must_be_a_boolean() {
    check(
        r#"{"prompt": "x", "crucible_ablate": "true"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("crucible_ablate must be true or false.", Some("crucible_ablate"), 400),
    );
    check(
        r#"{"prompt": "x", "crucible_ablate": 1}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("crucible_ablate must be true or false.", Some("crucible_ablate"), 400),
    );
    check(
        r#"{"prompt": "x", "crucible_ablate": null}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("crucible_ablate must be true or false.", Some("crucible_ablate"), 400),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_an_unknown_model_name_is_still_a_404
#[test]
fn ablation_an_unknown_model_name_is_still_a_404() {
    check(
        r#"{"model": "other", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("The loaded model is crucible.", Some("model"), 404),
    );
    check(
        r#"{"model": "qwen3.8-flash-next", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("The loaded model is crucible.", Some("model"), 404),
    );
    check(
        r#"{"model": "crucible-ablated", "prompt": "x"}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.ablated_names =
                Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]);
            o.ablate_available = true;
            o
        },
        Expect::Err("The loaded model is crucible.", Some("model"), 404),
    );
}

/// server/tests/test_ablation.py::SelectionTests::test_an_ablated_request_on_a_stock_engine_is_a_clear_400
#[test]
fn ablation_an_ablated_request_on_a_stock_engine_is_a_clear_400() {
    check(r#"{"model": "crucible-abliterated", "prompt": "x"}"#, "completion", &{ let mut o = opts("crucible"); o.ablated_names = Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]); o.ablate_available = false; o }, Expect::Err("The ablated mode needs an engine that serves ablated requests on demand (CRUCIBLE_ABLATE_MODE=request). This engine serves the stock model only.", Some("model"), 400));
    check(r#"{"model": "qwen3.8-flash-next-abliterated", "prompt": "x"}"#, "completion", &{ let mut o = opts("crucible"); o.ablated_names = Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]); o.ablate_available = false; o }, Expect::Err("The ablated mode needs an engine that serves ablated requests on demand (CRUCIBLE_ABLATE_MODE=request). This engine serves the stock model only.", Some("model"), 400));
    check(r#"{"prompt": "x", "crucible_ablate": true}"#, "completion", &{ let mut o = opts("crucible"); o.ablated_names = Some(vec!["crucible-abliterated".to_string(), "qwen3.8-flash-next-abliterated".to_string()]); o.ablate_available = false; o }, Expect::Err("The ablated mode needs an engine that serves ablated requests on demand (CRUCIBLE_ABLATE_MODE=request). This engine serves the stock model only.", Some("model"), 400));
}

/// server/tests/test_server_defaults.py::ServerDefaultsRequestTests::test_no_flag_gives_the_request_that_the_server_always_made
#[test]
fn server_defaults_no_flag_gives_the_request_that_the_server_always_made() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "seed": 5}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "seed": 5}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    // The Python test builds the expected Request by hand: Request("chat", "crucible", 128, 7, ...) with seed 5.
    let mut expected = crucible_server::request::Request::new("chat", "crucible", 128, 7);
    expected.seed = 5;
    expected.messages = validate(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &opts("crucible"),
    )
    .unwrap()
    .messages;
    let got = validate(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "seed": 5}"#,
        "chat",
        &opts("crucible"),
    )
    .unwrap();
    assert_py_eq(&eq_form(&got), &eq_form(&expected));
    assert!(!expected.max_tokens_all);
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_defaults_fill_the_missing_fields
#[test]
fn server_defaults_defaults_fill_the_missing_fields() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "seed": 1}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05, "seed": 1, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_a_request_field_always_wins
#[test]
fn server_defaults_a_request_field_always_wins() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "temperature": 0, "top_k": 0, "top_p": 1, "min_p": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.05,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["min_p", "temperature", "top_k", "top_p"]}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "temperature": 1.5}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 1.5, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_a_bad_request_field_still_fails_with_a_default_set
#[test]
fn server_defaults_a_bad_request_field_still_fails_with_a_default_set() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "temperature": 3}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("temperature must be a finite number in [0,2].", Some("temperature"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "top_p": 2}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("top_p must be a finite number in [0,1].", Some("top_p"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "top_k": -1}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("top_k must be an integer in [0,248320].", Some("top_k"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "min_p": null}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 0.9,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("min_p must be a finite number in [0,1].", Some("min_p"), 400),
    );
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_scoring_request_without_temperature_stays_greedy
#[test]
fn server_defaults_scoring_request_without_temperature_stays_greedy() {
    check(
        r#"{"prompt": [1, 2, 3], "max_tokens": 1, "logprobs": true, "top_logprobs": 3}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 0.95, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 3, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"prompt": [1, 2, 3], "max_tokens": 1, "top_logprobs": 0}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 1, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_scoring_request_with_its_own_temperature_is_still_refused
#[test]
fn server_defaults_scoring_request_with_its_own_temperature_is_still_refused() {
    check(
        r#"{"prompt": [1, 2, 3], "max_tokens": 1, "logprobs": true, "temperature": 0.5}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
}

/// server/tests/test_server_defaults.py::SamplingDefaultsTest::test_logprobs_off_uses_the_default
#[test]
fn server_defaults_logprobs_off_uses_the_default() {
    check(
        r#"{"prompt": [1, 2, 3], "max_tokens": 1, "logprobs": false}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.6,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [1, 2, 3], "messages": [], "temperature": 0.6, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::DefaultMaxTokensTest::test_default_is_128_and_a_number_replaces_it
#[test]
fn server_defaults_default_is_128_and_a_number_replaces_it() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(4096),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 4096, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::DefaultMaxTokensTest::test_request_count_wins_and_keeps_its_rules
#[test]
fn server_defaults_request_count_wins_and_keeps_its_rules() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": 64}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("max_tokens must be an integer in [1,262144].", Some("max_tokens"), 400),
    );
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1, "max_completion_tokens": 1}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("Use max_tokens or max_completion_tokens, not both.", Some("max_tokens"), 400),
    );
}

/// server/tests/test_server_defaults.py::DefaultMaxTokensTest::test_max_marks_the_request
#[test]
fn server_defaults_max_marks_the_request() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 262144, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": true, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_server_defaults.py::DefaultMaxTokensTest::test_logprobs_without_a_count_is_refused_as_before
#[test]
fn server_defaults_logprobs_without_a_count_is_refused_as_before() {
    check(
        r#"{"prompt": [1, 2, 3], "logprobs": true}"#,
        "completion",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err(
            "logprobs needs a completion with max_tokens 1, temperature 0, and no stream.",
            Some("logprobs"),
            400,
        ),
    );
}

/// server/tests/test_server_defaults.py::ServerDefaultsRequestTests::test_top_k_default_is_capped_at_the_vocabulary
#[test]
fn server_defaults_top_k_default_is_capped_at_the_vocabulary() {
    check(
        r#"{"model": "crucible", "messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.vocab = 1000;
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 5000,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 1000, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_qwen4_vendor_sampling.py::test_flash_next_keeps_greedy_and_thinking_off (the validate_request part)
#[test]
fn qwen4_vendor_flash_next_keeps_greedy_and_thinking_off() {
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.default_thinking = false;
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 262144, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": true, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_qwen4_vendor_sampling.py::test_a_null_presence_penalty_gets_the_default
#[test]
fn qwen4_vendor_a_null_presence_penalty_gets_the_default() {
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}], "presence_penalty": null}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 7,
                max_spec: 7,
                presence_penalty: 1.5,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_qwen4_vendor_sampling.py::test_the_library_default_is_unchanged
#[test]
fn qwen4_vendor_the_library_default_is_unchanged() {
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_hy4_start.py::test_hy4_requests_get_spec_zero
#[test]
fn hy4_start_hy4_requests_get_spec_zero() {
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 0,
                max_spec: 0,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 0, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}], "spec": 0}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 0,
                max_spec: 0,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 0, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}], "spec": 7}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.defaults = ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::Count(128),
                spec: 0,
                max_spec: 0,
                presence_penalty: 0.0,
                non_thinking: None,
                output_sampling_preset: "none".into(),
            };
            o
        },
        Expect::Err("spec: this model has no draft head. Send spec 0 or no spec.", Some("spec"), 400),
    );
}

/// server/tests/test_hy4_start.py::test_flash_next_requests_keep_spec_seven
#[test]
fn hy4_start_flash_next_requests_keep_spec_seven() {
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "hi"}], "spec": 3}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 3, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_structured.py::StructuredRequestTests::test_logprobs_refused
#[test]
fn structured_logprobs_refused() {
    check(
        r#"{"prompt": "x", "max_tokens": 1, "logprobs": true, "response_format": {"type": "json_object"}}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("response_format is supported by chat completions only.", Some("response_format"), 400),
    );
}

/// server/tests/test_structured.py::test_tools_run_unconstrained
#[test]
fn structured_tools_run_unconstrained() {
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "required"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.structured = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "required", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "required"}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "required", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": {"kind": "structural_tag", "spec": "{\"type\":\"structural_tag\",\"format\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=get_weather>\\n\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<parameter=city>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</parameter>\"]},\"end\":\"\\n</parameter>\\n\"},{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=unit>\\n\"},{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"c\"},{\"type\":\"const_string\",\"value\":\"f\"}]},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]},{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=days>\\n\"},{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"integer\"},\"max_whitespace_cnt\":16},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]}}]},\"end\":\"</function>\\n</tool_call>\"},{\"type\":\"star\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"\\n\"},{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=get_weather>\\n\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<parameter=city>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</parameter>\"]},\"end\":\"\\n</parameter>\\n\"},{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=unit>\\n\"},{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"c\"},{\"type\":\"const_string\",\"value\":\"f\"}]},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]},{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=days>\\n\"},{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"integer\"},\"max_whitespace_cnt\":16},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]}}]},\"end\":\"</function>\\n</tool_call>\"}]}}]}}"}, "render_tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "auto"}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.structured = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "auto"}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": {"kind": "structural_tag", "spec": "{\"type\":\"structural_tag\",\"format\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"triggered_tags\",\"triggers\":[\"<tool_call>\"],\"tags\":[{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=get_weather>\\n\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<parameter=city>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</parameter>\"]},\"end\":\"\\n</parameter>\\n\"},{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=unit>\\n\"},{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"c\"},{\"type\":\"const_string\",\"value\":\"f\"}]},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]},{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=days>\\n\"},{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"integer\"},\"max_whitespace_cnt\":16},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]}}]},\"end\":\"</function>\\n</tool_call>\"}],\"at_least_one\":false,\"stop_after_first\":true},{\"type\":\"star\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"\\n\"},{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=get_weather>\\n\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<parameter=city>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</parameter>\"]},\"end\":\"\\n</parameter>\\n\"},{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=unit>\\n\"},{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"c\"},{\"type\":\"const_string\",\"value\":\"f\"}]},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]},{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=days>\\n\"},{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"integer\"},\"max_whitespace_cnt\":16},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]}}]},\"end\":\"</function>\\n</tool_call>\"}]}}]}}"}, "render_tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.structured = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [{"type": "function", "function": {"name": "get_weather", "strict": true, "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": {"kind": "structural_tag", "spec": "{\"type\":\"structural_tag\",\"format\":{\"type\":\"tag\",\"begin\":\"<tool_call>\\n<function=get_weather>\\n\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"tag\",\"begin\":\"<parameter=city>\\n\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"</parameter>\"]},\"end\":\"\\n</parameter>\\n\"},{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=unit>\\n\"},{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"c\"},{\"type\":\"const_string\",\"value\":\"f\"}]},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]},{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"<parameter=days>\\n\"},{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"integer\"},\"max_whitespace_cnt\":16},{\"type\":\"const_string\",\"value\":\"\\n</parameter>\\n\"}]}}]},\"end\":\"</function>\\n</tool_call>\"}}"}, "render_tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": "integer"}}, "required": ["city", "unit"], "additionalProperties": false}}}], "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_structured.py::test_response_format_refused
#[test]
fn structured_response_format_refused() {
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "json_object"}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.structured = false;
            o
        },
        Expect::Err("This engine has no structured output.", Some("response_format"), 400),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "Hi"}], "response_format": {"type": "text"}}"#,
        "chat",
        &{
            let mut o = opts("crucible");
            o.structured = false;
            o
        },
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}

/// server/tests/test_structured.py::test_bad_shapes (the completion case)
#[test]
fn structured_bad_shapes_completion() {
    check(
        r#"{"prompt": "x", "response_format": {"type": "json_object"}}"#,
        "completion",
        &opts("crucible"),
        Expect::Err("response_format is supported by chat completions only.", Some("response_format"), 400),
    );
}

/// server/tests/test_release_audit.py::test_unhashable_effort_is_a_400
#[test]
fn release_audit_unhashable_effort_is_a_400() {
    check(
        r#"{"messages": [{"role": "user", "content": "x"}], "reasoning_effort": []}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
            Some("reasoning_effort"),
            400,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "x"}], "reasoning_effort": {}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
            Some("reasoning_effort"),
            400,
        ),
    );
    check(
        r#"{"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"reasoning_effort": ["CANARY-release-audit-7731"]}}"#,
        "chat",
        &opts("crucible"),
        Expect::Err(
            "reasoning_effort must be off, none, minimal, low, medium, high, xhigh, or max.",
            Some("reasoning_effort"),
            400,
        ),
    );
}

/// server/tests/test_ready_model.py::test_requests_use_the_engine_vocabulary
#[test]
fn ready_model_requests_use_the_engine_vocabulary() {
    check(
        r#"{"prompt": [248099], "top_k": 248100}"#,
        "completion",
        &{
            let mut o = opts("m");
            o.vocab = 248100;
            o
        },
        Expect::Full(
            r#"{"kind": "completion", "model": "m", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": [248099], "messages": [], "temperature": 0.0, "top_k": 248100, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["top_k"]}"#,
        ),
    );
    check(
        r#"{"prompt": [248100]}"#,
        "completion",
        &{
            let mut o = opts("m");
            o.vocab = 248100;
            o
        },
        Expect::Err("prompt must be an integer in [0,248099].", Some("prompt"), 400),
    );
    check(
        r#"{"prompt": [1], "top_k": 248101}"#,
        "completion",
        &{
            let mut o = opts("m");
            o.vocab = 248100;
            o
        },
        Expect::Err("top_k must be an integer in [0,248100].", Some("top_k"), 400),
    );
}

/// server/tests/test_reasoning_alias.py::ReasoningAliasTests::test_issue_curl_body
#[test]
fn reasoning_alias_issue_curl_body() {
    check(
        r#"{"model": "crucible", "max_tokens": 32, "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello", "reasoning": "greet back", "reasoning_content": "greet back"}, {"role": "user", "content": "again"}]}"#,
        "chat",
        &opts("crucible"),
        Expect::Full(
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 32, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}, {"role": "assistant", "content": "hello", "reasoning_content": "greet back"}, {"role": "user", "content": "again", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
        ),
    );
}
