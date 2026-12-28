//! E1 mirror tests of server/http.py Service (rust/crucible-server/src/service.rs) and health_counts (handler.rs).
//! The Python tests build a Service with small fake backends and tokenizers, or send a body through the handler and read
//! the job that the backend got; here the same fakes (tests/e1_common/fakes.rs) go to Service.fit and Service.plan, and
//! the expected Request, prompt IDs and think cap are the Python outputs of the same calls (e1gen/gen_service.py).
mod e1_common;
use crucible_server::api::{MaxDefault, ServerDefaults};
use crucible_server::service::ServiceOptions;
use crucible_server::Value;
use e1_common::fakes::*;
#[allow(unused_imports)]
use e1_common::*;

#[test]
fn native_million_position_families_fit_without_yarn() {
    for family in ["inkling2", "muse_glimmer"] {
        for rope_reserve in [None, Some(32768)] {
            let mut tokenizer = FakeTokenizer::new(vec![1]);
            tokenizer.flags = vec![family];
            let options = ServiceOptions { rope_reserve, ..Default::default() };
            let (s, _) = service(FakeBackend::new(Value::Int(524_288)), tokenizer, options);
            let mut request = crucible_server::request::Request::new("chat", "m", 1, 0);
            request.max_tokens_all = true;
            let fitted = s.fit(&request, 262_144).unwrap();
            assert_eq!(fitted.max_tokens, 262_145, "{family} {rope_reserve:?}");
            assert!(fitted.rope_mode.is_none());
        }
    }
}

#[test]
fn skipped_thinking_rebases_near_greedy_tools_without_vendor_penalties() {
    let mut o = opts("crucible");
    o.defaults.non_thinking = Some(Box::new(ServerDefaults {
        temperature: 0.7, presence_penalty: 1.5, greedy_penalties: Some([0.25, 0.0, 1.0]), ..Default::default()
    }));
    let mut t = FakeTokenizer::new(vec![1]);
    t.has = vec!["think_close_ids"];
    let options = ServiceOptions {
        defaults: o.defaults.clone(), min_thinking_tokens: 256, thinking_answer_room: Some(1024), ..Default::default()
    };
    let (s, _) = service(FakeBackend::new(Value::Int(512)), t, options);
    let r = validate(r#"{"messages":[{"role":"user","content":"Hi"}],"enable_thinking":true,
        "max_tokens":64,"tool_sampling":{"temperature":0.05}}"#, "chat", &o).unwrap();
    let (planned, _, _) = s.plan(&r).unwrap();
    assert!(!planned.enable_thinking);
    assert_eq!(planned.presence_penalty, 1.5);
    assert_eq!(planned.tool_sampling.unwrap().presence_penalty, 0.25);
}

/// server/tests/test_server_defaults.py::FitTest::test_max_takes_the_room_after_the_prompt
#[test]
fn server_defaults_max_takes_the_room_after_the_prompt() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 11, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 17249914338760034780, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_server_defaults.py::FitTest::test_clamp_flag_does_not_change_it
#[test]
fn server_defaults_clamp_flag_does_not_change_it() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                clamp_max_tokens: true,
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 11, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12866770159390261920, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_server_defaults.py::FitTest::test_a_prompt_that_fills_the_context_still_fails_as_before (the fit; the refusal is EngineBackend.submit)
#[test]
fn server_defaults_a_prompt_that_fills_the_context_still_fails_as_before() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 101).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 14298164203365253925, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 500).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 11147050183625315347, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_server_defaults.py::FitTest::test_a_request_with_its_own_count_is_not_filled
#[test]
fn server_defaults_a_request_with_its_own_count_is_not_filled() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 18140921625666834828, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_server_defaults.py::FitTest::test_the_same_service_keeps_other_requests_unchanged
#[test]
fn server_defaults_the_same_service_keeps_other_requests_unchanged() {
    let (s, _) = service(
        FakeBackend::new(Value::Int(100)),
        FakeTokenizer::new(vec![1]),
        ServiceOptions {
            defaults: ServerDefaults {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                max_tokens: MaxDefault::All,
                spec: 7,
                max_spec: 7,
                presence_penalty: 0.0,
                non_thinking: None,
                ..Default::default()
            },
            ..ServiceOptions::default()
        },
    );
    let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
            ..Default::default()
        };
        o
    })
    .unwrap();
    assert_eq!(s.fit(&r, 90).unwrap().max_tokens, 11);
    assert!(r.max_tokens_all, "fit returns a copy: the request object is never changed");
    assert_eq!(s.fit(&r, 10).unwrap().max_tokens, 91);
}

/// server/tests/test_server_defaults.py::ThinkingTest::test_the_think_cap_sees_the_final_count (the plan and the cap)
#[test]
fn server_defaults_the_think_cap_sees_the_final_count() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(2050)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 2048, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 14871525533254777803, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1536, "answer_room")));
    }
}

/// server/tests/test_server_defaults.py::ThinkingTest::test_a_small_context_leaves_the_answer_room_rule_unchanged (the plan and the cap)
#[test]
fn server_defaults_a_small_context_leaves_the_answer_room_rule_unchanged() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(42)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 40, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 17154039659412494232, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((30, "answer_room")));
    }
}

/// server/tests/test_turn_log.py::test_clamp_is_opt_in
#[test]
fn turn_log_clamp_is_opt_in() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions::default(),
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 64}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 6192510749336711839, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_turn_log.py::test_clamp_lowers_to_room
#[test]
fn turn_log_clamp_lowers_to_room() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 64}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 11, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12557418515267467271, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 5}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 90).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 5, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 8595752586679023119, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(100)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 64}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 101).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13936798958620994180, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::MaxRoomTest::test_max_keeps_a_prompt_that_fits_262144_plain
#[test]
fn yarn_host_max_keeps_a_prompt_that_fits_262144_plain() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 1000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 261145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 15080020245106179300, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 262144).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 15802150350383343482, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::MaxRoomTest::test_max_gives_a_longer_prompt_the_long_room
#[test]
fn yarn_host_max_gives_a_longer_prompt_the_long_room() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 300000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 224289, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1062101304387000593, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_240k_and_32k_is_yarn
#[test]
fn yarn_host_240k_and_32k_is_yarn() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 240000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 32000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1862028419353839105, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_100k_and_200k_is_plain_with_a_clamp
#[test]
fn yarn_host_100k_and_200k_is_plain_with_a_clamp() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 162145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5964767170893149871, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 200000, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                clamp_max_tokens: true,
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 162145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 11385074339081057271, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 200000, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_100k_and_no_max_tokens_is_plain
#[test]
fn yarn_host_100k_and_no_max_tokens_is_plain() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 128, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 16876457676576457092, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 162145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 16300864224327520399, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 424289, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_250k_and_8k_is_plain
#[test]
fn yarn_host_250k_and_8k_is_plain() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 250000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5162625780158993110, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_258k_and_8k_is_yarn
#[test]
fn yarn_host_258k_and_8k_is_yarn() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 258000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12360392920774953512, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_the_edges_of_the_reserve
#[test]
fn yarn_host_the_edges_of_the_reserve() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 40000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 229377).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 32768, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13921661897369088086, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 40000, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 40000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 229378).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 40000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1466483764895267664, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 300000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 224289, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 18237913454491630746, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 262144).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 262145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13919509865376515432, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_the_context_clamp_still_applies_to_yarn
#[test]
fn yarn_host_the_context_clamp_still_applies_to_yarn() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                clamp_max_tokens: true,
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 400000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 124289, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 16954534433533627407, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_host.py::ReplyReserveTest::test_no_reserve_keeps_todays_fit
#[test]
fn yarn_host_no_reserve_keeps_todays_fit() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(262144)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 200000}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 162145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 6274812838328522450, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(262144)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { clamp_max_tokens: true, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 100, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 15329176204505221851, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_yarn_request_mode.py::RequestModeTest::test_the_fit_decides_the_mode_once (Service.fit)
#[test]
fn yarn_request_mode_the_fit_decides_the_mode_once() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                rope_word: Some("auto:2".into()),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 32768}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 232000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 32768, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 6287110117030719326, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                rope_word: Some("auto:2".into()),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 200000}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 100000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 162145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 355314211109492402, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 200000, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                rope_word: Some("auto:2".into()),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 8000}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 250000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 8125546272145241175, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "plain", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                rope_reserve: Some(32768),
                rope_word: Some("auto:2".into()),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 8000}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 258000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 8000, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13506825205900456212, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { rope_reserve: Some(32768), rope_word: Some("auto:4".into()), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 64}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 600000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5264042152976841698, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn4", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { rope_reserve: Some(32768), rope_word: Some("auto:4".into()), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"prompt": "x", "max_tokens": 64}"#, "completion", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 300000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "completion", "model": "crucible", "max_tokens": 64, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": "x", "messages": [], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5706296588847944933, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": "yarn2", "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

#[test]
fn nemochonk_uses_the_native_million_positions_without_yarn() {
    let mut options = opts("nemochonk");
    options.defaults.max_tokens = MaxDefault::All;
    let request = validate(r#"{"prompt":[42]}"#, "completion", &options).unwrap();
    let mut tokenizer = FakeTokenizer::new(vec![42]);
    tokenizer.flags.push("nemochonk");
    let (s, _) = service(
        FakeBackend::new(Value::Int(1_048_576)),
        tokenizer,
        ServiceOptions { rope_word: Some("auto:4".into()), rope_reserve: Some(32_768), ..ServiceOptions::default() },
    );
    for n in [1, 262_144, 262_145, 1_048_576] {
        let fitted = s.fit(&request, n).unwrap();
        assert_eq!(fitted.max_tokens, 1_048_576 - n + 1);
        assert_eq!(fitted.rope_mode, None);
    }
}

#[test]
fn glm5next_max_room_fills_the_slot_across_the_flash_boundary() {
    let mut options = opts("glm-5.3-flash");
    options.defaults.max_tokens = MaxDefault::All;
    let request = validate(r#"{"messages":[{"role":"user","content":"hi"}]}"#, "chat", &options).unwrap();
    let explicit = validate(r#"{"prompt":[42],"max_tokens":512}"#, "completion", &options).unwrap();
    for context in [262_144, 524_288, 1_048_576] {
        let mut tokenizer = FakeTokenizer::new(vec![42; 262_144]);
        tokenizer.flags.push("glm5next");
        let (s, _) = service(FakeBackend::new(Value::Int(context)), tokenizer, ServiceOptions::default());
        let (planned, ids, _) = s.plan(&request).unwrap();
        assert_eq!(planned.max_tokens, context - ids.len() as i64 + 1);
        assert!(!planned.max_tokens_all);
        for n in (262_140..=262_150).chain([524_288, context - 1, context]).filter(|&n| n <= context) {
            let fitted = s.fit(&request, n).unwrap();
            assert_eq!(fitted.max_tokens, context - n + 1, "context {context}, prompt {n}");
            assert_eq!(s.fit(&explicit, n).unwrap().max_tokens, 512);
        }
    }
}

#[test]
fn glm5next_ignores_the_flash_yarn_reserve() {
    let mut options = opts("glm-5.3-flash");
    options.defaults.max_tokens = MaxDefault::All;
    let request = validate(r#"{"prompt":[42]}"#, "completion", &options).unwrap();
    let mut tokenizer = FakeTokenizer::new(vec![42]);
    tokenizer.flags.push("glm5next");
    let (s, _) = service(
        FakeBackend::new(Value::Int(524_288)),
        tokenizer,
        ServiceOptions { rope_word: Some("auto:2".into()), rope_reserve: Some(32_768), ..ServiceOptions::default() },
    );
    for n in [229_377, 229_378, 262_144, 524_288] {
        let fitted = s.fit(&request, n).unwrap();
        assert_eq!(fitted.max_tokens, 524_288 - n + 1);
        assert_eq!(fitted.rope_mode, None);
        assert_eq!(fitted.rope_clamped_from, 0);
    }
}

/// server/http.py Service.fit with a Qwen4 tokenizer (qwen4_format.MAX_POSITION_EMBEDDINGS = 1048576); server/tests/test_qwen4_format.py::test_main_routes_qwen4_to_crucible_qwen4_and_1m_native_ctx sets that context
#[test]
fn qwen4_max_room_uses_the_qwen4_native_positions() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(524288)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec!["qwen4"];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 1000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 523289, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 8821127462995711281, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec!["qwen4"];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 1000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1047577, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 5203191840329723567, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec!["qwen4"];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 300000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 748577, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13148110926371180106, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(262144)),
            {
                let mut t = FakeTokenizer::new(vec![1]);
                t.off_ids = None;
                t.has = vec!["think_close_ids"];
                t.flags = vec!["qwen4"];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"messages": [{"role": "user", "content": "hi"}]}"#, "chat", &{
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
                ..Default::default()
            };
            o
        })
        .unwrap();
        let out = s.fit(&r, 1000).unwrap();
        assert_request(
            &out,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 261145, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 13312539039256440922, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
    }
}

/// server/tests/test_min_thinking.py::RuleTest::test_the_rule_on_the_close_limit (think_budget.skips_thinking, crucible_chat::thinking)
#[test]
fn min_thinking_the_rule_on_the_close_limit() {
    assert!(crucible_chat::thinking::skips_thinking(256, None, None, 256));
    assert!(crucible_chat::thinking::skips_thinking(340, None, None, 256));
    assert!(!crucible_chat::thinking::skips_thinking(341, None, None, 256));
    assert!(crucible_chat::thinking::skips_thinking(1279, None, Some(1024), 256));
    assert!(!crucible_chat::thinking::skips_thinking(1280, None, Some(1024), 256));
    assert!(crucible_chat::thinking::skips_thinking(10, None, Some(5), 256));
}

/// server/tests/test_min_thinking.py::RuleTest::test_off_switches (crucible_chat::thinking)
#[test]
fn min_thinking_off_switches() {
    assert!(!crucible_chat::thinking::skips_thinking(256, None, None, 0));
    assert!(!crucible_chat::thinking::skips_thinking(256, Some(50), None, 256));
    assert!(!crucible_chat::thinking::skips_thinking(256, None, Some(0), 256));
}

/// server/tests/test_think_budget.py::ThinkCapTest::test_cap (crucible_chat::thinking::think_cap)
#[test]
fn think_budget_cap() {
    assert_eq!(
        crucible_chat::thinking::think_cap(32768, None, None).map(|c| (c.tokens, c.by)),
        Some((27853, "answer_room"))
    );
    assert_eq!(
        crucible_chat::thinking::think_cap(2048, None, None).map(|c| (c.tokens, c.by)),
        Some((1536, "answer_room"))
    );
    assert_eq!(
        crucible_chat::thinking::think_cap(256, None, None).map(|c| (c.tokens, c.by)),
        Some((192, "answer_room"))
    );
    assert_eq!(
        crucible_chat::thinking::think_cap(32768, Some(500), None).map(|c| (c.tokens, c.by)),
        Some((500, "max_thinking_tokens"))
    );
    assert_eq!(
        crucible_chat::thinking::think_cap(32768, Some(30000), None).map(|c| (c.tokens, c.by)),
        Some((30000, "max_thinking_tokens"))
    );
    assert_eq!(
        crucible_chat::thinking::think_cap(32768, Some(32000), None).map(|c| (c.tokens, c.by)),
        Some((31744, "answer_room"))
    );
    assert_eq!(crucible_chat::thinking::think_cap(32768, None, Some(0)).map(|c| (c.tokens, c.by)), None);
    assert_eq!(
        crucible_chat::thinking::think_cap(32768, Some(700), Some(0)).map(|c| (c.tokens, c.by)),
        Some((700, "max_thinking_tokens"))
    );
}

/// server/tests/test_min_thinking.py::ExactnessTest::test_a_large_max_tokens (the plan with the rule at 256 and at 0)
#[test]
fn min_thinking_a_large_max_tokens() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 8192, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8192, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((6964, "answer_room")));
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 8192, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 8192, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((6964, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::ExactnessTest::test_thinking_off (the plan with the rule at 256 and at 0)
#[test]
fn min_thinking_thinking_off() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": false, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": false, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_min_thinking.py::ExactnessTest::test_an_explicit_request_budget (the plan with the rule at 256 and at 0)
#[test]
fn min_thinking_an_explicit_request_budget() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "max_thinking_tokens": 100, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": 100, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((100, "max_thinking_tokens")));
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "max_thinking_tokens": 100, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": 100, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((100, "max_thinking_tokens")));
    }
}

/// server/tests/test_min_thinking.py::ExactnessTest::test_a_server_thinking_budget (the plan with the rule at 256 and at 0)
#[test]
fn min_thinking_a_server_thinking_budget() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, max_thinking_tokens: Some(100), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((100, "max_thinking_tokens")));
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, max_thinking_tokens: Some(100), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((100, "max_thinking_tokens")));
    }
}

/// server/tests/test_min_thinking.py::ExactnessTest::test_room_zero (the plan with the rule at 256 and at 0)
#[test]
fn min_thinking_room_zero() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, thinking_answer_room: Some(0), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, thinking_answer_room: Some(0), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_min_thinking.py::FinalCountTest::test_max_decides_with_the_context_room
#[test]
fn min_thinking_max_decides_with_the_context_room() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1100)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1093, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 17445116982850081324, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": "min_thinking_tokens", "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_min_thinking.py::FinalCountTest::test_max_with_a_large_room_keeps_thinking
#[test]
fn min_thinking_max_with_a_large_room_keeps_thinking() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(4000)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 3996, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12492269971843782676, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((2972, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::FinalCountTest::test_max_at_the_edge_uses_the_thinking_on_room
#[test]
fn min_thinking_max_at_the_edge_uses_the_thinking_on_room() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1284)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1280, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1875851793348188315, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((256, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::FinalCountTest::test_clamp_decides_with_the_clamped_count
#[test]
fn min_thinking_clamp_decides_with_the_clamped_count() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1100)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                clamp_max_tokens: true,
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 32768}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1093, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12357399012645297251, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": "min_thinking_tokens", "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_min_thinking.py::FitTest::test_both_fit_skips
#[test]
fn min_thinking_both_fit_skips() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(263)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, thinking_answer_room: Some(1024), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 12789621258546494168, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": "min_thinking_tokens", "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_min_thinking.py::FitTest::test_only_the_thinking_off_plan_overflows_keeps_thinking
#[test]
fn min_thinking_only_the_thinking_off_plan_overflows_keeps_thinking() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(260)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, thinking_answer_room: Some(1024), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 1666651564425633837, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::FitTest::test_the_thinking_on_plan_overflows_keeps_the_old_refusal (the plan; the 400 is the backend's)
#[test]
fn min_thinking_the_thinking_on_plan_overflows_keeps_the_old_refusal() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(259)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 256, thinking_answer_room: Some(1024), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1, "answer_room")));
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(259)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions { min_thinking_tokens: 0, thinking_answer_room: Some(1024), ..ServiceOptions::default() },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 7}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: None, ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 7, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::FitTest::test_max_with_an_overflowing_prompt_keeps_max_tokens_1_and_thinking
#[test]
fn min_thinking_max_with_an_overflowing_prompt_keeps_max_tokens_1_and_thinking() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(3)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 1, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 8364279220192794410, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1, "answer_room")));
    }
}

/// server/tests/test_min_thinking.py::FitTest::test_max_where_only_the_off_plan_overflows
#[test]
fn min_thinking_max_where_only_the_off_plan_overflows() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(7)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    max_tokens: MaxDefault::All,
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: None,
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(
            r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true}"#,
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
                    ..Default::default()
                };
                o
            },
        )
        .unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 3, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": true, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0, "seed": 14874084990456043867, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": null, "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            true,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), Some((1, "answer_room")));
    }
}

/// server/tests/test_qwen4_vendor_sampling.py (the --min-thinking-tokens skip with the vendor pair; Service.plan)
#[test]
fn qwen4_vendor_a_skipped_request_takes_the_non_thinking_defaults() {
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 1.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: Some(Box::new(ServerDefaults {
                        temperature: 0.7,
                        top_k: 20,
                        top_p: 0.8,
                        min_p: 0.0,
                        max_tokens: MaxDefault::Count(128),
                        spec: 7,
                        max_spec: 7,
                        presence_penalty: 1.5,
                        non_thinking: None,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 3}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: Some(Box::new(ServerDefaults { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 1.5, non_thinking: None, ..Default::default() })), ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "seed": 3, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": "min_thinking_tokens", "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": []}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
    {
        let (s, _) = service(
            FakeBackend::new(Value::Int(1048576)),
            {
                let mut t = FakeTokenizer::new(vec![10, 11, 12, 1, 1]);
                t.off_ids = Some(vec![10, 11, 12, 1, 1, 1, 1, 1]);
                t.has = vec!["think_close_ids"];
                t.flags = vec![];
                t
            },
            ServiceOptions {
                defaults: ServerDefaults {
                    temperature: 1.0,
                    top_k: 20,
                    top_p: 0.95,
                    min_p: 0.0,
                    max_tokens: MaxDefault::Count(128),
                    spec: 7,
                    max_spec: 7,
                    presence_penalty: 0.0,
                    non_thinking: Some(Box::new(ServerDefaults {
                        temperature: 0.7,
                        top_k: 20,
                        top_p: 0.8,
                        min_p: 0.0,
                        max_tokens: MaxDefault::Count(128),
                        spec: 7,
                        max_spec: 7,
                        presence_penalty: 1.5,
                        non_thinking: None,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                min_thinking_tokens: 256,
                thinking_answer_room: Some(1024),
                ..ServiceOptions::default()
            },
        );
        let r = validate(r#"{"model": "crucible", "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": true, "max_tokens": 256, "seed": 3, "temperature": 0.2}"#, "chat", &{ let mut o = opts("crucible"); o.defaults = ServerDefaults { temperature: 1.0, top_k: 20, top_p: 0.95, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 0.0, non_thinking: Some(Box::new(ServerDefaults { temperature: 0.7, top_k: 20, top_p: 0.8, min_p: 0.0, max_tokens: MaxDefault::Count(128), spec: 7, max_spec: 7, presence_penalty: 1.5, non_thinking: None, ..Default::default() })), ..Default::default() }; o }).unwrap();
        let (planned, ids, _) = s.plan(&r).unwrap();
        assert_eq!(ids, vec![10, 11, 12, 1, 1, 1, 1, 1]);
        assert_request(
            &planned,
            r#"{"kind": "chat", "model": "crucible", "max_tokens": 256, "spec": 7, "stream": false, "include_usage": false, "enable_thinking": false, "reasoning_effort": "xhigh", "return_token_ids": false, "prompt": null, "messages": [{"role": "user", "content": "Hi", "reasoning_content": ""}], "temperature": 0.2, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "seed": 3, "draft_q": 0.3, "draft_head": "64k", "mtp_prefix": 4096, "draft_adapt": null, "cache_control": "auto", "tools": [], "tool_choice": "auto", "parallel_tool_calls": true, "stop": [], "crucible_metrics": false, "preserve_thinking": null, "thinking_budget": null, "images": [], "top_logprobs": 0, "max_tokens_all": false, "thinking_skipped_by": "min_thinking_tokens", "ablate": false, "constraint": null, "render_tools": null, "effort_word": null, "rope_clamped_from": 0, "rope_mode": null, "presence_penalty": 1.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "penalty_prompt": null, "supplied_sampling": ["temperature"]}"#,
            false,
        );
        assert_eq!(s.think_cap(&planned).map(|c| (c.tokens, c.by)), None);
    }
}

/// server/tests/test_http_wait.py::test_requests_per_client_above_the_limit_get_429 (Service.admit_client)
#[test]
fn http_wait_requests_per_client_above_the_limit_get_429() {
    let (s, _) = service(
        FakeBackend::new(Value::Null),
        FakeTokenizer::new(vec![]),
        ServiceOptions { max_requests_per_client: 2, ..ServiceOptions::default() },
    );
    let a = Some("a".to_string());
    let p1 = s.admit_client(&a).unwrap().expect("permit 1");
    let _p2 = s.admit_client(&a).unwrap().expect("permit 2");
    expect_err(s.admit_client(&a), "This client has too many open requests. Try again later.", None, 429);
    let _pb = s.admit_client(&Some("b".to_string())).unwrap().expect("another address has its own count");
    drop(p1);
    let _p3 = s.admit_client(&a).unwrap().expect("permit after release");
}

/// server/tests/test_http_wait.py::test_requests_per_client_are_not_limited_by_default (Service.admit_client)
#[test]
fn http_wait_requests_per_client_are_not_limited_by_default() {
    let (s, _) = service(FakeBackend::new(Value::Null), FakeTokenizer::new(vec![]), ServiceOptions::default());
    for _ in 0..12 {
        assert!(s.admit_client(&Some("a".to_string())).unwrap().is_none());
    }
    assert!(s.client_requests().is_empty());
}

/// server/tests/test_ready_model.py::ReadyModel::test_token_events_use_the_engine_vocabulary
#[test]
fn ready_model_token_events_use_the_engine_vocabulary() {
    let mut b = FakeBackend::new(Value::Null);
    b.vocab = 248100;
    let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
    let r = validate(r#"{"prompt": [1], "max_tokens": 4}"#, "completion", &{
        let mut o = opts("crucible");
        o.vocab = 248100;
        o
    })
    .unwrap();
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": 248099}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Ok(Some(248099)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': 248099}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": 248100}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid token event.", 500)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': 248100}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": -1}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid token event.", 500)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': -1}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": true}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid token event.", 500)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': True}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": 5.0}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid token event.", 500)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': 5.0}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "token", "id": 5}"#), 4, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid token event.", 500)).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'token', 'id': 5}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": 1, "completion_tokens": 2, "finish_reason": "stop"}"#),
            2,
            1,
            &r,
            0
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Ok(None).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': 1, 'completion_tokens': 2, 'finish_reason': 'stop'}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": 1, "completion_tokens": 2, "finish_reason": "length"}"#),
            3,
            1,
            &r,
            1
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Ok(None).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': 1, 'completion_tokens': 2, 'finish_reason': 'length'}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": 1.0, "completion_tokens": 2, "finish_reason": "stop"}"#),
            2,
            1,
            &r,
            0
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Ok(None).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': 1.0, 'completion_tokens': 2, 'finish_reason': 'stop'}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": true, "completion_tokens": 2, "finish_reason": "stop"}"#),
            2,
            1,
            &r,
            0
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Ok(None).map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': True, 'completion_tokens': 2, 'finish_reason': 'stop'}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": 2, "completion_tokens": 2, "finish_reason": "stop"}"#),
            2,
            1,
            &r,
            0
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid completion event.", 500))
            .map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': 2, 'completion_tokens': 2, 'finish_reason': 'stop'}"
    );
    assert_eq!(
        s.validate_event(
            &d(r#"{"event": "done", "prompt_tokens": 1, "completion_tokens": 2, "finish_reason": "eos"}"#),
            2,
            1,
            &r,
            0
        )
        .map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid completion event.", 500))
            .map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'done', 'prompt_tokens': 1, 'completion_tokens': 2, 'finish_reason': 'eos'}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{"event": "other"}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid completion event.", 500))
            .map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{'event': 'other'}"
    );
    assert_eq!(
        s.validate_event(&d(r#"{}"#), 0, 1, &r, 0).map_err(|f| match f {
            crucible_server::error::Fail::Api(e) => (e.message, e.status),
            other => panic!("{other:?}"),
        }),
        Err(("The engine returned an invalid completion event.", 500))
            .map_err(|(m, s): (&str, u16)| (m.to_string(), s)),
        "{}",
        "{}"
    );
}

/// The existing session/context pair remains conditional. Load comes from the backend even without a context.
#[test]
fn health_counts_python_values() {
    {
        let mut b = FakeBackend::new(j(r#"100"#));
        b.session_counts = Some(j(r#"[2, 3]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(
            dumps(&Value::Dict(crucible_server::handler::health_counts(&s))),
            "{\"active\": 2, \"queued\": 0, \"sessions\": 3, \"context\": 100}"
        );
    }
    {
        let mut b = FakeBackend::new(j(r#"100"#));
        b.session_counts = None;
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), r#"{"active": 0, "queued": 0}"#);
    }
    {
        let mut b = FakeBackend::new(Value::Null);
        b.session_counts = Some(j(r#"[2, 3]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), r#"{"active": 2, "queued": 0}"#);
    }
    {
        let mut b = FakeBackend::new(j(r#"100.0"#));
        b.session_counts = Some(j(r#"[2, 3]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), r#"{"active": 2, "queued": 0}"#);
    }
    {
        let mut b = FakeBackend::new(j(r#"100"#));
        b.session_counts = Some(j(r#"[2, true]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), r#"{"active": 2, "queued": 0}"#);
    }
    {
        let mut b = FakeBackend::new(j(r#"true"#));
        b.session_counts = Some(j(r#"[2, 3]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(dumps(&Value::Dict(crucible_server::handler::health_counts(&s))), r#"{"active": 2, "queued": 0}"#);
    }
    {
        let mut b = FakeBackend::new(j(r#"7"#));
        b.session_counts = Some(j(r#"[2, 3, 4]"#));
        let (s, _) = service(b, FakeTokenizer::new(vec![]), ServiceOptions::default());
        assert_eq!(
            dumps(&Value::Dict(crucible_server::handler::health_counts(&s))),
            "{\"active\": 2, \"queued\": 0, \"sessions\": 3, \"context\": 7}"
        );
    }
}
