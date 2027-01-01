//! Integration tests for two-stage thinking-only loop rescue (Stage 1 DRY wire forwarding
//! and Stage 2 close_thinking escalation) across Qwen/tag and NemoChonk families.
use super::jobs::{turn, Jobs, Submissions};
use super::*;
use crate::thinking_loop;

const QWEN_CLOSE: [&str; 2] = ["\n\nTime is up.\n", "</think>"];
const NEMO_CLOSE: [&str; 3] = ["\n\nTime ", "is up.", "[/THINK]"];

fn loop_pieces(period: usize, count: usize, prefix: &str) -> Vec<String> {
    (0..count).map(|i| format!("{prefix}{} ", i % period)).collect()
}

fn reply_parts(stream: bool, trace: &Trace) -> (String, String, String, Value) {
    let bodies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let (mut content, mut reasoning, mut reason, mut usage) =
        (String::new(), String::new(), String::new(), Value::Null);
    for body in bodies {
        assert!(body.get("error").is_none(), "{body:?}");
        if let Some(choice) = body.get("choices").and_then(Value::as_list).and_then(|c| c.first()) {
            let part = choice.get("delta").or(choice.get("message")).unwrap();
            content += &text(part, "content");
            reasoning += &text(part, "reasoning_content");
            reason += &text(choice, "finish_reason");
        }
        if let Some(u) = body.get("usage").filter(|u| !u.is_null()) {
            usage = u.clone();
        }
    }
    (content, reasoning, reason, usage)
}

fn detail(usage: &Value, key: &str) -> Option<Value> {
    usage.get("completion_tokens_details")?.get(key).cloned()
}

fn check_stop_in_close(limit: i64, close: &[&str], forced: i64) {
    let turns = [turn(&["Plan"], "length"), turn(&["extra"], "stop")];
    for stream in [false, true] {
        let opts = if stream { r#", "stream_options":{"include_usage":true}"# } else { "" };
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"enable_thinking":true,"max_tokens":{limit},"max_thinking_tokens":1,"stop":["\n"],"stream":{stream}{opts}}}"#
        ));
        let seen = Submissions::default();
        let trace = serve(CHAT, &body, false, |_| Jobs::new("qwen4", &turns, close, false, seen.clone()));
        assert_eq!(trace.status, [200], "{:?}", trace.writes);
        let (content, _, reason, usage) = reply_parts(stream, &trace);
        assert_eq!((content.as_str(), reason.as_str()), ("X", "stop"));
        assert_eq!(seen.lock().unwrap().len(), 1, "a stop must prevent continuation");
        let line = trace.logs.iter().find_map(|s| s.strip_prefix("crucible_turn ")).unwrap();
        let logged = json(line);
        assert_eq!(logged.get("finish").and_then(Value::as_str), Some(reason.as_str()));
        assert_eq!(crate::pyval::as_int(logged.get("forced_tokens")), Some(forced));
        for counts in [&usage, &logged] {
            assert_eq!(crate::pyval::as_int(counts.get("completion_tokens")), Some(1 + forced));
        }
    }
}

#[test]
fn stop_in_close_with_answer_room() {
    // The splitter discards leading newlines. Keep one visible byte before the stop.
    check_stop_in_close(10, &["</think>", "X", "\n"], 3);
    check_stop_in_close(10, &["</think>", "X", "\n", "\n"], 3);
}

#[test]
fn stop_in_close_on_the_last_token() {
    check_stop_in_close(2, &["</think>X\n"], 1);
}

#[test]
fn a_client_that_leaves_during_the_close_gets_no_continuation() {
    let turns = [turn(&["Plan"], "length"), turn(&["extra"], "stop")];
    for stream in [false, true] {
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"enable_thinking":true,"max_tokens":10,"max_thinking_tokens":1,"stream":{stream}}}"#
        ));
        let seen = Submissions::default();
        serve(CHAT, &body, false, |record| {
            let mut jobs = Jobs::new("qwen4", &turns, &["</think>"], false, seen.clone());
            jobs.leaves = Some(record);
            jobs
        });
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "the engine got a job for a client that left");
        assert!(seen[0].job.cancelled.load(std::sync::atomic::Ordering::SeqCst));
    }
}

#[test]
fn stage2_closes_runaway_qwen_thinking_loop_and_delivers_answer() {
    let mut first_pieces = loop_pieces(8, 600, "loop");
    first_pieces.push(EOS.into());
    let refs: Vec<&str> = first_pieces.iter().map(String::as_str).collect();
    // Continuation repeats the exact same loop in the answer to prove Stage 2 never re-triggers outside thinking.
    let mut answer_pieces = loop_pieces(8, 96, "ans");
    answer_pieces.push(EOS.into());
    let ans_refs: Vec<&str> = answer_pieces.iter().map(String::as_str).collect();
    let jobs = [turn(&refs, "stop"), turn(&ans_refs, "stop")];

    for stream in [false, true] {
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Solve"}}],"max_tokens":900,"enable_thinking":true,"stream":{stream}{stream_opts}}}"#
        ));
        let seen = Submissions::default();
        // Room 0 exercises Stage 2 even when budget answer_room is disabled.
        let opt = ServiceOptions {
            thinking_answer_room: Some(0),
            thinking_loop_guard: true,
            ..Default::default()
        };
        let trace = serve_with(CHAT, &body, opt, |_| {
            Jobs::new("qwen4", &jobs, &QWEN_CLOSE, false, seen.clone()).with_think_end("</think>")
        });
        assert_eq!(trace.status, [200], "{:?} {:?}", trace.writes, trace.logs);
        let (content, _reasoning, reason, usage) = reply_parts(stream, &trace);
        assert_eq!(reason, "stop");
        assert!(content.starts_with("ans0 ans1 ans2 ans3"), "content={content:?}");
        assert_eq!(
            detail(&usage, "reasoning_closed_by").and_then(|v| v.as_str().map(str::to_string)),
            Some("loop_guard".into())
        );
        assert!(matches!(detail(&usage, "reasoning_closed_at"), Some(Value::Int(512))), "{usage:?}");

        // Exactly two jobs: initial thinking job carried thinking_dry, continuation job stripped it.
        let sub = seen.lock().unwrap();
        assert_eq!(sub.len(), 2);
        assert!(crucible_chat::value::py_eq(
            sub[0].options.get("thinking_dry").expect("thinking_dry option"),
            &thinking_loop::thinking_dry_spec(),
        ));
        assert!(!sub[1].options.contains_key("thinking_dry"));

        // Exactly one structured metric line for Stage 2, plus crucible_turn carrying loop_guard.
        let guard_logs: Vec<_> = trace.logs.iter().filter(|l| l.starts_with("crucible_thinking_loop_guard ")).collect();
        assert_eq!(guard_logs.len(), 1, "{:?}", trace.logs);
        let rec = pyjson::loads(guard_logs[0].strip_prefix("crucible_thinking_loop_guard ").unwrap()).unwrap();
        assert!(matches!(rec.get("completion_tokens"), Some(Value::Int(512))), "{rec:?}");
        assert!(matches!(rec.get("period"), Some(Value::Int(8))), "{rec:?}");
        assert!(matches!(rec.get("repeats"), Some(Value::Int(64))), "{rec:?}");
        let turn_logs: Vec<_> = trace.logs.iter().filter(|l| l.starts_with("crucible_turn ")).collect();
        assert_eq!(turn_logs.len(), 1, "{:?}", trace.logs);
        assert!(turn_logs[0].contains(r#""think_closed_by": "loop_guard""#), "{}", turn_logs[0]);
    }
}

#[test]
fn stage2_closes_runaway_nemochonk_thinking_loop_and_delivers_answer() {
    let mut first_pieces = vec!["[THINK]".to_string()];
    first_pieces.extend(loop_pieces(8, 600, "loop"));
    first_pieces.push(String::new());
    let refs: Vec<&str> = first_pieces.iter().map(String::as_str).collect();
    let jobs = [turn(&refs, "stop"), turn(&["Final answer.", ""], "stop")];

    for stream in [false, true] {
        let stream_opts = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Solve"}}],"max_tokens":900,"enable_thinking":true,"stream":{stream}{stream_opts}}}"#
        ));
        let seen = Submissions::default();
        let opt = ServiceOptions {
            thinking_answer_room: Some(0),
            thinking_loop_guard: true,
            ..Default::default()
        };
        let trace = serve_with(CHAT, &body, opt, |_| {
            Jobs::new("nemochonk", &jobs, &NEMO_CLOSE, false, seen.clone())
        });
        assert_eq!(trace.status, [200], "{:?} {:?}", trace.writes, trace.logs);
        let (content, _reasoning, reason, usage) = reply_parts(stream, &trace);
        assert_eq!((content.as_str(), reason.as_str()), ("Final answer.", "stop"));
        assert_eq!(
            detail(&usage, "reasoning_closed_by").and_then(|v| v.as_str().map(str::to_string)),
            Some("loop_guard".into())
        );
        // [THINK] marker is token 1 (skipped by guard), then 512 looped tokens -> closed at 513.
        assert!(matches!(detail(&usage, "reasoning_closed_at"), Some(Value::Int(513))), "{usage:?}");
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(
            trace.logs.iter().filter(|l| l.starts_with("crucible_thinking_loop_guard ")).count(),
            1
        );
    }
}

#[test]
fn guard_never_intervenes_in_answer_content_or_tool_arguments() {
    // 1. Identical 600-token period-8 repeating loop in final answer content after </think>.
    let mut pieces = vec!["Brief thought.".to_string(), "</think>".to_string()];
    pieces.extend(loop_pieces(8, 600, "ans"));
    pieces.push(EOS.into());
    let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
    let jobs = [turn(&refs, "stop")];

    let body = json(
        r#"{"messages":[{"role":"user","content":"Repeat"}],"max_tokens":900,"enable_thinking":true,"stream":false}"#,
    );
    let seen = Submissions::default();
    let opt = ServiceOptions { thinking_answer_room: Some(0), thinking_loop_guard: true, ..Default::default() };
    let trace = serve_with(CHAT, &body, opt.clone(), |_| {
        Jobs::new("qwen4", &jobs, &QWEN_CLOSE, false, seen.clone()).with_think_end("</think>")
    });
    assert_eq!(trace.status, [200]);
    let (content, reasoning, reason, usage) = reply_parts(false, &trace);
    assert_eq!((reasoning.as_str(), reason.as_str()), ("Brief thought.", "stop"));
    assert_eq!(content, loop_pieces(8, 600, "ans").concat());
    assert!(detail(&usage, "reasoning_closed_by").is_none());
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert!(trace.logs.iter().all(|l| !l.starts_with("crucible_thinking_loop_guard ")));

    // 2. Identical 600-token repeating loop inside answer when enable_thinking=false (no thinking_dry sent either!).
    let mut direct_pieces = loop_pieces(8, 600, "ans");
    direct_pieces.push(EOS.into());
    let direct_refs: Vec<&str> = direct_pieces.iter().map(String::as_str).collect();
    let direct_jobs = [turn(&direct_refs, "stop")];
    let direct_body = json(
        r#"{"messages":[{"role":"user","content":"Repeat"}],"max_tokens":900,"enable_thinking":false,"stream":false}"#,
    );
    let seen_direct = Submissions::default();
    let trace_direct = serve_with(CHAT, &direct_body, opt.clone(), |_| {
        Jobs::new("qwen4", &direct_jobs, &QWEN_CLOSE, false, seen_direct.clone()).with_think_end("</think>")
    });
    assert_eq!(trace_direct.status, [200]);
    assert_eq!(seen_direct.lock().unwrap().len(), 1);
    assert!(!seen_direct.lock().unwrap()[0].options.contains_key("thinking_dry"));
    assert!(trace_direct.logs.iter().all(|l| !l.starts_with("crucible_thinking_loop_guard ")));

    // 3. Identical 600-token repeating loop inside tool-call arguments after </think>.
    let mut tool_pieces = vec![
        "Call tool.".to_string(),
        "</think>".to_string(),
        "<tool_call>\n<function=echo>\n<parameter=text>".to_string(),
    ];
    tool_pieces.extend(loop_pieces(8, 600, "arg"));
    tool_pieces.push("</parameter>\n</function>\n</tool_call>".to_string());
    tool_pieces.push(EOS.into());
    let tool_refs: Vec<&str> = tool_pieces.iter().map(String::as_str).collect();
    let tool_jobs = [turn(&tool_refs, "stop")];
    let tool_body = json(
        r#"{"messages":[{"role":"user","content":"Call"}],"max_tokens":900,"enable_thinking":true,"stream":false,"tools":[{"type":"function","function":{"name":"echo","parameters":{"type":"object","properties":{"text":{"type":"string"}}}}}]}"#,
    );
    let seen_tool = Submissions::default();
    let trace_tool = serve_with(CHAT, &tool_body, opt, |_| {
        Jobs::new("qwen4", &tool_jobs, &QWEN_CLOSE, false, seen_tool.clone()).with_think_end("</think>")
    });
    assert_eq!(trace_tool.status, [200], "{:?}", trace_tool.writes);
    assert_eq!(seen_tool.lock().unwrap().len(), 1);
    assert!(trace_tool.writes.concat().contains(r#""finish_reason": "tool_calls""#));
    assert!(trace_tool.logs.iter().all(|l| !l.starts_with("crucible_thinking_loop_guard ")));
}

#[test]
fn guard_handles_tight_room_and_off_flag_cleanly() {
    let mut pieces = loop_pieces(8, 600, "loop");
    pieces.push(EOS.into());
    let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();

    // 1. max_tokens == 512 -> loop triggers at token 512 with room == 0 -> finishes cleanly with length, no panic.
    let body_tight = json(
        r#"{"messages":[{"role":"user","content":"Solve"}],"max_tokens":512,"enable_thinking":true,"stream":false}"#,
    );
    let seen_tight = Submissions::default();
    let opt_on = ServiceOptions { thinking_answer_room: Some(0), thinking_loop_guard: true, ..Default::default() };
    let trace_tight = serve_with(CHAT, &body_tight, opt_on, |_| {
        Jobs::new("qwen4", &[turn(&refs[..512], "length")], &QWEN_CLOSE, false, seen_tight.clone())
            .with_think_end("</think>")
    });
    assert_eq!(trace_tight.status, [200], "{:?} {:?}", trace_tight.writes, trace_tight.logs);
    let (_content, _reasoning, reason, _usage) = reply_parts(false, &trace_tight);
    assert_eq!(reason, "length");
    assert_eq!(seen_tight.lock().unwrap().len(), 1);
    assert_eq!(
        trace_tight.logs.iter().filter(|l| l.starts_with("crucible_thinking_loop_guard ")).count(),
        1
    );

    // 2. --thinking-loop-guard off disables both Stage 1 (thinking_dry) and Stage 2 (close_thinking).
    let body_off = json(
        r#"{"messages":[{"role":"user","content":"Solve"}],"max_tokens":700,"enable_thinking":true,"stream":false}"#,
    );
    let seen_off = Submissions::default();
    let opt_off = ServiceOptions {
        thinking_answer_room: Some(0),
        thinking_loop_guard: false,
        end_of_turn_guard: false,
        ..Default::default()
    };
    let trace_off = serve_with(CHAT, &body_off, opt_off, |_| {
        Jobs::new("qwen4", &[turn(&refs, "stop")], &QWEN_CLOSE, false, seen_off.clone()).with_think_end("</think>")
    });
    assert_eq!(trace_off.status, [200]);
    let sub = seen_off.lock().unwrap();
    assert_eq!(sub.len(), 1);
    assert!(!sub[0].options.contains_key("thinking_dry"));
    assert!(trace_off.logs.iter().all(|l| !l.starts_with("crucible_thinking_loop_guard ")));
}

#[test]
fn stage2_with_room_zero_emits_exactly_one_crucible_turn_under_backend_stamping() {
    use crate::sched::backend::{EngineConfig, Shared, SubmitOptions};
    use crate::sched::clock::SystemClock;
    use crate::sched::lines::CaptureSink;

    // M1 regression: when thinking_answer_room is 0 (cap=None) and the loop guard is armed,
    // the handler must pass log_turn=false on the first job so Shared::stamp never duplicates crucible_turn.
    let mut pieces = loop_pieces(8, 512, "loop");
    pieces.push(EOS.into());
    let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();

    // Case 1: tight room (max_tokens=512) -> Stage 2 fires on token 512, first job also receives done.
    let body_loop = json(
        r#"{"messages":[{"role":"user","content":"Solve"}],"max_tokens":512,"enable_thinking":true,"stream":false}"#,
    );
    let seen_loop = Submissions::default();
    let opt = ServiceOptions { thinking_answer_room: Some(0), thinking_loop_guard: true, ..Default::default() };
    let trace_loop = serve_with(CHAT, &body_loop, opt.clone(), |_| {
        Jobs::new("qwen4", &[turn(&refs[..512], "length")], &QWEN_CLOSE, false, seen_loop.clone())
            .with_think_end("</think>")
    });
    assert_eq!(trace_loop.status, [200]);
    let sub_loop = seen_loop.lock().unwrap();
    assert_eq!(sub_loop.len(), 1);
    assert!(
        matches!(sub_loop[0].options.get("log_turn"), Some(Value::Bool(false))),
        "first job must set log_turn=false when loop guard is armed: {:?}",
        sub_loop[0].options
    );
    let sink = Arc::new(CaptureSink::default());
    let shared = Shared::new(EngineConfig { context: 1024, ..Default::default() }, Arc::new(SystemClock), sink.clone());
    let sched_job = crate::sched::backend::build_job(
        &shared,
        &[1],
        &sub_loop[0].request,
        &SubmitOptions::from_dict(&sub_loop[0].options),
    )
    .unwrap();
    shared.stamp(
        &sched_job,
        Value::Dict(dict! {
            "event" => "done", "prompt_tokens" => 1i64, "completion_tokens" => 512i64, "finish_reason" => "length"
        }),
    );
    let backend_turns = sink.lines().into_iter().filter(|l| l.starts_with("crucible_turn ")).count();
    let handler_turns = trace_loop.logs.iter().filter(|l| l.starts_with("crucible_turn ")).count();
    assert_eq!(backend_turns + handler_turns, 1, "backend={backend_turns} handler={handler_turns}");

    // Case 2: normal completion without loop trigger under room=0 + loop_guard=on still emits exactly one turn.
    let body_ok = json(
        r#"{"messages":[{"role":"user","content":"Solve"}],"max_tokens":512,"enable_thinking":true,"stream":false}"#,
    );
    let seen_ok = Submissions::default();
    let trace_ok = serve_with(CHAT, &body_ok, opt, |_| {
        Jobs::new("qwen4", &[turn(&["Quick.", "</think>", "Done.", EOS], "stop")], &QWEN_CLOSE, false, seen_ok.clone())
            .with_think_end("</think>")
    });
    assert_eq!(trace_ok.status, [200]);
    let sub_ok = seen_ok.lock().unwrap();
    assert!(matches!(sub_ok[0].options.get("log_turn"), Some(Value::Bool(false))));
    let ok_sink = Arc::new(CaptureSink::default());
    let ok_shared =
        Shared::new(EngineConfig { context: 1024, ..Default::default() }, Arc::new(SystemClock), ok_sink.clone());
    let ok_job = crate::sched::backend::build_job(
        &ok_shared,
        &[1],
        &sub_ok[0].request,
        &SubmitOptions::from_dict(&sub_ok[0].options),
    )
    .unwrap();
    ok_shared.stamp(
        &ok_job,
        Value::Dict(dict! {
            "event" => "done", "prompt_tokens" => 1i64, "completion_tokens" => 4i64, "finish_reason" => "stop"
        }),
    );
    let ok_backend = ok_sink.lines().into_iter().filter(|l| l.starts_with("crucible_turn ")).count();
    let ok_handler = trace_ok.logs.iter().filter(|l| l.starts_with("crucible_turn ")).count();
    assert_eq!(ok_backend + ok_handler, 1, "backend={ok_backend} handler={ok_handler}");
}
