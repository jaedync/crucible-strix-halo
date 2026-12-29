//! NemoChonk opens and closes its thought with control IDs. The server can close it as it does for the tag families.
use super::jobs::{turn, Jobs, Submissions, Turn, PROMPT};
use super::*;

pub(super) const CLOSE: [&str; 3] = ["\n\nTime ", "is up.", "[/THINK]"];

pub(super) struct Run {
    pub content: String,
    pub reasoning: String,
    pub reason: String,
    pub usage: Value,
    pub seen: Submissions,
    pub logs: Vec<String>,
}

/// A field of the one crucible_turn line.
pub(super) fn turn_field(run: &Run, key: &str) -> Option<Value> {
    let lines: Vec<_> = run.logs.iter().filter_map(|line| line.strip_prefix("crucible_turn ")).collect();
    assert_eq!(lines.len(), 1, "{:?}", run.logs);
    json(lines[0]).get(key).filter(|v| !v.is_null()).cloned()
}

pub(super) fn run_jobs(stream: bool, max_tokens: i64, room: i64, extra: &str, turns: &[Turn]) -> Run {
    let opt = ServiceOptions { thinking_answer_room: Some(room), ..Default::default() };
    run_with(stream, max_tokens, opt, extra, turns)
}

pub(super) fn run_with(stream: bool, max_tokens: i64, opt: ServiceOptions, extra: &str, turns: &[Turn]) -> Run {
    let options = if stream { r#","stream_options":{"include_usage":true}"# } else { "" };
    let body = json(&format!(
        r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max_tokens},"enable_thinking":true,"stream":{stream}{options}{extra}}}"#
    ));
    let seen = Submissions::default();
    let trace = serve_with(CHAT, &body, opt, |_| Jobs::new("nemochonk", turns, &CLOSE, false, seen.clone()));
    assert_eq!(trace.status, [200], "{:?} {:?}", trace.writes, trace.logs);
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let mut run = Run {
        content: String::new(),
        reasoning: String::new(),
        reason: String::new(),
        usage: Value::Null,
        seen,
        logs: trace.logs.clone(),
    };
    let bodies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
    for body in bodies {
        assert!(body.get("error").is_none(), "{body:?}");
        if let Some(choice) = body.get("choices").and_then(Value::as_list).and_then(|c| c.first()) {
            let part = choice.get("delta").or(choice.get("message")).unwrap();
            run.content += &text(part, "content");
            run.reasoning += &text(part, "reasoning_content");
            run.reason += &text(choice, "finish_reason");
        }
        if let Some(usage) = body.get("usage").filter(|u| !u.is_null()) {
            run.usage = usage.clone();
        }
    }
    run
}

pub(super) fn detail(run: &Run, key: &str) -> Option<Value> {
    run.usage.get("completion_tokens_details")?.get(key).cloned()
}

#[test]
fn a_long_nano_thought_closes_with_the_sentence_and_then_the_answer() {
    // The cap is 12 - 8 = 4 tokens: the marker and three words.
    let jobs = [turn(&["[THINK]", "a ", "b ", "c ", "d "], "stop"), turn(&["Done.", ""], "stop")];
    for stream in [false, true] {
        let run = run_jobs(stream, 12, 8, "", &jobs);
        assert_eq!(run.reasoning, "a b c \n\nTime is up.");
        assert_eq!((run.content.as_str(), run.reason.as_str()), ("Done.", "stop"));
        assert!(matches!(detail(&run, "reasoning_closed_at"), Some(Value::Int(4))), "{:?}", run.usage);
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("answer_room"));
        assert!(matches!(detail(&run, "reasoning_tokens"), Some(Value::Int(5))), "{:?}", run.usage);
        assert!(matches!(run.usage.get("completion_tokens"), Some(Value::Int(9))));
        let seen = run.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        // The continuation is the raw output: the native history has the same form.
        assert_eq!(seen[1].text, format!("{PROMPT}[THINK]a b c \n\nTime is up.[/THINK]"));
        assert_eq!(seen[1].request.max_tokens, 12 - 7);
        assert!(!seen[1].options.contains_key("think_cap"));
    }
}

#[test]
fn a_nano_thinking_budget_closes_the_block_the_same_way() {
    // A request budget is the cap, as --thinking-answer-room is for the tag families.
    let jobs = [turn(&["[THINK]", "a ", "b ", "c ", "d "], "stop"), turn(&["Done.", ""], "stop")];
    for stream in [false, true] {
        let run = run_with(stream, 12, ServiceOptions::default(), r#","max_thinking_tokens":4"#, &jobs);
        assert_eq!(run.reasoning, "a b c \n\nTime is up.");
        assert_eq!((run.content.as_str(), run.reason.as_str()), ("Done.", "stop"));
        assert!(matches!(detail(&run, "reasoning_closed_at"), Some(Value::Int(4))), "{:?}", run.usage);
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("max_thinking_tokens"));
        let seen = run.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[1].text, format!("{PROMPT}[THINK]a b c \n\nTime is up.[/THINK]"));
        assert_eq!(seen[1].request.max_tokens, 12 - 7);
    }
    // --max-thinking-tokens sets the same cap as the server default.
    let jobs = [turn(&["[THINK]", "a ", "b ", "c ", "d "], "stop"), turn(&["Done.", ""], "stop")];
    let opt = ServiceOptions { max_thinking_tokens: Some(4), ..Default::default() };
    let run = run_with(false, 12, opt, "", &jobs);
    assert!(matches!(detail(&run, "reasoning_closed_at"), Some(Value::Int(4))), "{:?}", run.usage);
    assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("max_thinking_tokens"));
}

#[test]
fn a_small_nano_room_still_gets_the_end_token_and_an_answer() {
    // The sentence does not fit beside an answer token, so the server writes only the end token.
    for (max_tokens, room) in [(7, 3), (7, 2), (6, 2), (5, 1), (3, 1), (3, 1024)] {
        let words = ["[THINK]", "a ", "b ", "c ", "d ", "e "];
        for stream in [false, true] {
            let run = run_jobs(stream, max_tokens, room, "", &[turn(&words, "stop"), turn(&["Done."], "length")]);
            let cap = (max_tokens - room.max(2)).max(1) as usize;
            assert_eq!(run.reasoning, words[1..cap].concat(), "{max_tokens} {room}");
            assert_eq!((run.content.as_str(), run.reason.as_str()), ("Done.", "length"));
            let seen = run.seen.lock().unwrap();
            assert_eq!(seen[1].text, format!("{PROMPT}{}[/THINK]", words[..cap].concat()));
            assert_eq!(seen[1].request.max_tokens, max_tokens - cap as i64 - 1);
        }
    }
}

#[test]
fn a_nano_reply_that_ends_its_thought_itself_keeps_one_job() {
    for pieces in [&["Plain ", "answer ", "text ", "goes ", "on."][..], &["[THINK]", "a", "[/THINK]", "Done", "."]] {
        for (room, stream) in [(8, false), (8, true), (0, false), (0, true)] {
            let mut pieces = pieces.to_vec();
            pieces.push("");
            let run = run_jobs(stream, 12, room, "", &[turn(&pieces, "stop")]);
            assert_eq!(run.seen.lock().unwrap().len(), 1);
            assert!(detail(&run, "reasoning_closed_at").is_none());
            assert_eq!(run.reason, "stop");
        }
    }
    // Room 0 is the default: a thought can use the complete limit.
    let run = run_jobs(true, 4, 0, "", &[turn(&["[THINK]", "a", "b", "c"], "length")]);
    assert_eq!((run.reasoning.as_str(), run.content.as_str(), run.reason.as_str()), ("abc", "", "length"));
}

#[test]
fn an_open_nano_call_in_the_thought_obeys_the_think_cap() {
    let tools = r#","tools":[{"type":"function","function":{"name":"ping"}}]"#;
    let call = ["[THINK]", "a", "[TOOL_CALLS]", "ping", "[ARGS]", "{}", ""];
    // A call inside [THINK] that finishes with EOS before the cap still emits tool_calls in one job.
    let run = run_jobs(false, 16, 8, tools, &[turn(&call, "stop")]);
    assert_eq!((run.reason.as_str(), run.seen.lock().unwrap().len()), ("tool_calls", 1));
    // A call inside [THINK] that exceeds the cap (12 - 8 = 4) closes at cap and flushes rehearsal to reasoning.
    for stream in [false, true] {
        let jobs = [turn(&call, "stop"), turn(&["Done.", ""], "stop")];
        let run = run_jobs(stream, 12, 8, tools, &jobs);
        assert_eq!((run.content.as_str(), run.reason.as_str()), ("Done.", "stop"));
        assert_eq!(run.seen.lock().unwrap().len(), 2);
        assert_eq!(run.reasoning, "a[TOOL_CALLS]ping\n\nTime is up.");
        assert!(matches!(detail(&run, "reasoning_closed_at"), Some(Value::Int(4))), "{:?}", run.usage);
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("answer_room"));
    }
    // Without tools the same marker is thought text, so the thought closes.
    let jobs = [turn(&call, "stop"), turn(&["Done.", ""], "stop")];
    let run = run_jobs(false, 12, 8, "", &jobs);
    assert_eq!((run.content.as_str(), run.reason.as_str()), ("Done.", "stop"));
    assert_eq!(run.reasoning, "aping\n\nTime is up.");
}

/// The end of turn that makes the calls of the reasoning real can be the token at the think cap. The thought then stays
/// open: a close would start a second answer after the calls.
#[test]
fn a_call_in_the_thought_that_ends_at_the_cap_ends_the_reply() {
    let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    let jobs = [turn(&["Plan. ", call, EOS], "stop"), turn(&[call, EOS], "stop")];
    for stream in [false, true] {
        let body = json(&format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":100,"enable_thinking":true,"stream":{stream},
                "tools":[{{"type":"function","function":{{"name":"ping"}}}}]}}"#
        ));
        let seen = Submissions::default();
        let opt = ServiceOptions { thinking_answer_room: Some(97), ..Default::default() };
        let trace = serve_with(CHAT, &body, opt, |_| {
            Jobs::new("qwen4", &jobs, &["Time is up.", "</think>"], false, seen.clone())
        });
        assert_eq!(seen.lock().unwrap().len(), 1);
        let all = trace.writes.concat();
        assert_eq!(all.matches(r#""name": "ping""#).count(), 1, "{all}");
        assert!(all.contains(r#""finish_reason": "tool_calls""#), "{all}");
    }
}

/// The end of turn ends the reply also when the guard does not keep it. A close would put the stop token in the next
/// prompt.
#[test]
fn a_stop_token_at_the_cap_never_starts_a_second_answer() {
    let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    let cases = [
        (true, ["Plan. ", "Done. ", EOS], "guard has no room before the cap"),
        (true, ["Plan. ", call, EOS], "call in the thought"),
        (false, ["Plan. ", "Done. ", EOS], "guard off"),
        (false, ["Plan. ", call, EOS], "guard off, call in the thought"),
    ];
    for (guard, pieces, note) in cases {
        for stream in [false, true] {
            let body = json(&format!(
                r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":100,"enable_thinking":true,"stream":{stream},
                    "tools":[{{"type":"function","function":{{"name":"ping"}}}}]}}"#
            ));
            let seen = Submissions::default();
            let opt = ServiceOptions { thinking_answer_room: Some(97), end_of_turn_guard: guard, ..Default::default() };
            let jobs = [turn(&pieces, "stop"), turn(&["Second.", EOS], "stop")];
            let close = ["Time is up.", "</think>"];
            let trace = serve_with(CHAT, &body, opt, |_| Jobs::new("qwen4", &jobs, &close, false, seen.clone()));
            assert_eq!(seen.lock().unwrap().len(), 1, "{note}");
            let all = trace.writes.concat();
            assert!(!all.contains("Second.") && !all.contains("Time is up."), "{note}: {all}");
        }
    }
}

#[test]
fn a_close_keeps_its_end_token_in_each_room() {
    for (close, room, end_id, kept) in [
        (vec![7, 8, 9], 6, None, vec![7, 8, 9]),
        (vec![7, 8, 9], 5, None, vec![9]),
        (vec![7, 8, 9], 3, None, vec![9]),
        (vec![7, 8, 9], 0, None, vec![9]),
        // Flash-Next close ends with `</think>` (8) followed by `\n\n` (9): keep `</think>`, not `\n\n`.
        (vec![7, 8, 9], 3, Some(8), vec![8]),
        (vec![7, 8, 9], 2, Some(8), vec![8]),
        (vec![7, 8, 9], 6, Some(8), vec![7, 8, 9]),
        (vec![7, 8, 9], 5, Some(8), vec![8]),
        (vec![9], 0, Some(9), vec![9]),
        (vec![], 0, Some(8), vec![]),
    ] {
        assert_eq!(shortest_close(close, room, end_id), kept, "{room} {end_id:?}");
    }
}

/// The first token is the marker, so the thought has no text when the server closes it.
#[test]
fn a_nano_close_directly_after_the_marker_is_in_the_usage() {
    let jobs = [turn(&["[THINK]", "a", "b"], "stop"), turn(&["Done.", ""], "stop")];
    for stream in [false, true] {
        let run = run_jobs(stream, 4, 3, "", &jobs);
        assert_eq!((run.reasoning.as_str(), run.content.as_str()), ("", "Done."));
        assert!(matches!(detail(&run, "reasoning_closed_at"), Some(Value::Int(1))), "{:?}", run.usage);
        assert_eq!(detail(&run, "reasoning_closed_by").unwrap().as_str(), Some("answer_room"));
    }
}

/// S2-F2: Flash-Next close ends with `</think>` followed by `\n\n`. Tight room must pick `</think>` (via `think_end_id`),
/// not the trailing `\n\n`, and `thinking_answer_room=1` must leave room for both the close token and an answer token.
#[test]
fn flash_next_tight_room_keeps_think_end_token_not_trailing_newlines() {
    let jobs = [turn(&["Plan.", "More."], "length"), turn(&["Answer.", EOS], "stop")];
    let body = json(
        r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":4,"enable_thinking":true,"stream":false}"#,
    );
    let seen = Submissions::default();
    let opt = ServiceOptions { thinking_answer_room: Some(1), ..Default::default() };
    let close = ["Time is up.\n", "</think>", "\n\n"];
    let trace = serve_with(CHAT, &body, opt, |_| {
        Jobs::new("qwen4", &jobs, &close, false, seen.clone()).with_think_end("</think>")
    });
    assert_eq!(seen.lock().unwrap().len(), 2, "must leave room for continuation answer");
    let reply = json(&trace.writes.concat());
    let msg = reply
        .get("choices")
        .and_then(Value::as_list)
        .and_then(|c| c.first())
        .and_then(|c| c.get("message"))
        .and_then(Value::as_dict)
        .unwrap();
    assert_eq!(msg.get("content").and_then(Value::as_str), Some("Answer."), "{reply:?}");
    assert_eq!(msg.get("reasoning_content").and_then(Value::as_str), Some("Plan.More."), "{reply:?}");
}

/// M1: `Service::skips_thinking()` must apply the same `Some(1) => Some(2)` `thinking_answer_room` upgrade
/// as `Service::think_cap()` so the boundary at `max_tokens = 257, room = 1, min_thinking_tokens = 256` matches.
#[test]
fn skips_thinking_upgrades_room_1_to_2_consistently_with_think_cap() {
    let seen = Submissions::default();
    let jobs = Arc::new(Jobs::new("qwen4", &[], &["Time is up.", "</think>"], false, seen));
    let opt = ServiceOptions {
        thinking_answer_room: Some(1),
        min_thinking_tokens: 256,
        ..Default::default()
    };
    let service = Service::new(jobs.clone(), jobs, opt, None, None, Arc::new(Recorder::default()));

    let mut req_257 = Request::new("chat", "qwen4", 257, 0);
    req_257.enable_thinking = true;
    assert_eq!(service.think_cap(&req_257).map(|c| c.tokens), Some(255));
    assert!(service.skips_thinking(&req_257), "257 - 2 = 255 < 256 must skip thinking");

    let mut req_258 = Request::new("chat", "qwen4", 258, 0);
    req_258.enable_thinking = true;
    assert_eq!(service.think_cap(&req_258).map(|c| c.tokens), Some(256));
    assert!(!service.skips_thinking(&req_258), "258 - 2 = 256 >= 256 must keep thinking");
}

#[test]
fn nemochonk_default_thinking_skips_below_min_thinking_tokens() {
    let seen = Submissions::default();
    let jobs = [turn(&["Direct answer.", ""], "stop")];
    let body = json(r#"{"messages":[{"role":"user","content":"Go"}],"max_tokens":128,"stream":false}"#);
    let opt = ServiceOptions {
        default_thinking: true,
        min_thinking_tokens: 256,
        ..Default::default()
    };
    let trace = serve_with(CHAT, &body, opt, |_| Jobs::new("nemochonk", &jobs, &CLOSE, false, seen.clone()));
    assert_eq!(trace.status, [200], "{:?}", trace.writes);
    let reply = trace.writes.concat();
    assert!(reply.contains(r#""reasoning_skipped_by": "min_thinking_tokens""#), "{reply}");
    assert!(reply.contains("Direct answer."), "{reply}");
    assert!(!seen.lock().unwrap()[0].request.enable_thinking);
}
