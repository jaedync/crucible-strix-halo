//! Hostile requests against the three thinking guards, on each API: a model that never stops its thought, at small and
//! moderate max_tokens. docs/THINKING_GUARDS.md states the rules that these tests hold.
use super::jobs::{turn, Jobs, Submissions, Turn};
use super::*;
use crucible_chat::thinking::{answer_room, room_floor};

const MESSAGES: &str = "/v1/messages";
const APIS: [&str; 3] = [CHAT, RESPONSES_PATH, MESSAGES];
const TAG_CLOSE: [&str; 2] = ["\n\nTime is up.\n", "</think>"];
const NANO_CLOSE: [&str; 3] = ["\n\nTime ", "is up.", "[/THINK]"];
/// The families that the server can close.
const FAMILIES: [&str; 5] = ["qwen4", "flashnext", "glm5next", "deepseekv41", "nemochonk"];

fn engine(family: &'static str, turns: &[Turn], seen: &Submissions) -> Jobs {
    if family == "nemochonk" {
        return Jobs::new(family, turns, &NANO_CLOSE, false, seen.clone());
    }
    Jobs::new(family, turns, &TAG_CLOSE, false, seen.clone()).with_think_end("</think>")
}

/// A thought of n tokens that does not end. repeat: the thought goes around the same 8 words.
fn thought(family: &str, n: usize, repeat: bool) -> Turn {
    let mut pieces: Vec<String> = (0..n).map(|i| format!("w{} ", if repeat { i % 8 } else { i })).collect();
    if family == "nemochonk" {
        pieces.insert(0, "[THINK]".into());
    }
    let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
    turn(&refs, "length")
}

fn answer(family: &str) -> Turn {
    turn(&["Done.", if family == "nemochonk" { "" } else { EOS }], "stop")
}

fn request(path: &str, max_tokens: usize, stream: bool, extra: &str) -> Value {
    json(&match path {
        RESPONSES_PATH => format!(
            r#"{{"input":"Go","max_output_tokens":{max_tokens},"reasoning":{{"effort":"high"}},"stream":{stream}{extra}}}"#
        ),
        MESSAGES => format!(
            r#"{{"model":"crucible","messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max_tokens},"thinking":{{"type":"adaptive"}},"stream":{stream}{extra}}}"#
        ),
        _ => format!(
            r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max_tokens},"enable_thinking":true,"stream":{stream}{}{extra}}}"#,
            if stream { r#","stream_options":{"include_usage":true}"# } else { "" }
        ),
    })
}

fn serve(path: &str, body: &Value, opt: ServiceOptions, jobs: Jobs) -> Trace {
    let trace = serve_with(path, body, opt, |_| jobs);
    assert_eq!(trace.status, [200], "{path} {:?} {:?}", trace.writes, trace.logs);
    trace
}

/// The largest output token count that the reply states.
fn output_tokens(trace: &Trace, stream: bool) -> i64 {
    fn find(v: &Value, best: &mut i64) {
        match v {
            Value::Dict(d) => {
                for (key, value) in d {
                    match value {
                        Value::Int(n) if key == "completion_tokens" || key == "output_tokens" => {
                            *best = (*best).max(*n)
                        }
                        other => find(other, best),
                    }
                }
            }
            Value::List(items) => items.iter().for_each(|item| find(item, best)),
            _ => {}
        }
    }
    let mut best = 0;
    let bodies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
    bodies.iter().for_each(|body| find(body, &mut best));
    best
}

fn defaults() -> ServiceOptions {
    // The options of a server that starts with no flags.
    ServiceOptions { min_thinking_tokens: 256, thinking_loop_guard: true, ..Default::default() }
}

#[test]
fn every_small_max_tokens_gets_thinking_and_an_answer_on_each_api() {
    for family in FAMILIES {
        for max in [3usize, 4, 7, 8, 9, 16, 30, 31, 64, 100, 128, 256, 340, 341, 512, 1024, 1025, 1279, 1280, 2048] {
            for path in APIS {
                for stream in [false, true] {
                    let note = format!("{family} {path} max_tokens={max} stream={stream}");
                    let seen = Submissions::default();
                    let turns = [thought(family, max, false), answer(family)];
                    let jobs = engine(family, &turns, &seen);
                    let trace = serve(path, &request(path, max, stream, ""), defaults(), jobs);
                    let all = trace.writes.concat();
                    assert!(all.contains("Done."), "{note}: no answer: {all}");
                    assert!(all.contains(r#""reasoning_closed_by": "answer_room""#), "{note}: no reason in the usage");
                    assert!(output_tokens(&trace, stream) <= max as i64, "{note}: more than max_tokens");
                    let seen = seen.lock().unwrap();
                    assert_eq!(seen.len(), 2, "{note}");
                    assert!(seen[0].request.thinking_skipped_by.is_none(), "{note}: the client asked for thinking");
                    let cap = (max as i64 - answer_room(max as i64, None)).max(1);
                    let thinking = seen[1].ids.len() as i64
                        - 1
                        - if (max as i64 - cap) >= 2 * close(family) { close(family) } else { 1 };
                    assert_eq!(thinking, cap, "{note}");
                    assert_eq!(seen[1].request.in_thinking, Some(false), "{note}");
                    assert!(!seen[1].options.contains_key("thinking_dry"), "{note}");
                }
            }
        }
    }
}

fn close(family: &str) -> i64 {
    if family == "nemochonk" {
        NANO_CLOSE.len() as i64
    } else {
        TAG_CLOSE.len() as i64
    }
}

/// Without a client field for thinking, a short reply is served with thinking off, and the usage says so.
#[test]
fn a_default_thinking_request_skips_only_below_341_tokens() {
    for (max, skipped) in [(1, true), (340, true), (341, false), (1024, false)] {
        let body = json(&format!(r#"{{"messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max}}}"#));
        let seen = Submissions::default();
        let turns = [thought("qwen4", max, false), answer("qwen4")];
        let mut opt = defaults();
        opt.default_thinking = true;
        let trace = serve(CHAT, &body, opt, engine("qwen4", &turns, &seen));
        let reported = trace.writes.concat().contains(r#""reasoning_skipped_by": "min_thinking_tokens""#);
        assert_eq!(reported, skipped, "{max}");
        assert_eq!(seen.lock().unwrap()[0].request.enable_thinking, !skipped, "{max}");
    }
}

#[test]
fn an_anthropic_budget_is_obeyed_up_to_the_floor() {
    for (max, budget) in [(2048usize, 1024i64), (4096, 1024), (4096, 3072), (4096, 4095), (2048, 2047)] {
        for stream in [false, true] {
            let extra = format!(r#","thinking":{{"type":"enabled","budget_tokens":{budget}}}"#);
            let body = json(&format!(
                r#"{{"model":"crucible","messages":[{{"role":"user","content":"Go"}}],"max_tokens":{max},"stream":{stream}{extra}}}"#
            ));
            let seen = Submissions::default();
            let turns = [thought("qwen4", max, false), answer("qwen4")];
            let trace = serve(MESSAGES, &body, defaults(), engine("qwen4", &turns, &seen));
            let cap = budget.min(max as i64 - room_floor(max as i64));
            assert_eq!(seen.lock().unwrap()[1].ids.len() as i64, 1 + cap + 2, "{max} {budget}");
            assert!(trace.writes.concat().contains("Done."), "{max} {budget}");
        }
    }
}

/// The content blocks of a /v1/messages stream: each index opens once, in order, and closes before the next one.
fn blocks(trace: &Trace) -> Vec<String> {
    let (mut kinds, mut open, mut ended) = (vec![], None, false);
    for event in trace.events() {
        let index = match event.get("index") {
            Some(Value::Int(i)) => Some(*i),
            _ => None,
        };
        match event.get("type").and_then(Value::as_str).unwrap() {
            "content_block_start" => {
                assert_eq!((open, index), (None, Some(kinds.len() as i64)));
                open = index;
                let block = event.get("content_block").unwrap();
                kinds.push(block.get("type").and_then(Value::as_str).unwrap().to_string());
            }
            "content_block_delta" => assert!(open.is_some() && open == index, "{event:?}"),
            "content_block_stop" => {
                assert!(open.is_some() && open == index, "{event:?}");
                open = None;
            }
            "message_delta" => assert!(open.is_none()),
            "message_stop" => {
                assert!(open.is_none() && !ended);
                ended = true;
            }
            _ => {}
        }
    }
    assert!(ended);
    kinds
}

#[test]
fn a_forced_close_keeps_the_event_order_of_each_stream() {
    let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    let tools = r#","tools":[{"name":"ping","input_schema":{"type":"object"}}]"#;
    for repeat in [false, true] {
        // The loop closes by the guard at 512 tokens, the new text by the room at 1,536.
        for (reply, extra, kinds) in [("Done.", "", ["thinking", "text"]), (call, tools, ["thinking", "tool_use"])] {
            let seen = Submissions::default();
            let turns = [thought("qwen4", 2048, repeat), turn(&[reply, EOS], "stop")];
            let jobs = engine("qwen4", &turns, &seen);
            let trace = serve(MESSAGES, &request(MESSAGES, 2048, true, extra), defaults(), jobs);
            assert_eq!(blocks(&trace), kinds, "repeat={repeat}");
            assert_eq!(seen.lock().unwrap()[1].ids.len(), 1 + 2 + if repeat { 512 } else { 1536 });
        }
        let seen = Submissions::default();
        let jobs = engine("qwen4", &[thought("qwen4", 2048, repeat), answer("qwen4")], &seen);
        let trace = serve(RESPONSES_PATH, &request(RESPONSES_PATH, 2048, true, ""), defaults(), jobs);
        let (mut next, mut last_output, mut ends) = (0, 0, 0);
        for event in trace.events() {
            assert!(matches!(event.get("sequence_number"), Some(Value::Int(n)) if *n == next), "{event:?}");
            next += 1;
            if let Some(Value::Int(at)) = event.get("output_index") {
                assert!(*at >= last_output, "an item opens again: {event:?}");
                last_output = *at;
            }
            let kind = event.get("type").and_then(Value::as_str).unwrap();
            ends += usize::from(matches!(kind, "response.completed" | "response.incomplete" | "response.failed"));
        }
        assert_eq!((last_output, ends), (1, 1), "a reasoning item, then a message");
    }
}

/// A stop string of the client can be a part of the server's own close text, or of the thought.
#[test]
fn a_stop_string_does_not_match_the_close_text() {
    for (path, field) in [(CHAT, "stop"), (MESSAGES, "stop_sequences")] {
        for repeat in [false, true] {
            for stream in [false, true] {
                let extra = format!(r#","{field}":["\n\n","Time is up"]"#);
                let seen = Submissions::default();
                let jobs = engine("qwen4", &[thought("qwen4", 1024, repeat), answer("qwen4")], &seen);
                let trace = serve(path, &request(path, 1024, stream, &extra), defaults(), jobs);
                assert!(trace.writes.concat().contains("Done."), "{path} {repeat} {stream}: {:?}", trace.writes);
            }
        }
    }
}

#[test]
fn ordinary_choices_keep_the_configured_guard_on_a_pro_host() {
    let seen = Submissions::default();
    let turns = [thought("qwen4", 900, true), turn(&["Brief.", "</think>", "Other.", EOS], "stop"), answer("qwen4")];
    let mut jobs = engine("qwen4", &turns, &seen);
    jobs.streams = 2;
    jobs.pro = Some(dict! {"fork" => true, "fork_route_jitter" => true, "confidence" => 1i64});
    let opt = ServiceOptions { thinking_loop_guard: false, thinking_answer_room: Some(0), ..defaults() };
    let trace = serve(CHAT, &request(CHAT, 900, false, r#","n":2"#), opt, jobs);
    assert!(trace.logs.iter().all(|line| !line.starts_with("crucible_thinking_loop_guard ")));
    assert_eq!(seen.lock().unwrap().len(), 2);
}

/// One choice loops and the other does not. Each has its own guard, and the counts add up.
#[test]
fn a_loop_in_one_choice_leaves_the_other_choice_alone() {
    for stream in [false, true] {
        let seen = Submissions::default();
        let turns =
            [thought("qwen4", 900, true), turn(&["Brief.", "</think>", "Other.", EOS], "stop"), answer("qwen4")];
        let mut jobs = engine("qwen4", &turns, &seen);
        jobs.streams = 2;
        let trace = serve(CHAT, &request(CHAT, 900, stream, r#","n":2"#), defaults(), jobs);
        let all = trace.writes.concat();
        assert!(all.contains("Done.") && all.contains("Other."), "{all}");
        assert_eq!(seen.lock().unwrap().len(), 3);
        assert_eq!(trace.logs.iter().filter(|l| l.starts_with("crucible_thinking_loop_guard ")).count(), 1);
        // 512 of the loop, 2 of the close and 2 of the answer; 4 of the other choice.
        assert_eq!(output_tokens(&trace, stream), 512 + 2 + 2 + 4);
    }
}

/// The grammar of a structured reply starts after the prompt again, and the continuation is in the answer.
#[test]
fn a_loop_before_a_structured_answer_keeps_the_grammar() {
    let extra = r#","response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false},"strict":true}}"#;
    let seen = Submissions::default();
    let turns = [thought("qwen4", 900, true), turn(&["{\"a\":1}", EOS], "stop")];
    let jobs = Jobs::new("qwen4", &turns, &TAG_CLOSE, true, seen.clone()).with_think_end("</think>");
    let trace = serve(CHAT, &request(CHAT, 900, false, extra), defaults(), jobs);
    assert!(trace.writes.concat().contains(r#"{\"a\":1}"#), "{:?}", trace.writes);
    let seen = seen.lock().unwrap();
    assert!(seen.iter().all(|s| s.request.constraint.is_some()));
    assert!(matches!(seen[1].options.get("constraint_from"), Some(Value::Int(1))));
    assert_eq!(seen[1].request.in_thinking, Some(false));
}

/// Inkling and Muse Glimmer have no close text. No guard acts on them, and no field reaches the engine.
#[test]
fn a_family_without_a_close_is_left_alone() {
    for (family, end_tag) in [("inkling2", "<|end_message|>"), ("muse_glimmer", "<|eom|>")] {
        let seen = Submissions::default();
        let words = thought(family, 700, true);
        let jobs = Jobs::new(family, &[words], &[], false, seen.clone()).with_think_end(end_tag);
        let trace = serve(CHAT, &request(CHAT, 700, false, ""), defaults(), jobs);
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 1, "{family}");
        assert!(
            !seen[0].options.contains_key("think_cap") && !seen[0].options.contains_key("thinking_dry"),
            "{family}: {:?}",
            seen[0].options
        );
        assert!(!trace.writes.concat().contains("reasoning_closed_by"), "{family}");
    }
}

/// Without an end token ID, the splitter holds text that can start an end tag. A close at that point shows it as
/// reasoning, not in the answer. With an ID, the splitter holds nothing.
#[test]
fn a_close_after_a_partial_end_tag_loses_no_text() {
    for (stream, by_id) in [(false, false), (false, true), (true, false), (true, true)] {
        for cut in ["<", "</", "</thi", "</think"] {
            let seen = Submissions::default();
            let mut pieces: Vec<String> = (0..47).map(|i| format!("w{i} ")).collect();
            pieces.extend([cut.to_string(), "more ".into()]);
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let mut jobs = engine("qwen4", &[turn(&refs, "length"), answer("qwen4")], &seen);
            jobs.think_end = jobs.think_end.filter(|_| by_id);
            // The limit is 64 - 16 = 48 tokens, so the partial tag is the last token of the thought.
            let trace = serve(CHAT, &request(CHAT, 64, stream, ""), defaults(), jobs);
            let (mut reasoning, mut content) = (String::new(), String::new());
            for body in if stream { trace.events() } else { vec![json(&trace.writes.concat())] } {
                let Some(choice) = body.get("choices").and_then(Value::as_list).and_then(|c| c.first()) else {
                    continue;
                };
                let part = choice.get("delta").or(choice.get("message")).unwrap();
                reasoning += part.get("reasoning_content").and_then(Value::as_str).unwrap_or("");
                content += part.get("content").and_then(Value::as_str).unwrap_or("");
            }
            assert!(reasoning.contains(&format!("w46 {cut}")), "{stream} {by_id} {cut}: {reasoning}");
            assert_eq!(content, "Done.", "{stream} {by_id} {cut}");
        }
    }
}
