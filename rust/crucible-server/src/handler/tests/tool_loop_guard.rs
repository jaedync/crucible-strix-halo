//! --tool-loop-guard: a held tool call that only repeats itself ends early, over the three chat APIs (issue #481).
use super::drifted_calls::{body, read, Reply};
use super::jobs::{turn, Jobs, Seen, Submissions, Turn, PROMPT};
use super::*;
use crate::thinking_loop::MIN_VARIETY;
use crate::tool_loop::{MIN_CYCLES, MIN_SPAN};
use std::sync::atomic::Ordering;

mod model;

const PATHS: [&str; 3] = [CHAT, RESPONSES_PATH, MESSAGES_PATH];
/// One line of a Go slice as a tokenizer cuts it.
const LINE: [&str; 12] =
    ["\t\t", "regexp", ".Must", "Compile", "(`", "(?i)", "api", "[_-]", "?key", "\\s*", "`)", ",\n"];
const LIMIT: usize = 4096;

struct Family {
    name: &'static str,
    /// The thought with its end.
    thought: &'static [&'static str],
    /// The start of a call up to its argument text.
    open: &'static [&'static str],
    /// The end of the argument text and of the call.
    close: &'static [&'static str],
    /// The family has a grammar that forces a call.
    retries: bool,
}

const FAMILIES: [Family; 8] = [
    Family {
        name: "checkpoint",
        thought: &["Plan ", "it.", "</think>"],
        open: &["<tool_call>\n<function=read>\n", "<parameter=path>\n"],
        close: &["\n</parameter>\n</function>\n</tool_call>"],
        retries: true,
    },
    Family {
        name: "qwen4",
        thought: &["Plan ", "it.", "</think>"],
        open: &["<tool_call>\n<function=read>\n", "<parameter=path>\n"],
        close: &["\n</parameter>\n</function>\n</tool_call>"],
        retries: true,
    },
    Family {
        name: "glm5next",
        thought: &["Plan ", "it.", "</think>"],
        open: &["<tool_call>read", "<arg_key>path</arg_key><arg_value>"],
        close: &["</arg_value></tool_call>"],
        retries: true,
    },
    Family {
        name: "deepseekv41",
        thought: &["Plan ", "it.", "</think>"],
        open: &[
            "<",
            "｜DSML｜",
            " calls>\n<",
            "｜DSML｜",
            " invoke name=\"read\">\n<",
            "｜DSML｜",
            " parameter name=\"path\" string=\"true\">",
        ],
        close: &["</", "｜DSML｜", " parameter>\n</", "｜DSML｜", " invoke>\n</", "｜DSML｜", " calls>"],
        retries: true,
    },
    Family {
        name: "hy4",
        thought: &["Plan ", "it.", "</think:opensource>"],
        open: &[
            "<tool_calls:opensource><tool_call:opensource>read",
            "<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>",
        ],
        close: &["</arg_value:opensource></tool_call:opensource></tool_calls:opensource>"],
        retries: false,
    },
    Family {
        name: "nemochonk",
        thought: &["[THINK]", "Plan ", "it.", "[/THINK]"],
        open: &["[TOOL_CALLS]", "read", "[ARGS]", r#"{"path": ""#],
        close: &[r#""}"#, ""],
        retries: true,
    },
    Family {
        name: "inkling2",
        thought: &["<|message_model|><|content_thinking|>", "Plan ", "it.", "<|end_message|>"],
        open: &["<|message_model|><|content_invoke_tool_json|>", r#"{"name":"read","args":{"path":""#],
        close: &[r#""}}<|end_message|>"#],
        retries: false,
    },
    Family {
        name: "muse_glimmer",
        thought: &["<|start|>assistant to=self<|message|>", "Plan ", "it.", "<|eom|>"],
        open: &[
            "<|start|>assistant to=read<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"read\">\n",
            "<atem:parameter name=\"path\">",
        ],
        close: &["</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", "<|eom|>"],
        retries: false,
    },
];

fn family(name: &str) -> &'static Family {
    FAMILIES.iter().find(|family| family.name == name).unwrap()
}

/// The argument of the Go slice is JSON text in two families.
fn line(family: &Family) -> Vec<&'static str> {
    let json = matches!(family.name, "nemochonk" | "inkling2");
    let quoted = |piece: &&'static str| match *piece {
        "\t\t" => r"\t\t",
        "\\s*" => r"\\s*",
        ",\n" => r",\n",
        other => other,
    };
    LINE.iter().map(|piece| if json { quoted(piece) } else { piece }).collect()
}

/// The call fills its argument with one line until the token limit.
fn looped(family: &Family, thought: bool) -> Turn {
    let before = if thought { family.thought } else { &[] };
    turn(&[before, family.open, &line(family).repeat(LIMIT / LINE.len() + 1)].concat(), "stop")
}

/// A complete call. Its argument has this many lines.
fn whole(family: &Family, thought: bool, lines: usize) -> Turn {
    let before = if thought { family.thought } else { &[] };
    turn(&[before, family.open, &line(family).repeat(lines), family.close].concat(), "stop")
}

fn defaults() -> ServiceOptions {
    ServiceOptions { thinking_answer_room: Some(0), ..Default::default() }
}

struct Run {
    reply: Reply,
    usage: Value,
    trace: Trace,
    seen: Vec<Seen>,
}

impl Run {
    fn records(&self, name: &str) -> Vec<Value> {
        let lines = self.trace.logs.iter().filter_map(|line| line.strip_prefix(name)?.strip_prefix(' '));
        lines.map(json).collect()
    }
    fn completion(&self) -> i64 {
        int(&self.usage, "completion_tokens").or(int(&self.usage, "output_tokens")).unwrap()
    }
    fn invalid(&self) -> Option<&str> {
        self.usage.get("tool_call_invalid").and_then(Value::as_str)
    }
    /// The events that the server took from a job, and whether it stopped the job before its end.
    fn job(&self, index: usize) -> (usize, bool) {
        let job = &self.seen[index].job;
        let stopped = job.cancelled.load(Ordering::SeqCst) && !job.done.load(Ordering::SeqCst);
        (job.taken.load(Ordering::SeqCst), stopped)
    }
}

fn int(v: &Value, key: &str) -> Option<i64> {
    crate::pyval::as_int(v.get(key))
}

fn send(name: &'static str, path: &str, body: &Value, opt: ServiceOptions, constrained: bool, turns: &[Turn]) -> Run {
    let stream = matches!(body.get("stream"), Some(Value::Bool(true)));
    let seen = Submissions::default();
    let trace = serve_with(path, body, opt, |_| Jobs::new(name, turns, &[], constrained, seen.clone()));
    let of = |event: &Value| {
        let usage = event.get("usage").or_else(|| event.get("response")?.get("usage"));
        usage.filter(|usage| !usage.is_null()).cloned()
    };
    let bodies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
    let usage = bodies.iter().rev().find_map(of).unwrap();
    let seen = std::mem::take(&mut *seen.lock().unwrap());
    Run { reply: read(path, stream, &trace), usage, trace, seen }
}

/// The end of a reply that the token limit cuts.
fn cut(path: &str) -> &'static str {
    match path {
        CHAT => "length",
        MESSAGES_PATH => "max_tokens",
        _ => "incomplete",
    }
}

fn called(path: &str) -> &'static str {
    match path {
        CHAT => "tool_calls",
        MESSAGES_PATH => "tool_use",
        _ => "completed",
    }
}

/// path, stream, --stream-tool-calls
fn modes() -> impl Iterator<Item = (&'static str, bool, bool)> {
    PATHS.into_iter().flat_map(|path| [(path, false, true), (path, true, false), (path, true, true)])
}

#[test]
fn a_loop_in_a_held_call_ends_the_generation_in_each_family_api_and_stream_mode() {
    assert!(LINE.len() >= MIN_VARIETY && LINE.len() * MIN_CYCLES < MIN_SPAN);
    for family in &FAMILIES {
        for (path, stream, live) in modes() {
            let note = format!("{} {path} stream={stream} live={live}", family.name);
            let opt = ServiceOptions { stream_tool_calls: live, ..defaults() };
            let run = send(family.name, path, &body(path, stream, false), opt, true, &[looped(family, true)]);
            let tokens = family.thought.len() + family.open.len() + MIN_SPAN;

            // The engine stops at once: one job, and no event of it is read after the limit.
            assert_eq!(run.seen.len(), 1, "{note}");
            assert_eq!(run.job(0), (tokens, true), "{note}");
            assert_eq!(run.completion(), tokens as i64, "{note}");

            // The fallback contract: the raw text is the content, the usage names the reason, the reply is cut.
            assert!(run.reply.calls.is_empty() && run.reply.fallback, "{note} {:?}", run.reply);
            assert_eq!(run.reply.end, cut(path), "{note}");
            let line = line(family).concat();
            assert!(run.reply.text.contains(&line.repeat(MIN_SPAN / LINE.len())), "{note} {}", run.reply.text);
            assert_eq!(run.invalid(), Some("tool_call_loop"), "{note}");
            let errors = run.records("crucible_error");
            assert_eq!(errors.len(), 1, "{note}");
            assert_eq!(errors[0].get("error").and_then(Value::as_str), Some("tool_call_fallback"), "{note}");
            assert_eq!(errors[0].get("invalid").and_then(Value::as_str), Some("tool_call_loop"), "{note}");
            assert!(errors[0].get("constraint_violation").is_none(), "{note}");

            // One line with counts only.
            let guard = run.records("crucible_tool_loop_guard");
            assert_eq!(guard.len(), 1, "{note}");
            let fields = ["completion_tokens", "period", "repeats"].map(|key| int(&guard[0], key).unwrap() as usize);
            assert_eq!(fields, [tokens, LINE.len(), MIN_SPAN / LINE.len()], "{note}");
            assert!(matches!(guard[0].get("retry"), Some(Value::Bool(false))), "{note}");
            assert!(matches!(guard[0].get("streamed"), Some(Value::Bool(sent)) if *sent == stream), "{note}");
            assert!(run.trace.logs.iter().all(|l| !l.contains("regexp")), "{note}");
        }
    }
}

#[test]
fn the_off_switch_keeps_the_old_reply() {
    for family in &FAMILIES {
        for (path, stream, live) in modes() {
            let note = format!("{} {path} stream={stream} live={live}", family.name);
            let opt = ServiceOptions { stream_tool_calls: live, tool_loop_guard: false, ..defaults() };
            let run = send(family.name, path, &body(path, stream, false), opt, true, &[looped(family, true)]);
            assert_eq!(run.completion(), LIMIT as i64, "{note}");
            assert_eq!((run.seen.len(), run.job(0)), (1, (LIMIT + 1, false)), "{note}");
            assert_eq!(run.reply.end, cut(path), "{note}");
            assert_ne!(run.invalid(), Some("tool_call_loop"), "{note}");
            assert!(run.records("crucible_tool_loop_guard").is_empty(), "{note}");
        }
    }
}

/// 160 equal lines are less than the limit, and so is a block of 200 tokens that comes 15 times.
#[test]
fn a_call_with_repeated_lines_stays_a_call() {
    let block: Vec<String> = (0..200).map(|i| format!("cell{i} ")).collect();
    let block: Vec<&str> = block.iter().map(String::as_str).collect();
    assert!(160 * LINE.len() < MIN_SPAN && block.len() * (MIN_CYCLES - 1) > MIN_SPAN);
    for family in &FAMILIES {
        for (path, stream, live) in modes() {
            let copies =
                turn(&[family.thought, family.open, &block.repeat(MIN_CYCLES - 1), family.close].concat(), "stop");
            for turn in [whole(family, true, 160), copies] {
                let note = format!("{} {path} stream={stream} live={live}", family.name);
                let opt = ServiceOptions { stream_tool_calls: live, ..defaults() };
                let run = send(family.name, path, &body(path, stream, false), opt, true, &[turn]);
                assert_eq!(
                    (run.reply.calls.len(), run.reply.end.as_str()),
                    (1, called(path)),
                    "{note} {:?}",
                    run.reply
                );
                assert!(!run.reply.fallback && !run.job(0).1, "{note}");
                assert!(run.records("crucible_tool_loop_guard").is_empty(), "{note}");
            }
        }
    }
}

/// The detector starts again with each call, with a grammar and without one.
#[test]
fn equal_calls_in_a_row_are_no_loop() {
    const COUNT: usize = 45;
    for family in &FAMILIES {
        for strict in [false, true] {
            let (open, close) = match family.name {
                // Its calls share one block.
                "deepseekv41" => {
                    (&family.open[3..], &["</", "｜DSML｜", " parameter>\n</", "｜DSML｜", " invoke>\n<"][..])
                }
                "hy4" => (
                    &["<tool_call:opensource>read", family.open[1]][..],
                    &["</arg_value:opensource></tool_call:opensource>"][..],
                ),
                _ => (family.open, family.close),
            };
            let (head, tail): (&[&str], &[&str]) = match family.name {
                "deepseekv41" => (&family.open[..3], &["/", "｜DSML｜", " calls>"]),
                "hy4" => (&["<tool_calls:opensource>"], &["</tool_calls:opensource>"]),
                "nemochonk" => (&[], &[""]),
                "muse_glimmer" => (
                    &["<|start|>assistant to=read<|message|>", "<atem:function_calls>\n"],
                    &["</atem:function_calls>", "<|eom|>"],
                ),
                _ => (&[], &[]),
            };
            let (open, close) = match family.name {
                "nemochonk" => (open, &close[..1]),
                "muse_glimmer" => (
                    &["<atem:invoke name=\"read\">\n", family.open[2]][..],
                    &["</atem:parameter>\n</atem:invoke>\n"][..],
                ),
                _ => (open, close),
            };
            let one = [open, &line(family).repeat(5), close].concat();
            assert!(one.len() * COUNT > MIN_SPAN + 512 && COUNT > MIN_CYCLES && one.len() * COUNT < LIMIT - 64);
            let turn = turn(&[family.thought, head, &one.repeat(COUNT), tail].concat(), "stop");
            let turns = [turn];
            let run = send(family.name, CHAT, &body(CHAT, false, strict), defaults(), true, &turns);
            let note = format!("{} strict={strict} {:?}", family.name, run.trace.logs);
            assert!(run.records("crucible_tool_loop_guard").is_empty(), "{note}");
            assert_eq!((run.reply.calls.len(), run.reply.end.as_str()), (COUNT, "tool_calls"), "{note}");
            if strict {
                let request = messages_tools(&[("read", false)]);
                let opt = ServiceOptions { stream_tool_calls: true, ..defaults() };
                let run = send(family.name, MESSAGES_PATH, &request, opt, true, &turns);
                assert_eq!((run.reply.calls.len(), run.reply.end.as_str()), (COUNT, "tool_use"), "{note}");
                assert!(run.records("crucible_tool_loop_guard").is_empty(), "{note}");
            }
        }
    }
}

#[test]
fn a_thought_and_an_answer_are_never_a_tool_loop() {
    for family in &FAMILIES {
        let lines = line(family).repeat(LIMIT / LINE.len() + 1);
        let answer = match family.name {
            "inkling2" => &["<|message_model|><|content_text|>"][..],
            "muse_glimmer" => &["<|start|>assistant to=user<|message|>"][..],
            _ => &[],
        };
        let open = &family.thought[..family.thought.len() - 1];
        for pieces in [[open, &lines].concat(), [family.thought, answer, &lines].concat()] {
            for (path, stream, live) in modes() {
                let note = format!("{} {path} stream={stream} live={live}", family.name);
                let opt = ServiceOptions { stream_tool_calls: live, thinking_loop_guard: false, ..defaults() };
                let run = send(family.name, path, &body(path, stream, false), opt, true, &[turn(&pieces, "stop")]);
                assert_eq!((run.completion(), run.job(0).1), (LIMIT as i64, false), "{note}");
                assert!(!run.reply.fallback && run.records("crucible_tool_loop_guard").is_empty(), "{note}");
            }
        }
    }
}

/// Text that the server holds because a call could start in it is still answer text. A DSML block that ordinary tokens
/// spell is a call only if the reply ends with it, and an open tag before another one is prose.
#[test]
fn repeated_tags_that_are_no_call_are_left_alone() {
    let spelled = ["<｜DS", "ML｜", " invoke", " name", "=\"", "read", "\">", "\n"];
    let tags = ["<", "tool", "_", "call", ">", "\n", " ", "\t"];
    let invokes = ["<", "invoke", " name", "=\"", "read", "_file", "\">", "\n"];
    let cases = [
        ("deepseekv41", &["<｜DS", "ML｜", " calls>\n"][..], spelled),
        ("qwen4", &[], tags),
        ("checkpoint", &[], tags),
        ("checkpoint", &[], invokes),
    ];
    for (name, head, unit) in cases {
        assert!(unit.len() >= MIN_VARIETY);
        let pieces = [family(name).thought, head, &unit.repeat(LIMIT / unit.len() + 1)].concat();
        for (path, stream, live) in modes() {
            let note = format!("{name} {} {path} stream={stream} live={live}", unit.concat());
            let opt = ServiceOptions { stream_tool_calls: live, ..defaults() };
            // The second turn does not run. It gives the tokenizer the DSML control, so the spelled one is not real.
            let turns = [turn(&pieces, "stop"), turn(&["｜DSML｜"], "stop")];
            let run = send(name, path, &body(path, stream, false), opt, true, &turns);
            assert!(run.records("crucible_tool_loop_guard").is_empty(), "{note}");
            assert_eq!((run.completion(), run.job(0).1), (LIMIT as i64, false), "{note}");
        }
    }
}

/// The three native readers get their held text after the stop strings, so a loop can end before its stop string counts.
#[test]
fn a_stop_string_in_a_looped_native_call_still_cuts_the_text() {
    for name in ["nemochonk", "inkling2", "muse_glimmer"] {
        let family = family(name);
        for stream in [false, true] {
            let mut request = body(CHAT, stream, false);
            if let Value::Dict(fields) = &mut request {
                fields.insert("stop".into(), Value::List(vec![Value::str("regexp")]));
            }
            let opt = ServiceOptions { tool_call_retry: true, ..defaults() };
            let run = send(name, CHAT, &request, opt, true, &[looped(family, true)]);
            let note = format!("{name} stream={stream} {:?}", run.reply);
            assert_eq!((run.seen.len(), run.job(0).1, run.reply.end.as_str()), (1, true, "stop"), "{note}");
            assert!(!run.reply.text.contains("regexp") && run.reply.calls.is_empty(), "{note}");
            assert_eq!(run.invalid(), Some("tool_call_loop"), "{note}");
        }
    }
}

/// The end tag of another family is plain text in a native call.
#[test]
fn a_foreign_end_tag_in_each_line_hides_no_loop() {
    for name in ["nemochonk", "inkling2", "muse_glimmer"] {
        let family = family(name);
        let unit = [&line(family)[..], &["</tool_call>"]].concat();
        let pieces = [family.thought, family.open, &unit.repeat(LIMIT / unit.len() + 1)].concat();
        let run = send(name, CHAT, &body(CHAT, false, false), defaults(), true, &[turn(&pieces, "stop")]);
        assert_eq!((run.invalid(), run.job(0).1), (Some("tool_call_loop"), true), "{name} {}", run.completion());
    }
}

/// With a strict grammar the string arguments go out as they come. The client sees the loop and can stop it. The GLM and
/// DeepSeek readers hold each argument until it closes, so their calls keep the guard.
#[test]
fn arguments_that_go_out_as_they_come_are_left_alone() {
    for name in ["checkpoint", "qwen4", "glm5next", "deepseekv41", "hy4"] {
        let family = family(name);
        for path in PATHS {
            let send = |live: bool| {
                let opt = ServiceOptions { stream_tool_calls: live, ..defaults() };
                send(name, path, &body(path, true, true), opt, true, &[looped(family, true)])
            };
            let run = send(true);
            assert!(requested(&run.seen[0].request).is_some(), "{name}");
            let sent = run.trace.events().len() > LIMIT / 2;
            assert_eq!(sent, !matches!(name, "glm5next" | "deepseekv41"), "{name} {path}");
            assert_eq!((run.completion() == LIMIT as i64, run.job(0).1), (sent, !sent), "{name} {path}");
            assert_eq!(run.records("crucible_tool_loop_guard").len(), usize::from(!sent), "{name} {path}");
            // --stream-tool-calls off holds the same call back.
            let run = send(false);
            assert_eq!((run.invalid(), run.job(0).1), (Some("tool_call_loop"), true), "{name} {path}");
        }
    }
}

fn messages_tools(tools: &[(&str, bool)]) -> Value {
    let mut request = body(MESSAGES_PATH, true, true);
    let Value::Dict(fields) = &mut request else { unreachable!() };
    let Value::List(list) = fields.get_mut("tools").unwrap() else { unreachable!() };
    let Value::Dict(read) = list.remove(0) else { unreachable!() };
    for &(name, eager) in tools {
        let mut tool = read.clone();
        tool.insert("name".into(), Value::str(name));
        tool.insert("eager_input_streaming".into(), Value::Bool(eager));
        list.push(Value::Dict(tool));
    }
    request
}

#[test]
fn messages_guards_buffered_input_in_a_live_stream() {
    let family = family("qwen4");
    let request = messages_tools(&[("read", false), ("write", true)]);
    let opt = ServiceOptions { stream_tool_calls: true, ..defaults() };
    let run = send(family.name, MESSAGES_PATH, &request, opt, true, &[looped(family, true)]);
    assert_eq!(run.job(0), (family.thought.len() + family.open.len() + MIN_SPAN, true));
    assert_eq!(run.invalid(), Some("tool_call_loop"));
    assert_eq!(run.reply.end, "max_tokens");
    assert!(run.reply.calls.is_empty() && run.reply.fallback && run.reply.text.contains(LINE[1]));
}

#[test]
fn messages_only_guards_the_buffered_tool_in_a_mixed_reply() {
    let family = family("qwen4");
    let request = messages_tools(&[("read", false), ("write", true)]);
    let write = ["<tool_call>\n<function=write>\n", family.open[1]];
    for (first, last, held) in [(family.open, &write[..], false), (&write[..], family.open, true)] {
        let lines = LINE.repeat(LIMIT / LINE.len() + 1);
        let pieces = [family.thought, first, &["a.py"], family.close, last, &lines].concat();
        let opt = ServiceOptions { stream_tool_calls: true, tool_call_retry: true, ..defaults() };
        let run = send(family.name, MESSAGES_PATH, &request, opt, true, &[turn(&pieces, "stop")]);
        assert_eq!(run.seen.len(), 1);
        assert_eq!(run.job(0).1, held);
        assert_eq!(run.reply.end, "max_tokens");
        assert_eq!(run.reply.calls[0], r#"{"path":"a.py"}"#);
        assert_eq!(run.reply.calls.len(), if held { 1 } else { 2 });
        assert!(run.reply.text.is_empty());
        if held {
            assert_eq!(run.invalid(), Some("tool_call_loop"));
        } else {
            assert_eq!(run.completion(), LIMIT as i64);
            assert!(run.trace.events().len() > LIMIT / 2);
            assert!(run.records("crucible_tool_loop_guard").is_empty());
        }
    }
}

#[test]
fn messages_retries_a_buffered_loop_once_without_exposing_the_failed_call() {
    let request = messages_tools(&[("read", false)]);
    for name in ["checkpoint", "qwen4", "glm5next", "deepseekv41"] {
        let family = family(name);
        for (second, rescued) in [(whole(family, false, 1), true), (looped(family, false), false)] {
            let opt = ServiceOptions { stream_tool_calls: true, tool_call_retry: true, ..defaults() };
            let turns = [looped(family, true), second];
            let run = send(name, MESSAGES_PATH, &request, opt, true, &turns);
            assert_eq!(run.seen.len(), 2, "{name}");
            assert!(run.seen[1].alone && run.job(0).1);
            assert_eq!(run.seen[1].text, format!("{PROMPT}{}", family.thought.concat()));
            assert_eq!(run.job(1).1, !rescued);
            assert_eq!(run.records("crucible_tool_call_retry").len(), 1);
            let events = run.trace.events();
            let deltas = events.iter().filter_map(|e| e.get("delta")?.get("partial_json")).count();
            if rescued {
                assert_eq!((run.reply.calls.len(), deltas, run.reply.end.as_str()), (1, 1, "tool_use"), "{name}");
                let args = json(&run.reply.calls[0]);
                assert_eq!(args.get("path").and_then(Value::as_str), Some(LINE.concat().as_str()));
                assert!(!run.reply.fallback && run.reply.text.is_empty());
            } else {
                assert_eq!((run.reply.calls.len(), deltas, run.reply.end.as_str()), (0, 0, "max_tokens"), "{name}");
                assert_eq!(run.invalid(), Some("tool_call_loop"));
                assert!(run.reply.fallback && run.reply.text.contains(LINE[1]));
            }
        }
    }
}

#[test]
fn buffered_stop_prefix_keeps_unsent_calls_as_fallback_text() {
    for (name, cut) in [("qwen4", "</tool_call>\n<tool_call>"), ("hy4", "</tool_call:opensource>")] {
        let family = family(name);
        let mut request = messages_tools(&[("read", false)]);
        let Value::Dict(fields) = &mut request else { unreachable!() };
        fields.insert("stop_sequences".into(), Value::List(vec![Value::str(format!("{cut}\n"))]));
        let close = family.close.concat();
        let tail = &close[..close.find("</tool_call").unwrap()];
        let pieces = [family.thought, family.open, &["a.py", tail, cut]].concat();
        let opt = ServiceOptions { stream_tool_calls: true, ..defaults() };
        let run = send(name, MESSAGES_PATH, &request, opt, true, &[turn(&pieces, "length")]);
        assert_eq!(run.reply.end, "max_tokens", "{name}");
        assert!(run.reply.fallback && run.reply.calls.is_empty(), "{name}");
        assert_eq!(run.reply.text, pieces[family.thought.len()..].concat(), "{name}");
    }
}

/// A second validation of each held value exhausts the stream budget before the eager call.
#[test]
fn buffered_values_leave_the_next_eager_call_live() {
    let family = family("qwen4");
    let mut request = messages_tools(&[("read", false), ("write", true)]);
    let Value::Dict(fields) = &mut request else { unreachable!() };
    let Some(Value::List(list)) = fields.get_mut("tools") else { unreachable!() };
    let Value::Dict(tool) = &mut list[0] else { unreachable!() };
    let mut properties = Dict::new();
    let mut required = vec![];
    let mut call = family.open[0].to_owned();
    for i in 0..100 {
        let key = format!("arg{i}");
        call += &format!("<parameter={key}>\nx\n</parameter>\n");
        properties.insert(key.clone(), Value::Dict(dict! {"type" => "string"}));
        required.push(Value::str(key));
    }
    call += "</function>\n</tool_call>\n";
    let schema = dict! {"type" => "object", "properties" => properties, "required" => required,
    "additionalProperties" => false};
    tool.insert("input_schema".into(), Value::Dict(schema));
    let write = ["<tool_call>\n<function=write>\n", family.open[1]];
    let lines = LINE.repeat(MIN_SPAN.div_ceil(LINE.len()));
    let short = [write.concat(), "x".to_owned(), family.close.concat()].concat();
    // The larger reply leaves too little budget to look up each eager string type twice.
    for (held, live) in [(33, 0), (46, 40)] {
        let reads = vec![call.as_str(); held];
        let writes = vec![short.as_str(); live];
        let pieces = [family.thought, &reads, &writes, &write, &lines, family.close].concat();
        let opt = ServiceOptions { stream_tool_calls: true, ..defaults() };
        let run = send(family.name, MESSAGES_PATH, &request, opt, true, &[turn(&pieces, "stop")]);
        assert_eq!(run.reply.calls.len(), held + live + 1, "{:?}", run.invalid());
        assert_eq!(run.reply.end, "tool_use");
        assert!(run.trace.events().len() > MIN_SPAN);
    }
}

#[test]
fn messages_with_guard_off_runs_a_buffered_loop_to_the_limit() {
    let request = messages_tools(&[("read", false)]);
    let opt = ServiceOptions { stream_tool_calls: true, tool_loop_guard: false, ..defaults() };
    let run = send("qwen4", MESSAGES_PATH, &request, opt, true, &[looped(family("qwen4"), true)]);
    assert_eq!(run.job(0), (LIMIT + 1, false));
    assert_eq!(run.invalid(), Some("incomplete_call"));
    assert!(run.records("crucible_tool_loop_guard").is_empty());
}

proptest::proptest! {
    /// Calls can share a token or span many tokens. Each buffered call has one complete JSON delta.
    #[test]
    fn messages_preserves_mixed_calls_across_token_splits(
        eager in proptest::collection::vec(proptest::bool::ANY, 1..9), width in 1usize..220,
    ) {
        let family = family("qwen4");
        let request = messages_tools(&[("read", false), ("write", true)]);
        let mut text = String::new();
        let mut expected = vec![];
        for (i, &live) in eager.iter().enumerate() {
            let name = if live { "write" } else { "read" };
            text += &format!("<tool_call>\n<function={name}>\n<parameter=path>\n{i}.py{}", family.close.concat());
            expected.push(format!(r#"{{"path":"{i}.py"}}"#));
        }
        let chunks: Vec<_> = text.as_bytes().chunks(width).map(|piece| std::str::from_utf8(piece).unwrap()).collect();
        let turns = [turn(&[family.thought, &chunks].concat(), "stop")];
        let opt = ServiceOptions { stream_tool_calls: true, ..defaults() };
        let run = send(family.name, MESSAGES_PATH, &request, opt, true, &turns);
        proptest::prop_assert_eq!(run.reply.calls, expected);
        let mut counts = vec![];
        for event in run.trace.events() {
            if event.get("content_block").and_then(|b| b.get("name")).is_some() {
                counts.push(0);
            }
            if event.get("delta").and_then(|d| d.get("partial_json")).is_some() {
                *counts.last_mut().unwrap() += 1;
            }
        }
        for (live, count) in eager.into_iter().zip(counts) {
            proptest::prop_assert_eq!(count > 1, live);
        }
    }
}

/// A value that is not a string stays with the server until it closes, also when string arguments go out.
#[test]
fn a_list_argument_stays_held_and_gets_the_guard() {
    let tools = r#"[{"type":"function","function":{"name":"edit","strict":true,"parameters":{"type":"object","properties":{
        "path":{"type":"string"},"edits":{"type":"array","items":{"type":"string"}}},
        "required":["path","edits"],"additionalProperties":false}}}]"#;
    let body = json(&format!(
        r#"{{"messages":[{{"role":"user","content":"Edit"}}],"max_tokens":{LIMIT},"enable_thinking":true,"stream":true,
            "stream_options":{{"include_usage":true}},"tools":{tools}}}"#
    ));
    let family = family("qwen4");
    let open = [
        "<tool_call>\n<function=edit>\n",
        "<parameter=path>\n",
        "a.go",
        "\n</parameter>\n",
        "<parameter=edits>\n",
        "[\"",
    ];
    let item = ["regexp", ".Must", "Compile", "(`", "(?i)", "api", "[_-]", "?key", "`)", "\", \""];
    let turns = [turn(&[family.thought, &open, &item.repeat(500)].concat(), "stop")];
    let opt = ServiceOptions { tool_call_retry: true, ..defaults() };
    let run = send("qwen4", CHAT, &body, opt, true, &turns);
    // The client has the start of the call, so no retry can replace it, and the reply must not look complete.
    assert_eq!(run.seen.len(), 1);
    assert_eq!((run.invalid(), run.job(0).1), (Some("tool_call_loop"), true));
    assert_eq!((run.reply.calls.len(), run.reply.end.as_str()), (1, "length"));
    assert!(!run.reply.calls[0].contains("regexp") && !run.reply.text.contains("regexp"), "{:?}", run.reply);
    assert!(run.completion() < MIN_SPAN as i64 + 50);
}

/// A valid call before the loop keeps its place, as with a call that the token limit cuts.
#[test]
fn a_valid_call_before_the_loop_stands() {
    for name in ["checkpoint", "qwen4", "glm5next"] {
        let family = family(name);
        let Turn::Reply(mut pieces, _) = whole(family, true, 1) else { unreachable!() };
        let Turn::Reply(rest, _) = looped(family, false) else { unreachable!() };
        pieces.extend(rest);
        for stream in [false, true] {
            let opt = ServiceOptions { tool_call_retry: true, ..defaults() };
            let turns = [Turn::Reply(pieces.clone(), "stop")];
            let run = send(name, CHAT, &body(CHAT, stream, false), opt, true, &turns);
            assert_eq!((run.seen.len(), run.job(0).1), (1, true), "{name}");
            assert_eq!((run.reply.calls.len(), run.reply.end.as_str()), (1, "length"), "{name}");
            assert_eq!(run.invalid(), Some("tool_call_loop"), "{name}");
        }
    }
}

fn retry_field(run: &Run, path: &str, key: &str) -> Option<Value> {
    let holder = if path == CHAT { run.usage.get("completion_tokens_details")? } else { &run.usage };
    holder.get(key).cloned()
}

#[test]
fn one_retry_replaces_the_loop_with_a_clean_call() {
    for family in FAMILIES.iter().filter(|family| family.retries) {
        for (path, stream, live) in modes() {
            let note = format!("{} {path} stream={stream} live={live}", family.name);
            let opt = ServiceOptions { stream_tool_calls: live, tool_call_retry: true, ..defaults() };
            let turns = [looped(family, true), whole(family, false, 1)];
            let run = send(family.name, path, &body(path, stream, false), opt, true, &turns);
            assert_eq!((run.reply.calls.len(), run.reply.end.as_str()), (1, called(path)), "{note} {:?}", run.reply);
            assert!(!run.reply.fallback && run.reply.text.is_empty(), "{note} {:?}", run.reply);
            assert_eq!(run.seen.len(), 2, "{note}");
            assert_eq!((run.job(0).1, run.job(1).1), (true, false), "{note}");

            // The slot is free before the retry. The new job has the prompt and the thought, and no token of the loop.
            assert!(run.seen[1].alone, "{note}");
            assert_eq!(run.seen[1].text, format!("{PROMPT}{}", family.thought.concat()), "{note}");
            assert!(run.seen[1].request.constraint.is_some(), "{note}");
            let dropped = (family.open.len() + MIN_SPAN) as i64;
            assert!(matches!(retry_field(&run, path, "tool_call_retried"), Some(Value::Bool(true))), "{note}");
            let discarded = retry_field(&run, path, "tool_call_discarded_tokens");
            assert!(matches!(discarded, Some(Value::Int(n)) if n == dropped), "{note} {:?}", run.usage);
            let retries = run.records("crucible_tool_call_retry");
            assert_eq!(retries.len(), 1, "{note}");
            assert_eq!(retries[0].get("invalid").and_then(Value::as_str), Some("tool_call_loop"), "{note}");
            assert!(matches!(retries[0].get("rescued"), Some(Value::Bool(true))), "{note}");
            assert!(run.records("crucible_error").is_empty(), "{note}");
        }
    }
}

#[test]
fn a_retry_that_fails_too_falls_back_and_never_runs_again() {
    for family in FAMILIES.iter().filter(|family| family.retries) {
        let damaged = turn(&[family.open, &["DAMAGED"]].concat(), "stop");
        for (second, loops) in [(looped(family, false), 2), (damaged, 1), (Turn::Refused(503), 1)] {
            for (path, stream, live) in modes() {
                let note = format!("{} {path} stream={stream} live={live} {loops}", family.name);
                let opt = ServiceOptions { stream_tool_calls: live, tool_call_retry: true, ..defaults() };
                let turns = [looped(family, true), second.clone()];
                let run = send(family.name, path, &body(path, stream, false), opt, true, &turns);
                assert_eq!(run.seen.len(), 2, "{note}");
                assert!(run.job(0).1 && run.seen[1].alone, "{note}");
                assert_eq!((run.reply.end.as_str(), run.invalid()), (cut(path), Some("tool_call_loop")), "{note}");
                assert!(run.reply.fallback && run.reply.calls.is_empty(), "{note}");
                assert!(run.reply.text.contains(LINE[1]) && !run.reply.text.contains("DAMAGED"), "{note}");
                // The reply is the first one. The usage and the retry line show the second one.
                let tokens = family.thought.len() + family.open.len() + MIN_SPAN;
                assert_eq!(run.completion(), tokens as i64, "{note}");
                let guard = run.records("crucible_tool_loop_guard");
                let retry: Vec<bool> =
                    guard.iter().map(|g| matches!(g.get("retry"), Some(Value::Bool(true)))).collect();
                assert_eq!(retry, [false, true][..loops], "{note}");
                if loops == 2 {
                    let took = family.open.len() + MIN_SPAN;
                    assert_eq!(run.job(1), (took, true), "{note}");
                    assert_eq!(int(&guard[1], "completion_tokens"), Some((family.thought.len() + took) as i64));
                }
                let retries = run.records("crucible_tool_call_retry");
                assert_eq!(retries.len(), 1, "{note}");
                assert_eq!(retries[0].get("invalid").and_then(Value::as_str), Some("tool_call_loop"), "{note}");
                assert!(matches!(retries[0].get("rescued"), Some(Value::Bool(false))), "{note}");
                let errors = run.records("crucible_error");
                assert_eq!(errors.len(), 1, "{note}");
                assert_eq!(errors[0].get("invalid").and_then(Value::as_str), Some("tool_call_loop"), "{note}");
            }
        }
    }
}

/// The first call failed for another reason. That reason stays when its retry loops.
#[test]
fn a_loop_in_a_retry_keeps_the_reason_of_the_first_call() {
    let family = family("qwen4");
    let bad = ["<tool_call>\n<function=read>\n", "DAMAGED\n", "</function>\n</tool_call>"];
    let turns = [turn(&[family.thought, &bad].concat(), "stop"), looped(family, false)];
    for (path, stream, live) in modes() {
        let opt = ServiceOptions { stream_tool_calls: live, tool_call_retry: true, ..defaults() };
        let run = send("qwen4", path, &body(path, stream, false), opt, true, &turns);
        assert_eq!((run.seen.len(), run.job(1).1), (2, true));
        assert_eq!(run.reply.text, bad.concat());
        assert_eq!(run.invalid(), Some("parameter_tag"));
        assert!(run.job(1).0 < MIN_SPAN + 50);
    }
}

#[test]
fn a_loop_ends_its_own_choice_only() {
    let family = family("qwen4");
    for stream in [false, true] {
        let mut request = body(CHAT, stream, false);
        if let Value::Dict(fields) = &mut request {
            fields.insert("n".into(), Value::Int(3));
        }
        let turns =
            [turn(&[family.thought, &["Plain."]].concat(), "stop"), looped(family, true), whole(family, true, 1)];
        let seen = Submissions::default();
        let mut jobs = Jobs::new("qwen4", &turns, &[], true, seen.clone());
        jobs.streams = 3;
        let trace = serve_with(CHAT, &request, defaults(), |_| jobs);
        assert_eq!(trace.status, [200], "{:?}", trace.writes);
        let bodies = if stream { trace.events() } else { vec![json(&trace.writes.concat())] };
        let mut ends = [String::new(), String::new(), String::new()];
        for choice in bodies.iter().flat_map(|b| b.get("choices").and_then(Value::as_list).unwrap_or_default()) {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                ends[int(choice, "index").unwrap() as usize] += reason;
            }
        }
        assert_eq!(ends, ["stop", "length", "tool_calls"], "stream={stream}");
        let usage = bodies.last().unwrap().get("usage").unwrap();
        assert_eq!(usage.get("tool_call_invalid").and_then(Value::as_str), Some("tool_call_loop"));
        let of = |name: &str| trace.logs.iter().filter(|line| line.starts_with(name)).count();
        assert_eq!((of("crucible_tool_loop_guard "), of("crucible_error ")), (1, 1));
        let seen = seen.lock().unwrap();
        assert!(seen[1].job.taken.load(Ordering::SeqCst) < MIN_SPAN + 50);
    }
}
