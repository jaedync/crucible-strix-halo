//! The options of thinking, reply guards and tool calls.
use super::{strings, to_int};
use crate::cli::argparse::{Action, Arg, Kind};
use crate::cli::family;

/// The thinking limits, and the guards of a reply and its tool calls.
pub(super) fn reply_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--thinking-answer-room".into()],
            dest: "thinking_answer_room".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("auto|N".into()),
            help: Some("Reserve N tokens for the answer. The default is auto: 15%% of max_tokens, or max_tokens / 4 up to 1024 tokens if that is more (0 under CRUCIBLE_EXACT=1). Use 0 to disable.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--min-thinking-tokens".into()],
            dest: "min_thinking_tokens".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::Int(256),
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("A thinking request with no explicit thinking budget is served with thinking off when the answer room leaves fewer than N tokens before the close (default 256; 0 = never). Below it the forced close sentence is a large part of the thinking. With the auto answer room, a request that asks for thinking itself keeps it.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--max-thinking-tokens".into()],
            dest: "max_thinking_tokens".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Server default thinking budget. A request's own budget wins.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--stream-tool-calls".into()],
            dest: "stream_tool_calls".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Stream each tool call when it closes, or as it is written with a strict grammar (default on).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--end-of-turn-guard".into()],
            dest: "end_of_turn_guard".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("An end-of-turn token (<|im_end|> or <|endoftext|>) that the model writes inside its reasoning (16 a reply) or inside an open tool call (4 a reply) is kept as text and generation goes on, as in Halogen. A model that quotes a chat template then does not end its reply there. Chat requests only (default on; off: the token ends the reply, as before).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--thinking-loop-guard".into()],
            dest: "thinking_loop_guard".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Guard against runaway loops inside thinking blocks only. Stage 1 suppresses repeated continuation logits while thinking stays open. Stage 2 closes thinking if a hard loop persists. Never intervenes outside thinking. Default on; forced off under CRUCIBLE_EXACT=1.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--tool-loop-guard".into()],
            dest: "tool_loop_guard".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::Str("on".into()),
            default_is_str: true,
            metavar: None,
            help: Some("End a tool call that only repeats itself while the server still holds it back: an exact cycle of up to 256 tokens, 16 copies or more, together 2,048 tokens or more (8,192 for a cycle with fewer than 8 different tokens). The reply falls back with tool_call_loop, or gets its one --tool-call-retry. It never acts on thinking, answer text or streamed arguments, and it changes no logit. Default on; forced off under CRUCIBLE_EXACT=1.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--tool-call-retry".into()],
            dest: "tool_call_retry".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("When a chat reply is only a malformed tool call, run its answer once more after the same reasoning, with a grammar that forces a tool call. The client gets the malformed text only when the retry fails too. A valid call costs nothing. The engine needs structured output. Off by default.".into()),
            required: false,
        },
    ]
}

/// The thinking default of a chat request.
pub(super) fn default_thinking_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--default-thinking".into()],
            dest: "default_thinking".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["on", "off"])),
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some(format!(
                "Thinking for chat requests that omit the switch and effort. Default on for {}. Default off for {}.",
                family::format_family_list(|c| c.default_thinking),
                family::format_family_list(|c| !c.default_thinking),
            )),
            required: false,
        },
    ]
}
