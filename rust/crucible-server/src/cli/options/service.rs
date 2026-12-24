//! The options of the client limit, the log lines and the systemd service.
use super::{strings, to_int};
use crate::cli::argparse::{Action, Arg, Kind};

/// The client limit, the log lines and the special tokens in a reply.
pub(super) fn request_log_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--max-requests-per-client".into()],
            dest: "max_requests_per_client".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64"])),
            default: Arg::Int(0),
            default_is_str: false,
            metavar: Some("0..64".into()),
            help: Some("Open completion requests per client address (0, the default: no limit). All loopback clients share one address.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--log-engine-errors".into()],
            dest: "log_engine_errors".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Also log the raw text of engine errors that are not known engine messages. Off by default: such a text could quote request content, so use it only to debug with your own data.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--log-prefix-cache".into()],
            dest: "log_prefix_cache".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Log one stderr line per completed request with prefix-cache hit and miss counts. CRUCIBLE_LOG_PREFIX_CACHE=1 does the same. Off by default.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--content-special-tokens".into()],
            dest: "content_special_tokens".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["text", "parse"])),
            default: Arg::Str("text".into()),
            default_is_str: true,
            metavar: None,
            help: Some("Special-token strings such as <|im_end|> or <tool_call> in message content, tool results, tool arguments and tool definitions: text (default) encodes them as plain text; parse makes them control tokens, as before. Only the chat template writes control tokens with text. Prompts with no such string get the same IDs in both modes.".into()),
            required: false,
        },
    ]
}

/// The systemd service and its watchdog.
pub(super) fn systemd_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--systemd".into()],
            dest: "systemd".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Run as a systemd Type=notify service (the unit that ./crucible service install writes sets it): tell systemd when the engine is loaded and the port listens, feed the watchdog while the engine makes progress, and exit with code 3 when the engine stops. Needs NOTIFY_SOCKET.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--watchdog-stall-seconds".into()],
            dest: "watchdog_stall_seconds".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("10..600".into()),
            help: Some("With --systemd: stop feeding the systemd watchdog when the engine sent no line and made no disk progress for this long (default 50). A hung engine is found within this time plus WatchdogSec.".into()),
            required: false,
        },
    ]
}
