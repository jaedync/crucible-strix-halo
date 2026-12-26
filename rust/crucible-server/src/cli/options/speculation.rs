//! The options of speculative decoding and the draft capture.
use super::{strings, to_int, to_path};
use crate::cli::argparse::{Action, Arg, Kind};
use crate::cli::family;

/// The draft sources, their limits and the draft capture.
pub(super) fn draft_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--lookup".into()],
            dest: "lookup".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: Some(strings(&["0", "1", "2", "3", "4", "5", "6", "7"])),
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..7".into()),
            help: Some("Prompt lookup depth for speculative requests. The default is 0 for Hy4.1-flash and NemoChonk, and 7 for other models. Set 0 to disable lookup.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--mtp".into()],
            dest: "mtp".into(),
            kind: Kind::Store,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("FILE".into()),
            help: Some("Hy4.1-flash: use this EXL3 or BF16 DFly2-LC draft instead of mtp.safetensors.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--mtp-window".into()],
            dest: "mtp_window".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("0..262144".into()),
            help: Some("MTP warm-up rows (mtp_prefix). On Qwen4 (default 0) and Flash-Next (default 4096), 0 sets an unbounded full-prompt MTP window; send \"spec\": 0 in the request JSON to disable MTP during serving. On GLM-5.3 (default 4096), Hy4.1-flash and DeepSeek-V4.1, 0 disables MTP at startup. NemoChonk defaults to MTP-5 for single-slot greedy requests and MTP-3 otherwise. Set 0 to disable it. Set CRUCIBLE_EXACT=1 for byte-exact greedy runs.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture".into()],
            dest: "draft_capture".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some("Batch mode, default off (#122): write draft vocabulary data of finished turns to DIR (absolute, made 0700). Never text, request IDs or times finer than the day.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture-mode".into()],
            dest: "draft_capture_mode".into(),
            kind: Kind::Store,
            convert: None,
            choices: Some(strings(&["counts", "tokens"])),
            default: Arg::Str("counts".into()),
            default_is_str: true,
            metavar: None,
            help: Some("counts (default): block counts of generated tokens per day and turn class, numbers only; it never writes a token ID. tokens: a token ID spool for the machine-only training pipeline; only this exact value turns it on, and it needs the user's explicit approval.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-capture-max-gib".into()],
            dest: "draft_capture_max_gib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("1..1024".into()),
            help: Some("tokens mode: the spool size limit over all days (default 8).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--draft-blocks".into()],
            dest: "draft_blocks".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("FILE".into()),
            help: Some("Batch mode: the draft head's 128-token vocabulary blocks (sorted unique IDs, comma-separated; default the built-in 64K head). It changes only the drafts, never an output (#122).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--dflash".into()],
            dest: "dflash".into(),
            kind: Kind::Store,
            convert: Some(to_path),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("DIR".into()),
            help: Some(format!(
                "DFlash 2 draft directory for {}.",
                family::format_family_list(|c| c.supports_dflash),
            )),
            required: false,
        },
        Action {
            option_strings: vec!["--dflash-tree".into()],
            dest: "dflash_tree".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Verify draft tokens in a tree. Requires --dflash (Inkling 2 with --streams 1, Muse-Glimmer with --streams 1..8, or NemoChonk with --streams 1..8).".into()),
            required: false,
        },
    ]
}

/// The draft token counts.
pub(super) fn draft_stats_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--draft-stats".into()],
            dest: "draft_stats".into(),
            kind: Kind::StoreTrue,
            convert: None,
            choices: None,
            default: Arg::Bool(false),
            default_is_str: false,
            metavar: None,
            help: Some("Batch mode, default off (#122; needs --draft-capture in counts mode): also write counts of draft tokens by position, turn class and rejected target token to DIR/draft-stats-DAY.json. Counts of single token IDs only; the engine merges each request before it reports.".into()),
            required: false,
        },
    ]
}
