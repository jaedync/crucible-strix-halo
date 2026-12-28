//! The options of the request body and the images.
use super::to_int;
use crate::cli::argparse::{Action, Arg, Kind};

/// The request body limit and the image limits.
pub(super) fn vision_actions() -> Vec<Action> {
    vec![
        Action {
            option_strings: vec!["--max-body-mib".into()],
            dest: "max_body_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Largest request body: 1..64 MiB for text-only (default at least 16 MiB), or 1..1024 MiB with vision active (default 256 MiB).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision".into(), "--no-vision".into()],
            dest: "vision".into(),
            kind: Kind::BoolOptional,
            convert: None,
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Load the vision tower and accept image_url parts (base64 data: URLs). Enabled automatically when the checkpoint has a runnable vision tower and fits in UMA memory. Use --no-vision to disable image input and reclaim RAM.".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-pixels".into()],
            dest: "vision_max_pixels".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: None,
            help: Some("Downscale larger images to this pixel count. Default: the limit of the model family (2560*1440 for Qwen4 and Flash-Next, 2048*2048 for DeepSeek-V4.1 and Hy4.1-flash, 1792*1792 for GLM-5.3 and Muse-Glimmer, 1540*1540 for NemoChonk).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-images".into()],
            dest: "vision_max_images".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Most images in one request (default and limit 256).".into()),
            required: false,
        },
        Action {
            option_strings: vec!["--vision-max-image-mib".into()],
            dest: "vision_max_image_mib".into(),
            kind: Kind::Store,
            convert: Some(to_int),
            choices: None,
            default: Arg::None,
            default_is_str: false,
            metavar: Some("N".into()),
            help: Some("Largest encoded image in MiB (default 16).".into()),
            required: false,
        },
    ]
}
