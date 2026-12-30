//! The options of server/__main__.py main(): the ArgumentParser of the Python server, action by action (the table was
//! made from the Python parser's _actions, so the names, defaults, metavars, choices and help texts are the same),
//! the type functions (int, float, Path, listen_address), and the typed namespace (Args).
use super::argparse::{Action, Arg, Conv, Kind, Namespace, Parser};
use super::ip::{ip_address, Ip};

mod batch;
mod kv_state;
mod memory;
mod model;
mod network;
mod sampling;
mod service;
mod speculation;
mod thinking;
mod vision;

pub const DESCRIPTION: &str = "Temporary local Crucible server (default 127.0.0.1:8790)";

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| s.to_string()).collect()
}

/// The digits of int() and float() with "_" only between two digits; the text without the underscores.
fn digits_with_underscores(text: &str) -> Option<String> {
    let b: Vec<char> = text.chars().collect();
    for (i, c) in b.iter().enumerate() {
        if *c == '_' && !(i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(|n| n.is_ascii_digit())) {
            return None;
        }
    }
    Some(text.replace('_', ""))
}

/// int(text) in base 10 (ASCII digits; a value beyond 64 bits keeps the sign at the i64 limit).
pub fn to_int(text: &str) -> Result<Arg, Conv> {
    let t = text.trim();
    let (negative, body) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let body = digits_with_underscores(body).ok_or(Conv::Type("int"))?;
    if body.is_empty() || !body.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Conv::Type("int"));
    }
    let value: i128 = body
        .trim_start_matches('0')
        .parse::<i128>()
        .unwrap_or(if body.trim_start_matches('0').is_empty() { 0 } else { i128::MAX });
    let value = if negative { -value } else { value };
    Ok(Arg::Int(value.clamp(i64::MIN as i128, i64::MAX as i128) as i64))
}

/// float(text)
pub fn to_float(text: &str) -> Result<Arg, Conv> {
    let t = text.trim();
    let lower = t.to_ascii_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if lower.len() - unsigned.len() > 1 {
        return Err(Conv::Type("float"));
    }
    let negative = lower.starts_with('-');
    let special = match unsigned {
        "inf" | "infinity" => Some(f64::INFINITY),
        "nan" => Some(f64::NAN),
        _ => None,
    };
    if let Some(v) = special {
        return Ok(Arg::Float(if negative { -v } else { v }));
    }
    let body = digits_with_underscores(unsigned).ok_or(Conv::Type("float"))?;
    let ok = !body.is_empty()
        && body.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | 'e' | '+' | '-'))
        && body.chars().any(|c| c.is_ascii_digit());
    if !ok {
        return Err(Conv::Type("float"));
    }
    let value: f64 = body.parse().map_err(|_| Conv::Type("float"))?;
    Ok(Arg::Float(if negative { -value } else { value }))
}

/// str(pathlib.Path(text)) on POSIX: repeated and trailing slashes and "." parts go; "" is ".".
pub fn normalize_path(text: &str) -> String {
    let root = if text.starts_with("//") && !text.starts_with("///") {
        "//"
    } else if text.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = text.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let joined = format!("{root}{}", parts.join("/"));
    if joined.is_empty() {
        ".".into()
    } else {
        joined
    }
}

pub fn to_path(text: &str) -> Result<Arg, Conv> {
    Ok(Arg::Str(normalize_path(text)))
}

/// listen_address: an IPv4 or IPv6 literal. A host name is refused, so the address never comes from a lookup.
pub fn to_address(text: &str) -> Result<Arg, Conv> {
    match (!text.contains('%')).then(|| ip_address(text)).flatten() {
        Some(_) => Ok(Arg::Str(text.into())),
        None => Err(Conv::Message(format!(
            "{} is not an IPv4 or IPv6 address literal (host names and scope ids are not accepted)",
            crucible_chat::qwen4::py_repr(&crucible_chat::Value::str(text))
        ))),
    }
}

/// The parser of main() (argparse.ArgumentParser(description=...) and its add_argument calls).
pub fn parser(prog: &str, version: &str, columns: usize) -> Parser {
    let mut p = Parser::new(prog, DESCRIPTION, &format!("crucible {version}"), columns);
    for a in actions() {
        p.add(a);
    }
    p.add(Action {
        option_strings: vec!["--pd-config".into()],
        dest: "pd_config".into(),
        kind: Kind::Store,
        convert: None,
        choices: None,
        default: Arg::None,
        default_is_str: false,
        metavar: Some("FILE".into()),
        help: Some("Experimental remote prefill settings (JSON). Disabled by default.".into()),
        required: false,
    });
    p
}

// The wire sentinel is reserved for the word, never a negative numeric input.
pub(crate) const UNLIMITED_WRITE_GIB: i64 = -1;

fn daily_write_limit(text: &str) -> Result<Arg, Conv> {
    if text.eq_ignore_ascii_case("unlimited") {
        return Ok(Arg::Int(UNLIMITED_WRITE_GIB));
    }
    if text.trim().starts_with('-') {
        return Err(Conv::Message("expected 0..65536 or unlimited".into()));
    }
    match to_int(text) {
        Ok(n @ Arg::Int(0..=65536)) => Ok(n),
        _ => Err(Conv::Message("expected 0..65536 or unlimited".into())),
    }
}

fn non_negative_int(text: &str) -> Result<Arg, Conv> {
    if text.trim().starts_with('-') {
        return Err(Conv::Message("expected a non-negative integer".into()));
    }
    to_int(text)
}

/// The groups of options in the order of the --help text. The order is part of the contract.
fn actions() -> Vec<Action> {
    [
        model::checkpoint_actions(),
        model::runtime_actions(),
        network::listen_actions(),
        memory::capacity_actions(),
        batch::slot_actions(),
        kv_state::kv_pool_actions(),
        kv_state::state_disk_actions(),
        network::request_actions(),
        sampling::sampling_actions(),
        vision::vision_actions(),
        thinking::reply_actions(),
        service::request_log_actions(),
        speculation::draft_actions(),
        model::overlay_actions(),
        speculation::draft_stats_actions(),
        thinking::default_thinking_actions(),
        service::systemd_actions(),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The namespace of parse_args, by attribute.
pub struct Args(pub Namespace);

impl Args {
    pub fn get(&self, dest: &str) -> &Arg {
        self.0.get(dest).unwrap_or(&Arg::None)
    }
    pub fn set(&mut self, dest: &str, value: Arg) {
        self.0.insert(dest.into(), value);
    }
    pub fn int(&self, dest: &str) -> Option<i64> {
        self.get(dest).int()
    }
    /// Resolve the legacy hint before either startup path sizes a workspace. An oversized hint
    /// must not force the widest step: it can require more private MTP state than the host has.
    /// Return true when zero-config must also remove the hint from the server command line.
    pub(super) fn normalize_streams(
        &mut self,
        family: super::family::FamilyId,
        loop_adapter: bool,
    ) -> Result<bool, &'static str> {
        let Some(n) = self.int("streams") else { return Ok(false) };
        if self.flag("serial") {
            return Err("--serial runs one request at a time; do not use it with --streams");
        }
        let width = family.paged_step_width(loop_adapter, self.int("short_streams").unwrap_or(0), self.flag("dflash_tree"));
        match width {
            Some(max) if n > max => {
                self.set("streams", Arg::None);
                Ok(true)
            }
            None if n > 16 => Err("Static backends require --streams in 1..16"),
            _ => Ok(false),
        }
    }

    /// The idle delay, the age limit of cold pages (None: off) and the segment floor.
    pub(super) fn kv_pool_controls(&self) -> Result<(Option<f64>, Option<f64>, u64), &'static str> {
        let idle = self.get("kv_idle_shrink_seconds").float();
        if idle.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("--kv-idle-shrink-seconds must be finite and nonnegative (0 disables idle contraction)");
        }
        let cold = self.get("kv_cold_max_idle_seconds").float();
        if cold.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err("--kv-cold-max-idle-seconds must be finite and nonnegative (0 keeps cached prefixes)");
        }
        let cold = cold.filter(|s| *s > 0.0);
        if cold.is_some() && idle == Some(0.0) {
            return Err("--kv-cold-max-idle-seconds needs idle contraction (--kv-idle-shrink-seconds above 0)");
        }
        let segments = self.int("kv_min_segments").unwrap_or(0);
        if !(0..=256).contains(&segments) {
            return Err("--kv-min-segments must be in [0,256] (0 selects the model default)");
        }
        // Canonicalize signed zero before serializing the validated interval for the engine.
        Ok((idle.map(f64::abs), cold, segments as u64))
    }
    /// Validated periodic prefill checkpoint interval (0 = disabled, or positive multiple of 64 up to 1048576).
    pub(super) fn prefill_checkpoint_interval(&self) -> Result<i64, &'static str> {
        let interval = self.int("prefill_checkpoint_interval").unwrap_or(0);
        if !(0..=1_048_576).contains(&interval) || interval % 64 != 0 {
            return Err("--prefill-checkpoint-interval must be 0 or a positive multiple of 64 (up to 1048576)");
        }
        Ok(interval)
    }
    pub fn flag(&self, dest: &str) -> bool {
        self.get(dest).flag()
    }
    pub fn opt_flag(&self, dest: &str) -> Option<bool> {
        match self.get(dest) {
            Arg::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn str(&self, dest: &str) -> Option<String> {
        self.get(dest).str().map(str::to_string)
    }
    /// args.host as the address object.
    pub fn host(&self) -> Ip {
        ip_address(self.get("host").str().unwrap_or("127.0.0.1")).expect("listen_address checked it")
    }
}

/// Requested vision mode from CLI flags: omitted (`Auto`), explicit `--vision` (`On`), or `--no-vision` (`Off`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionMode {
    Auto,
    On,
    Off,
}

impl VisionMode {
    pub fn from_args(args: &Args) -> Self {
        match args.opt_flag("vision") {
            Some(true) => Self::On,
            Some(false) => Self::Off,
            None => Self::Auto,
        }
    }
}

/// True when explicit CLI flags require active vision (vision limits or >64 MiB request body).
pub fn vision_required_by_flags(args: &Args) -> bool {
    args.int("vision_max_pixels").is_some()
        || args.int("vision_max_images").is_some()
        || args.int("vision_max_image_mib").is_some()
        || args.int("max_body_mib").is_some_and(|b| b > 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn regression_numeric_whitespace_matches_python() {
        // Python's numeric conversions accept Unicode spaces, but not ASCII record separators.
        for sep in '\x1c'..='\x1f' {
            assert!(to_int(&format!("{sep}5")).is_err());
            assert!(to_float(&format!("5{sep}")).is_err());
        }
        assert_eq!(to_int("\u{2003}5\t").ok(), Some(Arg::Int(5)));
        assert_eq!(to_float("\t5\u{2003}").ok(), Some(Arg::Float(5.0)));
    }

    proptest! {
        #[test]
        fn prop_signed_option_forms_agree(value in any::<i64>()) {
            let p = parser("crucible", "test", 80);
            let split = p.parse_args(&["--port".into(), value.to_string(), "model".into()]).unwrap();
            let joined = p.parse_args(&["model".into(), format!("--port={value}")]).unwrap();
            prop_assert_eq!(split["port"].int(), Some(value));
            prop_assert_eq!(split, joined);
        }

        #[test]
        fn prop_decimal_clamps_after_applying_sign(
            value in prop_oneof![any::<i128>(), any::<i64>().prop_map(i128::from)],
        ) {
            let digits = value.unsigned_abs().to_string();
            let sign = if value < 0 { '-' } else { '+' };
            let expected = value.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
            prop_assert_eq!(to_int(&format!(" {sign}000_{digits} ")).ok(), Some(Arg::Int(expected)));
        }

        #[test]
        fn prop_float_digit_separators(a in any::<u16>(), b in any::<u16>(), exp in -30i8..30) {
            let plain = format!("-{a}{b}.5e{exp}");
            let grouped = format!("-{a}_{b}.5E{exp}");
            prop_assert_eq!(to_float(&grouped).ok(), Some(Arg::Float(plain.parse().unwrap())));
            let invalid = format!("-{a}_.{b}e{exp}");
            prop_assert!(to_float(&invalid).is_err());
        }

        #[test]
        fn prop_last_vision_flag_and_limits_are_independent(
            flags in prop::collection::vec(any::<bool>(), 0..7), body in 60..70i64, pixels in any::<bool>()
        ) {
            let mut args = vec!["model".to_owned(), format!("--max-body-mib={body}")];
            args.extend(flags.iter().map(|&on| if on { "--vision".into() } else { "--no-vision".into() }));
            if pixels {
                args.push("--vision-max-pixels=4096".into());
            }
            let parsed = Args(parser("crucible", "test", 80).parse_args(&args).unwrap());
            prop_assert_eq!(parsed.opt_flag("vision"), flags.last().copied());
            prop_assert_eq!(vision_required_by_flags(&parsed), pixels || body > 64);
        }
    }

    #[test]
    fn int_follows_python() {
        for (t, v) in [("12", 12), (" 7 ", 7), ("+5", 5), ("-5", -5), ("1_000", 1000), ("007", 7), ("0", 0)] {
            assert_eq!(to_int(t).ok(), Some(Arg::Int(v)), "{t}");
        }
        for t in ["", "1_", "_1", "1__0", "0x10", "1.0", "--1", "q"] {
            assert!(to_int(t).is_err(), "{t}");
        }
    }

    #[test]
    fn float_follows_python() {
        for (t, v) in [("0.5", 0.5), ("1", 1.0), ("-2", -2.0), (".5", 0.5), ("1e3", 1000.0), ("1_0.5", 10.5)] {
            assert_eq!(to_float(t).ok(), Some(Arg::Float(v)), "{t}");
        }
        assert!(matches!(to_float("nan"), Ok(Arg::Float(f)) if f.is_nan()));
        assert_eq!(to_float("-Infinity").ok(), Some(Arg::Float(f64::NEG_INFINITY)));
        for t in ["", "e5", ".", "1e", "x", "--1", "1_"] {
            assert!(to_float(t).is_err(), "{t}");
        }
    }

    #[test]
    fn paged_stream_hints_parse_positive_legacy_values_only() {
        let p = parser("crucible", "test", 100);
        let parse = |s: &str| p.parse_args(&["model".into(), "--streams".into(), s.into()]);
        assert_eq!(Args(p.parse_args(&["model".into()]).unwrap()).int("streams"), None);
        for (s, count) in [("1", 1), ("+17", 17), ("8_192", 8192), ("9223372036854775808", i64::MAX)] {
            assert_eq!(Args(parse(s).unwrap()).int("streams"), Some(count));
        }
        for s in ["0", "-0", "-1", "1.5", "not-a-number"] {
            assert!(parse(s).is_err(), "{s}");
        }
        assert!(help_of("streams").contains("does not limit"));
    }

    #[test]
    fn state_dir_help_distinguishes_paged_and_legacy_files() {
        let help = parser("crucible-server", "test", 80).format_help();
        let text = help.split_whitespace().collect::<Vec<_>>().join(" ");
        for term in ["kv_pages_v1", "64-token", ".kvp", ".gdp", "4,096-token"] {
            assert!(text.contains(term), "Missing {term} in --state-dir help");
        }
    }

    #[test]
    fn paths_follow_pathlib() {
        for (t, v) in
            [("a//b/", "a/b"), ("", "."), ("./a/./b", "a/b"), ("//x", "//x"), ("///x", "/x"), ("/", "/"), ("..", "..")]
        {
            assert_eq!(normalize_path(t), v, "{t}");
        }
    }

    #[test]
    fn mtp_window_default_waits_for_the_checkpoint_family() {
        let p = parser("crucible-server", "0.44.0", 80);
        let parsed = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("parse"));
        assert_eq!(parsed.int("mtp_window"), None);
    }

    fn help_of(dest: &str) -> String {
        let actions = parser("crucible", "0", 100).actions;
        actions.into_iter().find(|a| a.dest == dest).and_then(|a| a.help).unwrap_or_else(|| panic!("{dest} has no help"))
    }

    #[test]
    fn the_vision_max_pixels_help_gives_the_default_of_each_family() {
        use crate::cli::family::{FamilyId, VisionTemplate};
        use std::collections::BTreeSet;
        let help = help_of("vision_max_pixels");
        let named: BTreeSet<i64> = help
            .split(|c: char| !c.is_ascii_digit() && c != '*')
            .filter_map(|word| word.split_once('*'))
            .map(|(w, h)| w.parse::<i64>().unwrap() * h.parse::<i64>().unwrap())
            .collect();
        let templates = FamilyId::ALL.map(|id| id.caps().vision_template);
        let defaults: BTreeSet<i64> = templates
            .into_iter()
            .filter(|template| *template != VisionTemplate::None)
            .map(|template| template.vision_family().max_pixels)
            .collect();
        assert_eq!(named, defaults, "{help}");
    }

    #[test]
    fn the_allowed_host_help_gives_the_default_list_of_a_server_without_a_key() {
        let help = help_of("allowed_host");
        let (_, default) = help.split_once("Default").expect("the help names the default");
        for name in ["localhost", "127.0.0.1", "[::1]", "--host", "--api-key-file"] {
            assert!(default.contains(name), "{name}: {help}");
        }
        assert!(!help.contains("CRUCIBLE_CONTAINER_OPEN_BIND"), "{help}");
        assert!(help.contains("excluding 0.0.0.0 and ::"), "{help}");
        assert!(help.ends_with("Default with --api-key-file is any Host."), "{help}");
    }

    #[test]
    fn kv_cache_dtype_parses_fp16_q8_and_rejects_invalid() {
        let p = parser("crucible-server", "0.44.13", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.str("kv_cache_dtype"), None);
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "fp16".into()]).expect("fp16"));
        assert_eq!(d1.str("kv_cache_dtype").as_deref(), Some("fp16"));
        let d2 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "q8".into()]).expect("q8"));
        assert_eq!(d2.str("kv_cache_dtype").as_deref(), Some("q8"));
        let d3 = Args(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "q8-q4_1".into()]).expect("q8-q4_1"));
        assert_eq!(d3.str("kv_cache_dtype").as_deref(), Some("q8-q4_1"));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--kv-cache-dtype".into(), "fp8".into()]).is_err());
    }

    #[test]
    fn prompt_cache_ram_margin_gib_parses_integer_or_omitted() {
        let p = parser("crucible-server", "0.44.24", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("prompt_cache_ram_margin_gib"), None);
        let d1 = Args(
            p.parse_args(&["/tmp/ckpt".into(), "--prompt-cache-ram-margin-gib".into(), "14".into()]).expect("14"),
        );
        assert_eq!(d1.int("prompt_cache_ram_margin_gib"), Some(14));
        assert!(
            p.parse_args(&["/tmp/ckpt".into(), "--prompt-cache-ram-margin-gib".into(), "notanint".into()]).is_err()
        );
    }

    #[test]
    fn moe_top_k_and_alpha_norm_parse_cleanly() {
        let p = parser("crucible-server", "0.44.24", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("moe_top_k"), None);
        assert!(!d0.flag("moe_alpha_norm"));
        let d1 = Args(
            p.parse_args(&["/tmp/ckpt".into(), "--moe-top-k".into(), "16".into(), "--moe-alpha-norm".into()])
                .expect("override"),
        );
        assert_eq!(d1.int("moe_top_k"), Some(16));
        assert!(d1.flag("moe_alpha_norm"));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--moe-top-k".into(), "abc".into()]).is_err());
    }

    #[test]
    fn vision_bool_optional_parses_auto_on_off_and_last_wins() {
        let p = parser("crucible-server", "0.50.0", 80);
        let auto = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("auto"));
        assert_eq!(auto.opt_flag("vision"), None);
        assert_eq!(VisionMode::from_args(&auto), VisionMode::Auto);

        let on = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision".into()]).expect("on"));
        assert_eq!(on.opt_flag("vision"), Some(true));
        assert_eq!(VisionMode::from_args(&on), VisionMode::On);

        let off = Args(p.parse_args(&["/tmp/ckpt".into(), "--no-vision".into()]).expect("off"));
        assert_eq!(off.opt_flag("vision"), Some(false));
        assert_eq!(VisionMode::from_args(&off), VisionMode::Off);

        let on_then_off =
            Args(p.parse_args(&["/tmp/ckpt".into(), "--vision".into(), "--no-vision".into()]).expect("last off"));
        assert_eq!(VisionMode::from_args(&on_then_off), VisionMode::Off);

        let off_then_on =
            Args(p.parse_args(&["/tmp/ckpt".into(), "--no-vision".into(), "--vision".into()]).expect("last on"));
        assert_eq!(VisionMode::from_args(&off_then_on), VisionMode::On);

        assert!(!vision_required_by_flags(&auto));
        let px = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-pixels".into(), "1000000".into()]).unwrap());
        assert!(vision_required_by_flags(&px));
        let imgs = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-images".into(), "4".into()]).unwrap());
        assert!(vision_required_by_flags(&imgs));
        let imib = Args(p.parse_args(&["/tmp/ckpt".into(), "--vision-max-image-mib".into(), "8".into()]).unwrap());
        assert!(vision_required_by_flags(&imib));
        let body64 = Args(p.parse_args(&["/tmp/ckpt".into(), "--max-body-mib".into(), "64".into()]).unwrap());
        assert!(!vision_required_by_flags(&body64));
        let body65 = Args(p.parse_args(&["/tmp/ckpt".into(), "--max-body-mib".into(), "65".into()]).unwrap());
        assert!(vision_required_by_flags(&body65));
    }

    #[test]
    fn memory_reserve_gib_parses_integer_or_omitted() {
        let p = parser("crucible-server", "0.50.0", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert_eq!(d0.int("memory_reserve_gib"), None);
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--memory-reserve-gib".into(), "12".into()]).expect("12"));
        assert_eq!(d1.int("memory_reserve_gib"), Some(12));
        assert!(p.parse_args(&["/tmp/ckpt".into(), "--memory-reserve-gib".into(), "nope".into()]).is_err());
    }

    #[test]
    fn log_prefix_cache_flag_defaults_off_and_parses() {
        let p = parser("crucible-server", "0.50.0", 80);
        let d0 = Args(p.parse_args(&["/tmp/ckpt".into()]).expect("default"));
        assert!(!d0.flag("log_prefix_cache"));
        let d1 = Args(p.parse_args(&["/tmp/ckpt".into(), "--log-prefix-cache".into()]).expect("enabled"));
        assert!(d1.flag("log_prefix_cache"));
    }
}
