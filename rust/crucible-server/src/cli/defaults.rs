//! server/api.py ServerDefaults.checked and describe, with the Python value types of each field (int or float), so the
//! start line and the RPC ServerDefaults object match the Python server's.
use super::argparse::Arg;
use super::family::FamilyId;
use super::formats::{self, Num};
use super::options::Args;
use crate::api::{
    MaxDefault, ServerDefaults, MAX_COUNT, OUTPUT_SAMPLING_FIELDS, OUTPUT_SAMPLING_PRESETS, PENALTY_FIELDS, VOCAB,
};
use std::path::Path;

/// A field value of ServerDefaults(...).
#[derive(Clone, Debug, PartialEq)]
pub enum Field {
    Num(Num),
    /// MAX_ALL ("max")
    Max,
    Str(String),
    NonThinking(Box<PyDefaults>),
}

/// ServerDefaults as the keyword arguments that main() gives it (only the given fields; the others keep the
/// dataclass defaults).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PyDefaults {
    pub fields: Vec<(String, Field)>,
    pub greedy_penalties: Option<[f64; 3]>,
    pub sampled_spec_cap: Option<i64>,
    pub refuses_logprobs: bool,
}

/// The dataclass defaults: temperature 0, top_k 0, top_p 1, min_p 0, max_tokens 128, spec 7, max_spec 7,
/// presence_penalty 0.0.
fn built_in(name: &str) -> Field {
    match name {
        "top_p" | "repetition_penalty" => Field::Num(Num::Int(1)),
        "max_tokens" => Field::Num(Num::Int(128)),
        "spec" | "max_spec" => Field::Num(Num::Int(7)),
        "presence_penalty" => Field::Num(Num::Float(0.0)),
        "output_sampling_preset" => Field::Str("none".into()),
        _ => Field::Num(Num::Int(0)),
    }
}

/// str() of a field value.
fn text(field: &Field) -> String {
    match field {
        Field::Num(Num::Int(i)) => i.to_string(),
        Field::Num(Num::Float(f)) => crucible_chat::pyjson::float_repr(*f),
        Field::Max => "max".into(),
        Field::Str(s) => s.clone(),
        Field::NonThinking(_) => "ServerDefaults(...)".into(),
    }
}

fn equal(a: &Field, b: &Field) -> bool {
    match (a, b) {
        (Field::Num(x), Field::Num(y)) => x.f64() == y.f64(),
        (Field::Max, Field::Max) => true,
        (Field::Str(x), Field::Str(y)) => x == y,
        _ => false,
    }
}

/// number(value, field, low, high): a finite number in range, as a float.
fn number(value: &Field, name: &str, low: i64, high: i64) -> Result<Field, String> {
    let message = || format!("{name} must be a finite number in [{low},{high}].");
    match value {
        Field::Num(n) if n.f64().is_finite() && (low as f64) <= n.f64() && n.f64() <= high as f64 => {
            Ok(Field::Num(Num::Float(n.f64())))
        }
        _ => Err(message()),
    }
}

/// integer(value, field, low, high)
fn integer(value: &Field, name: &str, low: i64, high: i64) -> Result<Field, String> {
    match value {
        Field::Num(Num::Int(i)) if low <= *i && *i <= high => Ok(value.clone()),
        _ => Err(format!("{name} must be an integer in [{low},{high}].")),
    }
}

impl FamilyId {
    /// The primary `crucible models` alias of the family. Requests can name it instead of the full model ID.
    pub(super) fn catalog_alias(self) -> Option<&'static str> {
        self.caps().catalog_alias
    }

    pub(super) fn thinking(self) -> bool {
        self.caps().default_thinking
    }

    fn profile(self) -> &'static [(&'static str, Num)] {
        match self {
            Self::FlashNext | Self::Qwen4Moe | Self::Qwen4Dense => &formats::VENDOR_THINKING,
            Self::Glm => &[("temperature", Num::Float(1.0)), ("top_p", Num::Float(0.95))],
            Self::DeepseekV41 => &[("temperature", Num::Float(1.0)), ("top_p", Num::Float(1.0))],
            Self::Inkling => &[("temperature", Num::Float(1.0))],
            Self::MuseGlimmer => &[
                ("temperature", Num::Float(1.0)),
                ("top_p", Num::Float(0.95)),
                ("top_k", Num::Int(64)),
            ],
            Self::NemoChonk => {
                &[("temperature", Num::Float(1.0)), ("top_p", Num::Float(1.0)), ("min_p", Num::Float(0.005))]
            }
            Self::Hy4 | Self::Hy4Flash => &[("temperature", Num::Float(0.9)), ("top_p", Num::Float(1.0))],
            Self::Unknown => &[],
        }
    }

    pub(super) fn defaults(self, checkpoint: &Path, args: &Args, count: Field) -> Result<PyDefaults, String> {
        let caps = self.caps();
        let file =
            formats::generation_defaults(checkpoint).map_err(|e| format!("generation_config.json: {}", e.text))?;
        let vocab = if self == Self::NemoChonk { i64::from(crucible_chat::nemochonk::VOCAB) } else { VOCAB };
        let fields = file.into_iter().map(|(k, v)| (k, Field::Num(v))).collect();
        let mut settings =
            PyDefaults::checked_for_vocab(fields, vocab).map_err(|e| format!("generation_config.json: {e}"))?;
        // A greedy file (including do_sample: false) has no sampling profile to inherit.
        if settings.fields.iter().any(|(k, v)| k == "temperature" && equal(v, &built_in(k))) {
            settings.fields.clear();
        }
        for &(key, value) in self.profile() {
            if !settings.fields.iter().any(|(k, _)| k == key) {
                settings.set(key, Field::Num(value));
            }
        }
        if let Some(dflash_spec) = caps.dflash_spec.filter(|_| args.str("dflash").is_some()) {
            settings.set("spec", Field::Num(Num::Int(dflash_spec)));
            settings.set("max_spec", Field::Num(Num::Int(dflash_spec)));
        } else if matches!(self, Self::NemoChonk | Self::Hy4Flash) {
            let flash = self == Self::NemoChonk && super::nemochonk::is_flash(checkpoint);
            let (spec, max_spec) = match (args.int("mtp_window"), args.int("streams")) {
                (Some(0), _) => (0, 0),
                _ if flash => (super::nemochonk::flash::MTP_DEPTH, super::nemochonk::flash::MTP_DEPTH),
                (_, Some(1)) => (caps.max_spec, caps.max_spec),
                _ => (caps.default_spec, caps.max_spec),
            };
            settings.set("spec", Field::Num(Num::Int(spec)));
            settings.set("max_spec", Field::Num(Num::Int(max_spec)));
        } else if caps.default_spec != 7 || caps.max_spec != 7 {
            settings.set("spec", Field::Num(Num::Int(caps.default_spec)));
            settings.set("max_spec", Field::Num(Num::Int(caps.max_spec)));
        }
        settings.sampled_spec_cap = if args.str("dflash").is_some() { None } else { caps.sampled_spec_cap };
        settings.refuses_logprobs = !caps.supports_logprobs;
        settings.set("max_tokens", count);
        if self.is_qsa() {
            // A Qwen file covers thinking only. Switch stock values but keep pack-specific overrides.
            let mut off = settings.clone();
            for (key, value) in formats::VENDOR_NON_THINKING {
                if formats::VENDOR_THINKING.iter().any(|(k, v)| *k == key && equal(&off.get(key), &Field::Num(*v))) {
                    off.set(key, Field::Num(value));
                }
            }
            settings.set("non_thinking", Field::NonThinking(Box::new(off.with_flags(args, vocab)?)));
        }
        if let Some(preset) = args.str("output_sampling_preset").filter(|value| value != "none") {
            settings.set("output_sampling_preset", Field::Str(preset));
        }
        settings.with_flags(args, vocab)
    }
}

impl PyDefaults {
    fn set(&mut self, key: &str, value: Field) {
        if let Some((_, old)) = self.fields.iter_mut().find(|(k, _)| k == key) {
            *old = value;
        } else {
            self.fields.push((key.to_owned(), value));
        }
    }

    fn with_flags(mut self, args: &Args, vocab: i64) -> Result<Self, String> {
        let (sampled_spec_cap, refuses_logprobs) = (self.sampled_spec_cap, self.refuses_logprobs);
        for key in OUTPUT_SAMPLING_FIELDS {
            let value = match args.get(key) {
                Arg::Float(f) => Num::Float(*f),
                Arg::Int(i) => Num::Int(*i),
                _ => continue,
            };
            self.set(key, Field::Num(value));
        }
        let mut checked = Self::checked_for_vocab(self.fields, vocab)?;
        // Model penalties alter argmax. Only explicit penalties apply to greedy benchmarks.
        checked.greedy_penalties =
            Some(PENALTY_FIELDS.map(|(name, neutral)| args.get(name).float().unwrap_or(neutral)));
        checked.sampled_spec_cap = sampled_spec_cap;
        checked.refuses_logprobs = refuses_logprobs;
        Ok(checked)
    }

    pub fn get(&self, name: &str) -> Field {
        self.fields.iter().find(|(n, _)| n == name).map(|(_, f)| f.clone()).unwrap_or_else(|| built_in(name))
    }

    /// ServerDefaults.checked(**fields): the ApiError text for a bad value.
    pub fn checked(fields: Vec<(String, Field)>) -> Result<PyDefaults, String> {
        Self::checked_for_vocab(fields, VOCAB)
    }

    fn checked_for_vocab(fields: Vec<(String, Field)>, vocab: i64) -> Result<PyDefaults, String> {
        let mut values = fields;
        for (name, value) in values.iter_mut() {
            *value = match name.as_str() {
                "temperature" => number(value, name, 0, 2)?,
                "top_p" | "min_p" => number(value, name, 0, 1)?,
                "presence_penalty" | "frequency_penalty" => match number(value, name, -2, 2)? {
                    // + 0.0: -0.0 becomes 0.0
                    Field::Num(Num::Float(f)) => Field::Num(Num::Float(f + 0.0)),
                    other => other,
                },
                "repetition_penalty" => match value {
                    Field::Num(n) if (0.01..=2.0).contains(&n.f64()) => Field::Num(Num::Float(n.f64())),
                    _ => return Err("repetition_penalty must be a finite number in [0.01,2].".into()),
                },
                "top_k" => integer(value, name, 0, vocab)?,
                "max_tokens" if *value != Field::Max => integer(value, name, 1, MAX_COUNT)?,
                "output_sampling_preset" => match value {
                    Field::Str(s) if OUTPUT_SAMPLING_PRESETS.contains(&s.as_str()) => value.clone(),
                    _ => return Err("output_sampling_preset must be none or vendor-non-thinking.".into()),
                },
                _ => value.clone(),
            };
        }
        Ok(PyDefaults { fields: values, ..PyDefaults::default() })
    }

    // Sampling has a separate log entry for the active mode. The stored profiles include
    // penalties that apply to positive-temperature overrides even on a greedy server.
    pub(super) fn describe_limits(&self) -> String {
        let mut limits = self.clone();
        limits.fields.retain(|(name, _)| matches!(name.as_str(), "max_tokens" | "output_sampling_preset"));
        limits.describe()
    }

    /// Values that differ from the built-in ones.
    pub fn describe(&self) -> String {
        let names = ["temperature", "top_k", "top_p", "min_p", "presence_penalty", "max_tokens"];
        let mut out: Vec<String> = vec![];
        for name in names {
            let value = self.get(name);
            if !equal(&value, &built_in(name)) {
                out.push(format!("{name} {}", text(&value)));
            }
        }
        let mut s = out.join(", ");
        if let Field::NonThinking(nt) = self.get("non_thinking") {
            let parts: Vec<String> = names[..5].iter().map(|n| format!("{n} {}", text(&nt.get(n)))).collect();
            s += &format!("; non-thinking: {}", parts.join(", "));
        }
        if let Field::Str(preset) = self.get("output_sampling_preset") {
            if preset != "none" {
                if !s.is_empty() {
                    s += "; ";
                }
                s += &format!("output-sampling-preset {preset}");
            }
        }
        s
    }

    /// The native api::ServerDefaults.
    pub fn native(&self) -> ServerDefaults {
        let f = |name: &str| match self.get(name) {
            Field::Num(n) => n.f64(),
            _ => 0.0,
        };
        let i = |name: &str| match self.get(name) {
            Field::Num(Num::Int(v)) => v,
            Field::Num(Num::Float(v)) => v as i64,
            _ => 0,
        };
        ServerDefaults {
            temperature: f("temperature"),
            top_k: i("top_k"),
            top_p: f("top_p"),
            min_p: f("min_p"),
            max_tokens: match self.get("max_tokens") {
                Field::Max => MaxDefault::All,
                _ => MaxDefault::Count(i("max_tokens")),
            },
            spec: i("spec"),
            max_spec: i("max_spec"),
            sampled_spec_cap: self.sampled_spec_cap,
            refuses_logprobs: self.refuses_logprobs,
            presence_penalty: f("presence_penalty"),
            frequency_penalty: f("frequency_penalty"),
            repetition_penalty: f("repetition_penalty"),
            greedy_penalties: self.greedy_penalties,
            non_thinking: match self.get("non_thinking") {
                Field::NonThinking(nt) => Some(Box::new(nt.native())),
                _ => None,
            },
            output_sampling_preset: match self.get("output_sampling_preset") {
                Field::Str(s) => s,
                _ => "none".into(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn num(f: f64) -> Field {
        Field::Num(Num::Float(f))
    }

    #[test]
    fn each_catalog_alias_names_a_model_of_its_family() {
        for (family, alias, catalog_family) in [
            (FamilyId::NemoChonk, "nemochonk", "nemochonk"),
            (FamilyId::Qwen4Moe, "qwen4", "qwen4"),
            (FamilyId::FlashNext, "flash-next", "flashnext"),
            (FamilyId::Glm, "glm5", "glm5next"),
            (FamilyId::DeepseekV41, "deepseek", "deepseekv41"),
            (FamilyId::Hy4Flash, "hy4flash", "hy4flash"),
            (FamilyId::Inkling, "inkling2", "inkling2"),
            (FamilyId::MuseGlimmer, "muse-glimmer", "muse_glimmer"),
        ] {
            assert_eq!(family.catalog_alias(), Some(alias));
            assert_eq!(super::super::catalog::find_alias(alias).map(|e| e.family), Some(catalog_family));
        }
        for family in [FamilyId::Qwen4Dense, FamilyId::Hy4, FamilyId::Unknown] {
            assert_eq!(family.catalog_alias(), None);
        }
    }

    #[test]
    fn checked_follows_the_request_ranges() {
        let ok = PyDefaults::checked(vec![
            ("temperature".into(), Field::Num(Num::Int(1))),
            ("max_tokens".into(), Field::Max),
        ])
        .unwrap();
        assert_eq!(ok.get("temperature"), num(1.0));
        assert_eq!(ok.describe(), "temperature 1.0, max_tokens max");
        for (name, value, text) in [
            ("temperature", num(f64::NAN), "temperature must be a finite number in [0,2]."),
            ("top_p", num(1.5), "top_p must be a finite number in [0,1]."),
            ("presence_penalty", num(-3.0), "presence_penalty must be a finite number in [-2,2]."),
            ("top_k", Field::Num(Num::Int(248321)), "top_k must be an integer in [0,248320]."),
            ("max_tokens", Field::Num(Num::Int(0)), "max_tokens must be an integer in [1,262144]."),
        ] {
            assert_eq!(PyDefaults::checked(vec![(name.into(), value)]).unwrap_err(), text);
        }
        let zero = PyDefaults::checked(vec![("presence_penalty".into(), num(-0.0))]).unwrap();
        assert_eq!(text(&zero.get("presence_penalty")), "0.0");
    }

    /// server/tests/test_server_defaults.py test_checked_defaults (max_tokens="all" has no Field: main() refuses
    /// that text before ServerDefaults.checked).
    #[test]
    fn test_checked_defaults() {
        let d = PyDefaults::checked(vec![
            ("temperature".into(), num(0.6)),
            ("top_k".into(), Field::Num(Num::Int(20))),
            ("top_p".into(), num(0.95)),
            ("min_p".into(), num(0.0)),
            ("max_tokens".into(), Field::Max),
        ])
        .unwrap();
        let n = d.native();
        assert_eq!((n.temperature, n.top_k, n.top_p, n.min_p), (0.6, 20, 0.95, 0.0));
        assert_eq!(n.max_tokens, MaxDefault::All);
        for (name, value) in [
            ("temperature", num(2.5)),
            ("temperature", num(f64::NAN)),
            ("top_p", num(1.5)),
            ("min_p", num(-0.1)),
            ("top_k", Field::Num(Num::Int(-1))),
            ("top_k", Field::Num(Num::Int(VOCAB + 1))),
            ("max_tokens", Field::Num(Num::Int(0))),
            ("max_tokens", Field::Num(Num::Int(262145))),
        ] {
            assert!(PyDefaults::checked(vec![(name.into(), value.clone())]).is_err(), "{name} {value:?}");
        }
    }

    /// server/tests/test_server_defaults.py test_non_default_description_names_only_the_changes
    #[test]
    fn test_non_default_description_names_only_the_changes() {
        assert_eq!(PyDefaults::default().describe(), "");
        let d = PyDefaults {
            fields: vec![
                ("temperature".into(), num(0.6)),
                ("top_k".into(), Field::Num(Num::Int(20))),
                ("max_tokens".into(), Field::Max),
            ],
            ..PyDefaults::default()
        };
        assert_eq!(d.describe(), "temperature 0.6, top_k 20, max_tokens max");
        let d = PyDefaults { fields: vec![("max_tokens".into(), Field::Num(Num::Int(512)))], ..Default::default() };
        assert_eq!(d.describe(), "max_tokens 512");
    }

    #[test]
    fn describe_names_the_non_thinking_values() {
        let nt =
            PyDefaults::checked(vec![("temperature".into(), num(0.7)), ("presence_penalty".into(), num(1.5))]).unwrap();
        let d = PyDefaults::checked(vec![
            ("top_k".into(), Field::Num(Num::Int(20))),
            ("non_thinking".into(), Field::NonThinking(Box::new(nt))),
        ])
        .unwrap();
        assert_eq!(
            d.describe(),
            "top_k 20; non-thinking: temperature 0.7, top_k 0, top_p 1, min_p 0, presence_penalty 1.5"
        );
    }

    #[test]
    fn nemo_cli_top_k_uses_the_tekken_vocabulary_only_for_nano() {
        let checkpoint = std::env::temp_dir().join("unused-nano-top-k");
        let mut args = Args(Default::default());
        args.set("top_k", Arg::Int(262_144));
        let settings = FamilyId::NemoChonk.defaults(&checkpoint, &args, Field::Max).unwrap();
        assert_eq!(settings.native().top_k, 262_144);
        assert!(FamilyId::Qwen4Moe.defaults(&checkpoint, &args, Field::Max).is_err());
        args.set("top_k", Arg::Int(262_145));
        assert!(FamilyId::NemoChonk.defaults(&checkpoint, &args, Field::Max).is_err());
    }

    /// A plugin names the request fields that it refuses, and that refusal reaches the client as a 503. The server must
    /// refuse logprobs with a 400 for exactly these families.
    #[test]
    fn logprobs_get_a_400_on_each_family_whose_plugin_refuses_them() {
        use crate::api::{validate_request, ValidateOptions};
        let ffi = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engine/ffi");
        let plugin_refuses = |id: FamilyId| {
            let header = ffi.join(format!("{}_backend.h", id.caps().plugin_name));
            if !header.is_file() {
                return false; // the shared engine session has top_logprobs
            }
            let text = std::fs::read_to_string(&header).unwrap();
            let list = text.split_once("UnsupportedFields[] = {").and_then(|(_, rest)| rest.split_once('}'));
            list.is_some_and(|(fields, _)| fields.contains(r#""top_logprobs""#))
        };
        let checkpoint = std::env::temp_dir().join("unused-logprobs");
        let mut refusing = vec![];
        for id in FamilyId::ALL {
            let mut options = ValidateOptions::new("m");
            options.defaults = id.defaults(&checkpoint, &Args(Default::default()), Field::Max).unwrap().native();
            let check = |kind: &str, body: &str| {
                validate_request(&crucible_chat::pyjson::loads(body).unwrap(), kind, &options)
            };
            for scores in [r#""logprobs": 1"#, r#""logprobs": true, "top_logprobs": 5"#, r#""top_logprobs": 5"#] {
                let body = format!(r#"{{"prompt": "a", "max_tokens": 1, "temperature": 0, {scores}}}"#);
                match check("completion", &body) {
                    Ok(request) => assert!(!plugin_refuses(id) && request.top_logprobs > 0, "{id:?} {body}"),
                    Err(e) => {
                        assert!(plugin_refuses(id), "{id:?} {body}: {}", e.message);
                        assert_eq!((e.status, e.param.as_deref()), (400, Some("logprobs")), "{id:?}");
                        assert_eq!(e.message, "This model does not support logprobs.", "{id:?}");
                    }
                }
            }
            for neutral in [r#""logprobs": false"#, r#""logprobs": null, "top_logprobs": null"#] {
                let body = format!(r#"{{"messages": [{{"role": "user", "content": "a"}}], {neutral}}}"#);
                assert_eq!(check("chat", &body).unwrap().top_logprobs, 0, "{id:?} {body}");
            }
            if plugin_refuses(id) {
                refusing.push(id);
            }
        }
        assert_eq!(refusing, [FamilyId::Glm, FamilyId::Inkling, FamilyId::MuseGlimmer]);
    }

    #[test]
    fn nano_depth_uses_the_resolved_temperature_and_preserves_overrides() {
        use crate::api::{validate_request, ValidateOptions};
        use crate::Value;
        let checkpoint = std::env::temp_dir().join("unused-nano-depth");
        for (slots, window, greedy, sampled) in [(1, 4096, 5, 3), (4, 4096, 3, 3), (1, 0, 0, 0)] {
            let mut args = Args(Default::default());
            args.set("streams", Arg::Int(slots));
            args.set("mtp_window", Arg::Int(window));
            let mut options = ValidateOptions::new("nano");
            options.call_form = Some("nemochonk".into());
            options.defaults = FamilyId::NemoChonk.defaults(&checkpoint, &args, Field::Max).unwrap().native();
            let check = |body| validate_request(&Value::Dict(body), "completion", &options).unwrap().spec;
            assert_eq!(check(crate::dict! {"prompt" => "a"}), sampled);
            assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0}), greedy);
            assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0.01}), sampled);
            assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0, "spec" => 0}), 0);
            if window > 0 {
                assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 1, "spec" => 5}), 5);
                assert_eq!(check(crate::dict! {"prompt" => "a", "temperature" => 0, "spec" => 2}), 2);
            }
        }
    }

    #[test]
    fn nemo_defaults_only_offer_speculation_when_the_draft_is_loaded() {
        let checkpoint = std::env::temp_dir().join("unused-nano-defaults");
        for (window, default_spec, max_spec) in [(4096, 3, 5), (0, 0, 0)] {
            let mut args = Args(Default::default());
            args.set("mtp_window", Arg::Int(window));
            let d = FamilyId::NemoChonk.defaults(&checkpoint, &args, Field::Max).unwrap().native();
            assert_eq!((d.temperature, d.top_p, d.min_p), (1.0, 1.0, 0.005));
            assert_eq!((d.spec, d.max_spec), (default_spec, max_spec));
        }
        let mut df_args = Args(Default::default());
        df_args.set("dflash", Arg::Str("/tmp/dflash2".into()));
        let df = FamilyId::NemoChonk.defaults(&checkpoint, &df_args, Field::Max).unwrap().native();
        assert_eq!((df.spec, df.max_spec), (15, 15));
        assert_eq!(df.sampled_spec_cap, None);
        // H1 regression: default temperature=1.0 HTTP request omitting spec keeps spec=15 with --dflash.
        use crate::api::{validate_request, ValidateOptions};
        let mut opts = ValidateOptions::new("nano");
        opts.call_form = Some("nemochonk".into());
        opts.defaults = df;
        let req = validate_request(&crate::Value::Dict(crate::dict! {"prompt" => "a"}), "completion", &opts).unwrap();
        assert_eq!(req.spec, 15);
        let req_t1 = validate_request(
            &crate::Value::Dict(crate::dict! {"prompt" => "a", "temperature" => 1.0}),
            "completion",
            &opts,
        )
        .unwrap();
        assert_eq!(req_t1.spec, 15);
    }

    #[test]
    fn qwen4_coding_sampler_defaults_are_safe_against_t0_and_presence_penalty() {
        let dir = std::env::temp_dir().join(format!("crucible-q4-sampler-audit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let empty_args = Args(Default::default());

        for (case, gen_cfg) in [
            ("missing", None),
            ("greedy_do_sample_false", Some(r#"{"do_sample": false, "temperature": 0.0}"#)),
            ("greedy_temp_zero", Some(r#"{"do_sample": true, "temperature": 0.0}"#)),
            ("vendor_thinking", Some(r#"{"do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#)),
        ] {
            let sub = dir.join(case);
            std::fs::create_dir_all(&sub).unwrap();
            if let Some(cfg) = gen_cfg {
                std::fs::write(sub.join("generation_config.json"), cfg).unwrap();
            }
            for family in [FamilyId::Qwen4Moe, FamilyId::Qwen4Dense] {
                assert!(family.thinking(), "{family:?} must default to thinking mode");
                let defs = family.defaults(&sub, &empty_args, Field::Max).unwrap().native();
                // Thinking coding mode: never implicit T=0 loop trap; presence_penalty strictly 0.0.
                assert_eq!(defs.temperature, 1.0, "{case} {family:?}");
                assert_eq!(defs.top_p, 0.95, "{case} {family:?}");
                assert_eq!(defs.top_k, 20, "{case} {family:?}");
                assert_eq!(defs.presence_penalty, 0.0, "{case} {family:?}");
                assert_eq!(defs.output_sampling_preset, "none", "{case} {family:?}");
                // Non-thinking profile uses vendor non-thinking parameters cleanly.
                let nt = defs.for_mode(false);
                assert_eq!(nt.temperature, 0.7, "{case} {family:?}");
                assert_eq!(nt.top_p, 0.8, "{case} {family:?}");
                assert_eq!(nt.top_k, 20, "{case} {family:?}");
                assert_eq!(nt.presence_penalty, 1.5, "{case} {family:?}");
                // Explicit T=0 clears default penalties so greedy benchmarks remain exact.
                assert_eq!(nt.penalties(0.0), [0.0, 0.0, 1.0], "{case} {family:?}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
