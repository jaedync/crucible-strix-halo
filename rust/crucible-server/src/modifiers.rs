//! The served ID is opaque, even if it ends in a modifier. Only its suffix selects a mode.
use crate::api::ValidateOptions;
use crate::error::ApiError;
use crate::looped::{DEFAULT_LOOP_PASSES, MAX_LOOP_PASSES};
use crate::{ablation, looped};
use crucible_chat::{Dict, Value};

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Modifiers {
    pub canon: bool,
    pub passes: i64,
    pub ablate: bool,
    /// None is ordinary inference. Zero means infer the width from reasoning_effort.
    pub pro: Option<usize>,
}

impl Modifiers {
    pub fn advertised(canon: bool, looping: bool, ablate: bool) -> impl Iterator<Item = Self> {
        // Kiln orders the product by canon, loop, ablation. Only list the default pass count.
        (0..8)
            .map(|bits| Self {
                canon: bits & 4 != 0,
                passes: if bits & 2 != 0 { DEFAULT_LOOP_PASSES } else { 0 },
                ablate: bits & 1 != 0,
                pro: None,
            })
            .filter(move |m| (!m.canon || canon) && (m.passes == 0 || looping) && (!m.ablate || ablate))
    }

    pub fn names(self) -> impl Iterator<Item = &'static str> {
        [(self.canon, "prime"), (self.passes > 0, "loop"), (self.ablate, "ablit"), (self.pro.is_some(), "pro")]
            .into_iter()
            .filter_map(|(on, name)| on.then_some(name))
    }

    pub fn id(self, base: &str) -> String {
        let mut id = base.to_owned();
        for name in self.names() {
            id.push('-');
            id.push_str(name);
        }
        if let Some(n @ 1..) = self.pro {
            id.push_str(&format!("-n{n}"));
        }
        id
    }

    pub fn rules(self, body: &Dict) -> Vec<String> {
        let mut rules = Vec::new();
        if self.ablate {
            rules.push("set:crucible_ablate".into());
        }
        if self.passes > 0 && !body.contains_key(looped::PASSES_FIELD) && !body.contains_key(looped::REQUEST_FIELD) {
            rules.push(format!("set:crucible_loop_passes={}", self.passes));
        }
        rules
    }
}

fn passes(s: &str) -> Option<i64> {
    if s.is_empty() {
        return Some(DEFAULT_LOOP_PASSES);
    }
    let digits = s.strip_prefix("-t")?;
    if digits.starts_with('0') || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok().filter(|n| (1..=MAX_LOOP_PASSES).contains(n))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SuffixError {
    NotModifier,
    BadPasses,
    BadOrder,
}

fn strip_modifier_prefix<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.strip_prefix(prefix).filter(|rest| rest.is_empty() || rest.starts_with('-'))
}

fn starts_with_modifier(s: &str) -> bool {
    ["-prime", "-canon", "-loop", "-ablit", "-pro"].iter().any(|k| strip_modifier_prefix(s, k).is_some())
}

fn is_modifier_token(token: &str) -> bool {
    matches!(token, "prime" | "canon" | "loop" | "ablit" | "looped" | "abliterated" | "pro" | "n4" | "n8" | "n16")
}

fn classify_loop_tail(tail: &str) -> Result<i64, SuffixError> {
    if let Some(n) = passes(tail) {
        return Ok(n);
    }
    if let Some(after_t) = tail.strip_prefix("-t") {
        // Distinguish "-loop-t2-prime" / "-loop-t2-canon" (bad suffix order) from "-loop-t5" or "-loop-t-1" (bad pass count).
        if after_t.split('-').skip(1).any(is_modifier_token) {
            return Err(SuffixError::BadOrder);
        }
        return Err(SuffixError::BadPasses);
    }
    Err(SuffixError::BadOrder)
}

fn parse_suffix(s: &str) -> Result<Modifiers, SuffixError> {
    if s.starts_with('-') && s.split('-').any(|part| part == "pro") {
        let (head, tail) = s.rsplit_once("-pro").ok_or(SuffixError::BadOrder)?;
        if !starts_with_modifier(s) && !head.split('-').skip(1).all(is_modifier_token) {
            return Err(SuffixError::NotModifier);
        }
        let n = match tail {
            "" => 0,
            "-n4" => 4,
            "-n8" => 8,
            "-n16" => 16,
            _ => return Err(SuffixError::BadOrder),
        };
        let prime = strip_modifier_prefix(head, "-prime");
        let canon = prime.is_some();
        let ablate = prime.unwrap_or(head) == "-ablit";
        if !ablate && !prime.unwrap_or(head).is_empty() {
            return Err(SuffixError::BadOrder);
        }
        return Ok(Modifiers { canon, passes: 0, ablate, pro: Some(n) });
    }
    // Long IDs predate prime. Their combined form puts ablation first.
    let legacy = s.strip_prefix(ablation::ABLATED_SUFFIX);
    if let Some(count) = legacy.unwrap_or(s).strip_prefix(looped::LOOPED_SUFFIX) {
        return Ok(Modifiers { canon: false, passes: classify_loop_tail(count)?, ablate: legacy.is_some(), pro: None });
    }
    if legacy == Some("") {
        return Ok(Modifiers { ablate: true, ..Modifiers::default() });
    }
    let prime = strip_modifier_prefix(s, "-prime").or_else(|| strip_modifier_prefix(s, "-canon"));
    let rest = prime.unwrap_or(s);
    let ablate = rest.strip_suffix("-ablit").filter(|head| head.is_empty() || head.starts_with('-'));
    let middle = ablate.unwrap_or(rest);
    if middle.is_empty() {
        return Ok(Modifiers { canon: prime.is_some(), passes: 0, ablate: ablate.is_some(), pro: None });
    }
    if let Some(count) = strip_modifier_prefix(middle, "-loop") {
        let passes = classify_loop_tail(count)?;
        return Ok(Modifiers { canon: prime.is_some(), passes, ablate: ablate.is_some(), pro: None });
    }
    if starts_with_modifier(s) {
        return Err(SuffixError::BadOrder);
    }
    Err(SuffixError::NotModifier)
}

pub(crate) fn resolve<'a>(body: &'a Dict, o: &'a ValidateOptions) -> Result<(&'a str, Modifiers), ApiError> {
    let unknown = || {
        ApiError::param(format!("The loaded model is {}.", o.model), "model")
            .with_status(404)
            .with_code("model_not_found")
    };
    let name = match body.get("model") {
        None => &o.model,
        Some(Value::Str(s)) => s,
        _ => return Err(unknown()),
    };
    let aliases = || o.model_aliases.iter().filter(|a| !a.is_empty());
    if name == &o.model || aliases().any(|a| a == name) {
        return Ok((&o.model, Modifiers::default()));
    }
    // An exact legacy alias can look like a combined mode when --model-name ends in -abliterated.
    // Preserve its original adapter rather than silently enabling another one.
    if o.ablated_names.as_ref().is_some_and(|names| names.contains(name)) {
        return Ok((name, Modifiers { ablate: true, ..Modifiers::default() }));
    }
    if o.looped_names.as_ref().is_some_and(|names| names.contains(name)) {
        return Ok((name, Modifiers { passes: DEFAULT_LOOP_PASSES, ..Modifiers::default() }));
    }
    let roots = std::iter::once(&o.model).chain(aliases());
    let mut best_mode: Option<(usize, Modifiers)> = None;
    let mut best_err: Option<(usize, SuffixError)> = None;
    for base in roots {
        let Some(tail) = name.strip_prefix(base.as_str()) else { continue };
        match parse_suffix(tail) {
            // Discovery lists combinations relative to the primary ID, not the aliases.
            Ok(mode) if base == &o.model => return Ok((name, mode)),
            Ok(mode) => {
                // An alias can contain a valid modifier sequence of a shorter root.
                if best_mode.is_none_or(|(len, _)| base.len() > len) {
                    best_mode = Some((base.len(), mode));
                }
            }
            Err(SuffixError::NotModifier) => {}
            Err(err) => {
                // Keep the error from the longest matching base when aliases share a prefix.
                if best_err.is_none_or(|(len, _)| base.len() > len) {
                    best_err = Some((base.len(), err));
                }
            }
        }
    }
    if let Some((_, mode)) = best_mode {
        return Ok((name, mode));
    }
    match best_err.map(|(_, err)| err) {
        Some(SuffixError::BadPasses) => Err(ApiError::param(
            format!("Loop pass count must be an integer from 1 to {MAX_LOOP_PASSES} (for example -loop-t2)."),
            "model",
        )),
        Some(SuffixError::BadOrder) => {
            let text = if name.split('-').any(|part| part == "pro") {
                "Use suffixes in this order: -prime, -ablit, -pro[-n4|-n8|-n16]. Omit -loop with -pro."
            } else {
                "Use model suffixes in this order: -prime, -loop, -ablit."
            };
            Err(ApiError::param(text, "model"))
        }
        None | Some(SuffixError::NotModifier) => Err(unknown()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn advertised_modes_round_trip_opaque_roots(root in "[水a-z-]{1,12}", mask in 0u8..8) {
            let alias = format!("{root}-prime");
            let options = opts_with_aliases("primary0", &[&root, &alias]);
            let modes: Vec<_> = Modifiers::advertised(mask & 4 != 0, mask & 2 != 0, mask & 1 != 0).collect();
            prop_assert_eq!(modes.len(), 1 << mask.count_ones());
            for mode in modes {
                let body = req(&mode.id(&alias));
                let (_, actual) = resolve(&body, &options).unwrap();
                prop_assert_eq!(actual.names().collect::<Vec<_>>(), mode.names().collect::<Vec<_>>());
                prop_assert_eq!(actual.passes, mode.passes);
            }
        }

        #[test]
        fn explicit_loop_counts_have_one_decimal_form(
            n in -12i64..16,
            padded in any::<bool>(),
            legacy in any::<bool>(),
        ) {
            let marker = if legacy { "looped" } else { "loop" };
            let zero = if padded { "0" } else { "" };
            let body = req(&format!("m-{marker}-t{zero}{n}"));
            let opts = ValidateOptions::new("m");
            let mode = resolve(&body, &opts);
            if !padded && (1..=MAX_LOOP_PASSES).contains(&n) {
                prop_assert_eq!(mode.unwrap().1.passes, n);
            } else {
                let err = mode.unwrap_err();
                prop_assert_eq!((err.status, err.param.as_deref()), (400, Some("model")));
            }
        }
    }

    fn opts_with_aliases(model: &str, aliases: &[&str]) -> ValidateOptions {
        let mut o = ValidateOptions::new(model);
        o.model_aliases = aliases.iter().map(|s| (*s).into()).collect();
        o
    }

    fn req(model: &str) -> Dict {
        let mut d = Dict::new();
        d.insert("model".into(), Value::str(model));
        d
    }

    #[test]
    fn bad_loop_pass_counts_report_pass_range_error_not_suffix_order() {
        let o = opts_with_aliases("crucible", &["my-alias"]);
        for bad in [
            "crucible-loop-t0",
            "crucible-loop-t9",
            "crucible-loop-t01",
            "crucible-loop-t",
            "crucible-loop-tabc",
            "crucible-loop-t-1",
            "crucible-prime-loop-t9-ablit",
            "crucible-canon-loop-t9-ablit",
            "crucible-looped-t0",
            "crucible-looped-t9",
            "crucible-abliterated-looped-t9",
            "my-alias-loop-t9",
            "my-alias-loop-t0",
        ] {
            let err = resolve(&req(bad), &o).unwrap_err();
            assert_eq!(err.status, 400, "{bad}: {err:?}");
            assert!(
                err.message.contains(&format!("1 to {MAX_LOOP_PASSES}")) && !err.message.contains("in this order"),
                "{bad}: got {:?}",
                err.message
            );
        }
    }

    #[test]
    fn bad_suffix_order_on_primary_and_alias_returns_400_order_error() {
        let o = opts_with_aliases("crucible", &["my-alias"]);
        for bad in [
            "crucible-ablit-loop",
            "crucible-loop-ablit-t2",
            "crucible-loop-t2-prime",
            "crucible-loop-t2-canon",
            "crucible-prime-looped",
            "crucible-canon-looped",
            "crucible-prime-canon",
            "crucible-canon-prime",
            "crucible-prime-prime",
            "my-alias-ablit-loop",
            "my-alias-prime-ablit-loop",
            "my-alias-canon-ablit-loop",
            "my-alias-loop-prime",
            "my-alias-loop-canon",
        ] {
            let err = resolve(&req(bad), &o).unwrap_err();
            assert_eq!(err.status, 400, "{bad}: {err:?}");
            assert!(err.message.contains("in this order"), "{bad}: got {:?}", err.message);
        }
        // Unrelated unknown model names still return HTTP 404, including non-delimited prefixes.
        for unknown in
            ["other-model", "crucible-v2", "my-alias-v2", "crucible-primer", "crucible-prime2", "crucible-canonical"]
        {
            let err = resolve(&req(unknown), &o).unwrap_err();
            assert_eq!(err.status, 404, "{unknown}: {err:?}");
        }
        // Prefix-overlapping alias keeps valid resolution and specific pass-count errors ahead of earlier bases.
        let overlap = opts_with_aliases("crucible", &["crucible-ablit"]);
        let overlap_body = req("crucible-ablit-loop");
        let (name, mode) = resolve(&overlap_body, &overlap).unwrap();
        assert_eq!(name, "crucible-ablit-loop");
        assert_eq!(mode.passes, DEFAULT_LOOP_PASSES);
        assert!(!mode.ablate);
        let overlap_bad_passes = req("crucible-ablit-loop-t9");
        let err = resolve(&overlap_bad_passes, &overlap).unwrap_err();
        assert_eq!(err.status, 400);
        assert!(err.message.contains(&format!("1 to {MAX_LOOP_PASSES}")), "got {:?}", err.message);
    }

    #[test]
    fn advertised_primary_mode_precedes_an_alias_suffix() {
        let options = opts_with_aliases("m", &["m-loop"]);
        let body = req("m-loop-ablit");
        let (_, mode) = resolve(&body, &options).unwrap();
        assert!(mode.ablate);
        assert_eq!(mode.passes, DEFAULT_LOOP_PASSES);
    }

    #[test]
    fn a_modifier_in_the_longest_alias_is_opaque() {
        for suffix in ["-prime", "-canon"] {
            let alias = format!("m{suffix}");
            let options = opts_with_aliases("primary", &["m", &alias]);
            let body = req(&format!("{alias}-loop"));
            let (_, mode) = resolve(&body, &options).unwrap();
            assert!(!mode.canon, "{suffix}");
            assert_eq!(mode.passes, DEFAULT_LOOP_PASSES, "{suffix}");
        }
    }

    #[test]
    fn a_catalog_alias_takes_each_modifier_and_only_its_own_family() {
        let options = opts_with_aliases("nemochonk-nano-95b-a7b-preview", &["crucible", "nemochonk"]);
        for (suffix, canon, passes, ablate) in [
            ("", false, 0, false),
            ("-prime", true, 0, false),
            ("-canon", true, 0, false),
            ("-ablit", false, 0, true),
            ("-prime-ablit", true, 0, true),
            ("-loop-ablit", false, DEFAULT_LOOP_PASSES, true),
        ] {
            for root in ["nemochonk", "crucible", "nemochonk-nano-95b-a7b-preview"] {
                let body = req(&format!("{root}{suffix}"));
                let (_, mode) = resolve(&body, &options).unwrap();
                assert_eq!((mode.canon, mode.passes, mode.ablate), (canon, passes, ablate), "{root}{suffix}");
            }
        }
        for other in ["qwen4", "qwen4-prime", "flash-next", "nemochonk-nano", "nemochonk-nano-prime", "nemochonky"] {
            assert_eq!(resolve(&req(other), &options).unwrap_err().status, 404, "{other}");
        }
        assert_eq!(resolve(&req("nemochonk-ablit-prime"), &options).unwrap_err().status, 400);
    }

    #[test]
    fn canon_suffix_stays_a_compat_alias_for_prime() {
        let options = ValidateOptions::new("crucible");
        for (suffix, passes, ablate) in [
            ("-prime", 0, false),
            ("-canon", 0, false),
            ("-canon-ablit", 0, true),
            ("-canon-loop", DEFAULT_LOOP_PASSES, false),
            ("-canon-loop-t3-ablit", 3, true),
        ] {
            let body = req(&format!("crucible{suffix}"));
            let (_, mode) = resolve(&body, &options).unwrap();
            assert!(mode.canon, "{suffix}");
            assert_eq!(mode.passes, passes, "{suffix}");
            assert_eq!(mode.ablate, ablate, "{suffix}");
        }
    }
}
