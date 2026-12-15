//! The served ID is opaque, even if it ends in a modifier. Only its suffix selects a mode.
use crate::api::ValidateOptions;
use crate::error::ApiError;
use crate::looped::{DEFAULT_LOOP_PASSES, MAX_LOOP_PASSES};
use crate::{ablation, looped};
use crucible_chat::{Dict, Value};

#[derive(Clone, Copy, Default)]
pub(crate) struct Modifiers {
    pub canon: bool,
    pub passes: i64,
    pub ablate: bool,
}

impl Modifiers {
    pub fn advertised(canon: bool, looping: bool, ablate: bool) -> impl Iterator<Item = Self> {
        // Kiln orders the product by canon, loop, ablation. Only list the default pass count.
        (0..8)
            .map(|bits| Self {
                canon: bits & 4 != 0,
                passes: if bits & 2 != 0 { DEFAULT_LOOP_PASSES } else { 0 },
                ablate: bits & 1 != 0,
            })
            .filter(move |m| (!m.canon || canon) && (m.passes == 0 || looping) && (!m.ablate || ablate))
    }

    pub fn names(self) -> impl Iterator<Item = &'static str> {
        [(self.canon, "canon"), (self.passes > 0, "loop"), (self.ablate, "ablit")]
            .into_iter()
            .filter_map(|(on, name)| on.then_some(name))
    }

    pub fn id(self, base: &str) -> String {
        let mut id = base.to_owned();
        for name in self.names() {
            id.push('-');
            id.push_str(name);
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

fn suffix(s: &str) -> Option<Modifiers> {
    // Long IDs predate canon. Their combined form puts ablation first.
    let legacy = s.strip_prefix(ablation::ABLATED_SUFFIX);
    if let Some(count) = legacy.unwrap_or(s).strip_prefix(looped::LOOPED_SUFFIX) {
        return Some(Modifiers { canon: false, passes: passes(count)?, ablate: legacy.is_some() });
    }
    if legacy == Some("") {
        return Some(Modifiers { ablate: true, ..Modifiers::default() });
    }
    let canon = s.strip_prefix("-canon");
    let rest = canon.unwrap_or(s);
    let ablate = rest.strip_suffix("-ablit");
    let middle = ablate.unwrap_or(rest);
    let passes = if middle.is_empty() { 0 } else { passes(middle.strip_prefix("-loop")?)? };
    Some(Modifiers { canon: canon.is_some(), passes, ablate: ablate.is_some() })
}

pub(crate) fn resolve<'a>(body: &'a Dict, o: &'a ValidateOptions) -> Result<(&'a str, Modifiers), ApiError> {
    let unknown = || ApiError::param(format!("The loaded model is {}.", o.model), "model").with_status(404);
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
    for base in roots {
        if let Some(mode) = name.strip_prefix(base).and_then(suffix) {
            return Ok((name, mode));
        }
    }
    if name.strip_prefix(&o.model).is_some_and(|s| ["-canon", "-loop", "-ablit"].iter().any(|k| s.starts_with(k))) {
        return Err(ApiError::param("Use model suffixes in this order: -canon, -loop, -ablit.", "model"));
    }
    Err(unknown())
}
