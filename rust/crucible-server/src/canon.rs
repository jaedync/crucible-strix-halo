//! Only a verified recipe for the engine's reported architecture can enable a prime ID.
#[cfg(test)]
mod tests;

use crate::api::{validate_phase_sampling, OUTPUT_SAMPLING_FIELDS};
use crate::error::ApiError;
use crate::request::Request;
use crate::traits::{Backend, SamplingLimits, Tokenizer};
use crucible_chat::{Dict, Value};

#[derive(Default)]
pub(crate) struct Recipe {
    base: Dict,
    output: Option<Dict>,
    tool: Option<Dict>,
    tools_overrides: Dict,
    // Keep the count and its normalization together. Never inherit half a routing rule.
    routing: Option<(i64, bool)>,
}

// Use the ready event's architecture, never a caller-supplied ID or a fallback model name.
// Each production entry requires a verified per-family result.
type FamilyRecipe = (&'static str, fn() -> Recipe);
const VERIFIED: &[FamilyRecipe] = &[
    // Verified on Qwen4-35B-A3B (N=400 2x2 factorial, 1,600 scored receipts):
    // S1R1 vs S0R0 gave +19.9% solves/Mtok (+79.3 [+29.2, +136.8]), -14.3% generated tokens,
    // -15.4% thinking tokens, 65.75% vs 64.00% pass rate (Suite A +3.50 pp), and 0.00% tool fallback.
    ("qwen4_moe", || Recipe {
        base: crate::dict! {
            "temperature" => 0.6,
            "top_p" => 0.95,
            "top_k" => 20,
            "min_p" => 0.0,
            "presence_penalty" => 0.0,
            "frequency_penalty" => 0.0,
            "repetition_penalty" => 1.0,
        },
        output: Some(crate::dict! {"temperature" => 0.5, "top_p" => 0.85, "top_k" => 20}),
        tool: Some(crate::dict! {
            "temperature" => 0.15,
            "top_p" => 0.9,
            "top_k" => 20,
            "presence_penalty" => 0.0,
        }),
        tools_overrides: Dict::new(),
        routing: Some((12, true)),
    }),
    // Verified on Qwen3.8-Flash-Next (N=400 2x2 factorial, 1,600 scored receipts):
    // S0R1 keeps stock T=1.0 / top_p=0.95 / top_k=20 while setting think_moe_top_k=12 with
    // think_moe_alpha_norm=true, halving tool errors (4.0% -> 2.0%) and holding overall accuracy
    // within -0.25 pp of stock (Suite B 0.00 pp) without cold-thinking truncation.
    ("qwen4_exp", || Recipe {
        base: crate::dict! {
            "temperature" => 1.0,
            "top_p" => 0.95,
            "top_k" => 20,
            "min_p" => 0.0,
            "presence_penalty" => 0.0,
            "frequency_penalty" => 0.0,
            "repetition_penalty" => 1.0,
        },
        output: None,
        tool: None,
        tools_overrides: Dict::new(),
        routing: Some((12, true)),
    }),
    // Enabled on Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, N=200 stratified dev+heldout):
    // Setting think_moe_top_k=14 with think_moe_alpha_norm=false (keeping native k=10 prefill and
    // caller sampling intact) scored 171/200 (85.5%) vs 167/200 (83.5%) stock (+2.0 pp directional,
    // exact McNemar p=0.388; Math 40/40 vs 38/40, Code 42/48 vs 40/48, GPQA 32/48 vs 30/48,
    // Tools 39/40 vs 39/40, IFEval 18/24 vs 20/24).
    ("nemochonk", || Recipe {
        base: Dict::new(),
        output: None,
        tool: None,
        tools_overrides: Dict::new(),
        routing: Some((14, false)),
    }),
    #[cfg(test)]
    ("synthetic_matrix", || Recipe {
        base: crate::dict! {"temperature" => 0.4, "repetition_penalty" => 1.0},
        output: Some(crate::dict! {"temperature" => 0.2}),
        tool: Some(crate::dict! {"temperature" => 0.1}),
        tools_overrides: crate::dict! {"temperature" => 0.3},
        routing: Some((5, true)),
    }),
];

/// The recipe of an architecture without the checks against a running engine.
#[cfg(test)]
pub(crate) fn test_recipe(arch: &str) -> Option<Recipe> {
    VERIFIED.iter().find(|(family, _)| *family == arch).map(|(_, recipe)| recipe())
}

pub(crate) fn verified(limits: &SamplingLimits, backend: &dyn Backend, tokenizer: &dyn Tokenizer) -> Option<Recipe> {
    let arch = limits.arch.as_deref()?;
    let (_, recipe) = VERIFIED.iter().find(|(family, _)| *family == arch)?;
    let recipe = recipe();
    let vocab = backend.model_info_vocab();
    if !recipe.valid(vocab, limits) || !backend.output_sampling_ready() {
        return None;
    }
    let marker = |v| match v {
        Value::Int(id) if (0..vocab).contains(&id) => Some(id),
        _ => None,
    };
    let seq = |v: Value| -> Option<Vec<i64>> {
        let list = v.as_list()?;
        if !(1..=16).contains(&list.len()) {
            return None;
        }
        list.iter().map(|item| match item {
            Value::Int(id) if (0..vocab).contains(id) => Some(*id),
            _ => None,
        }).collect()
    };
    let end = marker(tokenizer.think_end_id())?;
    if recipe.tool.is_some() {
        let single = marker(tokenizer.tool_start_id())
            .zip(marker(tokenizer.tool_end_id()))
            .filter(|(start, stop)| start != stop && *start != end);
        let multi = if single.is_none() && limits.tool_sampling_multi {
            seq(tokenizer.tool_start_ids())
                .zip(seq(tokenizer.tool_end_ids()))
                .filter(|(start, stop)| start != stop && start.as_slice() != [end])
        } else {
            None
        };
        if single.is_none() && multi.is_none() {
            return None;
        }
    }
    Some(recipe)
}

impl Recipe {
    fn valid(&self, vocab: i64, limits: &SamplingLimits) -> bool {
        if self.tool.is_some() && !limits.tool_sampling {
            return false;
        }
        if self.routing.is_some_and(|(k, _)| !(1..=limits.think_moe_top_k_max).contains(&k)) {
            return false;
        }
        let patches = [Some(&self.base), self.output.as_ref(), self.tool.as_ref(), Some(&self.tools_overrides)];
        let default = Request::new("chat", "", 1, 0).base_sampling();
        // A tools-only override would silently serve stock requests without tools.
        for fields in patches.into_iter().flatten() {
            let patch = crate::dict! {"prime" => fields.clone()};
            if fields.values().any(Value::is_null) || validate_phase_sampling(&patch, "prime", &default, vocab).is_err()
            {
                return false;
            }
        }
        self.routing.is_some()
            || !self.base.is_empty()
            || self.output.as_ref().is_some_and(|d| !d.is_empty())
            || self.tool.as_ref().is_some_and(|d| !d.is_empty())
    }

    pub fn forces(&self, field: &str) -> bool {
        match field {
            "output_sampling" => self.output.is_some(),
            "tool_sampling" => self.tool.is_some(),
            "think_moe_top_k" | "think_moe_alpha_norm" => self.routing.is_some(),
            _ => false,
        }
    }

    /// Work on the small control map after dialect conversion, before duplicate checks and defaults.
    pub fn apply(&self, out: &mut Dict, has_tools: bool, rules: &mut Vec<String>) -> Result<(), ApiError> {
        let overrides = has_tools.then_some(&self.tools_overrides);
        out.extend(self.base.clone());
        rules.extend(self.base.keys().map(|k| format!("prime:{k}")));
        if let Some(fields) = overrides {
            out.extend(fields.clone());
            rules.extend(fields.keys().map(|k| format!("prime:tools:{k}")));
        }
        let forced = |k: &str| self.base.contains_key(k) || overrides.is_some_and(|d| d.contains_key(k));
        for (name, patch) in [("output_sampling", &self.output), ("tool_sampling", &self.tool)] {
            if apply_phase(out, name, patch.as_ref(), overrides, forced)? {
                rules.push(format!("prime:{name}"));
            }
        }
        if let Some((k, alpha)) = self.routing {
            out.insert("think_moe_top_k".into(), Value::Int(k));
            out.insert("think_moe_alpha_norm".into(), Value::Bool(alpha));
            rules.extend(["prime:think_moe_top_k".into(), "prime:think_moe_alpha_norm".into()]);
        }
        if forced("repetition_penalty") && out.shift_remove("repeat_penalty").is_some() {
            rules.push("prime:repeat_penalty".into());
        }
        if let Some(Value::Dict(extra)) = out.get_mut("extra_body") {
            if extra.contains_key("output_sampling") || extra.contains_key("tool_sampling") {
                return Err(ApiError::param("Put sampling phases outside extra_body.", "extra_body"));
            }
            let before = extra.len();
            extra.retain(|k, _| {
                !forced(k) && !self.forces(k) && !(k == "repeat_penalty" && forced("repetition_penalty"))
            });
            if before != extra.len() {
                rules.push("prime:extra_body".into());
            }
        }
        Ok(())
    }
}

fn apply_phase(
    out: &mut Dict,
    name: &str,
    patch: Option<&Dict>,
    overrides: Option<&Dict>,
    forced: impl Fn(&str) -> bool,
) -> Result<bool, ApiError> {
    let supplied = match out.get_mut(name) {
        None => None,
        Some(Value::Dict(d)) if d.keys().all(|k| OUTPUT_SAMPLING_FIELDS.contains(&k.as_str())) => Some(d),
        _ => return Err(ApiError::param(format!("Use only supported sampling fields in {name}."), name)),
    };
    if let Some(patch) = patch {
        // Replace the entire patch so omitted keys inherit the preceding phase.
        let mut fields = patch.clone();
        for (k, value) in &mut fields {
            if let Some(v) = overrides.and_then(|d| d.get(k)) {
                *value = v.clone();
            }
        }
        out.insert(name.into(), Value::Dict(fields));
        return Ok(true);
    }
    if let Some(fields) = supplied {
        let before = fields.len();
        fields.retain(|key, _| !forced(key));
        return Ok(before != fields.len());
    }
    Ok(false)
}
