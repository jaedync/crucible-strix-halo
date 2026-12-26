//! Keep the prompt in compact form between submission and the engine. A Value per ID
//! costs much more than the integer, especially when a stage poll copies a long request.
use super::backend::{dumps_line, EngineConfig, SubmitOptions};
use super::lines::{advance_seq_match, int_of};
use crucible_chat::{Dict, Value};
use std::sync::OnceLock;

pub(super) struct Prompt {
    ids: Box<[i64]>,
    line: String,
    expanded: OnceLock<Dict>,
}

pub struct Payload {
    pub(super) fields: Dict,
    pub(super) prompt: Option<Prompt>,
}

impl Prompt {
    pub(super) fn line(&self) -> &str {
        &self.line
    }
    pub(super) fn ids(&self) -> &[i64] {
        &self.ids
    }
    #[cfg(test)]
    pub(super) fn is_expanded(&self) -> bool {
        self.expanded.get().is_some()
    }
    pub(super) fn len(&self) -> i64 {
        self.ids.len() as i64
    }
}

/// The input route changes at the close, but tool matching starts after it.
/// If the optional opening is absent, the first token is already output.
pub(super) fn thinking_boundary(generated: &[i64], start: Option<i64>, end: i64) -> Option<(usize, &[i64])> {
    if start.zip(generated.first()).is_some_and(|(open, &first)| open != first) {
        return Some((0, generated));
    }
    let index = generated.iter().position(|&token| token == end)?;
    Some((index, &generated[index + 1..]))
}

/// Both a continuation and a LIFO resume replay committed output, never prompt or thinking tokens.
pub(super) fn resume_tool_phase(fields: &mut Dict, output: &[i64], tool_match_ready: bool) {
    if !fields.contains_key("tool_sampling") || output.is_empty() {
        return;
    }
    let options = SubmitOptions::from_dict(fields);
    let mut active = int_of(fields.get("in_tool_call")) == Some(1);
    if let (Some(Some(start)), Some(Some(end))) = (options.tool_start_ids, options.tool_end_ids) {
        let mut matched = int_of(fields.get("tool_match_len")).unwrap_or(0) as usize;
        for &token in output {
            let pattern = if active { &end } else { &start };
            matched = advance_seq_match(pattern, matched, token);
            if matched == pattern.len() {
                active = !active;
                matched = 0;
            }
        }
        if matched == 0 || !tool_match_ready {
            fields.shift_remove("tool_match_len");
        } else {
            fields.insert("tool_match_len".into(), Value::Int(matched as i64));
        }
    } else if let (Some(Some(start)), Some(Some(end))) = (options.tool_start_id, options.tool_end_id) {
        if let Some(&last) = output.iter().rev().find(|&&id| id == start || id == end) {
            active = last == start;
        }
    }
    if active {
        fields.insert("in_tool_call".into(), Value::Int(1));
    } else {
        fields.shift_remove("in_tool_call");
    }
}

fn has_routed_thinking(fields: &Dict, config: &EngineConfig) -> bool {
    fields.contains_key("think_moe_top_k")
        || (config.router_bias_ready
            && (int_of(fields.get("in_thinking")) == Some(1)
                || fields.contains_key("think_moe_start")
                || fields.contains_key("think_moe_end")))
}

impl Payload {
    pub(super) fn with_shared_prefix(&self, cut: usize) -> Self {
        let mut fields = self.fields.clone();
        fields.insert("shared_prefix_tokens".into(), Value::Int(cut as i64));
        match &self.prompt {
            Some(prompt) => Self::prepare(fields, prompt.ids()).0,
            None => Self { fields, prompt: None },
        }
    }

    /// Name the pause that a resumed payload continues. Only a routed reply has a history to restore.
    pub(super) fn with_pause_id(self, generation: u64, config: &EngineConfig) -> Self {
        if !config.pause_id_ready || !has_routed_thinking(&self.fields, config) {
            return self;
        }
        let mut fields = self.fields.clone();
        fields.insert("pause_id".into(), super::batch::id_value(generation));
        match &self.prompt {
            Some(prompt) => Self::prepare(fields, prompt.ids()).0,
            None => Self { fields, prompt: None },
        }
    }

    /// Build a resumed open payload whose `ids` concatenate the original prompt and already-emitted tokens,
    /// with `max_tokens` reduced to the remaining budget and `constraint_from` / `penalty_prompt` anchored.
    pub(super) fn with_resumed_tokens(
        &self,
        generated: &[i64],
        remaining_max_tokens: i64,
        original_prompt_len: i64,
        optional_think_start: Option<i64>,
        config: &EngineConfig,
    ) -> Self {
        let mut fields = self.fields.clone();
        fields.insert("max_tokens".into(), Value::Int(remaining_max_tokens));
        fields.shift_remove("ids");
        // The engine counts the output of the resumed request from zero.
        if let Some(pause) = int_of(fields.get("pause_at")) {
            let left = pause - generated.len() as i64;
            if left > 0 {
                fields.insert("pause_at".into(), Value::Int(left));
            } else {
                fields.shift_remove("pause_at");
            }
        }
        // Single-use PD tickets are already consumed on the initial open; resumed turns recover locally.
        if fields.shift_remove("pd_ticket").is_some()
            && fields.get("cache_control").and_then(Value::as_str) == Some("refresh")
        {
            // Only auto requests qualify for PD. The refresh override belongs to the ticket.
            fields.insert("cache_control".into(), Value::str("auto"));
        }
        fields.shift_remove("pd_full_logits");
        if fields.contains_key("constraint") && !fields.contains_key("constraint_from") {
            fields.insert("constraint_from".into(), Value::Int(original_prompt_len));
        }
        if !fields.contains_key("penalty_prompt") {
            fields.insert("penalty_prompt".into(), Value::Int(original_prompt_len));
        }
        let routed_thinking = has_routed_thinking(&fields, config);
        if config.think_moe_start_ready && routed_thinking {
            // A continuation can itself pause. Its prompt already includes generated rows.
            fields.entry("think_moe_start".into()).or_insert(Value::Int(original_prompt_len));
        }
        if int_of(fields.get("in_thinking")) == Some(1) {
            let boundary = int_of(fields.get("think_end_id"))
                .and_then(|end| thinking_boundary(generated, optional_think_start, end));
            if let Some((idx, output)) = boundary {
                fields.insert("in_thinking".into(), Value::Int(0));
                fields.shift_remove("thinking_dry");
                if routed_thinking {
                    fields.insert("think_moe_end".into(), Value::Int(original_prompt_len + idx as i64));
                }
                resume_tool_phase(&mut fields, output, config.tool_match_ready);
            }
        } else {
            resume_tool_phase(&mut fields, generated, config.tool_match_ready);
        }
        let mut combined: Vec<i64> = match &self.prompt {
            Some(prompt) => prompt.ids().to_vec(),
            None => self
                .fields
                .get("ids")
                .and_then(Value::as_list)
                .map(|l| l.iter().filter_map(|v| super::lines::int_of(Some(v))).collect())
                .unwrap_or_default(),
        };
        combined.extend_from_slice(generated);
        Self::prepare(fields, &combined).0
    }

    /// The size gate and the engine must see the same bytes. Only signed integers
    /// bypass pyjson; it still handles all strings, floats, constraints and schemas.
    pub(super) fn prepare(fields: Dict, ids: &[i64]) -> (Self, usize) {
        let value = Value::Dict(fields);
        let encoded = dumps_line(&value, false);
        let Value::Dict(mut fields) = value else { unreachable!() };
        let Some(encoded) = encoded else {
            // Preserve serial allow_nan and batch rejection for non-finite test inputs.
            fields.shift_insert(0, "ids".into(), crate::pyval::ints(ids));
            let size = dumps_line(&Value::Dict(fields.clone()), true).map_or(usize::MAX, |s| s.len());
            return (Self { fields, prompt: None }, size);
        };
        // A vocabulary ID normally takes at most six digits plus its separator.
        let mut line = String::with_capacity(encoded.len() + 10 + ids.len() * 7);
        line.push_str(r#"{"ids":["#);
        let mut digits = [0u8; 20];
        for (i, &id) in ids.iter().enumerate() {
            if i != 0 {
                line.push(',');
            }
            if id < 0 {
                line.push('-');
            }
            let mut n = id.unsigned_abs();
            let mut pos = digits.len();
            loop {
                pos -= 1;
                digits[pos] = b'0' + (n % 10) as u8;
                n /= 10;
                if n == 0 {
                    break;
                }
            }
            // All bytes in digits[pos..] are ASCII '0'..='9'.
            let s = std::str::from_utf8(&digits[pos..]).expect("ascii decimal");
            line.push_str(s);
        }
        line.push(']');
        if !fields.is_empty() {
            line.push(',');
        }
        line.push_str(&encoded[1..]);
        let size = line.len();
        let prompt = Prompt { ids: ids.into(), line, expanded: OnceLock::new() };
        (Self { fields, prompt: Some(prompt) }, size)
    }
}

/// The dict view is for inspection and the scripted engine hooks. The worker reads
/// metadata from fields and sends the encoded line, so it never expands the IDs.
impl std::ops::Deref for Payload {
    type Target = Dict;
    fn deref(&self) -> &Dict {
        let Some(prompt) = &self.prompt else { return &self.fields };
        prompt.expanded.get_or_init(|| {
            let mut full = self.fields.clone();
            full.shift_insert(0, "ids".into(), crate::pyval::ints(&prompt.ids));
            full
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn optional_think_replays_direct_tool_but_ignores_markers_inside_thinking() {
        let fields = crate::dict! {
            "in_thinking" => 1i64, "think_end_id" => 35i64, "think_moe_top_k" => 12i64,
            "tool_sampling" => crate::dict! {"temperature" => 0.0}, "tool_start_id" => 9i64, "tool_end_id" => 2i64
        };
        let (payload, _) = Payload::prepare(fields, &[1, 3, 4]);
        let nano = EngineConfig { think_moe_start_ready: true, ..Default::default() };
        let direct = payload.with_resumed_tokens(&[9, 1234], 8, 3, Some(34), &nano);
        assert_eq!(int_of(direct.get("think_moe_start")), Some(3));
        assert_eq!(int_of(direct.get("think_moe_end")), Some(3));
        assert_eq!(int_of(direct.get("in_tool_call")), Some(1));
        let thinking = payload.with_resumed_tokens(&[34, 9], 8, 3, Some(34), &nano);
        assert_eq!(int_of(thinking.get("in_thinking")), Some(1));
        assert!(!thinking.contains_key("in_tool_call"));
        assert_eq!(int_of(thinking.get("think_moe_start")), Some(3));
        assert!(!thinking.contains_key("think_moe_end"));
        let closed = thinking.with_resumed_tokens(&[11, 35, 9], 5, 5, None, &nano);
        assert_eq!(int_of(closed.get("think_moe_start")), Some(3));
        assert_eq!(int_of(closed.get("think_moe_end")), Some(6));
        assert_eq!(int_of(closed.get("in_thinking")), Some(0));
        let again = closed.with_resumed_tokens(&[17], 4, 8, None, &nano);
        assert_eq!(int_of(again.get("think_moe_start")), Some(3));
        assert_eq!(int_of(again.get("think_moe_end")), Some(6));
    }

    #[test]
    fn resumed_tool_phase_preserves_partial_delimiters_and_inherited_settings() {
        let fields = crate::dict! {
            "in_thinking" => 1i64, "think_end_id" => 35i64, "think_moe_top_k" => 12i64,
            "output_sampling" => crate::dict! {"temperature" => 0.6},
            "tool_sampling" => crate::dict! {"temperature" => 0.0},
            "tool_start_ids" => crate::pyval::ints(&[9, 9, 8]), "tool_end_ids" => crate::pyval::ints(&[7, 2])
        };
        let (payload, _) = Payload::prepare(fields, &[1, 34]);
        let tokens = [9, 9, 8, 35, 9, 9, 9, 8, 7, 2];
        let legacy = payload.with_resumed_tokens(&tokens[..7], 13, 2, None, &EngineConfig::default());
        assert!(!legacy.contains_key("tool_match_len"));
        assert!(!legacy.contains_key("think_moe_start"));
        let multi = EngineConfig { tool_match_ready: true, ..Default::default() };
        for (n, active, matched) in [(3, 0, 0), (4, 0, 0), (7, 0, 2), (8, 1, 0), (9, 1, 1), (10, 0, 0)] {
            let resumed = payload.with_resumed_tokens(&tokens[..n], 20 - n as i64, 2, None, &multi);
            let get = |key: &str| super::super::lines::int_of(resumed.fields.get(key)).unwrap_or(0);
            assert_eq!(get("in_thinking"), i64::from(n < 4));
            assert_eq!(get("think_moe_end"), if n < 4 { 0 } else { 5 });
            assert_eq!(get("in_tool_call"), active);
            assert_eq!(get("tool_match_len"), matched);
            for field in ["output_sampling", "tool_sampling", "tool_start_ids", "tool_end_ids"] {
                assert!(crucible_chat::value::py_eq(&resumed.fields[field], &payload.fields[field]));
            }
        }
    }

    proptest! {
        #[test]
        fn resumed_nano_tool_phase(initial in any::<bool>(), tokens in prop::collection::vec(prop_oneof![Just(9i64), Just(2), Just(35), Just(5)], 0..64)) {
            let fields = crate::dict! {
                "in_tool_call" => i64::from(initial), "tool_sampling" => crate::dict! {"temperature" => 0.0},
                "tool_start_id" => 9i64, "tool_end_id" => 2i64
            };
            let (payload, _) = Payload::prepare(fields, &[1]);
            let resumed = payload.with_resumed_tokens(&tokens, 10, 1, None, &EngineConfig::default());
            let expected = tokens.iter().fold(initial, |active, &id| id == 9 || (active && id != 2));
            prop_assert_eq!(super::super::lines::int_of(resumed.fields.get("in_tool_call")) == Some(1), expected);
        }
    }

    #[test]
    fn with_resumed_tokens_transitions_thinking_phase_and_sets_think_moe_end() {
        let fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64,
            "think_moe_top_k" => 16i64,
            "think_moe_alpha_norm" => 1i64
        };
        let (payload, _) = Payload::prepare(fields, &[1, 34]);

        // Still inside thinking: phase and think_moe_end remain unchanged.
        let still_thinking = payload.with_resumed_tokens(&[9, 10], 18, 2, None, &EngineConfig::default());
        assert_eq!(super::super::lines::int_of(still_thinking.fields.get("in_thinking")), Some(1));
        assert!(!still_thinking.fields.contains_key("think_moe_end"));

        // Crossed think_end_id at generated[1] (global index 2 + 1 = 3): switch to output and set think_moe_end.
        let crossed = payload.with_resumed_tokens(&[9, 35, 100, 101], 16, 2, None, &EngineConfig::default());
        assert_eq!(super::super::lines::int_of(crossed.fields.get("in_thinking")), Some(0));
        assert_eq!(super::super::lines::int_of(crossed.fields.get("think_moe_end")), Some(3));
        assert_eq!(crossed.prompt.as_ref().unwrap().ids(), &[1, 34, 9, 35, 100, 101]);

        // thinking_dry stays active while resuming inside thinking and is stripped once thinking closes.
        let dry_fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64,
            "thinking_dry" => crate::thinking_loop::thinking_dry_spec()
        };
        let (dry_payload, _) = Payload::prepare(dry_fields, &[1, 34]);
        let dry_still = dry_payload.with_resumed_tokens(&[9, 10], 18, 2, None, &EngineConfig::default());
        assert!(dry_still.fields.contains_key("thinking_dry"));
        let dry_closed = dry_payload.with_resumed_tokens(&[9, 35, 100], 17, 2, None, &EngineConfig::default());
        assert_eq!(super::super::lines::int_of(dry_closed.fields.get("in_thinking")), Some(0));
        assert!(!dry_closed.fields.contains_key("thinking_dry"));

        // Without think_moe_top_k, crossing think_end_id clears in_thinking without adding think_moe_end.
        let plain_fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64
        };
        let (plain_payload, _) = Payload::prepare(plain_fields, &[1, 34]);
        let plain_crossed = plain_payload.with_resumed_tokens(&[35, 100], 18, 2, None, &EngineConfig::default());
        assert_eq!(super::super::lines::int_of(plain_crossed.fields.get("in_thinking")), Some(0));
        assert!(!plain_crossed.fields.contains_key("think_moe_end"));

        // Already in output phase with an existing think_moe_end: keep both intact on re-pause.
        let cont_fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 0i64,
            "think_end_id" => 35i64,
            "think_moe_top_k" => 16i64,
            "think_moe_end" => 3i64
        };
        let (cont_payload, _) = Payload::prepare(cont_fields, &[1, 34, 9, 35, 100]);
        let cont_resumed = cont_payload.with_resumed_tokens(&[101, 35, 102], 17, 5, None, &EngineConfig::default());
        assert_eq!(super::super::lines::int_of(cont_resumed.fields.get("in_thinking")), Some(0));
        assert_eq!(super::super::lines::int_of(cont_resumed.fields.get("think_moe_end")), Some(3));
    }

    #[test]
    fn with_resumed_tokens_and_pause_id_track_router_bias_without_think_moe_top_k() {
        let mut bias_cfg = EngineConfig { context: 128, stop_ids: vec![2], markers: [35, 9, 2], ..Default::default() };
        let ready = crucible_chat::pyjson::loads(
            r#"{"event":"ready","context":128,"think_moe_start":1,"pause_id":1,"router_bias":1,"model":{"arch":"nemochonk","vocab":262144,"eos":2,"layers":72,"hidden":3072}}"#,
        )
        .unwrap();
        super::super::backend::validate_ready_base(&mut bias_cfg, &ready).unwrap();

        let fields = crate::dict! {
            "max_tokens" => 20i64,
            "in_thinking" => 1i64,
            "think_end_id" => 35i64,
            "output_sampling" => crate::dict! {"temperature" => 0.6}
        };
        let (payload, _) = Payload::prepare(fields, &[1, 3, 4]);

        // Pause while still inside thinking: sets think_moe_start and pause_id.
        let thinking = payload
            .with_resumed_tokens(&[34, 100], 18, 3, Some(34), &bias_cfg)
            .with_pause_id(77, &bias_cfg);
        assert_eq!(int_of(thinking.fields.get("in_thinking")), Some(1));
        assert_eq!(int_of(thinking.fields.get("think_moe_start")), Some(3));
        assert!(!thinking.fields.contains_key("think_moe_end"));
        assert_eq!(int_of(thinking.fields.get("pause_id")), Some(77));

        // Pause after crossing think_end_id: clears in_thinking, sets think_moe_start, think_moe_end, and pause_id.
        let crossed = payload
            .with_resumed_tokens(&[34, 100, 35, 200], 16, 3, Some(34), &bias_cfg)
            .with_pause_id(88, &bias_cfg);
        assert_eq!(int_of(crossed.fields.get("in_thinking")), Some(0));
        assert_eq!(int_of(crossed.fields.get("think_moe_start")), Some(3));
        assert_eq!(int_of(crossed.fields.get("think_moe_end")), Some(5));
        assert_eq!(int_of(crossed.fields.get("pause_id")), Some(88));

        // Second pause after already crossing think_end_id: preserves start/end and updates pause_id.
        let again = crossed
            .with_resumed_tokens(&[201, 202], 14, 7, None, &bias_cfg)
            .with_pause_id(99, &bias_cfg);
        assert_eq!(int_of(again.fields.get("in_thinking")), Some(0));
        assert_eq!(int_of(again.fields.get("think_moe_start")), Some(3));
        assert_eq!(int_of(again.fields.get("think_moe_end")), Some(5));
        assert_eq!(int_of(again.fields.get("pause_id")), Some(99));

        // Non-thinking request under router_bias does not emit think_moe_start/end/pause_id.
        let (non_think, _) = Payload::prepare(
            crate::dict! {"max_tokens" => 20i64, "in_thinking" => 0i64, "think_end_id" => 35i64},
            &[1, 3, 4],
        );
        let non_think_resumed = non_think
            .with_resumed_tokens(&[100, 101], 18, 3, None, &bias_cfg)
            .with_pause_id(55, &bias_cfg);
        assert!(!non_think_resumed.fields.contains_key("think_moe_start"));
        assert!(!non_think_resumed.fields.contains_key("think_moe_end"));
        assert!(!non_think_resumed.fields.contains_key("pause_id"));
    }

    #[test]
    fn with_resumed_tokens_clears_pd_refresh_override_only() {
        let pd_fields = crate::dict! {
            "pd_ticket" => "a".repeat(64),
            "cache_control" => "refresh",
            "max_tokens" => 16i64
        };
        let (pd_payload, _) = Payload::prepare(pd_fields, &[1, 2, 3]);
        let pd_resumed = pd_payload.with_resumed_tokens(&[4, 5], 14, 3, None, &EngineConfig::default());
        assert!(!pd_resumed.fields.contains_key("pd_ticket"));
        assert_eq!(pd_resumed.fields.get("cache_control").and_then(Value::as_str), Some("auto"));

        let manual_fields = crate::dict! {
            "cache_control" => "refresh",
            "max_tokens" => 16i64
        };
        let (manual_payload, _) = Payload::prepare(manual_fields, &[1, 2, 3]);
        let manual_resumed = manual_payload.with_resumed_tokens(&[4, 5], 14, 3, None, &EngineConfig::default());
        assert_eq!(manual_resumed.fields.get("cache_control").and_then(Value::as_str), Some("refresh"));
    }

    #[test]
    fn prepare_serializes_extreme_and_large_id_slices() {
        let ids = [0i64, 1, -1, 9, 10, 262_143, i64::MIN, i64::MAX];
        let fields = crate::dict! {"max_tokens" => 4i64};
        let mut full = crate::dict! {"ids" => crate::pyval::ints(&ids)};
        full.extend(fields.clone());
        let expected = dumps_line(&Value::Dict(full), false).unwrap();
        let (payload, size) = Payload::prepare(fields, &ids);
        let prompt = payload.prompt.as_ref().unwrap();
        assert_eq!(size, expected.len());
        assert_eq!(prompt.line(), expected);
    }

    /// Phases::Next in engine/runtime/sampling.h for the NemoChonk marker IDs: (in_thinking, in_tool_call).
    fn live_phase((thinking, tool): (bool, bool), token: i64) -> (bool, bool) {
        match token {
            35 if thinking => (false, false),
            9 if !thinking => (false, true),
            2 if !thinking => (false, false),
            _ => (thinking, tool),
        }
    }

    proptest! {
        #[test]
        fn compact_line_and_length_match_pyjson(ids in prop::collection::vec(any::<i64>(),0..512), spec in ".{0,128}") {
            let fields = crate::dict! {"seed" => u64::MAX,"spec" => spec,"temperature" => 0.125};
            let mut full = crate::dict! {"ids"=>crate::pyval::ints(&ids)};
            full.extend(fields.clone());
            let expected = dumps_line(&Value::Dict(full),false).unwrap();
            let (payload,size) = Payload::prepare(fields,&ids);
            let prompt = payload.prompt.as_ref().unwrap();
            prop_assert_eq!(size, expected.len());
            prop_assert_eq!(prompt.line(), expected.as_str());
            prop_assert!(prompt.expanded.get().is_none());
            prop_assert_eq!(dumps_line(&Value::Dict(payload.clone()),false).unwrap(),expected);
        }

        /// A paused reply must equal an uninterrupted one. The live engine also enters the tool phase at a tool marker in
        /// a later NemoChonk thought, so a resume must not correct that phase.
        #[test]
        fn a_resume_has_the_phase_of_the_live_engine(
            tail in prop::collection::vec(prop::sample::select(vec![34i64, 35, 9, 2, 100]), 0..24),
        ) {
            let fields = crate::dict! {
                "in_thinking" => 1i64, "think_end_id" => 35i64, "tool_start_id" => 9i64, "tool_end_id" => 2i64,
                "output_sampling" => crate::dict! {"temperature" => 0.6},
                "tool_sampling" => crate::dict! {"temperature" => 0.0}
            };
            let (payload, _) = Payload::prepare(fields, &[1, 3, 4]);
            let config = EngineConfig::default();
            let generated = [&[34][..], &tail[..]].concat();
            let mut live = (true, false);
            for (i, &token) in generated.iter().enumerate() {
                live = live_phase(live, token);
                let resumed = payload.with_resumed_tokens(&generated[..=i], 20, 3, Some(34), &config);
                let flag = |key: &str| int_of(resumed.fields.get(key)) == Some(1);
                prop_assert_eq!((flag("in_thinking"), flag("in_tool_call")), live, "{:?}", &generated[..=i]);
            }
        }
    }
}
