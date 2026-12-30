//! Size-aware and heat-aware slot eviction LRU plus PLE page-cache RAM margin guard.
//!
//! Plain LRU evicts the oldest idle slot regardless of context length or tool-call activity, so
//! short 1K..2K helper bursts can evict a hot 200K+ coding session and force a full re-prefill.
//! This module scores each idle slot by effective idle time:
//!
//! ```text
//! eff_idle = idle - bonus_scale * (size_bonus + heat_bonus)
//! ```
//!
//! Unprotected slots (cold, small, or expired bonus) evict first by highest `eff_idle`. Protected
//! hot-large slots (`eff_idle < 0` with both size and heat protection active) evict last by LRU
//! (`last_active_at`), so two active coding sessions do not thrash on a small slot pool. Heat
//! accumulates across `tool_calls` turns, stays intact on `length` continuations, and resets to
//! zero on `stop` or `cancelled`.
//!
//! The PLE margin guard reserves a configurable RAM margin (`prompt_cache_ram_margin_gib`,
//! default 14 GiB) when SSD-streamed PLE tables (`CRUCIBLE_PLE_HOST=1`) are active so RAM prompt
//! caching never starves the Linux page cache.

use std::cmp::Ordering;

/// Default RAM headroom kept for Linux page cache when SSD-streamed PLE tables are active.
pub const DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB: i64 = 14;
/// Upper bound accepted for `--prompt-cache-ram-margin-gib`.
pub const MAX_PROMPT_CACHE_RAM_MARGIN_GIB: i64 = 128;
const MIB_PER_GIB: i64 = 1024;

/// Configuration for size-aware + heat-aware slot eviction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlotEvictionConfig {
    /// Seconds of effective-idle protection per unit of `(size_bonus + heat_bonus)`.
    pub bonus_scale_s: f64,
    /// Cached-token divisor for one unit of `size_bonus` (32,768 tokens => 1.0 unit; 200K => ~6.1 units).
    pub size_unit_tokens: u64,
    /// Upper bound on `size_bonus` so idle slots still expire eventually.
    pub max_size_bonus: f64,
    /// Bonus units added per consecutive `tool_calls` turn.
    pub heat_step_bonus: f64,
    /// Maximum accumulated heat counter per slot.
    pub max_heat: u32,
}

impl Default for SlotEvictionConfig {
    fn default() -> Self {
        Self {
            bonus_scale_s: 60.0,
            size_unit_tokens: 32_768,
            max_size_bonus: 8.0,
            heat_step_bonus: 1.5,
            max_heat: 8,
        }
    }
}

impl SlotEvictionConfig {
    /// Degenerate plain-LRU policy (`bonus_scale_s == 0.0`), useful as a comparison baseline.
    pub fn plain_lru() -> Self {
        Self { bonus_scale_s: 0.0, ..Self::default() }
    }

    pub fn size_bonus(&self, cached_tokens: u64) -> f64 {
        if self.size_unit_tokens == 0 || cached_tokens == 0 {
            return 0.0;
        }
        (cached_tokens as f64 / self.size_unit_tokens as f64).min(self.max_size_bonus.max(0.0))
    }

    pub fn heat_bonus(&self, heat: u32) -> f64 {
        (heat.min(self.max_heat) as f64) * self.heat_step_bonus.max(0.0)
    }

    /// Computes `eff_idle = idle - bonus_scale * (size_bonus + heat_bonus)`.
    pub fn effective_idle_seconds(&self, entry: &SlotLruEntry, now: f64) -> f64 {
        let idle = (now - entry.last_active_at).max(0.0);
        let size_bonus = self.size_bonus(entry.cached_tokens);
        let heat_bonus = self.heat_bonus(entry.heat);
        idle - self.bonus_scale_s * (size_bonus + heat_bonus)
    }
}

/// Terminal outcome of a turn on a slot, controlling heat preservation or reset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotFinishReason {
    /// Assistant returned tool calls: session is mid-loop, preserve and increment heat.
    ToolCalls,
    /// Output hit max_tokens: continuation likely, preserve current heat.
    Length,
    /// Normal completion: reset heat to 0.
    Stop,
    /// Request cancelled or aborted: reset heat to 0.
    Cancelled,
}

impl SlotFinishReason {
    pub fn from_finish_reason(reason: Option<&str>, has_tool_calls: bool) -> Self {
        if has_tool_calls || reason == Some("tool_calls") {
            Self::ToolCalls
        } else if reason == Some("length") {
            Self::Length
        } else if reason == Some("cancelled") {
            Self::Cancelled
        } else {
            Self::Stop
        }
    }
}

/// Metadata tracked for one resident slot.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotLruEntry {
    pub slot_id: usize,
    pub slot_context: i64,
    pub busy: bool,
    pub active_request_id: Option<u64>,
    pub last_request_id: Option<u64>,
    pub session_key: Option<u64>,
    /// Leading prompt token prefix (up to 256 tokens) used to disambiguate sessions sharing a system prompt.
    pub prefix_tokens: Vec<i64>,
    pub cached_tokens: u64,
    pub heat: u32,
    prev_heat: u32,
    pub last_active_at: f64,
    pub last_outcome: Option<SlotFinishReason>,
}

/// Counters recorded by `SlotEvictionTracker` for observability and verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotEvictionStats {
    pub opens: u64,
    pub session_hits: u64,
    pub cold_fills: u64,
    pub evictions: u64,
    /// Evictions of an idle slot that held >= 100K tokens and non-zero heat.
    pub hot_large_evictions: u64,
}

/// Size-aware and heat-aware slot eviction tracker for batched serving.
#[derive(Clone, Debug)]
pub struct SlotEvictionTracker {
    config: SlotEvictionConfig,
    slots: Vec<SlotLruEntry>,
    stats: SlotEvictionStats,
}

impl Default for SlotEvictionTracker {
    fn default() -> Self {
        Self::new(SlotEvictionConfig::default())
    }
}

impl SlotEvictionTracker {
    pub fn new(config: SlotEvictionConfig) -> Self {
        Self { config, slots: Vec::new(), stats: SlotEvictionStats::default() }
    }

    pub fn config(&self) -> &SlotEvictionConfig {
        &self.config
    }

    pub fn slots(&self) -> &[SlotLruEntry] {
        &self.slots
    }

    pub fn stats(&self) -> SlotEvictionStats {
        self.stats
    }

    /// Initializes the physical slot table from `slot_contexts`.
    pub fn configure_slots(&mut self, slot_contexts: &[i64], now: f64) {
        self.slots.clear();
        self.slots.reserve(slot_contexts.len());
        for (slot_id, &slot_context) in slot_contexts.iter().enumerate() {
            self.slots.push(SlotLruEntry {
                slot_id,
                slot_context,
                busy: false,
                active_request_id: None,
                last_request_id: None,
                session_key: None,
                prefix_tokens: Vec::new(),
                cached_tokens: 0,
                heat: 0,
                prev_heat: 0,
                last_active_at: now,
                last_outcome: None,
            });
        }
    }

    pub fn busy_count(&self) -> usize {
        self.slots.iter().filter(|s| s.busy).count()
    }

    pub fn idle_count(&self) -> usize {
        self.slots.iter().filter(|s| !s.busy).count()
    }

    pub fn effective_idle_seconds(&self, slot_id: usize, now: f64) -> Option<f64> {
        self.slots.get(slot_id).map(|e| self.config.effective_idle_seconds(e, now))
    }

    /// True when `entry` holds a hot large session (>= 100K tokens and non-zero heat).
    pub fn is_hot_large_entry(entry: &SlotLruEntry) -> bool {
        entry.cached_tokens >= 100_000 && entry.heat > 0
    }

    fn matches_session(entry: &SlotLruEntry, key: u64, prompt_tokens: u64, prefix_tokens: &[i64]) -> bool {
        if entry.session_key != Some(key) {
            return false;
        }
        // Prevent a short helper burst (for example 2K tokens) sharing a system prompt from matching
        // a much larger resident coding session (for example 200K tokens) and resetting its heat.
        if entry.cached_tokens > 0 && prompt_tokens > 0 && prompt_tokens.saturating_mul(2) < entry.cached_tokens {
            return false;
        }
        if !entry.prefix_tokens.is_empty() && !prefix_tokens.is_empty() {
            let n = entry.prefix_tokens.len().min(prefix_tokens.len());
            if entry.prefix_tokens[..n] != prefix_tokens[..n] {
                return false;
            }
        }
        true
    }

    /// Selects the best idle slot fitting `needed_tokens`.
    ///
    /// 1. Reuses an idle slot that already holds `session_key` and fits `needed_tokens`.
    /// 2. Otherwise uses any empty (cold) idle slot with the smallest fitting `slot_context`.
    /// 3. Otherwise evicts unprotected idle slots first by highest `eff_idle`, and protected
    ///    hot-large slots last by LRU (`last_active_at`).
    pub fn select_slot(&self, needed_tokens: i64, session_key: Option<u64>, now: f64) -> Option<usize> {
        self.select_slot_with_prefix(needed_tokens, needed_tokens.max(0) as u64, session_key, &[], now)
    }

    /// Selects the best idle slot fitting `needed_tokens`, disambiguating shared system prompts via
    /// `prompt_tokens` and `prefix_tokens`.
    pub fn select_slot_with_prefix(
        &self,
        needed_tokens: i64,
        prompt_tokens: u64,
        session_key: Option<u64>,
        prefix_tokens: &[i64],
        now: f64,
    ) -> Option<usize> {
        if let Some(key) = session_key {
            if let Some(hit) = self
                .slots
                .iter()
                .filter(|s| !s.busy && s.slot_context >= needed_tokens && Self::matches_session(s, key, prompt_tokens, prefix_tokens))
                .max_by_key(|s| (s.cached_tokens, std::cmp::Reverse(s.slot_id)))
            {
                return Some(hit.slot_id);
            }
        }
        if let Some(empty) = self
            .slots
            .iter()
            .filter(|s| !s.busy && s.slot_context >= needed_tokens && s.session_key.is_none())
            .min_by_key(|s| (s.slot_context, s.slot_id))
        {
            return Some(empty.slot_id);
        }
        self.slots
            .iter()
            .filter(|s| !s.busy && s.slot_context >= needed_tokens)
            .max_by(|a, b| self.compare_eviction_priority(a, b, now))
            .map(|s| s.slot_id)
    }

    /// Selects the best idle slot whose exact capacity equals `slot_context`.
    pub fn select_slot_in_class(&self, slot_context: i64, session_key: Option<u64>, now: f64) -> Option<usize> {
        self.select_slot_in_class_with_prefix(slot_context, 0, session_key, &[], now)
    }

    /// Selects the best idle slot in `slot_context`, using `prompt_tokens` and `prefix_tokens` to prevent
    /// shared-prefix session collisions.
    pub fn select_slot_in_class_with_prefix(
        &self,
        slot_context: i64,
        prompt_tokens: u64,
        session_key: Option<u64>,
        prefix_tokens: &[i64],
        now: f64,
    ) -> Option<usize> {
        if let Some(key) = session_key {
            if let Some(hit) = self
                .slots
                .iter()
                .filter(|s| !s.busy && s.slot_context == slot_context && Self::matches_session(s, key, prompt_tokens, prefix_tokens))
                .max_by_key(|s| (s.cached_tokens, std::cmp::Reverse(s.slot_id)))
            {
                return Some(hit.slot_id);
            }
        }
        if let Some(empty) = self
            .slots
            .iter()
            .filter(|s| !s.busy && s.slot_context == slot_context && s.session_key.is_none())
            .min_by_key(|s| s.slot_id)
        {
            return Some(empty.slot_id);
        }
        self.slots
            .iter()
            .filter(|s| !s.busy && s.slot_context == slot_context)
            .max_by(|a, b| self.compare_eviction_priority(a, b, now))
            .map(|s| s.slot_id)
    }

    /// True if admitting `(session_key, prompt_tokens, prefix_tokens)` into `slot_context` would evict
    /// a hot large (>= 100K, heat > 0) idle resident slot belonging to another session.
    pub fn would_evict_hot_large(
        &self,
        slot_context: i64,
        prompt_tokens: u64,
        session_key: u64,
        prefix_tokens: &[i64],
        now: f64,
    ) -> bool {
        let Some(slot_id) =
            self.select_slot_in_class_with_prefix(slot_context, prompt_tokens, Some(session_key), prefix_tokens, now)
        else {
            return false;
        };
        let entry = &self.slots[slot_id];
        Self::is_hot_large_entry(entry) && !Self::matches_session(entry, session_key, prompt_tokens, prefix_tokens)
    }

    // Only a scheduling hint. The engine checks the complete token and image keys before restoring state.
    pub(super) fn has_idle_ancestor(&self, slot: i64, key: u64, tokens: u64, prefix: &[i64]) -> bool {
        self.slots.iter().any(|s| {
            s.slot_context == slot
                && !s.busy
                && (1..=tokens).contains(&s.cached_tokens)
                && Self::matches_session(s, key, tokens, prefix)
        })
    }

    /// True if `(session_key, prompt_tokens, prefix_tokens)` directly matches an idle hot large slot in `slot_context`.
    pub fn matches_hot_large_slot(
        &self,
        slot_context: i64,
        prompt_tokens: u64,
        session_key: u64,
        prefix_tokens: &[i64],
    ) -> bool {
        self.slots.iter().any(|s| {
            !s.busy
                && s.slot_context == slot_context
                && Self::is_hot_large_entry(s)
                && Self::matches_session(s, session_key, prompt_tokens, prefix_tokens)
        })
    }

    fn is_protected_hot_large(&self, entry: &SlotLruEntry, eff_idle: f64) -> bool {
        self.config.bonus_scale_s > 0.0 && Self::is_hot_large_entry(entry) && eff_idle < 0.0
    }

    fn compare_eviction_priority(&self, a: &SlotLruEntry, b: &SlotLruEntry, now: f64) -> Ordering {
        let ea = self.config.effective_idle_seconds(a, now);
        let eb = self.config.effective_idle_seconds(b, now);
        let pa = self.is_protected_hot_large(a, ea);
        let pb = self.is_protected_hot_large(b, eb);
        // Protect active hot large slots ahead of cold, small, or expired slots.
        // When all candidates are protected hot large slots, evict by LRU so a slightly larger
        // or previously hotter idle session does not repeatedly thrash the most recently active one.
        pb.cmp(&pa).then_with(|| {
            if pa {
                b.last_active_at
                    .total_cmp(&a.last_active_at)
                    .then_with(|| ea.total_cmp(&eb))
                    .then_with(|| b.slot_context.cmp(&a.slot_context))
                    .then_with(|| b.slot_id.cmp(&a.slot_id))
            } else {
                ea.total_cmp(&eb)
                    .then_with(|| b.slot_context.cmp(&a.slot_context))
                    .then_with(|| b.last_active_at.total_cmp(&a.last_active_at))
                    .then_with(|| b.slot_id.cmp(&a.slot_id))
            }
        })
    }

    /// Acquires `slot_id` for `request_id`. Returns `true` if a different session was evicted.
    pub fn acquire_slot(
        &mut self,
        slot_id: usize,
        request_id: u64,
        session_key: u64,
        prompt_tokens: u64,
        now: f64,
    ) -> Result<bool, &'static str> {
        self.acquire_slot_with_prefix(slot_id, request_id, session_key, prompt_tokens, &[], now)
    }

    /// Acquires `slot_id` for `request_id` with leading `prefix_tokens`. Returns `true` if another session was evicted.
    pub fn acquire_slot_with_prefix(
        &mut self,
        slot_id: usize,
        request_id: u64,
        session_key: u64,
        prompt_tokens: u64,
        prefix_tokens: &[i64],
        now: f64,
    ) -> Result<bool, &'static str> {
        let Some(entry) = self.slots.get_mut(slot_id) else {
            return Err("slot_id out of range");
        };
        if entry.busy {
            return Err("slot is already busy");
        }
        self.stats.opens += 1;
        let same = entry.session_key.is_some() && Self::matches_session(entry, session_key, prompt_tokens, prefix_tokens);
        let evicted = match entry.session_key {
            Some(_) if same => {
                self.stats.session_hits += 1;
                entry.cached_tokens = entry.cached_tokens.max(prompt_tokens);
                if prefix_tokens.len() > entry.prefix_tokens.len() {
                    entry.prefix_tokens = prefix_tokens.to_vec();
                }
                false
            }
            Some(_) => {
                self.stats.evictions += 1;
                if Self::is_hot_large_entry(entry) {
                    self.stats.hot_large_evictions += 1;
                }
                entry.session_key = Some(session_key);
                entry.prefix_tokens = prefix_tokens.to_vec();
                entry.cached_tokens = prompt_tokens;
                entry.heat = 0;
                entry.prev_heat = 0;
                entry.last_outcome = None;
                true
            }
            None => {
                self.stats.cold_fills += 1;
                entry.session_key = Some(session_key);
                entry.prefix_tokens = prefix_tokens.to_vec();
                entry.cached_tokens = prompt_tokens;
                entry.heat = 0;
                entry.prev_heat = 0;
                entry.last_outcome = None;
                false
            }
        };
        entry.busy = true;
        entry.active_request_id = Some(request_id);
        entry.last_request_id = Some(request_id);
        entry.last_active_at = now;
        Ok(evicted)
    }

    /// Convenience helper for `Batch::open`: selects and acquires a slot in `slot_context` if slots are configured.
    pub fn acquire_in_class(
        &mut self,
        slot_context: i64,
        request_id: u64,
        session_key: u64,
        prompt_tokens: u64,
        now: f64,
    ) -> Option<usize> {
        self.acquire_in_class_with_prefix(slot_context, request_id, session_key, prompt_tokens, &[], now)
    }

    /// Selects and acquires a slot in `slot_context` using leading `prefix_tokens` to prevent shared-prefix collisions.
    pub fn acquire_in_class_with_prefix(
        &mut self,
        slot_context: i64,
        request_id: u64,
        session_key: u64,
        prompt_tokens: u64,
        prefix_tokens: &[i64],
        now: f64,
    ) -> Option<usize> {
        let slot_id =
            self.select_slot_in_class_with_prefix(slot_context, prompt_tokens, Some(session_key), prefix_tokens, now)?;
        self.acquire_slot_with_prefix(slot_id, request_id, session_key, prompt_tokens, prefix_tokens, now).ok()?;
        Some(slot_id)
    }

    /// Updates cached token watermark on an active request during prefill or decode.
    pub fn record_progress(&mut self, request_id: u64, total_tokens: u64, now: f64) {
        if let Some(entry) = self.slots.iter_mut().find(|s| s.active_request_id == Some(request_id)) {
            entry.cached_tokens = entry.cached_tokens.max(total_tokens);
            entry.last_active_at = now;
        }
    }

    /// Marks `request_id`'s slot idle and updates heat according to `outcome`.
    pub fn finish_request(
        &mut self,
        request_id: u64,
        outcome: SlotFinishReason,
        total_tokens: Option<u64>,
        now: f64,
    ) -> Option<usize> {
        let max_heat = self.config.max_heat;
        let entry = self.slots.iter_mut().find(|s| s.active_request_id == Some(request_id))?;
        if let Some(tokens) = total_tokens {
            entry.cached_tokens = entry.cached_tokens.max(tokens);
        }
        entry.busy = false;
        entry.active_request_id = None;
        entry.last_active_at = now;
        entry.last_outcome = Some(outcome);
        match outcome {
            SlotFinishReason::ToolCalls => {
                entry.heat = entry.heat.saturating_add(1).min(max_heat);
                entry.prev_heat = entry.heat;
            }
            SlotFinishReason::Length => {
                entry.prev_heat = entry.heat;
            }
            SlotFinishReason::Stop => {
                // Save prior heat briefly so higher-layer response parsing can upgrade EOS stop to tool_calls.
                entry.prev_heat = entry.heat;
                entry.heat = 0;
            }
            SlotFinishReason::Cancelled => {
                entry.prev_heat = 0;
                entry.heat = 0;
            }
        }
        Some(entry.slot_id)
    }

    /// Releases a busy slot if still active (for fallback paths where `finish_request` was not yet called).
    pub fn release_if_busy(&mut self, request_id: u64, outcome: SlotFinishReason, now: f64) {
        let _ = self.finish_request(request_id, outcome, None, now);
    }

    /// Applies a higher-layer finish outcome (for example `tool_calls` detected by the response parser)
    /// to the exact idle resident slot that ran `request_id` (or falls back to `session_key` when matching
    /// legacy callers). Matching by `last_request_id` prevents cross-slot collisions when another slot is
    /// re-acquired before the HTTP finish notification drains.
    pub fn apply_session_outcome(&mut self, id_or_key: u64, outcome: SlotFinishReason, now: f64) -> Option<usize> {
        let max_heat = self.config.max_heat;
        let by_req = self
            .slots
            .iter()
            .position(|s| !s.busy && s.last_request_id == Some(id_or_key));
        let idx = match by_req {
            Some(i) => i,
            None => self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.busy && s.session_key == Some(id_or_key))
                .max_by(|(_, a), (_, b)| a.last_active_at.total_cmp(&b.last_active_at))
                .map(|(i, _)| i)?,
        };
        let entry = &mut self.slots[idx];
        // Close discards the tail. A queued HTTP outcome cannot restore it after cancellation.
        if entry.last_outcome == Some(SlotFinishReason::Cancelled) {
            return None;
        }
        entry.last_active_at = now;
        match outcome {
            SlotFinishReason::ToolCalls => {
                let base = if entry.last_outcome == Some(SlotFinishReason::Stop) {
                    entry.prev_heat
                } else {
                    entry.heat
                };
                entry.heat = base.saturating_add(1).min(max_heat);
                entry.prev_heat = entry.heat;
            }
            SlotFinishReason::Length => {
                if entry.last_outcome == Some(SlotFinishReason::Stop) {
                    entry.heat = entry.prev_heat;
                }
            }
            SlotFinishReason::Stop | SlotFinishReason::Cancelled => {
                entry.heat = 0;
                entry.prev_heat = 0;
            }
        }
        entry.last_outcome = Some(outcome);
        Some(entry.slot_id)
    }
}

/// Inputs to the PLE page-cache RAM margin guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptCacheRamMarginRequest {
    /// Free RAM (in MiB) remaining for conversation prompt cache plus OS/PLE page-cache reserve
    /// after model weights and active KV slots, or `None` when unknown.
    pub available_for_cache_and_reserve_mib: Option<u64>,
    pub requested_cache_mib: i64,
    pub host_reserve_mib: i64,
    pub explicit_host_reserve: bool,
    pub ple_host_streaming: bool,
    pub prompt_cache_ram_margin_gib: i64,
    pub explicit_margin: bool,
}

/// Result of applying the PLE page-cache RAM margin guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptCacheMarginDecision {
    pub effective_cache_mib: i64,
    pub effective_host_reserve_mib: i64,
    pub ple_margin_mib: i64,
    pub clamped_cache: bool,
    pub raised_reserve: bool,
}

/// Enforces `prompt_cache_ram_margin_gib` so RAM prompt caching never starves Linux page cache for
/// SSD-streamed PLE tables (`CRUCIBLE_PLE_HOST=1`), while respecting `--host-reserve-mib` and
/// `--conversation-cache-mib`.
pub fn guard_prompt_cache_ram_margin(req: PromptCacheRamMarginRequest) -> PromptCacheMarginDecision {
    let margin_gib = req.prompt_cache_ram_margin_gib.clamp(0, MAX_PROMPT_CACHE_RAM_MARGIN_GIB);
    let requested_cache = req.requested_cache_mib.max(0);
    let base_reserve = req.host_reserve_mib.max(0);
    if !req.ple_host_streaming || margin_gib == 0 {
        return PromptCacheMarginDecision {
            effective_cache_mib: requested_cache,
            effective_host_reserve_mib: base_reserve,
            ple_margin_mib: 0,
            clamped_cache: false,
            raised_reserve: false,
        };
    }

    let ple_margin_mib = margin_gib.saturating_mul(MIB_PER_GIB);
    let effective_host_reserve_mib =
        if !req.explicit_host_reserve || req.explicit_margin { base_reserve.max(ple_margin_mib) } else { base_reserve };
    let raised_reserve = effective_host_reserve_mib > base_reserve;

    let effective_cache_mib = match req.available_for_cache_and_reserve_mib {
        Some(avail_mib) => {
            let safe_cap = avail_mib.saturating_sub(effective_host_reserve_mib as u64).min(i64::MAX as u64) as i64;
            requested_cache.min(safe_cap).max(0)
        }
        None => requested_cache,
    };
    let clamped_cache = effective_cache_mib < requested_cache;

    PromptCacheMarginDecision {
        effective_cache_mib,
        effective_host_reserve_mib,
        ple_margin_mib,
        clamped_cache,
        raised_reserve,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn effective_idle_formula_protects_hot_200k_slot_over_2k_helper() {
        let cfg = SlotEvictionConfig::default();
        let now = 100.0;
        let main_coding = SlotLruEntry {
            slot_id: 0,
            slot_context: 262_144,
            busy: false,
            active_request_id: None,
            last_request_id: None,
            session_key: Some(1),
            prefix_tokens: vec![],
            cached_tokens: 200_000,
            heat: 3,
            prev_heat: 3,
            last_active_at: 85.0, // idle 15s (older than helper!)
            last_outcome: Some(SlotFinishReason::ToolCalls),
        };
        let helper = SlotLruEntry {
            slot_id: 1,
            slot_context: 262_144,
            busy: false,
            active_request_id: None,
            last_request_id: None,
            session_key: Some(2),
            prefix_tokens: vec![],
            cached_tokens: 2_000,
            heat: 0,
            prev_heat: 0,
            last_active_at: 98.0, // idle 2s (more recent than main_coding!)
            last_outcome: Some(SlotFinishReason::Stop),
        };
        let eff_main = cfg.effective_idle_seconds(&main_coding, now);
        let eff_helper = cfg.effective_idle_seconds(&helper, now);
        // Exact formula verification: eff_idle = idle - bonus_scale * (size_bonus + heat_bonus)
        let want_main = 15.0 - cfg.bonus_scale_s * (cfg.size_bonus(200_000) + cfg.heat_bonus(3));
        assert!((eff_main - want_main).abs() < 1e-9);
        assert!(
            eff_helper > eff_main,
            "2K helper must be evicted before hot 200K coding slot: eff_helper={eff_helper} eff_main={eff_main}"
        );
    }

    #[test]
    fn tool_calls_preserves_and_increments_heat_while_stop_and_cancel_reset() {
        let mut tracker = SlotEvictionTracker::default();
        tracker.configure_slots(&[262_144, 262_144], 0.0);

        // Turn 1: 200K coding session finishes with tool_calls => heat = 1
        let s0 = tracker.select_slot(200_000, Some(10), 1.0).unwrap();
        tracker.acquire_slot(s0, 1, 10, 200_000, 1.0).unwrap();
        tracker.finish_request(1, SlotFinishReason::ToolCalls, Some(200_500), 2.0);
        assert_eq!(tracker.slots()[s0].heat, 1);

        // Turn 2: same session resumes => cache hit, heat preserved, tool_calls => heat = 2
        let s0_again = tracker.select_slot(201_000, Some(10), 3.0).unwrap();
        assert_eq!(s0_again, s0);
        let evicted = tracker.acquire_slot(s0_again, 2, 10, 201_000, 3.0).unwrap();
        assert!(!evicted);
        assert_eq!(tracker.slots()[s0].heat, 1);
        tracker.finish_request(2, SlotFinishReason::ToolCalls, Some(202_000), 4.0);
        assert_eq!(tracker.slots()[s0].heat, 2);

        // Burst of 20 short 1K..2K helper calls: EVERY helper must land on slot 1, never evicting slot 0!
        for i in 0..20u64 {
            let t = 5.0 + i as f64 * 0.5;
            let helper_session = 1000 + i;
            let chosen = tracker.select_slot(2_000, Some(helper_session), t).unwrap();
            assert_eq!(chosen, 1, "helper burst #{i} must not evict hot 200K coding slot 0");
            tracker.acquire_slot(chosen, 100 + i, helper_session, 1_500, t).unwrap();
            tracker.finish_request(100 + i, SlotFinishReason::Stop, Some(1_800), t + 0.2);
            assert_eq!(tracker.slots()[chosen].heat, 0);
        }
        assert_eq!(tracker.slots()[s0].session_key, Some(10));
        assert_eq!(tracker.stats().hot_large_evictions, 0);

        // Turn 3: coding session finishes with length => heat stays 2
        tracker.acquire_slot(s0, 3, 10, 203_000, 20.0).unwrap();
        tracker.finish_request(3, SlotFinishReason::Length, Some(204_000), 21.0);
        assert_eq!(tracker.slots()[s0].heat, 2);

        // Turn 4: coding session finishes with stop => heat resets cleanly to 0
        tracker.acquire_slot(s0, 4, 10, 204_500, 22.0).unwrap();
        tracker.finish_request(4, SlotFinishReason::Stop, Some(205_000), 23.0);
        assert_eq!(tracker.slots()[s0].heat, 0);

        // Turn 5: another tool_calls followed by cancelled => heat resets cleanly to 0
        tracker.acquire_slot(s0, 5, 10, 205_500, 24.0).unwrap();
        tracker.finish_request(5, SlotFinishReason::ToolCalls, Some(206_000), 25.0);
        assert_eq!(tracker.slots()[s0].heat, 1);
        tracker.acquire_slot(s0, 6, 10, 206_500, 26.0).unwrap();
        tracker.finish_request(6, SlotFinishReason::Cancelled, None, 27.0);
        assert_eq!(tracker.slots()[s0].heat, 0);

        // Engine EOS stop upgraded to tool_calls by higher-layer response parser preserves streak across turns.
        tracker.acquire_slot(s0, 7, 10, 207_000, 28.0).unwrap();
        tracker.finish_request(7, SlotFinishReason::Stop, Some(207_200), 29.0);
        assert_eq!(tracker.slots()[s0].heat, 0);
        tracker.apply_session_outcome(10, SlotFinishReason::ToolCalls, 29.01);
        assert_eq!(tracker.slots()[s0].heat, 1);

        tracker.acquire_slot(s0, 8, 10, 207_500, 30.0).unwrap();
        tracker.finish_request(8, SlotFinishReason::Stop, Some(207_800), 31.0);
        tracker.apply_session_outcome(10, SlotFinishReason::ToolCalls, 31.01);
        assert_eq!(tracker.slots()[s0].heat, 2);

        tracker.acquire_slot(s0, 9, 10, 208_000, 32.0).unwrap();
        tracker.finish_request(9, SlotFinishReason::Stop, Some(208_200), 33.0);
        tracker.apply_session_outcome(10, SlotFinishReason::Stop, 33.01);
        assert_eq!(tracker.slots()[s0].heat, 0);
    }

    #[test]
    fn shared_system_prompt_helper_does_not_collide_with_hot_200k_slot() {
        let mut tracker = SlotEvictionTracker::default();
        tracker.configure_slots(&[262_144, 262_144], 0.0);
        // Coding session A and helper B share the exact same 100-token system prompt (same coarse session_key=42).
        let mut coding_prefix: Vec<i64> = (1..=100).collect();
        coding_prefix.extend(1000..1156);
        let mut helper_prefix: Vec<i64> = (1..=100).collect();
        helper_prefix.extend(9000..9156);

        let s0 = tracker.acquire_in_class_with_prefix(262_144, 1, 42, 200_000, &coding_prefix, 1.0).unwrap();
        assert_eq!(s0, 0);
        tracker.finish_request(1, SlotFinishReason::ToolCalls, Some(200_500), 2.0);
        assert_eq!(tracker.slots()[0].heat, 1);

        // Helper with same coarse session_key=42 must take empty slot 1 and leave slot 0's heat untouched!
        let s1 = tracker.acquire_in_class_with_prefix(262_144, 2, 42, 1_500, &helper_prefix, 3.0).unwrap();
        assert_eq!(s1, 1);
        tracker.finish_request(2, SlotFinishReason::Stop, Some(1_800), 4.0);
        assert_eq!(tracker.slots()[0].heat, 1);
        assert_eq!(tracker.slots()[0].cached_tokens, 200_500);
        assert_eq!(tracker.slots()[1].heat, 0);

        // Even if helper had identical 256-token prefix, 1_500 << 200_500/2 must still not hijack slot 0.
        let s2 = tracker.acquire_in_class_with_prefix(262_144, 3, 42, 1_500, &coding_prefix, 5.0).unwrap();
        assert_eq!(s2, 1);
        tracker.finish_request(3, SlotFinishReason::Stop, Some(1_900), 6.0);
        assert_eq!(tracker.slots()[0].heat, 1);
    }

    #[test]
    fn ple_page_cache_ram_margin_guard_clamps_cache_and_respects_flags() {
        // Paged QSA still needs space for PLE when no separate host snapshots are allocated.
        let paged = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
            available_for_cache_and_reserve_mib: Some(20 * 1024),
            requested_cache_mib: 0,
            host_reserve_mib: 11264,
            explicit_host_reserve: false,
            ple_host_streaming: true,
            prompt_cache_ram_margin_gib: DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
            explicit_margin: false,
        });
        assert_eq!(paged.effective_host_reserve_mib, 14 * 1024);
        assert_eq!(paged.effective_cache_mib, 0);

        // Default 14 GiB margin under PLE host streaming: 20 GiB available => reserve raised to 14336 MiB, cache clamped to 6144 MiB.
        let dec = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
            available_for_cache_and_reserve_mib: Some(20 * 1024),
            requested_cache_mib: 9700,
            host_reserve_mib: 11264,
            explicit_host_reserve: false,
            ple_host_streaming: true,
            prompt_cache_ram_margin_gib: DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
            explicit_margin: false,
        });
        assert_eq!(dec.ple_margin_mib, 14 * 1024);
        assert_eq!(dec.effective_host_reserve_mib, 14 * 1024);
        assert_eq!(dec.effective_cache_mib, 6 * 1024);
        assert!(dec.clamped_cache);
        assert!(dec.raised_reserve);

        // Ample RAM (40 GiB available): 9700 MiB fits cleanly alongside 14 GiB PLE margin.
        let ample = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
            available_for_cache_and_reserve_mib: Some(40 * 1024),
            requested_cache_mib: 9700,
            host_reserve_mib: 11264,
            explicit_host_reserve: false,
            ple_host_streaming: true,
            prompt_cache_ram_margin_gib: DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
            explicit_margin: false,
        });
        assert_eq!(ample.effective_cache_mib, 9700);
        assert_eq!(ample.effective_host_reserve_mib, 14 * 1024);
        assert!(!ample.clamped_cache);

        // Explicit --host-reserve-mib 16384 is preserved when larger than 14 GiB margin.
        let explicit_res = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
            available_for_cache_and_reserve_mib: Some(40 * 1024),
            requested_cache_mib: 9700,
            host_reserve_mib: 16384,
            explicit_host_reserve: true,
            ple_host_streaming: true,
            prompt_cache_ram_margin_gib: DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
            explicit_margin: false,
        });
        assert_eq!(explicit_res.effective_host_reserve_mib, 16384);
        assert!(!explicit_res.raised_reserve);

        // Non-PLE model or margin=0 disables clamping.
        let disabled = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
            available_for_cache_and_reserve_mib: Some(12 * 1024),
            requested_cache_mib: 9700,
            host_reserve_mib: 11264,
            explicit_host_reserve: false,
            ple_host_streaming: false,
            prompt_cache_ram_margin_gib: DEFAULT_PROMPT_CACHE_RAM_MARGIN_GIB,
            explicit_margin: false,
        });
        assert_eq!(disabled.effective_cache_mib, 9700);
        assert_eq!(disabled.effective_host_reserve_mib, 11264);
        assert!(!disabled.clamped_cache);
    }

    #[test]
    fn two_slot_hot_coding_lru_prevents_repeated_thrashing_regression() {
        // Exact saved proptest counterexample (seed ad6c0e51...): 2 slots with an older 214K hot
        // coding session and a more recent 200K hot coding session interleaved with 1K helpers.
        let ops = [
            ReplayOp::CodingTurn { session_idx: 1, tokens_k: 214, outcome: 0 },
            ReplayOp::CodingTurn { session_idx: 0, tokens_k: 200, outcome: 0 },
            ReplayOp::HelperBurst { count: 1, tokens: 1000 },
            ReplayOp::Tick(1),
            ReplayOp::CodingTurn { session_idx: 0, tokens_k: 200, outcome: 0 },
            ReplayOp::HelperBurst { count: 1, tokens: 1000 },
            ReplayOp::CodingTurn { session_idx: 0, tokens_k: 200, outcome: 0 },
            ReplayOp::Tick(1),
            ReplayOp::Tick(1),
            ReplayOp::Tick(1),
        ];
        let mut smart = SlotEvictionTracker::new(SlotEvictionConfig::default());
        let mut plain = SlotEvictionTracker::new(SlotEvictionConfig::plain_lru());
        smart.configure_slots(&[262_144, 262_144], 0.0);
        plain.configure_slots(&[262_144, 262_144], 0.0);

        let mut now = 0.0f64;
        let mut next_req = 1u64;
        let mut next_helper = 10_000u64;
        for op in ops {
            match op {
                ReplayOp::Tick(units) => now += (units as f64) * 0.05,
                ReplayOp::CodingTurn { session_idx, tokens_k, outcome } => {
                    let key = 1 + session_idx as u64;
                    let tokens = (tokens_k as u64) * 1000;
                    let reason = outcome_from_u8(outcome);
                    let req = next_req;
                    next_req += 1;
                    let s_slot = smart.select_slot(tokens as i64, Some(key), now).unwrap();
                    smart.acquire_slot(s_slot, req, key, tokens, now).unwrap();
                    now += 0.1;
                    smart.finish_request(req, reason, Some(tokens + 128), now);
                    let p_slot = plain.select_slot(tokens as i64, Some(key), now).unwrap();
                    plain.acquire_slot(p_slot, req, key, tokens, now).unwrap();
                    plain.finish_request(req, reason, Some(tokens + 128), now);
                }
                ReplayOp::HelperBurst { count, tokens } => {
                    for _ in 0..count {
                        now += 0.05;
                        let key = next_helper;
                        next_helper += 1;
                        let req = next_req;
                        next_req += 1;
                        let s_slot = smart.select_slot(tokens as i64, Some(key), now).unwrap();
                        smart.acquire_slot(s_slot, req, key, tokens as u64, now).unwrap();
                        smart.finish_request(req, SlotFinishReason::Stop, Some(tokens as u64 + 64), now);
                        let p_slot = plain.select_slot(tokens as i64, Some(key), now).unwrap();
                        plain.acquire_slot(p_slot, req, key, tokens as u64, now).unwrap();
                        plain.finish_request(req, SlotFinishReason::Stop, Some(tokens as u64 + 64), now);
                    }
                }
            }
        }
        assert_eq!(smart.stats().hot_large_evictions, 1);
        assert_eq!(plain.stats().hot_large_evictions, 1);
        // Active session 0 (key=1) stays resident on slot 1 instead of being re-evicted.
        assert_eq!(smart.slots()[1].session_key, Some(1));
        assert_eq!(smart.slots()[1].heat, 3);
    }

    #[test]
    fn eviction_priority_protects_hot_over_cold_large_and_is_transitive() {
        let tracker = SlotEvictionTracker::default();
        let now = 1000.0;
        let entry = |slot_id, cached_tokens, heat, last_active_at| SlotLruEntry {
            slot_id,
            slot_context: 262_144,
            busy: false,
            active_request_id: None,
            last_request_id: None,
            session_key: Some(slot_id as u64 + 1),
            prefix_tokens: vec![],
            cached_tokens,
            heat,
            prev_heat: heat,
            last_active_at,
            last_outcome: Some(if heat > 0 { SlotFinishReason::ToolCalls } else { SlotFinishReason::Stop }),
        };
        let samples = [
            entry(0, 214_000, 2, 980.0), // protected hot, older
            entry(1, 200_000, 1, 995.0), // protected hot, newer
            entry(2, 260_000, 0, 999.0), // cold large (Stop)
            entry(3, 2_000, 0, 999.5),   // fresh small helper
            entry(4, 200_000, 1, 400.0), // expired hot large (idle 600s > bonus 456s)
        ];
        // Cold large (260K, Stop) is evicted before protected hot large (200K, ToolCalls).
        assert_eq!(tracker.compare_eviction_priority(&samples[2], &samples[1], now), Ordering::Greater);
        // Among protected hot slots, older (slot 0) is evicted before newer (slot 1).
        assert_eq!(tracker.compare_eviction_priority(&samples[0], &samples[1], now), Ordering::Greater);
        // Expired hot large (slot 4, eff_idle=+143.8s) is evicted before fresh helper (slot 3, eff_idle=-3.2s).
        assert_eq!(tracker.compare_eviction_priority(&samples[4], &samples[3], now), Ordering::Greater);
        // Verify strict total order (antisymmetry + transitivity) across all triples.
        for a in &samples {
            assert_eq!(tracker.compare_eviction_priority(a, a, now), Ordering::Equal);
            for b in &samples {
                let ab = tracker.compare_eviction_priority(a, b, now);
                let ba = tracker.compare_eviction_priority(b, a, now);
                assert_eq!(ab, ba.reverse());
                for c in &samples {
                    let bc = tracker.compare_eviction_priority(b, c, now);
                    let ac = tracker.compare_eviction_priority(a, c, now);
                    if ab == Ordering::Less && bc == Ordering::Less {
                        assert_eq!(ac, Ordering::Less);
                    }
                    if ab == Ordering::Greater && bc == Ordering::Greater {
                        assert_eq!(ac, Ordering::Greater);
                    }
                }
            }
        }
    }

    #[derive(Clone, Debug)]
    enum ReplayOp {
        /// Advance the clock by `dt` seconds (0.05 .. 4.0s).
        Tick(u16),
        /// Coding session (200K..240K tokens) runs a turn and finishes with the given outcome.
        CodingTurn { session_idx: u8, tokens_k: u16, outcome: u8 },
        /// Short helper/subagent burst (1K..2K tokens) arriving back-to-back.
        HelperBurst { count: u8, tokens: u16 },
    }

    fn outcome_from_u8(v: u8) -> SlotFinishReason {
        match v % 6 {
            0..=3 => SlotFinishReason::ToolCalls,
            4 => SlotFinishReason::Stop,
            _ => SlotFinishReason::Cancelled,
        }
    }

    fn replay_op_strategy() -> impl Strategy<Value = ReplayOp> {
        prop_oneof![
            2 => (1u16..=80).prop_map(ReplayOp::Tick),
            3 => (0u8..2, 200u16..=240, 0u8..6).prop_map(|(session_idx, tokens_k, outcome)| {
                ReplayOp::CodingTurn { session_idx, tokens_k, outcome }
            }),
            5 => (1u8..=6, 1000u16..=2048).prop_map(|(count, tokens)| ReplayOp::HelperBurst { count, tokens }),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(96))]

        /// Property/fuzz replay simulating mixed 200K+ coding sessions + 1K..2K helper bursts across
        /// randomized event orders and slot counts (2..=6).
        #[test]
        fn prop_mixed_200k_coding_and_2k_helper_bursts_preserve_hot_slots(
            n_slots in 2usize..=6,
            ops in prop::collection::vec(replay_op_strategy(), 10..80),
        ) {
            let contexts = vec![262_144i64; n_slots];
            let mut smart = SlotEvictionTracker::new(SlotEvictionConfig::default());
            let mut plain = SlotEvictionTracker::new(SlotEvictionConfig::plain_lru());
            smart.configure_slots(&contexts, 0.0);
            plain.configure_slots(&contexts, 0.0);

            let mut now = 0.0f64;
            let mut next_req = 1u64;
            let mut next_helper_session = 10_000u64;

            for op in ops {
                match op {
                    ReplayOp::Tick(units) => {
                        now += (units as f64) * 0.05;
                    }
                    ReplayOp::CodingTurn { session_idx, tokens_k, outcome } => {
                        let session_key = 1 + session_idx as u64;
                        let tokens = (tokens_k as u64) * 1000;
                        let reason = outcome_from_u8(outcome);
                        let req_id = next_req;
                        next_req += 1;

                        let s_slot = smart.select_slot(tokens as i64, Some(session_key), now).unwrap();
                        smart.acquire_slot(s_slot, req_id, session_key, tokens, now).unwrap();
                        prop_assert_eq!(smart.busy_count() + smart.idle_count(), n_slots);
                        now += 0.1;
                        smart.finish_request(req_id, reason, Some(tokens + 128), now);
                        prop_assert_eq!(smart.busy_count(), 0);
                        match reason {
                            SlotFinishReason::Stop | SlotFinishReason::Cancelled => {
                                prop_assert_eq!(smart.slots()[s_slot].heat, 0);
                            }
                            SlotFinishReason::ToolCalls => {
                                prop_assert!(smart.slots()[s_slot].heat >= 1);
                            }
                            SlotFinishReason::Length => {}
                        }

                        let p_slot = plain.select_slot(tokens as i64, Some(session_key), now).unwrap();
                        plain.acquire_slot(p_slot, req_id, session_key, tokens, now).unwrap();
                        plain.finish_request(req_id, reason, Some(tokens + 128), now);
                    }
                    ReplayOp::HelperBurst { count, tokens } => {
                        for _ in 0..count {
                            now += 0.05;
                            let helper_key = next_helper_session;
                            next_helper_session += 1;
                            let req_id = next_req;
                            next_req += 1;

                            // Check invariant BEFORE helper selects victim: if a 200K+ hot coding slot is
                            // within its protection window AND another small/cold slot exists, the helper
                            // must NEVER evict the hot 200K+ coding slot.
                            let has_small_or_empty = smart.slots().iter().any(|s| {
                                !s.busy && (s.session_key.is_none() || (s.cached_tokens <= 4_096 && s.heat == 0))
                            });
                            let s_slot = smart.select_slot(tokens as i64, Some(helper_key), now).unwrap();
                            let chosen_before = smart.slots()[s_slot].clone();
                            if has_small_or_empty
                                && chosen_before.cached_tokens >= 200_000
                                && chosen_before.heat > 0
                            {
                                let eff_chosen = smart.config().effective_idle_seconds(&chosen_before, now);
                                // Only possible if the hot coding slot was idle far past its protection window.
                                let min_small_eff = smart
                                    .slots()
                                    .iter()
                                    .filter(|s| !s.busy && s.cached_tokens <= 4_096 && s.heat == 0)
                                    .map(|s| smart.config().effective_idle_seconds(s, now))
                                    .fold(f64::INFINITY, f64::min);
                                prop_assert!(
                                    eff_chosen >= min_small_eff,
                                    "helper evicted protected 200K hot slot: eff_chosen={eff_chosen} < min_small_eff={min_small_eff}"
                                );
                            }

                            smart.acquire_slot(s_slot, req_id, helper_key, tokens as u64, now).unwrap();
                            prop_assert_eq!(smart.busy_count() + smart.idle_count(), n_slots);
                            smart.finish_request(req_id, SlotFinishReason::Stop, Some(tokens as u64 + 64), now);
                            prop_assert_eq!(smart.slots()[s_slot].heat, 0);

                            let p_slot = plain.select_slot(tokens as i64, Some(helper_key), now).unwrap();
                            plain.acquire_slot(p_slot, req_id, helper_key, tokens as u64, now).unwrap();
                            plain.finish_request(req_id, SlotFinishReason::Stop, Some(tokens as u64 + 64), now);
                        }
                    }
                }
            }

            // Across randomized mixed coding + helper bursts, size/heat-aware LRU must never suffer
            // more hot 200K+ evictions than plain LRU.
            prop_assert!(
                smart.stats().hot_large_evictions <= plain.stats().hot_large_evictions,
                "size/heat LRU evicted {} hot 200K slots vs plain LRU {}",
                smart.stats().hot_large_evictions,
                plain.stats().hot_large_evictions
            );
        }

        /// Property test verifying PLE page-cache RAM margin guard never lets RAM prompt cache
        /// starve the configured margin across arbitrary RAM sizes and reserves.
        #[test]
        fn prop_ple_ram_margin_never_starves_page_cache(
            avail_gib in 1u64..=128,
            requested_cache_mib in 0i64..=65536,
            host_reserve_mib in 1024i64..=32768,
            margin_gib in 0i64..=64,
            explicit_reserve in any::<bool>(),
            explicit_margin in any::<bool>(),
        ) {
            let avail_mib = avail_gib * 1024;
            let dec = guard_prompt_cache_ram_margin(PromptCacheRamMarginRequest {
                available_for_cache_and_reserve_mib: Some(avail_mib),
                requested_cache_mib,
                host_reserve_mib,
                explicit_host_reserve: explicit_reserve,
                ple_host_streaming: true,
                prompt_cache_ram_margin_gib: margin_gib,
                explicit_margin,
            });
            prop_assert!(dec.effective_cache_mib >= 0);
            prop_assert!(dec.effective_cache_mib <= requested_cache_mib);
            if margin_gib > 0 {
                if !explicit_reserve || explicit_margin {
                    prop_assert!(dec.effective_host_reserve_mib >= margin_gib * 1024);
                }
                if dec.effective_cache_mib > 0 {
                    prop_assert!(
                        (dec.effective_cache_mib as u64) + (dec.effective_host_reserve_mib as u64) <= avail_mib
                    );
                }
            }
        }
    }
}
