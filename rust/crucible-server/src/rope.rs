//! server/rope.py: the server's view of the engine's RoPE mode word.
use std::sync::Mutex;

pub const ROPE_NATIVE_POSITIONS: i64 = 262144;
pub const ROPE_MAX_POSITIONS: i64 = 4 * ROPE_NATIVE_POSITIONS;
pub const ROPE_ENV: &str = "CRUCIBLE_ROPE_MODE";
pub const ROPE_DEFAULT_LONG: i64 = 2 * ROPE_NATIVE_POSITIONS;
pub const YARN_REPLY_RESERVE: i64 = 32768;
pub const PLAIN_REPLY_CONTEXT: i64 = 200000;

fn factor(text: &str) -> Option<i64> {
    match text {
        "2" | "2.0" => Some(2),
        "4" | "4.0" => Some(4),
        _ => None,
    }
}

/// rope_context_cap: the largest --ctx that the word allows, or None for a word that the engine refuses.
pub fn rope_context_cap(word: Option<&str>, native: i64) -> Option<i64> {
    match word {
        None | Some("") | Some("plain") => Some(native),
        Some(w) => {
            for kind in ["yarn:", "auto:"] {
                if let Some(rest) = w.strip_prefix(kind) {
                    if let Some(f) = factor(rest) {
                        return Some(native.max(ROPE_NATIVE_POSITIONS * f));
                    }
                }
            }
            None
        }
    }
}

/// implied_word: auto:2 for a --ctx above the native positions (up to 2x) when the environment names no word.
pub fn implied_word(ctx: i64, env_word: Option<&str>, native: i64) -> Option<&'static str> {
    if env_word.is_some_and(|w| !w.is_empty()) || !(native < ctx && ctx <= ROPE_DEFAULT_LONG) {
        return None;
    }
    Some("auto:2")
}

pub fn context_error(ctx: i64, env_word: Option<&str>, native: i64) -> Option<String> {
    let env_word = env_word.filter(|w| !w.is_empty());
    let word = env_word.map(str::to_string).or_else(|| implied_word(ctx, env_word, native).map(str::to_string));
    let Some(cap) = rope_context_cap(word.as_deref(), native) else {
        return Some(format!("{ROPE_ENV} must be plain, yarn:2, yarn:4, auto:2 or auto:4"));
    };
    let max_positions = ROPE_MAX_POSITIONS.max(native);
    if !(1..=max_positions).contains(&ctx) {
        return Some(format!("--ctx must be in [1,{max_positions}]"));
    }
    if ctx > cap {
        let need = if ctx <= 2 * ROPE_NATIVE_POSITIONS { "auto:2" } else { "auto:4" };
        return Some(format!(
            "--ctx {ctx} is above the native {native} positions: it needs {ROPE_ENV}={need} in the environment \
             (YaRN above {native}; requests at or below it stay plain)"
        ));
    }
    None
}

/// max_room: the output room of --default-max-tokens max.
pub fn max_room(context: i64, prompt_count: i64, native: i64) -> i64 {
    if context > native && prompt_count <= native {
        return native - prompt_count + 1;
    }
    context - prompt_count + 1
}

pub fn state_dir_error(env_word: Option<&str>, ctx: i64, native: i64) -> Option<String> {
    let env_word = env_word.filter(|w| !w.is_empty());
    let word = env_word.map(str::to_string).or_else(|| implied_word(ctx, env_word, native).map(str::to_string));
    if rope_context_cap(word.as_deref(), native) == Some(native) {
        return None;
    }
    Some(format!("{ROPE_ENV}={} keeps states out of the disk tier: remove --state-dir", word.unwrap_or_default()))
}

pub fn reserve_word(word: Option<&str>) -> bool {
    word.is_some_and(|w| w.starts_with("auto:"))
}

/// plain_max_tokens: the max_tokens of a plain request, or None when the request runs YaRN.
pub fn plain_max_tokens(prompt_count: i64, max_tokens: i64, reserve: i64) -> Option<i64> {
    let room = ROPE_NATIVE_POSITIONS.saturating_sub(prompt_count).saturating_add(1);
    if max_tokens.min(reserve) > room {
        return None;
    }
    Some(max_tokens.min(room))
}

/// request_mode: "plain", "yarn2", "yarn4", or None.
pub fn request_mode(word: &str, prompt_count: i64, max_tokens: i64) -> Option<String> {
    let fed = prompt_count.checked_add(max_tokens.max(1) - 1)?;
    if fed <= ROPE_NATIVE_POSITIONS {
        return Some("plain".into());
    }
    let allow = rope_context_cap(Some(word), ROPE_NATIVE_POSITIONS).unwrap_or(ROPE_NATIVE_POSITIONS);
    for f in [2, 4] {
        if ROPE_NATIVE_POSITIONS * f <= allow && fed <= ROPE_NATIVE_POSITIONS * f {
            return Some(format!("yarn{f}"));
        }
    }
    None
}

/// RopeCounters: the cumulative counts of the crucible_rope lines (the scheduler writes them).
#[derive(Default)]
pub struct RopeCounters {
    pub inner: Mutex<(i64, i64, i64, i64)>,
}

pub static COUNTERS: RopeCounters = RopeCounters { inner: Mutex::new((0, 0, 0, 0)) };

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn request_mode_uses_the_smallest_permitted_grid(
            prompt in 1i64..=ROPE_MAX_POSITIONS, output in 0i64..=ROPE_MAX_POSITIONS, factor in prop_oneof![Just(2), Just(4)],
        ) {
            let fed = prompt + output.max(1) - 1;
            let expected = match (fed - 1) / ROPE_NATIVE_POSITIONS {
                0 => Some("plain"),
                1 => Some("yarn2"),
                2 | 3 if factor == 4 => Some("yarn4"),
                _ => None,
            };
            let mode = request_mode(&format!("auto:{factor}"), prompt, output);
            prop_assert_eq!(mode.as_deref(), expected);
        }

        #[test]
        fn context_caps_match_explicit_words(native in 1i64..=2_000_000, ctx in 0i64..=2_000_000) {
            for (word, cap) in [("plain", native), ("auto:2.0", native.max(ROPE_DEFAULT_LONG)),
                                ("yarn:4", native.max(ROPE_MAX_POSITIONS))] {
                prop_assert_eq!(context_error(ctx, Some(word), native).is_none(), (1..=cap).contains(&ctx));
            }
        }

        #[test]
        fn plain_reserve_fits_iff_it_can_be_fed(
            prompt in 1i64..=ROPE_NATIVE_POSITIONS, output in 1i64..=i64::MAX, reserve in 1i64..=ROPE_NATIVE_POSITIONS,
        ) {
            let room = ROPE_NATIVE_POSITIONS + 1 - prompt;
            let expected = (output.min(reserve) <= room).then_some(output.min(room));
            prop_assert_eq!(plain_max_tokens(prompt, output, reserve), expected);
        }
    }

    #[test]
    fn large_output_limit_exceeds_every_mode() {
        assert_eq!(request_mode("auto:4", 10, i64::MAX), None);
    }

    #[test]
    fn large_reserve_exceeds_native_room() {
        assert_eq!(plain_max_tokens(10, i64::MAX, i64::MAX), None);
    }
}
