//! A completed wave is the only input to the next scheduling decision. A phase cannot lend slots to its successor.
use super::recipe::Recipe;
use super::strategy::Domain;
use super::synthesize::{self, Clusters};
use super::{adversarial, Sample, Wave};
use crate::error::{ApiError, Res};
use crucible_chat::thinking::ThinkCap;

pub(crate) const SCOUTS: usize = 4;
pub(super) const NO_ROOM: &str = "pro_evidence_too_long";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Scout,
    Deep,
    Probe,
    Synthesis,
}

impl Phase {
    pub fn sampling(self) -> bool {
        matches!(self, Self::Scout | Self::Deep)
    }

    pub fn budget(self, limit: i64) -> i64 {
        limit.min(match self {
            Self::Scout => 8192,
            Self::Deep => 16384,
            Self::Probe => adversarial::BUDGET,
            Self::Synthesis => 2048,
        })
    }

    pub fn cap(self, budget: i64) -> ThinkCap {
        let answer_room = match self {
            Self::Probe => 512,
            // Preserve the 1024-token reasoning ceiling. Longer replies need room to finish the artifact.
            Self::Synthesis => 512.max(budget - 1024),
            _ if budget <= 4096 => 1024,
            _ if budget <= 8192 => 1228,
            _ => 1536,
        };
        ThinkCap { tokens: budget - answer_room.min(budget / 2), by: "answer_room" }
    }
}

/// All four scouts contribute weight, even if one reached its token cap. A missing confidence cannot certify a win.
fn agreed(scouts: &[Sample], groups: &Clusters, high: f64) -> Option<usize> {
    let group = groups.first()?;
    let high_votes = group.members.iter().filter(|&&i| scouts[i].confidence >= high).count();
    let total: f64 = scouts.iter().map(|s| s.confidence).sum();
    let certified = scouts.len() == SCOUTS && scouts.iter().all(|s| s.confidence.is_finite() && s.confidence > 0.0);
    let supported = high_votes >= 3 && total.is_finite() && group.weight >= 0.60 * total;
    (certified && supported && scouts[group.best].confidence >= high).then_some(group.best)
}

/// The executor returns only after every job and continuation has completed or been cancelled.
pub(crate) fn run(recipe: Recipe, domain: Domain, mut execute: impl FnMut(Wave) -> Res<Vec<Sample>>) -> Res<Sample> {
    let mut rows = execute(Wave::new(Phase::Scout, SCOUTS, String::new()))?;
    let mut groups = synthesize::clusters(&rows, domain);
    if let Some(winner) = agreed(&rows, &groups, recipe.high) {
        return Ok(rows.swap_remove(winner));
    }
    let answer = reconcile(recipe, domain, &mut rows, &mut groups, execute);
    let needs_fallback = match &answer {
        Ok(sample) => !sample.complete(),
        Err(crate::error::Fail::Api(e)) => e.code.as_deref() == Some(NO_ROOM),
        Err(_) => false,
    };
    if let Some(group) = groups.first().filter(|_| needs_fallback) {
        return Ok(rows.swap_remove(group.best));
    }
    answer
}

fn reconcile(
    recipe: Recipe,
    domain: Domain,
    rows: &mut Vec<Sample>,
    groups: &mut Clusters,
    mut execute: impl FnMut(Wave) -> Res<Vec<Sample>>,
) -> Res<Sample> {
    if recipe.width > SCOUTS {
        let summary = synthesize::summary(rows, groups, domain);
        let deep = execute(Wave::new(Phase::Deep, recipe.width.min(12), summary))?;
        rows.extend(deep);
        *groups = synthesize::clusters(rows, domain);
    }
    let candidates = synthesize::evidence(rows, groups, domain);
    let critique = if domain == Domain::Code && !groups.is_empty() {
        let wave = adversarial::probe(&candidates, groups.len());
        let probe = one(execute(wave)?)?;
        adversarial::observations(&probe, groups.len())
    } else {
        String::new()
    };
    let reconciliation = synthesize::prompt(domain, &candidates, &critique);
    one(execute(Wave::new(Phase::Synthesis, 1, reconciliation))?)
}

fn one(mut replies: Vec<Sample>) -> Res<Sample> {
    if replies.len() != 1 {
        return Err(ApiError::status("The pro pass returned an invalid number of answers.", 503).into());
    }
    Ok(replies.remove(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pro::recipe::Sampling;

    fn recipe() -> Recipe {
        Recipe { width: 16, high: 4.0, sampling: Sampling::TopK }
    }

    fn scout(answer: &str, confidence: f64) -> Sample {
        Sample { answer: answer.into(), confidence, ..Sample::default() }
    }

    #[test]
    fn high_confidence_scouts_skip_all_further_jobs() {
        for minority in ["A", "B"] {
            let mut jobs = 0;
            let answer = run(recipe(), Domain::Science, |w| {
                jobs += w.count;
                assert_eq!(w.phase, Phase::Scout);
                Ok(vec![scout("A", 4.0), scout("A", 4.0), scout("A", 4.0), scout(minority, 8.0)])
            })
            .unwrap();
            assert_eq!(jobs, 4);
            assert_eq!(answer.answer, "A");
        }
    }

    #[test]
    fn early_exit_prefers_an_unambiguous_result_despite_repeated_delimiters() {
        let proof = "\\[\n6×7\n\\]\n\\[\n\\boxed{42}\n\\]";
        let mut rows = vec![scout(proof, 6.0); 4];
        rows[3] = scout(r"\boxed{0} or \boxed{42}", 4.1);
        let groups = synthesize::clusters(&rows, Domain::Math);
        assert_eq!(groups[0].members, [0, 1, 2]);
        assert_eq!(agreed(&rows, &groups, 4.0), Some(0));
        let proof = proof.replace("\\[", "\\begin{equation}").replace("\\]", "\\end{equation}");
        let mut rows = vec![scout(&proof, 6.0); 4];
        rows[3] = scout(r"\boxed {0} or \boxed{42}", 4.1);
        let groups = synthesize::clusters(&rows, Domain::Math);
        assert_eq!(groups[0].members, [0, 1, 2]);
        assert_eq!(agreed(&rows, &groups, 4.0), Some(0));
    }

    #[test]
    fn early_exit_prefers_a_single_final_over_a_repeated_title() {
        let clean = "Derivation follows.\n\\boxed{42}";
        let answer = run(recipe(), Domain::Math, |wave| {
            assert_eq!(wave.phase, Phase::Scout);
            Ok(vec![
                scout("**\\boxed{42}**\nProof\n\\boxed{42}", 6.0),
                scout(clean, 5.0),
                scout("\\boxed{42}\nProof\n\\boxed{42}", 7.0),
                scout("other", 2.0),
            ])
        })
        .unwrap();
        assert_eq!(answer.answer, clean);
    }

    #[test]
    fn early_exit_prefers_verification_if_only_the_weak_sample_avoids_repetition() {
        let mut rows = vec![scout("Result\nA\nA", 6.0); 4];
        rows[3] = scout("A", 1.0);
        let groups = synthesize::clusters(&rows, Domain::Science);
        assert!(agreed(&rows, &groups, 4.0).is_none());
    }

    #[test]
    fn weight_count_completeness_and_confidence_are_independent() {
        for (third, conf, other) in [("B", 10.0, 1.0), ("A", 3.99, 1.0), ("A", 4.0, 8.1), ("A", 4.0, f64::NAN)] {
            let rows = vec![scout("A", 4.0), scout("A", 4.0), scout(third, conf), scout("B", other)];
            let groups = synthesize::clusters(&rows, Domain::Science);
            assert!(agreed(&rows, &groups, 4.0).is_none());
        }
        let mut rows = vec![scout("A", 8.0); 4];
        rows[0].capped = true;
        rows[1].capped = true;
        assert!(agreed(&rows, &synthesize::clusters(&rows, Domain::Science), 4.0).is_none());
    }

    #[test]
    fn splits_require_a_new_answer_even_if_every_branch_is_wrong() {
        let mut visits = vec![];
        let answer = run(recipe(), Domain::Code, |wave| {
            visits.push((wave.phase, wave.count));
            match wave.phase {
                Phase::Scout => Ok(vec![scout("a", 4.0), scout("b", 4.0), scout("c", 4.0), scout("d", 4.0)]),
                Phase::Deep => {
                    assert!(wave.context.contains("C1"));
                    Ok(vec![scout("e", 5.0); wave.count])
                }
                Phase::Probe => Ok(vec![scout("C1: input 0 fails", 3.0)]),
                Phase::Synthesis => {
                    assert!(wave.context.contains("input 0 fails"));
                    Ok(vec![scout("combined", 3.0)])
                }
            }
        })
        .unwrap();
        assert_eq!(answer.answer, "combined");
        assert_eq!(visits, [(Phase::Scout, 4), (Phase::Deep, 12), (Phase::Probe, 1), (Phase::Synthesis, 1)]);
    }

    #[test]
    fn low_confidence_unanimity_requires_reconciliation() {
        let mut calls = vec![];
        let answer = run(Recipe { width: 8, ..recipe() }, Domain::Math, |wave| {
            calls.push((wave.phase, wave.count));
            if wave.phase == Phase::Synthesis {
                return Ok(vec![scout("corrected", 1.0)]);
            }
            Ok(vec![scout("shared error", 1.0); wave.count])
        })
        .unwrap();
        assert_eq!(calls, [(Phase::Scout, 4), (Phase::Deep, 8), (Phase::Synthesis, 1)]);
        assert_eq!(answer.answer, "corrected");
    }

    #[test]
    fn a_truncated_synthesis_uses_a_complete_representative() {
        let answer = run(Recipe { width: 4, ..recipe() }, Domain::General, |wave| match wave.phase {
            Phase::Scout => Ok(vec![scout("A", 1.0), scout("B", 4.0), scout("A", 4.0), scout("C", 1.0)]),
            Phase::Synthesis => Ok(vec![Sample { capped: true, ..scout("cut", 9.0) }]),
            _ => panic!("unexpected call"),
        })
        .unwrap();
        assert_eq!(answer.answer, "A");
        assert_eq!(answer.confidence, 4.0);
    }

    #[test]
    fn missing_or_extra_judge_replies_fail_closed() {
        for count in [0, 2, 8] {
            assert!(one(vec![Sample::default(); count]).is_err());
        }
    }

    #[test]
    fn hard_caps_preserve_answer_room() {
        for (budget, cap) in [(4096, 3072), (8192, 6964), (12288, 10752)] {
            assert_eq!(Phase::Deep.cap(budget).tokens, cap);
        }
        let synthesis = Phase::Synthesis.budget(4096);
        assert_eq!(synthesis, 2048);
        assert_eq!(Phase::Synthesis.cap(synthesis).tokens, 1024);
        for budget in 4..=16384 {
            for pass in [Phase::Scout, Phase::Deep, Phase::Probe, Phase::Synthesis] {
                let limit = pass.budget(budget);
                assert!(limit <= budget);
                assert!((1..limit).contains(&pass.cap(limit).tokens));
            }
        }
    }
}
