//! Run the production controller on a bounded executor. Retain a lease across fork, append and close.
use super::escalate::{self, Phase};
use super::recipe::{Recipe, Sampling};
use super::{Domain, Sample, Wave};
use crate::error::{Fail, Res};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    Free,
    Fork,
    Appended,
    Closing,
}

struct Machine {
    slots: Vec<Slot>,
    seed: u64,
    calls: Vec<Phase>,
    leased: usize,
    released: usize,
    tick: usize,
    cancel: Option<usize>,
    agree: bool,
    stopped: bool,
}

impl Machine {
    fn new(seed: u64, width: usize, agree: bool, cancel: Option<usize>) -> Self {
        Self {
            slots: vec![Slot::Free; width],
            seed,
            calls: Vec::new(),
            leased: 0,
            released: 0,
            tick: 0,
            cancel,
            agree,
            stopped: false,
        }
    }

    fn issue(&mut self, wave: Wave) -> Res<Vec<Sample>> {
        assert!(!self.stopped);
        assert_eq!(self.leased, self.released);
        assert!(self.slots.iter().all(|&slot| slot == Slot::Free));
        assert!(wave.count > 0 && wave.count <= self.slots.len());
        if !wave.phase.sampling() {
            assert_eq!(wave.count, 1);
        }
        self.calls.push(wave.phase);
        self.slots[..wave.count].fill(Slot::Fork);
        self.leased += wave.count;
        // Results use issue order, not completion order. This keeps cluster ties stable across schedules.
        let mut output = vec![Sample::default(); wave.count];
        let mut remaining = wave.count;
        let start = self.tick;
        while remaining != 0 {
            if self.cancel == Some(self.tick) {
                self.stopped = true;
                self.slots.fill(Slot::Free);
                self.released += remaining;
                return Err(Fail::Gone("ConnectionResetError"));
            }
            let slot = self.next(remaining);
            self.tick += 1;
            assert!(self.tick - start <= 3 * wave.count);
            self.slots[slot] = match self.slots[slot] {
                Slot::Free => panic!("already released"),
                Slot::Fork => Slot::Appended,
                Slot::Appended => Slot::Closing,
                Slot::Closing => {
                    self.released += 1;
                    remaining -= 1;
                    output[slot] = self.answer(slot, wave.phase);
                    Slot::Free
                }
            };
        }
        for (index, sample) in output.iter().enumerate() {
            assert_eq!(sample.answer, self.answer(index, wave.phase).answer);
        }
        Ok(output)
    }

    fn next(&mut self, remaining: usize) -> usize {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let nth = (self.seed >> 32) as usize % remaining;
        self.slots.iter().enumerate().filter(|(_, state)| **state != Slot::Free).nth(nth).expect("a leased slot").0
    }

    fn answer(&self, slot: usize, phase: Phase) -> Sample {
        let answer = match phase {
            Phase::Scout if self.agree => "fast".to_string(),
            Phase::Scout | Phase::Deep => format!("alternative {}", slot % 4),
            Phase::Probe => "C1: smallest input".to_string(),
            Phase::Synthesis => "novel answer".to_string(),
        };
        Sample { answer, confidence: 5.0, ..Default::default() }
    }

    fn verify(mut self, domain: Domain) {
        let width = self.slots.len();
        let recipe = Recipe { sampling: Sampling::TopK, high: 4.0, width };
        let outcome = escalate::run(recipe, domain, |wave| self.issue(wave));
        assert_eq!(self.leased, self.released);
        assert!(self.slots.iter().all(|&slot| slot == Slot::Free));
        if self.stopped {
            assert!(matches!(outcome, Err(Fail::Gone(_))));
            return;
        }
        let result = outcome.expect("uncancelled search");
        if self.agree {
            assert_eq!(self.calls, [Phase::Scout]);
            assert_eq!(result.answer, "fast");
            assert_eq!(self.tick, 12);
        } else {
            assert_eq!(self.calls.last(), Some(&Phase::Synthesis));
            assert_eq!(self.calls.contains(&Phase::Probe), domain == Domain::Code);
            assert_eq!(self.calls.contains(&Phase::Deep), width > 4);
            assert_eq!(result.answer, "novel answer");
        }
    }
}

#[test]
fn each_slot_transition_releases_all_leases_on_disconnect() {
    for width in [4, 8, 16] {
        let deep = if width == 4 { 0 } else { width.min(12) };
        let total = 3 * (4 + deep + 2);
        for tick in 0..total {
            let mut machine = Machine::new(42, width, false, Some(tick));
            let recipe = Recipe { sampling: Sampling::MinP, high: 4.0, width };
            let result = escalate::run(recipe, Domain::Code, |wave| machine.issue(wave));
            assert!(matches!(result, Err(Fail::Gone(_))));
            assert!(machine.stopped);
            assert_eq!(machine.tick, tick);
            assert_eq!(machine.leased, machine.released);
            assert!(machine.slots.iter().all(|&slot| slot == Slot::Free));
            let last = if tick < 12 {
                Phase::Scout
            } else if tick < total - 6 {
                Phase::Deep
            } else if tick < total - 3 {
                Phase::Probe
            } else {
                Phase::Synthesis
            };
            assert_eq!(machine.calls.last(), Some(&last));
        }
    }
}

#[test]
fn backend_refusal_is_terminal_at_each_phase() {
    for phase in [Phase::Scout, Phase::Deep, Phase::Probe, Phase::Synthesis] {
        let mut machine = Machine::new(3, 16, false, None);
        let recipe = Recipe { sampling: Sampling::TopK, high: 4.0, width: 16 };
        let mut failed = false;
        let result = escalate::run(recipe, Domain::Code, |wave| {
            assert!(!failed);
            if wave.phase == phase {
                failed = true;
                return Err(crate::error::ApiError::status("unavailable", 503).into());
            }
            machine.issue(wave)
        });
        assert!(matches!(result, Err(Fail::Api(_))));
        assert!(failed);
        assert_eq!(machine.leased, machine.released);
        assert!(machine.slots.iter().all(|&slot| slot == Slot::Free));
    }
}

#[test]
fn short_circuit_time_is_independent_of_the_deep_width() {
    let mut ticks = Vec::new();
    for width in 4..=16 {
        let mut machine = Machine::new(76, width, true, None);
        let recipe = Recipe { sampling: Sampling::TopK, high: 4.0, width };
        let result = escalate::run(recipe, Domain::Code, |wave| machine.issue(wave)).unwrap();
        assert_eq!(result.answer, "fast");
        assert_eq!(machine.leased, 4);
        assert_eq!(machine.leased, machine.released);
        assert_eq!(machine.calls, [Phase::Scout]);
        ticks.push(machine.tick);
    }
    assert_eq!(ticks, [12; 13]);
}

#[test]
fn simulated_completion_and_disconnect_orders() {
    for seed in 1..=1024 {
        let width = [4, 8, 16][seed % 3];
        let domain = [Domain::Code, Domain::Science, Domain::Math, Domain::General][seed % 4];
        for agree in [false, true] {
            Machine::new(seed as u64, width, agree, None).verify(domain);
            Machine::new(seed as u64, width, agree, Some(seed % 54)).verify(domain);
        }
    }
}
