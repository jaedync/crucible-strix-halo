//! The injectable clocks. Python tests patch server.batch_backend.time.monotonic and server.metrics.now apart, so
//! the worker reads both through this trait.
use std::sync::Mutex;

pub trait Clock: Send + Sync {
    /// time.monotonic() as server/batch_backend.py and server/backend.py read it.
    fn monotonic(&self) -> f64;
    /// metrics.now() (also time.monotonic in production).
    fn now(&self) -> f64 {
        self.monotonic()
    }
}

/// The real clock: CLOCK_MONOTONIC for both.
pub struct SystemClock;

impl Clock for SystemClock {
    fn monotonic(&self) -> f64 {
        crate::pyval::monotonic()
    }
}

/// A test clock: a fixed monotonic value and a script of metrics.now values (the patch(side_effect=[...]) of the
/// Python tests). An empty script falls back to the fixed value; None for the fixed value reads the system clock.
#[derive(Default)]
pub struct FakeClock {
    pub fixed: Mutex<Option<f64>>,
    pub now_script: Mutex<std::collections::VecDeque<f64>>,
}

impl FakeClock {
    pub fn at(value: f64) -> FakeClock {
        FakeClock { fixed: Mutex::new(Some(value)), now_script: Mutex::default() }
    }

    pub fn set(&self, value: f64) {
        *super::sync::lock(&self.fixed) = Some(value);
    }

    pub fn advance(&self, seconds: f64) {
        let mut fixed = super::sync::lock(&self.fixed);
        *fixed = Some(fixed.unwrap_or(0.0) + seconds);
    }

    /// The monotonic value now (the fixed one, or the system clock).
    pub fn monotonic_now(&self) -> f64 {
        Clock::monotonic(self)
    }

    pub fn real(&self) {
        *super::sync::lock(&self.fixed) = None;
    }

    pub fn script_now(&self, values: &[f64]) {
        super::sync::lock(&self.now_script).extend(values.iter().copied());
    }
}

impl Clock for FakeClock {
    fn monotonic(&self) -> f64 {
        super::sync::lock(&self.fixed).unwrap_or_else(crate::pyval::monotonic)
    }

    fn now(&self) -> f64 {
        if let Some(v) = super::sync::lock(&self.now_script).pop_front() {
            return v;
        }
        self.monotonic()
    }
}
