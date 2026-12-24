//! The wait for the next engine event, and what tells a slow disk from a lost engine.
//!
//! An engine can read its n-gram table from the SSD during a launch. An SSD that moves written data inside itself can
//! drop to 700 reads per second for minutes, and one prefill launch is then silent for longer than SILENT_SECONDS. That
//! engine still reads megabytes per second, and an engine that hangs reads nothing. So the reads of the engine process
//! extend the wait, with two bounds: at MIN_READ_RATE or more, and for DISK_WAIT_SECONDS at most. Both also hold for a
//! plugin engine, whose reads are counted together with those of the server.
use super::backend::Shared;
use super::error::{SchedError, SchedResult};
use super::link::EngineLink;
use super::sync::lock;
use crucible_chat::Value;

/// An engine is lost after this long without an event and without disk progress.
const SILENT_SECONDS: u32 = 300;
/// An engine that sends no event is lost after this long, whatever it reads.
const DISK_WAIT_SECONDS: u32 = 1800;
/// The time between two looks at the reads. Below the smallest --watchdog-stall-seconds, which is 10.
const LOOK_SECONDS: u32 = 5;
/// The bytes per second between two looks that count as progress: 64 pages of 4 KiB.
const MIN_READ_RATE: f64 = 256.0 * 1024.0;

/// recv waits this long for an event.
const POLL_SECONDS: f64 = 0.1;
const POLLS_PER_SECOND: u32 = 10;

impl Shared {
    /// server/backend.py: _next. The next engine event; fatal, closed or a lost engine end the wait.
    pub fn next_event(&self, link: &dyn EngineLink) -> SchedResult<Value> {
        self.next_event_reading(link, || storage_bytes(link.pid()))
    }

    /// next_event with the count of the bytes that the engine read from storage.
    fn next_event_reading(&self, link: &dyn EngineLink, bytes: impl Fn() -> Option<u64>) -> SchedResult<Value> {
        {
            let mut w = lock(&self.watch);
            w.awaiting_since = self.clock.monotonic();
            w.awaiting = true;
        }
        let ended = || match self.fatal() {
            Some(fatal) => Some(SchedError::Protocol(fatal)),
            None => self.closed.is_set().then(|| SchedError::protocol("The engine was stopped.")),
        };
        let mut disk = DiskReads::new(bytes);
        let reading = || {
            let now = self.clock.monotonic();
            let progress = disk.progress(now);
            if progress {
                lock(&self.watch).disk_progress_at = now;
            }
            progress
        };
        let result = wait_event(|| link.recv(POLL_SECONDS), ended, reading);
        lock(&self.watch).awaiting = false;
        result
    }
}

/// The next event of `recv`, which waits POLL_SECONDS for one. `ended` ends the wait with an error. `reading` looks at
/// the disk: true restarts the silence, but not DISK_WAIT_SECONDS.
fn wait_event(
    mut recv: impl FnMut() -> Option<Value>,
    ended: impl Fn() -> Option<SchedError>,
    mut reading: impl FnMut() -> bool,
) -> SchedResult<Value> {
    let mut silent = 0;
    for poll in 0..DISK_WAIT_SECONDS * POLLS_PER_SECOND {
        if let Some(event) = recv() {
            return Ok(event);
        }
        if let Some(error) = ended() {
            return Err(error);
        }
        silent += 1;
        if poll % (LOOK_SECONDS * POLLS_PER_SECOND) == 0 && reading() {
            silent = 0;
        }
        if silent == SILENT_SECONDS * POLLS_PER_SECOND {
            return Err(SchedError::Protocol(format!("The engine did not respond within {SILENT_SECONDS} seconds.")));
        }
    }
    let text = format!("The engine read the disk for {DISK_WAIT_SECONDS} seconds and sent no event.");
    Err(SchedError::Protocol(text))
}

/// The deadline of a request that waits since `start`: `timeout` after that, or after the last disk progress of the
/// engine. A request that never gets an event still ends: progress moves its deadline by DISK_WAIT_SECONDS at most.
pub fn deadline(start: f64, timeout: f64, disk_progress_at: f64) -> f64 {
    disk_progress_at.clamp(start, start + f64::from(DISK_WAIT_SECONDS)) + timeout
}

/// Two looks at a count of bytes read from storage, and whether the rate between them is progress.
struct DiskReads<F> {
    count: F,
    last: Option<(f64, u64)>,
}

impl<F: Fn() -> Option<u64>> DiskReads<F> {
    fn new(count: F) -> Self {
        DiskReads { count, last: None }
    }

    /// The first look has no rate. A count that cannot be read is no progress, and the look after it is a first one.
    fn progress(&mut self, now: f64) -> bool {
        let bytes = (self.count)();
        let last = std::mem::replace(&mut self.last, bytes.map(|bytes| (now, bytes)));
        let (Some((at, before)), Some(bytes)) = (last, bytes) else { return false };
        let seconds = (now - at).max(f64::from(LOOK_SECONDS));
        bytes.saturating_sub(before) as f64 >= MIN_READ_RATE * seconds
    }
}

/// read_bytes of /proc/<pid>/io: what the engine process read from storage. A plugin engine has no pid: this process.
fn storage_bytes(pid: Option<u32>) -> Option<u64> {
    let io = match pid {
        Some(pid) => std::fs::read_to_string(format!("/proc/{pid}/io")),
        None => std::fs::read_to_string("/proc/self/io"),
    };
    read_bytes(&io.ok()?)
}

fn read_bytes(io: &str) -> Option<u64> {
    io.lines().find_map(|line| line.strip_prefix("read_bytes:"))?.trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::super::backend::EngineConfig;
    use super::super::clock::{Clock, FakeClock};
    use super::super::lines::{CaptureSink, LineSink};
    use super::*;
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    const PAGE: f64 = 4096.0;

    /// An engine that sends its only event at `event_at` seconds. Each empty recv is POLL_SECONDS of the test clock.
    struct Silent {
        clock: Arc<FakeClock>,
        event_at: f64,
        polls: AtomicU32,
    }

    impl EngineLink for Silent {
        fn send(&self, _: &str) -> SchedResult<()> {
            Ok(())
        }
        fn recv(&self, timeout: f64) -> Option<Value> {
            // The poll count, not a sum of tenths, gives the time: no rounding error grows in it.
            self.clock.set(f64::from(self.polls.fetch_add(1, Ordering::Relaxed) + 1) * timeout);
            (self.clock.monotonic() >= self.event_at).then_some(Value::Int(7))
        }
        fn pid(&self) -> Option<u32> {
            None
        }
        fn poll(&self) -> Option<i64> {
            None
        }
        fn wait(&self, _: f64) -> Option<i64> {
            None
        }
        fn shutdown(&self, _: f64, _: &dyn LineSink) -> SchedResult<()> {
            Ok(())
        }
        fn join_reader(&self, _: f64) -> bool {
            true
        }
    }

    /// One wait for an engine that sends its event at `event_at` and reads `rate(t)` bytes per second: what the wait
    /// gives, how long it took, and the last disk progress.
    fn wait(event_at: f64, rate: impl Fn(f64) -> f64) -> (SchedResult<Value>, f64, f64) {
        let clock = Arc::new(FakeClock::at(0.0));
        let link = Silent { clock: clock.clone(), event_at, polls: AtomicU32::new(0) };
        let shared = Shared::new(EngineConfig::default(), clock.clone(), Arc::new(CaptureSink::default()));
        let (bytes, looked_at) = (Cell::new(0.0), Cell::new(0.0));
        let got = shared.next_event_reading(&link, || {
            let now = clock.monotonic();
            bytes.set(bytes.get() + rate(now) * (now - looked_at.replace(now)));
            Some(bytes.get() as u64)
        });
        let watch = lock(&shared.watch).clone();
        assert!(!watch.awaiting);
        (got, clock.monotonic(), watch.disk_progress_at)
    }

    fn lost(got: SchedResult<Value>, words: &str) {
        assert!(matches!(&got, Err(SchedError::Protocol(text)) if text.contains(words)), "{got:?}");
    }

    #[test]
    fn a_slow_disk_is_not_a_lost_engine() {
        // A stall that we measured: 394 s at 700 reads of 4 KiB per second.
        let (got, took, progress) = wait(394.0, |_| 700.0 * PAGE);
        assert!(matches!(got, Ok(Value::Int(7))), "{got:?}");
        assert!((394.0..394.2).contains(&took), "{took}");
        // The watchdog and the waiting requests see a look that is at most LOOK_SECONDS old.
        assert!(took - progress <= f64::from(LOOK_SECONDS) + 0.2, "{progress}");
    }

    #[test]
    fn an_engine_that_reads_nothing_is_lost_after_300_seconds() {
        let (got, took, progress) = wait(1e9, |_| 0.0);
        lost(got, "within 300 seconds");
        assert!((299.9..300.1).contains(&took), "{took}");
        assert_eq!(progress, 0.0);
        // The silence starts again when the reads stop.
        let (got, took, progress) = wait(1e9, |now| if now < 200.0 { 700.0 * PAGE } else { 0.0 });
        lost(got, "within 300 seconds");
        assert!((195.0..205.5).contains(&progress), "{progress}");
        assert!((progress + 299.8..progress + 300.2).contains(&took), "{progress} {took}");
    }

    #[test]
    fn a_trickle_of_reads_is_not_progress() {
        // 1 MiB in 300 s: what other threads of the server can read while a plugin engine hangs.
        for rate in [3.5 * 1024.0, MIN_READ_RATE * 0.95] {
            let (got, took, progress) = wait(1e9, |_| rate);
            lost(got, "within 300 seconds");
            assert!((299.9..300.1).contains(&took), "{took}");
            assert_eq!(progress, 0.0);
        }
        assert!(wait(400.0, |_| MIN_READ_RATE * 1.05).0.is_ok());
    }

    #[test]
    fn endless_reads_end_too() {
        let (got, took, _) = wait(1e9, |_| 700.0 * PAGE);
        lost(got, "read the disk for 1800 seconds");
        assert!((1799.9..1800.1).contains(&took), "{took}");
    }

    #[test]
    fn a_stop_ends_the_wait_while_the_disk_reads() {
        let polls = Cell::new(0);
        let ended = || (polls.get() == 5000).then(|| SchedError::protocol("The engine was stopped."));
        let recv = || {
            polls.set(polls.get() + 1);
            None
        };
        lost(wait_event(recv, ended, || true), "stopped");
        assert_eq!(polls.get(), 5000);
    }

    #[test]
    fn a_rate_needs_two_looks_at_a_count() {
        let count = Cell::new(None);
        let mut disk = DiskReads::new(|| count.get());
        let mut look = |bytes: Option<u64>, now: f64| {
            count.set(bytes);
            disk.progress(now)
        };
        let five = (MIN_READ_RATE * f64::from(LOOK_SECONDS)) as u64;
        assert!(!look(Some(9 * five), 0.0));
        assert!(look(Some(10 * five), 5.0));
        assert!(!look(Some(11 * five - 1), 10.0));
        // A late look needs the reads of its whole time, and an early one those of LOOK_SECONDS.
        assert!(!look(Some(12 * five), 20.0));
        assert!(look(Some(14 * five), 30.0));
        assert!(!look(Some(14 * five + 9), 30.1));
        // No count, or a smaller one: no progress, and no burst at the next look.
        assert!(!look(None, 35.0));
        assert!(!look(Some(99 * five), 40.0));
        assert!(!look(Some(five), 45.0));
        assert!(look(Some(2 * five), 50.0));
    }

    #[test]
    fn progress_moves_a_deadline_by_the_disk_wait_at_most() {
        assert_eq!(deadline(1000.0, 360.0, 0.0), 1360.0);
        assert_eq!(deadline(1000.0, 360.0, 999.0), 1360.0);
        assert_eq!(deadline(1000.0, 360.0, 1200.0), 1560.0);
        assert_eq!(deadline(1000.0, 360.0, 9000.0), 1000.0 + f64::from(DISK_WAIT_SECONDS) + 360.0);
    }

    #[test]
    fn the_kernel_counts_the_reads_of_a_process() {
        assert_eq!(read_bytes("rchar: 9\nsyscr: 1\nread_bytes: 4096\nwrite_bytes: 5\n"), Some(4096));
        assert_eq!(read_bytes("rchar: 9\nwrite_bytes: 5\n"), None);
        assert_eq!(storage_bytes(Some(u32::MAX)), None);
        if std::path::Path::new("/proc/self/io").exists() {
            assert!(storage_bytes(None).is_some() && storage_bytes(Some(std::process::id())).is_some());
        }
    }
}
