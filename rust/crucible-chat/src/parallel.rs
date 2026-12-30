//! Run independent pieces of one prompt or one checkpoint on more than one core, with the results in input order.
use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Below this many bytes, the calling thread does all the work: the thread starts cost more.
pub const MIN_TOTAL_BYTES: usize = 32 * 1024;
/// A worker takes neighbors together until they have this many bytes.
const UNIT_BYTES: usize = 4 * 1024;
pub const MAX_WORKERS: usize = 8;

/// The ranges of neighbors that one worker takes at a time.
fn units(sizes: &[usize]) -> Vec<Range<usize>> {
    let mut units = Vec::new();
    let (mut start, mut held) = (0, 0usize);
    for (at, size) in sizes.iter().enumerate() {
        held = held.saturating_add(*size);
        if held >= UNIT_BYTES || at + 1 == sizes.len() {
            units.push(start..at + 1);
            (start, held) = (at + 1, 0);
        }
    }
    units
}

/// The value of run for each item, in the order of the items. The error is the one of the first item that fails, as
/// in a serial loop. run gets the number of its worker, below MAX_WORKERS: 0 is the calling thread, and no two threads
/// of one call have the same number. run can start on another thread, so it must not read thread-local state
/// (crate::surrogates::has_surrogate does).
pub fn map_ordered<T, R, E>(
    items: &[T],
    bytes: impl Fn(&T) -> usize,
    run: impl Fn(usize, &T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E>
where
    T: Sync,
    R: Send + Sync,
    E: Send + Sync,
{
    let sizes: Vec<usize> = items.iter().map(bytes).collect();
    let total = sizes.iter().fold(0usize, |sum, &size| sum.saturating_add(size));
    let serial = |worker: usize, items: &[T]| items.iter().map(|item| run(worker, item)).collect::<Result<Vec<R>, E>>();
    let units = if total < MIN_TOTAL_BYTES { Vec::new() } else { units(&sizes) };
    if units.len() < 2 {
        return serial(0, items);
    }
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let helpers = cores.min(MAX_WORKERS).min(units.len()) - 1;
    let slots: Vec<OnceLock<Result<Vec<R>, E>>> = units.iter().map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    let drain = |worker: usize| loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        let (Some(unit), Some(slot)) = (units.get(index), slots.get(index)) else { return };
        slot.get_or_init(|| serial(worker, &items[unit.clone()]));
    };
    std::thread::scope(|scope| {
        let drain = &drain;
        for worker in 1..=helpers {
            // Without a thread, the other workers do that share.
            if std::thread::Builder::new().spawn_scoped(scope, move || drain(worker)).is_err() {
                break;
            }
        }
        drain(0);
    });
    let mut out = Vec::with_capacity(items.len());
    for (unit, slot) in units.iter().zip(slots) {
        out.extend(slot.into_inner().unwrap_or_else(|| serial(0, &items[unit.clone()]))?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]
        #[test]
        fn results_and_first_error_match_a_serial_loop(
            sizes in prop::collection::vec(prop_oneof![0..300usize, 0..40_000usize], 0..60),
            bad in prop::collection::btree_set(0..200usize, 0..3),
        ) {
            let items: Vec<(usize, usize)> = sizes.iter().copied().enumerate().collect();
            let run = |&(at, size): &(usize, usize)| if bad.contains(&at) { Err(at) } else { Ok(at * 100_000 + size) };
            let serial: Result<Vec<usize>, usize> = items.iter().map(run).collect();
            let found = map_ordered(&items, |item| item.1, |worker, item| {
                assert!(worker < MAX_WORKERS);
                run(item)
            });
            prop_assert_eq!(found, serial);
            let units = units(&sizes);
            prop_assert!(units.iter().cloned().flatten().eq(0..sizes.len()));
        }
    }

    #[test]
    fn a_short_prompt_or_a_single_item_stays_on_the_calling_thread() {
        let here = std::thread::current().id();
        for (count, size) in [(64, MIN_TOTAL_BYTES / 64 - 1), (1, 1 << 20)] {
            let ids = map_ordered(&vec![0u8; count], |_| size, |_, _| Ok::<_, ()>(std::thread::current().id()));
            assert!(ids.unwrap().iter().all(|id| *id == here));
        }
    }
}
