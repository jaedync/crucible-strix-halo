//! The Python threading and queue objects that the backends use: queue.Queue (bounded) and threading.Event.
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Lock a mutex. A poisoned lock means that another thread panicked while it held it; the data is plain state that
/// stays usable, as in Python where an exception in one thread does not lock the object for the others.
pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn seconds(timeout: f64) -> Duration {
    Duration::from_secs_f64(timeout.clamp(0.0, 1e9))
}

/// queue.Queue(maxsize): a FIFO with an optional bound (0: no bound).
pub struct BoundedQueue<T> {
    items: Mutex<VecDeque<T>>,
    maxsize: usize,
    not_empty: Condvar,
    not_full: Condvar,
}

impl<T> BoundedQueue<T> {
    pub fn new(maxsize: usize) -> Self {
        BoundedQueue {
            items: Mutex::new(VecDeque::new()),
            maxsize,
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    /// queue.maxsize
    pub fn maxsize(&self) -> usize {
        self.maxsize
    }

    /// queue.qsize()
    pub fn qsize(&self) -> usize {
        lock(&self.items).len()
    }

    /// queue.empty()
    pub fn is_empty(&self) -> bool {
        self.qsize() == 0
    }

    /// queue.full()
    pub fn full(&self) -> bool {
        self.maxsize > 0 && self.qsize() >= self.maxsize
    }

    /// queue.put_nowait(item): Err(item) when full (queue.Full).
    pub fn put_nowait(&self, item: T) -> Result<(), T> {
        let mut items = lock(&self.items);
        if self.maxsize > 0 && items.len() >= self.maxsize {
            return Err(item);
        }
        items.push_back(item);
        drop(items);
        self.not_empty.notify_one();
        Ok(())
    }

    /// queue.put(item, timeout=...): Err(item) when the queue stays full for the timeout (queue.Full).
    pub fn put_timeout(&self, item: T, timeout: f64) -> Result<(), T> {
        let deadline = Instant::now() + seconds(timeout);
        let mut items = lock(&self.items);
        while self.maxsize > 0 && items.len() >= self.maxsize {
            let now = Instant::now();
            if now >= deadline {
                return Err(item);
            }
            items = self.not_full.wait_timeout(items, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        items.push_back(item);
        drop(items);
        self.not_empty.notify_one();
        Ok(())
    }

    /// queue.get_nowait(): None when empty (queue.Empty).
    pub fn get_nowait(&self) -> Option<T> {
        let item = lock(&self.items).pop_front();
        if item.is_some() {
            self.not_full.notify_one();
        }
        item
    }

    /// queue.get(timeout=...): None when no item came in time (queue.Empty).
    pub fn get_timeout(&self, timeout: f64) -> Option<T> {
        let deadline = Instant::now() + seconds(timeout);
        let mut items = lock(&self.items);
        loop {
            if let Some(item) = items.pop_front() {
                drop(items);
                self.not_full.notify_one();
                return Some(item);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            items = self.not_empty.wait_timeout(items, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Remove every item (the drain loops of get_nowait until queue.Empty).
    pub fn drain(&self) -> Vec<T> {
        let items: Vec<T> = lock(&self.items).drain(..).collect();
        self.not_full.notify_all();
        items
    }

    /// Run f on the items under the queue lock (Python reads such as any(job is follow for job in queue)).
    pub fn with_items<R>(&self, f: impl FnOnce(&mut VecDeque<T>) -> R) -> R {
        let r = f(&mut lock(&self.items));
        self.not_full.notify_all();
        r
    }
}

/// threading.Event
#[derive(Default)]
pub struct Event {
    flag: Mutex<bool>,
    changed: Condvar,
}

impl Event {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&self) {
        *lock(&self.flag) = true;
        self.changed.notify_all();
    }

    pub fn clear(&self) {
        *lock(&self.flag) = false;
    }

    pub fn is_set(&self) -> bool {
        *lock(&self.flag)
    }

    /// event.wait(timeout): the flag at the end.
    pub fn wait(&self, timeout: f64) -> bool {
        let deadline = Instant::now() + seconds(timeout);
        let mut flag = lock(&self.flag);
        while !*flag {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            flag = self.changed.wait_timeout(flag, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_queue_is_a_python_queue() {
        let q = BoundedQueue::new(2);
        assert!(q.put_nowait(1).is_ok() && q.put_nowait(2).is_ok());
        assert_eq!(q.put_nowait(3), Err(3));
        assert!(q.full());
        assert_eq!(q.put_timeout(3, 0.01), Err(3));
        assert_eq!(q.get_timeout(0.01), Some(1));
        assert_eq!(q.get_nowait(), Some(2));
        assert_eq!(q.get_timeout(0.01), None);
        let e = Event::new();
        assert!(!e.wait(0.01));
        e.set();
        assert!(e.wait(10.0) && e.is_set());
    }
}
