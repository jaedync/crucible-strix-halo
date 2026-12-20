//! The timing and size constants of server/http.py that the Python tests patch (patch.object(http, NAME, value)).
//!
//! The product server keeps the defaults. Only the test seam (rpc.rs, --test-rpc) sets them: the parity adapter reads
//! the current module values before each request and sends them, so a patched constant applies to the Rust server too.
use crucible_chat::{Dict, Value};
use std::sync::RwLock;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tunables {
    pub poll_seconds: f64,
    pub keepalive_seconds: f64,
    pub first_event_seconds: f64,
    pub next_event_seconds: f64,
    pub max_connections: usize,
    pub read_deadline_seconds: f64,
    pub head_deadline_seconds: f64,
    pub unkeyed_per_address: usize,
    pub unkeyed_room_wait_seconds: f64,
    pub unkeyed_grace_seconds: f64,
    pub watch_seconds: f64,
}

pub const DEFAULT: Tunables = Tunables {
    poll_seconds: 0.25,
    keepalive_seconds: 10.0,
    first_event_seconds: 3600.0,
    next_event_seconds: 360.0,
    max_connections: 256,
    read_deadline_seconds: 60.0,
    head_deadline_seconds: 10.0,
    unkeyed_per_address: 16,
    unkeyed_room_wait_seconds: 0.25,
    unkeyed_grace_seconds: 2.0,
    watch_seconds: 1.0,
};

static CURRENT: RwLock<Tunables> = RwLock::new(DEFAULT);

pub fn get() -> Tunables {
    *CURRENT.read().unwrap_or_else(|e| e.into_inner())
}

/// The http.py names and values that the test process sent. An unknown name or a value of the wrong type is an error.
pub fn apply(values: &Dict) -> Result<(), String> {
    let mut current = CURRENT.write().unwrap_or_else(|e| e.into_inner());
    *current = patched(*current, values)?;
    Ok(())
}

fn patched(mut t: Tunables, values: &Dict) -> Result<Tunables, String> {
    for (name, value) in values {
        let seconds = || {
            // The listener converts these values to Duration before sleeping.
            let seconds = match value {
                Value::Int(i) => *i as f64,
                Value::Float(f) => *f,
                _ => return Err(format!("{name}: a number")),
            };
            std::time::Duration::try_from_secs_f64(seconds)
                .map(|_| seconds)
                .map_err(|_| format!("{name}: expected a nonnegative duration"))
        };
        let count = || match value {
            Value::Int(i) if *i >= 0 => Ok(*i as usize),
            _ => Err(format!("{name}: a count")),
        };
        match name.as_str() {
            "POLL_SECONDS" => t.poll_seconds = seconds()?,
            "KEEPALIVE_SECONDS" => t.keepalive_seconds = seconds()?,
            "FIRST_EVENT_SECONDS" => t.first_event_seconds = seconds()?,
            "NEXT_EVENT_SECONDS" => t.next_event_seconds = seconds()?,
            "MAX_CONNECTIONS" => t.max_connections = count()?,
            "READ_DEADLINE_SECONDS" => t.read_deadline_seconds = seconds()?,
            "HEAD_DEADLINE_SECONDS" => t.head_deadline_seconds = seconds()?,
            "UNKEYED_PER_ADDRESS" => t.unkeyed_per_address = count()?,
            "UNKEYED_ROOM_WAIT_SECONDS" => t.unkeyed_room_wait_seconds = seconds()?,
            "UNKEYED_GRACE_SECONDS" => t.unkeyed_grace_seconds = seconds()?,
            "WATCH_SECONDS" => t.watch_seconds = seconds()?,
            other => return Err(format!("the tunable {other} is not mapped")),
        }
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        fn duration_patches_are_bounded(
            bits in any::<u64>(),
            key in prop::sample::select(&[
                "POLL_SECONDS", "KEEPALIVE_SECONDS", "FIRST_EVENT_SECONDS", "NEXT_EVENT_SECONDS", "WATCH_SECONDS",
                "READ_DEADLINE_SECONDS", "HEAD_DEADLINE_SECONDS", "UNKEYED_ROOM_WAIT_SECONDS", "UNKEYED_GRACE_SECONDS",
            ]),
        ) {
            let seconds = f64::from_bits(bits);
            let values = crate::dict! {key => seconds};
            prop_assert_eq!(patched(DEFAULT, &values).is_ok(), (0.0..2.0_f64.powi(64)).contains(&seconds));
        }

        #[test]
        fn patches_preserve_unrelated_fields(n in -10i64..1024, a in 0.0..1.0, b in 1.0..100.0) {
            let first = patched(DEFAULT, &crate::dict! {"POLL_SECONDS" => a, "UNKEYED_PER_ADDRESS" => 4}).unwrap();
            let second = patched(first, &crate::dict! {"POLL_SECONDS" => b, "MAX_CONNECTIONS" => n});
            if n < 0 {
                prop_assert!(second.is_err());
            } else {
                prop_assert_eq!(
                    second.unwrap(),
                    Tunables { poll_seconds: b, max_connections: n as usize, unkeyed_per_address: 4, ..DEFAULT }
                );
            }
        }
    }

    #[test]
    fn defaults_are_the_python_constants() {
        assert_eq!(DEFAULT.poll_seconds, 0.25);
        assert_eq!(DEFAULT.keepalive_seconds, 10.0);
        assert_eq!(DEFAULT.first_event_seconds, 3600.0);
        assert_eq!(DEFAULT.next_event_seconds, 360.0);
        assert_eq!(DEFAULT.max_connections, 256);
        assert_eq!(DEFAULT.read_deadline_seconds, 60.0);
        assert_eq!(DEFAULT.head_deadline_seconds, 10.0);
    }

    #[test]
    fn unknown_names_are_refused() {
        let mut d = Dict::new();
        d.insert("NO_SUCH".into(), Value::Int(1));
        assert!(apply(&d).is_err());
        let mut d = Dict::new();
        d.insert("MAX_CONNECTIONS".into(), Value::Float(1.5));
        assert!(apply(&d).is_err());
    }

    #[test]
    fn invalid_seconds_do_not_change_tunables() {
        let before = get();
        for invalid in [
            Value::Int(-1),
            Value::Float(-0.5),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::Float(f64::MAX),
        ] {
            let patch = crate::dict! {"MAX_CONNECTIONS" => 12, "WATCH_SECONDS" => invalid};
            assert!(apply(&patch).is_err());
            assert_eq!(get(), before);
        }
    }
}
