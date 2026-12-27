//! The engine backends of server/: the batch scheduler (server/batch_backend.py, server/batch_scheduler.py), the
//! shared engine process and job code (server/backend.py), the memory fit (server/memory_fit.py) and the prefix marks
//! (server/prefix_marks.py). Each item keeps the name of its Python original in its docs.
//!
//! The engine is reached through the EngineLink trait (link.rs): a subprocess that speaks batch-v1 over its stdin and
//! stdout, and later the in-process serve-line C ABI. Every engine call runs on the one worker thread.
pub mod admission;
mod append;
pub mod backend;
pub mod batch;
pub mod batch_backend;
pub mod clock;
pub mod constraint;
pub mod digest;
pub mod engine_messages;
pub(crate) mod engine_wait;
pub mod error;
pub mod family_policy;
mod fork;
pub mod job;
pub mod lines;
pub mod link;
pub mod memory_fit;
pub mod payload;
pub mod pd;
mod prefill_adapt;
mod prefix_admission;
pub mod prefix_marks;
pub mod scheduler;
pub mod serial;
pub mod slot_lru;
pub mod sync;

#[cfg(test)]
mod batch_tests;
#[cfg(test)]
mod drafts_tests;
#[cfg(test)]
mod fake_tests;
#[cfg(test)]
mod fork_tests;
#[cfg(test)]
mod lines_tests;
#[cfg(test)]
mod more_tests;
#[cfg(test)]
mod muse_accounting_tests;
#[cfg(test)]
mod paths_tests;
#[cfg(test)]
mod payload_tests;
#[cfg(test)]
mod prop_tests;
#[cfg(test)]
mod regress_tests;
#[cfg(test)]
mod request_id_tests;
#[cfg(test)]
mod serial_tests;
#[cfg(test)]
mod stamp_tests;
#[cfg(test)]
mod start_fuzz_tests;
#[cfg(test)]
mod statedisk_tests;
#[cfg(test)]
pub mod testkit;
#[cfg(test)]
mod watch_tests;
