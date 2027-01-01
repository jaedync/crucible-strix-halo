//! The Crucible HTTP server (server/ in Python) in Rust, for the unified binary of Pillar 2 (milestone M2).
//!
//! The Python server is the reference. Each module keeps the name of its Python original in its docs, and the
//! Python HTTP test suite runs against this binary through the adapter in server/tests/rust_parity.
// ApiError carries the full error reply (message, param, code, counts, headers). Errors end a request, so the
// size of the Err variant costs nothing on the token path, and a Box on every early return adds noise only.
#![allow(clippy::result_large_err)]

pub mod ablation;
pub mod active_requests;
pub mod anthropic;
pub mod api;
mod canon;
pub mod cli;
pub mod conn;
pub mod draft_capture;
pub mod error;
pub mod handler;
pub mod hosts;
pub mod identity;
pub mod kimi_k3;
pub mod lenient;
pub mod listener;
pub mod looped;
pub mod messages_api;
pub mod metrics;
pub mod metrics_batch;
pub mod metrics_draft;
pub mod metrics_engine;
pub mod metrics_load;
pub mod metrics_prom;
pub mod metrics_py;
pub mod metrics_turn;
mod modifiers;
pub mod pro;
pub mod pyval;
pub mod request;
pub mod response;
pub mod responses_api;
pub mod responses_strict;
pub mod rope;
pub mod rpc;
pub mod sched;
pub mod service;
pub mod stop;
pub mod structured;
pub mod surrogate_body;
#[cfg(test)]
mod testkit;
pub mod thinking_loop;
pub mod tool_loop;
pub mod timings;
pub mod tool_requests;
pub mod tool_tail;
pub mod traits;
pub mod tunables;
pub mod validation;
pub mod version;
pub mod vision;
pub mod vision_input;
pub mod wire;

pub use crucible_chat::{Dict, Value};
