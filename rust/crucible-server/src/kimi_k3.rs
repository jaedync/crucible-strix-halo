//! Descriptor, tensor inventory and byte planner for the text model of Kimi K3 and Kimi K3.1.
//!
//! The formulas are those of the C++ planner in `engine/model/kimi_k3/`, and `tests/kimi_k3/cpp_parity.rs` compares the
//! two. This module stands alone: no family entry, command, server route or plugin uses it, so a checkpoint of this
//! family is not a supported model.
pub mod byte_plan;
pub mod checked_bytes;
pub mod config;
pub mod geometry;
pub mod inventory;
mod json;
mod json_fields;

/// Why a configuration, an inventory or a plan was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The text is not JSON, an object lists a key twice, or a number is out of range.
    Json(String),
    /// A value, a name or a combination is not supported.
    Invalid(String),
    /// A count does not fit in 64 bits.
    Overflow,
}

impl Error {
    fn invalid(part: &str, why: impl std::fmt::Display) -> Self {
        Self::Invalid(format!("kimi_k3 {part}: {why}"))
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Json(why) => write!(f, "kimi_k3 config: {why}"),
            Self::Invalid(why) => f.write_str(why),
            Self::Overflow => f.write_str("kimi_k3: a count does not fit in 64 bits"),
        }
    }
}

impl std::error::Error for Error {}
