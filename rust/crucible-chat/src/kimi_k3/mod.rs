//! Segmented XTML for the K3 and K3.1 Pro reference profiles. The caller supplies
//! the vocabulary metadata. There is no model selection or server registration here.
mod arguments;
mod channels;
mod delta;
mod history;
mod parser;
mod profile;
mod render;
mod tags;

pub use delta::{Call, Delta, Output};
pub use parser::{parse, Parser};
pub use profile::{Profile, Tokenizer, Version};
pub use render::{render, MediaSource, Options, Prompt};

use crate::tools::{output, schema};
use crate::{pyjson, Error, Result, Value};

/// Bump this when the same request can produce different prompt IDs.
pub const RENDERER_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// The output includes its own channel openers.
    Idle,
    Think,
    Response,
}

fn json_type(value: &Value) -> &'static str {
    match schema::category(value) {
        "integer" => "number",
        kind => kind,
    }
}

// A replacement character could make distinct keys equal. Reject lone surrogates
// instead of altering the arguments before schema validation.
fn strict_value(raw: &str) -> Result<Value> {
    let options = pyjson::LoadOptions { replace_surrogates: false, ..output::strict_json() };
    let value = pyjson::loads_with_limits(raw, options, crate::fs_bounded::CONFIG_JSON_LIMITS)
        .map_err(|_| Error::Value("Invalid JSON argument".into()))?;
    schema::json_value(&value, false, 0).map_err(|e| Error::Value(e.to_string()))?;
    Ok(value)
}
