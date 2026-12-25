//! Spaced DSML markup scanner, JSON-schema typed parameter coercion, whole-reply parser,
//! incremental chunk-split-invariant streaming extractor, and `ToolOutput`/`ToolCallStream`
//! (`Flavor::DeepseekV41`) integration.
//!
//! - `markup`: tags, probes and the structural scan. `respell`: tags with small faults.
//! - `values` and `catalog`: typed parameter values, and the names of the offered tools.
//! - `prose`, `reply` and `stream`: the text around a block, the whole-reply parser and the standalone stream parser.
//! - `extent`, `block` and `call_stream`: the block end, the strict block parser and the stream steps of `crate::tools`.
mod block;
mod call_stream;
mod catalog;
mod extent;
mod markup;
mod prose;
mod reply;
pub(crate) mod respell;
mod stream;
mod values;

pub use block::parse_dsml_block;
pub(crate) use block::{parse_marked_block, Ends};
pub(crate) use call_stream::DsmlStreamState;
pub use catalog::DsmlTools;
pub(crate) use extent::{block_extent, block_is_open, starts_marker, Extent, SpelledScan};
pub use markup::{block_tag, hold_block_open, param_close, partial_suffix, InvokeHead, ParamHead, ParamTag, Span};
pub(crate) use markup::{block_tag_at, Markers, Probe};
pub(crate) use prose::DsmlProse;
pub use reply::{parse_dsml_reply, DsmlCall, DsmlReply};
pub use stream::{DeepseekV41Delta, DeepseekV41Finished, DeepseekV41StreamParser};
pub use values::{closed_json, param_value, schema_types, typed_value};
