//! The checkpoint reads of main() at start: server/hy4_format.py (is_k4mc, config_path, is_hy4, generation_defaults),
//! server/qwen4_format.py (is_qwen4 and the vendor sampling), and the start facts of server/vision.py (tower_fault, the
//! family pixel limits, the request limits). Pure file reads, so the native and the RPC start use the same code.
//!
//! Each model family has one module with its constants, its detection and its config parser. json.rs has the reads and
//! the field checks that they share. Callers use the names of this module, not the names of the family modules.
//!
//! The vision facts duplicate a few constants of server/vision.py: crate::vision (m2-vision) owns the full port, and
//! the merge replaces this module's vision part with it.
mod deepseekv41;
mod generation;
mod glm5next;
mod hy4;
mod hy4flash;
mod inkling2;
mod json;
mod muse_glimmer;
mod qwen4;
mod qwen4_dense;
mod vision;

pub use self::deepseekv41::*;
pub use self::generation::*;
pub use self::glm5next::*;
pub use self::hy4::*;
pub(super) use self::hy4flash::*;
pub use self::inkling2::*;
pub use self::json::PyError;
pub use self::muse_glimmer::*;
pub use self::qwen4::*;
pub use self::qwen4_dense::*;
pub use self::vision::*;

#[cfg(test)]
mod golden_tests;
#[cfg(test)]
mod tests;
