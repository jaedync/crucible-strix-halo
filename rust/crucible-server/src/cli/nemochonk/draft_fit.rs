//! NemoChonk DFlash2. Bound both the packed model and its temporary host copy.
use super::{DFlashBudget, MAX_STREAMS, MIB};

const D: u64 = 3072;
const VOCAB: u64 = 262_144;

pub(super) struct Geometry {
    pub layers: u64,
    pub head_dim: u64,
    pub q: u64,
    pub kv: u64,
    pub inter: u64,
    pub block: u64,
    pub rank: u64,
    pub kernel: u64,
    pub conv: u64,
    pub feature: u64,
}

impl Geometry {
    // GpuRuntime::Init sizes each pass for all 16 slots. The block, taps and projection
    // dimensions have already passed the engine's integer bounds in inspect_dflash.
    fn workspace(&self, exact: bool) -> u64 {
        let prompt = if exact { 256 } else { 16_384 };
        let wide_gdp = 32 * (16 * 24 * 64 * 128 + 18 * 16_896) * 4;
        let taps = 2 * (prompt + 32) * self.feature;
        let commit = 64 * 4 * (self.feature + D + 2 * self.kv);
        let n = MAX_STREAMS as u64 * self.block;
        let rows = n * (22 * D + 8 * (self.conv + self.q + self.kv) + 12 * self.inter);
        let panel = 2 * n.max(64) * self.feature.max(D).max(self.q).max(self.inter);
        // 200 chunks plus the final candidates. Allow full logits for the Q8 readout.
        let selection = n * (8 * 201 * 32 + 4 * self.rank) + 4 * self.block * VOCAB;
        let descriptors = 8192;
        wide_gdp + taps + commit + rows + panel + selection + descriptors
    }

    pub fn budget(&self, ring: u64, file_bytes: u64, exact: bool) -> DFlashBudget {
        let workspace = self.workspace(exact);
        let projections =
            self.feature + self.rank + self.layers * (2 * (self.conv + self.q + self.kv) + 3 * self.inter);
        let norms = 2 * D + 2 * self.layers * (D + self.head_dim);
        let codebooks_and_bases = 2 * VOCAB * self.rank + 4 * self.layers * self.kernel * D;
        // Dense matrices expand to FP32 on the host. BF16 bounds all supported device modes.
        let floats = projections * D + norms;
        let dense = 2 * (floats + codebooks_and_bases);
        let host = 4 * floats + 2 * codebooks_and_bases;
        let fused = self.feature.max(self.rank).max(self.conv).max(self.q + 2 * self.kv).max(2 * self.inter);
        // The fused host tensor, BF16 conversion and device staging precede the workspace.
        let scratch = (8 * D * fused + 4).max(workspace + ring);
        let weights = dense.min(file_bytes);
        let expanded = host.min(file_bytes.saturating_mul(2));
        DFlashBudget {
            weights_bytes: weights,
            kv_bytes_per_slot: ring,
            workspace_bytes: workspace,
            load_bytes: expanded + weights + scratch,
        }
    }
}

impl DFlashBudget {
    pub(super) fn snapshot_bytes(self) -> u64 {
        // RememberDFlashSnap copies one more ring before enforcing both retention limits.
        (16 * self.kv_bytes_per_slot).min(192 * MIB) + self.kv_bytes_per_slot.min(84 * MIB)
    }
}
