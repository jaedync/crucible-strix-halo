//! Additional engine allocations that depend on the selected QSA layout.
use super::{CheckpointFootprint, MoeFit, QsaLayout, BYTES_PER_MIB, QWEN_VISION_SCRATCH_BYTES};
use crate::cli::stage_fit::launch_room;

pub(in crate::cli) fn cache_bytes(mib: i64, paged: bool) -> u64 {
    // batched_serve.h gives the shared checkpoint store 2 GiB even with a zero host cache.
    let effective = if paged && mib == 0 { 2048 } else { mib.max(0) };
    (effective as u64).saturating_mul(BYTES_PER_MIB)
}

/// The CLI calls LoadDFlash2 with quantization enabled and the default Q4 body.
/// qwen4_dflash2.h keeps the codebooks in BF16 and adds a half scale per 64 packed weights.
fn draft_bytes(streams: u64, room: u64) -> u64 {
    const BF16_TABLES: u64 = 254_495_232;
    const CONTEXT_Q8: u64 = 26_738_688 * 33 / 32;
    const BODY_Q4: u64 = 241_172_480 * 17 / 32;
    const WORK_ARENA: u64 = 8_304_128;
    const RING: u64 = 5 * 2048 * 256 * 4;
    const UPLOAD: u64 = 2048 * 10_240 * 2;
    // Load calls EnsureAuxCapacity(256) before the first bulk launch, even at --prefill 0.
    let taps = room.max(256) * 10_240 * 4;
    let live = (WORK_ARENA + taps).saturating_add(streams.saturating_mul(RING));
    (BF16_TABLES + CONTEXT_Q8 + BODY_Q4).saturating_add(live.max(UPLOAD))
}

impl QsaLayout {
    pub(super) fn auxiliary(self, fp: &CheckpointFootprint, moe: MoeFit, hidden: u64) -> u64 {
        let draft = moe.dflash && fp.family.caps().supports_dflash && fp.family.is_qwen4();
        if !self.vision && !draft && moe.lora.is_none() {
            return 0;
        }
        let streams = self.streams.max(1) as u64;
        let room = launch_room(moe.prefill);
        let lora = moe.lora.map_or(0, |fit| fit.lora_estimate_bytes(moe.pack.native_fp8, room));
        let bytes = if draft { lora.saturating_add(draft_bytes(streams, room)) } else { lora };
        if !self.vision {
            return bytes;
        }
        // VisionSlotBytes: up to two images can cross the launch boundaries. Serial serve
        // binds the entire prompt. The four mRoPE indices are live for the slot capacity.
        let slot = |capacity: u64| {
            let rows = if moe.serial { capacity } else { capacity.min(room.max(8) + 2 * 4095) };
            (72 * BYTES_PER_MIB)
                .saturating_add(rows.saturating_mul(2 * hidden))
                .saturating_add(capacity.saturating_mul(16))
        };
        let short = self.short_streams.clamp(0, self.streams.max(1)) as u64;
        let sc = self.short_ctx.max(0) as u64 + crate::sched::batch::PASS_ROWS as u64;
        bytes
            .saturating_add(QWEN_VISION_SCRATCH_BYTES)
            .saturating_add((streams - short).saturating_mul(slot(self.ctx.max(1) as u64)))
            .saturating_add(short.saturating_mul(slot(sc)))
    }
}

pub(super) fn hidden_size(fp: &CheckpointFootprint) -> u64 {
    if fp.family.is_qwen4() {
        2048
    } else {
        2560
    }
}
