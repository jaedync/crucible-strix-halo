//! Inkling and Muse share one BF16 pool. Charge each lane only for private state.
use super::{formats, memory_fit, CheckpointFootprint, MoeFit, UmaDefaults, BYTES_PER_MIB};
use crate::cli::{moe_fit, muse_fit};

impl CheckpointFootprint {
    pub(in crate::cli) fn bf16_max_context(&self) -> Option<i64> {
        self.inkling2_config.as_ref().map(|cfg| cfg.max_position_embeddings)
            .or_else(|| self.muse_glimmer_config.as_ref().map(|cfg| cfg.max_position_embeddings))
    }
}

impl UmaDefaults {
    pub(in crate::cli) fn bf16_fit(
        &self,
        budget: u64,
        fp: &CheckpointFootprint,
        moe: MoeFit,
        run: memory_fit::GlmRun,
    ) -> Result<u64, u64> {
        if let Some(cfg) = &fp.inkling2_config {
            self.inkling_fit(budget, fp, cfg, moe, run.exact)
        } else if let Some(cfg) = &fp.muse_glimmer_config {
            self.muse_fit(budget, fp.weights_bytes, cfg, moe, run)
        } else {
            Err(u64::MAX)
        }
    }

    fn bf16_layout(&self, moe: MoeFit) -> memory_fit::Bf16Layout {
        memory_fit::Bf16Layout {
            full: (self.streams - self.short_streams, self.ctx),
            short: (self.short_streams, self.short_ctx),
            min_segments: moe.kv_min_segments,
            serial: moe.serial,
        }
    }

    pub(in crate::cli) fn muse_fit(
        &self,
        budget: u64,
        weights: u64,
        cfg: &formats::MuseGlimmerConfig,
        moe: MoeFit,
        run: memory_fit::GlmRun,
    ) -> Result<u64, u64> {
        let plan = muse_fit::Layout {
            kv: self.bf16_layout(moe), cache_mib: self.conversation_cache_mib,
            prefill_rows: moe.prefill.unwrap_or(0), draft: moe.muse_draft(), exact: run.exact, vision: run.vision,
        };
        let reserve = u64::try_from(self.host_reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
        plan.fits(budget, weights, reserve, cfg)
    }

    // DFlash replaces the MTP cache. Price its own buffers at the actual batch width
    // for the default ladder, explicit options, and the final server layout.
    pub(in crate::cli) fn inkling_fit(
        &self,
        budget: u64,
        fp: &CheckpointFootprint,
        cfg: &formats::Inkling2Config,
        moe: MoeFit,
        exact: bool,
    ) -> Result<u64, u64> {
        let mtp = cfg.has_mtp && !moe.dflash;
        let draft = if mtp {
            moe_fit::INKLING_MTP_EXPANSION + moe.inkling_mtp_bytes(exact)
        } else {
            moe.inkling_draft_bytes(self.streams, exact)
        };
        let weights = fp.weights_bytes.saturating_add(draft);
        let reserve = u64::try_from(self.host_reserve_mib).unwrap_or(0).saturating_mul(BYTES_PER_MIB);
        let load = fp.weights_bytes.saturating_add(reserve).saturating_add(moe.inkling_upload_bytes(mtp));
        let cache = (self.conversation_cache_mib.max(0) as u64).saturating_mul(BYTES_PER_MIB);
        let session = weights.saturating_add(reserve)
            .saturating_add(fp.head_screen_bytes)
            .saturating_add(moe.inkling_workspace(self.streams, exact))
            .saturating_add(self.bf16_layout(moe).inkling(cfg, mtp))
            .saturating_add(cache);
        let need = session.max(load);
        if need < u64::MAX && need <= budget { Ok(need) } else { Err(need) }
    }
}
