//! Runtime routing geometry, resolved before the CLI installs engine environment overrides.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MoePack {
    pub native_fp8: bool,
    pub mtp_fp8: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MoeFit {
    pub top_k: Option<i64>,
    pub prefill: Option<i64>,
    pub dflash: bool,
    pub pack: MoePack,
}

impl MoeFit {
    pub fn resolve(cli: Option<i64>, prefill: Option<i64>, dflash: bool) -> Self {
        let env = std::env::var("CRUCIBLE_MOE_TOP_K").ok();
        Self { top_k: routing_k(cli, env.as_deref()), prefill, dflash, ..Self::default() }
    }

    pub fn stage_bytes(self, qwen4: bool) -> u64 {
        self.top_k.map_or(0, |k| {
            super::stage_fit::extra_bytes(qwen4, self.prefill, k, self.pack.native_fp8, self.pack.mtp_fp8)
        })
    }

    // Inkling2GpuSession reserves one shared target pool. DFlash can verify eight slots in one pass.
    pub fn inkling_workspace(self, slots: i64, exact: bool) -> u64 {
        let k = self.top_k.unwrap_or(8) as u64;
        let logit_rows = 17 * if self.dflash { slots.clamp(1, 8) as u64 } else { 1 };
        let requested = self.prefill.unwrap_or(if exact { 256 } else { 2048 }).clamp(0, 4096) as u64;
        let rows = if k == 8 { requested } else { requested.min(16_384 / k) }.max(logit_rows);
        inkling_pool(rows, logit_rows, k)
    }
}

fn routing_k(cli: Option<i64>, env: Option<&str>) -> Option<i64> {
    // Invalid values are rejected by the CLI or plugin. Never use them in allocation arithmetic.
    cli.or_else(|| env.filter(|s| s.bytes().all(|c| c.is_ascii_digit()))?.parse().ok()).filter(|k| (1..=32).contains(k))
}

// PlanInkling2WorkspaceBytes, for the Mini geometry accepted by formats::inkling2_config.
fn inkling_pool(r: u64, logits: u64, k: u64) -> u64 {
    const D: u64 = 2304;
    const INTER: u64 = 1152;
    const VOCAB: u64 = 201_088;
    const Q: u64 = 24 * 128;
    const KV: u64 = 8 * 128;
    const GATE_STRIDE: u64 = (D + 64 + 2).next_multiple_of(4);
    let span = |bytes: u64| bytes.next_multiple_of(256);
    let floats = |width: u64| span(r * width * 4);
    let routes = r * k;
    // Four hidden rows, four blocks, one pre-loop block, one previous block and the message MLP.
    let hidden = 7 * floats(D) + floats(4 * D) + floats(3 * GATE_STRIDE);
    let attention = 5 * floats(D) + 3 * floats(Q) + 4 * floats(KV) + floats(24 * 16) + floats(24 * 1024) + floats(24);
    // One three-int ExpertGroup and two int indices per grouped route.
    let experts = floats(D)
        + 2 * floats(k)
        + span(routes.min(16_384) * 20)
        + floats(k * 2 * INTER)
        + floats(k * INTER)
        + floats(k * D);
    let head = span(logits * VOCAB * 4) + span(r.min(8) * VOCAB * 2) + span(r.min(8) * VOCAB * 4);
    span(r * 4) + hidden + attention + experts + head
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_workspace_uses_the_effective_prefill_and_verify_rows() {
        let run = MoeFit::default();
        assert_eq!(run.inkling_workspace(4, false), 1_094_159_872);
        assert_eq!(run.inkling_workspace(4, true), 157_180_416);
        let dflash = MoeFit { dflash: true, ..run };
        assert_eq!(dflash.inkling_workspace(8, true), 157_180_416 + 119 * 201_088 * 4);
        assert_eq!(dflash.inkling_workspace(9, true), dflash.inkling_workspace(8, true));
    }

    #[test]
    fn cli_precedes_environment_and_invalid_values_do_not_size_buffers() {
        assert_eq!(routing_k(Some(4), Some("16")), Some(4));
        assert_eq!(routing_k(None, Some("016")), Some(16));
        for raw in ["", " 8", "+8", "0", "33", "9223372036854775808"] {
            assert_eq!(routing_k(None, Some(raw)), None);
        }
    }
}
