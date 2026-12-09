//! server/memory_fit.py, the start side: the fit line, the sessions line, and the holder scan of
//! tools/crucible_cli/memfit.py (memory_holders, which memory_holders_now calls).

/// HOLDERS_SHOWN
pub const HOLDERS_SHOWN: usize = 3;

/// MemoryFit (the engine's fit object after parse_fit).
#[derive(Clone, Debug, PartialEq)]
pub struct MemoryFit {
    pub step: String,
    pub requested_streams: i64,
    pub requested_context: i64,
    pub requested_cache_mib: i64,
    pub streams: i64,
    pub context: i64,
    pub cache_mib: i64,
    pub free_bytes: i64,
    pub need_bytes: i64,
}

/// MemoryHolder: a process and the memory that it holds (rss and gtt may be floats in a test stand-in).
#[derive(Clone, Debug, PartialEq)]
pub struct Holder {
    pub pid: String,
    pub name: String,
    pub rss: f64,
    pub gtt: f64,
}

/// f"{n:,}"
pub fn commas(n: i64) -> String {
    let digits = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 {
        format!("-{out}")
    } else {
        out
    }
}

fn layout(streams: i64, context: i64, cache_mib: i64) -> String {
    let text = format!("{streams} {} of {} tokens", if streams == 1 { "session" } else { "sessions" }, commas(context));
    if cache_mib != 0 {
        format!("{text} with a {} MiB conversation cache", commas(cache_mib))
    } else {
        text
    }
}

fn gib(value: i64) -> String {
    format!("{:.1} GiB", value as f64 / (1u64 << 30) as f64)
}

/// fit_line: one line: the requested layout and why it does not fit, the started layout, the holders and the
/// choices. \`holders\` is None when the scan is not available.
pub fn fit_line(fit: &MemoryFit, holders: Option<&[Holder]>) -> String {
    let names = match holders {
        None => "not known (the holder scan of tools/crucible_cli is not available)".to_string(),
        Some(list) => list
            .iter()
            .map(|h| format!("PID {} {}: {:.1} GB host, {:.1} GB GPU", h.pid, h.name, h.rss / 1e9, h.gtt / 1e9))
            .collect::<Vec<_>>()
            .join("; "),
    };
    let verb = if fit.requested_streams == 1 { "needs" } else { "need" };
    let names = if names.is_empty() { "no readable process memory values".to_string() } else { names };
    format!(
        "Memory fit: {} {verb} {} free (with the start-time reserve), but only {} is free. Crucible starts {}. Programs \
         that hold the most memory: {names}. Crucible does not stop other programs. For the requested layout, free \
         memory and start again, or use the smaller 3.05 pack. Use --fit off to refuse a layout that does not fit.",
        layout(fit.requested_streams, fit.requested_context, fit.requested_cache_mib),
        gib(fit.need_bytes),
        gib(fit.free_bytes),
        layout(fit.streams, fit.context, fit.cache_mib),
    )
}

/// sessions_line from the backend's slot count (counts()[1] when it is an int), its context (when an int) and its fit.
pub fn sessions_line(sessions: Option<i64>, context: Option<i64>, fit: Option<&MemoryFit>) -> Option<String> {
    let (sessions, context) = (sessions?, context?);
    let mut text = format!("Sessions: {sessions} of {} tokens", commas(context));
    if let Some(f) = fit {
        text += &format!(" (memory fit; {} requested)", f.requested_streams);
    }
    Some(text + ".")
}

/// Current GPU KV cache element width in `engine/model/inkling2/gpu_state.h` (`float* k, v` = FP32 = 4 bytes).
/// Keep aligned with `arena_plan.h::PlanInkling2StateBytes` until Phase 3B converts GPU KV storage to BF16 (`2`).
pub const INKLING2_GPU_KV_ELEM_BYTES: u64 = 4;

/// Parameterized per-stream KV cache + FP32 short-conv (+ optional DSpark MTP KV) byte footprint for Inkling 2 Mini,
/// supporting native contexts up to 1,048,576 tokens. Mirrors `engine/model/inkling2/state.h::TotalStreamBytes` and
/// `engine/model/inkling2/mtp_geometry.h::MtpTotalStreamBytes`.
pub fn inkling2_stream_bytes_with_kv_bytes(
    cfg: &super::formats::Inkling2Config,
    ctx: i64,
    include_mtp: bool,
    kv_elem_bytes: u64,
) -> u64 {
    if ctx <= 0 || kv_elem_bytes == 0 {
        return 0;
    }
    const CONV_ELEM_BYTES: u64 = 4; // FP32 short-conv ring state
    let ctx_u = ctx as u64;
    let kv_dim = (cfg.kv_heads.max(0) as u64).saturating_mul(cfg.head_dim.max(0) as u64);
    let per_slot_tok = 2u64.saturating_mul(kv_dim).saturating_mul(kv_elem_bytes);
    let swa_cap = ctx_u.min(cfg.sliding_window.max(0) as u64);
    let swa_bytes = (cfg.total_sliding_apps.max(0) as u64).saturating_mul(swa_cap).saturating_mul(per_slot_tok);
    let full_bytes = (cfg.total_full_apps.max(0) as u64).saturating_mul(ctx_u).saturating_mul(per_slot_tok);
    let conv_channels = 2u64.saturating_mul(kv_dim).saturating_add(2u64.saturating_mul(cfg.hidden_size.max(0) as u64));
    let conv_bytes = (cfg.logical_apps.max(0) as u64)
        .saturating_mul(conv_channels)
        .saturating_mul(cfg.sconv_kernel.max(0) as u64)
        .saturating_mul(CONV_ELEM_BYTES);
    let mut total = swa_bytes.saturating_add(full_bytes).saturating_add(conv_bytes);
    if include_mtp && cfg.has_mtp {
        let mtp_kv_dim = (cfg.mtp_kv_heads.max(0) as u64).saturating_mul(cfg.mtp_head_dim.max(0) as u64);
        let mtp_tok = 2u64.saturating_mul(mtp_kv_dim).saturating_mul(kv_elem_bytes);
        let mtp_swa = (cfg.mtp_sliding_layers.max(0) as u64)
            .saturating_mul(ctx_u.min(cfg.mtp_sliding_window.max(0) as u64))
            .saturating_mul(mtp_tok);
        let mtp_full = (cfg.mtp_full_layers.max(0) as u64).saturating_mul(ctx_u).saturating_mul(mtp_tok);
        total = total.saturating_add(mtp_swa).saturating_add(mtp_full);
    }
    total
}

/// Exact per-stream KV cache + FP32 short-conv (+ optional DSpark MTP KV) byte footprint matching the live GPU
/// allocator (`INKLING2_GPU_KV_ELEM_BYTES`).
pub fn inkling2_stream_bytes(cfg: &super::formats::Inkling2Config, ctx: i64, include_mtp: bool) -> u64 {
    inkling2_stream_bytes_with_kv_bytes(cfg, ctx, include_mtp, INKLING2_GPU_KV_ELEM_BYTES)
}

/// Check whether an Inkling 2 serving layout with optional split full/short slots fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Inkling2Config,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    let full_bytes =
        (full_streams.max(0) as u64).saturating_mul(inkling2_stream_bytes(cfg, full_ctx, include_mtp));
    let short_bytes =
        (short_streams.max(0) as u64).saturating_mul(inkling2_stream_bytes(cfg, short_ctx, include_mtp));
    let cache_bytes = (cache_mib.max(0) as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(reserve_bytes)
        .saturating_add(full_bytes)
        .saturating_add(short_bytes)
        .saturating_add(cache_bytes);
    if need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Check whether a uniform Inkling 2 serving layout (`streams`, `ctx`, `cache_mib`) fits within `budget_bytes` after
/// `weights_bytes` and `reserve_bytes`. Returns `Ok(need_bytes)` if it fits, or `Err(need_bytes)` if it exceeds budget.
#[allow(clippy::too_many_arguments)]
pub fn inkling2_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Inkling2Config,
    streams: i64,
    ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    inkling2_layout_fits_uma(budget_bytes, weights_bytes, reserve_bytes, cfg, streams, ctx, 0, 0, cache_mib, include_mtp)
}

/// Default GLM-5.3-Flash tight-headroom element widths for 128 GB UMA serving (matches `engine/model/glm5next/arena_plan.h`):
/// - KDA recurrent state `S[64, 128, 128]`: BF16 (`2` bytes -> ~71.3 MB / 68.0 MiB across 34 layers).
/// - MLA latent `c_kv[512]`: FP8 E4M3FN (`1` byte -> 5.5 KiB/tok across 11 layers) + 4 B per-token FP32 scale.
/// - Compressed `kpool=4` DSA indexer keys: BF16 (`2` bytes -> ~176 MiB at 256K across 11 layers).
pub const GLM5NEXT_KDA_STATE_ELEM_BYTES: u64 = 2;
pub const GLM5NEXT_MLA_KV_ELEM_BYTES: u64 = 1;
pub const GLM5NEXT_INDEXER_KEY_ELEM_BYTES: u64 = 2;

/// Exact per-slot runtime state byte footprint for GLM-5.3-Flash (`glm5_next`) at `ctx` tokens.
/// Mirrors `engine/model/glm5next/arena_plan.h::PlanGlm5NextSlotBytes` byte-for-byte.
pub fn glm5next_stream_bytes_with_widths(
    cfg: &super::formats::Glm5NextConfig,
    ctx: i64,
    include_mtp: bool,
    kda_state_elem_bytes: u64,
    mla_kv_elem_bytes: u64,
    indexer_elem_bytes: u64,
) -> u64 {
    if ctx <= 0 || kda_state_elem_bytes == 0 || mla_kv_elem_bytes == 0 || indexer_elem_bytes == 0 {
        return 0;
    }
    let ctx_u = ctx as u64;
    let n_kda = cfg.num_kda_layers.max(0) as u64;
    let n_mla = cfg.num_mla_layers.max(0) as u64;

    // 1. KDA recurrent state [H, D, D] + rolling conv4 ring for Q, K, V (FP32).
    let kda_h = cfg.kda_num_heads.max(0) as u64;
    let kda_d = cfg.kda_head_dim.max(0) as u64;
    let kda_conv_k = cfg.kda_short_conv_kernel.max(0) as u64;
    let kda_state = n_kda
        .saturating_mul(kda_h)
        .saturating_mul(kda_d)
        .saturating_mul(kda_d)
        .saturating_mul(kda_state_elem_bytes);
    let kda_conv = n_kda
        .saturating_mul(3)
        .saturating_mul(kda_h)
        .saturating_mul(kda_d)
        .saturating_mul(kda_conv_k)
        .saturating_mul(4);

    // 2. MLA latent KV cache (NoPE: kv_lora_rank + per-token FP32 scale when FP8).
    let scale_per_tok = if mla_kv_elem_bytes == 1 { 4u64 } else { 0u64 };
    let mla_per_tok_layer = (cfg.kv_lora_rank.max(0) as u64)
        .saturating_mul(mla_kv_elem_bytes)
        .saturating_add(scale_per_tok);
    let mla_kv = n_mla.saturating_mul(ctx_u).saturating_mul(mla_per_tok_layer);

    // 3. DSA kpool=4 compressed Lightning Indexer keys + raw tail ring.
    let kpool = (cfg.index_kpool.max(1)) as u64;
    let idx_dim = cfg.index_head_dim.max(0) as u64;
    let pool_blocks = if cfg.index_kpool_compress { ctx_u.div_ceil(kpool) } else { ctx_u };
    let idx_scale = if indexer_elem_bytes == 1 { 4u64 } else { 0u64 };
    let idx_vec_bytes = idx_dim.saturating_mul(indexer_elem_bytes).saturating_add(idx_scale);
    let idx_layer = pool_blocks
        .saturating_mul(idx_vec_bytes)
        .saturating_add(kpool.saturating_mul(idx_dim).saturating_mul(4));
    let dsa_indexer = n_mla.saturating_mul(idx_layer);

    // 4. Optional 1-layer NextN MTP state (shares DSA indexer when index_share_for_mtp_iteration=true).
    let mtp_bytes = if include_mtp && cfg.num_nextn_predict_layers > 0 {
        let mtp_layers = cfg.num_nextn_predict_layers as u64;
        let mtp_mla = ctx_u.saturating_mul(mla_per_tok_layer);
        let mtp_idx = if cfg.index_share_for_mtp_iteration { 0 } else { idx_layer };
        mtp_layers.saturating_mul(mtp_mla.saturating_add(mtp_idx))
    } else {
        0
    };

    kda_state
        .saturating_add(kda_conv)
        .saturating_add(mla_kv)
        .saturating_add(dsa_indexer)
        .saturating_add(mtp_bytes)
}

/// Exact per-slot byte footprint for GLM-5.3-Flash using default 128 GB UMA tight-headroom storage widths.
pub fn glm5next_stream_bytes(cfg: &super::formats::Glm5NextConfig, ctx: i64, include_mtp: bool) -> u64 {
    glm5next_stream_bytes_with_widths(
        cfg,
        ctx,
        include_mtp,
        GLM5NEXT_KDA_STATE_ELEM_BYTES,
        GLM5NEXT_MLA_KV_ELEM_BYTES,
        GLM5NEXT_INDEXER_KEY_ELEM_BYTES,
    )
}

/// Check whether a GLM-5.3-Flash serving layout with optional split full/short slots fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn glm5next_layout_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Glm5NextConfig,
    full_streams: i64,
    full_ctx: i64,
    short_streams: i64,
    short_ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    let full_bytes =
        (full_streams.max(0) as u64).saturating_mul(glm5next_stream_bytes(cfg, full_ctx, include_mtp));
    let short_bytes =
        (short_streams.max(0) as u64).saturating_mul(glm5next_stream_bytes(cfg, short_ctx, include_mtp));
    let cache_bytes = (cache_mib.max(0) as u64).saturating_mul(1u64 << 20);
    let need = weights_bytes
        .saturating_add(reserve_bytes)
        .saturating_add(full_bytes)
        .saturating_add(short_bytes)
        .saturating_add(cache_bytes);
    if need <= budget_bytes {
        Ok(need)
    } else {
        Err(need)
    }
}

/// Check whether a uniform GLM-5.3-Flash serving layout (`streams`, `ctx`, `cache_mib`) fits within `budget_bytes`.
#[allow(clippy::too_many_arguments)]
pub fn glm5next_fits_uma(
    budget_bytes: u64,
    weights_bytes: u64,
    reserve_bytes: u64,
    cfg: &super::formats::Glm5NextConfig,
    streams: i64,
    ctx: i64,
    cache_mib: i64,
    include_mtp: bool,
) -> Result<u64, u64> {
    glm5next_layout_fits_uma(budget_bytes, weights_bytes, reserve_bytes, cfg, streams, ctx, 0, 0, cache_mib, include_mtp)
}

/// _fields of a "name: value" file.
fn fields(path: &std::path::Path) -> Vec<(String, String)> {
    let Ok(text) = std::fs::read_to_string(path) else { return vec![] };
    text.lines().filter_map(|l| l.split_once(':')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn field<'a>(f: &'a [(String, String)], name: &str) -> Option<&'a str> {
    f.iter().rev().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// _size: "1000 kB" in bytes.
fn size(text: &str) -> i64 {
    let parts: Vec<&str> = text.split_whitespace().collect();
    let factor = match parts.get(1) {
        Some(&"B") | Some(&"bytes") => 1,
        Some(&"kB") | Some(&"KiB") => 1024,
        Some(&"MiB") => 1 << 20,
        Some(&"GiB") => 1 << 30,
        _ => return 0,
    };
    if parts.len() != 2 {
        return 0;
    }
    super::options::to_int(parts[0]).ok().and_then(|a| a.int()).map(|n| n.max(0).saturating_mul(factor)).unwrap_or(0)
}

/// process_name
fn process_name(entry: &std::path::Path) -> String {
    let name =
        std::fs::read_to_string(entry.join("comm")).map(|t| t.trim().to_string()).unwrap_or_else(|_| "unknown".into());
    let name: String = name.chars().filter(|c| !c.is_control()).take(80).collect();
    if name.is_empty() {
        "unknown".into()
    } else {
        name
    }
}

/// memory_holders(host, limit) of tools/crucible_cli/memfit.py, then the exclusion of memory_holders_now.
pub fn memory_holders_now(exclude: &[i64], proc_root: &std::path::Path, uid: u32) -> Vec<Holder> {
    use std::os::unix::fs::MetadataExt;
    let mut found: Vec<(i64, String, i64, i64)> = vec![];
    if let Ok(entries) = std::fs::read_dir(proc_root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.is_empty() || !name.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            let Ok(meta) = std::fs::metadata(entry.path()) else { continue };
            if meta.uid() != uid {
                continue;
            }
            let path = entry.path();
            let rss = size(field(&fields(&path.join("status")), "VmRSS").unwrap_or(""));
            let mut clients: Vec<((String, String), i64)> = vec![];
            if let Ok(fds) = std::fs::read_dir(path.join("fdinfo")) {
                for fd in fds.flatten() {
                    let f = fields(&fd.path());
                    let key = (
                        field(&f, "drm-pdev").unwrap_or("").trim().to_string(),
                        field(&f, "drm-client-id").unwrap_or("unknown").trim().to_string(),
                    );
                    let bytes = size(field(&f, "drm-memory-gtt").unwrap_or(""))
                        .max(size(field(&f, "drm-total-gtt").unwrap_or("")));
                    match clients.iter_mut().find(|(k, _)| *k == key) {
                        Some((_, v)) => *v = (*v).max(bytes),
                        None => clients.push((key, bytes)),
                    }
                }
            }
            let gtt: i64 = clients.iter().map(|(_, v)| v).sum();
            if rss != 0 || gtt != 0 {
                let pid: i64 = name.parse().unwrap_or(0);
                found.push((pid, process_name(&path), rss, gtt));
            }
        }
    }
    found.sort_by_key(|(pid, _, rss, gtt)| (-(*rss.max(gtt)), *pid));
    found.truncate(HOLDERS_SHOWN + exclude.len());
    found
        .into_iter()
        .filter(|(pid, ..)| !exclude.contains(pid))
        .take(HOLDERS_SHOWN)
        .map(|(pid, name, rss, gtt)| Holder { pid: pid.to_string(), name, rss: rss as f64, gtt: gtt as f64 })
        .collect()
}

#[cfg(test)]
mod tests {
    //! Mirrors the helper tests of server/tests/test_memory_fit.py.
    use super::*;
    const GIB: i64 = 1 << 30;

    fn holder(pid: i64, name: &str, rss_gb: f64, gtt_gb: f64) -> Holder {
        Holder { pid: pid.to_string(), name: name.into(), rss: (rss_gb * 1e9).trunc(), gtt: (gtt_gb * 1e9).trunc() }
    }

    fn fit(step: &str, v: [i64; 8]) -> MemoryFit {
        MemoryFit {
            step: step.into(),
            requested_streams: v[0],
            requested_context: v[1],
            requested_cache_mib: v[2],
            streams: v[3],
            context: v[4],
            cache_mib: v[5],
            free_bytes: v[6],
            need_bytes: v[7],
        }
    }

    #[test]
    fn the_fit_line_names_old_and_new_values_the_cause_and_the_holders() {
        let f = fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]);
        let line = fit_line(&f, Some(&[holder(4120, "ollama", 0.4, 31.2), holder(2210, "firefox", 6.1, 0.0)]));
        assert!(!line.contains('\n'));
        assert!(line.starts_with("Memory fit: "));
        assert!(line.contains("4 sessions of 262,144 tokens with a 9,700 MiB conversation cache need 80.0 GiB free"));
        assert!(line.contains("70.0 GiB is free"));
        assert!(line.contains("Crucible starts 3 sessions of 262,144 tokens with a 2,048 MiB conversation cache"));
        assert!(line.contains("PID 4120 ollama: 0.4 GB host, 31.2 GB GPU; PID 2210 firefox: 6.1 GB host, 0.0 GB GPU"));
        assert!(line.contains("Crucible does not stop other programs"));
        assert!(line.contains("3.05 pack") && line.contains("--fit off"));
        let one = fit_line(&fit("context", [1, 262144, 0, 1, 131072, 0, 8 * GIB, 16 * GIB]), Some(&[]));
        assert!(
            one.contains("1 session of 262,144 tokens needs")
                && one.contains("Crucible starts 1 session of 131,072 tokens.")
        );
        assert!(one.contains("no readable process memory values"));
    }

    #[test]
    fn the_holder_scan_leaves_out_the_server_and_its_engine() {
        let root = std::env::temp_dir().join(format!("crs-proc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (pid, name, gtt) in [(10, "crucible", 70_000_000), (11, "python", 0), (12, "ollama", 31_000_000)] {
            let entry = root.join(pid.to_string());
            std::fs::create_dir_all(entry.join("fdinfo")).unwrap();
            std::fs::write(entry.join("comm"), format!("{name}\n")).unwrap();
            std::fs::write(entry.join("status"), "VmRSS:\t1000 kB\n").unwrap();
            std::fs::write(entry.join("fdinfo/5"), format!("drm-client-id:\t{pid}\ndrm-memory-gtt:\t{gtt} KiB\n"))
                .unwrap();
        }
        // SAFETY: getuid has no preconditions.
        let uid = unsafe { libc::getuid() };
        let found = memory_holders_now(&[10, 11], &root, uid);
        assert_eq!(
            found,
            [Holder { pid: "12".into(), name: "ollama".into(), rss: 1024000.0, gtt: 31_000_000.0 * 1024.0 }]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_fit_line_says_when_the_holder_scan_is_not_available() {
        let line = fit_line(&fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]), None);
        assert!(line.contains(
            "Programs that hold the most memory: not known (the holder scan of tools/crucible_cli is not available)"
        ));
    }

    #[test]
    fn the_sessions_line() {
        let f = fit("streams", [4, 262144, 9700, 3, 262144, 2048, 70 * GIB, 80 * GIB]);
        assert_eq!(
            sessions_line(Some(3), Some(262144), Some(&f)).unwrap(),
            "Sessions: 3 of 262,144 tokens (memory fit; 4 requested)."
        );
        assert_eq!(sessions_line(Some(3), None, None), None);
    }
}
