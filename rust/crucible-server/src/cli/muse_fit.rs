//! Muse-Glimmer device arenas. Keep layout selection and final startup on the same estimate.
use super::formats::MuseGlimmerConfig;
use super::mtp_fetch::read_safetensors_header;
use super::uma_fit::for_each_shard;
use crucible_chat::{pyjson, Value};
use std::path::Path;

pub(super) fn validate_prefill(rows: Option<i64>) -> Result<(), String> {
    // Invalid engine options must not turn into an overflow-sized memory estimate.
    if rows.is_some_and(|n| !(0..=2048).contains(&n)) {
        return Err("Muse-Glimmer requires --prefill in 0..2048.".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Draft {
    weights: u64,
    upload: u64,
    ring: u64,
    feature: u64,
    q: u64,
    kv: u64,
    inter: u64,
    conv: u64,
    rank: u64,
    top_k: u64,
    block: u64,
    tree: bool,
}

// Without a directory, the public sizing functions bound the stock BF16 assistant and tree verify.
pub(super) const DENSE: Draft = Draft {
    weights: 5_544_319_488,
    upload: 6656 * 33280 * 2,
    ring: 5 * 2048 * 1024 * 4,
    feature: 5 * 6656,
    q: 4096,
    kv: 1024,
    inter: 19968,
    conv: 1664,
    rank: 256,
    top_k: 16,
    block: 16,
    tree: true,
};

fn align(n: u64) -> u64 {
    n.saturating_add(255) & !255
}

// LoadDFlashDeviceWeights converts floats to BF16 but keeps EXL3 tiles and both scale vectors.
fn arenas(path: &Path) -> Option<(u64, u64)> {
    let (header, doc) = read_safetensors_header(path)?;
    let payload = path.metadata().ok()?.len().checked_sub(8 + header)?;
    let mut weights = 0u64;
    let mut upload = 0u64;
    for (name, tensor) in doc.as_dict()? {
        if name == "__metadata__" {
            continue;
        }
        let [Value::Int(start), Value::Int(end)] = tensor.get("data_offsets")?.as_list()? else { return None };
        if *start < 0 || end <= start || *end as u64 > payload {
            return None;
        }
        let bytes = (end - start) as u64;
        let (device, scratch) = match tensor.get("dtype")?.as_str()? {
            "I32" if name.ends_with(".mul1") => continue,
            "I16" if name.ends_with(".trellis") => (bytes, bytes.checked_mul(2)?),
            "F16" if name.ends_with(".suh") || name.ends_with(".svh") => (bytes, bytes),
            "BF16" => (bytes, bytes),
            "F16" => (bytes, bytes.checked_mul(4)?),
            "F32" if bytes.is_multiple_of(4) => (bytes / 2, bytes.checked_add(bytes / 2)?),
            _ => return None,
        };
        weights = weights.checked_add(align(device))?;
        upload = upload.max(scratch);
    }
    (weights > 0).then_some((weights, upload))
}

impl Draft {
    pub fn inspect(dir: &Path, tree: bool) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = crucible_chat::fs_bounded::read_regular_utf8_bounded(
            &path,
            crucible_chat::fs_bounded::MAX_PARAMS_BYTES,
        )
        .map_err(|e| format!("Muse-Glimmer --dflash needs a regular config.json of at most 1 MiB: {e}"))?;
        let cfg = pyjson::loads_with_limits(
            &text,
            pyjson::LoadOptions::default(),
            crucible_chat::fs_bounded::CONFIG_JSON_LIMITS,
        )
        .map_err(|e| format!("Invalid --dflash config.json: {e}"))?;
        let (weights, upload) = arenas(&dir.join("model.safetensors"))
            .ok_or("Invalid Muse-Glimmer --dflash model.safetensors header or payload")?;
        let mut draft = Self::geometry(&cfg).ok_or("Invalid Muse-Glimmer --dflash geometry")?;
        draft.weights = weights;
        draft.upload = upload;
        draft.tree = tree;
        Ok(draft)
    }

    fn geometry(cfg: &Value) -> Option<Self> {
        let size = |obj: &Value, key, cap| match obj.get(key)? {
            Value::Int(n) if *n > 0 && *n <= cap => Some(*n as u64),
            _ => None,
        };
        let dc = cfg.get("dflash_config")?;
        let d = size(cfg, "hidden_size", 6656)?;
        let layers = size(cfg, "num_hidden_layers", i32::MAX as i64)?;
        let window = size(cfg, "sliding_window", i32::MAX as i64)?;
        let head = size(cfg, "head_dim", 128)?;
        let kv = head * size(cfg, "num_key_value_heads", 256)?;
        let taps = dc.get("target_layer_ids")?.as_list()?.len() as u64;
        let group = size(dc, "conv_group_size", 6656)?;
        let block = size(dc, "block_size", 16)?;
        if d != 6656 || d % group != 0 || !(1..=8).contains(&taps) || block < 2 {
            return None;
        }
        Some(Self {
            feature: taps * d,
            kv,
            block,
            ring: align(layers.checked_mul(window)?.checked_mul(kv * 2)?).checked_mul(2)?,
            q: head * size(cfg, "num_attention_heads", 256)?,
            inter: size(cfg, "intermediate_size", i32::MAX as i64)?,
            conv: 2 * size(dc, "conv_kernel_size", block as i64)? * (d / group),
            rank: size(dc, "selector_rank", 256)?,
            top_k: size(dc, "selector_top_k", 32)?,
            ..DENSE
        })
    }

    pub fn slot(self) -> u64 {
        self.ring.saturating_add(128 * self.feature * 4)
    }

    pub fn load(self) -> u64 {
        self.weights.saturating_add(self.upload)
    }

    // MuseDFlashDeviceWorkspace adds 16 bytes before aligning every float and integer span.
    fn workspace(self, batch: u64, d: u64, stride: u64) -> u64 {
        let Self { feature: f, q, kv, inter: i, conv, top_k: k, rank, block, .. } = self;
        let b = block * batch;
        let p = (block - 1) * batch;
        let panel = (256 * f).max(3 * b * d).max(b * i);
        let partial = (32 * 10 * d).max(32 * 4 * i).max(32 * 4 * (q + 2 * kv));
        let done = (q + 2 * kv).max(2 * i).max(d).div_ceil(128);
        let spans = [
            128 * f,
            256 * d,
            256 * d,
            256 * kv,
            256 * kv,
            b * d,
            b * d,
            b * d,
            b * d,
            b * conv,
            b * conv,
            b * q,
            b * kv,
            b * kv,
            b * q,
            b * i,
            b * i,
            p * d,
            p * stride,
            p * 64 * k,
            p * k,
            p * rank,
            p * k * k,
            p * k,
            b,
            p * 64 * k,
            p * k,
            p,
            p,
        ];
        let metadata = 256; // MuseDFlashBatchMeta8
        align(panel * 2)
            + align(partial * 4)
            + align(done * 4)
            + metadata
            + spans.into_iter().map(|n| align(4 * n + 16)).sum::<u64>()
    }
}

// The SC4 tower includes the FP32 patch weights, positions, biases and norms.
const SC4_VISION_WEIGHTS: u64 = 1_459_475_456;

#[derive(Default)]
pub(super) struct VisionWeights {
    packed: u64,
    device: u64,
}

impl VisionWeights {
    // The ordinary shard estimate already contains the packed tower. Replace only known image ranges.
    // For a metadata-only checkpoint the full SC4 reserve is additional to the reported file size.
    pub fn charge_all(&mut self, paths: &[impl AsRef<Path> + Sync]) {
        for shard in for_each_shard(paths, |path| Self::shard(path.as_ref())).into_iter().flatten() {
            self.packed = self.packed.saturating_add(shard.packed);
            self.device = self.device.saturating_add(shard.device);
        }
    }

    fn shard(path: &Path) -> Option<Self> {
        let (header, doc) = read_safetensors_header(path)?;
        let payload = path.metadata().ok()?.len().checked_sub(8 + header)?;
        let mut ranges = Vec::new();
        let mut bytes = Self::default();
        for (name, tensor) in doc.as_dict()? {
            if name == "__metadata__" {
                continue;
            }
            let [Value::Int(start), Value::Int(end)] = tensor.get("data_offsets")?.as_list()? else { return None };
            if *start < 0 || end < start || *end as u64 > payload {
                return None;
            }
            ranges.push((*start, *end));
            if !["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."]
                .iter()
                .any(|prefix| name.starts_with(prefix))
            {
                continue;
            }
            let size = (end - start) as u64;
            bytes.packed = bytes.packed.checked_add(size)?;
            let device = match tensor.get("dtype")?.as_str()? {
                "I32" if name.ends_with(".mul1") => 0,
                "F16" if name.ends_with(".weight") || name.ends_with(".bias") => size.checked_mul(2)?,
                "BF16"
                    if name.ends_with(".bias")
                        || name.contains(".norm")
                        || name.contains(".ln_")
                        || name.contains(".position_embedding_table.") =>
                {
                    size.checked_mul(2)?
                }
                _ => size,
            };
            bytes.device = bytes.device.checked_add(align(device))?;
        }
        ranges.sort_unstable();
        (!ranges.windows(2).any(|pair| pair[0].1 > pair[1].0)).then_some(bytes)
    }

    pub fn replace_packed(self, files: u64) -> u64 {
        files.saturating_sub(self.packed).saturating_add(self.device.max(SC4_VISION_WEIGHTS))
    }
}

fn vision_workspace(context: i64) -> u64 {
    // One encoder per session, sized for a whole image even when prefill processes fewer rows.
    let patches = 4 * context.clamp(0, crate::vision::MUSE_GLIMMER_VISION.per_image_max_tokens) as u64;
    [588, 44, 6656, 6144, 35840].into_iter().map(|n| align(patches * n)).sum()
}

fn vision_host(context: i64, rows: i64, hidden: i64) -> u64 {
    let family = crate::vision::MUSE_GLIMMER_VISION;
    let tokens = context.clamp(0, crate::vision::MUSE_MAX_PROMPT_PATCHES);
    // The HTTP request, its staged file and the plugin can all own a copy until encoding finishes.
    let rgb = (tokens * family.unit * family.unit * 3) as u64;
    let staged = 3 * rgb;
    // ChunkImages keeps complete embeddings for images that intersect the chunk. Only the first and
    // last can extend beyond its edges. ReleaseConsumedImages frees the others after each forward pass.
    let active = tokens.min(rows.saturating_add(2 * (family.per_image_max_tokens - 1)));
    staged.saturating_add((active as u64 * 4).saturating_mul(hidden.max(0) as u64))
}

#[derive(Clone, Copy, Default)]
pub(super) struct Layout {
    pub kv: super::memory_fit::Bf16Layout,
    pub cache_mib: i64,
    pub prefill_rows: i64,
    pub draft: Option<Draft>,
    pub exact: bool,
    pub vision: bool,
}

impl Layout {
    pub fn fits(self, budget: u64, weights: u64, reserve: u64, cfg: &MuseGlimmerConfig) -> Result<u64, u64> {
        let Self { kv, cache_mib, prefill_rows, draft, exact, vision } = self;
        let (full, short) = (kv.full, kv.short);
        let streams = full.0.max(0).saturating_add(short.0.max(0)).max(1);
        let rows = if prefill_rows > 0 { prefill_rows } else { full.1.clamp(1, if exact { 256 } else { 2048 }) };
        let slots = |(count, ctx): (i64, i64)| {
            let host = if vision { vision_host(ctx, rows, cfg.hidden_size) } else { 0 };
            (count.max(0) as u64).saturating_mul(draft.map_or(0, Draft::slot).saturating_add(host))
        };
        // The loader releases the one-tensor upload buffer before the session allocates its slots.
        let session = workspace(cfg, streams, rows, draft, exact)
            .saturating_add(if vision { vision_workspace(full.1) } else { 0 })
            .saturating_add(kv.muse(cfg))
            .saturating_add(slots(full))
            .saturating_add(slots(short))
            .saturating_add((cache_mib.max(0) as u64).saturating_mul(1 << 20));
        let need = weights.saturating_add(reserve).saturating_add(session.max(draft.map_or(0, Draft::load)));
        if need < u64::MAX && need <= budget {
            Ok(need)
        } else {
            Err(need)
        }
    }
}

pub(super) fn workspace(cfg: &MuseGlimmerConfig, streams: i64, prefill: i64, draft: Option<Draft>, exact: bool) -> u64 {
    let batch = if draft.is_some() { streams.clamp(1, 8) as u64 } else { 1 };
    let verify = if draft.is_some_and(|a| a.tree) { 32 } else { 16 };
    let rows = (prefill.max(1) as u64).max(verify * batch);
    // Config dimensions are checked by the launcher. Bound public calls before multiplying spans.
    let dims = [cfg.hidden_size, cfg.intermediate_size, cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.vocab_size];
    if rows > 4096 || !dims.iter().all(|n| (1..=1_048_576).contains(n)) {
        return u64::MAX;
    }
    let [d, i, heads, kv_heads, dim, vocab] = dims.map(|v| v as u64);
    let stride = vocab.next_multiple_of(128);
    let (q, kv) = (heads * dim, kv_heads * dim);
    let max_o = (2 * q + 2 * kv).max(2 * i).max(stride);
    let panel = rows.next_multiple_of(128) * (4 * d).max(i);
    let partial = (8 * max_o).max(128 * i).max(192 * d).max(128 * (2 * q + 2 * kv));
    let tile = if !exact && rows >= 192 { 2 * d.saturating_mul(i.max(q).max(kv)).min(256 << 20) } else { 0 };
    // MuseDeviceWorkspace: row buffers, panel scratch, split KV, tree paths and sampler.
    let spans = [
        rows,
        1,
        24,
        rows * d,
        rows * d,
        rows * q,
        rows * kv,
        rows * kv,
        rows * q,
        rows * q,
        rows * d,
        rows * i,
        rows * i,
        verify * batch * stride,
        panel / 2,
        partial,
        max_o.div_ceil(128),
        heads * 16 * dim,
        heads * 16,
        heads * 16,
        8 * 1184 / 4,
        8192,
        8192,
        16384,
        256,
        512,
        512,
        256,
    ];
    let target = spans.into_iter().map(|n| align(4 * n)).sum::<u64>() + align(tile);
    let Some(a) = draft else { return target };
    let staging = align((cfg.total_sliding_layers.max(0) as u64).saturating_mul(verify * kv * 2)).saturating_mul(2);
    // Filtered linear batches retain host_verify_logits_ on UMA, with 16 unpadded FP32 rows per stream.
    let host_verify_logits = if batch > 1 { 16 * batch * vocab * 4 } else { 0 };
    target
        .saturating_add(host_verify_logits)
        .saturating_add(a.weights)
        .saturating_add(a.workspace(batch, d, stride))
        .saturating_add(align(rows * a.feature * 4))
        .saturating_add(staging.saturating_mul(batch + 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn muse_vision_live_copies_fit_alongside_the_embedding() {
        let image = 4096 * 28 * 28 * 3;
        let peak = 3 * image + (104 << 20);
        assert!(vision_host(4352, 128, 6656) >= peak);
    }

    #[test]
    fn muse_vision_session_allocations_use_context_once() {
        for (ctx, bytes) in [(1, 197376), (7, 1379840), (1024, 201818112), (4096, 807272448), (1 << 20, 807272448)] {
            assert_eq!(vision_workspace(ctx), bytes);
        }
        let cfg = MuseGlimmerConfig::model_15_30b();
        for rows in [1, 128, 2048] {
            let kv = crate::cli::memory_fit::Bf16Layout { full: (1, 4096), short: (2, 1024), ..Default::default() };
            let plan = Layout { kv, prefill_rows: rows, ..Default::default() };
            let text = plan.fits(u64::MAX, 0, 0, &cfg).unwrap();
            let delta = 807_272_448 + (4096 + 2 * 1024) * (3 * 28 * 28 * 3 + 6656 * 4);
            let active = Layout { vision: true, ..plan };
            assert_eq!(active.fits(text + delta, 0, 0, &cfg), Ok(text + delta));
            assert_eq!(active.fits(text + delta - 1, 0, 0, &cfg), Err(text + delta));
        }
    }

    proptest! {
        #[test]
        fn muse_vision_rounds_each_buffer_separately(ctx in 1..=8192i64) {
            let p = 4 * ctx.min(4096) as u64;
            let expected: u64 = [588, 44, 6656, 6144, 35840].map(|n| (p * n).div_ceil(256) * 256).iter().sum();
            prop_assert_eq!(vision_workspace(ctx), expected);
        }
    }

    #[test]
    fn charge_all_adds_the_shards_that_it_can_read() {
        let dir = std::env::temp_dir().join(format!("crucible-muse-shards-{}", std::process::id()));
        // A run that stopped early can leave a folder with this process ID.
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut expected = (0, 0);
        let paths: Vec<_> = (0..12u64)
            .map(|i| {
                let path = dir.join(format!("{i}.safetensors"));
                let size = 512 * (i + 1);
                let (name, dtype) = [("w.weight", "F16"), ("ln_1.x", "BF16"), ("a.trellis", "I16")][i as usize % 3];
                let header = format!(
                    r#"{{"model.vision_tower.{name}": {{"dtype": "{dtype}", "shape": [1], "data_offsets": [0, {size}]}}}}"#
                );
                // Every fourth shard is shorter than its header says.
                let payload = if i % 4 == 3 { size - 1 } else { size };
                let bytes = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &vec![0; payload as usize]];
                std::fs::write(&path, bytes.concat()).unwrap();
                if i % 4 != 3 {
                    expected.0 += size;
                    expected.1 += if dtype == "I16" { size } else { 2 * size };
                }
                path
            })
            .chain([dir.join("missing.safetensors")])
            .collect();
        let mut tower = VisionWeights::default();
        tower.charge_all(&paths);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!((tower.packed, tower.device), expected);
    }

    #[cfg(unix)]
    #[test]
    fn cru_h2_draft_inspect_rejects_fifo_and_oversized_config() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::fs::OpenOptionsExt;
        use std::sync::mpsc;
        use std::time::Duration;

        let dir = std::env::temp_dir().join(format!("crucible-cru2-muse-draft-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let fifo = dir.join("config.json");
        let cpath = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        // SAFETY: cpath is a valid NUL-terminated path for mkfifo.
        assert_eq!(unsafe { libc::mkfifo(cpath.as_ptr(), 0o600) }, 0);
        let dir_clone = dir.clone();
        let (tx, rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let _ = tx.send(Draft::inspect(&dir_clone, true).is_err());
        });
        let rejected = match rx.recv_timeout(Duration::from_millis(500)) {
            Ok(v) => {
                let _ = handle.join();
                v
            }
            Err(_) => {
                drop(std::fs::OpenOptions::new().write(true).custom_flags(libc::O_NONBLOCK).open(&fifo));
                let _ = handle.join();
                panic!("muse_fit::Draft::inspect blocked on FIFO");
            }
        };
        assert!(rejected, "Draft::inspect must reject FIFO config.json");
        std::fs::remove_file(&fifo).unwrap();

        let big = std::fs::File::create(&fifo).unwrap();
        big.set_len((1 << 20) + 1).unwrap();
        drop(big);
        assert!(Draft::inspect(&dir, true).is_err(), "Draft::inspect must reject > 1 MiB config.json");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
