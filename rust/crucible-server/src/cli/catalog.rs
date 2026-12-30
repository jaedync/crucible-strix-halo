//! Curated model catalog, short alias resolution, and local checkpoint inspection (`crucible models`, `crucible list`).
use super::family::{detect_family, FamilyId, MtpAssets, VisionTemplate};
use super::formats;
use super::hf_hub::{self, RepoSpec};
use super::uma_fit::{HostMemory, MemoryClass};
use crucible_chat::pyjson::{self, DumpOptions};
use crucible_chat::{Dict, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// One verified checkpoint entry in the Crucible model catalog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogEntry {
    pub alias: &'static str,
    pub family: &'static str,
    pub display_name: &'static str,
    pub repo: &'static str,
    pub revision: &'static str,
    pub bpw: &'static str,
    pub min_ram_gb: u32,
    pub ram_tier: &'static str,
    pub disk_gb: u32,
    pub license: &'static str,
    pub modifiers: &'static [&'static str],
    pub default_pick: bool,
}

impl CatalogEntry {
    /// Convert this catalog entry into a Hugging Face [`RepoSpec`].
    pub fn repo_spec(&self) -> RepoSpec {
        let (org, repo) = self.repo.split_once('/').unwrap_or(("", self.repo));
        RepoSpec {
            org: org.to_string(),
            repo: repo.to_string(),
            revision: self.revision.to_string(),
        }
    }

    /// Display string `<org>/<repo>` or `<org>/<repo>@<rev>` when revision is not `main`.
    pub fn repo_display(&self) -> String {
        if self.revision == "main" {
            self.repo.to_string()
        } else {
            format!("{}@{}", self.repo, self.revision)
        }
    }
}

/// Verified catalog across all shipped Crucible model families.
pub const CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        alias: "qwen4",
        family: "qwen4",
        display_name: "Qwen4-35B-A3B",
        repo: "heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq",
        revision: "main",
        bpw: "4.08 HQ",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 31,
        license: "Apache-2.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "qwen4-4.5",
        family: "qwen4",
        display_name: "Qwen4-35B-A3B",
        repo: "ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw",
        revision: "main",
        bpw: "4.5",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 39,
        license: "Apache-2.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "qwen4-5.05",
        family: "qwen4",
        display_name: "Qwen4-35B-A3B",
        repo: "ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw",
        revision: "main",
        bpw: "5.05",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 46,
        license: "Apache-2.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "flash-next",
        family: "flashnext",
        display_name: "Qwen3.8-Flash-Next",
        repo: "turboderp/Qwen3.8-Flash-Next-exl3",
        revision: "4.05bpw_h6_ng6",
        bpw: "4.05",
        min_ram_gb: 128,
        ram_tier: "128 GB",
        disk_gb: 110,
        license: "Qwen Community License 1.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "flash-next-96g",
        family: "flashnext",
        display_name: "Qwen3.8-Flash-Next",
        repo: "turboderp/Qwen3.8-Flash-Next-exl3",
        revision: "3.05bpw_h5_ng5",
        bpw: "3.05",
        min_ram_gb: 96,
        ram_tier: "96 to 128 GB",
        disk_gb: 90,
        license: "Qwen Community License 1.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "flash-next-4.18",
        family: "flashnext",
        display_name: "Qwen3.8-Flash-Next",
        repo: "turboderp/Qwen3.8-Flash-Next-exl3",
        revision: "4.18bpw_h6_ng8",
        bpw: "4.18",
        min_ram_gb: 128,
        ram_tier: "128 GB",
        disk_gb: 125,
        license: "Qwen Community License 1.0",
        modifiers: &["-prime", "MTP-7", "vision"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "nemochonk",
        family: "nemochonk",
        display_name: "NemoChonk-Nano-95B-A7B-Preview",
        repo: "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        revision: "9cd610c3f4de49ebdaed5ca745acee74757713d6",
        bpw: "4.41 (MXFP4+Q4/5/6)",
        min_ram_gb: 96,
        ram_tier: "96 to 128 GB",
        disk_gb: 64,
        license: "Mistral 5 Ecosystem Open-Weight License",
        modifiers: &["-prime", "MTP-5/3", "vision"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "inkling2",
        family: "inkling2",
        display_name: "Inkling-2-Mini",
        repo: "r0b0tlab/Inkling-2-Mini-EXL3-4.09bpw-SAGE-REXL3",
        revision: "main",
        bpw: "4.09 SAGE",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 16,
        license: "Apache-2.0",
        modifiers: &["DFlash2"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "inkling2-5.10",
        family: "inkling2",
        display_name: "Inkling-2-Mini",
        repo: "turboderp/Inkling-2-Mini-exl3",
        revision: "sc_5.10bpw",
        bpw: "5.10",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 20,
        license: "Apache-2.0",
        modifiers: &["DFlash2"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "muse-glimmer",
        family: "muse_glimmer",
        display_name: "Muse-Glimmer-1.5-30B",
        repo: "Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw",
        revision: "main",
        bpw: "4.0 SC",
        min_ram_gb: 64,
        ram_tier: "64 to 128 GB",
        disk_gb: 18,
        license: "Apache-2.0",
        modifiers: &["DFlash2", "vision"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "glm5",
        family: "glm5next",
        display_name: "GLM-5.3-Flash",
        repo: "turboderp/GLM-5.3-Flash-exl3",
        revision: "sc_2.60bpw",
        bpw: "2.60",
        min_ram_gb: 128,
        ram_tier: "128 GB",
        disk_gb: 109,
        license: "MIT",
        modifiers: &["MTP-3", "vision"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "glm5-91g",
        family: "glm5next",
        display_name: "GLM-5.3-Flash",
        repo: "tekosML/GLM-5.3-Flash-EXL3-91GB",
        revision: "main",
        bpw: "91 GB",
        min_ram_gb: 128,
        ram_tier: "128 GB",
        disk_gb: 98,
        license: "MIT",
        modifiers: &["MTP-3", "vision"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "hy4flash",
        family: "hy4flash",
        display_name: "Hy4.1-flash",
        repo: "Honkware/Hy4.1-flash-exl3-4.0bpw",
        revision: "6525742a91e7f4dbb92d7736f004e955168ff588",
        bpw: "4.10",
        min_ram_gb: 128,
        ram_tier: "128 GB + 31 GiB NVMe",
        disk_gb: 116,
        license: "Tencent HY License",
        modifiers: &["DFly2-LC", "vision", "NVMe Engram"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "hy4flash-xylo",
        family: "hy4flash",
        display_name: "Hy4.1-flash",
        repo: "Xylolabs/Hy4.1-flash-EXL3-4.0bpw",
        revision: "2f9d4a70184917b98347e1ec5758c58960aad60b",
        bpw: "4.07",
        min_ram_gb: 128,
        ram_tier: "128 GB + 31 GiB NVMe",
        disk_gb: 115,
        license: "Tencent HY License",
        modifiers: &["vision", "NVMe Engram"],
        default_pick: false,
    },
    CatalogEntry {
        alias: "deepseek",
        family: "deepseekv41",
        display_name: "DeepSeek-V4.1-Flash",
        repo: "tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw",
        revision: "main",
        bpw: "1.60",
        min_ram_gb: 128,
        ram_tier: "128 GB + 189 GiB NVMe",
        disk_gb: 328,
        license: "MIT",
        modifiers: &["DSpark", "vision", "NVMe Engram"],
        default_pick: true,
    },
    CatalogEntry {
        alias: "deepseek-1017",
        family: "deepseekv41",
        display_name: "DeepSeek-V4.1-Flash",
        repo: "turboderp/DeepSeek-V4.1-Flash-1017-exl3",
        revision: "1.68bpw",
        bpw: "1.68",
        min_ram_gb: 128,
        ram_tier: "128 GB + 189 GiB NVMe",
        disk_gb: 333,
        license: "MIT",
        modifiers: &["DSpark", "vision", "NVMe Engram"],
        default_pick: false,
    },
];

/// Whether a catalog model fits the detected host memory class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitStatus {
    Yes,
    No,
    Unknown,
}

impl FitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FitStatus::Yes => "yes",
            FitStatus::No => "no",
            FitStatus::Unknown => "unknown",
        }
    }
}

/// Evaluate whether `entry` fits `host` memory.
pub fn fits_host(entry: &CatalogEntry, host: &HostMemory) -> FitStatus {
    match host.class {
        MemoryClass::Full128G => FitStatus::Yes,
        MemoryClass::Mid96G if entry.min_ram_gb <= 96 => FitStatus::Yes,
        MemoryClass::Low64G if entry.min_ram_gb <= 64 => FitStatus::Yes,
        MemoryClass::Mid96G | MemoryClass::Low64G | MemoryClass::Small => FitStatus::No,
        MemoryClass::Unknown => FitStatus::Unknown,
    }
}

/// Look up a curated catalog entry by short alias (case-insensitive).
pub fn find_alias(raw: &str) -> Option<&'static CatalogEntry> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('/') || trimmed.contains('@') {
        return None;
    }
    CATALOG.iter().find(|e| e.alias.eq_ignore_ascii_case(trimmed))
}

/// Resolve either a short catalog alias or `<org>/<repo>[@<rev>]` when `raw` does not refer to an existing local path.
/// Used by `crucible serve` so local directories take precedence over catalog aliases.
pub fn resolve_model_spec(raw: &str) -> Option<(RepoSpec, Option<&'static CatalogEntry>)> {
    if raw.is_empty()
        || raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw.starts_with('~')
        || Path::new(raw).exists()
    {
        return None;
    }
    resolve_pull_spec(raw)
}

/// Resolve a short catalog alias or `<org>/<repo>[@<rev>]` for `crucible pull` regardless of local working directory names.
pub fn resolve_pull_spec(raw: &str) -> Option<(RepoSpec, Option<&'static CatalogEntry>)> {
    if raw.is_empty() || raw.starts_with('/') || raw.starts_with("./") || raw.starts_with("../") || raw.starts_with('~')
    {
        return None;
    }
    if let Some(entry) = find_alias(raw) {
        return Some((entry.repo_spec(), Some(entry)));
    }
    hf_hub::parse_repo_spec_unconditional(raw).map(|spec| {
        let matched =
            CATALOG.iter().find(|e| e.repo.eq_ignore_ascii_case(&spec.repo_id()) && e.revision == spec.revision);
        (spec, matched)
    })
}

/// The setup list of a 64 GB machine, best choice first (synced with `tools/crucible_cli/packs.py::PICKS`).
pub const PICKS_64: &[&str] = &["qwen4", "inkling2", "muse-glimmer", "qwen4-4.5", "qwen4-5.05", "inkling2-5.10"];
/// The setup list of a 96 GB machine.
pub const PICKS_96: &[&str] = &[
    "nemochonk", "qwen4", "inkling2", "muse-glimmer", "qwen4-4.5", "qwen4-5.05", "inkling2-5.10", "flash-next-96g",
];
/// The setup list of a 128 GB machine.
pub const PICKS_128: &[&str] = &[
    "nemochonk", "qwen4", "glm5", "deepseek", "flash-next", "inkling2", "muse-glimmer", "hy4flash", "qwen4-4.5",
    "qwen4-5.05", "inkling2-5.10", "flash-next-96g", "flash-next-4.18", "glm5-91g", "deepseek-1017", "hy4flash-xylo",
];

/// Return the catalog entries that guided setup offers on `host`, best choice first.
pub fn setup_picks(host: &HostMemory) -> Vec<&'static CatalogEntry> {
    let aliases = match host.class {
        MemoryClass::Low64G | MemoryClass::Small => PICKS_64,
        MemoryClass::Mid96G => PICKS_96,
        MemoryClass::Full128G | MemoryClass::Unknown => PICKS_128,
    };
    aliases.iter().filter_map(|alias| find_alias(alias)).collect()
}

/// Inspect whether `entry` has a complete snapshot in `cache_dir`.
pub fn entry_cached(entry: &CatalogEntry, cache_dir: &Path) -> bool {
    hf_hub::cached_snapshot(&entry.repo_spec(), cache_dir).is_some()
}

/// Format `crucible models` as a human-readable table or JSON string.
pub fn render_models(host: &HostMemory, cache_dir: &Path, as_json: bool) -> String {
    if as_json {
        return render_models_json(host, cache_dir);
    }
    let mem_str = host
        .mem_total_kb
        .map(|kb| format!("{:.1} GiB", kb as f64 / 1_048_576.0))
        .unwrap_or_else(|| "unknown".into());
    let mut out = format!(
        "Host memory: {} ({mem_str})\n\n",
        host.class.label()
    );
    let headers = ["ALIAS", "FAMILY", "RAM", "FITS", "DISK", "CACHED", "MODIFIERS", "REPO"];
    let mut rows: Vec<[String; 8]> = Vec::with_capacity(CATALOG.len());
    for entry in CATALOG {
        let fits = fits_host(entry, host).as_str().to_string();
        let cached = if entry_cached(entry, cache_dir) { "yes" } else { "no" }.to_string();
        let disk = format!("~{} GB", entry.disk_gb);
        let mods = entry.modifiers.join(", ");
        rows.push([
            entry.alias.to_string(),
            entry.family.to_string(),
            entry.ram_tier.to_string(),
            fits,
            disk,
            cached,
            mods,
            entry.repo_display(),
        ]);
    }
    out.push_str(&format_table(&headers, &rows));
    out.push_str("\nPull or serve by alias: crucible serve qwen4");
    out
}

fn render_models_json(host: &HostMemory, cache_dir: &Path) -> String {
    let mut host_obj = Dict::new();
    host_obj.insert("class".into(), Value::str(host.class.label()));
    host_obj.insert(
        "mem_total_gib".into(),
        match host.mem_total_kb {
            Some(kb) => Value::Float(((kb as f64 / 1_048_576.0) * 10.0).round() / 10.0),
            None => Value::Null,
        },
    );
    let mut models = Vec::with_capacity(CATALOG.len());
    for entry in CATALOG {
        let mut obj = Dict::new();
        obj.insert("alias".into(), Value::str(entry.alias));
        obj.insert("family".into(), Value::str(entry.family));
        obj.insert("display_name".into(), Value::str(entry.display_name));
        obj.insert("repo".into(), Value::str(entry.repo));
        obj.insert("revision".into(), Value::str(entry.revision));
        obj.insert("bpw".into(), Value::str(entry.bpw));
        obj.insert("min_ram_gb".into(), Value::Int(entry.min_ram_gb as i64));
        obj.insert("ram_tier".into(), Value::str(entry.ram_tier));
        obj.insert("fits".into(), Value::str(fits_host(entry, host).as_str()));
        obj.insert("disk_gb".into(), Value::Int(entry.disk_gb as i64));
        obj.insert("cached".into(), Value::Bool(entry_cached(entry, cache_dir)));
        obj.insert("license".into(), Value::str(entry.license));
        obj.insert(
            "modifiers".into(),
            Value::List(entry.modifiers.iter().map(|m| Value::str(*m)).collect()),
        );
        obj.insert("default_pick".into(), Value::Bool(entry.default_pick));
        models.push(Value::Dict(obj));
    }
    let mut root = Dict::new();
    root.insert("host".into(), Value::Dict(host_obj));
    root.insert("models".into(), Value::List(models));
    let opts = DumpOptions { indent: Some("  ".into()), ..DumpOptions::python(false) };
    let val = Value::Dict(root);
    pyjson::dumps_with(&val, &opts).unwrap_or_else(|_| pyjson::dumps(&val))
}

/// One discovered cached or local Crucible checkpoint (`crucible list`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalCheckpoint {
    pub source: String,
    pub path: PathBuf,
    pub family: String,
    pub size_bytes: u64,
    pub status: &'static str, // "ok" | "incomplete"
    pub detail: Option<String>,
    pub modifiers: Vec<String>,
}

/// Detect the Crucible model family from the local model metadata.
pub fn detect_checkpoint_family(dir: &Path) -> Option<&'static str> {
    let family = detect_family(dir);
    family.is_known().then(|| family.caps().plugin_name)
}

fn resolve_catalog_family(dir: &Path, family: &str) -> FamilyId {
    let detected = detect_family(dir);
    if detected.is_known() && detected.caps().plugin_name == family {
        return detected;
    }
    FamilyId::from_plugin_name(family)
}

fn has_mtp_assets(dir: &Path, fam: FamilyId) -> bool {
    match fam.catalog_policy().mtp_assets {
        MtpAssets::Dfly => formats::hy4flash_has_draft(dir),
        MtpAssets::ShardFile(name) => dir.join(name).is_file() || super::nemochonk::flash::has_draft(dir),
        MtpAssets::HeadFiles => has_mtp_head(dir),
        MtpAssets::HeadFilesOrConfig => {
            has_mtp_head(dir) || formats::deepseekv41_config(dir).is_ok_and(|cfg| cfg.num_nextn_predict_layers > 0)
        }
    }
}

/// True with a draft head sidecar, or with draft head tensors in the index.
fn has_mtp_head(dir: &Path) -> bool {
    for name in ["mtp_fc_hidden_bf16.safetensors", "mtp.safetensors", "mtp4.safetensors"] {
        if dir.join(name).is_file() {
            return true;
        }
    }
    if let Ok(text) = fs::read_to_string(dir.join("model.safetensors.index.json")) {
        if let Ok(Value::Dict(doc)) = pyjson::loads(&text) {
            if let Some(Value::Dict(map)) = doc.get("weight_map") {
                if map.keys().any(|k| k.starts_with("mtp.") || k.contains(".mtp.")) {
                    return true;
                }
            }
        }
    }
    false
}

/// Positively verify that a local checkpoint has runnable vision assets for its family.
fn has_vision_assets(dir: &Path, fam: FamilyId) -> bool {
    if !fam.is_known() {
        return false;
    }
    match fam.caps().vision_template {
        VisionTemplate::None => false,
        VisionTemplate::MuseGlimmer => formats::muse_glimmer_vision(dir),
        VisionTemplate::Hy4 => formats::hy4flash_vision(dir),
        VisionTemplate::NemoChonk => super::nemochonk::is_nemochonk(dir) && formats::has_runnable_vision_tower(dir),
        VisionTemplate::DeepseekV41 => formats::deepseekv41_config(dir).is_ok_and(|c| c.has_vision),
        VisionTemplate::Qwen | VisionTemplate::FlashNext | VisionTemplate::Glm5Next => {
            if formats::tower_fault(dir).is_some() {
                return false;
            }
            if dir.join("vision_k6.safetensors").is_file() {
                return true;
            }
            if let Ok(raw) = fs::read_to_string(dir.join("config.json")) {
                if let Ok(Value::Dict(cfg)) = pyjson::loads(&raw) {
                    if matches!(cfg.get("vision_config"), Some(Value::Dict(_))) {
                        return true;
                    }
                }
            }
            if let Ok(raw) = fs::read_to_string(dir.join("model.safetensors.index.json")) {
                if let Ok(Value::Dict(index)) = pyjson::loads(&raw) {
                    if let Some(Value::Dict(wm)) = index.get("weight_map") {
                        if wm.keys().any(|k| k.starts_with("model.visual.") || k.starts_with("visual.")) {
                            return true;
                        }
                    }
                }
            }
            false
        }
    }
}

/// Inspect built-in and sidecar modifiers available for a local checkpoint.
pub fn detect_modifiers(dir: &Path, family: &str) -> Vec<String> {
    let fam = resolve_catalog_family(dir, family);
    let policy = fam.catalog_policy();
    let mut mods = Vec::new();
    if policy.offers_prime {
        mods.push("-prime".into());
    }
    if has_mtp_assets(dir, fam) {
        mods.push("MTP".into());
    }
    if has_vision_assets(dir, fam) {
        mods.push("--vision".into());
    }
    if dir.join("ngram_embedding.safetensors").is_file()
        || (policy.has_nvme_engram && dir.join("external_engram.json").is_file())
        || fs::read_dir(dir).ok().is_some_and(|rd| {
            rd.flatten().any(|e| {
                e.file_name()
                    .to_str()
                    .is_some_and(super::memory_fit::is_engram_sidecar)
            })
        })
    {
        mods.push(if policy.has_nvme_engram { "NVMe Engram" } else { "PLE-host" }.into());
    }
    if dir.join("adapter_model.safetensors").is_file() {
        mods.push("--lora".into());
    }
    mods
}

/// Sum deduplicated regular-file byte sizes reachable under `dir` (bounded recursion, tracks `(dev, ino)`).
fn snapshot_disk_bytes(dir: &Path) -> u64 {
    let mut seen_inodes: HashSet<(u64, u64)> = HashSet::new();
    let mut total: u64 = 0;
    let mut stack: Vec<(PathBuf, usize)> = vec![(dir.to_path_buf(), 0)];
    while let Some((cur, depth)) = stack.pop() {
        if depth > 4 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&cur) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(sym_meta) = fs::symlink_metadata(&path) else { continue };
            if sym_meta.file_type().is_dir() {
                stack.push((path, depth + 1));
                continue;
            }
            // Follow symlink for regular blob files (standard HF snapshot layout); never recurse into symlinked dirs.
            let Ok(meta) = fs::metadata(&path) else { continue };
            if meta.is_file() && seen_inodes.insert((meta.dev(), meta.ino())) {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

fn collect_refs(refs_root: &Path) -> BTreeMap<String, Vec<String>> {
    let mut commit_to_refs: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut stack: Vec<(PathBuf, String, usize)> = vec![(refs_root.to_path_buf(), String::new(), 0)];
    while let Some((dir, prefix, depth)) = stack.pop() {
        if depth > 4 {
            continue;
        }
        let Ok(entries) = fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
            let rel = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
            let Ok(meta) = fs::symlink_metadata(&path) else { continue };
            if meta.is_dir() {
                stack.push((path, rel, depth + 1));
            } else if meta.is_file() {
                if let Ok(commit) = fs::read_to_string(&path) {
                    let sha = commit.trim().to_string();
                    if !sha.is_empty() {
                        commit_to_refs.entry(sha).or_default().push(rel);
                    }
                }
            }
        }
    }
    for refs in commit_to_refs.values_mut() {
        refs.sort();
    }
    commit_to_refs
}

fn parse_hf_model_dir_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("models--")?;
    let (org, repo) = rest.split_once("--")?;
    if org.is_empty() || repo.is_empty() {
        return None;
    }
    Some(format!("{org}/{repo}"))
}

fn inspect_checkpoint_dir(dir: &Path, source: String, fallback_family: Option<&str>) -> Option<LocalCheckpoint> {
    let detected = detect_checkpoint_family(dir);
    let family = match (detected, fallback_family) {
        (Some(f), _) => f,
        (None, Some(f)) => f,
        (None, None) => return None,
    };
    let (status, detail) = match hf_hub::check_snapshot(dir) {
        Ok(()) => ("ok", None),
        Err(problem) => ("incomplete", Some(problem)),
    };
    let size_bytes = snapshot_disk_bytes(dir);
    let modifiers = detect_modifiers(dir, family);
    Some(LocalCheckpoint {
        source,
        path: dir.to_path_buf(),
        family: family.to_string(),
        size_bytes,
        status,
        detail,
        modifiers,
    })
}

/// Scan `cache_dir` (`~/.cache/huggingface/hub`) and optional `extra_dirs` for Crucible-compatible checkpoints.
pub fn scan_local_checkpoints(cache_dir: &Path, extra_dirs: &[PathBuf]) -> Vec<LocalCheckpoint> {
    let mut found = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();

    if let Ok(entries) = fs::read_dir(cache_dir) {
        let mut model_dirs: Vec<(String, PathBuf)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_str()?.to_string();
                let repo_id = parse_hf_model_dir_name(&name)?;
                let path = e.path();
                path.is_dir().then_some((repo_id, path))
            })
            .collect();
        model_dirs.sort_by(|a, b| a.0.cmp(&b.0));

        for (repo_id, model_dir) in model_dirs {
            let catalog_family = CATALOG
                .iter()
                .find(|e| e.repo.eq_ignore_ascii_case(&repo_id))
                .map(|e| e.family);
            let refs = collect_refs(&model_dir.join("refs"));
            let snaps_dir = model_dir.join("snapshots");
            let Ok(snaps) = fs::read_dir(&snaps_dir) else { continue };
            let mut snap_entries: Vec<(String, PathBuf)> = snaps
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name().to_str()?.to_string();
                    if name.starts_with('.') {
                        return None;
                    }
                    let path = e.path();
                    path.is_dir().then_some((name, path))
                })
                .collect();
            snap_entries.sort_by(|a, b| a.0.cmp(&b.0));

            for (commit, snap_path) in snap_entries {
                let canon = fs::canonicalize(&snap_path).unwrap_or_else(|_| snap_path.clone());
                if !seen_paths.insert(canon) {
                    continue;
                }
                let rev_label = refs
                    .get(&commit)
                    .and_then(|list| {
                        list.iter()
                            .find(|r| r.as_str() == "main")
                            .or_else(|| list.first())
                            .cloned()
                    })
                    .unwrap_or_else(|| commit.chars().take(12).collect());
                let source = if rev_label == "main" {
                    repo_id.clone()
                } else {
                    format!("{repo_id}@{rev_label}")
                };
                if let Some(ckpt) = inspect_checkpoint_dir(&snap_path, source, catalog_family) {
                    found.push(ckpt);
                }
            }
        }
    }

    for dir in extra_dirs {
        if !dir.is_dir() {
            continue;
        }
        let mut candidates = Vec::new();
        let has_metadata = |p: &Path| {
            ["config.json", "config.k8.json", "params.json"].iter().any(|name| p.join(name).is_file())
        };
        if has_metadata(dir) {
            candidates.push(dir.clone());
        } else if let Ok(entries) = fs::read_dir(dir) {
            let mut subdirs: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && has_metadata(p))
                .collect();
            subdirs.sort();
            candidates.extend(subdirs);
        }
        for cand in candidates {
            let canon = fs::canonicalize(&cand).unwrap_or_else(|_| cand.clone());
            if !seen_paths.insert(canon) {
                continue;
            }
            let source = cand.display().to_string();
            if let Some(ckpt) = inspect_checkpoint_dir(&cand, source, None) {
                found.push(ckpt);
            }
        }
    }

    found
}

/// Format byte sizes cleanly (decimal GB for >= 1 GB, MB otherwise).
pub fn format_bytes_gb(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else if bytes >= 1_000_000 {
        format!("{:.1} MB", bytes as f64 / 1e6)
    } else if bytes >= 1_000 {
        format!("{:.1} KB", bytes as f64 / 1e3)
    } else {
        format!("{bytes} B")
    }
}

/// Render `crucible list` as text or JSON.
pub fn render_list(checkpoints: &[LocalCheckpoint], cache_dir: &Path, as_json: bool) -> String {
    if as_json {
        let mut items = Vec::with_capacity(checkpoints.len());
        for c in checkpoints {
            let mut obj = Dict::new();
            obj.insert("source".into(), Value::str(&c.source));
            obj.insert("path".into(), Value::str(c.path.to_string_lossy().as_ref()));
            obj.insert("family".into(), Value::str(&c.family));
            obj.insert("size_bytes".into(), Value::Int(c.size_bytes.min(i64::MAX as u64) as i64));
            obj.insert("status".into(), Value::str(c.status));
            obj.insert(
                "detail".into(),
                match &c.detail {
                    Some(d) => Value::str(d),
                    None => Value::Null,
                },
            );
            obj.insert(
                "modifiers".into(),
                Value::List(c.modifiers.iter().map(Value::str).collect()),
            );
            items.push(Value::Dict(obj));
        }
        let mut root = Dict::new();
        root.insert("cache_dir".into(), Value::str(cache_dir.to_string_lossy().as_ref()));
        root.insert("checkpoints".into(), Value::List(items));
        let opts = DumpOptions { indent: Some("  ".into()), ..DumpOptions::python(false) };
        let val = Value::Dict(root);
        return pyjson::dumps_with(&val, &opts).unwrap_or_else(|_| pyjson::dumps(&val));
    }
    if checkpoints.is_empty() {
        return format!(
            "No cached Crucible checkpoints in {}.\nRun 'crucible models' to view supported models, or 'crucible pull qwen4' to download one.",
            hf_hub::sanitize_terminal_str(&cache_dir.to_string_lossy())
        );
    }
    let headers = ["MODEL", "FAMILY", "SIZE", "STATUS", "MODIFIERS"];
    let mut rows: Vec<[String; 5]> = Vec::with_capacity(checkpoints.len());
    for c in checkpoints {
        let status = match &c.detail {
            Some(d) => format!("{} ({})", c.status, hf_hub::sanitize_terminal_str(d)),
            None => c.status.to_string(),
        };
        let mods = if c.modifiers.is_empty() { "-".into() } else { c.modifiers.join(", ") };
        rows.push([
            hf_hub::sanitize_terminal_str(&c.source),
            c.family.clone(),
            format_bytes_gb(c.size_bytes),
            status,
            mods,
        ]);
    }
    format_table(&headers, &rows)
}

fn format_table<const N: usize>(headers: &[&str; N], rows: &[[String; N]]) -> String {
    let mut widths = [0usize; N];
    for i in 0..N {
        widths[i] = headers[i].len();
    }
    for row in rows {
        for i in 0..N {
            widths[i] = widths[i].max(row[i].len());
        }
    }
    let mut out = String::new();
    for (i, h) in headers.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        if i + 1 == N {
            out.push_str(h);
        } else {
            out.push_str(&format!("{h:<width$}", width = widths[i]));
        }
    }
    out.push('\n');
    for (i, w) in widths.iter().enumerate() {
        if i > 0 {
            out.push_str("  ");
        }
        for _ in 0..*w {
            out.push('-');
        }
    }
    out.push('\n');
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                out.push_str("  ");
            }
            if i + 1 == N {
                out.push_str(cell);
            } else {
                out.push_str(&format!("{cell:<width$}", width = widths[i]));
            }
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("crucible-catalog-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn catalog_covers_all_families_with_valid_unique_specs() {
        let mut aliases = HashSet::new();
        let mut families = HashSet::new();
        for entry in CATALOG {
            assert!(aliases.insert(entry.alias), "duplicate alias {}", entry.alias);
            families.insert(entry.family);
            let spec = entry.repo_spec();
            assert!(!spec.org.is_empty() && !spec.repo.is_empty() && !spec.revision.is_empty());
            assert_eq!(hf_hub::parse_repo_spec(&entry.repo_display()), Some(spec));
            assert!(entry.disk_gb > 0 && [64, 96, 128].contains(&entry.min_ram_gb));
        }
        for fam in ["qwen4", "flashnext", "inkling2", "muse_glimmer", "glm5next", "deepseekv41", "nemochonk", "hy4flash"] {
            assert!(families.contains(fam), "missing family {fam}");
        }
        let mg_dir = temp_dir("detect_mg");
        fs::write(mg_dir.join("config.json"), r#"{"model_type":"muse_glimmer"}"#).unwrap();
        assert_eq!(detect_checkpoint_family(&mg_dir), Some("muse_glimmer"));
        let _ = fs::remove_dir_all(&mg_dir);
    }

    #[test]
    fn hy4flash_discovers_vision_draft_and_external_engram() {
        let dir = crate::testkit::TestDir::checkpoint("hy41-list", FamilyId::Hy4Flash);
        dir.write("model.safetensors.index.json", r#"{"weight_map":{
            "vit.embeddings.position_embedding.weight":"vision.safetensors",
            "model.dfly_layers.mtp_fusion.eh_proj.trellis":"mtp.safetensors"}}"#);
        dir.write("tokenizer.json", "{}");
        dir.write("mtp.safetensors", "exl3");
        dir.write("vision.safetensors", "vit");
        dir.write("external_engram.json", r#"{"weight_map":{}}"#);
        assert_eq!(detect_modifiers(&dir.0, "hy4flash"), ["MTP", "--vision", "NVMe Engram"]);
        assert!(hf_hub::check_snapshot(&dir.0).unwrap_err().contains("external_engram.json"));
        let ext = dir.0.join("external_engram");
        fs::create_dir(&ext).unwrap();
        let mut weights = Dict::new();
        for layer in [1, 11, 21, 31] {
            let name = format!("shard-{layer}.safetensors");
            fs::write(ext.join(&name), "bf16").unwrap();
            let key = format!("model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight");
            weights.insert(key, Value::str(&name));
        }
        let content = pyjson::dumps(&Value::Dict(crate::dict! {"weight_map" => Value::Dict(weights.clone())}));
        dir.write("external_engram.json", &content);
        assert!(hf_hub::check_snapshot(&dir.0).is_ok());
        dir.write("external_engram.json", &content.replace("shard-1.", "../shard-1."));
        assert!(hf_hub::check_snapshot(&dir.0).is_err());
    }

    #[test]
    fn alias_resolution_supports_short_names_full_specs_and_prefers_existing_local_path() {
        let (spec, entry) = resolve_model_spec("qwen4").unwrap();
        assert_eq!(spec.repo_id(), "heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq");
        assert_eq!(spec.revision, "main");
        assert_eq!(entry.unwrap().alias, "qwen4");

        let (spec_upper, _) = resolve_model_spec("FLASH-NEXT-96G").unwrap();
        assert_eq!(spec_upper.repo_id(), "turboderp/Qwen3.8-Flash-Next-exl3");
        assert_eq!(spec_upper.revision, "3.05bpw_h5_ng5");

        let (spec_full, matched) = resolve_model_spec("turboderp/GLM-5.3-Flash-exl3@sc_2.60bpw").unwrap();
        assert_eq!(spec_full.repo_id(), "turboderp/GLM-5.3-Flash-exl3");
        assert_eq!(matched.unwrap().alias, "glm5");

        let (spec_glm_alt, matched_alt) = resolve_model_spec("glm5-91g").unwrap();
        assert_eq!(spec_glm_alt.repo_id(), "tekosML/GLM-5.3-Flash-EXL3-91GB");
        assert_eq!(matched_alt.unwrap().alias, "glm5-91g");

        let (spec_custom, matched_none) = resolve_model_spec("custom-org/custom-model@rev1").unwrap();
        assert_eq!(spec_custom.repo_id(), "custom-org/custom-model");
        assert!(matched_none.is_none());

        assert!(resolve_model_spec("/nonexistent/local/path").is_none());
        assert!(resolve_model_spec("unknown-alias").is_none());
    }

    #[test]
    fn fits_host_and_render_models_text_and_json() {
        let cache = temp_dir("models");
        let host_96 = HostMemory {
            mem_total_kb: Some(94 * 1024 * 1024),
            mem_available_kb: Some(90 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec!["gfx1151".into()],
            class: MemoryClass::Mid96G,
        };
        assert_eq!(fits_host(find_alias("qwen4").unwrap(), &host_96), FitStatus::Yes);
        assert_eq!(fits_host(find_alias("flash-next-96g").unwrap(), &host_96), FitStatus::Yes);
        assert_eq!(fits_host(find_alias("flash-next").unwrap(), &host_96), FitStatus::No);
        assert_eq!(fits_host(find_alias("glm5").unwrap(), &host_96), FitStatus::No);
        assert_eq!(fits_host(find_alias("deepseek").unwrap(), &host_96), FitStatus::No);

        // Mark qwen4 cached in cache_dir.
        let q_spec = find_alias("qwen4").unwrap().repo_spec();
        let sha = "a".repeat(40);
        let mdir = cache.join(q_spec.cache_folder_name());
        let snap = mdir.join("snapshots").join(&sha);
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(mdir.join("refs")).unwrap();
        fs::write(mdir.join("refs/main"), &sha).unwrap();
        fs::write(snap.join("config.json"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(snap.join("tokenizer.json"), "{}").unwrap();
        fs::write(snap.join("model.safetensors"), b"weights").unwrap();

        let text = render_models(&host_96, &cache, false);
        assert!(text.contains("Host memory: 96 GB"), "{text}");
        assert!(text.contains("qwen4") && text.contains("flash-next-96g") && text.contains("deepseek"), "{text}");

        let json_s = render_models(&host_96, &cache, true);
        let parsed = pyjson::loads(&json_s).unwrap();
        let list = parsed.get("models").and_then(Value::as_list).unwrap();
        assert_eq!(list.len(), CATALOG.len());
        let q_row = list.iter().find(|m| m.get("alias").and_then(Value::as_str) == Some("qwen4")).unwrap();
        assert!(matches!(q_row.get("cached"), Some(Value::Bool(true))));
        assert_eq!(q_row.get("fits").and_then(Value::as_str), Some("yes"));
        let g_row = list.iter().find(|m| m.get("alias").and_then(Value::as_str) == Some("glm5")).unwrap();
        assert!(matches!(g_row.get("cached"), Some(Value::Bool(false))));
        assert_eq!(g_row.get("fits").and_then(Value::as_str), Some("no"));

        let _ = fs::remove_dir_all(&cache);
    }

    #[test]
    fn scan_local_checkpoints_detects_families_incomplete_snapshots_modifiers_and_skips_unrelated() {
        let root = temp_dir("list");
        let cache = root.join("hub");
        let local = root.join("local");
        fs::create_dir_all(&cache).unwrap();
        fs::create_dir_all(&local).unwrap();

        // 1. Complete Qwen4 in HF cache with symlinked blobs, MTP, PLE-host, and -prime
        let sha1 = "1".repeat(40);
        let q_model = cache.join("models--ProCreations--Qwen4-35B-A3B-EXL3-4.5bpw");
        let q_blobs = q_model.join("blobs");
        let q_snap = q_model.join("snapshots").join(&sha1);
        fs::create_dir_all(&q_blobs).unwrap();
        fs::create_dir_all(&q_snap).unwrap();
        fs::create_dir_all(q_model.join("refs")).unwrap();
        fs::write(q_model.join("refs/main"), &sha1).unwrap();
        fs::write(q_blobs.join("cfg"), r#"{"model_type":"qwen4_moe","hidden_size":2048}"#).unwrap();
        fs::write(q_blobs.join("tok"), "{}").unwrap();
        fs::write(q_blobs.join("wt"), vec![7u8; 4096]).unwrap();
        fs::write(q_blobs.join("ple"), vec![9u8; 2048]).unwrap();
        fs::write(q_blobs.join("mtp"), vec![3u8; 512]).unwrap();
        std::os::unix::fs::symlink("../../blobs/cfg", q_snap.join("config.json")).unwrap();
        std::os::unix::fs::symlink("../../blobs/tok", q_snap.join("tokenizer.json")).unwrap();
        std::os::unix::fs::symlink("../../blobs/wt", q_snap.join("model.safetensors")).unwrap();
        std::os::unix::fs::symlink("../../blobs/ple", q_snap.join("ngram_embedding.safetensors")).unwrap();
        std::os::unix::fs::symlink("../../blobs/mtp", q_snap.join("mtp_fc_hidden_bf16.safetensors")).unwrap();

        // 2. Incomplete Flash-Next snapshot (missing tokenizer + weight shard)
        let sha2 = "2".repeat(40);
        let f_model = cache.join("models--turboderp--Qwen3.8-Flash-Next-exl3");
        let f_snap = f_model.join("snapshots").join(&sha2);
        fs::create_dir_all(&f_snap).unwrap();
        fs::create_dir_all(f_model.join("refs")).unwrap();
        fs::write(f_model.join("refs/4.05bpw_h6_ng6"), &sha2).unwrap();
        fs::write(f_snap.join("config.json"), r#"{"model_type":"qwen4_exp"}"#).unwrap();

        // 3. Unrelated HF repo (should be ignored!)
        let sha3 = "3".repeat(40);
        let u_snap = cache.join("models--openai--whisper-tiny/snapshots").join(&sha3);
        fs::create_dir_all(&u_snap).unwrap();
        fs::write(u_snap.join("config.json"), r#"{"model_type":"whisper"}"#).unwrap();
        fs::write(u_snap.join("tokenizer.json"), "{}").unwrap();
        fs::write(u_snap.join("model.safetensors"), b"x").unwrap();

        // 4. Local Inkling-2-Mini directory in --dir
        let ink_dir = local.join("inkling-local");
        fs::create_dir_all(&ink_dir).unwrap();
        fs::write(ink_dir.join("config.json"), r#"{"model_type":"inkling2_loop"}"#).unwrap();
        fs::write(ink_dir.join("tokenizer.json"), "{}").unwrap();
        fs::write(ink_dir.join("model.safetensors"), vec![1u8; 1024]).unwrap();

        let items = scan_local_checkpoints(&cache, std::slice::from_ref(&local));
        assert_eq!(items.len(), 3, "{items:?}");

        let q = items.iter().find(|c| c.family == "qwen4").unwrap();
        assert_eq!(q.source, "ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw");
        assert_eq!(q.status, "ok");
        assert!(q.size_bytes >= 4096 + 2048 + 512);
        assert!(q.modifiers.contains(&"-prime".to_string()));
        assert!(q.modifiers.contains(&"MTP".to_string()));
        assert!(q.modifiers.contains(&"PLE-host".to_string()));

        let f = items.iter().find(|c| c.family == "flashnext").unwrap();
        assert_eq!(f.source, "turboderp/Qwen3.8-Flash-Next-exl3@4.05bpw_h6_ng6");
        assert_eq!(f.status, "incomplete");
        assert!(f.modifiers.contains(&"-prime".to_string()));
        assert!(f.detail.is_some());

        let nemo_dir = local.join("nemo-local");
        fs::create_dir_all(&nemo_dir).unwrap();
        fs::write(nemo_dir.join("config.json"), r#"{"model_type":"nemochonk"}"#).unwrap();
        assert!(detect_modifiers(&nemo_dir, "nemochonk").contains(&"-prime".to_string()));

        let i = items.iter().find(|c| c.family == "inkling2").unwrap();
        assert_eq!(i.status, "ok");
        assert_eq!(i.path, ink_dir);
        assert!(!i.modifiers.contains(&"--vision".to_string()), "text-only inkling2 must not report --vision: {:?}", i.modifiers);

        // Regression M1/M2: DeepSeek-V4.1 reports NVMe Engram (not PLE-host) and --vision only with vision_config.
        let ds_text = local.join("ds-text");
        fs::create_dir_all(&ds_text).unwrap();
        fs::write(ds_text.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(ds_text.join("ngram_embedding.safetensors"), b"x").unwrap();
        let ds_text_mods = detect_modifiers(&ds_text, "deepseekv41");
        assert!(ds_text_mods.contains(&"NVMe Engram".to_string()), "{ds_text_mods:?}");
        assert!(!ds_text_mods.contains(&"PLE-host".to_string()), "{ds_text_mods:?}");
        assert!(!ds_text_mods.contains(&"--vision".to_string()), "{ds_text_mods:?}");

        let ds_ext = local.join("ds-ext");
        fs::create_dir_all(&ds_ext).unwrap();
        fs::write(ds_ext.join("config.json"), r#"{"model_type":"deepseek_v41"}"#).unwrap();
        fs::write(ds_ext.join("external_engram.json"), r#"{"weight_map":{}}"#).unwrap();
        let ds_ext_mods = detect_modifiers(&ds_ext, "deepseekv41");
        assert!(ds_ext_mods.contains(&"NVMe Engram".to_string()), "{ds_ext_mods:?}");
        assert!(!ds_ext_mods.contains(&"PLE-host".to_string()), "{ds_ext_mods:?}");

        let ds_vis = local.join("ds-vis");
        fs::create_dir_all(&ds_vis).unwrap();
        fs::write(
            ds_vis.join("config.json"),
            r#"{"model_type":"deepseek_v41","vision_config":{"hidden_size":1152,"num_hidden_layers":32,"num_attention_heads":16,"intermediate_size":4304,"patch_size":14,"downsample_ratio":3,"max_image_tokens":1024}}"#,
        )
        .unwrap();
        let ds_vis_mods = detect_modifiers(&ds_vis, "deepseekv41");
        assert!(ds_vis_mods.contains(&"--vision".to_string()), "{ds_vis_mods:?}");

        let text = render_list(&items, &cache, false);
        assert!(text.contains("qwen4") && text.contains("incomplete") && text.contains("inkling2"), "{text}");

        let json_s = render_list(&items, &cache, true);
        let doc = pyjson::loads(&json_s).unwrap();
        assert_eq!(doc.get("checkpoints").and_then(Value::as_list).unwrap().len(), 3);

        // H7: resolve_pull_spec resolves alias even when a local directory matches the alias name.
        assert_eq!(resolve_pull_spec("qwen4").unwrap().0.repo_id(), "heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq");
        assert_eq!(resolve_pull_spec("qwen4-4.5").unwrap().0.repo_id(), "ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw");
        assert!(find_alias("nemochonk").unwrap().default_pick);
        // L4: Hugging Face repos containing `--` in repo name are preserved.
        assert_eq!(parse_hf_model_dir_name("models--org--foo--bar").as_deref(), Some("org/foo--bar"));
        // M10: MemoryClass::Small excludes 128 GB and 328 GB models from starter picks.
        let small = HostMemory {
            mem_total_kb: Some(40 * 1024 * 1024),
            mem_available_kb: Some(20 * 1024 * 1024),
            hard_cap_kb: None,
            kfd_gfx: vec![],
            class: MemoryClass::Small,
        };
        assert!(setup_picks(&small).iter().all(|e| e.min_ram_gb <= 96));
        assert!(CATALOG.iter().all(|e| fits_host(e, &small) == FitStatus::No));

        // Each class offers only models that fit, in the approved order.
        for (gib, class, picks) in [
            (61, MemoryClass::Low64G, PICKS_64),
            (93, MemoryClass::Mid96G, PICKS_96),
            (125, MemoryClass::Full128G, PICKS_128),
        ] {
            let host = HostMemory { mem_total_kb: Some(gib << 20), class, ..small.clone() };
            assert_eq!(super::super::uma_fit::classify_mem_kb(host.mem_total_kb), class);
            let got: Vec<&str> = setup_picks(&host).iter().map(|e| e.alias).collect();
            assert_eq!(got, picks);
            // Setup shows the recommended models first, and the numbers of the list follow the order of the picks.
            assert!(setup_picks(&host).is_sorted_by_key(|e| !e.default_pick), "{class:?}: {got:?}");
            let fitting = CATALOG.iter().filter(|e| fits_host(e, &host) == FitStatus::Yes).count();
            assert_eq!(fitting, picks.len(), "{class:?}");
        }

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn the_catalog_modifiers_follow_the_family_capabilities() {
        for entry in CATALOG {
            let caps = FamilyId::from_plugin_name(entry.family).caps();
            let has_vision = caps.vision_template != VisionTemplate::None;
            assert_eq!(entry.modifiers.contains(&"vision"), has_vision, "{}: {:?}", entry.alias, entry.modifiers);
        }
        // One greedy stream drafts to the maximum depth. Every other start uses the default depth.
        let caps = FamilyId::NemoChonk.caps();
        let label = format!("MTP-{}/{}", caps.max_spec, caps.default_spec);
        assert!(find_alias("nemochonk").unwrap().modifiers.contains(&label.as_str()), "{label}");
    }
}
