"""The supported model packs (the same revisions as the README)."""
from dataclasses import dataclass, field
from pathlib import Path

from . import snapshots

REPO = "turboderp/Qwen3.8-Flash-Next-exl3"
DEFAULT = "4.05"
REQUIRED = ("config.json", "tokenizer.json", "ngram_embedding.safetensors")


@dataclass(frozen=True)
class Pack:
    bpw: str
    revision: str
    download_gb: int
    disk_gb: int
    extra_env: dict = field(default_factory=dict)

    @property
    def folder(self):
        return f"Qwen3.8-Flash-Next-exl3-{self.revision}"


PACKS = {
    "4.05": Pack("4.05", "4.05bpw_h6_ng6", 107, 110),
    "3.05": Pack("3.05", "3.05bpw_h5_ng5", 85, 90, {}),
    # The HF tree of 4.18bpw_h6_ng8 at 9796a106f998afbeb1cfd9adca0cdf057c7eae00 (Nov 14, 2026): 26 files, 122.0 GB.
    # KL from BF16 0.0239 against 0.0241 for 4.05 (Oct 23, 2026), with 14% more bytes per token.
    "4.18": Pack("4.18", "4.18bpw_h6_ng8", 122, 125),
}


@dataclass(frozen=True)
class CatalogModel:
    """One verified checkpoint in the multi-family catalog (synced with rust/crucible-server/src/cli/catalog.rs)."""
    alias: str
    family: str
    display_name: str
    repo: str
    revision: str
    bpw: str
    min_ram_gb: int
    ram_tier: str
    disk_gb: int
    license: str
    modifiers: tuple = ()
    default_pick: bool = False
    paged_kv: bool = False
    nvme_engram: bool = False
    native_ctx: int = 1_048_576

    @property
    def repo_display(self):
        return self.repo if self.revision == "main" else f"{self.repo}@{self.revision}"


CATALOG = (
    CatalogModel("qwen4", "qwen4", "Qwen4-35B-A3B", "heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq", "main",
                 "4.08 HQ", 64, "64 to 128 GB", 31, "Apache-2.0", ("-prime", "MTP-7", "vision"), True, paged_kv=True),
    CatalogModel("qwen4-4.5", "qwen4", "Qwen4-35B-A3B", "ProCreations/Qwen4-35B-A3B-EXL3-4.5bpw", "main",
                 "4.5", 64, "64 to 128 GB", 39, "Apache-2.0", ("-prime", "MTP-7", "vision"), False, paged_kv=True),
    CatalogModel("qwen4-5.05", "qwen4", "Qwen4-35B-A3B", "ProCreations/Qwen4-35B-A3B-EXL3-5.05bpw", "main",
                 "5.05", 64, "64 to 128 GB", 46, "Apache-2.0", ("-prime", "MTP-7", "vision"), False, paged_kv=True),
    CatalogModel("flash-next", "flashnext", "Qwen3.8-Flash-Next", "turboderp/Qwen3.8-Flash-Next-exl3", "4.05bpw_h6_ng6",
                 "4.05", 128, "128 GB", 110, "Qwen Community License 1.0", ("-prime", "MTP-7", "vision"), True,
                 paged_kv=True, native_ctx=262_144),
    CatalogModel("flash-next-96g", "flashnext", "Qwen3.8-Flash-Next", "turboderp/Qwen3.8-Flash-Next-exl3", "3.05bpw_h5_ng5",
                 "3.05", 96, "96 to 128 GB", 90, "Qwen Community License 1.0", ("-prime", "MTP-7", "vision"), False,
                 paged_kv=True, native_ctx=262_144),
    CatalogModel("flash-next-4.18", "flashnext", "Qwen3.8-Flash-Next", "turboderp/Qwen3.8-Flash-Next-exl3", "4.18bpw_h6_ng8",
                 "4.18", 128, "128 GB", 125, "Qwen Community License 1.0", ("-prime", "MTP-7", "vision"), False,
                 paged_kv=True, native_ctx=262_144),
    CatalogModel("nemochonk", "nemochonk", "NemoChonk-Nano-95B-A7B-Preview", "mistralai/NemoChonk-Nano-95B-A7B-Preview",
                 "9cd610c3f4de49ebdaed5ca745acee74757713d6", "4.41 (MXFP4+Q4/5/6)", 96, "96 to 128 GB", 64,
                 "Mistral 5 Ecosystem Open-Weight License", ("-prime", "MTP-5/3", "vision"), True, paged_kv=True),
    CatalogModel("inkling2", "inkling2", "Inkling-2-Mini", "r0b0tlab/Inkling-2-Mini-EXL3-4.09bpw-SAGE-REXL3", "main",
                 "4.09 SAGE", 64, "64 to 128 GB", 16, "Apache-2.0", ("DFlash2",), True, paged_kv=False),
    CatalogModel("inkling2-5.10", "inkling2", "Inkling-2-Mini", "turboderp/Inkling-2-Mini-exl3", "sc_5.10bpw",
                 "5.10", 64, "64 to 128 GB", 20, "Apache-2.0", ("DFlash2",), False, paged_kv=False),
    CatalogModel("muse-glimmer", "muse_glimmer", "Muse-Glimmer-1.5-30B", "Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw",
                 "main", "4.0 SC", 64, "64 to 128 GB", 18, "Apache-2.0", ("DFlash2", "vision"), True, paged_kv=False),
    CatalogModel("glm5", "glm5next", "GLM-5.3-Flash", "turboderp/GLM-5.3-Flash-exl3", "sc_2.60bpw",
                 "2.60", 128, "128 GB", 109, "MIT", ("MTP-3", "vision"), True, paged_kv=True),
    CatalogModel("glm5-91g", "glm5next", "GLM-5.3-Flash", "tekosML/GLM-5.3-Flash-EXL3-91GB", "main",
                 "91 GB", 128, "128 GB", 98, "MIT", ("MTP-3", "vision"), False, paged_kv=True),
    CatalogModel("hy4flash", "hy4flash", "Hy4.1-flash", "Honkware/Hy4.1-flash-exl3-4.0bpw",
                 "6525742a91e7f4dbb92d7736f004e955168ff588", "4.10", 128, "128 GB + 31 GiB NVMe", 116,
                 "Tencent HY License", ("DFly2-LC", "vision", "NVMe Engram"), True, paged_kv=True, nvme_engram=True),
    CatalogModel("hy4flash-xylo", "hy4flash", "Hy4.1-flash", "Xylolabs/Hy4.1-flash-EXL3-4.0bpw",
                 "2f9d4a70184917b98347e1ec5758c58960aad60b", "4.07", 128, "128 GB + 31 GiB NVMe", 115,
                 "Tencent HY License", ("vision", "NVMe Engram"), False, paged_kv=True, nvme_engram=True),
    CatalogModel("deepseek", "deepseekv41", "DeepSeek-V4.1-Flash", "tekosML/DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw", "main",
                 "1.60", 128, "128 GB + 189 GiB NVMe", 328, "MIT", ("DSpark", "vision", "NVMe Engram"), True,
                 paged_kv=True, nvme_engram=True),
    CatalogModel("deepseek-1017", "deepseekv41", "DeepSeek-V4.1-Flash", "turboderp/DeepSeek-V4.1-Flash-1017-exl3", "1.68bpw",
                 "1.68", 128, "128 GB + 189 GiB NVMe", 333, "MIT", ("DSpark", "vision", "NVMe Engram"), False,
                 paged_kv=True, nvme_engram=True),
)

CATALOG_BY_ALIAS = {m.alias: m for m in CATALOG}

NONE = "none"   # the choice of no model: setup writes the settings and downloads nothing
FLASHNEXT = "flashnext"
# The packs of the older --pack option are three catalog models.
PACK_ALIASES = {m.bpw: m.alias for m in CATALOG if m.family == FLASHNEXT}

# The setup list of each memory class, the recommended models (default_pick) first. PICKS_64, PICKS_96 and PICKS_128 in
# catalog.rs have the same lists.
PICKS = {
    "64 GB": ("qwen4", "inkling2", "muse-glimmer", "qwen4-4.5", "qwen4-5.05", "inkling2-5.10"),
    "96 GB": ("nemochonk", "qwen4", "inkling2", "muse-glimmer", "qwen4-4.5", "qwen4-5.05", "inkling2-5.10", "flash-next-96g"),
    "128 GB": ("nemochonk", "qwen4", "glm5", "deepseek", "flash-next", "inkling2", "muse-glimmer", "hy4flash", "qwen4-4.5",
               "qwen4-5.05", "inkling2-5.10", "flash-next-96g", "flash-next-4.18", "glm5-91g", "deepseek-1017", "hy4flash-xylo"),
}


def fits(entry, fit):
    """True when the model ENTRY fits the memory class FIT (machine.Fit)."""
    return fit.supported and entry.min_ram_gb <= int(fit.name.split()[0])


def default_model(fit):
    """The first pick of the class. A machine below the smallest class gets the smallest model: its check then says why
    it does not fit."""
    return PICKS.get(fit.name, PICKS["64 GB"])[0]


def choice(text):
    """The alias that TEXT names: an alias, a pack number of the older --pack option, or none. None when it is no model."""
    word = text.strip().lower()
    word = PACK_ALIASES.get(word, word)
    return word if word == NONE or word in CATALOG_BY_ALIAS else None


def resolve_catalog(alias):
    """Look up a curated catalog entry by short alias (case-insensitive)."""
    if not isinstance(alias, str):
        return None
    return CATALOG_BY_ALIAS.get(alias.strip().lower())


def verify(ckpt):
    """Return (state, detail). state is missing, incomplete or ok."""
    ckpt = Path(ckpt)
    if not ckpt.is_dir():
        return "missing", "not downloaded yet"
    problems = [n for n in REQUIRED if not snapshots.has(ckpt / n)]
    problems += snapshots.indexed(ckpt)[1] if snapshots.has(ckpt / snapshots.INDEX) else [snapshots.INDEX]
    partial = sorted(p.name for p in (ckpt / ".cache/huggingface/download").glob("*.incomplete")) \
        if (ckpt / ".cache/huggingface/download").is_dir() else []
    if partial:
        problems.append(f"{len(partial)} incomplete download file(s)")
    if problems:
        return "incomplete", "missing or incomplete: " + ", ".join(problems)
    return "ok", "all files are present"
