"""The Hugging Face cache folder of a catalog model. crucible pull fills it; this module only reads.

The rules are the ones of rust/crucible-server/src/cli/hf_hub.rs: HF_HUB_CACHE, else HF_HOME/hub, else
~/.cache/huggingface/hub; models--ORG--NAME/refs/REVISION holds the commit; snapshots/COMMIT holds the files."""
import json
import os
import re
import stat
from pathlib import Path, PurePosixPath

COMMIT = re.compile(r"[0-9a-f]{40}")
INDEX = "model.safetensors.index.json"
# The files of the NemoChonk checkpoint (check_snapshot in rust/crucible-server/src/cli/nemochonk.rs).
NEMOCHONK = ("params.json", "tekken.json", "consolidated.safetensors.index.json",
             *(f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)))
NUMBERED = re.compile(r".+-\d+-of-\d+\.safetensors")
# Weight files that come next to a model and are no model: check_weights in hf_hub.rs.
SIDECAR = re.compile(r"(vision_k6|mtp|mtp4|mtp_fc_hidden_bf16|adapter_model|ngram_embedding(-.+)?|engram-.+)\.safetensors")
ENGRAM_TABLE = "ngram_embedding.safetensors"


def hub_dir(env, home):
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"]).expanduser()
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]).expanduser() / "hub"
    return Path(home) / ".cache/huggingface/hub"


def find(hub, entry):
    """The snapshot folder of ENTRY (packs.CatalogModel) in HUB, or None. It can be incomplete: see verify."""
    root = Path(hub) / ("models--" + entry.repo.replace("/", "--"))
    commit = entry.revision
    if not COMMIT.fullmatch(commit):
        try:
            commit = (root / "refs" / entry.revision).read_text().strip()
        except (OSError, UnicodeDecodeError):
            return None
    snap = root / "snapshots" / commit
    return snap if COMMIT.fullmatch(commit) and snap.is_dir() else None


def has(path):
    """True for a file that is not empty. An interrupted copy can leave an empty one."""
    try:
        info = os.stat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def _json(path):
    """The object in the JSON file PATH, or None."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def indexed(folder):
    """(weight map, problems) of the weight index in FOLDER."""
    weight_map = (_json(folder / INDEX) or {}).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return {}, [f"{INDEX} (unreadable)"]
    names = set(map(str, weight_map.values()))
    if any(not n.endswith(".safetensors") or n.startswith("/") or ".." in PurePosixPath(n).parts for n in names):
        return {}, [f"{INDEX} (a shard name is not valid)"]
    return weight_map, [n for n in sorted(names) if not has(folder / n)]


def _engram_problems(folder, config, weight_map):
    """DeepSeek-V4.1 keeps the Engram table in the shards (then the index names it) or in its own file."""
    if config.get("model_type") not in ("deepseek_v41", "deepseek_v41_text"):
        return []
    text = config.get("text_config") or config
    layers = text.get("engram_layer_ids") if isinstance(text, dict) else None
    if layers == []:
        return []
    if any(k.endswith((".engram.embed.weight", ".engram.embed.scale", ".engram.wkv.scale")) for k in weight_map):
        wanted = [f"layers.{n}.engram.{part}" for n in layers or () for part in ("embed.weight", "embed.scale")]
        return [f"{key} in {INDEX}" for key in wanted if key not in weight_map]
    return [] if has(folder / ENGRAM_TABLE) else [ENGRAM_TABLE]


def _weight_problems(folder, config):
    if os.path.lexists(folder / INDEX):  # a link to a file that is gone is an incomplete download too
        weight_map, problems = indexed(folder)
        return problems or _engram_problems(folder, config, weight_map)
    names = [p.name for p in folder.glob("*.safetensors")]
    if any(NUMBERED.fullmatch(n) for n in names):
        return [INDEX]
    if not any(has(folder / n) for n in names if not SIDECAR.fullmatch(n)):
        return ["the weight files (*.safetensors)"]
    return _engram_problems(folder, config, {})


def _tokenizer_problems(folder, config):
    names = [folder / "tokenizer.json"]
    if config.get("model_type") in ("qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text"):
        names += [folder / "tokenizer-compat/tokenizer.json", *folder.glob("*.tiktoken")]
    return [] if any(map(has, names)) else ["tokenizer.json"]


def verify(folder):
    """(state, detail) of a model folder, as packs.verify gives it for a Flash-Next pack.

    The rules are the ones of check_snapshot in hf_hub.rs, without the hashes: crucible serve checks those."""
    folder = Path(folder)
    if not folder.is_dir():
        return "missing", "not downloaded yet"
    if any(has(folder / n) for n in NEMOCHONK):
        problems = [n for n in NEMOCHONK if not has(folder / n)]
    else:
        config = _json(folder / "config.json") or {}
        problems = [] if has(folder / "config.json") or has(folder / "config.k8.json") else ["config.json"]
        problems += _weight_problems(folder, config) + _tokenizer_problems(folder, config)
    if problems:
        return "incomplete", "missing or incomplete: " + ", ".join(problems)
    return "ok", "all files are present"
