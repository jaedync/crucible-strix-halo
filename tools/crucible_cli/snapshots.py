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
EXTERNAL_ENGRAM = "external_engram.json"
EXTERNAL_ENGRAM_SHARD = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*\.safetensors")
MAX_EXTERNAL_ENGRAM_BYTES = 64 * 1024
DEEPSEEK_NUM_LAYERS = 40
HY4FLASH_ENGRAM_KEYS = tuple(f"model.layers.{n}.engram_layer.multi_head_embedding.embedding.weight"
                           for n in (1, 11, 21, 31))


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


def hy4flash_schema(config):
    """Legacy Hy4 uses the same model type but lacks the multimodal DFly schema."""
    return (config.get("model_type") == "hy_v4_flash"
            and config.get("architectures") == ["HYV4FlashForConditionalGeneration"]
            and isinstance(config.get("text_config"), dict) and isinstance(config.get("vision_config"), dict)
            and any(key.startswith("dfly_") for key in config))


def _external_engram_problems(folder, wanted, *, distinct=False):
    path = folder / EXTERNAL_ENGRAM
    try:
        info = os.stat(path)
    except OSError:
        return [f"{EXTERNAL_ENGRAM} (unreadable)"]
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0 or info.st_size > MAX_EXTERNAL_ENGRAM_BYTES:
        return [f"{EXTERNAL_ENGRAM} (invalid size or type)"]
    weight_map = (_json(path) or {}).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        return [f"{EXTERNAL_ENGRAM} (unreadable)"]
    if set(weight_map) != set(wanted):
        missing = [k for k in wanted if k not in weight_map]
        return [f"{k} in {EXTERNAL_ENGRAM}" for k in missing] or [f"{EXTERNAL_ENGRAM} (unexpected entries)"]
    names = set()
    for val in weight_map.values():
        if not isinstance(val, str) or ".." in val or not EXTERNAL_ENGRAM_SHARD.fullmatch(val):
            return [f"{EXTERNAL_ENGRAM} (a shard name is not valid)"]
        names.add(val)
    if distinct and len(names) != len(wanted):
        return [f"{EXTERNAL_ENGRAM} (expected distinct shards)"]
    return [n for n in sorted(names) if not (has(folder / n) or has(folder / "external_engram" / n))]


def _engram_problems(folder, config, weight_map):
    """Only DeepSeek-V4.1 can store Engram in the indexed model shards."""
    if hy4flash_schema(config) and (_json(folder / "crucible_pack.json") or {}).get("format") != "hy4-exl3-mc":
        if os.path.lexists(folder / EXTERNAL_ENGRAM):
            return _external_engram_problems(folder, HY4FLASH_ENGRAM_KEYS, distinct=True)
        return [] if has(folder / ENGRAM_TABLE) else [ENGRAM_TABLE]
    if config.get("model_type") not in ("deepseek_v41", "deepseek_v41_text"):
        return []
    raw_text = config.get("text_config")
    if raw_text is None:
        text = config
    elif isinstance(raw_text, dict):
        text = raw_text
    else:
        return ["config.json (invalid text_config)"]
    raw_num_layers = text.get("num_hidden_layers")
    if raw_num_layers is None:
        num_layers = DEEPSEEK_NUM_LAYERS
    elif type(raw_num_layers) is int and raw_num_layers > 0:
        num_layers = raw_num_layers
    else:
        return ["config.json (invalid num_hidden_layers)"]
    raw_layers = text.get("engram_layer_ids")
    if raw_layers is None:
        layers = (1, 14) if num_layers == DEEPSEEK_NUM_LAYERS else ()
    elif isinstance(raw_layers, list):
        if any(type(n) is not int or n < 0 or n >= num_layers for n in raw_layers) or len(set(raw_layers)) != len(raw_layers):
            return ["config.json (invalid engram_layer_ids)"]
        layers = raw_layers
    else:
        return ["config.json (invalid engram_layer_ids)"]
    if not layers:
        return []
    wanted = [f"layers.{n}.engram.{part}" for n in layers for part in ("embed.weight", "embed.scale")]
    if any(k.endswith((".engram.embed.weight", ".engram.embed.scale", ".engram.wkv.scale")) for k in weight_map):
        return [f"{key} in {INDEX}" for key in wanted if key not in weight_map]
    if os.path.lexists(folder / EXTERNAL_ENGRAM):
        return _external_engram_problems(folder, wanted)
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
        names += [folder / "tokenizer-compat/tokenizer.json", folder / "tiktoken.model", *folder.glob("*.tiktoken")]
    elif config.get("model_type") in ("deepseek_v41", "deepseek_v41_text"):
        names += [folder / "tokenizer-compat/tokenizer.json"]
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
