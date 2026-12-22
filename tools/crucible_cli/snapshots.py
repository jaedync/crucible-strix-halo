"""The Hugging Face cache folder of a catalog model. crucible pull fills it; this module only reads.

The rules are the ones of rust/crucible-server/src/cli/hf_hub.rs: HF_HUB_CACHE, else HF_HOME/hub, else
~/.cache/huggingface/hub; models--ORG--NAME/refs/REVISION holds the commit; snapshots/COMMIT holds the files."""
import json
import re
from pathlib import Path

COMMIT = re.compile(r"[0-9a-f]{40}")
CONFIGS = ("config.json", "config.k8.json", "params.json")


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


def verify(folder):
    """(state, detail) of a model folder, as packs.verify gives it for a Flash-Next pack."""
    folder = Path(folder)
    if not folder.is_dir():
        return "missing", "not downloaded yet"
    problems = [] if any((folder / n).is_file() for n in CONFIGS) else ["config.json"]
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            shards = []
            problems.append("model.safetensors.index.json (unreadable)")
        problems += [s for s in shards if not (folder / s).is_file()]
    elif not any(folder.glob("*.safetensors")):
        problems.append("the weight files (*.safetensors)")
    if problems:
        return "incomplete", "missing or incomplete: " + ", ".join(problems)
    return "ok", "all files are present"
