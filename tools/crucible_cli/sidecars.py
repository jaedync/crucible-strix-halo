"""The pinned sidecars of ./crucible setup: the abliteration files of NemoChonk and Qwen4, and the full-k54 trunk.

Each file has a pinned revision, size and sha256. The download uses the standard library only, sends no token, and moves a
file to its name only after the check. The Flash-Next sidecar has its own step (steps.py)."""
import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .files import OutsideRoots, new_file

HUB = "https://huggingface.co"
RATE_BYTES_S = 60_000_000      # the most that one download takes from the network
FREE_MARGIN = 1_000_000_000    # free disk that a download leaves
QUICK_HASH_BYTES = 1 << 24     # the doctor hashes files up to this size; the engine hashes the trunk weights at its start


class SidecarFailed(Exception):
    pass


@dataclass(frozen=True)
class PinnedFile:
    path: str     # in the repository
    size: int
    sha256: str

    @property
    def name(self):
        return self.path.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str
    folder: str   # the name of the local folder
    files: tuple  # the license text goes with each copy

    @property
    def size(self):
        return sum(f.size for f in self.files)


@dataclass(frozen=True)
class Ablation:
    source: Source
    file: str       # the file for --ablate
    sha256: str     # the value that the engine pins for this checkpoint
    pack: str = None  # tools/qwen4_heretic_sidecar.py convert --pack; None: the download is the sidecar


MISTRAL_LICENSE = "Mistral 5 Ecosystem Open-Weight License"
MISTRAL_LICENSE_FILE = PinnedFile("LICENSE.md", 3010, "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b")

NEMOCHONK_ABL = Source(
    "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored", "ebe02149e9b716be26b00563031bbeed35c69ba2", MISTRAL_LICENSE,
    "openuncensored-nemochonk-ebe0214",
    (PinnedFile("abliteration_edit.safetensors", 1_036_800, "29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b"),
     MISTRAL_LICENSE_FILE))
QWEN4_DELTA = Source(
    "davetha/Qwen4-35B-A3B-Heretic", "5c6958c207730184257aca3057904f19d7d46762", "Apache-2.0", "davetha-qwen4-heretic-5c6958c",
    (PinnedFile("delta/qwen4-35b-a3b-heretic-delta.safetensors", 17_640_832,
                "48bfa4b62ef529ad51ea5c4a38d35ae23fa42d80d79e7a42f2662761b6e609a2"),
     PinnedFile("LICENSE", 11_544, "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a")))
TRUNK = Source(
    "jaedynch/NemoChonk-Nano-95B-A7B-EXL3-full-k54", "5ee92c6adbe501a6d158f3af1b174dc5d4ad2442", MISTRAL_LICENSE,
    "nemochonk-full-k54-5ee92c6",
    (PinnedFile("trunk.safetensors", 1_880_072_384, "683a52e25bbebbaf5e4cd2ace8be47986b422e7d3fcb2db95143955946217d4c"),
     PinnedFile("trunk.safetensors.index.json", 86_123, "4a781d83a9418ba0feb57074394c07d2a2badd3b7f9a9f30d651d1878564b849"),
     MISTRAL_LICENSE_FILE))

# The 11 base tensors that the Qwen4 conversion reads (BASE_SHA256 of tools/qwen4_heretic_sidecar.py). The revision fixes
# the place of each tensor, so no index is read: (layer, shard, first byte).
QWEN4_BASE_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
QWEN4_BASE_FILE = "qwen4-base-shared-down.safetensors"
QWEN4_BASE_SHA256 = "9ef82be71334d8ccdb1d78e6e3b22e9a3bfbd73b0320748f905ad2c090b8aab9"
QWEN4_BASE_SHAPE = (2048, 512)  # BF16
QWEN4_BASE_TENSORS = (
    (20, 31, 223_861_184), (21, 32, 2_676_963_192), (22, 32, 2_718_283_640), (23, 32, 2_741_450_616),
    (24, 33, 586_578_968), (25, 33, 657_095_768), (26, 33, 731_807_192), (27, 33, 746_552_792), (28, 33, 816_153_944),
    (29, 33, 902_629_080), (30, 31, 262_990_272))

ABLATIONS = {
    "nemochonk": Ablation(NEMOCHONK_ABL, "abliteration_edit.safetensors",
                          "29b6c8b38d933396b2500a77ba1e0b3b6dd9c976b20017ec9aa3bc589165466b"),
    "qwen4": Ablation(QWEN4_DELTA, "qwen4-heretic-davetha-exl3-4.08bpw-hq.safetensors",
                      "8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af", "408"),
    "qwen4-5.05": Ablation(QWEN4_DELTA, "qwen4-heretic-davetha-exl3-5.05bpw.safetensors",
                           "2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece", "505"),
}
# The models that --abliterated yes takes. The engine has no reviewed pin for flash-next-4.18 and qwen4-4.5.
ABLITERATED_MODELS = (*ABLATIONS, "flash-next", "flash-next-96g")
TRUNK_MODEL = "nemochonk"
TRUNK_STOCK, TRUNK_FULL = "stock", "full-k54"


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pinned(path, sha256, size=None):
    """True when PATH is a plain file (no link) with the pinned SHA256."""
    path = Path(path)
    try:
        return (not path.is_symlink() and path.is_file() and size in (None, path.stat().st_size)
                and file_sha256(path) == sha256)
    except OSError:
        return False


def complete(source, folder, quick=False):
    """True when FOLDER holds each file of SOURCE. QUICK: a file above QUICK_HASH_BYTES needs only its size."""
    def ok(f):
        path = Path(folder) / f.name
        if quick and f.size > QUICK_HASH_BYTES:
            try:
                return not path.is_symlink() and path.is_file() and path.stat().st_size == f.size
            except OSError:
                return False
        return pinned(path, f.sha256, f.size)
    return not Path(folder).is_symlink() and all(ok(f) for f in source.files)


def _hub(env):
    """The address of the hub. The value of HF_ENDPOINT can hold a password, so no message shows it."""
    base = (env.get("HF_ENDPOINT") or HUB).rstrip("/")
    try:
        parts = urlsplit(base)
        good = parts.scheme == "https" and parts.hostname and "@" not in parts.netloc and not (parts.query or parts.fragment)
    except ValueError:
        good = False
    if not good:
        raise SidecarFailed("HF_ENDPOINT must be an https:// address with no user name and no password.")
    return base


def _get(host, url, out, name, size, start=None):
    """Write SIZE bytes of URL to OUT, from byte START when it is given."""
    end = None if start is None else start + size - 1
    status, written = host.http.download(url, out, start, end, timeout=60, limit=size, rate=RATE_BYTES_S)
    if status != (200 if start is None else 206) or written != size:
        reason = f"HTTP {status}" if status not in (0, 200, 206) else f"{written} of {size} bytes"
        raise SidecarFailed(f"the download of {name} stopped ({reason}). Check the network, then run setup again.")


def _save(box, path, sha256, fill):
    """Make PATH with FILL(file). The final name never holds unchecked bytes."""
    with new_file(box.check(path.parent) / path.name) as out:
        fill(out)
        out.flush()
        if not pinned(out.name, sha256):
            raise SidecarFailed(f"{path.name} does not have the pinned sha256 {sha256[:16]}... The download was removed.")


def fetch(host, box, source, folder):
    """Download the files of SOURCE that FOLDER does not have yet. Returns False when each file was there.
    Raises SidecarFailed."""
    folder = Path(folder)
    if folder.is_symlink():
        raise SidecarFailed(f"{folder} is a symbolic link. Remove the link, then run setup again.")
    missing = [f for f in source.files if not pinned(folder / f.name, f.sha256, f.size)]
    if not missing:
        return False
    need = sum(f.size for f in missing) + FREE_MARGIN
    base = _hub(host.env)
    try:
        box.mkdir(folder)
        free = host.disk_free(folder)
        if free < need:
            raise SidecarFailed(f"{folder} needs {need / 1e9:.1f} GB of free disk, and {free / 1e9:.1f} GB is free.")
        for f in missing:
            url = f"{base}/{source.repo}/resolve/{source.revision}/{f.path}"
            _save(box, folder / f.name, f.sha256, lambda out, f=f, url=url: _get(host, url, out, f.name, f.size))
    except (OSError, OutsideRoots) as exc:
        raise SidecarFailed(f"cannot write {folder}: {exc}") from None
    return True


def qwen4_base_header():
    """The safetensors header of the base file: the pinned sha256 covers these bytes too."""
    size = 2 * QWEN4_BASE_SHAPE[0] * QWEN4_BASE_SHAPE[1]
    header = {"__metadata__": {"source": f"{QWEN4_BASE_REPO}@{QWEN4_BASE_REVISION}", "tool": "tools/qwen4_heretic_sidecar.py"}}
    for i, (layer, _, _) in enumerate(QWEN4_BASE_TENSORS):
        header[f"model.language_model.layers.{layer}.mlp.shared_expert.down_proj.weight"] = {
            "dtype": "BF16", "shape": list(QWEN4_BASE_SHAPE), "data_offsets": [i * size, (i + 1) * size]}
    text = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(text)) + text


def fetch_qwen4_base(host, box, path):
    """Range-read the base tensors (23 MB) into the file PATH. Raises SidecarFailed."""
    path = Path(path)
    if pinned(path, QWEN4_BASE_SHA256):
        return
    base = f"{_hub(host.env)}/{QWEN4_BASE_REPO}/resolve/{QWEN4_BASE_REVISION}"
    size = 2 * QWEN4_BASE_SHAPE[0] * QWEN4_BASE_SHAPE[1]

    def fill(out):
        out.write(qwen4_base_header())
        for _, shard, start in QWEN4_BASE_TENSORS:
            _get(host, f"{base}/model-{shard:05d}-of-00033.safetensors", out, path.name, size, start)
    try:
        box.mkdir(path.parent)
        _save(box, path, QWEN4_BASE_SHA256, fill)
    except (OSError, OutsideRoots) as exc:
        raise SidecarFailed(f"cannot write {path}: {exc}") from None


def install_ablation(host, s, box, open_log):
    """The sidecar of a NemoChonk or Qwen4 model. Raises SidecarFailed."""
    abl = ABLATIONS[s.model]
    folder = s.ablation_file.parent
    fetch(host, box, abl.source, folder)
    if abl.pack is None:
        return
    base = folder / QWEN4_BASE_FILE
    delta = folder / abl.source.files[0].name
    fetch_qwen4_base(host, box, base)
    argv = [str(s.venv_python), str(s.repo / "tools/qwen4_heretic_sidecar.py"), "convert", str(delta), str(base), str(folder),
            "--pack", abl.pack, "--sidecar-only"]
    try:
        res = host.runner.run(argv, cwd=s.repo, log=open_log())
        if res.rc == 0 and pinned(s.ablation_file, abl.sha256):
            return
        box.unlink(s.ablation_file, missing_ok=True)
    except (OSError, OutsideRoots) as exc:
        raise SidecarFailed(f"cannot write {folder}: {exc}") from None
    raise SidecarFailed(f"{abl.file} was not made with the pinned sha256 (log: {s.work / 'abliterated.log'}). "
                        + res.out[-300:])
