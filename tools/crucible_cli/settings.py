"""One object for every choice of a run. Saved in .crucible/config.json so that start and doctor reuse it."""
import ipaddress
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import keyfile, machine, measured, options, packs, rocm, sidecars, snapshots, state_root
from .sidecars import file_sha256

UNSET = object()
# The state folder is owned by the engine, which refuses a folder that holds other files. So the proof that setup made
# the folder (or took an empty one) is a record in the work folder, never a file inside the state folder.
STATE_MARKER = "state-dir.json"
STATE_IDENTITY = state_root.IDENTITY
SAVED = ("model", "model_path", "pack", "models_dir", "state_dir", "port", "streams", "ctx", "state_disk_gib", "jobs", "bind", "api_key_file",
         "allowed_hosts", "layout", "short_streams", "short_ctx", "ngram16", "abliterated",
         "nemo_trunk", "state_write_gib_day", "no_state_dir")
# These choices belong to one model. A change of the family gives them their defaults again.
MODEL_CHOICES = ("model_path", "state_dir", "streams", "ctx", "layout", "short_streams", "short_ctx", "ngram16", "abliterated",
                 "nemo_trunk")

# One name for the Host list: a host name or an IPv4 address, or an IPv6 literal in brackets, then an optional port.
HOST_NAME = re.compile(r"(?:[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?|\[[0-9A-Fa-f:.]+\])(?::([0-9]{1,5}))?")


def host_name_ok(text):
    """True when TEXT is one name for the Host list (the server's --allowed-host). No list, no space, no scheme, no path."""
    match = HOST_NAME.fullmatch(text) if isinstance(text, str) else None
    return bool(match) and (match.group(1) is None or 0 < int(match.group(1)) <= 65535)


@dataclass
class Settings:
    repo: Path
    pack: str = packs.DEFAULT  # the Flash-Next pack; None with a model of another family
    models_dir: Path = None
    state_dir: Path = None
    port: int = 8790
    bind: str = "127.0.0.1"
    api_key_file: Path = None  # the path only; the key is never in settings. None: no key (private addresses only)
    streams: int = None
    ctx: int = None
    layout: str = "default"   # a name of measured.LAYOUTS; it sets streams, ctx, short_streams and short_ctx
    short_streams: int = 0
    short_ctx: int = 0
    state_disk_gib: int = 200
    state_write_gib_day: int = 300   # the SSD wear guard of the state folder (engine/runtime/state_disk.h, default 300)
    jobs: int = 1
    allowed_hosts: tuple = ()  # more Host names for the server (a reverse proxy's name); the loopback names are always there
    own_head_dir: Path = None  # part 5: where the user's own draft head lives (outside the repo); None = off
    runtime_lib: Path = None   # the library folder of the private ROCm runtime; None when the machine has a HIP runtime of its own
    ngram16: bool = False      # --ngram16: the 16-bit n-gram table (CRUCIBLE_PLE_BF16), built in the models folder
    abliterated: bool = False  # --abliterated: CRUCIBLE_ABLATE with CRUCIBLE_ABLATE_MODE=request (stock stays the default)
    ablation_dir: Path = None  # where the sidecar lives: outside the repo (tools/ablation_pack.py refuses the repo)
    nemo_trunk: str = sidecars.TRUNK_STOCK  # --nemo-trunk: the trunk weights of nemochonk
    trunk_root: Path = None    # where the full-k54 trunk lives: outside the repo, next to ablation_dir
    memory: object = None      # the machine.Fit of this machine (not saved); None: the measured 128 GB values
    state_off_yarn: bool = False  # a saved or default state folder that a YaRN context turned off (not saved; issue 17)
    no_state_dir: bool = False    # no state folder: --no-state-dir, or "none" to the folder question
    state_off_ssd: bool = False   # setup could not confirm a local SSD for the proposed folder (not saved)
    model: str = None             # a catalog alias or "none"; None: the model of the pack
    model_path: str = None        # the snapshot folder that crucible pull printed
    custom_models_dir: bool = False  # the user named models_dir (not saved: config.json has models_dir only then)
    hub_dir: Path = None          # the Hugging Face cache that crucible pull uses (not saved)
    base_python: str = "python3"  # the Python of this process, for serve.sh and the unit when there is no .venv (not saved)

    def __post_init__(self):
        self.repo = Path(self.repo)
        if self.model is None:
            self.model = packs.PACK_ALIASES[self.pack]
        self.pack = self.entry.bpw if self.flashnext else None
        self.custom_models_dir = self.models_dir is not None
        if self.models_dir is None:
            self.models_dir = self.repo / "models"
        self.allowed_hosts = tuple(self.allowed_hosts or ())
        if isinstance(self.api_key_file, str):
            self.api_key_file = Path(self.api_key_file)

    @property
    def entry(self):
        """The catalog entry of the model, or None for the choice "none"."""
        return packs.CATALOG_BY_ALIAS.get(self.model)

    @property
    def family(self):
        return self.entry.family if self.entry else None

    @property
    def flashnext(self):
        """True for the Flash-Next family (YaRN layouts, --ngram16 and own-head overlays)."""
        return self.family == packs.FLASHNEXT

    @property
    def paged_kv(self):
        """True when the model family uses the unified paged KV pool with disk spillover."""
        return bool(self.entry and self.entry.paged_kv)

    @property
    def nvme_engram(self):
        """True when the model family streams an Engram table from NVMe storage."""
        return bool(self.entry and self.entry.nvme_engram)

    @property
    def spec(self):
        if self.flashnext:
            return packs.PACKS[self.pack]
        e = self.entry
        return packs.Pack(e.bpw, e.revision, e.disk_gb, e.disk_gb) if e else None

    @property
    def model_folder(self):
        """The folder on the disk that gets the download."""
        return Path(self.hub_dir) if self.hub_dir is not None else Path(self.models_dir)

    @property
    def pack_folder(self):
        """Where setup put a Flash-Next pack before crucible pull did the download, or None."""
        return Path(self.models_dir) / self.spec.folder if self.flashnext else None

    @property
    def ckpt(self):
        """The folder of the model: a complete legacy pack folder, the saved snapshot, or the snapshot in the cache.
        None when nothing is on disk yet."""
        if self.entry is None:
            return None
        old = self.pack_folder
        if old is not None and packs.verify(old)[0] == "ok":
            return old
        if self.model_path and Path(self.model_path).is_dir():
            return Path(self.model_path)
        found = snapshots.find(self.hub_dir, self.entry) if self.hub_dir is not None else None
        if found is not None:
            return found
        return old if old is not None and old.is_dir() else None

    def model_state(self):
        """(state, detail): missing, incomplete or ok."""
        folder = self.ckpt
        if folder is None:
            return "missing", "not downloaded yet"
        return packs.verify(folder) if self.flashnext else snapshots.verify(folder)

    @property
    def model_name(self):
        """The model alias in a sentence."""
        return self.model

    @property
    def ngram16_dir(self):
        return Path(self.models_dir) / options.NGRAM16_FOLDER

    @property
    def ngram16_file(self):
        return self.ngram16_dir / options.NGRAM16_FILE

    @property
    def full_trunk(self):
        return self.model == sidecars.TRUNK_MODEL and self.nemo_trunk == sidecars.TRUNK_FULL

    @property
    def trunk_dir(self):
        return Path(self.trunk_root) / sidecars.TRUNK.folder

    @property
    def ablation_file(self):
        if self.model in sidecars.ABLATIONS:
            abl = sidecars.ABLATIONS[self.model]
            return Path(self.ablation_dir) / abl.source.folder / abl.file
        if self.pack == "4.05":
            return Path(self.ablation_dir) / options.ABL_405_FOLDER / options.ABL_405_FILE
        return Path(self.ablation_dir) / options.ABL_SOURCE_FOLDER / options.ABL_FILE

    @property
    def work(self):
        return self.repo / ".crucible"

    @property
    def venv(self):
        return self.repo / ".venv"

    @property
    def venv_python(self):
        return self.venv / "bin" / "python"

    @property
    def launch_python(self):
        """The Python for serve.sh and the unit. Both use the standard library only, so .venv is not necessary."""
        return self.venv_python if self.venv_python.exists() else Path(self.base_python)

    @property
    def needs_venv(self):
        """The 16-bit table and the sidecars of Flash-Next and Qwen4 run Python programs with packages."""
        return self.ngram16 or (self.abliterated and self.model != sidecars.TRUNK_MODEL)

    @property
    def engine(self):
        return self.repo / "build" / "engine" / "crucible"

    @property
    def server(self):
        """The Rust server: the make output, or the one of cargo."""
        built, cargo = self.repo / "build/crucible", self.repo / "rust/target/release/crucible"
        return built if built.exists() or not cargo.exists() else cargo

    @property
    def plugin(self):
        """The engine plugin of the family. The server finds it by this name."""
        return self.repo / "build/lib" / f"libcrucible_{self.family}.so" if self.entry else None

    @property
    def base_url(self):
        """Where this machine reaches the server. A wildcard bind (0.0.0.0, ::) is reached by loopback."""
        ip = keyfile.address(self.bind)
        if ip.is_unspecified:
            ip = ipaddress.ip_address("127.0.0.1" if ip.version == 4 else "::1")
        return f"http://{'[%s]' % ip if ip.version == 6 else ip}:{self.port}"

    def to_json(self):
        out = {}
        for key in SAVED:
            value = getattr(self, key)
            out[key] = str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value
        if not self.custom_models_dir:
            out["models_dir"] = None
        return out


def ngram16_ready(s):
    """True when the 16-bit table is complete: the size and the sha256 record that the build wrote (it is not read again)."""
    f = s.ngram16_file
    try:
        if f.is_symlink() or f.stat().st_size != options.NGRAM16_BYTES:
            return False
        return Path(str(f) + ".sha256").read_text().split()[0] == options.NGRAM16_SHA256
    except (OSError, IndexError):
        return False


def ablation_ready(s, path=None, pack=None):
    """True when the sidecar of the model (or PATH for PACK) is a plain file with the sha256 that the engine pins."""
    path = Path(path or s.ablation_file)
    if s.model in sidecars.ABLATIONS:
        return sidecars.pinned(path, sidecars.ABLATIONS[s.model].sha256)
    try:
        return not path.is_symlink() and path.is_file() and file_sha256(path) == options.ABL_SHA256[pack or s.pack]
    except (OSError, KeyError):
        return False


ENGINE_WRITE_GIB_DAY = 300   # the engine's default of --state-disk-write-gib-per-day (engine/runtime/state_disk.h)


def write_limit_line(s):
    """One line about the SSD wear guard: the most that the state folder writes in a day and in a year."""
    n = s.state_write_gib_day
    if n == 0:
        return "state writes: none (--state-write-gib-day 0: the state folder is read only)"
    tb = n * 1024 ** 3 * 365 / 1e12
    return (f"state writes: at most {n} GiB a day ({tb:.0f} TB a year); compare with the TBW of your SSD "
            "(--state-write-gib-day N)")


def ledger_today(state_dir, now):
    """Bytes that the state folder wrote today across the paged pool and legacy cache ledgers (local day)."""
    import time
    lt = time.localtime(now)
    today_iso = time.strftime("%Y-%m-%d", lt)
    today_compact = time.strftime("%Y%m%d", lt)
    total = 0
    base = Path(state_dir)
    for rel, expected in (("write-ledger", (today_iso,)), ("kv_pages_v1/write-ledger", (today_compact, today_iso))):
        try:
            day, count = (base / rel).read_text().split()[:2]
            if day in expected:
                total += int(count)
        except (OSError, ValueError):
            pass
    return total


def load_saved(repo):
    try:
        return json.loads((Path(repo) / ".crucible/config.json").read_text())
    except (OSError, ValueError):
        return {}


def saved_model(repo, saved=None):
    """The model of the last setup: the alias, "none", or None when this checkout has no choice yet.
    A config without the word model is from a release that had the Flash-Next packs only. With no config, the state file
    of a stopped setup names the model."""
    saved = load_saved(repo) if saved is None else saved
    if not saved:
        try:
            saved = json.loads((Path(repo) / ".crucible/setup-state.json").read_text())
        except (OSError, ValueError):
            saved = {}
    if not isinstance(saved, dict) or not saved:
        return None
    model = saved.get("model") or packs.PACK_ALIASES.get(saved.get("pack") or "")
    if model is None and "steps" not in saved:
        model = packs.PACK_ALIASES[packs.DEFAULT]
    return model if model == packs.NONE or model in packs.CATALOG_BY_ALIAS else None


def flashnext_options(kw):
    """The options in KW that only a Flash-Next model has."""
    return [flag for flag, given in (("--layout", kw.get("layout") is not None), ("--ngram16 yes", kw.get("ngram16"))) if given]


def _implied_model(kw, fit):
    """The model that an option names when nothing else does."""
    if kw.get("nemo_trunk") == sidecars.TRUNK_FULL:
        return sidecars.TRUNK_MODEL
    return packs.PACK_ALIASES[fit.pack] if flashnext_options(kw) or kw.get("abliterated") else packs.NONE


def _pick_model(kw, repo, saved, fit):
    """--model, else --pack, else the saved model, else the model that an option names (the commands of the releases
    before --model), else "none"."""
    model, pack = kw.get("model"), kw.get("pack")
    by_pack = packs.PACK_ALIASES[pack] if pack is not None else None
    if model is not None and by_pack not in (None, model):
        raise ValueError(f"--pack {pack} is the model {by_pack}, not {model}. Use --model only.")
    return model or by_pack or saved_model(repo, saved) or _implied_model(kw, fit)


def _refuse_options(model, flashnext, kw):
    """Stop for an option that MODEL does not have."""
    for flag in () if flashnext else flashnext_options(kw):
        raise ValueError(f"{flag} is for the Flash-Next models only ({', '.join(packs.PACK_ALIASES.values())}), "
                         f"not for {model}.")
    if kw.get("abliterated") and model not in sidecars.ABLITERATED_MODELS:
        raise ValueError(f"--abliterated yes is for {', '.join(sidecars.ABLITERATED_MODELS)}, not for {model}. "
                         "See docs/ABLITERATED.md.")
    if kw.get("nemo_trunk") == sidecars.TRUNK_FULL and model != sidecars.TRUNK_MODEL:
        raise ValueError(f"--nemo-trunk {sidecars.TRUNK_FULL} is for {sidecars.TRUNK_MODEL} only, not for {model}.")


def _carried(saved, before, model, flashnext):
    """The saved values that hold for MODEL. The model choices hold for the same model and between Flash-Next packs. From
    "none" the values that the user set hold."""
    values = {k: saved[k] for k in SAVED if k in saved and k not in ("model", "pack")}
    old = packs.CATALOG_BY_ALIAS.get(before)
    if before == model:
        return values
    if before in (None, packs.NONE):
        return {k: v for k, v in values.items() if v is not None}
    values.pop("model_path", None)
    if flashnext and old is not None and old.family == packs.FLASHNEXT:
        return values
    return {k: v for k, v in values.items() if k not in MODEL_CHOICES}


def build(repo, host, **kw):
    """Defaults, then the saved config, then the flags that the user gave (UNSET or None means not given)."""
    saved = load_saved(repo)
    fit = machine.of_host(host)
    model = _pick_model(kw, repo, saved, fit)
    entry = packs.CATALOG_BY_ALIAS.get(model)
    flashnext = entry is not None and entry.family == packs.FLASHNEXT
    paged_kv = bool(entry and entry.paged_kv)
    # All families delegate UMA auto-fit (streams, ctx) to crucible serve unless explicitly configured.
    values = {"streams": None, "ctx": None}
    before = saved_model(repo, saved)
    values.update(_carried(saved, before, model, flashnext))
    for key, value in kw.items():
        if value is not UNSET and value is not None:
            values[key] = value
    if "model" not in saved and kw.get("models_dir") is None and values.get("models_dir") == str(Path(repo) / "models"):
        values["models_dir"] = None  # an older release saved its default folder; the default is the Hugging Face cache now
    values["model"], values["pack"] = model, entry.bpw if flashnext else None
    _refuse_options(model, flashnext, kw)
    if model not in sidecars.ABLITERATED_MODELS:
        values["abliterated"] = False  # a saved yes of another Flash-Next pack
    if model == sidecars.TRUNK_MODEL:
        if kw.get("nemo_trunk") is None:
            # Keep stock for legacy config.json files (v0.52.0..v0.54.0) that lack nemo_trunk so start/doctor never break.
            if saved and before == sidecars.TRUNK_MODEL:
                if saved.get("nemo_trunk") != sidecars.TRUNK_FULL:
                    values["nemo_trunk"] = sidecars.TRUNK_STOCK
            else:
                values["nemo_trunk"] = sidecars.TRUNK_FULL
    else:
        values["nemo_trunk"] = sidecars.TRUNK_STOCK
    layout = kw.get("layout")
    if layout is not None:
        if layout not in measured.LAYOUTS:
            raise ValueError(f"--layout must be one of {', '.join(measured.LAYOUTS)}, not {layout!r}.")
        if layout != "default" and (kw.get("streams") is not None or kw.get("ctx") is not None):
            raise ValueError(f"--layout {layout} sets the sessions and the context; do not give --streams or --ctx with it.")
        streams = kw.get("streams")
        ctx = kw.get("ctx")
        if layout == "default":
            values["streams"], values["ctx"], values["short_streams"], values["short_ctx"] = streams, ctx, 0, 0
        else:
            values["streams"], values["ctx"], values["short_streams"], values["short_ctx"] = machine.layout_choice(fit, layout)
    elif kw.get("streams") is not None or kw.get("ctx") is not None:
        values["layout"], values["short_streams"], values["short_ctx"] = "default", 0, 0  # own sizes: no short class
    api_key = values.pop("api_key", None)
    state_dir = values.pop("state_dir", UNSET)
    explicit_state = kw.get("state_dir") not in (None, UNSET)
    # The user's choice of no folder: --no-state-dir now, or a saved one that no --state-dir now replaces.
    no_state = bool(kw.get("no_state_dir")) or (saved.get("no_state_dir") is True and not explicit_state)
    values.pop("no_state_dir", None)
    native_ctx = entry.native_ctx if entry is not None else measured.PLAIN_CTX
    if not paged_kv and not explicit_state and state_dir is UNSET:
        state_dir = None  # static-slot families and "none" get a state folder only when the user names one
    if (paged_kv and state_dir is None and not explicit_state and not no_state
            and int(saved.get("ctx") or 0) > native_ctx):
        state_dir = UNSET  # the saved "no folder" came from a YaRN layout: a plain layout gets the default folder back
    s = Settings(repo=Path(repo), memory=fit, no_state_dir=no_state, **values)
    xdg = host.env.get("XDG_DATA_HOME")
    data = (Path(xdg) if xdg else Path(host.home) / ".local/share") / "crucible"
    s.own_head_dir, s.ablation_dir, s.trunk_root = data / "own-head", data / "ablation", data / "trunk"
    if isinstance(s.models_dir, str):
        s.models_dir = Path(s.models_dir)
    s.hub_dir = s.models_dir if s.custom_models_dir else snapshots.hub_dir(host.env, host.home)
    s.base_python = host.python_exe
    rt = rocm.detect(host, s.work)
    s.runtime_lib = rt.lib if rt.source == "private" else None   # a system runtime always wins
    # None preserves the saved choice. Public and wildcard binds still need a key.
    if api_key is False:
        if not keyfile.is_private_bind(s.bind):
            raise ValueError("Without an API key, listen on a private address. Set --api-key or change --bind.")
        s.api_key_file = None  # keep the file on disk, but stop using it
    elif s.api_key_file is None and (api_key is True or not keyfile.is_private_bind(s.bind)):
        s.api_key_file = keyfile.default_path(host)
    if no_state:
        s.state_dir = None
    elif state_dir is UNSET:
        s.state_dir = Path(host.home) / ".cache/crucible/states"
    else:
        s.state_dir = Path(state_dir).expanduser() if state_dir else None
    if entry is not None and (s.ctx or 0) > native_ctx:
        # YaRN: the server refuses --state-dir above native_ctx, so the cache stays in memory. A folder on the command
        # line is refused here, before setup changes anything; a saved or default folder is turned off with a reason.
        if not no_state and explicit_state:
            raise ValueError(_state_dir_yarn_refusal(native_ctx))
        s.state_off_yarn = s.state_dir is not None
        s.state_dir = None
    elif state_dir is UNSET and s.state_dir is not None and not host.is_local_ssd(s.state_dir):
        # Only the proposed folder needs a local SSD. Keep explicit and saved paths.
        s.state_off_ssd = True
        s.state_dir = None
    return s


def _state_dir_yarn_refusal(native_ctx):
    if native_ctx == measured.PLAIN_CTX:
        return STATE_DIR_YARN_REFUSAL
    return (f"Crucible cannot use --state-dir with a context above {native_ctx:,} tokens a session, "
            "because the engine then uses YaRN and keeps the conversation states in memory. "
            f"Remove --state-dir, or use a context of {native_ctx:,} or less (--ctx {native_ctx}).")


YARN_STATE_REASON = f"contexts above {measured.PLAIN_CTX:,} tokens keep states in memory"
# Setup and doctor refuse --state-dir with a YaRN context with this text; install.sh has the same text
# (tests/test_install_sh.py pins the two equal). Two sentences of 25 words or fewer (ASD-STE100).
STATE_DIR_YARN_REFUSAL = (f"Crucible cannot use --state-dir with a context above {measured.PLAIN_CTX:,} tokens a session, "
                          "because the engine then uses YaRN and keeps the conversation states in memory. "
                          f"Remove --state-dir, or use a context of {measured.PLAIN_CTX:,} or less "
                          f"(--layout default or --ctx {measured.PLAIN_CTX}).")


def yarn_state_reason(s):
    """Reason why a YaRN context keeps conversation states in memory, formatted from the model's native_ctx."""
    native_ctx = s.entry.native_ctx if getattr(s, "entry", None) is not None else measured.PLAIN_CTX
    return f"contexts above {native_ctx:,} tokens keep states in memory"


def _no_folder(s):
    """The words "no state folder", with the reason when a YaRN context turned off a saved or default folder."""
    return "no state folder" + (f": {yarn_state_reason(s)}" if getattr(s, "state_off_yarn", False) else "")


def memory_only_line(s):
    """The status line of a conversation cache with no state folder."""
    return f"conversation cache: in memory only ({_no_folder(s)})"


def stop_note(s):
    """What a stop message says about the conversation states. They reach the disk only when a state folder is on."""
    if getattr(s, "state_dir", None) is None:
        return f"The conversation cache is in memory only ({_no_folder(s)}), so it is lost."
    return "It saves its conversation states first; this can take a minute."


def state_dir_verdict(home, repo, path, look_inside=False):
    """The verdict of the engine rule on PATH as the state folder (tools/crucible_cli/state_root.py, the host copy of
    engine/runtime/state_root.h). A folder that setup recorded as its own is accepted with what it holds, unless
    LOOK_INSIDE (uninstall: remove only what the engine writes)."""
    owned = False if look_inside else state_owned(repo, path)
    return state_root.state_root_verdict(os.path.abspath(path), home=home, contents=not owned)


def state_dir_problem(home, repo, path, look_inside=False):
    """The one check of the state folder (cache folder item 2): setup, doctor and uninstall use it. None when PATH may be the
    state folder, else the sentence that says why not. The folder may be anywhere that only this user (or root) can change
    (Nov 12), but not a system folder or the home folder itself."""
    verdict = state_dir_verdict(home, repo, path, look_inside=look_inside)
    return None if verdict.ok else verdict.message


def state_folder_problem(path, owned=False):
    """The same rule without a home folder: None when PATH may be the state folder, else the sentence that says why not.
    A folder that setup made before (OWNED) is accepted with what it holds."""
    verdict = state_root.state_root_verdict(os.path.abspath(path), contents=not owned)
    return None if verdict.ok else verdict.message


def state_marker_path(repo):
    return Path(repo) / ".crucible" / STATE_MARKER


def state_owned(repo, state):
    """True when setup recorded STATE as its own state folder (the same real path, a plain file as the record)."""
    marker = state_marker_path(repo)
    try:
        if marker.is_symlink() or not marker.is_file():
            return False
        recorded = json.loads(marker.read_text()).get("state_dir")
    except (OSError, ValueError, AttributeError):
        return False
    return isinstance(recorded, str) and recorded == os.path.realpath(state)


def state_marker_text(state):
    return json.dumps({"state_dir": os.path.realpath(state), "made_by": "crucible setup"}) + "\n"
