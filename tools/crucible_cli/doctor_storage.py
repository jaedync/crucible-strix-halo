"""The doctor checks of the disk: the space for the models and states, the state folder and the disk speed."""
import json
import mmap
import os
import random
import stat
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

from . import options, settings as settings_mod, state_root
from .doctor_base import GB, _gb, _server_alive
from .files import Sandbox

# Verdicts about what the state folder holds: a warning (the engine stops at start). Every other refusal fails the check,
# also "unreadable" (a parent folder or the path cannot be read: a path fault, review L4).
CONTENT_CODES = ("foreign", "contents-unreadable")
MEASURE_FILE = "disk-measure.json"
SLOW_WRITE_MBPS = 500
SLOW_READ_MBPS = 1000
STATE_100K_GB = 2.8   # a state of 100K tokens (docs/CONVERSATION_CACHE.md: about 26.5 KB a token and 150 MB a state)


ENGRAM_WORKERS = 16
ENGRAM_PAGE = 4096


def _small_object(path, limit):
    try:
        info = path.stat()
        if stat.S_ISREG(info.st_mode) and 0 < info.st_size <= limit:
            value = json.loads(path.read_bytes())
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, RecursionError):
        return {}
    return {}


def hy4flash_pack(s):
    """Recognize a saved snapshot or a pack passed directly as --models-dir, not legacy Hy4."""
    for folder in (getattr(s, "model_path", None), s.ckpt, s.models_dir):
        if not folder:
            continue
        root = Path(folder)
        cfg = _small_object(root / "config.json", 1 << 20)
        if (cfg.get("model_type") == "hy_v4_flash" and cfg.get("architectures") == ["HYV4FlashForConditionalGeneration"]
                and isinstance(cfg.get("text_config"), dict) and isinstance(cfg.get("vision_config"), dict)
                and any(key.startswith("dfly_") for key in cfg)
                and not (root / "crucible_pack.json").is_file()):
            return root, cfg
    return None


def _engram_files(root):
    manifest = root / "external_engram.json"
    if not manifest.exists():
        return [root / "ngram_embedding.safetensors"]
    weights = _small_object(manifest, 64 << 10).get("weight_map")
    if not isinstance(weights, dict) or len(weights) != 4:
        return []
    paths = []
    for layer in (1, 11, 21, 31):
        name = weights.get(f"model.layers.{layer}.engram_layer.multi_head_embedding.embedding.weight")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors") or "\x00" in name:
            return []
        paths.append(root / name if (root / name).is_file() else root / "external_engram" / name)
    return paths if len(set(paths)) == 4 else []


def measure_engram_reads(paths, reads=4096):
    """Read 16 MiB in random 4 KiB pages. Never report a page-cache hit rate as SSD throughput."""
    if not paths or not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
        return None
    with ExitStack() as stack:
        shards = []
        try:
            for path in paths:
                fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_DIRECT)
                stack.callback(os.close, fd)
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_size < ENGRAM_PAGE:
                    return None
                shards.append((fd, info.st_size // ENGRAM_PAGE))

            def worker(index):
                rng = random.Random(index)
                fd, pages = shards[index % len(shards)]
                with mmap.mmap(-1, ENGRAM_PAGE) as buf:
                    for _ in range(index, reads, ENGRAM_WORKERS):
                        if os.preadv(fd, [buf], rng.randrange(pages) * ENGRAM_PAGE) != ENGRAM_PAGE:
                            return False
                return True

            with ThreadPoolExecutor(max_workers=ENGRAM_WORKERS) as pool:
                start = time.monotonic()
                if not all(pool.map(worker, range(ENGRAM_WORKERS))):
                    return None
                return round(reads / max(time.monotonic() - start, 1e-6))
        except OSError:
            return None


def _engram_check(host, s, add, measure):
    pack = hy4flash_pack(s)
    if not pack:
        return
    title = "Hy4.1 NVMe Engram random reads"
    if not measure or _server_alive(host, s):
        add("engram-reads", title, "skip", "Run doctor with disk checks while the server is stopped.")
        return
    paths = _engram_files(pack[0])
    iops = measure_engram_reads(paths)
    if iops is None:
        add("engram-reads", title, "skip", "Check the Engram shards and direct I/O support.")
        return
    kind = "BF16" if len(paths) == 4 else "K4"
    detail = f"{kind}, Q={ENGRAM_WORKERS}, 4 KiB reads: {iops:,} IOPS ({iops * ENGRAM_PAGE / 1e6:.1f} MB/s)"
    add("engram-reads", title, "pass", detail)


def _state_usage(state_dir):
    """The state bytes of the identity folders, as "; states ..." ("" when there are none). The newest folder is the live
    one in most cases; the older ones are from old builds or settings. The disk limit covers them when no running engine
    uses them (docs/CONVERSATION_CACHE.md "The disk limit covers the whole state folder")."""
    usage = state_root.identity_usage(state_dir)
    if not usage:
        return ""
    total = sum(size for _, size in usage)
    if len(usage) == 1:
        return f"; states {_gb(total)} in 1 identity folder."
    return (f"; states {_gb(total)} in {len(usage)} identity folders: the newest {_gb(usage[0][1])}, older ones "
            f"{_gb(total - usage[0][1])} (old builds or settings). The limit covers the folders of stopped engines.")


def _disk_speed(host, s, add, measure, target=None, title=None, for_engram=False):
    """Item 8: the state or model folder's disk, measured one time (the result is saved in .crucible/disk-measure.json)."""
    target = Path(target if target is not None else s.state_dir)
    title = title or ("Disk speed of the model folder" if for_engram else "Disk speed of the state folder")
    record = s.work / MEASURE_FILE
    key = os.path.realpath(target)
    saved = None
    try:
        data = json.loads(record.read_text())
        saved = data if data.get("state_dir") == key else None
    except (OSError, ValueError, AttributeError):
        pass
    if saved is None:
        from .diskmeasure import SIZE
        why = ("not asked in this run (--no-disk-check, or doctor --for start)" if not measure else "the server runs" if _server_alive(host, s)
               else "less than 4 GB free" if host.disk_free(target) < 2 * SIZE
               else "no measure tool" if host.disk_measure is None else "")
        if why:
            add("disk-speed", title, "skip", f"not measured ({why})")
            return
        res = host.disk_measure(target, SIZE)
        if not res:
            add("disk-speed", title, "skip", "not measured: the file system does not take direct I/O")
            return
        saved = {"state_dir": key, "write_mbps": res["write_mbps"], "read_mbps": res["read_mbps"],
                 "at": time.strftime("%Y-%m-%d", time.localtime(host.clock()))}
        try:
            Sandbox([s.work]).write_json(record, saved)
        except (OSError, ValueError):
            pass
    w, r = saved["write_mbps"], saved["read_mbps"]
    if for_engram:
        detail = (f"write {w} MB/s, read {r} MB/s (measured {saved.get('at', '')}); "
                  "NVMe Engram streams model tables from this disk")
    else:
        detail = (f"write {w} MB/s, read {r} MB/s (measured {saved.get('at', '')}); at this read rate a 100K-token state "
                  f"({STATE_100K_GB} GB) in about {STATE_100K_GB * 1000 / max(r, 1):.1f} s")
    if w < SLOW_WRITE_MBPS or r < SLOW_READ_MBPS:
        fix = ("Move the model files to a faster NVMe SSD (--models-dir DIR)." if for_engram else
               "Use a folder on a faster SSD (--state-dir DIR) or keep the cache in memory (--no-state-dir).")
        add("disk-speed", title, "warn", detail + f"; slower than {SLOW_WRITE_MBPS} MB/s write or {SLOW_READ_MBPS} MB/s "
            "read: turns that come back start slowly, and full write queues refuse states", fix)
    else:
        add("disk-speed", title, "pass", detail)


def _same_disk(host, a, b):
    """True when the folders A and B (or their nearest parents that exist) are on one filesystem."""
    def device(path):
        path = Path(os.path.abspath(path))
        for folder in (path, *path.parents):
            try:
                return host.path_stat(folder).st_dev
            except OSError:
                continue
        return None
    return device(a) == device(b)


def _disk_model_check(host, s, add, state):
    title = "Disk space for the model"
    if state == "ok":
        add("disk-models", title, "pass", "the model is on the disk already")
        return
    free = host.disk_free(s.model_folder)
    detail = f"{_gb(free)} free; {s.model_name} needs about {s.spec.disk_gb} GB"
    if free >= s.spec.disk_gb * GB:
        add("disk-models", title, "pass", detail)
    else:
        add("disk-models", title, "fail", detail,
            f"Free about {s.spec.disk_gb} GB, or choose another folder: ./crucible setup --models-dir DIR", ("download",))


def _disk_ngram16_check(host, s, add, state):
    """The space for the 16-bit n-gram table. STATE is the state of the model on the disk."""
    if getattr(s, "ngram16", False) and not settings_mod.ngram16_ready(s):
        need_ng = options.NGRAM16_PEAK_GB * GB
        same = _same_disk(host, s.model_folder, s.ngram16_dir)
        if same and state != "ok":
            need_ng += s.spec.disk_gb * GB   # the pack is not on the disk yet and goes to the same disk
        free_ng = host.disk_free(s.ngram16_dir)
        what = f"the 16-bit n-gram table needs about {options.NGRAM16_PEAK_GB} GB at the peak" + \
            (f", and the model {s.spec.disk_gb} GB" if same and state != "ok" else "")
        if free_ng >= need_ng:
            add("disk-ngram16", "Disk space for the 16-bit n-gram table", "pass", f"{_gb(free_ng)} free; {what}")
        else:
            add("disk-ngram16", "Disk space for the 16-bit n-gram table", "fail", f"{_gb(free_ng)} free; {what}",
                f"Free {_gb(need_ng - free_ng)}, choose another folder (--models-dir DIR), or use --ngram16 no.", ("ngram16",))


def _state_dir_check(host, s, add, measure):
    """The space for the conversation cache, the state folder and the speed of its disk."""
    if s.state_dir is not None:
        free_state = host.disk_free(s.state_dir)
        want = s.state_disk_gib * 1024 ** 3
        usage = _state_usage(s.state_dir)
        if free_state >= want:
            add("disk-state", "Disk space for the conversation cache", "pass",
                f"{_gb(free_state)} free; limit {s.state_disk_gib} GiB{usage}")
        else:
            add("disk-state", "Disk space for the conversation cache", "warn",
                f"{_gb(free_state)} free; the limit is {s.state_disk_gib} GiB{usage}",
                "Lower the limit: ./crucible setup --state-disk-gib N, or use --no-state-dir.")
        home = Path(os.path.abspath(host.home))
        sd = Path(os.path.abspath(s.state_dir))
        problem = settings_mod.state_dir_problem(home, s.repo, sd)
        verdict = settings_mod.state_dir_verdict(home, s.repo, sd)
        if problem and verdict.code not in CONTENT_CODES:
            add("state-dir", "State folder", "fail", problem,
                "Use ./crucible setup --state-dir DIR with a private folder on a local SSD.", ("start",))
        elif problem and not (s.work / "server.pid").exists():
            add("state-dir", "State folder", "warn", f"{problem} The server stops at start if "
                "the folder holds a file that is not a Crucible state file", "Use a new, empty folder: ./crucible setup --state-dir DIR")
        else:
            add("state-dir", "State folder", "pass", str(sd))
        _disk_speed(host, s, add, measure)
    else:
        why = "--no-state-dir" if getattr(s, "no_state_dir", False) else "no state folder"
        if getattr(s, "state_off_yarn", False):
            why = settings_mod.yarn_state_reason(s)
        elif getattr(s, "state_off_ssd", False):
            why = "no local SSD detected for the default folder"
        add("state-dir", "State folder", "skip", f"the conversation cache stays in memory ({why})")
        if s.nvme_engram:
            _disk_speed(host, s, add, measure, target=s.model_folder, for_engram=True)
