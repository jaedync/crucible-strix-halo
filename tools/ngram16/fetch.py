#!/usr/bin/env python3
"""Fetch the source files of the 16-bit n-gram table and build the BF16 file, in one command.

Usage:
  fetch.py [--model {flashnext,qwen4}] [--out DIR] [--dry-run] [--delete-source] [--rate-mb 100]

Steps:
  1. Read model.safetensors.index.json of the selected model at its fixed revision and
     pick only the files that hold *.ngram_embedding.shard_*.weight tensors.
  2. Print the files and the download size. Stop if the disk has too little free space
     (downloads that are still missing + the output file). --dry-run stops here.
  3. Download the files into DIR/src (a stopped download resumes), check the sha256 of each one against
     the model's pinned list (a bad file is removed: run again to fetch it again), run convert.py,
     and check the size and the sha256 of DIR/ngram_embedding_bf16.safetensors.
  4. Print the two environment lines for the engine. --delete-source also removes the
     downloaded files in DIR/src, but only after the checks pass. After a normal run, run the
     command again with --delete-source: it checks the finished file again and then deletes.

Needs the Python package huggingface_hub for the download (not for --dry-run).
Exit codes: 0 ok, 2 refused before the work (disk, memory, existing output, bad input),
3 stopped by --stop-at or an incomplete download (run again to resume), 4 the output failed its checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import convert  # noqa: E402

REPO = "Qwen/Qwen3.8-Flash-Next"
REVISION = "de4b8e4d43b917e7706784d8bb445c9af86a3540"
# 8 + header + 320,001,536 rows x 160 x 2 bytes; the sha256 is that of the converted file.
OUT_BYTES = 102_400_496_832
OUT_SHA256 = "71205584be130551594a3e1f43949f47c576a3cc65486f1e51f4e7ba45fa42be"
QWEN4_REPO = "Qwen/Qwen4-35B-A3B"
QWEN4_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
# 5,312 header bytes + 128 shards x 1,250,028 rows x 128 BF16 values.
QWEN4_OUT_BYTES = 40_960_922_816
OUT_NAME = "ngram_embedding_bf16.safetensors"
NGRAM_MARK = ".ngram_embedding.shard_"
HF = "https://huggingface.co"
PINS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.sha256")
QWEN4_PINS = os.path.join(os.path.dirname(PINS), "sources-qwen4.sha256")
VERIFIED = ".verified.json"   # in DIR/src: name -> [size, mtime_ns, sha256] of each file that passed its check
TIMEOUT_S = 60
GB = 1e9


def http_get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "crucible-ngram16-fetch"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def pick_files(index: dict) -> list[str]:
    """The files of the index that hold at least one n-gram shard tensor, sorted by name."""
    files = {f for key, f in index["weight_map"].items() if NGRAM_MARK in key and key.endswith(".weight")}
    if not files:
        raise ValueError("the index has no *.ngram_embedding.shard_*.weight tensor")
    for name in files:
        # A name from the network becomes a path under src, so it must stay a plain file name.
        if os.path.isabs(name) or "/" in name or "\\" in name or ".." in name:
            raise ValueError(f"unsafe file name in the index: {name!r}")
    return sorted(files)


def load_pins(path: str | None = None) -> dict[str, str]:
    """The sha256 of each source file (from the Hugging Face file list of that revision, kept in the repo).
    Raises OSError when the file cannot be read and ValueError for a line that is not `<sha256> <name>`."""
    path = PINS if path is None else path
    pins = {}
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 2 or len(parts[0]) != 64 or any(c not in "0123456789abcdef" for c in parts[0]):
                raise ValueError(f"line {number} is not '<sha256> <file name>'")
            pins[parts[1]] = parts[0]
    return pins


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check_sources(src: str, files: list[str], pins: dict[str, str]) -> list[str]:
    """Check the sha256 of each downloaded file. A file that fails is removed. Returns the names that failed.
    A file that passed before (same size and time in the record) is not read again."""
    record_path = os.path.join(src, VERIFIED)
    try:
        with open(record_path) as f:
            record = json.load(f)
    except (OSError, ValueError):
        record = {}
    bad = []
    for name in files:
        path = os.path.join(src, name)
        st = os.stat(path)
        if record.get(name) == [st.st_size, st.st_mtime_ns, pins[name]]:
            continue
        if file_sha256(path) != pins[name]:
            bad.append(name)
            record.pop(name, None)
            os.unlink(path)
            continue
        record[name] = [st.st_size, st.st_mtime_ns, pins[name]]
    with open(record_path + ".tmp", "w") as f:
        json.dump(record, f)
    os.replace(record_path + ".tmp", record_path)
    return bad


def plan_sizes(files: list[str], tree: list[dict]) -> list[tuple[str, int]]:
    sizes = {t["path"]: t["size"] for t in tree if t.get("type", "file") == "file" and "size" in t}
    missing = [f for f in files if f not in sizes]
    if missing:
        raise ValueError(f"no size in the file listing for {', '.join(missing[:3])}")
    return [(f, sizes[f]) for f in files]


def remaining_download(plan: list[tuple[str, int]], src: str) -> int:
    """Bytes still to download: a file that is complete in src counts as zero."""
    left = 0
    for name, size in plan:
        path = os.path.join(src, name)
        if not (os.path.isfile(path) and os.path.getsize(path) == size):
            left += size
    return left


def free_bytes(path: str) -> int:
    while not os.path.exists(path):
        parent = os.path.dirname(path)
        if parent == path:
            break
        path = parent
    return shutil.disk_usage(path).free


def hub_download(repo_id: str, revision: str, files: list[str], local_dir: str) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("error: the download needs huggingface_hub. Run: python -m pip install huggingface_hub",
              file=sys.stderr)
        sys.exit(2)
    snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=files, local_dir=local_dir)


def fail(text: str, code: int = 2) -> int:
    print(f"error: {text}", file=sys.stderr, flush=True)
    return code


def verify(out: str, expected_bytes: int, expected_sha: str | None) -> str | None:
    """Check the converter's digest against the pinned hash or a fresh read of the file."""
    size = os.path.getsize(out)
    if size != expected_bytes:
        return f"size {size} bytes, expected {expected_bytes}"
    with open(out + ".sha256") as f:
        fields = f.read().split(maxsplit=1)
    if not fields:
        return "empty sha256 file"
    digest = fields[0]
    if expected_sha is None:
        expected_sha = file_sha256(out)
    if digest != expected_sha:
        return f"sha256 {digest}, expected {expected_sha}"
    print(f"checked: {size} bytes, sha256 {digest}")
    return None


def delete_source(src: str, files: list[str]) -> int:
    """Remove the downloaded files and the hub cache folder inside src. Returns bytes freed."""
    freed = 0
    for name in files:
        path = os.path.join(src, name)
        if os.path.isfile(path):
            freed += os.path.getsize(path)
            os.unlink(path)
    shutil.rmtree(os.path.join(src, ".cache"), ignore_errors=True)
    try:
        os.unlink(os.path.join(src, VERIFIED))
    except OSError:
        pass
    try:
        os.rmdir(src)  # only an empty folder: never remove files that are not ours
    except OSError:
        pass
    return freed


def main(argv=None, *, repo_id=None, revision=None, expected_bytes=None,
         expected_sha=None, get_json=http_get_json, download=hub_download,
         free_bytes=free_bytes, source_sha=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=convert.ROW_DIMS, default="flashnext", help="source model (default: flashnext)")
    ap.add_argument("--out", default="ngram16", help="work folder (default ./ngram16)")
    ap.add_argument("--dry-run", action="store_true", help="list the files and the sizes, then stop")
    ap.add_argument("--delete-source", action="store_true",
                    help="after the checks pass, delete the downloaded source files")
    ap.add_argument("--rate-mb", type=float, default=100.0, help="write rate cap of convert.py, MB/s")
    ap.add_argument("--chunk-mb", type=float, default=64.0, help=argparse.SUPPRESS)
    ap.add_argument("--stop-at", help="stop the conversion at this local time, YYYY-MM-DD HH:MM")
    a = ap.parse_args(argv)

    if a.model == "qwen4":
        repo, pinned_revision, pins = QWEN4_REPO, QWEN4_REVISION, QWEN4_PINS
        out_bytes, out_sha = QWEN4_OUT_BYTES, None
    else:
        repo, pinned_revision, pins = REPO, REVISION, PINS
        out_bytes, out_sha = OUT_BYTES, OUT_SHA256
    repo_id = repo_id or repo
    revision = revision or pinned_revision
    if expected_bytes is None:
        expected_bytes = out_bytes
    if expected_sha is None:
        expected_sha = out_sha

    out_dir = os.path.abspath(a.out)
    src, final = os.path.join(out_dir, "src"), os.path.join(out_dir, OUT_NAME)
    try:
        index = get_json(f"{HF}/{repo_id}/resolve/{revision}/model.safetensors.index.json")
        files = pick_files(index)
        tree = get_json(f"{HF}/api/models/{repo_id}/tree/{revision}?limit=1000")
        plan = plan_sizes(files, tree)
    except (ValueError, KeyError, OSError) as e:
        return fail(f"cannot read the file list of {repo_id}: {e}")

    if source_sha is None and revision == pinned_revision:
        try:
            source_sha = load_pins(pins)
        except (OSError, ValueError) as e:
            return fail(f"cannot read the pinned sha256 list {pins}: {e}. Restore tools/ngram16/{os.path.basename(pins)} "
                        "from git. Nothing was downloaded.")
    if source_sha is not None:
        unpinned = [n for n, _ in plan if n not in source_sha]
        if unpinned:
            return fail(f"no pinned sha256 for {', '.join(unpinned[:3])} in {pins}. Nothing was downloaded.")
    total = sum(s for _, s in plan)
    sidecar, part = final + ".sha256", final + ".part"
    have_final, have_sidecar = os.path.exists(final), os.path.exists(sidecar)
    if have_final != have_sidecar:
        return fail(f"{final} and {sidecar} must exist together or not at all (found only "
                    f"{'the file' if have_final else 'the .sha256 file'}). A new build writes both and "
                    f"stops if one is there. Delete the one that is left, then run again.")
    left = remaining_download(plan, src)
    part_bytes = os.path.getsize(part) if os.path.exists(part) else 0
    need = left + (0 if have_final else max(0, expected_bytes - part_bytes))
    free = free_bytes(out_dir)
    print(f"{repo_id} at {revision}")
    print(f"{len(plan)} files hold the n-gram tensors:")
    for name, size in plan:
        print(f"  {name}  {size / GB:.2f} GB")
    print(f"download: {total / GB:.1f} GB in total, {left / GB:.1f} GB still to fetch")
    print(f"output:   {expected_bytes / GB:.1f} GB ({final})")
    print(f"disk:     {need / GB:.1f} GB needed, {free / GB:.1f} GB free")
    files_done = [n for n, _ in plan]
    if have_final:
        if a.dry_run:
            return 0
        if not a.delete_source:
            return fail(f"{final} exists; refusing to overwrite. To check it and delete the source "
                        f"files in {src}, run again with --delete-source.")
        # No disk check: this run only reads the finished file and deletes files.
        return finish(final, src, files_done, total, expected_bytes, expected_sha, True)
    if free < need:
        return fail(f"not enough free disk space in {out_dir}: need {need / GB:.1f} GB, "
                    f"have {free / GB:.1f} GB. Free space or use --out on a larger disk.")
    if a.dry_run:
        return 0
    mem_kb = common.mem_available_kb()
    if mem_kb < common.MEM_START_KB:
        return fail(f"MemAvailable is {mem_kb} kB; convert.py starts only above {common.MEM_START_KB} kB. "
                    "Free memory and run again.")

    os.makedirs(src, exist_ok=True)
    try:
        download(repo_id, revision, files_done, src)
    except Exception as e:  # network, auth and disk errors of the hub client all end here
        return fail(f"download stopped: {type(e).__name__}: {e}. Run the command again to resume.", 3)
    short = [n for n, s in plan if not os.path.isfile(os.path.join(src, n)) or os.path.getsize(os.path.join(src, n)) != s]
    if short:
        return fail(f"download incomplete: {', '.join(short[:3])}. Run the command again to resume.", 3)
    if source_sha:
        bad = check_sources(src, files_done, source_sha)
        if bad:
            return fail(f"the sha256 of {', '.join(bad[:3])} does not match the pinned list ({pins}). "
                        "The file was removed. Run the command again to download it again.", 3)
        print(f"sha256 ok: {len(files_done)} source files match the pinned list", flush=True)

    args = [src, final, "--model", a.model, "--revision", revision,
            "--rate-mb", str(a.rate_mb), "--chunk-mb", str(a.chunk_mb)]
    if a.stop_at:
        args += ["--stop-at", a.stop_at]
    rc = convert.main(args)
    if rc != 0:
        return rc
    return finish(final, src, files_done, total, expected_bytes, expected_sha, a.delete_source)


def finish(final, src, files, total, expected_bytes, expected_sha, delete) -> int:
    """Check the finished file, delete the source if asked, and print the engine lines."""
    problem = verify(final, expected_bytes, expected_sha)
    if problem:
        return fail(f"{final} (with {final}.sha256) failed its check: {problem}. The source files stay in "
                    f"{src}. Delete both output files before you run again.", 4)
    if delete:
        print(f"source deleted: freed {delete_source(src, files) / GB:.1f} GB")
    else:
        print(f"The source files in {src} use {total / GB:.1f} GB. "
              f"Run the command again with --delete-source to check the file and remove them.")
    print("Add these two lines to the environment of the engine:")
    print("CRUCIBLE_PLE_HOST=1")
    print(f"CRUCIBLE_PLE_BF16={final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
