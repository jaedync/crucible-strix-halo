#!/usr/bin/env python3
"""Re-make and compare the generated data of a leak guard allow entry (design A).

A data-shaped file that the guard cannot read passes only with an allow entry that names its SOURCE. For data that a
generator in the tree makes from public inputs, the source is a record:

    {"kind": "generated", "generator": "tools/make_x.py", "generator_sha256": "<64 hex>", "output": "x.txt",
     "regen_command": "python3 -I {generator} {out}", "inputs": "text: where the public inputs come from"}

The guard never runs the generator: it checks that the generator in the tree has the pinned sha256. This tool does run
it, so that a person can prove the bytes:

    python3 tools/leak_remake.py check ALLOW.json [PATH...]    re-make each generated entry in a clean temporary folder
                                                               and compare the bytes with the entry sha256 and the file

`check` prints PASS, FAIL or SKIP for each entry and exits 1 on any FAIL. A template holds `{out}` (the clean output
folder), `{generator}`, `{ckpt}` (the public tokenizer folder), `{python}` (LEAK_REMAKE_PYTHON, else this interpreter) and
`{rocm}` (LEAK_REMAKE_ROCM, else /opt/rocm: a public ROCm tree). Only entries whose source has kind "generated" are checked.

Optional fields of a record:
    "compare": "npz"                  compare the ARRAYS of an .npz (a zip has time stamps), not the bytes
    "requires": ["rocm", "torch"]     a tool that this machine may lack; the entry is SKIPPED, and --strict makes a skip a failure
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import hashlib
import json
import os
import re
import secrets
import shlex
import stat
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

try:  # the repository: tools/ on the path
    from tools.proc_tree import run_tree
except ImportError:  # run as a script: its own folder
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from proc_tree import run_tree

REGEN_TIMEOUT = 900
DEFAULT_ROOT = Path(__file__).resolve().parent.parent
MAX_FETCH_BYTES = 256 << 20
MAX_FILE_BYTES = 256 << 20
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_PY_FLAGS = frozenset({"-I", "-S", "-E", "-s", "-B", "-u", "-O", "-OO"})
_FORBIDDEN_FETCH_SUFFIXES = (".py", ".pyw", ".pyc", ".pyo", ".pyd", ".pth", ".so", ".sh", ".bash")


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in target):
            raise ValueError(f"Refusing redirect with control characters: {target!r}")
        parsed = urllib.parse.urlsplit(target)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError(f"Refusing redirect to non-HTTPS URL: {target}")
        return super().redirect_request(req, fp, code, msg, headers, target)


def _https_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_HttpsOnlyRedirectHandler())


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source(entry: dict) -> dict:
    """The record of an entry: its source when that is a record, else the entry itself (a bare generator record)."""
    source = entry.get("source")
    return source if isinstance(source, dict) else entry


def checkpoint() -> str:
    """The public tokenizer folder that {ckpt} stands for: LEAK_REMAKE_CKPT, else the one that the cov7 tests name."""
    return os.environ.get("LEAK_REMAKE_CKPT") or os.environ.get("LEAK_R7_CKPT") or str(Path.home() / ".cache/leak-r7/tok/ckpt")


def python() -> str:
    """The interpreter that {python} stands for (a user venv with torch or pyarrow, for a generator that needs them)."""
    return os.environ.get("LEAK_REMAKE_PYTHON") or sys.executable


def rocm() -> str:
    """The public ROCm tree that {rocm} stands for."""
    return os.environ.get("LEAK_REMAKE_ROCM") or "/opt/rocm"


def _validate_rel_parts(rel: str, label: str) -> tuple[str, ...]:
    if not isinstance(rel, str) or not rel or "\\" in rel:
        raise ValueError(f"invalid {label} path: {rel!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in rel):
        raise ValueError(f"invalid {label} path: {rel!r}")
    if rel.startswith("/") or rel.endswith("/"):
        raise ValueError(f"invalid {label} path: {rel!r}")
    parts = rel.split("/")
    if any(not seg or seg in (".", "..") for seg in parts):
        raise ValueError(f"invalid {label} path: {rel!r}")
    return tuple(parts)


def _open_confined_dir(base: Path, parts: tuple[str, ...], *, create: bool = False) -> tuple[Path, int]:
    if os.path.islink(base):
        raise ValueError(f"base folder must not be a symlink: {base}")
    if create and not base.exists():
        base.mkdir(parents=True, exist_ok=True)
    cur_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    cur_path = base
    try:
        for seg in parts:
            if create:
                with contextlib.suppress(FileExistsError):
                    # Segment already exists; verify below with O_DIRECTORY | O_NOFOLLOW.
                    os.mkdir(seg, 0o755, dir_fd=cur_fd)
            next_fd = os.open(seg, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
            cur_path = cur_path / seg
        return cur_path, cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _read_confined_file(base: Path, rel: str, label: str, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    parts = _validate_rel_parts(rel, label)
    _, parent_fd = _open_confined_dir(base, parts[:-1], create=False)
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f"{label} {rel} is not a regular file")
            if st.st_size > max_bytes:
                raise ValueError(f"{label} {rel} exceeds {max_bytes} bytes")
            with os.fdopen(fd, "rb", closefd=False) as src:
                data = src.read(max_bytes + 1)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} {rel} must not be a symlink") from exc
        raise
    finally:
        os.close(parent_fd)
    if len(data) > max_bytes:
        raise ValueError(f"{label} {rel} exceeds {max_bytes} bytes")
    return data


def _write_confined_file(base: Path, rel: str, data: bytes, label: str, mode: int = 0o644) -> None:
    parts = _validate_rel_parts(rel, label)
    _, parent_fd = _open_confined_dir(base, parts[:-1], create=True)
    tmp_name = ""
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
        for _ in range(32):
            cand = f".leak_remake.{os.getpid()}.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(cand, flags, 0o600, dir_fd=parent_fd)
            except FileExistsError:
                continue
            tmp_name = cand
            try:
                with os.fdopen(fd, "wb", closefd=False) as dst:
                    dst.write(data)
                os.fchmod(fd, mode)
            finally:
                os.close(fd)
            break
        if not tmp_name:
            raise OSError("could not create temporary file")
        os.replace(tmp_name, parts[-1], src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        tmp_name = ""
    finally:
        if tmp_name:
            with contextlib.suppress(FileNotFoundError):
                # Temp file was already moved or deleted.
                os.unlink(tmp_name, dir_fd=parent_fd)
        os.close(parent_fd)


def _copy_confined(root: Path, rel: str, work: Path, target: str) -> None:
    src_parts = _validate_rel_parts(rel, "copy source")
    dst_parts = _validate_rel_parts(target, "copy target")
    _, src_parent_fd = _open_confined_dir(root, src_parts[:-1], create=False)
    try:
        leaf = src_parts[-1]
        st = os.lstat(leaf, dir_fd=src_parent_fd)
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"copy source {rel} must not be a symlink")
        if stat.S_ISREG(st.st_mode):
            data = _read_confined_file(root, rel, "copy source")
            _write_confined_file(work, target, data, "copy target", mode=stat.S_IMODE(st.st_mode) & 0o755)
            return
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"copy source {rel} must be a regular file or directory")
    finally:
        os.close(src_parent_fd)

    src_dir, src_dir_fd = _open_confined_dir(root, src_parts, create=False)
    os.close(src_dir_fd)
    _, dst_dir_fd = _open_confined_dir(work, dst_parts, create=True)
    os.close(dst_dir_fd)
    for cur_root, dirs, files in os.walk(src_dir, followlinks=False):
        cur_path = Path(cur_root)
        rel_sub = cur_path.relative_to(src_dir)
        for name in dirs:
            p = cur_path / name
            if p.is_symlink():
                raise ValueError(f"copy source contains a symlink: {rel}/{rel_sub / name}")
            sub_parts = dst_parts + tuple((rel_sub / name).parts)
            _, fd = _open_confined_dir(work, sub_parts, create=True)
            os.close(fd)
        for name in files:
            p = cur_path / name
            lst = os.lstat(p)
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                raise ValueError(f"copy source contains a symlink or non-regular file: {rel}/{rel_sub / name}")
            rel_file = (Path(rel) / rel_sub / name).as_posix()
            dst_file = (Path(target) / rel_sub / name).as_posix()
            data = _read_confined_file(root, rel_file, "copy source")
            _write_confined_file(work, dst_file, data, "copy target", mode=stat.S_IMODE(lst.st_mode) & 0o755)


def _validate_fetch_target(rel: str) -> tuple[str, ...]:
    parts = _validate_rel_parts(rel, "fetch target")
    for seg in parts:
        low = seg.lower()
        if low.endswith(_FORBIDDEN_FETCH_SUFFIXES) or ".so." in low:
            raise ValueError(f"fetch target {rel!r} must not write executable or importable code")
    return parts


def _sanitized_env() -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONSTARTUP", None)
    env["PYTHONSAFEPATH"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def validate_regen_command(template: str, generator: str | None = None) -> list[str]:
    """Require regen_command to directly invoke {generator} (optionally via Python or bash/sh with safe flags)."""
    if not isinstance(template, str) or not template.strip():
        raise ValueError("regen_command must be a non-empty string")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in template):
        raise ValueError("regen_command must not contain control characters")
    tokens = shlex.split(template)
    if not tokens:
        raise ValueError("regen_command must not be empty")
    exe = tokens[0]
    if exe == "{generator}":
        if isinstance(generator, str) and generator.lower().endswith(".py"):
            raise ValueError("Python generator must run via {python} -I {generator}, not direct {generator}")
        return tokens
    if exe in ("{python}", "python3", "python"):
        idx = 1
        flags: list[str] = []
        while idx < len(tokens) and tokens[idx] in _SAFE_PY_FLAGS:
            flags.append(tokens[idx])
            idx += 1
        if "-I" not in flags:
            raise ValueError("regen_command with Python must pass -I (isolated mode)")
        if idx < len(tokens) and tokens[idx] == "{generator}":
            return tokens
        raise ValueError("regen_command with Python must invoke {generator} with safe flags only")
    if exe in ("bash", "sh"):
        idx = 2 if len(tokens) >= 3 and tokens[1] == "--" else 1
        if idx < len(tokens) and tokens[idx] == "{generator}":
            return tokens
        raise ValueError("regen_command with shell must invoke {generator} directly")
    raise ValueError(f"regen_command executable {exe!r} is not allowed; invoke {{generator}} directly")


def expand(template: str, root: Path, entry: dict, out: Path, work: Path | None = None) -> list[str]:
    """{out} is the clean output folder, {generator} the generator (in WORK when the record has `copy`), {ckpt} the public
    tokenizer folder, {python} the interpreter, {rocm} the ROCm tree."""
    gen_parts = _validate_rel_parts(_source(entry)["generator"], "generator")
    gen_norm = "/".join(gen_parts)
    tokens = validate_regen_command(template, generator=gen_norm)
    base = Path(work) if work else Path(root)
    gen_path = str(base.joinpath(*gen_parts))
    return [part.replace("{out}", str(out)).replace("{generator}", gen_path)
            .replace("{ckpt}", checkpoint()).replace("{python}", python()).replace("{rocm}", rocm())
            for part in tokens]


def unmet(entry: dict) -> list[str]:
    """The names in `requires` that this machine lacks."""
    missing = []
    for need in _source(entry).get("requires", []):
        if need == "rocm":
            ok = (Path(rocm()) / "bin/hipcc").is_file()
        elif need == "torch":
            ok = subprocess.run([python(), "-I", "-c", "import torch"], capture_output=True).returncode == 0
        else:
            ok = False
        if not ok:
            missing.append(need)
    return missing


def npz_difference(made: bytes, body: bytes) -> str | None:
    """None when two .npz files hold the same arrays (names, dtypes, shapes, bytes); else the first difference."""
    import io

    import numpy as np
    with np.load(io.BytesIO(made)) as a, np.load(io.BytesIO(body)) as b:
        if sorted(a.files) != sorted(b.files):
            return "the array names differ"
        for name in sorted(a.files):
            x, y = a[name], b[name]
            if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
                return f"the array {name} differs"
    return None


def generator_reason(root: Path, entry: dict) -> str | None:
    """Why the generator in the tree is not the pinned file, or None. A valid 64-hex generator_sha256 is required."""
    source = _source(entry)
    gen = source.get("generator")
    pinned = source.get("generator_sha256")
    if not isinstance(pinned, str) or not _HEX64_RE.fullmatch(pinned):
        return "the entry has no valid 64-hex generator_sha256"
    try:
        body = _read_confined_file(Path(root), gen, "generator")
    except (OSError, ValueError, KeyError) as exc:
        return f"the generator {gen} is not valid in the tree ({exc})"
    if sha(body) != pinned:
        return f"the generator {gen} does not have the pinned sha256"
    return None


def _validate_https_url(url: str) -> str:
    if not isinstance(url, str) or not url or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError(f"invalid fetch URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"fetch URL must use https://: {url!r}")
    return url


def _collect_made(where: Path) -> dict[str, bytes]:
    made: dict[str, bytes] = {}
    for cur_root, dirs, files in os.walk(where, followlinks=False):
        cur_path = Path(cur_root)
        for name in sorted(dirs):
            if (cur_path / name).is_symlink():
                raise ValueError(f"generator output contains a symlink directory: {name}")
        for name in sorted(files):
            p = cur_path / name
            rel = p.relative_to(where).as_posix()
            made[rel] = _read_confined_file(where, rel, "generator output")
    return made


def _paths_overlap(a: str, b: str) -> bool:
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def run_generator(root: Path, entry: dict) -> tuple[dict[str, bytes] | None, str | None]:
    """Run the generator of ENTRY in a clean temporary folder. Return the files that it made, or the reason why not.

    A record with `copy` (a list of paths in the tree) and `output_dir` runs the generator in a temporary copy of those
    paths and the generator, so that a generator that writes next to itself never touches the tree. The files in
    `output_dir` of the copy are what it made."""
    why = generator_reason(root, entry)
    if why:
        return None, why
    source = _source(entry)
    gen_norm = "/".join(_validate_rel_parts(source["generator"], "generator"))
    pinned = source["generator_sha256"]
    output_dir_parts: tuple[str, ...] | None = None
    output_dir_norm: str | None = None
    if source.get("output_dir") is not None:
        if source.get("copy") is None:
            return None, "output_dir requires copy"
        try:
            output_dir_parts = _validate_rel_parts(source["output_dir"], "output_dir")
        except ValueError as error:
            return None, f"invalid output_dir: {error}"
        output_dir_norm = "/".join(output_dir_parts)
        if _paths_overlap(output_dir_norm, gen_norm):
            return None, f"output_dir {output_dir_norm} collides with generator {gen_norm}"
    with tempfile.TemporaryDirectory(prefix="leak-remake-") as tmp:
        out = Path(tmp) / "out"
        out.mkdir()
        out_real = out.resolve()
        work = None
        if source.get("copy") is not None:
            if not isinstance(source["copy"], list):
                return None, "the copy field must be a list"
            work = Path(tmp) / "work"
            work.mkdir()
            for item in source["copy"]:
                if isinstance(item, list) and len(item) == 2:
                    rel, target = item
                elif isinstance(item, str):
                    rel, target = item, item
                else:
                    return None, "invalid copy list entry"
                try:
                    target_norm = "/".join(_validate_rel_parts(target, "copy target"))
                except ValueError as exc:
                    return None, f"cannot copy {rel}: {exc}"
                if _paths_overlap(target_norm, gen_norm):
                    return None, f"copy target {target_norm} collides with generator {gen_norm}"
                if output_dir_norm is not None and _paths_overlap(target_norm, output_dir_norm):
                    return None, f"copy target {target_norm} collides with output_dir {output_dir_norm}"
                try:
                    _copy_confined(Path(root), rel, work, target)
                except (OSError, ValueError) as exc:
                    return None, f"cannot copy {rel}: {exc}"
            try:
                _copy_confined(Path(root), gen_norm, work, gen_norm)
            except (OSError, ValueError) as exc:
                return None, f"cannot copy generator {gen_norm}: {exc}"
        fetch_root = work
        for item in source.get("fetch", []):                  # a public input, pinned by its sha256
            if not isinstance(item, dict):
                return None, "invalid fetch entry"
            expected_sha = item.get("sha256")
            if not isinstance(expected_sha, str) or not _HEX64_RE.fullmatch(expected_sha):
                return None, f"{item.get('url')} has no valid 64-hex sha256"
            if fetch_root is None:
                fetch_root = Path(tmp) / "fetch"
                fetch_root.mkdir(exist_ok=True)
            try:
                url = _validate_https_url(item.get("url", ""))
                to_parts = _validate_fetch_target(item.get("to", ""))
            except ValueError as error:
                return None, str(error)
            to_norm = "/".join(to_parts)
            if work is not None and _paths_overlap(to_norm, gen_norm):
                return None, f"fetch target {to_norm} collides with generator {gen_norm}"
            if output_dir_norm is not None and _paths_overlap(to_norm, output_dir_norm):
                return None, f"fetch target {to_norm} collides with output_dir {output_dir_norm}"
            dest_real = fetch_root.joinpath(*to_parts).resolve()
            if dest_real == out_real or dest_real.is_relative_to(out_real):
                return None, f"fetch target {to_norm} must not write into generator output folder"
            try:
                with _https_opener().open(url, timeout=120) as reply:
                    body = reply.read(MAX_FETCH_BYTES + 1)
            except (OSError, ValueError) as error:
                return None, f"cannot fetch {url} ({type(error).__name__}: {error})"
            if len(body) > MAX_FETCH_BYTES:
                return None, f"{url} exceeded the {MAX_FETCH_BYTES} byte fetch limit"
            if sha(body) != expected_sha:
                return None, f"{url} does not have the pinned sha256"
            try:
                _write_confined_file(fetch_root, to_norm, body, "fetch target")
            except (OSError, ValueError) as error:
                return None, f"cannot write fetched file {to_norm}: {error}"
        try:
            command = expand(source["regen_command"], root, entry, out, work)
        except (KeyError, ValueError) as error:
            return None, f"invalid regen_command: {error}"
        exec_root = work if work is not None else Path(root)
        try:
            exec_body = _read_confined_file(exec_root, gen_norm, "generator")
        except (OSError, ValueError) as error:
            return None, f"cannot verify staged generator {gen_norm}: {error}"
        if sha(exec_body) != pinned:
            return None, f"the staged generator {gen_norm} does not have the pinned sha256"
        try:
            done = run_tree(
                command,
                cwd=str(work or root),
                timeout=REGEN_TIMEOUT,
                env=_sanitized_env(),
            )  # uv run starts python: end both at the limit
        except OSError as error:
            return None, f"cannot run the generator ({type(error).__name__})"
        except subprocess.TimeoutExpired:
            return None, f"the generator did not finish in {REGEN_TIMEOUT} seconds"
        if done.returncode != 0:
            tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-1:]
            return None, f"the generator exited {done.returncode}" + (f": {tail[0][:200]}" if tail else "")
        if output_dir_parts is not None:
            try:
                where, where_fd = _open_confined_dir(work, output_dir_parts, create=False)
                os.close(where_fd)
            except (OSError, ValueError) as error:
                return None, f"invalid output_dir: {error}"
        else:
            where = out
        try:
            made = _collect_made(where)
        except (OSError, ValueError) as error:
            return None, f"cannot read generator output: {error}"
        if not made:
            return None, "the generator made no file"
        return made, None


def check_entry(root: Path, entry: dict) -> str | None:
    """None when the generator of ENTRY makes exactly the bytes of the entry (its sha256) and of the file in the tree;
    else the reason."""
    source = _source(entry)
    why = generator_reason(root, entry)
    if why:
        return why
    entry_path = entry.get("path", "")
    try:
        body = _read_confined_file(Path(root), entry_path, "entry")
    except (OSError, ValueError, KeyError) as exc:
        return f"the file is not valid in the tree ({exc})"
    made, error = run_generator(root, entry)
    if error:
        return error
    name = source.get("output") or Path(entry_path).name
    if name not in (made or {}):
        return f"the generator does not make {name}"
    if source.get("compare") == "npz":                    # the file in the tree is pinned by its sha256 in the entry
        digest = entry.get("sha256")
        if digest is not None and sha(body) != digest:
            return "the file in the tree does not have the entry sha256"
        why = npz_difference(made[name], body)
        return f"the arrays in the file are not what the generator makes ({why})" if why else None
    digest = entry.get("sha256")
    if digest is not None and sha(made[name]) != digest:
        return "the generator makes other bytes than the entry sha256"
    if body != made[name]:
        return "the file in the tree is not what the generator makes"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check",))
    parser.add_argument("allow", type=Path, help="an allow list (JSON) or a publish.toml")
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--strict", action="store_true", help="a SKIP (a tool that the machine lacks) counts as a failure")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.allow.suffix == ".toml":
        import tomllib
        entries = tomllib.loads(args.allow.read_text()).get("data_allow", [])
    else:
        doc = json.loads(args.allow.read_text())
        entries = doc.get("files", []) if isinstance(doc, dict) else []
    failures = 0
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("source"), dict) \
                or entry["source"].get("kind") != "generated":
            continue
        if args.paths and entry.get("path") not in args.paths:
            continue
        lacking = unmet(entry)
        if lacking:
            print(f"SKIP {entry.get('path')}: this machine lacks {', '.join(lacking)}")
            failures += bool(args.strict)
            continue
        why = check_entry(root, entry)
        print(f"PASS {entry.get('path')}" if why is None else f"FAIL {entry.get('path')}: {why}")
        failures += why is not None
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
