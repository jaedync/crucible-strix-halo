#!/usr/bin/env python3
"""Trust root Part A: set PIN_TAG and PIN_SUMS_SHA256 in install.sh to a release and the sha256 of its SHA256SUMS.

Use (after `gh release create`, in the public checkout of main):
    python3 -I tools/release_pin.py install.sh vX.Y.Z dist/release-vX.Y.Z/SHA256SUMS
then `bash -n install.sh`, the install test, and one commit with the printed subject on main.

Scope: the pin makes a replaced release file visible as a commit on main. It does not protect against a person who can
push to main. Standard library only. Exit 1 on an error, with no change to the file.
"""
import contextlib
import errno
import hashlib
import os
import re
import stat
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crucible_cli import bundle  # noqa: E402

TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
PIN_TAG_RE = re.compile(r'^PIN_TAG="(v\d+\.\d+\.\d+)"$', re.M)
PIN_SUMS_RE = re.compile(r'^PIN_SUMS_SHA256="([0-9a-f]{64})?"$', re.M)
MAX_SUMS_BYTES = 1024
MAX_INSTALL_SH_BYTES = 4 << 20


class PinError(Exception):
    pass


def _version(tag):
    m = TAG_RE.match(tag)
    if not m or tag != tag.strip():
        raise PinError(f"the tag must look like v0.37.2, not {tag!r}")
    return tuple(int(x) for x in m.groups())


def _read_regular_bounded(path: Path, max_bytes: int, label: str) -> tuple[bytes, int]:
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PinError(f"{label} must not be a symbolic link: {path}") from exc
        raise PinError(f"cannot open {label} ({path}): {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PinError(f"{label} must be a regular file: {path}")
        if st.st_size > max_bytes:
            raise PinError(f"{label} exceeds {max_bytes} bytes: {path}")
        with os.fdopen(fd, "rb", closefd=False) as src:
            data = src.read(max_bytes + 1)
    finally:
        os.close(fd)
    if len(data) > max_bytes:
        raise PinError(f"{label} exceeds {max_bytes} bytes: {path}")
    return data, stat.S_IMODE(st.st_mode)


def _atomic_write(path: Path, content: bytes, mode: int) -> None:
    if path.is_symlink():
        raise PinError(f"install.sh must not be a symbolic link: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as dst:
            dst.write(content)
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(tmp_name, mode & 0o755)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            # Temp file was already replaced or unlinked.
            os.unlink(tmp_name)
        raise


def pin(install_sh, tag, sums_file):
    """Write the pin into INSTALL_SH. Returns the commit subject. Raises PinError and changes nothing on an error."""
    want = _version(tag)
    path = Path(install_sh)
    raw_install, orig_mode = _read_regular_bounded(path, MAX_INSTALL_SH_BYTES, "install.sh")
    try:
        text = raw_install.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PinError(f"{path} is not valid UTF-8") from exc
    old_tag, old_sums = PIN_TAG_RE.search(text), PIN_SUMS_RE.search(text)
    if not old_tag or not old_sums or len(PIN_TAG_RE.findall(text)) != 1 or len(PIN_SUMS_RE.findall(text)) != 1:
        raise PinError(f"{path} must have one PIN_TAG line and one PIN_SUMS_SHA256 line")
    if want < _version(old_tag.group(1)):
        raise PinError(f"{tag} is lower than the pinned {old_tag.group(1)}")
    data, _ = _read_regular_bounded(Path(sums_file), MAX_SUMS_BYTES, "SHA256SUMS")
    try:
        bundle.sums_hash(data, bundle.asset_name(tag))
    except ValueError as exc:
        raise PinError(str(exc)) from exc
    sha = hashlib.sha256(data).hexdigest()
    text = PIN_TAG_RE.sub(f'PIN_TAG="{tag}"', text, count=1)
    text = PIN_SUMS_RE.sub(f'PIN_SUMS_SHA256="{sha}"', text, count=1)
    _atomic_write(path, text.encode("utf-8"), orig_mode)
    return f"release: pin SHA256SUMS of {tag} in install.sh"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[2].strip(), file=sys.stderr)
        return 2
    try:
        subject = pin(argv[0], argv[1], argv[2])
    except (PinError, OSError) as exc:
        print(f"release_pin.py: {exc}", file=sys.stderr)
        return 1
    print(subject)
    return 0


if __name__ == "__main__":
    sys.exit(main())
