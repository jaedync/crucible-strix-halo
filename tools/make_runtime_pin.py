#!/usr/bin/env python3
"""Make tools/crucible_cli/runtime-pin.json: the pin of the private ROCm runtime that `./crucible setup` can download.

  make_runtime_pin.py --wheel URL_OR_FILE --rocm 10.1 --hip 7.16.26385 [--out PATH]

The source is the rocm-sdk-core wheel (a zip file) on AMD's package index. Crucible does not host the runtime. The pin
holds, for each file that the engine needs: the place in the install folder, the size, the sha256 of the file, and the
byte range of its data in the wheel. Setup then reads only those ranges (about 95 MB of the 420 MB wheel) and checks
each file against its sha256. Run this tool when the runtime changes, read the result, and commit it. It needs the
network when the wheel is a URL (it reads the files once to hash them).
"""
import argparse
import contextlib
import errno
import hashlib
import json
import os
import stat
import struct
import sys
import tempfile
import urllib.parse
import urllib.request
import zlib
from pathlib import Path

PREFIX = "_rocm_sdk_core/"
MAX_CD_BYTES = 32 << 20
MAX_MEMBER_BYTES = 512 << 20
MAX_TOTAL_BYTES = 2 << 30
# The files that the engine loads with the 10.1 runtime (the set that ran on the test machine) and the license files
# that the wheel holds for them.
DEFAULT_WANT = [PREFIX + n for n in (
    "lib/libamdhip64.so.7", "lib/libamd_comgr.so.3", "lib/libhsa-runtime64.so.1", "lib/librocm_kpack.so.0",
    "lib/librocprofiler-register.so.0", "lib/llvm/lib/libLLVM.so.24.0git", "lib/llvm/lib/libclang-cpp.so.24.0git",
    "lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so", "lib/rocm_sysdeps/lib/librocm_sysdeps_zstd.so.1",
    "lib/rocm_sysdeps/lib/librocm_sysdeps_liblzma.so.5", "lib/rocm_sysdeps/lib/librocm_sysdeps_drm_amdgpu.so.1",
    "lib/rocm_sysdeps/lib/librocm_sysdeps_elf.so.1", "lib/rocm_sysdeps/lib/librocm_sysdeps_numa.so.1",
    "lib/rocm_sysdeps/lib/librocm_sysdeps_z.so.1", "lib/rocm_sysdeps/lib/librocm_sysdeps_drm.so.2",
    "lib/rocm_sysdeps/share/libdrm/amdgpu.ids")]
DEFAULT_LICENSES = [
    (PREFIX + "share/doc/rocr/LICENSE.md", "licenses/rocr-LICENSE.md"),
    (PREFIX + "share/doc/amd_comgr/LICENSE.txt", "licenses/amd_comgr-LICENSE.txt"),
    (PREFIX + "share/doc/rocprofiler-register/LICENSE.md", "licenses/rocprofiler-register-LICENSE.md")]


class PinError(Exception):
    pass


def _validate_https_url(url):
    if not isinstance(url, str) or not url or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise PinError(f"invalid URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise PinError(f"wheel URL must use https://, not {url!r}")
    return url


def _validate_rel_path(path, label):
    if not isinstance(path, str) or not path or "\\" in path:
        raise PinError(f"invalid {label} path: {path!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in path):
        raise PinError(f"invalid {label} path: {path!r}")
    if path.startswith("/") or path.endswith("/"):
        raise PinError(f"invalid {label} path: {path!r}")
    parts = path.split("/")
    if any(not seg or seg in (".", "..") for seg in parts):
        raise PinError(f"invalid {label} path: {path!r}")
    return path


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        _validate_https_url(target)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _https_opener():
    return urllib.request.build_opener(_HttpsOnlyRedirectHandler())


class BytesSource:
    def __init__(self, data):
        self.data, self.size = data, len(data)

    def read(self, start, end):
        if start < 0 or end < start or end >= self.size:
            raise PinError(f"byte range {start}-{end} is outside wheel size {self.size}")
        return self.data[start:end + 1]


class FileSource:
    def __init__(self, path):
        self.path = Path(path)
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            fd = os.open(self.path, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PinError(f"{self.path} must not be a symlink") from exc
            raise PinError(f"cannot open {self.path}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PinError(f"{self.path} must be a regular file")
            self.size = st.st_size
        finally:
            os.close(fd)

    def read(self, start, end):
        if start < 0 or end < start or end >= self.size:
            raise PinError(f"byte range {start}-{end} is outside wheel size {self.size}")
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        fd = os.open(self.path, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise PinError(f"{self.path} must be a regular file")
            with os.fdopen(fd, "rb", closefd=False) as f:
                f.seek(start)
                return f.read(end - start + 1)
        finally:
            os.close(fd)


class UrlSource:
    def __init__(self, url):
        self.url = _validate_https_url(url)
        self._opener = _https_opener()
        req = urllib.request.Request(self.url, method="HEAD")
        with self._opener.open(req, timeout=60) as r:
            final_url = _validate_https_url(r.geturl())
            raw_len = r.headers.get("Content-Length")
            if raw_len is None or not raw_len.isdigit() or int(raw_len) <= 0:
                raise PinError(f"{final_url} did not return a valid Content-Length")
            self.size, self.url = int(raw_len), final_url   # the address after redirects

    def read(self, start, end):
        if start < 0 or end < start or end >= self.size:
            raise PinError(f"byte range {start}-{end} is outside wheel size {self.size}")
        want_len = end - start + 1
        if want_len > MAX_MEMBER_BYTES:
            raise PinError(f"byte range {want_len} exceeds limit ({MAX_MEMBER_BYTES} bytes)")
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with self._opener.open(req, timeout=300) as r:
            _validate_https_url(r.geturl())
            if r.status != 206:
                raise PinError(f"{self.url} ignores byte ranges")
            data = r.read(want_len + 1)
            if len(data) != want_len:
                raise PinError(f"{self.url} returned {len(data)} bytes for a {want_len}-byte range")
            return data


def central_directory(src):
    """{name: (local header offset, method, compressed size, size)} of a zip file."""
    if src.size < 22:
        raise PinError("not a zip file")
    tail_start = max(0, src.size - 70000)
    tail = src.read(tail_start, src.size - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0 or i + 20 > len(tail):
        raise PinError("not a zip file")
    count, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    if cd_off == 0xFFFFFFFF:
        j = tail.rfind(b"PK\x06\x06")
        if j < 0 or j + 56 > len(tail):
            raise PinError("bad zip64 directory")
        count, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32:j + 56])
    if cd_size <= 0 or cd_size > MAX_CD_BYTES or cd_off + cd_size > src.size:
        raise PinError("invalid zip central directory size or offset")
    cd = src.read(cd_off, cd_off + cd_size - 1)
    out, p = {}, 0
    while p < len(cd):
        if p + 46 > len(cd) or struct.unpack("<I", cd[p:p + 4])[0] != 0x02014B50:
            raise PinError("bad zip directory")
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        csize, size, nlen, elen, clen = struct.unpack("<IIHHH", cd[p + 20:p + 34])
        lho, = struct.unpack("<I", cd[p + 42:p + 46])
        end_entry = p + 46 + nlen + elen + clen
        if end_entry > len(cd):
            raise PinError("truncated zip directory entry")
        name = cd[p + 46:p + 46 + nlen].decode("utf-8")
        out[name] = (lho, method, csize, size)
        p = end_entry
    return out


def _inflate_bounded(name, raw, expected_size, max_bytes):
    cap = min(expected_size, max_bytes)
    decomp = zlib.decompressobj(-15)
    try:
        data = decomp.decompress(raw, cap + 1)
        if len(data) > cap or decomp.unconsumed_tail:
            raise PinError(f"{name}: decompressed data exceeds size cap ({cap} bytes)")
        tail = decomp.flush(cap + 1 - len(data))
    except zlib.error as exc:
        raise PinError(f"{name}: corrupt deflate stream ({exc})") from exc
    data += tail
    if len(data) != expected_size or not decomp.eof or decomp.unused_data:
        raise PinError(f"{name}: decompressed size or stream end does not match")
    return data


def _entry(src, directory, name, to, *, max_member_bytes=MAX_MEMBER_BYTES):
    _validate_rel_path(name, "wheel member")
    _validate_rel_path(to, "destination")
    if name not in directory:
        raise PinError(f"{name} is not in the wheel")
    lho, method, csize, size = directory[name]
    if method not in (0, 8):
        raise PinError(f"{name}: unsupported compression method {method}")
    if csize > max_member_bytes or size > max_member_bytes:
        raise PinError(f"{name}: size {size} (compressed {csize}) exceeds limit {max_member_bytes}")
    if lho + 30 > src.size:
        raise PinError(f"{name}: local header outside wheel")
    head = src.read(lho, lho + 29)
    if len(head) != 30 or struct.unpack("<I", head[:4])[0] != 0x04034B50:
        raise PinError(f"{name}: bad local header")
    nlen, elen = struct.unpack("<HH", head[26:30])
    offset = lho + 30 + nlen + elen
    if csize == 0:
        raw = b""
    else:
        if offset + csize > src.size:
            raise PinError(f"{name}: member data outside wheel")
        raw = src.read(offset, offset + csize - 1)
        if len(raw) != csize:
            raise PinError(f"{name}: truncated compressed data")
    if method == 8:
        data = _inflate_bounded(name, raw, size, max_member_bytes)
    else:
        if len(raw) != size:
            raise PinError(f"{name}: stored size does not match")
        data = raw
    return {"name": name, "to": to, "method": method, "offset": offset, "csize": csize, "size": size,
            "sha256": hashlib.sha256(data).hexdigest()}


def build_pin(src, url, rocm, hip, want, licenses, *,
              max_member_bytes=MAX_MEMBER_BYTES, max_total_bytes=MAX_TOTAL_BYTES):
    """The pin (a dict). WANT and LICENSES: lists of (name in the wheel, place in the runtime folder)."""
    directory = central_directory(src)
    seen_to = set()
    total_disk = 0
    members = []
    for n, t in want:
        _validate_rel_path(t, "destination")
        if t in seen_to:
            raise PinError(f"duplicate destination path: {t}")
        seen_to.add(t)
        entry = _entry(src, directory, n, t, max_member_bytes=max_member_bytes)
        total_disk += entry["size"]
        if total_disk > max_total_bytes:
            raise PinError(f"total decompressed size exceeds limit ({max_total_bytes} bytes)")
        members.append(entry)
    lic = []
    for n, t in licenses:
        _validate_rel_path(t, "destination")
        if t in seen_to:
            raise PinError(f"duplicate destination path: {t}")
        seen_to.add(t)
        entry = _entry(src, directory, n, t, max_member_bytes=max_member_bytes)
        total_disk += entry["size"]
        if total_disk > max_total_bytes:
            raise PinError(f"total decompressed size exceeds limit ({max_total_bytes} bytes)")
        lic.append(entry)
    return {"format": 1, "rocm": rocm, "hip": hip, "arch": "x86_64", "url": url, "wheel_size": src.size,
            "download_bytes": sum(m["csize"] for m in members + lic), "disk_bytes": total_disk,
            "members": members, "licenses": lic}


def _atomic_write_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise PinError(f"refusing to write through symlink: {path}")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as dst:
            dst.write(text.encode("utf-8"))
            dst.flush()
            os.fsync(dst.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            # Already moved or unlinked.
            os.unlink(tmp_name)
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wheel", required=True, help="the URL of the wheel, or a file")
    ap.add_argument("--rocm", required=True, help="the ROCm version, for example 10.1")
    ap.add_argument("--hip", required=True, help="the libamdhip64 file version, for example 7.16.26385")
    ap.add_argument("--url", help="the address to write in the pin (default: the --wheel value)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "crucible_cli/runtime-pin.json")
    args = ap.parse_args(argv)
    if "://" in args.wheel:
        src = UrlSource(args.wheel)
    else:
        src = FileSource(args.wheel)
    url = _validate_https_url(args.url) if args.url else (src.url if isinstance(src, UrlSource) else args.wheel)
    pin = build_pin(src, url, args.rocm, args.hip, [(n, n[len(PREFIX):]) for n in DEFAULT_WANT], DEFAULT_LICENSES)
    _atomic_write_text(args.out, json.dumps(pin, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.out}: {len(pin['members'])} files, download {pin['download_bytes'] / 2**20:.1f} MiB, "
          f"disk {pin['disk_bytes'] / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
