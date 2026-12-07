#!/usr/bin/env python3
"""Fetch or extract the 8.4 MB BF16 mtp.fc_hidden.weight tensor for Qwen4-35B-A3B EXL3 checkpoints.

Qwen4-35B-A3B EXL3 checkpoints that quantize mtp.fc_hidden (for example 5-bit EXL3) can lose MTP acceptance because
mtp.fc_hidden is near-identity under Walsh-Hadamard transform. Placing mtp_fc_hidden_bf16.safetensors inside the EXL3
checkpoint directory lets build/engine/crucible-qwen4 load BF16 mtp.fc_hidden automatically.

By default this script uses HTTP Range requests to download only the index (~100 KB), one shard header, and the
exact 8,388,608-byte tensor from Qwen/Qwen4-35B-A3B-FP8 on Hugging Face. With --from-local DIR it extracts the tensor
from a local Qwen4-35B-A3B FP8 or BF16 checkpoint directory without network access.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Pinned pre-1207 revision of Qwen/Qwen4-35B-A3B-FP8 matching EXPECTED_TENSOR_SHA256.
# Never use /resolve/main: upstream HF updates can change mtp.* weights and mismatch existing EXL3 packs.
DEFAULT_BASE_URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/resolve/4d35041fcd017a5608bd83bb65388757919d029c"
TENSOR_NAME = "mtp.fc_hidden.weight"
OUTPUT_NAME = "mtp_fc_hidden_bf16.safetensors"
EXPECTED_DTYPE = "BF16"
EXPECTED_SHAPE = [2048, 2048]
EXPECTED_BYTES = EXPECTED_SHAPE[0] * EXPECTED_SHAPE[1] * 2
EXPECTED_TENSOR_SHA256 = "ce2ea0928ac4089db91bbc728e58772739df139f128764e005b1efadf05f15ef"
MAX_INDEX_BYTES = 8 << 20
MAX_HEADER_BYTES = 16 << 20


class FetchError(Exception):
    pass


class _HttpsOnlyRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_insecure_local=False):
        self.allow_insecure_local = allow_insecure_local

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_url(newurl, self.allow_insecure_local)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).hostname
            new_host = urllib.parse.urlparse(newurl).hostname
            if old_host != new_host:
                new_req.remove_header("Authorization")
        return new_req


def _validate_url(url, allow_insecure_local=False):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https":
        return
    if allow_insecure_local and parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
        return
    raise FetchError(f"Refused non-HTTPS URL: {url}")


def _http_get(url, max_bytes, byte_range=None, *, allow_insecure_local=False, timeout=60):
    _validate_url(url, allow_insecure_local)
    headers = {"User-Agent": "crucible-fetch-qwen4-mtp-bf16/1"}
    if byte_range is not None:
        start, end = byte_range
        headers["Range"] = f"bytes={start}-{end}"
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).scheme == "https":
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    opener = urllib.request.build_opener(_HttpsOnlyRedirect(allow_insecure_local))
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if byte_range is not None and status != 206:
                raise FetchError(f"Server did not honor HTTP Range request (status {status}) for {url}.")
            buf = bytearray()
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise FetchError(f"Response exceeded {max_bytes} bytes for {url}.")
            return bytes(buf)
    except (OSError, urllib.error.URLError) as exc:
        raise FetchError(f"Download failed for {url}: {exc}") from None


def _validate_tensor_meta(header):
    if TENSOR_NAME not in header or not isinstance(header[TENSOR_NAME], dict):
        raise FetchError(f"Tensor {TENSOR_NAME!r} not found in safetensors header.")
    info = header[TENSOR_NAME]
    dtype = info.get("dtype")
    shape = info.get("shape")
    offsets = info.get("data_offsets")
    if dtype != EXPECTED_DTYPE:
        raise FetchError(f"{TENSOR_NAME} has dtype {dtype!r}, expected {EXPECTED_DTYPE!r}.")
    if shape != EXPECTED_SHAPE:
        raise FetchError(f"{TENSOR_NAME} has shape {shape!r}, expected {EXPECTED_SHAPE!r}.")
    if not (isinstance(offsets, list) and len(offsets) == 2 and all(isinstance(x, int) and x >= 0 for x in offsets)):
        raise FetchError(f"{TENSOR_NAME} has invalid data_offsets: {offsets!r}.")
    start, end = offsets
    if end - start != EXPECTED_BYTES:
        raise FetchError(f"{TENSOR_NAME} has {end - start} bytes, expected {EXPECTED_BYTES}.")
    return start, end


def _shard_name_from_index(index_bytes):
    try:
        doc = json.loads(index_bytes.decode("utf-8"))
        shard = doc["weight_map"][TENSOR_NAME]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
        raise FetchError(f"Could not find {TENSOR_NAME} in model.safetensors.index.json: {exc}") from None
    if not isinstance(shard, str) or "/" in shard or "\\" in shard or shard in ("", ".", ".."):
        raise FetchError(f"Invalid shard filename in index: {shard!r}")
    return shard


def extract_from_local(src_dir):
    src = Path(src_dir)
    index_path = src / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FetchError(f"Missing {index_path}.")
    shard_name = _shard_name_from_index(index_path.read_bytes())
    shard_path = src / shard_name
    if not shard_path.is_file():
        raise FetchError(f"Missing shard {shard_path}.")
    with open(shard_path, "rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise FetchError(f"Truncated safetensors file {shard_path}.")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
            raise FetchError(f"Invalid safetensors header length {hdr_len} in {shard_path}.")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        start, end = _validate_tensor_meta(header)
        f.seek(8 + hdr_len + start)
        raw = f.read(end - start)
    if len(raw) != EXPECTED_BYTES:
        raise FetchError(f"Short read from {shard_path}: got {len(raw)} bytes, expected {EXPECTED_BYTES}.")
    return raw


def fetch_from_http(base_url, *, allow_insecure_local=False):
    base = base_url.rstrip("/")
    index_bytes = _http_get(f"{base}/model.safetensors.index.json", MAX_INDEX_BYTES,
                            allow_insecure_local=allow_insecure_local)
    shard_name = _shard_name_from_index(index_bytes)
    shard_url = f"{base}/{shard_name}"
    hdr_len_raw = _http_get(shard_url, 8, (0, 7), allow_insecure_local=allow_insecure_local)
    if len(hdr_len_raw) != 8:
        raise FetchError("Could not read 8-byte safetensors header length.")
    hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
    if hdr_len == 0 or hdr_len > MAX_HEADER_BYTES:
        raise FetchError(f"Invalid safetensors header length {hdr_len}.")
    hdr_bytes = _http_get(shard_url, hdr_len, (8, 8 + hdr_len - 1), allow_insecure_local=allow_insecure_local)
    if len(hdr_bytes) != hdr_len:
        raise FetchError(f"Short header read: got {len(hdr_bytes)}, expected {hdr_len}.")
    header = json.loads(hdr_bytes.decode("utf-8"))
    start, end = _validate_tensor_meta(header)
    raw = _http_get(shard_url, EXPECTED_BYTES, (8 + hdr_len + start, 8 + hdr_len + end - 1),
                    allow_insecure_local=allow_insecure_local)
    if len(raw) != EXPECTED_BYTES:
        raise FetchError(f"Short tensor read: got {len(raw)}, expected {EXPECTED_BYTES}.")
    return raw


def write_patch_safetensors(out_path, raw_bytes):
    if len(raw_bytes) != EXPECTED_BYTES:
        raise FetchError(f"Unexpected tensor byte count: {len(raw_bytes)}.")
    header = {
        TENSOR_NAME: {
            "dtype": EXPECTED_DTYPE,
            "shape": EXPECTED_SHAPE,
            "data_offsets": [0, EXPECTED_BYTES],
        }
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        with open(tmp_path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            f.write(raw_bytes)
        os.replace(tmp_path, out_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def normalize_expected_sha256(value):
    clean = value.strip().lower()
    if len(clean) != 64 or any(c not in "0123456789abcdef" for c in clean):
        raise FetchError(f"--expected-sha256 must be 64 hex characters (got {value!r}).")
    return clean


def verify_sha256(raw_bytes, expected_sha256):
    digest = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise FetchError(f"{OUTPUT_NAME}: SHA-256 mismatch (expected {expected_sha256}, got {digest}).")
    return digest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target_dir", type=Path, help="Qwen4-35B-A3B EXL3 checkpoint folder to patch")
    ap.add_argument("--from-local", type=Path, default=None,
                    help="extract from a local Qwen4-35B-A3B FP8/BF16 checkpoint folder instead of downloading")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL,
                    help=f"source Hugging Face resolve URL (default: {DEFAULT_BASE_URL})")
    sha_group = ap.add_mutually_exclusive_group()
    sha_group.add_argument("--expected-sha256", default=None,
                           help=f"expected SHA-256 of the raw BF16 tensor (default: {EXPECTED_TENSOR_SHA256})")
    sha_group.add_argument("--no-verify-sha256", action="store_true",
                           help="skip SHA-256 verification (unsafe; for custom checkpoints only)")
    ap.add_argument("--allow-insecure-local", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--force", action="store_true", help="overwrite an existing mtp_fc_hidden_bf16.safetensors")
    args = ap.parse_args(argv)
    if not args.target_dir.is_dir():
        print(f"error: target directory does not exist: {args.target_dir}", file=sys.stderr)
        return 2
    out_path = args.target_dir / OUTPUT_NAME
    if out_path.exists() and not args.force:
        print(f"Already exists: {out_path} (pass --force to overwrite).")
        return 0
    try:
        if args.no_verify_sha256:
            expected = None
        else:
            raw_expected = EXPECTED_TENSOR_SHA256 if args.expected_sha256 is None else args.expected_sha256
            expected = normalize_expected_sha256(raw_expected)
        raw = extract_from_local(args.from_local) if args.from_local is not None else fetch_from_http(
            args.base_url, allow_insecure_local=args.allow_insecure_local
        )
        digest = verify_sha256(raw, expected)
        write_patch_safetensors(out_path, raw)
    except (FetchError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {out_path} ({len(raw):,} bytes BF16 {EXPECTED_SHAPE}, tensor sha256={digest[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
