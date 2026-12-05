#!/usr/bin/env python3
"""Convert the davetha Qwen4-35B-A3B Heretic weight delta into a CRUCIBLE_ABLATE sidecar.

The delta (davetha/Qwen4-35B-A3B-Heretic, delta/qwen4-35b-a3b-heretic-delta.safetensors)
stores each changed weight as LoRA factors: W' = W + B @ A. The engine does not change
weights; it changes sublayer outputs. Each edit maps as follows:

  routed experts   W_e -= w r r^T W_e, one unit r per layer. On the routed sum y_r:
                   y_r' = y_r - b dot(y_r, a) with a = r, b = w r. Exact.
  shared expert    rank 1 of the LoRA (96.5-99.4% of its energy) reads the 512-wide
                   expert input; W_s has full column rank, so the read moves onto the
                   shared output y_s: y_s' = y_s - b dot(y_s, a), a = pinv(W_s^T) v.
                   This needs the base W_s (fetch-base reads only those 11 tensors).
  attention out    rank 1 holds >= 99.97% of the energy, but the read vector lies
                   41-59% outside the row space of W_o: it reads the projection input x
                   (4096 wide), not y. y' = y - b dot(x, a).

Sidecar keys (format crucible.ablate.2), F32:
  model.language_model.layers.N.abl_attn_in.{a [4096], b [2048]}
  model.language_model.layers.N.abl_routed.{a [2048], b [2048]}
  model.language_model.layers.N.abl_shexp.{a [2048], b [2048]}
Every a is a unit vector. The MoE write that the engine must do per row (moe_write_ref):
  y' = y - b_r dot(y, a_r) - g (b_s dot(y_s, a_s) - b_r dot(y_s, a_r)),
with y the combined MoE output, y_s the shared output before its gate and g the gate.

The inputs are third-party data: read them, never execute them. Outputs stay out of git;
the tool refuses to write inside the repository.

Usage:
  tools/qwen4_heretic_sidecar.py fetch-base OUT.safetensors
  tools/qwen4_heretic_sidecar.py convert DELTA.safetensors BASE.safetensors OUT_DIR --pack {fp8,408,505}
      [--test-files]
convert writes the release files (the davetha sidecar and its identity copy). --test-files also writes the
routed-only file of the KL reference; only a measurement build (kAblationTestPins) loads it.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:  # main() prints a message; the math needs numpy
    np = None

TOOL = "tools/qwen4_heretic_sidecar.py"
FORMAT = "crucible.ablate.2"
HIDDEN = 2048
MOE_INTER = 512
ATTN_IN = 4096
PREFIX = "model.language_model.layers."
# Heretic printed w = 0.0701 for the routed experts; the delta's routed factors use it
# (delta/README.md). The base check of layer 20 gives A_e = -0.0701 r^T W_e to 1e-6.
ROUTED_W = 0.0701
# Outputs are rounded to this absolute grid, then to F32, so that small LAPACK
# differences between machines rarely change a byte (the engine pins by sha256).
GRID = 2.0 ** -26
UNIT_TOLERANCE = 1e-5
ROWSPACE_TOLERANCE = 1e-6

DELTA_SHA256 = "48bfa4b62ef529ad51ea5c4a38d35ae23fa42d80d79e7a42f2662761b6e609a2"
DELTA_SOURCE = ("davetha/Qwen4-35B-A3B-Heretic@5c6958c207730184257aca3057904f19d7d46762 "
                "delta/qwen4-35b-a3b-heretic-delta.safetensors")
LICENSE = "Apache-2.0"
BASE_REPO = "Qwen/Qwen4-35B-A3B"
BASE_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
BASE_LAYERS = tuple(range(20, 31))
BASE_SHA256 = "9ef82be71334d8ccdb1d78e6e3b22e9a3bfbd73b0320748f905ad2c090b8aab9"
# Pack name, routed expert K, LM-head K: the geometry that kAblationPins carries. Native
# FP8/BF16 has no EXL3 K; the engine skips the check there, and 0 makes an EXL3 pack refuse it.
PACKS = {
    "fp8": ("fp8", 0, 0),
    "408": ("exl3-4.08bpw-hq", 4, 6),
    "505": ("exl3-5.05bpw", 5, 8),
}
# The sha256 of each output, (pack, identity) -> sha. kAblationPins (engine/layers/ablation.h)
# pins every one; convert writes nothing when an output differs.
OUTPUT_SHA256 = {
    ("fp8", False): "4c207abd5aa20955bc7f445ccc429b300aae866bf34e4f8df343eff64d61a4b4",
    ("fp8", True): "731a9ef5ce5b0803231f865b3403714ba9c8a0e1c971b715708b7ccef2578155",
    ("408", False): "8b7a5197a71578ff6ea248a4dbf03f534a64ed2234a44d687d4226f720c540af",
    ("408", True): "bf0fa4fb4842767f3a08b0ca79a7e9061ae831c8b5bdf0b9783734fa51796244",
    ("505", False): "2e7d929b771ce4b966c1d9f72cdd8462cef0a0bf13ff38f5b28fcfc638b90ece",
    ("505", True): "a8ea429a9727e5cd82a958e625316d91ac8a5ecf61c0c3bed1a4755480d88c6e",
    # Test only: the 11 abl_routed sites alone. With the attention and shared-expert edits merged into the BF16
    # tensors of the FP8 checkpoint, it makes the KL reference: the exact davetha model on the FP8 routed experts.
    ("fp8", "routed"): "f49fa03bd10355729615acbf22417eb43365aa13e896b0638dc1d0bf7e823dbd",
}
REPO_ROOT = Path(__file__).resolve().parents[1]


class SidecarError(ValueError):
    """Bad input, or an output path this tool must not write."""


# ---- math ----------------------------------------------------------------------------------

def top_rank1(B, A):
    """Largest singular triple of B @ A (B [out, r], A [r, in]) without forming the product."""
    qb, rb = np.linalg.qr(np.asarray(B, np.float64))
    qa, ra = np.linalg.qr(np.asarray(A, np.float64).T)
    u, s, vt = np.linalg.svd(rb @ ra.T)
    return qb @ u[:, 0], s, qa @ vt[0]


def rank1_rel_err(s):
    return float(np.sqrt(max(0.0, 1.0 - s[0] ** 2 / np.sum(s ** 2))))


def _signed(a, b):
    """Sign rule for determinism: the largest component of the read vector is positive."""
    return (a, b) if a[np.argmax(np.abs(a))] > 0 else (-a, -b)


def input_pair(B, A):
    """dW x ~= s1 u1 (v1 . x), so y' = y - b dot(x, a) with a = v1, b = -s1 u1."""
    u, s, v = top_rank1(B, A)
    return _signed(v / np.linalg.norm(v), -s[0] * u)


def output_pair(B, A, W):
    """Move the rank-1 read from the projection input onto y = W x. Needs v1 in the row space of W."""
    u, s, v = top_rank1(B, A)
    W = np.asarray(W, np.float64)
    a, *_ = np.linalg.lstsq(W.T, v, rcond=None)
    residual = float(np.linalg.norm(W.T @ a - v))
    if residual > ROWSPACE_TOLERANCE:
        raise SidecarError(f"the read vector lies {residual:.3g} outside the row space of W; "
                           "y does not carry what the edit reads")
    norm = float(np.linalg.norm(a))
    a, b = _signed(a / norm, -s[0] * norm * u)
    return a, b, residual


def routed_pair(B, A):
    """Routed experts: B = [r] (unit), A[e] = -w r^T W_e. The pair is a = r, b = w r."""
    B = np.asarray(B, np.float64)
    if B.ndim != 2 or B.shape[1] != 1:
        raise SidecarError(f"routed lora_B must be [hidden, 1], not {list(B.shape)}")
    r = B[:, 0]
    if abs(np.linalg.norm(r) - 1.0) > UNIT_TOLERANCE:
        raise SidecarError(f"routed direction is not a unit vector (norm {np.linalg.norm(r):.6f})")
    return r, ROUTED_W * r


def moe_write_ref(y, y_s, g, routed, shexp=None):
    """The MoE output that the engine writes: the routed edit on y - g y_s, the shared edit on y_s."""
    a_r, b_r = routed
    out = y - b_r * (a_r @ y) + g * b_r * (a_r @ y_s)
    if shexp is not None:
        a_s, b_s = shexp
        out = out - g * b_s * (a_s @ y_s)
    return out


def on_grid(values):
    return (np.round(np.asarray(values, np.float64) / GRID) * GRID).astype(np.float32)


# ---- sidecar -------------------------------------------------------------------------------

def _modules(delta):
    names = sorted({k.rsplit(".", 1)[0] for k in delta})
    for name in names:
        for part in ("lora_A", "lora_B"):
            if f"{name}.{part}" not in delta:
                raise SidecarError(f"{name} has no {part}")
    return names


def _layer_and_kind(module):
    if not module.startswith(PREFIX):
        raise SidecarError(f"unexpected tensor {module}")
    layer_text, _, rest = module[len(PREFIX):].partition(".")
    if not layer_text.isdigit():
        raise SidecarError(f"unexpected tensor {module}")
    kinds = {"mlp.experts.down_proj": "routed", "mlp.shared_expert.down_proj.weight": "shexp",
             "self_attn.o_proj.weight": "attn_in", "linear_attn.out_proj.weight": "attn_in"}
    if rest not in kinds:
        raise SidecarError(f"the converter has no mapping for {module}")
    return int(layer_text), kinds[rest]


def _check_shape(module, B, A, in_dim):
    if B.shape[0] != HIDDEN or A.shape[1] != in_dim or (B.shape[1] != A.shape[0] and B.shape[1] != 1):
        raise SidecarError(f"{module}: lora_B {list(B.shape)} and lora_A {list(A.shape)} "
                           f"do not match [{HIDDEN}, r] and [r, {in_dim}]")


def sidecar_tensors(delta, base):
    """Return ([(name, F32 vector)], report) in layer order: attn_in, routed, shexp."""
    order = {"attn_in": 0, "routed": 1, "shexp": 2}
    sites = sorted(((*_layer_and_kind(m), m) for m in _modules(delta)), key=lambda t: (t[0], order[t[1]]))
    tensors, report, routed_b = [], {}, {}
    for layer, kind, module in sites:
        B = np.asarray(delta[module + ".lora_B"], np.float64)
        A = np.asarray(delta[module + ".lora_A"], np.float64)
        key = f"L{layer}.{kind}"
        if kind == "routed":
            _check_shape(module, B, A, MOE_INTER)
            a, b = routed_pair(B, A)
            routed_b[layer] = b
            report[key] = {"w": ROUTED_W}
        elif kind == "attn_in":
            _check_shape(module, B, A, ATTN_IN)
            a, b = input_pair(B, A)
            report[key] = {"rank1_rel_err": rank1_rel_err(top_rank1(B, A)[1]), "b_norm": float(np.linalg.norm(b))}
        else:
            _check_shape(module, B, A, MOE_INTER)
            if module not in base:
                raise SidecarError(f"the base file has no {module}")
            a, b, residual = output_pair(B, A, base[module])
            report[key] = {"rank1_rel_err": rank1_rel_err(top_rank1(B, A)[1]), "rowspace_residual": residual,
                           "b_norm": float(np.linalg.norm(b))}
            if layer in routed_b:
                rb = routed_b[layer]
                report[key]["cos_b_routed"] = float(abs(b @ rb) / (np.linalg.norm(b) * np.linalg.norm(rb)))
        site = f"{PREFIX}{layer}.abl_{kind}"
        tensors += [(site + ".a", on_grid(a)), (site + ".b", on_grid(b))]
    return tensors, report


def identity_tensors(tensors):
    """The same file with every b zero: the ablated path must then reproduce stock bit for bit."""
    return [(n, np.zeros_like(v) if n.endswith(".b") else v) for n, v in tensors]


def sidecar_metadata(pack, identity=False, variant=None):
    name, expert_k, head_k = PACKS[pack]
    meta = {"format": FORMAT, "source": DELTA_SOURCE, "base": f"{BASE_REPO}@{BASE_REVISION}",
            "license": LICENSE, "pack": name, "expert_k": expert_k, "head_k": head_k,
            "routed_w": ROUTED_W, "grid": "2^-26", "tool": TOOL, "identity": int(identity)}
    if variant:
        meta["variant"] = variant
    return meta


def routed_only(tensors):
    return [(n, v) for n, v in tensors if ".abl_routed." in n]


# ---- safetensors ---------------------------------------------------------------------------

def safetensors_raw_bytes(entries, metadata):
    """entries: [(name, dtype, shape, raw bytes)] in file order."""
    header = {"__metadata__": {str(k): str(v) for k, v in metadata.items()}} if metadata else {}
    payload = bytearray()
    for name, dtype, shape, raw in entries:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(payload), len(payload) + len(raw)]}
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<Q", len(text)) + text + bytes(payload)


def safetensors_bytes(tensors, metadata):
    return safetensors_raw_bytes(
        [(n, "F32", v.shape, np.ascontiguousarray(v, "<f4").tobytes()) for n, v in tensors], metadata)


def read_safetensors(data):
    """Return (metadata, {name: float32 array}) in header order; F32 and BF16 only."""
    if len(data) < 8:
        raise SidecarError("file is too short for a safetensors header")
    (length,) = struct.unpack("<Q", data[:8])
    if length > len(data) - 8:
        raise SidecarError("header length exceeds the file size")
    header = json.loads(data[8:8 + length])
    payload = memoryview(data)[8 + length:]
    metadata, tensors = {}, {}
    for name, info in header.items():
        if name == "__metadata__":
            metadata = dict(info)
            continue
        begin, end = info["data_offsets"]
        if not 0 <= begin <= end <= len(payload):
            raise SidecarError(f"{name}: data_offsets lie outside the payload")
        raw = bytes(payload[begin:end])
        if info["dtype"] == "F32":
            arr = np.frombuffer(raw, "<f4")
        elif info["dtype"] == "BF16":
            arr = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            raise SidecarError(f"{name}: dtype {info['dtype']} is not F32 or BF16")
        if arr.size != int(np.prod(info["shape"], dtype=np.int64)):
            raise SidecarError(f"{name}: byte count does not match shape {info['shape']}")
        tensors[name] = arr.reshape(info["shape"])
    return metadata, tensors


def refuse_in_repo(path):
    resolved = Path(path).resolve()
    if resolved == REPO_ROOT or REPO_ROOT in resolved.parents:
        raise SidecarError(f"{resolved} is inside the repository {REPO_ROOT}; sidecars stay out of git")


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


# ---- commands ------------------------------------------------------------------------------

def base_names():
    return [f"{PREFIX}{layer}.mlp.shared_expert.down_proj.weight" for layer in BASE_LAYERS]


def fetch_base(out):
    """Range-read the 11 base shared-expert down projections (23 MB) at the pinned revision.

    The bytes go to a temporary name in the same folder. Only a file with the pinned sha256 gets the final name.
    """
    try:
        from huggingface_hub import HfFileSystem, hf_hub_download  # only this command needs the network
    except ImportError:
        raise SidecarError("fetch-base needs the Python package huggingface_hub "
                           "(pip install huggingface_hub)") from None

    refuse_in_repo(out)
    index = json.load(open(hf_hub_download(BASE_REPO, "model.safetensors.index.json", revision=BASE_REVISION)))
    fs, headers, entries = HfFileSystem(), {}, []
    for name in base_names():
        path = f"{BASE_REPO}@{BASE_REVISION}/{index['weight_map'][name]}"
        if path not in headers:
            (n,) = struct.unpack("<Q", fs.cat_file(path, start=0, end=8))
            headers[path] = (n, json.loads(fs.cat_file(path, start=8, end=8 + n)))
        n, header = headers[path]
        info = header[name]
        if info["dtype"] != "BF16" or info["shape"] != [HIDDEN, MOE_INTER]:
            raise SidecarError(f"{name}: expected BF16 [{HIDDEN}, {MOE_INTER}], got {info['dtype']} {info['shape']}")
        begin, end = info["data_offsets"]
        raw = fs.cat_file(path, start=8 + n + begin, end=8 + n + end)
        if len(raw) != end - begin:
            raise SidecarError(f"{name}: short read")
        entries.append((name, "BF16", info["shape"], raw))
    data = safetensors_raw_bytes(entries, {"source": f"{BASE_REPO}@{BASE_REVISION}", "tool": TOOL})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    try:
        partial.write_bytes(data)
        sha = _sha256(partial.read_bytes())
        if BASE_SHA256 and sha != BASE_SHA256:
            raise SidecarError(f"the downloaded base file has sha256 {sha}, which is not the pinned "
                               f"{BASE_SHA256}; nothing written")
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    print(f"BASE {out} sha256={sha} bytes={len(data)} tensors={len(entries)}")


def convert(delta_path, base_path, out_dir, pack, test_files=False):
    refuse_in_repo(out_dir)
    delta_bytes = Path(delta_path).read_bytes()
    if _sha256(delta_bytes) != DELTA_SHA256:
        raise SidecarError(f"{delta_path} is not the pinned davetha delta (sha256 {DELTA_SHA256})")
    base_bytes = Path(base_path).read_bytes()
    if BASE_SHA256 and _sha256(base_bytes) != BASE_SHA256:
        raise SidecarError(f"{base_path} is not the pinned base file (sha256 {BASE_SHA256}); run fetch-base")
    _, delta = read_safetensors(delta_bytes)
    _, base = read_safetensors(base_bytes)
    tensors, report = sidecar_tensors(delta, base)
    name, expert_k, head_k = PACKS[pack]
    variants = [(False, "qwen4-heretic-davetha", tensors, sidecar_metadata(pack)),
                (True, "qwen4-heretic-identity", identity_tensors(tensors), sidecar_metadata(pack, True))]
    if test_files and (pack, "routed") in OUTPUT_SHA256:
        variants.append(("routed", "qwen4-heretic-routed-only", routed_only(tensors),
                         sidecar_metadata(pack, variant="routed-only")))
    outputs = []
    for key, stem, chosen, meta in variants:
        data = safetensors_bytes(chosen, meta)
        if _sha256(data) != OUTPUT_SHA256[(pack, key)]:
            raise SidecarError(f"the {stem} output has sha256 {_sha256(data)}, not the pinned "
                               f"{OUTPUT_SHA256[(pack, key)]}; nothing written")
        outputs.append((Path(out_dir) / f"{stem}-{name}.safetensors", data))
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for (path, data), (_, _, chosen, _) in zip(outputs, variants):
        path.write_bytes(data)
        print(f"SIDECAR {path} sha256={_sha256(data)} bytes={len(data)} sites={len(chosen) // 2} "
              f"pack={name} expert_k={expert_k} head_k={head_k}")
    print(json.dumps(report, indent=1, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch-base")
    f.add_argument("out")
    c = sub.add_parser("convert")
    c.add_argument("delta")
    c.add_argument("base")
    c.add_argument("out_dir")
    c.add_argument("--pack", choices=sorted(PACKS), required=True)
    c.add_argument("--test-files", action="store_true",
                   help="also write the routed-only file of the KL reference (a release engine refuses it)")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "fetch-base":
            fetch_base(args.out)
        else:
            if np is None:
                raise SidecarError("convert needs the Python package numpy (pip install numpy)")
            convert(args.delta, args.base, args.out_dir, args.pack, args.test_files)
    except (SidecarError, OSError) as error:
        print(f"{TOOL}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
