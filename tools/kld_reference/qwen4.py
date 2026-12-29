# SPDX-License-Identifier: Apache-2.0
"""Qwen4-MoE adapter for an already verified, local official BF16 snapshot.

Only the optional producer needs PyTorch, safetensors and Transformers. This
module never fetches a model, runs unpinned snapshot code or loads a candidate.
The caller must pin the snapshot and upstream versions and check prefix parity.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from typing import Any

import numpy as np

from .checkpoint import DEFAULT_HOST_LIMIT_BYTES, SpoolBudget, estimate_spool_budget
from .qwen4_encoder import (
    Qwen4Encoder,
    TiktokenQwen4Tokenizer,
    build_behavior_prompts,
    load_pinned_encoding_module,
    mrope_axes,
    tiktoken_vocabulary_sha256,
)
from .schema import canonical, file_sha, sha
from .stream import MAX_QUERIES, Step, capture as stream_capture, coordinates, precision_pair as stream_pair, route

_TEXT = "model.language_model."
_VISION = "model.visual."
_PLE = 1  # Zero-based; the upstream configuration uses one-based layer IDs.
_NGRAM = f"{_TEXT}layers.{_PLE}.ple.ple_embedding.ngram_embedding."
_HEAD = "lm_head.weight"
_EXPERT_ROWS = 64
_IMAGE_PAD = 248056  # Expanded Qwen4 image placeholder, not either wrapper token.
_JSON_LIMIT = 16 * 1024**2  # Metadata only, never checkpoint payloads.
_HEADER_LIMIT = 100 * 1024**2
_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_DEFAULT_STD = (0.5, 0.5, 0.5)
_DEFAULT_RESCALE = 1.0 / 255.0
_DTYPE_BYTES = {
    "BOOL": 1, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}
_FLOAT_DTYPES = frozenset({"F16", "BF16", "F32", "F64"})
_OPEN_RO_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate snapshot metadata key")
    return result


def _local(root, name):
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("invalid snapshot file name")
    candidate = root / name
    if candidate.is_symlink():
        raise ValueError("snapshot file must not be a symlink")
    path = candidate.resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("snapshot file outside local root")
    return path


def _read_regular_bytes(path: Path, *, limit: int, label: str, dir_fd: int | None = None) -> bytes:
    try:
        if dir_fd is None:
            fd = os.open(path, _OPEN_RO_FLAGS)
        else:
            fd = os.open(path, _OPEN_RO_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
            raise ValueError(f"oversized or non-regular {label}")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read(limit + 1)
    finally:
        os.close(fd)
    if len(data) > limit:
        raise ValueError(f"oversized {label}")
    return data


def _hash_regular_file(path: Path, label: str) -> str:
    try:
        fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"{label} must not be a symlink") from exc
        raise ValueError(f"unreadable {label}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} must be a regular file")
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()
    finally:
        os.close(fd)


def _metadata(root, name):
    path = _local(root, name)
    data = _read_regular_bytes(path, limit=_JSON_LIMIT, label="snapshot metadata")
    try:
        parsed = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid snapshot metadata JSON") from exc
    if type(parsed) is not dict:
        raise ValueError("snapshot metadata must be a JSON object")
    return parsed


def _read_safetensors_header_with_stat(path: Path) -> tuple[int, tuple[int, int, int, int, int], dict[str, Any]]:
    try:
        fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("safetensors file must not be a symlink") from exc
        raise ValueError("unreadable safetensors file") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("safetensors path must be a regular file")
        if st.st_size < 8:
            raise ValueError("short safetensors header length")
        with os.fdopen(fd, "rb", closefd=False) as source:
            raw_len = source.read(8)
            if len(raw_len) != 8:
                raise ValueError("short safetensors header length")
            header_len, = struct.unpack("<Q", raw_len)
            if header_len < 2 or header_len > _HEADER_LIMIT or header_len > st.st_size - 8:
                raise ValueError("invalid safetensors header size")
            raw_header = source.read(header_len)
            if len(raw_header) != header_len:
                raise ValueError("truncated safetensors header")
        file_stat = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
    finally:
        os.close(fd)
    try:
        header = json.loads(
            raw_header.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid safetensors header JSON") from exc
    if type(header) is not dict:
        raise ValueError("safetensors header must be a JSON object")
    return 8 + header_len, file_stat, header


def _read_safetensors_header_with_size(path: Path) -> tuple[int, int, dict[str, Any]]:
    data_offset, file_stat, header = _read_safetensors_header_with_stat(path)
    return data_offset, file_stat[2], header


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    data_offset, _, header = _read_safetensors_header_with_size(path)
    return data_offset, header


def _json_safe(value: Any) -> Any:
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else str(value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    return str(value)


def _config_payload(cfg: Any) -> dict[str, Any] | None:
    if cfg is None:
        return None
    raw = cfg.to_dict() if callable(getattr(cfg, "to_dict", None)) else dict(vars(cfg))
    return _json_safe(raw)


def _is_ple_shard(name: str) -> bool:
    return name.startswith(_NGRAM + "shard_")


@dataclass(frozen=True)
class MemoryBudget:
    """Measured snapshot, layer, vision, indexer, head, and residual spool budgets."""

    arm: str
    device: str
    total_snapshot_bytes: int
    peak_layer_bytes: int
    peak_layer_index: int
    ple_table_bytes: int
    ple_working_bytes: int
    vision_tower_bytes: int
    head_tile_bytes: int
    index_block_bytes: int
    spool: SpoolBudget

    def to_dict(self) -> dict[str, Any]:
        return dict(
            arm=self.arm,
            device=self.device,
            total_snapshot_bytes=self.total_snapshot_bytes,
            peak_layer_bytes=self.peak_layer_bytes,
            peak_layer_index=self.peak_layer_index,
            ple_table_bytes=self.ple_table_bytes,
            ple_working_bytes=self.ple_working_bytes,
            vision_tower_bytes=self.vision_tower_bytes,
            head_tile_bytes=self.head_tile_bytes,
            index_block_bytes=self.index_block_bytes,
            spool=self.spool.to_dict(),
        )


def _finite_number(value: Any, name: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"invalid vision processor {name}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"invalid vision processor {name}") from exc
    if not math.isfinite(out):
        raise ValueError(f"invalid vision processor {name}")
    if positive and out <= 0:
        raise ValueError(f"non-positive vision processor {name}")
    return out


def vision_processor_config(root: Path, vision_config=None) -> dict[str, Any]:
    """Validate optional preprocessor_config.json against pinned Qwen4 vision rules."""
    cfg = dict(
        rescale_factor=_DEFAULT_RESCALE,
        image_mean=list(_DEFAULT_MEAN),
        image_std=list(_DEFAULT_STD),
        patch_size=getattr(vision_config, "patch_size", 16),
        spatial_merge_size=getattr(vision_config, "spatial_merge_size", 2),
        temporal_patch_size=getattr(vision_config, "temporal_patch_size", 2),
        source_sha256=None,
    )
    base = Path(root).resolve(strict=True)
    dir_fd = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        try:
            raw_bytes = _read_regular_bytes(
                Path("preprocessor_config.json"),
                limit=_JSON_LIMIT,
                label="vision processor config",
                dir_fd=dir_fd,
            )
        except FileNotFoundError:
            return cfg
    finally:
        os.close(dir_fd)

    try:
        data = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_unique,
            parse_constant=_reject_json_constant,
        )
    except (ValueError, RecursionError) as exc:
        raise ValueError("invalid vision processor config JSON") from exc
    if type(data) is not dict:
        raise ValueError("vision processor config must be a JSON object")
    if data.get("do_rescale", True) is not True or data.get("do_normalize", True) is not True:
        raise ValueError("unsupported vision processor rescale or normalize flag")
    rescale = _finite_number(data.get("rescale_factor", _DEFAULT_RESCALE), "rescale_factor", positive=True)
    raw_mean = data.get("image_mean", list(_DEFAULT_MEAN))
    raw_std = data.get("image_std", list(_DEFAULT_STD))
    if not isinstance(raw_mean, (list, tuple)) or not isinstance(raw_std, (list, tuple)):
        raise ValueError("invalid vision processor normalization parameters")
    if len(raw_mean) != 3 or len(raw_std) != 3:
        raise ValueError("invalid vision processor normalization parameters")
    mean = [_finite_number(v, "image_mean") for v in raw_mean]
    std = [_finite_number(v, "image_std", positive=True) for v in raw_std]
    for field, alias in (("patch_size", "patch_size"), ("spatial_merge_size", "merge_size"),
                         ("temporal_patch_size", "temporal_patch_size")):
        if alias in data:
            val = data[alias]
            if type(val) is not int or val != cfg[field]:
                raise ValueError(f"vision processor {alias} differs from model vision_config")
    cfg.update(
        rescale_factor=rescale,
        image_mean=mean,
        image_std=std,
        source_sha256=sha(raw_bytes),
    )
    return cfg


def patchify_rgb(
    pixels: bytes,
    *,
    patch_size: int = 16,
    spatial_merge_size: int = 2,
    temporal_patch_size: int = 2,
    rescale_factor: float = _DEFAULT_RESCALE,
    image_mean: tuple[float, float, float] = _DEFAULT_MEAN,
    image_std: tuple[float, float, float] = _DEFAULT_STD,
    height: int | None = None,
    width: int | None = None,
) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Convert raw uint8 RGB bytes into Qwen4 merge-block patches and (T, H, W) grid."""
    if not isinstance(pixels, bytes) or not pixels or len(pixels) % 3 != 0:
        raise ValueError("invalid raw RGB image bytes")
    total_pixels = len(pixels) // 3
    if height is None and width is None:
        side = math.isqrt(total_pixels)
        if side * side != total_pixels:
            raise ValueError("non-square RGB payload requires explicit height and width")
        height = width = side
    elif type(height) is not int or type(width) is not int or height <= 0 or width <= 0 or height * width != total_pixels:
        raise ValueError("RGB payload size differs from height * width * 3")
    unit = patch_size * spatial_merge_size
    if height % unit != 0 or width % unit != 0:
        raise ValueError("image dimensions must be multiples of patch_size * spatial_merge_size")
    rgb = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width, 3)
    mean = np.asarray(image_mean, dtype=np.float32)
    std = np.asarray(image_std, dtype=np.float32)
    norm = (rgb.astype(np.float32) * np.float32(rescale_factor) - mean) / std
    frames = np.broadcast_to(norm.transpose(2, 0, 1)[None], (temporal_patch_size, 3, height, width))
    gh, gw = height // patch_size, width // patch_size
    blocks = frames.reshape(
        1, temporal_patch_size, 3,
        gh // spatial_merge_size, spatial_merge_size, patch_size,
        gw // spatial_merge_size, spatial_merge_size, patch_size,
    )
    ordered = blocks.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = np.ascontiguousarray(
        ordered.reshape(gh * gw, 3 * temporal_patch_size * patch_size * patch_size),
        dtype=np.float32,
    )
    return patches, (1, gh, gw)


class Shards:
    """Read individual tensors or bounded slices. No persistent shard mappings."""

    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        index_meta = _metadata(self.root, "model.safetensors.index.json")
        weight_map = index_meta.get("weight_map")
        if type(weight_map) is not dict or not weight_map:
            raise ValueError("empty snapshot index")
        for tensor_name, shard_name in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name or not isinstance(shard_name, str):
                raise ValueError("invalid snapshot weight_map entry")
        self.files = weight_map
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._file_sizes: dict[str, int] = {}
        self._handle_scopes: list[tuple[frozenset[str] | None, dict[str, Any], ExitStack]] = []

    def _open(self, name):
        from safetensors import safe_open

        path = _local(self.root, self.files[name])
        return safe_open(path, framework="pt", device="cpu")

    @contextmanager
    def cached_shards(self, filenames: frozenset[str] | None = None):
        """Reuse open safetensors handles for selected shards only inside this block."""
        handles: dict[str, Any] = {}
        with ExitStack() as stack:
            scope = (filenames, handles, stack)
            self._handle_scopes.append(scope)
            try:
                yield handles
            finally:
                self._handle_scopes.remove(scope)

    @contextmanager
    def _handle(self, name: str):
        filename = self.files[name]
        for allowed, handles, stack in reversed(self._handle_scopes):
            if allowed is None or filename in allowed:
                source = handles.get(filename)
                if source is None:
                    source = stack.enter_context(self._open(name))
                    handles[filename] = source
                yield source
                return
        with self._open(name) as source:
            yield source

    def _header(self, filename: str) -> tuple[int, dict[str, Any]]:
        if filename not in self._headers:
            path = _local(self.root, filename)
            data_offset, file_size, header = _read_safetensors_header_with_size(path)
            self._headers[filename] = (data_offset, header)
            self._file_sizes[filename] = file_size
        return self._headers[filename]

    def has_prefix(self, prefix: str) -> bool:
        return any(name.startswith(prefix) for name in self.files)

    def names_with_prefix(self, prefix: str) -> list[str]:
        return sorted(name for name in self.files if name.startswith(prefix))

    def tensor_meta(self, name: str) -> tuple[str, tuple[int, ...], int]:
        if name == "__metadata__" or name not in self.files:
            raise ValueError(f"unknown tensor {name!r}")
        filename = self.files[name]
        data_offset, header = self._header(filename)
        file_size = self._file_sizes[filename]
        entry = header.get(name)
        if type(entry) is not dict:
            raise ValueError(f"invalid tensor header entry for {name}")
        dtype_str = entry.get("dtype")
        if not isinstance(dtype_str, str) or dtype_str not in _DTYPE_BYTES:
            raise ValueError(f"unsupported tensor dtype for {name}")
        raw_shape = entry.get("shape")
        if (not isinstance(raw_shape, list) or len(raw_shape) > 32
                or any(type(dim) is not int or dim < 0 for dim in raw_shape)):
            raise ValueError(f"invalid tensor shape for {name}")
        shape = tuple(raw_shape)
        offsets = entry.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or type(offsets[0]) is not int or type(offsets[1]) is not int):
            raise ValueError(f"invalid tensor offsets for {name}")
        start, stop = offsets
        data_bytes = file_size - data_offset
        if start < 0 or stop <= start or stop > data_bytes:
            raise ValueError(f"invalid tensor byte range for {name}")
        nbytes = stop - start
        expected_nbytes = math.prod(shape) * _DTYPE_BYTES[dtype_str]
        if nbytes != expected_nbytes:
            raise ValueError(f"tensor byte span mismatch for {name}")
        return dtype_str, shape, nbytes

    def tensor_bytes(self, name: str, *, float_bytes: int | None = None) -> int:
        dtype_str, shape, nbytes = self.tensor_meta(name)
        if float_bytes is not None and dtype_str in _FLOAT_DTYPES:
            return math.prod(shape) * float_bytes
        if dtype_str not in _DTYPE_BYTES:
            return nbytes
        return math.prod(shape) * _DTYPE_BYTES[dtype_str]

    def shard_digests(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for filename in sorted(set(self.files.values())):
            result[filename] = _hash_regular_file(_local(self.root, filename), filename)
        return result

    def tower_digest(self, prefix: str = _VISION, owner: str | None = "vision_k6.safetensors") -> str | None:
        """Compute canonical vision tower digest matching C++ kld_bundle.h TowerDigest."""
        tensors: dict[str, tuple[Path, tuple[int, int, int, int, int], str, str, int, int]] = {}
        owned = owner is not None and (self.root / owner).exists()
        if owned:
            files = [owner]
        else:
            files = sorted({self.files[name] for name in self.files if name.startswith(prefix)})
        for filename in files:
            path = _local(self.root, filename)
            data_offset, file_stat, header = _read_safetensors_header_with_stat(path)
            data_bytes = file_stat[2] - data_offset
            for name, entry in header.items():
                if name == "__metadata__" or not name.startswith(prefix):
                    continue
                if name in tensors:
                    raise ValueError(f"duplicate vision tensor {name}")
                if type(entry) is not dict:
                    raise ValueError(f"invalid vision tensor entry for {name}")
                dtype_str = entry.get("dtype")
                raw_shape = entry.get("shape")
                offsets = entry.get("data_offsets")
                if (not isinstance(dtype_str, str) or not isinstance(raw_shape, list)
                        or any(type(dim) is not int or dim < 0 for dim in raw_shape)
                        or not isinstance(offsets, list) or len(offsets) != 2
                        or type(offsets[0]) is not int or type(offsets[1]) is not int):
                    raise ValueError(f"invalid vision tensor metadata for {name}")
                start, stop = offsets
                if start < 0 or stop <= start or stop > data_bytes:
                    raise ValueError(f"invalid vision tensor offsets for {name}")
                shape_json = json.dumps(raw_shape, separators=(",", ":"))
                tensors[name] = (path, file_stat, dtype_str, shape_json, data_offset + start, stop - start)
        if not tensors:
            return None
        digest_obj = hashlib.sha256()
        for name in sorted(tensors):
            path, expected_stat, dtype_str, shape_json, offset, size = tensors[name]
            for part in (name, dtype_str, shape_json):
                digest_obj.update(part.encode("utf-8") + b"\x00")
            try:
                fd = os.open(path, _OPEN_RO_FLAGS)
            except OSError as exc:
                raise ValueError(f"unreadable vision shard for {name}") from exc
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(f"vision shard must be a regular file for {name}")
                actual_stat = (st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns, st.st_mtime_ns)
                if actual_stat != expected_stat:
                    raise ValueError(f"vision shard changed after header read for {name}")
                with os.fdopen(fd, "rb", closefd=False) as source:
                    source.seek(offset)
                    left = size
                    while left:
                        chunk = source.read(min(left, 1 << 20))
                        if not chunk:
                            raise ValueError("short vision tensor read")
                        digest_obj.update(chunk)
                        left -= len(chunk)
            finally:
                os.close(fd)
        return digest_obj.hexdigest()

    def shape(self, name):
        with self._handle(name) as source:
            return tuple(source.get_slice(name).get_shape())

    def get(self, name, selection=None):
        with self._handle(name) as source:
            if selection is None:
                return source.get_tensor(name)
            return source.get_slice(name)[selection]

    def ngram_parts(self):
        pattern = re.compile(re.escape(_NGRAM) + r"shard_(\d+)\.weight")
        parts = sorted((int(m[1]), name) for name in self.files if (m := pattern.fullmatch(name)))
        if not parts or [i for i, _ in parts] != list(range(len(parts))):
            raise ValueError("missing or duplicate PLE shard")
        offset = 0
        for _, name in parts:
            size, width = self.shape(name)
            if size <= 0 or width <= 0:
                raise ValueError("invalid PLE table shape")
            yield offset, offset + size, name, width
            offset += size


def _tiled_projection(inputs, project, out_features, tile_rows):
    """Keep the GEMM shape fixed when more tokens follow the prefix."""
    import torch

    output = inputs.new_empty((*inputs.shape[:-1], out_features))
    for start in range(0, inputs.shape[-2], tile_rows):
        tile = inputs[..., start:start + tile_rows, :]
        rows = tile.shape[-2]
        if rows < tile_rows:
            tile = torch.nn.functional.pad(tile, (0, 0, 0, tile_rows - rows))
        output[..., start:start + rows, :] = project(tile)[..., :rows, :]
    return output


def _prefix_invariant_linear(inputs, weight):
    import torch

    def project(tile):
        return torch.nn.functional.linear(tile, weight)

    return _tiled_projection(inputs, project, weight.shape[0], _EXPERT_ROWS)


def _prefix_invariant_experts(experts):
    """Keep the upstream routing, activation, weighting and accumulation order."""
    import torch

    class ExpertLinears(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            # Only the eager experts' gate/up and down projections use this mode.
            if func is torch.nn.functional.linear:
                return _prefix_invariant_linear(*args, **(kwargs or {}))
            return func(*args, **(kwargs or {}))

    class TiledExperts(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args, **kwargs):
            with ExpertLinears():
                return self.inner(*args, **kwargs)

    return TiledExperts(experts).eval()


def route_scores(gate, args, output):
    """The Qwen4 gate returns raw logits, renormalized top-k weights and selected IDs."""
    import torch
    return torch.nn.functional.softmax(output[0], dim=-1, dtype=torch.float32)


class Qwen4:
    """Use the upstream causal decoder, vision blocks, rotary, PLE and final mixer.

    The only PLE substitution is the backing embedding lookup. When vision weights
    and vision_config are present, image spans run through the upstream vision
    tower in the active precision arm; missing vision support fails closed.
    """

    full_sequence = True

    @classmethod
    def from_snapshot(cls, root: Path, **options):
        from transformers import Qwen4MoeConfig

        store = Shards(root)
        config = _metadata(store.root, "config.json")
        if config.get("model_type") != "qwen4_moe":
            raise ValueError("not a Qwen4 MoE snapshot")
        model = Qwen4MoeConfig(**config)
        if options.pop("image_token_id", model.image_token_id) != model.image_token_id:
            raise ValueError("image token differs from the snapshot")
        if "vision_config" not in options:
            has_vision = (
                not config.get("language_model_only", False)
                and getattr(model, "vision_config", None) is not None
                and store.has_prefix(_VISION)
            )
            options["vision_config"] = model.vision_config if has_vision else None
        if options.get("vision_config") is not None and "processor_config" not in options:
            options["processor_config"] = vision_processor_config(store.root, options["vision_config"])
        return cls(model.text_config, store, image_token_id=model.image_token_id, **options)

    def __init__(self, config, store: Shards, *, upstream=None, device="cpu",
                 head_tile=4096, image_encoder=None, image_encoder_fingerprint: str | None = None,
                 image_token_id=None, vision_config=None, processor_config=None, route_scores=route_scores):
        import torch
        if upstream is None:
            from transformers.models.qwen4_moe import modeling_qwen4_moe as upstream
        self.torch, self.upstream, self.store = torch, upstream, store
        self.device = torch.device(device)
        self.image_encoder = image_encoder
        self.image_encoder_fingerprint = image_encoder_fingerprint
        self.vision_cfg = copy(vision_config) if vision_config is not None else None
        if self.vision_cfg is not None:
            self.vision_cfg._attn_implementation = "eager"
        self.processor_cfg = (
            dict(processor_config)
            if processor_config is not None
            else (
                vision_processor_config(store.root, self.vision_cfg)
                if self.vision_cfg is not None
                else None
            )
        )
        self.route_scores = route_scores
        self.cfg = copy(config)
        self.cfg._attn_implementation = "eager"
        self.cfg._experts_implementation = "eager"
        self.width = config.hidden_size * config.hc_count
        self.vocab_size = config.vocab_size
        if image_token_id is None:
            image_token_id = getattr(config, "image_token_id", _IMAGE_PAD)
        self.image_token_id = image_token_id
        self.visits = tuple(range(config.num_hidden_layers))
        if tuple(config.ple_layer_ids) != (_PLE + 1,) or _PLE not in self.visits:
            raise ValueError("expected Qwen4 PLE only at decoder layer 1")
        if type(head_tile) is not int or head_tile < 1:
            raise ValueError("invalid head tile")
        self.head_tile = head_tile
        for name in (_TEXT + "embed_tokens.weight", _HEAD):
            if store.shape(name) != (self.vocab_size, config.hidden_size):
                raise ValueError("wrong Qwen4 vocabulary or embedding width")
        self._in_execution = False
        self._embed_cache_stack: ExitStack | None = None

    def _ensure_embed_cache(self) -> None:
        if not self._in_execution or self._embed_cache_stack is not None:
            return
        embed_file = self.store.files[_TEXT + "embed_tokens.weight"]
        stack = ExitStack()
        try:
            stack.enter_context(self.store.cached_shards(frozenset({embed_file})))
        except BaseException:
            stack.close()
            raise
        self._embed_cache_stack = stack

    def _close_embed_cache(self) -> None:
        stack = self._embed_cache_stack
        self._embed_cache_stack = None
        if stack is not None:
            stack.close()

    def ple_table_bytes(self, *, arm: str = "native") -> int:
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        float_bytes = 2 if arm == "native" else 4
        return sum(
            self.store.tensor_bytes(name, float_bytes=float_bytes)
            for name in self.store.names_with_prefix(_NGRAM + "shard_")
        )

    def ple_working_bytes(self, cases, *, arm: str = "native") -> int:
        """Bound resident unique-row PLE lookup memory for one sequence."""
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        shard_names = self.store.names_with_prefix(_NGRAM + "shard_")
        if not shard_names:
            return 0
        total_rows = 0
        width = 0
        for name in shard_names:
            _, shape, _ = self.store.tensor_meta(name)
            total_rows += shape[0]
            width = shape[1]
        max_seq = max(len(c.ids) - 1 for c in cases)
        heads = max(1, int(getattr(self.cfg, "heads_per_ngram", 8)))
        unique_rows = min(total_rows, max_seq * heads)
        float_bytes = 2 if arm == "native" else 4
        return unique_rows * width * float_bytes

    def layer_bytes(self, index: int, *, arm: str = "native", include_ple_shards: bool = False) -> int:
        """Resident weight bytes for decoder layer `index` (excludes on-disk PLE shards by default)."""
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        float_bytes = 2 if arm == "native" else 4
        prefix = f"{_TEXT}layers.{index}."
        return sum(
            self.store.tensor_bytes(name, float_bytes=float_bytes)
            for name in self.store.names_with_prefix(prefix)
            if include_ple_shards or not _is_ple_shard(name)
        )

    def vision_bytes(self, *, arm: str = "native") -> int:
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        float_bytes = 2 if arm == "native" else 4
        return sum(self.store.tensor_bytes(name, float_bytes=float_bytes)
                   for name in self.store.names_with_prefix(_VISION))

    def memory_budget(
        self,
        cases,
        *,
        arm: str = "native",
        host_limit_bytes: int = DEFAULT_HOST_LIMIT_BYTES,
        resident_limit_bytes: int | None = None,
        max_block_size: int = 1024,
    ) -> MemoryBudget:
        """Report exact measured layer, PLE working-set, vision, indexer, head, and spool budgets."""
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        cases = tuple(cases)
        if not cases:
            raise ValueError("empty case queue")
        total_snapshot = sum(self.store.tensor_bytes(name) for name in self.store.files)
        ple_table = self.ple_table_bytes(arm=arm)
        ple_working = self.ple_working_bytes(cases, arm=arm)
        layer_sizes = [
            (self.layer_bytes(idx, arm=arm) + (ple_working if idx == _PLE else 0), idx)
            for idx in self.visits
        ]
        peak_layer_bytes, peak_layer_index = max(layer_sizes, key=lambda pair: (pair[0], -pair[1]))
        vis_bytes = self.vision_bytes(arm=arm) if self.vision_cfg is not None else 0
        head_rows = min(self.vocab_size, self.head_tile)
        head_bytes = head_rows * self.cfg.hidden_size * 4  # Head projects in FP32 in both arms.
        max_seq = max(len(c.ids) - 1 for c in cases)
        compress = max(1, int(getattr(self.cfg, "indexer_compress_ratio", 4)))
        index_heads = int(getattr(self.cfg, "indexer_n_heads", 4))
        index_queries = min(max_seq, 1024)
        index_groups = (max_seq + compress - 1) // compress
        index_block = index_heads * index_queries * index_groups * 4
        spool = estimate_spool_budget(
            cases,
            self.width,
            peak_layer_bytes=max(peak_layer_bytes, vis_bytes),
            host_limit_bytes=host_limit_bytes,
            resident_limit_bytes=resident_limit_bytes,
            max_block_size=max_block_size,
        )
        return MemoryBudget(
            arm=arm,
            device=str(self.device),
            total_snapshot_bytes=total_snapshot,
            peak_layer_bytes=peak_layer_bytes,
            peak_layer_index=peak_layer_index,
            ple_table_bytes=ple_table,
            ple_working_bytes=ple_working,
            vision_tower_bytes=vis_bytes,
            head_tile_bytes=head_bytes,
            index_block_bytes=index_block,
            spool=spool,
        )

    def fingerprint(
        self,
        arm: str,
        *,
        shard_digests: dict[str, str] | None = None,
        image_encoder_fingerprint: str | None = None,
    ) -> str:
        """Bind resumable checkpoints to weights, full text/vision/processor configs, arm, and device."""
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        enc_fp = image_encoder_fingerprint or self.image_encoder_fingerprint
        if self.image_encoder is not None:
            if not isinstance(enc_fp, str) or not enc_fp:
                raise ValueError("custom image_encoder requires an explicit image_encoder_fingerprint")
        shards = dict(shard_digests) if shard_digests is not None else self.store.shard_digests()
        payload = dict(
            # Captures with full-length attention and untiled experts cannot resume here.
            schema=3,
            expert_rows=_EXPERT_ROWS,
            arm=arm,
            device=self.device.type,
            head_tile=self.head_tile,
            image_token_id=self.image_token_id,
            width=self.width,
            vocab_size=self.vocab_size,
            visits=list(self.visits),
            text_config=_config_payload(self.cfg),
            vision_config=_config_payload(self.vision_cfg),
            processor_config=_json_safe(self.processor_cfg),
            image_encoder_fingerprint=enc_fp,
            weight_map=self.store.files,
            shards=shards,
        )
        return sha(canonical(payload))

    def capture(
        self,
        cases,
        *,
        arm: str = "native",
        checkpoint_dir: Path | None = None,
        host_limit_bytes: int = DEFAULT_HOST_LIMIT_BYTES,
        block_size: int | None = None,
        scratch: Path | None = None,
        shard_digests: dict[str, str] | None = None,
        on_progress=None,
    ):
        """Run layer-outer capture with measured spool budgets and optional SHA-256 checkpoints."""
        cases = tuple(cases)
        budget = self.memory_budget(cases, arm=arm, host_limit_bytes=host_limit_bytes)
        chosen_block = block_size if block_size is not None else budget.spool.recommended_block_size
        fp = self.fingerprint(arm, shard_digests=shard_digests) if checkpoint_dir is not None else None
        return stream_capture(
            self,
            cases,
            arm=arm,
            block_size=chosen_block,
            max_block_size=max(MAX_QUERIES, chosen_block),
            memory_bytes=max(1, budget.spool.resident_limit_bytes),
            scratch=scratch,
            checkpoint_dir=checkpoint_dir,
            model_fingerprint=fp,
            on_progress=on_progress,
        )

    def precision_pair(
        self,
        cases,
        *,
        checkpoint_dir: Path | None = None,
        host_limit_bytes: int = DEFAULT_HOST_LIMIT_BYTES,
        block_size: int | None = None,
        scratch: Path | None = None,
        shard_digests: dict[str, str] | None = None,
        on_progress=None,
    ):
        """Run native, bit-identical native repeat, and promoted FP32 with cached shard digests."""
        cases = tuple(cases)
        budget = self.memory_budget(cases, arm="fp32", host_limit_bytes=host_limit_bytes)
        chosen_block = block_size if block_size is not None else budget.spool.recommended_block_size
        fp_fn = None
        if checkpoint_dir is not None:
            cached = dict(shard_digests) if shard_digests is not None else self.store.shard_digests()
            fp_fn = lambda target_arm: self.fingerprint(target_arm, shard_digests=cached)
        return stream_pair(
            self,
            cases,
            block_size=chosen_block,
            max_block_size=max(MAX_QUERIES, chosen_block),
            memory_bytes=max(1, budget.spool.resident_limit_bytes),
            scratch=scratch,
            checkpoint_dir=checkpoint_dir,
            model_fingerprint=fp_fn,
            on_progress=on_progress,
        )

    @contextmanager
    def execution(self, arm):
        torch = self.torch
        if any(name.startswith("CRUCIBLE_") for name in os.environ):
            raise ValueError("reference environment contains engine overrides")
        if not callable(self.route_scores):
            raise ValueError("missing upstream post-bias routing score extractor")
        if torch.get_float32_matmul_precision() != "highest":
            raise ValueError("reduced FP32 matmul precision")
        self.dtype = {"native": torch.bfloat16, "fp32": torch.float32}[arm]
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        prev_in_execution = self._in_execution
        prev_embed_stack = self._embed_cache_stack
        self._in_execution = True
        self._embed_cache_stack = None
        try:
            torch.use_deterministic_algorithms(True)
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=False), self.device:
                yield
        finally:
            try:
                self._close_embed_cache()
            finally:
                self._in_execution = prev_in_execution
                self._embed_cache_stack = prev_embed_stack
                torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def _tensor(self, name, selection=None, *, integer=None):
        tensor = self.store.get(name, selection)
        if integer is not None:
            if tensor.dtype != integer:
                raise ValueError("incorrect integer buffer type")
            return tensor.to(self.device)  # Keep integer hash parameters exact.
        if tensor.dtype != self.torch.bfloat16:
            raise ValueError("expected official BF16 tensor")
        return tensor.to(device=self.device, dtype=self.dtype)

    def _load(self, module, prefix):
        state = {}
        for name, spec in module.state_dict().items():
            integer = None if spec.is_floating_point() else spec.dtype
            state[name] = self._tensor(prefix + name, integer=integer)
        module.load_state_dict(state, strict=True, assign=True)
        if any(t.is_meta for t in module.buffers()):
            raise ValueError("uninitialized upstream buffer")
        return module.eval()

    def _load_vision_model(self):
        torch = self.torch
        with torch.device("meta"):
            vision = self.upstream.Qwen4MoeVisionModel(self.vision_cfg)
        vision.rotary_emb = self.upstream.Qwen4MoeVisionRotaryEmbedding(self.vision_cfg).to(self.device).eval()
        return self._load(vision, _VISION)

    def _encode_vision_images(self, images):
        torch = self.torch
        proc = self.processor_cfg
        patch = int(self.vision_cfg.patch_size)
        merge = int(self.vision_cfg.spatial_merge_size)
        temporal = int(self.vision_cfg.temporal_patch_size)
        vision = self._load_vision_model()
        encoded = []
        try:
            for image in images:
                patches_np, grid = patchify_rgb(
                    image.pixels,
                    patch_size=patch,
                    spatial_merge_size=merge,
                    temporal_patch_size=temporal,
                    rescale_factor=proc["rescale_factor"],
                    image_mean=proc["image_mean"],
                    image_std=proc["image_std"],
                )
                expected_tokens = (grid[1] // merge) * (grid[2] // merge)
                if expected_tokens != image.stop - image.start:
                    raise ValueError("image expansion does not match the input span")
                patches = torch.tensor(patches_np, device=self.device, dtype=self.dtype)
                grid_thw = torch.tensor([list(grid)], device=self.device, dtype=torch.long)
                out = vision(patches, grid_thw)
                pooled = out.pooler_output
                if pooled.shape != (expected_tokens, self.cfg.hidden_size) or pooled.dtype != self.dtype:
                    raise ValueError("vision tower output shape or precision differs")
                encoded.append((image, pooled))
        finally:
            del vision
        return encoded

    def embedding(self, images):
        torch = self.torch
        if images and self.image_encoder is None and self.vision_cfg is None:
            raise ValueError("missing pinned image encoder")
        if not images:
            encoded = []
        elif self.image_encoder is not None:
            encoded = []
            for image in images:
                patches = self.image_encoder(image, self.dtype)
                if patches.shape != (image.stop - image.start, self.cfg.hidden_size) or patches.dtype != self.dtype:
                    raise ValueError("image expansion does not match the input span")
                encoded.append((image, patches.to(self.device)))
        else:
            encoded = self._encode_vision_images(images)

        def embed(block):
            self._ensure_embed_cache()
            ids, inverse = torch.unique(torch.tensor(block.ids), return_inverse=True)
            x = self._tensor(_TEXT + "embed_tokens.weight", ids.tolist())[inverse]
            slots = set()
            for image, patches in encoded:
                if block.axes is None:
                    raise ValueError("missing image rotary coordinates")
                lo, hi = max(image.start, block.start), min(image.stop, block.stop)
                if lo < hi:
                    slots.update(range(lo, hi))
                    x[lo - block.start:hi - block.start] = patches[lo - image.start:hi - image.start]
            expected = {p for p, token in enumerate(block.ids, block.start) if token == self.image_token_id}
            if slots != expected:
                raise ValueError("image positions differ from the expanded token IDs")
            return x.repeat(1, self.cfg.hc_count).float().cpu().numpy()
        return embed

    def _lookup(self):
        torch = self.torch
        parts = tuple(self.store.ngram_parts())
        if len(parts) != getattr(self.cfg, "split_ngram_parts", len(parts)):
            raise ValueError("PLE shard count differs from the configuration")
        width = parts[0][3]
        if any(part[3] != width for part in parts):
            raise ValueError("inconsistent PLE row width")
        read, dtype = self._tensor, self.dtype

        class Lookup(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

            def forward(self, rows):
                ids, inverse = torch.unique(rows, return_inverse=True)
                if ids.numel() == 0 or ids.min() < 0 or ids.max() >= parts[-1][1]:
                    raise ValueError("PLE row outside table")
                result = torch.empty(len(ids), width, dtype=dtype)
                for start, stop, name, _ in parts:
                    mask = (start <= ids) & (ids < stop)
                    if mask.any():
                        result[mask] = read(name, (ids[mask] - start).tolist())
                return result[inverse]
        return Lookup()

    def _inputs(self, block, x):
        torch = self.torch
        mask_args = dict(config=self.cfg, inputs_embeds=x[..., :self.cfg.hidden_size],
                         attention_mask=None, cache=None)
        counts = self.upstream.create_compression_mask(**mask_args)
        conv = self.upstream.create_recurrent_attention_mask(**mask_args)
        ids = torch.tensor([block.ids], dtype=torch.long)
        if conv is not None:
            eos = self.cfg.eos_token_id
            ids = torch.where(conv.bool(), ids, eos[0] if isinstance(eos, list) else eos)
        return dict(ple_input_ids=ids, attention_mask=counts, conv_mask=conv, cache=None)

    @contextmanager
    def layer(self, index):
        torch = self.torch
        self._close_embed_cache()
        with torch.device("meta"):
            layer = self.upstream.Qwen4MoeTextDecoderLayer(self.cfg, index)
        if (layer.ple is not None) != (index == _PLE):
            raise ValueError("incorrect upstream PLE placement")
        with ExitStack() as stack:
            if layer.ple is not None:
                ple_files = frozenset(
                    self.store.files[name]
                    for name in self.store.names_with_prefix(_NGRAM + "shard_")
                )
                stack.enter_context(self.store.cached_shards(ple_files))
                layer.ple.ple_embedding.ngram_embedding = self._lookup()
            self._load(layer, f"{_TEXT}layers.{index}.")
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts = _prefix_invariant_experts(layer.mlp.experts)
            if layer.layer_type == "indexed_attention":
                from .qwen4_attention import BlockedAttention
                layer.self_attn = BlockedAttention(layer.self_attn, self.upstream).eval()
            rotary = self.upstream.Qwen4MoeTextRotaryEmbedding(config=self.cfg).eval()
            traces = []

            def record_gate(module, args, output):
                # Observe the real gate decision. Never infer routes from output logits.
                _, _, selected = output
                k = self.cfg.num_experts_per_tok
                scores = self.route_scores(module, args, output)
                if selected.shape[-1] != k or scores.shape != (*selected.shape[:-1], self.cfg.num_experts):
                    raise ValueError("unexpected upstream route width")
                traces.append((selected, scores))

            def forward(block, hidden, cache):
                if cache is not None or block.start:
                    raise ValueError("Qwen4 requires a complete sequence without a cache")
                axes = torch.tensor(coordinates(block.start, block.stop, block.axes), dtype=torch.long).T
                x = torch.tensor(hidden, dtype=self.dtype)[None]
                output = layer(hidden_states=x, position_embeddings=rotary(x, axes[:, None]), **self._inputs(block, x))
                if len(traces) != 1:
                    raise ValueError("missing or duplicate upstream gate decision")
                result = output[0] if isinstance(output, tuple) else output
                if result.shape != x.shape or result.dtype != self.dtype:
                    raise ValueError("incorrect decoder output shape or precision")
                selected, scores = traces.pop()
                ids = selected.reshape(block.stop, self.cfg.num_experts_per_tok)[-block.scored:].tolist()
                ranks = scores.reshape(block.stop, self.cfg.num_experts)[-block.scored:].float().cpu().numpy()
                decisions = tuple(route(tuple(row), rank) for row, rank in zip(ids, ranks, strict=True))
                return Step(result[0].float().cpu().numpy(), None, decisions)

            hook = layer.mlp.gate.register_forward_hook(record_gate)
            stack.callback(hook.remove)
            yield forward

    def project(self, selected):
        torch = self.torch
        self._close_embed_cache()
        with torch.device("meta"):
            mixer = self.upstream.Qwen4MoeTextGatedResidual(self.cfg, use_combine=False)
        self._load(mixer, _TEXT + "hyper_connection_mixer.")
        # A batched GEMM can change the reduction order even between two rows
        # of one batch. Prefix checks require the same arithmetic for every row.
        x = torch.tensor(selected, dtype=self.dtype)
        mixed = [mixer(row).float().squeeze(0) for row in x.split(1)]
        logits = np.empty((len(selected), self.vocab_size), dtype=np.float32)
        for start in range(0, self.vocab_size, self.head_tile):
            tile = slice(start, min(start + self.head_tile, self.vocab_size))
            # Widen BOTH operands before multiplication, never the rounded product.
            weight = self._tensor(_HEAD, tile).float()
            result = torch.stack([torch.mv(weight, row) for row in mixed])
            logits[:, tile] = result.cpu().numpy()
        return logits


__all__ = [
    "MemoryBudget",
    "Qwen4",
    "Qwen4Encoder",
    "Shards",
    "TiktokenQwen4Tokenizer",
    "build_behavior_prompts",
    "load_pinned_encoding_module",
    "mrope_axes",
    "patchify_rgb",
    "route_scores",
    "tiktoken_vocabulary_sha256",
    "vision_processor_config",
]
