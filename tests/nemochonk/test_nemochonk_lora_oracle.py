# SPDX-License-Identifier: Apache-2.0
"""Clean-room CPU oracle tests for NemoChonk Nano PEFT/rsLoRA and ablation composition.

Run on CPU with `python3 tests/nemochonk/test_nemochonk_lora_oracle.py` or `pytest`.
All fixtures are synthetic and self-contained; no external checkpoints or adapters are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
from typing import NamedTuple
import unittest

try:
    import torch
    import torch.nn.functional as F
    from torch import Tensor
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    if __name__ == "__main__":
        sys.exit(77)  # CTest SKIP_RETURN_CODE on hosts without optional PyTorch.
    raise unittest.SkipTest("The NemoChonk LoRA oracle needs PyTorch") from exc

if __package__:
    from . import nemochonk_oracle as o
else:
    import nemochonk_oracle as o


NANO_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
NANO_BLOCKS = 40
NANO_SUBLAYERS = 72
ABLATE_MAX_RANK = 4


def setUpModule():
    global _previous_threads
    _previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)


def tearDownModule():
    torch.set_num_threads(_previous_threads)


def exact(actual, expected, *, equal_nan: bool = False):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=equal_nan)


def full_nano_config() -> o.TinyConfig:
    return o.TinyConfig(
        dim=3072,
        vocab_size=262144,
        n_heads=16,
        index_heads=4,
        index_topk=2048,
        gdp_heads=24,
        key_dim=128,
        value_dim=64,
        dense_dim=12288,
        latent_dim=768,
        expert_dim=4096,
        experts=512,
        topk=10,
        pattern=NANO_PATTERN,
    )


class BlockInfo(NamedTuple):
    block: int
    mixer_sublayer: int
    mixer_kind: str
    ffn_sublayer: int | None
    ffn_kind: str | None
    mixer_weight_layer: int
    ffn_weight_layer: int | None


def block_of_layer(layer_idx: int, pattern: str = NANO_PATTERN) -> int:
    """Mirror BlockOfLayer(layer_idx) from engine/model/nemochonk/ablation.h."""
    if not 0 <= layer_idx < len(pattern):
        raise ValueError(f"Sublayer index {layer_idx} out of range [0, {len(pattern)})")
    block = -1
    for i in range(layer_idx + 1):
        if pattern[i] in ("M", "*"):
            block += 1
    if block < 0:
        raise ValueError(f"Pattern {pattern!r} does not start with a mixer")
    return block


def build_block_table(pattern: str = NANO_PATTERN) -> tuple[BlockInfo, ...]:
    """Invert BlockOfLayer: map each logical block to its mixer and optional FFN sublayers."""
    rows: list[list[object]] = []
    for i, kind in enumerate(pattern):
        if kind in ("M", "*"):
            rows.append([len(rows), i, kind, None, None, i, None])
        elif kind in ("E", "-"):
            if not rows or rows[-1][3] is not None:
                raise ValueError(f"Unexpected FFN {kind!r} at sublayer {i}")
            # Checkpoint stores MoE ('E') on the preceding mixer index, dense ('-') on its own index.
            weight_layer = i - 1 if kind == "E" else i
            rows[-1][3] = i
            rows[-1][4] = kind
            rows[-1][6] = weight_layer
        else:
            raise ValueError(f"Unsupported pattern symbol {kind!r} at sublayer {i}")
    return tuple(BlockInfo(*row) for row in rows)


class ResolvedTarget(NamedTuple):
    block: int
    target: str
    sublayer: int
    sublayer_kind: str
    weight_prefix: str
    in_dim: int
    out_dim: int


def resolve_target(
    block: int,
    target: str,
    blocks: tuple[BlockInfo, ...],
    cfg: o.TinyConfig,
) -> ResolvedTarget:
    """Resolve logical PEFT module (block, target) to checkpoint weight prefix and (in, out) dims."""
    if not 0 <= block < len(blocks):
        raise ValueError(f"Block {block} out of range [0, {len(blocks)})")
    info = blocks[block]
    m_prefix = f"layers.{info.mixer_weight_layer}"
    if target.startswith("self_attn."):
        if info.mixer_kind == "M":
            if target != "self_attn.o_proj":
                raise ValueError(f"GDP block {block} does not support {target}")
            return ResolvedTarget(
                block=block,
                target=target,
                sublayer=info.mixer_sublayer,
                sublayer_kind="M",
                weight_prefix=f"{m_prefix}.attention.wo",
                in_dim=cfg.gdp_heads * cfg.value_dim,
                out_dim=cfg.dim,
            )
        dsa_map = {
            "self_attn.q_proj": ("wq", cfg.dim, cfg.n_heads * cfg.head_dim),
            "self_attn.k_proj": ("wk", cfg.dim, cfg.head_dim),
            "self_attn.v_proj": ("wv", cfg.dim, cfg.head_dim),
            "self_attn.o_proj": ("wo", cfg.n_heads * cfg.head_dim, cfg.dim),
        }
        if target not in dsa_map:
            raise ValueError(f"DSA block {block} does not support {target}")
        leaf, in_dim, out_dim = dsa_map[target]
        return ResolvedTarget(
            block=block,
            target=target,
            sublayer=info.mixer_sublayer,
            sublayer_kind="*",
            weight_prefix=f"{m_prefix}.attention.{leaf}",
            in_dim=in_dim,
            out_dim=out_dim,
        )

    if target.startswith("ffn."):
        if info.ffn_sublayer is None or info.ffn_kind is None or info.ffn_weight_layer is None:
            raise ValueError(f"Mixer-only block {block} has no FFN for {target}")
        f_prefix = f"layers.{info.ffn_weight_layer}"
        if info.ffn_kind == "E":
            moe_map = {
                "ffn.shared_w1": ("shared_experts.w1", cfg.dim, cfg.expert_dim),
                "ffn.shared_w2": ("shared_experts.w2", cfg.expert_dim, cfg.dim),
                "ffn.routed_expert_down_proj": ("routed_expert_down_proj", cfg.dim, cfg.latent_dim),
                "ffn.routed_expert_up_proj": ("routed_expert_up_proj", cfg.latent_dim, cfg.dim),
            }
            if target not in moe_map:
                raise ValueError(f"MoE block {block} does not support {target}")
            leaf, in_dim, out_dim = moe_map[target]
            return ResolvedTarget(
                block=block,
                target=target,
                sublayer=info.ffn_sublayer,
                sublayer_kind="E",
                weight_prefix=f"{f_prefix}.{leaf}",
                in_dim=in_dim,
                out_dim=out_dim,
            )
        dense_map = {
            "ffn.w1": ("ffn.ffn.w1", cfg.dim, cfg.dense_dim),
            "ffn.w2": ("ffn.ffn.w2", cfg.dense_dim, cfg.dim),
        }
        if target not in dense_map:
            raise ValueError(f"Dense FFN block {block} does not support {target}")
        leaf, in_dim, out_dim = dense_map[target]
        return ResolvedTarget(
            block=block,
            target=target,
            sublayer=info.ffn_sublayer,
            sublayer_kind="-",
            weight_prefix=f"{f_prefix}.{leaf}",
            in_dim=in_dim,
            out_dim=out_dim,
        )

    raise ValueError(f"Unsupported NemoChonk LoRA target {target!r}")


@dataclass(frozen=True)
class LoraConfig:
    r: int
    lora_alpha: float
    use_rslora: bool = True
    rank_pattern: dict[str, int] = field(default_factory=dict)
    alpha_pattern: dict[str, float] = field(default_factory=dict)
    runtime_scale: float = 1.0

    def rank_for(self, module_key: str) -> int:
        if module_key in self.rank_pattern:
            rank = self.rank_pattern[module_key]
        else:
            rank = self.r
        if not isinstance(rank, int) or rank < 1 or rank > 256:
            raise ValueError(f"Invalid rank {rank!r} for {module_key}")
        return rank

    def alpha_for(self, module_key: str) -> float:
        alpha = float(self.alpha_pattern.get(module_key, self.lora_alpha))
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError(f"Invalid alpha {alpha!r} for {module_key}")
        return alpha

    def base_multiplier(self, module_key: str) -> float:
        rank = self.rank_for(module_key)
        alpha = self.alpha_for(module_key)
        return alpha / math.sqrt(rank) if self.use_rslora else alpha / float(rank)

    def effective_scale(self, module_key: str) -> float:
        if not math.isfinite(self.runtime_scale) or self.runtime_scale < 0.0:
            raise ValueError(f"Invalid runtime_scale {self.runtime_scale!r}")
        return self.runtime_scale * self.base_multiplier(module_key)


@dataclass(frozen=True)
class LoraModule:
    module_key: str
    resolved: ResolvedTarget
    rank: int
    alpha: float
    base_scale: float
    a: Tensor  # [rank, in_dim]
    b: Tensor  # [out_dim, rank]
    active: bool

    def effective_scale(self, runtime_scale: float) -> float:
        return runtime_scale * self.base_scale


def _check_finite_and_zero(t: Tensor, name: str) -> bool:
    """Reject non-finite elements before checking exact zero."""
    t_f32 = t.float()
    if not bool(torch.isfinite(t_f32).all().item()):
        raise ValueError(f"Non-finite value in {name}")
    return bool((t_f32 == 0).all().item())


def make_lora_module(
    module_key: str,
    cfg: o.TinyConfig,
    lora_cfg: LoraConfig,
    a: Tensor,
    b: Tensor,
) -> LoraModule:
    parts = module_key.split(".", 2)
    if len(parts) != 3 or parts[0] != "layers":
        raise ValueError(f"Expected 'layers.<block>.<target>', got {module_key!r}")
    block_str = parts[1]
    if not block_str.isdigit() or (len(block_str) > 1 and block_str[0] == "0"):
        raise ValueError(f"Invalid canonical block index in {module_key!r}")
    block = int(block_str)
    blocks = build_block_table(cfg.pattern)
    resolved = resolve_target(block, parts[2], blocks, cfg)

    expected_rank = lora_cfg.rank_for(module_key)
    if tuple(a.shape) != (expected_rank, resolved.in_dim):
        raise ValueError(
            f"lora_A shape {tuple(a.shape)} != {(expected_rank, resolved.in_dim)} for {module_key}"
        )
    if tuple(b.shape) != (resolved.out_dim, expected_rank):
        raise ValueError(
            f"lora_B shape {tuple(b.shape)} != {(resolved.out_dim, expected_rank)} for {module_key}"
        )

    # Validate finiteness on BOTH matrices before allowing sparse zero-skip.
    a_zero = _check_finite_and_zero(a, module_key + ".lora_A")
    b_zero = _check_finite_and_zero(b, module_key + ".lora_B")
    return LoraModule(
        module_key=module_key,
        resolved=resolved,
        rank=expected_rank,
        alpha=lora_cfg.alpha_for(module_key),
        base_scale=lora_cfg.base_multiplier(module_key),
        a=a,
        b=b,
        active=not (a_zero or b_zero),
    )


def lora_delta_fp64(x: Tensor, a: Tensor, b: Tensor, scale: float) -> Tensor:
    """Independent FP64 reference for scale * ((x @ A^T) @ B^T)."""
    x64 = x.double()
    a64 = a.double()
    b64 = b.double()
    return float(scale) * ((x64 @ a64.T) @ b64.T)


def lora_delta_fp32(x: Tensor, a: Tensor, b: Tensor, scale: float) -> Tensor:
    """FP32 row-wise reference matching (scale * (x @ A^T)) @ B^T without GEMM/GEMV drift."""
    x32 = x.float()
    a32 = a.float()
    b32 = b.float()
    scale_f32 = float(torch.tensor(scale, dtype=torch.float32).item())
    rows = []
    for row in x32:
        latent = a32.mv(row) * scale_f32
        rows.append(b32.mv(latent))
    return torch.stack(rows)


def write_safetensors(path: Path, tensors: dict[str, Tensor], metadata: dict[str, str] | None = None) -> bytes:
    """Write a minimal valid safetensors file supporting BF16, F16, and F32 tensors."""
    dtype_tags = {
        torch.bfloat16: "BF16",
        torch.float16: "F16",
        torch.float32: "F32",
    }
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        tensor = tensors[name].contiguous().cpu()
        if tensor.dtype not in dtype_tags:
            raise TypeError(f"Unsupported safetensors dtype {tensor.dtype}")
        raw = tensor.view(torch.uint8).numpy().tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_tags[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(blob)
    return blob


def parse_peft_key(full_name: str) -> tuple[str, bool]:
    """Parse a PEFT tensor key into ('layers.<block>.<target>', is_b)."""
    name = full_name
    if name.endswith(".lora_A.default.weight"):
        name = name[: -len(".lora_A.default.weight")]
        is_b = False
    elif name.endswith(".lora_A.weight"):
        name = name[: -len(".lora_A.weight")]
        is_b = False
    elif name.endswith(".lora_B.default.weight"):
        name = name[: -len(".lora_B.default.weight")]
        is_b = True
    elif name.endswith(".lora_B.weight"):
        name = name[: -len(".lora_B.weight")]
        is_b = True
    else:
        raise ValueError(f"Unsupported LoRA tensor key {full_name!r}")

    for prefix in ("base_model.model.", "model.language_model.", "model.", "language_model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    if not name.startswith("layers."):
        raise ValueError(f"Unsupported NemoChonk LoRA module path {full_name!r}")
    return name, is_b


def load_peft_lora_dir(
    directory: Path,
    cfg: o.TinyConfig,
    *,
    runtime_scale: float = 1.0,
) -> tuple[LoraConfig, dict[str, LoraModule], str]:
    """Clean-room PEFT directory loader with fail-closed validation and safetensors SHA-256."""
    cfg_raw = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg_raw.get("peft_type") != "LORA":
        raise ValueError("adapter_config.json must specify peft_type == 'LORA'")
    if cfg_raw.get("bias", "none") not in ("none", None):
        raise ValueError("Only bias='none' is supported")
    if cfg_raw.get("fan_in_fan_out", False):
        raise ValueError("fan_in_fan_out=True is not supported")

    lora_cfg = LoraConfig(
        r=int(cfg_raw["r"]),
        lora_alpha=float(cfg_raw["lora_alpha"]),
        use_rslora=bool(cfg_raw.get("use_rslora", False)),
        rank_pattern={str(k): int(v) for k, v in (cfg_raw.get("rank_pattern") or {}).items()},
        alpha_pattern={str(k): float(v) for k, v in (cfg_raw.get("alpha_pattern") or {}).items()},
        runtime_scale=runtime_scale,
    )

    st_bytes = (directory / "adapter_model.safetensors").read_bytes()
    sha256 = hashlib.sha256(st_bytes).hexdigest()
    if len(st_bytes) < 8:
        raise ValueError("Truncated safetensors header length")
    hlen = struct.unpack("<Q", st_bytes[:8])[0]
    if hlen == 0 or 8 + hlen > len(st_bytes):
        raise ValueError("Invalid safetensors header length")
    header = json.loads(st_bytes[8 : 8 + hlen].decode("utf-8"))
    payload = memoryview(st_bytes)[8 + hlen :]
    payload_len = len(payload)

    dtype_map = {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
    }

    spans: list[tuple[int, int]] = []
    pairs: dict[str, dict[str, Tensor]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        mod_key, is_b = parse_peft_key(name)
        dtype_name = meta.get("dtype")
        if dtype_name not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype_name!r} for {name}")
        dtype, width = dtype_map[dtype_name]
        shape = tuple(int(d) for d in meta["shape"])
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"Expected 2D positive shape for {name}, got {shape}")
        off0, off1 = meta["data_offsets"]
        expected_bytes = shape[0] * shape[1] * width
        if off0 < 0 or off1 < off0 or off1 > payload_len or (off1 - off0) != expected_bytes:
            raise ValueError(f"Invalid data_offsets for {name}")
        spans.append((off0, off1))
        tensor = torch.frombuffer(bytearray(payload[off0:off1]), dtype=dtype).reshape(shape)
        slot = pairs.setdefault(mod_key, {})
        side = "B" if is_b else "A"
        if side in slot:
            raise ValueError(f"Duplicate {side} tensor for {mod_key}")
        slot[side] = tensor

    spans.sort()
    for prev, cur in zip(spans, spans[1:]):
        if cur[0] < prev[1]:
            raise ValueError("Overlapping data_offsets in safetensors")
    if not pairs:
        raise ValueError("No LoRA tensors found")

    modules: dict[str, LoraModule] = {}
    for mod_key, slot in sorted(pairs.items()):
        if "A" not in slot or "B" not in slot:
            raise ValueError(f"Incomplete A/B pair for {mod_key}")
        mod = make_lora_module(mod_key, cfg, lora_cfg, slot["A"], slot["B"])
        modules[mod.resolved.weight_prefix] = mod
    return lora_cfg, modules, sha256


@dataclass(frozen=True)
class BlockAblation:
    block: int
    basis: Tensor     # [rank, dim] orthonormal rows (B^T B = I)
    strength: Tensor  # [rank] non-negative strengths

    def __post_init__(self):
        if self.basis.ndim != 2 or self.strength.ndim != 1:
            raise ValueError("Expected basis [rank, dim] and strength [rank]")
        rank = self.basis.shape[0]
        if not 1 <= rank <= ABLATE_MAX_RANK or self.strength.shape[0] != rank:
            raise ValueError("Invalid ablation rank")
        if (self.strength < 0).any() or (self.strength > 10.0).any():
            raise ValueError("Strength must lie in [0, 10]")
        gram = self.basis.double() @ self.basis.double().T
        if not torch.allclose(gram, torch.eye(rank, dtype=torch.float64), atol=1e-5, rtol=0):
            raise ValueError("Ablation basis rows must be orthonormal")


def make_orthonormal_basis(dim: int, rank: int, seed: int, *, dtype: torch.dtype = torch.float32) -> Tensor:
    """Gram-Schmidt orthonormal [rank, dim] basis."""
    rng = torch.Generator().manual_seed(seed)
    raw = torch.randn(rank, dim, generator=rng, dtype=torch.float64)
    rows: list[Tensor] = []
    for i in range(rank):
        v = raw[i].clone()
        for prev in rows:
            v = v - torch.dot(v, prev) * prev
        v = v / torch.linalg.norm(v)
        rows.append(v)
    return torch.stack(rows).to(dtype)


def ablate_rows_fp64(y: Tensor, basis: Tensor, strength: Tensor) -> Tensor:
    """Mathematical FP64 projection P(y) = y - (y @ B^T * s) @ B."""
    y64 = y.double()
    b64 = basis.double()
    s64 = strength.double()
    coeffs = (y64 @ b64.T) * s64
    return y64 - coeffs @ b64


def ablate_rows_fp32(y: Tensor, basis: Tensor, strength: Tensor) -> Tensor:
    """Sequential rank-R orthonormal projection matching engine/model/nemochonk/ablation.h."""
    out = y.float().clone()
    b32 = basis.float()
    s32 = strength.float()
    for k in range(b32.shape[0]):
        sk = float(s32[k].item())
        if sk == 0.0:
            continue
        bk = b32[k]
        dots = torch.stack([torch.dot(row, bk) for row in out])
        out = out - (sk * dots)[:, None] * bk[None, :]
    return out


class LoRAAblatedTinyModel(o.TinyModel):
    """Extends TinyModel with clean-room PEFT/rsLoRA hooks and per-block runtime ablation."""

    def __init__(
        self,
        config: o.TinyConfig = o.TinyConfig(),
        weights: dict[str, Tensor] | None = None,
        *,
        lora_modules: dict[str, LoraModule] | None = None,
        runtime_scale: float = 1.0,
        ablations: dict[int, BlockAblation] | None = None,
    ):
        super().__init__(config, weights)
        self.lora_modules = dict(lora_modules or {})
        self.runtime_scale = float(runtime_scale)
        self.ablations = dict(ablations or {})

    def _project(self, name: str, x: Tensor, *, fp32: bool = False) -> Tensor:
        outputs = super()._project(name, x, fp32=True)
        mod = self.lora_modules.get(name)
        if mod is not None and mod.active and self.runtime_scale != 0.0:
            scale = mod.effective_scale(self.runtime_scale)
            delta = lora_delta_fp32(o.bf16(x), mod.a, mod.b, scale)
            outputs = outputs + delta
        return outputs if fp32 else o.bf16(outputs)

    def _apply_ablation(self, sublayer_idx: int, update: Tensor) -> Tensor:
        block = block_of_layer(sublayer_idx, self.config.pattern)
        edit = self.ablations.get(block)
        if edit is None:
            return update
        # Matches engine/model/nemochonk/ablation.h: in-place FP32 projection before wide_write.
        return ablate_rows_fp32(update, edit.basis, edit.strength)

    def forward(self, ids: Tensor, cache: o.Cache | None = None) -> tuple[Tensor, Tensor, o.Cache]:
        w = self.weights
        streams = F.embedding(ids, w["tok_embeddings.weight"]).float()[:, None].expand(-1, 3, -1)
        updated: o.Cache = {}
        before = streams
        for i, op in enumerate(self.config.pattern):
            layer = f"layers.{i - 1 if op == 'E' else i}"
            branch = layer + (".attention" if op in "M*" else ".ffn")
            conn = branch + "_connection."
            x = self._read(streams, conn + "reader", branch + "_norm")
            if op in "M*":
                before = streams
                mixer = self.gdp_layer if op == "M" else self.attention_layer
                update, updated[i] = mixer(layer, x, None if cache is None else cache[i])
            elif op == "-":
                update = self._ffn(layer + ".ffn.ffn", x)
            else:
                shortcut = self._read(
                    before,
                    layer + ".shortcut_moe_reader",
                    layer + ".shortcut_moe_pre_norm",
                )
                routed, shared = self.moe(layer, shortcut, x)
                update = routed + shared
            update = self._apply_ablation(i, update)
            streams = o.bf16(
                o.wide_write(
                    streams,
                    update,
                    w[conn + "writer.write_logit"],
                    w[conn + "writer.discount.retention_logit"],
                )
            )
        hidden = self._read(streams, "wide_residual_readout", "norm")
        return hidden, self._project("output", hidden, fp32=True), updated


def make_synthetic_ab(
    in_dim: int,
    out_dim: int,
    rank: int,
    seed: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    scale: float = 0.05,
) -> tuple[Tensor, Tensor]:
    rng = torch.Generator().manual_seed(seed)
    a = (torch.randn(rank, in_dim, generator=rng) * (1.0 / math.sqrt(in_dim))).to(dtype)
    b = (torch.randn(out_dim, rank, generator=rng) * (scale / math.sqrt(rank))).to(dtype)
    return a, b


class BlockMappingTests(unittest.TestCase):
    def test_nano_pattern_counts_and_ablation_invariants(self):
        self.assertEqual(len(NANO_PATTERN), NANO_SUBLAYERS)
        self.assertEqual(NANO_PATTERN.count("M"), 32)
        self.assertEqual(NANO_PATTERN.count("*"), 8)
        self.assertEqual(NANO_PATTERN.count("E"), 28)
        self.assertEqual(NANO_PATTERN.count("-"), 4)
        blocks = build_block_table(NANO_PATTERN)
        self.assertEqual(len(blocks), NANO_BLOCKS)

        # Mirror static_asserts in engine/model/nemochonk/ablation.h.
        self.assertEqual(block_of_layer(0), 0)
        self.assertEqual(block_of_layer(1), 0)
        self.assertEqual(block_of_layer(14), 8)
        self.assertEqual(block_of_layer(63), 35)
        self.assertEqual(block_of_layer(71), 39)

        sublayers_8_35 = [i for i in range(NANO_SUBLAYERS) if 8 <= block_of_layer(i) <= 35]
        self.assertEqual(len(sublayers_8_35), 50)
        writers_8_35 = sum(2 if NANO_PATTERN[i] == "E" else 1 for i in sublayers_8_35)
        self.assertEqual(writers_8_35, 72)

    def test_block_of_layer_bijective_inverse_all_40_blocks(self):
        blocks = build_block_table(NANO_PATTERN)
        covered: list[int] = []
        dsa_blocks: list[int] = []
        dense_blocks: list[int] = []
        mixer_only_blocks: list[int] = []

        for info in blocks:
            self.assertEqual(block_of_layer(info.mixer_sublayer), info.block)
            self.assertEqual(NANO_PATTERN[info.mixer_sublayer], info.mixer_kind)
            self.assertEqual(info.mixer_weight_layer, info.mixer_sublayer)
            covered.append(info.mixer_sublayer)
            if info.mixer_kind == "*":
                dsa_blocks.append(info.block)
            if info.ffn_sublayer is None:
                self.assertIsNone(info.ffn_kind)
                self.assertIsNone(info.ffn_weight_layer)
                mixer_only_blocks.append(info.block)
            else:
                self.assertEqual(info.ffn_sublayer, info.mixer_sublayer + 1)
                self.assertEqual(block_of_layer(info.ffn_sublayer), info.block)
                self.assertEqual(NANO_PATTERN[info.ffn_sublayer], info.ffn_kind)
                if info.ffn_kind == "E":
                    self.assertEqual(info.ffn_weight_layer, info.mixer_sublayer)
                else:
                    self.assertEqual(info.ffn_kind, "-")
                    self.assertEqual(info.ffn_weight_layer, info.ffn_sublayer)
                    dense_blocks.append(info.block)
                covered.append(info.ffn_sublayer)

        self.assertEqual(covered, list(range(NANO_SUBLAYERS)))
        self.assertEqual(len(dsa_blocks), 8)
        self.assertEqual(dense_blocks, [0, 1, 38, 39])
        self.assertEqual(len(mixer_only_blocks), 8)
        self.assertIn(35, mixer_only_blocks)
        for bad in (-1, NANO_SUBLAYERS):
            with self.assertRaises(ValueError):
                block_of_layer(bad)

    def test_late_blocks_32_through_38_and_arch3_inventory(self):
        blocks = build_block_table(NANO_PATTERN)
        expected_tail = {
            32: (57, "*", 58, "E", 57, 57),
            33: (59, "M", 60, "E", 59, 59),
            34: (61, "M", 62, "E", 61, 61),
            35: (63, "M", None, None, 63, None),
            36: (64, "*", 65, "E", 64, 64),
            37: (66, "M", 67, "E", 66, 66),
            38: (68, "M", 69, "-", 68, 69),
            39: (70, "M", 71, "-", 70, 71),
        }
        for blk, spec in expected_tail.items():
            info = blocks[blk]
            self.assertEqual(
                (
                    info.mixer_sublayer,
                    info.mixer_kind,
                    info.ffn_sublayer,
                    info.ffn_kind,
                    info.mixer_weight_layer,
                    info.ffn_weight_layer,
                ),
                spec,
            )

        # Verify all 29 ARCH-3 module specs resolve into the full Nano text layout with exact shapes.
        full_cfg = full_nano_config()
        layout = o.text_layout(full_cfg)
        arch3_specs: list[tuple[int, str, int, float]] = []
        for blk in (32, 33, 34, 36, 37):
            arch3_specs.append((blk, "ffn.shared_w2", 64, 8.0))
            arch3_specs.append((blk, "ffn.shared_w1", 8, 8.0))
            arch3_specs.append((blk, "ffn.routed_expert_down_proj", 8, 8.0))
            arch3_specs.append((blk, "ffn.routed_expert_up_proj", 8, 8.0))
        for blk in (32, 36):
            arch3_specs.append((blk, "self_attn.q_proj", 8, 8.0))
            arch3_specs.append((blk, "self_attn.v_proj", 8, 8.0))
        for blk in (33, 34, 35, 37):
            arch3_specs.append((blk, "self_attn.o_proj", 8, 8.0))
        arch3_specs.append((38, "ffn.w2", 32, 6.0))

        self.assertEqual(len(arch3_specs), 29)
        total_params = 0
        seen_sublayers: set[int] = set()
        for blk, target, rank, _alpha in arch3_specs:
            resolved = resolve_target(blk, target, blocks, full_cfg)
            self.assertTrue(57 <= resolved.sublayer <= 69)
            seen_sublayers.add(resolved.sublayer)
            weight_key = resolved.weight_prefix + ".weight"
            self.assertIn(weight_key, layout)
            shape, dtype = layout[weight_key]
            self.assertEqual(dtype, torch.bfloat16)
            self.assertEqual(shape, (resolved.out_dim, resolved.in_dim))
            total_params += rank * (resolved.in_dim + resolved.out_dim)

        # Sublayers 57..69 except 68 (block 38 GDP mixer is frozen in ARCH-3).
        self.assertEqual(seen_sublayers, set(range(57, 70)) - {68})
        self.assertEqual(total_params, 3_694_592)
        self.assertEqual(total_params * 2, 7_389_184)

    def test_target_resolution_rejects_mismatched_sublayer_kinds(self):
        blocks = build_block_table(NANO_PATTERN)
        cfg = full_nano_config()
        bad_cases = [
            (-1, "self_attn.o_proj"),
            (40, "self_attn.o_proj"),
            (33, "self_attn.q_proj"),   # GDP block has no q_proj LoRA target
            (33, "self_attn.k_proj"),
            (33, "self_attn.v_proj"),
            (35, "ffn.shared_w2"),      # Block 35 is mixer-only (no FFN)
            (35, "ffn.w2"),
            (32, "ffn.w1"),             # Block 32 has MoE ('E'), not dense ('-')
            (32, "ffn.w2"),
            (38, "ffn.shared_w2"),      # Block 38 has dense ('-'), not MoE ('E')
            (38, "ffn.routed_expert_up_proj"),
            (32, "unknown.proj"),
        ]
        for blk, target in bad_cases:
            with self.assertRaises(ValueError, msg=f"Expected rejection for block={blk}, target={target}"):
                resolve_target(blk, target, blocks, cfg)


class PeftRsLoraMathTests(unittest.TestCase):
    def test_rslora_and_standard_scale_with_rank_and_alpha_patterns(self):
        rank_pattern = {
            "layers.32.self_attn.q_proj": 8,
            "layers.38.ffn.w2": 32,
        }
        alpha_pattern = {
            "layers.38.ffn.w2": 6.0,
        }
        rs_10 = LoraConfig(
            r=64,
            lora_alpha=8.0,
            use_rslora=True,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            runtime_scale=1.0,
        )
        rs_85 = LoraConfig(
            r=64,
            lora_alpha=8.0,
            use_rslora=True,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            runtime_scale=0.85,
        )
        std_10 = LoraConfig(
            r=64,
            lora_alpha=8.0,
            use_rslora=False,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            runtime_scale=1.0,
        )

        self.assertAlmostEqual(rs_10.effective_scale("layers.32.ffn.shared_w2"), 1.0, places=15)
        self.assertAlmostEqual(rs_10.effective_scale("layers.32.self_attn.q_proj"), 2.0 * math.sqrt(2.0), places=15)
        self.assertAlmostEqual(rs_10.effective_scale("layers.38.ffn.w2"), 6.0 / math.sqrt(32.0), places=15)

        self.assertAlmostEqual(rs_85.effective_scale("layers.32.ffn.shared_w2"), 0.85, places=15)
        self.assertAlmostEqual(rs_85.effective_scale("layers.32.self_attn.q_proj"), 0.85 * 2.0 * math.sqrt(2.0), places=15)
        self.assertAlmostEqual(rs_85.effective_scale("layers.38.ffn.w2"), 0.85 * 6.0 / math.sqrt(32.0), places=15)

        self.assertAlmostEqual(std_10.effective_scale("layers.32.ffn.shared_w2"), 8.0 / 64.0, places=15)
        self.assertAlmostEqual(std_10.effective_scale("layers.32.self_attn.q_proj"), 8.0 / 8.0, places=15)
        self.assertAlmostEqual(std_10.effective_scale("layers.38.ffn.w2"), 6.0 / 32.0, places=15)

    def test_fp64_fp32_merged_weight_equivalence_and_scale_linearity(self):
        rng = torch.Generator().manual_seed(2026)
        in_dim, out_dim, rank = 96, 64, 8
        x = torch.randn(5, in_dim, generator=rng).bfloat16().float()
        w = torch.randn(out_dim, in_dim, generator=rng).bfloat16().float()
        a, b = make_synthetic_ab(in_dim, out_dim, rank, seed=71, dtype=torch.bfloat16)

        for use_rslora in (True, False):
            base_scale = 8.0 / math.sqrt(rank) if use_rslora else 8.0 / rank
            delta_10 = lora_delta_fp64(x, a, b, 1.0 * base_scale)
            delta_85 = lora_delta_fp64(x, a, b, 0.85 * base_scale)
            torch.testing.assert_close(delta_85, 0.85 * delta_10, atol=1e-13, rtol=1e-13)

            for runtime_scale in (0.85, 1.0):
                eff = runtime_scale * base_scale
                w_merged_64 = w.double() + eff * (b.double() @ a.double())
                y_merged_64 = x.double() @ w_merged_64.T
                y_split_64 = (x.double() @ w.double().T) + lora_delta_fp64(x, a, b, eff)
                torch.testing.assert_close(y_split_64, y_merged_64, atol=1e-12, rtol=1e-12)

                y_split_32 = (x @ w.T) + lora_delta_fp32(x, a, b, eff)
                torch.testing.assert_close(y_split_32, y_merged_64.float(), atol=1e-5, rtol=1e-5)

    def test_synthetic_peft_safetensors_loader_and_fail_closed(self):
        cfg = o.TinyConfig()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_sh2, b_sh2 = make_synthetic_ab(cfg.expert_dim, cfg.dim, 16, seed=11, dtype=torch.bfloat16)
            a_q, b_q = make_synthetic_ab(cfg.dim, cfg.n_heads * cfg.head_dim, 4, seed=12, dtype=torch.float16)
            a_w2, b_w2 = make_synthetic_ab(cfg.dense_dim, cfg.dim, 8, seed=13, dtype=torch.float32)
            a_zero, b_zero = make_synthetic_ab(cfg.gdp_heads * cfg.value_dim, cfg.dim, 4, seed=14, dtype=torch.bfloat16)
            b_zero = torch.zeros_like(b_zero)

            adapter_cfg = {
                "peft_type": "LORA",
                "r": 16,
                "lora_alpha": 8.0,
                "use_rslora": True,
                "bias": "none",
                "fan_in_fan_out": False,
                "target_modules": ["ffn.shared_w2", "self_attn.q_proj", "ffn.w2", "self_attn.o_proj"],
                "rank_pattern": {
                    "layers.2.self_attn.q_proj": 4,
                    "layers.0.ffn.w2": 8,
                    "layers.1.self_attn.o_proj": 4,
                },
                "alpha_pattern": {
                    "layers.0.ffn.w2": 6.0,
                },
            }
            (root / "adapter_config.json").write_text(json.dumps(adapter_cfg), encoding="utf-8")
            blob = write_safetensors(
                root / "adapter_model.safetensors",
                {
                    "base_model.model.layers.2.ffn.shared_w2.lora_A.weight": a_sh2,
                    "base_model.model.layers.2.ffn.shared_w2.lora_B.weight": b_sh2,
                    "base_model.model.layers.2.self_attn.q_proj.lora_A.default.weight": a_q,
                    "base_model.model.layers.2.self_attn.q_proj.lora_B.default.weight": b_q,
                    "base_model.model.layers.0.ffn.w2.lora_A.weight": a_w2,
                    "base_model.model.layers.0.ffn.w2.lora_B.weight": b_w2,
                    "base_model.model.layers.1.self_attn.o_proj.lora_A.weight": a_zero,
                    "base_model.model.layers.1.self_attn.o_proj.lora_B.weight": b_zero,
                },
                metadata={"format": "pt"},
            )
            loaded_cfg, modules, sha256 = load_peft_lora_dir(root, cfg, runtime_scale=0.85)
            self.assertEqual(sha256, hashlib.sha256(blob).hexdigest())
            self.assertEqual(len(modules), 4)
            self.assertEqual(sum(1 for m in modules.values() if m.active), 3)
            self.assertFalse(modules["layers.2.attention.wo"].active)
            self.assertAlmostEqual(
                modules["layers.1.ffn.ffn.w2"].effective_scale(loaded_cfg.runtime_scale),
                0.85 * 6.0 / math.sqrt(8.0),
                places=12,
            )
            # FP64 Frobenius norm matches the stored BF16 tensor exactly.
            frob_expected = float(torch.linalg.norm(b_sh2.double()).item())
            frob_loaded = float(torch.linalg.norm(modules["layers.3.shared_experts.w2"].b.double()).item())
            self.assertEqual(frob_loaded, frob_expected)

            # Non-finite A must still be rejected even when B is all zeros (no bypass via zero-skip).
            a_nan = a_zero.clone()
            a_nan[0, 0] = float("nan")
            write_safetensors(
                root / "adapter_model.safetensors",
                {
                    "base_model.model.layers.1.self_attn.o_proj.lora_A.weight": a_nan,
                    "base_model.model.layers.1.self_attn.o_proj.lora_B.weight": b_zero,
                },
            )
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                load_peft_lora_dir(root, cfg)

            # Missing B partner must fail closed.
            write_safetensors(
                root / "adapter_model.safetensors",
                {"base_model.model.layers.2.ffn.shared_w2.lora_A.weight": a_sh2},
            )
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load_peft_lora_dir(root, cfg)

            # Rank mismatch vs rank_pattern must fail closed.
            bad_a, bad_b = make_synthetic_ab(cfg.expert_dim, cfg.dim, 8, seed=99)
            write_safetensors(
                root / "adapter_model.safetensors",
                {
                    "base_model.model.layers.2.ffn.shared_w2.lora_A.weight": bad_a,
                    "base_model.model.layers.2.ffn.shared_w2.lora_B.weight": bad_b,
                },
            )
            with self.assertRaisesRegex(ValueError, "shape"):
                load_peft_lora_dir(root, cfg)


class TinyModelLoraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = o.TinyConfig()  # pattern="M-M*EME": blocks 0(M,-), 1(M), 2(*,E), 3(M,E)
        cls.weights = o.tiny_weights(cls.cfg, seed=915)
        cls.stock = o.TinyModel(cls.cfg, cls.weights)
        cls.tokens = torch.tensor([2, 13, 5, 11, 29, 7])
        # Covers all 11 LoRA targets across all 4 NemoChonk sublayer kinds (M, *, E, -).
        cls.all_targets = [
            ("layers.0.self_attn.o_proj", 4, 8.0),             # M (GDP)
            ("layers.1.self_attn.o_proj", 4, 8.0),             # M (mixer-only GDP)
            ("layers.0.ffn.w1", 6, 8.0),                       # - (Dense FFN)
            ("layers.0.ffn.w2", 8, 6.0),                       # - (Dense FFN with alpha_pattern)
            ("layers.2.self_attn.q_proj", 4, 8.0),             # * (DSA)
            ("layers.2.self_attn.k_proj", 4, 8.0),             # * (DSA)
            ("layers.2.self_attn.v_proj", 4, 8.0),             # * (DSA)
            ("layers.2.self_attn.o_proj", 4, 8.0),             # * (DSA)
            ("layers.2.ffn.shared_w1", 4, 8.0),                # E (MoE)
            ("layers.2.ffn.shared_w2", 16, 8.0),               # E (MoE default rank)
            ("layers.2.ffn.routed_expert_down_proj", 4, 8.0),  # E (MoE)
            ("layers.2.ffn.routed_expert_up_proj", 4, 8.0),    # E (MoE)
            ("layers.3.self_attn.o_proj", 4, 8.0),             # M (GDP)
            ("layers.3.ffn.shared_w2", 16, 8.0),               # E (MoE)
        ]

    def _build_adapter(
        self,
        specs: list[tuple[str, int, float]],
        *,
        use_rslora: bool = True,
        runtime_scale: float = 1.0,
        zero_a: bool = False,
        zero_b: bool = False,
        scale: float = 0.05,
    ) -> tuple[LoraConfig, dict[str, LoraModule]]:
        rank_pattern = {k: r for k, r, _ in specs if r != 16}
        alpha_pattern = {k: a for k, _, a in specs if a != 8.0}
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=8.0,
            use_rslora=use_rslora,
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
            runtime_scale=runtime_scale,
        )
        blocks = build_block_table(self.cfg.pattern)
        modules: dict[str, LoraModule] = {}
        for idx, (mod_key, rank, _alpha) in enumerate(specs):
            parts = mod_key.split(".", 2)
            resolved = resolve_target(int(parts[1]), parts[2], blocks, self.cfg)
            a, b = make_synthetic_ab(resolved.in_dim, resolved.out_dim, rank, seed=500 + idx, scale=scale)
            if zero_a:
                a = torch.zeros_like(a)
            if zero_b:
                b = torch.zeros_like(b)
            mod = make_lora_module(mod_key, self.cfg, lora_cfg, a, b)
            modules[mod.resolved.weight_prefix] = mod
        return lora_cfg, modules

    def test_zero_b_zero_a_and_zero_scale_bit_exact_identity_all_four_kinds(self):
        stock_h, stock_logits, stock_cache = self.stock.forward(self.tokens)
        cases = [
            ("zero_b", {"zero_b": True, "runtime_scale": 1.0}),
            ("zero_a", {"zero_a": True, "runtime_scale": 1.0}),
            ("zero_scale", {"runtime_scale": 0.0}),
        ]
        for label, kwargs in cases:
            with self.subTest(case=label):
                _, modules = self._build_adapter(self.all_targets, **kwargs)
                model = LoRAAblatedTinyModel(
                    self.cfg,
                    self.weights,
                    lora_modules=modules,
                    runtime_scale=kwargs["runtime_scale"],
                )
                h, logits, cache = model.forward(self.tokens)
                exact(h, stock_h)
                exact(logits, stock_logits)
                exact(cache, stock_cache)

    def test_each_sublayer_kind_target_matches_fp64_reference_and_runtime_scales(self):
        _, stock_logits, _ = self.stock.forward(self.tokens)
        rng = torch.Generator().manual_seed(303)
        for mod_key, rank, alpha in self.all_targets:
            for use_rslora in (True, False):
                with self.subTest(target=mod_key, use_rslora=use_rslora):
                    _, modules = self._build_adapter([(mod_key, rank, alpha)], use_rslora=use_rslora, scale=0.12)
                    mod = next(iter(modules.values()))
                    x = o.bf16(torch.randn(4, mod.resolved.in_dim, generator=rng) * 0.5)

                    # Compare _project against stock _project + FP64 LoRA delta at scale=0.85 and scale=1.0.
                    base_fp32 = self.stock._project(mod.resolved.weight_prefix, x, fp32=True)
                    deltas = {}
                    for rscale in (0.85, 1.0):
                        model = LoRAAblatedTinyModel(
                            self.cfg,
                            self.weights,
                            lora_modules=modules,
                            runtime_scale=rscale,
                        )
                        actual_fp32 = model._project(mod.resolved.weight_prefix, x, fp32=True)
                        ref_delta_64 = lora_delta_fp64(x, mod.a, mod.b, mod.effective_scale(rscale))
                        expected_fp32 = base_fp32.double() + ref_delta_64
                        torch.testing.assert_close(actual_fp32, expected_fp32.float(), atol=1e-5, rtol=1e-5)
                        deltas[rscale] = actual_fp32 - base_fp32
                        self.assertGreater(float(deltas[rscale].abs().max().item()), 1e-4)

                    torch.testing.assert_close(deltas[0.85], 0.85 * deltas[1.0], atol=1e-5, rtol=1e-5)

                    # Full TinyModel forward pass must reflect the active hook on every target kind.
                    m85 = LoRAAblatedTinyModel(self.cfg, self.weights, lora_modules=modules, runtime_scale=0.85)
                    m10 = LoRAAblatedTinyModel(self.cfg, self.weights, lora_modules=modules, runtime_scale=1.0)
                    _, logits_85, _ = m85.forward(self.tokens)
                    _, logits_10, _ = m10.forward(self.tokens)
                    self.assertFalse(torch.equal(logits_85, stock_logits))
                    self.assertFalse(torch.equal(logits_10, logits_85))

                    # Scaling runtime_scale=0.85 must match baking 0.85 into FP32 B with runtime_scale=1.0.
                    scaled_mod = LoraModule(
                        module_key=mod.module_key,
                        resolved=mod.resolved,
                        rank=mod.rank,
                        alpha=mod.alpha,
                        base_scale=mod.base_scale,
                        a=mod.a.float(),
                        b=mod.b.float() * 0.85,
                        active=True,
                    )
                    m_baked = LoRAAblatedTinyModel(
                        self.cfg,
                        self.weights,
                        lora_modules={mod.resolved.weight_prefix: scaled_mod},
                        runtime_scale=1.0,
                    )
                    torch.testing.assert_close(
                        m_baked._project(mod.resolved.weight_prefix, x, fp32=True),
                        m85._project(mod.resolved.weight_prefix, x, fp32=True),
                        atol=1e-5,
                        rtol=1e-5,
                    )

    def test_all_targets_active_prefill_decode_rollback_and_frozen_mtp(self):
        _, modules = self._build_adapter(self.all_targets, use_rslora=True, scale=0.04)
        for rscale in (0.85, 1.0):
            with self.subTest(runtime_scale=rscale):
                model = LoRAAblatedTinyModel(self.cfg, self.weights, lora_modules=modules, runtime_scale=rscale)
                h_full, logits_full, cache_full = model.forward(self.tokens)
                self.assertTrue(logits_full.isfinite().all())

                # Token-by-token decode must match prefill bit-for-bit across GDP and DSA caches.
                cache = None
                for t, token in enumerate(self.tokens):
                    h_step, logits_step, cache = model.forward(token[None], cache)
                    exact(h_step[0], h_full[t])
                    exact(logits_step[0], logits_full[t])
                exact(cache, cache_full)

                # Branch rollback must remain exact under active LoRA.
                _, _, prefix_cache = model.forward(self.tokens[:3])
                model.forward(torch.tensor([19, 4, 22]), prefix_cache)
                h_resumed, logits_resumed, cache_resumed = model.forward(self.tokens[3:], prefix_cache)
                exact(h_resumed, h_full[3:])
                exact(logits_resumed, logits_full[3:])
                exact(cache_resumed, cache_full)

                # MTP layer weights are frozen (untouched by trunk LoRA), while draft3 consumes adapted hidden state.
                next_id = int(logits_full[-1].argmax().item())
                d_ids, d_logits = model.draft3(self.tokens, h_full, next_id)
                ref_ids, ref_logits = self.stock.draft3(self.tokens, h_full, next_id)
                exact(d_ids, ref_ids)
                exact(d_logits, ref_logits)


class AblateLoraCompositionTests(unittest.TestCase):
    def test_linear_ablation_of_lora_sum_equals_ablated_merged_weights_fp64(self):
        """Verify P(y_base + delta_lora) == (P(W + scale * B @ A)) @ x for single and dual-writer MoE."""
        rng = torch.Generator().manual_seed(4242)
        dim = 128
        rank_abl = 3
        basis = make_orthonormal_basis(dim, rank_abl, seed=77)
        strength = torch.tensor([1.15, 0.90, 1.25], dtype=torch.float32)

        # Projection operator P = I - B^T diag(s) B (basis rows are orthonormal vectors b_k).
        b64 = basis.double()
        p64 = torch.eye(dim, dtype=torch.float64) - b64.T @ torch.diag(strength.double()) @ b64

        # 1. Single residual writers (GDP o_proj, DSA o_proj, Dense ffn.w2).
        for label, in_dim, lora_r, alpha in (
            ("gdp_o_proj", 64, 8, 8.0),
            ("dsa_o_proj", 256, 8, 8.0),
            ("dense_w2", 192, 32, 6.0),
        ):
            w = torch.randn(dim, in_dim, generator=rng).bfloat16().float()
            x = torch.randn(4, in_dim, generator=rng).bfloat16().float()
            a, b = make_synthetic_ab(in_dim, dim, lora_r, seed=100 + in_dim, scale=0.08)
            for rscale in (0.85, 1.0):
                with self.subTest(writer=label, runtime_scale=rscale):
                    eff = rscale * (alpha / math.sqrt(lora_r))
                    w_merged = w.double() + eff * (b.double() @ a.double())
                    w_merged_abl = p64 @ w_merged
                    y_baked = x.double() @ w_merged_abl.T

                    y_sum_64 = (x.double() @ w.double().T) + lora_delta_fp64(x, a, b, eff)
                    y_runtime_64 = ablate_rows_fp64(y_sum_64, basis, strength)
                    torch.testing.assert_close(y_runtime_64, y_baked, atol=1e-12, rtol=1e-12)

                    y_sum_32 = (x @ w.T) + lora_delta_fp32(x, a, b, eff)
                    y_runtime_32 = ablate_rows_fp32(y_sum_32, basis, strength)
                    torch.testing.assert_close(y_runtime_32, y_baked.float(), atol=1e-4, rtol=1e-4)

        # 2. Combined MoE residual update: shared_w2 + routed_expert_up_proj both LoRA-adapted.
        in_shared, in_routed = 128, 48
        w_sh = torch.randn(dim, in_shared, generator=rng).bfloat16().float()
        w_rt = torch.randn(dim, in_routed, generator=rng).bfloat16().float()
        x_sh = torch.randn(4, in_shared, generator=rng).bfloat16().float()
        x_rt = torch.randn(4, in_routed, generator=rng).bfloat16().float()
        a_sh, b_sh = make_synthetic_ab(in_shared, dim, 16, seed=301, scale=0.08)
        a_rt, b_rt = make_synthetic_ab(in_routed, dim, 8, seed=302, scale=0.08)
        for rscale in (0.85, 1.0):
            with self.subTest(writer="moe_combined", runtime_scale=rscale):
                s_sh = rscale * (8.0 / math.sqrt(16))
                s_rt = rscale * (8.0 / math.sqrt(8))
                w_sh_baked = p64 @ (w_sh.double() + s_sh * (b_sh.double() @ a_sh.double()))
                w_rt_baked = p64 @ (w_rt.double() + s_rt * (b_rt.double() @ a_rt.double()))
                y_baked = x_sh.double() @ w_sh_baked.T + x_rt.double() @ w_rt_baked.T

                y_combined_64 = (
                    (x_sh.double() @ w_sh.double().T)
                    + lora_delta_fp64(x_sh, a_sh, b_sh, s_sh)
                    + (x_rt.double() @ w_rt.double().T)
                    + lora_delta_fp64(x_rt, a_rt, b_rt, s_rt)
                )
                y_runtime_64 = ablate_rows_fp64(y_combined_64, basis, strength)
                torch.testing.assert_close(y_runtime_64, y_baked, atol=1e-12, rtol=1e-12)

                y_combined_32 = (
                    (x_sh @ w_sh.T)
                    + lora_delta_fp32(x_sh, a_sh, b_sh, s_sh)
                    + (x_rt @ w_rt.T)
                    + lora_delta_fp32(x_rt, a_rt, b_rt, s_rt)
                )
                y_runtime_32 = ablate_rows_fp32(y_combined_32, basis, strength)
                torch.testing.assert_close(y_runtime_32, y_baked.float(), atol=1e-4, rtol=1e-4)

    def test_wrong_order_ablate_before_lora_leaks_ablated_subspace(self):
        """Applying ablation before LoRA leaks B_abl^T delta_lora back into the ablated subspace."""
        rng = torch.Generator().manual_seed(909)
        dim, in_dim, lora_r = 64, 64, 8
        unit_strength = torch.ones(3, dtype=torch.float32)

        w = torch.randn(dim, in_dim, generator=rng)
        x = torch.randn(3, in_dim, generator=rng)
        a, b = make_synthetic_ab(in_dim, dim, lora_r, seed=56, dtype=torch.float32, scale=0.2)
        eff = 0.85 * (8.0 / math.sqrt(lora_r))

        y_base = x.double() @ w.double().T
        delta = lora_delta_fp64(x, a, b, eff)

        for dtype, tol in ((torch.float64, 1e-12), (torch.float32, 1e-6)):
            with self.subTest(basis_dtype=str(dtype)):
                basis = make_orthonormal_basis(dim, 3, seed=55, dtype=dtype)
                # Correct order: P(y_base + delta_lora) completely removes the ablated subspace at s=1.
                y_correct = ablate_rows_fp64(y_base + delta, basis, unit_strength)
                leak_correct = float((y_correct @ basis.double().T).abs().max().item())
                self.assertLess(leak_correct, tol)

                # Wrong order: P(y_base) + delta_lora leaves B_abl^T delta_lora unprojected.
                y_wrong = ablate_rows_fp64(y_base, basis, unit_strength) + delta
                leak_wrong = float((y_wrong @ basis.double().T).abs().max().item())
                self.assertGreater(leak_wrong, 1e-2)
                self.assertFalse(torch.allclose(y_correct, y_wrong, atol=1e-3))

    def test_tiny_model_ablate_plus_lora_composition_and_identities(self):
        cfg = o.TinyConfig()
        weights = o.tiny_weights(cfg, seed=915)
        tokens = torch.tensor([2, 13, 5, 11, 29, 7])
        blocks = build_block_table(cfg.pattern)

        # Build rank-3 ablations for blocks 0 (M,-), 2 (*,E), and 3 (M,E).
        ablations_live = {
            blk: BlockAblation(
                block=blk,
                basis=make_orthonormal_basis(cfg.dim, 3, seed=800 + blk),
                strength=torch.tensor([1.15, 0.90, 1.25], dtype=torch.float32),
            )
            for blk in (0, 2, 3)
        }
        ablations_zero = {
            blk: BlockAblation(
                block=blk,
                basis=ablations_live[blk].basis,
                strength=torch.zeros(3, dtype=torch.float32),
            )
            for blk in (0, 2, 3)
        }

        # Verify zero-strength ablation preserves -0.0 bit-identically.
        probe = torch.tensor([[-0.0] + [1.25] * (cfg.dim - 1)], dtype=torch.float32)
        out_zero = ablate_rows_fp32(probe, ablations_zero[0].basis, ablations_zero[0].strength)
        exact(out_zero, probe)
        exact(out_zero.signbit(), probe.signbit())

        # Build active LoRA covering all 4 sublayer kinds on blocks 0, 2, 3.
        specs = [
            ("layers.0.self_attn.o_proj", 4, 8.0),
            ("layers.0.ffn.w2", 8, 6.0),
            ("layers.2.self_attn.q_proj", 4, 8.0),
            ("layers.2.self_attn.o_proj", 4, 8.0),
            ("layers.2.ffn.shared_w2", 16, 8.0),
            ("layers.2.ffn.routed_expert_up_proj", 4, 8.0),
            ("layers.3.self_attn.o_proj", 4, 8.0),
            ("layers.3.ffn.shared_w2", 16, 8.0),
        ]
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=8.0,
            use_rslora=True,
            rank_pattern={k: r for k, r, _ in specs if r != 16},
            alpha_pattern={k: a for k, _, a in specs if a != 8.0},
            runtime_scale=0.85,
        )
        live_modules: dict[str, LoraModule] = {}
        zero_b_modules: dict[str, LoraModule] = {}
        for idx, (mod_key, rank, _alpha) in enumerate(specs):
            parts = mod_key.split(".", 2)
            resolved = resolve_target(int(parts[1]), parts[2], blocks, cfg)
            a, b = make_synthetic_ab(resolved.in_dim, resolved.out_dim, rank, seed=900 + idx, scale=0.05)
            live_modules[resolved.weight_prefix] = make_lora_module(mod_key, cfg, lora_cfg, a, b)
            zero_b_modules[resolved.weight_prefix] = make_lora_module(
                mod_key, cfg, lora_cfg, a, torch.zeros_like(b)
            )

        # 1. Zero-strength ablation + live LoRA == live LoRA only (bit-exact).
        lora_only = LoRAAblatedTinyModel(cfg, weights, lora_modules=live_modules, runtime_scale=0.85)
        lora_zero_abl = LoRAAblatedTinyModel(
            cfg, weights, lora_modules=live_modules, runtime_scale=0.85, ablations=ablations_zero
        )
        h_lo, logits_lo, cache_lo = lora_only.forward(tokens)
        h_lza, logits_lza, cache_lza = lora_zero_abl.forward(tokens)
        exact(h_lza, h_lo)
        exact(logits_lza, logits_lo)
        exact(cache_lza, cache_lo)

        # 2. Live ablation + zero-B LoRA == live ablation only (bit-exact).
        abl_only = LoRAAblatedTinyModel(cfg, weights, ablations=ablations_live)
        abl_zero_lora = LoRAAblatedTinyModel(
            cfg, weights, lora_modules=zero_b_modules, runtime_scale=0.85, ablations=ablations_live
        )
        h_ao, logits_ao, cache_ao = abl_only.forward(tokens)
        h_azl, logits_azl, cache_azl = abl_zero_lora.forward(tokens)
        exact(h_azl, h_ao)
        exact(logits_azl, logits_ao)
        exact(cache_azl, cache_ao)

        # 3. Live ablation + live LoRA differs from both standalone modes and keeps prefill==decode exact.
        for rscale in (0.85, 1.0):
            with self.subTest(runtime_scale=rscale):
                combined = LoRAAblatedTinyModel(
                    cfg,
                    weights,
                    lora_modules=live_modules,
                    runtime_scale=rscale,
                    ablations=ablations_live,
                )
                h_c, logits_c, cache_c = combined.forward(tokens)
                self.assertTrue(logits_c.isfinite().all())
                self.assertFalse(torch.equal(logits_c, logits_lo))
                self.assertFalse(torch.equal(logits_c, logits_ao))

                cache = None
                for t, token in enumerate(tokens):
                    h_step, logits_step, cache = combined.forward(token[None], cache)
                    exact(h_step[0], h_c[t])
                    exact(logits_step[0], logits_c[t])
                exact(cache, cache_c)

        # 4. Direct end-to-end equivalence on TinyModel unscaled GDP layer 0:
        #    runtime P(wo(x) + lora(x)) matches a standalone TinyModel whose wo weight
        #    was algebraically merged (W + scale * B @ A) and then pre-projected by P.
        gdp_mod = live_modules["layers.0.attention.wo"]
        edit0 = ablations_live[0]
        eff0 = gdp_mod.effective_scale(0.85)
        b64 = edit0.basis.double()
        p64 = torch.eye(cfg.dim, dtype=torch.float64) - b64.T @ torch.diag(edit0.strength.double()) @ b64
        w0 = weights["layers.0.attention.wo.weight"].double()
        w0_merged_abl = p64 @ (w0 + eff0 * (gdp_mod.b.double() @ gdp_mod.a.double()))

        x_gdp = weights["tok_embeddings.weight"][tokens].float()
        gdp_runtime_model = LoRAAblatedTinyModel(
            cfg,
            weights,
            lora_modules={"layers.0.attention.wo": gdp_mod},
            runtime_scale=0.85,
            ablations={0: edit0},
        )
        upd_runtime, _ = gdp_runtime_model.gdp_layer("layers.0", x_gdp)
        upd_runtime_abl = ablate_rows_fp64(upd_runtime, edit0.basis, edit0.strength)

        baked_weights = dict(weights)
        baked_weights["layers.0.attention.wo.weight"] = w0_merged_abl.float()
        gdp_baked_model = o.TinyModel(cfg, baked_weights)
        upd_baked, _ = gdp_baked_model.gdp_layer("layers.0", x_gdp)

        # Both pass through the exact same pre-wo GDP activations; differences are BF16 rounding only.
        torch.testing.assert_close(upd_runtime_abl.float(), upd_baked, atol=2e-2, rtol=2e-2)
        # And directly at the linear output (without BF16 intermediate cast), agreement is machine-tight.
        z_in = o.bf16(torch.randn(len(tokens), gdp_mod.resolved.in_dim, generator=torch.Generator().manual_seed(17)))
        y_rt_exact = ablate_rows_fp64(
            z_in.double() @ w0.T + lora_delta_fp64(z_in, gdp_mod.a, gdp_mod.b, eff0),
            edit0.basis,
            edit0.strength,
        )
        y_bk_exact = z_in.double() @ w0_merged_abl.T
        torch.testing.assert_close(y_rt_exact, y_bk_exact, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
