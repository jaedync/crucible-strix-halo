# SPDX-License-Identifier: Apache-2.0
"""Configuration, tensor schema, and bounded safetensors reader for NemoChonk snapshots."""

from __future__ import annotations

from dataclasses import dataclass
import errno
import json
import math
import os
from pathlib import Path
import stat
from typing import Any

from . import schema

_JSON_LIMIT = 16 * 1024**2
_OPEN_RO_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | getattr(os, "O_NONBLOCK", 0)
_INDEX_FILES = ("consolidated.safetensors.index.json", "model.safetensors.index.json")
_CONFIG_FILES = ("params.json", "config.json")
_DEFAULT_INT_MAX = 16_777_216
_MAX_LAYERS = 512
_MAX_VISION_LAYERS = 256
_MAX_DIM = 131_072
_MAX_FFN_DIM = 1_048_576
_MAX_HEADS = 4096
_MAX_HEAD_DIM = 16_384
_MAX_EXPERTS = 4096
_MAX_MOE_EXPERT_SLOTS = 262_144
_MAX_SHARED_EXPERTS = 256
_MAX_RESIDUALS = 256
_MAX_CONV_KERNEL = 1024
_MAX_HOUSEHOLDER = 256
_MAX_PATCH_SIZE = 1024
_MAX_MERGE_SIZE = 64
_MAX_IMAGE_SIZE = 65_536
_MAX_VOCAB_SIZE = 16_777_216


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {token}")


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate snapshot metadata key")
    return result


def _dict_field(parent: dict[str, Any], key: str, *, allow_none: bool = True) -> dict[str, Any]:
    value = parent.get(key)
    if value is None:
        if allow_none:
            return {}
        raise ValueError(f"missing object field: {key}")
    if type(value) is not dict:
        raise ValueError(f"invalid object field: {key}")
    return value


def _local(root: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("invalid snapshot file name")
    base = Path(root).resolve(strict=True)
    candidate = base / name
    if candidate.is_symlink():
        raise ValueError("snapshot file must not be a symlink")
    path = candidate.resolve(strict=True)
    if not path.is_relative_to(base) or not path.is_file():
        raise ValueError("snapshot file outside local root")
    return path


def read_snapshot_metadata(root: Path, name: str) -> dict[str, Any]:
    """Read a bounded JSON metadata file from the verified local snapshot root."""
    path = _local(root, name)
    try:
        fd = os.open(path, _OPEN_RO_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError("snapshot metadata must not be a symlink") from exc
        raise ValueError("unreadable snapshot metadata") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _JSON_LIMIT:
            raise ValueError("oversized or non-regular snapshot metadata")
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read(_JSON_LIMIT + 1)
    finally:
        os.close(fd)
    if len(data) > _JSON_LIMIT:
        raise ValueError("oversized snapshot metadata")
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


def int_field(value: Any, name: str, minimum: int = 1, maximum: int = _DEFAULT_INT_MAX) -> int:
    if type(value) is not int or value < minimum or value > maximum:
        raise ValueError(f"invalid integer field: {name}")
    return value


def float_field(value: Any, name: str, minimum: float | None = None, *, strict_positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"invalid float field: {name}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"float field out of range: {name}") from exc
    if not math.isfinite(out):
        raise ValueError(f"invalid float field: {name}")
    if strict_positive and out <= 0.0:
        raise ValueError(f"float field must be positive: {name}")
    if minimum is not None and out < minimum:
        raise ValueError(f"float field out of range: {name}")
    return out


@dataclass(frozen=True)
class VisionConfig:
    """Mistral 5 Nano Pixtral vision tower and patch-merger geometry."""

    image_token_id: int = 10
    image_break_token_id: int = 12
    image_end_token_id: int = 13
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    patch_size: int = 14
    spatial_merge_size: int = 2
    max_image_size: int = 1540
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        for field, upper in (
            ("hidden_size", _MAX_DIM),
            ("intermediate_size", _MAX_FFN_DIM),
            ("num_hidden_layers", _MAX_VISION_LAYERS),
            ("num_attention_heads", _MAX_HEADS),
            ("patch_size", _MAX_PATCH_SIZE),
            ("spatial_merge_size", _MAX_MERGE_SIZE),
            ("max_image_size", _MAX_IMAGE_SIZE),
        ):
            int_field(getattr(self, field), field, 1, upper)
        for field in ("image_token_id", "image_break_token_id", "image_end_token_id"):
            int_field(getattr(self, field), field, 0, _MAX_VOCAB_SIZE)
        float_field(self.rope_theta, "vision.rope_theta", strict_positive=True)
        float_field(self.norm_eps, "vision.norm_eps", strict_positive=True)
        if type(self.num_channels) is not int or self.num_channels != 3:
            raise ValueError("NemoChonk vision requires 3 RGB channels")
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("vision hidden_size must divide num_attention_heads")
        if (self.hidden_size // self.num_attention_heads) % 4 != 0:
            raise ValueError("vision head_dim must be a multiple of 4 for 2D RoPE")
        if self.max_image_size % self.unit != 0:
            raise ValueError("max_image_size must be a multiple of patch_size * spatial_merge_size")
        if len({self.image_token_id, self.image_break_token_id, self.image_end_token_id}) != 3:
            raise ValueError("vision special token IDs must be distinct")

    @property
    def unit(self) -> int:
        return self.patch_size * self.spatial_merge_size

    @classmethod
    def from_params(cls, raw: dict[str, Any]) -> VisionConfig:
        if type(raw) is not dict:
            raise ValueError("vision_encoder must be a JSON object")
        if raw.get("mm_projector_id", "patch_merge") != "patch_merge":
            raise ValueError("unsupported vision mm_projector_id")
        if raw.get("add_pre_mm_projector_layer_norm", True) is not True:
            raise ValueError("NemoChonk vision requires pre_mm_projector_norm")
        if raw.get("adapter_bias", False) is not False:
            raise ValueError("NemoChonk vision adapter must not have bias")
        if raw.get("projector_gelu_tanh_approximate", True) is not True:
            raise ValueError("NemoChonk vision adapter requires GELU tanh approximation")
        return cls(
            image_token_id=int_field(raw.get("image_token_id"), "image_token_id", 0, _MAX_VOCAB_SIZE),
            image_break_token_id=int_field(raw.get("image_break_token_id"), "image_break_token_id", 0, _MAX_VOCAB_SIZE),
            image_end_token_id=int_field(raw.get("image_end_token_id"), "image_end_token_id", 0, _MAX_VOCAB_SIZE),
            hidden_size=int_field(raw.get("hidden_size"), "vision.hidden_size", 1, _MAX_DIM),
            intermediate_size=int_field(raw.get("intermediate_size"), "vision.intermediate_size", 1, _MAX_FFN_DIM),
            num_hidden_layers=int_field(raw.get("num_hidden_layers"), "vision.num_hidden_layers", 1, _MAX_VISION_LAYERS),
            num_attention_heads=int_field(raw.get("num_attention_heads"), "vision.num_attention_heads", 1, _MAX_HEADS),
            num_channels=int_field(raw.get("num_channels", 3), "vision.num_channels", 1, 16),
            patch_size=int_field(raw.get("patch_size"), "vision.patch_size", 1, _MAX_PATCH_SIZE),
            spatial_merge_size=int_field(raw.get("spatial_merge_size"), "vision.spatial_merge_size", 1, _MAX_MERGE_SIZE),
            max_image_size=int_field(
                raw.get("max_image_size", raw.get("image_size")), "vision.max_image_size", 1, _MAX_IMAGE_SIZE
            ),
            rope_theta=float_field(raw.get("rope_theta", 10000.0), "vision.rope_theta", strict_positive=True),
            norm_eps=float_field(raw.get("norm_eps", 1e-5), "vision.norm_eps", strict_positive=True),
        )

    def to_params(self) -> dict[str, Any]:
        return {
            "image_token_id": self.image_token_id,
            "image_break_token_id": self.image_break_token_id,
            "image_end_token_id": self.image_end_token_id,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": self.spatial_merge_size,
            "hidden_size": self.hidden_size,
            "num_channels": self.num_channels,
            "image_size": self.max_image_size,
            "max_image_size": self.max_image_size,
            "patch_size": self.patch_size,
            "rope_theta": self.rope_theta,
            "norm_eps": self.norm_eps,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        }


def _validate_params_sections(data: dict[str, Any]) -> tuple[str, dict, dict, dict, dict, dict]:
    if type(data) is not dict:
        raise ValueError("params must be a JSON object")
    if data.get("layer_naming_convention") != "megatron" or data.get("ffn_type") != "squared_relu":
        raise ValueError("NemoChonk requires megatron naming and squared_relu FFN")
    if (data.get("tied_embeddings", False) is not False or data.get("unemb_logits_in_fp32", True) is not True
            or data.get("nope", "nope") != "nope"):
        raise ValueError("unsupported top-level NemoChonk architecture flags")
    pattern = data.get("hybrid_layer_pattern")
    n_layers = int_field(data.get("n_layers"), "n_layers", 1, _MAX_LAYERS)
    if not isinstance(pattern, str) or len(pattern) != n_layers:
        raise ValueError("n_layers does not match hybrid_layer_pattern length")
    dsa = _dict_field(data, "dsa")
    moe = _dict_field(data, "moe")
    gdp = _dict_field(data, "gdp")
    rope_head_dim = dsa.get("rope_head_dim", 0)
    if (type(rope_head_dim) is not int or rope_head_dim != 0
            or dsa.get("fp8_indexer") is not True or dsa.get("fp8_kv_cache") is not True):
        raise ValueError("unsupported DSA config")
    sharing = dsa.get("sharing")
    if sharing is not None:
        if not isinstance(sharing, str) or sharing.split(",") != ["full" if ch == "*" else "off" for ch in pattern]:
            raise ValueError("dsa.sharing does not align with '*' layers")
    if (moe.get("experts_fake_quant") != "mxfp4" or moe.get("renorm_strategy") != "NORMALIZED_SIGMOID"
            or moe.get("shortcut_moe_pos1") is not True or moe.get("expert_latent_rms_norm") is not True
            or moe.get("use_load_balancing_bias", True) is not True):
        raise ValueError("unsupported MoE config")
    decay = _dict_field(gdp, "decay")
    if gdp.get("output_gate") != "mamba2" or decay.get("activation") != "softplus":
        raise ValueError("unsupported GDP config")
    residual = _dict_field(data, "residual")
    wide = _dict_field(residual, "wide_residual")
    quant = _dict_field(data, "quantization")
    if wide.get("wide_embedding", False) is not False:
        raise ValueError("unsupported wide_embedding=True")
    block_in, block_out = quant.get("block_size_in"), quant.get("block_size_out")
    if (quant.get("qformat_weight") != "fp8_e4m3" or quant.get("qformat_act") != "fp8_e4m3"
            or quant.get("qdynamic_act") is not True or quant.get("use_ue8m0_for_qscales") is not True
            or type(block_in) is not int or block_in != 32
            or type(block_out) is not int or block_out != 1):
        raise ValueError("unsupported quantization config")
    converted = data.get("converted")
    if converted is not None:
        if type(converted) is not dict or converted.get("PackMxfp4RoutedExperts") is not True:
            raise ValueError("expected PackMxfp4RoutedExperts=True")
    return pattern, dsa, moe, gdp, wide, decay


def _add_tensor(layout: dict[str, tuple[tuple[int, ...], str]], key: str, *shape: int, dtype: str = "BF16") -> None:
    if key in layout:
        raise ValueError(f"duplicate schema key: {key}")
    if not shape or any(type(d) is not int or d <= 0 for d in shape):
        raise ValueError(f"invalid non-positive tensor shape for {key}: {shape!r}")
    layout[key] = (shape, dtype)


def _add_scaled(layout, prefix: str, rows: int, cols: int) -> None:
    if rows <= 0 or cols <= 0 or cols % 32 != 0:
        raise ValueError(f"scaled projection width must be a positive multiple of 32: {prefix}")
    _add_tensor(layout, prefix + ".weight", rows, cols)
    _add_tensor(layout, prefix + ".qscale_weight", rows, cols // 32, dtype="F32")


def _add_connection(layout, cfg: NemoChonkConfig, base: str, branch: str) -> None:
    _add_tensor(layout, f"{base}{branch}_norm.weight", cfg.dim)
    conn = f"{base}{branch}_connection."
    _add_tensor(layout, conn + "reader.read_logit", cfg.num_residuals)
    _add_tensor(layout, conn + "writer.write_logit", cfg.num_residuals)
    _add_tensor(layout, conn + "writer.discount.retention_logit", cfg.num_residuals)


def _add_gdp(layout, cfg: NemoChonkConfig, prefix: str) -> None:
    h, u = cfg.gdp_heads, cfg.gdp_householder
    for leaf, width in (("q", h * cfg.gdp_key_dim), ("k", u * h * cfg.gdp_key_dim), ("v", u * h * cfg.gdp_value_dim)):
        _add_tensor(layout, f"{prefix}w{leaf}.weight", width, cfg.dim)
        _add_tensor(layout, f"{prefix}{leaf}_conv1d.weight", width, cfg.gdp_conv_kernel)
    _add_tensor(layout, prefix + "decay.A_log", h)
    _add_tensor(layout, prefix + "decay.dt_bias", h)
    _add_tensor(layout, prefix + "w_decay.weight", h, cfg.dim)
    _add_tensor(layout, prefix + "w_beta.weight", u * h, cfg.dim)
    _add_tensor(layout, prefix + "wo_gate.weight", h * cfg.gdp_value_dim, cfg.dim)
    _add_tensor(layout, prefix + "o_norm.weight", h * cfg.gdp_value_dim)
    _add_tensor(layout, prefix + "wo.weight", cfg.dim, h * cfg.gdp_value_dim)


def _add_dsa(layout, cfg: NemoChonkConfig, prefix: str) -> None:
    _add_scaled(layout, prefix + "wq", cfg.n_heads * cfg.head_dim, cfg.dim)
    _add_scaled(layout, prefix + "wk", cfg.head_dim, cfg.dim)
    _add_scaled(layout, prefix + "wv", cfg.head_dim, cfg.dim)
    _add_scaled(layout, prefix + "wo", cfg.dim, cfg.n_heads * cfg.head_dim)
    idx = prefix + "indexer."
    _add_scaled(layout, idx + "wq_b", cfg.index_heads * cfg.index_dim, cfg.dim)
    _add_tensor(layout, idx + "wk.weight", cfg.index_dim, cfg.dim)
    _add_tensor(layout, idx + "weights_proj.weight", cfg.index_heads, cfg.dim)
    for leaf in ("weight", "bias"):
        _add_tensor(layout, f"{idx}q_input_norm.{leaf}", cfg.dim)
        _add_tensor(layout, f"{idx}k_norm.{leaf}", cfg.index_dim)


def _add_moe(layout, cfg: NemoChonkConfig, prefix: str) -> None:
    _add_tensor(layout, prefix + "shortcut_moe_pre_norm.weight", cfg.dim)
    _add_tensor(layout, prefix + "gate.weight", cfg.num_experts, cfg.dim)
    _add_tensor(layout, prefix + "router_biases", cfg.num_experts, dtype="F32")
    _add_tensor(layout, prefix + "routed_expert_down_proj.weight", cfg.latent_dim, cfg.dim)
    _add_tensor(layout, prefix + "routed_expert_norm.weight", cfg.latent_dim)
    _add_tensor(layout, prefix + "routed_expert_up_proj.weight", cfg.dim, cfg.latent_dim)
    _add_scaled(layout, prefix + "shared_experts.w1", cfg.shared_dim, cfg.dim)
    _add_scaled(layout, prefix + "shared_experts.w2", cfg.dim, cfg.shared_dim)
    for e in range(cfg.num_experts):
        for leaf, rows, cols in (("w1", cfg.expert_hidden_dim, cfg.latent_dim),
                                 ("w2", cfg.latent_dim, cfg.expert_hidden_dim)):
            if rows <= 0 or cols <= 0 or cols % 32 != 0:
                raise ValueError("MXFP4 expert dimensions must be positive multiples of 32")
            base = f"{prefix}experts.{e}.{leaf}.weight"
            _add_tensor(layout, base, rows, cols // 2, dtype="U8")
            _add_tensor(layout, base + "_scale", rows, cols // 32, dtype="U8")


def _add_vision(layout, cfg: NemoChonkConfig) -> None:
    if cfg.vision is None:
        raise ValueError("vision schema requested without vision_encoder config")
    v = cfg.vision
    _add_tensor(layout, "vision_encoder.ln_pre.weight", v.hidden_size)
    _add_tensor(layout, "vision_encoder.patch_conv.weight", v.hidden_size, v.num_channels, v.patch_size, v.patch_size)
    _add_tensor(layout, "patch_merger.merging_layer.weight", v.hidden_size, v.hidden_size * v.spatial_merge_size**2)
    _add_tensor(layout, "pre_mm_projector_norm.weight", v.hidden_size)
    _add_tensor(layout, "vision_language_adapter.w_in.weight", cfg.dim, v.hidden_size)
    _add_tensor(layout, "vision_language_adapter.w_out.weight", cfg.dim, cfg.dim)
    for l_idx in range(v.num_hidden_layers):
        lp = f"vision_encoder.transformer.layers.{l_idx}."
        for proj in ("wq", "wk", "wv", "wo"):
            _add_tensor(layout, f"{lp}attention.{proj}.weight", v.hidden_size, v.hidden_size)
        _add_tensor(layout, lp + "attention_norm.weight", v.hidden_size)
        _add_tensor(layout, lp + "ffn_norm.weight", v.hidden_size)
        _add_tensor(layout, lp + "feed_forward.w1.weight", v.intermediate_size, v.hidden_size)
        _add_tensor(layout, lp + "feed_forward.w2.weight", v.hidden_size, v.intermediate_size)
        _add_tensor(layout, lp + "feed_forward.w3.weight", v.intermediate_size, v.hidden_size)


@dataclass(frozen=True)
class NemoChonkConfig:
    """Validated Mistral 5 Nano / NemoChonk architecture parameters."""

    dim: int
    vocab_size: int
    pattern: str
    n_heads: int
    head_dim: int
    dense_dim: int
    gdp_heads: int
    gdp_key_dim: int
    gdp_value_dim: int
    index_heads: int
    index_dim: int
    index_topk: int
    num_experts: int
    num_experts_per_tok: int
    expert_hidden_dim: int
    latent_dim: int
    n_kv_heads: int = 1
    norm_eps: float = 1e-5
    index_norm_eps: float = 1e-6
    index_amax_floor: float = 0.0
    clamp_scale: float = 16.0
    gdp_conv_kernel: int = 4
    gdp_householder: int = 3
    gdp_decay_lower_bound: float | None = None
    routed_scale: float = 3.16
    num_shared_experts: int = 1
    router_bias_space: str = "score"
    num_residuals: int = 3
    max_forget: float = 0.1
    vision: VisionConfig | None = None

    def __post_init__(self):
        for field, upper in (
            ("dim", _MAX_DIM),
            ("vocab_size", _MAX_VOCAB_SIZE),
            ("n_heads", _MAX_HEADS),
            ("head_dim", _MAX_HEAD_DIM),
            ("dense_dim", _MAX_FFN_DIM),
            ("gdp_heads", _MAX_HEADS),
            ("gdp_key_dim", _MAX_HEAD_DIM),
            ("gdp_value_dim", _MAX_HEAD_DIM),
            ("index_heads", _MAX_HEADS),
            ("index_dim", _MAX_HEAD_DIM),
            ("index_topk", _MAX_FFN_DIM),
            ("num_experts", _MAX_EXPERTS),
            ("num_experts_per_tok", _MAX_EXPERTS),
            ("expert_hidden_dim", _MAX_FFN_DIM),
            ("latent_dim", _MAX_FFN_DIM),
            ("gdp_conv_kernel", _MAX_CONV_KERNEL),
            ("gdp_householder", _MAX_HOUSEHOLDER),
            ("num_shared_experts", _MAX_SHARED_EXPERTS),
            ("num_residuals", _MAX_RESIDUALS),
        ):
            int_field(getattr(self, field), field, 1, upper)
        if type(self.n_kv_heads) is not int or self.n_kv_heads != 1 or not 1 <= self.num_experts_per_tok < self.num_experts:
            raise ValueError("invalid NemoChonk attention or MoE dimensions")
        float_field(self.norm_eps, "norm_eps", strict_positive=True)
        float_field(self.index_norm_eps, "index_norm_eps", strict_positive=True)
        float_field(self.clamp_scale, "clamp_scale", strict_positive=True)
        float_field(self.routed_scale, "routed_scale", strict_positive=True)
        float_field(self.index_amax_floor, "index_amax_floor", 0.0)
        if float_field(self.max_forget, "max_forget", 0.0) > 1.0:
            raise ValueError("max_forget must be in [0, 1]")
        if self.gdp_decay_lower_bound is not None:
            float_field(self.gdp_decay_lower_bound, "gdp_decay_lower_bound")
        if self.vision is not None:
            if not isinstance(self.vision, VisionConfig):
                raise ValueError("vision must be a VisionConfig")
            if max(self.vision.image_token_id, self.vision.image_break_token_id, self.vision.image_end_token_id) >= self.vocab_size:
                raise ValueError("vision token ID outside vocabulary")
        if self.router_bias_space not in ("score", "logit"):
            raise ValueError("router_bias_space must be 'score' or 'logit'")
        if any(
            w % 32 != 0
            for w in (self.dim, self.dense_dim, self.latent_dim, self.expert_hidden_dim, self.shared_dim)
        ):
            raise ValueError("MX projection widths and expert_hidden_dim must be multiples of 32")
        if self.head_dim % 128 != 0 or self.index_dim % 128 != 0:
            raise ValueError("DSA head_dim and index_dim must be multiples of 128")
        if not isinstance(self.pattern, str) or not 1 <= len(self.pattern) <= _MAX_LAYERS:
            raise ValueError("invalid hybrid_layer_pattern length")
        if (self.pattern.count("E") + 1) * self.num_experts > _MAX_MOE_EXPERT_SLOTS:
            raise ValueError("MoE expert layer product exceeds schema bound")
        for i, op in enumerate(self.pattern):
            if op not in ("M", "*", "-", "E"):
                raise ValueError(f"unknown hybrid layer symbol {op!r}")
            if op in ("E", "-") and (i == 0 or self.pattern[i - 1] not in ("M", "*")):
                raise ValueError(f"sublayer {op!r} at {i} must follow a mixer")

    @property
    def shared_dim(self) -> int:
        return self.expert_hidden_dim * self.num_shared_experts

    @classmethod
    def from_params(cls, data: dict[str, Any]) -> NemoChonkConfig:
        pattern, dsa, moe, gdp, wide, decay = _validate_params_sections(data)
        n_qk = int_field(gdp.get("n_qk_heads"), "gdp.n_qk_heads", 1, _MAX_HEADS)
        if int_field(gdp.get("n_v_heads"), "gdp.n_v_heads", 1, _MAX_HEADS) != n_qk:
            raise ValueError("GDP n_qk_heads must equal n_v_heads")
        retention = _dict_field(wide, "retention")
        vision_raw = data.get("vision_encoder")
        if vision_raw is not None and type(vision_raw) is not dict:
            raise ValueError("vision_encoder must be a JSON object")
        router_bias_space = moe.get("router_bias_space", "score")
        if not isinstance(router_bias_space, str):
            raise ValueError("router_bias_space must be a string")
        lower = decay.get("lower_bound")
        return cls(
            dim=int_field(data.get("dim"), "dim", 1, _MAX_DIM),
            vocab_size=int_field(data.get("vocab_size"), "vocab_size", 1, _MAX_VOCAB_SIZE),
            pattern=pattern,
            n_heads=int_field(data.get("n_heads"), "n_heads", 1, _MAX_HEADS),
            head_dim=int_field(data.get("head_dim"), "head_dim", 1, _MAX_HEAD_DIM),
            n_kv_heads=int_field(data.get("n_kv_heads"), "n_kv_heads", 1, 1),
            dense_dim=int_field(data.get("hidden_dim"), "hidden_dim", 1, _MAX_FFN_DIM),
            norm_eps=float_field(data.get("norm_eps", 1e-5), "norm_eps", strict_positive=True),
            clamp_scale=float_field(data.get("squared_relu_tanh_clamp_scale", 16.0), "clamp_scale", 1e-6),
            gdp_heads=n_qk,
            gdp_key_dim=int_field(gdp.get("qk_head_dim"), "gdp.qk_head_dim", 1, _MAX_HEAD_DIM),
            gdp_value_dim=int_field(gdp.get("v_head_dim"), "gdp.v_head_dim", 1, _MAX_HEAD_DIM),
            gdp_conv_kernel=int_field(gdp.get("conv_kernel_size", 4), "gdp.conv_kernel_size", 1, _MAX_CONV_KERNEL),
            gdp_householder=int_field(gdp.get("num_householder", 3), "gdp.num_householder", 1, _MAX_HOUSEHOLDER),
            gdp_decay_lower_bound=None if lower is None else float_field(lower, "gdp.decay.lower_bound"),
            index_heads=int_field(dsa.get("n_heads"), "dsa.n_heads", 1, _MAX_HEADS),
            index_dim=int_field(dsa.get("head_dim"), "dsa.head_dim", 1, _MAX_HEAD_DIM),
            index_topk=int_field(dsa.get("topk"), "dsa.topk", 1, _MAX_FFN_DIM),
            index_norm_eps=float_field(dsa.get("norm_eps", 1e-6), "dsa.norm_eps", strict_positive=True),
            index_amax_floor=float_field(dsa.get("amax_floor", 0.0), "dsa.amax_floor", 0.0),
            num_experts=int_field(moe.get("num_experts"), "moe.num_experts", 1, _MAX_EXPERTS),
            num_experts_per_tok=int_field(moe.get("num_experts_per_tok"), "moe.num_experts_per_tok", 1, _MAX_EXPERTS),
            routed_scale=float_field(moe.get("routed_scale", 3.16), "moe.routed_scale", strict_positive=True),
            expert_hidden_dim=int_field(moe.get("expert_hidden_dim"), "moe.expert_hidden_dim", 1, _MAX_FFN_DIM),
            num_shared_experts=int_field(moe.get("num_shared_experts", 1), "moe.num_shared_experts", 1, _MAX_SHARED_EXPERTS),
            latent_dim=int_field(moe.get("expert_latent_dim"), "moe.expert_latent_dim", 1, _MAX_FFN_DIM),
            router_bias_space=router_bias_space,
            num_residuals=int_field(wide.get("num_residuals", 3), "wide_residual.num_residuals", 1, _MAX_RESIDUALS),
            max_forget=float_field(retention.get("max_forget", 0.1), "retention.max_forget", 0.0),
            vision=VisionConfig.from_params(vision_raw) if vision_raw is not None else None,
        )

    def to_params(self) -> dict[str, Any]:
        sharing = ",".join("full" if ch == "*" else "off" for ch in self.pattern)
        doc: dict[str, Any] = {
            "dim": self.dim, "n_layers": len(self.pattern), "head_dim": self.head_dim,
            "hidden_dim": self.dense_dim, "n_heads": self.n_heads, "n_kv_heads": self.n_kv_heads,
            "norm_eps": self.norm_eps, "vocab_size": self.vocab_size, "tied_embeddings": False, "nope": "nope",
            "hybrid_layer_pattern": self.pattern, "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": self.clamp_scale,
            "unemb_logits_in_fp32": True,
            "dsa": {"topk": self.index_topk, "n_heads": self.index_heads, "head_dim": self.index_dim,
                    "rope_head_dim": 0, "norm_eps": self.index_norm_eps, "amax_floor": self.index_amax_floor,
                    "sharing": sharing, "fp8_indexer": True, "fp8_kv_cache": True},
            "moe": {"num_experts": self.num_experts, "num_experts_per_tok": self.num_experts_per_tok,
                    "routed_scale": self.routed_scale, "expert_hidden_dim": self.expert_hidden_dim,
                    "num_shared_experts": self.num_shared_experts, "expert_latent_dim": self.latent_dim,
                    "expert_latent_rms_norm": True, "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4",
                    "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": True,
                    "router_bias_space": self.router_bias_space},
            "gdp": {"n_qk_heads": self.gdp_heads, "n_v_heads": self.gdp_heads, "qk_head_dim": self.gdp_key_dim,
                    "v_head_dim": self.gdp_value_dim, "conv_kernel_size": self.gdp_conv_kernel,
                    "output_gate": "mamba2", "num_householder": self.gdp_householder,
                    "decay": {"activation": "softplus", "lower_bound": self.gdp_decay_lower_bound}},
            "residual": {"wide_residual": {"num_residuals": self.num_residuals, "wide_embedding": False,
                                           "retention": {"max_forget": self.max_forget}}},
            "quantization": {"qscheme_act": "BLOCK", "qformat_weight": "fp8_e4m3", "qdynamic_act": True,
                             "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": True,
                             "block_size_out": 1, "block_size_in": 32, "qformat_act": "fp8_e4m3"},
            "converted": {"PackMxfp4RoutedExperts": True},
        }
        if self.vision is not None:
            doc["vision_encoder"] = self.vision.to_params()
        return doc

    def expected_tensors(
        self,
        *,
        include_vision: bool = False,
        include_mtp: bool = False,
    ) -> dict[str, tuple[tuple[int, ...], str]]:
        """Expected checkpoint tensor names, shapes, and dtype labels without allocating memory."""
        layout: dict[str, tuple[tuple[int, ...], str]] = {}
        _add_tensor(layout, "tok_embeddings.weight", self.vocab_size, self.dim)
        for i, op in enumerate(self.pattern):
            base = f"layers.{i - 1 if op == 'E' else i}."
            if op in ("M", "*"):
                _add_connection(layout, self, base, "attention")
                (_add_gdp if op == "M" else _add_dsa)(layout, self, base + "attention.")
            elif op == "-":
                _add_connection(layout, self, base, "ffn")
                _add_scaled(layout, base + "ffn.ffn.w1", self.dense_dim, self.dim)
                _add_scaled(layout, base + "ffn.ffn.w2", self.dim, self.dense_dim)
            else:
                _add_connection(layout, self, base, "ffn")
                _add_tensor(layout, base + "shortcut_moe_reader.read_logit", self.num_residuals)
                _add_moe(layout, self, base)
        _add_tensor(layout, "wide_residual_readout.read_logit", self.num_residuals)
        _add_tensor(layout, "norm.weight", self.dim)
        _add_tensor(layout, "output.weight", self.vocab_size, self.dim)
        if include_mtp:
            _add_scaled(layout, "mtp_linear", self.dim, 2 * self.dim)
            for name in ("mtp_norm_e", "mtp_norm_h", "mtp_norm", "mtp_layers.0.attention_norm",
                         "mtp_layers.0.ffn_norm"):
                _add_tensor(layout, name + ".weight", self.dim)
            _add_dsa(layout, self, "mtp_layers.0.attention.")
            _add_moe(layout, self, "mtp_layers.0.")
        if include_vision:
            _add_vision(layout, self)
        return layout


class Shards:
    """Bounded safetensors reader with grouped per-layer loading and no persistent handles."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        index_name = next((name for name in _INDEX_FILES if (self.root / name).is_file()), None)
        if index_name is None:
            raise ValueError("missing safetensors index file")
        weight_map = read_snapshot_metadata(self.root, index_name).get("weight_map")
        if type(weight_map) is not dict or not weight_map:
            raise ValueError("empty snapshot index")
        shard_names: set[str] = set()
        for tensor_name, shard_name in weight_map.items():
            if not isinstance(tensor_name, str) or not tensor_name or not isinstance(shard_name, str):
                raise ValueError("invalid snapshot weight_map entry")
            shard_names.add(shard_name)
        for shard_name in shard_names:
            _local(self.root, shard_name)
        self.files: dict[str, str] = weight_map

    def _open(self, shard_name: str):
        from safetensors import safe_open

        return safe_open(_local(self.root, shard_name), framework="pt", device="cpu")

    def contains(self, name: str) -> bool:
        return name in self.files

    def manifest_digest(self) -> str:
        return schema.sha(schema.canonical(self.files))

    def get(self, name: str, selection=None):
        with self._open(self.files[name]) as source:
            return source.get_tensor(name) if selection is None else source.get_slice(name)[selection]

    def get_many(self, names: tuple[str, ...] | list[str]) -> dict[str, Any]:
        by_shard: dict[str, list[str]] = {}
        for name in names:
            by_shard.setdefault(self.files[name], []).append(name)
        loaded: dict[str, Any] = {}
        for shard_name, group in by_shard.items():
            with self._open(shard_name) as source:
                for name in group:
                    loaded[name] = source.get_tensor(name)
        return loaded

    def validate_tensors(self, expected: dict[str, tuple[tuple[int, ...], str]]) -> None:
        by_shard: dict[str, list[str]] = {}
        for name in expected:
            if name not in self.files:
                raise ValueError(f"missing snapshot tensor: {name}")
            by_shard.setdefault(self.files[name], []).append(name)
        for shard_name, group in by_shard.items():
            with self._open(shard_name) as source:
                for name in group:
                    sl = source.get_slice(name)
                    want_shape, want_dtype = expected[name]
                    if tuple(sl.get_shape()) != want_shape or sl.get_dtype() != want_dtype:
                        raise ValueError(f"tensor metadata mismatch for {name}")


def load_snapshot_config(root: Path) -> NemoChonkConfig:
    base = Path(root).resolve(strict=True)
    cfg_name = next((name for name in _CONFIG_FILES if (base / name).is_file()), None)
    if cfg_name is None:
        raise ValueError("missing params.json or config.json in snapshot")
    return NemoChonkConfig.from_params(read_snapshot_metadata(base, cfg_name))
