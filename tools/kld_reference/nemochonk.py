# SPDX-License-Identifier: Apache-2.0
"""ROCm/CPU PyTorch layer-outer reference producer for Mistral 5 Nano / NemoChonk.

Streams safetensors layers from a local verified snapshot without CUDA-only
kernels, runs causal teacher-forced capture through ``tools.kld_reference.stream``,
supports atomic layer-by-layer checkpoint/resume, and emits KLDGT001 wire blocks
compatible with ``tools.qualification.kld_rows`` and ``kld_capture``.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, NamedTuple

import numpy as np

from . import schema, stream
from .nemochonk_schema import (
    NemoChonkConfig,
    Shards,
    VisionConfig,
    int_field,
    load_snapshot_config,
)

__all__ = [
    "NemoChonk",
    "NemoChonkConfig",
    "Shards",
    "VisionConfig",
    "capture_resumable",
    "encode_kld_sequence",
    "route_metadata",
    "write_kld_capture",
    "write_kld_sequence_blocks",
]

_COPY_CHUNK = 16 * 1024**2
_VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)
_VISION_LAYER_KEYS = (
    "attention_norm.weight", "ffn_norm.weight",
    "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
    "feed_forward.w1.weight", "feed_forward.w2.weight", "feed_forward.w3.weight",
)


class _GdpState(NamedTuple):
    history: Any
    recurrent: Any


class _AttentionState(NamedTuple):
    ik_codes: Any
    ik_scales: Any
    kv_codes: Any
    kv_scales: Any


def _image_grid(span: stream.Span, vision: VisionConfig) -> tuple[int, int, int, int]:
    """Invert NemoChonk's [IMG]/[IMG_BREAK]/[IMG_END] span length and RGB byte size uniquely."""
    unit_bytes = 3 * vision.unit * vision.unit
    if len(span.pixels) % unit_bytes != 0:
        raise ValueError("image RGB bytes do not match vision unit size")
    merged = len(span.pixels) // unit_bytes
    gh = (span.stop - span.start) - merged
    if gh < 1 or merged % gh != 0:
        raise ValueError("image span length does not match RGB pixel grid")
    gw = merged // gh
    height, width = gh * vision.unit, gw * vision.unit
    if height > vision.max_image_size or width > vision.max_image_size:
        raise ValueError("image dimensions exceed max_image_size")
    return gh, gw, height, width


def _validate_image_tokens(
    block: stream.Block,
    spans: list[tuple[stream.Span, int, int, Any]],
    vision: VisionConfig | None,
) -> list[tuple[int, Any]]:
    """Verify [IMG], [IMG_BREAK], [IMG_END] placement and return (local_row, embed_vector) overrides."""
    if not spans:
        if vision is not None and any(tok == vision.image_token_id for tok in block.ids):
            raise ValueError("stray image placeholder token outside image span")
        return []
    assert vision is not None
    overrides: list[tuple[int, Any]] = []
    covered: set[int] = set()
    for span, gh, gw, patches in spans:
        lo, hi = max(span.start, block.start), min(span.stop, block.stop)
        if lo >= hi:
            continue
        for pos in range(lo, hi):
            covered.add(pos)
            row_idx, col_idx = divmod(pos - span.start, gw + 1)
            token = block.ids[pos - block.start]
            if col_idx < gw:
                if token != vision.image_token_id:
                    raise ValueError("image span does not match [IMG] token layout")
                overrides.append((pos - block.start, patches[row_idx * gw + col_idx]))
            else:
                expected = vision.image_end_token_id if row_idx == gh - 1 else vision.image_break_token_id
                if token != expected:
                    raise ValueError("image span does not match [IMG_BREAK]/[IMG_END] layout")
    for pos, token in enumerate(block.ids, block.start):
        if pos not in covered and token == vision.image_token_id:
            raise ValueError("stray image placeholder token outside image span")
    return overrides


class NemoChonk:
    """Layer-outer CPU/ROCm PyTorch adapter for Mistral 5 Nano / NemoChonk.

    Carries the wide residual streams plus the pre-mixer shortcut slot inside
    ``hidden`` (width = ``(num_residuals + 1) * dim``) so every symbol visit in
    ``stream.capture`` is self-contained and checkpointable.
    """

    @classmethod
    def from_snapshot(cls, root: Path, **options) -> NemoChonk:
        store = Shards(root)
        return cls(load_snapshot_config(store.root), store, **options)

    def __init__(
        self,
        config: NemoChonkConfig,
        store: Shards,
        *,
        device: str | Any = "cpu",
        head_tile: int = 4096,
        index_query_block: int = 1024,
        attn_query_block: int = 128,
        full_sequence: bool = True,
        row_wise: bool = True,
        image_encoder: Callable[[stream.Span, Any], Any] | None = None,
        validate_schema: bool = True,
    ):
        import torch

        self.torch = torch
        self.cfg = config
        self.store = store
        self.device = torch.device(device)
        self.full_sequence = bool(full_sequence)
        self.row_wise = bool(row_wise)
        self.image_encoder = image_encoder
        self.head_tile = int_field(head_tile, "head_tile")
        self.index_query_block = int_field(index_query_block, "index_query_block")
        self.attn_query_block = int_field(attn_query_block, "attn_query_block")

        self.width = (config.num_residuals + 1) * config.dim
        self.vocab_size = config.vocab_size
        self.visits = tuple(range(len(config.pattern)))
        self._native = True
        self._active_dtype = torch.bfloat16
        if validate_schema:
            self.store.validate_tensors(self.cfg.expected_tensors(include_vision=False, include_mtp=False))

    def config_digest(self) -> str:
        payload = {
            "params": self.cfg.to_params(),
            "manifest": self.store.manifest_digest(),
            "full_sequence": self.full_sequence,
            "row_wise": self.row_wise,
            "device_type": self.device.type,
            "index_query_block": self.index_query_block,
            "attn_query_block": self.attn_query_block,
        }
        return schema.sha(schema.canonical(payload))

    @contextmanager
    def execution(self, arm: str):
        torch = self.torch
        if any(name.startswith("CRUCIBLE_") for name in os.environ):
            raise ValueError("reference environment contains engine overrides")
        if arm not in ("native", "fp32"):
            raise ValueError("invalid precision arm")
        if torch.get_float32_matmul_precision() != "highest":
            raise ValueError("reduced FP32 matmul precision")
        self._native = arm == "native"
        self._active_dtype = torch.bfloat16 if self._native else torch.float32
        prev_det = torch.are_deterministic_algorithms_enabled()
        prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=False), self.device:
                yield
        finally:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)

    def _load_many(self, names: list[str]) -> dict[str, Any]:
        return {k: v.to(device=self.device) for k, v in self.store.get_many(names).items()}

    def _validate_vision_store(self) -> None:
        vision_schema = {
            k: spec for k, spec in self.cfg.expected_tensors(include_vision=True).items()
            if k.startswith(_VISION_PREFIXES)
        }
        if not all(self.store.contains(k) for k in vision_schema):
            raise ValueError("missing vision tower weights in snapshot")
        self.store.validate_tensors(vision_schema)

    def encode_vision(self, span: stream.Span):
        """Stream the Pixtral vision tower layer-by-layer for one RGB image span."""
        from . import nemochonk_ops as ops

        v = self.cfg.vision
        if v is None:
            raise ValueError("missing vision_encoder config for multimodal case")
        gh, gw, height, width = _image_grid(span, v)
        if self.image_encoder is not None:
            patches = self.image_encoder(span, self._active_dtype)
            if patches.shape != (gh * gw, self.cfg.dim) or patches.dtype != self._active_dtype:
                raise ValueError("image encoder output shape or dtype differs from span")
            return patches.to(device=self.device)

        self._validate_vision_store()
        rgb = np.frombuffer(span.pixels, dtype=np.uint8).reshape(height, width, 3).copy()
        front = self._load_many(["vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight"])
        x = ops.vision_patch_embed(
            self.torch.from_numpy(rgb), front["vision_encoder.patch_conv.weight"],
            front["vision_encoder.ln_pre.weight"], patch_size=v.patch_size,
            norm_eps=v.norm_eps, native=self._native,
        )
        ph, pw = height // v.patch_size, width // v.patch_size
        freqs = ops.precompute_freqs_cis_2d(v.hidden_size // v.num_attention_heads, ph, pw, v.rope_theta, self.device)
        for l_idx in range(v.num_hidden_layers):
            lp = f"vision_encoder.transformer.layers.{l_idx}."
            loaded = self._load_many([lp + k for k in _VISION_LAYER_KEYS])
            x = ops.vision_vit_layer(
                x, {k: loaded[lp + k] for k in _VISION_LAYER_KEYS}, freqs,
                num_heads=v.num_attention_heads, norm_eps=v.norm_eps,
                native=self._native, row_wise=self.row_wise,
            )
        tail = self._load_many([
            "pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight",
            "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight",
        ])
        return ops.vision_merge_and_adapt(
            x, ph, pw, tail, spatial_merge_size=v.spatial_merge_size,
            norm_eps=v.norm_eps, native=self._native, row_wise=self.row_wise,
        )

    def embedding(self, images: tuple[stream.Span, ...]):
        torch = self.torch
        encoded: list[tuple[stream.Span, int, int, Any]] = []
        if images:
            if self.cfg.vision is None:
                raise ValueError("missing vision_encoder config for multimodal case")
            for span in images:
                gh, gw, _, _ = _image_grid(span, self.cfg.vision)
                encoded.append((span, gh, gw, self.encode_vision(span).float()))

        def embed(block: stream.Block) -> np.ndarray:
            if block.axes is not None:
                for pos, xyz in enumerate(block.axes, block.start):
                    if xyz != (pos, pos, pos):
                        raise ValueError("NemoChonk requires sequential 1D token positions")
            overrides = _validate_image_tokens(block, encoded, self.cfg.vision)
            ids, inverse = torch.unique(torch.tensor(block.ids, dtype=torch.long), return_inverse=True)
            rows = self.store.get("tok_embeddings.weight", ids.tolist()).to(device=self.device)
            x = rows[inverse.to(device=self.device)].float()
            for local_row, patch_vec in overrides:
                x[local_row] = patch_vec.bfloat16().float() if self._native else patch_vec.float()
            zeros = torch.zeros_like(x)
            return torch.cat((x.repeat(1, self.cfg.num_residuals), zeros), dim=-1).float().cpu().numpy()

        return embed

    def _layer_tensor_names(self, index: int) -> list[str]:
        op = self.cfg.pattern[index]
        base = f"layers.{index - 1 if op == 'E' else index}."
        branch = "attention" if op in ("M", "*") else "ffn"
        names = [
            f"{base}{branch}_norm.weight",
            f"{base}{branch}_connection.reader.read_logit",
            f"{base}{branch}_connection.writer.write_logit",
            f"{base}{branch}_connection.writer.discount.retention_logit",
        ]
        if op in ("M", "*") and index + 1 < len(self.cfg.pattern) and self.cfg.pattern[index + 1] == "E":
            names.extend([base + "shortcut_moe_reader.read_logit", base + "shortcut_moe_pre_norm.weight"])
        if op == "M":
            p = base + "attention."
            names.extend([
                p + "wq.weight", p + "wk.weight", p + "wv.weight",
                p + "q_conv1d.weight", p + "k_conv1d.weight", p + "v_conv1d.weight",
                p + "decay.A_log", p + "decay.dt_bias", p + "w_decay.weight", p + "w_beta.weight",
                p + "wo_gate.weight", p + "o_norm.weight", p + "wo.weight",
            ])
        elif op == "*":
            p = base + "attention."
            for proj in ("wq", "wk", "wv", "wo", "indexer.wq_b"):
                names.extend([f"{p}{proj}.weight", f"{p}{proj}.qscale_weight"])
            names.extend([
                p + "indexer.wk.weight", p + "indexer.weights_proj.weight",
                p + "indexer.q_input_norm.weight", p + "indexer.q_input_norm.bias",
                p + "indexer.k_norm.weight", p + "indexer.k_norm.bias",
            ])
        elif op == "-":
            for proj in ("ffn.ffn.w1", "ffn.ffn.w2"):
                names.extend([f"{base}{proj}.weight", f"{base}{proj}.qscale_weight"])
        else:
            names.extend([
                base + "gate.weight", base + "router_biases",
                base + "routed_expert_down_proj.weight", base + "routed_expert_norm.weight",
                base + "routed_expert_up_proj.weight",
                base + "shared_experts.w1.weight", base + "shared_experts.w1.qscale_weight",
                base + "shared_experts.w2.weight", base + "shared_experts.w2.qscale_weight",
            ])
            for e in range(self.cfg.num_experts):
                for leaf in ("w1", "w2"):
                    names.extend([f"{base}experts.{e}.{leaf}.weight", f"{base}experts.{e}.{leaf}.weight_scale"])
        return names

    def _run_gdp(self, base: str, x, weights: dict[str, Any], state: _GdpState | None):
        from . import nemochonk_ops as ops

        torch = self.torch
        c, p, native, rw = self.cfg, base + "attention.", self._native, self.row_wise
        widths = (c.gdp_heads * c.gdp_key_dim, c.gdp_heads * c.gdp_householder * c.gdp_key_dim,
                  c.gdp_heads * c.gdp_householder * c.gdp_value_dim)
        if state is None:
            hist_parts = tuple(
                torch.zeros((c.gdp_conv_kernel - 1, w), dtype=torch.float32, device=self.device)
                for w in widths
            )
            rec = torch.zeros((c.gdp_heads, c.gdp_value_dim, c.gdp_key_dim), dtype=torch.float32, device=self.device)
        else:
            hist_parts, rec = state.history, state.recurrent
        convolved, next_hist = [], []
        for idx_part, leaf in enumerate("qkv"):
            proj = ops.project_linear(x, weights[f"{p}w{leaf}.weight"], native=native, row_wise=rw)
            conv_y, h_new = ops.causal_conv1d(proj, weights[f"{p}{leaf}_conv1d.weight"], hist_parts[idx_part])
            convolved.append(ops.round_act(conv_y, native=native))
            next_hist.append(h_new.bfloat16() if native else h_new)
        q = convolved[0].view(len(x), c.gdp_heads, c.gdp_key_dim)
        k = convolved[1].view(len(x), c.gdp_heads, c.gdp_householder, c.gdp_key_dim)
        v = convolved[2].view(len(x), c.gdp_heads, c.gdp_householder, c.gdp_value_dim)

        decay_in = ops.project_linear(x, weights[p + "w_decay.weight"], native=native, row_wise=rw)
        g = ops.gdp_log_decay(decay_in, weights[p + "decay.A_log"], weights[p + "decay.dt_bias"], c.gdp_decay_lower_bound)
        beta_in = ops.project_linear(x, weights[p + "w_beta.weight"], native=native, row_wise=rw)
        beta = torch.stack([row.sigmoid() for row in beta_in.view(len(x), c.gdp_heads, c.gdp_householder).float()])

        out, new_rec = ops.gdp_recurrence(q, k, v, g, beta, rec)
        gate = ops.project_linear(x, weights[p + "wo_gate.weight"], native=native, row_wise=rw).view_as(out)
        gated = ops.round_act(out, native=native) * torch.nn.functional.silu(gate.float())
        gain = weights[p + "o_norm.weight"].view(c.gdp_heads, c.gdp_value_dim)
        normed = ops.rms_norm(gated, gain, eps=c.norm_eps, native=False, round_unit=False)
        update = ops.project_linear(normed.flatten(1), weights[p + "wo.weight"], native=native, row_wise=rw)
        return update, None if self.full_sequence else _GdpState(tuple(next_hist), new_rec)

    def _run_dsa(self, base: str, x, weights: dict[str, Any], state: _AttentionState | None):
        from . import nemochonk_ops as ops

        torch = self.torch
        c, p, native, rw = self.cfg, base + "attention.", self._native, self.row_wise
        idx = p + "indexer."
        q_in = ops.layer_norm(x, weights[idx + "q_input_norm.weight"], weights[idx + "q_input_norm.bias"],
                              eps=c.index_norm_eps, native=native)
        qi = ops.project_linear(q_in, weights[idx + "wq_b.weight"], weights[idx + "wq_b.qscale_weight"],
                                native=native, row_wise=rw)
        ki_raw = ops.project_linear(x, weights[idx + "wk.weight"], native=native, row_wise=rw)
        ki = ops.layer_norm(ki_raw, weights[idx + "k_norm.weight"], weights[idx + "k_norm.bias"],
                            eps=c.index_norm_eps, native=native)
        iw = ops.project_linear(x, weights[idx + "weights_proj.weight"], native=native, row_wise=rw)
        q_codes, q_scales = ops.fp8_cache(qi.view(len(x), c.index_heads, c.index_dim), 128, c.index_amax_floor)
        k_codes, k_scales = ops.fp8_cache(ki, 128, c.index_amax_floor)

        query = ops.project_linear(x, weights[p + "wq.weight"], weights[p + "wq.qscale_weight"],
                                   native=native, row_wise=rw).view(len(x), c.n_heads, c.head_dim)
        kv_k = ops.project_linear(x, weights[p + "wk.weight"], weights[p + "wk.qscale_weight"], native=native, row_wise=rw)
        kv_v = ops.project_linear(x, weights[p + "wv.weight"], weights[p + "wv.qscale_weight"], native=native, row_wise=rw)
        kv_codes, kv_scales = ops.fp8_cache(torch.cat((kv_k, kv_v), dim=-1), 128, 0.0)

        start_pos = 0
        if state is not None:
            start_pos = state.ik_codes.shape[0]
            k_codes = torch.cat((state.ik_codes, k_codes), dim=0)
            k_scales = torch.cat((state.ik_scales, k_scales), dim=0)
            kv_codes = torch.cat((state.kv_codes, kv_codes), dim=0)
            kv_scales = torch.cat((state.kv_scales, kv_scales), dim=0)

        qi_f = q_codes.view(torch.float8_e4m3fn).float() * q_scales.repeat_interleave(128, dim=-1)
        ki_f = k_codes.view(torch.float8_e4m3fn).float() * k_scales.repeat_interleave(128, dim=-1)
        kv_f = kv_codes.view(torch.float8_e4m3fn).float() * kv_scales.repeat_interleave(128, dim=-1)
        k_all, v_all = kv_f.chunk(2, dim=-1)

        attended = ops.blocked_dsa_attention(
            query, k_all, v_all, qi_f, ki_f, iw, start_pos=start_pos, index_topk=c.index_topk,
            index_query_block=self.index_query_block, attn_query_block=self.attn_query_block, row_wise=rw,
        )
        update = ops.project_linear(attended.flatten(1), weights[p + "wo.weight"], weights[p + "wo.qscale_weight"],
                                    native=native, row_wise=rw)
        return update, None if self.full_sequence else _AttentionState(k_codes, k_scales, kv_codes, kv_scales)

    def _run_dense(self, prefix: str, x, weights: dict[str, Any]):
        from . import nemochonk_ops as ops

        native, rw = self._native, self.row_wise
        h = ops.project_linear(x, weights[prefix + "w1.weight"], weights[prefix + "w1.qscale_weight"],
                               native=native, row_wise=rw)
        act = ops.clamped_relu2(h, self.cfg.clamp_scale, native=native, routed=False)
        return ops.project_linear(act, weights[prefix + "w2.weight"], weights[prefix + "w2.qscale_weight"],
                                  native=native, row_wise=rw)

    def _run_moe(self, base: str, shortcut, shared_x, weights: dict[str, Any], scored: int):
        from . import nemochonk_ops as ops

        torch = self.torch
        c, native, rw = self.cfg, self._native, self.row_wise
        router_logits = ops.project_linear(shortcut, weights[base + "gate.weight"], native=native,
                                           fp32_out=True, row_wise=rw)
        ids, route_w, ranking = ops.route_experts(
            router_logits, weights[base + "router_biases"],
            topk=c.num_experts_per_tok, routed_scale=c.routed_scale, bias_space=c.router_bias_space,
        )
        latent = ops.project_linear(shortcut, weights[base + "routed_expert_down_proj.weight"],
                                    native=native, row_wise=rw)
        outputs = latent.new_empty(len(latent), c.num_experts_per_tok, c.latent_dim)
        for expert in ids.unique().tolist():
            tok_idx, rank_idx = torch.where(ids == expert)
            ep = f"{base}experts.{expert}."
            h = ops.project_linear(latent[tok_idx], weights[ep + "w1.weight"], weights[ep + "w1.weight_scale"],
                                   native=native, row_wise=rw)
            act = ops.clamped_relu2(h, c.clamp_scale, native=native, routed=True)
            outputs[tok_idx, rank_idx] = ops.project_linear(
                act, weights[ep + "w2.weight"], weights[ep + "w2.weight_scale"], native=native, row_wise=rw
            )
        mixed = ops.round_act((outputs * route_w.unsqueeze(-1)).sum(dim=1), native=native)
        normed = ops.rms_norm(mixed, weights[base + "routed_expert_norm.weight"],
                              eps=c.norm_eps, native=native, round_unit=True)
        routed = ops.project_linear(normed, weights[base + "routed_expert_up_proj.weight"],
                                    native=native, row_wise=rw)
        shared = self._run_dense(base + "shared_experts.", shared_x, weights)
        decisions: tuple[stream.Route | None, ...] = ()
        if scored:
            sel_ids = ids[-scored:].tolist()
            sel_rank = ranking[-scored:].float().cpu().numpy()
            decisions = tuple(stream.route(tuple(row), score_row) for row, score_row in zip(sel_ids, sel_rank, strict=True))
        return routed + shared, decisions

    @contextmanager
    def layer(self, index: int):
        from . import nemochonk_ops as ops

        torch, c = self.torch, self.cfg
        op = c.pattern[index]
        base = f"layers.{index - 1 if op == 'E' else index}."
        branch = "attention" if op in ("M", "*") else "ffn"
        conn = f"{base}{branch}_connection."
        has_shortcut = op in ("M", "*") and index + 1 < len(c.pattern) and c.pattern[index + 1] == "E"
        weights = self._load_many(self._layer_tensor_names(index))

        def forward(block: stream.Block, hidden: np.ndarray, state: Any) -> stream.Step:
            if self.full_sequence and (state is not None or block.start != 0):
                raise ValueError("full-sequence NemoChonk mode requires start=0 and state=None")
            packed = torch.tensor(hidden, dtype=torch.float32, device=self.device)
            s_width = c.num_residuals * c.dim
            streams = packed[:, :s_width].view(len(block.ids), c.num_residuals, c.dim)
            shortcut_in = packed[:, s_width:]
            x = ops.wide_read_norm(streams, weights[conn + "reader.read_logit"], weights[f"{base}{branch}_norm.weight"],
                                   eps=c.norm_eps, native=self._native)
            shortcut_out = torch.zeros_like(shortcut_in)
            if has_shortcut:
                shortcut_out = ops.wide_read_norm(
                    streams, weights[base + "shortcut_moe_reader.read_logit"],
                    weights[base + "shortcut_moe_pre_norm.weight"], eps=c.norm_eps, native=self._native,
                )
            decisions: tuple[stream.Route | None, ...] = (None,) * block.scored
            next_state = None
            if op == "M":
                update, next_state = self._run_gdp(base, x, weights, state)
            elif op == "*":
                update, next_state = self._run_dsa(base, x, weights, state)
            elif op == "-":
                update = self._run_dense(base + "ffn.ffn.", x, weights)
            else:
                update, decisions = self._run_moe(base, shortcut_in, x, weights, block.scored)
            new_streams = ops.wide_write(
                streams, update, weights[conn + "writer.write_logit"],
                weights[conn + "writer.discount.retention_logit"], max_forget=c.max_forget, native=self._native,
            )
            out = torch.cat((new_streams.flatten(1), shortcut_out), dim=-1).float().cpu().numpy()
            return stream.Step(out, next_state, decisions)

        try:
            yield forward
        finally:
            weights.clear()

    def project(self, selected: np.ndarray) -> np.ndarray:
        from . import nemochonk_ops as ops

        torch, c = self.torch, self.cfg
        readout = self._load_many(["wide_residual_readout.read_logit", "norm.weight"])
        packed = torch.tensor(selected, dtype=torch.float32, device=self.device)
        streams = packed[:, :c.num_residuals * c.dim].view(len(selected), c.num_residuals, c.dim)
        # Keep readout per-row so single-token and batched prompts share identical arithmetic.
        mixed = [
            ops.wide_read_norm(
                row, readout["wide_residual_readout.read_logit"], readout["norm.weight"],
                eps=c.norm_eps, native=self._native,
            ).float().squeeze(0)
            for row in streams.split(1)
        ]
        logits = np.empty((len(selected), self.vocab_size), dtype=np.float32)
        for start in range(0, self.vocab_size, self.head_tile):
            tile = slice(start, min(start + self.head_tile, self.vocab_size))
            weight = self.store.get("output.weight", tile).to(device=self.device, dtype=torch.float32)
            logits[:, tile] = torch.stack([weight.mv(row) for row in mixed]).cpu().numpy()
        return logits


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)


def _atomic_write_stream(path: Path, source) -> str:
    """Stream source to path atomically in bounded chunks and return its SHA-256 hex digest."""
    source.seek(0)
    digest = hashlib.sha256()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := source.read(_COPY_CHUNK):
                digest.update(chunk)
                tmp.write(chunk)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    _fsync_dir(path.parent)
    return digest.hexdigest()


def _copy_verified_file(path: Path, target, expected_bytes: int, expected_sha: str) -> None:
    digest = hashlib.sha256()
    copied = 0
    with path.open("rb") as src:
        while chunk := src.read(_COPY_CHUNK):
            digest.update(chunk)
            target.write(chunk)
            copied += len(chunk)
    if copied != expected_bytes or digest.hexdigest() != expected_sha:
        raise ValueError("checkpoint hidden payload size or digest mismatch")


def _cases_digest(cases: tuple[stream.Case, ...]) -> str:
    payload = [
        {"case_id": c.case_id, "ids": list(c.ids), "prefix_len": c.prefix_len,
         "images": [(sp.start, sp.stop, schema.sha(sp.pixels)) for sp in c.images],
         "axes": None if c.axes is None else [list(xyz) for xyz in c.axes]}
        for c in cases
    ]
    return schema.sha(schema.canonical(payload))


def _serialize_routes(routes: list[list[stream.Route | None]]) -> bytes:
    encoded = [
        [None if r is None else {"experts": list(r.experts), "kth_id": r.kth_id, "next_id": r.next_id,
                                 "gap": r.gap, "visit": r.visit} for r in row]
        for row in routes
    ]
    return schema.canonical(encoded)


def _deserialize_routes(raw: bytes, num_rows: int, num_visits: int) -> list[list[stream.Route | None]]:
    data = schema.parse(raw, strict=True)
    if not isinstance(data, list) or len(data) != num_rows:
        raise ValueError("checkpoint routes row count differs")
    out: list[list[stream.Route | None]] = []
    for row in data:
        if not isinstance(row, list) or len(row) != num_visits:
            raise ValueError("checkpoint routes visit count differs")
        parsed_row: list[stream.Route | None] = []
        for item in row:
            if item is None:
                parsed_row.append(None)
                continue
            schema.keys(item, ("experts", "kth_id", "next_id", "gap", "visit"))
            experts = item["experts"]
            if (not isinstance(experts, list) or not experts or not all(type(e) is int and e >= 0 for e in experts)
                    or type(item["kth_id"]) is not int or type(item["next_id"]) is not int
                    or type(item["visit"]) is not int
                    or type(item["gap"]) not in (int, float) or not np.isfinite(item["gap"])):
                raise ValueError("invalid checkpoint route record")
            parsed_row.append(stream.Route(tuple(experts), item["kth_id"], item["next_id"], float(item["gap"]), item["visit"]))
        out.append(parsed_row)
    return out


_HIDDEN_SLOTS = ("hidden.0.f32", "hidden.1.f32")
_ROUTES_SLOTS = ("routes.0.json", "routes.1.json")


def _checkpoint_identity(model: NemoChonk, cases: tuple[stream.Case, ...], arm: str, block_size: int) -> str:
    return schema.sha(schema.canonical({
        "schema": 1, "arm": arm, "block_size": block_size, "model": model.config_digest(),
        "cases": _cases_digest(cases), "width": model.width, "vocab_size": model.vocab_size,
        "visits": list(model.visits),
    }))


def _load_checkpoint(ckpt: Path, identity: str, arm: str, total_tokens: int,
                     width: int, num_rows: int, num_visits: int, target):
    state_path = ckpt / "state.json"
    if state_path.is_symlink():
        raise ValueError("checkpoint state file cannot be a symlink")
    if not state_path.exists():
        return None
    if not state_path.is_file():
        raise ValueError("invalid checkpoint state file")
    state = schema.keys(
        schema.parse(schema.bounded(state_path), strict=True),
        ("schema", "identity_sha256", "arm", "completed_visit", "total_tokens", "width",
         "hidden_file", "routes_file", "hidden_sha256", "routes_sha256"),
    )
    if (state["schema"] != 1 or state["identity_sha256"] != identity or state["arm"] != arm
            or state["total_tokens"] != total_tokens or state["width"] != width):
        raise ValueError("checkpoint identity or geometry differs")
    completed = state["completed_visit"]
    if type(completed) is not int or not -1 <= completed < num_visits:
        raise ValueError("invalid checkpoint completed_visit")
    hidden_name, routes_name = state["hidden_file"], state["routes_file"]
    if (hidden_name not in _HIDDEN_SLOTS or routes_name not in _ROUTES_SLOTS
            or _HIDDEN_SLOTS.index(hidden_name) != _ROUTES_SLOTS.index(routes_name)):
        raise ValueError("invalid checkpoint slot filenames")
    slot = _HIDDEN_SLOTS.index(hidden_name)
    hidden_path, routes_path = ckpt / hidden_name, ckpt / routes_name
    if hidden_path.is_symlink() or not hidden_path.is_file() or routes_path.is_symlink() or not routes_path.is_file():
        raise ValueError("missing or invalid checkpoint files")
    expected_bytes = total_tokens * width * np.dtype(np.float32).itemsize
    if hidden_path.stat().st_size != expected_bytes:
        raise ValueError("checkpoint hidden buffer size differs")
    routes_raw = schema.bounded(routes_path, 64 * schema.MIB)
    if schema.sha(routes_raw) != state["routes_sha256"]:
        raise ValueError("checkpoint routes digest mismatch")
    routes = _deserialize_routes(routes_raw, num_rows, completed + 1)
    _copy_verified_file(hidden_path, target, expected_bytes, state["hidden_sha256"])
    return completed, routes, slot


def _save_checkpoint(ckpt: Path, identity: str, arm: str, completed: int,
                     total_tokens: int, width: int, source, routes: list[list[stream.Route | None]],
                     active_slot: int | None) -> int:
    slot = 0 if active_slot is None else (active_slot ^ 1)
    hidden_name, routes_name = _HIDDEN_SLOTS[slot], _ROUTES_SLOTS[slot]
    hidden_path, routes_path, state_path = ckpt / hidden_name, ckpt / routes_name, ckpt / "state.json"
    if hidden_path.is_symlink() or routes_path.is_symlink() or state_path.is_symlink():
        raise ValueError("checkpoint target file cannot be a symlink")
    hidden_sha = _atomic_write_stream(hidden_path, source)
    routes_bytes = _serialize_routes(routes)
    _atomic_write(routes_path, routes_bytes)
    state = {
        "schema": 1, "identity_sha256": identity, "arm": arm, "completed_visit": completed,
        "total_tokens": total_tokens, "width": width,
        "hidden_file": hidden_name, "routes_file": routes_name,
        "hidden_sha256": hidden_sha, "routes_sha256": schema.sha(routes_bytes),
    }
    _atomic_write(state_path, schema.canonical(state))
    # Unlink superseded generation payloads only after state.json is durable.
    old_slot = slot ^ 1
    for old_name in (_HIDDEN_SLOTS[old_slot], _ROUTES_SLOTS[old_slot]):
        old_path = ckpt / old_name
        if not old_path.is_symlink():
            old_path.unlink(missing_ok=True)
    _fsync_dir(ckpt)
    return slot


def _prepare_checkpoint_dir(checkpoint_dir: Path) -> Path:
    ckpt = Path(checkpoint_dir)
    if ckpt.is_symlink():
        raise ValueError("checkpoint directory cannot be a symlink")
    ckpt.mkdir(mode=0o700, parents=True, exist_ok=True)
    if ckpt.is_symlink() or not ckpt.is_dir():
        raise ValueError("invalid checkpoint directory")
    info = ckpt.stat()
    if info.st_uid != os.getuid() or (info.st_mode & 0o077):
        raise ValueError("checkpoint directory must be private (owner-only mode 0700)")
    return ckpt


def capture_resumable(
    model: NemoChonk,
    cases,
    *,
    arm: str = "native",
    checkpoint_dir: Path | None = None,
    block_size: int = stream.MAX_QUERIES,
    memory_bytes: int = stream.RESIDENT_BYTES,
    scratch: Path | None = None,
) -> stream.Capture:
    """Layer-outer capture with verified atomic layer checkpoints for preemption recovery."""
    if checkpoint_dir is None:
        return stream.capture(model, cases, arm=arm, block_size=block_size, memory_bytes=memory_bytes, scratch=scratch)
    cases = tuple(cases)
    if arm not in ("native", "fp32") or not stream._integer(block_size, 1) or block_size > stream.MAX_QUERIES:
        raise ValueError("invalid precision or query tile")
    if not stream._integer(memory_bytes, 1):
        raise ValueError("invalid memory budget")
    if not model.visits or not stream._integer(model.width, 1) or not stream._integer(model.vocab_size, 1):
        raise ValueError("invalid adapter dimensions")
    if not cases or len({c.case_id for c in cases}) != len(cases) or any(max(c.ids) >= model.vocab_size for c in cases):
        raise ValueError("invalid case queue or token ID outside vocabulary")
    ckpt = _prepare_checkpoint_dir(checkpoint_dir)
    keys = tuple(
        stream.Key(c.case_id, p, c.ids[p], stream.position_digest(p, c.axes))
        for c in cases for p in range(c.prefix_len, len(c.ids))
    )
    total_tokens = sum(len(c.ids) - 1 for c in cases)
    identity = _checkpoint_identity(model, cases, arm, block_size)
    byte_size = total_tokens * model.width * np.dtype(np.float32).itemsize
    spill_dir = ckpt if scratch is None else scratch
    make_store = lambda: stream.BytesIO() if 2 * byte_size <= memory_bytes else tempfile.TemporaryFile(dir=spill_dir)

    with model.execution(arm), make_store() as source, make_store() as target:
        loaded = _load_checkpoint(ckpt, identity, arm, total_tokens, model.width, len(keys), len(model.visits), source)
        if loaded is None:
            routes: list[list[stream.Route | None]] = [[] for _ in keys]
            stream._embed(model, cases, block_size, source)
            completed = -1
            active_slot = _save_checkpoint(ckpt, identity, arm, completed, total_tokens, model.width, source, routes, None)
        else:
            completed, routes, active_slot = loaded
        for visit_pos in range(completed + 1, len(model.visits)):
            stream._visit(model, model.visits[visit_pos], cases, block_size, source, target, routes)
            source, target = target, source
            active_slot = _save_checkpoint(
                ckpt, identity, arm, visit_pos, total_tokens, model.width, source, routes, active_slot
            )
        selected = stream._selected(source, cases, len(keys), model.width)
        logits = stream._matrix(model.project(selected), (len(keys), model.vocab_size))
    logits.flags.writeable = False
    return stream.Capture(keys, logits, tuple(map(tuple, routes)))


def route_metadata(capture: stream.Capture) -> tuple[dict[str, Any], ...]:
    """Extract ``kld_inputs.ROUTE_FIELDS`` metadata from the minimum-gap MoE boundary per row."""
    records = []
    for boundary in capture.boundaries:
        if boundary is None or boundary.visit is None:
            raise ValueError("missing MoE route boundary in NemoChonk capture")
        records.append({
            "route_gap": float(boundary.gap), "route_k": int(boundary.k),
            "route_ids": [int(boundary.kth_id), int(boundary.next_id)], "route_visit": int(boundary.visit),
        })
    return tuple(records)


def _verify_key_alignment(keys, capture: stream.Capture, vocab: int) -> None:
    if len(keys) != len(capture.keys) or capture.logits.shape != (len(keys), vocab):
        raise ValueError("capture shape or row count differs from keys")
    for row_key, cap_key in zip(keys, capture.keys, strict=True):
        if row_key.visible != cap_key.visible or row_key.label != cap_key.label:
            raise ValueError("row key visible length or label alignment mismatch")


def encode_kld_sequence(role: int, hashes, keys, logits: np.ndarray, *, vocab: int) -> bytes:
    """Serialize one 8-row KLDGT001 sequence block matching ``kld_rows.decode_sequence``."""
    from tools.qualification import kld_rows

    if len(keys) != 8 or keys[0].sequence != keys[-1].sequence:
        raise ValueError("expected exactly 8 rows from one sequence")
    arr = np.asarray(logits, dtype="<f4")
    if arr.shape != (8, vocab) or not np.isfinite(arr).all():
        raise ValueError("expected finite FP32 logits of shape (8, vocab)")
    blob = kld_rows._header(role, hashes, 8, vocab) + b"".join(kld_rows._records(keys, vocab)) + arr.tobytes()
    if len(blob) != kld_rows.byte_size(8, vocab):
        raise ValueError("serialized KLDGT001 block size mismatch")
    return blob


def write_kld_capture(path: Path, role: int, hashes, keys, capture: stream.Capture) -> None:
    """Write a complete KLDGT001 reference matrix after verifying row alignment."""
    from tools.qualification import kld_rows

    vocab = int(capture.logits.shape[1])
    _verify_key_alignment(keys, capture, vocab)
    kld_rows.write_rows(path, role, hashes, keys, capture.logits, vocab=vocab)


def write_kld_sequence_blocks(cache, keys, capture: stream.Capture) -> None:
    """Publish verified 8-row KLDGT001 blocks into a ``kld_capture.Cache``."""
    if len(keys) % 8 != 0:
        raise ValueError("sequence block export requires a multiple of 8 rows")
    _verify_key_alignment(keys, capture, cache.vocab)
    for start in range(0, len(keys), 8):
        part = keys[start:start + 8]
        blob = encode_kld_sequence(cache.role, cache.hashes, part, capture.logits[start:start + 8], vocab=cache.vocab)
        cache.save(part, blob)
