"""Qwen4-MoE adapter for an already verified, local official BF16 snapshot.

Only the optional producer needs PyTorch, safetensors and Transformers. This
module never fetches a model, runs snapshot code or loads a candidate. The
caller must pin the snapshot and upstream versions and check prefix parity.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
import json
import os
from pathlib import Path
import re

import numpy as np

from .stream import Step, coordinates, route


_TEXT = "model.language_model."
_PLE = 1  # Zero-based; the upstream configuration uses one-based layer IDs.
_NGRAM = f"{_TEXT}layers.{_PLE}.ple.ple_embedding.ngram_embedding."
_HEAD = "lm_head.weight"
_IMAGE_PAD = 248056  # Expanded Qwen4 image placeholder, not either wrapper token.
_JSON_LIMIT = 16 * 1024**2  # Metadata only, never checkpoint payloads.


def _unique(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate snapshot metadata key")
    return result


def _local(root, name):
    if not isinstance(name, str) or Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("invalid snapshot file name")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("snapshot file outside local root")
    return path


def _metadata(root, name):
    with _local(root, name).open("rb") as source:
        data = source.read(_JSON_LIMIT + 1)
    if len(data) > _JSON_LIMIT:
        raise ValueError("oversized snapshot metadata")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique)


class Shards:
    """Read individual tensors or bounded slices. No persistent shard mappings."""

    def __init__(self, root: Path):
        self.root = root.resolve(strict=True)
        self.files = _metadata(self.root, "model.safetensors.index.json")["weight_map"]
        if not isinstance(self.files, dict) or not self.files:
            raise ValueError("empty snapshot index")

    def _open(self, name):
        from safetensors import safe_open

        path = _local(self.root, self.files[name])
        return safe_open(path, framework="pt", device="cpu")

    def shape(self, name):
        with self._open(name) as source:
            return tuple(source.get_slice(name).get_shape())

    def get(self, name, selection=None):
        with self._open(name) as source:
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


def route_scores(gate, args, output):
    """The Qwen4 gate returns raw logits, renormalized top-k weights and selected IDs."""
    import torch
    return torch.nn.functional.softmax(output[0], dim=-1, dtype=torch.float32)


class Qwen4:
    """Use the upstream causal decoder, rotary, PLE hash/convolution and final mixer.

    The only PLE substitution is the backing embedding lookup. The optional
    image_encoder(span, dtype) must run an independent pinned tower and return
    one [span length, hidden_size] tensor. Missing vision support fails closed.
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
        return cls(model.text_config, store, image_token_id=model.image_token_id, **options)

    def __init__(self, config, store: Shards, *, upstream=None, device="cpu",
                 head_tile=4096, image_encoder=None, image_token_id=None, route_scores=route_scores):
        import torch
        if upstream is None:
            from transformers.models.qwen4_moe import modeling_qwen4_moe as upstream
        self.torch, self.upstream, self.store = torch, upstream, store
        self.device = torch.device(device)
        self.image_encoder = image_encoder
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
        try:
            torch.use_deterministic_algorithms(True)
            with torch.inference_mode(), torch.autocast(self.device.type, enabled=False), self.device:
                yield
        finally:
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

    def embedding(self, images):
        torch = self.torch
        if images and self.image_encoder is None:
            raise ValueError("missing pinned image encoder")
        encoded = []
        for image in images:
            patches = self.image_encoder(image, self.dtype)
            if patches.shape != (image.stop - image.start, self.cfg.hidden_size) or patches.dtype != self.dtype:
                raise ValueError("image expansion does not match the input span")
            encoded.append((image, patches.to(self.device)))

        def embed(block):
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
        with torch.device("meta"):
            layer = self.upstream.Qwen4MoeTextDecoderLayer(self.cfg, index)
        if (layer.ple is not None) != (index == _PLE):
            raise ValueError("incorrect upstream PLE placement")
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = self._lookup()
        self._load(layer, f"{_TEXT}layers.{index}.")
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
        try:
            yield forward
        finally:
            hook.remove()

    def project(self, selected):
        torch = self.torch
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
