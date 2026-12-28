"""CPU Qwen4-MoE adapter for an already verified, local official BF16 snapshot.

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

from .stream import Block, Step, coordinates, route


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


class Qwen4:
    """Use upstream decoder, rotary, cache, PLE hash/convolution and final mixer.

    route_scores(gate, args, output) must return the upstream post-bias ranking
    tensor, before top-k and excluding shared experts. A pinned upstream binding
    must supply it. Neither raw logits nor normalized top-k weights suffice.

    The only PLE substitution is the backing embedding lookup. The optional
    image_encoder(span, dtype) must run an independent pinned tower and return
    one [span length, hidden_size] tensor. Missing vision support fails closed.
    """

    @classmethod
    def from_snapshot(cls, root: Path, **options):
        from transformers import Qwen4MoeConfig

        store = Shards(root)
        config = _metadata(store.root, "config.json")
        if config.get("model_type") != "qwen4_moe":
            raise ValueError("not a Qwen4 MoE snapshot")
        return cls(Qwen4MoeConfig(**config).text_config, store, **options)

    def __init__(self, config, store: Shards, *, upstream=None, cache_factory=None,
                 head_tile=4096, image_encoder=None, route_scores=None):
        import torch
        if upstream is None:
            from transformers.models.qwen4_moe import modeling_qwen4_moe as upstream
        if cache_factory is None:
            from transformers.cache_utils import DynamicCache
            cache_factory = lambda cfg: DynamicCache(config=cfg)

        self.torch, self.upstream, self.store = torch, upstream, store
        self.cache_factory, self.image_encoder = cache_factory, image_encoder
        self.route_scores = route_scores
        self.cfg = copy(config)
        self.cfg._attn_implementation = "eager"
        self.cfg._experts_implementation = "eager"
        self.width = config.hidden_size * config.hc_count
        self.vocab_size = config.vocab_size
        self.image_token_id = getattr(config, "image_token_id", _IMAGE_PAD)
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
            with torch.inference_mode(), torch.autocast("cpu", enabled=False), torch.device("cpu"):
                yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def _tensor(self, name, selection=None, *, integer=None):
        tensor = self.store.get(name, selection)
        if integer is not None:
            if tensor.dtype != integer:
                raise ValueError("incorrect integer buffer type")
            return tensor  # Keep integer hash parameters exact.
        if tensor.dtype != self.torch.bfloat16:
            raise ValueError("expected official BF16 tensor")
        return tensor.to(self.dtype)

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
            encoded.append((image, patches))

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
            return x.repeat(1, self.cfg.hc_count).float().numpy()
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

    def _mask(self, block, positions):
        torch = self.torch
        future = torch.arange(block.stop)[None, :] > positions[:, None]
        tile = torch.zeros(future.shape, dtype=self.dtype)
        tile.masked_fill_(future, torch.finfo(self.dtype).min)
        return tile[None, None]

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
        rotary = self.upstream.Qwen4MoeTextRotaryEmbedding(config=self.cfg).eval()
        traces = []

        def record_gate(module, args, output):
            # Observe the real gate decision. Never infer routes from output logits.
            _, _, selected = output
            k = self.cfg.num_experts_per_tok
            scores = self.route_scores(module, args, output)
            if selected.shape[-1] != k or scores.shape != (*selected.shape[:-1], self.cfg.num_experts):
                raise ValueError("unexpected upstream route width")
            ids = tuple(selected.reshape(-1, k)[-1].tolist())
            ranking = scores.reshape(-1, self.cfg.num_experts)[-1].double().numpy()
            traces.append(route(ids, ranking))

        def apply(block, hidden, cache):
            positions = torch.arange(block.start, block.stop)
            axes = torch.tensor(coordinates(block.start, block.stop, block.axes), dtype=torch.long).T
            x = torch.tensor(hidden, dtype=self.dtype)[None]
            mask = None if layer.layer_type == "linear_attention" else self._mask(block, positions)
            output = layer(hidden_states=x, input_ids=torch.tensor([block.ids]),
                           position_ids=positions[None], position_embeddings=rotary(x, axes[:, None]),
                           attention_mask=mask, past_key_values=cache)
            if len(traces) != 1:
                raise ValueError("missing or duplicate upstream gate decision")
            result = output[0] if isinstance(output, tuple) else output
            if result.shape != x.shape or result.dtype != self.dtype:
                raise ValueError("incorrect decoder output shape or precision")
            return Step(result[0].float().numpy(), cache, traces.pop())

        def forward(block, hidden, cache):
            if cache is None:
                cache = self.cache_factory(self.cfg)
                if cache is None:
                    raise ValueError("missing upstream causal cache")
            # A multi-token Gated DeltaNet prefill can initialize rather than
            # update its convolution. Use the recurrent path after the cold tile.
            if not block.start or layer.layer_type != "linear_attention" or len(block.ids) == 1:
                return apply(block, hidden, cache)
            rows = np.empty_like(hidden)
            for i, token in enumerate(block.ids):
                axes = None if block.axes is None else (block.axes[i],)
                single = Block(block.start + i, (token,), axes)
                step = apply(single, hidden[i:i + 1], cache)
                rows[i] = step.hidden[0]
            return Step(rows, cache, step.route)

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
        mixed = mixer(torch.tensor(selected, dtype=self.dtype)).float()
        logits = np.empty((len(selected), self.vocab_size), dtype=np.float32)
        for start in range(0, self.vocab_size, self.head_tile):
            tile = slice(start, min(start + self.head_tile, self.vocab_size))
            # Widen BOTH operands before multiplication, never the rounded product.
            weight = self._tensor(_HEAD, tile).float()
            logits[:, tile] = torch.nn.functional.linear(mixed, weight).numpy()
        return logits
