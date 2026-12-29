"""Fail-closed provenance for model inputs, training state and BF16 exports."""
import hashlib
import json
from dataclasses import asdict

import torch

from training.mtp_tune import taint

from .files import atomic, exact, regular, reject_canary, scan

MAX_STATE = 8 << 30
MAX_HEADER = 64 << 20


def load_weights(path):
    from safetensors.torch import load

    with regular(path) as stream:
        size = scan(stream, MAX_STATE)
        length = int.from_bytes(exact(stream, 8), 'little')
        if not 0 < length <= min(size - 8, MAX_HEADER):
            raise ValueError("Invalid safetensors header size")
        header = json.loads(exact(stream, length))
        meta = header.get('__metadata__') if isinstance(header, dict) else None
        if not isinstance(meta, dict) or taint.META_KEY in meta or meta.get(taint.PUBLIC_META_KEY) != 'public':
            raise ValueError("Tainted or unknown weight provenance")
        stream.seek(0)
        data = exact(stream, size)
    reject_canary(data)
    return load(data)


def target_digest(model):
    digest = hashlib.sha256()
    for tensor in (model.embedding, model.head):
        digest.update(tensor.cpu().contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def save_checkpoint(path, state):
    with atomic(path) as stream:
        torch.save(taint.tag_checkpoint(state, False), stream)


def load_checkpoint(path, *, limit=MAX_STATE):
    with regular(path) as stream:
        size = scan(stream, limit)
        if size > MAX_STATE:
            # Map the verified descriptor, not a second lookup of the path. A
            # full-rank DSpark checkpoint exceeds the resident copy budget.
            state = torch.load(f'/proc/self/fd/{stream.fileno()}', weights_only=True,
                               map_location='cpu', mmap=True)
        else:
            state = torch.load(stream, weights_only=True, map_location='cpu')
    if not isinstance(state, dict) or taint.state_tainted(state):
        raise ValueError("Refuse tainted checkpoint")
    return state


def export_weights(model, directory, **metadata):
    from safetensors.torch import save

    if model.public is not True:
        raise ValueError("Refuse tainted export")
    weights = {k: v.detach().bfloat16().cpu().contiguous() for k, v in model.state_dict().items()}
    if any(not torch.isfinite(weight).all() for weight in weights.values()):
        raise ValueError("Refuse non-finite export")
    data = save(weights, metadata=taint.tag_meta({}, False))
    reject_canary(data)
    manifest = dict(metadata, **asdict(model.geometry), sha256=hashlib.sha256(data).hexdigest(),
                    provenance='public', dtype='BF16', name='model.safetensors')
    doc = json.dumps(manifest, sort_keys=True, allow_nan=False).encode() + b'\n'
    reject_canary(doc)
    with atomic(directory / 'model.safetensors') as stream:
        stream.write(data)
    with atomic(directory / 'manifest.json') as stream:
        stream.write(doc)
