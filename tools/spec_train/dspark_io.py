"""Bounded, public-only safetensors input for DSpark replay and overlay validation."""
import errno
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch import nn

from tools.leak_canary import CANARY_BYTES
from training.mtp_tune import taint

from . import artifacts
from .dspark_model import DSpark
from .files import regular, reject_canary

DTYPES = {'BF16': torch.bfloat16, 'F32': torch.float32, 'F16': torch.float16,
          'I16': torch.int16, 'I32': torch.int32}
MAX_FILE = 64 << 30


def read_exact(stream, size):
    if type(size) is not int or not 0 <= size <= MAX_FILE:
        raise ValueError('Invalid read size')
    data = bytearray()
    while len(data) < size:
        part = stream.read(min(size - len(data), 4 << 20))
        if not part:
            raise ValueError('Truncated weight file')
        data.extend(part)
    return data


def _stamp(stream):
    st = os.fstat(stream.fileno())
    return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size


def _discard(stream, start, size):
    # Clean file pages also count against the training cgroup's UMA limit.
    try:
        os.posix_fadvise(stream.fileno(), start, size, os.POSIX_FADV_DONTNEED)
    except OSError as error:
        if error.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
            raise


def digest(stream, size, *, discard=False):
    stream.seek(0)
    sha = hashlib.sha256()
    tail = b''
    while size:
        data = read_exact(stream, min(size, 4 << 20))
        reject_canary(tail + data)
        sha.update(data)
        if discard:
            _discard(stream, stream.tell() - len(data), len(data))
        tail = data[1 - len(CANARY_BYTES):]
        size -= len(data)
    if stream.read(1):
        raise ValueError('Changed weight file')
    return sha.hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate safetensors key')
    return obj


def _parse(stream, size):
    length = int.from_bytes(read_exact(stream, 8), 'little')
    if not 0 < length <= min(size - 8, artifacts.MAX_HEADER):
        raise ValueError('Invalid header length')
    doc = json.loads(read_exact(stream, length), object_pairs_hook=_unique)
    meta = doc.pop('__metadata__', None) if isinstance(doc, dict) else None
    if (not isinstance(meta, dict) or taint.META_KEY in meta or meta.get(taint.PUBLIC_META_KEY) != 'public'
            or any(not isinstance(value, str) for value in meta.values())):
        raise ValueError('Tainted or unknown weight provenance')
    offsets, schema = {}, {}
    for name, entry in doc.items():
        if not isinstance(entry, dict) or set(entry) != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError('Invalid tensor entry')
        tag, shape, span = entry['dtype'], entry['shape'], entry['data_offsets']
        if (not isinstance(tag, str) or tag not in DTYPES or not isinstance(shape, list)
                or any(type(i) is not int or i <= 0 for i in shape) or not isinstance(span, list)
                or len(span) != 2 or any(type(i) is not int for i in span)
                or span[1] - span[0] != math.prod(shape) * DTYPES[tag].itemsize):
            raise ValueError('Invalid tensor shape, dtype or length')
        schema[name] = tag, tuple(shape)
        offsets[name] = tuple(span)
    end = 0
    for start, stop in sorted(offsets.values()):
        if start != end:
            raise ValueError('Invalid tensor offsets')
        end = stop
    if 8 + length + end != size:
        raise ValueError('Invalid weight file length')
    return schema, offsets, length + 8


class PublicWeights:
    def __init__(self, path):
        self.path = Path(path)
        with regular(self.path) as stream:
            self.stamp = _stamp(stream)
            size = self.stamp[-1]
            if size > MAX_FILE:
                raise ValueError('Oversized weight file')
            self.schema, self.offsets, self.start = _parse(stream, size)
            self.sha256 = digest(stream, size, discard=True)
            self._verify(stream)

    def _verify(self, stream):
        if _stamp(stream) != self.stamp:
            raise ValueError('Changed DSpark weight source')

    def check(self):
        with regular(self.path) as stream:
            self._verify(stream)

    def tensor(self, key):
        tag, shape = self.schema[key]
        start, stop = self.offsets[key]
        with regular(self.path) as stream:
            self._verify(stream)
            stream.seek(self.start + start)
            data = read_exact(stream, stop - start)
            self._verify(stream)
            _discard(stream, self.start + start, stop - start)
        reject_canary(data)
        tensor = torch.frombuffer(data, dtype=DTYPES[tag]).view(shape)
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError('Non-finite DSpark tensor')
        return tensor


def skeleton(g):
    with torch.device('meta'):
        target = torch.empty(g.vocab, g.hidden)
        return DSpark(g, target, target)


def _split_wo_a(source, g):
    # Dense 1214 packs concatenate the groups along the output axis. Expose
    # byte ranges so each group loads independently, as with a sliced pack.
    width = g.heads * g.head_dim // g.groups
    for index in range(g.layers):
        prefix = f'mtp.{index}.attn.wo_a.'
        name = prefix + 'weight'
        if name not in source.schema:
            continue
        if any(key.startswith(prefix + 'slice.') for key in source.schema):
            raise ValueError('Ambiguous DSpark wo_a layout')
        _validate(source, name, (g.groups * g.o_rank, width))
        tag, _ = source.schema.pop(name)
        start, end = source.offsets.pop(name)
        stride = (end - start) // g.groups
        for group in range(g.groups):
            key = f'{prefix}slice.{group}.weight'
            source.schema[key] = tag, (g.o_rank, width)
            source.offsets[key] = (start + group * stride, start + (group + 1) * stride)


def _canonical_names(source):
    # 1214 renamed both Markov matrices. Do not silently choose one copy
    # when a checkpoint contains both names for the same weight.
    names = {}
    for key in source.schema:
        name = (key.replace('.markov_head.embed.', '.markov_head.markov_w1.')
                .replace('.markov_head.head.', '.markov_head.markov_w2.')
                .replace('.gate.e_score_correction_bias', '.gate.bias'))
        if name in names:
            raise ValueError('Ambiguous DSpark tensor aliases')
        names[name] = key
    return names


def load_model(g, draft, target, mode, device):
    if mode not in ('A', 'B'):
        raise ValueError('Invalid DSpark mode')
    source = PublicWeights(draft)
    model = skeleton(g)
    _split_wo_a(source, g)
    names = _canonical_names(source)
    if set(names) != set(model.state_dict()):
        raise ValueError('DSpark draft keys do not match')
    target_weights = PublicWeights(target)
    for name, primary, alt, dtype in (('embedding', 'embed.weight', 'model.embed_tokens.weight', torch.bfloat16),
                                      ('head', 'head.weight', 'lm_head.weight', torch.float32)):
        key = primary if primary in target_weights.schema else alt
        _validate(target_weights, key, (g.vocab, g.hidden))
        setattr(model, name, target_weights.tensor(key).to(device=device, dtype=dtype))
    # Materialize only one weight at a time. Mode A replaces the meta expert
    # parameters with adapters before the first model.to() or forward call.
    for name, param in list(model.named_parameters()):
        _validate(source, names[name], param.shape)
        if mode == 'A' and '.experts.' in name:
            continue
        parent, key = name.rsplit('.', 1)
        tensor = source.tensor(names[name]).to(device=device, dtype=param.dtype)
        setattr(model.get_submodule(parent), key, nn.Parameter(tensor))
    model.source = source if mode == 'A' else None
    model.public = True
    return model


def _validate(source, name, shape):
    tag, found = source.schema.get(name, (None, None))
    if tag not in ('BF16', 'F16', 'F32') or found != shape:
        raise ValueError('Invalid DSpark weight shape or dtype')
