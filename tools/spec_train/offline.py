"""Gate 1: evaluate exported serving weights on the trainer's held-out TSV2 split."""
import json
import math
import re
from contextlib import closing
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import torch
from torch import nn

from training.mtp_tune import exl3_torch

from . import artifacts, drafts, dspark_export, dspark_io, dspark_train, replay, train
from .dspark_model import DSPARK_CONFIG
from .files import regular
from .model import DFlash2, Geometry, bf

MIN_GAIN = Fraction(5, 100)
MIN_PROMPTS = 55
MAX_PROMPTS = 100


@dataclass(frozen=True)
class Export:
    family: str
    geometry: object
    manifest: dict
    source: dspark_io.PublicWeights

    @property
    def path(self):
        return self.source.path

    @property
    def sha256(self):
        return self.source.sha256

    def check(self):
        self.source.check()
        if drafts.read(self.path.parent / 'manifest.json') != self.manifest:
            raise ValueError('Changed draft manifest')
        if self.family == 'dspark':
            with regular(self.path.with_suffix('.safetensors.sha256')) as stream:
                if stream.read(66) != self.sha256.encode() + b'\n':
                    raise ValueError('Changed DSpark sidecar')


def _dflash(directory, info, g):
    expected = json.loads(json.dumps(asdict(g)))
    if info.get('dtype') != 'BF16' or any(info.get(k) != v for k, v in expected.items()):
        raise ValueError('Invalid DFlash2 manifest')
    with torch.device('meta'):
        target = torch.empty(g.vocab, g.hidden)
        model = DFlash2(g, target, target)
    schema = {k: ('BF16', tuple(v.shape)) for k, v in model.state_dict().items()}
    source = dspark_io.PublicWeights(directory / drafts.NAMES['dflash2'])
    if source.schema != schema:
        raise ValueError('Invalid DFlash2 tensors')
    for name in schema:
        source.tensor(name)  # Check finiteness before admitting even the initial version.
    return source


def inspect(directory, geometry=None):
    directory = Path(directory).absolute()
    info = drafts.read(directory / 'manifest.json')
    if (info.get('provenance') != 'public' or 'canary' in info
            or type(info.get('steps')) is not int or info['steps'] < 1):
        raise ValueError('Missing public draft provenance')
    for key, size in (('dataset', 64), ('target', 64), ('model_fingerprint', 32)):
        if not isinstance(info.get(key), str) or not re.fullmatch('[0-9a-f]{%d}' % size, info[key]):
            raise ValueError('Invalid draft provenance')
    if info.get('name') == drafts.NAMES['dspark']:
        family, g = 'dspark', geometry or DSPARK_CONFIG
        source = dspark_export.open_overlay(directory, g)
    elif info.get('name') == drafts.NAMES['dflash2']:
        family, g = 'dflash2', geometry or Geometry()
        source = _dflash(directory, info, g)
    else:
        raise ValueError('Unknown draft format')
    if source.sha256 != info.get('sha256'):
        raise ValueError('Draft digest mismatch')
    draft = Export(family, g, info, source)
    draft.check()
    return draft


class _EXL3(nn.Module):
    """Keep decoded FP16 inner matrices. FP32 dense experts alone exceed 50 GiB."""
    def __init__(self, source, name, device):
        super().__init__()
        prefix = name + '.'
        packed = source.tensor(prefix + 'trellis').to(device)
        self.inner = exl3_torch.inner(packed, 'mul1')
        self.suh = source.tensor(prefix + 'suh').to(device).float()
        self.svh = source.tensor(prefix + 'svh').to(device).float()
        self.h = exl3_torch.had128(device)

    def _rotate(self, x):
        return (x.reshape(-1, 128) @ self.h).view_as(x)

    def forward(self, x):
        # Do not apply Routed's training-only group-64 Q4 proxy to an EXL3 export.
        hidden = self._rotate(x * self.suh) @ self.inner.float()
        return bf(self._rotate(hidden) * self.svh)


def _dspark(draft, matrices, device):
    model = dspark_io.skeleton(draft.geometry)
    for name in dspark_export._plan(model):
        model.set_submodule(name, _EXL3(draft.source, name, device))
    for name, param in list(model.named_parameters()):
        parent, key = name.rsplit('.', 1)
        value = draft.source.tensor(name).to(device=device, dtype=param.dtype)
        setattr(model.get_submodule(parent), key, nn.Parameter(value, requires_grad=False))
    model.embedding = matrices[0].bfloat16()
    model.head = matrices[1].float()
    return model


def load(draft, target, device):
    source = dspark_io.PublicWeights(target)
    g = draft.geometry
    matrices = []
    for ds, qwen in [('embed.weight', 'model.embed_tokens.weight'), ('head.weight', 'lm_head.weight')]:
        key = ds if draft.family == 'dspark' and ds in source.schema else qwen
        dspark_io._validate(source, key, (g.vocab, g.hidden))
        matrices.append(source.tensor(key))
    if draft.family == 'dspark':
        model = _dspark(draft, matrices, device)
    else:
        model = DFlash2(g, *matrices, public=True)
        model.load_state_dict({k: draft.source.tensor(k) for k in draft.source.schema}, strict=True)
    if artifacts.target_digest(model) != draft.manifest['target']:
        raise ValueError('Replay target does not match the export')
    return model.to(device).eval()


@torch.no_grad()
def score(draft, target, store, indices, device):
    model = load(draft, target, device)
    acceptance = dspark_train.acceptance if draft.family == 'dspark' else replay.acceptance
    total = count = 0
    with closing(replay.examples(store, indices, model)) as stream:
        for example in stream:
            if example.fingerprint.hex() != draft.manifest['model_fingerprint']:
                raise ValueError('Wrong held-out model fingerprint')
            if not torch.isfinite(example.taps).all():
                raise ValueError('Non-finite replay taps')
            tokens, anchors = acceptance(model, example, 42)
            total += tokens
            count += anchors
    if not count:
        raise ValueError('Empty held-out partition')
    draft.check()
    return Fraction(total, count)


def check_gain(active, candidate):
    if (any(type(v) not in (int, float, Fraction) or not math.isfinite(v) or v < 1 for v in (active, candidate))
            or Fraction(str(candidate)) - Fraction(str(active)) < MIN_GAIN):
        raise ValueError('Gate 1: need a finite held-out AL gain of at least 0.05')


def screen(active, candidate, store, target, device):
    if candidate.manifest['dataset'] != store.identity:
        raise ValueError('Candidate training dataset differs from replay')
    if (active.family != candidate.family or active.geometry != candidate.geometry
            or any(active.manifest[k] != candidate.manifest[k] for k in ('model_fingerprint', 'target'))):
        raise ValueError('Incompatible draft or target')
    snapshot = store.snapshot()
    _, held = train.partitions(store)
    # Sample distinct prompts, not repeated completions of the same prompt.
    selected = {}
    eligible = set(held)
    for index, trace in enumerate(store.iter_traces()):
        if index in eligible and trace.prompt:
            selected.setdefault(trace.prompt_hash64, index)
            if len(selected) == MAX_PROMPTS:
                break
    if len(selected) < MIN_PROMPTS:
        raise ValueError('Need at least 55 distinct held-out prompts')
    old = score(active, target, store, held, device)
    new = score(candidate, target, store, held, device)
    if store.snapshot() != snapshot:
        raise ValueError('Changed replay dataset')
    check_gain(old, new)
    return dict(active=float(old), candidate=float(new)), list(selected.values())
