"""Hessian calibration and streaming EXL3 mul1 DSpark overlay publication."""
import json
import math
import os
import re
from contextlib import ExitStack, closing
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch

from training.mtp_tune import exl3_torch, taint

from . import replay
from .dspark_io import DTYPES, PublicWeights, _unique, digest, skeleton
from .dspark_lora import Routed
from .dspark_model import Linear
from .dspark_train import blocks
from .files import atomic, regular, reject_canary

OVERLAY = 'overlay.safetensors'
WIDTHS = {'routed': 2, 'main': 4, 'body': 6}
SAMPLES = 32
CALIBRATION_RECORDS = 16
MARKER = exl3_torch.MUL1 - (1 << 32)


def _plan(model):
    # DEEPSEEK_V41_DESIGN section 3: 1017 uses 2/4/6-bit mul1. In small
    # fixtures an unaligned dense projection has no EXL3 representation.
    plan = {}
    for name, layer in model.named_modules():
        if isinstance(layer, Routed):
            role = 'routed'
        elif isinstance(layer, Linear) and not (layer.in_features % 128 or layer.out_features % 128):
            role = 'main' if name == 'mtp.0.main_proj' else 'body'
        else:
            continue
        plan[name] = layer, WIDTHS[role]
    return plan


def _plain(name, plan):
    return '.experts.' not in name and name.rpartition('.')[0] not in plan


def _capture(samples, key, module, args):
    # Keep input rows, not one H x H Gram matrix for each of 1,152 weights.
    rows = args[0].detach().reshape(-1, args[0].size(-1))
    old = samples.get(key)
    count = 0 if old is None else len(old)
    if count < SAMPLES:
        new = rows[:SAMPLES - count].clone()
        samples[key] = new if old is None else torch.cat((old, new))


@torch.no_grad()
def _calibrate(trainer):
    model = trainer.model.eval()
    samples = {}
    with ExitStack() as hooks:
        for name, (module, _) in _plan(model).items():
            handle = module.register_forward_pre_hook(partial(_capture, samples, name))
            hooks.callback(handle.remove)
        order = trainer.order[:CALIBRATION_RECORDS]
        with closing(replay.examples(trainer.store, order, model)) as stream:
            for index, example in zip(order, stream, strict=True):
                trainer._verify(example)
                anchors, _ = next(blocks(example, model, trainer.schedule.seed + index, 0))
                example.project(model, anchors)
    return samples


def _cpu_quantize(w, samples, seed, bits):
    from tools.quantize_qwen4_mtp_exl3 import quantize_matrix_cpu

    encoded = quantize_matrix_cpu(w.cpu().numpy(), bits=bits, seed=seed)
    packed = {k: torch.from_numpy(v) for k, v in encoded.items()}
    if samples is not None:
        # Fit output scales under X'X + lambda I. A short trace can have
        # rank one: damp by one mean sample energy to constrain unseen axes.
        decoded = exl3_torch.dense(packed, device='cpu')
        fitted = samples @ decoded
        target = samples @ w
        damp = samples.square().sum(1).mean()
        energy = fitted.square().sum(0) + damp * decoded.square().sum(0)
        cross = (fitted * target).sum(0) + damp * (decoded * w).sum(0)
        scale = cross / energy.clamp_min(1e-20)
        packed['svh'] = (packed['svh'] * torch.where(energy > 1e-20, scale, 1)).half()
    return packed


@torch.no_grad()
def requantize(weight, samples, seed, *, bits=4, backend=None):
    w = weight.float().T.contiguous()
    if not torch.isfinite(w).all() or (samples is not None and not torch.isfinite(samples).all()):
        raise ValueError('Non-finite expert or calibration sample')
    if backend is None and w.device.type == 'cpu':
        return _cpu_quantize(w, samples, seed, bits)
    if backend is None:
        from training.mtp_tune.requant import quantize as backend
    # A never-routed expert has no observations. Use the isotropic prior,
    # not samples from a different expert or from the held-out partition.
    if samples is None:
        h, count = torch.eye(len(w), device=w.device), 1
    else:
        h, count = samples.T @ samples, len(samples)
    _, _, encoded = backend(w, h, count, bits, seed=seed)
    packed = {key: encoded[key].cpu().contiguous() for key in ('trellis', 'suh', 'svh')}
    packed['mul1'] = torch.tensor(MARKER, dtype=torch.int32)
    return packed


def _schema(g):
    if g.hidden % 128 or g.intermediate % 128:
        raise ValueError('EXL3 requires input and output widths divisible by 128')
    model = skeleton(g)
    plan = _plan(model)
    schema = {}
    for key, p in model.named_parameters():
        if _plain(key, plan):
            tag = 'F32' if '.hc_' in key or key.endswith('.attn_sink') else 'BF16'
            schema[key] = tag, tuple(p.shape)
    for name, (layer, bits) in plan.items():
        i, o = layer.in_features, layer.out_features
        schema[name + '.trellis'] = 'I16', (i // 16, o // 16, 16 * bits)
        schema[name + '.suh'] = 'F16', (i,)
        schema[name + '.svh'] = 'F16', (o,)
        schema[name + '.mul1'] = 'I32', ()
    return schema


def _header(schema):
    doc = {'__metadata__': taint.tag_meta({}, False)}
    end = 0
    for name, (tag, shape) in schema.items():
        start = end
        end += math.prod(shape) * DTYPES[tag].itemsize
        doc[name] = {'dtype': tag, 'shape': shape, 'data_offsets': [start, end]}
    data = json.dumps(doc, separators=(',', ':')).encode()
    data += b' ' * (-len(data) % 8)
    return len(data).to_bytes(8, 'little') + data


def _weights(model, samples, schema):
    plan = _plan(model)
    for name, p in model.named_parameters():
        if _plain(name, plan):
            yield name, p.to(dtype=DTYPES[schema[name][0]], device='cpu').contiguous()
    for seed, (name, (layer, bits)) in enumerate(plan.items()):
        weight = layer.effective() if isinstance(layer, Routed) else layer.weight
        packed = requantize(weight, samples.get(name), seed, bits=bits)
        for key in ('trellis', 'suh', 'svh', 'mul1'):
            yield name + '.' + key, packed[key]


def _write_overlay(stream, model, samples, schema):
    stream.write(_header(schema))
    for key, (name, tensor) in zip(schema, _weights(model, samples, schema), strict=True):
        tag, shape = schema[key]
        if (key != name or tensor.dtype != DTYPES[tag] or tuple(tensor.shape) != shape
                or not torch.isfinite(tensor).all() or (key.endswith('.mul1') and tensor.item() != MARKER)):
            raise ValueError('Invalid DSpark overlay tensor')
        stream.write(tensor.reshape(-1).view(torch.uint8).numpy())
    stream.flush()
    return digest(stream, stream.tell())


@torch.no_grad()
def export_overlay(trainer, directory):
    trainer._check()
    if trainer.steps != trainer.total or trainer.fingerprint is None:
        raise ValueError('Incomplete DSpark replay')
    model = trainer.model
    schema = _schema(model.geometry)
    samples = _calibrate(trainer)
    trainer._check()
    # Validate all destinations before publishing the payload. Replace the
    # manifest last so a reader can reject a torn generation by its digest.
    with ExitStack() as stack:
        manifest = stack.enter_context(atomic(directory / 'manifest.json'))
        sidecar = stack.enter_context(atomic(directory / (OVERLAY + '.sha256')))
        overlay = stack.enter_context(atomic(directory / OVERLAY))
        sha = _write_overlay(overlay, model, samples, schema)
        info = {
            'name': OVERLAY, 'sha256': sha, 'provenance': 'public', 'geometry': asdict(model.geometry),
            'steps': trainer.steps, 'dataset': trainer.run['dataset'], 'target': trainer.run['target'],
            'model_fingerprint': trainer.fingerprint.hex(), 'mode': model.mode, 'bits': WIDTHS,
            'calibrated': len(samples), 'tensors': len(schema),
        }
        _validate_manifest(info, model.geometry, sha, len(schema))
        data = json.dumps(info, sort_keys=True, allow_nan=False).encode() + b'\n'
        reject_canary(data)
        manifest.write(data)
        sidecar.write(sha.encode() + b'\n')
        for stream in (overlay, sidecar, manifest):
            stream.flush()
            os.fdatasync(stream.fileno())
        trainer._check()


def _validate_manifest(info, geometry, sha, count):
    if (not isinstance(info, dict) or taint.state_tainted(info) or 'canary' in info
            or info.get('name') != OVERLAY or info.get('mode') not in ('A', 'B')
            or type(info.get('steps')) is not int or info['steps'] < 1 or info.get('sha256') != sha
            or info.get('bits') != WIDTHS or info.get('tensors') != count
            or json.dumps(info.get('geometry'), sort_keys=True) != json.dumps(asdict(geometry), sort_keys=True)):
        raise ValueError('Invalid DSpark manifest')
    for key, length in (('dataset', 64), ('target', 64), ('model_fingerprint', 32)):
        value = info.get(key)
        if not isinstance(value, str) or len(value) != length or not re.fullmatch('[0-9a-f]+', value):
            raise ValueError('Invalid DSpark provenance')


def verify_overlay(directory, geometry):
    return open_overlay(directory, geometry).sha256


def open_overlay(directory, geometry):
    directory = Path(directory)
    with regular(directory / 'manifest.json') as stream:
        doc = stream.read(65537)
        reject_canary(doc)
        if len(doc) > 65536:
            raise ValueError('Oversized DSpark manifest')
        manifest = json.loads(doc, object_pairs_hook=_unique)
    with regular(directory / (OVERLAY + '.sha256')) as stream:
        sidecar = stream.read(66)
    source = PublicWeights(directory / OVERLAY)
    _validate_manifest(manifest, geometry, source.sha256, len(source.schema))
    if sidecar != source.sha256.encode() + b'\n' or source.schema != _schema(geometry):
        raise ValueError('Invalid DSpark overlay metadata, tensors or digest')
    for name in source.schema:
        tensor = source.tensor(name)
        if name.endswith('.mul1') and tensor.item() != MARKER:
            raise ValueError('Invalid EXL3 mul1 marker')
    return source
