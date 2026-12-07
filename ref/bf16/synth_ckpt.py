"""Write random BF16 weights with the real shapes for some layers, to time the run before the files arrive.

  python -m bf16.synth_ckpt CONFIG_JSON OUT_DIR 10 11

The shapes come from the official modules (meta device), so the timing uses the real matrix sizes. The values
are random; a timing run says nothing about accuracy. Big tensors are written in slices of dim 0, so memory
stays near one expert.
"""
import json
import os
import struct
import sys

import numpy as np
import torch
from transformers.models.qwen4_exp import modeling_qwen4_exp as M

from . import model as Mo


def _bf16_bits(x):
    return (torch.from_numpy(x.astype(np.float32)).to(torch.bfloat16).view(torch.int16).numpy())


def _values(name, shape, rng):
    if name.endswith("A_log"):
        return np.log(rng.uniform(1, 16, shape))
    if name.endswith("dt_bias"):
        return np.ones(shape)
    if len(shape) == 1:
        return rng.normal(0, 0.1, shape)
    return rng.normal(0, 0.02, shape)


def write_layer(cfg, index, path, seed=0):
    with torch.device("meta"):
        layer = M.Qwen4ExpTextDecoderLayer(cfg, index)
    prefix = f"{Mo.PREFIX}layers.{index}."
    items = [(n, tuple(p.shape)) for n, p in layer.named_parameters() if n != Mo.NGRAM_TABLE]
    header, offset = {}, 0
    for n, shape in items:
        size = int(np.prod(shape)) * 2
        header[prefix + n] = dict(dtype="BF16", shape=list(shape), data_offsets=[offset, offset + size])
        offset += size
    blob = json.dumps(header).encode()
    blob += b" " * (-len(blob) % 8)
    rng = np.random.default_rng(seed + index)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob)
        for n, shape in items:
            if len(shape) == 3:  # fused experts: one expert at a time
                for _ in range(shape[0]):
                    f.write(_bf16_bits(_values(n, shape[1:], rng)).tobytes())
            else:
                f.write(_bf16_bits(_values(n, shape, rng)).tobytes())
    return {k: os.path.basename(path) for k in header}


def main(argv=None):
    argv = argv or sys.argv[1:]
    config, out, layers = argv[0], argv[1], [int(v) for v in argv[2:]]
    os.makedirs(out, exist_ok=True)
    cfg = Mo.text_config(json.load(open(config)))
    weight_map = {}
    for i in layers:
        weight_map.update(write_layer(cfg, i, os.path.join(out, f"synthetic-layer{i:02d}.safetensors")))
    json.dump(dict(metadata={}, weight_map=weight_map), open(os.path.join(out, "model.safetensors.index.json"), "w"))
    json.dump(json.load(open(config)), open(os.path.join(out, "config.json"), "w"))


if __name__ == "__main__":
    main()
