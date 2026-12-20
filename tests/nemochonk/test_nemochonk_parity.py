"""One synthetic input stream for the host and HIP parity drivers.

Run this file to write the fixture to stdout. Both executables read stdin.
"""
from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError as exc:
    if exc.name == "torch" and sys.argv[1:2] == ["--driver"]:
        sys.exit(77)  # CTest on hosts without the optional PyTorch reference.
    if exc.name != "torch" or __name__ == "__main__":
        raise
    raise unittest.SkipTest("The Nano parity driver needs PyTorch") from exc

if __package__:
    from . import gdp_wave
    from . import nemochonk_oracle as ref
else:
    import gdp_wave
    import nemochonk_oracle as ref


def fixture():
    rng = torch.Generator().manual_seed(955)
    out = io.BytesIO()

    def put(*tensors):
        for tensor in tensors:
            out.write(tensor.contiguous().view(torch.uint8).numpy().tobytes())

    def numbers(*shape):
        return ref.bf16(torch.randn(*shape, generator=rng) * 0.125)

    # Small output dimensions keep projection checks cheap at the native key width.
    x = numbers(3, 768)
    w = numbers(32, 768).bfloat16()
    scales = torch.full((32, 24), 2.0**-10)
    packed = torch.randint(256, (32, 384), dtype=torch.uint8, generator=rng)
    mx = torch.randint(119, 124, (32, 24), dtype=torch.uint8, generator=rng)
    put(x, w, scales, packed, mx, ref.linear(x, w), ref.linear(x, w, scales), ref.linear(x, packed, mx))

    # Causal history, all three updates, and two sequential state transitions.
    raw = numbers(2, 16896)
    taps = numbers(16896, 4).bfloat16()
    gate, decay, beta = numbers(2, 24, 64), numbers(2, 24), numbers(2, 24, 3)
    a_log, dt_bias = numbers(24).bfloat16(), numbers(24).bfloat16()
    gain = numbers(24, 64).bfloat16()
    conv, _ = ref.causal_conv(raw, taps.float(), raw.new_zeros(3, 16896))
    q, k, v = ref.bf16(conv).split([3072, 9216, 4608], -1)
    y, state = ref.gdp(q.view(2, 24, 128), k.view(2, 24, 3, 128), v.view(2, 24, 3, 64),
                       ref.log_decay(decay, a_log, dt_bias), beta.sigmoid(), raw.new_zeros(24, 64, 128))
    gated = ref.rms(ref.bf16(y) * F.silu(gate), gain.float())
    put(raw, taps, gate, decay, beta, a_log, dt_bias, gain, gated, state)

    # Test the BF16 draft cache and the grouped FP8 target cache independently.
    q, k, v = numbers(3, 16, 256), numbers(3, 256), numbers(3, 256)
    iq, ik, iw = numbers(3, 4, 128), numbers(3, 128), numbers(3, 4)
    indices = torch.arange(3).expand(3, -1).clone()
    indices[torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)] = -1

    def fp8(row):
        raw, scales = ref.fp8_cache(row)
        return raw.view(torch.float8_e4m3fn).float() * scales.repeat_interleave(128, -1)

    put(q, k, v, iq, ik, iw, ref.sparse_mqa(q, fp8(k), fp8(v), indices), ref.sparse_mqa(q, k, v, indices))
    # A general torch.sum and a wave32 tree can straddle a BF16 midpoint. Keep the
    # direct equation above and also check long sequences with specified rounding.
    for seed in range(5):
        put(*gdp_wave.sequence(seed, 20))
    return out.getvalue()


def test_cpp_against_torch(tmp_path):
    source = Path(__file__).with_name("parity.cc")
    driver = tmp_path / "parity"
    subprocess.run([*shlex.split(os.getenv("CXX", "c++")), "-std=c++20", "-O1", str(source), "-o", str(driver)],
                   check=True, timeout=120)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        data = fixture()
    finally:
        torch.set_num_threads(old)
    subprocess.run([str(driver)], input=data, check=True, timeout=45)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:2] == ["--driver"]:
        subprocess.run([sys.argv[2]], input=fixture(), check=True, timeout=45)
    else:
        sys.stdout.buffer.write(fixture())
