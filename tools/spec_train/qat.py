"""Group-64 serving quantizers. NumPy references also run without PyTorch.

qwen4_dflash2_quant.h uses symmetric codes with an unsigned packing bias,
not a fitted zero point. The scale rounds to FP16 *before* FP32 inversion.
"""
import numpy as np

try:
    import torch
    from torch import nn
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    torch = None

GROUP = 64


def _limit(shape, bits):
    if bits not in (4, 8) or len(shape) != 2 or not shape[1] or shape[1] % GROUP:
        raise ValueError("Expected a Q4 or Q8 matrix with a multiple of 64 columns")
    return (1 << (bits - 1)) - 1


def quantize_numpy(source, bits):
    """GroupHost reference on FP32 values decoded from BF16, in row order."""
    limit = _limit(source.shape, bits)
    groups = np.asarray(source, dtype=np.float32).reshape(-1, GROUP)
    with np.errstate(over='ignore', invalid='ignore'):
        scales = (np.max(np.abs(groups), axis=1, keepdims=True) / np.float32(limit)).astype('<f2')
        valid = (scales > 0) & np.isfinite(scales)
        scales[~valid] = 0
        inv = np.divide(1, scales.astype('f4'), out=np.zeros_like(scales, 'f4'), where=valid)
        codes = np.where(valid, np.rint(groups * inv), 0)
    return np.clip(codes, -limit, limit).astype(np.int8), scales


def pack_numpy(codes, bits):
    """Exact host words: even indices in the low half, odd in the high half."""
    limit = _limit(codes.shape, bits)
    n = 32 // bits
    words = (codes.astype(np.int32) + limit + 1).astype('<u4').reshape(-1, n)
    values = np.concatenate((words[:, ::2], words[:, 1::2]), axis=1)
    packed = np.bitwise_or.reduce(values << (np.arange(n, dtype='<u4') * bits), axis=1)
    return packed.reshape(len(codes), -1)


if torch is not None:
    class _Quantize(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight, bits):
            limit = _limit(weight.shape, bits)
            groups = weight.bfloat16().float().reshape(-1, GROUP)
            scales = (groups.abs().amax(dim=1, keepdim=True) / limit).half().float()
            valid = (scales > 0) & scales.isfinite()
            inv = torch.where(valid, scales.reciprocal(), 0)
            codes = (groups * inv).round().clamp_(-limit, limit)
            # Adding a detached rounding error to the master can lose low bits
            # to cancellation. Return the exact dequantization in forward.
            return torch.where(valid, codes * scales, 0).reshape_as(weight)

        @staticmethod
        def backward(ctx, grad):
            return grad, None


    def fake_quant(weight, bits):
        return _Quantize.apply(weight, bits)


    class _Stage(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dtype):
            return x.to(dtype).float()

        @staticmethod
        def backward(ctx, grad):
            # A real half cast here would also round small gradients to zero.
            return grad, None


    class _Linear(nn.Linear):
        bits: int

        def __init__(self, inputs, outputs):
            _limit((outputs, inputs), self.bits)
            super().__init__(inputs, outputs, bias=False)

        def quantized(self):
            return fake_quant(self.weight, self.bits)

        def forward(self, x):
            weight = self.quantized()
            if self.bits == 4:
                weight = _Stage.apply(weight, torch.float16)
            return nn.functional.linear(_Stage.apply(x, torch.float16), weight)


    class Q4_64(_Linear):
        bits = 4


    class Q8_64(_Linear):
        bits = 8

        def context(self, x, prefill):
            # CommitContext chunks the prompt into 256 rows. A final chunk
            # of at most eight rows uses decode staging, as do later commits.
            tail = prefill % 256
            bulk = prefill - tail if tail <= 8 else prefill
            if not bulk:
                return self(x)
            weight = self.quantized()
            prefix = nn.functional.linear(_Stage.apply(x[:bulk], torch.bfloat16),
                                          _Stage.apply(weight, torch.bfloat16))
            if bulk == len(x):
                return prefix
            suffix = nn.functional.linear(_Stage.apply(x[bulk:], torch.float16), weight)
            return torch.cat((prefix, suffix))
