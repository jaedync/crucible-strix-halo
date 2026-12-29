"""Routed matrices: streamed LoRA masters or resident BF16 full-rank weights."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .model import bf
from .qat import fake_quant

RANK = 32
MAX_FRAME = 256 << 20


class Routed(nn.Linear):
    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, bias=False, dtype=torch.bfloat16)

    def adapt(self, source, name, device, generator):
        self.A = nn.Parameter(torch.empty(RANK, self.in_features, device=device))
        self.B = nn.Parameter(torch.zeros(self.out_features, RANK, device=device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=generator)
        self.scale = 1.0  # alpha = rank
        self.source = source
        self.key = name + '.weight'
        self.register_buffer('base', self.weight.detach() if source is None else None, persistent=False)
        self.register_parameter('weight', None)

    def effective(self):
        if self.weight is not None:
            return self.weight.float()
        base = self.base if self.source is None else self.source.tensor(self.key).to(self.A.device)
        return base.float() + self.scale * (self.B @ self.A)

    def _project(self, x):
        # Group-64 Q4 is the training proxy. Quantize the sum, never the two
        # factors separately. Export fits EXL3 to the unrounded sum.
        return bf(F.linear(x, fake_quant(self.effective(), 4)))

    def forward(self, x):
        # Saving a dequantized matrix per active projection would cost 51 GiB.
        if torch.is_grad_enabled():
            return checkpoint(self._project, x, use_reentrant=False, preserve_rng_state=False)
        return self._project(x)


def projections(model):
    return {key: m for key, m in model.named_modules() if isinstance(m, Routed)}


def configure(model, mode, *, seed=42):
    if mode not in ('A', 'B') or hasattr(model, 'mode'):
        raise ValueError('Invalid or repeated DSpark mode')
    model.mode = mode
    if mode == 'A':
        device = model.head.device
        generator = None if device.type == 'meta' else torch.Generator(device=device).manual_seed(seed)
        for name, layer in projections(model).items():
            layer.adapt(model.source, name, device, generator)
    elif model.source is not None:
        raise ValueError('Mode B requires resident routed weights')
    dense, routed = [], []
    for key, p in model.named_parameters():
        (routed if '.experts.' in key else dense).append(p)
    return dense, routed


def _scratch(g, dense):
    from .objective import MAX_ROWS
    from .replay import ALIGN

    rows = ALIGN * g.block
    # Peak live FP32 arrays with layer and expert recomputation. Include both
    # CE buffers even though the optimizer and CE phases are disjoint.
    main = 2 * MAX_FRAME * (1 + 6 / len(g.taps))
    streams = (g.layers + 5) * rows * g.hc_mult * g.hidden
    attention = rows * g.heads * (10 * g.head_dim + 4 * (g.window + g.block))
    expert = 12 * g.hidden * g.intermediate + 8 * rows * g.topk * g.intermediate
    logits = 2 * MAX_ROWS * g.vocab
    # One layer's staged weights, two largest-matrix work buffers, and
    # 256 MiB for indices, reductions, scalar state, and kernel workspace.
    staged = sum(p.numel() for p in dense) // g.layers + 2 * max(p.numel() for p in dense)
    return math.ceil(main) + 4 * (streams + attention + expert + logits + staged) + (256 << 20)


def memory_budget(g, mode):
    """Live tensor budget, excluding driver, allocator cache and the OS page cache.

    The CLI streams Mode A base weights. One update uses at most 128 anchors.
    Ten frame copies cover the four queued, two staged, current and conversion
    buffers. The scratch estimate assumes checkpointed layers and projections.
    """
    from .dspark_model import DSpark

    if mode not in ('A', 'B'):
        raise ValueError('Invalid DSpark mode')
    with torch.device('meta'):
        target = torch.empty(g.vocab, g.hidden)
        model = DSpark(g, target, target)
        dense, routed = configure(model, mode)
    n = sum(p.numel() for p in dense)
    r = sum(p.numel() for p in routed)
    # AdamW: master, gradient and two moments. Dense Adafactor has FP32
    # parameters and gradients plus row/column state (full state for vectors).
    common = {'target': g.vocab * g.hidden * 6, 'frames': 10 * MAX_FRAME, 'scratch': _scratch(g, dense)}
    if mode == 'A':
        return dict(**common, trainable=16 * (n + r))
    factors = sum(sum(p.shape) for p in dense)
    return dict(**common, trainable=8 * n + factors * 4, routed=2 * r,
                moments=4 * sum(sum(p.shape) for p in routed))
