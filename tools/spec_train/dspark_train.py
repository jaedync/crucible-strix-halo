"""Replay public DSpark taps and export a self-contained EXL3 expert overlay.

python -m tools.spec_train.dspark_train --store STORE --draft mtp.safetensors \
    --target target.safetensors --output DIR [--mode B] [--resume] [--evaluate]

Supply public dense mtp.* tensors, embed.weight and head.weight. Keep Mode A's
base file available throughout replay. CUDA export uses exllamav3; the CPU
reference uses the repository mul1 encoder with Hessian scale fitting.
"""
import argparse
import hashlib
import math
from bisect import bisect_right
from contextlib import closing
from pathlib import Path

import torch
from torch.nn import functional as F

from . import artifacts, replay, train
from .adafactor import Factored, FixedAdafactor
from .dspark_io import load_model
from .dspark_lora import MAX_FRAME, configure, projections
from .dspark_model import DSPARK_CONFIG
from .model import bf
from .objective import MAX_ROWS, chunked_ce
from .segment import Store

DEFAULT_SCHEDULE = train.Schedule()


def _base_digest(model):
    if model.source is not None:
        return model.source.sha256
    h = hashlib.sha256()
    for layer in projections(model).values():
        h.update(layer.base.cpu().contiguous().view(torch.uint8).numpy())
    return h.hexdigest()


def blocks(example, model, seed, epoch):
    # Unlike DFlash, the seed slot predicts a token too. The extra position
    # belongs to the label window only. Never route a padded anchor.
    for anchors, valid, _ in replay.batches(example, model.geometry.block + 1, seed=seed, epoch=epoch):
        yield anchors[:len(valid)], valid


@torch.no_grad()
def _correct(hidden, head, pair, code, labels):
    correct = []
    for first in range(0, len(hidden), MAX_ROWS):
        rows = slice(first, first + MAX_ROWS)
        scores = F.linear(hidden[rows], head).addmm_(pair[rows], code.T)
        correct.append(scores.argmax(1) == labels[rows])
    return torch.cat(correct).float()


def block_loss(model, example, anchors, valid):
    pre, hidden = example.project(model, anchors)
    row, slot = torch.where(valid)
    previous = anchors[row] + slot
    labels = example.ids[previous + 1]
    pair, confidence = model.condition(pre[valid], example.ids[previous])
    code = bf(model.mtp[-1].markov_head.markov_w2.weight)
    active = hidden[valid]
    correct = _correct(active, model.head, pair, code, labels)
    ce = chunked_ce(active, model.head, labels, pair, code)
    # Confidence is auxiliary: keep its changing binary labels from dominating CE.
    return ce + 0.1 * F.binary_cross_entropy_with_logits(confidence, correct)


@torch.no_grad()
def acceptance(model, example, seed):
    total = count = 0
    for anchors, valid in blocks(example, model, seed, 0):
        pre, norm = example.project(model, anchors)
        pred, _ = model.walk(pre, norm, example.ids[anchors])
        target = torch.zeros_like(pred)
        row, slot = torch.where(valid)
        target[row, slot] = example.ids[anchors[row] + slot + 1]
        total += int((valid & (pred == target)).cumprod(1).sum()) + len(anchors)
        count += len(anchors)
    return total, count


def _offsets(store, order):
    # Valid row count is independent of epoch sampling. Persist a single
    # global update number, including interruptions inside a long record.
    counts = []
    for trace in store.iter_traces():
        trace.require_public()
        n = min(replay.ANCHOR_CAP, trace.mask.count(1, 1))
        counts.append((n + replay.ALIGN - 1) // replay.ALIGN)
    offsets = [0]
    for i in order:
        if not counts[i]:
            raise ValueError('Missing DSpark supervision')
        offsets.append(offsets[-1] + counts[i])
    return offsets


class Trainer(train.Trainer):
    def __init__(self, model, store, checkpoint, schedule=DEFAULT_SCHEDULE, *, indices=None,
                 mode='A', routed_multiplier=10.0, device=None):
        if (isinstance(routed_multiplier, bool) or not 0 < routed_multiplier < 20
                or type(schedule.epochs) is not int or type(schedule.seed) is not int
                or isinstance(schedule.lr, bool) or not math.isfinite(schedule.lr * routed_multiplier)):
            raise ValueError('Invalid schedule or routed learning rate multiplier')
        indices = None if indices is None else tuple(indices)
        if indices is not None and any(type(i) is not int for i in indices):
            raise ValueError('Invalid training indices')
        if any(e.size > MAX_FRAME for e in store.entries):
            raise ValueError('Split DSpark frames larger than 256 MiB before training')
        configure(model, mode, seed=schedule.seed)
        super().__init__(model, store, checkpoint, schedule, indices=indices, device=device)
        dense = [p for k, p in model.named_parameters() if '.experts.' not in k]
        named = {k: p for k, p in model.named_parameters() if '.experts.' in k}
        self.offsets = _offsets(store, self.order)
        self.total = self.offsets[-1] * schedule.epochs
        # Mode B's old dense optimizer used a different step rule and state layout.
        self.run.update(mode=mode, routed_multiplier=routed_multiplier, version=3 if mode == 'B' else 2)
        self.factored = None
        if mode == 'A':
            self.run['base'] = _base_digest(model)
            groups = [{'params': dense}, {'params': list(named.values()), 'lr': schedule.lr * routed_multiplier}]
            self.optimizer = torch.optim.AdamW(groups, lr=schedule.lr, foreach=False)
        else:
            self.optimizer = FixedAdafactor(dense, lr=schedule.lr)
            self.factored = Factored(named, schedule.lr * routed_multiplier, seed=schedule.seed)

    def _check(self):
        super()._check()
        if self.model.source is not None:
            self.model.source.check()

    def save(self):
        self._check()
        artifacts.save_checkpoint(self.checkpoint, {
            'run': self.run, 'steps': self.steps, 'fingerprint': self.fingerprint,
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'experts': self.factored.state if self.factored is not None else None,
        })

    def resume(self):
        self._check()
        self.public = False
        state = artifacts.load_checkpoint(self.checkpoint, limit=48 << 30)
        steps, fingerprint = state['steps'], state['fingerprint']
        if (state['run'] != self.run or type(steps) is not int or not 0 <= steps <= self.total
                or (steps and fingerprint is None) or 'canary' in state
                or (fingerprint is not None and (not isinstance(fingerprint, bytes) or len(fingerprint) != 16))):
            raise ValueError('Checkpoint does not match DSpark replay')
        # load_state_dict silently casts even integer tensors to FP32.
        for key, param in self.model.named_parameters():
            saved = state['model'].get(key)
            if not isinstance(saved, torch.Tensor) or saved.dtype != param.dtype or saved.shape != param.shape:
                raise ValueError('Invalid DSpark checkpoint tensor')
        self.model.load_state_dict(state['model'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        if self.factored is not None:
            self.factored.restore(state['experts'], steps)
        self.fingerprint, self.steps = fingerprint, steps
        self._decay()
        self.public = True

    def _decay(self):
        lr = self.schedule.lr * (1 - self.steps / self.total)
        self.optimizer.param_groups[0]['lr'] = lr
        routed = lr * self.run['routed_multiplier']
        if self.factored is not None:
            self.factored.lr = routed
        else:
            self.optimizer.param_groups[1]['lr'] = routed

    def _update(self, example, anchors, valid):
        # A fused expert step is irreversible. Commit one whole backward per
        # 128-anchor group and honor SIGTERM only between these transactions.
        self.optimizer.zero_grad(set_to_none=True)
        loss = block_loss(self.model, example, anchors, valid)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite DSpark loss')
        loss.backward()
        if self.factored is None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
        self.optimizer.step()
        self.steps += 1
        self._decay()
        return loss.item()

    def _epoch(self, stopped, losses):
        epoch, offset = divmod(self.steps, self.offsets[-1])
        first = bisect_right(self.offsets, offset) - 1
        skip = offset - self.offsets[first]
        order = self.order[first:]
        with closing(replay.examples(self.store, order, self.model, stopped=stopped)) as stream:
            for index, example in zip(order, stream, strict=True):
                self._verify(example)
                batches = blocks(example, self.model, self.schedule.seed + index, epoch)
                for i, (anchors, valid) in enumerate(batches):
                    if stopped():
                        return
                    if i >= skip:
                        losses.append(self._update(example, anchors, valid))
                    if stopped():
                        return
                skip = 0

    @torch.no_grad()
    def acceptance_length(self, indices):
        self._check()
        self.model.eval()
        total = count = 0
        with closing(replay.examples(self.store, indices, self.model)) as stream:
            for example in stream:
                self._verify(example)
                tokens, anchors = acceptance(self.model, example, self.schedule.seed)
                total += tokens
                count += anchors
        if not count:
            raise ValueError('Empty evaluation partition')
        return total / count

    def export(self, directory):
        from .dspark_export import export_overlay
        export_overlay(self, Path(directory))


def main(argv=None, *, geometry=DSPARK_CONFIG):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ('draft', 'target', 'store', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--mode', choices=('A', 'B'), default='A')
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--routed-multiplier', type=float, default=10.0)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--continual', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args(argv)
    schedule = train.Schedule(args.lr, args.continual, args.epochs)
    torch.manual_seed(schedule.seed)
    store = Store(args.store)
    order, held = train.partitions(store)
    model = load_model(geometry, args.draft, args.target, args.mode, args.device)
    trainer = Trainer(model, store, args.output / 'checkpoint.pt', schedule, mode=args.mode,
                      routed_multiplier=args.routed_multiplier, indices=order)
    if args.resume:
        trainer.resume()
    losses = trainer.fit()
    if trainer.steps < trainer.total:
        return 143
    if losses:
        print(f'Steps: {trainer.steps}. Last loss: {losses[-1]:.6f}.')
    if args.evaluate:
        print(f'Held-out acceptance length: {trainer.acceptance_length(held):.4f}.')
    trainer.export(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
