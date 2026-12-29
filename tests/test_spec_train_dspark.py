"""DSpark CPU reference, optimizer and replay contracts."""
import os
import signal
from dataclasses import replace

import pytest

from tools.spec_train.dct import Trace
from tools.spec_train.segment import Store

torch = pytest.importorskip('torch')


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def geometry():
    from tools.spec_train.dspark_model import DSparkConfig
    return DSparkConfig(hidden=64, intermediate=64, heads=2, head_dim=32, rope_dim=8,
                        groups=2, q_rank=32, o_rank=16, window=8, experts=4, rank=8,
                        vocab=32, noise_id=31)


def draft():
    from tools.spec_train.dspark_model import DSpark
    torch.manual_seed(71)
    g = geometry()
    target = torch.randn(2, g.vocab, g.hidden) * 0.05
    return DSpark(g, *target, public=True)


def run(folder, mode, length=12):
    from tools.spec_train.dspark_train import Trainer
    from tools.spec_train.train import Schedule
    model = draft()
    g = model.geometry
    store = Store(folder / 'store')
    if not store.entries:
        for token in (1, 2):
            trace = Trace((token, 4, 5), (6, 7) * (length // 2), public=True, vocab_size=g.vocab)
            taps = torch.randn(len(g.taps), 1, 1, len(trace.tokens), g.hidden)
            store.append(trace, taps.bfloat16().view(torch.uint16).numpy(), window=g.window)
    return Trainer(model, store, folder / 'state.pt', Schedule(lr=0.003), indices=[0], mode=mode)


def test_production_parameter_contract_and_budget():
    from tools.spec_train.dspark_lora import configure, memory_budget
    from tools.spec_train.dspark_model import DSPARK_CONFIG as g
    from tools.spec_train.dspark_model import DSpark
    assert (g.hidden, g.taps, g.noise_id, g.block, g.window, g.hc_mult, g.topk) == (
        5120, (37, 38, 39), 128799, 5, 128, 4, 3)
    with torch.device('meta'):
        target = torch.empty(129280, 5120)
        model = DSpark(g, target, target)
        state = model.state_dict()
        assert len(state) == 1242
        assert sum(x.numel() for x in state.values()) == 14_225_362_146
        assert state['mtp.0.main_proj.weight'].shape == (5120, 15360)
        assert state['mtp.2.markov_head.markov_w1.weight'].shape == (129280, 256)
        assert state['mtp.2.markov_head.markov_w2.weight'].shape == (129280, 256)
        assert state['mtp.2.confidence_head.proj.weight'].shape == (1, 5376)
        for i in range(3):
            check_layer(state, f'mtp.{i}')
        dense, adapters = configure(model, 'A')
        assert sum(p.numel() for p in dense) == 635_817_186
        assert sum(p.numel() for p in adapters) == 273_678_336
        assert len(adapters) == 2304
    a, b = memory_budget(g, 'A'), memory_budget(g, 'B')
    assert a['trainable'] == (635_817_186 + 273_678_336) * 16
    assert b['routed'] == 13_589_544_960 * 2
    assert b['moments'] == 1152 * (5120 + 2304) * 4 < 35 << 20
    assert sum(a.values()) <= 28 << 30 and sum(b.values()) <= 42 << 30
    print('Analytical bytes', a, b)


def check_layer(state, p):
    assert state[p + '.hc_attn_fn'].shape == (24, 20480)
    assert state[p + '.hc_ffn_scale'].shape == (3,)
    assert state[p + '.attn.wq_a.weight'].shape == (1280, 5120)
    assert state[p + '.attn.wq_b.weight'].shape == (32768, 1280)
    assert state[p + '.attn.wo_a.slice.7.weight'].shape == (1024, 4096)
    assert state[p + '.attn.wo_b.weight'].shape == (5120, 8192)
    assert state[p + '.attn.wkv.weight'].shape == (512, 5120)
    assert state[p + '.ffn.gate.weight'].shape == (128, 5120)
    assert state[p + '.ffn.gate.bias'].shape == (128,)
    for j in [f'experts.{e}' for e in range(128)] + ['shared_experts']:
        prefix = f'{p}.ffn.{j}'
        for k in ('w1', 'w3'):
            assert state[f'{prefix}.{k}.weight'].shape == (2304, 5120)
        assert state[prefix + '.w2.weight'].shape == (5120, 2304)


def test_router_bias_selects_but_does_not_scale():
    gate = draft().mtp[0].ffn.gate
    x = torch.ones(2, 64)
    with torch.no_grad():
        gate.weight.zero_()
        gate.weight[:, 0] = torch.arange(4.)
        gate.bias.copy_(torch.tensor([10., 0., 0., 0.]))
    ids, weights = gate(x)
    assert ids.tolist() == [[0, 3, 2]] * 2
    s = torch.nn.functional.softplus(torch.tensor([0., 3., 2.])).sqrt()
    torch.testing.assert_close(weights[0], 1.5 * s / s.sum())
    weights[:, 0].sum().backward()
    assert gate.weight.grad.abs().sum() and gate.bias.grad.abs().sum()
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    assert gate(x)[0][0].tolist() == [0, 1, 2]


def test_shifted_hc_and_noncause_window():
    m = draft()
    g = m.geometry
    ids = torch.arange(19)
    taps = torch.randn(len(ids), 3 * g.hidden)
    anchor = torch.tensor([10])
    seen = []
    m.mtp[0].attn_norm.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    pre, norm = m(ids, taps, anchor, 0)
    assert pre.shape == norm.shape == (1, 5, 64)
    assert torch.equal(seen[0].reshape(5, 64), m.embedding[[10, 31, 31, 31, 31]].float())
    ids[11:] = 1
    taps[:2] = 0
    taps[10:] = 0
    assert torch.equal(m(ids, taps, anchor, 0)[0], pre)
    assert torch.equal(m(ids, taps[2:], anchor, 2)[0], pre)
    assert torch.equal(m(ids, taps, torch.tensor([10, 3]), 0)[0][:1], pre)
    taps[2] = 0
    assert not torch.equal(m(ids, taps, anchor, 0)[0], pre)
    pre[0, 0].sum().backward()
    assert seen[0].grad_fn is None
    assert m.mtp[0].hc_ffn_fn.grad.abs().sum() > 0


def test_markov_walk_uses_slot_zero_and_previous_prediction():
    m = draft()
    last = m.mtp[-1]
    head = last.markov_head
    with torch.no_grad():
        head.markov_w1.weight.zero_()
        head.markov_w1.weight[:6] = torch.eye(8)[:6]
        head.markov_w2.weight.zero_()
        head.markov_w2.weight[1:7] = torch.eye(8)[:6]
        last.confidence_head.proj.weight.zero_()
        last.confidence_head.proj.weight[0, [0, 64]] = 1
    pre = torch.ones(1, 5, 64)
    ids, conf = m.walk(pre, torch.zeros_like(pre), torch.tensor([0]))
    assert ids.tolist() == [[1, 2, 3, 4, 5]]
    torch.testing.assert_close(conf, torch.tensor([[2., 1., 1., 1., 1.]]).sigmoid())


def test_lora_zero_init_merge_then_quantize_ste():
    from tools.spec_train.dspark_lora import configure
    from tools.spec_train.qat import fake_quant
    m = draft()
    x = torch.randn(3, 64)
    w = m.mtp[0].ffn.experts[1].w1
    base = w.weight.detach().float().clone()
    initial = w(x)
    configure(m, 'A')
    assert w.A.shape == (32, 64) and w.B.shape == (64, 32)
    assert torch.count_nonzero(w.A) and not torch.count_nonzero(w.B)
    assert torch.equal(w.effective(), base) and torch.equal(initial, w(x))
    with torch.no_grad():
        w.B.normal_()
    effective = base + w.scale * (w.B @ w.A)
    assert torch.equal(effective, w.effective())
    ref = torch.nn.functional.linear(x, fake_quant(effective, 4)).bfloat16().float()
    assert torch.equal(ref, w(x))
    w(x).sum().backward()
    assert w.A.grad.abs().sum() and w.B.grad.abs().sum()


def test_factored_update_and_free_on_accumulate():
    from tools.spec_train.adafactor import Factored
    p = torch.nn.Parameter(torch.ones(2, 3))
    opt = Factored({'w': p}, lr=0.02)
    grad = torch.arange(1., 7.).view_as(p)
    (grad * p).sum().backward()
    assert p.grad is None
    state = opt.state['w']
    assert set(state) == {'row', 'col', 'step'}
    row, col = grad.square().mean(1), grad.square().mean(0)
    assert torch.equal(state['row'], row) and torch.equal(state['col'], col)
    update = grad * (row[:, None] * col / row.mean()).rsqrt()
    torch.testing.assert_close(p, 1 - 0.02 * update / update.square().mean().sqrt().clamp_min(1))
    assert state['step'] == 1
    with pytest.raises(ValueError):
        (p * float('inf')).sum().backward()


@pytest.mark.parametrize('mode', ['A', 'B'])
def test_sigterm_train_resume_and_acceptance(tmp_path, mode):
    full = run(tmp_path, mode)
    gate = full.model.mtp[0].ffn.gate.weight
    initial = gate.detach().clone()
    losses = full.fit()
    assert losses[-1] < losses[0] and len(losses) == 4
    assert not torch.equal(gate, initial)
    assert all(group['lr'] == 0 for group in full.optimizer.param_groups)
    al = full.acceptance_length([1])
    assert 1 <= al <= 6
    print(mode, losses, 'AL', al)
    partial = run(tmp_path, mode)
    if mode == 'A':
        assert partial.optimizer.param_groups[1]['lr'] == 0.03
    else:
        assert full.factored.state and full.factored.lr == 0
        assert all(p.grad is None for n, p in full.model.named_parameters() if '.experts.' in n)
    old = signal.getsignal(signal.SIGTERM)
    partial.optimizer.register_step_post_hook(lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    assert partial.fit() == losses[:1]
    assert old == signal.getsignal(signal.SIGTERM)
    resumed = run(tmp_path, mode)
    resumed.resume()
    assert resumed.fit() == losses[1:]
    for key, value in full.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[key]), key
    assert resumed.acceptance_length([1]) == al


@pytest.mark.parametrize('mode', ['A', 'B'])
def test_resume_inside_record(tmp_path, mode):
    partial = run(tmp_path, mode, 130)
    partial.optimizer.register_step_post_hook(lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    first = partial.fit()
    assert len(first) == 1
    resumed = run(tmp_path, mode)
    resumed.resume()
    full = run(tmp_path, mode)
    assert first + resumed.fit() == full.fit()
    assert full.steps == 8


def test_fail_closed_inputs(tmp_path):
    from tools.spec_train.dspark_train import Trainer
    trainer = run(tmp_path, 'A')
    for value in (20, 21, -1, True, float('nan')):
        with pytest.raises(ValueError):
            Trainer(draft(), trainer.store, trainer.checkpoint, routed_multiplier=value)
    for fields in ({'experts': 2}, {'hidden': True}, {'noise_id': 32}, {'groups': 3}):
        with pytest.raises(ValueError):
            replace(geometry(), **fields)
    with pytest.raises(ValueError):
        Trainer(draft(), trainer.store, trainer.checkpoint, indices=[False])
    trainer.model.public = False
    with pytest.raises(ValueError):
        trainer.fit()
    with pytest.raises(ValueError):
        trainer.export(tmp_path / 'private')
    assert not (tmp_path / 'private').exists()


def test_visibility_and_fp8_ste():
    from tools.spec_train.dspark_model import Activation
    x = torch.linspace(-3.71, 3.71, 32, requires_grad=True)
    staged = Activation.apply(x)
    assert torch.equal(staged, (x * 64).to(torch.float8_e4m3fn).float() / 64)
    grad = torch.arange(32.) * 1e-20
    staged.backward(grad)
    assert torch.equal(x.grad, grad)
    attn = draft().mtp[0].attn
    data = torch.randn(1, 5, 64)
    mask = torch.tensor([[False, True, True, True, True, True]])
    history = torch.tensor([0]), torch.tensor([[0]]), mask
    args = torch.zeros(1, 64), history, torch.arange(5)[None]
    slot_zero = attn(data, *args)[0, 0]
    data[0, 4] *= -1
    assert not torch.equal(slot_zero, attn(data, *args)[0, 0])


def test_resampling_and_turn_boundaries():
    from tools.spec_train.dspark_train import blocks
    from tools.spec_train.replay import Example
    model = draft()
    example = Example(torch.arange(701), torch.zeros(701, 192), b'\0' + b'\1' * 700, 0, bytes(16))
    samples = [torch.cat([a for a, _ in blocks(example, model, 17, epoch)]) for epoch in range(3)]
    assert all(len(s.unique()) == len(s) == 512 for s in samples)
    assert not torch.equal(samples[0], samples[1])
    short = replace(example, mask=b'\0\1\1\0\1')
    anchors, valid = next(blocks(short, model, 17, 0))
    assert anchors.tolist() == [0, 1, 3]
    assert valid.sum(1).tolist() == [2, 1, 1]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_factored_restore_across_sparse_dispatches(dtype):
    from tools.spec_train.adafactor import Factored
    rng = torch.Generator().manual_seed(10)
    weights = {str(i): torch.nn.Parameter(torch.randn(5, 7, generator=rng, dtype=dtype)) for i in range(4)}
    opt = Factored(weights, lr=0.01)
    reference = {k: torch.nn.Parameter(p.detach().clone()) for k, p in weights.items()}
    continuous = Factored(reference, lr=0.01)
    for step in range(25):
        if torch.rand((), generator=rng) < 0.35:
            weights = {k: torch.nn.Parameter(p.detach().clone()) for k, p in weights.items()}
            resumed = Factored(weights, lr=0.01)
            resumed.restore(opt.state, step)
            opt = resumed
        key = str(torch.randint(4, (), generator=rng).item())
        grad = torch.randn(5, 7, generator=rng, dtype=dtype)
        weights[key].backward(grad.clone())
        reference[key].backward(grad.clone())
        assert torch.equal(weights[key], reference[key])
        assert opt.state[key]['step'] == continuous.state[key]['step']
    with pytest.raises(ValueError):
        opt.restore({'0': {**opt.state['0'], 'step': True}}, step)


def test_dense_checkpoint_mapping_and_exact_type_guard(tmp_path, monkeypatch):
    from tools.spec_train import artifacts
    trainer = run(tmp_path, 'A')
    trainer.save()
    monkeypatch.setattr(artifacts, 'MAX_STATE', 1)
    resumed = run(tmp_path, 'A')
    resumed.resume()
    state = torch.load(trainer.checkpoint, weights_only=True)
    key = 'mtp.0.ffn.gate.weight'
    state['model'][key] = state['model'][key].to(torch.int32)
    torch.save(state, trainer.checkpoint)
    with pytest.raises(ValueError):
        resumed.resume()


def test_bounded_layer_recomputation(monkeypatch):
    from tools.spec_train import dspark_model
    calls = []
    original = dspark_model.checkpoint

    def record(layer, *args, **kwargs):
        calls.append(layer)
        return original(layer, *args, **kwargs)

    monkeypatch.setattr(dspark_model, 'checkpoint', record)
    model = draft()
    model(torch.arange(8), torch.randn(8, 192), torch.tensor([0]), 0)[0].sum().backward()
    assert calls == list(model.mtp)


def test_fixed_lr_ratio_including_zero_bias(tmp_path):
    trainer = run(tmp_path, 'B')
    layer = trainer.model.mtp[0].ffn
    routed, matrix, bias = layer.experts[0].w1.weight, layer.gate.weight, layer.gate.bias
    with torch.no_grad():
        routed.fill_(0.015625)
        matrix.fill_(0.015625)
        bias.zero_()
    before = [p.detach().float().clone() for p in (routed, matrix, bias)]
    for p in (routed, matrix, bias):
        p.sum().backward()
    trainer.optimizer.step()
    changes = [(x - p.detach().float()).mean().item()
               for x, p in zip(before, (routed, matrix, bias), strict=True)]
    ratios = [changes[0] / change for change in changes[1:]]
    print('Routed/dense ratios', ratios)
    assert ratios == pytest.approx([10, 10], rel=0.002)


def test_bf16_sub_ulp_rounding():
    from tools.spec_train.adafactor import Factored
    initial = torch.tensor([1., -1.]).bfloat16().repeat(65536, 1)
    p = torch.nn.Parameter(initial.clone())
    Factored({'projection': p}, lr=2 ** -11)
    p.backward(initial)
    moved = (p != initial).float().mean(0)
    print('BF16 moved fractions', moved.tolist())
    torch.testing.assert_close(moved, torch.full((2,), 0.125), atol=0.005, rtol=0)
    assert set(p.detach().abs().unique().tolist()) == {1., 1 - 2 ** -8}


@pytest.mark.parametrize('warm', [True, False])
def test_square_overflow_preserves_moments(warm):
    from tools.spec_train.adafactor import Factored
    p = torch.nn.Parameter(torch.ones(2, 3))
    opt = Factored({'x': p}, lr=0.02)
    if warm:
        p.sum().backward()
    prior = p.detach().clone()
    saved = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state.get('x', {}).items()}
    with pytest.raises(ValueError):
        p.backward(torch.full_like(p, 1e30))
    assert torch.equal(p, prior)
    torch.testing.assert_close(opt.state, {'x': saved} if warm else {}, rtol=0, atol=0)
