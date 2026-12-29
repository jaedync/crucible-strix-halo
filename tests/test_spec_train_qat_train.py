"""CPU checks for the serving quantizer, replay objective and drop-in weights."""
import hashlib
import json
import os
import signal
import struct

import numpy as np
import pytest

from tools.leak_canary import CANARY_BYTES
from tools.spec_train import dct, qat, segment


def reference(row, bits):
    # Mirror DFlashQ{4,8}QuantizeGroupHost, including fp16 scale storage before inversion.
    bias = 1 << (bits - 1)
    limit = bias - 1
    with np.errstate(over="ignore"):
        scale = np.float16(max(map(abs, row)) / np.float32(limit))
    if not np.isfinite(row).all() or not np.isfinite(scale) or scale == 0:
        return [0] * 64, 0
    inv = np.float32(1) / np.float32(scale)
    return [min(limit, max(-limit, round(float(x * inv)))) for x in row], scale


@pytest.mark.parametrize('bits', [4, 8])
def test_host_quantizer_and_packing(bits):
    rng = np.random.default_rng(83)
    x = rng.standard_normal((64, 64), dtype=np.float32)
    x[:6] = np.array([0, 1e-12, 1e10, np.inf, np.nan, 2], dtype=np.float32)[:, None]
    x[5, :6] = [(1 << (bits - 1)) - 1, 0.5, -0.5, 1.5, 2.5, -3.5]
    codes, scales = qat.quantize_numpy(x, bits)
    packed = qat.pack_numpy(codes, bits)
    for i, row in enumerate(x):
        expected, scale = reference(row, bits)
        assert codes[i].tolist() == expected and scales[i, 0] == scale
        n = 32 // bits
        for j, word in enumerate(packed[i]):
            chunk = expected[j*n:(j+1)*n]
            biased = [v + 2**(bits-1) for v in chunk]
            assert word == sum(v << (k*bits) for k, v in enumerate(biased[::2] + biased[1::2]))
    with pytest.raises(ValueError):
        qat.quantize_numpy(x[:, :63], bits)


@pytest.mark.parametrize('bits', [4, 8])
def test_exact_ste(bits):
    torch = pytest.importorskip('torch')
    torch.manual_seed(71)
    layer = (qat.Q4_64 if bits == 4 else qat.Q8_64)(128, 16)
    source = layer.weight.detach().bfloat16().float().numpy()
    codes, scale = qat.quantize_numpy(source, bits)
    expected = torch.from_numpy((codes * scale.astype('f4')).reshape(16, 128))
    assert torch.equal(layer.quantized(), expected)
    x = torch.randn(7, 128, requires_grad=True)
    out = layer(x)
    staged = expected.half().float() if bits == 4 else expected
    assert torch.equal(out, x.half().float() @ staged.T)
    out.square().sum().backward()
    for grad in (x.grad, layer.weight.grad):
        assert torch.isfinite(grad).all() and grad.norm() > 0
    bad = torch.full((1, 64), 2.0)
    bad[0, 1] = torch.nan
    assert torch.equal(qat.fake_quant(bad, bits), torch.zeros_like(bad))


def test_serving_prefill_and_swiglu_staging():
    torch = pytest.importorskip('torch')
    from tools.spec_train.model import FeedForward

    torch.manual_seed(34)
    layer = qat.Q8_64(64, 16)
    data = torch.randn(262, 64)
    quant = layer.quantized()
    expected = data[:256].bfloat16().float() @ quant.bfloat16().float().T
    actual = layer.context(data, 259)
    assert torch.equal(actual[:256], expected)
    assert torch.equal(actual[256:], layer(data[256:]))
    ff = FeedForward(64)
    x = data[:16]
    mid = torch.nn.functional.silu(ff.gate_proj(x)) * ff.up_proj(x)
    assert torch.equal(ff(x), ff.down_proj(mid))


def test_chunked_cross_entropy_forward_and_backward():
    torch = pytest.importorskip('torch')
    from tools.spec_train.train import chunked_ce

    torch.manual_seed(34)
    x, head, cond, code = [torch.randn(*shape).mul_(0.3).requires_grad_() for shape in
                           [(537, 64), (123, 64), (537, 8), (123, 8)]]
    labels = torch.randint(123, (537,))
    for params in [(x, head), (x, head, cond, code)]:
        scores = x @ head.T
        if len(params) == 4:
            scores = scores + cond @ code.T
        expected = torch.nn.functional.cross_entropy(scores, labels)
        actual = chunked_ce(x, head, labels, *params[2:], chunk_rows=256)
        assert abs((actual - expected).item()) < 1e-6
        for a, b in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params), strict=True):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)
    with pytest.raises(ValueError):
        chunked_ce(x, head, labels, chunk_rows=257)


def test_anchor_trim_and_resampling():
    pytest.importorskip('torch')
    from tools.spec_train.train import sample_anchors

    for count, rounded in [(1, 128), (128, 128), (129, 256), (1800, 512)]:
        mask = bytes(4) + bytes([1, 0]) * count
        a, pad = sample_anchors(mask, seed=1, epoch=0)
        assert len(set(a)) == min(count, 512) and pad == rounded
        assert all(mask[idx + 1] for idx in a)
        assert list(a) == list(sample_anchors(mask, seed=1, epoch=0)[0])
    assert set(a) != set(sample_anchors(mask, seed=1, epoch=1)[0])


def small_model(torch):
    from tools.spec_train.model import DFlash2, Geometry

    torch.manual_seed(123)
    geom = Geometry(hidden=64, heads=4, kv_heads=2, layers=1, taps=(19, 23), vocab=48,
                    mask_id=47, rank=8, block=4, window=8)
    return DFlash2(geom, torch.randn(48, 64) * 0.2, torch.randn(48, 64) * 0.1, public=True)


def tiny_run(tmp_path):
    torch = pytest.importorskip('torch')
    from tools.spec_train.train import Schedule, Trainer

    model = small_model(torch)
    store = segment.Store(tmp_path / 'data')
    if not store.entries:
        for i in range(2):
            trace = dct.Trace((i+1, 3, 4), (6, 7, 8, 6, 7, 8), vocab_size=48, public=True)
            taps = torch.randn(2, 1, 1, 9, 64).bfloat16().view(torch.uint16).numpy()
            store.append(trace, taps, window=8)
    return Trainer(model, store, tmp_path / 'resume.pt', Schedule(lr=0.003, epochs=5))


def test_replay_requires_seed_and_target():
    pytest.importorskip('torch')
    from tools.spec_train.replay import batches

    for mask in (bytes(2), bytes([1, 0])):
        trace = dct.Trace((1,), (2,), mask=mask, public=True)
        with pytest.raises(ValueError, match='supervised target'):
            next(batches(trace, 4, seed=0, epoch=0))


def test_partition_reader_skips_taps_but_prefetch_checks_crc(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    from tools.spec_train import dedup, train

    store = segment.Store(tmp_path)
    taps = np.zeros((2, 1, 1, 5, 512), dtype='<u2')
    for root in (1, 22, 3):
        store.append(dct.Trace((root, 3, 4), (7, 8), public=True), taps, window=8)
    rows = [frame.trace for frame in store.prefetch(range(3))]
    expected = tuple([rows.index(row) for row in group] for group in dedup.split(rows))
    assert all(expected)
    reads = []
    exact = segment.exact

    def record_read(stream, size):
        reads.append((stream.tell(), size))
        return exact(stream, size)

    path, = tmp_path.glob('*.tsv2')
    with path.open('r+b') as stream:
        stream.seek(64)
        stream.write(b'x')
    monkeypatch.setattr(segment, 'exact', record_read)
    assert train.partitions(store) == expected
    assert reads and sum(n for _, n in reads) == path.stat().st_size - 3 * taps.nbytes
    with pytest.raises(ValueError, match='CRC32C'):
        next(store.prefetch([0]))


def test_bf_preserves_fp32_gradient_bits():
    torch = pytest.importorskip('torch')
    from tools.spec_train.model import bf

    x = torch.tensor([1.001, -0.9999], requires_grad=True)
    grad = torch.tensor([1.0001, 0.30001])
    y = bf(x)
    assert torch.equal(y, x.bfloat16().float())
    y.backward(grad)
    assert torch.equal(x.grad, grad)


@pytest.mark.parametrize('header', [[], {'__metadata__': None}])
def test_invalid_header_objects_raise_value_error(tmp_path, header):
    pytest.importorskip('safetensors.torch')
    from tools.spec_train.artifacts import load_weights

    data = json.dumps(header).encode()
    path = tmp_path / 'weights'
    path.write_bytes(struct.pack('<Q', len(data)) + data)
    with pytest.raises(ValueError):
        load_weights(path)


def test_close_prefetch_before_checkpoint(tmp_path, monkeypatch):
    run = tiny_run(tmp_path)
    events = []
    prefetch = run.store.prefetch

    def watched(*args, **kwargs):
        try:
            yield from prefetch(*args, **kwargs)
        finally:
            events.append('closed')

    monkeypatch.setattr(run.store, 'prefetch', watched)
    monkeypatch.setattr(run, 'save', lambda: events.append('saved'))
    run.optimizer.register_step_post_hook(lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    run.fit()
    assert events == ['closed', 'saved']


def test_no_future_tap_or_token_leakage():
    torch = pytest.importorskip('torch')
    model = small_model(torch)
    ids = torch.arange(15)
    taps = torch.randn(15, 128)
    anchors = torch.tensor([10, 12])
    base = model(ids, taps, anchors, start=0)
    ids[11:] = 2
    taps[10:] = 1000
    taps[:3] = 1000
    changed = model(ids, taps, anchors, start=0)
    assert base.shape == (2, 3, 64)
    assert torch.equal(changed[0], base[0]) and not torch.equal(changed[1], base[1])
    assert torch.allclose(model(ids, taps[3:], anchors, start=3), changed)


def test_preemption_during_read_saves_last_complete_step(tmp_path, monkeypatch):
    run = tiny_run(tmp_path)
    prefetch = run.store.prefetch

    def interrupted(indices, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        yield from prefetch(indices, **kwargs)

    monkeypatch.setattr(run.store, 'prefetch', interrupted)
    assert run.fit() == []
    resumed = tiny_run(tmp_path)
    resumed.resume()
    assert resumed.steps == 0 and resumed.optimizer.state_dict()['state'] == {}


def test_replay_sigterm_resume_and_export(tmp_path):
    torch = pytest.importorskip('torch')
    safe = pytest.importorskip('safetensors.torch')
    from tools.spec_train.train import Schedule

    assert Schedule(continual=True).epochs == 3
    full = tiny_run(tmp_path)
    losses = full.fit()
    assert len(losses) == 10 and losses[-1] < losses[0]
    assert full.optimizer.param_groups[0]['lr'] == 0
    assert 1 <= full.acceptance_length([0, 1]) <= 4
    run = tiny_run(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    run.optimizer.register_step_post_hook(lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    assert run.fit() == losses[:1]
    assert signal.getsignal(signal.SIGTERM) == before
    assert run.checkpoint.stat().st_mode & 0o777 == 0o600
    resumed = tiny_run(tmp_path)
    resumed.resume()
    assert resumed.fit() == losses[1:]
    for key, tensor in resumed.model.state_dict().items():
        assert torch.equal(tensor, full.model.state_dict()[key])
    out = tmp_path / 'drop-in'
    resumed.export(out)
    raw = (out / 'model.safetensors').read_bytes()
    info = json.loads((out / 'manifest.json').read_text())
    assert info['sha256'] == hashlib.sha256(raw).hexdigest()
    assert info['taps'] == [19, 23] and info['steps'] == 10
    size, = struct.unpack('<Q', raw[:8])
    assert json.loads(raw[8:8+size])['__metadata__']['crucible_provenance'] == 'public'
    weights = safe.load(raw)
    assert set(weights) == set(full.model.state_dict()) and len(weights) == 21
    assert weights['candidate_selector.predecessor_codebook'].shape == (48, 8)
    assert weights['layers.0.attention_conv.base_kernel'].shape == (2, 2, 64)
    assert all(v.dtype == torch.bfloat16 for v in weights.values())


def test_export_refuses_changed_input_even_after_last_step(tmp_path):
    run = tiny_run(tmp_path)
    run.fit()
    with next(run.store.folder.glob('*.tsv2')).open('ab') as stream:
        stream.write(CANARY_BYTES)
    with pytest.raises(ValueError):
        run.export(tmp_path / 'bad')
    assert not (tmp_path / 'bad').exists()


def test_production_geometry_and_ce_budget():
    torch = pytest.importorskip('torch')
    from torch.utils._python_dispatch import TorchDispatchMode

    from tools.spec_train.model import DFlash2, Geometry
    from tools.spec_train.train import chunked_ce

    slabs = []

    class LogitSizes(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            # The transposed frozen head is a view, not a logits allocation.
            if (isinstance(result, torch.Tensor) and result.ndim == 2 and result.size(1) == 248320
                    and result.is_contiguous()):
                slabs.append(result.numel() * result.element_size())
            return result

    with torch.device('meta'):
        g = Geometry()
        target = torch.empty(g.vocab, g.hidden)
        model = DFlash2(g, target, target)
        assert sum(p.numel() for p in model.parameters()) == 395158784
        assert len(model.state_dict()) == 81
        assert sum(isinstance(m, qat.Q4_64) for m in model.modules()) == 35
        assert sum(isinstance(m, qat.Q8_64) for m in model.modules()) == 12
        assert model(torch.arange(256), torch.empty(256, 10240), torch.arange(128), 0).shape == (128, 7, 2048)
        x = torch.empty(563, g.hidden, requires_grad=True)
        with LogitSizes():
            chunked_ce(x, target, torch.zeros(563, dtype=torch.long)).backward()
        assert 2 * max(slabs) == 485 * 1024**2 < 1 << 29


def test_tiny_cli_with_public_safetensors(tmp_path, capsys, monkeypatch):
    pytest.importorskip('torch')
    safe = pytest.importorskip('safetensors.torch')
    from tools.spec_train import artifacts
    from tools.spec_train.train import main

    run = tiny_run(tmp_path)
    events = []
    digest, move = artifacts.target_digest, type(run.model).to
    monkeypatch.setattr(artifacts, 'target_digest', lambda m: events.append('hash') or digest(m))
    monkeypatch.setattr(type(run.model), 'to', lambda m, d: events.append('move') or move(m, d))
    trace = dct.Trace((22, 3, 4), (7, 8, 9), public=True, vocab_size=48)
    run.store.append(trace, np.zeros((2, 1, 1, 6, 64), dtype='<u2'), window=8)
    draft, target = tmp_path / 'draft', tmp_path / 'target'
    public = {'crucible_provenance': 'public'}
    safe.save_file(run.model.state_dict(), draft, metadata=public)
    matrices = {'model.embed_tokens.weight': run.model.embedding, 'lm_head.weight': run.model.head}
    safe.save_file(matrices, target, metadata=public)
    out = tmp_path / 'output'
    args = ['--store', str(run.store.folder), '--draft', str(draft), '--target', str(target),
            '--output', str(out), '--continual', '--evaluate']
    assert main(args, geometry=run.model.geometry) == 0
    assert events == ['hash', 'move']
    assert 'Held-out acceptance length:' in capsys.readouterr().out
    assert json.loads((out / 'manifest.json').read_text())['steps'] == 6
    safe.save_file(matrices, target)
    with pytest.raises(ValueError, match='provenance'):
        main(args, geometry=run.model.geometry)


def test_taint_and_checkpoint_symlink_guards(tmp_path):
    torch = pytest.importorskip('torch')
    run = tiny_run(tmp_path)
    run.fit()
    out = tmp_path / 'bad'
    run.model.public = False
    with pytest.raises(ValueError):
        run.export(out)
    assert not (out / 'model.safetensors').exists()
    path = tmp_path / 'private'
    torch.save({'canary': CANARY_BYTES.decode(), 'provenance': 'public'}, path)
    run = tiny_run(tmp_path)
    run.checkpoint = path
    with pytest.raises(ValueError, match='canary|taint'):
        run.resume()
    run.checkpoint = tmp_path / 'link'
    run.checkpoint.symlink_to(path)
    with pytest.raises((ValueError, OSError)):
        run.resume()
    with pytest.raises((ValueError, OSError)):
        run.save()
