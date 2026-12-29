"""Real EXL3 mul1 round trip with public TSV2 fixtures."""
import hashlib
import io
import json
import os

import pytest

from tools.spec_train.dct import Trace
from tools.spec_train.segment import Store
from training.mtp_tune import taint

torch = pytest.importorskip('torch')
safe = pytest.importorskip('safetensors.torch')


@pytest.fixture
def source(tmp_path):
    from tools.spec_train.dspark_model import DSpark, DSparkConfig
    from tools.spec_train.train import partitions
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(81)
    g = DSparkConfig(hidden=128, intermediate=128, heads=2, head_dim=32, rope_dim=8, rank=8,
                     groups=1, q_rank=32, o_rank=16, window=8, layers=1, experts=1,
                     topk=1, vocab=64, noise_id=63)
    model = DSpark(g, *torch.randn(2, g.vocab, g.hidden), public=True)
    draft, target = tmp_path / 'draft', tmp_path / 'target'
    public = taint.tag_meta({}, False)
    safe.save_file(model.state_dict(), draft, metadata=public)
    safe.save_file({'embed.weight': model.embedding, 'head.weight': model.head.clone()}, target, metadata=public)
    store = Store(tmp_path / 'store')
    for i in range(1, 60):
        trace = Trace((i,), (2, 3, 4), vocab_size=g.vocab, public=True)
        taps = torch.randn(3, 1, 1, 4, 128).bfloat16().view(torch.uint16).numpy()
        store.append(trace, taps, window=8)
        if all(partitions(store)):
            break
    yield g, draft, target, store
    torch.set_num_threads(before)


def test_cli_export_and_loader_contract(tmp_path, source, monkeypatch):
    from tools.spec_train.dspark_export import verify_overlay
    from tools.spec_train.dspark_train import main
    from training.mtp_tune.exl3_torch import MUL1, dense
    g, draft, target, store = source
    out = tmp_path / 'result'
    syncs = []
    sync = os.fdatasync
    monkeypatch.setattr(os, 'fdatasync', lambda fd: (syncs.append(fd), sync(fd)))
    args = ['--draft', str(draft), '--target', str(target), '--store', str(store.folder),
            '--output', str(out), '--evaluate']
    assert main(args, geometry=g) == 0
    path = out / 'overlay.safetensors'
    manifest = json.loads((out / 'manifest.json').read_text())
    assert len(syncs) >= 2 and path.stat().st_mode & 0o777 == 0o600
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == manifest['sha256'] == (out / 'overlay.safetensors.sha256').read_text().strip()
    assert manifest['provenance'] == 'public' and manifest['dataset'] == store.identity
    assert verify_overlay(out, g) == digest
    weights = safe.load_file(path)
    prefix = 'mtp.0.ffn.experts.0.w1.'
    packed = {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    assert packed['trellis'].shape == (8, 8, 32) and packed['trellis'].dtype == torch.int16
    assert weights['mtp.0.main_proj.trellis'].shape == (24, 8, 64)
    assert weights['mtp.0.ffn.shared_experts.w1.trellis'].shape == (8, 8, 96)
    assert packed['mul1'].dtype == torch.int32 and packed['mul1'].item() & 0xffffffff == MUL1
    assert packed['suh'].dtype == packed['svh'].dtype == torch.float16
    assert weights['mtp.0.ffn.gate.weight'].dtype == torch.bfloat16
    original = safe.load_file(draft)[prefix + 'weight'].float().T
    assert (dense(packed, device='cpu') - original).norm() < original.norm() * 0.5
    assert not taint.safetensors_tainted(path)
    verify_screen(out, g, target, store, packed, prefix)
    corrupt(out, g, weights, prefix)


def verify_screen(out, g, target, store, packed, prefix):
    from tools.spec_train import drafts, offline, serving
    from tools.spec_train.train import partitions
    from training.mtp_tune.exl3_torch import dense

    draft = offline.inspect(out, g)
    model = offline.load(draft, target, 'cpu')
    x = torch.randn(3, g.hidden)
    projected = model.get_submodule(prefix[:-1])(x)
    expected = x @ dense(packed, device='cpu')
    torch.testing.assert_close(projected, expected.bfloat16().float(), rtol=0.01, atol=0.001)
    assert 1 <= offline.score(draft, target, store, partitions(store)[1], 'cpu') <= g.block + 1
    versions = drafts.Drafts('demo', out.parent / 'versions')
    versions.initialize(draft)
    pointer = versions.pointer()
    assert pointer['family'] == 'dspark'
    path = versions.root / pointer['path']
    assert offline.inspect(path.parent, g).sha256 == draft.sha256
    assert serving.draft_args(draft) == ['--draft-overlay', str(out / 'overlay.safetensors'),
                                         '--draft-overlay-sha256', draft.sha256]


def corrupt(out, g, weights, prefix):
    from tools.spec_train.dspark_export import verify_overlay
    path = out / 'overlay.safetensors'
    sidecar = out / 'overlay.safetensors.sha256'
    manifest = out / 'manifest.json'
    sidecar.write_text('0' * 64)
    with pytest.raises(ValueError):
        verify_overlay(out, g)
    for patch, meta in (({}, {}), ({'suh': torch.zeros(7).half()}, taint.tag_meta({}, False)),
                        ({'svh': torch.ones(128)}, taint.tag_meta({}, False)),
                        ({'mul1': torch.tensor(1, dtype=torch.int32)}, taint.tag_meta({}, False))):
        bad = {**weights, **{prefix + k: v for k, v in patch.items()}}
        safe.save_file(bad, path, metadata=meta)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sidecar.write_text(digest + '\n')
        manifest.write_text(json.dumps({**json.loads(manifest.read_text()), 'sha256': digest}))
        with pytest.raises(ValueError):
            verify_overlay(out, g)


def test_hessian_bridge_uses_input_major_orientation():
    from tools.spec_train.dspark_export import requantize
    samples = torch.randn(4, 128)
    weight = torch.randn(256, 128)

    def backend(w, h, count, k, seed):
        assert torch.equal(w, weight.T) and torch.equal(h, samples.T @ samples)
        assert (count, k, seed) == (4, 4, 97)
        return None, None, {'trellis': torch.zeros(8, 16, 64, dtype=torch.int16),
                            'suh': torch.ones(128).half(), 'svh': torch.ones(256).half()}

    packed = requantize(weight, samples, 97, backend=backend)
    assert set(packed) == {'trellis', 'suh', 'svh', 'mul1'}


def test_streamed_base_and_input_provenance(tmp_path, source):
    from tools.spec_train.dspark_io import load_model, read_exact
    from tools.spec_train.dspark_train import Trainer
    g, draft, target, store = source
    model = load_model(g, draft, target, 'A', 'cpu')
    checkpoint = tmp_path / 'state.pt'
    trainer = Trainer(model, store, checkpoint, indices=[0])
    w = model.mtp[0].ffn.experts[0].w1
    assert torch.equal(w.effective(), safe.load_file(draft)['mtp.0.ffn.experts.0.w1.weight'].float())
    assert all('.experts.' not in k or k.endswith(('.A', '.B')) for k in model.state_dict())
    trainer.save()
    state = torch.load(checkpoint, weights_only=True)
    del state['provenance']
    torch.save(state, checkpoint)
    with pytest.raises(ValueError):
        trainer.resume()
    for meta in ({}, taint.tag_meta({}, True)):
        safe.save_file({'x': torch.zeros(2)}, draft, metadata=meta)
        with pytest.raises(ValueError):
            load_model(g, draft, target, 'A', 'cpu')
    with pytest.raises(ValueError):
        w.effective()

    class Short(io.BytesIO):
        def read(self, n):
            return super().read(min(2, n))

    assert read_exact(Short(b'hello'), 5) == b'hello'
    for size in (True, -1, 6):
        with pytest.raises(ValueError):
            read_exact(Short(b'hello'), size)


def test_export_rechecks_store_and_refuses_links(tmp_path, source):
    from tools.spec_train.dspark_io import load_model
    from tools.spec_train.dspark_train import Trainer
    g, draft, target, store = source
    model = load_model(g, draft, target, 'B', 'cpu')
    trainer = Trainer(model, store, tmp_path / 'save', mode='B', indices=[0])
    out = tmp_path / 'out'
    with pytest.raises(ValueError):
        trainer.export(out)
    trainer.fit()
    out.mkdir()
    victim = tmp_path / 'victim'
    victim.write_bytes(b'safe')
    (out / 'overlay.safetensors.sha256').symlink_to(victim)
    with pytest.raises((ValueError, OSError)):
        trainer.export(out)
    assert victim.read_bytes() == b'safe' and not (out / 'overlay.safetensors').exists()
    with next(store.folder.glob('*.tsv2')).open('ab') as stream:
        stream.write(taint.CANARY_BYTES)
    with pytest.raises(ValueError):
        trainer.export(tmp_path / 'tainted')
    assert not (tmp_path / 'tainted').exists()


def test_strict_provenance_fields_and_types(tmp_path, source, monkeypatch):
    from tools.spec_train import dspark_export
    from tools.spec_train.dspark_io import load_model
    from tools.spec_train.dspark_train import Trainer
    g, draft, target, store = source
    model = load_model(g, draft, target, 'B', 'cpu')
    trainer = Trainer(model, store, tmp_path / 'save', mode='B', indices=[0])
    trainer.fit()
    out = tmp_path / 'overlay'

    def reference(weight, samples, seed, *, bits):
        o, i = weight.shape
        assert samples is not None and samples.shape[1:] == (i,)
        return {'trellis': torch.zeros(i // 16, o // 16, 16 * bits, dtype=torch.int16), 'suh': torch.ones(i).half(),
                'svh': torch.ones(o).half(), 'mul1': torch.tensor(dspark_export.MARKER, dtype=torch.int32)}

    monkeypatch.setattr(dspark_export, 'requantize', reference)
    trainer.export(out)
    path = out / 'manifest.json'
    original = json.loads(path.read_text())
    for key in ['dataset', 'target', 'model_fingerprint', 'steps', 'mode', 'provenance']:
        path.write_text(json.dumps({k: v for k, v in original.items() if k != key}))
        with pytest.raises(ValueError):
            dspark_export.verify_overlay(out, g)
    for changes in ({'steps': True}, {'mode': 'private'}, {'dataset': '0'}, {'canary': ''}):
        path.write_text(json.dumps({**original, **changes}))
        with pytest.raises(ValueError):
            dspark_export.verify_overlay(out, g)


def test_native_1017_pack_matches_documented_header_sums():
    from math import prod

    from tools.spec_train.dspark_export import _schema
    from tools.spec_train.dspark_io import DTYPES
    from tools.spec_train.dspark_model import DSPARK_CONFIG

    schema = _schema(DSPARK_CONFIG)
    assert schema['mtp.0.main_proj.trellis'] == ('I16', (960, 320, 64))
    assert schema['mtp.1.ffn.experts.127.w1.trellis'] == ('I16', (320, 144, 32))
    assert schema['mtp.2.attn.wo_a.slice.7.trellis'] == ('I16', (256, 64, 96))
    assert schema['mtp.0.ffn.shared_experts.w2.trellis'] == ('I16', (144, 320, 96))
    assert schema['mtp.0.hc_ffn_fn'] == ('F32', (24, 20480))
    assert schema['mtp.2.attn.attn_sink'] == ('F32', (64,))
    assert len(schema) == 4836
    assert sum(prod(shape) * DTYPES[tag].itemsize for tag, shape in schema.values()) == 3_967_322_432


def test_alternate_dense_names_are_unambiguous(source):
    from tools.spec_train.dspark_io import load_model
    g, draft, target, _ = source
    weights = safe.load_file(draft)
    original = 'mtp.0.markov_head.markov_w1.weight'
    changed = {k.replace('.markov_w1.', '.embed.').replace('.markov_w2.', '.head.')
               .replace('.gate.bias', '.gate.e_score_correction_bias'): v for k, v in weights.items()}
    public = taint.tag_meta({}, False)
    safe.save_file(changed, draft, metadata=public)
    model = load_model(g, draft, target, 'B', 'cpu')
    assert torch.equal(model.state_dict()[original], weights[original])
    safe.save_file({**changed, original: weights[original].clone()}, draft, metadata=public)
    with pytest.raises(ValueError):
        load_model(g, draft, target, 'B', 'cpu')


@pytest.mark.parametrize('mode', ['A', 'B'])
def test_monolithic_wo_a(source, mode):
    from dataclasses import replace

    from tools.spec_train.dspark_io import load_model
    from tools.spec_train.dspark_model import DSpark
    g, draft, target, _ = source
    # Keep the packed matrix non-square so a transposed layout is detectable.
    g = replace(g, groups=2, layers=2, o_rank=8)
    original = DSpark(g, *torch.randn(2, g.vocab, g.hidden))
    weights = original.state_dict()
    prefix = 'mtp.1.attn.wo_a.'
    keys = [f'{prefix}slice.{j}.weight' for j in range(g.groups)]
    full = torch.cat([weights.pop(key) for key in keys])
    public = taint.tag_meta({}, False)
    for matrix in (full.T.contiguous(), full.int(), full[:-1].clone()):
        safe.save_file({**weights, prefix + 'weight': matrix}, draft, metadata=public)
        with pytest.raises(ValueError):
            load_model(g, draft, target, mode, 'cpu')
    weights[prefix + 'weight'] = full
    safe.save_file(weights, draft, metadata=public)
    model = load_model(g, draft, target, mode, 'cpu')
    for key in keys:
        assert torch.equal(model.state_dict()[key], original.state_dict()[key])
    x = torch.randn(2, 5, g.heads, g.head_dim)
    assert torch.equal(original.mtp[1].attn.wo_a(x), model.mtp[1].attn.wo_a(x))
    safe.save_file({**weights, keys[1]: original.state_dict()[keys[1]]}, draft, metadata=public)
    with pytest.raises(ValueError):
        load_model(g, draft, target, mode, 'cpu')


def test_evict_streamed_expert_after_each_read(source, monkeypatch):
    import errno

    from tools.spec_train.dspark_io import load_model
    from tools.spec_train.dspark_lora import configure
    g, draft, target, _ = source
    model = load_model(g, draft, target, 'A', 'cpu')
    configure(model, 'A')
    w = model.mtp[0].ffn.experts[0].w1
    begin, end = model.source.offsets[w.key]
    expected = model.source.start + begin, end - begin, os.POSIX_FADV_DONTNEED
    calls = []

    def advise(fd, offset, length, flag):
        assert os.fstat(fd).st_ino == draft.stat().st_ino
        calls.append((offset, length, flag))

    monkeypatch.setattr(os, 'posix_fadvise', advise)
    assert torch.equal(w.effective(), w.effective())
    assert calls == [expected, expected]

    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, 'unsupported')

    monkeypatch.setattr(os, 'posix_fadvise', unsupported)
    assert torch.isfinite(w.effective()).all()
