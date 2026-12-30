"""Serving evidence and four-stage CLI checks on synthetic public replay data."""
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
safe = pytest.importorskip('safetensors.torch')

from tools.spec_train import artifacts, dedup, gate, offline, serving
from tools.spec_train.dct import Trace
from tools.spec_train.model import DFlash2, Geometry
from tools.spec_train.segment import Store


@pytest.fixture
def exports(tmp_path):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    g = Geometry(hidden=64, heads=4, kv_heads=2, layers=1, taps=(19,), vocab=48,
                 mask_id=47, rank=8, window=8)
    store = Store(tmp_path / 'replay')
    rows = [Trace((i // 48, i % 48), (1, 1), vocab_size=g.vocab, public=True) for i in range(1000)]
    train, held = dedup.split(rows)
    for trace in train[:1] + held[:55]:
        store.append(trace, np.zeros((1, 1, 1, 4, 64), dtype='<u2'), window=8)
    head = torch.zeros(48, 64)
    head[1], head[2] = 1, -1
    model = DFlash2(g, torch.ones_like(head), head, public=True)
    safe.save_file({'model.embed_tokens.weight': model.embedding, 'lm_head.weight': head},
                   tmp_path / 'target', metadata={'crucible_provenance': 'public'})
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # All seeds have the same embedding. Flip the top token from 2 to 1.
        for folder, sign in [('old', -1), ('new', 1)]:
            model.norm.weight.fill_(sign)
            artifacts.export_weights(model, tmp_path / folder, steps=3, dataset=store.identity,
                                     target=artifacts.target_digest(model), model_fingerprint='0' * 32)
    yield g, store
    torch.set_num_threads(before)


def test_real_replay_and_held_out_indices(exports, tmp_path):
    g, store = exports
    a, b = [offline.inspect(tmp_path / name, g) for name in ('old', 'new')]
    result, indices = offline.screen(a, b, store, tmp_path / 'target', 'cpu')
    assert result == {'active': 1, 'candidate': 2.5}
    assert indices == list(range(1, 56))
    with pytest.raises(ValueError, match='Gate 1'):
        offline.screen(b, a, store, tmp_path / 'target', 'cpu')
    with pytest.raises(ValueError, match='dataset'):
        offline.screen(a, b, Store(tmp_path / 'empty'), tmp_path / 'target', 'cpu')


@pytest.mark.parametrize('value', [2.04999, float('nan'), float('inf'), True])
def test_offline_threshold(value):
    offline.check_gain(2, 2.05)
    with pytest.raises(ValueError):
        offline.check_gain(2, value)


def parity(spec):
    token = 'a' * 64
    arms = [dict(spec=k, hashes=[token], concurrency=1, draft_n=[k]) for k in (0, spec)]
    return dict(temperature=0, token_digest=token, arms=arms)


def test_greedy_temperature_requires_numeric_zero():
    for value in (0, 0.0):
        serving.check_parity(dict(parity(7), temperature=value), 7)
    for value in (False, True, '0', None, 0.01):
        with pytest.raises(ValueError, match='greedy reference'):
            serving.check_parity(dict(parity(7), temperature=value), 7)


@pytest.mark.parametrize('spec', [5, 7])
def test_full_depth_greedy_parity(spec):
    serving.check_parity(parity(spec), spec)
    for field, value in [('spec', spec - 1), ('hashes', []), ('hashes', ['b' * 64]),
                         ('draft_n', [0]), ('concurrency', 0)]:
        report = parity(spec)
        report['arms'][1][field] = value
        with pytest.raises(ValueError):
            serving.check_parity(report, spec)
    report = parity(spec)
    report['arms'].pop(0)
    with pytest.raises(ValueError):
        serving.check_parity(report, spec)


@pytest.mark.parametrize('change', [{'mean_kl': 1e-18}, {'mean_kl': False}, {'positions': 0},
                                    {'mean_kl': float('nan')}, {'top1_agree': 0.9999}])
def test_target_kld(change):
    metrics = dict(positions=64, mean_kl=0.0, max_kl=0.0, top1_agree=1)
    serving.check_kld(metrics)
    with pytest.raises(ValueError):
        serving.check_kld({**metrics, **change})


def sample(n=55, *, steps=60, ms=10.0):
    return [dict(index=i, tokens=128, step_ms=[ms] * steps) for i in range(n)]


def compare(a, b):
    return serving.compare([a, b, b, a], list(range(len(a))), 7)


def test_abba_resamples_paired_prompts_not_waves():
    a, b = sample(steps=64), sample()
    result = compare(a, b)
    assert result['ci95'] == pytest.approx([128 / 60 - 2] * 2)
    assert result['active']['tok_s'] == 200
    assert result['candidate']['p95_step_ms'] == 10
    # The point estimate improves, but three prompts account for the entire gain.
    sparse = sample(steps=64)
    sparse[:3] = sample(3, steps=32)
    with pytest.raises(ValueError, match='interval'):
        compare(a, sparse)
    with pytest.raises(ValueError, match='interval'):
        serving.compare([a, b, sample(steps=72), a], list(range(55)), 7)


@pytest.mark.parametrize('n', [0, 54, 101])
def test_benchmark_size(n):
    with pytest.raises(ValueError):
        compare(sample(n, steps=64), sample(n))


def test_latency_throughput_gain_and_bad_pairs():
    a = sample(steps=64)
    for b in [sample(steps=63), sample(ms=10.5, steps=62), sample(ms=10.51, steps=52),
              sample(ms=float('inf')), sample(ms=0), sample(steps=0), sample(steps=1), sample(54)]:
        with pytest.raises(ValueError):
            compare(a, b)
    for change in [{'index': 1}, {'tokens': 127}, {'step_ms': [True] * 60}]:
        b = sample()
        b[0].update(change)
        with pytest.raises(ValueError):
            compare(a, b)


RUNNER = '''import json, os, sys
from pathlib import Path
root = Path(__file__).parent
req = json.load(sys.stdin)
stage = req['stage']
assert req['spec'] == 7 and req['family'] == 'dflash2'
assert req['draft_args'] == ['--dflash', str(Path(req['artifact']).parent)]
assert Path(req['artifact']).is_file()
with (root / 'calls').open('a') as log:
    print(stage, req['sha256'], file=log)
if stage == 'parity':
    assert os.environ['CRUCIBLE_EXACT'] == '1'
    assert '--parity-only' in req['args'] and '--require-dflash' in req['args']
    arms = [dict(spec=k, hashes=['a'*64], concurrency=1, draft_n=[k]) for k in (0, 7)]
    result = dict(temperature=0, token_digest='a'*64, arms=arms)
elif stage == 'kld':
    assert os.environ['CRUCIBLE_EXACT'] == '1'
    result = dict(positions=64, mean_kl=0.0, max_kl=0.0, top1_agree=1)
else:
    assert 'CRUCIBLE_EXACT' not in os.environ
    assert stage == 'bench' and req['indices'] == list(range(1, 56))
    steps = 64 if req['arm'] == 'A' else 60
    result = [dict(index=i, tokens=128, step_ms=[10]*steps) for i in req['indices']]
print(json.dumps(dict(result=result, nonce=req['nonce'], sha256=req['sha256'])))
'''


def executable(path, source):
    path.write_text(f'#!{sys.executable}\n' + source)
    path.chmod(0o700)
    return str(path)


def test_cli_promotes_then_detects_restart(exports, tmp_path, monkeypatch, capsys):
    g, _ = exports
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('CRUCIBLE_EXACT', '1')
    runner = executable(tmp_path / 'measure', RUNNER)
    executable(tmp_path / 'kiln', '''import sys
assert sys.argv[1:] == ['switch', 'demo', '--reload-draft']
''')
    executable(tmp_path / 'systemctl', '''import json, os, sys
from pathlib import Path
assert 'demo.service' in sys.argv
root = Path(__file__).parent / 'drafts/demo'
active = json.loads((root / 'active.json').read_text())
print('ActiveState=active')
print('InvocationID=' + (os.environ.get('INSTANCE', active['run_id']) if (root / 'previous.json').exists()
                          and active != json.loads((root / 'previous.json').read_text()) else active['run_id']))
''')
    db = tmp_path / 'kiln.db'
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute('CREATE TABLE requests (profile, ts_start, ts_end, source, spec_rounds, draft_accepted, draft_proposed, series_done)')
        conn.executemany("INSERT INTO requests VALUES ('demo', ?, ?, 'gateway', 10, 10, 30, 1)", [(i, i) for i in range(50)])
    common = ['--profile', 'demo', '--store', str(tmp_path / 'drafts')]
    root = tmp_path / 'drafts/demo'
    assert gate.main(['init', *common, '--draft', str(tmp_path / 'old')], geometry=g) == 0
    original = (root / 'active.json').read_bytes()
    state = tmp_path / 'kiln-state.json'
    state.write_text(json.dumps(dict(state='ready', profile='demo')))
    args = ['promote', *common, '--draft', str(tmp_path / 'new'), '--runner', runner,
            '--replay', str(tmp_path / 'replay'), '--target', str(tmp_path / 'target'),
            '--kiln-db', str(db), '--unit', 'demo.service', '--kiln-state', str(state), '--once']
    assert gate.main(args, geometry=g) == 0
    assert (root / 'previous.json').read_bytes() == original
    a, b = [json.loads((root / name).read_bytes())['sha256'] for name in ('previous.json', 'active.json')]
    assert (tmp_path / 'calls').read_text().splitlines() == [
        f'parity {b}', f'kld {b}', f'bench {a}', f'bench {b}', f'bench {b}', f'bench {a}']
    monkeypatch.setenv('INSTANCE', 'b' * 32)
    assert gate.main(['watch', *common, '--once']) == 1
    assert (root / 'active.json').read_bytes() == original
    assert 'restart' in capsys.readouterr().out


@pytest.mark.parametrize('source', ["print('{}')", "print('not JSON')", 'raise SystemExit(2)',
                                   "print('{\"result\":0,\"result\":1}')"])
def test_runner_fails_closed(tmp_path, source):
    runner = executable(tmp_path / 'bad', source)
    with pytest.raises(ValueError):
        serving.run(runner, {'stage': 'parity', 'sha256': 'a' * 64})


def test_decimal_gain_boundary():
    offline.check_gain(1.1, 1.15)
    with pytest.raises(ValueError):
        offline.check_gain(1.1, 1.1499999)


def test_changed_or_linked_export_cannot_be_installed(exports, tmp_path):
    from tools.spec_train.drafts import Drafts

    g, _ = exports
    store = Drafts('demo', tmp_path / 'drafts')
    folder = tmp_path / 'new'
    draft = offline.inspect(folder, g)
    weights = folder / 'model.safetensors'
    moved = weights.rename(folder / 'real')
    weights.symlink_to(moved)
    with pytest.raises(OSError):
        offline.inspect(folder, g)
    moved.replace(weights)
    with weights.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError):
        store.initialize(draft)
    assert not (store.root / 'active.json').exists()
    with pytest.raises(ValueError):
        offline.inspect(folder, g)


def test_bad_kld_stops_before_benchmark_or_swap(exports, tmp_path, capsys):
    g, _ = exports
    root = tmp_path / 'versions'
    runner = executable(tmp_path / 'reject', RUNNER.replace('mean_kl=0.0', 'mean_kl=1e-15'))
    common = ['--profile', 'demo', '--store', str(root)]
    assert gate.main(['init', *common, '--draft', str(tmp_path / 'old')], geometry=g) == 0
    original = (root / 'demo/active.json').read_bytes()
    args = ['promote', *common, '--draft', str(tmp_path / 'new'), '--runner', runner,
            '--replay', str(tmp_path / 'replay'), '--target', str(tmp_path / 'target'),
            '--kiln-db', str(tmp_path / 'absent'), '--unit', 'demo.service', '--once']
    assert gate.main(args, geometry=g) == 1
    assert 'Gate 2' in capsys.readouterr().err
    assert [s.split()[0] for s in (tmp_path / 'calls').read_text().splitlines()] == ['parity', 'kld']
    assert (root / 'demo/active.json').read_bytes() == original
    assert not (root / 'demo/previous.json').exists()


def test_runner_rejects_stale_or_mismatched_evidence(tmp_path):
    for field in ('nonce', 'sha256'):
        runner = executable(tmp_path / 'wrong', f'''import json, sys
req = json.load(sys.stdin)
req[{field!r}] = 'stale'
print(json.dumps(dict(req, result=1)))
''')
        with pytest.raises(ValueError, match='Unmatched'):
            serving.run(runner, {'stage': 'bench', 'sha256': 'a' * 64})
