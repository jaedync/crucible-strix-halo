"""A matched comparison requires the same prompts, reference, and tasks."""
import json
import math
import random
import subprocess
import sys

import pytest

from tools.rival import paired


def arm(name, wins, kld, speed):
    return dict(label=name, family='model', reference_sha256='a'*64,
                quality=[dict(id=str(i), cluster=str(i//2), nats=x, top1=True) for i, x in enumerate(kld)],
                tasks=[dict(id=str(i), kind='math', passed=x) for i, x in enumerate(wins)],
                speed=[dict(metric='ar', block=i, prompt_sha256='b'*64, tokens=127, rate=x)
                       for i, x in enumerate(speed)])


def pair():
    return (arm('a', [True, True, False], [.1, .1, .2, .2], [4, 8, 2]),
            arm('b', [False, False, False], [.2, .2, .3, .3], [1, 2, 20]))


def test_compare(tmp_path, capsys):
    a, b = pair()
    paths = [tmp_path / name for name in ('left', 'right')]
    for target, obj in zip(paths, (a, b), strict=True):
        target.write_text(json.dumps(obj))
    paired.main(list(map(str, paths)))
    result = json.loads(capsys.readouterr().out)
    assert result['labels'] == ['a', 'b']
    assert result['quality']['clusters'] == 2
    assert result['quality']['delta'] == pytest.approx(-.1)
    assert result['quality']['ci95'] is None
    assert result['quality']['ci95_reason']
    assert result['accuracy']['left_only'] == 2
    assert result['accuracy']['right_only'] == 0
    assert result['accuracy']['delta'] == pytest.approx(2/3)
    assert result['by_kind']['math']['count'] == 3
    assert result['same_direction'] is None
    assert result['speed']['ar']['paired_ratio'] == 4  # Not the ratio of medians.
    assert result['speed']['ar']['pairs'] == 3


def test_order_tie_and_disagreement():
    a, b = pair()
    b['tasks'] = list(reversed(a['tasks']))
    b['quality'].reverse()
    assert paired.compare(a, b)['same_direction'] is None
    a['tasks'] = [dict(x, passed=False) for x in a['tasks']]
    assert paired.compare(a, b)['same_direction'] is None


def test_one_cluster_one_task_and_zero_disagreements():
    a = arm('a', [True], [.9, .5], [1])
    b = arm('b', [False], [.1, .2], [1])
    result = paired.compare(a, b)
    for row in (result['quality'], result['accuracy'], result['by_kind']['math']):
        assert row['ci95'] is None and '8' in row['ci95_reason']
    assert result['accuracy']['mcnemar_p'] == 1
    assert result['same_direction'] is None
    tasks = [({'passed': True, 'id': str(i)}, {'passed': True}) for i in range(100)]
    tied = paired.accuracy(tasks)
    assert tied['ci95'] is None and 'disagree' in tied['ci95_reason']
    assert tied['mcnemar_p'] == 1
    for _, y in tasks[:4]:
        y['passed'] = False
    few = paired.accuracy(tasks)
    assert few['mcnemar_p'] == .125
    assert few['ci95'] == pytest.approx([-.0339777918342, .108747610114])
    assert paired.mcnemar(1, 5) == paired.mcnemar(5, 1) == 14/64


def test_small_cluster_t_and_task_direction():
    # Eight independent cluster means 1..8: standard error sqrt(6/8), seven degrees of freedom.
    a = arm('a', [True]*20, [i for i in range(1, 9) for _ in range(2)], [1])
    b = arm('b', [False]*20, [0]*16, [1])
    result = paired.compare(a, b)
    margin = 2.3646242516 * math.sqrt(.75)
    assert result['quality']['ci95'] == pytest.approx([4.5-margin, 4.5+margin])
    assert result['accuracy']['mcnemar_p'] == 2**-19
    assert result['accuracy']['ci95'] == pytest.approx([2*.0125**(1/20)-1, 1])
    assert result['same_direction'] is False
    a['tasks'], b['tasks'] = b['tasks'], a['tasks']
    assert paired.compare(a, b)['same_direction'] is True
    b['quality'] = [dict(r, nats=4) for r in b['quality']]
    assert paired.compare(a, b)['same_direction'] is None
    b['quality'] = [dict(r, nats=0) for r in b['quality']]
    b['tasks'] = [dict(r, passed=i < 11) for i, r in enumerate(b['tasks'])]
    a['tasks'] = [dict(r, passed=i >= 11) for i, r in enumerate(a['tasks'])]
    assert paired.compare(a, b)['same_direction'] is None


def test_small_unequal_clusters_and_minimum():
    rows = [({'cluster': i, 'nats': float(i % 2)}, {'nats': 0}) for i in range(16)
            for _ in range(1 + i % 2)]
    result = paired.difference(rows, 'nats', 'cluster')
    assert result['delta'] == pytest.approx(2/3)
    # The 16 residual sums are +/-2/3; the mean covers 24 positions, not 16.
    margin = 2.13144955 * (2/3)*16 / (24*math.sqrt(15))
    assert result['ci95'] == pytest.approx([2/3-margin, 2/3+margin])
    assert paired.difference(rows[:10], 'nats', 'cluster')['ci95'] is None
    constant = [(dict(x, nats=1), y) for x, y in rows]
    assert paired.difference(constant, 'nats', 'cluster')['ci95'] is None


@pytest.mark.parametrize('clusters', [8, 64])
def test_roundoff_is_not_cluster_variation(clusters):
    # Unequal cluster sizes round the same decimal difference in different directions.
    rows = [({'cluster': i, 'nats': .1}, {'nats': 0.}) for i in range(clusters)
            for _ in range(1 + i % 4)]
    result = paired.difference(rows, 'nats', 'cluster')
    assert result['ci95'] is None
    assert 'variation' in result['ci95_reason']


def test_unequal_clusters_exact_enumeration(monkeypatch):
    # Each cluster is either one win or three ties. Enumerate all 2**64 type sequences by multiplicity.
    n = 64
    a = arm('a', [True], [], [2])
    b = arm('b', [False], [], [1])
    for cluster in range(n):
        for pos in range(1 if cluster < n//2 else 3):
            row = dict(id=f'{cluster:02}:{pos}', cluster=str(cluster), top1=True)
            a['quality'].append(dict(row, nats=int(cluster < n//2)))
            b['quality'].append(dict(row, nats=0))
    outcomes = [(k/(k + 3*(n-k)), math.comb(n, k)) for k in range(n+1)]

    def quantile(fortieths):
        count = 0
        for value, weight in outcomes:
            count += weight
            if count*40 >= fortieths * 2**n:
                return value
        raise AssertionError('Missing quantile')

    rng = random.Random
    seeds = []

    def capture(seed=None):
        seeds.append(seed)
        return rng(seed)

    monkeypatch.setattr(random, 'Random', capture)
    result = paired.compare(a, b)['quality']
    assert seeds == [1729]
    assert result['delta'] == .25
    assert result['ci95'] == pytest.approx([quantile(1), quantile(39)])
    b['quality'].reverse()
    assert paired.compare(b, a)['quality']['ci95'] == pytest.approx([-quantile(39), -quantile(1)])


def test_metrics_kinds_top1_and_reciprocal_ratios():
    a, b = pair()
    for side, rates in [(a, [2, 1]), (b, [1, 2])]:
        side['speed'].extend(dict(r, metric='batch', rate=v) for r, v in zip(side['speed'][:2], rates))
        side['tasks'][0]['kind'] = 'code'
    a['quality'][0]['top1'] = False
    result = paired.compare(a, b)
    assert result['quality']['top1'] == [.75, 1]
    assert result['by_kind']['code']['count'] == 1
    assert result['by_kind']['math']['count'] == 2
    assert result['speed']['ar']['left_faster'] == 2
    assert result['speed']['batch'] == dict(pairs=2, left_faster=1, paired_ratio=1, min_ratio=.5, max_ratio=2)
    a['speed'][-1]['rate'] = 3
    ab = paired.compare(a, b)['speed']['batch']
    ba = paired.compare(b, a)['speed']['batch']
    assert ab['paired_ratio'] == pytest.approx(math.sqrt(3))
    assert ab['paired_ratio'] * ba['paired_ratio'] == pytest.approx(1)
    assert ab['min_ratio'] * ba['max_ratio'] == pytest.approx(1)


@pytest.mark.parametrize('issue', ['duplicate', 'nested', 'synthetic', 'extra', 'deep', 'bad-label'])
def test_invalid_cli(tmp_path, issue):
    a, b = pair()
    first, second = tmp_path/'left.json', tmp_path/'right.json'
    raw = json.dumps(a)
    bad = {'duplicate': '{"quality": [],' + raw[1:],
           'nested': raw.replace('"passed": true', '"passed": false, "passed": true', 1),
           'synthetic': json.dumps(dict(a, synthetic=True)), 'extra': json.dumps(dict(a, typo=1)),
           'deep': '['*5000 + '0' + ']'*5000, 'bad-label': json.dumps(dict(a, label=''))}
    first.write_text(bad[issue])
    second.write_text(json.dumps(b))
    result = subprocess.run([sys.executable, '-I', paired.__file__, str(first), str(second)],
                            text=True, capture_output=True, timeout=15)
    assert result.returncode == 2, result.stderr
    assert 'error:' in result.stderr and 'Traceback' not in result.stderr and not result.stdout


@pytest.mark.parametrize('key', ['quality', 'tasks', 'speed'])
@pytest.mark.parametrize('problem', ['missing', 'duplicate', 'empty'])
def test_unpaired(key, problem):
    a, b = pair()
    b[key] = {'missing': b[key][1:], 'duplicate': b[key]*2, 'empty': []}[problem]
    with pytest.raises(ValueError):
        paired.compare(a, b)


@pytest.mark.parametrize(('section', 'field', 'value'), [
    ('quality', 'cluster', 'other'), ('quality', 'nats', -1), ('quality', 'nats', math.nan),
    ('quality', 'top1', 1), ('tasks', 'passed', 0), ('tasks', 'kind', 'code'),
    ('speed', 'rate', math.inf), ('speed', 'rate', 0), ('speed', 'prompt_sha256', 'c'*64),
    ('speed', 'tokens', 128), ('speed', 'block', False), ('speed', 'rate', True),
    ('speed', 'metric', ''), ('speed', 'metric', None),
])
def test_bad_record(section, field, value):
    a, b = pair()
    b[section][0][field] = value
    if field == 'metric':
        a[section][0][field] = value
    with pytest.raises(ValueError):
        paired.compare(a, b)


@pytest.mark.parametrize(('key', 'value'), [('reference_sha256', 'c'*64), ('family', 'other'), ('label', 'a')])
def test_bad_identity(key, value):
    a, b = pair()
    b[key] = value
    with pytest.raises(ValueError):
        paired.compare(a, b)
