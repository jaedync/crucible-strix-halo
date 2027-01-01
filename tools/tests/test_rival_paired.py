"""A matched comparison requires the same prompts, reference, and tasks."""
import json
import math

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
    assert result['quality']['ci95'] == pytest.approx([-.1, -.1])
    assert result['accuracy']['left_only'] == 2
    assert result['accuracy']['right_only'] == 0
    assert result['accuracy']['delta'] == pytest.approx(2/3)
    assert result['by_kind']['math']['count'] == 3
    assert result['same_direction'] is True
    assert result['speed']['ar']['paired_ratio'] == 4  # Not the ratio of medians.
    assert result['speed']['ar']['pairs'] == 3


def test_order_tie_and_disagreement():
    a, b = pair()
    b['tasks'] = list(reversed(a['tasks']))
    b['quality'].reverse()
    assert paired.compare(a, b)['same_direction'] is None
    a['tasks'] = [dict(x, passed=False) for x in a['tasks']]
    assert paired.compare(a, b)['same_direction'] is False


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
])
def test_bad_record(section, field, value):
    a, b = pair()
    b[section][0][field] = value
    with pytest.raises(ValueError):
        paired.compare(a, b)


@pytest.mark.parametrize(('key', 'value'), [('reference_sha256', 'c'*64), ('family', 'other'), ('label', 'a')])
def test_bad_identity(key, value):
    a, b = pair()
    b[key] = value
    with pytest.raises(ValueError):
        paired.compare(a, b)
