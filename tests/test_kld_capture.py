# SPDX-License-Identifier: Apache-2.0
import copy

import numpy as np
import pytest

from tools.qualification import kld_inputs as inputs, kld_rows as rows


@pytest.mark.parametrize('row_id', [False, 0.0])
def test_noise_row_id_is_an_integer(monkeypatch, row_id):
    from types import SimpleNamespace
    from tools.qualification import kld_replay
    item = dict(row_id=row_id, native_top1=0, fp32_top1=0, top1_flip=False, repeatable=True,
                route_changes=0, kl_native_fp32=0., kl_fp32_native=0., max_error=0.)
    monkeypatch.setattr(inputs, 'lines', lambda *args: [item])
    with pytest.raises(ValueError, match='Precision'):
        kld_replay._noise(SimpleNamespace(vocab=2), [0])


def test_conditioning_identity_and_fixed_labels():
    case = dict(case_id=1, prefix_len=4, family='qwen4', category='tool_calling_and_json',
                messages=[dict(role='user', content='Read both values')], tools=['a', 'b'],
                image_specs=[], expected_spans=[], render_options={'frame': 'native'})
    ids = np.arange(12, dtype='<u4')
    positions = [inputs.position(case, ids, step) for step in range(8)]
    keys = [inputs.row(case, ids, data) for data in positions]
    assert [key.label for key in keys] == list(range(4, 12))
    assert [key.visible for key in keys] == list(range(4, 12))
    assert keys[0].phase == 0 and keys[-1].phase == 1
    ids[5] = 55
    assert inputs.row(case, ids, positions[0]) == keys[0]
    for i in (1, 2):
        with pytest.raises(ValueError):
            inputs.row(case, ids, positions[i])
    ids[5] = 5
    assert inputs.row(dict(case, tools=['b', 'a']), ids, positions[0]) != keys[0]
    for mutant in (np.roll(ids, 1), np.r_[np.uint32(0), ids[:-1]]):
        with pytest.raises(ValueError):
            inputs.row(case, mutant, positions[0])
    for field, value in [('mask', 'visible_all'), ('position_map_sha256', 'e'*64),
                         ('case_id', 2), ('row_id', 2), ('label', 1), ('visible', 3)]:
        with pytest.raises(ValueError):
            inputs.row(case, ids, dict(positions[0], **{field: value}))


def test_ordered_pixels_and_spans():
    case = dict(case_id=0, prefix_len=5, family='qwen4', category='multimodal_vision',
                messages=[{'role': 'user'}], tools=[], render_options={},
                image_specs=[{'sha256': 'a'*64}, {'sha256': 'b'*64}], expected_spans=[[1, 2], [2, 3]])
    ids = np.arange(13, dtype='<u4')
    position = inputs.position(case, ids, 0)
    baseline = inputs.row(case, ids, position)
    assert isinstance(baseline, rows.Row)
    changed = copy.deepcopy(case)
    changed['image_specs'].reverse()
    with pytest.raises(ValueError):
        inputs.row(changed, ids, position)
    altered = dict(case, expected_spans=[[0, 1], [1, 3]])
    assert inputs.row(altered, ids, position).conditioning != baseline.conditioning


def test_actual_visible_rotary_coordinates():
    case = dict(case_id=0, prefix_len=4, family='qwen4', category='multimodal_vision',
                messages=[{'role': 'user'}], tools=[], render_options={}, axes=[[i, i, i] for i in range(11)],
                image_specs=[{'sha256': 'a'*64}], expected_spans=[[1, 2]])
    ids = np.arange(12, dtype='<u4')
    position = inputs.position(case, ids, 0)
    original = inputs.row(case, ids, position)
    case['axes'][4][1] += 1
    assert inputs.row(case, ids, position) == original
    case['axes'][1][2] += 1
    assert inputs.row(case, ids, inputs.position(case, ids, 0)) != original
    with pytest.raises(ValueError):
        inputs.row(case, ids, position)


def test_stream_key_tracks_the_consumed_axes():
    from dataclasses import replace
    from tools.kld_reference import freeze, stream
    case = freeze.control_case()
    axes = [(i, i, i) for i in range(len(case.ids)-1)]
    native = stream.capture(freeze.TinyModel(), [replace(case, axes=tuple(axes))])
    axes[case.prefix_len] = (5, 4, 3)
    changed = stream.capture(freeze.TinyModel(), [replace(case, axes=tuple(axes))])
    assert native.keys[0] == changed.keys[0]
    assert native.keys[1] != changed.keys[1]


def test_routing_contract():
    item = dict(route_gap=.1, route_k=8, route_ids=[1, 2], route_visit=0)
    assert inputs.route('qwen4', item) == .1
    for bad in (dict(route_ids=[2, 2]), dict(route_gap=-1), dict(route_k=10), dict(route_visit=-1)):
        with pytest.raises(ValueError):
            inputs.route('qwen4', dict(item, **bad))
    with pytest.raises(ValueError):
        inputs.route('muse_glimmer', item)
    assert inputs.route('muse_glimmer', dict.fromkeys(item)) is None
