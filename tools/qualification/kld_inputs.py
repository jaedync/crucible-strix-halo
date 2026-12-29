# SPDX-License-Identifier: Apache-2.0
"""Derive row keys from the frozen input bytes, never from candidate predictions."""
import math
from collections import Counter

import numpy as np

from tools.kld_reference.schema import MIB, bounded, canonical, contained, digest, keys, parse, require, rotary_axes, sha
from tools.kld_reference.stream import position_digest
from . import kld_metrics as metrics, kld_policy as policy, kld_rows as rows

CASE_FIELDS = ('case_id family category cluster_id source_id source_sha256 license generator seed split '
               'messages tools render_options fixture continuation quick target_len image_specs expected_spans '
               'ids_offset ids_count prefix_len axes').split()
ROUTE_FIELDS = ('route_gap', 'route_k', 'route_ids', 'route_visit')
# Native k, routed expert count and logical visits, including repeated Inkling visits.
ROUTERS = dict(qwen4=(8, 256, 40), nemochonk=(10, 512, 72), glm5next=(8, 288, 45),
               deepseekv41=(6, 384, 40), flashnext=(10, 512, 48), inkling2=(8, 128, 48),
               hy4flash=(16, 512, 42))


def position(case, ids, step):
    visible = case['prefix_len']+step
    return dict(case_id=case['case_id'], row_id=case['case_id']*8+step, phase=int(step != 0),
                step=step, visible=visible, label=int(ids[visible]), mask='causal',
                prefix_sha256=sha(ids[:visible].tobytes()),
                position_map_sha256=position_digest(visible, case.get('axes')),
                image_sha256=[image['sha256'] for image in case['image_specs']])


def row(case, ids, data):
    step = data['step']
    require(type(step) is int and 0 <= step < 8, 'Invalid step')
    expected = position(case, ids, step)
    require(canonical(expected) == canonical({k: data[k] for k in expected}),
            f"Input mismatch in case {case['case_id']}")
    fingerprint = rows.conditioning(ids[:data['visible']].tobytes(), bytes.fromhex(data['position_map_sha256']),
                                    data['mask'].encode(), canonical(case['expected_spans']),
                                    canonical(case['render_options']), canonical(case['tools']),
                                    *(bytes.fromhex(h) for h in data['image_sha256']))
    return rows.Row(data['row_id'], data['case_id'], data['visible'], data['label'],
                    policy.categories(case['family']).index(case['category']), data['phase'],
                    len(case['messages'])-1, step, fingerprint)


def route(family, data):
    gap, k, ids, visit = (data[k] for k in ROUTE_FIELDS)
    if family == 'muse_glimmer':
        require(all(value is None for value in (gap, k, ids, visit)), 'Dense model has no routing')
        return None
    expected, count, visits = ROUTERS[family]
    require(type(gap) in (float, int) and 0 <= gap <= 2 and type(k) is int and k == expected
            and type(visit) is int and 0 <= visit < visits and isinstance(ids, list) and len(ids) == 2
            and all(type(i) is int and 0 <= i < count for i in ids) and ids[0] != ids[1], 'Invalid route')
    return gap


def _images(case):
    from tools.kld_reference.corpus_fixtures import raster, SIDE
    images, spans = case['image_specs'], case['expected_spans']
    require(isinstance(images, list) and isinstance(spans, list) and len(images) == len(spans) <= 2
            and bool(images) == (case['category'] == 'multimodal_vision'), 'Image count differs')
    end = 0
    for image, (start, stop) in zip(images, spans):
        keys(image, ('path', 'sha256', 'width', 'height', 'format', 'primitive'))
        require(type(start) is int and type(stop) is int and end <= start < stop <= case['prefix_len'],
                'Invalid image span')
        end = stop
        require(image['width'] == image['height'] == SIDE and image['format'] == 'RGB'
                and image['path'] == f"images/{digest(image['sha256'])}.rgb", 'Image specification differs')
        primitive = keys(image['primitive'], ('kind', 'values'))
        chart = primitive['kind'] == 'chart'
        values = primitive['values']
        require(primitive['kind'] in ('chart', 'invoice', 'order') and isinstance(values, list)
                and len(values) == (4 if chart else 1) and all(isinstance(v, str) and v.isascii()
                    and v.isdecimal() and len(v) <= (2 if chart else 6) for v in values), 'Invalid RGB primitive')
        require(sha(raster(primitive)) == image['sha256'], 'Image digest differs')


def _case(case, index, family, offset):
    keys(case, CASE_FIELDS)
    require(case['family'] == family and type(case['case_id']) is int and case['case_id'] == index
            and case['category'] in policy.categories(family) and type(case['quick']) is bool
            and case['split'] == 'release' and case['seed'] == metrics.SEED
            and case['generator'] in ('kld-corpus-v1', 'kld-corpus-v2'), 'Unexpected case')
    require(isinstance(case['cluster_id'], str) and case['cluster_id'] and case['cluster_id'] == case['source_id']
            and isinstance(case['messages'], list) and case['messages'] and isinstance(case['tools'], list),
            'Missing source cluster or input')
    digest(case['source_sha256'])
    length = case['prefix_len']
    require(all(type(case[k]) is int for k in ('ids_offset', 'ids_count', 'prefix_len'))
            and case['ids_offset'] == offset and case['ids_count'] == length+8, 'Unaligned case offset')
    if case['category'] == policy.LONG:
        require(length == case['target_len'] and length in policy.LENGTHS and case['quick'] == (length <= 16384),
                'Wrong length tier')
    else:
        require(0 < length <= 4096 and case['target_len'] is None, 'Wrong prefix length')
    _images(case)
    rotary_axes(case['axes'], case['ids_count']-1, case['image_specs'])


def _jsonl(raw, count):
    require(raw.count(b'\n') == count and raw.endswith(b'\n'), 'Wrong record count')
    return [parse(line, strict=True) for line in raw.splitlines()]


def read_cases(root, family, vocab, files=None):
    raw, tokens = (bounded(contained(root, name), 16*MIB) for name in ('cases.jsonl', 'ids.u32'))
    if files:
        for name, data in [('cases.jsonl', raw), ('ids.u32', tokens)]:
            require(sha(data) == files[name]['sha256'], 'Corpus changed after verification')
    cases = _jsonl(raw, 128)
    ids = np.frombuffer(tokens, '<u4')
    require(ids.size and ids.max() < vocab, 'Token outside logical vocabulary')
    offset, records, clusters = 0, [], {}
    for i, case in enumerate(cases):
        _case(case, i, family, offset)
        require(case['generator'] == cases[0]['generator'], 'Mixed corpus generators')
        part = ids[offset:offset+case['ids_count']]
        require(len(part) == case['ids_count'], 'Missing IDs')
        offset += len(part)
        member = (case['category'], case['quick'], case['target_len'])
        require(clusters.setdefault(case['cluster_id'], member) == member, 'Split source cluster')
        records.append((case, part))
    require(offset == len(ids), 'Trailing IDs')
    for quick in (False, True):
        cohort = [case for case in cases if not quick or case['quick']]
        expected = dict(zip(policy.categories(family), [16, 16, 24, 24, 24, 24]))
        require(Counter(c['category'] for c in cohort) == {k: v//(2 if quick else 1) for k, v in expected.items()},
                'Wrong category counts')
        require(Counter(c['target_len'] for c in cohort if c['category'] == policy.LONG) ==
                dict.fromkeys(policy.LENGTHS[:2 if quick else 4], 6), 'Incomplete length tiers')
    return records


def lines(bundle, name, count=1024):
    raw = bounded(contained(bundle.root, name), 16*MIB)
    require(sha(raw) == bundle.manifest['files'][name]['sha256'], 'Changed metadata')
    return _jsonl(raw, count)


def read(bundle):
    family = bundle.identity['family']
    cases = read_cases(bundle.root, family, bundle.vocab, bundle.manifest['files'])
    positions = lines(bundle, 'positions.jsonl')
    expected = {*position(*cases[0], 0), *ROUTE_FIELDS, 'H_nats', 'regime_bits', 'anchor'}
    ordered, gaps = [], []
    for index, item in enumerate(positions):
        keys(item, expected)
        require(type(item['row_id']) is int and item['row_id'] == index, 'Position order differs')
        require(type(item['H_nats']) in (float, int) and 0 <= item['H_nats'] <= math.log(bundle.vocab)+1e-10
                and type(item['regime_bits']) is int and 0 <= item['regime_bits'] < 8, 'Invalid regime metadata')
        ordered.append(row(*cases[index//8], item))
        gaps.append(route(family, item))
    meta = {name: np.repeat([c[field] for c, _ in cases], 8) for name, field in
            [('categories', 'category'), ('clusters', 'cluster_id'), ('lengths', 'prefix_len'), ('quick', 'quick')]}
    meta.update(steps=np.arange(1024)%8, row_ids=np.arange(1024), gaps=None if family == 'muse_glimmer' else np.array(gaps))
    anchors = set(rows.anchor_ids(meta['categories']))
    require(all(item['anchor'] is (i in anchors) for i, item in enumerate(positions)), 'Wrong anchor order')
    return tuple(ordered), meta, positions
