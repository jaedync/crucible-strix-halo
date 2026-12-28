# SPDX-License-Identifier: Apache-2.0
"""Shared CPU replay for an offline driver and a pinned public result."""
import math

import numpy as np

from tools.kld_reference import evidence, exclude
from tools.kld_reference.schema import canonical, digest, keys, require, sha
from . import kld_inputs as inputs, kld_metrics as metrics, kld_policy as policy, kld_rows as rows
from .kld_behavior import TOKEN_CAPS, VISIBLE_IDS, grade_suite, validate_captures, validate_prompts
from .kld_manifest import TEXT_RANKS


def _tokens(item, vocab, text_ranks):
    stops, specials = item['stop_ids'], item['specials']
    require(isinstance(stops, list) and stops and all(type(i) is int and 0 <= i < vocab for i in stops)
            and len(set(stops)) == len(stops), 'Invalid stop IDs')
    require(isinstance(specials, list), 'Expected a list of special tokens')
    seen = set()
    for pair in specials:
        require(isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and 0 <= pair[0] < vocab
                and pair[0] not in text_ranks and pair[0] not in seen
                and isinstance(pair[1], str) and pair[1], 'Invalid special token')
        seen.add(pair[0])


def _prompts(bundle, pins):
    """Bind each behavior pin to the frozen prompt IDs that the driver feeds."""
    validate_prompts(pins)
    text_ranks = TEXT_RANKS.get(bundle.identity['family'], ())
    raw, offset = bundle.payload('behavior.u32'), 0
    ids = np.frombuffer(raw, '<u4')
    require(ids.size and ids.max() < bundle.vocab, 'Behavior token outside logical vocabulary')
    for index, item in enumerate(inputs.lines(bundle, 'behavior.jsonl', 24)):
        keys(item, ('index', 'ids_offset', 'ids_count', 'prompt_sha256', 'cap', 'stop_ids', 'specials'))
        count = item['ids_count']
        require(all(type(item[k]) is int for k in ('index', 'ids_offset', 'ids_count', 'cap'))
                and item['index'] == index and item['ids_offset'] == offset
                and 0 < count <= min(VISIBLE_IDS, len(ids)-offset)
                and item['cap'] == TOKEN_CAPS[index//8], 'Invalid behavior prompt')
        require(index < 16 or count == VISIBLE_IDS, 'Invalid recall prompt length')
        _tokens(item, bundle.vocab, text_ranks)
        require(item['prompt_sha256'] == pins[index] == sha(raw[4*offset:4*(offset+count)]),
                'Behavior prompt differs from its pin')
        offset += count
    require(offset == len(ids), 'Trailing behavior IDs')


def _controls(bundle):
    data, entry = bundle.manifest, bundle.entry
    body = bundle.document('controls/producer.json')
    _prompts(bundle, body.pop('behavior_prompts', None))
    expected = dict(schema=1, implementation='upstream', source_sha256=sha(canonical(data['source'])),
                    corpus_id=data['corpus_id'], precision_pair=['native', 'fp32'], repeatable=True,
                    independent=True, prefix_parity=True, behavior_solvable=True)
    require(canonical(body) == canonical(expected), 'Incomplete independent producer checks')
    evidence.verify_fault_receipt(entry['producer_key'], bundle.document('controls/faults.json'), data)
    expected = dict(corpus_id=data['corpus_id'], tokenizer_sha256=data['source']['tokenizer_sha256'],
                    pack_sha256=data['pack_sha256'], calibration_sha256=entry['calibration_sha256'])
    exclude.verify_receipt(bundle.document('controls/exclusion.json'), entry['exclusion_key'], expected)
    return dict(producer='upstream', faults=True, exclusion='verified')


def _noise(bundle, native_ids, fp32_ids=None, bounds=None):
    records = inputs.lines(bundle, 'controls/noise.jsonl')
    numeric = ('kl_native_fp32', 'kl_fp32_native', 'max_error')
    for i, item in enumerate(records):
        keys(item, ('row_id', 'native_top1', 'fp32_top1', 'top1_flip', 'repeatable', 'route_changes', *numeric))
        a, b = item['native_top1'], item['fp32_top1']
        require(type(item['row_id']) is int and item['row_id'] == i
                and item['repeatable'] is True and item['top1_flip'] is (a != b)
                and type(a) is int and a == native_ids[i] and type(b) is int and 0 <= b < bundle.vocab
                and (fp32_ids is None or b == fp32_ids[i]), 'Precision control top IDs differ')
        require(all(type(item[k]) in (float, int) and math.isfinite(item[k]) and item[k] >= 0 for k in numeric)
                and type(item['route_changes']) is int and item['route_changes'] >= 0, 'Invalid precision metrics')
        drift = item['max_error']
        require((drift > 0 or a == b) and max(item['kl_native_fp32'], item['kl_fp32_native']) <= 2*drift+1e-10,
                'Impossible precision drift')
        if bounds is not None:
            for key, bound in [('kl_native_fp32', 'lower_bound'), ('kl_fp32_native', 'reverse_lower_bound'),
                               ('max_error', 'min_max_error')]:
                require(item[key]+1e-10 >= bounds[i][bound], f'Invalid precision bound at row {i}')
    return dict(flips=sum(item['top1_flip'] for item in records),
                mean_native_fp32=math.fsum(item['kl_native_fp32'] for item in records)/len(records))


def _regimes(meta, positions, entropy):
    flags = metrics.regimes(entropy, meta['categories'], meta['gaps'])
    bits = np.zeros(len(positions), int)
    for bit, name in enumerate(('syntax', 'fork', 'router')):
        if flags[name] is not None:
            bits |= flags[name].astype(int) << bit
    require(all(abs(rec['H_nats']-h) <= 1e-10 and type(rec['regime_bits']) is int and rec['regime_bits'] == code
                for rec, h, code in zip(positions, entropy, bits, strict=True)), 'Reference regimes differ')


def _compact(bundle, meta, positions):
    native, fp32, anchors = rows.read_compact(bundle.root, meta['categories'], bundle.vocab)
    bounds = [metrics.compact_grouped(a, b) for a, b in zip(native, fp32)]
    noise = _noise(bundle, native['ids'][:, 0], fp32['ids'][:, 0], bounds)
    # H(full) = H(head plus one tail bucket) + mass * H(tail conditional).
    logp, mass = native['logp'], native['tail_mass']
    entropy = -np.sum(np.exp(logp)*logp, axis=1) + mass*native['tail_entropy_conditional']
    positive = mass > 0
    entropy[positive] -= mass[positive]*np.log(mass[positive])
    _regimes(meta, positions, entropy)
    lower_bound = math.fsum(row['lower_bound'] for row in bounds)/len(bounds)
    return dict(scope='compact_audit', rows=len(native), anchors=len(anchors), release=False,
                passed=True, noise=noise, precision_lower_bound=lower_bound)


def _identities(bundle):
    data = bundle.manifest
    shared = {k: data[k] for k in ('family', 'pack_sha256', 'trunk', 'tower', 'kv_profile', 'corpus_id')}
    return dict(shared, schema=1, protocol_version=bundle.entry['protocol_version'],
                upstream_commit=bundle.entry['upstream_commit'], reference_sha256=data['files']['full/reference.kld']['sha256'])


def _baseline(bundle):
    control = bundle.document('controls/baseline.json')
    scores = keys(control.pop('scores'), policy.METRICS)
    digest(control.pop('build_sha256'))
    require(canonical(control) == canonical(dict(_identities(bundle), row_ids=list(range(1024)))),
            'Wrong baseline or row order')
    result = {k: np.asarray(v) for k, v in scores.items()}
    policy._validate_scores(result, 1024)
    return result


def _receipt(bundle, result):
    record = bundle.document('results/receipt.json')
    means = keys(record.pop('means'), metrics.DIRECTIONS)
    expected = dict(_identities(bundle), build_sha256=bundle.manifest['build_sha256'], scope='full',
                    rows=1024, passed=result['passed'])
    require(canonical(record) == canonical(expected), 'Published identity or verdict differs')
    overall = result['summary']['overall']
    require(all(type(v) in (float, int) and abs(overall[k]['mean']-v) <= 1e-12 for k, v in means.items()),
            'Published mean differs')


def _matrix(bundle, name, role, ordered):
    return rows.read_rows(bundle.root/name, role, bundle.hashes(role), ordered, vocab=bundle.vocab)


def _full(bundle, scope, ordered, meta, positions, capture, evidence):
    reference = _matrix(bundle, 'full/reference.kld', rows.NATIVE, ordered)
    noise = _noise(bundle, reference.argmax(axis=1))
    baseline = _baseline(bundle)
    quick = meta.pop('quick')
    if scope == 'smoke_only':
        require(capture is not None, 'A smoke run requires fresh capture')
        ordered = tuple(key for key, use in zip(ordered, quick) if use)
        reference = reference[quick]
        baseline = {k: v[quick] for k, v in baseline.items()}
        meta = {k: v[quick] if v is not None else v for k, v in meta.items()}
    if capture:
        ship, diagnostic, behavior = capture(ordered)
    else:
        ship = _matrix(bundle, 'results/ship.kld', rows.SHIP, ordered)
        diagnostic = _matrix(bundle, 'results/exact.kld', rows.EXACT, ordered)
        behavior = bundle.document('results/behavior.json')
    scores = metrics.score(reference, ship, diagnostic, [key.label for key in ordered])
    if scope == 'full':
        _regimes(meta, positions, scores['entropy'])
    pins = bundle.document('controls/producer.json')['behavior_prompts']
    evidence['behavior'] = grade_suite(validate_captures(behavior, scope, pins), scope)
    result = policy.evaluate(scores, baseline, meta, bundle.entry['policy'], bundle.identity, scope, evidence)
    if not capture:
        _receipt(bundle, result)
    result.update(rows=len(ordered), context=67584 if scope == 'full' else 18432, noise=noise,
                  release=bundle.approved and result['release'])
    return result


def verify(bundle, scope, capture=None):
    require(scope in ('full', 'smoke_only', 'compact_audit'), 'Unknown replay scope')
    require(bundle.scope == scope and bundle.capture == (capture is not None), 'Unverified scope')
    bundle.check_snapshot()
    evidence = _controls(bundle)
    ordered, meta, positions = inputs.read(bundle)
    if scope == 'compact_audit':
        result = _compact(bundle, meta, positions)
    else:
        result = _full(bundle, scope, ordered, meta, positions, capture, evidence)
    bundle.check_snapshot()
    return dict(result, identity=bundle.identity, build_sha256=bundle.manifest['build_sha256'],
                dataset_id=bundle.entry['dataset_id'], hf_commit=bundle.entry['hf_commit'],
                policy_sha256=bundle.entry['policy_sha256'],
                trust='repository' if bundle.approved else 'external')
