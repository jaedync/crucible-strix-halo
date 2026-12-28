# SPDX-License-Identifier: Apache-2.0
"""Disposable miniature vocabulary with real cohort sizes and binary layouts."""
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from test_kld_behavior import captured_records, prompt_bytes, prompt_pins
from test_kld_manifest import bundle, seal
from tools.kld_reference import corpus
from tools.kld_reference.schema import canonical, parse, sha
from tools.qualification import kld_inputs, kld_manifest, kld_metrics as metrics, kld_rows as rows
from tools.qualification.kld_behavior import TOKEN_CAPS


def _lines(records):
    return b''.join(canonical(item)+bytes([10]) for item in records)


def _inputs():
    cases = corpus.generate('qwen4', repo=None)
    tokens, categories, ordered, positions = [], [], [], []
    count = 0
    for case in cases:
        length = case['target_len'] or 64
        ids = (np.arange(length+8) % 250).astype('<u4')
        tokens.append(ids.tobytes())
        spans = [[i, i+1] for i in range(len(case['image_specs']))]
        axes = [[i, i, i] for i in range(length+7)] if spans else None
        case.update(prefix_len=length, ids_offset=count, ids_count=len(ids), expected_spans=spans, axes=axes)
        count += len(ids)
        for step in range(8):
            pos = kld_inputs.position(case, ids, step)
            positions.append(pos)
            ordered.append(kld_inputs.row(case, ids, pos))
            categories.append(case['category'])
    return cases, b''.join(tokens), ordered, positions, categories


def _scores(vocab, ordered, positions, categories):
    x = np.zeros((len(ordered), vocab), '<f4')
    x[::2, 0] = 20
    scores = metrics.score(x, x, x, [key.label for key in ordered])
    flags = metrics.regimes(scores['entropy'], categories, np.arange(len(x))%8/10)
    anchors = set(rows.anchor_ids(categories))
    for i, pos in enumerate(positions):
        bits = sum(int(flags[k][i]) << bit for bit, k in enumerate(('syntax', 'fork', 'router')))
        pos.update(H_nats=float(scores['entropy'][i]), regime_bits=bits, anchor=i in anchors,
                   route_gap=(i%8)/10, route_k=8, route_visit=1, route_ids=[1, 2])
    return x, {key: value.tolist() for key, value in scores.items()}


def _controls(data, key):
    receipt = dict(schema=1, status='verified', calibration_sha256='6'*64, corpus_id=data['corpus_id'],
                   tokenizer_sha256=data['source']['tokenizer_sha256'], pack_sha256=data['pack_sha256'],
                   hits=0, records=50, calibration_windows=250, windows=500)
    producer = dict(schema=1, implementation='upstream', source_sha256=sha(canonical(data['source'])),
                    corpus_id=data['corpus_id'], precision_pair=['native', 'fp32'], repeatable=True,
                    independent=True, prefix_parity=True, behavior_solvable=True, behavior_prompts=prompt_pins())
    noise = [dict(row_id=i, native_top1=0, fp32_top1=0, top1_flip=False, repeatable=True,
                  kl_native_fp32=0., kl_fp32_native=0., max_error=0., route_changes=0) for i in range(1024)]
    return {'controls/producer.json': canonical(producer),
            'controls/noise.jsonl': _lines(noise),
            'controls/exclusion.json': canonical(dict(receipt, signature=key.sign(canonical(receipt)).hex()))}


def _prompts():
    items, count = [], 0
    for i, (raw, pin) in enumerate(zip(prompt_bytes(), prompt_pins(), strict=True)):
        size = len(raw)//4
        items.append(dict(index=i, ids_offset=count, ids_count=size, prompt_sha256=pin, cap=TOKEN_CAPS[i//8],
                          stop_ids=[200], specials=[[2, '<2>']]))
        count += size
    return {'behavior.jsonl': _lines(items), 'behavior.u32': b''.join(prompt_bytes())}


def _faults(data, signer):
    reasons = dict(scale='scale changed the logit distribution', expert='selected expert changed',
                   position='position ID changed', image_span='image span missing', byte='reference SHA-256 mismatch')
    failures = {k: dict(observed=v, mutant_sha256=sha(k.encode())) for k, v in reasons.items()}
    body = dict(schema=1, implementation='upstream', family=data['family'], failures=failures,
                corpus_id=data['corpus_id'], source_sha256=sha(canonical(data['source'])),
                producer_sha256=data['files']['controls/producer.json']['sha256'],
                reference_sha256=data['files']['full/reference.kld']['sha256'])
    return canonical(dict(body, signature=signer.sign(canonical(body)).hex()))


def replay_pack(tmp_path, monkeypatch, *, pack='2'*64, build='9'*64, source=None, tower='3'*64):
    root, lock, data = bundle(tmp_path, monkeypatch)
    data['source'].update(source or {})
    data.update(pack_sha256=pack, build_sha256=build, tower=tower)
    files = data['files']
    def put(name, raw):
        (root/name).write_bytes(raw)
        files[name].update(size=len(raw), sha256=sha(raw))
    cases, tokens, ordered, positions, categories = _inputs()
    put('cases.jsonl', _lines(cases))
    put('ids.u32', tokens)
    for name, raw in _prompts().items():
        put(name, raw)
    data['corpus_id'] = kld_manifest.corpus_id(files)
    native, scores = _scores(data['V'], ordered, positions, categories)
    put('positions.jsonl', _lines(positions))
    key = Ed25519PrivateKey.generate()
    for name, raw in _controls(data, key).items():
        put(name, raw)
    work = tmp_path/'work'
    work.mkdir()
    rows.write_compact(work, native, native, categories)
    for path in (work/'compact').iterdir():
        put('compact/'+path.name, path.read_bytes())
    header = [sha(canonical(data['source'])), data['corpus_id'], data['source']['vocabulary_sha256']]
    for role, name in enumerate(('full/reference.kld', 'results/ship.kld', 'results/exact.kld'), 1):
        producer = files['controls/producer.json']['sha256'] if role == 1 else data['build_sha256']
        hashes = tuple(bytes.fromhex(h) for h in [*header, producer])
        path = work/str(role)
        rows.write_rows(path, role, hashes, ordered, native, vocab=data['V'])
        put(name, path.read_bytes())
    identity = {k: data[k] for k in ('family', 'pack_sha256', 'trunk', 'tower', 'kv_profile', 'corpus_id')}
    identity.update(schema=1, protocol_version='1', upstream_commit=data['source']['upstream_commit'],
                    reference_sha256=files['full/reference.kld']['sha256'])
    put('controls/baseline.json', canonical(dict(identity, row_ids=list(range(1024)), build_sha256='a'*64,
                                                 scores=scores)))
    put('results/behavior.json', canonical(captured_records('full')))
    put('results/receipt.json', canonical(dict(identity, build_sha256=data['build_sha256'], scope='full',
                                              rows=1024, passed=True, means=dict.fromkeys(metrics.DIRECTIONS, 0.))))
    signer = Ed25519PrivateKey.generate()
    put('controls/faults.json', _faults(data, signer))
    seal(root, lock, data, pack)
    reviewed = parse(lock.read_bytes())
    reviewed['entries'][0]['exclusion_key'] = key.public_key().public_bytes_raw().hex()
    reviewed['entries'][0]['producer_key'] = signer.public_key().public_bytes_raw().hex()
    lock.write_bytes(canonical(reviewed))
    return root, lock
