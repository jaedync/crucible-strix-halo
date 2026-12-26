"""Exercise the KLD wire contract and the frozen position schedule."""
import json
import math
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tools.rival import client, kld, kld_wire, receipts


@pytest.mark.parametrize('auto', [True, False])
@pytest.mark.parametrize('width', [20, 200])
def test_force_http(auto, width):
    prompts = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            prompts.append(body['prompt'])
            if auto:
                body['prompt'] = [1] + body['prompt']
            data = client.Mock().post('completions', body)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
        thread.start()
        try:
            api = client.HTTP(f'http://127.0.0.1:{server.server_port}', 'test')
            assert kld.probe(api) is auto
            prefix = [1] + [1234] * 64
            for extra in ([], [0]):
                _, dist = kld.request(api, prefix + extra, None, 65 if extra else 0,
                                      auto=auto, width=width)
                assert len(dist) == width
        finally:
            server.shutdown()
            thread.join()
    assert len(prompts) == 3 and prompts[0][0] != 1
    assert prompts[1:] == [prefix[int(auto):], prefix[int(auto):] + [0]]


def test_schedule():
    assert len(list(kld.positions())) == 1024
    rows = list(kld.positions('v3'))
    assert rows == list(kld.positions('v3'))
    assert sorted(pid for pid, _ in rows) == list(range(1024))
    assert len({tuple(ids[:65]) for _, ids in rows}) == 16
    for group in range(4):
        prompts = [ids for pid, ids in rows if pid // 256 == group]
        assert Counter(tuple(ids[:65]) for ids in prompts).most_common()[0][1] == 64
        assert [len(p) for p in prompts] == list(range(65, 1086, 4))
        assert all(p[0] == 1 and min(p[1:]) >= 1000 for p in prompts)


@pytest.mark.parametrize('width', [20, 200])
def test_width_and_kl(width):
    ref = {str(i): math.log(.8 / width) for i in range(width)}
    cand = {str(i): math.log(.6 / width) for i in range(width)}
    key = 'prefill_top_logprobs'
    left = {key: ref, 'top_logprobs': width}
    right = {key: cand, 'top_logprobs': width}
    expected = .8 * math.log(4/3) + .2 * math.log(.5)
    assert kld.measure(left, right, 'prefill')[0] == pytest.approx(expected)
    with pytest.raises(ValueError):
        kld.measure(left, {**right, 'top_logprobs': 201 - width}, 'prefill')
    cand.pop('0')
    with pytest.raises(ValueError):
        kld.measure(left, right, 'prefill')


def test_v3_roundtrip(tmp_path):
    for exact in (False, True):
        kld.collect(client.Mock(), tmp_path, None, exact=exact, corpus='v3', width=20)
    path = tmp_path / kld.PAIRS
    result = kld.score(path, tmp_path)
    assert result['dataset_sha256'] != receipts.DATASET
    assert result['top_logprobs'] == 20 and result['bos'] == 'force'
    rows = list(kld.records(path))
    assert all(r['top_logprobs'] == 20 and r['bos'] == 'force' for r in rows)
    assert len({r['document'] for r in rows}) == 16
    for row in rows:
        del row['dataset_sha256']
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError, match='dataset'):
        kld.load_pairs(path, 'bos', paired=True)
    for row in rows:
        row['dataset_sha256'] = kld.V3_PIN
    rows[-1]['top_logprobs'] = 200
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    with pytest.raises(ValueError):
        kld.score(path, tmp_path)


def test_legacy_width():
    row = {'prefill_top_logprobs': {str(i): -4 for i in range(15)}}
    assert kld.measure(row, row, 'prefill')[0] == 0


@pytest.mark.parametrize('count', [2, 5, None, 4.0])
def test_probe_fails_closed(count):
    class BadCount:
        def post(self, endpoint, body):
            return {'usage': {'prompt_tokens': count}}

    with pytest.raises(ValueError, match='probe'):
        kld.probe(BadCount())


@pytest.mark.parametrize('auto', [False, True])
@pytest.mark.parametrize('width', [20, 200])
def test_openai_candidate(auto, width):
    class Rival:
        synthetic = False

        def post(self, endpoint, body):
            prompt = body['prompt']
            usage = {'prompt_tokens': len(prompt) + int(auto), 'cached_tokens': 0,
                     'completion_tokens': body['max_tokens']}
            if body['max_tokens'] == 1:
                return {'usage': usage}
            assert body['logprobs'] == width and 'top_logprobs' not in body
            assert prompt == [1][int(auto):] + [1000] * 64
            dist = {str(i): -2-i for i in range(width)}
            lp = {'tokens': ['0', '0'], 'top_logprobs': [dist, dist]}
            return {'usage': usage, 'choices': [{'logprobs': lp}]}

    api = Rival()
    key = {'pos_id': 0, 'top_logprobs': width, 'auto_bos': kld.probe(api)}
    row = kld.sample(api, [1] + [1000] * 64, key, None, {str(i): i for i in range(width)})
    assert row['prompt_tokens'] == 65 and row['y0_token_id'] == 0
    assert len(row['decode_top_logprobs']) == row['top_logprobs'] == width
    assert 'decode_cached_tokens' not in row


class OpenAIReply:
    synthetic = False

    def __init__(self, content=False):
        self.usage = {'prompt_tokens_details': None, 'cached_tokens': 0, 'completion_tokens': 2}
        self.timings = None
        dist = {str(i): -1.0-i for i in range(20)}
        if content:
            step = {'id': 0, 'top_logprobs': [{'id': int(i), 'logprob': v} for i, v in dist.items()]}
            self.lp = {'content': [step, step]}
        else:
            self.lp = {'tokens': ['0', '0'], 'top_logprobs': [dist, dist]}

    def post(self, endpoint, body):
        usage = {**self.usage, 'prompt_tokens': len(body['prompt'])}
        return {'usage': usage, 'timings': self.timings, 'choices': [{'logprobs': self.lp}]}


@pytest.mark.parametrize('content', [True, False])
def test_rival_roundtrip(tmp_path, monkeypatch, content):
    monkeypatch.setattr(kld, 'token_map', lambda path: {i: str(i) for i in range(20)})
    kld.collect(OpenAIReply(content), tmp_path, None, exact=False, corpus='v3', rival_build='fixture')
    kld.collect(client.Mock(), tmp_path, None, exact=True, corpus='v3')
    result = kld.score(tmp_path / kld.PAIRS, tmp_path)
    assert result['build_id'] == 'fixture'
    for name in receipts.PHASES.values():
        stats = result[name]['rival']['overall']
        assert stats['positions'] == 1024 and stats['kl_mean'] == 0


def read_pair(api):
    return kld_wire.rival_pair(api, [1, 1000], {str(i): i for i in range(20)}, auto=False, width=20)


def test_cache_fallbacks():
    api = OpenAIReply()
    assert read_pair(api)[0] == 0
    api.usage['prompt_tokens_details'] = {'cached_tokens': None}
    assert read_pair(api)[0] == 0
    api.usage['prompt_tokens_details'] = None
    del api.usage['cached_tokens']
    api.timings = {'cache_n': 0}
    assert read_pair(api)[0] == 0
    api.timings = None
    with pytest.raises(ValueError, match='cold'):
        read_pair(api)


@pytest.mark.parametrize('lp', [None, {'tokens': ['0'], 'top_logprobs': [None, {}]},
                                {'tokens': [None], 'top_logprobs': [{}, {}]}, {'content': [None, None]}])
def test_null_logprobs(lp):
    api = OpenAIReply()
    api.usage.pop('prompt_tokens_details')
    api.lp = lp
    with pytest.raises(ValueError):
        read_pair(api)


@pytest.mark.parametrize('ids', [[], [1000, 1001]])
def test_auto_requires_canonical_bos(ids):
    with pytest.raises(ValueError, match='BOS'):
        kld.request(None, ids, None, 0, auto=True)
    with pytest.raises(ValueError, match='BOS'):
        kld_wire.rival_pair(None, ids, {}, auto=True, width=20)


def test_receipt_integer_counts(tmp_path):
    kld.collect(client.Mock(), tmp_path, None, exact=False)
    path = tmp_path / kld.PAIRS
    first, rest = path.read_text().split('\n', 1)
    for field, value in [('prompt_tokens', 65.0), ('cached_tokens', False), ('decode_cached_tokens', 65.0),
                         ('decode_prompt_tokens', 66.0), ('top_logprobs', 20.0)]:
        path.write_text(json.dumps({**json.loads(first), field: value}) + '\n' + rest)
        with pytest.raises(ValueError, match='integer'):
            kld.load_pairs(path, 'bos', paired=True)


def test_failed_upgrade_preserves_partial(tmp_path, monkeypatch):
    path = tmp_path / 'legacy.partial'
    meta = {'dataset_sha256': receipts.DATASET}
    path.write_text(json.dumps(meta) + '\n')
    meta.update(bos='explicit', auto_bos=False, top_logprobs=20, protocol='paired')

    def interrupt(source, target):
        raise KeyboardInterrupt

    monkeypatch.setattr(kld.Path, 'replace', interrupt)
    with pytest.raises(KeyboardInterrupt):
        kld.resume_rows(path, meta)
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == {'dataset_sha256': receipts.DATASET}


def test_reject_short_reply_and_shift():
    class Clamped(client.Mock):
        def post(self, endpoint, body):
            return super().post(endpoint, {**body, 'top_logprobs': 20})

    with pytest.raises(ValueError, match='width'):
        kld.request(Clamped(), [1] + [1000] * 64, None, 0, width=200)
    with pytest.raises(ValueError, match='Cache'):
        kld.request(client.Mock(), [1] + [1000] * 64, None, 0, auto=True)


def test_old_receipts_without_metadata(tmp_path):
    for exact in (False, True):
        kld.collect(client.Mock(), tmp_path, None, exact=exact)
        path = tmp_path / (kld.EXACT.format('bos') if exact else kld.PAIRS)
        rows = list(kld.records(path))
        for row in rows:
            for key in ('bos', 'auto_bos', 'top_logprobs', 'protocol', 'dataset_sha256'):
                del row[key]
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert kld.score(tmp_path / kld.PAIRS, tmp_path)['top_logprobs'] == 20


def test_legacy_resume(tmp_path):
    kld.collect(client.Mock(), tmp_path, None, exact=False)
    path = tmp_path / kld.PAIRS
    row = next(kld.records(path))
    for field in ('bos', 'auto_bos', 'top_logprobs', 'protocol'):
        del row[field]
    pending = path.with_suffix('.jsonl.partial')
    path.rename(pending)
    pending.write_text(json.dumps(row) + '\n')
    kld.collect(client.Mock(), tmp_path, None, exact=False)
    assert len(kld.load_pairs(path, 'bos', paired=True)) == 1024


def test_legacy_short_table():
    class Legacy(client.Mock):
        def post(self, endpoint, body):
            return super().post(endpoint, {**body, 'top_logprobs': 15})

    _, dist = kld.request(Legacy(), [1] * 65, {i: str(i) for i in range(20)}, 0)
    assert len(dist) == 15


@pytest.mark.parametrize('field,value', [('completion_tokens', 0), ('prompt_tokens', 65.0)])
def test_invalid_usage(field, value):
    class BadUsage(client.Mock):
        def post(self, endpoint, body):
            reply = super().post(endpoint, body)
            reply['usage'][field] = value
            return reply

    with pytest.raises(ValueError):
        kld.request(BadUsage(), [1] + [1000] * 64, None, 0)


def test_reject_changed_resume(tmp_path):
    class Interrupted(client.Mock):
        calls = 0

        def post(self, endpoint, body):
            self.calls += 1
            if self.calls == 4:
                raise RuntimeError('stop')
            return super().post(endpoint, body)

    with pytest.raises(RuntimeError, match='stop'):
        kld.collect(Interrupted(), tmp_path, None, exact=False, corpus='v3', width=200)
    row, = kld.records(tmp_path / (kld.PAIRS + '.partial'))
    assert row['top_logprobs'] == len(row['prefill_top_logprobs']) == 200
    with pytest.raises(ValueError, match='Saved'):
        kld.collect(client.Mock(), tmp_path, None, exact=False, corpus='v3', width=20)
