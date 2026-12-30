"""Gates 2 and 3: validate exactness evidence, then measure paired serving gains.

The runner is a local executable. It reads one JSON request on stdin and writes
{nonce, sha256, result} as JSON on stdout. Echo the request nonce and the digest
of the loaded artifact. Use draft_args on the server and args on the probe.

* parity: launch with CRUCIBLE_EXACT=1. Return the selected parity[family]
  record from release_perf_canary.py --parity-only --output FILE.
* kld: return compute_kld_metrics from eval_qwen4_kld.py on matched target
  logits, with and without the draft. Use the target family's vocabulary.
* bench: read the specified TSV2 indices in order. Use only trace.prompt,
  bypass prompt caching and generate exactly tokens per prompt. Return one
  {index, tokens, step_ms} per prompt. step_ms lists all decode step times,
  including draft and verification time, excluding prefill.

The adapter owns the engine process and target checkpoint. It must drain and
stop the measured server before returning. Never send prompts to stdout.
"""
import json
import math
import os
import re
import secrets
import subprocess
import tempfile
from fractions import Fraction

import numpy as np

from .drafts import decode
from .offline import MAX_PROMPTS, MIN_GAIN, MIN_PROMPTS

FAMILIES = {'dflash2': ('qwen4', 7), 'dspark': ('deepseekv41', 5)}
TOKENS = 128
DRAWS = 5000
SEED = 42
MAX_REPLY = 1 << 20


def draft_args(draft):
    if draft.family == 'dflash2':
        return ['--dflash', str(draft.path.parent)]
    return ['--draft-overlay', str(draft.path), '--draft-overlay-sha256', draft.sha256]


def run(runner, request):
    nonce = secrets.token_hex(16)
    env = os.environ.copy()
    stage = request['stage']
    if stage in ('parity', 'kld'):
        env['CRUCIBLE_EXACT'] = '1'
    else:
        env.pop('CRUCIBLE_EXACT', None)
    payload = json.dumps(dict(request, nonce=nonce), allow_nan=False).encode()
    with tempfile.TemporaryFile() as output:
        try:
            subprocess.run([runner], env=env, input=payload, check=True, timeout=900,
                           stdout=output, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f'{stage} runner failed') from error
        output.seek(0)
        data = output.read(MAX_REPLY + 1)
    if len(data) > MAX_REPLY:
        raise ValueError(f'Oversized {stage} report')
    response = decode(data)
    if (response.get('nonce') != nonce or response.get('sha256') != request['sha256']
            or 'result' not in response):
        raise ValueError(f'Unmatched {stage} report')
    return response['result']


def check_parity(result, spec):
    if not isinstance(result, dict):
        raise ValueError('Gate 2: missing greedy parity evidence')
    digest, arms = result.get('token_digest'), result.get('arms')
    if (not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{64}', digest)
            or not isinstance(arms, list) or type(result.get('temperature')) not in (int, float)
            or result['temperature'] != 0):
        raise ValueError('Gate 2: invalid greedy reference')
    seen = set()
    for arm in arms:
        if not isinstance(arm, dict):
            raise ValueError('Gate 2: invalid parity arm')
        depth, width, counts = arm.get('spec'), arm.get('concurrency'), arm.get('draft_n')
        if (type(depth) is not int or depth not in (0, spec) or type(width) is not int or width not in (1, 4, 8)
                or arm.get('hashes') != [digest] * width or not isinstance(counts, list) or len(counts) != width
                or any(type(n) is not int or (n <= 0 if depth else n != 0) for n in counts)
                or (depth, width) in seen):
            raise ValueError('Gate 2: incorrect greedy tokens, depth or draft activity')
        seen.add((depth, width))
    if not {(0, 1), (spec, 1)} <= seen:
        raise ValueError('Gate 2: need both serial and full-depth parity')


def check_kld(result):
    if (not isinstance(result, dict) or type(result.get('positions')) is not int or result['positions'] <= 0
            or type(result.get('top1_agree')) not in (int, float) or result['top1_agree'] != 1
            or type(result.get('mean_kl')) not in (int, float) or result['mean_kl'] != 0
            or type(result.get('max_kl')) not in (int, float) or result['max_kl'] != 0):
        raise ValueError('Gate 2: need exact target agreement and zero KL divergence')


def _wave(rows, indices, spec):
    if not isinstance(rows, list) or len(rows) != len(indices):
        raise ValueError('Gate 3: incomplete wave')
    al, times = [], []
    for row, index in zip(rows, indices, strict=True):
        if (not isinstance(row, dict) or type(row.get('index')) is not int or row['index'] != index
                or type(row.get('tokens')) is not int or row['tokens'] != TOKENS):
            raise ValueError('Gate 3: unmatched prompt or token count')
        steps = row.get('step_ms')
        if (not isinstance(steps, list) or not math.ceil(TOKENS / (spec + 1)) <= len(steps) <= TOKENS
                or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in steps)):
            raise ValueError('Gate 3: invalid decode steps')
        al.append(Fraction(TOKENS, len(steps)))
        times.extend(steps)
    return al, times


def _arm(first, second):
    lengths = [(x + y) / 2 for x, y in zip(first[0], second[0], strict=True)]
    times = first[1] + second[1]
    speed = 2000 * TOKENS * len(lengths) / math.fsum(times)
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError('Gate 3: invalid throughput')
    return lengths, dict(al=float(sum(lengths) / len(lengths)), tok_s=speed,
                         p95_step_ms=float(np.percentile(times, 95, method='higher')))


def compare(waves, indices, spec):
    if (len(waves) != 4 or not MIN_PROMPTS <= len(indices) <= MAX_PROMPTS
            or len(set(indices)) != len(indices)):
        raise ValueError('Gate 3: need four waves of 55 to 100 distinct held-out prompts')
    a1, b1, b2, a2 = [_wave(rows, indices, spec) for rows in waves]
    a, active = _arm(a1, a2)
    b, candidate = _arm(b1, b2)
    # Repeats of a prompt share its difficulty. Resampling waves separately
    # would treat the two measurements as independent observations.
    deltas = [y - x for x, y in zip(a, b, strict=True)]
    paired = np.random.default_rng(SEED).choice(np.array(deltas, dtype=float), (DRAWS, len(a))).mean(axis=1)
    low, high = np.percentile(paired, [2.5, 97.5]).tolist()
    if sum(deltas) < len(deltas) * MIN_GAIN or low <= 0:
        raise ValueError('Gate 3: insufficient AL gain or nonpositive confidence interval')
    if candidate['tok_s'] < active['tok_s'] * 1.01:
        raise ValueError('Gate 3: throughput gain below 1 percent')
    if candidate['p95_step_ms'] > active['p95_step_ms'] * 1.05:
        raise ValueError('Gate 3: p95 decode step regression above 5 percent')
    return dict(active=active, candidate=candidate, ci95=[low, high], prompts=len(a), draws=DRAWS, seed=SEED)


def evaluate(runner, active, candidate, store, indices):
    family, spec = FAMILIES[candidate.family]

    def measure(stage, draft, args, **extra):
        draft.check()
        request = dict(stage=stage, family=draft.family, spec=spec, artifact=str(draft.path),
                       draft_args=draft_args(draft), sha256=draft.sha256, args=args,
                       target=draft.manifest['target'], **extra)
        result = run(runner, request)
        draft.check()
        return result

    args = ['--models', family, '--parity-only', '--parity-spec', str(spec)]
    if family == 'qwen4':
        args.append('--require-dflash')
    parity = measure('parity', candidate, args)
    check_parity(parity, spec)
    kl = measure('kld', candidate, ['--max-kl', '0'])
    check_kld(kl)
    waves = []
    for arm in 'ABBA':
        draft = active if arm == 'A' else candidate
        rows = measure('bench', draft, [], arm=arm, indices=indices, tokens=TOKENS,
                       replay=str(store.folder.absolute()), dataset=store.identity)
        _wave(rows, indices, spec)
        waves.append(rows)
    exact = dict(spec=spec, token_digest=parity['token_digest'], positions=kl['positions'], mean_kl=kl['mean_kl'])
    return exact, compare(waves, indices, spec)
